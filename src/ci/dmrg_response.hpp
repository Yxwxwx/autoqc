#ifndef AUTOQC_CI_DMRG_RESPONSE_HPP
#define AUTOQC_CI_DMRG_RESPONSE_HPP

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <block2.hpp>  // IWYU pragma: keep
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <core/allocator.hpp>
#include <core/clebsch_gordan.hpp>
#include <core/expr.hpp>
#include <core/matrix.hpp>
#include <core/symmetry.hpp>
#include <dmrg/moving_environment.hpp>
#include <dmrg/mpo.hpp>
#include <dmrg/mps.hpp>
#include <dmrg/mps_unfused.hpp>
#include <dmrg/state_averaged.hpp>
#include <dmrg/sweep_algorithm.hpp>

#include "ci/dmrg.hpp"
#include "ci/dmrg_occupation.hpp"
#include "mol/basis.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"

namespace autoqc {

inline std::size_t DMRGOperatorSiteLimit() noexcept {
  const auto max = std::numeric_limits<std::uint16_t>::max();
  return as<std::size_t>(block2::SiteIndex(max)[0]) + 1;
}

template <class T>
using DMRGResponseSolver =
    DMRGSolver<std::same_as<T, double> ? block2::ElemOpTypes::SU2
                                       : block2::ElemOpTypes::SGF,
               T>;

// Borrowed from the transition provider. The response session validates the
// lifetime and accepted generation before it reads any native files.
template <class T>
struct ICNativeMPSView {
  DMRGResponseSolver<T>* solver = nullptr;
  std::weak_ptr<const void> lifetime;
  std::uint64_t version = 0;
  std::span<const DMRGStateRoot> rows;
};

class DMRGRetainedMPSFiles {
 public:
  DMRGRetainedMPSFiles() = default;
  DMRGRetainedMPSFiles(const DMRGRetainedMPSFiles&) = delete;
  DMRGRetainedMPSFiles& operator=(const DMRGRetainedMPSFiles&) = delete;
  DMRGRetainedMPSFiles(DMRGRetainedMPSFiles&& other) noexcept
      : path_(other.path_),
        roots_(other.roots_),
        bytes_(other.bytes_),
        source_version_(other.source_version_),
        source_lifetime_(std::move(other.source_lifetime_)),
        identity_(other.identity_),
        native_abi_(other.native_abi_),
        occupation_(other.occupation_),
        endpoint_sites_(other.endpoint_sites_),
        forward_(other.forward_),
        owned_(std::exchange(other.owned_, false)) {
    other.roots_ = other.bytes_ = 0;
  }
  ~DMRGRetainedMPSFiles() {
    if (owned_) {
      try {
        std::error_code error;
        std::filesystem::remove_all(path_.CStr(), error);
      } catch (...) {
        // Native cleanup does not interrupt stack unwinding.
        return;
      }
    }
  }

  std::size_t Roots() const noexcept {
    return roots_;
  }
  std::size_t Bytes() const noexcept {
    return bytes_;
  }

  bool Forward() const noexcept {
    return forward_;
  }

 private:
  template <class T>
  friend class DMRGResponseSession;
  friend struct MRCIMPSCheckpoint;
  ScratchPath path_;
  std::size_t roots_ = 0, bytes_ = 0;
  std::uint64_t source_version_ = 0;
  std::weak_ptr<const void> source_lifetime_;
  BasisDigest identity_{};
  std::array<std::uint64_t, 4> native_abi_{};
  DMRGOccupation occupation_;
  std::array<std::size_t, 2> endpoint_sites_{};
  bool forward_ = true;
  bool owned_ = false;
};

class DMRGResponseFrameGuard {
 public:
  DMRGResponseFrameGuard() = default;
  DMRGResponseFrameGuard(const DMRGResponseFrameGuard&) = delete;
  DMRGResponseFrameGuard& operator=(const DMRGResponseFrameGuard&) = delete;
  ~DMRGResponseFrameGuard() {
    if (held_) {
      active_.clear(std::memory_order_release);
    }
  }

  void Acquire() {
    held_ = !active_.test_and_set(std::memory_order_acquire);
    ArrayRequire(held_, ArrayErrorCode::kThread);
  }

 private:
  inline static std::atomic_flag active_{};
  bool held_ = false;
};

// A private native file namespace. Its shared MPS copies and rank-local
// operator data have distinct owners even when the parent paths coincide.
template <class T>
class DMRGResponseSession {
 public:
  using Solver = DMRGResponseSolver<T>;
  using S = typename Solver::Symmetry;
  using MPS = block2::MPS<S, T>;
  using MultiMPS = block2::MultiMPS<S, T>;
  using MPO = block2::MPO<S, T>;
  using Environment = block2::MovingEnvironment<S, T, T>;

  DMRGResponseSession(const ICNativeMPSView<T>& view, ExecutionContext& context,
                      Allocator allocator, std::span<const std::size_t> rows)
      : context_(context), resource_(allocator), view_(view) {
    context.Validate([&] {
      frame_guard_.Acquire();
      ArrayRequire(
          view.solver && !view.lifetime.expired() &&
              view.solver->MatchesAcceptedMPSVersion(context, view.version) &&
              block2::frame_<double>() && !rows.empty(),
          ArrayErrorCode::kLayout);
      for (const auto row : rows) {
        ArrayRequire(row < view.rows.size(), ArrayErrorCode::kBounds);
      }
    });
    context.MatchWords(rows);
    const auto& frame = *block2::frame_<double>();
    std::uint64_t id = 0;
    if (Root()) {
      id = as<std::uint64_t>(
          std::chrono::steady_clock::now().time_since_epoch().count());
    }
    context.Broadcast(std::span(&id, 1), 0);
    const bool cross_node = context.Size() != context.NodeSize();
    context.Validate([&] {
      auto name = ScratchPath{};
      name.Assign("autoqc-response-");
      name.Number(id);
      shared_.path = std::filesystem::path(frame.mps_dir) / name.CStr();
      name.Append("-r");
      name.Number(as<std::uint64_t>(context.Rank()));
      local_.path = std::filesystem::path(frame.save_dir) / name.CStr();
      if (Root()) {
        shared_.owned = std::filesystem::create_directory(shared_.path);
        ArrayRequire(shared_.owned, ArrayErrorCode::kLayout);
        for (const auto row : rows) {
          const auto [input, roots] = Accepted(row);
          Solver::template VisitMPSFiles<true>(
              *input, as<std::size_t>(input->n_sites), roots,
              [&](const auto& filename, bool exists) {
                if (exists) {
                  const std::filesystem::path from(filename);
                  (void)std::filesystem::copy_file(
                      from, shared_.path / from.filename(),
                      std::filesystem::copy_options::skip_existing);
                }
              });
        }
        if (cross_node) {
          std::ofstream marker(shared_.path / "published", std::ios::binary);
          marker.write(reinterpret_cast<const char*>(&id), sizeof(id));
          marker.close();
          ArrayRequire(!marker.fail(), ArrayErrorCode::kBackend);
        }
      }
      local_.owned = std::filesystem::create_directory(local_.path);
      ArrayRequire(local_.owned, ArrayErrorCode::kLayout);
      save_dir_ = local_.path.string();
      mpo_dir_ = save_dir_;
      mps_dir_ = shared_.path.string();
    });
    if (cross_node) {
      context.Validate([&] {
        std::ifstream marker(shared_.path / "published", std::ios::binary);
        std::uint64_t published = 0;
        marker.read(reinterpret_cast<char*>(&published), sizeof(published));
        ArrayRequire(marker && published == id, ArrayErrorCode::kBackend);
      });
    }
    SwapNativePaths();
  }

  DMRGResponseSession(const DMRGResponseSession&) = delete;
  DMRGResponseSession& operator=(const DMRGResponseSession&) = delete;
  ~DMRGResponseSession() {
    SwapNativePaths();
  }

  bool Root() const noexcept {
    return context_.Rank() == 0;
  }
  ExecutionContext& Context() const noexcept {
    return context_;
  }
  PmrResource& Resource() noexcept {
    return resource_;
  }
  auto Rule() const {
    return view_.solver->driver_->prule;
  }
  auto ActiveHamiltonian() const {
    return view_.solver->driver_->ghamil;
  }
  S Target(std::size_t row) const {
    return view_.solver->AcceptedTarget(view_.rows[row]);
  }
  std::size_t ReferenceBondLimit() const noexcept {
    return view_.solver->options_.bond_dimension;
  }
  std::size_t ReservedStackBytes() const noexcept {
    return view_.solver->options_.stack_bytes;
  }
  std::size_t CheckEnvironmentStack(MPO& dyall, MPO& source,
                                    const block2::MPSInfo<S>& q,
                                    std::size_t source_bond) {
    const auto width = [](MPO& op, int cut) {
      op.load_left_operators(cut - 1);
      op.load_right_operators(cut);
      const auto value = std::max(op.left_operator_names[cut - 1]->n,
                                  op.right_operator_names[cut]->m);
      op.unload_right_operators(cut);
      op.unload_left_operators(cut - 1);
      return as<std::size_t>(value);
    };
    std::size_t peak = 0;
    for (int cut = 1; cut < q.n_sites; ++cut) {
      const auto dim = std::min<std::size_t>(
          {q.bond_dim, as<std::size_t>(q.left_dims_fci[cut]->n_states_total),
           as<std::size_t>(q.right_dims_fci[cut]->n_states_total)});
      const auto lhs = ArrayMultiply(dim, width(dyall, cut));
      const auto rhs = ArrayMultiply(source_bond, width(source, cut));
      peak = std::max(peak, ArrayMultiply(ArrayMultiply(dim, sizeof(T)),
                                          ArraySizeAdd(lhs, rhs)));
    }
    const auto& stack = block2::frame_<double>()->dallocs[1];
    // A one-cut bound for each of the two simultaneous environments. Two
    // additional buffers cover the previous cut and the renormalization.
    const auto demand = ArrayMultiply(3UZ, peak);
    ArrayRequire(demand <= ArrayMultiply(stack->size, sizeof(double)),
                 ArrayErrorCode::kWorkspace);
    return demand;
  }

  std::shared_ptr<MPS> Copy(std::size_t row, const std::string& tag) {
    std::shared_ptr<MPS> copy;
    const auto [input, roots] = Accepted(row);
    // The source filenames now resolve in the private directory. Even when a
    // native split moves a center or saves metadata, it touches only copies.
    context_.Validate([&] { copy = input->deep_copy(tag + "-copy"); });
    if (roots > 1) {
      copy =
          view_.solver->RootMPS(copy, view_.rows[row].root, tag.c_str(), roots);
    }
    context_.Validate([&] { Solver::UseBoundarySite(copy); });
    return copy;
  }

  BasisDigest ReferenceIdentity(std::span<const std::size_t> rows,
                                BasisHash hash) const {
    BasisDigest digest{};
    context_.Validate([&] {
      if (!Root()) {
        return;
      }
      std::array<char, 16384> buffer{};
      for (auto i = 0UZ; i < rows.size(); ++i) {
        const auto row = view_.rows[rows[i]];
        hash.Word(row.sector);
        hash.Word(row.root);
        hash.Word(row.partner);
        const auto [state, roots] = Accepted(rows[i]);
        if (std::ranges::any_of(rows.first(i), [&](auto k) {
              return Accepted(k).first == state;
            })) {
          continue;
        }
        Solver::template VisitMPSFiles<true>(
            *state, as<std::size_t>(state->n_sites), roots,
            [&](const std::string& path, bool present) {
              hash.Byte(as<std::uint8_t>(present));
              if (!present) {
                return;
              }
              std::ifstream input(path, std::ios::binary | std::ios::ate);
              const auto bytes = as<std::streamoff>(input.tellg());
              ArrayRequire(bytes > 0, ArrayErrorCode::kBackend);
              hash.Word(as<std::uint64_t>(bytes));
              input.seekg(0);
              for (auto left = bytes; left > 0;) {
                const auto count =
                    std::min(left, as<std::streamoff>(buffer.size()));
                input.read(buffer.data(), count);
                ArrayRequire(!input.fail(), ArrayErrorCode::kBackend);
                for (const char byte :
                     std::span(buffer).first(as<std::size_t>(count))) {
                  hash.Byte(as<std::uint8_t>(byte));
                }
                left -= count;
              }
            });
      }
      digest = hash.Finish();
    });
    context_.Broadcast(std::as_writable_bytes(std::span(digest)), 0);
    return digest;
  }

  void Retain(std::span<const std::shared_ptr<MPS>> states,
              const MultiMPS& continuation, bool forward, BasisDigest identity,
              DMRGOccupation occupation, std::size_t inactive_sites,
              std::size_t external_sites, DMRGRetainedMPSFiles& out) {
    context_.Validate([&] {
      ArrayRequire(out.roots_ == 0, ArrayErrorCode::kLayout);
      // mps_dir_ holds the parent path while the session has activated its
      // private frame. Publish into a sibling of that private directory.
      out.path_.Assign(shared_.path.string());
      out.path_.Append("-final");
      out.source_version_ = view_.version;
      out.source_lifetime_ = view_.lifetime;
      out.identity_ = identity;
      out.native_abi_ = NativeArchiveABI();
      out.forward_ = forward;
      out.occupation_ = occupation;
      out.endpoint_sites_ = {inactive_sites, external_sites};
      if (!Root()) {
        return;
      }
      out.owned_ = std::filesystem::create_directory(out.path_.CStr());
      ArrayRequire(out.owned_ && !states.empty(), ArrayErrorCode::kLayout);
      out.roots_ = states.size();
      const std::filesystem::path directory(out.path_.CStr());
      const auto count = [&](const std::filesystem::path& path) {
        const auto bytes = std::filesystem::file_size(path);
        ArrayRequire(std::in_range<std::size_t>(bytes),
                     ArrayErrorCode::kOverflow);
        out.bytes_ = ArraySizeAdd(out.bytes_, as<std::size_t>(bytes));
      };
      const auto publish = [&](const std::filesystem::path& source) {
        const auto destination = directory / source.filename();
        std::error_code link_error;
        std::filesystem::create_hard_link(source, destination, link_error);
        if (link_error) {
          ArrayRequire(std::filesystem::copy_file(source, destination),
                       ArrayErrorCode::kBackend);
        }
        count(destination);
      };
      const auto save_info = [&](const MPS& state) {
        const auto path = directory / (state.info->tag + "-info");
        state.info->save_data(path.string());
        count(path);
      };
      for (const auto& state : states) {
        ArrayRequire(state->dot == 1 && state->center + 1 == state->n_sites,
                     ArrayErrorCode::kLayout);
        save_info(*state);
        Solver::template VisitMPSFiles<true>(
            *state, as<std::size_t>(state->n_sites), 1,
            [&](const std::filesystem::path& source, bool exists) {
              ArrayRequire(exists, ArrayErrorCode::kLayout);
              publish(source);
            });
      }
      ArrayRequire(
          continuation.nroots == as<int>(states.size()) &&
              (continuation.dot == 1 || continuation.dot == 2) &&
              continuation.center ==
                  (forward ? 0 : continuation.n_sites - continuation.dot),
          ArrayErrorCode::kLayout);
      save_info(continuation);
      VisitContinuation<true>(
          continuation, states.size(),
          [&](const std::filesystem::path& path, bool present) {
            if (present) {
              publish(path);
            }
          });
    });
    std::array saved{out.roots_, out.bytes_};
    context_.Broadcast(std::span(saved), 0);
    out.roots_ = saved[0];
    out.bytes_ = saved[1];
  }

  template <class Info>
  std::shared_ptr<MultiMPS> LoadContinuation(
      const DMRGRetainedMPSFiles& files, const std::shared_ptr<Info>& info,
      BasisDigest identity, DMRGOccupation occupation,
      std::size_t inactive_sites, std::size_t external_sites, std::size_t roots,
      std::size_t bond) {
    std::shared_ptr<MultiMPS> state;
    context_.Validate([&] {
      const bool imported = files.source_version_ == 0;
      ArrayRequire(files.roots_ == roots && files.identity_ == identity &&
                       files.native_abi_ == NativeArchiveABI() &&
                       files.occupation_ == occupation &&
                       files.endpoint_sites_ ==
                           std::array{inactive_sites, external_sites} &&
                       (imported || MatchesSource(files)),
                   ArrayErrorCode::kLayout);
      const std::filesystem::path directory(files.path_.CStr());
      const auto saved = Make<block2::MultiMPSInfo<S>>(0);
      std::ifstream stream(directory / (info->tag + "-info"), std::ios::binary);
      int sites = 0;
      stream.read(reinterpret_cast<char*>(&sites), sizeof(sites));
      ArrayRequire(stream && sites == info->n_sites, ArrayErrorCode::kLayout);
      stream.seekg(0);
      saved->load_data(stream);
      ArrayRequire(stream && saved->tag == info->tag &&
                       saved->n_sites == info->n_sites &&
                       saved->vacuum == info->vacuum &&
                       saved->targets == info->targets &&
                       saved->bond_dim <= bond,
                   ArrayErrorCode::kLayout);
      info->bond_dim = saved->bond_dim;
      state = Make<MultiMPS>(info);
      if (Root()) {
        VisitContinuation<false>(
            *state, roots,
            [&](const std::filesystem::path& path, bool required) {
              const auto file = directory / path.filename();
              if (required || std::filesystem::exists(file)) {
                ArrayRequire(std::filesystem::copy_file(file, path),
                             ArrayErrorCode::kBackend);
              }
            });
      }
    });
    context_.Validate([&] {
      state->load_data();
      ArrayRequire(state->n_sites == info->n_sites &&
                       state->nroots == as<int>(roots) &&
                       (state->dot == 1 || state->dot == 2) &&
                       state->center ==
                           (files.Forward() ? 0 : state->n_sites - state->dot),
                   ArrayErrorCode::kLayout);
    });
    return state;
  }

  std::shared_ptr<MPS> LoadRetained(const DMRGRetainedMPSFiles& files,
                                    std::string_view tag,
                                    DMRGOccupation occupation,
                                    std::size_t inactive_sites,
                                    std::size_t external_sites) {
    std::shared_ptr<MPS> state;
    context_.Validate([&] {
      ArrayRequire(files.roots_ && MatchesSource(files) &&
                       files.occupation_ == occupation &&
                       files.endpoint_sites_ ==
                           std::array{inactive_sites, external_sites} &&
                       !tag.empty() &&
                       std::ranges::all_of(tag,
                                           [](char c) {
                                             return (c >= 'a' && c <= 'z') ||
                                                    (c >= '0' && c <= '9') ||
                                                    c == '-';
                                           }),
                   ArrayErrorCode::kLayout);
      const std::filesystem::path source(files.path_.CStr());
      const auto path = source / (std::string(tag) + "-info");
      using Info = block2::MPSInfo<S>;
      auto saved = Make<Info>(0);
      std::ifstream stream(path, std::ios::binary);
      ArrayRequire(!stream.fail(), ArrayErrorCode::kBackend);
      saved->load_data(stream);
      ArrayRequire(!stream.fail(), ArrayErrorCode::kBackend);
      ArrayRequire(
          saved->tag == tag && saved->target.n() >= 0 &&
              as<std::size_t>(saved->target.n()) == occupation.TotalElectrons(),
          ArrayErrorCode::kLayout);
      auto info = Make<DMRGOccupationMPSInfo<S>>(
          occupation, std::nullopt, saved->vacuum, saved->target, saved->basis,
          inactive_sites, external_sites, resource_);
      info->tag.assign(tag);
      info->bond_dim = saved->bond_dim;
      state = Make<MPS>(info);
      if (Root()) {
        Solver::template VisitMPSFiles<false>(
            *state, as<std::size_t>(info->n_sites), 1,
            [&](const std::filesystem::path& target, bool) {
              ArrayRequire(std::filesystem::copy_file(
                               source / target.filename(), target),
                           ArrayErrorCode::kBackend);
            });
      }
    });
    context_.Validate([&] {
      state->load_data();
      ArrayRequire(state->n_sites == state->info->n_sites && state->dot == 1 &&
                       state->center + 1 == state->n_sites,
                   ArrayErrorCode::kLayout);
    });
    return state;
  }

  // Collective wrapping of the root's private tensor publication. Native
  // Linear and Expect see a consistent one- or two-site boundary layout.
  static void Align(ExecutionContext& context,
                    const std::shared_ptr<MPS>& state,
                    const std::shared_ptr<block2::CG<S>>& cg, bool two_site) {
    context.Validate([&] {
      if (context.Rank() == 0) {
        RightGauge(state, cg, two_site);
      }
    });
    context.Validate([&] {
      if (context.Rank() != 0) {
        state->load_data();
      }
    });
  }

  static void RightGauge(const std::shared_ptr<MPS>& state,
                         const std::shared_ptr<block2::CG<S>>& cg,
                         bool two_site) {
    Solver::UseBoundarySite(state);
    state->info->load_mutable();
    while (state->center > 0) {
      state->move_left(cg, nullptr);
    }
    if (state->canonical_form.front() == 'S') {
      state->flip_fused_form(0, cg, nullptr);
    }
    if (two_site) {
      state->dot = 2;
      state->canonical_form.front() = 'C';
    }
    state->save_data();
    state->info->deallocate_mutable();
  }

  // Root-local expectations require a complete, nonparallel MPO on the root.
  T Expect(const std::shared_ptr<MPO>& op, const std::shared_ptr<MPS>& bra,
           const std::shared_ptr<MPS>& ket, const std::string& tag,
           bool root_local = false) {
    std::shared_ptr<Environment> environment;
    context_.Validate([&] {
      ArrayRequire(bra->dot == 1 && ket->dot == 1 && bra->center == 0 &&
                       ket->center == 0,
                   ArrayErrorCode::kLayout);
      if (!root_local || Root()) {
        environment = Make<Environment>(op, bra, ket, tag);
        environment->cached_contraction = true;
      }
    });
    const auto expectation = [&] {
      environment->init_environments(false);
      block2::Expect<S, T, T, T> expect(environment, bra->info->bond_dim,
                                        ket->info->bond_dim);
      expect.iprint = 0;
      const auto value = expect.solve(false, true);
      environment->remove_partition_files();
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
      return value;
    };
    T value{};
    context_.Validate([&] {
      if (!root_local || Root()) {
        value = expectation();
      }
    });
    context_.Broadcast(std::span(&value, 1), 0);
    return value;
  }

  static void Scale(ExecutionContext& context,
                    const std::shared_ptr<MPS>& state, T coefficient) {
    context.Validate([&] {
      if (context.Rank() == 0) {
        state->iscale(coefficient);
      }
    });
  }

  template <class U, class... Args>
  std::shared_ptr<U> Make(Args&&... args) {
    return std::allocate_shared<U>(
        std::pmr::polymorphic_allocator<U>(&resource_),
        std::forward<Args>(args)...);
  }

  static void AuditGauge(const std::shared_ptr<MPS>& state,
                         const std::shared_ptr<block2::CG<S>>& cg) {
    Solver::UseBoundarySite(state);
    state->info->load_mutable();
    while (state->center + 1 < state->n_sites) {
      state->move_right(cg, nullptr);
    }
    if (state->canonical_form.back() == 'S') {
      state->flip_fused_form(state->center, cg, nullptr);
    }
    state->save_data();
    state->info->deallocate_mutable();
  }

 private:
  static constexpr auto NativeArchiveABI() {
    return std::array<std::uint64_t, 4>{sizeof(T), sizeof(S),
                                        sizeof(block2::ubond_t),
                                        as<std::uint64_t>(std::endian::native)};
  }

  bool MatchesSource(const DMRGRetainedMPSFiles& files) const {
    return files.source_version_ == view_.version &&
           !files.source_lifetime_.owner_before(view_.lifetime) &&
           !view_.lifetime.owner_before(files.source_lifetime_);
  }

  template <bool saving, class Visit>
  static void VisitContinuation(const MultiMPS& state, std::size_t roots,
                                Visit&& visit) {
    // A native MPS built from metadata gets its own site count in load_data().
    Solver::template VisitMPSFiles<saving>(
        state, as<std::size_t>(state.info->n_sites), roots, visit);
    if (roots == 1) {
      visit(state.get_wfn_filename(0), true);
    }
  }

  struct Directory {
    Directory() = default;
    Directory(const Directory&) = delete;
    Directory& operator=(const Directory&) = delete;
    std::filesystem::path path;
    bool owned = false;
    ~Directory() {
      if (owned) {
        std::error_code error;
        std::filesystem::remove_all(path, error);
      }
    }
  };

  auto Accepted(std::size_t row) const
      -> std::pair<std::shared_ptr<MPS>, std::size_t> {
    const auto& solver = *view_.solver;
    const auto key = view_.rows[row];
    if (key.partner) {
      return {solver.partners_[key.partner - 1].mps, 1};
    }
    const auto& sector = solver.states_[key.sector];
    return {sector.accepted, sector.roots};
  }

  void SwapNativePaths() noexcept {
    auto& frame = *block2::frame_<double>();
    save_dir_.swap(frame.save_dir);
    mpo_dir_.swap(frame.mpo_dir);
    mps_dir_.swap(frame.mps_dir);
  }

  ExecutionContext& context_;
  PmrResource resource_;
  const ICNativeMPSView<T>& view_;
  DMRGResponseFrameGuard frame_guard_;
  Directory shared_, local_;
  // Native DataFrame API uses std::string. These paths are bounded by
  // ScratchPath and charged to the native allowance.
  std::string save_dir_, mps_dir_, mpo_dir_;
};

// The ordered integral words carry native SU2 spin-free coefficients before
// the sqrt(2) one-body normalization. For the norm audit, expand the same
// words in the unreduced SZ basis with an explicit 1/2 on spin-free ERIs.
template <class S, class T, class Terms>
auto DMRGResponseExpression(double constant,
                            std::span<const typename S::pg_t> labels,
                            Terms&& terms, PmrResource& resource) {
  using Expression = block2::GeneralFCIDUMP<T>;
  constexpr bool kSU2 = std::same_as<S, block2::SU2>;
  constexpr bool kSZ = std::same_as<S, block2::SZ>;
  constexpr auto mode =
      kSU2 ? block2::ElemOpTypes::SU2
           : (kSZ ? block2::ElemOpTypes::SZ : block2::ElemOpTypes::SGF);
  auto expression = std::allocate_shared<Expression>(
      std::pmr::polymorphic_allocator<Expression>(&resource), mode);
  expression->const_e = constant;
  if constexpr (kSU2) {
    expression->exprs = {"(C+D)0", "((C+(C+D)0)1+D)0"};
  } else if constexpr (kSZ) {
    expression->exprs = {"cd", "CD", "ccdd", "cCDd", "CcdD", "CCDD"};
  } else {
    expression->exprs = {"CD", "CCDD"};
  }
  expression->data.resize(expression->exprs.size());
  expression->indices.resize(expression->exprs.size());
  terms([&]<std::size_t n>(const std::array<std::size_t, n>& word, T value) {
    static_assert(n == 2 || n == 4);
    if (value == T{}) {
      return;
    }
    ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    unsigned charge = 0;
    for (auto orbital : word) {
      ArrayRequire(
          orbital < labels.size() && std::in_range<std::uint16_t>(orbital),
          ArrayErrorCode::kBounds);
      charge ^= labels[orbital];
    }
    if (charge) {
      ArrayRequire(CINativeWithinRoundoff(value, T{}), ArrayErrorCode::kLayout);
      return;
    }
    const auto append = [&](std::size_t group, T factor) {
      auto& indices = expression->indices[group];
      for (auto orbital : word) {
        indices.push_back(as<std::uint16_t>(orbital));
      }
      expression->data[group].push_back(value * factor);
    };
    if constexpr (kSZ) {
      constexpr auto begin = n == 2 ? 0UZ : 2UZ;
      constexpr auto end = n == 2 ? 2UZ : 6UZ;
      for (auto group = begin; group < end; ++group) {
        append(group, n == 2 ? T{1} : T{0.5});
      }
    } else {
      append(n == 2 ? 0UZ : 1UZ, kSU2 && n == 2 ? T{std::sqrt(2.)} : T{1});
    }
  });
  return expression;
}

// Direct-sum native tensors for an exact model column. The caller supplies
// one-site copies in the left gauge, in a single spin/character sector.
// The sum is converted to a right gauge by the next boundary sweep.
template <class S, class T>
std::shared_ptr<block2::MPS<S, T>> DMRGCombineResponseMPS(
    std::span<const std::shared_ptr<block2::MPS<S, T>>> states,
    std::span<const T> coefficients, std::string_view tag,
    std::size_t site_limit, PmrResource& resource,
    std::shared_ptr<block2::MPSInfo<S>> info = {}) {
  using MPS = block2::MPS<S, T>;
  using Info = block2::MPSInfo<S>;
  using Unfused = block2::UnfusedMPS<S, T>;
  using State = block2::StateInfo<S>;
  using Tensor = block2::SparseTensor<S, T>;
  using Axis = std::pair<std::size_t, std::size_t>;
  ArrayRequire(!states.empty() && coefficients.size() == states.size(),
               ArrayErrorCode::kShape);
  const auto& first = *states.front();
  const int n = first.n_sites;
  const S target = first.info->target, vacuum = first.info->vacuum;
  if (!info) {
    info = std::allocate_shared<Info>(
        std::pmr::polymorphic_allocator<Info>(&resource), n, vacuum, target,
        first.info->basis);
  }
  ArrayRequire(
      info->n_sites == n && info->target == target && info->vacuum == vacuum,
      ArrayErrorCode::kLayout);
  info->tag.assign(tag);
  auto out = std::allocate_shared<MPS>(
      std::pmr::polymorphic_allocator<MPS>(&resource), info);
  out->dot = 1;
  out->center = n - 1;
  out->n_sites = n;
  out->canonical_form.assign(n, 'L');
  out->canonical_form.back() = 'K';
  out->tensors.resize(n);
  for (auto j = 0UZ; j < states.size(); ++j) {
    const auto& state = states[j];
    ArrayRequire(
        state->n_sites == n && state->dot == 1 && state->center == n - 1 &&
            state->canonical_form == out->canonical_form &&
            state->info->target == target && state->info->vacuum == vacuum &&
            SolverFinite(coefficients[j]),
        ArrayErrorCode::kLayout);
  }
  const auto cut = [&](int i) {
    std::pmr::map<std::pair<S, std::size_t>, Axis> layout(&resource);
    std::pmr::map<S, std::size_t> widths(&resource);
    if (i == n || i == 0) {
      *info->left_dims[i] = State(i == 0 ? vacuum : target);
      for (auto k = 0UZ; k < states.size(); ++k) {
        layout.emplace(std::pair{i == 0 ? vacuum : target, k}, Axis{0, 1});
      }
      return layout;
    }
    for (auto k = 0UZ; k < states.size(); ++k) {
      State native_cut;
      native_cut.load_data(states[k]->info->get_filename(true, i));
      for (int j = 0; j < native_cut.n; ++j) {
        if (!native_cut.n_states[j]) {
          continue;
        }
        auto& width = widths[native_cut.quanta[j]];
        layout.emplace(std::pair{native_cut.quanta[j], k},
                       Axis{width, native_cut.n_states[j]});
        width = ArraySizeAdd(width, native_cut.n_states[j]);
      }
    }
    ArrayRequire(std::in_range<int>(widths.size()), ArrayErrorCode::kOverflow);
    auto& native_cut = *info->left_dims[i];
    native_cut.allocate(as<int>(widths.size()));
    auto j = 0;
    auto total = 0UZ;
    for (const auto& [q, width] : widths) {
      ArrayRequire(std::in_range<block2::ubond_t>(width),
                   ArrayErrorCode::kOverflow);
      native_cut.quanta[j] = q;
      native_cut.n_states[j++] = as<block2::ubond_t>(width);
      total = ArraySizeAdd(total, width);
    }
    ArrayRequire(std::in_range<block2::ubond_t>(total) &&
                     std::in_range<block2::total_bond_t>(total),
                 ArrayErrorCode::kOverflow);
    native_cut.n_states_total = as<block2::total_bond_t>(total);
    info->bond_dim = std::max(info->bond_dim, as<block2::ubond_t>(total));
    return layout;
  };
  *info->right_dims[n] = State(vacuum);
  auto left = cut(0);
  for (int i = 0; i < n; ++i) {
    auto right = cut(i + 1);
    auto tensor = std::allocate_shared<Tensor>(
        std::pmr::polymorphic_allocator<Tensor>(&resource));
    tensor->data.resize(info->basis[i]->n);
    const auto& ld = *info->left_dims[i];
    const auto& rd = *info->left_dims[i + 1];
    const auto block_elements = ArrayMultiply(
        as<std::size_t>(ld.n_states_total),
        ArrayMultiply(as<std::size_t>(rd.n_states_total),
                      as<std::size_t>(info->basis[i]->n_states_total)));
    ArrayRequire(ArrayMultiply(3 * sizeof(T), block_elements) <= site_limit,
                 ArrayErrorCode::kWorkspace);
    for (auto k = 0UZ; k < states.size(); ++k) {
      auto input = Unfused::forward_mps_tensor(i, states[k]);
      for (auto p = 0UZ; p < tensor->data.size(); ++p) {
        auto& output = tensor->data[p];
        for (const auto& [qs, values] : input->data[p]) {
          const auto [l, nl] = left.at({qs.first, k});
          const auto [r, nr] = right.at({qs.second, k});
          const auto li = ld.find_state(qs.first),
                     ri = rd.find_state(qs.second);
          ArrayRequire(li >= 0 && ri >= 0, ArrayErrorCode::kLayout);
          const auto ml = ld.n_states[li];
          const auto mr = rd.n_states[ri];
          const auto phys = as<std::size_t>(values->shape[1]);
          auto it = std::ranges::find(
              output, qs, [](const auto& entry) { return entry.first; });
          if (it == output.end()) {
            ArrayRequire(std::in_range<int>(ml) && std::in_range<int>(mr) &&
                             std::in_range<int>(phys),
                         ArrayErrorCode::kOverflow);
            auto fresh = std::allocate_shared<block2::GTensor<T>>(
                std::pmr::polymorphic_allocator<block2::GTensor<T>>(&resource),
                as<int>(ml), as<int>(phys), as<int>(mr));
            output.emplace_back(qs, std::move(fresh));
            it = std::prev(output.end());
          }
          const T scale = i == n - 1 ? coefficients[k] : T{1};
          ArrayRequire(nl == as<std::size_t>(values->shape[0]) &&
                           nr == as<std::size_t>(values->shape[2]),
                       ArrayErrorCode::kLayout);
          for (auto j = 0UZ; j < nl * phys; ++j) {
            for (auto x = 0UZ; x < nr; ++x) {
              (*it->second->data)[(l * phys + j) * mr + r + x] +=
                  scale * (*values->data)[j * nr + x];
            }
          }
        }
      }
    }
    out->tensors[i] = Unfused::backward_mps_tensor(i, out, tensor);
    out->save_tensor(i);
    out->unload_tensor(i);
    left = std::move(right);
  }
  info->save_mutable();
  out->save_data();
  info->deallocate_mutable();
  return out;
}

// The caller owns a single-root, one-site copy of the active state and the
// output tag. Embed it without changing its gauge or fitting a source MPS.
// Only the writer of the shared MPS directory calls this routine.
template <class S, class T>
std::shared_ptr<block2::MPS<S, T>> DMRGEmbedProductSpectators(
    const std::shared_ptr<block2::MPS<S, T>>& active,
    const std::vector<std::shared_ptr<block2::StateInfo<S>>>& basis, int n_core,
    std::string_view tag, PmrResource& resource) {
  using Info = block2::MPSInfo<S>;
  using MPS = block2::MPS<S, T>;
  using State = block2::StateInfo<S>;
  using Unfused = block2::UnfusedMPS<S, T>;
  using Tensor = block2::SparseTensor<S, T>;
  ArrayRequire(basis.size() <= as<std::size_t>(std::numeric_limits<int>::max()),
               ArrayErrorCode::kOverflow);
  const int n = as<int>(basis.size());
  const int n_active = active->n_sites;
  ArrayRequire(
      active->dot == 1 && !(active->get_type() & block2::MPSTypes::MultiWfn) &&
          n_core >= 0 && n_active > 0 && n_core <= n - n_active &&
          active->info->left_dims_fci[0]->n == 1 &&
          active->info->left_dims_fci[0]->quanta[0] == active->info->vacuum,
      ArrayErrorCode::kLayout);
  const int end = n_core + n_active;
  const auto vacuum = active->info->vacuum;
  const auto old_target = active->info->target;
  const auto fill = [&]<class U>(const U& site) {
    const auto q = site.quanta[site.n - 1];
    ArrayRequire(site.n_states[site.n - 1] == 1 && q.twos() == 0,
                 ArrayErrorCode::kLayout);
    return q;
  };
  const auto shift = [](S q, S s) {
    // s has spin zero. Preserve both spin bounds in SU2 tensor labels.
    const auto count = q.n() + s.n();
    q.set_n(count);
    ArrayRequire(q.n() == count, ArrayErrorCode::kOverflow);
    q.set_pg(q.pg() ^ s.pg());
    return q;
  };
  S closed = vacuum;
  for (int i = 0; i < n_core; ++i) {
    closed = shift(closed, fill(*basis[i]));
  }
  const auto target = shift(old_target, closed);
  auto info = std::allocate_shared<Info>(
      std::pmr::polymorphic_allocator<Info>(&resource), n, vacuum, target,
      basis);
  info->tag.assign(tag);
  info->bond_dim = active->info->bond_dim;
  auto out = std::allocate_shared<MPS>(
      std::pmr::polymorphic_allocator<MPS>(&resource), info);
  out->n_sites = n;
  out->center = n_core + active->center;
  out->dot = 1;
  out->canonical_form.assign(n_core, 'L');
  out->canonical_form += active->canonical_form;
  out->canonical_form.append(n - end, 'R');
  out->tensors.resize(n);

  S prefix = vacuum;
  for (int i = 0; i <= n; ++i) {
    if (i < n_core) {
      *info->left_dims[i] = State(prefix);
      *info->right_dims[i] = State(shift(target, -prefix));
      prefix = shift(prefix, fill(*basis[i]));
    } else if (i > end) {
      *info->left_dims[i] = State(target);
      *info->right_dims[i] = State(vacuum);
    } else {
      const auto src = i - n_core;
      active->info->load_left_dims(src);
      active->info->load_right_dims(src);
      *info->left_dims[i] = active->info->left_dims[src]->deep_copy();
      *info->right_dims[i] = active->info->right_dims[src]->deep_copy();
      auto& left = *info->left_dims[i];
      for (int j = 0; j < left.n; ++j) {
        left.quanta[j] = shift(left.quanta[j], closed);
      }
      if (closed.pg() != vacuum.pg()) {
        left.sort_states();
      }
    }
  }
  info->save_mutable();
  prefix = vacuum;
  for (int i = 0; i < n; ++i) {
    std::shared_ptr<Tensor> tensor;
    if (i >= n_core && i < end) {
      tensor = Unfused::forward_mps_tensor(i - n_core, active);
      for (auto& group : tensor->data) {
        for (auto& [bond, data] : group) {
          bond.first = shift(bond.first, closed);
          bond.second = shift(bond.second, closed);
        }
      }
    } else {
      auto next = target;
      auto state = vacuum;
      if (i < n_core) {
        state = fill(*basis[i]);
        next = shift(prefix, state);
      } else {
        prefix = target;
      }
      const auto p = basis[i]->find_state(state);
      ArrayRequire(p >= 0 && basis[i]->n_states[p] == 1,
                   ArrayErrorCode::kLayout);
      tensor = std::allocate_shared<Tensor>(
          std::pmr::polymorphic_allocator<Tensor>(&resource));
      tensor->data.resize(basis[i]->n);
      auto value = std::allocate_shared<block2::GTensor<T>>(
          std::pmr::polymorphic_allocator<block2::GTensor<T>>(&resource), 1, 1,
          1);
      value->data->front() = T{1};
      tensor->data[p].emplace_back(std::pair{prefix, next}, std::move(value));
      prefix = next;
    }
    out->tensors[i] = Unfused::backward_mps_tensor(i, out, tensor);
    out->save_tensor(i);
    out->unload_tensor(i);
  }
  out->save_data();
  info->deallocate_mutable();
  return out;
}

}  // namespace autoqc
#endif
#endif  // AUTOQC_CI_DMRG_RESPONSE_HPP
