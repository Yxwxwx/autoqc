#ifndef AUTOQC_SCF_COLLECTIVE_HPP
#define AUTOQC_SCF_COLLECTIVE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/timer.hpp"

namespace autoqc {

class RkbJKWorkspace;

// Versioned fields, never padding or a byte image of a C++ report.
inline auto SCFReportFields(SCFReport& r) {
  return std::tie(
      r.iterations, r.exact_fock_calls, r.rank, r.orbital_diagonalizations,
      r.kdiis_steps, r.kdiis_extrapolations, r.kdiis_limited_steps,
      r.kdiis_denominator_corrections, r.kdiis_fallbacks, r.kdiis_gradient_norm,
      r.energy, r.energy_change, r.gradient_norm, r.density_change,
      r.energy_correction, r.variational_energy, r.electrons,
      r.orthogonality_error, r.energy_diis_steps, r.diis_switches,
      r.simplex_partial_steps, r.simplex_fallback_steps, r.diis_switch_cycle,
      r.simplex_kkt_gap, r.soscf_gradient_norm, r.soscf_activation_cycle,
      r.soscf_starts, r.soscf_steps, r.soscf_trials, r.soscf_rejected,
      r.soscf_fallbacks, r.soscf_restarts, r.soscf_gap_corrections,
      r.newton_steps, r.newton_trials, r.newton_rejected, r.newton_fallbacks,
      r.newton_hessian_calls, r.newton_denominator_corrections,
      r.newton_roundoff_steps, r.newton_gradient_norm,
      r.newton_predicted_reduction, r.newton_actual_reduction, r.ooo_calls,
      r.ooo_fock_calls, r.ooo_steps, r.ooo_fallbacks, r.otr_calls,
      r.otr_updates, r.otr_objective_calls, r.ciah_micro_steps,
      r.ciah_keyframes, r.ciah_gradient_correction, r.smh_calls,
      r.smh_iterations, r.smh_model_builds, r.smh_sweeps, r.smh_rotations,
      r.smh_fallbacks, r.trah_iterations, r.trah_restarts, r.trah_radius,
      r.trah_ratio, r.dirac_preliminary_stages, r.dirac_preliminary_fock_calls,
      r.dirac_preliminary_iterations, r.newton_activations,
      r.newton_activation_cycle, r.newton_log_gradient_slope,
      r.initial_guess.atomic_calculations, r.initial_guess.exact_fock_calls,
      r.hamiltonian_preparation.atomic_calculations,
      r.hamiltonian_preparation.exact_fock_calls, r.point_group.active,
      r.point_group.group, r.point_group.convention, r.point_group.metric_error,
      r.point_group.core_error, r.point_group.workspace_bytes,
      r.otr_backend_info, r.converged, r.energy_corrected, r.diis_kind,
      r.ooo_backend_converged, r.dirac_preliminary_converged,
      r.newton_activation);
}
template <class Report>
struct SCFReportWireFor {
  std::array<std::uint64_t, 1 + std::tuple_size_v<decltype(SCFReportFields(
                                    std::declval<Report&>()))>>
      words{};
  void Encode(Report report) {
    words[0] = 1;
    std::size_t index = 1;
    const auto put = [&](auto value) {
      using T = decltype(value);
      if constexpr (std::same_as<T, double>) {
        words[index++] = std::bit_cast<std::uint64_t>(value);
      } else if constexpr (std::is_signed_v<T>) {
        words[index++] = std::bit_cast<std::uint64_t>(as<std::int64_t>(value));
      } else {
        words[index++] = as<std::uint64_t>(value);
      }
    };
    std::apply([&](auto&... field) { (put(field), ...); },
               SCFReportFields(report));
  }
  Report Decode() const {
    ArrayRequire(words[0] == 1, ArrayErrorCode::kCommunication);
    Report report;
    std::size_t index = 1;
    const auto get = [&]<class T>(T& value) {
      const auto word = words[index++];
      if constexpr (std::same_as<T, double>) {
        value = std::bit_cast<double>(word);
      } else if constexpr (std::same_as<T, bool>) {
        ArrayRequire(word <= 1, ArrayErrorCode::kCommunication);
        value = word;
      } else if constexpr (std::is_enum_v<T>) {
        ArrayRequire(std::in_range<std::underlying_type_t<T>>(word),
                     ArrayErrorCode::kCommunication);
        value = static_cast<T>(word);
      } else if constexpr (std::is_signed_v<T>) {
        const auto signed_word = std::bit_cast<std::int64_t>(word);
        ArrayRequire(std::in_range<T>(signed_word),
                     ArrayErrorCode::kCommunication);
        value = static_cast<T>(signed_word);
      } else {
        ArrayRequire(std::in_range<T>(word), ArrayErrorCode::kCommunication);
        value = static_cast<T>(word);
      }
    };
    std::apply([&](auto&... field) { (get(field), ...); },
               SCFReportFields(report));
    return report;
  }
};

using SCFReportWire = SCFReportWireFor<SCFReport>;

// Schema 2 has a fixed four-RHS capacity, independent of the JK backend.
enum class SCFJKHeaderWord : std::uint8_t {
  kSchema,
  kSequence,
  kOpcode,
  kRepresentation,
  kRightHandSides,
  kElements,
  kFlags,
  kSymmetry,
  kVersion = 11,
  kLevel = 15,
  kSize
};

// One collective service phase. Root runs the existing local SCF iterator;
// peers only build partial JK. The caller prepares the same local JK plan on
// every rank, with a local-only context, before constructing this service.
template <MpiArrayScalar T, class JK, auto default_level = nullptr>
class SCFJKService {
 public:
  using Level = decltype(default_level);
  SCFJKService(ExecutionContext& context, const AOFrame& frame, std::size_t rhs,
               JK& local, Allocator allocator,
               std::size_t byte_limit = kMaxAllocation,
               std::size_t other_live_bytes = 0)
      : context_(context), frame_(frame), rhs_(rhs), local_(local) {
    context_.Validate([&] {
      ArrayRequire(rhs > 0 && rhs <= kMaxRHS, ArrayErrorCode::kShape);
      ArrayRequire(frame == local_.Frame() && rhs == local_.RightHandSides(),
                   ArrayErrorCode::kLayout);
      tasks_ = TaskCount(default_level);
      count_ =
          ArrayMultiply(rhs, ArrayMultiply(frame.dimension, frame.dimension));
      if constexpr (requires { local_.OccupiedColumns(); }) {
        if (rhs <= 2) {
          columns_ = local_.OccupiedColumns();
        }
      }
      const auto fits = [&]() {
        const auto staging = ArrayMultiply(sizeof(T), StorageElements());
        return ArraySizeAdd(
                   other_live_bytes,
                   ArraySizeAdd(local_.PreparedBytes(),
                                ArraySizeAdd(sizeof(*this), staging))) <=
               std::min(byte_limit, context_.MemoryLimit());
      };
      if (columns_ && !fits()) {
        columns_ = 0;
      }
      ArrayRequire(fits(), ArrayErrorCode::kWorkspace);
    });
    std::array<std::uint64_t, 8 + BasisDigest{}.size()> words{
        1,
        ArrayMpiTypeTag<T>(),
        rhs_,
        frame.dimension,
        as<std::uint64_t>(frame.representation),
        as<std::uint64_t>(frame.layout),
        std::bit_cast<std::uint64_t>(frame.small_component_scale),
        tasks_};
    std::copy(frame.identity.begin(), frame.identity.end(), words.begin() + 8);
    context_.MatchWords(words);
    const std::array kernel{
        as<std::uint64_t>(local_.DirectTaskRepresentation())};
    context_.MatchWords(kernel);
    identity_ = local_.DirectTaskIdentity();
    std::array<std::uint64_t, BasisDigest{}.size()> task_words{};
    std::copy(identity_.begin(), identity_.end(), task_words.begin());
    context_.MatchWords(task_words);
    if (context_.MaxCount(!columns_)) {
      columns_ = 0;
    } else {
      context_.MatchWords(std::array{as<std::uint64_t>(columns_)});
    }
    context_.Validate(
        [&] { values_ = GtoAllocate<T>(allocator, StorageElements()); });
    context_.Validate([&] {
      for (std::size_t stage = 0; stage < kStages; ++stage) {
        auto& plan = partitions_[stage];
        const auto level = StageLevel(stage);
        plan.tasks = TaskCount(level);
        plan.range = {std::min(as<std::size_t>(context_.Rank()), plan.tasks),
                      plan.tasks, as<std::size_t>(context_.Size())};
        plan.local_batches = ExpectedBatches(plan.range, level);
        plan.global_batches = ExpectedBatches({0, plan.tasks}, level);
      }
    });
    Select(default_level);
    for (std::size_t h = 0; h < rhs_; ++h) {
      densities_[h] = {frame_, Matrix(0, h).AsConst()};
      outputs_[h] = {Matrix(1, h), Matrix(2, h)};
    }
  }
  SCFJKService(const SCFJKService&) = delete;
  SCFJKService& operator=(const SCFJKService&) = delete;
  ~SCFJKService() = default;

  std::size_t OccupiedColumns() const {
    return columns_;
  }
  std::size_t PreparedBytes() const {
    return ArraySizeAdd(local_.PreparedBytes(),
                        ArraySizeAdd(sizeof(*this), values_.Bytes()));
  }
  std::size_t ExternalPayloadBytes() const {
    return local_.ExternalPayloadBytes();
  }
  JKTaskRange LocalTasks() const {
    return range_;
  }
  std::size_t Requests() const {
    return requests_;
  }
  double LocalComputeSeconds() const {
    return compute_seconds_;
  }

  // Collective. The callback runs only on root and may issue any number of
  // synchronous Compute calls. A root-local failure between calls sends Fail;
  // a request failure has already been coordinated and sends no second header.
  template <class Root>
  void Run(Root&& root) {
    context_.Require(state_ == State::kPrepared, ArrayErrorCode::kLayout);
    state_ = State::kReady;
    if (context_.Rank() == 0) {
      try {
        std::forward<Root>(root)(*this);
        Header(Opcode::kFinish);
        Exchange();
      } catch (...) {
        if (state_ == State::kReady) {
          auto code = ArrayErrorCode::kBackend;
          try {
            throw;
          } catch (const ArrayError& error) {
            code = error.Code();
          } catch (const std::bad_alloc&) {
            code = ArrayErrorCode::kWorkspace;
          } catch (...) {
            code = ArrayErrorCode::kBackend;
          }
          Header(Opcode::kFail);
          header_[std::to_underlying(kFlags)] = as<std::uint64_t>(code);
          Exchange();
        }
        throw;
      }
    } else {
      for (;;) {
        const auto opcode = Exchange();
        if (opcode != Opcode::kBuildJK) {
          break;
        }
        Request();
      }
    }
  }

  JKReport Compute(std::span<const DensityView<T>> densities,
                   std::span<const JKOutput<T>> outputs, bool with_j = true,
                   bool with_k = true, GtoWrite write = GtoWrite::kAssign,
                   Level level = default_level) {
    context_.CheckThread();
    ArrayRequire(context_.Rank() == 0 && state_ == State::kReady,
                 ArrayErrorCode::kLayout);
    CheckJKBindings(frame_, rhs_, densities, outputs, with_j, with_k, write);
    (void)Stage(level);
    for (std::size_t h = 0; h < rhs_; ++h) {
      ArrayCheckScratch(values_.Span(), densities[h].matrix);
      for (std::size_t part = 0; part < 2; ++part) {
        if (part == 0 ? with_j : with_k) {
          const auto out = part == 0 ? outputs[h].j : outputs[h].k;
          ArrayCheckScratch(values_.Span(), out);
          ArrayCheckScratch(std::span(this, 1), out);
        }
      }
    }
    if (!with_j && !with_k) {
      return {};
    }
    const Timer<> timer;
    if (context_.Size() == 1) {
      // No publication buffers are needed without a remote consumer.
      state_ = State::kRequest;
      try {
        JKReport report;
        context_.Validate([&] {
          ArrayRequire(local_.DirectTaskIdentity() == identity_,
                       ArrayErrorCode::kLayout);
          if constexpr (std::same_as<Level, std::nullptr_t>) {
            report = local_.Compute(densities, outputs, with_j, with_k, write);
          } else {
            report = local_.Compute(densities, outputs, with_j, with_k, write,
                                    level);
          }
          ArrayRequire(report.integral_batches ==
                           partitions_[Stage(level)].global_batches,
                       ArrayErrorCode::kBackend);
        });
        ++requests_;
        compute_seconds_ += report.wall_seconds;
        state_ = State::kReady;
        report.wall_seconds = timer.Elapsed().wall;
        return report;
      } catch (...) {
        state_ = State::kFailed;
        throw;
      }
    }
    Header(Opcode::kBuildJK);
    header_[std::to_underlying(kFlags)] = (with_j ? 1 : 0) | (with_k ? 2 : 0);
    if constexpr (!std::same_as<Level, std::nullptr_t>) {
      header_[std::to_underlying(kLevel)] = as<std::uint64_t>(level);
    }
    for (std::size_t h = 0; h < rhs_; ++h) {
      CopyInto(densities[h].matrix, Matrix(0, h));
      header_[std::to_underlying(kSymmetry) + h] =
          as<std::uint64_t>(densities[h].symmetry);
      header_[std::to_underlying(kVersion) + h] = densities[h].version;
    }
    // The optional compact density uses flags 4 and 8 for occupations 1 and
    // 2. General densities continue to use the original wire representation.
    if (columns_ && std::ranges::all_of(densities, [&](const auto& d) {
          return d.occupied && d.occupied->columns.shape()[1] <= columns_ &&
                 d.occupied->weight == densities.front().occupied->weight;
        })) {
      for (auto h = 0UZ; h < rhs_; ++h) {
        densities[h].occupied->PackInto(Columns(h));
      }
      header_[std::to_underlying(kFlags)] |=
          densities.front().occupied->weight == 1 ? 4 : 8;
    }
    Exchange();
    auto report = Request();
    const T beta = write == GtoWrite::kAccumulate ? T{1} : T{};
    for (std::size_t h = 0; h < rhs_; ++h) {
      if (with_j) {
        CopyInto(Matrix(1, h).AsConst(), outputs[h].j, T{1}, beta);
      }
      if (with_k) {
        CopyInto(Matrix(2, h).AsConst(), outputs[h].k, T{1}, beta);
      }
    }
    report.integral_batches = partitions_[Stage(level)].global_batches;
    if constexpr (!std::same_as<Level, std::nullptr_t>) {
      report.shell_quartets = local_.DirectShellQuartets(level);
    }
    report.wall_seconds = timer.Elapsed().wall;
    return report;
  }

 private:
  enum class Opcode : std::uint8_t { kBuildJK, kFinish, kFail };
  enum class State : std::uint8_t {
    kPrepared,
    kReady,
    kRequest,
    kFinished,
    kFailed
  };
  using enum SCFJKHeaderWord;
  static constexpr std::size_t kMaxRHS =
      std::to_underlying(kVersion) - std::to_underlying(kSymmetry);
  // Keep the field offsets fixed when extending the density payload.
  static_assert(std::to_underlying(kFlags) == 6 &&
                std::to_underlying(kSymmetry) == 7 &&
                std::to_underlying(kVersion) == 11 &&
                std::to_underlying(kLevel) == 15 &&
                std::to_underlying(kSize) == 16);
  static constexpr std::size_t kStages = [] {
    if constexpr (std::same_as<Level, std::nullptr_t>) {
      return 1UZ;
    } else {
      return as<std::size_t>(default_level) + 1;
    }
  }();
  static_assert(kStages <= 3);
  static std::size_t Stage(Level level) {
    if constexpr (std::same_as<Level, std::nullptr_t>) {
      return 0;
    } else {
      const auto stage = as<std::size_t>(level);
      ArrayRequire(stage < kStages, ArrayErrorCode::kShape);
      return stage;
    }
  }
  static Level StageLevel(std::size_t stage) {
    if constexpr (std::same_as<Level, std::nullptr_t>) {
      return nullptr;
    } else {
      return as<Level>(stage);
    }
  }
  std::size_t TaskCount(Level level) const {
    if constexpr (std::same_as<Level, std::nullptr_t>) {
      if constexpr (requires { local_.TaskCount(); }) {
        return local_.TaskCount();
      } else {
        return local_.DirectTaskCount();
      }
    } else {
      if constexpr (requires { local_.TaskCount(level); }) {
        return local_.TaskCount(level);
      } else {
        return local_.DirectTaskCount(level);
      }
    }
  }
  std::size_t ExpectedBatches(JKTaskRange range, Level level) const {
    if constexpr (std::same_as<Level, std::nullptr_t>) {
      if constexpr (requires { local_.TaskBatches(range); }) {
        return local_.TaskBatches(range);
      } else {
        return range.Count();
      }
    } else {
      if constexpr (requires { local_.TaskBatches(range, level); }) {
        return local_.TaskBatches(range, level);
      } else {
        return local_.DirectTaskBatches(range, level);
      }
    }
  }
  void Select(Level level) {
    const auto& plan = partitions_[Stage(level)];
    tasks_ = plan.tasks;
    range_ = plan.range;
  }
  Level RequestLevel() const {
    if constexpr (std::same_as<Level, std::nullptr_t>) {
      ArrayRequire(header_[std::to_underlying(kLevel)] == 0,
                   ArrayErrorCode::kCommunication);
      return nullptr;
    } else {
      static_assert(std::is_enum_v<Level>);
      ArrayRequire(std::in_range<std::underlying_type_t<Level>>(
                       header_[std::to_underlying(kLevel)]),
                   ArrayErrorCode::kCommunication);
      return static_cast<Level>(header_[std::to_underlying(kLevel)]);
    }
  }
  NDArray<T, 2> Matrix(std::size_t part, std::size_t h) {
    const auto n = frame_.dimension, square = count_ / rhs_;
    return {values_.Span().subspan(part * count_ + h * square, square), {n, n}};
  }
  std::size_t StorageElements() const {
    return ArraySizeAdd(
        ArrayMultiply(3, count_),
        context_.Size() == 1
            ? 0
            : ArrayProduct(std::array{rhs_, frame_.dimension, columns_}));
  }
  NDArray<T, 2> Columns(std::size_t h) {
    const auto block = frame_.dimension * columns_;
    return {values_.Span().subspan(3 * count_ + h * block, block),
            {frame_.dimension, columns_}};
  }
  void Header(Opcode opcode) {
    ArrayRequire(sequence_ < std::numeric_limits<std::uint64_t>::max() -
                                 (opcode == Opcode::kFail ? 0 : 1),
                 ArrayErrorCode::kOverflow);
    header_ = {3,
               sequence_,
               as<std::uint64_t>(opcode),
               as<std::uint64_t>(frame_.representation),
               rhs_,
               count_};
  }
  Opcode Exchange() {
    state_ = State::kRequest;
    try {
      context_.Broadcast(std::span(header_), 0);
      context_.Validate([&] {
        ArrayRequire(header_[std::to_underlying(kSchema)] == 3 &&
                         header_[std::to_underlying(kSequence)] == sequence_ &&
                         header_[std::to_underlying(kOpcode)] <=
                             as<std::uint64_t>(Opcode::kFail) &&
                         header_[std::to_underlying(kRepresentation)] ==
                             as<std::uint64_t>(frame_.representation) &&
                         header_[std::to_underlying(kRightHandSides)] == rhs_ &&
                         header_[std::to_underlying(kElements)] == count_,
                     ArrayErrorCode::kCommunication);
        if (as<Opcode>(header_[std::to_underlying(kOpcode)]) ==
            Opcode::kBuildJK) {
          const auto flags = header_[std::to_underlying(kFlags)];
          ArrayRequire((flags & 3) && flags <= (columns_ ? 11 : 3),
                       ArrayErrorCode::kCommunication);
          ArrayRequire(local_.DirectTaskIdentity() == identity_,
                       ArrayErrorCode::kLayout);
          Select(RequestLevel());
          for (std::size_t h = 0; h < rhs_; ++h) {
            ArrayRequire(header_[std::to_underlying(kSymmetry) + h] <=
                             as<std::uint64_t>(DensitySymmetry::kHermitian),
                         ArrayErrorCode::kCommunication);
          }
        } else if (as<Opcode>(header_[std::to_underlying(kOpcode)]) ==
                   Opcode::kFail) {
          ArrayRequire(header_[std::to_underlying(kFlags)] <=
                           as<std::uint64_t>(ArrayErrorCode::kTopology),
                       ArrayErrorCode::kCommunication);
        }
      });
      ++sequence_;
      const auto opcode = as<Opcode>(header_[std::to_underlying(kOpcode)]);
      if (opcode == Opcode::kFail) {
        throw ArrayError(
            as<ArrayErrorCode>(header_[std::to_underlying(kFlags)]));
      }
      if (opcode == Opcode::kFinish) {
        state_ = State::kFinished;
      }
      return opcode;
    } catch (...) {
      state_ = State::kFailed;
      throw;
    }
  }
  void ReduceJK(bool with_j, bool with_k, bool projected) {
    const auto reduce = [&](std::span<T> data) {
      context_.ReduceSum(std::span<const T>(data),
                         context_.Rank() == 0 ? data : std::span<T>{}, 0);
    };
    if constexpr (std::same_as<JK, RkbJKWorkspace>) {
      if (projected && with_j && with_k && rhs_ == 1) {
        // For D=w C C† and Hermitian B_Q, Tr(B_Q D) is real. J and K
        // therefore have four Hermitian diagonal blocks; only K has LS.
        // Four lower triangles plus LS fit in the consumed density (n>=2).
        const auto j = Matrix(1, 0), k = Matrix(2, 0);
        const auto n = frame_.dimension / 2;
        const std::array parts{SpinorBlock(j, 0, 0), SpinorBlock(j, 1, 1),
                               SpinorBlock(k, 0, 0), SpinorBlock(k, 1, 1),
                               SpinorBlock(k, 0, 1)};
        auto* const packed = values_.Span().data();
        const auto transfer = [&]<bool pack>() {
          auto* p = packed;
          for (auto h = 0UZ; h < parts.size(); ++h) {
            const auto dst = parts[h];
            const auto stride = dst.strides()[0];
            for (auto i = 0UZ; i < n; ++i) {
              auto* row = dst.data() + as<std::ptrdiff_t>(i) * stride;
              const auto width = h + 1 == parts.size() ? n : i + 1;
              if constexpr (pack) {
                std::copy_n(row, width, p);
              } else {
                std::copy_n(p, width, row);
                if (h + 1 < parts.size()) {
                  for (auto l = 0UZ; l < i; ++l) {
                    dst.data()[as<std::ptrdiff_t>(l) * stride +
                               as<std::ptrdiff_t>(i)] = ArrayConjugate(p[l]);
                  }
                }
              }
              p += width;
            }
          }
          return as<std::size_t>(p - packed);
        };
        reduce(values_.Span().first(transfer.template operator()<true>()));
        if (context_.Rank() == 0) {
          transfer.template operator()<false>();
          CopyInto(parts.back().Adjoint(), SpinorBlock(k, 1, 0));
        }
        return;
      }
    }
    reduce(values_.Span().subspan((with_j ? 1 : 2) * count_,
                                  (with_j && with_k ? 2 : 1) * count_));
  }
  JKReport Request() {
    try {
      const bool with_j = header_[std::to_underlying(kFlags)] & 1,
                 with_k = header_[std::to_underlying(kFlags)] & 2;
      for (std::size_t h = 0; h < rhs_; ++h) {
        densities_[h].symmetry =
            as<DensitySymmetry>(header_[std::to_underlying(kSymmetry) + h]);
        densities_[h].version = header_[std::to_underlying(kVersion) + h];
      }
      const auto weight = header_[std::to_underlying(kFlags)] >> 2;
      if (weight) {
        context_.Broadcast(values_.Span().subspan(3 * count_), 0);
      } else {
        context_.Broadcast(values_.Span().first(count_), 0);
      }
      JKReport report;
      context_.Validate([&] {
        auto inputs = std::span(densities_).first(rhs_);
        std::array<JKOccupied<T>, kMaxRHS> occupied;
        if (weight) {
          for (auto h = 0UZ; h < rhs_; ++h) {
            const auto c = Columns(h).AsConst();
            occupied[h] = {c, as<double>(weight)};
            inputs[h].occupied = &occupied[h];
            if (context_.Rank() != 0) {
              const auto w =
                  Matrix(1, h).SliceAxis(1, NDArraySlice::Range(0, columns_));
              CopyInto(c, w, T(occupied[h].weight));
              const BlasThreadScope serial(1);
              MatmulInto(w, c.Adjoint(), Matrix(0, h));
            }
          }
        }
        const auto outputs = std::span(outputs_).first(rhs_);
        if constexpr (std::same_as<Level, std::nullptr_t>) {
          report = local_.Compute(inputs, outputs, with_j, with_k,
                                  GtoWrite::kAssign, range_);
        } else {
          report = local_.Compute(inputs, outputs, with_j, with_k,
                                  GtoWrite::kAssign, RequestLevel(), range_);
        }
        for (auto& d : inputs) {
          d.occupied = nullptr;
        }
        ArrayRequire(report.integral_batches ==
                         partitions_[Stage(RequestLevel())].local_batches,
                     ArrayErrorCode::kBackend);
      });
      ReduceJK(with_j, with_k, weight != 0);
      ++requests_;
      compute_seconds_ += report.wall_seconds;
      state_ = State::kReady;
      return report;
    } catch (...) {
      state_ = State::kFailed;
      throw;
    }
  }
  ExecutionContext& context_;
  AOFrame frame_;
  std::size_t rhs_, count_ = 0, tasks_ = 0, requests_ = 0, columns_ = 0;
  JK& local_;
  Buffer<T> values_;
  JKTaskRange range_;
  struct Partition {
    JKTaskRange range;
    std::size_t tasks = 0, local_batches = 0, global_batches = 0;
  };
  std::array<Partition, kStages> partitions_{};
  std::array<DensityView<T>, kMaxRHS> densities_;
  std::array<JKOutput<T>, kMaxRHS> outputs_;
  std::array<std::uint64_t, std::to_underlying(kSize)> header_{};
  BasisDigest identity_{};
  std::uint64_t sequence_ = 0;
  double compute_seconds_ = 0;
  State state_ = State::kPrepared;
};

// prepare calls ready(frame, workspace, root_continuation) once. Root enters
// preparation through its local iterator, preserving initial-state snapshots.
template <MpiArrayScalar T, auto level = nullptr, class Prepare>
void WithSCFJKService(ExecutionContext& context, const AOFrame& frame,
                      std::size_t rhs, Allocator allocator,
                      std::size_t byte_limit, std::size_t other_live_bytes,
                      Prepare&& prepare) {
  bool entered = false, admitted = false, completed = false, valid = true;
  auto code = ArrayErrorCode::kBackend;
  try {
    std::forward<Prepare>(prepare)(
        [&](const AOFrame& actual, auto& workspace, auto&& root) {
          if (entered) {
            valid = false;
            code = ArrayErrorCode::kLayout;
            ArrayRequire(false, code);
          }
          entered = true;
          // Matches the failed/missing preparation branch on other ranks.
          context.Require(true);
          admitted = true;
          context.Validate(
              [&] { ArrayRequire(actual == frame, ArrayErrorCode::kLayout); });
          SCFJKService<T, std::remove_reference_t<decltype(workspace)>, level>
              service(context, frame, rhs, workspace, allocator, byte_limit,
                      other_live_bytes);
          SCFReport report;
          service.Run([&](auto& jk) { report = root(actual, jk); });
          completed = true;
          return report;
        });
  } catch (const ArrayError& error) {
    valid = false;
    code = error.Code();
  } catch (const std::bad_alloc&) {
    valid = false;
    code = ArrayErrorCode::kWorkspace;
  } catch (...) {
    valid = false;
  }
  if (!entered) {
    context.Require(false, valid ? ArrayErrorCode::kLayout : code);
  }
  // Failed admission was already common; do not enter a second collective.
  ArrayRequire(admitted, code);
  context.Require(valid && completed, valid ? ArrayErrorCode::kLayout : code);
}

}  // namespace autoqc
#endif  // AUTOQC_SCF_COLLECTIVE_HPP
