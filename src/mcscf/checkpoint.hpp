#ifndef AUTOQC_MCSCF_CHECKPOINT_HPP
#define AUTOQC_MCSCF_CHECKPOINT_HPP

#include "mol/basis.hpp"
#include "utils/cast.hpp"

#if defined(AUTOQC_USE_HDF5)
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <ios>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
#include <stdlib.h>
#include <unistd.h>
#endif

#include "mcscf/states.hpp"
#include "scf/iteration.hpp"
#include "scf/symmetry_state.hpp"
#include "utils/checkpoint.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"

namespace autoqc {

template <std::size_t n, LapackScalar T>
struct MCSCFResult;

struct MCSCFCheckpointOutput {
  ScratchSession& session;
  ScratchPath& path;
  std::string_view name = "mcscf.chk";
  std::uint64_t generation = 1;
  std::size_t io_bytes = 64UZ * 1024;
};

// Native serialization needs a seekable byte stream. Use a private file in
// the caller's scratch and move it in bounded blocks through HDF5.
class MCSCFCheckpointSpool {
 public:
  MCSCFCheckpointSpool(ExecutionContext& context, std::string_view scratch)
      : owner_(context.Rank() == 0) {
    context.Validate([&] {
      if (!owner_) {
        return;
      }
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      ScratchPath path;
      path.Assign(scratch);
      path.Component("autoqc-mps-XXXXXX");
      std::ranges::copy(path.View(), name_.begin());
      const auto fd = mkstemp(name_.data());
      ArrayRequire(fd >= 0, ArrayErrorCode::kBackend);
      if (close(fd) != 0) {
        std::remove(name_.data());
        throw ArrayError(ArrayErrorCode::kBackend);
      }
#else
      (void)scratch;
      throw ArrayError(ArrayErrorCode::kBackend);
#endif
    });
    context.Broadcast(std::as_writable_bytes(std::span(name_)), 0);
  }

  MCSCFCheckpointSpool(const MCSCFCheckpointSpool&) = delete;
  MCSCFCheckpointSpool& operator=(const MCSCFCheckpointSpool&) = delete;
  ~MCSCFCheckpointSpool() {
    if (owner_) {
      std::remove(name_.data());
    }
  }

  const char* Path() const {
    return name_.data();
  }

 private:
  bool owner_;
  std::array<char, 4096> name_{};
};

// The saved AO coefficients are interpreted relative to the same SCF
// Hamiltonian, symmetry convention and reference gauge.
template <LapackScalar T>
auto MCSCFCheckpointIdentity(const SCFResult<T>& reference) {
  BasisHash hash;
  hash.Text("autoqc-mcscf-reference-v1");
  for (const auto& digest : {reference.Identity(), reference.Frame().identity,
                             reference.Molecule().View().state_hash}) {
    for (auto byte : digest) {
      hash.Byte(byte);
    }
  }
  const auto rank = reference.Report().rank;
  hash.Word(rank);
  hash.Word(reference.Channels());
  for (auto word : reference.PointGroupState().Words()) {
    hash.Word(word);
  }
  const auto feed = [&](auto values) {
    for (auto x : values) {
      // This schema encodes even the energies and occupations in the MO scalar
      // type.
      hash.Scalar(as<T>(x));
    }
  };
  feed(reference.Hcore().Storage());
  feed(reference.Overlap().Storage());
  for (auto channel = 0UZ; channel < reference.Channels(); ++channel) {
    const auto coefficients = reference.Coefficients(channel);
    for (auto p = 0UZ; p < coefficients.shape()[0]; ++p) {
      feed(coefficients.Storage().subspan(p * coefficients.shape()[1], rank));
    }
    feed(reference.Energies(channel));
    feed(reference.Occupations(channel));
  }
  return hash.Finish();
}

template <class Result>
auto MCSCFCheckpointHeader(const Result& result) {
  return std::array<std::uint64_t, 8>{
      0x4151434d43534346, 1, result.closed, result.frozen,
      result.active_electrons,
      // Preserve old SU(2) and spinor records. A projection is not a total
      // spin.
      as<std::uint64_t>(result.active_backend) |
          (as<std::uint64_t>(result.ci_basis == MCSCFCIBasis::kSz) << 32),
      as<std::uint64_t>(result.integral_backend),
      std::bit_cast<std::uint64_t>(result.light_speed)};
}

inline auto MCSCFCheckpointLevel(const MCSCFLevel& level) {
  return std::array<std::uint64_t, 6>{
      level.target.irrep,
      level.target.index,
      level.target.twice_spin.value_or(
          std::numeric_limits<std::uint16_t>::max()),
      level.partner_irrep,
      level.multiplicity,
      std::bit_cast<std::uint64_t>(level.member_weight)};
}

// Field order is part of the logical checkpoint schema.
template <class Root>
auto MCSCFCheckpointRoot(const Root& root) {
  return std::array<std::uint64_t, 5>{
      std::bit_cast<std::uint64_t>(root.energy),
      std::bit_cast<std::uint64_t>(root.residual),
      std::bit_cast<std::uint64_t>(root.fidelity), root.sector_root,
      root.subspace_size};
}

template <std::size_t n>
auto MCSCFCheckpointNames() {
  std::array<std::array<char, 32>, n> names{};
  for (auto i = 0UZ; i < n; ++i) {
    const auto prefix = std::string_view("state-");
    std::ranges::copy(prefix, names[i].begin());
    std::to_chars(names[i].data() + prefix.size(), names[i].data() + 31, i);
  }
  return names;
}

template <bool restore, std::size_t n, class Result, class U, class Transfer>
void TransferMCSCFCheckpoint(Result& result,
                             const std::array<MCSCFLevel, n>& levels,
                             const std::array<std::array<char, 32>, n>& names,
                             NDArray<U, 2> orbitals, ExecutionContext& context,
                             Allocator allocator, Transfer&& transfer) {
  const auto words = result.reference.PointGroupState().Words();
  Buffer<std::uint64_t> columns, group;
  const auto header = MCSCFCheckpointHeader(result);
  const auto identity =
      SCFOrbitalDigestWords(MCSCFCheckpointIdentity(result.reference));
  std::array<std::uint64_t, 6 * n> targets{};
  std::array<std::uint64_t, 5 * n> reports{};
  for (auto i = 0UZ; i < n; ++i) {
    std::ranges::copy(MCSCFCheckpointLevel(levels[i]),
                      std::span(targets).subspan(6 * i).begin());
    std::ranges::copy(MCSCFCheckpointRoot(result.roots[i]),
                      std::span(reports).subspan(5 * i).begin());
  }
  auto saved_targets = targets;
  auto saved_identity = identity;
  auto saved_header = header;
  context.Validate([&] {
    columns =
        AllocateSolverBuffer<std::uint64_t>(allocator, result.occupied.Size());
    group = AllocateSolverBuffer<std::uint64_t>(allocator, words.size());
    std::ranges::copy(result.occupied.Span(), columns.Span().begin());
    std::ranges::copy(words, group.Span().begin());
  });
  const auto all = [&](std::string_view name, std::span<std::uint64_t> items) {
    transfer(name, NDArray<std::uint64_t, 1>(items, {items.size()}));
  };
  all("header", saved_header);
  all("reference", saved_identity);
  all("site_order", columns.Span());
  all("point_group", group.Span());
  transfer("targets", NDArray<std::uint64_t, 2>(saved_targets, {n, 6}));
  if constexpr (restore) {
    // The former STP default used the same determinant addresses.
    if (result.ci_basis != MCSCFCIBasis::kSz &&
        result.active_backend == MCSCFActiveBackend::kCASSCF &&
        saved_header[5] == as<std::uint64_t>(MCSCFActiveBackend::kSTP)) {
      saved_header[5] = header[5];
    }
    context.Require(
        saved_header == header && saved_identity == identity &&
            saved_targets == targets &&
            std::ranges::equal(columns.Span(), result.occupied.Span()) &&
            std::ranges::equal(group.Span(), words),
        ArrayErrorCode::kLayout);
  }
  transfer("orbitals", orbitals);
  transfer("roots", NDArray<std::uint64_t, 2>(reports, {n, 5}));
  for (auto i = 0UZ; i < n; ++i) {
    auto& values = result.coefficients[i];
    transfer(names[i].data(), NDArray<U, 1>(values.Span(), {values.Size()}));
  }
  if constexpr (restore) {
    context.Validate([&] {
      for (auto i = 0UZ; i < n; ++i) {
        const auto report = std::span(reports).subspan(5 * i, 5);
        auto& root = result.roots[i];
        root.level = levels[i];
        root.energy = std::bit_cast<double>(report[0]);
        root.residual = std::bit_cast<double>(report[1]);
        root.fidelity = std::bit_cast<double>(report[2]);
        root.sector_root = report[3];
        root.subspace_size = report[4];
        double norm = 0.;
        for (auto x : result.coefficients[i].Span()) {
          norm += std::norm(x);
        }
        const bool mps = result.coefficients[i].Size() == 0;
        const bool quality =
            mps ? std::isnan(root.residual)
                : std::isfinite(root.residual) && root.residual >= 0.;
        ArrayRequire(std::isfinite(root.energy) && quality &&
                         root.fidelity > .5 && root.fidelity <= 1. + 1e-10 &&
                         root.subspace_size > 0 &&
                         (mps || std::abs(norm - 1.) < 1e-8),
                     ArrayErrorCode::kNumeric);
      }
    });
  }
}

template <bool native, LapackScalar T, std::size_t n>
auto MCSCFCheckpointArrays(const MCSCFResult<n, T>& result,
                           const std::array<std::array<char, 32>, n>& names,
                           std::size_t mps_bytes = 0) {
  const auto points = result.reference.PointGroupState().Words().size();
  std::array<CheckpointArraySpec, 7 + n + (native ? 2 : 0)> specs{
      CheckpointArray<std::uint64_t, 1>("header", {8}),
      CheckpointArray<std::uint64_t, 1>("reference", {4}),
      CheckpointArray<std::uint64_t, 1>("site_order", {result.occupied.Size()}),
      CheckpointArray<std::uint64_t, 1>("point_group", {points}),
      CheckpointArray<std::uint64_t, 2>("targets", {n, 6}),
      CheckpointArray<T, 2>("orbitals", {result.reference.Frame().dimension,
                                         result.reference.Report().rank}),
      CheckpointArray<std::uint64_t, 2>("roots", {n, 5})};
  for (auto i = 0UZ; i < n; ++i) {
    specs[7 + i] =
        CheckpointArray<T, 1>(names[i].data(), {result.coefficients[i].Size()});
  }
  if constexpr (native) {
    specs[7 + n] = CheckpointArray<std::uint64_t, 1>("mps-digest", {4});
    specs[8 + n] = CheckpointArray<std::byte, 1>("mps", {mps_bytes});
  }
  return specs;
}

template <std::size_t n, LapackScalar T, class Solver = std::nullptr_t>
ScratchPath SaveMCSCFCheckpoint(ScratchSession& session,
                                const MCSCFResult<n, T>& result,
                                std::string_view name = "mcscf.chk",
                                std::uint64_t generation = 1,
                                std::size_t io_bytes = 64UZ * 1024,
                                Solver* solver = nullptr) {
  constexpr bool kNative = !std::same_as<Solver, std::nullptr_t>;
  auto& context = session.Context();
  const auto& molecule = result.reference.Molecule();
  const auto limit = std::min(molecule.MaxMemoryBytes(), context.MemoryLimit());
  auto live = ArraySizeAdd(result.reference.Bytes(), result.occupied.Bytes());
  live = ArraySizeAdd(live, result.frame ? result.frame->Bytes() : 0);
  std::array<MCSCFLevel, n> levels{};
  context.Validate([&] {
    if constexpr (kNative) {
      ArrayRequire(solver && solver->MatchesAcceptedMPSVersion(
                                 context, result.native_mps_version),
                   ArrayErrorCode::kLayout);
      live = ArraySizeAdd(live, solver->StackBytes());
    }
    for (auto i = 0UZ; i < n; ++i) {
      ArrayRequire((result.coefficients[i].Size() != 0) != kNative,
                   ArrayErrorCode::kBackend);
      live = ArraySizeAdd(live, result.coefficients[i].Bytes());
      levels[i] = result.roots[i].level;
    }
    ArrayRequire(result.active_evaluations > 0 && live <= limit,
                 ArrayErrorCode::kWorkspace);
  });
  BudgetAllocator budget(molecule.GetAllocator(), limit - live);
  const auto resource = budget.GetAllocator();
  std::optional<MCSCFCheckpointSpool> spool;
  Buffer<char> buffer;
  std::size_t mps_bytes = 0;
  std::ifstream mps;
  if constexpr (kNative) {
    spool.emplace(context, session.Directory());
    context.Validate(
        [&] { buffer = AllocateSolverBuffer<char>(resource, io_bytes); });
    std::ofstream output;
    context.Validate([&] {
      if (!context.Rank()) {
        output.open(spool->Path(), std::ios::binary | std::ios::trunc);
        ArrayRequire(as<bool>(output), ArrayErrorCode::kBackend);
      }
    });
    solver->SaveAcceptedMPS(output, buffer.Span());
    context.Validate([&] {
      if (!context.Rank()) {
        output.close();
        ArrayRequire(as<bool>(output), ArrayErrorCode::kBackend);
        mps.open(spool->Path(), std::ios::binary | std::ios::ate);
        const auto bytes = as<std::streamoff>(mps.tellg());
        ArrayRequire(bytes > 0 && std::in_range<std::size_t>(bytes),
                     ArrayErrorCode::kBackend);
        mps_bytes = static_cast<std::size_t>(bytes);
        mps.seekg(0);
      }
    });
    context.Broadcast(std::span(&mps_bytes, 1), 0);
  }
  const auto names = MCSCFCheckpointNames<n>();
  const auto specs = MCSCFCheckpointArrays<kNative>(result, names, mps_bytes);
  CheckpointPlan plan(session, resource, name, specs, HdfBackend::kAuto, true);
  auto writer = plan.Begin(generation);
  try {
    const auto write = [&]<class V, std::size_t r>(std::string_view id,
                                                   NDArray<V, r> view) {
      IOPlan<std::remove_const_t<V>, r> io(context, resource, io_bytes);
      writer.WriteBlock(id, std::array<std::size_t, r>{},
                        context.Rank() ? NDArray<V, r>{} : view, io);
    };
    TransferMCSCFCheckpoint<false>(result, levels, names, result.Coefficients(),
                                   context, resource, write);
    if constexpr (kNative) {
      IOPlan<std::byte, 1> io(context, resource, io_bytes);
      BasisHash hash;
      writer.WriteByteStream(
          "mps", std::as_writable_bytes(buffer.Span()), io, [&](auto bytes) {
            mps.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
            ArrayRequire(as<bool>(mps), ArrayErrorCode::kBackend);
            for (auto byte : bytes) {
              hash.Byte(std::to_integer<std::uint8_t>(byte));
            }
          });
      const auto digest = SCFOrbitalDigestWords(hash.Finish());
      write("mps-digest",
            NDArray<const std::uint64_t, 1>(digest, {digest.size()}));
    }
    writer.Commit();
  } catch (...) {
    writer.Abort();
    plan.DiscardStaging();
    throw;
  }
  ScratchPath path;
  path.Assign(plan.Path());
  return path;
}

template <std::size_t n, LapackScalar T, class Solver = std::nullptr_t>
void LoadMCSCFCheckpoint(std::string_view path, MCSCFResult<n, T>& result,
                         const std::array<MCSCFLevel, n>& levels,
                         NDArray<T, 2> orbitals, ExecutionContext& context,
                         Allocator resource, Solver* solver = nullptr) {
  constexpr bool kNative = !std::same_as<Solver, std::nullptr_t>;
  const auto names = MCSCFCheckpointNames<n>();
  const auto specs = MCSCFCheckpointArrays<kNative>(result, names);
  const bool shared = context.Size() > 1;
  CheckpointReader reader(
      context, resource, path, specs,
      {.scope = shared ? StorageScope::kShared : StorageScope::kSerial,
       .allow_root_streaming = shared,
       .shared_path = shared},
      0, {}, nullptr,
      kNative ? CheckpointReadMode::kDiscoverShapes
              : CheckpointReadMode::kExact);
  try {
    const auto entries = reader.Entries();
    if constexpr (kNative) {
      context.Require(solver && entries.size() == specs.size() &&
                          entries.back().shape[0] > 0,
                      ArrayErrorCode::kLayout);
      for (auto i = 0UZ; i + 1 < specs.size(); ++i) {
        context.Require(entries[i].shape == specs[i].shape,
                        ArrayErrorCode::kLayout);
      }
    }
    const auto read = [&]<class V, std::size_t r>(std::string_view id,
                                                  NDArray<V, r> view) {
      IOPlan<V, r> io(context, resource, 64UZ * 1024);
      reader.ReadBlockInto(id, std::array<std::size_t, r>{},
                           context.Rank() ? NDArray<V, r>{} : view, io);
      context.Broadcast(view.Storage(), 0);
    };
    TransferMCSCFCheckpoint<true>(result, levels, names, orbitals, context,
                                  resource, read);
    if constexpr (kNative) {
      MCSCFCheckpointSpool spool(context, solver->MPSScratch());
      std::array<std::uint64_t, 4> digest{};
      read("mps-digest", NDArray<std::uint64_t, 1>(digest, {digest.size()}));
      Buffer<char> buffer;
      std::ofstream output;
      constexpr auto kBytes = 64UZ * 1024;
      context.Validate([&] {
        buffer = AllocateSolverBuffer<char>(resource, kBytes);
        if (!context.Rank()) {
          output.open(spool.Path(), std::ios::binary | std::ios::trunc);
          ArrayRequire(as<bool>(output), ArrayErrorCode::kBackend);
        }
      });
      IOPlan<std::byte, 1> io(context, resource, kBytes);
      BasisHash hash;
      reader.ReadByteStream(
          "mps", std::as_writable_bytes(buffer.Span()), io, [&](auto bytes) {
            output.write(reinterpret_cast<const char*>(bytes.data()),
                         bytes.size());
            ArrayRequire(as<bool>(output), ArrayErrorCode::kBackend);
            for (auto byte : bytes) {
              hash.Byte(std::to_integer<std::uint8_t>(byte));
            }
          });
      context.Validate([&] {
        if (!context.Rank()) {
          output.close();
          ArrayRequire(as<bool>(output) &&
                           SCFOrbitalDigestWords(hash.Finish()) == digest,
                       ArrayErrorCode::kBackend);
        }
      });
      std::ifstream mps(spool.Path(), std::ios::binary);
      solver->RestoreAcceptedMPS(mps, buffer.Span());
    }
    reader.Close();
  } catch (...) {
    reader.Close();
    throw;
  }
}
}  // namespace autoqc
#endif
#endif  // AUTOQC_MCSCF_CHECKPOINT_HPP
