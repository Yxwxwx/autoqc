#ifndef AUTOQC_ORBITALS_AVAS_HPP
#define AUTOQC_ORBITALS_AVAS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// F^dagger F = S_TB^dagger S_TT^+ S_TB. The retained factor occupies
// the first report.rank rows. S_TT is the overlap in the reference basis.
template <LapackScalar T>
WhiteningReport AVASTargetFactorInto(NDArray<const T, 2> target_metric,
                                     NDArray<const T, 2> cross_overlap,
                                     NDArray<T, 2> factor, Allocator allocator,
                                     double cutoff = 1e-10,
                                     std::size_t byte_limit = kMaxAllocation) {
  const auto n = cross_overlap.shape()[0], m = cross_overlap.shape()[1];
  ArrayRequire(
      n > 0 && std::ranges::equal(target_metric.shape(), std::array{n, n}) &&
          std::ranges::equal(factor.shape(), cross_overlap.shape()),
      ArrayErrorCode::kShape);
  ArrayRequire(
      std::max(n, m) <= as<std::size_t>(std::numeric_limits<int>::max()),
      ArrayErrorCode::kOverflow);
  ArrayCheckOutput(factor, target_metric, cross_overlap);
  WhiteningOptions options;
  options.relative_cutoff = cutoff;
  options.Validate();
  const auto check = CheckSolverHermitian(target_metric);
  ArrayRequire(
      check.finite && check.defect <= options.hermitian_relative * check.scale,
      ArrayErrorCode::kNumeric);

  // Gershgorin bounds certify that Cholesky retains every eigenmode under
  // the same relative cutoff as canonical whitening.
  double lower = std::numeric_limits<double>::infinity(), upper = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto diagonal = std::real(target_metric.At({i, i}));
    double radius = 0;
    for (std::size_t j = 0; j < n; ++j) {
      if (i != j) {
        radius += std::abs(target_metric.At({i, j}));
      }
    }
    lower = std::min(lower, diagonal - radius);
    upper = std::max(upper, diagonal + radius);
  }
  const bool cholesky =
      lower > std::max(cutoff, options.negative_relative) * upper;
  const auto workspace =
      cholesky ? LapackWorkspaceSize{}
               : WhiteningWorkspace<T>(n, true, Whitening::kCanonical);
  TensorMemoryPlan<T, 4> plan;
  plan.Add(std::array{n, n});
  plan.Add(std::array{n, m});
  plan.Add(std::array{cholesky ? 0UZ : n, m});
  plan.Add(std::array{workspace.scalar});
  const auto real_size = cholesky ? 0UZ : ArraySizeAdd(n, workspace.real);
  ArrayRequire(workspace.integer == 0, ArrayErrorCode::kBackend);
  ArrayRequire(
      ArraySizeAdd(plan.Bytes(), ArrayMultiply(real_size, sizeof(double))) <=
          byte_limit,
      ArrayErrorCode::kWorkspace);
  auto work = AllocateSolverBuffer<T>(allocator, plan.elements);
  auto real = AllocateSolverBuffer<double>(allocator, real_size);
  const auto bind = [&](std::size_t slot) {
    return plan.Bind(work.Span(), slot);
  };
  const NDArray<T, 2> matrix(
      bind(0), {n, n},
      cholesky ? ArrayOrder::kColumnMajor : ArrayOrder::kRowMajor);
  const NDArray<T, 2> result(
      bind(1), {n, m},
      cholesky ? ArrayOrder::kColumnMajor : ArrayOrder::kRowMajor);
  WhiteningReport report;
  if (cholesky) {
    CopyInto(target_metric, matrix);
    CopyInto(cross_overlap, result);
    ArrayRequire(LapackCholesky(as<int>(n), matrix.data()) == 0 &&
                     (m == 0 ||
                      LapackTriangularSolve(as<int>(n), as<int>(m),
                                            matrix.data(), result.data()) == 0),
                 ArrayErrorCode::kBackend);
    report.rank = n;
    report.hermitian_defect = check.defect;
  } else {
    const NDArray<double, 1> spectrum(real.Span().first(n), {n});
    report = WhitenInto(target_metric, matrix, spectrum,
                        LapackWorkspace<T>{bind(3), real.Span().subspan(n), {}},
                        options);
    ArrayRequire(report.status == SolverStatus::kConverged && report.rank != 0,
                 ArrayErrorCode::kNumeric);
    const NDArray<T, 2> cross(bind(2), {n, m});
    CopyInto(cross_overlap, cross);
    for (const auto value : cross.Storage()) {
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    }
    const auto kept = NDArraySlice::Range(0, report.rank);
    FillInto(result, T{});
    MatmulInto(matrix.SliceAxis(1, kept).Adjoint(), cross,
               result.SliceAxis(0, kept));
  }
  for (const auto value : result.Storage()) {
    ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
  }
  CopyInto(result, factor);
  return report;
}

// Diagonalize the AVAS operator in one already partitioned MO block.
// Eigenvalues are ordered ascending, as in EighInto.
template <LapackScalar T>
void AVASBlockInto(NDArray<const T, 2> factor, NDArray<const T, 2> coefficients,
                   NDArray<double, 1> weights, NDArray<T, 2> rotation,
                   Allocator allocator,
                   std::size_t byte_limit = kMaxAllocation) {
  const auto n = coefficients.shape()[0], k = coefficients.shape()[1];
  const auto targets = factor.shape()[0];
  ArrayRequire(factor.shape()[1] == n && weights.Size() == k &&
                   std::ranges::equal(rotation.shape(), std::array{k, k}),
               ArrayErrorCode::kShape);
  ArrayCheckOutput(weights, rotation, factor, coefficients);
  ArrayCheckOutput(rotation, factor, coefficients);
  if (k == 0) {
    return;
  }
  const auto backend = EighWorkspace<T>(k);
  BudgetAllocator budget(allocator, byte_limit);
  const auto alloc = budget.GetAllocator();
  auto x = AllocateSolverBuffer<T>(alloc, ArrayMultiply(targets, k));
  auto w = AllocateSolverBuffer<T>(alloc, ArrayMultiply(k, k));
  const NDArray<T, 2> overlap(x.Span(), {targets, k});
  const NDArray<T, 2> gram(w.Span(), {k, k});
  {
    auto pack = AllocateSolverBuffer<T>(
        alloc, MatmulWorkspace(factor, coefficients, overlap));
    MatmulInto(factor, coefficients, overlap, pack.Span());
  }
  MatmulInto(overlap.Adjoint(), overlap, gram);
  auto scalar = AllocateSolverBuffer<T>(alloc, backend.scalar);
  auto real = AllocateSolverBuffer<double>(alloc, backend.real);
  auto ints = AllocateSolverBuffer<int>(alloc, backend.integer);
  ArrayRequire(EighInto(gram, weights, rotation,
                        LapackWorkspace<T>{scalar.Span(), real.Span(),
                                           ints.Span()}) == 0,
               ArrayErrorCode::kBackend);
  for (std::size_t i = 0; i < k; ++i) {
    const auto weight = weights.At({i});
    ArrayRequire(std::isfinite(weight) && weight >= -1e-9 && weight <= 1 + 1e-9,
                 ArrayErrorCode::kNumeric);
  }
}

enum class AVASOpenShell : std::uint8_t {
  kKeepSinglyOccupied,
  kProjectTogether
};
enum class KramersPolicy : std::uint8_t { kPreserveIfPresent, kRequire };
enum class OrbitalPartitionRole : std::uint8_t {
  kExcluded,
  kCore,
  kInactive,
  kActive,
  kExternal
};
struct AVASOptions {
  double threshold = .2, metric_cutoff = 1e-10;
  std::size_t ncore = 0;
  bool canonicalize = true;
  AVASOpenShell open_shell = AVASOpenShell::kKeepSinglyOccupied;
  KramersPolicy kramers = KramersPolicy::kPreserveIfPresent;
};
struct AVASSelectionReport {
  std::size_t active_orbitals = 0, active_electrons = 0, protected_orbitals = 0;
};

// Input occupations describe a common occupation eigenframe. Output stays
// in source slots, including excluded Dirac columns. Weights are pre-canonical.
template <LapackScalar T, class Adapted = std::nullptr_t>
AVASSelectionReport SelectAVASInto(
    NDArray<const T, 2> factor, NDArray<const T, 2> coefficients,
    std::span<const double> occupations, std::span<const double> energies,
    std::size_t capacity, std::size_t electrons,
    std::span<const std::size_t> irreps, std::span<const std::size_t> excluded,
    NDArray<T, 2> rotation, std::span<double> weights,
    std::span<OrbitalPartitionRole> roles, Allocator allocator,
    AVASOptions options = {}, std::size_t byte_limit = kMaxAllocation,
    const Adapted& adapted = nullptr) {
  const auto n = coefficients.shape()[0], rank = coefficients.shape()[1];
  const auto targets = factor.shape()[0];
  ArrayRequire(factor.shape()[1] == n && occupations.size() == rank &&
                   energies.size() == rank && weights.size() == rank &&
                   roles.size() == rank &&
                   (irreps.empty() || irreps.size() == rank) &&
                   std::ranges::equal(rotation.shape(), std::array{rank, rank}),
               ArrayErrorCode::kShape);
  ArrayRequire((capacity == 1 || capacity == 2) &&
                   options.open_shell <= AVASOpenShell::kProjectTogether,
               ArrayErrorCode::kLayout);
  ArrayRequire(std::isfinite(options.threshold) && options.threshold >= 0 &&
                   options.threshold <= 1,
               ArrayErrorCode::kNumeric);
  ArrayCheckOutput(rotation, factor, coefficients);
  const NDArray<double, 1> weight_view(weights, {rank});
  const NDArray<OrbitalPartitionRole, 1> role_view(roles, {rank});
  ArrayCheckOutput(weight_view, role_view, rotation, factor, coefficients);
  ArrayCheckOutput(role_view, rotation, factor, coefficients);
  ArrayCheckScratch(occupations, weight_view, role_view, rotation);
  ArrayCheckScratch(energies, weight_view, role_view, rotation);
  ArrayCheckScratch(irreps, weight_view, role_view, rotation);
  ArrayCheckScratch(excluded, weight_view, role_view, rotation);
  enum class Candidate : std::uint8_t {
    kExcluded,
    kCore,
    kProtected,
    kOccupied,
    kVirtual
  };
  BudgetAllocator budget(allocator, byte_limit);
  const auto alloc = budget.GetAllocator();
  auto kinds = AllocateSolverBuffer<Candidate>(alloc, rank);
  auto order = AllocateSolverBuffer<std::size_t>(alloc, rank);
  const auto kind = kinds.Span();
  const auto indices = order.Span();
  std::iota(indices.begin(), indices.end(), 0UZ);
  double occupation_sum = 0;
  const auto full = as<double>(capacity);
  for (std::size_t i = 0; i < rank; ++i) {
    const auto occ = occupations[i];
    ArrayRequire(std::isfinite(occ) && occ >= 0 && occ <= full &&
                     std::isfinite(energies[i]),
                 ArrayErrorCode::kNumeric);
    occupation_sum += occ;
    if (occ == 0) {
      kind[i] = Candidate::kVirtual;
    } else if (occ == full ||
               (capacity == 2 && occ == 1. &&
                options.open_shell == AVASOpenShell::kProjectTogether)) {
      kind[i] = Candidate::kOccupied;
    } else {
      kind[i] = Candidate::kProtected;
    }
  }
  ArrayRequire(std::abs(occupation_sum - as<double>(electrons)) <= 1e-8,
               ArrayErrorCode::kNumeric);
  if (options.ncore) {
    std::ranges::sort(indices, [&](auto i, auto j) {
      return std::pair{energies[i], i} < std::pair{energies[j], j};
    });
    auto remaining = options.ncore;
    for (const auto i : indices) {
      if (occupations[i] == full) {
        kind[i] = Candidate::kCore;
        if (--remaining == 0) {
          break;
        }
      }
    }
    ArrayRequire(remaining == 0, ArrayErrorCode::kNumeric);
  }
  for (auto i : excluded) {
    ArrayRequire(i < rank && kind[i] == Candidate::kVirtual,
                 ArrayErrorCode::kLayout);
    kind[i] = Candidate::kExcluded;
  }
  if constexpr (!std::is_same_v<Adapted, std::nullptr_t>) {
    // The adapter identifies disjoint multiplets (and the union with each
    // Kramers partner). A partially occupied multiplet is protected intact.
    for (std::size_t i = 0; i < rank; ++i) {
      for (const auto j : adapted.Related(i)) {
        if (kind[i] != kind[j]) {
          ArrayRequire(kind[i] >= Candidate::kProtected &&
                           kind[j] >= Candidate::kProtected,
                       ArrayErrorCode::kLayout);
          kind[i] = kind[j] = Candidate::kProtected;
        }
      }
    }
  }
  auto factor_mo = AllocateSolverBuffer<T>(alloc, ArrayMultiply(targets, rank));
  const NDArray<T, 2> x(factor_mo.Span(), {targets, rank});
  {
    auto pack = AllocateSolverBuffer<T>(
        alloc, MatmulWorkspace(factor, coefficients, x));
    MatmulInto(factor, coefficients, x, pack.Span());
  }
  auto gram_data = AllocateSolverBuffer<T>(alloc, ArrayMultiply(rank, rank));
  const NDArray<T, 2> gram(gram_data.Span(), {rank, rank});
  MatmulInto(x.Adjoint(), x, gram);
  factor_mo = {};
  for (const auto value : gram_data.Span()) {
    ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
  }
  const auto irrep = [&](std::size_t i) {
    return irreps.empty() ? 0UZ : irreps[i];
  };
  const auto projected = [&](std::size_t i, std::size_t j) {
    return gram.At({i, j});
  };
  if constexpr (!std::is_same_v<Adapted, std::nullptr_t>) {
    adapted.Validate(projected);
  }
  if (!irreps.empty()) {
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        if (irrep(i) != irrep(j)) {
          ArrayRequire(std::abs(projected(i, j)) <= 1e-9,
                       ArrayErrorCode::kLayout);
        }
      }
    }
  }
  FillInto(rotation, T{});
  const auto for_blocks = [&](auto key, auto execute) {
    std::ranges::sort(indices, [&](auto i, auto j) {
      return std::pair{key(i), i} < std::pair{key(j), j};
    });
    for (std::size_t start = 0; start < rank;) {
      auto end = start + 1;
      while (end < rank && key(indices[start]) == key(indices[end])) {
        ++end;
      }
      execute(indices.subspan(start, end - start));
      start = end;
    }
  };
  const auto solve = [&](std::span<const std::size_t> block, auto element,
                         auto publish) {
    const auto k = block.size(), square = ArrayMultiply(k, k);
    auto matrices = AllocateSolverBuffer<T>(alloc, ArrayMultiply(2, square));
    auto eig = AllocateSolverBuffer<double>(alloc, k);
    const auto matrix = ArrayColumnMatrix(matrices.Span().first(square), k, k);
    const auto vectors =
        ArrayColumnMatrix(matrices.Span().subspan(square), k, k);
    const NDArray<double, 1> values(eig.Span(), {k});
    for (std::size_t j = 0; j < k; ++j) {
      for (std::size_t i = 0; i < k; ++i) {
        matrix.At({i, j}) = element(block[i], block[j]);
      }
    }
    if constexpr (std::is_same_v<Adapted, std::nullptr_t>) {
      const auto backend = EighWorkspace<T>(k);
      auto scalar = AllocateSolverBuffer<T>(alloc, backend.scalar);
      auto real = AllocateSolverBuffer<double>(alloc, backend.real);
      auto ints = AllocateSolverBuffer<int>(alloc, backend.integer);
      ArrayRequire(EighInto(matrix, values, vectors,
                            LapackWorkspace<T>{scalar.Span(), real.Span(),
                                               ints.Span()}) == 0,
                   ArrayErrorCode::kBackend);
    } else {
      adapted.Solve(block, matrix.AsConst(), values, vectors, alloc,
                    budget.Limit() - budget.Stats().live_bytes);
    }
    publish(vectors, eig.Span());
  };
  AVASSelectionReport report;
  for_blocks([&](auto i) { return std::pair{kind[i], irrep(i)}; },
             [&](auto block) {
               const auto category = kind[block.front()];
               if (category <= Candidate::kProtected) {
                 for (auto i : block) {
                   rotation.At({i, i}) = T{1};
                   roles[i] = category == Candidate::kExcluded
                                  ? OrbitalPartitionRole::kExcluded
                              : category == Candidate::kCore
                                  ? OrbitalPartitionRole::kCore
                                  : OrbitalPartitionRole::kActive;
                   weights[i] = category == Candidate::kExcluded
                                    ? std::numeric_limits<double>::quiet_NaN()
                                    : std::real(projected(i, i));
                   report.protected_orbitals +=
                       category == Candidate::kProtected;
                 }
                 return;
               }
               solve(block, projected, [&](auto vectors, auto values) {
                 for (std::size_t j = 0; j < block.size(); ++j) {
                   const auto weight = values[j];
                   ArrayRequire(std::isfinite(weight) && weight >= -1e-9 &&
                                    weight <= 1 + 1e-9,
                                ArrayErrorCode::kNumeric);
                   weights[block[j]] = weight;
                   roles[block[j]] = weight >= options.threshold
                                         ? OrbitalPartitionRole::kActive
                                     : category == Candidate::kOccupied
                                         ? OrbitalPartitionRole::kInactive
                                         : OrbitalPartitionRole::kExternal;
                   for (std::size_t i = 0; i < block.size(); ++i) {
                     rotation.At({block[i], block[j]}) = vectors.At({i, j});
                   }
                 }
               });
             });
  std::size_t closed = 0;
  for (const auto role : roles) {
    report.active_orbitals += role == OrbitalPartitionRole::kActive;
    closed += role == OrbitalPartitionRole::kCore ||
              role == OrbitalPartitionRole::kInactive;
  }
  const auto closed_electrons = ArrayMultiply(closed, capacity);
  ArrayRequire(electrons >= closed_electrons, ArrayErrorCode::kLayout);
  report.active_electrons = electrons - closed_electrons;
  ArrayRequire(report.active_electrons <=
                   ArrayMultiply(report.active_orbitals, capacity),
               ArrayErrorCode::kLayout);
  if (options.canonicalize) {
    for_blocks([&](auto i) { return std::pair{roles[i], irrep(i)}; },
               [&](auto block) {
                 if (block.size() <= 1 ||
                     roles[block.front()] == OrbitalPartitionRole::kExcluded) {
                   return;
                 }
                 const auto fock = [&](auto i, auto j) {
                   T value{};
                   for (std::size_t k = 0; k < rank; ++k) {
                     value += ArrayConjugate(rotation.At({k, i})) *
                              energies[k] * rotation.At({k, j});
                   }
                   return value;
                 };
                 solve(block, fock, [&](auto vectors, auto) {
                   auto row = AllocateSolverBuffer<T>(alloc, block.size());
                   for (std::size_t i = 0; i < rank; ++i) {
                     for (std::size_t j = 0; j < block.size(); ++j) {
                       T value{};
                       for (std::size_t k = 0; k < block.size(); ++k) {
                         value +=
                             rotation.At({i, block[k]}) * vectors.At({k, j});
                       }
                       row.Span()[j] = value;
                     }
                     for (std::size_t j = 0; j < block.size(); ++j) {
                       rotation.At({i, block[j]}) = row.Span()[j];
                     }
                   }
                 });
               });
  }
  return report;
}

}  // namespace autoqc
#endif  // AUTOQC_ORBITALS_AVAS_HPP
