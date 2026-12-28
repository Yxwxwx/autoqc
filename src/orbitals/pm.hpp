#ifndef AUTOQC_ORBITALS_PM_HPP
#define AUTOQC_ORBITALS_PM_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"

namespace autoqc {

enum class PopulationMethod : std::uint8_t { kMulliken, kLowdin };
enum class SplitUnits : std::uint8_t { kFillingFraction, kOccupation };

struct PMOptions {
  std::size_t max_sweeps = 100;
  double gradient_tolerance = 1e-8;
};

struct SplitPMOptions {
  PopulationMethod population = PopulationMethod::kMulliken;
  bool split = true;
  double split_low = .05, split_high = .95;
  SplitUnits split_units = SplitUnits::kFillingFraction;
  bool require_kramers = false;
  PMOptions solver{};
};

struct PMReport {
  std::size_t sweeps = 0;
  double initial_objective = 0, objective = 0, gradient_norm = 0;
  double unitarity_defect = 0, kramers_defect = 0;
  bool converged = false;
};

// atom_of_ao assigns every row, including every spinor/RKB component.
template <LapackScalar T>
void PMPopulationsInto(NDArray<const T, 2> coefficients,
                       NDArray<const T, 2> metric,
                       std::span<const std::size_t> atom_of_ao,
                       NDArray<T, 3> populations, Allocator allocator,
                       PopulationMethod method = PopulationMethod::kMulliken,
                       std::size_t byte_limit = kMaxAllocation) {
  const auto rows = coefficients.shape()[0], n = coefficients.shape()[1];
  const auto atoms = populations.shape()[0];
  ArrayRequire(std::ranges::equal(metric.shape(), std::array{rows, rows}) &&
                   populations.shape()[1] == n && populations.shape()[2] == n &&
                   atom_of_ao.size() == rows,
               ArrayErrorCode::kShape);
  ArrayRequire(method <= PopulationMethod::kLowdin, ArrayErrorCode::kLayout);
  ArrayCheckOutput(populations, coefficients, metric);
  ArrayCheckScratch(atom_of_ao, populations);
  for (const auto a : atom_of_ao) {
    ArrayRequire(a < atoms, ArrayErrorCode::kBounds);
  }
  const auto check = CheckSolverHermitian(metric);
  ArrayRequire(check.finite && check.defect <= 1e-12 * check.scale,
               ArrayErrorCode::kNumeric);
  BudgetAllocator budget(allocator, byte_limit);
  const auto alloc = budget.GetAllocator();
  auto work = AllocateSolverBuffer<T>(alloc, ArrayMultiply(rows, n));
  const NDArray<T, 2> weighted(work.Span(), {rows, n});
  if (method == PopulationMethod::kMulliken) {
    auto pack = AllocateSolverBuffer<T>(
        alloc, MatmulWorkspace(metric, coefficients, weighted));
    MatmulInto(metric, coefficients, weighted, pack.Span());
  } else {
    const auto backend = EighWorkspace<T>(rows);
    auto u = AllocateSolverBuffer<T>(alloc, ArrayMultiply(rows, rows));
    auto x = AllocateSolverBuffer<T>(alloc, ArrayMultiply(rows, n));
    auto eig = AllocateSolverBuffer<double>(alloc, rows);
    auto scalar = AllocateSolverBuffer<T>(alloc, backend.scalar);
    auto real = AllocateSolverBuffer<double>(alloc, backend.real);
    auto integer = AllocateSolverBuffer<int>(alloc, backend.integer);
    const NDArray<T, 2> vectors(u.Span(), {rows, rows});
    const NDArray<T, 2> product(x.Span(), {rows, n});
    ArrayRequire(
        EighInto(metric, NDArray<double, 1>(eig.Span(), {rows}), vectors,
                 LapackWorkspace<T>{scalar.Span(), real.Span(),
                                    integer.Span()}) == 0,
        ArrayErrorCode::kBackend);
    auto pack = AllocateSolverBuffer<T>(
        alloc, MatmulWorkspace(vectors.Adjoint(), coefficients, product));
    MatmulInto(vectors.Adjoint(), coefficients, product, pack.Span());
    const auto tolerance = eig.Size() ? 1e-12 * eig.Span().back() : 0.;
    for (std::size_t r = 0; r < rows; ++r) {
      const auto value = eig.Span()[r];
      ArrayRequire(value >= -tolerance, ArrayErrorCode::kNumeric);
      const auto scale = std::sqrt(std::max(0., value));
      for (std::size_t p = 0; p < n; ++p) {
        product.At({r, p}) *= scale;
      }
    }
    MatmulInto(vectors, product, weighted);
    coefficients = weighted.AsConst();
  }
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t p = 0; p < n; ++p) {
      ArrayRequire(SolverFinite(weighted.At({r, p})) &&
                       SolverFinite(coefficients.At({r, p})),
                   ArrayErrorCode::kNumeric);
    }
  }
  FillInto(populations, T{});
  for (std::size_t r = 0; r < rows; ++r) {
    const auto a = atom_of_ao[r];
    for (std::size_t p = 0; p < n; ++p) {
      const auto cp = ArrayConjugate(coefficients.At({r, p}));
      const auto sp = ArrayConjugate(weighted.At({r, p}));
      for (std::size_t q = 0; q <= p; ++q) {
        populations.At({a, p, q}) +=
            (cp * weighted.At({r, q}) + sp * coefficients.At({r, q})) * .5;
      }
    }
  }
  for (std::size_t a = 0; a < atoms; ++a) {
    for (std::size_t p = 0; p < n; ++p) {
      populations.At({a, p, p}) = T(std::real(populations.At({a, p, p})));
      for (std::size_t q = 0; q < p; ++q) {
        populations.At({a, q, p}) = ArrayConjugate(populations.At({a, p, q}));
      }
    }
  }
}

inline std::size_t PMSplitGroup(double occupation, double capacity, double low,
                                double high, SplitUnits units) {
  ArrayRequire(
      (capacity == 1. || capacity == 2.) && units <= SplitUnits::kOccupation,
      ArrayErrorCode::kLayout);
  const auto max_threshold = units == SplitUnits::kOccupation ? capacity : 1.;
  ArrayRequire(std::isfinite(occupation) && std::isfinite(low) &&
                   std::isfinite(high) && low >= 0 && low <= high &&
                   high <= max_threshold && occupation >= -1e-10 &&
                   occupation <= capacity + 1e-10,
               ArrayErrorCode::kNumeric);
  const double score =
      units == SplitUnits::kOccupation ? occupation : occupation / capacity;
  return score <= low ? 0UZ : score <= high ? 1UZ : 2UZ;
}

template <LapackScalar T>
static std::pair<double, T> PMJacobiRotation(std::array<double, 9> gram) {
  if constexpr (std::is_same_v<T, double>) {
    const auto theta = 0.25 * std::atan2(2 * gram[6], gram[8] - gram[0]);
    return {std::cos(theta), std::sin(theta)};
  } else {
    std::array<double, 3> roots{};
    std::array<double, 8> work{};
    ArrayRequire(LapackEigh(3, gram.data(), roots.data(), work.data(),
                            as<int>(work.size()), nullptr) == 0,
                 ArrayErrorCode::kBackend);
    // At a degenerate maximum choose the direction closest to the current
    // z axis, so arbitrary LAPACK gauges do not induce unnecessary rotations.
    std::array<double, 3> direction{};
    const auto tolerance =
        64 * std::numeric_limits<double>::epsilon() * std::abs(roots.back());
    for (std::size_t k = 0; k < roots.size(); ++k) {
      if (roots.back() - roots[k] <= tolerance) {
        for (std::size_t i = 0; i < direction.size(); ++i) {
          direction[i] += gram[3 * k + i] * gram[3 * k + 2];
        }
      }
    }
    const auto norm = std::hypot(direction[0], direction[1], direction[2]);
    if (norm <= 64 * std::numeric_limits<double>::epsilon()) {
      std::ranges::copy_n(gram.begin() + 6, 3, direction.begin());
    } else {
      for (auto& value : direction) {
        value /= norm;
      }
    }
    if (direction[2] < 0) {
      for (auto& value : direction) {
        value = -value;
      }
    }
    const auto cosine = std::sqrt((1 + direction[2]) / 2);
    return {cosine, T(direction[0], direction[1]) / (2 * cosine)};
  }
}

// Optimizes exponent-two PM over the supplied orbital blocks. The population
// cache is updated in place to U^dagger Q_A U. Omitted groups mean one block.
template <LapackScalar T>
PMReport PipekMezeyInto(NDArray<T, 3> populations, NDArray<T, 2> rotation,
                        std::span<const std::size_t> groups = {},
                        PMOptions options = {}) {
  const auto atoms = populations.shape()[0], n = populations.shape()[1];
  ArrayRequire(n == populations.shape()[2] &&
                   std::ranges::equal(rotation.shape(), std::array{n, n}) &&
                   (groups.empty() || groups.size() == n),
               ArrayErrorCode::kShape);
  ArrayRequire(std::isfinite(options.gradient_tolerance) &&
                   options.gradient_tolerance > 0,
               ArrayErrorCode::kNumeric);
  ArrayCheckOutput(rotation, populations);
  ArrayCheckOutput(populations);
  ArrayCheckScratch(groups, populations, rotation);
  for (std::size_t a = 0; a < atoms; ++a) {
    HermitianCheck check;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q <= p; ++q) {
        check.ObservePair(populations.At({a, p, q}), populations.At({a, q, p}));
      }
    }
    ArrayRequire(check.finite && check.defect <= 1e-12 * check.scale,
                 ArrayErrorCode::kNumeric);
  }
  const auto objective = [&] {
    double value = 0;
    for (std::size_t a = 0; a < atoms; ++a) {
      for (std::size_t p = 0; p < n; ++p) {
        const auto diagonal = std::real(populations.At({a, p, p}));
        value += diagonal * diagonal;
      }
    }
    ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
    return value;
  };
  const auto allowed = [&](auto p, auto q) {
    return groups.empty() || groups[p] == groups[q];
  };
  const auto gradient_norm = [&] {
    double norm = 0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        if (!allowed(p, q)) {
          continue;
        }
        T gradient{};
        for (std::size_t a = 0; a < atoms; ++a) {
          gradient += populations.At({a, p, q}) * 2. *
                      (std::real(populations.At({a, q, q})) -
                       std::real(populations.At({a, p, p})));
        }
        norm += 2 * std::norm(gradient);
      }
    }
    return std::sqrt(norm);
  };
  PMReport report;
  report.initial_objective = report.objective = objective();
  FillInto(rotation, T{});
  for (std::size_t i = 0; i < n; ++i) {
    rotation.At({i, i}) = T{1};
  }
  for (; report.sweeps < options.max_sweeps; ++report.sweeps) {
    bool moved = false;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        if (!allowed(p, q)) {
          continue;
        }
        std::array<double, 9> gram{};
        for (std::size_t a = 0; a < atoms; ++a) {
          const auto off = populations.At({a, p, q});
          const std::array v{std::real(off), -std::imag(off),
                             (std::real(populations.At({a, p, p})) -
                              std::real(populations.At({a, q, q}))) /
                                 2};
          for (std::size_t i = 0; i < v.size(); ++i) {
            for (std::size_t j = 0; j < v.size(); ++j) {
              gram[i * v.size() + j] += v[i] * v[j];
            }
          }
        }
        if (gram[0] == 0 && gram[4] == 0) {
          continue;
        }
        const auto [c, s] = PMJacobiRotation<T>(gram);
        if (std::abs(s) <= 8 * std::numeric_limits<double>::epsilon()) {
          continue;
        }
        moved = true;
        const auto right = [&](T& x, T& y) {
          const auto first = c * x + s * y;
          y = c * y - ArrayConjugate(s) * x;
          x = first;
        };
        for (std::size_t i = 0; i < n; ++i) {
          right(rotation.At({i, p}), rotation.At({i, q}));
        }
        for (std::size_t a = 0; a < atoms; ++a) {
          for (std::size_t i = 0; i < n; ++i) {
            right(populations.At({a, i, p}), populations.At({a, i, q}));
          }
          for (std::size_t i = 0; i < n; ++i) {
            auto& x = populations.At({a, p, i});
            auto& y = populations.At({a, q, i});
            const auto first = c * x + ArrayConjugate(s) * y;
            y = c * y - s * x;
            x = first;
          }
        }
      }
    }
    const auto next = objective();
    const auto tolerance = 128 * std::numeric_limits<double>::epsilon() *
                           std::max(1., report.objective);
    ArrayRequire(next >= report.objective - tolerance,
                 ArrayErrorCode::kNumeric);
    const bool settled = next <= report.objective + tolerance;
    report.objective = next;
    if (!moved || (settled && gradient_norm() <= options.gradient_tolerance)) {
      ++report.sweeps;
      break;
    }
  }
  report.gradient_norm = gradient_norm();
  report.converged = report.gradient_norm <= options.gradient_tolerance;
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q <= p; ++q) {
      T overlap{};
      for (std::size_t i = 0; i < n; ++i) {
        overlap += ArrayConjugate(rotation.At({i, p})) * rotation.At({i, q});
      }
      report.unitarity_defect =
          std::max(report.unitarity_defect, std::abs(overlap - T(p == q)));
    }
  }
  return report;
}

// A constrained PM step uses the current commutator and the Cayley map.
// project writes the orthogonal projection onto the allowed tangent space.
template <class Project>
PMReport ConstrainedPipekMezeyInto(NDArray<std::complex<double>, 3> populations,
                                   NDArray<std::complex<double>, 2> rotation,
                                   const Project& project, Allocator allocator,
                                   PMOptions options = {},
                                   std::size_t byte_limit = kMaxAllocation) {
  using T = std::complex<double>;
  const auto atoms = populations.shape()[0], n = populations.shape()[1];
  const auto square = ArrayMultiply(n, n);
  ArrayRequire(populations.shape()[2] == n && populations.IsContiguous() &&
                   std::ranges::equal(rotation.shape(), std::array{n, n}) &&
                   rotation.IsContiguous(),
               ArrayErrorCode::kLayout);
  ArrayRequire(options.gradient_tolerance > 0 &&
                   std::isfinite(options.gradient_tolerance),
               ArrayErrorCode::kNumeric);
  ArrayCheckOutput(rotation, populations);
  BudgetAllocator budget(allocator, byte_limit);
  const auto alloc = budget.GetAllocator();
  auto memory = AllocateSolverBuffer<T>(alloc, ArrayMultiply(7, square));
  const auto matrix = [&](std::size_t slot) {
    return NDArray<T, 2>(memory.Span().subspan(slot * square, square), {n, n});
  };
  const auto q = [&](std::size_t atom) {
    return NDArray<T, 2>(populations.Storage().subspan(
                             populations.Origin() + atom * square, square),
                         {n, n});
  };
  const auto full = matrix(0), grad = matrix(1), lhs = matrix(2),
             rhs = matrix(3), step = matrix(4), product = matrix(5),
             transformed = matrix(6);
  const auto size = SolveWorkspace<T>(n, n);
  auto scalar = AllocateSolverBuffer<T>(alloc, size.scalar);
  auto pivot = AllocateSolverBuffer<int>(alloc, size.integer);
  PMReport report;
  for (std::size_t a = 0; a < atoms; ++a) {
    const auto check = CheckSolverHermitian(q(a));
    ArrayRequire(check.finite && check.defect <= 1e-12 * check.scale,
                 ArrayErrorCode::kNumeric);
    for (std::size_t i = 0; i < n; ++i) {
      report.initial_objective += std::norm(q(a).At({i, i}));
    }
  }
  report.objective = report.initial_objective;
  FillInto(rotation, T{});
  for (std::size_t i = 0; i < n; ++i) {
    rotation.At({i, i}) = 1.;
  }
  const auto update_gradient = [&] {
    FillInto(full, T{});
    for (std::size_t a = 0; a < atoms; ++a) {
      const auto atom = q(a);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          full.At({i, j}) += 2. * atom.At({i, j}) *
                             (atom.At({j, j}).real() - atom.At({i, i}).real());
        }
      }
    }
    project(full.AsConst(), grad);
    report.gradient_norm = Norm(grad);
    ArrayRequire(std::isfinite(report.gradient_norm), ArrayErrorCode::kNumeric);
  };
  const auto rotate = [&](auto atom) {
    MatmulInto(atom, step, product);
    MatmulInto(step.Adjoint(), product, transformed);
  };
  update_gradient();
  for (; report.sweeps < options.max_sweeps &&
         report.gradient_norm > options.gradient_tolerance;
       ++report.sweeps) {
    bool accepted = false;
    double scale = .5 / std::max(1., report.gradient_norm);
    for (int backtrack = 0; backtrack < 24; ++backtrack, scale *= .5) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          const auto v = (.5 * scale) * grad.At({i, j});
          lhs.At({i, j}) = T(i == j) - v;
          rhs.At({i, j}) = T(i == j) + v;
        }
      }
      ArrayRequire(
          SolveInto(lhs, rhs, step,
                    LapackWorkspace<T>{scalar.Span(), {}, pivot.Span()}) == 0,
          ArrayErrorCode::kBackend);
      double objective = 0;
      for (std::size_t a = 0; a < atoms; ++a) {
        rotate(q(a));
        for (std::size_t i = 0; i < n; ++i) {
          objective += std::norm(transformed.At({i, i}));
        }
      }
      if (objective >= report.objective) {
        report.objective = objective;
        for (std::size_t a = 0; a < atoms; ++a) {
          rotate(q(a));
          CopyInto(transformed, q(a));
        }
        MatmulInto(rotation, step, product);
        CopyInto(product, rotation);
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      break;
    }
    update_gradient();
  }
  MatmulInto(rotation.Adjoint(), rotation, product);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      report.unitarity_defect = std::max(
          report.unitarity_defect, std::abs(product.At({i, j}) - T(i == j)));
    }
  }
  report.converged = report.gradient_norm <= options.gradient_tolerance;
  return report;
}

// Independent localization of a caller-supplied space such as UNO or CASSCF.
// Density is expressed in that frame as Gamma_pq = <a_q^+ a_p>.
template <LapackScalar T>
PMReport LocalizeOrbitalsInto(
    NDArray<const T, 2> coefficients, NDArray<const T, 2> metric,
    NDArray<const T, 2> density, std::span<const std::size_t> atom_of_ao,
    NDArray<T, 2> rotation, NDArray<T, 2> rotated_density, Allocator allocator,
    SplitPMOptions options = {},
    std::span<const std::size_t> explicit_groups = {},
    double capacity = std::same_as<T, double> ? 2. : 1.,
    std::size_t byte_limit = kMaxAllocation) {
  const auto n = coefficients.shape()[1];
  const std::array shape{n, n};
  ArrayRequire(std::ranges::equal(density.shape(), shape) &&
                   std::ranges::equal(rotation.shape(), shape) &&
                   std::ranges::equal(rotated_density.shape(), shape) &&
                   (explicit_groups.empty() || explicit_groups.size() == n),
               ArrayErrorCode::kShape);
  ArrayRequire(!options.require_kramers, ArrayErrorCode::kLayout);
  ArrayCheckOutput(rotation, rotated_density, coefficients, metric, density);
  ArrayCheckOutput(rotated_density, coefficients, metric, density);
  ArrayCheckScratch(atom_of_ao, rotation, rotated_density);
  ArrayCheckScratch(explicit_groups, rotation, rotated_density);
  const auto check = CheckSolverHermitian(density);
  ArrayRequire(check.finite && check.defect <= 1e-12 * check.scale,
               ArrayErrorCode::kNumeric);
  const auto atoms =
      atom_of_ao.empty() ? 0UZ : ArraySizeAdd(std::ranges::max(atom_of_ao), 1);
  BudgetAllocator phase(allocator, byte_limit);
  const auto alloc = phase.GetAllocator();
  auto memory = AllocateSolverBuffer<T>(alloc, ArrayMultiply(n, n));
  const NDArray<T, 2> product(memory.Span(), shape);
  auto packing = AllocateSolverBuffer<T>(
      alloc,
      std::max(MatmulWorkspace(density, rotation, product),
               MatmulWorkspace(rotation.Adjoint(), product, rotated_density)));
  PMReport report;
  {
    auto groups = AllocateSolverBuffer<std::size_t>(
        alloc, explicit_groups.empty() && options.split ? n : 0);
    for (std::size_t i = 0; i < groups.Size(); ++i) {
      groups.Span()[i] = PMSplitGroup(std::real(density.At({i, i})), capacity,
                                      options.split_low, options.split_high,
                                      options.split_units);
    }
    auto populations = AllocateSolverBuffer<T>(
        alloc, ArrayMultiply(atoms, ArrayMultiply(n, n)));
    const NDArray<T, 3> q(populations.Span(), {atoms, n, n});
    PMPopulationsInto<T>(coefficients, metric, atom_of_ao, q, alloc,
                         options.population,
                         phase.Limit() - phase.Stats().live_bytes);
    const auto partition = explicit_groups.empty()
                               ? std::span<const std::size_t>(groups.Span())
                               : explicit_groups;
    report = PipekMezeyInto<T>(q, rotation, partition, options.solver);
  }
  MatmulInto(density, rotation, product, packing.Span());
  MatmulInto(rotation.Adjoint(), product, rotated_density, packing.Span());
  return report;
}

}  // namespace autoqc
#endif  // AUTOQC_ORBITALS_PM_HPP
