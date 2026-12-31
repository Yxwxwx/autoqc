#ifndef AUTOQC_MCSCF_SUPERCI_HPP
#define AUTOQC_MCSCF_SUPERCI_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "ci/integrals.hpp"
#include "mcscf/orbital.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

struct MCSCFSingles {
  std::size_t to, from;
};

struct MCSCFSinglesLink {
  std::size_t coordinate;
  double real, imaginary;
};

// The chart supplies the physical amplitudes of its independent real axes.
inline void MCSCFPullSinglesGradientInto(
    std::span<const MCSCFSinglesLink> links,
    std::span<const std::complex<double>> full,
    std::span<std::complex<double>> reduced) {
  ArrayRequire(full.size() == links.size(), ArrayErrorCode::kShape);
  std::ranges::fill(reduced, std::complex<double>{});
  for (auto i = 0UZ; i < links.size(); ++i) {
    const auto [k, real, imaginary] = links[i];
    reduced[k] +=
        std::complex<double>{real * full[i].real(), imaginary * full[i].imag()};
  }
}

// Fock approximation to <E_ai^+ (F - <F>) E_bj> and the contracted
// singles overlap. For a spatial shell E_ai sums over spin. The active
// particle and hole covariances use the spin-summed density in that case.
// The compact reference form fills two singles-space blocks for a small solve.
// In SA, d1/d2 are weighted RDMs and mean_density is sum_I w_I
// <F_active>_I D1_I. The overlap subtraction uses each state's energy origin.
// The Dyall specialization instead takes the active Hamiltonian h and ERI.
template <bool spatial, bool dyall = false, LapackScalar T>
void MCSCFSuperCIBlocksInto(
    NDArray<const T, 2> f, NDArray<const T, 2> d1, NDArray<const T, 4> d2,
    std::span<const std::size_t> active, std::span<const MCSCFOrbital> orbital,
    std::span<const MCSCFSingles> singles, NDArray<T, 2> metric,
    NDArray<T, 2> block, std::span<std::type_identity_t<T>> scratch,
    NDArray<const std::type_identity_t<T>, 2> mean_density = {},
    NDArray<const std::type_identity_t<T>, 4> active_eri = {}) {
  const auto n = orbital.size(), a = active.size(), m = singles.size();
  const auto square = ArrayMultiply(a, a);
  ArrayRequire(
      std::ranges::equal(f.shape(), std::array{n, n}) &&
          std::ranges::equal(d1.shape(), std::array{a, a}) &&
          std::ranges::equal(d2.shape(), std::array{a, a, a, a}) &&
          (mean_density.Size() == 0 ||
           std::ranges::equal(mean_density.shape(), std::array{a, a})) &&
          std::ranges::equal(metric.shape(), std::array{m, m}) &&
          std::ranges::equal(block.shape(), std::array{m, m}),
      ArrayErrorCode::kShape);
  ArrayRequire(scratch.size() >= ArrayMultiply(2, square),
               ArrayErrorCode::kWorkspace);
  if constexpr (dyall) {
    ArrayRequire(
        std::ranges::equal(mean_density.shape(), std::array{a, a}) &&
            std::ranges::equal(active_eri.shape(), std::array{a, a, a, a}),
        ArrayErrorCode::kShape);
  }
  ArrayCheckOutput(metric, block, f, d1, d2, mean_density, active_eri);
  ArrayCheckOutput(block, f, d1, d2, mean_density, active_eri);
  ArrayCheckScratch(scratch, metric, block, f, d1, d2, mean_density,
                    active_eri);
  ValidateCIColumns(active, {}, n);
  ArrayRequire(
      as<std::size_t>(std::ranges::count(orbital, MCSCFOrbital::kActive)) == a,
      ArrayErrorCode::kLayout);
  for (const auto p : active) {
    ArrayRequire(orbital[p] == MCSCFOrbital::kActive, ArrayErrorCode::kLayout);
  }
  for (const auto [p, q] : singles) {
    ArrayRequire(p < n && q < n &&
                     (orbital[p] == MCSCFOrbital::kExternal ||
                      orbital[p] == MCSCFOrbital::kActive) &&
                     (orbital[q] == MCSCFOrbital::kInactive ||
                      orbital[q] == MCSCFOrbital::kActive) &&
                     orbital[p] != orbital[q],
                 ArrayErrorCode::kLayout);
  }
  constexpr double kFilling = spatial ? 2. : 1.;
  const auto index = [&](std::size_t p) {
    return as<std::size_t>(std::ranges::find(active, p) - active.begin());
  };
  const auto hole = [&](std::size_t p, std::size_t q) {
    return T(p == q ? kFilling : 0.) - d1.At({p, q});
  };
  T mean{};
  if (mean_density.Size() == 0) {
    for (auto p = 0UZ; p < a; ++p) {
      for (auto q = 0UZ; q < a; ++q) {
        mean += f.At({active[p], active[q]}) * d1.At({q, p});
      }
    }
  }
  const auto centered = [&](auto p, auto q) {
    return mean_density.Size() ? mean_density.At({p, q}) : mean * d1.At({p, q});
  };
  const NDArray<T, 2> addition(scratch.first(square), {a, a});
  const NDArray<T, 2> removal(scratch.subspan(square, square), {a, a});
  if constexpr (dyall) {
    // For each exact root, (H_A-E_I) a_u |I> = [H_A,a_u] |I>.
    // The contraction is linear in the already weighted active RDMs.
    // The add block follows from the anti-commutator with the creation
    // operator.
    MCSCFGeneralizedFockInto<spatial>(mean_density, active_eri, d1, d2,
                                      addition);
    for (auto t = 0UZ; t < a; ++t) {
      for (auto u = 0UZ; u < a; ++u) {
        removal.At({t, u}) = -ArrayConjugate(addition.At({u, t}));
      }
    }
  }
  for (auto t = 0UZ; t < a; ++t) {
    for (auto u = 0UZ; u < a; ++u) {
      if constexpr (dyall) {
        addition.At({t, u}) = kFilling * f.At({active[t], active[u]}) +
                              ArrayConjugate(removal.At({t, u}));
        continue;
      }
      T add = kFilling * f.At({active[t], active[u]}) + centered(t, u);
      T remove = -centered(u, t);
      for (auto v = 0UZ; v < a; ++v) {
        add -= f.At({active[t], active[v]}) * d1.At({v, u}) +
               d1.At({t, v}) * f.At({active[v], active[u]});
        for (auto w = 0UZ; w < a; ++w) {
          const auto item = f.At({active[v], active[w]});
          add -= item * d2.At({w, t, v, u});
          remove += item * d2.At({u, w, t, v});
        }
      }
      addition.At({t, u}) = add;
      removal.At({t, u}) = remove;
    }
  }
  const auto evaluate = [&](MCSCFSingles bra, MCSCFSingles ket) {
    const auto [p, q] = bra;
    const auto [r, s] = ket;
    const bool add_bra = orbital[p] == MCSCFOrbital::kActive;
    const bool add_ket = orbital[r] == MCSCFOrbital::kActive;
    const bool remove_bra = orbital[q] == MCSCFOrbital::kActive;
    const bool remove_ket = orbital[s] == MCSCFOrbital::kActive;
    T overlap{}, value{};
    if (add_bra && add_ket) {
      const auto t = index(p), u = index(r);
      const auto h = hole(t, u);
      value = -f.At({s, q}) * h;
      if (q == s) {
        overlap = h;
        value += addition.At({t, u});
      }
    } else if (remove_bra && remove_ket) {
      const auto t = index(q), u = index(s);
      const auto d = d1.At({u, t});
      value = f.At({p, r}) * d;
      if (p == r) {
        overlap = d;
        value += removal.At({t, u});
      }
    } else if (!add_bra && !add_ket && !remove_bra && !remove_ket) {
      overlap = p == r && q == s ? T(kFilling) : T{};
      value = (q == s ? kFilling * f.At({p, r}) : T{}) -
              (p == r ? kFilling * f.At({s, q}) : T{});
    } else if (!dyall && !add_bra && !remove_bra) {
      if (add_ket && q == s) {
        const auto u = index(r);
        for (auto v = 0UZ; v < a; ++v) {
          value += f.At({p, active[v]}) * hole(v, u);
        }
      }
      if (remove_ket && p == r) {
        const auto u = index(s);
        for (auto v = 0UZ; v < a; ++v) {
          value -= f.At({active[v], q}) * d1.At({u, v});
        }
      }
    }
    return std::array{overlap, value};
  };
  for (auto i = 0UZ; i < m; ++i) {
    for (auto j = 0UZ; j <= i; ++j) {
      const auto bra = singles[i], ket = singles[j];
      const auto iv = [&](MCSCFSingles single) {
        return orbital[single.to] == MCSCFOrbital::kExternal &&
               orbital[single.from] == MCSCFOrbital::kInactive;
      };
      auto [overlap, value] =
          iv(ket) && !iv(bra) ? evaluate(ket, bra) : evaluate(bra, ket);
      if (iv(ket) && !iv(bra)) {
        value = ArrayConjugate(value);
      }
      metric.At({i, j}) = overlap;
      metric.At({j, i}) = ArrayConjugate(overlap);
      block.At({i, j}) = value;
      block.At({j, i}) = ArrayConjugate(value);
    }
  }
}

struct MCSCFSuperCIReport {
  std::size_t metric_rank = 0;
  double reference_norm = 0.;
  double model_energy_change = 0.;
  double step_norm = 0.;
};

// Two persistent squares (the whitened metric basis and the projected
// Hamiltonian). LAPACK's packed matrix holds U, then B*white, then the
// projected eigenvectors. Only the perturbative solve retains a gradient.
template <LapackScalar T, bool perturbative = false>
constexpr auto MCSCFSuperCIWorkspace(std::size_t m,
                                     std::size_t limit = kMaxAllocation,
                                     bool optimal = false) {
  const auto n = m && !perturbative ? ArraySizeAdd(m, 1) : m;
  const auto size =
      ArraySizeAdd(ArraySizeAdd(ArrayMultiply(m, m), ArrayMultiply(n, n)),
                   perturbative ? m : 0UZ);
  const auto plan = [&](bool tune) {
    return SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
        NDArraySpace<T>(n), 0, size, 0, 0, EighWorkspace<T>(n, tune));
  };
  if (optimal) {
    auto tuned = plan(true);
    if (tuned.Bytes() <= limit) {
      return tuned;
    }
  }
  auto minimum = plan(false);
  ArrayRequire(minimum.Bytes() <= limit, ArrayErrorCode::kWorkspace);
  return minimum;
}

constexpr TensorMemoryPlan<double, 4> MCSCFReducedSinglesLayout(std::size_t n) {
  TensorMemoryPlan<double, 4> layout;
  layout.Add(std::array{n, n});
  layout.Add(std::array{n, n});
  layout.Add(std::array{n});
  layout.Add(std::array{n});
  return layout;
}

// The supplied coupling is half the derivative in the singles coordinates.
// Discard unsupported metric directions before selecting a Ritz vector with
// nonzero reference overlap. A clipped step must still have downhill slope.
template <bool perturbative = false, LapackScalar T>
MCSCFSuperCIReport MCSCFSuperCIStepInto(NDArray<const T, 2> metric,
                                        NDArray<const T, 2> block,
                                        NDArray<const T, 1> coupling,
                                        NDArray<T, 1> step, Allocator allocator,
                                        std::size_t limit, double radius,
                                        double metric_cutoff = 1e-9,
                                        double denominator_cutoff = 1e-9) {
  const auto m = coupling.Size();
  const auto max_dimension = ArraySizeAdd(m, perturbative ? 0 : 1);
  ArrayRequire(std::ranges::equal(metric.shape(), std::array{m, m}) &&
                   std::ranges::equal(block.shape(), std::array{m, m}) &&
                   step.Size() == m,
               ArrayErrorCode::kShape);
  ArrayRequire(std::isfinite(radius) && radius > 0 &&
                   std::isfinite(metric_cutoff) && metric_cutoff > 0 &&
                   std::isfinite(denominator_cutoff) && denominator_cutoff > 0,
               ArrayErrorCode::kNumeric);
  ArrayCheckOutput(step, metric, block, coupling);
  SCFCheckHermitian(metric);
  SCFCheckHermitian(block);
  if (!m) {
    return {};
  }
  const NDArraySpace<T> space(max_dimension);
  const auto plan = MCSCFSuperCIWorkspace<T, perturbative>(
      m, std::min(limit, allocator.AvailableBytes()), true);
  auto work = plan.Allocate(allocator);
  ArrayRequire(bool(work), ArrayErrorCode::kWorkspace);
  SolverWorkspace workspace(plan, space, work.Value().Span());
  const auto lapack = workspace.Lapack();
  const auto numbers = lapack.real;
  ArrayRequire(ArrayEighPacked(metric, lapack) == 0, ArrayErrorCode::kNumeric);
  const auto u = ArrayColumnMatrix(lapack.scalar, m, m);
  const auto eigen = numbers.first(m);
  ArrayRequire(eigen.front() >= -metric_cutoff, ArrayErrorCode::kNumeric);
  const auto first =
      std::ranges::upper_bound(eigen, metric_cutoff) - eigen.begin();
  const auto rank = m - first;
  MCSCFSuperCIReport report{.metric_rank = rank};
  if (!rank) {
    FillInto(step, T{});
    return report;
  }
  const auto square = ArrayMultiply(m, m);
  const NDArray<T, 2> white(workspace.Small().first(square), {m, rank});
  for (auto i = 0UZ; i < m; ++i) {
    for (auto j = 0UZ; j < rank; ++j) {
      white.At({i, j}) = u.At({i, first + j}) / std::sqrt(eigen[first + j]);
    }
  }
  const NDArray<T, 2> product(lapack.scalar.first(square), {m, rank});
  MatmulInto(block, white.AsConst(), product);
  const auto n = ArraySizeAdd(rank, perturbative ? 0 : 1);
  const NDArray<T, 2> projected(
      workspace.Small().subspan(square, ArrayMultiply(n, n)), {n, n});
  const auto rest = NDArraySlice::Range(perturbative ? 0 : 1, n);
  MatmulInto(white.Adjoint(), product.AsConst(),
             projected.SliceAxis(0, rest).SliceAxis(1, rest));
  const auto gradient = workspace.Small().last(perturbative ? rank : 0UZ);
  if constexpr (!perturbative) {
    projected.At({0, 0}) = T{};
  }
  for (auto i = 0UZ; i < rank; ++i) {
    T value{};
    for (auto j = 0UZ; j < m; ++j) {
      value += ArrayConjugate(white.At({j, i})) * coupling.At({j});
    }
    if constexpr (perturbative) {
      gradient[i] = value;
    } else {
      projected.At({i + 1, 0}) = value;
      projected.At({0, i + 1}) = ArrayConjugate(value);
    }
  }
  ArrayRequire(ArrayEighPacked(projected.AsConst(), lapack) == 0,
               ArrayErrorCode::kNumeric);
  const auto eigenvectors = ArrayColumnMatrix(lapack.scalar, n, n);
  if constexpr (perturbative) {
    // Solve the common weighted contracted Dyall equation in the support
    // of the metric, discarding isolated near-zero energy denominators.
    auto amplitudes = projected.Storage().first(rank);
    std::ranges::fill(amplitudes, T{});
    for (auto i = 0UZ; i < rank; ++i) {
      const auto denom = numbers[i];
      if (std::abs(denom) <= denominator_cutoff) {
        continue;
      }
      T projection{};
      for (auto j = 0UZ; j < rank; ++j) {
        projection += ArrayConjugate(eigenvectors.At({j, i})) * gradient[j];
      }
      for (auto j = 0UZ; j < rank; ++j) {
        amplitudes[j] -= eigenvectors.At({j, i}) * (projection / denom);
      }
    }
    double norm2 = 0.;
    for (auto j = 0UZ; j < m; ++j) {
      T value{};
      for (auto k = 0UZ; k < rank; ++k) {
        value += white.At({j, k}) * amplitudes[k];
      }
      step.At({j}) = value;
      norm2 += std::norm(value);
    }
    const auto norm = std::sqrt(norm2);
    ArrayRequire(std::isfinite(norm), ArrayErrorCode::kNumeric);
    if (norm > radius) {
      for (auto i = 0UZ; i < m; ++i) {
        step.At({i}) *= radius / norm;
      }
    }
    report.step_norm = std::min(radius, norm);
    return report;
  }
  for (auto root = 0UZ; root < n && numbers[root] < 0.; ++root) {
    const auto reference = eigenvectors.At({0, root});
    if (std::abs(reference) < 1e-8) {
      continue;
    }
    double norm2 = 0.;
    for (auto j = 0UZ; j < m; ++j) {
      T amplitude{};
      for (auto k = 0UZ; k < rank; ++k) {
        amplitude += white.At({j, k}) * eigenvectors.At({k + 1, root});
      }
      const auto value = amplitude / reference;
      step.At({j}) = value;
      const auto absolute = std::abs(value);
      norm2 += absolute * absolute;
    }
    const auto norm = std::sqrt(norm2);
    ArrayRequire(std::isfinite(norm), ArrayErrorCode::kNumeric);
    if (norm > radius) {
      for (auto i = 0UZ; i < m; ++i) {
        step.At({i}) *= radius / norm;
      }
    }
    report.reference_norm = std::abs(reference);
    report.model_energy_change = numbers[root];
    report.step_norm = std::min(radius, norm);
    return report;
  }
  FillInto(step, T{});
  return report;
}

template <bool perturbative>
void MCSCFReducedSuperCIStepInto(NDArray<const std::complex<double>, 2> metric,
                                 NDArray<const std::complex<double>, 2> block,
                                 std::span<const MCSCFSinglesLink> links,
                                 bool real_coordinates,
                                 std::span<const std::complex<double>> coupling,
                                 std::span<std::complex<double>> output,
                                 Allocator allocator, std::size_t limit,
                                 double radius) {
  const auto m = links.size(), coordinates = coupling.size();
  ArrayRequire(output.size() == coordinates &&
                   std::ranges::equal(metric.shape(), std::array{m, m}) &&
                   std::ranges::equal(block.shape(), metric.shape()),
               ArrayErrorCode::kShape);
  const auto axes = real_coordinates ? 1UZ : 2UZ;
  const auto n = ArrayMultiply(coordinates, axes);
  const auto layout = MCSCFReducedSinglesLayout(n);
  limit = std::min(limit, allocator.AvailableBytes());
  ArrayRequire(layout.Bytes() <= limit, ArrayErrorCode::kWorkspace);
  (void)MCSCFSuperCIWorkspace<double, perturbative>(n, limit - layout.Bytes());
  auto values = AllocateSolverBuffer<double>(allocator, layout.elements);
  const NDArray<double, 2> s(layout.Bind(values.Span(), 0), {n, n});
  const NDArray<double, 2> a(layout.Bind(values.Span(), 1), {n, n});
  const NDArray<double, 1> g(layout.Bind(values.Span(), 2), {n});
  const NDArray<double, 1> result(layout.Bind(values.Span(), 3), {n});
  FillInto(s, 0.);
  FillInto(a, 0.);
  for (auto i = 0UZ; i < m; ++i) {
    const auto [p, re_p, im_p] = links[i];
    const std::array bp{std::complex<double>{re_p, 0.},
                        std::complex<double>{0., im_p}};
    ArrayRequire(p < coordinates, ArrayErrorCode::kBounds);
    for (auto j = 0UZ; j < m; ++j) {
      const auto [q, re_q, im_q] = links[j];
      const std::array bq{std::complex<double>{re_q, 0.},
                          std::complex<double>{0., im_q}};
      const auto spq = metric.At({i, j}), apq = block.At({i, j});
      for (auto x = 0UZ; x < axes; ++x) {
        for (auto y = 0UZ; y < axes; ++y) {
          const auto row = axes * p + x, column = axes * q + y;
          const auto weight = std::conj(bp[x]) * bq[y];
          s.At({row, column}) += std::real(weight * spq);
          a.At({row, column}) += std::real(weight * apq);
        }
      }
    }
  }
  for (auto i = 0UZ; i < coordinates; ++i) {
    g.At({axes * i}) = coupling[i].real();
    if (axes == 2) {
      g.At({2 * i + 1}) = coupling[i].imag();
    }
  }
  MCSCFSuperCIStepInto<perturbative>(s.AsConst(), a.AsConst(), g.AsConst(),
                                     result, allocator, limit - layout.Bytes(),
                                     radius);
  for (auto i = 0UZ; i < coordinates; ++i) {
    output[i] = {result.At({axes * i}),
                 axes == 1 ? 0. : result.At({2 * i + 1})};
  }
}

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_SUPERCI_HPP
