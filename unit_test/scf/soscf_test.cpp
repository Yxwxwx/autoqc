#include "scf/soscf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <type_traits>

#include <gtest/gtest.h>

#include "scf/symmetry_orbitals.hpp"
#include "utils/allocator.hpp"
#include "utils/double_group.hpp"
#include "utils/eigensolver.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/point_group.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry_basis.hpp"

namespace autoqc {

static_assert(
    std::same_as<SCFOrbitalChartFor<std::nullptr_t>, SCFOrbitalChart>);
static_assert(std::same_as<SCFOrbitalChartFor<SCFSOSCFWorkspace<
                               std::complex<double>, SCFKramersOrbitalChart>>,
                           SCFKramersOrbitalChart>);
static_assert(!std::is_default_constructible_v<SCFKramersOrbitalChart>);

// Independent full-matrix products and physical AO density/Fock oracle.
template <class T, std::size_t channels>
void CheckOrbitalChart(std::array<double, channels * 4> occupations,
                       std::array<std::uint8_t, 4> active = {1, 1, 1, 1}) {
  constexpr std::size_t kN = 4;
  std::array<std::array<std::size_t, 2>, 6> pairs{};
  std::size_t count = 0;
  for (std::size_t p = 0; p < kN; ++p) {
    for (std::size_t q = p + 1; q < kN; ++q) {
      bool differs = false;
      for (std::size_t h = 0; h < channels; ++h) {
        differs |= occupations[h * kN + p] != occupations[h * kN + q];
      }
      if (active[p] && active[q] && differs) {
        pairs[count++] = {p, q};
      }
    }
  }
  BudgetAllocator budget(SystemAllocator());
  const NDArray<const double, 2> filling(occupations, {channels, kN});
  const SCFOrbitalChart chart(filling, budget.GetAllocator(), active);
  ASSERT_EQ(chart.Coordinates(), count);
  std::array<T, 6> coordinates{}, gradient{};
  std::array<T, 16> base{}, rotated{};
  for (std::size_t i = 0; i < kN; ++i) {
    base[i * kN + i] = 1 / std::sqrt(1. + static_cast<double>(i));
  }
  const auto oracle_rotate = [&](const auto& x) {
    auto c = base;
    for (std::size_t k = 0; k < count; ++k) {
      const auto p = pairs[k][0], q = pairs[k][1];
      const double r = std::abs(x[k]);
      const auto b = (r == 0 ? 1. : std::sin(r) / r) * x[k];
      std::array<T, 16> u{}, next{};
      for (std::size_t i = 0; i < kN; ++i) {
        u[i * kN + i] = 1;
      }
      u[p * kN + p] = u[q * kN + q] = std::cos(r);
      u[q * kN + p] = b;
      u[p * kN + q] = -ArrayConjugate(b);
      for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kN; ++j) {
          for (std::size_t t = 0; t < kN; ++t) {
            next[i * kN + j] += c[i * kN + t] * u[t * kN + j];
          }
        }
      }
      c = next;
    }
    return c;
  };
  const auto energy = [&](const auto& x, std::array<T, channels * 16>* mo) {
    const auto c = oracle_rotate(x);
    std::array<T, channels * 16> d{}, hcore{}, f{};
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kN; ++j) {
          const auto ij = h * 16 + i * kN + j;
          for (std::size_t k = 0; k < kN; ++k) {
            d[ij] += c[i * kN + k] * occupations[h * kN + k] *
                     ArrayConjugate(c[j * kN + k]);
          }
          hcore[ij] = (i == j ? static_cast<double>(i) - 2
                              : .2 * static_cast<double>(i + j + h + 1));
          if constexpr (!std::is_same_v<T, double>) {
            hcore[ij] +=
                T(0, .1 * (static_cast<double>(i) - static_cast<double>(j)));
          }
        }
      }
    }
    double value = 0;
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kN; ++j) {
          const auto ij = h * 16 + i * kN + j;
          const double factor = .07 * static_cast<double>((i + 1) * (j + 1));
          f[ij] = hcore[ij] + factor * d[ij];
          if constexpr (channels == 2) {
            f[ij] += .3 * factor * d[(1 - h) * 16 + i * kN + j];
          }
          value += .5 * std::real((hcore[ij] + f[ij]) * d[h * 16 + j * kN + i]);
        }
      }
    }
    if (mo) {
      mo->fill(T{});
      for (std::size_t h = 0; h < channels; ++h) {
        for (std::size_t p = 0; p < kN; ++p) {
          for (std::size_t q = 0; q < kN; ++q) {
            for (std::size_t i = 0; i < kN; ++i) {
              for (std::size_t j = 0; j < kN; ++j) {
                (*mo)[h * 16 + p * kN + q] += ArrayConjugate(c[i * kN + p]) *
                                              f[h * 16 + i * kN + j] *
                                              c[j * kN + q];
              }
            }
          }
        }
      }
    }
    return value;
  };
  auto scratch = AllocateSolverBuffer<T>(budget.GetAllocator(),
                                         chart.GradientWorkspaceElements());
  const auto allocations = budget.Stats().allocations;
  for (double amplitude : {0., 1e-10, .31}) {
    for (std::size_t k = 0; k < count; ++k) {
      coordinates[k] = amplitude * std::sin(static_cast<double>(k + 1));
      if constexpr (!std::is_same_v<T, double>) {
        coordinates[k] +=
            T(0, amplitude * std::cos(static_cast<double>(k + 2)));
      }
    }
    const NDArray<const T, 1> x(std::span(coordinates).first(count), {count});
    const NDArray<T, 1> g(std::span(gradient).first(count), {count});
    std::array<T, channels * 16> mo{};
    (void)energy(coordinates, &mo);
    chart.GradientInto(NDArray<const T, 3>(mo, {channels, kN, kN}), x, g,
                       scratch.Span());
    chart.RotateInto(NDArray<const T, 2>(base, {kN, kN}), x,
                     NDArray<T, 2>(rotated, {kN, kN}));
    const auto expected = oracle_rotate(coordinates);
    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_NEAR(std::abs(rotated[i] - expected[i]), 0, 2e-12);
    }
    for (std::size_t p = 0; p < kN; ++p) {
      for (std::size_t q = 0; q < kN; ++q) {
        T metric{};
        for (std::size_t i = 0; i < kN; ++i) {
          metric += ArrayConjugate(rotated[i * kN + p]) *
                    (1 + static_cast<double>(i)) * rotated[i * kN + q];
        }
        EXPECT_NEAR(std::abs(metric - T(p == q ? 1 : 0)), 0, 2e-12);
      }
    }
    for (std::size_t k = 0; k < count; ++k) {
      for (int part = 0; part < (std::is_same_v<T, double> ? 1 : 2); ++part) {
        constexpr double kStep = 1e-5;
        T displacement{kStep};
        if constexpr (!std::is_same_v<T, double>) {
          if (part) {
            displacement = T(0, kStep);
          }
        }
        auto plus = coordinates, minus = coordinates;
        plus[k] += displacement;
        minus[k] -= displacement;
        const double finite_difference =
            (energy(plus, nullptr) - energy(minus, nullptr)) / (2 * kStep);
        const double analytic =
            part ? std::imag(gradient[k]) : std::real(gradient[k]);
        EXPECT_NEAR(analytic, finite_difference, 2e-8)
            << "pair=" << k << " part=" << part << " x=" << amplitude;
      }
    }
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);

  // A different, noncanonical base prevents diagonal Fock/gap shortcuts from
  // passing. Retain the same independent full-matrix physical energy oracle.
  base = oracle_rotate(coordinates);
  coordinates.fill(T{});
  std::array<T, channels * 16> origin{};
  const double e0 = energy(coordinates, &origin);
  auto hscratch = AllocateSolverBuffer<T>(budget.GetAllocator(),
                                          chart.HessianWorkspaceElements());
  const auto apply = [&](auto direction, auto output) {
    std::array<T, 16> dc{};
    std::array<T, channels * 16> dd{}, mo_response{}, density_response{};
    for (std::size_t k = 0; k < count; ++k) {
      const auto [p, q] = pairs[k];
      for (std::size_t i = 0; i < kN; ++i) {
        dc[i * kN + p] += base[i * kN + q] * direction.At({k});
        dc[i * kN + q] -= base[i * kN + p] * ArrayConjugate(direction.At({k}));
      }
    }
    chart.DensityResponseAtOriginInto(
        direction, NDArray<T, 3>(density_response, {channels, kN, kN}));
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kN; ++j) {
          T transformed{};
          for (std::size_t k = 0; k < kN; ++k) {
            dd[h * 16 + i * kN + j] +=
                occupations[h * kN + k] *
                (dc[i * kN + k] * ArrayConjugate(base[j * kN + k]) +
                 base[i * kN + k] * ArrayConjugate(dc[j * kN + k]));
            for (std::size_t l = 0; l < kN; ++l) {
              transformed += base[i * kN + k] *
                             density_response[h * 16 + k * kN + l] *
                             ArrayConjugate(base[j * kN + l]);
            }
          }
          EXPECT_NEAR(std::abs(transformed - dd[h * 16 + i * kN + j]), 0,
                      2e-13);
        }
      }
    }
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t p = 0; p < kN; ++p) {
        for (std::size_t q = 0; q < kN; ++q) {
          for (std::size_t i = 0; i < kN; ++i) {
            for (std::size_t j = 0; j < kN; ++j) {
              T response = dd[h * 16 + i * kN + j];
              if constexpr (channels == 2) {
                response += .3 * dd[(1 - h) * 16 + i * kN + j];
              }
              mo_response[h * 16 + p * kN + q] +=
                  ArrayConjugate(base[i * kN + p]) *
                  (.07 * static_cast<double>((i + 1) * (j + 1))) * response *
                  base[j * kN + q];
            }
          }
        }
      }
    }
    chart.HessianAtOriginInto(
        NDArray<const T, 3>(origin, {channels, kN, kN}),
        NDArray<const T, 3>(mo_response, {channels, kN, kN}), direction, output,
        hscratch.Span());
  };
  const auto gradient_at = [&](const auto& x, auto& result) {
    std::array<T, channels * 16> mo{};
    (void)energy(x, &mo);
    chart.GradientInto(NDArray<const T, 3>(mo, {channels, kN, kN}),
                       NDArray<const T, 1>(std::span(x).first(count), {count}),
                       NDArray<T, 1>(std::span(result).first(count), {count}),
                       scratch.Span());
  };
  std::array<T, 6> v{}, hv{}, u{}, hu{};
  for (std::size_t k = 0; k < count; ++k) {
    v[k] = .3 * std::sin(static_cast<double>(k + 1));
    u[k] = .4 * std::cos(static_cast<double>(k + 1));
    if constexpr (!std::is_same_v<T, double>) {
      v[k] += T(0, .2 * std::cos(static_cast<double>(k + 2)));
      u[k] += T(0, .3 * std::sin(static_cast<double>(k + 2)));
    }
  }
  const auto run = [&](const auto& x, auto& y) {
    apply(NDArray<const T, 1>(std::span(x).first(count), {count}),
          NDArray<T, 1>(std::span(y).first(count), {count}));
  };
  const auto prepared_allocations = budget.Stats().allocations;
  run(v, hv);
  run(u, hu);
  double uv = 0, vu = 0, vv = 0;
  for (std::size_t k = 0; k < count; ++k) {
    uv += std::real(ArrayConjugate(u[k]) * hv[k]);
    vu += std::real(ArrayConjugate(hu[k]) * v[k]);
    vv += std::real(ArrayConjugate(v[k]) * hv[k]);
  }
  EXPECT_NEAR(uv, vu, 2e-11);
  for (double step : {1e-3, 1e-4, 1e-5}) {
    auto plus = v, minus = v;
    std::array<T, 6> gp{}, gm{};
    for (std::size_t k = 0; k < count; ++k) {
      plus[k] *= step;
      minus[k] *= -step;
    }
    gradient_at(plus, gp);
    gradient_at(minus, gm);
    double max_abs = 0, norm_error = 0, norm_reference = 0;
    for (std::size_t k = 0; k < count; ++k) {
      const auto reference = (gp[k] - gm[k]) / (2 * step);
      const auto error = std::abs(hv[k] - reference);
      max_abs = std::max(max_abs, error);
      norm_error += error * error;
      norm_reference += std::norm(reference);
      EXPECT_NEAR(error, 0, std::max(2e-8, 20 * step * step));
    }
    msg::println(
        "Hv complex={} channels={} pairs={} step={} max_abs={:.6e} "
        "norm_error={:.6e}",
        !std::is_same_v<T, double>, channels, count, step, max_abs,
        std::sqrt(norm_error) / std::max(1., std::sqrt(norm_reference)));
    if (step == 1e-4) {
      EXPECT_NEAR((energy(plus, nullptr) + energy(minus, nullptr) - 2 * e0) /
                      (step * step),
                  vv, 2e-6);
      // Full density difference, independent of the analytic response formula.
      const auto cp = oracle_rotate(plus), cm = oracle_rotate(minus);
      std::array<T, channels * 16> dmo{};
      chart.DensityResponseAtOriginInto(
          NDArray<const T, 1>(std::span(v).first(count), {count}),
          NDArray<T, 3>(dmo, {channels, kN, kN}));
      for (std::size_t h = 0; h < channels; ++h) {
        for (std::size_t i = 0; i < kN; ++i) {
          for (std::size_t j = 0; j < kN; ++j) {
            T fd{}, expected{};
            for (std::size_t k = 0; k < kN; ++k) {
              fd += occupations[h * kN + k] *
                    (cp[i * kN + k] * ArrayConjugate(cp[j * kN + k]) -
                     cm[i * kN + k] * ArrayConjugate(cm[j * kN + k])) /
                    (2 * step);
              for (std::size_t l = 0; l < kN; ++l) {
                expected += base[i * kN + k] * dmo[h * 16 + k * kN + l] *
                            ArrayConjugate(base[j * kN + l]);
              }
            }
            EXPECT_NEAR(std::abs(fd - expected), 0, 2e-8);
          }
        }
      }
    }
  }
  run(coordinates, hv);
  for (auto value : hv) {
    EXPECT_EQ(value, T{});
  }
  EXPECT_EQ(budget.Stats().allocations, prepared_allocations);

#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
  // Use the actual nonredundant real dimension, including imaginary directions.
  NDArraySpace<T, double> space(count);
  const auto dim = space.Dimension();
  std::array<double, 144> oracle{};
  for (std::size_t j = 0; j < dim; ++j) {
    std::array<T, 6> plus{}, minus{}, gp{}, gm{};
    constexpr double kStep = 1e-5;
    const auto index = j % count;
    T unit{1};
    if constexpr (!std::is_same_v<T, double>) {
      if (j >= count) {
        unit = T{0, 1};
      }
    }
    plus[index] = kStep * unit;
    minus[index] = -kStep * unit;
    gradient_at(plus, gp);
    gradient_at(minus, gm);
    for (std::size_t i = 0; i < dim; ++i) {
      const auto value = (gp[i % count] - gm[i % count]) / (2 * kStep);
      oracle[i * dim + j] = i < count ? std::real(value) : std::imag(value);
    }
  }
  // Remove only finite-difference roundoff from the independent oracle before
  // passing it to the strict Hermitian eigensolver; production Hv is untouched.
  for (std::size_t i = 0; i < dim; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      EXPECT_NEAR(oracle[i * dim + j], oracle[j * dim + i], 2e-8);
      oracle[i * dim + j] = oracle[j * dim + i] =
          .5 * (oracle[i * dim + j] + oracle[j * dim + i]);
    }
  }
  std::array<double, 12> eigenvalues{};
  std::array<double, 144> eigenvectors{};
  NDArraySpace<double> oracle_space(dim);
  const auto oracle_plan = SolverWorkspacePlan<decltype(oracle_space)>::Prepare(
      oracle_space, 0, 0, 0, 0, EighWorkspace<double>(dim));
  auto lwork = oracle_plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(lwork);
  SolverWorkspace oracle_workspace(oracle_plan, oracle_space,
                                   lwork.Value().Span());
  ASSERT_EQ(EighInto(NDArray<const double, 2>(oracle, {dim, dim}),
                     NDArray<double, 1>(eigenvalues, {dim}),
                     NDArray<double, 2>(eigenvectors, {dim, dim}),
                     oracle_workspace.Lapack()),
            0);
  EigenSolverOptions options;
  options.block_size = 1;
  options.restart_keep = 1;
  options.max_subspace = dim;
  options.tolerance = {1e-11, 1e-10};
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  std::array<T, 6> eigvec{};
  std::array<double, 1> roots{};
  std::array<EigenRootReport, 1> reports{};
  const auto eigen_allocations = budget.Stats().allocations;
  const auto solved = DavidsonInto(
      space, apply, IdentityPreconditioner{},
      space.ReadOnly(space.Bind(std::span(v).first(count), 1)),
      std::span(roots), space.Bind(std::span(eigvec).first(count), 1),
      std::span(reports), options, workspace);
  ASSERT_EQ(solved.solve.status, SolverStatus::kConverged);
  EXPECT_TRUE(reports[0].verified);
  EXPECT_NEAR(roots[0], eigenvalues[0], 2e-8);
  msg::println(
      "Hv lowest_root={:.12e} oracle_error={:.6e} residual={:.6e} "
      "workspace_bytes={}",
      roots[0], std::abs(roots[0] - eigenvalues[0]), reports[0].residual,
      chart.HessianWorkspaceElements() * sizeof(T));
  EXPECT_LE(reports[0].residual, reports[0].threshold);
  EXPECT_EQ(budget.Stats().allocations, eigen_allocations);
#endif
}

TEST(SOSCF, FixedChartPhysicalGradientMatchesFiniteDifferences) {
  CheckOrbitalChart<double, 1>({2, 2, 0, 0});
  CheckOrbitalChart<double, 1>({1, 1, 0, 0});
  CheckOrbitalChart<double, 2>({1, 1, 0, 0, 1, 0, 0, 0});
  CheckOrbitalChart<std::complex<double>, 1>({1, 1, 0, 0});
  CheckOrbitalChart<std::complex<double>, 1>({0, 0, 1, 0}, {0, 0, 1, 1});
}

TEST(SOSCF, ChartSnapshotsMetadataAndRejectsInvalidWrites) {
  std::array<double, 2> occ{2, 0};
  const NDArray<const double, 2> occupations(occ, {1, 2});
  BudgetAllocator budget(SystemAllocator());
  {
    const SCFOrbitalChart chart(occupations, budget.GetAllocator());
    EXPECT_EQ(chart.MetadataBytes(),
              2 * sizeof(double) + 2 * sizeof(std::size_t));
    EXPECT_THROW(SCFOrbitalChart(occupations, SystemAllocator(), {},
                                 chart.MetadataBytes() - 1),
                 ArrayError);
    std::array<double, 4> f{1, .3, .3, 2}, base{1, 0, 0, 1}, rotated{};
    std::array<double, 1> x{0}, result{42};
    std::array<double, 9> scratch{};
    const NDArray<const double, 3> fm(f, {1, 2, 2});
    const NDArray<const double, 1> coordinates(x, {1});
    const NDArray<double, 1> output(result, {1});
    occ = {0, 2};
    const auto allocations = budget.Stats().allocations;
    chart.GradientInto(fm, coordinates, output, std::span(scratch));
    EXPECT_NEAR(result[0], 1.2, 1e-14);
    const double expected = result[0];
    auto gradient = [&] {
      chart.GradientInto(fm, coordinates, output, std::span(scratch));
    };
    f[1] = .4;
    EXPECT_THROW(gradient(), ArrayError);
    EXPECT_EQ(result[0], expected);
    f[1] = .3;
    f[0] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(gradient(), ArrayError);
    EXPECT_EQ(result[0], expected);
    f[0] = 1;
    x[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(gradient(), ArrayError);
    EXPECT_THROW(
        chart.RotateInto(NDArray<const double, 2>(base, {2, 2}), coordinates,
                         NDArray<double, 2>(rotated, {2, 2})),
        ArrayError);
    EXPECT_EQ(result[0], expected);
    EXPECT_EQ(rotated, (std::array<double, 4>{}));
    x[0] = 0;
    EXPECT_THROW(chart.GradientInto(fm, coordinates, output,
                                    std::span(scratch).first(8)),
                 ArrayError);
    EXPECT_THROW(chart.GradientInto(fm, coordinates, NDArray<double, 1>(x, {1}),
                                    std::span(scratch)),
                 ArrayError);
    EXPECT_THROW(
        chart.GradientInto(fm, coordinates, NDArray<double, 1>(scratch, {1}),
                           std::span(scratch)),
        ArrayError);
    EXPECT_THROW(
        chart.RotateInto(NDArray<const double, 2>(base, {2, 2}), coordinates,
                         NDArray<double, 2>(base, {2, 2})),
        ArrayError);
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  occ[0] = .5;
  EXPECT_THROW(SCFOrbitalChart(occupations, SystemAllocator()), ArrayError);
  occ[0] = 1;
  const std::array<std::uint8_t, 2> invalid{1, 2};
  EXPECT_THROW(SCFOrbitalChart(occupations, SystemAllocator(), invalid),
               ArrayError);
  EXPECT_THROW(SCFOrbitalChart(occupations, SystemAllocator(),
                               std::span(invalid).first(1)),
               ArrayError);
  BudgetAllocator empty(SystemAllocator(), 0);
  EXPECT_THROW(SCFOrbitalChart(occupations, empty.GetAllocator()),
               std::bad_alloc);
  EXPECT_EQ(empty.Stats().live_bytes, 0);
}

TEST(SOSCF, ComplexStridedViewsAndFrozenOrbitalsKeepTheirMeaning) {
  using C = std::complex<double>;
  const std::array<double, 4> occ{0, 0, 1, 0};
  const std::array<std::uint8_t, 4> active{0, 0, 1, 1};
  const SCFOrbitalChart chart(NDArray<const double, 2>(occ, {1, 4}),
                              SystemAllocator(), active);
  ASSERT_EQ(chart.Coordinates(), 1);
  std::array<C, 16> base{}, reversed{}, ordinary{}, strided{}, f{};
  for (std::size_t i = 0; i < 4; ++i) {
    base[4 * i + i] = 1;
  }
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      reversed[4 * (3 - i) + j] = std::conj(base[4 * i + j]);
    }
  }
  std::array<C, 1> x{C(.2, .17)}, conjugated{std::conj(x[0])}, g{}, other{};
  const NDArray<const C, 1> coordinates(x, {1});
  const NDArray<const C, 1> conjugate_coordinates(conjugated, {1}, {1}, 0,
                                                  true);
  chart.RotateInto(NDArray<const C, 2>(base, {4, 4}), coordinates,
                   NDArray<C, 2>(ordinary, {4, 4}));
  chart.RotateInto(NDArray<const C, 2>(reversed, {4, 4}, {-4, 1}, 12, true),
                   conjugate_coordinates,
                   NDArray<C, 2>(strided, {4, 4}, {-4, 1}, 12));
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      EXPECT_NEAR(std::abs(strided[4 * (3 - i) + j] - ordinary[4 * i + j]), 0,
                  1e-14);
      if (j < 2) {
        EXPECT_EQ(ordinary[4 * i + j], base[4 * i + j]);
      }
      f[4 * i + j] = C(.1 * static_cast<double>(i + j),
                       .2 * (static_cast<double>(i) - static_cast<double>(j)));
    }
  }
  std::array<C, 33> scratch{};
  chart.GradientInto(NDArray<const C, 3>(f, {1, 4, 4}), coordinates,
                     NDArray<C, 1>(g, {1}), std::span(scratch));
  for (auto& v : f) {
    v = std::conj(v);
  }
  chart.GradientInto(NDArray<const C, 3>(f, {1, 4, 4}, {16, 4, 1}, 0, true),
                     conjugate_coordinates, NDArray<C, 1>(other, {1}),
                     std::span(scratch));
  EXPECT_NEAR(std::abs(g[0] - other[0]), 0, 1e-14);
}

TEST(SOSCF, PhysicalMatricesUseOneHermitianScalePerChannel) {
  using C = std::complex<double>;
  const std::array<double, 3> occ{0, 1, 0};
  const std::array<std::uint8_t, 3> active{0, 1, 1};
  BudgetAllocator budget(SystemAllocator());
  const SCFOrbitalChart chart(NDArray<const double, 2>(occ, {1, 3}),
                              budget.GetAllocator(), active);
  // RKB sea energies amplify absolute MO-transform roundoff at small entries.
  std::array<C, 9> f{C(-37565), C(.0003 + 1.06e-11), C{}, C(.0003),
                     C(1),      C(.25, -.125),       C{}, C(.25, .125),
                     C(2)};
  std::array<C, 9> response{};
  std::array<C, 1> zero{}, direction{C(.3, .2)}, result{C(42)};
  std::array<C, 28> scratch{};
  const auto allocations = budget.Stats().allocations;
  const auto gradient = [&] {
    chart.GradientInto(NDArray<const C, 3>(f, {1, 3, 3}),
                       NDArray<const C, 1>(zero, {1}),
                       NDArray<C, 1>(result, {1}), std::span(scratch));
  };
  const auto hessian = [&] {
    chart.HessianAtOriginInto(NDArray<const C, 3>(f, {1, 3, 3}),
                              NDArray<const C, 3>(response, {1, 3, 3}),
                              NDArray<const C, 1>(direction, {1}),
                              NDArray<C, 1>(result, {1}), std::span(scratch));
  };
  gradient();
  EXPECT_NEAR(std::abs(result[0] - C(.5, .25)), 0, 1e-14);
  hessian();
  EXPECT_NEAR(std::abs(result[0] - 2. * direction[0]), 0, 1e-14);
  result[0] = 42;
  response[1] = 1e-8;  // A large Fock cannot mask a bad response matrix.
  EXPECT_THROW(hessian(), ArrayError);
  EXPECT_EQ(result[0], C(42));
  f[1] += 1e-4;
  EXPECT_THROW(gradient(), ArrayError);
  EXPECT_EQ(result[0], C(42));
  f[1] = f[3];
  f[0] =
      C(std::numeric_limits<double>::max(), std::numeric_limits<double>::max());
  EXPECT_THROW(gradient(), ArrayError);
  EXPECT_EQ(result[0], C(42));
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(SOSCF, PairSelectionIsPreparedAndCountsOnlyAllowedCoordinates) {
  const std::array<double, 4> occupations{1, 1, 0, 0};
  BudgetAllocator budget(SystemAllocator());
  const auto view = NDArray<const double, 2>(occupations, {1, 4});
  const auto before = budget.Stats().live_bytes;
  const SCFOrbitalChart chart(
      view, budget.GetAllocator(), {}, kMaxAllocation,
      [](std::size_t p, std::size_t q) { return p % 2 != q % 2; });
  EXPECT_EQ(chart.Coordinates(), 2U);
  EXPECT_EQ(chart.Pairs()[0], (SCFOrbitalChart::Pair{0, 3}));
  EXPECT_EQ(chart.Pairs()[1], (SCFOrbitalChart::Pair{1, 2}));
  EXPECT_EQ(chart.MetadataBytes(),
            4 * sizeof(double) + 2 * sizeof(SCFOrbitalChart::Pair));
  EXPECT_EQ(budget.Stats().live_bytes - before, chart.MetadataBytes());
  EXPECT_THROW(
      (SCFOrbitalChart(
          view, budget.GetAllocator(), {}, chart.MetadataBytes() - 1,
          [](std::size_t p, std::size_t q) { return p % 2 != q % 2; })),
      ArrayError);
  std::size_t calls = 0;
  EXPECT_THROW(
      (SCFOrbitalChart(view, budget.GetAllocator(), {}, kMaxAllocation,
                       [&](std::size_t, std::size_t) { return ++calls > 6; })),
      ArrayError);
}

TEST(SOSCF, EmptyAndFullyFrozenChartsHaveNoRotations) {
  const SCFOrbitalChart empty(
      NDArray<const double, 2>(std::span<const double>{}, {1, 0}),
      SystemAllocator());
  EXPECT_EQ(empty.Coordinates(), 0);
  EXPECT_EQ(empty.GradientWorkspaceElements(), 0);
  NDArray<double, 1> x(std::span<double>{}, {0});
  empty.GradientInto(
      NDArray<const double, 3>(std::span<const double>{}, {1, 0, 0}),
      x.AsConst(), x, std::span<double>{});
  empty.RotateInto(NDArray<const double, 2>(std::span<const double>{}, {0, 0}),
                   x.AsConst(),
                   NDArray<double, 2>(std::span<double>{}, {0, 0}));
  const std::array<double, 2> occ{2, 0};
  const std::array<std::uint8_t, 2> active{0, 0};
  const SCFOrbitalChart frozen(NDArray<const double, 2>(occ, {1, 2}),
                               SystemAllocator(), active);
  EXPECT_EQ(frozen.Coordinates(), 0);
  std::array<double, 4> base{1, 0, 0, 1}, result{};
  frozen.RotateInto(NDArray<const double, 2>(base, {2, 2}), x.AsConst(),
                    NDArray<double, 2>(result, {2, 2}));
  EXPECT_EQ(base, result);
  EXPECT_THROW(
      SCFOrbitalChart(NDArray<const double, 2>(
                          std::span<const double>{},
                          {std::numeric_limits<std::size_t>::max(), 0}),
                      SystemAllocator()),
      ArrayError);
}

TEST(SOSCF, IndependentUHFChartsRetainPhysicalSpinCoupling) {
  const std::array<double, 2> occupations{1, 0};
  const SCFOrbitalChart chart(NDArray<const double, 2>(occupations, {1, 2}),
                              SystemAllocator());
  const auto evaluate = [&](std::array<double, 2> x,
                            std::array<double, 2>* gradient) {
    std::array<std::array<double, 2>, 2> occupied{};
    for (std::size_t h = 0; h < 2; ++h) {
      occupied[h] = {std::cos(x[h]), std::sin(x[h])};
    }
    const double overlap =
        occupied[0][0] * occupied[1][0] + 2 * occupied[0][1] * occupied[1][1];
    double energy = .3 * overlap * overlap;
    for (std::size_t h = 0; h < 2; ++h) {
      const std::array<double, 4> core{-1., .1 + .1 * static_cast<double>(h),
                                       .1 + .1 * static_cast<double>(h), .5};
      std::array<double, 4> fock{}, mo{};
      const auto& v = occupied[1 - h];
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          fock[2 * i + j] =
              core[2 * i + j] +
              .3 * static_cast<double>((i + 1) * (j + 1)) * v[i] * v[j];
          energy += occupied[h][i] * core[2 * i + j] * occupied[h][j];
        }
      }
      if (gradient) {
        const std::array<double, 4> c{occupied[h][0], -occupied[h][1],
                                      occupied[h][1], occupied[h][0]};
        for (std::size_t p = 0; p < 2; ++p) {
          for (std::size_t q = 0; q < 2; ++q) {
            for (std::size_t i = 0; i < 2; ++i) {
              for (std::size_t j = 0; j < 2; ++j) {
                mo[2 * p + q] += c[2 * i + p] * fock[2 * i + j] * c[2 * j + q];
              }
            }
          }
        }
        std::array<double, 9> scratch{};
        chart.GradientInto(
            NDArray<const double, 3>(mo, {1, 2, 2}),
            NDArray<const double, 1>(std::span(x).subspan(h, 1), {1}),
            NDArray<double, 1>(std::span(*gradient).subspan(h, 1), {1}),
            std::span(scratch));
      }
    }
    return energy;
  };
  std::array<double, 2> x{.2, -.3}, gradient{};
  (void)evaluate(x, &gradient);
  constexpr double kStep = 1e-5;
  for (std::size_t h = 0; h < 2; ++h) {
    auto plus = x, minus = x;
    plus[h] += kStep;
    minus[h] -= kStep;
    EXPECT_NEAR(
        gradient[h],
        (evaluate(plus, nullptr) - evaluate(minus, nullptr)) / (2 * kStep),
        2e-8);
  }
  auto changed = x;
  changed[1] += .1;
  std::array<double, 2> other{};
  (void)evaluate(changed, &other);
  EXPECT_GT(std::abs(other[0] - gradient[0]), 1e-3);
  const std::array<double, 2> direction{.4, -.7};
  std::array<double, 2> plus{}, minus{}, gp{}, gm{}, hv{};
  for (std::size_t h = 0; h < 2; ++h) {
    plus[h] = kStep * direction[h];
    minus[h] = -plus[h];
    std::array<double, 4> f{-.7, .1 + .1 * static_cast<double>(h),
                            .1 + .1 * static_cast<double>(h), .5};
    std::array<double, 4> response{0, .6 * direction[1 - h],
                                   .6 * direction[1 - h], 0};
    std::array<double, 13> scratch{};
    chart.HessianAtOriginInto(
        NDArray<const double, 3>(f, {1, 2, 2}),
        NDArray<const double, 3>(response, {1, 2, 2}),
        NDArray<const double, 1>(std::span(direction).subspan(h, 1), {1}),
        NDArray<double, 1>(std::span(hv).subspan(h, 1), {1}),
        std::span(scratch));
    EXPECT_NEAR(hv[h], 2.4 * direction[h] + 1.2 * direction[1 - h], 1e-14);
  }
  (void)evaluate(plus, &gp);
  (void)evaluate(minus, &gm);
  for (std::size_t h = 0; h < 2; ++h) {
    EXPECT_NEAR(hv[h], (gp[h] - gm[h]) / (2 * kStep), 2e-8);
  }
}

TEST(SOSCF, ReservedChartRebindsWithoutAllocation) {
  BudgetAllocator budget(SystemAllocator());
  auto chart = SCFOrbitalChart::Reserve(4, 2, budget.GetAllocator());
  EXPECT_EQ(chart.Coordinates(), 0U);
  const auto allocated = budget.Stats().allocations;
  std::array<double, 8> occupation{1, 1, 0, 0, 1, 0, 0, 0};
  chart.Reset(NDArray<const double, 2>(occupation, {2, 4}));
  EXPECT_EQ(chart.Coordinates(), 5U);
  const std::array<std::uint8_t, 4> active{0, 1, 1, 0};
  chart.Reset(NDArray<const double, 2>(occupation, {2, 4}), active);
  EXPECT_EQ(chart.Coordinates(), 1U);
  occupation[0] = .5;
  EXPECT_THROW(chart.Reset(NDArray<const double, 2>(occupation, {2, 4})),
               ArrayError);
  EXPECT_EQ(chart.Coordinates(), 1U);
  EXPECT_EQ(budget.Stats().allocations, allocated);
}

TEST(SOSCF, HessianRejectsInvalidBindingsBeforePublishing) {
  using C = std::complex<double>;
  const std::array<double, 2> occ{2, 0};
  BudgetAllocator budget(SystemAllocator());
  const SCFOrbitalChart chart(NDArray<const double, 2>(occ, {1, 2}),
                              budget.GetAllocator());
  std::array<C, 4> f{1, C(.2, -.1), C(.2, .1), 2}, response{};
  std::array<C, 1> v{C(.25, .3)}, out{42};
  std::array<C, 13> scratch{};
  const NDArray<const C, 3> fm(f, {1, 2, 2}), rm(response, {1, 2, 2});
  const NDArray<const C, 1> x(v, {1});
  const NDArray<C, 1> y(out, {1});
  auto apply = [&] {
    chart.HessianAtOriginInto(fm, rm, x, y, std::span(scratch));
  };
  const auto allocations = budget.Stats().allocations;
  apply();
  EXPECT_NEAR(std::abs(out[0] - 4. * v[0]), 0, 1e-14);
  const auto expected = out;
  std::array<C, 4> backwards{};
  for (std::size_t i = 0; i < 4; ++i) {
    backwards[3 - i] = std::conj(f[i]);
  }
  const NDArray<const C, 3> reversed(backwards, {1, 2, 2}, {4, -2, -1}, 3,
                                     true);
  chart.HessianAtOriginInto(reversed, rm, x, y, std::span(scratch));
  EXPECT_EQ(out, expected);
  EXPECT_THROW(
      chart.HessianAtOriginInto(fm, rm, x, y, std::span(scratch).first(12)),
      ArrayError);
  EXPECT_THROW(chart.HessianAtOriginInto(fm, rm, x, NDArray<C, 1>(scratch, {1}),
                                         std::span(scratch)),
               ArrayError);
  EXPECT_THROW(chart.HessianAtOriginInto(fm, rm, x, NDArray<C, 1>(v, {1}),
                                         std::span(scratch)),
               ArrayError);
  EXPECT_THROW(chart.HessianAtOriginInto(
                   fm, rm, x, NDArray<C, 1>(response, {1}), std::span(scratch)),
               ArrayError);
  EXPECT_THROW(
      chart.HessianAtOriginInto(
          fm, rm, x, NDArray<C, 1>(out, {1}, {1}, 0, true), std::span(scratch)),
      ArrayError);
  response[1] = .1;
  EXPECT_THROW(apply(), ArrayError);
  response[1] = 0;
  response[0] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(apply(), ArrayError);
  response[0] = 0;
  v[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(apply(), ArrayError);
  v[0] = 1;
  f[3] = std::numeric_limits<double>::max();
  EXPECT_THROW(apply(), ArrayError);
  EXPECT_EQ(out, expected);
  std::array<C, 4> density{42, 42, 42, 42};
  const auto sentinel = density;
  const NDArray<C, 3> d(density, {1, 2, 2});
  v[0] = std::numeric_limits<double>::max();
  EXPECT_THROW(chart.DensityResponseAtOriginInto(x, d), ArrayError);
  EXPECT_EQ(density, sentinel);
  EXPECT_THROW(
      chart.DensityResponseAtOriginInto(NDArray<const C, 1>(density, {1}), d),
      ArrayError);
  EXPECT_EQ(density, sentinel);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(SOSCF, EmptyHessianAndDensityResponseAreDefined) {
  for (std::size_t n : {0U, 1U, 2U}) {
    const std::array<double, 2> occ{1, 1};
    const SCFOrbitalChart chart(NDArray<const double, 2>(occ, {1, n}),
                                SystemAllocator());
    EXPECT_EQ(chart.Coordinates(), 0);
    std::array<double, 4> f{}, d{42, 42, 42, 42};
    std::array<double, 12> scratch{};
    const NDArray<const double, 1> direction(std::span<const double>{}, {0});
    chart.DensityResponseAtOriginInto(direction,
                                      NDArray<double, 3>(d, {1, n, n}));
    for (std::size_t i = 0; i < n * n; ++i) {
      EXPECT_EQ(d[i], 0);
    }
    chart.HessianAtOriginInto(NDArray<const double, 3>(f, {1, n, n}),
                              NDArray<const double, 3>(f, {1, n, n}), direction,
                              NDArray<double, 1>(std::span<double>{}, {0}),
                              std::span(scratch));
  }
}

// Full dense products are deliberately independent of the chart's pair list.
template <std::size_t n>
void CheckKramersChart(std::array<double, n> occupations,
                       std::array<std::uint8_t, n> active) {
  using C = std::complex<double>;
  using Matrix = std::array<C, n * n>;
  constexpr std::size_t kMax = n * n;
  std::array<std::size_t, n> order{};
  Matrix base{};
  for (std::size_t i = 0; i < n / 2; ++i) {
    order[i] = 2 * i + 1;
    order[n / 2 + i] = 2 * i;
    base[(2 * i + 1) * n + 2 * i] = 1 / std::sqrt(1. + static_cast<double>(i));
    base[(2 * i) * n + 2 * i + 1] = 1 / std::sqrt(1. + static_cast<double>(i));
  }
  const auto multiply = [](const Matrix& a, const Matrix& b) {
    Matrix c{};
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t k = 0; k < n; ++k) {
          c[i * n + j] += a[i * n + k] * b[k * n + j];
        }
      }
    }
    return c;
  };
  const auto adjoint = [](const Matrix& a) {
    Matrix result{};
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        result[i * n + j] = std::conj(a[j * n + i]);
      }
    }
    return result;
  };
  std::size_t count = 0;
  for (std::size_t p = 0; p < n; p += 2) {
    for (std::size_t q = p + 2; q < n; q += 2) {
      if (active[p] && active[q] && occupations[p] != occupations[q]) {
        count += 2;
      }
    }
  }
  const auto rotate = [&](const auto& x) {
    Matrix c = base;
    std::size_t k = 0;
    for (std::size_t p = 0; p < n; p += 2) {
      for (std::size_t q = p + 2; q < n; q += 2) {
        if (!active[p] || !active[q] || occupations[p] == occupations[q]) {
          continue;
        }
        for (int kind = 0; kind < 2; ++kind, ++k) {
          Matrix u{};
          for (std::size_t i = 0; i < n; ++i) {
            u[i * n + i] = 1;
          }
          const auto z = x[k];
          const auto r = std::abs(z);
          const auto b = (r == 0 ? 1. : std::sin(r) / r) * z;
          const auto first_q = q + static_cast<std::size_t>(kind);
          const auto second_q = q + 1 - static_cast<std::size_t>(kind);
          u[p * n + p] = u[(p + 1) * n + p + 1] = std::cos(r);
          u[q * n + q] = u[(q + 1) * n + q + 1] = std::cos(r);
          u[first_q * n + p] = b;
          u[p * n + first_q] = -std::conj(b);
          u[second_q * n + p + 1] = (kind ? -1. : 1.) * std::conj(b);
          u[(p + 1) * n + second_q] = (kind ? 1. : -1.) * b;
          c = multiply(c, u);
        }
      }
    }
    return c;
  };
  const auto density = [&](const Matrix& c) {
    Matrix weighted = c;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        weighted[i * n + j] *= occupations[j];
      }
    }
    return multiply(weighted, adjoint(c));
  };
  const auto energy = [&](const auto& x, Matrix* fmo) {
    const auto c = rotate(x), d = density(c);
    Matrix f{};
    double value = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const C h(i == j ? static_cast<double>(i) - 2
                         : .13 * static_cast<double>(i + j + 1),
                  .07 * (static_cast<double>(i) - static_cast<double>(j)));
        f[i * n + j] = h + .37 * d[i * n + j];
        value += std::real((h + .185 * d[i * n + j]) * d[j * n + i]);
      }
    }
    if (fmo) {
      *fmo = multiply(multiply(adjoint(c), f), c);
    }
    return value;
  };
  BudgetAllocator budget(SystemAllocator());
  const SCFKramersOrbitalChart chart(
      NDArray<const double, 2>(occupations, {1, n}), order,
      budget.GetAllocator(), active);
  ASSERT_EQ(chart.Coordinates(), count);
  EXPECT_EQ(chart.MetadataBytes(), budget.Stats().live_bytes);
  auto scratch = AllocateSolverBuffer<C>(budget.GetAllocator(),
                                         chart.HessianWorkspaceElements());
  std::array<C, kMax> x{}, g{}, v{}, u{}, hv{}, hu{};
  const auto input = [&](const auto& a) {
    return NDArray<const C, 1>(std::span(a).first(count), {count});
  };
  const auto output = [&](auto& a) {
    return NDArray<C, 1>(std::span(a).first(count), {count});
  };
  const auto gradient = [&](const auto& a, auto& b) {
    Matrix f{};
    (void)energy(a, &f);
    chart.GradientInto(NDArray<const C, 3>(f, {1, n, n}), input(a), output(b),
                       scratch.Span());
  };
  const auto allocations = budget.Stats().allocations;
  double gradient_abs = 0, gradient_err = 0, gradient_norm = 0;
  for (double amplitude : {0., 1e-10, .16}) {
    for (std::size_t k = 0; k < count; ++k) {
      x[k] = amplitude * C(std::sin(static_cast<double>(k + 1)),
                           std::cos(static_cast<double>(k + 2)));
    }
    Matrix rotated{};
    chart.RotateInto(NDArray<const C, 2>(base, {n, n}), input(x),
                     NDArray<C, 2>(rotated, {n, n}));
    const auto expected = rotate(x);
    for (std::size_t i = 0; i < n * n; ++i) {
      EXPECT_NEAR(std::abs(rotated[i] - expected[i]), 0, 1e-12);
    }
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        C metric{};
        for (std::size_t i = 0; i < n; ++i) {
          const auto pair = i / 2;
          metric += std::conj(rotated[i * n + p]) *
                    (1 + static_cast<double>(pair)) * rotated[i * n + q];
        }
        EXPECT_NEAR(std::abs(metric - C(p == q ? 1 : 0)), 0, 1e-12);
      }
    }
    for (std::size_t j = 0; j < n; j += 2) {
      for (std::size_t i = 0; i < n / 2; ++i) {
        EXPECT_NEAR(std::abs(rotated[order[i] * n + j + 1] +
                             std::conj(rotated[order[n / 2 + i] * n + j])),
                    0, 1e-12);
        EXPECT_NEAR(std::abs(rotated[order[n / 2 + i] * n + j + 1] -
                             std::conj(rotated[order[i] * n + j])),
                    0, 1e-12);
      }
    }
    gradient(x, g);
    for (std::size_t k = 0; k < count; ++k) {
      for (C unit : {C(1), C(0, 1)}) {
        constexpr double kStep = 1e-5;
        auto plus = x, minus = x;
        plus[k] += kStep * unit;
        minus[k] -= kStep * unit;
        const double fd =
            (energy(plus, nullptr) - energy(minus, nullptr)) / (2 * kStep);
        const double error = std::abs(std::real(std::conj(unit) * g[k]) - fd);
        gradient_abs = std::max(gradient_abs, error);
        gradient_err += error * error;
        gradient_norm += fd * fd;
        EXPECT_NEAR(error, 0, 1e-7);
      }
    }
  }
  // Rebase to a nonstationary, noncanonical paired point to expose connection
  // terms in the ordered product chart's Hessian.
  base = rotate(x);
  x.fill(C{});
  Matrix f0{};
  (void)energy(x, &f0);
  for (std::size_t k = 0; k < count; ++k) {
    v[k] = C(.31 * std::sin(static_cast<double>(k + 1)),
             .23 * std::cos(static_cast<double>(k + 2)));
    u[k] = C(.19 * std::cos(static_cast<double>(k + 1)),
             .41 * std::sin(static_cast<double>(k + 2)));
  }
  const auto apply = [&](const auto& direction, auto& result) {
    Matrix dm{}, generator{};
    std::size_t k = 0;
    for (std::size_t p = 0; p < n; p += 2) {
      for (std::size_t q = p + 2; q < n; q += 2) {
        if (!active[p] || !active[q] || occupations[p] == occupations[q]) {
          continue;
        }
        const auto a = direction[k++], b = direction[k++];
        generator[q * n + p] = a;
        generator[p * n + q] = -std::conj(a);
        generator[(q + 1) * n + p + 1] = std::conj(a);
        generator[(p + 1) * n + q + 1] = -a;
        generator[(q + 1) * n + p] = b;
        generator[p * n + q + 1] = -std::conj(b);
        generator[q * n + p + 1] = -std::conj(b);
        generator[(p + 1) * n + q] = b;
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        dm[i * n + j] =
            generator[i * n + j] * (occupations[j] - occupations[i]);
      }
    }
    Matrix actual{},
        response = multiply(multiply(adjoint(base), multiply(multiply(base, dm),
                                                             adjoint(base))),
                            base);
    for (auto& value : response) {
      value *= .37;
    }
    chart.DensityResponseAtOriginInto(input(direction),
                                      NDArray<C, 3>(actual, {1, n, n}));
    for (std::size_t i = 0; i < n * n; ++i) {
      EXPECT_NEAR(std::abs(actual[i] - dm[i]), 0, 1e-12);
    }
    constexpr double kStep = 1e-5;
    auto plus = direction, minus = direction;
    for (std::size_t j = 0; j < count; ++j) {
      plus[j] *= kStep;
      minus[j] *= -kStep;
    }
    const auto dp = density(rotate(plus)), dn = density(rotate(minus));
    const auto ao = multiply(multiply(base, dm), adjoint(base));
    for (std::size_t i = 0; i < n * n; ++i) {
      EXPECT_NEAR(std::abs((dp[i] - dn[i]) / (2 * kStep) - ao[i]), 0, 1e-9);
    }
    chart.HessianAtOriginInto(NDArray<const C, 3>(f0, {1, n, n}),
                              NDArray<const C, 3>(response, {1, n, n}),
                              input(direction), output(result), scratch.Span());
  };
  apply(v, hv);
  apply(u, hu);
  double uv = 0, vu = 0, hessian_abs = 0, hessian_err = 0, hessian_norm = 0;
  for (std::size_t j = 0; j < count; ++j) {
    uv += std::real(std::conj(u[j]) * hv[j]);
    vu += std::real(std::conj(hu[j]) * v[j]);
  }
  EXPECT_NEAR(uv, vu, 1e-10);
  constexpr double kStep = 1e-5;
  auto plus = v, minus = v;
  for (std::size_t j = 0; j < count; ++j) {
    plus[j] *= kStep;
    minus[j] *= -kStep;
  }
  std::array<C, kMax> gp{}, gm{};
  gradient(plus, gp);
  gradient(minus, gm);
  for (std::size_t j = 0; j < count; ++j) {
    const auto reference = (gp[j] - gm[j]) / (2 * kStep);
    const double error = std::abs(hv[j] - reference);
    hessian_abs = std::max(hessian_abs, error);
    hessian_err += error * error;
    hessian_norm += std::norm(reference);
    EXPECT_NEAR(error, 0, 1e-7);
  }
  msg::println(
      "Kramers n={} coordinates={} gradient max_abs={:.6e} norm_error={:.6e}; "
      "Hv max_abs={:.6e} norm_error={:.6e}",
      n, count, gradient_abs,
      std::sqrt(gradient_err) / std::max(1., std::sqrt(gradient_norm)),
      hessian_abs,
      std::sqrt(hessian_err) / std::max(1., std::sqrt(hessian_norm)));
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(SOSCF, KramersChartPreservesFinitePairingAndExactDerivatives) {
  CheckKramersChart<4>({1, 1, 0, 0}, {1, 1, 1, 1});
  CheckKramersChart<6>({1, 1, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1});
  CheckKramersChart<8>({1, 1, 1, 1, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 1, 1});
  CheckKramersChart<8>({0, 0, 1, 1, 0, 0, 0, 0}, {0, 0, 1, 1, 1, 1, 1, 1});
}

TEST(SOSCF, KramersChartPreflightsResourcesPairingAndAliases) {
  using C = std::complex<double>;
  std::array<double, 4> occ{1, 1, 0, 0};
  std::array<std::size_t, 4> order{0, 2, 1, 3};
  BudgetAllocator budget(SystemAllocator());
  const auto construct = [&](std::size_t limit) {
    return SCFKramersOrbitalChart(NDArray<const double, 2>(occ, {1, 4}), order,
                                  budget.GetAllocator(), {}, limit);
  };
  std::size_t bytes = 0;
  {
    const auto chart = construct(kMaxAllocation);
    bytes = chart.Bytes();
    EXPECT_EQ(chart.MetadataBytes(), budget.Stats().live_bytes);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  const auto before = budget.Stats().allocations;
  EXPECT_THROW(construct(bytes - 1), ArrayError);
  EXPECT_EQ(budget.Stats().allocations, before);
  const auto chart = construct(bytes);
  // Permutation is owned: mutating the source cannot alter an existing chart.
  order = {3, 3, 3, 3};
  EXPECT_THROW(construct(bytes), ArrayError);
  order = {0, 2, 1, 4};
  EXPECT_THROW(construct(bytes), ArrayError);
  order = {0, 2, 1, 3};
  occ[1] = 0;
  EXPECT_THROW(construct(bytes), ArrayError);
  occ[1] = 1;
  const std::array<std::uint8_t, 4> bad_active{1, 0, 1, 1};
  const auto mask = [&] {
    return SCFKramersOrbitalChart(NDArray<const double, 2>(occ, {1, 4}), order,
                                  budget.GetAllocator(), bad_active);
  };
  EXPECT_THROW(mask(), ArrayError);
  const auto selector = [&] {
    return SCFKramersOrbitalChart(
        NDArray<const double, 2>(occ, {1, 4}), order, budget.GetAllocator(), {},
        kMaxAllocation, [](std::size_t p, std::size_t) { return p == 0; });
  };
  EXPECT_THROW(selector(), ArrayError);
  std::array<C, 16> base{}, rotated{};
  for (std::size_t i = 0; i < 4; ++i) {
    base[5 * i] = 1;
    rotated[5 * i] = 42;
  }
  std::array<C, 2> x{C(.13, -.17), C(.21, .08)}, result{C(42), C(42)};
  std::array<C, 16> f{}, response{}, dm{};
  for (std::size_t i = 0; i < 4; ++i) {
    f[5 * i] = static_cast<double>(i);
  }
  auto scratch = AllocateSolverBuffer<C>(budget.GetAllocator(),
                                         chart.HessianWorkspaceElements());
  const NDArray<const C, 1> coordinates(x, {2});
  const NDArray<C, 1> output(result, {2});
  const NDArray<const C, 3> fm(f, {1, 4, 4}), rm(response, {1, 4, 4});
  const auto gradient = [&] {
    chart.GradientInto(fm, coordinates, output, scratch.Span());
  };
  const auto hessian = [&] {
    chart.HessianAtOriginInto(fm, rm, coordinates, output, scratch.Span());
  };
  const auto rotate = [&] {
    chart.RotateInto(NDArray<const C, 2>(base, {4, 4}), coordinates,
                     NDArray<C, 2>(rotated, {4, 4}));
  };
  const auto allocations = budget.Stats().allocations;
  const auto untouched = rotated;
  base[1] = .1;
  EXPECT_THROW(rotate(), ArrayError);
  EXPECT_EQ(rotated, untouched);
  base[1] = 0;
  EXPECT_NO_THROW(rotate());
  EXPECT_THROW(chart.RotateInto(NDArray<const C, 2>(base, {4, 4}), coordinates,
                                NDArray<C, 2>(base, {4, 4})),
               ArrayError);
  const auto sentinel = result;
  EXPECT_THROW(chart.GradientInto(
                   fm, coordinates, output,
                   scratch.Span().first(chart.GradientWorkspaceElements() - 1)),
               ArrayError);
  EXPECT_THROW(chart.HessianAtOriginInto(
                   fm, rm, coordinates, output,
                   scratch.Span().first(chart.HessianWorkspaceElements() - 1)),
               ArrayError);
  EXPECT_THROW(chart.GradientInto(fm, coordinates, NDArray<C, 1>(x, {2}),
                                  scratch.Span()),
               ArrayError);
  EXPECT_THROW(
      chart.GradientInto(fm, coordinates, NDArray<C, 1>(scratch.Span(), {2}),
                         scratch.Span()),
      ArrayError);
  EXPECT_THROW(chart.GradientInto(fm, coordinates,
                                  NDArray<C, 1>(result, {2}, {1}, 0, true),
                                  scratch.Span()),
               ArrayError);
  f[1] = .2;
  EXPECT_THROW(gradient(), ArrayError);
  EXPECT_THROW(hessian(), ArrayError);
  f[1] = 0;
  x[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(gradient(), ArrayError);
  EXPECT_THROW(hessian(), ArrayError);
  dm.fill(C(42));
  const auto density_sentinel = dm;
  EXPECT_THROW(chart.DensityResponseAtOriginInto(coordinates,
                                                 NDArray<C, 3>(dm, {1, 4, 4})),
               ArrayError);
  EXPECT_EQ(dm, density_sentinel);
  x[0] = C(.13, -.17);
  response[0] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(hessian(), ArrayError);
  response[0] = 0;
  EXPECT_EQ(result, sentinel);
  EXPECT_NO_THROW(gradient());
  EXPECT_NO_THROW(hessian());
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(SOSCF, KramersChartEmptyAndRectangularBases) {
  using C = std::complex<double>;
  const std::array<std::size_t, 6> order{0, 2, 4, 1, 3, 5};
  const std::array<double, 4> occ{1, 1, 0, 0};
  const SCFKramersOrbitalChart chart(NDArray<const double, 2>(occ, {1, 4}),
                                     order, SystemAllocator());
  std::array<C, 24> base{}, result{};
  base[0] = base[5] = base[10] = base[15] = 1;
  const std::array<C, 2> x{C(.2, -.4), C(.1, .3)};
  chart.RotateInto(NDArray<const C, 2>(base, {6, 4}),
                   NDArray<const C, 1>(x, {2}), NDArray<C, 2>(result, {6, 4}));
  for (std::size_t i = 16; i < 24; ++i) {
    EXPECT_EQ(result[i], C{});
  }
  for (std::size_t i = 0; i < 6; ++i) {
    base[i * 4 + 2] = base[i * 4 + 3] = C{};
  }
  const auto before = result;
  const auto rotate_padded = [&] {
    chart.RotateInto(NDArray<const C, 2>(base, {6, 4}),
                     NDArray<const C, 1>(x, {2}),
                     NDArray<C, 2>(result, {6, 4}));
  };
  EXPECT_THROW(rotate_padded(), ArrayError);
  EXPECT_EQ(result, before);
  const std::array<std::uint8_t, 4> frozen{1, 1, 0, 0};
  const SCFKramersOrbitalChart padded(NDArray<const double, 2>(occ, {1, 4}),
                                      order, SystemAllocator(), frozen);
  padded.RotateInto(NDArray<const C, 2>(base, {6, 4}),
                    NDArray<const C, 1>(std::span<const C>{}, {0}),
                    NDArray<C, 2>(result, {6, 4}));
  EXPECT_EQ(result, base);
  base.fill(C{});
  const auto unoccupied_sentinel = result;
  EXPECT_THROW(padded.RotateInto(NDArray<const C, 2>(base, {6, 4}),
                                 NDArray<const C, 1>(std::span<const C>{}, {0}),
                                 NDArray<C, 2>(result, {6, 4})),
               ArrayError);
  EXPECT_EQ(result, unoccupied_sentinel);
  for (std::size_t n : {0U, 2U, 4U}) {
    const std::array<double, 4> full{1, 1, 1, 1};
    const SCFKramersOrbitalChart empty(
        NDArray<const double, 2>(full, {1, n}),
        std::span<const std::size_t>(std::array<std::size_t, 4>{0, 1, 2, 3})
            .first(n),
        SystemAllocator());
    EXPECT_EQ(empty.Coordinates(), 0);
    std::array<C, 48> scratch{};
    std::array<C, 16> f{}, d{};
    const NDArray<const C, 1> direction(std::span<const C>{}, {0});
    const NDArray<C, 1> output(std::span<C>{}, {0});
    empty.GradientInto(NDArray<const C, 3>(f, {1, n, n}), direction, output,
                       std::span(scratch));
    empty.DensityResponseAtOriginInto(direction, NDArray<C, 3>(d, {1, n, n}));
    empty.HessianAtOriginInto(NDArray<const C, 3>(f, {1, n, n}),
                              NDArray<const C, 3>(f, {1, n, n}), direction,
                              output, std::span(scratch));
  }
  const auto odd = [&] {
    return SCFKramersOrbitalChart(NDArray<const double, 2>(occ, {1, 3}), order,
                                  SystemAllocator());
  };
  EXPECT_THROW(odd(), ArrayError);
}

TEST(SOSCF, ReservedKramersChartRebindsWithoutAllocationOrMetadataGrowth) {
  using C = std::complex<double>;
  for (std::size_t n : {0U, 2U, 4U, 6U, 8U}) {
    std::array<std::size_t, 8> order{};
    for (std::size_t k = 0; k < n / 2; ++k) {
      order[k] = 2 * k;
      order[n / 2 + k] = 2 * k + 1;
    }
    BudgetAllocator budget(SystemAllocator());
    auto chart = SCFKramersOrbitalChart::Reserve(n, std::span(order).first(n),
                                                 budget.GetAllocator());
    EXPECT_EQ(chart.Coordinates(), 0U);
    EXPECT_EQ(chart.MetadataBytes(),
              SCFKramersOrbitalChart::ReservedMetadataBytes(n, n));
    EXPECT_EQ(chart.MetadataBytes(), budget.Stats().live_bytes);
    const auto bytes = chart.Bytes();
    const auto before = budget.Stats().allocations;
    EXPECT_THROW(
        SCFKramersOrbitalChart::Reserve(n, std::span(order).first(n),
                                        budget.GetAllocator(), bytes - 1),
        ArrayError);
    EXPECT_EQ(budget.Stats().allocations, before);
    auto scratch = AllocateSolverBuffer<C>(
        budget.GetAllocator(),
        3 * n * n + 6 * SCFKramersOrbitalChart::MaxCoordinates(n));
    const auto allocations = budget.Stats().allocations;
    for (std::size_t split = 0; split <= n / 2; ++split) {
      std::array<double, 8> occ{};
      for (std::size_t k = 0; k < 2 * split; ++k) {
        occ[k] = 1;
      }
      const NDArray<const double, 2> occupation(std::span(occ).first(n),
                                                {1, n});
      chart.Reset(occupation);
      const auto count = 2 * split * (n / 2 - split);
      EXPECT_EQ(chart.Coordinates(), count);
      EXPECT_EQ(chart.Pairs().size(), count);
      EXPECT_EQ(chart.Bytes(), bytes);
      const SCFKramersOrbitalChart exact(occupation, std::span(order).first(n),
                                         SystemAllocator());
      std::array<C, 64> base{}, rotated{}, expected{}, f{};
      std::array<C, 32> x{}, g{}, reference{};
      for (std::size_t k = 0; k < n; ++k) {
        base[k * n + k] = 1;
        for (std::size_t j = 0; j < n; ++j) {
          f[k * n + j] =
              C(.1 * static_cast<double>(k + j + 1),
                .03 * (static_cast<double>(k) - static_cast<double>(j)));
        }
      }
      for (std::size_t k = 0; k < count; ++k) {
        x[k] = C(.07 * std::sin(static_cast<double>(k + 1)),
                 .05 * std::cos(static_cast<double>(k + 2)));
      }
      const NDArray<const C, 1> coordinates(std::span(x).first(count), {count});
      chart.RotateInto(NDArray<const C, 2>(base, {n, n}), coordinates,
                       NDArray<C, 2>(rotated, {n, n}));
      exact.RotateInto(NDArray<const C, 2>(base, {n, n}), coordinates,
                       NDArray<C, 2>(expected, {n, n}));
      EXPECT_EQ(rotated, expected);
      chart.GradientInto(NDArray<const C, 3>(f, {1, n, n}), coordinates,
                         NDArray<C, 1>(std::span(g).first(count), {count}),
                         scratch.Span());
      exact.GradientInto(
          NDArray<const C, 3>(f, {1, n, n}), coordinates,
          NDArray<C, 1>(std::span(reference).first(count), {count}),
          scratch.Span());
      EXPECT_EQ(g, reference);
      if (n > 0) {
        occ[1] = 1 - occ[0];
        EXPECT_THROW(chart.Reset(occupation), ArrayError);
        EXPECT_EQ(chart.Coordinates(), count);
        EXPECT_EQ(chart.Occupation(0, 0), split ? 1 : 0);
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_THROW(SCFKramersOrbitalChart::MaxCoordinates(3), ArrayError);
}

TEST(SOSCF, ExactKramersChartRejectsOversizedResetBeforeChangingBinding) {
  const std::array<std::size_t, 8> order{0, 2, 4, 6, 1, 3, 5, 7};
  const std::array<double, 8> first{1, 1, 0, 0, 0, 0, 0, 0},
      larger{1, 1, 1, 1, 0, 0, 0, 0};
  SCFKramersOrbitalChart chart(NDArray<const double, 2>(first, {1, 8}), order,
                               SystemAllocator());
  EXPECT_EQ(chart.Coordinates(), 6U);
  EXPECT_THROW(chart.Reset(NDArray<const double, 2>(larger, {1, 8})),
               ArrayError);
  EXPECT_EQ(chart.Coordinates(), 6U);
  EXPECT_EQ(chart.Occupation(0, 2), 0.);
  const std::array<std::uint8_t, 8> wrong{1, 0, 1, 1, 1, 1, 1, 1};
  EXPECT_THROW(chart.Reset(NDArray<const double, 2>(first, {1, 8}), wrong),
               ArrayError);
  EXPECT_EQ(chart.Coordinates(), 6U);
}

template <class G, std::uint16_t irrep, class T, std::size_t channels>
void CheckMultipletChart() {
  constexpr auto d = G::Dimension(irrep), n = 3 * d;
  constexpr std::size_t coordinates = channels == 1 ? 2 : 3;
  using Chart = SCFMultipletOrbitalChart<G>;
  std::array<SymmetryBasisLabel, n> labels{};
  std::array<double, channels * n> occupation{};
  for (std::size_t copy = 0; copy < 3; ++copy) {
    for (unsigned row = 0; row < d; ++row) {
      labels[copy * d + row] = {G::kConvention, copy, irrep,
                                static_cast<std::uint16_t>(row)};
      occupation[copy * d + row] = copy == 0;
      if constexpr (channels == 2) {
        occupation[n + copy * d + row] = copy == 1;
      }
    }
  }
  BudgetAllocator budget(SystemAllocator());
  const NDArray<const double, 2> filling(occupation, {channels, n});
  const Chart chart(filling, labels, budget.GetAllocator());
  ASSERT_EQ(chart.Coordinates(), coordinates);
  EXPECT_EQ(chart.MetadataBytes(), budget.Stats().live_bytes);
  auto scratch = AllocateSolverBuffer<T>(budget.GetAllocator(),
                                         chart.HessianWorkspaceElements());
  constexpr std::array<std::array<std::size_t, 2>, 3> copy_pairs{
      {{0, 1}, {0, 2}, {1, 2}}};
  std::array<T, n * n> base{}, rotated{};
  std::array<T, channels * n * n> core{};
  for (std::size_t i = 0; i < n; ++i) {
    base[i * n + i] = 1 / std::sqrt(1. + static_cast<double>(labels[i].copy));
  }
  for (std::size_t h = 0; h < channels; ++h) {
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        T value =
            i == j ? static_cast<double>(i) - 1. + .1 * static_cast<double>(h)
                   : .11 * static_cast<double>(i + j + 1);
        if constexpr (!std::same_as<T, double>) {
          if (i != j) {
            value += T(0, .04 * static_cast<double>(i - j));
          }
        }
        for (unsigned row = 0; row < d; ++row) {
          core[h * n * n + (i * d + row) * n + j * d + row] = value;
          core[h * n * n + (j * d + row) * n + i * d + row] =
              ArrayConjugate(value);
        }
      }
    }
  }
  // Independent full n*n products. No production pair map or rotation helper.
  const auto rotate = [&](const auto& x) {
    auto c = base;
    for (std::size_t k = 0; k < coordinates; ++k) {
      const auto z = x[k] / std::sqrt(double(d));
      const double radius = std::abs(z);
      const auto off = (radius == 0 ? 1. : std::sin(radius) / radius) * z;
      std::array<T, n * n> u{}, next{};
      for (std::size_t i = 0; i < n; ++i) {
        u[i * n + i] = 1;
      }
      for (unsigned row = 0; row < d; ++row) {
        const auto p = copy_pairs[k][0] * d + row,
                   q = copy_pairs[k][1] * d + row;
        u[p * n + p] = u[q * n + q] = std::cos(radius);
        u[q * n + p] = off;
        u[p * n + q] = -ArrayConjugate(off);
      }
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          for (std::size_t k2 = 0; k2 < n; ++k2) {
            next[i * n + j] += c[i * n + k2] * u[k2 * n + j];
          }
        }
      }
      c = next;
    }
    return c;
  };
  const auto energy = [&](const auto& x, auto* mo_fock) {
    const auto c = rotate(x);
    std::array<T, channels * n * n> density{}, fock{};
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          for (std::size_t k = 0; k < n; ++k) {
            density[h * n * n + i * n + j] += c[i * n + k] *
                                              occupation[h * n + k] *
                                              ArrayConjugate(c[j * n + k]);
          }
        }
      }
    }
    double value = 0;
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          const auto offset = h * n * n + i * n + j;
          T interaction = .07 * density[offset];
          if constexpr (channels == 2) {
            interaction += .025 * density[(1 - h) * n * n + i * n + j];
          }
          interaction *= (1 + .1 * static_cast<double>(labels[i].copy)) *
                         (1 + .1 * static_cast<double>(labels[j].copy));
          fock[offset] = core[offset] + interaction;
          value += std::real((core[offset] + .5 * interaction) *
                             ArrayConjugate(density[offset]));
        }
      }
    }
    if (mo_fock) {
      mo_fock->fill(T{});
      for (std::size_t h = 0; h < channels; ++h) {
        for (std::size_t p = 0; p < n; ++p) {
          for (std::size_t q = 0; q < n; ++q) {
            for (std::size_t i = 0; i < n; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                (*mo_fock)[h * n * n + p * n + q] +=
                    ArrayConjugate(c[i * n + p]) * fock[h * n * n + i * n + j] *
                    c[j * n + q];
              }
            }
          }
        }
      }
    }
    return value;
  };
  std::array<T, coordinates> x{}, gradient{}, direction{}, hv{};
  std::array<T, channels * n * n> mo{}, response{}, density_response{};
  const auto allocations = budget.Stats().allocations;
  double max_gradient = 0, max_hessian = 0, squared = 0, norm = 0;
  for (double amplitude : {0., 1e-10, .27}) {
    for (std::size_t k = 0; k < coordinates; ++k) {
      x[k] = amplitude * std::sin(static_cast<double>(k + 1));
      if constexpr (!std::same_as<T, double>) {
        x[k] += T(0, amplitude * std::cos(static_cast<double>(k + 2)));
      }
    }
    (void)energy(x, &mo);
    chart.RotateInto(NDArray<const T, 2>(base, {n, n}),
                     NDArray<const T, 1>(x, {coordinates}),
                     NDArray<T, 2>(rotated, {n, n}));
    const auto oracle = rotate(x);
    for (std::size_t i = 0; i < n * n; ++i) {
      EXPECT_NEAR(std::abs(rotated[i] - oracle[i]), 0., 1e-12);
    }
    chart.GradientInto(NDArray<const T, 3>(mo, {channels, n, n}),
                       NDArray<const T, 1>(x, {coordinates}),
                       NDArray<T, 1>(gradient, {coordinates}), scratch.Span());
    for (std::size_t k = 0; k < coordinates; ++k) {
      for (unsigned part = 0; part < (std::same_as<T, double> ? 1 : 2);
           ++part) {
        constexpr double step = 1e-5;
        T delta = step;
        if constexpr (!std::same_as<T, double>) {
          if (part) {
            delta = T(0, step);
          }
        }
        auto plus = x, minus = x;
        plus[k] += delta;
        minus[k] -= delta;
        const auto finite =
            (energy(plus, static_cast<decltype(&mo)>(nullptr)) -
             energy(minus, static_cast<decltype(&mo)>(nullptr))) /
            (2 * step);
        const auto analytic =
            part ? std::imag(gradient[k]) : std::real(gradient[k]);
        max_gradient = std::max(max_gradient, std::abs(finite - analytic));
        EXPECT_NEAR(finite, analytic, 2e-7);
      }
    }
  }
  base =
      rotate(x);  // Noncanonical physical point; fixes a fresh product chart.
  x.fill(T{});
  (void)energy(x, &mo);
  for (std::size_t k = 0; k < coordinates; ++k) {
    direction[k] = .2 * static_cast<double>(k + 1);
    if constexpr (!std::same_as<T, double>) {
      direction[k] += T(0, -.09 * static_cast<double>(k + 2));
    }
  }
  std::array<T, n * n> dc{};
  for (std::size_t k = 0; k < coordinates; ++k) {
    for (unsigned row = 0; row < d; ++row) {
      const auto p = copy_pairs[k][0] * d + row, q = copy_pairs[k][1] * d + row;
      const auto z = direction[k] / std::sqrt(double(d));
      for (std::size_t i = 0; i < n; ++i) {
        dc[i * n + p] += base[i * n + q] * z;
        dc[i * n + q] -= base[i * n + p] * ArrayConjugate(z);
      }
    }
  }
  std::array<T, channels * n * n> dd{}, df{};
  for (std::size_t h = 0; h < channels; ++h) {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t k = 0; k < n; ++k) {
          dd[h * n * n + i * n + j] +=
              occupation[h * n + k] *
              (dc[i * n + k] * ArrayConjugate(base[j * n + k]) +
               base[i * n + k] * ArrayConjugate(dc[j * n + k]));
        }
      }
    }
  }
  chart.DensityResponseAtOriginInto(
      NDArray<const T, 1>(direction, {coordinates}),
      NDArray<T, 3>(density_response, {channels, n, n}));
  for (std::size_t h = 0; h < channels; ++h) {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const auto offset = h * n * n + i * n + j;
        df[offset] = .07 * dd[offset];
        if constexpr (channels == 2) {
          df[offset] += .025 * dd[(1 - h) * n * n + i * n + j];
        }
        df[offset] *= (1 + .1 * static_cast<double>(labels[i].copy)) *
                      (1 + .1 * static_cast<double>(labels[j].copy));
        T restored{};
        for (std::size_t p = 0; p < n; ++p) {
          for (std::size_t q = 0; q < n; ++q) {
            restored += base[i * n + p] *
                        density_response[h * n * n + p * n + q] *
                        ArrayConjugate(base[j * n + q]);
          }
        }
        EXPECT_NEAR(std::abs(restored - dd[offset]), 0., 1e-12);
      }
    }
  }
  for (std::size_t h = 0; h < channels; ++h) {
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            response[h * n * n + p * n + q] += ArrayConjugate(base[i * n + p]) *
                                               df[h * n * n + i * n + j] *
                                               base[j * n + q];
          }
        }
      }
    }
  }
  chart.HessianAtOriginInto(NDArray<const T, 3>(mo, {channels, n, n}),
                            NDArray<const T, 3>(response, {channels, n, n}),
                            NDArray<const T, 1>(direction, {coordinates}),
                            NDArray<T, 1>(hv, {coordinates}), scratch.Span());
  for (std::size_t k = 0; k < coordinates; ++k) {
    for (unsigned part = 0; part < (std::same_as<T, double> ? 1 : 2); ++part) {
      constexpr double step = 2e-4;
      auto pp = x, pm = x, mp = x, mm = x;
      for (std::size_t j = 0; j < coordinates; ++j) {
        pp[j] = pm[j] = step * direction[j];
        mp[j] = mm[j] = -step * direction[j];
      }
      T delta = step;
      if constexpr (!std::same_as<T, double>) {
        if (part) {
          delta = T(0, step);
        }
      }
      pp[k] += delta;
      pm[k] -= delta;
      mp[k] += delta;
      mm[k] -= delta;
      const auto e = [&](const auto& y) {
        return energy(y, static_cast<decltype(&mo)>(nullptr));
      };
      const auto finite = (e(pp) - e(pm) - e(mp) + e(mm)) / (4 * step * step);
      const auto analytic = part ? std::imag(hv[k]) : std::real(hv[k]);
      max_hessian = std::max(max_hessian, std::abs(finite - analytic));
      squared += (finite - analytic) * (finite - analytic);
      norm += finite * finite;
      EXPECT_NEAR(finite, analytic, 5e-6);
    }
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  msg::println(
      "multiplet d={} channels={} gradient_abs={:.12e} Hessian_abs={:.12e} "
      "Hessian_normalized={:.12e}",
      d, channels, max_gradient, max_hessian, std::sqrt(squared / norm));
}

TEST(SOSCF, MultipletCopyCoordinatesMatchIndependentEnergyDerivatives) {
  CheckMultipletChart<PointGroupTable<PointGroup::kD2h>, 1, double, 1>();
  CheckMultipletChart<DoublePointGroupTable<PointGroup::kC2>, 2,
                      std::complex<double>, 2>();
  CheckMultipletChart<DoublePointGroupTable<PointGroup::kD2>, 4,
                      std::complex<double>, 2>();
}

TEST(SOSCF, MultipletChartPreflightsFullRowsResourcesAndBindings) {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<PointGroup::kD2>;
  using Chart = SCFMultipletOrbitalChart<G>;
  constexpr std::size_t n = 6;
  std::array<SymmetryBasisLabel, n> labels{};
  for (std::size_t p = 0; p < n; ++p) {
    labels[p] = {G::kConvention, p / 2, 4, static_cast<std::uint16_t>(p % 2)};
  }
  std::array<double, n> occ{1, 1, 0, 0, 0, 0};
  const NDArray<const double, 2> filling(occ, {1, n});
  BudgetAllocator budget(SystemAllocator());
  const Chart chart(filling, labels, budget.GetAllocator());
  EXPECT_EQ(chart.Coordinates(), 2U);
  EXPECT_EQ(chart.MetadataBytes(), budget.Stats().live_bytes);
  const auto allocations = budget.Stats().allocations;
  EXPECT_THROW(
      Chart(filling, labels, budget.GetAllocator(), {}, chart.Bytes() - 1),
      ArrayError);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  {
    const Chart exact(filling, labels, budget.GetAllocator(), {},
                      chart.Bytes());
    EXPECT_EQ(exact.Bytes(), chart.Bytes());
  }
  EXPECT_EQ(chart.MetadataBytes(), budget.Stats().live_bytes);
  auto broken = occ;
  broken[1] = 0;
  EXPECT_THROW(Chart(NDArray<const double, 2>(broken, {1, n}), labels,
                     budget.GetAllocator()),
               ArrayError);
  const std::array<std::uint8_t, n> partial{1, 0, 1, 1, 1, 1};
  EXPECT_THROW(Chart(filling, labels, budget.GetAllocator(), partial),
               ArrayError);
  EXPECT_THROW(Chart(filling, labels, budget.GetAllocator(), {}, kMaxAllocation,
                     [](std::size_t p, std::size_t) { return p % 2 == 0; }),
               ArrayError);
  EXPECT_THROW(
      Chart(filling, std::span(labels).first(5), budget.GetAllocator()),
      ArrayError);
  std::array<C, 2> x{{{.2, .1}, {-.3, .2}}}, gradient{C(19), C(19)};
  std::array<C, n * n> base{}, rotated{}, fock{};
  for (std::size_t i = 0; i < n; ++i) {
    base[i * n + i] = 1.;
    const auto pair = i / 2;
    fock[i * n + i] = static_cast<double>(pair);
  }
  std::array<C, 1> short_scratch{};
  const auto g = NDArray<C, 1>(gradient, {2});
  const auto fm = NDArray<const C, 3>(fock, {1, n, n});
  const auto point = NDArray<const C, 1>(x, {2});
  EXPECT_THROW(chart.GradientInto(fm, point, g, short_scratch), ArrayError);
  EXPECT_EQ(gradient[0], C(19));
  EXPECT_THROW(chart.RotateInto(NDArray<const C, 2>(base, {n, n}), point,
                                NDArray<C, 2>(base, {n, n})),
               ArrayError);
  x[0] = std::numeric_limits<double>::infinity();
  std::fill(rotated.begin(), rotated.end(), C(19));
  EXPECT_THROW(chart.RotateInto(NDArray<const C, 2>(base, {n, n}), point,
                                NDArray<C, 2>(rotated, {n, n})),
               ArrayError);
  EXPECT_EQ(rotated[0], C(19));
  auto reserved = Chart::Reserve(n, 1, budget.GetAllocator());
  const auto reserve_allocations = budget.Stats().allocations;
  const std::array<double, n> larger{2, 2, 1, 1, 0, 0};
  reserved.Reset(NDArray<const double, 2>(larger, {1, n}), labels);
  EXPECT_EQ(reserved.Coordinates(), 3U);
  reserved.Reset(filling, labels);
  EXPECT_EQ(reserved.Coordinates(), 2U);
  EXPECT_EQ(budget.Stats().allocations, reserve_allocations);
  Chart compact(filling, labels, budget.GetAllocator());
  EXPECT_THROW(compact.Reset(NDArray<const double, 2>(larger, {1, n}), labels),
               ArrayError);
  EXPECT_EQ(compact.Coordinates(), 2U);
  EXPECT_EQ(compact.Occupation(0, 0), 1.);
  auto work = AllocateSolverBuffer<C>(budget.GetAllocator(),
                                      chart.GradientWorkspaceElements());
  x[0] = C(.2, .1);
  EXPECT_THROW(
      chart.GradientInto(fm, point, NDArray<C, 1>(x, {2}), work.Span()),
      ArrayError);
  EXPECT_THROW(
      chart.GradientInto(fm, point, NDArray<C, 1>(work.Span().first(2), {2}),
                         work.Span()),
      ArrayError);
  const std::array<double, n> zero{};
  const Chart empty(NDArray<const double, 2>(zero, {1, n}), labels,
                    budget.GetAllocator());
  std::array<C, 3UZ * n * n> empty_scratch{};
  empty.GradientInto(fm, NDArray<const C, 1>({}, {0}), NDArray<C, 1>({}, {0}),
                     empty_scratch);
  EXPECT_EQ(empty.Coordinates(), 0U);
}

TEST(SOSCF, MultipletChartsKeepConjugateIrrepsSeparateAndRankTailInactive) {
  using G = DoublePointGroupTable<PointGroup::kC2>;
  using Chart = SCFMultipletOrbitalChart<G>;
  const std::array<SymmetryBasisLabel, 4> labels{{{G::kConvention, 0, 2, 0},
                                                  {G::kConvention, 1, 2, 0},
                                                  {G::kConvention, 0, 3, 0},
                                                  {G::kConvention, 1, 3, 0}}};
  const std::array<double, 6> occ{1, 0, 1, 0, 0, 0};
  const Chart chart(NDArray<const double, 2>(occ, {1, 6}), labels,
                    SystemAllocator());
  ASSERT_EQ(chart.Coordinates(), 2U);
  EXPECT_EQ(chart.Pairs()[0], (Chart::Pair{0, 1}));
  EXPECT_EQ(chart.Pairs()[1], (Chart::Pair{2, 3}));
  EXPECT_EQ(chart.Orbitals(), 6U);
}

}  // namespace autoqc
