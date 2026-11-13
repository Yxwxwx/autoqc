#include "scf/soscf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/eigensolver.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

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

}  // namespace autoqc
