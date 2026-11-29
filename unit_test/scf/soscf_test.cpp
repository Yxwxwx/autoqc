#include "scf/soscf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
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

template <class T, std::size_t channels>
static void CheckCoefficientPullback(
    std::array<double, channels * 4> occupations,
    std::array<std::uint8_t, 4> active = {1, 1, 1, 1}) {
  constexpr std::size_t kRows = 5, kColumns = 4, kStorage = 20;
  const auto scalar = [](double re, double im = 0) -> T {
    if constexpr (std::same_as<T, double>) {
      return re;
    } else {
      return {re, im};
    }
  };
  const auto conjugate = [](T x) -> T {
    if constexpr (std::same_as<T, double>) {
      return x;
    } else {
      return std::conj(x);
    }
  };
  BudgetAllocator budget(SystemAllocator());
  const SCFOrbitalChart chart(
      NDArray<const double, 2>(occupations, {channels, kColumns}),
      budget.GetAllocator(), active);
  std::array<std::array<std::size_t, 2>, 6> pairs{};
  std::size_t count = 0;
  for (std::size_t p = 0; p < kColumns; ++p) {
    for (std::size_t q = p + 1; q < kColumns; ++q) {
      bool different = false;
      for (std::size_t h = 0; h < channels; ++h) {
        different |=
            occupations[h * kColumns + p] != occupations[h * kColumns + q];
      }
      if (active[p] && active[q] && different) {
        pairs[count++] = {p, q};
      }
    }
  }
  ASSERT_EQ(count, chart.Coordinates());
  std::array<T, 40> base_storage{}, output_storage{};
  std::array<T, 80> seed_storage{}, seed_direction_storage{};
  std::array<T, kRows * kColumns> base_dense{}, seed_dense{},
      seed_direction_dense{};
  constexpr bool kConjugate = !std::same_as<T, double>;
  const NDArray<const T, 2> base(base_storage, {kRows, kColumns}, {-7, 1}, 28,
                                 kConjugate);
  const NDArray<T, 2> output(output_storage, {kRows, kColumns}, {-7, 1}, 28);
  const NDArray<const T, 2> seed(seed_storage, {kRows, kColumns}, {7, 1}, 0,
                                 kConjugate);
  const NDArray<const T, 2> seed_direction(
      seed_direction_storage, {kRows, kColumns}, {-7, 1}, 28, kConjugate);
  for (std::size_t p = 0; p < kColumns; ++p) {
    const T phase = [&] {
      if constexpr (std::same_as<T, double>) {
        return T{1};
      } else {
        return scalar(std::cos(.2 * double(p + 1)),
                      std::sin(.2 * double(p + 1)));
      }
    }();
    base_dense[p * kColumns + p] = phase * (p ? 1. : std::cos(.3));
    if (!p) {
      base_dense[4 * kColumns] = phase * std::sin(.3);
    }
  }
  for (std::size_t i = 0; i < kRows; ++i) {
    for (std::size_t p = 0; p < kColumns; ++p) {
      base_storage[28 - 7 * i + p] = conjugate(base_dense[i * kColumns + p]);
      seed_dense[i * kColumns + p] =
          scalar(.07 * std::sin(double(i * kColumns + p + 1)),
                 .04 * std::cos(double(i + 2 * p + 3)));
      seed_storage[7 * i + p] = conjugate(seed_dense[i * kColumns + p]);
      seed_direction_dense[i * kColumns + p] =
          scalar(.013 * std::cos(double(i + p + 1)),
                 -.007 * std::sin(double(i + 3 * p + 2)));
      seed_direction_storage[28 - 7 * i + p] =
          conjugate(seed_direction_dense[i * kColumns + p]);
    }
  }
  const auto saved_seed = seed_storage;
  const auto saved_seed_direction = seed_direction_storage;
  std::array<T, kStorage> point{}, direction{}, adjoint{}, expected{},
      second_adjoint{}, expected_second{};
  for (std::size_t i = 0; i < kStorage; ++i) {
    direction[i] =
        scalar(.03 * std::sin(double(i + 1)), .02 * std::cos(double(i + 2)));
  }
  std::array<T, 256> scratch{};
  const auto j = chart.RotateJvpWorkspaceElements(kRows),
             v = chart.RotateVjpWorkspaceElements(kRows),
             hessian = chart.RotateVjpJvpWorkspaceElements(kRows);
  EXPECT_EQ(j, count ? kRows * kColumns : 0);
  EXPECT_EQ(v, count ? 2 * kRows * kColumns + count : 0);
  EXPECT_EQ(hessian, count ? 4 * kRows * kColumns + count : 0);
  EXPECT_THROW(chart.RotateJvpWorkspaceElements(kMaxAllocation), ArrayError);
  EXPECT_THROW(chart.RotateVjpWorkspaceElements(kMaxAllocation), ArrayError);
  EXPECT_THROW(chart.RotateVjpJvpWorkspaceElements(kMaxAllocation), ArrayError);
  const auto allocations = budget.Stats().allocations;
  double worst_fd = 0, worst_duality = 0, worst_basis = 0, worst_second = 0,
         worst_second_fd = 0, worst_symmetry = 0;
  for (int layout = 0; layout < 3; ++layout) {
    const std::ptrdiff_t stride = layout == 0 ? 2 : layout == 1 ? -2 : 0;
    const std::size_t origin = layout == 1 && count ? 1 + 2 * (count - 1) : 1;
    const NDArray<const T, 1> x(point, {count}, {stride}, origin, kConjugate);
    // Independent dense matrix product; pair enumeration does not use chart.
    const auto oracle = [&](const auto& raw) {
      auto c = base_dense;
      for (std::size_t k = 0; k < count; ++k) {
        const auto index = static_cast<std::size_t>(
            static_cast<std::ptrdiff_t>(origin) + stride * std::ptrdiff_t(k));
        const T z = kConjugate ? conjugate(raw[index]) : raw[index];
        const double radius = std::abs(z);
        const T b = (radius == 0 ? 1. : std::sin(radius) / radius) * z;
        std::array<T, kColumns * kColumns> u{};
        std::array<T, kRows * kColumns> next{};
        for (std::size_t p = 0; p < kColumns; ++p) {
          u[p * kColumns + p] = T{1};
        }
        const auto [p, q] = pairs[k];
        u[p * kColumns + p] = u[q * kColumns + q] = std::cos(radius);
        u[q * kColumns + p] = b;
        u[p * kColumns + q] = -conjugate(b);
        for (std::size_t i = 0; i < kRows; ++i) {
          for (std::size_t a = 0; a < kColumns; ++a) {
            for (std::size_t b = 0; b < kColumns; ++b) {
              next[i * kColumns + a] +=
                  c[i * kColumns + b] * u[b * kColumns + a];
            }
          }
        }
        c = next;
      }
      return c;
    };
    const auto objective = [&](const auto& raw) {
      const auto c = oracle(raw);
      double value = 0;
      for (std::size_t i = 0; i < c.size(); ++i) {
        value += std::real(conjugate(seed_dense[i]) * c[i]);
      }
      return value;
    };
    // Independent exp(K) jets: coefficients of 1, u, v, uv. Dense matrix
    // products do not use production pair derivatives, rotations or indexing.
    const auto mixed_oracle = [&](std::size_t address, T unit) {
      std::array<std::array<T, kRows * kColumns>, 4> c{};
      c[0] = base_dense;
      const auto multiply = [](const auto& left, const auto& right) {
        auto product = left;
        for (auto& values : product)
          values.fill(T{});
        for (std::size_t mask = 0; mask < 4; ++mask) {
          for (auto sub = mask;; sub = (sub - 1) & mask) {
            for (std::size_t i = 0; i < left[0].size() / kColumns; ++i)
              for (std::size_t p = 0; p < kColumns; ++p)
                for (std::size_t q = 0; q < kColumns; ++q)
                  product[mask][i * kColumns + q] +=
                      left[sub][i * kColumns + p] *
                      right[mask ^ sub][p * kColumns + q];
            if (!sub)
              break;
          }
        }
        return product;
      };
      for (std::size_t k = 0; k < count; ++k) {
        const auto index = static_cast<std::size_t>(
            static_cast<std::ptrdiff_t>(origin) + stride * std::ptrdiff_t(k));
        const T z = kConjugate ? conjugate(point[index]) : point[index];
        const T u =
            index == address ? (kConjugate ? conjugate(unit) : unit) : T{};
        const T v = kConjugate ? conjugate(direction[index]) : direction[index];
        std::array<std::array<T, kColumns * kColumns>, 4> generator{}, term{},
            rotation{};
        const auto [p, q] = pairs[k];
        const std::array values{z, u, v};
        for (std::size_t part = 0; part < 3; ++part) {
          generator[part][q * kColumns + p] = values[part];
          generator[part][p * kColumns + q] = -conjugate(values[part]);
        }
        for (std::size_t p = 0; p < kColumns; ++p)
          term[0][p * kColumns + p] = T{1};
        rotation = term;
        for (std::size_t order = 1; order <= 24; ++order) {
          term = multiply(term, generator);
          for (std::size_t part = 0; part < 4; ++part)
            for (std::size_t i = 0; i < term[part].size(); ++i) {
              term[part][i] /= double(order);
              rotation[part][i] += term[part][i];
            }
        }
        c = multiply(c, rotation);
      }
      double value = 0;
      for (std::size_t i = 0; i < c[0].size(); ++i)
        value += std::real(conjugate(seed_dense[i]) * c[3][i] +
                           conjugate(seed_direction_dense[i]) * c[1][i]);
      return value;
    };
    for (double amplitude : {0., 1e-10, .00011, .009, .011, .31}) {
      for (std::size_t i = 0; i < point.size(); ++i) {
        point[i] = amplitude *
                   scalar(std::sin(double(i + 1)), std::cos(double(i + 2)));
      }
      output_storage.fill(scalar(9, -2));
      adjoint.fill(scalar(.2, -.1));
      second_adjoint.fill(scalar(.2, -.1));
      chart.RotateJvpInto(base, x, direction, output,
                          std::span(scratch).first(j));
      chart.RotateVjpInto(base, x, seed, adjoint, std::span(scratch).first(v));
      chart.RotateVjpJvpInto(base, x, direction, seed, seed_direction,
                             second_adjoint, std::span(scratch).first(hessian));
      EXPECT_EQ(seed_storage, saved_seed);
      EXPECT_EQ(seed_direction_storage, saved_seed_direction);
      double lhs = 0, rhs = 0;
      for (std::size_t i = 0; i < kRows; ++i) {
        for (std::size_t p = 0; p < kColumns; ++p) {
          lhs += std::real(conjugate(seed_dense[i * kColumns + p]) *
                           output.At({i, p}));
        }
      }
      for (std::size_t i = 0; i < point.size(); ++i) {
        rhs +=
            std::real(conjugate(adjoint[i] - scalar(.2, -.1)) * direction[i]);
      }
      worst_duality = std::max(worst_duality, std::abs(lhs - rhs));
      EXPECT_NEAR(lhs, rhs, 1e-12);
      double best = 1, second_best = 1;
      for (double h : {1e-3, 1e-4, 1e-5, 1e-6}) {
        auto plus = point, minus = point;
        for (std::size_t i = 0; i < point.size(); ++i) {
          plus[i] += h * direction[i];
          minus[i] -= h * direction[i];
        }
        const auto positive = oracle(plus), negative = oracle(minus);
        std::array<T, kStorage> plus_adjoint{}, minus_adjoint{};
        auto ps = seed_dense, ms = seed_dense;
        for (std::size_t i = 0; i < ps.size(); ++i) {
          ps[i] += h * seed_direction_dense[i];
          ms[i] -= h * seed_direction_dense[i];
        }
        chart.RotateVjpInto(base, x.Rebind(plus, origin),
                            NDArray<const T, 2>(ps, {kRows, kColumns}),
                            plus_adjoint, scratch);
        chart.RotateVjpInto(base, x.Rebind(minus, origin),
                            NDArray<const T, 2>(ms, {kRows, kColumns}),
                            minus_adjoint, scratch);
        double second_error = 0;
        for (std::size_t i = 0; i < kStorage; ++i)
          second_error = std::hypot(
              second_error,
              std::abs((plus_adjoint[i] - minus_adjoint[i]) / (2 * h) -
                       (second_adjoint[i] - scalar(.2, -.1))));
        second_best = std::min(second_best, second_error);
        double error = 0;
        for (std::size_t i = 0; i < kRows; ++i) {
          for (std::size_t p = 0; p < kColumns; ++p) {
            error = std::hypot(error, std::abs((positive[i * kColumns + p] -
                                                negative[i * kColumns + p]) /
                                                   (2 * h) -
                                               output.At({i, p})));
          }
        }
        best = std::min(best, error);
      }
      worst_fd = std::max(worst_fd, best);
      worst_second_fd = std::max(worst_second_fd, second_best);
      EXPECT_LT(best, 1e-9);
      EXPECT_LT(second_best, 1e-9);
      for (std::size_t i = 0; i < point.size(); ++i) {
        T value{};
        for (int part = 0; part < (kConjugate ? 2 : 1); ++part) {
          const T unit = part ? scalar(0, 1) : T{1};
          constexpr double kStep = 1e-5;
          auto plus = point, minus = point;
          plus[i] += kStep * unit;
          minus[i] -= kStep * unit;
          value += unit * ((objective(plus) - objective(minus)) / (2 * kStep));
        }
        expected[i] = value;
        T second{};
        for (int part = 0; part < (kConjugate ? 2 : 1); ++part) {
          const T unit = part ? scalar(0, 1) : T{1};
          second += unit * mixed_oracle(i, unit);
        }
        expected_second[i] = second;
        const auto second_error =
            std::abs(second_adjoint[i] - scalar(.2, -.1) - second);
        worst_second = std::max(worst_second, second_error);
        EXPECT_LT(second_error, 1e-12);
        const auto error = std::abs(adjoint[i] - scalar(.2, -.1) - value);
        worst_basis = std::max(worst_basis, error);
        EXPECT_LT(error, 1e-9);
      }
      chart.RotateVjpInto(base, x, seed, adjoint, std::span(scratch).first(v));
      chart.RotateVjpJvpInto(base, x, direction, seed, seed_direction,
                             second_adjoint, std::span(scratch).first(hessian));
      for (std::size_t i = 0; i < point.size(); ++i) {
        EXPECT_NEAR(std::abs(adjoint[i] - scalar(.2, -.1) - T{2} * expected[i]),
                    0, 2e-9);
        EXPECT_NEAR(std::abs(second_adjoint[i] - scalar(.2, -.1) -
                             T{2} * expected_second[i]),
                    0, 2e-12);
      }
      std::array<T, kStorage> other{}, other_bar{}, seed_bar{};
      std::array<T, kRows * kColumns> zero_seed{};
      for (std::size_t i = 0; i < kStorage; ++i)
        other[i] = scalar(.017 * std::cos(double(i + 2)),
                          .011 * std::sin(double(i + 3)));
      chart.RotateVjpInto(base, x, seed_direction, seed_bar, scratch);
      chart.RotateVjpJvpInto(base, x, other, seed,
                             NDArray<const T, 2>(zero_seed, {kRows, kColumns}),
                             other_bar, scratch);
      double uv = 0, vu = 0;
      for (std::size_t i = 0; i < kStorage; ++i) {
        uv += std::real(
            conjugate(other[i]) *
            ((second_adjoint[i] - scalar(.2, -.1)) / T{2} - seed_bar[i]));
        vu += std::real(conjugate(direction[i]) * other_bar[i]);
      }
      worst_symmetry = std::max(worst_symmetry, std::abs(uv - vu));
      EXPECT_NEAR(uv, vu, 1e-12);
      for (std::size_t i = 0; i < output_storage.size(); ++i) {
        bool logical = false;
        for (std::size_t mu = 0; mu < kRows; ++mu)
          for (std::size_t p = 0; p < kColumns; ++p)
            logical |= i == 28 - 7 * mu + p;
        if (!logical)
          EXPECT_EQ(output_storage[i], scalar(9, -2));
      }
#if defined(_OPENMP)
      if (layout == 0 && amplitude == .31) {
        std::array<std::array<T, 40>, 2> parallel_output{};
        std::array<std::array<T, kStorage>, 2> parallel_adjoint{};
        std::array<std::array<T, kStorage>, 2> parallel_second{};
        std::array<std::array<T, 256>, 2> parallel_scratch{};
#pragma omp parallel for num_threads(2) schedule(static)
        for (int worker = 0; worker < 2; ++worker) {
          chart.RotateJvpInto(base, x, direction,
                              NDArray<T, 2>(parallel_output[worker],
                                            {kRows, kColumns}, {-7, 1}, 28),
                              parallel_scratch[worker]);
          chart.RotateVjpInto(base, x, seed, parallel_adjoint[worker],
                              parallel_scratch[worker]);
          chart.RotateVjpJvpInto(base, x, direction, seed, seed_direction,
                                 parallel_second[worker],
                                 parallel_scratch[worker]);
        }
        for (std::size_t worker = 0; worker < 2; ++worker) {
          for (std::size_t i = 0; i < kRows; ++i)
            for (std::size_t p = 0; p < kColumns; ++p)
              EXPECT_NEAR(std::abs(parallel_output[worker][28 - 7 * i + p] -
                                   output.At({i, p})),
                          0, 1e-14);
          for (std::size_t i = 0; i < kStorage; ++i)
            EXPECT_NEAR(std::abs(parallel_adjoint[worker][i] -
                                 (adjoint[i] - scalar(.2, -.1)) / T{2}),
                        0, 1e-14);
          for (std::size_t i = 0; i < kStorage; ++i)
            EXPECT_NEAR(
                std::abs(parallel_second[worker][i] - expected_second[i]), 0,
                1e-14);
        }
      }
#endif
      const auto saved_output = output_storage;
      const auto saved_adjoint = adjoint;
      const auto saved_second = second_adjoint;
      if (j)
        EXPECT_THROW(chart.RotateJvpInto(base, x, direction, output,
                                         std::span(scratch).first(j - 1)),
                     ArrayError);
      if (v)
        EXPECT_THROW(chart.RotateVjpInto(base, x, seed, adjoint,
                                         std::span(scratch).first(v - 1)),
                     ArrayError);
      if (hessian)
        EXPECT_THROW(chart.RotateVjpJvpInto(
                         base, x, direction, seed, seed_direction,
                         second_adjoint, std::span(scratch).first(hessian - 1)),
                     ArrayError);
      EXPECT_THROW(
          chart.RotateVjpJvpInto(base, x, direction, seed, seed_direction,
                                 std::span(point), scratch),
          ArrayError);
      EXPECT_THROW(chart.RotateVjpJvpInto(
                       base, x, std::span(direction).first(kStorage - 1), seed,
                       seed_direction, second_adjoint, scratch),
                   ArrayError);
      EXPECT_THROW(
          chart.RotateVjpJvpInto(base, x, direction, seed,
                                 NDArray<const T, 2>(seed_direction_storage,
                                                     {kRows, kColumns - 1}),
                                 second_adjoint, scratch),
          ArrayError);
      EXPECT_THROW(chart.RotateVjpJvpInto(base, x, direction, seed,
                                          seed_direction.Rebind(scratch, 28),
                                          second_adjoint, scratch),
                   ArrayError);
      EXPECT_THROW(chart.RotateJvpInto(base, x, direction, output,
                                       std::span(output_storage)),
                   ArrayError);
      EXPECT_THROW(
          chart.RotateVjpInto(base, x, seed, std::span(point), scratch),
          ArrayError);
      EXPECT_THROW(
          chart.RotateJvpInto(base, x, std::span(direction).first(kStorage - 1),
                              output, scratch),
          ArrayError);
      EXPECT_EQ(output_storage, saved_output);
      EXPECT_EQ(adjoint, saved_adjoint);
      EXPECT_EQ(second_adjoint, saved_second);
      const auto old_seed_direction = seed_direction_storage[28];
      seed_direction_storage[28] = T(std::numeric_limits<double>::quiet_NaN());
      EXPECT_THROW(
          chart.RotateVjpJvpInto(base, x, direction, seed, seed_direction,
                                 second_adjoint, scratch),
          ArrayError);
      seed_direction_storage[28] = old_seed_direction;
      EXPECT_EQ(second_adjoint, saved_second);
      if (count) {
        const auto old = point[origin];
        point[origin] = T(std::numeric_limits<double>::quiet_NaN());
        EXPECT_THROW(chart.RotateJvpInto(base, x, direction, output, scratch),
                     ArrayError);
        EXPECT_THROW(chart.RotateVjpInto(base, x, seed, adjoint, scratch),
                     ArrayError);
        EXPECT_THROW(
            chart.RotateVjpJvpInto(base, x, direction, seed, seed_direction,
                                   second_adjoint, scratch),
            ArrayError);
        point[origin] = old;
        EXPECT_EQ(output_storage, saved_output);
        EXPECT_EQ(adjoint, saved_adjoint);
        EXPECT_EQ(second_adjoint, saved_second);
        const auto old_direction = direction[origin];
        direction[origin] = T(std::numeric_limits<double>::quiet_NaN());
        EXPECT_THROW(
            chart.RotateVjpJvpInto(base, x, direction, seed, seed_direction,
                                   second_adjoint, scratch),
            ArrayError);
        direction[origin] = old_direction;
        EXPECT_EQ(second_adjoint, saved_second);
      }
    }
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  const NDArray<const T, 1> empty_point(point, {count}, {0}, 1, kConjugate);
  const NDArray<const T, 2> empty_base({}, {0, kColumns});
  const NDArray<T, 2> empty_output({}, {0, kColumns});
  const auto saved_empty_adjoint = adjoint;
  EXPECT_EQ(chart.RotateJvpWorkspaceElements(0), 0);
  EXPECT_EQ(chart.RotateVjpWorkspaceElements(0), 0);
  EXPECT_EQ(chart.RotateVjpJvpWorkspaceElements(0), 0);
  chart.RotateJvpInto(empty_base, empty_point, direction, empty_output, {});
  chart.RotateVjpInto(empty_base, empty_point, empty_base, adjoint, {});
  chart.RotateVjpJvpInto(empty_base, empty_point, direction, empty_base,
                         empty_base, adjoint, {});
  EXPECT_EQ(adjoint, saved_empty_adjoint);
  msg::println(
      "orbital chart AD complex={} channels={} pairs={} FD_abs={:.6e} "
      "basis_abs={:.6e} duality={:.6e} jvp_elements={} vjp_elements={} "
      "second_abs={:.6e} second_fd={:.6e} symmetry={:.6e} second_elements={}",
      kConjugate, channels, count, worst_fd, worst_basis, worst_duality, j, v,
      worst_second, worst_second_fd, worst_symmetry, hessian);
}

TEST(SOSCF, FixedChartCoefficientPullbacksMatchIndependentProducts) {
  CheckCoefficientPullback<double, 1>({2, 2, 0, 0});
  CheckCoefficientPullback<std::complex<double>, 1>({1, 1, 0, 0});
  CheckCoefficientPullback<double, 2>({1, 0, 1, 0, 0, 0, 1, 0});
  CheckCoefficientPullback<std::complex<double>, 2>({1, 0, 1, 0, 0, 0, 1, 0});
  CheckCoefficientPullback<double, 1>({2, 2, 2, 2});
  CheckCoefficientPullback<std::complex<double>, 1>({0, 0, 1, 0}, {0, 0, 1, 1});
  const auto large = []<class T>() {
    const auto scalar = [](double re, double im = 0) -> T {
      if constexpr (std::same_as<T, double>)
        return re;
      else
        return {re, im};
    };
    BudgetAllocator budget(SystemAllocator());
    const std::array occupations{1., 0.};
    const SCFOrbitalChart chart(NDArray<const double, 2>(occupations, {1, 2}),
                                budget.GetAllocator());
    const std::array<T, 4> base{T{1}, T{}, T{}, T{1}},
        seed{T{1}, T{}, T{}, T{}}, dseed{T{.07}, T{}, T{}, T{}};
    std::array<T, 1> point{}, direction{scalar(.3, .2)}, bar{};
    std::array<T, 17> scratch{};
    for (T z : {T{}, scalar(1e150), scalar(-1e150), scalar(0, 1e150),
                scalar(1e150, 1e150)}) {
      point[0] = z;
      bar.fill(T{});
      chart.RotateVjpJvpInto(NDArray<const T, 2>(base, {2, 2}),
                             NDArray<const T, 1>(point, {1}), direction,
                             NDArray<const T, 2>(seed, {2, 2}),
                             NDArray<const T, 2>(dseed, {2, 2}), bar, scratch);
      const auto radius = std::abs(z);
      const auto sinc = radius == 0 ? 1. : std::sin(radius) / radius;
      const auto radial = radius == 0 ? T{} : z / radius;
      const auto expected =
          -sinc * direction[0] - .07 * sinc * z -
          (std::cos(radius) - sinc) *
              std::real(ArrayConjugate(direction[0]) * radial) * radial;
      EXPECT_NEAR(std::abs(bar[0] - expected), 0, 1e-12);
    }
    point[0] = direction[0] = T{};
    const NDArray<const T, 2> identity(base, {2, 2});
    const NDArray<const T, 1> origin(point, {1});
    std::array<T, 4> output{T{1}, T{1}, T{1}, T{1}};
    chart.RotateJvpInto(identity, origin, direction,
                        NDArray<T, 2>(output, {2, 2}), scratch);
    EXPECT_EQ(output, (std::array<T, 4>{}));
    const std::array<T, 4> mixed_seed{T{}, T{}, T{.07}, T{}};
    bar[0] = T{};
    chart.RotateVjpJvpInto(
        identity, origin, direction, NDArray<const T, 2>(seed, {2, 2}),
        NDArray<const T, 2>(mixed_seed, {2, 2}), bar, scratch);
    EXPECT_EQ(bar[0], T{.07});
  };
  large.template operator()<double>();
  large.template operator()<std::complex<double>>();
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
