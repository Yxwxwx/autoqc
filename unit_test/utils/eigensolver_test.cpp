#include "utils/eigensolver.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <span>

#include <gtest/gtest.h>

#include "solver_test.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

template <class T>
void CheckRestartedEigen() {
  constexpr std::size_t kN = 12;
  NDArraySpace<T> space(kN);
  std::array<T, kN * kN> matrix{};
  for (std::size_t i = 0; i < kN; ++i) {
    matrix[kN * i + i] = T(2. + .1 * static_cast<double>(i));
    if (i + 1 < kN) {
      T off(-.6);
      if constexpr (!std::same_as<T, double>) {
        off += T{0, .35};
      }
      matrix[kN * i + i + 1] = off;
      matrix[kN * (i + 1) + i] = ArrayConjugate(off);
    }
  }
  std::array<double, kN> oracle_values{};
  std::array<T, kN * kN> oracle_vectors{};
  const auto oracle_plan = SolverWorkspacePlan<decltype(space)>::Prepare(
      space, 0, 0, 0, 0, EighWorkspace<T>(kN));
  auto oracle_backing = oracle_plan.Allocate(SystemAllocator());
  ASSERT_TRUE(oracle_backing);
  SolverWorkspace oracle_workspace(oracle_plan, space,
                                   oracle_backing.Value().Span());
  ASSERT_EQ(EighInto(NDArray<const T, 2>(matrix, {kN, kN}),
                     NDArray<double, 1>(oracle_values, {kN}),
                     NDArray<T, 2>(oracle_vectors, {kN, kN}),
                     oracle_workspace.Lapack()),
            0);
  std::size_t calls = 0;
  auto op = [&](auto x, auto y) {
    ++calls;
    for (std::size_t i = 0; i < kN; ++i) {
      T value{};
      for (std::size_t j = 0; j < kN; ++j) {
        value += matrix[kN * i + j] * x.At({j});
      }
      y.At({i}) = value;
    }
  };
  std::array<T, 2UZ * kN> initial_raw{}, output_raw{};
  auto initial = space.Bind(initial_raw, 2), output = space.Bind(output_raw, 2);
  for (std::size_t i = 0; i < kN; ++i) {
    initial.At({i, 0}) = T(std::cos(1.3 * static_cast<double>(i + 1)));
    initial.At({i, 1}) = T(std::sin(.7 * static_cast<double>(i + 1)));
    if constexpr (!std::same_as<T, double>) {
      initial.At({i, 0}) += T{0, std::sin(static_cast<double>(i * i + 1))};
      initial.At({i, 1}) += T{0, std::cos(static_cast<double>(i + 2))};
    }
  }
  EigenSolverOptions options;
  options.nroots = 2;
  options.max_subspace = 7;
  options.restart_keep = 3;
  options.max_iterations = 300;
  options.max_matvecs = 1000;
  options.tolerance = {1e-12, 1e-10};
  const auto plan = EigenWorkspace(space, options);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  std::array<double, 2> values{};
  std::array<EigenRootReport, 2> roots{};
  for (bool lanczos : {false, true}) {
    calls = 0;
    const auto report =
        lanczos
            ? LanczosInto(space, op, space.ReadOnly(space.Slice(initial, 0, 1)),
                          std::span(values), output, std::span(roots), options,
                          workspace)
            : DavidsonInto(space, op, IdentityPreconditioner{},
                           space.ReadOnly(initial), std::span(values), output,
                           std::span(roots), options, workspace);
    ASSERT_EQ(report.solve.status, SolverStatus::kConverged)
        << "Lanczos " << lanczos << " status " << int(report.termination)
        << " iterations " << report.solve.iterations << " estimated "
        << report.solve.estimated_residual;
    EXPECT_GT(report.solve.restarts, 0);
    EXPECT_EQ(calls, report.solve.work.a_calls);
    EXPECT_EQ(budget.Stats().allocations, 1);
    EXPECT_EQ(report.single_start_multiplicity_limited, lanczos);
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_NEAR(values[j], oracle_values[j], 2e-10);
      EXPECT_TRUE(roots[j].verified);
      EXPECT_LE(roots[j].residual, roots[j].threshold);
      for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_NEAR(std::abs(space.Dotc(space.Column(output, i),
                                        space.Column(output, j)) -
                             T(i == j)),
                    0, 4e-12);
      }
    }
  }
}
TEST(EigenSolver, RealDavidsonAndThickRestartLanczos) {
  CheckRestartedEigen<double>();
}
TEST(EigenSolver, ComplexDavidsonAndThickRestartLanczos) {
  CheckRestartedEigen<std::complex<double>>();
}

TEST(EigenSolver, BlockDavidsonRecoversExactMultiplicityAsASubspace) {
  NDArraySpace<double> space(6);
  std::array<double, 12> guess{}, result{};
  auto initial = space.Bind(guess, 2), output = space.Bind(result, 2);
  for (std::size_t i = 0; i < 6; ++i) {
    initial.At({i, 0}) = std::cos(.7 * static_cast<double>(i));
    initial.At({i, 1}) = std::sin(.9 * static_cast<double>(i + 1));
  }
  auto op = [](auto x, auto y) {
    for (std::size_t i = 0; i < 6; ++i) {
      y.At({i}) = (i < 2 ? 1. : static_cast<double>(i)) * x.At({i});
    }
  };
  EigenSolverOptions options;
  options.nroots = 2;
  options.max_subspace = 6;
  options.restart_keep = 2;
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  std::array<double, 2> values{};
  std::array<EigenRootReport, 2> roots{};
  const auto report = DavidsonInto(space, op, IdentityPreconditioner{},
                                   initial.AsConst(), std::span(values), output,
                                   std::span(roots), options, workspace);
  ASSERT_EQ(report.solve.status, SolverStatus::kConverged);
  EXPECT_NEAR(values[0], 1, 2e-13);
  EXPECT_NEAR(values[1], 1, 2e-13);
  // Compare the invariant-space projector, never individual degenerate vectors.
  for (std::size_t i = 0; i < 6; ++i) {
    for (std::size_t j = 0; j < 6; ++j) {
      double projector = 0;
      for (std::size_t k = 0; k < 2; ++k) {
        projector += output.At({i, k}) * output.At({j, k});
      }
      EXPECT_NEAR(projector, i == j && i < 2 ? 1 : 0, 3e-12);
    }
  }
}

TEST(EigenSolver, SingleStartLanczosExplicitlyCannotRecoverMultiplicity) {
  NDArraySpace<double> space(4);
  std::array<double, 4> guess{1, 1, 1, 1};
  std::array<double, 8> result{};
  auto op = [](auto x, auto y) {
    constexpr std::array<double, 4> diagonal{1, 1, 2, 3};
    for (std::size_t i = 0; i < 4; ++i) {
      y.At({i}) = diagonal[i] * x.At({i});
    }
  };
  EigenSolverOptions options;
  options.nroots = 2;
  options.max_subspace = 4;
  options.restart_keep = 2;
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  std::array<double, 2> values{};
  std::array<EigenRootReport, 2> roots{};
  const auto report = LanczosInto(
      space, op, space.ReadOnly(space.Bind(guess, 1)), std::span(values),
      space.Bind(result, 2), std::span(roots), options, workspace);
  ASSERT_EQ(report.solve.status, SolverStatus::kConverged);
  EXPECT_TRUE(report.single_start_multiplicity_limited);
  EXPECT_NEAR(values[0], 1, 2e-13);
  EXPECT_NEAR(values[1], 2, 2e-13);
}

TEST(EigenSolver, OpaqueSegmentedDavidsonUsesTheSameEngine) {
  SolverSegmentSpace space(6);
  std::array<double, 16> guess{}, result{};
  auto initial = space.Bind(guess, 2), output = space.Bind(result, 2);
  for (std::size_t j = 0; j < 2; ++j) {
    auto v = space.Column(initial, j);
    for (std::size_t s = 0; s < 2; ++s) {
      for (std::size_t i = 0; i < 3; ++i) {
        v.segments[s][i] =
            std::sin(static_cast<double>(1 + i + 3 * s) * (j == 0 ? .7 : 1.3));
      }
    }
  }
  auto op = [](auto x, auto y) {
    for (std::size_t s = 0; s < 2; ++s) {
      for (std::size_t i = 0; i < 3; ++i) {
        y.segments[s][i] =
            (1. + static_cast<double>(3 * s + i)) * x.segments[s][i];
      }
    }
  };
  EigenSolverOptions options;
  options.nroots = 2;
  options.max_subspace = 6;
  options.restart_keep = 2;
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  std::array<double, 2> values{};
  std::array<EigenRootReport, 2> roots{};
  const auto report = DavidsonInto(
      space, op, IdentityPreconditioner{}, space.ReadOnly(initial),
      std::span(values), output, std::span(roots), options, workspace);
  ASSERT_EQ(report.solve.status, SolverStatus::kConverged);
  EXPECT_NEAR(values[0], 1, 2e-12);
  EXPECT_NEAR(values[1], 2, 2e-12);
}

TEST(EigenSolver,
     AutomaticFacadeRetainsVectorsAndRejectsNonHermitianProjection) {
  std::array<double, 4> initial{1, 1, 1, 1};
  EigenSolverOptions options;
  options.max_subspace = 4;
  options.restart_keep = 2;
  auto op = [](auto x, auto y) {
    for (std::size_t i = 0; i < 4; ++i) {
      y.At({i}) = (1. + static_cast<double>(i)) * x.At({i});
    }
  };
  const auto result =
      Lanczos(op, NDArray<const double, 1>(initial, {4}), options);
  ASSERT_EQ(result.report.solve.status, SolverStatus::kConverged);
  EXPECT_NEAR(result.Values()[0], 1, 2e-13);
  EXPECT_NEAR(std::abs(result.Vectors().At({0, 0})), 1, 2e-12);
  using C = std::complex<double>;
  NDArraySpace<C> space(2);
  std::array<C, 4> guess{{1, 0, 0, 1}}, output{};
  auto invalid = [](auto x, auto y) {
    y.At({0}) = x.At({0}) + C{0, 1} * x.At({1});
    y.At({1}) = C{0, 1} * x.At({0}) + 2. * x.At({1});
  };
  options.max_subspace = 2;
  options.restart_keep = 1;
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  std::array<double, 1> values{};
  std::array<EigenRootReport, 1> roots{};
  const auto report =
      DavidsonInto(space, invalid, IdentityPreconditioner{},
                   space.ReadOnly(space.Bind(guess, 2)), std::span(values),
                   space.Bind(output, 1), std::span(roots), options, workspace);
  EXPECT_EQ(report.solve.status, SolverStatus::kInvalidAssumption);
  EXPECT_FALSE(report.solve.output_valid);
  EXPECT_FALSE(report.solve.final_verified);
}

TEST(EigenSolver,
     PartialRootsAndStrictVerificationBudgetAreReportedSeparately) {
  NDArraySpace<double> space(4);
  std::array<double, 8> initial{1, 0, 0, 0, 0, 1, 1, 1}, output{};
  EigenSolverOptions options;
  options.nroots = 2;
  options.max_subspace = 4;
  options.restart_keep = 2;
  options.max_iterations = 1;
  options.max_matvecs = 3;
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  std::array<double, 2> values{};
  std::array<EigenRootReport, 2> roots{};
  auto report = DavidsonInto(
      space,
      [](auto x, auto y) {
        for (std::size_t i = 0; i < 4; ++i) {
          y.At({i}) = static_cast<double>(i) * x.At({i});
        }
      },
      IdentityPreconditioner{}, space.ReadOnly(space.Bind(initial, 2)),
      std::span(values), space.Bind(output, 2), std::span(roots), options,
      workspace);
  EXPECT_EQ(report.solve.status, SolverStatus::kPartial);
  EXPECT_EQ(report.termination, SolverStatus::kMatvecLimit);
  EXPECT_EQ(report.converged_roots, 1);
  EXPECT_EQ(report.solve.work.a_vectors, 3);
  EXPECT_TRUE(roots[0].verified);
  EXPECT_EQ(roots[0].status, SolverStatus::kConverged);
  EXPECT_FALSE(roots[1].verified);
  EXPECT_TRUE(std::isnan(roots[1].residual));
  EXPECT_FALSE(report.solve.final_verified);
  EXPECT_TRUE(std::isnan(report.solve.true_residual));
}

TEST(EigenSolver, OneDimensionZeroEigenvalueAndNoRootsAreWellDefined) {
  std::array<double, 1> initial{2};
  EigenSolverOptions options;
  options.max_matvecs = 2;
  const auto result = Lanczos([](auto, auto y) { FillInto(y, 0.); },
                              NDArray<const double, 1>(initial, {1}), options);
  ASSERT_EQ(result.report.solve.status, SolverStatus::kConverged);
  EXPECT_EQ(result.Values()[0], 0);
  EXPECT_EQ(result.Roots()[0].scale, 0);
  EXPECT_EQ(result.report.solve.work.a_vectors, 2);
  NDArraySpace<double> space(0);
  options.nroots = 0;
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  int callbacks = 0;
  const auto report = DavidsonInto(
      space, [&](auto, auto) { ++callbacks; }, IdentityPreconditioner{},
      space.ReadOnly(space.Bind({}, 0)), std::span<double>{}, space.Bind({}, 0),
      std::span<EigenRootReport>{}, options, workspace);
  EXPECT_EQ(report.solve.status, SolverStatus::kConverged);
  EXPECT_EQ(callbacks, 0);
}

TEST(EigenSolver, NearDegenerateComplexRootsMatchTheClusterProjector) {
  using C = std::complex<double>;
  constexpr std::size_t kN = 8;
  const double inverse_root = 1 / std::sqrt(static_cast<double>(kN));
  std::array<C, kN * kN> matrix{};
  for (std::size_t i = 0; i < kN; ++i) {
    for (std::size_t j = 0; j < kN; ++j) {
      for (std::size_t k = 0; k < kN; ++k) {
        const double eigenvalue =
            k < 2 ? 1. + 1e-8 * static_cast<double>(k) : static_cast<double>(k);
        matrix[kN * i + j] +=
            eigenvalue *
            std::polar(inverse_root * inverse_root,
                       2 * std::numbers::pi *
                           (static_cast<double>(i) - static_cast<double>(j)) *
                           static_cast<double>(k) / static_cast<double>(kN));
      }
    }
  }
  std::array<C, 2UZ * kN> initial{};
  for (std::size_t j = 0; j < 2; ++j) {
    for (std::size_t i = 0; i < kN; ++i) {
      initial[kN * j + i] =
          C(i == j ? 1. : .03 * std::cos(static_cast<double>(i + 3 * j)));
    }
  }
  const auto op = [&](auto x, auto y) {
    for (std::size_t i = 0; i < kN; ++i) {
      C sum{};
      for (std::size_t j = 0; j < kN; ++j) {
        sum += matrix[kN * i + j] * x.At({j});
      }
      y.At({i}) = sum;
    }
  };
  EigenSolverOptions options;
  options.nroots = 2;
  options.max_subspace = kN;
  options.restart_keep = 2;
  options.tolerance = {1e-12, 0};
  const auto result = Davidson(
      op, NDArray<const C, 2>(initial, {kN, 2}, ArrayOrder::kColumnMajor),
      options);
  ASSERT_EQ(result.report.solve.status, SolverStatus::kConverged);
  EXPECT_NEAR(result.Values()[0], 1, 3e-12);
  EXPECT_NEAR(result.Values()[1], 1 + 1e-8, 3e-12);
  for (std::size_t i = 0; i < kN; ++i) {
    for (std::size_t j = 0; j < kN; ++j) {
      C projector{};
      for (std::size_t k = 0; k < 2; ++k) {
        projector += result.Vectors().At({i, k}) *
                     std::conj(result.Vectors().At({j, k}));
      }
      const auto oracle = (C{1} + std::polar(1., 2 * std::numbers::pi *
                                                     (static_cast<double>(i) -
                                                      static_cast<double>(j)) /
                                                     static_cast<double>(kN))) /
                          static_cast<double>(kN);
      EXPECT_NEAR(std::abs(projector - oracle), 0, 2e-11);
    }
  }
}

TEST(EigenSolver, ComplexStorageCanRepresentATwoDimensionalRealLinearSpace) {
  using C = std::complex<double>;
  NDArraySpace<C, double> space(1);
  EXPECT_EQ(space.Dimension(), 2);
  std::array<C, 2> initial{C{1}, C{0, 1}}, output{};
  std::array<double, 2> values{};
  std::array<EigenRootReport, 2> roots{};
  EigenSolverOptions options;
  options.nroots = 2;
  options.max_subspace = 2;
  options.restart_keep = 2;
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  const auto report = DavidsonInto(
      space, [](auto x, auto y) { y.At({0}) = std::conj(x.At({0})); },
      IdentityPreconditioner{}, space.ReadOnly(space.Bind(initial, 2)),
      std::span(values), space.Bind(output, 2), std::span(roots), options,
      workspace);
  ASSERT_EQ(report.solve.status, SolverStatus::kConverged);
  EXPECT_NEAR(values[0], -1, 2e-14);
  EXPECT_NEAR(values[1], 1, 2e-14);
}

}  // namespace autoqc
