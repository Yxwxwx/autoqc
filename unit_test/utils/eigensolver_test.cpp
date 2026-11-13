#include "utils/eigensolver.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <span>

#include <gtest/gtest.h>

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

}  // namespace autoqc
