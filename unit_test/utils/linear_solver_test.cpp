#include "utils/linear_solver.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

template <class T>
void CheckLinearSolvers() {
  constexpr std::size_t kN = 8;
  NDArraySpace<T> space(kN);
  std::array<T, kN * kN> matrix{};
  std::array<T, kN> rhs{}, solution{}, truth{};
  for (std::size_t i = 0; i < kN; ++i) {
    truth[i] = T(std::cos(static_cast<double>(i)));
    if constexpr (!std::same_as<T, double>) {
      truth[i] += T{0, std::sin(static_cast<double>(i + 1))};
    }
    matrix[kN * i + i] = T(3. + static_cast<double>(i));
    if (i + 1 < kN) {
      T off(.3);
      if constexpr (!std::same_as<T, double>) {
        off += T{0, .4};
      }
      matrix[kN * i + i + 1] = off;
      matrix[kN * (i + 1) + i] = ArrayConjugate(off);
    }
  }
  auto op = [&](auto x, auto y) {
    for (std::size_t i = 0; i < kN; ++i) {
      T sum{};
      for (std::size_t j = 0; j < kN; ++j) {
        sum += matrix[kN * i + j] * x.At({j});
      }
      y.At({i}) = sum;
    }
  };
  NDArray<T, 1> b(rhs, {kN}), x(solution, {kN});
  op(NDArray<const T, 1>(truth, {kN}), b);
  auto preconditioner = [&](auto r, auto z, SolverStep) {
    for (std::size_t i = 0; i < kN; ++i) {
      z.At({i}) = r.At({i}) / std::real(matrix[kN * i + i]);
    }
  };
  LinearSolverOptions options;
  options.restart = 4;
  options.max_iterations = 200;
  options.residual_check_interval = 100;
  for (int method = 0; method < 4; ++method) {
    // MINRES also sees an invertible indefinite matrix, with an SPD P.
    if (method == 1) {
      matrix[0] = T{-3};
      op(NDArray<const T, 1>(truth, {kN}), b);
    } else {
      matrix[0] = T{3};
      op(NDArray<const T, 1>(truth, {kN}), b);
    }
    auto p = [&](auto r, auto z, SolverStep) {
      for (std::size_t i = 0; i < kN; ++i) {
        z.At({i}) = r.At({i}) / std::abs(std::real(matrix[kN * i + i]));
      }
    };
    const auto plan = method == 0   ? PcgWorkspace(space, options)
                      : method == 1 ? MinresWorkspace(space, options)
                                    : GmresWorkspace(space, options);
    BudgetAllocator budget(SystemAllocator(), plan.Bytes());
    auto backing = plan.Allocate(budget.GetAllocator());
    ASSERT_TRUE(backing);
    SolverWorkspace workspace(plan, space, backing.Value().Span());
    FillInto(x, T{});
    const auto calls_before = budget.Stats().allocations;
    SolverReport report;
    if (method == 0) {
      report = PcgInto(space, op, preconditioner, b.AsConst(), x, options,
                       workspace);
    }
    if (method == 1) {
      report = MinresInto(space, op, p, b.AsConst(), x, options, workspace);
    }
    if (method == 2) {
      report = GmresInto(space, op, p, b.AsConst(), x, options, workspace);
    }
    if (method == 3) {
      report = FgmresInto(space, op, p, b.AsConst(), x, options, workspace);
    }
    ASSERT_EQ(report.status, SolverStatus::kConverged)
        << "method " << method << " rho " << report.true_residual;
    EXPECT_TRUE(report.final_verified);
    EXPECT_LE(report.true_residual, report.threshold);
    EXPECT_EQ(budget.Stats().allocations, calls_before);
    for (std::size_t i = 0; i < kN; ++i) {
      EXPECT_NEAR(std::abs(solution[i] - truth[i]), 0, 3e-10);
    }
    double residual = 0;
    for (std::size_t i = 0; i < kN; ++i) {
      T value = -rhs[i];
      for (std::size_t j = 0; j < kN; ++j) {
        value += matrix[kN * i + j] * solution[j];
      }
      residual = std::hypot(residual, std::abs(value));
    }
    EXPECT_NEAR(report.true_residual, residual, 3e-14);
  }
}
TEST(LinearSolver, RealSpdIndefiniteAndRestartedMethods) {
  CheckLinearSolvers<double>();
}
TEST(LinearSolver, ComplexHermitianAndRestartedMethods) {
  CheckLinearSolvers<std::complex<double>>();
}

TEST(LinearSolver, InvalidAssumptionsNonfiniteFailuresAndUserStop) {
  NDArraySpace<double> space(2);
  std::array<double, 2> rhs{1, 2}, solution{};
  NDArray<double, 1> b(rhs, {2}), x(solution, {2});
  LinearSolverOptions options;
  auto plan = MinresWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  auto negative = [](auto r, auto y) { CopyInto(r, y, -1.); };
  auto positive = [](auto r, auto y) { CopyInto(r, y, 1.); };
  auto bad_p = [](auto r, auto y, SolverStep) { CopyInto(r, y, -1.); };
  auto report = PcgInto(space, negative, IdentityPreconditioner{}, b.AsConst(),
                        x, options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kInvalidAssumption);
  report =
      MinresInto(space, positive, bad_p, b.AsConst(), x, options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kInvalidAssumption);
  auto fail = [](auto, auto) { return false; };
  report = PcgInto(space, fail, IdentityPreconditioner{}, b.AsConst(), x,
                   options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kOperatorFailure);
  auto throwing_op = [](auto, auto) { throw 1; };
  report = PcgInto(space, throwing_op, IdentityPreconditioner{}, b.AsConst(), x,
                   options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kOperatorFailure);
  auto throwing_p = [](auto, auto, SolverStep) { throw 1; };
  report =
      PcgInto(space, positive, throwing_p, b.AsConst(), x, options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kPreconditionerFailure);
  report = PcgInto(space, positive, IdentityPreconditioner{}, b.AsConst(), x,
                   options, workspace, [](SolverSnapshot) { return false; });
  EXPECT_EQ(report.status, SolverStatus::kUserStop);
  rhs[0] = std::numeric_limits<double>::infinity();
  report = PcgInto(space, positive, IdentityPreconditioner{}, b.AsConst(), x,
                   options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kNonfinite);
  EXPECT_EQ(report.work.a_calls, 0);
}

}  // namespace autoqc
