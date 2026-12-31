#include "utils/linear_solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/linear_solver_storage.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

template <class T>
void CheckLinearSolvers() {
  constexpr std::size_t kN = 8;
  constexpr NDArraySpace<T> space(kN);
  static_assert(PcgWorkspace(space).Vectors() == 6 &&
                MinresWorkspace(space).Vectors() == 10);
  constexpr LinearSolverOptions kOptions{};
  static_assert(GmresWorkspace(space, kOptions).Vectors() ==
                2 * kOptions.restart + 5);
  std::array<T, kN * kN> matrix{};
  std::array<T, kN> rhs{}, solution{}, truth{};
  for (std::size_t i = 0; i < kN; ++i) {
    truth[i] = T(std::cos(as<double>(i)));
    if constexpr (!std::same_as<T, double>) {
      truth[i] += T{0, std::sin(as<double>(i + 1))};
    }
    matrix[kN * i + i] = T(3. + as<double>(i));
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

template <class T>
static void CheckGmresPeriodicResiduals() {
  constexpr std::size_t kN = 8;
  const NDArraySpace<T> space(kN);
  std::array<T, kN * kN> matrix{};
  std::array<T, kN> rhs{}, solution{}, truth{};
  const auto scalar = [](double real, double imaginary) -> T {
    if constexpr (std::same_as<T, double>) {
      return real;
    } else {
      return {real, imaginary};
    }
  };
  for (std::size_t i = 0; i < kN; ++i) {
    truth[i] = scalar(std::cos(as<double>(i + 1)), std::sin(as<double>(i + 2)));
    matrix[i * kN + i] = T(i + 1);
    if (i + 1 < kN) {
      matrix[i * kN + i + 1] = scalar(.4, .2);
      matrix[(i + 1) * kN + i] = scalar(-.15, .1);
    }
  }
  const auto action = [&](auto x, auto y) {
    for (std::size_t i = 0; i < kN; ++i) {
      T value{};
      for (std::size_t j = 0; j < kN; ++j) {
        value += matrix[i * kN + j] * x.At({j});
      }
      y.At({i}) = value;
    }
  };
  const NDArray<T, 1> b(rhs, {kN}), x(solution, {kN});
  action(NDArray<const T, 1>(truth, {kN}), b);
  LinearSolverOptions options;
  options.restart = options.max_iterations = kN;
  options.residual_check_interval = 1;
  options.tolerance.absolute = options.tolerance.relative = 1e-12;
  const auto plan = GmresWorkspace(space, options);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace work(plan, space, backing.Value().Span());
  const auto allocations = budget.Stats().allocations;
  const auto report = GmresInto(space, action, IdentityPreconditioner{},
                                b.AsConst(), x, options, work);
  ASSERT_EQ(report.status, SolverStatus::kConverged)
      << "residual=" << report.true_residual;
  EXPECT_EQ(report.restarts, 0);
  EXPECT_LE(report.iterations, kN);
  EXPECT_TRUE(report.final_verified);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  double residual = 0;
  for (std::size_t i = 0; i < kN; ++i) {
    T value = -rhs[i];
    for (std::size_t j = 0; j < kN; ++j) {
      value += matrix[i * kN + j] * solution[j];
    }
    residual = std::hypot(residual, std::abs(value));
    EXPECT_LT(std::abs(solution[i] - truth[i]), 1e-10);
  }
  EXPECT_LE(residual, report.threshold);
#if defined(AUTOQC_USE_HDF5)
  // The three spare columns hold three Arnoldi vectors for the identity,
  // or V[0], Z[0], V[1] for a general preconditioner.
  struct Bank {
    std::array<std::array<T, kN>, 2 * kN + 1> rows{};
    std::array<bool, 2 * kN + 1> written{};
    void Write(std::size_t i, std::size_t offset, std::span<const T> values) {
      ASSERT_EQ(offset, 0);
      ASSERT_EQ(values.size(), rows.at(i).size());
      std::ranges::copy(values, rows.at(i).begin());
      written.at(i) = true;
    }
    void Read(std::size_t i, std::size_t offset, std::span<T> values) const {
      ASSERT_EQ(offset, 0);
      ASSERT_TRUE(written.at(i));
      ASSERT_EQ(values.size(), rows.at(i).size());
      std::ranges::copy(rows.at(i), values.begin());
    }
  } bank;
  const auto mixed = GmresWorkspaceWithVectors(space, options, 7, plan.Bytes());
  SolverWorkspace history(mixed, space,
                          backing.Value().Span().first(mixed.Bytes()));
  solution.fill(T{});
  const auto result = GmresHistoryInto(space, action, IdentityPreconditioner{},
                                       b.AsConst(), x, options, history, bank);
  ASSERT_EQ(result.status, SolverStatus::kConverged);
  EXPECT_TRUE(result.final_verified);
  EXPECT_LE(result.true_residual, result.threshold);
  EXPECT_FALSE(bank.written[0] || bank.written[1] || bank.written[kN + 1]);
  EXPECT_FALSE(bank.written[2]);
  EXPECT_TRUE(bank.written[3]);
  EXPECT_TRUE(std::none_of(bank.written.begin() + kN + 1, bank.written.end(),
                           [](bool v) { return v; }));
  for (auto i = 0UZ; i < kN; ++i) {
    EXPECT_LT(std::abs(solution[i] - truth[i]), 1e-10);
  }
  bank = {};
  solution.fill(T{});
  const auto flexible = [&](auto in, auto out, SolverStep) {
    space.Copy(in, out);
  };
  const auto second = GmresHistoryInto(space, action, flexible, b.AsConst(), x,
                                       options, history, bank);
  ASSERT_EQ(second.status, SolverStatus::kConverged);
  EXPECT_FALSE(bank.written[0] || bank.written[1] || bank.written[kN + 1]);
  EXPECT_TRUE(bank.written[2] && bank.written[kN + 2]);
  for (auto i = 0UZ; i < kN; ++i) {
    EXPECT_LT(std::abs(solution[i] - truth[i]), 1e-10);
  }
#endif
}

TEST(LinearSolver, PeriodicResidualChecksPreserveArnoldiBasis) {
  using C = std::complex<double>;
  for (const auto n : {127UZ, 128UZ, 924UZ, 4099UZ}) {
    const NDArraySpace<C> space(n);
    auto data = AllocateSolverBuffer<C>(SystemAllocator(), 2 * n);
    const NDArray<C, 1> x(data.Span().first(n), {n}),
        y(data.Span().last(n), {n});
    FillInto(x, C{1, -2});
    FillInto(y, C{4, 2});
    space.Axpy(C{2, 1}, x.AsConst(), y);
    EXPECT_EQ(y.At({n - 1}), (C{8, -1}));
    space.Axpy(C{-1}, x.Conjugate(), y);
    EXPECT_EQ(y.At({0}), (C{7, -3}));
    space.Axpy(C{1}, y.AsConst(), y);
    EXPECT_EQ(y.At({1}), (C{14, -6}));
  }
  CheckGmresPeriodicResiduals<double>();
  CheckGmresPeriodicResiduals<std::complex<double>>();
}

}  // namespace autoqc
