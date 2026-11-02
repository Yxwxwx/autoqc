#include "utils/linear_solver.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <thread>

#include <gtest/gtest.h>

#include "solver_test.hpp"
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

TEST(LinearSolver, FlexibleNonlinearPreconditionerPreservesActualZHistory) {
  NDArraySpace<double> space(5);
  std::array<double, 5> rhs{1, 2, 3, 4, 5}, solution{};
  NDArray<double, 1> b(rhs, {5}), x(solution, {5});
  auto op = [](auto v, auto y) {
    for (std::size_t i = 0; i < 5; ++i) {
      y.At({i}) = (2. + static_cast<double>(i)) * v.At({i}) +
                  (i + 1 < 5 ? 3 * v.At({i + 1}) : 0);
    }
  };
  std::size_t pcalls = 0;
  auto p = [&](auto r, auto z, SolverStep step) {
    ++pcalls;
    for (std::size_t i = 0; i < 5; ++i) {
      z.At({i}) =
          r.At({i}) / (1. + static_cast<double>((step.iteration + i) % 3) +
                       .2 * std::abs(r.At({i})));
    }
  };
  LinearSolverOptions options;
  options.restart = 5;
  options.residual_check_interval = 50;
  const auto plan = GmresWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  const auto report =
      FgmresInto(space, op, p, b.AsConst(), x, options, workspace);
  ASSERT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_EQ(report.work.p_calls, pcalls);
  std::array<double, 5> residual{};
  NDArray<double, 1> r(residual, {5});
  op(x.AsConst(), r);
  CopyInto(b, r, 1., -1.);
  EXPECT_LE(Norm(r), report.threshold);
}

TEST(LinearSolver, OpaqueSegmentedVectorsSharePcgAndGmresCores) {
  SolverSegmentSpace space(6);
  std::array<double, 16> external{};
  auto block = space.Bind(external, 2);
  auto b = space.Column(block, 0), x = space.Column(block, 1);
  space.Fill(b, 1);
  auto op = [](auto r, auto y) {
    for (std::size_t s = 0; s < 2; ++s) {
      for (std::size_t i = 0; i < r.segments[s].size(); ++i) {
        y.segments[s][i] = (2. + static_cast<double>(s + i)) * r.segments[s][i];
      }
    }
  };
  LinearSolverOptions options;
  options.restart = 4;
  for (bool cg : {true, false}) {
    space.Fill(x);
    const auto plan =
        cg ? PcgWorkspace(space, options) : GmresWorkspace(space, options);
    auto backing = plan.Allocate(SystemAllocator());
    ASSERT_TRUE(backing);
    SolverWorkspace workspace(plan, space, backing.Value().Span());
    auto report = cg ? PcgInto(space, op, IdentityPreconditioner{},
                               space.ReadOnly(b), x, options, workspace)
                     : GmresInto(space, op, IdentityPreconditioner{},
                                 space.ReadOnly(b), x, options, workspace);
    ASSERT_EQ(report.status, SolverStatus::kConverged);
    for (std::size_t s = 0; s < 2; ++s) {
      for (std::size_t i = 0; i < x.segments[s].size(); ++i) {
        EXPECT_NEAR(x.segments[s][i], 1 / (2. + double(s + i)), 2e-12);
      }
    }
  }
}

TEST(LinearSolver, ExactInitialZeroRhsStrictBudgetAndOutputResidualValidity) {
  NDArraySpace<double> space(2);
  std::array<double, 2> rhs{}, solution{};
  NDArray<double, 1> b(rhs, {2}), x(solution, {2});
  auto op = [](auto r, auto y) {
    y.At({0}) = 2 * r.At({0});
    y.At({1}) = 3 * r.At({1});
  };
  LinearSolverOptions options;
  auto plan = PcgWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  auto report = PcgInto(space, op, IdentityPreconditioner{}, b.AsConst(), x,
                        options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_EQ(report.work.a_vectors, 1);
  rhs = {2, 3};
  solution = {1, 1};
  report = PcgInto(space, op, IdentityPreconditioner{}, b.AsConst(), x, options,
                   workspace);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_EQ(report.iterations, 0);
  solution = {0, 0};
  options.max_matvecs = 2;
  report = PcgInto(space, op, IdentityPreconditioner{}, b.AsConst(), x, options,
                   workspace);
  EXPECT_EQ(report.status, SolverStatus::kMatvecLimit);
  EXPECT_EQ(report.work.a_vectors, 2);
  EXPECT_FALSE(report.final_verified);
  EXPECT_TRUE(std::isnan(report.true_residual));
  EXPECT_TRUE(std::isfinite(report.last_verified_residual));
  const auto saved = solution;
  EXPECT_THROW(PcgInto(space, op, IdentityPreconditioner{}, x.AsConst(), x,
                       options, workspace),
               ArrayError);
  EXPECT_EQ(solution, saved);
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

TEST(LinearSolver,
     AutomaticResourcesRetainResultAndDiagonalCorrectionsAreExplicit) {
  std::array<double, 3> rhs{1, 2, 3}, initial{};
  NDArray<double, 1> b(rhs, {3}), x0(initial, {3});
  const auto op = [](auto x, auto y) {
    for (std::size_t i = 0; i < 3; ++i) {
      y.At({i}) = (2. + static_cast<double>(i)) * x.At({i});
    }
  };
  const auto result = Pcg(op, b.AsConst(), x0.AsConst());
  ASSERT_EQ(result.report.status, SolverStatus::kConverged);
  EXPECT_EQ(result.report.result_bytes, 3 * sizeof(double));
  EXPECT_GE(result.Resources()->Stats().live_bytes, result.report.result_bytes);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(result.Solution().At({i}), rhs[i] / (2. + double(i)), 2e-13);
  }
  std::array<double, 3> diagonal{1, -1, -0.};
  auto z = NDArray<double, 1>(initial, {3});
  std::size_t corrections = 0;
  DiagonalPreconditioner(diagonal, .1, 0)(b.AsConst(), z,
                                          SolverStep{0, 0, &corrections});
  EXPECT_EQ(corrections, 1);
  EXPECT_NEAR(initial[2], -30, 1e-13);
}

TEST(LinearSolver, IndependentAutomaticWorkspacesCanExecuteConcurrently) {
  std::array<SolverStatus, 2> statuses{};
  const auto run = [&](std::size_t index) {
    std::array<double, 2> rhs{1, 2}, initial{};
    auto result = Gmres([](auto x, auto y) { CopyInto(x, y, 2.); },
                        NDArray<const double, 1>(rhs, {2}),
                        NDArray<const double, 1>(initial, {2}));
    statuses[index] = result.report.status;
  };
  std::thread first(run, 0), second(run, 1);
  first.join();
  second.join();
  EXPECT_EQ(statuses[0], SolverStatus::kConverged);
  EXPECT_EQ(statuses[1], SolverStatus::kConverged);

  const NDArraySpace<double> space(2);
  const LinearSolverOptions options;
  const auto plan = GmresWorkspace(space, options);
  const auto shared_plan_run = [&](std::size_t index) {
    auto backing = plan.Allocate(SystemAllocator());
    ASSERT_TRUE(backing);
    SolverWorkspace workspace(plan, space, backing.Value().Span());
    std::array<double, 2> rhs{1, 2}, solution{};
    const auto report = GmresInto(
        space, [](auto x, auto y) { CopyInto(x, y, 2.); },
        IdentityPreconditioner{}, NDArray<const double, 1>(rhs, {2}),
        NDArray<double, 1>(solution, {2}), options, workspace);
    statuses[index] = report.status;
  };
  std::thread third(shared_plan_run, 0), fourth(shared_plan_run, 1);
  third.join();
  fourth.join();
  EXPECT_EQ(statuses[0], SolverStatus::kConverged);
  EXPECT_EQ(statuses[1], SolverStatus::kConverged);
}

TEST(LinearSolver, GmresStagnationAndSingularBreakdownKeepVerifiedIterate) {
  NDArraySpace<double> space(2);
  std::array<double, 2> rhs{1, 0}, solution{};
  NDArray<double, 1> b(rhs, {2}), x(solution, {2});
  LinearSolverOptions options;
  options.restart = 1;
  const auto plan = GmresWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  auto skew = [](auto v, auto y) {
    y.At({0}) = v.At({1});
    y.At({1}) = -v.At({0});
  };
  auto report = GmresInto(space, skew, IdentityPreconditioner{}, b.AsConst(), x,
                          options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kStagnation);
  EXPECT_TRUE(report.final_verified);
  EXPECT_EQ(report.true_residual, 1);
  EXPECT_EQ(solution[0], 0);
  EXPECT_EQ(solution[1], 0);
  auto zero = [](auto, auto y) { FillInto(y, 0.); };
  report = GmresInto(space, zero, IdentityPreconditioner{}, b.AsConst(), x,
                     options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kBreakdown);
  EXPECT_TRUE(report.final_verified);
  EXPECT_EQ(report.true_residual, 1);
}

TEST(LinearSolver, ComplexShiftCannotBeTreatedAsHermitian) {
  using C = std::complex<double>;
  NDArraySpace<C> space(2);
  std::array<C, 2> rhs{{1, 2}}, solution{};
  NDArray<C, 1> b(rhs, {2}), x(solution, {2});
  LinearSolverOptions options;
  const auto plan = MinresWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  auto shifted = [](auto v, auto y) { CopyInto(v, y, C{2, 1}); };
  auto report = PcgInto(space, shifted, IdentityPreconditioner{}, b.AsConst(),
                        x, options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kInvalidAssumption);
  report = MinresInto(space, shifted, IdentityPreconditioner{}, b.AsConst(), x,
                      options, workspace);
  EXPECT_EQ(report.status, SolverStatus::kInvalidAssumption);
}

#if defined(_OPENMP)
TEST(LinearSolver, LocalCoreWithinExistingTeamDoesNotCreateNestedTeams) {
  std::array<SolverStatus, 2> statuses{};
  std::array<int, 2> levels{};
#pragma omp parallel num_threads(2)
  {
    const auto worker = static_cast<std::size_t>(omp_get_thread_num());
    std::array<double, 2> rhs{1, 2}, initial{};
    auto result = Pcg(
        [&](auto x, auto y) {
          levels[worker] = omp_get_level();
          CopyInto(x, y, 3.);
        },
        NDArray<const double, 1>(rhs, {2}),
        NDArray<const double, 1>(initial, {2}));
    statuses[worker] = result.report.status;
  }
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(statuses[i], SolverStatus::kConverged);
    EXPECT_EQ(levels[i], 1);
  }
}
#endif

TEST(LinearSolver,
     EmptySpaceAndInvalidBuiltinPreconditionerRejectBeforeActions) {
  NDArraySpace<double> empty(0);
  LinearSolverOptions options;
  auto plan = PcgWorkspace(empty, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, empty, backing.Value().Span());
  int calls = 0;
  const auto report = PcgInto(
      empty, [&](auto, auto) { ++calls; }, IdentityPreconditioner{},
      NDArray<const double, 1>({}, {0}), NDArray<double, 1>({}, {0}), options,
      workspace);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_EQ(calls, 0);
  std::array<double, 2> rhs{1, 2}, initial{7, 8};
  std::array<double, 1> diagonal{1};
  EXPECT_THROW(
      Pcg([&](auto, auto) { ++calls; }, NDArray<const double, 1>(rhs, {2}),
          NDArray<const double, 1>(initial, {2}), options,
          DiagonalPreconditioner(diagonal)),
      ArrayError);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(initial, (std::array<double, 2>{7, 8}));
}

TEST(LinearSolver,
     ConjugatedNegativeStrideInputsAndStridedOutputKeepTheirGeometry) {
  using C = std::complex<double>;
  std::array<C, 3> truth{{{1, 2}, {-.2, 1}, {2, -1}}};
  std::array<C, 6> raw{}, out{};
  out.fill(C{99});
  NDArray<C, 1> x(out, {3}, {-2}, 4);
  FillInto(x, C{});
  const auto op = [](auto v, auto y) {
    y.At({0}) = 2. * v.At({0}) + C{0, .3} * v.At({1});
    y.At({1}) = C{0, -.3} * v.At({0}) + 3. * v.At({1}) + .2 * v.At({2});
    y.At({2}) = .2 * v.At({1}) + 4. * v.At({2});
  };
  std::array<C, 3> rhs{};
  op(NDArray<const C, 1>(truth, {3}), NDArray<C, 1>(rhs, {3}));
  for (std::size_t i = 0; i < 3; ++i) {
    raw[4 - 2 * i] = std::conj(rhs[i]);
  }
  NDArray<const C, 1> b(raw, {3}, {-2}, 4, true);
  NDArraySpace<C> space(3);
  LinearSolverOptions options;
  options.restart = 3;
  const auto plan = GmresWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  const auto report =
      GmresInto(space, op, IdentityPreconditioner{}, b, x, options, workspace);
  ASSERT_EQ(report.status, SolverStatus::kConverged);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(std::abs(x.At({i}) - truth[i]), 0, 3e-12);
  }
  for (std::size_t i : {1, 3, 5}) {
    EXPECT_EQ(out[i], C{99});
  }
}

}  // namespace autoqc
