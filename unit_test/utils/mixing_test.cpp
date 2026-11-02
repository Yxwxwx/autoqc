#include "utils/mixing.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"
#ifdef AUTOQC_TEST_WEIGHT_LBFGS
#include "utils/mixing_lbfgs.hpp"
#endif

namespace autoqc {

TEST(Mixing, DIISIndependentStateErrorShapesAndCopiedBoundedHistory) {
  NDArraySpace<double> states(3), errors(2);
  MixingOptions options;
  options.history = 3;
  const auto plan = DIISWorkspace(states, errors, options);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, states, errors, backing.Value().Span());
  MixingHistory history;
  std::array<double, 3> state{1, 2, 3}, result{};
  std::array<double, 2> error{1, 0};
  NDArray<double, 1> x(state, {3}), e(error, {2}), output(result, {3});
  history = PushMixingHistoryInto(workspace, history, x.AsConst(), e.AsConst());
  auto report = DIISInto(workspace, history, output, options);
  EXPECT_FALSE(report.extrapolated);
  EXPECT_EQ(result, state);
  state = {3, 4, 5};
  error = {0, 1};
  history = PushMixingHistoryInto(workspace, history, x.AsConst(), e.AsConst());
  report = DIISInto(workspace, history, output, options);
  ASSERT_TRUE(report.extrapolated);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(result[i], 2. + double(i), 2e-13);
  }
  EXPECT_NEAR(report.fitted_residual, std::sqrt(.5), 2e-14);
  // Mutating the supplied buffers must not modify an older snapshot.
  state = {10, 20, 30};
  error = {1, 0};
  EXPECT_EQ(states.Column(workspace.StateStorage(), 0).At({0}), 1);
  for (int i = 0; i < 5; ++i) {
    history =
        PushMixingHistoryInto(workspace, history, x.AsConst(), e.AsConst());
  }
  EXPECT_EQ(history.size, 3);
  report = DIISInto(workspace, history, output, options);
  EXPECT_FALSE(report.extrapolated);
  EXPECT_EQ(result, state);
  EXPECT_EQ(budget.Stats().allocations, 1);
  EXPECT_THROW(DIISWorkspace(states, errors, options, plan.Bytes() - 1),
               ArrayError);
}

TEST(Mixing, DependentDifferenceColumnsRetainTheOriginalLeastSquaresProblem) {
  NDArraySpace<double> states(1), errors(2);
  MixingOptions options;
  options.history = 3;
  const auto plan = DIISWorkspace(states, errors, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, states, errors, backing.Value().Span());
  MixingHistory history;
  std::array<double, 1> state{}, result{};
  std::array<double, 2> error{};
  NDArray<double, 1> x(state, {1}), e(error, {2}), output(result, {1});
  for (int i = 1; i <= 3; ++i) {
    state[0] = static_cast<double>(i);
    error = {static_cast<double>(i), 2. * static_cast<double>(i)};
    history =
        PushMixingHistoryInto(workspace, history, x.AsConst(), e.AsConst());
  }
  const auto report = DIISInto(workspace, history, output, options);
  ASSERT_TRUE(report.extrapolated);
  EXPECT_EQ(report.rank, 1);
  EXPECT_NEAR(report.fitted_residual, 0, 3e-14);
  EXPECT_NEAR(result[0], 0, 3e-14);
}

TEST(Mixing, KDIISExtrapolatesAnglesAndPerturbativeStepsWithTheSameWeights) {
  using C = std::complex<double>;
  NDArraySpace<C, double> space(2);
  MixingOptions options;
  options.history = 2;
  const auto plan = DIISWorkspace(space, space, options);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, space, space, backing.Value().Span());
  MixingHistory history;
  std::array<C, 2> theta{C{1, 2}, C{3, 4}}, q{C{1, 1}, C{0, 0}}, out{};
  const auto push = [&] {
    history = PushMixingHistoryInto(workspace, history,
                                    NDArray<const C, 1>(theta, {2}),
                                    NDArray<const C, 1>(q, {2}));
  };
  const auto fit = [&] {
    return KDIISInto(workspace, history, NDArray<C, 1>(out, {2}), options);
  };
  push();
  EXPECT_FALSE(fit().extrapolated);
  EXPECT_EQ(out[0], theta[0] + q[0]);
  theta = {C{3, -1}, C{7, 2}};
  q = {C{0, 0}, C{2, 0}};
  push();
  auto report = fit();
  ASSERT_TRUE(report.extrapolated);
  // Independent least squares: ||c*(1+i,0)+(1-c)*(0,2)||^2
  // =2c^2+4(1-c)^2, hence c=2/3; coefficients are real.
  const std::array<C, 2> expected{(2. * C{2, 3} + C{3, -1}) / 3.,
                                  (2. * C{3, 4} + C{9, 2}) / 3.};
  for (std::size_t k = 0; k < 2; ++k) {
    EXPECT_NEAR(std::abs(out[k] - expected[k]), 0, 2e-14);
  }
  EXPECT_NEAR(report.fitted_residual, std::sqrt(4. / 3), 2e-14);
  options.damping = .25;
  ASSERT_TRUE(fit().extrapolated);
  for (std::size_t k = 0; k < 2; ++k) {
    EXPECT_NEAR(std::abs(out[k] - (.75 * theta[k] + .25 * expected[k])), 0,
                2e-14);
  }
  options.coefficient_limit = 1e-20;
  EXPECT_FALSE(fit().extrapolated);
  for (std::size_t k = 0; k < 2; ++k) {
    EXPECT_NEAR(std::abs(out[k] - theta[k] - .25 * q[k]), 0, 2e-14);
  }
  options.damping = 0;
  fit();
  EXPECT_EQ(out, theta);
  EXPECT_EQ(budget.Stats().allocations, 1U);
  EXPECT_THROW(
      KDIISInto(workspace, MixingHistory{}, NDArray<C, 1>(out, {2}), options),
      ArrayError);
  EXPECT_THROW(KDIISInto(workspace, history,
                         space.Column(workspace.StateStorage(), 0), options),
               ArrayError);
}

template <class Coefficient>
void CheckMixingCoefficientField() {
  using C = std::complex<double>;
  NDArraySpace<C, Coefficient> space(1);
  MixingOptions options;
  options.history = 2;
  const auto plan = DIISWorkspace<Coefficient>(space, space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, space, space, backing.Value().Span());
  MixingHistory history;
  std::array<C, 1> state{{1}}, error{{C{0, 1}}}, result{};
  NDArray<C, 1> x(state, {1}), e(error, {1}), output(result, {1});
  history = PushMixingHistoryInto(workspace, history, x.AsConst(), e.AsConst());
  state[0] = C{2};
  error[0] = C{1};
  history = PushMixingHistoryInto(workspace, history, x.AsConst(), e.AsConst());
  const auto report = DIISInto(workspace, history, output, options);
  ASSERT_TRUE(report.extrapolated);
  if constexpr (std::same_as<Coefficient, double>) {
    EXPECT_NEAR(std::abs(result[0] - C{1.5}), 0, 3e-14);
    EXPECT_NEAR(report.fitted_residual, std::sqrt(.5), 3e-14);
  } else {
    EXPECT_NEAR(std::abs(result[0] - C{1.5, -.5}), 0, 3e-14);
    EXPECT_NEAR(report.fitted_residual, 0, 3e-14);
  }
}
TEST(Mixing, ComplexStorageRealCoefficientsUseRealifiedQrFromTheStart) {
  CheckMixingCoefficientField<double>();
}
TEST(Mixing, ComplexCoefficientsAreAnExplicitDifferentFit) {
  CheckMixingCoefficientField<std::complex<double>>();
}

TEST(Mixing, DampedTypeTwoAndersonHasTheSpecifiedDifferenceFormula) {
  NDArraySpace<double> space(1);
  MixingOptions options;
  options.history = 2;
  options.damping = .7;
  const auto plan = AndersonWorkspace(space, options);
  EXPECT_EQ(plan.Capacity(), 3);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, space, space, backing.Value().Span());
  MixingHistory history;
  std::array<double, 1> state{0}, f{1}, result{};
  NDArray<double, 1> x(state, {1}), residual(f, {1}), output(result, {1});
  history = PushMixingHistoryInto(workspace, history, x.AsConst(),
                                  residual.AsConst());
  auto report = AndersonInto(workspace, history, output, options);
  EXPECT_FALSE(report.extrapolated);
  EXPECT_NEAR(result[0], .7, 1e-15);
  state[0] = 1;
  f[0] = .5;
  history = PushMixingHistoryInto(workspace, history, x.AsConst(),
                                  residual.AsConst());
  report = AndersonInto(workspace, history, output, options);
  ASSERT_TRUE(report.extrapolated);
  EXPECT_NEAR(result[0], 2, 3e-14);
  // The fixed-point residual must be evaluated at the new point independently.
  EXPECT_NEAR(.5 * result[0] + 1 - result[0], 0, 3e-14);
}

TEST(Mixing, AndersonRingHistoryAndCoefficientLimitFallback) {
  NDArraySpace<double> space(2);
  MixingOptions options;
  options.history = 2;
  options.damping = .6;
  const auto plan = AndersonWorkspace(space, options);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, space, space, backing.Value().Span());
  MixingHistory history;
  std::array<double, 2> state{}, f{}, result{};
  NDArray<double, 1> x(state, {2}), residual(f, {2}), output(result, {2});
  for (int i = 0; i < 8; ++i) {
    f = {.7 * state[0] + .3 - state[0], .5 * state[1] + 1 - state[1]};
    history = PushMixingHistoryInto(workspace, history, x.AsConst(),
                                    residual.AsConst());
    AndersonInto(workspace, history, output, options);
    state = result;
  }
  EXPECT_NEAR(state[0], 1, 2e-11);
  EXPECT_NEAR(state[1], 2, 2e-11);
  EXPECT_EQ(budget.Stats().allocations, 1);
  options.coefficient_limit = 1e-20;
  auto report = AndersonInto(workspace, history, output, options);
  EXPECT_FALSE(report.extrapolated);
}

TEST(Mixing, AutomaticScopedWorkspaceKeepsHistoryStateExplicit) {
  NDArraySpace<double> space(1);
  MixingOptions options;
  options.history = 2;
  std::array<double, 1> state{0}, error{1}, output{};
  WithAndersonWorkspace(space, options, [&](auto& workspace) {
    MixingHistory history;
    history = PushMixingHistoryInto(workspace, history,
                                    NDArray<const double, 1>(state, {1}),
                                    NDArray<const double, 1>(error, {1}));
    AndersonInto(workspace, history, NDArray<double, 1>(output, {1}), options);
    EXPECT_EQ(history.size, 1);
  });
  EXPECT_EQ(output[0], 1);
}

TEST(Mixing, RealErrorSpaceCanExtrapolateASeparateComplexStateSpace) {
  using C = std::complex<double>;
  NDArraySpace<C> states(2);
  NDArraySpace<double> errors(1);
  MixingOptions options;
  options.history = 2;
  const auto plan = DIISWorkspace(states, errors, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, states, errors, backing.Value().Span());
  MixingHistory history;
  std::array<C, 2> state{{{1, 2}, {2, -1}}}, output{};
  std::array<double, 1> error{1};
  history =
      PushMixingHistoryInto(workspace, history, NDArray<const C, 1>(state, {2}),
                            NDArray<const double, 1>(error, {1}));
  state = {C{3, 0}, C{4, 0}};
  error[0] = -1;
  history =
      PushMixingHistoryInto(workspace, history, NDArray<const C, 1>(state, {2}),
                            NDArray<const double, 1>(error, {1}));
  const auto report =
      DIISInto(workspace, history, NDArray<C, 1>(output, {2}), options);
  ASSERT_TRUE(report.extrapolated);
  EXPECT_NEAR(std::abs(output[0] - C{2, 1}), 0, 3e-14);
  EXPECT_NEAR(std::abs(output[1] - C{3, -.5}), 0, 3e-14);
}

TEST(Mixing, AndersonCoefficientLimitUsesTheUnacceleratedDampedStep) {
  NDArraySpace<double> space(1);
  MixingOptions options;
  options.history = 2;
  options.damping = .7;
  const auto plan = AndersonWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, space, space, backing.Value().Span());
  MixingHistory history;
  std::array<double, 1> state{0}, error{1}, out{};
  auto x = NDArray<double, 1>(state, {1}), f = NDArray<double, 1>(error, {1});
  history = PushMixingHistoryInto(workspace, history, x.AsConst(), f.AsConst());
  state[0] = 1;
  error[0] = .5;
  history = PushMixingHistoryInto(workspace, history, x.AsConst(), f.AsConst());
  options.coefficient_limit = .5;
  const auto report =
      AndersonInto(workspace, history, NDArray<double, 1>(out, {1}), options);
  EXPECT_EQ(report.status, SolverStatus::kStagnation);
  EXPECT_FALSE(report.extrapolated);
  EXPECT_NEAR(out[0], 1.35, 2e-14);
}

TEST(Mixing, NativeSimplexInteriorBoundaryFlatAndFailurePreflight) {
  std::array<double, 3> b{-1., -.5, .5}, weights{-9., -9., -9.};
  std::array<double, 9> q{2., 0., 0., 0., 2., 0., 0., 0., 2.}, scratch{};
  const NDArray<double, 1> linear(b, {3}), c(weights, {3});
  const NDArray<double, 2> quadratic(q, {3, 3});
  auto report =
      NativeSimplexInto(linear.AsConst(), quadratic.AsConst(), c, scratch);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_NEAR(weights[0], .625, 1e-10);
  EXPECT_NEAR(weights[1], .375, 1e-10);
  EXPECT_NEAR(weights[2], 0., 1e-10);
  EXPECT_NEAR(report.value, -.28125, 1e-12);
  EXPECT_LE(report.kkt_gap, 1e-10);
  for (auto& value : b) {
    value += 1e12;
  }
  report = NativeSimplexInto(linear.AsConst(), quadratic.AsConst(), c, scratch);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_NEAR(weights[0], .625, 1e-10);
  EXPECT_NEAR(weights[1], .375, 1e-10);
  EXPECT_EQ(report.value, 1e12 - .28125);
  b = {0., 0., 0.};
  q = {-2., 0., 0., 0., -1., 0., 0., 0., 0.};
  report = NativeSimplexInto(linear.AsConst(), quadratic.AsConst(), c, scratch);
  EXPECT_EQ(weights[0], 1.);
  EXPECT_EQ(report.value, -1.);
  q.fill(0.);
  report = NativeSimplexInto(linear.AsConst(), quadratic.AsConst(), c, scratch);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_EQ(report.value, 0.);
  b = {-.2, -.4, -.8};
  q = {2., 0., 0., 0., 2., 0., 0., 0., 2.};
  report = NativeSimplexInto(linear.AsConst(), quadratic.AsConst(), c, scratch,
                             {1, 1e-12});
  EXPECT_EQ(report.status, SolverStatus::kPartial);
  EXPECT_GT(report.kkt_gap, 1e-12);
  EXPECT_LE(report.value, .2);
  EXPECT_NEAR(weights[0] + weights[1] + weights[2], 1., 1e-14);
  const auto preserved = weights;
  EXPECT_THROW(NativeSimplexInto(linear.AsConst(), quadratic.AsConst(), c,
                                 std::span(scratch).first(8)),
               ArrayError);
  EXPECT_EQ(weights, preserved);
  EXPECT_THROW(
      NativeSimplexInto(linear.AsConst(), quadratic.AsConst(), linear, scratch),
      ArrayError);
  q[0] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(
      NativeSimplexInto(linear.AsConst(), quadratic.AsConst(), c, scratch),
      ArrayError);
  EXPECT_EQ(weights, preserved);
}

TEST(Mixing, NativeSimplexConvexShiftAndNonconvexStationaryTrap) {
  constexpr std::size_t n = 8;
  std::array<double, n> b{}, weights{};
  std::array<double, n * n> q{};
  std::array<double, 3UZ * n> scratch{};
  for (const double coupling : {0., .01}) {
    for (const double shift : {0., -2., 4.}) {
      double expected = 0;
      for (std::size_t i = 0; i < n; ++i) {
        b[i] = 0;
        for (std::size_t j = 0; j < n; ++j) {
          q[i * n + j] =
              shift + (i == j ? 2. : coupling * static_cast<double>(i + j + 1));
          b[i] -=
              q[i * n + j] * 2. * static_cast<double>(j + 1) / (n * (n + 1));
        }
        expected += b[i] * static_cast<double>(i + 1) / (n * (n + 1));
      }
      const auto report = NativeSimplexInto(
          NDArray<const double, 1>(b, {n}), NDArray<const double, 2>(q, {n, n}),
          NDArray<double, 1>(weights, {n}), scratch);
      EXPECT_EQ(report.status, SolverStatus::kConverged);
      EXPECT_LE(report.kkt_gap, 1e-10);
      EXPECT_NEAR(report.value, expected, 1e-12);
      for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(weights[i], 2. * static_cast<double>(i + 1) / (n * (n + 1)),
                    1e-10);
      }
    }
  }
  // Vertex zero satisfies KKT but the opposite edge has a lower minimum.
  const std::array<double, 3> trap_b{};
  const std::array<double, 9> trap_q{0, 2, 2, 2, 0, -2, 2, -2, 0};
  const auto report =
      NativeSimplexInto(NDArray<const double, 1>(trap_b, {3}),
                        NDArray<const double, 2>(trap_q, {3, 3}),
                        NDArray<double, 1>(weights, {3}), scratch);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_NEAR(report.value, -.5, 1e-14);
  EXPECT_EQ(weights[0], 0.);
  EXPECT_NEAR(weights[1], .5, 1e-14);
  EXPECT_NEAR(weights[2], .5, 1e-14);
}

TEST(Mixing, NativeSimplexPreservesNegativeAndPaddedStrides) {
  std::array<double, 6> b{-1, 99, -.6, 99, -.4, 99};
  std::array<double, 12> q{0, 0, 2, 99, 0, 2, 0, 99, 2, 0, 0, 99};
  std::array<double, 6> c{99, 99, 99, 99, 99, 99};
  std::array<double, 9> scratch{};
  NDArray<const double, 1> linear(b, {3}, {-2}, 4);
  NDArray<const double, 2> quadratic(q, {3, 3}, {-4, 1}, 8);
  NDArray<double, 1> output(c, {3}, {-2}, 4);
  const auto report = NativeSimplexInto(linear, quadratic, output, scratch);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_LE(report.kkt_gap, 1e-10);
  EXPECT_NEAR(c[4], .2, 1e-8);
  EXPECT_NEAR(c[2], .3, 1e-8);
  EXPECT_NEAR(c[0], .5, 1e-8);
  EXPECT_EQ(c[1], 99);
  EXPECT_EQ(c[3], 99);
  EXPECT_EQ(c[5], 99);
}

TEST(Mixing, EnergyModelsMatchPhysicalHFAndADIISProxyWithAnalyticGradients) {
  const std::array<double, 3> d{0., 1., 2.};
  const auto f = [](double x) { return 2 * x - .3; };
  const auto energy = [](double x) { return x * x - .3 * x; };
  std::array<double, 3> b{}, c{.2, .5, .3};
  std::array<double, 9> q{}, scratch{};
  NDArray<double, 1> linear(b, {3});
  NDArray<double, 2> quadratic(q, {3, 3});
  const auto cost = [&](auto weights) {
    double value = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      value += weights[i] * b[i];
      for (std::size_t j = 0; j < 3; ++j) {
        value += .5 * weights[i] * q[3 * i + j] * weights[j];
      }
    }
    return value;
  };
  for (auto kind : {DIISKind::kEDIIS, DIISKind::kADIIS}) {
    EnergyDIISModelInto(
        kind, 2, [&](auto i, auto j) { return d[i] * f(d[j]); },
        [&](auto i) { return energy(d[i]); }, linear, quadratic, scratch);
    const auto mixed = .2 * d[0] + .5 * d[1] + .3 * d[2];
    EXPECT_NEAR(cost(c),
                kind == DIISKind::kEDIIS ? energy(mixed)
                                         : 2 * (energy(mixed) - energy(d[2])),
                1e-13);
    for (std::size_t i = 0; i < 3; ++i) {
      auto plus = c, minus = c;
      plus[i] += 1e-6;
      minus[i] -= 1e-6;
      double gradient = b[i];
      for (std::size_t j = 0; j < 3; ++j) {
        gradient += q[3 * i + j] * c[j];
      }
      EXPECT_NEAR((cost(plus) - cost(minus)) / 2e-6, gradient, 2e-9);
    }
  }
}

TEST(Mixing, EnergyDIISReusesComplexHistoryAndRolloverWithoutAllocations) {
  using C = std::complex<double>;
  NDArraySpace<C, double> states(4), errors(4);
  MixingOptions options;
  options.history = 3;
  const auto plan = DIISWorkspace(states, errors, options);
  BudgetAllocator budget(SystemAllocator());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, states, errors, backing.Value().Span());
  MixingHistory history;
  std::array<C, 4> d{}, f{}, result{};
  NDArray<C, 1> density(d, {4}), derivative(f, {4}), output(result, {4});
  for (std::size_t iteration = 0; iteration < 8; ++iteration) {
    const double x = static_cast<double>(iteration) / 7;
    d = {x, C(0, .2 * x), C(0, -.2 * x), 1 - x};
    for (std::size_t i = 0; i < 4; ++i) {
      f[i] = 2. * d[i];
    }
    const auto energy = errors.Dotc(density.AsConst(), density.AsConst());
    history = PushEnergyDIISHistoryInto(workspace, history,
                                        derivative.AsConst(), density.AsConst(),
                                        derivative.AsConst(), energy);
    const auto allocations = budget.Stats().allocations;
    const auto report =
        EnergyDIISInto(workspace, history, output, DIISKind::kEDIIS);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    EXPECT_LE(report.kkt_gap, 2e-10);
    double sum = 0;
    const auto h = options.history;
    const auto weights = workspace.Small().subspan(h * h + h, history.size);
    std::array<C, 4> oracle{};
    for (std::size_t i = 0; i < history.size; ++i) {
      EXPECT_GE(weights[i], 0.);
      sum += weights[i];
      const auto slot = workspace.Position(history, i);
      for (std::size_t j = 0; j < 4; ++j) {
        oracle[j] +=
            weights[i] * states.Column(workspace.StateStorage(), slot).At({j});
      }
    }
    EXPECT_NEAR(sum, 1., 1e-14);
    for (std::size_t j = 0; j < 4; ++j) {
      EXPECT_NEAR(std::abs(result[j] - oracle[j]), 0., 1e-13);
    }
    EXPECT_NEAR(report.value,
                .25 * errors.Dotc(output.AsConst(), output.AsConst()), 2e-12);
  }
  EXPECT_EQ(history.size, 3U);
  const auto expected = result;
  const auto allocations = budget.Stats().allocations;
  for (int failure : {0, 1, 2, 3}) {
    std::size_t calls = 0;
    const auto fallback = EnergyDIISInto(
        workspace, history, output, DIISKind::kEDIIS, SimplexOptions{},
        [&](auto, auto, auto weights, auto) {
          ++calls;
          FillInto(weights,
                   failure == 1   ? std::numeric_limits<double>::quiet_NaN()
                   : failure == 2 ? 1. / static_cast<double>(weights.Size())
                                  : -1.);
          return failure != 3;
        });
    EXPECT_EQ(calls, 1U);
    EXPECT_TRUE(fallback.used_fallback);
    EXPECT_EQ(result, expected);
  }
  const auto accepted = EnergyDIISInto(
      workspace, history, output, DIISKind::kEDIIS, SimplexOptions{},
      [](auto linear, auto quadratic, auto weights, auto settings) {
        std::array<double, 9> scratch{};
        const auto report =
            NativeSimplexInto(linear, quadratic, weights, scratch, settings);
        return report.status == SolverStatus::kConverged;
      });
  EXPECT_FALSE(accepted.used_fallback);
  EXPECT_EQ(result, expected);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  const auto preserved = result;
  EXPECT_THROW(EnergyDIISInto(workspace, history, output, DIISKind::kADIIS,
                              SimplexOptions{},
                              [](auto, auto, auto, auto) -> bool {
                                throw std::runtime_error("optimizer");
                              }),
               std::runtime_error);
  EXPECT_EQ(result, preserved);
  EXPECT_THROW(EnergyDIISInto(workspace, history, output, DIISKind::kCDIIS),
               ArrayError);
  EXPECT_EQ(result, preserved);
  EXPECT_THROW(
      PushEnergyDIISHistoryInto(workspace, history, derivative.AsConst(),
                                density.AsConst(), derivative.AsConst(),
                                std::numeric_limits<double>::infinity()),
      ArrayError);
}

#ifdef AUTOQC_TEST_WEIGHT_LBFGS
TEST(Mixing, OptionalLBFGSWeightBackendsOptimizeOnlyFrozenModels) {
  for (auto backend :
       {WeightLBFGSBackend::kLite, WeightLBFGSBackend::kPlusPlus}) {
    BudgetAllocator budget(SystemAllocator());
    WeightLBFGS optimize(backend, 3, budget.GetAllocator());
    EXPECT_EQ(optimize.ControlledBytes(), 6 * sizeof(double));
    std::array<double, 3> b{-.4, -.6, -1.};
    std::array<double, 9> q{2, 0, 0, 0, 2, 0, 0, 0, 2};
    std::array<double, 3> c{};
    const auto before = budget.Stats().allocations;
    ASSERT_TRUE(optimize(NDArray<const double, 1>(b, {3}),
                         NDArray<const double, 2>(q, {3, 3}),
                         NDArray<double, 1>(c, {3}), SimplexOptions{}));
    EXPECT_NEAR(c[0], .2, 1e-8);
    EXPECT_NEAR(c[1], .3, 1e-8);
    EXPECT_NEAR(c[2], .5, 1e-8);
    EXPECT_GT(optimize.Evaluations(), 1U);
    EXPECT_EQ(budget.Stats().allocations, before);
    const auto saved = c;
    b[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(optimize(NDArray<const double, 1>(b, {3}),
                          NDArray<const double, 2>(q, {3, 3}),
                          NDArray<double, 1>(c, {3}), SimplexOptions{}),
                 ArrayError);
    EXPECT_EQ(c, saved);
    NDArraySpace<double> space(1);
    MixingOptions options;
    options.history = 3;
    const auto plan = DIISWorkspace(space, space, options);
    auto storage = plan.Allocate(budget.GetAllocator());
    ASSERT_TRUE(storage);
    MixingWorkspace work(plan, space, space, storage.Value().Span());
    MixingHistory history;
    for (double x : {-1., .3, 2.}) {
      std::array<double, 1> d{x}, f{2 * x};
      history = PushEnergyDIISHistoryInto(
          work, history, NDArray<const double, 1>(f, {1}),
          NDArray<const double, 1>(d, {1}), NDArray<const double, 1>(f, {1}),
          x * x);
    }
    const auto prepared_allocations = budget.Stats().allocations;
    for (auto kind : {DIISKind::kEDIIS, DIISKind::kADIIS}) {
      std::array<double, 1> output{99};
      const auto report =
          EnergyDIISInto(work, history, NDArray<double, 1>(output, {1}), kind,
                         SimplexOptions{}, optimize);
      EXPECT_NEAR(output[0], 0., 1e-8);
      EXPECT_FALSE(report.used_fallback);
      EXPECT_LE(report.kkt_gap, 1e-10);
      EXPECT_GT(optimize.Evaluations(), 0U);
      EXPECT_EQ(budget.Stats().allocations, prepared_allocations);
    }
  }
}
TEST(Mixing, OptionalLBFGSResolvesVertexWithoutWeightCutoffs) {
  for (auto backend :
       {WeightLBFGSBackend::kLite, WeightLBFGSBackend::kPlusPlus}) {
    WeightLBFGS optimize(backend, 2, SystemAllocator());
    std::array<double, 2> b{0, -0.049723297813415}, c{};
    std::array<double, 4> q{0, -0.0019694432051764466, -0.0019694432051764466,
                            0};
    ASSERT_TRUE(optimize(NDArray<const double, 1>(b, {2}),
                         NDArray<const double, 2>(q, {2, 2}),
                         NDArray<double, 1>(c, {2}), SimplexOptions{}));
    EXPECT_EQ(c[0], 0);
    EXPECT_EQ(c[1], 1);
    // An interior minimum must not be replaced by a more expensive vertex.
    b = {0, 0};
    q = {2, 0, 0, 2};
    ASSERT_TRUE(optimize(NDArray<const double, 1>(b, {2}),
                         NDArray<const double, 2>(q, {2, 2}),
                         NDArray<double, 1>(c, {2}), SimplexOptions{}));
    EXPECT_NEAR(c[0], .5, 1e-10);
    EXPECT_NEAR(c[1], .5, 1e-10);
  }
}

TEST(Mixing, OptionalLBFGSHandlesFacesFlatHistoryAndNonconvexModels) {
  for (auto backend :
       {WeightLBFGSBackend::kLite, WeightLBFGSBackend::kPlusPlus}) {
    for (int model = 0; model < 4; ++model) {
      BudgetAllocator budget(SystemAllocator());
      NDArraySpace<double> space(3);
      MixingOptions options;
      options.history = 3;
      const auto plan = DIISWorkspace(space, space, options);
      auto backing = plan.Allocate(budget.GetAllocator());
      ASSERT_TRUE(backing);
      MixingWorkspace work(plan, space, space, backing.Value().Span());
      WeightLBFGS optimizer(backend, 3, budget.GetAllocator());
      std::array<double, 3> b{0, 0, 4};
      std::array<double, 9> q{2, 0, 0, 0, 2, 0, 0, 0, 2};
      if (model == 1) {
        b = {};
        q.fill(2);
      }
      if (model == 2) {
        b = {};
        q = {-2, 0, 0, 0, -2, 0, 0, 0, -2};
      }
      if (model == 3) {
        b = {-.4, -.6, -1};
      }
      MixingHistory history;
      // d_i=e_i, F_i=Q e_i, E_i=b_i+Q_ii/2 yield b.c+c.Q.c/2
      // on the simplex. Extrapolating state e_i returns the weights themselves.
      for (std::size_t i = 0; i < 3; ++i) {
        std::array<double, 3> d{}, f{};
        d[i] = 1;
        for (std::size_t j = 0; j < 3; ++j) {
          f[j] = q[3 * j + i];
        }
        history = PushEnergyDIISHistoryInto(
            work, history, NDArray<const double, 1>(d, {3}),
            NDArray<const double, 1>(d, {3}), NDArray<const double, 1>(f, {3}),
            b[i] + .5 * q[3 * i + i]);
      }
      std::array<double, 3> c{};
      std::size_t calls = 0;
      auto optimize = [&](auto linear, auto quadratic, auto weights,
                          SimplexOptions controls) {
        ++calls;
        if (model == 3) {
          controls.max_iterations = 1;
        }
        return optimizer(linear, quadratic, weights, controls);
      };
      const auto before = budget.Stats().allocations;
      const auto report =
          EnergyDIISInto(work, history, NDArray<double, 1>(c, {3}),
                         DIISKind::kEDIIS, SimplexOptions{}, optimize);
      EXPECT_EQ(calls, 1U);
      EXPECT_GT(optimizer.Evaluations(), 0U);
      EXPECT_EQ(budget.Stats().allocations, before);
      EXPECT_EQ(report.status, SolverStatus::kConverged);
      EXPECT_LE(report.kkt_gap, 1e-10);
      EXPECT_NEAR(c[0] + c[1] + c[2], 1., 1e-12);
      double value = 0;
      for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_GE(c[i], 0);
        value += b[i] * c[i];
        for (std::size_t j = 0; j < 3; ++j) {
          value += .5 * c[i] * q[3 * i + j] * c[j];
        }
      }
      const std::array expected{.5, 1., -1., -.38};
      EXPECT_NEAR(value, expected[model], 1e-10);
      EXPECT_NEAR(report.value, value, 1e-10);
      if (model == 0) {
        EXPECT_NEAR(c[0], .5, 1e-8);
        EXPECT_NEAR(c[1], .5, 1e-8);
        EXPECT_EQ(c[2], 0);
      }
      if (model == 3) {
        EXPECT_TRUE(report.used_fallback);
      }
      msg::println(
          "weights backend={} model={} evaluations={} status={} fallback={} "
          "value={:.12g}",
          static_cast<int>(backend), model, optimizer.Evaluations(),
          optimizer.BackendStatus(), report.used_fallback, value);
    }
  }
}

TEST(Mixing, OptionalLBFGSRejectsInvalidConfigurationBeforeAllocation) {
  BudgetAllocator budget(SystemAllocator());
  const auto before = budget.Stats().allocations;
  EXPECT_THROW(WeightLBFGS(WeightLBFGSBackend::kLite, 0, budget.GetAllocator()),
               ArrayError);
  // Exercise an unlisted value using the enum's fixed byte representation.
  constexpr auto unsupported =
      std::bit_cast<WeightLBFGSBackend>(std::uint8_t{255});
  EXPECT_THROW(WeightLBFGS(unsupported, 3, budget.GetAllocator()), ArrayError);
  EXPECT_THROW(
      WeightLBFGS(WeightLBFGSBackend::kLite,
                  static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1,
                  budget.GetAllocator()),
      ArrayError);
  EXPECT_EQ(budget.Stats().allocations, before);
}
#endif

}  // namespace autoqc
