#include "utils/mixing.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>

#include <gtest/gtest.h>

#include "utils/ndarray.hpp"

namespace autoqc {

TEST(Mixing, DiisIndependentStateErrorShapesAndCopiedBoundedHistory) {
  NDArraySpace<double> states(3), errors(2);
  MixingOptions options;
  options.history = 3;
  const auto plan = DiisWorkspace(states, errors, options);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, states, errors, backing.Value().Span());
  MixingHistory history;
  std::array<double, 3> state{1, 2, 3}, result{};
  std::array<double, 2> error{1, 0};
  NDArray<double, 1> x(state, {3}), e(error, {2}), output(result, {3});
  history = PushMixingHistoryInto(workspace, history, x.AsConst(), e.AsConst());
  auto report = DiisInto(workspace, history, output, options);
  EXPECT_FALSE(report.extrapolated);
  EXPECT_EQ(result, state);
  state = {3, 4, 5};
  error = {0, 1};
  history = PushMixingHistoryInto(workspace, history, x.AsConst(), e.AsConst());
  report = DiisInto(workspace, history, output, options);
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
  report = DiisInto(workspace, history, output, options);
  EXPECT_FALSE(report.extrapolated);
  EXPECT_EQ(result, state);
  EXPECT_EQ(budget.Stats().allocations, 1);
  EXPECT_THROW(DiisWorkspace(states, errors, options, plan.Bytes() - 1),
               ArrayError);
}

TEST(Mixing, DependentDifferenceColumnsRetainTheOriginalLeastSquaresProblem) {
  NDArraySpace<double> states(1), errors(2);
  MixingOptions options;
  options.history = 3;
  const auto plan = DiisWorkspace(states, errors, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, states, errors, backing.Value().Span());
  MixingHistory history;
  std::array<double, 1> state{}, result{};
  std::array<double, 2> error{};
  NDArray<double, 1> x(state, {1}), e(error, {2}), output(result, {1});
  for (int i = 1; i <= 3; ++i) {
    state[0] = double(i);
    error = {double(i), 2. * double(i)};
    history =
        PushMixingHistoryInto(workspace, history, x.AsConst(), e.AsConst());
  }
  const auto report = DiisInto(workspace, history, output, options);
  ASSERT_TRUE(report.extrapolated);
  EXPECT_EQ(report.rank, 1);
  EXPECT_NEAR(report.fitted_residual, 0, 3e-14);
  EXPECT_NEAR(result[0], 0, 3e-14);
}

template <class Coefficient>
void CheckMixingCoefficientField() {
  using C = std::complex<double>;
  NDArraySpace<C, Coefficient> space(1);
  MixingOptions options;
  options.history = 2;
  const auto plan = DiisWorkspace<Coefficient>(space, space, options);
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
  const auto report = DiisInto(workspace, history, output, options);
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
  const auto plan = DiisWorkspace(states, errors, options);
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
      DiisInto(workspace, history, NDArray<C, 1>(output, {2}), options);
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

}  // namespace autoqc
