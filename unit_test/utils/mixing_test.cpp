#include "utils/mixing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#if defined(AUTOQC_USE_HDF5)
#include "utils/mixing_storage.hpp"
#endif
#ifdef AUTOQC_TEST_WEIGHT_LBFGS
#include "utils/mixing_lbfgs.hpp"
#endif

namespace autoqc {

TEST(Mixing, TallSpinorHistoryUsesRealCoefficients) {
  using C = std::complex<double>;
  constexpr auto n = 65537UZ;
  NDArraySpace<double> states(1);
  NDArraySpace<C, double> errors(n);
  const MixingOptions options{.history = 3, .execution = {}};
  const auto plan = DIISWorkspace(states, errors, options);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  MixingWorkspace workspace(plan, states, errors, backing.Value().Span());
  auto storage = AllocateSolverBuffer<C>(SystemAllocator(), n);
  const NDArray<C, 1> error(storage.Span(), {n});
  FillInto(error, C{});
  constexpr auto max = std::numeric_limits<double>::max();
  error.At({0}) = max;
  EXPECT_TRUE(SolverFiniteNorm(errors, error));
  error.At({n - 1}) = C{0, max};
  EXPECT_FALSE(SolverFiniteNorm(errors, error.AsConst()));
  error.At({0}) = 0.;
  error.At({n - 1}) = C{0, std::numeric_limits<double>::quiet_NaN()};
  EXPECT_FALSE(SolverFiniteNorm(errors, error));
  EXPECT_FALSE(SolverFiniteNorm(
      errors, NDArray<const C, 1>(storage.Span(), {n}, {-1}, n - 1)));
  EXPECT_THROW(SolverFiniteNorm(NDArraySpace<C>(n - 1), error), ArrayError);
  error.At({n - 1}) = 0.;
  std::array<double, 1> state{1.}, result{};
  const NDArray<double, 1> x(state, {1}), out(result, {1});
  MixingHistory history;
  // The first error is purely imaginary, the second purely real.
  error.At({n - 1}) = C{0, 1};
  history =
      PushMixingHistoryInto(workspace, history, x.AsConst(), error.AsConst());
  state.front() = 6.;
  error.At({n - 1}) = 2.;
  history =
      PushMixingHistoryInto(workspace, history, x.AsConst(), error.AsConst());
  const auto report = DIISInto(workspace, history, out, options);
  ASSERT_TRUE(report.extrapolated);
  EXPECT_NEAR(result.front(), 2., 1e-13);
  EXPECT_NEAR(report.fitted_residual, std::sqrt(.8), 1e-13);
  // Wrap the ring. The three remaining errors are orthogonal with
  // squared lengths 4, 1, 1, hence the weights are (1,4,4)/9.
  state.front() = 3.;
  error.At({n - 1}) = 0.;
  error.At({0}) = 1.;
  history =
      PushMixingHistoryInto(workspace, history, x.AsConst(), error.AsConst());
  state.front() = 9.;
  error.At({0}) = 0.;
  error.At({n - 1}) = C{0, 1};
  history =
      PushMixingHistoryInto(workspace, history, x.AsConst(), error.AsConst());
  auto damped = options;
  damped.damping = .5;
  if (damped.execution.blas.SupportsThreads(2)) {
    damped.execution.max_threads = 2;
  }
  const auto wrapped = DIISInto(workspace, history, out, damped);
  ASSERT_TRUE(wrapped.extrapolated);
  EXPECT_NEAR(result.front(), 7.5, 1e-13);
  EXPECT_NEAR(wrapped.fitted_residual, 2. / 3, 1e-13);
  EXPECT_EQ(budget.Stats().allocations, 1);
}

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

#if defined(AUTOQC_USE_HDF5)
TEST(Mixing, DiskHistoryPreservesTheResidentFit) {
  constexpr auto n = 1024UZ;
  const auto allocator = SystemAllocator();
  const NDArraySpace<double> space(n);
  MixingOptions options;
  options.history = 6;
  options.damping = .85;
  const auto full = DIISWorkspace(space, space, options);
  const auto partial =
      decltype(full)::Prepare(space, space, options.history, kMaxAllocation, 2);
  const auto capacity =
      partial.Bytes() + n * sizeof(double) + 4096 + sizeof(ScratchPath);
  const auto minimum =
      DiskDIISWorkspace<double, NDArraySpace<double>>::MinimumBytes(space,
                                                                    full);
  EXPECT_LT(minimum, capacity);
  BudgetAllocator budget(allocator, capacity);
  auto memory = full.Allocate(allocator);
  ASSERT_TRUE(bool(memory));
  MixingWorkspace resident(full, space, space, memory.Value().Span());
  std::array<double, n> states{}, errors{}, result{}, expected{};
  const NDArray<double, 1> state(states, {n}), error(errors, {n}),
      actual(result, {n}), comparison(expected, {n});

  Runtime runtime(false);
  ExecutionContext context(runtime, {1, ExecutionMode::kSerial});
  {
    ScratchSession scratch(context, allocator, AUTOQC_TEST_TMP_DIR, "mixing",
                           "diis",
                           {.scope = StorageScope::kRankLocal, .max_files = 1});
    EXPECT_THROW((void)WithDiskDIISWorkspace<double>(
                     space, options, scratch, "diis", budget.GetAllocator(),
                     minimum - 1, [](auto&) {}),
                 ArrayError);
    EXPECT_EQ(scratch.Stats().created_files, 0U);
    const auto stats = WithDiskDIISWorkspace<double>(
        space, options, scratch, "diis", budget.GetAllocator(), capacity,
        [&](auto& disk) {
          MixingHistory a, b;
          for (std::size_t step = 1; step <= 15; ++step) {
            for (std::size_t i = 0; i < n; ++i) {
              const auto x = as<double>((i + 1) * step);
              states[i] = std::sin(.0013 * x);
              errors[i] = std::cos(.0017 * x);
            }
            a = PushMixingHistoryInto(resident, a, state.AsConst(),
                                      error.AsConst());
            space.Copy(state.AsConst(), disk.Candidate());
            const auto [slot, updated] = AdvanceMixingHistory(disk, b);
            for (std::size_t begin = 0; begin < n; begin += 137) {
              disk.StoreErrorBlock(
                  slot, begin,
                  std::span(errors).subspan(begin, std::min(n - begin, 137UZ)));
            }
            EXPECT_THROW(
                disk.StoreErrorBlock(slot, n, std::span(errors).first(1)),
                ArrayError);
            disk.StoreStagedState(slot);
            b = updated;
            const auto first = DIISInto(resident, a, comparison, options);
            const auto second = DIISInto(disk, b, actual, options);
            EXPECT_EQ(first.status, second.status);
            EXPECT_EQ(first.extrapolated, second.extrapolated);
            EXPECT_TRUE(
                std::equal(result.begin(), result.end(), expected.begin()));
          }
        });
    EXPECT_EQ(stats.resident_bytes, 4 * n * sizeof(double));
    EXPECT_GT(stats.written_bytes, 0U);
    EXPECT_GT(stats.read_bytes, 0U);
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
    EXPECT_EQ(scratch.Stats().created_files, scratch.Stats().deleted_files);
    scratch.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
}
template <class T>
static void CheckBlockedDIIS() {
  constexpr auto n = 1027UZ;
  const auto allocator = SystemAllocator();
  using Space = NDArraySpace<T, double>;
  const Space space(n);
  MixingOptions options;
  options.history = 6;
  options.damping = .85;
  const auto full = DIISWorkspace(space, space, options);
  using Disk = DiskDIISWorkspace<T, Space, true>;
  const auto minimum = Disk::MinimumBytes(space, full);
  EXPECT_LT(minimum, full.Bytes() / 2);
  const auto limit = minimum + 2 * n * sizeof(T) + 4 * kDefaultAlignment;
  BudgetAllocator budget(allocator, limit);
  auto memory = full.Allocate(allocator);
  ASSERT_TRUE(bool(memory));
  MixingWorkspace resident(full, space, space, memory.Value().Span());
  std::array<T, n> states{}, errors{}, result{}, expected{};
  const NDArray<T, 1> state(states, {n}), error(errors, {n}),
      actual(result, {n}), comparison(expected, {n});
  const auto from_parts = [](double r, double i) {
    if constexpr (std::is_arithmetic_v<T>) {
      (void)i;
      return r;
    } else {
      return T(r, i);
    }
  };
  Runtime runtime(false);
  ExecutionContext context(runtime, {1, ExecutionMode::kSerial});
  {
    ScratchSession scratch(context, allocator, AUTOQC_TEST_TMP_DIR, "mixing",
                           "blocked",
                           {.scope = StorageScope::kRankLocal, .max_files = 1});
    EXPECT_THROW(((void)WithDiskDIISWorkspace<T, true>(
                     space, options, scratch, "blocked", budget.GetAllocator(),
                     minimum - 1, [](auto&) {})),
                 ArrayError);
    EXPECT_EQ(scratch.Stats().created_files, 0U);
    const auto stats = WithDiskDIISWorkspace<T, true>(
        space, options, scratch, "blocked", budget.GetAllocator(), limit,
        [&](auto& disk) {
          MixingHistory a, b;
          for (std::size_t step = 1; step <= 16; ++step) {
            const auto error_step = (step + 1) / 2;
            for (std::size_t i = 0; i < n; ++i) {
              const auto x = as<double>((i + 1) * step);
              const auto e = as<double>((i + 1) * error_step);
              states[i] = from_parts(std::sin(.0013 * x), std::cos(.0015 * x));
              errors[i] = from_parts(std::cos(.0017 * e), std::sin(.0011 * e));
            }
            a = PushMixingHistoryInto(resident, a, state.AsConst(),
                                      error.AsConst());
            b = PushMixingHistoryInto(disk, b, state.AsConst(),
                                      error.AsConst());
            const auto first = DIISInto(resident, a, comparison, options);
            const auto second = DIISInto(disk, b, actual, options);
            EXPECT_EQ(first.status, second.status) << step;
            EXPECT_EQ(first.rank, second.rank) << step;
            EXPECT_EQ(first.extrapolated, second.extrapolated) << step;
            if (std::isnan(first.fitted_residual)) {
              EXPECT_TRUE(std::isnan(second.fitted_residual));
            } else {
              EXPECT_NEAR(first.fitted_residual, second.fitted_residual, 1e-10);
            }
            for (std::size_t i = 0; i < n; ++i) {
              EXPECT_NEAR(std::abs(result[i] - expected[i]), 0., 1e-10) << step;
            }
          }
        });
    EXPECT_EQ(stats.resident_bytes, 2 * n * sizeof(T));
    EXPECT_GT(stats.written_bytes, 0U);
    EXPECT_GT(stats.read_bytes, 0U);
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
    EXPECT_EQ(scratch.Stats().created_files, scratch.Stats().deleted_files);
    scratch.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(Mixing, BlockedDIISPreservesTheResidentFit) {
  CheckBlockedDIIS<double>();
  CheckBlockedDIIS<std::complex<double>>();
}
#endif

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

#endif

}  // namespace autoqc
