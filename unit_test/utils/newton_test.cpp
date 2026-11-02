#include "utils/newton.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

#include <gtest/gtest.h>

#include "solver_test.hpp"
#include "utils/allocator.hpp"
#include "utils/eigensolver.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

template <class T>
void CheckCoiterativeAH() {
  constexpr bool kComplex = !std::same_as<T, double>;
  constexpr std::size_t kStorage = kComplex ? 1 : 2;
  NDArraySpace<T, double> space(kStorage);
  const auto plan = CoiterativeAHWorkspace(space, 2);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace work(plan, space, backing.Value().Span());
  CoiterativeAHSubspace subspace(space, work, 2);
  std::array<T, kStorage> seed{}, g{}, p{}, hp{}, residual{};
  const auto view = [](auto& values) {
    return NDArray<T, 1>(values, {kStorage});
  };
  const auto assign = [](auto& values, double x, double y) {
    if constexpr (kComplex) {
      values[0] = T(x, y);
    } else {
      values[0] = x;
      values[1] = y;
    }
  };
  const auto read = [](auto values, std::size_t i) {
    if constexpr (kComplex) {
      return i == 0 ? values[0].real() : values[0].imag();
    } else {
      return values[i];
    }
  };
  std::size_t calls = 0;
  const auto hessian = [&](auto x, auto y) {
    ++calls;
    if constexpr (kComplex) {
      // Real-linear, not complex-linear: both tangent directions are needed.
      y.At({0}) = T(2 * x.At({0}).real(), 4 * x.At({0}).imag());
    } else {
      y.At({0}) = 2 * x.At({0});
      y.At({1}) = 4 * x.At({1});
    }
  };
  assign(seed, 1, 0);
  EXPECT_EQ(subspace.Expand(view(seed), hessian).rank, 1U);
  EXPECT_EQ(subspace.Expand(view(seed), hessian).rank, 0U);
  assign(g, .3, -.7);
  const auto partial =
      subspace.Step(view(g), view(p), view(hp), view(residual));
  ASSERT_TRUE(partial.output_valid);
  EXPECT_GT(partial.equation_residual, .6);
  assign(seed, 0, 1);
  EXPECT_THROW(subspace.Expand(view(seed), [](auto, auto) { throw 42; }), int);
  EXPECT_EQ(subspace.Columns(), 1U);
  EXPECT_EQ(subspace.Expand(view(seed), hessian).rank, 1U);
  EXPECT_EQ(calls, 2U);
  const auto allocations = budget.Stats().allocations;
  for (const auto gradient :
       {std::array{.3, -.7}, std::array{-1.2, .1}, std::array{0., 0.}}) {
    assign(g, gradient[0], gradient[1]);
    const auto report =
        subspace.Step(view(g), view(p), view(hp), view(residual));
    ASSERT_TRUE(report.output_valid);
    // Independent secular equation for diag(2,4), no eigensolver oracle.
    double lo = -10, hi = 0;
    for (int iteration = 0; iteration < 100; ++iteration) {
      const double x = .5 * (lo + hi);
      const double f = x + gradient[0] * gradient[0] / (2 - x) +
                       gradient[1] * gradient[1] / (4 - x);
      if (f < 0) {
        lo = x;
      } else {
        hi = x;
      }
    }
    const double eigenvalue = .5 * (lo + hi);
    EXPECT_NEAR(report.eigenvalue, eigenvalue, 1e-12);
    EXPECT_LT(report.equation_residual, 1e-12);
    for (std::size_t i = 0; i < 2; ++i) {
      const double diagonal = 2 + 2 * static_cast<double>(i);
      EXPECT_NEAR(read(p, i), -gradient[i] / (diagonal - eigenvalue), 1e-12);
      EXPECT_NEAR(read(hp, i), diagonal * read(p, i), 1e-12);
    }
  }
  EXPECT_EQ(calls, 2U);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_THROW(subspace.Step(view(g), view(p), view(p), view(residual)),
               ArrayError);
  EXPECT_THROW(subspace.Expand(view(seed), hessian), ArrayError);
  subspace.Reset();
  EXPECT_EQ(subspace.Columns(), 0U);
  const auto saved = p;
  EXPECT_FALSE(
      subspace.Step(view(g), view(p), view(hp), view(residual)).output_valid);
  EXPECT_EQ(p, saved);
  EXPECT_THROW(CoiterativeAHWorkspace(space, 2, plan.Bytes() - 1), ArrayError);
}

TEST(Newton, CoiterativeAHUpdatesGradientWithoutReapplyingHessian) {
  CheckCoiterativeAH<double>();
  CheckCoiterativeAH<std::complex<double>>();
}

TEST(Newton, CoiterativeAHRejectsInvalidImagesAndPreservesOutputs) {
  NDArraySpace<double, double> space(2);
  const auto plan = CoiterativeAHWorkspace(space, 2);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace work(plan, space, backing.Value().Span());
  CoiterativeAHSubspace subspace(space, work, 2);
  std::array<double, 2> q{1, 0}, g{.2, .3}, p{7, 7}, hp{8, 8}, r{9, 9};
  const auto view = [](auto& x) { return NDArray<double, 1>(x, {2}); };
  const auto bad = subspace.Expand(view(q), [](auto, auto y) {
    FillInto(y, std::numeric_limits<double>::quiet_NaN());
  });
  EXPECT_EQ(bad.status, SolverStatus::kNonfinite);
  EXPECT_EQ(subspace.Columns(), 0U);
  const auto failed =
      subspace.Expand(view(q), [](auto, auto) { return false; });
  EXPECT_EQ(failed.status, SolverStatus::kOperatorFailure);
  EXPECT_EQ(subspace.Columns(), 0U);
  const auto hessian = [](auto x, auto y) {
    y.At({0}) = x.At({0}) + 2 * x.At({1});
    y.At({1}) = x.At({1});
  };
  ASSERT_EQ(subspace.Expand(view(q), hessian).rank, 1U);
  q = {0, 1};
  ASSERT_EQ(subspace.Expand(view(q), hessian).rank, 1U);
  const auto result = subspace.Step(view(g), view(p), view(hp), view(r));
  EXPECT_EQ(result.status, SolverStatus::kInvalidAssumption);
  EXPECT_FALSE(result.output_valid);
  EXPECT_EQ(p, (std::array{7., 7.}));
  EXPECT_EQ(hp, (std::array{8., 8.}));
  EXPECT_EQ(r, (std::array{9., 9.}));
  g[0] = std::numeric_limits<double>::infinity();
  EXPECT_EQ(subspace.Step(view(g), view(p), view(hp), view(r)).status,
            SolverStatus::kNonfinite);
  subspace.Reset();
  q = {1, 0};
  ASSERT_EQ(
      subspace.Expand(view(q), [](auto x, auto y) { CopyInto(x, y, -1.); })
          .rank,
      1U);
  g = {0, 0};
  EXPECT_EQ(subspace.Step(view(g), view(p), view(hp), view(r)).status,
            SolverStatus::kBreakdown);
  EXPECT_EQ(p, (std::array{7., 7.}));
}

// Explicit matrices are an independent oracle for the vector recurrence.
template <class T>
void CheckBFGSInverse() {
  constexpr bool kComplex = !std::is_same_v<T, double>;
  constexpr std::size_t kN = 6, kStorage = kComplex ? 3 : 6, kHistory = 3;
  NDArraySpace<T, double> space(kStorage);
  const auto plan = BFGSWorkspace(space, kHistory);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  BFGSHistory history;
  std::array<std::array<double, kN>, 9> steps{}, changes{};
  std::array<double, kN * kN> initial{}, inverse{};
  for (std::size_t i = 0; i < kN; ++i) {
    initial[i * kN + i] = .3 + .1 * static_cast<double>(i);
  }
  initial[1] = initial[kN] = .07;
  const auto read = [](auto x, std::size_t i) {
    if constexpr (kComplex) {
      const auto value =
          x.Read(static_cast<std::ptrdiff_t>(i / 2) * x.strides()[0]);
      return i % 2 ? value.imag() : value.real();
    } else {
      return x.Read(static_cast<std::ptrdiff_t>(i) * x.strides()[0]);
    }
  };
  const auto put = [](const auto& values, auto x) {
    for (std::size_t i = 0; i < kStorage; ++i) {
      if constexpr (kComplex) {
        x.At({i}) = T(values[2 * i], values[2 * i + 1]);
      } else {
        x.At({i}) = values[i];
      }
    }
  };
  const auto h0 = [&](auto x, auto y) {
    std::array<double, kN> result{};
    for (std::size_t i = 0; i < kN; ++i) {
      for (std::size_t j = 0; j < kN; ++j) {
        result[i] += initial[i * kN + j] * read(x, j);
      }
    }
    put(result, y);
  };
  std::array<T, kStorage> sb{}, yb{}, gb{}, out{};
  NDArray<T, 1> s(sb, {kStorage}), y(yb, {kStorage});
  NDArray<T, 1> output(out, {kStorage}, {-1}, kStorage - 1);
  for (std::size_t i = 0; i < kStorage; ++i) {
    gb[i] = T(.2 + static_cast<double>(i));
    if constexpr (kComplex) {
      gb[i] += T(0, .7 - static_cast<double>(i));
    }
  }
  const NDArray<const T, 1> gradient(gb, {kStorage}, {-1}, kStorage - 1,
                                     kComplex);
  for (std::size_t iteration = 0; iteration < steps.size(); ++iteration) {
    auto& step = steps[iteration];
    auto& change = changes[iteration];
    for (std::size_t i = 0; i < kN; ++i) {
      step[i] = std::sin(static_cast<double>((iteration + 1) * (i + 2)));
    }
    for (std::size_t i = 0; i < kN; ++i) {
      for (std::size_t j = 0; j < kN; ++j) {
        change[i] += (i == j ? 2 + static_cast<double>(i) : .15) * step[j];
      }
    }
    put(step, s);
    put(change, y);
    const auto update = PushBFGSHistoryInto(space, workspace, history, s, y);
    ASSERT_TRUE(update.accepted);
    history = update.history;
    inverse = initial;
    const auto first = iteration + 1 > kHistory ? iteration + 1 - kHistory : 0;
    for (std::size_t p = first; p <= iteration; ++p) {
      double sy = 0;
      for (std::size_t i = 0; i < kN; ++i) {
        sy += steps[p][i] * changes[p][i];
      }
      std::array<double, kN * kN> v{}, vh{}, next{};
      for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kN; ++j) {
          v[i * kN + j] = (i == j ? 1. : 0.) - steps[p][i] * changes[p][j] / sy;
        }
      }
      for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kN; ++j) {
          for (std::size_t k = 0; k < kN; ++k) {
            vh[i * kN + j] += v[i * kN + k] * inverse[k * kN + j];
          }
        }
      }
      for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kN; ++j) {
          next[i * kN + j] = steps[p][i] * steps[p][j] / sy;
          for (std::size_t k = 0; k < kN; ++k) {
            next[i * kN + j] += vh[i * kN + k] * v[j * kN + k];
          }
        }
      }
      inverse = next;
    }
    const auto report =
        BFGSDirectionInto(space, workspace, history, h0, gradient, output);
    ASSERT_TRUE(report.output_valid);
    EXPECT_LT(report.directional_derivative, 0);
    for (std::size_t i = 0; i < kN; ++i) {
      double expected = 0;
      for (std::size_t j = 0; j < kN; ++j) {
        expected -= inverse[i * kN + j] * read(gradient, j);
      }
      EXPECT_NEAR(read(output, i), expected, 2e-13);
    }
    const auto secant =
        BFGSDirectionInto(space, workspace, history, h0, y, output);
    ASSERT_TRUE(secant.output_valid);
    for (std::size_t i = 0; i < kN; ++i) {
      EXPECT_NEAR(read(output, i), -step[i], 2e-13);
    }
  }
  EXPECT_EQ(history.size, kHistory);
  EXPECT_EQ(budget.Stats().allocations, 1);
  EXPECT_THROW(BFGSWorkspace(space, kHistory, plan.Bytes() - 1), ArrayError);
}

TEST(Newton, BFGSBoundedHistoryMatchesIndependentDenseInverse) {
  CheckBFGSInverse<double>();
  CheckBFGSInverse<std::complex<double>>();
}

TEST(Newton, BFGSRejectsInvalidCurvatureAndPreservesHistoryAndOutput) {
  NDArraySpace<double> space(2);
  const auto plan = BFGSWorkspace(space, 2);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  std::array<double, 2> sb{1, 0}, yb{2, 1}, gb{1, 2}, result{42, 43};
  NDArray<double, 1> s(sb, {2}), y(yb, {2}), g(gb, {2}), output(result, {2});
  auto history = PushBFGSHistoryInto(space, workspace, {}, s, y).history;
  auto identity = [&](auto x, auto z) { space.Copy(x, z); };
  const auto good =
      BFGSDirectionInto(space, workspace, history, identity, g, output);
  ASSERT_TRUE(good.output_valid);
  const auto expected = result;
  for (double bad : {0., -1., std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::denorm_min()}) {
    yb = {bad, 0};
    const auto rejected = PushBFGSHistoryInto(space, workspace, history, s, y);
    EXPECT_FALSE(rejected.accepted);
    EXPECT_EQ(rejected.history.size, history.size);
    EXPECT_EQ(rejected.history.first, history.first);
    EXPECT_TRUE(
        BFGSDirectionInto(space, workspace, history, identity, g, output)
            .output_valid);
    EXPECT_EQ(result, expected);
  }
  yb = {1e-12, 1};
  EXPECT_FALSE(PushBFGSHistoryInto(space, workspace, history, s, y).accepted);
  auto false_action = [](auto, auto) { return false; };
  auto negative = [&](auto x, auto z) {
    space.Copy(x, z);
    space.Scale(-1, z);
  };
  const auto failed =
      BFGSDirectionInto(space, workspace, history, false_action, g, output);
  EXPECT_EQ(failed.status, SolverStatus::kPreconditionerFailure);
  EXPECT_FALSE(failed.output_valid);
  EXPECT_EQ(result, expected);
  auto throwing_action = [](auto, auto) -> bool {
    throw ArrayError(ArrayErrorCode::kBackend);
  };
  auto nonfinite_action = [&](auto, auto z) {
    space.Fill(z, std::numeric_limits<double>::infinity());
  };
  EXPECT_EQ(
      BFGSDirectionInto(space, workspace, history, throwing_action, g, output)
          .status,
      SolverStatus::kPreconditionerFailure);
  EXPECT_EQ(BFGSDirectionInto(space, workspace, {}, nonfinite_action, g, output)
                .status,
            SolverStatus::kNonfinite);
  EXPECT_EQ(result, expected);
  EXPECT_EQ(BFGSDirectionInto(space, workspace, {}, negative, g, output).status,
            SolverStatus::kInvalidAssumption);
  EXPECT_EQ(result, expected);
  EXPECT_THROW(BFGSDirectionInto(space, workspace, history, identity, g, g),
               ArrayError);
  EXPECT_THROW(BFGSDirectionInto(space, workspace, {3, 0}, identity, g, output),
               ArrayError);
  EXPECT_THROW(BFGSDirectionInto(space, workspace, {0, 2}, identity, g, output),
               ArrayError);
  NDArray<double, 1> wrong(gb, {1});
  EXPECT_THROW(
      BFGSDirectionInto(space, workspace, history, identity, wrong, output),
      ArrayError);
  EXPECT_THROW(PushBFGSHistoryInto(space, workspace, history, s, y, -1),
               ArrayError);
  const auto wrong_plan =
      SolverWorkspacePlan<decltype(space)>::Prepare(space, 2, 0);
  auto wrong_backing = wrong_plan.Allocate(SystemAllocator());
  ASSERT_TRUE(wrong_backing);
  SolverWorkspace wrong_workspace(wrong_plan, space,
                                  wrong_backing.Value().Span());
  EXPECT_THROW(
      BFGSDirectionInto(space, wrong_workspace, {}, identity, g, output),
      ArrayError);
  const auto internal = space.Column(workspace.Vectors(), 0);
  EXPECT_THROW(PushBFGSHistoryInto(space, workspace, history, internal, y),
               ArrayError);
  gb[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(
      BFGSDirectionInto(space, workspace, history, identity, g, output).status,
      SolverStatus::kNonfinite);
  EXPECT_EQ(result, expected);
  gb = {0, 0};
  EXPECT_TRUE(
      BFGSDirectionInto(space, workspace, history, false_action, g, output)
          .output_valid);
  EXPECT_EQ(result, (std::array<double, 2>{0, 0}));
  EXPECT_THROW(BFGSWorkspace(space, 0), ArrayError);
  EXPECT_THROW(BFGSWorkspace(space, std::numeric_limits<std::size_t>::max()),
               ArrayError);
}

TEST(Newton, BFGSEmptySpaceDoesNotInvokeInverse) {
  NDArraySpace<double> space(0);
  const auto plan = BFGSWorkspace(space, 1);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  NDArray<double, 1> empty(std::span<double>{}, {0});
  auto never = [](auto, auto) {
    ADD_FAILURE();
    return false;
  };
  EXPECT_FALSE(
      PushBFGSHistoryInto(space, workspace, {}, empty, empty).accepted);
  EXPECT_TRUE(BFGSDirectionInto(space, workspace, {}, never, empty, empty)
                  .output_valid);
}

TEST(Newton, BFGSUsesOpaqueSpaceAndSeparateWorkspaces) {
  SolverSegmentSpace space(4);
  const auto plan = BFGSWorkspace(space, 2);
  auto backing = plan.Allocate(SystemAllocator());
  auto other_backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  ASSERT_TRUE(other_backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  SolverWorkspace other(plan, space, other_backing.Value().Span());
  std::array<double, 4> sb{1, 2, 3, 4}, yb{2, 4, 6, 8}, out{}, other_out{};
  const auto view = [](auto& values) {
    return SolverSegmentVector<double>{
        {std::span(values).first(2), std::span(values).last(2)}};
  };
  auto identity = [&](auto x, auto z) { space.Copy(x, z); };
  const auto updated =
      PushBFGSHistoryInto(space, workspace, {}, view(sb), view(yb));
  ASSERT_TRUE(updated.accepted);
  EXPECT_TRUE(BFGSDirectionInto(space, workspace, updated.history, identity,
                                view(yb), view(out))
                  .output_valid);
  EXPECT_TRUE(
      BFGSDirectionInto(space, other, {}, identity, view(yb), view(other_out))
          .output_valid);
  for (std::size_t i = 0; i < sb.size(); ++i) {
    EXPECT_NEAR(out[i], -sb[i], 1e-14);
    EXPECT_EQ(other_out[i], -yb[i]);
  }
}

template <std::size_t n>
void CheckTrustRegionCase(const std::array<double, n>& d,
                          const std::array<double, n>& gradient, double radius,
                          const std::array<double, n>& expected, double shift,
                          bool hard_case = false) {
  std::array<double, n> output{}, scratch{};
  const auto report =
      TrustRegionSpectralStepInto(d, gradient, radius, output, scratch);
  ASSERT_TRUE(report.output_valid) << int(report.status);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_EQ(report.hard_case, hard_case);
  double norm = 0, residual = 0, model = 0;
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_NEAR(output[i] / std::max(1., radius),
                expected[i] / std::max(1., radius), 2e-10);
    norm = std::hypot(norm, output[i]);
    residual =
        std::hypot(residual, (d[i] + report.shift) * output[i] + gradient[i]);
    model += gradient[i] * output[i] + .5 * (d[i] * output[i]) * output[i];
  }
  EXPECT_LE(norm / radius, 1 + 1e-14);
  EXPECT_NEAR(report.norm, norm, 1e-13 * radius);
  EXPECT_NEAR(report.shift / (shift == 0 ? 1 : shift), shift == 0 ? 0 : 1,
              2e-9);
  EXPECT_DOUBLE_EQ(report.predicted_reduction, -model);
  EXPECT_GE(report.predicted_reduction, 0);
  EXPECT_NEAR(report.stationarity_residual, residual,
              1e-12 * std::max(1., std::abs(shift) * radius));
}

TEST(Newton, SpectralTrustRegionHandlesInteriorBoundaryAndHardCases) {
  CheckTrustRegionCase<2>({2, 4}, {-2, -4}, 2, {1, 1}, 0);
  CheckTrustRegionCase<2>({2, 4}, {-1.5, -2.8}, .5, {.3, .4}, 3);
  CheckTrustRegionCase<2>({-2, 3}, {-.6, -4.8}, 1, {.6, .8}, 3);
  CheckTrustRegionCase<2>({-2, 3}, {0, -1}, 1, {std::sqrt(.96), .2}, 2, true);
  CheckTrustRegionCase<3>({-2, -2, 1}, {0, 0, 0}, 2, {2, 0, 0}, 2, true);
  CheckTrustRegionCase<2>({0, 2}, {0, -2}, 2, {0, 1}, 0);
  CheckTrustRegionCase<2>({0, 2}, {0, 0}, 2, {0, 0}, 0);
  CheckTrustRegionCase<1>({0}, {1e-13}, 1e10, {-1e10}, 1e-23);
  CheckTrustRegionCase<1>({1e-200}, {1e-200}, .5, {-.5}, 1e-200);
  CheckTrustRegionCase<1>({1e200}, {1e200}, .5, {-.5}, 1e200);
  CheckTrustRegionCase<1>({-1e-300}, {0}, 1, {1}, 1e-300, true);
  CheckTrustRegionCase<3>({-2, -2, 3}, {-3e-14, -4e-14, -1}, 1,
                          {.6 * std::sqrt(.96), .8 * std::sqrt(.96), .2}, 2,
                          true);
  std::array<double, 3> z{}, work{};
  const std::array<double, 3> d{-2, -2, 3}, g{-3e-14, -4e-14, -1};
  EXPECT_GT(TrustRegionSpectralStepInto(d, g, 1, z, work).predicted_reduction,
            1.1);
  const auto empty = TrustRegionSpectralStepInto({}, {}, 1, {}, {});
  EXPECT_TRUE(empty.output_valid);
  EXPECT_EQ(empty.norm, 0);
}

TEST(Newton, SpectralTrustRegionValidatesAndPreservesOutputOnFailure) {
  BudgetAllocator budget(SystemAllocator(), 2 * sizeof(double));
  auto work = AllocateSolverBuffer<double>(budget.GetAllocator(), 2);
  std::array<double, 2> d{1, 3}, g{1, 2}, output{17, 19};
  const auto saved = output;
  TrustRegionOptions options;
  const auto run = [&](double radius = .3) {
    return TrustRegionSpectralStepInto(d, g, radius, output, work.Span(),
                                       options);
  };
  const auto allocations = budget.Stats().allocations;
  for (double bad : {0., -1., std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_THROW(run(bad), ArrayError);
    EXPECT_EQ(output, saved);
  }
  EXPECT_THROW(
      TrustRegionSpectralStepInto(d, g, 1, output, work.Span().first(1)),
      ArrayError);
  EXPECT_THROW(TrustRegionSpectralStepInto(d, g, 1, d, work.Span()),
               ArrayError);
  EXPECT_THROW(TrustRegionSpectralStepInto(d, g, 1, output, output),
               ArrayError);
  EXPECT_THROW(TrustRegionSpectralStepInto(d, std::span(g).first(1), 1, output,
                                           work.Span()),
               ArrayError);
  d = {3, 1};
  EXPECT_THROW(run(), ArrayError);
  d = {1, 3};
  g[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(run(), ArrayError);
  g[0] = 1;
  options.radius_relative = 0;
  EXPECT_THROW(run(), ArrayError);
  options.radius_relative = 1e-10;
  options.max_iterations = 0;
  EXPECT_EQ(run().status, SolverStatus::kIterationLimit);
  EXPECT_EQ(output, saved);
  options.max_iterations = 128;
  d = {-std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
  EXPECT_EQ(run().status, SolverStatus::kNonfinite);
  EXPECT_EQ(output, saved);
  d = {1, 3};
  options.radius_relative = .2;
  options.tolerance = {1e-12, 1e-12};
  for (int repeat = 0; repeat < 3; ++repeat) {
    ASSERT_TRUE(run().output_valid);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    EXPECT_EQ(budget.Stats().live_bytes, 2 * sizeof(double));
  }
}

#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
template <class T>
void CheckTrustDirection() {
  constexpr bool kComplex = !std::same_as<T, double>;
  constexpr std::size_t kN = 8, kStorage = kComplex ? kN / 2 : kN;
  NDArraySpace<T, double> space(kStorage);
  const auto read = [](auto x, std::size_t i) {
    if constexpr (kComplex) {
      return i < kStorage ? std::real(x.At({i}))
                          : std::imag(x.At({i - kStorage}));
    } else {
      return x.At({i});
    }
  };
  const auto put = [](auto x, std::size_t i, double value) {
    if constexpr (kComplex) {
      auto& entry = x.At({i % kStorage});
      if (i < kStorage) {
        entry.real(value);
      } else {
        entry.imag(value);
      }
    } else {
      x.At({i}) = value;
    }
  };
  // Known eigenbasis Q=I-2 vv^T/(v^T v); H includes real/imag coupling.
  std::array<double, kN * kN> h{}, q{};
  std::array<double, kN> exact{}, diagonal{};
  double vv = 0, length = 0;
  for (std::size_t i = 0; i < kN; ++i) {
    vv += static_cast<double>((i + 1) * (i + 1));
    exact[i] = std::sin(static_cast<double>(i + 1));
    length = std::hypot(length, exact[i]);
    diagonal[i] = -.5 + .3 * static_cast<double>(i);
  }
  for (auto& x : exact) {
    x /= length;
  }
  for (std::size_t i = 0; i < kN; ++i) {
    for (std::size_t j = 0; j < kN; ++j) {
      q[i * kN + j] =
          (i == j ? 1. : 0.) - 2 * static_cast<double>((i + 1) * (j + 1)) / vv;
    }
  }
  for (std::size_t i = 0; i < kN; ++i) {
    for (std::size_t j = 0; j < kN; ++j) {
      for (std::size_t k = 0; k < kN; ++k) {
        h[i * kN + j] += q[i * kN + k] * diagonal[k] * q[j * kN + k];
      }
    }
  }
  std::array<T, 2UZ * kStorage> gradient_data{}, output_data{};
  NDArray<T, 1> gradient(gradient_data, {kStorage}, {2});
  NDArray<T, 1> output(output_data, {kStorage}, {-2}, 2 * (kStorage - 1));
  for (std::size_t i = 0; i < kN; ++i) {
    double value = -2 * exact[i];
    for (std::size_t j = 0; j < kN; ++j) {
      value -= h[i * kN + j] * exact[j];
    }
    put(gradient, i, value);
  }
  double worst = 0;
  for (std::size_t capacity : {kN, static_cast<std::size_t>(4)}) {
    TrustRegionDirectionOptions options;
    options.max_subspace = capacity;
    options.tolerance = {1e-12, 1e-10};
    const auto plan = TrustRegionWorkspace(space, options);
    BudgetAllocator budget(SystemAllocator(), plan.Bytes());
    auto backing = plan.Allocate(budget.GetAllocator());
    ASSERT_TRUE(backing);
    SolverWorkspace work(plan, space, backing.Value().Span());
    const auto allocations = budget.Stats().allocations;
    for (int repeat = 0; repeat < 2; ++repeat) {
      std::size_t calls = 0;
      const auto op = [&](auto x, auto y) {
        ++calls;
        for (std::size_t i = 0; i < kN; ++i) {
          double value = 0;
          for (std::size_t j = 0; j < kN; ++j) {
            value += h[i * kN + j] * read(x, j);
          }
          put(y, i, value);
        }
      };
      const auto report = TrustRegionDirectionInto(
          space, op, IdentityPreconditioner{}, gradient.AsConst(),
          space.Bind({}, 0), output, options, work);
      ASSERT_TRUE(report.solve.output_valid)
          << int(report.solve.status) << " cap=" << capacity
          << " iterations=" << report.solve.iterations
          << " residual=" << report.solve.estimated_residual;
      EXPECT_TRUE(report.solve.final_verified);
      EXPECT_EQ(report.solve.estimated_kind, SolverResidualKind::kEuclidean);
      EXPECT_EQ(report.solve.status, SolverStatus::kPartial);
      EXPECT_EQ(report.solve.work.a_calls, calls);
      EXPECT_EQ(report.solve.work.verification_vectors, 1U);
      EXPECT_EQ(calls, report.solve.iterations + 1);
      EXPECT_LE(calls, options.max_matvecs);
      EXPECT_LE(report.solve.true_residual, report.solve.threshold);
      EXPECT_NEAR(report.reduced.shift, 2., 2e-9);
      EXPECT_NEAR(report.norm, 1., 2e-10);
      if (capacity < kN) {
        EXPECT_GT(report.solve.restarts, 0U);
      }
      double model = 0, error = 0;
      for (std::size_t i = 0; i < kN; ++i) {
        EXPECT_NEAR(read(output, i), exact[i], 2e-9);
        error = std::hypot(error, read(output, i) - exact[i]);
        model += read(gradient, i) * exact[i];
        for (std::size_t j = 0; j < kN; ++j) {
          model += .5 * exact[i] * h[i * kN + j] * exact[j];
        }
      }
      worst = std::max(worst, error);
      EXPECT_NEAR(report.predicted_reduction, -model, 5e-10);
      for (std::size_t i = 1; i < 2 * kStorage; i += 2) {
        EXPECT_EQ(output_data[i], T{});
      }
      EXPECT_EQ(budget.Stats().allocations, allocations);
      EXPECT_EQ(budget.Stats().live_bytes, plan.Bytes());
    }
  }
  msg::println("TR direction complex={} normalized_error={:.9e}", kComplex,
               worst);
}
TEST(Newton, MatrixFreeTrustDirectionUsesBoundedRestartAndRealGeometry) {
  CheckTrustDirection<double>();
  CheckTrustDirection<std::complex<double>>();
}

TEST(Newton, MatrixFreeTrustDirectionFindsSeededNegativeCurvature) {
  NDArraySpace<double> space(3);
  TrustRegionDirectionOptions options;
  const auto plan = TrustRegionWorkspace(space, options);
  BudgetAllocator budget(SystemAllocator());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace work(plan, space, backing.Value().Span());
  std::array<double, 3> g{0, -1, 0}, out{7, 7, 7}, seed{1, 0, 0};
  const std::array<double, 3> d{-2, 3, 5};
  const auto op = [&](auto x, auto y) {
    for (std::size_t i = 0; i < 3; ++i) {
      y.At({i}) = d[i] * x.At({i});
    }
  };
  const auto run = [&](auto initial) {
    return TrustRegionDirectionInto(
        space, op, IdentityPreconditioner{}, NDArray<const double, 1>(g, {3}),
        initial, NDArray<double, 1>(out, {3}), options, work);
  };
  auto result = run(space.Bind({}, 0));
  ASSERT_TRUE(result.solve.output_valid);
  EXPECT_FALSE(result.full_space);
  EXPECT_NEAR(out[1], 1. / 3,
              1e-12);  // Gradient-only invariant subspace misses e0.
  result = run(space.Bind(seed, 1));
  ASSERT_TRUE(result.solve.output_valid);
  EXPECT_TRUE(result.reduced.hard_case);
  EXPECT_NEAR(std::abs(out[0]), std::sqrt(.96), 1e-12);
  EXPECT_NEAR(out[1], .2, 1e-12);
  EXPECT_NEAR(result.predicted_reduction, 1.1, 1e-12);
  g.fill(0);
  result = run(space.Bind(seed, 1));
  ASSERT_TRUE(result.solve.output_valid);
  EXPECT_NEAR(std::abs(out[0]), 1, 1e-12);
  EXPECT_NEAR(result.predicted_reduction, 1, 1e-12);
  const auto saved = out;
  result = run(space.Bind({}, 0));
  EXPECT_FALSE(result.solve.output_valid);
  EXPECT_EQ(result.solve.status, SolverStatus::kBreakdown);
  EXPECT_EQ(out, saved);
}

TEST(Newton, MatrixFreeTrustDirectionPreflightsAndPreservesFailedOutput) {
  NDArraySpace<double> space(3);
  TrustRegionDirectionOptions options;
  const auto plan = TrustRegionWorkspace(space, options);
  EXPECT_THROW(TrustRegionWorkspace(space, options, plan.Bytes() - 1),
               ArrayError);
  BudgetAllocator budget(SystemAllocator());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace work(plan, space, backing.Value().Span());
  std::array<double, 3> g{1, 2, 3}, raw{17, 17, 17};
  const auto output = NDArray<double, 1>(raw, {3});
  std::size_t calls = 0;
  const auto op = [&](auto x, auto y) {
    ++calls;
    for (std::size_t i = 0; i < 3; ++i) {
      y.At({i}) = static_cast<double>(i + 1) * x.At({i});
    }
  };
  const auto run = [&](auto&& h, auto&& p) {
    return TrustRegionDirectionInto(space, h, p,
                                    NDArray<const double, 1>(g, {3}),
                                    space.Bind({}, 0), output, options, work);
  };
  for (std::size_t maximum : {0, 1, 2}) {
    calls = 0;
    options.max_matvecs = maximum;
    const auto r = run(op, IdentityPreconditioner{});
    EXPECT_FALSE(r.solve.output_valid);
    EXPECT_EQ(r.solve.status, SolverStatus::kMatvecLimit);
    EXPECT_EQ(calls, maximum);
    EXPECT_EQ(raw, (std::array<double, 3>{17, 17, 17}));
  }
  options.max_matvecs = 512;
  options.max_iterations = 0;
  calls = 0;
  EXPECT_EQ(run(op, IdentityPreconditioner{}).solve.status,
            SolverStatus::kIterationLimit);
  EXPECT_EQ(calls, 0U);
  options.max_iterations = 128;
  EXPECT_EQ(run([](auto, auto) { return false; }, IdentityPreconditioner{})
                .solve.status,
            SolverStatus::kOperatorFailure);
  EXPECT_EQ(
      run([](auto, auto) { throw 1; }, IdentityPreconditioner{}).solve.status,
      SolverStatus::kOperatorFailure);
  EXPECT_EQ(run([](auto, auto y) { y.At({0}) = 1; }, IdentityPreconditioner{})
                .solve.status,
            SolverStatus::kNonfinite);
  EXPECT_EQ(run(op, [](const auto&, auto, auto, SolverStep) { return false; })
                .solve.status,
            SolverStatus::kPreconditionerFailure);
  EXPECT_EQ(
      run(op, [](const auto&, auto, auto y, SolverStep) { y.At({0}) = 0; })
          .solve.status,
      SolverStatus::kNonfinite);
  EXPECT_EQ(run(op, [](const auto& s, auto, auto y, SolverStep) { s.Fill(y); })
                .solve.status,
            SolverStatus::kStagnation);
  EXPECT_EQ(raw, (std::array<double, 3>{17, 17, 17}));
  const auto success = run(op, IdentityPreconditioner{});
  ASSERT_TRUE(success.solve.output_valid);
  const auto saved = raw;
  calls = 0;
  const auto late = [&](auto x, auto y) {
    op(x, y);
    return calls != success.solve.work.a_calls;
  };
  EXPECT_EQ(run(late, IdentityPreconditioner{}).solve.status,
            SolverStatus::kOperatorFailure);
  EXPECT_EQ(raw, saved);
  calls = 0;
  const auto changed = [&](auto x, auto y) {
    op(x, y);
    if (calls == success.solve.work.a_calls) {
      space.Scale(2., y);
    }
  };
  EXPECT_FALSE(run(changed, IdentityPreconditioner{}).solve.output_valid);
  EXPECT_EQ(raw, saved);
  EXPECT_THROW(
      TrustRegionDirectionInto(space, op, IdentityPreconditioner{}, output,
                               space.Bind({}, 0), output, options, work),
      ArrayError);
  EXPECT_THROW(
      TrustRegionDirectionInto(
          space, op, IdentityPreconditioner{}, NDArray<const double, 1>(g, {3}),
          space.Bind({}, 0), space.Column(work.Vectors(), 0), options, work),
      ArrayError);
  options.radius = 0;
  EXPECT_THROW(run(op, IdentityPreconditioner{}), ArrayError);
  options.radius = 1;
  options.max_subspace = 2;
  EXPECT_THROW(run(op, IdentityPreconditioner{}), ArrayError);
  options.max_subspace = 3;
  std::array<double, 9> seeds{1, 0, 0, 0, 1, 0, 0, 0, 1};
  const auto nonsymmetric = [](auto x, auto y) {
    y.At({0}) = x.At({0}) + x.At({1});
    y.At({1}) = x.At({1});
    y.At({2}) = x.At({2});
  };
  EXPECT_EQ(
      TrustRegionDirectionInto(space, nonsymmetric, IdentityPreconditioner{},
                               NDArray<const double, 1>(g, {3}),
                               space.Bind(seeds, 3), output, options, work)
          .solve.status,
      SolverStatus::kInvalidAssumption);
  EXPECT_EQ(raw, saved);
  const auto small = SolverWorkspacePlan<decltype(space)>::Prepare(space, 0, 0);
  auto small_backing = small.Allocate(budget.GetAllocator());
  ASSERT_TRUE(small_backing);
  SolverWorkspace short_work(small, space, small_backing.Value().Span());
  EXPECT_THROW(
      TrustRegionDirectionInto(space, op, IdentityPreconditioner{},
                               NDArray<const double, 1>(g, {3}),
                               space.Bind({}, 0), output, options, short_work),
      ArrayError);
  NDArraySpace<double> empty(0);
  const auto empty_plan = TrustRegionWorkspace(empty);
  auto empty_backing = empty_plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(empty_backing);
  SolverWorkspace empty_work(empty_plan, empty, empty_backing.Value().Span());
  const auto result = TrustRegionDirectionInto(
      empty, [](auto, auto) { ADD_FAILURE(); }, IdentityPreconditioner{},
      NDArray<const double, 1>({}, {0}), empty.Bind({}, 0),
      NDArray<double, 1>({}, {0}), {}, empty_work);
  EXPECT_TRUE(result.solve.output_valid);
  EXPECT_TRUE(result.solve.final_verified);
}

TEST(Newton, MatrixFreeTrustDirectionPreservesTinyStepsAndPreconditionerShift) {
  NDArraySpace<double> space(2);
  TrustRegionDirectionOptions options;
  const auto plan = TrustRegionWorkspace(space, options);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace work(plan, space, backing.Value().Span());
  const std::array<double, 2> diagonal{2, 4};
  const DiagonalPreconditioner preconditioner(diagonal);
  std::array<double, 2> gradient{}, output{}, seed{1, 0};
  const auto apply = [&](auto x, auto y) {
    for (std::size_t i = 0; i < 2; ++i) {
      y.At({i}) = diagonal[i] * x.At({i});
    }
  };
  const auto run = [&](auto initial, auto&& pre) {
    return TrustRegionDirectionInto(
        space, apply, pre, NDArray<const double, 1>(gradient, {2}), initial,
        NDArray<double, 1>(output, {2}), options, work);
  };
  const auto allocations = budget.Stats().allocations;
  for (double value : {1e-300, 1e-310}) {
    gradient[0] = value;
    const auto result = run(space.Bind({}, 0), IdentityPreconditioner{});
    ASSERT_TRUE(result.solve.output_valid)
        << static_cast<int>(result.solve.status);
    EXPECT_DOUBLE_EQ(output[0], -.5 * value);
    EXPECT_GT(result.norm, 0);
    EXPECT_EQ(result.solve.work.a_calls, 2U);
  }
  gradient.fill(0);
  const auto zero = run(space.Bind(seed, 1), IdentityPreconditioner{});
  ASSERT_TRUE(zero.solve.output_valid);
  EXPECT_EQ(zero.norm, 0);
  EXPECT_EQ(zero.solve.work.a_calls, 1U);
  EXPECT_EQ(zero.solve.work.verification_vectors, 0U);
  gradient.fill(1);
  options.radius = .1;
  std::size_t pcalls = 0;
  const auto shifted =
      run(space.Bind({}, 0), [&](auto x, auto y, SolverStep step) {
        ++pcalls;
        EXPECT_LT(step.shift, 0);
        preconditioner(x, y, step);
      });
  ASSERT_TRUE(shifted.solve.output_valid);
  EXPECT_GT(pcalls, 0U);
  EXPECT_EQ(shifted.solve.work.p_calls, pcalls);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_NEAR((diagonal[i] + shifted.reduced.shift) * output[i] + 1, 0,
                1e-10);
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
}
TEST(Newton, SpectralTrustRegionMatchesOriginalDenseQuadratic) {
  constexpr std::size_t kN = 3;
  NDArraySpace<double> space(kN);
  const auto plan = SolverWorkspacePlan<decltype(space)>::Prepare(
      space, 0, 0, 0, 0, EighWorkspace<double>(kN + 1));
  BudgetAllocator budget(SystemAllocator());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  const std::array<double, kN> diagonal{-2, 1, 4}, gamma{0, -1, .5}, v{1, 2, 3};
  std::array<double, kN * kN> q{}, h{}, eigenvectors{};
  std::array<double, kN> g{}, eigenvalues{}, projected{}, z{}, scratch{}, x{};
  for (std::size_t i = 0; i < kN; ++i) {
    for (std::size_t j = 0; j < kN; ++j) {
      q[i * kN + j] = (i == j ? 1. : 0.) - v[i] * v[j] / 7.;
      g[i] += q[i * kN + j] * gamma[j];
    }
  }
  for (std::size_t i = 0; i < kN; ++i) {
    for (std::size_t j = 0; j < kN; ++j) {
      for (std::size_t k = 0; k < kN; ++k) {
        h[i * kN + j] += q[i * kN + k] * diagonal[k] * q[j * kN + k];
      }
    }
  }
  ASSERT_EQ(
      EighInto(NDArray<const double, 2>(h, {kN, kN}),
               NDArray<double, 1>(eigenvalues, {kN}),
               NDArray<double, 2>(eigenvectors, {kN, kN}), workspace.Lapack()),
      0);
  for (std::size_t j = 0; j < kN; ++j) {
    for (std::size_t i = 0; i < kN; ++i) {
      projected[j] += eigenvectors[i * kN + j] * g[i];
    }
  }
  const auto model = [&](const auto& point) {
    double value = 0;
    for (std::size_t i = 0; i < kN; ++i) {
      value += g[i] * point[i];
      for (std::size_t j = 0; j < kN; ++j) {
        value += .5 * point[i] * h[i * kN + j] * point[j];
      }
    }
    return value;
  };
  const auto allocations = budget.Stats().allocations;
  double worst_residual = 0, worst_model_error = 0;
  for (double radius : {.25, 1., 2.}) {
    const auto result =
        TrustRegionSpectralStepInto(eigenvalues, projected, radius, z, scratch);
    ASSERT_TRUE(result.output_valid) << static_cast<int>(result.status);
    std::ranges::fill(x, 0.);
    for (std::size_t i = 0; i < kN; ++i) {
      for (std::size_t j = 0; j < kN; ++j) {
        x[i] += eigenvectors[i * kN + j] * z[j];
      }
    }
    double residual = 0, norm = 0;
    for (std::size_t i = 0; i < kN; ++i) {
      double r = g[i] + result.shift * x[i];
      for (std::size_t j = 0; j < kN; ++j) {
        r += h[i * kN + j] * x[j];
      }
      residual = std::hypot(residual, r);
      norm = std::hypot(norm, x[i]);
    }
    EXPECT_LE(residual, 2e-12);
    EXPECT_GE(diagonal[0] + result.shift, -2e-12);
    EXPECT_NEAR(norm, radius, 2e-10 * radius);
    EXPECT_NEAR(model(x), -result.predicted_reduction, 2e-13);
    if (radius == 1) {
      EXPECT_NEAR(result.predicted_reduction, 1.1875, 2e-13);
    }
    worst_residual = std::max(worst_residual, residual);
    worst_model_error = std::max(
        worst_model_error, std::abs(model(x) + result.predicted_reduction));
    double slope = 0;
    for (std::size_t i = 0; i < kN; ++i) {
      slope += g[i] * x[i];
    }
    const double alpha = std::sqrt(result.shift / -slope);
    std::array<double, 16> ah{}, ah_vectors{};
    std::array<double, 4> ah_values{};
    for (std::size_t i = 0; i < kN; ++i) {
      ah[i + 1] = ah[(i + 1) * 4] = alpha * g[i];
      for (std::size_t j = 0; j < kN; ++j) {
        ah[(i + 1) * 4 + j + 1] = h[i * kN + j];
      }
    }
    ASSERT_EQ(
        EighInto(NDArray<const double, 2>(ah, {4, 4}),
                 NDArray<double, 1>(ah_values, {4}),
                 NDArray<double, 2>(ah_vectors, {4, 4}), workspace.Lapack()),
        0);
    EXPECT_NEAR(ah_values[0], -result.shift, 2e-12);
    // Independent full-coordinate sphere samples cannot beat the KKT solution.
    for (int i = 0; i <= 32; ++i) {
      const double theta = std::acos(-1.) * i / 32;
      for (int j = 0; j < 64; ++j) {
        const double phi = 2 * std::acos(-1.) * j / 64;
        const std::array sample{radius * std::sin(theta) * std::cos(phi),
                                radius * std::sin(theta) * std::sin(phi),
                                radius * std::cos(theta)};
        EXPECT_GE(model(sample), model(x) - 2e-12);
      }
    }
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  msg::println("TRS dense oracle residual_abs={:.9e} model_abs={:.9e}",
               worst_residual, worst_model_error);
}

template <class T>
void CheckAugmentedHessian(double gradient_scale = 1) {
  constexpr bool kComplex = !std::is_same_v<T, double>;
  constexpr std::size_t kN = 6, kStorage = kComplex ? 3 : 6,
                        kAugmented = kN + 1;
  NDArraySpace<T, double> space(kStorage);
  AugmentedHessianSpace augmented(space);
  EXPECT_EQ(augmented.Dimension(), kAugmented);
  AugmentedHessianOptions options;
  options.gradient_scale = gradient_scale;
  options.eigen.max_subspace = kAugmented;
  options.eigen.restart_keep = 1;
  options.eigen.tolerance = {1e-12, 1e-11};
  const auto plan = EigenWorkspace(augmented, options.eigen);
  BudgetAllocator budget(SystemAllocator());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, augmented, backing.Value().Span());
  auto initial_memory = AllocateSolverBuffer<T>(
      budget.GetAllocator(), augmented.StorageElements(kAugmented));
  auto trial_memory = AllocateSolverBuffer<T>(budget.GetAllocator(),
                                              augmented.StorageElements(1));
  auto initial = augmented.Bind(initial_memory.Span(), kAugmented);
  auto trial = augmented.Bind(trial_memory.Span(), 1);
  const auto read = [](auto v, std::size_t i) {
    if constexpr (kComplex) {
      return i % 2 ? std::imag(v.At({i / 2})) : std::real(v.At({i / 2}));
    } else {
      return v.At({i});
    }
  };
  const auto put = [](auto v, std::size_t i, double value) {
    if constexpr (kComplex) {
      auto z = v.At({i / 2});
      if (i % 2) {
        z.imag(value);
      } else {
        z.real(value);
      }
      v.At({i / 2}) = z;
    } else {
      v.At({i}) = value;
    }
  };
  augmented.Fill(initial);
  initial.heads[0] = 1;
  for (std::size_t i = 0; i < kN; ++i) {
    put(space.Column(initial.vectors, i + 1), i, 1.);
  }
  std::array<T, kStorage> gradient_raw{}, output_raw{}, hstep_raw{};
  NDArray<T, 1> gradient(gradient_raw, {kStorage});
  NDArray<T, 1> output(output_raw, {kStorage}), hstep(hstep_raw, {kStorage});
  for (std::size_t i = 0; i < kN; ++i) {
    put(gradient, i, .1 * static_cast<double>(i + 1));
  }
  NDArraySpace<double> oracle_space(kAugmented);
  const auto oracle_plan = SolverWorkspacePlan<decltype(oracle_space)>::Prepare(
      oracle_space, 0, 0, 0, 0, EighWorkspace<double>(kAugmented));
  auto oracle_backing = oracle_plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(oracle_backing);
  SolverWorkspace oracle_work(oracle_plan, oracle_space,
                              oracle_backing.Value().Span());
  std::array<double, kN * kN> h{};
  std::array<double, kAugmented * kAugmented> a{}, eigvec{};
  std::array<double, kAugmented> eigval{};
  double max_root_error = 0, max_step_error = 0, max_norm_error = 0;
  const auto allocations = budget.Stats().allocations;
  for (double diagonal : {1., -2., 1e-12}) {
    for (std::size_t i = 0; i < kN; ++i) {
      for (std::size_t j = 0; j < kN; ++j) {
        h[i * kN + j] = i == j ? diagonal + .2 * static_cast<double>(i)
                               : (diagonal == 1e-12 ? 0. : .07);
        a[(i + 1) * kAugmented + j + 1] = h[i * kN + j];
      }
      a[i + 1] = a[(i + 1) * kAugmented] = gradient_scale * read(gradient, i);
    }
    ASSERT_EQ(EighInto(NDArray<const double, 2>(a, {kAugmented, kAugmented}),
                       NDArray<double, 1>(eigval, {kAugmented}),
                       NDArray<double, 2>(eigvec, {kAugmented, kAugmented}),
                       oracle_work.Lapack()),
              0);
    for (double radius : {.03, 100.}) {
      options.max_step = radius;
      std::size_t calls = 0;
      const auto op = [&](auto x, auto y) {
        EXPECT_GT(space.Norm(x), 0);
        ++calls;
        for (std::size_t i = 0; i < kN; ++i) {
          double sum = 0;
          for (std::size_t j = 0; j < kN; ++j) {
            sum += h[i * kN + j] * read(x, j);
          }
          put(y, i, sum);
        }
      };
      const auto report = AugmentedHessianDirectionInto(
          augmented, op, IdentityPreconditioner{}, gradient.AsConst(),
          augmented.ReadOnly(initial), trial, hstep, output, options,
          workspace);
      ASSERT_TRUE(report.output_valid) << int(report.status);
      EXPECT_EQ(report.status, SolverStatus::kPartial);
      EXPECT_EQ(report.hessian_calls, calls);
      EXPECT_LE(calls, options.eigen.max_matvecs);
      EXPECT_NEAR(report.eigenvalue, eigval[0], 2e-11);
      EXPECT_LE(report.residual, 1e-10);
      EXPECT_LE(report.equation_residual, 2e-9);
      max_root_error =
          std::max(max_root_error, std::abs(report.eigenvalue - eigval[0]));
      std::array<double, kN> expected{};
      double length = 0;
      for (std::size_t i = 0; i < kN; ++i) {
        expected[i] =
            eigvec[(i + 1) * kAugmented] / (gradient_scale * eigvec[0]);
        length = std::hypot(length, expected[i]);
      }
      const double scale = std::min(1., radius / length);
      double model = 0, error_norm = 0, expected_norm = 0;
      for (std::size_t i = 0; i < kN; ++i) {
        expected[i] *= scale;
        EXPECT_NEAR(read(output, i), expected[i], 2e-10);
        const double error = std::abs(read(output, i) - expected[i]);
        max_step_error = std::max(max_step_error, error);
        error_norm = std::hypot(error_norm, error);
        expected_norm = std::hypot(expected_norm, expected[i]);
        model += read(gradient, i) * expected[i];
      }
      for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kN; ++j) {
          model += .5 * expected[i] * h[i * kN + j] * expected[j];
        }
      }
      max_norm_error = std::max(max_norm_error, error_norm / expected_norm);
      EXPECT_LE(report.norm, radius * (1 + 1e-12));
      EXPECT_NEAR(report.predicted_reduction, -model, 2e-11);
      EXPECT_LT(report.directional_derivative, 0);
      EXPECT_GT(report.predicted_reduction, 0);
      const auto preserved = output_raw;
      const auto original_calls = calls;
      calls = 0;
      const auto late_failure = [&](auto x, auto y) {
        op(x, y);
        return calls != original_calls;
      };
      const auto failed = AugmentedHessianDirectionInto(
          augmented, late_failure, IdentityPreconditioner{}, gradient.AsConst(),
          augmented.ReadOnly(initial), trial, hstep, output, options,
          workspace);
      EXPECT_FALSE(failed.output_valid);
      EXPECT_EQ(failed.status, SolverStatus::kOperatorFailure);
      EXPECT_EQ(output_raw, preserved);
    }
  }
  options.eigen.max_subspace = 4;
  options.eigen.restart_keep = 2;
  const auto action = [&](auto x, auto y) {
    for (std::size_t i = 0; i < kN; ++i) {
      double value = 0;
      for (std::size_t j = 0; j < kN; ++j) {
        value += h[i * kN + j] * read(x, j);
      }
      put(y, i, value);
    }
  };
  const auto restarted = AugmentedHessianDirectionInto(
      augmented, action, IdentityPreconditioner{}, gradient.AsConst(),
      augmented.ReadOnly(augmented.Slice(initial, 0, 2)), trial, hstep, output,
      options, workspace);
  ASSERT_TRUE(restarted.output_valid) << int(restarted.status);
  EXPECT_GT(restarted.eigen.solve.restarts, 0U);
  EXPECT_NEAR(restarted.eigenvalue, eigval[0], 2e-10);
  if constexpr (kComplex) {
    const auto saved = output_raw;
    initial.heads[0] = T{1, .1};
    const auto invalid = AugmentedHessianDirectionInto(
        augmented, action, IdentityPreconditioner{}, gradient.AsConst(),
        augmented.ReadOnly(augmented.Slice(initial, 0, 2)), trial, hstep,
        output, options, workspace);
    EXPECT_FALSE(invalid.output_valid);
    EXPECT_EQ(output_raw, saved);
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  msg::println(
      "AH oracle complex={} scale={} root_abs={:.9e} step_abs={:.9e} "
      "step_norm={:.9e}",
      kComplex, gradient_scale, max_root_error, max_step_error, max_norm_error);
  const auto smaller = EigenWorkspace(augmented, options.eigen);
  EXPECT_THROW(EigenWorkspace(augmented, options.eigen, smaller.Bytes() - 1),
               ArrayError);
}

TEST(Newton, AugmentedHessianMatchesDenseRealAndRealifiedComplexOracle) {
  CheckAugmentedHessian<double>();
  CheckAugmentedHessian<std::complex<double>>();
}

TEST(Newton, ScaledAugmentedHessianMatchesIndependentDenseOracle) {
  for (double scale : {.01, .25, 4., 100.}) {
    SCOPED_TRACE(scale);
    CheckAugmentedHessian<double>(scale);
    CheckAugmentedHessian<std::complex<double>>(scale);
  }
}

TEST(Newton, AugmentedHessianRejectsPureCurvatureAndInvalidResources) {
  NDArraySpace<double> space(2);
  AugmentedHessianSpace augmented(space);
  AugmentedHessianOptions options;
  options.eigen.max_subspace = 3;
  options.eigen.restart_keep = 1;
  const auto plan = EigenWorkspace(augmented, options.eigen);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, augmented, backing.Value().Span());
  std::array<double, 9> ib{};
  std::array<double, 3> tb{};
  auto initial = augmented.Bind(ib, 3), trial = augmented.Bind(tb, 1);
  augmented.Fill(initial);
  initial.heads[0] = 1;
  space.Column(initial.vectors, 1).At({0}) = 1;
  space.Column(initial.vectors, 2).At({1}) = 1;
  std::array<double, 2> gb{}, ob{42, 42}, hb{};
  const NDArray<double, 1> gradient(gb, {2}), output(ob, {2}), hstep(hb, {2});
  auto op = [](auto x, auto y) {
    y.At({0}) = -x.At({0});
    y.At({1}) = 2 * x.At({1});
  };
  auto run = [&](auto&& action) {
    return AugmentedHessianDirectionInto(
        augmented, action, IdentityPreconditioner{}, gradient.AsConst(),
        augmented.ReadOnly(initial), trial, hstep, output, options, workspace);
  };
  for (double tiny : {0., 1e-14}) {
    gb[0] = tiny;
    const auto report = run(op);
    EXPECT_FALSE(report.output_valid);
    EXPECT_TRUE(report.pure_curvature);
    EXPECT_EQ(report.status, SolverStatus::kBreakdown);
    EXPECT_EQ(ob, (std::array<double, 2>{42, 42}));
  }
  gb = {.2, .3};
  auto fail = [](auto, auto) { return false; };
  EXPECT_EQ(run(fail).status, SolverStatus::kOperatorFailure);
  auto nonfinite = [](auto, auto y) {
    FillInto(y, std::numeric_limits<double>::quiet_NaN());
  };
  EXPECT_FALSE(run(nonfinite).output_valid);
  auto nonsymmetric = [](auto x, auto y) {
    y.At({0}) = x.At({0}) + 2 * x.At({1});
    y.At({1}) = 3 * x.At({1});
  };
  EXPECT_FALSE(run(nonsymmetric).output_valid);
  options.eigen.max_matvecs = 2;
  const auto limited = run(op);
  EXPECT_FALSE(limited.output_valid);
  EXPECT_LE(limited.hessian_calls, 2U);
  options.eigen.max_matvecs = 4000;
  EXPECT_THROW(AugmentedHessianDirectionInto(
                   augmented, op, IdentityPreconditioner{}, gradient.AsConst(),
                   augmented.ReadOnly(initial), trial, hstep, gradient, options,
                   workspace),
               ArrayError);
  const auto bad_plan =
      SolverWorkspacePlan<decltype(augmented)>::Prepare(augmented, 1, 0);
  auto bad_memory = bad_plan.Allocate(SystemAllocator());
  ASSERT_TRUE(bad_memory);
  SolverWorkspace bad_workspace(bad_plan, augmented, bad_memory.Value().Span());
  EXPECT_THROW(AugmentedHessianDirectionInto(
                   augmented, op, IdentityPreconditioner{}, gradient.AsConst(),
                   augmented.ReadOnly(initial), trial, hstep, output, options,
                   bad_workspace),
               ArrayError);
  EXPECT_EQ(ob, (std::array<double, 2>{42, 42}));
  // A scalar-only seed cannot see the disconnected negative eigenvector.
  // A valid zero step here is deliberately NOT a stability/convergence claim.
  gb = {0, 0};
  const auto missed = AugmentedHessianDirectionInto(
      augmented,
      [](auto, auto) { ADD_FAILURE() << "H*0 must not invoke the response"; },
      IdentityPreconditioner{}, gradient.AsConst(),
      augmented.ReadOnly(augmented.Slice(initial, 0, 1)), trial, hstep, output,
      options, workspace);
  EXPECT_TRUE(missed.output_valid);
  EXPECT_EQ(missed.status, SolverStatus::kPartial);
  EXPECT_EQ(missed.hessian_calls, 0U);
  EXPECT_EQ(ob, (std::array<double, 2>{0, 0}));
}

TEST(Newton, AugmentedHessianDoesNotDiscardTinyNonzeroVectors) {
  const auto check = []<class T>() {
    NDArraySpace<T, double> space(1);
    AugmentedHessianSpace augmented(space);
    AugmentedHessianOptions options;
    options.eigen.max_subspace = 3;
    options.eigen.restart_keep = 1;
    options.eigen.max_matvecs = 2;
    BudgetAllocator budget(SystemAllocator());
    const auto plan = EigenWorkspace(augmented, options.eigen);
    auto memory = plan.Allocate(budget.GetAllocator());
    ASSERT_TRUE(memory);
    SolverWorkspace workspace(plan, augmented, memory.Value().Span());
    std::array<T, 2> seed{}, trial_data{};
    auto initial = augmented.Bind(seed, 1),
         trial = augmented.Bind(trial_data, 1);
    initial.heads[0] = 1;
    space.Column(initial.vectors, 0).At({0}) = T(1e-300);
    if constexpr (!std::is_same_v<T, double>) {
      space.Column(initial.vectors, 0).At({0}) += T(0, -1e-300);
    }
    std::array<T, 1> gradient{T(.3)}, output{T(17)}, hstep{};
    bool tiny_seen = false;
    std::size_t calls = 0;
    const auto allocations = budget.Stats().allocations;
    const auto report = AugmentedHessianDirectionInto(
        augmented,
        [&](auto x, auto y) {
          ++calls;
          tiny_seen |= std::abs(x.At({0})) > 0 && std::abs(x.At({0})) < 1e-250;
          y.At({0}) = 1e300 * x.At({0});
        },
        IdentityPreconditioner{}, NDArray<const T, 1>(gradient, {1}),
        augmented.ReadOnly(initial), trial, NDArray<T, 1>(hstep, {1}),
        NDArray<T, 1>(output, {1}), options, workspace);
    EXPECT_TRUE(tiny_seen);
    EXPECT_EQ(report.hessian_calls, calls);
    EXPECT_EQ(calls, 1U);
    EXPECT_FALSE(report.output_valid);
    EXPECT_EQ(output[0], T(17));
    EXPECT_EQ(budget.Stats().allocations, allocations);
  };
  check.template operator()<double>();
  check.template operator()<std::complex<double>>();
}

TEST(Newton, ScaledAugmentedHessianResolvesTinyCouplingAndRejectsInvalidScale) {
  NDArraySpace<double> space(1);
  AugmentedHessianSpace augmented(space);
  AugmentedHessianOptions options;
  options.eigen.max_subspace = 2;
  options.eigen.restart_keep = 1;
  const auto plan = EigenWorkspace(augmented, options.eigen);
  BudgetAllocator budget(SystemAllocator());
  auto memory = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(memory);
  SolverWorkspace workspace(plan, augmented, memory.Value().Span());
  std::array<double, 2> seed{1, 0}, trial_data{};
  std::array<double, 1> g{.25}, h{}, out{17};
  auto initial = augmented.Bind(seed, 1), trial = augmented.Bind(trial_data, 1);
  std::size_t calls = 0;
  const auto run = [&] {
    return AugmentedHessianDirectionInto(
        augmented,
        [&](auto x, auto y) {
          ++calls;
          y.At({0}) = 2 * x.At({0});
        },
        IdentityPreconditioner{}, NDArray<const double, 1>(g, {1}),
        augmented.ReadOnly(initial), trial, NDArray<double, 1>(h, {1}),
        NDArray<double, 1>(out, {1}), options, workspace);
  };
  for (double scale : {0., -1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
    options.gradient_scale = scale;
    EXPECT_THROW(run(), ArrayError);
    EXPECT_EQ(out[0], 17);
    EXPECT_EQ(calls, 0U);
  }
  options.gradient_scale = 1e-15;
  const auto resolved = run();
  EXPECT_TRUE(resolved.output_valid);
  EXPECT_LT(resolved.residual, options.eigen.tolerance.absolute);
  EXPECT_LE(resolved.equation_residual, 1e-12);
  EXPECT_NEAR(out[0], -.125, 1e-12);
  out[0] = 17;
  options.eigen.max_iterations = 0;
  EXPECT_FALSE(run().output_valid);
  EXPECT_EQ(out[0], 17);
  options.eigen.max_iterations = 500;
  options.gradient_scale = std::numeric_limits<double>::denorm_min();
  EXPECT_EQ(run().status, SolverStatus::kNonfinite);
  options.gradient_scale = std::numeric_limits<double>::max();
  g[0] = 2;
  EXPECT_EQ(run().status, SolverStatus::kNonfinite);
  EXPECT_EQ(out[0], 17);
  g[0] = 0;
  options.gradient_scale = 1e-310;
  const auto allocations = budget.Stats().allocations;
  const auto zero = run();
  EXPECT_TRUE(zero.output_valid);
  EXPECT_EQ(zero.hessian_calls, 0U);
  EXPECT_EQ(zero.equation_residual, 0);
  EXPECT_EQ(out[0], 0);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(Newton, AugmentedHessianSupportsOpaqueSpaceAndEmptyDimension) {
  SolverSegmentSpace space(2);
  AugmentedHessianSpace augmented(space);
  AugmentedHessianOptions options;
  options.eigen.max_subspace = 3;
  options.eigen.restart_keep = 1;
  const auto plan = EigenWorkspace(augmented, options.eigen);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, augmented, backing.Value().Span());
  std::array<double, 15> ib{};
  std::array<double, 5> tb{};
  std::array<double, 4> gb{}, ob{}, hb{};
  auto initial = augmented.Bind(ib, 3), trial = augmented.Bind(tb, 1);
  augmented.Fill(initial);
  initial.heads[0] = 1;
  space.Column(initial.vectors, 1).segments[0][0] = 1;
  space.Column(initial.vectors, 2).segments[1][0] = 1;
  auto g = space.Column(space.Bind(gb, 1), 0),
       out = space.Column(space.Bind(ob, 1), 0),
       hp = space.Column(space.Bind(hb, 1), 0);
  g.segments[0][0] = .3;
  g.segments[1][0] = .4;
  auto action = [&](auto x, auto y) {
    EXPECT_GT(space.Norm(x), 0);
    y.segments[0][0] = 2 * x.segments[0][0];
    y.segments[1][0] = 3 * x.segments[1][0];
  };
  const auto report = AugmentedHessianDirectionInto(
      augmented, action, IdentityPreconditioner{}, space.ReadOnly(g),
      augmented.ReadOnly(initial), trial, hp, out, options, workspace);
  EXPECT_TRUE(report.output_valid);
  EXPECT_GT(report.predicted_reduction, 0);
  EXPECT_EQ(ob[1], 0);
  EXPECT_EQ(ob[3], 0);

  NDArraySpace<double> empty(0);
  AugmentedHessianSpace empty_augmented(empty);
  options.eigen.max_subspace = 1;
  const auto empty_plan = EigenWorkspace(empty_augmented, options.eigen);
  auto empty_memory = empty_plan.Allocate(SystemAllocator());
  ASSERT_TRUE(empty_memory);
  SolverWorkspace empty_work(empty_plan, empty_augmented,
                             empty_memory.Value().Span());
  std::array<double, 1> seed{1}, trial_data{};
  auto einit = empty_augmented.Bind(seed, 1),
       etrial = empty_augmented.Bind(trial_data, 1);
  const NDArray<double, 1> nothing(std::span<double>{}, {0});
  const auto zero = AugmentedHessianDirectionInto(
      empty_augmented,
      [](auto, auto) { ADD_FAILURE() << "empty H must not be invoked"; },
      IdentityPreconditioner{}, nothing.AsConst(),
      empty_augmented.ReadOnly(einit), etrial, nothing, nothing, options,
      empty_work);
  EXPECT_TRUE(zero.output_valid);
  EXPECT_EQ(zero.hessian_calls, 0U);
}
#endif

}  // namespace autoqc
