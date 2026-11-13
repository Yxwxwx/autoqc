#include "utils/newton.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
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

#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)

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

#endif

}  // namespace autoqc
