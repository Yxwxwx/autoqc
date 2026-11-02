#include "utils/autodiff.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"

namespace autoqc {

template <class T>
static T AdValue(double real, double imag = 0) {
  if constexpr (std::is_arithmetic_v<T>) {
    return static_cast<T>(real);
  } else {
    using Real = typename T::value_type;
    return {static_cast<Real>(real), static_cast<Real>(imag)};
  }
}
template <class T>
static T AdConjugate(T value) {
  if constexpr (std::is_arithmetic_v<T>) {
    return value;
  } else {
    return std::conj(value);
  }
}
template <class T>
static void ExpectAdNear(T actual, T expected) {
  using Real = decltype(std::real(T{}));
  EXPECT_LE(
      std::abs(actual - expected),
      64 * std::numeric_limits<Real>::epsilon() * (1 + std::abs(expected)));
}

template <class T>
static void CheckAffineDerivatives() {
  std::array<T, 259> x, y, dx, dy, seed, tangent, gx, gy;
  std::array<T, 516> workspace;
  for (std::size_t count = 0; count <= 65; ++count) {
    for (bool conjugated : {false, true}) {
      for (int special = 0; special < 3; ++special) {
        SCOPED_TRACE(count);
        SCOPED_TRACE(conjugated);
        SCOPED_TRACE(special);
        for (auto* values : {&x, &y, &dx, &dy, &seed, &tangent, &gx, &gy}) {
          values->fill(T(91));
        }
        workspace.fill(T(91));
        for (std::size_t i = 0; i < count; ++i) {
          const auto sample = static_cast<int>(i);
          x[i + 1] = AdValue<T>(.1 * (sample % 7), -.03 * (sample % 5));
          y[i + 1] = AdValue<T>(-.1 * (sample % 3), .05 * (sample % 11));
          dx[i + 1] = AdValue<T>(.03 * (sample % 2), -.07 * (sample % 4));
          dy[i + 1] = AdValue<T>(-.05 * (sample % 7), .02 * (sample % 9));
          seed[i + 1] = AdValue<T>(.08 * (sample % 3), -.04 * (sample % 7));
          gx[i + 1] = gy[i + 1] = T(.25);
        }
        const std::array scale{special == 1 ? T(0) : AdValue<T>(.7, -.2),
                               special == 2 ? T(0) : AdValue<T>(-.3, .4)};
        const std::array dscale{AdValue<T>(.11, .13), AdValue<T>(-.07, .09)};
        const auto input = [count](const auto& values) {
          return std::span<const T>(values).subspan(1, count);
        };
        const auto output = [count](auto& values) {
          return std::span<T>(values).subspan(1, count);
        };
        const auto original_seed = seed;
        AffineJvpInto<T>(input(x), input(dx), input(y), input(dy), scale,
                         dscale, output(tangent),
                         std::span(workspace).subspan(1, count), conjugated);
        for (std::size_t i = 1; i <= count; ++i) {
          const T value = conjugated ? AdConjugate(x[i]) : x[i];
          const T direction = conjugated ? AdConjugate(dx[i]) : dx[i];
          ExpectAdNear(tangent[i], dscale[0] * value + scale[0] * direction +
                                       dscale[1] * y[i] + scale[1] * dy[i]);
        }
        // Reverse recomputes; overwriting JVP scratch cannot invalidate it.
        workspace.fill(T(91));
        std::array<T, 2> scale_adjoint{T(.2), T(.2)};
        std::array<T, 2> expected_scale = scale_adjoint;
        AffineVjpInto<T>(input(x), input(y), scale, input(seed), output(gx),
                         output(gy), scale_adjoint,
                         std::span(workspace).subspan(1, 2 * count),
                         conjugated);
        double forward_dot = 0, reverse_dot = 0;
        for (std::size_t i = 1; i <= count; ++i) {
          ExpectAdNear(gx[i],
                       T(.25) + (conjugated ? scale[0] * AdConjugate(seed[i])
                                            : AdConjugate(scale[0]) * seed[i]));
          ExpectAdNear(gy[i], T(.25) + AdConjugate(scale[1]) * seed[i]);
          expected_scale[0] +=
              seed[i] * (conjugated ? x[i] : AdConjugate(x[i]));
          expected_scale[1] += seed[i] * AdConjugate(y[i]);
          forward_dot += std::real(AdConjugate(seed[i]) * tangent[i]);
          reverse_dot += std::real(AdConjugate(gx[i] - T(.25)) * dx[i] +
                                   AdConjugate(gy[i] - T(.25)) * dy[i]);
        }
        for (int i = 0; i < 2; ++i) {
          ExpectAdNear(scale_adjoint[i], expected_scale[i]);
          reverse_dot +=
              std::real(AdConjugate(scale_adjoint[i] - T(.2)) * dscale[i]);
        }
        using Real = decltype(std::real(T{}));
        EXPECT_NEAR(forward_dot, reverse_dot,
                    256 * std::numeric_limits<Real>::epsilon() *
                        (1 + std::abs(forward_dot)));
        EXPECT_EQ(seed, original_seed);
        for (const auto* values : {&tangent, &gx, &gy}) {
          EXPECT_EQ(values->front(), T(91));
          EXPECT_EQ((*values)[count + 1], T(91));
        }
        EXPECT_EQ(workspace.front(), T(91));
        EXPECT_EQ(workspace[2 * count + 1], T(91));
      }
    }
  }
}

TEST(Autodiff, RealAndComplexAffineAnalyticAndDuality) {
  CheckAffineDerivatives<float>();
  CheckAffineDerivatives<double>();
  CheckAffineDerivatives<std::complex<float>>();
  CheckAffineDerivatives<std::complex<double>>();
}

template <class T>
static void CheckSharedAffineInputs() {
  const std::array x{AdValue<T>(.2, .3), AdValue<T>(-.4, .1)};
  const std::array scale{AdValue<T>(.7, -.2), AdValue<T>(-.3, .4)};
  const std::array dscale{AdValue<T>(.1, .2), AdValue<T>(-.2, .1)};
  std::array<T, 2> tangent{}, gx{}, gy{}, scale_adjoint{};
  std::array<T, 4> workspace{};
  AffineJvpInto<T>(x, x, x, x, scale, dscale, tangent, workspace, true);
  AffineVjpInto<T>(x, x, scale, x, gx, gy, scale_adjoint, workspace, true);
  std::array<T, 2> expected_scale{};
  for (std::size_t i = 0; i < x.size(); ++i) {
    ExpectAdNear(tangent[i], (dscale[0] + scale[0]) * AdConjugate(x[i]) +
                                 (dscale[1] + scale[1]) * x[i]);
    ExpectAdNear(gx[i], scale[0] * AdConjugate(x[i]));
    ExpectAdNear(gy[i], AdConjugate(scale[1]) * x[i]);
    expected_scale[0] += x[i] * x[i];
    expected_scale[1] += x[i] * AdConjugate(x[i]);
  }
  for (std::size_t i = 0; i < 2; ++i) {
    ExpectAdNear(scale_adjoint[i], expected_scale[i]);
  }
}

TEST(Autodiff, AllowsSharedReadOnlyInputs) {
  CheckSharedAffineInputs<float>();
  CheckSharedAffineInputs<double>();
  CheckSharedAffineInputs<std::complex<float>>();
  CheckSharedAffineInputs<std::complex<double>>();
}

TEST(Autodiff, RejectsShapeWorkspaceAndAliasBeforeWrites) {
  std::array<double, 3> x{1, 2, 3}, y{4, 5, 6}, direction{.1, .2, .3};
  std::array<double, 3> output{7, 8, 9}, gy{2, 3, 4};
  std::array<double, 6> workspace{};
  std::array<double, 2> scale_adjoint{.25, .5};
  const std::array scale{.7, -.2}, dscale{.1, .3};
  const auto original = output;
  EXPECT_THROW(AffineJvpInto<double>(x, direction, y, direction, scale, dscale,
                                     output, std::span(workspace).first(2)),
               ArrayError);
  EXPECT_THROW(
      AffineJvpInto<double>(x, std::span(direction).first(2), y, direction,
                            scale, dscale, output, workspace),
      ArrayError);
  EXPECT_THROW(AffineJvpInto<double>(x, direction, y, direction, scale, dscale,
                                     x, workspace),
               ArrayError);
  EXPECT_THROW(
      AffineVjpInto<double>(x, y, scale, direction, output, gy, scale_adjoint,
                            std::span(workspace).first(5)),
      ArrayError);
  EXPECT_THROW(AffineVjpInto<double>(x, y, scale, direction, output, output,
                                     scale_adjoint, workspace),
               ArrayError);
  EXPECT_THROW(
      AffineVjpInto<double>(x, y, scale, direction, output, gy,
                            std::span<double, 2>(output.data(), 2), workspace),
      ArrayError);
  EXPECT_EQ(output, original);
  EXPECT_EQ(x, (std::array<double, 3>{1, 2, 3}));
  EXPECT_EQ(scale_adjoint, (std::array<double, 2>{.25, .5}));
  EXPECT_THROW(AffineVjpWorkspaceElements<double>(kMaxAllocation), ArrayError);
  EXPECT_EQ(AffineJvpWorkspaceElements<double>(0), 0);
  EXPECT_EQ(AffineVjpWorkspaceElements<double>(0), 0);
}

#ifdef _OPENMP
TEST(Autodiff, WorkersUsePrivateReverseBuffers) {
  constexpr std::size_t count = 19, workers = 4;
  std::array<double, count> x, y;
  x.fill(.3);
  y.fill(.4);
  std::array<std::array<double, count>, workers> gx{}, gy{};
  std::array<std::array<double, 2>, workers> scale_adjoint{};
  std::array<std::array<double, 2UZ * count>, workers> workspace{};
#pragma omp parallel for num_threads(4)
  for (std::size_t worker = 0; worker < workers; ++worker) {
    std::array<double, count> seed;
    seed.fill(static_cast<double>(worker + 1));
    AffineVjpInto<double>(x, y, {.7, -.2}, seed, gx[worker], gy[worker],
                          scale_adjoint[worker], workspace[worker]);
  }
  double alpha_adjoint = 0, beta_adjoint = 0;
  for (std::size_t worker = 0; worker < workers; ++worker) {
    for (std::size_t i = 0; i < count; ++i) {
      EXPECT_DOUBLE_EQ(gx[worker][i], .7 * double(worker + 1));
      EXPECT_DOUBLE_EQ(gy[worker][i], -.2 * double(worker + 1));
    }
    alpha_adjoint += scale_adjoint[worker][0];
    beta_adjoint += scale_adjoint[worker][1];
  }
  EXPECT_NEAR(alpha_adjoint, .3 * count * 10, 1e-12);
  EXPECT_NEAR(beta_adjoint, .4 * count * 10, 1e-12);
}
#endif

}  // namespace autoqc
