#include "utils/ndarray.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <memory_resource>
#include <span>
#include <type_traits>

#include <gtest/gtest.h>

namespace autoqc {
using Matrix = NDArray<double, 2>;
using Complex = std::complex<double>;
static_assert(std::is_constructible_v<NDArray<const double, 2>, Matrix>);
static_assert(!std::is_convertible_v<Matrix, NDArray<const double, 2>>);
static_assert(!std::is_constructible_v<Matrix, NDArray<const double, 2>>);

TEST(NDArray, StaticMetadataCopiesAndDynamicMetadataBorrows) {
  std::array<double, 6> data{0, 1, 2, 3, 4, 5};
  Matrix original(data, {2, 3});
  auto copy = original;
  EXPECT_NE(original.shape().data(), copy.shape().data());
  EXPECT_EQ(original.data(), copy.data());
  copy.At({1, 2}) = 7;
  EXPECT_EQ(original.At({1, 2}), 7);
  const auto borrowed = original.AsDynamic();
  EXPECT_EQ(borrowed.shape().data(), original.shape().data());
  const auto readonly = original.AsConst();
  static_assert(std::is_same_v<decltype(readonly.data()), const double*>);
  EXPECT_EQ(readonly.At({1, 2}), 7);
  const NDArray<const double, 2> explicit_readonly(original);
  EXPECT_EQ(explicit_readonly.data(), original.data());
  EXPECT_EQ(explicit_readonly.At({1, 2}), 7);
}

TEST(NDArray, ColumnMajorAndPaddedRows) {
  std::array<double, 10> data{};
  Matrix padded(data, {2, 3}, {5, 1});
  EXPECT_FALSE(padded.IsContiguous());
  EXPECT_TRUE(padded.IsNonOverlapping());
  FillInto(padded, 4.0);
  EXPECT_EQ(data[3], 0);
  EXPECT_EQ(data[4], 0);
  EXPECT_EQ(data[7], 4);
  Matrix column(data, {2, 3}, ArrayOrder::kColumnMajor);
  EXPECT_TRUE(column.IsContiguous(ArrayOrder::kColumnMajor));
  column.At({1, 2}) = 9;
  EXPECT_EQ(data[5], 9);
}

TEST(NDArray, NegativeSlicesAndOmittedStop) {
  std::array<double, 6> data{0, 1, 2, 3, 4, 5};
  Matrix matrix(data, {2, 3});
  auto reversed = matrix.SliceAxis(1, NDArraySlice::Range({}, {}, -1));
  EXPECT_EQ(reversed.At({0, 0}), 2);
  EXPECT_EQ(reversed.At({1, 2}), 3);
  reversed.At({0, 1}) = 10;
  EXPECT_EQ(matrix.At({0, 1}), 10);
  auto empty = matrix.SliceAxis(1, NDArraySlice::Range({}, -1, -1));
  EXPECT_EQ(empty.Size(), 0);
  auto step = matrix.SliceAxis(1, NDArraySlice::Range(-3, 3, 2));
  EXPECT_EQ(step.shape()[1], 2);
  EXPECT_EQ(step.At({1, 1}), 5);
  EXPECT_THROW(matrix.SliceAxis(2, NDArraySlice::All()), ArrayError);
}

TEST(NDArray, ParsedSliceIndexAndNewAxis) {
  std::array<double, 6> data{0, 1, 2, 3, 4, 5};
  Matrix matrix(data, {2, 3});
  std::array<NDArraySlice, 3> slices;
  std::array<std::size_t, 3> shape{};
  std::array<std::ptrdiff_t, 3> strides{};
  const auto count = NDArraySlice::Parse("-1, None, ::-1", slices);
  auto view = matrix.Slice(std::span(slices).first(count), shape, strides);
  EXPECT_EQ(view.Rank(), 2);
  EXPECT_EQ(view.shape()[0], 1);
  EXPECT_EQ(view.At({0, 0}), 5);
  EXPECT_EQ(view.At({0, 2}), 3);
  EXPECT_THROW(NDArraySlice::Parse("::0", slices), ArrayError);
  EXPECT_THROW(NDArraySlice::Parse("a", slices), ArrayError);
  EXPECT_THROW(NDArraySlice::Parse("1:2:3:4", slices), ArrayError);
  EXPECT_THROW(NDArraySlice::Parse("0,0,0,0", slices), ArrayError);
}

TEST(NDArray, PermutationsAreViewsAndRejectDuplicates) {
  std::array<double, 6> data{0, 1, 2, 3, 4, 5};
  Matrix matrix(data, {2, 3});
  auto transposed = matrix.TransposeView({1, 0});
  EXPECT_EQ(transposed.shape()[0], 3);
  EXPECT_EQ(transposed.At({2, 1}), 5);
  transposed.At({1, 0}) = -2;
  EXPECT_EQ(data[1], -2);
  EXPECT_THROW(matrix.TransposeView({0, 0}), ArrayError);
  EXPECT_THROW(matrix.TransposeView({0, 2}), ArrayError);
}

TEST(NDArray, TransposeConjugateAndAdjointStayDistinct) {
  std::array<Complex, 4> data{Complex(1, 2), Complex(3, 4), Complex(5, 6),
                              Complex(7, 8)};
  NDArray<Complex, 2> matrix(data, {2, 2});
  EXPECT_EQ(matrix.TransposeView({1, 0}).At({0, 1}), data[2]);
  auto conjugated = matrix.Conjugate();
  static_assert(std::is_same_v<decltype(conjugated.data()), const Complex*>);
  EXPECT_EQ(conjugated.At({0, 1}), std::conj(data[1]));
  EXPECT_EQ(conjugated.data()[1], data[1]);
  EXPECT_EQ(conjugated.Conjugate().At({0, 1}), data[1]);
  auto adjoint = matrix.Adjoint();
  EXPECT_EQ(adjoint.At({0, 1}), std::conj(data[2]));
  auto reverse = conjugated.SliceAxis(1, NDArraySlice::Range({}, {}, -1));
  EXPECT_EQ(reverse.At({0, 0}), std::conj(data[1]));
  std::array<Complex, 4> copied;
  CopyInto(adjoint, NDArray<Complex, 2>(copied, {2, 2}));
  EXPECT_EQ(copied[1], std::conj(data[2]));
}

TEST(NDArray, DiagonalWithArbitraryIntegerLabels) {
  std::array<double, 18> data{};
  for (std::size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<double>(i);
  }
  NDArray<double, 3> matrix(data, {3, 2, 3});
  std::array<std::size_t, 3> shape{};
  std::array<std::ptrdiff_t, 3> strides{};
  std::array groups{1001, -70, 1001};
  auto diagonal = matrix.DiagView(groups, shape, strides);
  EXPECT_EQ(diagonal.Rank(), 2);
  EXPECT_EQ(diagonal.At({2, 1}), matrix.At({2, 1, 2}));
  groups = {1001, 1001, -70};
  EXPECT_THROW(matrix.DiagView(groups, shape, strides), ArrayError);
}

TEST(NDArray, BroadcastIsReadOnlyAndDoesNotAllocate) {
  std::array<double, 3> data{1, 2, 3};
  NDArray<double, 1> vector(data, {3});
  std::array<std::size_t, 2> shape{4, 3};
  std::array<std::ptrdiff_t, 2> strides{};
  auto broadcast = vector.BroadcastTo(shape, strides);
  static_assert(std::is_same_v<decltype(broadcast.data()), const double*>);
  EXPECT_EQ(broadcast.Size(), 12);
  EXPECT_EQ(broadcast.At({3, 2}), 3);
  EXPECT_FALSE(broadcast.IsNonOverlapping());
  EXPECT_FALSE(broadcast.IsContiguous());
  shape[1] = 2;
  EXPECT_THROW(vector.BroadcastTo(shape, strides), ArrayError);
}

TEST(NDArray, EmptyAndScalarViews) {
  Matrix empty(std::span<double>{}, {3, 0});
  EXPECT_EQ(empty.Size(), 0);
  EXPECT_EQ(empty.MaxStorageSpan(), 0);
  FillInto(empty, 4.0);
  EXPECT_EQ(empty.SliceAxis(0, NDArraySlice::Range({}, {}, -1)).Size(), 0);
  EXPECT_THROW(empty.At({0, 0}), ArrayError);
  double value = 3;
  NDArray<double, 0> scalar(std::span(&value, 1), {});
  EXPECT_EQ(scalar.Size(), 1);
  EXPECT_EQ(scalar.At({}), 3);
  EXPECT_THROW((NDArray<double, 0>(std::span<double>{}, {})), ArrayError);
}

TEST(NDArray, ShapeStrideAndStorageOverflowRejected) {
  std::array<double, 8> data{};
  EXPECT_THROW((Matrix(data, {2, 5})), ArrayError);
  EXPECT_THROW((Matrix(data, {2, 2}, {4, -1})), ArrayError);
  EXPECT_THROW(
      (Matrix(data, {2, 2}, {static_cast<std::ptrdiff_t>(kMaxAllocation), 1})),
      ArrayError);
  EXPECT_THROW((Matrix(data, {kMaxAllocation, 2})), ArrayError);
  EXPECT_THROW(
      ArrayStrideProduct(std::numeric_limits<std::ptrdiff_t>::min(), -1),
      ArrayError);
  EXPECT_THROW(ArrayAdd(std::numeric_limits<std::ptrdiff_t>::max(), 1),
               ArrayError);
  EXPECT_THROW(
      NDArraySlice::Range({}, {}, std::numeric_limits<std::ptrdiff_t>::min()),
      ArrayError);
  EXPECT_THROW((Matrix(data, {1, 1}, {1, 1}, 9)), ArrayError);
}

TEST(NDArray, SingletonExtremeStridesDoNotAdvanceOrOverflow) {
  constexpr auto low = std::numeric_limits<std::ptrdiff_t>::min();
  constexpr auto high = std::numeric_limits<std::ptrdiff_t>::max();
  static_assert(ArrayMagnitude(low) == kMaxAllocation + 1);
  static_assert(ArrayStrideProduct(low, 0) == 0);
  static_assert(ArrayStrideProduct(low, 1) == low);
  static_assert(ArrayStrideProduct(-high, -1) == high);
  std::array<double, 8> data{1, 2, 3, 4};
  Matrix singleton(data, {1, 4}, {low, -1}, 3);
  EXPECT_TRUE(singleton.IsNonOverlapping());
  EXPECT_EQ(singleton.At({0, 3}), 1);
  EXPECT_EQ(singleton.SliceAxis(0, NDArraySlice::Range({}, {}, -1)).At({0, 0}),
            4);
  FillInto(singleton, 7.);
  EXPECT_EQ(data[0], 7.);
  Matrix empty(data, {0, 4}, {low, high});
  EXPECT_TRUE(empty.IsNonOverlapping());
  Matrix broadcast(data, {2, 2}, {0, 1});
  EXPECT_FALSE(broadcast.IsNonOverlapping());
  Matrix interleaved(data, {2, 3}, {3, 2});
  EXPECT_FALSE(interleaved.IsNonOverlapping());
  NDArray<double, 0> scalar(std::span{data}.first(1), {});
  EXPECT_TRUE(scalar.IsNonOverlapping());
  EXPECT_THROW(ArrayStrideProduct(low, -1), ArrayError);
  EXPECT_THROW(ArrayStrideProduct(low, 2), ArrayError);
  EXPECT_THROW(ArrayStrideProduct(high, 2), ArrayError);
  EXPECT_THROW((Matrix(data, {2, 1}, {low, 0})), ArrayError);
  EXPECT_THROW((Matrix(data, {1, 1}, {0, 0}, kMaxAllocation)), ArrayError);
}

TEST(NDArray, CopyHandlesZeroBetaAndRejectsUnsafeAlias) {
  std::array<double, 8> data{1, 2, 3, 4};
  std::array<double, 4> result;
  result.fill(std::numeric_limits<double>::quiet_NaN());
  Matrix source{std::span(data).first(4), {2, 2}};
  Matrix target(result, {2, 2});
  CopyInto(source, target, 2.0, 0.0);
  EXPECT_EQ(result[3], 8);
  CopyInto(source, source, 2.0, 3.0);
  EXPECT_EQ(data[3], 20);
  auto transpose = source.TransposeView({1, 0});
  EXPECT_THROW(CopyInto(source, transpose), ArrayError);
  Matrix overlapping(data, {2, 2}, {1, 1});
  EXPECT_THROW(FillInto(overlapping, 1.0), ArrayError);
  source.At({0, 0}) = std::numeric_limits<double>::quiet_NaN();
  CopyInto(source, target, 0.0, 0.0);
  EXPECT_EQ(result[0], 0);
}

TEST(NDArray, CopyFoldsCommonSuffixWithoutCrossingThreadRanges) {
  std::array<double, 210> input{}, result{};
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<double>(i) / 8 + 1;
  }
  NDArray<const double, 4> physical(input, {3, 2, 5, 7});
  const auto source = physical.TransposeView({1, 0, 2, 3});
  for (bool reversed : {false, true}) {
    NDArray<double, 4> output(result, {2, 3, 5, 7},
                              {105, 35, reversed ? -7 : 7, reversed ? -1 : 1},
                              reversed ? 34 : 0);
    for (bool partial : {false, true}) {
      result.fill(123);
      if (partial) {
        ArrayCopyRange(source, output, 2., 3., 7, 63);
      } else {
        CopyInto(source, output, 2., 3.);
      }
      for (std::size_t i = 0; i < result.size(); ++i) {
        const auto original = ((i / 35) % 3 * 2 + i / 105) * 35 + i % 35;
        const double expected =
            partial && (i < 7 || i >= 63) ? 123 : 2 * input[original] + 3 * 123;
        EXPECT_EQ(output.Read(output.LinearOffset(i)), expected);
      }
    }
  }
}

TEST(NDArray, ReshapeAndStableNorm) {
  std::array<double, 6> data{1e200, -1e200};
  Matrix matrix(data, {2, 3});
  auto flat = matrix.Reshape<1>({6});
  EXPECT_EQ(flat.data(), matrix.data());
  EXPECT_NEAR(Norm(flat) / 1e200, std::sqrt(2.0), 1e-15);
  EXPECT_THROW(matrix.TransposeView({1, 0}).Reshape<1>({6}), ArrayError);
  EXPECT_THROW(matrix.Reshape<1>({7}), ArrayError);
}

TEST(NDArray, DynamicRankDoesNotHaveAnInlineRankLimit) {
  std::array<std::size_t, 80> shape;
  std::array<std::ptrdiff_t, 80> strides;
  shape.fill(1);
  strides.fill(1);
  double value = 4;
  NDArray<double> view(std::span(&value, 1), shape, strides);
  EXPECT_EQ(view.Rank(), 80);
  EXPECT_EQ(view.Size(), 1);
  EXPECT_EQ(Norm(view), 4);
}

TEST(NDArray, NormPropagatesNaNEvenAfterInfinity) {
  std::array<double, 3> values{std::numeric_limits<double>::infinity(), 1,
                               std::numeric_limits<double>::quiet_NaN()};
  NDArray<double, 1> view(values, {3});
  EXPECT_TRUE(std::isnan(Norm(view)));
  values[2] = std::numeric_limits<double>::infinity();
  EXPECT_EQ(Norm(view), std::numeric_limits<double>::infinity());
}

template <class A, class B, class T>
void CheckMatmul(const A& a, const B& b, NDArray<T, 2> c, T alpha, T beta) {
  std::array<T, 32> expected{};
  std::array<T, 256> work{};
  const auto m = c.shape()[0], n = c.shape()[1], k = a.shape()[1];
  ASSERT_LE(m * n, expected.size());
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      T sum{};
      for (std::size_t q = 0; q < k; ++q) {
        sum += a.At({i, q}) * b.At({q, j});
      }
      expected[i * n + j] =
          alpha * sum + (beta == T{} ? T{} : beta * c.At({i, j}));
    }
  }
  ASSERT_LE(MatmulWorkspace(a, b, c), work.size());
  MatmulInto(a, b, c, std::span<T>(work), alpha, beta);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      EXPECT_NEAR(std::abs(c.At({i, j}) - expected[i * n + j]), 0.0, 1e-12);
    }
  }
}

TEST(Matmul, RowColumnMajorPaddedAndReversedInputs) {
  std::array<double, 40> a_data{}, b_data{}, c_data{};
  for (std::size_t i = 0; i < a_data.size(); ++i) {
    a_data[i] = (static_cast<int>(i % 7) - 3) * 0.3;
    b_data[i] = (static_cast<int>(i % 5) - 2) * 0.7;
  }
  Matrix a(a_data, {3, 4}, {8, 1}, 1);
  Matrix b(b_data, {4, 2}, {1, 6});
  Matrix c(c_data, {3, 2}, {1, 5});
  CheckMatmul(a, b, c, 2.0, 0.0);
  CheckMatmul(a.SliceAxis(1, NDArraySlice::Range({}, {}, -1)), b, c, -0.3, 0.8);
  Matrix row_c(c_data, {3, 2}, {4, 1});
  EXPECT_EQ(MatmulWorkspace(a, b, row_c), 0);
  CheckMatmul(a, b, row_c, 1.0, 0.5);
}

TEST(Matmul, ComplexConjugateAndAdjointWithNaNOutput) {
  std::array<Complex, 12> a_data{}, b_data{}, c_data{};
  for (std::size_t i = 0; i < a_data.size(); ++i) {
    a_data[i] =
        Complex(static_cast<double>(i) * 0.2, static_cast<double>(i % 3) * 0.3);
    b_data[i] = Complex(static_cast<double>(i) * 0.1,
                        static_cast<double>(i % 4) * -0.2);
  }
  NDArray<Complex, 2> a(a_data, {3, 4});
  NDArray<Complex, 2> b(b_data, {2, 4});
  NDArray<Complex, 2> c(c_data, {3, 2});
  c_data.fill(Complex(std::numeric_limits<double>::quiet_NaN(), 0));
  CheckMatmul(a.Conjugate(), b.Adjoint(), c, Complex(0.3, 0.2), Complex{});
  CheckMatmul(a, b.TransposeView({1, 0}), c, Complex(0.5, -0.3),
              Complex(0.8, 0.1));
  CheckMatmul(a.Conjugate(), b.Adjoint(), c, Complex(1), Complex(0.5));
}

TEST(Matmul, PackingPreservesComplexComponentsWithoutArithmetic) {
  const auto infinity = std::numeric_limits<double>::infinity();
  const std::array<Complex, 4> values{Complex(infinity, 1), Complex{},
                                      Complex{}, Complex{1}};
  std::array<Complex, 4> right{Complex(infinity, 2), Complex{1}, Complex{1},
                               Complex{1}};
  std::array<Complex, 8> input{}, output{};
  std::array<Complex, 12> scratch{};
  NDArray<Complex, 2> a(input, {2, 2}, {5, -2}, 2);
  NDArray<Complex, 2> b(right, {2, 2});
  NDArray<Complex, 2> c(output, {2, 2}, {5, 2});
  for (std::size_t i = 0; i < values.size(); ++i) {
    a.At({i / 2, i % 2}) = values[i];
  }
  const auto check = [](Complex actual, Complex expected) {
    for (auto parts : {std::array{actual.real(), expected.real()},
                       std::array{actual.imag(), expected.imag()}}) {
      if (std::isnan(parts[1])) {
        EXPECT_TRUE(std::isnan(parts[0]));
      } else {
        EXPECT_EQ(parts[0], parts[1]);
        EXPECT_EQ(std::signbit(parts[0]), std::signbit(parts[1]));
      }
    }
  };
  for (bool conjugated : {false, true}) {
    const auto view = conjugated ? a.Conjugate() : a.AsConst();
    std::array<Complex, 4> packed{};
    for (std::size_t i = 0; i < packed.size(); ++i) {
      packed[i] = view.At({i / 2, i % 2});
    }
    for (auto beta : {Complex{}, Complex(0.5, 0.25)}) {
      std::array<Complex, 4> expected{};
      expected.fill(Complex(infinity, 1));
      FillInto(c, expected[0]);
      ASSERT_EQ(MatmulWorkspace(view, b, c), 8);
      ASSERT_TRUE(BlasGemm(BlasOperation::kNone, BlasOperation::kNone, 2, 2, 2,
                           Complex{1}, packed.data(), 2, right.data(), 2, beta,
                           expected.data(), 2));
      MatmulInto(view, b, c, std::span<Complex>(scratch), Complex{1}, beta);
      for (std::size_t i = 0; i < packed.size(); ++i) {
        check(scratch[i], packed[i]);
        check(c.At({i / 2, i % 2}), expected[i]);
      }
    }
  }
}

TEST(Matmul, FailurePreflightPreservesOutputAndInputs) {
  std::array<double, 12> data{};
  std::array<double, 4> output{7, 7, 7, 7};
  Matrix a(data, {2, 2});
  auto reversed = a.SliceAxis(1, NDArraySlice::Range({}, {}, -1));
  Matrix c(output, {2, 2});
  EXPECT_THROW(MatmulInto(reversed, a, c), ArrayError);
  EXPECT_EQ(output[0], 7);
  EXPECT_THROW(MatmulInto(reversed, a, c, std::span<double>(data)), ArrayError);
  EXPECT_EQ(data[0], 0);
  EXPECT_THROW(MatmulInto(a, a, a), ArrayError);
  Matrix invalid(data, {3, 2});
  EXPECT_THROW(MatmulWorkspace(a, invalid, c), ArrayError);
  EXPECT_FALSE(
      BlasGemm(BlasOperation::kNone, BlasOperation::kNone,
               static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1, 1,
               1, 1.0, data.data(), 1, data.data(), 1, 0.0, output.data(), 1));
  EXPECT_EQ(output[0], 7);
}

TEST(Matmul, EmptyReductionAndZeroAlphaDoNotReadInputsOrOldOutput) {
  std::array<double, 6> output;
  output.fill(std::numeric_limits<double>::quiet_NaN());
  Matrix a(std::span<double>{}, {2, 0});
  Matrix b(std::span<double>{}, {0, 3});
  Matrix c(output, {2, 3});
  MatmulInto(a, b, c);
  EXPECT_EQ(Norm(c), 0);
  std::array<double, 6> nan;
  nan.fill(std::numeric_limits<double>::quiet_NaN());
  Matrix left(nan, {2, 2});
  Matrix right(nan, {2, 3});
  output.fill(std::numeric_limits<double>::quiet_NaN());
  MatmulInto(left, right, c, {}, 0.0, 0.0);
  EXPECT_EQ(Norm(c), 0);
}

TEST(Matmul, PortableKernelDoesNotSkipZeroTimesNaN) {
  std::array<double, 2> a{0, 1};
  std::array<double, 16> b{};
  std::array<double, 8> c{};
  b[0] = std::numeric_limits<double>::quiet_NaN();
  MatmulInto(Matrix(a, {1, 2}), Matrix(b, {2, 8}), Matrix(c, {1, 8}));
  EXPECT_TRUE(std::isnan(c[0]));
}

TEST(NDArray, CopyInnerStridesConjugationAndZeroAlpha) {
  using T = std::complex<double>;
  std::array<T, 60> av{}, bv{};
  for (std::size_t i = 0; i < av.size(); ++i) {
    av[i] = T(static_cast<double>(i % 7), static_cast<double>(i % 11));
  }
  bv.fill(T(2, -1));
  NDArray<T, 3> a(av, {2, 3, 5}, {30, 10, 2});
  NDArray<T, 3> b(bv, {2, 3, 5}, {30, 10, -2}, 8);
  const auto source = a.Conjugate();
  const T alpha(.5, -.2), beta(.3, .1);
  CopyInto(source, b, alpha, beta);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t k = 0; k < 5; ++k) {
        EXPECT_EQ(b.At({i, j, k}),
                  alpha * source.At({i, j, k}) + beta * T(2, -1));
      }
    }
  }
  av.fill(T(std::numeric_limits<double>::quiet_NaN(), 0));
  CopyInto(source, b, T{}, T{});
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t k = 0; k < 5; ++k) {
        EXPECT_EQ(b.At({i, j, k}), T{});
      }
    }
  }
  std::array<double, 2> real{0., -0.}, out{1., -0.};
  NDArray<double, 1> input(real, {2}), output(out, {2});
  CopyInto(input, output, 0., 1.);
  EXPECT_TRUE(std::signbit(out[1]));
}
TEST(NDArray, CheckedSizeAdditionAndFixedDiagnostics) {
  EXPECT_EQ(ArraySizeAdd(kMaxAllocation, 0), kMaxAllocation);
  EXPECT_THROW(ArraySizeAdd(kMaxAllocation, 1), ArrayError);
  EXPECT_THROW(ArraySizeAdd(std::numeric_limits<std::size_t>::max(), 0),
               ArrayError);
  EXPECT_STREQ(ArrayError(ArrayErrorCode::kNumeric).what(),
               "non-finite input or invalid numerical parameter");
  EXPECT_STREQ(ArrayError(ArrayErrorCode::kThread).what(),
               "operation requires the owning thread outside OpenMP regions");
  EXPECT_STREQ(
      ArrayError(ArrayErrorCode::kTopology).what(),
      "MPI execution requires one rank per node; use OpenMP within nodes");
  // Intentionally invalid representation exercises the fallback diagnostic.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  EXPECT_STREQ(ArrayError(static_cast<ArrayErrorCode>(-1)).what(),
               "array error");
}
TEST(NDArray, BoundedPackUnpackUsesLogicalOrderForNonSelfInversePermutation) {
  std::array<double, 24> source_data{}, output_data{};
  NDArray<double, 3> source(source_data, {2, 3, 4});
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t k = 0; k < 4; ++k) {
        source.At({i, j, k}) = static_cast<double>(100 * i + 10 * j + k);
      }
    }
  }
  const auto permuted = source.TransposeView({1, 2, 0}).AsConst();
  NDArray<double, 3> output(output_data, {3, 4, 2}, ArrayOrder::kColumnMajor);
  std::array<double, 5> buffer{};
  for (std::size_t first = 0; first < permuted.Size(); first += buffer.size()) {
    auto block = std::span(buffer).first(
        std::min(buffer.size(), permuted.Size() - first));
    PackRangeInto(permuted, first, block);
    for (std::size_t i = 0; i < block.size(); ++i) {
      const auto logical = first + i;
      EXPECT_EQ(block[i],
                source.At({logical % 2, logical / 8, logical / 2 % 4}));
    }
    UnpackRangeInto(block, first, output);
  }
  for (std::size_t j = 0; j < 3; ++j) {
    for (std::size_t k = 0; k < 4; ++k) {
      for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(output.At({j, k, i}), source.At({i, j, k}));
      }
    }
  }
}

TEST(NDArray,
     BoundedPackPreservesSpecialValuesAndConjugationWithoutArithmetic) {
  const auto infinity = std::numeric_limits<double>::infinity();
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  const std::array<Complex, 6> pattern{
      Complex(infinity, 1), Complex(1, -infinity), Complex(0., -0.),
      Complex(-0., 0.),     Complex(nan, 2),       Complex(3, nan)};
  for (bool reversed : {false, true}) {
    std::array<Complex, 12> input{}, dest{};
    NDArray<Complex, 2> source(input, {2, 3}, {3, reversed ? -1 : 1},
                               reversed ? 2 : 0);
    NDArray<Complex, 2> output(dest, {2, 3}, {-1, 4}, 1);
    for (std::size_t i = 0; i < 6; ++i) {
      source.At({i / 3, i % 3}) = pattern[i];
    }
    for (bool conjugated : {false, true}) {
      const auto view = conjugated ? source.Conjugate() : source.AsConst();
      std::array<Complex, 2> buffer{};
      for (std::size_t first = 0; first < 6; first += buffer.size()) {
        PackRangeInto(view, first, std::span(buffer));
        UnpackRangeInto(buffer, first, output);
      }
      for (std::size_t i = 0; i < 6; ++i) {
        const auto actual = output.At({i / 3, i % 3});
        const auto expected = conjugated ? std::conj(pattern[i]) : pattern[i];
        for (auto components : {std::array{actual.real(), expected.real()},
                                std::array{actual.imag(), expected.imag()}}) {
          if (std::isnan(components[1])) {
            EXPECT_TRUE(std::isnan(components[0]));
          } else {
            EXPECT_EQ(components[0], components[1]);
            EXPECT_EQ(std::signbit(components[0]), std::signbit(components[1]));
          }
        }
      }
    }
  }
}

TEST(NDArray, BoundedPackHandlesBroadcastEmptyAndScalarViews) {
  std::array<double, 3> data{1, 2, 3};
  NDArray<const double, 2> broadcast(data, {4, 3}, {0, 1});
  std::array<double, 2> buffer{};
  for (std::size_t first = 0; first < broadcast.Size(); first += 2) {
    PackRangeInto(broadcast, first, std::span(buffer));
    EXPECT_EQ(buffer[0], data[first % 3]);
    EXPECT_EQ(buffer[1], data[(first + 1) % 3]);
  }
  NDArray<double, 0> scalar(data, {});
  PackRangeInto(scalar, 0, std::span(buffer).first(1));
  EXPECT_EQ(buffer[0], 1.);
  buffer[0] = 7.;
  UnpackRangeInto(std::span(buffer).first(1), 0, scalar);
  EXPECT_EQ(data[0], 7.);
  PackRangeInto(scalar, 1, std::span<double>{});
  UnpackRangeInto(std::span<const double>{}, 1, scalar);
  Matrix empty({}, {0, 3});
  PackRangeInto(empty, 0, std::span<double>{});
  UnpackRangeInto(std::span<const double>{}, 0, empty);
}

TEST(NDArray, BoundedPackCrossesNegativeAffineSuffixAndSingleton) {
  std::array<double, 6> input{1, 2, 3, 4, 5, 6};
  std::array<double, 13> dest{};
  std::array<double, 4> buffer{};
  constexpr auto singleton = std::numeric_limits<std::ptrdiff_t>::min();
  NDArray<const double, 3> source(input, {2, 1, 3}, {-3, singleton, -1}, 5);
  NDArray<double, 3> output(dest, {2, 1, 3}, {8, singleton, 2});
  PackRangeInto(source, 1, std::span(buffer));
  EXPECT_EQ(buffer, (std::array<double, 4>{5, 4, 3, 2}));
  UnpackRangeInto(buffer, 1, output);
  EXPECT_EQ(dest,
            (std::array<double, 13>{0, 0, 5, 0, 4, 0, 0, 0, 3, 0, 2, 0, 0}));
}

TEST(NDArray, BoundedPackUnpackPreflightPreservesAllBuffers) {
  std::array<double, 4> values{1, 2, 3, 4}, buffer{11, 12, 13, 14};
  const auto original_values = values, original_buffer = buffer;
  Matrix view(values, {2, 2}), overlapping(values, {2, 2}, {0, 1});
  EXPECT_THROW(PackRangeInto(view, 1, std::span(buffer)), ArrayError);
  EXPECT_THROW(PackRangeInto(view, std::numeric_limits<std::size_t>::max(),
                             std::span<double>{}),
               ArrayError);
  EXPECT_THROW(PackRangeInto(view, 0, std::span(values)), ArrayError);
  EXPECT_THROW(UnpackRangeInto(buffer, 1, view), ArrayError);
  EXPECT_THROW(
      UnpackRangeInto(buffer, std::numeric_limits<std::size_t>::max(), view),
      ArrayError);
  EXPECT_THROW(UnpackRangeInto(values, 0, view), ArrayError);
  EXPECT_THROW(UnpackRangeInto(buffer, 0, overlapping), ArrayError);
  EXPECT_EQ(values, original_values);
  EXPECT_EQ(buffer, original_buffer);
}
}  // namespace autoqc
