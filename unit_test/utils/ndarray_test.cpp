#include <bit>
#include <cstdint>

#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"

#if defined(AUTOQC_TEST_MPI)
#include <span>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/threading.hpp"
#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif

#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <string_view>
#include <thread>

#include <gtest/gtest.h>

#include "utils/einsum.hpp"
#include "utils/ga.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

namespace autoqc {
inline constexpr MpiTopology kArrayTestTopology{
    .max_ranks_per_node = 4,
    .node_threads = 8,
    .node_memory_bytes = 512UZ * 1024 * 1024};

template <class T>
T MpiTestValue(double x, double y = 0) {
  if constexpr (std::is_arithmetic_v<T>) {
    return T(x);
  } else {
    return T(ArrayReal<T>(x), ArrayReal<T>(y));
  }
}

TEST(NDArrayMpi, ValidationFailureOnOneRankPreservesEveryOutput) {
  MpiArrayContext context(MPI_COMM_WORLD, kArrayTestTopology);
  std::array<double, 6> data{1, 2, 3, 4, 5, 6}, scratch{};
  const auto original = data;
  NDArray<double, 2> a(data, {2, 3});
  auto work = std::span(scratch);
  EXPECT_THROW(
      MpiBroadcastInto(context, a, work.first(context.Rank() == 0 ? 5 : 6), 0),
      ArrayError);
  EXPECT_EQ(data, original);
  EXPECT_THROW(MpiAllreduceSumInto(
                   context, a, a, context.Rank() == 0 ? std::span(data) : work),
               ArrayError);
  EXPECT_EQ(data, original);
  EXPECT_THROW(context.Require(context.Rank() != 0), ArrayError);
  EXPECT_THROW(MpiBroadcastInto(context, a, work, context.Rank() == 0 ? -1 : 0),
               ArrayError);
  EXPECT_THROW(MpiBroadcastInto(context, a, work,
                                context.Rank() == 0 ? context.Size() : 0),
               ArrayError);
  NDArray<double, 2> overlap(data, {2, 3},
                             context.Rank() == 0
                                 ? std::array<std::ptrdiff_t, 2>{0, 1}
                                 : std::array<std::ptrdiff_t, 2>{3, 1});
  EXPECT_THROW(MpiAllreduceSumInto(context, a, overlap, work), ArrayError);
  EXPECT_EQ(data, original);
}

template <class T>
void CheckDistributedContraction() {
  MpiArrayContext context(MPI_COMM_WORLD, kArrayTestTopology);
  // K=3 gives uneven partitions and an empty rank in the four-rank run.
  const std::size_t begin = 3 * context.Rank() / context.Size();
  const std::size_t end = 3 * (context.Rank() + 1) / context.Size();
  std::array<T, 48> av{}, bv{};
  NDArray<T, 2> a(av, {16, end - begin}), b(bv, {end - begin, 16});
  for (std::size_t i = 0; i < 16; ++i) {
    for (std::size_t k = begin; k < end; ++k) {
      a.At({i, k - begin}) = MpiTestValue<T>(i + k + 1, .25 * as<double>(k));
      b.At({k - begin, i}) = MpiTestValue<T>(as<int>(i) - as<int>(k), -.5);
    }
  }
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  BudgetAllocator budget(SystemAllocator());
  {
    EinsumPlan<T> plan(budget.GetAllocator(), "ik,kj->ij", inputs);
    std::array<std::array<T, 256>, 2> results{};
    std::array<std::array<T, 2048>, 2> scratch{};
    std::array<int, 2> workers{};
    context.Require(plan.WorkspaceElements() <= scratch[0].size());
    const auto allocations = budget.Stats().allocations;
#ifdef _OPENMP
#pragma omp parallel for num_threads(2)
#endif
    for (int replica = 0; replica < 2; ++replica) {
      plan.Execute(inputs, NDArray<T, 2>(results[replica], {16, 16}),
                   scratch[replica]);
#ifdef _OPENMP
      workers[replica] = omp_get_thread_num();
#endif
    }
#ifdef _OPENMP
    EXPECT_NE(workers[0], workers[1]);
#else
    EXPECT_EQ(workers[0], workers[1]);
#endif
    EXPECT_EQ(results[0], results[1]);
    NDArray<T, 2> result(results[0], {16, 16});
    MpiAllreduceSumInto(context, result, result, std::span(scratch[0]));
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t i = 0; i < 16; ++i) {
      for (std::size_t j = 0; j < 16; ++j) {
        T expected{};
        for (std::size_t k = 0; k < 3; ++k) {
          expected += MpiTestValue<T>(i + k + 1, .25 * as<double>(k)) *
                      MpiTestValue<T>(as<int>(j) - as<int>(k), -.5);
        }
        EXPECT_LT(std::abs(result.At({i, j}) - expected), 1e-11);
      }
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(NDArrayMpi, RealAndComplexEinsumWithOpenMpAndEmptyRanks) {
  CheckDistributedContraction<double>();
  CheckDistributedContraction<std::complex<double>>();
}
}  // namespace autoqc

int main(int argc, char** argv) {
  int provided = 0;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) !=
      MPI_SUCCESS) {
    return 2;
  }
  if (provided < MPI_THREAD_FUNNELED) {
    MPI_Abort(MPI_COMM_WORLD, 2);
    return 2;
  }
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  int local = 1, global = 1;
  try {
    local = RUN_ALL_TESTS();
  } catch (...) {
    MPI_Abort(MPI_COMM_WORLD, 3);
    return 3;
  }
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return global;
}

#else
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/einsum.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/symmetry.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#if ((defined(AUTOQC_USE_MKL)))
#include <mkl_service.h>
#endif

// ndarray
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

template <class T>
static void CheckCopyAffineLayouts() {
  struct Case {
    std::array<std::size_t, 3> shape;
    std::array<std::ptrdiff_t, 3> input, output;
  };
  const auto scalar = [](double x, double y = 0) -> T {
    if constexpr (std::is_arithmetic_v<T>) {
      return x;
    } else {
      return T{x, y};
    }
  };
  const std::array cases{Case{{3, 5, 7}, {35, 7, 1}, {1, 3, 15}},
                         Case{{3, 5, 7}, {1, 3, 15}, {35, 7, 1}},
                         Case{{3, 5, 7}, {-35, -7, -1}, {35, 7, 1}},
                         Case{{3, 5, 7}, {35, 7, 1}, {-35, -7, -1}},
                         Case{{3, 5, 7}, {70, 14, 2}, {35, 7, 1}},
                         Case{{3, 5, 7}, {0, 0, 0}, {35, 7, 1}},
                         Case{{3, 5, 1}, {5, 1, 91}, {1, 3, -77}},
                         Case{{3, 5, 1}, {1, 3, -77}, {5, 1, 91}},
                         Case{{3, 5, 1}, {10, 1, 1}, {5, 1, 91}},
                         Case{{1, 1, 1}, {-37, 21, 91}, {17, -31, -92}},
                         Case{{0, 3, 5}, {15, 5, 1}, {1, 1, 3}}};
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const auto& test : cases) {
    const auto origin = [&](const auto& strides) {
      std::ptrdiff_t result = 3;
      for (std::size_t a = 0; a < 3; ++a) {
        if (test.shape[a] && strides[a] < 0) {
          result -= strides[a] * as<std::ptrdiff_t>(test.shape[a] - 1);
        }
      }
      return as<std::size_t>(result);
    };
    const auto io = origin(test.input), oo = origin(test.output);
    for (const bool conjugated : {false, true}) {
      for (const auto weights : {std::array{scalar(1), scalar(0)},
                                 std::array{scalar(2, .3), scalar(3, -.1)},
                                 std::array{scalar(0), scalar(0)},
                                 std::array{scalar(0), scalar(2, .1)}}) {
        const auto [alpha, beta] = weights;
        std::array<T, 256> input{}, output{}, expected{}, initial{};
        for (std::size_t p = 0; p < input.size(); ++p) {
          input[p] = alpha == T{} ? scalar(nan)
                                  : scalar(.03 * as<double>(p % 19 + 1),
                                           .02 * as<double>(p % 13 + 1));
          initial[p] = beta == T{} ? scalar(nan)
                                   : scalar(.04 * as<double>(p % 17 + 1),
                                            .01 * as<double>(p % 11 + 1));
        }
        if (alpha != T{}) {
          input[3] = scalar(-0., 0.);
          input[4] = scalar(std::numeric_limits<double>::denorm_min());
          input[5] = scalar(std::numeric_limits<double>::infinity());
          input[6] = scalar(nan, 1.);
        }
        output = initial;
        expected = initial;
        const NDArray<const T, 3> source(input, test.shape, test.input, io,
                                         conjugated);
        NDArray<T, 3> target(output, test.shape, test.output, oo);
        for (std::size_t i = 0; i < test.shape[0]; ++i) {
          for (std::size_t j = 0; j < test.shape[1]; ++j) {
            for (std::size_t k = 0; k < test.shape[2]; ++k) {
              const auto position = [&](const auto& strides, std::size_t base) {
                return as<std::size_t>(as<std::ptrdiff_t>(base) +
                                       strides[0] * as<std::ptrdiff_t>(i) +
                                       strides[1] * as<std::ptrdiff_t>(j) +
                                       strides[2] * as<std::ptrdiff_t>(k));
              };
              const auto in = position(test.input, io),
                         out = position(test.output, oo);
              const auto x = conjugated ? ArrayConjugate(input[in]) : input[in];
              const auto value = alpha == T{} ? T{} : alpha * x;
              expected[out] =
                  beta == T{} ? value
                              : (alpha == T{} ? beta * initial[out]
                                              : value + beta * initial[out]);
            }
          }
        }
        const auto verify = [&] {
          const auto component = [](double actual, double expected) {
            if (std::isnan(expected)) {
              EXPECT_TRUE(std::isnan(actual));
            } else if (std::isinf(expected)) {
              EXPECT_EQ(actual, expected);
            } else {
              EXPECT_NEAR(actual, expected, 1e-13);
              if (expected == 0) {
                EXPECT_EQ(std::signbit(actual), std::signbit(expected));
              }
            }
          };
          for (std::size_t p = 0; p < output.size(); ++p) {
            if constexpr (std::is_arithmetic_v<T>) {
              component(output[p], expected[p]);
            } else {
              component(output[p].real(), expected[p].real());
              component(output[p].imag(), expected[p].imag());
            }
          }
        };
        CopyInto(source, target, alpha, beta);
        verify();
        output = initial;
        const auto run = test.shape.back();
        const auto middle = run ? ((source.Size() / run) / 2) * run : 0;
        ArrayCopyRange(source, target, alpha, beta, 0, middle);
        ArrayCopyRange(source, target, alpha, beta, middle, source.Size());
        verify();
      }
    }
  }
}

TEST(NDArray, CopyHandlesZeroBetaAndRejectsUnsafeAlias) {
  CheckCopyAffineLayouts<double>();
  CheckCopyAffineLayouts<Complex>();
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

TEST(NDArray, CopyOuterCarriesPreserveHighRankStridesAndSplitRanges) {
  // An unaligned split in a strided row would let adjacent workers
  // write overlapping ranges. Exercise odd extents above the OMP cutoff.
  {
    constexpr auto m = 189UZ, n = 197UZ;
    auto data = Buffer<double>::Create(SystemAllocator(), 2 * m * n);
    ASSERT_TRUE(data);
    const auto buf = data.Value().Span();
    for (auto i = 0UZ; i < m * n; ++i) {
      buf[i] = as<double>(i);
    }
    const auto source = NDArray<const double, 2>(buf.first(m * n), {n, m})
                            .TransposeView({1, 0});
    const NDArray<double, 2> out(buf.last(m * n), {m, n});
    EXPECT_THROW(ArrayCopyRange(source, out, 1., 0., 0, 1), ArrayError);
    ArrayCopyWithThreads(source, out, -1., 0., 3);
    for (auto i = 0UZ; i < out.Size(); ++i) {
      ASSERT_EQ(out.data()[i], -as<double>((i % n) * m + i / n));
    }
  }
  const auto check = []<class T>() {
    struct Layout {
      std::array<std::size_t, 6> shape;
      std::array<std::ptrdiff_t, 6> input, output;
      std::size_t input_origin, output_origin;
    };
    constexpr std::array<Layout, 5> layouts{{
        {{2, 3, 2, 1, 3, 2}, {36, 12, 6, 6, 2, 1}, {1, 8, 4, 72, 24, 2}, 1, 2},
        {{2, 3, 2, 1, 3, 2},
         {1, -8, 4, 72, 24, 2},
         {36, 12, 6, 6, 2, 1},
         17,
         2},
        {{2, 1, 3, 1, 2, 3},
         {18, 99, 6, -15, 3, -1},
         {1, -7, 2, -23, 6, 12},
         3,
         2},
        {{2, 3, 1, 2, 2, 3},
         {-36, 12, -55, 6, 3, 1},
         {48, 16, -9, 8, 4, 1},
         38,
         3},
        {{2, 3, 1, 2, 2, 3}, {48, 16, 0, 6, 3, 1}, {60, 20, 0, 6, 3, 1}, 1, 3},
    }};
    const auto scalar = [](double re, double im = 0) -> T {
      if constexpr (std::is_arithmetic_v<T>) {
        return re;
      } else {
        return {re, im};
      }
    };
    for (const auto& test : layouts) {
      for (const bool conjugated : {false, true}) {
        for (const auto [alpha, beta] :
             {std::pair{T{1}, T{}}, std::pair{scalar(.7, -.2), scalar(.3, .1)},
              std::pair{T{}, scalar(-.5)}}) {
          std::array<T, 256> input{}, output{}, initial{}, expected{};
          for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] =
                scalar(std::sin(as<double>(i)), .2 * std::cos(as<double>(i)));
            initial[i] = scalar(-.2 * as<double>(i), .03 * as<double>(i));
          }
          output = expected = initial;
          for (std::size_t i = 0; i < test.shape[0]; ++i) {
            for (std::size_t j = 0; j < test.shape[1]; ++j) {
              for (std::size_t k = 0; k < test.shape[2]; ++k) {
                for (std::size_t l = 0; l < test.shape[3]; ++l) {
                  for (std::size_t m = 0; m < test.shape[4]; ++m) {
                    for (std::size_t n = 0; n < test.shape[5]; ++n) {
                      const std::array at{i, j, k, l, m, n};
                      const auto address = [&](const auto& strides,
                                               std::size_t origin) {
                        auto result = as<std::ptrdiff_t>(origin);
                        for (std::size_t axis = 0; axis < at.size(); ++axis) {
                          result +=
                              as<std::ptrdiff_t>(at[axis]) * strides[axis];
                        }
                        return as<std::size_t>(result);
                      };
                      auto value =
                          input[address(test.input, test.input_origin)];
                      if constexpr (!std::is_arithmetic_v<T>) {
                        if (conjugated) {
                          value = std::conj(value);
                        }
                      }
                      const auto target =
                          address(test.output, test.output_origin);
                      expected[target] =
                          alpha == T{} ? beta * initial[target]
                                       : alpha * value + beta * initial[target];
                    }
                  }
                }
              }
            }
          }
          const NDArray<const T, 6> source(input, test.shape, test.input,
                                           test.input_origin, conjugated);
          NDArray<T, 6> target(output, test.shape, test.output,
                               test.output_origin);
          CopyInto(source, target, alpha, beta);
          const auto verify = [&] {
            for (std::size_t i = 0; i < output.size(); ++i) {
              EXPECT_NEAR(std::abs(output[i] - expected[i]), 0, 1e-12);
            }
          };
          verify();
          output = initial;
          const auto first = test.shape.back(), middle = source.Size() / 2;
          ArrayCopyRange(source.AsDynamic(), target.AsDynamic(), alpha, beta, 0,
                         first);
          ArrayCopyRange(source.AsDynamic(), target.AsDynamic(), alpha, beta,
                         first, middle);
          ArrayCopyRange(source.AsDynamic(), target.AsDynamic(), alpha, beta,
                         middle, source.Size());
          verify();
        }
      }
    }
  };
  check.template operator()<double>();
  check.template operator()<Complex>();
}

TEST(NDArray, FillColumnMajorSubspan) {
  std::array<Complex, 8> data{};
  data.front() = Complex(7, -1);
  data.back() = Complex(9, 2);
  const NDArray<Complex, 2> matrix(data, {2, 3}, {1, 2}, 1);
  const Complex value(3, -4);
  FillInto(matrix, value);
  EXPECT_EQ(data, (std::array<Complex, 8>{Complex(7, -1), value, value, value,
                                          value, value, value, Complex(9, 2)}));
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
    a_data[i] = (as<int>(i % 7) - 3) * 0.3;
    b_data[i] = (as<int>(i % 5) - 2) * 0.7;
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
    a_data[i] = Complex(as<double>(i) * 0.2, as<double>(i % 3) * 0.3);
    b_data[i] = Complex(as<double>(i) * 0.1, as<double>(i % 4) * -0.2);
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

}  // namespace autoqc

// Einsum planning and execution
namespace autoqc {

TEST(Einsum, PackedGramChecksStridesRebindingAndOldOutput) {
  constexpr auto n = 49UZ, nq = 7UZ, cols = 8UZ;
  std::array<Complex, nq * n * cols> x{}, y{};
  std::array<Complex, n * n> z{};
  for (auto i = 0UZ; i < x.size(); ++i) {
    x[i] = {as<double>(i % 5), -as<double>(i % 7)};
    y[i] = {as<double>(i % 3), as<double>(i % 11)};
  }
  const NDArray<const Complex, 3> a(x, {nq, n, cols}), b(y, {nq, n, cols}),
      other(x, {nq, n, cols}, {cols, nq * cols, 1});
  const NDArray<Complex, 2> out(z, {n, n});
  const auto test = [&](auto right, bool rebind) {
    std::array inputs{a.AsDynamic(), right.AsDynamic()};
    BudgetAllocator budget(SystemAllocator());
    EinsumPlan<Complex> plan(budget.GetAllocator(), "qpi,qsi->ps", inputs);
    auto work = Buffer<Complex>::Create(budget.GetAllocator(),
                                        plan.WorkspaceElements());
    ASSERT_TRUE(work);
    const auto count = budget.Stats().allocations;
    z.fill(Complex(std::numeric_limits<double>::quiet_NaN()));
    const auto check = [&](auto source, double beta) {
      const auto old = z;
      inputs[1] = source.AsDynamic();
      plan.Execute(inputs, out, work.Value().Span(), .5, beta);
      EXPECT_EQ(budget.Stats().allocations, count);
      for (auto p = 0UZ; p < n; ++p) {
        for (auto s = 0UZ; s < n; ++s) {
          auto expected = beta == 0 ? Complex{} : beta * old[p * n + s];
          for (auto q = 0UZ; q < nq; ++q) {
            for (auto i = 0UZ; i < cols; ++i) {
              expected += .5 * a.At({q, p, i}) * source.At({q, s, i});
            }
          }
          ASSERT_LT(std::abs(expected - z[p * n + s]), 1e-11);
        }
      }
    };
    check(right, 0.);
    check(right, .25);
    z[1] += Complex(1., 2.);
    check(right, 1.);
    if (rebind) {
      check(b.Conjugate(), 1.);
    }
  };
  test(a.Conjugate(), true);
  test(other.Conjugate(), false);
}

TEST(Einsum, TensorNetworksMatchIndependentIndexEnumeration) {
  for (std::string_view expression :
       {"mi,na,mnkl,kj,lb->iajb", "ij,jk,kl,lm->im", "abc,acd,bd->",
        "ii,ij,jk->k", "abc,cbd->da", "ab,bc,ca->", "abc,bd,ce->ade",
        "ab,ab,ab->", "ij,kl->ik", "imjn,lnkm->ijkl"}) {
    SCOPED_TRACE(expression);
    PmrResource resource(SystemAllocator());
    std::pmr::vector<NDArray<const double>> inputs(&resource);
    std::array<std::array<double, 256>, 5> storage{};
    std::array<std::array<std::size_t, 8>, 5> shape{};
    std::array<std::array<std::ptrdiff_t, 8>, 5> strides{};
    std::array<std::string_view, 5> labels{};
    std::array<int, 128> axis;
    axis.fill(-1);
    std::size_t rank = 0;
    const auto arrow = expression.find("->");
    const auto output_labels = expression.substr(arrow + 2);
    std::size_t begin = 0;
    while (begin <= arrow) {
      auto end = expression.find(',', begin);
      if (end == std::string_view::npos || end > arrow) {
        end = arrow;
      }
      const auto operand = inputs.size();
      labels[operand] = expression.substr(begin, end - begin);
      auto dims = std::span(shape[operand]).first(labels[operand].size());
      std::fill(dims.begin(), dims.end(), 2);
      auto steps = std::span(strides[operand]).first(dims.size());
      ContiguousStrides(dims, steps);
      for (auto label : labels[operand]) {
        if (axis[as<unsigned char>(label)] < 0) {
          axis[as<unsigned char>(label)] = as<int>(rank++);
        }
      }
      for (std::size_t i = 0; i < storage[operand].size(); ++i) {
        storage[operand][i] = as<double>((i * 7 + operand * 3) % 11) - 5;
      }
      inputs.emplace_back(storage[operand], dims, steps);
      if (end == arrow) {
        break;
      }
      begin = end + 1;
    }
    std::array<double, 256> expected{}, output{};
    const auto index = [&](std::string_view term, std::size_t assignment) {
      std::size_t result = 0;
      for (auto label : term) {
        result =
            result * 2 + ((assignment >> axis[as<unsigned char>(label)]) & 1);
      }
      return result;
    };
    for (std::size_t assignment = 0; assignment < (std::size_t{1} << rank);
         ++assignment) {
      double product = 1;
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        product *= storage[i][index(labels[i], assignment)];
      }
      expected[index(output_labels, assignment)] += product;
    }
    std::array<std::size_t, 8> dims{};
    std::array<std::ptrdiff_t, 8> steps{};
    auto output_shape = std::span(dims).first(output_labels.size());
    std::fill(output_shape.begin(), output_shape.end(), 2);
    auto output_strides = std::span(steps).first(output_labels.size());
    ContiguousStrides(output_shape, output_strides);
    for (auto mode :
         {EinsumOptimize::kGreedy, EinsumOptimize::kDynamicProgramming}) {
      EinsumPlan<double> plan(SystemAllocator(), expression, inputs,
                              kMaxAllocation, mode);
      auto work =
          Buffer<double>::Create(SystemAllocator(), plan.WorkspaceElements());
      ASSERT_TRUE(work);
      output.fill(0);
      plan.Execute(inputs,
                   NDArray<double>(output, output_shape, output_strides),
                   work.Value().Span());
      for (std::size_t i = 0; i < ArrayProduct(output_shape); ++i) {
        EXPECT_EQ(output[i], expected[i]);
      }
    }
  }
}

template <class T>
void CheckCompiledAoMo() {
  // Dimensions alone construct the complete plan; no numerical input exists
  // yet.
  constexpr std::size_t nao = 2;
  constexpr auto path = MakeEinsumPath<T>(
      "mi,na,mnkl,kj,lb->iajb", std::array<std::size_t, 2>{nao, 3},
      std::array<std::size_t, 2>{nao, 4},
      std::array<std::size_t, 4>{nao, nao, nao, nao},
      std::array<std::size_t, 2>{nao, 5}, std::array<std::size_t, 2>{nao, 6});
  constexpr std::array<std::ptrdiff_t, 12> strides{3,  1, 4, 1, 8, 4,
                                                   -2, 1, 5, 1, 6, 1};
  constexpr bool complex = !std::is_arithmetic_v<T>;
  constexpr auto plan =
      MakeEinsumPlan(path, {4, EinsumThreading::kAuto}, kMaxAllocation, strides,
                     std::array{false, false, complex, false, false});
  static_assert(plan.Operations() == path.operations && plan.Steps() == 4);
  static_assert(plan.OutputShape()[0] == 3 && plan.OutputShape()[3] == 6);
  static_assert(plan.WorkspaceElements() > 0);
  static_assert(std::is_trivially_destructible_v<decltype(plan)>);
  std::array<T, 16> aa{}, bb{}, gg{}, cc{}, dd{};
  for (std::size_t i = 0; i < aa.size(); ++i) {
    const auto value = [&](std::size_t modulus, double imaginary) -> T {
      const double real = as<double>(i % modulus) / 8 - .25;
      if constexpr (complex) {
        return {real, imaginary};
      } else {
        return real + imaginary;
      }
    };
    aa[i] = value(7, .25);
    bb[i] = value(5, -.125);
    gg[i] = value(11, as<double>(i % 3) / 4);
    cc[i] = value(3, .375);
    dd[i] = value(2, -.25);
  }
  NDArray<T, 2> a(aa, {nao, 3}), b(bb, {nao, 4}), c(cc, {nao, 5}),
      d(dd, {nao, 6});
  NDArray<const T, 4> g(gg, {nao, nao, nao, nao}, {8, 4, -2, 1}, 2, complex);
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst(),
                          g.AsDynamic().AsConst(), c.AsDynamic().AsConst(),
                          d.AsDynamic().AsConst()};
  std::array<T, 360> yy{}, rr{}, frozen_values{};
  NDArray<T, 4> output(yy, {3, 4, 5, 6}, {120, 30, 6, -1}, 5);
  NDArray<T, 4> reference(rr, {3, 4, 5, 6}, {120, 30, 6, -1}, 5);
  NDArray<T, 4> frozen_output(frozen_values, {3, 4, 5, 6}, {120, 30, 6, -1}, 5);
  BudgetAllocator budget(SystemAllocator());
  {
    auto labels = path.labels;
    std::array<std::span<const int>, inputs.size()> ports;
    auto offset = 0UZ;
    for (auto i = 0UZ; i < inputs.size(); ++i) {
      ports[i] = std::span(labels).subspan(offset, path.ranks[i]);
      offset += path.ranks[i];
    }
    const auto free = std::span(path.output).first(path.output_rank);
    auto steps = path.order;
    const auto execution = EinsumExecutionPolicy{4, EinsumThreading::kAuto};
    EinsumPlan<T> bound(budget.GetAllocator(), path, inputs, kMaxAllocation,
                        execution, frozen_output.strides());
    EinsumPlan<T> frozen(budget.GetAllocator(), ports, free, steps, inputs,
                         kMaxAllocation, execution, frozen_output.strides());
    EXPECT_EQ(bound.WorkspaceBytes(), frozen.WorkspaceBytes());
    EXPECT_EQ(bound.PackingBytes(), frozen.PackingBytes());
    EXPECT_EQ(bound.Operations(), frozen.Operations());
    EXPECT_EQ(bound.Steps(), frozen.Steps());
    auto bad_order = steps;
    bad_order[0] = {1, 1};
    EXPECT_THROW((EinsumPlan<T>(budget.GetAllocator(), ports, free,
                                std::span(path.order).first(3), inputs)),
                 ArrayError);
    EXPECT_THROW(
        (EinsumPlan<T>(budget.GetAllocator(), ports, free, bad_order, inputs)),
        ArrayError);
    if (bound.WorkspaceBytes()) {
      EXPECT_THROW(
          (EinsumPlan<T>(budget.GetAllocator(), ports, free, path.order, inputs,
                         bound.WorkspaceBytes() - 1, execution,
                         frozen_output.strides())),
          ArrayError);
    }
    // Labels and the order are imported; execution retains no borrowed recipe.
    labels.fill(-42);
    steps.fill({0, 0});
    auto work = Buffer<T>::Create(
        budget.GetAllocator(),
        std::max(plan.WorkspaceElements(), frozen.WorkspaceElements()));
    ASSERT_TRUE(work);
    EinsumPlan<T> runtime(budget.GetAllocator(), path, inputs, kMaxAllocation,
                          {4, EinsumThreading::kAuto});
    EXPECT_EQ(plan.WorkspaceBytes(), runtime.WorkspaceBytes());
    for (std::size_t step = 0; step < plan.Steps(); ++step) {
      EXPECT_EQ(plan.Schedule(step).threading,
                runtime.Schedule(step).threading);
      EXPECT_EQ(plan.Schedule(step).threads, runtime.Schedule(step).threads);
    }
    for (T alpha : {T{1}, T{.5}, T{0}}) {
      yy.fill(T{2});
      rr.fill(T{2});
      frozen_values.fill(T{2});
      const auto allocations = budget.Stats().allocations;
      plan.Execute(inputs, output, work.Value().Span(), alpha, T{.25});
      runtime.Execute(inputs, reference, work.Value().Span(), alpha, T{.25});
      frozen.Execute(inputs, frozen_output, work.Value().Span(), alpha, T{.25});
      EXPECT_EQ(budget.Stats().allocations, allocations);
      for (std::size_t i = 0; i < yy.size(); ++i) {
        EXPECT_LT(std::abs(yy[i] - rr[i]), 1e-11);
        EXPECT_LT(std::abs(frozen_values[i] - rr[i]), 1e-11);
      }
      for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t x = 0; x < 4; ++x) {
          for (std::size_t j = 0; j < 5; ++j) {
            for (std::size_t y = 0; y < 6; ++y) {
              T sum{};
              for (std::size_t m = 0; m < nao; ++m) {
                for (std::size_t n = 0; n < nao; ++n) {
                  for (std::size_t k = 0; k < nao; ++k) {
                    for (std::size_t l = 0; l < nao; ++l) {
                      sum += a.At({m, i}) * b.At({n, x}) * g.At({m, n, k, l}) *
                             c.At({k, j}) * d.At({l, y});
                    }
                  }
                }
              }
              EXPECT_LT(
                  std::abs(output.At({i, x, j, y}) - (alpha * sum + T{.5})),
                  1e-11);
            }
          }
        }
      }
    }
  }
  const std::array unary_inputs{g.AsDynamic()};
  {
    const EinsumPlan<T> permute(budget.GetAllocator(), "ijkl->likj",
                                unary_inputs);
    std::array<T, 16> values;
    values.fill(T{std::numeric_limits<double>::quiet_NaN()});
    const NDArray<T, 4> out(values, {2, 2, 2, 2}, {8, 4, 2, -1}, 1);
    permute.Execute(unary_inputs, out, {}, -.5, 0.);
    permute.Execute(unary_inputs, out, {}, 1., 1.);
    for (auto i = 0UZ; i < values.size(); ++i) {
      const auto p = i / 8, q = i / 4 % 2, r = i / 2 % 2, s = i % 2;
      EXPECT_EQ(out.At({p, q, r, s}), .5 * g.At({q, s, r, p}));
    }
    if constexpr (complex) {
      const std::array plain{g.AsDynamic().Conjugate()};
      const EinsumPlan<T> scatter(budget.GetAllocator(), "ijkl->ijlk", plain);
      const NDArray<T, 4> dense(values, {2, 2, 2, 2});
      values.fill(T{std::numeric_limits<double>::quiet_NaN()});
      scatter.Execute(plain, dense, {}, .5, 0.);
      scatter.Execute(plain, dense, {}, -1., 1.);
      for (auto i = 0UZ; i < values.size(); ++i) {
        const auto p = i / 8, q = i / 4 % 2, r = i / 2 % 2, s = i % 2;
        EXPECT_EQ(values[i], -.5 * std::conj(g.At({p, q, s, r})));
      }
    }
  }
  const std::array unary_axes{0, 0, 1, 1};
  const std::array unary_labels{std::span<const int>(unary_axes)};
  const std::span<const std::pair<std::size_t, std::size_t>> no_steps;
  std::array<T, 1> scalar{};
  const NDArray<T> scalar_output(scalar, std::span<const std::size_t>{},
                                 std::span<const std::ptrdiff_t>{});
  {
    EinsumPlan<T> unary(budget.GetAllocator(), unary_labels,
                        std::span<const int>{}, no_steps, unary_inputs,
                        kMaxAllocation, {}, scalar_output.strides());
    auto unary_work =
        Buffer<T>::Create(budget.GetAllocator(), unary.WorkspaceElements());
    ASSERT_TRUE(unary_work);
    unary.Execute(unary_inputs, scalar_output, unary_work.Value().Span(), 1.,
                  0.);
    T trace{};
    for (auto i = 0UZ; i < 2; ++i) {
      for (auto j = 0UZ; j < 2; ++j) {
        const auto value = gg[2 + 12 * i - j];
        trace += complex ? ArrayConjugate(value) : value;
      }
    }
    EXPECT_LT(std::abs(scalar[0] - trace), 1e-12);
    const auto saved_scalar = scalar;
    PmrResource metadata(budget.GetAllocator());
    constexpr auto bits = std::numeric_limits<std::size_t>::digits;
    const std::pmr::vector<NDArray<const T>> too_many(bits + 1, inputs[0],
                                                      &metadata);
    const std::array<std::span<const int>, bits + 1> empty_labels{};
    const std::array<std::pair<std::size_t, std::size_t>, bits> empty_order{};
    try {
      EinsumPlan<T> overflow(budget.GetAllocator(), empty_labels,
                             std::span<const int>{}, empty_order, too_many);
      FAIL();
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), ArrayErrorCode::kOverflow);
    }
    EXPECT_EQ(scalar, saved_scalar);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(Einsum, CompiledAoMoUsesOnlyDimensionsUntilExecution) {
  CheckCompiledAoMo<double>();
  CheckCompiledAoMo<std::complex<double>>();
}

TEST(Einsum, ReusedRightMatrixAndAdjointSlicesNeedNoPacking) {
  using T = std::complex<double>;
  constexpr std::array<std::size_t, 4> shape{3, 17, 16, 9};
  constexpr std::array<std::size_t, 2> right{17, 5};
  constexpr auto path = MakeEinsumPath<T>("ikpq,kj->ipqj", shape, right);
  constexpr std::array<std::ptrdiff_t, 4> strides{720, 45, 5, 1};
  constexpr auto plan = MakeEinsumPlan(path, {2, EinsumThreading::kBatch}, 0,
                                       {}, {true, false}, strides);
  static_assert(plan.WorkspaceBytes() == 0 && plan.PackingBytes() == 0);
  std::array<T, 3UZ * 17 * 16 * 9> aa{};
  std::array<T, 17UZ * 5> bb{};
  std::array<T, 3UZ * 16 * 9 * 5> result{};
  for (auto i = 0UZ; i < aa.size(); ++i) {
    aa[i] = {as<double>(i % 11), -.5};
  }
  for (auto i = 0UZ; i < bb.size(); ++i) {
    bb[i] = {as<double>(i % 7), .25};
  }
  result.fill(T{1, -1});
  const NDArray<const T, 4> a(aa, shape);
  const NDArray<const T, 2> b(bb, right);
  const NDArray<T, 4> y(result, {3, 16, 9, 5});
  const std::array inputs{a.AsDynamic().Conjugate(), b.AsDynamic()};
  plan.Execute(inputs, y, {}, T{.5}, T{2});
  for (auto i = 0UZ; i < 3; ++i) {
    for (auto pq = 0UZ; pq < 144; ++pq) {
      for (auto j = 0UZ; j < 5; ++j) {
        T expected{2, -2};
        for (auto k = 0UZ; k < 17; ++k) {
          expected +=
              .5 * std::conj(aa[(i * 17 + k) * 144 + pq]) * bb[k * 5 + j];
        }
        EXPECT_EQ(y.At({i, pq / 9, pq % 9, j}), expected);
      }
    }
  }
  // Reduce the same slices in the reverse contraction. Only the first
  // product of the reduction may apply beta to the existing output.
  constexpr std::array<std::size_t, 4> other{3, 16, 9, 5};
  constexpr auto reverse = MakeEinsumPath<T>("ikpq,ipqj->kj", shape, other);
  constexpr std::array<std::ptrdiff_t, 2> row_major{5, 1};
  constexpr auto back = MakeEinsumPlan(reverse, {}, 0, {}, {}, row_major);
  static_assert(back.WorkspaceBytes() == 0 && back.PackingBytes() == 0);
  const std::array operands{a.AsDynamic(), y.AsDynamic().AsConst()};
  const NDArray<T, 2> product(bb, right);
  back.Execute(operands, product, {}, T{.5}, T{2});
  for (auto k = 0UZ; k < 17; ++k) {
    for (auto j = 0UZ; j < 5; ++j) {
      T expected{2. * as<double>((k * 5 + j) % 7), .5};
      for (auto i = 0UZ; i < 3; ++i) {
        for (auto pq = 0UZ; pq < 144; ++pq) {
          expected +=
              .5 * aa[(i * 17 + k) * 144 + pq] * result[(i * 144 + pq) * 5 + j];
        }
      }
      EXPECT_EQ(product.At({k, j}), expected);
    }
  }
}

TEST(Einsum, OutputBindingIncludesEveryWorkersPacking) {
  using T = std::complex<double>;
  constexpr std::array<std::ptrdiff_t, 6> strides{56, 7, -1, 42, 6, 1};
  constexpr std::array<std::ptrdiff_t, 3> output_strides{48, 6, 1};
  constexpr auto path =
      MakeEinsumPath<T>("bik,bkj->bij", std::array<std::size_t, 3>{8, 8, 7},
                        std::array<std::size_t, 3>{8, 7, 6});
  constexpr auto compiled =
      MakeEinsumPlan(path, {4, EinsumThreading::kBatch}, kMaxAllocation,
                     strides, {}, output_strides);
  std::array<T, 448> aa{};
  std::array<T, 336> bb{};
  std::array<T, 384> yy{};
  for (std::size_t i = 0; i < aa.size(); ++i) {
    aa[i] = T(as<double>(i % 7), -.5);
  }
  for (std::size_t i = 0; i < bb.size(); ++i) {
    bb[i] = T(as<double>(i % 5), .25);
  }
  NDArray<T, 3> a(aa, {8, 8, 7}, {56, 7, -1}, 6), b(bb, {8, 7, 6});
  NDArray<T, 3> y(yy, {8, 8, 6});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  BudgetAllocator budget(SystemAllocator());
  const auto check = [&](const auto& plan) {
    const auto copies = plan.Schedule(0).threading == EinsumThreading::kBatch
                            ? plan.Schedule(0).threads
                            : 1;
    EXPECT_EQ(plan.WorkspaceElements(), 56 * as<std::size_t>(copies));
    EXPECT_EQ(plan.WorkspaceBytes(), plan.PackingBytes());
    auto scratch = Buffer<T>::CreateForOverwrite(budget.GetAllocator(),
                                                 plan.WorkspaceElements());
    ASSERT_TRUE(scratch);
    const auto allocations = budget.Stats().allocations;
    yy.fill(T(std::numeric_limits<double>::quiet_NaN()));
    plan.Execute(inputs, y, scratch.Value().Span());
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t batch = 0; batch < 8; ++batch) {
      for (std::size_t i = 0; i < 8; ++i) {
        for (std::size_t j = 0; j < 6; ++j) {
          T expected{};
          for (std::size_t k = 0; k < 7; ++k) {
            expected += a.At({batch, i, k}) * b.At({batch, k, j});
          }
          EXPECT_LT(std::abs(y.At({batch, i, j}) - expected), 1e-11);
        }
      }
    }
    const auto once = yy;
    int calls = 0;
    const auto next = [&] { return calls++ < 2; };
    EXPECT_THROW(plan.ExecuteRepeated(inputs, y, {}, T{.5}, T{1}, next),
                 ArrayError);
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(yy, once);
    plan.ExecuteRepeated(inputs, y, scratch.Value().Span(), T{.5}, T{1}, next);
    EXPECT_EQ(calls, 3);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t i = 0; i < yy.size(); ++i) {
      EXPECT_LT(std::abs(yy[i] - T{2} * once[i]), 1e-11);
    }
  };
  for (auto mode : {EinsumThreading::kSerial, EinsumThreading::kAuto,
                    EinsumThreading::kBatch, EinsumThreading::kGemm}) {
    const EinsumPlan<T> plan(budget.GetAllocator(), "bik,bkj->bij", inputs,
                             kMaxAllocation, EinsumOptimize::kAuto, {4, mode},
                             y.strides());
    check(plan);
  }
  check(compiled);

  constexpr auto transposed_path =
      MakeEinsumPath<double>("ik,kj->ji", std::array<std::size_t, 2>{2, 3},
                             std::array<std::size_t, 2>{3, 2});
  constexpr std::array<std::ptrdiff_t, 2> transposed_strides{2, 1};
  constexpr auto transposed =
      MakeEinsumPlan(transposed_path, {}, 0, {}, {}, transposed_strides);
  static_assert(transposed.WorkspaceElements() == 0);
  const std::array<double, 6> left{1, 2, 3, 4, 5, 6},
      right{7, 8, 9, 10, 11, 12};
  const NDArray<const double, 2> lhs(left, {2, 3}), rhs(right, {3, 2});
  const std::array operands{lhs.AsDynamic(), rhs.AsDynamic()};
  std::array<double, 4> result{2, 2, 2, 2};
  transposed.Execute(operands, NDArray<double, 2>(result, {2, 2}), {}, .5, .25);
  EXPECT_EQ(result, (std::array{29.5, 70., 32.5, 77.5}));

  for (auto stride : {0, -17}) {
    const NDArray<const double, 3> a1(left, {1, 2, 3}), b1(right, {1, 3, 2});
    const std::array batch{a1.AsDynamic(), b1.AsDynamic()};
    const NDArray<double, 3> singleton(result, {1, 2, 2}, {stride, 2, 1});
    const EinsumPlan<double> plan(budget.GetAllocator(), "bik,bkj->bij", batch,
                                  0, EinsumOptimize::kAuto, {},
                                  singleton.strides());
    EXPECT_EQ(plan.WorkspaceBytes(), 0U);
    result.fill(2.);
    plan.Execute(batch, singleton, {}, .5, .25);
    int calls = 0;
    plan.AccumulateRepeated(batch, singleton, {}, .5,
                            [&] { return ++calls <= 2; });
    EXPECT_EQ(result, (std::array{87.5, 96.5, 209., 231.5}));
    EXPECT_THROW(plan.Execute(batch, NDArray<double, 3>(result, {1, 2, 2}), {}),
                 ArrayError);
  }

  {
    constexpr std::array<std::ptrdiff_t, 2> column_major{1, 2};
    const EinsumPlan<double> bound(budget.GetAllocator(), "ik,kj->ij", operands,
                                   kMaxAllocation, EinsumOptimize::kAuto, {},
                                   column_major);
    std::array<double, 4> scratch{};
    result.fill(2.);
    const auto allocations = budget.Stats().allocations;
    int calls = 0;
    const auto next = [&] { return calls++ < 2; };
    EXPECT_THROW(
        bound.ExecuteRepeated(operands, NDArray<double, 2>(result, {2, 2}),
                              scratch, .5, .25, next),
        ArrayError);
    EXPECT_THROW(bound.ExecuteRepeatedInStorageOrder(operands, result, {}, .5,
                                                     .25, next),
                 ArrayError);
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(result, (std::array{2., 2., 2., 2.}));
    const auto storage_order = bound.ExecuteRepeatedInStorageOrder(
        operands, result, scratch, .5, .25, next);
    EXPECT_TRUE(std::ranges::equal(storage_order, transposed_strides));
    EXPECT_EQ(result, (std::array{36.375, 40.125, 87., 96.375}));
    EXPECT_EQ(calls, 3);
    result.fill(2.);
    calls = 0;
    bound.AccumulateRepeated(operands,
                             NDArray<double, 2>(result, {2, 2}, column_major),
                             scratch, .5, next);
    EXPECT_EQ(result, (std::array{60., 141., 66., 156.}));
    EXPECT_EQ(calls, 3);
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }

  const auto check_layout = [&](std::string_view equation, auto a, auto b,
                                auto output, std::size_t elements,
                                const auto& expected) {
    const std::array inputs{a.AsDynamic(), b.AsDynamic()};
    const EinsumPlan<double> plan(budget.GetAllocator(), equation, inputs,
                                  elements * sizeof(double),
                                  EinsumOptimize::kAuto, {}, output.strides());
    EXPECT_EQ(plan.WorkspaceElements(), elements);
    EXPECT_EQ(plan.WorkspaceBytes(), plan.PackingBytes());
    std::array<double, 12> scratch{};
    plan.Execute(inputs, output, scratch, .5, .25);
    for (std::size_t i = 0; i < output.shape()[0]; ++i) {
      for (std::size_t j = 0; j < output.shape()[1]; ++j) {
        for (std::size_t k = 0; k < output.shape()[2]; ++k) {
          EXPECT_EQ(output.At({i, j, k}), .5 * expected(i, j, k) + .5);
        }
      }
    }
  };
  const std::array<double, 12> small{2, -3, 4, 1, 6, -5, 3, 0, 2, 7, -1, 4};
  std::array<double, 72> wide{};
  for (std::size_t i = 0; i < wide.size(); ++i) {
    wide[i] = as<double>(i % 19) - 8.;
  }
  std::array<double, 24> bound_values;
  bound_values.fill(2.);
  const NDArray<const double, 3> a_multi(small, {2, 2, 3});
  const NDArray<const double, 4> b_multi(wide, {3, 4, 3, 2});
  check_layout("ikl,jmlk->ijm", a_multi, b_multi,
               NDArray<double, 3>(bound_values, {2, 3, 4}), 12,
               [&](std::size_t i, std::size_t j, std::size_t m) {
                 double value = 0.;
                 for (std::size_t k = 0; k < 2; ++k) {
                   for (std::size_t l = 0; l < 3; ++l) {
                     value += a_multi.At({i, k, l}) * b_multi.At({j, m, l, k});
                   }
                 }
                 return value;
               });
  bound_values.fill(2.);
  const NDArray<const double, 2> b_rows(std::span(wide).first<8>(), {4, 2});
  check_layout("pki,jk->ipj", a_multi, b_rows,
               NDArray<double, 3>(bound_values, {3, 2, 4}), 12,
               [&](std::size_t i, std::size_t p, std::size_t j) {
                 return a_multi.At({p, 0, i}) * b_rows.At({j, 0}) +
                        a_multi.At({p, 1, i}) * b_rows.At({j, 1});
               });
  bound_values.fill(2.);
  const NDArray<const double, 3> reversed(small, {2, 2, 3}, {6, 3, -1}, 2);
  check_layout("pki,jk->pij", reversed, b_rows,
               NDArray<double, 3>(bound_values, {2, 3, 4}), 12,
               [&](std::size_t p, std::size_t i, std::size_t j) {
                 return reversed.At({p, 0, i}) * b_rows.At({j, 0}) +
                        reversed.At({p, 1, i}) * b_rows.At({j, 1});
               });
}

TEST(SymmetryArray, PairReadCanonicalWriteAndIndependentDenseOracle) {
  for (const auto kind : {PairKind::kSymmetric, PairKind::kAntisymmetric}) {
    const auto symmetry = kind == PairKind::kSymmetric
                              ? ArraySymmetry::kSymmetricPair
                              : ArraySymmetry::kAntisymmetricPair;
    for (std::size_t n : {0U, 1U, 2U, 3U, 4U, 7U}) {
      std::array<double, 49> packed{}, dense{};
      const IndexSpace domain{1, 3, n};
      const std::array spaces{domain, domain};
      const auto view = SymmetryView<double>::Trusted(
          NDArray<double, 1>(packed, {PairCount(n, kind)}), spaces, symmetry,
          SymmetryLayout::kPairs);
      const SymmetryView<double> output(NDArray<double, 2>(dense, {n, n}),
                                        spaces);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i + (kind == PairKind::kSymmetric); ++j) {
          view.Canonical(std::array{i, j}) = as<double>(7 * i + j + 1);
        }
      }
      ConvertSymmetryInto(view.AsConst(), output);
      view.Validate(0., 0.);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          const double value =
              as<double>(7 * std::max(i, j) + std::min(i, j) + 1);
          const double expected = kind == PairKind::kSymmetric ? value
                                  : i == j                     ? 0.
                                  : i > j                      ? value
                                                               : -value;
          EXPECT_EQ(dense[i * n + j], expected);
          EXPECT_EQ(view.Read(std::array{i, j}), expected);
        }
      }
      if (n > 1) {
        EXPECT_THROW(view.Canonical(std::array<std::size_t, 2>{0, 1}),
                     ArrayError);
      }
      if (n && kind == PairKind::kAntisymmetric) {
        EXPECT_THROW(view.Canonical(std::array<std::size_t, 2>{0, 0}),
                     ArrayError);
      }
    }
  }
}

template <class T>
static void CheckSymmetryTransport(ArraySymmetry symmetry,
                                   std::array<std::size_t, 4> shape,
                                   std::size_t rank) {
  using Index = std::array<std::size_t, 4>;
  const auto scalar = [](double r, double i = 0) -> T {
    if constexpr (std::is_arithmetic_v<T>) {
      return T(r);
    } else {
      return T(ArrayReal<T>(r), ArrayReal<T>(i));
    }
  };
  const auto conjugate = [](T x) -> T {
    if constexpr (std::is_arithmetic_v<T>) {
      return x;
    } else {
      return std::conj(x);
    }
  };
  constexpr bool kComplex = !std::is_arithmetic_v<T>;
  constexpr double kTolerance =
      std::is_same_v<ArrayReal<T>, float> ? 1e-6 : 1e-12;
  const bool strict = symmetry == ArraySymmetry::kAntisymmetricPair ||
                      symmetry == ArraySymmetry::kAntisymmetricPairs;
  const bool joint = symmetry == ArraySymmetry::kJointExchange;
  const bool coulomb = symmetry == ArraySymmetry::kCoulomb;
  const bool none = symmetry == ArraySymmetry::kNone;
  std::size_t dense_count = 1;
  for (std::size_t a = 0; a < rank; ++a) {
    dense_count *= shape[a];
  }
  std::array<Index, 256> dense_indices{}, representatives{}, permutations{};
  std::array<int, 8> signs{};
  std::size_t np = 0, nd = 0, nc = 0, first_pairs = 0, second_pairs = 0;
  for (std::size_t i = 0; i < shape[0]; ++i) {
    for (std::size_t j = 0; j < shape[1]; ++j) {
      for (std::size_t a = 0; a < shape[2]; ++a) {
        for (std::size_t b = 0; b < shape[3]; ++b) {
          dense_indices[nd++] = {i, j, a, b};
        }
      }
    }
  }
  ASSERT_EQ(nd, dense_count);
  if (none) {
    representatives = dense_indices;
    nc = nd;
  } else if (joint) {
    for (std::size_t i = 0; i < shape[0]; ++i) {
      for (std::size_t a = 0; a < shape[2]; ++a) {
        for (std::size_t j = 0; j < shape[1]; ++j) {
          for (std::size_t b = 0; b < shape[3]; ++b) {
            if (j < i || (j == i && b <= a)) {
              representatives[nc++] = {i, j, a, b};
            }
          }
        }
      }
    }
  } else {
    for (std::size_t i = 0; i < shape[0]; ++i) {
      for (std::size_t j = 0; j < i + (strict ? 0 : 1); ++j) {
        ++first_pairs;
        if (rank == 2) {
          representatives[nc++] = {i, j, 0, 0};
        } else {
          for (std::size_t a = 0; a < shape[2]; ++a) {
            for (std::size_t b = 0; b < a + (strict ? 0 : 1); ++b) {
              if (!coulomb || i > a || (i == a && j >= b)) {
                representatives[nc++] = {i, j, a, b};
              }
            }
          }
        }
      }
    }
    for (std::size_t a = 0; a < shape[2]; ++a) {
      for (std::size_t b = 0; b < a + (strict ? 0 : 1); ++b) {
        ++second_pairs;
      }
    }
  }
  if (joint) {
    permutations[np] = {0, 1, 2, 3};
    signs[np++] = 1;
    permutations[np] = {1, 0, 3, 2};
    signs[np++] = 1;
  } else {
    for (int exchange = 0; exchange < (coulomb ? 2 : 1); ++exchange) {
      for (int first = 0; first < (none ? 1 : 2); ++first) {
        for (int second = 0; second < (!none && rank == 4 ? 2 : 1); ++second) {
          Index axes{0, 1, 2, 3};
          if (first) {
            std::swap(axes[0], axes[1]);
          }
          if (second) {
            std::swap(axes[2], axes[3]);
          }
          if (exchange) {
            std::swap(axes[0], axes[2]);
            std::swap(axes[1], axes[3]);
          }
          permutations[np] = axes;
          signs[np++] = strict && (first + second) % 2 ? -1 : 1;
        }
      }
    }
  }
  const auto linear = [&](const Index& x) {
    return ((x[0] * shape[1] + x[1]) * shape[2] + x[2]) * shape[3] + x[3];
  };
  Index packed_shape{1, 1, 1, 1};
  std::size_t packed_rank = 1;
  SymmetryLayout packed_layout = joint     ? SymmetryLayout::kCompositeTriangle
                                 : coulomb ? SymmetryLayout::kPairTriangle
                                           : SymmetryLayout::kPairs;
  if (none) {
    packed_shape = shape;
    packed_rank = rank;
    packed_layout = SymmetryLayout::kDense;
  } else if (rank == 4 && !joint && !coulomb) {
    packed_shape = {first_pairs, second_pairs, 1, 1};
    packed_rank = 2;
  } else {
    packed_shape[0] = nc;
  }
  const IndexSpace first_space{101, 3, shape[0]},
      second_space{coulomb ? 101U : 202U, 3, shape[2]};
  std::array<IndexSpace, 4> spaces{first_space, first_space, second_space,
                                   second_space};
  if (none) {
    for (std::size_t a = 0; a < rank; ++a) {
      spaces[a] = {100 + a, 3, shape[a]};
    }
  }
  std::array<T, 1024> source{}, direction{}, adjoint{}, destination{};
  std::array<T, 256> tangent{}, seed{};
  double worst_value = 0, worst_ad = 0, worst_dual = 0;
  for (int transfer = 0; transfer < 5; ++transfer) {
    const bool source_packed = transfer == 0 || transfer == 4;
    const bool destination_packed = transfer != 0;
    const auto source_shape = source_packed ? packed_shape : shape;
    const auto destination_shape = destination_packed ? packed_shape : shape;
    const auto source_rank = source_packed ? packed_rank : rank,
               destination_rank = destination_packed ? packed_rank : rank;
    const auto source_count = source_packed ? nc : nd,
               destination_count = destination_packed ? nc : nd;
    const auto source_symmetry =
        transfer == 2 || transfer == 3 ? ArraySymmetry::kNone : symmetry;
    const auto destination_symmetry =
        destination_packed ? symmetry : ArraySymmetry::kNone;
    const auto mode = transfer == 2 || transfer == 4
                          ? SymmetryConversion::kProject
                      : transfer == 3 ? SymmetryConversion::kPermutationSum
                                      : SymmetryConversion::kCopy;
    for (int layout = 0; layout < 3; ++layout) {
      const std::ptrdiff_t step = layout == 0 ? 2 : layout == 1 ? -2 : 0;
      const std::size_t origin =
          layout == 1 && source_count ? 1 + 2 * (source_count - 1) : 1;
      const auto source_size = 2 * source_count + 8,
                 destination_size = 3 * destination_count + 8;
      const auto dest_origin =
          destination_count ? 2 + 3 * (destination_count - 1) : 2;
      const bool conjugated = kComplex && layout != 0;
      const auto address = [&](std::size_t i) {
        return as<std::size_t>(as<std::ptrdiff_t>(origin) +
                               as<std::ptrdiff_t>(i) * step);
      };
      std::array<std::ptrdiff_t, 4> ss{}, ds{};
      std::size_t stride = 1;
      for (std::size_t a = source_rank; a-- > 0;) {
        ss[a] = as<std::ptrdiff_t>(stride) * step;
        stride *= source_shape[a];
      }
      stride = 1;
      for (std::size_t a = destination_rank; a-- > 0;) {
        ds[a] = -3 * as<std::ptrdiff_t>(stride);
        stride *= destination_shape[a];
      }
      for (std::size_t i = 0; i < source_size; ++i) {
        source[i] = scalar(as<double>(as<int>(i % 13) - 6) / 32,
                           as<double>(as<int>(i % 7) - 3) / 64);
        direction[i] = scalar(as<double>(as<int>(i % 11) - 5) / 128,
                              as<double>(as<int>(i % 5) - 2) / 64);
      }
      const auto expand = [&](const auto& raw, bool packed) {
        std::array<T, 256> dense{};
        if (!packed) {
          for (std::size_t i = 0; i < nd; ++i) {
            dense[i] =
                conjugated ? conjugate(raw[address(i)]) : raw[address(i)];
          }
        } else {
          for (std::size_t i = 0; i < nc; ++i) {
            const auto value =
                conjugated ? conjugate(raw[address(i)]) : raw[address(i)];
            for (std::size_t p = 0; p < np; ++p) {
              Index x{};
              for (std::size_t a = 0; a < 4; ++a) {
                x[a] = representatives[i][permutations[p][a]];
              }
              dense[linear(x)] = signs[p] == 1 ? value : -value;
            }
          }
        }
        return dense;
      };
      if (transfer == 1 && !none) {
        const auto dense = expand(source, true);
        for (std::size_t i = 0; i < nd; ++i) {
          source[address(i)] = layout == 2  ? T{}
                               : conjugated ? conjugate(dense[i])
                                            : dense[i];
        }
      }
      const auto oracle = [&](const auto& raw) {
        const auto dense = expand(raw, source_packed);
        std::array<T, 256> result{};
        for (std::size_t i = 0; i < destination_count; ++i) {
          const auto index =
              destination_packed ? representatives[i] : dense_indices[i];
          if (mode == SymmetryConversion::kCopy) {
            result[i] = dense[linear(index)];
          } else {
            const auto group = destination_packed ? np : 1UZ;
            for (std::size_t p = 0; p < group; ++p) {
              Index x{};
              for (std::size_t a = 0; a < 4; ++a) {
                x[a] = index[permutations[p][a]];
              }
              result[i] += signs[p] == 1 ? dense[linear(x)] : -dense[linear(x)];
            }
            if (mode == SymmetryConversion::kProject) {
              result[i] /= ArrayReal<T>(group);
            }
          }
        }
        return result;
      };
      const auto src = SymmetryView<const T>::Trusted(
          NDArray<const T>(std::span(source).first(source_size),
                           std::span(source_shape).first(source_rank),
                           std::span(ss).first(source_rank), origin,
                           conjugated),
          std::span(spaces).first(rank), source_symmetry,
          source_packed ? packed_layout : SymmetryLayout::kDense);
      const auto dst = SymmetryView<T>::Trusted(
          NDArray<T>(std::span(destination).first(destination_size),
                     std::span(destination_shape).first(destination_rank),
                     std::span(ds).first(destination_rank), dest_origin),
          std::span(spaces).first(rank), destination_symmetry,
          destination_packed ? packed_layout : SymmetryLayout::kDense);
      const auto expected_value = oracle(source),
                 expected_direction = oracle(direction);
      destination.fill(scalar(9, -2));
      adjoint.fill(scalar(.25, -.125));
      for (std::size_t i = 0; i < destination_count; ++i) {
        seed[i] = scalar(as<double>(as<int>(i % 9) - 4) / 64,
                         as<double>(as<int>(i % 7) - 3) / 32);
      }
      ConvertSymmetryInto(src, dst, mode);
      ConvertSymmetryJvpInto(src, dst.AsConst(),
                             std::span(direction).first(source_size),
                             std::span(tangent).first(destination_count), mode);
      ConvertSymmetryVjpInto(src, dst.AsConst(),
                             std::span<const T>(seed).first(destination_count),
                             std::span(adjoint).first(source_size), mode);
      double lhs = 0, rhs = 0;
      for (std::size_t i = 0; i < destination_count; ++i) {
        const auto error = double(
            std::abs(destination[dest_origin - 3 * i] - expected_value[i]));
        worst_value = std::max(worst_value, error);
        EXPECT_LT(error, kTolerance);
        EXPECT_NEAR(std::abs(tangent[i] - expected_direction[i]), 0,
                    kTolerance);
        lhs += std::real(conjugate(seed[i]) * tangent[i]);
      }
      std::array<T, 1024> basis{};
      for (std::size_t k = 0; k < source_size; ++k) {
        T expected{};
        for (int part = 0; part < (kComplex ? 2 : 1); ++part) {
          const T unit = part ? scalar(0, 1) : T{1};
          basis[k] = unit;
          const auto response = oracle(basis);
          double component = 0;
          for (std::size_t i = 0; i < destination_count; ++i) {
            component += std::real(conjugate(seed[i]) * response[i]);
          }
          expected += unit * ArrayReal<T>(component);
          basis[k] = T{};
        }
        const auto error =
            double(std::abs(adjoint[k] - scalar(.25, -.125) - expected));
        worst_ad = std::max(worst_ad, error);
        EXPECT_LT(error, kTolerance);
        rhs += std::real(conjugate(adjoint[k] - scalar(.25, -.125)) *
                         direction[k]);
      }
      worst_dual = std::max(worst_dual, std::abs(lhs - rhs));
      EXPECT_NEAR(lhs, rhs, kTolerance);
      const auto saved_source = source;
      const auto saved_destination = destination;
      const auto saved_adjoint = adjoint;
      const auto saved_seed = seed;
      const auto saved_tangent = tangent;
      if (destination_count) {
        EXPECT_THROW(
            ConvertSymmetryJvpInto(
                src, dst.AsConst(), std::span(direction).first(source_size),
                std::span(tangent).first(destination_count - 1), mode),
            ArrayError);
      }
      EXPECT_THROW(ConvertSymmetryVjpInto(
                       src, dst.AsConst(),
                       std::span<const T>(seed).first(destination_count),
                       std::span(adjoint).first(source_size - 1), mode),
                   ArrayError);
      EXPECT_THROW(ConvertSymmetryVjpInto(
                       src, dst.AsConst(),
                       std::span<const T>(seed).first(destination_count),
                       std::span(source).first(source_size), mode),
                   ArrayError);
      EXPECT_EQ(source, saved_source);
      EXPECT_EQ(destination, saved_destination);
      EXPECT_EQ(adjoint, saved_adjoint);
      EXPECT_EQ(seed, saved_seed);
      EXPECT_EQ(tangent, saved_tangent);
      ConvertSymmetryVjpInto(src, dst.AsConst(),
                             std::span<const T>(seed).first(destination_count),
                             std::span(adjoint).first(source_size), mode);
      for (std::size_t k = 0; k < source_size; ++k) {
        EXPECT_NEAR(std::abs(adjoint[k] - scalar(.25, -.125) -
                             T{2} * (saved_adjoint[k] - scalar(.25, -.125))),
                    0, kTolerance);
      }
    }
  }
  msg::println(
      "symmetry transport bytes={} complex={} symmetry={} logical={} "
      "canonical={} primal_abs={:.6e} basis_abs={:.6e} duality={:.6e}",
      sizeof(T), kComplex, as<unsigned>(symmetry), nd, nc, worst_value,
      worst_ad, worst_dual);
}

TEST(SymmetryArray, ComplexIndependentCoordinatesAndLinearPullbacks) {
  for (std::size_t n : {0U, 1U, 2U, 3U, 4U}) {
    CheckSymmetryTransport<double>(ArraySymmetry::kSymmetricPair, {n, n, 1, 1},
                                   2);
    CheckSymmetryTransport<std::complex<double>>(
        ArraySymmetry::kAntisymmetricPair, {n, n, 1, 1}, 2);
  }
  CheckSymmetryTransport<float>(ArraySymmetry::kJointExchange, {2, 2, 3, 3}, 4);
  CheckSymmetryTransport<std::complex<float>>(
      ArraySymmetry::kAntisymmetricPairs, {3, 3, 2, 2}, 4);
  CheckSymmetryTransport<double>(ArraySymmetry::kAntisymmetricPairs,
                                 {3, 3, 4, 4}, 4);
  CheckSymmetryTransport<std::complex<double>>(ArraySymmetry::kSymmetricPairs,
                                               {2, 2, 3, 3}, 4);
  CheckSymmetryTransport<std::complex<double>>(ArraySymmetry::kJointExchange,
                                               {2, 2, 3, 3}, 4);
  CheckSymmetryTransport<std::complex<double>>(ArraySymmetry::kNone,
                                               {2, 3, 3, 2}, 4);
  CheckSymmetryTransport<double>(ArraySymmetry::kCoulomb, {3, 3, 3, 3}, 4);
  const IndexSpace o{1, 1, 2}, v{2, 1, 2};
  const std::array spaces{o, o, v, v};
  std::array<double, 1> packed{1}, packed_bar{}, one{1};
  std::array<double, 16> dense{}, sign_seed{}, dense_bar{}, normalized{};
  const auto p = SymmetryView<const double>::Trusted(
      NDArray<const double, 2>(packed, {1, 1}), spaces,
      ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
  const auto d =
      SymmetryView<double>::Trusted(NDArray<double, 4>(dense, {2, 2, 2, 2}),
                                    spaces, ArraySymmetry::kAntisymmetricPairs);
  const SymmetryView<double> flat(NDArray<double, 4>(dense, {2, 2, 2, 2}),
                                  spaces);
  ConvertSymmetryInto(p, flat);
  std::copy(dense.begin(), dense.end(), sign_seed.begin());
  ConvertSymmetryVjpInto(p, flat.AsConst(), sign_seed, packed_bar);
  EXPECT_EQ(packed_bar[0], 4);
  ConvertSymmetryVjpInto(d.AsConst(), p, one, dense_bar);
  EXPECT_EQ(dense_bar[10], 1);
  EXPECT_EQ(dense_bar[5], 0);
  EXPECT_EQ(dense_bar[6], 0);
  EXPECT_EQ(dense_bar[9], 0);
  const SymmetryView<const double> raw(
      NDArray<const double, 4>(dense, {2, 2, 2, 2}), spaces);
  ConvertSymmetryVjpInto(raw, p, one, normalized, SymmetryConversion::kProject);
  EXPECT_EQ(normalized[10], .25);
  EXPECT_EQ(normalized[5], .25);
  EXPECT_EQ(normalized[6], -.25);
  EXPECT_EQ(normalized[9], -.25);
  std::array<double, 1> tangent{17};
  const auto saved_dense_bar = dense_bar;
  EXPECT_THROW(ConvertSymmetryJvpInto(raw, p, dense, tangent), ArrayError);
  EXPECT_THROW(ConvertSymmetryVjpInto(raw, p, one, dense_bar), ArrayError);
  constexpr auto kInvalidSymmetryConversion =
      std::bit_cast<SymmetryConversion>(std::uint8_t{99});
  EXPECT_THROW(ConvertSymmetryJvpInto(raw, p, dense, tangent,
                                      kInvalidSymmetryConversion),
               ArrayError);
  EXPECT_THROW(ConvertSymmetryVjpInto(raw, p, one, dense_bar,
                                      kInvalidSymmetryConversion),
               ArrayError);
  const std::array other_spaces{o, o, IndexSpace{8, 1, 2}, IndexSpace{8, 1, 2}};
  const auto other_domain = SymmetryView<const double>::Trusted(
      NDArray<const double, 2>(packed, {1, 1}), other_spaces,
      ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
  EXPECT_THROW(ConvertSymmetryJvpInto(raw, other_domain, dense, tangent,
                                      SymmetryConversion::kProject),
               ArrayError);
  EXPECT_THROW(ConvertSymmetryVjpInto(raw, other_domain, one, dense_bar,
                                      SymmetryConversion::kProject),
               ArrayError);
  EXPECT_EQ(tangent[0], 17);
  EXPECT_EQ(dense_bar, saved_dense_bar);
  std::array<Complex, 6> complex_values{};
  const std::array pair_spaces{o, o};
  EXPECT_THROW(
      (SymmetryView<Complex>::Trusted(
          NDArray<Complex, 1>(complex_values, {6}), std::array{o, o, o, o},
          ArraySymmetry::kCoulomb, SymmetryLayout::kPairTriangle)),
      ArrayError);
#if defined(_OPENMP)
  std::array<std::array<double, 16>, 2> worker_tangent{};
  std::array<std::array<double, 1>, 2> worker_direction{{{.25}, {.5}}},
      worker_bar{};
  std::array<int, 2> team_sizes{};
#pragma omp parallel for num_threads(2)
  for (int worker = 0; worker < 2; ++worker) {
    team_sizes[worker] = omp_get_num_threads();
    ConvertSymmetryJvpInto(p, flat.AsConst(), worker_direction[worker],
                           worker_tangent[worker]);
    ConvertSymmetryVjpInto(p, flat.AsConst(), sign_seed, worker_bar[worker]);
  }
  for (std::size_t worker = 0; worker < 2; ++worker) {
    EXPECT_EQ(team_sizes[worker], 2);
    EXPECT_EQ(worker_bar[worker][0], 4);
    for (std::size_t k = 0; k < 16; ++k) {
      EXPECT_EQ(worker_tangent[worker][k],
                worker_direction[worker][0] * sign_seed[k]);
    }
  }
#endif
  const IndexSpace unit{9, 1, 1};
  std::array<Complex, 1> infinite{
      Complex(std::numeric_limits<double>::infinity(), 0)},
      infinite_tangent{}, infinite_bar{}, infinite_output{};
  const auto scalar_source = SymmetryView<const Complex>::Trusted(
      NDArray<const Complex, 1>(infinite, {1}), std::array{unit, unit},
      ArraySymmetry::kSymmetricPair, SymmetryLayout::kPairs);
  const auto scalar_output = SymmetryView<const Complex>::Trusted(
      NDArray<const Complex, 1>(infinite_output, {1}), std::array{unit, unit},
      ArraySymmetry::kSymmetricPair, SymmetryLayout::kPairs);
  ConvertSymmetryJvpInto(scalar_source, scalar_output, infinite,
                         infinite_tangent);
  ConvertSymmetryVjpInto(scalar_source, scalar_output, infinite, infinite_bar);
  EXPECT_EQ(infinite_tangent[0], infinite[0]);
  EXPECT_EQ(infinite_bar[0], infinite[0]);
  auto alias = SymmetryView<double>::Trusted(
      NDArray<double, 1>(packed, {3}, {0}), pair_spaces,
      ArraySymmetry::kSymmetricPair, SymmetryLayout::kPairs);
  EXPECT_THROW(alias.Canonical(std::array<std::size_t, 2>{1, 0}), ArrayError);
}

TEST(SymmetryEinsum, SameSpinLadderDirectAndMultiPanelHaveFullSumCoefficient) {
  constexpr IndexSpace occupied{1, 1, 3}, virtuals{2, 1, 5};
  constexpr std::array t_domains{occupied, occupied, virtuals, virtuals};
  constexpr std::array w_domains{virtuals, virtuals, virtuals, virtuals};
  std::array<double, 30> t{}, result{}, other{};
  std::array<double, 100> w{};
  const auto tv = [](std::size_t i, std::size_t j, std::size_t c,
                     std::size_t d) {
    return (as<double>(i) - as<double>(j)) * (as<double>(c) - as<double>(d)) *
           (1. + .03 * as<double>((i + j)) + .07 * as<double>((c + d)));
  };
  const auto wv = [](std::size_t a, std::size_t b, std::size_t c,
                     std::size_t d) {
    return (as<double>(a) - as<double>(b)) * (as<double>(c) - as<double>(d)) *
           (1. + .11 * as<double>((a + b)) + .09 * as<double>((c + d)));
  };
  std::size_t address = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      for (std::size_t c = 0; c < 5; ++c) {
        for (std::size_t d = 0; d < c; ++d) {
          t[address++] = tv(i, j, c, d);
        }
      }
    }
  }
  address = 0;
  for (std::size_t a = 0; a < 5; ++a) {
    for (std::size_t b = 0; b < a; ++b) {
      for (std::size_t c = 0; c < 5; ++c) {
        for (std::size_t d = 0; d < c; ++d) {
          w[address++] = wv(a, b, c, d);
        }
      }
    }
  }
  const auto amplitude = SymmetryView<const double>::Trusted(
      NDArray<const double, 2>(t, {3, 10}), t_domains,
      ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
  const auto integral = SymmetryView<const double>::Trusted(
      NDArray<const double, 2>(w, {10, 10}), w_domains,
      ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
  const auto output = SymmetryView<double>::Trusted(
      NDArray<double, 2>(result, {3, 10}), t_domains,
      ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
  const auto reversed = SymmetryView<double>::Trusted(
      NDArray<double, 2>(other, {3, 10}, {-10, 1}, 20), t_domains,
      ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
  const SymmetryEinsumPlan<double> direct("ijcd,abcd->ijab", amplitude,
                                          integral, output, {}, 0);
  const SymmetryEinsumPlan<double> panels("ijcd,abcd->ijab", amplitude,
                                          integral, reversed, {}, 128);
  EXPECT_TRUE(direct.Direct());
  EXPECT_EQ(direct.WorkspaceBytes(), 0);
  EXPECT_FALSE(panels.Direct());
  EXPECT_LE(panels.WorkspaceBytes(), 128);
  EXPECT_TRUE(panels.PanelShape()[0] < 3 || panels.PanelShape()[1] < 10);
  auto scratch =
      Buffer<double>::Create(SystemAllocator(), panels.WorkspaceElements())
          .Value();
  result.fill(std::numeric_limits<double>::quiet_NaN());
  other.fill(7.);
  direct.Execute(amplitude, integral, output, {}, .5);
  panels.Execute(amplitude, integral, reversed, scratch.Span(), .5, -.2);
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t a = 0; a < 5; ++a) {
        for (std::size_t b = 0; b < 5; ++b) {
          double expected = 0.;
          for (std::size_t c = 0; c < 5; ++c) {
            for (std::size_t d = 0; d < 5; ++d) {
              expected += .5 * tv(i, j, c, d) * wv(a, b, c, d);
            }
          }
          EXPECT_NEAR(output.Read(std::array{i, j, a, b}), expected, 1e-10);
          if (i > j && a > b) {
            EXPECT_NEAR(reversed.Read(std::array{i, j, a, b}), expected - 1.4,
                        1e-10);
          }
        }
      }
    }
  }
  direct.Execute(amplitude, integral, output, {}, 0., 0.);
  for (auto value : result) {
    EXPECT_EQ(value, 0.);
  }
  t[0] += 2.;
  direct.Execute(amplitude, integral, output, {}, .5);
  double expected = 0.;
  for (std::size_t k = 0; k < 10; ++k) {
    expected += t[k] * w[k];
  }
  EXPECT_NEAR(result[0], expected, 1e-11);
}

TEST(SymmetryEinsum, ComplexSameSpinLadderUsesTransposeAndBoundedPanels) {
  using C = std::complex<double>;
  constexpr IndexSpace o{1, 1, 3}, v{2, 1, 3};
  const std::array td{o, o, v, v}, wd{v, v, v, v};
  std::array<C, 9> t{}, w{}, reversed_t{}, reversed_w{}, result{}, other{};
  for (std::size_t k = 0; k < 9; ++k) {
    t[k] = C(.1 * as<double>(k + 1), -.03 * as<double>(k + 2));
    w[k] = C(.04 * as<double>(k + 3), .02 * as<double>(k + 1));
    reversed_t[8 - k] = std::conj(t[k]);
    reversed_w[8 - k] = std::conj(w[k]);
  }
  const auto a = SymmetryView<const C>::Trusted(
      NDArray<const C, 2>(t, {3, 3}), td, ArraySymmetry::kAntisymmetricPairs,
      SymmetryLayout::kPairs);
  const auto b = SymmetryView<const C>::Trusted(
      NDArray<const C, 2>(w, {3, 3}), wd, ArraySymmetry::kAntisymmetricPairs,
      SymmetryLayout::kPairs);
  const auto ar = SymmetryView<const C>::Trusted(
      NDArray<const C, 2>(reversed_t, {3, 3}, {-3, -1}, 8, true), td,
      ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
  const auto br = SymmetryView<const C>::Trusted(
      NDArray<const C, 2>(reversed_w, {3, 3}, {-3, -1}, 8, true), wd,
      ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
  const auto c = SymmetryView<C>::Trusted(NDArray<C, 2>(result, {3, 3}), td,
                                          ArraySymmetry::kAntisymmetricPairs,
                                          SymmetryLayout::kPairs);
  const auto cr = SymmetryView<C>::Trusted(
      NDArray<C, 2>(other, {3, 3}, {-3, 1}, 6), td,
      ArraySymmetry::kAntisymmetricPairs, SymmetryLayout::kPairs);
  const SymmetryEinsumPlan<C> direct("ijcd,abcd->ijab", a, b, c, {}, 0);
  const SymmetryEinsumPlan<C> panels("ijcd,abcd->ijab", ar, br, cr, {}, 192);
  EXPECT_THROW((SymmetryEinsumPlan<C>("ijcd,abcd->ijab", ar, br, cr, {}, 64)),
               ArrayError);
  ASSERT_TRUE(direct.Direct());
  ASSERT_FALSE(panels.Direct());
  EXPECT_LT(panels.PanelShape()[2], 3);
  EXPECT_LE(panels.WorkspaceBytes(), 192);
  auto scratch =
      Buffer<C>::Create(SystemAllocator(), panels.WorkspaceElements()).Value();
  result.fill(C(std::numeric_limits<double>::quiet_NaN(), 0));
  other.fill(C(7, 1));
  direct.Execute(a, b, c, {}, C{.5});
  const C beta(-.2, .03);
  panels.Execute(ar, br, cr, scratch.Span(), C{.5}, beta);
  const auto read = [](const auto& data, std::size_t i, std::size_t j,
                       std::size_t a, std::size_t b) -> C {
    if (i == j || a == b) {
      return {};
    }
    const int sign = ((i < j) != (a < b)) ? -1 : 1;
    if (i < j) {
      std::swap(i, j);
    }
    if (a < b) {
      std::swap(a, b);
    }
    std::size_t left = 0, right = 0;
    for (std::size_t p = 0; p < i; ++p) {
      left += p;
    }
    for (std::size_t p = 0; p < a; ++p) {
      right += p;
    }
    return as<double>(sign) * data[(left + j) * 3 + right + b];
  };
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t a = 0; a < 3; ++a) {
        for (std::size_t b = 0; b < 3; ++b) {
          C expected{};
          for (std::size_t x = 0; x < 3; ++x) {
            for (std::size_t y = 0; y < 3; ++y) {
              expected += .5 * read(t, i, j, x, y) * read(w, a, b, x, y);
            }
          }
          EXPECT_NEAR(std::abs(c.Read(std::array{i, j, a, b}) - expected), 0,
                      1e-12);
          if (i > j && a > b) {
            EXPECT_NEAR(std::abs(cr.Read(std::array{i, j, a, b}) - expected -
                                 beta * C(7, 1)),
                        0, 1e-12);
          }
        }
      }
    }
  }
}

TEST(SymmetryEinsum, CoulombFoldsArbitraryDensityAndExchangeKeepsSplitPairs) {
  constexpr IndexSpace ao{10, 2, 5}, rhs{11, 1, 3};
  std::array<double, 120> eri{};
  std::array<double, 75> density{}, exchange{};
  std::array<double, 105> coulomb{};
  const auto g = [](std::size_t p, std::size_t q, std::size_t r,
                    std::size_t s) {
    const auto x = p * p + q * q + 3 * (p + q);
    const auto y = r * r + s * s + 3 * (r + s);
    return std::sin(.1 * as<double>((x + y))) +
           .01 * as<double>(x) * as<double>(y);
  };
  std::size_t address = 0, p_pair = 0;
  for (std::size_t p = 0; p < 5; ++p) {
    for (std::size_t q = 0; q <= p; ++q, ++p_pair) {
      std::size_t r_pair = 0;
      for (std::size_t r = 0; r < 5; ++r) {
        for (std::size_t s = 0; s <= r; ++s, ++r_pair) {
          if (r_pair <= p_pair) {
            eri[address++] = g(p, q, r, s);
          }
        }
      }
    }
  }
  for (std::size_t i = 0; i < density.size(); ++i) {
    density[i] = std::cos(.3 * as<double>(i));
  }
  coulomb.fill(3.);
  const auto source = SymmetryView<const double>::Trusted(
      NDArray<const double, 1>(eri, {120}), std::array{ao, ao, ao, ao},
      ArraySymmetry::kCoulomb, SymmetryLayout::kPairTriangle);
  const SymmetryView<const double> d(
      NDArray<const double, 3>(density, {5, 5, 3}, {-15, 3, 1}, 60),
      std::array{ao, ao, rhs});
  const auto j = SymmetryView<double>::Trusted(
      NDArray<double, 2>(coulomb, {15, 3}, {-7, 2}, 98),
      std::array{ao, ao, rhs}, ArraySymmetry::kSymmetricPair,
      SymmetryLayout::kPairs);
  const SymmetryView<double> k(NDArray<double, 3>(exchange, {5, 5, 3}),
                               std::array{ao, ao, rhs});
  const SymmetryEinsumPlan<double> jp("pqrs,rsh->pqh", source, d, j, {}, 256);
  const SymmetryEinsumPlan<double> kp("prqs,rsh->pqh", source, d, k, {}, 256);
  EXPECT_LT(jp.PanelShape()[2], 15);
  EXPECT_LE(jp.WorkspaceBytes(), 256);
  auto scratch = Buffer<double>::Create(
                     SystemAllocator(),
                     std::max(jp.WorkspaceElements(), kp.WorkspaceElements()))
                     .Value();
  jp.Execute(source, d, j, scratch.Span(), .7, -.2);
  kp.Execute(source, d, k, scratch.Span());
  for (std::size_t p = 0; p < 5; ++p) {
    for (std::size_t q = 0; q < 5; ++q) {
      for (std::size_t h = 0; h < 3; ++h) {
        double j_expected = 0., k_expected = 0.;
        for (std::size_t r = 0; r < 5; ++r) {
          for (std::size_t s = 0; s < 5; ++s) {
            const auto value = density[((4 - r) * 5 + s) * 3 + h];
            j_expected += g(p, q, r, s) * value;
            k_expected += g(p, r, q, s) * value;
          }
        }
        EXPECT_NEAR(j.Read(std::array{p, q, h}), .7 * j_expected - .6, 1e-11);
        EXPECT_NEAR(k.Read(std::array{p, q, h}), k_expected, 1e-11);
      }
    }
  }
  EXPECT_THROW(SymmetryEinsumPlan<double>("prqs,rsh->pqh", source, d, j),
               ArrayError);
  // The packed source itself may also have a negative stride.
  std::array<double, 120> reversed{};
  std::reverse_copy(eri.begin(), eri.end(), reversed.begin());
  const auto backwards = SymmetryView<const double>::Trusted(
      NDArray<const double, 1>(reversed, {120}, {-1}, 119),
      std::array{ao, ao, ao, ao}, ArraySymmetry::kCoulomb,
      SymmetryLayout::kPairTriangle);
  const SymmetryEinsumPlan<double> reversed_plan("prqs,rsh->pqh", backwards, d,
                                                 k, {}, 256);
  const auto expected_exchange = exchange;
  reversed_plan.Execute(backwards, d, k, scratch.Span());
  for (std::size_t i = 0; i < exchange.size(); ++i) {
    EXPECT_NEAR(exchange[i], expected_exchange[i], 1e-11);
  }
  EXPECT_THROW(SymmetryEinsumPlan<double>("pqrs,rsh->pqh", source, d, j, {}, 0),
               ArrayError);
  const auto saved = coulomb;
  EXPECT_THROW(jp.Execute(source, d, j, {}), ArrayError);
  EXPECT_EQ(coulomb, saved);
  auto wrong_domain = ao;
  ++wrong_domain.version;
  const SymmetryView<const double> invalid(
      d.Payload(), std::array{wrong_domain, wrong_domain, rhs});
  EXPECT_THROW(jp.Execute(source, invalid, j, scratch.Span()), ArrayError);
  EXPECT_EQ(coulomb, saved);
}

}  // namespace autoqc
#endif
