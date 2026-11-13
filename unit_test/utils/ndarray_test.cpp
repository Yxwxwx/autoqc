#if defined(AUTOQC_TEST_MPI)
#include <span>

#include "utils/allocator.hpp"
#include "utils/threading.hpp"
#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif

#include <array>
#include <complex>
#include <cstddef>
#include <limits>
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
      a.At({i, k - begin}) =
          MpiTestValue<T>(i + k + 1, .25 * static_cast<double>(k));
      b.At({k - begin, i}) =
          MpiTestValue<T>(static_cast<int>(i) - static_cast<int>(k), -.5);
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
          expected +=
              MpiTestValue<T>(i + k + 1, .25 * static_cast<double>(k)) *
              MpiTestValue<T>(static_cast<int>(j) - static_cast<int>(k), -.5);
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
#include "utils/ndarray.hpp"
#include "utils/symmetry.hpp"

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

}  // namespace autoqc

// Einsum planning and execution
namespace autoqc {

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
        if (axis[static_cast<unsigned char>(label)] < 0) {
          axis[static_cast<unsigned char>(label)] = static_cast<int>(rank++);
        }
      }
      for (std::size_t i = 0; i < storage[operand].size(); ++i) {
        storage[operand][i] =
            static_cast<double>((i * 7 + operand * 3) % 11) - 5;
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
        result = result * 2 +
                 ((assignment >> axis[static_cast<unsigned char>(label)]) & 1);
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
      const double real = static_cast<double>(i % modulus) / 8 - .25;
      if constexpr (complex) {
        return {real, imaginary};
      } else {
        return real + imaginary;
      }
    };
    aa[i] = value(7, .25);
    bb[i] = value(5, -.125);
    gg[i] = value(11, static_cast<double>(i % 3) / 4);
    cc[i] = value(3, .375);
    dd[i] = value(2, -.25);
  }
  NDArray<T, 2> a(aa, {nao, 3}), b(bb, {nao, 4}), c(cc, {nao, 5}),
      d(dd, {nao, 6});
  NDArray<const T, 4> g(gg, {nao, nao, nao, nao}, {8, 4, -2, 1}, 2, complex);
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst(),
                          g.AsDynamic().AsConst(), c.AsDynamic().AsConst(),
                          d.AsDynamic().AsConst()};
  std::array<T, 360> yy{}, rr{};
  NDArray<T, 4> output(yy, {3, 4, 5, 6}, {120, 30, 6, -1}, 5);
  NDArray<T, 4> reference(rr, {3, 4, 5, 6}, {120, 30, 6, -1}, 5);
  BudgetAllocator budget(SystemAllocator());
  {
    auto work =
        Buffer<T>::Create(budget.GetAllocator(), plan.WorkspaceElements());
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
      const auto allocations = budget.Stats().allocations;
      plan.Execute(inputs, output, work.Value().Span(), alpha, T{.25});
      runtime.Execute(inputs, reference, work.Value().Span(), alpha, T{.25});
      EXPECT_EQ(budget.Stats().allocations, allocations);
      for (std::size_t i = 0; i < yy.size(); ++i) {
        EXPECT_LT(std::abs(yy[i] - rr[i]), 1e-11);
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
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(Einsum, CompiledAoMoUsesOnlyDimensionsUntilExecution) {
  CheckCompiledAoMo<double>();
  CheckCompiledAoMo<std::complex<double>>();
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
    aa[i] = T(static_cast<double>(i % 7), -.5);
  }
  for (std::size_t i = 0; i < bb.size(); ++i) {
    bb[i] = T(static_cast<double>(i % 5), .25);
  }
  NDArray<T, 3> a(aa, {8, 8, 7}, {56, 7, -1}, 6), b(bb, {8, 7, 6});
  NDArray<T, 3> y(yy, {8, 8, 6});
  const std::array inputs{a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  BudgetAllocator budget(SystemAllocator());
  const auto check = [&](const auto& plan) {
    const auto copies = plan.Schedule(0).threading == EinsumThreading::kBatch
                            ? plan.Schedule(0).threads
                            : 1;
    EXPECT_EQ(plan.WorkspaceElements(), 56 * static_cast<std::size_t>(copies));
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
  };
  for (auto mode : {EinsumThreading::kSerial, EinsumThreading::kAuto,
                    EinsumThreading::kBatch, EinsumThreading::kGemm}) {
    const EinsumPlan<T> plan(budget.GetAllocator(), "bik,bkj->bij", inputs,
                             kMaxAllocation, EinsumOptimize::kAuto, {4, mode},
                             y.strides());
    check(plan);
  }
  check(compiled);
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
          view.Canonical(std::array{i, j}) = static_cast<double>(7 * i + j + 1);
        }
      }
      ConvertSymmetryInto(view.AsConst(), output);
      view.Validate(0., 0.);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          const double value =
              static_cast<double>(7 * std::max(i, j) + std::min(i, j) + 1);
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

TEST(SymmetryEinsum, SameSpinLadderDirectAndMultiPanelHaveFullSumCoefficient) {
  constexpr IndexSpace occupied{1, 1, 3}, virtuals{2, 1, 5};
  constexpr std::array t_domains{occupied, occupied, virtuals, virtuals};
  constexpr std::array w_domains{virtuals, virtuals, virtuals, virtuals};
  std::array<double, 30> t{}, result{}, other{};
  std::array<double, 100> w{};
  const auto tv = [](std::size_t i, std::size_t j, std::size_t c,
                     std::size_t d) {
    return (static_cast<double>(i) - static_cast<double>(j)) *
           (static_cast<double>(c) - static_cast<double>(d)) *
           (1. + .03 * static_cast<double>((i + j)) +
            .07 * static_cast<double>((c + d)));
  };
  const auto wv = [](std::size_t a, std::size_t b, std::size_t c,
                     std::size_t d) {
    return (static_cast<double>(a) - static_cast<double>(b)) *
           (static_cast<double>(c) - static_cast<double>(d)) *
           (1. + .11 * static_cast<double>((a + b)) +
            .09 * static_cast<double>((c + d)));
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

TEST(SymmetryEinsum, CoulombFoldsArbitraryDensityAndExchangeKeepsSplitPairs) {
  constexpr IndexSpace ao{10, 2, 5}, rhs{11, 1, 3};
  std::array<double, 120> eri{};
  std::array<double, 75> density{}, exchange{};
  std::array<double, 105> coulomb{};
  const auto g = [](std::size_t p, std::size_t q, std::size_t r,
                    std::size_t s) {
    const auto x = p * p + q * q + 3 * (p + q);
    const auto y = r * r + s * s + 3 * (r + s);
    return std::sin(.1 * static_cast<double>((x + y))) +
           .01 * static_cast<double>(x) * static_cast<double>(y);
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
    density[i] = std::cos(.3 * static_cast<double>(i));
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
