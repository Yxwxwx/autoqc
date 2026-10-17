#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <thread>

#include <gtest/gtest.h>

#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

namespace autoqc {
template <class T>
T MpiTestValue(double x, double y = 0) {
  if constexpr (std::is_arithmetic_v<T>) {
    return T(x);
  } else {
    return T(ArrayReal<T>(x), ArrayReal<T>(y));
  }
}
template <class T>
void CheckCollectives() {
  MpiArrayContext context(MPI_COMM_WORLD);
  BudgetAllocator budget(SystemAllocator());
  {
    auto memory = Buffer<T>::Create(budget.GetAllocator(), 6);
    context.Require(bool(memory));
    auto scratch = memory.Value().Span();
    std::array<T, 16> raw{}, result{};
    const bool odd = context.Rank() % 2;
    NDArray<T, 2> a(raw, {2, 3},
                    odd ? std::array<std::ptrdiff_t, 2>{1, 4}
                        : std::array<std::ptrdiff_t, 2>{6, -1},
                    odd ? 0 : 2);
    NDArray<T, 2> out(result, {2, 3}, {1, 4});
    const int root = context.Size() - 1;
    for (std::size_t i = 0; i < 6; ++i) {
      a.data()[a.LinearOffset(i)] = MpiTestValue<T>(i + context.Rank(), 2 * i);
    }
    const auto allocations = budget.Stats().allocations;
    MpiBroadcastInto(context, a, scratch, root);
    for (std::size_t i = 0; i < 6; ++i) {
      EXPECT_EQ(a.Read(a.LinearOffset(i)), MpiTestValue<T>(i + root, 2 * i));
    }
    for (std::size_t i = 0; i < 6; ++i) {
      a.data()[a.LinearOffset(i)] += T(context.Rank());
    }
    MpiAllreduceSumInto(context, a.Conjugate(), out, scratch);
    const double ranks = context.Size();
    const double rank_sum = ranks * (ranks - 1) / 2;
    for (std::size_t i = 0; i < 6; ++i) {
      const T expected =
          MpiTestValue<T>(ranks * (static_cast<double>(i) + root) + rank_sum,
                          -2 * static_cast<double>(i) * ranks);
      EXPECT_EQ(out.Read(out.LinearOffset(i)), expected);
    }
    // In-place sum is safe because each rank packs before committing output.
    MpiAllreduceSumInto(context, out.AsConst(), out, scratch);
    EXPECT_EQ(out.At({0, 0}), T(ranks * (ranks * root + rank_sum)));
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}
TEST(NDArrayMpi, FloatAndComplexCollectivesRespectLogicalLayout) {
  CheckCollectives<float>();
  CheckCollectives<double>();
  CheckCollectives<std::complex<float>>();
  CheckCollectives<std::complex<double>>();
}
TEST(NDArrayMpi, ValidationFailureOnOneRankPreservesEveryOutput) {
  MpiArrayContext context(MPI_COMM_WORLD);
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
TEST(NDArrayMpi, MismatchedShapeTypeRootAndOperationFailCollectively) {
  MpiArrayContext context(MPI_COMM_WORLD);
  if (context.Size() == 1) {
    GTEST_SKIP();
  }
  std::array<double, 6> data{1, 2, 3, 4, 5, 6}, scratch{};
  const auto original = data;
  const auto shape = context.Rank() == 0 ? std::array<std::size_t, 2>{2, 3}
                                         : std::array<std::size_t, 2>{3, 2};
  NDArray<double, 2> a(data, shape);
  auto work = std::span(scratch);
  EXPECT_THROW(MpiBroadcastInto(context, a, work, 0), ArrayError);
  NDArray<double, 2> b(data, {2, 3});
  EXPECT_THROW(MpiBroadcastInto(context, b, work, context.Rank()), ArrayError);
  if (context.Rank() == 0) {
    EXPECT_THROW(MpiBroadcastInto(context, b, work, 0), ArrayError);
  } else {
    EXPECT_THROW(MpiAllreduceSumInto(context, b, b, work), ArrayError);
  }
  if (context.Rank() == 0) {
    EXPECT_THROW(MpiAllreduceSumInto(context, b, b, work), ArrayError);
  } else {
    std::array<float, 6> floats{}, temp{};
    NDArray<float, 2> c(floats, {2, 3});
    EXPECT_THROW(MpiAllreduceSumInto(context, c, c, std::span(temp)),
                 ArrayError);
  }
  // Different ranks must reject before entering a different number of shape
  // checks.
  if (context.Rank() == 0) {
    EXPECT_THROW(MpiBroadcastInto(context, b, work, 0), ArrayError);
  } else {
    NDArray<double, 1> c(data, {6});
    EXPECT_THROW(MpiBroadcastInto(context, c, work, 0), ArrayError);
  }
  EXPECT_EQ(data, original);
  // A failed preflight must leave the communicator usable for the next
  // operation.
  MpiBroadcastInto(context, b, work, 0);
  EXPECT_EQ(data, original);
}
TEST(NDArrayMpi, SubcommunicatorScalarAndEmptyArrays) {
  int world_rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  MPI_Comm group = MPI_COMM_NULL;
  MpiArrayContext::Check(
      MPI_Comm_split(MPI_COMM_WORLD, world_rank % 2, -world_rank, &group));
  {
    MpiArrayContext context(group);
    double value = context.Rank() + 1, scratch = 0;
    NDArray<double, 0> scalar(std::span(&value, 1), {});
    MpiAllreduceSumInto(context, scalar, scalar, std::span(&scratch, 1));
    EXPECT_EQ(value, context.Size() * (context.Size() + 1) / 2);
    value = context.Rank();
    MpiBroadcastInto(context, scalar, std::span(&scratch, 1),
                     context.Size() - 1);
    EXPECT_EQ(value, context.Size() - 1);
    NDArray<double, 2> empty({}, {0, 3});
    MpiBroadcastInto(context, empty, std::span<double>{}, 0);
    MpiAllreduceSumInto(context, empty, empty, std::span<double>{});
  }
  MpiArrayContext::Check(MPI_Comm_free(&group));
  EXPECT_EQ(ArrayMpiCount(std::size_t(std::numeric_limits<int>::max()) + 1),
            std::numeric_limits<int>::max());
  EXPECT_EQ(ArrayMpiCount(0), 0);
}
TEST(NDArrayMpi, DynamicMetadataAcrossShapeChunks) {
  MpiArrayContext context(MPI_COMM_WORLD);
  std::array<std::size_t, 65> shape{};
  std::array<std::ptrdiff_t, 65> strides{};
  shape.fill(1);
  shape[0] = 0;
  ContiguousStrides(shape, strides);
  NDArray<double> empty({}, shape, strides);
  MpiBroadcastInto(context, empty, std::span<double>{}, 0);
  if (context.Size() > 1) {
    shape.back() = context.Rank() == 0 ? 2 : 1;
    ContiguousStrides(shape, strides);
    NDArray<double> mismatch({}, shape, strides);
    EXPECT_THROW(MpiBroadcastInto(context, mismatch, std::span<double>{}, 0),
                 ArrayError);
  }
}
TEST(NDArrayMpi, WorkerRejectsBeforeCallingMpi) {
  MpiArrayContext context(MPI_COMM_WORLD);
  bool rejected = false;
  std::jthread worker([&] {
    try {
      context.Require(true);
    } catch (const ArrayError& error) {
      rejected = error.Code() == ArrayErrorCode::kThread;
    }
  });
  worker.join();
  EXPECT_TRUE(rejected);
  context.Require(rejected);
}
template <class T>
void CheckDistributedContraction() {
  MpiArrayContext context(MPI_COMM_WORLD);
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
