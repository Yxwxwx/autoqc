#include "utils/cast.hpp"

#if defined(AUTOQC_TEST_MPI)
#include "utils/allocator.hpp"
#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "utils/parallel.hpp"
#include "utils/threading.hpp"

namespace autoqc {

static constexpr RuntimeOptions SharedNodeTestOptions() {
  return {.use_mpi = true,
          .topology = {.max_ranks_per_node = 4,
                       .node_threads = 8,
                       .node_memory_bytes = 512UZ * 1024 * 1024}};
}

TEST(ParallelMpi, EntryChecksOperationDescriptorsAndMaximum) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 1;
  ExecutionContext context(runtime, policy);
  constexpr auto node = SharedNodeTestOptions().topology;
  static_assert(node.PerRank(4).threads == 2 &&
                node.PerRank(4).memory_bytes == (128UZ << 20));
  const auto limits = node.PerRank(context.NodeSize());
  EXPECT_EQ(context.MemoryLimit(), limits.memory_bytes);
  EXPECT_EQ(context.ThreadLimit(), limits.threads);
  const auto rejects = [&](auto&& work, ArrayErrorCode expected) {
    try {
      work();
      ADD_FAILURE() << "Expected a coordinated error";
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), expected);
    }
  };
  const auto rank = as<std::size_t>(context.Rank());
  rejects([&] { context.Require(rank != 0, ArrayErrorCode::kNumeric); },
          ArrayErrorCode::kNumeric);
  rejects([&] { (void)context.MaxCount(rank ? 0 : kMaxAllocation + 1); },
          ArrayErrorCode::kOverflow);
  rejects([&] { (void)context.MinCount(rank ? 0 : kMaxAllocation + 1); },
          ArrayErrorCode::kOverflow);
  constexpr auto base = std::min(std::uint64_t{kMaxAllocation} - 64,
                                 (std::uint64_t{1} << 53) + 1);
  EXPECT_EQ(context.MaxCount(as<std::size_t>(base) + rank),
            as<std::size_t>(base) + context.Size() - 1);
  EXPECT_EQ(context.MinCount(as<std::size_t>(base) + rank), base);
  EXPECT_EQ(context.MinCount(kMaxAllocation), kMaxAllocation);
  std::array<std::uint64_t, 36> words{};
  context.MatchWords(words);
  if (context.Size() > 1) {
    rejects([&] { (void)(rank ? context.MinCount(1) : context.MaxCount(1)); },
            ArrayErrorCode::kShape);
    rejects(
        [&] {
          if (rank == 0) {
            context.Require(false, ArrayErrorCode::kNumeric);
          } else {
            (void)context.MaxCount(0);
          }
        },
        ArrayErrorCode::kShape);
    rejects(
        [&] {
          if (rank == 0) {
            (void)context.Sum(1.f);
          } else {
            (void)context.Sum(1.);
          }
        },
        ArrayErrorCode::kShape);
    rejects(
        [&] {
          context.MatchWords(std::span(words).first(rank ? words.size() : 0));
        },
        ArrayErrorCode::kShape);
    for (const auto field : {0UZ, words.size() - 1}) {
      words[field] = rank;
      rejects([&] { context.MatchWords(words); }, ArrayErrorCode::kShape);
      words[field] = 0;
    }
    bool prepared = false;
    std::array<double, 2> values{};
    rejects(
        [&] {
          context.Sum(std::span(values).first(rank ? 1 : 2),
                      [&] { prepared = true; });
        },
        ArrayErrorCode::kShape);
    EXPECT_FALSE(prepared);
  }
  context.MatchWords(words);
  EXPECT_EQ(context.Sum(1.), double(context.Size()));
  rejects(
      [&] {
        (void)context.Sum<double>([&]() -> double {
          ArrayRequire(rank != 0, ArrayErrorCode::kNumeric);
          return 1.;
        });
      },
      ArrayErrorCode::kNumeric);
  EXPECT_EQ(context.Max<double>([&] { return double(rank); }),
            double(context.Size() - 1));
  if (context.Size() > 1) {
    bool prepared = false;
    rejects(
        [&] {
          if (rank == 0) {
            (void)context.Sum<double>([&] {
              prepared = true;
              return 1.;
            });
          } else {
            (void)context.Sum(1.);
          }
        },
        ArrayErrorCode::kShape);
    EXPECT_FALSE(prepared);
  }
  EXPECT_EQ(context.Sum<double>([] { return 1.; }), double(context.Size()));
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, PreparationPhaseCoordinatesFailureAfterLocalContext) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionContext context(runtime);
  EXPECT_THROW(CollectivePhase(context,
                               [&] {
                                 auto local = context.Local();
                                 EXPECT_EQ(local.Size(), 1);
                                 if (context.Rank() == context.Size() - 1) {
                                   throw std::bad_alloc();
                                 }
                               }),
               ArrayError);
  EXPECT_NO_THROW(CollectivePhase(context, [] {}));
  std::array<double, 3> values{};
  const auto before = context.Stats().messages;
  EXPECT_THROW(context.Sum(std::span(values),
                           [&] {
                             if (context.Rank() == context.Size() - 1) {
                               throw ArrayError(ArrayErrorCode::kNumeric);
                             }
                           }),
               ArrayError);
  EXPECT_EQ(context.Stats().messages, before);
  context.Sum(std::span(values),
              [&] { values.fill(double(context.Rank() + 1)); });
  for (const auto value : values) {
    EXPECT_EQ(value, double(context.Size()) * (context.Size() + 1) / 2.);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, ExactZeroSumSkipsEmptyPayloadAndAgreesOnFallback) {
  using T = std::complex<double>;
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 1024;
  ExecutionContext context(runtime, policy);
  std::array<T, 256> storage{};
  std::array<T, 64> workspace{};
  const std::span<T> values(storage), scratch(workspace);
  const auto initial = context.Stats();
  context.SumExactZeros(values, scratch, true, [] {});
  EXPECT_EQ(context.Stats().messages, initial.messages);

  constexpr T tiny(1e-24, -1e-24);
  context.SumExactZeros(values, scratch, true, [&] {
    values[5] = context.Rank() == 0 ? tiny : context.Rank() == 1 ? -tiny : T{};
    values[7 + as<std::size_t>(context.Rank())] = T(0., 1.);
    if (context.Rank() == 0) {
      values[99] = tiny;
    }
  });
  EXPECT_EQ(values[5], context.Size() == 1 ? tiny : T{});
  EXPECT_EQ(values[99], tiny);
  for (int rank = 0; rank < context.Size(); ++rank) {
    EXPECT_EQ(values[7 + as<std::size_t>(rank)], T(0., 1.));
  }
  const auto sparse = context.Stats();
  EXPECT_EQ(sparse.sent_bytes - initial.sent_bytes,
            6 * sizeof(T) * as<std::size_t>(context.Size() - 1));

  EXPECT_THROW(
      context.SumExactZeros(values, scratch, true,
                            [&] {
                              if (context.Rank() == 0) {
                                throw ArrayError(ArrayErrorCode::kNumeric);
                              }
                            }),
      ArrayError);
  EXPECT_EQ(context.Stats().messages, sparse.messages);
  context.SumExactZeros(values, scratch, context.Rank() != 0, [&] {
    std::ranges::fill(values, T(context.Rank() + 1));
  });
  EXPECT_EQ(context.Stats().sent_bytes, sparse.sent_bytes);
  for (const auto value : values) {
    EXPECT_EQ(value, T(context.Size() * (context.Size() + 1) / 2.));
  }
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, ExactZeroPanelSweepAgreesOnSupportAndTermination) {
  using T = std::complex<double>;
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 1024;
  ExecutionContext context(runtime, policy);
  std::array<T, 256> storage{};
  std::array<T, 64> workspace{};
  const std::span<T> values(storage), scratch(workspace);
  constexpr T tiny(1e-24, -1e-24);
  const auto rank = as<std::size_t>(context.Rank());
  const auto size = as<std::size_t>(context.Size());
  const auto run = [&](std::size_t fail_at) {
    auto step = 0UZ;
    context.SumExactZeroPreparedPanels<T>(
        scratch, true, [&](bool active) -> std::optional<std::span<T>> {
          const auto current = step++;
          EXPECT_EQ(active, current != 0 && (size == 1 || current % 2 == 1));
          if (current == fail_at && rank + 1 == size) {
            throw ArrayError(ArrayErrorCode::kNumeric);
          }
          switch (current) {
            case 0:
              std::ranges::fill(values, T{});
              values[0] = rank == 0 ? tiny : rank == 1 ? -tiny : T{};
              values[8 + rank] = tiny;
              return values;
            case 1:
              EXPECT_EQ(values[0], size == 1 ? tiny : T{});
              for (std::size_t i = 0; i < size; ++i) {
                EXPECT_EQ(values[8 + i], tiny);
              }
              std::ranges::fill(values, T{});
              return values;
            case 2:
              std::ranges::fill(values, T(rank + 1));
              return values;
            case 3:
              for (const T value : values) {
                EXPECT_EQ(value, T(size * (size + 1) / 2.));
              }
              return values.first(0);
            default:
              return std::nullopt;
          }
        });
    EXPECT_EQ(step, 5);
  };
  const auto initial = context.Stats();
  run(5);
  EXPECT_EQ(context.Stats().messages - initial.messages, size > 1 ? 5 : 0);
  EXPECT_EQ(context.Stats().sent_bytes - initial.sent_bytes,
            4 * sizeof(T) * (size - 1));
  for (const auto fail_at : {1UZ, 4UZ}) {
    EXPECT_THROW(run(fail_at), ArrayError);
    run(5);
  }
  const auto before_mismatch = context.Stats().messages;
  if (size > 1) {
    for (const bool early_end : {false, true}) {
      EXPECT_THROW(context.SumExactZeroPreparedPanels<T>(
                       scratch, true,
                       [&](bool) -> std::optional<std::span<T>> {
                         if (rank == 0 && early_end) {
                           return std::nullopt;
                         }
                         return values.first(values.size() - (rank == 0));
                       }),
                   ArrayError);
    }
  }
  EXPECT_THROW(
      context.SumExactZeroPreparedPanels<T>(
          scratch, true,
          [&](bool) -> std::optional<std::span<T>> { return scratch; }),
      ArrayError);
  EXPECT_EQ(context.Stats().messages, before_mismatch);
  run(5);
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, PreparedPanelSumsMatchExtentsAndCoordinateFailures) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 4 * sizeof(double);
  ExecutionContext context(runtime, policy);
  std::array<double, 19> buffer{};
  std::size_t step = 0;
  const auto produce = [&]() -> std::optional<std::span<double>> {
    if (step == 1 || step == 3) {
      const auto expected =
          context.Size() * (double(step - 1) + (context.Size() - 1) / 2.);
      for (std::size_t i = 0; i < buffer.size(); ++i) {
        EXPECT_EQ(buffer[i], expected + double(i) * context.Size());
      }
    }
    if (step == 3) {
      return std::nullopt;
    }
    if (step == 1) {
      ++step;
      return std::span<double>{};
    }
    for (std::size_t i = 0; i < buffer.size(); ++i) {
      buffer[i] = double(step + context.Rank() + i);
    }
    ++step;
    return buffer;
  };
  const auto run = [&](auto&& producer, bool grouped) {
    if (grouped) {
      context.SumNodeGroupedPreparedPanels<double>(producer);
    } else {
      context.SumPreparedPanels<double>(producer);
    }
  };
  EXPECT_EQ(context.MaxNodeSize(), context.MaxCount(context.NodeSize()));
  for (bool grouped : {false, true}) {
    step = 0;
    const auto before = context.Stats().messages;
    run(produce, grouped);
    EXPECT_EQ(context.Stats().messages - before, context.Size() > 1 ? 10 : 0);
    EXPECT_EQ(step, 3);

    step = 0;
    EXPECT_THROW(run(
                     [&]() -> std::optional<std::span<double>> {
                       if (step == 1 && context.Rank() == context.Size() - 1) {
                         throw ArrayError(ArrayErrorCode::kNumeric);
                       }
                       return produce();
                     },
                     grouped),
                 ArrayError);
    if (context.Size() > 1) {
      EXPECT_THROW(run(
                       [&]() -> std::optional<std::span<double>> {
                         if (context.Rank() == 0) {
                           return std::nullopt;
                         }
                         return buffer;
                       },
                       grouped),
                   ArrayError);
    }
    EXPECT_EQ(context.Sum(1.), context.Size());
  }
  if (context.Size() > 1) {
    EXPECT_THROW(run(produce, context.Rank() != 0), ArrayError);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, PreparedOwnerGatherChecksCoverageAndCoordinatesFailure) {
  using T = std::complex<double>;
  using Panel = OwnerPreparedPanel<T>;
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 4 * sizeof(T);
  ExecutionContext context(runtime, policy);
  constexpr auto kRanks = 8UZ;
  const auto ranks = as<std::size_t>(context.Size());
  const auto rank = as<std::size_t>(context.Rank());
  ArrayRequire(ranks <= kRanks, ArrayErrorCode::kTopology);
  std::array<std::uint64_t, kRanks * Panel::kMetadataWords> ownership{};
  std::array<int, kRanks * Panel::kLayoutWords> layout{};
  const auto run = [&](const auto& group, auto&& producer, std::size_t rows = 1,
                       std::size_t stride = 0) {
    return group.template TryGatherOwnedPreparedPanels<T>(
        std::span(ownership).first(ranks * Panel::kMetadataWords),
        std::span(layout).first(ranks * Panel::kLayoutWords), producer, rows,
        stride);
  };
  // Exercise more than one full queue, with an empty owner and a short tail.
  constexpr auto kWidth = 4 * Panel::kQueuedSlices + 1;
  std::array<T, kWidth * kRanks> storage{};
  const auto values = std::span(storage).first(kWidth * (ranks - 1));
  const auto begin = rank ? kWidth * (rank - 1) : 0;
  const auto count = rank ? kWidth : 0UZ;
  const auto expected = [](std::size_t index) {
    return T(as<double>(index + 1), -as<double>(index + 3));
  };
  std::size_t calls = 0;
  const auto success = [&]() -> std::optional<Panel> {
    if (calls++ == 0) {
      std::ranges::fill(values, T(-99., -99.));
      for (auto i = begin; i < begin + count; ++i) {
        values[i] = expected(i);
      }
      return Panel{values, begin, count};
    }
    for (auto i = 0UZ; i < values.size(); ++i) {
      EXPECT_EQ(values[i], expected(i));
    }
    return std::nullopt;
  };
  const bool gathered = run(context, success);
  if (context.Size() > 1 &&
      (context.MaxNodeSize() == 1 || context.MaxNodeSize() == context.Size())) {
    EXPECT_TRUE(gathered);
  }
  if (gathered) {
    EXPECT_EQ(calls, 2U);
    // Identical ownership in every row, multiple transfers and padded tails.
    constexpr auto kRows = 11UZ;
    const auto stride = 3 * ranks + 2;
    std::array<T, (3 * kRanks + 2) * kRows> dense;
    const auto repeated = std::span(dense).first(kRows * stride - 2);
    std::ranges::fill(dense, T{-1});
    for (auto i = 0UZ; i < kRows; ++i) {
      for (auto j = 3 * rank; j < 3 * rank + 3; ++j) {
        dense[i * stride + j] = expected(i * stride + j);
      }
    }
    auto blocks = 0;
    const auto produce = [&]() -> std::optional<Panel> {
      if (blocks++) {
        return std::nullopt;
      }
      return Panel{repeated, 3 * rank, 3};
    };
    EXPECT_TRUE(run(context, produce, kRows, stride));
    EXPECT_EQ(blocks, 2);
    for (auto i = 0UZ; i < kRows * stride; ++i) {
      EXPECT_EQ(dense[i], i % stride < 3 * ranks ? expected(i) : T{-1});
    }
    blocks = 0;
    EXPECT_THROW(run(context, produce, kRows, stride - 1), ArrayError);
    EXPECT_THROW(run(context, produce, kRows + rank, stride), ArrayError);

    const auto root = context.Size() - 1;
    if (context.Rank() != root) {
      std::ranges::fill(values, T{});
    }
    context.Broadcast(values, root);
    context.ReduceSum(std::span<const T>(values),
                      context.Rank() == root ? values : std::span<T>{}, root);
    for (auto i = 0UZ; i < values.size(); ++i) {
      EXPECT_EQ(
          values[i],
          expected(i) * (context.Rank() == root ? as<double>(ranks) : 1.));
    }
    context.Sum(values);
    for (auto i = 0UZ; i < values.size(); ++i) {
      EXPECT_EQ(values[i], expected(i) * as<double>(2 * ranks - 1));
    }
    EXPECT_THROW(run(context,
                     [&]() -> std::optional<Panel> {
                       return Panel{values, begin,
                                    rank == 1 ? count - 1 : count};
                     }),
                 ArrayError);
    EXPECT_THROW(run(context,
                     [&]() -> std::optional<Panel> {
                       if (rank == 0) {
                         throw ArrayError(ArrayErrorCode::kNumeric);
                       }
                       return Panel{values, begin, count};
                     }),
                 ArrayError);
    if (context.Size() == 2 * context.MaxNodeSize() &&
        context.MaxNodeSize() > 1) {
      auto interleaved = context.Split(
          0, context.NodeRank() * context.Size() + context.Rank());
      calls = 0;
      EXPECT_FALSE(run(interleaved, success));
      EXPECT_EQ(calls, 0U);
      interleaved.Close();
    }
    calls = 0;
    EXPECT_TRUE(run(context, success));
    EXPECT_EQ(calls, 2U);
  } else {
    EXPECT_EQ(calls, 0U);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, PreparedRootPanelsCoordinateConsumerFailures) {
  using T = std::complex<double>;
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 2 * sizeof(T);
  ExecutionContext context(runtime, policy);
  std::array<T, 3> buffer{};
  const auto reduce = [&](int root, bool grouped, auto&& produce) {
    if (grouped) {
      context.ReduceNodeGroupedPreparedPanels<T>(root, produce);
    } else {
      context.ReducePreparedPanels<T>(root, produce);
    }
  };
  const auto run = [&](int root, std::size_t fail_at, bool grouped) {
    std::size_t step = 0;
    reduce(root, grouped, [&]() -> std::optional<std::span<T>> {
      const auto current = step++;
      if ((current == 1 || current == 3) && context.Rank() == root) {
        const auto scale = context.Size() * (context.Size() + 1.) / 2.;
        for (const auto value : buffer) {
          EXPECT_EQ(value, scale * T(double(current), -1.));
        }
      }
      if (current == fail_at && context.Rank() == root) {
        throw ArrayError(ArrayErrorCode::kNumeric);
      }
      if (current == 3) {
        return std::nullopt;
      }
      if (current == 1) {
        return std::span<T>{};
      }
      buffer.fill((context.Rank() + 1.) * T(double(current + 1), -1.));
      return buffer;
    });
    EXPECT_EQ(step, 4);
  };
  const auto root = context.Size() - 1;
  for (const bool grouped : {false, true}) {
    const auto before = context.Stats().messages;
    run(root, 4, grouped);
    EXPECT_EQ(context.Stats().messages - before, context.Size() > 1 ? 4 : 0);
    for (const auto fail_at : {0UZ, 1UZ, 3UZ}) {
      EXPECT_THROW(run(root, fail_at, grouped), ArrayError);
      run(0, 4, grouped);
    }
    EXPECT_THROW(run(context.Size(), 4, grouped), ArrayError);
    if (context.Size() > 1) {
      EXPECT_THROW(run(context.Rank(), 4, grouped), ArrayError);
      EXPECT_THROW(
          reduce(root, grouped,
                 [&]() -> std::optional<std::span<T>> {
                   return std::span(buffer).first(context.Rank() == 0 ? 0 : 1);
                 }),
          ArrayError);
    }
    run(root, 4, grouped);
  }
  if (context.Size() > 1) {
    EXPECT_THROW(run(root, 4, context.Rank() == root), ArrayError);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, GroupedPanelReducesSharedPrefixAndNodeSuffix) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 2 * sizeof(double);
  ExecutionContext context(runtime, policy);
  std::array<std::uint64_t, 1> tags{};
  std::array<PanelOwnership, 1> owner{};
  context.ResolvePanelOwnership(tags, owner, [&](auto marks, auto tag) {
    if (context.Rank() == 0) {
      marks[0] = tag;
    }
  });
  const auto suffix = owner[0] == PanelOwnership::kNode ? 0UZ : 10UZ;
  std::array<double, 24> values{};
  const auto run = [&](std::size_t shared, std::size_t local) {
    auto packet = std::span(values).first(shared + local);
    std::ranges::fill(packet.first(shared), 1.);
    std::ranges::fill(packet.subspan(shared), 2.);
    bool pending = true;
    context.SumNodeGroupedPreparedPanels<double>(
        [&]() -> std::optional<NodeGroupedPanel<double>> {
          if (std::exchange(pending, false)) {
            return NodeGroupedPanel<double>{packet, shared};
          }
          for (const auto value : packet.first(shared)) {
            EXPECT_EQ(value, context.Size());
          }
          for (const auto value : packet.subspan(shared)) {
            EXPECT_EQ(value, 2 * context.NodeSize());
          }
          return std::nullopt;
        });
  };
  for (const auto shared : {0UZ, 1UZ, 2UZ, 3UZ, 9UZ}) {
    run(shared, suffix);
  }
  if (context.MaxNodeSize() > 1) {
    EXPECT_THROW(context.SumNodeGroupedPreparedPanels<double>(
                     [&]() -> std::optional<NodeGroupedPanel<double>> {
                       const auto count = 2UZ + (context.NodeRank() != 0);
                       return NodeGroupedPanel<double>{
                           std::span(values).first(count), 1};
                     }),
                 ArrayError);
  }
  if (context.Size() > context.NodeSize()) {
    EXPECT_THROW(context.SumNodeGroupedPreparedPanels<double>(
                     [&]() -> std::optional<NodeGroupedPanel<double>> {
                       return NodeGroupedPanel<double>{
                           values, 1UZ + (owner[0] == PanelOwnership::kNode)};
                     }),
                 ArrayError);
  }
  EXPECT_THROW(context.SumNodeGroupedPreparedPanels<double>(
                   [&]() -> std::optional<NodeGroupedPanel<double>> {
                     return NodeGroupedPanel<double>{values, values.size() + 1};
                   }),
               ArrayError);
  EXPECT_THROW(context.SumNodeGroupedPreparedPanels<double>(
                   [&]() -> std::optional<NodeGroupedPanel<double>> {
                     if (context.Rank() == context.Size() - 1) {
                       throw ArrayError(ArrayErrorCode::kNumeric);
                     }
                     return NodeGroupedPanel<double>{values, 1};
                   }),
               ArrayError);
  run(9, suffix);
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, NodeOwnedPreparedPanelsResolveAndValidateExtents) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 2 * sizeof(double);
  ExecutionContext context(runtime, policy);
  std::array<std::uint64_t, 3> workspace{};
  std::array<PanelOwnership, 3> owners{};
  EXPECT_TRUE(context.ResolvePanelOwnership(workspace, owners,
                                            [&](auto tags, auto tag) {
                                              tags[0] = tag;
                                              if (context.Rank() == 0) {
                                                tags[1] = tag;
                                              }
                                            }));
  EXPECT_EQ(owners[0], context.NodeSize() == context.Size()
                           ? PanelOwnership::kNode
                           : PanelOwnership::kShared);
  EXPECT_EQ(owners[2], PanelOwnership::kNone);
  EXPECT_NE(owners[1], PanelOwnership::kShared);
  const auto first_node_size =
      context.MaxCount(context.Rank() == 0 ? context.NodeSize() : 0);
  EXPECT_EQ(context.Sum(double(owners[1] == PanelOwnership::kNode)),
            double(first_node_size));

  std::array<double, 3> shared{}, local{};
  const auto node_values = std::span<double>(local).first(
      owners[1] == PanelOwnership::kNode ? 3 : 1);
  bool prepared = false;
  const auto run = [&] {
    prepared = false;
    context.SumNodeOwnedPreparedPanels<double>(
        [&]() -> std::optional<NodePreparedPanel<double>> {
          if (prepared) {
            for (const double value : shared) {
              EXPECT_EQ(value, context.Size());
            }
            for (const double value : node_values) {
              EXPECT_EQ(value, 2 * context.NodeSize());
            }
            return std::nullopt;
          }
          prepared = true;
          shared.fill(1.);
          local.fill(2.);
          return NodePreparedPanel<double>{shared, node_values};
        });
    EXPECT_TRUE(prepared);
  };
  run();
  if (context.MaxNodeSize() > 1) {
    EXPECT_THROW(context.SumNodeOwnedPreparedPanels<double>(
                     [&]() -> std::optional<NodePreparedPanel<double>> {
                       return NodePreparedPanel<double>{
                           shared, context.NodeRank() == 0
                                       ? node_values.first(0)
                                       : node_values};
                     }),
                 ArrayError);
  }
  EXPECT_THROW(context.SumNodeOwnedPreparedPanels<double>(
                   [&]() -> std::optional<NodePreparedPanel<double>> {
                     if (context.Rank() == context.Size() - 1) {
                       throw ArrayError(ArrayErrorCode::kNumeric);
                     }
                     return NodePreparedPanel<double>{shared, node_values};
                   }),
               ArrayError);
  run();
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, ScheduledNodePanelsCoordinateDeferredFailures) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = sizeof(double);
  ExecutionContext context(runtime, policy);
  constexpr std::array pages{PanelScope::kNode, PanelScope::kNode,
                             PanelScope::kShared, PanelScope::kNode,
                             PanelScope::kNode};
  constexpr auto kTiles = 2UZ;
  constexpr auto kSteps = pages.size() * kTiles;
  std::array<double, 2> shared{}, local{};
  const auto run = [&](std::size_t fail_at) {
    auto step = 0UZ;
    context.SumNodeOwnedPreparedPanels<double>(
        pages, kTiles, [&]() -> std::optional<NodePreparedPanel<double>> {
          const auto current = step++;
          if (current && pages[(current - 1) / kTiles] == PanelScope::kShared) {
            EXPECT_EQ(shared[0], context.Size());
          }
          if (current) {
            EXPECT_EQ(local[0], context.NodeSize());
          }
          if (current == fail_at && context.Rank() == context.Size() - 1) {
            throw ArrayError(ArrayErrorCode::kNumeric);
          }
          if (current == kSteps) {
            return std::nullopt;
          }
          local.fill(1.);
          if (pages[current / kTiles] == PanelScope::kNode) {
            return NodePreparedPanel<double>{{}, local};
          }
          shared.fill(1.);
          return NodePreparedPanel<double>{shared, local};
        });
    EXPECT_EQ(step, kSteps + 1);
  };
  run(kSteps + 1);
  for (const auto fail_at : {1UZ, 7UZ, kSteps}) {
    try {
      run(fail_at);
      ADD_FAILURE() << "Expected a coordinated preparation error";
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), ArrayErrorCode::kNumeric);
    }
    run(kSteps + 1);
  }
  if (context.Size() > 1) {
    std::array<PanelScope, 2050> mismatched{};
    if (context.Rank() == 0) {
      mismatched.back() = PanelScope::kShared;
    }
    EXPECT_THROW(context.SumNodeOwnedPreparedPanels<double>(
                     mismatched, 1,
                     [&]() -> std::optional<NodePreparedPanel<double>> {
                       ADD_FAILURE()
                           << "A mismatched schedule entered panel assembly";
                       return std::nullopt;
                     }),
                 ArrayError);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, SharedPreparedPanelsCoordinateBudgetAndProducerFailures) {
  using T = std::complex<double>;
  Runtime runtime(SharedNodeTestOptions());
  ExecutionContext context(runtime);
  constexpr std::size_t capacity = 5;
  BudgetAllocator<true> budget(SystemAllocator(), 4096);
  BudgetAllocator<true> limited(SystemAllocator(),
                                context.Rank() == 0 ? 0 : 4096);
  const bool single_node =
      context.Size() > 1 && context.NodeSize() == context.Size();
  std::size_t step = 0;
  const auto produce =
      [&](std::span<T> staging,
          std::span<const T> previous) -> std::optional<std::size_t> {
    EXPECT_EQ(budget.ReservedBytes(),
              (context.Rank() == 0 ? 2 : 1) * capacity * sizeof(T));
    if (step == 1 || step == 3) {
      EXPECT_EQ(previous.size(), capacity);
      for (std::size_t i = 0; i < previous.size(); ++i) {
        const auto ranks = double(context.Size());
        EXPECT_EQ(previous[i], T(ranks * (ranks - 1) / 2, ranks * i));
      }
    } else {
      EXPECT_TRUE(previous.empty());
    }
    switch (step++) {
      case 1:
        return 0;
      case 3:
        return std::nullopt;
      default:
        for (std::size_t i = 0; i < staging.size(); ++i) {
          staging[i] = T(context.Rank(), i);
        }
        return staging.size();
    }
  };
  EXPECT_FALSE(
      context.TrySumSharedPreparedPanels<T>(capacity, limited, produce));
  EXPECT_EQ(step, 0);
  EXPECT_EQ(limited.ReservedBytes(), 0);
  EXPECT_EQ(limited.Stats().live_bytes, 0);
  EXPECT_EQ(context.TrySumSharedPreparedPanels<T>(capacity, budget, produce),
            single_node);
  EXPECT_EQ(step, single_node ? 4 : 0);
  if (single_node) {
    step = 0;
    EXPECT_THROW(context.TrySumSharedPreparedPanels<T>(
                     capacity, budget,
                     [&](std::span<T> staging, std::span<const T> previous) {
                       if (step == 1 && context.Rank() == context.Size() - 1) {
                         throw ArrayError(ArrayErrorCode::kNumeric);
                       }
                       return produce(staging, previous);
                     }),
                 ArrayError);
    EXPECT_EQ(budget.ReservedBytes(), 0);
    EXPECT_EQ(budget.Stats().live_bytes, 0);
    step = 0;
    EXPECT_TRUE(
        context.TrySumSharedPreparedPanels<T>(capacity, budget, produce));
  }
  EXPECT_EQ(budget.ReservedBytes(), 0);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, SharedPreparedPanelTransformOwnsWholeRows) {
  using T = std::complex<double>;
  Runtime runtime(SharedNodeTestOptions());
  ExecutionContext context(runtime);
  BudgetAllocator<true> budget(SystemAllocator(), 4096);
  constexpr std::size_t width = 3, capacity = 2 * width;
  const bool shared =
      context.Size() > 1 && context.NodeSize() == context.Size();
  bool mismatch = false, fail_transform = false;
  auto run = [&] {
    std::size_t step = 0;
    return context.TrySumSharedPreparedPanels<T>(
        capacity, budget,
        [&](std::span<T> staging, std::span<const T> previous)
            -> std::optional<std::array<std::size_t, 2>> {
          // A producer can fill the next batch before consuming the last.
          for (std::size_t i = 0; i < capacity; ++i) {
            staging[i] = T(context.Rank(), step * capacity + i);
          }
          if (step) {
            EXPECT_EQ(previous.size(), capacity);
            const auto ranks = double(context.Size());
            for (std::size_t i = 0; i < previous.size(); ++i) {
              const auto next = (i / width) * width + (i + 1) % width;
              EXPECT_EQ(previous[i], T(ranks * (ranks - 1) / 2,
                                       ranks * ((step - 1) * capacity + next)));
            }
          }
          if (step++ == 3) {
            return std::nullopt;
          }
          return std::array{capacity,
                            mismatch && context.Rank() == 0 ? 2UZ : width};
        },
        [&](std::span<T> rows, std::size_t row_width) {
          EXPECT_EQ(row_width, width);
          if (fail_transform && context.Rank() == context.Size() - 1) {
            throw ArrayError(ArrayErrorCode::kNumeric);
          }
          for (std::size_t row = 0; row < rows.size(); row += row_width) {
            const auto values = rows.subspan(row, row_width);
            std::ranges::rotate(values, values.begin() + 1);
          }
        });
  };
  if (shared) {
    mismatch = true;
    EXPECT_THROW(run(), ArrayError);
    mismatch = false;
    fail_transform = true;
    EXPECT_THROW(run(), ArrayError);
    fail_transform = false;
  }
  EXPECT_EQ(run(), shared);
  EXPECT_EQ(budget.ReservedBytes(), 0);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpi, BorrowedHostAndPrivateCommunicatorLifetime) {
  Runtime runtime(SharedNodeTestOptions());
  EXPECT_FALSE(runtime.OwnsMpi());
  EXPECT_GE(runtime.Capabilities().mpi_thread_support, MPI_THREAD_FUNNELED);
  ExecutionContext context(runtime);
  int comparison = MPI_IDENT;
  ASSERT_EQ(
      MPI_Comm_compare(MPI_COMM_WORLD, context.Communicator(), &comparison),
      MPI_SUCCESS);
  EXPECT_EQ(comparison, MPI_CONGRUENT);
  EXPECT_THROW(runtime.Shutdown(), ArrayError);
  context.Close();
  runtime.Shutdown();
  int finalized = 1;
  EXPECT_EQ(MPI_Finalized(&finalized), MPI_SUCCESS);
  EXPECT_EQ(finalized, 0);
}

TEST(ParallelMpi, BoundedTypedBroadcastAndEmptyRanks) {
  Runtime runtime(SharedNodeTestOptions());
  ExecutionPolicy policy;
  policy.transfer_bytes = 3 * sizeof(std::complex<double>);
  ExecutionContext context(runtime, policy);
  std::array<std::complex<double>, 17> values{};
  const int root = context.Size() - 1;
  if (context.Rank() == root) {
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = {as<double>(i), -as<double>(i)};
    }
  }
  context.Broadcast(std::span<std::complex<double>>(values), root);
  for (std::size_t i = 0; i < values.size(); ++i) {
    EXPECT_EQ(values[i], (std::complex<double>(as<double>(i), -as<double>(i))));
  }
  EXPECT_EQ(context.Stats().messages, context.Size() > 1 ? 6 : 0);
  EXPECT_EQ(context.Stats().received_bytes,
            context.Rank() == root ? 0 : values.size() * sizeof(values[0]));
  EXPECT_EQ(context.Stats().sent_bytes,
            context.Rank() == root
                ? values.size() * sizeof(values[0]) * (context.Size() - 1)
                : 0);
  context.Broadcast(std::span<double>{}, 0);
  if (context.Size() > 1) {
    EXPECT_THROW(context.Broadcast(std::span<std::complex<double>>(values),
                                   context.Rank()),
                 ArrayError);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(ParallelMpiHost, RejectsSingleThreadSupport) {
  int provided = 0;
  ASSERT_EQ(MPI_Query_thread(&provided), MPI_SUCCESS);
  if (provided != MPI_THREAD_SINGLE) {
    GTEST_SKIP();
  }
  bool rejected = false;
  try {
    Runtime runtime(SharedNodeTestOptions());
    runtime.Shutdown();
  } catch (const ArrayError& error) {
    rejected = error.Code() == ArrayErrorCode::kThread;
  }
  EXPECT_TRUE(rejected);
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  if (argc > 1 && std::string_view(argv[1]) == "--host-single") {
    int provided = 0;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_SINGLE, &provided) !=
        MPI_SUCCESS) {
      return 2;
    }
    ::testing::InitGoogleTest(&argc, argv);
    ::testing::GTEST_FLAG(filter) = "ParallelMpiHost.*";
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return provided == MPI_THREAD_SINGLE ? result : 1;
  }
  const bool strict =
      argc > 1 && std::string_view(argv[1]) == "--reject-intranode";
  autoqc::Runtime runtime(strict ? autoqc::RuntimeOptions{.use_mpi = true}
                                 : autoqc::SharedNodeTestOptions(),
                          &argc, &argv);
  if (!runtime.OwnsMpi()) {
    return 2;
  }
  if (argc > 1 && std::string_view(argv[1]) == "--reject-intranode") {
    MPI_Comm node = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &node);
    int count = 0, maximum = 0;
    MPI_Comm_size(node, &count);
    MPI_Comm_free(&node);
    MPI_Allreduce(&count, &maximum, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (maximum < 2) {
      runtime.Shutdown();
      return 77;
    }
    int rejected = 0, all_rejected = 0;
    try {
      autoqc::ExecutionContext context(runtime);
      context.Close();
    } catch (const autoqc::ArrayError& error) {
      rejected += error.Code() == autoqc::ArrayErrorCode::kTopology ? 1 : 0;
    }
    try {
      autoqc::ExecutionContext context(MPI_COMM_WORLD);
      context.Close();
    } catch (const autoqc::ArrayError& error) {
      rejected += error.Code() == autoqc::ArrayErrorCode::kTopology ? 1 : 0;
    }
    MPI_Allreduce(&rejected, &all_rejected, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    runtime.Shutdown();
    return all_rejected == 2 ? 0 : 1;
  }
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  int local = 1, global = 1;
  try {
    local = RUN_ALL_TESTS();
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    runtime.Shutdown();
  } catch (...) {
    MPI_Abort(MPI_COMM_WORLD, 3);
    return 3;
  }
  int finalized = 0;
  MPI_Finalized(&finalized);
  return finalized ? global : 2;
} catch (...) {
  int initialized = 0, finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized && !finalized) {
    MPI_Abort(MPI_COMM_WORLD, 3);
  }
  return 3;
}

#else
#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <new>
#include <span>
#include <system_error>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>

#include <sys/syscall.h>
#endif

#include <gtest/gtest.h>

#include "utils/affinity.hpp"
#include "utils/allocator.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

#if ((defined(AUTOQC_USE_MKL)))
#include <mkl_service.h>
#endif

// parallel
namespace autoqc {

#if defined(__linux__)
static void CheckStartupBinding() {
  try {
    unsigned cpu = 0;
    ArrayRequire(syscall(SYS_getcpu, &cpu, nullptr, nullptr) == 0);
    std::array<char, 128> path{};
    const auto end = msg::format_to(
        path.begin(),
        "/sys/devices/system/cpu/cpu{}/topology/physical_package_id", cpu);
    *end = '\0';
    const int file = open(path.data(), O_RDONLY | O_CLOEXEC);
    ArrayRequire(file >= 0);
    std::array<char, 32> text{};
    const auto bytes = read(file, text.data(), text.size());
    const auto closed = close(file);
    ArrayRequire(bytes > 0 && closed == 0);
    int socket = -1;
    ArrayRequire(std::from_chars(text.data(), text.data() + bytes, socket).ec ==
                 std::errc{});
    BudgetAllocator limited(SystemAllocator(), 256);
    bool exhausted = false;
    try {
      BindCpuSocket(socket, limited.GetAllocator(), 1, false);
    } catch (const std::bad_alloc&) {
      exhausted = true;
    }
    ArrayRequire(exhausted && limited.Stats().live_bytes == 0);
    BudgetAllocator budget(SystemAllocator());
    const auto info = BindCpuSocket(socket, budget.GetAllocator(), 0, false);
    ArrayRequire(info.socket == socket && info.cores > 0 &&
                 info.logical_cpus >= info.cores && !info.memory_bound);
    ArrayRequire(budget.Stats().live_bytes == 0);
#ifdef _OPENMP
    ArrayRequire(info.threads == info.cores &&
                 omp_get_max_threads() == info.threads &&
                 omp_get_proc_bind() == omp_proc_bind_close);
    auto backing = Buffer<int>::Create(budget.GetAllocator(),
                                       ArrayMultiply(2, info.logical_cpus));
    ArrayRequire(static_cast<bool>(backing));
    int failures = 0;
#pragma omp parallel num_threads(std::min(2, info.threads)) \
    reduction(+ : failures)
    {
      unsigned actual = 0;
      failures += syscall(SYS_getcpu, &actual, nullptr, nullptr) != 0;
      const int place = omp_get_place_num();
      const auto offset =
          as<std::size_t>(omp_get_thread_num()) * info.logical_cpus;
      auto members = backing.Value().Span().subspan(offset, info.logical_cpus);
      const auto count = omp_get_place_num_procs(place);
      if (place < 0 || count <= 0 || count > as<int>(members.size())) {
        ++failures;
      } else {
        omp_get_place_proc_ids(place, members.data());
        failures += std::find(members.begin(), members.begin() + count,
                              as<int>(actual)) == members.begin() + count;
      }
    }
    ArrayRequire(failures == 0);
    backing.Value() = {};
#else
    ArrayRequire(info.threads == 1);
#endif
    ArrayRequire(budget.Stats().live_bytes == 0);
    std::exit(0);
  } catch (const std::exception& error) {
    msg::println<0>(stderr, "binding test: {}", error.what());
    std::exit(1);
  }
}

TEST(ParallelBinding, FreshProcessBindsAvailableSocketAndOpenMpWorkers) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  // Re-exec isolates process-global startup configuration from other tests.
  EXPECT_EXIT(CheckStartupBinding(), ::testing::ExitedWithCode(0), "");
}
#endif

TEST(Parallel, CapabilitiesAndExplicitRuntimeLifetime) {
  constexpr MpiTopology node{4, 11, 10000001};
  static_assert(node.PerRank(3).threads == 3 &&
                node.PerRank(3).memory_bytes == 3333333);
  EXPECT_THROW((void)node.PerRank(0), ArrayError);
  EXPECT_THROW((void)node.PerRank(5), ArrayError);
  EXPECT_THROW((void)(MpiTopology{2, 1, 8}.PerRank(2)), ArrayError);
  EXPECT_THROW((void)(MpiTopology{2, 2, 1}.PerRank(2)), ArrayError);
  static_assert(MpiTopology{2, 2, 2}.PerRank(2).memory_bytes == 1);
  Runtime runtime({.topology = node});
  EXPECT_FALSE(runtime.Capabilities().mpi);
  EXPECT_FALSE(runtime.OwnsMpi());
#ifdef _OPENMP
  EXPECT_TRUE(runtime.Capabilities().openmp);
#else
  EXPECT_FALSE(runtime.Capabilities().openmp);
#endif
#if defined(AUTOQC_USE_HDF5)
  EXPECT_TRUE(runtime.Capabilities().hdf5);
  EXPECT_EQ(runtime.Capabilities().hdf5_version[0], 1);
#else
  EXPECT_FALSE(runtime.Capabilities().hdf5);
#endif
  ExecutionContext context(runtime);
  EXPECT_EQ(context.Rank(), 0);
  EXPECT_EQ(context.Size(), 1);
  EXPECT_EQ(context.MemoryLimit(), node.node_memory_bytes);
  EXPECT_EQ(context.ThreadLimit(), node.node_threads);
  BudgetAllocator budget(SystemAllocator(), 128);
  {
    const auto buffer =
        context.AllocateBuffer<double>(budget.GetAllocator(), 16);
    EXPECT_TRUE(
        std::ranges::all_of(buffer.Span(), [](double x) { return x == 0.; }));
    EXPECT_THROW((void)context.AllocateBuffer<double>(budget.GetAllocator(), 1),
                 std::bad_alloc);
  }
  EXPECT_EQ(budget.AvailableBytes(), 128UZ);
  std::array<double, 1> value{};
  context.Sum(std::span(value), [&] { value[0] = 2.; });
  EXPECT_EQ(value[0], 2.);
  EXPECT_THROW(runtime.Shutdown(), ArrayError);
  context.Close();
  runtime.Shutdown();
  EXPECT_THROW(context.Require(true), ArrayError);
  EXPECT_THROW((void)context.AllocateBuffer<double>(budget.GetAllocator(), 1),
               ArrayError);
  EXPECT_THROW(runtime.Shutdown(), ArrayError);
}

TEST(Parallel, WorkerErrorsJoinAndContextRemainsUsable) {
  static_assert(EinsumPolicyFor({}).threading == EinsumThreading::kSerial);
  static_assert(EinsumPolicyFor({4, ExecutionMode::kOuterParallel}).threading ==
                EinsumThreading::kAuto);
  static_assert(EinsumPolicyFor({4, ExecutionMode::kInnerBlas}).threading ==
                EinsumThreading::kGemm);
  EXPECT_THROW((void)EinsumPolicyFor({0}), ArrayError);
  static_assert(PartitionOffset(5, 3, 1) == 2 && PartitionOffset(5, 3, 2) == 4);
  static_assert(PartitionOffset(1, 4, 3) == 1 && PartitionOffset(0, 4, 4) == 0);
  static_assert(PartitionOffset(kMaxAllocation, 7, 7) == kMaxAllocation);
  EXPECT_THROW((void)PartitionOffset(3, 0, 0), ArrayError);
  EXPECT_THROW((void)PartitionOffset(3, 4, 5), ArrayError);
  EXPECT_THROW((void)TaskTeamPlan::Prepare(1, 1, 0, 100, 99), ArrayError);
  static_assert(TaskTeamPlan::Prepare(1, 8, 0, 100, 100).outer_workers == 1);
#ifdef _OPENMP
  static_assert(TaskTeamPlan::Prepare(8, 8, 0, 100, 400).outer_workers == 4);
  ForEachWorker(2, [](int, int) {
    EXPECT_EQ(TaskTeamPlan::Prepare(1, 8, 0, 100, 100).inner_threads, 1);
  });
#endif
  Runtime runtime;
  ExecutionPolicy policy;
#ifdef _OPENMP
  policy.mode = ExecutionMode::kOuterParallel;
  policy.max_threads = 2;
#endif
  ExecutionContext context(runtime, policy);
  std::array<int, 9> visited{};
  EXPECT_THROW(context.Execute(visited.size(),
                               [&](std::size_t i, WorkerContext&) {
                                 visited[i] = 1;
                                 if (i == 3) {
                                   throw ArrayError(ArrayErrorCode::kNumeric);
                                 }
                               }),
               ArrayError);
  EXPECT_TRUE(
      std::ranges::all_of(visited, [](int value) { return value == 1; }));
  EXPECT_THROW(
      context.ForEach(
          1, [&](std::size_t, WorkerContext&) { context.Require(true); }),
      ArrayError);
  EXPECT_THROW(context.ForEach(
                   1, [&](std::size_t, WorkerContext&) { runtime.Shutdown(); }),
               ArrayError);
  context.Execute(1, [&](std::size_t, WorkerContext&) { visited[0] = 7; });
  EXPECT_EQ(visited[0], 7);
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc
#endif
