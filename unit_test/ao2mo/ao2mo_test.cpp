#include "ao2mo.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "ao2mo/distributed.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/relativistic.hpp"
#include "ao2mo/storage.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#if defined(AUTOQC_TEST_HAS_AUTODIFF)
#include "ao2mo/response.hpp"
#endif
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "utils/ga.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/threading.hpp"
#if defined(AUTOQC_USE_HDF5)
#include "utils/storage.hpp"
#endif

namespace autoqc {

static RuntimeOptions AO2MOTestRuntime() {
  bool mpi = false;
#if defined(AUTOQC_USE_MPI)
  mpi = std::getenv("AUTOQC_AO2MO_TEST_LOCAL") == nullptr;
#endif
  return {.use_mpi = mpi,
          .topology = {.max_ranks_per_node = 4,
                       .node_threads = 8,
                       .node_memory_bytes = 512UZ * 1024 * 1024}};
}

TEST(AO2MO, HalfRelayAdjointReturnsEachComplexSeedToItsAOProducer) {
  using C = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    constexpr std::size_t rows = 5, cols = 9, width = 3;
    constexpr std::array<std::size_t, 5> bounds{0, 2, 5, 6, cols};
    const auto ranks = as<std::size_t>(context.Size());
    const auto rank = as<std::size_t>(context.Rank());
    BudgetAllocator budget(SystemAllocator(), 1UZ << 20);
    const GlobalArraySpec<2> spec{
        .shape = {rows, ranks * width},
        .tile_shape = {2, ranks * width},
        .distribution = GlobalArrayDistribution::kCyclic};
    GlobalArray<C, 2> relay(context, budget.GetAllocator(), spec, 1UZ << 20);
    std::array<C, rows * width> panel{};
    std::array<C, width> transfer{};
    const NDArray<C, 2> work(panel, {rows, width});
    const auto value = [](std::size_t row, std::size_t col) {
      return C(.2 + .13 * as<double>(row), .03 * as<double>(col + row));
    };
    const auto seed = [](std::size_t row, std::size_t col) {
      return C(.6 - .11 * as<double>(col), .07 * as<double>(2 * row + col));
    };
    double forward = 0., reverse = 0., expected = 0.;
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        expected += std::real(std::conj(seed(i, j)) * value(i, j));
      }
    }
    const auto old = budget.Stats().allocations;
    const auto primal = RelayAO2MOHalfInto(
        context, relay.Handle(), cols, work, std::span<C>(transfer), 1,
        [&](std::size_t first, NDArray<C, 2> out) {
          for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < out.shape()[1]; ++j) {
              out.At({i, j}) = value(i, first + j);
            }
          }
        },
        [&](std::size_t row, std::size_t, std::size_t first,
            NDArray<const C, 2> in) {
          for (std::size_t i = 0; i < in.shape()[0]; ++i) {
            for (std::size_t j = 0; j < in.shape()[1]; ++j) {
              forward += std::real(std::conj(seed(row + i, first + j)) *
                                   in.At({i, j}));
            }
          }
        },
        1UZ << 20, bounds);
    const auto send = [&](std::size_t row, std::size_t local, std::size_t first,
                          NDArray<C, 2> out) {
      EXPECT_EQ((row / 2) % ranks, rank);
      EXPECT_EQ(local, (row / 2) / ranks * 2);
      for (std::size_t i = 0; i < out.shape()[0]; ++i) {
        for (std::size_t j = 0; j < out.shape()[1]; ++j) {
          out.At({i, j}) = seed(row + i, first + j);
        }
      }
    };
    const auto receive = [&](std::size_t first, NDArray<const C, 2> in) {
      const auto it = std::ranges::find(bounds, first);
      EXPECT_EQ(as<std::size_t>(it - bounds.begin()) % ranks, rank);
      for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < in.shape()[1]; ++j) {
          EXPECT_EQ(in.At({i, j}), seed(i, first + j));
          reverse += std::real(std::conj(in.At({i, j})) * value(i, first + j));
        }
      }
    };
    const auto run = [&](std::uint64_t generation, auto&& give, auto&& take) {
      return RelayAO2MOHalfAdjointInto(context, relay.Handle(), cols, work,
                                       std::span<C>(transfer), generation, give,
                                       take, 1UZ << 20, bounds);
    };
    EXPECT_THROW(run(0, send, receive), ArrayError);
    EXPECT_THROW(run(2, send,
                     [&](std::size_t, NDArray<const C, 2>) {
                       ArrayRequire(rank != 0, ArrayErrorCode::kNumeric);
                     }),
                 ArrayError);
    const auto adjoint = run(3, send, receive);
    EXPECT_TRUE(primal.complete);
    EXPECT_TRUE(adjoint.complete);
    EXPECT_EQ(adjoint.get_calls, primal.put_calls);
    EXPECT_EQ(adjoint.mpi_get_flushes, primal.mpi_put_flushes);
    const auto fragments =
        primal.put_calls * (ranks == 1 ? rows : relay.TileCount());
    EXPECT_EQ(primal.transfer_fragments, fragments);
    EXPECT_EQ(adjoint.transfer_fragments, fragments);
    EXPECT_EQ(primal.mpi_put_flushes, ranks == 1 ? 0 : fragments);
    EXPECT_EQ(adjoint.logical_bytes, primal.logical_bytes);
    EXPECT_EQ(adjoint.remote_bytes, primal.remote_bytes);
    EXPECT_EQ(budget.Stats().allocations, old);
    EXPECT_NEAR(context.Sum(forward), expected, 1e-13);
    EXPECT_NEAR(context.Sum(reverse), expected, 1e-13);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, RealPairPanelsShareOnlyTheHalfTransform) {
  constexpr auto n = 33UZ, k = 19UZ;
  constexpr auto nk = k * (k + 1) / 2, count = n * (n + 1) / 2 * nk;
  constexpr AOFrame bra{{}, AoRepresentation::kSpherical, n};
  constexpr AOFrame ket{{}, AoRepresentation::kSpherical, k};
  constexpr AO2MODataVersion version{{}, 1};
  BudgetAllocator budget(SystemAllocator(), 4UZ << 20);
  auto payload =
      Buffer<double>::CreateForOverwrite(budget.GetAllocator(), count);
  ASSERT_TRUE(payload);
  auto input = std::move(payload).Value();
  // S4 has no pair exchange. Both passes end in a short panel.
  for (auto i = 0UZ; i < count; ++i) {
    input.Data()[i] = as<double>(i + 1);
  }
  const auto source = AO2MORealPackedWorkspace::Source::Trusted(
      {input.Span(), {count}}, {bra, bra, ket, ket}, version);
  std::array<double, n * n> left{};
  std::array<double, k * k> right{};
  for (auto i = 0UZ; i < n; ++i) {
    left[i * (n + 1)] = 1.;
  }
  for (auto i = 0UZ; i < k; ++i) {
    right[i * (k + 1)] = 1.;
  }
  constexpr std::array a{32UZ, 0UZ, 8UZ, 31UZ, 8UZ},
      b{15UZ, 6UZ, 0UZ, 14UZ, 2UZ};
  const AO2MOSelection<double> x{bra, version, {left, {n, n}}, a},
      y{ket, version, {right, {k, k}}, b};
  const auto request = GeneralAO2MO(x, x, y, y);
  std::array<double, 625> out{};
  const auto pair = [](auto i, auto j) {
    const auto hi = std::max(i, j);
    return hi * (hi + 1) / 2 + std::min(i, j);
  };
  const auto run = [&](int threads, std::size_t limit) {
    const auto old = budget.Stats().live_bytes;
    AO2MORealPackedWorkspace plan(source, request, budget.GetAllocator(), limit,
                                  8, {.max_threads = threads});
    EXPECT_EQ(plan.Bytes(), sizeof(plan) + budget.Stats().live_bytes - old);
    const auto before = budget.Stats().allocations;
    out.fill(-1.);
    plan.ExecuteInto(source, {out, request.Shape()});
    EXPECT_EQ(before, budget.Stats().allocations);
    auto it = out.begin();
    for (auto p : a) {
      for (auto q : a) {
        for (auto r : b) {
          for (auto s : b) {
            EXPECT_EQ(*it++, as<double>(1 + pair(p, q) * nk + pair(r, s)));
          }
        }
      }
    }
    return plan.Bytes();
  };
  const auto serial = run(1, 1UZ << 20);
  EXPECT_EQ(run(2, serial + 4096), serial);
  EXPECT_GE(run(2, 1UZ << 20), serial);
}

TEST(AO2MO, PackedAOInputsFeedBoundedComplexTransformWithoutRestore) {
  using C = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    constexpr std::size_t n = 3;
    const AOFrame frame{{}, AoRepresentation::kSpherical, n};
    const std::array frames{frame, frame, frame, frame};
    const AO2MODataVersion version{{}, 1};
    std::array<std::array<C, n * 2>, 4> coefficients{};
    for (std::size_t slot = 0; slot < 4; ++slot) {
      for (std::size_t i = 0; i < n * 2; ++i) {
        coefficients[slot][i] = C(.1 + .03 * (as<double>(slot) + as<double>(i)),
                                  .02 * (as<double>(slot) + 2 * as<double>(i)));
      }
    }
    const std::array<std::size_t, 2> columns{1, 0};
    const auto selection = [&](std::size_t slot) {
      return AO2MOSelection<C>{
          frame, version, {coefficients[slot], {n, 2}}, columns};
    };
    const auto request =
        GeneralAO2MO(selection(0), selection(1), selection(2), selection(3));
    const auto check = [&]<AO2MOPacking packing>() {
      // Impose only the declared symmetries; s4 deliberately lacks pair
      // exchange.
      const auto integral = [](std::size_t i, std::size_t j, std::size_t k,
                               std::size_t l) {
        if constexpr (packing == AO2MOPacking::kS1) {
          return as<double>(1 + i + 2 * j + 3 * k + 5 * l);
        } else if constexpr (packing == AO2MOPacking::kS2ij) {
          return as<double>(1 + i + j + 3 * k + 5 * l);
        } else if constexpr (packing == AO2MOPacking::kS2kl) {
          return as<double>(1 + i + 2 * j + 3 * (k + l));
        } else if constexpr (packing == AO2MOPacking::kS4) {
          return as<double>(1 + i + j + 3 * (k + l));
        } else {
          return as<double>((i + j + 1) * (k + l + 1) + i * j + k * l);
        }
      };
      std::array<C, 16> oracle{};
      for (std::size_t p = 0; p < 2; ++p) {
        for (std::size_t q = 0; q < 2; ++q) {
          for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t s = 0; s < 2; ++s) {
              for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                  for (std::size_t k = 0; k < n; ++k) {
                    for (std::size_t l = 0; l < n; ++l) {
                      oracle[((p * 2 + q) * 2 + r) * 2 + s] +=
                          std::conj(coefficients[0][i * 2 + columns[p]]) *
                          coefficients[1][j * 2 + columns[q]] *
                          std::conj(coefficients[2][k * 2 + columns[r]]) *
                          coefficients[3][l * 2 + columns[s]] *
                          integral(i, j, k, l);
                    }
                  }
                }
              }
            }
          }
        }
      }
      std::array<double, n * n * n * n> payload{};
      std::size_t count = 0;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          if (packing != AO2MOPacking::kS1 && packing != AO2MOPacking::kS2kl &&
              j > i) {
            continue;
          }
          for (std::size_t k = 0; k < n; ++k) {
            for (std::size_t l = 0; l < n; ++l) {
              if (packing != AO2MOPacking::kS1 &&
                  packing != AO2MOPacking::kS2ij && l > k) {
                continue;
              }
              if (packing == AO2MOPacking::kS8 &&
                  k * (k + 1) / 2 + l > i * (i + 1) / 2 + j) {
                continue;
              }
              payload[count++] = integral(i, j, k, l);
            }
          }
        }
      }
      std::reverse(payload.begin(), payload.begin() + count);
      const auto source = AO2MOArraySource<double, packing>::Trusted(
          {std::span<const double>(payload).first(count),
           {count},
           {-1},
           count - 1},
          frames, version);
      BudgetAllocator budget(SystemAllocator());
      AO2MOStreamWorkspace<C> workspace(
          context, source.Version(), source.Frames(), request,
          budget.GetAllocator(), 1 << 20, sizeof(payload), 0, 2, 2, 1);
      const auto allocations = budget.Stats().allocations;
      std::size_t written = 0;
      workspace.Execute(
          version, 1,
          [&](std::size_t ket, std::size_t i, std::size_t j,
              NDArray<C, 2> panel) { source.ReadPanelInto(ket, i, j, panel); },
          [&](std::size_t row, std::size_t r, std::size_t s,
              NDArray<const C, 2> block) {
            for (std::size_t i = 0; i < block.shape()[0]; ++i) {
              for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                EXPECT_LT(std::abs(block.At({i, j}) -
                                   oracle[(row * 2 + r + i) * 2 + s + j]),
                          1e-12);
                ++written;
              }
            }
          });
      EXPECT_EQ(written, workspace.Layout().local_rows * 4);
      EXPECT_EQ(budget.Stats().allocations, allocations);
      std::array<C, 4> untouched{C{9}, C{9}, C{9}, C{9}};
      EXPECT_THROW(
          source.ReadPanelInto(n * n, 0, 0, NDArray<C, 2>(untouched, {2, 2})),
          ArrayError);
      EXPECT_EQ(untouched[0], C{9});
      EXPECT_THROW(
          (AO2MOArraySource<double, packing>::Trusted(
              {std::span<const double>(payload).first(count - 1), {count - 1}},
              frames, version)),
          ArrayError);
    };
    check.template operator()<AO2MOPacking::kS1>();
    check.template operator()<AO2MOPacking::kS2ij>();
    check.template operator()<AO2MOPacking::kS2kl>();
    check.template operator()<AO2MOPacking::kS4>();
    check.template operator()<AO2MOPacking::kS8>();
    std::array<C, 21> complex_payload{};
    EXPECT_THROW((AO2MOArraySource<C, AO2MOPacking::kS8>::Trusted(
                     {complex_payload, {21}}, frames, version)),
                 ArrayError);
    auto wrong_frames = frames;
    wrong_frames[1].identity[0] = 1;
    std::array<double, 36> s4{};
    EXPECT_THROW((AO2MOArraySource<double, AO2MOPacking::kS4>::Trusted(
                     {s4, {36}}, wrong_frames, version)),
                 ArrayError);
  }
  context.Close();
  runtime.Shutdown();
}

template <class T>
static T AO2MOTestValue(std::size_t i) {
  const double x = as<double>(i + 1);
  if constexpr (std::same_as<T, double>) {
    return std::sin(x) / 3.;
  } else {
    return {std::sin(x) / 3., std::cos(2 * x) / 5.};
  }
}

template <AO2MOScalar A, AO2MOScalar C0, AO2MOScalar C1, AO2MOScalar C2,
          AO2MOScalar C3>
static void CheckDenseFourQuarters() {
  using T = std::common_type_t<A, C0, C1, C2, C3>;
  // Poison reused backing so the overwrite path cannot rely on zero scratch.
  alignas(kDefaultAlignment) std::array<std::byte, 65536> backing{};
  std::ranges::fill(backing, std::byte{0xff});
  FixedBufferAllocator arena(backing);
  BudgetAllocator budget(arena.GetAllocator());
  std::array<AOFrame, 4> frames{};
  constexpr std::array<std::size_t, 4> ao_shape{2, 3, 2, 1};
  for (std::size_t i = 0; i < 4; ++i) {
    frames[i] = {{}, AoRepresentation::kSpherical, ao_shape[i]};
    frames[i].identity[0] = as<std::uint8_t>(i + 1);
  }
  std::array<C0, 6> c0{};
  std::array<C1, 9> c1{};
  std::array<C2, 6> c2{};
  std::array<C3, 3> c3{};
  const auto fill = [](auto& values) {
    using V = typename std::remove_reference_t<decltype(values)>::value_type;
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = AO2MOTestValue<V>(i);
    }
  };
  fill(c0);
  fill(c1);
  fill(c2);
  fill(c3);
  const std::array<std::size_t, 3> p{2, 0, 2};
  const std::array<std::size_t, 1> q{1};
  const std::array<std::size_t, 2> r{0, 2}, s{1, 0};
  const NDArray<const C0, 2> v0(c0, {2, 3}, {-3, 1}, 3, true);
  const NDArray<const C1, 2> v1(c1, {3, 3});
  const NDArray<const C2, 2> v2(c2, {2, 3});
  const NDArray<const C3, 2> v3(c3, {1, 3});
  const auto request =
      GeneralAO2MO(AO2MOSelection<C0>{frames[0], {{}, 1}, v0, p},
                   AO2MOSelection<C1>{frames[1], {{}, 1}, v1, q},
                   AO2MOSelection<C2>{frames[2], {{}, 1}, v2, r},
                   AO2MOSelection<C3>{frames[3], {{}, 1}, v3, s});
  EXPECT_THROW(
      AO2MODenseWorkspace<T>(frames, request, budget.GetAllocator(), 1, 3),
      ArrayError);
  EXPECT_EQ(budget.Stats().allocations, 0U);
  EXPECT_THROW(AO2MODenseWorkspace<T>::Query(frames, request, 0), ArrayError);
  AO2MODenseWorkspace<T> work(frames, request, budget.GetAllocator(),
                              1024UZ * 1024, 3);
  std::array<A, 12> source_values{};
  fill(source_values);
  const NDArray<const A, 4> source(source_values, ao_shape, {-6, 2, 1, 1}, 6,
                                   true);
  std::array<T, 12> values{};
  const NDArray<T, 4> output(values, {3, 1, 2, 2}, {4, 4, 2, -1}, 1);
  FillInto(output, T{17});
  const NDArray<T, 4> wrong(values, {3, 2, 1, 2});
  EXPECT_THROW(work.ExecuteInto(source, wrong), ArrayError);
  for (const auto value : values) {
    EXPECT_EQ(value, T{17});
  }
  std::array<A, 12> contiguous_source{};
  std::array<A, 12> conjugate_source{};
  std::array<T, 12> contiguous_result{};
  for (std::size_t i = 0; i < contiguous_source.size(); ++i) {
    contiguous_source[i] = source.Read(source.LinearOffset(i));
    conjugate_source[i] = ArrayConjugate(contiguous_source[i]);
  }
  const NDArray<const A, 4> packed_source(contiguous_source, ao_shape);
  const NDArray<const A, 4> packed_conjugate(conjugate_source, ao_shape,
                                             {6, 2, 1, 1}, 0, true);
  const NDArray<T, 4> packed_output(contiguous_result, {3, 1, 2, 2});
  const auto allocations = budget.Stats().allocations;
  for (int repeat = 0; repeat < 3; ++repeat) {
    const auto target = repeat == 0 ? output : packed_output;
    work.ExecuteInto(repeat == 0   ? source
                     : repeat == 1 ? packed_source
                                   : packed_conjugate,
                     target);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t a = 0; a < 3; ++a) {
      for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t c = 0; c < 2; ++c) {
          T expected{};
          for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {
              for (std::size_t k = 0; k < 2; ++k) {
                expected +=
                    T(ArrayConjugate(v0.Read(v0.Offset(std::array{i, p[a]})))) *
                    T(v1.Read(v1.Offset(std::array{j, q[0]}))) *
                    T(ArrayConjugate(v2.Read(v2.Offset(std::array{k, r[b]})))) *
                    T(v3.Read(v3.Offset(std::array{0UZ, s[c]}))) *
                    T(source.Read(source.Offset(std::array{i, j, k, 0UZ})));
              }
            }
          }
          EXPECT_NEAR(std::abs(target.At({a, 0, b, c}) - expected), 0., 2e-13);
        }
      }
    }
  }
}

TEST(AO2MO, DenseFourQuartersMatchIndependentMixedStridedSum) {
  using C = std::complex<double>;
  CheckDenseFourQuarters<double, double, double, double, double>();
  CheckDenseFourQuarters<C, double, double, double, double>();
  CheckDenseFourQuarters<double, C, C, C, C>();
  CheckDenseFourQuarters<C, C, double, C, double>();
}

#if defined(AUTOQC_TEST_HAS_AUTODIFF)
TEST(AO2MO, PackedKetPullbackAccumulatesBothAOOrientations) {
  const auto check = []<class T>() {
    constexpr std::size_t rows = 2, n = 3, nr = 2, ns = 1;
    constexpr std::array<std::size_t, n * n> pair{0, 1, 3, 1, 2, 4, 3, 4, 5};
    constexpr std::size_t pairs = 6;
    std::array<T, rows * pairs> half{}, bh{};
    std::array<T, n * nr> left{}, bl{};
    std::array<T, n * ns> right{}, br{};
    std::array<T, rows * nr * ns> seed{};
    const auto fill = [](auto& data, std::size_t start) {
      for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = AO2MOTestValue<T>(start + i);
      }
    };
    fill(half, 1);
    fill(left, 8);
    fill(right, 21);
    fill(seed, 32);
    bh.fill(T{1});
    bl.fill(T{2});
    br.fill(T{3});
    auto eh = bh;
    auto el = bl;
    auto er = br;
    const NDArray<const T, 2> h(half, {rows, pairs}, {pairs, -1}, pairs - 1);
    const NDArray<const T, 2> l(left, {n, nr}), r(right, {n, ns});
    const NDArray<const T, 3> g(seed, {rows, nr, ns});
    const NDArray<T, 2> dh(bh, {rows, pairs}), dl(bl, {n, nr}), dr(br, {n, ns});
    const auto plan = AO2MOSymmetricKetVjpWorkspace<T>(n, nr, ns);
    alignas(kDefaultAlignment) std::array<T, 128> scratch{};
    ASSERT_LE(plan.elements, scratch.size());
    const auto before = bh;
    EXPECT_THROW(AO2MOSymmetricKetVjpInto(
                     h, l, r, g, dh, dl, dr,
                     std::span<T>(scratch).first(plan.elements - 1)),
                 ArrayError);
    EXPECT_EQ(bh, before);
    EXPECT_THROW(
        AO2MOSymmetricKetVjpInto(h, l, r, g, dh, dl, dr, std::span<T>(bh)),
        ArrayError);
    for (int repeat = 0; repeat < 2; ++repeat) {
      AO2MOSymmetricKetVjpInto(h, l, r, g, dh, dl, dr, std::span<T>(scratch));
      for (std::size_t b = 0; b < rows; ++b) {
        for (std::size_t s = 0; s < ns; ++s) {
          for (std::size_t p = 0; p < nr; ++p) {
            for (std::size_t i = 0; i < n; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                const auto ij = pair[i * n + j];
                const auto v = h.At({b, ij}), x = g.At({b, p, s});
                eh[b * pairs + ij] +=
                    l.At({i, p}) * x * ArrayConjugate(r.At({j, s}));
                el[i * nr + p] += v * r.At({j, s}) * ArrayConjugate(x);
                er[j * ns + s] += l.At({i, p}) * ArrayConjugate(v) * x;
              }
            }
          }
        }
      }
    }
    const auto same = [](const auto& out, const auto& expected) {
      for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_NEAR(std::abs(out[i] - expected[i]), 0., 1e-12);
      }
    };
    same(bh, eh);
    same(bl, el);
    same(br, er);
  };
  check.template operator()<double>();
  check.template operator()<std::complex<double>>();
}

#if defined(AUTOQC_USE_MD)
TEST(AO2MO, GtoHalfPullbackReturnsAllFourCoefficientDirections) {
  using T = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    constexpr auto spec = Mole::Create()
                              .Atom("H", 0, 0, 0)
                              .Atom("H", 0, 0, 1)
                              .Atom("H", 0, 1, 0)
                              .Basis("sto-3g");
    constexpr auto n = spec.NumAOs(AoRepresentation::kSpherical);
    constexpr std::size_t pairs = 6, rows = 6;
    static_assert(n == 3);
    constexpr std::array<std::size_t, 4> m{3, 2, 2, 1};
    constexpr std::array<std::size_t, 3> columns{0, 1, 2};
    constexpr std::array<std::array<std::size_t, 2>, pairs> ao_pairs{
        {{0, 0}, {1, 0}, {1, 1}, {2, 0}, {2, 1}, {2, 2}}};
    const auto mol = spec.Build();
    const auto allocator = mol.GetAllocator();
    const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
    GtoRequest source{GtoBackend::kMd, GtoOperator::kCoulomb,
                      AoRepresentation::kSpherical};
    source.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan plan(source, mol.View(), GtoSymmetry::kS1, allocator);
    auto local = context.Local();
    std::array<double, n * n * n * n> ao{};
    const NDArray<double, 4> g(ao, {n, n, n, n});
    plan.Into(mol.View(), g.AsDynamic(), allocator, local);
    local.Close();
    std::array<std::array<T, n * m[0]>, 4> coefficients{}, bars{};
    const auto c = [&](std::size_t k) {
      return NDArray<const T, 2>(coefficients[k], {n, m[k]});
    };
    const auto bar = [&](std::size_t k) {
      return NDArray<T, 2>(bars[k], {n, m[k]});
    };
    const auto select = [&](std::size_t k) {
      return AO2MOSelection<T>{
          frame, {{}, k + 1}, c(k), std::span(columns).first(m[k])};
    };
    for (std::size_t k = 0; k < 4; ++k) {
      for (std::size_t i = 0; i < n * m[k]; ++i) {
        coefficients[k][i] = AO2MOTestValue<T>(4 + k * 13 + i);
      }
    }
    const auto request =
        GeneralAO2MO(select(0), select(1), select(2), select(3));
    AO2MOGtoOutcoreWorkspace<T> work(
        context, plan, mol.View(), std::array{request}, allocator, 8UZ << 20,
        {.tile = 2, .ao_panel = 1, .row_tile = 2, .allow_spill = false});
    const auto count = work.Memory().local_rows;
    std::array<T, rows * pairs> half{}, halfbar{};
    const auto resident = std::span<T>(half).first(count * pairs);
    const auto primal = work.ExecuteResident(1, [](auto...) {}, resident);
    EXPECT_TRUE(primal.complete);
    const auto source_calls = work.SourceQuartets();
    {
      // One ket shell pair fits, with two p blocks visiting each pair.
      auto cache = work.PrepareSourceCache(
          allocator, pairs * (sizeof(std::size_t) + sizeof(double)));
      std::array<T, rows * pairs> output{};
      const auto cached_half = std::span(output).first(resident.size());
      for (const auto generation : {5, 6}) {
        EXPECT_TRUE(work.ExecuteResident(
                            generation, [](auto...) {}, cached_half, &cache)
                        .complete);
        EXPECT_TRUE(std::ranges::equal(cached_half, resident));
      }
      EXPECT_EQ(work.SourceQuartets() + (source_calls ? 2 * pairs : 0),
                source_calls);
    }
    const auto seed = [&](std::size_t a, std::size_t r) {
      return AO2MOTestValue<T>(25 + a * m[2] + r);
    };
    std::array<T, rows * m[2]> owner_seed{};
    for (std::size_t i = 0; i < count; ++i) {
      const auto global = (i / 2 * as<std::size_t>(context.Size()) +
                           as<std::size_t>(context.Rank())) *
                              2 +
                          i % 2;
      for (std::size_t r = 0; r < m[2]; ++r) {
        owner_seed[i * m[2] + r] = seed(global, r);
      }
    }
    alignas(kDefaultAlignment) std::array<T, 128> scratch{};
    AO2MOSymmetricKetVjpInto(
        NDArray<const T, 2>(resident, {count, pairs}), c(2), c(3),
        NDArray<const T, 3>(owner_seed, {count, m[2], m[3]}),
        NDArray<T, 2>(halfbar, {count, pairs}), bar(2), bar(3),
        std::span<T>(scratch));
    const auto allocation_count = work.Stats().allocations;
    const auto reverse = work.RelayAdjointInto(
        2,
        [&](std::size_t, std::size_t row, std::size_t first,
            NDArray<T, 2> out) {
          for (std::size_t i = 0; i < out.shape()[0]; ++i) {
            out.At({i, 0}) = halfbar[(row + i) * pairs + first];
          }
        },
        [&](std::size_t first, NDArray<const T, 2> in) {
          std::array<double, pairs> values{};
          const NDArray<double, 2> h(values, {1, pairs});
          work.ReadCoulombPairsInto(first, h);
          const auto [k, l] = ao_pairs.at(first);
          for (std::size_t x = 0; x < pairs; ++x) {
            const auto [i, j] = ao_pairs[x];
            EXPECT_NEAR(values[x], g.At({i, j, k, l}), 1e-12);
          }
          std::array<T, rows> shape_seed{};
          for (std::size_t i = 0; i < rows; ++i) {
            shape_seed[i] = in.At({i, 0});
          }
          AO2MOSymmetricKetVjpInto(
              h.AsConst(), c(0), c(1),
              NDArray<const T, 3>(shape_seed, {1, m[0], m[1]}),
              NDArray<double, 2>{}, bar(0), bar(1), std::span<T>(scratch));
        });
    EXPECT_TRUE(reverse.complete);
    EXPECT_EQ(work.Stats().allocations, allocation_count);
#if defined(AUTOQC_USE_HDF5)
    {
      AO2MOGtoOutcoreWorkspace<T> spill(
          context, plan, mol.View(), std::array{request}, allocator, 8UZ << 20,
          {.tile = 2,
           .ao_panel = 1,
           .row_tile = 2,
           .half_cache_bytes = 0,
           .require_half_cache = true});
      // Rank zero has a tile straddling the residency boundary. Other ranks
      // exercise fully resident and empty owner shards.
      const auto kept = context.Rank() == 0 ? 1UZ : count;
      auto prefix = std::span<T>(half).first(kept * pairs);
      ScratchSession session(
          context, allocator, AUTOQC_TEST_TMP_DIR, "ao2mo-half-adjoint", "half",
          {.scope = StorageScope::kRankLocal, .max_files = 1});
      const auto file = session.Register("half");
      const auto seed_value = [](std::size_t row, std::size_t col) {
        return T(.1 * as<double>(row + 1), -.3 * as<double>(col + 1));
      };
      const auto result = spill.Execute<true>(
          session, file, 3,
          [&](std::size_t row, std::size_t r, std::size_t s,
              NDArray<const T, 3> block, NDArray<T, 2> values) {
            if (r + block.shape()[1] == m[2] && s + block.shape()[2] == m[3]) {
              for (std::size_t i = 0; i < values.shape()[0]; ++i) {
                for (std::size_t j = 0; j < pairs; ++j) {
                  values.At({i, j}) = seed_value(row + i, j);
                }
              }
            }
          },
          nullptr, prefix);
      EXPECT_TRUE(result.complete);
      std::size_t seen = 0;
      const auto check = [&](std::size_t first, NDArray<const T, 2> in) {
        for (std::size_t i = 0; i < rows; ++i) {
          EXPECT_EQ(in.At({i, 0}), seed_value(i, first));
          ++seen;
        }
      };
      EXPECT_ANY_THROW(
          spill.RelayReplacedHalfInto(session, file, 2, 4, prefix, check));
      EXPECT_EQ(seen, 0U);
      EXPECT_EQ(session.Stats().open_files, 0U);
      EXPECT_TRUE(
          spill.RelayReplacedHalfInto(session, file, 3, 4, prefix, check)
              .complete);
      EXPECT_EQ(context.Sum(double(seen)), rows * pairs);
      const auto bytes = 2 * (count - kept) * pairs * sizeof(T);
      EXPECT_EQ(spill.IO().Stats().read_bytes, bytes);
      EXPECT_EQ(spill.IO().Stats().written_bytes, bytes);
      EXPECT_EQ(session.Stats().created_files, 1U);
      session.Remove(file);
      session.Finish(true);
    }
#endif
    const auto direction = [&](std::size_t k, std::size_t i, std::size_t a) {
      return AO2MOTestValue<T>(60 + k * 11 + i * m[k] + a);
    };
    for (std::size_t leg = 0; leg < 4; ++leg) {
      double expected = 0., returned = 0.;
      for (std::size_t a = 0; a < rows; ++a) {
        for (std::size_t r = 0; r < m[2]; ++r) {
          const std::array mo{a / m[1], a % m[1], r, 0UZ};
          for (std::size_t i = 0; i < ao.size(); ++i) {
            const std::array ix{i / (n * n * n), i / (n * n) % n, i / n % n,
                                i % n};
            auto z = std::conj(seed(a, r)) * ao[i];
            for (std::size_t slot = 0; slot < 4; ++slot) {
              const auto v = slot == leg ? direction(slot, ix[slot], mo[slot])
                                         : c(slot).At({ix[slot], mo[slot]});
              z *= slot % 2 == 0 ? std::conj(v) : v;
            }
            expected += std::real(z);
          }
        }
      }
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t a = 0; a < m[leg]; ++a) {
          returned +=
              std::real(std::conj(bar(leg).At({i, a})) * direction(leg, i, a));
        }
      }
      EXPECT_NEAR(context.Sum(returned), expected, 1e-12);
    }
  }
  context.Close();
  runtime.Shutdown();
}
#endif

template <class T>
static T AO2MOOracleConjugate(T value) {
  if constexpr (std::same_as<T, double>) {
    return value;
  } else {
    return std::conj(value);
  }
}

template <AO2MOScalar A, AO2MOScalar T>
static void CheckActiveCoefficientDerivatives() {
  constexpr std::array<std::size_t, 4> shape{2, 3, 2, 2}, widths{3, 2, 2, 1};
  const std::array<std::array<std::size_t, 3>, 4> columns{
      {{2, 0, 2}, {3, 1, 0}, {1, 3, 0}, {2, 0, 0}}};
  std::array<AOFrame, 4> frames{};
  for (std::size_t i = 0; i < 4; ++i) {
    frames[i] = {{}, AoRepresentation::kSpherical, shape[i]};
    frames[i].identity[0] = as<std::uint8_t>(i + 1);
  }
  double max_error = 0, max_duality = 0, max_difference = 0, max_second = 0,
         max_second_difference = 0;
  for (int layout = 0; layout < 5; ++layout) {
    for (unsigned conjugation = 0; conjugation < 32; ++conjugation) {
      std::array<A, 96> ao{}, dao{}, ga{}, expected_ga{};
      std::array<std::array<T, 96>, 4> c{}, dc{}, gc{}, expected_gc{};
      std::array<A, 96> ha{}, expected_ha{};
      std::array<std::array<T, 96>, 4> hc{}, expected_hc{};
      for (std::size_t p = 0; p < 96; ++p) {
        ao[p] = AO2MOTestValue<A>(p + 3);
        dao[p] = AO2MOTestValue<A>(p + 21);
        for (std::size_t i = 0; i < 4; ++i) {
          c[i][p] = AO2MOTestValue<T>(p + 7 * i);
          dc[i][p] = AO2MOTestValue<T>(p + 11 * i + 51);
        }
      }
      std::array<std::ptrdiff_t, 4> strides{12, 4, 2, 1};
      std::size_t origin = 2;
      if (layout == 1) {
        strides = {1, 2, 6, 12};
      }
      if (layout == 2) {
        strides[0] = -12;
        origin = 14;
      }
      if (layout == 3) {
        strides[0] = 0;
      }
      if (layout == 4) {
        strides = {32, 8, 3, 1};
      }
      const NDArray<const A, 4> source(ao, shape, strides, origin,
                                       conjugation & 1U);
      const auto select = [&](std::size_t i) {
        std::array<std::ptrdiff_t, 2> stride{4, 1};
        std::size_t start = 1;
        if (layout == 1) {
          stride = {1, as<std::ptrdiff_t>(shape[i])};
        }
        if (layout == 2) {
          stride[0] = -4;
          start += 4 * (shape[i] - 1);
        }
        if (layout == 3) {
          stride[0] = 0;
        }
        if (layout == 4) {
          stride = {9, 2};
        }
        return AO2MOSelection<T>{frames[i],
                                 {{}, 1},
                                 {c[i],
                                  {shape[i], 4},
                                  stride,
                                  start,
                                  as<bool>(conjugation & (2U << i))},
                                 std::span(columns[i]).first(widths[i])};
      };
      auto request = GeneralAO2MO(select(0), select(1), select(2), select(3));
      const auto selections =
          std::array{select(0), select(1), select(2), select(3)};
      std::array<std::span<const T>, 4> directions{dc[0], dc[1], dc[2], dc[3]};
      std::array<std::span<T>, 4> adjoints{gc[0], gc[1], gc[2], gc[3]};
      std::array<std::span<T>, 4> second{hc[0], hc[1], hc[2], hc[3]};
      std::array<T, 12> value{}, expected{}, tangent{}, expected_tangent{},
          seed{}, dseed{};
      for (std::size_t i = 0; i < seed.size(); ++i) {
        seed[i] = AO2MOTestValue<T>(i + 43);
        dseed[i] = T{.17} * AO2MOTestValue<T>(i + 61);
      }
      const auto saved_seed = seed;
      const auto saved_dseed = dseed;
      // This oracle directly addresses storage and enumerates all eight axes;
      // it does not call production Offset/Read/pack or derivative functions.
      const auto address = [](const auto& view, const auto& indices) {
        auto at = as<std::ptrdiff_t>(view.Origin());
        for (std::size_t i = 0; i < indices.size(); ++i) {
          at += as<std::ptrdiff_t>(indices[i]) * view.strides()[i];
        }
        return as<std::size_t>(at);
      };
      for (std::size_t out = 0; out < 12; ++out) {
        std::array<std::size_t, 4> mo{};
        auto q = out;
        for (std::size_t i = 4; i-- > 0;) {
          mo[i] = q % widths[i];
          q /= widths[i];
        }
        for (std::size_t in = 0; in < 24; ++in) {
          std::array<std::size_t, 4> indices{};
          q = in;
          for (std::size_t i = 4; i-- > 0;) {
            indices[i] = q % shape[i];
            q /= shape[i];
          }
          const auto a_at = address(source, indices);
          T a = T(ao[a_at]), da = T(dao[a_at]);
          if (source.IsConjugated()) {
            a = AO2MOOracleConjugate(a);
            da = AO2MOOracleConjugate(da);
          }
          std::array<T, 4> legs{}, dlegs{};
          std::array<std::size_t, 4> at{};
          for (std::size_t i = 0; i < 4; ++i) {
            at[i] = address(selections[i].coefficients,
                            std::array{indices[i], columns[i][mo[i]]});
            legs[i] = c[i][at[i]];
            dlegs[i] = dc[i][at[i]];
            if ((i % 2 == 0) != selections[i].coefficients.IsConjugated()) {
              legs[i] = AO2MOOracleConjugate(legs[i]);
              dlegs[i] = AO2MOOracleConjugate(dlegs[i]);
            }
          }
          T product{1};
          for (const auto x : legs) {
            product *= x;
          }
          expected[out] += a * product;
          expected_tangent[out] += da * product;
          T dproduct{};
          for (std::size_t i = 0; i < 4; ++i) {
            auto term = dlegs[i];
            for (std::size_t j = 0; j < 4; ++j) {
              if (i != j) {
                term *= legs[j];
              }
            }
            dproduct += term;
          }
          auto ah = dseed[out] * AO2MOOracleConjugate(product) +
                    seed[out] * AO2MOOracleConjugate(dproduct);
          if (source.IsConjugated()) {
            ah = AO2MOOracleConjugate(ah);
          }
          if constexpr (std::same_as<A, T>) {
            expected_ha[a_at] += ah;
          } else {
            expected_ha[a_at] += std::real(ah);
          }
          auto ag = seed[out] * AO2MOOracleConjugate(product);
          if (source.IsConjugated()) {
            ag = AO2MOOracleConjugate(ag);
          }
          if constexpr (std::same_as<A, T>) {
            expected_ga[a_at] += ag;
          } else {
            expected_ga[a_at] += std::real(ag);
          }
          for (std::size_t i = 0; i < 4; ++i) {
            auto partial = a;
            for (std::size_t j = 0; j < 4; ++j) {
              if (i != j) {
                partial *= legs[j];
              }
            }
            expected_tangent[out] += partial * dlegs[i];
            auto dpartial = da;
            for (std::size_t j = 0; j < 4; ++j) {
              if (i != j) {
                dpartial *= legs[j];
              }
            }
            for (std::size_t j = 0; j < 4; ++j) {
              if (i == j) {
                continue;
              }
              auto term = a * dlegs[j];
              for (std::size_t k = 0; k < 4; ++k) {
                if (k != i && k != j) {
                  term *= legs[k];
                }
              }
              dpartial += term;
            }
            auto h = dseed[out] * AO2MOOracleConjugate(partial) +
                     seed[out] * AO2MOOracleConjugate(dpartial);
            if ((i % 2 == 0) != selections[i].coefficients.IsConjugated()) {
              h = AO2MOOracleConjugate(h);
            }
            expected_hc[i][at[i]] += h;
            auto g = seed[out] * AO2MOOracleConjugate(partial);
            if ((i % 2 == 0) != selections[i].coefficients.IsConjugated()) {
              g = AO2MOOracleConjugate(g);
            }
            expected_gc[i][at[i]] += g;
          }
        }
      }
      const auto saved_ao = ao, saved_dao = dao;
      const auto saved_c = c, saved_dc = dc;
      BudgetAllocator budget(SystemAllocator(), 1 << 20);
      AO2MODenseWorkspace<T> primal(frames, request, budget.GetAllocator(),
                                    1 << 20, 3);
      primal.ExecuteInto(source, request, NDArray<T, 4>(value, widths));
      std::array<T, 2048> scratch{};
      const auto j = AO2MOJvpWorkspaceElements(source, frames, request);
      const auto v = AO2MOVjpWorkspaceElements(source, frames, request);
      const auto hessian =
          AO2MOVjpJvpWorkspaceElements(source, frames, request);
      ASSERT_LT(std::max({j, v, hessian}), scratch.size());
      const auto allocations = budget.Stats().allocations;
      scratch[j] = T{19};
      AO2MOJvpInto<A, T>(source, frames, request, dao, directions, tangent,
                         std::span(scratch).first(j));
      EXPECT_EQ(scratch[j], T{19});
      for (std::size_t i = 0; i < 12; ++i) {
        max_error = std::max({max_error, std::abs(value[i] - expected[i]),
                              std::abs(tangent[i] - expected_tangent[i])});
      }
      ga.fill(A{.07});
      for (auto& g : gc) {
        g.fill(T{-.03});
      }
      scratch[v] = T{23};
      AO2MOVjpInto<A, T>(source, frames, request, seed, ga, adjoints,
                         std::span(scratch).first(v));
      EXPECT_EQ(scratch[v], T{23});
      ha.fill(A{.05});
      for (auto& g : hc) {
        g.fill(T{-.02});
      }
      scratch[hessian] = T{29};
      for (int repetition = 1; repetition <= 2; ++repetition) {
        AO2MOVjpJvpInto<A, T>(source, frames, request, dao, directions, seed,
                              dseed, ha, second,
                              std::span(scratch).first(hessian));
        EXPECT_EQ(scratch[hessian], T{29});
        for (std::size_t p = 0; p < 96; ++p) {
          max_second = std::max(
              max_second, std::abs(ha[p] - A{.05} -
                                   as<double>(repetition) * expected_ha[p]));
          for (std::size_t i = 0; i < 4; ++i) {
            max_second = std::max(max_second, std::abs(hc[i][p] + T{.02} -
                                                       as<double>(repetition) *
                                                           expected_hc[i][p]));
          }
        }
      }
      const auto old_ha = ha;
      const auto old_hc = hc;
      EXPECT_THROW((AO2MOVjpJvpInto<A, T>(
                       source, frames, request, dao, directions, seed, dseed,
                       ha, second, std::span(scratch).first(hessian - 1))),
                   ArrayError);
      EXPECT_EQ(ha, old_ha);
      EXPECT_EQ(hc, old_hc);
      T dual{};
      for (std::size_t i = 0; i < 12; ++i) {
        dual += AO2MOOracleConjugate(seed[i]) * tangent[i];
      }
      double pullback = 0;
      for (std::size_t p = 0; p < 96; ++p) {
        max_error =
            std::max(max_error, std::abs(ga[p] - A{.07} - expected_ga[p]));
        pullback += std::real(T(AO2MOOracleConjugate(ga[p] - A{.07}) * dao[p]));
        for (std::size_t i = 0; i < 4; ++i) {
          max_error = std::max(max_error,
                               std::abs(gc[i][p] + T{.03} - expected_gc[i][p]));
          pullback +=
              std::real(AO2MOOracleConjugate(gc[i][p] + T{.03}) * dc[i][p]);
        }
      }
      max_duality = std::max(max_duality, std::abs(std::real(dual) - pullback) /
                                              (1 + std::abs(std::real(dual)) +
                                               std::abs(pullback)));
      AO2MOVjpInto<A, T>(source, frames, request, seed, ga, adjoints,
                         std::span(scratch).first(v));
      for (std::size_t p = 0; p < 96; ++p) {
        max_error = std::max(max_error,
                             std::abs(ga[p] - A{.07} - A{2} * expected_ga[p]));
        for (std::size_t i = 0; i < 4; ++i) {
          max_error = std::max(max_error, std::abs(gc[i][p] + T{.03} -
                                                   T{2} * expected_gc[i][p]));
        }
      }
      EXPECT_EQ(seed, saved_seed);
      EXPECT_EQ(dseed, saved_dseed);
      EXPECT_EQ(ao, saved_ao);
      EXPECT_EQ(c, saved_c);
      EXPECT_EQ(dao, saved_dao);
      EXPECT_EQ(dc, saved_dc);
      EXPECT_EQ(budget.Stats().allocations, allocations);
      if (layout == 0 && conjugation == 0) {
        double best = 1, second_best = 1;
        for (const auto h : {1e-3, 1e-4, 1e-5, 1e-6}) {
          std::array<std::array<T, 12>, 2> shifted{};
          std::array<std::array<A, 96>, 2> shifted_ga{};
          std::array<std::array<std::array<T, 96>, 4>, 2> shifted_gc{};
          for (int side = 0; side < 2; ++side) {
            const auto step = side == 0 ? h : -h;
            for (std::size_t p = 0; p < 96; ++p) {
              ao[p] = saved_ao[p] + step * dao[p];
              for (std::size_t i = 0; i < 4; ++i) {
                c[i][p] = saved_c[i][p] + step * dc[i][p];
              }
            }
            std::apply([](auto&... slot) { (++slot.version.revision, ...); },
                       request.coefficients);
            primal.ExecuteInto(source, request,
                               NDArray<T, 4>(shifted[side], widths));
            auto shifted_seed = seed;
            for (std::size_t i = 0; i < seed.size(); ++i) {
              shifted_seed[i] += step * dseed[i];
            }
            const std::array<std::span<T>, 4> bars{
                shifted_gc[side][0], shifted_gc[side][1], shifted_gc[side][2],
                shifted_gc[side][3]};
            AO2MOVjpInto<A, T>(source, frames, request, shifted_seed,
                               shifted_ga[side], bars,
                               std::span(scratch).first(v));
          }
          double error = 0, scale = 1;
          for (std::size_t i = 0; i < 12; ++i) {
            error = std::max(
                error, std::abs((shifted[0][i] - shifted[1][i]) / (2 * h) -
                                tangent[i]));
            scale = std::max(scale, std::abs(tangent[i]));
          }
          best = std::min(best, error / scale);
          double second_error = 0, second_scale = 1;
          for (std::size_t p = 0; p < 96; ++p) {
            second_error = std::max(
                second_error,
                std::abs((shifted_ga[0][p] - shifted_ga[1][p]) / (2 * h) -
                         expected_ha[p]));
            second_scale = std::max(second_scale, std::abs(expected_ha[p]));
            for (std::size_t i = 0; i < 4; ++i) {
              second_error = std::max(
                  second_error,
                  std::abs((shifted_gc[0][i][p] - shifted_gc[1][i][p]) /
                               (2 * h) -
                           expected_hc[i][p]));
              second_scale =
                  std::max(second_scale, std::abs(expected_hc[i][p]));
            }
          }
          second_best = std::min(second_best, second_error / second_scale);
        }
        max_difference = std::max(max_difference, best);
        max_second_difference = std::max(max_second_difference, second_best);
      }
    }
  }
  msg::println(
      "AO2MO AD complex_source={} complex_C={} max_abs={:.6e} "
      "duality_normalized={:.6e} finite_difference_best={:.6e} "
      "directional_vjp_abs={:.6e} directional_vjp_fd={:.6e}",
      !std::same_as<A, double>, !std::same_as<T, double>, max_error,
      max_duality, max_difference, max_second, max_second_difference);
  EXPECT_LT(max_error, 1e-12);
  EXPECT_LT(max_duality, 1e-10);
  EXPECT_LT(max_difference, 1e-11);
  EXPECT_LT(max_second, 1e-12);
  EXPECT_LT(max_second_difference, 1e-11);
}

TEST(AO2MO, ActiveCoefficientsMatchIndependentFullStorageDerivatives) {
  CheckActiveCoefficientDerivatives<double, double>();
  CheckActiveCoefficientDerivatives<double, std::complex<double>>();
  CheckActiveCoefficientDerivatives<std::complex<double>,
                                    std::complex<double>>();
}

TEST(AO2MO, ActiveCoefficientsPreflightRefreshCoalescingAndWorkers) {
  using T = std::complex<double>;
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  const std::array frames{frame, frame, frame, frame};
  std::array<T, 16> ao{}, dao{}, ga{}, tangent{}, seed{}, output{};
  std::array<T, 4> c{}, dc{}, common{};
  ao.fill(T{1});
  c.fill(T{1});
  seed.fill(T{.2, .1});
  dc.fill(T{.1, -.03});
  const NDArray<const T, 4> source(ao, {2, 2, 2, 2});
  const std::array<std::size_t, 2> columns{0, 1};
  const AO2MOSelection<T> selection{frame, {{}, 1}, {c, {2, 2}}, columns};
  auto request = GeneralAO2MO(selection, selection, selection, selection);
  std::array<std::span<const T>, 4> directions{dc, dc, dc, dc};
  std::array<std::array<T, 4>, 4> gradients{};
  std::array<std::span<T>, 4> adjoints{gradients[0], gradients[1], gradients[2],
                                       gradients[3]};
  std::array<T, 2048> workspace{};
  const auto j = AO2MOJvpWorkspaceElements(source, frames, request);
  const auto v = AO2MOVjpWorkspaceElements(source, frames, request);
  BudgetAllocator budget(SystemAllocator(), 1 << 20);
  AO2MODenseWorkspace<T> primal(frames, request, budget.GetAllocator(),
                                1 << 20);
  c[0] = T{2};
  primal.ExecuteInto(source, NDArray<T, 4>(output, {2, 2, 2, 2}));
  EXPECT_NEAR(std::abs(output[0] - T{16}), 0, 1e-12);
  std::apply([](auto&... slot) { (++slot.version.revision, ...); },
             request.coefficients);
  primal.ExecuteInto(source, request, NDArray<T, 4>(output, {2, 2, 2, 2}));
  EXPECT_NEAR(std::abs(output[0] - T{81}), 0, 1e-12);
  AO2MOJvpInto<T, T>(source, frames, request, dao, directions, tangent,
                     std::span(workspace).first(j));
  AO2MOVjpInto<T, T>(source, frames, request, seed, ga, adjoints,
                     std::span(workspace).first(v));
  std::array<std::span<T>, 4> coalesced{common, common, common, common};
  AO2MOVjpInto<T, T>(source, frames, request, seed, ga, coalesced,
                     std::span(workspace).first(v));
  for (std::size_t p = 0; p < 4; ++p) {
    EXPECT_NEAR(std::abs(common[p] - gradients[0][p] - gradients[1][p] -
                         gradients[2][p] - gradients[3][p]),
                0, 1e-12);
  }
  common.fill(T{});
  AO2MOVjpInto<T, T>(source, frames, request, seed, {}, coalesced,
                     std::span(workspace).first(v));
  for (std::size_t p = 0; p < 4; ++p) {
    EXPECT_NEAR(std::abs(common[p] - gradients[0][p] - gradients[1][p] -
                         gradients[2][p] - gradients[3][p]),
                0, 1e-12);
  }
  std::array<T, 16> fixed_ao{};
  AO2MOJvpInto<T, T>(source, frames, request, {}, directions, fixed_ao,
                     std::span(workspace).first(j));
  EXPECT_EQ(fixed_ao, tangent);
  const auto saved_ga = ga;
  const auto saved_common = common;
  EXPECT_THROW((AO2MOVjpInto<T, T>(source, frames, request, seed, ga, coalesced,
                                   std::span(workspace).first(v - 1))),
               ArrayError);
  EXPECT_EQ(ga, saved_ga);
  EXPECT_EQ(common, saved_common);
  std::array<T, 5> overlapping{};
  auto partial = coalesced;
  partial[0] = std::span(overlapping).first(4);
  partial[1] = std::span(overlapping).subspan(1);
  EXPECT_THROW((AO2MOVjpInto<T, T>(source, frames, request, seed, ga, partial,
                                   std::span(workspace).first(v))),
               ArrayError);
  EXPECT_EQ(ga, saved_ga);
  EXPECT_EQ(overlapping, (std::array<T, 5>{}));
  EXPECT_THROW((AO2MOJvpInto<T, T>(source, frames, request, dao, directions,
                                   std::span(workspace).first(16),
                                   std::span(workspace).first(j))),
               ArrayError);
  EXPECT_THROW(
      (AO2MOJvpInto<T, T>(source, frames, request, dao, directions, tangent,
                          std::span(workspace).first(j), nullptr)),
      ArrayError);
  auto empty_frames = frames;
  empty_frames[0].dimension = 0;
  const NDArray<const T, 4> empty_ao(ao, {0, 2, 2, 2});
  auto wrong = request;
  auto& first = std::get<0>(wrong.coefficients);
  first.frame = empty_frames[0];
  first.coefficients = NDArray<const T, 2>(c, {0, 2});
  EXPECT_EQ(AO2MOJvpWorkspaceElements(empty_ao, empty_frames, wrong), 0U);
  EXPECT_EQ(AO2MOVjpWorkspaceElements(empty_ao, empty_frames, wrong), 0U);
  fixed_ao.fill(T{13});
  AO2MOJvpInto<T, T>(empty_ao, empty_frames, wrong, {}, directions, fixed_ao,
                     {});
  for (const auto value : fixed_ao) {
    EXPECT_EQ(value, T{});
  }
  AO2MOVjpInto<T, T>(empty_ao, empty_frames, wrong, seed, ga, coalesced, {});
  EXPECT_EQ(ga, saved_ga);
  EXPECT_EQ(common, saved_common);
  EXPECT_THROW((AO2MOVjpInto<T, T>(source, frames, request, seed, ao, coalesced,
                                   std::span(workspace).first(v))),
               ArrayError);
  EXPECT_THROW((AO2MOJvpInto<T, T>(source, frames, request, dao, directions,
                                   tangent, tangent)),
               ArrayError);
  wrong = request;
  std::get<0>(wrong.coefficients).frame.identity[0] = 1;
  output.fill(T{29});
  EXPECT_THROW(
      primal.ExecuteInto(source, wrong, NDArray<T, 4>(output, {2, 2, 2, 2})),
      ArrayError);
  EXPECT_EQ(output[0], T{29});
  EXPECT_THROW(AO2MOJvpWorkspaceElements(source, frames, wrong), ArrayError);
  wrong = request;
  std::get<0>(wrong.coefficients).version.revision = 0;
  EXPECT_THROW(AO2MOVjpWorkspaceElements(source, frames, wrong), ArrayError);
  const std::array<std::size_t, 1> bad_columns{2};
  wrong = request;
  std::get<3>(wrong.coefficients).columns = bad_columns;
  EXPECT_THROW(AO2MOVjpWorkspaceElements(source, frames, wrong), ArrayError);
  c[0] = T{std::numeric_limits<double>::quiet_NaN()};
  EXPECT_THROW(
      primal.ExecuteInto(source, request, NDArray<T, 4>(output, {2, 2, 2, 2})),
      ArrayError);
  EXPECT_EQ(output[0], T{29});
  c[0] = T{2};
  wrong = request;
  std::get<0>(wrong.coefficients).columns = {};
  EXPECT_EQ(AO2MOJvpWorkspaceElements(source, frames, wrong), 0U);
  AO2MOJvpInto<T, T>(source, frames, wrong, dao, directions, {}, {});
  AO2MOVjpInto<T, T>(source, frames, wrong, {}, ga, coalesced, {});
  EXPECT_EQ(ga, saved_ga);
  EXPECT_EQ(common, saved_common);
  const auto h = AO2MOVjpJvpWorkspaceElements(source, frames, request);
  std::array<std::array<T, 4>, 4> hbars{};
  std::array<std::span<T>, 4> hadjoints{hbars[0], hbars[1], hbars[2], hbars[3]};
  std::array<T, 4> hcommon{};
  std::array<T, 16> hsource{}, hsource_common{};
  const std::array<std::span<T>, 4> hcoalesced{hcommon, hcommon, hcommon,
                                               hcommon};
  AO2MOVjpJvpInto<T, T>(source, frames, request, dao, directions, seed, tangent,
                        hsource, hadjoints, std::span(workspace).first(h));
  AO2MOVjpJvpInto<T, T>(source, frames, request, dao, directions, seed, tangent,
                        hsource_common, hcoalesced,
                        std::span(workspace).first(h));
  EXPECT_EQ(hsource, hsource_common);
  for (std::size_t p = 0; p < hcommon.size(); ++p) {
    EXPECT_LT(std::abs(hcommon[p] - hbars[0][p] - hbars[1][p] - hbars[2][p] -
                       hbars[3][p]),
              1e-12);
  }
  const auto saved_hsource = hsource;
  const auto saved_hcommon = hcommon;
  EXPECT_THROW((AO2MOVjpJvpInto<T, T>(source, frames, request, dao, directions,
                                      seed, tangent, hsource, hcoalesced,
                                      std::span(workspace).first(h - 1))),
               ArrayError);
  EXPECT_THROW((AO2MOVjpJvpInto<T, T>(source, frames, request, dao, directions,
                                      seed, tangent, hsource, partial,
                                      std::span(workspace).first(h))),
               ArrayError);
  EXPECT_THROW((AO2MOVjpJvpInto<T, T>(source, frames, request, dao, directions,
                                      seed, tangent, hsource, hcoalesced,
                                      std::span(workspace).first(h), nullptr)),
               ArrayError);
  EXPECT_THROW(
      (AO2MOVjpJvpInto<T, T>(source, frames, request, dao, directions, seed,
                             tangent, hsource, hcoalesced, std::span(tangent))),
      ArrayError);
  EXPECT_EQ(hsource, saved_hsource);
  EXPECT_EQ(hcommon, saved_hcommon);
  EXPECT_EQ(AO2MOVjpJvpWorkspaceElements(empty_ao, empty_frames,
                                         [&] {
                                           auto r = request;
                                           auto& q =
                                               std::get<0>(r.coefficients);
                                           q.frame = empty_frames[0];
                                           q.coefficients = {c, {0, 2}};
                                           return r;
                                         }()),
            0U);
  EXPECT_EQ(AO2MOVjpJvpWorkspaceElements(source, frames, wrong), 0U);
  AO2MOVjpJvpInto<T, T>(source, frames, wrong, {}, directions, {}, {}, hsource,
                        hcoalesced, {});
  EXPECT_EQ(hsource, saved_hsource);
  EXPECT_EQ(hcommon, saved_hcommon);
  std::array<std::array<T, 4>, 2> concurrent_h{};
  std::array<std::array<T, 16>, 2> concurrent{};
#if defined(_OPENMP)
#pragma omp parallel for num_threads(2)
#endif
  for (int worker = 0; worker < 2; ++worker) {
    std::array<T, 2048> private_workspace{};
    AO2MOJvpInto<T, T>(source, frames, request, dao, directions,
                       concurrent[worker],
                       std::span(private_workspace).first(j));
    const std::array<std::span<T>, 4> worker_bars{
        concurrent_h[worker], concurrent_h[worker], concurrent_h[worker],
        concurrent_h[worker]};
    AO2MOVjpJvpInto<T, T>(source, frames, request, dao, directions, seed,
                          tangent, {}, worker_bars,
                          std::span(private_workspace).first(h));
  }
  EXPECT_EQ(concurrent_h[0], saved_hcommon);
  EXPECT_EQ(concurrent_h[1], saved_hcommon);
  for (const auto& result : concurrent) {
    EXPECT_EQ(result, tangent);
  }
}

template <AO2MOScalar T>
static void CheckScalarSpinStorageDerivatives() {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  const std::array frames{frame, frame, frame, frame};
  constexpr std::array<std::size_t, 4> shape{2, 1, 2, 1};
  const std::array<std::size_t, 2> pair{2, 0};
  const std::array<std::size_t, 1> single{1};
  std::array<double, 16> ao{}, dao{}, ga{}, expected_ga{}, ha{}, expected_ha{};
  std::array<std::array<T, 16>, 4> c{}, dc{}, gc{}, expected_gc{}, hc{},
      expected_hc{};
  std::array<T, 4> expected{}, expected_tangent{}, tangent{}, seed{}, dseed{};
  std::array<T, 8> values{};
  const std::array<std::size_t, 4> addresses{2, 1, 6, 5};
  for (std::size_t p = 0; p < 16; ++p) {
    const auto mu = p / 8, nu = (p / 4) % 2;
    const auto rho = (p / 2) % 2, lambda = p % 2;
    ao[p] = as<double>((mu + nu + 1) * (rho + lambda + 1)) / 9;
    dao[p] = std::sin(as<double>(p + 1)) / 11;
    for (std::size_t leg = 0; leg < 4; ++leg) {
      c[leg][p] = AO2MOTestValue<T>(p + 7 * leg);
      dc[leg][p] = AO2MOTestValue<T>(p + 11 * leg + 31);
    }
  }
  for (std::size_t p = 0; p < 4; ++p) {
    seed[p] = AO2MOTestValue<T>(p + 17);
    dseed[p] = T{.13} * AO2MOTestValue<T>(p + 37);
  }
  const auto select = [&](std::size_t leg, std::size_t spin) {
    AO2MODataVersion version{{}, 1};
    version.identity[0] = as<std::uint8_t>(leg + 1);
    return AO2MOSelection<T>{
        frame,
        version,
        {c[leg], {2, 3}, {-3, 1}, 11 - spin * 6, leg % 2 == 1},
        leg % 2 ? std::span<const std::size_t>(single)
                : std::span<const std::size_t>(pair),
        spin};
  };
  const auto component = [&](std::size_t spin) {
    return GeneralAO2MO(select(0, spin), select(1, spin), select(2, spin),
                        select(3, spin));
  };
  const std::array components{component(0), component(1)};
  const NDArray<const double, 4> source(ao, {2, 2, 2, 2});
  const NDArray<T, 4> output(values, shape, {4, 4, -1, 1}, 2);
  // Direct eight-axis/spin sum. Raw addresses are independent of production
  // channel splitting, NDArray indexing and selection pullbacks.
  for (std::size_t out = 0; out < 4; ++out) {
    const std::array<std::size_t, 4> column{pair[out / 2], 1, pair[out % 2], 1};
    for (std::size_t in = 0; in < 16; ++in) {
      const std::array<std::size_t, 4> index{in / 8, (in / 4) % 2, (in / 2) % 2,
                                             in % 2};
      for (std::size_t sigma = 0; sigma < 2; ++sigma) {
        for (std::size_t tau = 0; tau < 2; ++tau) {
          std::array<std::size_t, 4> at{};
          std::array<T, 4> leg{}, direction{};
          for (std::size_t k = 0; k < 4; ++k) {
            at[k] = 11 - 6 * (k < 2 ? sigma : tau) - 3 * index[k] + column[k];
            leg[k] = c[k][at[k]];
            direction[k] = dc[k][at[k]];
            if (k % 2 == 0) {
              leg[k] = AO2MOOracleConjugate(leg[k]);
              direction[k] = AO2MOOracleConjugate(direction[k]);
            }
            if (k % 2 == 1) {
              leg[k] = AO2MOOracleConjugate(leg[k]);
              direction[k] = AO2MOOracleConjugate(direction[k]);
            }
          }
          const auto product = leg[0] * leg[1] * leg[2] * leg[3];
          T dproduct{};
          for (std::size_t k = 0; k < 4; ++k) {
            auto term = direction[k];
            for (std::size_t j = 0; j < 4; ++j) {
              if (k != j) {
                term *= leg[j];
              }
            }
            dproduct += term;
          }
          expected_ha[in] +=
              std::real(dseed[out] * AO2MOOracleConjugate(product) +
                        seed[out] * AO2MOOracleConjugate(dproduct));
          expected[out] += ao[in] * product;
          expected_tangent[out] += dao[in] * product;
          expected_ga[in] +=
              std::real(seed[out] * AO2MOOracleConjugate(product));
          for (std::size_t k = 0; k < 4; ++k) {
            T partial{ao[in]};
            for (std::size_t other = 0; other < 4; ++other) {
              if (other != k) {
                partial *= leg[other];
              }
            }
            expected_tangent[out] += partial * direction[k];
            T dpartial{dao[in]};
            for (std::size_t j = 0; j < 4; ++j) {
              if (j != k) {
                dpartial *= leg[j];
              }
            }
            for (std::size_t j = 0; j < 4; ++j) {
              if (j == k) {
                continue;
              }
              auto term = T{ao[in]} * direction[j];
              for (std::size_t l = 0; l < 4; ++l) {
                if (l != j && l != k) {
                  term *= leg[l];
                }
              }
              dpartial += term;
            }
            expected_hc[k][at[k]] += AO2MOOracleConjugate(
                dseed[out] * AO2MOOracleConjugate(partial) +
                seed[out] * AO2MOOracleConjugate(dpartial));
            // Even slots have transform conjugation; odd slots have view
            // conjugation. This fixture therefore conjugates every pullback.
            expected_gc[k][at[k]] +=
                AO2MOOracleConjugate(seed[out] * AO2MOOracleConjugate(partial));
          }
        }
      }
    }
  }
  BudgetAllocator budget(SystemAllocator(), 1 << 20);
  AO2MODenseWorkspace<T> work(frames, components[0], budget.GetAllocator(),
                              1 << 20, 3);
  std::array<T, 4> panel{};
  work.ExecuteInto(source, components, output, panel);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(std::abs(values[addresses[i]] - expected[i]), 0, 1e-12);
  }
  const std::array<std::span<const T>, 4> direction{dc[0], dc[1], dc[2], dc[3]};
  const std::array directions{direction, direction};
  const std::array<std::span<T>, 4> gradient{gc[0], gc[1], gc[2], gc[3]};
  const std::array gradients{gradient, gradient};
  const std::array<std::span<T>, 4> second{hc[0], hc[1], hc[2], hc[3]};
  const std::array seconds{second, second};
  const auto j = AO2MOJvpWorkspaceElements(source, frame, components);
  const auto v = AO2MOVjpWorkspaceElements(source, frame, components);
  const auto h = AO2MOVjpJvpWorkspaceElements(source, frame, components);
  std::array<T, 2048> scratch{};
  ASSERT_LT(std::max({j, v, h}), scratch.size());
  const auto allocations = budget.Stats().allocations;
  AO2MOJvpInto<T>(source, frame, components, dao, directions, tangent,
                  std::span(scratch).first(j));
  double maximum = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    maximum = std::max(maximum, std::abs(tangent[i] - expected_tangent[i]));
  }
  const auto original_seed = seed, original_dseed = dseed;
  double max_second = 0;
  ga.fill(.03);
  for (auto& g : gc) {
    g.fill(T{-.04});
  }
  for (int repetition = 1; repetition <= 2; ++repetition) {
    AO2MOVjpInto<T>(source, frame, components, seed, ga, gradients,
                    std::span(scratch).first(v));
    for (std::size_t i = 0; i < 16; ++i) {
      maximum = std::max(maximum,
                         std::abs(ga[i] - .03 - repetition * expected_ga[i]));
      for (std::size_t leg = 0; leg < 4; ++leg) {
        maximum = std::max(
            maximum, std::abs(gc[leg][i] + T{.04} -
                              as<double>(repetition) * expected_gc[leg][i]));
      }
    }
  }
  for (int repeat = 1; repeat <= 2; ++repeat) {
    AO2MOVjpJvpInto<T>(source, frame, components, dao, directions, seed, dseed,
                       ha, seconds, std::span(scratch).first(h));
    for (std::size_t i = 0; i < 16; ++i) {
      max_second =
          std::max(max_second, std::abs(ha[i] - repeat * expected_ha[i]));
      for (std::size_t leg = 0; leg < 4; ++leg) {
        max_second = std::max(
            max_second,
            std::abs(hc[leg][i] - as<double>(repeat) * expected_hc[leg][i]));
      }
    }
  }
  EXPECT_LT(max_second, 1e-12);
  EXPECT_EQ(dseed, original_dseed);
  const auto saved_ha = ha;
  const auto saved_hc = hc;
  EXPECT_THROW(
      (AO2MOVjpJvpInto<T>(source, frame, components, dao, directions, seed,
                          dseed, ha, seconds, std::span(scratch).first(h - 1))),
      ArrayError);
  EXPECT_EQ(ha, saved_ha);
  EXPECT_EQ(hc, saved_hc);
  EXPECT_LT(maximum, 1e-12);
  EXPECT_EQ(seed, original_seed);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  auto wrong = components;
  std::get<3>(wrong[1].coefficients).version.revision = 2;
  values.fill(T{19});
  tangent.fill(T{19});
  EXPECT_THROW(work.ExecuteInto(source, wrong, output, panel), ArrayError);
  EXPECT_EQ(values, (std::array<T, 8>{T{19}, T{19}, T{19}, T{19}, T{19}, T{19},
                                      T{19}, T{19}}));
  EXPECT_THROW(AO2MOJvpWorkspaceElements(source, frame, wrong), ArrayError);
  EXPECT_THROW(AO2MOVjpJvpWorkspaceElements(source, frame, wrong), ArrayError);
  wrong = components;
  std::get<0>(wrong[1].coefficients).version.identity[0] = 9;
  EXPECT_THROW(AO2MOVjpWorkspaceElements(source, frame, wrong), ArrayError);
  wrong = components;
  std::get<2>(wrong[1].coefficients).channel = 0;
  EXPECT_THROW(AO2MOVjpWorkspaceElements(source, frame, wrong), ArrayError);
  const std::array<std::size_t, 2> reversed{0, 2};
  wrong = components;
  std::get<0>(wrong[1].coefficients).columns = reversed;
  EXPECT_THROW(AO2MOJvpWorkspaceElements(source, frame, wrong), ArrayError);
  const auto saved_gc = gc;
  const auto saved_ga = ga;
  EXPECT_THROW((AO2MOVjpInto<T>(source, frame, components, seed, ga, gradients,
                                std::span(scratch).first(v - 1))),
               ArrayError);
  EXPECT_EQ(gc, saved_gc);
  EXPECT_EQ(ga, saved_ga);
  const auto saved_c = c[3][6];
  c[3][6] = T{std::numeric_limits<double>::quiet_NaN()};
  EXPECT_THROW((AO2MOJvpInto<T>(source, frame, components, dao, directions,
                                tangent, std::span(scratch).first(j))),
               ArrayError);
  EXPECT_EQ(tangent, (std::array<T, 4>{T{19}, T{19}, T{19}, T{19}}));
  EXPECT_THROW((AO2MOVjpInto<T>(source, frame, components, seed, ga, gradients,
                                std::span(scratch).first(v))),
               ArrayError);
  EXPECT_EQ(gc, saved_gc);
  EXPECT_EQ(ga, saved_ga);
  EXPECT_THROW(work.ExecuteInto(source, components, output, panel), ArrayError);
  EXPECT_THROW(
      (AO2MOVjpJvpInto<T>(source, frame, components, dao, directions, seed,
                          dseed, ha, seconds, std::span(scratch).first(h))),
      ArrayError);
  EXPECT_EQ(ha, saved_ha);
  EXPECT_EQ(hc, saved_hc);
  c[3][6] = saved_c;
  std::array<std::array<T, 4>, 2> concurrent{};
#if defined(_OPENMP)
#pragma omp parallel for num_threads(2)
#endif
  for (int worker = 0; worker < 2; ++worker) {
    std::array<T, 2048> private_scratch{};
    AO2MOJvpInto<T>(source, frame, components, dao, directions,
                    concurrent[worker], std::span(private_scratch).first(j));
  }
  EXPECT_EQ(concurrent[0], concurrent[1]);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(std::abs(concurrent[0][i] - expected_tangent[i]), 0, 1e-12);
  }
  EXPECT_THROW((AO2MOJvpInto<T>(source, frame, components, dao, directions,
                                std::span(scratch).first(4),
                                std::span(scratch).first(j))),
               ArrayError);
  auto empty = components;
  std::get<0>(empty[0].coefficients).columns = {};
  std::get<0>(empty[1].coefficients).columns = {};
  EXPECT_EQ(AO2MOJvpWorkspaceElements(source, frame, empty), 0U);
  EXPECT_EQ(AO2MOVjpWorkspaceElements(source, frame, empty), 0U);
  AO2MOJvpInto<T>(source, frame, empty, {}, directions, {}, {});
  AO2MOVjpInto<T>(source, frame, empty, {}, ga, gradients, {});
  EXPECT_EQ(AO2MOVjpJvpWorkspaceElements(source, frame, empty), 0U);
  AO2MOVjpJvpInto<T>(source, frame, empty, {}, directions, {}, {}, ha, seconds,
                     {});
  EXPECT_EQ(ha, saved_ha);
  EXPECT_EQ(hc, saved_hc);
  EXPECT_EQ(gc, saved_gc);
  EXPECT_EQ(ga, saved_ga);
  auto zero_frame = frame;
  zero_frame.dimension = 0;
  const auto zero_component = [&](std::size_t spin) {
    auto request = components[spin];
    std::apply(
        [&](auto&... slot) {
          ((slot.frame = zero_frame, slot.coefficients = NDArray<const T, 2>(
                                         slot.coefficients.Storage(), {0, 3})),
           ...);
        },
        request.coefficients);
    return request;
  };
  const std::array zero_components{zero_component(0), zero_component(1)};
  const NDArray<const double, 4> zero_source(ao, {0, 0, 0, 0});
  EXPECT_EQ(AO2MOJvpWorkspaceElements(zero_source, zero_frame, zero_components),
            0U);
  EXPECT_EQ(AO2MOVjpWorkspaceElements(zero_source, zero_frame, zero_components),
            0U);
  AO2MOJvpInto<T>(zero_source, zero_frame, zero_components, {}, directions,
                  tangent, {});
  EXPECT_EQ(tangent, (std::array<T, 4>{}));
  AO2MOVjpInto<T>(zero_source, zero_frame, zero_components, seed, ga, gradients,
                  {});
  EXPECT_EQ(gc, saved_gc);
  EXPECT_EQ(ga, saved_ga);
  msg::println(
      "scalar-spin AO2MO complex={} max_abs={:.6e} jvp_elements={} "
      "vjp_elements={} directional_vjp_abs={:.6e} directional_elements={}",
      !std::same_as<T, double>, maximum, j, v, max_second, h);
}

TEST(AO2MO, ScalarSpinChannelsHaveIndependentStorageDerivatives) {
  CheckScalarSpinStorageDerivatives<double>();
  CheckScalarSpinStorageDerivatives<std::complex<double>>();
}
#endif

TEST(AO2MO, SpinorSharedHalfMatchesIndependentSpinSumAndFreezesCoefficients) {
  using C = std::complex<double>;
  for (const auto n : {0UZ, 1UZ, 2UZ, 3UZ, 4UZ}) {
    const AOFrame frame{{}, AoRepresentation::kSpherical, n};
    const std::array<std::size_t, 4> shape{2, 1, 3, 2};
    const std::array<std::size_t, 3> columns{2, 0, 2};
    std::array<C, 128> coefficients{};
    std::array<double, 256> ao{};
    std::array<C, 12> expected{}, actual{};
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
      coefficients[i] = {as<double>(i % 13) / 19 - .3,
                         as<double>(i % 7) / 17 - .1};
    }
    for (std::size_t i = 0; i < ao.size(); ++i) {
      ao[i] = as<double>(i % 23) / 29 - .4;
    }
    const auto selection = [&](std::size_t slot, std::size_t spin) {
      return AO2MOSelection<C>{
          frame,
          {{}, slot + 1},
          {std::span<const C>(coefficients).subspan((slot * 2 + spin) * 16, 16),
           {n, 4},
           {4, -1},
           3,
           slot == 0},
          std::span(columns).first(shape[slot])};
    };
    const auto request = [&](std::size_t spin) {
      return GeneralAO2MO(selection(0, spin), selection(1, spin),
                          selection(2, spin), selection(3, spin));
    };
    const auto alpha = request(0), beta = request(1);
    BudgetAllocator budget(SystemAllocator(), 1 << 20);
    EXPECT_THROW(
        AO2MOSpinorWorkspace(frame, alpha, beta, budget.GetAllocator(), 1),
        ArrayError);
    EXPECT_EQ(budget.Stats().allocations, 0);
    auto wrong = beta;
    std::get<2>(wrong.coefficients).frame.identity[0] = 1;
    EXPECT_THROW(AO2MOSpinorWorkspace::Query(frame, alpha, wrong), ArrayError);
    wrong = beta;
    std::get<2>(wrong.coefficients).columns = std::span(columns).first(2);
    EXPECT_THROW(AO2MOSpinorWorkspace::Query(frame, alpha, wrong), ArrayError);
    AO2MOSpinorWorkspace work(frame, alpha, beta, budget.GetAllocator(),
                              1 << 20);
    EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
    const auto coefficient = [&](std::size_t slot, std::size_t spin,
                                 std::size_t i, std::size_t p) {
      auto value =
          coefficients[(slot * 2 + spin) * 16 + i * 4 + 3 - columns[p]];
      return slot == 0 ? std::conj(value) : value;
    };
    for (std::size_t p = 0; p < 2; ++p) {
      for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t s = 0; s < 2; ++s) {
          C value{};
          for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              for (std::size_t k = 0; k < n; ++k) {
                for (std::size_t l = 0; l < n; ++l) {
                  for (std::size_t a = 0; a < 2; ++a) {
                    for (std::size_t b = 0; b < 2; ++b) {
                      value += ao[((i * n + j) * n + k) * n + l] *
                               std::conj(coefficient(0, a, i, p)) *
                               coefficient(1, a, j, 0) *
                               std::conj(coefficient(2, b, k, r)) *
                               coefficient(3, b, l, s);
                    }
                  }
                }
              }
            }
          }
          expected[(p * 3 + r) * 2 + s] = value;
        }
      }
    }
    const NDArray<const double, 4> source(ao, {n, n, n, n});
    const NDArray<C, 4> target(actual, shape);
    std::ranges::fill(actual, C{99});
    EXPECT_THROW(work.ExecuteInto(source, target, {.max_threads = 0}),
                 ArrayError);
    EXPECT_TRUE(std::ranges::all_of(actual, [](C x) { return x == C{99}; }));
    EXPECT_THROW(work.ExecuteInto(source, NDArray<C, 4>(actual, {1, 1, 3, 4})),
                 ArrayError);
    EXPECT_THROW(work.ExecuteInto(source, NDArray<C, 4>(actual, shape,
                                                        {6, 6, 2, 1}, 0, true)),
                 ArrayError);
    EXPECT_THROW(work.ExecuteInto(
                     source, NDArray<C, 4>(actual, shape, {-6, 6, 2, 1}, 6)),
                 ArrayError);
    if (n == 1) {
      const NDArray<const double, 4> alias(
          std::span(reinterpret_cast<const double*>(actual.data()),
                    2 * actual.size()),
          {1, 1, 1, 1});
      EXPECT_THROW(work.ExecuteInto(alias, target), ArrayError);
    }
    EXPECT_TRUE(std::ranges::all_of(actual, [](C x) { return x == C{99}; }));
    auto empty = beta;
    std::get<3>(empty.coefficients).columns = {};
    auto empty_alpha = alpha;
    std::get<3>(empty_alpha.coefficients).columns = {};
    AO2MOSpinorWorkspace empty_work(frame, empty_alpha, empty,
                                    budget.GetAllocator(), 1 << 20);
    empty_work.ExecuteInto(source, NDArray<C, 4>({}, {2, 1, 3, 0}));
    const auto allocations = budget.Stats().allocations;
    std::ranges::fill(coefficients,
                      C{std::numeric_limits<double>::quiet_NaN()});
    for (int repeat = 0; repeat < 2; ++repeat) {
      std::ranges::fill(actual, C{std::numeric_limits<double>::quiet_NaN()});
      work.ExecuteInto(source, target);
      for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(std::abs(actual[i] - expected[i]), 0, 1e-12);
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
    if (n != 0) {
      EXPECT_THROW(AO2MOSpinorWorkspace(frame, alpha, beta,
                                        budget.GetAllocator(), 1 << 20),
                   ArrayError);
    }
  }
}

#if defined(AUTOQC_USE_LIBCINT)
template <bool spinor>
static void CheckPartialJKOwners() {
  using C = std::complex<double>;
  using A = std::conditional_t<spinor, C, double>;
  constexpr std::size_t n = spinor ? 4 : 2;
  constexpr auto representation =
      spinor ? AoRepresentation::kSpinor : AoRepresentation::kSpherical;
  constexpr auto symmetry = spinor ? GtoSymmetry::kS1 : GtoSymmetry::kS8;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionPolicy policy;
#if defined(_OPENMP)
  policy.mode = ExecutionMode::kOuterParallel;
  policy.max_threads = std::min(2, omp_get_max_threads());
#endif
  ExecutionContext context(runtime, policy);
  auto local = context.Local(policy);
  {
    const auto molecule = Mole::Create()
                              .Atom("H", 0, 0, 0)
                              .Atom("H", 0, 0, 1.4)
                              .Bohr()
                              .Basis("sto-3g")
                              .Build();
    BudgetAllocator budget(molecule.GetAllocator(), 32UZ * 1024UZ * 1024);
    const auto allocator = budget.GetAllocator();
    const auto frame = MakeAOFrame(molecule.View(), representation);
    GtoRequest source{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                      representation};
    source.memory_mode = GtoMemoryMode::kAllowExternal;
    const JKPlan<A> plan(molecule.View(), source, JKAlgorithm::kDirect,
                         symmetry, allocator, local);
    JKWorkspace<A, C> work(
        plan, 1, allocator,
        JKContractionPolicy(JKAlgorithm::kDirect, symmetry, 1, policy),
        JKIntegralOrder::kNative, &local);
    std::array<double, n * 3> c1{};
    std::array<C, n> c2{};
    std::array<C, n * 2> c3{};
    std::array<double, n> c4{};
    for (std::size_t i = 0; i < n; ++i) {
      const double x = as<double>(i + 1);
      c2[i] = C{.2 * x, .7 - .3 * x};
      c4[i] = .6 - .4 * x;
      for (std::size_t j = 0; j < 3; ++j) {
        c1[3 * i + j] = .1 * x - .3 * as<double>(j);
      }
      c3[2 * i] = C{.4 - .2 * x, .3 * x};
      c3[2 * i + 1] = C{.5 * x, .6 - .4 * x};
    }
    const std::array<std::size_t, 3> p{2, 0, 1};
    const std::array<std::size_t, 2> r{1, 0};
    const std::array<std::size_t, 1> single{0};
    const auto request = GeneralAO2MO(
        AO2MOSelection<double>{
            frame, {{}, 1}, NDArray<const double, 2>(c1, {n, 3}), p},
        AO2MOSelection<C>{
            frame, {{}, 2}, NDArray<const C, 2>(c2, {n, 1}), single},
        AO2MOSelection<C>{frame, {{}, 3}, NDArray<const C, 2>(c3, {n, 2}), r},
        AO2MOSelection<double>{
            frame, {{}, 4}, NDArray<const double, 2>(c4, {n, 1}), single});
    MatchAO2MORequest(context, {{}, 1}, {frame, frame, frame, frame}, request);
    if (context.Size() > 1) {
      auto mismatch = request;
      std::get<3>(mismatch.coefficients).version.identity.back() =
          context.Rank() == 0 ? 1 : 2;
      EXPECT_THROW(MatchAO2MORequest(context, {{}, 1},
                                     {frame, frame, frame, frame}, mismatch),
                   ArrayError);
    }
    EXPECT_THROW(AO2MODirectBuffers<C>(frame, request, allocator, 1),
                 ArrayError);
    AO2MODirectBuffers<C> buffers(frame, request, allocator, 1024UZ * 1024);
    const GlobalArraySpec<2> spec{.shape = {3, 2}, .tile_shape = {2, 2}};
    GlobalArray<C, 2> result(context, allocator, spec);
    {
      const GlobalArraySpec<2> split_columns{.shape = {3, 2},
                                             .tile_shape = {2, 1}};
      GlobalArray<C, 2> invalid(context, allocator, split_columns);
      Fill(context, invalid.Handle(), C{123, 45});
      EXPECT_THROW(ExecuteAO2MODirectInto(context, plan, work, buffers,
                                          invalid.Handle()),
                   ArrayError);
      for (std::size_t t = 0; t < invalid.LocalTileCount(); ++t) {
        const auto tile = invalid.Handle().LocalTile(invalid.LocalTileId(t));
        for (const auto value : tile.View().Storage()) {
          EXPECT_EQ(value, (C{123, 45}));
        }
      }
    }
    std::array<A, n * n * n * n> eri{};
    const GtoPlan dense(source, molecule.View(), GtoSymmetry::kS1, allocator);
    const NDArray<A, 4> ao(eri, {n, n, n, n});
    dense.Into(molecule.View(), ao.AsDynamic(), allocator, local);
    if constexpr (spinor) {
      std::array<unsigned, n * n * n * n> visits{};
      const auto report =
          work.ForEachSpinorMOPairBlock([&](const auto& first, const auto&,
                                            auto block, JKIntegralOrder order) {
            const auto shape = block.shape();
            for (auto i = 0UZ; i < shape[0]; ++i) {
              for (auto j = 0UZ; j < shape[1]; ++j) {
                for (auto k = 0UZ; k < shape[2]; ++k) {
                  for (auto l = 0UZ; l < shape[3]; ++l) {
                    std::array address{first[0] + i, first[1] + j, first[2] + k,
                                       first[3] + l};
                    if (order == JKIntegralOrder::kPairExchange) {
                      std::swap(address[0], address[2]);
                      std::swap(address[1], address[3]);
                    }
                    const auto [p, q, r, s] = address;
                    ++visits[((p * n + q) * n + r) * n + s];
                    EXPECT_NEAR(
                        std::abs(block.At({i, j, k, l}) - ao.At({p, q, r, s})),
                        0., 1e-13);
                  }
                }
              }
            }
          });
      constexpr auto kOrderedShellPairs = 4;
      EXPECT_EQ(report.integral_batches,
                PairCount(kOrderedShellPairs, PairKind::kSymmetric));
      EXPECT_TRUE(
          std::ranges::all_of(visits, [](auto count) { return count == 1; }));
    }
    const auto allocations = budget.Stats().allocations;
    for (int repeat = 0; repeat < 2; ++repeat) {
      const auto report =
          ExecuteAO2MODirectInto(context, plan, work, buffers, result.Handle());
      EXPECT_EQ(budget.Stats().allocations, allocations);
      EXPECT_GE(report.wall_seconds, 0);
      for (std::size_t t = 0; t < result.LocalTileCount(); ++t) {
        const auto id = result.LocalTileId(t);
        const auto origin = result.Handle().Descriptor().TileOrigin(id);
        const auto tile = result.Handle().LocalTile(id);
        for (std::size_t a = 0; a < tile.View().shape()[0]; ++a) {
          for (std::size_t b = 0; b < 2; ++b) {
            C expected{};
            for (std::size_t i = 0; i < n; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                for (std::size_t k = 0; k < n; ++k) {
                  for (std::size_t l = 0; l < n; ++l) {
                    expected += c1[3 * i + p[origin[0] + a]] * c2[j] *
                                std::conj(c3[2 * k + r[b]]) * c4[l] *
                                eri[((i * n + j) * n + k) * n + l];
                  }
                }
              }
            }
            EXPECT_NEAR(std::abs(tile.View().At({a, b}) - expected), 0, 1e-12);
          }
        }
      }
    }
  }
  local.Close();
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, NativeSpinorPartialJKMatchesFullAOOracle) {
  CheckPartialJKOwners<true>();
}

TEST(AO2MO, RkbPartialJKMatchesPhysicalFourIndexSum) {
  using C = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  auto local = context.Local();
  {
    const auto molecule =
        Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").Build();
    BudgetAllocator budget(molecule.GetAllocator(), 64UZ * 1024UZ * 1024);
    const auto allocator = budget.GetAllocator();
    constexpr std::size_t m = 2, n = 4;
    ASSERT_EQ(molecule.NumAOs(AoRepresentation::kSpinor), m);
    GtoRequest source{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                      AoRepresentation::kSpinor};
    source.memory_mode = GtoMemoryMode::kAllowExternal;
    const std::array<std::size_t, 2> pair{1, 0};
    const std::array<std::size_t, 1> single{0};
    for (const auto interaction :
         {DiracInteraction::kCoulomb, DiracInteraction::kGaunt,
          DiracInteraction::kBreit}) {
      for (const double light_speed : {10., 137.03599967994}) {
        SCOPED_TRACE(as<int>(interaction));
        SCOPED_TRACE(light_speed);
        const DiracOptions options{light_speed, interaction};
        const RkbJKPlan plan(molecule.View(), source, JKAlgorithm::kDirect,
                             options, allocator, local);
        RkbJKWorkspace work(plan, 1, allocator, {}, &local);
        const auto frame = plan.Frame();
        for (const bool zero_small : {false, true}) {
          SCOPED_TRACE(zero_small);
          std::array<C, n * 2> c1{}, c3{};
          std::array<C, n> c2{}, c4{};
          for (std::size_t i = 0; i < n; ++i) {
            if (zero_small && i >= m) {
              continue;
            }
            const double x = as<double>(i + 1);
            c1[2 * i] = C{.3 * x, .2 - .1 * x};
            c1[2 * i + 1] = C{.4 - .2 * x, -.3 * x};
            c2[i] = C{.2 * x, .7 - .3 * x};
            c3[2 * i] = C{.4 - .2 * x, .3 * x};
            c3[2 * i + 1] = C{.5 * x, .6 - .4 * x};
            c4[i] = C{.6 - .4 * x, .1 * x};
          }
          const auto request = GeneralAO2MO(
              AO2MOSelection<C>{frame, {{}, 1}, {c1, {n, 2}}, pair},
              AO2MOSelection<C>{frame, {{}, 2}, {c2, {n, 1}}, single},
              AO2MOSelection<C>{frame, {{}, 3}, {c3, {n, 2}}, pair},
              AO2MOSelection<C>{frame, {{}, 4}, {c4, {n, 1}}, single});
          MatchAO2MORequest(context, {{}, 1}, {frame, frame, frame, frame},
                            request);
          AO2MODirectBuffers<C> buffers(frame, request, allocator,
                                        1024UZ * 1024);
          GlobalArray<C, 2> result(context, allocator,
                                   {.shape = {2, 2}, .tile_shape = {1, 2}});
          Fill(context, result.Handle(), C{123, 45});
          EXPECT_THROW(ExecuteAO2MODirectInto(context, plan, work, buffers,
                                              result.Handle(),
                                              as<DiracCoulombLevel>(255)),
                       ArrayError);
          if (context.Size() > 1) {
            const auto mismatched = context.Rank() == 0
                                        ? DiracCoulombLevel::kLLLL
                                        : DiracCoulombLevel::kSSSS;
            EXPECT_THROW(ExecuteAO2MODirectInto(context, plan, work, buffers,
                                                result.Handle(), mismatched),
                         ArrayError);
          }
          for (std::size_t t = 0; t < result.LocalTileCount(); ++t) {
            const auto tile = result.Handle().LocalTile(result.LocalTileId(t));
            for (const auto value : tile.View().Storage()) {
              EXPECT_EQ(value, (C{123, 45}));
            }
          }
          for (const auto level :
               {DiracCoulombLevel::kLLLL, DiracCoulombLevel::kSSLL,
                DiracCoulombLevel::kSSSS}) {
            SCOPED_TRACE(as<int>(level));
            std::array<C, n * n * n * n> eri{};
            std::array<C, m * m * m * m> raw{};
            const NDArray<C, 4> full(eri, {n, n, n, n});
            const NDArray<C, 4> block(raw, {m, m, m, m});
            const auto insert = [&](GtoOperator op,
                                    std::array<std::size_t, 4> slots,
                                    double factor, bool exchange = false) {
              auto source_block = source;
              source_block.op = op;
              const GtoPlan dense(source_block, molecule.View(),
                                  GtoSymmetry::kS1, allocator);
              dense.Into(molecule.View(), block.AsDynamic(), allocator, local);
              for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j < m; ++j) {
                  for (std::size_t k = 0; k < m; ++k) {
                    for (std::size_t l = 0; l < m; ++l) {
                      const C value = factor * block.At({i, j, k, l});
                      full.At({i + slots[0] * m, j + slots[1] * m,
                               k + slots[2] * m, l + slots[3] * m}) = value;
                      if (exchange) {
                        full.At({k, l, i + m, j + m}) = value;
                      }
                    }
                  }
                }
              }
            };
            const double scale2 = 1. / (4 * light_speed * light_speed);
            insert(GtoOperator::kCoulomb, {0, 0, 0, 0}, 1.);
            if (level >= DiracCoulombLevel::kSSLL) {
              insert(GtoOperator::kCoulombSSLL, {1, 1, 0, 0}, scale2, true);
            }
            if (level == DiracCoulombLevel::kSSSS) {
              insert(GtoOperator::kCoulombSSSS, {1, 1, 1, 1}, scale2 * scale2);
            }
            // Existing SCF staging includes Gaunt at SSLL, Breit at SSSS.
            if (level != DiracCoulombLevel::kLLLL &&
                interaction == DiracInteraction::kGaunt) {
              insert(GtoOperator::kGauntLSLS, {0, 1, 0, 1}, -scale2);
              insert(GtoOperator::kGauntLSSL, {0, 1, 1, 0}, -scale2);
              insert(GtoOperator::kGauntSLLS, {1, 0, 0, 1}, -scale2);
              insert(GtoOperator::kGauntSLSL, {1, 0, 1, 0}, -scale2);
            } else if (level == DiracCoulombLevel::kSSSS &&
                       interaction == DiracInteraction::kBreit) {
              insert(GtoOperator::kBreitLSLS, {0, 1, 0, 1}, scale2);
              insert(GtoOperator::kBreitLSSL, {0, 1, 1, 0}, scale2);
              insert(GtoOperator::kBreitSLLS, {1, 0, 0, 1}, scale2);
              insert(GtoOperator::kBreitSLSL, {1, 0, 1, 0}, scale2);
            }
            if (level == DiracCoulombLevel::kSSSS && !zero_small) {
              const auto report = work.ForEachSpinorMOPairBlock(
                  [&](std::size_t kernel, const auto&, auto raw_block,
                      JKIntegralOrder order) {
                    for (auto t = 0UZ; t < plan.TermCount(); ++t) {
                      const auto term = plan.Contraction(t);
                      if (term.kernel != kernel) {
                        continue;
                      }
                      const auto [a, b, c, d] = term.components;
                      const bool exchange = term.order != order;
                      for (auto i = 0UZ; i < m; ++i) {
                        for (auto j = 0UZ; j < m; ++j) {
                          for (auto k = 0UZ; k < m; ++k) {
                            for (auto l = 0UZ; l < m; ++l) {
                              const auto value =
                                  exchange ? raw_block.At({k, l, i, j})
                                           : raw_block.At({i, j, k, l});
                              EXPECT_NEAR(
                                  std::abs(term.factor * value -
                                           full.At({i + a * m, j + b * m,
                                                    k + c * m, l + d * m})),
                                  0., 1e-14);
                            }
                          }
                        }
                      }
                    }
                  });
              EXPECT_EQ(report.integral_batches,
                        plan.KernelCount() -
                            (interaction != DiracInteraction::kCoulomb));
            }
            const auto allocations = budget.Stats().allocations;
            ExecuteAO2MODirectInto(context, plan, work, buffers,
                                   result.Handle(), level);
            EXPECT_EQ(budget.Stats().allocations, allocations);
            for (std::size_t tile_id = 0; tile_id < result.LocalTileCount();
                 ++tile_id) {
              const auto id = result.LocalTileId(tile_id);
              const auto origin = result.Handle().Descriptor().TileOrigin(id);
              const auto tile = result.Handle().LocalTile(id);
              for (std::size_t r = 0; r < 2; ++r) {
                C expected{};
                for (std::size_t i = 0; i < n; ++i) {
                  for (std::size_t j = 0; j < n; ++j) {
                    for (std::size_t k = 0; k < n; ++k) {
                      for (std::size_t l = 0; l < n; ++l) {
                        expected += std::conj(c1[2 * i + pair[origin[0]]]) *
                                    c2[j] * std::conj(c3[2 * k + pair[r]]) *
                                    c4[l] * full.At({i, j, k, l});
                      }
                    }
                  }
                }
                EXPECT_NEAR(std::abs(tile.View().At({0, r}) - expected), 0.,
                            1e-12);
              }
            }
          }
        }
      }
    }
  }
  local.Close();
  context.Close();
  runtime.Shutdown();
}

#if defined(AUTOQC_USE_HDF5)
template <AO2MOScalar T, std::size_t spins, std::size_t n = 2>
static void CheckGtoOutcore(ExecutionContext& context, const Mole& mol,
                            GtoBackend backend = GtoBackend::kLibcint) {
  using Work = AO2MOGtoOutcoreWorkspace<T, spins>;
  const auto allocator = mol.GetAllocator();
  const auto view = mol.View();
  const auto frame = MakeAOFrame(view, AoRepresentation::kSpherical);
  ASSERT_EQ(frame.dimension, n);
  GtoRequest source{backend, GtoOperator::kCoulomb,
                    AoRepresentation::kSpherical};
  source.memory_mode = GtoMemoryMode::kAllowExternal;
  const GtoPlan plan(source, view, GtoSymmetry::kS1, allocator);
  auto local = context.Local();
  std::array<double, n * n * n * n> ao{};
  const NDArray<double, 4> ao_view(ao, {n, n, n, n});
  plan.Into(view, ao_view.AsDynamic(), allocator, local);
  local.Close();
  const auto number = [](double real, double imag) -> T {
    if constexpr (std::same_as<T, double>) {
      return real;
    } else {
      return {real, imag};
    }
  };
  std::array<T, 4 * spins * n * 3> cs{};
  for (std::size_t i = 0; i < cs.size(); ++i) {
    cs[i] = number(as<double>(as<int>(i % 17) - 8) / 13.,
                   as<double>(as<int>(i % 13) - 6) / 11.);
  }
  const std::array<std::size_t, 3> p{2, 0, 2}, scols{1, 0, 2};
  const std::array<std::size_t, 1> q{1};
  const std::array<std::size_t, 2> r{0, 2};
  const auto select = [&](std::size_t spin, std::size_t slot,
                          std::span<const std::size_t> columns) {
    return AO2MOSelection<T>{
        frame,
        {{}, 1 + spin * 4 + slot},
        {std::span<const T>(cs).subspan((spin * 4 + slot) * n * 3, n * 3),
         {n, 3}},
        columns};
  };
  std::array<typename Work::Request, spins> requests;
  for (std::size_t spin = 0; spin < spins; ++spin) {
    requests[spin] = GeneralAO2MO(select(spin, 0, p), select(spin, 1, q),
                                  select(spin, 2, r), select(spin, 3, scols));
  }
  std::array<T, 18> expected{};
  for (std::size_t a = 0; a < 3; ++a) {
    for (std::size_t b = 0; b < 2; ++b) {
      for (std::size_t c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t k = 0; k < n; ++k) {
              for (std::size_t l = 0; l < n; ++l) {
                for (std::size_t bra_spin = 0; bra_spin < spins; ++bra_spin) {
                  for (std::size_t ket_spin = 0; ket_spin < spins; ++ket_spin) {
                    expected[(a * 2 + b) * 3 + c] +=
                        ArrayConjugate(cs[(bra_spin * 4 * n + i) * 3 + p[a]]) *
                        cs[((bra_spin * 4 + 1) * n + j) * 3 + q[0]] *
                        ArrayConjugate(
                            cs[((ket_spin * 4 + 2) * n + k) * 3 + r[b]]) *
                        cs[((ket_spin * 4 + 3) * n + l) * 3 + scols[c]] *
                        ao[((i * n + j) * n + k) * n + l];
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  for (const auto tile : {1UZ, 2UZ}) {
    for (const auto panel : {1UZ, 2UZ, 3UZ}) {
      for (const bool cache : {true, false}) {
        AO2MOGtoOutcoreOptions options{.tile = tile,
                                       .ao_panel = panel,
                                       .row_tile = 2,
                                       .half_cache_bytes = cache ? 1024UZ : 0UZ,
                                       .io_bytes = 256};
        const auto layout = Work::Query(context, plan, view, requests, options);
        const auto external = plan.ExternalMemory();
        EXPECT_EQ(
            layout.source_external_bytes,
            external.packing_payload_bytes + external.batch_payload_bytes);
        EXPECT_EQ(layout.unbounded_external, external.unbounded_internal);
        if (context.Size() == 1) {
          EXPECT_EQ(layout.panels.counts[1], 0U);
        }
        constexpr auto boundary_counts =
            n == 2 ? std::array{0UZ, 3UZ, 2UZ} : std::array{0UZ, 5UZ, 3UZ};
        EXPECT_EQ(layout.boundary_count, boundary_counts[panel - 1]);
        const auto limit = layout.controlled_bytes + layout.external_bytes;
        BudgetAllocator parent(allocator, 32UZ * 1024UZ * 1024);
        const auto before = parent.Stats().allocations;
        EXPECT_THROW(Work(context, plan, view, requests, parent.GetAllocator(),
                          1, options),
                     ArrayError);
        EXPECT_EQ(parent.Stats().allocations, before);
        {
          Work tight(context, plan, view, requests, parent.GetAllocator(),
                     limit - 1, options);
          EXPECT_LE(
              tight.Memory().controlled_bytes + tight.Memory().external_bytes,
              limit - 1);
        }
        {
          Work work(context, plan, view, requests, parent.GetAllocator(), limit,
                    options);
          EXPECT_EQ(work.Memory().controlled_bytes,
                    work.Stats().live_bytes + sizeof(work));
          EXPECT_EQ(work.Memory().caches_rows, cache);
          EXPECT_EQ(work.Memory().controlled_bytes, layout.controlled_bytes);
          ScratchSession session(
              context, allocator, AUTOQC_TEST_TMP_DIR, "ao2mo-packed-source",
              "half",
              {.scope = StorageScope::kRankLocal,
               .max_files = 1,
               .advisory_bytes =
                   2UZ * 1024UZ * 1024 * as<std::size_t>(context.Size())});
          const auto id = session.Register("half");
          std::array<T, 18> out{};
          std::array<unsigned, 18> visits{};
          const auto write = [&](std::size_t row, std::size_t r0,
                                 std::size_t s0, NDArray<const T, 3> block) {
            for (std::size_t b = 0; b < block.shape()[0]; ++b) {
              for (std::size_t i = 0; i < block.shape()[1]; ++i) {
                for (std::size_t j = 0; j < block.shape()[2]; ++j) {
                  const auto index = ((row + b) * 2 + r0 + i) * 3 + s0 + j;
                  out[index] = block.At({b, i, j});
                  ++visits[index];
                }
              }
            }
          };
          const auto allocations = work.Stats().allocations;
          EXPECT_THROW(work.Execute(session, id, 0, write), ArrayError);
          EXPECT_TRUE(
              std::ranges::all_of(visits, [](auto v) { return v == 0; }));
          for (std::uint64_t generation = 1; generation <= 2; ++generation) {
            std::ranges::fill(out, T{99});
            std::ranges::fill(visits, 0U);
            const auto report = work.Execute(session, id, generation, write);
            EXPECT_TRUE(report.complete);
            EXPECT_EQ(report.generation, generation);
            if (context.Size() == 1) {
              EXPECT_EQ(report.put_calls, 0U);
              EXPECT_EQ(report.logical_bytes, 0U);
              EXPECT_EQ(report.remote_bytes, 0U);
              EXPECT_EQ(report.transfer_fragments, 0U);
            }
            EXPECT_EQ(work.Stats().allocations, allocations);
            for (std::size_t a = 0; a < 3; ++a) {
              for (std::size_t b = 0; b < 6; ++b) {
                const auto index = a * 6 + b;
                const bool owned = (a / 2) % as<std::size_t>(context.Size()) ==
                                   as<std::size_t>(context.Rank());
                EXPECT_EQ(visits[index], owned ? 1U : 0U);
                EXPECT_NEAR(
                    std::abs(out[index] - (owned ? expected[index] : T{99})),
                    0., 1e-12);
              }
            }
            session.Remove(id);
          }
          StorageFaults faults;
          if (context.Rank() == 0) {
            faults.writes_before_error = 0;
          }
          std::ranges::fill(visits, 0U);
          EXPECT_ANY_THROW(work.Execute(session, id, 3, write, &faults));
          EXPECT_EQ(session.Stats().open_files, 0U);
          EXPECT_TRUE(
              std::ranges::all_of(visits, [](auto v) { return v == 0; }));
          session.Remove(id);
          faults = {};
          if (context.Rank() == 0) {
            faults.reads_before_error = 0;
          }
          EXPECT_ANY_THROW(work.Execute(session, id, 4, write, &faults));
          session.Remove(id);
          EXPECT_TRUE(work.Execute(session, id, 5, write).complete);
          session.Remove(id);
          if (tile == 2 && panel == 2) {
            for (bool all_resident : {false, true}) {
              const auto kept = all_resident || context.Rank() != 0
                                    ? layout.local_rows
                                    : std::min(1UZ, layout.local_rows);
              auto memory = GtoAllocate<T>(allocator, kept * layout.pairs);
              const auto before_files = session.Stats().created_files;
              std::ranges::fill(out, T{99});
              std::ranges::fill(visits, 0U);
              const auto slot = all_resident ? ScratchFileId{} : id;
              EXPECT_TRUE(work.Execute(session, slot, 6 + all_resident, write,
                                       nullptr, memory.Span())
                              .complete);
              EXPECT_EQ(session.Stats().created_files,
                        before_files + !all_resident);
              EXPECT_EQ(work.Stats().allocations, allocations);
              for (std::size_t i = 0; i < out.size(); ++i) {
                const bool owned = (i / 12) % as<std::size_t>(context.Size()) ==
                                   as<std::size_t>(context.Rank());
                EXPECT_EQ(visits[i], owned ? 1U : 0U);
                EXPECT_NEAR(std::abs(out[i] - (owned ? expected[i] : T{99})),
                            0., 1e-12);
              }
              if (!all_resident) {
                session.Remove(id);
              } else {
                const auto weight = [](std::size_t r, std::size_t c) {
                  return .1 * as<double>(r + 1) + .3 * as<double>(c);
                };
                double on_owner = 0., on_source = 0.;
                const auto reverse = work.RelayAdjointInto(
                    8,
                    [&](std::size_t global, std::size_t local,
                        std::size_t first, NDArray<T, 2> seed) {
                      for (std::size_t r = 0; r < seed.shape()[0]; ++r) {
                        for (std::size_t c = 0; c < seed.shape()[1]; ++c) {
                          const auto x =
                              memory.Span()[(local + r) * layout.pairs + first +
                                            c];
                          seed.At({r, c}) = x;
                          on_owner +=
                              weight(global + r, first + c) * std::abs(x);
                        }
                      }
                    },
                    [&](std::size_t first, NDArray<const T, 2> seed) {
                      for (std::size_t r = 0; r < seed.shape()[0]; ++r) {
                        for (std::size_t c = 0; c < seed.shape()[1]; ++c) {
                          on_source +=
                              weight(r, first + c) * std::abs(seed.At({r, c}));
                        }
                      }
                    });
                EXPECT_TRUE(reverse.complete);
                const auto owner_sum = context.Sum(on_owner);
                const auto source_sum = context.Sum(on_source);
                EXPECT_NEAR(owner_sum, source_sum, 1e-12);
                EXPECT_EQ(work.Stats().allocations, allocations);
              }
            }
          }
          session.Finish(true);
        }
        EXPECT_EQ(parent.Stats().live_bytes, 0U);
      }
    }
  }
  bool called = false;
  WithAO2MOGtoOutcoreWorkspace(mol, context, plan, requests,
                               [&](auto& work) {
                                 called = true;
                                 EXPECT_GT(work.Memory().controlled_bytes, 0U);
                                 // Two rows and a 2x2 output tile need eight
                                 // elements, even when the ceiling is 8 MiB.
                                 EXPECT_EQ(work.IO().Capacity(), 8U);
                                 EXPECT_EQ(
                                     work.Memory().options.io_bytes,
                                     (std::same_as<T, double> ? 64U : 256U));
                               },
                               {.tile = 2,
                                .ao_panel = 2,
                                .row_tile = 2,
                                .half_cache_bytes = 0,
                                .io_bytes = 8UZ * 1024 * 1024});
  EXPECT_TRUE(called);
  called = false;
  WithAO2MOGtoOutcoreWorkspace(mol, context, plan, requests,
                               [&](auto& work) {
                                 called = true;
                                 const auto& layout = work.Memory();
                                 EXPECT_EQ(layout.options.io_bytes, 0U);
                                 EXPECT_EQ(layout.external_bytes,
                                           layout.source_external_bytes);
                                 EXPECT_FALSE(layout.caches_rows);
                                 EXPECT_THROW((void)work.IO(), ArrayError);
                               },
                               {.cache = {0, 0, 0}, .allow_spill = false});
  EXPECT_TRUE(called);
  if constexpr (std::same_as<T, double> && spins == 1) {
    const auto c = select(0, 0, p);
    const auto packed = std::array{GeneralAO2MO(c, c, c, c)};
    const AO2MOGtoOutcoreOptions options{
        .tile = 2, .ao_panel = 2, .row_tile = 2, .symmetric_bra = true};
    const auto distinct = std::array{GeneralAO2MO(c, select(0, 1, p), c, c)};
    EXPECT_THROW(Work::Query(context, plan, view, distinct, options),
                 ArrayError);
    Work work(context, plan, view, packed, allocator, 8UZ << 20, options);
    const auto& layout = work.Memory();
    EXPECT_EQ(layout.relay.shape[0], 6U);
    ScratchSession session(context, allocator, AUTOQC_TEST_TMP_DIR,
                           "ao2mo-symmetric-bra", "half",
                           {.scope = StorageScope::kRankLocal, .max_files = 1});
    for (const bool all_resident : {true, false}) {
      const auto retained =
          all_resident || context.Rank() != 0 ? layout.local_rows : 1UZ;
      auto memory = GtoAllocate<T>(allocator, retained * layout.pairs);
      const auto id = all_resident ? ScratchFileId{} : session.Register("half");
      std::array<unsigned, 6 * 3 * 3> visits{};
      const auto report = work.Execute(
          session, id, 1 + all_resident,
          [&](std::size_t first, std::size_t r0, std::size_t s0,
              NDArray<const T, 3> block) {
            const std::array<std::array<std::size_t, 2>, 6> pairs{
                {{0, 0}, {1, 0}, {1, 1}, {2, 0}, {2, 1}, {2, 2}}};
            for (std::size_t row = 0; row < block.shape()[0]; ++row) {
              const auto [a, b] = pairs.at(first + row);
              for (std::size_t r = 0; r < block.shape()[1]; ++r) {
                for (std::size_t s = 0; s < block.shape()[2]; ++s) {
                  const auto d = r0 + r, e = s0 + s;
                  double oracle = 0.;
                  for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t j = 0; j < n; ++j) {
                      for (std::size_t k = 0; k < n; ++k) {
                        for (std::size_t l = 0; l < n; ++l) {
                          oracle += cs[3 * i + p[a]] * cs[3 * j + p[b]] *
                                    cs[3 * k + p[d]] * cs[3 * l + p[e]] *
                                    ao_view.At({i, j, k, l});
                        }
                      }
                    }
                  }
                  EXPECT_NEAR(block.At({row, r, s}), oracle, 1e-12);
                  ++visits[(first + row) * 9 + d * 3 + e];
                }
              }
            }
          },
          nullptr, memory.Span());
      EXPECT_TRUE(report.complete);
      for (std::size_t i = 0; i < visits.size(); ++i) {
        const auto owner = (i / 18) % as<std::size_t>(context.Size());
        EXPECT_EQ(visits[i], owner == as<std::size_t>(context.Rank()));
      }
      EXPECT_EQ(session.Stats().created_files, all_resident ? 0U : 1U);
      if (!all_resident) {
        session.Remove(id);
      }
    }
    session.Finish(true);
  }
}

TEST(AO2MO, GtoOutcoreUsesPackedOwnerHalvesAndBoundedFallback) {
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1)
                         .Basis("sto-3g")
                         .Build();
    CheckGtoOutcore<double, 1>(context, mol);
    CheckGtoOutcore<std::complex<double>, 2>(context, mol);
    const auto three = Mole::Create()
                           .Atom("H", 0, 0, 0)
                           .Atom("H", 0, 0, 1)
                           .Atom("H", 0, 1, 0)
                           .Basis("sto-3g")
                           .Build();
    CheckGtoOutcore<double, 1, 3>(context, three);
    CheckGtoOutcore<std::complex<double>, 2, 3>(context, three);
#if defined(AUTOQC_USE_MD)
    CheckGtoOutcore<double, 1, 3>(context, three, GtoBackend::kMd);
#endif
  }
  context.Close();
  runtime.Shutdown();
}
#endif

#endif

}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::AO2MOTestRuntime(), &argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  autoqc::ExecutionContext context(runtime);
  const auto global = context.MaxCount(autoqc::as<std::size_t>(result));
  context.Close();
  runtime.Shutdown();
  return autoqc::as<int>(global);
} catch (...) {
  constexpr std::string_view message =
      "AO2MO tests failed during setup or execution\n";
  if (autoqc::msg::write(stderr, message) != message.size()) {
    return 2;
  }
  return EXIT_FAILURE;
}
