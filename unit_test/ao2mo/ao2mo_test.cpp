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
#include <type_traits>

#include <gtest/gtest.h>

#include "ao2mo/distributed.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/relativistic.hpp"
#include "ao2mo/storage.hpp"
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
        coefficients[slot][i] =
            C(.1 + .03 * (static_cast<double>(slot) + static_cast<double>(i)),
              .02 * (static_cast<double>(slot) + 2 * static_cast<double>(i)));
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
          return static_cast<double>(1 + i + 2 * j + 3 * k + 5 * l);
        } else if constexpr (packing == AO2MOPacking::kS2ij) {
          return static_cast<double>(1 + i + j + 3 * k + 5 * l);
        } else if constexpr (packing == AO2MOPacking::kS2kl) {
          return static_cast<double>(1 + i + 2 * j + 3 * (k + l));
        } else if constexpr (packing == AO2MOPacking::kS4) {
          return static_cast<double>(1 + i + j + 3 * (k + l));
        } else {
          return static_cast<double>((i + j + 1) * (k + l + 1) + i * j + k * l);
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
  const double x = static_cast<double>(i + 1);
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
    frames[i].identity[0] = static_cast<std::uint8_t>(i + 1);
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
      coefficients[i] = {static_cast<double>(i % 13) / 19 - .3,
                         static_cast<double>(i % 7) / 17 - .1};
    }
    for (std::size_t i = 0; i < ao.size(); ++i) {
      ao[i] = static_cast<double>(i % 23) / 29 - .4;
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
      const double x = static_cast<double>(i + 1);
      c2[i] = C{.2 * x, .7 - .3 * x};
      c4[i] = .6 - .4 * x;
      for (std::size_t j = 0; j < 3; ++j) {
        c1[3 * i + j] = .1 * x - .3 * static_cast<double>(j);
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
        SCOPED_TRACE(static_cast<int>(interaction));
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
            const double x = static_cast<double>(i + 1);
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
          EXPECT_THROW(ExecuteAO2MODirectInto(
                           context, plan, work, buffers, result.Handle(),
                           static_cast<DiracCoulombLevel>(255)),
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
            SCOPED_TRACE(static_cast<int>(level));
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
static void CheckGtoOutcore(ExecutionContext& context, const Mole& mol) {
  using Work = AO2MOGtoOutcoreWorkspace<T, spins>;
  const auto allocator = mol.GetAllocator();
  const auto view = mol.View();
  const auto frame = MakeAOFrame(view, AoRepresentation::kSpherical);
  ASSERT_EQ(frame.dimension, n);
  GtoRequest source{GtoBackend::kLibcint, GtoOperator::kCoulomb,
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
    cs[i] = number(static_cast<double>(static_cast<int>(i % 17) - 8) / 13.,
                   static_cast<double>(static_cast<int>(i % 13) - 6) / 11.);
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
               .advisory_bytes = 2UZ * 1024UZ * 1024 *
                                 static_cast<std::size_t>(context.Size())});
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
                const bool owned =
                    (a / 2) % static_cast<std::size_t>(context.Size()) ==
                    static_cast<std::size_t>(context.Rank());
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
  const auto global = context.MaxCount(static_cast<std::size_t>(result));
  context.Close();
  runtime.Shutdown();
  return static_cast<int>(global);
} catch (...) {
  constexpr std::string_view message =
      "AO2MO tests failed during setup or execution\n";
  if (autoqc::msg::write(stderr, message) != message.size()) {
    return 2;
  }
  return EXIT_FAILURE;
}
