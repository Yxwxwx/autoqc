#include "ao2mo.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "ao2mo/distributed.hpp"
#include "ao2mo/factors.hpp"
#include "ao2mo/gto.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/relativistic.hpp"
#include "ao2mo/storage.hpp"
#include "mol/df.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "utils/ga.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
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

TEST(AO2MO, MoleResourcesAdmitLiveStorageAndReleaseOnFailure) {
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const auto molecule =
        Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").MaxMemory(1).Build();
    const auto owner = molecule.ResourceOwner();
    const auto frame =
        MakeAOFrame(molecule.View(), AoRepresentation::kSpherical);
    ASSERT_EQ(frame.dimension, 1);
    const std::array<double, 1> coefficient{2};
    const std::array<std::size_t, 1> columns{0};
    const AO2MOSelection<double> selection{
        frame, {{}, 1}, {coefficient, {1, 1}}, columns};
    const auto request =
        GeneralAO2MO(selection, selection, selection, selection);
    auto live = Buffer<double>::Create(molecule.GetAllocator(), 16).Value();
    const auto available = owner->AvailableBytes();
    for (const bool resident : {true, false}) {
      WithAO2MOStreamWorkspace<double>(
          molecule, context, {{}, 1}, {frame, frame, frame, frame}, request,
          resident, 256, 512,
          [&](auto& workspace) {
            EXPECT_EQ(owner->AvailableBytes(),
                      available - workspace.Layout().backing_bytes - 768);
            EXPECT_EQ(workspace.Layout().resident_half, resident);
            if (resident) {
              std::size_t writes = 0;
              workspace.Execute(
                  {{}, 1}, 1,
                  [](std::size_t, std::size_t, std::size_t,
                     NDArray<double, 2> panel) { panel.At({0, 0}) = 3; },
                  [&](std::size_t, std::size_t, std::size_t,
                      NDArray<const double, 2> block) {
                    EXPECT_DOUBLE_EQ(block.At({0, 0}), 48);
                    ++writes;
                  });
              EXPECT_EQ(writes, context.Rank() == 0 ? 1 : 0);
            }
          },
          1, 1, 1);
      EXPECT_EQ(owner->AvailableBytes(), available);
    }
    EXPECT_THROW(WithAO2MOStreamWorkspace<double>(
                     molecule, context, {{}, 1}, {frame, frame, frame, frame},
                     request, true, 0, 512,
                     [&](auto&) {
                       if (context.Rank() == 0) {
                         throw ArrayError(ArrayErrorCode::kLayout);
                       }
                     },
                     1, 1, 1),
                 ArrayError);
    EXPECT_EQ(owner->AvailableBytes(), available);
    bool entered = false;
    EXPECT_THROW(
        WithAO2MOStreamWorkspace<double>(
            molecule, context, {{}, 1}, {frame, frame, frame, frame}, request,
            true, available, 1, [&](auto&) { entered = true; }, 1, 1, 1),
        ArrayError);
    EXPECT_FALSE(entered);
    EXPECT_EQ(owner->AvailableBytes(), available);
  }
  context.Close();
  runtime.Shutdown();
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

TEST(AO2MO, ArraySourceConjugationAliasEmptyAndOverflowContracts) {
  using C = std::complex<double>;
  const AO2MODataVersion version{{}, 1};
  AOFrame bra{{}, AoRepresentation::kSpherical, 2};
  auto ket = bra;
  ket.dimension = 1;
  ket.identity[0] = 1;
  const std::array frames{bra, bra, ket, ket};
  std::array<C, 4> values{C{1, 2}, C{3, 4}, C{5, 6}, C{7, 8}};
  const auto dense = AO2MOArraySource<C, AO2MOPacking::kS1>::Trusted(
      {values, {4}, {-1}, 3, true}, frames, version);
  std::array<C, 4> output{};
  const NDArray<C, 2> reversed_output(output, {2, 2}, {-2, 1}, 2);
  dense.ReadPanelInto(0, 0, 0, reversed_output);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_EQ(reversed_output.At({i, j}), std::conj(values[3 - i * 2 - j]));
    }
  }
  const auto original = values;
  EXPECT_THROW(dense.ReadPanelInto(0, 0, 0, NDArray<C, 2>(values, {2, 2})),
               ArrayError);
  EXPECT_EQ(values, original);
  EXPECT_THROW(dense.ReadPanelInto(0, 1, 0, reversed_output), ArrayError);
  EXPECT_THROW(dense.ReadPanelInto(
                   0, 0, 0, NDArray<C, 2>(output, {2, 2}, {2, 1}, 0, true)),
               ArrayError);
  for (const auto n : {0UZ, 1UZ, 2UZ, 4UZ}) {
    auto frame = bra;
    frame.dimension = n;
    const auto pairs = n * (n + 1) / 2;
    const auto size = pairs * (pairs + 1) / 2;
    std::array<double, 55> payload{};
    for (std::size_t i = 0; i < size; ++i) {
      payload[i] = static_cast<double>(i + 1);
    }
    const auto packed = AO2MOArraySource<double, AO2MOPacking::kS8>::Trusted(
        {std::span<const double>(payload).first(size), {size}},
        {frame, frame, frame, frame}, version);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t k = 0; k < n; ++k) {
          for (std::size_t l = 0; l < n; ++l) {
            const auto p =
                std::max(i, j) * (std::max(i, j) + 1) / 2 + std::min(i, j);
            const auto q =
                std::max(k, l) * (std::max(k, l) + 1) / 2 + std::min(k, l);
            std::array<double, 1> value{};
            packed.ReadPanelInto(k * n + l, i, j,
                                 NDArray<double, 2>(value, {1, 1}));
            const auto pair =
                std::max(p, q) * (std::max(p, q) + 1) / 2 + std::min(p, q);
            EXPECT_EQ(value[0], static_cast<double>(pair + 1));
          }
        }
      }
    }
    if (n == 0) {
      std::array<double, 1> value{19};
      EXPECT_THROW(
          packed.ReadPanelInto(0, 0, 0, NDArray<double, 2>(value, {1, 1})),
          ArrayError);
      EXPECT_EQ(value[0], 19);
    }
  }
  auto huge = bra;
  huge.dimension = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW(
      (AO2MOArraySource<double, AO2MOPacking::kS8>::Trusted(
          {std::span<const double>{}, {0}}, {huge, huge, huge, huge}, version)),
      ArrayError);
}

TEST(AO2MO, SharedHalfServesDistinctRightBlocksOnceAndRejectsDifferentBra) {
  using C = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
    const std::array frames{frame, frame, frame, frame};
    const AO2MODataVersion version{{}, 1};
    const std::array<C, 4> identity{1, 0, 0, 1};
    const std::array<C, 2> vector{C{1, .3}, C{2, -.2}};
    const std::array<std::size_t, 2> both{0, 1};
    const std::array<std::size_t, 1> one{0};
    const AO2MOSelection<C> all{frame, version, {identity, {2, 2}}, both};
    const AO2MOSelection<C> v{frame, {{}, 2}, {vector, {2, 1}}, one};
    const AO2MOSelection<C> empty{frame, version, {identity, {2, 2}}, {}};
    const std::array requests{GeneralAO2MO(all, all, empty, all),
                              GeneralAO2MO(all, all, v, all),
                              GeneralAO2MO(all, all, all, v)};
    const auto value = [](std::size_t i, std::size_t j, std::size_t k,
                          std::size_t l) {
      return static_cast<double>(1 + i + 2 * j + 3 * k + 5 * l);
    };
    BudgetAllocator budget(SystemAllocator());
    std::size_t baseline_reads = 0;
    {
      AO2MOStreamWorkspace<C> baseline(context, version, frames, requests[1],
                                       budget.GetAllocator(), 1 << 20, 0, 0, 2,
                                       2, 1);
      baseline.Execute(
          version, 1,
          [&](std::size_t ket, std::size_t i, std::size_t j,
              NDArray<C, 2> panel) {
            ++baseline_reads;
            for (std::size_t a = 0; a < panel.shape()[0]; ++a) {
              for (std::size_t b = 0; b < panel.shape()[1]; ++b) {
                panel.At({a, b}) = value(i + a, j + b, ket / 2, ket % 2);
              }
            }
          },
          [](std::size_t, std::size_t, std::size_t, NDArray<const C, 2>) {});
    }
    for (bool resident : {true, false}) {
#if !defined(AUTOQC_USE_HDF5)
      if (!resident) {
        continue;
      }
#endif
      AO2MOStreamWorkspace<C, 3> workspace(context, version, frames, requests,
                                           budget.GetAllocator(), 1 << 20, 0, 0,
                                           2, 2, 1, resident);
      EXPECT_EQ(budget.Stats().live_bytes, workspace.Layout().backing_bytes);
      EXPECT_EQ(workspace.Layout().admitted_bytes,
                workspace.Layout().backing_bytes + sizeof(workspace));
      const auto allocations = budget.Stats().allocations;
      std::size_t reads = 0;
      std::array<std::size_t, 3> writes{};
      const auto read = [&](std::size_t ket, std::size_t i, std::size_t j,
                            NDArray<C, 2> panel) {
        ++reads;
        for (std::size_t a = 0; a < panel.shape()[0]; ++a) {
          for (std::size_t b = 0; b < panel.shape()[1]; ++b) {
            panel.At({a, b}) = value(i + a, j + b, ket / 2, ket % 2);
          }
        }
      };
      const auto write = [&](std::size_t item, std::size_t row, std::size_t r,
                             std::size_t s, NDArray<const C, 2> block) {
        EXPECT_NE(item, 0);
        for (std::size_t a = 0; a < block.shape()[0]; ++a) {
          for (std::size_t b = 0; b < block.shape()[1]; ++b) {
            C expected{};
            for (std::size_t k = 0; k < 2; ++k) {
              for (std::size_t l = 0; l < 2; ++l) {
                const C left = item == 1 ? vector[k] : identity[k * 2 + r + a];
                const C right = item == 1 ? identity[l * 2 + s + b] : vector[l];
                expected +=
                    std::conj(left) * right * value(row / 2, row % 2, k, l);
              }
            }
            EXPECT_LT(std::abs(block.At({a, b}) - expected), 1e-12);
            ++writes[item];
          }
        }
      };
      if (resident) {
        workspace.Execute(version, 2, read, write);
      }
#if defined(AUTOQC_USE_HDF5)
      else {
        ScratchPolicy policy;
        policy.scope = StorageScope::kRankLocal;
        policy.max_files = 1;
        policy.retention = ScratchRetention::kDelete;
        ScratchSession session(context, SystemAllocator(), AUTOQC_TEST_TMP_DIR,
                               "ao2mo-group", "half", policy);
        const auto id = session.Register("half");
        IOPlan<C, 2> io(SystemAllocator(), 64);
        ExecuteAO2MOOutcore(workspace, version, 2, session, id, io, read,
                            write);
        session.Finish(true);
      }
#endif
      EXPECT_EQ(reads, baseline_reads);
      EXPECT_EQ(writes[1], workspace.Layout().local_rows * 2);
      EXPECT_EQ(writes[2], workspace.Layout().local_rows * 2);
      EXPECT_EQ(budget.Stats().allocations, allocations);
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0);
    auto invalid = requests;
    std::get<0>(invalid[2].coefficients).version.revision = 3;
    const auto allocations = budget.Stats().allocations;
    EXPECT_THROW((AO2MOStreamWorkspace<C, 3>(context, version, frames, invalid,
                                             budget.GetAllocator(), 1 << 20, 0,
                                             0, 2, 2, 1)),
                 ArrayError);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    EXPECT_THROW(
        (AO2MOStreamWorkspace<C, 3>(context, version, frames, requests,
                                    budget.GetAllocator(), 1, 0, 0, 2, 2, 1)),
        ArrayError);
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, FactorTransformsAndSignedBilinearReconstructionMatchAOOracle) {
  using C = std::complex<double>;
  constexpr std::size_t n = 3, aux = 5;
  const AOFrame frame{{}, AoRepresentation::kSpherical, n};
  const AO2MODataVersion version{{}, 7};
  const auto value = [](std::size_t q, std::size_t i, std::size_t j) {
    return .2 + .07 * static_cast<double>(q) +
           .03 * (static_cast<double>(i) + static_cast<double>(j)) +
           .02 * static_cast<double>(i) * static_cast<double>(j);
  };
  std::array<double, aux * n * n> dense{};
  std::array<double, aux * 6> packed{};
  for (std::size_t q = 0; q < aux; ++q) {
    std::size_t pair = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        dense[(q * n + i) * n + j] = value(q, i, j);
        if (j <= i) {
          packed[(aux - 1 - q) * 6 + pair++] = value(q, i, j);
        }
      }
    }
  }
  const auto source = AO2MOFactorSource<double>::Trusted(
      {{dense, {aux, n * n}}, version}, {frame, frame});
  const auto compressed = AO2MOFactorSource<double, true>::Trusted(
      {{packed, {aux, 6}, {-6, 1}, 24}, version}, {frame, frame});
  std::array<std::array<C, 6>, 4> coefficients{};
  for (std::size_t slot = 0; slot < 4; ++slot) {
    for (std::size_t i = 0; i < 6; ++i) {
      coefficients[slot][i] =
          C(.1 + .04 * (static_cast<double>(i) + static_cast<double>(slot)),
            .03 * (2 * static_cast<double>(i) + static_cast<double>(slot)));
    }
  }
  const std::array<std::size_t, 2> two{1, 0};
  const std::array<std::size_t, 1> one{0};
  const auto select = [&](std::size_t slot,
                          std::span<const std::size_t> columns) {
    return AO2MOSelection<C>{
        frame, {{}, slot + 1}, {coefficients[slot], {n, 2}}, columns};
  };
  BudgetAllocator budget(SystemAllocator());
  const auto allocator = budget.GetAllocator();
  AO2MOFactorWorkspace<C> left(source, select(0, two), select(1, one),
                               allocator, 65536, 2, 3);
  AO2MOFactorWorkspace<C> right(compressed, select(2, one), select(3, two),
                                allocator, 65536, 2, 3);
  AO2MOFactorReconstruction<C> product(version, aux, 2, 2, allocator, 65536, 1,
                                       2);
  AO2MOFactorReconstruction<C> adjoint(version, aux, 2, 2, allocator, 65536, 1,
                                       2, AO2MOFactorProduct::kConjugateRight);
  EXPECT_EQ(budget.Stats().live_bytes, left.Bytes() - sizeof(left) +
                                           right.Bytes() - sizeof(right) +
                                           product.Bytes() - sizeof(product) +
                                           adjoint.Bytes() - sizeof(adjoint));
  const auto allocations = budget.Stats().allocations;
  std::array<C, aux * 2> l{}, r{}, from_dense{};
  left.ExecuteInto(source, NDArray<C, 3>(l, {aux, 2, 1}));
  right.ExecuteInto(compressed, NDArray<C, 3>(r, {aux, 1, 2}));
  right.ExecuteInto(source, NDArray<C, 3>(from_dense, {aux, 1, 2}));
  for (std::size_t i = 0; i < r.size(); ++i) {
    EXPECT_NEAR(std::abs(r[i] - from_dense[i]), 0, 1e-12);
  }
  std::array<unsigned, aux * 2> coverage{};
  const auto reads =
      right.Execute(compressed, [&](std::size_t q, std::size_t p, std::size_t s,
                                    NDArray<const C, 2> panel) {
        for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
          for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
            const auto index = q * 2 + (p + i) * 2 + s + j;
            EXPECT_NEAR(std::abs(panel.At({i, j}) - r[index]), 0, 1e-12);
            ++coverage[index];
          }
        }
      });
  EXPECT_EQ(reads, aux * n * n);
  for (auto count : coverage) {
    EXPECT_EQ(count, 1U);
  }
  unsigned callbacks = 0;
  auto invalid_policy = EinsumExecutionPolicy{};
  invalid_policy.max_threads = 0;
  EXPECT_THROW(right.Execute(
                   compressed, [&](auto...) { ++callbacks; }, invalid_policy),
               ArrayError);
  EXPECT_EQ(callbacks, 0U);
  EXPECT_THROW(right.Execute(compressed,
                             [&](auto...) {
                               ++callbacks;
                               throw std::runtime_error("factor sink failure");
                             }),
               std::runtime_error);
  EXPECT_EQ(callbacks, 1U);
  right.ExecuteInto(compressed, NDArray<C, 3>(r, {aux, 1, 2}));
  const std::array<double, aux> weights{1, -.5, 0, 2, -1};
  const AO2MOFactorMatrix<C> lview{{l, {aux, 2}}, version},
      rview{{r, {aux, 2}}, version};
  std::array<C, 4> output{}, conjugated{}, oracle{};
  for (std::size_t p = 0; p < 2; ++p) {
    for (std::size_t s = 0; s < 2; ++s) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          for (std::size_t k = 0; k < n; ++k) {
            for (std::size_t t = 0; t < n; ++t) {
              double eri = 0;
              for (std::size_t q = 0; q < aux; ++q) {
                eri += weights[q] * value(q, i, j) * value(q, k, t);
              }
              oracle[p * 2 + s] += std::conj(coefficients[0][i * 2 + two[p]]) *
                                   coefficients[1][j * 2] *
                                   std::conj(coefficients[2][k * 2]) *
                                   coefficients[3][t * 2 + two[s]] * eri;
            }
          }
        }
      }
    }
  }
  for (int repeat = 0; repeat < 2; ++repeat) {
    std::ranges::fill(output, C(std::numeric_limits<double>::quiet_NaN(), 0));
    product.ExecuteInto(lview, rview, NDArray<C, 2>(output, {2, 2}), weights);
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_NEAR(std::abs(output[i] - oracle[i]), 0, 1e-12);
    }
  }
  adjoint.ExecuteInto(lview, rview, NDArray<C, 2>(conjugated, {2, 2}), weights);
  double distinction = 0;
  for (std::size_t p = 0; p < 2; ++p) {
    for (std::size_t s = 0; s < 2; ++s) {
      C expected{};
      for (std::size_t q = 0; q < aux; ++q) {
        expected += weights[q] * l[q * 2 + p] * std::conj(r[q * 2 + s]);
      }
      EXPECT_NEAR(std::abs(conjugated[p * 2 + s] - expected), 0, 1e-12);
      distinction =
          std::max(distinction, std::abs(expected - oracle[p * 2 + s]));
    }
  }
  EXPECT_GT(distinction, 1e-4);
  const C alpha{.7, .2}, beta{-.4, .1};
  product.ExecuteInto(lview, rview, NDArray<C, 2>(output, {2, 2}), weights, {},
                      alpha, beta);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(std::abs(output[i] - (alpha + beta) * oracle[i]), 0, 1e-12);
  }
  const auto saved = output;
  auto stale = rview;
  ++stale.decomposition.revision;
  EXPECT_THROW(product.ExecuteInto(lview, stale, NDArray<C, 2>(output, {2, 2})),
               ArrayError);
  auto invalid_weights = weights;
  invalid_weights[3] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(product.ExecuteInto(lview, rview, NDArray<C, 2>(output, {2, 2}),
                                   invalid_weights),
               ArrayError);
  EXPECT_EQ(output, saved);
  EXPECT_THROW(product.ExecuteInto(lview, rview, NDArray<C, 2>(l, {2, 2})),
               ArrayError);
  const auto changed = AO2MOFactorSource<double>::Trusted(
      {{dense, {aux, n * n}}, {{}, 8}}, {frame, frame});
  const auto saved_l = l;
  EXPECT_THROW(left.ExecuteInto(changed, NDArray<C, 3>(l, {aux, 2, 1})),
               ArrayError);
  EXPECT_EQ(l, saved_l);
  std::ranges::fill(l, C(std::numeric_limits<double>::quiet_NaN(), 0));
  product.ExecuteInto(lview, rview, NDArray<C, 2>(output, {2, 2}), weights, {},
                      C{}, C{2});
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(output[i], C{2} * saved[i]);
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_THROW((AO2MOFactorWorkspace<C>(source, select(0, two), select(1, one),
                                        allocator, 1)),
               ArrayError);
  EXPECT_THROW((AO2MOFactorReconstruction<C>(version, aux, 2, 2, allocator, 1)),
               ArrayError);
}

TEST(AO2MO, PackedFactorPanelsPreserveNegativeStridesAndDiagonalCrossings) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 4};
  std::array<double, 20> physical{};
  for (std::size_t q = 0; q < 2; ++q) {
    std::size_t pair = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        physical[19 - q * 10 - pair++] =
            static_cast<double>(100 * q + 10 * i + j);
      }
    }
  }
  const auto source = AO2MOFactorSource<double, true>::Trusted(
      {{physical, {2, 10}, {-10, -1}, 19}, {{}, 1}}, {frame, frame});
  std::array<std::complex<double>, 32> storage{};
  for (std::size_t q = 0; q < 2; ++q) {
    for (std::size_t mu = 0; mu <= 4; ++mu) {
      for (std::size_t nu = 0; nu <= 4; ++nu) {
        const NDArray<std::complex<double>, 2> output(storage, {4 - mu, 4 - nu},
                                                      {-8, -2}, 30);
        source.ReadPanelInto(q, mu, nu, output);
        for (std::size_t i = mu; i < 4; ++i) {
          for (std::size_t j = nu; j < 4; ++j) {
            EXPECT_EQ(output.At({i - mu, j - nu}),
                      std::complex<double>(100 * q + 10 * std::max(i, j) +
                                           std::min(i, j)));
          }
        }
      }
    }
  }
  const auto saved = storage;
  EXPECT_THROW(source.ReadPanelInto(
                   2, 0, 0, NDArray<std::complex<double>, 2>(storage, {4, 4})),
               ArrayError);
  EXPECT_EQ(storage, saved);
  EXPECT_THROW(
      source.ReadPanelInto(0, 0, 0, NDArray<double, 2>(physical, {4, 4})),
      ArrayError);
}

TEST(AO2MO, AuxiliaryMetricWhiteningMatchesIndependentInverse) {
  using C = std::complex<double>;
  const std::array<double, 4> metric{4, 1, 1, 3};
  const AO2MODataVersion version{{}, 21};
  std::array<C, 10> raw{};
  for (std::size_t i = 0; i < raw.size(); ++i) {
    raw[i] = C(.2 + .07 * static_cast<double>(i),
               -.1 + .03 * static_cast<double>(i));
  }
  const NDArray<const C, 2> integrals(raw, {2, 5}, {-5, 1}, 5, true);
  for (const auto method :
       {Whitening::kCholesky, Whitening::kCanonical, Whitening::kSymmetric}) {
    BudgetAllocator budget(SystemAllocator());
    AO2MOMetricWorkspace<C> workspace({metric, {2, 2}}, version,
                                      budget.GetAllocator(), 65536,
                                      {.method = method}, 2);
    EXPECT_EQ(workspace.Report().rank, 2U);
    EXPECT_EQ(workspace.Version(), version);
    EXPECT_EQ(budget.Stats().live_bytes, workspace.Bytes() - sizeof(workspace));
    EXPECT_GT(workspace.PreparationBytes(), workspace.Bytes());
    const auto allocations = budget.Stats().allocations;
    std::array<C, 10> factors{};
    const NDArray<C, 2> output(factors, {2, 5}, {-5, 1}, 5);
    for (int repeat = 0; repeat < 2; ++repeat) {
      workspace.ExecuteInto(integrals, output);
      for (std::size_t i = 0; i < 5; ++i) {
        for (std::size_t j = 0; j < 5; ++j) {
          const auto ai = std::conj(raw[5 + i]), bi = std::conj(raw[i]);
          const auto aj = std::conj(raw[5 + j]), bj = std::conj(raw[j]);
          const C expected =
              (3. * ai * aj - ai * bj - bi * aj + 4. * bi * bj) / 11.;
          const C actual = output.At({0, i}) * output.At({0, j}) +
                           output.At({1, i}) * output.At({1, j});
          EXPECT_NEAR(std::abs(actual - expected), 0, 1e-12);
        }
      }
    }
    const auto saved = factors;
    auto invalid = EinsumExecutionPolicy{};
    invalid.max_threads = 0;
    EXPECT_THROW(workspace.ExecuteInto(integrals, output, invalid), ArrayError);
    EXPECT_EQ(factors, saved);
    EXPECT_THROW(workspace.ExecuteInto(integrals, NDArray<C, 2>(raw, {2, 5})),
                 ArrayError);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    EXPECT_THROW((AO2MOMetricWorkspace<C>(
                     {metric, {2, 2}}, version, budget.GetAllocator(),
                     workspace.PreparationBytes() - 1, {.method = method}, 2)),
                 ArrayError);
  }
  BudgetAllocator budget(SystemAllocator());
  const std::array<double, 4> dependent{4, 0, 0, 0};
  AO2MOMetricWorkspace<double> reduced({dependent, {2, 2}}, version,
                                       budget.GetAllocator(), 65536,
                                       {.method = Whitening::kCanonical,
                                        .absolute_cutoff = 1e-10,
                                        .relative_cutoff = 0},
                                       2);
  EXPECT_EQ(reduced.Report().rank, 1U);
  const std::array<double, 6> rhs{2, 4, 6, 9, 8, 7};
  std::array<double, 3> result{};
  reduced.ExecuteInto(NDArray<const double, 2>(rhs, {2, 3}),
                      NDArray<double, 2>(result, {1, 3}));
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      EXPECT_NEAR(result[i] * result[j], rhs[i] * rhs[j] / 4., 1e-12);
    }
  }
  const auto live = budget.Stats().live_bytes;
  for (const auto bad : {std::array<double, 4>{1, 0, 0, -1},
                         std::array<double, 4>{1, 1, 0, 1}}) {
    EXPECT_THROW((AO2MOMetricWorkspace<double>(
                     {bad, {2, 2}}, version, budget.GetAllocator(), 65536, {})),
                 ArrayError);
    EXPECT_EQ(budget.Stats().live_bytes, live);
  }
  EXPECT_THROW((AO2MOMetricWorkspace<double>({dependent, {2, 2}}, version,
                                             budget.GetAllocator(), 65536,
                                             {.method = Whitening::kCholesky})),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live);
  AO2MOMetricWorkspace<double> empty(NDArray<const double, 2>({}, {0, 0}),
                                     version, budget.GetAllocator(), 65536, {});
  EXPECT_EQ(empty.Report().rank, 0U);
  empty.ExecuteInto(NDArray<const double, 2>({}, {0, 3}),
                    NDArray<double, 2>({}, {0, 3}));
}

TEST(AO2MO, StreamedMetricApplicationCommutesWithMOPairTransform) {
  using C = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  const auto allocator = budget.GetAllocator();
  const AO2MODataVersion version{{}, 31};
  const std::array<double, 4> metric{4, 1, 1, 3};
  AO2MOMetricWorkspace<double> ao_metric({metric, {2, 2}}, version, allocator,
                                         65536,
                                         {.method = Whitening::kCholesky}, 3);
  AO2MOMetricWorkspace<C> mo_metric({metric, {2, 2}}, version, allocator, 65536,
                                    {.method = Whitening::kCholesky}, 4);
  const auto raw = [](std::size_t q, std::size_t mu, std::size_t nu) {
    return .2 + .1 * static_cast<double>(q) + .03 * static_cast<double>(mu) -
           .07 * static_cast<double>(nu);
  };
  std::array<double, 8> ao_raw{}, ao_white{};
  for (std::size_t q = 0; q < 2; ++q) {
    for (std::size_t mu = 0; mu < 2; ++mu) {
      for (std::size_t nu = 0; nu < 2; ++nu) {
        ao_raw[q * 4 + mu * 2 + nu] = raw(q, mu, nu);
      }
    }
  }
  ao_metric.ExecuteInto(NDArray<const double, 2>(ao_raw, {2, 4}),
                        NDArray<double, 2>(ao_white, {2, 4}));
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  const auto source = AO2MOFactorSource<double>::Trusted(
      {{ao_white, {2, 4}}, version}, {frame, frame});
  const std::array<C, 6> a{C{1, .2},   C{.3, -.4}, C{.5, .1},
                           C{-.2, .3}, C{1, .1},   C{.4, -.1}};
  const std::array<double, 4> b{1, .2, -.3, .8};
  const std::array<std::size_t, 3> lc{2, 0, 1};
  const std::array<std::size_t, 2> rc{1, 0};
  const AO2MOSelection<C> left{frame, version, {a, {2, 3}}, lc};
  const AO2MOSelection<double> right{frame, version, {b, {2, 2}}, rc};
  AO2MOFactorWorkspace<C> transform(source, left, right, allocator, 65536, 2,
                                    2);
  std::array<C, 12> expected{};
  transform.ExecuteInto(source, NDArray<C, 3>(expected, {2, 3, 2}));
  const auto allocations = budget.Stats().allocations;
  std::array<unsigned, 12> visits{};
  std::size_t reads = 0;
  const auto read = [&](std::size_t first, NDArray<C, 2> panel) {
    EXPECT_LE(panel.shape()[1], 4U);
    for (std::size_t q = 0; q < 2; ++q) {
      for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
        C value{};
        const auto p = (first + j) / 2, r = (first + j) % 2;
        for (std::size_t mu = 0; mu < 2; ++mu) {
          for (std::size_t nu = 0; nu < 2; ++nu) {
            value += std::conj(a[mu * 3 + lc[p]]) * raw(q, mu, nu) *
                     b[nu * 2 + rc[r]];
          }
        }
        panel.At({q, j}) = value;
        ++reads;
      }
    }
  };
  const auto write = [&](std::size_t first, NDArray<const C, 2> block) {
    for (std::size_t q = 0; q < 2; ++q) {
      for (std::size_t j = 0; j < block.shape()[1]; ++j) {
        const auto index = q * 6 + first + j;
        EXPECT_NEAR(std::abs(block.At({q, j}) - expected[index]), 0, 1e-12);
        ++visits[index];
      }
    }
  };
  for (int repeat = 0; repeat < 2; ++repeat) {
    mo_metric.Execute(6, read, write);
  }
  EXPECT_EQ(reads, 24U);
  for (const auto count : visits) {
    EXPECT_EQ(count, 2U);
  }
  auto invalid = EinsumExecutionPolicy{};
  invalid.max_threads = 0;
  EXPECT_THROW(mo_metric.Execute(6, read, write, invalid), ArrayError);
  EXPECT_EQ(reads, 24U);
  mo_metric.Execute(0, read, write);
  EXPECT_EQ(reads, 24U);
  EXPECT_THROW(
      mo_metric.Execute(std::numeric_limits<std::size_t>::max(), read, write),
      ArrayError);
  EXPECT_EQ(reads, 24U);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(AO2MO, GeneralComplexFactorsAndEmptyAuxiliaryDomain) {
  using C = std::complex<double>;
  const AOFrame frame{{}, AoRepresentation::kSpherical, 1};
  const AO2MODataVersion version{{}, 1};
  std::array<C, 3> values{C{1, 2}, C{3, -1}, C{-.2, .7}};
  const auto source = AO2MOFactorSource<C>::Trusted({{values, {3, 1}}, version},
                                                    {frame, frame});
  const std::array<double, 1> a{2};
  const std::array<C, 1> b{C{1, -1}};
  const std::array<std::size_t, 1> column{0};
  const AO2MOSelection<double> left{frame, version, {a, {1, 1}}, column};
  const AO2MOSelection<C> right{frame, version, {b, {1, 1}}, column};
  BudgetAllocator budget(SystemAllocator());
  AO2MOFactorWorkspace<C> work(source, left, right, budget.GetAllocator(),
                               65536, 2, 2);
  std::array<C, 3> result{};
  work.ExecuteInto(source, NDArray<C, 3>(result, {3, 1, 1}));
  for (std::size_t q = 0; q < 3; ++q) {
    EXPECT_EQ(result[q], 2. * values[q] * b[0]);
  }
  EXPECT_THROW((AO2MOFactorSource<C, true>::Trusted({{values, {3, 1}}, version},
                                                    {frame, frame})),
               ArrayError);
  const auto empty = AO2MOFactorSource<double>::Trusted(
      {{std::span<const double>{}, {0, 1}}, version}, {frame, frame});
  AO2MOFactorWorkspace<C> empty_work(empty, left, right, budget.GetAllocator(),
                                     65536, 2, 2);
  EXPECT_EQ(empty_work.ExecuteInto(empty, NDArray<C, 3>({}, {0, 1, 1})), 0);
  AO2MOFactorReconstruction<C> reconstruct(version, 0, 1, 1,
                                           budget.GetAllocator(), 65536);
  const AO2MOFactorMatrix<double> empty_factors{
      {std::span<const double>{}, {0, 1}}, version};
  std::array<C, 1> zero{C{std::numeric_limits<double>::quiet_NaN(), 0}};
  reconstruct.ExecuteInto(empty_factors, empty_factors,
                          NDArray<C, 2>(zero, {1, 1}));
  EXPECT_EQ(zero[0], C{});
}

#if defined(AUTOQC_USE_HDF5)
TEST(AO2MO, FactorSinkStreamsStridedBlocksToRankLocalHdf) {
  using C = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    BudgetAllocator budget(SystemAllocator());
    const auto allocator = budget.GetAllocator();
    const auto auxiliary =
        context.Size() > 1 && context.Rank() == context.Size() - 1
            ? std::size_t{0}
            : std::size_t{5};
    const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
    const AO2MODataVersion version{{}, 11};
    std::array<double, 20> factors{};
    for (std::size_t i = 0; i < factors.size(); ++i) {
      factors[i] = .1 + .03 * static_cast<double>(i);
    }
    const auto source = AO2MOFactorSource<double>::Trusted(
        {{factors, {auxiliary, 4}}, version}, {frame, frame});
    const std::array<C, 6> a{C{1, .2},   C{.3, -.4}, C{.5, .1},
                             C{-.2, .3}, C{1, .1},   C{.4, -.1}};
    const std::array<double, 4> b{1, .2, -.3, .8};
    const std::array<std::size_t, 3> left_columns{2, 0, 1};
    const std::array<std::size_t, 2> right_columns{1, 0};
    const AO2MOSelection<C> left{frame, version, {a, {2, 3}}, left_columns};
    const AO2MOSelection<double> right{
        frame, version, {b, {2, 2}}, right_columns};
    AO2MOFactorWorkspace<C> workspace(source, left, right, allocator, 65536, 2,
                                      3);
    IOPlan<C, 3> io(allocator, 64);
    EXPECT_EQ(io.Capacity(), 2U);
    ScratchPolicy policy;
    policy.scope = StorageScope::kRankLocal;
    policy.max_files = 1;
    policy.retention = ScratchRetention::kDelete;
    ScratchSession session(context, allocator, AUTOQC_TEST_TMP_DIR,
                           "ao2mo-factors", "factors", policy);
    const auto id = session.Register("factors");
    struct Dataset {
      HdfDataset<C, 3> data;
      Dataset(ScratchFile& file, std::size_t count, bool create)
          : data(create ? file.Create<C, 3>("factors", {{count, 3, 2}})
                        : file.Open<C, 3>("factors")) {}
    };
    {
      auto file = session.Open(id, HdfFileMode::kCreateExclusive, 11);
      std::optional<Dataset> dataset;
      context.Validate([&] { dataset.emplace(file, auxiliary, true); });
      context.Validate([&] {
        const auto allocations = budget.Stats().allocations;
        std::size_t written = 0;
        workspace.Execute(
            source, [&](std::size_t q, std::size_t p, std::size_t r,
                        NDArray<const C, 2> block) {
              const NDArray<const C, 3> slab(
                  block.Storage(), {1, block.shape()[0], block.shape()[1]},
                  {0, block.strides()[0], block.strides()[1]}, block.Origin());
              dataset->data.WriteBlock({q, p, r}, slab, io);
              written += block.Size();
            });
        EXPECT_EQ(written, auxiliary * 6);
        EXPECT_EQ(budget.Stats().allocations, allocations);
        dataset->data.Close();
      });
      dataset.reset();
      file.Flush();
      file.Close();
    }
    {
      auto file = session.Open(id, HdfFileMode::kReadOnly);
      context.Require(file.File().Generation() == 11, ArrayErrorCode::kLayout);
      std::optional<Dataset> dataset;
      context.Validate([&] { dataset.emplace(file, auxiliary, false); });
      context.Validate([&] {
        EXPECT_EQ(dataset->data.Describe().shape, workspace.Shape());
        const auto allocations = budget.Stats().allocations;
        double error2 = 0, reference2 = 0, max_error = 0;
        std::array<C, 2> values{};
        for (std::size_t q = 0; q < auxiliary; ++q) {
          for (std::size_t p = 0; p < 3; ++p) {
            dataset->data.ReadBlockInto({q, p, 0},
                                        NDArray<C, 3>(values, {1, 1, 2}), io);
            for (std::size_t r = 0; r < 2; ++r) {
              C expected{};
              for (std::size_t mu = 0; mu < 2; ++mu) {
                for (std::size_t nu = 0; nu < 2; ++nu) {
                  expected += std::conj(a[mu * 3 + left_columns[p]]) *
                              factors[q * 4 + mu * 2 + nu] *
                              b[nu * 2 + right_columns[r]];
                }
              }
              error2 += std::norm(values[r] - expected);
              reference2 += std::norm(expected);
              max_error = std::max(max_error, std::abs(values[r] - expected));
            }
          }
        }
        EXPECT_LT(max_error, 1e-12);
        EXPECT_LT(std::sqrt(error2 / std::max(reference2, 1.)), 1e-12);
        EXPECT_EQ(budget.Stats().allocations, allocations);
        dataset->data.Close();
      });
      dataset.reset();
      file.Close();
    }
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
}
#endif

#if defined(AUTOQC_USE_LIBCINT)
TEST(AO2MO, DensityFittingShellSourceMatchesPyscfAndWhitening) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1)
                            .Basis("sto-3g")
                            .Build();
  BudgetAllocator budget(SystemAllocator());
  GtoDFWorkspace<> source(molecule.View(), molecule.View(),
                          budget.GetAllocator(), 1UZ << 20);
  EXPECT_EQ(source.PrimaryFrame(),
            MakeAOFrame(molecule.View(), AoRepresentation::kSpherical));
  EXPECT_EQ(source.AuxiliaryFrame(), source.PrimaryFrame());
  EXPECT_EQ(budget.Stats().live_bytes, source.Bytes() - sizeof(source));
  auto invalid = molecule.View();
  ASSERT_EQ(invalid.bases.size(), 1U);
  std::array<BasisView, 1> altered_basis{invalid.bases[0]};
  altered_basis[0].identity.value_hash[0] ^= 1;
  invalid.bases = altered_basis;
  const auto live_before_rejection = budget.Stats().live_bytes;
  EXPECT_THROW(
      (GtoDFWorkspace<>(invalid, invalid, budget.GetAllocator(), 1UZ << 20)),
      ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live_before_rejection);

  const auto allocations = budget.Stats().allocations;
  // PySCF2.14 int2c2e/aux_e2 using repository sto-3g.1.nw, H2 at1angstrom.
  const std::array<double, 4> expected_metric{
      39.93257023532303, 33.930386100104286, 33.930386100104286,
      39.93257023532303};
  const std::array<double, 8> expected_three{
      5.141453815082426,  2.2731013547914696, 2.2731013547914696,
      3.958643322233492,  3.958643322233492,  2.2731013547914696,
      2.2731013547914696, 5.141453815082426};
  std::array<double, 4> metric{};
  std::array<double, 8> three{};
  for (std::size_t q = 0; q < 2; ++q) {
    for (std::size_t r = 0; r < 2; ++r) {
      source.MetricShellInto(
          q, r,
          NDArray<double, 2>(std::span(metric).subspan(q * 2 + r, 1), {1, 1}));
    }
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        source.ThreeCenterShellInto(
            q, i, j,
            NDArray<double, 3>(std::span(three).subspan(q * 4 + i * 2 + j, 1),
                               {1, 1, 1}));
      }
    }
  }
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(metric[i], expected_metric[i], 1e-10);
  }
  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(three[i], expected_three[i], 1e-11);
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  const auto saved = three;
  EXPECT_THROW(source.ThreeCenterShellInto(
                   2, 0, 0, NDArray<double, 3>(three, {1, 1, 1})),
               ArrayError);
  EXPECT_EQ(three, saved);
  AO2MOMetricWorkspace<double> whitening({metric, {2, 2}}, {{}, 1},
                                         budget.GetAllocator(), 65536,
                                         {.method = Whitening::kCholesky}, 2);
  std::array<double, 8> factors{};
  whitening.ExecuteInto(NDArray<const double, 2>(three, {2, 4}),
                        NDArray<double, 2>(factors, {2, 4}));
  std::array<double, 4> streamed_metric{};
  source.MetricInto({streamed_metric, {2, 2}, {-2, -1}, 3});
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(streamed_metric[3 - i], expected_metric[i], 1e-10);
  }
  std::array<double, 8> streamed{};
  const auto before_stream = budget.Stats().allocations;
  whitening.Execute(
      4,
      [&](std::size_t first, NDArray<double, 2> panel) {
        source.ReadPairPanelInto(first, panel);
      },
      [&](std::size_t first, NDArray<const double, 2> panel) {
        for (std::size_t q = 0; q < 2; ++q) {
          for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
            streamed[q * 4 + first + j] = panel.At({q, j});
          }
        }
      });
  EXPECT_EQ(budget.Stats().allocations, before_stream);
  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(streamed[i], factors[i], 1e-12);
  }
  std::array<double, 6> panel{};
  source.ReadPairPanelInto(1, {panel, {2, 3}, {-3, -1}, 5});
  for (std::size_t q = 0; q < 2; ++q) {
    for (std::size_t j = 0; j < 3; ++j) {
      EXPECT_NEAR(panel[5 - q * 3 - j], expected_three[q * 4 + j + 1], 1e-11);
    }
  }
  const auto saved_panel = panel;
  EXPECT_THROW(source.ReadPairPanelInto(2, {panel, {2, 3}}), ArrayError);
  EXPECT_EQ(panel, saved_panel);
  using Complex = std::complex<double>;
  const std::array<Complex, 4> coefficients{Complex{.3, .2}, Complex{-.7, .1},
                                            Complex{.8, -.4}, Complex{.1, .6}};
  const std::array<std::size_t, 1> left_columns{1};
  const std::array<std::size_t, 2> right_columns{1, 0};
  const AO2MOSelection<Complex> left{
      source.PrimaryFrame(), {{}, 1}, {coefficients, {2, 2}}, left_columns};
  const AO2MOSelection<Complex> right{
      source.PrimaryFrame(), {{}, 1}, {coefficients, {2, 2}}, right_columns};
  AO2MOPairWorkspace<Complex> transform(left, right, budget.GetAllocator(),
                                        65536, 1);
  std::array<Complex, 4> raw_mo{}, expected_mo{};
  const auto before_transform = budget.Stats().allocations;
  transform.Execute(
      2,
      [&](std::size_t q, std::size_t mu, std::size_t nu,
          NDArray<Complex, 2> block) {
        source.ReadPanelInto(q, mu, nu, block);
      },
      [&](std::size_t q, std::size_t i, std::size_t j,
          NDArray<const Complex, 2> block) {
        EXPECT_EQ(i, 0U);
        raw_mo[q * 2 + j] = block.At({0, 0});
      });
  EXPECT_EQ(budget.Stats().allocations, before_transform);
  for (std::size_t q = 0; q < 2; ++q) {
    for (std::size_t j = 0; j < 2; ++j) {
      for (std::size_t mu = 0; mu < 2; ++mu) {
        for (std::size_t nu = 0; nu < 2; ++nu) {
          expected_mo[q * 2 + j] += std::conj(coefficients[mu * 2 + 1]) *
                                    coefficients[nu * 2 + right_columns[j]] *
                                    expected_three[q * 4 + mu * 2 + nu];
        }
      }
      EXPECT_NEAR(std::abs(raw_mo[q * 2 + j] - expected_mo[q * 2 + j]), 0.,
                  1e-11);
    }
  }
  const auto saved_mo = raw_mo;
  EXPECT_THROW(
      source.ReadPanelInto(2, 0, 0, NDArray<Complex, 2>(raw_mo, {2, 2})),
      ArrayError);
  EXPECT_EQ(raw_mo, saved_mo);
  AO2MODFResidentWorkspace<Complex> df(
      molecule.View(), molecule.View(), left, right, {{}, 1},
      budget.GetAllocator(), 1UZ << 20, {.method = Whitening::kCholesky}, 1);
  ASSERT_EQ(df.Shape(), (std::array<std::size_t, 2>{2, 2}));
  EXPECT_LE(df.Bytes(), df.PreparationBytes());
  EXPECT_GT(df.ExternalBytes(), 0U);
  EXPECT_LE(df.PreparationBytes() + df.ExternalBytes(), 1UZ << 20);
  std::array<Complex, 4> mo_factors{};
  const auto before_df = budget.Stats().allocations;
  df.ExecuteInto({mo_factors, {2, 2}});
  df.ExecuteInto({mo_factors, {2, 2}});
  EXPECT_EQ(budget.Stats().allocations, before_df);
  const auto saved_factors = mo_factors;
  EXPECT_THROW(df.ExecuteInto({mo_factors, {1, 4}}), ArrayError);
  EXPECT_EQ(mo_factors, saved_factors);
  const auto live_df = budget.Stats().live_bytes;
  EXPECT_THROW(
      (AO2MODFResidentWorkspace<Complex>(
          molecule.View(), molecule.View(), left, right, {{}, 1},
          budget.GetAllocator(), 1, {.method = Whitening::kCholesky}, 1)),
      ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live_df);
  const double determinant = metric[0] * metric[3] - metric[1] * metric[2];
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      const Complex expected =
          (metric[3] * expected_mo[i] * expected_mo[j] -
           metric[1] * expected_mo[i] * expected_mo[2 + j] -
           metric[2] * expected_mo[2 + i] * expected_mo[j] +
           metric[0] * expected_mo[2 + i] * expected_mo[2 + j]) /
          determinant;
      EXPECT_NEAR(std::abs(mo_factors[i] * mo_factors[j] +
                           mo_factors[2 + i] * mo_factors[2 + j] - expected),
                  0., 1e-11);
    }
  }
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      const double expected = (metric[3] * three[i] * three[j] -
                               metric[1] * three[i] * three[4 + j] -
                               metric[2] * three[4 + i] * three[j] +
                               metric[0] * three[4 + i] * three[4 + j]) /
                              determinant;
      EXPECT_NEAR(factors[i] * factors[j] + factors[4 + i] * factors[4 + j],
                  expected, 1e-12);
    }
  }
  EXPECT_THROW((GtoDFWorkspace<>(molecule.View(), molecule.View(),
                                 budget.GetAllocator(), 1)),
               ArrayError);
}
TEST(AO2MO, DensityFittingAngularShellsMatchPyscf) {
  const auto primary =
      Mole::Create().Atom("O", 0, 0, 0).Basis("cc-pvdz").Build();
  const auto auxiliary =
      Mole::Create().Atom("He", .3, .2, .1).Basis("cc-pvdz").Build();
  BudgetAllocator budget(SystemAllocator());
  GtoDFWorkspace<> source(primary.View(), auxiliary.View(),
                          budget.GetAllocator(), 1UZ << 20, 6);
  ASSERT_EQ(source.PrimaryOffsets().size(), 4U);
  ASSERT_EQ(source.AuxiliaryOffsets().size(), 3U);
  // Independent PySCF2.14 with the same repository cc-pvdz.1.nw.
  const std::array<double, 90> expected{
      -0.03457408876643297,   0.32748844908271557,   0.005759155298289793,
      -0.009105465803585627,  0.23929475835131317,   0.004954645548488324,
      0.005759155298289793,   -0.042284390602758445, -0.08100575951720647,
      0.004954645548488324,   -0.02483652055087326,  -0.047171571407770146,
      -0.21578905789763952,   0.03370788018154009,   -0.052270549738546564,
      -0.15967387324622265,   0.016486485325116575,  -0.03188642441240885,
      -0.017287044383216484,  0.005759155298289793,  0.3188497161352809,
      -0.0045527329017928135, 0.004954645548488324,  0.23186279002858068,
      0.36511887904869916,    0.10481543184064496,   0.01249867310977098,
      0.26913129278103803,    0.06662153582552513,   0.010141893824540223,
      0.41730896290013525,    -0.028635719285915625, 0.011607917687693372,
      0.2965498366045121,     -0.004936349646958342, 0.009516526401046128,
      0.011607917687693372,   -0.009545239761971877, 0.38635451573295293,
      0.009516526401046128,   -0.001645449882319448, 0.2711724328683891,
      0.0337078801815401,     -0.24387895804892296,  -0.03484703315903105,
      0.016486485325116575,   -0.17341261101715313,  -0.021257616274939238,
      -0.030169050228678093,  0.011607917687693372,  -0.08100575951720645,
      -0.017947385752791273,  0.009516526401046128,  -0.047171571407770146,
      -0.1107538013211623,    -0.39145629907051116,  -0.010311905233353107,
      -0.07079065198215241,   -0.2749820492187647,   -0.008150967935235913,
      -0.030169050228678097,  -0.042284390602758445, 0.026778857063697162,
      -0.017947385752791273,  -0.02483652055087326,  0.021534522496068634,
      0.026778857063697162,   0.44024682402340476,   -0.0083575658658684,
      0.021534522496068634,   0.3055254798203085,    -0.0008116266509939908,
      0.04107366635768139,    0.027382444238454266,  0.47894865036001677,
      0.02761479830311468,    0.01840986553540979,   0.3291210608694909,
      0.46256253824315235,    0.026778857063697162,  -0.0125363487988026,
      0.32347091523369903,    0.021534522496068634,  -0.0012174399764909862,
      -0.04139363518068085,   0.02561630029361478,   0.011157857109873798,
      -0.02421115312737917,   0.014751063366043688,  0.008972717706695277};
  std::array<double, 90> actual{};
  const auto allocations = budget.Stats().allocations;
  source.ThreeCenterShellInto(1, 2, 1, NDArray<double, 3>(actual, {3, 5, 6}));
  for (std::size_t i = 0; i < 90; ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-11);
  }
  // Reuse all auxiliary p functions, then replace the cache with a tail panel.
  const auto aux_start = source.AuxiliaryOffsets()[1];
  const auto mu_start = source.PrimaryOffsets()[2];
  const auto nu_start = source.PrimaryOffsets()[1];
  std::array<double, 30> cached_panel{};
  for (std::size_t q = 0; q < 3; ++q) {
    source.ReadPanelInto(
        aux_start + q, mu_start, nu_start,
        NDArray<double, 2>(cached_panel, {5, 6}, {-6, -1}, 29));
    for (std::size_t i = 0; i < 30; ++i) {
      EXPECT_NEAR(cached_panel[29 - i], expected[q * 30 + i], 1e-11);
    }
  }
  source.ReadPanelInto(aux_start + 1, mu_start + 1, nu_start + 2,
                       NDArray<double, 2>(cached_panel, {3, 2}));
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_NEAR(cached_panel[i * 2 + j], expected[30 + (i + 1) * 6 + j + 2],
                  1e-11);
    }
  }
  source.ReadPanelInto(aux_start, mu_start, nu_start,
                       NDArray<double, 2>(cached_panel, {5, 6}));
  for (std::size_t i = 0; i < 30; ++i) {
    EXPECT_NEAR(cached_panel[i], expected[i], 1e-11);
  }
  // Square interval crosses p/d shell boundary. Complete both off-diagonal
  // shell blocks without assuming any symmetry of the transformed MO pairs.
  std::array<double, 36> square_panel{};
  for (std::size_t q = 0; q < 3; ++q) {
    source.ReadPanelInto(aux_start + q, nu_start + 4, nu_start + 4,
                         NDArray<double, 2>(square_panel, {6, 6}));
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        const auto value = expected[q * 30 + i * 6 + j + 4];
        EXPECT_NEAR(square_panel[(i + 2) * 6 + j], value, 1e-11);
        EXPECT_NEAR(square_panel[j * 6 + i + 2], value, 1e-11);
      }
    }
  }
  const auto saved = actual;
  EXPECT_THROW(source.ThreeCenterShellInto(
                   1, 2, 1, NDArray<double, 3>(actual, {3, 6, 5})),
               ArrayError);
  EXPECT_EQ(actual, saved);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(AO2MO, CartesianDFFactorsWithDAndFShellsMatchPyscf) {
  const auto primary =
      Mole::Create().Atom("O", 0, 0, 0).Basis("cc-pvtz").Build();
  const auto auxiliary =
      Mole::Create().Atom("He", .3, .2, .1).Basis("cc-pvtz").Build();
  const auto frame = MakeAOFrame(primary.View(), AoRepresentation::kCartesian);
  ASSERT_EQ(frame.dimension, 35U);
  ASSERT_EQ(
      MakeAOFrame(auxiliary.View(), AoRepresentation::kCartesian).dimension,
      15U);
  std::array<double, 70> c{};
  std::array<double, 105> d{};
  for (std::size_t i = 0; i < 35; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      c[i * 2 + j] =
          static_cast<double>(static_cast<int>((7 * i + 3 * j) % 13) - 6) / 13.;
    }
    for (std::size_t j = 0; j < 3; ++j) {
      d[i * 3 + j] =
          static_cast<double>(static_cast<int>((5 * i + 2 * j + 1) % 11) - 5) /
          11.;
    }
  }
  const std::array<std::size_t, 2> lc{0, 1};
  const std::array<std::size_t, 3> rc{0, 1, 2};
  const AO2MOSelection<double> left{frame, {{}, 1}, {c, {35, 2}}, lc};
  const AO2MOSelection<double> right{frame, {{}, 2}, {d, {35, 3}}, rc};
  // PySCF2.14, same repository basis. Normalize Cartesian AOs using independent
  // overlap diagonals; full s1 3c -> direct MO sum -> auxiliary Cholesky solve.
  const std::array<double, 36> expected{
      2.2273356808917852,    -0.022206836066218285, -1.0897614751777593,
      1.1843106671450747,    -0.38517026501049606,  -1.1912311733189462,
      -0.022206836066218285, 0.06303401458092651,   0.04974272197402403,
      -0.108516920785192,    0.017310766131742504,  0.09262096833676763,
      -1.0897614751777593,   0.04974272197402403,   0.7275784678983747,
      -0.7002191272331607,   0.18913003139464094,   0.6633640848090254,
      1.1843106671450747,    -0.108516920785192,    -0.7002191272331607,
      0.9043629086069427,    -0.2358067950210441,   -0.8048492896373377,
      -0.38517026501049606,  0.017310766131742504,  0.18913003139464094,
      -0.2358067950210441,   0.08699467463011903,   0.24318800483856365,
      -1.1912311733189462,   0.09262096833676763,   0.6633640848090254,
      -0.8048492896373377,   0.24318800483856365,   0.7944632240750805};
  BudgetAllocator budget(SystemAllocator());
  for (const std::size_t tile : {8UZ, 64UZ}) {
    AO2MODFResidentWorkspace<double, AoRepresentation::kCartesian> workspace(
        primary.View(), auxiliary.View(), left, right, {{}, 1},
        budget.GetAllocator(), 16UZ << 20, {.method = Whitening::kCholesky},
        tile);
    ASSERT_EQ(workspace.Shape(), (std::array<std::size_t, 2>{15, 6}));
    std::array<double, 90> factors{};
    const auto allocations = budget.Stats().allocations;
    workspace.ExecuteInto({factors, {15, 6}});
    EXPECT_EQ(budget.Stats().allocations, allocations);
    double max_error = 0, norm_error = 0, norm_reference = 0;
    for (std::size_t i = 0; i < 6; ++i) {
      for (std::size_t j = 0; j < 6; ++j) {
        double actual = 0;
        for (std::size_t q = 0; q < 15; ++q) {
          actual += factors[q * 6 + i] * factors[q * 6 + j];
        }
        const auto reference = expected[i * 6 + j];
        const auto error = actual - reference;
        max_error = std::max(max_error, std::abs(error));
        norm_error += error * error;
        norm_reference += reference * reference;
      }
    }
    EXPECT_LT(max_error, 1e-10);
    EXPECT_LT(std::sqrt(norm_error / norm_reference), 1e-11);
    msg::println("Cartesian DF tile={} max_abs={} normalized_norm={}", tile,
                 max_error, std::sqrt(norm_error / norm_reference));
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
}

TEST(AO2MO, DistributedDFRoutesIntegralFactorsBeforeWhitening) {
  using C = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1)
                         .Basis("sto-3g")
                         .Build();
    BudgetAllocator budget(mol.GetAllocator());
    const auto allocator = budget.GetAllocator();
    GtoDFWorkspace<> source(mol.View(), mol.View(), allocator, 1UZ << 20);
    const std::array<C, 4> coefficients{C{.3, .2}, C{-.7, .1}, C{.8, -.4},
                                        C{.1, .6}};
    const std::array<std::size_t, 2> columns{1, 0};
    const AO2MOSelection<C> selection{
        source.PrimaryFrame(), {{}, 1}, {coefficients, {2, 2}}, columns};
    AO2MOPairWorkspace<C> pair(selection, selection, allocator, 65536, 1);
    std::array<double, 4> metric{};
    source.MetricInto({metric, {2, 2}});
    const AO2MODataVersion version{{}, 1};
    AO2MOMetricWorkspace<C> whitening({metric, {2, 2}}, version, allocator,
                                      65536, {.method = Whitening::kCholesky},
                                      1);
    const auto processes = static_cast<std::size_t>(context.Size());
    GlobalArray<C, 2> relay(
        context, allocator,
        {.shape = {4, processes}, .tile_shape = {2, processes}});
    GlobalArray<C, 2> raw(context, allocator,
                          {.shape = {2, 4}, .tile_shape = {2, 2}});
    GlobalArray<C, 2> output(context, allocator,
                             {.shape = {2, 4}, .tile_shape = {2, 2}});
    std::array<C, 4> panel{};
    std::array<C, 1> transfer{};
    const auto before = budget.Stats().allocations;
    std::size_t reads = 0;
    bool fail_source = true;
    bool fail_owner = false;
    std::uint64_t generation = 0;
    const auto route = [&] {
      return RelayAO2MOHalfInto(
          context, relay.Handle(), 2, NDArray<C, 2>(panel, {4, 1}),
          std::span<C>(transfer), ++generation,
          [&](std::size_t first, NDArray<C, 2> target) {
            pair.Execute(
                target.shape()[1],
                [&](std::size_t q, std::size_t mu, std::size_t nu,
                    NDArray<C, 2> block) {
                  ArrayRequire(!fail_source || first + q != 0,
                               ArrayErrorCode::kBackend);
                  ++reads;
                  source.ReadPanelInto(first + q, mu, nu, block);
                },
                [&](std::size_t q, std::size_t p, std::size_t r,
                    NDArray<const C, 2> block) {
                  for (std::size_t i = 0; i < block.shape()[0]; ++i) {
                    for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                      target.At({(p + i) * 2 + r + j, q}) = block.At({i, j});
                    }
                  }
                });
          },
          [&](std::size_t row, std::size_t, std::size_t q,
              NDArray<const C, 2> block) {
            ArrayRequire(!fail_owner || row != 0, ArrayErrorCode::kBackend);
            const auto lease = raw.Handle().WriteLocalTile(row / 2);
            for (std::size_t i = 0; i < block.shape()[0]; ++i) {
              for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                lease.View().At({q + j, i}) = block.At({i, j});
              }
            }
          });
    };
    EXPECT_THROW(route(), ArrayError);
    fail_source = false;
    fail_owner = true;
    EXPECT_THROW(route(), ArrayError);
    fail_owner = false;
    const auto report = route();
    EXPECT_TRUE(report.complete);
    EXPECT_TRUE(route().complete);
    if (context.Rank() >= 2) {
      EXPECT_EQ(reads, 0U);
    }
    ApplyAO2MOMetricInto(context, whitening, version, raw.Handle().AsConst(),
                         output.Handle());
    EXPECT_EQ(budget.Stats().allocations, before);
    // Independent PySCF raw integrals and scalar Cholesky solve.
    const std::array<double, 8> integrals{
        5.141453815082426,  2.2731013547914696, 2.2731013547914696,
        3.958643322233492,  3.958643322233492,  2.2731013547914696,
        2.2731013547914696, 5.141453815082426};
    const double l00 = std::sqrt(39.93257023532303);
    const double l10 = 33.930386100104286 / l00;
    const double l11 = std::sqrt(39.93257023532303 - l10 * l10);
    for (std::size_t t = 0; t < output.LocalTileCount(); ++t) {
      const auto id = output.LocalTileId(t);
      const auto begin = output.Descriptor().TileOrigin(id)[1];
      const auto lease = output.Handle().LocalTile(id);
      for (std::size_t j = 0; j < lease.View().shape()[1]; ++j) {
        const auto p = columns[(begin + j) / 2], r = columns[(begin + j) % 2];
        std::array<C, 2> expected{};
        for (std::size_t q = 0; q < 2; ++q) {
          for (std::size_t mu = 0; mu < 2; ++mu) {
            for (std::size_t nu = 0; nu < 2; ++nu) {
              expected[q] += std::conj(coefficients[mu * 2 + p]) *
                             coefficients[nu * 2 + r] *
                             integrals[q * 4 + mu * 2 + nu];
            }
          }
        }
        expected[0] /= l00;
        expected[1] = (expected[1] - l10 * expected[0]) / l11;
        for (std::size_t q = 0; q < 2; ++q) {
          EXPECT_NEAR(std::abs(lease.View().At({q, j}) - expected[q]), 0.,
                      1e-11);
        }
      }
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, DistributedDFWorkspaceAdmitsResourcesAndOwnsResult) {
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1)
                         .Basis("sto-3g")
                         .Build();
    BudgetAllocator budget(mol.GetAllocator());
    const auto allocator = budget.GetAllocator();
    const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
    const std::array<double, 4> coefficients{1, 0, 0, 1};
    const std::array<std::size_t, 2> columns{1, 0};
    const AO2MOSelection<double> selection{
        frame, {{}, 1}, {coefficients, {2, 2}}, columns};
    EXPECT_THROW((AO2MODFDistributedWorkspace<double>(
                     context, mol.View(), mol.View(), selection, selection,
                     {{}, 1}, allocator, context.Rank() == 0 ? 128 : 1048576,
                     {.method = Whitening::kCholesky}, 1, 1, 2)),
                 ArrayError);
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
    {
      AO2MODFDistributedWorkspace<double> work(
          context, mol.View(), mol.View(), selection, selection, {{}, 1},
          allocator, 1048576, {.method = Whitening::kCholesky}, 1, 1, 2);
      EXPECT_THROW(work.Result(), ArrayError);
      EXPECT_LE(work.Bytes() + work.ExternalBytes(), 1048576U);
      const auto before = budget.Stats().allocations;
      for (int repeat = 0; repeat < 2; ++repeat) {
        EXPECT_TRUE(work.Execute().complete);
        const auto result = work.Result();
        for (std::size_t t = 0; t < result.Descriptor().LocalTileCount(); ++t) {
          const auto id = result.Descriptor().LocalTileId(t);
          const auto begin = result.Descriptor().TileOrigin(id)[1];
          const auto lease = result.LocalTile(id);
          const std::array<double, 8> raw{
              5.141453815082426,  2.2731013547914696, 2.2731013547914696,
              3.958643322233492,  3.958643322233492,  2.2731013547914696,
              2.2731013547914696, 5.141453815082426};
          const double l00 = std::sqrt(39.93257023532303),
                       l10 = 33.930386100104286 / l00;
          const double l11 = std::sqrt(39.93257023532303 - l10 * l10);
          for (std::size_t j = 0; j < lease.View().shape()[1]; ++j) {
            const auto idx =
                columns[(begin + j) / 2] * 2 + columns[(begin + j) % 2];
            const double a = raw[idx] / l00, b = (raw[4 + idx] - l10 * a) / l11;
            EXPECT_NEAR(lease.View().At({0, j}), a, 1e-11);
            EXPECT_NEAR(lease.View().At({1, j}), b, 1e-11);
          }
        }
      }
      EXPECT_EQ(budget.Stats().allocations, before);
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, DistributedDFMoleEntryAccountsLiveAndExternalResources) {
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const auto mol =
        Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").MaxMemory(1).Build();
    const auto owner = mol.ResourceOwner();
    auto live = GtoAllocate<double>(mol.GetAllocator(), 256);
    const auto available = owner->AvailableBytes();
    const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
    const std::array<double, 1> coefficient{1};
    const std::array<std::size_t, 1> columns{0};
    const AO2MOSelection<double> selection{
        frame, {{}, 1}, {coefficient, {1, 1}}, columns};
    WithAO2MODFWorkspace<double>(
        mol, mol, context, selection, selection, {{}, 1},
        {.method = Whitening::kCholesky},
        [&](auto& work) {
          EXPECT_EQ(owner->AvailableBytes(),
                    available - work.Bytes() - work.ExternalBytes() - 192);
          EXPECT_TRUE(work.Execute().complete);
          EXPECT_EQ(work.Result().shape()[0], 1U);
          EXPECT_EQ(work.Result().shape()[1], 1U);
        },
        64, 128, 1, 1, 1);
    EXPECT_EQ(owner->AvailableBytes(), available);
    EXPECT_THROW(WithAO2MODFWorkspace<double>(
                     mol, mol, context, selection, selection, {{}, 1},
                     {.method = Whitening::kCholesky},
                     [&](auto&) {
                       ArrayRequire(context.Rank() != 0,
                                    ArrayErrorCode::kBackend);
                     },
                     64, 128, 1, 1, 1),
                 ArrayError);
    EXPECT_EQ(owner->AvailableBytes(), available);
    bool called = false;
    EXPECT_THROW(
        WithAO2MODFWorkspace<double>(
            mol, mol, context, selection, selection, {{}, 1},
            {.method = Whitening::kCholesky}, [&](auto&) { called = true; },
            context.Rank() == 0 ? mol.MaxMemoryBytes() : 0, 0, 1, 1, 1),
        ArrayError);
    EXPECT_FALSE(called);
    EXPECT_EQ(owner->AvailableBytes(), available);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, DefaultMoleCeilingUsesActualProcessAdmission) {
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const auto mol = Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").Build();
    const auto owner = mol.ResourceOwner();
    const auto available = owner->AvailableBytes();
    const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
    const std::array<double, 1> coefficient{1};
    const std::array<std::size_t, 1> columns{0};
    const AO2MOSelection<double> selection{
        frame, {{}, 1}, {coefficient, {1, 1}}, columns};
    WithAO2MODFWorkspace<double>(
        mol, mol, context, selection, selection, {{}, 1},
        {.method = Whitening::kCholesky},
        [](auto& work) { EXPECT_TRUE(work.Execute().complete); }, 0, 0, 1, 1,
        1);
    EXPECT_EQ(owner->AvailableBytes(), available);
    const auto request =
        GeneralAO2MO(selection, selection, selection, selection);
    WithAO2MOStreamWorkspace<double>(
        mol, context, {{}, 1}, {frame, frame, frame, frame}, request, true, 0,
        0, [](auto& work) { EXPECT_EQ(work.Shape()[0], 1U); }, 1, 1, 1);
    EXPECT_EQ(owner->AvailableBytes(), available);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, DistributedDFMixedStridesTilesAndEmptySelection) {
  using C = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1)
                         .Basis("sto-3g")
                         .Build();
    BudgetAllocator budget(mol.GetAllocator());
    const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
    const std::array<double, 4> l{.3, -.7, .8, .1};
    const std::array<C, 4> r{C{.3, .2}, C{-.7, .1}, C{.8, -.4}, C{.1, .6}};
    const std::array<std::size_t, 2> lc{1, 0};
    const std::array<std::size_t, 3> rc{1, 0, 1};
    const AO2MOSelection<double> left{
        frame, {{}, 1}, {l, {2, 2}, {2, -1}, 1}, lc};
    const AO2MOSelection<C> right{
        frame, {{}, 2}, {r, {2, 2}, {-2, 1}, 2, true}, rc};
    const std::array<double, 8> raw{5.141453815082426,  2.2731013547914696,
                                    2.2731013547914696, 3.958643322233492,
                                    3.958643322233492,  2.2731013547914696,
                                    2.2731013547914696, 5.141453815082426};
    const double l00 = std::sqrt(39.93257023532303),
                 l10 = 33.930386100104286 / l00;
    const double l11 = std::sqrt(39.93257023532303 - l10 * l10);
    for (const auto tiles :
         {std::array{1UZ, 1UZ, 2UZ}, std::array{2UZ, 3UZ, 4UZ},
          std::array{3UZ, 1UZ, 3UZ}}) {
      AO2MODFDistributedWorkspace<C> work(
          context, mol.View(), mol.View(), left, right, {{}, 1},
          budget.GetAllocator(), 1048576, {.method = Whitening::kCholesky},
          tiles[0], tiles[1], tiles[2]);
      const auto allocations = budget.Stats().allocations;
      EXPECT_TRUE(work.Execute().complete);
      EXPECT_THROW(work.Execute({.max_threads = 0}), ArrayError);
      const auto result = work.Result();
      for (std::size_t t = 0; t < result.Descriptor().LocalTileCount(); ++t) {
        const auto id = result.Descriptor().LocalTileId(t);
        const auto begin = result.Descriptor().TileOrigin(id)[1];
        const auto lease = result.LocalTile(id);
        for (std::size_t j = 0; j < lease.View().shape()[1]; ++j) {
          const auto p = lc[(begin + j) / 3], s = rc[(begin + j) % 3];
          std::array<C, 2> expected{};
          for (std::size_t q = 0; q < 2; ++q) {
            for (std::size_t mu = 0; mu < 2; ++mu) {
              for (std::size_t nu = 0; nu < 2; ++nu) {
                expected[q] += l[mu * 2 + 1 - p] *
                               std::conj(r[(1 - nu) * 2 + s]) *
                               raw[q * 4 + mu * 2 + nu];
              }
            }
          }
          expected[0] /= l00;
          expected[1] = (expected[1] - l10 * expected[0]) / l11;
          for (std::size_t q = 0; q < 2; ++q) {
            EXPECT_NEAR(std::abs(lease.View().At({q, j}) - expected[q]), 0.,
                        1e-11);
          }
        }
      }
      EXPECT_EQ(budget.Stats().allocations, allocations);
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
    auto empty = left;
    empty.columns = {};
    {
      AO2MODFDistributedWorkspace<C> work(
          context, mol.View(), mol.View(), empty, right, {{}, 1},
          budget.GetAllocator(), 1048576, {.method = Whitening::kCholesky}, 1,
          1, 1);
      EXPECT_TRUE(work.Execute().complete);
      EXPECT_EQ(work.Result().Size(), 0U);
      EXPECT_EQ(work.Result().shape()[0], 2U);
      EXPECT_EQ(work.Result().shape()[1], 0U);
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, DistributedCanonicalDFUsesOneGaugeAndSupportsZeroRank) {
  using C = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1)
                         .Basis("sto-3g")
                         .Build();
    BudgetAllocator budget(mol.GetAllocator());
    const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
    const std::array<C, 4> c{C{1, .2}, C{.1, -.4}, C{.3, .7}, C{.8, .2}};
    const std::array<std::size_t, 2> columns{0, 1};
    const AO2MOSelection<C> selection{frame, {{}, 1}, {c, {2, 2}}, columns};
    for (const bool zero : {false, true}) {
      AO2MODFDistributedWorkspace<C> work(context, mol.View(), mol.View(),
                                          selection, selection, {{}, 1},
                                          budget.GetAllocator(), 1048576,
                                          {.method = Whitening::kCanonical,
                                           .absolute_cutoff = zero ? 1000. : 0.,
                                           .relative_cutoff = .9},
                                          1, 1, 1);
      const auto before = budget.Stats().allocations;
      EXPECT_TRUE(work.Execute().complete);
      const auto result = work.Result();
      EXPECT_EQ(result.shape()[0], zero ? 0U : 1U);
      EXPECT_EQ(budget.Stats().allocations, before);
      if (zero) {
        EXPECT_EQ(result.Size(), 0U);
        continue;
      }
      std::array<C, 4> actual{}, expected{};
      std::array<C, 1> transfer{};
      result.OpenRemoteAccess();
      result.GetInto(std::array{0UZ, 0UZ}, NDArray<C, 2>(actual, {1, 4}),
                     std::span<C>(transfer));
      result.CloseRemoteAccess();
      const std::array<double, 8> raw{5.141453815082426,  2.2731013547914696,
                                      2.2731013547914696, 3.958643322233492,
                                      3.958643322233492,  2.2731013547914696,
                                      2.2731013547914696, 5.141453815082426};
      const auto scale =
          1 / std::sqrt(2 * (39.93257023532303 + 33.930386100104286));
      for (std::size_t p = 0; p < 2; ++p) {
        for (std::size_t s = 0; s < 2; ++s) {
          for (std::size_t mu = 0; mu < 2; ++mu) {
            for (std::size_t nu = 0; nu < 2; ++nu) {
              expected[p * 2 + s] += std::conj(c[mu * 2 + p]) * c[nu * 2 + s] *
                                     (raw[mu * 2 + nu] + raw[4 + mu * 2 + nu]) *
                                     scale;
            }
          }
        }
      }
      // Compare all cross-owner bilinear products; the root eigenvector sign is
      // arbitrary.
      for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
          EXPECT_NEAR(
              std::abs(actual[i] * actual[j] - expected[i] * expected[j]), 0.,
              1e-11);
        }
      }
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
  }
  context.Close();
  runtime.Shutdown();
}

#endif

TEST(AO2MO, PreparedMetricTransformIsAnOwnedFiniteSnapshot) {
  BudgetAllocator budget(SystemAllocator());
  std::array<double, 4> rotated{0, 1, -1, 0};
  {
    AO2MOMetricWorkspace<double> work(NDArray<const double, 2>(rotated, {2, 2}),
                                      WhiteningReport{.rank = 2}, {{}, 1},
                                      budget.GetAllocator(), 65536, 1);
    rotated.fill(9);
    const std::array<double, 2> input{2, 3};
    std::array<double, 2> output{};
    const auto before = budget.Stats().allocations;
    work.ExecuteInto(NDArray<const double, 2>(input, {2, 1}), {output, {2, 1}});
    EXPECT_DOUBLE_EQ(output[0], 3);
    EXPECT_DOUBLE_EQ(output[1], -2);
    EXPECT_DOUBLE_EQ(work.Transform().At({0, 1}), 1);
    EXPECT_EQ(budget.Stats().allocations, before);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  rotated[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(
      (AO2MOMetricWorkspace<double>(NDArray<const double, 2>(rotated, {2, 2}),
                                    WhiteningReport{.rank = 2}, {{}, 1},
                                    budget.GetAllocator(), 65536, 1)),
      ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
}

TEST(AO2MO, FactorPreparationRejectsAllocationFailureWithoutLeaking) {
  const std::array<double, 4> metric{4, 1, 1, 3};
  std::size_t failures = 0, successes = 0;
  for (const std::size_t limit :
       {0UZ, 31UZ, 63UZ, 127UZ, 255UZ, 511UZ, 1023UZ, 4095UZ}) {
    BudgetAllocator budget(SystemAllocator(), limit);
    try {
      AO2MOMetricWorkspace<double> work({metric, {2, 2}}, {{}, 1},
                                        budget.GetAllocator(), 65536,
                                        {.method = Whitening::kCholesky}, 1);
      ++successes;
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), ArrayErrorCode::kWorkspace);
      ++failures;
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
  }
  BudgetAllocator empty(SystemAllocator(), 0);
  EXPECT_THROW((AO2MOFactorReconstruction<double>(
                   {{}, 1}, 2, 2, 2, empty.GetAllocator(), 65536, 1, 1)),
               ArrayError);
  EXPECT_EQ(empty.Stats().live_bytes, 0U);
  EXPECT_GT(failures, 0U);
  EXPECT_GT(successes, 0U);
}

TEST(AO2MO, DistributedMetricUsesOwnedColumnsAndPreservesFailures) {
  using C = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    BudgetAllocator budget(SystemAllocator());
    const auto allocator = budget.GetAllocator();
    for (const bool truncate : {false, true}) {
      const std::array<double, 4> metric =
          truncate ? std::array<double, 4>{4, 0, 0, 0}
                   : std::array<double, 4>{4, 1, 1, 3};
      const AO2MODataVersion version{{}, truncate ? 2UZ : 1UZ};
      AO2MOMetricWorkspace<C> work(
          {metric, {2, 2}}, version, allocator, 1UZ << 20,
          {.method = truncate ? Whitening::kCanonical : Whitening::kCholesky},
          1);
      const auto rank = work.Report().rank;
      ASSERT_EQ(rank, truncate ? 1U : 2U);
      const GlobalArraySpec<2> in_spec{.shape = {2, 5}, .tile_shape = {2, 2}};
      const GlobalArraySpec<2> out_spec{.shape = {rank, 5},
                                        .tile_shape = {rank, 2}};
      GlobalArray<C, 2> raw(context, allocator, in_spec);
      GlobalArray<C, 2> result(context, allocator, out_spec);
      const auto value = [](std::size_t q, std::size_t j) {
        return C(static_cast<double>(q) + .2 * static_cast<double>(j),
                 .1 * static_cast<double>(j) - .3 * static_cast<double>(q));
      };
      for (std::size_t t = 0; t < raw.LocalTileCount(); ++t) {
        const auto id = raw.LocalTileId(t);
        const auto origin = raw.Descriptor().TileOrigin(id);
        const auto tile = raw.Handle().WriteLocalTile(id);
        for (std::size_t q = 0; q < 2; ++q) {
          for (std::size_t j = 0; j < tile.View().shape()[1]; ++j) {
            tile.View().At({q, j}) = value(q, origin[1] + j);
          }
        }
      }
      const auto allocations = budget.Stats().allocations;
      for (const bool conjugate : {false, true}) {
        const auto input =
            conjugate ? raw.Handle().Conjugate() : raw.Handle().AsConst();
        ApplyAO2MOMetricInto(context, work, version, input, result.Handle());
        for (std::size_t t = 0; t < result.LocalTileCount(); ++t) {
          const auto id = result.LocalTileId(t);
          const auto origin = result.Descriptor().TileOrigin(id);
          EXPECT_EQ(raw.Owner(id), context.Rank());
          const auto tile = result.Handle().LocalTile(id);
          for (std::size_t j = 0; j < tile.View().shape()[1]; ++j) {
            auto a = value(0, origin[1] + j), b = value(1, origin[1] + j);
            if (conjugate) {
              a = std::conj(a);
              b = std::conj(b);
            }
            EXPECT_NEAR(std::abs(tile.View().At({0, j}) - a / 2.), 0., 1e-12);
            if (!truncate) {
              EXPECT_NEAR(std::abs(tile.View().At({1, j}) -
                                   (b - a / 4.) / std::sqrt(2.75)),
                          0., 1e-12);
            }
          }
        }
      }
      EXPECT_EQ(budget.Stats().allocations, allocations);
      Fill(context, result.Handle(), C{7, 8});
      auto wrong = version;
      ++wrong.revision;
      EXPECT_THROW(
          ApplyAO2MOMetricInto(context, work, wrong, raw.Handle().AsConst(),
                               result.Handle()),
          ArrayError);
      for (std::size_t t = 0; t < result.LocalTileCount(); ++t) {
        const auto tile = result.Handle().LocalTile(result.LocalTileId(t));
        for (const auto x : tile.View().Storage()) {
          EXPECT_EQ(x, (C{7, 8}));
        }
      }
      const GlobalArraySpec<2> bad_spec{.shape = {rank, 5},
                                        .tile_shape = {rank, 3}};
      GlobalArray<C, 2> bad(context, allocator, bad_spec);
      EXPECT_THROW(ApplyAO2MOMetricInto(context, work, version,
                                        raw.Handle().AsConst(), bad.Handle()),
                   ArrayError);
    }
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, OrderedMixedSelectionsPackLogicalValuesWithoutAllocating) {
  using C = std::complex<double>;
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  const AO2MODataVersion version{{}, 1};
  const std::array<C, 6> values{C{1, 2}, C{3, 4},  C{5, 6},
                                C{7, 8}, C{9, 10}, C{11, 12}};
  const std::array<std::size_t, 3> columns{2, 0, 2};
  const NDArray<const C, 2> reversed(values, {2, 3}, {-3, 1}, 3, true);
  const AO2MOSelection<C> selection{frame, version, reversed, columns};
  std::array<C, 6> packed{};
  const NDArray<C, 2> output(packed, {2, 3});
  selection.PackInto(output);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      EXPECT_EQ(output.At({i, j}), std::conj(values[(1 - i) * 3 + columns[j]]));
    }
  }
  const std::array<double, 2> real{2, 3};
  const std::array<std::size_t, 1> single{0};
  const AO2MOSelection<double> real_selection{
      frame, version, NDArray<const double, 2>(real, {2, 1}), single};
  const auto request =
      GeneralAO2MO(real_selection, selection, real_selection, selection);
  static_assert(std::same_as<typename decltype(request)::CoefficientScalar, C>);
  request.Validate({frame, frame, frame, frame});
  EXPECT_EQ(request.Shape(), (std::array<std::size_t, 4>{1, 3, 1, 3}));
  EXPECT_EQ(request.PackingBytes(), 2 * sizeof(real) + 2 * sizeof(packed));
  auto other_frame = frame;
  other_frame.identity[0] = 1;
  EXPECT_THROW(request.Validate({other_frame, frame, frame, frame}),
               ArrayError);
}

TEST(AO2MO, InvalidBindingsDoNotWriteAndEmptySelectionsStayEmpty) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  std::array<double, 4> values{1, 2, 3, 4};
  std::array<std::size_t, 1> columns{0};
  AO2MOSelection<double> selection{
      frame, {{}, 1}, NDArray<const double, 2>(values, {2, 2}), columns};
  std::array<double, 2> packed{123, 456};
  const NDArray<double, 2> output(packed, {2, 1});
  columns[0] = 2;
  EXPECT_THROW(selection.PackInto(output), ArrayError);
  columns[0] = 0;
  values[2] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(selection.PackInto(output), ArrayError);
  EXPECT_EQ(packed, (std::array<double, 2>{123, 456}));
  values[2] = 3;
  EXPECT_THROW(selection.PackInto(NDArray<double, 2>(values, {2, 1})),
               ArrayError);
  selection.version.revision = 0;
  EXPECT_THROW(selection.PackInto(output), ArrayError);
  selection.version.revision = 1;
  selection.columns = {};
  EXPECT_EQ(selection.PackingBytes(), 0);
  EXPECT_NO_THROW(selection.PackInto(NDArray<double, 2>({}, {2, 0})));
}

TEST(AO2MO, ReferenceRetainsPayloadAndLimitsSelectionsToValidRank) {
  auto reference = [] {
    const auto molecule = Mole::Create()
                              .Atom("H", 0, 0, 0)
                              .Atom("H", 0, 0, 1)
                              .Basis("sto-3g")
                              .Build();
    const SCFResult<double> result(
        molecule, 2, AoRepresentation::kSpherical, {},
        [](const Mole&, auto, auto, SCFStateView<double> state) {
          auto c = state.Coefficients(0);
          c.At({0, 0}) = .25;
          c.At({1, 0}) = .75;
          auto beta = state.Coefficients(1);
          beta.At({0, 0}) = .5;
          beta.At({1, 0}) = -.5;
          SCFReport report;
          report.rank = 1;
          return report;
        });
    return AO2MOReference(result, AO2MODataVersion{{}, 7});
  }();
  const std::array<std::size_t, 1> columns{0}, invalid{1};
  const auto selection = reference.Select(columns);
  EXPECT_EQ(selection.coefficients.shape()[1], 1);
  std::array<double, 2> values{};
  selection.PackInto(NDArray<double, 2>(values, {2, 1}));
  EXPECT_EQ(values, (std::array<double, 2>{.25, .75}));
  EXPECT_THROW(reference.Select(invalid), ArrayError);
  const auto beta = reference.Select(columns, 1);
  EXPECT_EQ(beta.channel, 1);
  beta.PackInto(NDArray<double, 2>(values, {2, 1}));
  EXPECT_EQ(values, (std::array<double, 2>{.5, -.5}));
  EXPECT_THROW(reference.Select(columns, 2), ArrayError);
}

TEST(AO2MO, CollectiveRequestMatchingRejectsOrderedColumnsAndRevisions) {
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  const std::array<double, 4> c{1, 2, 3, 4};
  std::array<std::size_t, 2> columns{1, 0};
  AO2MOSelection<double> selection{
      frame, {{}, 1}, NDArray<const double, 2>(c, {2, 2}), columns};
  const auto request = GeneralAO2MO(selection, selection, selection, selection);
  const std::array frames{frame, frame, frame, frame};
  MatchAO2MORequest(context, {{}, 1}, frames, request);
  if (context.Size() > 1) {
    if (context.Rank() == context.Size() - 1) {
      columns = {0, 1};
    }
    EXPECT_THROW(MatchAO2MORequest(context, {{}, 1}, frames, request),
                 ArrayError);
    columns = {1, 0};
    const AO2MODataVersion changed{{}, context.Rank() == 0 ? 1U : 2U};
    EXPECT_THROW(MatchAO2MORequest(context, changed, frames, request),
                 ArrayError);
    selection.channel = static_cast<std::size_t>(context.Rank() != 0);
    const auto spin_request =
        GeneralAO2MO(selection, selection, selection, selection);
    EXPECT_THROW(MatchAO2MORequest(context, {{}, 1}, frames, spin_request),
                 ArrayError);
  }
  MatchAO2MORequest(context, {{}, 1}, frames, request);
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

TEST(AO2MO, PackedSpinorUsesOrdinaryPairSymmetryAndBoundedLocalQuarters) {
  using C = std::complex<double>;
  for (const auto n : {0UZ, 1UZ, 2UZ, 3UZ, 4UZ}) {
    const AOFrame frame{{}, AoRepresentation::kSpherical, n};
    const auto pairs = n * (n + 1) / 2;
    const std::array<std::size_t, 4> shape{3, 1, 2, 2};
    const std::array<std::size_t, 3> columns{2, 0, 2};
    std::array<C, 128> coefficients{};
    std::array<double, 101> packed{};
    std::array<C, 12> actual{}, expected{};
    const auto integral = [](std::size_t i, std::size_t j, std::size_t k,
                             std::size_t l) {
      return 1 + static_cast<double>(i) + static_cast<double>(j) +
             .03 * (static_cast<double>(i) + 1) * (static_cast<double>(j) + 1) -
             .2 * (static_cast<double>(k) + static_cast<double>(l) + 1) +
             .01 * (static_cast<double>(k) + 1) * (static_cast<double>(l) + 1) *
                 (static_cast<double>(i) + static_cast<double>(j) + 1);
    };
    std::size_t position = 1;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        for (std::size_t k = 0; k < n; ++k) {
          for (std::size_t l = 0; l <= k; ++l) {
            packed[position++] = integral(i, j, k, l);
          }
        }
      }
    }
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
      coefficients[i] = {static_cast<double>(i % 11) / 17 - .2,
                         static_cast<double>(i % 7) / 13 - .1};
    }
    const auto selection = [&](std::size_t slot, std::size_t spin) {
      return AO2MOSelection<C>{
          frame,
          {{}, slot + 1},
          {std::span<const C>(coefficients).subspan((2 * slot + spin) * 16, 16),
           {n, 4},
           {4, 1},
           0,
           slot == 1},
          std::span(columns).first(shape[slot])};
    };
    const auto request = [&](std::size_t spin) {
      return GeneralAO2MO(selection(0, spin), selection(1, spin),
                          selection(2, spin), selection(3, spin));
    };
    const auto alpha = request(0), beta = request(1);
    BudgetAllocator budget(SystemAllocator(), 1 << 20);
    EXPECT_THROW(
        AO2MOSpinorWorkspace::Query(frame, alpha, beta, AO2MOPacking::kS8),
        ArrayError);
    EXPECT_THROW(AO2MOSpinorWorkspace(frame, alpha, beta, budget.GetAllocator(),
                                      1, AO2MOPacking::kS4),
                 ArrayError);
    EXPECT_EQ(budget.Stats().allocations, 0);
    AO2MOSpinorWorkspace work(frame, alpha, beta, budget.GetAllocator(),
                              1 << 20, AO2MOPacking::kS4);
    EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
    const auto coefficient = [&](std::size_t slot, std::size_t spin,
                                 std::size_t i, std::size_t p) {
      auto value = coefficients[(2 * slot + spin) * 16 + i * 4 + columns[p]];
      return slot == 1 ? std::conj(value) : value;
    };
    for (std::size_t p = 0; p < 3; ++p) {
      for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t s = 0; s < 2; ++s) {
          C value{};
          for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              for (std::size_t k = 0; k < n; ++k) {
                for (std::size_t l = 0; l < n; ++l) {
                  for (std::size_t a = 0; a < 2; ++a) {
                    for (std::size_t b = 0; b < 2; ++b) {
                      value += integral(i, j, k, l) *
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
          expected[(p * 2 + r) * 2 + s] = value;
        }
      }
    }
    const NDArray<const double, 2> source(
        packed, {pairs, pairs}, {static_cast<std::ptrdiff_t>(pairs), 1}, 1);
    const NDArray<C, 4> target(actual, shape);
    std::ranges::fill(actual, C{99});
    EXPECT_THROW(work.ExecuteInto(source, target, {.max_threads = 0}),
                 ArrayError);
    EXPECT_THROW(work.ExecuteInto(source, NDArray<C, 4>(actual, {1, 1, 3, 4})),
                 ArrayError);
    if (n == 1) {
      const NDArray<const double, 2> alias(
          std::span(reinterpret_cast<const double*>(actual.data()),
                    2 * actual.size()),
          {1, 1});
      EXPECT_THROW(work.ExecuteInto(alias, target), ArrayError);
    }
    EXPECT_TRUE(std::ranges::all_of(actual, [](C x) { return x == C{99}; }));
    const auto allocations = budget.Stats().allocations;
    std::ranges::fill(coefficients,
                      C{std::numeric_limits<double>::quiet_NaN()});
    for (int repeat = 0; repeat < 2; ++repeat) {
      std::ranges::fill(actual, C{std::numeric_limits<double>::quiet_NaN()});
      work.ExecuteInto(source, target);
      for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(std::abs(actual[i] - expected[i]), 0, 1e-11);
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
}

TEST(AO2MO, RealPackedEinsumPreservesDomainsTailsAndSnapshots) {
  using Source = AO2MORealPackedWorkspace::Source;
  for (const auto dims :
       {std::array{0UZ, 3UZ}, std::array{2UZ, 0UZ}, std::array{1UZ, 1UZ},
        std::array{3UZ, 4UZ}, std::array{4UZ, 3UZ}, std::array{3UZ, 3UZ}}) {
    const auto [n, k] = dims;
    const AOFrame left{{1}, AoRepresentation::kSpherical, n};
    const AOFrame right{{2}, AoRepresentation::kSpherical, k};
    const std::array frames{left, left, right, right};
    const auto shape = n == 3 && k == 3 ? std::array{2UZ, 2UZ, 2UZ, 2UZ}
                                        : std::array{3UZ, 1UZ, 2UZ, 2UZ};
    const std::array<std::size_t, 3> columns{2, 0, 2};
    std::array<double, 101> data{};
    std::array<double, 64> coefficients{};
    std::array<double, 16> expected{}, actual{};
    const auto integral = [](std::size_t i, std::size_t j, std::size_t a,
                             std::size_t b) {
      return .2 * (static_cast<double>(i) + static_cast<double>(j) + 1) -
             .3 * (static_cast<double>(a) + static_cast<double>(b) + 1) +
             .01 * (static_cast<double>(i) + 1) * (static_cast<double>(j) + 1) *
                 (static_cast<double>(a) + 1) * (static_cast<double>(b) + 1);
    };
    std::size_t offset = 1;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        for (std::size_t a = 0; a < k; ++a) {
          for (std::size_t b = 0; b <= a; ++b) {
            data[offset++] = integral(i, j, a, b);
          }
        }
      }
    }
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
      coefficients[i] = .07 * static_cast<double>(i % 13) - .2;
    }
    const auto size = offset - 1;
    const auto source =
        Source::Trusted({data, {size}, {1}, 1}, frames, {{}, 1});
    const auto selection = [&](std::size_t slot) {
      return AO2MOSelection<double>{
          frames[slot],
          {{}, slot + 1},
          {std::span<const double>(coefficients).subspan(slot * 16, 16),
           {frames[slot].dimension, 4},
           {4, -1},
           3},
          std::span(columns).first(shape[slot])};
    };
    const auto request =
        GeneralAO2MO(selection(0), selection(1), selection(2), selection(3));
    const auto coefficient = [&](std::size_t slot, std::size_t i,
                                 std::size_t p) {
      return coefficients[slot * 16 + i * 4 + 3 - columns[p]];
    };
    for (std::size_t p = 0; p < shape[0]; ++p) {
      for (std::size_t q = 0; q < shape[1]; ++q) {
        for (std::size_t r = 0; r < shape[2]; ++r) {
          for (std::size_t s = 0; s < shape[3]; ++s) {
            double value = 0;
            for (std::size_t i = 0; i < n; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                for (std::size_t a = 0; a < k; ++a) {
                  for (std::size_t b = 0; b < k; ++b) {
                    value += integral(i, j, a, b) * coefficient(0, i, p) *
                             coefficient(1, j, q) * coefficient(2, a, r) *
                             coefficient(3, b, s);
                  }
                }
              }
            }
            expected[((p * shape[1] + q) * shape[2] + r) * shape[3] + s] =
                value;
          }
        }
      }
    }
    BudgetAllocator parent(SystemAllocator(), 1 << 20);
    EXPECT_THROW(
        AO2MORealPackedWorkspace(source, request, parent.GetAllocator(), 1),
        ArrayError);
    EXPECT_THROW(AO2MORealPackedWorkspace(source, request,
                                          parent.GetAllocator(), 1 << 20, 0),
                 ArrayError);
    EXPECT_THROW(
        AO2MORealPackedWorkspace(source, request, parent.GetAllocator(),
                                 1 << 20, 2, {.max_threads = 0}),
        ArrayError);
    EXPECT_EQ(parent.Stats().allocations, 0);
    {
      auto empty_request = request;
      std::get<3>(empty_request.coefficients).columns = {};
      AO2MORealPackedWorkspace empty(source, empty_request,
                                     parent.GetAllocator(), 1 << 20, 2);
      auto empty_shape = shape;
      empty_shape[3] = 0;
      const auto allocations = parent.Stats().allocations;
      EXPECT_NO_THROW(empty.ExecuteInto(source, {{}, empty_shape}));
      EXPECT_EQ(parent.Stats().allocations, allocations);
    }
    {
      AO2MORealPackedWorkspace work(source, request, parent.GetAllocator(),
                                    1 << 20, 2);
      EXPECT_EQ(work.Bytes(), sizeof(work) + parent.Stats().live_bytes);
      EXPECT_EQ(work.Shape(), shape);
      const NDArray<double, 4> output(actual, shape);
      std::ranges::fill(actual, 99.);
      auto other_frames = frames;
      other_frames[0].identity[1] = 1;
      other_frames[1] = other_frames[0];
      const auto wrong =
          Source::Trusted({data, {size}, {1}, 1}, other_frames, {{}, 1});
      EXPECT_THROW(work.ExecuteInto(wrong, output), ArrayError);
      EXPECT_THROW(
          work.ExecuteInto(
              source, NDArray<double, 4>(actual, {1, 1, 1, output.Size()})),
          ArrayError);
      if (size != 0) {
        EXPECT_THROW(
            work.ExecuteInto(
                source, NDArray<double, 4>(std::span(data).subspan(1), shape)),
            ArrayError);
      }
      if (size > 1) {
        const auto reversed =
            Source::Trusted({data, {size}, {-1}, size}, frames, {{}, 1});
        EXPECT_THROW(work.ExecuteInto(reversed, output), ArrayError);
      }
      EXPECT_TRUE(std::ranges::all_of(
          actual, [](double value) { return value == 99.; }));
      std::ranges::fill(coefficients, std::numeric_limits<double>::quiet_NaN());
      const auto allocations = parent.Stats().allocations;
      for (int repeat = 0; repeat < 2; ++repeat) {
        std::ranges::fill(actual, std::numeric_limits<double>::quiet_NaN());
        work.ExecuteInto(source, output);
        for (std::size_t i = 0; i < output.Size(); ++i) {
          EXPECT_NEAR(actual[i], expected[i], 1e-11);
        }
      }
      EXPECT_EQ(parent.Stats().allocations, allocations);
    }
    EXPECT_EQ(parent.Stats().live_bytes, 0);
  }
}

TEST(AO2MO, DenseEmptyDomainOverwritesAndAliasFailsBeforeWrites) {
  const auto allocator = SystemAllocator();
  const AOFrame frame{{}, AoRepresentation::kSpherical, 1};
  const std::array<double, 1> coefficients{1};
  const std::array<std::size_t, 1> columns{0};
  const AO2MOSelection<double> selection{
      frame, {{}, 1}, {coefficients, {1, 1}}, columns};
  const auto request = GeneralAO2MO(selection, selection, selection, selection);
  AO2MODenseWorkspace<double> work({frame, frame, frame, frame}, request,
                                   allocator, 65536, 1);
  std::array<double, 1> values{19};
  const NDArray<double, 4> output(values, {1, 1, 1, 1});
  EXPECT_THROW(work.ExecuteInto(output.AsConst(), output), ArrayError);
  EXPECT_EQ(values[0], 19);
  const AOFrame empty{{}, AoRepresentation::kSpherical, 0};
  const AO2MOSelection<double> zero{
      empty, {{}, 1}, {std::span<const double>{}, {0, 1}}, columns};
  const auto zero_request = GeneralAO2MO(zero, selection, selection, selection);
  AO2MODenseWorkspace<double> empty_work({empty, frame, frame, frame},
                                         zero_request, allocator, 65536, 1);
  empty_work.ExecuteInto(NDArray<const double, 4>({}, {0, 1, 1, 1}), output);
  EXPECT_EQ(values[0], 0);
  auto no_columns = selection;
  no_columns.columns = {};
  const auto no_output =
      GeneralAO2MO(no_columns, selection, selection, selection);
  AO2MODenseWorkspace<double> empty_output({frame, frame, frame, frame},
                                           no_output, allocator, 65536, 1);
  empty_output.ExecuteInto(output.AsConst(),
                           NDArray<double, 4>({}, {0, 1, 1, 1}));
  auto huge = no_columns;
  huge.frame.dimension =
      static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
  huge.coefficients = NDArray<const double, 2>({}, {huge.frame.dimension, 0});
  const auto oversized = GeneralAO2MO(huge, selection, selection, selection);
  EXPECT_THROW(AO2MODenseWorkspace<double>::Query(
                   {huge.frame, frame, frame, frame}, oversized),
               ArrayError);
}

template <AO2MOScalar T>
static void CheckStreamBudget() {
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    std::array<T, 15> coefficients{};
    std::ranges::fill(coefficients, T{1});
    const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
    const std::array<std::size_t, 5> all{0, 1, 2, 3, 4};
    const std::array<std::size_t, 1> one{0};
    const AO2MOSelection<T> wide{frame, {{}, 1}, {coefficients, {3, 5}}, all};
    const AO2MOSelection<T> narrow{frame, {{}, 1}, {coefficients, {3, 5}}, one};
    const auto request = GeneralAO2MO(wide, narrow, wide, narrow);
    const std::array frames{frame, frame, frame, frame};
    for (bool resident : {false, true}) {
      const auto minimum = AO2MOStreamLayout<T>::Query(context, frames, request,
                                                       1, 1, 2, resident);
      constexpr std::size_t other = 4096, external = 257;
      const auto limit = minimum.ControlledBytes() + other + external;
      const auto selected = AO2MOStreamLayout<T>::Select(
          context, frames, request, limit, other, external, resident, 8, 8, 2);
      EXPECT_EQ(selected.contraction_tile, 1U);
      EXPECT_EQ(selected.ao_panel, 1U);
      EXPECT_EQ(selected.admitted_bytes, limit);
      EXPECT_EQ(selected.global_half_bytes, 5UZ * 9 * sizeof(T));
      EXPECT_EQ(selected.local_half_bytes, selected.local_rows * 9 * sizeof(T));
      EXPECT_THROW(
          AO2MOStreamLayout<T>::Select(context, frames, request, limit - 1,
                                       other, external, resident, 8, 8, 2),
          ArrayError);
      BudgetAllocator budget(SystemAllocator(), selected.backing_bytes);
      {
        AO2MOPairWorkspace<T> first(wide, narrow, budget.GetAllocator(),
                                    selected.ControlledBytes(), 1);
        AO2MOPairWorkspace<T> second(wide, narrow, budget.GetAllocator(),
                                     selected.ControlledBytes(), 1);
        GlobalArray<T, 2> relay(context, budget.GetAllocator(), selected.relay);
        auto panels = selected.panels.Allocate(budget.GetAllocator()).Value();
        auto half = Buffer<T>::Create(
                        budget.GetAllocator(),
                        resident ? selected.local_half_bytes / sizeof(T) : 0)
                        .Value();
        EXPECT_EQ(budget.Stats().live_bytes, selected.backing_bytes);
        EXPECT_EQ(relay.LocalBytes(),
                  selected.local_rows * selected.relay.shape[1] * sizeof(T));
      }
      EXPECT_EQ(budget.Stats().live_bytes, 0U);
    }
    {
      BudgetAllocator budget(SystemAllocator(), 65536);
      const AO2MODataVersion source{{}, 1};
      AO2MOStreamWorkspace<T> work(context, source, frames, request,
                                   budget.GetAllocator(), 65536, 4096, 257, 2,
                                   2, 2);
      EXPECT_EQ(budget.Stats().live_bytes, work.Layout().backing_bytes);
      EXPECT_EQ(work.Layout().admitted_bytes,
                work.Layout().backing_bytes + sizeof(work) + 4096 + 257);
      // The workspace owns snapshots, not the caller's mutable C storage.
      std::ranges::fill(coefficients, T{});
      std::size_t reads = 0, writes = 0;
      bool fail = false;
      const auto read = [&](std::size_t, std::size_t, std::size_t,
                            NDArray<T, 2> panel) {
        ++reads;
        ArrayRequire(!fail || context.Rank() != 0, ArrayErrorCode::kNumeric);
        FillInto(panel, T{1});
      };
      const auto write = [&](std::size_t row, std::size_t, std::size_t,
                             NDArray<const T, 2> block) {
        EXPECT_LT(row, 5U);
        writes += block.Size();
        for (std::size_t i = 0; i < block.Size(); ++i) {
          EXPECT_NEAR(std::abs(block.Read(block.LinearOffset(i)) - T{81}), 0,
                      1e-12);
        }
      };
      EXPECT_THROW(work.Execute({{}, 2}, 1, read, write), ArrayError);
      auto excessive = EinsumExecutionPolicy{};
      excessive.max_threads = context.ThreadLimit() + 1;
      EXPECT_THROW(work.Execute(source, 1, read, write, excessive), ArrayError);
      EXPECT_EQ(reads, 0U);
      EXPECT_EQ(writes, 0U);
      fail = true;
      EXPECT_THROW(work.Execute(source, 1, read, write), ArrayError);
      EXPECT_EQ(writes, 0U);
      fail = false;
      const auto allocations = budget.Stats().allocations;
      for (std::uint64_t generation : {2U, 3U}) {
        writes = 0;
        const auto report = work.Execute(source, generation, read, write);
        EXPECT_TRUE(report.complete);
        EXPECT_EQ(report.generation, generation);
        EXPECT_EQ(writes, work.Layout().local_rows * 5);
        EXPECT_EQ(budget.Stats().allocations, allocations);
      }
    }
    EXPECT_THROW(AO2MOStreamLayout<T>::Query(
                     context, frames, request, 1,
                     std::numeric_limits<std::size_t>::max(), 2, false),
                 ArrayError);
    if (context.Size() > 1) {
      EXPECT_THROW(AO2MOStreamLayout<T>::Select(
                       context, frames, request, 65536, 0, 0, false,
                       context.Rank() == 0 ? 1 : 2, 2, 2),
                   ArrayError);
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, StreamBudgetMatchesAllocationsAndSelectsCommonPanels) {
  CheckStreamBudget<double>();
  CheckStreamBudget<std::complex<double>>();
}

template <AO2MOScalar T>
static void CheckSecondHalf(std::size_t nk, std::size_t nl, std::size_t batch) {
  constexpr std::size_t nr = 3, ns = 4, rows = 5, tile = 2;
  const auto number = [](double real, double imag) -> T {
    if constexpr (std::same_as<T, double>) {
      return real;
    } else {
      return {real, imag};
    }
  };
  std::array<T, 5 * nr> c3{};
  std::array<T, 7 * ns> c4{};
  for (std::size_t i = 0; i < c3.size(); ++i) {
    c3[i] = number(0.1 + static_cast<double>(i) * 0.03,
                   -0.2 + static_cast<double>(i) * 0.01);
  }
  for (std::size_t i = 0; i < c4.size(); ++i) {
    c4[i] = number(-0.3 + static_cast<double>(i) * 0.02,
                   0.1 + static_cast<double>(i) * 0.01);
  }
  const std::array<std::size_t, nr> rcols{2, 0, 1};
  const std::array<std::size_t, ns> scols{3, 1, 0, 2};
  const AO2MOSelection<T> left{{{}, AoRepresentation::kSpherical, nk},
                               {{}, 1},
                               NDArray<const T, 2>(c3, {nk, nr}),
                               rcols};
  const AO2MOSelection<T> right{{{}, AoRepresentation::kSpherical, nl},
                                {{}, 1},
                                NDArray<const T, 2>(c4, {nl, ns}),
                                scols};
  BudgetAllocator budget(SystemAllocator(), 65536);
  EXPECT_THROW(
      (AO2MOPairWorkspace<T>(left, right, budget.GetAllocator(), 1, tile)),
      ArrayError);
  EXPECT_THROW((AO2MOPairWorkspace<T>::Query(left, right, 0)), ArrayError);
  EXPECT_THROW((AO2MOPairWorkspace<T>::Query(left, right, tile, 0)),
               ArrayError);
  EXPECT_THROW((AO2MOPairWorkspace<T>::Query(
                   left, right, tile, std::numeric_limits<std::size_t>::max())),
               ArrayError);
  AO2MOPairWorkspace<T> work(left, right, budget.GetAllocator(), 65536, tile,
                             batch);
  const auto allocations = budget.Stats().allocations;
  std::array<T, rows * nr * ns> result{};
  std::array<unsigned, rows * nr * ns> coverage{};
  const auto half = [&](std::size_t row, std::size_t k, std::size_t l) {
    return number(
        0.2 + static_cast<double>(row) * 0.1 + static_cast<double>(k) * 0.03 -
            static_cast<double>(l) * 0.02,
        -0.1 + static_cast<double>(k) * 0.01 + static_cast<double>(l) * 0.03);
  };
  std::size_t actual_reads = 0;
  const auto read = [&](std::size_t row, std::size_t k, std::size_t l,
                        NDArray<T, 2> block) {
    actual_reads += block.Size();
    EXPECT_LE(block.Size(), tile * tile);
    for (std::size_t i = 0; i < block.shape()[0]; ++i) {
      for (std::size_t j = 0; j < block.shape()[1]; ++j) {
        block.At({i, j}) = half(row, k + i, l + j);
      }
    }
  };
  const auto write = [&](std::size_t row, std::size_t r, std::size_t s,
                         NDArray<const T, 2> block) {
    for (std::size_t i = 0; i < block.shape()[0]; ++i) {
      for (std::size_t j = 0; j < block.shape()[1]; ++j) {
        const auto index = (row * nr + r + i) * ns + s + j;
        result[index] = block.At({i, j});
        ++coverage[index];
      }
    }
  };
  auto policy = EinsumExecutionPolicy{};
  policy.max_threads = 0;
  EXPECT_THROW(work.Execute(rows, read, write, policy), ArrayError);
  EXPECT_EQ(actual_reads, 0U);
  for (int repeat = 0; repeat < 2; ++repeat) {
    std::ranges::fill(coverage, 0U);
    actual_reads = 0;
    EXPECT_EQ(work.Execute(rows, read, write), rows * nk * nl * 2);
    EXPECT_EQ(actual_reads, rows * nk * nl * 2);
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t r = 0; r < nr; ++r) {
        for (std::size_t s = 0; s < ns; ++s) {
          T expected{};
          for (std::size_t l = 0; l < nl; ++l) {
            for (std::size_t k = 0; k < nk; ++k) {
              expected += ArrayConjugate(c3[k * nr + rcols[r]]) *
                          c4[l * ns + scols[s]] * half(row, k, l);
            }
          }
          const auto index = (row * nr + r) * ns + s;
          EXPECT_NEAR(std::abs(result[index] - expected), 0, 1e-12);
          EXPECT_EQ(coverage[index], 1U);
        }
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_EQ(work.Execute(0, read, write), 0U);
}

TEST(AO2MO, BoundedSecondHalfMatchesIndependentSumAndReusesWorkspace) {
  for (const auto dims :
       {std::array{5UZ, 7UZ}, std::array{0UZ, 7UZ}, std::array{5UZ, 0UZ}}) {
    for (const auto batch : {1UZ, 3UZ}) {
      CheckSecondHalf<double>(dims[0], dims[1], batch);
      CheckSecondHalf<std::complex<double>>(dims[0], dims[1], batch);
    }
  }
}

template <AO2MOScalar T, std::size_t spins>
static void CheckSpinSecondHalf(std::size_t nk, std::size_t nl,
                                std::size_t batch) {
  constexpr std::size_t rows = 5, nr = 3, ns = 4, tile = 2;
  const auto number = [](double real, double imag) -> T {
    if constexpr (std::same_as<T, double>) {
      return real;
    } else {
      return {real, imag};
    }
  };
  std::array<T, spins * 5 * nr> c3{};
  std::array<T, spins * 7 * ns> c4{};
  for (std::size_t i = 0; i < c3.size(); ++i) {
    c3[i] = number(.1 + static_cast<double>(i) * .03,
                   -.2 + static_cast<double>(i) * .01);
  }
  for (std::size_t i = 0; i < c4.size(); ++i) {
    c4[i] = number(-.3 + static_cast<double>(i) * .02,
                   .1 + static_cast<double>(i) * .01);
  }
  const auto saved3 = c3;
  const auto saved4 = c4;
  const std::array<std::size_t, nr> rcols{2, 0, 2};
  const std::array<std::size_t, ns> scols{3, 1, 0, 2};
  std::array<AO2MOSelection<T>, spins> left, right;
  for (std::size_t spin = 0; spin < spins; ++spin) {
    left[spin] = {
        {{1}, AoRepresentation::kSpherical, nk},
        {{}, spin + 1},
        {std::span<const T>(c3).subspan(spin * 5 * nr, 5 * nr), {nk, nr}},
        rcols};
    right[spin] = {
        {{2}, AoRepresentation::kSpherical, nl},
        {{}, spin + 1},
        {std::span<const T>(c4).subspan(spin * 7 * ns, 7 * ns), {nl, ns}},
        scols};
  }
  using Work = AO2MOPairWorkspace<T, spins>;
  BudgetAllocator budget(SystemAllocator(), 65536);
  EXPECT_THROW(Work(left, right, budget.GetAllocator(), 1, tile, batch),
               ArrayError);
  Work work(left, right, budget.GetAllocator(), 65536, tile, batch);
  EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
  if constexpr (spins == 2) {
    auto wrong = right;
    wrong[1].frame.identity[0] ^= 1;
    EXPECT_THROW(Work::Query(left, wrong, tile, batch), ArrayError);
  }
  std::ranges::fill(c3, T{});
  std::ranges::fill(c4, T{});
  std::array<T, rows * nr * ns> out{};
  std::array<unsigned, rows * nr * ns> visits{};
  std::size_t reads = 0;
  const auto half = [&](std::size_t row, std::size_t k, std::size_t l) {
    return number(
        .2 + static_cast<double>(row) * .1 + static_cast<double>(k) * .03 -
            static_cast<double>(l) * .02,
        -.1 + static_cast<double>(k) * .01 + static_cast<double>(l) * .03);
  };
  const auto read = [&](std::size_t row, std::size_t k, std::size_t l,
                        NDArray<T, 2> block) {
    reads += block.Size();
    for (std::size_t i = 0; i < block.shape()[0]; ++i) {
      for (std::size_t j = 0; j < block.shape()[1]; ++j) {
        block.At({i, j}) = half(row, k + i, l + j);
      }
    }
  };
  const auto batch_write = [&](std::size_t row, std::size_t r, std::size_t s,
                               NDArray<const T, 3> block) {
    EXPECT_LE(block.shape()[0], batch);
    EXPECT_TRUE(block.IsContiguous());
    for (std::size_t b = 0; b < block.shape()[0]; ++b) {
      for (std::size_t i = 0; i < block.shape()[1]; ++i) {
        for (std::size_t j = 0; j < block.shape()[2]; ++j) {
          const auto index = ((row + b) * nr + r + i) * ns + s + j;
          out[index] = block.At({b, i, j});
          ++visits[index];
        }
      }
    }
  };
  const auto allocations = budget.Stats().allocations;
  for (int mode = 0; mode < 3; ++mode) {
    reads = 0;
    std::ranges::fill(visits, 0U);
    std::ranges::fill(out, T{99});
    const auto count =
        mode < 2 ? work.ExecuteBatches(rows, read, batch_write)
                 : work.Execute(
                       rows, read,
                       [&](std::size_t row, std::size_t r, std::size_t s,
                           NDArray<const T, 2> block) {
                         for (std::size_t i = 0; i < block.shape()[0]; ++i) {
                           for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                             const auto index = (row * nr + r + i) * ns + s + j;
                             out[index] = block.At({i, j});
                             ++visits[index];
                           }
                         }
                       });
    EXPECT_EQ(count, rows * nk * nl * 2);
    EXPECT_EQ(reads, count);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t r = 0; r < nr; ++r) {
        for (std::size_t s = 0; s < ns; ++s) {
          T expected{};
          for (std::size_t spin = 0; spin < spins; ++spin) {
            for (std::size_t l = 0; l < nl; ++l) {
              for (std::size_t k = 0; k < nk; ++k) {
                expected +=
                    ArrayConjugate(saved3[(spin * 5 + k) * nr + rcols[r]]) *
                    saved4[(spin * 7 + l) * ns + scols[s]] * half(row, k, l);
              }
            }
          }
          const auto index = (row * nr + r) * ns + s;
          EXPECT_NEAR(std::abs(out[index] - expected), 0., 1e-11);
          EXPECT_EQ(visits[index], 1U);
        }
      }
    }
  }
  auto policy = EinsumExecutionPolicy{};
  policy.max_threads = 0;
  EXPECT_THROW(work.ExecuteBatches(rows, read, batch_write, policy),
               ArrayError);
  EXPECT_EQ(work.ExecuteBatches(0, read, batch_write), 0U);
}

TEST(AO2MO, FusedSpinSecondHalfBatchesShareReadsAndPreserveSnapshots) {
  for (const auto dims :
       {std::array{5UZ, 7UZ}, std::array{0UZ, 7UZ}, std::array{5UZ, 0UZ}}) {
    for (const auto batch : {1UZ, 3UZ}) {
      CheckSpinSecondHalf<double, 1>(dims[0], dims[1], batch);
      CheckSpinSecondHalf<std::complex<double>, 1>(dims[0], dims[1], batch);
      CheckSpinSecondHalf<std::complex<double>, 2>(dims[0], dims[1], batch);
    }
  }
}

template <AO2MOScalar T>
static void CheckHalfRelay() {
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    constexpr std::size_t rows = 5, columns = 13, width = 2, tile_rows = 2;
    const auto ranks = static_cast<std::size_t>(context.Size());
    const auto rank = static_cast<std::size_t>(context.Rank());
    const auto stripe = ranks * width;
    BudgetAllocator budget(SystemAllocator(), 1024UZ * 1024);
    const auto allocator = budget.GetAllocator();
    GlobalArray<T, 2> relay(context, allocator,
                            {.shape = {rows, stripe},
                             .tile_shape = {tile_rows, stripe},
                             .distribution = GlobalArrayDistribution::kCyclic});
    std::size_t local_rows = 0;
    for (std::size_t first = rank * tile_rows; first < rows;
         first += ranks * tile_rows) {
      local_rows += std::min(tile_rows, rows - first);
    }
    auto stored = Buffer<T>::Create(allocator, local_rows * columns).Value();
    auto coverage =
        Buffer<unsigned>::Create(allocator, local_rows * columns).Value();
    std::array<T, rows * width> panel_values{};
    std::array<T, 1> scratch{};
    const NDArray<T, 2> panel(panel_values, {rows, width});
    std::size_t produced = 0, consumed = 0;
    bool fail_produce = false, fail_consume = false;
    std::uint64_t epoch = 1;
    const auto value = [&](std::size_t row, std::size_t column) -> T {
      const double real =
          static_cast<double>(epoch * 1000 + row * 100 + column);
      if constexpr (std::same_as<T, double>) {
        return real;
      } else {
        return {real, -real / 2};
      }
    };
    const auto produce = [&](std::size_t begin, NDArray<T, 2> block) {
      ++produced;
      ArrayRequire(!fail_produce || rank != 0, ArrayErrorCode::kNumeric);
      for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < block.shape()[1]; ++j) {
          block.At({i, j}) = value(i, begin + j);
        }
      }
    };
    const auto consume = [&](std::size_t global, std::size_t compact,
                             std::size_t begin, NDArray<const T, 2> block) {
      ++consumed;
      ArrayRequire(!fail_consume || rank != 0, ArrayErrorCode::kNumeric);
      EXPECT_LT(global, rows);
      EXPECT_LE(compact + block.shape()[0], local_rows);
      for (std::size_t i = 0; i < block.shape()[0]; ++i) {
        for (std::size_t j = 0; j < block.shape()[1]; ++j) {
          const auto index = (compact + i) * columns + begin + j;
          stored.Span()[index] = block.At({i, j});
          ++coverage.Span()[index];
        }
      }
    };
    EXPECT_THROW(
        RelayAO2MOHalfInto(context, relay.Handle(), columns, panel,
                           std::span<T>(scratch), epoch, produce, consume, 1),
        ArrayError);
    EXPECT_THROW(RelayAO2MOHalfInto(context, relay.Handle(), columns, panel,
                                    std::span(panel_values).first(1), epoch,
                                    produce, consume),
                 ArrayError);
    const std::array<std::size_t, 4> bad_boundaries{0, 1, 1, columns};
    EXPECT_THROW(RelayAO2MOHalfInto(context, relay.Handle(), columns, panel,
                                    std::span<T>(scratch), epoch, produce,
                                    consume, kMaxAllocation, bad_boundaries),
                 ArrayError);
    EXPECT_EQ(produced, 0U);
    EXPECT_EQ(consumed, 0U);
    if (ranks > 1) {
      EXPECT_THROW(RelayAO2MOHalfInto(context, relay.Handle(), columns, panel,
                                      std::span<T>(scratch), rank == 0 ? 1 : 2,
                                      produce, consume),
                   ArrayError);
    }
    const std::array<std::size_t, 9> boundaries{0, 1, 3, 4, 6, 8, 9, 11, 13};
    if (ranks > 1) {
      auto mismatch = boundaries;
      if (rank == 0) {
        mismatch[1] = 2;
      }
      EXPECT_THROW(RelayAO2MOHalfInto(context, relay.Handle(), columns, panel,
                                      std::span<T>(scratch), epoch, produce,
                                      consume, kMaxAllocation, mismatch),
                   ArrayError);
    }
    const auto allocations = budget.Stats().allocations;
    fail_produce = true;
    EXPECT_THROW(
        RelayAO2MOHalfInto(context, relay.Handle(), columns, panel,
                           std::span<T>(scratch), epoch, produce, consume),
        ArrayError);
    EXPECT_THROW(relay.Handle().Sync(), ArrayError);
    fail_produce = false;
    fail_consume = true;
    EXPECT_THROW(
        RelayAO2MOHalfInto(context, relay.Handle(), columns, panel,
                           std::span<T>(scratch), epoch, produce, consume),
        ArrayError);
    EXPECT_THROW(relay.Handle().Sync(), ArrayError);
    fail_consume = false;
    for (epoch = 2; epoch < 4; ++epoch) {
      std::ranges::fill(coverage.Span(), 0U);
      const auto report =
          RelayAO2MOHalfInto(context, relay.Handle(), columns, panel,
                             std::span<T>(scratch), epoch, produce, consume);
      EXPECT_TRUE(report.complete);
      EXPECT_EQ(report.generation, epoch);
      EXPECT_EQ(report.rounds, columns / stripe + (columns % stripe != 0));
      std::size_t own_columns = 0;
      for (std::size_t j = 0; j < columns; ++j) {
        own_columns += (j / width) % ranks == rank;
      }
      EXPECT_EQ(report.logical_bytes, rows * own_columns * sizeof(T));
      EXPECT_EQ(report.local_bytes, local_rows * own_columns * sizeof(T));
      EXPECT_EQ(report.remote_bytes,
                (rows - local_rows) * own_columns * sizeof(T));
      EXPECT_EQ(report.transfer_fragments, rows * own_columns);
      EXPECT_EQ(report.mpi_put_flushes, ranks > 1 ? rows * own_columns : 0);
      std::size_t compact = 0;
      for (std::size_t first = rank * tile_rows; first < rows;
           first += ranks * tile_rows) {
        for (std::size_t i = 0; i < std::min(tile_rows, rows - first);
             ++i, ++compact) {
          for (std::size_t j = 0; j < columns; ++j) {
            EXPECT_EQ(stored.Span()[compact * columns + j],
                      value(first + i, j));
            EXPECT_EQ(coverage.Span()[compact * columns + j], 1U);
          }
        }
      }
      EXPECT_EQ(budget.Stats().allocations, allocations);
      EXPECT_THROW(relay.Handle().Sync(), ArrayError);
    }
    std::ranges::fill(coverage.Span(), 0U);
    const auto partitioned = RelayAO2MOHalfInto(
        context, relay.Handle(), columns, panel, std::span<T>(scratch), epoch,
        produce, consume, kMaxAllocation, boundaries);
    EXPECT_TRUE(partitioned.complete);
    EXPECT_EQ(partitioned.rounds, 8 / ranks + (8 % ranks != 0));
    std::size_t compact_row = 0;
    for (std::size_t first = rank * tile_rows; first < rows;
         first += ranks * tile_rows) {
      for (std::size_t i = 0; i < std::min(tile_rows, rows - first);
           ++i, ++compact_row) {
        for (std::size_t j = 0; j < columns; ++j) {
          EXPECT_EQ(stored.Span()[compact_row * columns + j],
                    value(first + i, j));
          EXPECT_EQ(coverage.Span()[compact_row * columns + j], 1U);
        }
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
#if defined(AUTOQC_USE_HDF5)
    std::array<char, 512> path{};
    const auto formatted = msg::format_to_n(
        path.data(), path.size() - 1, "{}/ao2mo-half-{}-{}.h5",
        AUTOQC_TEST_TMP_DIR,
        std::chrono::steady_clock::now().time_since_epoch().count(), rank);
    context.Require(formatted.size >= 0 &&
                        static_cast<std::size_t>(formatted.size) < path.size(),
                    ArrayErrorCode::kBounds);
    *formatted.out = '\0';
    const HdfStoragePolicy local{StorageScope::kRankLocal};
    IOPlan<T, 2> io(allocator, 64);
    struct Dataset {
      HdfDataset<T, 2> data;
      Dataset(HdfFile& file, std::size_t count, bool create)
          : data(create ? file.Create<T, 2>("half", {{count, columns}})
                        : file.Open<T, 2>("half")) {}
    };
    {
      HdfFile file(context, allocator, path.data(),
                   HdfFileMode::kCreateExclusive, epoch, {}, nullptr, local);
      std::optional<Dataset> dataset;
      context.Validate([&] { dataset.emplace(file, local_rows, true); });
      const auto report = RelayAO2MOHalfInto(
          context, relay.Handle(), columns, panel, std::span<T>(scratch), epoch,
          produce,
          [&](std::size_t, std::size_t compact, std::size_t begin,
              NDArray<const T, 2> block) {
            dataset->data.WriteBlock({compact, begin}, block, io);
          });
      EXPECT_TRUE(report.complete);
      context.Validate([&] { dataset->data.Close(); });
      dataset.reset();
      file.Flush();
      file.Close();
    }
    {
      HdfFile file(context, allocator, path.data(), HdfFileMode::kReadOnly, 0,
                   {}, nullptr, local);
      context.Require(file.Generation() == epoch, ArrayErrorCode::kLayout);
      std::optional<Dataset> dataset;
      context.Validate([&] { dataset.emplace(file, local_rows, false); });
      const std::array<T, 3> c3{T{1}, T{2}, T{-1}};
      std::array<T, columns * 4> c4{};
      for (std::size_t i = 0; i < c4.size(); ++i) {
        c4[i] = T(1.0 / (1 + static_cast<double>(i)));
      }
      const std::array<std::size_t, 3> rcols{0, 1, 2};
      const std::array<std::size_t, 4> scols{0, 1, 2, 3};
      const AO2MOSelection<T> left{{{}, AoRepresentation::kSpherical, 1},
                                   {{}, 1},
                                   NDArray<const T, 2>(c3, {1, 3}),
                                   rcols};
      const AO2MOSelection<T> right{{{}, AoRepresentation::kSpherical, columns},
                                    {{}, 1},
                                    NDArray<const T, 2>(c4, {columns, 4}),
                                    scols};
      std::optional<AO2MOPairWorkspace<T>> second;
      context.Validate(
          [&] { second.emplace(left, right, allocator, 65536, 2); });
      context.Validate([&] {
        EXPECT_EQ(dataset->data.Describe().shape,
                  (std::array<std::size_t, 2>{local_rows, columns}));
        std::array<T, 3> values{};
        std::size_t compact = 0;
        for (std::size_t first = rank * tile_rows; first < rows;
             first += ranks * tile_rows) {
          for (std::size_t i = 0; i < std::min(tile_rows, rows - first);
               ++i, ++compact) {
            for (std::size_t begin = 0; begin < columns;
                 begin += values.size()) {
              const auto count = std::min(values.size(), columns - begin);
              NDArray<T, 2> block(values, {1, count});
              dataset->data.ReadBlockInto({compact, begin}, block, io);
              for (std::size_t j = 0; j < count; ++j) {
                EXPECT_EQ(values[j], value(first + i, begin + j));
              }
            }
          }
        }
        std::size_t written = 0;
        const auto read_count = second->Execute(
            local_rows,
            [&](std::size_t row, std::size_t k, std::size_t l,
                NDArray<T, 2> block) {
              EXPECT_EQ(k, 0U);
              dataset->data.ReadBlockInto({row, l}, block, io);
            },
            [&](std::size_t row, std::size_t r, std::size_t s,
                NDArray<const T, 2> block) {
              const auto global = (row / tile_rows * ranks + rank) * tile_rows +
                                  row % tile_rows;
              for (std::size_t i = 0; i < block.shape()[0]; ++i) {
                for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                  T expected{};
                  for (std::size_t l = 0; l < columns; ++l) {
                    expected += ArrayConjugate(c3[r + i]) * c4[l * 4 + s + j] *
                                value(global, l);
                  }
                  EXPECT_NEAR(std::abs(block.At({i, j}) - expected), 0, 1e-10);
                  ++written;
                }
              }
            });
        EXPECT_EQ(read_count, local_rows * columns * 2);
        EXPECT_EQ(written, local_rows * 3 * 4);
        dataset->data.Close();
      });
      dataset.reset();
      file.Close();
    }
    context.Require(std::remove(path.data()) == 0, ArrayErrorCode::kLayout);
#endif
    const auto calls = produced + consumed;
    const auto empty =
        RelayAO2MOHalfInto(context, relay.Handle(), 0, panel, std::span<T>{},
                           epoch, produce, consume);
    EXPECT_TRUE(empty.complete);
    EXPECT_EQ(empty.rounds, 0U);
    EXPECT_EQ(produced + consumed, calls);
    GlobalArray<T, 2> empty_relay(
        context, allocator,
        {.shape = {0, stripe},
         .tile_shape = {tile_rows, stripe},
         .distribution = GlobalArrayDistribution::kCyclic});
    const auto no_rows = RelayAO2MOHalfInto(
        context, empty_relay.Handle(), columns, NDArray<T, 2>({}, {0, width}),
        std::span<T>{}, epoch, produce, consume);
    EXPECT_TRUE(no_rows.complete);
    EXPECT_EQ(produced + consumed, calls);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(AO2MO, BoundedHalfRelayHasUniqueOwnersAndRecoversFromLocalFailures) {
  CheckHalfRelay<double>();
  CheckHalfRelay<std::complex<double>>();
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

TEST(AO2MO, PartialJKProjectsMixedCoefficientsToUniqueOwners) {
  CheckPartialJKOwners<false>();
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

TEST(AO2MO, ExplicitGtoPanelsReuseBindingForOrderedNoncanonicalTasks) {
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const auto molecule = Mole::Create()
                              .Atom("O", 0, 0, 0)
                              .Atom("H", 0, .757, .587)
                              .Atom("H", 0, -.757, .587)
                              .Basis("sto-3g")
                              .Build();
    const auto allocator = molecule.GetAllocator();
    const std::array inputs{molecule.View()};
    const auto check = [&]<class T>(AoRepresentation representation,
                                    GtoOperator op) {
      GtoRequest source{GtoBackend::kLibcint, op, representation};
      source.memory_mode = GtoMemoryMode::kAllowExternal;
      source.components = op == GtoOperator::kP1VXP1 ? 3 : 1;
      BudgetAllocator budget(allocator);
      const GtoPlan plan(source, molecule.View(), GtoSymmetry::kS1,
                         budget.GetAllocator());
      GtoEngine engine(plan, inputs, budget.GetAllocator());
      constexpr auto count = GtoEngine::kBatchLimit;
      std::array<GtoTask, count> tasks{};
      const auto shells = molecule.View().layout.shells.size();
      const auto ao =
          molecule.View()
              .layout.ao_loc[static_cast<std::size_t>(representation)];
      for (std::size_t t = 0; t < count; ++t) {
        // Ordered pairs include i<j and bra<ket, not just unique s8 tasks.
        tasks[t] = GtoTask{
            {GtoShell{0, t % shells}, GtoShell{0, (t / shells + 1) % shells},
             GtoShell{0, (t + 2) % shells}, GtoShell{0, (t / 3) % shells}}};
      }
      const GtoPlan oracle_plan(source, inputs, tasks, allocator);
      GtoEngine oracle(oracle_plan, inputs, allocator);
      std::array<std::array<std::size_t, 5>, count> shapes{};
      std::array<std::array<std::ptrdiff_t, 5>, count> strides{};
      std::size_t max_size = 0;
      const std::size_t rank = source.components == 1 ? 4 : 5;
      for (std::size_t t = 0; t < count; ++t) {
        if (rank == 5) {
          shapes[t][0] = 3;
        }
        for (std::size_t axis = 0; axis < 4; ++axis) {
          const auto shell = tasks[t].axes[axis].shell;
          shapes[t][rank - 4 + axis] = ao[shell + 1] - ao[shell];
        }
        const auto shape = std::span(shapes[t]).first(rank);
        ContiguousStrides(shape, std::span(strides[t]).first(rank),
                          ArrayOrder::kRowMajor);
        max_size = std::max(max_size, ArrayProduct(shape));
      }
      auto actual = GtoAllocate<T>(allocator, count * max_size);
      auto expected = GtoAllocate<T>(allocator, count * max_size);
      auto panel_scratch = GtoAllocate<T>(
          budget.GetAllocator(), AO2MOGtoPanelElements(plan, molecule.View()));
      auto panel_output = GtoAllocate<T>(budget.GetAllocator(), max_size);
      PmrResource resource(allocator);
      std::pmr::vector<NDArray<T>> outputs(&resource), references(&resource);
      outputs.reserve(count);
      references.reserve(count);
      for (std::size_t t = 0; t < count; ++t) {
        outputs.emplace_back(actual.Span().subspan(t * max_size, max_size),
                             std::span(shapes[t]).first(rank),
                             std::span(strides[t]).first(rank));
        references.emplace_back(expected.Span().subspan(t * max_size, max_size),
                                std::span(shapes[t]).first(rank),
                                std::span(strides[t]).first(rank));
      }
      const std::span<const NDArray<T>> batch(outputs), reference(references);
      std::ranges::fill(actual.Span(), T{17});
      const auto saved = tasks.back();
      tasks.back().axes[3].shell = shells;
      EXPECT_THROW(engine.ComputeTasksInto(inputs, tasks, batch), ArrayError);
      EXPECT_TRUE(
          std::ranges::all_of(actual.Span(), [](T x) { return x == T{17}; }));
      tasks.back() = saved;
      const auto last = outputs.back();
      outputs.back() = outputs.front();
      EXPECT_THROW(engine.ComputeTasksInto(inputs, tasks, batch), ArrayError);
      EXPECT_TRUE(
          std::ranges::all_of(actual.Span(), [](T x) { return x == T{17}; }));
      outputs.back() = last;
      std::array<GtoTask, count + 1> too_many{};
      EXPECT_THROW(engine.ComputeTasksInto(inputs, too_many, batch),
                   ArrayError);
      EXPECT_NO_THROW(
          engine.ComputeTasksInto(inputs, {}, std::span<const NDArray<T>>{}));
      const auto allocations = budget.Stats().allocations;
      oracle.ComputeBatch(inputs, 0, reference);
      for (std::size_t t = 0; t < count; ++t) {
        const auto is = tasks[t].axes[0].shell;
        const auto js = tasks[t].axes[1].shell;
        const auto ks = tasks[t].axes[2].shell;
        const auto ls = tasks[t].axes[3].shell;
        const NDArray<T, 2> panel(panel_output.Span(),
                                  {ao[is + 1] - ao[is], ao[js + 1] - ao[js]});
        for (std::size_t comp = 0; comp < source.components; ++comp) {
          EXPECT_EQ(
              ReadAO2MOGtoPanelInto(plan, engine, molecule.View(),
                                    ao[ks] * ao.back() + ao[ls], ao[is], ao[js],
                                    panel, panel_scratch.Span(), comp),
              1U);
          for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
            for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
              const auto index =
                  ((comp * panel.shape()[0] + i) * panel.shape()[1] + j) *
                  (ao[ks + 1] - ao[ks]) * (ao[ls + 1] - ao[ls]);
              EXPECT_NEAR(
                  std::abs(panel.At({i, j}) - references[t].data()[index]), 0,
                  2e-11);
            }
          }
        }
      }
      for (int repeat = 1; repeat <= 2; ++repeat) {
        engine.ComputeTasksInto(
            inputs, tasks, batch,
            repeat == 1 ? GtoWrite::kAssign : GtoWrite::kAccumulate);
        EXPECT_EQ(budget.Stats().allocations, allocations);
        for (std::size_t t = 0; t < count; ++t) {
          for (std::size_t i = 0; i < outputs[t].Size(); ++i) {
            EXPECT_NEAR(
                std::abs(outputs[t].data()[i] -
                         static_cast<double>(repeat) * references[t].data()[i]),
                0., 2e-11);
          }
        }
      }
    };
    check.template operator()<double>(AoRepresentation::kSpherical,
                                      GtoOperator::kCoulomb);
    check.template operator()<std::complex<double>>(AoRepresentation::kSpinor,
                                                    GtoOperator::kCoulomb);
    check.template operator()<double>(AoRepresentation::kSpherical,
                                      GtoOperator::kP1VXP1);
  }
  context.Close();
  runtime.Shutdown();
}

template <AO2MOScalar T, std::size_t spins>
static void CheckGtoHalf(ExecutionContext& context, const Mole& molecule) {
  using Work = AO2MOGtoHalfWorkspace<T, spins>;
  using Selections = typename Work::Selections;
  static_assert(
      !std::is_constructible_v<Work, GtoPlan&&, MoleView, const Selections&,
                               const Selections&, Allocator, std::size_t>);
  const auto allocator = molecule.GetAllocator();
  const auto mol = molecule.View();
  const auto frame = MakeAOFrame(mol, AoRepresentation::kSpherical);
  const auto n = frame.dimension, pairs = n * (n + 1) / 2;
  GtoRequest source{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                    AoRepresentation::kSpherical};
  source.memory_mode = GtoMemoryMode::kAllowExternal;
  const GtoPlan plan(source, mol, GtoSymmetry::kS1, allocator);
  auto local = context.Local();
  auto ao = GtoAllocate<double>(allocator, n * n * n * n);
  const NDArray<double, 4> ao_view(ao.Span(), {n, n, n, n});
  plan.Into(mol, ao_view.AsDynamic(), allocator, local);
  auto coefficients = GtoAllocate<T>(allocator, 2 * spins * n * 3);
  const auto initialize = [&] {
    for (std::size_t i = 0; i < coefficients.Size(); ++i) {
      if constexpr (std::same_as<T, double>) {
        coefficients.Span()[i] =
            static_cast<double>(static_cast<int>(i * 7 % 19) - 9) / 13.;
      } else {
        coefficients.Span()[i] = {
            static_cast<double>(static_cast<int>(i * 7 % 19) - 9) / 13.,
            static_cast<double>(static_cast<int>(i * 11 % 23) - 11) / 17.};
      }
    }
  };
  initialize();
  const std::array<std::size_t, 3> p{2, 0, 2};
  const std::array<std::size_t, 2> q{1, 0};
  Selections left, right;
  for (std::size_t spin = 0; spin < spins; ++spin) {
    left[spin] = {frame,
                  {{}, 1},
                  {coefficients.Span().subspan(spin * n * 3, n * 3), {n, 3}},
                  p};
    right[spin] = {
        frame,
        {{}, 2},
        {coefficients.Span().subspan((spins + spin) * n * 3, n * 3), {n, 3}},
        q};
  }
  auto expected = GtoAllocate<T>(allocator, pairs * 6);
  // Full ordered i,j sums, independent of the production pair mapper and GEMMs.
  std::size_t pair = 0;
  for (std::size_t k = 0; k < n; ++k) {
    for (std::size_t l = 0; l <= k; ++l, ++pair) {
      for (std::size_t a = 0; a < p.size(); ++a) {
        for (std::size_t b = 0; b < q.size(); ++b) {
          T value{};
          for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              for (std::size_t spin = 0; spin < spins; ++spin) {
                value += ArrayConjugate(left[spin].coefficients.At({i, p[a]})) *
                         right[spin].coefficients.At({j, q[b]}) *
                         ao.Span()[((i * n + j) * n + k) * n + l];
              }
            }
          }
          expected.Span()[pair * 6 + a * 2 + b] = value;
        }
      }
    }
  }
  auto actual = GtoAllocate<T>(allocator, pairs * 6);
  auto visits = GtoAllocate<std::size_t>(allocator, pairs * 6);
  std::size_t shell_batch = 1;
  const auto loc = mol.layout.ao_loc[1];
  for (std::size_t k = 1; k < loc.size(); ++k) {
    for (std::size_t l = 1; l <= k; ++l) {
      const auto nk = loc[k] - loc[k - 1], nl = loc[l] - loc[l - 1];
      shell_batch = std::max(shell_batch, k == l ? nk * (nk + 1) / 2 : nk * nl);
    }
  }
  for (const auto tile : {1UZ, 2UZ, 64UZ}) {
    const auto columns = tile == 64 ? 32UZ : tile;
    const auto layout = Work::Query(plan, mol, left, right, columns, tile);
    if constexpr (spins == 1) {
      EXPECT_EQ(layout.values.counts[3], 0U);
    }
    EXPECT_EQ(layout.columns, std::min(columns, shell_batch));
    EXPECT_EQ(
        layout.Bytes(),
        Work::Query(plan, mol, left, right, layout.columns, tile).Bytes());
    BudgetAllocator parent(allocator, layout.Bytes());
    EXPECT_THROW(Work(plan, mol, left, right, parent.GetAllocator(),
                      layout.Bytes() - 1, columns, tile),
                 ArrayError);
    EXPECT_EQ(parent.Stats().live_bytes, 0U);
    {
      Work work(plan, mol, left, right, parent.GetAllocator(), layout.Bytes(),
                columns, tile);
      EXPECT_EQ(work.Bytes(), layout.Bytes());
      EXPECT_EQ(work.Bytes(), parent.Stats().live_bytes + sizeof(work));
      EXPECT_EQ(work.SourceKey(), plan.Key());
      std::ranges::fill(coefficients.Span(), T{});
      const auto allocations = parent.Stats().allocations;
      std::ranges::fill(actual.Span(), T{99});
      EXPECT_THROW(work.ReadInto(pairs, NDArray<T, 2>(actual.Span(), {6, 1})),
                   ArrayError);
      EXPECT_THROW(work.ReadInto(0, NDArray<T, 2>(actual.Span(), {5, 1})),
                   ArrayError);
      EXPECT_TRUE(
          std::ranges::all_of(actual.Span(), [](T x) { return x == T{99}; }));
      const auto sink = [&](std::size_t, std::span<const std::size_t> indices,
                            std::size_t a, std::size_t b,
                            NDArray<const T, 3> block) {
        for (std::size_t row = 0; row < indices.size(); ++row) {
          for (std::size_t i = 0; i < block.shape()[1]; ++i) {
            for (std::size_t j = 0; j < block.shape()[2]; ++j) {
              const auto offset = indices[row] * 6 + (a + i) * 2 + b + j;
              actual.Span()[offset] = block.At({row, i, j});
              ++visits.Span()[offset];
            }
          }
        }
      };
      for (int mode = 0; mode < 3; ++mode) {
        std::ranges::fill(actual.Span(), T{99});
        std::ranges::fill(visits.Span(), 0UZ);
        if (mode == 0) {
          EXPECT_GT(work.Execute(sink), 0U);
        } else if (mode == 1) {
          EXPECT_GT(work.Execute(0, pairs / 2, sink), 0U);
          EXPECT_GT(work.Execute(pairs / 2, pairs - pairs / 2, sink), 0U);
        } else {
          const auto ranks = static_cast<std::size_t>(context.Size());
          GlobalArray<T, 2> relay(
              context, allocator,
              {.shape = {6, ranks * 2},
               .tile_shape = {2, ranks * 2},
               .distribution = GlobalArrayDistribution::kCyclic});
          std::array<T, 12> panel{}, transfer{};
          const auto report = RelayAO2MOHalfInto(
              context, relay.Handle(), pairs, NDArray<T, 2>(panel, {6, 2}),
              std::span<T>(transfer), 1,
              [&](std::size_t first, NDArray<T, 2> target) {
                work.ReadInto(first, target);
              },
              [&](std::size_t row, std::size_t, std::size_t first,
                  NDArray<const T, 2> block) {
                for (std::size_t i = 0; i < block.shape()[0]; ++i) {
                  for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                    const auto index = (first + j) * 6 + row + i;
                    actual.Span()[index] = block.At({i, j});
                    ++visits.Span()[index];
                  }
                }
              });
          EXPECT_TRUE(report.complete);
        }
        EXPECT_EQ(work.Execute(pairs, 0, sink), 0U);
        EXPECT_THROW(work.Execute(pairs, 1, sink), ArrayError);
        EXPECT_THROW(work.Execute(pairs + 1, 0, sink), ArrayError);
        for (std::size_t i = 0; i < actual.Size(); ++i) {
          const bool owned =
              mode < 2 ||
              ((i % 6) / 2) % static_cast<std::size_t>(context.Size()) ==
                  static_cast<std::size_t>(context.Rank());
          EXPECT_EQ(visits.Span()[i], owned ? 1U : 0U);
          EXPECT_NEAR(
              std::abs(actual.Span()[i] - (owned ? expected.Span()[i] : T{99})),
              0., 3e-12);
        }
      }
      const NDArray<T, 2> reverse(actual.Span(), {6, pairs}, {-1, -6},
                                  actual.Size() - 1);
      std::ranges::fill(actual.Span(), T{99});
      EXPECT_GT(work.ReadInto(0, reverse), 0U);
      for (std::size_t pair = 0; pair < pairs; ++pair) {
        for (std::size_t row = 0; row < 6; ++row) {
          EXPECT_NEAR(std::abs(reverse.At({row, pair}) -
                               expected.Span()[pair * 6 + row]),
                      0., 3e-12);
        }
      }
      EXPECT_EQ(parent.Stats().allocations, allocations);
    }
    EXPECT_EQ(parent.Stats().live_bytes, 0U);
    initialize();
  }
  BudgetAllocator parent(allocator);
  auto empty = left;
  for (auto& selection : empty) {
    selection.columns = {};
  }
  Work no_output(plan, mol, empty, right, parent.GetAllocator(), 1 << 20);
  EXPECT_EQ(no_output.Execute([](auto&&...) { ADD_FAILURE(); }), 0U);
  auto wrong = left;
  wrong[0].frame.identity[0] ^= 1;
  EXPECT_THROW(Work::Query(plan, mol, wrong, right), ArrayError);
  EXPECT_THROW(Work::Query(plan, mol, left, right, 0), ArrayError);
  EXPECT_THROW(Work::Query(plan, mol, left, right,
                           std::numeric_limits<std::size_t>::max()),
               ArrayError);
  EinsumExecutionPolicy policy;
  policy.max_threads = 0;
  EXPECT_THROW(Work(plan, mol, left, right, parent.GetAllocator(), 1 << 20, 32,
                    64, policy),
               ArrayError);
  coefficients.Span()[p[0]] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(Work::Query(plan, mol, left, right), ArrayError);
  local.Close();
}

TEST(AO2MO, GtoHalfBoundsQuartersSnapshotsRangesAndResources) {
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  {
    const auto water = Mole::Create()
                           .Atom("O", 0, 0, 0)
                           .Atom("H", 0, .757, .587)
                           .Atom("H", 0, -.757, .587)
                           .Basis("sto-3g")
                           .Build();
    CheckGtoHalf<double, 1>(context, water);
    CheckGtoHalf<std::complex<double>, 1>(context, water);
    CheckGtoHalf<std::complex<double>, 2>(context, water);
    const auto oxygen =
        Mole::Create().Atom("O", 0, 0, 0).Basis("cc-pvdz").Build();
    CheckGtoHalf<double, 1>(context, oxygen);
    CheckGtoHalf<std::complex<double>, 1>(context, oxygen);
    CheckGtoHalf<std::complex<double>, 2>(context, oxygen);
  }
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

TEST(AO2MO, GtoPanelsFeedFourBoundedQuartersWithIndependentCoefficients) {
  using T = std::complex<double>;
  Runtime runtime(AO2MOTestRuntime());
  ExecutionContext context(runtime);
  auto local = context.Local();
  {
    const auto molecule = Mole::Create()
                              .Atom("O", 0, 0, 0)
                              .Atom("H", 0, .757, .587)
                              .Atom("H", 0, -.757, .587)
                              .Basis("sto-3g")
                              .Build();
    BudgetAllocator budget(molecule.GetAllocator(), 8UZ * 1024 * 1024);
    const auto allocator = budget.GetAllocator();
    const auto view = molecule.View();
    constexpr std::size_t n = 7;
    ASSERT_EQ(molecule.NumAOs(AoRepresentation::kSpherical), n);
    GtoRequest source{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                      AoRepresentation::kSpherical};
    source.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan plan(source, view, GtoSymmetry::kS1, allocator);
    const std::array inputs{view};
    GtoEngine engine(plan, inputs, allocator);
    auto scratch =
        Buffer<double>::Create(allocator, AO2MOGtoPanelElements(plan, view))
            .Value();
    std::array<T, n * 2> c1{}, c4{};
    std::array<T, n> c2{}, c3{};
    for (std::size_t i = 0; i < n; ++i) {
      c1[2 * i] = {.1 + .02 * static_cast<double>(i),
                   .03 * static_cast<double>(i)};
      c1[2 * i + 1] = {-.2 + .03 * static_cast<double>(i), -.1};
      c4[2 * i] = {.3 - .02 * static_cast<double>(i),
                   -.01 * static_cast<double>(i)};
      c4[2 * i + 1] = {.1, -.04 * static_cast<double>(i)};
      c2[i] = {.2, .02 * static_cast<double>(i)};
      c3[i] = {-.1 + .03 * static_cast<double>(i), .04};
    }
    const auto frame = MakeAOFrame(view, AoRepresentation::kSpherical);
    const std::array<std::size_t, 2> pair{1, 0};
    const std::array<std::size_t, 1> single{0};
    const AO2MOSelection<T> a{frame, {{}, 1}, {c1, {n, 2}}, pair};
    const AO2MOSelection<T> b{frame, {{}, 2}, {c2, {n, 1}}, single};
    const AO2MOSelection<T> c{frame, {{}, 3}, {c3, {n, 1}}, single};
    const AO2MOSelection<T> d{frame, {{}, 4}, {c4, {n, 2}}, pair};
    const auto request = GeneralAO2MO(a, b, c, d);
    MatchAO2MORequest(context, {plan.Key(), 1}, {frame, frame, frame, frame},
                      request);
    AO2MOPairWorkspace<T> first(a, b, allocator, 65536, 2);
    AO2MOPairWorkspace<T> second(c, d, allocator, 65536, 2);
    std::array<T, 2 * n * n> half{};
    std::array<T, 4> result{};
    std::array<double, n * n * n * n> ao{};
    const NDArray<double, 4> ao_view(ao, {n, n, n, n});
    plan.Into(view, ao_view.AsDynamic(), allocator, local);
    std::array<T, 4> probe{};
    std::ranges::fill(probe, T{17});
    const NDArray<T, 2> probe_view(probe, {2, 2});
    EXPECT_THROW(ReadAO2MOGtoPanelInto(plan, engine, view, n * n, 0, 0,
                                       probe_view, scratch.Span()),
                 ArrayError);
    EXPECT_THROW(ReadAO2MOGtoPanelInto(plan, engine, view, 0, 0, 0, probe_view,
                                       scratch.Span().first(1)),
                 ArrayError);
    EXPECT_TRUE(std::ranges::all_of(probe, [](T x) { return x == T{17}; }));
    const auto ranks = static_cast<std::size_t>(context.Size());
    const auto rank = static_cast<std::size_t>(context.Rank());
    const auto local_rows = rank < 2 ? 1 + (1 - rank) / ranks : 0;
    GlobalArray<T, 2> relay(context, allocator,
                            {.shape = {2, ranks * 2},
                             .tile_shape = {1, ranks * 2},
                             .distribution = GlobalArrayDistribution::kCyclic});
    std::array<T, 4> producer_values{}, transfer{};
    const NDArray<T, 2> producer(producer_values, {2, 2});
    const auto allocations = budget.Stats().allocations;
    std::size_t calls = 0;
    const auto produce_half = [&](auto&& store) {
      return RelayAO2MOHalfInto(
          context, relay.Handle(), n * n, producer, std::span<T>(transfer), 1,
          [&](std::size_t begin, NDArray<T, 2> destination) {
            EXPECT_EQ(first.Execute(
                          destination.shape()[1],
                          [&](std::size_t ket, std::size_t mu, std::size_t nu,
                              NDArray<T, 2> panel) {
                            calls += ReadAO2MOGtoPanelInto(
                                plan, engine, view, begin + ket, mu, nu, panel,
                                scratch.Span());
                          },
                          [&](std::size_t ket, std::size_t p, std::size_t q,
                              NDArray<const T, 2> block) {
                            EXPECT_EQ(q, 0U);
                            for (std::size_t i = 0; i < block.shape()[0]; ++i) {
                              destination.At({p + i, ket}) = block.At({i, 0});
                            }
                          }),
                      destination.shape()[1] * n * n);
          },
          store);
    };
    const auto report =
        produce_half([&](std::size_t, std::size_t compact, std::size_t begin,
                         NDArray<const T, 2> block) {
          for (std::size_t i = 0; i < block.shape()[0]; ++i) {
            for (std::size_t j = 0; j < block.shape()[1]; ++j) {
              half[(compact + i) * n * n + begin + j] = block.At({i, j});
            }
          }
        });
    EXPECT_TRUE(report.complete);
    EXPECT_GT(calls, 0U);
    EXPECT_EQ(second.Execute(
                  local_rows,
                  [&](std::size_t row, std::size_t k, std::size_t l,
                      NDArray<T, 2> panel) {
                    for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
                      for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
                        panel.At({i, j}) =
                            half[row * n * n + (k + i) * n + l + j];
                      }
                    }
                  },
                  [&](std::size_t row, std::size_t r, std::size_t s,
                      NDArray<const T, 2> block) {
                    EXPECT_EQ(r, 0U);
                    for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                      result[row * 2 + s + j] = block.At({0, j});
                    }
                  }),
              local_rows * n * n);
    EXPECT_EQ(budget.Stats().allocations, allocations);
#if defined(AUTOQC_USE_HDF5)
    const auto resident_result = result;
    // Conservative admission of all shards on one device, including metadata
    // headroom. Scratch advisory space is a precheck, not a disk reservation.
    ScratchSession session(
        context, allocator, AUTOQC_TEST_TMP_DIR, "ao2mo-gto", "half",
        {.scope = StorageScope::kRankLocal,
         .retention = ScratchRetention::kDelete,
         .max_files = 1,
         .advisory_bytes = 2 * n * n * sizeof(T) + ranks * 1024UZ * 1024});
    const auto half_id = session.Register("half_0");
    IOPlan<T, 2> io(allocator, 64);
    const auto write_half = [&](auto& data, auto& plan_io) {
      const auto written =
          produce_half([&](std::size_t, std::size_t compact, std::size_t begin,
                           NDArray<const T, 2> block) {
            data.WriteBlock({compact, begin}, block, plan_io);
          });
      EXPECT_TRUE(written.complete);
    };
    std::size_t consumer_calls = 0;
    const auto read_half = [&](auto& data, auto& plan_io) {
      ++consumer_calls;
      EXPECT_THROW(
          data.WriteBlock({0, 0}, NDArray<const T, 2>({}, {0, 0}), plan_io),
          ArrayError);
      EXPECT_EQ(
          second.Execute(
              local_rows,
              [&](std::size_t row, std::size_t k, std::size_t l,
                  NDArray<T, 2> panel) {
                for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
                  const NDArray<T, 2> strip(
                      panel.Storage(), {1, panel.shape()[1]},
                      {panel.strides()[0], panel.strides()[1]},
                      panel.Origin() +
                          i * static_cast<std::size_t>(panel.strides()[0]));
                  data.ReadBlockInto({row, (k + i) * n + l}, strip, plan_io);
                }
              },
              [&](std::size_t row, std::size_t r, std::size_t s,
                  NDArray<const T, 2> block) {
                EXPECT_EQ(r, 0U);
                for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                  result[row * 2 + s + j] = block.At({0, j});
                }
              }),
          local_rows * n * n);
    };
    StorageFaults fault;
    fault.writes_before_error =
        rank == 0 ? 0 : std::numeric_limits<std::size_t>::max();
    EXPECT_THROW(WithAO2MOHalfFile<T>(session, half_id, {local_rows, n * n}, 1,
                                      io, write_half, read_half, {}, &fault),
                 ArrayError);
    EXPECT_EQ(consumer_calls, 0U);
    EXPECT_EQ(session.Stats().open_files, 0U);
    session.Remove(half_id);
    fault = {};
    fault.reads_before_error =
        rank == 0 ? 0 : std::numeric_limits<std::size_t>::max();
    EXPECT_THROW(WithAO2MOHalfFile<T>(session, half_id, {local_rows, n * n}, 2,
                                      io, write_half, read_half, {}, &fault),
                 ArrayError);
    EXPECT_EQ(consumer_calls, 1U);
    EXPECT_EQ(session.Stats().open_files, 0U);
    session.Remove(half_id);
    std::ranges::fill(result, T{99});
    WithAO2MOHalfFile<T>(session, half_id, {local_rows, n * n}, 3, io,
                         write_half, read_half);
    EXPECT_EQ(consumer_calls, 2U);
    for (std::size_t i = 0; i < local_rows * 2; ++i) {
      EXPECT_NEAR(std::abs(result[i] - resident_result[i]), 0, 1e-12);
    }
    EXPECT_EQ(session.Stats().open_files, 0U);
    EXPECT_EQ(session.Stats().registered_files, 1U);
    {
      auto file = session.Open(half_id, HdfFileMode::kReadOnly);
      auto data = file.Open<T, 2>("half");
      EXPECT_EQ(data.Describe().generation, 3U);
      std::array<T, 2 * n * n> persisted{};
      data.ReadBlockInto({0, 0}, NDArray<T, 2>(persisted, {local_rows, n * n}),
                         io);
      for (std::size_t i = 0; i < local_rows * n * n; ++i) {
        EXPECT_NEAR(std::abs(persisted[i] - half[i]), 0, 1e-12);
      }
      data.Close();
      file.Close();
    }
    session.Finish(true);
#endif
    for (const auto [resident, tile] :
         std::array{std::pair{true, 2UZ}, std::pair{false, 2UZ},
                    std::pair{true, n}, std::pair{false, n}}) {
#if !defined(AUTOQC_USE_HDF5)
      if (!resident) {
        continue;
      }
#endif
      BudgetAllocator core(allocator, 8UZ * 1024 * 1024);
      AO2MOStreamWorkspace<T> prepared(context, {plan.Key(), 1},
                                       {frame, frame, frame, frame}, request,
                                       core.GetAllocator(), 8UZ * 1024 * 1024,
                                       budget.Stats().live_bytes + 128UZ * 1024,
                                       2UZ * 1024 * 1024, tile, 2, 1, resident);
      EXPECT_EQ(core.Stats().live_bytes, prepared.Layout().backing_bytes);
      const auto reference = result;
      std::ranges::fill(result, T{99});
      const auto read = [&](std::size_t ket, std::size_t mu, std::size_t nu,
                            NDArray<T, 2> panel) {
        ReadAO2MOGtoPanelInto(plan, engine, view, ket, mu, nu, panel,
                              scratch.Span());
      };
      const auto write = [&](std::size_t global, std::size_t r, std::size_t s,
                             NDArray<const T, 2> block) {
        EXPECT_EQ(r, 0U);
        EXPECT_EQ(global % ranks, rank);
        for (std::size_t j = 0; j < block.shape()[1]; ++j) {
          result[global / ranks * 2 + s + j] = block.At({0, j});
        }
      };
      const auto before = core.Stats().allocations;
      if (resident) {
        EXPECT_TRUE(prepared.Execute({plan.Key(), 1}, 4, read, write).complete);
      } else {
#if defined(AUTOQC_USE_HDF5)
        const auto resident_layout = AO2MOStreamLayout<T>::Query(
            context, {frame, frame, frame, frame}, request, tile, 2, 1, true);
        EXPECT_EQ(
            resident_layout.backing_bytes - prepared.Layout().backing_bytes,
            prepared.Layout().local_half_bytes);
        EXPECT_THROW(prepared.Execute({plan.Key(), 1}, 4, read, write),
                     ArrayError);
        ScratchSession disk_session(
            context, allocator, AUTOQC_TEST_TMP_DIR, "ao2mo-prepared", "half",
            {.scope = StorageScope::kRankLocal,
             .retention = ScratchRetention::kDelete,
             .max_files = 1,
             .advisory_bytes =
                 prepared.Layout().global_half_bytes + ranks * 1024UZ * 1024});
        const auto id = disk_session.Register("half_0");
        IOPlan<T, 2> disk_io(allocator, 64);
        EXPECT_THROW(
            ExecuteAO2MOOutcore(prepared, AO2MODataVersion{plan.Key(), 2}, 5,
                                disk_session, id, disk_io, read, write),
            ArrayError);
        EXPECT_EQ(disk_session.Stats().created_files, 0U);
        StorageFaults failure;
        failure.writes_before_error =
            rank == 0 ? 0 : std::numeric_limits<std::size_t>::max();
        EXPECT_THROW(
            ExecuteAO2MOOutcore(prepared, AO2MODataVersion{plan.Key(), 1}, 5,
                                disk_session, id, disk_io, read, write, {}, {},
                                &failure),
            ArrayError);
        EXPECT_EQ(disk_session.Stats().open_files, 0U);
        disk_session.Remove(id);
        EXPECT_TRUE(ExecuteAO2MOOutcore(prepared,
                                        AO2MODataVersion{plan.Key(), 1}, 6,
                                        disk_session, id, disk_io, read, write)
                        .complete);
        EXPECT_EQ(disk_session.Stats().open_files, 0U);
        disk_session.Finish(true);
#endif
      }
      EXPECT_EQ(core.Stats().allocations, before);
      for (std::size_t i = 0; i < local_rows * 2; ++i) {
        EXPECT_NEAR(std::abs(result[i] - reference[i]), 0, 1e-12);
      }
    }
    for (std::size_t row = 0; row < local_rows; ++row) {
      const auto p = row * ranks + rank;
      for (std::size_t s = 0; s < 2; ++s) {
        T expected{};
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t k = 0; k < n; ++k) {
              for (std::size_t l = 0; l < n; ++l) {
                expected += std::conj(c1[2 * i + pair[p]]) * c2[j] *
                            std::conj(c3[k]) * c4[2 * l + pair[s]] *
                            ao[((i * n + j) * n + k) * n + l];
              }
            }
          }
        }
        EXPECT_NEAR(std::abs(result[row * 2 + s] - expected), 0, 1e-12);
      }
    }
  }
  local.Close();
  context.Close();
  runtime.Shutdown();
}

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
