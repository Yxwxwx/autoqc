#ifndef AUTOQC_AO2MO_DISTRIBUTED_HPP
#define AUTOQC_AO2MO_DISTRIBUTED_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

#include "ao2mo/factors.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/jk.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/ga.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"

namespace autoqc {

// Collective entry for column-owned raw three-center MO integrals. Each tile
// contains all auxiliary rows; whitening changes rows, not column ownership.
// Input/metric versions are caller-attested immutable scientific identities.
// Caller admits other live resources; no gather or numeric communication here.
template <AO2MOScalar T>
void ApplyAO2MOMetricInto(ExecutionContext& context,
                          AO2MOMetricWorkspace<T>& workspace,
                          AO2MODataVersion decomposition,
                          GlobalArrayView<const T, 2> input,
                          GlobalArrayView<T, 2> output,
                          const EinsumExecutionPolicy& execution = {}) {
  context.Validate([&] {
    ArrayRequire(input.IsBound() && output.IsBound() &&
                     &input.Descriptor().Context() == &context &&
                     &output.Descriptor().Context() == &context,
                 ArrayErrorCode::kLayout);
    ArrayRequire(decomposition == workspace.Version(), ArrayErrorCode::kLayout);
    ArrayRequire(execution.max_threads > 0 &&
                     execution.max_threads <= context.ThreadLimit(),
                 ArrayErrorCode::kThread);
    ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution.blas),
                 ArrayErrorCode::kBackend);
    const auto& from = input.Descriptor();
    const auto& to = output.Descriptor();
    ArrayRequire(
        from.State() == GlobalArrayState::kComplete &&
            to.State() == GlobalArrayState::kComplete &&
            from.Distribution() != GlobalArrayDistribution::kReplicated &&
            from.Distribution() == to.Distribution() &&
            from.Shape()[0] == workspace.AuxiliarySize() &&
            to.Shape()[0] == workspace.Report().rank &&
            from.Shape()[1] == to.Shape()[1] && from.TileCounts()[0] <= 1 &&
            to.TileCounts()[0] <= 1 &&
            std::ranges::equal(from.Boundaries(1), to.Boundaries(1)),
        ArrayErrorCode::kLayout);
    const auto source = from.LocalStorage(), target = to.LocalStorage();
    ArrayRequire(from.Identity() != to.Identity() &&
                     !ArrayRangesOverlap(source.data(), source.size_bytes(),
                                         target.data(), target.size_bytes()),
                 ArrayErrorCode::kAliasing);
    const auto required = ArraySizeAdd(
        workspace.Bytes(),
        ArraySizeAdd(ArraySizeAdd(from.LocalBytes(), from.MetadataBytes()),
                     ArraySizeAdd(to.LocalBytes(), to.MetadataBytes())));
    ArrayRequire(required <= context.MemoryLimit(), ArrayErrorCode::kWorkspace);
    for (std::size_t i = 0; i < to.LocalTileCount(); ++i) {
      const auto id = to.LocalTileId(i);
      ArrayRequire(from.Owner(id) == context.Rank(), ArrayErrorCode::kLayout);
      const auto source_tile = input.LocalTile(id);
      const auto target_tile = output.WriteLocalTile(id);
      ArrayCheckOutput(target_tile.View(), source_tile.View());
    }
  });
  context.MatchWords(std::array<std::uint64_t, 7>{
      input.Descriptor().Identity(), output.Descriptor().Identity(),
      input.IsConjugated(), ArrayMpiTypeTag<T>(), workspace.AuxiliarySize(),
      workspace.Report().rank, decomposition.revision});
  std::array<std::uint64_t, sizeof(BasisDigest)> identity{};
  for (std::size_t i = 0; i < identity.size(); ++i) {
    identity[i] = decomposition.identity[i];
  }
  context.MatchWords(identity);
  // One mutable workspace per rank: serialize its local tiles, allowing the
  // existing GEMM policy to use the node thread budget. MPI stays on the host.
  CollectivePhase(context, [&] {
    const auto& layout = output.Descriptor();
    for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
      const auto id = layout.LocalTileId(i);
      const auto source = input.LocalTile(id);
      const auto target = output.WriteLocalTile(id);
      workspace.ExecuteInto(source.View(), target.View(), execution);
    }
  });
}

// Local requirements for one producer and one owner-local consumer per rank.
// Source, output, IOPlan and external caches are admitted separately by Select.
template <AO2MOScalar T>
struct AO2MOStreamLayout {
  GlobalArraySpec<2> relay;
  TensorMemoryPlan<T, 2> panels;
  std::size_t contraction_tile = 0, ao_panel = 0, ao_pairs = 0, local_rows = 0;
  std::size_t local_half_bytes = 0, global_half_bytes = 0;
  std::size_t backing_bytes = 0, object_bytes = 0, admitted_bytes = 0;
  bool resident_half = false;

  std::size_t ControlledBytes() const {
    return ArraySizeAdd(backing_bytes, object_bytes);
  }
  template <AO2MOScalar... C>
  static AO2MOStreamLayout Query(const ExecutionContext& context,
                                 const std::array<AOFrame, 4>& frames,
                                 const AO2MORequest<C...>& request,
                                 std::size_t tile, std::size_t panel_columns,
                                 std::size_t row_tile, bool resident) {
    request.Validate(frames);
    ArrayRequire(panel_columns > 0 && row_tile > 0, ArrayErrorCode::kBounds);
    const auto shape = request.Shape();
    const auto rows = ArrayMultiply(shape[0], shape[1]);
    const auto stripe =
        ArrayMultiply(static_cast<std::size_t>(context.Size()), panel_columns);
    AO2MOStreamLayout result;
    result.contraction_tile = tile;
    result.ao_panel = panel_columns;
    result.ao_pairs = ArrayMultiply(frames[2].dimension, frames[3].dimension);
    result.resident_half = resident;
    result.relay = {.shape = {rows, stripe},
                    .tile_shape = {row_tile, stripe},
                    .distribution = GlobalArrayDistribution::kCyclic};
    const auto ga = GlobalArray<T, 2>::Query(context, result.relay);
    result.local_rows = ga.elements / stripe;
    result.local_half_bytes = ArrayMultiply(
        ArrayMultiply(result.local_rows, result.ao_pairs), sizeof(T));
    result.global_half_bytes =
        ArrayMultiply(ArrayMultiply(rows, result.ao_pairs), sizeof(T));
    const auto first = AO2MOPairWorkspace<T>::Query(
        std::get<0>(request.coefficients), std::get<1>(request.coefficients),
        tile, panel_columns);
    const auto second =
        AO2MOPairWorkspace<T>::Query(std::get<2>(request.coefficients),
                                     std::get<3>(request.coefficients), tile);
    result.panels.Add(std::array{rows, panel_columns});
    // One complete producer row is sufficient; GA may fragment it further.
    result.panels.Add(std::array{panel_columns});
    result.backing_bytes =
        ArraySizeAdd(ArraySizeAdd(first.Bytes(), second.Bytes()),
                     ArraySizeAdd(result.panels.Bytes(), ga.TotalBytes()));
    if (resident) {
      result.backing_bytes =
          ArraySizeAdd(result.backing_bytes, result.local_half_bytes);
    }
    result.object_bytes = sizeof(result) + 2 * sizeof(AO2MOPairWorkspace<T>) +
                          sizeof(GlobalArray<T, 2>) +
                          (resident ? 2 : 1) * sizeof(Buffer<T>);
    result.admitted_bytes = result.ControlledBytes();
    return result;
  }

  // Collective budget heuristic, not a calibrated performance cost model.
  // Halve both numerical tile and producer width until every rank fits. Keep
  // row ownership and the caller's resident/outcore decision unchanged.
  template <AO2MOScalar... C>
  static AO2MOStreamLayout Select(
      ExecutionContext& context, const std::array<AOFrame, 4>& frames,
      const AO2MORequest<C...>& request, std::size_t byte_limit,
      std::size_t other_controlled_bytes, std::size_t external_bytes,
      bool resident, std::size_t tile = 32, std::size_t panel_columns = 16,
      std::size_t row_tile = 32) {
    context.Validate([&] { request.Validate(frames); });
    const auto shape = request.Shape();
    context.MatchWords(std::array<std::uint64_t, 13>{
        frames[0].dimension, frames[1].dimension, frames[2].dimension,
        frames[3].dimension, shape[0], shape[1], shape[2], shape[3], tile,
        panel_columns, row_tile, resident ? 1U : 0U,
        std::same_as<T, double> ? 0U : 1U});
    for (;;) {
      AO2MOStreamLayout result;
      context.Validate([&] {
        result = Query(context, frames, request, tile, panel_columns, row_tile,
                       resident);
        result.admitted_bytes =
            ArraySizeAdd(result.ControlledBytes(),
                         ArraySizeAdd(other_controlled_bytes, external_bytes));
      });
      if (context.MaxCount(result.admitted_bytes >
                           std::min(byte_limit, context.MemoryLimit())) == 0) {
        return result;
      }
      context.Require(tile > 1 || panel_columns > 1,
                      ArrayErrorCode::kWorkspace);
      tile = std::max(1UZ, tile / 2);
      panel_columns = std::max(1UZ, panel_columns / 2);
    }
  }
};

// Source identity must cover operator/parameters/components, approximation,
// geometry, AO order and encoding. Revisions attest immutable numerical data;
// matching these declarations does not compare or hash every coefficient.
template <AO2MOScalar... C>
void MatchAO2MORequest(ExecutionContext& context, AO2MODataVersion source,
                       const std::array<AOFrame, 4>& frames,
                       const AO2MORequest<C...>& request) {
  context.Validate([&] {
    ArrayRequire(source.revision != 0, ArrayErrorCode::kLayout);
    request.Validate(frames);
  });
  constexpr std::size_t version_words = 1 + sizeof(BasisDigest) / 8;
  static_assert(sizeof(BasisDigest) % 8 == 0);
  std::array<std::uint64_t, version_words + 4 * (2 * version_words + 8)> header;
  auto word = header.begin();
  const auto append_version = [&](const AO2MODataVersion& version) {
    *word++ = version.revision;
    for (std::size_t i = 0; i < version.identity.size(); i += 8) {
      std::uint64_t packed = 0;
      for (std::size_t j = 0; j < 8; ++j) {
        packed = (packed << 8) | version.identity[i + j];
      }
      *word++ = packed;
    }
  };
  append_version(source);
  std::apply(
      [&](const auto&... slot) {
        const auto append = [&](const auto& selection) {
          using T = typename decltype(selection.coefficients)::ValueType;
          append_version({selection.frame.identity, 1});
          append_version(selection.version);
          word = std::ranges::copy(
                     std::array<std::uint64_t, 8>{
                         std::same_as<T, double> ? 0U : 1U,
                         static_cast<std::uint64_t>(
                             selection.frame.representation),
                         static_cast<std::uint64_t>(selection.frame.layout),
                         std::bit_cast<std::uint64_t>(
                             selection.frame.small_component_scale),
                         selection.frame.dimension,
                         selection.coefficients.shape()[1],
                         selection.columns.size(), selection.channel},
                     word)
                     .out;
        };
        (append(slot), ...);
      },
      request.coefficients);
  context.MatchWords(header);
  std::apply(
      [&](const auto&... slot) {
        const auto match_columns = [&](const auto& selection) {
          std::array<std::uint64_t, 64> columns{};
          for (std::size_t begin = 0; begin < selection.columns.size();) {
            const auto count =
                std::min(columns.size(), selection.columns.size() - begin);
            std::copy_n(selection.columns.begin() + begin, count,
                        columns.begin());
            context.MatchWords(std::span(columns).first(count));
            begin += count;
          }
        };
        (match_columns(slot), ...);
      },
      request.coefficients);
}

// Expert small-space bridge: plan and work must be the same prepared JK
// binding (one RHS). Output owns complete row tiles and is invalid on a
// backend/worker failure; successful return publishes every requested element.
template <class Plan, class Work, AO2MOScalar T, class Compute>
static JKReport ExecuteAO2MODirectBindingInto(ExecutionContext& context,
                                              const Plan& plan, Work& work,
                                              AO2MODirectBuffers<T>& buffers,
                                              GlobalArrayView<T, 2> output,
                                              std::size_t task_count,
                                              Compute&& compute) {
  const auto& kernel = [&]() -> const auto& {
    if constexpr (requires { plan.Kernel(0); }) {
      return plan.Kernel(0);
    } else {
      return plan;
    }
  }();
  const auto shape = buffers.Shape();
  const auto left = ArrayMultiply(shape[0], shape[1]);
  const auto right = ArrayMultiply(shape[2], shape[3]);
  context.Validate([&] {
    ArrayRequire(
        output.IsBound() && &output.Descriptor().Context() == &context &&
            plan.Frame() == buffers.Frame() &&
            work.Frame() == buffers.Frame() && work.RightHandSides() == 1 &&
            kernel.Algorithm() == JKAlgorithm::kDirect,
        ArrayErrorCode::kLayout);
    const auto& layout = output.Descriptor();
    ArrayRequire(
        layout.Shape() == std::array{left, right} &&
            layout.State() == GlobalArrayState::kComplete &&
            layout.Distribution() != GlobalArrayDistribution::kReplicated &&
            (right == 0 || layout.TileCounts()[1] == 1),
        ArrayErrorCode::kLayout);
    const auto required = ArraySizeAdd(
        buffers.Bytes(), ArraySizeAdd(work.PreparedBytes(),
                                      ArraySizeAdd(layout.LocalBytes(),
                                                   layout.MetadataBytes())));
    ArrayRequire(required <= std::min(context.MemoryLimit(), plan.Limit()),
                 ArrayErrorCode::kWorkspace);
    for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
      const auto tile = output.WriteLocalTile(layout.LocalTileId(i));
      ArrayCheckScratch(buffers.Storage(), tile.View());
      CheckJKMoleculeOutput(kernel.Molecule(), tile.View());
      ArrayCheckScratch(std::span(&plan, 1), tile.View());
      ArrayCheckScratch(std::span(&work, 1), tile.View());
    }
  });
  context.MatchWords(
      std::array<std::uint64_t, 6>{output.Descriptor().Identity(), shape[0],
                                   shape[1], shape[2], shape[3], task_count});
  const auto identity = work.DirectTaskIdentity();
  std::array<std::uint64_t, sizeof(BasisDigest) + 1> words{};
  for (std::size_t i = 0; i < identity.size(); ++i) {
    words[i] = identity[i];
  }
  words.back() = static_cast<std::uint64_t>(work.DirectTaskRepresentation());
  context.MatchWords(words);
  JKReport report;
  if (left == 0 || right == 0) {
    return report;
  }
  const JKTaskRange tasks{
      std::min(static_cast<std::size_t>(context.Rank()), task_count),
      task_count, static_cast<std::size_t>(context.Size())};
  const auto& layout = output.Descriptor();
  const Timer<> timer;
  for (std::size_t r = 0; r < shape[2]; ++r) {
    for (std::size_t s = 0; s < shape[3]; ++s) {
      std::span<const T> projected;
      context.Validate([&] {
        const std::array densities{DensityView<T>{
            buffers.Frame(), buffers.Density(r, s), DensitySymmetry::kGeneral}};
        const std::array outputs{JKOutput<T>{buffers.J(), buffers.J()}};
        const auto part = compute(densities, outputs, tasks);
        report.integral_batches += part.integral_batches;
        report.shell_quartets += part.shell_quartets;
        projected = buffers.Project(
            {1, EinsumThreading::kSerial, context.Policy().blas});
      });
      for (std::size_t tile = 0; tile < layout.TileCount(); ++tile) {
        const auto origin = layout.TileOrigin(tile);
        const auto rows = layout.TileShape(tile)[0];
        const auto owner = layout.Owner(tile);
        context.ReduceSum(projected.subspan(origin[0], rows),
                          context.Rank() == owner
                              ? buffers.Receive().first(rows)
                              : std::span<T>{},
                          owner);
        context.Validate([&] {
          if (context.Rank() == owner) {
            const auto target = output.WriteLocalTile(tile);
            for (std::size_t i = 0; i < rows; ++i) {
              target.View().At({i, r * shape[3] + s}) = buffers.Receive()[i];
            }
          }
        });
      }
    }
  }
  report.wall_seconds = timer.Elapsed().wall;
  return report;
}

// Ordinary scalar or native-spinor source; coefficients may independently be
// complex. The RKB overload is in ao2mo/relativistic.hpp.
template <AO2MOScalar A, AO2MOScalar T>
JKReport ExecuteAO2MODirectInto(ExecutionContext& context,
                                const JKPlan<A>& plan, JKWorkspace<A, T>& work,
                                AO2MODirectBuffers<T>& buffers,
                                GlobalArrayView<T, 2> output) {
  return ExecuteAO2MODirectBindingInto(
      context, plan, work, buffers, output, work.TaskCount(),
      [&](const auto& densities, const auto& outputs, JKTaskRange tasks) {
        return work.Compute(densities, outputs, true, false, GtoWrite::kAssign,
                            tasks);
      });
}

struct AO2MOHalfRelayReport {
  std::uint64_t generation = 0;
  std::size_t rounds = 0, logical_bytes = 0, local_bytes = 0, remote_bytes = 0;
  std::size_t put_calls = 0, transfer_fragments = 0, mpi_put_flushes = 0;
  double produce_seconds = 0, transfer_seconds = 0, consume_seconds = 0;
  double sync_seconds = 0, wall_seconds = 0;
  bool complete = false;
  std::size_t get_calls = 0, mpi_get_flushes = 0;
};

enum class AO2MOHalfRelayDirection : std::uint8_t { kForward, kAdjoint };

template <AO2MOHalfRelayDirection direction, AO2MOScalar T, class Produce,
          class Consume>
AO2MOHalfRelayReport AO2MOHalfRelay(
    ExecutionContext& context, GlobalArrayView<T, 2> relay,
    std::size_t ao_columns, NDArray<T, 2> panel, std::span<T> transfer,
    std::uint64_t generation, Produce&& produce, Consume&& consume,
    std::size_t byte_limit = kMaxAllocation,
    std::span<const std::size_t> boundaries = {}) {
  std::size_t rows = 0, width = 0, stripe = 0, local_rows = 0;
  context.Validate([&] {
    ArrayRequire(relay.IsBound() && &relay.Descriptor().Context() == &context &&
                     generation != 0,
                 ArrayErrorCode::kLayout);
    rows = panel.shape()[0];
    width = panel.shape()[1];
    stripe = ArrayMultiply(static_cast<std::size_t>(context.Size()), width);
    const auto& layout = relay.Descriptor();
    ArrayRequire(
        width > 0 && panel.IsContiguous() && !panel.IsConjugated() &&
            layout.Shape() == std::array{rows, stripe} &&
            layout.State() == GlobalArrayState::kComplete &&
            layout.Distribution() == GlobalArrayDistribution::kCyclic &&
            (rows == 0 || layout.TileCounts()[1] == 1),
        ArrayErrorCode::kLayout);
    (void)ArrayMultiply(ArrayMultiply(rows, ao_columns), sizeof(T));
    layout.CheckScratch(std::as_bytes(panel.Storage()));
    layout.CheckScratch(std::as_bytes(transfer));
    ArrayCheckScratch(transfer, panel);
    layout.CheckScratch(std::as_bytes(boundaries));
    ArrayCheckScratch(boundaries, panel);
    ArrayRequire(!ArrayRangesOverlap(boundaries.data(), boundaries.size_bytes(),
                                     transfer.data(), transfer.size_bytes()),
                 ArrayErrorCode::kAliasing);
    if (!boundaries.empty()) {
      ArrayRequire(boundaries.front() == 0 && boundaries.back() == ao_columns,
                   ArrayErrorCode::kShape);
      for (std::size_t i = 1; i < boundaries.size(); ++i) {
        ArrayRequire(boundaries[i] > boundaries[i - 1] &&
                         boundaries[i] - boundaries[i - 1] <= width,
                     ArrayErrorCode::kBounds);
      }
    }
    ArrayRequire(
        rows == 0 || ao_columns == 0 ||
            (!transfer.empty() && context.Policy().transfer_bytes >= sizeof(T)),
        ArrayErrorCode::kWorkspace);
    const auto bytes = ArraySizeAdd(
        ArraySizeAdd(panel.Storage().size_bytes(), transfer.size_bytes()),
        ArraySizeAdd(layout.LocalBytes(), layout.MetadataBytes()));
    ArrayRequire(bytes <= std::min(byte_limit, context.MemoryLimit()),
                 ArrayErrorCode::kWorkspace);
    for (std::size_t t = 0; t < layout.LocalTileCount(); ++t) {
      local_rows =
          ArraySizeAdd(local_rows, layout.TileShape(layout.LocalTileId(t))[0]);
    }
  });
  constexpr bool adjoint = direction == AO2MOHalfRelayDirection::kAdjoint;
  context.MatchWords(std::array<std::uint64_t, 7>{
      relay.Descriptor().Identity(), generation, rows, width, ao_columns,
      boundaries.size(), static_cast<std::uint64_t>(direction)});
  if (!boundaries.empty()) {
    context.Match(boundaries, 0x414f504e, 0);
  }
  AO2MOHalfRelayReport report;
  report.generation = generation;
  const Timer<> total;
  if (rows == 0 || ao_columns == 0) {
    report.complete = true;
    report.wall_seconds = total.Elapsed().wall;
    return report;
  }
  const auto& layout = relay.Descriptor();
  relay.OpenRemoteAccess();
  // All throwing local work is coordinated before entering this catch. Close
  // explicitly on all ranks; no destructor may add a collective operation.
  try {
    const auto ranks = static_cast<std::size_t>(context.Size());
    const auto panels = boundaries.empty()
                            ? ao_columns / width + (ao_columns % width != 0)
                            : boundaries.size() - 1;
    const auto rounds = panels / ranks + (panels % ranks != 0);
    const auto range = [&](std::size_t round, std::size_t producer) {
      const auto base = round * ranks;
      const auto index = base + std::min(producer, panels - base);
      if (index == panels) {
        return std::array{ao_columns, 0UZ};
      }
      const auto first = boundaries.empty() ? index * width : boundaries[index];
      const auto count = boundaries.empty()
                             ? std::min(width, ao_columns - first)
                             : boundaries[index + 1] - first;
      return std::array{first, count};
    };
    for (std::size_t round = 0; round < rounds; ++round) {
      const auto slot = static_cast<std::size_t>(context.Rank()) * width;
      const auto [begin, count] =
          range(round, static_cast<std::size_t>(context.Rank()));
      const NDArray<T, 2> valid(panel.Storage(), {rows, count},
                                {panel.strides()[0], panel.strides()[1]},
                                panel.Origin());
      const auto owners = [&] {
        std::size_t compact_row = 0;
        for (std::size_t t = 0; t < layout.LocalTileCount(); ++t) {
          const auto id = layout.LocalTileId(t);
          const auto row = layout.TileOrigin(id)[0];
          const auto lease = [&] {
            if constexpr (adjoint) {
              return relay.WriteLocalTile(id);
            } else {
              return relay.LocalTile(id);
            }
          }();
          const auto tile = lease.View();
          for (std::size_t rank = 0; rank < ranks; ++rank) {
            const auto [first, size] = range(round, rank);
            if (size == 0) {
              continue;
            }
            const auto column = rank * width;
            const NDArray<std::conditional_t<adjoint, T, const T>, 2> block(
                tile.Storage(), {tile.shape()[0], size},
                {tile.strides()[0], tile.strides()[1]}, tile.Origin() + column);
            if constexpr (adjoint) {
              produce(row, compact_row, first, block);
            } else {
              consume(row, compact_row, first, block);
            }
          }
          compact_row += tile.shape()[0];
        }
      };
      const auto synchronize = [&] {
        const Timer<> timer;
        relay.Sync();
        report.sync_seconds += timer.Elapsed().wall;
      };
      CollectivePhase(context, [&] {
        if constexpr (adjoint) {
          const Timer<> timer;
          owners();
          report.produce_seconds += timer.Elapsed().wall;
        } else if (count != 0) {
          const Timer<> timer;
          produce(begin, valid);
          report.produce_seconds += timer.Elapsed().wall;
        }
      });
      if constexpr (adjoint) {
        synchronize();
      }
      bool transfer_ok = true;
      auto code = ArrayErrorCode::kBackend;
      try {
        if (count != 0) {
          const Timer<> timer;
          const std::array<std::size_t, 2> origin{0, slot};
          GlobalArrayTransferCounts transferred;
          if constexpr (adjoint) {
            transferred =
                relay.template TransferRows<true>(origin, valid, transfer);
            ++report.get_calls;
            report.mpi_get_flushes += transferred.flushes;
          } else {
            transferred = relay.template TransferRows<false>(
                origin, valid.AsConst(), transfer);
            ++report.put_calls;
            report.mpi_put_flushes += transferred.flushes;
          }
          report.transfer_fragments += transferred.fragments;
          report.transfer_seconds += timer.Elapsed().wall;
          const auto bytes = rows * count * sizeof(T);
          const auto local = local_rows * count * sizeof(T);
          report.logical_bytes += bytes;
          report.local_bytes += local;
          report.remote_bytes += bytes - local;
        }
      } catch (const ArrayError& error) {
        transfer_ok = false;
        code = error.Code();
      } catch (...) {
        transfer_ok = false;
      }
      if constexpr (!adjoint) {
        synchronize();
      }
      context.Require(transfer_ok, code);
      context.Validate([&] {
        const Timer<> timer;
        if constexpr (adjoint) {
          if (count != 0) {
            consume(begin, valid.AsConst());
          }
        } else {
          owners();
        }
        report.consume_seconds += timer.Elapsed().wall;
      });
      synchronize();
      ++report.rounds;
    }
  } catch (...) {
    relay.CloseRemoteAccess();
    throw;
  }
  relay.CloseRemoteAccess();
  report.complete = true;
  report.wall_seconds = total.Elapsed().wall;
  return report;
}

// Bounded relay [MO rows, ranks*panel columns], with cyclic row-tile owners.
// Produce(ao_begin, panel) fills all valid columns; Consume(global_row,
// compact_local_row, ao_begin, block) consumes a borrowed owner block locally.
// Callbacks cannot enter shared collectives or retain borrowed views. Failure
// invalidates the generation.
template <AO2MOScalar T, class Produce, class Consume>
AO2MOHalfRelayReport RelayAO2MOHalfInto(
    ExecutionContext& context, GlobalArrayView<T, 2> relay,
    std::size_t ao_columns, NDArray<T, 2> panel, std::span<T> transfer,
    std::uint64_t generation, Produce&& produce, Consume&& consume,
    std::size_t byte_limit = kMaxAllocation,
    std::span<const std::size_t> boundaries = {}) {
  return AO2MOHalfRelay<AO2MOHalfRelayDirection::kForward>(
      context, relay, ao_columns, panel, transfer, generation, produce, consume,
      byte_limit, boundaries);
}

// Adjoint of the owner relay under the real inner product. The MO owner
// supplies each block once, already summed over its local consumers. The
// original AO producer receives the corresponding panel with values unchanged.
template <AO2MOScalar T, class Produce, class Consume>
AO2MOHalfRelayReport RelayAO2MOHalfAdjointInto(
    ExecutionContext& context, GlobalArrayView<T, 2> relay,
    std::size_t ao_columns, NDArray<T, 2> panel, std::span<T> transfer,
    std::uint64_t generation, Produce&& produce, Consume&& consume,
    std::size_t byte_limit = kMaxAllocation,
    std::span<const std::size_t> boundaries = {}) {
  return AO2MOHalfRelay<AO2MOHalfRelayDirection::kAdjoint>(
      context, relay, ao_columns, panel, transfer, generation, produce, consume,
      byte_limit, boundaries);
}

// Prepared streaming executor. Coefficients are owned snapshots; source
// and output callbacks borrow their own resources for each synchronous call.
template <AO2MOScalar T, std::size_t request_count = 1>
class AO2MOStreamWorkspace {
 public:
  static_assert(request_count > 0);
  template <AO2MOScalar... C>
  AO2MOStreamWorkspace(ExecutionContext& context, AO2MODataVersion source,
                       const std::array<AOFrame, 4>& frames,
                       const AO2MORequest<C...>& request, Allocator allocator,
                       std::size_t byte_limit,
                       std::size_t other_controlled_bytes,
                       std::size_t external_bytes, std::size_t tile = 32,
                       std::size_t panel_columns = 16,
                       std::size_t row_tile = 32, bool resident_half = true)
    requires(request_count == 1)
      : AO2MOStreamWorkspace(context, source, frames, std::array{request},
                             allocator, byte_limit, other_controlled_bytes,
                             external_bytes, tile, panel_columns, row_tile,
                             resident_half) {}

  template <AO2MOScalar... C>
  AO2MOStreamWorkspace(
      ExecutionContext& context, AO2MODataVersion source,
      const std::array<AOFrame, 4>& frames,
      const std::array<AO2MORequest<C...>, request_count>& requests,
      Allocator allocator, std::size_t byte_limit,
      std::size_t other_controlled_bytes, std::size_t external_bytes,
      std::size_t tile = 32, std::size_t panel_columns = 16,
      std::size_t row_tile = 32, bool resident_half = true)
      : context_(context),
        source_(source),
        shape_(requests[0].Shape()),
        ao_shape_{frames[2].dimension, frames[3].dimension} {
    context.MatchWords(std::array<std::uint64_t, 1>{request_count});
    const auto& request = requests[0];
    for (const auto& item : requests) {
      MatchAO2MORequest(context, source, frames, item);
      context.Validate([&] {
        const auto same = [](const auto& a, const auto& b) {
          return a.frame == b.frame && a.version == b.version &&
                 a.channel == b.channel &&
                 std::ranges::equal(a.coefficients.shape(),
                                    b.coefficients.shape()) &&
                 std::ranges::equal(a.coefficients.strides(),
                                    b.coefficients.strides()) &&
                 a.coefficients.Origin() == b.coefficients.Origin() &&
                 a.coefficients.IsConjugated() ==
                     b.coefficients.IsConjugated() &&
                 std::ranges::equal(a.columns, b.columns);
        };
        ArrayRequire(same(std::get<0>(request.coefficients),
                          std::get<0>(item.coefficients)) &&
                         same(std::get<1>(request.coefficients),
                              std::get<1>(item.coefficients)),
                     ArrayErrorCode::kLayout);
      });
    }
    const auto core_objects =
        sizeof(AO2MOStreamLayout<T>) + 2 * sizeof(AO2MOPairWorkspace<T>) +
        sizeof(GlobalArray<T, 2>) + (resident_half ? 2 : 1) * sizeof(Buffer<T>);
    std::size_t other = 0, extra_backing = 0;
    context.Validate([&] {
      other = ArraySizeAdd(other_controlled_bytes,
                           sizeof(AO2MOStreamWorkspace) - core_objects);
      // Extra consumers keep the requested tile; the common producer/base
      // consumer may shrink under Select. All numerical capacity is admitted.
      for (std::size_t i = 1; i < request_count; ++i) {
        const auto& item = requests[i].coefficients;
        extra_backing = ArraySizeAdd(
            extra_backing, AO2MOPairWorkspace<T>::Query(std::get<2>(item),
                                                        std::get<3>(item), tile)
                               .Bytes());
      }
      other = ArraySizeAdd(other, extra_backing);
    });
    layout_ = AO2MOStreamLayout<T>::Select(context, frames, request, byte_limit,
                                           other, external_bytes, resident_half,
                                           tile, panel_columns, row_tile);
    layout_.backing_bytes = ArraySizeAdd(layout_.backing_bytes, extra_backing);
    context.Validate([&] {
      first_.emplace(std::get<0>(request.coefficients),
                     std::get<1>(request.coefficients), allocator, byte_limit,
                     layout_.contraction_tile, layout_.ao_panel);
      for (std::size_t i = 0; i < request_count; ++i) {
        const auto& item = requests[i].coefficients;
        second_[i].emplace(std::get<2>(item), std::get<3>(item), allocator,
                           byte_limit,
                           i == 0 ? layout_.contraction_tile : tile);
      }
      auto panels = layout_.panels.Allocate(allocator);
      auto half = Buffer<T>::Create(
          allocator, resident_half ? layout_.local_half_bytes / sizeof(T) : 0);
      ArrayRequire(bool(panels) && bool(half), ArrayErrorCode::kWorkspace);
      panels_ = std::move(panels).Value();
      half_ = std::move(half).Value();
    });
    // GA construction is collective and cannot be inside Validate.
    relay_.emplace(context, allocator, layout_.relay, byte_limit);
  }
  AO2MOStreamWorkspace(const AO2MOStreamWorkspace&) = delete;
  AO2MOStreamWorkspace& operator=(const AO2MOStreamWorkspace&) = delete;
  ~AO2MOStreamWorkspace() = default;
  const AO2MOStreamLayout<T>& Layout() const noexcept {
    return layout_;
  }
  const std::array<std::size_t, 4>& Shape() const noexcept {
    return shape_;
  }

  std::array<std::size_t, 4> Shape(std::size_t request) const {
    ArrayRequire(request < request_count, ArrayErrorCode::kBounds);
    const auto& right = second_[request]->Shape();
    return {shape_[0], shape_[1], right[2], right[3]};
  }

  ExecutionContext& Context() const noexcept {
    return context_;
  }
  const std::array<std::size_t, 2>& RemainingAOShape() const noexcept {
    return ao_shape_;
  }

  // Resident-half convenience path; external storage uses ExecuteWithHalf.
  template <class Read, class Write>
  AO2MOHalfRelayReport Execute(AO2MODataVersion current_source,
                               std::uint64_t generation, Read&& read,
                               Write&& write,
                               const EinsumExecutionPolicy& execution = {}) {
    context_.Validate(
        [&] { ArrayRequire(layout_.resident_half, ArrayErrorCode::kLayout); });
    return ExecuteWithHalf(
        current_source, generation, read, write,
        [&](auto&& produce, auto&& consume) {
          produce([&](std::size_t, std::size_t compact, std::size_t begin,
                      NDArray<const T, 2> block) {
            for (std::size_t i = 0; i < block.shape()[0]; ++i) {
              for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                half_.Span()[(compact + i) * layout_.ao_pairs + begin + j] =
                    block.At({i, j});
              }
            }
          });
          context_.Validate([&] {
            consume([&](std::size_t row, std::size_t k, std::size_t l,
                        NDArray<T, 2> panel) {
              for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
                for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
                  panel.At({i, j}) =
                      half_.Span()[row * layout_.ao_pairs +
                                   (k + i) * ao_shape_[1] + l + j];
                }
              }
            });
          });
        },
        execution);
  }

  // Storage adapter: call collective produce(store) once, then owner-local
  // consume(load) once under coordinated validation. Do not retain callbacks
  // or views. Source/output callbacks keep the same contract as Execute.
  template <class Read, class Write, class Half>
  AO2MOHalfRelayReport ExecuteWithHalf(
      AO2MODataVersion current_source, std::uint64_t generation, Read&& read,
      Write&& write, Half&& half, const EinsumExecutionPolicy& execution = {}) {
    context_.Validate([&] {
      ArrayRequire(current_source == source_ && generation != 0,
                   ArrayErrorCode::kLayout);
      ArrayRequire(execution.max_threads > 0 &&
                       execution.max_threads <= context_.ThreadLimit(),
                   ArrayErrorCode::kThread);
      ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                       BlasCapabilitiesCompatible(execution.blas),
                   ArrayErrorCode::kBackend);
    });
    context_.MatchWords(std::array<std::uint64_t, 1>{generation});
    bool empty = true;
    for (std::size_t i = 0; i < request_count; ++i) {
      empty = empty && ArrayProduct(Shape(i)) == 0;
    }
    if (empty) {
      return {.generation = generation, .complete = true};
    }
    const auto rows = layout_.relay.shape[0];
    const NDArray<T, 2> producer(layout_.panels.Bind(panels_.Span(), 0),
                                 {rows, layout_.ao_panel});
    AO2MOHalfRelayReport report{.generation = generation};
    bool produced = false, consumed = false;
    const auto produce = [&](auto&& store) {
      context_.Validate([&] {
        ArrayRequire(!produced && !consumed, ArrayErrorCode::kLayout);
      });
      report = RelayAO2MOHalfInto(
          context_, relay_->Handle(), layout_.ao_pairs, producer,
          layout_.panels.Bind(panels_.Span(), 1), generation,
          [&](std::size_t begin, NDArray<T, 2> destination) {
            first_->Execute(
                destination.shape()[1],
                [&](std::size_t ket, std::size_t mu, std::size_t nu,
                    NDArray<T, 2> panel) { read(begin + ket, mu, nu, panel); },
                [&](std::size_t ket, std::size_t p, std::size_t q,
                    NDArray<const T, 2> block) {
                  for (std::size_t i = 0; i < block.shape()[0]; ++i) {
                    for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                      destination.At({(p + i) * shape_[1] + q + j, ket}) =
                          block.At({i, j});
                    }
                  }
                },
                execution);
          },
          store);
      produced = true;
    };
    const auto consume = [&](auto&& load) {
      ArrayRequire(produced && !consumed, ArrayErrorCode::kLayout);
      for (std::size_t item = 0; item < request_count; ++item) {
        second_[item]->Execute(
            layout_.local_rows, load,
            [&](std::size_t row, std::size_t r, std::size_t s,
                NDArray<const T, 2> block) {
              const auto width = layout_.relay.tile_shape[0];
              const auto global =
                  (row / width * static_cast<std::size_t>(context_.Size()) +
                   static_cast<std::size_t>(context_.Rank())) *
                      width +
                  row % width;
              if constexpr (request_count == 1) {
                write(global, r, s, block);
              } else {
                write(item, global, r, s, block);
              }
            },
            execution);
      }
      consumed = true;
    };
    if (layout_.ao_pairs == 0) {
      produced = true;
      report.complete = true;
      context_.Validate([&] {
        consume([](std::size_t, std::size_t, std::size_t, NDArray<T, 2>) {
          ArrayRequire(false, ArrayErrorCode::kLayout);
        });
      });
    } else {
      CollectivePhase(context_, [&] { half(produce, consume); });
      context_.Require(produced && consumed, ArrayErrorCode::kLayout);
    }
    return report;
  }

 private:
  ExecutionContext& context_;
  AO2MODataVersion source_;
  std::array<std::size_t, 4> shape_;
  std::array<std::size_t, 2> ao_shape_;
  AO2MOStreamLayout<T> layout_;
  std::optional<AO2MOPairWorkspace<T>> first_;
  std::array<std::optional<AO2MOPairWorkspace<T>>, request_count> second_;
  std::optional<GlobalArray<T, 2>> relay_;
  Buffer<T> panels_, half_;
};

// Convert a completed spin-stacked Coulomb panel into antisymmetric MO
// tiles (pq||rs). Every transform owner publishes only its designated rows.
template <LapackScalar T>
static void PublishAntisymmetricAO2MOTiles(
    std::array<std::optional<GlobalArray<T, 4>>, 16>& fields, std::size_t no,
    std::size_t n, std::size_t width, std::size_t first, std::size_t q0,
    std::size_t s0, NDArray<const T, 3> block, T scale, std::span<T> stage,
    std::span<T> tile) {
  const auto rows = block.shape()[0], nq = block.shape()[1],
             ns = block.shape()[2];
  ArrayRequire(first % n == 0 && rows % n == 0, ArrayErrorCode::kLayout);
  const NDArray<T, 3> panel(stage, {rows, nq, n});
  CopyInto(block, panel.SliceAxis(2, NDArraySlice::Range(s0, s0 + ns)));
  if (s0 + ns != n) {
    return;
  }
  const auto domain_index = [&](std::size_t i) { return i < no ? i : i - no; };
  const auto tail = [&](std::size_t i) {
    return std::min(width - domain_index(i) % width, (i < no ? no : n) - i);
  };
  const auto first_p = first / n, last_p = first_p + rows / n;
  const auto g = panel.AsConst();
  for (std::size_t p = first_p; p < last_p;) {
    const auto np = std::min(tail(p), last_p - p);
    for (std::size_t q = q0; q < q0 + nq;) {
      const auto count_q = std::min(tail(q), q0 + nq - q);
      for (std::size_t r = 0; r < n; r += tail(r)) {
        for (std::size_t s = 0; s < n; s += tail(s)) {
          const auto mask = (p >= no ? 1U : 0U) | (q >= no ? 2U : 0U) |
                            (r >= no ? 4U : 0U) | (s >= no ? 8U : 0U);
          const auto out = fields[mask]->Handle();
          const auto id = out.Descriptor().TileId(
              {domain_index(p) / width, domain_index(q) / width,
               domain_index(r) / width, domain_index(s) / width});
          const auto extents = out.Descriptor().TileShape(id);
          const auto p_offset = domain_index(p) % width;
          const auto q_offset = domain_index(q) % width;
          // A partial q interval is contiguous only within one p plane.
          const auto step = count_q == extents[1] ? np : 1UZ;
          for (std::size_t i = 0; i < np; i += step) {
            std::size_t at = 0;
            for (std::size_t j = 0; j < step; ++j) {
              const auto row = (p + i + j - first_p) * n;
              for (std::size_t k = 0; k < count_q; ++k) {
                for (std::size_t l = r; l < r + extents[2]; ++l) {
                  for (std::size_t m = s; m < s + extents[3]; ++m) {
                    tile[at++] = p + i + j == q + k || l == m
                                     ? T{}
                                     : scale * (g.At({row + l, q + k - q0, m}) -
                                                g.At({row + m, q + k - q0, l}));
                  }
                }
              }
            }
            const auto offset = ((p_offset + i) * extents[1] + q_offset) *
                                extents[2] * extents[3];
            out.PutTileRangeFrom(id, offset, tile.first(at));
          }
        }
      }
      q += count_q;
    }
    p += np;
  }
}

template <std::size_t rank, LapackScalar T, class Consume>
static void WithDistributedMOTile(GlobalArrayView<const T, rank> view,
                                  const std::array<std::size_t, rank>& at,
                                  std::span<T> panel, Consume&& consume) {
  const auto& layout = view.Descriptor();
  const auto id = layout.TileId(at);
  if (layout.IsLocal(id)) {
    const auto tile = view.LocalTile(id);
    consume(tile.View());
  } else {
    const auto shape = layout.TileShape(id);
    const auto values = panel.first(ArrayProduct(shape));
    view.ReadTileInto(id, values);
    consume(NDArray<const T, rank>(values, shape));
  }
}

// Spin-orbital antisymmetrized fields, with occupied/virtual mask in increasing
// axis order. K = C† S dC is anti-Hermitian in the current orthonormal MO
// frame. Inputs are published; each output tile is assigned by its owner.
template <LapackScalar T>
static T DistributedMOFieldsJvpInto(ExecutionContext& context, const auto& one,
                                    const auto& two, auto& one_direction,
                                    auto& two_direction, std::size_t occupied,
                                    std::size_t width,
                                    NDArray<const T, 2> rotation,
                                    std::span<T> panel) {
  const auto m = rotation.shape()[0];
  const std::array domains{occupied, m >= occupied ? m - occupied : 0};
  std::array<std::uint64_t, 44> words{0x4d4f464a5650ULL, occupied, m, width};
  context.Validate([&] {
    ArrayRequire(width && occupied <= m && rotation.shape()[1] == m,
                 ArrayErrorCode::kLayout);
    if (context.Size() > 1) {
      ArrayRequire(
          panel.size() >= ArrayProduct(std::array{width, width, width, width}),
          ArrayErrorCode::kWorkspace);
    }
    ArrayCheckScratch(panel, rotation);
    std::uint64_t hash = 14695981039346656037ULL;
    double scale = 0., defect = 0.;
    for (std::size_t p = 0; p < m; ++p) {
      for (std::size_t q = 0; q < m; ++q) {
        const auto value = rotation.At({p, q});
        ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
        scale = std::max(scale, std::abs(value));
        defect = std::max(
            defect, std::abs(value + ArrayConjugate(rotation.At({q, p}))));
        for (const auto word : GlobalArrayScalarWords(value)) {
          hash = (hash ^ word) * 1099511628211ULL;
        }
      }
    }
    ArrayRequire(defect <= 1e-11 * std::max(1., scale),
                 ArrayErrorCode::kNumeric);
    std::array<std::span<const std::byte>, 20> reads{}, writes{};
    const auto check = [&]<std::size_t rank>(GlobalArrayView<const T, rank> src,
                                             GlobalArrayView<T, rank> dst,
                                             std::size_t slot) {
      const auto& source = src.Descriptor();
      const auto& target = dst.Descriptor();
      ArrayRequire(
          &source.Context() == &context && &target.Context() == &context &&
              source.State() == GlobalArrayState::kComplete &&
              target.State() == GlobalArrayState::kComplete &&
              source.HasPayload() && target.HasPayload() &&
              !src.IsConjugated() && !target.RemoteAccessOpen() &&
              source.Distribution() != GlobalArrayDistribution::kReplicated &&
              (context.Size() == 1 || source.RemoteAccessOpen()),
          ArrayErrorCode::kLayout);
      GlobalArrayMatchLayout(dst, src);
      const auto mask = rank == 2 ? slot : slot - 4;
      for (std::size_t axis = 0; axis < rank; ++axis) {
        const auto extent = domains[(mask >> axis) & 1];
        ArrayRequire(source.Shape()[axis] == extent, ArrayErrorCode::kShape);
        const auto edges = source.Boundaries(axis);
        for (std::size_t k = 1; k < edges.size(); ++k) {
          ArrayRequire(
              edges[k] - edges[k - 1] == std::min(width, extent - edges[k - 1]),
              ArrayErrorCode::kLayout);
        }
      }
      source.CheckScratch(std::as_bytes(panel));
      target.CheckScratch(std::as_bytes(panel));
      target.CheckScratch(std::as_bytes(rotation.Storage()));
      reads[slot] = std::as_bytes(source.LocalStorage());
      writes[slot] = std::as_bytes(target.LocalStorage());
      words[4 + slot] = source.Identity();
      words[24 + slot] = target.Identity();
    };
    for (std::size_t i = 0; i < 4; ++i) {
      check(one[i]->Handle(), one_direction[i]->Handle(), i);
    }
    for (std::size_t i = 0; i < 16; ++i) {
      check(two[i]->Handle(), two_direction[i]->Handle(), i + 4);
    }
    words[0] ^= hash;
    const auto disjoint = [](auto a, auto b) {
      return !ArrayRangesOverlap(a.data(), a.size_bytes(), b.data(),
                                 b.size_bytes());
    };
    for (std::size_t i = 0; i < writes.size(); ++i) {
      for (std::size_t j = 0; j < reads.size(); ++j) {
        ArrayRequire(
            words[24 + i] != words[4 + j] && disjoint(writes[i], reads[j]),
            ArrayErrorCode::kAliasing);
      }
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(
            words[24 + i] != words[24 + j] && disjoint(writes[i], writes[j]),
            ArrayErrorCode::kAliasing);
      }
    }
  });
  context.MatchWords(words);

  double trace = 0.;
  CollectivePhase(context, [&] {
    const auto visit = [&]<std::size_t rank>(const auto& fields,
                                             GlobalArrayView<T, rank> out,
                                             std::size_t mask) {
      const auto& layout = out.Descriptor();
      for (std::size_t l = 0; l < layout.LocalTileCount(); ++l) {
        const auto id = layout.LocalTileId(l);
        auto at = layout.Coordinates(id);
        const auto origin = layout.TileOrigin(id);
        const auto lease = out.WriteLocalTile(id);
        const auto tile = lease.View();
        std::ranges::fill(tile.Storage(), T{});
        for (std::size_t axis = 0; axis < rank; ++axis) {
          const auto bit = 1UZ << axis;
          const auto p0 = origin[axis] + ((mask & bit) ? occupied : 0);
          const auto p_extent = tile.shape()[axis];
          const auto stride = static_cast<std::size_t>(tile.strides()[axis]);
          const auto blocks = tile.Size() / (p_extent * stride);
          const auto saved = at[axis];
          for (std::size_t spin = 0; spin < domains.size(); ++spin) {
            const auto from = (mask & ~bit) | (spin << axis);
            for (std::size_t base = 0; base < domains[spin]; base += width) {
              const auto q0 = base + (spin ? occupied : 0);
              const auto q_extent = std::min(width, domains[spin] - base);
              bool active = false;
              for (std::size_t p = 0; p < p_extent; ++p) {
                for (std::size_t q = 0; q < q_extent; ++q) {
                  active |= rotation.At({q0 + q, p0 + p}) != T{};
                }
              }
              if (!active) {
                continue;
              }
              at[axis] = base / width;
              WithDistributedMOTile(
                  fields[from]->Handle(), at, panel, [&](auto value) {
                    for (std::size_t p = 0; p < p_extent; ++p) {
                      for (std::size_t q = 0; q < q_extent; ++q) {
                        auto factor = rotation.At({q0 + q, p0 + p});
                        if (axis < rank / 2) {
                          factor = ArrayConjugate(factor);
                        }
                        if (factor != T{}) {
                          for (std::size_t b = 0; b < blocks; ++b) {
                            auto* destination =
                                tile.data() + (b * p_extent + p) * stride;
                            const auto* source =
                                value.data() + (b * q_extent + q) * stride;
                            for (std::size_t k = 0; k < stride; ++k) {
                              destination[k] += factor * source[k];
                            }
                          }
                        }
                      }
                    }
                  });
            }
          }
          at[axis] = saved;
        }
        if constexpr (rank == 2) {
          const auto fixed = (mask & 1UZ) | ((mask & 2UZ) << 1);
          // Physical Fock also changes through dD_ai=K_ai, dD_ia=conj(K_ai).
          for (std::size_t i = 0; i < domains[0]; i += width) {
            for (std::size_t a = 0; a < domains[1]; a += width) {
              for (const bool transpose : {false, true}) {
                const auto r = transpose ? a : i, s = transpose ? i : a;
                WithDistributedMOTile(
                    two[fixed | (transpose ? 2UZ : 8UZ)]->Handle(),
                    std::array{at[0], r / width, at[1], s / width}, panel,
                    [&](auto value) {
                      for (std::size_t p = 0; p < tile.shape()[0]; ++p) {
                        for (std::size_t q = 0; q < tile.shape()[1]; ++q) {
                          for (std::size_t b = 0; b < value.shape()[1]; ++b) {
                            for (std::size_t d = 0; d < value.shape()[3]; ++d) {
                              const auto factor =
                                  transpose
                                      ? ArrayConjugate(rotation.At(
                                            {occupied + a + b, i + d}))
                                      : rotation.At({occupied + a + d, i + b});
                              tile.At({p, q}) +=
                                  value.At({p, b, q, d}) * factor;
                            }
                          }
                        }
                      }
                    });
              }
            }
          }
          if (mask == 1) {
            const auto primal = one[1]->Handle().LocalTile(id);
            const auto fock = primal.View();
            for (std::size_t a = 0; a < tile.shape()[0]; ++a) {
              for (std::size_t i = 0; i < tile.shape()[1]; ++i) {
                trace +=
                    2 *
                    std::real(fock.At({a, i}) *
                              ArrayConjugate(rotation.At(
                                  {occupied + origin[0] + a, origin[1] + i})));
              }
            }
          }
        }
        ArrayRequire(
            std::ranges::all_of(tile.Storage(),
                                [](T value) { return SolverFinite(value); }),
            ArrayErrorCode::kNumeric);
      }
    };
    for (std::size_t i = 0; i < 16; ++i) {
      visit(two, two_direction[i]->Handle(), i);
    }
    for (std::size_t i = 0; i < 4; ++i) {
      visit(one, one_direction[i]->Handle(), i);
    }
  });
  return T(context.Sum(trace));
}

// Pull physical Fock, two-electron fields and the reference determinant
// back through K[a,i]=z in the active MO basis, including the Fock density
// response. Shared collinear modes map each spin orbital to (spin, spatial).
template <bool restricted, LapackScalar T, bool shared = false>
static void DistributedMOOrbitalGradient(
    ExecutionContext& context, const auto& one, const auto& two,
    const auto& gradients, std::size_t width, NDArray<T, 2> output,
    std::span<T> panel, T reference_seed = T{1},
    std::span<const std::array<std::size_t, 2>> shared_modes = {},
    std::array<std::size_t, 3> shared_domains = {}) {
  static_assert(!shared || !restricted);
  const auto shape = one[1]->Descriptor().Shape();
  const std::array domains{shape[1], shape[0]};
  [[maybe_unused]] const auto sector = [&](std::size_t p) {
    return p < shared_domains[0]                       ? 0
           : p < shared_domains[0] + shared_domains[1] ? 1
                                                       : 2;
  };
  const auto add_density_pair = [&](std::size_t i, std::size_t a, T value) {
    if constexpr (shared) {
      const auto [is, p] = shared_modes[i];
      const auto [as, q] = shared_modes[domains[0] + a];
      if (is == as) {
        output.At({p, q}) += value;
      }
    } else {
      output.At({i, a}) += value;
    }
  };
  const auto visit_local = [&](auto view, auto&& visit) {
    const auto& layout = view.Descriptor();
    for (std::size_t local = 0; local < layout.LocalTileCount(); ++local) {
      const auto id = layout.LocalTileId(local);
      const auto lease = view.LocalTile(id);
      visit(layout.TileOrigin(id), lease.View());
    }
  };
  const auto with_tile = [&]<std::size_t rank>(
                             const auto& fields, std::size_t slot,
                             const std::array<std::size_t, rank>& at,
                             auto&& use) {
    WithDistributedMOTile(fields[slot]->Handle(), at, panel,
                          std::forward<decltype(use)>(use));
  };
  CollectivePhase(context, [&] {
    std::ranges::fill(output.Storage(), T{});
    visit_local(one[1]->Handle(), [&](auto origin, auto fock) {
      for (std::size_t a = 0; a < fock.shape()[0]; ++a) {
        for (std::size_t i = 0; i < fock.shape()[1]; ++i) {
          add_density_pair(
              origin[1] + i, origin[0] + a,
              reference_seed * (restricted ? T{4} : T{2}) * fock.At({a, i}));
        }
      }
    });
    for (std::size_t slot = 0; slot < gradients.size(); ++slot) {
      std::visit(
          [&]<std::size_t rank>(GlobalArrayView<T, rank> view) {
            const auto mask = rank == 2 ? slot : slot - 4;
            const auto& fields = [&]() -> const auto& {
              if constexpr (rank == 2) {
                return one;
              } else {
                return two;
              }
            }();
            visit_local(view, [&](auto origin, auto bar) {
              auto at = origin;
              for (auto& index : at) {
                index /= width;
              }
              for (std::size_t axis = 0; axis < rank; ++axis) {
                const auto flip = 1UZ << axis;
                const bool is_virtual = (mask & flip) != 0;
                const auto extent = bar.shape()[axis];
                const auto stride =
                    static_cast<std::size_t>(bar.strides()[axis]);
                const auto blocks = bar.Size() / (extent * stride);
                const auto saved = at[axis];
                const auto leg = [&](bool virtual_target) {
                  [[maybe_unused]] const auto offset =
                      virtual_target ? domains[0] : 0;
                  const auto source =
                      (mask & ~flip) | (virtual_target ? flip : 0);
                  for (std::size_t base = 0; base < domains[virtual_target];
                       base += width) {
                    at[axis] = base / width;
                    with_tile(fields, source, at, [&](auto primal) {
                      const auto other = primal.shape()[axis];
                      for (std::size_t p = 0; p < extent; ++p) {
                        for (std::size_t q = 0; q < other; ++q) {
                          auto here = origin[axis] + p, away = base + q;
                          auto reverse = is_virtual;
                          if constexpr (shared) {
                            const auto [hs, h] =
                                shared_modes[here +
                                             (is_virtual ? domains[0] : 0)];
                            const auto [as, a] = shared_modes[away + offset];
                            if (hs != as || sector(h) == sector(a)) {
                              continue;
                            }
                            here = h;
                            away = a;
                            reverse = here > away;
                          }
                          T product{};
                          for (std::size_t block = 0; block < blocks; ++block) {
                            const auto* b =
                                bar.data() + (block * extent + p) * stride;
                            const auto* x =
                                primal.data() + (block * other + q) * stride;
                            for (std::size_t k = 0; k < stride; ++k) {
                              product += ArrayConjugate(b[k]) * x[k];
                            }
                          }
                          // K[a,i]=z and K[i,a]=-conj(z). Bra legs conjugate K.
                          const bool bra = restricted && rank == 4
                                               ? axis % 2 == 0
                                               : axis < rank / 2;
                          const auto value = bra != reverse
                                                 ? product
                                                 : ArrayConjugate(product);
                          if (reverse) {
                            output.At({away, here}) -= value;
                          } else {
                            output.At({here, away}) += value;
                          }
                        }
                      }
                    });
                  }
                };
                leg(!is_virtual);
                if constexpr (shared) {
                  leg(is_virtual);
                }
                at[axis] = saved;
              }
              if constexpr (rank == 2) {
                const auto fixed = (mask & 1UZ) | ((mask & 2UZ) << 1U);
                for (std::size_t i = 0; i < domains[0]; i += width) {
                  for (std::size_t a = 0; a < domains[1]; a += width) {
                    for (const bool second : {true, false}) {
                      const auto bra = second ? a : i, ket = second ? i : a;
                      const std::array source{at[0], bra / width, at[1],
                                              ket / width};
                      const auto accumulate = [&](auto primal, T scale) {
                        for (std::size_t b = 0; b < primal.shape()[1]; ++b) {
                          for (std::size_t d = 0; d < primal.shape()[3]; ++d) {
                            T product{};
                            for (std::size_t p = 0; p < bar.shape()[0]; ++p) {
                              for (std::size_t q = 0; q < bar.shape()[1]; ++q) {
                                product += ArrayConjugate(bar.At({p, q})) *
                                           primal.At({p, b, q, d});
                              }
                            }
                            // Fock also depends on the rotating
                            // density.
                            if (second) {
                              add_density_pair(i + d, a + b, scale * product);
                            } else {
                              add_density_pair(i + b, a + d,
                                               scale * ArrayConjugate(product));
                            }
                          }
                        }
                      };
                      const auto canonical_slot = fixed | (second ? 2UZ : 8UZ);
                      if constexpr (restricted) {
                        // The spatial Fock responds to 2J-K in raw Coulomb
                        // order. The accumulators use antisymmetrized order.
                        const auto use = [&](const auto& order,
                                             const auto& inverse, T scale) {
                          std::array<std::size_t, 4> raw{};
                          std::size_t slot = 0;
                          for (std::size_t k = 0; k < raw.size(); ++k) {
                            raw[k] = source[order[k]];
                            slot |= ((canonical_slot >> order[k]) & 1U) << k;
                          }
                          with_tile(two, slot, raw, [&](auto primal) {
                            accumulate(primal.TransposeView(inverse), scale);
                          });
                        };
                        use(std::array{0, 2, 1, 3}, std::array{0, 2, 1, 3},
                            T{2});
                        use(std::array{0, 3, 1, 2}, std::array{0, 2, 3, 1},
                            T{-1});
                      } else {
                        with_tile(
                            two, canonical_slot, source,
                            [&](auto primal) { accumulate(primal, T{1}); });
                      }
                    }
                  }
                }
              }
            });
          },
          gradients[slot]);
    }
  });
  context.Sum(output.Storage());
  context.Require(
      std::ranges::all_of(output.Storage(),
                          [](T value) { return SolverFinite(value); }),
      ArrayErrorCode::kNumeric);
}

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_DISTRIBUTED_HPP
