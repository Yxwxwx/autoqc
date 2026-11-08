#ifndef AUTOQC_AO2MO_DISTRIBUTED_HPP
#define AUTOQC_AO2MO_DISTRIBUTED_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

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
  const auto match_version = [&](AO2MODataVersion version) {
    std::array<std::uint64_t, 1 + sizeof(BasisDigest)> words{};
    words[0] = version.revision;
    for (std::size_t i = 0; i < version.identity.size(); ++i) {
      words[i + 1] = version.identity[i];
    }
    context.MatchWords(words);
  };
  match_version(source);
  std::apply(
      [&](const auto&... slot) {
        const auto match = [&](const auto& selection) {
          using T = typename decltype(selection.coefficients)::ValueType;
          match_version({selection.frame.identity, 1});
          match_version(selection.version);
          context.MatchWords(std::array<std::uint64_t, 8>{
              std::same_as<T, double> ? 0U : 1U,
              static_cast<std::uint64_t>(selection.frame.representation),
              static_cast<std::uint64_t>(selection.frame.layout),
              std::bit_cast<std::uint64_t>(
                  selection.frame.small_component_scale),
              selection.frame.dimension, selection.coefficients.shape()[1],
              selection.columns.size(), selection.channel});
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
        (match(slot), ...);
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
};

// Bounded relay [MO rows, ranks*panel columns], with cyclic row-tile owners.
// Produce(ao_begin, panel) fills all valid columns; Consume(global_row,
// compact_local_row, ao_begin, block) consumes a borrowed owner block locally.
// Callbacks must not enter shared collectives or retain borrowed views. A
// consumer may perform RankLocal dataset writes, not collective file lifecycle.
// Only successful return publishes this generation; failure invalidates it.
template <AO2MOScalar T, class Produce, class Consume>
AO2MOHalfRelayReport RelayAO2MOHalfInto(
    ExecutionContext& context, GlobalArrayView<T, 2> relay,
    std::size_t ao_columns, NDArray<T, 2> panel, std::span<T> transfer,
    std::uint64_t generation, Produce&& produce, Consume&& consume,
    std::size_t byte_limit = kMaxAllocation,
    std::span<const std::size_t> boundaries = {}) {
  std::size_t rows = 0, width = 0, stripe = 0, local_rows = 0,
              fragment_width = 0;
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
    fragment_width =
        std::min({transfer.size(), context.Policy().transfer_bytes / sizeof(T),
                  static_cast<std::size_t>(std::numeric_limits<int>::max())});
    ArrayRequire(rows == 0 || ao_columns == 0 || fragment_width > 0,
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
  context.MatchWords(
      std::array<std::uint64_t, 6>{relay.Descriptor().Identity(), generation,
                                   rows, width, ao_columns, boundaries.size()});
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
      CollectivePhase(context, [&] {
        if (count != 0) {
          const Timer<> timer;
          produce(begin, valid);
          report.produce_seconds += timer.Elapsed().wall;
        }
      });
      bool put_ok = true;
      auto code = ArrayErrorCode::kBackend;
      try {
        if (count != 0) {
          const Timer<> timer;
          const std::array<std::size_t, 2> origin{0, slot};
          relay.PutFrom(origin, valid.AsConst(), transfer);
          report.transfer_seconds += timer.Elapsed().wall;
          ++report.put_calls;
          const auto bytes = rows * count * sizeof(T);
          const auto local = local_rows * count * sizeof(T);
          report.logical_bytes += bytes;
          report.local_bytes += local;
          report.remote_bytes += bytes - local;
          const auto fragments =
              rows * (count / fragment_width + (count % fragment_width != 0));
          report.transfer_fragments += fragments;
          if (context.Size() > 1) {
            report.mpi_put_flushes += fragments;
          }
        }
      } catch (const ArrayError& error) {
        put_ok = false;
        code = error.Code();
      } catch (...) {
        put_ok = false;
      }
      {
        const Timer<> timer;
        relay.Sync();
        report.sync_seconds += timer.Elapsed().wall;
      }
      context.Require(put_ok, code);
      context.Validate([&] {
        const Timer<> timer;
        std::size_t compact_row = 0;
        for (std::size_t t = 0; t < layout.LocalTileCount(); ++t) {
          const auto id = layout.LocalTileId(t);
          const auto row = layout.TileOrigin(id)[0];
          const auto lease = relay.LocalTile(id);
          const auto tile = lease.View();
          for (std::size_t producer = 0;
               producer < static_cast<std::size_t>(context.Size());
               ++producer) {
            const auto column = producer * width;
            const auto [first, size] = range(round, producer);
            if (size == 0) {
              continue;
            }
            const NDArray<const T, 2> block(
                tile.Storage(), {tile.shape()[0], size},
                {tile.strides()[0], tile.strides()[1]}, tile.Origin() + column);
            consume(row, compact_row, first, block);
          }
          compact_row += tile.shape()[0];
        }
        report.consume_seconds += timer.Elapsed().wall;
      });
      {
        const Timer<> timer;
        relay.Sync();
        report.sync_seconds += timer.Elapsed().wall;
      }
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

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_DISTRIBUTED_HPP
