#ifndef AUTOQC_AO2MO_FITTING_HPP
#define AUTOQC_AO2MO_FITTING_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <tuple>

#include "ao2mo/plan.hpp"
#include "autoqc/wick_factors.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// The prefix maps a rank boundary to the first owned element in each
// row. Keep padding outside the collective, including symmetric pair tails.
template <AO2MOScalar T, class Offset>
void ShareFittedRows(ExecutionContext& context, Allocator allocator,
                     std::span<T> values, std::size_t rows, std::size_t stride,
                     const Offset& offset) {
  const auto ranks = as<std::size_t>(context.Size());
  const auto rank = as<std::size_t>(context.Rank());
  if (context.Size() > 1 &&
      (values.size_bytes() >= context.Policy().transfer_bytes ||
       context.Size() > context.MaxNodeSize())) {
    using Panel = OwnerPreparedPanel<T>;
    auto owners = Buffer<std::uint64_t>::Create(
        allocator, ArrayMultiply(ranks, Panel::kMetadataWords));
    auto layout = Buffer<int>::Create(
        allocator, ArrayMultiply(ranks, Panel::kLayoutWords));
    if (!context.MaxCount(!owners || !layout)) {
      bool done = false;
      if (context.TryGatherOwnedPreparedPanels<T>(
              owners.Value().Span(), layout.Value().Span(),
              [&]() -> std::optional<Panel> {
                if (done || !rows) {
                  return std::nullopt;
                }
                done = true;
                const auto width = offset(ranks), first = offset(rank);
                const auto size =
                    ArraySizeAdd(ArrayMultiply(rows - 1, stride), width);
                ArrayRequire(size <= values.size(), ArrayErrorCode::kShape);
                return Panel{values.first(size), first,
                             offset(rank + 1) - first};
              },
              rows, stride)) {
        return;
      }
    }
  }
  for (auto r = 0UZ; r < ranks; ++r) {
    const auto first = offset(r), end = offset(r + 1);
    if (end == first) {
      continue;
    }
    for (auto i = 0UZ; i < rows; ++i) {
      context.Broadcast(values.subspan(i * stride + first, end - first),
                        as<int>(r));
    }
  }
}

inline AOFrame FittedAOFrame(MoleView molecule, const AOFrame& requested) {
  ArrayRequire(molecule.coulomb != nullptr, ArrayErrorCode::kLayout);
  const auto spatial = requested.representation == AoRepresentation::kSpinor
                           ? AoRepresentation::kSpherical
                           : requested.representation;
  ArrayRequire(molecule.coulomb->frame == MakeAOFrame(molecule, spatial),
               ArrayErrorCode::kLayout);
  return MakeAOFrame(molecule, requested.representation, requested.layout,
                     requested.small_component_scale);
}

// One transformed Q row per worker. The two coefficient panels are shared.
// The frozen Wick order first reduces the shorter MO side against the AO row.
template <AO2MOScalar T>
struct FittedMOPairPlan {
  TensorMemoryPlan<T, 3> layout;
  TaskTeamPlan team;
  std::size_t converted = 0, worker = 0;

  constexpr FittedMOPairPlan(std::size_t n, std::size_t p, std::size_t q,
                             AoRepresentation representation,
                             std::size_t rows = 1, int threads = 1,
                             std::size_t limit = kMaxAllocation,
                             std::optional<bool> scatter = {}) {
    if constexpr (std::same_as<T, double>) {
      ArrayRequire(representation != AoRepresentation::kSpinor,
                   ArrayErrorCode::kLayout);
    }
    if (!p || !q || !rows) {
      return;
    }
    layout.Add(std::array{n, p}, alignof(T));
    layout.Add(std::array{n, q}, alignof(T));
    if constexpr (!std::same_as<T, double>) {
      if (representation != AoRepresentation::kSpinor) {
        converted = ArrayMultiply(n, n);
      }
    }
    worker = ArraySizeAdd(converted, ArrayMultiply(n, std::min(p, q)));
    if (scatter.value_or(p > q && q > 1)) {
      worker = ArraySizeAdd(worker, ArrayMultiply(p, q));
    }
    ArrayRequire(layout.Bytes() <= limit, ArrayErrorCode::kWorkspace);
    team = TaskTeamPlan::Prepare(rows, threads, 0,
                                 ArrayMultiply(worker, sizeof(T)),
                                 limit - layout.Bytes());
    layout.Add(std::array{as<std::size_t>(team.outer_workers), worker},
               alignof(T));
  }
  constexpr std::size_t Bytes() const {
    return layout.Bytes();
  }
};

// Synchronous transformation of a consecutive auxiliary panel. The generated
// Wick recipe conjugates the bra coefficients only, including for spinors.
template <AO2MOScalar T>
void AO2MOFactorsInto(MoleView molecule, const AO2MOSelection<T>& left,
                      const AO2MOSelection<T>& right, NDArray<T, 3> output,
                      Allocator allocator, std::size_t byte_limit,
                      EinsumExecutionPolicy execution = {}, T beta = {},
                      std::size_t first = 0) {
  const auto frame = FittedAOFrame(molecule, left.frame);
  const auto* factors = molecule.coulomb;
  left.Validate(frame);
  right.Validate(frame);
  const auto native = MakeAOFrame(molecule, frame.representation);
  const auto count = output.shape()[0], n = native.dimension;
  ArrayRequire(first <= factors->Rank() && count <= factors->Rank() - first &&
                   output.shape()[1] == left.columns.size() &&
                   output.shape()[2] == right.columns.size(),
               ArrayErrorCode::kShape);
  ArrayCheckOutput(output, left.coefficients, right.coefficients);
  ArrayCheckScratch(left.columns, output);
  ArrayCheckScratch(right.columns, output);
  CheckGtoMoleculeOutput(molecule, output);
  const auto panel = NDArraySlice::Range(first, first + count);
  const auto p = left.columns.size(), q = right.columns.size();
  // If reversed, transpose both the AO and MO axes. No Hermiticity assumption.
  const auto slab = [&](auto array, std::size_t i) {
    if (p > q) {
      array = array.TransposeView({0, 2, 1});
    }
    return array.SliceAxis(0, NDArraySlice::Range(i, i + 1));
  };
  NDArray<const T, 3> source;
  NDArray<const double, 3> spatial;
  if (frame.representation == AoRepresentation::kSpinor) {
    if constexpr (std::same_as<T, std::complex<double>>) {
      source = factors->Spinor().SliceAxis(0, panel);
    } else {
      throw ArrayError(ArrayErrorCode::kLayout);
    }
  } else {
    spatial = factors->Real().SliceAxis(0, panel);
    if constexpr (std::same_as<T, double>) {
      source = spatial;
    }
  }
  if (!output.Size()) {
    return;
  }
  BudgetAllocator budget(allocator, byte_limit);
  const auto out = slab(output, 0);
  const auto split =
      count >= 4 && execution.max_threads > 1 && execution.AllowsOuter();
  const FittedMOPairPlan<T> memory(
      n, p, q, frame.representation, count, split ? execution.max_threads : 1,
      budget.AvailableBytes(), !out.IsContiguous());
  auto data = GtoAllocate<T>(budget.GetAllocator(), memory.layout.elements);
  const auto slot = [&](auto i) { return memory.layout.Bind(data.Span(), i); };
  const NDArray<T, 2> a(slot(0), {n, p}), b(slot(1), {n, q});
  const auto scratch = slot(2);
  if (memory.converted) {
    source = {scratch.first(memory.converted), {1, n, n}};
  }
  const auto pack = [&](std::size_t first_row) {
    const auto component = [&](AO2MOSelection<T> selection, NDArray<T, 2> out) {
      selection.frame = native;
      selection.coefficients = selection.coefficients.SliceAxis(
          0, NDArraySlice::Range(first_row, first_row + n));
      selection.PackInto(out);
    };
    auto bra_selection = left;
    bra_selection.coefficients = left.coefficients.Conjugate();
    component(bra_selection, a);
    component(right, b);
  };
  // Both spin components contribute to a single pair before its contraction.
  // The raw SS integrals have two unscaled momentum factors.
  const bool second = frame.layout != AOFrameLayout::kNative;
  const auto scale = frame.small_component_scale * frame.small_component_scale;
  NDArray<const T, 3> other = source;
  if (second) {
    left.ValidateValues();
    right.ValidateValues();
    ArrayRequire(std::isfinite(scale) && scale > 0, ArrayErrorCode::kNumeric);
    if constexpr (std::same_as<T, std::complex<double>>) {
      if (frame.layout == AOFrameLayout::kRkb) {
        other = factors->Spinor(true).SliceAxis(0, panel);
      }
    }
  }
  const auto& blas = execution.blas;
  pack(0);
  const auto in = slab(source, 0);
  const typename WickFactorAO2MO<T>::Inputs inputs{
      in.AsDynamic(), (p > q ? b : a).AsDynamic().AsConst().Conjugate(),
      (p > q ? a : b).AsDynamic().AsConst()};
  const WickFactorAO2MO<T> plan(
      budget.GetAllocator(), inputs, out.AsDynamic(),
      ArrayMultiply(memory.worker - memory.converted, sizeof(T)),
      memory.team.outer_workers > 1
          ? EinsumExecutionPolicy{1, EinsumThreading::kSerial, blas}
          : execution);
  const auto run = [&](auto src, T alpha, T accumulate) {
    ParallelForTasks(
        count, memory.team, blas, [&](int lane, int, auto, auto&& next) {
          const auto worker = scratch.subspan(
              as<std::size_t>(lane) * memory.worker, memory.worker);
          auto binding = inputs;
          while (auto i = next()) {
            auto row = slab(src, memory.converted ? 0 : *i);
            if (memory.converted) {
              const NDArray<T, 3> converted(worker.first(memory.converted),
                                            {1, n, n});
              CopyInto(spatial.SliceAxis(0, NDArraySlice::Range(*i, *i + 1)),
                       converted);
              row = slab(converted.AsConst(), 0);
            }
            const auto u = slab(output, *i);
            binding[0] = row.AsDynamic();
            plan.Execute(binding, u.AsDynamic(),
                         worker.subspan(memory.converted), alpha, accumulate);
          }
        });
  };
  run(source, T{1}, beta);
  if (second) {
    pack(n);
    run(other, T{scale}, T{1});
  }
}

template <AO2MOScalar T>
std::size_t FittedMOTile(std::size_t count, std::size_t step,
                         const BudgetAllocator<>& budget,
                         ExecutionContext* context) {
  ArrayRequire(step != 0, ArrayErrorCode::kShape);
  const auto limit = std::min(512UZ, count);
  const auto tile = std::min(
      limit, std::max(1UZ, budget.AvailableBytes() / sizeof(T) / step / 8));
  return context && context->Size() > 1 ? context->MinCount(tile) : tile;
}

// Split Q between ranks and publish three-index slabs only when the
// consumer needs the same range on every rank. For spin-stacked orbitals
// the components sum inside each pair, before the four-index product.
template <bool spin_sum, AO2MOScalar T, std::size_t channels, class F>
  requires(channels == 1 || channels == 2)
std::size_t ForEachFittedMOBlock(
    MoleView mol, const std::array<AO2MOSelection<T>, channels>& spaces,
    std::size_t first, std::size_t end, BudgetAllocator<>& budget,
    EinsumExecutionPolicy execution, ExecutionContext* context, F&& consume) {
  constexpr auto kBlocks = spin_sum ? 1UZ : channels;
  const auto ranks = context ? as<std::size_t>(context->Size()) : 1UZ;
  const auto rank = context ? as<std::size_t>(context->Rank()) : 0UZ;
  std::size_t step = 0;
  std::array<std::size_t, kBlocks> squares{};
  CollectivePhase(context, [&] {
    ArrayRequire(mol.coulomb && first <= end && end <= mol.coulomb->Rank(),
                 ArrayErrorCode::kBounds);
    for (auto i = 0UZ; i < kBlocks; ++i) {
      const auto n = spaces[i].columns.size();
      squares[i] = ArrayMultiply(n, n);
      step = ArraySizeAdd(step, squares[i]);
    }
  });
  if (!step || first == end) {
    return 0;
  }
  const auto tile = FittedMOTile<T>(end - first, step, budget, context);
  Buffer<T> data;
  CollectivePhase(context, [&] {
    data = GtoAllocate<T>(budget.GetAllocator(), ArrayMultiply(tile, step));
  });
  for (auto start = first; start < end;) {
    const auto count = std::min(tile, end - start);
    const auto offset = [&](auto r) {
      return PartitionOffset(count, ranks, r);
    };
    std::array<NDArray<const T, 3>, kBlocks> slabs;
    CollectivePhase(context, [&] {
      auto rest = data.Span();
      const auto lo = offset(rank), hi = offset(rank + 1);
      for (auto i = 0UZ; i < kBlocks; ++i) {
        const auto n = spaces[i].columns.size();
        const NDArray<T, 3> slab(rest.first(count * squares[i]), {count, n, n});
        rest = rest.subspan(slab.Size());
        slabs[i] = slab.AsConst();
        if (hi == lo || !n) {
          continue;
        }
        const auto local = slab.SliceAxis(0, NDArraySlice::Range(lo, hi));
        for (auto s = i; s < (spin_sum ? channels : i + 1); ++s) {
          AO2MOFactorsInto(mol, spaces[s], spaces[s], local,
                           budget.GetAllocator(), budget.AvailableBytes(),
                           execution, s == i ? T{} : T{1}, start + lo);
        }
      }
    });
    if (ranks > 1) {
      auto rest = data.Span();
      for (auto square : squares) {
        ShareFittedRows(*context, budget.GetAllocator(),
                        rest.first(count * square), 1, count * square,
                        [&](auto r) { return offset(r) * square; });
        rest = rest.subspan(count * square);
      }
    }
    CollectivePhase(context,
                    [&] { consume(slabs, start == first ? T{} : T{1}); });
    start += count;
  }
  return data.Bytes();
}

template <AO2MOScalar T, class F>
void ForEachFittedMOBlock(MoleView mol, const AO2MOSelection<T>& space,
                          std::size_t first, std::size_t end,
                          BudgetAllocator<>& budget,
                          EinsumExecutionPolicy execution, F&& consume) {
  ForEachFittedMOBlock<false>(
      mol, std::array{space}, first, end, budget, execution, nullptr,
      [&](const auto& slabs, T beta) { consume(slabs[0], beta); });
}

template <AO2MOScalar T>
void ContractFittedPairsInto(NDArray<const T, 3> left,
                             NDArray<const T, 3> right, NDArray<T, 4> output,
                             BudgetAllocator<>& budget,
                             EinsumExecutionPolicy execution, T alpha, T beta) {
  const typename WickFactorERI<T>::Inputs inputs{left.AsDynamic(),
                                                 right.AsDynamic()};
  const WickFactorERI<T> plan(budget.GetAllocator(), inputs, output.AsDynamic(),
                              budget.AvailableBytes(), execution);
  auto scratch =
      GtoAllocate<T>(budget.GetAllocator(), plan.WorkspaceElements());
  plan.Execute(inputs, output.AsDynamic(), scratch.Span(), alpha, beta);
}

// In GHF the spin sum belongs inside each pair. Contracting like-spin
// components separately would discard the two cross terms.
template <AO2MOScalar T, std::size_t spins>
  requires(spins == 1 || spins == 2)
void AO2MOFittedInto(
    MoleView molecule,
    const std::array<AO2MORequest<T, T, T, T>, spins>& requests,
    NDArray<T, 4> output, Allocator allocator, std::size_t byte_limit,
    EinsumExecutionPolicy execution = {}) {
  const auto frame =
      FittedAOFrame(molecule, std::get<0>(requests[0].coefficients).frame);
  if constexpr (spins == 2) {
    (void)ScalarSpinAO2MOChannels(frame, requests);
  }
  for (const auto& request : requests) {
    request.Validate({frame, frame, frame, frame});
    ArrayRequire(std::ranges::equal(output.shape(), request.Shape()),
                 ArrayErrorCode::kShape);
    std::apply(
        [&](const auto&... c) {
          ArrayCheckOutput(output, c.coefficients...);
          (ArrayCheckScratch(c.columns, output), ...);
          (c.ValidateValues(), ...);
        },
        request.coefficients);
  }
  CheckGtoMoleculeOutput(molecule, output);
  const auto rank = molecule.coulomb->Rank();
  if (!output.Size() || !rank) {
    FillInto(output, T{});
    return;
  }
  const auto same = [](const auto& a, const auto& b) {
    return a.version == b.version && a.channel == b.channel &&
           a.coefficients.data() == b.coefficients.data() &&
           a.coefficients.IsConjugated() == b.coefficients.IsConjugated() &&
           std::ranges::equal(a.coefficients.strides(),
                              b.coefficients.strides()) &&
           std::ranges::equal(a.columns, b.columns);
  };
  const bool reuse = std::ranges::all_of(requests, [&](const auto& request) {
    const auto& [a, b, c, d] = request.coefficients;
    return same(a, c) && same(b, d);
  });
  const auto [p, q, r, s] = requests[0].Shape();
  BudgetAllocator budget(allocator, byte_limit);
  const auto n = MakeAOFrame(molecule, frame.representation).dimension;
  const auto bytes = [&](auto x, auto y) {
    return FittedMOPairPlan<T>(n, x, y, frame.representation).Bytes();
  };
  // The last row must fit with either pair transform or the final scatter.
  const auto keep = std::max(
      {bytes(p, q), bytes(r, s),
       output.IsContiguous() ? 0UZ : ArrayMultiply(output.Size(), sizeof(T))});
  const auto row = ArrayMultiply(
      ArraySizeAdd(ArrayMultiply(p, q), reuse ? 0UZ : ArrayMultiply(r, s)),
      sizeof(T));
  const auto room = budget.AvailableBytes();
  ArrayRequire(keep <= room && row <= room - keep, ArrayErrorCode::kWorkspace);
  const auto tile = std::min({rank, 64UZ, (room - keep) / row});
  auto left = GtoAllocate<T>(budget.GetAllocator(),
                             ArrayProduct(std::array{tile, p, q}));
  auto right = GtoAllocate<T>(budget.GetAllocator(),
                              reuse ? 0 : ArrayProduct(std::array{tile, r, s}));
  for (std::size_t first = 0; first < rank;) {
    const auto count = std::min(tile, rank - first);
    const NDArray<T, 3> l(left.Span(), {count, p, q}),
        u(reuse ? left.Span() : right.Span(), {count, r, s});
    for (std::size_t spin = 0; spin < spins; ++spin) {
      const auto& [a, b, c, d] = requests[spin].coefficients;
      const T beta = spin == 0 ? T{} : T{1};
      AO2MOFactorsInto(molecule, a, b, l, budget.GetAllocator(),
                       budget.AvailableBytes(), execution, beta, first);
      if (!reuse) {
        AO2MOFactorsInto(molecule, c, d, u, budget.GetAllocator(),
                         budget.AvailableBytes(), execution, beta, first);
      }
    }
    ContractFittedPairsInto(l.AsConst(), u.AsConst(), output, budget, execution,
                            T{1}, first ? T{1} : T{});
    first += count;
  }
}

template <AO2MOScalar T>
void AO2MOFittedInto(MoleView molecule, const AO2MORequest<T, T, T, T>& request,
                     NDArray<T, 4> output, Allocator allocator,
                     std::size_t byte_limit,
                     EinsumExecutionPolicy execution = {}) {
  AO2MOFittedInto(molecule, std::array{request}, output, allocator, byte_limit,
                  execution);
}

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_FITTING_HPP
