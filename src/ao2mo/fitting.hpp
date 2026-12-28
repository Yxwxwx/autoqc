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
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"
#include "wick/program.hpp"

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
      auto row = 0UZ;
      const auto first = offset(rank);
      if (context.TryGatherOwnedPreparedPanels<T>(
              owners.Value().Span(), layout.Value().Span(),
              [&]() -> std::optional<Panel> {
                if (row == rows) {
                  return std::nullopt;
                }
                return Panel{values.subspan(row++ * stride, offset(ranks)),
                             first, offset(rank + 1) - first};
              })) {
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
  BudgetAllocator budget(allocator, byte_limit);
  Buffer<T> promoted;
  const auto source = [&]() -> NDArray<const T, 3> {
    if constexpr (std::same_as<T, std::complex<double>>) {
      if (frame.representation == AoRepresentation::kSpinor) {
        return factors->Spinor().SliceAxis(0, panel);
      }
    }
    ArrayRequire(factors->frame == native, ArrayErrorCode::kLayout);
    const auto tile = factors->Real().SliceAxis(0, panel);
    if constexpr (std::same_as<T, double>) {
      return tile;
    } else {
      promoted = GtoAllocate<T>(budget.GetAllocator(), tile.Size());
      NDArray<T, 3> converted(promoted.Span(), {count, n, n});
      CopyInto(tile, converted);
      return converted.AsConst();
    }
  }();
  if (!output.Size()) {
    return;
  }
  auto bra = GtoAllocate<T>(budget.GetAllocator(),
                            ArrayMultiply(n, output.shape()[1]));
  auto ket = GtoAllocate<T>(budget.GetAllocator(),
                            ArrayMultiply(n, output.shape()[2]));
  const NDArray<T, 2> a(bra.Span(), {n, output.shape()[1]}),
      b(ket.Span(), {n, output.shape()[2]});
  const auto pack = [&](std::size_t first_row) {
    const auto component = [&](AO2MOSelection<T> selection, NDArray<T, 2> out) {
      selection.frame = native;
      selection.coefficients = selection.coefficients.SliceAxis(
          0, NDArraySlice::Range(first_row, first_row + n));
      selection.PackInto(out);
    };
    component(left, a);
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
  const bool split = count >= 4 && execution.max_threads > 1 &&
                     (execution.threading == EinsumThreading::kAuto ||
                      execution.threading == EinsumThreading::kBatch) &&
                     blas.concurrent_calls == BlasSupport::kSupported &&
                     blas.SupportsThreads(1);
  const auto slab = [&](auto array, std::size_t i) {
    return split ? array.SliceAxis(0, NDArraySlice::Range(i, i + 1)) : array;
  };
  pack(0);
  const auto in = slab(source, 0);
  const auto out = slab(output, 0);
  const typename WickFactorAO2MO<T>::Inputs inputs{
      in.AsDynamic(), a.AsDynamic().AsConst(), b.AsDynamic().AsConst()};
  const WickFactorAO2MO<T> plan(
      budget.GetAllocator(), inputs, out.AsDynamic(), budget.AvailableBytes(),
      split ? EinsumExecutionPolicy{1, EinsumThreading::kSerial, blas}
            : execution);
  const auto team = WickComputeOuterWorkers(
      split ? count : 1, split ? execution.max_threads : 1, 0,
      plan.WorkspaceBytes(), budget.AvailableBytes());
  auto scratch = GtoAllocate<T>(
      budget.GetAllocator(), ArrayMultiply(as<std::size_t>(team.outer_workers),
                                           plan.WorkspaceElements()));
  const auto run = [&](auto src, T alpha, T accumulate) {
    WickParallelForTasks(
        split ? count : 1, team, [&](int lane, int, auto, auto&& next) {
          const auto elements = plan.WorkspaceElements();
          const auto work = scratch.Span().subspan(
              as<std::size_t>(lane) * elements, elements);
          auto binding = inputs;
          while (auto i = next()) {
            const auto l = slab(src, *i);
            const auto u = slab(output, *i);
            binding[0] = l.AsDynamic();
            plan.Execute(binding, u.AsDynamic(), work, alpha, accumulate);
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
  return context && context->Size() > 1
             ? limit - context->MaxCount(limit - tile)
             : tile;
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
      return count / ranks * r + std::min(r, count % ranks);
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
  const auto tile = std::min(rank, 64UZ);
  BudgetAllocator budget(allocator, byte_limit);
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
