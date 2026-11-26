#ifndef AUTOQC_AO2MO_GTO_HPP
#define AUTOQC_AO2MO_GTO_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/distributed.hpp"
#include "ao2mo/factors.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "mol/df.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole_builder.hpp"
#include "utils/blas.hpp"
#include "utils/ga.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/resources.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"

namespace autoqc {

// Caller separately admits the prepared GtoPlan/Engine and output panel.
inline std::size_t AO2MOGtoPanelElements(const GtoPlan& plan,
                                         MoleView molecule) {
  const auto& request = plan.Request();
  ArrayRequire(plan.Rank() == 4 && plan.Shape().size() == 4 &&
                   (request.backend == GtoBackend::kLibcint ||
                    request.backend == GtoBackend::kMd),
               ArrayErrorCode::kBackend);
  const auto offsets =
      molecule.layout.ao_loc[static_cast<std::size_t>(request.representation)];
  ArrayRequire(!offsets.empty(), ArrayErrorCode::kLayout);
  std::size_t largest = 0;
  for (std::size_t i = 1; i < offsets.size(); ++i) {
    largest = std::max(largest, offsets[i] - offsets[i - 1]);
  }
  return ArrayMultiply(
      ArrayProduct(std::array{largest, largest, largest, largest}),
      request.components);
}

// Scalar real Coulomb -> selected scalar MOs (spins=1) or explicit alpha/beta
// components (spins=2). The remaining AO pair is symmetric, without
// conjugation. Plan and immutable Mole storage must outlive this workspace. One
// binding per concurrent call; synchronous sinks must neither retain nor alias
// its panels.
template <AO2MOScalar T, std::size_t spins = 1>
  requires(spins == 1 || spins == 2)
class AO2MOGtoHalfWorkspace {
 public:
  using Selections = std::array<AO2MOSelection<T>, spins>;
  // Cache whole ket shell pairs so the same GTO values can serve other MO
  // selections without depending on their panel width or visit order.
  class ShellCache {
   public:
    ShellCache(const AO2MOGtoHalfWorkspace& source, Allocator allocator,
               std::size_t bytes)
        : key_(source.plan_.Key()), state_(source.molecule_.state_hash) {
      const auto loc = source.molecule_.layout.ao_loc[1];
      for (std::size_t i = 1; i < loc.size(); ++i) {
        bra_ = ArraySizeAdd(bra_, ArrayMultiply(loc[i] - loc[i - 1], loc[i]));
      }
      const auto pairs = PairCount(loc.size() - 1, PairKind::kSymmetric);
      const auto metadata = ArrayMultiply(pairs, sizeof(std::size_t));
      if (!bra_ || bytes < metadata ||
          (bytes - metadata) / sizeof(double) < bra_) {
        return;
      }
      const auto count =
          std::min(bra_, (bytes - metadata) / sizeof(double) / bra_);
      auto offsets = Buffer<std::size_t>::CreateForOverwrite(allocator, pairs);
      auto values = Buffer<double>::CreateForOverwrite(allocator, count * bra_);
      if (offsets && values) {
        offsets_ = std::move(offsets).Value();
        values_ = std::move(values).Value();
        std::ranges::fill(offsets_.Span(), kMissing);
      }
    }

   private:
    friend class AO2MOGtoHalfWorkspace;
    static constexpr std::size_t kMissing =
        std::numeric_limits<std::size_t>::max();
    BasisDigest key_, state_;
    Buffer<std::size_t> offsets_;
    Buffer<double> values_;
    std::size_t bra_ = 0, used_ = 0;
  };
  struct Layout {
    TensorMemoryPlan<T, 5> values;
    TensorMemoryPlan<double, 3> integrals;
    TensorMemoryPlan<std::size_t, 2> indices;
    std::size_t n = 0, p = 0, q = 0, largest = 0, columns = 0, tile = 0;
    std::size_t engine_bytes = 0, external_bytes = 0;
    bool unbounded_external = false;
    std::size_t Bytes() const {
      return ArraySizeAdd(
          sizeof(AO2MOGtoHalfWorkspace),
          ArraySizeAdd(
              engine_bytes,
              ArraySizeAdd(values.Bytes(),
                           ArraySizeAdd(integrals.Bytes(), indices.Bytes()))));
    }
  };
  static std::size_t ExternalPayloadBytes(const GtoPlan& plan) {
    const auto external = plan.ExternalMemory();
    return ArraySizeAdd(external.packing_payload_bytes,
                        external.batch_payload_bytes);
  }
  static Layout Query(const GtoPlan& plan, MoleView molecule,
                      const Selections& left, const Selections& right,
                      std::size_t columns = 32, std::size_t tile = 64,
                      bool symmetric_bra = false) {
    const auto& source = plan.Request();
    ArrayRequire((source.backend == GtoBackend::kLibcint ||
                  source.backend == GtoBackend::kMd) &&
                     source.op == GtoOperator::kCoulomb &&
                     source.representation == AoRepresentation::kSpherical &&
                     source.components == 1 && source.derivative_order == 0 &&
                     source.precision == GtoPrecision::kBinary64 &&
                     source.schwarz_cutoff == 0,
                 ArrayErrorCode::kBackend);
    ArrayRequire(columns > 0 && tile > 0, ArrayErrorCode::kBounds);
    const auto frame = MakeAOFrame(molecule, AoRepresentation::kSpherical);
    const auto n = frame.dimension, p = left[0].columns.size(),
               q = right[0].columns.size();
    if (symmetric_bra) {
      ArrayRequire(std::same_as<T, double>, ArrayErrorCode::kLayout);
      for (std::size_t spin = 0; spin < spins; ++spin) {
        const auto& a = left[spin];
        const auto& b = right[spin];
        ArrayRequire(a.frame == b.frame && a.version == b.version &&
                         a.channel == b.channel &&
                         a.coefficients.data() == b.coefficients.data() &&
                         std::ranges::equal(a.coefficients.shape(),
                                            b.coefficients.shape()) &&
                         std::ranges::equal(a.coefficients.strides(),
                                            b.coefficients.strides()) &&
                         std::ranges::equal(a.columns, b.columns),
                     ArrayErrorCode::kLayout);
      }
    }
    ArrayRequire(
        plan.Shape().size() == 4 &&
            std::ranges::all_of(plan.Shape(),
                                [n](auto extent) { return extent == n; }),
        ArrayErrorCode::kShape);
    for (std::size_t spin = 0; spin < spins; ++spin) {
      for (const auto* selection : {&left[spin], &right[spin]}) {
        selection->Validate(frame);
        for (std::size_t i = 0; i < n; ++i) {
          for (const auto column : selection->columns) {
            const auto value = selection->coefficients.Read(
                selection->coefficients.Offset(std::array{i, column}));
            ArrayRequire(std::isfinite(std::real(value)) &&
                             std::isfinite(std::imag(value)),
                         ArrayErrorCode::kNumeric);
          }
        }
      }
      ArrayRequire(
          left[spin].columns.size() == p && right[spin].columns.size() == q,
          ArrayErrorCode::kShape);
    }
    const auto loc = molecule.layout.ao_loc[1];
    ArrayRequire(!loc.empty() && loc.front() == 0 && loc.back() == n,
                 ArrayErrorCode::kLayout);
    Layout memory;
    memory.n = n;
    memory.p = p;
    memory.q = q;
    memory.tile = tile;
    memory.engine_bytes = plan.Memory().Bytes();
    memory.external_bytes = ExternalPayloadBytes(plan);
    memory.unbounded_external = plan.ExternalMemory().unbounded_internal;
    std::size_t shell_batch = 1;
    for (std::size_t s = 1; s < loc.size(); ++s) {
      ArrayRequire(loc[s] >= loc[s - 1], ArrayErrorCode::kLayout);
      const auto width = loc[s] - loc[s - 1];
      shell_batch =
          std::max({shell_batch, PairCount(width, PairKind::kSymmetric),
                    ArrayMultiply(memory.largest, width)});
      memory.largest = std::max(memory.largest, width);
    }
    const auto requested_columns = columns;
    // Transform flushes at every ket shell pair; a larger batch cannot occur.
    columns = std::min(columns, shell_batch);
    memory.columns = columns;
    (void)PairCount(n, PairKind::kSymmetric);
    const auto shell_pairs = PairCount(loc.size() - 1, PairKind::kSymmetric);
    const auto tiles = p / tile + (p % tile != 0);
    const auto pc = std::min(tile, p), qc = std::min(tile, q);
    const auto largest = memory.largest;
    const auto shell_elements = ArrayMultiply(largest, largest);
    (void)ArrayProduct(std::array{shell_pairs, shell_pairs, tiles,
                                  shell_elements / columns + 1});
    const auto blas_limit =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    for (const auto dimension :
         {n, p, q, tile, requested_columns, ArrayMultiply(n, spins),
          ArrayMultiply(pc, spins), ArrayMultiply(n, columns),
          ArrayMultiply(largest, columns), ArrayMultiply(columns, pc)}) {
      ArrayRequire(dimension <= blas_limit, ArrayErrorCode::kOverflow);
    }
    memory.values.Add(std::array{tiles, n, spins, pc});
    memory.values.Add(std::array{spins, n, q});
    memory.values.Add(std::array{n, columns, spins, pc});
    memory.values.Add(std::array{spins == 1 ? 0UZ : columns, pc, spins, n});
    memory.values.Add(std::array{columns, pc, qc});
    memory.integrals.Add(std::array{largest, largest, largest, largest});
    memory.integrals.Add(std::array{n, largest, columns});
    memory.integrals.Add(std::array{n, largest, columns});
    memory.indices.Add(std::array{columns});
    memory.indices.Add(std::array{columns});
    for (const auto elements :
         {memory.values.elements, memory.integrals.elements,
          memory.indices.elements}) {
      ArrayRequire(elements <= static_cast<std::size_t>(
                                   std::numeric_limits<std::ptrdiff_t>::max()),
                   ArrayErrorCode::kOverflow);
    }
    (void)memory.Bytes();
    return memory;
  }

  template <class Plan>
    requires(std::same_as<std::remove_cvref_t<Plan>, GtoPlan> &&
             std::is_lvalue_reference_v<Plan &&>)
  AO2MOGtoHalfWorkspace(Plan&& plan, MoleView molecule, const Selections& left,
                        const Selections& right, Allocator allocator,
                        std::size_t byte_limit, std::size_t columns = 32,
                        std::size_t tile = 64,
                        EinsumExecutionPolicy execution = {},
                        bool symmetric_bra = false)
      : memory_(
            Query(plan, molecule, left, right, columns, tile, symmetric_bra)),
        plan_(plan),
        molecule_(molecule),
        execution_(execution),
        symmetric_bra_(symmetric_bra) {
    ValidateExecution();
    ArrayRequire(ArraySizeAdd(Bytes(), memory_.external_bytes) <=
                     std::min(byte_limit, MoleMemoryBytes(molecule.max_memory)),
                 ArrayErrorCode::kWorkspace);
    const std::array inputs{molecule_};
    engine_.emplace(plan_, inputs, allocator);
    values_ = GtoAllocate<T>(allocator, memory_.values.elements);
    integrals_ = GtoAllocate<double>(allocator, memory_.integrals.elements);
    indices_ = GtoAllocate<std::size_t>(allocator, memory_.indices.elements);
    const auto [n, p, q] = Shape();
    const auto pc = std::min(tile, p);
    auto c1 = Values(0), c2 = Values(1);
    for (std::size_t begin = 0; begin < p; begin += tile) {
      const auto pb = std::min(tile, p - begin);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t spin = 0; spin < spins; ++spin) {
          for (std::size_t j = 0; j < pb; ++j) {
            const auto& selection = left[spin];
            c1[(begin / tile) * n * spins * pc + (i * spins + spin) * pb + j] =
                ArrayConjugate(
                    selection.coefficients.Read(selection.coefficients.Offset(
                        std::array{i, selection.columns[begin + j]})));
          }
        }
      }
    }
    for (std::size_t spin = 0; spin < spins; ++spin) {
      const auto& selection = right[spin];
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < q; ++j) {
          c2[(spin * n + i) * q + j] =
              selection.coefficients.Read(selection.coefficients.Offset(
                  std::array{i, selection.columns[j]}));
        }
      }
    }
  }
  std::array<std::size_t, 3> Shape() const {
    return {memory_.n, memory_.p, memory_.q};
  }
  const BasisDigest& SourceKey() const& {
    return plan_.Key();
  }
  const BasisDigest& SourceKey() const&& = delete;
  std::size_t Bytes() const {
    return memory_.Bytes();
  }
  // Bra rows use p*q_extent+q, or PairIndex(p,q) with p>=q when prepared
  // for identical real selections. Columns are canonical remaining AO pairs.
  std::size_t ReadInto(std::size_t first, NDArray<T, 2> output,
                       ShellCache* cache = nullptr) {
    ValidateExecution();
    const auto pairs = PairCount(memory_.n, PairKind::kSymmetric);
    const auto rows = symmetric_bra_
                          ? PairCount(memory_.p, PairKind::kSymmetric)
                          : ArrayMultiply(memory_.p, memory_.q);
    ArrayRequire(output.shape()[0] == rows, ArrayErrorCode::kShape);
    ArrayRequire(first <= pairs && output.shape()[1] <= pairs - first,
                 ArrayErrorCode::kBounds);
    ArrayCheckOutput(output);
    ArrayCheckScratch(values_.Span(), output);
    ArrayCheckScratch(integrals_.Span(), output);
    ArrayCheckScratch(indices_.Span(), output);
    CheckGtoMoleculeOutput(molecule_, output);
    if (cache) {
      ArrayRequire(
          cache->key_ == plan_.Key() && cache->state_ == molecule_.state_hash,
          ArrayErrorCode::kLayout);
      ArrayCheckScratch(std::span(cache, 1), output);
      ArrayCheckScratch(cache->offsets_.Span(), output);
      ArrayCheckScratch(cache->values_.Span(), output);
    }
    return Execute(
        first, output.shape()[1],
        [&](std::size_t, std::span<const std::size_t> indices, std::size_t p,
            std::size_t q, NDArray<const T, 3> block) {
          for (std::size_t b = 0; b < indices.size(); ++b) {
            for (std::size_t i = 0; i < block.shape()[1]; ++i) {
              const auto pi = p + i;
              const auto base = symmetric_bra_
                                    ? PairCount(pi, PairKind::kSymmetric)
                                    : pi * memory_.q;
              const auto width =
                  symmetric_bra_
                      ? std::min(block.shape()[2], q <= pi ? pi - q + 1 : 0UZ)
                      : block.shape()[2];
              for (std::size_t j = 0; j < width; ++j) {
                output.At({base + q + j, indices[b] - first}) =
                    block.At({b, i, j});
              }
            }
          }
        },
        cache);
  }
  // Includes binding scratch, not the borrowed plan, source/C/output payloads
  // or third-party optimizer/BLAS allocations. Sinks admit their own storage.
  template <class Write>
  std::size_t Execute(Write&& write) {
    return Execute(0, PairCount(memory_.n, PairKind::kSymmetric),
                   std::forward<Write>(write));
  }
  template <class Write>
  std::size_t Execute(std::size_t first, std::size_t count, Write&& write) {
    return Execute(first, count, write, nullptr);
  }

  // Real AO Coulomb representatives for one producer's ket interval.
  // Output order is [ket pair in the interval, all bra AO pairs].
  std::size_t ReadCoulombPairsInto(std::size_t first, NDArray<double, 2> out) {
    ValidateExecution();
    const auto pairs = PairCount(memory_.n, PairKind::kSymmetric);
    const auto count = out.shape()[0];
    ArrayRequire(out.shape()[1] == pairs && !out.IsConjugated(),
                 ArrayErrorCode::kLayout);
    ArrayRequire(first <= pairs && count <= pairs - first,
                 ArrayErrorCode::kBounds);
    ArrayCheckOutput(out);
    ArrayCheckScratch(values_.Span(), out);
    ArrayCheckScratch(integrals_.Span(), out);
    ArrayCheckScratch(indices_.Span(), out);
    CheckGtoMoleculeOutput(molecule_, out);
    if (!count) {
      return 0;
    }
    const auto loc = molecule_.layout.ao_loc[1];
    auto raw = memory_.integrals.Bind(integrals_.Span(), 0);
    return VisitKetBatches(
        first, count,
        [&](std::size_t ks, std::size_t ls, auto positions, auto indices) {
          const auto nk = loc[ks + 1] - loc[ks], nl = loc[ls + 1] - loc[ls];
          std::size_t calls = 0;
          for (std::size_t is = 0; is + 1 < loc.size(); ++is) {
            const auto ni = loc[is + 1] - loc[is];
            for (std::size_t js = 0; js <= is; ++js) {
              const auto nj = loc[js + 1] - loc[js];
              ReadShell({is, js, ks, ls}, {ni, nj, nk, nl}, raw);
              ++calls;
              for (std::size_t i = 0; i < ni; ++i) {
                const auto base =
                    PairCount(loc[is] + i, PairKind::kSymmetric) + loc[js];
                for (std::size_t j = 0; j < (is == js ? i + 1 : nj); ++j) {
                  for (std::size_t b = 0; b < indices.size(); ++b) {
                    out.At({indices[b] - first, base + j}) =
                        raw[(i * nj + j) * nk * nl + positions[b]];
                  }
                }
              }
            }
          }
          return calls;
        });
  }

 private:
  template <class Write>
  std::size_t Execute(std::size_t first, std::size_t count, Write&& write,
                      ShellCache* cache) {
    ValidateExecution();
    const auto pairs = PairCount(memory_.n, PairKind::kSymmetric);
    ArrayRequire(first <= pairs && count <= pairs - first,
                 ArrayErrorCode::kBounds);
    if (count == 0 || memory_.p == 0 || memory_.q == 0) {
      return 0;
    }
    return VisitKetBatches(
        first, count, [&](auto ks, auto ls, auto offsets, auto indices) {
          return Transform(ks, ls, offsets, indices, write, cache);
        });
  }

  template <class Visit>
  std::size_t VisitKetBatches(std::size_t first, std::size_t count,
                              Visit&& visit) {
    const auto loc = molecule_.layout.ao_loc[1];
    const auto shells = loc.size() - 1;
    auto positions = memory_.indices.Bind(indices_.Span(), 0);
    auto indices = memory_.indices.Bind(indices_.Span(), 1);
    std::size_t calls = 0;
    for (std::size_t ks = 0; ks < shells; ++ks) {
      if (PairCount(loc[ks + 1], PairKind::kSymmetric) <= first ||
          PairCount(loc[ks], PairKind::kSymmetric) >= first + count) {
        continue;
      }
      for (std::size_t ls = 0; ls <= ks; ++ls) {
        std::size_t used = 0;
        const auto flush = [&] {
          calls +=
              visit(ks, ls, std::span<const std::size_t>(positions).first(used),
                    std::span<const std::size_t>(indices).first(used));
          used = 0;
        };
        const auto nk = loc[ks + 1] - loc[ks], nl = loc[ls + 1] - loc[ls];
        for (std::size_t x = 0; x < nk; ++x) {
          for (std::size_t y = 0; y < (ks == ls ? x + 1 : nl); ++y) {
            const auto pair =
                PairIndex(loc[ks] + x, loc[ls] + y, PairKind::kSymmetric);
            if (pair < first || pair - first >= count) {
              continue;
            }
            positions[used] = x * nl + y;
            indices[used++] = pair;
            if (used == memory_.columns) {
              flush();
            }
          }
        }
        if (used != 0) {
          flush();
        }
      }
    }
    return calls;
  }

  void ValidateExecution() const {
    ArrayRequire(execution_.max_threads > 0, ArrayErrorCode::kThread);
    ArrayRequire(execution_.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution_.blas),
                 ArrayErrorCode::kBackend);
  }
  std::span<T> Values(std::size_t slot) {
    return memory_.values.Bind(values_.Span(), slot);
  }
  void ReadShell(const std::array<std::size_t, 4>& shells,
                 const std::array<std::size_t, 4>& shape,
                 std::span<double> raw) {
    const auto [is, js, ks, ls] = shells;
    std::array<std::ptrdiff_t, 4> strides{};
    ContiguousStrides(shape, strides, ArrayOrder::kRowMajor);
    const std::array tasks{GtoTask{
        {GtoShell{0, is}, GtoShell{0, js}, GtoShell{0, ks}, GtoShell{0, ls}}}};
    const std::array blocks{NDArray<double>(raw, shape, strides)};
    engine_->ComputeTasksInto(std::span<const MoleView>(&molecule_, 1), tasks,
                              std::span<const NDArray<double>>(blocks));
  }
  template <class Write>
  std::size_t Transform(std::size_t ks, std::size_t ls,
                        std::span<const std::size_t> positions,
                        std::span<const std::size_t> indices, Write& write,
                        ShellCache* cache) {
    const auto loc = molecule_.layout.ao_loc[1];
    const auto shells = loc.size() - 1;
    const auto [n, p, q] = Shape();
    const auto tile = memory_.tile, pc = std::min(tile, p),
               count = indices.size();
    const auto nk = loc[ks + 1] - loc[ks], nl = loc[ls + 1] - loc[ls];
    const auto c1 = Values(0), c2 = Values(1), quarter = Values(2),
               packed = Values(3), half = Values(4);
    const auto raw = memory_.integrals.Bind(integrals_.Span(), 0);
    const auto pack = memory_.integrals.Bind(integrals_.Span(), 1);
    const auto mirror = memory_.integrals.Bind(integrals_.Span(), 2);
    std::span<double> cached;
    std::size_t* offset = nullptr;
    bool cached_ready = false;
    if (cache && cache->offsets_.Size()) {
      offset = &cache->offsets_.Span()[PairIndex(ks, ls, PairKind::kSymmetric)];
      cached_ready = *offset != ShellCache::kMissing;
      const auto start = cached_ready ? *offset : cache->used_;
      const auto elements = ArrayProduct(std::array{cache->bra_, nk, nl});
      if (elements <= cache->values_.Size() - start) {
        cached = cache->values_.Span().subspan(start, elements);
      }
    }
    std::size_t calls = 0;
    for (std::size_t begin = 0; begin < p; begin += tile) {
      const auto pb = std::min(tile, p - begin), width = spins * pb;
      std::fill_n(quarter.data(), n * count * width, T{});
      auto cached_shells = cached;
      // Gather a shell prefix before GEMM; the mirror is a plain transpose.
      for (std::size_t is = 0; is < shells; ++is) {
        const auto ni = loc[is + 1] - loc[is], prefix = loc[is];
        for (std::size_t js = 0; js <= is; ++js) {
          const auto nj = loc[js + 1] - loc[js];
          auto source = raw;
          if (!cached.empty()) {
            const auto elements = ni * nj * nk * nl;
            source = cached_shells.first(elements);
            cached_shells = cached_shells.subspan(elements);
          }
          if (!cached_ready) {
            ReadShell({is, js, ks, ls}, {ni, nj, nk, nl}, source);
            ++calls;
          }
          for (std::size_t j = 0; j < nj; ++j) {
            for (std::size_t b = 0; b < count; ++b) {
              for (std::size_t i = 0; i < ni; ++i) {
                const auto value =
                    source[(i * nj + j) * nk * nl + positions[b]];
                pack[((loc[js] + j) * count + b) * ni + i] = value;
                if (js < is) {
                  mirror[(i * count + b) * prefix + loc[js] + j] = value;
                }
              }
            }
          }
        }
        const auto coefficient_origin = (begin / tile) * n * spins * pc;
        const NDArray<const double, 2> a(pack, {loc[is + 1] * count, ni});
        const NDArray<const T, 2> c(c1, {ni, width},
                                    {static_cast<std::ptrdiff_t>(width), 1},
                                    coefficient_origin + loc[is] * width);
        const NDArray<T, 2> out(quarter, {loc[is + 1] * count, width});
        MatmulInto(execution_, a, c, out, {}, T{1}, T{1});
        if (prefix != 0) {
          const NDArray<const double, 2> ma(mirror, {ni * count, prefix});
          const NDArray<const T, 2> mc(c1, {prefix, width},
                                       {static_cast<std::ptrdiff_t>(width), 1},
                                       coefficient_origin);
          const NDArray<T, 2> mo(quarter, {ni * count, width},
                                 {static_cast<std::ptrdiff_t>(width), 1},
                                 prefix * count * width);
          MatmulInto(execution_, ma, mc, mo, {}, T{1}, T{1});
        }
      }
      if (!cached.empty() && !cached_ready) {
        *offset = cache->used_;
        cache->used_ += cached.size();
        cached_ready = true;
      }
      if constexpr (spins == 2) {
        for (std::size_t b = 0; b < count; ++b) {
          for (std::size_t i = 0; i < pb; ++i) {
            for (std::size_t spin = 0; spin < spins; ++spin) {
              for (std::size_t j = 0; j < n; ++j) {
                packed[(b * pb + i) * spins * n + spin * n + j] =
                    quarter[(j * count + b) * spins * pb + spin * pb + i];
              }
            }
          }
        }
      }
      // Q[j,b,p] is already a transposed (b*p)-by-j matrix for one component.
      const auto a = spins == 1
                         ? NDArray<const T, 2>(quarter, {n, count * pb})
                               .TransposeView({1, 0})
                         : NDArray<const T, 2>(packed, {count * pb, spins * n});
      for (std::size_t begin_q = 0; begin_q < q; begin_q += tile) {
        const auto qb = std::min(tile, q - begin_q);
        const NDArray<const T, 2> c(
            c2, {spins * n, qb}, {static_cast<std::ptrdiff_t>(q), 1}, begin_q);
        const NDArray<T, 2> out(half, {count * pb, qb});
        MatmulInto(execution_, a, c, out);
        write(ks, indices, begin, begin_q,
              NDArray<const T, 3>(half, {count, pb, qb}));
      }
    }
    return calls;
  }
  Layout memory_;
  const GtoPlan& plan_;
  MoleView molecule_;
  EinsumExecutionPolicy execution_;
  bool symmetric_bra_;
  std::optional<GtoEngine> engine_;
  Buffer<T> values_;
  Buffer<double> integrals_;
  Buffer<std::size_t> indices_;
};

// Reads (mu,nu | kappa,lambda) for a fixed ordered ket AO pair. Each
// intersected shell quartet is evaluated in caller scratch; no full AO-pair row
// is stored. Engine must bind this plan and molecule. Returns submitted shell
// quartets; backend screening and cache-size probes are not execution counters.
// shortcut: boundary panels may recompute shell quartets; replace
// with prepared shell-aligned batching when source timing dominates the
// end-to-end workload.
template <AO2MOScalar A, AO2MOScalar T>
std::size_t ReadAO2MOGtoPanelInto(const GtoPlan& plan, GtoEngine& engine,
                                  MoleView molecule, std::size_t ket_pair,
                                  std::size_t mu_begin, std::size_t nu_begin,
                                  NDArray<T, 2> output, std::span<A> scratch,
                                  std::size_t component = 0) {
  static_assert(std::is_convertible_v<A, T>);
  const auto required = AO2MOGtoPanelElements(plan, molecule);
  const auto& request = plan.Request();
  ArrayRequire((request.representation == AoRepresentation::kSpinor) ==
                   (!std::same_as<A, double>),
               ArrayErrorCode::kLayout);
  const auto offsets =
      molecule.layout.ao_loc[static_cast<std::size_t>(request.representation)];
  const auto n = offsets.back();
  ArrayRequire(component < request.components &&
                   ket_pair < ArrayMultiply(n, n) && mu_begin <= n &&
                   nu_begin <= n && output.shape()[0] <= n - mu_begin &&
                   output.shape()[1] <= n - nu_begin && !output.IsConjugated(),
               ArrayErrorCode::kBounds);
  ArrayRequire(scratch.size() >= required, ArrayErrorCode::kWorkspace);
  ArrayCheckOutput(output);
  ArrayCheckScratch(scratch, output);
  CheckGtoMoleculeOutput(molecule, output);
  CheckGtoMoleculeOutput(molecule, NDArray<A, 1>(scratch, {scratch.size()}));
  if (output.Size() == 0) {
    return 0;
  }
  const auto shell_of = [&](std::size_t ao) {
    return static_cast<std::size_t>(
        std::upper_bound(offsets.begin(), offsets.end(), ao) - offsets.begin() -
        1);
  };
  const auto k = ket_pair / n, l = ket_pair % n;
  const auto ks = shell_of(k), ls = shell_of(l);
  const auto mu_end = mu_begin + output.shape()[0];
  const auto nu_end = nu_begin + output.shape()[1];
  const std::array inputs{molecule};
  std::size_t calls = 0;
  for (std::size_t is = shell_of(mu_begin); offsets[is] < mu_end; ++is) {
    for (std::size_t js = shell_of(nu_begin); offsets[js] < nu_end; ++js) {
      const std::array tasks{GtoTask{{GtoShell{0, is}, GtoShell{0, js},
                                      GtoShell{0, ks}, GtoShell{0, ls}}}};
      const std::array<std::size_t, 4> dims{
          offsets[is + 1] - offsets[is], offsets[js + 1] - offsets[js],
          offsets[ks + 1] - offsets[ks], offsets[ls + 1] - offsets[ls]};
      std::array<std::size_t, 5> shape{};
      const std::size_t rank = request.components == 1 ? 4 : 5;
      shape[0] = request.components;
      std::copy(dims.begin(), dims.end(), shape.begin() + rank - 4);
      std::array<std::ptrdiff_t, 5> strides{};
      ContiguousStrides(std::span(shape).first(rank),
                        std::span(strides).first(rank), ArrayOrder::kRowMajor);
      const std::array blocks{NDArray<A>(scratch, std::span(shape).first(rank),
                                         std::span(strides).first(rank))};
      engine.ComputeTasksInto(inputs, tasks,
                              std::span<const NDArray<A>>(blocks));
      ++calls;
      for (std::size_t i = std::max(mu_begin, offsets[is]);
           i < std::min(mu_end, offsets[is + 1]); ++i) {
        for (std::size_t j = std::max(nu_begin, offsets[js]);
             j < std::min(nu_end, offsets[js + 1]); ++j) {
          const auto index =
              (((component * dims[0] + i - offsets[is]) * dims[1] + j -
                offsets[js]) *
                   dims[2] +
               k - offsets[ks]) *
                  dims[3] +
              l - offsets[ls];
          output.At({i - mu_begin, j - nu_begin}) = scratch[index];
        }
      }
    }
  }
  return calls;
}

// Explicit resident selected-MO strategy: stores [P,selected MO pair], never
// the AO three-center tensor. Insufficient budget rejects preparation; it does
// not silently change the fitting approximation or spill to disk.
template <AO2MOScalar T,
          AoRepresentation representation = AoRepresentation::kSpherical>
class AO2MODFResidentWorkspace {
 public:
  template <AO2MOScalar L, AO2MOScalar R>
  AO2MODFResidentWorkspace(MoleView primary, MoleView auxiliary,
                           const AO2MOSelection<L>& left,
                           const AO2MOSelection<R>& right,
                           AO2MODataVersion decomposition, Allocator allocator,
                           std::size_t byte_limit, WhiteningOptions options,
                           std::size_t tile = 32)
      : budget_(allocator, Limit(primary, auxiliary, byte_limit)),
        version_(decomposition),
        columns_(ArrayMultiply(left.columns.size(), right.columns.size())),
        right_columns_(right.columns.size()) {
    const auto frame = MakeAOFrame(primary, representation);
    left.Validate(frame);
    right.Validate(frame);
    ArrayRequire(version_.revision != 0, ArrayErrorCode::kLayout);
    const auto resource = budget_.GetAllocator();
    const auto limit = Limit(primary, auxiliary, byte_limit);
    // A single AO panel is reused across auxiliary functions. Multi-panel
    // row-major traversal would repeatedly replace this one-panel cache.
    source_.emplace(primary, auxiliary, resource, limit,
                    frame.dimension <= tile ? tile : 0);
    external_.emplace(
        std::move(budget_.ReserveBytes(source_->ExternalBytes())).Value());
    auxiliary_ = source_->AuxiliaryFrame().dimension;
    raw_ = Buffer<T>::CreateForOverwrite(resource,
                                         ArrayMultiply(auxiliary_, columns_))
               .Value();
    pair_.emplace(left, right, resource, limit, tile);
    {
      auto metric = Buffer<double>::CreateForOverwrite(
                        resource, ArrayMultiply(auxiliary_, auxiliary_))
                        .Value();
      source_->MetricInto({metric.Span(), {auxiliary_, auxiliary_}});
      metric_.emplace(
          NDArray<const double, 2>(metric.Span(), {auxiliary_, auxiliary_}),
          version_, resource, limit, options, tile);
    }
  }
  std::array<std::size_t, 2> Shape() const {
    return {metric_->Report().rank, columns_};
  }
  AO2MODataVersion Version() const {
    return version_;
  }
  std::size_t ExternalBytes() const {
    return source_->ExternalBytes();
  }
  const WhiteningReport& Report() const {
    return metric_->Report();
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().live_bytes);
  }
  std::size_t PreparationBytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().peak_bytes);
  }
  // Sink receives [retained auxiliary rank, contiguous selected-pair interval].
  // It is synchronous and may not retain the panel. Admit sink storage outside
  // this workspace budget; failures invalidate partially published output.
  template <class Write>
  void Execute(Write&& write, const EinsumExecutionPolicy& execution = {}) {
    pair_->Execute(
        auxiliary_,
        [&](std::size_t q, std::size_t mu, std::size_t nu,
            NDArray<T, 2> panel) { source_->ReadPanelInto(q, mu, nu, panel); },
        [&](std::size_t q, std::size_t i, std::size_t j,
            NDArray<const T, 2> panel) {
          for (std::size_t x = 0; x < panel.shape()[0]; ++x) {
            for (std::size_t y = 0; y < panel.shape()[1]; ++y) {
              raw_.Span()[q * columns_ + (i + x) * right_columns_ + j + y] =
                  panel.At({x, y});
            }
          }
        },
        execution);
    metric_->Execute(
        columns_,
        [&](std::size_t first, NDArray<T, 2> panel) {
          for (std::size_t q = 0; q < auxiliary_; ++q) {
            for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
              panel.At({q, j}) = raw_.Span()[q * columns_ + first + j];
            }
          }
        },
        std::forward<Write>(write), execution);
  }
  void ExecuteInto(NDArray<T, 2> output,
                   const EinsumExecutionPolicy& execution = {}) {
    ArrayRequire(std::ranges::equal(output.shape(), Shape()),
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output);
    Execute(
        [&](std::size_t first, NDArray<const T, 2> panel) {
          for (std::size_t q = 0; q < panel.shape()[0]; ++q) {
            for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
              output.At({q, first + j}) = panel.At({q, j});
            }
          }
        },
        execution);
  }

 private:
  static std::size_t Limit(MoleView primary, MoleView auxiliary,
                           std::size_t bytes) {
    bytes = std::min({bytes, MoleMemoryBytes(primary.max_memory),
                      MoleMemoryBytes(auxiliary.max_memory)});
    ArrayRequire(bytes >= sizeof(AO2MODFResidentWorkspace),
                 ArrayErrorCode::kWorkspace);
    return bytes - sizeof(AO2MODFResidentWorkspace);
  }
  BudgetAllocator<> budget_;
  AO2MODataVersion version_;
  std::size_t columns_, right_columns_, auxiliary_ = 0;
  std::optional<BudgetAllocator<>::Reservation> external_;
  std::optional<GtoDFWorkspace<representation>> source_;
  Buffer<T> raw_;
  std::optional<AO2MOPairWorkspace<T>> pair_;
  std::optional<AO2MOMetricWorkspace<T>> metric_;
};

// Collective preparation/execution; source and coefficients are owned
// snapshots. Borrowed result views expire with this workspace and are
// invalidated by Execute.
template <AO2MOScalar T,
          AoRepresentation representation = AoRepresentation::kSpherical>
class AO2MODFDistributedWorkspace {
 public:
  template <AO2MOScalar L, AO2MOScalar R, class Reserve = std::nullptr_t>
  AO2MODFDistributedWorkspace(ExecutionContext& context, MoleView primary,
                              MoleView auxiliary, const AO2MOSelection<L>& left,
                              const AO2MOSelection<R>& right,
                              AO2MODataVersion decomposition,
                              Allocator allocator, std::size_t byte_limit,
                              WhiteningOptions options, std::size_t tile = 32,
                              std::size_t auxiliary_panel = 8,
                              std::size_t pair_tile = 32,
                              Reserve&& reserve_external = nullptr)
      : budget_(allocator, byte_limit),
        context_(context),
        version_(decomposition) {
    context.Validate([&] {
      options.Validate();
      ArrayRequire(byte_limit <= context.MemoryLimit() &&
                       byte_limit <= MoleMemoryBytes(primary.max_memory) &&
                       byte_limit <= MoleMemoryBytes(auxiliary.max_memory),
                   ArrayErrorCode::kWorkspace);
      ArrayRequire(tile > 0 && auxiliary_panel > 0 && pair_tile > 0,
                   ArrayErrorCode::kBounds);
      auto object = budget_.ReserveBytes(sizeof(*this));
      ArrayRequire(static_cast<bool>(object), ArrayErrorCode::kWorkspace);
      object_.emplace(std::move(object).Value());
      const auto frame = MakeAOFrame(primary, representation);
      left.Validate(frame);
      right.Validate(frame);
      columns_ = ArrayMultiply(left.columns.size(), right.columns.size());
      right_columns_ = right.columns.size();
      panel_width_ = auxiliary_panel;
      row_tile_ = pair_tile;
    });
    const auto request = GeneralAO2MO(left, right, left, right);
    MatchAO2MORequest(context, version_,
                      {left.frame, right.frame, left.frame, right.frame},
                      request);
    context.MatchWords(std::array<std::uint64_t, 9>{
        tile, auxiliary_panel, pair_tile,
        static_cast<std::uint64_t>(options.method),
        std::bit_cast<std::uint64_t>(options.absolute_cutoff),
        std::bit_cast<std::uint64_t>(options.relative_cutoff),
        std::bit_cast<std::uint64_t>(options.negative_absolute),
        std::bit_cast<std::uint64_t>(options.negative_relative),
        std::bit_cast<std::uint64_t>(options.hermitian_relative)});
    const auto resource = budget_.GetAllocator();
    context.Validate([&] {
      source_.emplace(primary, auxiliary, resource, budget_.AvailableBytes(),
                      left.frame.dimension <= tile ? tile : 0,
                      std::forward<Reserve>(reserve_external));
      auto external = budget_.ReserveBytes(source_->ExternalBytes());
      ArrayRequire(static_cast<bool>(external), ArrayErrorCode::kWorkspace);
      external_.emplace(std::move(external).Value());
      auxiliary_ = source_->AuxiliaryFrame().dimension;
      pair_.emplace(left, right, resource, budget_.AvailableBytes(), tile);
    });
    std::array<std::uint64_t, sizeof(BasisDigest)> auxiliary_identity{};
    for (std::size_t i = 0; i < auxiliary_identity.size(); ++i) {
      auxiliary_identity[i] = source_->AuxiliaryFrame().identity[i];
    }
    context.MatchWords(auxiliary_identity);
    context.MatchWords(std::array<std::uint64_t, 1>{auxiliary_});
    {
      Buffer<double> transform;
      WhiteningReport report;
      context.Validate([&] {
        transform = GtoAllocate<double>(resource,
                                        ArrayMultiply(auxiliary_, auxiliary_));
        if (context.Rank() == 0) {
          source_->MetricInto({transform.Span(), {auxiliary_, auxiliary_}});
          const auto live = budget_.Stats().live_bytes;
          AO2MOMetricWorkspace<double> root(
              {transform.Span(), {auxiliary_, auxiliary_}}, version_, resource,
              budget_.AvailableBytes(), options, tile);
          metric_preparation_bytes_ = ArraySizeAdd(
              sizeof(*this), ArraySizeAdd(live, root.PreparationBytes()));
          report = root.Report();
          CopyInto(
              root.Transform(),
              NDArray<double, 2>(transform.Span(), {report.rank, auxiliary_}));
        }
      });
      // One numerical gauge for every owner, including degenerate eigenspaces.
      std::array<std::uint64_t, 2> shape{report.rank,
                                         report.spectrum_available};
      std::array<double, 4> diagnostics{report.threshold, report.smallest,
                                        report.largest,
                                        report.hermitian_defect};
      context.Broadcast(std::span(shape), 0);
      context.Broadcast(std::span(diagnostics), 0);
      report.rank = shape[0];
      report.spectrum_available = shape[1] != 0;
      report.threshold = diagnostics[0];
      report.smallest = diagnostics[1];
      report.largest = diagnostics[2];
      report.hermitian_defect = diagnostics[3];
      context.Broadcast(
          transform.Span().first(ArrayMultiply(report.rank, auxiliary_)), 0);
      context.Validate([&] {
        metric_.emplace(NDArray<const double, 2>(transform.Span(),
                                                 {report.rank, auxiliary_}),
                        report, version_, resource, budget_.AvailableBytes(),
                        tile);
      });
    }
    GlobalArraySpec<2> relay_spec, raw_spec, result_spec;
    context.Validate([&] {
      const auto stripe =
          ArrayMultiply(static_cast<std::size_t>(context.Size()), panel_width_);
      relay_spec = {.shape = {columns_, stripe},
                    .tile_shape = {row_tile_, stripe}};
      raw_spec = {.shape = {auxiliary_, columns_},
                  .tile_shape = {std::max(auxiliary_, 1UZ), row_tile_}};
      result_spec = {
          .shape = {metric_->Report().rank, columns_},
          .tile_shape = {std::max(metric_->Report().rank, 1UZ), row_tile_}};
      const auto elements = ArrayMultiply(columns_, panel_width_);
      auto needed =
          ArrayMultiply(ArraySizeAdd(elements, panel_width_), sizeof(T));
      for (const auto& spec : {relay_spec, raw_spec, result_spec}) {
        needed = ArraySizeAdd(
            needed, GlobalArray<T, 2>::Query(context, spec).TotalBytes());
      }
      ArrayRequire(needed <= budget_.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      panel_ = GtoAllocate<T>(resource, elements);
      transfer_ = GtoAllocate<T>(resource, panel_width_);
    });
    relay_.emplace(context, resource, relay_spec, byte_limit);
    raw_.emplace(context, resource, raw_spec, byte_limit);
    result_.emplace(context, resource, result_spec, byte_limit);
  }
  AO2MODataVersion Version() const {
    return version_;
  }
  std::size_t Bytes() const {
    return sizeof(*this) + budget_.Stats().live_bytes;
  }
  std::size_t ExternalBytes() const {
    return source_->ExternalBytes();
  }
  std::size_t PreparationBytes() const {
    return std::max(metric_preparation_bytes_,
                    sizeof(*this) + budget_.Stats().peak_bytes);
  }
  GlobalArrayView<const T, 2> Result() const {
    ArrayRequire(ready_, ArrayErrorCode::kLayout);
    return result_->Handle();
  }
  AO2MOHalfRelayReport Execute(const EinsumExecutionPolicy& execution = {}) {
    context_.Validate([&] {
      ArrayRequire(execution.max_threads > 0 &&
                       execution.max_threads <= context_.ThreadLimit(),
                   ArrayErrorCode::kThread);
      ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                       BlasCapabilitiesCompatible(execution.blas),
                   ArrayErrorCode::kBackend);
      ArrayRequire(generation_ != std::numeric_limits<std::uint64_t>::max(),
                   ArrayErrorCode::kOverflow);
    });
    const Timer<> total;
    ready_ = false;
    auto report = RelayAO2MOHalfInto(
        context_, relay_->Handle(), auxiliary_,
        NDArray<T, 2>(panel_.Span(), {columns_, panel_width_}),
        transfer_.Span(), ++generation_,
        [&](std::size_t first, NDArray<T, 2> target) {
          pair_->Execute(
              target.shape()[1],
              [&](std::size_t q, std::size_t mu, std::size_t nu,
                  NDArray<T, 2> block) {
                source_->ReadPanelInto(first + q, mu, nu, block);
              },
              [&](std::size_t q, std::size_t p, std::size_t r,
                  NDArray<const T, 2> block) {
                for (std::size_t i = 0; i < block.shape()[0]; ++i) {
                  for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                    target.At({(p + i) * right_columns_ + r + j, q}) =
                        block.At({i, j});
                  }
                }
              },
              execution);
        },
        [&](std::size_t row, std::size_t, std::size_t q,
            NDArray<const T, 2> block) {
          const auto target = raw_->Handle().WriteLocalTile(row / row_tile_);
          for (std::size_t i = 0; i < block.shape()[0]; ++i) {
            for (std::size_t j = 0; j < block.shape()[1]; ++j) {
              target.View().At({q + j, i}) = block.At({i, j});
            }
          }
        });
    ApplyAO2MOMetricInto(context_, *metric_, version_, raw_->Handle().AsConst(),
                         result_->Handle(), execution);
    report.wall_seconds = total.Elapsed().wall;
    ready_ = true;
    return report;
  }

 private:
  BudgetAllocator<> budget_;
  ExecutionContext& context_;
  AO2MODataVersion version_;
  std::optional<BudgetAllocator<>::Reservation> object_, external_;
  std::optional<GtoDFWorkspace<representation>> source_;
  std::optional<AO2MOPairWorkspace<T>> pair_;
  std::optional<AO2MOMetricWorkspace<T>> metric_;
  Buffer<T> panel_, transfer_;
  std::optional<GlobalArray<T, 2>> relay_, raw_, result_;
  std::size_t auxiliary_ = 0, columns_ = 0, right_columns_ = 0,
              panel_width_ = 0, row_tile_ = 0, metric_preparation_bytes_ = 0;
  std::uint64_t generation_ = 0;
  bool ready_ = false;
};

// Synchronous Mole-resource entry. Declare only live capacity not already
// charged to Mole resources. Callback views must not escape this scope, and
// local callback failures must be coordinated before entering collectives.
template <AO2MOScalar T,
          AoRepresentation representation = AoRepresentation::kSpherical,
          AO2MOScalar L, AO2MOScalar R, class Work>
void WithAO2MODFWorkspace(
    const Mole& primary, const Mole& auxiliary, ExecutionContext& context,
    const AO2MOSelection<L>& left, const AO2MOSelection<R>& right,
    AO2MODataVersion decomposition, WhiteningOptions options, Work&& work,
    std::size_t additional_controlled_bytes = 0, std::size_t external_bytes = 0,
    std::size_t tile = 32, std::size_t auxiliary_panel = 8,
    std::size_t pair_tile = 32) {
  const auto owner = primary.ResourceOwner();
  const auto auxiliary_owner = auxiliary.ResourceOwner();
  using Workspace = AO2MODFDistributedWorkspace<T, representation>;
  std::optional<decltype(owner->ReserveExternalBytes(0))> known, optimizer;
  std::size_t limit = 0;
  context.Validate([&] {
    ArrayRequire(static_cast<bool>(owner) && static_cast<bool>(auxiliary_owner),
                 ArrayErrorCode::kWorkspace);
    const auto process = AcquireDefaultResources();
    const auto used = process->Limit() - process->AvailableBytes();
    const auto ceiling =
        std::min({primary.MaxMemoryBytes(), auxiliary.MaxMemoryBytes(),
                  context.MemoryLimit()});
    const auto other =
        ArraySizeAdd(additional_controlled_bytes, external_bytes);
    ArrayRequire(used <= ceiling, ArrayErrorCode::kWorkspace);
    const auto available =
        std::min({owner->AvailableBytes(), auxiliary_owner->AvailableBytes(),
                  ceiling - used});
    ArrayRequire(other <= available, ArrayErrorCode::kWorkspace);
    limit = available - other;
    known.emplace(
        owner->ReserveExternalBytes(ArraySizeAdd(sizeof(Workspace), other)));
  });
  Workspace workspace(context, primary.View(), auxiliary.View(), left, right,
                      decomposition, primary.GetAllocator(), limit, options,
                      tile, auxiliary_panel, pair_tile, [&](std::size_t bytes) {
                        optimizer.emplace(owner->ReserveExternalBytes(bytes));
                      });
  CollectivePhase(context, [&] { work(workspace); });
}

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_GTO_HPP
