#ifndef AUTOQC_MCSCF_INTEGRALS_HPP
#define AUTOQC_MCSCF_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <numeric>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/fitting.hpp"
#include "ao2mo/gto.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "ao2mo/relativistic.hpp"
#include "ao2mo/storage.hpp"
#include "ci/integrals.hpp"
#include "ci/orbital_frame.hpp"
#include "mcscf/reference.hpp"
#include "mcscf/wmk.hpp"
#include "mcscf/wmk_model.hpp"  // IWYU pragma: export
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/mole.hpp"
#include "scf/dirac.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "scf/symmetry_state.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// The first Q tile overwrites each owned row. Later tiles accumulate.
// Share Q panels across the three WMK layouts. Each first-index row has one
// writer even when the number of ranks exceeds the number of orbitals.
template <AO2MOScalar T>
void MCSCFWMKFittedInto(ExecutionContext& context, MoleView mol,
                        const AO2MOSelection<T>& all,
                        std::span<const std::size_t> occupied, double scale,
                        NDArray<T, 4> same, NDArray<T, 4> cross,
                        NDArray<T, 4> opposite, BudgetAllocator<>& budget) {
  const auto o = occupied.size(), n = all.columns.size();
  const auto aux = mol.coulomb->Rank(), ranks = as<std::size_t>(context.Size());
  if (!n || !o || !aux) {
    return;
  }
  const auto rank = as<std::size_t>(context.Rank());
  const auto start = [&](auto who) { return PartitionOffset(n, ranks, who); };
  const auto& policy = context.Policy();
  const EinsumExecutionPolicy execution{policy.max_threads,
                                        EinsumThreading::kAuto, policy.blas};
  const auto range = NDArraySlice::Range(start(rank), start(rank + 1));
  const auto allocator = budget.GetAllocator();
  Buffer<std::size_t> ids;
  context.Validate([&] {
    ids = AllocateSolverBuffer<std::size_t>(allocator, o);
    for (auto i = 0UZ; i < o; ++i) {
      const auto where = std::ranges::find(all.columns, occupied[i]);
      ArrayRequire(where != all.columns.end(), ArrayErrorCode::kBounds);
      ids.Span()[i] = as<std::size_t>(where - all.columns.begin());
    }
  });
  // Each rank keeps B[Q,owned,:]. Only the occupied columns are needed
  // on other ranks, including for the adjoint B[Q,occupied,:].
  const auto lo = start(rank), width = start(rank + 1) - lo;
  auto local = all;
  local.columns = all.columns.subspan(lo, width);
  const auto tile = FittedMOTile<T>(aux, ArrayMultiply(n, n), budget, &context);
  TensorMemoryPlan<T, 4> layout;
  Buffer<T> work;
  context.Validate([&] {
    layout.Add(std::array{tile, width, n});
    layout.Add(std::array{tile, n, o});
    layout.Add(std::array{tile, o, o});
    layout.Add(std::array{opposite.Size() ? tile : 0UZ, o, n});
    work = context.AllocateBuffer<T, BufferInitialization::kOverwrite>(
        allocator, layout.elements);
  });
  auto prefix = 0UZ;
  while (prefix < o && ids.Data()[prefix] == prefix) {
    ++prefix;
  }
  // For large spinor pairs the two products share all four real dot
  // products. The opposite-panel scratch holds a narrow real Gram tile.
  const auto pairs = ArrayMultiply(n, o);
  const bool joint = std::same_as<T, std::complex<double>> && opposite.Size() &&
                     same.IsContiguous() && cross.Size() &&
                     cross.IsContiguous() && opposite.IsContiguous() &&
                     o >= 16 && prefix < n && tile >= 2 &&
                     pairs <= BlasCapabilities::kIntegerLimit / 2;
  // Once (pq|ij) is shared, only pairs outside the occupied prefix need
  // either a Gram product or an exchange of whole rows on this node.
  const auto cut = joint && context.Size() == context.NodeSize() ? prefix : 0UZ;
  const auto pair_start = [&](auto who) {
    return cut + PartitionOffset(n - cut, ranks, who);
  };
  for (auto first = 0UZ; first < aux;) {
    const auto count = std::min(tile, aux - first);
    const NDArray<T, 3> b(layout.Bind(work.Span(), 0), {count, width, n}),
        ai(layout.Bind(work.Span(), 1), {count, n, o}),
        ij(layout.Bind(work.Span(), 2), {count, o, o}),
        ia(layout.Bind(work.Span(), 3), {opposite.Size() ? count : 0UZ, o, n});
    context.Validate([&] {
      if (!width) {
        return;
      }
      AO2MOFactorsInto(mol, local, all, b, allocator, budget.AvailableBytes(),
                       execution, T{}, first);
      context.ForEach(count, [&](auto q, WorkerContext) {
        auto* out = ai.data() + (q * n + lo) * o;
        for (auto row = 0UZ; row < width; ++row) {
          const auto* src = b.data() + (q * width + row) * n;
          for (auto i : ids.Span()) {
            *out++ = src[i];
          }
        }
      });
    });
    if (ranks > 1) {
      ShareFittedRows(context, allocator, ai.Storage().first(ai.Size()), count,
                      n * o, [&](auto r) { return start(r) * o; });
    }
    context.Validate([&] {
      if (!width) {
        return;
      }
      context.ForEach(count, [&](auto q, WorkerContext) {
        const auto* slab = ai.data() + q * n * o;
        for (auto i = 0UZ; i < o; ++i) {
          std::copy_n(slab + ids.Data()[i] * o, o, ij.data() + (q * o + i) * o);
          if (ia.Size() && !joint) {
            auto* target = ia.data() + (q * o + i) * n;
            for (auto r = 0UZ; r < n; ++r) {
              target[r] = ArrayConjugate(slab[r * o + i]);
            }
          }
        }
      });
      const auto contract = [&](auto left, auto right, auto out) {
        ContractFittedPairsInto(left.AsConst(), right.AsConst(),
                                out.SliceAxis(0, range), budget, execution,
                                T{scale}, first ? T{1} : T{});
      };
      contract(b, ij, same);
      if constexpr (std::same_as<T, std::complex<double>>) {
        if (joint) {
          const NDArray<const double, 2> a(ArrayRealStorage(ai.Storage()),
                                           {count, 2 * pairs});
          auto scratch = ArrayRealStorage(ia.Storage());
          const auto skip = prefix * o, right_pairs = pairs - skip;
          const auto rhs =
              a.SliceAxis(1, NDArraySlice::Range(2 * skip, 2 * pairs));
          const auto rows = std::min(pairs, scratch.size() / 4 / right_pairs);
          const auto end = pair_start(rank + 1) * o;
          for (auto x = pair_start(rank) * o; x < end; x += rows) {
            const auto len = std::min(rows, end - x);
            const auto lhs =
                a.SliceAxis(1, NDArraySlice::Range(2 * x, 2 * (x + len)));
            const NDArray<double, 2> gram(scratch, {2 * len, 2 * right_pairs});
            MatmulInto(execution, lhs.TransposeView({1, 0}), rhs, gram);
            context.ForEach(len, [&](auto i, WorkerContext) {
              const auto* re = gram.data() + 4 * i * right_pairs;
              const auto* im = re + 2 * right_pairs;
              const auto put = [&](T& dst, T value) {
                dst = (first ? dst : T{}) + scale * value;
              };
              for (auto j = skip; j < pairs; ++j) {
                const auto k = 2 * (j - skip);
                put(cross.data()[(x + i) * pairs + j],
                    {re[k] - im[k + 1], re[k + 1] + im[k]});
                put(opposite.data()[(x + i) * pairs + j % o * n + j / o],
                    {re[k] + im[k + 1], im[k] - re[k + 1]});
              }
            });
          }
          return;
        }
      }
      const auto owned = ai.SliceAxis(1, range);
      contract(owned, ai, cross);
      if (ia.Size()) {
        contract(owned, ia, opposite);
      }
    });
    first += count;
  }
  work = {};
  // For each pair of electronic rows transmit q <= p only. The three
  // layouts map (p,q,i,j) to (q,p,j,i) with different conjugation rules.
  const auto finish = [&]<std::size_t axis>(NDArray<T, 4> block) {
    if (!block.Size()) {
      return;
    }
    const auto values = std::span(block.data(), block.Size());
    if (context.Size() > context.MaxNodeSize()) {
      const auto columns = as<std::size_t>(block.strides()[axis]);
      const auto rows = o * o / columns;
      const auto skip = axis == 1 ? 0UZ : prefix;
      const auto base = [&](auto p) {
        return PairCount(p - std::min(skip, p), PairKind::kSymmetric) * o * o;
      };
      const auto move = [&]<bool restore>(auto p, auto i) {
        const auto length = (p + 1 - skip) * columns;
        auto* full = block.data() + ((p * rows + i) * n + skip) * columns;
        auto* packed = block.data() + base(p) + i * length;
        if (full == packed) {
          return;
        }
        if constexpr (restore) {
          std::copy_backward(packed, packed + length, full + length);
        } else {
          std::copy(full, full + length, packed);
        }
      };
      for (auto p = std::max(start(rank), skip); p < start(rank + 1); ++p) {
        for (auto i = 0UZ; i < rows; ++i) {
          move.template operator()<false>(p, i);
        }
      }
      if (skip < n) {
        ShareFittedRows(context, allocator, values, 1, block.Size(),
                        [&](auto who) { return base(start(who)); });
      }
      for (auto p = n; p-- > skip;) {
        for (auto i = rows; i-- > 0;) {
          move.template operator()<true>(p, i);
        }
      }
      constexpr auto order =
          std::array{0, as<int>(axis), axis == 1 ? 2 : 1, axis == 3 ? 2 : 3};
      const auto view = block.TransposeView(order);
      context.Execute(n, [&](auto p, WorkerContext) {
        for (auto q = 0UZ; q < p + as<std::size_t>(p < skip); ++q) {
          for (auto i = 0UZ; i < o; ++i) {
            for (auto j = 0UZ; j < o; ++j) {
              auto& x = view.At({p, q, i, j});
              if (q < skip) {
                x = same.At(
                    {p, ids.Data()[i], axis == 2 ? q : j, axis == 2 ? j : q});
              }
              if (p != q) {
                view.At({q, p, j, i}) = axis == 2 ? x : ArrayConjugate(x);
              }
            }
          }
        }
      });
    } else if (ranks > 1) {
      const auto rows = axis == 1 ? n : n - cut, stride = block.Size() / n;
      const auto tail = values.last(rows * stride);
      ShareFittedRows(context, allocator, tail, 1, tail.size(), [&](auto who) {
        return PartitionOffset(rows, ranks, who) * stride;
      });
    }
  };
  finish.template operator()<1>(same);
  if (cut) {
    const auto first = pair_start(rank), count = pair_start(rank + 1) - first;
    context.Execute((cut + count) * o, [&](auto k, WorkerContext) {
      const auto p = k / o < cut ? k / o : first + (k / o - cut), i = k % o;
      auto* pi = cross.data() + (p * o + i) * pairs;
      auto* pij = opposite.data() + (p * o + i) * pairs;
      const auto* src = same.data() + (p * n + ids.Data()[i]) * o * o;
      std::copy_n(src, cut * o, pi);
      for (auto j = 0UZ; j < o; ++j) {
        std::copy_n(src + j * o, cut, pij + j * n);
      }
      if (p < cut) {
        // (pi|qj) = (qj|pi), but (pi|jq) = conj((qj|ip)).
        for (auto q = cut; q < n; ++q) {
          for (auto j = 0UZ; j < o; ++j) {
            const auto* qj = same.data() + (q * n + ids.Data()[j]) * o * o;
            pi[q * o + j] = qj[p * o + i];
            pij[j * n + q] = ArrayConjugate(qj[i * o + p]);
          }
        }
      }
    });
  }
  finish.template operator()<2>(cross);
  finish.template operator()<3>(opposite);
  // Validate disjoint row ranges. The context propagates any nonfinite
  // result to all ranks, including those without local rows.
  context.Validate([&] {
    context.ForEach(width, [&](auto row, WorkerContext) {
      for (auto block : {same, cross, opposite}) {
        if (const auto length = block.Size() / n) {
          unsigned valid = 1;
          for (auto v : std::span(block.data() + (lo + row) * length, length)) {
            valid &= as<unsigned>(SolverFinite(v));
          }
          ArrayRequire(valid != 0, ArrayErrorCode::kNumeric);
        }
      }
    });
  });
}

inline bool TryMCSCFSpatialPackedCoulombInto(
    const Mole& molecule, GtoBackend backend, double scale,
    const AO2MOSelection<double>& first, const AO2MOSelection<double>& all,
    const AO2MOSelection<double>& occupied, NDArray<double, 4> same,
    NDArray<double, 4> cross, BudgetAllocator<>& budget,
    ExecutionContext& context, std::span<const double> resident = {},
    bool allow_wide_exchange = false) {
  const auto mol = molecule.View();
  const auto frame = first.frame;
  if (backend != GtoBackend::kLibcint && backend != GtoBackend::kMd) {
    return false;
  }
  const auto pairs = PairCount(frame.dimension, PairKind::kSymmetric);
  if (!context.AgreePrepared([&] {
        ArrayRequire(
            resident.empty() || resident.size() == ArrayMultiply(pairs, pairs),
            ArrayErrorCode::kShape);
        return pairs != 0 && (mol.coulomb || !resident.empty() ||
                              pairs <= budget.AvailableBytes() /
                                           (4 * sizeof(double)) / pairs);
      })) {
    return false;
  }
  try {
    if (mol.coulomb && cross.Size()) {
      MCSCFWMKFittedInto(context, mol, all, occupied.columns, scale, same,
                         cross, {}, budget);
      return true;
    }
    const auto temporary =
        !mol.coulomb && resident.empty()
            ? MCSCFPrepareSphericalCoulomb(molecule, backend, pairs, budget,
                                           context, true)
            : Buffer<double>{};
    const auto payload = resident.empty() ? temporary.Span() : resident;
    const auto policy = context.Policy();
    const EinsumExecutionPolicy execution{policy.max_threads,
                                          EinsumThreading::kAuto, policy.blas};
    const auto o = occupied.columns.size();
    NDArray<double, 3> shared;
    const auto transform = [&](NDArray<double, 4> output, auto p, const auto& q,
                               const auto& r, const auto& s) {
      const auto workers = as<std::size_t>(context.Size());
      const auto rank = as<std::size_t>(context.Rank());
      const auto rows = p.columns.size();
      const auto begin = PartitionOffset(rows, workers, rank);
      const auto end = PartitionOffset(rows, workers, rank + 1);
      context.Validate([&] {
        ArrayRequire(output.IsContiguous(), ArrayErrorCode::kLayout);
        ArrayRequire(
            std::ranges::equal(output.shape(),
                               std::array{rows, q.columns.size(),
                                          r.columns.size(), s.columns.size()}),
            ArrayErrorCode::kShape);
        if (begin == end) {
          return;
        }
        p.columns = p.columns.subspan(begin, end - begin);
        const auto request = GeneralAO2MO(p, q, r, s);
        const auto local = output.SliceAxis(0, NDArraySlice::Range(begin, end));
        if (mol.coulomb) {
          AO2MOFittedInto(mol, request, local, budget.GetAllocator(),
                          budget.AvailableBytes(), execution);
        } else {
          const auto source = AO2MORealPackedWorkspace::Source::Trusted(
              NDArray<const double, 1>(payload, {payload.size()}),
              {frame, frame, frame, frame}, {frame.identity, 1});
          AO2MORealPackedWorkspace prepared(
              source, request, budget.GetAllocator(), budget.AvailableBytes(),
              !resident.empty() && frame.dimension > 64 ? 16 : 32, execution);
          prepared.ExecuteWithHalfInto(
              source, local, [&](auto half, auto compute) {
                if (!shared.Size()) {
                  compute();
                } else if (output.data() == cross.data()) {
                  compute();
                  // Select (ij|AO pair) from (pj|AO pair) before scaling.
                  for (auto i = 0UZ; i < o; ++i) {
                    const auto it =
                        std::ranges::find(p.columns, occupied.columns[i]);
                    if (it == p.columns.end()) {
                      continue;
                    }
                    const auto row = as<std::size_t>(it - p.columns.begin());
                    for (auto b = 0UZ; b < pairs; ++b) {
                      std::copy_n(
                          half.data() + (b * p.columns.size() + row) * o, o,
                          shared.data() + (b * o + i) * o);
                    }
                  }
                } else {
                  // (ij|ab) = (ji|ab) for this real common frame. Read the
                  // occupied-first contraction in the original summation order.
                  auto* dst = half.data();
                  for (auto b = 0UZ; b < pairs; ++b) {
                    for (auto i = begin; i < end; ++i) {
                      for (auto j = 0UZ; j < o; ++j) {
                        *dst++ = shared.data()[(b * o + j) * o + i];
                      }
                    }
                  }
                }
              });
        }
        if (scale != 1.) {
          for (auto& value : std::span(local.data(), local.Size())) {
            value *= scale;
          }
        }
      });
      if (workers > 1 && output.Size()) {
        // Each rank overwrites complete rows, including the final short block.
        ShareFittedRows(context, budget.GetAllocator(),
                        std::span(output.data(), output.Size()), 1,
                        output.Size(), [&](auto i) {
                          return PartitionOffset(rows, workers, i) *
                                 (output.Size() / rows);
                        });
      }
    };
    const auto transform_smaller_pair_first = [&] {
      const auto shape = same.shape();
      // Keep the initial open-shell Hessian order. Roundoff can rotate
      // near-degenerate orbitals before the first orbital update.
      if (resident.empty() ||
          (!allow_wide_exchange && cross.Size() && frame.dimension > 64) ||
          !same.Size() ||
          ArrayMultiply(shape[0], shape[1]) <=
              ArrayMultiply(shape[2], shape[3])) {
        return false;
      }
      // Real Coulomb pair exchange shrinks the half transform.
      Buffer<double> values;
      if (!context.AgreePrepared([&] {
            auto storage = Buffer<double>::CreateForOverwrite(
                budget.GetAllocator(), same.Size());
            if (!storage) {
              return false;
            }
            values = std::move(storage).Value();
            return true;
          })) {
        return false;
      }
      const NDArray<double, 4> permuted(
          values.Span(), {shape[2], shape[3], shape[0], shape[1]});
      try {
        // Reuse the as-yet unwritten output until the final transpose.
        // Each occupied column must have exactly one producer.
        if (allow_wide_exchange && cross.Size() && context.AgreePrepared([&] {
              const auto& a = occupied.coefficients;
              const auto& b = all.coefficients;
              ArrayCheckOutput(same, cross, first.coefficients, a, b);
              ArrayCheckScratch(payload, same);
              ArrayCheckScratch(occupied.columns, same);
              ArrayCheckScratch(all.columns, same);
              ArrayCheckScratch(first.columns, same);
              return same.IsContiguous() && pairs <= shape[0] * shape[1] &&
                     shape[2] == o && shape[3] == o &&
                     occupied.frame == all.frame &&
                     occupied.version == all.version &&
                     occupied.channel == all.channel && a.data() == b.data() &&
                     std::ranges::equal(a.shape(), b.shape()) &&
                     std::ranges::equal(a.strides(), b.strides()) &&
                     std::ranges::all_of(occupied.columns, [&](auto i) {
                       return std::ranges::count(all.columns, i) == 1;
                     });
            })) {
          shared = {std::span(same.data(), same.Size()), {pairs, o, o}};
          if (context.Size() > 1) {
            FillInto(shared, 0.);
          }
          transform(cross, all, occupied, all, occupied);
          if (context.Size() > 1) {
            context.Sum(std::span(shared.data(), shared.Size()));
          }
        }
        transform(permuted, occupied, occupied, first, all);
      } catch (const ArrayError& error) {
        shared = {};
        if (error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
        return false;
      }
      CopyInto(permuted.AsConst().TransposeView({2, 3, 0, 1}), same);
      return true;
    };
    if (!transform_smaller_pair_first()) {
      transform(same, first, all, occupied, occupied);
    }
    if (cross.Size() && !shared.Size()) {
      transform(cross, all, occupied, all, occupied);
    }
    return true;
  } catch (const ArrayError& error) {
    if (error.Code() != ArrayErrorCode::kWorkspace) {
      throw;
    }
    FillInto(same, 0.);
    if (cross.Size()) {
      FillInto(cross, 0.);
    }
    return false;
  }
}

// kAdditive is for linear consumers only. Sum the contracted outputs
// once, including the one-body and classical terms on rank zero.
enum class MCSCFMixedScope : std::uint8_t { kComplete, kAdditive };

// With a nonzero closed count only entries used by normal ordering and
// the generalized Fock matrix are defined. Zero requests the full panel.
template <LapackScalar T>
bool TryMCSCFMixedFittedInto(ExecutionContext& context, MoleView mol,
                             std::span<const std::size_t> occupied,
                             const AO2MOSelection<T>& full,
                             double coulomb_scale, NDArray<T, 4> g,
                             BudgetAllocator<>& budget, std::size_t c = 0) {
  auto occ = full;
  occ.columns = occupied;
  const auto n = full.columns.size(), o = occupied.size();
  const auto work = budget.GetAllocator();
  // (ij|ka): transform Qia once, then select Qij from that same slab.
  // Each Q range alone defines a Hermitian Coulomb contribution.
  try {
    context.Validate([&] {
      ArrayRequire(mol.coulomb && n && o && c <= o && g.IsContiguous() &&
                       std::ranges::equal(g.shape(), std::array{o, o, o, n}),
                   ArrayErrorCode::kShape);
      ArrayCheckOutput(g, full.coefficients);
      ArrayCheckScratch(occupied, g);
      ArrayCheckScratch(full.columns, g);
      for (auto i : occupied) {
        ArrayRequire(i < n && full.columns[i] == i, ArrayErrorCode::kBounds);
      }
      ArrayRequire(std::isfinite(coulomb_scale), ArrayErrorCode::kNumeric);
      const auto aux = mol.coulomb->Rank();
      const auto ranks = as<std::size_t>(context.Size());
      const auto rank = as<std::size_t>(context.Rank());
      const auto start = [&](auto i) { return PartitionOffset(aux, ranks, i); };
      const auto first = start(rank), end = start(rank + 1);
      if (first == end) {
        FillInto(g, T{});
        return;
      }

      const auto& policy = context.Policy();
      const EinsumExecutionPolicy execution{
          policy.max_threads, EinsumThreading::kAuto, policy.blas};
      const auto width = ArrayMultiply(o, ArraySizeAdd(n, o));
      const auto tile = std::min(
          {end - first, 512UZ,
           std::max(1UZ, budget.AvailableBytes() / sizeof(T) / width / 8)});
      auto data = context.AllocateBuffer<T, BufferInitialization::kOverwrite>(
          work, ArrayMultiply(tile, width));

      for (auto q = first; q < end;) {
        const auto count = std::min(tile, end - q);
        const NDArray<T, 3> all(data.Span(), {count, o, n});
        const NDArray<T, 3> oo(data.Span().subspan(all.Size()), {count, o, o});
        AO2MOFactorsInto(mol, occ, full, all, work, budget.AvailableBytes(),
                         execution, T{}, q);
        // One Q slab lets each trace overwrite its output just once.
        const auto a = o - c;
        if (c && a && a <= o / 2 && count == end - first) {
          const auto pairs = c + a * a;
          auto buffer = Buffer<T>::CreateForOverwrite(
              work, ArrayMultiply(ArrayMultiply(n, o), pairs));
          if (buffer) {
            auto scratch = std::move(buffer).Value();
            context.ForEach(o, [&](auto i, WorkerContext) {
              std::fill_n(g.data() + i * o * o * n, o * o * n, T{});
            });
            const auto col = [&](auto t) { return MCSCFTraceColumn(t, o, c); };
            context.ForEach(count, [&](auto k, WorkerContext) {
              for (auto p = 0UZ; p < o * o; ++p) {
                const auto j = col(p);
                oo.data()[k * o * o + p] =
                    all.data()[(k * o + j / o) * n + occupied[j % o]];
              }
            });
            const auto lhs = oo.AsConst().template Reshape<2>({count, o * o}),
                       rhs = all.AsConst().template Reshape<2>({count, o * n});
            const auto apply = [&](auto begin, auto rows, auto slot, auto nr,
                                   auto storage, auto local_policy) {
              const auto x =
                  lhs.SliceAxis(1, NDArraySlice::Range(begin, begin + rows))
                      .TransposeView({1, 0});
              const auto y = rhs.SliceAxis(
                  1, NDArraySlice::Range(n * slot, n * (slot + nr)));
              const NDArray<T, 2> out(storage, {rows, nr * n});
              MatmulInto(local_policy, x, y, out, {}, T{coulomb_scale});
              for (auto j = 0UZ; j < rows; ++j) {
                auto* dst = g.data() + (col(begin + j) * o + slot) * n;
                const auto* src = out.data() + j * nr * n;
                std::copy_n(src, nr * n, dst);
              }
            };
            apply(0UZ, pairs, 0UZ, o, scratch.Span(), execution);
            // The remaining c*(o-1) scalar rows and c*a rows of width a
            // fit in disjoint slices of the same (c+a*a)*o scratch.
            const auto next = [&](auto k, WorkerContext) {
              const auto len = k < c ? o - 1 : c * a, nr = k < c ? 1UZ : a;
              const auto off = k * (o - 1);
              apply(pairs + off, len, k, nr,
                    scratch.Span().subspan(off * n, len * nr * n),
                    EinsumExecutionPolicy{1, EinsumThreading::kSerial,
                                          policy.blas});
            };
            if (policy.blas.concurrent_calls == BlasSupport::kSupported) {
              context.ForEach(c + 1, next);
            } else {
              for (auto k = 0UZ; k <= c; ++k) {
                next(k, WorkerContext{});
              }
            }
            break;
          }
        }
        context.ForEach(count, [&](auto k, WorkerContext) {
          for (auto i = k * o; i < (k + 1) * o; ++i) {
            for (auto j = 0UZ; j < o; ++j) {
              oo.data()[i * o + j] = all.data()[i * n + occupied[j]];
            }
          }
        });
        ContractFittedPairsInto(oo.AsConst(), all.AsConst(), g, budget,
                                execution, T{coulomb_scale},
                                q == first ? T{} : T{1});
        q += count;
      }
      context.ForEach(o, [&](auto i, WorkerContext) {
        for (auto x : g.Storage().subspan(i * o * o * n, o * o * n)) {
          ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
        }
      });
    });
    return true;
  } catch (const ArrayError& error) {
    if (error.Code() != ArrayErrorCode::kWorkspace) {
      throw;
    }
    FillInto(g, T{});
    return false;
  }
}

// Prepare the current physical mixed frame used by the exact orbital
// derivative. The complete MO space occurs on only one of the four legs.
// The AO pass is distributed by existing pair relays. The callback receives
// borrowed mixed blocks and must not retain the views.
// For the exact WMK internal fit, all four MO indices stay occupied.
template <bool wmk = false, class Use>
void WithMCSCFSpatialMixedFrame(
    const SCFResult<double>& reference, const CITrialOrbitals<double>* trial,
    std::span<const std::size_t> occupied, GtoBackend backend,
    double coulomb_scale, ExecutionContext& context, Use&& consume,
    std::size_t memory_limit = kMaxAllocation, bool occupied_only = false,
    std::span<const double> resident = {},
    MCSCFMixedScope scope = MCSCFMixedScope::kComplete) {
  const bool partial = scope == MCSCFMixedScope::kAdditive;
  const auto& molecule = reference.Molecule();
  const auto mol = molecule.View();
  const auto allocator = molecule.GetAllocator();
  const auto frame = reference.Frame();
  const auto n = reference.Report().rank, o = occupied.size();
  const auto width = occupied_only ? o : n;
  const auto limit = std::min(
      {context.MemoryLimit(), molecule.MaxMemoryBytes(), memory_limit});
  const auto live = ArraySizeAdd(reference.Bytes(), trial ? trial->Bytes() : 0);
  context.Require(live <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(allocator, limit - live);
  const auto work = budget.GetAllocator();
  TensorMemoryPlan<double, wmk ? 3 : 2> layout;
  Buffer<double> values;
  Buffer<std::size_t> columns, occupied_index, electronic_index;
  NDArray<const double, 2> c;
  std::optional<decltype(molecule.ResourceOwner()->ReserveExternalBytes(0))>
      external;
  context.Validate([&] {
    ArrayRequire(reference.Report().converged &&
                     !reference.Report().energy_corrected &&
                     frame == MakeAOFrame(mol, AoRepresentation::kSpherical),
                 ArrayErrorCode::kLayout);
    ValidateCIColumns(occupied, {}, n);
    ArrayRequire(std::isfinite(coulomb_scale), ArrayErrorCode::kNumeric);
    ArrayRequire(wmk || !occupied_only, ArrayErrorCode::kLayout);
    ArrayRequire(!partial || (!wmk && mol.coulomb), ArrayErrorCode::kLayout);
    c = trial ? trial->Coefficients(reference) : reference.Coefficients();
    c = c.SliceAxis(1, NDArraySlice::Range(0, n));
    if constexpr (wmk) {
      layout.Add(std::array{width, width});
      layout.Add(std::array{width, width, o, o});
      if (!occupied_only) {
        layout.Add(std::array{n, o, n, o});
      }
      occupied_index = AllocateSolverBuffer<std::size_t>(work, n);
      std::ranges::fill(occupied_index.Span(), o);
      for (auto i = 0UZ; i < o; ++i) {
        occupied_index.Span()[occupied[i]] = i;
      }
      if (occupied_only) {
        electronic_index = AllocateSolverBuffer<std::size_t>(work, n);
        std::ranges::copy(occupied_index.Span(),
                          electronic_index.Span().begin());
      }
    } else {
      layout.Add(std::array{o, n});
      layout.Add(std::array{o, n, o, o});
    }
    values = AllocateSolverBuffer<double>(work, layout.elements);
    if (!occupied_only) {
      columns = AllocateSolverBuffer<std::size_t>(work, n);
      std::iota(columns.Span().begin(), columns.Span().end(), 0UZ);
    }
  });
  context.Match(occupied, 0, 0);
  context.MatchWords(std::array<std::uint64_t, 5>{
      as<std::uint64_t>(backend), std::bit_cast<std::uint64_t>(coulomb_scale),
      wmk, occupied_only, partial});
  const auto version = MCSCFMixedVersion(reference, c);
  const NDArray<double, 2> h(layout.Bind(values.Span(), 0),
                             {wmk ? width : o, width});
  const NDArray<double, 4> g(layout.Bind(values.Span(), 1),
                             {wmk ? width : o, width, o, o});
  NDArray<double, 4> cross;
  if (wmk && !occupied_only) {
    cross = {layout.Bind(values.Span(), 2), {n, o, n, o}};
  }
  const AO2MOSelection<double> selected{frame, version, c, occupied};
  const AO2MOSelection<double> all{
      frame, version, c,
      occupied_only ? occupied : std::span<const std::size_t>(columns.Span())};
  context.Validate([&] {
    if (partial && context.Rank() != 0) {
      FillInto(h, 0.);
    } else if (occupied_only) {
      MCSCFMixedOneBodyInto<true>(reference.Hcore(), selected, h, work);
    } else {
      MCSCFMixedOneBodyInto(reference.Hcore(), wmk ? all : selected, h, work);
    }
    FillInto(g, 0.);
    if (wmk && !occupied_only) {
      FillInto(cross, 0.);
    }
  });
  if constexpr (!wmk) {
    if (mol.coulomb && o && coulomb_scale != 0. &&
        (partial || context.Size() == 1) &&
        TryMCSCFMixedFittedInto(context, mol, occupied, all, coulomb_scale,
                                g.Reshape<4>({o, o, o, n}), budget)) {
      std::forward<Use>(consume)(version, h.AsConst(),
                                 g.AsConst()
                                     .template Reshape<4>({o, o, o, n})
                                     .TransposeView({2, 3, 0, 1}));
      return;
    }
  }
  if (coulomb_scale != 0. && o != 0 &&
      ((!mol.coulomb && frame.dimension < 24) ||
       !TryMCSCFSpatialPackedCoulombInto(
           molecule, backend, coulomb_scale, wmk ? all : selected, all,
           selected, g, cross, budget, context, resident,
           reference.Channels() == 1 || trial != nullptr))) {
    ArrayRequire(resident.empty(), ArrayErrorCode::kWorkspace);
    std::optional<GtoPlan> source;
    context.Validate([&] {
      GtoRequest eri(backend, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical);
      eri.memory_mode = GtoMemoryMode::kAllowExternal;
      source.emplace(eri, mol, GtoSymmetry::kS1, work, budget.AvailableBytes());
      external.emplace(molecule.ResourceOwner()->ReserveExternalBytes(
          AO2MOGtoHalfWorkspace<double>::ExternalPayloadBytes(*source)));
    });
    const auto policy = context.Policy();
    const EinsumExecutionPolicy execution{policy.max_threads,
                                          EinsumThreading::kAuto, policy.blas};
    const AO2MOGtoOutcoreOptions options{.tile = 32,
                                         .ao_panel = 32,
                                         .row_tile = 16,
                                         .half_cache_bytes = 0,
                                         .io_bytes = 0,
                                         .allow_spill = false};
    const auto resident = [](const auto& layout) {
      return ArrayMultiply(layout.local_rows, layout.pairs);
    };
    const auto transform_into = [&](auto request, NDArray<double, 4> dest) {
      const std::array requests{request};
      AO2MOGtoOutcoreWorkspace<double> transform(
          context, *source, mol, requests, work, budget.AvailableBytes(),
          options,
          [&](const auto& layout) {
            return ArrayMultiply(resident(layout), sizeof(double));
          },
          0, execution);
      Buffer<double> half;
      context.Validate([&] {
        half = AllocateSolverBuffer<double>(work, resident(transform.Memory()));
      });
      const auto report = transform.ExecuteResident(
          1,
          [&](std::size_t row, std::size_t p, std::size_t q,
              NDArray<const double, 3> block) {
            for (auto i = 0UZ; i < block.shape()[0]; ++i) {
              for (auto j = 0UZ; j < block.shape()[1]; ++j) {
                for (auto k = 0UZ; k < block.shape()[2]; ++k) {
                  const auto pair_width = dest.shape()[1];
                  dest.At({(row + i) / pair_width, (row + i) % pair_width,
                           p + j, q + k}) = coulomb_scale * block.At({i, j, k});
                }
              }
            }
          },
          half.Span());
      context.Require(report.complete, ArrayErrorCode::kNumeric);
      if (context.Size() > 1) {
        context.Sum(std::span(dest.data(), dest.Size()));
      }
    };
    if constexpr (wmk) {
      transform_into(GeneralAO2MO(selected, selected, all, all),
                     g.TransposeView({2, 3, 0, 1}));
      if (!occupied_only) {
        transform_into(GeneralAO2MO(all, selected, all, selected), cross);
      }
    } else {
      transform_into(GeneralAO2MO(selected, selected, selected, all),
                     g.TransposeView({2, 3, 0, 1}));
    }
  }
  if constexpr (wmk) {
    std::forward<Use>(consume)(
        version, MCSCFWMKIntegrals<double>{h.AsConst(),
                                           g.AsConst(),
                                           cross.AsConst(),
                                           {},
                                           occupied_index.Span(),
                                           o,
                                           electronic_index.Span(),
                                           true});
  } else {
    if (partial && context.Rank() != 0) {
      FillInto(g, 0.);
    }
    std::forward<Use>(consume)(version, h.AsConst(), g.AsConst());
  }
}

// Fitted Coulomb uses native 2C/4C factors. Otherwise rotate spinors to the
// real AO basis once. Ranks own disjoint blocks of the first MO index.
template <bool wmk>
bool TryMCSCFSpinorCoulombInto(
    const Mole& molecule, GtoBackend backend, AO2MODataVersion version,
    NDArray<const std::complex<double>, 2> c,
    std::span<const std::size_t> occupied, double scale,
    NDArray<std::complex<double>, 4> g, NDArray<std::complex<double>, 4> cross,
    NDArray<std::complex<double>, 4> opposite, BudgetAllocator<>& budget,
    ExecutionContext& context,
    NDArray<std::complex<double>, 3> packed_same = {},
    NDArray<std::complex<double>, 4> packed_mixed = {},
    std::span<const std::size_t> virtuals = {},
    std::span<const double> resident = {},
    const SCFPointGroupStateView* symmetry = nullptr,
    const AOFrame* rkb = nullptr,
    std::span<const std::size_t> electronic = {}) {
  using T = std::complex<double>;
  const auto mol = molecule.View();
  const auto frame = MakeAOFrame(mol, AoRepresentation::kSpherical);
  const auto ao = c.shape()[0];
  const auto n = electronic.empty() ? c.shape()[1] : electronic.size();
  ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
  ArrayRequire(electronic.empty() || (wmk && rkb), ArrayErrorCode::kLayout);
  ArrayRequire(!rkb || (mol.coulomb && rkb->layout == AOFrameLayout::kRkb &&
                        !packed_same.Size() && !symmetry),
               ArrayErrorCode::kLayout);
  // The smallest frames use the direct quartet path without AO staging.
  if ((!mol.coulomb && ao < 14) ||
      ao != ArrayMultiply(rkb ? 4 : 2, frame.dimension) || scale == 0. ||
      (backend != GtoBackend::kLibcint && backend != GtoBackend::kMd)) {
    return false;
  }
  const auto allocator = budget.GetAllocator();
  const auto pairs = PairCount(frame.dimension, PairKind::kSymmetric);
  const bool occupied_only =
      !wmk && occupied.size() < n && g.shape()[1] == occupied.size();
  // Exchange the electron pairs to keep the first half transform occupied.
  const bool exchange = !wmk && !g.IsContiguous();
  const auto target = exchange ? g.TransposeView({2, 3, 0, 1}) : g;
  bool paired = false;
  const auto segment = [&](std::size_t size, int rank) {
    const auto workers = as<std::size_t>(context.Size());
    const auto worker = as<std::size_t>(rank);
    const auto quotient = size / workers, remainder = size % workers;
    const auto first = worker * quotient + std::min(worker, remainder);
    return std::pair{first, first + quotient + (worker < remainder)};
  };
  try {
    context.Validate([&] {
      const auto o = occupied.size();
      if (!resident.empty()) {
        ArrayRequire(resident.size() == ArrayMultiply(pairs, pairs),
                     ArrayErrorCode::kShape);
        ArrayCheckScratch(resident, g, cross, opposite, packed_same,
                          packed_mixed);
      }
      if (packed_same.Size()) {
        ArrayRequire(
            wmk && !g.Size() && !cross.Size() && !opposite.Size() && o <= n &&
                virtuals.size() == n - o &&
                std::ranges::equal(
                    packed_same.shape(),
                    std::array{o, o, PairCount(n, PairKind::kSymmetric)}) &&
                std::ranges::equal(
                    packed_mixed.shape(),
                    std::array{o, o, 2UZ,
                               PairCount(n - o, PairKind::kSymmetric)}),
            ArrayErrorCode::kShape);
        ValidateCIColumns(occupied, virtuals, n);
        ArrayCheckOutput(packed_same, c, packed_mixed);
        ArrayCheckOutput(packed_mixed, c);
        ArrayRequire(
            packed_same.IsContiguous() && packed_mixed.IsContiguous() &&
                !packed_same.IsConjugated() && !packed_mixed.IsConjugated(),
            ArrayErrorCode::kLayout);
      } else {
        ArrayRequire(std::ranges::equal(
                         g.shape(),
                         std::array{wmk ? n : o, occupied_only ? o : n, o, o}),
                     ArrayErrorCode::kShape);
        ArrayRequire(target.IsContiguous() && !g.IsConjugated(),
                     ArrayErrorCode::kLayout);
        ArrayCheckOutput(g, c, cross, opposite);
        if constexpr (wmk) {
          ArrayRequire(
              std::ranges::equal(cross.shape(), std::array{n, o, n, o}) &&
                  std::ranges::equal(opposite.shape(), std::array{n, o, o, n}),
              ArrayErrorCode::kShape);
          ArrayRequire(cross.IsContiguous() && opposite.IsContiguous() &&
                           !cross.IsConjugated() && !opposite.IsConjugated(),
                       ArrayErrorCode::kLayout);
          ArrayCheckOutput(cross, c, opposite);
          ArrayCheckOutput(opposite, c);
        }
      }
    });
    if constexpr (wmk) {
      if (mol.coulomb && !packed_same.Size() && n && !occupied.empty()) {
        Buffer<std::size_t> ids;
        auto all = electronic;
        if (electronic.empty()) {
          context.Validate([&] {
            ids = AllocateSolverBuffer<std::size_t>(allocator, n);
            std::iota(ids.Span().begin(), ids.Span().end(), 0UZ);
          });
          all = ids.Span();
        }
        const auto native =
            rkb ? *rkb : MakeAOFrame(mol, AoRepresentation::kSpinor);
        MCSCFWMKFittedInto(context, mol,
                           AO2MOSelection<T>{native, version, c, all}, occupied,
                           scale, g, cross, opposite, budget);
        return true;
      }
    }
    // CITrialOrbitals verifies the rotation in the reference Kramers gauge.
    // Fold only complete, adjacent pairs in all four index selections.
    if (symmetry && symmetry->RequiresTimeReversal() && symmetry->Rank() == n &&
        (packed_same.Size() || exchange) &&
        !(n % 2 || occupied.size() % 2 || virtuals.size() % 2)) {
      paired = true;
      for (auto i = 0UZ; i < n; i += 2) {
        paired &= symmetry->KramersPartner(i) == std::pair{i + 1, 1};
      }
      for (auto indices : {occupied, virtuals}) {
        for (auto i = 0UZ; i < indices.size(); i += 2) {
          paired &= indices[i] % 2 == 0 && indices[i + 1] == indices[i] + 1;
        }
      }
    }
    const auto members = paired ? 2UZ : 1UZ;
    const auto storage = !mol.coulomb && resident.empty()
                             ? MCSCFPrepareSphericalCoulomb(
                                   molecule, backend, pairs, budget, context,
                                   context.Size() > 1 && frame.dimension >= 24)
                             : Buffer<double>{};
    NDArray<const double, 2> source;
    if (!mol.coulomb) {
      source = {resident.empty() ? storage.Span() : resident, {pairs, pairs}};
    }
    context.Validate([&] {
      Buffer<T> converted;
      NDArray<T, 2> product;
      if (!mol.coulomb) {
        converted = AllocateSolverBuffer<T>(allocator, ArrayMultiply(ao, n));
        product = {converted.Span(), {ao, n}};
        GtoSpinorTransform(mol, allocator).ApplyInto(c, product);
      }
      Buffer<std::size_t> columns;
      if (electronic.empty()) {
        columns = AllocateSolverBuffer<std::size_t>(
            allocator, ArraySizeAdd(n, paired ? occupied.size() / 2 : 0));
        std::iota(columns.Span().begin(), columns.Span().end(), 0UZ);
      }
      const auto policy = context.Policy();
      const std::span<const std::size_t> all =
          electronic.empty() ? columns.Span().first(n) : electronic;
      if (paired) {
        for (auto i = 0UZ; i < occupied.size(); i += 2) {
          columns.Span()[n + i / 2] = occupied[i];
        }
      }
      const auto select = [&](auto spin, auto p, auto q, auto r, auto s) {
        const auto d = frame.dimension;
        const auto coefficients = product.AsConst().SliceAxis(
            0, NDArraySlice::Range(spin * d, (spin + 1) * d));
        const auto make = [&](auto indices) {
          return AO2MOSelection<T>{frame, version, coefficients, indices};
        };
        return GeneralAO2MO(make(p), make(q), make(r), make(s));
      };
      const bool compact = packed_same.Size() != 0;
      const auto transform = [&](bool mixed) {
        const std::span<const std::size_t> p =
            paired ? columns.Span().subspan(n)
                   : (compact ? occupied : ((wmk || mixed) ? all : occupied));
        const auto q = compact && mixed ? virtuals
                       : compact || mixed || exchange || occupied_only
                           ? occupied
                           : all;
        const auto r = compact && !mixed ? all : occupied;
        const auto [begin, end] = segment(p.size(), context.Rank());
        for (auto first = begin; first < end;) {
          auto width = end - first;
          auto lanes = as<std::size_t>(ThreadingFor(policy).outer_threads);
          for (;;) {
            const auto tile = p.subspan(first, width);
            const auto ket = mixed ? (compact ? virtuals : all)
                                   : (compact || exchange ? all : occupied);
            const auto emit = [&](std::size_t row, bool reverse, auto values) {
              const auto left = members * (first + row / q.size()),
                         i = row % q.size();
              const auto scaled = [&](auto x, auto y) {
                const auto val = scale * values.At({x, y});
                ArrayRequire(SolverFinite(val), ArrayErrorCode::kNumeric);
                return val;
              };
              // The missing bra row follows by applying time reversal to
              // both electrons, including the sign of each second member.
              const auto partner = [&](auto u, auto v) {
                const auto z = std::conj(scaled(u ^ 1, v ^ 1));
                return (i ^ u ^ v) & 1 ? -z : z;
              };
              if (!compact) {
                for (auto u = 0UZ; u < r.size(); ++u) {
                  for (auto v = 0UZ; v < ket.size(); ++v) {
                    const auto val = scaled(u, v);
                    if (!mixed) {
                      target.At({left, i, u, v}) = val;
                      if (paired) {
                        target.At({left + 1, i ^ 1, u, v}) = partner(u, v);
                      }
                    } else if (reverse) {
                      cross.At({left, i, v, u}) = val;
                    } else {
                      opposite.At({left, i, u, v}) = val;
                    }
                  }
                }
              } else if (mixed) {
                const auto start = PairIndex(i, 0, PairKind::kSymmetric);
                for (auto j = 0UZ; j < occupied.size(); ++j) {
                  for (auto w = 0UZ; w <= i; ++w) {
                    packed_mixed.At({left, j, as<std::size_t>(reverse),
                                     start + w}) = scaled(j, w);
                  }
                  if (paired) {
                    const auto offset =
                        PairIndex(i ^ 1, 0, PairKind::kSymmetric);
                    for (auto w = 0UZ; w <= (i ^ 1); ++w) {
                      packed_mixed.At({left + 1, j, as<std::size_t>(reverse),
                                       offset + w}) = partner(j, w);
                    }
                  }
                }
              } else {
                auto k = 0UZ;
                for (auto u = 0UZ; u < n; ++u) {
                  for (auto v = 0UZ; v <= u; ++v) {
                    packed_same.At({left, i, k}) = scaled(u, v);
                    if (paired) {
                      packed_same.At({left + 1, i ^ 1, k}) = partner(u, v);
                    }
                    ++k;
                  }
                }
              }
            };
            if (mol.coulomb) {
              const auto native =
                  rkb ? *rkb : MakeAOFrame(mol, AoRepresentation::kSpinor);
              const auto slot = [&](auto ids) {
                return AO2MOSelection<T>{native, version, c, ids};
              };
              const auto row_size = ArrayMultiply(r.size(), ket.size());
              const auto size =
                  ArrayProduct(std::array{width, q.size(), row_size});
              if (width > 1 &&
                  size > budget.AvailableBytes() / (2 * sizeof(T))) {
                width = (width + 1) / 2;
                continue;
              }
              auto values = AllocateSolverBuffer<T>(allocator, size);
              const EinsumExecutionPolicy execution{
                  policy.max_threads, EinsumThreading::kAuto, policy.blas};
              const auto run = [&](bool reverse) {
                const auto request =
                    GeneralAO2MO(slot(tile), slot(q), slot(reverse ? ket : r),
                                 slot(reverse ? r : ket));
                const auto shape = request.Shape();
                AO2MOFittedInto(mol, request,
                                NDArray<T, 4>(values.Span(), shape), allocator,
                                budget.AvailableBytes(), execution);
                for (auto row = 0UZ; row < width * q.size(); ++row) {
                  const NDArray<const T, 2> matrix(
                      values.Span().subspan(row * row_size, row_size),
                      {shape[2], shape[3]});
                  emit(row, reverse,
                       reverse ? matrix.TransposeView({1, 0}) : matrix);
                }
              };
              run(false);
              if (mixed) {
                run(true);
              }
            } else {
              const auto alpha = select(0, tile, q, r, ket),
                         beta = select(1, tile, q, r, ket);
              const auto row_size = ArrayMultiply(r.size(), ket.size());
              const auto count = ArrayMultiply(row_size, lanes);
              const auto needed = AO2MOSpinorWorkspace::CoulombRowsBytes(
                  frame, alpha, beta, lanes);
              if (needed > budget.AvailableBytes()) {
                if (width > 1) {
                  width = (width + 1) / 2;
                  continue;
                }
                ArrayRequire(lanes > 1, ArrayErrorCode::kWorkspace);
                lanes = (lanes + 1) / 2;
                continue;
              }
              auto rows = AllocateSolverBuffer<T>(allocator, count);
              AO2MOSpinorWorkspace prepared(frame, alpha, beta, allocator,
                                            budget.AvailableBytes(),
                                            AO2MOPacking::kS4, lanes);
              prepared.CoulombRowsInto(source, rows.Span(), mixed, context,
                                       emit);
            }
            first += width;
            break;
          }
        }
      };
      transform(false);
      if constexpr (wmk) {
        transform(true);
      }
    });
    if (context.Size() > 1) {
      for (auto worker = 0; worker < context.Size(); ++worker) {
        const auto share = [&](auto output, auto bounds) {
          const auto [begin, end] = bounds;
          if (begin < end) {
            const auto local =
                output.SliceAxis(0, NDArraySlice::Range(begin, end));
            context.Broadcast(std::span(local.data(), local.Size()), worker);
          }
        };
        const auto [begin, end] = segment(occupied.size() / members, worker);
        const auto occupied_range = std::pair{members * begin, members * end};
        if (packed_same.Size()) {
          share(packed_same, occupied_range);
          share(packed_mixed, occupied_range);
        } else {
          share(target,
                paired ? occupied_range : segment(target.shape()[0], worker));
          if constexpr (wmk) {
            const auto range = segment(n, worker);
            share(cross, range);
            share(opposite, range);
          }
        }
      }
    }
    return true;
  } catch (const ArrayError& error) {
    if (error.Code() != ArrayErrorCode::kWorkspace) {
      throw;
    }
    return false;
  }
}

template <class Model>
double MCSCFFittedDiracScale(MoleView mol, const Model& model) {
  if constexpr (Model::kDiracOptions.with_ssss &&
                Model::kDiracOptions.interaction ==
                    DiracInteraction::kCoulomb) {
    if (mol.coulomb) {
      return model.CouplingCoefficients()[0];
    }
  }
  return 0.;
}

// The derivative uses raw ordered density pairs, including diagonal pairs.
// Only the second MO index ranges over the full frame. Each rank owns a
// disjoint shell sweep and reduces the compact mixed block once.
template <bool wmk = false, class HF, class Use>
void WithMCSCFSpinorMixedFrame(
    const HF& hf, const SCFResult<std::complex<double>>& reference,
    const CITrialOrbitals<std::complex<double>>* trial,
    std::span<const std::size_t> occupied, GtoBackend backend,
    ExecutionContext& context, Use&& consume,
    std::size_t memory_limit = kMaxAllocation,
    std::span<const double> resident = {}, bool occupied_only = false,
    MCSCFMixedScope scope = MCSCFMixedScope::kComplete,
    std::size_t trace_closed = 0) {
  using T = std::complex<double>;
  const bool partial = scope == MCSCFMixedScope::kAdditive;

  using Model = typename HF::Model;
  constexpr bool kDirac = std::same_as<typename Model::Representation, Rkb4C>;
  static_assert(kDirac ||
                std::same_as<typename Model::Representation, Spinor2C>);
  const auto& molecule = reference.Molecule();
  const auto mol = molecule.View();
  const auto model = hf.HamiltonianModel();
  const auto frame = reference.Frame();
  const auto n = reference.Report().rank, o = occupied.size();
  const auto extent = wmk && kDirac ? n / 2 : n;
  const auto limit = std::min(
      {memory_limit, context.MemoryLimit(), molecule.MaxMemoryBytes()});
  const auto live = ArraySizeAdd(reference.Bytes(), trial ? trial->Bytes() : 0);
  context.Require(live <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(molecule.GetAllocator(), limit - live);
  const auto work = budget.GetAllocator();
  TensorMemoryPlan<T, wmk ? 4 : 2> layout;
  Buffer<T> values;
  Buffer<std::size_t> columns, occupied_index, electronic_index;
  NDArray<const T, 2> c;
  context.Match(occupied, 0, 0);
  context.MatchWords(std::array<std::uint64_t, 6>{
      as<std::uint64_t>(backend), wmk, resident.size(), occupied_only, partial,
      trace_closed});
  context.Validate([&] {
    ArrayRequire(!trace_closed || (!wmk && !occupied_only && trace_closed <= o),
                 ArrayErrorCode::kLayout);
    ArrayRequire(!partial || (!wmk && !occupied_only && mol.coulomb),
                 ArrayErrorCode::kLayout);
    if (!resident.empty()) {
      const auto pairs = PairCount(frame.dimension / 2, PairKind::kSymmetric);
      ArrayRequire(!kDirac && resident.size() == ArrayMultiply(pairs, pairs),
                   ArrayErrorCode::kShape);
    }
    ArrayRequire(reference.Report().converged &&
                     !reference.Report().energy_corrected &&
                     reference.Channels() == 1 &&
                     reference.Identity() == hf.Identity() &&
                     mol.state_hash == hf.Molecule().View().state_hash &&
                     frame == model.MakeFrame(mol),
                 ArrayErrorCode::kLayout);
    ValidateCIColumns(occupied, {}, n);
    if constexpr (kDirac) {
      const auto speed = Model::kDiracOptions.light_speed;
      ArrayRequire(!trial || trial->LightSpeed() == speed,
                   ArrayErrorCode::kLayout);
      RkbSCFOrbitals::ValidateRank(frame, n);
      auto electronic = AllocateSolverBuffer<std::size_t>(work, n / 2);
      RkbSCFOrbitals::ElectronicColumnsInto(reference.Energies(), speed,
                                            electronic.Span());
      for (auto column : occupied) {
        ArrayRequire(std::ranges::binary_search(electronic.Span(), column),
                     ArrayErrorCode::kLayout);
      }
      if constexpr (wmk) {
        columns = std::move(electronic);
        electronic_index = AllocateSolverBuffer<std::size_t>(work, n);
        std::ranges::fill(electronic_index.Span(), extent);
        for (auto i = 0UZ; i < extent; ++i) {
          electronic_index.Span()[columns.Span()[i]] = i;
        }
      }
    }
    c = trial ? trial->Coefficients(reference) : reference.Coefficients();
    c = c.SliceAxis(1, NDArraySlice::Range(0, n));
    if constexpr (wmk) {
      layout.Add(std::array{extent, extent});
      layout.Add(std::array{extent, extent, o, o});
      layout.Add(std::array{extent, o, extent, o});
      layout.Add(std::array{extent, o, o, extent});
      if constexpr (!kDirac) {
        columns = AllocateSolverBuffer<std::size_t>(work, extent);
        std::iota(columns.Span().begin(), columns.Span().end(), 0UZ);
      }
      occupied_index = AllocateSolverBuffer<std::size_t>(work, n);
      std::ranges::fill(occupied_index.Span(), o);
      for (auto i = 0UZ; i < o; ++i) {
        occupied_index.Span()[occupied[i]] = i;
      }
    } else {
      layout.Add(std::array{o, n});
      layout.Add(std::array{o, n, o, o});
    }
  });
  const auto version = MCSCFMixedVersion(reference, c);
  const auto symmetry = reference.PointGroupState();
  std::array<std::uint64_t, BasisDigest{}.size()> words{};
  std::ranges::copy(version.identity, words.begin());
  context.MatchWords(words);
  const auto coulomb_scale = [&] {
    if constexpr (kDirac) {
      return MCSCFFittedDiracScale(mol, model);
    } else {
      return model.CoulombScale();
    }
  }();
  if constexpr (wmk) {
    if (occupied_only && o && o < n && coulomb_scale != 0.) {
      TensorMemoryPlan<T, 2> small;
      small.Add(std::array{o, o});
      small.Add(std::array{o, o, o, o});
      if (context.AgreePrepared([&] {
            values = context.AllocateBuffer<T>(work, small.elements);
            return true;
          })) {
        const NDArray<T, 2> h(small.Bind(values.Span(), 0), {o, o});
        const NDArray<T, 4> g(small.Bind(values.Span(), 1), {o, o, o, o});
        if (TryMCSCFSpinorCoulombInto<false>(
                molecule, backend, version, c, occupied, coulomb_scale, g, {},
                {}, budget, context, {}, {}, {}, resident, nullptr,
                kDirac ? &frame : nullptr)) {
          context.Validate([&] {
            MCSCFMixedOneBodyInto<true>(
                reference.Hcore(),
                AO2MOSelection<T>{frame, version, c, occupied}, h, work);
          });
          columns = {};
          std::forward<Use>(consume)(
              version, MCSCFWMKIntegrals<T>{h.AsConst(),
                                            g.AsConst(),
                                            {},
                                            {},
                                            occupied_index.Span(),
                                            o,
                                            occupied_index.Span()});
          return;
        }
      }
      values = {};
    }
  }
  if constexpr (wmk && !kDirac) {
    const auto scalar = c.shape()[0] / 2;
    const auto ao_pairs = PairCount(scalar, PairKind::kSymmetric);
    const auto half_bytes = ArrayProduct(std::array{ao_pairs, n, n, sizeof(T)});
    // The fitted transform needs no AO half tensor. When there is room
    // for the two response maps, reuse the three native Coulomb panels.
    const bool full_fit = mol.coulomb && !symmetry.RequiresTimeReversal() &&
                          layout.Bytes() <= budget.AvailableBytes() / 3;
    const bool prefer_packed =
        !full_fit &&
        (layout.Bytes() > budget.AvailableBytes() ||
         half_bytes > budget.AvailableBytes() -
                          std::min(layout.Bytes(), budget.AvailableBytes()) ||
         (n > 32 && o && n / o >= 4) || n > 128);
    if (o && c.shape()[0] >= 14 && model.CoulombScale() != 0. &&
        (backend == GtoBackend::kLibcint || backend == GtoBackend::kMd) &&
        context.MaxCount(prefer_packed)) {
      const auto v = n - o;
      const std::array same_shape{o, o, PairCount(n, PairKind::kSymmetric)};
      const std::array mixed_shape{o, o, 2UZ,
                                   PairCount(v, PairKind::kSymmetric)};
      const auto compact = MCSCFWMKSpinorPairs::Layout(n, o);
      Buffer<T> storage;
      Buffer<std::size_t> external;
      if (context.AgreePrepared([&] {
            if (compact.Bytes() > budget.AvailableBytes() ||
                (!mol.coulomb && resident.empty() &&
                 ArrayProduct(std::array{ao_pairs, ao_pairs, sizeof(double)}) >
                     budget.AvailableBytes() - compact.Bytes())) {
              return false;
            }
            storage = context.AllocateBuffer<T>(work, compact.elements);
            external = AllocateSolverBuffer<std::size_t>(work, v);
            auto next = 0UZ;
            for (auto i = 0UZ; i < n; ++i) {
              if (occupied_index.Span()[i] >= o) {
                external.Span()[next++] = i;
              }
            }
            return true;
          })) {
        const NDArray<T, 2> one(compact.Bind(storage.Span(), 0), {n, n});
        const NDArray<T, 3> same(compact.Bind(storage.Span(), 1), same_shape);
        const NDArray<T, 4> mixed(compact.Bind(storage.Span(), 2), mixed_shape);
        if (TryMCSCFSpinorCoulombInto<true>(
                molecule, backend, version, c, occupied, model.CoulombScale(),
                {}, {}, {}, budget, context, same, mixed, external.Span(),
                resident, &symmetry)) {
          context.Validate([&] {
            MCSCFMixedOneBodyInto(
                reference.Hcore(),
                AO2MOSelection<T>{frame, version, c, columns.Span()}, one,
                work);
            for (auto k = 0UZ; k < v; ++k) {
              occupied_index.Span()[external.Span()[k]] = o + k;
            }
          });
          columns = {};
          external = {};
          const MCSCFWMKSpinorPairs pairs{same.AsConst(), mixed.AsConst()};
          std::forward<Use>(consume)(version,
                                     MCSCFWMKIntegrals<T>{one.AsConst(),
                                                          {},
                                                          {},
                                                          {},
                                                          occupied_index.Span(),
                                                          o,
                                                          {},
                                                          false,
                                                          &pairs});
          return;
        }
      }
    }
  }
  const bool overwrite = mol.coulomb && mol.coulomb->Rank() &&
                         coulomb_scale != 0. &&
                         (wmk || partial || context.Size() == 1);
  context.Validate([&] {
    values = overwrite
                 ? context.AllocateBuffer<T, BufferInitialization::kOverwrite>(
                       work, layout.elements)
                 : context.AllocateBuffer<T>(work, layout.elements);
  });
  const NDArray<T, 2> h(layout.Bind(values.Span(), 0),
                        {wmk ? extent : o, extent});
  const NDArray<T, 4> g(layout.Bind(values.Span(), 1),
                        {wmk ? extent : o, extent, o, o});
  NDArray<T, 4> cross, opposite;
  if constexpr (wmk) {
    cross = {layout.Bind(values.Span(), 2), {extent, o, extent, o}};
    opposite = {layout.Bind(values.Span(), 3), {extent, o, o, extent}};
  }
  context.Validate([&] {
    const AO2MOSelection<T> selected{
        frame, version, c,
        wmk ? std::span<const std::size_t>(columns.Span()) : occupied};
    if (!partial || context.Rank() == 0) {
      MCSCFMixedOneBodyInto<wmk && kDirac>(reference.Hcore(), selected, h,
                                           work);
    } else if (overwrite) {
      FillInto(h, T{});
    }
  });
  const auto two_body = [&] {
    std::array<Buffer<SpinorMOPair>, wmk ? 4 : 1> pairs;
    std::array<SpinorMOPairBlock, wmk ? 3 : 1> blocks{};
    const auto fill_pairs = [&](auto indices, bool fixed_left,
                                bool fixed_right) {
      const auto nr = fixed_right ? o : extent;
      for (auto i = 0UZ; i < indices.size(); ++i) {
        const auto p = i / nr, q = i % nr;
        const auto orbital = [&](auto j, bool fixed) {
          if (fixed) {
            return occupied[j];
          }
          if constexpr (wmk) {
            return columns.Span()[j];
          }
          return j;
        };
        indices[i] = {orbital(p, fixed_left), orbital(q, fixed_right), i};
      }
      return indices;
    };
    const auto bind = [](auto bra, auto ket, auto dest) {
      return SpinorMOPairBlock{
          bra, ket, dest.template Reshape<2>({bra.size(), ket.size()})};
    };
    if constexpr (wmk) {
      const auto make_pairs = [&](std::size_t slot, bool fixed_left,
                                  bool fixed_right) {
        pairs[slot] = AllocateSolverBuffer<SpinorMOPair>(
            work,
            ArrayMultiply(fixed_left ? o : extent, fixed_right ? o : extent));
        return fill_pairs(pairs[slot].Span(), fixed_left, fixed_right);
      };
      const auto ket = make_pairs(0, true, true);
      const auto full = make_pairs(1, false, false);
      const auto left = make_pairs(2, false, true);
      const auto right = make_pairs(3, true, false);
      blocks = {bind(full, ket, g), bind(left, left, cross),
                bind(left, right, opposite)};
    } else {
      const auto rows = ArrayMultiply(o, n), cols = ArrayMultiply(o, o);
      pairs[0] =
          AllocateSolverBuffer<SpinorMOPair>(work, ArraySizeAdd(rows, cols));
      blocks[0] = bind(fill_pairs(pairs[0].Span().first(rows), true, false),
                       fill_pairs(pairs[0].Span().last(cols), true, true), g);
    }
    const auto rows = ArrayMultiply(wmk ? extent : o, extent);
    const auto cols = ArrayMultiply(wmk ? extent : o, o);
    const JKTaskRange tasks{as<std::size_t>(context.Rank()), kMaxAllocation,
                            as<std::size_t>(context.Size())};
    auto local = context.Local();
    const auto transform = [&]<class Plan>(const Plan& plan, double scale) {
      using Workspace = SpinorMOIntegralWorkspace<Plan>;
      auto external = molecule.ResourceOwner()->ReserveExternalBytes(
          Workspace::JKBinding::ExternalPayloadBytes(plan));
      const auto execution = JKContractionPolicy(
          JKAlgorithm::kDirect, GtoSymmetry::kS1, 1, context.Policy());
      Workspace workspace(plan, n, 1, work, execution, scale,
                          SpinorMOIntegralLayout::kDensityPairs, rows, cols);
      const auto& policy = context.Policy();
      const EinsumExecutionPolicy contractions{
          policy.mode == ExecutionMode::kSerial ? 1 : policy.max_threads,
          policy.mode == ExecutionMode::kOuterParallel ? EinsumThreading::kBatch
                                                       : EinsumThreading::kAuto,
          policy.blas};
      workspace.PairBlocksInto(frame, c, blocks, tasks, &contractions);
    };
    GtoRequest request(backend, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    request.schwarz_cutoff = 0.;
    const auto caller = ArrayMultiply(
        ArraySizeAdd(c.Size(),
                     ArraySizeAdd(g.Size(),
                                  ArraySizeAdd(cross.Size(), opposite.Size()))),
        sizeof(T));
    const auto provider_limit = ArraySizeAdd(budget.AvailableBytes(), caller);
    if constexpr (kDirac) {
      const auto weights = model.CouplingCoefficients();
      const RkbJKPlan plan(mol, request, JKAlgorithm::kDirect,
                           RkbHamiltonian<Model::kDiracOptions>{}, work, local,
                           provider_limit, weights[0], weights[1]);
      transform(plan, 1.);
    } else if (const auto scale = model.CoulombScale(); scale != 0.) {
      const JKPlan<T> plan(mol, request, JKAlgorithm::kDirect, GtoSymmetry::kS1,
                           work, local, provider_limit);
      transform(plan, scale);
    } else {
      FillInto(g, T{});
      if constexpr (wmk) {
        FillInto(cross, T{});
        FillInto(opposite, T{});
      }
    }
    local.Close();
  };
  bool transformed = false;
  auto output = g;
  if (g.Size() && coulomb_scale != 0.) {
    if constexpr (!wmk) {
      output = g.template Reshape<4>({o, o, o, n}).TransposeView({2, 3, 0, 1});
      if (mol.coulomb && (partial || context.Size() == 1)) {
        context.Validate([&] {
          columns = AllocateSolverBuffer<std::size_t>(work, n);
          std::iota(columns.Span().begin(), columns.Span().end(), 0UZ);
        });
        const AO2MOSelection<T> full{frame, version, c, columns.Span()};
        transformed = TryMCSCFMixedFittedInto(
            context, mol, occupied, full, coulomb_scale,
            g.template Reshape<4>({o, o, o, n}), budget, trace_closed);
        columns = {};
      }
    }
    if (!transformed) {
      transformed = TryMCSCFSpinorCoulombInto<wmk>(
          molecule, backend, version, c, occupied, coulomb_scale, output, cross,
          opposite, budget, context, {}, {}, {},
          kDirac ? std::span<const double>{} : resident,
          kDirac ? nullptr : &symmetry, kDirac ? &frame : nullptr,
          kDirac ? columns.Span() : std::span<const std::size_t>{});
      if (partial && transformed && context.Rank() != 0) {
        FillInto(g, T{});
      }
    }
  }
  if (g.Size() && !transformed) {
    ArrayRequire(resident.empty(), ArrayErrorCode::kWorkspace);
    // A failed fit may have written only a prefix. The direct fallback sums
    // local contributions and needs a defined zero on every rank.
    if (overwrite) {
      FillInto(g, T{});
      if constexpr (wmk) {
        FillInto(cross, T{});
        FillInto(opposite, T{});
      }
    }
    std::exception_ptr failure;
    try {
      two_body();
    } catch (...) {
      failure = std::current_exception();
    }
    context.Validate([&] {
      if (failure) {
        std::rethrow_exception(failure);
      }
    });
    if (context.Size() > 1) {
      context.Sum(g.Storage());
      if (partial && context.Rank() != 0) {
        FillInto(g, T{});
      }
      if constexpr (wmk) {
        context.Sum(cross.Storage());
        context.Sum(opposite.Storage());
      }
    }
  }
  if constexpr (wmk) {
    std::forward<Use>(consume)(
        version, MCSCFWMKIntegrals<T>{h.AsConst(), g.AsConst(), cross.AsConst(),
                                      opposite.AsConst(), occupied_index.Span(),
                                      o, electronic_index.Span()});
  } else {
    std::forward<Use>(consume)(version, h.AsConst(),
                               (transformed ? output : g).AsConst());
  }
}

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_INTEGRALS_HPP
