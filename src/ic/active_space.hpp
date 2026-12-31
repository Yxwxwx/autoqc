#ifndef AUTOQC_IC_ACTIVE_SPACE_HPP
#define AUTOQC_IC_ACTIVE_SPACE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <span>
#include <utility>
#include <vector>

#include "ic/driver.hpp"
#include "ic/integrals.hpp"
#include "ic/iteration.hpp"
#include "ic/metric.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"

namespace autoqc {

struct ICActiveSpaceReport {
  std::size_t blocks = 0, largest_block = 0;
  double min_eigenvalue = 0, max_eigenvalue = 0, largest_dropped = 0,
         smallest_kept = 0, gram_defect = 0, max_null_rhs = 0;
};

template <LapackScalar T>
struct ICActiveBasis {
  explicit ICActiveBasis(std::pmr::memory_resource* r) : tuples(r) {}
  std::size_t d_raw = 0, r = 0, n_tuples = 0, offset = 0;
  std::pmr::vector<ICExternalTuple> tuples;
  Buffer<T> transform, source;
  Buffer<double> spec;
  ICActiveSpaceReport report;
  NDArray<const T, 2> Transform() const {
    return {transform.Span(), {d_raw, r}};
  }
};

template <LapackScalar T>
ICIterationMemory ICPlanActiveIteration(const ICMOIntegrals<T>& ints,
                                        const ICReference<T>& ref,
                                        ICIntegralDemand demand,
                                        const ICIterationOptions& opts,
                                        std::size_t limit, Allocator allocator,
                                        bool full_overlap = false,
                                        bool prepaid_frame = false) {
  const auto blocks = ICLargestActiveBlocks(
      ints, ref, opts.use_symmetry && !full_overlap, allocator);

  std::size_t worker = 0;
  if constexpr (!std::same_as<T, double>) {
    const bool fock = demand == ICIntegralDemand::kCASPT2;
    worker = ICSpinorActiveWorkerBytes(ints.dims.n_active, true, !fock, fock);
  }
  return ICIterationPreflight<T>(
      ints.dims, ref.n_states, demand,
      ICResolveRDMLayout<T>(opts.rdm_layout, ints.dims.n_active), limit,
      opts.storage, blocks, 0, worker, prepaid_frame);
}

// The external tuple multiplies every row by the same character. It does
// not change the partition of S or the active operator for that tuple.
template <LapackScalar T, class Adjust = std::nullptr_t>
void ICBuildActiveBasis(ICActiveBasis<T>& basis, ICPreparedBundle<T>& bundle,
                        std::size_t c, ICSpaceDimensions dims,
                        ICTransitionStore<T>& store,
                        const ICPrepareFlags<>& flags,
                        const ICMetricOptions& options, Allocator allocator,
                        ExecutionContext* context, Adjust adjust = nullptr) {
  auto& blk = bundle.classes[c];
  const auto md = blk.TotalActDim(), states = blk.n_model;
  const auto metric_threads =
      context ? ThreadingFor(context->Policy()).outer_threads : 1;
  basis.d_raw = md;
  basis.n_tuples = blk.n_tuples;
  if (!md || !blk.n_tuples) {
    return;
  }

  std::array<std::size_t, 8> counts{};
  std::array<std::size_t, 9> offsets{};
  Buffer<std::size_t> order;
  Buffer<std::uint8_t> groups;
  CollectivePhase(context, [&] {
    order = AllocateSolverBuffer<std::size_t>(allocator, md);
    groups = AllocateSolverBuffer<std::uint8_t>(allocator, md);
    std::ranges::fill(groups.Span(), std::uint8_t{});
    if (flags.use_symmetry_blocking && bundle.has_state_symmetry) {
      counts = ICActiveSectorCounts<T>(c, dims, bundle.symmetry,
                                       bundle.state_irreps.Span(),
                                       groups.Span(), allocator);

    } else {
      counts[0] = md;
    }
  });
  const bool multiple =
      std::ranges::count_if(counts, [](auto k) { return k > 0; }) > 1;
  bool fallback =
      multiple &&
      (!store.CanSplit(c, blk, flags, groups.Span()) ||
       (flags.need_dyall &&
        !ICRespectsSectors<T>({bundle.active_h_ref.Span(), {states, states}},
                              bundle.state_irreps.Span(),
                              bundle.state_irreps.Span())));
  if (multiple && context && context->Size() > 1) {
    fallback = context->MaxCount(fallback) != 0;
  }
  if (fallback) {
    // A failed sector check invalidates the split solve's memory bound.
    CollectivePhase(context, [&] {
      const auto restore =
          blk.metric.Size()
              ? 0UZ
              : ArrayMultiply(ArrayMultiply(md, md), 2 * sizeof(T));
      const auto leakage =
          ArrayMultiply(ArrayMultiply(blk.n_tuples, states), sizeof(double));
      const auto needed =
          ArraySizeAdd(ICMetricSpace<T>::PeakBytes(md, options.refine_gram),
                       ArraySizeAdd(restore, leakage));
      ArrayRequire(needed <= allocator.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
    });
    counts = {};
    counts[0] = md;
    std::ranges::fill(groups.Span(), std::uint8_t{});
  }
  basis.report.blocks = as<std::size_t>(
      std::ranges::count_if(counts, [](auto k) { return k > 0; }));
  offsets = ICOrderActiveRows(counts, groups.Span(), order.Span());
  groups = {};
  if (basis.report.blocks == 1) {
    store.LoadClass(bundle, c, flags);
  }
  std::array<Buffer<T>, 8> transforms;
  std::array<Buffer<double>, 8> spectra;
  // Sum squared leakage per source column across sectors before applying
  // the same absolute/relative criterion as the original full-class check.
  Buffer<double> leakage;
  bool any_dropped = false;
  CollectivePhase(context, [&] {
    leakage = AllocateSolverBuffer<double>(allocator,
                                           ArrayMultiply(blk.n_tuples, states));
    std::ranges::fill(leakage.Span(), 0.);
  });
  for (std::size_t g = 0; g < 8; ++g) {
    const auto n = offsets[g + 1] - offsets[g];
    if (!n) {
      continue;
    }
    const auto rows = order.Span().subspan(offsets[g], n);
    Buffer<T> s, h;
    CollectivePhase(context, [&] {
      if (n == md) {
        s = std::move(blk.metric);
        h = std::move(flags.need_dyall ? blk.dyall_active : blk.active_fock);
      } else {
        const auto nn = ArrayMultiply(n, n);
        s = AllocateSolverBuffer<T>(allocator, nn);
        h = AllocateSolverBuffer<T>(allocator, nn);
      }
    });
    const NDArray<T, 2> sm(s.Span(), {n, n}), hm(h.Span(), {n, n});
    if (n != md) {
      store.LoadActiveBlock(bundle, c, flags, rows, sm, hm);
    }
    CollectivePhase(context, [&] {
      const BlasThreadScope threads(ICMetricBlasThreads(context, n));
      auto metric = ICMetricSpace<T>::Build(sm.AsConst(), allocator, allocator,
                                            options, metric_threads);
      const auto k = metric.KeptDimension();
      const auto& diag = metric.Diagnostics();
      auto& rep = basis.report;
      if (!rep.largest_block) {
        rep.min_eigenvalue = diag.min_eigenvalue;
        rep.max_eigenvalue = diag.max_eigenvalue;
      }
      rep.largest_block = std::max(rep.largest_block, n);
      rep.min_eigenvalue = std::min(rep.min_eigenvalue, diag.min_eigenvalue);
      rep.max_eigenvalue = std::max(rep.max_eigenvalue, diag.max_eigenvalue);
      rep.gram_defect = std::max(rep.gram_defect, diag.orthonormality_defect);
      if (diag.dropped_dimension) {
        rep.largest_dropped =
            any_dropped
                ? std::max(rep.largest_dropped, diag.largest_dropped_eigenvalue)
                : diag.largest_dropped_eigenvalue;
        any_dropped = true;
      }
      if (k &&
          (!basis.r || diag.smallest_kept_eigenvalue < rep.smallest_kept)) {
        rep.smallest_kept = diag.smallest_kept_eigenvalue;
      }
      if (metric.DroppedDimension()) {
        auto column = AllocateSolverBuffer<T>(allocator, n);
        for (std::size_t t = 0; t < blk.n_tuples; ++t) {
          for (std::size_t j = 0; j < states; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
              column.Data()[i] =
                  blk.source.Data()[(t * md + rows[i]) * states + j];
            }
            const auto norm = metric.NullSpaceRhsNorm(
                NDArray<const T, 2>(column.Span(), {n, 1}));
            leakage.Data()[t * states + j] += norm * norm;
          }
        }
      }
      if (!k) {
        return;
      }
      basis.r = ArraySizeAdd(basis.r, k);
      if constexpr (std::same_as<Adjust, std::nullptr_t>) {
        s = {};
      }
      auto x = std::move(metric).TakeTransform();
      metric = {};
      const NDArray<const T, 2> xv(x.Span(), {n, k});
      auto projected = AllocateSolverBuffer<T>(allocator, k * k);
      const NDArray<T, 2> proj(projected.Span(), {k, k});
      // The extended congruence is useful only for a poorly conditioned small
      // metric.
      if (rep.max_eigenvalue / rep.smallest_kept > 1e7 && n <= 256) {
        ICMetricExtendedCongruenceInto(xv, hm.AsConst(), xv, proj, allocator,
                                       metric_threads);
      } else {
        auto hx = AllocateSolverBuffer<T>(allocator, n * k);
        NDArray<T, 2> tmp(hx.Span(), {n, k});
        MatmulInto(hm.AsConst(), xv, tmp);
        MatmulInto(xv.Adjoint(), tmp.AsConst(), proj);
      }
      h = {};
      if constexpr (!std::same_as<Adjust, std::nullptr_t>) {
        adjust(rows, sm.AsConst(), xv, proj);
        s = {};
      }
      for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = i; j < k; ++j) {
          const auto v =
              T{0.5} * (proj.At({i, j}) + ArrayConjugate(proj.At({j, i})));
          proj.At({i, j}) = v;
          proj.At({j, i}) = ArrayConjugate(v);
        }
      }
      auto z = AllocateSolverBuffer<T>(allocator, k * k);
      spectra[g] = AllocateSolverBuffer<double>(allocator, k);
      const auto ws = EighWorkspace<T>(k);
      auto sw = AllocateSolverBuffer<T>(allocator, ws.scalar);
      auto rw = AllocateSolverBuffer<double>(allocator, ws.real);
      auto iw = AllocateSolverBuffer<int>(allocator, ws.integer);
      const NDArray<T, 2> zv(z.Span(), {k, k});
      ArrayRequire(
          EighInto(proj.AsConst(), NDArray<double, 1>(spectra[g].Span(), {k}),
                   zv,
                   LapackWorkspace<T>{sw.Span(), rw.Span(), iw.Span()}) == 0,
          ArrayErrorCode::kBackend);
      transforms[g] = AllocateSolverBuffer<T>(allocator, n * k);
      MatmulInto(xv, zv.AsConst(), NDArray<T, 2>(transforms[g].Span(), {n, k}));
    });
  }
  CollectivePhase(context, [&] {
    blk.metric = {};
    blk.active_fock = {};
    blk.dyall_active = {};
    const auto r = basis.r;
    if (basis.report.blocks == 1) {
      // A single populated irrep need not be the identity irrep.
      for (std::size_t g = 0; g < 8; ++g) {
        if (spectra[g].Size()) {
          basis.transform = std::move(transforms[g]);
          basis.spec = std::move(spectra[g]);
        }
      }
    } else {
      basis.transform =
          AllocateSolverBuffer<T>(allocator, ArrayMultiply(md, r));
      basis.spec = AllocateSolverBuffer<double>(allocator, r);
      std::ranges::fill(basis.transform.Span(), T{});
      for (std::size_t g = 0, col = 0; g < 8; ++g) {
        const auto k = spectra[g].Size();
        if (!k) {
          continue;
        }
        std::ranges::copy(spectra[g].Span(), basis.spec.Data() + col);
        for (std::size_t j = offsets[g]; j < offsets[g + 1]; ++j) {
          std::ranges::copy(
              transforms[g].Span().subspan((j - offsets[g]) * k, k),
              basis.transform.Data() + order.Data()[j] * r + col);
        }
        col += k;
        transforms[g] = {};
      }
    }
    // A retained one-dimensional metric has no null space. Its projection
    // scales the whole external class, without a 1x1 GEMM per tuple.
    if (md == 1 && r == 1) {
      basis.source = std::move(blk.source);
      const auto scale = ArrayConjugate(basis.transform.Data()[0]);
      if (scale != T{1}) {
        const NDArray<T, 1> values(basis.source.Span(), {basis.source.Size()});
        CopyInto(values.AsConst(), values, scale);
      }
      return;
    }
    basis.source =
        AllocateSolverBuffer<T>(allocator, ArrayMultiply(leakage.Size(), r));
    for (std::size_t t = 0; t < blk.n_tuples; ++t) {
      const NDArray<const T, 2> rhs(
          blk.source.Span().subspan(t * md * states, md * states),
          {md, states});
      for (std::size_t j = 0; j < states; ++j) {
        const auto v = std::sqrt(leakage.Data()[t * states + j]);
        basis.report.max_null_rhs = std::max(basis.report.max_null_rhs, v);
        if (flags.need_active_fock && v > options.null_rhs_tolerance) {
          double norm = 0;
          for (std::size_t i = 0; i < md; ++i) {
            norm += std::norm(rhs.At({i, j}));
          }
          ArrayRequire(
              v <= options.null_rhs_tolerance * std::max(1., std::sqrt(norm)),
              ArrayErrorCode::kNumeric);
        }
      }
      if (r) {
        MatmulInto(basis.Transform().Adjoint(), rhs,
                   NDArray<T, 2>(
                       basis.source.Span().subspan(t * r * states, r * states),
                       {r, states}));
      }
    }
    blk.source = {};
  });
}

}  // namespace autoqc
#endif  // AUTOQC_IC_ACTIVE_SPACE_HPP
