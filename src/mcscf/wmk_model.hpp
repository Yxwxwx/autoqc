#ifndef AUTOQC_MCSCF_WMK_MODEL_HPP
#define AUTOQC_MCSCF_WMK_MODEL_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/fitting.hpp"
#include "ao2mo/plan.hpp"
#include "ci/integrals.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/wmk.hpp"
#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "scf/soscf.hpp"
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

namespace autoqc {

// Group (j,k) by the i rows required by (ib|jk). Closed diagonals and
// active pairs use all i, then closed k uses i=k, then active k uses active i.
constexpr std::size_t MCSCFTraceColumn(std::size_t t, std::size_t o,
                                       std::size_t c) {
  const auto a = o - c, pairs = c + a * a;
  if (t < c) {
    return t * (o + 1);
  }
  if (t < pairs) {
    return (c + (t - c) / a) * o + c + (t - c) % a;
  }
  t -= pairs;
  if (t < c * (o - 1)) {
    const auto k = t / (o - 1), j = t % (o - 1);
    return (j + (j >= k)) * o + k;
  }
  t -= c * (o - 1);
  return (t % c) * o + c + t / c;
}

// A WMK trial needs only the closed-shell traces and the active quartet.
template <bool spatial, LapackScalar T, class ERI>
double MCSCFActiveHamiltonianInto(NDArray<const T, 2> h,
                                  std::span<const std::size_t> occupied,
                                  double classical_energy,
                                  NDArray<T, 2> active_h,
                                  NDArray<T, 4> active_g, ERI eri) {
  const auto o = occupied.size(), a = active_h.shape()[0];
  ArrayRequire(o <= h.shape()[1] && a <= o && h.shape()[0] == o &&
                   active_h.shape()[1] == a &&
                   std::ranges::equal(active_g.shape(), std::array{a, a, a, a}),
               ArrayErrorCode::kShape);
  ArrayRequire(std::isfinite(classical_energy), ArrayErrorCode::kNumeric);
  ValidateCIColumns(occupied, {}, h.shape()[1]);
  ArrayCheckOutput(active_h, active_g, h);
  ArrayCheckOutput(active_g, h);
  ArrayCheckScratch(occupied, active_h, active_g);
  const auto core = o - a;
  const auto constant = CINormalOrderClosedInto<spatial>(
      active_h, core, 0, core, T(classical_energy),
      [&](auto p, auto q) { return h.At({p, occupied[q]}); }, eri);
  for (auto p = 0UZ; p < a; ++p) {
    for (auto q = 0UZ; q < a; ++q) {
      for (auto r = 0UZ; r < a; ++r) {
        for (auto s = 0UZ; s < a; ++s) {
          active_g.At({p, q, r, s}) =
              eri(core + p, core + q, core + r, core + s);
        }
      }
    }
  }
  return std::real(constant);
}

// Exact and WMK model frames share the same inactive-vacuum convention.
// The occupied list is closed first, then active, each in its physical order.
template <bool spatial, LapackScalar T>
double MCSCFNormalOrderInto(NDArray<const T, 2> h, NDArray<const T, 4> g,
                            std::span<const std::size_t> occupied,
                            double classical_energy, NDArray<T, 2> active_h,
                            NDArray<T, 4> active_g) {
  const auto o = occupied.size();
  ArrayRequire(std::ranges::equal(g.shape(), std::array{o, h.shape()[1], o, o}),
               ArrayErrorCode::kShape);
  ArrayCheckOutput(active_h, g);
  ArrayCheckOutput(active_g, g);
  return MCSCFActiveHamiltonianInto<spatial>(
      h, occupied, classical_energy, active_h, active_g,
      [&](auto p, auto q, auto r, auto s) {
        return g.At({p, occupied[q], r, s});
      });
}

// Independent active-space contractions can round equivalent real
// chemists' integrals differently. Validate the orbit before projecting it.
inline void MCSCFProjectRealERI(NDArray<double, 4> g, bool fold_pairs = false) {
  const auto n = g.shape()[0];
  ArrayRequire(std::ranges::equal(g.shape(), std::array{n, n, n, n}),
               ArrayErrorCode::kShape);
  for (auto p = 0UZ; p < n; ++p) {
    for (auto q = 0UZ; q <= p; ++q) {
      for (auto r = 0UZ; r <= p; ++r) {
        for (auto s = 0UZ; s <= (r == p ? q : r); ++s) {
          const std::array orbit{
              std::array{p, q, r, s}, std::array{q, p, r, s},
              std::array{p, q, s, r}, std::array{q, p, s, r},
              std::array{r, s, p, q}, std::array{r, s, q, p},
              std::array{s, r, p, q}, std::array{s, r, q, p}};
          std::array<double, 8> values{};
          auto next = values.begin();
          for (const auto& [i, j, k, l] : orbit) {
            *next++ = g.At({i, j, k, l});
          }
          // Bit 2 exchanges the pairs, and bits 0 and 1 reverse each pair.
          bool valid = true;
          for (auto i = 0UZ; i < values.size(); ++i) {
            valid &=
                CIHamiltonianView<double>::Equal(values[i], values[i ^ 4]) &&
                CIHamiltonianView<double>::Equal(values[i], values[i ^ 3]);
          }
          const auto canonical = values.front();
          // The graph folds p,q only on exact equality. Leave a genuine
          // fourfold orbit alone even if the caller can use folded pairs.
          if (valid &&
              (!fold_pairs || !std::ranges::all_of(values, [&](double v) {
                return CINativeWithinRoundoff(canonical, v);
              }))) {
            continue;
          }
          double correction = 0.;
          for (const auto value : values) {
            ArrayRequire(CINativeWithinRoundoff(canonical, value),
                         ArrayErrorCode::kNumeric);
            correction += (value - canonical) / values.size();
          }
          const auto common = canonical + correction;
          for (const auto& [i, j, k, l] : orbit) {
            g.At({i, j, k, l}) = common;
          }
        }
      }
    }
  }
}

inline void MCSCFProjectSpinorERI(NDArray<std::complex<double>, 4> g) {
  using T = std::complex<double>;
  const auto n = g.shape()[0];
  ArrayRequire(std::ranges::equal(g.shape(), std::array{n, n, n, n}),
               ArrayErrorCode::kShape);
  const auto entry = [&](const std::array<std::size_t, 4>& indices) -> T& {
    const auto [p, q, r, s] = indices;
    return g.At({p, q, r, s});
  };
  for (auto p = 0UZ; p < n; ++p) {
    for (auto q = 0UZ; q < n; ++q) {
      for (auto r = 0UZ; r < n; ++r) {
        for (auto s = 0UZ; s < n; ++s) {
          const std::array pqrs{p, q, r, s}, rspq{r, s, p, q};
          const std::array qpsr{q, p, s, r}, srqp{s, r, q, p};
          if (std::min({rspq, qpsr, srqp}) < pqrs) {
            continue;
          }
          const auto a = entry(pqrs), b = entry(rspq);
          const auto c = std::conj(entry(qpsr)), d = std::conj(entry(srqp));
          ArrayRequire(CINativeWithinRoundoff(a, b) &&
                           CINativeWithinRoundoff(a, c) &&
                           CINativeWithinRoundoff(a, d),
                       ArrayErrorCode::kNumeric);
          if (CIHamiltonianView<T>::Equal(a, b) &&
              CIHamiltonianView<T>::Equal(a, c) &&
              CIHamiltonianView<T>::Equal(b, d) &&
              CIHamiltonianView<T>::Equal(c, d)) {
            continue;
          }
          auto mean = CINativeMean(CINativeMean(a, b), CINativeMean(c, d));
          if (pqrs == qpsr || pqrs == srqp) {
            mean = T{mean.real()};
          }
          entry(pqrs) = entry(rspq) = mean;
          entry(qpsr) = entry(srqp) = std::conj(mean);
        }
      }
    }
  }
}

// Build the compact second-order active Hamiltonian, or its directional
// derivative. Scratch is the occupied square and quartet in local order.
template <bool spatial, bool derivative = false, LapackScalar T>
double MCSCFWMKActiveInto(
    MCSCFWMKIntegrals<T> source, std::span<const std::size_t> occupied,
    std::span<std::size_t> local, NDArray<const T, 2> delta, double classical,
    NDArray<T, 2> occupied_h, NDArray<T, 4> occupied_g, NDArray<T, 2> active_h,
    NDArray<T, 4> active_g,
    NDArray<const std::type_identity_t<T>, 2> direction = {}) {
  const auto n = source.occupied_index.size();
  ArrayRequire(occupied.size() == local.size() &&
                   occupied.size() == source.occupied &&
                   std::ranges::equal(delta.shape(), std::array{n, n}),
               ArrayErrorCode::kShape);
  ValidateCIColumns(occupied, {}, n);
  for (auto i = 0UZ; i < occupied.size(); ++i) {
    ArrayRequire(source.occupied_index[occupied[i]] == i,
                 ArrayErrorCode::kLayout);
  }
  ArrayCheckScratch(local, occupied_h, occupied_g, active_h, active_g,
                    source.one, source.same, source.cross, source.opposite,
                    delta, direction);
  ArrayCheckScratch(occupied, occupied_h, occupied_g, active_h, active_g);
  ArrayCheckScratch(source.occupied_index, occupied_h, occupied_g, active_h,
                    active_g);
  ArrayCheckScratch(source.electronic_index, occupied_h, occupied_g, active_h,
                    active_g);
  for (auto mapping :
       {occupied, source.occupied_index, source.electronic_index}) {
    ArrayRequire(!ArrayRangesOverlap(mapping.data(), mapping.size_bytes(),
                                     local.data(), local.size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  ArrayCheckOutput(occupied_h, occupied_g, source.one, source.same,
                   source.cross, source.opposite);
  ArrayCheckOutput(occupied_g, source.one, source.same, source.cross,
                   source.opposite);
  if (source.packed) {
    source.packed->CheckOutput(occupied_h);
    source.packed->CheckOutput(occupied_g);
    source.packed->CheckOutput(active_h);
    source.packed->CheckOutput(active_g);
  }
  std::iota(local.begin(), local.end(), 0UZ);
  MCSCFWMKTransformInto<derivative>(
      occupied, delta,
      [&](const auto& p) { return source.OneBody(p[0], p[1]); }, occupied_h,
      direction);
  MCSCFWMKTransformInto<derivative>(
      occupied, delta, [&](const auto& p) { return source.ERI(p); }, occupied_g,
      direction);
  return MCSCFNormalOrderInto<spatial>(
      occupied_h.AsConst(), occupied_g.AsConst(), local,
      derivative ? 0. : classical, active_h, active_g);
}

// Hellmann–Feynman contraction for an exact active state of the current
// model. The derivative matrices include the derivative of the closed core.
template <LapackScalar T>
double MCSCFWMKExpectation(double core, NDArray<const T, 2> one,
                           NDArray<const T, 4> two, NDArray<const T, 2> d1,
                           NDArray<const T, 4> d2) {
  const auto a = one.shape()[0];
  ArrayRequire(one.shape()[1] == a &&
                   std::ranges::equal(d1.shape(), one.shape()) &&
                   std::ranges::equal(two.shape(), std::array{a, a, a, a}) &&
                   std::ranges::equal(d2.shape(), two.shape()),
               ArrayErrorCode::kShape);
  T value(core);
  for (auto p = 0UZ; p < a; ++p) {
    for (auto q = 0UZ; q < a; ++q) {
      value += one.At({p, q}) * d1.At({q, p});
      for (auto r = 0UZ; r < a; ++r) {
        for (auto s = 0UZ; s < a; ++s) {
          value += .5 * two.At({p, q, r, s}) * d2.At({q, s, p, r});
        }
      }
    }
  }
  ArrayRequire(SolverFinite(value) && std::abs(std::imag(value)) <=
                                          1e-10 * std::max(1., std::abs(value)),
               ArrayErrorCode::kNumeric);
  return std::real(value);
}

// All operations below use one macro frame. The fixed-density Hessian
// includes the chart's second differential as well as the two-leg model.
template <bool spatial, LapackScalar T, class Chart,
          bool complete_occupied = false>
class MCSCFWMKModel {
 public:
  static constexpr std::size_t kActivePairLimit = 32;
  static constexpr std::size_t kExtendedActivePairLimit = 128;

  struct Plan {
    TensorMemoryPlan<T, 14> data;
    TensorMemoryPlan<std::size_t, 3> indices;
    constexpr Plan(std::size_t r, std::size_t o, std::size_t electronic,
                   std::size_t coordinates, std::size_t rotation) {
      ArrayRequire(o <= r && electronic <= r, ArrayErrorCode::kShape);
      for (auto i = 0; i < 5; ++i) {
        data.Add(std::array{r, r});
      }
      data.Add(std::array{o, r});
      data.Add(std::array{o, r, o, o});
      data.Add(std::array{r, o});
      data.Add(std::array{o, o});
      data.Add(std::array{o, o, o, o});
      data.Add(std::array{rotation});
      for (auto i = 0; i < 3; ++i) {
        data.Add(std::array{coordinates});
      }
      indices.Add(std::array{o});
      indices.Add(std::array{ArraySizeAdd(o, 1)});
      indices.Add(std::array{ArraySizeAdd(ArrayMultiply(o, r), electronic)});
    }
    constexpr std::size_t Bytes() const {
      return ArraySizeAdd(data.Bytes(), indices.Bytes());
    }
  };

  static Plan Workspace(const Chart& chart, std::size_t r, std::size_t o,
                        std::size_t electronic) {
    return Plan(r, o, electronic, chart.Coordinates(),
                std::max({chart.RotateVjpWorkspaceElements(r),
                          chart.RotateJvpWorkspaceElements(r),
                          chart.RotateVjpJvpWorkspaceElements(r)}));
  }

  MCSCFWMKModel(const Chart& chart, MCSCFWMKIntegrals<T> panels,
                std::span<const std::size_t> occupied, Allocator allocator,
                ExecutionContext* context = nullptr)
      : chart_(chart),
        panels_(panels),
        occupied_(occupied),
        r_(panels.occupied_index.size()),
        o_(occupied.size()),
        context_(context) {
    ArrayRequire(panels_.electronic_index.empty() ||
                     panels_.electronic_index.size() == r_,
                 ArrayErrorCode::kLayout);
    if (panels_.packed) {
      const auto& [same, mixed] = *panels_.packed;
      ArrayRequire(
          o_ <= r_ && panels_.occupied == o_ &&
              panels_.electronic_index.empty() &&
              std::ranges::equal(panels_.one.shape(), std::array{r_, r_}) &&
              std::ranges::equal(
                  same.shape(),
                  std::array{o_, o_, PairCount(r_, PairKind::kSymmetric)}) &&
              std::ranges::equal(
                  mixed.shape(),
                  std::array{o_, o_, 2UZ,
                             PairCount(r_ - o_, PairKind::kSymmetric)}),
          ArrayErrorCode::kShape);
      ArrayRequire(same.IsContiguous() && !same.IsConjugated() &&
                       mixed.IsContiguous() && !mixed.IsConjugated(),
                   ArrayErrorCode::kLayout);
      for (auto p = 0UZ; p < r_; ++p) {
        const auto i = panels_.occupied_index[p];
        ArrayRequire(i < r_ && (i >= o_ || occupied_[i] == p),
                     ArrayErrorCode::kLayout);
      }
      for (auto i = 0UZ; i < o_; ++i) {
        ArrayRequire(
            occupied_[i] < r_ && panels_.occupied_index[occupied_[i]] == i,
            ArrayErrorCode::kLayout);
      }
    }
    const auto plan = Workspace(chart_, r_, o_, panels_.one.shape()[0]);
    ArrayRequire(plan.Bytes() <= allocator.AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    layout_ = plan.data;
    data_ = AllocateSolverBuffer<T>(allocator, layout_.elements);
    indices_ =
        AllocateSolverBuffer<std::size_t>(allocator, plan.indices.elements);
    local_ = plan.indices.Bind(indices_.Span(), 0);
    offsets_ = plan.indices.Bind(indices_.Span(), 1);
    rows_ = plan.indices.Bind(indices_.Span(), 2);
    electronic_columns_ = rows_.last(panels.one.shape()[0]);
    std::iota(local_.begin(), local_.end(), 0UZ);
    FillInto(Square(0), T{});
    for (auto p = 0UZ; p < r_; ++p) {
      Square(0).At({p, p}) = T{1};
    }
    std::ranges::fill(Part(11), T{});
  }

  bool TryPrepareActivePairs(Allocator allocator, std::size_t byte_limit) {
    const auto n = panels_.one.shape()[0];
    if (panels_.packed || !o_ || o_ > n || !panels_.cross.Size() ||
        (spatial && !panels_.real_coulomb_pair_symmetry) ||
        !panels_.same.IsContiguous() || panels_.same.IsConjugated()) {
      return false;
    }
    for (auto i = 0UZ; i < o_; ++i) {
      const auto p = occupied_[i];
      ArrayRequire(
          p < r_ && Electronic(p) < n && panels_.occupied_index[p] == i,
          ArrayErrorCode::kLayout);
    }
    ArrayRequire(
        n <= r_ && std::ranges::equal(panels_.one.shape(), std::array{n, n}) &&
            std::ranges::equal(panels_.same.shape(),
                               std::array{n, n, o_, o_}) &&
            std::ranges::equal(panels_.cross.shape(),
                               std::array{n, o_, n, o_}) &&
            (spatial || std::ranges::equal(panels_.opposite.shape(),
                                           std::array{n, o_, o_, n})),
        ArrayErrorCode::kShape);
    std::ranges::fill(electronic_columns_, r_);
    for (auto p = 0UZ; p < r_; ++p) {
      if (const auto i = Electronic(p); i < n) {
        const auto j = panels_.occupied_index[p];
        ArrayRequire(
            electronic_columns_[i] == r_ && (j >= o_ || occupied_[j] == p),
            ArrayErrorCode::kLayout);
        electronic_columns_[i] = p;
      }
    }
    ValidateCIColumns(electronic_columns_, {}, r_);
    // Both spinor exchange panels can be contracted in native order.
    const auto plain = [](auto v) {
      return v.IsContiguous() && !v.IsConjugated();
    };
    active_layout_ = {};
    const bool native =
        !spatial && plain(panels_.cross) && plain(panels_.opposite);
    if (native && r_ / 2 >= n) {
      active_ready_ = true;
      return true;
    }
    const auto rr = native ? 0UZ : ArrayMultiply(n, n),
               oo = ArrayMultiply(o_, o_);
    active_layout_.Add(std::array{rr, oo});
    active_layout_.Add(std::array{spatial ? 0UZ : rr, oo});
    active_layout_.Add(std::array{r_ / 2 >= n ? 0UZ : n, o_, oo});
    if (active_layout_.Bytes() > byte_limit) {
      return false;
    }
    auto storage = AllocatePanel(allocator, active_layout_.elements);
    if (!storage) {
      return false;
    }
    active_data_ = std::move(storage).Value();
    if (native) {
      active_ready_ = true;
      return true;
    }
    const auto pack = [&](auto src, auto slot) {
      const NDArray<T, 4> out(active_layout_.Bind(active_data_.Span(), slot),
                              {n, n, o_, o_});
      PanelRows(n, [&](auto i) {
        const auto r = NDArraySlice::Range(i, i + 1);
        CopyInto(src.SliceAxis(0, r), out.SliceAxis(0, r));
      });
    };
    pack(panels_.cross.TransposeView({0, 2, 1, 3}), 0);
    if constexpr (!spatial) {
      pack(panels_.opposite.TransposeView({0, 3, 1, 2}), 1);
    }
    active_ready_ = true;
    return true;
  }

  bool TryPrepareMixedGemm(Allocator allocator, std::size_t byte_limit) {
    if constexpr (kSCFRealCoordinates<Chart>) {
      if (panels_.packed) {
        return PreparePaired(allocator, byte_limit);
      }
    }
    if constexpr (kIdentityChart && !kSCFRealCoordinates<Chart>) {
      // Electronic response maps live on the local ket range.
      const auto n = panels_.one.shape()[0];
      const bool internal =
          !spatial && !panels_.packed && n && n <= r_ / 2 && OccupiedOnly() &&
          panels_.occupied_index.data() == panels_.electronic_index.data();
      const bool electronic =
          internal ||
          (active_ready_ &&
           (spatial ? panels_.real_coulomb_pair_symmetry && n == r_
                    : (n == r_ ||
                       (!panels_.electronic_index.empty() && n * 2 == r_))));
      if ((panels_.packed || electronic) && context_ &&
          (electronic || n <= kExtendedActivePairLimit) &&
          (o_ <= 16 || (electronic && !spatial)) && o_ &&
          as<std::size_t>(context_->Size()) <= n) {
        const auto [first, count] = LocalKets(*context_);
        if (internal) {
          std::ranges::copy(occupied_, electronic_columns_.begin());
        }
        if constexpr (!spatial) {
          if (electronic && !PrepareResponseIndices(allocator, byte_limit)) {
            return false;
          }
        }
        const auto block =
            response_indices_.Size()
                ? ArrayMultiply(response_offsets_[first + count] -
                                    response_offsets_[first],
                                response_cols_.size())
                : ArrayProduct(std::array{count, o_, o_, n});
        constexpr auto kMaps = spatial ? 1UZ : 2UZ;
        const auto width =
            response_indices_.Size() ? response_cols_.size() : n * o_;
        if (width > BlasCapabilities::kIntegerLimit / kMaps) {
          ReleaseMixedGemm();
          return false;
        }
        const auto capacity = !block ? 0UZ
                                     : std::min(panels_.packed ? 5UZ : kMaps,
                                                byte_limit / sizeof(T) / block);
        if (capacity < kMaps) {
          ReleaseMixedGemm();
          return false;
        }
        // Two maps depend on the frozen density. Three optional integral
        // blocks depend only on the current orbital frame and ket partition.
        auto data =
            AllocatePanel(allocator, (capacity >= 5 ? 5 : kMaps) * block);
        if (!data && capacity >= 5) {
          data = AllocatePanel(allocator, 2 * block);
        }
        if (!data) {
          ReleaseMixedGemm();
          return false;
        }
        response_ = std::move(data).Value();
        response_ready_ = false;
        if (response_.Size() == 5 * block) {
          context_->ForEach(kShiftedLegs.size() * count, [&](auto job,
                                                             WorkerContext) {
            const auto axis = job / count, k = job % count;
            PackLeg(kShiftedLegs[axis], first + k, PreparedLeg(axis, k, count));
          });
        }
        return true;
      }
    }
    if (panels_.packed || (!spatial && r_ > 64) || o_ > 16 || !o_ ||
        !panels_.electronic_index.empty() || !panels_.same.IsContiguous() ||
        panels_.same.IsConjugated() ||
        (spatial && !panels_.real_coulomb_pair_symmetry)) {
      return false;
    }
    // Each row fixes the first pair and one member of the right pair.
    const auto rows = ArrayMultiply(o_, ArrayMultiply(r_, o_));
    TensorMemoryPlan<T, 4> layout;
    layout.Add(std::array{rows, r_});
    layout.Add(std::array{spatial ? 0UZ : rows, r_});
    layout.Add(std::array{rows, o_});
    layout.Add(std::array{r_, o_});
    if (layout.Bytes() > byte_limit) {
      return false;
    }
    auto storage = Buffer<T>::CreateForOverwrite(allocator, layout.elements);
    if (!storage) {
      return false;
    }
    mixed_layout_ = layout;
    mixed_data_ = std::move(storage).Value();
    const auto bra = MixedBlock(0, {rows, r_});
    const auto ket = MixedBlock(1, {spatial ? 0UZ : rows, r_});
    for (auto p = 0UZ; p < o_; ++p) {
      for (auto b = 0UZ; b < r_; ++b) {
        for (auto s = 0UZ; s < o_; ++s) {
          const auto row = (p * r_ + b) * o_ + s;
          for (auto t = 0UZ; t < r_; ++t) {
            bra.At({row, t}) = panels_.ERI({occupied_[p], b, t, occupied_[s]});
            if constexpr (!spatial) {
              ket.At({row, t}) =
                  panels_.ERI({occupied_[p], b, occupied_[s], t});
            }
          }
        }
      }
    }
    return true;
  }

  bool ReleaseMixedGemm() {
    const bool prepared =
        mixed_data_.Size() || paired_.Size() || response_.Size();
    response_ = {};
    response_indices_ = {};
    response_rows_ = response_cols_ = response_offsets_ = {};
    response_ready_ = false;
    paired_ = {};
    mixed_data_ = {};
    return prepared;
  }

  static constexpr auto FittedWorkspace(std::size_t n, std::size_t o,
                                        std::size_t a, std::size_t aux) {
    ArrayRequire(a && a < o && o <= n, ArrayErrorCode::kShape);
    const auto c = o - a, rows = ArrayMultiply(2, aux);
    const auto pairs = ArraySizeAdd(c, ArrayMultiply(a, a));
    TensorMemoryPlan<T, 3> plan;
    plan.Add(std::array{complete_occupied ? aux : rows, o, n}, alignof(T));
    plan.Add(std::array{rows, o, o}, alignof(T));
    plan.Add(
        std::array{o, ArraySizeAdd(n, o), std::max(pairs, ArrayMultiply(c, a))},
        alignof(T));
    return plan;
  }

  // Use the same trial scratch as the unfitted transform.
  // Keep one macro frame of B[Q,p,q] without displacing the AH workspace.
  bool TryPrepareFittedActive(ExecutionContext& context, MoleView mol,
                              AO2MOSelection<T> all, std::size_t active,
                              double scale, Allocator allocator,
                              std::size_t limit)
    requires(!spatial)
  {
    const auto n = panels_.one.shape()[0], o = o_;
    // When the active block dominates, use the full mixed transform.
    if (!active_ready_ || !active || active > o / 2 || !mol.coulomb ||
        scale == 0. ||
        (r_ != n && (r_ != 2 * n || panels_.electronic_index.empty()))) {
      return false;
    }
    ArrayRequire(all.frame.representation == AoRepresentation::kSpinor &&
                     all.frame.layout == (r_ == n ? AOFrameLayout::kNative
                                                  : AOFrameLayout::kRkb) &&
                     std::isfinite(scale),
                 ArrayErrorCode::kLayout);
    const auto aux = mol.coulomb->Rank();
    if (!aux ||
        FittedWorkspace(n, o, active, aux).elements > ActiveScratch(n).size()) {
      return false;
    }
    const auto ranks = as<std::size_t>(context.Size()),
               rank = as<std::size_t>(context.Rank());
    const auto offset = [&](auto p) { return PartitionOffset(aux, ranks, p); };
    const auto first = offset(rank), count = offset(rank + 1) - first;
    const auto square = ArrayMultiply(n, n);
    all.columns = electronic_columns_;
    Buffer<T> data;
    if (!context.AgreePrepared([&] {
          const auto size = ArrayMultiply(aux, square);
          if (size > limit / sizeof(T)) {
            return false;
          }
          auto memory = AllocatePanel(allocator, size);
          if (!memory) {
            return false;
          }
          data = std::move(memory).Value();
          if (!count) {
            return true;
          }
          const NDArray<T, 3> local(
              data.Span().subspan(first * square, count * square),
              {count, n, n});
          try {
            AO2MOFactorsInto(mol, all, all, local, allocator,
                             limit - data.Bytes(), PanelExecution(), T{},
                             first);
          } catch (const ArrayError& error) {
            if (error.Code() != ArrayErrorCode::kWorkspace) {
              throw;
            }
            return false;
          } catch (const std::bad_alloc&) {
            return false;
          }
          return true;
        })) {
      return false;
    }
    if (ranks > 1) {
      BudgetAllocator budget(allocator, limit - data.Bytes());
      ShareFittedRows(context, budget.GetAllocator(), data.Span(), 1,
                      data.Size(), [&](auto r) { return offset(r) * square; });
    }
    fitted_data_ = std::move(data);
    fitted_scale_ = scale;
    fitted_active_ = active;
    return true;
  }

  bool ReleaseActivePairs() {
    fitted_data_ = {};
    fitted_active_ = gradient_count_ = 0;
    active_data_ = {};
    return std::exchange(active_ready_, false);
  }

  bool TryPrepareFockContraction(Allocator allocator, std::size_t byte_limit,
                                 std::size_t active) {
    // A packed active transform can retain the three differentiated legs
    // for Gradient if the occupied quartet fits here until the RDM is ready.
    const auto count = std::max(MCSCFGeneralizedFockWorkspace(r_, active),
                                panels_.packed ? Part(9).size() : 0UZ);
    if (ArrayMultiply(count, sizeof(T)) > byte_limit) {
      return false;
    }
    auto values = Buffer<T>::CreateForOverwrite(allocator, count);
    if (!values) {
      return false;
    }
    fock_work_ = std::move(values).Value();
    return true;
  }

  bool ReleaseFockContraction() {
    const bool prepared = fock_work_.Size() != 0;
    fock_work_ = {};
    return prepared;
  }

  NDArray<const T, 2> Unitary() {
    // The chart rotates column pairs, so store each column contiguously.
    return Square(4).TransposeView({1, 0}).AsConst();
  }

  bool CanSplitActive() {
    if (active_ready_ && !spatial) {
      return context_ && context_->Size() > 1 &&
             as<std::size_t>(context_->Size()) <= panels_.one.shape()[0];
    }
    return panels_.packed && context_ && context_->Size() > 1 &&
           as<std::size_t>(context_->Size()) <= r_ &&
           fock_work_.Size() >= Part(9).size();
  }

  // A split evaluation returns additive core, Hamiltonian and gradient terms.
  double Active(NDArray<const T, 1> x, double classical, NDArray<T, 2> one,
                NDArray<T, 4> two, bool split = false) {
    if (fitted_data_.Size()) {
      ArrayRequire(one.shape()[0] == fitted_active_, ArrayErrorCode::kShape);
    }
    gradient_count_ = 0;
    gradient_columns_ = {};
    chart_.RotateInto(Square(0).AsConst(), x, Square(4).TransposeView({1, 0}));
    CopyInto(Unitary(), Square(1));
    for (auto p = 0UZ; p < r_; ++p) {
      Square(1).At({p, p}) -= T{1};
    }
    auto shift = PrepareShift(Square(1).AsConst());
    if (split) {
      ArrayRequire(CanSplitActive(), ArrayErrorCode::kLayout);
      const auto [first, count] = LocalKets(*context_);
      shift.first_ket = first;
      shift.ket_count = count;
      if (first) {
        classical = 0.;
      }
    }
    const NDArray<T, 2> h(Part(8), {o_, o_});
    const NDArray<T, 4> g(Part(9), {o_, o_, o_, o_});
    if (active_ready_ && (split || !shift.rows.empty())) {
      const auto n = panels_.one.shape()[0];
      const NDArray<T, 2> w(Part(7), {n, o_}), half(Part(5), {o_, n});
      for (auto i = 0UZ; i < n; ++i) {
        for (auto j = 0UZ; j < o_; ++j) {
          w.At({i, j}) = Unitary().At({electronic_columns_[i], occupied_[j]});
        }
      }
      MatmulInto(w.Adjoint(), panels_.one, half);
      if (!shift.first_ket) {
        MatmulInto(half.AsConst(), w.AsConst(), h);
      } else {
        FillInto(h, T{});
      }
      const auto element = [&](auto i, auto j, auto k, auto l) {
        return (shift.first_ket
                    ? T{}
                    : panels_.same.At({Electronic(occupied_[i]),
                                       Electronic(occupied_[j]), k, l})) +
               g.At({i, j, k, l}) + g.At({k, l, i, j}) +
               ArrayConjugate(g.At({j, i, l, k}) + g.At({l, k, j, i}));
      };
      if constexpr (complete_occupied) {
        if (!fitted_data_.Size() && n <= kExtendedActivePairLimit) {
          TryOccupiedTransform(shift, w, g, element);
        }
      }
      if (gradient_columns_.empty()) {
        ActiveTwoBody(shift, g);
      }
      ArrayCheckOutput(one, g);
      ArrayCheckOutput(two, g);
      if (complete_occupied &&
          (fitted_data_.Size() || !gradient_columns_.empty())) {
        // One free-ket strip can have a complex core. Pair it with its
        // adjoint before normal ordering to preserve the sum over strips.
        return MCSCFActiveHamiltonianInto<spatial>(
            h.AsConst(), local_, classical, one, two,
            [&](auto i, auto j, auto k, auto l) {
              const auto value = g.At({i, j, k, l});
              return split ? .5 * (value + ArrayConjugate(g.At({j, i, l, k})))
                           : value;
            });
      }
      return MCSCFActiveHamiltonianInto<spatial>(h.AsConst(), local_, classical,
                                                 one, two, element);
    }
    Transform<MCSCFWMKTransform::kActive>(shift, h, g);
    return MCSCFNormalOrderInto<spatial>(h.AsConst(), g.AsConst(), local_,
                                         classical, one, two);
  }

  // Optimize inactive–active rotations using the complete occupied-space
  // transform. No AO sweep or discarded cubic/quartic term enters this phase.
  double ActiveExactOccupied(NDArray<const T, 1> x, double classical,
                             NDArray<T, 2> one, NDArray<T, 4> two) {
    gradient_count_ = 0;
    chart_.RotateInto(Square(0).AsConst(), x, Square(4).TransposeView({1, 0}));
    const auto size = ArrayMultiply(o_, o_);
    const NDArray<T, 2> rotation(Part(1).first(size), {o_, o_});
    const NDArray<T, 2> h(Part(8), {o_, o_}), hp(Part(5).first(size), {o_, o_});
    const std::array shape{o_, o_, o_, o_};
    const NDArray<T, 4> g(Part(9), shape), gp(Part(6).first(g.Size()), shape);
    // Only an ordered occupied ket is already contiguous in the source.
    const bool ordered =
        !panels_.packed && panels_.occupied == o_ &&
        panels_.same.IsContiguous() && !panels_.same.IsConjugated() &&
        panels_.same.shape()[2] == o_ && panels_.same.shape()[3] == o_ &&
        std::ranges::all_of(local_, [&](auto i) {
          return occupied_[i] < r_ && panels_.occupied_index[occupied_[i]] == i;
        });
    PanelRows(o_, [&](auto p) {
      for (auto q = 0UZ; q < o_; ++q) {
        rotation.At({p, q}) = Unitary().At({occupied_[p], occupied_[q]});
        h.At({p, q}) = panels_.OneBody(occupied_[p], occupied_[q]);
        if (ordered) {
          const auto offset = panels_.same.Offset(std::array{
              Electronic(occupied_[p]), Electronic(occupied_[q]), 0UZ, 0UZ});
          std::copy_n(panels_.same.data() + offset, size,
                      g.data() + (p * o_ + q) * size);
          continue;
        }
        for (auto r = 0UZ; r < o_; ++r) {
          for (auto s = 0UZ; s < o_; ++s) {
            g.At({p, q, r, s}) = panels_.ERI(
                {occupied_[p], occupied_[q], occupied_[r], occupied_[s]});
          }
        }
      }
    });
    const auto u = rotation.AsConst();
    MCSCFWMKOccupiedLegInto(u, hp, h.AsConst(), 0);
    MCSCFWMKOccupiedLegInto(u, h, hp.AsConst(), 1);
    MCSCFWMKOccupiedLegInto(u, gp, g.AsConst(), 0, T{}, context_);
    MCSCFWMKOccupiedLegInto(u, g, gp.AsConst(), 2, T{}, context_);
    MCSCFWMKOccupiedLegInto(u, gp, g.AsConst(), 3, T{}, context_);
    MCSCFWMKOccupiedLegInto(u, g, gp.AsConst(), 1, T{}, context_);
    return MCSCFNormalOrderInto<spatial>(h.AsConst(), g.AsConst(), local_,
                                         classical, one, two);
  }

  void Gradient(NDArray<const T, 1> x, NDArray<const T, 2> d1,
                NDArray<const T, 4> d2, NDArray<T, 1> g,
                bool exact_occupied = false) {
    if (!exact_occupied && fitted_data_.Size() && gradient_count_) {
      ArrayRequire(d1.shape()[0] == fitted_active_, ArrayErrorCode::kShape);
    }
    if (exact_occupied) {
      const auto size = ArrayMultiply(o_, o_);
      PopulateSeed(NDArray<const T, 2>(Part(5).first(size), {o_, o_}),
                   NDArray<const T, 4>(Part(6).first(ArrayMultiply(size, size)),
                                       {o_, o_, o_, o_}),
                   d1, d2, Square(3), occupied_);
    } else if (gradient_count_ && !gradient_columns_.empty()) {
      const auto n = gradient_count_;
      PopulateSeed(NDArray<const T, 2>(Part(1), {o_, n}),
                   NDArray<const T, 4>(Part(6), {o_, n, o_, o_}), d1, d2,
                   Square(3), gradient_columns_);
    } else if (gradient_count_ && !panels_.electronic_index.empty()) {
      const auto n = gradient_count_;
      const auto range =
          NDArraySlice::Range(gradient_first_, gradient_first_ + n);
      PopulateSeed(NDArray<const T, 2>(Part(5), {o_, panels_.one.shape()[0]})
                       .SliceAxis(1, range),
                   NDArray<const T, 4>(Part(6), {o_, n, o_, o_}), d1, d2,
                   Square(3), electronic_columns_.subspan(gradient_first_, n));
    } else if (gradient_count_) {
      const auto range = NDArraySlice::Range(gradient_first_,
                                             gradient_first_ + gradient_count_);
      PopulateSeed(
          NDArray<const T, 2>(Part(5), {o_, r_}).SliceAxis(1, range),
          NDArray<const T, 4>(Part(6).first(o_ * gradient_count_ * o_ * o_),
                              {o_, gradient_count_, o_, o_}),
          d1, d2, Square(3), {}, false, gradient_first_);
    } else {
      Seed<false>(Square(1).AsConst(), d1, d2, Square(3));
    }
    FillInto(g, T{});
    auto base = Square(0).AsConst(), seed = Square(3).AsConst();
    if constexpr (std::same_as<Chart, SCFOrbitalChart>) {
      // Every Givens pair acts on identity columns. Rows outside their
      // support have zero derivative, including the RKB negative spectrum.
      auto first = r_, last = 0UZ;
      for (const auto& [p, q] : chart_.Pairs()) {
        first = std::min({first, p, q});
        last = std::max({last, p + 1, q + 1});
      }
      if (first < last) {
        const auto range = NDArraySlice::Range(first, last);
        base = base.SliceAxis(0, range);
        seed = seed.SliceAxis(0, range);
      }
    }
    chart_.RotateVjpInto(base, x, seed, g.Storage(), Part(10));
  }

  void Freeze(NDArray<const T, 2> d1, NDArray<const T, 4> d2,
              NDArray<const T, 1> x = {}) {
    const NDArray<T, 1> origin(Part(11), {chart_.Coordinates()});
    if (x.Size()) {
      CopyInto(x, origin);
      identity_origin_ = std::ranges::all_of(
          origin.Storage(), [](T value) { return value == T{}; });
      chart_.RotateInto(Square(0).AsConst(), x, Square(1));
      for (auto p = 0UZ; p < r_; ++p) {
        Square(1).At({p, p}) -= T{1};
      }
    } else {
      identity_origin_ = true;
      FillInto(origin, T{});
      FillInto(Square(1), T{});
    }
    Seed<false>(Square(1).AsConst(), d1, d2, Square(2));
    if constexpr (kIdentityChart && !kSCFRealCoordinates<Chart>) {
      response_ready_ = false;
      if (identity_origin_ && response_.Size()) {
        PrepareResponse(d1, d2);
        response_ready_ = true;
      }
    }
  }

  void Hessian(NDArray<const T, 1> q, NDArray<const T, 2> d1,
               NDArray<const T, 4> d2, NDArray<T, 1> bq,
               ExecutionContext* collective = nullptr) {
    const NDArray<const T, 1> origin(Part(11), {chart_.Coordinates()});
    const NDArray<T, 1> direction(Part(12), {chart_.Coordinates()}),
        adjoint(Part(13), {chart_.Coordinates()});
    CopyInto(q, direction);
    if constexpr (kIdentityChart) {
      if (identity_origin_ && r_ == chart_.Orbitals()) {
        IdentityHessian(direction.AsConst(), d1, d2, adjoint, collective);
        CopyInto(adjoint.AsConst(), bq);
        return;
      }
    }
    chart_.RotateJvpInto(Square(0).AsConst(), origin, direction.Storage(),
                         Square(1), Part(10));
    Seed<true>(Square(1).AsConst(), d1, d2, Square(3));
    FillInto(adjoint, T{});
    chart_.RotateVjpJvpInto(Square(0).AsConst(), origin, direction.Storage(),
                            Square(2).AsConst(), Square(3).AsConst(),
                            adjoint.Storage(), Part(10));
    CopyInto(adjoint.AsConst(), bq);
  }

  double OriginHessianDiagonal(std::size_t k, T unit, NDArray<const T, 2> d1,
                               NDArray<const T, 4> d2) const {
    ArrayRequire(k < chart_.Coordinates(), ArrayErrorCode::kBounds);
    return OriginCurvature(Rotations(k, unit), d1, d2);
  }

  double OriginHessianDiagonal(std::array<std::size_t, 2> pair, T z,
                               NDArray<const T, 2> d1,
                               NDArray<const T, 4> d2) const {
    return OriginCurvature(std::array{Rotation{pair, z}}, d1, d2);
  }

  double RealOriginHessianDiagonal(std::array<std::size_t, 2> pair,
                                   NDArray<const double, 2> d1,
                                   NDArray<const double, 4> d2)
    requires(spatial && std::same_as<T, double>)
  {
    return OriginHessianDiagonal(pair, 1., d1, d2);
  }

 private:
  struct Rotation {
    std::array<std::size_t, 2> pair;
    T value;
  };

  auto Rotations(std::size_t k, T unit) const {
    if constexpr (kSCFRealCoordinates<Chart>) {
      const auto member = [&](std::size_t row) {
        return Rotation{chart_.RotationPair(k, row),
                        chart_.RotationValue(k, row, unit)};
      };
      return std::array{member(0), member(1)};
    } else {
      return std::array{Rotation{chart_.Pairs()[k], unit}};
    }
  }

  // Partner rotations have disjoint columns, so their chart curvatures
  // add. Differentiate the Fock elements along BOTH to retain mixed ERI terms.
  template <std::size_t members>
  double OriginCurvature(const std::array<Rotation, members>& rotations,
                         NDArray<const T, 2> d1, NDArray<const T, 4> d2) const {
    ArrayRequire(identity_origin_, ArrayErrorCode::kLayout);
    for (const auto& [pair, z] : rotations) {
      ArrayRequire(SolverFinite(z), ArrayErrorCode::kNumeric);
      ArrayRequire(pair[0] < r_ && pair[1] < r_ && pair[0] != pair[1],
                   ArrayErrorCode::kBounds);
    }
    const auto a = d1.shape()[0];
    ArrayRequire(a <= o_ && d1.shape()[1] == a &&
                     std::ranges::equal(d2.shape(), std::array{a, a, a, a}),
                 ArrayErrorCode::kShape);
    const auto core = o_ - a;
    constexpr auto filling = spatial ? 2. : 1.;
    const auto fock = [&](std::size_t b, std::size_t column) -> T {
      const auto q = panels_.occupied_index[column];
      if (q >= o_) {
        return {};
      }
      // The free ket b is held fixed. A bra differential conjugates z.
      const auto leg = [&](auto p, bool bra, auto read) -> T {
        const auto k = occupied_[p];
        for (const auto& [pair, z] : rotations) {
          const auto [i, j] = pair;
          if (k == i) {
            return (bra ? ArrayConjugate(z) : z) * read(j);
          }
          if (k == j) {
            return -(bra ? z : ArrayConjugate(z)) * read(i);
          }
        }
        return {};
      };
      const auto eri = [&](auto p, auto r, auto s) {
        const auto u = occupied_[p], v = occupied_[r], w = occupied_[s];
        return leg(p, true, [&](auto t) { return panels_.ERI({t, b, v, w}); }) +
               leg(r, true, [&](auto t) { return panels_.ERI({u, b, t, w}); }) +
               leg(s, false, [&](auto t) { return panels_.ERI({u, b, v, t}); });
      };
      const auto one = [&](auto p) {
        auto value =
            leg(p, true, [&](auto t) { return panels_.OneBody(t, b); });
        for (auto k = 0UZ; k < core; ++k) {
          value += filling * eri(p, k, k) - eri(k, p, k);
        }
        return value;
      };
      T value{};
      if (q < core) {
        value = one(q);
        for (auto r = 0UZ; r < a; ++r) {
          for (auto s = 0UZ; s < a; ++s) {
            value += d1.At({s, r}) * (eri(q, core + r, core + s) -
                                      eri(core + r, q, core + s) / filling);
          }
        }
        value *= filling;
      } else {
        for (auto p = 0UZ; p < a; ++p) {
          value += d1.At({q - core, p}) * one(core + p);
        }
        for (auto p = 0UZ; p < a; ++p) {
          for (auto r = 0UZ; r < a; ++r) {
            for (auto s = 0UZ; s < a; ++s) {
              value += d2.At({q - core, s, p, r}) *
                       eri(core + p, core + r, core + s);
            }
          }
        }
      }
      return value;
    };
    const NDArray<const T, 2> seed(
        data_.Span().subspan(layout_.offsets[2], layout_.counts[2]), {r_, r_});
    double result = 0.;
    for (const auto& [pair, z] : rotations) {
      const auto [i, j] = pair;
      const auto left = -2. * std::real(ArrayConjugate(z) * fock(i, j)) -
                        std::norm(z) * std::real(seed.At({i, i}));
      const auto right = 2. * std::real(z * fock(j, i)) -
                         std::norm(z) * std::real(seed.At({j, j}));
      result += left + right;
    }
    ArrayRequire(std::isfinite(result), ArrayErrorCode::kNumeric);
    return result;
  }

  static constexpr bool kIdentityChart =
      (spatial && std::same_as<T, double> &&
       std::same_as<Chart, SCFOrbitalChart>) ||
      (!spatial && std::same_as<T, std::complex<double>> &&
       (std::same_as<Chart, SCFOrbitalChart> || kSCFRealCoordinates<Chart>));
  static constexpr std::array kShiftedLegs{0, 2, 3};

  bool OccupiedOnly() const {
    return !panels_.electronic_index.empty() && !panels_.cross.Size() &&
           panels_.one.shape()[0] == o_;
  }
  std::pair<std::size_t, std::size_t> LocalKets(
      const ExecutionContext& context) const {
    // Different ranks may evaluate different internal unit directions.
    if (OccupiedOnly()) {
      return {0, o_};
    }
    const auto ranks = as<std::size_t>(context.Size());
    const auto rank = as<std::size_t>(context.Rank());
    const auto n = panels_.one.shape()[0];
    const auto first = n * rank / ranks;
    return {first, n * (rank + 1) / ranks - first};
  }

  NDArray<T, 2> PreparedLeg(std::size_t axis, std::size_t ket,
                            std::size_t count) {
    const auto width = o_ * o_ * r_;
    const auto row = (2 + axis) * count + ket;
    return {response_.Span().subspan(row * width, width), {o_ * o_, r_}};
  }

  void PackLeg(int leg, std::size_t b, NDArray<T, 2> eri) const {
    if (!panels_.packed) {
      // View each differentiated leg in (b,i,j,t) order. Spinor pair
      // reversal requires conjugation even when both spaces have equal size.
      const auto source = [&] {
        if (leg == 0) {
          return panels_.same.TransposeView({1, 2, 3, 0});
        }
        if (!panels_.cross.Size()) {
          return leg == 2 ? panels_.same.TransposeView({1, 0, 3, 2})
                          : panels_.same.TransposeView({1, 0, 2, 3});
        }
        return leg == 2 && !spatial
                   ? panels_.opposite.Conjugate()
                   : panels_.cross.TransposeView({0, 1, 3, 2}).Conjugate();
      }();
      const auto n = panels_.one.shape()[0];
      ArrayRequire(
          eri.IsContiguous() &&
              std::ranges::equal(eri.shape(), std::array{o_ * o_, n}) &&
              std::ranges::equal(source.shape(), std::array{n, o_, o_, n}) &&
              b < n,
          ArrayErrorCode::kShape);
      PackRangeInto(source, b * eri.Size(), std::span(eri.data(), eri.Size()));
      return;
    }
    if constexpr (!spatial) {
      for (auto ij = 0UZ; ij < o_ * o_; ++ij) {
        PackSpinorPair(
            ij / o_, ij % o_, leg, b,
            NDArray<T, 2>(eri.Storage().subspan(ij * r_, r_), {1, r_}));
      }
    }
  }

  // At fixed density the three differentiated legs give two linear maps
  // dF[b,q] = A[b,q,p,t] conj(delta[t,p]) + B[b,q,p,t] delta[t,p].
  bool PrepareResponseIndices(Allocator allocator, std::size_t& byte_limit) {
    const auto n = panels_.one.shape()[0];
    // An identity-chart direction and its adjoint touch only the
    // generator pairs. Never remove rows of the undifferentiated seed.
    const auto w = o_ * n;
    const auto mask = rows_.first(w);
    std::ranges::fill(mask, 0UZ);
    const auto mark = [&](auto i, auto j) {
      const auto t = Electronic(i), q = panels_.occupied_index[j];
      if (t < n && q < o_) {
        mask[q * n + t] = 1;
      }
    };
    for (const auto& [i, j] : chart_.Pairs()) {
      mark(i, j);
      mark(j, i);
    }
    const auto m = as<std::size_t>(std::ranges::count(mask, 1UZ));
    // A small reduction cannot amortize gathering two dense products.
    if (!m || w < 16 || m > w - w / 8 || o_ < 2) {
      return true;
    }
    const auto length = ArraySizeAdd(2 * m, n + 1);
    if (length > byte_limit / sizeof(std::size_t)) {
      return false;
    }
    auto index = Buffer<std::size_t>::CreateForOverwrite(allocator, length);
    if (!index) {
      return false;
    }
    auto ids = index.Value().Span();
    auto starts = ids.last(n + 1);
    const auto ranks = as<std::size_t>(context_->Size());
    // Interleave kets to balance core and virtual rows across ranks.
    auto row = 0UZ, col = m, k = 0UZ;
    for (auto owner = 0UZ; owner < ranks; ++owner) {
      for (auto b = owner; b < n; b += ranks) {
        starts[k++] = row;
        for (auto q = 0UZ; q < o_; ++q) {
          if (mask[q * n + b]) {
            ids[row++] = b * o_ + q;
          }
        }
      }
    }
    starts[n] = row;
    for (auto t = 0UZ; t < w; ++t) {
      if (mask[t]) {
        ids[col++] = t;
      }
    }
    response_indices_ = std::move(index).Value();
    response_offsets_ = starts;
    response_rows_ = ids.first(m);
    response_cols_ = ids.subspan(m, m);
    byte_limit -= length * sizeof(std::size_t);
    return true;
  }

  void PrepareResponse(NDArray<const T, 2> d1, NDArray<const T, 4> d2) {
    const auto n = panels_.one.shape()[0], o = o_, oo = o * o,
               c = o - d1.shape()[0];
    const auto [first, count] = LocalKets(*context_);
    constexpr double filling = spatial ? 2. : 1.;
    const auto one = [&](auto q, auto p) {
      return q < c || p < c ? (q == p ? T{filling} : T{})
                            : d1.At({q - c, p - c});
    };
    // The inactive spinors form a determinant. Keep the actual active
    // two-body density even when it cannot be factorized into one-body terms.
    const auto two = [&](auto q, auto j, auto p, auto i) {
      if (std::min({q, j, p, i}) >= c) {
        return d2.At({q - c, j - c, p - c, i - c});
      }
      return one(q, p) * one(j, i) - one(q, i) * one(j, p) / filling;
    };
    const bool compressed = response_indices_.Size() != 0;
    const bool prepared = !compressed && response_.Size() == 5 * count * oo * n;
    // Inactive spinors are alternating by construction. Fold active indices
    // only for exact antisymmetry, including at repeated indices.
    const auto antisymmetric = [&] {
      const auto a = o - c;
      for (auto i = 0UZ; i < a; ++i) {
        for (auto j = 0UZ; j < a; ++j) {
          for (auto k = 0UZ; k < a; ++k) {
            for (auto l = 0UZ; l < a; ++l) {
              const auto v = d2.At({i, j, k, l});
              if (v != -d2.At({i, j, l, k}) || v != -d2.At({j, i, k, l})) {
                return false;
              }
            }
          }
        }
      }
      return true;
    };
    const bool alternating = !spatial && o > 1 && panels_.cross.Size() &&
                             !panels_.packed && !prepared && antisymmetric();
    for (auto axis = 0UZ; axis < kShiftedLegs.size(); ++axis) {
      const auto leg = kShiftedLegs[axis];
      if (alternating && leg == 2) {
        continue;
      }
      const bool skew = alternating && leg == 3;
      const auto dim = skew ? PairCount(o, PairKind::kAntisymmetric) : oo;
      const NDArray<T, 2> density(Part(9).first(dim * dim), {dim, dim});
      // A closed spinor contracts only with itself. Visit the allowed
      // columns directly when at least half the occupied space is closed.
      const bool sparse = o > 16 && o - c <= o / 2;
      // Core off-diagonal rows stay sparse. The remaining rows couple
      // only core diagonals and active pairs, a small dense square.
      const auto lanes = std::min(
          {count, compressed && n == r_ ? o / 2 : o,
           as<std::size_t>(ThreadingFor(context_->Policy()).outer_threads)});
      const auto active = o - c;
      const auto d = skew ? PairCount(active, PairKind::kAntisymmetric)
                          : c + active * active;
      // Both the weights and the per-lane panels fit in the expired quartet.
      const bool packed =
          sparse && active >= 8 && lanes &&
          d <= BlasCapabilities::kIntegerLimit &&
          (Part(9).size() - d * d) / (d * n) / 2 >= lanes &&
          context_->Policy().blas.concurrent_calls == BlasSupport::kSupported;
      const auto visit = [&](auto&& emit, bool preparing = false) {
        for (auto q = 0UZ, row = 0UZ; q < o; ++q) {
          for (auto p = 0UZ; p < (skew ? q : o); ++p, ++row) {
            const auto at = [&](auto i, auto j) {
              const auto col = skew ? i * (i - 1) / 2 + j : i * o + j;
              const auto v = leg == 0   ? two(q, j, p, i)
                             : leg == 2 ? two(q, j, i, p)
                                        : two(q, p, i, j);
              emit(row, col, v);
            };
            if (!sparse) {
              for (auto i = 0UZ; i < o; ++i) {
                for (auto j = 0UZ; j < (skew ? i : o); ++j) {
                  at(i, j);
                }
              }
            } else if (q != p && std::min(q, p) < c) {
              if (preparing) {
                continue;
              }
              // Off-diagonal rows with an inactive index have one
              // matching block, plus its exchange for the last leg.
              const auto block = [&](auto u, auto v) {
                for (auto i = std::min(u, c); i < (u < c ? u + 1 : o); ++i) {
                  for (auto j = std::min(v, c); j < (v < c ? v + 1 : o); ++j) {
                    at(i, j);
                  }
                }
              };
              if (leg == 3 && !skew && q > p) {
                block(p, q);
              }
              block(q, p);
              if (leg == 3 && !skew && q < p) {
                block(p, q);
              }
            } else {
              if (packed && !preparing) {
                continue;
              }
              // Remaining columns lie on the inactive diagonal or
              // in the complete active block, including general RDMs.
              if (!skew) {
                for (auto i = 0UZ; i < c; ++i) {
                  at(i, i);
                }
              }
              for (auto i = c; i < o; ++i) {
                for (auto j = c; j < (skew ? i : o); ++j) {
                  at(i, j);
                }
              }
            }
          }
        }
      };
      if (!sparse) {
        visit([&](auto row, auto col, T v) { density.At({row, col}) = v; });
      } else if (packed) {
        auto index = 0UZ;
        visit([&](auto, auto, T value) { density.data()[index++] = value; },
              true);
        ArrayRequire(index == d * d, ArrayErrorCode::kLayout);
      }
      context_->ForEach(lanes, [&](auto lane, WorkerContext) {
        const NDArray<T, 2> scratch(Part(6).subspan(lane * oo * n, dim * n),
                                    {dim, n});
        for (auto k = lane; k < count; k += lanes) {
          const auto ordinal = first + k;
          if (compressed &&
              response_offsets_[ordinal] == response_offsets_[ordinal + 1]) {
            continue;
          }
          const auto b = compressed
                             ? response_rows_[response_offsets_[ordinal]] / o
                             : ordinal;
          const auto eri = prepared ? PreparedLeg(axis, k, count) : scratch;
          if (skew) {
            for (auto i = 1UZ, ij = 0UZ; i < o; ++i) {
              for (auto j = 0UZ; j < i; ++j, ++ij) {
                for (auto t = 0UZ; t < n; ++t) {
                  eri.At({ij, t}) =
                      ArrayConjugate(panels_.cross.At({b, i, t, j}) -
                                     panels_.cross.At({b, j, t, i}));
                }
              }
            }
          } else if (alternating) {
            // Gamma(q,j,i,p) = -Gamma(q,j,p,i). One product covers legs 0
            // and 2.
            // Short t runs keep the transposed input and output lines live.
            constexpr auto tile = 8UZ;
            for (auto t0 = 0UZ; t0 < n; t0 += tile) {
              const auto end = std::min(t0 + tile, n);
              for (auto i = 0UZ; i < o; ++i) {
                for (auto j = 0UZ; j < o; ++j) {
                  auto* out = eri.data() + (i * o + j) * n;
                  for (auto t = t0; t < end; ++t) {
                    out[t] = panels_.same.At({t, b, i, j}) -
                             ArrayConjugate(panels_.opposite.At({b, i, j, t}));
                  }
                }
              }
            }
          } else if (!prepared) {
            PackLeg(leg, b, eri);
          }
          auto data =
              compressed
                  ? Part(6).subspan((lanes + lane) * oo * n, oo * n)
                  : response_.Span().subspan(
                        ((!spatial && leg == 3 ? count : 0) + k) * oo * n,
                        oo * n);
          const NDArray<T, 2> block(data, {oo, n});
          const NDArray<T, 2> product(block.Storage().first(dim * n), {dim, n});
          const bool add = (!compressed && leg == 2) || (spatial && leg != 0);
          if (sparse) {
            if (packed) {
              const NDArray<const T, 2> weights(Part(9).first(d * d), {d, d});
              const auto panel =
                  Part(9).subspan(d * d + lane * 2 * d * n, 2 * d * n);
              const NDArray<T, 2> x(panel.first(d * n), {d, n}),
                  y(panel.last(d * n), {d, n});
              // Traverse exactly the same rows as the weight builder.
              const auto copy = [&](T* dst, const T* src, bool gather) {
                auto pos = 0UZ;
                const auto run = [&](auto row, auto length) {
                  std::copy_n(src + (gather ? row : pos) * n, length * n,
                              dst + (gather ? pos : row) * n);
                  pos += length;
                };
                if (!skew) {
                  for (auto q = 0UZ; q < c; ++q) {
                    run(q * o + q, 1UZ);
                  }
                }
                for (auto q = c; q < o; ++q) {
                  run((skew ? q * (q - 1) / 2 : q * o) + c, (skew ? q : o) - c);
                }
              };
              copy(x.data(), eri.data(), true);
              if (add) {
                copy(y.data(), product.data(), true);
              }
              MatmulInto(weights, x.AsConst(), y, {}, T{1}, add ? T{1} : T{});
              copy(product.data(), y.data(), false);
            }
            // The plan guarantees contiguous rows. Keep the sparse summation
            // order, including the direct and exchange terms of the last leg.
            auto previous = dim;
            visit([&](auto row, auto col, T v) {
              const bool init = !add && row != previous;
              previous = row;
              auto* out = product.data() + row * n;
              if (v == T{}) {
                if (init) {
                  std::fill_n(out, n, T{});
                }
                return;
              }
              const auto* in = eri.data() + col * n;
              const auto update = [&]<bool assign>() {
                if (v == T{1} || v == T{-1}) {
                  const auto sign = v == T{1} ? 1. : -1.;
                  for (auto t = 0UZ; t < n; ++t) {
                    const T u = sign * in[t];
                    out[t] = assign ? u : u + out[t];
                  }
                } else {
                  for (auto t = 0UZ; t < n; ++t) {
                    const T u = v * in[t];
                    out[t] = assign ? u : u + out[t];
                  }
                }
              };
              if (init) {
                update.template operator()<true>();
              } else {
                update.template operator()<false>();
              }
            });
          } else {
            MatmulInto(density.AsConst(), eri.AsConst(), product, {}, T{1},
                       add ? T{1} : T{});
          }
          if (skew) {
            // Expand strict rows in reverse, without overwriting a live row.
            for (auto q = o; q-- > 1;) {
              const auto* row = block.data() + q * (q - 1) / 2 * n;
              std::copy_backward(row, row + q * n,
                                 block.data() + (q * o + q) * n);
            }
            for (auto q = 0UZ; q < o; ++q) {
              std::fill_n(block.data() + (q * o + q) * n, n, T{});
              for (auto p = 0UZ; p < q; ++p) {
                for (auto t = 0UZ; t < n; ++t) {
                  block.At({p * o + q, t}) = -block.At({q * o + p, t});
                }
              }
            }
          }
          if (!leg) {
            for (auto qp = 0UZ; qp < oo; ++qp) {
              const auto d = one(qp / o, qp % o);
              if (d != T{}) {
                for (auto t = 0UZ; t < n; ++t) {
                  block.At({qp, t}) += d * panels_.one.At({t, b});
                }
              }
            }
          }
          if (compressed) {
            const auto side = leg == 3 ? response_.Size() / 2 : 0UZ;
            for (auto r = response_offsets_[ordinal];
                 r < response_offsets_[ordinal + 1]; ++r) {
              auto* dst =
                  response_.Data() + side +
                  (r - response_offsets_[first]) * response_cols_.size();
              const auto* src = block.data() + (response_rows_[r] % o) * o * n;
              if (leg == 2) {
                for (auto u : response_cols_) {
                  *dst++ += src[u];
                }
              } else {
                for (auto u : response_cols_) {
                  *dst++ = src[u];
                }
              }
            }
          }
          if constexpr (!spatial) {
            // Freeze A conj(x) + B x in real coordinates once per density.
            if (leg == 3) {
              const auto width = compressed ? response_cols_.size() : o * n;
              const auto first_row = compressed ? response_offsets_[ordinal] -
                                                      response_offsets_[first]
                                                : k * o;
              const auto rows = compressed ? response_offsets_[ordinal + 1] -
                                                 response_offsets_[ordinal]
                                           : o;
              auto* a = response_.Data() + first_row * width;
              auto* imag =
                  a + (compressed ? response_.Size() / 2 : count * oo * n);
              for (auto u = 0UZ; u < rows * width; ++u) {
                const auto sum = a[u] + imag[u], difference = a[u] - imag[u];
                a[u] = {sum.real(), difference.imag()};
                imag[u] = {sum.imag(), -difference.real()};
              }
            }
          }
        }
      });
    }
  }

  void ApplyResponse(NDArray<const T, 2> delta, NDArray<T, 2> out) {
    gradient_count_ = 0;
    const auto [first, count] = LocalKets(*context_);
    const bool compressed = response_indices_.Size() != 0;
    const auto n = panels_.one.shape()[0], o = o_,
               width = compressed ? response_cols_.size() : o * n;
    const auto column = [&](auto t) {
      return panels_.packed ? t : electronic_columns_[t];
    };
    const auto ket = Part(7).first(width);
    for (auto i = 0UZ; i < width; ++i) {
      const auto u = compressed ? response_cols_[i] : i;
      ket[i] = delta.At({column(u % n), occupied_[u / n]});
    }
    FillInto(out, T{});
    const auto offset = compressed ? response_offsets_[first] : first * o;
    const auto num =
        compressed ? response_offsets_[first + count] - offset : count * o;
    const auto lanes = std::min(
        compressed ? num : count,
        as<std::size_t>(ThreadingFor(context_->Policy()).outer_threads));
    // Only electronic rows and occupied columns contribute to the tangent.
    const auto values = ArrayRealStorage(Part(6).first(width));
    const auto matrix = ArrayRealStorage(response_.Span());
    const auto x = ArrayRealStorage(ket);
    // Unit real/imaginary rotations touch at most two real columns.
    std::array<std::size_t, 2> cols{};
    auto used = 0UZ;
    for (auto i = 0UZ; i < x.size(); ++i) {
      if (x[i] != 0.) {
        if (used == cols.size()) {
          ++used;
          break;
        }
        cols[used++] = i;
      }
    }
    const NDArray<const double, 2> direction(x, {x.size(), 1});
    const auto compute = [&] {
      if (count != n) {
        std::ranges::fill(values, 0.);
      }
      context_->ForEach(lanes, [&](auto lane, WorkerContext) {
        const auto start =
            compressed ? lane * num / lanes : lane * count / lanes * o;
        const auto end = compressed ? (lane + 1) * num / lanes
                                    : (lane + 1) * count / lanes * o;
        const auto rows = end - start;
        for (auto side = 0UZ; side < (spatial ? 1UZ : 2UZ); ++side) {
          const NDArray<const double, 2> op(
              matrix.subspan((side * num + start) * x.size(), rows * x.size()),
              {rows, x.size()});
          const NDArray<double, 2> f(
              values.subspan(side * width + offset + start, rows), {rows, 1});
          if (used > cols.size()) {
            MatmulInto(op, direction, f);
          } else {
            for (auto i = 0UZ; i < rows; ++i) {
              const auto* row = op.data() + i * x.size();
              double value = 0.;
              for (auto k = 0UZ; k < used; ++k) {
                value += row[cols[k]] * x[cols[k]];
              }
              f.data()[i] = value;
            }
          }
        }
      });
    };
    if (count == n) {
      compute();
    } else {
      context_->Sum(values, compute);
    }
    for (auto i = 0UZ; i < width; ++i) {
      const auto u = compressed ? response_rows_[i] : i;
      auto& element = out.At({column(u / o), occupied_[u % o]});
      if constexpr (spatial) {
        element = 2 * values[i];
      } else {
        element = {2 * values[i], -2 * values[width + i]};
      }
    }
  }

  void IdentityHessian(NDArray<const T, 1> direction, NDArray<const T, 2> d1,
                       NDArray<const T, 4> d2, NDArray<T, 1> out,
                       ExecutionContext* collective)
    requires(kIdentityChart)
  {
    const auto prefix = Square(1);
    FillInto(prefix, T{});
    // Beyond this bound the seed columns vanish and no rotation has both
    // endpoints in the trailing square. Its adjoints are never read.
    auto bound = 0UZ;
    auto low = r_;
    auto a0 = r_, b0 = r_, rotations = 0UZ;
    for (auto p : occupied_) {
      low = std::min(low, p);
      bound = std::max(bound, p + 1);
    }
    for (auto k = 0UZ; k < chart_.Coordinates(); ++k) {
      for (const auto& [pair, z] : Rotations(k, direction.At({k}))) {
        const auto [i, j] = pair;
        ArrayRequire(SolverFinite(z), ArrayErrorCode::kNumeric);
        low = std::min(low, std::min(i, j));
        bound = std::max(bound, std::min(i, j) + 1);
        if (z != T{}) {
          ++rotations;
          a0 = i;
          b0 = j;
        }
        prefix.At({j, i}) = z;
        prefix.At({i, j}) = -ArrayConjugate(z);
      }
    }
    const auto seed = Square(2).AsConst();
    const auto tangent = Square(3);
    if (response_ready_ &&
        (collective == context_ || context_->Size() == 1 || OccupiedOnly())) {
      ApplyResponse(prefix.AsConst(), tangent);
    } else if (collective && panels_.packed && collective->Size() > 1 &&
               as<std::size_t>(collective->Size()) <= panels_.one.shape()[0]) {
      // Each ket contributes one disjoint row of the orbital differential.
      // Combine it before applying the second differential of the chart.
      const auto [first, count] = LocalKets(*collective);
      collective->Sum(tangent.Storage(), [&] {
        Seed<true>(prefix.AsConst(), d1, d2, tangent, first, count);
      });
    } else {
      Seed<true>(prefix.AsConst(), d1, d2, tangent);
    }
    const auto finite = [](T value) { return SolverFinite(value); };
    ArrayRequire(std::ranges::all_of(seed.Storage(), finite) &&
                     std::ranges::all_of(tangent.Storage(), finite),
                 ArrayErrorCode::kNumeric);
    // At identity, the chart JVP is a sum of generators. Remove the current
    // pair from the prefix while accumulating adjoints of the visited suffix.
    const auto pull = [&](const auto& pair, T z) {
      const auto [i, j] = pair;
      prefix.At({j, i}) = prefix.At({i, j}) = T{};
      T value;
      if constexpr (spatial) {
        // Keep the same pairwise rounding as RealOriginHessianDiagonal.
        value = (-tangent.At({i, j}) - z * seed.At({i, i})) +
                (tangent.At({j, i}) - z * seed.At({j, j}));
      } else {
        value = tangent.At({j, i}) - ArrayConjugate(tangent.At({i, j}));
        value -= (std::real(seed.At({i, i})) + std::real(seed.At({j, j}))) * z;
      }
      // For one generator only pairs sharing an endpoint see a prefix.
      if (rotations == 1 && i != a0 && i != b0 && j != a0 && j != b0) {
        ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
        return value;
      }
      if (z == T{} && (!panels_.IsElectronic(i) || !panels_.IsElectronic(j))) {
        return value;
      }
      const auto rows = std::max(i, j) < bound ? r_ : bound;
      for (auto p = low; p < rows; ++p) {
        const auto a = seed.At({p, i}), b = seed.At({p, j});
        value += a * ArrayConjugate(prefix.At({p, j})) -
                 ArrayConjugate(b) * prefix.At({p, i});
        if (z != T{}) {
          tangent.At({p, i}) -= z * b;
          tangent.At({p, j}) += ArrayConjugate(z) * a;
        }
      }
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
      return value;
    };
    for (auto k = chart_.Coordinates(); k-- > 0;) {
      if constexpr (kSCFRealCoordinates<Chart>) {
        double value = 0.;
        for (const auto& [pair, scale] : Rotations(k, T{1})) {
          value += scale.real() *
                   pull(pair, scale.real() * direction.At({k})).real();
        }
        out.At({k}) = value;
      } else {
        out.At({k}) = pull(chart_.Pairs()[k], direction.At({k}));
      }
    }
  }

  std::span<T> Part(std::size_t i) {
    return layout_.Bind(data_.Span(), i);
  }
  NDArray<T, 2> Square(std::size_t i) {
    return {Part(i), {r_, r_}};
  }
  EinsumExecutionPolicy PanelExecution() const {
    if (!context_) {
      return {};
    }
    const auto& policy = context_->Policy();
    return {policy.mode == ExecutionMode::kSerial ? 1 : policy.max_threads,
            EinsumThreading::kAuto, policy.blas};
  }

  static auto AllocatePanel(Allocator allocator, std::size_t count) {
    return Buffer<T>::template CreateParallel<BufferInitialization::kOverwrite>(
        allocator, count, 1);
  }

  template <class F>
  void PanelRows(std::size_t count, F&& work) {
    if (context_ && Part(6).size() >= 65536 &&
        context_->Policy().blas.concurrent_calls == BlasSupport::kSupported &&
        ThreadingFor(context_->Policy()).outer_threads > 1) {
      context_->ForEach(count, [&](auto i, WorkerContext) { work(i); });
    } else {
      for (auto i = 0UZ; i < count; ++i) {
        work(i);
      }
    }
  }

  // Differentiate the three legs other than the free ket. Pair exchange
  // exposes the third in opposite, simultaneous reversal the fourth in cross.
  void ElectronicLegs(NDArray<const T, 2> delta, std::size_t first,
                      std::size_t width, NDArray<T, 2> w, NDArray<T, 2> g,
                      NDArray<T, 2> mixed) {
    const auto n = panels_.one.shape()[0], oo = o_ * o_, all = n * oo;
    const auto range =
        NDArraySlice::Range(first * oo, first * oo + g.shape()[1]);
    for (auto i = 0UZ; i < o_; ++i) {
      for (auto t = 0UZ; t < n; ++t) {
        w.At({i, t}) =
            ArrayConjugate(delta.At({electronic_columns_[t], occupied_[i]}));
      }
    }
    const auto same = panels_.same.template Reshape<2>({n, all});
    MatmulInto(PanelExecution(), w.AsConst(), same.SliceAxis(1, range), g);
    if constexpr (!spatial) {
      if (!active_layout_.counts[0]) {
        // Coulomb pair exchange and simultaneous reversal give
        // (tj|bi) = (bi|tj), (tj|ib) = conj((bi|jt)).
        const auto block = n * o_;
        const auto tile = [block](auto panel, auto pair, auto rows, auto cols) {
          return NDArray<const T, 2>(
              panel.Storage().subspan(panel.Origin() + pair * block, block),
              {rows, cols});
        };
        PanelRows(width, [&](auto b) {
          for (auto i = 0UZ; i < o_; ++i) {
            const auto pair = (b + first) * o_ + i;
            const auto cross = tile(panels_.cross, pair, n, o_);
            const auto opposite = tile(panels_.opposite, pair, o_, n);
            const NDArray<T, 2> out(
                g.Storage().subspan(g.Origin() + (i * width + b) * oo, oo),
                {o_, o_});
            MatmulInto(cross.Adjoint(), w.AsConst().Adjoint(), out, {}, T{1},
                       T{1});
            MatmulInto(w.AsConst(), opposite.Adjoint(), out, {}, T{1}, T{1});
          }
        });
        return;
      }
    }
    for (auto leg = 0UZ; leg < (spatial ? 1UZ : 2UZ); ++leg) {
      const NDArray<const T, 2> input(
          active_layout_.Bind(active_data_.Span(), leg), {n, all});
      MatmulInto(PanelExecution(), w.AsConst(), input.SliceAxis(1, range),
                 mixed);
      PanelRows(width, [&](auto b) {
        for (auto i = 0UZ; i < o_; ++i) {
          auto* dst = g.data() + (i * width + b) * oo;
          for (auto p = 0UZ; p < o_; ++p) {
            const auto* src = mixed.data() + (p * width + b) * oo + i;
            for (auto j = 0UZ; j < o_; ++j) {
              if (!leg) {
                dst[j * o_ + p] += ArrayConjugate(src[j * o_]);
              }
              if (spatial || leg) {
                dst[p * o_ + j] += src[j * o_];
              }
            }
          }
        }
      });
    }
  }

  // RKB stores n electronic rows in a 2n-column chart. The unused
  // half of the mixed workspace fits one more differentiated leg.
  template <bool response>
  void ElectronicSeed(NDArray<const T, 2> delta, NDArray<const T, 2> d1,
                      NDArray<const T, 4> d2, NDArray<T, 2> out) {
    const auto n = panels_.one.shape()[0], o = o_, oo = o * o, width = n * oo;
    const NDArray<T, 2> w(Part(7).first(o * n), {o, n}),
        h(Part(5).first(o * n), {o, n});
    const NDArray<T, 2> g(Part(6).first(o * width), {o, width}),
        mixed(Part(6).subspan(o * width, o * width), {o, width});
    ElectronicLegs(delta, 0, n, w, g, mixed);
    MatmulInto(w.AsConst(), panels_.one, h);
    if constexpr (!response) {
      PanelRows(o, [&](auto i) {
        const auto p = Electronic(occupied_[i]);
        for (auto b = 0UZ; b < n; ++b) {
          h.At({i, b}) += panels_.one.At({p, b});
        }
        for (auto j = 0UZ; j < width; ++j) {
          g.data()[i * width + j] += panels_.same.data()[p * width + j];
        }
      });
    }
    PopulateSeed(h.AsConst(), g.AsConst().template Reshape<4>({o, n, o, o}), d1,
                 d2, out, electronic_columns_);
  }

  template <bool response>
  void Seed(NDArray<const T, 2> delta, NDArray<const T, 2> d1,
            NDArray<const T, 4> d2, NDArray<T, 2> out, std::size_t first = 0,
            std::size_t count = std::dynamic_extent) {
    gradient_count_ = 0;
    auto shift = PrepareShift(delta);
    if constexpr (!spatial) {
      if (!panels_.electronic_index.empty()) {
        for (auto row : shift.rows) {
          ArrayRequire(panels_.IsElectronic(row), ArrayErrorCode::kLayout);
        }
        if (active_ready_ && panels_.one.shape()[0] * 2 == r_ &&
            shift.rows.size() > o_ && count == std::dynamic_extent) {
          ElectronicSeed<response>(delta, d1, d2, out);
          return;
        }
      }
      if (OccupiedOnly()) {
        if constexpr (response) {
          // The free ket and all differentiated legs are in occupied order.
          const auto size = ArrayMultiply(o_, o_);
          const NDArray<T, 2> w(Part(8), {o_, o_}),
              h(Part(5).first(size), {o_, o_});
          const NDArray<T, 4> g(Part(6).first(panels_.same.Size()),
                                {o_, o_, o_, o_});
          for (auto i = 0UZ; i < o_; ++i) {
            for (auto j = 0UZ; j < o_; ++j) {
              w.At({i, j}) = delta.At({occupied_[i], occupied_[j]});
            }
          }
          MCSCFWMKOccupiedLegInto(w.AsConst(), h, panels_.one, 0);
          MCSCFWMKOccupiedLegInto(w.AsConst(), g, panels_.same, 0, T{},
                                  context_);
          MCSCFWMKOccupiedLegInto(w.AsConst(), g, panels_.same, 2, T{1},
                                  context_);
          MCSCFWMKOccupiedLegInto(w.AsConst(), g, panels_.same, 3, T{1},
                                  context_);
          PopulateSeed(h.AsConst(), g.AsConst(), d1, d2, out, occupied_);
          return;
        } else if (shift.rows.empty()) {
          PopulateSeed(panels_.one, panels_.same, d1, d2, out, occupied_);
          return;
        }
      }
    }
    const auto width = count == std::dynamic_extent ? r_ : count;
    shift.first_ket = first;
    shift.ket_count = width;
    const NDArray<T, 2> h(Part(5).first(o_ * width), {o_, width});
    const NDArray<T, 4> g(Part(6).first(o_ * width * o_ * o_),
                          {o_, width, o_, o_});
    Transform<response ? MCSCFWMKTransform::kHessian
                       : MCSCFWMKTransform::kGradient>(shift, h, g);
    const bool sparse_response = spatial && response && shift.rows.size() <= 2;
    PopulateSeed(h.AsConst(), g.AsConst(), d1, d2, out, {}, sparse_response,
                 first);
  }

  MCSCFWMKShift<T> PrepareShift(NDArray<const T, 2> delta) {
    const auto offsets = offsets_;
    auto rows = rows_.first(o_ * r_);
    std::size_t used = 0;
    for (auto q = 0UZ; q < o_; ++q) {
      offsets[q] = used;
      for (auto p = 0UZ; p < r_; ++p) {
        if (delta.At({p, occupied_[q]}) != T{}) {
          rows[used++] = p;
        }
      }
    }
    offsets[o_] = used;
    return {delta, occupied_, offsets, rows.first(used)};
  }

  template <MCSCFWMKTransform mode>
  void Transform(MCSCFWMKShift<T> shift, NDArray<T, 2> h, NDArray<T, 4> g) {
    if constexpr (!spatial && std::same_as<T, std::complex<double>>) {
      if (panels_.packed &&
          (shift.rows.size() > 2 * o_ ||
           (paired_.Size() && !shift.rows.empty()) ||
           (mode == MCSCFWMKTransform::kActive && shift.ket_count < r_))) {
        TransformPacked<mode>(shift, h, g);
        return;
      }
    }
    MCSCFWMKPolynomialInto<mode>(
        panels_, shift,
        [&](const auto& p) { return panels_.OneBody(p[0], p[1]); }, h);
    if (mode != MCSCFWMKTransform::kActive && mixed_data_.Size() &&
        (spatial || shift.rows.size() > o_)) {
      MixedGemm<mode>(shift.delta, g);
      return;
    }
    if constexpr ((spatial || !std::same_as<T, double>) &&
                  mode != MCSCFWMKTransform::kActive) {
      // Each mixed row owns its output for both scalar types.
      const auto plain = [](auto panel) {
        return panel.IsContiguous() && !panel.IsConjugated();
      };
      if (!panels_.packed && panels_.cross.Size() && plain(panels_.same) &&
          plain(panels_.cross) && plain(g) &&
          (std::same_as<T, double> || plain(panels_.opposite))) {
        MCSCFWMKMixedERIInto<mode>(panels_, shift, g, context_);
        return;
      }
    }
    MCSCFWMKPolynomialInto<mode>(
        panels_, shift, [&](const auto& p) { return panels_.ERI(p); }, g,
        context_);
  }

  // Each spectator pair selects two triangular streams. The constructor
  // validated the orbital map and the contiguous layouts used below.
  void PackSpinorPair(std::size_t i, std::size_t j, int leg, std::size_t first,
                      NDArray<T, 2> block) const
    requires(!spatial && std::same_as<T, std::complex<double>>)
  {
    const auto& [same, mixed] = *panels_.packed;
    const auto index = panels_.occupied_index;
    const auto u = occupied_[i], v = occupied_[j];
    const auto n = index.size(), o = same.shape()[0], width = same.shape()[2];
    // p < n and the full n by n one-body matrix already fits.
    const auto start = [](std::size_t p) { return p * (p + 1) / 2; };
    const auto read = [&](auto p, auto q, auto k, auto l) {
      return p >= q
                 ? same.data()[(k * o + l) * width + start(p) + q]
                 : std::conj(same.data()[(l * o + k) * width + start(q) + p]);
    };
    const auto cross = [&](auto p, auto q, auto k, auto l) {
      return mixed.data()[((k * o + l) * 2 + (leg == 2)) * mixed.shape()[3] +
                          start(p) + q];
    };
    for (auto row = 0UZ; row < block.shape()[0]; ++row) {
      const auto b = first + row, x = index[b];
      auto* out = block.data() + row * n;
      if (leg == 0) {
        for (auto t = 0UZ; t < n; ++t) {
          out[t] = read(t, b, i, j);
        }
      } else if (x < o) {
        for (auto t = 0UZ; t < n; ++t) {
          out[t] = leg == 2 ? read(t, v, i, x) : read(v, t, i, x);
        }
      } else {
        for (auto t = 0UZ; t < n; ++t) {
          const auto y = index[t];
          if (y < o) {
            out[t] = leg == 2 ? read(u, b, y, j) : read(u, b, j, y);
          } else if (x >= y) {
            out[t] = cross(x - o, y - o, i, j);
          } else {
            const auto z = cross(y - o, x - o, j, i);
            out[t] = leg == 2 ? std::conj(z) : z;
          }
        }
      }
    }
  }

  // For a real quaternion chart each allowed row occurs twice, with all
  // four components exchanged. Check the actual panels before folding.
  bool PreparePaired(Allocator allocator, std::size_t limit) {
    const auto n = r_, o = o_;
    if (!context_ || !o || o % 2 || n % 2 || gradient_count_) {
      return false;
    }
    for (auto i = 0UZ; i < o; i += 2) {
      if (occupied_[i] % 2 || occupied_[i + 1] != occupied_[i] + 1) {
        return false;
      }
    }
    const auto scratch = Part(6);
    const auto lanes = std::min(
        {o * o / 2, scratch.size() / n / n / 2,
         as<std::size_t>(ThreadingFor(context_->Policy()).outer_threads)});
    TensorMemoryPlan<double, 3> layout;
    layout.Add(std::array{3UZ, o / 2, o, n, n / 2});
    layout.Add(std::array{o / 2, n / 2});
    layout.Add(std::array{lanes, n, o / 2});
    if (!lanes || layout.Bytes() > limit) {
      return false;
    }
    auto storage =
        Buffer<double>::CreateForOverwrite(allocator, layout.elements);
    if (!storage) {
      return false;
    }
    auto data = std::move(storage).Value();
    auto blocks = layout.Bind(data.Span(), 0);
    std::atomic<bool> valid{true};
    context_->ForEach(lanes, [&](auto lane, WorkerContext) {
      const auto temp = scratch.subspan(lane * 2 * n * n, 2 * n * n);
      const NDArray<T, 2> left(temp.first(n * n), {n, n}),
          right(temp.last(n * n), {n, n});
      for (auto k = lane; k < 3 * o * o / 2; k += lanes) {
        const auto i = k % (o * o / 2) / o * 2, j = k % o;
        const auto leg = kShiftedLegs[k / (o * o / 2)];
        PackSpinorPair(i, j, leg, 0, left);
        PackSpinorPair(i + 1, j ^ 1, leg, 0, right);
        for (auto b = 0UZ; b < n; ++b) {
          const auto parity = (b ^ j) & 1;
          const auto* x = left.data() + b * n;
          const auto* y = right.data() + (b ^ 1) * n;
          auto* row = blocks.data() + (k * n + b) * (n / 2);
          for (auto t = 0UZ; t < n; t += 2) {
            const auto u = t + parity;
            if (!CINativeWithinRoundoff(x[u].real(), y[u ^ 1].real()) ||
                !CINativeWithinRoundoff(x[u].imag(), 0.) ||
                !CINativeWithinRoundoff(y[u ^ 1].imag(), 0.) ||
                !CINativeWithinRoundoff(x[u ^ 1].real(), 0.) ||
                !CINativeWithinRoundoff(x[u ^ 1].imag(), 0.) ||
                !CINativeWithinRoundoff(y[u].real(), 0.) ||
                !CINativeWithinRoundoff(y[u].imag(), 0.)) {
              valid.store(false, std::memory_order_relaxed);
              return;
            }
            row[t / 2] = x[u].real();
          }
        }
      }
    });
    if (!valid.load(std::memory_order_relaxed)) {
      return false;
    }
    paired_layout_ = layout;
    paired_ = std::move(data);
    return true;
  }

  template <class Add>
  bool PairedGemm(NDArray<const T, 2> weights, std::size_t begin,
                  std::size_t end, Add add) {
    const auto n = r_, o = o_;
    const auto part = [&](auto i) {
      return paired_layout_.Bind(paired_.Span(), i);
    };
    const NDArray<double, 2> w(part(1), {o / 2, n / 2});
    for (auto p = 0UZ; p < o; p += 2) {
      for (auto t = 0UZ; t < n; t += 2) {
        const auto x = weights.At({p, t});
        if (x.imag() != 0. || weights.At({p + 1, t + 1}) != x ||
            weights.At({p + 1, t}) != T{} || weights.At({p, t + 1}) != T{}) {
          return false;
        }
        w.At({p / 2, t / 2}) = x.real();
      }
    }
    // A rank can own only one member of the boundary pair.
    const auto first = begin - begin % 2, rows = end + end % 2 - first;
    const auto blocks = part(0), scratch = part(2);
    const auto lanes = scratch.size() / n / (o / 2);
    for (auto leg : kShiftedLegs) {
      context_->ForEach(lanes, [&](auto lane, WorkerContext) {
        const NDArray<double, 2> result(
            scratch.subspan(lane * n * (o / 2), rows * (o / 2)), {rows, o / 2});
        const auto pairs = o * o / 2;
        for (auto pair = lane * pairs / lanes;
             pair < (lane + 1) * pairs / lanes; ++pair) {
          const auto i = pair / o * 2, j = pair % o;
          const auto k = pair + (leg ? leg - 1 : 0) * (o * o / 2);
          const NDArray<const double, 2> block(
              blocks.subspan((k * n + first) * (n / 2), rows * (n / 2)),
              {rows, n / 2});
          MatmulInto(block, w.AsConst().TransposeView({1, 0}), result);
          for (auto flip : {0UZ, 1UZ}) {
            for (auto b = begin; b < end; ++b) {
              const auto* row = result.data() + ((b ^ flip) - first) * (o / 2);
              const auto parity = (b ^ j) & 1;
              for (auto p = 0UZ; p < o; p += 2) {
                add(leg, i + flip, j ^ flip, b, p + parity, row[p / 2]);
                if (!leg) {
                  add(leg, i + flip, j ^ flip, b, p + (1 - parity), T{});
                }
              }
            }
          }
        }
      });
    }
    return true;
  }

  template <MCSCFWMKTransform mode>
  void TransformPacked(MCSCFWMKShift<T> shift, NDArray<T, 2> h,
                       NDArray<T, 4> output)
    requires(!spatial && std::same_as<T, std::complex<double>>)
  {
    const auto n = r_, o = o_, oo = o * o;
    if (!n || !o) {
      return;
    }
    const auto delta = shift.delta;
    const auto begin = shift.first_ket, width = std::min(n, shift.ket_count);
    const auto mixed =
        mode == MCSCFWMKTransform::kActive
            ? NDArray<T, 4>(Part(6).first(o * width * oo), {o, width, o, o})
            : output;
    const auto end = begin + width;
    const auto range = NDArraySlice::Range(begin, end);
    const NDArray<T, 2> weights(Part(7), {o, n});
    for (auto p = 0UZ; p < o; ++p) {
      for (auto t = 0UZ; t < n; ++t) {
        weights.At({p, t}) = delta.At({t, occupied_[p]});
      }
      if constexpr (mode != MCSCFWMKTransform::kHessian) {
        weights.At({p, occupied_[p]}) += T{1};
      }
    }
    // The quadratic one-body model is exactly U† h U.
    const auto half =
        mode == MCSCFWMKTransform::kActive ? NDArray<T, 2>(Part(5), {o, n}) : h;
    const auto columns = weights.TransposeView({1, 0}).AsConst();
    if constexpr (mode == MCSCFWMKTransform::kActive) {
      MatmulInto(columns.Adjoint(), panels_.one, half, Part(10));
      if (!begin) {
        MatmulInto(half.AsConst(), columns, h);
      } else {
        FillInto(h, T{});
      }
    } else {
      MatmulInto(columns.Adjoint(), panels_.one.SliceAxis(1, range), half,
                 Part(10));
    }
    if constexpr (mode != MCSCFWMKTransform::kHessian) {
      for (auto p = 0UZ; p < o; ++p) {
        weights.At({p, occupied_[p]}) = delta.At({occupied_[p], occupied_[p]});
      }
    }
    // The chart tape and occupied quartet are idle during all three GEMMs.
    auto scratch = Part(10);
    if (Part(9).size() > scratch.size()) {
      scratch = Part(9);
    }
    const auto stride = ArraySizeAdd(n, o);
    const auto threads =
        context_
            ? as<std::size_t>(ThreadingFor(context_->Policy()).outer_threads)
            : 1UZ;
    const auto lanes = std::min({oo, threads, scratch.size() / stride});
    if (!lanes) {
      throw ArrayError(ArrayErrorCode::kWorkspace);
    }
    const auto rows = std::min(n, scratch.size() / lanes / stride);
    const auto each = [&](auto count, auto&& work) {
      if (context_ && threads > 1) {
        context_->ForEach(count, [&](auto i, WorkerContext) { work(i); });
      } else {
        for (auto i = 0UZ; i < count; ++i) {
          work(i);
        }
      }
    };
    // The private mixed tile has contiguous [occupied, local ket, o, o] rows.
    ArrayRequire(mixed.IsContiguous(), ArrayErrorCode::kLayout);
    auto* const tile = mixed.data();
    const auto add = [&](int leg, std::size_t i, std::size_t j, std::size_t b,
                         std::size_t p, auto value) {
      const auto offset = (b - begin) * oo;
      if (leg == 0) {
        tile[p * width * oo + offset + i * o + j] = value;
      } else if (leg == 2) {
        tile[i * width * oo + offset + p * o + j] += value;
      } else {
        auto& result = tile[i * width * oo + offset + j * o + p];
        result += value;
        if constexpr (mode != MCSCFWMKTransform::kHessian) {
          if constexpr (mode == MCSCFWMKTransform::kActive) {
            result *= .5;
          }
          result += panels_.packed->Same(occupied_[i], b, j, p);
        }
      }
    };
    bool paired = false;
    if constexpr (kSCFRealCoordinates<Chart>) {
      paired = context_ && paired_.Size() &&
               PairedGemm(weights.AsConst(), begin, end, add);
    }
    const auto occupied_block = oo * o;
    if (context_ && !response_indices_.Size() && response_.Size() &&
        LocalKets(*context_) == std::pair{begin, width} &&
        response_.Size() == 5 * width * oo * n && occupied_block &&
        scratch.size() >= occupied_block) {
      // A rank owns a range of kets. For each ket the entire occupied
      // pair is the GEMM row index, shared by the active and frozen models.
      const auto jobs =
          std::min({width, threads, scratch.size() / occupied_block});
      each(jobs, [&](auto lane) {
        const NDArray<T, 2> response(
            scratch.subspan(lane * occupied_block, occupied_block), {oo, o});
        for (auto k = lane * width / jobs; k < (lane + 1) * width / jobs; ++k) {
          for (auto axis = 0UZ; axis < kShiftedLegs.size(); ++axis) {
            const auto leg = kShiftedLegs[axis];
            MatmulInto(PreparedLeg(axis, k, width).AsConst(),
                       leg == 3 ? weights.TransposeView({1, 0}).AsConst()
                                : weights.Adjoint().AsConst(),
                       response);
            const auto* value = response.data();
            for (auto i = 0UZ; i < o; ++i) {
              for (auto j = 0UZ; j < o; ++j) {
                for (auto p = 0UZ; p < o; ++p) {
                  add(leg, i, j, begin + k, p, *value++);
                }
              }
            }
          }
        }
      });
    } else if (!paired) {
      for (auto leg : kShiftedLegs) {
        each(lanes, [&](std::size_t lane) {
          auto buf = scratch.subspan(lane * rows * stride, rows * stride);
          // Adjacent pairs write adjacent complex entries for legs 0 and 2.
          for (auto pair = lane * oo / lanes; pair < (lane + 1) * oo / lanes;
               ++pair) {
            const auto i = pair / o, j = pair % o;
            for (auto first = begin; first < end; first += rows) {
              const auto count = std::min(rows, end - first);
              const NDArray<T, 2> block(buf.first(count * n), {count, n}),
                  response(buf.last(count * o), {count, o});
              PackSpinorPair(i, j, leg, first, block);
              MatmulInto(block.AsConst(),
                         leg == 3 ? weights.TransposeView({1, 0}).AsConst()
                                  : weights.Adjoint().AsConst(),
                         response);
              for (auto b = first; b < first + count; ++b) {
                for (auto p = 0UZ; p < o; ++p) {
                  const auto value = response.data()[(b - first) * o + p];
                  add(leg, i, j, b, p, value);
                }
              }
            }
          }
        });
      }
    }
    if constexpr (mode == MCSCFWMKTransform::kActive) {
      // Each two-leg term appears twice when all four differentiated legs
      // are summed. Pair exchange and conjugation recover the other three legs.
      each(o, [&](auto i) {
        const NDArray<const T, 2> row(
            mixed.Storage().subspan(i * width * oo, width * oo), {width, oo});
        const NDArray<T, 2> target(output.Storage().subspan(i * o * oo, o * oo),
                                   {o, oo});
        MatmulInto(weights.AsConst().SliceAxis(1, range), row, target);
      });
      // Preserve G + L/2 until the last ket contraction. Its derivative
      // G + L can then reuse all three leg contractions for the new RDM.
      const bool reuse = fock_work_.Size() >= output.Size();
      const NDArray<T, 4> first(
          (reuse ? fock_work_.Span() : mixed.Storage()).first(output.Size()),
          {o, o, o, o});
      CopyInto(output.AsConst(), first);
      each(oo, [&](auto pair) {
        const auto i = pair / o, j = pair % o;
        for (auto k = 0UZ; k < o; ++k) {
          for (auto l = 0UZ; l < o; ++l) {
            output.At({i, j, k, l}) =
                (begin
                     ? T{}
                     : panels_.packed->Same(occupied_[i], occupied_[j], k, l)) +
                first.At({i, j, k, l}) + first.At({k, l, i, j}) +
                std::conj(first.At({j, i, l, k}) + first.At({l, k, j, i}));
          }
        }
        if (reuse) {
          for (auto b = 0UZ; b < width; ++b) {
            for (auto k = 0UZ; k < o; ++k) {
              auto& value = mixed.At({i, b, j, k});
              value = 2. * value -
                      panels_.packed->Same(occupied_[i], begin + b, j, k);
            }
          }
        }
      });
      gradient_first_ = begin;
      gradient_count_ = reuse ? width : 0;
    }
  }

  NDArray<T, 2> MixedBlock(std::size_t part, std::array<std::size_t, 2> shape) {
    return {mixed_layout_.Bind(mixed_data_.Span(), part), shape};
  }

  template <MCSCFWMKTransform mode>
  void MixedGemm(NDArray<const T, 2> delta, NDArray<T, 4> g) {
    const auto width = r_ * o_ * o_;
    const NDArray<const T, 2> same(
        panels_.same.Storage().subspan(panels_.same.Origin(),
                                       panels_.same.Size()),
        {r_, width});
    if constexpr (mode == MCSCFWMKTransform::kGradient) {
      for (auto p = 0UZ; p < o_; ++p) {
        std::copy_n(same.data() + occupied_[p] * width, width,
                    g.data() + p * width);
      }
    } else {
      FillInto(g, T{});
    }
    const auto weight = MixedBlock(3, {r_, o_});
    for (auto t = 0UZ; t < r_; ++t) {
      for (auto p = 0UZ; p < o_; ++p) {
        weight.At({t, p}) = delta.At({t, occupied_[p]});
      }
    }
    if constexpr (!spatial) {
      MatmulInto(MixedBlock(1, {width, r_}).AsConst(), weight.AsConst(),
                 g.template Reshape<2>({width, o_}), std::span<T>{}, T{1},
                 T{1});
      for (auto& value : weight.Storage()) {
        value = ArrayConjugate(value);
      }
    }
    MatmulInto(weight.TransposeView({1, 0}).AsConst(), same,
               g.template Reshape<2>({o_, width}), std::span<T>{}, T{1}, T{1});
    const auto response = MixedBlock(2, {width, o_});
    MatmulInto(MixedBlock(0, {width, r_}).AsConst(), weight.AsConst(),
               response);
    for (auto pair = 0UZ; pair < o_ * r_; ++pair) {
      const auto* result = response.data() + pair * o_ * o_;
      auto* target = g.data() + pair * o_ * o_;
      for (auto r = 0UZ; r < o_; ++r) {
        for (auto s = 0UZ; s < o_; ++s) {
          target[r * o_ + s] += result[s * o_ + r];
          if constexpr (spatial) {
            target[r * o_ + s] += result[r * o_ + s];
          }
        }
      }
    }
  }

  void PopulateSeed(NDArray<const T, 2> h, NDArray<const T, 4> g,
                    NDArray<const T, 2> d1, NDArray<const T, 4> d2,
                    NDArray<T, 2> out, std::span<const std::size_t> columns,
                    bool sparse_response = false, std::size_t first = 0) {
    const auto n = h.shape()[1];
    const NDArray<T, 2> f(Part(7).first(ArrayMultiply(n, o_)), {n, o_});
    MCSCFGeneralizedFockInto<spatial>(h, g, d1, d2, f, fock_work_.Span(),
                                      sparse_response, context_);
    FillInto(out, T{});
    for (auto p = 0UZ; p < n; ++p) {
      for (auto q = 0UZ; q < o_; ++q) {
        out.At({columns.empty() ? first + p : columns[p], occupied_[q]}) =
            T{2} * ArrayConjugate(f.At({p, q}));
      }
    }
  }

  std::size_t Electronic(std::size_t p) const {
    return panels_.electronic_index.empty() ? p : panels_.electronic_index[p];
  }

  // The normal order and Fock contractions only read a closed trace or
  // the active square on (j,k) or (i,k). Pack each required column once.
  void FittedActive(MCSCFWMKShift<T> shift, NDArray<T, 4> g, std::size_t width)
    requires(!spatial)
  {
    const auto n = panels_.one.shape()[0], o = o_, a = fitted_active_,
               c = o - a;
    const auto aux = fitted_data_.Size() / n / n,
               m = complete_occupied ? aux : 2 * aux, pairs = c + a * a;
    const auto begin = shift.first_ket;
    const auto index = [&](auto i) { return Electronic(occupied_[i]); };
    const auto column = [&](auto t) { return MCSCFTraceColumn(t, o, c); };
    const NDArray<T, 2> w(Part(7), {o, n});
    const auto transform = complete_occupied ? Unitary() : shift.delta;
    for (auto i = 0UZ; i < o; ++i) {
      for (auto t = 0UZ; t < n; ++t) {
        w.data()[i * n + t] = ArrayConjugate(
            transform.At({electronic_columns_[t], occupied_[i]}));
      }
    }
    const auto temp = ActiveScratch(n);
    const auto plan = FittedWorkspace(n, o, a, aux);
    const NDArray<T, 3> left(plan.Bind(temp, 0), {m, o, n}),
        right(plan.Bind(temp, 1), {m, 1, o * o});
    PanelRows(aux, [&](auto q) {
      const NDArray<const T, 2> b(fitted_data_.Span().subspan(q * n * n, n * n),
                                  {n, n});
      const NDArray<T, 2> v(left.Storage().subspan(q * o * n, o * n), {o, n});
      MatmulInto(w.AsConst(), b, v);
      if constexpr (complete_occupied) {
        // U^H B and U^H B U give all three differentiated legs in one Q sum.
        const NDArray<T, 2> pair(
            plan.Bind(temp, 1).subspan((q + aux) * o * o, o * o), {o, o});
        MatmulInto(v.AsConst(), w.Adjoint(), pair);
        for (auto t = 0UZ; t < o * o; ++t) {
          right.data()[q * o * o + t] = pair.data()[column(t)];
        }
        return;
      }
      // The quadratic model uses V B + B (V + V^H), V = delta^H B.
      for (auto i = 0UZ; i < o; ++i) {
        std::copy_n(b.data() + index(i) * n, n,
                    left.data() + ((q + aux) * o + i) * n);
      }
      for (auto t = 0UZ; t < o * o; ++t) {
        const auto u = column(t), j = u / o, k = u % o;
        right.data()[q * o * o + t] = b.data()[index(j) * n + index(k)];
        right.data()[(q + aux) * o * o + t] =
            v.data()[j * n + index(k)] +
            ArrayConjugate(v.data()[k * n + index(j)]);
      }
    });
    for (auto i = 0UZ; i < o * n; ++i) {
      w.data()[i] = ArrayConjugate(w.data()[i]);
    }
    const auto range = NDArraySlice::Range(begin, begin + width);
    const auto rotation = w.AsConst().SliceAxis(1, range);
    const auto block = plan.Bind(temp, 2);
    auto* grad = Part(6).data();
    const EinsumExecutionPolicy serial{1, EinsumThreading::kSerial,
                                       PanelExecution().blas};
    PanelRows(o, [&](auto i) {
      const auto lhs = left.AsConst()
                           .SliceAxis(1, NDArraySlice::Range(i, i + 1))
                           .SliceAxis(2, range);
      const auto* base = panels_.same.data() + (index(i) * n + begin) * o * o;
      auto data = block.subspan(i * (block.size() / o), block.size() / o);
      FixedBufferAllocator empty({});
      BudgetAllocator bound(empty.GetAllocator(), 0);
      const auto apply = [&](std::size_t first, std::size_t count) {
        const auto rhs = right.AsConst().SliceAxis(
            2, NDArraySlice::Range(first, first + count));
        const NDArray<T, 2> x(data.first(width * count), {width, count}),
            y(data.last(o * count), {o, count});
        ContractFittedPairsInto(lhs, rhs,
                                x.Reshape(std::array{1UZ, width, 1UZ, count}),
                                bound, serial, T{fitted_scale_}, T{});
        for (auto p = 0UZ; p < count; ++p) {
          const auto u = column(first + p);
          for (auto b = 0UZ; b < width; ++b) {
            auto& mixed = x.data()[b * count + p];
            auto& derivative = grad[(i * width + b) * o * o + u];
            if constexpr (complete_occupied) {
              derivative = mixed;
            } else {
              const auto value = base[b * o * o + u];
              derivative = value + mixed;
              mixed = value + .5 * mixed;
            }
          }
        }
        MatmulInto(rotation, x.AsConst(), y);
        for (auto p = 0UZ; p < count; ++p) {
          const auto u = column(first + p);
          for (auto j = 0UZ; j < o; ++j) {
            g.data()[(i * o + j) * o * o + u] = y.data()[j * count + p];
          }
        }
      };
      apply(0, pairs);
      apply(pairs + std::min(c, i) * (o - 1), i < c ? o - 1 : a * c);
    });
  }

  // In RKB only the first half of the mixed buffer holds electronic rows.
  std::span<T> ActiveScratch(std::size_t n) {
    return r_ / 2 >= n ? Part(6).subspan(n * o_ * o_ * o_)
                       : active_layout_.Bind(active_data_.Span(), 2);
  }

  // U_occ = [I; W] A. Expanding in W retains every available quartet with
  // at most two external indices, even for a large inactive-active rotation.
  template <class ERI>
  void TryOccupiedTransform(MCSCFWMKShift<T> shift, NDArray<T, 2> w,
                            NDArray<T, 4> g, ERI element) {
    const auto n = w.shape()[0], o = o_, oo = o * o;
    const NDArray<T, 2> a(Part(3).first(oo), {o, o});
    for (auto i = 0UZ; i < o; ++i) {
      std::copy_n(w.data() + Electronic(occupied_[i]) * o, o, a.data() + i * o);
    }
    // Solve A^T W^T = U_ext^T in column-major order. Keep the original
    // polynomial if the occupied projection is poorly conditioned.
    std::array<int, kExtendedActivePairLimit> pivots;
    std::ranges::copy(a.Storage(), Part(6).begin());
    if (LapackSolve(as<int>(o), as<int>(n), Part(6).data(), w.data(),
                    pivots.data())) {
      return;
    }
    for (auto p : occupied_) {
      std::fill_n(w.data() + Electronic(p) * o, o, T{});
    }
    double norm2 = 0.;
    for (auto v : w.Storage().first(n * o)) {
      norm2 += std::norm(v);
    }
    // A^H (I + W^H W) A = I, hence sigma_min(A) >= 1/2.
    if (!(norm2 <= 3.)) {
      return;
    }
    for (auto p = 0UZ; p < n; ++p) {
      for (auto i = 0UZ; i < o; ++i) {
        Square(1).At({electronic_columns_[p], occupied_[i]}) = w.At({p, i});
      }
    }
    ActiveTwoBody(shift, g);

    // Each rank differentiates its virtual kets and contributes to every
    // occupied ket via dW = (dU_ext - W dA) A^-1.
    const auto first = gradient_first_, width = gradient_count_;
    const auto labels = rows_.first(n);
    std::ranges::copy(occupied_, labels.begin());
    auto count = o;
    for (auto p : electronic_columns_.subspan(first, width)) {
      if (panels_.occupied_index[p] >= o) {
        labels[count++] = p;
      }
    }
    gradient_columns_ = labels.first(count);
    const auto shape = std::array{o, count, o, o};
    const NDArray<T, 4> d(Part(6).first(o * count * oo), shape),
        t(ActiveScratch(n).first(o * count * oo), shape);
    const NDArray<const T, 2> local(Part(7), {o, width});
    PanelRows(o, [&](auto i) {
      const NDArray<const T, 2> mixed(
          Part(6).subspan(i * width * oo, width * oo), {width, oo});
      const NDArray<T, 2> core(t.Storage().subspan(i * count * oo, o * oo),
                               {o, oo});
      MatmulInto(local, mixed, core);
      for (auto j = 0UZ; j < o; ++j) {
        for (auto k = 0UZ; k < o; ++k) {
          for (auto l = 0UZ; l < o; ++l) {
            auto& value = core.At({j, k * o + l});
            value = element(i, j, k, l) - value;
          }
        }
      }
      for (auto j = o; j < count; ++j) {
        std::copy_n(mixed.data() + (Electronic(labels[j]) - first) * oo, oo,
                    t.data() + (i * count + j) * oo);
      }
    });
    MCSCFWMKOccupiedLegInto(a.AsConst(), d, t.AsConst(), 0, T{}, context_);
    MCSCFWMKOccupiedLegInto(a.AsConst(), t, d.AsConst(), 2, T{}, context_);
    MCSCFWMKOccupiedLegInto(a.AsConst(), d, t.AsConst(), 3, T{}, context_);
    const NDArray<T, 2> rotation(Part(7), {o, count});
    for (auto i = 0UZ; i < o; ++i) {
      for (auto j = 0UZ; j < count; ++j) {
        rotation.At({i, j}) = Unitary().At({labels[j], occupied_[i]});
        Part(1)[i * count + j] =
            j < o && first ? T{} : Part(5)[i * n + Electronic(labels[j])];
      }
    }
    PanelRows(o, [&](auto i) {
      const NDArray<const T, 2> mixed(
          d.Storage().subspan(i * count * oo, count * oo), {count, oo});
      MatmulInto(
          rotation.AsConst(), mixed,
          NDArray<T, 2>(g.Storage().subspan(i * o * oo, o * oo), {o, oo}));
    });
    gradient_count_ = count;
  }

  // Contract a local range of the free ket. The first-order mixed
  // derivative L supplies both G + L/2 for the trial and G + L for its
  // gradient.
  void ActiveTwoBody(MCSCFWMKShift<T> shift, NDArray<T, 4> g) {
    const auto n = panels_.one.shape()[0], o = o_, oo = o * o;
    const auto begin = shift.first_ket, width = std::min(n, shift.ket_count);
    ArrayRequire(begin <= n - width, ArrayErrorCode::kBounds);
    if constexpr (!spatial) {
      if (fitted_data_.Size()) {
        FittedActive(shift, g, width);
        gradient_first_ = begin;
        gradient_count_ = width;
        return;
      }
    }
    const auto slice = width * oo, all = n * oo;
    const NDArray<T, 2> w(Part(7), {o, width});
    const NDArray<T, 2> grad(Part(6).first(o * slice), {o, slice});
    const auto scratch = ActiveScratch(n);
    const NDArray<T, 2> temp(scratch.first(o * slice), {o, slice});
    ElectronicLegs(shift.delta, begin, width, NDArray<T, 2>(Part(7), {o, n}),
                   grad, temp);
    for (auto i = 0UZ; i < o; ++i) {
      for (auto b = 0UZ; b < width; ++b) {
        w.At({i, b}) =
            shift.delta.At({electronic_columns_[begin + b], occupied_[i]});
      }
    }
    PanelRows(o, [&](auto i) {
      const auto* original =
          panels_.same.data() + Electronic(occupied_[i]) * all + begin * oo;
      auto* mixed = grad.data() + i * slice;
      const NDArray<T, 2> input(temp.Storage().subspan(i * slice, slice),
                                {width, oo});
      const NDArray<T, 2> output(g.Storage().subspan(i * o * oo, o * oo),
                                 {o, oo});
      for (auto t = 0UZ; t < slice; ++t) {
        input.data()[t] = original[t] + .5 * mixed[t];
        mixed[t] += original[t];
      }
      MatmulInto(w.AsConst(), input.AsConst(), output);
    });
    gradient_first_ = begin;
    gradient_count_ = width;
  }

  const Chart& chart_;
  MCSCFWMKIntegrals<T> panels_;
  std::span<const std::size_t> occupied_;
  std::size_t r_, o_;
  ExecutionContext* context_;
  bool identity_origin_ = true;
  bool active_ready_ = false, response_ready_ = false;
  Buffer<T> response_, fitted_data_;
  double fitted_scale_ = 0;
  std::size_t fitted_active_ = 0;
  Buffer<std::size_t> response_indices_;
  std::span<const std::size_t> response_rows_, response_cols_,
      response_offsets_;
  std::size_t gradient_first_ = 0, gradient_count_ = 0;
  std::span<const std::size_t> gradient_columns_;
  TensorMemoryPlan<T, 14> layout_;
  TensorMemoryPlan<T, 3> active_layout_;
  TensorMemoryPlan<T, 4> mixed_layout_;
  TensorMemoryPlan<double, 3> paired_layout_;
  Buffer<double> paired_;
  Buffer<T> data_, active_data_, fock_work_, mixed_data_;
  Buffer<std::size_t> indices_;
  std::span<std::size_t> local_, offsets_, rows_, electronic_columns_;
};

// Eq. (27). An occupied-only rotation preserves the mixed-panel domains.
template <LapackScalar T, class Use>
void WithRebasedWMKPanels(MCSCFWMKIntegrals<T> panels, NDArray<const T, 2> u,
                          std::span<const std::size_t> occupied,
                          Allocator allocator, std::size_t limit,
                          ExecutionContext& context, Use&& use) {
  const auto n = panels.one.shape()[0], o = occupied.size();
  const auto rectangle =
      panels.packed ? ArrayProduct(std::array{n, n, o, o}) : 0UZ;
  const std::array sizes{panels.one.Size(),
                         panels.packed ? rectangle : panels.same.Size(),
                         panels.packed ? rectangle : panels.cross.Size(),
                         panels.packed ? rectangle : panels.opposite.Size()};
  const auto largest = std::ranges::max(sizes);
  TensorMemoryPlan<T, 7> plan;
  Buffer<T> values;
  context.Validate([&] {
    const auto columns = u.shape()[0];
    ArrayRequire(u.shape()[1] == columns && o == panels.occupied &&
                     (panels.electronic_index.empty()
                          ? columns == n
                          : panels.electronic_index.size() == columns),
                 ArrayErrorCode::kShape);
    ValidateCIColumns(occupied, {}, columns);
    for (auto size : {sizes[0], sizes[1], sizes[2], sizes[3], largest,
                      ArrayMultiply(n, n), ArrayMultiply(o, o)}) {
      plan.Add(std::array{size});
    }
    ArrayRequire(plan.Bytes() <= limit, ArrayErrorCode::kWorkspace);
    values = AllocateSolverBuffer<T>(allocator, plan.elements);
    const auto bind = [&](auto i) { return plan.Bind(values.Span(), i); };
    const NDArray<T, 2> electronic(bind(5), {n, n}), internal(bind(6), {o, o});
    if (panels.electronic_index.empty()) {
      CopyInto(u, electronic);
    } else {
      FillInto(electronic, T{});
      for (auto p = 0UZ; p < columns; ++p) {
        const auto i = panels.electronic_index[p];
        if (i >= n) {
          continue;
        }
        for (auto q = 0UZ; q < columns; ++q) {
          if (const auto j = panels.electronic_index[q]; j < n) {
            electronic.At({i, j}) = u.At({p, q});
          }
        }
      }
    }
    for (auto p = 0UZ; p < o; ++p) {
      for (auto q = 0UZ; q < o; ++q) {
        internal.At({p, q}) = u.At({occupied[p], occupied[q]});
      }
    }
    const auto rotate = [&]<std::size_t rank>(
                            NDArray<const T, rank> source, std::size_t slot,
                            std::array<bool, rank> is_internal) {
      if (!sizes[slot]) {
        return source;
      }
      std::array<std::size_t, rank> shape{};
      for (auto k = 0UZ; k < rank; ++k) {
        shape[k] = is_internal[k] ? o : n;
      }
      const NDArray<T, rank> first(bind(4).first(sizes[slot]), shape),
          second(bind(slot), shape);
      if constexpr (rank == 4) {
        if (panels.packed) {
          for (auto k = 0UZ; k < sizes[slot]; ++k) {
            auto index = k;
            std::array<std::size_t, 4> tuple{};
            for (auto axis = 4UZ; axis-- > 0;) {
              const auto col = index % shape[axis];
              tuple[axis] = is_internal[axis] ? occupied[col] : col;
              index /= shape[axis];
            }
            second.data()[k] = panels.ERI(tuple);
          }
          source = second.AsConst();
        }
      }
      for (auto axis = 0UZ; axis < rank; ++axis) {
        const auto rotation = is_internal[axis] ? internal : electronic;
        const auto output = axis % 2 ? second : first;
        MCSCFWMKOccupiedLegInto(rotation.AsConst(), output, source, axis, T{},
                                &context);
        source = output.AsConst();
      }
      return source;
    };
    panels.one = rotate(panels.one, 0, {false, false});
    panels.same = rotate(panels.same, 1, {false, false, true, true});
    panels.cross = rotate(panels.cross, 2, {false, true, false, true});
    panels.opposite = rotate(panels.opposite, 3, {false, true, true, false});
    panels.packed = nullptr;
  });
  std::forward<Use>(use)(panels);
}

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_WMK_MODEL_HPP
