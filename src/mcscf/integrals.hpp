#ifndef AUTOQC_MCSCF_INTEGRALS_HPP
#define AUTOQC_MCSCF_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/fitting.hpp"
#include "ao2mo/relativistic.hpp"
#include "ao2mo/storage.hpp"
#include "ci/integrals.hpp"
#include "ci/orbital_frame.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/wmk.hpp"
#include "mol/gto.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "scf/symmetry_state.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

namespace autoqc {

template <LapackScalar T>
AO2MODataVersion MCSCFMixedVersion(const SCFResult<T>& reference,
                                   NDArray<const T, 2> coefficients) {
  BasisHash hash;
  for (auto value : reference.Identity()) {
    hash.Byte(value);
  }
  for (auto i = 0UZ; i < coefficients.Size(); ++i) {
    const auto value = coefficients.Read(coefficients.LinearOffset(i));
    hash.Word(std::bit_cast<std::uint64_t>(std::real(value)));
    if constexpr (!std::same_as<T, double>) {
      hash.Word(std::bit_cast<std::uint64_t>(std::imag(value)));
    }
  }
  return {hash.Finish(), 1};
}

template <bool selected_square = false, LapackScalar T>
void MCSCFMixedOneBodyInto(NDArray<const T, 2> hcore,
                           const AO2MOSelection<T>& occupied,
                           NDArray<T, 2> output, Allocator allocator) {
  const auto c = occupied.coefficients;
  const auto n = c.shape()[0], o = output.shape()[0];
  const auto r = selected_square ? o : c.shape()[1];
  auto packed = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, o));
  auto half = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, r));
  const NDArray<T, 2> co(packed.Span(), {n, o});
  const NDArray<T, 2> hc(half.Span(), {n, r});
  occupied.PackInto(co);
  MatmulInto(hcore, selected_square ? co.AsConst() : c, hc);
  MatmulInto(co.Adjoint(), hc.AsConst(), output);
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
inline void MCSCFProjectRealERI(NDArray<double, 4> g) {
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
          if (valid) {
            continue;
          }
          const auto canonical = values.front();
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
template <bool spatial, LapackScalar T, class Chart>
class MCSCFWMKModel {
 public:
  static constexpr std::size_t kActivePairLimit = 32;
  static constexpr std::size_t kExtendedActivePairLimit = 128;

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
    for (auto i = 0; i < 5; ++i) {
      layout_.Add(std::array{r_, r_});
    }
    layout_.Add(std::array{o_, r_});
    layout_.Add(std::array{o_, r_, o_, o_});
    layout_.Add(std::array{r_, o_});
    layout_.Add(std::array{o_, o_});
    layout_.Add(std::array{o_, o_, o_, o_});
    layout_.Add(
        std::array{std::max({chart_.RotateVjpWorkspaceElements(r_),
                             chart_.RotateJvpWorkspaceElements(r_),
                             chart_.RotateVjpJvpWorkspaceElements(r_)})});
    layout_.Add(std::array{chart_.Coordinates()});
    layout_.Add(std::array{chart_.Coordinates()});
    layout_.Add(std::array{chart_.Coordinates()});
    data_ = AllocateSolverBuffer<T>(allocator, layout_.elements);
    local_ = AllocateSolverBuffer<std::size_t>(allocator, o_);
    offsets_ =
        AllocateSolverBuffer<std::size_t>(allocator, ArraySizeAdd(o_, 1));
    rows_ = AllocateSolverBuffer<std::size_t>(
        allocator, ArraySizeAdd(ArrayMultiply(o_, r_), panels.one.shape()[0]));
    electronic_columns_ = rows_.Span().last(panels.one.shape()[0]);
    std::iota(local_.Span().begin(), local_.Span().end(), 0UZ);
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
    ArrayRequire(
        std::ranges::all_of(
            occupied_, [&](auto p) { return p < r_ && Electronic(p) < n; }),
        ArrayErrorCode::kLayout);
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
        electronic_columns_[i] = p;
      }
    }
    ValidateCIColumns(electronic_columns_, {}, r_);
    // The RKB mixed workspace already has room for the product. Both
    // exchange panels can be read in their native order, including a ket strip.
    const auto plain = [](auto v) {
      return v.IsContiguous() && !v.IsConjugated();
    };
    if (!spatial && n * 2 == r_ && !panels_.electronic_index.empty() &&
        plain(panels_.cross) && plain(panels_.opposite)) {
      active_ready_ = true;
      return true;
    }
    const auto rr = ArrayMultiply(n, n), oo = ArrayMultiply(o_, o_);
    active_layout_ = {};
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
      const bool electronic =
          active_ready_ &&
          (spatial ? panels_.real_coulomb_pair_symmetry && n == r_
                   : (!panels_.electronic_index.empty() && n * 2 == r_));
      if ((panels_.packed || electronic) && context_ &&
          (electronic || n <= kExtendedActivePairLimit) &&
          (o_ <= 16 || (electronic && !spatial)) && o_ &&
          as<std::size_t>(context_->Size()) <= n) {
        const auto [first, count] = LocalKets(*context_);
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

  bool ReleaseActivePairs() {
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
    return Square(4).AsConst();
  }

  bool CanSplitActive() {
    if (active_ready_ && !spatial && !panels_.electronic_index.empty()) {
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
    gradient_count_ = 0;
    chart_.RotateInto(Square(0).AsConst(), x, Square(4));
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
      if (!shift.first_ket)
        MatmulInto(half.AsConst(), w.AsConst(), h);
      else
        FillInto(h, T{});
      ActiveTwoBody(shift, g);
      ArrayCheckOutput(one, g);
      ArrayCheckOutput(two, g);
      return MCSCFActiveHamiltonianInto<spatial>(
          h.AsConst(), local_.Span(), classical, one, two,
          [&](auto i, auto j, auto k, auto l) {
            return (shift.first_ket
                        ? T{}
                        : panels_.same.At({Electronic(occupied_[i]),
                                           Electronic(occupied_[j]), k, l})) +
                   g.At({i, j, k, l}) + g.At({k, l, i, j}) +
                   ArrayConjugate(g.At({j, i, l, k}) + g.At({l, k, j, i}));
          });
    }
    Transform<MCSCFWMKTransform::kActive>(shift, h, g);
    return MCSCFNormalOrderInto<spatial>(h.AsConst(), g.AsConst(),
                                         local_.Span(), classical, one, two);
  }

  // Optimize inactive–active rotations using the complete occupied-space
  // transform. No AO sweep or discarded cubic/quartic term enters this phase.
  double ActiveExactOccupied(NDArray<const T, 1> x, double classical,
                             NDArray<T, 2> one, NDArray<T, 4> two) {
    gradient_count_ = 0;
    chart_.RotateInto(Square(0).AsConst(), x, Square(4));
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
        std::ranges::all_of(local_.Span(), [&](auto i) {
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
    return MCSCFNormalOrderInto<spatial>(h.AsConst(), g.AsConst(),
                                         local_.Span(), classical, one, two);
  }

  void Gradient(NDArray<const T, 1> x, NDArray<const T, 2> d1,
                NDArray<const T, 4> d2, NDArray<T, 1> g,
                bool exact_occupied = false) {
    if (exact_occupied) {
      const auto size = ArrayMultiply(o_, o_);
      PopulateSeed(NDArray<const T, 2>(Part(5).first(size), {o_, o_}),
                   NDArray<const T, 4>(Part(6).first(ArrayMultiply(size, size)),
                                       {o_, o_, o_, o_}),
                   d1, d2, Square(3), occupied_);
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
    chart_.RotateVjpInto(Square(0).AsConst(), x, Square(3).AsConst(),
                         g.Storage(), Part(10));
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
      if (identity_origin_ && r_ == chart_.Orbitals() &&
          (!spatial || response_ready_)) {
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

  std::pair<std::size_t, std::size_t> LocalKets(
      const ExecutionContext& context) const {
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
      const auto n = panels_.one.shape()[0];
      // Reverse both spinor pairs, then conjugate. b,t are electronic
      // indices here, whereas i,j are local occupied indices.
      for (auto i = 0UZ; i < o_; ++i) {
        for (auto j = 0UZ; j < o_; ++j) {
          for (auto t = 0UZ; t < n; ++t) {
            eri.At({i * o_ + j, t}) =
                leg == 0
                    ? panels_.same.At({t, b, i, j})
                    : ArrayConjugate(leg == 2 && !spatial
                                         ? panels_.opposite.At({b, i, j, t})
                                         : panels_.cross.At({b, i, t, j}));
          }
        }
      }
      return;
    }
    if constexpr (!spatial)
      for (auto ij = 0UZ; ij < o_ * o_; ++ij) {
        PackSpinorPair(
            ij / o_, ij % o_, leg, b,
            NDArray<T, 2>(eri.Storage().subspan(ij * r_, r_), {1, r_}));
      }
  }

  // At fixed density the three differentiated legs give two linear maps
  // dF[b,q] = A[b,q,p,t] conj(delta[t,p]) + B[b,q,p,t] delta[t,p].
  bool PrepareResponseIndices(Allocator allocator, std::size_t& byte_limit) {
    const auto n = panels_.one.shape()[0];
    // An identity-chart direction and its adjoint touch only the
    // generator pairs. Never remove rows of the undifferentiated seed.
    const auto w = o_ * n;
    const auto mask = rows_.Span().first(w);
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
    if (!m || w < 16 || m > w - w / 8) {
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
    const bool alternating =
        !spatial && o > 1 && !panels_.packed && !prepared && [&] {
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
        }();
    for (auto axis = 0UZ; axis < kShiftedLegs.size(); ++axis) {
      const auto leg = kShiftedLegs[axis];
      if (alternating && leg == 2) {
        continue;
      }
      const bool skew = alternating && leg == 3;
      const auto dim = skew ? PairCount(o, PairKind::kAntisymmetric) : oo;
      const NDArray<T, 2> density(Part(9).first(dim * dim), {dim, dim});
      for (auto q = 0UZ, row = 0UZ; q < o; ++q) {
        for (auto p = 0UZ; p < (skew ? q : o); ++p, ++row) {
          for (auto i = 0UZ, col = 0UZ; i < o; ++i) {
            for (auto j = 0UZ; j < (skew ? i : o); ++j, ++col) {
              density.At({row, col}) = leg == 0   ? two(q, j, p, i)
                                       : leg == 2 ? two(q, j, i, p)
                                                  : two(q, p, i, j);
            }
          }
        }
      }
      // Reuse the completed shift's scratch indices. For a large inactive
      // determinant only a small fraction of this density is nonzero.
      const auto entries =
          rows_.Span().first(std::min(o * r_, density.Size() / 16));
      auto used = 0UZ;
      if (o > 16) {
        for (auto k = 0UZ; k < density.Size(); ++k) {
          if (density.data()[k] != T{}) {
            if (used == entries.size()) {
              ++used;
              break;
            }
            entries[used++] = k;
          }
        }
      }
      // The mixed buffer has room for o independent (ij,t) slices.
      const auto lanes = std::min(count, o);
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
            for (auto t = 0UZ; t < n; ++t) {
              for (auto i = 0UZ; i < o; ++i) {
                for (auto j = 0UZ; j < o; ++j) {
                  eri.At({i * o + j, t}) =
                      panels_.same.At({t, b, i, j}) -
                      ArrayConjugate(panels_.opposite.At({b, i, j, t}));
                }
              }
            }
          } else if (!prepared) {
            PackLeg(leg, b, eri);
          }
          // For RKB the mixed workspace has a spare electronic-sized half.
          auto data =
              compressed
                  ? Part(6).subspan((o + lane) * oo * n, oo * n)
                  : response_.Span().subspan(
                        ((!spatial && leg == 3 ? count : 0) + k) * oo * n,
                        oo * n);
          const NDArray<T, 2> block(data, {oo, n});
          const NDArray<T, 2> product(block.Storage().first(dim * n), {dim, n});
          const bool add = (!compressed && leg == 2) || (spatial && leg != 0);
          if (o > 16 && used <= entries.size()) {
            if (!add)
              std::ranges::fill(product.Storage(), T{});
            for (auto idx : entries.first(used)) {
              const NDArray<const T, 1> src(
                  eri.Storage().subspan((idx % dim) * n, n), {n});
              const NDArray<T, 1> dst(
                  product.Storage().subspan((idx / dim) * n, n), {n});
              ArrayCopyRange(src, dst, density.data()[idx], T{1}, 0, n);
            }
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
    const auto bra = Part(5);
    const auto ket = Part(7);
    for (auto i = 0UZ; i < width; ++i) {
      const auto u = compressed ? response_cols_[i] : i;
      const auto x = delta.At({column(u % n), occupied_[u / n]});
      bra[i] = ArrayConjugate(x);
      ket[i] = x;
    }
    FillInto(out, T{});
    const auto offset = compressed ? response_offsets_[first] : first * o;
    const auto num =
        compressed ? response_offsets_[first + count] - offset : count * o;
    const auto lanes = std::min(
        compressed ? num : count,
        as<std::size_t>(ThreadingFor(context_->Policy()).outer_threads));
    // Only electronic rows and occupied columns contribute to the tangent.
    const auto values = Part(6).first(width);
    const auto compute = [&] {
      if (count != n) {
        std::ranges::fill(values, T{});
      }
      context_->ForEach(lanes, [&](auto lane, WorkerContext) {
        const auto start =
            compressed ? lane * num / lanes : lane * count / lanes * o;
        const auto end = compressed ? (lane + 1) * num / lanes
                                    : (lane + 1) * count / lanes * o;
        const auto rows = end - start;
        const NDArray<T, 2> f(values.subspan(offset + start, rows), {rows, 1});
        for (auto side = 0UZ; side < (spatial ? 1UZ : 2UZ); ++side) {
          const NDArray<const T, 2> op(
              response_.Span().subspan((side * num + start) * width,
                                       rows * width),
              {rows, width});
          MatmulInto(op, NDArray<const T, 2>(side ? ket : bra, {width, 1}), f,
                     {}, T{1}, side ? T{1} : T{});
        }
      });
    };
    if (count == n) {
      compute();
    } else {
      context_->Sum(values, compute);
    }
    for (auto i = 0UZ; i < values.size(); ++i) {
      const auto u = compressed ? response_rows_[i] : i;
      out.At({column(u / o), occupied_[u % o]}) =
          T{2} * ArrayConjugate(values[i]);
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
        prefix.At({j, i}) = z;
        prefix.At({i, j}) = -ArrayConjugate(z);
      }
    }
    const auto seed = Square(2).AsConst();
    const auto tangent = Square(3);
    if (response_ready_ && (collective == context_ || context_->Size() == 1)) {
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
      auto value = tangent.At({j, i}) - ArrayConjugate(tangent.At({i, j}));
      value -= (std::real(seed.At({i, i})) + std::real(seed.At({j, j}))) * z;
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

  auto AllocatePanel(Allocator allocator, std::size_t count) const {
    // Real panels are fully overwritten. Complex elements need construction.
    if constexpr (std::is_trivially_default_constructible_v<T>) {
      return Buffer<T>::CreateForOverwrite(allocator, count);
    }
    return Buffer<T>::CreateParallel(
        allocator, count,
        context_ ? ThreadingFor(context_->Policy()).outer_threads : 1);
  }

  template <class F>
  void PanelRows(std::size_t count, F&& work) {
    if (context_ && Part(6).size() >= 65536 &&
        context_->Policy().blas.concurrent_calls == BlasSupport::kSupported &&
        ThreadingFor(context_->Policy()).outer_threads > 1) {
      context_->ForEach(count, [&](auto i, WorkerContext) { work(i); });
    } else {
      for (auto i = 0UZ; i < count; ++i)
        work(i);
    }
  }

  // Always return the (p,b,j,i) view consumed by AddElectronicLeg.
  NDArray<const T, 4> MixedProduct(NDArray<const T, 2> w, NDArray<T, 2> mixed,
                                   std::size_t first, std::size_t leg) {
    const auto n = panels_.one.shape()[0], o = o_, oo = o * o,
               width = mixed.shape()[1] / oo;
    const auto view = mixed.AsConst();
    if (active_data_.Size()) {
      const NDArray<const T, 2> input(
          active_layout_.Bind(active_data_.Span(), leg), {n, n * oo});
      MatmulInto(PanelExecution(), w,
                 input.SliceAxis(
                     1, NDArraySlice::Range(first * oo, (first + width) * oo)),
                 mixed);
      return view.template Reshape<4>({o, width, o, o});
    }
    const auto panel = leg ? panels_.opposite : panels_.cross;
    const auto input = panel.template Reshape<2>({n, n * oo});
    if (width == n) {
      MatmulInto(PanelExecution(), w, input, mixed);
      return leg ? view.template Reshape<4>({o, o, o, n})
                       .TransposeView({0, 3, 1, 2})
                 : view.template Reshape<4>({o, o, n, o})
                       .TransposeView({0, 2, 1, 3});
    }
    // A strip is contiguous within each (j,i) group, or each j for cross.
    const auto step = leg ? 1UZ : o;
    PanelRows(leg ? oo : o, [&](auto group) {
      const auto begin = (group * n + first) * step, count = width * step;
      MatmulInto(
          w, input.SliceAxis(1, NDArraySlice::Range(begin, begin + count)),
          NDArray<T, 2>(mixed.Storage().subspan(group * o * count, o * count),
                        {o, count}));
    });
    return leg ? view.template Reshape<4>({o, o, o, width})
                     .TransposeView({2, 3, 0, 1})
               : view.template Reshape<4>({o, o, width, o})
                     .TransposeView({1, 2, 0, 3});
  }

  void AddElectronicLeg(NDArray<T, 2> g, NDArray<const T, 4> mixed, bool leg) {
    const auto o = o_, oo = o * o, n = mixed.shape()[1];
    // MixedProduct returns an unconjugated view of the GEMM scratch.
    const auto stride = mixed.strides();
    PanelRows(n, [&](auto b) {
      for (auto i = 0UZ; i < o; ++i) {
        auto* dst = g.data() + (i * n + b) * oo;
        for (auto p = 0UZ; p < o; ++p) {
          const auto* src =
              mixed.data() + p * stride[0] + b * stride[1] + i * stride[3];
          for (auto j = 0UZ; j < o; ++j) {
            if (leg) {
              dst[p * o + j] += src[j * stride[2]];
            } else {
              dst[j * o + p] += ArrayConjugate(src[j * stride[2]]);
            }
          }
        }
      }
    });
  }

  // Differentiate the three legs other than the free ket. Pair exchange
  // exposes the third in opposite, simultaneous reversal the fourth in cross.
  void ElectronicLegs(NDArray<const T, 2> delta, std::size_t first,
                      NDArray<T, 2> w, NDArray<T, 2> g, NDArray<T, 2> mixed) {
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
    for (auto leg = 0UZ; leg < (spatial ? 1UZ : 2UZ); ++leg) {
      const auto view = MixedProduct(w.AsConst(), mixed, first, leg);
      AddElectronicLeg(g, view, leg != 0);
      if constexpr (spatial) {
        AddElectronicLeg(g, view, true);
      }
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
    ElectronicLegs(delta, 0, w, g, mixed);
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
      if (!panels_.electronic_index.empty() && !panels_.cross.Size() &&
          panels_.one.shape()[0] == o_) {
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
    auto offsets = offsets_.Span();
    auto rows = rows_.Span().first(o_ * r_);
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
    ArrayRequire(lanes > 0, ArrayErrorCode::kWorkspace);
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
      paired = paired_.Size() && PairedGemm(weights.AsConst(), begin, end, add);
    }
    if (!response_indices_.Size() && response_.Size() &&
        LocalKets(*context_) == std::pair{begin, width} &&
        response_.Size() == 5 * width * oo * n) {
      // A rank owns a range of kets. For each ket the entire occupied
      // pair is the GEMM row index, shared by the active and frozen models.
      const auto jobs = std::min({width, threads, scratch.size() / oo / o});
      each(jobs, [&](auto lane) {
        const NDArray<T, 2> response(scratch.subspan(lane * oo * o, oo * o),
                                     {oo, o});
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
                                      sparse_response);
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

  // Contract a local range of the free ket. The first-order mixed
  // derivative L supplies both G + L/2 for the trial and G + L for its
  // gradient.
  void ActiveTwoBody(MCSCFWMKShift<T> shift, NDArray<T, 4> g) {
    const auto n = panels_.one.shape()[0], o = o_, oo = o * o;
    const auto begin = shift.first_ket, width = std::min(n, shift.ket_count);
    ArrayRequire(begin <= n - width, ArrayErrorCode::kBounds);
    const auto slice = width * oo, all = n * oo;
    const NDArray<T, 2> w(Part(7), {o, width});
    const NDArray<T, 2> grad(Part(6).first(o * slice), {o, slice});
    // The RKB chart has space for a second panel beyond the electronic rows.
    const auto scratch = r_ / 2 >= n
                             ? Part(6).subspan(o * all, o * all)
                             : active_layout_.Bind(active_data_.Span(), 2);
    const NDArray<T, 2> temp(scratch.first(o * slice), {o, slice});
    ElectronicLegs(shift.delta, begin, NDArray<T, 2>(Part(7), {o, n}), grad,
                   temp);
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
  Buffer<T> response_;
  Buffer<std::size_t> response_indices_;
  std::span<const std::size_t> response_rows_, response_cols_,
      response_offsets_;
  std::size_t gradient_first_ = 0, gradient_count_ = 0;
  TensorMemoryPlan<T, 14> layout_;
  TensorMemoryPlan<T, 3> active_layout_;
  TensorMemoryPlan<T, 4> mixed_layout_;
  TensorMemoryPlan<double, 3> paired_layout_;
  Buffer<double> paired_;
  Buffer<T> data_, active_data_, fock_work_, mixed_data_;
  std::span<std::size_t> electronic_columns_;
  Buffer<std::size_t> local_, offsets_, rows_;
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

// The effective Fock uses the physical response of the same HF binding.
// Equal half-densities in both ROHF channels give the spin-free response.
template <class HF, LapackScalar T>
void MCSCFFockInto(const HF& hf, const SCFResult<T>& reference,
                   const CITrialOrbitals<std::type_identity_t<T>>* trial,
                   std::span<const std::size_t> closed,
                   std::span<const std::size_t> active,
                   NDArray<const T, 2> active_density, NDArray<T, 2> output,
                   ExecutionContext& context, std::size_t memory_limit,
                   std::span<const MCSCFOrbital> partition = {},
                   SCFSphericalCoulombView source = {},
                   bool direct_jk = false) {
  const auto& molecule = reference.Molecule();
  const auto n = reference.Frame().dimension;
  const auto rank = reference.Report().rank;
  const auto channels = reference.Channels();
  const bool dirac = reference.Frame().layout == AOFrameLayout::kRkb;
  const bool receiving = context.Rank() == 0;
  const auto limit = std::min(
      {memory_limit, context.MemoryLimit(), molecule.MaxMemoryBytes()});
  const auto live = ArraySizeAdd(reference.Bytes(), trial ? trial->Bytes() : 0);
  context.Require(live <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(molecule.GetAllocator(), limit - live);
  const auto work = budget.GetAllocator();
  Buffer<T> density, potential;
  NDArray<T, 3> d, v;
  NDArray<const T, 2> c;
  const auto shape = std::array{channels, n, n};
  const auto square = ArrayMultiply(n, n);
  context.Validate([&] {
    if constexpr (std::same_as<T, double>) {
      ArrayRequire(
          reference.Frame() ==
                  MakeAOFrame(molecule.View(), AoRepresentation::kSpherical) &&
              (channels == 1 || channels == 2),
          ArrayErrorCode::kLayout);
    } else {
      ArrayRequire(reference.Frame() == hf.Frame() && channels == 1,
                   ArrayErrorCode::kLayout);
    }
    ValidateCIColumns(active, closed, rank);
    ArrayRequire(
        std::ranges::equal(active_density.shape(),
                           std::array{active.size(), active.size()}) &&
            std::ranges::equal(output.shape(), std::array{rank, rank}) &&
            (partition.size() == rank || (!dirac && partition.empty())),
        ArrayErrorCode::kShape);
    ArrayRequire(output.IsContiguous() && !output.IsConjugated(),
                 ArrayErrorCode::kLayout);
    c = trial ? trial->Coefficients(reference) : reference.Coefficients();
    c = c.SliceAxis(1, NDArraySlice::Range(0, rank));
    ArrayCheckOutput(output, c, active_density, reference.Hcore());
    ArrayCheckScratch(active, output);
    ArrayCheckScratch(closed, output);
    ArrayCheckScratch(partition, output);
    if (!receiving) {
      return;
    }
    const auto elements = ArrayProduct(shape);
    density = AllocateSolverBuffer<T>(work, elements);
    potential = AllocateSolverBuffer<T>(work, elements);
    d = {density.Span(), shape};
    v = {potential.Span(), shape};
    const auto stride = std::max(closed.size(), active.size());
    auto packed = AllocateSolverBuffer<T>(work, ArrayMultiply(n, stride));
    const auto select = [&](std::span<const std::size_t> columns) {
      const NDArray<T, 2> dest(packed.Span(), {n, columns.size()});
      AO2MOSelection<T>{
          reference.Frame(), {reference.Identity(), 1}, c, columns}
          .PackInto(dest);
      return dest.AsConst();
    };
    const NDArray<T, 2> first(density.Span().first(square), {n, n});
    const auto c_closed = select(closed);
    const auto inverse = 1. / channels;
    constexpr auto filling = std::same_as<T, double> ? 2. : 1.;
    MatmulInto(c_closed, c_closed.Adjoint(), first, {}, T(filling * inverse));
    if (!active.empty()) {
      const auto width = active.size();
      auto product = AllocateSolverBuffer<T>(work, ArrayMultiply(n, width));
      const NDArray<T, 2> temp(product.Span(), {n, width});
      const auto c_active = select(active);
      const auto required = MatmulWorkspace(c_active, active_density, temp);
      auto scratch = AllocateSolverBuffer<T>(work, required);
      MatmulInto(c_active, active_density, temp, scratch.Span());
      MatmulInto(temp.AsConst(), c_active.Adjoint(), first, {}, T(inverse),
                 T{1});
    }
    if (channels == 2) {
      std::ranges::copy(first.Storage(),
                        density.Span().subspan(square).begin());
    }
  });
  auto available = budget.AvailableBytes();
  if (context.Size() > 1) {
    available = kMaxAllocation - context.MaxCount(kMaxAllocation - available);
  }
  const auto apply = [&](const auto& response, std::size_t) {
    response(reference.Frame(), d.AsConst(), v);
  };
  const auto response_limit = ArraySizeAdd(available, reference.Bytes());
  if constexpr (std::same_as<T, double> && requires {
                  hf.WithBorrowedCoulombResponse(context, reference, apply,
                                                 response_limit, source);
                }) {
    hf.WithBorrowedCoulombResponse(context, reference, apply, response_limit,
                                   source);
  } else if constexpr (requires {
                         hf.WithDirectResponse(context, reference, apply,
                                               response_limit);
                       }) {
    if (direct_jk) {
      hf.WithDirectResponse(context, reference, apply, response_limit);
    } else {
      hf.WithResponse(context, reference, apply, response_limit);
    }
  } else {
    hf.WithResponse(context, reference, apply, response_limit);
  }
  context.Validate([&] {
    if (receiving) {
      auto product = AllocateSolverBuffer<T>(work, ArrayMultiply(n, rank));
      const NDArray<T, 2> tmp(product.Span(), {n, rank});
      const NDArray<const T, 2> interaction(potential.Span().first(square),
                                            {n, n});
      MatmulInto(reference.Hcore(), c, tmp);
      MatmulInto(interaction, c, tmp, {}, T{1}, T{1});
      MatmulInto(c.Adjoint(), tmp.AsConst(), output);
      if (dirac) {
        // Apply the fixed no-pair projector before validating the Fock in
        // the electronic singles space. The Dirac sea cancels at a larger
        // energy scale and lies outside this operator's domain.
        for (auto p = 0UZ; p < rank; ++p) {
          if (partition[p] == MCSCFOrbital::kExcluded) {
            for (auto q = 0UZ; q < rank; ++q) {
              output.At({p, q}) = output.At({q, p}) = T{};
            }
          }
        }
      }
      CIProjectNativeMatrix(output);
    }
  });
  if (context.Size() > 1) {
    context.Broadcast(std::span(output.data(), output.Size()), 0);
  }
}

// Replicate packed real AO integrals for the local real or spinor transform.
inline Buffer<double> MCSCFPrepareSphericalCoulomb(const Mole& molecule,
                                                   GtoBackend backend,
                                                   std::size_t pairs,
                                                   BudgetAllocator<>& budget,
                                                   ExecutionContext& context,
                                                   bool partitioned = false) {
  const auto mol = molecule.View();
  const auto allocator = budget.GetAllocator();
  Buffer<double> storage;
  context.Validate([&] {
    storage =
        AllocateSolverBuffer<double>(allocator, ArrayMultiply(pairs, pairs));
  });
  std::exception_ptr failure;
  if (partitioned || context.Rank() == 0) {
    try {
      auto policy = context.Policy();
      if (policy.mode == ExecutionMode::kInnerBlas) {
        policy.mode = ExecutionMode::kSerial;
        policy.max_threads = 1;
      }
      auto local = context.Local(policy);
      auto admission = budget.ReserveBytes(sizeof(GtoPlan) + sizeof(local));
      ArrayRequire(bool(admission), ArrayErrorCode::kWorkspace);
      GtoRequest request(backend, GtoOperator::kCoulomb,
                         AoRepresentation::kSpherical);
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      const GtoPlan plan(request, mol, GtoSymmetry::kS4, allocator,
                         budget.AvailableBytes());
      const auto workers =
          std::min(plan.Size(), policy.mode == ExecutionMode::kOuterParallel
                                    ? as<std::size_t>(policy.max_threads)
                                    : 1UZ);
      const auto payload = plan.ExternalMemory();
      const auto external_bytes = ArraySizeAdd(
          ArrayMultiply(backend == GtoBackend::kLibcint ? 1UZ : workers,
                        payload.packing_payload_bytes),
          ArrayMultiply(workers, payload.batch_payload_bytes));
      auto external = budget.ReserveBytes(external_bytes);
      ArrayRequire(bool(external), ArrayErrorCode::kWorkspace);
      auto owner =
          molecule.ResourceOwner()->ReserveExternalBytes(external_bytes);
      const NDArray<double, 2> source(storage.Span(), {pairs, pairs});
      if (partitioned && context.Size() > 1) {
        plan.Into(mol, source.AsDynamic(), allocator, local,
                  as<std::size_t>(context.Rank()),
                  as<std::size_t>(context.Size()));
      } else {
        plan.Into(mol, source.AsDynamic(), allocator, local);
      }
      local.Close();
    } catch (...) {
      failure = std::current_exception();
    }
  }
  context.Validate([&] {
    if (failure) {
      std::rethrow_exception(failure);
    }
  });
  if (context.Size() > 1) {
    if (partitioned) {
      context.Sum(storage.Span());
    } else {
      context.Broadcast(storage.Span(), 0);
    }
  }
  return storage;
}

// The streamed and packed transforms both write into zeroed mixed panels.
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
  const auto start = [&](auto who) {
    return n / ranks * who + std::min(who, n % ranks);
  };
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
    work = AllocateSolverBuffer<T>(allocator, layout.elements);
  });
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
          if (ia.Size()) {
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
      const auto owned = ai.SliceAxis(1, range);
      contract(owned, ai, cross);
      if (ia.Size()) {
        contract(owned, ia, opposite);
      }
    });
    first += count;
  }
  work = {};
  // In the occupied prefix (pi|qj) and (pi|jq) are already in (pq|ij).
  // Further occupied indices may be non-contiguous and stay in the payload.
  auto prefix = 0UZ;
  while (prefix < o && ids.Data()[prefix] == prefix) {
    ++prefix;
  }
  // For each pair of electronic rows transmit q <= p only. The three
  // layouts map (p,q,i,j) to (q,p,j,i) with different conjugation rules.
  const auto finish = [&]<std::size_t axis>(NDArray<T, 4> block) {
    if (!block.Size()) {
      return;
    }
    const auto values = std::span(block.data(), block.Size());
    const auto gather = [&](const auto& offset) {
      ShareFittedRows(context, allocator, values, 1, block.Size(), offset);
    };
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
        gather([&](auto who) { return base(start(who)); });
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
      gather([&](auto who) { return start(who) * (block.Size() / n); });
    }
  };
  finish.template operator()<1>(same);
  finish.template operator()<2>(cross);
  finish.template operator()<3>(opposite);
  context.Validate([&] {
    context.ForEach(n, [&](auto row, WorkerContext) {
      for (auto block : {same, cross, opposite}) {
        const auto width = block.Size() / n;
        if (width) {
          for (auto v : std::span(block.data() + row * width, width)) {
            ArrayRequire(SolverFinite(v), ArrayErrorCode::kNumeric);
          }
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
    ExecutionContext& context, std::span<const double> resident = {}) {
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
    const auto transform = [&](NDArray<double, 4> output, auto p, const auto& q,
                               const auto& r, const auto& s) {
      const auto workers = as<std::size_t>(context.Size());
      const auto rank = as<std::size_t>(context.Rank());
      const auto rows = p.columns.size();
      const auto quotient = rows / workers, remainder = rows % workers;
      const auto begin = rank * quotient + std::min(rank, remainder);
      const auto end = begin + quotient + (rank < remainder);
      context.Validate([&] {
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
              32, execution);
          prepared.ExecuteInto(source, local);
        }
        if (scale != 1.) {
          for (auto& value : std::span(local.data(), local.Size())) {
            value *= scale;
          }
        }
      });
      if (context.Size() > 1) {
        context.Sum(std::span(output.data(), output.Size()));
      }
    };
    const auto transform_smaller_pair_first = [&] {
      const auto shape = same.shape();
      if (resident.empty() || !same.Size() ||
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
      if (context.Size() > 1) {
        FillInto(permuted, 0.);
      }
      try {
        transform(permuted, occupied, occupied, first, all);
      } catch (const ArrayError& error) {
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
    if (cross.Size()) {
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

template <LapackScalar T>
bool TryMCSCFMixedFittedInto(ExecutionContext& context, MoleView mol,
                             std::span<const std::size_t> occupied,
                             const AO2MOSelection<T>& full,
                             double coulomb_scale, NDArray<T, 4> g,
                             BudgetAllocator<>& budget) {
  auto occ = full;
  occ.columns = occupied;
  const auto n = full.columns.size(), o = occupied.size();
  const auto work = budget.GetAllocator();
  // (ij|ka): transform Qia once, then select Qij from that same slab.
  // Each Q range alone defines a Hermitian Coulomb contribution.
  try {
    context.Validate([&] {
      ArrayRequire(mol.coulomb && n && o && g.IsContiguous() &&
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
      const auto start = [&](auto i) {
        return aux / ranks * i + std::min(i, aux % ranks);
      };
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
      auto data = AllocateSolverBuffer<T>(work, ArrayMultiply(tile, width));

      for (auto q = first; q < end;) {
        const auto count = std::min(tile, end - q);
        const NDArray<T, 3> all(data.Span(), {count, o, n});
        const NDArray<T, 3> oo(data.Span().subspan(all.Size()), {count, o, o});
        AO2MOFactorsInto(mol, occ, full, all, work, budget.AvailableBytes(),
                         execution, T{}, q);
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
      for (auto x : g.Storage()) {
        ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
      }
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
      !((mol.coulomb || frame.dimension >= 24) &&
        TryMCSCFSpatialPackedCoulombInto(molecule, backend, coulomb_scale,
                                         wmk ? all : selected, all, selected, g,
                                         cross, budget, context, resident))) {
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
      ao != ArrayMultiply(rkb ? 4 : 2, frame.dimension) || !scale ||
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
        auto rotation =
            AllocateSolverBuffer<T>(allocator, ArrayMultiply(ao, ao));
        const NDArray<T, 2> angular(rotation.Span(), {ao, ao});
        GtoMolecularSpinorTransformInto(mol, angular, allocator);
        auto packing = AllocateSolverBuffer<T>(
            allocator, MatmulWorkspace(angular, c, product));
        MatmulInto(angular.AsConst(), c, product, packing.Span());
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
    MCSCFMixedScope scope = MCSCFMixedScope::kComplete) {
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
  context.MatchWords(std::array<std::uint64_t, 5>{as<std::uint64_t>(backend),
                                                  wmk, resident.size(),
                                                  occupied_only, partial});
  context.Validate([&] {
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
      if constexpr (Model::kDiracOptions.with_ssss &&
                    Model::kDiracOptions.interaction ==
                        DiracInteraction::kCoulomb) {
        return mol.coulomb ? model.CouplingCoefficients()[0] : 0.;
      }
      return 0.;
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
            values = AllocateSolverBuffer<T>(work, small.elements);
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
    const bool prefer_packed =
        layout.Bytes() > budget.AvailableBytes() ||
        half_bytes > budget.AvailableBytes() -
                         std::min(layout.Bytes(), budget.AvailableBytes()) ||
        (n > 32 && o && n / o >= 4) || n > 128;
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
            storage = AllocateSolverBuffer<T>(work, compact.elements);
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
  context.Validate([&] {
    auto storage = Buffer<T>::CreateParallel(
        work, layout.elements, ThreadingFor(context.Policy()).outer_threads);
    if (!storage) {
      throw std::bad_alloc();
    }
    values = std::move(storage).Value();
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
            g.template Reshape<4>({o, o, o, n}), budget);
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
