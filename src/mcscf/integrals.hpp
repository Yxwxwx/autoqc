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

#include "ao2mo/relativistic.hpp"
#include "ao2mo/storage.hpp"
#include "ci/integrals.hpp"
#include "ci/orbital_frame.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/wmk.hpp"
#include "mol/gto.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "utils/cast.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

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

// Exact and WMK model frames share the same inactive-vacuum convention.
// The occupied list is closed first, then active, each in its physical order.
template <bool spatial, LapackScalar T>
double MCSCFNormalOrderInto(NDArray<const T, 2> h, NDArray<const T, 4> g,
                            std::span<const std::size_t> occupied,
                            double classical_energy, NDArray<T, 2> active_h,
                            NDArray<T, 4> active_g) {
  const auto o = occupied.size(), n = h.shape()[1], a = active_h.shape()[0];
  ArrayRequire(o <= n && a <= o && h.shape()[0] == o &&
                   active_h.shape()[1] == a &&
                   std::ranges::equal(g.shape(), std::array{o, n, o, o}) &&
                   std::ranges::equal(active_g.shape(), std::array{a, a, a, a}),
               ArrayErrorCode::kShape);
  ArrayRequire(std::isfinite(classical_energy), ArrayErrorCode::kNumeric);
  ValidateCIColumns(occupied, {}, n);
  ArrayCheckOutput(active_h, active_g, h, g);
  ArrayCheckOutput(active_g, h, g);
  ArrayCheckScratch(occupied, active_h, active_g);
  const auto core = o - a;
  const auto eri = [&](auto p, auto q, auto r, auto s) {
    return g.At({p, occupied[q], r, s});
  };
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
    rows_ = AllocateSolverBuffer<std::size_t>(allocator, ArrayMultiply(o_, r_));
    std::iota(local_.Span().begin(), local_.Span().end(), 0UZ);
    FillInto(Square(0), T{});
    for (auto p = 0UZ; p < r_; ++p) {
      Square(0).At({p, p}) = T{1};
    }
    std::ranges::fill(Part(11), T{});
  }

  bool TryPrepareActivePairs(Allocator allocator, std::size_t byte_limit) {
    const auto n = panels_.one.shape()[0];
    if (!o_ || o_ > n || n > electronic_columns_.size() ||
        !panels_.same.IsContiguous() || panels_.same.IsConjugated()) {
      return false;
    }
    const auto rr = ArrayMultiply(n, n), oo = ArrayMultiply(o_, o_);
    active_layout_ = {};
    active_layout_.Add(std::array{rr, oo});
    active_layout_.Add(std::array{spatial ? 0UZ : rr, oo});
    active_layout_.Add(std::array{oo, rr});
    active_layout_.Add(std::array{oo, oo});
    if (active_layout_.Bytes() > byte_limit) {
      return false;
    }
    auto storage =
        Buffer<T>::CreateForOverwrite(allocator, active_layout_.elements);
    if (!storage) {
      return false;
    }
    active_data_ = std::move(storage).Value();
    electronic_columns_.fill(r_);
    for (auto p = 0UZ; p < r_; ++p) {
      if (const auto i = Electronic(p); i < n) {
        electronic_columns_[i] = p;
      }
    }
    ValidateCIColumns(std::span(electronic_columns_).first(n), {}, r_);
    CopyInto(panels_.cross.TransposeView({0, 2, 1, 3}),
             NDArray<T, 4>(active_layout_.Bind(active_data_.Span(), 0),
                           {n, n, o_, o_}));
    if constexpr (!spatial) {
      CopyInto(panels_.opposite.TransposeView({0, 3, 1, 2}),
               NDArray<T, 4>(active_layout_.Bind(active_data_.Span(), 1),
                             {n, n, o_, o_}));
    }
    return true;
  }

  bool TryPrepareMixedGemm(Allocator allocator, std::size_t byte_limit) {
    if (r_ > 64 || o_ > 16 || !o_ || !panels_.electronic_index.empty() ||
        !panels_.same.IsContiguous() || panels_.same.IsConjugated() ||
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
    const bool prepared = mixed_data_.Size() != 0;
    mixed_data_ = {};
    return prepared;
  }

  bool ReleaseActivePairs() {
    const bool prepared = active_data_.Size() != 0;
    active_data_ = {};
    return prepared;
  }

  bool TryPrepareFockContraction(Allocator allocator, std::size_t byte_limit,
                                 std::size_t active) {
    const auto count = MCSCFGeneralizedFockWorkspace(r_, active);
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

  double Active(NDArray<const T, 1> x, double classical, NDArray<T, 2> one,
                NDArray<T, 4> two) {
    chart_.RotateInto(Square(0).AsConst(), x, Square(4));
    CopyInto(Unitary(), Square(1));
    for (auto p = 0UZ; p < r_; ++p) {
      Square(1).At({p, p}) -= T{1};
    }
    const auto shift = PrepareShift(Square(1).AsConst());
    const NDArray<T, 2> h(Part(8), {o_, o_});
    const NDArray<T, 4> g(Part(9), {o_, o_, o_, o_});
    Transform<MCSCFWMKTransform::kActive>(shift, h, g);
    return MCSCFNormalOrderInto<spatial>(h.AsConst(), g.AsConst(),
                                         local_.Span(), classical, one, two);
  }

  // Optimize inactive–active rotations using the complete occupied-space
  // transform. No AO sweep or discarded cubic/quartic term enters this phase.
  double ActiveExactOccupied(NDArray<const T, 1> x, double classical,
                             NDArray<T, 2> one, NDArray<T, 4> two) {
    chart_.RotateInto(Square(0).AsConst(), x, Square(4));
    const auto size = ArrayMultiply(o_, o_);
    const NDArray<T, 2> rotation(Part(1).first(size), {o_, o_});
    const NDArray<T, 2> h(Part(8), {o_, o_}), hp(Part(5).first(size), {o_, o_});
    const std::array shape{o_, o_, o_, o_};
    const NDArray<T, 4> g(Part(9), shape), gp(Part(6).first(g.Size()), shape);
    for (auto p = 0UZ; p < o_; ++p) {
      for (auto q = 0UZ; q < o_; ++q) {
        rotation.At({p, q}) = Unitary().At({occupied_[p], occupied_[q]});
        h.At({p, q}) = panels_.OneBody(occupied_[p], occupied_[q]);
        for (auto r = 0UZ; r < o_; ++r) {
          for (auto s = 0UZ; s < o_; ++s) {
            g.At({p, q, r, s}) = panels_.ERI(
                {occupied_[p], occupied_[q], occupied_[r], occupied_[s]});
          }
        }
      }
    }
    const auto u = rotation.AsConst();
    MCSCFWMKOccupiedLegInto(u, hp, h.AsConst(), 0);
    MCSCFWMKOccupiedLegInto(u, h, hp.AsConst(), 1);
    MCSCFWMKOccupiedLegInto(u, gp, g.AsConst(), 0);
    MCSCFWMKOccupiedLegInto(u, g, gp.AsConst(), 2);
    MCSCFWMKOccupiedLegInto(u, gp, g.AsConst(), 3);
    MCSCFWMKOccupiedLegInto(u, g, gp.AsConst(), 1);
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
                   d1, d2, Square(3), true);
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
      if constexpr (kComplexIdentityChart) {
        identity_origin_ = std::ranges::all_of(
            origin.Storage(), [](T value) { return value == T{}; });
      }
      chart_.RotateInto(Square(0).AsConst(), x, Square(1));
      for (auto p = 0UZ; p < r_; ++p) {
        Square(1).At({p, p}) -= T{1};
      }
    } else {
      if constexpr (kComplexIdentityChart) {
        identity_origin_ = true;
      }
      FillInto(origin, T{});
      FillInto(Square(1), T{});
    }
    Seed<false>(Square(1).AsConst(), d1, d2, Square(2));
  }

  void Hessian(NDArray<const T, 1> q, NDArray<const T, 2> d1,
               NDArray<const T, 4> d2, NDArray<T, 1> bq) {
    const NDArray<const T, 1> origin(Part(11), {chart_.Coordinates()});
    const NDArray<T, 1> direction(Part(12), {chart_.Coordinates()}),
        adjoint(Part(13), {chart_.Coordinates()});
    CopyInto(q, direction);
    if constexpr (kComplexIdentityChart) {
      // shortcut: use the identity-origin sweep on the measured compact
      // spinor charts until larger cases have a performance baseline.
      if (identity_origin_ && r_ <= 32 && r_ == chart_.Orbitals()) {
        IdentityHessian(direction.AsConst(), d1, d2, adjoint);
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

  // At the zero chart origin a unit rotation needs only two free columns.
  double RealOriginHessianDiagonal(std::array<std::size_t, 2> pair,
                                   NDArray<const double, 2> d1,
                                   NDArray<const double, 4> d2)
    requires(spatial && std::same_as<T, double>)
  {
    const auto [i, j] = pair;
    const auto linear = [&](auto indices, const auto& read) {
      double value = 0.;
      for (auto axis = 0UZ; axis < indices.size(); ++axis) {
        if (axis == 1) {
          continue;
        }
        auto shifted = indices;
        if (indices[axis] == i) {
          shifted[axis] = j;
          value += read(shifted);
        } else if (indices[axis] == j) {
          shifted[axis] = i;
          value -= read(shifted);
        }
      }
      return value;
    };
    const NDArray<double, 2> h(Part(5).first(2 * o_), {o_, 2});
    const NDArray<double, 4> g(Part(6).first(2 * o_ * o_ * o_),
                               {o_, 2, o_, o_});
    const NDArray<double, 2> f(Part(7).first(2 * o_), {2, o_});
    for (auto p = 0UZ; p < o_; ++p) {
      for (auto b = 0UZ; b < pair.size(); ++b) {
        h.At({p, b}) = linear(std::array{occupied_[p], pair[b]}, [&](auto x) {
          return panels_.OneBody(x[0], x[1]);
        });
        for (auto q = 0UZ; q < o_; ++q) {
          for (auto r = 0UZ; r < o_; ++r) {
            g.At({p, b, q, r}) = linear(
                std::array{occupied_[p], pair[b], occupied_[q], occupied_[r]},
                [&](auto x) { return panels_.ERI(x); });
          }
        }
      }
    }
    MCSCFGeneralizedFockInto<true>(h.AsConst(), g.AsConst(), d1, d2, f);
    const auto p = panels_.occupied_index[i], q = panels_.occupied_index[j];
    const auto seed = Square(2);
    // Group the response and chart curvature in the VJP/JVP row order.
    const auto left = -(q < o_ ? 2. * f.At({0, q}) : 0.) - seed.At({i, i});
    const auto right = (p < o_ ? 2. * f.At({1, p}) : 0.) - seed.At({j, j});
    return left + right;
  }

 private:
  static constexpr bool kComplexIdentityChart =
      !spatial && std::same_as<T, std::complex<double>> &&
      std::same_as<Chart, SCFOrbitalChart>;

  void IdentityHessian(NDArray<const T, 1> direction, NDArray<const T, 2> d1,
                       NDArray<const T, 4> d2, NDArray<T, 1> out)
    requires(kComplexIdentityChart)
  {
    const auto pairs = chart_.Pairs();
    const auto prefix = Square(1);
    FillInto(prefix, T{});
    for (auto k = 0UZ; k < pairs.size(); ++k) {
      const auto [i, j] = pairs[k];
      const auto z = direction.At({k});
      ArrayRequire(SolverFinite(z), ArrayErrorCode::kNumeric);
      prefix.At({j, i}) = z;
      prefix.At({i, j}) = -std::conj(z);
    }
    const auto seed = Square(2).AsConst();
    const auto tangent = Square(3);
    Seed<true>(prefix.AsConst(), d1, d2, tangent);
    const auto finite = [](T value) { return SolverFinite(value); };
    ArrayRequire(std::ranges::all_of(seed.Storage(), finite) &&
                     std::ranges::all_of(tangent.Storage(), finite),
                 ArrayErrorCode::kNumeric);
    // At identity, the chart JVP is a sum of generators. Remove the current
    // pair from the prefix while accumulating adjoints of the visited suffix.
    for (auto k = pairs.size(); k-- > 0;) {
      const auto [i, j] = pairs[k];
      const auto z = direction.At({k});
      prefix.At({j, i}) = prefix.At({i, j}) = T{};
      auto value = tangent.At({j, i}) - std::conj(tangent.At({i, j}));
      value -= (seed.At({i, i}).real() + seed.At({j, j}).real()) * z;
      for (auto p = 0UZ; p < r_; ++p) {
        const auto a = seed.At({p, i}), b = seed.At({p, j});
        value +=
            a * std::conj(prefix.At({p, j})) - std::conj(b) * prefix.At({p, i});
        if (z != T{}) {
          tangent.At({p, i}) -= z * b;
          tangent.At({p, j}) += std::conj(z) * a;
        }
      }
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
      out.At({k}) = value;
    }
  }

  std::span<T> Part(std::size_t i) {
    return layout_.Bind(data_.Span(), i);
  }
  NDArray<T, 2> Square(std::size_t i) {
    return {Part(i), {r_, r_}};
  }
  template <bool response>
  void Seed(NDArray<const T, 2> delta, NDArray<const T, 2> d1,
            NDArray<const T, 4> d2, NDArray<T, 2> out) {
    const NDArray<T, 2> h(Part(5), {o_, r_});
    const NDArray<T, 4> g(Part(6), {o_, r_, o_, o_});
    const auto shift = PrepareShift(delta);
    Transform<response ? MCSCFWMKTransform::kHessian
                       : MCSCFWMKTransform::kGradient>(shift, h, g);
    const bool sparse_response = spatial && response && shift.rows.size() <= 2;
    PopulateSeed(h.AsConst(), g.AsConst(), d1, d2, out, false, sparse_response);
  }

  MCSCFWMKShift<T> PrepareShift(NDArray<const T, 2> delta) {
    auto offsets = offsets_.Span();
    auto rows = rows_.Span();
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
    MCSCFWMKPolynomialInto<mode>(
        panels_, shift,
        [&](const auto& p) { return panels_.OneBody(p[0], p[1]); }, h);
    if constexpr (mode == MCSCFWMKTransform::kActive) {
      if (active_data_.Size() && !shift.rows.empty()) {
        ActiveTwoBody(shift.delta, g);
        return;
      }
    } else if (mixed_data_.Size() && (spatial || shift.rows.size() > o_)) {
      MixedGemm<mode>(shift.delta, g);
      return;
    }
    if constexpr ((spatial || !std::same_as<T, double>) &&
                  mode != MCSCFWMKTransform::kActive) {
      // Each mixed row owns its output for both scalar types.
      const auto plain = [](auto panel) {
        return panel.IsContiguous() && !panel.IsConjugated();
      };
      if (panels_.electronic_index.empty() && plain(panels_.same) &&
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
                    NDArray<T, 2> out, bool exact_occupied,
                    bool sparse_response = false) {
    const auto n = h.shape()[1];
    const NDArray<T, 2> f(Part(7).first(ArrayMultiply(n, o_)), {n, o_});
    MCSCFGeneralizedFockInto<spatial>(h, g, d1, d2, f, fock_work_.Span(),
                                      sparse_response);
    FillInto(out, T{});
    for (auto p = 0UZ; p < n; ++p) {
      for (auto q = 0UZ; q < o_; ++q) {
        out.At({exact_occupied ? occupied_[p] : p, occupied_[q]}) =
            T{2} * ArrayConjugate(f.At({p, q}));
      }
    }
  }

  std::size_t Electronic(std::size_t p) const {
    return panels_.electronic_index.empty() ? p : panels_.electronic_index[p];
  }

  // Each packed contraction accounts for two equivalent leg pairs in T = U-I.
  void ActiveTwoBody(NDArray<const T, 2> delta, NDArray<T, 4> g) {
    const auto n = panels_.one.shape()[0], rr = n * n, oo = o_ * o_;
    const auto columns = std::span(electronic_columns_).first(n);
    const auto matrix = [&](std::size_t i, std::array<std::size_t, 2> shape) {
      return NDArray<T, 2>(active_layout_.Bind(active_data_.Span(), i), shape);
    };
    const auto weight = matrix(2, {oo, rr}), block = matrix(3, {oo, oo});
    const auto pair = [&](std::size_t a, std::size_t b) { return a * o_ + b; };
    const NDArray<const T, 2> same(
        panels_.same.Storage().subspan(panels_.same.Origin(),
                                       panels_.same.Size()),
        {rr, oo});
    enum class PairSide { kSame, kBra, kOpposite };
    const auto transform = [&](PairSide side, NDArray<const T, 2> input) {
      const auto leg_size = o_ * n, slice_size = n * oo;
      if (panels_.electronic_index.empty() &&
          o_ * slice_size + 3 * leg_size <= weight.Size()) {
        const auto work = weight.Storage();
        const NDArray<T, 2> left(work.first(leg_size), {o_, n});
        const NDArray<T, 2> right(work.subspan(leg_size, leg_size), {o_, n});
        const NDArray<T, 2> delta_right(work.subspan(2 * leg_size, leg_size),
                                        {o_, n});
        const NDArray<T, 2> intermediate(
            work.subspan(3 * leg_size, o_ * slice_size), {o_, slice_size});
        // The same pair uses delta*U + I*delta to avoid subtracting
        // the unrotated integrals from two nearly equal contractions.
        for (auto i = 0UZ; i < o_; ++i) {
          for (auto p = 0UZ; p < n; ++p) {
            const auto x = delta.At({columns[p], occupied_[i]});
            left.At({i, p}) = ArrayConjugate(x);
            delta_right.At({i, p}) = x;
            right.At({i, p}) = side == PairSide::kBra ? ArrayConjugate(x) : x;
            if (side == PairSide::kSame && columns[p] == occupied_[i]) {
              right.At({i, p}) += T{1};
            }
          }
        }
        MatmulInto(left.AsConst(), input.template Reshape<2>({n, slice_size}),
                   intermediate);
        for (auto i = 0UZ; i < o_; ++i) {
          const NDArray<const T, 2> half(
              intermediate.Storage().subspan(i * slice_size, slice_size),
              {n, oo});
          const NDArray<T, 2> output(
              block.Storage().subspan(i * o_ * oo, o_ * oo), {o_, oo});
          MatmulInto(right.AsConst(), half, output);
          if (side == PairSide::kSame) {
            const NDArray<const T, 2> unshifted(
                input.Storage().subspan(
                    input.Origin() + occupied_[i] * slice_size, slice_size),
                {n, oo});
            MatmulInto(delta_right.AsConst(), unshifted, output, std::span<T>{},
                       T{1}, T{1});
          }
        }
      } else {
        for (auto i = 0UZ; i < o_; ++i) {
          for (auto j = 0UZ; j < o_; ++j) {
            const auto a = occupied_[i], b = occupied_[j];
            for (auto p = 0UZ; p < n; ++p) {
              const auto x = ArrayConjugate(delta.At({columns[p], a}));
              for (auto q = 0UZ; q < n; ++q) {
                auto y = delta.At({columns[q], b});
                if (side == PairSide::kBra) {
                  y = ArrayConjugate(y);
                }
                auto value = x * y;
                if (side == PairSide::kSame) {
                  if (columns[p] == a) {
                    value += y;
                  }
                  if (columns[q] == b) {
                    value += x;
                  }
                }
                weight.At({pair(i, j), p * n + q}) = value;
              }
            }
          }
        }
        MatmulInto(weight.AsConst(), input, block);
      }
      for (auto i = 0UZ; i < o_; ++i) {
        for (auto j = 0UZ; j < o_; ++j) {
          for (auto k = 0UZ; k < o_; ++k) {
            for (auto l = 0UZ; l < o_; ++l) {
              auto& value = g.At({i, j, k, l});
              if (side == PairSide::kSame) {
                value = panels_.same.At({Electronic(occupied_[i]),
                                         Electronic(occupied_[j]), k, l}) +
                        block.At({pair(i, j), pair(k, l)}) +
                        block.At({pair(k, l), pair(i, j)});
              } else if (side == PairSide::kBra) {
                value += block.At({pair(i, k), pair(j, l)}) +
                         ArrayConjugate(block.At({pair(j, l), pair(i, k)}));
                if constexpr (spatial) {
                  // Real cross-pair terms have the same contracted block.
                  value += block.At({pair(i, l), pair(j, k)}) +
                           block.At({pair(k, j), pair(l, i)});
                }
              } else {
                value += block.At({pair(i, l), pair(j, k)}) +
                         block.At({pair(k, j), pair(l, i)});
              }
            }
          }
        }
      }
    };
    transform(PairSide::kSame, same);
    transform(PairSide::kBra, matrix(0, {rr, oo}).AsConst());
    if constexpr (!spatial) {
      transform(PairSide::kOpposite, matrix(1, {rr, oo}).AsConst());
    }
  }

  const Chart& chart_;
  MCSCFWMKIntegrals<T> panels_;
  std::span<const std::size_t> occupied_;
  std::size_t r_, o_;
  ExecutionContext* context_;
  bool identity_origin_ = true;
  TensorMemoryPlan<T, 14> layout_;
  TensorMemoryPlan<T, 4> active_layout_;
  TensorMemoryPlan<T, 4> mixed_layout_;
  Buffer<T> data_, active_data_, fock_work_, mixed_data_;
  std::array<std::size_t, kExtendedActivePairLimit> electronic_columns_{};
  Buffer<std::size_t> local_, offsets_, rows_;
};

// Eq. (27). An occupied-only rotation preserves the mixed-panel domains.
template <LapackScalar T, class Use>
void WithRebasedWMKPanels(MCSCFWMKIntegrals<T> panels, NDArray<const T, 2> u,
                          std::span<const std::size_t> occupied,
                          Allocator allocator, std::size_t limit,
                          ExecutionContext& context, Use&& use) {
  const auto n = panels.one.shape()[0], o = occupied.size();
  const auto largest = std::max({panels.one.Size(), panels.same.Size(),
                                 panels.cross.Size(), panels.opposite.Size()});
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
    for (auto size : {panels.one.Size(), panels.same.Size(),
                      panels.cross.Size(), panels.opposite.Size(), largest,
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
      if (!source.Size()) {
        return source;
      }
      std::array<std::size_t, rank> shape{};
      std::ranges::copy(source.shape(), shape.begin());
      const NDArray<T, rank> first(bind(4).first(source.Size()), shape),
          second(bind(slot), shape);
      for (auto axis = 0UZ; axis < rank; ++axis) {
        const auto rotation = is_internal[axis] ? internal : electronic;
        const auto output = axis % 2 ? second : first;
        MCSCFWMKOccupiedLegInto(rotation.AsConst(), output, source, axis);
        source = output.AsConst();
      }
      return source;
    };
    panels.one = rotate(panels.one, 0, {false, false});
    panels.same = rotate(panels.same, 1, {false, false, true, true});
    panels.cross = rotate(panels.cross, 2, {false, true, false, true});
    panels.opposite = rotate(panels.opposite, 3, {false, true, true, false});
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
inline bool TryMCSCFSpatialPackedCoulombInto(
    const Mole& molecule, GtoBackend backend, double scale,
    const AO2MOSelection<double>& first, const AO2MOSelection<double>& all,
    const AO2MOSelection<double>& occupied, NDArray<double, 4> same,
    NDArray<double, 4> cross, BudgetAllocator<>& budget,
    ExecutionContext& context, std::span<const double> resident = {}) {
  const auto frame = first.frame;
  if (backend != GtoBackend::kLibcint && backend != GtoBackend::kMd) {
    return false;
  }
  const auto pairs = PairCount(frame.dimension, PairKind::kSymmetric);
  if (!context.AgreePrepared([&] {
        ArrayRequire(
            resident.empty() || resident.size() == ArrayMultiply(pairs, pairs),
            ArrayErrorCode::kShape);
        return pairs != 0 &&
               (!resident.empty() || pairs <= budget.AvailableBytes() /
                                                  (4 * sizeof(double)) / pairs);
      })) {
    return false;
  }
  try {
    const auto temporary =
        resident.empty() ? MCSCFPrepareSphericalCoulomb(
                               molecule, backend, pairs, budget, context, true)
                         : Buffer<double>{};
    const auto payload = resident.empty() ? temporary.Span() : resident;
    const auto source = AO2MORealPackedWorkspace::Source::Trusted(
        NDArray<const double, 1>(payload, {payload.size()}),
        {frame, frame, frame, frame}, {frame.identity, 1});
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
        AO2MORealPackedWorkspace prepared(
            source, request, budget.GetAllocator(), budget.AvailableBytes(), 32,
            execution);
        const auto local = output.SliceAxis(0, NDArraySlice::Range(begin, end));
        prepared.ExecuteInto(source, local);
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

// Prepare the current physical mixed frame used by the exact orbital
// derivative. The complete MO space occurs on only one of the four legs.
// The AO pass is distributed by existing pair relays. The callback receives
// the same compact mixed block on each rank and must not retain the views.
// For the exact WMK internal fit, all four MO indices stay occupied.
template <bool wmk = false, class Use>
void WithMCSCFSpatialMixedFrame(const SCFResult<double>& reference,
                                const CITrialOrbitals<double>* trial,
                                std::span<const std::size_t> occupied,
                                GtoBackend backend, double coulomb_scale,
                                ExecutionContext& context, Use&& consume,
                                std::size_t memory_limit = kMaxAllocation,
                                bool occupied_only = false,
                                std::span<const double> resident = {}) {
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
  context.MatchWords(std::array<std::uint64_t, 4>{
      as<std::uint64_t>(backend), std::bit_cast<std::uint64_t>(coulomb_scale),
      wmk, occupied_only});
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
    if (occupied_only) {
      MCSCFMixedOneBodyInto<true>(reference.Hcore(), selected, h, work);
    } else {
      MCSCFMixedOneBodyInto(reference.Hcore(), wmk ? all : selected, h, work);
    }
    FillInto(g, 0.);
    if (wmk && !occupied_only) {
      FillInto(cross, 0.);
    }
  });
  if (coulomb_scale != 0. && o != 0 &&
      !(frame.dimension >= 24 &&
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
    std::forward<Use>(consume)(version, h.AsConst(), g.AsConst());
  }
}

// Spin-free Coulomb is invariant under the exact AO spinor basis change.
// The real AO matrix is built once per frame. Ranks transform disjoint
// blocks of the first MO index before sharing the completed mixed panels.
template <bool wmk>
bool TryMCSCFSpinorCoulombInto(const Mole& molecule, GtoBackend backend,
                               AO2MODataVersion version,
                               NDArray<const std::complex<double>, 2> c,
                               std::span<const std::size_t> occupied,
                               double scale, NDArray<std::complex<double>, 4> g,
                               NDArray<std::complex<double>, 4> cross,
                               NDArray<std::complex<double>, 4> opposite,
                               BudgetAllocator<>& budget,
                               ExecutionContext& context) {
  using T = std::complex<double>;
  const auto mol = molecule.View();
  const auto frame = MakeAOFrame(mol, AoRepresentation::kSpherical);
  const auto ao = c.shape()[0], n = c.shape()[1];
  ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
  // The smallest frames use the direct quartet path without AO staging.
  if (ao < 14 || ao != ArrayMultiply(2, frame.dimension) || !scale ||
      (backend != GtoBackend::kLibcint && backend != GtoBackend::kMd)) {
    return false;
  }
  const auto allocator = budget.GetAllocator();
  const auto pairs = PairCount(frame.dimension, PairKind::kSymmetric);
  const auto segment = [&](std::size_t size, int rank) {
    const auto workers = as<std::size_t>(context.Size());
    const auto worker = as<std::size_t>(rank);
    const auto quotient = size / workers, remainder = size % workers;
    const auto first = worker * quotient + std::min(worker, remainder);
    return std::pair{first, first + quotient + (worker < remainder)};
  };
  try {
    const auto storage =
        MCSCFPrepareSphericalCoulomb(molecule, backend, pairs, budget, context);
    const NDArray<const double, 2> source(storage.Span(), {pairs, pairs});
    context.Validate([&] {
      auto converted = AllocateSolverBuffer<T>(allocator, ArrayMultiply(ao, n));
      const NDArray<T, 2> product(converted.Span(), {ao, n});
      {
        auto rotation =
            AllocateSolverBuffer<T>(allocator, ArrayMultiply(ao, ao));
        const NDArray<T, 2> angular(rotation.Span(), {ao, ao});
        GtoMolecularSpinorTransformInto(mol, angular, allocator);
        auto packing = AllocateSolverBuffer<T>(
            allocator, MatmulWorkspace(angular, c, product));
        MatmulInto(angular.AsConst(), c, product, packing.Span());
      }
      auto columns = AllocateSolverBuffer<std::size_t>(allocator, n);
      std::iota(columns.Span().begin(), columns.Span().end(), 0UZ);
      const auto policy = context.Policy();
      const EinsumExecutionPolicy execution{
          policy.mode == ExecutionMode::kSerial ? 1 : policy.max_threads,
          EinsumThreading::kAuto, policy.blas};
      const auto transform = [&](NDArray<T, 4> output, auto p, auto q, auto r,
                                 auto s) {
        const auto [begin, end] = segment(p.size(), context.Rank());
        if (begin == end) {
          return;
        }
        const auto select = [&](std::size_t spin) {
          const auto d = frame.dimension;
          const auto spin_coefficients = product.AsConst().SliceAxis(
              0, NDArraySlice::Range(spin * d, (spin + 1) * d));
          const auto make = [&](auto indices) {
            return AO2MOSelection<T>{frame, version, spin_coefficients,
                                     indices};
          };
          return GeneralAO2MO(make(p.subspan(begin, end - begin)), make(q),
                              make(r), make(s));
        };
        AO2MOSpinorWorkspace prepared(frame, select(0), select(1), allocator,
                                      budget.AvailableBytes(),
                                      AO2MOPacking::kS4);
        const auto local = output.SliceAxis(0, NDArraySlice::Range(begin, end));
        prepared.ExecuteInto(source, local, execution);
        for (auto& value : std::span(local.data(), local.Size())) {
          value *= scale;
          ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
        }
      };
      const std::span<const std::size_t> all = columns.Span();
      transform(g, wmk ? all : occupied, all, occupied, occupied);
      if constexpr (wmk) {
        transform(cross, all, occupied, all, occupied);
        transform(opposite, all, occupied, occupied, all);
      }
    });
    if (context.Size() > 1) {
      const auto share = [&](NDArray<T, 4> output) {
        for (int worker = 0; worker < context.Size(); ++worker) {
          const auto [begin, end] = segment(output.shape()[0], worker);
          if (begin != end) {
            const auto local =
                output.SliceAxis(0, NDArraySlice::Range(begin, end));
            context.Broadcast(std::span(local.data(), local.Size()), worker);
          }
        }
      };
      share(g);
      if constexpr (wmk) {
        share(cross);
        share(opposite);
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
    std::size_t memory_limit = kMaxAllocation) {
  using T = std::complex<double>;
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
  context.MatchWords(
      std::array<std::uint64_t, 2>{as<std::uint64_t>(backend), wmk});
  context.Validate([&] {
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
    values = AllocateSolverBuffer<T>(work, layout.elements);
  });
  const auto version = MCSCFMixedVersion(reference, c);
  std::array<std::uint64_t, BasisDigest{}.size()> words{};
  std::ranges::copy(version.identity, words.begin());
  context.MatchWords(words);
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
    MCSCFMixedOneBodyInto<wmk && kDirac>(reference.Hcore(), selected, h, work);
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
      workspace.PairBlocksInto(frame, c, blocks, tasks);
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
  if constexpr (!kDirac) {
    if (g.Size()) {
      transformed = TryMCSCFSpinorCoulombInto<wmk>(
          molecule, backend, version, c, occupied, model.CoulombScale(), g,
          cross, opposite, budget, context);
    }
  }
  if (g.Size() && !transformed) {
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
    std::forward<Use>(consume)(version, h.AsConst(), g.AsConst());
  }
}

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_INTEGRALS_HPP
