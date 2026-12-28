#ifndef AUTOQC_IC_INTEGRALS_HPP
#define AUTOQC_IC_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/fitting.hpp"
#include "ao2mo/gto.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "ao2mo/relativistic.hpp"
#include "autoqc/wick_factors.hpp"
#include "ci/double_group_space.hpp"
#include "ci/orbital_frame.hpp"
#include "ci/space.hpp"
#include "ic/spaces.hpp"
#include "mcscf/integrals.hpp"
#include "mcscf/mcscf.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/mole.hpp"
#include "scf/dirac.hpp"
#include "scf/iteration.hpp"
#include "scf/rkb.hpp"
#include "scf/symmetry_state.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/double_group.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"
#include "wick/multireference.hpp"
#include "wick/packed.hpp"

namespace autoqc {

// Columns remain in their irrep slots, including exactly degenerate levels.
// An empty label span requests the general Hermitian eigensolver.
template <LapackScalar T>
void ICEighByIrrep(NDArray<const T, 2> matrix,
                   std::span<const std::uint8_t> labels, std::span<T> vectors,
                   std::span<double> values, Allocator allocator) {
  const auto n = values.size();
  ArrayRequire(matrix.shape()[0] == n && matrix.shape()[1] == n &&
                   vectors.size() == ArrayMultiply(n, n) &&
                   (labels.empty() || labels.size() == n),
               ArrayErrorCode::kShape);
  if (!n) {
    return;
  }
  const auto diagonalize = [&](std::span<const std::size_t> rows,
                               std::span<T> z, std::span<double> e) {
    const auto m = e.size();
    auto block = AllocateSolverBuffer<T>(allocator, ArrayMultiply(m, m));
    for (std::size_t i = 0; i < m; ++i) {
      const auto p = rows.empty() ? i : rows[i];
      for (std::size_t j = 0; j < m; ++j) {
        const auto q = rows.empty() ? j : rows[j];
        block.Data()[i * m + j] =
            T{0.5} * (matrix.At({p, q}) + ArrayConjugate(matrix.At({q, p})));
      }
    }
    const auto ws = EighWorkspace<T>(m);
    auto sw = AllocateSolverBuffer<T>(allocator, ws.scalar);
    auto rw = AllocateSolverBuffer<double>(allocator, ws.real);
    auto iw = AllocateSolverBuffer<int>(allocator, ws.integer);
    ArrayRequire(
        EighInto(NDArray<const T, 2>(block.Span(), {m, m}),
                 NDArray<double, 1>(e, {m}), NDArray<T, 2>(z, {m, m}),
                 LapackWorkspace<T>{sw.Span(), rw.Span(), iw.Span()}) == 0,
        ArrayErrorCode::kBackend);
  };
  if (labels.empty()) {
    diagonalize({}, vectors, values);
    return;
  }
  ArrayRequire(std::ranges::max(labels) < 8, ArrayErrorCode::kLayout);
  std::ranges::fill(vectors, T{});
  auto rows = AllocateSolverBuffer<std::size_t>(allocator, n);
  for (std::uint8_t g = 0; g < 8; ++g) {
    std::size_t m = 0;
    for (std::size_t p = 0; p < n; ++p) {
      if (labels[p] == g) {
        rows.Data()[m++] = p;
      }
    }
    if (!m) {
      continue;
    }
    if (m == n) {
      diagonalize({}, vectors, values);
      return;
    }
    auto z = AllocateSolverBuffer<T>(allocator, ArrayMultiply(m, m));
    auto e = AllocateSolverBuffer<double>(allocator, m);
    diagonalize(rows.Span().first(m), z.Span(), e.Span());
    for (std::size_t i = 0; i < m; ++i) {
      const auto p = rows.Data()[i];
      values[p] = e.Data()[i];
      for (std::size_t j = 0; j < m; ++j) {
        vectors[p * n + rows.Data()[j]] = z.Data()[i * m + j];
      }
    }
  }
}

// Demand level controlling which 2-body MO blocks are materialized.
// NEVPT2 and CASPT2 never require 3-external (AEEE/IEEE) or 4-external (EEEE).
enum class ICIntegralDemand : std::uint8_t {
  kActiveOnly = 0,
  kNEVPT2 = 1,
  kCASPT2 = 2,
  kMRCISDNoEEEE = 3,
  kMRCISDFull = 4,
};

constexpr bool ICBlockRequired(ICIntegralDemand demand, MROrbitalDomain d0,
                               MROrbitalDomain d1, MROrbitalDomain d2,
                               MROrbitalDomain d3) noexcept {
  const std::size_t n_ext = as<std::size_t>(d0 == MROrbitalDomain::kExternal) +
                            as<std::size_t>(d1 == MROrbitalDomain::kExternal) +
                            as<std::size_t>(d2 == MROrbitalDomain::kExternal) +
                            as<std::size_t>(d3 == MROrbitalDomain::kExternal);
  const std::size_t n_act = as<std::size_t>(d0 == MROrbitalDomain::kActive) +
                            as<std::size_t>(d1 == MROrbitalDomain::kActive) +
                            as<std::size_t>(d2 == MROrbitalDomain::kActive) +
                            as<std::size_t>(d3 == MROrbitalDomain::kActive);
  switch (demand) {
    case ICIntegralDemand::kActiveOnly:
      return n_act == 4;
    case ICIntegralDemand::kNEVPT2:
    case ICIntegralDemand::kCASPT2:
      return n_ext <= 2;
    case ICIntegralDemand::kMRCISDNoEEEE:
      return n_ext <= 3;
    case ICIntegralDemand::kMRCISDFull:
      return true;
  }
  return false;
}

// Orbital partition preserving an accepted SCF/CASCI/MCSCF orbital frame:
//   mo_order = [frozen (0..n_frozen) | inactive | active | external]
struct ICOrbitalPartition {
  std::size_t n_frozen = 0;
  std::size_t n_inactive = 0;
  std::size_t n_active = 0;
  std::size_t n_external = 0;
  Buffer<std::size_t> mo_order;

  ICSpaceDimensions Dims() const noexcept {
    return {n_inactive, n_active, n_external, n_frozen};
  }
  std::size_t TotalMO() const noexcept {
    return n_frozen + n_inactive + n_active + n_external;
  }
  std::span<const std::size_t> Frozen() const {
    return mo_order.Span().first(n_frozen);
  }
  std::span<const std::size_t> Inactive() const {
    return mo_order.Span().subspan(n_frozen, n_inactive);
  }
  std::span<const std::size_t> Active() const {
    return mo_order.Span().subspan(n_frozen + n_inactive, n_active);
  }
  std::span<const std::size_t> External() const {
    return mo_order.Span().subspan(n_frozen + n_inactive + n_active,
                                   n_external);
  }
  std::span<const std::size_t> Correlated() const {
    return mo_order.Span().subspan(n_frozen);
  }

  static ICOrbitalPartition FromExplicit(ICSpaceDimensions dims,
                                         Allocator allocator) {
    ICOrbitalPartition p;
    p.n_frozen = 0;
    p.n_inactive = dims.n_inactive;
    p.n_active = dims.n_active;
    p.n_external = dims.n_external;
    const auto total = dims.Total();
    p.mo_order = AllocateSolverBuffer<std::size_t>(allocator, total);
    for (std::size_t i = 0; i < total; ++i) {
      p.mo_order.Span()[i] = i;
    }
    return p;
  }

  // Construct partition preserving the exact MCSCF orbital ordering.
  template <std::size_t targets, LapackScalar T>
  static ICOrbitalPartition FromMCSCF(const MCSCFResult<targets, T>& result,
                                      Allocator allocator,
                                      std::size_t extra_frozen = 0) {
    const auto n_mo = result.reference.Report().rank;
    const auto occ = result.occupied.Span();
    const auto frame = result.reference.Frame();
    const bool rkb = frame.layout == AOFrameLayout::kRkb;
    const auto n = rkb ? n_mo / 2 : n_mo;
    ArrayRequire(result.frozen <= result.closed &&
                     extra_frozen <= result.closed - result.frozen &&
                     result.closed <= occ.size() && occ.size() <= n,
                 ArrayErrorCode::kLayout);
    ICOrbitalPartition p;
    p.n_frozen = result.frozen + extra_frozen;
    p.n_inactive = result.closed - p.n_frozen;
    p.n_active = occ.size() - result.closed;
    p.n_external = n - occ.size();
    p.mo_order = AllocateSolverBuffer<std::size_t>(allocator, n);
    auto out = p.mo_order.Span();

    // In a no-pair calculation only electronic columns can enter I, A or E.
    auto available = AllocateSolverBuffer<std::uint8_t>(allocator, n_mo);
    std::ranges::fill(available.Span(), !rkb);
    if (rkb) {
      RkbSCFOrbitals::ValidateFrame(frame);
      RkbSCFOrbitals::ValidateRank(frame, n_mo);
      RkbSCFOrbitals::ElectronicColumnsInto(result.reference.Energies(),
                                            result.light_speed, out);
      for (auto col : out) {
        available.Span()[col] = 1;
      }
    }
    for (auto col : occ) {
      ArrayRequire(col < n_mo && available.Span()[col],
                   ArrayErrorCode::kLayout);
      available.Span()[col] = 0;
    }
    std::ranges::copy(occ, out.begin());
    auto ext_pos = occ.size();
    for (auto m = 0UZ; m < n_mo; ++m) {
      if (available.Span()[m]) {
        out[ext_pos++] = m;
      }
    }
    ArrayRequire(ext_pos == n, ArrayErrorCode::kLayout);
    return p;
  }
};

// Unitary semicanonicalization transform on I and E (leaving A unchanged by
// default so active CI vectors and 1-4 RDMs require zero rotation).
template <LapackScalar T>
struct ICCanonicalTransform {
  Buffer<T> u_i;         // [n_I, n_I]
  Buffer<T> u_e;         // [n_E, n_E]
  Buffer<double> eps_i;  // [n_I]
  Buffer<double> eps_e;  // [n_E]
  Buffer<double> eps_a;  // [n_A] diagonal of F_AA (or eigenvalues if rotated)
};

// Extract exact Abelian character-group metadata for correlated MO columns
// from an SCF/MCSCF point-group or double-group state. For quaternion double
// groups (C2v*, D2*, D2h*), projects onto the maximal Abelian diagonal
// subgroup (C2* or C2h*, giving 4 or 8 exact 1D irreps).
inline ICSymmetryInfo ICSymmetryFromPointGroupState(
    SCFPointGroupStateView pg, std::span<const std::size_t> corr_cols,
    Allocator allocator) {
  auto info = ICSymmetryInfo::Trivial(corr_cols.size(), allocator);
  if (pg.Empty()) {
    return info;
  }
  info.group = pg.Group();
  info.is_double_group = pg.IsDoubleGroup();
  if (!pg.IsDoubleGroup()) {
    SCFVisitPointGroup(pg.Group(), [&]<PointGroup g>() {
      using G = PointGroupTable<g>;
      static_assert(G::kIrrepCount <= 8);
      info.irrep_count = as<std::uint8_t>(G::kIrrepCount);
      for (std::uint16_t a = 0; a < G::kIrrepCount; ++a) {
        info.dual_table[a] = as<std::uint8_t>(a);
        for (std::uint16_t b = 0; b < G::kIrrepCount; ++b) {
          info.mult_table[a][b] = as<std::uint8_t>(G::Multiply(a, b));
        }
      }
    });
    const auto irreps = pg.Irreps(0);
    for (std::size_t p = 0; p < corr_cols.size(); ++p) {
      ArrayRequire(corr_cols[p] < irreps.size(), ArrayErrorCode::kBounds);
      const auto ir = irreps[corr_cols[p]];
      ArrayRequire(ir < info.irrep_count, ArrayErrorCode::kLayout);
      info.mo_irreps.Span()[p] = as<std::uint8_t>(ir);
    }
    return info;
  }

  // Double point group -> exact Abelian diagonal subgroup (Sub = Group if
  // Abelian, or CIDoubleGroupDiagonal<Group> if quaternion).
  SCFVisitPointGroup(pg.Group(), [&]<PointGroup g>() {
    using Group = DoublePointGroupTable<g>;
    auto fill_abelian = [&]<class Sub>() {
      static_assert(Sub::kIrrepCount <= 8);
      static_assert(Sub::kIdentity == 0);
      info.irrep_count = as<std::uint8_t>(Sub::kIrrepCount);
      for (std::uint16_t a = 0; a < Sub::kIrrepCount; ++a) {
        ArrayRequire(Sub::Dimension(a) == 1, ArrayErrorCode::kLayout);
        info.dual_table[a] = as<std::uint8_t>(Sub::Dual(a));
        for (std::uint16_t b = 0; b < Sub::kIrrepCount; ++b) {
          const auto ch = Sub::Fuse(a, b);
          ArrayRequire(ch.size() == 1, ArrayErrorCode::kLayout);
          info.mult_table[a][b] = as<std::uint8_t>(ch[0].irrep);
        }
        ArrayRequire(info.mult_table[a][info.dual_table[a]] == 0,
                     ArrayErrorCode::kLayout);
      }
    };
    if constexpr (CIQuaternionGroup<Group>) {
      using Sub = CIDoubleGroupDiagonal<Group>;
      fill_abelian.template operator()<Sub>();
      for (std::size_t p = 0; p < corr_cols.size(); ++p) {
        const auto lbl = pg.Label(corr_cols[p]);
        const auto ir = CIDoubleGroupDeterminantSpace<Group>::DiagonalLabel(
            lbl.irrep, lbl.row);
        ArrayRequire(ir < info.irrep_count, ArrayErrorCode::kLayout);
        info.mo_irreps.Span()[p] = as<std::uint8_t>(ir);
      }
    } else {
      fill_abelian.template operator()<Group>();
      for (std::size_t p = 0; p < corr_cols.size(); ++p) {
        const auto lbl = pg.Label(corr_cols[p]);
        ArrayRequire(lbl.row == 0 && lbl.irrep < info.irrep_count,
                     ArrayErrorCode::kLayout);
        info.mo_irreps.Span()[p] = as<std::uint8_t>(lbl.irrep);
      }
    }
  });
  return info;
}

template <class HF>
double ICMolecularCoulombScale(const HF& hf) {
  if constexpr (requires { hf.HamiltonianModel().CoulombScale(); }) {
    return hf.HamiltonianModel().CoulombScale();
  } else if constexpr (requires {
                         hf.HamiltonianModel().CouplingCoefficients()[0];
                       }) {
    return hf.HamiltonianModel().CouplingCoefficients()[0];
  }
  return 1.;
}

// Correlation-space MO integrals and generalized Fock in [I, A, E] order.
// Conventions:
//   - Scalar (T = double): real 8-fold chemists' (pq|rs), core-folded f_core,
//     generalized F[p,q] = f_core[p,q] + sum_{u,v} ((pq|uv) - 1/2 (pv|uq))
//     D1[u,v].
//   - Spinor (T = std::complex<double>): Hermitian antisymmetrized physicists'
//     v[p,q,r,s] = <pq||rs> = (pr|qs) - (ps|qr), core-folded f_core,
//     generalized F[p,q] = f_core[p,q] + sum_{u,v} v[p,u,q,v] D1[u,v].
template <LapackScalar T>
struct ICMOIntegrals {
  static constexpr bool kSpinor = !std::same_as<T, double>;

  ICSpaceDimensions dims{};
  ICIntegralDemand demand = ICIntegralDemand::kNEVPT2;
  ICSymmetryInfo symmetry;
  double e_closed = 0.0;
  Buffer<T> f_core;  // [n_corr, n_corr]
  Buffer<T> fock;    // [n_corr, n_corr]
  std::array<Buffer<T>, 9> f_core_blocks;
  std::array<Buffer<T>, 9> fock_blocks;
  std::array<Buffer<T>, 81> eri_blocks;
  std::array<bool, 81> has_eri{};
  Buffer<T> delta_i;  // [n_I, n_I]
  Buffer<T> delta_a;  // [n_A, n_A]
  Buffer<T> delta_e;  // [n_E, n_E]

  // Fitted blocks are generated from canonical pairs. Manual blocks carry
  // no permutation guarantee, even when their shapes agree.
  bool symmetric_blocks = false;

  std::size_t DomainExtent(MROrbitalDomain d) const noexcept {
    switch (d) {
      case MROrbitalDomain::kInactive:
        return dims.n_inactive;
      case MROrbitalDomain::kActive:
        return dims.n_active;
      case MROrbitalDomain::kExternal:
        return dims.n_external;
    }
    return 0;
  }

  std::size_t DomainOffset(MROrbitalDomain d) const noexcept {
    switch (d) {
      case MROrbitalDomain::kInactive:
        return 0;
      case MROrbitalDomain::kActive:
        return dims.n_inactive;
      case MROrbitalDomain::kExternal:
        return dims.n_inactive + dims.n_active;
    }
    return 0;
  }

  static constexpr std::size_t Block1Index(MROrbitalDomain d0,
                                           MROrbitalDomain d1) {
    return 3 * MROrbitalDomainSlot(d0) + MROrbitalDomainSlot(d1);
  }

  static constexpr std::size_t Block2Index(MROrbitalDomain d0,
                                           MROrbitalDomain d1,
                                           MROrbitalDomain d2,
                                           MROrbitalDomain d3) {
    return 27 * MROrbitalDomainSlot(d0) + 9 * MROrbitalDomainSlot(d1) +
           3 * MROrbitalDomainSlot(d2) + MROrbitalDomainSlot(d3);
  }

  NDArray<const T, 2> CoreFock() const {
    const auto n = dims.Total();
    return NDArray<const T, 2>(f_core.Span(), {n, n});
  }
  NDArray<const T, 2> Fock() const {
    const auto n = dims.Total();
    return NDArray<const T, 2>(fock.Span(), {n, n});
  }
  NDArray<const T, 2> OneBodyBlock(MROrbitalDomain d0,
                                   MROrbitalDomain d1) const {
    return NDArray<const T, 2>(f_core_blocks[Block1Index(d0, d1)].Span(),
                               {DomainExtent(d0), DomainExtent(d1)});
  }
  NDArray<const T, 2> FockBlock(MROrbitalDomain d0, MROrbitalDomain d1) const {
    return NDArray<const T, 2>(fock_blocks[Block1Index(d0, d1)].Span(),
                               {DomainExtent(d0), DomainExtent(d1)});
  }
  NDArray<const T, 4> ERIBlock(MROrbitalDomain d0, MROrbitalDomain d1,
                               MROrbitalDomain d2, MROrbitalDomain d3) const {
    const auto idx = Block2Index(d0, d1, d2, d3);
    ArrayRequire(has_eri[idx], ArrayErrorCode::kLayout);
    return NDArray<const T, 4>(eri_blocks[idx].Span(),
                               {DomainExtent(d0), DomainExtent(d1),
                                DomainExtent(d2), DomainExtent(d3)});
  }

  void InitDeltas(Allocator allocator) {
    auto make_id = [&](std::size_t n) {
      auto buf = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, n));
      std::fill(buf.Span().begin(), buf.Span().end(), T{});
      for (std::size_t i = 0; i < n; ++i) {
        buf.Span()[i * n + i] = T{1};
      }
      return buf;
    };
    delta_i = make_id(dims.n_inactive);
    delta_a = make_id(dims.n_active);
    delta_e = make_id(dims.n_external);
  }

  void RefreshOneBodyBlocks(Allocator allocator) {
    const auto n = dims.Total();
    const std::array doms{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                          MROrbitalDomain::kExternal};
    for (auto d0 : doms) {
      const auto n0 = DomainExtent(d0), o0 = DomainOffset(d0);
      for (auto d1 : doms) {
        const auto n1 = DomainExtent(d1), o1 = DomainOffset(d1);
        const auto idx = Block1Index(d0, d1);
        if (f_core_blocks[idx].Size() != n0 * n1) {
          f_core_blocks[idx] = AllocateSolverBuffer<T>(allocator, n0 * n1);
        }
        if (fock_blocks[idx].Size() != n0 * n1) {
          fock_blocks[idx] = AllocateSolverBuffer<T>(allocator, n0 * n1);
        }
        auto fc = f_core_blocks[idx].Span();
        auto fk = fock_blocks[idx].Span();
        for (std::size_t p = 0; p < n0; ++p) {
          for (std::size_t q = 0; q < n1; ++q) {
            fc[p * n1 + q] = f_core.Span()[(o0 + p) * n + (o1 + q)];
            fk[p * n1 + q] = fock.Span()[(o0 + p) * n + (o1 + q)];
          }
        }
      }
    }
  }

  // Recompute generalized Fock F = f_core + active_JK(rdm1) using canonical
  // Gamma^(1)[u,v] = <a†_u a_v> (spinor) or <E_{uv}> (scalar).
  void UpdateFock(NDArray<const T, 2> rdm1, Allocator allocator) {
    const auto n_a = dims.n_active;
    const auto n = dims.Total();
    ArrayRequire(rdm1.shape()[0] == n_a && rdm1.shape()[1] == n_a,
                 ArrayErrorCode::kShape);
    if (fock.Size() != n * n) {
      fock = AllocateSolverBuffer<T>(allocator, n * n);
    }
    std::ranges::copy(f_core.Span(), fock.Span().begin());
    const std::array doms{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                          MROrbitalDomain::kExternal};
    for (auto d0 : doms) {
      const auto n0 = DomainExtent(d0), o0 = DomainOffset(d0);
      for (auto d1 : doms) {
        const auto n1 = DomainExtent(d1), o1 = DomainOffset(d1);
        if (n0 == 0 || n1 == 0 || n_a == 0) {
          continue;
        }
        if constexpr (kSpinor) {
          const auto v = ERIBlock(d0, MROrbitalDomain::kActive, d1,
                                  MROrbitalDomain::kActive);
          for (std::size_t p = 0; p < n0; ++p) {
            for (std::size_t q = 0; q < n1; ++q) {
              T acc{};
              for (std::size_t u = 0; u < n_a; ++u) {
                for (std::size_t w = 0; w < n_a; ++w) {
                  acc += v.At({p, u, q, w}) * rdm1.At({u, w});
                }
              }
              fock.Span()[(o0 + p) * n + (o1 + q)] += acc;
            }
          }
        } else {
          const auto g_j = ERIBlock(d0, d1, MROrbitalDomain::kActive,
                                    MROrbitalDomain::kActive);
          const auto g_k = ERIBlock(d0, MROrbitalDomain::kActive,
                                    MROrbitalDomain::kActive, d1);
          for (std::size_t p = 0; p < n0; ++p) {
            for (std::size_t q = 0; q < n1; ++q) {
              double acc = 0.0;
              for (std::size_t u = 0; u < n_a; ++u) {
                for (std::size_t w = 0; w < n_a; ++w) {
                  acc += (g_j.At({p, q, u, w}) - 0.5 * g_k.At({p, w, u, q})) *
                         rdm1.At({u, w});
                }
              }
              fock.Span()[(o0 + p) * n + (o1 + q)] += acc;
            }
          }
        }
      }
    }
    RefreshOneBodyBlocks(allocator);
  }

  // Semicanonicalize inactive I and external E blocks by diagonalizing F_II
  // and F_EE (leaving active A untouched so CI states & RDMs remain valid).
  ICCanonicalTransform<T> Semicanonicalize(
      Allocator allocator, ExecutionContext* context = nullptr) {
    ICCanonicalTransform<T> tr;
    const auto n_i = dims.n_inactive;
    const auto n_a = dims.n_active;
    const auto n_e = dims.n_external;
    const auto n = dims.Total();

    const auto rank = context ? context->Rank() : 0;
    const auto ranks = context ? context->Size() : 1;
    if (ranks > 1) {
      context->MatchWords(std::array<std::uint64_t, 5>{
          n_i, n_a, n_e, as<std::uint64_t>(demand), symmetric_blocks});
    }
    CollectivePhase(context, [&] {
      tr.u_i = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n_i, n_i));
      tr.u_e = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n_e, n_e));
      tr.eps_i = AllocateSolverBuffer<double>(allocator, n_i);
      tr.eps_e = AllocateSolverBuffer<double>(allocator, n_e);
      tr.eps_a = AllocateSolverBuffer<double>(allocator, n_a);

      if (rank != 0) {
        return;
      }
      bool sym_blocked =
          symmetry.IsNontrivial() && symmetry.mo_irreps.Size() == n;
      if (sym_blocked) {
        auto check_block_diag = [&](MROrbitalDomain dom) -> bool {
          const auto m = DomainExtent(dom);
          if (m <= 1) {
            return true;
          }
          const auto ir =
              symmetry.mo_irreps.Span().subspan(DomainOffset(dom), m);
          const auto src = FockBlock(dom, dom);
          double max_abs = 0.0;
          double max_off = 0.0;
          for (std::size_t p = 0; p < m; ++p) {
            for (std::size_t q = 0; q < m; ++q) {
              const double mag = std::abs(src.At({p, q}));
              max_abs = std::max(max_abs, mag);
              if (ir[p] != ir[q]) {
                max_off = std::max(max_off, mag);
              }
            }
          }
          return max_off <= 1e-8 * std::max(1.0, max_abs);
        };
        if (!check_block_diag(MROrbitalDomain::kInactive) ||
            !check_block_diag(MROrbitalDomain::kActive) ||
            !check_block_diag(MROrbitalDomain::kExternal)) {
          symmetry = ICSymmetryInfo::Trivial(n, allocator);
          sym_blocked = false;
        }
      }

      auto diag_block = [&](MROrbitalDomain dom, Buffer<T>& u,
                            Buffer<double>& eps) {
        const auto ir = !sym_blocked ? std::span<const std::uint8_t>{}
                        : dom == MROrbitalDomain::kInactive
                            ? symmetry.InactiveIrreps(dims)
                            : symmetry.ExternalIrreps(dims);
        ICEighByIrrep<T>(FockBlock(dom, dom), ir, u.Span(), eps.Span(),
                         allocator);
      };
      diag_block(MROrbitalDomain::kInactive, tr.u_i, tr.eps_i);
      diag_block(MROrbitalDomain::kExternal, tr.u_e, tr.eps_e);
      for (std::size_t u = 0; u < n_a; ++u) {
        tr.eps_a.Span()[u] = std::real(fock.Span()[(n_i + u) * n + (n_i + u)]);
      }

      // Build full block-diagonal U = diag(U_I, I_A, U_E)
      auto u_full = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, n));
      std::fill(u_full.Span().begin(), u_full.Span().end(), T{});
      for (std::size_t p = 0; p < n_i; ++p) {
        for (std::size_t q = 0; q < n_i; ++q) {
          u_full.Span()[p * n + q] = tr.u_i.Span()[p * n_i + q];
        }
      }
      for (std::size_t p = 0; p < n_a; ++p) {
        u_full.Span()[(n_i + p) * n + (n_i + p)] = T{1};
      }
      for (std::size_t p = 0; p < n_e; ++p) {
        for (std::size_t q = 0; q < n_e; ++q) {
          u_full.Span()[(n_i + n_a + p) * n + (n_i + n_a + q)] =
              tr.u_e.Span()[p * n_e + q];
        }
      }

      // Rotate 1-body matrices: M' = U† M U
      auto tmp1 = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, n));
      const NDArray<const T, 2> u_view(u_full.Span(), {n, n});
      auto rotate_mat = [&](Buffer<T>& mat) {
        MatmulInto(NDArray<const T, 2>(mat.Span(), {n, n}), u_view,
                   NDArray<T, 2>(tmp1.Span(), {n, n}));
        MatmulInto(u_view.Adjoint(), NDArray<const T, 2>(tmp1.Span(), {n, n}),
                   NDArray<T, 2>(mat.Span(), {n, n}));
      };
      rotate_mat(f_core);
      rotate_mat(fock);
      RefreshOneBodyBlocks(allocator);
    });
    if (ranks > 1) {
      BroadcastOneBody(*context, allocator);
      context->Broadcast(tr.u_i.Span(), 0);
      context->Broadcast(tr.u_e.Span(), 0);
      context->Broadcast(tr.eps_i.Span(), 0);
      context->Broadcast(tr.eps_e.Span(), 0);
      context->Broadcast(tr.eps_a.Span(), 0);
    }

    // Each rank owns complete blocks. Reuse one temporary across all four
    // legs, alternating with the original storage after the first multiply.
    std::array<int, 81> owner;
    owner.fill(-1);
    CollectivePhase(context, [&] {
      std::array<std::size_t, 81> load{};
      const auto last = load.begin() + std::min(ranks, 81);
      std::size_t capacity = 0;
      ForRequiredBlocks([&](auto idx, auto p, auto q, auto r, auto s) {
        if (has_eri[idx] && eri_blocks[idx].Size() &&
            (!symmetric_blocks || Canonical(p, q, r, s))) {
          auto worker = std::min_element(load.begin(), last);
          *worker = ArraySizeAdd(*worker, eri_blocks[idx].Size());
          owner[idx] = as<int>(worker - load.begin());
          if (rank == owner[idx]) {
            capacity = std::max(capacity, eri_blocks[idx].Size());
          }
        }
      });
      auto scratch = AllocateSolverBuffer<T>(allocator, capacity);
      const auto policy = context ? context->Policy() : ExecutionPolicy{};
      const EinsumExecutionPolicy execution{
          policy.max_threads,
          policy.mode == ExecutionMode::kSerial ? EinsumThreading::kSerial
                                                : EinsumThreading::kAuto,
          policy.blas};
      ForRequiredBlocks([&](auto idx, auto p, auto q, auto r, auto s) {
        if (rank != owner[idx]) {
          return;
        }
        const std::array domains{p, q, r, s};
        auto src = eri_blocks[idx].Span();
        auto dst = scratch.Span().first(src.size());
        auto left = 1UZ;
        for (auto axis = 0UZ; axis < 4; ++axis) {
          const auto d = domains[axis];
          const auto m = DomainExtent(d);
          const auto right = src.size() / left / m;
          if (d != MROrbitalDomain::kActive) {
            const NDArray<const T, 2> u(
                d == MROrbitalDomain::kInactive ? tr.u_i.Span() : tr.u_e.Span(),
                {m, m});
            // Spinor <pq||rs> has U† on both bra legs. Scalar (pq|rs)
            // uses real orthogonal rotations throughout.
            const bool bra = kSpinor && axis < 2;
            if (right == 1 && !bra) {
              MatmulInto(execution, NDArray<const T, 2>(src, {left, m}), u,
                         NDArray<T, 2>(dst, {left, m}));
            } else {
              const auto op = bra ? u.Adjoint() : u.TransposeView({1, 0});
              const auto slab = m * right;
              const auto multiply = [&](auto i, auto local) {
                MatmulInto(
                    local, op,
                    NDArray<const T, 2>(src.subspan(i * slab, slab),
                                        {m, right}),
                    NDArray<T, 2>(dst.subspan(i * slab, slab), {m, right}));
              };
              if (context && left > 1 && src.size() >= 16384 &&
                  policy.mode == ExecutionMode::kOuterParallel &&
                  policy.blas.concurrent_calls == BlasSupport::kSupported &&
                  policy.blas.SupportsThreads(1)) {
                context->ForEach(left, [&](auto i, WorkerContext) {
                  multiply(i, EinsumExecutionPolicy{1, EinsumThreading::kSerial,
                                                    policy.blas});
                });
              } else {
                for (auto i = 0UZ; i < left; ++i) {
                  multiply(i, execution);
                }
              }
            }
            std::swap(src, dst);
          }
          left *= m;
        }
        if (src.data() != eri_blocks[idx].Data()) {
          std::ranges::copy(src, eri_blocks[idx].Span().begin());
        }
      });
    });
    if (ranks > 1 || symmetric_blocks) {
      CompleteBlocks(context, [&](std::size_t i, std::span<T> data) {
        context->Broadcast(data, owner[i]);
      });
    }
    return tr;
  }

  ICMOIntegrals Clone(Allocator allocator,
                      bool include_four_external = true) const {
    ICMOIntegrals result;
    result.dims = dims;
    result.demand = demand;
    result.symmetry = symmetry.Clone(allocator);
    result.e_closed = e_closed;
    const auto copy = [&](const Buffer<T>& source) {
      auto out = AllocateSolverBuffer<T>(allocator, source.Size());
      std::ranges::copy(source.Span(), out.Span().begin());
      return out;
    };
    result.f_core = copy(f_core);
    result.fock = copy(fock);
    for (std::size_t i = 0; i < f_core_blocks.size(); ++i) {
      result.f_core_blocks[i] = copy(f_core_blocks[i]);
      result.fock_blocks[i] = copy(fock_blocks[i]);
    }
    result.has_eri = has_eri;
    result.symmetric_blocks = symmetric_blocks;
    if (!include_four_external) {
      constexpr auto e = MROrbitalDomain::kExternal;
      result.has_eri[Block2Index(e, e, e, e)] = false;
      if (result.demand == ICIntegralDemand::kMRCISDFull) {
        result.demand = ICIntegralDemand::kMRCISDNoEEEE;
      }
    }
    for (std::size_t i = 0; i < eri_blocks.size(); ++i) {
      if (result.has_eri[i]) {
        result.eri_blocks[i] = copy(eri_blocks[i]);
      }
    }
    result.InitDeltas(allocator);
    return result;
  }

  // Broadcast semicanonicalized 1e/2e integrals from rank 0 so all MPI
  // ranks share an identical gauge across degenerate inactive/external
  // subspaces.
  void BroadcastFromRoot(ExecutionContext& context, Allocator allocator) {
    if (context.Size() <= 1) {
      return;
    }
    BroadcastOneBody(context, allocator);
    for (std::size_t idx = 0; idx < 81; ++idx) {
      if (has_eri[idx] && eri_blocks[idx].Size() > 0) {
        context.Broadcast(eri_blocks[idx].Span(), 0);
      }
    }
  }

  // Construct from explicit full MO 1-body h1[n,n] and 2-body eri[n,n,n,n]
  // (physicists' antisymmetrized <pq||rs> for complex spinor; chemists'
  // 8-fold (pq|rs) for real scalar). Folds closed inactive shell I into
  // e_closed and f_core.
  static ICMOIntegrals FromExplicitMO(ICSpaceDimensions dims, double e_nuc,
                                      NDArray<const T, 2> h1,
                                      NDArray<const T, 4> eri,
                                      ICIntegralDemand demand,
                                      Allocator allocator) {
    const auto n = dims.Total();
    ArrayRequire(h1.shape()[0] == n && h1.shape()[1] == n &&
                     std::ranges::equal(eri.shape(), std::array{n, n, n, n}),
                 ArrayErrorCode::kShape);
    ICMOIntegrals res;
    res.dims = dims;
    res.demand = demand;
    res.symmetry = ICSymmetryInfo::Trivial(n, allocator);
    res.f_core = AllocateSolverBuffer<T>(allocator, n * n);
    res.fock = AllocateSolverBuffer<T>(allocator, n * n);

    const auto n_i = dims.n_inactive;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        T val = h1.At({p, q});
        for (std::size_t i = 0; i < n_i; ++i) {
          if constexpr (kSpinor) {
            val += eri.At({p, i, q, i});
          } else {
            val += 2.0 * eri.At({p, q, i, i}) - eri.At({p, i, i, q});
          }
        }
        res.f_core.Span()[p * n + q] = val;
      }
    }
    std::ranges::copy(res.f_core.Span(), res.fock.Span().begin());

    T ec(e_nuc);
    for (std::size_t i = 0; i < n_i; ++i) {
      if constexpr (kSpinor) {
        ec += h1.At({i, i});
        for (std::size_t j = 0; j < n_i; ++j) {
          ec += T{0.5} * eri.At({i, j, i, j});
        }
      } else {
        ec += 2.0 * h1.At({i, i});
        for (std::size_t j = 0; j < n_i; ++j) {
          ec += 2.0 * eri.At({i, i, j, j}) - eri.At({i, j, j, i});
        }
      }
    }
    res.e_closed = std::real(ec);
    res.InitDeltas(allocator);
    res.RefreshOneBodyBlocks(allocator);

    const std::array doms{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                          MROrbitalDomain::kExternal};
    for (auto d0 : doms) {
      const auto n0 = res.DomainExtent(d0), o0 = res.DomainOffset(d0);
      for (auto d1 : doms) {
        const auto n1 = res.DomainExtent(d1), o1 = res.DomainOffset(d1);
        for (auto d2 : doms) {
          const auto n2 = res.DomainExtent(d2), o2 = res.DomainOffset(d2);
          for (auto d3 : doms) {
            if (!ICBlockRequired(demand, d0, d1, d2, d3)) {
              continue;
            }
            const auto n3 = res.DomainExtent(d3), o3 = res.DomainOffset(d3);
            const auto idx = Block2Index(d0, d1, d2, d3);
            const auto sz = n0 * n1 * n2 * n3;
            res.eri_blocks[idx] = AllocateSolverBuffer<T>(allocator, sz);
            res.has_eri[idx] = true;
            auto dst = res.eri_blocks[idx].Span();
            for (std::size_t p = 0; p < n0; ++p) {
              for (std::size_t q = 0; q < n1; ++q) {
                for (std::size_t r = 0; r < n2; ++r) {
                  for (std::size_t s = 0; s < n3; ++s) {
                    dst[((p * n1 + q) * n2 + r) * n3 + s] =
                        eri.At({o0 + p, o1 + q, o2 + r, o3 + s});
                  }
                }
              }
            }
          }
        }
      }
    }
    return res;
  }

 private:
  void BroadcastOneBody(ExecutionContext& context, Allocator allocator) {
    std::array<std::uint64_t, 1> sym_flag{
        as<std::uint64_t>(symmetry.irrep_count)};
    context.Broadcast(std::span<std::uint64_t>(sym_flag), 0);
    context.Validate([&] {
      if (sym_flag[0] <= 1 && symmetry.IsNontrivial()) {
        symmetry = ICSymmetryInfo::Trivial(dims.Total(), allocator);
      }
    });
    if (f_core.Size() > 0) {
      context.Broadcast(f_core.Span(), 0);
    }
    if (fock.Size() > 0) {
      context.Broadcast(fock.Span(), 0);
    }
    context.Validate([&] { RefreshOneBodyBlocks(allocator); });
  }

  template <class Use>
  void ForRequiredBlocks(Use&& use) {
    constexpr std::array doms{MROrbitalDomain::kInactive,
                              MROrbitalDomain::kActive,
                              MROrbitalDomain::kExternal};
    for (auto p : doms) {
      for (auto q : doms) {
        for (auto r : doms) {
          for (auto s : doms) {
            if (ICBlockRequired(demand, p, q, r, s)) {
              use(Block2Index(p, q, r, s), p, q, r, s);
            }
          }
        }
      }
    }
  }

  std::size_t AllocateERIBlocks(ExecutionContext& context,
                                Allocator allocator) {
    std::size_t bytes = 0;
    context.Validate([&] {
      ForRequiredBlocks([&](auto id, auto p, auto q, auto r, auto s) {
        const auto size =
            ArrayProduct(std::array{DomainExtent(p), DomainExtent(q),
                                    DomainExtent(r), DomainExtent(s)});
        bytes = ArraySizeAdd(bytes, ArrayMultiply(size, sizeof(T)));
        ArrayRequire(bytes <= context.MemoryLimit(),
                     ArrayErrorCode::kWorkspace);
        eri_blocks[id] = AllocateSolverBuffer<T>(allocator, size);
        has_eri[id] = true;
      });
    });
    return bytes;
  }

  void PublishExactBlocks(ExecutionContext& context, double scale) {
    for (auto& block : eri_blocks) {
      if (!block.Size()) {
        continue;
      }
      if (context.Rank() == 0 && scale != 1.) {
        for (auto& value : block.Span()) {
          value *= scale;
        }
      }
      if (context.Size() > 1) {
        context.Broadcast(block.Span(), 0);
      }
    }
  }

  // Each auxiliary slab is transformed once for all requested domain blocks.
  // The generated equations use chemists' order for spatial orbitals and
  // antisymmetrized physicists' order for spinors.
  void FittedBlocks(ExecutionContext& context, const SCFResult<T>& reference,
                    NDArray<const T, 2> coefficients,
                    const ICOrbitalPartition& partition, Allocator allocator,
                    std::size_t bytes, double scale) {
    using Recipe = std::conditional_t<kSpinor, WickFactorAntisymmetric<T>,
                                      WickFactorERI<T>>;
    const auto mol = reference.Molecule().View();
    const auto rank = mol.coulomb->Rank();
    const auto worker = as<std::size_t>(context.Rank());
    const auto workers = as<std::size_t>(context.Size());
    const auto start = [&](std::size_t i) {
      return i * (rank / workers) + std::min(i, rank % workers);
    };
    const auto begin = start(worker), end = start(worker + 1);
    const bool active_only = demand == ICIntegralDemand::kActiveOnly;
    const auto columns =
        active_only ? partition.Active() : partition.Correlated();
    const AO2MOSelection<T> selected{
        reference.Frame(), {reference.Identity(), 1}, coefficients, columns};
    const auto policy = context.Policy();
    const EinsumExecutionPolicy execution{policy.max_threads,
                                          EinsumThreading::kAuto, policy.blas};
    const std::array doms{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                          MROrbitalDomain::kExternal};
    context.Validate([&] {
      if (begin == end) {
        for (auto& block : eri_blocks) {
          std::ranges::fill(block.Span(), T{});
        }
        return;
      }
      BudgetAllocator budget(allocator, context.MemoryLimit() - bytes);
      const auto work = budget.GetAllocator();
      ForEachFittedMOBlock(
          mol, selected, begin, end, budget, execution,
          [&](auto factors, T beta) {
            const auto range = [&](MROrbitalDomain d) {
              const auto offset = active_only ? 0 : DomainOffset(d);
              return NDArraySlice::Range(offset, offset + DomainExtent(d));
            };
            std::array<NDArray<const T, 3>, 9> pairs;
            for (auto p : doms) {
              for (auto q : doms) {
                if (active_only && (p != MROrbitalDomain::kActive ||
                                    q != MROrbitalDomain::kActive)) {
                  continue;
                }
                pairs[Block1Index(p, q)] =
                    factors.SliceAxis(1, range(p)).SliceAxis(2, range(q));
              }
            }
            const auto pair = [&](auto p, auto q) {
              return pairs[Block1Index(p, q)].AsDynamic();
            };
            ForRequiredBlocks([&](auto id, auto p, auto q, auto r, auto s) {
              auto& block = eri_blocks[id];
              if (!Canonical(p, q, r, s)) {
                return;
              }
              if (!block.Size()) {
                return;
              }
              const NDArray<T, 4> out(block.Span(),
                                      {DomainExtent(p), DomainExtent(q),
                                       DomainExtent(r), DomainExtent(s)});
              const auto inputs = [&]() -> typename Recipe::Inputs {
                if constexpr (kSpinor) {
                  return {pair(p, r), pair(q, s), pair(p, s), pair(q, r)};
                } else {
                  return {pair(p, q), pair(r, s)};
                }
              }();
              const Recipe plan(work, inputs, out.AsDynamic(),
                                budget.AvailableBytes(), execution);
              auto scratch =
                  AllocateSolverBuffer<T>(work, plan.WorkspaceElements());
              plan.Execute(inputs, out.AsDynamic(), scratch.Span(), T{scale},
                           beta);
            });
          });
    });
    symmetric_blocks = true;
    CompleteBlocks(&context,
                   [&](auto, std::span<T> data) { context.Sum(data); });
  }

  static constexpr bool Canonical(MROrbitalDomain p, MROrbitalDomain q,
                                  MROrbitalDomain r, MROrbitalDomain s) {
    return p <= q && r <= s && Block1Index(p, q) <= Block1Index(r, s);
  }

  template <class Publish>
  void CompleteBlocks(ExecutionContext* context, Publish&& publish) {
    if (context && context->Size() > 1) {
      ForRequiredBlocks([&](auto id, auto p, auto q, auto r, auto s) {
        if (has_eri[id] && eri_blocks[id].Size() &&
            (!symmetric_blocks || Canonical(p, q, r, s))) {
          auto data = eri_blocks[id].Span();
          const bool exchange = p == r && q == s;
          if (!symmetric_blocks || context->Size() <= context->MaxNodeSize() ||
              (!exchange && p != q && r != s) || data.size() < 32768) {
            publish(id, data);
            return;
          }
          // A repeated MO domain admits intra-pair exchange. Equal domain
          // pairs admit matrix transposition (adjoint for spinors).
          const auto left = ArrayMultiply(DomainExtent(p), DomainExtent(q));
          const auto n = exchange ? left : DomainExtent(p == q ? p : r);
          const auto columns = exchange || p != q ? 1UZ : data.size() / left;
          const auto batches = exchange || p == q ? 1UZ : left;
          const auto triangle = PairCount(n, PairKind::kSymmetric);
          const auto move = [&]<bool unpack>(auto b, auto i) {
            const auto m = (i + 1) * columns;
            auto* full = data.data() + (b * n + i) * n * columns;
            auto* packed =
                data.data() +
                (b * triangle + PairCount(i, PairKind::kSymmetric)) * columns;
            if (packed != full) {
              if constexpr (unpack) {
                std::copy_backward(packed, packed + m, full + m);
              } else {
                std::copy(full, full + m, packed);
              }
            }
          };
          for (auto b = 0UZ; b < batches; ++b) {
            for (auto i = 0UZ; i < n; ++i) {
              move.template operator()<false>(b, i);
            }
          }
          publish(id, data.first(batches * triangle * columns));
          for (auto b = batches; b--;) {
            for (auto i = n; i--;) {
              move.template operator()<true>(b, i);
            }
          }
          context->Execute(batches * n, [&](auto k, WorkerContext) {
            const auto i = k % n, b = k / n;
            for (auto j = 0UZ; j < i; ++j) {
              const auto* src = data.data() + (k * n + j) * columns;
              auto* dst = data.data() + ((b * n + j) * n + i) * columns;
              for (auto m = 0UZ; m < columns; ++m) {
                if constexpr (kSpinor) {
                  dst[m] = exchange ? ArrayConjugate(src[m]) : -src[m];
                } else {
                  dst[m] = src[m];
                }
              }
            }
          });
        }
      });
    }
    if (!symmetric_blocks)
      return;
    CollectivePhase(context, [&] {
      // Spinor exchanges within bra/ket have odd parity. Exchanging
      // the two pairs conjugates the integral.
      ForRequiredBlocks([&](auto id, auto p, auto q, auto r, auto s) {
        auto& block = eri_blocks[id];
        if (!has_eri[id] || !block.Size() || Canonical(p, q, r, s))
          return;
        const auto [a, b] = std::minmax(p, q);
        const auto [c, d] = std::minmax(r, s);
        const bool exchange = Block1Index(a, b) > Block1Index(c, d);
        auto source = exchange ? ERIBlock(c, d, a, b) : ERIBlock(a, b, c, d);
        if constexpr (kSpinor) {
          if (exchange) {
            source = source.Conjugate();
          }
        }
        const int x = exchange ? 2 : 0, y = 2 - x;
        const auto view = source.TransposeView(
            {x + (p > q), x + (p <= q), y + (r > s), y + (r <= s)});
        const NDArray<T, 4> out(
            block.Span(), {DomainExtent(p), DomainExtent(q), DomainExtent(r),
                           DomainExtent(s)});
        const auto sign = kSpinor && ((p > q) != (r > s)) ? T{-1} : T{1};
        ArrayCopyWithThreads(
            view, out, sign, T{},
            context ? ThreadingFor(context->Policy()).outer_threads : 1);
      });
    });
  }

 public:
  // Construct from a molecular spatial RHF/ROHF reference & orbital
  // partition. Uses AutoQC's GTO + AO2MO half/pair transform and
  // MCSCFFockInto; never builds EEEE unless demand == kMRCISDFull.
  template <class HF>
    requires(!kSpinor && std::same_as<typename HF::Scalar, double>)
  static ICMOIntegrals FromMolecularSpatialHF(
      ExecutionContext& context, const HF& hf,
      const SCFResult<double>& reference, const ICOrbitalPartition& partition,
      ICIntegralDemand demand, Allocator allocator,
      const CITrialOrbitals<double>* trial = nullptr,
      GtoBackend backend = GtoBackend::kLibcint) {
    const auto& molecule = reference.Molecule();
    const auto mol = molecule.View();
    const auto frame = MakeAOFrame(mol, AoRepresentation::kSpherical);
    const auto n_ao = frame.dimension;
    const auto n_mo = reference.Report().rank;
    const auto dims = partition.Dims();
    const auto n_corr = dims.Total();
    ArrayRequire(partition.TotalMO() == n_mo, ArrayErrorCode::kLayout);

    ICMOIntegrals res;
    res.dims = dims;
    res.demand = demand;
    res.symmetry = ICSymmetryFromPointGroupState(
        reference.PointGroupState(), partition.Correlated(), allocator);
    res.f_core = AllocateSolverBuffer<double>(allocator, n_corr * n_corr);
    res.fock = AllocateSolverBuffer<double>(allocator, n_corr * n_corr);
    res.InitDeltas(allocator);

    // 1. Core Fock (frozen + correlated inactive closed shell) via
    // MCSCFFockInto
    const auto n_closed = partition.n_frozen + partition.n_inactive;
    const auto closed_cols = partition.mo_order.Span().first(n_closed);
    auto f_full = AllocateSolverBuffer<double>(allocator, n_mo * n_mo);
    auto empty_d1 = AllocateSolverBuffer<double>(allocator, 0);
    MCSCFFockInto(hf, reference, trial, closed_cols, {},
                  NDArray<const double, 2>(empty_d1.Span(), {0, 0}),
                  NDArray<double, 2>(f_full.Span(), {n_mo, n_mo}), context,
                  context.MemoryLimit());
    if (context.Size() > 1) {
      context.Broadcast(f_full.Span(), 0);
    }

    // Compute e_closed = E_nuc + sum_{c in closed} (h_cc + f_core_cc)
    const auto c_mo =
        (trial ? trial->Coefficients(reference) : reference.Coefficients())
            .SliceAxis(1, NDArraySlice::Range(0, n_mo));
    double e_nuc = 0.0;
    if constexpr (requires { hf.HamiltonianModel(); }) {
      e_nuc = SCFClassicalEnergy(mol, hf.HamiltonianModel());
    } else {
      e_nuc = SCFClassicalEnergy(mol);
    }
    auto h_closed =
        AllocateSolverBuffer<double>(allocator, n_closed * n_closed);
    if (n_closed > 0) {
      MCSCFMixedOneBodyInto<true>(
          reference.Hcore(),
          AO2MOSelection<double>{
              reference.Frame(), {reference.Identity(), 1}, c_mo, closed_cols},
          NDArray<double, 2>(h_closed.Span(), {n_closed, n_closed}), allocator);
    }
    double ec = e_nuc;
    for (std::size_t i = 0; i < n_closed; ++i) {
      const auto col = closed_cols[i];
      ec += h_closed.Span()[i * n_closed + i] + f_full.Span()[col * n_mo + col];
    }
    res.e_closed = ec;

    const auto corr_cols = partition.Correlated();
    for (std::size_t p = 0; p < n_corr; ++p) {
      for (std::size_t q = 0; q < n_corr; ++q) {
        res.f_core.Span()[p * n_corr + q] =
            f_full.Span()[corr_cols[p] * n_mo + corr_cols[q]];
      }
    }
    std::ranges::copy(res.f_core.Span(), res.fock.Span().begin());
    res.RefreshOneBodyBlocks(allocator);

    const auto eri_bytes = res.AllocateERIBlocks(context, allocator);
    if (mol.coulomb) {
      res.FittedBlocks(context, reference, c_mo, partition, allocator,
                       eri_bytes, ICMolecularCoulombScale(hf));
      return res;
    }

    // 2. Demand-driven spatial chemists' AO2MO blocks (pq|rs).
    // Rank 0 transforms and broadcasts for consistent replicated blocks.
    GtoRequest req(backend, GtoOperator::kCoulomb,
                   AoRepresentation::kSpherical);
    req.memory_mode = GtoMemoryMode::kAllowExternal;
    const auto policy = context.Policy();
    const EinsumExecutionPolicy execution{policy.max_threads,
                                          EinsumThreading::kAuto, policy.blas};
    const auto pairs = PairCount(n_ao, PairKind::kSymmetric);
    const std::array doms{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                          MROrbitalDomain::kExternal};
    auto cols_for = [&](MROrbitalDomain d) -> std::span<const std::size_t> {
      switch (d) {
        case MROrbitalDomain::kInactive:
          return partition.Inactive();
        case MROrbitalDomain::kActive:
          return partition.Active();
        case MROrbitalDomain::kExternal:
          return partition.External();
      }
      return {};
    };
    auto sel_for = [&](MROrbitalDomain d) {
      return std::array<AO2MOSelection<double>, 1>{
          {{frame, {reference.Identity(), 1}, c_mo, cols_for(d), 0}}};
    };

    if (context.Rank() == 0) {
      const GtoPlan plan(req, mol, GtoSymmetry::kS1, allocator,
                         context.MemoryLimit());
      // Compute canonical (d0 <= d1) half-transformed panels, transform
      // right pairs (d2, d3), and scatter using real 8-fold symmetry
      // (pq|rs)=(qp|rs).
      for (std::size_t s0 = 0; s0 < 3; ++s0) {
        const auto d0 = doms[s0];
        const auto n0 = res.DomainExtent(d0);
        if (n0 == 0) {
          continue;
        }
        for (std::size_t s1 = s0; s1 < 3; ++s1) {
          const auto d1 = doms[s1];
          const auto n1 = res.DomainExtent(d1);
          if (n1 == 0) {
            continue;
          }
          // Check if any block with bra pair {d0, d1} is needed.
          bool any_needed = false;
          for (std::size_t s2 = 0; s2 < 3; ++s2) {
            for (std::size_t s3 = s2; s3 < 3; ++s3) {
              if (ICBlockRequired(demand, d0, d1, doms[s2], doms[s3])) {
                any_needed = true;
              }
            }
          }
          if (!any_needed) {
            continue;
          }

          const auto rows = ArrayMultiply(n0, n1);
          auto half_buf = AllocateSolverBuffer<double>(
              allocator, ArrayMultiply(rows, pairs));
          const NDArray<double, 2> half(half_buf.Span(), {rows, pairs});
          {
            AO2MOGtoHalfWorkspace<double, 1> half_ws(
                plan, mol, sel_for(d0), sel_for(d1), allocator,
                context.MemoryLimit(), 32, 64, execution);
            half_ws.ReadInto(0, half);
          }

          for (std::size_t s2 = 0; s2 < 3; ++s2) {
            const auto d2 = doms[s2];
            const auto n2 = res.DomainExtent(d2);
            if (n2 == 0) {
              continue;
            }
            for (std::size_t s3 = s2; s3 < 3; ++s3) {
              const auto d3 = doms[s3];
              const auto n3 = res.DomainExtent(d3);
              if (n3 == 0) {
                continue;
              }
              if (!ICBlockRequired(demand, d0, d1, d2, d3)) {
                continue;
              }

              const auto idx0123 = Block2Index(d0, d1, d2, d3);
              auto out = NDArray<double, 4>(res.eri_blocks[idx0123].Span(),
                                            {n0, n1, n2, n3});
              AO2MOPairWorkspace<double, 1> pair_ws(
                  sel_for(d2), sel_for(d3), allocator, context.MemoryLimit(),
                  32, 16);
              pair_ws.Execute(
                  rows,
                  [&](std::size_t row, std::size_t k, std::size_t l,
                      NDArray<double, 2> panel) {
                    for (std::size_t i = 0; i < panel.shape()[0]; ++i) {
                      for (std::size_t j = 0; j < panel.shape()[1]; ++j) {
                        const auto [a, b] = std::minmax(k + i, l + j);
                        panel.At({i, j}) = half.At(
                            {row, PairIndex(b, a, PairKind::kSymmetric)});
                      }
                    }
                  },
                  [&](std::size_t row, std::size_t r, std::size_t s,
                      NDArray<const double, 2> block) {
                    const auto p = row / n1;
                    const auto q = row % n1;
                    for (std::size_t i = 0; i < block.shape()[0]; ++i) {
                      for (std::size_t j = 0; j < block.shape()[1]; ++j) {
                        out.At({p, q, r + i, s + j}) = block.At({i, j});
                      }
                    }
                  },
                  execution);

              // Fill symmetry mirrors (d1,d0,d2,d3), (d0,d1,d3,d2),
              // (d1,d0,d3,d2)
              if (d0 != d1) {
                auto m = NDArray<double, 4>(
                    res.eri_blocks[Block2Index(d1, d0, d2, d3)].Span(),
                    {n1, n0, n2, n3});
                for (std::size_t p = 0; p < n0; ++p) {
                  for (std::size_t q = 0; q < n1; ++q) {
                    for (std::size_t r = 0; r < n2; ++r) {
                      for (std::size_t s = 0; s < n3; ++s) {
                        m.At({q, p, r, s}) = out.At({p, q, r, s});
                      }
                    }
                  }
                }
              }
              if (d2 != d3) {
                auto m = NDArray<double, 4>(
                    res.eri_blocks[Block2Index(d0, d1, d3, d2)].Span(),
                    {n0, n1, n3, n2});
                for (std::size_t p = 0; p < n0; ++p) {
                  for (std::size_t q = 0; q < n1; ++q) {
                    for (std::size_t r = 0; r < n2; ++r) {
                      for (std::size_t s = 0; s < n3; ++s) {
                        m.At({p, q, s, r}) = out.At({p, q, r, s});
                      }
                    }
                  }
                }
              }
              if (d0 != d1 && d2 != d3) {
                auto m = NDArray<double, 4>(
                    res.eri_blocks[Block2Index(d1, d0, d3, d2)].Span(),
                    {n1, n0, n3, n2});
                for (std::size_t p = 0; p < n0; ++p) {
                  for (std::size_t q = 0; q < n1; ++q) {
                    for (std::size_t r = 0; r < n2; ++r) {
                      for (std::size_t s = 0; s < n3; ++s) {
                        m.At({q, p, s, r}) = out.At({p, q, r, s});
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    res.PublishExactBlocks(context, ICMolecularCoulombScale(hf));
    return res;
  }

 private:
  template <class HF>
  static ICMOIntegrals PrepareSpinor(ExecutionContext& context, const HF& hf,
                                     const SCFResult<T>& reference,
                                     NDArray<const T, 2> c_mo,
                                     const ICOrbitalPartition& partition,
                                     ICIntegralDemand demand,
                                     Allocator allocator)
    requires kSpinor
  {
    const auto mol = reference.Molecule().View();
    const auto frame = reference.Frame();
    const auto n = frame.dimension, m = partition.Dims().Total();
    const auto closed = partition.mo_order.Span().first(partition.n_frozen +
                                                        partition.n_inactive);
    const auto select = [&](std::span<const std::size_t> columns) {
      return AO2MOSelection<T>{frame, {reference.Identity(), 1}, c_mo, columns};
    };
    ICMOIntegrals res;
    res.dims = partition.Dims();
    res.demand = demand;
    Buffer<T> density, potential;
    context.Validate([&] {
      res.symmetry = ICSymmetryFromPointGroupState(
          reference.PointGroupState(), partition.Correlated(), allocator);
      res.f_core = AllocateSolverBuffer<T>(allocator, ArrayMultiply(m, m));
      density = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, n));
      potential = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, n));
      std::ranges::fill(density.Span(), T{});
      std::ranges::fill(potential.Span(), T{});
      if (context.Rank() == 0 && !closed.empty()) {
        auto columns =
            AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, closed.size()));
        const NDArray<T, 2> c(columns.Span(), {n, closed.size()});
        select(closed).PackInto(c);
        MatmulInto(c.AsConst(), c.Adjoint(),
                   NDArray<T, 2>(density.Span(), {n, n}));
      }
    });
    hf.WithResponse(
        context, reference,
        [&](const auto& response, std::size_t) {
          response(frame, NDArray<const T, 3>(density.Span(), {1, n, n}),
                   NDArray<T, 3>(potential.Span(), {1, n, n}));
        },
        context.MemoryLimit());
    context.Validate([&] {
      if (context.Rank() != 0) {
        return;
      }
      // Trace the full closed density in AO space, then project only the
      // correlated electronic columns. Frozen orbitals still enter E_closed.
      const NDArray<T, 2> f(potential.Span(), {n, n});
      CopyInto(reference.Hcore(), f, T{1}, T{1});
      res.e_closed = SCFEnergy<T>(
          {frame, reference.Overlap(), reference.Hcore(),
           SCFClassicalEnergy(mol, hf.HamiltonianModel())},
          {frame, 1, density.Span(), potential.Span(), {}, {}, {}});
      ArrayRequire(std::isfinite(res.e_closed), ArrayErrorCode::kNumeric);
      density = {};
      const NDArray<T, 2> core(res.f_core.Span(), {m, m});
      MCSCFMixedOneBodyInto<true>(f.AsConst(), select(partition.Correlated()),
                                  core, allocator);
      // Tight relativistic bases need a global Hermiticity scale.
      double max_abs = 0., herm_err = 0.;
      for (auto p = 0UZ; p < m; ++p) {
        for (auto q = p; q < m; ++q) {
          const auto a = core.At({p, q}), b = core.At({q, p});
          ArrayRequire(SolverFinite(a) && SolverFinite(b),
                       ArrayErrorCode::kNumeric);
          max_abs = std::max({max_abs, std::abs(a), std::abs(b)});
          herm_err = std::max(herm_err, std::abs(a - std::conj(b)));
          const auto avg = .5 * (a + std::conj(b));
          core.At({p, q}) = avg;
          core.At({q, p}) = std::conj(avg);
        }
      }
      ArrayRequire(herm_err <= 1e-8 * std::max(1., max_abs),
                   ArrayErrorCode::kNumeric);
    });
    density = {};
    potential = {};
    if (context.Size() > 1) {
      context.Broadcast(std::span(&res.e_closed, 1), 0);
      context.Broadcast(res.f_core.Span(), 0);
    }
    context.Validate([&] {
      res.InitDeltas(allocator);
      res.fock = AllocateSolverBuffer<T>(allocator, res.f_core.Size());
      std::ranges::copy(res.f_core.Span(), res.fock.Span().begin());
      res.RefreshOneBodyBlocks(allocator);
    });
    const auto eri_bytes = res.AllocateERIBlocks(context, allocator);
    if (mol.coulomb) {
      res.FittedBlocks(context, reference, c_mo, partition, allocator,
                       eri_bytes, ICMolecularCoulombScale(hf));
    }
    return res;
  }

 public:
  // Construct from a 2-component spinor HF (X2C / X2CAMF) reference.
  template <class HF>
    requires(kSpinor &&
             std::same_as<typename HF::Scalar, std::complex<double>> &&
             std::same_as<typename HF::Model::Representation, Spinor2C>)
  static ICMOIntegrals FromMolecularSpinor2CHF(
      ExecutionContext& context, const HF& hf,
      const SCFResult<std::complex<double>>& reference,
      const ICOrbitalPartition& partition, ICIntegralDemand demand,
      Allocator allocator,
      const CITrialOrbitals<std::complex<double>>* trial = nullptr,
      GtoBackend backend = GtoBackend::kLibcint) {
    using Scalar = std::complex<double>;
    const auto& molecule = reference.Molecule();
    const auto mol = molecule.View();
    const auto scalar_frame = MakeAOFrame(mol, AoRepresentation::kSpherical);
    const auto n_scalar = scalar_frame.dimension;
    const auto n_mo = reference.Report().rank;
    ArrayRequire(partition.TotalMO() == n_mo &&
                     reference.Frame().dimension == 2 * n_scalar,
                 ArrayErrorCode::kLayout);

    const auto c_mo =
        (trial ? trial->Coefficients(reference) : reference.Coefficients())
            .SliceAxis(1, NDArraySlice::Range(0, n_mo));
    auto res = PrepareSpinor(context, hf, reference, c_mo, partition, demand,
                             allocator);
    if (mol.coulomb) {
      return res;
    }

    // Transform 2c spinor chemists' (pq|rs) blocks using
    // AO2MOSpinorWorkspace and form antisymmetrized physicists' v[p,q,r,s]
    // = (pr|qs) - (ps|qr).
    const std::array doms{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                          MROrbitalDomain::kExternal};
    auto cols_for = [&](MROrbitalDomain d) -> std::span<const std::size_t> {
      switch (d) {
        case MROrbitalDomain::kInactive:
          return partition.Inactive();
        case MROrbitalDomain::kActive:
          return partition.Active();
        case MROrbitalDomain::kExternal:
          return partition.External();
      }
      return {};
    };
    // Convert spinor-AO MO coefficients to spherical (alpha, beta) AO basis
    // before contracting against spherical scalar AO Coulomb integrals.
    const auto ao_dim = 2 * n_scalar;
    auto converted = AllocateSolverBuffer<Scalar>(allocator, ao_dim * n_mo);
    const NDArray<Scalar, 2> c_sph(converted.Span(), {ao_dim, n_mo});
    {
      auto rot_buf = AllocateSolverBuffer<Scalar>(allocator, ao_dim * ao_dim);
      const NDArray<Scalar, 2> angular(rot_buf.Span(), {ao_dim, ao_dim});
      GtoMolecularSpinorTransformInto(mol, angular, allocator);
      auto pack = AllocateSolverBuffer<Scalar>(
          allocator, MatmulWorkspace(angular, c_mo, c_sph));
      MatmulInto(angular.AsConst(), c_mo, c_sph, pack.Span());
    }
    const auto c_alpha =
        c_sph.AsConst().SliceAxis(0, NDArraySlice::Range(0, n_scalar));
    const auto c_beta =
        c_sph.AsConst().SliceAxis(0, NDArraySlice::Range(n_scalar, ao_dim));

    if (context.Rank() == 0) {
      const auto pairs = PairCount(n_scalar, PairKind::kSymmetric);
      BudgetAllocator ao_budget(allocator, context.MemoryLimit());
      auto local_ctx = context.Local();
      auto ao_s4 = MCSCFPrepareSphericalCoulomb(molecule, backend, pairs,
                                                ao_budget, local_ctx, false);
      local_ctx.Close();
      const NDArray<const double, 2> ao_view(ao_s4.Span(), {pairs, pairs});
      const auto policy = context.Policy();
      const EinsumExecutionPolicy execution{
          policy.max_threads, EinsumThreading::kAuto, policy.blas};

      // Cache needed chemists' blocks (d0, d2 | d1, d3) so each distinct
      // chemists' block is transformed once!
      std::array<Buffer<Scalar>, 81> chem_blocks;
      std::array<bool, 81> has_chem{};
      auto get_chem = [&](MROrbitalDomain a, MROrbitalDomain b,
                          MROrbitalDomain c,
                          MROrbitalDomain d) -> NDArray<const Scalar, 4> {
        const auto cidx = Block2Index(a, b, c, d);
        const auto na = res.DomainExtent(a), nb = res.DomainExtent(b),
                   nc = res.DomainExtent(c), nd = res.DomainExtent(d);
        if (!has_chem[cidx]) {
          chem_blocks[cidx] =
              AllocateSolverBuffer<Scalar>(allocator, na * nb * nc * nd);
          has_chem[cidx] = true;
          if (na * nb * nc * nd > 0) {
            const auto mk_sel = [&](NDArray<const Scalar, 2> coeff,
                                    MROrbitalDomain dom) {
              return AO2MOSelection<Scalar>{scalar_frame,
                                            {reference.Identity(), 1},
                                            coeff,
                                            cols_for(dom),
                                            0};
            };
            const auto req_a =
                GeneralAO2MO(mk_sel(c_alpha, a), mk_sel(c_alpha, b),
                             mk_sel(c_alpha, c), mk_sel(c_alpha, d));
            const auto req_b =
                GeneralAO2MO(mk_sel(c_beta, a), mk_sel(c_beta, b),
                             mk_sel(c_beta, c), mk_sel(c_beta, d));
            AO2MOSpinorWorkspace ws(scalar_frame, req_a, req_b, allocator,
                                    ao_budget.AvailableBytes(),
                                    AO2MOPacking::kS4);
            ws.ExecuteInto(
                ao_view,
                NDArray<Scalar, 4>(chem_blocks[cidx].Span(), {na, nb, nc, nd}),
                execution);
          }
        }
        return NDArray<const Scalar, 4>(chem_blocks[cidx].Span(),
                                        {na, nb, nc, nd});
      };

      for (auto d0 : doms) {
        const auto n0 = res.DomainExtent(d0);
        for (auto d1 : doms) {
          const auto n1 = res.DomainExtent(d1);
          for (auto d2 : doms) {
            const auto n2 = res.DomainExtent(d2);
            for (auto d3 : doms) {
              if (!ICBlockRequired(demand, d0, d1, d2, d3)) {
                continue;
              }
              const auto n3 = res.DomainExtent(d3);
              if (n0 * n1 * n2 * n3 == 0) {
                continue;
              }
              const auto g_prqs = get_chem(d0, d2, d1, d3);
              const auto g_psqr = get_chem(d0, d3, d1, d2);
              auto out = NDArray<Scalar, 4>(
                  res.eri_blocks[Block2Index(d0, d1, d2, d3)].Span(),
                  {n0, n1, n2, n3});
              for (std::size_t p = 0; p < n0; ++p) {
                for (std::size_t q = 0; q < n1; ++q) {
                  for (std::size_t r = 0; r < n2; ++r) {
                    for (std::size_t s = 0; s < n3; ++s) {
                      out.At({p, q, r, s}) =
                          g_prqs.At({p, r, q, s}) - g_psqr.At({p, s, q, r});
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    res.PublishExactBlocks(context, ICMolecularCoulombScale(hf));
    return res;
  }

  template <class HF, std::size_t targets>
  static ICMOIntegrals FromMCSCF(ExecutionContext& context, const HF& hf,
                                 const MCSCFResult<targets, T>& mcscf,
                                 const ICOrbitalPartition& partition,
                                 ICIntegralDemand demand, Allocator allocator,
                                 GtoBackend backend) {
    const auto* trial = mcscf.frame ? &*mcscf.frame : nullptr;
    auto result = [&] {
      if constexpr (kSpinor) {
        if constexpr (std::same_as<typename HF::Model::Representation, Rkb4C>) {
          constexpr auto options = HF::Model::kDiracOptions;
          const auto& ref = mcscf.reference;
          // A single LL + (1/2c)^2 SS pair represents full Dirac-Coulomb only.
          if constexpr (options.interaction != DiracInteraction::kCoulomb ||
                        !options.with_ssss) {
            throw ArrayError(ArrayErrorCode::kBackend);
          }
          context.Validate([&] {
            ArrayRequire(ref.Molecule().View().coulomb != nullptr,
                         ArrayErrorCode::kBackend);
            const auto rank = ref.Report().rank;
            ArrayRequire(
                mcscf.light_speed == options.light_speed &&
                    (!trial || trial->LightSpeed() == options.light_speed) &&
                    partition.TotalMO() == rank / 2 &&
                    partition.mo_order.Size() == rank / 2,
                ArrayErrorCode::kLayout);
            auto electronic =
                AllocateSolverBuffer<std::size_t>(allocator, rank / 2);
            RkbSCFOrbitals::ElectronicColumnsInto(
                ref.Energies(), options.light_speed, electronic.Span());
            ArrayRequire(std::ranges::is_permutation(partition.mo_order.Span(),
                                                     electronic.Span()),
                         ArrayErrorCode::kLayout);
          });
          return PrepareSpinor(context, hf, ref, mcscf.Coefficients(),
                               partition, demand, allocator);
        } else {
          return FromMolecularSpinor2CHF(context, hf, mcscf.reference,
                                         partition, demand, allocator, trial,
                                         backend);
        }
      } else {
        return FromMolecularSpatialHF(context, hf, mcscf.reference, partition,
                                      demand, allocator, trial, backend);
      }
    }();
    result.dims.n_active_electrons = mcscf.active_electrons;
    return result;
  }

  // Helper to construct IndexSpace descriptors for WickContractionInput.
  IndexSpace SpaceFor(MROrbitalDomain d) const {
    return IndexSpace{.identity = MROrbitalDomainSlot(d) + 1UZ,
                      .version = 0,
                      .extent = DomainExtent(d),
                      .first = 0,
                      .step = 1};
  }

  WickAbelianGroup WickGroup() const noexcept {
    WickAbelianGroup g{};
    g.irrep_count = symmetry.irrep_count;
    g.mult = symmetry.mult_table;
    g.dual = symmetry.dual_table;
    return g;
  }

  std::span<const std::uint8_t> DomainIrreps(MROrbitalDomain d) const {
    if (d < MROrbitalDomain::kInactive || d > MROrbitalDomain::kExternal) {
      return {};
    }
    const std::array extents{dims.n_inactive, dims.n_active, dims.n_external};
    const std::array offsets{0UZ, dims.n_inactive,
                             dims.n_inactive + dims.n_active};
    const auto slot = MROrbitalDomainSlot(d);
    return symmetry.mo_irreps.Span().subspan(offsets[slot], extents[slot]);
  }

  // Populate WickContractionInput<T, Rank> for any integral/delta binding
  // slot in [5..106] (RDM slots 0..4 and Amplitude slots 107..118 are bound
  // by the caller).
  template <std::size_t tensor_rank>
  WickContractionInput<T, tensor_rank> BindIntegralLeaf(
      std::size_t slot, bool with_symmetry = false) const {
    const std::array doms{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                          MROrbitalDomain::kExternal};
    const bool use_sym = with_symmetry && symmetry.IsNontrivial() &&
                         symmetry.mo_irreps.Size() == dims.Total();
    auto attach_sym2 = [&](auto bnd, MROrbitalDomain d0, MROrbitalDomain d1) {
      if (!use_sym) {
        return bnd;
      }
      WickTensorSymmetry<tensor_rank> sym{};
      sym.group = WickGroup();
      sym.arity = 2;
      sym.sector = 0;
      sym.active = true;
      sym.axis_irreps[0] = DomainIrreps(d0);
      sym.axis_irreps[1] = DomainIrreps(d1);
      sym.axis_dual[0] = kSpinor;
      sym.axis_dual[1] = false;
      return bnd.WithSymmetry(sym);
    };
    auto attach_sym4 = [&](auto bnd, MROrbitalDomain d0, MROrbitalDomain d1,
                           MROrbitalDomain d2, MROrbitalDomain d3) {
      if (!use_sym) {
        return bnd;
      }
      WickTensorSymmetry<tensor_rank> sym{};
      sym.group = WickGroup();
      sym.arity = 4;
      sym.sector = 0;
      sym.active = true;
      sym.axis_irreps[0] = DomainIrreps(d0);
      sym.axis_irreps[1] = DomainIrreps(d1);
      sym.axis_irreps[2] = DomainIrreps(d2);
      sym.axis_irreps[3] = DomainIrreps(d3);
      sym.axis_dual[0] = kSpinor;
      sym.axis_dual[1] = kSpinor;
      sym.axis_dual[2] = false;
      sym.axis_dual[3] = false;
      return bnd.WithSymmetry(sym);
    };
    auto to_dyn = [](const auto& v) {
      return NDArray<const T>(v.Storage(), v.shape(), v.strides(), v.Origin(),
                              v.IsConjugated());
    };
    if (slot >= 5 && slot < 8) {
      const auto d = doms[slot - 5];
      const auto n = DomainExtent(d);
      const auto& buf = (slot == 5) ? delta_i : (slot == 6) ? delta_a : delta_e;
      const std::array sp{SpaceFor(d), SpaceFor(d)};
      const std::array<std::size_t, 2> sh{n, n};
      const std::array<std::ptrdiff_t, 2> st{as<std::ptrdiff_t>(n), 1};
      return attach_sym2(WickContractionInput<T, tensor_rank>::Dense(
                             NDArray<const T>(buf.Span(), sh, st), sp),
                         d, d);
    }
    if (slot >= 8 && slot < 17) {
      const auto k = slot - 8;
      const auto d0 = doms[k / 3], d1 = doms[k % 3];
      const std::array sp{SpaceFor(d0), SpaceFor(d1)};
      const auto blk = OneBodyBlock(d0, d1);
      return attach_sym2(
          WickContractionInput<T, tensor_rank>::Dense(to_dyn(blk), sp), d0, d1);
    }
    if (slot >= 17 && slot < 26) {
      const auto k = slot - 17;
      const auto d0 = doms[k / 3], d1 = doms[k % 3];
      const std::array sp{SpaceFor(d0), SpaceFor(d1)};
      const auto blk = FockBlock(d0, d1);
      return attach_sym2(
          WickContractionInput<T, tensor_rank>::Dense(to_dyn(blk), sp), d0, d1);
    }
    if (slot >= 26 && slot < 107) {
      const auto k = slot - 26;
      const auto d0 = doms[k / 27], d1 = doms[(k / 9) % 3],
                 d2 = doms[(k / 3) % 3], d3 = doms[k % 3];
      const std::array sp{SpaceFor(d0), SpaceFor(d1), SpaceFor(d2),
                          SpaceFor(d3)};
      const auto blk = ERIBlock(d0, d1, d2, d3);
      if constexpr (kSpinor) {
        if (d0 == d1 && d2 == d3) {
          const std::array<std::size_t, 2> groups{2, 2};
          return attach_sym4(WickContractionInput<T, tensor_rank>::TrustedDense(
                                 to_dyn(blk), sp, groups),
                             d0, d1, d2, d3);
        }
        if (d0 == d1) {
          const std::array<std::size_t, 3> groups{2, 1, 1};
          return attach_sym4(WickContractionInput<T, tensor_rank>::TrustedDense(
                                 to_dyn(blk), sp, groups),
                             d0, d1, d2, d3);
        }
        if (d2 == d3) {
          const std::array<std::size_t, 3> groups{1, 1, 2};
          return attach_sym4(WickContractionInput<T, tensor_rank>::TrustedDense(
                                 to_dyn(blk), sp, groups),
                             d0, d1, d2, d3);
        }
      }
      return attach_sym4(
          WickContractionInput<T, tensor_rank>::Dense(to_dyn(blk), sp), d0, d1,
          d2, d3);
    }
    ArrayRequire(false, ArrayErrorCode::kBounds);
    return WickContractionInput<T, tensor_rank>{};
  }
};
template <LapackScalar T>
void ICPrepareFockAndOrbitals(ICMOIntegrals<T>& ints, NDArray<const T, 2> rdm1,
                              bool semicanonicalize, Allocator allocator,
                              Buffer<double>& eps_i, Buffer<double>& eps_e,
                              ExecutionContext* context = nullptr,
                              Buffer<T>* external_rotation = nullptr) {
  CollectivePhase(context, [&] { ints.UpdateFock(rdm1, allocator); });
  if (semicanonicalize) {
    auto transform = ints.Semicanonicalize(allocator, context);
    if (external_rotation) {
      *external_rotation = std::move(transform.u_e);
    }
    eps_i = std::move(transform.eps_i);
    eps_e = std::move(transform.eps_e);
    return;
  }
  const auto fill_diagonal = [&](MROrbitalDomain domain,
                                 Buffer<double>& energies) {
    const auto fock = ints.FockBlock(domain, domain);
    const auto m = fock.shape()[0];
    energies = AllocateSolverBuffer<double>(allocator, m);
    double max_abs = 0.0;
    double max_offdiag = 0.0;
    double max_imag_diag = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < m; ++j) {
        const T v = fock.At({i, j});
        ArrayRequire(SolverFinite(v), ArrayErrorCode::kNumeric);
        max_abs = std::max(max_abs, std::abs(v));
        if (i == j) {
          max_imag_diag = std::max(max_imag_diag, std::abs(std::imag(v)));
        } else {
          max_offdiag = std::max(max_offdiag, std::abs(v));
        }
      }
      energies.Span()[i] = std::real(fock.At({i, i}));
    }
    const double tol = 1e-8 * std::max(1.0, max_abs);
    ArrayRequire(max_offdiag <= tol && max_imag_diag <= tol,
                 ArrayErrorCode::kNumeric);
  };
  fill_diagonal(MROrbitalDomain::kInactive, eps_i);
  fill_diagonal(MROrbitalDomain::kExternal, eps_e);
}

}  // namespace autoqc
#endif  // AUTOQC_IC_INTEGRALS_HPP
