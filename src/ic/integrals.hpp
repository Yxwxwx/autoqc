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
#include <utility>

#include "ao2mo/gto.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "ao2mo/relativistic.hpp"
#include "ci/double_group_space.hpp"
#include "ci/orbital_frame.hpp"
#include "ci/space.hpp"
#include "ic/spaces.hpp"
#include "mcscf/integrals.hpp"
#include "mcscf/mcscf.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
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
    return {n_inactive, n_active, n_external};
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
    ArrayRequire(result.frozen <= result.closed &&
                     extra_frozen <= result.closed - result.frozen &&
                     result.closed <= occ.size() && occ.size() <= n_mo,
                 ArrayErrorCode::kLayout);
    ICOrbitalPartition p;
    p.n_frozen = result.frozen + extra_frozen;
    p.n_inactive = result.closed - p.n_frozen;
    p.n_active = occ.size() - result.closed;
    p.n_external = n_mo - occ.size();
    p.mo_order = AllocateSolverBuffer<std::size_t>(allocator, n_mo);
    auto out = p.mo_order.Span();

    auto used = AllocateSolverBuffer<std::uint8_t>(allocator, n_mo);
    std::fill(used.Span().begin(), used.Span().end(), std::uint8_t{0});
    for (std::size_t i = 0; i < occ.size(); ++i) {
      ArrayRequire(occ[i] < n_mo && used.Span()[occ[i]] == 0,
                   ArrayErrorCode::kLayout);
      out[i] = occ[i];
      used.Span()[occ[i]] = 1;
    }
    std::size_t ext_pos = occ.size();
    for (std::size_t m = 0; m < n_mo; ++m) {
      if (used.Span()[m] == 0) {
        out[ext_pos++] = m;
      }
    }
    ArrayRequire(ext_pos == n_mo, ArrayErrorCode::kLayout);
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
  ICCanonicalTransform<T> Semicanonicalize(Allocator allocator) {
    ICCanonicalTransform<T> tr;
    const auto n_i = dims.n_inactive;
    const auto n_a = dims.n_active;
    const auto n_e = dims.n_external;
    const auto n = dims.Total();

    tr.u_i = AllocateSolverBuffer<T>(allocator, n_i * n_i);
    tr.u_e = AllocateSolverBuffer<T>(allocator, n_e * n_e);
    tr.eps_i = AllocateSolverBuffer<double>(allocator, n_i);
    tr.eps_e = AllocateSolverBuffer<double>(allocator, n_e);
    tr.eps_a = AllocateSolverBuffer<double>(allocator, n_a);

    bool sym_blocked =
        symmetry.IsNontrivial() && symmetry.mo_irreps.Size() == n;
    if (sym_blocked) {
      auto check_block_diag = [&](MROrbitalDomain dom) -> bool {
        const auto m = DomainExtent(dom);
        if (m <= 1) {
          return true;
        }
        const auto ir = (dom == MROrbitalDomain::kInactive)
                            ? symmetry.InactiveIrreps(dims)
                            : symmetry.ExternalIrreps(dims);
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
          !check_block_diag(MROrbitalDomain::kExternal)) {
        symmetry = ICSymmetryInfo::Trivial(n, allocator);
        sym_blocked = false;
      }
    }

    auto diag_block = [&](MROrbitalDomain dom, Buffer<T>& u_buf,
                          Buffer<double>& eps_buf) {
      const auto m = DomainExtent(dom);
      if (m == 0) {
        return;
      }
      const auto src = FockBlock(dom, dom);
      if (sym_blocked) {
        std::ranges::fill(u_buf.Span(), T{});
        const auto ir = (dom == MROrbitalDomain::kInactive)
                            ? symmetry.InactiveIrreps(dims)
                            : symmetry.ExternalIrreps(dims);
        auto cols = AllocateSolverBuffer<std::size_t>(allocator, m);
        for (std::uint8_t g = 0; g < symmetry.irrep_count; ++g) {
          std::size_t cnt = 0;
          for (std::size_t p = 0; p < m; ++p) {
            if (ir[p] == g) {
              cols.Span()[cnt++] = p;
            }
          }
          if (cnt == 0) {
            continue;
          }
          auto f_sub = AllocateSolverBuffer<T>(allocator, cnt * cnt);
          auto u_sub = AllocateSolverBuffer<T>(allocator, cnt * cnt);
          auto e_sub = AllocateSolverBuffer<double>(allocator, cnt);
          for (std::size_t a = 0; a < cnt; ++a) {
            const auto pa = cols.Span()[a];
            for (std::size_t b = 0; b < cnt; ++b) {
              const auto pb = cols.Span()[b];
              f_sub.Span()[a * cnt + b] =
                  T{0.5} *
                  (src.At({pa, pb}) + ArrayConjugate(src.At({pb, pa})));
            }
          }
          const auto ws = EighWorkspace<T>(cnt);
          auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
          auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
          auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
          const int info = EighInto(
              NDArray<const T, 2>(f_sub.Span(), {cnt, cnt}),
              NDArray<double, 1>(e_sub.Span(), {cnt}),
              NDArray<T, 2>(u_sub.Span(), {cnt, cnt}),
              LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
          ArrayRequire(info == 0, ArrayErrorCode::kBackend);
          for (std::size_t b = 0; b < cnt; ++b) {
            const auto pb = cols.Span()[b];
            eps_buf.Span()[pb] = e_sub.Span()[b];
            for (std::size_t a = 0; a < cnt; ++a) {
              const auto pa = cols.Span()[a];
              u_buf.Span()[pa * m + pb] = u_sub.Span()[a * cnt + b];
            }
          }
        }
        return;
      }
      auto f_blk = AllocateSolverBuffer<T>(allocator, m * m);
      for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t q = 0; q < m; ++q) {
          const T v =
              T{0.5} * (src.At({p, q}) + ArrayConjugate(src.At({q, p})));
          f_blk.Span()[p * m + q] = v;
        }
      }
      const auto ws = EighWorkspace<T>(m);
      auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
      auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
      auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
      const int info =
          EighInto(NDArray<const T, 2>(f_blk.Span(), {m, m}),
                   NDArray<double, 1>(eps_buf.Span(), {m}),
                   NDArray<T, 2>(u_buf.Span(), {m, m}),
                   LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
      ArrayRequire(info == 0, ArrayErrorCode::kBackend);
    };
    diag_block(MROrbitalDomain::kInactive, tr.u_i, tr.eps_i);
    diag_block(MROrbitalDomain::kExternal, tr.u_e, tr.eps_e);
    for (std::size_t u = 0; u < n_a; ++u) {
      tr.eps_a.Span()[u] = std::real(fock.Span()[(n_i + u) * n + (n_i + u)]);
    }

    // Build full block-diagonal U = diag(U_I, I_A, U_E)
    auto u_full = AllocateSolverBuffer<T>(allocator, n * n);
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
    auto tmp1 = AllocateSolverBuffer<T>(allocator, n * n);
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

    // Rotate populated 2-body blocks along I and E axes.
    // Spinor physicists' v[p,q,r,s] = <pq||rs> has bra=(p,q) -> U†, ket=(r,s)
    // -> U. Scalar chemists' (pq|rs) is real orthogonal -> U^T on all 4 legs.
    const std::array doms{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                          MROrbitalDomain::kExternal};
    auto get_u = [&](MROrbitalDomain d) -> NDArray<const T, 2> {
      if (d == MROrbitalDomain::kInactive) {
        return NDArray<const T, 2>(tr.u_i.Span(), {n_i, n_i});
      }
      if (d == MROrbitalDomain::kExternal) {
        return NDArray<const T, 2>(tr.u_e.Span(), {n_e, n_e});
      }
      return NDArray<const T, 2>(delta_a.Span(), {n_a, n_a});
    };

    for (auto d0 : doms) {
      for (auto d1 : doms) {
        for (auto d2 : doms) {
          for (auto d3 : doms) {
            const auto idx = Block2Index(d0, d1, d2, d3);
            if (!has_eri[idx]) {
              continue;
            }
            const std::array ds{d0, d1, d2, d3};
            const std::array ext{DomainExtent(d0), DomainExtent(d1),
                                 DomainExtent(d2), DomainExtent(d3)};
            const std::size_t sz = ext[0] * ext[1] * ext[2] * ext[3];
            if (sz == 0) {
              continue;
            }
            const bool need_rot = (d0 != MROrbitalDomain::kActive) ||
                                  (d1 != MROrbitalDomain::kActive) ||
                                  (d2 != MROrbitalDomain::kActive) ||
                                  (d3 != MROrbitalDomain::kActive);
            if (!need_rot) {
              continue;
            }

            auto buf_a = AllocateSolverBuffer<T>(allocator, sz);
            auto buf_b = AllocateSolverBuffer<T>(allocator, sz);
            std::ranges::copy(eri_blocks[idx].Span(), buf_a.Span().begin());
            // Transform one axis at a time via contiguous BLAS GEMM.
            for (std::size_t axis = 0; axis < 4; ++axis) {
              if (ds[axis] == MROrbitalDomain::kActive) {
                continue;
              }
              const auto u = get_u(ds[axis]);
              const auto m = ext[axis];
              std::size_t left = 1, right = 1;
              for (std::size_t k = 0; k < axis; ++k) {
                left *= ext[k];
              }
              for (std::size_t k = axis + 1; k < 4; ++k) {
                right *= ext[k];
              }
              const bool bra_leg = kSpinor ? (axis < 2) : (axis % 2 == 0);
              if (right == 1) {
                // dst[l, p] = sum_q src[l, q] * op_t[q, p]
                auto op_t = AllocateSolverBuffer<T>(allocator, m * m);
                for (std::size_t q = 0; q < m; ++q) {
                  for (std::size_t p = 0; p < m; ++p) {
                    op_t.Span()[q * m + p] =
                        bra_leg ? ArrayConjugate(u.At({q, p})) : u.At({q, p});
                  }
                }
                MatmulInto(NDArray<const T, 2>(buf_a.Span(), {left, m}),
                           NDArray<const T, 2>(op_t.Span(), {m, m}),
                           NDArray<T, 2>(buf_b.Span(), {left, m}));
              } else {
                // For each l: dst_l[p, r] = sum_q op[p, q] * src_l[q, r]
                auto op = AllocateSolverBuffer<T>(allocator, m * m);
                for (std::size_t p = 0; p < m; ++p) {
                  for (std::size_t q = 0; q < m; ++q) {
                    op.Span()[p * m + q] =
                        bra_leg ? ArrayConjugate(u.At({q, p})) : u.At({q, p});
                  }
                }
                const NDArray<const T, 2> op_view(op.Span(), {m, m});
                const std::size_t slab = m * right;
                for (std::size_t l = 0; l < left; ++l) {
                  MatmulInto(
                      op_view,
                      NDArray<const T, 2>(buf_a.Span().subspan(l * slab, slab),
                                          {m, right}),
                      NDArray<T, 2>(buf_b.Span().subspan(l * slab, slab),
                                    {m, right}));
                }
              }
              std::swap(buf_a, buf_b);
            }
            std::ranges::copy(buf_a.Span(), eri_blocks[idx].Span().begin());
          }
        }
      }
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
    std::array<std::uint64_t, 1> sym_flag{
        as<std::uint64_t>(symmetry.irrep_count)};
    context.Broadcast(std::span<std::uint64_t>(sym_flag), 0);
    if (sym_flag[0] <= 1 && symmetry.IsNontrivial()) {
      symmetry = ICSymmetryInfo::Trivial(dims.Total(), allocator);
    }
    if (f_core.Size() > 0) {
      context.Broadcast(f_core.Span(), 0);
    }
    if (fock.Size() > 0) {
      context.Broadcast(fock.Span(), 0);
    }
    RefreshOneBodyBlocks(allocator);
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

    // Preallocate required blocks on all ranks.
    for (auto d0 : doms) {
      for (auto d1 : doms) {
        for (auto d2 : doms) {
          for (auto d3 : doms) {
            if (!ICBlockRequired(demand, d0, d1, d2, d3)) {
              continue;
            }
            const auto idx = Block2Index(d0, d1, d2, d3);
            const auto sz = res.DomainExtent(d0) * res.DomainExtent(d1) *
                            res.DomainExtent(d2) * res.DomainExtent(d3);
            res.eri_blocks[idx] = AllocateSolverBuffer<double>(allocator, sz);
            res.has_eri[idx] = true;
          }
        }
      }
    }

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
    if (context.Size() > 1) {
      for (std::size_t idx = 0; idx < 81; ++idx) {
        if (res.has_eri[idx] && res.eri_blocks[idx].Size() > 0) {
          context.Broadcast(res.eri_blocks[idx].Span(), 0);
        }
      }
    }
    return res;
  }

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
    const auto dims = partition.Dims();
    const auto n_corr = dims.Total();
    ArrayRequire(partition.TotalMO() == n_mo &&
                     reference.Frame().dimension == 2 * n_scalar,
                 ArrayErrorCode::kLayout);

    ICMOIntegrals res;
    res.dims = dims;
    res.demand = demand;
    res.symmetry = ICSymmetryFromPointGroupState(
        reference.PointGroupState(), partition.Correlated(), allocator);
    res.f_core = AllocateSolverBuffer<Scalar>(allocator, n_corr * n_corr);
    res.fock = AllocateSolverBuffer<Scalar>(allocator, n_corr * n_corr);
    res.InitDeltas(allocator);

    // 1. Core Fock (frozen + correlated inactive) in spinor MO basis, using
    // a global-scale Hermiticity audit (required for uncontracted
    // relativistic bases such as dyall-v3z whose tight s-exponents give
    // O(10^5 Eh) virtual kinetic energies where elementwise 1e-12
    // off-diagonal checks over-reject).
    const auto n_ao = reference.Frame().dimension;
    const auto c_mo =
        (trial ? trial->Coefficients(reference) : reference.Coefficients())
            .SliceAxis(1, NDArraySlice::Range(0, n_mo));
    const auto n_closed = partition.n_frozen + partition.n_inactive;
    const auto closed_cols = partition.mo_order.Span().first(n_closed);
    auto f_full = AllocateSolverBuffer<Scalar>(allocator, n_mo * n_mo);
    {
      auto dens_buf = AllocateSolverBuffer<Scalar>(allocator, n_ao * n_ao);
      auto pot_buf = AllocateSolverBuffer<Scalar>(allocator, n_ao * n_ao);
      std::ranges::fill(dens_buf.Span(), Scalar{});
      std::ranges::fill(pot_buf.Span(), Scalar{});
      if (context.Rank() == 0 && n_closed > 0) {
        auto c_cl_buf =
            AllocateSolverBuffer<Scalar>(allocator, n_ao * n_closed);
        const NDArray<Scalar, 2> c_cl(c_cl_buf.Span(), {n_ao, n_closed});
        AO2MOSelection<Scalar>{
            reference.Frame(), {reference.Identity(), 1}, c_mo, closed_cols}
            .PackInto(c_cl);
        MatmulInto(c_cl.AsConst(), c_cl.Adjoint(),
                   NDArray<Scalar, 2>(dens_buf.Span(), {n_ao, n_ao}));
      }
      const NDArray<const Scalar, 3> d3(dens_buf.Span(), {1, n_ao, n_ao});
      const NDArray<Scalar, 3> v3(pot_buf.Span(), {1, n_ao, n_ao});
      hf.WithResponse(
          context, reference,
          [&](const auto& response, std::size_t) {
            response(reference.Frame(), d3, v3);
          },
          context.MemoryLimit());
      if (context.Rank() == 0) {
        auto tmp_buf = AllocateSolverBuffer<Scalar>(allocator, n_ao * n_mo);
        const NDArray<Scalar, 2> tmp(tmp_buf.Span(), {n_ao, n_mo});
        const NDArray<const Scalar, 2> v2(pot_buf.Span(), {n_ao, n_ao});
        MatmulInto(reference.Hcore(), c_mo, tmp);
        MatmulInto(v2, c_mo, tmp, {}, Scalar{1}, Scalar{1});
        const NDArray<Scalar, 2> f_mat(f_full.Span(), {n_mo, n_mo});
        MatmulInto(c_mo.Adjoint(), tmp.AsConst(), f_mat);
        double max_abs = 0.0;
        double herm_err = 0.0;
        for (std::size_t p = 0; p < n_mo; ++p) {
          for (std::size_t q = p; q < n_mo; ++q) {
            const Scalar a = f_mat.At({p, q});
            const Scalar b = f_mat.At({q, p});
            ArrayRequire(SolverFinite(a) && SolverFinite(b),
                         ArrayErrorCode::kNumeric);
            max_abs = std::max({max_abs, std::abs(a), std::abs(b)});
            herm_err = std::max(herm_err, std::abs(a - std::conj(b)));
            const Scalar avg = Scalar{0.5} * (a + std::conj(b));
            f_mat.At({p, q}) = avg;
            f_mat.At({q, p}) = std::conj(avg);
          }
        }
        ArrayRequire(herm_err <= 1e-8 * std::max(1.0, max_abs),
                     ArrayErrorCode::kNumeric);
      }
      if (context.Size() > 1) {
        context.Broadcast(f_full.Span(), 0);
      }
    }
    const double e_nuc = SCFClassicalEnergy(mol, hf.HamiltonianModel());
    auto h_closed =
        AllocateSolverBuffer<Scalar>(allocator, n_closed * n_closed);
    if (n_closed > 0) {
      MCSCFMixedOneBodyInto<true>(
          reference.Hcore(),
          AO2MOSelection<Scalar>{
              reference.Frame(), {reference.Identity(), 1}, c_mo, closed_cols},
          NDArray<Scalar, 2>(h_closed.Span(), {n_closed, n_closed}), allocator);
    }
    Scalar ec(e_nuc, 0.0);
    for (std::size_t i = 0; i < n_closed; ++i) {
      const auto col = closed_cols[i];
      ec += T{0.5} * (h_closed.Span()[i * n_closed + i] +
                      f_full.Span()[col * n_mo + col]);
    }
    res.e_closed = std::real(ec);

    const auto corr_cols = partition.Correlated();
    for (std::size_t p = 0; p < n_corr; ++p) {
      for (std::size_t q = 0; q < n_corr; ++q) {
        res.f_core.Span()[p * n_corr + q] =
            f_full.Span()[corr_cols[p] * n_mo + corr_cols[q]];
      }
    }
    std::ranges::copy(res.f_core.Span(), res.fock.Span().begin());
    res.RefreshOneBodyBlocks(allocator);

    // 2. Transform 2c spinor chemists' (pq|rs) blocks using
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

    for (auto d0 : doms) {
      for (auto d1 : doms) {
        for (auto d2 : doms) {
          for (auto d3 : doms) {
            if (!ICBlockRequired(demand, d0, d1, d2, d3)) {
              continue;
            }
            const auto idx = Block2Index(d0, d1, d2, d3);
            const auto sz = res.DomainExtent(d0) * res.DomainExtent(d1) *
                            res.DomainExtent(d2) * res.DomainExtent(d3);
            res.eri_blocks[idx] = AllocateSolverBuffer<Scalar>(allocator, sz);
            res.has_eri[idx] = true;
          }
        }
      }
    }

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
    if (context.Size() > 1) {
      for (std::size_t idx = 0; idx < 81; ++idx) {
        if (res.has_eri[idx] && res.eri_blocks[idx].Size() > 0) {
          context.Broadcast(res.eri_blocks[idx].Span(), 0);
        }
      }
    }
    return res;
  }

  template <class HF, std::size_t targets>
  static ICMOIntegrals FromMCSCF(ExecutionContext& context, const HF& hf,
                                 const MCSCFResult<targets, T>& mcscf,
                                 const ICOrbitalPartition& partition,
                                 ICIntegralDemand demand, Allocator allocator,
                                 GtoBackend backend) {
    const auto* trial = mcscf.frame ? &*mcscf.frame : nullptr;
    if constexpr (kSpinor) {
      return FromMolecularSpinor2CHF(context, hf, mcscf.reference, partition,
                                     demand, allocator, trial, backend);
    } else {
      return FromMolecularSpatialHF(context, hf, mcscf.reference, partition,
                                    demand, allocator, trial, backend);
    }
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
  ints.UpdateFock(rdm1, allocator);
  if (semicanonicalize) {
    auto transform = ints.Semicanonicalize(allocator);
    if (external_rotation) {
      *external_rotation = std::move(transform.u_e);
    }
    eps_i = std::move(transform.eps_i);
    eps_e = std::move(transform.eps_e);
    if (context && context->Size() > 1) {
      ints.BroadcastFromRoot(*context, allocator);
      if (external_rotation) {
        context->Broadcast(external_rotation->Span(), 0);
      }
      if (eps_i.Size() > 0) {
        context->Broadcast(eps_i.Span(), 0);
      }
      if (eps_e.Size() > 0) {
        context->Broadcast(eps_e.Span(), 0);
      }
    }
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
