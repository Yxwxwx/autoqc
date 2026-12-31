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
#include "ci/integrals.hpp"
#include "ci/orbital_frame.hpp"
#include "ci/space.hpp"
#include "ic/spaces.hpp"
#include "mcscf/reference.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/mole.hpp"
#include "scf/dirac.hpp"
#include "scf/iteration.hpp"
#include "scf/rkb.hpp"
#include "scf/symmetry_state.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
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

constexpr bool ICBlockRequired(ICIntegralDemand demand, MROrbitalDomain d0,
                               MROrbitalDomain d1, MROrbitalDomain d2,
                               MROrbitalDomain d3) {
  const std::size_t n_ext = as<std::size_t>(d0 == MROrbitalDomain::kExternal) +
                            as<std::size_t>(d1 == MROrbitalDomain::kExternal) +
                            as<std::size_t>(d2 == MROrbitalDomain::kExternal) +
                            as<std::size_t>(d3 == MROrbitalDomain::kExternal);
  const std::size_t n_act = as<std::size_t>(d0 == MROrbitalDomain::kActive) +
                            as<std::size_t>(d1 == MROrbitalDomain::kActive) +
                            as<std::size_t>(d2 == MROrbitalDomain::kActive) +
                            as<std::size_t>(d3 == MROrbitalDomain::kActive);
  if (demand == ICIntegralDemand::kActiveOnly) {
    return n_act == 4;
  }
  return demand <= ICIntegralDemand::kMRCISDFull &&
         n_ext <= ICExternalDegree(demand);
}

struct ICIntegralBlock {
  std::uint8_t index;
  MROrbitalDomain p, q, r, s;
};

// The tiled transform consumes all kets of one bra consecutively.
constexpr std::span<const ICIntegralBlock> ICRequiredBlocks(
    ICIntegralDemand demand) {
  struct Schedule {
    std::array<ICIntegralBlock, 81> blocks{};
    std::size_t size = 0;
  };
  static constexpr auto kSchedules = [] {
    std::array<Schedule, std::to_underlying(ICIntegralDemand::kMRCISDFull) + 1>
        result{};
    constexpr std::array domains{MROrbitalDomain::kInactive,
                                 MROrbitalDomain::kActive,
                                 MROrbitalDomain::kExternal};
    for (auto i = 0UZ; i < result.size(); ++i) {
      auto& schedule = result[i];
      for (auto id = 0UZ; id < schedule.blocks.size(); ++id) {
        const auto p = domains[id / 27], q = domains[id / 9 % 3],
                   r = domains[id / 3 % 3], s = domains[id % 3];
        if (ICBlockRequired(as<ICIntegralDemand>(i), p, q, r, s)) {
          schedule.blocks[schedule.size++] = {as<std::uint8_t>(id), p, q, r, s};
        }
      }
    }
    return result;
  }();
  ArrayRequire(demand <= ICIntegralDemand::kMRCISDFull,
               ArrayErrorCode::kLayout);
  const auto& schedule = kSchedules[std::to_underlying(demand)];
  return {schedule.blocks.data(), schedule.size};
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

  static constexpr std::size_t PeakBytes(std::size_t rank, bool rkb) {
    return ArraySizeAdd(
        rank, ArrayMultiply(rkb ? rank / 2 : rank, sizeof(std::size_t)));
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
    (void)ICPlanIntegrals<T>(dims, demand);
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

    res.ForRequiredBlocks([&](auto idx, auto d0, auto d1, auto d2, auto d3) {
      const auto n0 = res.DomainExtent(d0), o0 = res.DomainOffset(d0);
      const auto n1 = res.DomainExtent(d1), o1 = res.DomainOffset(d1);
      const auto n2 = res.DomainExtent(d2), o2 = res.DomainOffset(d2);
      const auto n3 = res.DomainExtent(d3), o3 = res.DomainOffset(d3);
      const auto sz = ArrayProduct(std::array{n0, n1, n2, n3});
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
    });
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
    for (const auto& [idx, p, q, r, s] : ICRequiredBlocks(demand)) {
      use(as<std::size_t>(idx), p, q, r, s);
    }
  }

  std::size_t AllocateERIBlocks(ExecutionContext& context, Allocator allocator,
                                bool fitted) {
    const auto plan = ICPlanIntegrals<T>(dims, demand);
    context.Validate([&] {
      ArrayRequire(plan.Bytes() <= context.MemoryLimit(),
                   ArrayErrorCode::kWorkspace);
      ForRequiredBlocks([&](auto id, auto p, auto q, auto r, auto s) {
        const auto size =
            ArrayProduct(std::array{DomainExtent(p), DomainExtent(q),
                                    DomainExtent(r), DomainExtent(s)});
        // The first fitted slab overwrites each canonical block. CompleteBlocks
        // then writes its symmetry orbit, including on empty ranks.
        eri_blocks[id] =
            fitted
                ? context.AllocateBuffer<T, BufferInitialization::kOverwrite>(
                      allocator, size)
                : context.AllocateBuffer<T>(allocator, size);
        has_eri[id] = true;
      });
    });
    return plan.Bytes();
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
    const auto execution = EinsumPolicyFor(policy);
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
                  context.AllocateBuffer<T, BufferInitialization::kOverwrite>(
                      work, plan.WorkspaceElements());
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
    if (!symmetric_blocks) {
      return;
    }
    CollectivePhase(context, [&] {
      // Spinor exchanges within bra/ket have odd parity. Exchanging
      // the two pairs conjugates the integral.
      ForRequiredBlocks([&](auto id, auto p, auto q, auto r, auto s) {
        auto& block = eri_blocks[id];
        if (!has_eri[id] || !block.Size() || Canonical(p, q, r, s)) {
          return;
        }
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

  void SpatialBlocks(ExecutionContext& context,
                     const SCFResult<double>& reference,
                     NDArray<const double, 2> c_mo,
                     const ICOrbitalPartition& partition, Allocator allocator,
                     GtoBackend backend, std::size_t resident_bytes,
                     double scale)
    requires(!kSpinor)
  {
    const auto& molecule = reference.Molecule();
    const auto mol = molecule.View();
    const auto frame = reference.Frame();
    const auto n_ao = frame.dimension;
    const auto corr_cols = partition.Correlated();
    // Group the two compact domains. With canonical (p q|r s), either
    // neither pair is EE, only the right one is EE, or both are EE.
    const auto policy = context.Policy();
    const EinsumExecutionPolicy execution{policy.max_threads,
                                          EinsumThreading::kAuto, policy.blas};
    const auto pairs = PairCount(n_ao, PairKind::kSymmetric);
    BudgetAllocator budget(allocator, context.MemoryLimit() - resident_bytes);
    const auto work = budget.GetAllocator();
    using Columns = std::span<const std::size_t>;
    const auto select = [&](Columns columns) {
      return AO2MOSelection<double>{
          frame, {reference.Identity(), 1}, c_mo, columns};
    };
    bool packed = false;
    if (context.AgreePrepared([&] {
          return pairs &&
                 (backend == GtoBackend::kLibcint ||
                  backend == GtoBackend::kMd) &&
                 pairs <= budget.AvailableBytes() / sizeof(double) / pairs;
        })) {
      try {
        const auto ao = MCSCFPrepareSphericalCoulomb(molecule, backend, pairs,
                                                     budget, context, true);
        const auto source = AO2MORealPackedWorkspace::Source::Trusted(
            NDArray<const double, 1>(ao.Span(), {ao.Size()}),
            {frame, frame, frame, frame}, {frame.identity, 1});
        const auto rank = as<std::size_t>(context.Rank());
        const auto ranks = as<std::size_t>(context.Size());
        context.Validate([&] {
          constexpr auto ext = MROrbitalDomain::kExternal;
          const auto degree = ICExternalDegree(demand);
          const auto all = degree ? corr_cols : partition.Active();
          const auto external = degree ? partition.External() : all.first(0);
          const auto inner = all.first(all.size() - external.size());
          const auto transform = [&](Columns a, Columns b, Columns c,
                                     Columns d) {
            if (a.empty() || b.empty() || c.empty() || d.empty()) {
              return;
            }
            const auto begin = PartitionOffset(a.size(), ranks, rank),
                       end = PartitionOffset(a.size(), ranks, rank + 1);
            if (begin == end) {
              return;
            }
            const auto request =
                GeneralAO2MO(select(a.subspan(begin, end - begin)), select(b),
                             select(c), select(d));
            const auto shape = request.Shape();
            const auto count = ArrayProduct(shape);
            const auto eeee = !external.empty() && a.data() == external.data();
            const auto ee_ket =
                !external.empty() && c.data() == external.data();
            auto data = AllocateSolverBuffer<double>(work, eeee ? 0 : count);
            const NDArray<double, 4> out(
                eeee ? eri_blocks[Block2Index(ext, ext, ext, ext)]
                           .Span()
                           .subspan(begin * (count / (end - begin)), count)
                     : data.Span(),
                shape);
            AO2MORealPackedWorkspace prepared(
                source, request, work, budget.AvailableBytes(), 64, execution);
            prepared.ExecuteInto(source, out);
            if (eeee) {
              if (scale != 1.) {
                for (auto& v : out.Storage()) {
                  v *= scale;
                }
              }
              return;
            }
            ForRequiredBlocks([&](auto id, auto p, auto q, auto r, auto s) {
              if (!Canonical(p, q, r, s) || p == ext ||
                  !eri_blocks[id].Size() || (r == ext) != ee_ket) {
                return;
              }
              const auto offset = [&](auto dom, Columns set) {
                return DomainOffset(dom) -
                       as<std::size_t>(set.data() - corr_cols.data());
              };
              const auto start = offset(p, a), lo = std::max(begin, start),
                         hi = std::min(end, start + DomainExtent(p));
              if (hi <= lo) {
                return;
              }
              auto view = out.AsConst().SliceAxis(
                  0, NDArraySlice::Range(lo - begin, hi - begin));
              const auto slice = [&](auto axis, auto dom, Columns set) {
                const auto first = offset(dom, set);
                view = view.SliceAxis(
                    axis,
                    NDArraySlice::Range(first, first + DomainExtent(dom)));
              };
              slice(1, q, b);
              slice(2, r, c);
              slice(3, s, d);
              const NDArray<double, 4> block(
                  eri_blocks[id].Span(), {DomainExtent(p), DomainExtent(q),
                                          DomainExtent(r), DomainExtent(s)});
              ArrayCopyWithThreads(
                  view,
                  block.SliceAxis(0,
                                  NDArraySlice::Range(lo - start, hi - start)),
                  scale, 0., ThreadingFor(policy).outer_threads);
            });
          };
          transform(inner, all, inner, all);
          transform(inner, degree == 2 ? inner : all, external, external);
          if (degree == 4) {
            transform(external, external, external, external);
          }
        });
        packed = true;
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
      }
    }
    if (!packed) {
      // Stream AO quartets on the publishing rank if s4 or its transform
      // does not fit. ForRequiredBlocks visits all kets of one bra together.
      context.Validate([&] {
        if (context.Rank() != 0) {
          return;
        }
        GtoRequest req(backend, GtoOperator::kCoulomb,
                       AoRepresentation::kSpherical);
        req.memory_mode = GtoMemoryMode::kAllowExternal;
        const GtoPlan plan(req, mol, GtoSymmetry::kS1, work,
                           budget.AvailableBytes());
        const auto sel = [&](auto d) {
          return select(corr_cols.subspan(DomainOffset(d), DomainExtent(d)));
        };
        Buffer<double> buffer;
        auto last = eri_blocks.size();
        ForRequiredBlocks([&](auto id, auto p, auto q, auto r, auto s) {
          if (!Canonical(p, q, r, s) || !eri_blocks[id].Size()) {
            return;
          }
          const auto nq = DomainExtent(q),
                     rows = ArrayMultiply(DomainExtent(p), nq);
          const auto bra = Block1Index(p, q);
          if (last != bra) {
            buffer = {};
            buffer =
                AllocateSolverBuffer<double>(work, ArrayMultiply(rows, pairs));
            using Half = AO2MOGtoHalfWorkspace<double, 1>;
            const std::array left{sel(p)}, right{sel(q)};
            const auto limit = budget.AvailableBytes();
            const auto bytes = Half::ExternalPayloadBytes(plan);
            ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
            auto external =
                molecule.ResourceOwner()->ReserveExternalBytes(bytes);
            auto columns = 32UZ;
            while (columns > 1 &&
                   Half::Query(plan, mol, left, right, columns).Bytes() >
                       limit - bytes) {
              columns /= 2;
            }
            Half half(plan, mol, left, right, work, limit, columns, 64,
                      execution);
            half.ReadInto(0, NDArray<double, 2>(buffer.Span(), {rows, pairs}));
            last = bra;
          }
          const NDArray<const double, 2> half(buffer.Span(), {rows, pairs});
          const NDArray<double, 3> out(
              eri_blocks[id].Span(), {rows, DomainExtent(r), DomainExtent(s)});
          using Ket = AO2MOPairWorkspace<double, 1>;
          const auto tile = std::min(n_ao, 32UZ),
                     limit = budget.AvailableBytes();
          auto batch = std::min(rows, 16UZ);
          while (batch > 1 &&
                 Ket::Query(sel(r), sel(s), tile, batch).Bytes() > limit) {
            batch /= 2;
          }
          Ket ket(sel(r), sel(s), work, limit, tile, batch);
          ket.Execute(
              rows,
              [&](auto row, auto k, auto l, NDArray<double, 2> panel) {
                for (auto i = 0UZ; i < panel.shape()[0]; ++i) {
                  for (auto j = 0UZ; j < panel.shape()[1]; ++j) {
                    const auto [a, b] = std::minmax({k + i, l + j});
                    panel.At({i, j}) =
                        half.At({row, PairIndex(b, a, PairKind::kSymmetric)});
                  }
                }
              },
              [&](auto row, auto k, auto l, NDArray<const double, 2> values) {
                for (auto i = 0UZ; i < values.shape()[0]; ++i) {
                  for (auto j = 0UZ; j < values.shape()[1]; ++j) {
                    out.At({row, k + i, l + j}) = scale * values.At({i, j});
                  }
                }
              },
              execution);
        });
      });
    }
    symmetric_blocks = true;
    CompleteBlocks(&context, [&](auto, std::span<double> values) {
      if (packed) {
        context.Sum(values);
      } else {
        context.Broadcast(values, 0);
      }
    });
  }

  void SpinorBlocks(ExecutionContext& context, const SCFResult<T>& reference,
                    NDArray<const T, 2> c_mo,
                    const ICOrbitalPartition& partition, Allocator allocator,
                    GtoBackend backend, std::size_t bytes, double scale)
    requires kSpinor
  {
    using Scalar = std::complex<double>;
    const auto& molecule = reference.Molecule();
    const auto mol = molecule.View();
    const auto scalar_frame = MakeAOFrame(mol, AoRepresentation::kSpherical);
    const auto n_scalar = scalar_frame.dimension;
    const auto n_mo = c_mo.shape()[1];
    const auto pairs = PairCount(n_scalar, PairKind::kSymmetric);
    BudgetAllocator budget(allocator, context.MemoryLimit() - bytes);
    const auto ao = MCSCFPrepareSphericalCoulomb(molecule, backend, pairs,
                                                 budget, context, true);
    const NDArray<const double, 2> source(ao.Span(), {pairs, pairs});
    const auto workers =
        as<std::size_t>(ThreadingFor(context.Policy()).outer_threads);
    const auto ranks = as<std::size_t>(context.Size()),
               rank = as<std::size_t>(context.Rank());
    context.Validate([&] {
      const auto work = budget.GetAllocator();
      const auto ao_dim = reference.Frame().dimension;
      auto converted =
          AllocateSolverBuffer<Scalar>(work, ArrayMultiply(ao_dim, n_mo));
      const NDArray<Scalar, 2> sph(converted.Span(), {ao_dim, n_mo});
      GtoSpinorTransform(mol, work).ApplyInto(c_mo, sph);
      using D = MROrbitalDomain;
      using Columns = std::span<const std::size_t>;
      const auto corr = partition.Correlated();
      const auto degree = ICExternalDegree(demand);
      const auto all = degree ? corr : partition.Active();
      const auto external = degree ? partition.External() : all.first(0);
      const auto inner = all.first(all.size() - external.size());
      const auto start = [&](auto span) {
        return as<std::size_t>(span.data() - corr.data());
      };
      const auto domain = [&](auto col) {
        return col < partition.n_inactive         ? D::kInactive
               : col < DomainOffset(D::kExternal) ? D::kActive
                                                  : D::kExternal;
      };
      // Each rank owns a strip of p. Temporarily use the swapped
      // destination block for exchange, so emitting rows is race-free.
      const auto transform = [&](Columns a, Columns b, Columns x, Columns y) {
        if (a.empty() || b.empty() || x.empty() || y.empty()) {
          return;
        }
        const auto begin = PartitionOffset(a.size(), ranks, rank),
                   end = PartitionOffset(a.size(), ranks, rank + 1);
        auto width = end - begin, lanes = workers;
        for (auto first = begin; first < end;) {
          width = std::min(width, end - first);
          const auto mk = [&](auto offset) {
            const auto coeff = sph.AsConst().SliceAxis(
                0, NDArraySlice::Range(offset, offset + n_scalar));
            const auto sel = [&](auto cols) {
              return AO2MOSelection<Scalar>{
                  scalar_frame, {reference.Identity(), 1}, coeff, cols};
            };
            return GeneralAO2MO(sel(a.subspan(first, width)), sel(x), sel(b),
                                sel(y));
          };
          const auto alpha = mk(0UZ), beta = mk(n_scalar);
          if (AO2MOSpinorWorkspace::CoulombRowsBytes(
                  scalar_frame, alpha, beta, lanes) > budget.AvailableBytes()) {
            if (width > 1) {
              width = (width + 1) / 2;
            } else {
              ArrayRequire(lanes > 1, ArrayErrorCode::kWorkspace);
              lanes = (lanes + 1) / 2;
            }
            continue;
          }
          auto rows = AllocateSolverBuffer<Scalar>(
              work, ArrayProduct(std::array{lanes, b.size(), y.size()}));
          AO2MOSpinorWorkspace plan(scalar_frame, alpha, beta, work,
                                    budget.AvailableBytes(), AO2MOPacking::kS4,
                                    lanes);
          plan.CoulombRowsInto(
              source, rows.Span(), false, context,
              [&](auto row, bool, auto values) {
                const auto u = start(a) + first + row / x.size(),
                           v = start(x) + row % x.size();
                const auto p = domain(u), r = domain(v);
                const auto i = u - DomainOffset(p), k = v - DomainOffset(r);
                constexpr std::array domains{D::kInactive, D::kActive,
                                             D::kExternal};
                for (auto q : domains) {
                  const auto nq = DomainExtent(q);
                  if (q < p || !nq || DomainOffset(q) < start(b) ||
                      DomainOffset(q) >= start(b) + b.size()) {
                    continue;
                  }
                  const auto j0 = DomainOffset(q) - start(b);
                  for (auto s : domains) {
                    const auto ns = DomainExtent(s);
                    if (!ns || DomainOffset(s) < start(y) ||
                        DomainOffset(s) >= start(y) + y.size() ||
                        !Canonical(p, q, std::min(r, s), std::max(r, s))) {
                      continue;
                    }
                    const auto l0 = DomainOffset(s) - start(y);
                    auto out = eri_blocks[Block2Index(p, q, r, s)].Span();
                    const auto nr = DomainExtent(r);
                    for (auto j = 0UZ; j < nq; ++j) {
                      std::copy_n(values.data() + (j0 + j) * y.size() + l0, ns,
                                  out.data() + ((i * nq + j) * nr + k) * ns);
                    }
                  }
                }
              });
          first += width;
        }
      };
      if (degree >= 3) {
        transform(inner, all, all, all);
      } else {
        transform(inner, all, inner, all);
        transform(inner, all, external, inner);
        transform(inner, inner, external, external);
      }
      if (degree == 4) {
        transform(external, external, external, external);
      }
      ForRequiredBlocks([&](auto id, auto p, auto q, auto r, auto s) {
        if (!Canonical(p, q, r, s) || !eri_blocks[id].Size()) {
          return;
        }
        const auto nr = DomainExtent(r), ns = DomainExtent(s);
        auto block = eri_blocks[id].Span();
        auto exchanged = eri_blocks[Block2Index(p, q, s, r)].Span();
        context.ForEach(block.size() / (nr * ns), [&](auto ij, WorkerContext) {
          auto* target = block.data() + ij * nr * ns;
          const auto* other = exchanged.data() + ij * nr * ns;
          for (auto k = 0UZ; k < nr; ++k) {
            if (r == s) {
              target[k * ns + k] = {};
            }
            for (auto l = 0UZ; l < (r == s ? k : ns); ++l) {
              const auto value =
                  scale * (target[k * ns + l] - other[l * nr + k]);
              target[k * ns + l] = value;
              if (r == s) {
                target[l * ns + k] = -value;
              }
            }
          }
        });
      });
    });
    symmetric_blocks = true;
    CompleteBlocks(
        &context, [&](auto, std::span<Scalar> values) { context.Sum(values); });
  }

  template <class HF>
  static ICMOIntegrals PrepareMolecular(ExecutionContext& context, const HF& hf,
                                        const SCFResult<T>& reference,
                                        NDArray<const T, 2> c_mo,
                                        const ICOrbitalPartition& partition,
                                        ICIntegralDemand demand,
                                        Allocator allocator, GtoBackend backend,
                                        const CITrialOrbitals<T>* trial) {
    const auto mol = reference.Molecule().View();
    const auto frame = reference.Frame();
    const auto n = frame.dimension, m = partition.Dims().Total();
    std::span<const std::size_t> closed;
    const auto select = [&](std::span<const std::size_t> columns) {
      return AO2MOSelection<T>{frame, {reference.Identity(), 1}, c_mo, columns};
    };
    ICMOIntegrals res;
    res.dims = partition.Dims();
    res.demand = demand;
    bool fold_closed = false;
    context.Validate([&] {
      ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
      ArrayRequire(partition.mo_order.Size() == res.dims.TotalOrbitals(),
                   ArrayErrorCode::kLayout);
      if constexpr (!kSpinor) {
        ArrayRequire(frame == MakeAOFrame(mol, AoRepresentation::kSpherical) &&
                         partition.TotalMO() == reference.Report().rank,
                     ArrayErrorCode::kLayout);
      }
      ValidateCIColumns(partition.mo_order.Span(), {}, reference.Report().rank);
      closed = partition.mo_order.Span().first(partition.n_frozen +
                                               partition.n_inactive);
      res.symmetry = ICSymmetryFromPointGroupState(
          reference.PointGroupState(), partition.Correlated(), allocator);
      res.f_core = AllocateSolverBuffer<T>(allocator, ArrayMultiply(m, m));
      if constexpr (requires { hf.Frame(); hf.Identity(); } &&
                    (requires { hf.HamiltonianModel().CoulombScale(); } ||
                     requires { HF::Model::kDiracOptions; })) {
        fold_closed = !partition.n_frozen && ICExternalDegree(demand) >= 2;
        if (fold_closed) {
          ArrayRequire(frame == hf.Frame() &&
                           (reference.Channels() == 1 ||
                            (!kSpinor && reference.Channels() == 2)) &&
                           reference.Identity() == hf.Identity(),
                       ArrayErrorCode::kLayout);
        }
      }
    });
    const NDArray<T, 2> core(res.f_core.Span(), {m, m});
    const auto classical = [&] {
      if constexpr (requires { hf.HamiltonianModel(); }) {
        return SCFClassicalEnergy(mol, hf.HamiltonianModel());
      } else {
        return SCFClassicalEnergy(mol);
      }
    };
    if (fold_closed) {
      context.Validate([&] {
        if (context.Rank() == 0) {
          MCSCFMixedOneBodyInto<true>(reference.Hcore(),
                                      select(partition.Correlated()), core,
                                      allocator);
          res.e_closed = classical();
        }
      });
    } else if constexpr (!kSpinor) {
      // A frozen orbital lies outside the MO blocks; its response must
      // enter both the scalar energy and the inactive Fock matrix.
      const auto rank = reference.Report().rank;
      Buffer<T> values;
      context.Validate([&] {
        values = AllocateSolverBuffer<T>(allocator, ArrayMultiply(rank, rank));
      });
      const NDArray<T, 2> f(values.Span(), {rank, rank});
      MCSCFFockInto(hf, reference, trial, closed, {},
                    NDArray<const T, 2>(std::span<const T>{}, {0, 0}), f,
                    context, context.MemoryLimit());
      context.Validate([&] {
        if (context.Rank() != 0) {
          return;
        }
        res.e_closed = classical();
        if (!closed.empty()) {
          const auto size = closed.size();
          auto bare =
              AllocateSolverBuffer<T>(allocator, ArrayMultiply(size, size));
          const NDArray<T, 2> h(bare.Span(), {size, size});
          MCSCFMixedOneBodyInto<true>(reference.Hcore(), select(closed), h,
                                      allocator);
          for (auto i = 0UZ; i < size; ++i) {
            res.e_closed += h.At({i, i}) + f.At({closed[i], closed[i]});
          }
        }
        const auto corr = partition.Correlated();
        for (auto i = 0UZ; i < m; ++i) {
          for (auto j = 0UZ; j < m; ++j) {
            core.At({i, j}) = f.At({corr[i], corr[j]});
          }
        }
      });
    } else {
      Buffer<T> density, potential;
      context.Validate([&] {
        density = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, n));
        potential = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, n));
        std::ranges::fill(density.Span(), T{});
        std::ranges::fill(potential.Span(), T{});
        if (context.Rank() == 0 && !closed.empty()) {
          auto columns = AllocateSolverBuffer<T>(
              allocator, ArrayMultiply(n, closed.size()));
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
        density = {};
        MCSCFMixedOneBodyInto<true>(f.AsConst(), select(partition.Correlated()),
                                    core, allocator);
      });
    }
    const auto resident_bytes =
        res.AllocateERIBlocks(context, allocator, mol.coulomb != nullptr);
    const auto scale = ICMolecularCoulombScale(hf);
    if (mol.coulomb) {
      res.FittedBlocks(context, reference, c_mo, partition, allocator,
                       resident_bytes, scale);
    } else if constexpr (!kSpinor) {
      res.SpatialBlocks(context, reference, c_mo, partition, allocator, backend,
                        resident_bytes, scale);
    } else if constexpr (std::same_as<typename HF::Model::Representation,
                                      Spinor2C>) {
      res.SpinorBlocks(context, reference, c_mo, partition, allocator, backend,
                       resident_bytes, scale);
    } else {
      throw ArrayError(ArrayErrorCode::kBackend);
    }

    context.Validate([&] {
      if (context.Rank() != 0) {
        return;
      }
      // If all inactive orbitals are present, trace the same transformed
      // integrals as the post-CAS Hamiltonian, with no additional AO J/K.
      if (fold_closed && !closed.empty()) {
        constexpr auto i = MROrbitalDomain::kInactive;
        constexpr std::array domains{i, MROrbitalDomain::kActive,
                                     MROrbitalDomain::kExternal};
        for (auto p : domains) {
          for (auto q : domains) {
            const auto j =
                kSpinor ? res.ERIBlock(p, i, q, i) : res.ERIBlock(p, q, i, i);
            const auto k = kSpinor ? j : res.ERIBlock(p, i, i, q);
            for (auto a = 0UZ; a < res.DomainExtent(p); ++a) {
              for (auto b = 0UZ; b < res.DomainExtent(q); ++b) {
                auto& value =
                    core.At({res.DomainOffset(p) + a, res.DomainOffset(q) + b});
                const auto bare = value;
                for (auto c = 0UZ; c < closed.size(); ++c) {
                  if constexpr (kSpinor) {
                    value += j.At({a, c, b, c});
                  } else {
                    value += 2 * j.At({a, b, c, c}) - k.At({a, c, c, b});
                  }
                }
                if (p == i && q == i && a == b) {
                  res.e_closed += (kSpinor ? .5 : 1.) * std::real(bare + value);
                }
              }
            }
          }
        }
      }
      ArrayRequire(std::isfinite(res.e_closed), ArrayErrorCode::kNumeric);
      if constexpr (!kSpinor) {
        CIProjectNativeMatrix(core);
      } else {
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
      }
    });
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
    return res;
  }

 public:
  // Construct from a molecular spatial RHF/ROHF reference & orbital
  // partition. Only the full MRCISD demand materializes EEEE.
  template <class HF>
    requires(!kSpinor && std::same_as<typename HF::Scalar, double>)
  static ICMOIntegrals FromMolecularSpatialHF(
      ExecutionContext& context, const HF& hf,
      const SCFResult<double>& reference, const ICOrbitalPartition& partition,
      ICIntegralDemand demand, Allocator allocator,
      const CITrialOrbitals<double>* trial = nullptr,
      GtoBackend backend = GtoBackend::kLibcint) {
    const auto c_mo =
        (trial ? trial->Coefficients(reference) : reference.Coefficients())
            .SliceAxis(1, NDArraySlice::Range(0, reference.Report().rank));
    return PrepareMolecular(context, hf, reference, c_mo, partition, demand,
                            allocator, backend, trial);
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
    const auto& molecule = reference.Molecule();
    const auto mol = molecule.View();
    const auto scalar_frame = MakeAOFrame(mol, AoRepresentation::kSpherical);
    const auto n_scalar = scalar_frame.dimension;
    const auto n_mo = reference.Report().rank;
    ArrayRequire(partition.TotalMO() == n_mo &&
                     reference.Frame().dimension == ArrayMultiply(2, n_scalar),
                 ArrayErrorCode::kLayout);

    const auto c_mo =
        (trial ? trial->Coefficients(reference) : reference.Coefficients())
            .SliceAxis(1, NDArraySlice::Range(0, n_mo));
    return PrepareMolecular(context, hf, reference, c_mo, partition, demand,
                            allocator, backend, trial);
  }

  template <class HF, std::size_t targets>
  static ICMOIntegrals FromMCSCF(ExecutionContext& context, const HF& hf,
                                 const MCSCFResult<targets, T>& mcscf,
                                 const ICOrbitalPartition& partition,
                                 ICIntegralDemand demand, Allocator allocator,
                                 GtoBackend backend) {
    context.Validate([&] {
      const auto& mol = mcscf.reference.Molecule();
      const auto owner = mol.ResourceOwner();
      const auto available =
          owner ? owner->AvailableBytes() : mol.MaxMemoryBytes();
      ArrayRequire(ICPlanIntegrals<T>(partition.Dims(), demand).Bytes() <=
                       std::min(context.MemoryLimit(), available),
                   ArrayErrorCode::kWorkspace);
    });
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
          return PrepareMolecular(context, hf, ref, mcscf.Coefficients(),
                                  partition, demand, allocator, backend,
                                  nullptr);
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
