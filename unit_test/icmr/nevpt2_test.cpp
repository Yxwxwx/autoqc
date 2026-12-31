#include "nevpt2/nevpt2.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "ci/dmrg.hpp"
#include "ci/dmrg_response.hpp"
#include "ci/integrals.hpp"
#include "ci/rdm.hpp"
#include "ci/rdm_layout.hpp"
#include "ci/space.hpp"
#include "df.hpp"
#include "hamiltonian.hpp"
#include "ic/driver.hpp"
#include "ic/effective.hpp"
#include "ic/integrals.hpp"
#include "ic/iteration.hpp"
#include "ic/mps_integrals.hpp"
#include "ic/nevpt2_kernels.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "icmr/l0_method_oracle.hpp"
#include "icmr/l0_oracle.hpp"
#include "mcscf/mcscf.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "mrci/external_integrals.hpp"
#include "nevpt2/mps_response.hpp"
#include "nevpt2/plan.hpp"
#include "orbitals/prepared.hpp"
#include "scf/dhf.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "scf/symmetry.hpp"  // IWYU pragma: keep (method binding traits)
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/double_group.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "wavefunction.hpp"
#include "wick/multireference.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include "ic/dmrg_reference.hpp"
#endif

namespace autoqc {

static bool NEVPT2TestUseMpi() {
  const char* env = std::getenv("AUTOQC_ICMR_TEST_MPI");
  return env != nullptr && env[0] == '1';
}

// ============================================================================
// Independent Full-Hilbert-Space Oracles for Full H_eff Matrices (Zero Shared
// Wick/RDM Production Code):
//   - QD-SC-NEVPT2 (ORCA/socutils row-response / row-denominator convention)
//   - MS-FIC-NEVPT2 MS-MR and SS-SR (including real shift eta)
// ============================================================================

template <LapackScalar T>
struct L0FullMatrixOracleResult {
  std::vector<T> h_eff;
  std::vector<double> energies;
};

// Apply full spinor perturbation H' projected onto a single external occupancy
// pattern (i.e. determinants having the exact inactive holes and external
// particles of `ext_mask`, leaving active occupations unrestricted).
static L0FullMatrixOracleResult<std::complex<double>>
L0SolveSpinorQDSCFullMatrixOracle(
    const L0SpinorSystem& sys,
    std::span<const std::vector<std::complex<double>>> states, bool van_vleck,
    Allocator allocator) {
  using C = std::complex<double>;
  const auto n = sys.dims.Total();
  const auto ni = sys.dims.n_inactive;
  const auto na = sys.dims.n_active;
  const auto ne = sys.dims.n_external;
  const auto nm = states.size();
  const auto dim = sys.full_space.Dim();

  const std::uint32_t i_mask = (ni > 0) ? ((1u << ni) - 1u) : 0u;
  const std::uint32_t e_mask = (ne > 0) ? (((1u << ne) - 1u) << (ni + na)) : 0u;
  const std::uint32_t ext_bits_mask = i_mask | e_mask;

  // Build H_ref [nm, nm].
  std::vector<C> h_eff(nm * nm, C{});
  std::vector<C> tmp(dim, C{});
  for (std::size_t j = 0; j < nm; ++j) {
    std::fill(tmp.begin(), tmp.end(), C{});
    sys.ApplyHamiltonianAdd(states[j], tmp, true);
    for (std::size_t i = 0; i < nm; ++i) {
      h_eff[i * nm + j] = L0DeterminantSpace::Inner(states[i], tmp);
    }
  }

  // Group all non-CAS determinants by their exact (inactive, external) bit
  // pattern (each unique non-CAS occupancy pattern is ONE native spinor SC
  // perturber!).
  std::vector<std::uint32_t> patterns;
  std::vector<std::vector<std::size_t>> pat_dets;
  for (std::size_t d = 0; d < dim; ++d) {
    const std::uint32_t pat = sys.full_space.dets[d] & ext_bits_mask;
    if (pat == i_mask) {
      continue;  // CAS reference sector
    }
    auto it = std::ranges::find(patterns, pat);
    if (it == patterns.end()) {
      patterns.push_back(pat);
      pat_dets.push_back({d});
    } else {
      pat_dets[as<std::size_t>(it - patterns.begin())].push_back(d);
    }
  }

  // Row-response / row-denominator Bloch matrix:
  //   For each row I, semicanonicalize I/E with state I's own 1-RDM, form
  //   |chi_eta^I> = P_eta^I H^I |Psi_I>, N_eta^I = <chi|chi>,
  //   Delta_eta^I = <chi|(H_D^I - E_I)|chi> / N_eta^I,
  //   W_{IJ} = -sum_eta <chi_eta^I | H^I | Psi_J> / Delta_eta^I.
  for (std::size_t row = 0; row < nm; ++row) {
    // Compute state-specific active 1-RDM directly in determinant space.
    std::vector<C> rdm1(na * na, C{});
    for (std::size_t u = 0; u < na; ++u) {
      for (std::size_t v = 0; v < na; ++v) {
        std::fill(tmp.begin(), tmp.end(), C{});
        const std::array c{ni + u}, a{ni + v};
        sys.full_space.ApplyStringAdd(states[row], tmp, c, a, C{1});
        rdm1[u * na + v] = L0DeterminantSpace::Inner(states[row], tmp);
      }
    }
    // Semicanonicalize I and E via ICMOIntegrals::Semicanonicalize on a clone
    // (pure orbital rotation, then apply exact rotated H^I & H_D^I in det
    // space!).
    auto ints_row = ICMOIntegrals<C>::FromExplicitMO(
        sys.dims, sys.e_nuc, NDArray<const C, 2>(sys.h1, {n, n}),
        NDArray<const C, 4>(sys.v_phys, {n, n, n, n}),
        ICIntegralDemand::kMRCISDFull, allocator);
    Buffer<double> eps_i, eps_e;
    ICPrepareFockAndOrbitals(ints_row, NDArray<const C, 2>(rdm1, {na, na}),
                             true, allocator, eps_i, eps_e, nullptr);
    // Reconstruct full rotated h1_row, v_row, fock_row directly from ints_row.
    L0SpinorSystem sys_row = sys;
    sys_row.f_core.assign(ints_row.f_core.Span().begin(),
                          ints_row.f_core.Span().end());
    const std::array doms{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                          MROrbitalDomain::kExternal};
    for (auto d0 : doms) {
      for (auto d1 : doms) {
        for (auto d2 : doms) {
          for (auto d3 : doms) {
            const auto blk = ints_row.ERIBlock(d0, d1, d2, d3);
            const auto o0 = ints_row.DomainOffset(d0),
                       o1 = ints_row.DomainOffset(d1),
                       o2 = ints_row.DomainOffset(d2),
                       o3 = ints_row.DomainOffset(d3);
            for (std::size_t p = 0; p < blk.shape()[0]; ++p) {
              for (std::size_t q = 0; q < blk.shape()[1]; ++q) {
                for (std::size_t r = 0; r < blk.shape()[2]; ++r) {
                  for (std::size_t s = 0; s < blk.shape()[3]; ++s) {
                    sys_row
                        .v_phys[(((o0 + p) * n + (o1 + q)) * n + (o2 + r)) * n +
                                (o3 + s)] = blk.At({p, q, r, s});
                  }
                }
              }
            }
          }
        }
      }
    }
    // Recover h1_row[p,q] = f_core_row[p,q] - sum_{i in I} v_row[p,i,q,i].
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        C val = sys_row.f_core[p * n + q];
        for (std::size_t i = 0; i < ni; ++i) {
          val -= sys_row.v_phys[((p * n + i) * n + q) * n + i];
        }
        sys_row.h1[p * n + q] = val;
      }
    }
    std::vector<C> fock_row(ints_row.fock.Span().begin(),
                            ints_row.fock.Span().end());

    // Compute H^I |Psi_J> for all J in [0, nm).
    std::vector<std::vector<C>> h_psi(nm, std::vector<C>(dim, C{}));
    for (std::size_t j = 0; j < nm; ++j) {
      sys_row.ApplyHamiltonianAdd(states[j], h_psi[j], true);
    }
    const double e_row = std::real(h_eff[row * nm + row]);

    // Project onto each unique external occupancy pattern!
    std::vector<C> chi(dim, C{}), hd_chi(dim, C{});
    for (const auto& det_list : pat_dets) {
      std::fill(chi.begin(), chi.end(), C{});
      double norm_sq = 0.0;
      for (std::size_t d : det_list) {
        chi[d] = h_psi[row][d];
        norm_sq += std::norm(chi[d]);
      }
      if (norm_sq <= 1e-14) {
        continue;
      }
      std::fill(hd_chi.begin(), hd_chi.end(), C{});
      L0ApplySpinorDyallAdd(sys_row, fock_row, chi, hd_chi);
      const double denom =
          std::real(L0DeterminantSpace::Inner(chi, hd_chi)) / norm_sq - e_row;
      for (std::size_t col = 0; col < nm; ++col) {
        C c_ij{};
        for (std::size_t d : det_list) {
          c_ij += std::conj(chi[d]) * h_psi[col][d];
        }
        h_eff[row * nm + col] -= c_ij / C(denom);
      }
    }
  }

  if (van_vleck) {
    std::vector<C> vv(nm * nm, C{});
    for (std::size_t i = 0; i < nm; ++i) {
      for (std::size_t j = 0; j < nm; ++j) {
        vv[i * nm + j] =
            C{0.5} * (h_eff[i * nm + j] + std::conj(h_eff[j * nm + i]));
      }
    }
    h_eff = std::move(vv);
  }

  L0FullMatrixOracleResult<C> out;
  out.h_eff = h_eff;
  out.energies.assign(nm, 0.0);
  std::vector<C> ceigs(nm), mvecs(nm * nm), lv(nm * nm), rv(nm * nm);
  ICEffectiveOptions eo;
  eo.mode =
      van_vleck ? ICEffectiveMode::kHermitian : ICEffectiveMode::kNonHermitian;
  eo.imaginary_failure_tolerance = 1e-2;
  SolveEffectiveHamiltonianInto<C>(
      NDArray<const C, 2>(h_eff, {nm, nm}),
      NDArray<double, 1>(out.energies, {nm}), NDArray<C, 1>(ceigs, {nm}),
      NDArray<C, 2>(mvecs, {nm, nm}), NDArray<C, 2>(lv, {nm, nm}),
      NDArray<C, 2>(rv, {nm, nm}), allocator, eo);
  return out;
}

// Independent full-Hilbert-space MS-MR AND SS-SR PT2 oracle returning the full
// [nm, nm] effective Hamiltonian matrix (in the input state basis!) +
// eigenvalues.
template <LapackScalar T, class BuildSpanForState, class ApplyH, class ApplyH0>
L0FullMatrixOracleResult<T> L0SolveMSFICFullMatrixOracle(
    std::span<const std::vector<T>> states,
    BuildSpanForState&& build_span_for_state, ApplyH&& apply_h,
    ApplyH0&& apply_h0, bool msmr, double shift, Allocator allocator) {
  const auto nm = states.size();
  const auto dim = states[0].size();

  // Build H_ref [nm, nm] and H0_model [nm, nm].
  std::vector<T> h_ref(nm * nm, T{}), h0_mod(nm * nm, T{});
  std::vector<T> tmp(dim, T{});
  for (std::size_t j = 0; j < nm; ++j) {
    std::fill(tmp.begin(), tmp.end(), T{});
    apply_h(states[j], tmp);
    for (std::size_t i = 0; i < nm; ++i) {
      h_ref[i * nm + j] = L0DeterminantSpace::Inner(states[i], tmp);
    }
    std::fill(tmp.begin(), tmp.end(), T{});
    apply_h0(states[j], tmp);
    for (std::size_t i = 0; i < nm; ++i) {
      h0_mod[i * nm + j] = L0DeterminantSpace::Inner(states[i], tmp);
    }
  }

  std::vector<T> h_eff = h_ref;

  if (msmr) {
    // Joint span across all model states.
    std::vector<std::vector<T>> all_raw;
    for (std::size_t k = 0; k < nm; ++k) {
      auto sp = build_span_for_state(k);
      for (auto& v : sp) {
        all_raw.push_back(std::move(v));
      }
    }
    const auto ext = L0OrthonormalizeSpan<T>(all_raw, 1e-10, allocator);
    const auto r = ext.size();
    if (r > 0) {
      std::vector<T> b(r * nm, T{}), a0(r * r, T{});
      for (std::size_t j = 0; j < nm; ++j) {
        std::fill(tmp.begin(), tmp.end(), T{});
        apply_h(states[j], tmp);
        for (std::size_t p = 0; p < r; ++p) {
          b[p * nm + j] = L0DeterminantSpace::Inner(ext[p], tmp);
        }
      }
      for (std::size_t q = 0; q < r; ++q) {
        std::fill(tmp.begin(), tmp.end(), T{});
        apply_h0(ext[q], tmp);
        for (std::size_t p = 0; p <= q; ++p) {
          const T v = L0DeterminantSpace::Inner(ext[p], tmp);
          a0[p * r + q] = v;
          if (p != q) {
            a0[q * r + p] = ArrayConjugate(v);
          }
        }
      }
      // Diagonalize h0_mod = U diag(e0) U^H, a0 = Z diag(lam) Z^H.
      std::vector<double> e0(nm), lam(r);
      std::vector<T> u_mod(nm * nm), z_ext(r * r);
      {
        const auto ws = EighWorkspace<T>(nm);
        auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
        auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
        auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
        ArrayRequire(
            EighInto(
                NDArray<const T, 2>(h0_mod, {nm, nm}),
                NDArray<double, 1>(e0, {nm}), NDArray<T, 2>(u_mod, {nm, nm}),
                LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()}) == 0,
            ArrayErrorCode::kBackend);
      }
      {
        const auto ws = EighWorkspace<T>(r);
        auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
        auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
        auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
        ArrayRequire(
            EighInto(
                NDArray<const T, 2>(a0, {r, r}), NDArray<double, 1>(lam, {r}),
                NDArray<T, 2>(z_ext, {r, r}),
                LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()}) == 0,
            ArrayErrorCode::kBackend);
      }
      // Solve (A0 + shift I) T - T H0_mod = -B in eigenbases, rotate back!
      std::vector<T> bu(r * nm), b_rot(r * nm), y_rot(r * nm), z_y(r * nm),
          t_mat(r * nm);
      MatmulInto(NDArray<const T, 2>(b, {r, nm}),
                 NDArray<const T, 2>(u_mod, {nm, nm}),
                 NDArray<T, 2>(bu, {r, nm}));
      MatmulInto(NDArray<const T, 2>(z_ext, {r, r}).Adjoint(),
                 NDArray<const T, 2>(bu, {r, nm}),
                 NDArray<T, 2>(b_rot, {r, nm}));
      for (std::size_t p = 0; p < r; ++p) {
        for (std::size_t k = 0; k < nm; ++k) {
          y_rot[p * nm + k] = -b_rot[p * nm + k] / T(lam[p] + shift - e0[k]);
        }
      }
      MatmulInto(NDArray<const T, 2>(z_ext, {r, r}),
                 NDArray<const T, 2>(y_rot, {r, nm}),
                 NDArray<T, 2>(z_y, {r, nm}));
      MatmulInto(NDArray<const T, 2>(z_y, {r, nm}),
                 NDArray<const T, 2>(u_mod, {nm, nm}).Adjoint(),
                 NDArray<T, 2>(t_mat, {r, nm}));
      // H_eff = H_ref + 1/2 (B^H T + T^H B) - shift * T^H T.
      std::vector<T> y_eff(nm * nm), n_eff(nm * nm);
      MatmulInto(NDArray<const T, 2>(b, {r, nm}).Adjoint(),
                 NDArray<const T, 2>(t_mat, {r, nm}),
                 NDArray<T, 2>(y_eff, {nm, nm}));
      MatmulInto(NDArray<const T, 2>(t_mat, {r, nm}).Adjoint(),
                 NDArray<const T, 2>(t_mat, {r, nm}),
                 NDArray<T, 2>(n_eff, {nm, nm}));
      for (std::size_t i = 0; i < nm; ++i) {
        for (std::size_t j = 0; j < nm; ++j) {
          h_eff[i * nm + j] +=
              T{0.5} * (y_eff[i * nm + j] + ArrayConjugate(y_eff[j * nm + i])) -
              T(shift) * n_eff[i * nm + j];
        }
      }
    }
  } else {
    // SS-SR: each state k has its own orthonormal external basis Q_k of size
    // r_k; coupled projected equation (F_orth + shift I) y = -rhs_vec where
    //   F_orth[(k,a),(k,b)] = <q_{k,a}| H_0 - H0_mod[k,k] |q_{k,b}>
    //   F_orth[(k,a),(j,b)] = -H0_mod[j,k] <q_{k,a}|q_{j,b}> (j != k)
    // and |Psi_k^(1)> = sum_a y_{k,a} |q_{k,a}>,
    // H_eff[i,j] = H_ref[i,j] + 1/2 (<Psi_i|H|Psi_j^(1)> + <Psi_i^(1)|H|Psi_j>)
    //              - shift <Psi_i^(1)|Psi_j^(1)>!
    std::vector<std::vector<std::vector<T>>> q_bases(nm);
    std::vector<std::size_t> offsets(nm + 1, 0UZ);
    for (std::size_t k = 0; k < nm; ++k) {
      q_bases[k] =
          L0OrthonormalizeSpan<T>(build_span_for_state(k), 1e-10, allocator);
      offsets[k + 1] = offsets[k] + q_bases[k].size();
    }
    const auto r_tot = offsets[nm];
    if (r_tot > 0) {
      std::vector<T> f_orth(r_tot * r_tot, T{}), rhs_vec(r_tot, T{});
      for (std::size_t k = 0; k < nm; ++k) {
        const auto rk = q_bases[k].size();
        std::fill(tmp.begin(), tmp.end(), T{});
        apply_h(states[k], tmp);
        for (std::size_t a = 0; a < rk; ++a) {
          rhs_vec[offsets[k] + a] =
              L0DeterminantSpace::Inner(q_bases[k][a], tmp);
        }
        for (std::size_t b = 0; b < rk; ++b) {
          std::fill(tmp.begin(), tmp.end(), T{});
          apply_h0(q_bases[k][b], tmp);
          for (std::size_t a = 0; a < rk; ++a) {
            T val = L0DeterminantSpace::Inner(q_bases[k][a], tmp);
            if (a == b) {
              val -= h0_mod[k * nm + k];
            }
            f_orth[(offsets[k] + a) * r_tot + (offsets[k] + b)] = val;
          }
        }
        for (std::size_t j = 0; j < nm; ++j) {
          if (j == k) {
            continue;
          }
          const T h_jk = h0_mod[j * nm + k];
          if (std::abs(h_jk) == 0.0) {
            continue;
          }
          const auto rj = q_bases[j].size();
          for (std::size_t a = 0; a < rk; ++a) {
            for (std::size_t b = 0; b < rj; ++b) {
              f_orth[(offsets[k] + a) * r_tot + (offsets[j] + b)] -=
                  h_jk *
                  L0DeterminantSpace::Inner(q_bases[k][a], q_bases[j][b]);
            }
          }
        }
      }
      std::vector<double> spec(r_tot);
      std::vector<T> z_mat(r_tot * r_tot);
      {
        const auto ws = EighWorkspace<T>(r_tot);
        auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
        auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
        auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
        ArrayRequire(EighInto(NDArray<const T, 2>(f_orth, {r_tot, r_tot}),
                              NDArray<double, 1>(spec, {r_tot}),
                              NDArray<T, 2>(z_mat, {r_tot, r_tot}),
                              LapackWorkspace<T>{ws_s.Span(), ws_r.Span(),
                                                 ws_i.Span()}) == 0,
                     ArrayErrorCode::kBackend);
      }
      std::vector<T> ztr(r_tot), y_vec(r_tot);
      MatmulInto(NDArray<const T, 2>(z_mat, {r_tot, r_tot}).Adjoint(),
                 NDArray<const T, 2>(rhs_vec, {r_tot, 1}),
                 NDArray<T, 2>(ztr, {r_tot, 1}));
      for (std::size_t p = 0; p < r_tot; ++p) {
        ztr[p] = -ztr[p] / T(spec[p] + shift);
      }
      MatmulInto(NDArray<const T, 2>(z_mat, {r_tot, r_tot}),
                 NDArray<const T, 2>(ztr, {r_tot, 1}),
                 NDArray<T, 2>(y_vec, {r_tot, 1}));
      // Build full determinant response vectors |Psi_k^(1)>.
      std::vector<std::vector<T>> psi1(nm, std::vector<T>(dim, T{}));
      for (std::size_t k = 0; k < nm; ++k) {
        for (std::size_t a = 0; a < q_bases[k].size(); ++a) {
          const T c = y_vec[offsets[k] + a];
          for (std::size_t d = 0; d < dim; ++d) {
            psi1[k][d] += c * q_bases[k][a][d];
          }
        }
      }
      std::vector<std::vector<T>> h_psi(nm, std::vector<T>(dim, T{}));
      for (std::size_t j = 0; j < nm; ++j) {
        apply_h(states[j], h_psi[j]);
      }
      for (std::size_t i = 0; i < nm; ++i) {
        for (std::size_t j = 0; j < nm; ++j) {
          const T y_ij = L0DeterminantSpace::Inner(h_psi[i], psi1[j]);
          const T y_ji = L0DeterminantSpace::Inner(h_psi[j], psi1[i]);
          const T n_ij = L0DeterminantSpace::Inner(psi1[i], psi1[j]);
          h_eff[i * nm + j] +=
              T{0.5} * (y_ij + ArrayConjugate(y_ji)) - T(shift) * n_ij;
        }
      }
    }
  }

  L0FullMatrixOracleResult<T> out;
  out.h_eff = h_eff;
  out.energies.assign(nm, 0.0);
  std::vector<T> mvecs(nm * nm);
  const auto ws = EighWorkspace<T>(nm);
  auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
  auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
  auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
  ArrayRequire(
      EighInto(NDArray<const T, 2>(h_eff, {nm, nm}),
               NDArray<double, 1>(out.energies, {nm}),
               NDArray<T, 2>(mvecs, {nm, nm}),
               LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()}) == 0,
      ArrayErrorCode::kBackend);
  return out;
}

// ============================================================================
// 1. N0 Options Resolution, Validation, and Edge-Case Rejections
// ============================================================================

TEST(NEVPT2N0, OptionsValidationAndEdgeCaseRejections) {
  // Scalar plus channels admit equal pairs, minus and spinor channels do not.
  constexpr ICSpaceDimensions dims{2, 3, 4};
  constexpr auto real = NEVPT2EstimatePlan<double>(dims, 2, 1, {});
  constexpr auto spinor =
      NEVPT2EstimatePlan<std::complex<double>>(dims, 2, 1, {});
  static_assert(real.tuple_bytes == 118 * sizeof(ICExternalTuple));
  static_assert(real.resident_bundle_bytes ==
                4UZ * (4578 + 611) * sizeof(double));
  static_assert(spinor.tuple_bytes == 43 * sizeof(ICExternalTuple));
  static_assert(spinor.resident_bundle_bytes ==
                4UZ * (850 + 227) * sizeof(std::complex<double>));
  static_assert(
      NEVPT2EstimatePlan<double>(dims, 2, 8, {}).irreducible_eigh_bytes ==
      real.irreducible_eigh_bytes);
  constexpr auto qd = NEVPT2EstimatePlan<std::complex<double>>(
      dims, 2, 1, {.method = NEVPT2Method::kQD});
  static_assert(qd.irreducible_eigh_bytes == 0 && qd.sc_row_bytes > 0);
  static_assert(qd.resident_bundle_bytes ==
                3UZ * 850 * sizeof(std::complex<double>));
  constexpr ICSpaceDimensions larger{2, 6, 4};
  constexpr auto core = NEVPT2EstimatePlan<double>(larger, 3, 1, {});
  constexpr auto limit = (core.incore_resident_bytes * 20 + 16) / 17;
  constexpr auto at = [](std::size_t budget) {
    return NEVPT2EstimatePlan<double>({2, 6, 4}, 3, 1,
                                      {.memory_budget_bytes = budget});
  };
  static_assert(at(limit).fits_in_core);
  static_assert(!at(limit - 1).fits_in_core);
  static_assert(at(limit - 1).selected_storage == NEVPT2Storage::kOutOfCore);
  static_assert(at(limit - 1).fits_out_of_core);
  static_assert(at(limit - 1).outcore_resident_bytes <=
                at(limit - 1).UsableBytes());
  static_assert(!at(1).fits_out_of_core);
  static_assert(at(kMaxAllocation - 1).UsableBytes() > kMaxAllocation / 2);
  EXPECT_THROW(NEVPT2EstimatePlan<double>(dims, 0, 1, {}), ArrayError);
  EXPECT_THROW(NEVPT2EstimatePlan<double>(dims, kMaxAllocation, 1, {}),
               ArrayError);
  EXPECT_THROW(NEVPT2EstimatePlan<double>({kMaxAllocation, 3, 4}, 1, 1, {}),
               ArrayError);
  {
    PmrResource memory(SystemAllocator());
    const auto pairs = ICEnumerateStatePairs(3, &memory);
    ASSERT_EQ(pairs.size(), 6UZ);
    EXPECT_EQ(pairs[0], std::make_pair(0UZ, 1UZ));
    EXPECT_EQ(pairs[3], std::make_pair(0UZ, 0UZ));
    EXPECT_EQ(
        ICEnumerateKramersPairOrbits(4, std::array{1UZ, 0UZ, 3UZ, 2UZ}, &memory)
            .size(),
        6UZ);
    EXPECT_THROW(ICEnumerateKramersPairOrbits(2, std::array{1UZ, 1UZ}, &memory),
                 ArrayError);
    EXPECT_THROW(ICEnumerateKramersPairOrbits(2, std::array{1UZ, 2UZ}, &memory),
                 ArrayError);
  }
  {
    const std::array<std::array<std::uint8_t, 8>, 8> products{};
    const std::array<std::uint8_t, 8> duals{};
    const std::array<std::uint8_t, 1> irreps{255};
    const std::array psi{1.0};
    std::array rdm{7.0};
    const NDArray<const double, 1> state(psi, {1});
    EXPECT_THROW(CIPackedSymmetryRDMFromDeterminantsInto<1>(
                     1, 1, state, state, NDArray<double, 2>(rdm, {1, 1}),
                     SystemAllocator(), 2, products, duals, irreps),
                 ArrayError);
    EXPECT_EQ(rdm[0], 7.0);
  }
  {
    using C = std::complex<double>;
    constexpr ICSpaceDimensions dims{1, 8, 3};
    constexpr auto full = NEVPT2MemoryPlan::MinimumMemory<C>(
        dims, ICClassSelection::kAll, RDMLayoutPolicy::kPacked);
    constexpr auto hybrid = NEVPT2MemoryPlan::MinimumMemory<C>(
        dims, ICClassSelection::kWithoutSemiInternal, RDMLayoutPolicy::kPacked);
    static_assert(full.resident == hybrid.resident && hybrid.peak < full.peak);
    EXPECT_THROW(full.Require(full.peak - 1), ArrayError);
    hybrid.Require(full.peak - 1);
  }
  // Default options resolve cleanly to SS-FIC.
  {
    const NEVPT2Options o{};
    o.Validate();
    const auto r = o.Resolve();
    EXPECT_EQ(r.method, NEVPT2Method::kSS);
    EXPECT_EQ(r.contraction, NEVPT2Contraction::kFIC);
    EXPECT_EQ(r.variant, NEVPT2Variant::kFIC);
  }
  // Orthogonal API resolution.
  {
    const NEVPT2Options sc{.method = NEVPT2Method::kSS,
                           .contraction = NEVPT2Contraction::kSC};
    EXPECT_EQ(sc.Resolve().variant, NEVPT2Variant::kSC);
    const NEVPT2Options qd_vv{.method = NEVPT2Method::kQD};
    EXPECT_EQ(qd_vv.Resolve().variant, NEVPT2Variant::kQDSCVanVleck);
    const NEVPT2Options qd_bl{.method = NEVPT2Method::kQD,
                              .qd_type = QDType::kBloch};
    EXPECT_EQ(qd_bl.Resolve().variant, NEVPT2Variant::kQDSCBloch);
    const NEVPT2Options ms_mr{.method = NEVPT2Method::kMS};
    EXPECT_EQ(ms_mr.Resolve().variant, NEVPT2Variant::kMSFICMSMR);
    const NEVPT2Options ms_sr{.method = NEVPT2Method::kMS,
                              .ms_contraction = MSContraction::kSSSR};
    EXPECT_EQ(ms_sr.Resolve().variant, NEVPT2Variant::kMSFICSSSR);
  }
  // Invalid/conflicting combinations must throw ArrayError.
  {
    NEVPT2Options bad;
    bad.method = NEVPT2Method::kQD;
    bad.contraction = NEVPT2Contraction::kFIC;
    EXPECT_THROW(bad.Validate(), ArrayError);
  }
  {
    NEVPT2Options bad;
    bad.method = NEVPT2Method::kMS;
    bad.contraction = NEVPT2Contraction::kSC;
    EXPECT_THROW(bad.Validate(), ArrayError);
  }
  {
    // SC rejects nonzero shift!
    NEVPT2Options bad;
    bad.method = NEVPT2Method::kSS;
    bad.contraction = NEVPT2Contraction::kSC;
    bad.shift = 0.2;
    EXPECT_THROW(bad.Validate(), ArrayError);
  }
  {
    // QD rejects nonzero shift!
    NEVPT2Options bad;
    bad.method = NEVPT2Method::kQD;
    bad.shift = 0.1;
    EXPECT_THROW(bad.Validate(), ArrayError);
  }
  {
    // Conflicting legacy variant + orthogonal field.
    NEVPT2Options bad;
    bad.variant = NEVPT2Variant::kSC;
    bad.contraction = NEVPT2Contraction::kFIC;
    EXPECT_THROW(bad.Validate(), ArrayError);
  }
  {
    NEVPT2Options bad;
    bad.variant = NEVPT2Variant::kMSFICMSMR;
    bad.method = NEVPT2Method::kQD;
    EXPECT_THROW(bad.Validate(), ArrayError);
  }
  {
    NEVPT2Options bad;
    bad.method = NEVPT2Method::kSS;
    bad.qd_type = QDType::kBloch;
    EXPECT_THROW(bad.Validate(), ArrayError);
  }
  {
    NEVPT2Options bad;
    bad.method = NEVPT2Method::kMS;
    bad.sc_basis = SCContractionBasis::kSpatialGrouped;
    EXPECT_THROW(bad.Validate(), ArrayError);
  }

  // Reference & non-semicanonical rejections + empty inactive/external edges.
  BudgetAllocator budget(SystemAllocator(), 64UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();
  using C = std::complex<double>;
  const auto sys = L0SpinorSystem::CreateRandom(2, 3, 2, 2, 0x13579BDFULL);
  const auto n = sys.dims.Total();
  const auto ints = ICMOIntegrals<C>::FromExplicitMO(
      sys.dims, sys.e_nuc, NDArray<const C, 2>(sys.h1, {n, n}),
      NDArray<const C, 4>(sys.v_phys, {n, n, n, n}), ICIntegralDemand::kNEVPT2,
      alloc);
  const CIDeterminantSpace sp(3, 2, alloc, kMaxAllocation);
  ICReference<C> ref2;
  ref2.n_active = 3;
  ref2.n_act_elec = 2;
  ref2.n_states = 2;
  ref2.ci_dim = sp.Dimension();
  ref2.sa_weights = AllocateSolverBuffer<double>(alloc, 2);
  ref2.sa_weights.Span()[0] = 0.6;
  ref2.sa_weights.Span()[1] = 0.4;
  ref2.ci_vectors = AllocateSolverBuffer<C>(alloc, 2 * ref2.ci_dim);
  for (std::size_t s = 0; s < 2; ++s) {
    auto dst = ref2.ci_vectors.Span().subspan(s * ref2.ci_dim, ref2.ci_dim);
    std::ranges::fill(dst, C{});
    for (std::size_t idx = 0; idx < sys.cas_det_indices.size(); ++idx) {
      const auto mask = sys.full_space.dets[sys.cas_det_indices[idx]];
      CIDeterminantSpace::Word w = 0;
      for (std::size_t p = 0; p < 3; ++p) {
        if ((mask & (1u << (2 + p))) != 0u) {
          w |= (CIDeterminantSpace::Word{1} << p);
        }
      }
      const std::array bits{w};
      dst[sp.RankOccupation(bits)] =
          sys.cas_states[s][sys.cas_det_indices[idx]];
    }
  }
  ref2.PopulateReferenceHamiltonian(ints, alloc, nullptr);

  // Duplicate root rejection in Subset.
  const std::array dup{0UZ, 0UZ};
  EXPECT_THROW((void)ref2.Subset(dup, ints, alloc, nullptr), ArrayError);

  {
    const auto before = budget.Stats().allocations;
    NEVPT2Result<C> incomplete;
    incomplete.n_states = 2;
    const std::array<C, 4> matrix{};
    EXPECT_THROW(
        NEVPT2FinalizeFIC<C>(incomplete, matrix, {}, matrix, {}, alloc),
        ArrayError);
    const auto dimension = ref2.ci_dim;
    ref2.ci_dim = dimension + 1;
    EXPECT_THROW((void)ref2.Coordinates(1), ArrayError);
    ref2.ci_dim = dimension;
    ICPreparedClass<C> huge;
    huge.n_model = 2;
    huge.d_act = ~std::size_t{};
    EXPECT_THROW((void)huge.TotalActDim(), ArrayError);
    EXPECT_EQ(budget.Stats().allocations, before);
  }

  // Non-semicanonical Fock rejected when semicanonicalize=false.
  {
    NEVPT2Options no_semi{.method = NEVPT2Method::kMS,
                          .semicanonicalize = false};
    EXPECT_THROW((void)RunNEVPT2<C>(ints, ref2, no_semi, alloc, nullptr),
                 ArrayError);
  }
  // Non-unitary rotation rejected.
  {
    const std::array<C, 4> bad_u{C{2.0, 0.0}, C{}, C{}, C{1.0, 0.0}};
    EXPECT_THROW((void)ref2.RotateStates(NDArray<const C, 2>(bad_u, {2, 2}),
                                         ints, alloc),
                 ArrayError);
  }
  // Unconverged reference rejected.
  {
    ref2.converged = false;
    EXPECT_THROW(ref2.Validate(ints), ArrayError);
    ref2.converged = true;
  }

  // Empty inactive (n_I=0) and empty external (n_E=0) edge cases execute
  // cleanly without crash or NaN.
  for (auto dims_case :
       std::array<std::pair<std::size_t, std::size_t>, 2>{{{0, 2}, {2, 0}}}) {
    const auto edge_sys = L0SpinorSystem::CreateRandom(
        dims_case.first, 3, dims_case.second, 2, 0x2468ACE0ULL);
    const auto en = edge_sys.dims.Total();
    const auto e_ints = ICMOIntegrals<C>::FromExplicitMO(
        edge_sys.dims, edge_sys.e_nuc,
        NDArray<const C, 2>(edge_sys.h1, {en, en}),
        NDArray<const C, 4>(edge_sys.v_phys, {en, en, en, en}),
        ICIntegralDemand::kNEVPT2, alloc);
    ICReference<C> eref;
    eref.n_active = 3;
    eref.n_act_elec = 2;
    eref.n_states = 1;
    eref.ci_dim = sp.Dimension();
    eref.sa_weights = AllocateSolverBuffer<double>(alloc, 1);
    eref.sa_weights.Span()[0] = 1.0;
    eref.ci_vectors = AllocateSolverBuffer<C>(alloc, eref.ci_dim);
    std::ranges::fill(eref.ci_vectors.Span(), C{});
    for (std::size_t idx = 0; idx < edge_sys.cas_det_indices.size(); ++idx) {
      const auto mask = edge_sys.full_space.dets[edge_sys.cas_det_indices[idx]];
      CIDeterminantSpace::Word w = 0;
      for (std::size_t p = 0; p < 3; ++p) {
        if ((mask & (1u << (dims_case.first + p))) != 0u) {
          w |= (CIDeterminantSpace::Word{1} << p);
        }
      }
      const std::array bits{w};
      eref.ci_vectors.Span()[sp.RankOccupation(bits)] =
          edge_sys.cas_states[0][edge_sys.cas_det_indices[idx]];
    }
    eref.PopulateReferenceHamiltonian(e_ints, alloc, nullptr);
    const auto fic_e =
        RunNEVPT2<C>(e_ints, eref, NEVPT2Options{}, alloc, nullptr);
    const auto sc_e =
        RunNEVPT2<C>(e_ints, eref,
                     NEVPT2Options{.method = NEVPT2Method::kSS,
                                   .contraction = NEVPT2Contraction::kSC},
                     alloc, nullptr);
    EXPECT_TRUE(std::isfinite(fic_e.e_total));
    EXPECT_TRUE(std::isfinite(sc_e.e_total));
    EXPECT_LE(fic_e.e_total, sc_e.e_total + 1e-11);
  }
}

// ============================================================================
// 2. Complex Spinor Nonzero-RDM4 Independent Full-Matrix Oracle (CAS(4e, 6s),
//    n_I=2, n_E=2, 1/2/3 roots, unequal SA weights, complex unitary rotation)
// ============================================================================

TEST(NEVPT2N0, SpinorNonzeroRDM4FullMatrixOracle) {
  using C = std::complex<double>;
  const auto sys = L0SpinorSystem::CreateRandom(2, 6, 2, 4, 0x5A17C0DEULL);
  const auto n = sys.dims.Total();
  const auto ni = sys.dims.n_inactive;
  const auto na = sys.dims.n_active;

  const bool use_mpi = NEVPT2TestUseMpi();
  Runtime runtime(
      RuntimeOptions{.use_mpi = use_mpi,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 2048UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  ExecutionContext* ctx = use_mpi ? &context : nullptr;

  BudgetAllocator budget(SystemAllocator(), 1024UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();

  const auto ints = ICMOIntegrals<C>::FromExplicitMO(
      sys.dims, sys.e_nuc, NDArray<const C, 2>(sys.h1, {n, n}),
      NDArray<const C, 4>(sys.v_phys, {n, n, n, n}), ICIntegralDemand::kNEVPT2,
      alloc);

  const CIDeterminantSpace sp(na, sys.n_act_elec, alloc, kMaxAllocation);
  auto extract_cas = [&](std::span<const C> full_vec) {
    std::vector<C> out(sp.Dimension(), C{});
    for (std::size_t idx = 0; idx < sys.cas_det_indices.size(); ++idx) {
      const auto mask = sys.full_space.dets[sys.cas_det_indices[idx]];
      CIDeterminantSpace::Word w = 0;
      for (std::size_t p = 0; p < na; ++p) {
        if ((mask & (1u << (ni + p))) != 0u) {
          w |= (CIDeterminantSpace::Word{1} << p);
        }
      }
      const std::array bits{w};
      out[sp.RankOccupation(bits)] = full_vec[sys.cas_det_indices[idx]];
    }
    return out;
  };

  // Build 3-root reference with UNEQUAL SA weights {0.5, 0.3, 0.2}.
  ICReference<C> ref3;
  ref3.n_active = na;
  ref3.n_act_elec = sys.n_act_elec;
  ref3.n_states = 3;
  ref3.ci_dim = sp.Dimension();
  ref3.sa_weights = AllocateSolverBuffer<double>(alloc, 3);
  ref3.sa_weights.Span()[0] = 0.5;
  ref3.sa_weights.Span()[1] = 0.3;
  ref3.sa_weights.Span()[2] = 0.2;
  ref3.ci_vectors = AllocateSolverBuffer<C>(alloc, 3 * ref3.ci_dim);
  for (std::size_t s = 0; s < 3; ++s) {
    const auto v = extract_cas(sys.cas_states[s]);
    std::ranges::copy(
        v,
        ref3.ci_vectors.Span().subspan(s * ref3.ci_dim, ref3.ci_dim).begin());
  }
  ref3.PopulateReferenceHamiltonian(ints, alloc, ctx);

  // The same retained classes must prepare and solve with rank four forbidden.
  {
    constexpr auto selection = ICClassSelection::kWithoutSemiInternal;
    const std::array indices{0UZ, 1UZ};
    auto model = ref3.Subset(indices, ints, alloc, ctx);
    model.rdm_rank_limit = 3;
    EXPECT_THROW((void)model.ComputeRDM(0, 0, 4, alloc, ctx), ArrayError);
    auto frame = ints.Clone(alloc);
    Buffer<double> eps_i, eps_e;
    ICPrepareFockAndOrbitals(
        frame, NDArray<const C, 2>(model.sa_rdm1.Span(), {na, na}), true, alloc,
        eps_i, eps_e, ctx);
    ICPrepareFlags<selection> flags;
    flags.need_dyall = true;
    const auto six = ICPrepareBundle<C>(frame, model, flags, eps_i.Span(),
                                        eps_e.Span(), alloc, ctx);
    EXPECT_EQ(six.classes[as<std::size_t>(ICSector::kAAAV)].metric.Size(), 0);
    EXPECT_EQ(six.classes[as<std::size_t>(ICSector::kCAAA)].source.Size(), 0);
    const NEVPT2Options options{.method = NEVPT2Method::kMS};
    const auto mixed = SolveFICOrMSFICFromPrepared<C>(
        frame, six, eps_i.Span(), eps_e.Span(), options, alloc, ctx);
    EXPECT_EQ(mixed.class_report_count, 6);
    const auto all = RunNEVPT2<C>(ints, ref3.Subset(indices, ints, alloc, ctx),
                                  options, alloc, ctx);
    for (auto sector = 0UZ; sector < 6; ++sector) {
      for (auto i = 0UZ; i < mixed.sector_heff[sector].Size(); ++i) {
        EXPECT_NEAR(std::abs(mixed.sector_heff[sector].Data()[i] -
                             all.sector_heff[sector].Data()[i]),
                    0., 1e-11);
      }
    }
#if defined(AUTOQC_USE_HDF5)
    auto disk_options = options;
    disk_options.storage = NEVPT2Storage::kOutOfCore;
    const auto plan =
        NEVPT2EstimatePlan<C>(frame.dims, 2, 1, disk_options, ctx, selection);
    EXPECT_EQ(plan.max_rdm_rank, 3);
    const auto disk = RunFICOrMSFICNEVPT2OutOfCore<C>(
        frame, model, eps_i.Span(), eps_e.Span(), disk_options, plan, alloc,
        ctx);
    EXPECT_EQ(disk.class_report_count, 6);
    for (auto sector = 0UZ; sector < 6; ++sector) {
      for (auto i = 0UZ; i < mixed.sector_heff[sector].Size(); ++i) {
        EXPECT_NEAR(std::abs(mixed.sector_heff[sector].Data()[i] -
                             disk.sector_heff[sector].Data()[i]),
                    0., 1e-11);
      }
    }
#endif
  }

  // Proof of NONZERO rank-4 RDM contribution inside generated Wick Dyall!
  {
    const auto rdm = ref3.ComputeRDM(0, 0, 4, alloc, ctx);
    EXPECT_LT(rdm.MaxPartialTraceError(sys.n_act_elec), 1e-12);
    ICReferenceRDM<C> rdm_no4;
    rdm_no4.n_active = rdm.n_active;
    rdm_no4.max_rank = 4;
    rdm_no4.rdm0 = rdm.rdm0;
    rdm_no4.rdm0_buf = AllocateSolverBuffer<C>(alloc, 1);
    rdm_no4.rdm0_buf.Span()[0] = rdm.rdm0;
    auto dup_buf = [&](const Buffer<C>& src) {
      auto b = AllocateSolverBuffer<C>(alloc, src.Size());
      std::ranges::copy(src.Span(), b.Span().begin());
      return b;
    };
    rdm_no4.rdm1 = dup_buf(rdm.rdm1);
    rdm_no4.rdm2 = dup_buf(rdm.rdm2);
    rdm_no4.rdm3 = dup_buf(rdm.rdm3);
    rdm_no4.rdm4 = AllocateSolverBuffer<C>(alloc, rdm.rdm4.Size());
    std::ranges::fill(rdm_no4.rdm4.Span(), C{});

    double max_rdm4_effect = 0.0;
    const auto d_aaav =
        ICClassActiveDim<C>(as<std::size_t>(ICSector::kAAAV), na);
    auto m_full = AllocateSolverBuffer<C>(alloc, d_aaav * d_aaav);
    auto m_no4 = AllocateSolverBuffer<C>(alloc, d_aaav * d_aaav);
    ICMRExecuteProgram<C, ICSpinorActiveDyallData>(
        ints, rdm, {}, alloc, 128UZ << 20, [&](const auto& ws) {
          ICAssembleActiveMatrixBlock<C, ICSpinorActiveDyallMeta>(
              as<std::size_t>(ICSector::kAAAV), na, ws,
              NDArray<C, 2>(m_full.Span(), {d_aaav, d_aaav}));
        });
    ICMRExecuteProgram<C, ICSpinorActiveDyallData>(
        ints, rdm_no4, {}, alloc, 128UZ << 20, [&](const auto& ws) {
          ICAssembleActiveMatrixBlock<C, ICSpinorActiveDyallMeta>(
              as<std::size_t>(ICSector::kAAAV), na, ws,
              NDArray<C, 2>(m_no4.Span(), {d_aaav, d_aaav}));
        });
    for (std::size_t i = 0; i < m_full.Size(); ++i) {
      max_rdm4_effect = std::max(max_rdm4_effect,
                                 std::abs(m_full.Span()[i] - m_no4.Span()[i]));
    }
    EXPECT_GT(max_rdm4_effect, 1e-3);
  }

  // Genuine complex unitary 3x3 rotation U = exp(i * H_rand) via QR/Eigh.
  std::vector<C> u3(9, C{});
  {
    std::array<C, 9> h_skew{C{0.2, 0.0},   C{0.4, -0.3}, C{-0.2, 0.5},
                            C{0.4, 0.3},   C{-0.1, 0.0}, C{0.3, -0.4},
                            C{-0.2, -0.5}, C{0.3, 0.4},  C{0.1, 0.0}};
    std::array<double, 3> ev{};
    const auto ws = EighWorkspace<C>(3);
    auto ws_s = AllocateSolverBuffer<C>(alloc, ws.scalar);
    auto ws_r = AllocateSolverBuffer<double>(alloc, ws.real);
    auto ws_i = AllocateSolverBuffer<int>(alloc, ws.integer);
    ASSERT_EQ(
        EighInto(NDArray<const C, 2>(h_skew, {3, 3}),
                 NDArray<double, 1>(ev, {3}), NDArray<C, 2>(u3, {3, 3}),
                 LapackWorkspace<C>{ws_s.Span(), ws_r.Span(), ws_i.Span()}),
        0);
  }
  const auto ref3_rot =
      ref3.RotateStates(NDArray<const C, 2>(u3, {3, 3}), ints, alloc, ctx);
  // Unequal SA weights MUST keep sa_rdm1 strictly invariant under rotation!
  for (std::size_t i = 0; i < na * na; ++i) {
    EXPECT_NEAR(std::abs(ref3_rot.sa_rdm1.Span()[i] - ref3.sa_rdm1.Span()[i]),
                0.0, 1e-13);
  }

  // Independent Hilbert-space oracles for 3-root QD-SC (Bloch & VV) and
  // MS-FIC (MS-MR & SS-SR, eta=0 & eta=0.2)!
  const std::vector<std::vector<C>> l0_s3{sys.cas_states[0], sys.cas_states[1],
                                          sys.cas_states[2]};
  const auto qd_bl_oracle =
      L0SolveSpinorQDSCFullMatrixOracle(sys, l0_s3, false, alloc);
  const auto qd_vv_oracle =
      L0SolveSpinorQDSCFullMatrixOracle(sys, l0_s3, true, alloc);

  const auto qd_bl = RunNEVPT2<C>(
      ints, ref3,
      NEVPT2Options{.method = NEVPT2Method::kQD,
                    .qd_type = QDType::kBloch,
                    .effective = {.imaginary_failure_tolerance = 1e-2}},
      alloc, ctx);
  const auto qd_vv = RunNEVPT2<C>(
      ints, ref3,
      NEVPT2Options{.method = NEVPT2Method::kQD, .qd_type = QDType::kVanVleck},
      alloc, ctx);

#if defined(AUTOQC_USE_HDF5)
  const auto qd_disk =
      RunNEVPT2<C>(ints, ref3,
                   NEVPT2Options{.method = NEVPT2Method::kQD,
                                 .storage = NEVPT2Storage::kOutOfCore},
                   alloc, ctx);
  EXPECT_EQ(qd_disk.profile.storage_used, NEVPT2Storage::kOutOfCore);
  EXPECT_GT(qd_disk.profile.spill_bytes_written, 0UZ);
  EXPECT_GT(qd_disk.profile.spill_bytes_read, 0UZ);
  EXPECT_EQ(qd_disk.profile.rdm_generation_count, 6UZ);
  for (auto i = 0UZ; i < 9; ++i) {
    EXPECT_NEAR(std::abs(qd_disk.h_eff.Data()[i] - qd_vv_oracle.h_eff[i]), 0.,
                1e-10);
  }
#endif

  // Compare FULL COMPLEX 3x3 Bloch and Van Vleck H_eff matrices!
  double max_offdiag = 0.0;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      EXPECT_NEAR(std::abs(qd_bl.h_eff.Span()[i * 3 + j] -
                           qd_bl_oracle.h_eff[i * 3 + j]),
                  0.0, 1e-10);
      EXPECT_NEAR(std::abs(qd_vv.h_eff.Span()[i * 3 + j] -
                           qd_vv_oracle.h_eff[i * 3 + j]),
                  0.0, 1e-10);
      if (i != j) {
        max_offdiag =
            std::max(max_offdiag, std::abs(qd_bl.h_eff.Span()[i * 3 + j]));
      }
    }
    EXPECT_NEAR(qd_bl.total_energies.Span()[i], qd_bl_oracle.energies[i],
                1e-10);
    EXPECT_NEAR(qd_vv.total_energies.Span()[i], qd_vv_oracle.energies[i],
                1e-10);
  }
  EXPECT_GT(max_offdiag, 1e-4);
  EXPECT_GT(qd_bl.effective_report.non_hermiticity_norm, 1e-5);
  EXPECT_LT(qd_bl.effective_report.biorthogonality_defect, 1e-11);
  EXPECT_LT(qd_bl.effective_report.right_residual, 1e-11);
  EXPECT_LT(qd_bl.effective_report.left_residual, 1e-11);

  // Also check sum of sector_heff + h_ref == h_eff identically!
  for (std::size_t ij = 0; ij < 9; ++ij) {
    C sum = qd_bl.h_ref.Span()[ij];
    for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
      sum += qd_bl.sector_heff[s].Span()[ij];
    }
    EXPECT_NEAR(std::abs(sum - qd_bl.h_eff.Span()[ij]), 0.0, 1e-13);
  }

  // MS-FIC full-matrix oracles (MS-MR & SS-SR, shift=0 & shift=0.2).
  const auto fock_sa =
      sys.ComputeFock(std::span<const C>(ref3.sa_rdm1.Span().data(), na * na));
  const auto apply_h = [&](std::span<const C> ket, std::span<C> out) {
    sys.ApplyHamiltonianAdd(ket, out, true);
  };
  const auto apply_hd_sa = [&](std::span<const C> ket, std::span<C> out) {
    L0ApplySpinorDyallAdd(sys, fock_sa, ket, out);
  };
  const auto span_for = [&](std::size_t k) {
    const std::array single{l0_s3[k]};
    return L0BuildSpinorContractedSpan(sys, single);
  };

  for (double eta : {0.0, 0.2}) {
    const auto oracle_mr = L0SolveMSFICFullMatrixOracle<C>(
        l0_s3, span_for, apply_h, apply_hd_sa, true, eta, alloc);
    const auto oracle_sr = L0SolveMSFICFullMatrixOracle<C>(
        l0_s3, span_for, apply_h, apply_hd_sa, false, eta, alloc);

    const auto prod_mr =
        RunNEVPT2<C>(ints, ref3,
                     NEVPT2Options{.method = NEVPT2Method::kMS,
                                   .ms_contraction = MSContraction::kMSMR,
                                   .shift = eta},
                     alloc, ctx);
    const auto prod_mr_rot =
        RunNEVPT2<C>(ints, ref3_rot,
                     NEVPT2Options{.method = NEVPT2Method::kMS,
                                   .ms_contraction = MSContraction::kMSMR,
                                   .shift = eta},
                     alloc, ctx);
    const auto prod_sr =
        RunNEVPT2<C>(ints, ref3,
                     NEVPT2Options{.method = NEVPT2Method::kMS,
                                   .ms_contraction = MSContraction::kSSSR,
                                   .shift = eta},
                     alloc, ctx);

    // Check full complex 3x3 H_eff matrices & eigenvalues!
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        EXPECT_NEAR(std::abs(prod_mr.h_eff.Span()[i * 3 + j] -
                             oracle_mr.h_eff[i * 3 + j]),
                    0.0, 1e-10);
        EXPECT_NEAR(std::abs(prod_sr.h_eff.Span()[i * 3 + j] -
                             oracle_sr.h_eff[i * 3 + j]),
                    0.0, 1e-10);
      }
      EXPECT_NEAR(prod_mr.total_energies.Span()[i], oracle_mr.energies[i],
                  1e-10);
      EXPECT_NEAR(prod_sr.total_energies.Span()[i], oracle_sr.energies[i],
                  1e-10);
      EXPECT_NEAR(prod_mr_rot.total_energies.Span()[i],
                  prod_mr.total_energies.Span()[i], 1e-10);
    }
    // Verify covariant matrix transformation H_eff(rot) == U^H H_eff U!
    std::vector<C> hu(9), uhu(9);
    MatmulInto(NDArray<const C, 2>(prod_mr.h_eff.Span(), {3, 3}),
               NDArray<const C, 2>(u3, {3, 3}), NDArray<C, 2>(hu, {3, 3}));
    MatmulInto(NDArray<const C, 2>(u3, {3, 3}).Adjoint(),
               NDArray<const C, 2>(hu, {3, 3}), NDArray<C, 2>(uhu, {3, 3}));
    for (std::size_t ij = 0; ij < 9; ++ij) {
      EXPECT_NEAR(std::abs(prod_mr_rot.h_eff.Span()[ij] - uhu[ij]), 0.0, 1e-10);
    }
  }

  context.Close();
  runtime.Shutdown();
}

// ============================================================================
// 3. Real Scalar Spin-Free Nonzero-RDM4 Independent Oracle (CAS(4,4), 2 roots)
// ============================================================================

TEST(NEVPT2N0, ScalarNonzeroRDM4FullMatrixOracle) {
  // n_I=1, n_A=4, n_E=2 (14 spin-orbitals), CAS(4,4) (2a, 2b) -> 1225 dets.
  const auto sys = L0ScalarSystem::CreateRandom(1, 4, 2, 2, 2, 0x7331C0DEULL);
  const auto n = sys.dims.Total();
  const auto ni = sys.dims.n_inactive;
  const auto na = sys.dims.n_active;

  const bool use_mpi = NEVPT2TestUseMpi();
  Runtime runtime(
      RuntimeOptions{.use_mpi = use_mpi,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 2048UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  ExecutionContext* ctx = use_mpi ? &context : nullptr;

  BudgetAllocator budget(SystemAllocator(), 1024UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();

  const auto ints = ICMOIntegrals<double>::FromExplicitMO(
      sys.dims, sys.e_nuc, NDArray<const double, 2>(sys.h1, {n, n}),
      NDArray<const double, 4>(sys.g_chem, {n, n, n, n}),
      ICIntegralDemand::kNEVPT2, alloc);

  const CIDeterminantSpace up(na, 2, alloc, kMaxAllocation);
  const CIDeterminantSpace dn(na, 2, alloc, kMaxAllocation);
  const auto nb = dn.Dimension();
  const auto det_dim = up.Dimension() * nb;

  auto extract_cas = [&](std::span<const double> full_vec) {
    std::vector<double> out(det_dim, 0.0);
    for (std::size_t idx = 0; idx < sys.cas_det_indices.size(); ++idx) {
      const auto mask = sys.full_space.dets[sys.cas_det_indices[idx]];
      CIDeterminantSpace::Word wa = 0, wb = 0;
      for (std::size_t p = 0; p < na; ++p) {
        if ((mask & (1u << (2 * (ni + p)))) != 0u) {
          wa |= (CIDeterminantSpace::Word{1} << p);
        }
        if ((mask & (1u << (2 * (ni + p) + 1))) != 0u) {
          wb |= (CIDeterminantSpace::Word{1} << p);
        }
      }
      int sign = 1;
      for (std::size_t pa = 0; pa < na; ++pa) {
        if ((wa & (CIDeterminantSpace::Word{1} << pa)) == 0) {
          continue;
        }
        for (std::size_t pb = 0; pb < pa; ++pb) {
          if ((wb & (CIDeterminantSpace::Word{1} << pb)) != 0) {
            sign = -sign;
          }
        }
      }
      const std::array ba{wa}, bb{wb};
      out[up.RankOccupation(ba) * nb + dn.RankOccupation(bb)] =
          as<double>(sign) * full_vec[sys.cas_det_indices[idx]];
    }
    return out;
  };

  // Pick two singlet (C[ia, ib] == C[ib, ia]) CAS eigenstates.
  std::vector<std::size_t> singlets;
  for (std::size_t r = 0; r < sys.cas_states.size() && singlets.size() < 2;
       ++r) {
    const auto v = extract_cas(sys.cas_states[r]);
    double asym = 0.0;
    for (std::size_t ia = 0; ia < up.Dimension(); ++ia) {
      for (std::size_t ib = 0; ib < nb; ++ib) {
        asym = std::max(asym, std::abs(v[ia * nb + ib] - v[ib * nb + ia]));
      }
    }
    if (asym < 1e-8) {
      singlets.push_back(r);
    }
  }
  ASSERT_GE(singlets.size(), 2UZ);

  // Unequal SA weights {0.7, 0.3}.
  ICReference<double> ref2;
  ref2.n_active = na;
  ref2.n_act_elec = 4;
  ref2.n_act_alpha = 2;
  ref2.n_act_beta = 2;
  ref2.n_states = 2;
  ref2.ci_dim = det_dim;
  ref2.sa_weights = AllocateSolverBuffer<double>(alloc, 2);
  ref2.sa_weights.Span()[0] = 0.7;
  ref2.sa_weights.Span()[1] = 0.3;
  ref2.ci_vectors = AllocateSolverBuffer<double>(alloc, 2 * det_dim);
  for (std::size_t s = 0; s < 2; ++s) {
    const auto v = extract_cas(sys.cas_states[singlets[s]]);
    std::ranges::copy(
        v, ref2.ci_vectors.Span().subspan(s * det_dim, det_dim).begin());
  }
  ref2.PopulateReferenceHamiltonian(ints, alloc, ctx);

  // Proof of NONZERO scalar rank-4 RDM contribution AND repeated pair indices!
  {
    const auto rdm = ref2.ComputeRDM(0, 0, 4, alloc, ctx);
    EXPECT_LT(rdm.MaxPartialTraceError(4), 1e-12);
    double max_repeated_pair = 0.0;
    for (std::size_t p = 0; p < na; ++p) {
      for (std::size_t r = 0; r < na; ++r) {
        for (std::size_t s = 0; s < na; ++s) {
          // Repeated composite pair (p, p) in slots 0 and 1:
          const auto idx =
              ((((((p * na + p) * na + r) * na + s) * na + p) * na + p) * na +
               r) *
                  na +
              s;
          max_repeated_pair =
              std::max(max_repeated_pair, std::abs(rdm.rdm4.Span()[idx]));
        }
      }
    }
    EXPECT_GT(max_repeated_pair, 1e-4);

    ICReferenceRDM<double> rdm_no4;
    rdm_no4.n_active = na;
    rdm_no4.max_rank = 4;
    rdm_no4.rdm0 = rdm.rdm0;
    rdm_no4.rdm0_buf = AllocateSolverBuffer<double>(alloc, 1);
    rdm_no4.rdm0_buf.Span()[0] = rdm.rdm0;
    auto dup = [&](const Buffer<double>& src) {
      auto b = AllocateSolverBuffer<double>(alloc, src.Size());
      std::ranges::copy(src.Span(), b.Span().begin());
      return b;
    };
    rdm_no4.rdm1 = dup(rdm.rdm1);
    rdm_no4.rdm2 = dup(rdm.rdm2);
    rdm_no4.rdm3 = dup(rdm.rdm3);
    rdm_no4.rdm4 = AllocateSolverBuffer<double>(alloc, rdm.rdm4.Size());
    std::ranges::fill(rdm_no4.rdm4.Span(), 0.0);

    const auto d_aaav =
        ICClassActiveDim<double>(as<std::size_t>(ICScalarFamily::kAAAV), na);
    auto m_full = AllocateSolverBuffer<double>(alloc, d_aaav * d_aaav);
    auto m_no4 = AllocateSolverBuffer<double>(alloc, d_aaav * d_aaav);
    ICMRExecuteProgram<double, ICScalarActiveDyallData>(
        ints, rdm, {}, alloc, 128UZ << 20, [&](const auto& ws) {
          ICAssembleActiveMatrixBlock<double, ICScalarActiveDyallMeta>(
              as<std::size_t>(ICScalarFamily::kAAAV), na, ws,
              NDArray<double, 2>(m_full.Span(), {d_aaav, d_aaav}));
        });
    ICMRExecuteProgram<double, ICScalarActiveDyallData>(
        ints, rdm_no4, {}, alloc, 128UZ << 20, [&](const auto& ws) {
          ICAssembleActiveMatrixBlock<double, ICScalarActiveDyallMeta>(
              as<std::size_t>(ICScalarFamily::kAAAV), na, ws,
              NDArray<double, 2>(m_no4.Span(), {d_aaav, d_aaav}));
        });
    double max_diff = 0.0;
    for (std::size_t i = 0; i < m_full.Size(); ++i) {
      max_diff =
          std::max(max_diff, std::abs(m_full.Span()[i] - m_no4.Span()[i]));
    }
    EXPECT_GT(max_diff, 1e-3);
  }

  // Unequal-weight orthogonal rotation invariance!
  const double th = 0.63;
  const std::array<double, 4> u2{std::cos(th), -std::sin(th), std::sin(th),
                                 std::cos(th)};
  const auto ref2_rot =
      ref2.RotateStates(NDArray<const double, 2>(u2, {2, 2}), ints, alloc, ctx);
  for (std::size_t i = 0; i < na * na; ++i) {
    EXPECT_NEAR(ref2_rot.sa_rdm1.Span()[i], ref2.sa_rdm1.Span()[i], 1e-13);
  }

  const std::vector<std::vector<double>> l0_s2{sys.cas_states[singlets[0]],
                                               sys.cas_states[singlets[1]]};
  const auto fock_sa = sys.ComputeFock(
      std::span<const double>(ref2.sa_rdm1.Span().data(), na * na));
  const auto apply_h = [&](std::span<const double> ket, std::span<double> out) {
    sys.ApplyHamiltonianAdd(ket, out, true);
  };
  const auto apply_hd_sa = [&](std::span<const double> ket,
                               std::span<double> out) {
    L0ApplyScalarDyallAdd(sys, fock_sa, ket, out);
  };
  const auto span_for = [&](std::size_t k) {
    const std::array single{l0_s2[k]};
    return L0BuildScalarContractedSpan(sys, single);
  };

  for (double eta : {0.0, 0.2}) {
    const auto oracle_mr = L0SolveMSFICFullMatrixOracle<double>(
        l0_s2, span_for, apply_h, apply_hd_sa, true, eta, alloc);
    const auto oracle_sr = L0SolveMSFICFullMatrixOracle<double>(
        l0_s2, span_for, apply_h, apply_hd_sa, false, eta, alloc);

    const auto prod_mr =
        RunNEVPT2<double>(ints, ref2,
                          NEVPT2Options{.method = NEVPT2Method::kMS,
                                        .ms_contraction = MSContraction::kMSMR,
                                        .shift = eta},
                          alloc, ctx);
    const auto prod_mr_rot =
        RunNEVPT2<double>(ints, ref2_rot,
                          NEVPT2Options{.method = NEVPT2Method::kMS,
                                        .ms_contraction = MSContraction::kMSMR,
                                        .shift = eta},
                          alloc, ctx);
    const auto prod_sr =
        RunNEVPT2<double>(ints, ref2,
                          NEVPT2Options{.method = NEVPT2Method::kMS,
                                        .ms_contraction = MSContraction::kSSSR,
                                        .shift = eta},
                          alloc, ctx);

    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        EXPECT_NEAR(prod_mr.h_eff.Span()[i * 2 + j], oracle_mr.h_eff[i * 2 + j],
                    1e-10);
        EXPECT_NEAR(prod_sr.h_eff.Span()[i * 2 + j], oracle_sr.h_eff[i * 2 + j],
                    1e-10);
      }
      EXPECT_NEAR(prod_mr.total_energies.Span()[i], oracle_mr.energies[i],
                  1e-10);
      EXPECT_NEAR(prod_sr.total_energies.Span()[i], oracle_sr.energies[i],
                  1e-10);
      EXPECT_NEAR(prod_mr_rot.total_energies.Span()[i],
                  prod_mr.total_energies.Span()[i], 1e-10);
    }
  }

  context.Close();
  runtime.Shutdown();
}

#if defined(AUTOQC_GTO_BACKEND) && \
    (AUTOQC_GTO_BACKEND == 0 || AUTOQC_GTO_BACKEND == 1)
TEST(NEVPT2, PreparedDiracGroundState) {
  constexpr auto spec = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Basis("cc-pvdz")
                            .MaxMemory(256);
  constexpr auto plan = spec.Prepare();
  constexpr DFPlan<spec.NumShells()> fit(spec, "cc-pvtz-jkfit",
                                         DFSpace::kDirac);
  using C = std::complex<double>;
  using Macro = MCSCFMacroPlan<C>;
  constexpr auto n = plan.NumAOs(AoRepresentation::kSpinor);
  constexpr auto roots = MCSCFLevels<NoSymmetry, false>(States(Root(0, 0)), 2);
  constexpr auto orbitals = Macro::Prepare({2 * n, 4, 4, 0, 0}, WMK{}, false);
  constexpr auto memory =
      MemoryFootprint{plan.ResidentBytes(), plan.PeakBytes()}
          .Then(fit.Memory(1))
          .Then(SCFResult<C>::MinimumMemory(2 * n, 1, MixingOptions{}.history))
          .Then(orbitals.Memory(Macro::Determinants(4, 2, roots)))
          .Then(NEVPT2MemoryPlan::MinimumMemory<C>({0, 4, n - 4, 0, 2}));
  static_assert(memory.peak <= spec.MaxMemoryBytes());
  static_assert(fit.CommunicationBytes(1, 1) == 0);
  static_assert(fit.CommunicationBytes(1, 2) ==
                sizeof(std::size_t) +
                    (fit.AuxiliaryCount() + 5 * fit.Rows().back()) *
                        sizeof(double));
  static_assert(plan.NumElectrons() == 2);
  Runtime runtime(RuntimeOptions{.use_mpi = NEVPT2TestUseMpi(),
                                 .topology = {.max_ranks_per_node = 2,
                                              .node_threads = 4,
                                              .node_memory_bytes = 1UZ << 30}});
  ExecutionContext context(runtime);
  const auto calculate = [&] {
    auto mf = DHF(plan).DensityFit(context, fit);
    EXPECT_TRUE(mf.Run(context).Report().converged);
    const auto active = AVAS(mf, {"H 1s"});
    EXPECT_EQ(active.Selection().active_electrons, 2U);
    EXPECT_EQ(active.Selection().active_orbitals, 4U);
    auto mc = CASSCF(mf, active);
    EXPECT_THROW((void)NEVPT2(mc), ArrayError);
    const auto& cas = mc.Run(context, WMK{});
    EXPECT_TRUE(cas.Converged());
    EXPECT_EQ(cas.light_speed, DiracOptions{}.light_speed);
    auto pt = NEVPT2(mc).Run(context, FIC{});
    EXPECT_EQ(pt.contraction, NEVPT2Contraction::kFIC);
    EXPECT_NEAR(pt.ref_energies.Span().front(), cas.energy, 1e-9);
    EXPECT_LT(pt.total_energies.Span().front(), cas.energy);
    return pt;
  };
  const auto result = calculate();
  context.Close();
  runtime.Shutdown();
  EXPECT_TRUE(std::isfinite(result.total_energies.Span().front()));
}
#endif

#if defined(AUTOQC_USE_LIBCINT)
// ============================================================================
// 4. Mandatory Exact Scalar -> Spinor Limit Verification (LiH STO-3G CAS(2,2)
//    SS + SA2 + Complex Gauge, and H2O cc-pVDZ CAS(6,5) with nonzero 4-RDM)
// ============================================================================

TEST(NEVPT2N0, ScalarSpinorExactLimitLiHAndH2OAndComplexGauge) {
  using C = std::complex<double>;
  const bool use_mpi = NEVPT2TestUseMpi();
  Runtime runtime(
      RuntimeOptions{.use_mpi = use_mpi,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 2048UZ * 1024 * 1024}});
  ExecutionContext ctx(runtime);
  const auto h_nr =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  const MCSCFOptions mc_opts{.max_cycles = 80,
                             .energy_tolerance = 1e-12,
                             .gradient_tolerance = 1e-8,
                             .integrals = GtoBackend::kLibcint};

  // --- Fixture A: LiH / STO-3G CAS(2,2) SA2 at R = 1.6 A ---
  {
    const auto mol = Mole::Create()
                         .Atom("Li", 0.0, 0.0, 0.0)
                         .Atom("H", 0.0, 0.0, 1.6)
                         .Angstrom()
                         .Basis("sto-3g")
                         .MaxMemory(256)
                         .Build();
    RHF rhf(mol);
    rhf.WithBackend(GtoBackend::kLibcint);
    const auto hf =
        Method<decltype(h_nr), RhfWaveFunction, NoSymmetry>::Bind(h_nr, rhf);
    const auto scf_res = hf.Run(ctx);
    ASSERT_TRUE(scf_res.Report().converged);

    constexpr std::array<std::size_t, 1> inact{0};
    constexpr std::array<std::size_t, 2> act{1, 2};
    constexpr auto sa2 =
        States(Root(0, 0, 0), Root(0, 1, 0)).Weights(std::array{1.0, 1.0});
    const MCSCF mc(hf, scf_res, MCSCFOrbitals{act, inact}, MCSCFSTP<>{});
    const auto cas2 = mc.Run(ctx, sa2, MCSCFAlgorithm::kWMK, mc_opts);
    ASSERT_TRUE(cas2.Converged());

    const auto alloc = mol.GetAllocator();
    const auto part = ICOrbitalPartition::FromMCSCF(cas2, alloc, 0);
    const auto s_ints = ICMOIntegrals<double>::FromMCSCF(
        ctx, hf, cas2, part, ICIntegralDemand::kNEVPT2, alloc,
        GtoBackend::kLibcint);
    const auto s_ref =
        ICReference<double>::FromMCSCF(cas2, s_ints, alloc, &ctx);
    auto emb = EmbedScalarToSpinor(s_ints, s_ref, alloc, &ctx);

    // Verify exact reference Hamiltonian & spin-summed SA 1-RDM parity!
    for (std::size_t ij = 0; ij < 4; ++ij) {
      EXPECT_NEAR(
          std::abs(emb.ref.h_ref.Span()[ij] - C(s_ref.h_ref.Span()[ij], 0.0)),
          0.0, 1e-12);
    }
    for (std::size_t p = 0; p < 2; ++p) {
      for (std::size_t q = 0; q < 2; ++q) {
        const C sp_sum = emb.ref.sa_rdm1.Span()[(2 * p) * 4 + (2 * q)] +
                         emb.ref.sa_rdm1.Span()[(2 * p + 1) * 4 + (2 * q + 1)];
        EXPECT_NEAR(std::abs(sp_sum - C(s_ref.sa_rdm1.Span()[p * 2 + q], 0.0)),
                    0.0, 1e-12);
      }
    }

    // 1. SS-FIC scalar vs spinor: ALL 8 physical sectors + total!
    const auto s_fic =
        RunNEVPT2<double>(s_ints, s_ref, NEVPT2Options{}, alloc, &ctx);
    const auto z_fic =
        RunNEVPT2<C>(emb.ints, emb.ref, NEVPT2Options{}, alloc, &ctx);
    EXPECT_NEAR(s_fic.e_total, z_fic.e_total, 1e-10);
    for (std::size_t sec = 0; sec < kICExternalSectorCount; ++sec) {
      EXPECT_NEAR(s_fic.sector_energies[sec], z_fic.sector_energies[sec], 1e-10)
          << "sector=" << ICSectorName(as<ICSector>(sec));
    }

    // 2. MS-FIC (MS-MR & SS-SR, shift=0 and 0.2): full 2x2 H_eff + 8 sectors!
    for (auto msc : {MSContraction::kMSMR, MSContraction::kSSSR}) {
      for (double eta : {0.0, 0.2}) {
        const NEVPT2Options o{
            .method = NEVPT2Method::kMS, .ms_contraction = msc, .shift = eta};
        const auto sr = RunNEVPT2<double>(s_ints, s_ref, o, alloc, &ctx);
        const auto zr = RunNEVPT2<C>(emb.ints, emb.ref, o, alloc, &ctx);
        for (std::size_t ij = 0; ij < 4; ++ij) {
          EXPECT_NEAR(
              std::abs(zr.h_eff.Span()[ij] - C(sr.h_eff.Span()[ij], 0.0)), 0.0,
              1e-10);
        }
        for (std::size_t k = 0; k < 2; ++k) {
          EXPECT_NEAR(zr.total_energies.Span()[k], sr.total_energies.Span()[k],
                      1e-10);
        }
        for (std::size_t sec = 0; sec < kICExternalSectorCount; ++sec) {
          EXPECT_NEAR(zr.sector_energies[sec], sr.sector_energies[sec], 1e-10);
        }
      }
    }

    // 3. SS-SC & QD-SC (VV & Bloch): kSpatialGrouped spinor == scalar EXACTLY!
    {
      const NEVPT2Options s_sc_o{.method = NEVPT2Method::kSS,
                                 .contraction = NEVPT2Contraction::kSC};
      const NEVPT2Options z_sc_grp_o{
          .method = NEVPT2Method::kSS,
          .contraction = NEVPT2Contraction::kSC,
          .sc_basis = SCContractionBasis::kSpatialGrouped,
          .sc_spatial_groups = emb.spatial_groups};
      const NEVPT2Options z_sc_nat_o{.method = NEVPT2Method::kSS,
                                     .contraction = NEVPT2Contraction::kSC,
                                     .sc_basis = SCContractionBasis::kNative};
      const auto s_sc = RunNEVPT2<double>(s_ints, s_ref, s_sc_o, alloc, &ctx);
      const auto z_sc_grp =
          RunNEVPT2<C>(emb.ints, emb.ref, z_sc_grp_o, alloc, &ctx);
      const auto z_sc_nat =
          RunNEVPT2<C>(emb.ints, emb.ref, z_sc_nat_o, alloc, &ctx);
      EXPECT_NEAR(z_sc_grp.e_total, s_sc.e_total, 1e-10);
      for (std::size_t sec = 0; sec < kICExternalSectorCount; ++sec) {
        EXPECT_NEAR(z_sc_grp.sector_energies[sec], s_sc.sector_energies[sec],
                    1e-10);
      }
      // Native spinor SC is distinct (different perturber partition) and
      // bounded above FIC!
      EXPECT_TRUE(std::isfinite(z_sc_nat.e_total));
      EXPECT_LE(z_fic.e_total, z_sc_nat.e_total + 1e-10);
    }
    for (auto qdt : {QDType::kVanVleck, QDType::kBloch}) {
      const NEVPT2Options s_qd_o{.method = NEVPT2Method::kQD, .qd_type = qdt};
      const NEVPT2Options z_qd_o{
          .method = NEVPT2Method::kQD,
          .qd_type = qdt,
          .sc_basis = SCContractionBasis::kSpatialGrouped,
          .sc_spatial_groups = emb.spatial_groups};
      const auto s_qd = RunNEVPT2<double>(s_ints, s_ref, s_qd_o, alloc, &ctx);
      const auto z_qd = RunNEVPT2<C>(emb.ints, emb.ref, z_qd_o, alloc, &ctx);
      for (std::size_t ij = 0; ij < 4; ++ij) {
        EXPECT_NEAR(
            std::abs(z_qd.h_eff.Span()[ij] - C(s_qd.h_eff.Span()[ij], 0.0)),
            0.0, 1e-10);
      }
      for (std::size_t k = 0; k < 2; ++k) {
        EXPECT_NEAR(z_qd.total_energies.Span()[k],
                    s_qd.total_energies.Span()[k], 1e-10);
      }
    }

    // 4. Genuine complex diagonal phase gauge on ALL spinors (I, A, E) with
    //    matching determinant phase transformation -> FIC / MS-FIC invariant!
    {
      const auto ns = emb.ints.dims.Total();
      std::vector<C> ph(ns);
      for (std::size_t p = 0; p < ns; ++p) {
        ph[p] = std::exp(C{0.0, 0.37 * as<double>(p + 1)});
      }
      auto g_ints = emb.ints.Clone(alloc);
      for (std::size_t p = 0; p < ns; ++p) {
        for (std::size_t q = 0; q < ns; ++q) {
          g_ints.f_core.Span()[p * ns + q] *= std::conj(ph[p]) * ph[q];
        }
      }
      std::ranges::copy(g_ints.f_core.Span(), g_ints.fock.Span().begin());
      g_ints.RefreshOneBodyBlocks(alloc);
      const std::array doms{MROrbitalDomain::kInactive,
                            MROrbitalDomain::kActive,
                            MROrbitalDomain::kExternal};
      for (auto d0 : doms) {
        for (auto d1 : doms) {
          for (auto d2 : doms) {
            for (auto d3 : doms) {
              const auto idx = ICMOIntegrals<C>::Block2Index(d0, d1, d2, d3);
              if (!g_ints.has_eri[idx]) {
                continue;
              }
              auto blk = NDArray<C, 4>(
                  g_ints.eri_blocks[idx].Span(),
                  {g_ints.DomainExtent(d0), g_ints.DomainExtent(d1),
                   g_ints.DomainExtent(d2), g_ints.DomainExtent(d3)});
              const auto o0 = g_ints.DomainOffset(d0),
                         o1 = g_ints.DomainOffset(d1),
                         o2 = g_ints.DomainOffset(d2),
                         o3 = g_ints.DomainOffset(d3);
              for (std::size_t p = 0; p < blk.shape()[0]; ++p) {
                for (std::size_t q = 0; q < blk.shape()[1]; ++q) {
                  for (std::size_t r = 0; r < blk.shape()[2]; ++r) {
                    for (std::size_t s = 0; s < blk.shape()[3]; ++s) {
                      blk.At({p, q, r, s}) *= std::conj(ph[o0 + p]) *
                                              std::conj(ph[o1 + q]) *
                                              ph[o2 + r] * ph[o3 + s];
                    }
                  }
                }
              }
            }
          }
        }
      }
      // Under |p'> = ph[p] |p>, creation operator a†_{p'} = ph[p] a†_p, so
      // determinant coefficient c'_{det} = c_{det} * prod_{p in det}
      // conj(ph[p]).
      const auto n_i_z = g_ints.dims.n_inactive;
      const auto n_a_z = g_ints.dims.n_active;
      const CIDeterminantSpace zsp(n_a_z, emb.ref.n_act_elec, alloc,
                                   kMaxAllocation);
      ICReference<C> g_ref;
      g_ref.n_active = n_a_z;
      g_ref.n_act_elec = emb.ref.n_act_elec;
      g_ref.n_states = emb.ref.n_states;
      g_ref.ci_dim = emb.ref.ci_dim;
      g_ref.sa_weights = AllocateSolverBuffer<double>(alloc, g_ref.n_states);
      std::ranges::copy(emb.ref.sa_weights.Span(),
                        g_ref.sa_weights.Span().begin());
      g_ref.ci_vectors =
          AllocateSolverBuffer<C>(alloc, g_ref.n_states * g_ref.ci_dim);
      auto wz = AllocateSolverBuffer<CIDeterminantSpace::Word>(
          alloc, CIDeterminantSpace::Words(n_a_z));
      for (std::size_t d = 0; d < g_ref.ci_dim; ++d) {
        zsp.UnrankInto(d, wz.Span());
        C det_phase{1.0, 0.0};
        for (std::size_t p = 0; p < n_a_z; ++p) {
          if ((wz.Span()[p / 64] & (CIDeterminantSpace::Word{1} << (p % 64))) !=
              0) {
            det_phase *= std::conj(ph[n_i_z + p]);
          }
        }
        for (std::size_t s = 0; s < g_ref.n_states; ++s) {
          g_ref.ci_vectors.Span()[s * g_ref.ci_dim + d] =
              emb.ref.StateVector(s)[d] * det_phase;
        }
      }
      g_ref.PopulateReferenceHamiltonian(g_ints, alloc, &ctx);
      const auto g_ms =
          RunNEVPT2<C>(g_ints, g_ref,
                       NEVPT2Options{.method = NEVPT2Method::kMS}, alloc, &ctx);
      const auto z_ms =
          RunNEVPT2<C>(emb.ints, emb.ref,
                       NEVPT2Options{.method = NEVPT2Method::kMS}, alloc, &ctx);
      for (std::size_t ij = 0; ij < 4; ++ij) {
        EXPECT_NEAR(std::abs(g_ms.h_eff.Span()[ij] - z_ms.h_eff.Span()[ij]),
                    0.0, 1e-10);
      }
    }

    // 5. NEVPT2::Prepare() reuse matches direct NEVPT2::Run() on joint &
    // subset.
    {
      const NEVPT2Options ms_opts{.method = NEVPT2Method::kMS,
                                  .integral_backend = GtoBackend::kLibcint};
      auto tiny = ms_opts;
      tiny.memory_budget_bytes = 1;
      EXPECT_THROW((void)NEVPT2(hf, cas2).Run(ctx, tiny), ArrayError);
      EXPECT_THROW((void)NEVPT2(hf, cas2).Prepare(ctx, tiny), ArrayError);
      const auto prep = NEVPT2(hf, cas2).Prepare(ctx, ms_opts);
      EXPECT_THROW((void)prep.Run(ctx, tiny), ArrayError);
      const auto direct_joint = NEVPT2(hf, cas2).Run(ctx, ms_opts);
      const auto prep_joint = prep.Run(ctx, ms_opts);
      ASSERT_TRUE(direct_joint.iteration_owner);
      ASSERT_TRUE(prep_joint.iteration_owner);
      EXPECT_LE(direct_joint.iteration_owner->Stats().peak_bytes,
                direct_joint.iteration_owner->Limit());
      EXPECT_GT(prep_joint.iteration_owner->Stats().live_bytes, 0UZ);
      const std::array<std::size_t, 1> sub0{0};
      const auto direct_sub = NEVPT2(hf, cas2).Run(ctx, ms_opts, sub0);
      const auto prep_sub = prep.Run(ctx, ms_opts, sub0);
      for (std::size_t k = 0; k < 2; ++k) {
        EXPECT_NEAR(prep_joint.total_energies.Span()[k],
                    direct_joint.total_energies.Span()[k], 1e-12);
      }
      EXPECT_NEAR(prep_sub.total_energies.Span()[0],
                  direct_sub.total_energies.Span()[0], 1e-12);
      EXPECT_EQ(prep_sub.model_root_ids.Span()[0], 0UZ);
      EXPECT_EQ(prep_sub.ensemble_size, 2UZ);
      // Reject calling QD on a prepared SA MS-FIC bundle!
      EXPECT_THROW(
          (void)prep.Run(ctx, NEVPT2Options{.method = NEVPT2Method::kQD}),
          ArrayError);
    }
  }

  // --- Fixture B: H2O / cc-pVDZ CAS(6,5) scalar-spinor limit (nonzero 4-RDM!)
  // ---
  {
    const auto mol = Mole::Create()
                         .Atom("O", 0.0, 0.0, 0.0)
                         .Atom("H", 0.758, 0.0, 0.504)
                         .Atom("H", -0.758, 0.0, 0.504)
                         .Angstrom()
                         .Basis("cc-pvdz")
                         .MaxMemory(512)
                         .Build();
    RHF rhf(mol);
    rhf.WithBackend(GtoBackend::kLibcint);
    const auto hf =
        Method<decltype(h_nr), RhfWaveFunction, NoSymmetry>::Bind(h_nr, rhf);
    const auto scf_res = hf.Run(ctx);
    ASSERT_TRUE(scf_res.Report().converged);
    constexpr std::array<std::size_t, 2> inact{0, 1};
    constexpr std::array<std::size_t, 5> act{2, 3, 4, 5, 6};
    const MCSCF mc(hf, scf_res, MCSCFOrbitals{act, inact}, MCSCFSTP<>{});
    const auto cas =
        mc.Run(ctx, States(Root(0, 0, 0)), MCSCFAlgorithm::kWMK, mc_opts);
    ASSERT_TRUE(cas.Converged());

    const auto alloc = mol.GetAllocator();
    const auto part = ICOrbitalPartition::FromMCSCF(cas, alloc, 0);
    const auto s_ints = ICMOIntegrals<double>::FromMCSCF(
        ctx, hf, cas, part, ICIntegralDemand::kNEVPT2, alloc,
        GtoBackend::kLibcint);
    const auto s_ref = ICReference<double>::FromMCSCF(cas, s_ints, alloc, &ctx);
    auto emb = EmbedScalarToSpinor(s_ints, s_ref, alloc, &ctx);

    const auto s_fic =
        RunNEVPT2<double>(s_ints, s_ref, NEVPT2Options{}, alloc, &ctx);
    const auto z_fic =
        RunNEVPT2<C>(emb.ints, emb.ref, NEVPT2Options{}, alloc, &ctx);
    if (!ctx.Rank()) {
      const auto& sc_r =
          s_fic.class_reports[as<std::size_t>(ICScalarFamily::kAAAV)];
      const auto& zc_r = z_fic.class_reports[as<std::size_t>(ICSector::kAAAV)];
      msg::println(
          "H2O AAAV cutoff=1e-7: scalar raw={} ret={} min_e={:.3e} "
          "cond={:.3e} | spinor raw={} ret={} min_e={:.3e} cond={:.3e}",
          sc_r.raw_active_dim, sc_r.kept_active_dim,
          sc_r.min_retained_eigenvalue, sc_r.condition_number,
          zc_r.raw_active_dim, zc_r.kept_active_dim,
          zc_r.min_retained_eigenvalue, zc_r.condition_number);
    }
    const NEVPT2Options tight_cut{.metric = {.threshold = 1e-10}};
    const auto s_fic_tight =
        RunNEVPT2<double>(s_ints, s_ref, tight_cut, alloc, &ctx);
    const auto z_fic_tight =
        RunNEVPT2<C>(emb.ints, emb.ref, tight_cut, alloc, &ctx);
    if (!ctx.Rank()) {
      const auto& sc_r =
          s_fic_tight.class_reports[as<std::size_t>(ICScalarFamily::kAAAV)];
      const auto& zc_r =
          z_fic_tight.class_reports[as<std::size_t>(ICSector::kAAAV)];
      msg::println(
          "H2O AAAV cutoff=1e-10: diff={:.3e} (r diff={:.3e}) | scalar "
          "ret={} min_e={:.3e} | spinor ret={} min_e={:.3e}",
          z_fic_tight.e_total - s_fic_tight.e_total,
          z_fic_tight.sector_energies[as<std::size_t>(ICSector::kAAAV)] -
              s_fic_tight.sector_energies[as<std::size_t>(ICSector::kAAAV)],
          sc_r.kept_active_dim, sc_r.min_retained_eigenvalue,
          zc_r.kept_active_dim, zc_r.min_retained_eigenvalue);
    }
    EXPECT_NEAR(z_fic_tight.e_total, s_fic_tight.e_total, 1e-9);
    for (std::size_t sec = 0; sec < kICExternalSectorCount; ++sec) {
      EXPECT_NEAR(z_fic_tight.sector_energies[sec],
                  s_fic_tight.sector_energies[sec], 1e-9)
          << "H2O FIC(1e-10) sector=" << ICSectorName(as<ICSector>(sec));
    }

    const auto s_sc =
        RunNEVPT2<double>(s_ints, s_ref,
                          NEVPT2Options{.method = NEVPT2Method::kSS,
                                        .contraction = NEVPT2Contraction::kSC},
                          alloc, &ctx);
    const auto z_sc_grp = RunNEVPT2<C>(
        emb.ints, emb.ref,
        NEVPT2Options{.method = NEVPT2Method::kSS,
                      .contraction = NEVPT2Contraction::kSC,
                      .sc_basis = SCContractionBasis::kSpatialGrouped,
                      .sc_spatial_groups = emb.spatial_groups},
        alloc, &ctx);
    const auto z_sc_nat =
        RunNEVPT2<C>(emb.ints, emb.ref,
                     NEVPT2Options{.method = NEVPT2Method::kSS,
                                   .contraction = NEVPT2Contraction::kSC},
                     alloc, &ctx);
    EXPECT_NEAR(z_sc_grp.e_total, s_sc.e_total, 1e-9);
    for (std::size_t sec = 0; sec < kICExternalSectorCount; ++sec) {
      EXPECT_NEAR(z_sc_grp.sector_energies[sec], s_sc.sector_energies[sec],
                  1e-9)
          << "H2O SC-grouped sector=" << ICSectorName(as<ICSector>(sec));
    }
    EXPECT_TRUE(std::isfinite(z_sc_nat.e_total));
    EXPECT_LE(z_fic.e_total, z_sc_nat.e_total + 1e-9);
    if (!ctx.Rank()) {
      msg::println(
          "H2O CAS(6,5) scalar-spinor limit: FIC diff={:.3e}, SC-grp "
          "diff={:.3e}, SC-native diff={:.6e} Eh",
          z_fic.e_total - s_fic.e_total, z_sc_grp.e_total - s_sc.e_total,
          z_sc_nat.e_total - s_sc.e_total);
    }
  }

  ctx.Close();
  runtime.Shutdown();
}

TEST(NEVPT2, PointGroupAndDoubleGroupSymmetryEquivalence) {
  const bool use_mpi = NEVPT2TestUseMpi();
  Runtime runtime(
      RuntimeOptions{.use_mpi = use_mpi,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 6144UZ * 1024 * 1024}});
  ExecutionContext ctx(runtime);

  // 1. Scalar H2O cc-pVDZ CAS(6,5): C2v (4 Abelian blocks) vs
  // use_symmetry=false
  {
    const auto mol = Mole::Create()
                         .Atom("O", 0.0, 0.0, 0.0)
                         .Atom("H", 0.0, 0.757, 0.587)
                         .Atom("H", 0.0, -0.757, 0.587)
                         .Basis("cc-pvdz")
                         .MaxMemory(512)
                         .Build();
    const auto alloc = mol.GetAllocator();
    const auto h_nr = Hamiltonian{
        OneBody<ElectronSpecies, NonrelativisticModel>{},
        SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
    RHF rhf(mol);
    rhf.WithBackend(GtoBackend::kLibcint);

    using C2vSym = SymmetrySpec<PointGroupTable<PointGroup::kC2v>>;
    const auto hf_c2v =
        Method<decltype(h_nr), RhfWaveFunction, C2vSym>::Bind(h_nr, rhf);
    const auto scf_c2v = hf_c2v.Run(ctx);
    ASSERT_TRUE(scf_c2v.Report().converged);
    const auto eps = scf_c2v.Energies();
    std::vector<std::size_t> order(eps.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
      order[i] = i;
    }
    std::ranges::sort(
        order, [&](std::size_t a, std::size_t b) { return eps[a] < eps[b]; });
    const std::array<std::size_t, 2> inact_sym{order[0], order[1]};
    const std::array<std::size_t, 5> act_sym{order[2], order[3], order[4],
                                             order[5], order[6]};
    const auto cas_c2v =
        MCSCF(hf_c2v, scf_c2v, MCSCFOrbitals{act_sym, inact_sym},
              MCSCFSTP<PointGroupTable<PointGroup::kC2v>>{})
            .Run(ctx, States(Root(0, 0, 0)), MCSCFAlgorithm::kWMK,
                 MCSCFOptions{.energy_tolerance = 1e-12,
                              .gradient_tolerance = 1e-8});
    ASSERT_TRUE(cas_c2v.Converged());

    const auto part = ICOrbitalPartition::FromMCSCF(cas_c2v, alloc);
    const auto ints = ICMOIntegrals<double>::FromMCSCF(
        ctx, hf_c2v, cas_c2v, part, ICIntegralDemand::kNEVPT2, alloc,
        GtoBackend::kLibcint);
    EXPECT_EQ(ints.symmetry.group, PointGroup::kC2v);
    EXPECT_EQ(ints.symmetry.irrep_count, 4U);
    const auto ref = ICReference<double>::FromMCSCF(cas_c2v, ints, alloc, &ctx);
    EXPECT_TRUE(ref.has_state_symmetry);

    const auto res_sym =
        RunNEVPT2<double>(ints, ref,
                          NEVPT2Options{.method = NEVPT2Method::kSS,
                                        .contraction = NEVPT2Contraction::kFIC,
                                        .use_symmetry = true},
                          alloc, &ctx);
    const auto res_nosym =
        RunNEVPT2<double>(ints, ref,
                          NEVPT2Options{.method = NEVPT2Method::kSS,
                                        .contraction = NEVPT2Contraction::kFIC,
                                        .use_symmetry = false},
                          alloc, &ctx);
    EXPECT_GT(
        res_sym.class_reports[as<std::size_t>(ICScalarFamily::kAAAV)].n_blocks,
        1UZ);
    EXPECT_EQ(res_nosym.class_reports[as<std::size_t>(ICScalarFamily::kAAAV)]
                  .n_blocks,
              1UZ);
    EXPECT_NEAR(res_sym.e_total, res_nosym.e_total, 1e-10);
    for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
      EXPECT_NEAR(res_sym.sector_energies[s], res_nosym.sector_energies[s],
                  1e-10);
    }
    EXPECT_EQ(res_sym.profile.spill_bytes_written, 0UZ);
    EXPECT_EQ(res_sym.profile.spill_bytes_read, 0UZ);
    EXPECT_EQ(res_sym.profile.storage_used, NEVPT2Storage::kInCore);
    EXPECT_EQ(res_sym.profile.rdm_generation_count, 1UZ);

    // A symmetry-breaking matrix invalidates the smaller sector budget.
    {
      auto frame = ints.Clone(alloc);
      const auto na = frame.dims.n_active;
      Buffer<double> ei, ee;
      ICPrepareFockAndOrbitals<double>(frame, {ref.sa_rdm1.Span(), {na, na}},
                                       true, alloc, ei, ee, &ctx);
      ICPrepareFlags flags;
      flags.need_dyall = true;
      auto bundle = ICPrepareBundle<double>(frame, ref, flags, ei.Span(),
                                            ee.Span(), alloc, &ctx);
      auto& block = bundle.classes[as<std::size_t>(ICScalarFamily::kAAAV)];
      const auto n = block.TotalActDim();
      ASSERT_GT(n, 0UZ);
      for (auto i = 0UZ; i < n; ++i) {
        block.dyall_active.Data()[i] = block.dyall_active.Data()[i * n] = 1.;
      }
      const NEVPT2Options options{.method = NEVPT2Method::kSS,
                                  .contraction = NEVPT2Contraction::kFIC};
      const auto bytes = NEVPT2MemoryPlan::FICBlockBytes<double>(
          n, 1, block.n_tuples, options.metric.refine_gram, false);
      BudgetAllocator limited(alloc, bytes - 1);
      try {
        (void)SolveFICOrMSFICFromPrepared<double>(
            frame, bundle, ei.Span(), ee.Span(), options,
            limited.GetAllocator(), nullptr);
        FAIL() << "full class accepted with insufficient budget";
      } catch (const ArrayError& error) {
        EXPECT_EQ(error.Code(), ArrayErrorCode::kWorkspace);
      }
      EXPECT_LT(limited.Stats().peak_bytes, n * n * sizeof(double));
      EXPECT_EQ(limited.Stats().live_bytes, 0UZ);
    }

    // Preflight admission rejections under impossibly small budgets.
    {
      NEVPT2Options tiny_ic{.method = NEVPT2Method::kSS,
                            .contraction = NEVPT2Contraction::kFIC,
                            .storage = NEVPT2Storage::kInCore,
                            .memory_budget_bytes = 1024UZ};
      EXPECT_THROW((void)RunNEVPT2<double>(ints, ref, tiny_ic, alloc, &ctx),
                   ArrayError);
      NEVPT2Options tiny_ooc = tiny_ic;
      tiny_ooc.storage = NEVPT2Storage::kOutOfCore;
      EXPECT_THROW((void)RunNEVPT2<double>(ints, ref, tiny_ooc, alloc, &ctx),
                   ArrayError);
    }

#if defined(AUTOQC_USE_HDF5)
    // Forced HDF5 out-of-core storage must match in-core to <= 1e-12 Eh
    // with nonzero spill bytes written/read and clean scratch deletion.
    {
      const auto res_ooc = RunNEVPT2<double>(
          ints, ref,
          NEVPT2Options{.method = NEVPT2Method::kSS,
                        .contraction = NEVPT2Contraction::kFIC,
                        .storage = NEVPT2Storage::kOutOfCore,
                        .use_symmetry = true},
          alloc, &ctx);
      EXPECT_EQ(res_ooc.profile.storage_used, NEVPT2Storage::kOutOfCore);
      EXPECT_GT(res_ooc.profile.spill_bytes_written, 0UZ);
      EXPECT_GT(res_ooc.profile.spill_bytes_read, 0UZ);
      EXPECT_EQ(res_ooc.profile.rdm_generation_count, 1UZ);
      EXPECT_NEAR(res_ooc.e_total, res_sym.e_total, 1e-12);
      for (std::size_t s = 0; s < kICExternalSectorCount; ++s) {
        EXPECT_NEAR(res_ooc.sector_energies[s], res_sym.sector_energies[s],
                    1e-12);
      }
    }
#endif

    if (!ctx.Rank()) {
      msg::println("H2O C2v symmetry check: blocks={}, diff={:.3e} Eh",
                   res_sym.class_reports[as<std::size_t>(ICScalarFamily::kAAAV)]
                       .n_blocks,
                   res_sym.e_total - res_nosym.e_total);
    }
  }

  // 2. Spinor F cc-pVDZ-DK X2C1e D2h* SA6 CAS(7e, 10s): verify 4-block C2h*
  // diagonal subgroup symmetry matches use_symmetry=false to <= 1e-10 Eh
  // for BOTH MS-FIC(MS-MR) and MS-FIC(SS-SR)!
  {
    using C = std::complex<double>;
    using Group = DoublePointGroupTable<PointGroup::kD2h>;
    using Symmetry =
        SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>;
    constexpr auto ungerade = Group::kBaseOrder + 1;
    constexpr auto targets =
        States(ungerade, ungerade, ungerade).Weights(std::array{1.0, 1.0, 1.0});

    const auto mol = Mole::Create()
                         .Atom("F", 0.0, 0.0, 0.0)
                         .Charge(-1)
                         .Basis("cc-pvdz-dk")
                         .MaxMemory(2048)
                         .Build();
    const auto alloc = mol.GetAllocator();
    constexpr X2COneBodyOptions phys{.uncontract = true};
    const auto h = Hamiltonian{OneBody<ElectronSpecies, X2C1e<phys>>{},
                               SameSpeciesCoulomb<ElectronSpecies>{},
                               ClampedNucleiEnergy{}};
    X2CHF x2c(mol);
    x2c.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto hf =
        Method<decltype(h), GhfWaveFunction, Symmetry>::Bind(h, x2c);
    const auto scf = hf.Run(ctx);
    ASSERT_TRUE(scf.Report().converged);

    const auto sym = scf.PointGroupState();
    const auto eps = scf.Energies();
    PmrResource pmr(alloc);
    std::pmr::vector<std::size_t> reps(&pmr);
    for (std::size_t i = 0; i < eps.size(); ++i) {
      if (sym.Active(i) && sym.Label(i).row == 0) {
        reps.push_back(i);
      }
    }
    std::ranges::sort(
        reps, [&](std::size_t a, std::size_t b) { return eps[a] < eps[b]; });
    // 1 closed doublet (1s^2) + 5 active doublets (10 spinors: 2s + 2p + 3s)
    const std::array<std::size_t, 2> closed_mo{
        reps[0], sym.KramersPartner(reps[0]).first};
    std::array<std::size_t, 10> active_mo{};
    for (std::size_t k = 0; k < 5; ++k) {
      active_mo[2 * k] = reps[1 + k];
      active_mo[2 * k + 1] = sym.KramersPartner(reps[1 + k]).first;
    }
    const auto cas = MCSCF(hf, scf, MCSCFOrbitals{active_mo, closed_mo},
                           MCSCFSTP<Group, RequireTimeReversal>{})
                         .Run(ctx, targets, MCSCFAlgorithm::kWMK,
                              MCSCFOptions{.energy_tolerance = 1e-13,
                                           .gradient_tolerance = 1e-9,
                                           .integrals = GtoBackend::kLibcint,
                                           .fixed_projector_electrons = 9});
    ASSERT_TRUE(cas.Converged());

    {
      const auto part = ICOrbitalPartition::FromMCSCF(cas, alloc);
      const auto ints = ICMOIntegrals<C>::FromMCSCF(
          ctx, hf, cas, part, ICIntegralDemand::kNEVPT2, alloc,
          GtoBackend::kLibcint);
      EXPECT_TRUE(ints.symmetry.is_double_group);
      EXPECT_EQ(ints.symmetry.irrep_count, 8U);
      const auto active_only = ICMOIntegrals<C>::FromMCSCF(
          ctx, hf, cas, part, ICIntegralDemand::kActiveOnly, alloc,
          GtoBackend::kLibcint);
      EXPECT_NEAR(active_only.e_closed, ints.e_closed, 1e-10);
      double max_delta = 0.;
      for (auto i = 0UZ; i < ints.f_core.Size(); ++i) {
        max_delta = std::max(max_delta, std::abs(active_only.f_core.Span()[i] -
                                                 ints.f_core.Span()[i]));
      }
      EXPECT_LT(max_delta, 1e-10);
      const auto ref = ICReference<C>::FromMCSCF(cas, ints, alloc, &ctx);
      EXPECT_TRUE(ref.has_state_symmetry);
    }

    const auto prep = NEVPT2(hf, cas).Prepare(
        ctx, NEVPT2Options{.method = NEVPT2Method::kMS,
                           .ms_contraction = MSContraction::kMSMR,
                           .integral_backend = GtoBackend::kLibcint});

    for (auto msc : {MSContraction::kMSMR, MSContraction::kSSSR}) {
      const auto r_sym =
          prep.Run(ctx, NEVPT2Options{.method = NEVPT2Method::kMS,
                                      .ms_contraction = msc,
                                      .use_symmetry = true});
      const auto r_nosym =
          prep.Run(ctx, NEVPT2Options{.method = NEVPT2Method::kMS,
                                      .ms_contraction = msc,
                                      .use_symmetry = false});
      EXPECT_EQ(r_sym.class_reports[as<std::size_t>(ICSector::kAAAV)].n_blocks,
                4UZ);
      EXPECT_EQ(
          r_nosym.class_reports[as<std::size_t>(ICSector::kAAAV)].n_blocks,
          1UZ);
      for (const auto sec : {ICSector::kAAAV, ICSector::kCAAA}) {
        const auto c = as<std::size_t>(sec);
        const auto& a = r_sym.class_reports[c];
        const auto& b = r_nosym.class_reports[c];
        EXPECT_EQ(a.kept_active_dim, b.kept_active_dim);
        EXPECT_NEAR(a.energy, b.energy, 1e-10);
        EXPECT_NEAR(a.min_retained_eigenvalue, b.min_retained_eigenvalue,
                    1e-10);
        EXPECT_NEAR(a.max_eigenvalue, b.max_eigenvalue, 1e-10);
        for (auto i = 0UZ; i < 36; ++i) {
          EXPECT_LE(std::abs(r_sym.sector_heff[c].Data()[i] -
                             r_nosym.sector_heff[c].Data()[i]),
                    1e-10);
        }
      }
      double max_e_diff = 0.0;
      for (std::size_t s = 0; s < 6; ++s) {
        max_e_diff =
            std::max(max_e_diff, std::abs(r_sym.total_energies.Span()[s] -
                                          r_nosym.total_energies.Span()[s]));
      }
      EXPECT_LE(max_e_diff, 1e-10);
      double max_h_diff = 0.0;
      for (std::size_t i = 0; i < 36; ++i) {
        max_h_diff = std::max(max_h_diff, std::abs(r_sym.h_eff.Span()[i] -
                                                   r_nosym.h_eff.Span()[i]));
      }
      EXPECT_LE(max_h_diff, 1e-10);
      if (!ctx.Rank()) {
        msg::println(
            "F D2h* (C2h* 4-block) {} check: blocks={}, max_e_diff={:.3e}, "
            "max_h_diff={:.3e}",
            msc == MSContraction::kMSMR ? "MS-MR" : "SS-SR",
            r_sym.class_reports[as<std::size_t>(ICSector::kAAAV)].n_blocks,
            max_e_diff, max_h_diff);
      }
#if defined(AUTOQC_USE_HDF5)
      if (msc == MSContraction::kMSMR) {
        const auto part_ooc = ICOrbitalPartition::FromMCSCF(cas, alloc);
        const auto ints_ooc = ICMOIntegrals<C>::FromMCSCF(
            ctx, hf, cas, part_ooc, ICIntegralDemand::kNEVPT2, alloc,
            GtoBackend::kLibcint);
        const auto ref_ooc =
            ICReference<C>::FromMCSCF(cas, ints_ooc, alloc, &ctx);
        const auto r_ooc =
            RunNEVPT2<C>(ints_ooc, ref_ooc,
                         NEVPT2Options{.method = NEVPT2Method::kMS,
                                       .ms_contraction = MSContraction::kMSMR,
                                       .storage = NEVPT2Storage::kOutOfCore,
                                       .use_symmetry = true},
                         alloc, &ctx);
        EXPECT_EQ(r_ooc.profile.storage_used, NEVPT2Storage::kOutOfCore);
        EXPECT_GT(r_ooc.profile.spill_bytes_written, 0UZ);
        EXPECT_GT(r_ooc.profile.spill_bytes_read, 0UZ);
        EXPECT_EQ(r_ooc.profile.rdm_generation_count, 12UZ);
        double max_ooc_diff = 0.0;
        for (std::size_t i = 0; i < 36; ++i) {
          max_ooc_diff =
              std::max(max_ooc_diff,
                       std::abs(r_ooc.h_eff.Span()[i] - r_sym.h_eff.Span()[i]));
        }
        EXPECT_LE(max_ooc_diff, 1e-11);
        if (!ctx.Rank()) {
          msg::println(
              "F D2h* HDF5 OOC check: write={:.2f} MiB, read={:.2f} MiB, "
              "max_h_diff={:.3e}",
              as<double>(r_ooc.profile.spill_bytes_written) / (1024.0 * 1024.0),
              as<double>(r_ooc.profile.spill_bytes_read) / (1024.0 * 1024.0),
              max_ooc_diff);
        }
      }
#endif
    }
  }

  ctx.Close();
  runtime.Shutdown();
}
#endif

// W4b: Relativistic Kramers / Time-Reversal Covariance & Pair-Orbit Audit.
// Uses genuinely COMPLEX time-reversal-invariant Hamiltonians (independently
// symmetrized via H -> (H + Theta H Theta^{-1})/2) with arbitrary complex
// unit-modulus orbital gauge kappa_{2m} = exp(i theta_m), kappa_{2m+1} =
// -exp(i theta_m). Tests ALL positive and negative audit gates.
TEST(NEVPT2, W4bKramersTimeReversalCovarianceAndAudit) {
  using C = std::complex<double>;
  BudgetAllocator budget(SystemAllocator(), 512UZ << 20);
  const auto alloc = budget.GetAllocator();

  constexpr std::size_t ni = 2, na = 6, ne = 2;
  constexpr std::size_t n = ni + na + ne;
  const ICSpaceDimensions dims{ni, na, ne};

  // Arbitrary non-real complex orbital gauge satisfying Theta^2 = -1:
  // partner[2m] = 2m+1, partner[2m+1] = 2m, conj(kappa[p]) * kappa[bp] = -1.
  std::array<std::size_t, n> orb_p{};
  std::array<C, n> orb_k{};
  for (std::size_t m = 0; m < n / 2; ++m) {
    orb_p[2 * m] = 2 * m + 1;
    orb_p[2 * m + 1] = 2 * m;
    const double th = 0.37 * as<double>(m) + 0.23;
    orb_k[2 * m] = {std::cos(th), std::sin(th)};
    orb_k[2 * m + 1] = -orb_k[2 * m];
  }
  std::array<std::size_t, na> act_p{};
  std::array<C, na> act_k{};
  for (std::size_t p = 0; p < na; ++p) {
    act_p[p] = orb_p[ni + p] - ni;
    act_k[p] = orb_k[ni + p];
  }

  // Build a deterministic genuinely complex Hermitian 1e + 2e Hamiltonian and
  // independently symmetrize under Theta: H_tr = (H + Theta H Theta^{-1}) / 2.
  auto make_complex_tr_ham = [&](double tr_break) {
    auto h1_raw = AllocateSolverBuffer<C>(alloc, n * n);
    auto v_raw = AllocateSolverBuffer<C>(alloc, n * n * n * n);
    std::ranges::fill(h1_raw.Span(), C{});
    std::ranges::fill(v_raw.Span(), C{});
    for (std::size_t p = 0; p < n; ++p) {
      const double diag = -2.2 + 0.55 * as<double>(p / 2);
      h1_raw.Data()[p * n + p] = C(diag, 0.0);
      for (std::size_t q = p + 1; q < n; ++q) {
        const auto s = p * 17 + q * 31 + 5;
        const C val(0.06 * std::sin(as<double>(s)),
                    0.05 * std::cos(as<double>(s) * 1.3));
        h1_raw.Data()[p * n + q] = val;
        h1_raw.Data()[q * n + p] = std::conj(val);
      }
    }
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = r + 1; s < n; ++s) {
            const auto pq = p * n + q, rs = r * n + s;
            if (pq > rs) {
              continue;
            }
            const auto seed = pq * 53 + rs * 19 + 7;
            C val(0.04 * std::cos(as<double>(seed) * 0.7),
                  pq == rs ? 0.0 : 0.03 * std::sin(as<double>(seed) * 1.1));
            auto set4 = [&](std::size_t a, std::size_t b, std::size_t c,
                            std::size_t d, C x) {
              v_raw.Data()[((a * n + b) * n + c) * n + d] = x;
              v_raw.Data()[((b * n + a) * n + c) * n + d] = -x;
              v_raw.Data()[((a * n + b) * n + d) * n + c] = -x;
              v_raw.Data()[((b * n + a) * n + d) * n + c] = x;
            };
            set4(p, q, r, s, val);
            if (pq != rs) {
              set4(r, s, p, q, std::conj(val));
            }
          }
        }
      }
    }
    auto h1 = AllocateSolverBuffer<C>(alloc, n * n);
    auto v = AllocateSolverBuffer<C>(alloc, n * n * n * n);
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        const C a = h1_raw.Data()[p * n + q];
        const C b = orb_k[p] * std::conj(orb_k[q]) *
                    std::conj(h1_raw.Data()[orb_p[p] * n + orb_p[q]]);
        h1.Data()[p * n + q] = 0.5 * (a + b);
      }
    }
    if (tr_break != 0.0) {
      // Zeeman-like TR-breaking splitting on active Kramers pair (0, 1).
      h1.Data()[ni * n + ni] += C(tr_break, 0.0);
      h1.Data()[(ni + 1) * n + (ni + 1)] -= C(tr_break, 0.0);
    }
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            const C a = v_raw.Data()[((p * n + q) * n + r) * n + s];
            const C b =
                orb_k[p] * orb_k[q] * std::conj(orb_k[r]) *
                std::conj(orb_k[s]) *
                std::conj(
                    v_raw
                        .Data()[((orb_p[p] * n + orb_p[q]) * n + orb_p[r]) * n +
                                orb_p[s]]);
            v.Data()[((p * n + q) * n + r) * n + s] = 0.5 * (a + b);
          }
        }
      }
    }
    return ICMOIntegrals<C>::FromExplicitMO(
        dims, 0.4, NDArray<const C, 2>(h1.Span(), {n, n}),
        NDArray<const C, 4>(v.Span(), {n, n, n, n}), ICIntegralDemand::kNEVPT2,
        alloc);
  };

  // Helper to solve active-space FCI directly in CIDeterminantSpace(na, nelec).
  auto solve_active_fci = [&](const ICMOIntegrals<C>& ints,
                              std::size_t n_act_e) {
    const CIDeterminantSpace sp(na, n_act_e, alloc, kMaxAllocation);
    const auto dim = sp.Dimension();
    auto hmat = AllocateSolverBuffer<C>(alloc, dim * dim);
    std::ranges::fill(hmat.Span(), C{});
    const auto h_aa =
        ints.OneBodyBlock(MROrbitalDomain::kActive, MROrbitalDomain::kActive);
    const auto v_aa =
        ints.ERIBlock(MROrbitalDomain::kActive, MROrbitalDomain::kActive,
                      MROrbitalDomain::kActive, MROrbitalDomain::kActive);
    const auto words = CIDeterminantSpace::Words(na);
    auto b_ket = AllocateSolverBuffer<CIDeterminantSpace::Word>(alloc, words);
    auto b_tmp = AllocateSolverBuffer<CIDeterminantSpace::Word>(alloc, words);
    auto is_occ = [](std::span<const CIDeterminantSpace::Word> bs,
                     std::size_t mode) {
      return ((bs[0] >> mode) & CIDeterminantSpace::Word{1}) != 0;
    };
    for (std::size_t j = 0; j < dim; ++j) {
      sp.UnrankInto(j, b_ket.Span());
      // 1-body: h[p, q] a†_p a_q
      for (std::size_t q = 0; q < na; ++q) {
        if (!is_occ(b_ket.Span(), q)) {
          continue;
        }
        std::ranges::copy(b_ket.Span(), b_tmp.Span().begin());
        const int sq = CIDeterminantSpace::Phase(b_tmp.Span(), q);
        CIDeterminantSpace::Toggle(b_tmp.Span(), q);
        for (std::size_t p = 0; p < na; ++p) {
          if (is_occ(b_tmp.Span(), p)) {
            continue;
          }
          const int sp_p = CIDeterminantSpace::Phase(b_tmp.Span(), p);
          CIDeterminantSpace::Toggle(b_tmp.Span(), p);
          const auto i = sp.RankOccupation(b_tmp.Span());
          hmat.Data()[i * dim + j] += C(sq * sp_p) * h_aa.At({p, q});
          CIDeterminantSpace::Toggle(b_tmp.Span(), p);
        }
      }
      // 2-body: 1/4 v[p,q,r,s] a†_p a†_q a_s a_r = sum_{p<q, r<s} v[p,q,r,s]
      // a†_p a†_q a_s a_r
      for (std::size_t r = 0; r < na; ++r) {
        if (!is_occ(b_ket.Span(), r)) {
          continue;
        }
        for (std::size_t s = r + 1; s < na; ++s) {
          if (!is_occ(b_ket.Span(), s)) {
            continue;
          }
          std::ranges::copy(b_ket.Span(), b_tmp.Span().begin());
          int sgn = CIDeterminantSpace::Phase(b_tmp.Span(), r);
          CIDeterminantSpace::Toggle(b_tmp.Span(), r);
          sgn *= CIDeterminantSpace::Phase(b_tmp.Span(), s);
          CIDeterminantSpace::Toggle(b_tmp.Span(), s);
          for (std::size_t p = 0; p < na; ++p) {
            if (is_occ(b_tmp.Span(), p)) {
              continue;
            }
            for (std::size_t q = p + 1; q < na; ++q) {
              if (is_occ(b_tmp.Span(), q)) {
                continue;
              }
              const int sq_c = CIDeterminantSpace::Phase(b_tmp.Span(), q);
              CIDeterminantSpace::Toggle(b_tmp.Span(), q);
              const int sp_c = CIDeterminantSpace::Phase(b_tmp.Span(), p);
              CIDeterminantSpace::Toggle(b_tmp.Span(), p);
              const auto i = sp.RankOccupation(b_tmp.Span());
              hmat.Data()[i * dim + j] +=
                  C(sgn * sq_c * sp_c) * v_aa.At({p, q, r, s});
              CIDeterminantSpace::Toggle(b_tmp.Span(), p);
              CIDeterminantSpace::Toggle(b_tmp.Span(), q);
            }
          }
        }
      }
    }
    auto evals = AllocateSolverBuffer<double>(alloc, dim);
    auto evecs = AllocateSolverBuffer<C>(alloc, dim * dim);
    const auto ws = EighWorkspace<C>(dim);
    auto work = AllocateSolverBuffer<C>(alloc, ws.scalar);
    auto rwork = AllocateSolverBuffer<double>(alloc, ws.real);
    auto iwork = AllocateSolverBuffer<int>(alloc, ws.integer);
    ArrayRequire(EighInto(NDArray<const C, 2>(hmat.Span(), {dim, dim}),
                          NDArray<double, 1>(evals.Span(), {dim}),
                          NDArray<C, 2>(evecs.Span(), {dim, dim}),
                          LapackWorkspace<C>{work.Span(), rwork.Span(),
                                             iwork.Span()}) == 0,
                 ArrayErrorCode::kNumeric);
    return std::pair{std::move(evals), std::move(evecs)};
  };

  // Apply complex active Theta to a determinant vector.
  auto apply_theta = [&](std::span<const C> psi, std::size_t n_act_e) {
    const CIDeterminantSpace sp(na, n_act_e, alloc, kMaxAllocation);
    const auto dim = sp.Dimension();
    auto out = AllocateSolverBuffer<C>(alloc, dim);
    std::ranges::fill(out.Span(), C{});
    const auto words = CIDeterminantSpace::Words(na);
    auto ba = AllocateSolverBuffer<CIDeterminantSpace::Word>(alloc, words);
    auto bb = AllocateSolverBuffer<CIDeterminantSpace::Word>(alloc, words);
    for (std::size_t d = 0; d < dim; ++d) {
      if (psi[d] == C{}) {
        continue;
      }
      sp.UnrankInto(d, ba.Span());
      std::ranges::fill(bb.Span(), CIDeterminantSpace::Word{0});
      int order = 1;
      C ph{1};
      for (std::size_t w = 0; w < words; ++w) {
        for (auto bits = ba.Span()[w]; bits; bits &= bits - 1) {
          const auto p =
              w * CIDeterminantSpace::kWordBits + std::countr_zero(bits);
          const auto q = act_p[p];
          ph *= act_k[p];
          if (order * CIDeterminantSpace::Phase(bb.Span(), q) < 0) {
            ph = -ph;
          }
          order = -order;
          CIDeterminantSpace::Toggle(bb.Span(), q);
        }
      }
      out.Data()[sp.RankOccupation(bb.Span())] += ph * std::conj(psi[d]);
    }
    return out;
  };

  // 1. Odd-electron CAS(5e, 6s), 4 states (2 Kramers doublets) with genuinely
  //    complex TR-invariant H and arbitrary complex orbital gauge!
  {
    auto ints = make_complex_tr_ham(0.0);
    // Verify Hamiltonian actually has non-trivial imaginary parts!
    double max_imag_v = 0.0;
    const auto v_aa =
        ints.ERIBlock(MROrbitalDomain::kActive, MROrbitalDomain::kActive,
                      MROrbitalDomain::kActive, MROrbitalDomain::kActive);
    for (const auto& x : v_aa.Storage()) {
      max_imag_v = std::max(max_imag_v, std::abs(x.imag()));
    }
    EXPECT_GT(max_imag_v, 1e-3);

    const auto [evals, evecs] = solve_active_fci(ints, 5);
    const auto dim = evals.Size();
    ASSERT_EQ(dim, 6UZ);
    // Kramers degeneracy: E0 == E1, E2 == E3, E4 == E5.
    EXPECT_NEAR(evals.Data()[0], evals.Data()[1], 1e-11);
    EXPECT_NEAR(evals.Data()[2], evals.Data()[3], 1e-11);

    // Construct 4-state reference (2 doublets: |0>, e^{i*0.4} Theta|0>, |2>,
    // e^{-i*0.7} Theta|2>) with arbitrary complex state sewing phases eta_I!
    auto build_ref4 = [&](std::array<double, 4> weights) {
      ICReference<C> ref;
      ref.n_active = na;
      ref.n_act_elec = 5;
      ref.n_states = 4;
      ref.ci_dim = dim;
      ref.sa_weights = AllocateSolverBuffer<double>(alloc, 4);
      for (std::size_t i = 0; i < 4; ++i) {
        ref.sa_weights.Data()[i] = weights[i];
      }
      ref.ci_vectors = AllocateSolverBuffer<C>(alloc, 4 * dim);
      auto copy_col = [&](std::size_t col, std::size_t dst_st) {
        for (std::size_t d = 0; d < dim; ++d) {
          ref.ci_vectors.Data()[dst_st * dim + d] = evecs.Data()[d * dim + col];
        }
      };
      copy_col(0, 0);
      auto p1 = apply_theta(ref.StateVector(0), 5);
      const C g0(std::cos(0.4), std::sin(0.4));
      for (std::size_t d = 0; d < dim; ++d) {
        ref.ci_vectors.Data()[1 * dim + d] = g0 * p1.Data()[d];
      }
      copy_col(2, 2);
      auto p3 = apply_theta(ref.StateVector(2), 5);
      const C g2(std::cos(-0.7), std::sin(-0.7));
      for (std::size_t d = 0; d < dim; ++d) {
        ref.ci_vectors.Data()[3 * dim + d] = g2 * p3.Data()[d];
      }
      ref.SetActiveKramersAction(act_p, act_k, alloc);
      ref.PopulateReferenceHamiltonian(ints, alloc);
      return ref;
    };

    const auto ref4 = build_ref4({0.25, 0.25, 0.25, 0.25});
    ints.UpdateFock(NDArray<const C, 2>(ref4.sa_rdm1.Span(), {na, na}), alloc);

    const auto audit = ICAuditTimeReversal<C>(ints, ref4, alloc);
    EXPECT_TRUE(audit.orbital_pairing_valid);
    EXPECT_TRUE(audit.hamiltonian_tr_valid);
    EXPECT_TRUE(audit.fock_tr_valid);
    EXPECT_TRUE(audit.state_sewing_valid);
    EXPECT_TRUE(audit.weights_tr_valid);
    EXPECT_TRUE(audit.rdm_pairing_valid);
    EXPECT_TRUE(audit.derived_operator_valid);
    EXPECT_EQ(audit.state_partner.Data()[0], 1UZ);
    EXPECT_EQ(audit.state_partner.Data()[1], 0UZ);
    EXPECT_EQ(audit.state_partner.Data()[2], 3UZ);
    EXPECT_EQ(audit.state_partner.Data()[3], 2UZ);

    // Check ALL 0..4 RDM/TRDM ranks for EVERY pair (including fixed partner
    // pair (0,1) and cross-doublet (0,2))!
    for (const auto& [b, k] :
         std::array<std::pair<std::size_t, std::size_t>, 4>{
             {{0, 0}, {0, 1}, {0, 2}, {0, 3}}}) {
      const auto pb = audit.state_partner.Data()[b];
      const auto pk = audit.state_partner.Data()[k];
      const auto r_bk = ref4.ComputeRDM(b, k, 4, alloc, nullptr,
                                        ICRDMStorageLayout::kFullPacked);
      const auto r_ref = ref4.ComputeRDM(pb, pk, 4, alloc, nullptr,
                                         ICRDMStorageLayout::kFullPacked);
      const auto r_tr = ICTransformRDMTimeReversal<C>(
          r_bk, act_p, act_k, audit.state_phase.Data()[b],
          audit.state_phase.Data()[k], 4, alloc, 2);
      EXPECT_NEAR(std::abs(r_tr.rdm0 - r_ref.rdm0), 0.0, 1e-12);
      for (std::size_t i = 0; i < r_ref.rdm1.Size(); ++i) {
        EXPECT_NEAR(std::abs(r_tr.rdm1.Data()[i] - r_ref.rdm1.Data()[i]), 0.0,
                    1e-11);
      }
      for (std::size_t i = 0; i < r_ref.rdm2.Size(); ++i) {
        EXPECT_NEAR(std::abs(r_tr.rdm2.Data()[i] - r_ref.rdm2.Data()[i]), 0.0,
                    1e-11);
      }
      for (std::size_t i = 0; i < r_ref.rdm3.Size(); ++i) {
        EXPECT_NEAR(std::abs(r_tr.rdm3.Data()[i] - r_ref.rdm3.Data()[i]), 0.0,
                    1e-11);
      }
      for (std::size_t i = 0; i < r_ref.rdm4.Size(); ++i) {
        EXPECT_NEAR(std::abs(r_tr.rdm4.Data()[i] - r_ref.rdm4.Data()[i]), 0.0,
                    1e-11);
      }
    }

    // Compare MS-MR NEVPT2: kOff (10 RDM calls) vs kRdmOnly (6 calls) vs
    // kForce/kAuto (6 calls + operator reuse)!
    const auto r_off =
        RunNEVPT2<C>(ints, ref4,
                     NEVPT2Options{.method = NEVPT2Method::kMS,
                                   .ms_contraction = MSContraction::kMSMR,
                                   .time_reversal = ICTimeReversalPolicy::kOff},
                     alloc);
    const auto r_rdm = RunNEVPT2<C>(
        ints, ref4,
        NEVPT2Options{.method = NEVPT2Method::kMS,
                      .ms_contraction = MSContraction::kMSMR,
                      .time_reversal = ICTimeReversalPolicy::kRdmOnly},
        alloc);
    const auto r_full = RunNEVPT2<C>(
        ints, ref4,
        NEVPT2Options{.method = NEVPT2Method::kMS,
                      .ms_contraction = MSContraction::kMSMR,
                      .time_reversal = ICTimeReversalPolicy::kForce},
        alloc);
    EXPECT_EQ(r_off.profile.rdm_generation_count, 10UZ);
    EXPECT_EQ(r_rdm.profile.rdm_generation_count, 6UZ);
    EXPECT_EQ(r_full.profile.rdm_generation_count, 6UZ);
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_NEAR(r_rdm.total_energies.Data()[i],
                  r_off.total_energies.Data()[i], 1e-10);
      EXPECT_NEAR(r_full.total_energies.Data()[i],
                  r_off.total_energies.Data()[i], 1e-10);
    }
    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_NEAR(std::abs(r_rdm.h_eff.Data()[i] - r_off.h_eff.Data()[i]), 0.0,
                  1e-10);
      EXPECT_NEAR(std::abs(r_full.h_eff.Data()[i] - r_off.h_eff.Data()[i]), 0.0,
                  1e-10);
    }

    // Negative test 2: Unequal SA weights across Kramers partners ->
    // derived_operator_valid MUST be false and kForce MUST throw!
    const auto ref_unw = build_ref4({0.4, 0.1, 0.25, 0.25});
    auto ints_unw = ints.Clone(alloc);
    ints_unw.UpdateFock(NDArray<const C, 2>(ref_unw.sa_rdm1.Span(), {na, na}),
                        alloc);
    const auto audit_unw = ICAuditTimeReversal<C>(ints_unw, ref_unw, alloc);
    EXPECT_FALSE(audit_unw.weights_tr_valid);
    EXPECT_FALSE(audit_unw.derived_operator_valid);
    EXPECT_THROW(
        (void)RunNEVPT2<C>(
            ints_unw, ref_unw,
            NEVPT2Options{.method = NEVPT2Method::kMS,
                          .ms_contraction = MSContraction::kMSMR,
                          .time_reversal = ICTimeReversalPolicy::kForce},
            alloc),
        ArrayError);

    // Negative test 3: Non-closed model subset {0, 2} missing partners {1, 3}.
    const std::array<std::size_t, 2> open_sub{0, 2};
    const auto ref_sub = ref4.Subset(open_sub, ints, alloc);
    const auto audit_sub = ICAuditTimeReversal<C>(ints, ref_sub, alloc);
    EXPECT_FALSE(audit_sub.state_sewing_valid);
    EXPECT_FALSE(audit_sub.rdm_pairing_valid);
    EXPECT_THROW(
        (void)RunNEVPT2<C>(
            ints, ref_sub,
            NEVPT2Options{.method = NEVPT2Method::kMS,
                          .ms_contraction = MSContraction::kMSMR,
                          .time_reversal = ICTimeReversalPolicy::kForce},
            alloc),
        ArrayError);

    // Negative test 4: Nonmonomial sewing (rotate (0,2) while leaving partners
    // (1,3) unrotated, so model space is still Theta-closed but Theta|0'> is a
    // nontrivial superposition of |1'> and |3'>).
    const double c45 = std::cos(0.42), s45 = std::sin(0.42);
    const std::array<C, 16> u_nm{C(c45), C(0), C(s45),  C(0), C(0),   C(1),
                                 C(0),   C(0), -C(s45), C(0), C(c45), C(0),
                                 C(0),   C(0), C(0),    C(1)};
    const auto ref_nm =
        ref4.RotateStates(NDArray<const C, 2>(u_nm, {4, 4}), ints, alloc);
    const auto audit_nm = ICAuditTimeReversal<C>(ints, ref_nm, alloc);
    EXPECT_FALSE(audit_nm.state_sewing_valid);
    EXPECT_THROW(
        (void)RunNEVPT2<C>(
            ints, ref_nm,
            NEVPT2Options{.method = NEVPT2Method::kMS,
                          .ms_contraction = MSContraction::kMSMR,
                          .time_reversal = ICTimeReversalPolicy::kForce},
            alloc),
        ArrayError);
  }

  // 2. Negative test 1: TR-breaking complex Hamiltonian -> audit MUST disable
  //    TR, kAuto MUST fall back safely, and kForce MUST throw!
  {
    auto ints_brk = make_complex_tr_ham(0.15);
    const auto [evals, evecs] = solve_active_fci(ints_brk, 5);
    const auto dim = evals.Size();
    ICReference<C> ref_brk;
    ref_brk.n_active = na;
    ref_brk.n_act_elec = 5;
    ref_brk.n_states = 2;
    ref_brk.ci_dim = dim;
    ref_brk.sa_weights = AllocateSolverBuffer<double>(alloc, 2);
    ref_brk.sa_weights.Data()[0] = 0.5;
    ref_brk.sa_weights.Data()[1] = 0.5;
    ref_brk.ci_vectors = AllocateSolverBuffer<C>(alloc, 2 * dim);
    for (std::size_t s = 0; s < 2; ++s) {
      for (std::size_t d = 0; d < dim; ++d) {
        ref_brk.ci_vectors.Data()[s * dim + d] = evecs.Data()[d * dim + s];
      }
    }
    ref_brk.SetActiveKramersAction(act_p, act_k, alloc);
    ref_brk.PopulateReferenceHamiltonian(ints_brk, alloc);
    ints_brk.UpdateFock(NDArray<const C, 2>(ref_brk.sa_rdm1.Span(), {na, na}),
                        alloc);

    const auto audit_brk = ICAuditTimeReversal<C>(ints_brk, ref_brk, alloc);
    EXPECT_FALSE(audit_brk.hamiltonian_tr_valid);
    EXPECT_FALSE(audit_brk.derived_operator_valid);
    EXPECT_THROW(
        (void)RunNEVPT2<C>(
            ints_brk, ref_brk,
            NEVPT2Options{.method = NEVPT2Method::kMS,
                          .ms_contraction = MSContraction::kMSMR,
                          .time_reversal = ICTimeReversalPolicy::kForce},
            alloc),
        ArrayError);
    const auto r_off =
        RunNEVPT2<C>(ints_brk, ref_brk,
                     NEVPT2Options{.method = NEVPT2Method::kMS,
                                   .ms_contraction = MSContraction::kMSMR,
                                   .time_reversal = ICTimeReversalPolicy::kOff},
                     alloc);
    const auto r_auto = RunNEVPT2<C>(
        ints_brk, ref_brk,
        NEVPT2Options{.method = NEVPT2Method::kMS,
                      .ms_contraction = MSContraction::kMSMR,
                      .time_reversal = ICTimeReversalPolicy::kAuto},
        alloc);
    EXPECT_EQ(r_auto.profile.rdm_generation_count, 3UZ);
    for (std::size_t i = 0; i < 2; ++i) {
      EXPECT_NEAR(r_auto.total_energies.Data()[i],
                  r_off.total_energies.Data()[i], 1e-11);
    }
  }

  // 3. Even-electron CAS(4e, 6s) non-degenerate self-partner state (Theta^2 =
  // +1).
  {
    auto ints = make_complex_tr_ham(0.0);
    const auto [evals, evecs] = solve_active_fci(ints, 4);
    const auto dim = evals.Size();
    ICReference<C> ref1;
    ref1.n_active = na;
    ref1.n_act_elec = 4;
    ref1.n_states = 1;
    ref1.ci_dim = dim;
    ref1.sa_weights = AllocateSolverBuffer<double>(alloc, 1);
    ref1.sa_weights.Data()[0] = 1.0;
    ref1.ci_vectors = AllocateSolverBuffer<C>(alloc, dim);
    for (std::size_t d = 0; d < dim; ++d) {
      ref1.ci_vectors.Data()[d] = evecs.Data()[d * dim + 0];
    }
    ref1.SetActiveKramersAction(act_p, act_k, alloc);
    ref1.PopulateReferenceHamiltonian(ints, alloc);
    ints.UpdateFock(NDArray<const C, 2>(ref1.sa_rdm1.Span(), {na, na}), alloc);
    const auto audit = ICAuditTimeReversal<C>(ints, ref1, alloc);
    EXPECT_TRUE(audit.derived_operator_valid);
    EXPECT_EQ(audit.state_partner.Data()[0], 0UZ);
    const auto r_off =
        RunNEVPT2<C>(ints, ref1,
                     NEVPT2Options{.method = NEVPT2Method::kSS,
                                   .time_reversal = ICTimeReversalPolicy::kOff},
                     alloc);
    const auto r_auto = RunNEVPT2<C>(
        ints, ref1,
        NEVPT2Options{.method = NEVPT2Method::kSS,
                      .time_reversal = ICTimeReversalPolicy::kForce},
        alloc);
    EXPECT_NEAR(r_auto.total_energies.Data()[0], r_off.total_energies.Data()[0],
                1e-11);
  }
}

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
static void ReportNativeUCColumn(const ExecutionContext& context,
                                 ICSector sector,
                                 const NEVPT2MPSColumnReport& report,
                                 double error) {
  if (context.Rank() == 0 && std::getenv("AUTOQC_BIGSITE_PROFILE")) {
    msg::println(
        "UC-NEVPT2 {} mpo={:.6f} sweep={:.6f} audit={:.6f} cross={:.6f} "
        "last_io={:.6f} last_mpi={:.6f} last_stack={} scratch={} "
        "sweeps={} M={} residual={:.3e} oracle_error={:.3e}",
        ICSectorName(sector), report.mpo_seconds, report.sweep_seconds,
        report.residual_seconds, report.expectation_seconds,
        report.last_sweep_partition_io_seconds,
        report.last_sweep_native_mpi_seconds,
        report.last_sweep_stack_peak_bytes, report.workspace_peak_bytes,
        report.sweeps, report.bond_dimension, report.global_residual, error);
  }
}

// The Q projector is independent of native site and Wick indexing.
template <LapackScalar T, class System>
static auto NEVPT2FullResponse(const System& system, std::size_t root,
                               int holes, int particles, double shift,
                               std::span<const T> fock) {
  constexpr bool spinor = std::same_as<System, L0SpinorSystem>;
  constexpr auto capacity = spinor ? 1UZ : 2UZ;
  const auto& state = system.cas_states[root];
  const auto d = system.full_space.Dim();
  const auto ni = capacity * system.dims.n_inactive;
  const auto na = capacity * system.dims.n_active;
  const auto inactive = (1U << ni) - 1U;
  std::vector<T> source(d), trial(d), image(d);
  system.ApplyHamiltonianAdd(state, source);
  std::vector<std::size_t> q;
  for (auto i = 0UZ; i < d; ++i) {
    const auto occupation = system.full_space.dets[i];
    if (as<int>(ni) - std::popcount(occupation & inactive) == holes &&
        std::popcount(occupation >> (ni + na)) == particles) {
      q.push_back(i);
    }
  }
  const auto m = q.size();
  std::vector<T> matrix(m * m), response(m);
  for (auto j = 0UZ; j < m; ++j) {
    trial[q[j]] = T{1};
    std::ranges::fill(image, T{});
    if constexpr (spinor) {
      L0ApplySpinorDyallAdd(system, fock, trial, image);
    } else {
      L0ApplyScalarDyallAdd(system, fock, trial, image);
    }
    trial[q[j]] = T{};
    for (auto i = 0UZ; i < m; ++i) {
      matrix[j * m + i] = image[q[i]];
    }
    matrix[j * m + j] += shift - system.cas_energies[root];
    response[j] = -source[q[j]];
  }
  std::vector<int> pivots(m);
  ArrayRequire(LapackSolve(as<int>(m), 1, matrix.data(), response.data(),
                           pivots.data()) == 0,
               ArrayErrorCode::kBackend);
  T coupling{};
  double overlap = 0.;
  for (auto j = 0UZ; j < m; ++j) {
    coupling += ArrayConjugate(source[q[j]]) * response[j];
    overlap += std::norm(response[j]);
  }
  return std::pair{coupling, overlap};
}

static auto NEVPT2FullSpinorResponse(const L0SpinorSystem& system, int holes,
                                     int particles, double shift) {
  const auto& state = system.cas_states[0];
  const auto fock = system.ComputeFock(system.ComputeDenseRDM(1, state, state));
  return NEVPT2FullResponse<L0SpinorSystem::T>(system, 0, holes, particles,
                                               shift, fock);
}

static void CheckNativeFourElectronResponse(
    bool uncontracted,
    NEVPT2SemiInternalSolver layout = NEVPT2SemiInternalSolver::kMPS,
    int two_site_sweeps = 0) {
  using T = L0SpinorSystem::T;
  Runtime runtime(RuntimeOptions{.use_mpi = NEVPT2TestUseMpi(),
                                 .topology = {.max_ranks_per_node = 2,
                                              .node_threads = 4,
                                              .node_memory_bytes = 2UZ << 30}});
  ExecutionContext context(runtime);
  const auto scratch = ICMRTestScratch(context, "nevpt2-native-");
  const auto shared = scratch / "mps";
  const auto local = scratch / ("operators-" + std::to_string(context.Rank()));
  context.Validate([&] {
    if (context.Rank() == 0) {
      ArrayRequire(std::filesystem::create_directories(shared));
    }
  });
  context.Validate(
      [&] { ArrayRequire(std::filesystem::create_directories(local)); });
  {
    const auto system = L0SpinorSystem::CreateRandom(2, 6, 2, 4);
    auto dims = system.dims;
    dims.n_active_electrons = system.n_act_elec;
    const auto n = dims.Total();
    const auto na = dims.n_active;
    const auto allocator = SystemAllocator();
    const auto ints = ICMOIntegrals<T>::FromExplicitMO(
        dims, system.e_nuc, NDArray<const T, 2>(system.h1, {n, n}),
        NDArray<const T, 4>(system.v_phys, {n, n, n, n}),
        ICIntegralDemand::kNEVPT2, allocator);
    constexpr auto a = MROrbitalDomain::kActive;
    const auto g = ints.ERIBlock(a, a, a, a);
    auto chem = AllocateSolverBuffer<T>(allocator, g.Size());
    const NDArray<T, 4> chemists(chem.Span(), {na, na, na, na});
    for (auto i = 0UZ; i < na; ++i) {
      for (auto j = 0UZ; j < na; ++j) {
        for (auto k = 0UZ; k < na; ++k) {
          for (auto l = 0UZ; l < na; ++l) {
            chemists.At({i, j, k, l}) = T{.5} * g.At({i, k, j, l});
          }
        }
      }
    }
    const auto directory = shared.string();
    DMRGResponseSolver<T> solver(local.string(), allocator, 512UZ << 20,
                                 {.stack_bytes = 128UZ << 20,
                                  .bond_dimension = 64,
                                  .sweeps = 10,
                                  .threads = 1,
                                  .energy_tolerance = 1e-13,
                                  .davidson_tolerance = 1e-24,
                                  .cutoff = 0.,
                                  .mps_directory = directory},
                                 &context);
    const std::array orbitals{0UZ, 1UZ, 2UZ, 3UZ, 4UZ, 5UZ};
    std::array<double, 1> energy{};
    solver.SolveInto(CIHamiltonianView<T>{{{BasisDigest{1},
                                            AoRepresentation::kSpherical, na},
                                           {BasisDigest{2}, 1},
                                           {BasisDigest{3}, 1},
                                           orbitals},
                                          ints.OneBodyBlock(a, a),
                                          chemists.AsConst(),
                                          4,
                                          ints.e_closed,
                                          CIOrbitalLayout::kSpinOrbital},
                     energy);
    const auto generation = solver.CaptureAcceptedMPSVersion();
    const auto token =
        solver.BorrowLifetime(allocator, std::shared_ptr<const void>{});
    const std::array<DMRGStateRoot, 1> rows{};
    using Density = DMRGTransitionSource<DMRGResponseSolver<T>, 1>;
    ICReference<T> ref;
    ref.n_states = 1;
    ref.n_active = na;
    ref.n_act_elec = 4;
    const auto rank_limit = uncontracted ? 2UZ : 3UZ;
    ref.rdm_rank_limit = rank_limit;
    ref.native_coefficients = AllocateSolverBuffer<T>(allocator, 1);
    ref.native_coefficients.Data()[0] = T{1};
    ref.sa_weights = AllocateSolverBuffer<double>(allocator, 1);
    ref.sa_weights.Data()[0] = 1.;
    ref.source = std::allocate_shared<Density>(
        ResourceAllocator<Density>(allocator), solver, context, token,
        generation, rows, 1, na, allocator,
        ICNativeRDMCache{.rank_limit = rank_limit});
    ref.PopulateReferenceHamiltonian(ints, allocator, &context);
    constexpr double shift = .15;
    const ICNativeMPSView<T> native{&solver, token, generation, rows};
    if (uncontracted) {
      const std::array eps_i{-1.9, -1.5}, eps_e{1.2, 1.7};
      std::vector<T> fock(n * n);
      for (auto p = 0UZ; p < eps_i.size(); ++p) {
        fock[p * n + p] = eps_i[p];
      }
      for (auto p = 0UZ; p < eps_e.size(); ++p) {
        const auto q = n - eps_e.size() + p;
        fock[q * n + q] = eps_e[p];
      }
      constexpr std::array holes{2, 1, 2, 0, 2, 1, 0, 1};
      constexpr std::array particles{2, 2, 1, 2, 0, 1, 1, 0};
      const auto responses = NEVPT2SolveNativeClasses<T, 8>(
          ints, ref, eps_i, eps_e,
          NEVPT2Options{.shift = shift,
                        .semi_internal_solver = layout,
                        .mps_response = {.two_site_sweeps = two_site_sweeps}},
          &context, allocator, 128UZ << 20);
      const auto profile = ref.source->Profile();
      EXPECT_EQ(profile.native_rank_requests[3], 0UZ);
      EXPECT_EQ(profile.native_rank_requests[4], 0UZ);
      EXPECT_THROW(ref.ComputeRDM(0, 0, 3, allocator, &context), ArrayError);
      EXPECT_EQ(ref.source->Profile().cache_hits, profile.cache_hits);
      for (auto k = 0UZ; k < kICExternalSectors.size(); ++k) {
        SCOPED_TRACE(ICSectorName(kICExternalSectors[k]));
        const auto oracle = NEVPT2FullResponse<T>(system, 0, holes[k],
                                                  particles[k], shift, fock);
        const auto& response = responses[k];
        EXPECT_GT(std::abs(oracle.first), 1e-7);
        EXPECT_LT(std::abs(response.coupling.Data()[0] - oracle.first), 1e-10);
        EXPECT_NEAR(response.overlap.Data()[0].real(), oracle.second, 1e-10);
        EXPECT_LT(std::abs(response.functional_defect.Data()[0]), 1e-10);
        const auto& report = response.columns.Data()[0];
        ReportNativeUCColumn(
            context, kICExternalSectors[k], report,
            std::abs(response.coupling.Data()[0] - oracle.first));
        EXPECT_EQ(report.one_site_sweeps > 0, two_site_sweeps > 0);
        EXPECT_LT(report.reference_residual, 1e-10);
        EXPECT_LE(report.global_residual, 5e-13 + 1e-8 * report.source_norm);
      }
    } else {
      const std::array oracle{NEVPT2FullSpinorResponse(system, 0, 1, shift),
                              NEVPT2FullSpinorResponse(system, 1, 0, shift)};
      const std::array phases{T{1.}, T{0., 1.}};
      const NDArray<const T, 2> models(phases, {2, 1});
      const std::array active_energies{energy[0] - ints.e_closed,
                                       energy[0] - ints.e_closed};
      const std::array columns{0UZ, 1UZ};
      const std::array external_energies{2., 3.};
      const NEVPT2SemiInternalProblem<T> shared_response{ints, ICSector::kAAAV,
                                                         external_energies};
      for (const auto backend : {NEVPT2SemiInternalSolver::kMPS,
                                 NEVPT2SemiInternalSolver::kBigSiteMPS}) {
        if (!NEVPT2HasMPSBackend(backend)) {
          continue;
        }
        const auto result =
            RunNEVPT2(ints, ref,
                      NEVPT2Options{.storage = NEVPT2Storage::kInCore,
                                    .shift = shift,
                                    .semi_internal_solver = backend},
                      allocator, &context);
        EXPECT_EQ(result.native_rank4_requests, 0UZ);
        for (auto c = 0UZ; c < oracle.size(); ++c) {
          ASSERT_GT(std::abs(oracle[c].first), 1e-6);
          EXPECT_LT(std::abs(result.semi_internal[c].coupling.Data()[0] -
                             oracle[c].first),
                    1e-10);
          EXPECT_NEAR(result.semi_internal[c].overlap.Data()[0].real(),
                      oracle[c].second, 1e-10);
          const auto& report = result.semi_internal[c].columns.Data()[0];
          EXPECT_LE(report.global_residual, 5e-13 + 1e-8 * report.source_norm);
          EXPECT_GE(report.last_sweep_partition_io_seconds, 0.);
          if (context.Size() > 1) {
            EXPECT_GT(report.last_sweep_native_mpi_seconds, 0.);
          } else {
            EXPECT_EQ(report.last_sweep_native_mpi_seconds, 0.);
          }
        }
        const auto phased = NEVPT2NativeMPSClass<T>(
            shared_response, native, models, active_energies, columns, shift,
            {}, context, allocator, 128UZ << 20, backend);
        ASSERT_GT(std::abs(phased.coupling.Data()[0]), 1e-6);
        ASSERT_GT(phased.overlap.Data()[0].real(), 0.);
        for (auto i = 0UZ; i < columns.size(); ++i) {
          for (auto j = 0UZ; j < columns.size(); ++j) {
            const auto k = i * columns.size() + j;
            const auto phase = std::conj(phases[i]) * phases[j];
            EXPECT_LT(std::abs(phased.coupling.Data()[k] -
                               phase * phased.coupling.Data()[0]),
                      1e-10);
            EXPECT_LT(std::abs(phased.overlap.Data()[k] -
                               phase * phased.overlap.Data()[0]),
                      1e-10);
            EXPECT_LT(std::abs(phased.functional_defect.Data()[k]), 1e-10);
          }
          if (context.Size() == 2 && context.NodeSize() == 2) {
            EXPECT_EQ(phased.columns.Data()[i].last_sweep_native_mpi_seconds,
                      0.);
          }
        }
      }
    }
    EXPECT_TRUE(solver.MatchesAcceptedMPSVersion(context, generation));
  }
  context.Validate([&] {
    if (context.Rank() == 0) {
      std::filesystem::remove_all(scratch);
    }
  });
  context.Close();
  runtime.Shutdown();
}

TEST(NEVPT2, NativeFourElectronHybrid) {
  CheckNativeFourElectronResponse(false);
}

TEST(NEVPT2, NativeFourElectronUncontracted) {
  CheckNativeFourElectronResponse(true);
}
#ifdef _USE_BIG_SITE
TEST(NEVPT2, NativeBigSiteSpinorUncontracted) {
  CheckNativeFourElectronResponse(true, NEVPT2SemiInternalSolver::kBigSiteMPS);
  CheckNativeFourElectronResponse(true, NEVPT2SemiInternalSolver::kBigSiteMPS,
                                  4);
}
#endif

TEST(NEVPT2, PhysicalNativeIntegralViewUsesExternalProducer) {
  const auto check = []<class System>(const System& system) {
    constexpr bool spinor = std::same_as<System, L0SpinorSystem>;
    using T = std::conditional_t<spinor, std::complex<double>, double>;
    const auto n = system.dims.Total();
    const auto ne = system.dims.n_external;
    const auto start = n - ne;
    const auto& raw = [&]() -> const auto& {
      if constexpr (spinor) {
        return system.v_phys;
      } else {
        return system.g_chem;
      }
    }();
    const NDArray<const T, 4> eri(raw, {n, n, n, n});
    const auto allocator = SystemAllocator();
    const auto ints = ICMOIntegrals<T>::FromExplicitMO(
        system.dims, system.e_nuc, NDArray<const T, 2>(system.h1, {n, n}), eri,
        ICIntegralDemand::kMRCISDNoEEEE, allocator);
    const auto frozen = ICMPSUnfoldInactive(ints, allocator);
    auto calls = 0UZ;
    const ICMPSNativeIntegrals native(
        ints, frozen,
        [&](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
          ++calls;
          return eri.At({start + p, start + q, start + r, start + s});
        });
    EXPECT_LT(std::abs(native.e() - decltype(native.e()){system.e_nuc}), 1e-13);
    const auto site = [](std::size_t p) { return as<std::uint16_t>(p); };
    for (auto p = 0UZ; p < n; ++p) {
      for (auto q = 0UZ; q < n; ++q) {
        EXPECT_LT(std::abs(native.t(site(p), site(q)) - system.h1[p * n + q]),
                  1e-13);
        for (auto r = 0UZ; r < n; ++r) {
          for (auto s = 0UZ; s < n; ++s) {
            const auto expected =
                spinor ? T{.5} * eri.At({p, r, q, s}) : eri.At({p, q, r, s});
            EXPECT_EQ(native.v(site(p), site(q), site(r), site(s)), expected);
          }
        }
      }
    }
    EXPECT_EQ(calls, ne * ne * ne * ne);
    const auto check_storage = [&](ICStorage storage) {
      ICExternalLadder<T> ladder(
          ne, allocator, nullptr,
          ICIterationOptions{.storage = storage, .scratch_dir = {}}, 1UZ << 20);
      ladder.Publish([&](std::size_t p, std::size_t q, auto emit) {
        emit([&](std::size_t r, std::size_t s) {
          return eri.At({start + p, start + q, start + r, start + s});
        });
      });
      for (auto p = 0UZ; p < ne; ++p) {
        for (auto q = 0UZ; q < ne; ++q) {
          for (auto r = 0UZ; r < ne; ++r) {
            for (auto s = 0UZ; s < ne; ++s) {
              EXPECT_EQ(ladder.ReadValue(p, q, r, s),
                        eri.At({start + p, start + q, start + r, start + s}));
            }
          }
        }
      }
      ICIterationProfile profile;
      ladder.Finish(profile);
      if (storage == ICStorage::kOutOfCore) {
        EXPECT_GT(profile.eri_read_bytes, 0UZ);
      }
    };
    check_storage(ICStorage::kInCore);
#if defined(AUTOQC_USE_HDF5)
    check_storage(ICStorage::kOutOfCore);
#endif
  };
  check(L0ScalarSystem::CreateRandom(1, 2, 2, 1, 1));
  check(L0SpinorSystem::CreateRandom(2, 3, 3, 2));
}

static void CheckNativeScalarUncontracted(NEVPT2SemiInternalSolver layout,
                                          int two_site_sweeps = 0) {
  Runtime runtime(RuntimeOptions{.use_mpi = NEVPT2TestUseMpi(),
                                 .topology = {.max_ranks_per_node = 2,
                                              .node_threads = 4,
                                              .node_memory_bytes = 1UZ << 30}});
  ExecutionContext context(runtime);
  const auto scratch = ICMRTestScratch(context, "nevpt2-scalar-native-");
  const auto shared = scratch / "mps";
  const auto local = scratch / ("operators-" + std::to_string(context.Rank()));
  context.Validate([&] {
    if (context.Rank() == 0) {
      ArrayRequire(std::filesystem::create_directories(shared));
    }
  });
  context.Validate(
      [&] { ArrayRequire(std::filesystem::create_directories(local)); });
  {
    constexpr auto spectator = 2UZ;
    const auto system =
        L0ScalarSystem::CreateRandom(spectator, 2, spectator, 1, 1);
    const auto n = system.dims.Total();
    auto dims = system.dims;
    dims.n_active_electrons = 2;
    const auto allocator = SystemAllocator();
    const auto ints = ICMOIntegrals<double>::FromExplicitMO(
        dims, system.e_nuc, NDArray<const double, 2>(system.h1, {n, n}),
        NDArray<const double, 4>(system.g_chem, {n, n, n, n}),
        ICIntegralDemand::kNEVPT2, allocator);
    const auto directory = shared.string();
    DMRGResponseSolver<double> solver(local.string(), allocator, 256UZ << 20,
                                      {.stack_bytes = 64UZ << 20,
                                       .bond_dimension = 48,
                                       .sweeps = 10,
                                       .threads = 1,
                                       .energy_tolerance = 1e-13,
                                       .davidson_tolerance = 1e-24,
                                       .cutoff = 0.,
                                       .mps_directory = directory},
                                      &context);
    const std::array orbitals{0UZ, 1UZ};
    constexpr auto a = MROrbitalDomain::kActive;
    std::array<double, 1> energy{};
    solver.SolveInto(
        CIHamiltonianView<double>{
            {{BasisDigest{1}, AoRepresentation::kSpherical, 2},
             {BasisDigest{2}, 1},
             {BasisDigest{3}, 1},
             orbitals},
            ints.OneBodyBlock(a, a),
            ints.ERIBlock(a, a, a, a),
            2,
            ints.e_closed,
            CIOrbitalLayout::kInterleavedSpatial},
        energy, DMRGSector{.twice_spin = 0});
    const auto exact = std::ranges::min_element(
        system.cas_energies, {},
        [&](double e) { return std::abs(e - energy[0]); });
    ASSERT_NEAR(*exact, energy[0], 1e-11);
    const auto root = as<std::size_t>(exact - system.cas_energies.begin());
    const auto generation = solver.CaptureAcceptedMPSVersion();
    const auto token =
        solver.BorrowLifetime(allocator, std::shared_ptr<const void>{});
    const std::array<DMRGStateRoot, 1> rows{};
    const ICNativeMPSView<double> native{&solver, token, generation, rows};
    const auto frozen = ICMPSUnfoldInactive(ints, allocator);
    constexpr std::array inactive{-1.9, -1.65}, external{1.2, 1.5};
    const auto eps_i = std::span(inactive).first(spectator);
    const auto eps_e = std::span(external).first(spectator);
    constexpr std::array coeff{1.};
    std::vector<double> fock(n * n);
    for (auto p = 0UZ; p < spectator; ++p) {
      fock[p * (n + 1)] = eps_i[p];
      fock[(n - spectator + p) * (n + 1)] = eps_e[p];
    }
    constexpr std::array holes{2, 1, 2, 0, 2, 1, 0, 1};
    constexpr std::array particles{2, 2, 1, 2, 0, 1, 1, 0};
    constexpr std::array columns{0UZ};
    for (auto k = 0UZ; k < kICExternalSectors.size(); ++k) {
      SCOPED_TRACE(ICSectorName(kICExternalSectors[k]));
      const auto oracle = NEVPT2FullResponse<double>(system, root, holes[k],
                                                     particles[k], 0., fock);
      const auto response = NEVPT2NativeMPSClass<double>(
          NEVPT2UncontractedProblem<double>{ints, frozen, kICExternalSectors[k],
                                            eps_i, eps_e, 1e-10, 1e-9},
          native, NDArray<const double, 2>(coeff, {1, 1}), energy, columns, 0.,
          {.two_site_sweeps = two_site_sweeps}, context, allocator, 128UZ << 20,
          layout);
      EXPECT_NEAR(response.coupling.Data()[0], oracle.first, 1e-10);
      EXPECT_NEAR(response.overlap.Data()[0], oracle.second, 1e-10);
      const auto& report = response.columns.Data()[0];
      ReportNativeUCColumn(
          context, kICExternalSectors[k], report,
          std::abs(response.coupling.Data()[0] - oracle.first));
      EXPECT_EQ(report.one_site_sweeps > 0, two_site_sweeps > 0);
      EXPECT_LT(report.reference_residual, 1e-10);
      EXPECT_LE(report.global_residual, 5e-13 + 1e-8 * report.source_norm);
    }
  }
  context.Validate([&] {
    if (context.Rank() == 0) {
      std::filesystem::remove_all(scratch);
    }
  });
  context.Close();
  runtime.Shutdown();
}

TEST(NEVPT2, NativeScalarUncontracted) {
  CheckNativeScalarUncontracted(NEVPT2SemiInternalSolver::kMPS);
}
#ifdef _USE_BIG_SITE
TEST(NEVPT2, NativeBigSiteScalarUncontracted) {
  CheckNativeScalarUncontracted(NEVPT2SemiInternalSolver::kBigSiteMPS);
  CheckNativeScalarUncontracted(NEVPT2SemiInternalSolver::kBigSiteMPS, 4);
}
#endif
#endif

}  // namespace autoqc

int main(int argc, char** argv) try {
  const bool use_mpi = autoqc::NEVPT2TestUseMpi();
  autoqc::Runtime runtime(
      autoqc::RuntimeOptions{
          .use_mpi = use_mpi,
          .topology = {.max_ranks_per_node = 2,
                       .node_threads = 4,
                       .node_memory_bytes = 6144UZ * 1024 * 1024}},
      &argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  const auto result = RUN_ALL_TESTS();
  runtime.Shutdown();
  return result;
} catch (const std::exception& error) {
  const std::array<std::string_view, 2> parts{error.what(), "\n"};
  for (const auto part : parts) {
    if (autoqc::msg::write(stderr, part) != part.size()) {
      break;
    }
  }
  return 1;
}
