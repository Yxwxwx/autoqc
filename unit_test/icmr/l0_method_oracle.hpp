#ifndef AUTOQC_UNIT_TEST_ICMR_L0_METHOD_ORACLE_HPP
#define AUTOQC_UNIT_TEST_ICMR_L0_METHOD_ORACLE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include "ci/space.hpp"
#include "ic/equations.hpp"
#include "ic/integrals.hpp"
#include "ic/metric.hpp"
#include "ic/reference.hpp"
#include "icmr/l0_oracle.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "wick/multireference.hpp"

namespace autoqc {

// ============================================================================
// Independent Full-Hilbert-Space L0 Method Oracles (Zero Shared Wick/RDM Code)
// ============================================================================
// Builds literal determinant-space vectors |Phi_alpha> = O_alpha |Psi_I> and
// applies H, H_D, and F directly on Slater determinants to provide a 100%
// independent reference for:
//   - SC-NEVPT2, QD-SC-NEVPT2 (Van Vleck & Bloch)
//   - FIC-NEVPT2, MS-FIC-NEVPT2 (MS-MR & SS-SR)
//   - SS-CASPT2, MS-CASPT2, XMS-CASPT2 (full-Fock & real/imag shift)
//   - FIC-MRCISD (+Q) (single-root & multi-root)

struct L0MethodResult {
  std::vector<double> energies;
  std::vector<double> plus_q_energies;
  std::vector<double> ref_weights;
  std::vector<std::complex<double>> complex_energies;
};

// Apply spinor Dyall Hamiltonian H_D = e_nuc + H_act_full + sum_{i in I} f_ii
// n_i
// + sum_{r in E} f_rr n_r + C_D, where H_D |Psi> = E_CAS |Psi> for CAS states!
// Specifically: H_D = e_closed + H_act_no + sum_{i,j in I} F_ij :a†_i a_j:_I
//                     + sum_{r,s in E} F_rs a†_r a_s!
inline void L0ApplySpinorDyallAdd(const L0SpinorSystem& sys,
                                  std::span<const std::complex<double>> fock,
                                  std::span<const std::complex<double>> ket,
                                  std::span<std::complex<double>> out) {
  using C = std::complex<double>;
  const auto n = sys.dims.Total();
  const auto ni = sys.dims.n_inactive;
  const auto na = sys.dims.n_active;
  const auto ne = sys.dims.n_external;

  // e_closed * ket
  for (std::size_t d = 0; d < ket.size(); ++d) {
    out[d] += sys.e_closed * ket[d];
  }

  // Inactive normal-ordered Fock: sum_{i,j in I} F_ij (a†_i a_j - delta_ij)
  for (std::size_t i = 0; i < ni; ++i) {
    for (std::size_t d = 0; d < ket.size(); ++d) {
      out[d] -= fock[i * n + i] * ket[d];
    }
    for (std::size_t j = 0; j < ni; ++j) {
      const C v = fock[i * n + j];
      if (v != C{}) {
        const std::array c{i}, a{j};
        sys.full_space.ApplyStringAdd(ket, out, c, a, v);
      }
    }
  }
  // External Fock: sum_{r,s in E} F_rs a†_r a_s
  for (std::size_t r = 0; r < ne; ++r) {
    for (std::size_t s = 0; s < ne; ++s) {
      const C v = fock[(ni + na + r) * n + (ni + na + s)];
      if (v != C{}) {
        const std::array c{ni + na + r}, a{ni + na + s};
        sys.full_space.ApplyStringAdd(ket, out, c, a, v);
      }
    }
  }
  // Active core-folded 1-body + 2-body H_act
  for (std::size_t u = 0; u < na; ++u) {
    for (std::size_t v = 0; v < na; ++v) {
      const C val = sys.f_core[(ni + u) * n + (ni + v)];
      if (val != C{}) {
        const std::array c{ni + u}, a{ni + v};
        sys.full_space.ApplyStringAdd(ket, out, c, a, val);
      }
    }
  }
  for (std::size_t u = 0; u < na; ++u) {
    for (std::size_t v = 0; v < na; ++v) {
      if (u != v) {
        for (std::size_t w = 0; w < na; ++w) {
          for (std::size_t x = 0; x < na; ++x) {
            if (w != x) {
              const C val =
                  sys.v_phys[(((ni + u) * n + (ni + v)) * n + (ni + w)) * n +
                             (ni + x)];
              if (val != C{}) {
                const std::array c{ni + u, ni + v}, a{ni + w, ni + x};
                sys.full_space.ApplyStringAdd(ket, out, c, a, C{0.25} * val);
              }
            }
          }
        }
      }
    }
  }
}

// Apply scalar spin-free Dyall Hamiltonian in full determinant space.
inline void L0ApplyScalarDyallAdd(const L0ScalarSystem& sys,
                                  std::span<const double> fock,
                                  std::span<const double> ket,
                                  std::span<double> out) {
  const auto n = sys.dims.Total();
  const auto ni = sys.dims.n_inactive;
  const auto na = sys.dims.n_active;
  const auto ne = sys.dims.n_external;

  for (std::size_t d = 0; d < ket.size(); ++d) {
    out[d] += sys.e_closed * ket[d];
  }

  // Inactive normal-ordered Fock: sum_{i,j in I} F_ij (E_ij - 2 delta_ij)
  for (std::size_t i = 0; i < ni; ++i) {
    for (std::size_t d = 0; d < ket.size(); ++d) {
      out[d] -= 2.0 * fock[i * n + i] * ket[d];
    }
    for (std::size_t j = 0; j < ni; ++j) {
      const double v = fock[i * n + j];
      if (v != 0.0) {
        sys.ApplyEAdd(i, j, ket, out, v);
      }
    }
  }
  // External Fock: sum_{r,s in E} F_rs E_rs
  for (std::size_t r = 0; r < ne; ++r) {
    for (std::size_t s = 0; s < ne; ++s) {
      const double v = fock[(ni + na + r) * n + (ni + na + s)];
      if (v != 0.0) {
        sys.ApplyEAdd(ni + na + r, ni + na + s, ket, out, v);
      }
    }
  }
  // Active core-folded 1-body + 2-body H_act
  for (std::size_t u = 0; u < na; ++u) {
    for (std::size_t v = 0; v < na; ++v) {
      const double val = sys.f_core[(ni + u) * n + (ni + v)];
      if (val != 0.0) {
        sys.ApplyEAdd(ni + u, ni + v, ket, out, val);
      }
    }
  }
  for (std::size_t u = 0; u < na; ++u) {
    for (std::size_t v = 0; v < na; ++v) {
      for (std::size_t w = 0; w < na; ++w) {
        for (std::size_t x = 0; x < na; ++x) {
          const double val =
              sys.g_chem[(((ni + u) * n + (ni + v)) * n + (ni + w)) * n +
                         (ni + x)];
          if (val != 0.0) {
            sys.ApplySmallE2Add(ni + u, ni + v, ni + w, ni + x, ket, out,
                                0.5 * val);
          }
        }
      }
    }
  }
}

// Collect all contracted basis vectors |Phi_alpha> = O_ch |Psi_I> across all
// channels and model states in `states` for spinor or scalar L0 system.
inline std::vector<std::vector<std::complex<double>>>
L0BuildSpinorContractedSpan(
    const L0SpinorSystem& sys,
    std::span<const std::vector<std::complex<double>>> states) {
  std::vector<std::vector<std::complex<double>>> vecs;
  const auto ext = [&](MROrbitalDomain d) {
    return d == MROrbitalDomain::kInactive ? sys.dims.n_inactive
           : d == MROrbitalDomain::kActive ? sys.dims.n_active
                                           : sys.dims.n_external;
  };
  for (const auto& psi : states) {
    for (std::size_t ch = 0; ch < kICSpinorChannelCount; ++ch) {
      const auto& cd = kICSpinorChannels[ch];
      std::array<std::size_t, 4> sh{1, 1, 1, 1};
      std::size_t total = 1;
      for (std::size_t k = 0; k < cd.arity; ++k) {
        sh[k] = ext(cd.domains[k]);
        total *= sh[k];
      }
      std::vector<std::size_t> coords(cd.arity, 0);
      for (std::size_t lin = 0; lin < total; ++lin) {
        std::size_t rem = lin;
        for (std::size_t k = cd.arity; k-- > 0;) {
          coords[k] = rem % sh[k];
          rem /= sh[k];
        }
        auto v = sys.ApplyChannel(ch, coords, psi);
        double nrm = 0.0;
        for (const auto& x : v) {
          nrm += std::norm(x);
        }
        if (nrm > 1e-24) {
          vecs.push_back(std::move(v));
        }
      }
    }
  }
  return vecs;
}

inline std::vector<std::vector<double>> L0BuildScalarContractedSpan(
    const L0ScalarSystem& sys, std::span<const std::vector<double>> states) {
  std::vector<std::vector<double>> vecs;
  const auto ext = [&](MROrbitalDomain d) {
    return d == MROrbitalDomain::kInactive ? sys.dims.n_inactive
           : d == MROrbitalDomain::kActive ? sys.dims.n_active
                                           : sys.dims.n_external;
  };
  for (const auto& psi : states) {
    for (std::size_t ch = 0; ch < kICScalarChannelCount; ++ch) {
      const auto& cd = kICScalarChannels[ch];
      std::array<std::size_t, 4> sh{1, 1, 1, 1};
      std::size_t total = 1;
      for (std::size_t k = 0; k < cd.arity; ++k) {
        sh[k] = ext(cd.domains[k]);
        total *= sh[k];
      }
      std::vector<std::size_t> coords(cd.arity, 0);
      for (std::size_t lin = 0; lin < total; ++lin) {
        std::size_t rem = lin;
        for (std::size_t k = cd.arity; k-- > 0;) {
          coords[k] = rem % sh[k];
          rem /= sh[k];
        }
        auto v = sys.ApplyChannel(ch, coords, psi);
        double nrm = 0.0;
        for (const auto& x : v) {
          nrm += x * x;
        }
        if (nrm > 1e-24) {
          vecs.push_back(std::move(v));
        }
      }
    }
  }
  return vecs;
}

// Orthonormalize an explicit list of Hilbert-space vectors {v_0..v_{N-1}} into
// an orthonormal basis {q_0..q_{R-1}} (via eigendecomposition of Gram matrix).
template <LapackScalar T>
std::vector<std::vector<T>> L0OrthonormalizeSpan(
    std::span<const std::vector<T>> vecs, double threshold,
    Allocator allocator) {
  const auto m = vecs.size();
  if (m == 0) {
    return {};
  }
  const auto dim = vecs[0].size();
  // V has one determinant vector per column. VV† and V†V have the same
  // nonzero spectrum. On the smaller Hilbert side U already spans the range.
  const auto n = std::min(dim, m);
  if (!n) {
    return {};
  }
  auto columns = AllocateSolverBuffer<T>(allocator, ArrayMultiply(dim, m));
  for (auto j = 0UZ; j < m; ++j) {
    ArrayRequire(vecs[j].size() == dim, ArrayErrorCode::kShape);
    for (auto i = 0UZ; i < dim; ++i) {
      columns.Data()[i * m + j] = vecs[j][i];
    }
  }
  const auto v = NDArray<const T, 2>(columns.Span(), {dim, m});
  auto data = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, n));
  NDArray<T, 2> gram(data.Span(), {n, n});
  if (dim < m) {
    MatmulInto(v, v.Adjoint(), gram);
    const auto [values, u] =
        HermitianPartEigenpairs(gram.AsConst(), allocator, allocator);
    ArrayRequire(values.Span().front() >= -1e-9, ArrayErrorCode::kNumeric);
    const auto first =
        as<std::size_t>(std::ranges::upper_bound(values.Span(), threshold) -
                        values.Span().begin());
    std::vector<std::vector<T>> basis(n - first, std::vector<T>(dim));
    for (auto i = 0UZ; i < basis.size(); ++i) {
      for (auto j = 0UZ; j < n; ++j) {
        basis[i][j] = u.Data()[j * n + first + i];
      }
    }
    return basis;
  }
  MatmulInto(v.Adjoint(), v, gram);
  ICMetricOptions mo;
  mo.threshold = threshold;
  mo.negative_tolerance = 1e-9;
  mo.refine_gram = true;
  const auto ms =
      ICMetricSpace<T>::Build(gram.AsConst(), allocator, allocator, mo);
  const auto r = ms.KeptDimension();
  const auto x = ms.Transform();
  std::vector<std::vector<T>> basis(r, std::vector<T>(dim, T{}));
  for (std::size_t p = 0; p < r; ++p) {
    for (std::size_t a = 0; a < m; ++a) {
      const T xa = x.At({a, p});
      if (xa == T{}) {
        continue;
      }
      for (std::size_t d = 0; d < dim; ++d) {
        basis[p][d] += xa * vecs[a][d];
      }
    }
  }
  return basis;
}

// Generic exact Hilbert-space FIC-MRCISD (+Q) oracle on orthonormal external
// basis `ext_basis` and reference states `states`.
template <LapackScalar T, class ApplyH>
L0MethodResult L0SolveMRCISDOracle(std::span<const std::vector<T>> states,
                                   std::span<const std::vector<T>> ext_basis,
                                   ApplyH&& apply_h, Allocator allocator) {
  const auto nm = states.size();
  const auto ne = ext_basis.size();
  const auto nt = nm + ne;
  const auto dim = states[0].size();

  std::vector<const std::vector<T>*> all_vecs;
  all_vecs.reserve(nt);
  for (const auto& s : states) {
    all_vecs.push_back(&s);
  }
  for (const auto& e : ext_basis) {
    all_vecs.push_back(&e);
  }

  std::vector<T> hmat(nt * nt, T{});
  std::vector<T> hv(dim, T{});
  for (std::size_t j = 0; j < nt; ++j) {
    std::fill(hv.begin(), hv.end(), T{});
    apply_h(*all_vecs[j], hv);
    for (std::size_t i = 0; i <= j; ++i) {
      const T val = L0DeterminantSpace::Inner(*all_vecs[i], hv);
      hmat[i * nt + j] = val;
      if (i != j) {
        hmat[j * nt + i] = ArrayConjugate(val);
      }
    }
  }

  std::vector<double> evals(nt, 0.0);
  std::vector<T> evecs(nt * nt, T{});
  const auto ws = EighWorkspace<T>(nt);
  auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
  auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
  auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
  const int info =
      EighInto(NDArray<const T, 2>(hmat, {nt, nt}),
               NDArray<double, 1>(evals, {nt}), NDArray<T, 2>(evecs, {nt, nt}),
               LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
  ArrayRequire(info == 0, ArrayErrorCode::kBackend);

  L0MethodResult out;
  out.energies.assign(evals.begin(), evals.begin() + nm);
  out.ref_weights.resize(nm);
  out.plus_q_energies.resize(nm);
  for (std::size_t r = 0; r < nm; ++r) {
    double c0_sq = 0.0;
    for (std::size_t i = 0; i < nm; ++i) {
      c0_sq += std::norm(evecs[i * nt + r]);
    }
    out.ref_weights[r] = c0_sq;
    T href_exp{};
    for (std::size_t i = 0; i < nm; ++i) {
      for (std::size_t j = 0; j < nm; ++j) {
        href_exp += ArrayConjugate(evecs[i * nt + r]) * hmat[i * nt + j] *
                    evecs[j * nt + r];
      }
    }
    const double e_ref = std::real(href_exp) / c0_sq;
    const double d_e = out.energies[r] - e_ref;
    out.plus_q_energies[r] = out.energies[r] + (1.0 - c0_sq) * d_e;
  }
  return out;
}

// Generic exact Hilbert-space MS-MR PT2 oracle (works identically for
// FIC/MS-FIC-NEVPT2 with H0 = H_D, and SS/XMS-CASPT2 with H0 = F_full!).
// `shift_kind`: 0 = none, 1 = real, 2 = imaginary.
template <LapackScalar T, class ApplyH, class ApplyH0>
L0MethodResult L0SolveMSMRPT2Oracle(std::span<const std::vector<T>> states,
                                    std::span<const std::vector<T>> ext_basis,
                                    ApplyH&& apply_h, ApplyH0&& apply_h0,
                                    int shift_kind, double shift,
                                    Allocator allocator,
                                    bool rotate_model = true) {
  const auto nm = states.size();
  const auto r = ext_basis.size();
  const auto dim = states[0].size();

  // Build H_ref [nm, nm], H0_model [nm, nm], B [r, nm], and A0 [r, r].
  std::vector<T> h_ref(nm * nm, T{}), h0_mod(nm * nm, T{}), b(r * nm, T{}),
      a0(r * r, T{});
  std::vector<T> tmp(dim, T{});
  for (std::size_t j = 0; j < nm; ++j) {
    std::fill(tmp.begin(), tmp.end(), T{});
    apply_h(states[j], tmp);
    for (std::size_t i = 0; i < nm; ++i) {
      h_ref[i * nm + j] = L0DeterminantSpace::Inner(states[i], tmp);
    }
    for (std::size_t p = 0; p < r; ++p) {
      b[p * nm + j] = L0DeterminantSpace::Inner(ext_basis[p], tmp);
    }

    std::fill(tmp.begin(), tmp.end(), T{});
    apply_h0(states[j], tmp);
    for (std::size_t i = 0; i < nm; ++i) {
      h0_mod[i * nm + j] = L0DeterminantSpace::Inner(states[i], tmp);
    }
  }
  for (std::size_t q = 0; q < r; ++q) {
    std::fill(tmp.begin(), tmp.end(), T{});
    apply_h0(ext_basis[q], tmp);
    for (std::size_t p = 0; p <= q; ++p) {
      const T v = L0DeterminantSpace::Inner(ext_basis[p], tmp);
      a0[p * r + q] = v;
      if (p != q) {
        a0[q * r + p] = ArrayConjugate(v);
      }
    }
  }

  // Diagonalize H0_model = U diag(e0) U^H and A0 = Z diag(lam) Z^H!
  std::vector<double> e0(nm, 0.0), lam(r, 0.0);
  std::vector<T> u_mod(nm * nm, T{}), z_ext(r * r, T{});
  if (rotate_model) {
    const auto ws = EighWorkspace<T>(nm);
    auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
    auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
    auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
    ArrayRequire(
        EighInto(NDArray<const T, 2>(h0_mod, {nm, nm}),
                 NDArray<double, 1>(e0, {nm}), NDArray<T, 2>(u_mod, {nm, nm}),
                 LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()}) ==
            0,
        ArrayErrorCode::kBackend);
  } else {
    for (std::size_t j = 0; j < nm; ++j) {
      e0[j] = std::real(h0_mod[j * nm + j]);
      u_mod[j * nm + j] = T{1};
    }
  }
  if (r > 0) {
    const auto ws = EighWorkspace<T>(r);
    auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
    auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
    auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
    ArrayRequire(
        EighInto(NDArray<const T, 2>(a0, {r, r}), NDArray<double, 1>(lam, {r}),
                 NDArray<T, 2>(z_ext, {r, r}),
                 LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()}) ==
            0,
        ArrayErrorCode::kBackend);
  }

  // Rotate B_rot = Z^H * B * U [r, nm] and H_ref_rot = U^H * H_ref * U [nm, nm]
  std::vector<T> bu(r * nm, T{}), b_rot(r * nm, T{}), y_rot(r * nm, T{}),
      ay_rot(r * nm, T{});
  if (r > 0) {
    MatmulInto(NDArray<const T, 2>(b, {r, nm}),
               NDArray<const T, 2>(u_mod, {nm, nm}),
               NDArray<T, 2>(bu, {r, nm}));
    MatmulInto(NDArray<const T, 2>(z_ext, {r, r}).Adjoint(),
               NDArray<const T, 2>(bu, {r, nm}), NDArray<T, 2>(b_rot, {r, nm}));
    for (std::size_t p = 0; p < r; ++p) {
      for (std::size_t k = 0; k < nm; ++k) {
        const double d = lam[p] - e0[k];
        double factor = 0.0;
        if (shift_kind == 0 || shift == 0.0) {
          factor = 1.0 / d;
        } else if (shift_kind == 1) {
          factor = 1.0 / (d + shift);
        } else {
          factor = d / (d * d + shift * shift);
        }
        const T yv = -T(factor) * b_rot[p * nm + k];
        y_rot[p * nm + k] = yv;
        ay_rot[p * nm + k] = T(d) * yv;
      }
    }
  }

  std::vector<T> hu(nm * nm, T{}), h_eff(nm * nm, T{});
  MatmulInto(NDArray<const T, 2>(h_ref, {nm, nm}),
             NDArray<const T, 2>(u_mod, {nm, nm}), NDArray<T, 2>(hu, {nm, nm}));
  MatmulInto(NDArray<const T, 2>(u_mod, {nm, nm}).Adjoint(),
             NDArray<const T, 2>(hu, {nm, nm}), NDArray<T, 2>(h_eff, {nm, nm}));

  for (std::size_t i = 0; i < nm; ++i) {
    for (std::size_t j = 0; j < nm; ++j) {
      T hyll{};
      for (std::size_t p = 0; p < r; ++p) {
        const T bi = b_rot[p * nm + i], bj = b_rot[p * nm + j];
        const T yi = y_rot[p * nm + i], yj = y_rot[p * nm + j];
        const T ri = ay_rot[p * nm + i] + bi;
        const T rj = ay_rot[p * nm + j] + bj;
        hyll += ArrayConjugate(bi) * yj + ArrayConjugate(yi) * bj +
                ArrayConjugate(yi) * rj + ArrayConjugate(ri) * yj;
      }
      h_eff[i * nm + j] += T{0.5} * hyll;
    }
  }

  L0MethodResult out;
  out.energies.assign(nm, 0.0);
  std::vector<T> mvecs(nm * nm, T{});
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

struct EmbeddedSpinorFixture {
  ICMOIntegrals<std::complex<double>> ints;
  ICReference<std::complex<double>> ref;
  std::vector<std::size_t> spatial_groups;
};

// Independently embed a frozen real scalar MO integral set & CI reference
// into interleaved complex spinors (p -> 2p = p_alpha, 2p+1 = p_beta) with
// exact Jordan-Wigner determinant permutation signs.
inline EmbeddedSpinorFixture EmbedScalarToSpinor(
    const ICMOIntegrals<double>& s_ints, const ICReference<double>& s_ref,
    Allocator allocator, ExecutionContext* ctx) {
  using C = std::complex<double>;
  const auto n = s_ints.dims.Total();
  const auto n_i = s_ints.dims.n_inactive;
  const auto n_a = s_ints.dims.n_active;
  const auto n_e = s_ints.dims.n_external;
  const auto ns = 2 * n;

  std::vector<double> g_chem(n * n * n * n, 0.0);
  const std::array doms{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                        MROrbitalDomain::kExternal};
  for (auto d0 : doms) {
    for (auto d1 : doms) {
      for (auto d2 : doms) {
        for (auto d3 : doms) {
          const auto idx = ICMOIntegrals<double>::Block2Index(d0, d1, d2, d3);
          if (!s_ints.has_eri[idx]) {
            continue;
          }
          const auto blk = s_ints.ERIBlock(d0, d1, d2, d3);
          const auto o0 = s_ints.DomainOffset(d0), o1 = s_ints.DomainOffset(d1),
                     o2 = s_ints.DomainOffset(d2), o3 = s_ints.DomainOffset(d3);
          for (std::size_t p = 0; p < blk.shape()[0]; ++p) {
            for (std::size_t q = 0; q < blk.shape()[1]; ++q) {
              for (std::size_t r = 0; r < blk.shape()[2]; ++r) {
                for (std::size_t s = 0; s < blk.shape()[3]; ++s) {
                  g_chem[(((o0 + p) * n + (o1 + q)) * n + (o2 + r)) * n +
                         (o3 + s)] = blk.At({p, q, r, s});
                }
              }
            }
          }
        }
      }
    }
  }
  // Build spinor ICMOIntegrals directly by block (never allocating full ns^4
  // when ns is large, e.g. H2O cc-pVDZ has ns=48!).
  ICMOIntegrals<C> z_ints;
  z_ints.dims = {2 * n_i, 2 * n_a, 2 * n_e};
  z_ints.demand = s_ints.demand;
  z_ints.e_closed = s_ints.e_closed;
  z_ints.f_core = AllocateSolverBuffer<C>(allocator, ns * ns);
  z_ints.fock = AllocateSolverBuffer<C>(allocator, ns * ns);
  std::ranges::fill(z_ints.f_core.Span(), C{});
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      const C v(s_ints.f_core.Span()[p * n + q], 0.0);
      z_ints.f_core.Span()[(2 * p) * ns + (2 * q)] = v;
      z_ints.f_core.Span()[(2 * p + 1) * ns + (2 * q + 1)] = v;
    }
  }
  std::ranges::copy(z_ints.f_core.Span(), z_ints.fock.Span().begin());
  z_ints.InitDeltas(allocator);
  z_ints.RefreshOneBodyBlocks(allocator);

  // Fill antisymmetrized physicists' v[pσ, qτ, rμ, sν] = (pr|qs) δσμ δτν -
  // (ps|qr) δσν δτμ for the same requested blocks as the scalar input.
  for (auto d0 : doms) {
    for (auto d1 : doms) {
      for (auto d2 : doms) {
        for (auto d3 : doms) {
          if (!ICBlockRequired(z_ints.demand, d0, d1, d2, d3)) {
            continue;
          }
          const auto idx = ICMOIntegrals<C>::Block2Index(d0, d1, d2, d3);
          const auto n0 = z_ints.DomainExtent(d0), n1 = z_ints.DomainExtent(d1),
                     n2 = z_ints.DomainExtent(d2), n3 = z_ints.DomainExtent(d3);
          z_ints.eri_blocks[idx] =
              AllocateSolverBuffer<C>(allocator, n0 * n1 * n2 * n3);
          z_ints.has_eri[idx] = true;
          auto out =
              NDArray<C, 4>(z_ints.eri_blocks[idx].Span(), {n0, n1, n2, n3});
          const auto o0 = s_ints.DomainOffset(d0), o1 = s_ints.DomainOffset(d1),
                     o2 = s_ints.DomainOffset(d2), o3 = s_ints.DomainOffset(d3);
          for (std::size_t p = 0; p < n0; ++p) {
            const auto sp_p = o0 + p / 2, sig_p = p % 2;
            for (std::size_t q = 0; q < n1; ++q) {
              const auto sp_q = o1 + q / 2, sig_q = q % 2;
              for (std::size_t r = 0; r < n2; ++r) {
                const auto sp_r = o2 + r / 2, sig_r = r % 2;
                for (std::size_t s = 0; s < n3; ++s) {
                  const auto sp_s = o3 + s / 2, sig_s = s % 2;
                  double val = 0.0;
                  if (sig_p == sig_r && sig_q == sig_s) {
                    val += g_chem[((sp_p * n + sp_r) * n + sp_q) * n + sp_s];
                  }
                  if (sig_p == sig_s && sig_q == sig_r) {
                    val -= g_chem[((sp_p * n + sp_s) * n + sp_q) * n + sp_r];
                  }
                  out.At({p, q, r, s}) = C(val, 0.0);
                }
              }
            }
          }
        }
      }
    }
  }

  // Map scalar product determinants (alpha, beta) -> interleaved spinor
  // determinants with exact inversion sign!
  const CIDeterminantSpace up(n_a, s_ref.n_act_alpha, allocator,
                              kMaxAllocation);
  const CIDeterminantSpace dn(n_a, s_ref.n_act_beta, allocator, kMaxAllocation);
  const CIDeterminantSpace zsp(2 * n_a, s_ref.n_act_elec, allocator,
                               kMaxAllocation);
  const auto n_alpha_dets = up.Dimension();
  const auto n_beta_dets = dn.Dimension();

  ICReference<C> z_ref;
  z_ref.n_active = 2 * n_a;
  z_ref.n_act_elec = s_ref.n_act_elec;
  z_ref.n_states = s_ref.n_states;
  z_ref.ci_dim = zsp.Dimension();
  z_ref.sa_weights = AllocateSolverBuffer<double>(allocator, z_ref.n_states);
  std::ranges::copy(s_ref.sa_weights.Span(), z_ref.sa_weights.Span().begin());
  z_ref.ci_vectors =
      AllocateSolverBuffer<C>(allocator, z_ref.n_states * z_ref.ci_dim);
  std::ranges::fill(z_ref.ci_vectors.Span(), C{});

  auto wa = AllocateSolverBuffer<CIDeterminantSpace::Word>(
      allocator, CIDeterminantSpace::Words(n_a));
  auto wb = AllocateSolverBuffer<CIDeterminantSpace::Word>(
      allocator, CIDeterminantSpace::Words(n_a));
  auto wz = AllocateSolverBuffer<CIDeterminantSpace::Word>(
      allocator, CIDeterminantSpace::Words(2 * n_a));

  for (std::size_t ia = 0; ia < n_alpha_dets; ++ia) {
    up.UnrankInto(ia, wa.Span());
    for (std::size_t ib = 0; ib < n_beta_dets; ++ib) {
      dn.UnrankInto(ib, wb.Span());
      std::ranges::fill(wz.Span(), CIDeterminantSpace::Word{0});
      int sign = 1;
      for (std::size_t p = 0; p < n_a; ++p) {
        const bool has_a = (wa.Span()[p / 64] &
                            (CIDeterminantSpace::Word{1} << (p % 64))) != 0;
        const bool has_b = (wb.Span()[p / 64] &
                            (CIDeterminantSpace::Word{1} << (p % 64))) != 0;
        if (has_a) {
          const auto bit = 2 * p;
          wz.Span()[bit / 64] |= (CIDeterminantSpace::Word{1} << (bit % 64));
          for (std::size_t q = 0; q < p; ++q) {
            if ((wb.Span()[q / 64] &
                 (CIDeterminantSpace::Word{1} << (q % 64))) != 0) {
              sign = -sign;
            }
          }
        }
        if (has_b) {
          const auto bit = 2 * p + 1;
          wz.Span()[bit / 64] |= (CIDeterminantSpace::Word{1} << (bit % 64));
        }
      }
      const auto z_idx = zsp.RankOccupation(wz.Span());
      for (std::size_t s = 0; s < z_ref.n_states; ++s) {
        const double val = s_ref.StateVector(s)[ia * n_beta_dets + ib];
        if (val != 0.0) {
          z_ref.ci_vectors.Span()[s * z_ref.ci_dim + z_idx] +=
              C(as<double>(sign) * val, 0.0);
        }
      }
    }
  }
  z_ref.PopulateReferenceHamiltonian(z_ints, allocator, ctx);

  std::vector<std::size_t> spatial_groups(ns);
  for (std::size_t p = 0; p < n; ++p) {
    spatial_groups[2 * p] = p;
    spatial_groups[2 * p + 1] = p;
  }
  return {std::move(z_ints), std::move(z_ref), std::move(spatial_groups)};
}

}  // namespace autoqc
#endif  // AUTOQC_UNIT_TEST_ICMR_L0_METHOD_ORACLE_HPP
