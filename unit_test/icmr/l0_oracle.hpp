#ifndef AUTOQC_UNIT_TEST_ICMR_L0_ORACLE_HPP
#define AUTOQC_UNIT_TEST_ICMR_L0_ORACLE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "ic/equations.hpp"
#include "ic/spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "wick/multireference.hpp"

#ifdef AUTOQC_TEST_TMP_DIR
#include <chrono>
#include <filesystem>
#include <string>

#include "utils/parallel.hpp"
#endif

namespace autoqc {

#ifdef AUTOQC_TEST_TMP_DIR
// The MPS directory must be visible to every rank in this fixture.
inline std::filesystem::path ICMRTestScratch(ExecutionContext& context,
                                             const char* prefix) {
  auto id = as<std::uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  context.Broadcast(std::span(&id, 1), 0);
  const auto* path = std::getenv("AUTOQC_DMRG_TEST_SCRATCH");
  return std::filesystem::path(path && *path ? path : AUTOQC_TEST_TMP_DIR) /
         (prefix + std::to_string(id));
}
#endif

// ============================================================================
// Independent Explicit Slater-Determinant Hilbert-Space L0 Oracle
// ============================================================================
// Zero shared Wick algebra or production RDM code: every operator acts
// directly on bitmask Slater determinants using exact Jordan-Wigner fermion
// rules.

struct L0DeterminantSpace {
  std::size_t n_orb = 0;
  std::size_t n_elec = 0;
  std::vector<std::uint32_t> dets;
  std::vector<int> det_to_index;  // size 1 << n_orb, -1 if not in space

  static L0DeterminantSpace BuildFull(std::size_t n_orb, std::size_t n_elec) {
    ArrayRequire(n_orb <= 20 && n_elec <= n_orb, ArrayErrorCode::kShape);
    L0DeterminantSpace sp;
    sp.n_orb = n_orb;
    sp.n_elec = n_elec;
    sp.det_to_index.assign(1UZ << n_orb, -1);
    const std::uint32_t limit = 1u << n_orb;
    for (std::uint32_t mask = 0; mask < limit; ++mask) {
      if (as<std::size_t>(std::popcount(mask)) == n_elec) {
        sp.det_to_index[mask] = as<int>(sp.dets.size());
        sp.dets.push_back(mask);
      }
    }
    return sp;
  }

  // Exact spin-conserving full space for spatial orbitals (p_alpha = 2*p,
  // p_beta = 2*p+1).
  static L0DeterminantSpace BuildSpinConserving(std::size_t n_spatial,
                                                std::size_t n_alpha,
                                                std::size_t n_beta) {
    const std::size_t n_so = 2 * n_spatial;
    ArrayRequire(n_so <= 20 && n_alpha <= n_spatial && n_beta <= n_spatial,
                 ArrayErrorCode::kShape);
    L0DeterminantSpace sp;
    sp.n_orb = n_so;
    sp.n_elec = n_alpha + n_beta;
    sp.det_to_index.assign(1UZ << n_so, -1);
    const std::uint32_t limit = 1u << n_so;
    constexpr std::uint32_t kAlphaMask = 0x55555555u;
    constexpr std::uint32_t kBetaMask = 0xAAAAAAAAu;
    for (std::uint32_t mask = 0; mask < limit; ++mask) {
      if (as<std::size_t>(std::popcount(mask & kAlphaMask)) == n_alpha &&
          as<std::size_t>(std::popcount(mask & kBetaMask)) == n_beta) {
        sp.det_to_index[mask] = as<int>(sp.dets.size());
        sp.dets.push_back(mask);
      }
    }
    return sp;
  }

  std::size_t Dim() const {
    return dets.size();
  }

  static std::pair<std::uint32_t, int> Annihilate(std::uint32_t mask,
                                                  std::size_t p) {
    const std::uint32_t bit = 1u << p;
    if ((mask & bit) == 0) {
      return {0u, 0};
    }
    const int sign = (std::popcount(mask & (bit - 1u)) & 1) != 0 ? -1 : 1;
    return {mask ^ bit, sign};
  }

  static std::pair<std::uint32_t, int> Create(std::uint32_t mask,
                                              std::size_t p) {
    const std::uint32_t bit = 1u << p;
    if ((mask & bit) != 0) {
      return {0u, 0};
    }
    const int sign = (std::popcount(mask & (bit - 1u)) & 1) != 0 ? -1 : 1;
    return {mask ^ bit, sign};
  }

  template <class KetRange, class OutRange>
  void ApplyStringAdd(const KetRange& ket, OutRange& out,
                      std::span<const std::size_t> creators,
                      std::span<const std::size_t> annihilators,
                      std::remove_cvref_t<decltype(out[0])> scale =
                          std::remove_cvref_t<decltype(out[0])>{1}) const {
    using T = std::remove_cvref_t<decltype(out[0])>;
    for (std::size_t idx = 0; idx < dets.size(); ++idx) {
      const T coeff = ket[idx];
      if (coeff == T{}) {
        continue;
      }
      std::uint32_t m = dets[idx];
      int sign = 1;
      for (std::size_t j = 0; j < annihilators.size(); ++j) {
        auto [nm, s] = Annihilate(m, annihilators[j]);
        if (s == 0) {
          sign = 0;
          break;
        }
        m = nm;
        sign *= s;
      }
      if (sign == 0) {
        continue;
      }
      for (std::size_t j = creators.size(); j-- > 0;) {
        auto [nm, s] = Create(m, creators[j]);
        if (s == 0) {
          sign = 0;
          break;
        }
        m = nm;
        sign *= s;
      }
      if (sign == 0) {
        continue;
      }
      const int target = det_to_index[m];
      ArrayRequire(target >= 0, ArrayErrorCode::kBounds);
      out[as<std::size_t>(target)] += scale * as<double>(sign) * coeff;
    }
  }

  template <class BraRange, class KetRange>
  static auto Inner(const BraRange& bra, const KetRange& ket) {
    using T = std::remove_cvref_t<decltype(ket[0])>;
    T acc{};
    for (std::size_t i = 0; i < bra.size(); ++i) {
      if constexpr (std::same_as<T, std::complex<double>>) {
        acc += std::conj(bra[i]) * ket[i];
      } else {
        acc += bra[i] * ket[i];
      }
    }
    return acc;
  }

  template <class KetRange, class OutRange, class H1Range>
  void ApplyOneBodyAdd(const KetRange& ket, OutRange& out,
                       std::size_t n_orb_mat, const H1Range& h1,
                       std::remove_cvref_t<decltype(out[0])> scale =
                           std::remove_cvref_t<decltype(out[0])>{1}) const {
    using T = std::remove_cvref_t<decltype(out[0])>;
    for (std::size_t p = 0; p < n_orb_mat; ++p) {
      for (std::size_t q = 0; q < n_orb_mat; ++q) {
        const T val = h1[p * n_orb_mat + q];
        if (val == T{}) {
          continue;
        }
        const std::array c{p}, a{q};
        ApplyStringAdd(ket, out, c, a, scale * val);
      }
    }
  }

  template <class KetRange, class OutRange, class VRange>
  void ApplyTwoBodyPhysAntisymAdd(const KetRange& ket, OutRange& out,
                                  std::size_t n_orb_mat, const VRange& v_phys,
                                  std::remove_cvref_t<decltype(out[0])> scale =
                                      std::remove_cvref_t<decltype(out[0])>{
                                          1}) const {
    using T = std::remove_cvref_t<decltype(out[0])>;
    const auto n = n_orb_mat;
    const T factor = scale * T{0.25};
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        if (p == q) {
          continue;
        }
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            if (r == s) {
              continue;
            }
            const T val = v_phys[((p * n + q) * n + r) * n + s];
            if (val == T{}) {
              continue;
            }
            const std::array c{p, q}, a{r, s};
            ApplyStringAdd(ket, out, c, a, factor * val);
          }
        }
      }
    }
  }
};

// ============================================================================
// L0 Complex Hermitian Spinor Model System
// ============================================================================

struct L0SpinorSystem {
  using T = std::complex<double>;
  ICSpaceDimensions dims{};
  std::size_t n_act_elec = 0;
  double e_nuc = 0.0;
  std::vector<T> h1;      // [n_mo, n_mo], Hermitian
  std::vector<T> v_phys;  // [n_mo^4], antisymmetrized <pq||rs>
  std::vector<T> f_core;  // [n_mo, n_mo], h1 + sum_{i in I} v[p,i,q,i]
  double e_closed = 0.0;
  L0DeterminantSpace full_space;
  std::vector<std::size_t> cas_det_indices;  // indices in full_space
  std::vector<double> cas_energies;
  std::vector<std::vector<T>> cas_states;  // full-space state vectors

  // Deterministic pseudo-random complex Hermitian spinor Hamiltonian.
  static L0SpinorSystem CreateRandom(std::size_t n_i, std::size_t n_a,
                                     std::size_t n_e, std::size_t n_act_e,
                                     std::uint64_t seed = 0x51a07c23ULL,
                                     double offdiag_scale = 0.12,
                                     double two_body_scale = 0.08) {
    L0SpinorSystem sys;
    sys.dims = {n_i, n_a, n_e};
    sys.n_act_elec = n_act_e;
    sys.e_nuc = 0.73;
    const auto n = sys.dims.Total();
    ArrayRequire(n <= 12 && n_act_e <= n_a, ArrayErrorCode::kShape);

    auto next_u64 = [&]() -> std::uint64_t {
      seed ^= seed << 13;
      seed ^= seed >> 7;
      seed ^= seed << 17;
      return seed;
    };
    auto rand_real = [&]() -> double {
      return (as<double>(next_u64() & 0xFFFFFFFFULL) /
                  as<double>(0xFFFFFFFFULL) -
              0.5) *
             2.0;
    };

    sys.h1.assign(n * n, T{});
    for (std::size_t p = 0; p < n; ++p) {
      double diag = 0.0;
      if (p < n_i) {
        diag = -2.2 + 0.25 * as<double>(p);
      } else if (p < n_i + n_a) {
        diag = -0.35 + 0.18 * as<double>(p - n_i);
      } else {
        diag = 1.45 + 0.31 * as<double>(p - n_i - n_a);
      }
      sys.h1[p * n + p] = T{diag, 0.0};
      for (std::size_t q = p + 1; q < n; ++q) {
        const T val(offdiag_scale * rand_real(), offdiag_scale * rand_real());
        sys.h1[p * n + q] = val;
        sys.h1[q * n + p] = std::conj(val);
      }
    }

    // Build antisymmetrized Hermitian v_phys[p,q,r,s] = <pq||rs> from a
    // Hermitian pair-pair matrix M[(p<q), (r<s)].
    const std::size_t n_pairs = n * (n - 1) / 2;
    std::vector<T> pair_mat(n_pairs * n_pairs, T{});
    for (std::size_t a = 0; a < n_pairs; ++a) {
      pair_mat[a * n_pairs + a] =
          T{two_body_scale * (0.6 + 0.4 * rand_real()), 0.0};
      for (std::size_t b = a + 1; b < n_pairs; ++b) {
        const T val(two_body_scale * rand_real(), two_body_scale * rand_real());
        pair_mat[a * n_pairs + b] = val;
        pair_mat[b * n_pairs + a] = std::conj(val);
      }
    }
    auto pair_id = [&](std::size_t p,
                       std::size_t q) -> std::pair<std::size_t, int> {
      if (p == q) {
        return {0, 0};
      }
      if (p < q) {
        return {q * (q - 1) / 2 + p, 1};
      }
      return {p * (p - 1) / 2 + q, -1};
    };
    sys.v_phys.assign(n * n * n * n, T{});
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        const auto [pq, spq] = pair_id(p, q);
        if (spq == 0) {
          continue;
        }
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            const auto [rs, srs] = pair_id(r, s);
            if (srs == 0) {
              continue;
            }
            sys.v_phys[((p * n + q) * n + r) * n + s] =
                as<double>(spq * srs) * pair_mat[pq * n_pairs + rs];
          }
        }
      }
    }

    // Core-folded f_core and e_closed
    sys.f_core = sys.h1;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        T acc{};
        for (std::size_t i = 0; i < n_i; ++i) {
          acc += sys.v_phys[((p * n + i) * n + q) * n + i];
        }
        sys.f_core[p * n + q] += acc;
      }
    }
    T ec{sys.e_nuc, 0.0};
    for (std::size_t i = 0; i < n_i; ++i) {
      ec += sys.h1[i * n + i];
      for (std::size_t j = 0; j < n_i; ++j) {
        ec += 0.5 * sys.v_phys[((i * n + j) * n + i) * n + j];
      }
    }
    sys.e_closed = std::real(ec);

    // Build full FCI space & CAS subspace
    sys.full_space = L0DeterminantSpace::BuildFull(n, n_i + n_act_e);
    const std::uint32_t i_mask = (1u << n_i) - 1u;
    const std::uint32_t e_mask = ((1u << n_e) - 1u) << (n_i + n_a);
    for (std::size_t idx = 0; idx < sys.full_space.Dim(); ++idx) {
      const auto m = sys.full_space.dets[idx];
      if ((m & i_mask) == i_mask && (m & e_mask) == 0u) {
        sys.cas_det_indices.push_back(idx);
      }
    }

    // Diagonalize exact CAS Hamiltonian
    const auto d_cas = sys.cas_det_indices.size();
    std::vector<T> h_cas(d_cas * d_cas, T{});
    std::vector<T> ket(sys.full_space.Dim(), T{}),
        out(sys.full_space.Dim(), T{});
    for (std::size_t j = 0; j < d_cas; ++j) {
      std::fill(ket.begin(), ket.end(), T{});
      std::fill(out.begin(), out.end(), T{});
      ket[sys.cas_det_indices[j]] = T{1.0, 0.0};
      sys.ApplyHamiltonianAdd(ket, out);
      for (std::size_t i = 0; i < d_cas; ++i) {
        h_cas[i * d_cas + j] = out[sys.cas_det_indices[i]];
      }
    }
    sys.cas_energies.assign(d_cas, 0.0);
    std::vector<T> vecs(d_cas * d_cas, T{});
    const auto ws_sz = EighWorkspace<T>(d_cas);
    std::vector<T> ws_s(ws_sz.scalar, T{});
    std::vector<double> ws_r(ws_sz.real, 0.0);
    std::vector<int> ws_i(ws_sz.integer, 0);
    const int info = EighInto(NDArray<const T, 2>(h_cas, {d_cas, d_cas}),
                              NDArray<double, 1>(sys.cas_energies, {d_cas}),
                              NDArray<T, 2>(vecs, {d_cas, d_cas}),
                              LapackWorkspace<T>{ws_s, ws_r, ws_i});
    ArrayRequire(info == 0, ArrayErrorCode::kBackend);
    sys.cas_states.resize(d_cas);
    for (std::size_t r = 0; r < d_cas; ++r) {
      sys.cas_states[r].assign(sys.full_space.Dim(), T{});
      for (std::size_t i = 0; i < d_cas; ++i) {
        sys.cas_states[r][sys.cas_det_indices[i]] = vecs[i * d_cas + r];
      }
    }
    return sys;
  }

  void ApplyHamiltonianAdd(std::span<const T> ket, std::span<T> out,
                           bool include_e_nuc = true) const {
    const auto n = dims.Total();
    if (include_e_nuc) {
      for (std::size_t i = 0; i < ket.size(); ++i) {
        out[i] += e_nuc * ket[i];
      }
    }
    full_space.ApplyOneBodyAdd(ket, out, n, h1);
    full_space.ApplyTwoBodyPhysAntisymAdd(ket, out, n, v_phys);
  }

  // Generalized Fock F[p,q] = f_core[p,q] + sum_{u,v in A} v[p,u,q,v] RDM1[u,v]
  std::vector<T> ComputeFock(std::span<const T> rdm1) const {
    const auto n = dims.Total();
    const auto n_i = dims.n_inactive;
    const auto n_a = dims.n_active;
    std::vector<T> f = f_core;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        T acc{};
        for (std::size_t u = 0; u < n_a; ++u) {
          for (std::size_t v = 0; v < n_a; ++v) {
            acc += v_phys[((p * n + (n_i + u)) * n + q) * n + (n_i + v)] *
                   rdm1[u * n_a + v];
          }
        }
        f[p * n + q] += acc;
      }
    }
    return f;
  }

  // Exact dense k-TRDM: Gamma^{(k), BA}[p_0..p_{k-1}, q_0..q_{k-1}] =
  //   <bra | a†_{p_0}..a†_{p_{k-1}} a_{q_{k-1}}..a_{q_0} | ket>
  std::vector<T> ComputeDenseRDM(std::size_t rank, std::span<const T> bra,
                                 std::span<const T> ket) const {
    const auto n_i = dims.n_inactive;
    const auto n_a = dims.n_active;
    std::size_t total = 1;
    for (std::size_t k = 0; k < 2 * rank; ++k) {
      total *= n_a;
    }
    std::vector<T> out(total, T{});
    if (rank == 0) {
      out[0] = L0DeterminantSpace::Inner(bra, ket);
      return out;
    }
    std::vector<T> tmp(full_space.Dim(), T{});
    std::vector<std::size_t> cre(rank), ann(rank);
    std::size_t half = 1;
    for (std::size_t k = 0; k < rank; ++k) {
      half *= n_a;
    }
    for (std::size_t p_lin = 0; p_lin < half; ++p_lin) {
      std::size_t rem = p_lin;
      for (std::size_t k = rank; k-- > 0;) {
        cre[k] = n_i + (rem % n_a);
        rem /= n_a;
      }
      for (std::size_t q_lin = 0; q_lin < half; ++q_lin) {
        rem = q_lin;
        for (std::size_t k = rank; k-- > 0;) {
          ann[k] = n_i + (rem % n_a);
          rem /= n_a;
        }
        // Note: ApplyStringAdd applies annihilators[0] first, then [1]...,
        // which matches a_{q_{rank-1}} ... a_{q_0}!
        std::fill(tmp.begin(), tmp.end(), T{});
        full_space.ApplyStringAdd(ket, tmp, cre, ann);
        out[p_lin * half + q_lin] = L0DeterminantSpace::Inner(bra, tmp);
      }
    }
    return out;
  }

  // Exact colex-packed k-TRDM [C(n_a, k), C(n_a, k)] matching CIPackedRDMInto.
  std::vector<T> ComputePackedRDM(std::size_t rank, std::span<const T> bra,
                                  std::span<const T> ket) const {
    const auto n_i = dims.n_inactive;
    const auto n_a = dims.n_active;
    const auto n_comb = CombinationCount(n_a, rank);
    std::vector<T> out(n_comb * n_comb, T{});
    std::vector<std::vector<std::size_t>> combs(n_comb);
    // Enumerate in colex order: code = sum_j C(p_j, j+1).
    std::vector<std::size_t> cur(rank);
    auto gen = [&](auto&& self, std::size_t pos, std::size_t start) -> void {
      if (pos == rank) {
        std::size_t code = 0;
        for (std::size_t j = 0; j < rank; ++j) {
          code += CombinationCount(cur[j], j + 1);
        }
        combs[code] = cur;
        return;
      }
      for (std::size_t v = start; v < n_a; ++v) {
        cur[pos] = v;
        self(self, pos + 1, v + 1);
      }
    };
    gen(gen, 0, 0);

    std::vector<T> tmp(full_space.Dim(), T{});
    std::vector<std::size_t> cre(rank), ann(rank);
    for (std::size_t p = 0; p < n_comb; ++p) {
      for (std::size_t j = 0; j < rank; ++j) {
        cre[j] = n_i + combs[p][j];
      }
      for (std::size_t q = 0; q < n_comb; ++q) {
        for (std::size_t j = 0; j < rank; ++j) {
          ann[j] = n_i + combs[q][j];
        }
        std::fill(tmp.begin(), tmp.end(), T{});
        full_space.ApplyStringAdd(ket, tmp, cre, ann);
        out[p * n_comb + q] = L0DeterminantSpace::Inner(bra, tmp);
      }
    }
    return out;
  }

  // Apply spinor excitation channel ch (0..10) at local indices `idx` to |ket>.
  std::vector<T> ApplyChannel(std::size_t ch, std::span<const std::size_t> idx,
                              std::span<const T> ket) const {
    const auto n_i = dims.n_inactive;
    const auto n_a = dims.n_active;
    const auto inactive = [&](std::size_t k) { return k; };
    const auto active = [&](std::size_t k) { return n_i + k; };
    const auto external = [&](std::size_t k) { return n_i + n_a + k; };
    std::vector<T> out(full_space.Dim(), T{});
    switch (ch) {
      case 0: {  // ccvv(i,j,r,s): a†_r a†_s a_j a_i -> ann={i,j}, cre={r,s}
        const std::array c{external(idx[2]), external(idx[3])},
            a{inactive(idx[0]), inactive(idx[1])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      case 1: {  // cavv(i,t,r,s): a†_r a†_s a_t a_i
        const std::array c{external(idx[2]), external(idx[3])},
            a{inactive(idx[0]), active(idx[1])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      case 2: {  // ccav(i,j,t,r): a†_r a†_t a_j a_i
        const std::array c{external(idx[3]), active(idx[2])},
            a{inactive(idx[0]), inactive(idx[1])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      case 3: {  // aavv(t,u,r,s): a†_r a†_s a_u a_t
        const std::array c{external(idx[2]), external(idx[3])},
            a{active(idx[0]), active(idx[1])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      case 4: {  // ccaa(i,j,t,u): a†_t a†_u a_j a_i
        const std::array c{active(idx[2]), active(idx[3])},
            a{inactive(idx[0]), inactive(idx[1])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      case 5: {  // caav1(i,r): a†_r a_i
        const std::array c{external(idx[1])}, a{inactive(idx[0])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      case 6: {  // caav2(i,t,u,r): a†_r a†_t a_u a_i
        const std::array c{external(idx[3]), active(idx[1])},
            a{inactive(idx[0]), active(idx[2])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      case 7: {  // aaav1(t,r): a†_r a_t
        const std::array c{external(idx[1])}, a{active(idx[0])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      case 8: {  // aaav2(t,u,v,r): a†_r a†_t a_v a_u
        const std::array c{external(idx[3]), active(idx[0])},
            a{active(idx[1]), active(idx[2])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      case 9: {  // caaa1(i,t): a†_t a_i
        const std::array c{active(idx[1])}, a{inactive(idx[0])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      case 10: {  // caaa2(i,t,u,v): a†_t a†_u a_v a_i
        const std::array c{active(idx[1]), active(idx[2])},
            a{inactive(idx[0]), active(idx[3])};
        full_space.ApplyStringAdd(ket, out, c, a);
        break;
      }
      default:
        ArrayRequire(false, ArrayErrorCode::kBounds);
    }
    return out;
  }

  // Exact spinor active block matrix for block `blk` (0..16), using fixed
  // distinct spectator external indices (i=0,j=1,r=0,s=1; if n_i<2 or n_e<2,
  // requires dims >= 2 for two-spectator blocks).
  std::vector<T> ComputeActiveBlock(std::size_t blk, ICActiveKernelKind kind,
                                    std::span<const T> bra,
                                    std::span<const T> ket,
                                    std::span<const T> fock_opt = {}) const {
    const auto& desc = kICSpinorActiveBlocks[blk];
    const auto n_i = dims.n_inactive;
    const auto n_a = dims.n_active;
    const auto n = dims.Total();
    std::size_t bra_dim = 1, ket_dim = 1;
    for (std::size_t k = 0; k < desc.bra_arity; ++k) {
      bra_dim *= n_a;
    }
    for (std::size_t k = 0; k < desc.ket_arity; ++k) {
      ket_dim *= n_a;
    }

    // Choose channel index corresponding to (sector, comp)
    auto find_ch = [&](ICSector sec, std::size_t comp) -> std::size_t {
      std::size_t seen = 0;
      for (std::size_t ch = 0; ch < kICSpinorChannelCount; ++ch) {
        if (kICSpinorChannels[ch].sector == sec) {
          if (seen == comp) {
            return ch;
          }
          ++seen;
        }
      }
      ArrayRequire(false, ArrayErrorCode::kBounds);
      return 0;
    };
    const auto bch = find_ch(desc.sector, desc.bra_comp);
    const auto kch = find_ch(desc.sector, desc.ket_comp);

    auto make_idx = [&](std::size_t ch, std::size_t act_lin,
                        std::size_t act_arity) {
      const auto& cd = kICSpinorChannels[ch];
      std::vector<std::size_t> res(cd.arity, 0);
      std::vector<std::size_t> act_vals(act_arity, 0);
      std::size_t rem = act_lin;
      for (std::size_t k = act_arity; k-- > 0;) {
        act_vals[k] = rem % n_a;
        rem /= n_a;
      }
      std::size_t ci = 0, ca = 0, ce = 0;
      for (std::size_t k = 0; k < cd.arity; ++k) {
        if (cd.domains[k] == MROrbitalDomain::kInactive) {
          res[k] = ci++;
        } else if (cd.domains[k] == MROrbitalDomain::kActive) {
          res[k] = act_vals[ca++];
        } else {
          res[k] = ce++;
        }
      }
      return res;
    };

    // Active-only operator H_act or F_act
    auto apply_op_act = [&](std::span<const T> v, std::span<T> out) {
      if (kind == ICActiveKernelKind::kDyall) {
        // sum_{u,v in A} f_core[u,v] a†_u a_v + 1/4 sum_{u,v,w,x in A}
        // v[u,v,w,x] a†_u a†_v a_x a_w
        for (std::size_t u = 0; u < n_a; ++u) {
          for (std::size_t w = 0; w < n_a; ++w) {
            const T val = f_core[(n_i + u) * n + (n_i + w)];
            if (val != T{}) {
              const std::array c{n_i + u}, a{n_i + w};
              full_space.ApplyStringAdd(v, out, c, a, val);
            }
          }
        }
        for (std::size_t u = 0; u < n_a; ++u) {
          for (std::size_t w = 0; w < n_a; ++w) {
            if (u == w) {
              continue;
            }
            for (std::size_t x = 0; x < n_a; ++x) {
              for (std::size_t y = 0; y < n_a; ++y) {
                if (x == y) {
                  continue;
                }
                const T val =
                    v_phys[(((n_i + u) * n + (n_i + w)) * n + (n_i + x)) * n +
                           (n_i + y)];
                if (val != T{}) {
                  const std::array c{n_i + u, n_i + w}, a{n_i + x, n_i + y};
                  full_space.ApplyStringAdd(v, out, c, a, T{0.25} * val);
                }
              }
            }
          }
        }
      } else if (kind == ICActiveKernelKind::kActiveFock) {
        ArrayRequire(fock_opt.size() == n * n, ArrayErrorCode::kShape);
        for (std::size_t u = 0; u < n_a; ++u) {
          for (std::size_t w = 0; w < n_a; ++w) {
            const T val = fock_opt[(n_i + u) * n + (n_i + w)];
            if (val != T{}) {
              const std::array c{n_i + u}, a{n_i + w};
              full_space.ApplyStringAdd(v, out, c, a, val);
            }
          }
        }
      }
    };

    std::vector<T> h_act_ket(full_space.Dim(), T{});
    if (kind == ICActiveKernelKind::kDyall) {
      apply_op_act(ket, h_act_ket);
    }

    std::vector<std::vector<T>> bra_vecs(bra_dim);
    for (std::size_t mu = 0; mu < bra_dim; ++mu) {
      bra_vecs[mu] = ApplyChannel(bch, make_idx(bch, mu, desc.bra_arity), bra);
    }
    std::vector<T> mat(bra_dim * ket_dim, T{});
    for (std::size_t nu = 0; nu < ket_dim; ++nu) {
      const auto k_idx = make_idx(kch, nu, desc.ket_arity);
      auto o_ket = ApplyChannel(kch, k_idx, ket);
      std::vector<T> rhs(full_space.Dim(), T{});
      if (kind == ICActiveKernelKind::kMetric) {
        rhs = std::move(o_ket);
      } else if (kind == ICActiveKernelKind::kDyall) {
        // [H_act, O_nu] |ket> = H_act (O_nu |ket>) - O_nu (H_act |ket>)
        apply_op_act(o_ket, rhs);
        auto o_h_ket = ApplyChannel(kch, k_idx, h_act_ket);
        for (std::size_t i = 0; i < rhs.size(); ++i) {
          rhs[i] -= o_h_ket[i];
        }
      } else {
        // F_act (O_nu |ket>)
        apply_op_act(o_ket, rhs);
      }
      for (std::size_t mu = 0; mu < bra_dim; ++mu) {
        mat[mu * ket_dim + nu] = L0DeterminantSpace::Inner(bra_vecs[mu], rhs);
      }
    }
    return mat;
  }

  // Exact RHS tensor B[ch] = <bra | O_ch† (H - E_closed) | ket>.
  std::vector<T> ComputeRHSChannel(std::size_t ch, std::span<const T> bra,
                                   std::span<const T> ket) const {
    const auto& cd = kICSpinorChannels[ch];
    std::vector<T> h_ket(full_space.Dim(), T{});
    ApplyHamiltonianAdd(ket, h_ket, true);
    for (std::size_t i = 0; i < h_ket.size(); ++i) {
      h_ket[i] -= e_closed * ket[i];
    }
    std::array<std::size_t, 4> shape{1, 1, 1, 1};
    std::size_t total = 1;
    for (std::size_t k = 0; k < cd.arity; ++k) {
      shape[k] = cd.domains[k] == MROrbitalDomain::kInactive ? dims.n_inactive
                 : cd.domains[k] == MROrbitalDomain::kActive ? dims.n_active
                                                             : dims.n_external;
      total *= shape[k];
    }
    std::vector<T> out(total, T{});
    std::vector<std::size_t> coords(cd.arity, 0);
    for (std::size_t lin = 0; lin < total; ++lin) {
      std::size_t rem = lin;
      for (std::size_t k = cd.arity; k-- > 0;) {
        coords[k] = rem % shape[k];
        rem /= shape[k];
      }
      auto bra_vec = ApplyChannel(ch, coords, bra);
      out[lin] = L0DeterminantSpace::Inner(bra_vec, h_ket);
    }
    return out;
  }
};

// ============================================================================
// L0 Real Spatial Spin-Free Model System
// ============================================================================

struct L0ScalarSystem {
  ICSpaceDimensions dims{};  // spatial counts (n_I, n_A, n_E)
  std::size_t n_act_alpha = 0;
  std::size_t n_act_beta = 0;
  double e_nuc = 0.0;
  std::vector<double> h1;      // [n_mo, n_mo], real symmetric
  std::vector<double> g_chem;  // [n_mo^4], real 8-fold chemists' (pq|rs)
  std::vector<double> f_core;  // [n_mo, n_mo]
  double e_closed = 0.0;
  L0DeterminantSpace full_space;
  std::vector<std::size_t> cas_det_indices;
  std::vector<double> cas_energies;
  std::vector<std::vector<double>> cas_states;

  static L0ScalarSystem CreateRandom(std::size_t n_i, std::size_t n_a,
                                     std::size_t n_e, std::size_t n_act_a,
                                     std::size_t n_act_b,
                                     std::uint64_t seed = 0x77b13f09ULL,
                                     double offdiag_scale = 0.12,
                                     double two_body_scale = 0.08) {
    L0ScalarSystem sys;
    sys.dims = {n_i, n_a, n_e};
    sys.n_act_alpha = n_act_a;
    sys.n_act_beta = n_act_b;
    sys.e_nuc = 0.61;
    const auto n = sys.dims.Total();
    ArrayRequire(2 * n <= 16 && n_act_a <= n_a && n_act_b <= n_a,
                 ArrayErrorCode::kShape);

    auto next_u64 = [&]() -> std::uint64_t {
      seed ^= seed << 13;
      seed ^= seed >> 7;
      seed ^= seed << 17;
      return seed;
    };
    auto rand_real = [&]() -> double {
      return (as<double>(next_u64() & 0xFFFFFFFFULL) /
                  as<double>(0xFFFFFFFFULL) -
              0.5) *
             2.0;
    };

    sys.h1.assign(n * n, 0.0);
    for (std::size_t p = 0; p < n; ++p) {
      double diag = 0.0;
      if (p < n_i) {
        diag = -2.4 + 0.35 * as<double>(p);
      } else if (p < n_i + n_a) {
        diag = -0.40 + 0.22 * as<double>(p - n_i);
      } else {
        diag = 1.50 + 0.37 * as<double>(p - n_i - n_a);
      }
      sys.h1[p * n + p] = diag;
      for (std::size_t q = p + 1; q < n; ++q) {
        const double val = offdiag_scale * rand_real();
        sys.h1[p * n + q] = val;
        sys.h1[q * n + p] = val;
      }
    }

    // Real 8-fold symmetric chemists' (pq|rs) from symmetric pair matrix
    const std::size_t n_pairs = n * (n + 1) / 2;
    std::vector<double> pair_mat(n_pairs * n_pairs, 0.0);
    for (std::size_t a = 0; a < n_pairs; ++a) {
      pair_mat[a * n_pairs + a] = two_body_scale * (0.7 + 0.3 * rand_real());
      for (std::size_t b = a + 1; b < n_pairs; ++b) {
        const double val = two_body_scale * rand_real();
        pair_mat[a * n_pairs + b] = val;
        pair_mat[b * n_pairs + a] = val;
      }
    }
    auto pair_id = [](std::size_t p, std::size_t q) {
      if (p < q) {
        std::swap(p, q);
      }
      return p * (p + 1) / 2 + q;
    };
    sys.g_chem.assign(n * n * n * n, 0.0);
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        const auto pq = pair_id(p, q);
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            sys.g_chem[((p * n + q) * n + r) * n + s] =
                pair_mat[pq * n_pairs + pair_id(r, s)];
          }
        }
      }
    }

    // Core-folded f_core[p,q] = h1[p,q] + sum_{i in I} (2(pq|ii) - (pi|iq))
    sys.f_core = sys.h1;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        double acc = 0.0;
        for (std::size_t i = 0; i < n_i; ++i) {
          acc += 2.0 * sys.g_chem[((p * n + q) * n + i) * n + i] -
                 sys.g_chem[((p * n + i) * n + i) * n + q];
        }
        sys.f_core[p * n + q] += acc;
      }
    }
    double ec = sys.e_nuc;
    for (std::size_t i = 0; i < n_i; ++i) {
      ec += 2.0 * sys.h1[i * n + i];
      for (std::size_t j = 0; j < n_i; ++j) {
        ec += 2.0 * sys.g_chem[((i * n + i) * n + j) * n + j] -
              sys.g_chem[((i * n + j) * n + j) * n + i];
      }
    }
    sys.e_closed = ec;

    sys.full_space = L0DeterminantSpace::BuildSpinConserving(n, n_i + n_act_a,
                                                             n_i + n_act_b);
    const std::uint32_t i_mask = (1u << (2 * n_i)) - 1u;
    const std::uint32_t e_mask = ((1u << (2 * n_e)) - 1u) << (2 * (n_i + n_a));
    for (std::size_t idx = 0; idx < sys.full_space.Dim(); ++idx) {
      const auto m = sys.full_space.dets[idx];
      if ((m & i_mask) == i_mask && (m & e_mask) == 0u) {
        sys.cas_det_indices.push_back(idx);
      }
    }

    const auto d_cas = sys.cas_det_indices.size();
    std::vector<double> h_cas(d_cas * d_cas, 0.0);
    std::vector<double> ket(sys.full_space.Dim(), 0.0),
        out(sys.full_space.Dim(), 0.0);
    for (std::size_t j = 0; j < d_cas; ++j) {
      std::fill(ket.begin(), ket.end(), 0.0);
      std::fill(out.begin(), out.end(), 0.0);
      ket[sys.cas_det_indices[j]] = 1.0;
      sys.ApplyHamiltonianAdd(ket, out);
      for (std::size_t i = 0; i < d_cas; ++i) {
        h_cas[i * d_cas + j] = out[sys.cas_det_indices[i]];
      }
    }
    sys.cas_energies.assign(d_cas, 0.0);
    std::vector<double> vecs(d_cas * d_cas, 0.0);
    const auto ws_sz = EighWorkspace<double>(d_cas);
    std::vector<double> ws_s(ws_sz.scalar, 0.0);
    std::vector<double> ws_r(ws_sz.real, 0.0);
    std::vector<int> ws_i(ws_sz.integer, 0);
    const int info = EighInto(NDArray<const double, 2>(h_cas, {d_cas, d_cas}),
                              NDArray<double, 1>(sys.cas_energies, {d_cas}),
                              NDArray<double, 2>(vecs, {d_cas, d_cas}),
                              LapackWorkspace<double>{ws_s, ws_r, ws_i});
    ArrayRequire(info == 0, ArrayErrorCode::kBackend);
    sys.cas_states.resize(d_cas);
    for (std::size_t r = 0; r < d_cas; ++r) {
      sys.cas_states[r].assign(sys.full_space.Dim(), 0.0);
      for (std::size_t i = 0; i < d_cas; ++i) {
        sys.cas_states[r][sys.cas_det_indices[i]] = vecs[i * d_cas + r];
      }
    }
    return sys;
  }

  // Apply E_{pq} = a†_{p,a} a_{q,a} + a†_{p,b} a_{q,b}
  void ApplyEAdd(std::size_t p, std::size_t q, std::span<const double> ket,
                 std::span<double> out, double scale = 1.0) const {
    for (std::size_t s = 0; s < 2; ++s) {
      const std::array c{2 * p + s}, a{2 * q + s};
      full_space.ApplyStringAdd(ket, out, c, a, scale);
    }
  }

  // Apply normal-ordered e_{p1 q1, p2 q2} = E_{p1 q1} E_{p2 q2} - delta_{q1 p2}
  // E_{p1 q2}
  void ApplySmallE2Add(std::size_t p1, std::size_t q1, std::size_t p2,
                       std::size_t q2, std::span<const double> ket,
                       std::span<double> out, double scale = 1.0) const {
    for (std::size_t s1 = 0; s1 < 2; ++s1) {
      for (std::size_t s2 = 0; s2 < 2; ++s2) {
        // sum_{s1,s2} a†_{p1,s1} a†_{p2,s2} a_{q2,s2} a_{q1,s1}
        const std::array c{2 * p1 + s1, 2 * p2 + s2};
        const std::array a{2 * q1 + s1, 2 * q2 + s2};
        full_space.ApplyStringAdd(ket, out, c, a, scale);
      }
    }
  }

  void ApplyHamiltonianAdd(std::span<const double> ket, std::span<double> out,
                           bool include_e_nuc = true) const {
    const auto n = dims.Total();
    if (include_e_nuc) {
      for (std::size_t i = 0; i < ket.size(); ++i) {
        out[i] += e_nuc * ket[i];
      }
    }
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        const double v = h1[p * n + q];
        if (v != 0.0) {
          ApplyEAdd(p, q, ket, out, v);
        }
      }
    }
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            const double v = g_chem[((p * n + q) * n + r) * n + s];
            if (v != 0.0) {
              ApplySmallE2Add(p, q, r, s, ket, out, 0.5 * v);
            }
          }
        }
      }
    }
  }

  std::vector<double> ComputeFock(std::span<const double> rdm1) const {
    const auto n = dims.Total();
    const auto n_i = dims.n_inactive;
    const auto n_a = dims.n_active;
    std::vector<double> f = f_core;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        double acc = 0.0;
        for (std::size_t u = 0; u < n_a; ++u) {
          for (std::size_t v = 0; v < n_a; ++v) {
            acc +=
                (g_chem[((p * n + q) * n + (n_i + u)) * n + (n_i + v)] -
                 0.5 * g_chem[((p * n + (n_i + v)) * n + (n_i + u)) * n + q]) *
                rdm1[u * n_a + v];
          }
        }
        f[p * n + q] += acc;
      }
    }
    return f;
  }

  // Exact canonical spin-free k-TRDM:
  //   Gamma^{(k), BA}[p_0..p_{k-1}, q_0..q_{k-1}] =
  //     <bra | sum_{s_0..s_{k-1}} a†_{p_0,s_0}..a†_{p_{k-1},s_{k-1}}
  //                               a_{q_{k-1},s_{k-1}}..a_{q_0,s_0} | ket>
  std::vector<double> ComputeCanonicalRDM(std::size_t rank,
                                          std::span<const double> bra,
                                          std::span<const double> ket) const {
    const auto n_i = dims.n_inactive;
    const auto n_a = dims.n_active;
    std::size_t half = 1;
    for (std::size_t k = 0; k < rank; ++k) {
      half *= n_a;
    }
    std::vector<double> out(half * half, 0.0);
    if (rank == 0) {
      out[0] = L0DeterminantSpace::Inner(bra, ket);
      return out;
    }
    std::vector<double> tmp(full_space.Dim(), 0.0);
    std::vector<std::size_t> p_orb(rank), q_orb(rank), cre(rank), ann(rank);
    const std::size_t spin_configs = 1UZ << rank;
    for (std::size_t p_lin = 0; p_lin < half; ++p_lin) {
      std::size_t rem = p_lin;
      for (std::size_t k = rank; k-- > 0;) {
        p_orb[k] = n_i + (rem % n_a);
        rem /= n_a;
      }
      for (std::size_t q_lin = 0; q_lin < half; ++q_lin) {
        rem = q_lin;
        for (std::size_t k = rank; k-- > 0;) {
          q_orb[k] = n_i + (rem % n_a);
          rem /= n_a;
        }
        std::fill(tmp.begin(), tmp.end(), 0.0);
        for (std::size_t sm = 0; sm < spin_configs; ++sm) {
          for (std::size_t k = 0; k < rank; ++k) {
            const std::size_t sp = (sm >> k) & 1UZ;
            cre[k] = 2 * p_orb[k] + sp;
            ann[k] = 2 * q_orb[k] + sp;
          }
          full_space.ApplyStringAdd(ket, tmp, cre, ann);
        }
        out[p_lin * half + q_lin] = L0DeterminantSpace::Inner(bra, tmp);
      }
    }
    return out;
  }

  // Apply scalar excitation channel ch (0..11) at local indices `idx` to |ket>.
  std::vector<double> ApplyChannel(std::size_t ch,
                                   std::span<const std::size_t> idx,
                                   std::span<const double> ket) const {
    const auto n_i = dims.n_inactive;
    const auto n_a = dims.n_active;
    const auto inactive = [&](std::size_t k) { return k; };
    const auto active = [&](std::size_t k) { return n_i + k; };
    const auto external = [&](std::size_t k) { return n_i + n_a + k; };
    std::vector<double> out(full_space.Dim(), 0.0);
    auto apply_EE = [&](std::size_t p1, std::size_t q1, std::size_t p2,
                        std::size_t q2) {
      std::vector<double> mid(full_space.Dim(), 0.0);
      ApplyEAdd(p2, q2, ket, mid);
      ApplyEAdd(p1, q1, mid, out);
    };
    switch (ch) {
      case 0:  // ccvv(i,j,r,s): E_{ri} E_{sj}
        apply_EE(external(idx[2]), inactive(idx[0]), external(idx[3]),
                 inactive(idx[1]));
        break;
      case 1:  // cavv(i,t,r,s): E_{ri} E_{st}
        apply_EE(external(idx[2]), inactive(idx[0]), external(idx[3]),
                 active(idx[1]));
        break;
      case 2:  // ccav(i,j,t,r): E_{ti} E_{rj}
        apply_EE(active(idx[2]), inactive(idx[0]), external(idx[3]),
                 inactive(idx[1]));
        break;
      case 3:  // aavv(a,b,r,s): E_{rb} E_{sa}
        apply_EE(external(idx[2]), active(idx[1]), external(idx[3]),
                 active(idx[0]));
        break;
      case 4:  // ccaa(i,j,a,b): E_{bi} E_{aj}
        apply_EE(active(idx[3]), inactive(idx[0]), active(idx[2]),
                 inactive(idx[1]));
        break;
      case 5:  // caav0(i,r): E_{ri}
        ApplyEAdd(external(idx[1]), inactive(idx[0]), ket, out);
        break;
      case 6:  // caav1(i,t,u,r): E_{ri} E_{tu}
        apply_EE(external(idx[3]), inactive(idx[0]), active(idx[1]),
                 active(idx[2]));
        break;
      case 7:  // caav2(i,t,u,r): E_{ti} E_{ru}
        apply_EE(active(idx[1]), inactive(idx[0]), external(idx[3]),
                 active(idx[2]));
        break;
      case 8:  // aaav1(t,r): E_{rt}
        ApplyEAdd(external(idx[1]), active(idx[0]), ket, out);
        break;
      case 9:  // aaav2(a,b,c,r): E_{rb} E_{ac}
        apply_EE(external(idx[3]), active(idx[1]), active(idx[0]),
                 active(idx[2]));
        break;
      case 10:  // caaa1(i,t): E_{ti}
        ApplyEAdd(active(idx[1]), inactive(idx[0]), ket, out);
        break;
      case 11:  // caaa2(i,a,b,c): E_{bi} E_{ac}
        apply_EE(active(idx[2]), inactive(idx[0]), active(idx[1]),
                 active(idx[3]));
        break;
      default:
        ArrayRequire(false, ArrayErrorCode::kBounds);
    }
    return out;
  }

  std::vector<double> ComputeRHSChannel(std::size_t ch,
                                        std::span<const double> bra,
                                        std::span<const double> ket) const {
    const auto& cd = kICScalarChannels[ch];
    std::vector<double> h_ket(full_space.Dim(), 0.0);
    ApplyHamiltonianAdd(ket, h_ket, true);
    for (std::size_t i = 0; i < h_ket.size(); ++i) {
      h_ket[i] -= e_closed * ket[i];
    }
    std::array<std::size_t, 4> shape{1, 1, 1, 1};
    std::size_t total = 1;
    for (std::size_t k = 0; k < cd.arity; ++k) {
      shape[k] = cd.domains[k] == MROrbitalDomain::kInactive ? dims.n_inactive
                 : cd.domains[k] == MROrbitalDomain::kActive ? dims.n_active
                                                             : dims.n_external;
      total *= shape[k];
    }
    std::vector<double> out(total, 0.0);
    std::vector<std::size_t> coords(cd.arity, 0);
    for (std::size_t lin = 0; lin < total; ++lin) {
      std::size_t rem = lin;
      for (std::size_t k = cd.arity; k-- > 0;) {
        coords[k] = rem % shape[k];
        rem /= shape[k];
      }
      auto bra_vec = ApplyChannel(ch, coords, bra);
      out[lin] = L0DeterminantSpace::Inner(bra_vec, h_ket);
    }
    return out;
  }
};

}  // namespace autoqc
#endif  // AUTOQC_UNIT_TEST_ICMR_L0_ORACLE_HPP
