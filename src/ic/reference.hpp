#ifndef AUTOQC_IC_REFERENCE_HPP
#define AUTOQC_IC_REFERENCE_HPP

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

#include "ci/rdm.hpp"
#include "ci/relativistic.hpp"
#include "ci/space.hpp"
#include "ic/integrals.hpp"
#include "mcscf/mcscf.hpp"
#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wick/packed.hpp"

namespace autoqc {

// Single (bra, ket) pair of active-space 0..4 RDMs/TRDMs in exact canonical
// convention:
//   - Spinor (T = std::complex<double>):
//       rdm0 = <bra | ket>
//       rdm1[p, q] = <bra | a†_p a_q | ket>
//       packed_k[P, Q] = <bra | a†_{p_1}..a†_{p_k} a_{q_k}..a_{q_1} | ket>
//       in strict colexicographic order [C(n_A, k), C(n_A, k)], ZERO dense
//       n_A^8!
//   - Scalar (T = double):
//       rdm0 = <bra | ket>
//       rdm_k[p_1..p_k, q_1..q_k] = <bra | e_{p_1 q_1, ..., p_k q_k} | ket>
//       normal-ordered unitary-group generators.
template <LapackScalar T>
struct ICReferenceRDM {
  static constexpr bool kSpinor = !std::same_as<T, double>;

  std::size_t n_active = 0;
  std::size_t max_rank = 0;
  T rdm0{};
  Buffer<T> rdm0_buf;  // 1-element buffer for rank-0 NDArray binding
  Buffer<T> rdm1;      // [n_A, n_A]
  // For spinor: packed [C(n_A, k), C(n_A, k)] for k=2,3,4.
  // For scalar: dense canonical [n_A^(2k)] for k=2,3,4.
  Buffer<T> rdm2;
  Buffer<T> rdm3;
  Buffer<T> rdm4;

  // Exact reverse-pair adjoint reuse: Gamma^{(k), AB} = (Gamma^{(k), BA})†.
  // Avoids computing the lower triangle of (B, A) transition RDMs.
  ICReferenceRDM MakeAdjoint(Allocator allocator) const {
    ICReferenceRDM out;
    out.n_active = n_active;
    out.max_rank = max_rank;
    out.rdm0 = ArrayConjugate(rdm0);
    out.rdm0_buf = AllocateSolverBuffer<T>(allocator, 1);
    out.rdm0_buf.Span()[0] = out.rdm0;

    auto conj_square = [&](const Buffer<T>& src, std::size_t side) {
      auto dst = AllocateSolverBuffer<T>(allocator, src.Size());
      for (std::size_t p = 0; p < side; ++p) {
        for (std::size_t q = 0; q < side; ++q) {
          dst.Span()[p * side + q] = ArrayConjugate(src.Span()[q * side + p]);
        }
      }
      return dst;
    };

    if (max_rank >= 1) {
      out.rdm1 = conj_square(rdm1, n_active);
    }
    if (max_rank >= 2) {
      const auto side =
          kSpinor ? WickCombinationCount(n_active, 2) : n_active * n_active;
      out.rdm2 = conj_square(rdm2, side);
    }
    if (max_rank >= 3) {
      const auto side = kSpinor ? WickCombinationCount(n_active, 3)
                                : n_active * n_active * n_active;
      out.rdm3 = conj_square(rdm3, side);
    }
    if (max_rank >= 4) {
      const auto side = kSpinor ? WickCombinationCount(n_active, 4)
                                : n_active * n_active * n_active * n_active;
      out.rdm4 = conj_square(rdm4, side);
    }
    return out;
  }

  // Bind RDM leaf slot in [0..4] to WickContractionInput<T, Rank> (using
  // WickContractionInput::Packed for spinor 2..4 RDMs without dense
  // expansion!).
  template <std::size_t tensor_rank>
  WickContractionInput<T, tensor_rank> BindRDMLeaf(
      std::size_t rank, IndexSpace active_space) const {
    ArrayRequire(rank <= max_rank && active_space.extent == n_active,
                 ArrayErrorCode::kShape);
    if (rank == 0) {
      return WickContractionInput<T, tensor_rank>::Dense(
          NDArray<const T>(rdm0_buf.Span(), std::span<const std::size_t>{},
                           std::span<const std::ptrdiff_t>{}),
          std::span<const IndexSpace>{});
    }
    if (rank == 1) {
      const std::array sp{active_space, active_space};
      const std::array<std::size_t, 2> sh{n_active, n_active};
      const std::array<std::ptrdiff_t, 2> st{
          static_cast<std::ptrdiff_t>(n_active), 1};
      return WickContractionInput<T, tensor_rank>::Dense(
          NDArray<const T>(rdm1.Span(), sh, st), sp);
    }
    if constexpr (kSpinor) {
      const auto n_c = WickCombinationCount(n_active, rank);
      const auto& buf = (rank == 2) ? rdm2 : (rank == 3) ? rdm3 : rdm4;
      std::array<IndexSpace, 8> sp{};
      for (std::size_t k = 0; k < 2 * rank; ++k) {
        sp[k] = active_space;
      }
      const std::array<std::size_t, 2> groups{rank, rank};
      const std::array<std::size_t, 2> sh{n_c, n_c};
      const std::array<std::ptrdiff_t, 2> st{static_cast<std::ptrdiff_t>(n_c),
                                             1};
      return WickContractionInput<T, tensor_rank>::Packed(
          NDArray<const T>(buf.Span(), sh, st),
          std::span<const IndexSpace>(sp).first(2 * rank), groups);
    } else {
      const auto& buf = (rank == 2) ? rdm2 : (rank == 3) ? rdm3 : rdm4;
      std::array<IndexSpace, 8> sp{};
      std::array<std::size_t, 8> shape{};
      std::array<std::ptrdiff_t, 8> strides{};
      std::ptrdiff_t stride = 1;
      for (std::size_t k = 2 * rank; k-- > 0;) {
        sp[k] = active_space;
        shape[k] = n_active;
        strides[k] = stride;
        stride *= static_cast<std::ptrdiff_t>(n_active);
      }
      return WickContractionInput<T, tensor_rank>::Dense(
          NDArray<const T>(
              buf.Span(), std::span<const std::size_t>(shape).first(2 * rank),
              std::span<const std::ptrdiff_t>(strides).first(2 * rank)),
          std::span<const IndexSpace>(sp).first(2 * rank));
    }
  }

  // Verify exact partial-trace sum rules:
  //   sum_p Gamma^(1)[p,p] == N_act * Gamma^(0)
  //   sum_r Gamma^(2)[p,r,q,r] == (N_act - 1) * Gamma^(1)[p,q]
  double MaxPartialTraceError(std::size_t n_act_elec) const {
    double max_err = 0.0;
    if (max_rank >= 1) {
      T tr{};
      for (std::size_t p = 0; p < n_active; ++p) {
        tr += rdm1.Span()[p * n_active + p];
      }
      max_err = std::max(max_err,
                         std::abs(tr - static_cast<double>(n_act_elec) * rdm0));
    }
    if (max_rank >= 2 && n_active >= 2) {
      if constexpr (!kSpinor) {
        for (std::size_t p = 0; p < n_active; ++p) {
          for (std::size_t q = 0; q < n_active; ++q) {
            double acc = 0.0;
            for (std::size_t r = 0; r < n_active; ++r) {
              acc +=
                  rdm2.Span()[((p * n_active + r) * n_active + q) * n_active +
                              r];
            }
            const double expected =
                static_cast<double>(n_act_elec > 0 ? n_act_elec - 1 : 0) *
                rdm1.Span()[p * n_active + q];
            max_err = std::max(max_err, std::abs(acc - expected));
          }
        }
      } else {
        // Packed spinor 2-RDM trace: sum_{p<q} Gamma2[pq, pq] = C(N_A, 2) *
        // Gamma0
        const auto c2 = WickCombinationCount(n_active, 2);
        T tr2{};
        for (std::size_t pq = 0; pq < c2; ++pq) {
          tr2 += rdm2.Span()[pq * c2 + pq];
        }
        const double expected =
            static_cast<double>(n_act_elec *
                                (n_act_elec > 0 ? n_act_elec - 1 : 0)) /
            2.0;
        max_err = std::max(max_err, std::abs(tr2 - expected * rdm0));
      }
    }
    return max_err;
  }
};

// Backend-neutral multireference state container supporting:
//   - Single-state and multistate (SA ensemble, restricted model subsets,
//     output subsets)
//   - Exact determinant-space CI vectors (scalar spatial product or spinor
//     colex determinants, including automatic Kramers partner expansion)
//   - Arbitrary unitary model-space rotations (non-diagonal H_ref)
template <LapackScalar T>
struct ICReference {
  static constexpr bool kSpinor = !std::same_as<T, double>;

  std::size_t n_active = 0;
  std::size_t n_act_elec = 0;
  std::size_t n_act_alpha = 0;  // scalar only
  std::size_t n_act_beta = 0;   // scalar only
  std::size_t n_states = 0;
  std::size_t ci_dim = 0;

  Buffer<T> ci_vectors;         // [n_states, ci_dim] row-major
  Buffer<double> sa_weights;    // [n_states], sum = 1
  Buffer<T> h_ref;              // [n_states, n_states] <Psi_B | H | Psi_A>
  Buffer<double> cas_energies;  // [n_states] diagonal real(h_ref[I,I])
  Buffer<T> sa_rdm1;            // [n_active, n_active]

  std::span<const T> StateVector(std::size_t state) const {
    ArrayRequire(state < n_states, ArrayErrorCode::kBounds);
    return ci_vectors.Span().subspan(state * ci_dim, ci_dim);
  }

  // Exact active-space 0..max_rank RDM/TRDM for (bra, ket) using AutoQC's
  // native spinor packed colex or scalar canonical determinant routines.
  ICReferenceRDM<T> ComputeRDM(std::size_t bra, std::size_t ket,
                               std::size_t max_rank, Allocator allocator,
                               ExecutionContext* context = nullptr) const {
    ArrayRequire(bra < n_states && ket < n_states && max_rank <= 4,
                 ArrayErrorCode::kBounds);
    ICReferenceRDM<T> out;
    out.n_active = n_active;
    out.max_rank = max_rank;
    const auto bvec = StateVector(bra);
    const auto kvec = StateVector(ket);

    T ov{};
    for (std::size_t i = 0; i < ci_dim; ++i) {
      ov += ArrayConjugate(bvec[i]) * kvec[i];
    }
    out.rdm0 = ov;
    out.rdm0_buf = AllocateSolverBuffer<T>(allocator, 1);
    out.rdm0_buf.Span()[0] = ov;

    const bool mpi = context && context->Size() > 1;
    const bool owns = !mpi || context->Rank() == 0;
    const NDArray<const T, 1> bra_arr(bvec, {ci_dim});
    const NDArray<const T, 1> ket_arr(kvec, {ci_dim});

    if constexpr (kSpinor) {
      ArrayRequire(
          CIDeterminantSpace::Dimension(n_active, n_act_elec) == ci_dim,
          ArrayErrorCode::kShape);
      auto compute_k = [&]<std::size_t degree>(Buffer<T>& dst) {
        const auto c = WickCombinationCount(n_active, degree);
        dst = AllocateSolverBuffer<T>(allocator, c * c);
        if (c > 0 && n_act_elec >= degree) {
          CIPackedRDMFromDeterminantsInto<degree>(
              n_active, n_act_elec, bra_arr, ket_arr,
              NDArray<T, 2>(dst.Span(), {c, c}), allocator, context, 0, true);
        } else {
          std::fill(dst.Span().begin(), dst.Span().end(), T{});
        }
      };
      if (max_rank >= 1) {
        compute_k.template operator()<1>(out.rdm1);
      }
      if (max_rank >= 2) {
        compute_k.template operator()<2>(out.rdm2);
      }
      if (max_rank >= 3) {
        compute_k.template operator()<3>(out.rdm3);
      }
      if (max_rank >= 4) {
        compute_k.template operator()<4>(out.rdm4);
      }
    } else {
      ArrayRequire(
          CIDeterminantSpace::Dimension(n_active, n_act_alpha) *
                  CIDeterminantSpace::Dimension(n_active, n_act_beta) ==
              ci_dim,
          ArrayErrorCode::kShape);
      CISpinFreeRDMOutputs<double> targets{};
      if (max_rank >= 1) {
        out.rdm1 = AllocateSolverBuffer<double>(allocator, n_active * n_active);
        if (owns) {
          targets.rdm1 =
              NDArray<double, 2>(out.rdm1.Span(), {n_active, n_active});
        }
      }
      if (max_rank >= 2) {
        const auto n2 = n_active * n_active;
        out.rdm2 = AllocateSolverBuffer<double>(allocator, n2 * n2);
        if (owns) {
          targets.rdm2 = NDArray<double, 4>(
              out.rdm2.Span(), {n_active, n_active, n_active, n_active});
        }
      }
      if (max_rank >= 3) {
        const auto n3 = n_active * n_active * n_active;
        out.rdm3 = AllocateSolverBuffer<double>(allocator, n3 * n3);
        if (owns) {
          targets.rdm3 = NDArray<double, 6>(
              out.rdm3.Span(),
              {n_active, n_active, n_active, n_active, n_active, n_active});
        }
      }
      if (max_rank >= 4) {
        const auto n4 = n_active * n_active * n_active * n_active;
        out.rdm4 = AllocateSolverBuffer<double>(allocator, n4 * n4);
        if (owns) {
          targets.rdm4 = NDArray<double, 8>(
              out.rdm4.Span(), {n_active, n_active, n_active, n_active,
                                n_active, n_active, n_active, n_active});
        }
      }
      CISpinFreeCanonicalRDMsFromDeterminantsInto<double>(
          n_active, n_act_alpha, n_act_beta, bra_arr, ket_arr, allocator,
          context, 0, targets, max_rank);
      if (mpi) {
        if (max_rank >= 1 && out.rdm1.Size()) {
          context->Broadcast(out.rdm1.Span(), 0);
        }
        if (max_rank >= 2 && out.rdm2.Size()) {
          context->Broadcast(out.rdm2.Span(), 0);
        }
        if (max_rank >= 3 && out.rdm3.Size()) {
          context->Broadcast(out.rdm3.Span(), 0);
        }
        if (max_rank >= 4 && out.rdm4.Size()) {
          context->Broadcast(out.rdm4.Span(), 0);
        }
      }
    }
    return out;
  }

  // Compute exact <Psi_B | H | Psi_A> from active-space 1/2-TRDMs and
  // core-folded integrals (works for both eigenstates and rotated states).
  void PopulateReferenceHamiltonian(const ICMOIntegrals<T>& ints,
                                    Allocator allocator,
                                    ExecutionContext* context = nullptr) {
    h_ref = AllocateSolverBuffer<T>(allocator, n_states * n_states);
    cas_energies = AllocateSolverBuffer<double>(allocator, n_states);
    sa_rdm1 = AllocateSolverBuffer<T>(allocator, n_active * n_active);
    std::fill(sa_rdm1.Span().begin(), sa_rdm1.Span().end(), T{});

    const auto f_aa =
        ints.OneBodyBlock(MROrbitalDomain::kActive, MROrbitalDomain::kActive);
    const auto g_aa =
        ints.ERIBlock(MROrbitalDomain::kActive, MROrbitalDomain::kActive,
                      MROrbitalDomain::kActive, MROrbitalDomain::kActive);

    for (std::size_t b = 0; b < n_states; ++b) {
      for (std::size_t a = b; a < n_states; ++a) {
        const auto rdm = ComputeRDM(b, a, 2, allocator, context);
        T val = T(ints.e_closed) * rdm.rdm0;
        for (std::size_t p = 0; p < n_active; ++p) {
          for (std::size_t q = 0; q < n_active; ++q) {
            val += f_aa.At({p, q}) * rdm.rdm1.Span()[p * n_active + q];
          }
        }
        if constexpr (kSpinor) {
          // 1/4 sum_{p,q,r,s} v[p,q,r,s] Gamma2[p,q,r,s]
          // = sum_{p<q, r<s} v[p,q,r,s] packed2[pq, rs]
          const auto c2 = WickCombinationCount(n_active, 2);
          std::size_t pq_idx = 0;
          for (std::size_t q = 1; q < n_active; ++q) {
            for (std::size_t p = 0; p < q; ++p, ++pq_idx) {
              std::size_t rs_idx = 0;
              for (std::size_t s = 1; s < n_active; ++s) {
                for (std::size_t r = 0; r < s; ++r, ++rs_idx) {
                  val += g_aa.At({p, q, r, s}) *
                         rdm.rdm2.Span()[pq_idx * c2 + rs_idx];
                }
              }
            }
          }
        } else {
          // 1/2 sum_{p,q,r,s} (pq|rs) Gamma2[p,r,q,s]
          for (std::size_t p = 0; p < n_active; ++p) {
            for (std::size_t q = 0; q < n_active; ++q) {
              for (std::size_t r = 0; r < n_active; ++r) {
                for (std::size_t s = 0; s < n_active; ++s) {
                  val += 0.5 * g_aa.At({p, q, r, s}) *
                         rdm.rdm2.Span()[((p * n_active + r) * n_active + q) *
                                             n_active +
                                         s];
                }
              }
            }
          }
        }
        h_ref.Span()[b * n_states + a] = val;
        if (b != a) {
          h_ref.Span()[a * n_states + b] = ArrayConjugate(val);
        } else {
          cas_energies.Span()[b] = std::real(val);
          const double w = sa_weights.Span()[b];
          for (std::size_t k = 0; k < n_active * n_active; ++k) {
            sa_rdm1.Span()[k] += w * rdm.rdm1.Span()[k];
          }
        }
      }
    }
  }

  // Create a unitarily rotated reference |Psi'_J> = sum_I |Psi_I> U[I, J]
  // (used for XMS-CASPT2 invariance tests and non-eigenstate reference tests).
  ICReference RotateStates(NDArray<const T, 2> u_rot,
                           const ICMOIntegrals<T>& ints, Allocator allocator,
                           ExecutionContext* context = nullptr) const {
    ArrayRequire(u_rot.shape()[0] == n_states && u_rot.shape()[1] == n_states,
                 ArrayErrorCode::kShape);
    ICReference out;
    out.n_active = n_active;
    out.n_act_elec = n_act_elec;
    out.n_act_alpha = n_act_alpha;
    out.n_act_beta = n_act_beta;
    out.n_states = n_states;
    out.ci_dim = ci_dim;
    out.sa_weights = AllocateSolverBuffer<double>(allocator, n_states);
    std::ranges::copy(sa_weights.Span(), out.sa_weights.Span().begin());
    out.ci_vectors = AllocateSolverBuffer<T>(allocator, n_states * ci_dim);
    std::fill(out.ci_vectors.Span().begin(), out.ci_vectors.Span().end(), T{});
    for (std::size_t j = 0; j < n_states; ++j) {
      auto dst = out.ci_vectors.Span().subspan(j * ci_dim, ci_dim);
      for (std::size_t i = 0; i < n_states; ++i) {
        const T c = u_rot.At({i, j});
        const auto src = StateVector(i);
        for (std::size_t d = 0; d < ci_dim; ++d) {
          dst[d] += c * src[d];
        }
      }
    }
    out.PopulateReferenceHamiltonian(ints, allocator, context);
    return out;
  }

  // Construct a subset reference selecting only `selected_states` with uniform
  // (or inherited) weights (e.g. Fluorine 4+2 restricted model spaces).
  ICReference Subset(std::span<const std::size_t> selected_states,
                     const ICMOIntegrals<T>& ints, Allocator allocator,
                     ExecutionContext* context = nullptr) const {
    ArrayRequire(!selected_states.empty(), ArrayErrorCode::kShape);
    ICReference out;
    out.n_active = n_active;
    out.n_act_elec = n_act_elec;
    out.n_act_alpha = n_act_alpha;
    out.n_act_beta = n_act_beta;
    out.n_states = selected_states.size();
    out.ci_dim = ci_dim;
    out.sa_weights = AllocateSolverBuffer<double>(allocator, out.n_states);
    out.ci_vectors = AllocateSolverBuffer<T>(allocator, out.n_states * ci_dim);
    double wsum = 0.0;
    for (std::size_t i = 0; i < out.n_states; ++i) {
      const auto s = selected_states[i];
      ArrayRequire(s < n_states, ArrayErrorCode::kBounds);
      out.sa_weights.Span()[i] = sa_weights.Span()[s];
      wsum += sa_weights.Span()[s];
      const auto src = StateVector(s);
      auto dst = out.ci_vectors.Span().subspan(i * ci_dim, ci_dim);
      std::ranges::copy(src, dst.begin());
    }
    for (auto& w : out.sa_weights.Span()) {
      w = (wsum > 0.0) ? (w / wsum) : (1.0 / static_cast<double>(out.n_states));
    }
    out.PopulateReferenceHamiltonian(ints, allocator, context);
    return out;
  }

  // Construct directly from an AutoQC MCSCFResult<targets, T> (expanding
  // Kramers doublets into both physical states when
  // root.level.multiplicity==2).
  template <std::size_t targets>
  static ICReference FromMCSCF(const MCSCFResult<targets, T>& result,
                               const ICMOIntegrals<T>& ints,
                               Allocator allocator,
                               ExecutionContext* context = nullptr) {
    ICReference ref;
    ref.n_active = ints.dims.n_active;
    ref.n_act_elec = result.active_electrons;
    ArrayRequire(targets > 0 && result.coefficients[0].Size() > 0,
                 ArrayErrorCode::kLayout);
    ref.ci_dim = result.coefficients[0].Size();

    // Count physical states (expanding multiplicity==2 Kramers doublets for
    // complex spinor references).
    std::size_t total_states = 0;
    double total_weight = 0.0;
    for (std::size_t t = 0; t < targets; ++t) {
      const auto mult =
          kSpinor ? std::max<std::size_t>(1, result.roots[t].level.multiplicity)
                  : 1UZ;
      total_states += mult;
      total_weight +=
          result.roots[t].level.member_weight * static_cast<double>(mult);
    }
    ref.n_states = total_states;
    ref.sa_weights = AllocateSolverBuffer<double>(allocator, total_states);
    ref.ci_vectors =
        AllocateSolverBuffer<T>(allocator, total_states * ref.ci_dim);

    if constexpr (!kSpinor) {
      // Infer (n_act_alpha, n_act_beta) from twice_spin of root 0 (all states
      // in a single-sector scalar MCSCF share Sz = S).
      const std::size_t two_s =
          result.roots[0].level.target.twice_spin.value_or(0);
      ArrayRequire(ref.n_act_elec >= two_s && (ref.n_act_elec - two_s) % 2 == 0,
                   ArrayErrorCode::kLayout);
      ref.n_act_alpha = (ref.n_act_elec + two_s) / 2;
      ref.n_act_beta = (ref.n_act_elec - two_s) / 2;
      for (std::size_t t = 0; t < targets; ++t) {
        ArrayRequire(result.coefficients[t].Size() == ref.ci_dim,
                     ArrayErrorCode::kShape);
        ref.sa_weights.Span()[t] =
            result.roots[t].level.member_weight / total_weight;
        std::ranges::copy(
            result.coefficients[t].Span(),
            ref.ci_vectors.Span().subspan(t * ref.ci_dim, ref.ci_dim).begin());
      }
    } else {
      const CIDeterminantSpace sp(ref.n_active, ref.n_act_elec, allocator,
                                  kMaxAllocation);
      ArrayRequire(sp.Dimension() == ref.ci_dim, ArrayErrorCode::kShape);
      const auto active_cols =
          result.occupied.Span().subspan(result.closed, ref.n_active);
      Buffer<std::size_t> partners;
      Buffer<std::uint8_t> phases;
      bool has_kramers = false;
      const auto pg = result.reference.PointGroupState();
      if (!pg.Empty() && pg.RequiresTimeReversal()) {
        partners = AllocateSolverBuffer<std::size_t>(allocator, ref.n_active);
        phases = AllocateSolverBuffer<std::uint8_t>(allocator, ref.n_active);
        (void)CIKramersActionInto(pg, active_cols, partners.Span(),
                                  phases.Span());
        has_kramers = true;
      }

      const auto words = CIDeterminantSpace::Words(ref.n_active);
      auto bits_a =
          AllocateSolverBuffer<CIDeterminantSpace::Word>(allocator, words);
      auto bits_b =
          AllocateSolverBuffer<CIDeterminantSpace::Word>(allocator, words);

      std::size_t out_idx = 0;
      for (std::size_t t = 0; t < targets; ++t) {
        const auto mult =
            std::max<std::size_t>(1, result.roots[t].level.multiplicity);
        const double w_each =
            result.roots[t].level.member_weight / total_weight;
        const auto src = result.coefficients[t].Span();
        ArrayRequire(src.size() == ref.ci_dim, ArrayErrorCode::kShape);
        ref.sa_weights.Span()[out_idx] = w_each;
        std::ranges::copy(src, ref.ci_vectors.Span()
                                   .subspan(out_idx * ref.ci_dim, ref.ci_dim)
                                   .begin());
        ++out_idx;
        if (mult == 2) {
          ArrayRequire(has_kramers, ArrayErrorCode::kLayout);
          ref.sa_weights.Span()[out_idx] = w_each;
          auto dst =
              ref.ci_vectors.Span().subspan(out_idx * ref.ci_dim, ref.ci_dim);
          std::fill(dst.begin(), dst.end(), T{});
          // Apply antiunitary Kramers operator K via exact monomial exterior
          // map.
          for (std::size_t idx = 0; idx < ref.ci_dim; ++idx) {
            const T val = src[idx];
            if (val == T{}) {
              continue;
            }
            sp.UnrankInto(idx, bits_a.Span());
            const unsigned phase = CIDeterminantSpace::TransformOccupationInto(
                bits_a.Span(), bits_b.Span(), partners.Span(), phases.Span());
            const auto dst_idx = sp.RankOccupation(bits_b.Span());
            dst[dst_idx] += MonomialQuarterTurn(phase, std::conj(val));
          }
          ++out_idx;
        }
      }
    }

    ref.PopulateReferenceHamiltonian(ints, allocator, context);
    return ref;
  }
};

}  // namespace autoqc
#endif  // AUTOQC_IC_REFERENCE_HPP
