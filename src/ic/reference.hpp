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
#include "utils/cast.hpp"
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
enum class ICRDMStorageLayout : std::uint8_t {
  kDense,
  kPartialPacked,
  kFullPacked
};

template <LapackScalar T>
struct ICReferenceRDM {
  static constexpr bool kSpinor = !std::same_as<T, double>;

  std::size_t n_active = 0;
  std::size_t max_rank = 0;
  ICRDMStorageLayout layout =
      kSpinor ? ICRDMStorageLayout::kFullPacked : ICRDMStorageLayout::kDense;
  T rdm0{};
  Buffer<T> rdm0_buf;  // 1-element buffer for rank-0 NDArray binding
  Buffer<T> rdm1;      // [n_A, n_A]
  // For spinor:
  //   kFullPacked: [C(n_A, k), C(n_A, k)] for k=2,3,4
  //   kPartialPacked: [C(n_A, k), n_A^k] for k=2,3,4
  //   kDense: [n_A^(2k)] for k=2,3,4
  // For scalar:
  //   kDense: [n_A^(2k)] for k=2,3,4
  //   kPartialPacked: rdm2/rdm3 dense, rdm4 SplitPairs [H(n_A^2,2), H(n_A^2,2)]
  //   kFullPacked: rdm2/rdm3 dense, rdm4 JointPairs [H(n_A^2,4)]
  Buffer<T> rdm2;
  Buffer<T> rdm3;
  Buffer<T> rdm4;

  std::size_t PayloadBytes() const noexcept {
    return (rdm0_buf.Size() + rdm1.Size() + rdm2.Size() + rdm3.Size() +
            rdm4.Size()) *
           sizeof(T);
  }

  bool SupportsZeroCopyAdjoint() const noexcept {
    if constexpr (kSpinor) {
      return layout != ICRDMStorageLayout::kPartialPacked;
    } else {
      return true;
    }
  }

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

  // Bind RDM leaf slot in [0..4] to WickContractionInput<T, Rank> with
  // optional zero-copy Hermitian adjoint view (for reverse TRDM (ket, bra))
  // and optional Abelian symmetry annotation.
  template <std::size_t tensor_rank>
  WickContractionInput<T, tensor_rank> BindRDMLeaf(
      std::size_t rank, IndexSpace active_space, bool adjoint = false,
      const ICSymmetryInfo* sym = nullptr,
      std::span<const std::uint8_t> active_irreps = {},
      std::uint8_t sector = 0) const {
    ArrayRequire(rank <= max_rank && active_space.extent == n_active,
                 ArrayErrorCode::kShape);
    if (adjoint) {
      ArrayRequire(SupportsZeroCopyAdjoint(), ArrayErrorCode::kLayout);
    }
    const bool use_sym = sym != nullptr && sym->IsNontrivial() &&
                         active_irreps.size() == n_active;
    auto attach_sym = [&](auto bnd) {
      if (!use_sym) {
        return bnd;
      }
      WickTensorSymmetry<tensor_rank> ws{};
      ws.group.irrep_count = sym->irrep_count;
      ws.group.mult = sym->mult_table;
      ws.group.dual = sym->dual_table;
      ws.arity = 2 * rank;
      ws.sector = sector;
      ws.active = true;
      for (std::size_t k = 0; k < rank; ++k) {
        ws.axis_irreps[k] = active_irreps;
        ws.axis_dual[k] = false;
        ws.axis_irreps[rank + k] = active_irreps;
        ws.axis_dual[rank + k] = kSpinor;
      }
      return bnd.WithSymmetry(ws);
    };
    if (rank == 0) {
      return attach_sym(WickContractionInput<T, tensor_rank>::Dense(
          NDArray<const T>(rdm0_buf.Span(), std::span<const std::size_t>{},
                           std::span<const std::ptrdiff_t>{}, 0, adjoint),
          std::span<const IndexSpace>{}));
    }
    if (rank == 1) {
      const std::array sp{active_space, active_space};
      const std::array<std::size_t, 2> sh{n_active, n_active};
      const std::array<std::ptrdiff_t, 2> st =
          adjoint
              ? std::array<std::ptrdiff_t, 2>{1, as<std::ptrdiff_t>(n_active)}
              : std::array<std::ptrdiff_t, 2>{as<std::ptrdiff_t>(n_active), 1};
      return attach_sym(WickContractionInput<T, tensor_rank>::Dense(
          NDArray<const T>(rdm1.Span(), sh, st, 0, adjoint), sp));
    }
    const auto& buf = (rank == 2) ? rdm2 : (rank == 3) ? rdm3 : rdm4;
    std::array<IndexSpace, 8> sp{};
    for (std::size_t k = 0; k < 2 * rank; ++k) {
      sp[k] = active_space;
    }
    const auto doms = std::span<const IndexSpace>(sp).first(2 * rank);
    if constexpr (kSpinor) {
      if (layout == ICRDMStorageLayout::kFullPacked) {
        const auto n_c = WickCombinationCount(n_active, rank);
        const std::array<std::size_t, 2> groups{rank, rank};
        const std::array<std::size_t, 2> sh{n_c, n_c};
        const std::array<std::ptrdiff_t, 2> st =
            adjoint ? std::array<std::ptrdiff_t, 2>{1, as<std::ptrdiff_t>(n_c)}
                    : std::array<std::ptrdiff_t, 2>{as<std::ptrdiff_t>(n_c), 1};
        return attach_sym(WickContractionInput<T, tensor_rank>::Packed(
            NDArray<const T>(buf.Span(), sh, st, 0, adjoint), doms, groups));
      }
      if (layout == ICRDMStorageLayout::kPartialPacked) {
        const auto n_c = WickCombinationCount(n_active, rank);
        std::array<std::size_t, 5> groups{};
        std::array<std::size_t, 5> sh{};
        std::array<std::ptrdiff_t, 5> st{};
        groups[0] = rank;
        sh[0] = n_c;
        for (std::size_t k = 0; k < rank; ++k) {
          groups[1 + k] = 1;
          sh[1 + k] = n_active;
        }
        std::ptrdiff_t stride = 1;
        for (std::size_t k = 1 + rank; k-- > 0;) {
          st[k] = stride;
          stride *= as<std::ptrdiff_t>(sh[k]);
        }
        return attach_sym(WickContractionInput<T, tensor_rank>::Packed(
            NDArray<const T>(
                buf.Span(), std::span<const std::size_t>(sh).first(1 + rank),
                std::span<const std::ptrdiff_t>(st).first(1 + rank), 0, false),
            doms, std::span<const std::size_t>(groups).first(1 + rank)));
      }
      // Spinor kDense (small active spaces only; explicitly requested).
      std::array<std::size_t, 8> shape{};
      std::array<std::ptrdiff_t, 8> strides{};
      std::ptrdiff_t stride = 1;
      for (std::size_t k = 2 * rank; k-- > 0;) {
        shape[k] = n_active;
        strides[k] = stride;
        stride *= as<std::ptrdiff_t>(n_active);
      }
      if (adjoint) {
        for (std::size_t k = 0; k < rank; ++k) {
          std::swap(strides[k], strides[rank + k]);
        }
      }
      return attach_sym(WickContractionInput<T, tensor_rank>::Dense(
          NDArray<const T>(
              buf.Span(), std::span<const std::size_t>(shape).first(2 * rank),
              std::span<const std::ptrdiff_t>(strides).first(2 * rank), 0,
              adjoint),
          doms));
    } else {
      if (rank == 4 && layout == ICRDMStorageLayout::kFullPacked) {
        const auto h4 = CISpinFreeJointPackedCount(n_active, 4);
        const std::array<std::size_t, 1> sh{h4};
        const std::array<std::ptrdiff_t, 1> st{1};
        return attach_sym(WickContractionInput<T, tensor_rank>::JointPairs(
            NDArray<const T>(buf.Span(), sh, st, 0, adjoint), doms, 4,
            adjoint));
      }
      if (rank == 4 && layout == ICRDMStorageLayout::kPartialPacked) {
        const auto h2 = CISpinFreeJointPackedCount(n_active, 2);
        const std::array<std::size_t, 2> sh{h2, h2};
        const std::array<std::ptrdiff_t, 2> st{as<std::ptrdiff_t>(h2), 1};
        return attach_sym(WickContractionInput<T, tensor_rank>::SplitPairs(
            NDArray<const T>(buf.Span(), sh, st, 0, adjoint), doms, 2, 2,
            adjoint));
      }
      std::array<std::size_t, 8> shape{};
      std::array<std::ptrdiff_t, 8> strides{};
      std::ptrdiff_t stride = 1;
      for (std::size_t k = 2 * rank; k-- > 0;) {
        shape[k] = n_active;
        strides[k] = stride;
        stride *= as<std::ptrdiff_t>(n_active);
      }
      if (adjoint) {
        for (std::size_t k = 0; k < rank; ++k) {
          std::swap(strides[k], strides[rank + k]);
        }
      }
      return attach_sym(WickContractionInput<T, tensor_rank>::Dense(
          NDArray<const T>(
              buf.Span(), std::span<const std::size_t>(shape).first(2 * rank),
              std::span<const std::ptrdiff_t>(strides).first(2 * rank), 0,
              adjoint),
          doms));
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
      max_err = std::max(max_err, std::abs(tr - as<double>(n_act_elec) * rdm0));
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
                as<double>(n_act_elec > 0 ? n_act_elec - 1 : 0) *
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
            as<double>(n_act_elec * (n_act_elec > 0 ? n_act_elec - 1 : 0)) /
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
  Buffer<T> sa_weight_matrix;   // [n_states, n_states] covariant ensemble W
  Buffer<T> h_ref;              // [n_states, n_states] <Psi_B | H | Psi_A>
  Buffer<double> cas_energies;  // [n_states] diagonal real(h_ref[I,I])
  Buffer<T> sa_rdm1;            // [n_active, n_active] immutable SA 1-RDM
  Buffer<std::size_t> model_root_ids;  // original SA root indices [n_states]
  Buffer<std::uint8_t> state_irreps;   // exact Abelian state irreps [n_states]
  std::size_t ensemble_size = 0;       // physical states in parent SA ensemble
  bool has_immutable_sa_rdm1 = false;
  bool has_state_symmetry = false;
  bool converged = true;
  double max_overlap_defect = 0.0;
  double max_href_herm_defect = 0.0;

  std::span<const T> StateVector(std::size_t state) const {
    ArrayRequire(state < n_states, ArrayErrorCode::kBounds);
    return ci_vectors.Span().subspan(state * ci_dim, ci_dim);
  }

  // Validate scientific & algebraic integrity of the reference states before
  // launching NEVPT2/PT2/MRCI.
  void Validate(const ICMOIntegrals<T>& ints, bool require_eigenstates = false,
                double overlap_tol = 1e-10, double residual_tol = 1e-7) const {
    ArrayRequire(converged, ArrayErrorCode::kNumeric);
    ArrayRequire(n_states > 0 && ci_dim > 0 && n_active == ints.dims.n_active,
                 ArrayErrorCode::kShape);
    ArrayRequire(ci_vectors.Size() == n_states * ci_dim &&
                     h_ref.Size() == n_states * n_states &&
                     cas_energies.Size() == n_states &&
                     sa_rdm1.Size() == n_active * n_active,
                 ArrayErrorCode::kShape);
    if constexpr (kSpinor) {
      ArrayRequire(
          CIDeterminantSpace::Dimension(n_active, n_act_elec) == ci_dim,
          ArrayErrorCode::kShape);
    } else {
      ArrayRequire(
          n_act_alpha + n_act_beta == n_act_elec &&
              CIDeterminantSpace::Dimension(n_active, n_act_alpha) *
                      CIDeterminantSpace::Dimension(n_active, n_act_beta) ==
                  ci_dim,
          ArrayErrorCode::kShape);
    }
    for (const T& v : ci_vectors.Span()) {
      ArrayRequire(SolverFinite(v), ArrayErrorCode::kNumeric);
    }
    for (const T& v : sa_rdm1.Span()) {
      ArrayRequire(SolverFinite(v), ArrayErrorCode::kNumeric);
    }
    if (!has_immutable_sa_rdm1) {
      ArrayRequire(sa_weights.Size() == n_states, ArrayErrorCode::kShape);
      double wsum = 0.0;
      for (double w : sa_weights.Span()) {
        ArrayRequire(std::isfinite(w) && w >= 0.0, ArrayErrorCode::kNumeric);
        wsum += w;
      }
      ArrayRequire(std::abs(wsum - 1.0) <= 1e-10, ArrayErrorCode::kNumeric);
    }
    // Check exact state orthonormality <Psi_i | Psi_j> = delta_{ij}.
    double ov_err = 0.0;
    for (std::size_t i = 0; i < n_states; ++i) {
      const auto vi = StateVector(i);
      for (std::size_t j = i; j < n_states; ++j) {
        const auto vj = StateVector(j);
        T ov{};
        for (std::size_t d = 0; d < ci_dim; ++d) {
          ov += ArrayConjugate(vi[d]) * vj[d];
        }
        const T target = (i == j) ? T{1} : T{};
        ov_err = std::max(ov_err, std::abs(ov - target));
      }
    }
    ArrayRequire(ov_err <= overlap_tol, ArrayErrorCode::kNumeric);
    // Check H_ref finiteness, Hermiticity, and optional eigenstate diagonality.
    double max_h = 0.0;
    double herm_err = 0.0;
    double off_err = 0.0;
    for (std::size_t i = 0; i < n_states; ++i) {
      for (std::size_t j = 0; j < n_states; ++j) {
        const T a = h_ref.Span()[i * n_states + j];
        const T b = h_ref.Span()[j * n_states + i];
        ArrayRequire(SolverFinite(a) && SolverFinite(b),
                     ArrayErrorCode::kNumeric);
        max_h = std::max(max_h, std::abs(a));
        herm_err = std::max(herm_err, std::abs(a - ArrayConjugate(b)));
        if (i != j) {
          off_err = std::max(off_err, std::abs(a));
        }
      }
    }
    ArrayRequire(herm_err <= 1e-8 * std::max(1.0, max_h),
                 ArrayErrorCode::kNumeric);
    if (require_eigenstates) {
      ArrayRequire(off_err <= residual_tol * std::max(1.0, max_h),
                   ArrayErrorCode::kNumeric);
    }
  }

  // Exact active-space 0..max_rank RDM/TRDM for (bra, ket) using AutoQC's
  // native spinor packed colex or scalar canonical determinant routines.
  ICReferenceRDM<T> ComputeRDM(
      std::size_t bra, std::size_t ket, std::size_t max_rank,
      Allocator allocator, ExecutionContext* context = nullptr,
      ICRDMStorageLayout layout = kSpinor ? ICRDMStorageLayout::kFullPacked
                                          : ICRDMStorageLayout::kDense,
      const ICSymmetryInfo* sym = nullptr,
      std::span<const std::uint8_t> active_irreps = {}) const {
    ArrayRequire(bra < n_states && ket < n_states && max_rank <= 4,
                 ArrayErrorCode::kBounds);
    ICReferenceRDM<T> out;
    out.n_active = n_active;
    out.max_rank = max_rank;
    out.layout = layout;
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
      const bool use_sym = !mpi && sym != nullptr && sym->IsNontrivial() &&
                           active_irreps.size() == n_active;
      auto compute_k = [&]<std::size_t degree>(Buffer<T>& dst) {
        const auto c = WickCombinationCount(n_active, degree);
        Buffer<T> packed = AllocateSolverBuffer<T>(allocator, c * c);
        if (c > 0 && n_act_elec >= degree) {
          if (use_sym) {
            CIPackedSymmetryRDMFromDeterminantsInto<degree>(
                n_active, n_act_elec, bra_arr, ket_arr,
                NDArray<T, 2>(packed.Span(), {c, c}), allocator,
                sym->irrep_count, sym->mult_table, sym->dual_table,
                active_irreps);
          } else {
            CIPackedRDMFromDeterminantsInto<degree>(
                n_active, n_act_elec, bra_arr, ket_arr,
                NDArray<T, 2>(packed.Span(), {c, c}), allocator, context, 0,
                true);
          }
        } else {
          std::fill(packed.Span().begin(), packed.Span().end(), T{});
        }
        if (degree == 1 || layout == ICRDMStorageLayout::kFullPacked) {
          dst = std::move(packed);
          return;
        }
        // Unpack ket (or both bra & ket) for explicit kPartialPacked / kDense.
        std::size_t pow_k = 1;
        for (std::size_t d = 0; d < degree; ++d) {
          pow_k = ArrayMultiply(pow_k, n_active);
        }
        auto sort_colex =
            [](std::span<std::size_t> idx) -> std::pair<std::size_t, int> {
          int sign = 1;
          for (std::size_t i = 1; i < idx.size(); ++i) {
            for (auto j = i; j && idx[j] < idx[j - 1]; --j) {
              std::swap(idx[j], idx[j - 1]);
              sign = -sign;
            }
          }
          std::size_t code = 0;
          for (std::size_t i = 0; i < idx.size(); ++i) {
            if (i && idx[i] == idx[i - 1]) {
              return {0, 0};
            }
            code += WickCombinationCount(idx[i], i + 1);
          }
          return {code, sign};
        };
        auto tuple_map = AllocateSolverBuffer<std::ptrdiff_t>(allocator, pow_k);
        for (std::size_t tup = 0; tup < pow_k; ++tup) {
          std::array<std::size_t, degree> coords{};
          auto rem = tup;
          for (std::size_t d = degree; d-- > 0;) {
            coords[d] = rem % n_active;
            rem /= n_active;
          }
          const auto [code, sgn] = sort_colex(coords);
          tuple_map.Data()[tup] = sgn ? (sgn < 0 ? -as<std::ptrdiff_t>(code + 1)
                                                 : as<std::ptrdiff_t>(code + 1))
                                      : 0;
        }
        if (layout == ICRDMStorageLayout::kPartialPacked) {
          dst = AllocateSolverBuffer<T>(allocator, ArrayMultiply(c, pow_k));
          std::ranges::fill(dst.Span(), T{});
          for (std::size_t p = 0; p < c; ++p) {
            const auto* src_row = packed.Data() + p * c;
            auto* dst_row = dst.Data() + p * pow_k;
            for (std::size_t q = 0; q < pow_k; ++q) {
              const auto e = tuple_map.Data()[q];
              if (e != 0) {
                const auto v = src_row[ArrayMagnitude(e) - 1];
                dst_row[q] = e < 0 ? -v : v;
              }
            }
          }
        } else {
          dst = AllocateSolverBuffer<T>(allocator, ArrayMultiply(pow_k, pow_k));
          std::ranges::fill(dst.Span(), T{});
          for (std::size_t p = 0; p < pow_k; ++p) {
            const auto ep = tuple_map.Data()[p];
            if (ep == 0) {
              continue;
            }
            const auto* src_row = packed.Data() + (ArrayMagnitude(ep) - 1) * c;
            auto* dst_row = dst.Data() + p * pow_k;
            const bool neg_p = ep < 0;
            for (std::size_t q = 0; q < pow_k; ++q) {
              const auto eq = tuple_map.Data()[q];
              if (eq != 0) {
                const auto v = src_row[ArrayMagnitude(eq) - 1];
                dst_row[q] = (neg_p != (eq < 0)) ? -v : v;
              }
            }
          }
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
      if (max_rank >= 4 && layout != ICRDMStorageLayout::kDense) {
        NDArray<double, 2> r1{};
        NDArray<double, 4> r2{};
        NDArray<double, 6> r3{};
        out.rdm1 = AllocateSolverBuffer<double>(allocator, n_active * n_active);
        const auto n2 = n_active * n_active;
        out.rdm2 = AllocateSolverBuffer<double>(allocator, n2 * n2);
        const auto n3 = n2 * n_active;
        out.rdm3 = AllocateSolverBuffer<double>(allocator, n3 * n3);
        const auto h4 = CISpinFreeJointPackedCount(n_active, 4);
        Buffer<double> r4_joint = AllocateSolverBuffer<double>(allocator, h4);
        if (owns) {
          r1 = NDArray<double, 2>(out.rdm1.Span(), {n_active, n_active});
          r2 = NDArray<double, 4>(out.rdm2.Span(),
                                  {n_active, n_active, n_active, n_active});
          r3 = NDArray<double, 6>(
              out.rdm3.Span(),
              {n_active, n_active, n_active, n_active, n_active, n_active});
        }
        CISpinFreeCanonicalRDM4JointPackedFromDeterminantsInto<double>(
            n_active, n_act_alpha, n_act_beta, bra_arr, ket_arr, allocator,
            context, 0, r1, r2, r3,
            owns ? r4_joint.Span() : std::span<double>{}, max_rank);
        if (mpi) {
          context->Broadcast(out.rdm1.Span(), 0);
          context->Broadcast(out.rdm2.Span(), 0);
          context->Broadcast(out.rdm3.Span(), 0);
          context->Broadcast(r4_joint.Span(), 0);
        }
        if (layout == ICRDMStorageLayout::kFullPacked) {
          out.rdm4 = std::move(r4_joint);
        } else {
          // kPartialPacked: expand JointPairs -> SplitPairs [H(n^2,2),
          // H(n^2,2)]
          const auto pairs = n_active * n_active;
          const auto h2 = (pairs * (pairs + 1)) / 2;
          out.rdm4 = AllocateSolverBuffer<double>(allocator, h2 * h2);
          std::array<std::size_t, 4> cs{};
          for (std::size_t c2 = 0, row = 0; c2 < pairs; ++c2) {
            for (std::size_t c1 = 0; c1 <= c2; ++c1, ++row) {
              for (std::size_t c4 = 0, col = 0; c4 < pairs; ++c4) {
                for (std::size_t c3 = 0; c3 <= c4; ++c3, ++col) {
                  cs = {c1, c2, c3, c4};
                  std::ranges::sort(cs);
                  const auto idx4 = cs[0] +
                                    CIParticleCombination(cs[1] + 1, 2) +
                                    CIParticleCombination(cs[2] + 2, 3) +
                                    CIParticleCombination(cs[3] + 3, 4);
                  out.rdm4.Data()[row * h2 + col] = r4_joint.Data()[idx4];
                }
              }
            }
          }
        }
        return out;
      }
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
    if (!has_immutable_sa_rdm1 || sa_rdm1.Size() != n_active * n_active) {
      has_immutable_sa_rdm1 = false;
      sa_rdm1 = AllocateSolverBuffer<T>(allocator, n_active * n_active);
      std::fill(sa_rdm1.Span().begin(), sa_rdm1.Span().end(), T{});
      sa_weight_matrix =
          AllocateSolverBuffer<T>(allocator, n_states * n_states);
      std::fill(sa_weight_matrix.Span().begin(), sa_weight_matrix.Span().end(),
                T{});
      double wsum = 0.0;
      for (std::size_t i = 0; i < n_states; ++i) {
        const double w = sa_weights.Span()[i];
        ArrayRequire(std::isfinite(w) && w >= 0.0, ArrayErrorCode::kNumeric);
        wsum += w;
        sa_weight_matrix.Span()[i * n_states + i] = T(w);
      }
      ArrayRequire(std::abs(wsum - 1.0) <= 1e-10, ArrayErrorCode::kNumeric);
    }
    if (model_root_ids.Size() != n_states) {
      model_root_ids = AllocateSolverBuffer<std::size_t>(allocator, n_states);
      for (std::size_t i = 0; i < n_states; ++i) {
        model_root_ids.Span()[i] = i;
      }
    }
    if (ensemble_size == 0) {
      ensemble_size = n_states;
    }
    max_overlap_defect = 0.0;
    max_href_herm_defect = 0.0;

    const auto f_aa =
        ints.OneBodyBlock(MROrbitalDomain::kActive, MROrbitalDomain::kActive);
    const auto g_aa =
        ints.ERIBlock(MROrbitalDomain::kActive, MROrbitalDomain::kActive,
                      MROrbitalDomain::kActive, MROrbitalDomain::kActive);

    for (std::size_t b = 0; b < n_states; ++b) {
      for (std::size_t a = b; a < n_states; ++a) {
        const auto rdm = ComputeRDM(b, a, 2, allocator, context);
        max_overlap_defect = std::max(
            max_overlap_defect, std::abs(rdm.rdm0 - (b == a ? T{1} : T{})));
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
          max_href_herm_defect =
              std::max(max_href_herm_defect, std::abs(std::imag(val)));
          cas_energies.Span()[b] = std::real(val);
          if (!has_immutable_sa_rdm1) {
            const double w = sa_weights.Span()[b];
            for (std::size_t k = 0; k < n_active * n_active; ++k) {
              sa_rdm1.Span()[k] += w * rdm.rdm1.Span()[k];
            }
          }
        }
      }
    }
    InferStateSymmetry(ints, allocator);
  }

  // Derive exact Abelian state irreps directly from determinant CI vectors
  // and orbital irreps. Automatically disables state symmetry if any state
  // mixes distinct irreps (e.g. symmetry-broken or cross-irrep rotated states).
  void InferStateSymmetry(const ICMOIntegrals<T>& ints, Allocator allocator) {
    state_irreps = AllocateSolverBuffer<std::uint8_t>(allocator, n_states);
    std::ranges::fill(state_irreps.Span(), std::uint8_t{0});
    has_state_symmetry = false;
    const auto& sym = ints.symmetry;
    if (!sym.IsNontrivial() || sym.mo_irreps.Size() != ints.dims.Total() ||
        n_active == 0 || n_states == 0) {
      return;
    }
    const auto act_ir = sym.ActiveIrreps(ints.dims);
    bool all_pure = true;
    const auto words = CIDeterminantSpace::Words(n_active);
    auto bits =
        AllocateSolverBuffer<CIDeterminantSpace::Word>(allocator, words);
    auto string_irrep = [&](const CIDeterminantSpace& sp,
                            std::size_t idx) -> std::uint8_t {
      sp.UnrankInto(idx, bits.Span());
      std::uint8_t g = 0;
      for (std::size_t w = 0; w < words; ++w) {
        auto word = bits.Span()[w];
        while (word != 0) {
          const auto bit = as<std::size_t>(std::countr_zero(word));
          const auto p = w * CIDeterminantSpace::kWordBits + bit;
          if (p < n_active) {
            g = sym.Multiply(g, act_ir[p]);
          }
          word &= word - 1;
        }
      }
      return g;
    };

    if constexpr (kSpinor) {
      const CIDeterminantSpace sp(n_active, n_act_elec, allocator,
                                  kMaxAllocation);
      if (sp.Dimension() != ci_dim) {
        return;
      }
      for (std::size_t s = 0; s < n_states && all_pure; ++s) {
        const auto vec = StateVector(s);
        double max_abs = 0.0;
        for (const auto& v : vec) {
          max_abs = std::max(max_abs, std::abs(v));
        }
        if (max_abs == 0.0) {
          all_pure = false;
          break;
        }
        const double tol = 1e-10 * max_abs;
        bool found = false;
        std::uint8_t ir = 0;
        for (std::size_t d = 0; d < ci_dim; ++d) {
          if (std::abs(vec[d]) <= tol) {
            continue;
          }
          const auto g = string_irrep(sp, d);
          if (!found) {
            ir = g;
            found = true;
          } else if (g != ir) {
            all_pure = false;
            break;
          }
        }
        state_irreps.Span()[s] = ir;
      }
    } else {
      const CIDeterminantSpace sa(n_active, n_act_alpha, allocator,
                                  kMaxAllocation);
      const CIDeterminantSpace sb(n_active, n_act_beta, allocator,
                                  kMaxAllocation);
      const auto da = sa.Dimension(), db = sb.Dimension();
      if (da * db != ci_dim) {
        return;
      }
      auto a_ir = AllocateSolverBuffer<std::uint8_t>(allocator, da);
      auto b_ir = AllocateSolverBuffer<std::uint8_t>(allocator, db);
      for (std::size_t ia = 0; ia < da; ++ia) {
        a_ir.Span()[ia] = string_irrep(sa, ia);
      }
      for (std::size_t ib = 0; ib < db; ++ib) {
        b_ir.Span()[ib] = string_irrep(sb, ib);
      }
      for (std::size_t s = 0; s < n_states && all_pure; ++s) {
        const auto vec = StateVector(s);
        double max_abs = 0.0;
        for (const auto& v : vec) {
          max_abs = std::max(max_abs, std::abs(v));
        }
        if (max_abs == 0.0) {
          all_pure = false;
          break;
        }
        const double tol = 1e-10 * max_abs;
        bool found = false;
        std::uint8_t ir = 0;
        for (std::size_t ia = 0; ia < da && all_pure; ++ia) {
          const auto ga = a_ir.Span()[ia];
          for (std::size_t ib = 0; ib < db; ++ib) {
            if (std::abs(vec[ia * db + ib]) <= tol) {
              continue;
            }
            const auto g = sym.Multiply(ga, b_ir.Span()[ib]);
            if (!found) {
              ir = g;
              found = true;
            } else if (g != ir) {
              all_pure = false;
              break;
            }
          }
        }
        state_irreps.Span()[s] = ir;
      }
    }
    has_state_symmetry = all_pure;
  }

  // Create a unitarily rotated reference |Psi'_J> = sum_I |Psi_I> U[I, J]
  // while preserving the physical SA ensemble density D_SA unchanged even for
  // unequal SA weights (transforming W' = U† W U covariantly).
  ICReference RotateStates(NDArray<const T, 2> u_rot,
                           const ICMOIntegrals<T>& ints, Allocator allocator,
                           ExecutionContext* context = nullptr) const {
    ArrayRequire(u_rot.shape()[0] == n_states && u_rot.shape()[1] == n_states,
                 ArrayErrorCode::kShape);
    // Validate unitarity of u_rot: ||U† U - I||_max <= 1e-10.
    for (std::size_t i = 0; i < n_states; ++i) {
      for (std::size_t j = 0; j < n_states; ++j) {
        T acc{};
        for (std::size_t k = 0; k < n_states; ++k) {
          acc += ArrayConjugate(u_rot.At({k, i})) * u_rot.At({k, j});
        }
        ArrayRequire(std::abs(acc - (i == j ? T{1} : T{})) <= 1e-10,
                     ArrayErrorCode::kNumeric);
      }
    }
    ICReference out;
    out.n_active = n_active;
    out.n_act_elec = n_act_elec;
    out.n_act_alpha = n_act_alpha;
    out.n_act_beta = n_act_beta;
    out.n_states = n_states;
    out.ci_dim = ci_dim;
    out.ensemble_size = ensemble_size > 0 ? ensemble_size : n_states;
    out.converged = converged;
    out.sa_weights = AllocateSolverBuffer<double>(allocator, n_states);
    std::ranges::copy(sa_weights.Span(), out.sa_weights.Span().begin());
    out.model_root_ids = AllocateSolverBuffer<std::size_t>(allocator, n_states);
    if (model_root_ids.Size() == n_states) {
      std::ranges::copy(model_root_ids.Span(),
                        out.model_root_ids.Span().begin());
    } else {
      for (std::size_t i = 0; i < n_states; ++i) {
        out.model_root_ids.Span()[i] = i;
      }
    }
    // Preserve immutable SA 1-RDM and transform W' = U† W U covariantly.
    out.sa_rdm1 = AllocateSolverBuffer<T>(allocator, n_active * n_active);
    std::ranges::copy(sa_rdm1.Span(), out.sa_rdm1.Span().begin());
    out.has_immutable_sa_rdm1 = true;
    out.sa_weight_matrix =
        AllocateSolverBuffer<T>(allocator, n_states * n_states);
    auto w_src = AllocateSolverBuffer<T>(allocator, n_states * n_states);
    if (sa_weight_matrix.Size() == n_states * n_states) {
      std::ranges::copy(sa_weight_matrix.Span(), w_src.Span().begin());
    } else {
      std::fill(w_src.Span().begin(), w_src.Span().end(), T{});
      for (std::size_t i = 0; i < n_states; ++i) {
        w_src.Span()[i * n_states + i] = T(sa_weights.Span()[i]);
      }
    }
    auto wu = AllocateSolverBuffer<T>(allocator, n_states * n_states);
    MatmulInto(NDArray<const T, 2>(w_src.Span(), {n_states, n_states}), u_rot,
               NDArray<T, 2>(wu.Span(), {n_states, n_states}));
    MatmulInto(
        u_rot.Adjoint(), NDArray<const T, 2>(wu.Span(), {n_states, n_states}),
        NDArray<T, 2>(out.sa_weight_matrix.Span(), {n_states, n_states}));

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

  // Construct a subset reference selecting only distinct `selected_states`
  // (e.g. Fluorine 4+2 restricted model spaces).
  ICReference Subset(std::span<const std::size_t> selected_states,
                     const ICMOIntegrals<T>& ints, Allocator allocator,
                     ExecutionContext* context = nullptr) const {
    ArrayRequire(!selected_states.empty(), ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < selected_states.size(); ++i) {
      ArrayRequire(selected_states[i] < n_states, ArrayErrorCode::kBounds);
      for (std::size_t j = i + 1; j < selected_states.size(); ++j) {
        ArrayRequire(selected_states[i] != selected_states[j],
                     ArrayErrorCode::kLayout);
      }
    }
    ICReference out;
    out.n_active = n_active;
    out.n_act_elec = n_act_elec;
    out.n_act_alpha = n_act_alpha;
    out.n_act_beta = n_act_beta;
    out.n_states = selected_states.size();
    out.ci_dim = ci_dim;
    out.ensemble_size = ensemble_size > 0 ? ensemble_size : n_states;
    out.converged = converged;
    out.sa_weights = AllocateSolverBuffer<double>(allocator, out.n_states);
    out.model_root_ids =
        AllocateSolverBuffer<std::size_t>(allocator, out.n_states);
    out.ci_vectors = AllocateSolverBuffer<T>(allocator, out.n_states * ci_dim);
    double wsum = 0.0;
    for (std::size_t i = 0; i < out.n_states; ++i) {
      const auto s = selected_states[i];
      out.model_root_ids.Span()[i] =
          (model_root_ids.Size() == n_states) ? model_root_ids.Span()[s] : s;
      out.sa_weights.Span()[i] = sa_weights.Span()[s];
      wsum += sa_weights.Span()[s];
      const auto src = StateVector(s);
      auto dst = out.ci_vectors.Span().subspan(i * ci_dim, ci_dim);
      std::ranges::copy(src, dst.begin());
    }
    for (auto& w : out.sa_weights.Span()) {
      w = (wsum > 0.0) ? (w / wsum) : (1.0 / as<double>(out.n_states));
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
    ArrayRequire(result.Converged(), ArrayErrorCode::kNumeric);
    ICReference ref;
    ref.converged = result.Converged();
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
      const double mw = result.roots[t].level.member_weight;
      ArrayRequire(std::isfinite(mw) && mw >= 0.0, ArrayErrorCode::kNumeric);
      total_states += mult;
      total_weight += mw * as<double>(mult);
    }
    ArrayRequire(
        total_states > 0 && std::isfinite(total_weight) && total_weight > 0.0,
        ArrayErrorCode::kNumeric);
    ref.n_states = total_states;
    ref.ensemble_size = total_states;
    ref.model_root_ids =
        AllocateSolverBuffer<std::size_t>(allocator, total_states);
    for (std::size_t i = 0; i < total_states; ++i) {
      ref.model_root_ids.Span()[i] = i;
    }
    ref.sa_weights = AllocateSolverBuffer<double>(allocator, total_states);
    ref.ci_vectors =
        AllocateSolverBuffer<T>(allocator, total_states * ref.ci_dim);

    if constexpr (!kSpinor) {
      // Validate all scalar roots belong to the same spin sector (explicitly
      // reject mixed-spin sectors rather than silently inheriting root 0).
      const std::size_t two_s =
          result.roots[0].level.target.twice_spin.value_or(0);
      ArrayRequire(ref.n_act_elec >= two_s && (ref.n_act_elec - two_s) % 2 == 0,
                   ArrayErrorCode::kLayout);
      ref.n_act_alpha = (ref.n_act_elec + two_s) / 2;
      ref.n_act_beta = (ref.n_act_elec - two_s) / 2;
      for (std::size_t t = 0; t < targets; ++t) {
        ArrayRequire(
            result.roots[t].level.target.twice_spin.value_or(0) == two_s,
            ArrayErrorCode::kLayout);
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
