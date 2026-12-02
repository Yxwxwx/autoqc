#ifndef AUTOQC_CASPT2_CASPT2_HPP
#define AUTOQC_CASPT2_CASPT2_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "ic/caspt2_kernels.hpp"
#include "ic/driver.hpp"
#include "ic/effective.hpp"
#include "ic/integrals.hpp"
#include "ic/iteration.hpp"
#include "ic/metric.hpp"
#include "ic/nevpt2_kernels.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "mcscf/mcscf.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/linear_solver_storage.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"
#include "wick/multireference.hpp"
#include "wick/packed.hpp"

namespace autoqc {

enum class CASPT2Variant : std::uint8_t {
  kSS = 0,   // Single-state CASPT2
  kMS = 1,   // Multistate CASPT2
  kXMS = 2,  // Extended multistate CASPT2 (SA Fock model-space rotated)
};

enum class CASPT2Contraction : std::uint8_t {
  kSSSR = 0,  // State-specific contraction per reference state
  kMSMR = 1,  // Common multistate-multireference contracted basis
};

enum class CASPT2ShiftKind : std::uint8_t {
  kNone = 0,       // Unshifted CASPT2 (default)
  kReal = 1,       // Real level shift (eta > 0) with Hylleraas correction
  kImaginary = 2,  // Imaginary shift (sigma > 0) with Hylleraas correction
};

enum class CASPT2IPEAKind : std::uint8_t {
  kNone = 0,              // IPEA = 0 (default)
  kSpinorDiagonal = 1,    // Native spinor capacity-1 diagonal IPEA (socutils)
  kScalarOpenMolcas = 2,  // Scalar spin-free capacity-2 diagonal IPEA
};

struct CASPT2Options {
  CASPT2Variant variant = CASPT2Variant::kSS;
  CASPT2Contraction contraction = CASPT2Contraction::kMSMR;
  bool full_fock = true;  // Default: full Fock coupling (false = CASPT2-D)
  CASPT2ShiftKind shift_kind = CASPT2ShiftKind::kNone;
  double shift = 0.0;
  CASPT2IPEAKind ipea_kind = CASPT2IPEAKind::kNone;
  double ipea_shift = 0.0;
  ICMetricOptions metric{
      .threshold = 1e-8,
      .negative_tolerance = 1e-8,
      .hermitian_tolerance = 1e-8,
      .gram_refinement_tolerance = 1e-10,
      .null_rhs_tolerance = 1e-4,
      .refine_gram = true,
  };
  ICEffectiveOptions effective{};
  double singular_denominator_tolerance = 1e-12;
  double intruder_warning_tolerance = 1e-2;
  double residual_tolerance = 1e-9;
  std::size_t max_iterations = 200;
  std::size_t gmres_restart = 40;
  std::size_t state_index = 0;  // Target state for kSS
  bool semicanonicalize = true;
  std::size_t extra_frozen = 0;
  GtoBackend integral_backend = kGtoBackend;
  std::size_t workspace_limit = 512UZ * 1024 * 1024;

  ICIterationOptions execution{};

  void Validate(bool is_spinor) const {
    ArrayRequire(variant <= CASPT2Variant::kXMS, ArrayErrorCode::kLayout);
    ArrayRequire(contraction <= CASPT2Contraction::kMSMR,
                 ArrayErrorCode::kLayout);
    ArrayRequire(shift_kind <= CASPT2ShiftKind::kImaginary,
                 ArrayErrorCode::kLayout);
    ArrayRequire(ipea_kind <= CASPT2IPEAKind::kScalarOpenMolcas,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(shift) && shift >= 0.0,
                 ArrayErrorCode::kNumeric);
    ArrayRequire(std::isfinite(ipea_shift) && ipea_shift >= 0.0,
                 ArrayErrorCode::kNumeric);
    if (shift_kind == CASPT2ShiftKind::kNone) {
      ArrayRequire(shift == 0.0, ArrayErrorCode::kNumeric);
    }
    if (ipea_kind == CASPT2IPEAKind::kNone) {
      ArrayRequire(ipea_shift == 0.0, ArrayErrorCode::kNumeric);
    } else if (ipea_kind == CASPT2IPEAKind::kSpinorDiagonal) {
      ArrayRequire(is_spinor, ArrayErrorCode::kLayout);
    } else if (ipea_kind == CASPT2IPEAKind::kScalarOpenMolcas) {
      ArrayRequire(!is_spinor, ArrayErrorCode::kLayout);
    }
    ArrayRequire(std::isfinite(singular_denominator_tolerance) &&
                     singular_denominator_tolerance > 0.0 &&
                     std::isfinite(residual_tolerance) &&
                     residual_tolerance > 0.0 && max_iterations > 0 &&
                     gmres_restart > 0,
                 ArrayErrorCode::kNumeric);
    metric.Validate();
    effective.Validate();
  }
};

struct CASPT2ClassReport {
  ICSector sector = ICSector::kCCVV;
  std::string_view name;
  double energy = 0.0;
  std::size_t raw_active_dim = 0;
  std::size_t kept_active_dim = 0;
  std::size_t n_tuples = 0;
  double min_denominator = 0.0;
  double min_abs_denominator = 0.0;
  double max_null_rhs = 0.0;
  double metric_herm_defect = 0.0;
  double active_fock_herm_defect = 0.0;
};

template <LapackScalar T>
struct CASPT2Result {
  CASPT2Result() = default;
  CASPT2Result(const CASPT2Result&) = delete;
  CASPT2Result& operator=(const CASPT2Result&) = delete;
  CASPT2Result(CASPT2Result&&) = default;
  CASPT2Result& operator=(CASPT2Result&&) = delete;
  ~CASPT2Result() = default;

  // Molecular entry points retain the allocator until all buffers are freed.
  std::shared_ptr<const MoleOwner> resource_owner;
  std::shared_ptr<BudgetAllocator<true>> iteration_owner;
  CASPT2Variant variant = CASPT2Variant::kSS;
  CASPT2Contraction contraction = CASPT2Contraction::kMSMR;
  bool full_fock = true;
  std::size_t n_states = 0;
  Buffer<double> ref_energies;
  Buffer<double> fock_e0;  // E^(0) = <Psi | F_NO | Psi> per state
  Buffer<double> total_energies;
  Buffer<double> corr_energies;
  Buffer<std::complex<double>> complex_eigenvalues;
  Buffer<T> h_ref;           // [n_states, n_states]
  Buffer<T> f_model;         // [n_states, n_states]
  Buffer<T> h_eff;           // [n_states, n_states]
  Buffer<T> mixing_vectors;  // [n_states, n_states]
  Buffer<std::complex<double>> left_vectors;
  Buffer<std::complex<double>> right_vectors;
  ICEffectiveReport effective_report{};
  std::array<double, kICExternalSectorCount> sector_energies{};
  std::array<CASPT2ClassReport, kICScalarFamilyCount> class_reports{};
  std::size_t class_report_count = 0;
  double e_ref = 0.0;
  double e_corr = 0.0;
  double e_projected = 0.0;
  double e_shift_correction = 0.0;
  double e_total = 0.0;
  double max_solver_residual = 0.0;
  double min_abs_denominator = 0.0;
  bool intruder_warning = false;
  std::size_t total_iterations = 0;
  ICIterationProfile profile{};
  bool rotated_model_fock = false;
  double wall_seconds = 0.0;
};

// ============================================================================
// IPEA Diagonal Weights
// ============================================================================

// Compute primitive active IPEA occupation weight w_mu for each active basis
// index mu in class `cls`, given diagonal active occupations n_occ[0..n_a-1].
// Spinor capacity = 1.0: active creator p -> n_p, active annihilator q ->
// 1-n_q. Scalar capacity = 2.0: active creator p -> n_p/2, active annihilator q
// -> 1-n_q/2.
template <LapackScalar T>
void CASPT2FillIPEAWeights(std::size_t cls, std::span<const double> n_occ,
                           std::span<double> weights) {
  const auto na = n_occ.size();
  ArrayRequire(weights.size() == ICClassActiveDim<T>(cls, na),
               ArrayErrorCode::kShape);
  const double inv_cap = std::same_as<T, double> ? 0.5 : 1.0;
  const auto cre = [&](std::size_t p) {
    return std::clamp(n_occ[p] * inv_cap, 0.0, 1.0);
  };
  const auto ann = [&](std::size_t q) {
    return std::clamp(1.0 - n_occ[q] * inv_cap, 0.0, 1.0);
  };

  std::size_t mu = 0;
  if constexpr (!std::same_as<T, double>) {
    switch (as<ICSector>(cls)) {
      case ICSector::kCCVV:
        weights[0] = 0.0;
        break;
      case ICSector::kCAVV:  // a†_r a†_s a_a a_i: ann a
        for (std::size_t a = 0; a < na; ++a) {
          weights[mu++] = ann(a);
        }
        break;
      case ICSector::kCCAV:  // a†_r a†_a a_j a_i: cre a
        for (std::size_t a = 0; a < na; ++a) {
          weights[mu++] = cre(a);
        }
        break;
      case ICSector::kAAVV:  // a†_r a†_s a_b a_a: ann a, b
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            weights[mu++] = ann(a) + ann(b);
          }
        }
        break;
      case ICSector::kCCAA:  // a†_a a†_b a_j a_i: cre a, b
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            weights[mu++] = cre(a) + cre(b);
          }
        }
        break;
      case ICSector::kCAAV:  // comp0: 0; comp1: a†_r a†_a a_b a_i (cre a, ann
                             // b)
        weights[mu++] = 0.0;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            weights[mu++] = cre(a) + ann(b);
          }
        }
        break;
      case ICSector::kAAAV:  // comp0: ann a; comp1: a†_r a†_a a_c a_b (cre a,
                             // ann b, c)
        for (std::size_t a = 0; a < na; ++a) {
          weights[mu++] = ann(a);
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            for (std::size_t c = b + 1; c < na; ++c) {
              weights[mu++] = cre(a) + ann(b) + ann(c);
            }
          }
        }
        break;
      case ICSector::kCAAA:  // comp0: cre a; comp1: a†_a a†_b a_c a_i (cre a,
                             // b, ann c)
        for (std::size_t a = 0; a < na; ++a) {
          weights[mu++] = cre(a);
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            for (std::size_t c = 0; c < na; ++c) {
              weights[mu++] = cre(a) + cre(b) + ann(c);
            }
          }
        }
        break;
      default:
        break;
    }
  } else {
    switch (as<ICScalarFamily>(cls)) {
      case ICScalarFamily::kCCVVPlus:
      case ICScalarFamily::kCCVVMinus:
        weights[0] = 0.0;
        break;
      case ICScalarFamily::kCAVVPlus:
      case ICScalarFamily::kCAVVMinus:
        for (std::size_t a = 0; a < na; ++a) {
          weights[mu++] = ann(a);
        }
        break;
      case ICScalarFamily::kCCAVPlus:
      case ICScalarFamily::kCCAVMinus:
        for (std::size_t a = 0; a < na; ++a) {
          weights[mu++] = cre(a);
        }
        break;
      case ICScalarFamily::kAAVVPlus:
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a; b < na; ++b) {
            weights[mu++] = ann(a) + ann(b);
          }
        }
        break;
      case ICScalarFamily::kAAVVMinus:
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            weights[mu++] = ann(a) + ann(b);
          }
        }
        break;
      case ICScalarFamily::kCCAAPlus:
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a; b < na; ++b) {
            weights[mu++] = cre(a) + cre(b);
          }
        }
        break;
      case ICScalarFamily::kCCAAMinus:
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            weights[mu++] = cre(a) + cre(b);
          }
        }
        break;
      case ICScalarFamily::kCAAV:
        weights[mu++] = 0.0;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            weights[mu++] = cre(a) + ann(b);
          }
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            weights[mu++] = cre(a) + ann(b);
          }
        }
        break;
      case ICScalarFamily::kAAAV:
        for (std::size_t a = 0; a < na; ++a) {
          weights[mu++] = ann(a);
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            for (std::size_t c = 0; c < na; ++c) {
              weights[mu++] = cre(a) + ann(b) + ann(c);
            }
          }
        }
        break;
      case ICScalarFamily::kCAAA:
        for (std::size_t a = 0; a < na; ++a) {
          weights[mu++] = cre(a);
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            for (std::size_t c = 0; c < na; ++c) {
              weights[mu++] = cre(a) + cre(b) + ann(c);
            }
          }
        }
        break;
    }
  }
}

template <LapackScalar T>
T CASPT2Dot(std::span<const T> x, std::span<const T> y) {
  const NDArraySpace<T> space(x.size());
  return space.Dotc(NDArray<const T, 1>(x, {x.size()}),
                    NDArray<const T, 1>(y, {y.size()}));
}

// ============================================================================
// Core CASPT2 Solver (Single-State, MS-CASPT2, XMS-CASPT2; SS-SR & MS-MR)
// ============================================================================

template <LapackScalar T, class Fetch>
void CASPT2ShiftClassInto(const ICPreparedClass<T>& block, Fetch&& fetch,
                          std::span<T> overlap, Allocator allocator) {
  const auto d = block.d_act, m = block.n_model, nt = block.n_tuples;
  if (!d || !nt) {
    return;
  }
  const auto md = block.TotalActDim();
  auto product = AllocateSolverBuffer<T>(allocator, ArrayMultiply(nt, d));
  for (std::size_t i = 0; i < m; ++i) {
    const auto left = fetch(i, 0);
    if (left.empty()) {
      continue;
    }
    for (std::size_t k = 0; k < m; ++k) {
      const auto right = fetch(k, 1);
      if (right.empty()) {
        continue;
      }
      const NDArray<const T, 2> sik(block.metric.Span(), {d, d},
                                    {as<std::ptrdiff_t>(md), 1},
                                    i * d * md + k * d);
      MatmulInto(NDArray<const T, 2>(right, {nt, d}), sik.TransposeView({1, 0}),
                 NDArray<T, 2>(product.Span(), {nt, d}));
      overlap[i * m + k] += CASPT2Dot<T>(left, product.Span());
    }
  }
}

template <LapackScalar T, std::size_t classes>
void CASPT2AccumulateShiftOverlap(
    const ICPreparedBundle<T>& full_bundle,
    std::span<const std::array<Buffer<T>, classes>> amplitudes,
    std::span<T> overlap, Allocator allocator) {
  for (std::size_t c = 0; c < classes; ++c) {
    CASPT2ShiftClassInto<T>(
        full_bundle.classes[c],
        [&](std::size_t k, int) { return amplitudes[k][c].Span(); }, overlap,
        allocator);
  }
}

template <LapackScalar T>
void CASPT2SolveEffectiveHamiltonian(CASPT2Result<T>& res,
                                     std::span<const double> reference_energies,
                                     ICEffectiveOptions options,
                                     Allocator allocator) {
  const auto n_m = res.n_states;
  res.ref_energies = AllocateSolverBuffer<double>(allocator, n_m);
  std::ranges::copy(reference_energies, res.ref_energies.Span().begin());
  res.total_energies = AllocateSolverBuffer<double>(allocator, n_m);
  res.corr_energies = AllocateSolverBuffer<double>(allocator, n_m);
  res.complex_eigenvalues =
      AllocateSolverBuffer<std::complex<double>>(allocator, n_m);
  res.mixing_vectors = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  res.left_vectors =
      AllocateSolverBuffer<std::complex<double>>(allocator, n_m * n_m);
  res.right_vectors =
      AllocateSolverBuffer<std::complex<double>>(allocator, n_m * n_m);

  options.mode = ICEffectiveMode::kHermitian;
  res.effective_report = SolveEffectiveHamiltonianInto<T>(
      NDArray<const T, 2>(res.h_eff.Span(), {n_m, n_m}),
      NDArray<double, 1>(res.total_energies.Span(), {n_m}),
      NDArray<std::complex<double>, 1>(res.complex_eigenvalues.Span(), {n_m}),
      NDArray<T, 2>(res.mixing_vectors.Span(), {n_m, n_m}),
      NDArray<std::complex<double>, 2>(res.left_vectors.Span(), {n_m, n_m}),
      NDArray<std::complex<double>, 2>(res.right_vectors.Span(), {n_m, n_m}),
      allocator, options);

  for (std::size_t i = 0; i < n_m; ++i) {
    res.corr_energies.Span()[i] =
        res.total_energies.Span()[i] - res.ref_energies.Span()[i];
  }
}

template <LapackScalar T>
ICReference<T> CASPT2RotateReference(
    const ICReference<T>& reference, const ICMOIntegrals<T>& ints,
    std::span<const T> fock, std::span<double> e0, std::span<T> rotated_fock,
    Allocator allocator, ExecutionContext* context) {
  const auto n_m = reference.n_states;
  auto f_sym = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  for (std::size_t i = 0; i < n_m; ++i) {
    for (std::size_t j = 0; j < n_m; ++j) {
      f_sym.Span()[i * n_m + j] =
          T{0.5} * (fock[i * n_m + j] + ArrayConjugate(fock[j * n_m + i]));
    }
  }
  auto u_xms = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  const auto ws = EighWorkspace<T>(n_m);
  auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
  auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
  auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
  const int info = EighInto(
      NDArray<const T, 2>(f_sym.Span(), {n_m, n_m}),
      NDArray<double, 1>(e0, {n_m}), NDArray<T, 2>(u_xms.Span(), {n_m, n_m}),
      LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
  ArrayRequire(info == 0, ArrayErrorCode::kBackend);
  std::ranges::fill(rotated_fock, T{});
  for (std::size_t i = 0; i < n_m; ++i) {
    rotated_fock[i * n_m + i] = T(e0[i]);
  }
  return reference.RotateStates(NDArray<const T, 2>(u_xms.Span(), {n_m, n_m}),
                                ints, allocator, context);
}

template <LapackScalar T>
std::optional<ICReference<T>> CASPT2PrepareModelFock(
    const ICMOIntegrals<T>& ints, const ICReference<T>& base_ref, bool rotate,
    std::span<double> e0_vals, std::span<T> f_model_rot, Allocator allocator,
    ExecutionContext* context) {
  const auto n_m = base_ref.n_states;
  const auto na = ints.dims.n_active;
  // Compute model-space Fock matrix F_model[I, J] = sum_{u,v in A} F_AA[u,v]
  // RDM1^{IJ}[u,v].
  auto f_model_raw = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  const auto f_aa =
      ints.FockBlock(MROrbitalDomain::kActive, MROrbitalDomain::kActive);
  for (std::size_t b = 0; b < n_m; ++b) {
    for (std::size_t k = b; k < n_m; ++k) {
      const auto r1 = base_ref.ComputeRDM(b, k, 1, allocator, context);
      T acc{};
      for (std::size_t u = 0; u < na; ++u) {
        for (std::size_t v = 0; v < na; ++v) {
          acc += f_aa.At({u, v}) * r1.rdm1.Span()[u * na + v];
        }
      }
      f_model_raw.Span()[b * n_m + k] = acc;
      if (b != k) {
        f_model_raw.Span()[k * n_m + b] = ArrayConjugate(acc);
      }
    }
  }

  // Optional XMS rotation: diagonalize F_model = U diag(e0) U^H.
  if (rotate) {
    return CASPT2RotateReference<T>(base_ref, ints, f_model_raw.Span(), e0_vals,
                                    f_model_rot, allocator, context);
  }
  std::ranges::copy(f_model_raw.Span(), f_model_rot.begin());
  for (std::size_t i = 0; i < n_m; ++i) {
    e0_vals[i] = std::real(f_model_raw.Span()[i * n_m + i]);
  }
  return std::nullopt;
}

template <LapackScalar T>
CASPT2Result<T> RunCASPT2(
    const ICMOIntegrals<T>& ints_in, const ICReference<T>& ref_in,
    const CASPT2Options& options, Allocator allocator,
    ExecutionContext* context = nullptr,
    std::optional<NDArray<const T, 2>> external_sa_rdm1 = std::nullopt) {
  const Timer<> timer;
  constexpr bool kSpinor = !std::same_as<T, double>;
  constexpr std::size_t kClasses = ICClassCount<T>();
  constexpr std::size_t kChannels = ICChannelCount<T>();
  options.Validate(kSpinor);
  ref_in.Validate(ints_in);
  const auto limit =
      ICCommonCapacity(context, ICIterationLimit(options.execution, context));
  CASPT2Result<T> res;
  CollectivePhase(context, [&] {
    res.profile.memory = ICIterationPreflight<T>(
        ints_in.dims,
        options.variant == CASPT2Variant::kSS ? 1UZ : ref_in.n_states,
        ICIntegralDemand::kCASPT2,
        ICResolveRDMLayout<T>(options.execution.rdm_layout,
                              ints_in.dims.n_active),
        limit, options.execution.storage);
    res.iteration_owner = std::allocate_shared<BudgetAllocator<true>>(
        ResourceAllocator<BudgetAllocator<true>>(allocator), allocator, limit);
  });
  allocator = res.iteration_owner->GetAllocator();

  if (options.ipea_kind != CASPT2IPEAKind::kNone && options.ipea_shift > 0.0) {
    msg::println<2>(
        "CASPT2 warning: nonzero IPEA shift ({:.4f} Eh, kind={}) modifies H0.",
        options.ipea_shift, as<int>(options.ipea_kind));
  }

  const bool is_ss = (options.variant == CASPT2Variant::kSS);
  std::optional<ICReference<T>> ss_ref_opt;
  if (is_ss) {
    ArrayRequire(options.state_index < ref_in.n_states,
                 ArrayErrorCode::kBounds);
    const std::array sel{options.state_index};
    ss_ref_opt.emplace(ref_in.Subset(sel, ints_in, allocator, context));
  }
  const ICReference<T>& base_ref = is_ss ? *ss_ref_opt : ref_in;
  const auto n_m = base_ref.n_states;
  const auto na = ints_in.dims.n_active;
  ArrayRequire(n_m > 0 && na == base_ref.n_active, ArrayErrorCode::kShape);

  const bool use_msmr =
      is_ss || (options.contraction == CASPT2Contraction::kMSMR);
  const bool do_xms_rotate =
      (n_m > 1) && (options.variant == CASPT2Variant::kXMS || use_msmr);
  const bool use_state_specific_fock =
      (n_m > 1) && (options.variant == CASPT2Variant::kMS) &&
      (options.contraction == CASPT2Contraction::kSSSR) &&
      !external_sa_rdm1.has_value();

  // Build common (SA or SS) Fock for XMS / MS-MR / SS.
  const Timer<> orbital_timer;
  auto ints = ints_in.Clone(allocator);
  const NDArray<const T, 2> fock_rdm1 =
      external_sa_rdm1.has_value()
          ? *external_sa_rdm1
          : NDArray<const T, 2>(base_ref.sa_rdm1.Span(), {na, na});
  Buffer<double> eps_i, eps_e;
  ICPrepareFockAndOrbitals(ints, fock_rdm1, options.semicanonicalize, allocator,
                           eps_i, eps_e, context);

  res.profile.orbital_seconds = orbital_timer.Elapsed().wall;
  auto e0_vals = AllocateSolverBuffer<double>(allocator, n_m);
  auto f_model_rot = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  const auto rot_ref_opt =
      CASPT2PrepareModelFock<T>(ints, base_ref, do_xms_rotate, e0_vals.Span(),
                                f_model_rot.Span(), allocator, context);
  const ICReference<T>& ref = rot_ref_opt ? *rot_ref_opt : base_ref;

  // Prepare active S, ActiveFock, and RHS across all states in `ref`.
  auto prep_flags = options.execution.Preparation<T>(na);
  prep_flags.stream_active_matrices = res.profile.memory.stream_active_matrices;
  prep_flags.need_metric = true;
  prep_flags.need_dyall = false;
  prep_flags.need_active_fock = true;
  prep_flags.need_rhs = true;
  prep_flags.max_rdm_rank = 4;

  // For SS-SR with state-specific Fock, evaluate each state's amplitudes
  // and cross-state couplings in that state's semicanonical I/E frame.
  // The CAS reference is unchanged up to phase under these I/E rotations.

  const auto cache_budget =
      ICRDMCacheBudget(res.profile.memory, options.execution.storage,
                       res.iteration_owner->AvailableBytes());

  PmrResource pmr(allocator);
  res.rotated_model_fock = do_xms_rotate;
  res.variant = options.variant;
  res.contraction = options.contraction;
  res.full_fock = options.full_fock;
  res.n_states = n_m;
  res.class_report_count = kClasses;
  res.h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(ref.h_ref.Span(), res.h_ref.Span().begin());
  res.f_model = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(f_model_rot.Span(), res.f_model.Span().begin());
  res.fock_e0 = AllocateSolverBuffer<double>(allocator, n_m);
  std::ranges::copy(e0_vals.Span(), res.fock_e0.Span().begin());

  struct OrthClassData {
    std::size_t d_raw = 0;  // m_sub * d_act
    std::size_t r = 0;      // kept active dim
    std::size_t n_tuples = 0;
    std::size_t offset = 0;  // flat offset in global orth vector
    std::pmr::vector<ICExternalTuple> tuples;
    Buffer<T> transform, source;
    double max_null_rhs = 0;
    Buffer<T> f_orth;     // [r, r]
    Buffer<double> spec;  // [r]
    Buffer<T> z_eig;      // [r, r]
    Buffer<T> z_conjugate;
    NDArray<const T, 2> Transform() const {
      return {transform.Span(), {d_raw, r}};
    }
    explicit OrthClassData(std::pmr::memory_resource* rsc) : tuples(rsc) {}
  };

  auto build_orth_classes = [&](const ICMOIntegrals<T>& ints_loc,
                                ICPreparedBundle<T>& bdl,
                                std::span<const double> ei_loc,
                                std::span<const double> ee_loc,
                                std::span<const double> n_occ_ipea,
                                std::pmr::vector<OrthClassData>& oclasses,
                                std::size_t& total_orth_dim,
                                ICTransitionStore<T>& transition) {
    const Timer<> basis_timer;
    oclasses.clear();
    oclasses.reserve(kClasses);
    total_orth_dim = 0;
    for (std::size_t c = 0; c < kClasses; ++c) {
      auto& oc = oclasses.emplace_back(&pmr);
      transition.LoadClass(bdl, c, prep_flags);
      CollectivePhase(context, [&] {
        auto& blk = bdl.classes[c];
        auto metric_buffer = std::move(blk.metric);
        auto f_prim = std::move(blk.active_fock);
        oc.d_raw = blk.TotalActDim();
        oc.n_tuples = blk.n_tuples;
        oc.offset = total_orth_dim;
        oc.tuples = ICEnumerateExternalTuples<T>(c, ints_loc.dims, ei_loc,
                                                 ee_loc, &pmr);
        if (oc.d_raw == 0 || oc.n_tuples == 0) {
          return;
        }

        const NDArray<const T, 2> s_mat(metric_buffer.Span(),
                                        {oc.d_raw, oc.d_raw});
        auto metric = ICMetricSpace<T>::Build(s_mat, allocator, allocator,
                                              options.metric);
        oc.r = metric.KeptDimension();
        if (oc.r == 0) {
          blk.source = {};
          return;
        }

        // Assemble primitive ActiveFock + optional IPEA diagonal shift
        if (options.ipea_kind != CASPT2IPEAKind::kNone &&
            options.ipea_shift > 0.0) {
          auto w_ipea = AllocateSolverBuffer<double>(allocator, blk.d_act);
          CASPT2FillIPEAWeights<T>(c, n_occ_ipea, w_ipea.Span());
          for (std::size_t st = 0; st < blk.n_model; ++st) {
            for (std::size_t mu = 0; mu < blk.d_act; ++mu) {
              const auto row = st * blk.d_act + mu;
              const double s_diag = std::max(
                  0.0, std::real(metric_buffer.Span()[row * oc.d_raw + row]));
              f_prim.Span()[row * oc.d_raw + row] +=
                  T(options.ipea_shift * w_ipea.Span()[mu] * s_diag);
            }
          }
        }

        // F_orth = X^H * F_prim * X
        const auto x_view = metric.Transform();
        const auto columns = blk.n_model;
        oc.source = AllocateSolverBuffer<T>(
            allocator,
            ArrayMultiply(oc.n_tuples, ArrayMultiply(oc.r, columns)));
        for (std::size_t t = 0; t < oc.n_tuples; ++t) {
          const NDArray<const T, 2> rhs(
              blk.source.Span().subspan(t * oc.d_raw * columns,
                                        oc.d_raw * columns),
              {oc.d_raw, columns});
          oc.max_null_rhs = std::max(
              oc.max_null_rhs,
              metric.CheckNullSpaceRhs(rhs, options.metric.null_rhs_tolerance));
          MatmulInto(x_view.Adjoint(), rhs,
                     NDArray<T, 2>(oc.source.Span().subspan(t * oc.r * columns,
                                                            oc.r * columns),
                                   {oc.r, columns}));
        }
        blk.source = {};
        oc.transform = std::move(metric).TakeTransform();
        metric = {};
        oc.f_orth = AllocateSolverBuffer<T>(allocator, oc.r * oc.r);
        auto fx = AllocateSolverBuffer<T>(allocator, oc.d_raw * oc.r);
        MatmulInto(NDArray<const T, 2>(f_prim.Span(), {oc.d_raw, oc.d_raw}),
                   x_view, NDArray<T, 2>(fx.Span(), {oc.d_raw, oc.r}));
        MatmulInto(x_view.Adjoint(),
                   NDArray<const T, 2>(fx.Span(), {oc.d_raw, oc.r}),
                   NDArray<T, 2>(oc.f_orth.Span(), {oc.r, oc.r}));
        // Hermitianize F_orth
        for (std::size_t i = 0; i < oc.r; ++i) {
          for (std::size_t j = i; j < oc.r; ++j) {
            const T v =
                T{0.5} * (oc.f_orth.Span()[i * oc.r + j] +
                          ArrayConjugate(oc.f_orth.Span()[j * oc.r + i]));
            oc.f_orth.Span()[i * oc.r + j] = v;
            oc.f_orth.Span()[j * oc.r + i] = ArrayConjugate(v);
          }
        }

        // Eigendecompose F_orth = Z diag(spec) Z^H for exact intra-class
        // inverse
        oc.spec = AllocateSolverBuffer<double>(allocator, oc.r);
        oc.z_eig = AllocateSolverBuffer<T>(allocator, oc.r * oc.r);
        const auto ws = EighWorkspace<T>(oc.r);
        auto ws_s = AllocateSolverBuffer<T>(allocator, ws.scalar);
        auto ws_r = AllocateSolverBuffer<double>(allocator, ws.real);
        auto ws_i = AllocateSolverBuffer<int>(allocator, ws.integer);
        const int info =
            EighInto(NDArray<const T, 2>(oc.f_orth.Span(), {oc.r, oc.r}),
                     NDArray<double, 1>(oc.spec.Span(), {oc.r}),
                     NDArray<T, 2>(oc.z_eig.Span(), {oc.r, oc.r}),
                     LapackWorkspace<T>{ws_s.Span(), ws_r.Span(), ws_i.Span()});
        ArrayRequire(info == 0, ArrayErrorCode::kBackend);

        if constexpr (kSpinor) {
          oc.z_conjugate =
              AllocateSolverBuffer<T>(allocator, ArrayMultiply(oc.r, oc.r));
          CopyInto(
              NDArray<const T, 2>(oc.z_eig.Span(), {oc.r, oc.r}).Conjugate(),
              NDArray<T, 2>(oc.z_conjugate.Span(), {oc.r, oc.r}));
        }
        total_orth_dim =
            ArraySizeAdd(total_orth_dim, ArrayMultiply(oc.n_tuples, oc.r));
      });
    }
    CollectivePhase(context, [&] { transition.FinishClasses(res.profile); });
    res.profile.basis_seconds += basis_timer.Elapsed().wall;
  };

  using OffDiagData = std::conditional_t<kSpinor, ICSpinorCASPT2OffDiagData,
                                         ICScalarCASPT2OffDiagData>;
  using OffDiagMeta = std::conditional_t<kSpinor, ICSpinorCASPT2OffDiagMeta,
                                         ICScalarCASPT2OffDiagMeta>;
  std::optional<ICMRProgramRunner<T, OffDiagData>> offdiag_runner;
  std::optional<ICIterationChannels<T>> channels;
  Buffer<T> spectral_work;
  auto prepare_operator = [&](const auto& block_ints, const auto& classes,
                              std::size_t states, bool local_pairs) {
    std::size_t scratch = 0;
    for (const auto& c : classes) {
      scratch = std::max(scratch, ArrayMultiply(c.n_tuples, c.r));
    }
    if (spectral_work.Size() < scratch) {
      spectral_work = AllocateSolverBuffer<T>(allocator, scratch);
    }
    if (options.full_fock && scratch && local_pairs) {
      channels.emplace(block_ints, classes, states, allocator);
      offdiag_runner.emplace();
    } else {
      offdiag_runner.reset();
      channels.reset();
    }
  };
  const WickExecutionPolicy wick_policy{
      .einsum = {DefaultThreadLimit(), EinsumThreading::kAuto},
      .operand_cache_bytes = options.execution.operand_cache_bytes};
  auto run_offdiag = [&]<bool prepare_only>(const ICMOIntegrals<T>& ints_loc,
                                            ICTransitionStore<T>& rdm3_pairs) {
    rdm3_pairs.template ForEach<prepare_only>([&](std::size_t b, std::size_t k,
                                                  const auto& rdm, bool adjoint,
                                                  std::uint64_t epoch) {
      offdiag_runner->template Run<prepare_only>(
          ints_loc, rdm, channels->Amplitudes(k), allocator,
          options.workspace_limit,
          [&](const auto& ws) {
            channels->template Gather<OffDiagMeta>(b, ws);
          },
          adjoint, &res.profile.wick_binding_seconds,
          &res.profile.wick_action_seconds, wick_policy, epoch, {},
          options.execution.use_symmetry, rdm3_pairs.HasStateSymmetry(),
          rdm3_pairs.Sector(ints_loc.symmetry, b, k));
    });
  };
  auto apply_full_fock_orth = [&](const ICMOIntegrals<T>& ints_loc,
                                  ICTransitionStore<T>& rdm3_pairs,
                                  std::span<const OrthClassData> oclasses,
                                  double e0_shift, std::span<const T> y_in,
                                  std::span<T> ay_out, bool include_offdiag) {
    const Timer<> action_timer;
    std::ranges::fill(ay_out, T{});

    // 1. Diagonal-class part: (F_orth + (delta_orb - e0_shift) I) y
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto& oc = oclasses[c];
      if (oc.r == 0 || oc.n_tuples == 0) {
        continue;
      }
      const auto [first, last] = ICOwnedRange(oc.n_tuples, context);
      if (first == last) {
        continue;
      }
      const auto m = last - first, off = oc.offset + first * oc.r;
      const NDArray<const T, 2> f_mat(oc.f_orth.Span(), {oc.r, oc.r});
      const NDArray<const T, 2> y_mat(y_in.subspan(off, m * oc.r), {m, oc.r});
      const NDArray<T, 2> ay_mat(ay_out.subspan(off, m * oc.r), {m, oc.r});
      MatmulInto(y_mat, f_mat.TransposeView({1, 0}), ay_mat);
      for (std::size_t t = 0; t < m; ++t) {
        const T d_shift = T(oc.tuples[first + t].delta_orb - e0_shift);
        for (std::size_t p = 0; p < oc.r; ++p) {
          ay_mat.At({t, p}) += d_shift * y_mat.At({t, p});
        }
      }
    }

    if (include_offdiag) {
      ++res.profile.operator_applications;
      CollectivePhase(context, [&] {
        if (!rdm3_pairs.HasLocalPairs()) {
          return;
        }
        channels->Lift(y_in);
        run_offdiag.template operator()<false>(ints_loc, rdm3_pairs);
        channels->ProjectAdd(ay_out);
      });
    }
    if (context && context->Size() > 1) {
      context->Sum(ay_out);
    }
    res.profile.operator_seconds += action_timer.Elapsed().wall;
  };

  // Diagonal-block exact inverse preconditioner:
  //   mode 0 (none/real): (F_orth + (delta_orb - e0 + eta) I)^{-1}
  //   mode 1 (imaginary): ((F_orth + (delta_orb - e0) I)^2 + sigma^2 I)^{-1}
  auto apply_diag_precond =
      [&](std::span<const OrthClassData> oclasses, double e0_shift,
          bool imag_sq_mode, double shift_val, std::span<const T> r_in,
          std::span<T> z_out, double& min_den_out, double& min_abs_den_out) {
        std::ranges::fill(z_out, T{});
        for (std::size_t c = 0; c < kClasses; ++c) {
          const auto& oc = oclasses[c];
          if (oc.r == 0 || oc.n_tuples == 0) {
            continue;
          }
          const NDArray<const T, 2> z_mat(oc.z_eig.Span(), {oc.r, oc.r});
          auto z_conj = z_mat;
          if constexpr (kSpinor) {
            z_conj = {oc.z_conjugate.Span(), {oc.r, oc.r}};
          }
          auto tmp = spectral_work.Span().first(oc.n_tuples * oc.r);
          MatmulInto(
              NDArray<const T, 2>(r_in.subspan(oc.offset, oc.n_tuples * oc.r),
                                  {oc.n_tuples, oc.r}),
              z_conj, NDArray<T, 2>(tmp, {oc.n_tuples, oc.r}));
          for (std::size_t t = 0; t < oc.n_tuples; ++t) {
            const double d_orb = oc.tuples[t].delta_orb - e0_shift;
            for (std::size_t p = 0; p < oc.r; ++p) {
              const double d0 = oc.spec.Span()[p] + d_orb;
              min_den_out = std::min(min_den_out, d0);
              min_abs_den_out = std::min(min_abs_den_out, std::abs(d0));
              double eff_den = 0.0;
              if (imag_sq_mode) {
                eff_den = d0 * d0 + shift_val * shift_val;
              } else {
                eff_den = d0 + shift_val;
              }
              ArrayRequire(std::isfinite(eff_den) &&
                               std::abs(eff_den) >
                                   options.singular_denominator_tolerance,
                           ArrayErrorCode::kNumeric);
              tmp[t * oc.r + p] /= T(eff_den);
            }
          }
          // Back-transform: z_out = tmp * Z^T = (Z * tmp^T)^T
          MatmulInto(NDArray<const T, 2>(tmp, {oc.n_tuples, oc.r}),
                     z_mat.TransposeView({1, 0}),
                     NDArray<T, 2>(z_out.subspan(oc.offset, oc.n_tuples * oc.r),
                                   {oc.n_tuples, oc.r}));
        }
      };

  // Solve one column K for given oclasses, b_orth, e0_shift, rdm3_pairs!
  auto solve_one_column = [&](const ICMOIntegrals<T>& ints_loc,
                              ICTransitionStore<T>& rdm3_pairs,
                              std::span<const OrthClassData> oclasses,
                              std::size_t n_orth, double e0_shift,
                              std::span<const T> b_orth, std::span<T> y_sol,
                              std::span<T> ay_unshifted, std::size_t& iters_acc,
                              double& max_res_acc, double& min_den_acc,
                              double& min_abs_den_acc) {
    std::ranges::fill(y_sol, T{});
    std::ranges::fill(ay_unshifted, T{});
    if (n_orth == 0) {
      return;
    }

    auto neg_b = AllocateSolverBuffer<T>(allocator, n_orth);
    for (std::size_t i = 0; i < n_orth; ++i) {
      neg_b.Span()[i] = -b_orth[i];
    }

    const bool is_imag = (options.shift_kind == CASPT2ShiftKind::kImaginary) &&
                         (options.shift > 0.0);
    const double real_shift =
        (options.shift_kind == CASPT2ShiftKind::kReal) ? options.shift : 0.0;

    if (!options.full_fock) {
      // CASPT2-D: exact single-shot direct solve via intra-class eigensystem!
      if (is_imag) {
        // y = -(A_D^2 + sigma^2 I)^{-1} A_D b
        auto ab = AllocateSolverBuffer<T>(allocator, n_orth);
        apply_full_fock_orth(ints_loc, rdm3_pairs, oclasses, e0_shift,
                             neg_b.Span(), ab.Span(), false);
        apply_diag_precond(oclasses, e0_shift, true, options.shift, ab.Span(),
                           y_sol, min_den_acc, min_abs_den_acc);
      } else {
        apply_diag_precond(oclasses, e0_shift, false, real_shift, neg_b.Span(),
                           y_sol, min_den_acc, min_abs_den_acc);
      }
      apply_full_fock_orth(ints_loc, rdm3_pairs, oclasses, e0_shift, y_sol,
                           ay_unshifted, false);
      return;
    }

    const auto blas =
        context ? context->Policy().blas : ConfiguredBlasCapabilities();
    const int blas_threads =
        context ? ThreadingFor(context->Policy()).blas_threads
                : (blas.local_thread_override ? DefaultThreadLimit()
                                              : blas.fixed_threads);
    const LinearSolverOptions controls{
        .tolerance = {.absolute = 0.0, .relative = options.residual_tolerance},
        .max_iterations = options.max_iterations,
        .max_matvecs =
            ArraySizeAdd(ArrayMultiply(2, options.max_iterations), 1),
        .restart = std::min(options.gmres_restart, n_orth),
        .stagnation_cycles = 0,
        .orthogonalization = {},
        .execution = {.max_threads = blas_threads, .blas = blas}};
    const auto solve = [&](auto&& apply_op, auto&& apply_pre,
                           std::span<const T> rhs) {
      ICWithSolverSpace<T>(
          context, allocator, n_orth,
          [&](const auto& space, ICDistributedCoordinates<T>* coordinates) {
            const auto local = space.StorageElements(1);
            const auto offset = coordinates ? coordinates->Offset() : 0UZ;
            res.profile.local_solver_elements =
                std::max(res.profile.local_solver_elements, local);
            res.profile.global_solver_elements =
                std::max(res.profile.global_solver_elements, n_orth);
            const NDArray<const T, 1> b(rhs.subspan(offset, local), {local});
            if (space.Norm(b) == 0.0) {
              return;
            }
            const auto resident = GmresWorkspace(space, controls);
            const auto solver_limit = ICCommonCapacity(
                context, res.iteration_owner->AvailableBytes());
            const bool disk =
                options.execution.storage == ICStorage::kOutOfCore ||
                (context && context->Size() > 1
                     ? context->MaxCount(resident.Bytes() > solver_limit) != 0
                     : resident.Bytes() > solver_limit);
            ArrayRequire(
                !disk || options.execution.storage != ICStorage::kInCore,
                ArrayErrorCode::kWorkspace);
            const auto plan = disk ? GmresWorkspaceWithVectors(space, controls,
                                                               4, solver_limit)
                                   : resident;
            res.profile.history_workspace_bytes =
                std::max(res.profile.history_workspace_bytes, plan.Bytes());
            Buffer<std::byte> backing;
            CollectivePhase(context, [&] {
              auto storage = plan.Allocate(allocator);
              ArrayRequire(static_cast<bool>(storage),
                           ArrayErrorCode::kWorkspace);
              backing = std::move(storage.Value());
            });
            SolverWorkspace work(plan, space, backing.Span());

            // Preserve errors from the physical callbacks across the solver
            // boundary.
            std::exception_ptr failure;
            const auto apply = [&](const auto& operation, auto in, auto out) {
              try {
                const std::span<const T> argument(in.data(), in.Size());
                const std::span<T> result(out.data(), out.Size());
                if (coordinates) {
                  coordinates->Apply(operation, argument, result);
                } else {
                  operation(argument, result);
                }
              } catch (...) {
                failure = std::current_exception();
                throw;
              }
            };
            const auto op = [&](auto in, auto out) {
              apply(apply_op, in, out);
            };
            const auto precondition = [&](auto in, auto out, SolverStep) {
              apply(apply_pre, in, out);
            };
            const auto solution =
                NDArray<T, 1>(y_sol.subspan(offset, local), {local});
            const auto report = [&] {
              if (!disk) {
                return GmresInto(space, op, precondition, b, solution, controls,
                                 work);
              }
#if defined(AUTOQC_USE_HDF5)
              std::optional<ICIterationRows<T>> history;
              CollectivePhase(context, [&] {
                const auto io_bytes =
                    std::min(64UZ << 10, solver_limit - plan.Bytes());
                history.emplace(
                    context, allocator, options.execution.scratch_dir,
                    ArraySizeAdd(ArrayMultiply(2, controls.restart), 1),
                    std::max(1UZ, local), io_bytes);
                res.profile.history_workspace_bytes =
                    std::max(res.profile.history_workspace_bytes,
                             ArraySizeAdd(plan.Bytes(), io_bytes));
              });
              const auto result =
                  GmresHistoryInto(space, op, precondition, b, solution,
                                   controls, work, *history);
              res.profile.history_read_bytes += history->Stats().read_bytes;
              res.profile.history_written_bytes +=
                  history->Stats().written_bytes;
              CollectivePhase(context, [&] { history->Finish(); });
              return result;
#else
              throw ArrayError(ArrayErrorCode::kBackend);
#endif
            }();
            if (failure) {
              std::rethrow_exception(failure);
            }
            ArrayRequire(report.status == SolverStatus::kConverged &&
                             report.final_verified && report.output_valid &&
                             report.true_residual <= report.threshold,
                         ArrayErrorCode::kNumeric);
            if (coordinates) {
              coordinates->Collect(y_sol.subspan(offset, local), y_sol);
            }
            const double rel = report.true_residual / report.tolerance_scale;
            iters_acc += report.iterations;
            max_res_acc = std::max(max_res_acc, rel);
          });
    };

    // Full Fock: matrix-free right-preconditioned GMRES!
    if (!is_imag) {
      auto apply_op = [&](std::span<const T> x, std::span<T> out) {
        apply_full_fock_orth(ints_loc, rdm3_pairs, oclasses, e0_shift, x, out,
                             true);
        if (real_shift != 0.0) {
          for (std::size_t i = 0; i < n_orth; ++i) {
            out[i] += T(real_shift) * x[i];
          }
        }
      };
      auto apply_pre = [&](std::span<const T> r, std::span<T> z) {
        apply_diag_precond(oclasses, e0_shift, false, real_shift, r, z,
                           min_den_acc, min_abs_den_acc);
      };
      solve(apply_op, apply_pre, neg_b.Span());
      apply_full_fock_orth(ints_loc, rdm3_pairs, oclasses, e0_shift, y_sol,
                           ay_unshifted, true);
    } else {
      // Imaginary shift (Forsberg-Malmqvist):
      //   Solve strictly HPD (A^2 + sigma^2 I) y = -A b!
      auto rhs_im = AllocateSolverBuffer<T>(allocator, n_orth);
      apply_full_fock_orth(ints_loc, rdm3_pairs, oclasses, e0_shift,
                           neg_b.Span(), rhs_im.Span(), true);
      auto tmp_a = AllocateSolverBuffer<T>(allocator, n_orth);
      const double sig2 = options.shift * options.shift;
      auto apply_op = [&](std::span<const T> x, std::span<T> out) {
        apply_full_fock_orth(ints_loc, rdm3_pairs, oclasses, e0_shift, x,
                             tmp_a.Span(), true);
        apply_full_fock_orth(ints_loc, rdm3_pairs, oclasses, e0_shift,
                             tmp_a.Span(), out, true);
        for (std::size_t i = 0; i < n_orth; ++i) {
          out[i] += T(sig2) * x[i];
        }
      };
      auto apply_pre = [&](std::span<const T> r, std::span<T> z) {
        apply_diag_precond(oclasses, e0_shift, true, options.shift, r, z,
                           min_den_acc, min_abs_den_acc);
      };
      solve(apply_op, apply_pre, rhs_im.Span());
      apply_full_fock_orth(ints_loc, rdm3_pairs, oclasses, e0_shift, y_sol,
                           ay_unshifted, true);
    }
  };

  // Diagonal active occupations for optional IPEA
  auto fill_occ = [&](NDArray<const T, 2> r1, Buffer<double>& occ) {
    occ = AllocateSolverBuffer<double>(allocator, na);
    for (std::size_t a = 0; a < na; ++a) {
      occ.Span()[a] = std::real(r1.At({a, a}));
    }
  };

  auto heff = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(ref.h_ref.Span(), heff.Span().begin());
  double min_den_global = std::numeric_limits<double>::infinity();
  double min_abs_den_global = std::numeric_limits<double>::infinity();

  if (use_msmr) {
    // ========================================================================
    // Path A: SS-CASPT2 (M=1), XMS-CASPT2 (MS-MR), or MS-CASPT2 (MS-MR)
    // ========================================================================
    ICTransitionStore<T> rdm3_pairs(ref, na, options.full_fock ? 3 : 0,
                                    *prep_flags.rdm_layout, options.execution,
                                    cache_budget, allocator, context);
    auto bundle = ICPrepareBundle<T>(ints, ref, prep_flags, eps_i.Span(),
                                     eps_e.Span(), allocator, context,
                                     options.workspace_limit, &rdm3_pairs);
    res.profile.preparation = bundle.profile;
    Buffer<double> n_occ;
    fill_occ(fock_rdm1, n_occ);

    std::pmr::vector<OrthClassData> oclasses(&pmr);
    std::size_t n_orth = 0;
    build_orth_classes(ints, bundle, eps_i.Span(), eps_e.Span(), n_occ.Span(),
                       oclasses, n_orth, rdm3_pairs);

    CollectivePhase(context, [&] {
      prepare_operator(ints, oclasses, n_m, rdm3_pairs.HasLocalPairs());
      if (channels) {
        run_offdiag.template operator()<true>(ints, rdm3_pairs);
      }
    });

    auto source = AllocateSolverBuffer<T>(allocator, n_orth);
    auto solution = AllocateSolverBuffer<T>(allocator, n_orth);
    auto image = AllocateSolverBuffer<T>(allocator, n_orth);
    std::optional<ICIterationBank<T>> columns;
    CollectivePhase(context, [&] {
      columns.emplace(ArrayMultiply(2, n_m), n_orth, options.execution, context,
                      allocator, res.iteration_owner->AvailableBytes());
      for (std::size_t c = 0; c < kClasses; ++c) {
        const auto& oc = oclasses[c];
        const auto& blk = bundle.classes[c];
        auto& rep = res.class_reports[c];
        rep.sector = ICClassSector<T>(c);
        rep.name = ICClassName<T>(c);
        rep.raw_active_dim = oc.d_raw;
        rep.kept_active_dim = oc.r;
        rep.n_tuples = oc.n_tuples;
        rep.metric_herm_defect = blk.metric_herm_defect;
        rep.active_fock_herm_defect = blk.active_fock_herm_defect;
        if (oc.r == 0 || oc.n_tuples == 0) {
          continue;
        }

        rep.min_denominator = rep.min_abs_denominator =
            std::numeric_limits<double>::infinity();
        auto tile = source.Span().first(oc.r);
        rep.max_null_rhs = oc.max_null_rhs;
        auto projected = std::move(oclasses[c].source);
        for (std::size_t t = 0; t < oc.n_tuples; ++t) {
          const auto xtb = projected.Span().subspan(t * oc.r * n_m, oc.r * n_m);
          for (std::size_t k = 0; k < n_m; ++k) {
            for (std::size_t p = 0; p < oc.r; ++p) {
              tile[p] = xtb[p * n_m + k];
            }
            columns->Write(k, oc.offset + t * oc.r, tile);
          }
        }
      }
    });
    for (std::size_t k = 0; k < n_m; ++k) {
      std::span<const T> rhs;
      CollectivePhase(context,
                      [&] { rhs = columns->Read(k, 0, source.Span()); });
      std::ranges::fill(solution.Span(), T{});
      const Timer<> solve_timer;
      solve_one_column(ints, rdm3_pairs, oclasses, n_orth, e0_vals.Span()[k],
                       rhs, solution.Span(), image.Span(), res.total_iterations,
                       res.max_solver_residual, min_den_global,
                       min_abs_den_global);
      res.profile.solver_seconds += solve_timer.Elapsed().wall;
      if (n_m == 1) {
        res.e_projected = std::real(CASPT2Dot<T>(rhs, solution.Span()));
      }
      for (std::size_t c = 0; c < kClasses; ++c) {
        const auto& oc = oclasses[c];
        auto& rep = res.class_reports[c];
        for (std::size_t t = 0; t < oc.n_tuples; ++t) {
          for (std::size_t j = 0; j < oc.r; ++j) {
            const auto i = oc.offset + t * oc.r + j;
            const auto den = oc.spec.Data()[j] +
                             (oc.tuples[t].delta_orb - e0_vals.Data()[k]);
            rep.min_denominator = std::min(rep.min_denominator, den);
            rep.min_abs_denominator =
                std::min(rep.min_abs_denominator, std::abs(den));
            rep.energy +=
                std::real(ArrayConjugate(solution.Data()[i]) *
                          image.Data()[i]) +
                2 * std::real(ArrayConjugate(rhs[i]) * solution.Data()[i]);
          }
        }
      }
      for (std::size_t i = 0; i < n_orth; ++i) {
        image.Data()[i] += T{2} * rhs[i];
      }
      CollectivePhase(context, [&] {
        columns->Write(k, 0, image.Span());
        columns->Write(n_m + k, 0, solution.Span());
      });
    }
    CollectivePhase(context, [&] { rdm3_pairs.Finish(res.profile); });
    if (offdiag_runner) {
      res.profile.wick_plan_builds += offdiag_runner->PlanBuilds();
    }
    for (std::size_t c = 0; c < kClasses; ++c) {
      auto& rep = res.class_reports[c];
      rep.energy /= as<double>(n_m);
      res.sector_energies[as<std::size_t>(rep.sector)] += rep.energy;
    }
    // G_ij = (A_i y_i + 2 b_i)^H y_j. The unshifted Hylleraas
    // correction is (G+G^H)/2, including for a shifted solve.
    auto gram = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n_m, n_m));
    std::ranges::fill(gram.Span(), T{});
    const auto ranks = context ? as<std::size_t>(context->Size()) : 1UZ;
    const auto rank = context ? as<std::size_t>(context->Rank()) : 0UZ;
    const auto per = n_orth / ranks, extra = n_orth % ranks;
    const auto first = rank * per + std::min(rank, extra);
    const auto last = first + per + as<std::size_t>(rank < extra);
    CollectivePhase(context, [&] {
      for (auto off = first; off < last;) {
        const auto count = std::min(4096UZ, last - off);
        for (std::size_t i = 0; i < n_m; ++i) {
          const auto h = columns->Read(i, off, image.Span().first(count));
          for (std::size_t j = 0; j < n_m; ++j) {
            const auto y =
                columns->Read(n_m + j, off, solution.Span().first(count));
            gram.Data()[i * n_m + j] += CASPT2Dot<T>(h, y);
          }
        }
        off += count;
      }
      columns->Finish(res.profile);
    });
    if (ranks > 1) {
      context->Sum(gram.Span());
    }
    for (std::size_t i = 0; i < n_m; ++i) {
      for (std::size_t j = 0; j < n_m; ++j) {
        heff.Data()[i * n_m + j] +=
            T{0.5} * (gram.Data()[i * n_m + j] +
                      ArrayConjugate(gram.Data()[j * n_m + i]));
      }
    }
    if (n_m == 1) {
      res.e_shift_correction =
          std::real(heff.Data()[0] - ref.h_ref.Data()[0]) - res.e_projected;
    }
  } else {
    // ========================================================================
    // Path B: Multistate SS-SR (MS-CASPT2 or XMS-CASPT2 with SS-SR contraction)
    // ========================================================================
    // Solve each state K independently in its own SS contracted space (using
    // state-specific Fock F^(K) for MS-CASPT2, or common SA Fock for
    // XMS-CASPT2), then assemble cross-state H_eff couplings:
    //   Y[I, K] = <Psi_I | (H - E_closed) | Psi_K^(1)> = (B^(K,I))^H T_K
    //   N[I, K] = <Psi_I^(1) | Psi_K^(1)> = T_I^H S^(I,K) T_K.
    const bool apply_real_shift_n =
        options.shift_kind == CASPT2ShiftKind::kReal && options.shift > 0 &&
        !use_state_specific_fock;
    auto model_flags = prep_flags;
    model_flags.need_metric = apply_real_shift_n;
    model_flags.need_active_fock = false;
    model_flags.max_rdm_rank =
        3;  // The common-frame RHS and overlap use at most a three-body RDM.
    std::optional<ICPreparedBundle<T>> full_bundle;
    ICTransitionStore<T> model_pairs(ref, na, 0, *model_flags.rdm_layout,
                                     options.execution, cache_budget, allocator,
                                     context);
    if (!use_state_specific_fock) {
      full_bundle.emplace(
          ICPrepareBundle<T>(ints, ref, model_flags, eps_i.Span(), eps_e.Span(),
                             allocator, context, options.workspace_limit,
                             apply_real_shift_n ? &model_pairs : nullptr));
      res.profile.preparation = full_bundle->profile;
    }
    auto y_mat = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    auto n_mat = AllocateSolverBuffer<T>(allocator, n_m * n_m);
    std::ranges::fill(y_mat.Span(), T{});
    std::ranges::fill(n_mat.Span(), T{});

    std::array<std::size_t, kClasses + 1> offsets{};
    std::optional<ICIterationBank<T>> primitive_bank;
    if (apply_real_shift_n) {
      for (std::size_t c = 0; c < kClasses; ++c) {
        const auto& block = full_bundle->classes[c];
        offsets[c + 1] = ArraySizeAdd(
            offsets[c], ArrayMultiply(block.n_tuples, block.d_act));
      }
      CollectivePhase(context, [&] {
        primitive_bank.emplace(n_m, offsets.back(), options.execution, context,
                               allocator,
                               res.iteration_owner->AvailableBytes());
      });
    }
    auto diag_shift_corr = AllocateSolverBuffer<double>(allocator, n_m);
    std::ranges::fill(diag_shift_corr.Span(), 0.0);

    for (std::size_t k = 0; k < n_m; ++k) {
      const std::array sel_k{k};
      const auto ref_k = ref.Subset(sel_k, ints, allocator, context);
      std::optional<ICMOIntegrals<T>> state_frame;
      if (use_state_specific_fock) {
        state_frame.emplace(ints_in.Clone(allocator));
      }
      const auto& ints_k = state_frame ? *state_frame : ints;
      Buffer<double> ei_k, ee_k;
      Buffer<double> n_occ_k;
      double e0_k = e0_vals.Span()[k];
      if (use_state_specific_fock) {
        const auto r1_k = ref_k.ComputeRDM(0, 0, 1, allocator, context);
        const NDArray<const T, 2> r1_view(r1_k.rdm1.Span(), {na, na});
        ICPrepareFockAndOrbitals(*state_frame, r1_view,
                                 options.semicanonicalize, allocator, ei_k,
                                 ee_k, context);
        fill_occ(r1_view, n_occ_k);
        const auto f_aa_k = ints_k.FockBlock(MROrbitalDomain::kActive,
                                             MROrbitalDomain::kActive);
        T acc{};
        for (std::size_t u = 0; u < na; ++u) {
          for (std::size_t v = 0; v < na; ++v) {
            acc += f_aa_k.At({u, v}) * r1_view.At({u, v});
          }
        }
        e0_k = std::real(acc);
        res.fock_e0.Span()[k] = e0_k;
      } else {
        fill_occ(fock_rdm1, n_occ_k);
      }

      const auto ei = state_frame ? ei_k.Span() : eps_i.Span();
      const auto ee = state_frame ? ee_k.Span() : eps_e.Span();
      ICTransitionStore<T> rdm3_k(ref_k, na, options.full_fock ? 3 : 0,
                                  *prep_flags.rdm_layout, options.execution,
                                  cache_budget, allocator, context);
      auto bdl_k =
          ICPrepareBundle<T>(ints_k, ref_k, prep_flags, ei, ee, allocator,
                             context, options.workspace_limit, &rdm3_k);
      res.profile.preparation.rdm_calls += bdl_k.profile.rdm_calls;
      std::pmr::vector<OrthClassData> oclasses_k(&pmr);
      std::size_t n_orth_k = 0;
      build_orth_classes(ints_k, bdl_k, ei, ee, n_occ_k.Span(), oclasses_k,
                         n_orth_k, rdm3_k);

      CollectivePhase(context, [&] {
        prepare_operator(ints_k, oclasses_k, 1, rdm3_k.HasLocalPairs());
        if (channels) {
          run_offdiag.template operator()<true>(ints_k, rdm3_k);
        }
      });

      auto b_k = AllocateSolverBuffer<T>(allocator, n_orth_k);
      auto y_k = AllocateSolverBuffer<T>(allocator, n_orth_k);
      auto ay_k = AllocateSolverBuffer<T>(allocator, n_orth_k);
      std::ranges::fill(b_k.Span(), T{});
      for (std::size_t c = 0; c < kClasses; ++c) {
        const auto& oc = oclasses_k[c];
        const auto& blk = bdl_k.classes[c];
        if (k == 0) {
          res.class_reports[c].sector = ICClassSector<T>(c);
          res.class_reports[c].name = ICClassName<T>(c);
          res.class_reports[c].raw_active_dim = oc.d_raw;
          res.class_reports[c].kept_active_dim = oc.r;
          res.class_reports[c].n_tuples = oc.n_tuples;
          res.class_reports[c].metric_herm_defect = blk.metric_herm_defect;
          res.class_reports[c].active_fock_herm_defect =
              blk.active_fock_herm_defect;
        }
        if (oc.r == 0 || oc.n_tuples == 0) {
          continue;
        }
        res.class_reports[c].max_null_rhs =
            std::max(res.class_reports[c].max_null_rhs, oc.max_null_rhs);
        auto projected = std::move(oclasses_k[c].source);
        std::ranges::copy(
            projected.Span(),
            b_k.Span().subspan(oc.offset, projected.Size()).begin());
      }

      const Timer<> solve_timer;
      solve_one_column(ints_k, rdm3_k, oclasses_k, n_orth_k, e0_k, b_k.Span(),
                       y_k.Span(), ay_k.Span(), res.total_iterations,
                       res.max_solver_residual, min_den_global,
                       min_abs_den_global);
      res.profile.solver_seconds += solve_timer.Elapsed().wall;
      CollectivePhase(context, [&] { rdm3_k.Finish(res.profile); });
      if (offdiag_runner) {
        res.profile.wick_plan_builds += offdiag_runner->PlanBuilds();
      }

      // Diagonal Hylleraas shift correction for state k
      const double e_proj_k = std::real(CASPT2Dot<T>(b_k.Span(), y_k.Span()));
      const double e_hyll_k =
          std::real(CASPT2Dot<T>(y_k.Span(), ay_k.Span())) + 2.0 * e_proj_k;
      diag_shift_corr.Span()[k] = e_hyll_k - e_proj_k;

      std::array<Buffer<T>, kClasses> primitive;
      CollectivePhase(context, [&] {
        for (std::size_t c = 0; c < kClasses; ++c) {
          const auto& oc = oclasses_k[c];
          const auto size = ArrayMultiply(oc.n_tuples, oc.d_raw);
          if (oc.r == 0 || !size) {
            if (primitive_bank && size) {
              auto zeros = AllocateSolverBuffer<T>(allocator, size);
              std::ranges::fill(zeros.Span(), T{});
              primitive_bank->Write(k, offsets[c], zeros.Span());
            }
            continue;
          }
          primitive[c] = AllocateSolverBuffer<T>(allocator, size);
          MatmulInto(
              NDArray<const T, 2>(
                  y_k.Span().subspan(oc.offset, oc.n_tuples * oc.r),
                  {oc.n_tuples, oc.r}),
              oc.Transform().TransposeView({1, 0}),
              NDArray<T, 2>(primitive[c].Span(), {oc.n_tuples, oc.d_raw}));
          if (primitive_bank) {
            primitive_bank->Write(k, offsets[c], primitive[c].Span());
          }
        }
      });
      // Compute Y[i, k] = <Psi_i | (H - E_closed) | Psi_k^(1)> = (B_k^(k, i))^H
      // T_k
      if (!use_state_specific_fock) {
        // Common orbital frame: full_bundle already has B^(k, i) for all i!
        for (std::size_t c = 0; c < kClasses; ++c) {
          const auto& oc = oclasses_k[c];
          if (oc.r == 0 || oc.n_tuples == 0) {
            continue;
          }
          const auto& fblk = full_bundle->classes[c];
          const auto d = fblk.d_act;
          const auto md = n_m * d;
          for (std::size_t t = 0; t < oc.n_tuples; ++t) {
            const auto* tk = primitive[c].Span().data() + t * d;
            for (std::size_t i = 0; i < n_m; ++i) {
              T acc{};
              for (std::size_t mu = 0; mu < d; ++mu) {
                const T b_ki =
                    fblk.source.Span()[(t * md + (k * d + mu)) * n_m + i];
                acc += ArrayConjugate(b_ki) * tk[mu];
              }
              y_mat.Span()[i * n_m + k] += acc;
              if (i == k) {
                res.class_reports[c].energy += std::real(acc) / as<double>(n_m);
              }
            }
          }
        }
      } else {
        // State-specific Fock frame ints_k: evaluate RHS for pairs (k, i) in
        // ints_k!
        using RHSData =
            std::conditional_t<kSpinor, ICSpinorRHSData, ICScalarRHSData>;
        using RHSMeta =
            std::conditional_t<kSpinor, ICSpinorRHSMeta, ICScalarRHSMeta>;
        ICMRProgramRunner<T, RHSData> ss_rhs_runner;
        for (std::size_t i = 0; i < n_m; ++i) {
          if (i == k) {
            y_mat.Span()[k * n_m + k] = T(e_proj_k);
            continue;
          }
          const auto rdm_ki = ref.ComputeRDM(k, i, 3, allocator, context);
          ss_rhs_runner.Run(
              ints_k, rdm_ki, {}, allocator, options.workspace_limit,
              [&](const auto& ws) {
                std::array<std::optional<NDArray<const T>>, kChannels>
                    ch_views{};
                for (std::size_t ch = 0; ch < kChannels; ++ch) {
                  const auto slot = RHSMeta::kOutputIndex[ch];
                  if (slot != RHSMeta::kEmptyOutput) {
                    ch_views[ch] = ws.Output(slot);
                  }
                }
                for (std::size_t c = 0; c < kClasses; ++c) {
                  const auto& oc = oclasses_k[c];
                  if (oc.r == 0 || oc.n_tuples == 0) {
                    continue;
                  }
                  auto b_ki_buf = AllocateSolverBuffer<T>(
                      allocator, oc.n_tuples * oc.d_raw);
                  std::ranges::fill(b_ki_buf.Span(), T{});
                  ICGatherChannelsToClass<T>(
                      c, oc.tuples, ints_k.dims, ch_views,
                      NDArray<T, 2>(b_ki_buf.Span(), {oc.n_tuples, oc.d_raw}));
                  y_mat.Span()[i * n_m + k] +=
                      CASPT2Dot<T>(b_ki_buf.Span(), primitive[c].Span());
                }
              });
        }
      }
    }

    // For common-frame real shift in SS-SR, also compute exact cross-state N[i,
    // k] = T_i^H S^{ik} T_k
    if (primitive_bank) {
      for (std::size_t c = 0; c < kClasses; ++c) {
        model_pairs.LoadClass(*full_bundle, c, model_flags);
        auto& block = full_bundle->classes[c];
        const auto size = offsets[c + 1] - offsets[c];
        CollectivePhase(context, [&] {
          auto rows =
              AllocateSolverBuffer<T>(allocator, ArrayMultiply(2, size));
          CASPT2ShiftClassInto<T>(
              block,
              [&](std::size_t k, int side) {
                return primitive_bank->Read(
                    k, offsets[c],
                    rows.Span().subspan(as<std::size_t>(side) * size, size));
              },
              n_mat.Span(), allocator);
        });
        block.metric = {};
      }
      CollectivePhase(context, [&] {
        model_pairs.FinishClasses(res.profile);
        model_pairs.Finish(res.profile);
        primitive_bank->Finish(res.profile);
      });
    }
    for (std::size_t i = 0; i < n_m; ++i) {
      for (std::size_t k = 0; k < n_m; ++k) {
        heff.Span()[i * n_m + k] +=
            T{0.5} * (y_mat.Span()[i * n_m + k] +
                      ArrayConjugate(y_mat.Span()[k * n_m + i]));
        if (apply_real_shift_n) {
          heff.Span()[i * n_m + k] -=
              T(options.shift) * n_mat.Span()[i * n_m + k];
        } else if (i == k) {
          heff.Span()[i * n_m + k] += T(diag_shift_corr.Span()[i]);
        }
      }
    }
    for (std::size_t c = 0; c < kClasses; ++c) {
      res.sector_energies[as<std::size_t>(res.class_reports[c].sector)] +=
          res.class_reports[c].energy;
    }
  }

  res.h_eff = std::move(heff);
  CASPT2SolveEffectiveHamiltonian(res, ref.cas_energies.Span(),
                                  options.effective, allocator);
  res.min_abs_denominator =
      std::isfinite(min_abs_den_global) ? min_abs_den_global : 0.0;
  res.intruder_warning =
      std::isfinite(min_abs_den_global) &&
      (min_abs_den_global < options.intruder_warning_tolerance);
  res.e_ref = res.ref_energies.Span()[0];
  res.e_total = res.total_energies.Span()[0];
  res.e_corr = res.corr_energies.Span()[0];
  res.profile.memory.peak_bytes = res.iteration_owner->Stats().peak_bytes;
  res.wall_seconds = timer.Elapsed().wall;
  return res;
}

// High-level molecular CASPT2 facade composable directly from HF + MCSCFResult.
template <class HF, std::size_t targets, LapackScalar T>
class CASPT2 {
  static constexpr bool kSpinor = !std::same_as<T, double>;

 public:
  CASPT2(const HF& hf, const MCSCFResult<targets, T>& mcscf)
      : hf_(hf), mcscf_(mcscf) {}

  CASPT2Result<T> Run(const CASPT2Options& options = {}) const {
    Runtime runtime;
    ExecutionContext context(runtime);
    auto res = Run(context, options);
    context.Close();
    runtime.Shutdown();
    return res;
  }

  CASPT2Result<T> Run(ExecutionContext& context,
                      const CASPT2Options& options = {},
                      std::span<const std::size_t> model_subset = {}) const {
    options.Validate(kSpinor);
    const auto& mol = mcscf_.reference.Molecule();
    const auto owner = mol.ResourceOwner();
    const auto available =
        owner ? owner->AvailableBytes() : mol.MaxMemoryBytes();
    const auto limit = ICCommonCapacity(
        &context, ICIterationLimit(options.execution, &context, available));
    BudgetAllocator<true> input_memory(mol.GetAllocator(), limit);
    const auto allocator = input_memory.GetAllocator();
    const auto partition =
        ICOrbitalPartition::FromMCSCF(mcscf_, allocator, options.extra_frozen);
    std::size_t physical_states = 0;
    for (const auto& root : mcscf_.roots) {
      physical_states = ArraySizeAdd(
          physical_states,
          std::same_as<T, double>
              ? 1UZ
              : std::max(1UZ, as<std::size_t>(root.level.multiplicity)));
    }
    const auto selected =
        options.variant == CASPT2Variant::kSS
            ? 1UZ
            : (model_subset.empty() ? physical_states : model_subset.size());
    (void)ICIterationPreflight<T>(
        partition.Dims(), selected, ICIntegralDemand::kCASPT2,
        ICResolveRDMLayout<T>(options.execution.rdm_layout, partition.n_active),
        limit, options.execution.storage);
    const Timer<> input_timer;
    const auto ints = ICMOIntegrals<T>::FromMCSCF(
        context, hf_, mcscf_, partition, ICIntegralDemand::kCASPT2, allocator,
        options.integral_backend);
    const double ao2mo = input_timer.Elapsed().wall;
    const auto full_ref =
        ICReference<T>::FromMCSCF(mcscf_, ints, allocator, &context);
    const double reference_time = input_timer.Elapsed().wall - ao2mo;
    auto compute = [&](const ICReference<T>& reference,
                       std::optional<NDArray<const T, 2>> ensemble = {}) {
      auto controls = options;
      controls.execution.memory_budget_bytes =
          ICCommonCapacity(&context, input_memory.AvailableBytes());
      ArrayRequire(controls.execution.memory_budget_bytes > 0,
                   ArrayErrorCode::kWorkspace);
      auto value = RunCASPT2<T>(ints, reference, controls, mol.GetAllocator(),
                                &context, ensemble);
      value.profile.memory.input_live_bytes = input_memory.Stats().live_bytes;
      return value;
    };
    auto result = [&] {
      if (model_subset.empty()) {
        return compute(full_ref);
      }
      const auto subset =
          full_ref.Subset(model_subset, ints, allocator, &context);
      return compute(
          subset, NDArray<const T, 2>(full_ref.sa_rdm1.Span(),
                                      {full_ref.n_active, full_ref.n_active}));
    }();
    result.profile.ao2mo_seconds = ao2mo;
    result.profile.reference_seconds = reference_time;
    result.profile.memory.input_peak_bytes = input_memory.Stats().peak_bytes;
    result.resource_owner = owner;
    return result;
  }

 private:
  const HF& hf_;
  const MCSCFResult<targets, T>& mcscf_;
};

template <class HF, std::size_t targets, LapackScalar T>
CASPT2(const HF&, const MCSCFResult<targets, T>&) -> CASPT2<HF, targets, T>;

}  // namespace autoqc
#endif  // AUTOQC_CASPT2_CASPT2_HPP
