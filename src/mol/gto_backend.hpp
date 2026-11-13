#ifndef AUTOQC_GTO_BACKEND_HPP
#define AUTOQC_GTO_BACKEND_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/memory_plan.hpp"

#ifdef AUTOQC_USE_LIBCINT
extern "C" {
#include <cint_funcs.h>
// libcint exports these C ABI names but omits them from cint_funcs.h.
// NOLINTBEGIN(readability-identifier-naming)
extern CINTIntegralFunction int2e_breit_ssp1ssp2_spinor;
extern CINTIntegralFunction int2e_breit_ssp1sps2_spinor;
extern CINTIntegralFunction int2e_breit_sps1ssp2_spinor;
extern CINTIntegralFunction int2e_breit_sps1sps2_spinor;
// NOLINTEND(readability-identifier-naming)
}
#endif

#ifdef AUTOQC_USE_MD
#include <mdgint.hpp>
#include <runtime.hpp>
#endif
#if defined(AUTOQC_USE_MD) || defined(AUTOQC_USE_LIBINTX) || \
    defined(AUTOQC_USE_LIBINT2)
#include <memory>
#endif
#ifdef AUTOQC_USE_LIBINTX
#include <libintx/ao/md/engine.h>
#endif
#ifdef AUTOQC_USE_LIBINT2
#include <mutex>

#include <libint2/engine.h>
#include <libint2/initialize.h>
#endif

#if defined(AUTOQC_USE_LIBCINT) || defined(AUTOQC_USE_LIBINTX) || \
    defined(AUTOQC_USE_LIBINT2)
#include <complex>
#endif
#ifdef AUTOQC_USE_LIBCINT
#include <type_traits>
#endif
#if defined(AUTOQC_USE_LIBINTX) || defined(AUTOQC_USE_LIBINT2)
#include <cstdint>

#include "utils/blas.hpp"
#include "utils/ndarray.hpp"
#endif
#ifdef AUTOQC_USE_LIBINT2
#include <optional>
#endif

namespace autoqc {

template <class T>
inline Buffer<T> GtoAllocate(Allocator allocator, std::size_t count) {
  auto result = Buffer<T>::Create(allocator, count);
  if (!result) {
    throw std::bad_alloc();
  }
  return std::move(result).Value();
}
inline int GtoInteger(std::size_t value) {
  ArrayRequire(
      value <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
      ArrayErrorCode::kOverflow);
  return static_cast<int>(value);
}

inline void ValidateGtoInputs(std::span<const MoleView> inputs) {
  ArrayRequire(!inputs.empty(), ArrayErrorCode::kLayout);
  for (const auto& input : inputs) {
    const auto counts = Mole::Plan(input.assignments, input.bases).layout;
    const auto identity = IdentifyMole(input);
    ArrayRequire(identity.layout == input.layout_hash &&
                     identity.state == input.state_hash,
                 ArrayErrorCode::kLayout);
    ArrayRequire(input.centers.size() == input.assignments.size() &&
                     input.layout.shells.size() == counts.shells &&
                     input.layout.counts.nao == counts.nao,
                 ArrayErrorCode::kLayout);
    std::size_t shell_index = 0;
    for (std::size_t center = 0; center < input.assignments.size(); ++center) {
      const auto assignment = input.assignments[center];
      if (assignment.HasBasis()) {
        const auto basis = input.bases[assignment.basis_slot];
        for (std::size_t radial = 0; radial < basis.shells.size(); ++radial) {
          if (basis.shells[radial].element == assignment.element) {
            ArrayRequire(
                input.layout.shells[shell_index++] ==
                    BasisShellInstance{center, assignment.basis_slot, radial},
                ArrayErrorCode::kLayout);
          }
        }
      }
      const auto nucleus = input.centers[center];
      ArrayRequire(
          nucleus.charge <= 118 && nucleus.model <= NuclearModel::kGaussian &&
              std::isfinite(nucleus.zeta) &&
              (nucleus.model == NuclearModel::kPoint ? nucleus.zeta == 0
                                                     : nucleus.zeta > 0),
          ArrayErrorCode::kNumeric);
      for (const double position : nucleus.position) {
        ArrayRequire(std::isfinite(position), ArrayErrorCode::kNumeric);
      }
    }
  }
}

constexpr bool CintOptimizerSupported(GtoOperator op) {
  return op == GtoOperator::kCoulomb || op == GtoOperator::kCoulombSSLL ||
         op == GtoOperator::kCoulombSSSS ||
         op == GtoOperator::kScalarCoulombSSLL ||
         op == GtoOperator::kScalarCoulombSSSS;
}

constexpr bool GtoPauli(const GtoRequest& request) {
  const bool coulomb = request.op == GtoOperator::kCoulombSSLL ||
                       request.op == GtoOperator::kCoulombSSSS;
  const bool magnetic = request.backend == GtoBackend::kMd &&
                        (request.op == GtoOperator::kGauntLSLS ||
                         request.op == GtoOperator::kGauntLSSL ||
                         request.op == GtoOperator::kGauntSLLS ||
                         request.op == GtoOperator::kGauntSLSL ||
                         request.op == GtoOperator::kBreitLSLS ||
                         request.op == GtoOperator::kBreitLSSL ||
                         request.op == GtoOperator::kBreitSLLS ||
                         request.op == GtoOperator::kBreitSLSL);
  return (request.backend == GtoBackend::kLibcint ||
          request.backend == GtoBackend::kMd) &&
         request.representation == AoRepresentation::kSpherical &&
         (coulomb || magnetic);
}

inline GtoCapability QueryGto(const GtoRequest& request,
                              std::span<const MoleView> inputs) {
  ValidateGtoInputs(inputs);
  const bool pauli = GtoPauli(request);
  const auto components =
      pauli ? (request.op == GtoOperator::kCoulombSSLL ? 4U : 16U)
            : (request.op == GtoOperator::kP1VXP1 ? 3U : 1U);
  if (request.op > GtoOperator::kP1VXP1 ||
      request.representation > AoRepresentation::kSpinor ||
      request.precision > GtoPrecision::kExtended ||
      request.memory_mode > GtoMemoryMode::kAllowExternal ||
      request.derivative_order != 0 || request.derivative_center != 0 ||
      request.components != components ||
      request.nuclear_slot >= inputs.size() ||
      !std::isfinite(request.exponent_cutoff) || request.exponent_cutoff < 0 ||
      request.exponent_cutoff > 700 || !std::isfinite(request.schwarz_cutoff) ||
      request.schwarz_cutoff < 0 || !std::isfinite(request.boys_tolerance) ||
      request.boys_tolerance <= 0 || request.boys_tolerance >= 1) {
    return {GtoSupport::kUnsupported,
            "unsupported operator, derivative, precision or screening request",
            {}};
  }
  if (request.schwarz_cutoff != 0 &&
      (request.backend != GtoBackend::kMd ||
       request.op != GtoOperator::kCoulomb ||
       request.representation != AoRepresentation::kSpherical ||
       inputs.size() != 1)) {
    return {GtoSupport::kUnsupported,
            "outer Schwarz requires same-space spherical Md Coulomb",
            {}};
  }
  if (request.op == GtoOperator::kP1VXP1 &&
      (request.backend != GtoBackend::kLibcint ||
       request.representation == AoRepresentation::kSpinor)) {
    return {GtoSupport::kUnsupported,
            "p1vxp1 requires real Cartesian/spherical libcint; no fallback",
            {}};
  }
  std::string_view build;
  if (request.op == GtoOperator::kScalarPNuclearP &&
      ((request.backend != GtoBackend::kLibcint &&
        request.backend != GtoBackend::kMd) ||
       request.representation != AoRepresentation::kSpherical)) {
    return {GtoSupport::kUnsupported,
            "scalar p V p requires spherical libcint/mdgint",
            {}};
  }
  if ((request.op == GtoOperator::kScalarCoulombSSLL ||
       request.op == GtoOperator::kScalarCoulombSSSS) &&
      (request.backend != GtoBackend::kLibcint &&
       request.backend != GtoBackend::kMd)) {
    return {GtoSupport::kUnsupported,
            "spin-free RKB Coulomb kernels require libcint/mdgint; no fallback",
            {}};
  }
  if (request.op > GtoOperator::kCoulomb &&
      request.op != GtoOperator::kScalarPNuclearP &&
      request.op != GtoOperator::kP1VXP1 && !pauli &&
      ((request.backend != GtoBackend::kLibcint &&
        request.backend != GtoBackend::kMd) ||
       request.representation != AoRepresentation::kSpinor)) {
    return {GtoSupport::kUnsupported,
            "RKB/Gaunt/Breit kernels require libcint/mdgint spinor; no backend "
            "fallback",
            {}};
  }
  std::size_t max_l = 0, max_primitives = 64;
  if (request.backend == GtoBackend::kLibcint) {
#ifndef AUTOQC_USE_LIBCINT
    return {GtoSupport::kUnavailable, "configure AUTOQC_ENABLE_LIBCINT", {}};
#else
    build = AUTOQC_LIBCINT_BUILD;
#ifdef AUTOQC_LIBCINT_SSE3
#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__clang__) || defined(__GNUC__))
    if (!__builtin_cpu_supports("sse3")) {
      return {GtoSupport::kUnsupported, "selected libcint requires SSE3",
              build};
    }
#else
    return {GtoSupport::kUnsupported,
            "selected libcint requires an x86 SSE3 capability query", build};
#endif
#endif
    max_l = 8;
    if ((request.op >= GtoOperator::kBreitLSLS &&
         request.op <= GtoOperator::kBreitSLSL) &&
        request.memory_mode != GtoMemoryMode::kAllowExternal) {
      return {GtoSupport::kUnsupported,
              "libcint Breit owns temporary allocations", build, true};
    }
    if (request.precision != GtoPrecision::kBinary64 ||
        request.boys_tolerance != 1e-14) {
      return {GtoSupport::kUnsupported,
              "libcint has no requested precision control", build};
    }
#endif
  } else if (request.backend == GtoBackend::kMd) {
#ifndef AUTOQC_USE_MD
    return {GtoSupport::kUnavailable, "configure AUTOQC_ENABLE_MD", {}};
#else
    build = AUTOQC_MD_BUILD;
    max_l = 6;
#if defined(AUTOQC_MD_AVX512) && (defined(__x86_64__) || defined(__i386__))
    if (!__builtin_cpu_supports("avx512f") ||
        !__builtin_cpu_supports("avx512cd") ||
        !__builtin_cpu_supports("avx512dq") ||
        !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("avx2")) {
      return {GtoSupport::kUnavailable,
              "selected mdgint build requires AVX512F/CD/DQ/VL and AVX2/FMA",
              build, true};
    }
#endif
#if defined(AUTOQC_MD_AVX2) && (defined(__x86_64__) || defined(__i386__))
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
      return {GtoSupport::kUnavailable,
              "selected mdgint build requires AVX2/FMA", build, true};
    }
#endif
    if (request.memory_mode == GtoMemoryMode::kControlled) {
      return {GtoSupport::kUnsupported,
              "MD public API owns unbounded internal allocations", build, true};
    }
    if (request.exponent_cutoff != 0 ||
        (request.precision == GtoPrecision::kBinary64 &&
         request.boys_tolerance != 1e-14)) {
      return {GtoSupport::kUnsupported,
              "MD does not expose that screening or binary64 Boys control",
              build, true};
    }
#endif
  } else if (request.backend == GtoBackend::kLibintx) {
#ifndef AUTOQC_USE_LIBINTX
    return {GtoSupport::kUnavailable, "configure AUTOQC_ENABLE_LIBINTX", {}};
#else
    build = AUTOQC_LIBINTX_BUILD;
    max_l = libintx::LMAX;
    max_primitives = libintx::KMAX;
#if defined(AUTOQC_LIBINTX_AVX512) && (defined(__x86_64__) || defined(__i386__))
    if (!__builtin_cpu_supports("avx512f") ||
        !__builtin_cpu_supports("avx512dq") ||
        !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512vl") ||
        !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
      return {
          GtoSupport::kUnavailable,
          "selected LibintX archive requires AVX512F/DQ/BW/VL, AVX2 and FMA",
          build, true};
    }
#endif
#if defined(AUTOQC_LIBINTX_AVX2) && (defined(__x86_64__) || defined(__i386__))
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
      return {GtoSupport::kUnavailable,
              "selected LibintX archive requires AVX2 and FMA", build, true};
    }
#endif
    if (request.memory_mode == GtoMemoryMode::kControlled) {
      return {GtoSupport::kUnsupported,
              "LibintX owns unbounded internal allocations", build, true};
    }
    if (request.representation == AoRepresentation::kCartesian ||
        request.precision != GtoPrecision::kBinary64 ||
        request.exponent_cutoff != 0 || request.boys_tolerance != 1e-14) {
      return {GtoSupport::kUnsupported,
              "LibintX CPU adapter supports binary64 spherical/spinor scalar "
              "operators without "
              "screening controls",
              build, true};
    }
    bool has_shell = false;
    for (const auto& input : inputs) {
      has_shell |= !input.layout.shells.empty();
    }
    if (!has_shell) {
      return {GtoSupport::kUnsupported, "LibintX requires a nonempty basis",
              build, true};
    }
    if (request.op == GtoOperator::kNuclear) {
      for (const auto center : inputs[request.nuclear_slot].centers) {
        if (center.model != NuclearModel::kPoint) {
          return {GtoSupport::kUnsupported, "LibintX requires point nuclei",
                  build, true};
        }
      }
    }
#endif
  } else if (request.backend == GtoBackend::kLibint2) {
#ifdef AUTOQC_USE_LIBINT2
    build = AUTOQC_LIBINT2_BUILD;
    max_l = LIBINT2_MAX_AM;
    max_primitives = 64;
    if (request.precision != GtoPrecision::kBinary64 ||
        request.memory_mode != GtoMemoryMode::kAllowExternal ||
        request.boys_tolerance != 1e-14 || request.exponent_cutoff != 0) {
      return {
          GtoSupport::kUnsupported,
          "Libint2 requires binary64 and explicit external-memory admission",
          build, true};
    }
    if (request.op == GtoOperator::kNuclear) {
      for (const auto center : inputs[request.nuclear_slot].centers) {
        if (center.model != NuclearModel::kPoint) {
          return {GtoSupport::kUnsupported, "Libint2 requires point nuclei",
                  build, true};
        }
      }
    }
#else
    return {GtoSupport::kUnavailable, "Libint2 adapter is not built", {}};
#endif
  } else {
    return {GtoSupport::kUnavailable, "backend adapter is not built", {}};
  }
  for (const auto& input : inputs) {
    for (const auto instance : input.layout.shells) {
      const auto shell =
          input.bases[instance.basis_slot].shells[instance.radial_shell];
      if (shell.l > max_l || shell.nprim > max_primitives || shell.nctr > 64) {
        return {GtoSupport::kUnsupported,
                "shell exceeds adapter angular/primitive/contraction range",
                build, request.backend != GtoBackend::kLibcint};
      }
    }
  }
  return {request.backend == GtoBackend::kLibintx ||
                  request.backend == GtoBackend::kLibint2 ||
                  request.representation == AoRepresentation::kCartesian
              ? GtoSupport::kAdapted
              : GtoSupport::kNative,
          "canonical output; inspect plan for controlled and external memory",
          build,
          request.backend != GtoBackend::kLibcint ||
              (request.op >= GtoOperator::kBreitLSLS &&
               request.op <= GtoOperator::kBreitSLSL) ||
              (CintOptimizerSupported(request.op) &&
               request.memory_mode == GtoMemoryMode::kAllowExternal)};
}

#ifdef AUTOQC_USE_LIBCINT
static_assert(std::is_same_v<FINT, int> && std::is_same_v<CACHE_SIZE_T, int>);
static_assert(sizeof(std::complex<double>) == 2 * sizeof(double));
inline CINTIntegralFunction* CintFunction(const GtoRequest& request) {
  if (request.representation == AoRepresentation::kSpherical) {
    if (request.op == GtoOperator::kCoulombSSLL) {
      return int2e_spsp1_sph;
    }
    if (request.op == GtoOperator::kCoulombSSSS) {
      return int2e_spsp1spsp2_sph;
    }
  }
  if (request.op == GtoOperator::kP1VXP1) {
    return request.representation == AoRepresentation::kCartesian
               ? int2e_p1vxp1_cart
               : int2e_p1vxp1_sph;
  }

  if (request.op == GtoOperator::kScalarPNuclearP) {
    return int1e_pnucp_sph;
  }
  if (request.op == GtoOperator::kScalarCoulombSSLL) {
    return int2e_pp1_spinor;
  }
  if (request.op == GtoOperator::kScalarCoulombSSSS) {
    return int2e_pp1pp2_spinor;
  }
  if (request.op > GtoOperator::kCoulomb) {
    static const std::array<CINTIntegralFunction*, 12> kSpinor{
        int1e_spsp_spinor,           int1e_spnucsp_spinor,
        int2e_spsp1_spinor,          int2e_spsp1spsp2_spinor,
        int2e_ssp1ssp2_spinor,       int2e_ssp1sps2_spinor,
        int2e_sps1ssp2_spinor,       int2e_sps1sps2_spinor,
        int2e_breit_ssp1ssp2_spinor, int2e_breit_ssp1sps2_spinor,
        int2e_breit_sps1ssp2_spinor, int2e_breit_sps1sps2_spinor};
    return kSpinor[static_cast<std::size_t>(request.op) - 4];
  }
  static const std::array<std::array<CINTIntegralFunction*, 3>, 4> kFunctions{
      {{int1e_ovlp_cart, int1e_ovlp_sph, int1e_ovlp_spinor},
       {int1e_kin_cart, int1e_kin_sph, int1e_kin_spinor},
       {int1e_nuc_cart, int1e_nuc_sph, int1e_nuc_spinor},
       {int2e_cart, int2e_sph, int2e_spinor}}};
  return kFunctions[static_cast<std::size_t>(request.op)]
                   [static_cast<std::size_t>(request.representation)];
}
inline std::array<std::size_t, 4> CintPackingCounts(
    std::span<const MoleView> inputs, AoRepresentation representation) {
  std::array<std::size_t, 4> counts{0, 0, PTR_ENV_START, 0};
  for (const auto& input : inputs) {
    counts[0] =
        ArraySizeAdd(counts[0], ArrayMultiply(input.centers.size(), ATM_SLOTS));
    counts[1] = ArraySizeAdd(
        counts[1], ArrayMultiply(input.layout.shells.size(), BAS_SLOTS));
    counts[2] = ArraySizeAdd(counts[2], ArrayMultiply(input.centers.size(), 4));
    for (const auto instance : input.layout.shells) {
      const auto shell =
          input.bases[instance.basis_slot].shells[instance.radial_shell];
      counts[2] =
          ArraySizeAdd(counts[2], ArrayMultiply(shell.nprim, shell.nctr + 1));
      counts[3] = ArraySizeAdd(
          counts[3],
          ArrayMultiply(shell.nctr, AngularSize(shell.l, representation)));
    }
  }
  for (auto count : counts) {
    (void)GtoInteger(count);
  }
  return counts;
}
inline ModuleMemoryPlan<6> CintMemory(const std::array<std::size_t, 4>& counts,
                                      std::size_t cache, std::size_t output,
                                      AoRepresentation representation,
                                      std::size_t limit) {
  return ModuleMemoryPlan<6>::Prepare(
      {ModuleMemorySlot::For<int>(counts[0], 0, 1, MemoryPurpose::kPersistent),
       ModuleMemorySlot::For<int>(counts[1], 0, 1, MemoryPurpose::kPersistent),
       ModuleMemorySlot::For<double>(counts[2], 0, 1,
                                     MemoryPurpose::kPersistent),
       ModuleMemorySlot::For<double>(counts[3], 0, 1,
                                     MemoryPurpose::kPersistent),
       ModuleMemorySlot::For<double>(cache, 0, 1, MemoryPurpose::kWorker),
       representation == AoRepresentation::kSpinor
           ? ModuleMemorySlot::For<std::complex<double>>(output, 0, 1,
                                                         MemoryPurpose::kWorker)
           : ModuleMemorySlot::For<double>(output, 0, 1,
                                           MemoryPurpose::kWorker)},
      false, limit);
}
inline std::size_t CintOptimizerBytes(std::span<const int> shells) {
  const auto n = shells.size() / BAS_SLOTS;
  std::size_t primitives = 0, coefficients = 0, max_l = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto count =
        static_cast<std::size_t>(shells[i * BAS_SLOTS + NPRIM_OF]);
    primitives = ArraySizeAdd(primitives, count);
    coefficients = ArraySizeAdd(
        coefficients, ArrayMultiply(count, shells[i * BAS_SLOTS + NCTR_OF]));
    max_l = std::max(max_l,
                     static_cast<std::size_t>(shells[i * BAS_SLOTS + ANG_OF]));
  }
  // libcint 6.x caches angular indices through l=6 and pairs up to 2048
  // primitives.
  const auto l = std::min(max_l, std::size_t{6});
  const auto cart = (l + 1) * (l + 2) * (l + 3) / 6;
  const auto squared = ArrayMultiply(cart, cart);
  auto bytes = ArraySizeAdd(
      sizeof(CINTOpt),
      ArraySizeAdd(
          ArrayMultiply(3 * sizeof(int), ArrayMultiply(squared, squared)),
          ArrayMultiply(sizeof(int*), (max_l + 1) * LMAX1 * LMAX1 * LMAX1)));
  bytes =
      ArraySizeAdd(bytes, ArrayMultiply(n, 2 * sizeof(int*) + sizeof(double*)));
  bytes = ArraySizeAdd(bytes,
                       ArrayMultiply(primitives, sizeof(double) + sizeof(int)));
  bytes = ArraySizeAdd(bytes, ArrayMultiply(coefficients, sizeof(int)));
  if (primitives <= 2048) {
    bytes = ArraySizeAdd(
        bytes,
        ArraySizeAdd(ArrayMultiply(sizeof(PairData*), ArrayMultiply(n, n)),
                     ArrayMultiply(sizeof(PairData),
                                   ArrayMultiply(primitives, primitives))));
  }
  return bytes;
}
inline void PackCint(std::span<const MoleView> inputs,
                     const GtoRequest& request,
                     const ModuleResources<6>& resources,
                     std::span<const double> normalized) {
  const auto atoms = resources.Get<int>(0), shells = resources.Get<int>(1);
  const auto env = resources.Get<double>(2), factors = resources.Get<double>(3);
  std::fill(atoms.begin(), atoms.end(), 0);
  std::fill(shells.begin(), shells.end(), 0);
  std::fill(env.begin(), env.end(), 0);
  env[PTR_EXPCUTOFF] = request.exponent_cutoff;
  std::size_t atom_base = 0, shell_base = 0, offset = PTR_ENV_START, factor = 0,
              coefficient = 0;
  for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
    const auto& input = inputs[slot];
    for (std::size_t i = 0; i < input.centers.size(); ++i) {
      const auto& center = input.centers[i];
      const auto a = (atom_base + i) * ATM_SLOTS;
      atoms[a + CHARGE_OF] =
          slot == request.nuclear_slot ? static_cast<int>(center.charge) : 0;
      atoms[a + PTR_COORD] = GtoInteger(offset);
      std::copy(center.position.begin(), center.position.end(),
                env.begin() + static_cast<std::ptrdiff_t>(offset));
      offset += 3;
      atoms[a + NUC_MOD_OF] =
          center.model == NuclearModel::kPoint ? POINT_NUC : GAUSSIAN_NUC;
      atoms[a + PTR_ZETA] = GtoInteger(offset);
      env[offset++] = center.zeta;
    }
    for (const auto instance : input.layout.shells) {
      const auto basis = input.bases[instance.basis_slot];
      const auto shell = basis.shells[instance.radial_shell];
      const auto b = shell_base++ * BAS_SLOTS;
      shells[b + ATOM_OF] = GtoInteger(atom_base + instance.center);
      shells[b + ANG_OF] = static_cast<int>(shell.l);
      shells[b + NPRIM_OF] = GtoInteger(shell.nprim);
      shells[b + NCTR_OF] = GtoInteger(shell.nctr);
      shells[b + PTR_EXP] = GtoInteger(offset);
      std::copy_n(basis.exponents.data() + shell.exponent_offset, shell.nprim,
                  env.data() + offset);
      offset += shell.nprim;
      shells[b + PTR_COEFF] = GtoInteger(offset);
      const auto coefficients = ArrayMultiply(shell.nprim, shell.nctr);
      std::copy_n(normalized.data() + coefficient, coefficients,
                  env.data() + offset);
      coefficient += coefficients;
      const auto angular = AngularSize(shell.l, request.representation);
      for (std::size_t c = 0; c < shell.nctr; ++c) {
        const auto column = env.subspan(offset + c * shell.nprim, shell.nprim);
        double scale = 0;
        for (const double value : column) {
          scale = std::max(scale, std::abs(value));
        }
        // Keep tiny radial normalization factors out of libcint's primitive
        // screening; restore them after integration, once per AO axis.
        ArrayRequire(scale > 0 && std::isfinite(scale),
                     ArrayErrorCode::kNumeric);
        for (double& value : column) {
          value /= scale;
        }
        for (std::size_t a = 0; a < angular; ++a) {
          factors[factor++] =
              scale *
              (request.representation == AoRepresentation::kCartesian &&
                       shell.l >= 2
                   ? CartesianAngularNormalization(CartesianPowers(shell.l, a))
                   : 1.);
        }
      }
      offset += coefficients;
    }
    atom_base += input.centers.size();
  }
  ArrayRequire(offset == env.size() && factor == factors.size() &&
                   coefficient == normalized.size(),
               ArrayErrorCode::kLayout);
}
#endif

inline void GtoPlan::CintDeleter::operator()(void* pointer) const noexcept {
#ifdef AUTOQC_USE_LIBCINT
  auto* optimizer = static_cast<CINTOpt*>(pointer);
  CINTdel_optimizer(&optimizer);
#else
  (void)pointer;
#endif
}
inline void GtoPlan::PrepareCintOptimizer() {
#ifdef AUTOQC_USE_LIBCINT
  if (cint_packing_.Size() == 0) {
    return;
  }
  const std::array counts{memory_->Slot(0).bytes / sizeof(int),
                          memory_->Slot(1).bytes / sizeof(int),
                          memory_->Slot(2).bytes / sizeof(double),
                          memory_->Slot(3).bytes / sizeof(double)};
  const auto layout =
      CintMemory(counts, 0, 0, request_.representation, kMaxAllocation);
  ModuleResources resources(layout, cint_packing_.Span());
  // Reopen the frozen trivial packing without zeroing its values.
  resources.BeginPhaseForOverwrite(0);
  CINTOpt* optimizer = nullptr;
  auto* prepare =
      request_.op == GtoOperator::kCoulombSSLL   ? int2e_spsp1_optimizer
      : request_.op == GtoOperator::kCoulombSSSS ? int2e_spsp1spsp2_optimizer
      : request_.op == GtoOperator::kScalarCoulombSSLL ? int2e_pp1_optimizer
      : request_.op == GtoOperator::kScalarCoulombSSSS ? int2e_pp1pp2_optimizer
                                                       : int2e_optimizer;
  prepare(&optimizer, resources.Get<int>(0).data(),
          GtoInteger(counts[0] / ATM_SLOTS), resources.Get<int>(1).data(),
          GtoInteger(counts[1] / BAS_SLOTS), resources.Get<double>(2).data());
  cint_optimizer_.reset(optimizer);
  ArrayRequire(optimizer != nullptr, ArrayErrorCode::kBackend);
#endif
}

#ifdef AUTOQC_USE_MD
inline mdgint::Operator GtoMdOperator(GtoOperator op) {
  switch (op) {
    case GtoOperator::kOverlap:
      return mdgint::Operator::Overlap;
    case GtoOperator::kKinetic:
      return mdgint::Operator::Kinetic;
    case GtoOperator::kNuclear:
      return mdgint::Operator::Nuclear;
    case GtoOperator::kCoulomb:
      return mdgint::Operator::Coulomb;
    case GtoOperator::kSmallOverlap:
      return mdgint::Operator::OverlapSS;
    case GtoOperator::kSmallNuclear:
      return mdgint::Operator::NuclearSS;
    case GtoOperator::kScalarPNuclearP:
      return mdgint::Operator::ScalarNuclearSS;
    case GtoOperator::kScalarCoulombSSLL:
      return mdgint::Operator::ScalarCoulombSSLL;
    case GtoOperator::kScalarCoulombSSSS:
      return mdgint::Operator::ScalarCoulombSSSS;
    case GtoOperator::kCoulombSSLL:
      return mdgint::Operator::CoulombSSLL;
    case GtoOperator::kCoulombSSSS:
      return mdgint::Operator::CoulombSSSS;
    case GtoOperator::kGauntLSLS:
      return mdgint::Operator::GauntLSLS;
    case GtoOperator::kGauntLSSL:
      return mdgint::Operator::GauntLSSL;
    case GtoOperator::kGauntSLLS:
      return mdgint::Operator::GauntSLLS;
    case GtoOperator::kGauntSLSL:
      return mdgint::Operator::GauntSLSL;
    case GtoOperator::kBreitLSLS:
      return mdgint::Operator::BreitLSLS;
    case GtoOperator::kBreitLSSL:
      return mdgint::Operator::BreitLSSL;
    case GtoOperator::kBreitSLLS:
      return mdgint::Operator::BreitSLLS;
    case GtoOperator::kBreitSLSL:
      return mdgint::Operator::BreitSLSL;
    default:
      throw ArrayError(ArrayErrorCode::kBackend);
  }
}
// Public MD shells/nuclei own std::vectors. Their nested allocations are
// explicitly external; the shell descriptors themselves use planned storage.
struct GtoMdState {
  static std::size_t ShellCount(std::span<const MoleView> inputs) {
    std::size_t count = 0;
    for (const auto& input : inputs) {
      count = ArraySizeAdd(count, input.layout.shells.size());
    }
    return count;
  }
  static std::size_t Capacity(const GtoRequest& request, std::size_t tasks) {
    return request.op == GtoOperator::kCoulomb ||
                   (GtoPauli(request) &&
                    request.precision == GtoPrecision::kBinary64 &&
                    mdgint::SimdWidth() >= 4)
               ? std::min(std::size_t{64}, tasks)
               : 1;
  }
  static std::size_t PreparedCount(const GtoRequest& request,
                                   std::span<const MoleView> inputs) {
    if (request.op != GtoOperator::kCoulomb ||
        request.representation != AoRepresentation::kSpherical ||
        request.precision != GtoPrecision::kBinary64) {
      return 0;
    }
    std::size_t count = 0;
    bool general = false;
    for (const auto& input : inputs) {
      for (const auto instance : input.layout.shells) {
        const auto nctr =
            input.bases[instance.basis_slot].shells[instance.radial_shell].nctr;
        count = ArraySizeAdd(count, nctr);
        general |= nctr > 1;
      }
    }
    return general ? count : 0;
  }
  static std::size_t ExpandedCapacity(std::span<const MoleView> inputs) {
    std::size_t nctr = 1;
    for (const auto& input : inputs) {
      for (const auto instance : input.layout.shells) {
        nctr = std::max(
            nctr, static_cast<std::size_t>(input.bases[instance.basis_slot]
                                               .shells[instance.radial_shell]
                                               .nctr));
      }
    }
    return ArrayMultiply(64, ArrayMultiply(nctr, nctr));
  }
  static std::size_t PauliPacketBytes(const GtoRequest& request,
                                      std::size_t count) {
    const std::array<mdgint::ShellShape, 4> shapes{
        {{0, 1, 1}, {0, 1, 1}, {0, 1, 1}, {0, 1, 1}}};
    const mdgint::Accuracy accuracy{request.precision == GtoPrecision::kBinary64
                                        ? mdgint::Arithmetic::FP64
                                        : mdgint::Arithmetic::Extended,
                                    request.boys_tolerance};
    const auto metadata =
        ArraySizeAdd(ArrayMultiply(count, sizeof(mdgint::PreparedPauli)), 63) &
        ~std::size_t{63};
    return ArraySizeAdd(
        metadata,
        ArraySizeAdd(mdgint::PauliBatchWorkspaceBytes(GtoMdOperator(request.op),
                                                      shapes, count, accuracy),
                     ArrayMultiply(ArrayMultiply(count, request.components),
                                   sizeof(double))));
  }
  static std::array<std::size_t, 2> PauliBytes(
      const GtoPlan& plan, std::span<const MoleView> inputs) {
    if (!GtoPauli(plan.Request())) {
      return {};
    }
    const auto op = GtoMdOperator(plan.Request().op);
    const mdgint::Accuracy accuracy{
        plan.Request().precision == GtoPrecision::kBinary64
            ? mdgint::Arithmetic::FP64
            : mdgint::Arithmetic::Extended,
        plan.Request().boys_tolerance};
    const auto shape = [&](std::size_t id) {
      for (const auto& input : inputs) {
        if (id < input.layout.shells.size()) {
          const auto instance = input.layout.shells[id];
          const auto radial =
              input.bases[instance.basis_slot].shells[instance.radial_shell];
          return mdgint::ShellShape{GtoInteger(radial.l), radial.nprim,
                                    GtoInteger(radial.nctr)};
        }
        id -= input.layout.shells.size();
      }
      throw ArrayError(ArrayErrorCode::kBounds);
    };
    std::size_t packet_bytes = 0;
    const auto capacity = Capacity(plan.Request(), plan.Size());
    if (capacity >= 12) {
      const auto eligible = [](const mdgint::ShellShape& x) {
        return x.angular == 0 && x.primitives == 1 && x.contractions == 1;
      };
      std::size_t candidates = 0;
      std::array<bool, 4> axes{};
      for (const auto& block : plan.blocks_.Span()) {
        bool whole = true;
        for (std::size_t axis = 0; axis < 4; ++axis) {
          const bool keep =
              eligible(shape(static_cast<std::size_t>(block.shells[axis])));
          axes[axis] = axes[axis] || keep;
          whole = whole && keep;
        }
        candidates += whole;
      }
      const bool possible =
          plan.whole_ && plan.whole_->compact
              ? std::ranges::all_of(axes, [](bool x) { return x; })
              : candidates >= 12;
      if (possible) {
        packet_bytes = PauliPacketBytes(plan.Request(), capacity);
      }
    }

    const auto finish = [&](std::size_t single) {
      return std::array{single, std::max(single, packet_bytes)};
    };
    const auto bytes = [&](const std::array<mdgint::ShellShape, 4>& shapes) {
      std::size_t count = plan.Request().components;
      for (const auto& s : shapes) {
        count = ArrayMultiply(
            count, ArrayMultiply(static_cast<std::size_t>(s.contractions),
                                 2 * s.angular + 1));
      }
      return ArraySizeAdd(mdgint::PauliWorkspaceBytes(op, shapes, accuracy),
                          ArrayMultiply(count, sizeof(double)));
    };
    std::size_t result = 0;
    if (!plan.whole_ || !plan.whole_->compact) {
      for (const auto& block : plan.blocks_.Span()) {
        std::array<mdgint::ShellShape, 4> shapes{};
        for (std::size_t axis = 0; axis < 4; ++axis) {
          shapes[axis] = shape(static_cast<std::size_t>(block.shells[axis]));
        }
        result = std::max(result, bytes(shapes));
      }
      return finish(result);
    }
    // Compact whole plans describe independent axis domains, not quartets.
    std::array<std::array<mdgint::ShellShape, 7>, 4> maxima{};
    for (const auto& block : plan.blocks_.Span()) {
      for (std::size_t axis = 0; axis < 4; ++axis) {
        const auto value = shape(static_cast<std::size_t>(block.shells[axis]));
        auto& bound = maxima[axis][value.angular];
        bound.angular = value.angular;
        bound.primitives = std::max(bound.primitives, value.primitives);
        bound.contractions = std::max(bound.contractions, value.contractions);
      }
    }
    const auto envelope = [&](std::array<mdgint::ShellShape, 4> shapes) {
      // A multi-pair bra bounds the single-pair cache bypass. Queries depend
      // on dimensions only, so proxy counts do not allocate fake shells.
      shapes[0].primitives = std::max(std::size_t{2}, shapes[0].primitives);
      const auto pairs =
          ArrayMultiply(shapes[2].primitives, shapes[3].primitives);
      shapes[2].primitives = 1;
      const auto at = [&](std::size_t n) {
        shapes[3].primitives = n;
        return bytes(shapes);
      };
      auto bound = std::max(at(1), at(pairs));
      if (pairs > 1) {
        const auto two = at(2);
        bound = std::max(bound, two);
        // Compensated SSLL requires the complete ket: exceeding its cache
        // threshold drops the cache. Locate that peak instead of assuming
        // scratch grows monotonically with primitive count.
        if (at(pairs) < two) {
          std::size_t low = 2, high = pairs;
          while (low + 1 < high) {
            const auto mid = low + (high - low) / 2;
            if (at(mid) >= two) {
              low = mid;
            } else {
              high = mid;
            }
          }
          bound = std::max(bound, at(low));
        }
      }
      return bound;
    };
    for (const auto& a : maxima[0]) {
      for (const auto& b : maxima[1]) {
        for (const auto& c : maxima[2]) {
          for (const auto& d : maxima[3]) {
            if (!a.primitives || !b.primitives || !c.primitives ||
                !d.primitives) {
              continue;
            }
            std::array shapes{a, b, c, d};
            result = std::max(result, envelope(shapes));
            if (std::any_of(shapes.begin(), shapes.end(), [](const auto& x) {
                  return x.contractions != 1;
                })) {
              for (auto& x : shapes) {
                x.contractions = 1;
              }
              result = std::max(result, envelope(shapes));
            }
          }
        }
      }
    }
    return finish(result);
  }
  GtoMdState(const GtoPlan& plan, std::span<const MoleView> inputs,
             std::span<std::byte> descriptors, std::span<double> factors,
             std::span<std::byte> order, std::span<std::byte> control,
             std::size_t pauli_bytes)
      : logical_(ShellCount(inputs)),
        capacity_(Capacity(plan.Request(), plan.Size())),
        arena_(descriptors),
        resource_(arena_.GetAllocator()),
        shells_(&resource_),
        order_(reinterpret_cast<std::array<std::size_t, 3>*>(order.data()),
               order.size() / sizeof(std::array<std::size_t, 3>)) {
    if (GtoPauli(plan.Request()) && capacity_ >= 12 &&
        PauliPacketBytes(plan.Request(), capacity_) > pauli_bytes) {
      capacity_ = 1;
    }
    std::span indices(reinterpret_cast<std::size_t*>(control.data()),
                      control.size() / sizeof(std::size_t));
    std::uninitialized_default_construct_n(order_.data(), order_.size());
    std::uninitialized_default_construct_n(indices.data(), indices.size());
    const auto prepared = PreparedCount(plan.Request(), inputs);
    shells_.resize(ArraySizeAdd(logical_, prepared));
    if (prepared != 0) {
      offsets_ = indices.first(logical_ + 1);
      indices = indices.subspan(offsets_.size());
      for (auto& axis : expanded_) {
        axis = indices.first(order_.size());
        indices = indices.subspan(order_.size());
      }
      position_ = indices;
    }
    std::size_t index = 0, offset = 0, coefficient = 0;
    for (const auto& input : inputs) {
      for (const auto instance : input.layout.shells) {
        const auto basis = input.bases[instance.basis_slot];
        const auto radial = basis.shells[instance.radial_shell];
        auto& shell = shells_[index];
        shell.center = input.centers[instance.center].position;
        shell.angular = static_cast<int>(radial.l);
        shell.contractions = GtoInteger(radial.nctr);
        const auto exponents =
            basis.exponents.subspan(radial.exponent_offset, radial.nprim);
        shell.exponents.assign(exponents.begin(), exponents.end());
        shell.coefficients.resize(ArrayMultiply(radial.nprim, radial.nctr));
        std::copy_n(plan.normalized_.Data() + coefficient,
                    shell.coefficients.size(), shell.coefficients.data());
        coefficient += shell.coefficients.size();
        ++index;
        const auto angular =
            AngularSize(radial.l, plan.Request().representation);
        for (std::size_t c = 0; c < radial.nctr; ++c) {
          for (std::size_t a = 0; a < angular; ++a) {
            factors[offset++] =
                plan.Request().representation == AoRepresentation::kCartesian
                    ? CartesianAngularNormalization(
                          CartesianPowers(radial.l, a))
                    : 1.;
          }
        }
      }
    }
    // Contraction columns are immutable for this binding; batches borrow them.
    if (prepared != 0) {
      std::size_t next = logical_;
      for (std::size_t i = 0; i < logical_; ++i) {
        offsets_[i] = next;
        const auto& source = shells_[i];
        for (int c = 0; c < source.contractions; ++c) {
          auto& shell = shells_[next++];
          shell.center = source.center;
          shell.angular = source.angular;
          shell.contractions = 1;
          shell.exponents.reserve(source.exponents.size());
          shell.coefficients.reserve(source.exponents.size());
          for (std::size_t q = 0; q < source.exponents.size(); ++q) {
            const auto value = source.coefficients[static_cast<std::size_t>(c) *
                                                       source.exponents.size() +
                                                   q];
            if (value != 0) {
              shell.exponents.push_back(source.exponents[q]);
              shell.coefficients.push_back(value);
            }
          }
          if (shell.exponents.empty()) {
            shell.exponents.push_back(source.exponents[0]);
            shell.coefficients.push_back(0);
          }
        }
      }
      offsets_[logical_] = next;
      ArrayRequire(next == shells_.size(), ArrayErrorCode::kLayout);
    }
    nuclei_.reserve(inputs[plan.Request().nuclear_slot].centers.size());
    for (const auto center : inputs[plan.Request().nuclear_slot].centers) {
      nuclei_.push_back(
          {center.position, static_cast<double>(center.charge),
           center.model == NuclearModel::kGaussian ? center.zeta : 0.});
    }
    ArrayRequire(
        offset == factors.size() && coefficient == plan.normalized_.Size(),
        ArrayErrorCode::kLayout);
    if (GtoPauli(plan.Request()) && !plan.blocks_.Span().empty()) {
      auto selected = plan.blocks_.Span()[0].shells;
      int maximum = -1;
      for (const auto& block : plan.blocks_.Span()) {
        if (plan.whole_ && plan.whole_->compact) {
          for (std::size_t a = 0; a < 4; ++a) {
            if (shells_[block.shells[a]].angular >
                shells_[selected[a]].angular) {
              selected[a] = block.shells[a];
            }
          }
        } else {
          int order = 0;
          for (const auto i : block.shells) {
            order += shells_[i].angular;
          }
          if (order > maximum) {
            maximum = order;
            selected = block.shells;
          }
        }
      }
      const mdgint::Accuracy accuracy{
          plan.Request().precision == GtoPrecision::kBinary64
              ? mdgint::Arithmetic::FP64
              : mdgint::Arithmetic::Extended,
          plan.Request().boys_tolerance};
      (void)mdgint::PreparePauli(GtoMdOperator(plan.Request().op),
                                 shells_[selected[0]], shells_[selected[1]],
                                 shells_[selected[2]], shells_[selected[3]],
                                 accuracy);
    }
  }
  GtoMdState(const GtoMdState&) = delete;
  GtoMdState& operator=(const GtoMdState&) = delete;
  ~GtoMdState() = default;
  bool CanBatch(std::size_t count) const {
    return count <= capacity_;
  }
  bool PauliPacket(const GtoPlan::Block& block) const {
    for (const auto index : block.shells) {
      const auto& shell = shells_[static_cast<std::size_t>(index)];
      if (shell.angular != 0 || shell.contractions != 1 ||
          shell.exponents.size() != 1 || shell.coefficients.size() != 1) {
        return false;
      }
      // Reject here as well as in mdgint, so conservative fallback never
      // prepares the same unpacketizable group again for each single task.
      const auto exponent = shell.exponents[0],
                 coefficient = std::abs(shell.coefficients[0]);
      if (exponent < 0x1p-32 || exponent > 0x1p32 || coefficient == 0 ||
          coefficient < 0x1p-200 || coefficient > 0x1p200 ||
          std::ranges::any_of(shell.center,
                              [](double x) { return std::abs(x) > 0x1p32; })) {
        return false;
      }
    }
    return true;
  }
  mdgint::ShellRange Axis(std::span<const GtoPlan::Block> blocks,
                          std::size_t first, std::size_t count,
                          std::size_t axis, std::size_t step = 1) {
    ArrayRequire(CanBatch(count), ArrayErrorCode::kBackend);
    const auto id = static_cast<std::size_t>(blocks[first].shells[axis]);
    if (count == 1) {
      return {std::span(shells_).subspan(id, 1), {}};
    }
    auto ids = std::span(indices_[axis]).first(count);
    for (std::size_t i = 0; i < count; ++i) {
      ids[i] = static_cast<std::size_t>(blocks[first + i * step].shells[axis]);
    }
    return {shells_, ids};
  }
  // Axis supplies references into this worker's stable shell pool.
  bool PrepareBatch(mdgint::ShellBatchView& batch, bool vector_pairs,
                    bool higher_order) {
    if (offsets_.empty() ||
        std::all_of(
            batch.begin(), batch.end(),
            [](const auto& axis) { return axis[0].contractions == 1; }) ||
        mdgint::GeneralCoulombBatch(batch, higher_order)) {
      return false;
    }
    for (std::size_t a = 0; a < 4; a += 2) {
      const auto ca = static_cast<std::size_t>(batch[a][0].contractions);
      const auto cb = static_cast<std::size_t>(batch[a + 1][0].contractions);
      const auto count = ArrayMultiply(batch[a].size(), ArrayMultiply(ca, cb));
      ArrayRequire(count <= order_.size(), ArrayErrorCode::kWorkspace);
      std::size_t next = 0;
      for (std::size_t pair = 0; pair < batch[a].size(); ++pair) {
        const auto ia =
            static_cast<std::size_t>(&batch[a][pair] - shells_.data());
        const auto ib =
            static_cast<std::size_t>(&batch[a + 1][pair] - shells_.data());
        for (std::size_t i = 0; i < ca; ++i) {
          for (std::size_t j = 0; j < cb; ++j, ++next) {
            expanded_[a][next] = offsets_[ia] + i;
            expanded_[a + 1][next] = offsets_[ib] + j;
          }
        }
      }
      batch[a] = {shells_, expanded_[a].first(count)};
      batch[a + 1] = {shells_, expanded_[a + 1].first(count)};
    }
    const auto count = batch[0].size();
    const auto primitives = [&](const auto& pair) {
      return shells_[pair[0]].exponents.size() *
             shells_[pair[1]].exponents.size();
    };
    auto order = order_.first(count);
    for (std::size_t i = 0; i < count; ++i) {
      order[i] = {expanded_[0][i], expanded_[1][i], i};
    }
    if (vector_pairs) {
      std::sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
        const auto pa = primitives(a), pb = primitives(b);
        return pa == pb ? a[2] < b[2] : pa > pb;
      });
    }
    for (std::size_t i = 0; i < count; ++i) {
      expanded_[0][i] = order[i][0];
      expanded_[1][i] = order[i][1];
      position_[order[i][2]] = i;
    }
    return true;
  }
  std::size_t BraPosition(std::size_t i) const {
    return position_[i];
  }
  std::size_t ExternalBytes() const {
    std::size_t bytes =
        ArrayMultiply(nuclei_.capacity(), sizeof(mdgint::Nucleus));
    for (const auto& shell : shells_) {
      bytes = ArraySizeAdd(
          bytes, ArrayMultiply(ArraySizeAdd(shell.exponents.capacity(),
                                            shell.coefficients.capacity()),
                               sizeof(double)));
    }
    return bytes;
  }
  const std::vector<mdgint::Nucleus>& Nuclei() const {
    return nuclei_;
  }
  const mdgint::PreparedPauli& PreparePauli(mdgint::Operator op,
                                            const mdgint::Shell& a,
                                            const mdgint::Shell& b,
                                            const mdgint::Shell& c,
                                            const mdgint::Shell& d,
                                            mdgint::Accuracy accuracy) {
    pauli_.emplace(mdgint::PreparePauli(op, a, b, c, d, accuracy));
    return *pauli_;
  }

 private:
  std::size_t logical_, capacity_;
  std::array<std::array<std::size_t, 64>, 4> indices_{};
  FixedBufferAllocator arena_;
  PmrResource resource_;
  std::pmr::vector<mdgint::Shell> shells_;
  std::vector<mdgint::Nucleus> nuclei_;
  std::optional<mdgint::PreparedPauli> pauli_;
  std::span<std::array<std::size_t, 3>> order_;
  std::span<std::size_t> offsets_, position_;
  std::array<std::span<std::size_t>, 4> expanded_{};
};
inline ModuleMemoryPlan<6> MdMemory(const GtoPlan& plan,
                                    std::span<const MoleView> inputs,
                                    std::size_t factors, std::size_t limit) {
  const auto& request = plan.Request();
  const auto shells = GtoMdState::ShellCount(inputs);
  const auto prepared = GtoMdState::PreparedCount(request, inputs);
  const auto capacity =
      prepared == 0 ? 0 : GtoMdState::ExpandedCapacity(inputs);
  const auto pauli = GtoMdState::PauliBytes(plan, inputs);
  std::array<ModuleMemorySlot, 6> slots{
      ModuleMemorySlot::For<std::byte>(
          sizeof(GtoMdState), 0, 1, MemoryPurpose::kControl,
          std::max(kDefaultAlignment, alignof(GtoMdState))),
      ModuleMemorySlot::For<std::byte>(
          ArrayMultiply(ArraySizeAdd(shells, prepared), sizeof(mdgint::Shell)),
          0, 1, MemoryPurpose::kPersistent,
          std::max(kDefaultAlignment, alignof(mdgint::Shell))),
      ModuleMemorySlot::For<std::byte>(
          ArrayMultiply(capacity, sizeof(std::array<std::size_t, 3>)), 0, 1,
          MemoryPurpose::kWorker),
      ModuleMemorySlot::For<double>(factors, 0, 1, MemoryPurpose::kPersistent),
      ModuleMemorySlot::For<std::byte>(
          ArrayMultiply(
              prepared == 0
                  ? 0
                  : ArraySizeAdd(shells + 1, ArrayMultiply(5, capacity)),
              sizeof(std::size_t)),
          0, 1, MemoryPurpose::kWorker),
      ModuleMemorySlot::For<std::byte>(
          pauli[0], 0, 1, MemoryPurpose::kWorker,
          std::max(kDefaultAlignment, mdgint::PreparedPauli::Alignment()))};
  const auto result = ModuleMemoryPlan<6>::Prepare(slots, false, limit);
  if (pauli[1] > pauli[0]) {
    slots[5] = ModuleMemorySlot::For<std::byte>(
        pauli[1], 0, 1, MemoryPurpose::kWorker,
        std::max(kDefaultAlignment, mdgint::PreparedPauli::Alignment()));
    auto packet = ModuleMemoryPlan<6>::Prepare(
        slots, false, std::numeric_limits<std::size_t>::max());
    if (packet.Bytes() <= limit) {
      return packet;
    }
  }
  return result;
}
#endif

#if defined(AUTOQC_USE_LIBINT2) || defined(AUTOQC_USE_LIBINTX)
// Spin is conserved separately within each electron pair. Transforming each
// orbital axis in turn avoids the O(n^8) direct spinor expansion.
inline void ScalarSpinorInto(std::span<const double> scalar,
                             std::array<std::size_t, 4> shape,
                             const std::array<std::uint32_t, 4>& angular,
                             NDArray<std::complex<double>> output,
                             std::span<std::complex<double>> scratch,
                             std::span<std::complex<double>> matrices,
                             GtoWrite write) {
  const auto rank = output.Rank();
  const auto n = output.Size();
  const auto initial = ArrayProduct(shape);
  std::array<std::span<std::complex<double>>, 4> transforms{};
  for (std::size_t axis = 0; axis < rank; ++axis) {
    const auto ns = 2 * static_cast<std::size_t>(angular[axis]) + 1;
    const auto count = 4 * ns * ns;
    transforms[axis] = matrices.first(count);
    matrices = matrices.subspan(count);
    SphericalToSpinorInto(
        angular[axis],
        NDArray<std::complex<double>, 2>(transforms[axis], {2 * ns, 2 * ns}));
  }
  for (std::size_t term = 0; term < (rank == 2 ? 2U : 4U); ++term) {
    auto a = scratch.first(n), b = scratch.subspan(n, n);
    std::copy_n(scalar.begin(), initial, a.begin());
    auto dimensions = shape;
    for (std::size_t axis = 0; axis < rank; ++axis) {
      const auto ns = 2 * static_cast<std::size_t>(angular[axis]) + 1;
      const auto spin = axis < 2 ? term % 2 : term / 2;
      const auto size = dimensions[axis];
      const auto inner = ArrayProduct(std::span(dimensions).subspan(axis + 1));
      const auto outer = ArrayProduct(std::span(dimensions).first(axis));
      for (std::size_t p = 0; p < outer; ++p) {
        for (std::size_t j = 0; j < 2 * size; ++j) {
          const auto c = j / (2 * ns), col = j % (2 * ns);
          for (std::size_t q = 0; q < inner; ++q) {
            std::complex<double> value{};
            for (std::size_t i = 0; i < ns; ++i) {
              auto factor = transforms[axis][(spin * ns + i) * 2 * ns + col];
              if (axis % 2 == 0) {
                factor = std::conj(factor);
              }
              value += factor * a[(p * size + c * ns + i) * inner + q];
            }
            b[(p * 2 * size + j) * inner + q] = value;
          }
        }
      }
      dimensions[axis] *= 2;
      std::swap(a, b);
    }
    for (std::size_t i = 0; i < n; ++i) {
      const auto offset = output.LinearOffset(i);
      ArrayRequire(std::isfinite(a[i].real()) && std::isfinite(a[i].imag()),
                   ArrayErrorCode::kNumeric);
      if (term == 0 && write == GtoWrite::kAssign) {
        output.data()[offset] = a[i];
      } else {
        output.data()[offset] += a[i];
      }
    }
  }
}
#endif

#ifdef AUTOQC_USE_LIBINTX
inline RadialShell LibintxRadial(std::span<const MoleView> inputs, int shell) {
  auto index = static_cast<std::size_t>(shell);
  for (const auto& input : inputs) {
    if (index < input.layout.shells.size()) {
      const auto item = input.layout.shells[index];
      return input.bases[item.basis_slot].shells[item.radial_shell];
    }
    index -= input.layout.shells.size();
  }
  throw ArrayError(ArrayErrorCode::kBounds);
}
struct GtoLibintxState {
  template <class ShellInfo>
  static bool Compatible(const GtoPlan& plan, std::size_t a, std::size_t b,
                         bool fixed_bra, ShellInfo&& info) {
    for (std::size_t axis = 0; axis < 4; ++axis) {
      const auto& first = plan.blocks_.Span()[a];
      const auto& second = plan.blocks_.Span()[b];
      if ((axis < 2) == fixed_bra) {
        if (first.shells[axis] != second.shells[axis]) {
          return false;
        }
      } else if (first.shape[axis] != second.shape[axis] ||
                 info(first.shells[axis]) != info(second.shells[axis])) {
        return false;
      }
    }
    return true;
  }
  static ModuleMemoryPlan<6> Prepare(const GtoPlan& plan,
                                     std::span<const MoleView> inputs,
                                     std::size_t limit,
                                     GtoExternalMemory& external) {
    std::size_t logical = 0, physical = 0, aos = 0, coefficients = 0, pairs = 0,
                raw = 0, transform = 0, output = 0;
    for (const auto& input : inputs) {
      logical = ArraySizeAdd(logical, input.layout.shells.size());
      for (const auto instance : input.layout.shells) {
        const auto shell =
            input.bases[instance.basis_slot].shells[instance.radial_shell];
        physical = ArraySizeAdd(physical, shell.nctr);
        aos = ArraySizeAdd(aos, ArrayMultiply(shell.nctr, 2 * shell.l + 1));
        coefficients =
            std::max(coefficients, ArrayMultiply(shell.nprim, shell.nctr));
        transform = std::max(transform, 16 * (2 * std::size_t{shell.l} + 1) *
                                            (2 * std::size_t{shell.l} + 1));
      }
    }
    (void)GtoInteger(aos);
    (void)GtoInteger(physical);
    const auto info = [&](int id) {
      const auto shell = LibintxRadial(inputs, id);
      return std::array<std::size_t, 2>{shell.l, shell.nprim};
    };
    std::array<std::size_t, 2> runs{0, 0};
    for (std::size_t t = 0; t < plan.Size(); ++t) {
      const auto& block = plan.blocks_.Span()[t];
      output = std::max(output, ArrayProduct(block.shape));
      for (std::size_t pair = 0; pair < plan.Rank() / 2; ++pair) {
        pairs = ArraySizeAdd(
            pairs, ArrayMultiply(
                       LibintxRadial(inputs, block.shells[2 * pair]).nctr,
                       LibintxRadial(inputs, block.shells[2 * pair + 1]).nctr));
        runs[pair] = t && Compatible(plan, t - 1, t, pair == 0, info)
                         ? runs[pair] + 1
                         : 1;
        raw =
            std::max(raw, ArrayMultiply(runs[pair], ArrayProduct(block.shape)));
      }
    }
    (void)GtoInteger(pairs);
    (void)GtoInteger(raw);
    external.packing_payload_bytes =
        ArraySizeAdd(ArrayMultiply(physical, sizeof(libintx::Gaussian) +
                                                 sizeof(libintx::range<int>)),
                     ArrayMultiply(pairs, sizeof(libintx::Index2)));
    external.unbounded_internal = true;
    const bool spinor =
        plan.Request().representation == AoRepresentation::kSpinor;
    if (spinor) {
      raw = ArraySizeAdd(raw, output);
    }
    auto memory = ModuleMemoryPlan<6>::Prepare(
        {ModuleMemorySlot::For<std::byte>(
             sizeof(GtoLibintxState), 0, 1, MemoryPurpose::kControl,
             std::max(kDefaultAlignment, alignof(GtoLibintxState))),
         ModuleMemorySlot::For<int>(ArraySizeAdd(logical, 1), 0, 1,
                                    MemoryPurpose::kPersistent),
         ModuleMemorySlot::For<double>(coefficients, 0, 1,
                                       MemoryPurpose::kWorker),
         ModuleMemorySlot::For<std::complex<double>>(spinor ? transform : 0, 0,
                                                     1, MemoryPurpose::kWorker),
         ModuleMemorySlot::For<std::complex<double>>(
             spinor ? ArrayMultiply(2, output) : 0, 0, 1,
             MemoryPurpose::kWorker),
         ModuleMemorySlot::For<double>(raw, 0, 1, MemoryPurpose::kWorker)},
        false, limit);
    ArrayRequire(
        ArraySizeAdd(memory.Bytes(), external.packing_payload_bytes) <= limit,
        ArrayErrorCode::kWorkspace);
    return memory;
  }
  GtoLibintxState(const GtoPlan& plan, std::span<const MoleView> inputs,
                  std::span<int> offsets, std::span<double> coefficients)
      : offsets_(offsets) {
    std::size_t logical = 0;
    for (const auto& input : inputs) {
      for (const auto instance : input.layout.shells) {
        offsets_[logical++] = GtoInteger(basis_.size());
        const auto basis = input.bases[instance.basis_slot];
        const auto shell = basis.shells[instance.radial_shell];
        const auto normalized =
            coefficients.first(ArrayMultiply(shell.nprim, shell.nctr));
        NormalizeRadialCoefficientsInto(basis, instance.radial_shell,
                                        normalized);
        const auto angular = CartesianAngularNormalization({shell.l, 0, 0});
        for (std::size_t c = 0; c < shell.nctr; ++c) {
          libintx::Gaussian packed{};
          packed.L = static_cast<int>(shell.l);
          packed.pure = 1;
          packed.K = GtoInteger(shell.nprim);
          packed.prims.size_ = shell.nprim;
          for (int a = 0; a < 3; ++a) {
            packed.r[a] = input.centers[instance.center]
                              .position[static_cast<std::size_t>(a)];
          }
          for (std::size_t p = 0; p < shell.nprim; ++p) {
            packed.prims[p] = {basis.exponents[shell.exponent_offset + p],
                               normalized[c * shell.nprim + p] * angular};
          }
          basis_.push_back(packed);
        }
      }
    }
    offsets_[logical] = GtoInteger(basis_.size());
    std::array<std::size_t, 2> capacities{};
    for (const auto& block : plan.blocks_.Span()) {
      for (std::size_t pair = 0; pair < 2; ++pair) {
        capacities[pair] = ArraySizeAdd(
            capacities[pair],
            ArrayMultiply(Contractions(block.shells[2 * pair]),
                          Contractions(block.shells[2 * pair + 1])));
      }
    }
    bra_.reserve(capacities[0]);
    ket_.reserve(capacities[1]);
    // Synchronous engine lifetime is nested inside basis_; aliasing an empty
    // owner satisfies the native API without a hidden shared control block.
    if (plan.Rank() == 4) {
      engine_.emplace(std::shared_ptr<libintx::Basis<libintx::Gaussian>>(
          std::shared_ptr<void>{}, &basis_));
      engine_->num_threads = 1;
    } else {
      engine2_.emplace(basis_, basis_);
      engine2_->num_threads = 1;
      if (plan.Request().op == GtoOperator::kNuclear) {
        libintx::Nuclear::Operator::Parameters parameters;
        for (const auto center : inputs[plan.Request().nuclear_slot].centers) {
          if (center.charge != 0) {
            parameters.centers.emplace_back(static_cast<int>(center.charge),
                                            center.position);
          }
        }
        engine2_->set(parameters);
      }
    }
  }
  GtoLibintxState(const GtoLibintxState&) = delete;
  GtoLibintxState& operator=(const GtoLibintxState&) = delete;
  ~GtoLibintxState() = default;
  std::size_t ExternalBytes() const {
    // The native Basis does not expose its vector capacities.
    return ArrayMultiply(ArraySizeAdd(bra_.capacity(), ket_.capacity()),
                         sizeof(libintx::Index2));
  }
  void Compute(const GtoPlan& plan, std::size_t first,
               std::span<const NDArray<double>> outputs, std::span<double> raw,
               GtoWrite write) {
    const BlasThreadScope threads(1);
    if (plan.Rank() == 2) {
      ComputeOne(plan, first, outputs, raw, write);
      return;
    }
    const auto info = [&](int id) {
      const auto& shell = basis_[offsets_[static_cast<std::size_t>(id)]];
      return std::array<std::size_t, 2>{static_cast<std::size_t>(shell.L),
                                        static_cast<std::size_t>(shell.K)};
    };
    for (std::size_t t = 0; t < outputs.size();) {
      const auto run = [&](bool fixed_bra) {
        std::size_t count = 1;
        while (t + count < outputs.size() &&
               Compatible(plan, first + t + count - 1, first + t + count,
                          fixed_bra, info)) {
          ++count;
        }
        return count;
      };
      const auto bra_run = run(true), ket_run = run(false);
      const bool fixed_bra = bra_run > ket_run;
      const auto count = std::max(bra_run, ket_run);
      bra_.clear();
      ket_.clear();
      for (std::size_t i = 0; i < count; ++i) {
        const auto& block = plan.blocks_.Span()[first + t + i];
        if (!fixed_bra || i == 0) {
          AppendPair(bra_, block.shells[0], block.shells[1]);
        }
        if (fixed_bra || i == 0) {
          AppendPair(ket_, block.shells[2], block.shells[3]);
        }
      }
      const auto& initial = plan.blocks_.Span()[first + t];
      std::array<std::size_t, 4> angular{}, contractions{};
      for (std::size_t axis = 0; axis < 4; ++axis) {
        contractions[axis] = Contractions(initial.shells[axis]);
        angular[axis] =
            initial.shape[axis] / contractions[axis] /
            (plan.Request().representation == AoRepresentation::kSpinor ? 2
                                                                        : 1);
      }
      const auto elements = ArrayMultiply(count, outputs[t].Size());
      ArrayRequire(elements <= raw.size(), ArrayErrorCode::kWorkspace);
      std::fill_n(raw.begin(), elements, 0.);
      engine_->compute(libintx::Coulomb, bra_, ket_, {nullptr, nullptr},
                       raw.data(),
                       {bra_.size() * angular[0] * angular[1],
                        ket_.size() * angular[2] * angular[3]});
      for (std::size_t i = 0; i < count; ++i) {
        Copy(raw, outputs[t + i], angular, contractions,
             fixed_bra ? 0 : i * contractions[0] * contractions[1],
             fixed_bra ? i * contractions[2] * contractions[3] : 0, write);
      }
      t += count;
    }
  }

  void ComputeSpinor(const GtoPlan& plan, std::size_t first,
                     std::span<const NDArray<std::complex<double>>> outputs,
                     const ModuleResources<6>& resources, GtoWrite write) {
    auto raw = resources.Get<double>(5);
    for (std::size_t t = 0; t < outputs.size(); ++t) {
      auto dimensions = plan.blocks_.Span()[first + t].shape;
      std::array<std::uint32_t, 4> ls{};
      for (std::size_t axis = 0; axis < plan.Rank(); ++axis) {
        dimensions[axis] /= 2;
        const auto id = static_cast<std::size_t>(
            plan.blocks_.Span()[first + t].shells[axis]);
        ls[axis] = static_cast<std::uint32_t>(basis_[offsets_[id]].L);
      }
      const auto n = ArrayProduct(dimensions);
      std::array<std::ptrdiff_t, 4> strides{};
      ContiguousStrides(std::span(dimensions).first(plan.Rank()),
                        std::span(strides).first(plan.Rank()),
                        ArrayOrder::kRowMajor);
      const NDArray<double> scalar(raw.first(n),
                                   std::span(dimensions).first(plan.Rank()),
                                   std::span(strides).first(plan.Rank()));
      const std::array views{scalar};
      Compute(plan, first + t, views, raw.subspan(n), GtoWrite::kAssign);
      ScalarSpinorInto(raw.first(n), dimensions, ls, outputs[t],
                       resources.Get<std::complex<double>>(4),
                       resources.Get<std::complex<double>>(3), write);
    }
  }

 private:
  void ComputeOne(const GtoPlan& plan, std::size_t first,
                  std::span<const NDArray<double>> outputs,
                  std::span<double> raw, GtoWrite write) {
    static constexpr std::array<libintx::Operator, 3> kOperators{
        libintx::Overlap, libintx::Kinetic, libintx::Nuclear};
    for (std::size_t t = 0; t < outputs.size(); ++t) {
      const auto& block = plan.blocks_.Span()[first + t];
      bra_.clear();
      AppendPair(bra_, block.shells[0], block.shells[1]);
      engine2_->compute(kOperators[static_cast<std::size_t>(plan.Request().op)],
                        bra_, raw.data());
      const auto na = static_cast<std::size_t>(
          2 * basis_[offsets_[static_cast<std::size_t>(block.shells[0])]].L +
          1);
      const auto nb = static_cast<std::size_t>(
          2 * basis_[offsets_[static_cast<std::size_t>(block.shells[1])]].L +
          1);
      const auto map = [](std::size_t n, std::size_t i) {
        return n == 3 ? std::array<std::size_t, 3>{2, 0, 1}[i] : i;
      };
      const auto target = outputs[t];
      for (std::size_t i = 0; i < target.shape()[0]; ++i) {
        for (std::size_t j = 0; j < target.shape()[1]; ++j) {
          const auto pair = (i / na) * Contractions(block.shells[1]) + j / nb;
          const auto value = raw[pair + bra_.size() * (map(na, i % na) +
                                                       na * map(nb, j % nb))];
          ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
          auto& element =
              target
                  .data()[static_cast<std::ptrdiff_t>(i) * target.strides()[0] +
                          static_cast<std::ptrdiff_t>(j) * target.strides()[1]];
          if (write == GtoWrite::kAssign) {
            element = value;
          } else {
            element += value;
          }
        }
      }
    }
  }
  std::size_t Contractions(int id) const {
    const auto i = static_cast<std::size_t>(id);
    return static_cast<std::size_t>(offsets_[i + 1] - offsets_[i]);
  }
  void AppendPair(std::vector<libintx::Index2>& pairs, int a, int b) const {
    const auto i = static_cast<std::size_t>(a), j = static_cast<std::size_t>(b);
    for (auto p = offsets_[i]; p < offsets_[i + 1]; ++p) {
      for (auto q = offsets_[j]; q < offsets_[j + 1]; ++q) {
        pairs.push_back({p, q});
      }
    }
  }
  void Copy(std::span<const double> raw, NDArray<double> output,
            const std::array<std::size_t, 4>& angular,
            const std::array<std::size_t, 4>& contractions,
            std::size_t bra_offset, std::size_t ket_offset,
            GtoWrite write) const {
    const auto shape = output.shape();
    const auto strides = output.strides();
    const auto map = [](std::size_t n, std::size_t i) {
      return n == 3 ? std::array<std::size_t, 3>{2, 0, 1}[i] : i;
    };
    bool finite = true;
    for (std::size_t i = 0; i < shape[0]; ++i) {
      const auto a = map(angular[0], i % angular[0]), ca = i / angular[0];
      for (std::size_t j = 0; j < shape[1]; ++j) {
        const auto b = map(angular[1], j % angular[1]), cb = j / angular[1];
        const auto ab = a + angular[0] * b;
        const auto bra = bra_offset + ca * contractions[1] + cb;
        const auto address = static_cast<std::ptrdiff_t>(i) * strides[0] +
                             static_cast<std::ptrdiff_t>(j) * strides[1];
        for (std::size_t k = 0; k < shape[2]; ++k) {
          const auto c = map(angular[2], k % angular[2]), cc = k / angular[2];
          for (std::size_t l = 0; l < shape[3]; ++l) {
            const auto d = map(angular[3], l % angular[3]), cd = l / angular[3];
            const auto ket = ket_offset + cc * contractions[3] + cd;
            const auto at =
                bra + bra_.size() *
                          (ab + angular[0] * angular[1] *
                                    (c + angular[2] * (d + angular[3] * ket)));
            const auto value = raw[at];
            finite &= std::isfinite(value);
            auto& target =
                output.data()[address +
                              static_cast<std::ptrdiff_t>(k) * strides[2] +
                              static_cast<std::ptrdiff_t>(l) * strides[3]];
            if (write == GtoWrite::kAssign) {
              target = value;
            } else {
              target += value;
            }
          }
        }
      }
    }
    ArrayRequire(finite, ArrayErrorCode::kNumeric);
  }
  std::span<int> offsets_;
  libintx::Basis<libintx::Gaussian> basis_;
  std::vector<libintx::Index2> bra_, ket_;
  std::optional<libintx::md::IntegralEngine<4>> engine_;
  std::optional<libintx::md::IntegralEngine<2>> engine2_;
};
#endif

#ifdef AUTOQC_USE_LIBINT2
struct GtoLibint2State {
  static ModuleMemoryPlan<6> Prepare(const GtoPlan& plan,
                                     std::span<const MoleView> inputs,
                                     std::size_t limit,
                                     GtoExternalMemory& external) {
    std::size_t logical = 0, coeff = 0, transform = 0, output = 0;
    for (const auto& input : inputs) {
      logical = ArraySizeAdd(logical, input.layout.shells.size());
      for (const auto instance : input.layout.shells) {
        const auto shell =
            input.bases[instance.basis_slot].shells[instance.radial_shell];
        coeff = std::max(coeff, ArrayMultiply(shell.nprim, shell.nctr));
        transform = std::max(transform, 16 * (2 * std::size_t{shell.l} + 1) *
                                            (2 * std::size_t{shell.l} + 1));
        external.packing_payload_bytes = ArraySizeAdd(
            external.packing_payload_bytes,
            ArrayMultiply(shell.nctr, sizeof(libint2::Shell) +
                                          3 * shell.nprim * sizeof(double)));
      }
    }
    for (const auto& block : plan.blocks_.Span()) {
      output = std::max(output, ArrayProduct(block.shape));
    }
    const bool spinor =
        plan.Request().representation == AoRepresentation::kSpinor;
    external.unbounded_internal = true;
    return ModuleMemoryPlan<6>::Prepare(
        {ModuleMemorySlot::For<std::byte>(
             sizeof(GtoLibint2State), 0, 1, MemoryPurpose::kControl,
             std::max(kDefaultAlignment, alignof(GtoLibint2State))),
         ModuleMemorySlot::For<int>(ArraySizeAdd(logical, 1), 0, 1,
                                    MemoryPurpose::kPersistent),
         ModuleMemorySlot::For<double>(coeff, 0, 1, MemoryPurpose::kWorker),
         ModuleMemorySlot::For<std::complex<double>>(spinor ? transform : 0, 0,
                                                     1, MemoryPurpose::kWorker),
         ModuleMemorySlot::For<std::complex<double>>(
             spinor ? ArrayMultiply(2, output) : 0, 0, 1,
             MemoryPurpose::kWorker),
         ModuleMemorySlot::For<double>(output, 0, 1, MemoryPurpose::kWorker)},
        false, limit);
  }
  GtoLibint2State(const GtoPlan& plan, std::span<const MoleView> inputs,
                  std::span<int> offsets, std::span<double> coefficients)
      : offsets_(offsets) {
    // Libint2 owns its process-wide tables and native containers; this boundary
    // is admitted only by kAllowExternal. Initialization precedes worker use.
    static std::once_flag initialized;
    std::call_once(initialized, [] { libint2::initialize(); });
    std::size_t logical = 0, max_prim = 1;
    int max_l = 0;
    for (const auto& input : inputs) {
      for (const auto instance : input.layout.shells) {
        offsets_[logical++] = GtoInteger(shells_.size());
        const auto basis = input.bases[instance.basis_slot];
        const auto shell = basis.shells[instance.radial_shell];
        max_prim = std::max(max_prim, shell.nprim);
        max_l = std::max(max_l, static_cast<int>(shell.l));
        const auto normalized = coefficients.first(shell.nprim * shell.nctr);
        NormalizeRadialCoefficientsInto(basis, instance.radial_shell,
                                        normalized);
        const auto scale = CartesianAngularNormalization({shell.l, 0, 0});
        for (std::size_t c = 0; c < shell.nctr; ++c) {
          libint2::svector<double> exponents, values;
          for (std::size_t p = 0; p < shell.nprim; ++p) {
            exponents.push_back(basis.exponents[shell.exponent_offset + p]);
            values.push_back(normalized[c * shell.nprim + p] * scale);
          }
          libint2::svector<libint2::Shell::Contraction> contractions;
          contractions.push_back(
              {static_cast<int>(shell.l),
               plan.Request().representation != AoRepresentation::kCartesian,
               std::move(values)});
          shells_.emplace_back(std::move(exponents), std::move(contractions),
                               input.centers[instance.center].position, false);
        }
      }
    }
    offsets_[logical] = GtoInteger(shells_.size());
    static constexpr std::array kOperators{
        libint2::Operator::overlap, libint2::Operator::kinetic,
        libint2::Operator::nuclear, libint2::Operator::coulomb};
    engine_.emplace(kOperators[static_cast<std::size_t>(plan.Request().op)],
                    max_prim, max_l);
    engine_->set(libint2::CartesianShellNormalization::uniform);
    engine_->set_precision(0.);
    if (plan.Request().op == GtoOperator::kNuclear) {
      std::vector<std::pair<double, std::array<double, 3>>> charges;
      for (const auto center : inputs[plan.Request().nuclear_slot].centers) {
        if (center.charge != 0) {
          charges.emplace_back(static_cast<double>(center.charge),
                               center.position);
        }
      }
      engine_->set_params(charges);
    }
  }
  template <class T>
  void Compute(const GtoPlan& plan, std::size_t first,
               std::span<const NDArray<T>> outputs,
               const ModuleResources<6>& resources, GtoWrite write) {
    auto scalar = resources.Get<double>(5);
    for (std::size_t t = 0; t < outputs.size(); ++t) {
      const auto& block = plan.blocks_.Span()[first + t];
      std::array<std::size_t, 4> dimensions{1, 1, 1, 1}, angular{1, 1, 1, 1},
          ctr{1, 1, 1, 1};
      std::array<std::uint32_t, 4> ls{};
      for (std::size_t axis = 0; axis < plan.Rank(); ++axis) {
        const auto id = static_cast<std::size_t>(block.shells[axis]);
        const auto& shell = shells_[static_cast<std::size_t>(offsets_[id])];
        ls[axis] = static_cast<std::uint32_t>(shell.contr[0].l);
        angular[axis] = shell.size();
        ctr[axis] = static_cast<std::size_t>(offsets_[id + 1] - offsets_[id]);
        dimensions[axis] = angular[axis] * ctr[axis];
      }
      for (std::size_t c = 0; c < ArrayProduct(ctr); ++c) {
        auto remaining = c;
        std::array<std::size_t, 4> ci{};
        std::array<const libint2::Shell*, 4> native{};
        for (std::size_t axis = plan.Rank(); axis-- > 0;) {
          ci[axis] = remaining % ctr[axis];
          remaining /= ctr[axis];
          native[axis] = &shells_[static_cast<std::size_t>(
                                      offsets_[static_cast<std::size_t>(
                                          block.shells[axis])]) +
                                  ci[axis]];
        }
        const auto* source = plan.Rank() == 2
                                 ? engine_->compute(*native[0], *native[1])[0]
                                 : engine_->compute(*native[0], *native[1],
                                                    *native[2], *native[3])[0];
        for (std::size_t i = 0; i < ArrayProduct(angular); ++i) {
          auto index = i;
          std::size_t src = 0, dst = 0, step = 1;
          for (std::size_t axis = 4; axis-- > 0;) {
            const auto j = index % angular[axis];
            index /= angular[axis];
            const auto mapped = native[axis] != nullptr &&
                                        native[axis]->contr[0].pure &&
                                        ls[axis] == 1
                                    ? std::array<std::size_t, 3>{2, 0, 1}[j]
                                    : j;
            src += mapped * step;
            step *= angular[axis];
          }
          index = i;
          std::array<std::size_t, 4> indices{};
          for (std::size_t axis = 4; axis-- > 0;) {
            indices[axis] = ci[axis] * angular[axis] + index % angular[axis];
            index /= angular[axis];
          }
          for (std::size_t axis = 0; axis < 4; ++axis) {
            dst = dst * dimensions[axis] + indices[axis];
          }
          scalar[dst] = source ? source[src] : 0.;
        }
      }
      if constexpr (std::is_same_v<T, std::complex<double>>) {
        ScalarSpinorInto(scalar, dimensions, ls, outputs[t],
                         resources.Get<std::complex<double>>(4),
                         resources.Get<std::complex<double>>(3), write);
      } else {
        for (std::size_t i = 0; i < outputs[t].Size(); ++i) {
          const auto offset = outputs[t].LinearOffset(i);
          ArrayRequire(std::isfinite(scalar[i]), ArrayErrorCode::kNumeric);
          if (write == GtoWrite::kAssign) {
            outputs[t].data()[offset] = scalar[i];
          } else {
            outputs[t].data()[offset] += scalar[i];
          }
        }
      }
    }
  }
  std::size_t ExternalBytes() const {
    return shells_.capacity() * sizeof(libint2::Shell);
  }
  std::span<int> offsets_;
  std::vector<libint2::Shell> shells_;
  std::optional<libint2::Engine> engine_;
};
#endif

}  // namespace autoqc
#endif  // AUTOQC_GTO_BACKEND_HPP
