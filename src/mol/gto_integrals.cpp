#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#ifdef AUTOQC_MD_RUNTIME
#include "utils/simd.hpp"
#endif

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

namespace autoqc {

template <class T>
static Buffer<T> GtoAllocate(Allocator allocator, std::size_t count) {
  auto result = Buffer<T>::Create(allocator, count);
  if (!result) {
    throw std::bad_alloc();
  }
  return std::move(result).Value();
}
static int GtoInteger(std::size_t value) {
  ArrayRequire(
      value <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
      ArrayErrorCode::kOverflow);
  return static_cast<int>(value);
}

static void ValidateGtoInputs(std::span<const MoleView> inputs) {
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
      const auto basis = input.bases[assignment.basis_slot];
      for (std::size_t radial = 0; radial < basis.shells.size(); ++radial) {
        if (basis.shells[radial].element == assignment.element) {
          ArrayRequire(
              input.layout.shells[shell_index++] ==
                  BasisShellInstance{center, assignment.basis_slot, radial},
              ArrayErrorCode::kLayout);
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

GtoCapability QueryGto(const GtoRequest& request,
                       std::span<const MoleView> inputs) {
  ValidateGtoInputs(inputs);
  if (request.op > GtoOperator::kBreitSLSL ||
      request.representation > AoRepresentation::kSpinor ||
      request.precision > GtoPrecision::kExtended ||
      request.memory_mode > GtoMemoryMode::kAllowExternal ||
      request.derivative_order != 0 || request.derivative_center != 0 ||
      request.components != 1 || request.nuclear_slot >= inputs.size() ||
      !std::isfinite(request.exponent_cutoff) || request.exponent_cutoff < 0 ||
      request.exponent_cutoff > 700 || !std::isfinite(request.boys_tolerance) ||
      request.boys_tolerance <= 0 || request.boys_tolerance >= 1) {
    return {GtoSupport::kUnsupported,
            "unsupported operator, derivative, precision or screening request",
            {}};
  }
  std::string_view build;
  if (request.op > GtoOperator::kCoulomb &&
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
    max_l = 8;
    if (request.op >= GtoOperator::kBreitLSLS &&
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
    if (request.op == GtoOperator::kGauntSLLS ||
        request.op == GtoOperator::kGauntSLSL ||
        request.op == GtoOperator::kBreitSLLS ||
        request.op == GtoOperator::kBreitSLSL) {
      return {GtoSupport::kUnsupported,
              "mdgint exports LSLS/LSSL magnetic kernels", build, true};
    }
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
    if (request.op == GtoOperator::kNuclear) {
      for (const auto center : inputs[request.nuclear_slot].centers) {
        if (center.charge != 0 && center.model != NuclearModel::kPoint) {
          return {GtoSupport::kUnsupported,
                  "MD nuclear kernel supports point charges", build, true};
        }
      }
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
              request.op >= GtoOperator::kBreitLSLS};
}

#ifdef AUTOQC_USE_LIBCINT
static_assert(std::is_same_v<FINT, int> && std::is_same_v<CACHE_SIZE_T, int>);
static_assert(sizeof(std::complex<double>) == 2 * sizeof(double));
static CINTIntegralFunction* CintFunction(const GtoRequest& request) {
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
static std::array<std::size_t, 4> CintPackingCounts(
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
static ModuleMemoryPlan<6> CintMemory(const std::array<std::size_t, 4>& counts,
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
static void PackCint(std::span<const MoleView> inputs,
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

#ifdef AUTOQC_USE_MD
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
  static std::size_t Capacity(GtoOperator op, std::size_t tasks) {
    return op == GtoOperator::kCoulomb ? std::min(std::size_t{64}, tasks) : 1;
  }
  GtoMdState(const GtoPlan& plan, std::span<const MoleView> inputs,
             std::span<std::byte> descriptors, std::span<double> factors)
      : plan_(plan),
        logical_(ShellCount(inputs)),
        capacity_(Capacity(plan.Request().op, plan.Size())),
        arena_(descriptors),
        resource_(arena_.GetAllocator()),
        shells_(&resource_) {
    shells_.resize(ArrayMultiply(logical_, capacity_ > 1 ? capacity_ + 1 : 1));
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
        if (capacity_ > 1) {
          for (std::size_t i = 0; i < capacity_; ++i) {
            shells_[logical_ + index * capacity_ + i] = shell;
          }
        }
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
    nuclei_.reserve(inputs[plan.Request().nuclear_slot].centers.size());
    for (const auto center : inputs[plan.Request().nuclear_slot].centers) {
      nuclei_.push_back({center.position, static_cast<double>(center.charge)});
    }
    ArrayRequire(
        offset == factors.size() && coefficient == plan.normalized_.Size(),
        ArrayErrorCode::kLayout);
  }
  GtoMdState(const GtoMdState&) = delete;
  GtoMdState& operator=(const GtoMdState&) = delete;
  ~GtoMdState() = default;
  bool CanAxis(std::size_t first, std::size_t count, std::size_t axis) const {
    if (count > capacity_) {
      return false;
    }
    const auto id = plan_.blocks_.Span()[first].shells[axis];
    bool same = true, consecutive = true;
    for (std::size_t i = 1; i < count; ++i) {
      const auto other = plan_.blocks_.Span()[first + i].shells[axis];
      same &= other == id;
      consecutive &= other == id + static_cast<int>(i);
    }
    return same || consecutive;
  }
  std::span<const mdgint::Shell> Axis(std::size_t first, std::size_t count,
                                      std::size_t axis, std::size_t) const {
    ArrayRequire(CanAxis(first, count, axis), ArrayErrorCode::kBackend);
    const auto id =
        static_cast<std::size_t>(plan_.blocks_.Span()[first].shells[axis]);
    const bool same =
        count > 1 &&
        plan_.blocks_.Span()[first + 1].shells[axis] == static_cast<int>(id);
    return std::span(shells_).subspan(same ? logical_ + id * capacity_ : id,
                                      count);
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

 private:
  const GtoPlan& plan_;
  std::size_t logical_, capacity_;
  FixedBufferAllocator arena_;
  PmrResource resource_;
  std::pmr::vector<mdgint::Shell> shells_;
  std::vector<mdgint::Nucleus> nuclei_;
};
static ModuleMemoryPlan<6> MdMemory(std::size_t shells, std::size_t capacity,
                                    std::size_t factors, std::size_t limit) {
  return ModuleMemoryPlan<6>::Prepare(
      {ModuleMemorySlot::For<std::byte>(
           sizeof(GtoMdState), 0, 1, MemoryPurpose::kControl,
           std::max(kDefaultAlignment, alignof(GtoMdState))),
       ModuleMemorySlot::For<std::byte>(
           ArrayMultiply(ArrayMultiply(shells, capacity > 1 ? capacity + 1 : 1),
                         sizeof(mdgint::Shell)),
           0, 1, MemoryPurpose::kPersistent,
           std::max(kDefaultAlignment, alignof(mdgint::Shell))),
       ModuleMemorySlot::For<double>(0, 0, 1, MemoryPurpose::kPersistent),
       ModuleMemorySlot::For<double>(factors, 0, 1, MemoryPurpose::kPersistent),
       ModuleMemorySlot::For<double>(0, 0, 1, MemoryPurpose::kWorker),
       ModuleMemorySlot::For<double>(0, 0, 1, MemoryPurpose::kWorker)},
      false, limit);
}
#endif

#if defined(AUTOQC_USE_LIBINT2) || defined(AUTOQC_USE_LIBINTX)
// Spin is conserved separately within each electron pair. Transforming each
// orbital axis in turn avoids the O(n^8) direct spinor expansion.
static void ScalarSpinorInto(std::span<const double> scalar,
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
static RadialShell LibintxRadial(std::span<const MoleView> inputs, int shell) {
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

GtoPlan::GtoPlan(GtoRequest request, std::span<const MoleView> inputs,
                 std::span<const GtoTask> tasks, Allocator planner_allocator,
                 std::size_t execution_limit)
    : request_(request) {
  const auto capability = QueryGto(request, inputs);
  ArrayRequire(capability.support == GtoSupport::kNative ||
                   capability.support == GtoSupport::kAdapted,
               ArrayErrorCode::kBackend);
  blocks_ = GtoAllocate<Block>(planner_allocator, tasks.size());
  states_ = GtoAllocate<BasisDigest>(planner_allocator, inputs.size());
  BasisHash key;
  key.Text("autoqc-gto-plan-v2");
  key.Text(capability.build);
  key.Word(static_cast<std::uint64_t>(request.backend));
  key.Word(static_cast<std::uint64_t>(request.op));
  key.Word(static_cast<std::uint64_t>(request.representation));
  key.Word(static_cast<std::uint64_t>(request.precision));
  key.Word(static_cast<std::uint64_t>(request.memory_mode));
  key.Word(std::bit_cast<std::uint64_t>(request.boys_tolerance));
  key.Word(request.derivative_order);
  key.Word(request.derivative_center);
  key.Word(request.components);
  key.Word(request.nuclear_slot);
  key.Word(std::bit_cast<std::uint64_t>(
      request.exponent_cutoff == 0 ? 0. : request.exponent_cutoff));
  key.Word(inputs.size());
  for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
    states_.Span()[slot] = inputs[slot].state_hash;
    for (const auto byte : states_.Span()[slot]) {
      key.Byte(byte);
    }
  }
  key.Word(tasks.size());
  auto shell_offsets = GtoAllocate<std::size_t>(planner_allocator,
                                                ArraySizeAdd(inputs.size(), 1));
  shell_offsets.Span()[0] = 0;
  std::size_t coefficients = 0;
  for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
    const auto& input = inputs[slot];
    shell_offsets.Span()[slot + 1] =
        ArraySizeAdd(shell_offsets.Span()[slot], input.layout.shells.size());
    for (const auto instance : input.layout.shells) {
      const auto shell =
          input.bases[instance.basis_slot].shells[instance.radial_shell];
      coefficients =
          ArraySizeAdd(coefficients, ArrayMultiply(shell.nprim, shell.nctr));
    }
  }
  auto factor_offsets =
      GtoAllocate<std::size_t>(planner_allocator, shell_offsets.Span().back());
  const bool normalize = request.backend == GtoBackend::kLibcint ||
                         request.backend == GtoBackend::kMd;
  if (normalize) {
    normalized_ = GtoAllocate<double>(planner_allocator, coefficients);
  }
  std::size_t shell_index = 0, factor_offset = 0, coefficient = 0;
  for (const auto& input : inputs) {
    for (const auto instance : input.layout.shells) {
      const auto basis = input.bases[instance.basis_slot];
      const auto shell = basis.shells[instance.radial_shell];
      factor_offsets.Span()[shell_index++] = factor_offset;
      factor_offset = ArraySizeAdd(
          factor_offset,
          ArrayMultiply(shell.nctr,
                        AngularSize(shell.l, request.representation)));
      const auto size = ArrayMultiply(shell.nprim, shell.nctr);
      if (normalize) {
        NormalizeRadialCoefficientsInto(
            basis, instance.radial_shell,
            normalized_.Span().subspan(coefficient, size));
      }
      coefficient += size;
    }
  }
  std::size_t output = 0;
  for (std::size_t t = 0; t < tasks.size(); ++t) {
    auto& block = blocks_.Span()[t];
    std::size_t cart_product = 1, contractions = 1;
    block.shape.fill(1);
    for (std::size_t axis = 0; axis < Rank(); ++axis) {
      const auto task = tasks[t].axes[axis];
      ArrayRequire(task.slot < inputs.size(), ArrayErrorCode::kBounds);
      const auto& input = inputs[task.slot];
      ArrayRequire(task.shell < input.layout.shells.size(),
                   ArrayErrorCode::kBounds);
      const auto instance = input.layout.shells[task.shell];
      const auto shell =
          input.bases[instance.basis_slot].shells[instance.radial_shell];
      const auto index = shell_offsets.Span()[task.slot] + task.shell;
      block.shells[axis] = GtoInteger(index);
      block.shape[axis] = ArrayMultiply(
          shell.nctr, AngularSize(shell.l, request.representation));
      block.factors[axis] = factor_offsets.Span()[index];
      cart_product = ArrayMultiply(
          cart_product, AngularSize(shell.l, AoRepresentation::kCartesian));
      contractions = ArrayMultiply(contractions, shell.nctr);
      key.Word(task.slot);
      key.Word(task.shell);
    }
    if (request.backend == GtoBackend::kLibcint) {
      // libcint uses signed int intermediates even in its size query. Reject a
      // conservative bound before entering that query, rather than detect wrap.
      auto integer_bound =
          ArrayMultiply(256, ArrayMultiply(cart_product, contractions));
      if (Rank() == 2) {
        integer_bound = ArraySizeAdd(
            integer_bound,
            ArrayMultiply(
                64, ArrayMultiply(ArrayMultiply(cart_product, cart_product),
                                  contractions)));
      }
      (void)GtoInteger(
          ArraySizeAdd(integer_bound, std::size_t{128} * 64 * 64 * 4));
    }
    if (request.backend == GtoBackend::kMd) {
      const auto capacity = request.op == GtoOperator::kCoulomb
                                ? std::min(std::size_t{64}, tasks.size())
                                : 1;
      external_.batch_payload_bytes = std::max(
          external_.batch_payload_bytes,
          ArrayMultiply(ArrayMultiply(capacity, ArrayProduct(block.shape)),
                        request.representation == AoRepresentation::kSpinor
                            ? sizeof(std::complex<double>)
                            : sizeof(double)));
    }
    output = std::max(output, ArrayProduct(block.shape));
  }
#ifdef AUTOQC_USE_LIBCINT
  if (request.backend == GtoBackend::kLibcint) {
    const auto counts = CintPackingCounts(inputs, request.representation);
    const auto temporary =
        CintMemory(counts, 0, 0, request.representation, execution_limit);
    auto packing = GtoAllocate<std::byte>(planner_allocator, temporary.Bytes());
    ModuleResources resources(temporary, packing.Span());
    resources.BeginPhase(0);
    PackCint(inputs, request, resources, normalized_.Span());
    auto* function = CintFunction(request);
    std::size_t cache = 0;
    for (auto& block : blocks_.Span()) {
      const auto required = function(
          nullptr, nullptr, block.shells.data(), resources.Get<int>(0).data(),
          GtoInteger(counts[0] / ATM_SLOTS), resources.Get<int>(1).data(),
          GtoInteger(counts[1] / BAS_SLOTS), resources.Get<double>(2).data(),
          nullptr, nullptr);
      ArrayRequire(required > 0, ArrayErrorCode::kBackend);
      cache = std::max(cache, static_cast<std::size_t>(required));
    }
    if (request.op >= GtoOperator::kBreitLSLS) {
      external_.batch_payload_bytes =
          ArrayMultiply(2 * sizeof(std::complex<double>), output);
    }
    memory_.emplace(CintMemory(counts, cache, output, request.representation,
                               execution_limit));
    ArrayRequire(ArraySizeAdd(memory_->Bytes(),
                              external_.batch_payload_bytes) <= execution_limit,
                 ArrayErrorCode::kWorkspace);
  }
#endif
#ifdef AUTOQC_USE_MD
  if (request.backend == GtoBackend::kMd) {
    std::size_t factors = 0;
    for (const auto& input : inputs) {
      factors = ArraySizeAdd(
          factors, input.layout.counts
                       .nao[static_cast<std::size_t>(request.representation)]);
    }
    const auto capacity = GtoMdState::Capacity(request.op, tasks.size());
    memory_.emplace(MdMemory(GtoMdState::ShellCount(inputs), capacity, factors,
                             execution_limit));
    for (const auto& input : inputs) {
      for (const auto instance : input.layout.shells) {
        const auto shell =
            input.bases[instance.basis_slot].shells[instance.radial_shell];
        external_.packing_payload_bytes = ArraySizeAdd(
            external_.packing_payload_bytes,
            ArrayMultiply(ArrayMultiply(capacity > 1 ? capacity + 1 : 1,
                                        shell.nprim * (shell.nctr + 1)),
                          sizeof(double)));
      }
    }
    external_.packing_payload_bytes =
        ArraySizeAdd(external_.packing_payload_bytes,
                     ArrayMultiply(inputs[request.nuclear_slot].centers.size(),
                                   sizeof(mdgint::Nucleus)));
    external_.unbounded_internal = true;
    ArrayRequire(ArraySizeAdd(memory_->Bytes(),
                              ArraySizeAdd(external_.packing_payload_bytes,
                                           external_.batch_payload_bytes)) <=
                     execution_limit,
                 ArrayErrorCode::kWorkspace);
  }
#endif
#ifdef AUTOQC_USE_LIBINTX
  if (request.backend == GtoBackend::kLibintx) {
    memory_.emplace(
        GtoLibintxState::Prepare(*this, inputs, execution_limit, external_));
  }
#endif
#ifdef AUTOQC_USE_LIBINT2
  if (request.backend == GtoBackend::kLibint2) {
    memory_.emplace(
        GtoLibint2State::Prepare(*this, inputs, execution_limit, external_));
    ArrayRequire(
        ArraySizeAdd(memory_->Bytes(), external_.packing_payload_bytes) <=
            execution_limit,
        ArrayErrorCode::kWorkspace);
  }
#endif
  (void)execution_limit;
  key_ = key.Finish();
}
std::span<const std::size_t> GtoPlan::Shape(std::size_t block) const& {
  ArrayRequire(block < Size(), ArrayErrorCode::kBounds);
  return std::span(blocks_.Span()[block].shape).first(Rank());
}
void GtoPlan::RequireInputs(std::span<const MoleView> inputs) const {
  ArrayRequire(inputs.size() == states_.Size(), ArrayErrorCode::kLayout);
  for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
    ArrayRequire(inputs[slot].state_hash == states_.Span()[slot],
                 ArrayErrorCode::kLayout);
  }
}

GtoEngine::GtoEngine(const GtoPlan& plan, std::span<const MoleView> inputs,
                     Allocator allocator)
    : GtoEngine(plan, (ValidateGtoInputs(inputs), inputs), allocator,
                ValidatedInputs{}) {}

GtoEngine::GtoEngine(const GtoPlan& plan, std::span<const MoleView> inputs,
                     Allocator allocator, ValidatedInputs)
    : plan_(plan),
      backing_(GtoAllocate<std::byte>(allocator, plan.Memory().Bytes())),
      resources_(plan.Memory(), backing_.Span()) {
  plan.RequireInputs(inputs);
  resources_.BeginPhase(0);
#ifdef AUTOQC_USE_LIBCINT
  if (plan.Request().backend == GtoBackend::kLibcint) {
    PackCint(inputs, plan.Request(), resources_, plan.normalized_.Span());
  }
#endif
#ifdef AUTOQC_USE_MD
  if (plan.Request().backend == GtoBackend::kMd) {
    md_ = std::construct_at(
        reinterpret_cast<GtoMdState*>(resources_.Get<std::byte>(0).data()),
        plan, inputs, resources_.Get<std::byte>(1), resources_.Get<double>(3));
  }
#endif
#ifdef AUTOQC_USE_LIBINTX
  if (plan.Request().backend == GtoBackend::kLibintx) {
    libintx_ = std::construct_at(
        reinterpret_cast<GtoLibintxState*>(resources_.Get<std::byte>(0).data()),
        plan, inputs, resources_.Get<int>(1), resources_.Get<double>(2));
  }
#endif
#ifdef AUTOQC_USE_LIBINT2
  if (plan.Request().backend == GtoBackend::kLibint2) {
    libint2_ = std::construct_at(
        reinterpret_cast<GtoLibint2State*>(resources_.Get<std::byte>(0).data()),
        plan, inputs, resources_.Get<int>(1), resources_.Get<double>(2));
  }
#endif
}
GtoEngine::~GtoEngine() {
#ifdef AUTOQC_USE_LIBINT2
  if (libint2_) {
    std::destroy_at(libint2_);
  }
#endif
#ifdef AUTOQC_USE_LIBINTX
  if (libintx_) {
    std::destroy_at(libintx_);
  }
#endif
#ifdef AUTOQC_USE_MD
  if (md_) {
    std::destroy_at(md_);
  }
#endif
}
std::size_t GtoEngine::ExternalBindingBytes() const {
  if (!md_ && !libintx_ && !libint2_) {
    return 0;
  }
#ifdef AUTOQC_USE_MD
  if (md_) {
    return md_->ExternalBytes();
  }
#endif
#ifdef AUTOQC_USE_LIBINTX
  if (libintx_) {
    return libintx_->ExternalBytes();
  }
#endif
#ifdef AUTOQC_USE_LIBINT2
  if (libint2_) {
    return libint2_->ExternalBytes();
  }
#endif
  return 0;
}

#if defined(AUTOQC_USE_LIBCINT) || defined(AUTOQC_USE_MD)
template <class T, std::size_t rank, bool column_major,
          bool exchange_pairs = false>
static void CopyIntegralOutput(std::span<const T> source, NDArray<T> output,
                               const std::array<std::size_t, 4>& dimensions,
                               const std::array<std::size_t, 4>& offsets,
                               std::span<const double> factors,
                               GtoWrite write) {
  const auto shape = dimensions;
  const auto strides = output.strides();
  const auto n2 = rank == 4 ? shape[2] : 1;
  const auto n3 = rank == 4 ? shape[3] : 1;
  const auto s2 = rank == 4 ? strides[2] : 0;
  const auto s3 = rank == 4 ? strides[3] : 0;
  T* target = output.data();
  bool finite = true;
  for (std::size_t i = 0; i < shape[0]; ++i) {
    for (std::size_t j = 0; j < shape[1]; ++j) {
      const auto scale_ij = factors[offsets[0] + i] * factors[offsets[1] + j];
      const auto address_ij = static_cast<std::ptrdiff_t>(i) * strides[0] +
                              static_cast<std::ptrdiff_t>(j) * strides[1];
      for (std::size_t k = 0; k < n2; ++k) {
        const auto scale_ijk =
            scale_ij * (rank == 4 ? factors[offsets[2] + k] : 1.);
        const auto address = address_ij + static_cast<std::ptrdiff_t>(k) * s2;
        auto native = exchange_pairs ? ((k * n3) * shape[0] + i) * shape[1] + j
                      : column_major ? i + shape[0] * (j + shape[1] * k)
                                     : ((i * shape[1] + j) * n2 + k) * n3;
        const auto step = exchange_pairs ? shape[0] * shape[1]
                          : column_major ? shape[0] * shape[1] * n2
                                         : 1;
        for (std::size_t l = 0; l < n3; ++l, native += step) {
          const auto scale =
              scale_ijk * (rank == 4 ? factors[offsets[3] + l] : 1.);
          const auto value = source[native] * scale;
          finite &= std::isfinite(scale) && std::isfinite(std::real(value)) &&
                    std::isfinite(std::imag(value));
          auto& element = target[address + static_cast<std::ptrdiff_t>(l) * s3];
          if (write == GtoWrite::kAssign) {
            element = value;
          } else {
            element += value;
          }
        }
      }
    }
  }
  ArrayRequire(finite, ArrayErrorCode::kNumeric);
}
#endif

template <class T>
void GtoEngine::Compute(std::span<const MoleView> current, std::size_t first,
                        std::span<const NDArray<T>> outputs, GtoWrite write) {
  plan_.RequireInputs(current);
  ArrayRequire((plan_.Request().representation == AoRepresentation::kSpinor) ==
                       std::is_same_v<T, std::complex<double>> &&
                   write <= GtoWrite::kAccumulate,
               ArrayErrorCode::kLayout);
  ArrayRequire(first <= plan_.Size() && outputs.size() <= plan_.Size() - first,
               ArrayErrorCode::kBounds);
  // Validate the complete batch before writing any output.
  const auto validate_shape = [&](std::size_t i) {
    const auto& output = outputs[i];
    ArrayRequire(!output.IsDistributed() && output.Rank() == plan_.Rank() &&
                     std::equal(output.shape().begin(), output.shape().end(),
                                plan_.Shape(first + i).begin()),
                 ArrayErrorCode::kShape);
    ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
  };
  bool ordered_outputs = false, separate_metadata = false;
  if (outputs.size() > 1) {
    using Range = std::array<const std::byte*, 2>;
    Range data{}, shapes{}, strides{};
    const std::less<> less;
    const auto extend = [&](Range& range, const void* pointer,
                            std::size_t bytes) {
      if (bytes == 0) {
        return;
      }
      const auto* begin = static_cast<const std::byte*>(pointer);
      const auto* end = begin + bytes;
      if (range[0] == nullptr || less(begin, range[0])) {
        range[0] = begin;
      }
      if (range[1] == nullptr || less(range[1], end)) {
        range[1] = end;
      }
    };
    const auto disjoint = [&](const Range& a, const Range& b) {
      return a[0] == nullptr || b[0] == nullptr || !less(a[0], b[1]) ||
             !less(b[0], a[1]);
    };
    ordered_outputs = true;
    const std::byte* previous_end = nullptr;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      validate_shape(i);
      const auto& output = outputs[i];
      const auto* begin =
          reinterpret_cast<const std::byte*>(output.StorageBegin());
      const auto bytes = ArrayMultiply(output.MaxStorageSpan(), sizeof(T));
      if (previous_end != nullptr && less(begin, previous_end)) {
        ordered_outputs = false;
      }
      previous_end = begin + bytes;
      extend(data, begin, bytes);
      extend(shapes, output.shape().data(), output.shape().size_bytes());
      extend(strides, output.strides().data(), output.strides().size_bytes());
    }
    // Separated envelopes and ordered disjoint data prove the common batch
    // case in linear time; unusual layouts retain the pairwise checks below.
    separate_metadata = disjoint(data, shapes) && disjoint(data, strides);
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (outputs.size() <= 1) {
      validate_shape(i);
    }
    const auto& output = outputs[i];
    const auto bytes = ArrayMultiply(output.MaxStorageSpan(), sizeof(T));
    ArrayRequire(
        !ArrayRangesOverlap(output.StorageBegin(), bytes, backing_.Data(),
                            backing_.Bytes()) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes,
                                plan_.blocks_.Data(), plan_.blocks_.Bytes()) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes,
                                plan_.states_.Data(), plan_.states_.Bytes()) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes,
                                plan_.normalized_.Data(),
                                plan_.normalized_.Bytes()) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes, &plan_,
                                sizeof(plan_)) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes, this,
                                sizeof(*this)) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes, outputs.data(),
                                outputs.size_bytes()),
        ArrayErrorCode::kAliasing);
    const auto disjoint = [&](auto region) {
      ArrayRequire(!ArrayRangesOverlap(output.StorageBegin(), bytes,
                                       region.data(), region.size_bytes()),
                   ArrayErrorCode::kAliasing);
    };
    disjoint(current);
    for (const auto& input : current) {
      disjoint(input.assignments);
      disjoint(input.centers);
      disjoint(input.bases);
      disjoint(input.layout.shells);
      disjoint(input.layout.atom_shell_offsets);
      disjoint(input.layout.center_basis_values);
      for (const auto offsets : input.layout.ao_loc) {
        disjoint(offsets);
      }
      for (const auto& basis : input.bases) {
        disjoint(basis.shells);
        disjoint(basis.exponents);
        disjoint(basis.coefficients);
      }
    }
    if (!separate_metadata) {
      for (const auto& other : outputs) {
        disjoint(other.shape());
        disjoint(other.strides());
      }
    }
    if (!ordered_outputs) {
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(!output.Overlaps(outputs[j]), ArrayErrorCode::kAliasing);
      }
    }
  }
#ifdef AUTOQC_USE_LIBINTX
  if (plan_.Request().backend == GtoBackend::kLibintx) {
    if constexpr (std::is_same_v<T, double>) {
      libintx_->Compute(plan_, first, outputs, resources_.Get<double>(5),
                        write);
    } else {
      libintx_->ComputeSpinor(plan_, first, outputs, resources_, write);
    }
    return;
  }
#endif
#ifdef AUTOQC_USE_LIBINT2
  if (plan_.Request().backend == GtoBackend::kLibint2) {
    libint2_->Compute(plan_, first, outputs, resources_, write);
    return;
  }
#endif
#ifdef AUTOQC_USE_MD
  if (plan_.Request().backend == GtoBackend::kMd) {
    const BlasThreadScope threads(1);
    const auto& request = plan_.Request();
    const mdgint::Accuracy accuracy{request.precision == GtoPrecision::kBinary64
                                        ? mdgint::Arithmetic::FP64
                                        : mdgint::Arithmetic::Extended,
                                    request.boys_tolerance};
    const auto representation =
        request.representation == AoRepresentation::kCartesian
            ? mdgint::Representation::Cartesian
            : mdgint::Representation::Spherical;
    const auto factors = resources_.Get<double>(3);
    for (std::size_t t = 0; t < outputs.size();) {
      const auto index = first + t;
      const auto run = [&](bool fixed_bra) {
        std::size_t count = 1;
        while (t + count < outputs.size()) {
          bool compatible = true;
          for (std::size_t axis = 0; axis < 4; ++axis) {
            const auto a = md_->Axis(index, 1, axis, plan_.Size());
            const auto b = md_->Axis(index + count, 1, axis, plan_.Size());
            if ((axis < 2) == fixed_bra) {
              compatible &= plan_.blocks_.Span()[index].shells[axis] ==
                            plan_.blocks_.Span()[index + count].shells[axis];
            } else {
              compatible &= a[0].angular == b[0].angular &&
                            a[0].contractions == b[0].contractions &&
                            md_->CanAxis(index, count + 1, axis);
            }
          }
          if (!compatible) {
            break;
          }
          ++count;
        }
        return count;
      };
      const auto bra_run = request.op == GtoOperator::kCoulomb ? run(true) : 1;
      const auto ket_run = request.op == GtoOperator::kCoulomb ? run(false) : 1;
      const bool fixed_bra = bra_run > ket_run;
      const auto count = std::max(bra_run, ket_run);
      mdgint::ShellBatch batch{};
      for (std::size_t axis = 0; axis < plan_.Rank(); ++axis) {
        batch[axis] = md_->Axis(
            index, plan_.Rank() == 2 || (axis < 2) == fixed_bra ? 1 : count,
            axis, plan_.Size());
      }
#ifdef AUTOQC_MD_RUNTIME
      const bool vector_pairs = SimdRuntimeIsa() != SimdIsa::kBaseline;
#elif defined(AUTOQC_MD_AVX2) || defined(AUTOQC_MD_AVX512)
      constexpr bool vector_pairs = true;
#else
      constexpr bool vector_pairs = false;
#endif
      // Independent pairs must occupy the bra lanes of the MD kernel.
      const bool exchange_pairs = vector_pairs && std::is_same_v<T, double> &&
                                  request.op == GtoOperator::kCoulomb &&
                                  fixed_bra && count > 1;
      if (exchange_pairs) {
        std::swap(batch[0], batch[2]);
        std::swap(batch[1], batch[3]);
      }
      // The library owns these returned values and all of its hidden scratch;
      // this path is available only with explicit kAllowExternal admission.
      auto op = static_cast<mdgint::Operator>(
          request.op >= GtoOperator::kBreitLSLS
              ? static_cast<unsigned>(request.op) - 2
              : static_cast<unsigned>(request.op));
      const auto values = [&] {
        if constexpr (std::is_same_v<T, std::complex<double>>) {
          if (request.op == GtoOperator::kCoulomb) {
            return mdgint::ComputeSpinor(op, batch, accuracy);
          }
          if (plan_.Rank() == 4) {
            return mdgint::ComputeSpinor(op, batch[0][0], batch[1][0],
                                         batch[2][0], batch[3][0], accuracy);
          }
          return mdgint::ComputeSpinor(op, batch[0][0], batch[1][0],
                                       md_->Nuclei(), accuracy);
        } else {
          if (plan_.Rank() == 4) {
            return representation == mdgint::Representation::Cartesian
                       ? mdgint::ComputeCart(op, batch, accuracy)
                       : mdgint::ComputeSph(op, batch, accuracy);
          }
          return representation == mdgint::Representation::Cartesian
                     ? mdgint::ComputeCart(op, batch[0][0], batch[1][0],
                                           md_->Nuclei(), accuracy)
                     : mdgint::ComputeSph(op, batch[0][0], batch[1][0],
                                          md_->Nuclei(), accuracy);
        }
      }();
      const auto elements = outputs[t].Size();
      ArrayRequire(values.size() == ArrayMultiply(count, elements),
                   ArrayErrorCode::kBackend);
      for (std::size_t i = 0; i < count; ++i) {
        const auto& block = plan_.blocks_.Span()[index + i];
        const auto value = std::span(values).subspan(i * elements, elements);
        if (plan_.Rank() == 2) {
          CopyIntegralOutput<T, 2, false>(value, outputs[t + i], block.shape,
                                          block.factors, factors, write);
        } else if (exchange_pairs) {
          CopyIntegralOutput<T, 4, false, true>(value, outputs[t + i],
                                                block.shape, block.factors,
                                                factors, write);
        } else {
          CopyIntegralOutput<T, 4, false>(value, outputs[t + i], block.shape,
                                          block.factors, factors, write);
        }
      }
      t += count;
    }
    return;
  }
#endif

#ifdef AUTOQC_USE_LIBCINT
  auto* function = CintFunction(plan_.Request());
  const auto atoms = resources_.Get<int>(0), shells = resources_.Get<int>(1);
  const auto env = resources_.Get<double>(2),
             factors = resources_.Get<double>(3);
  const auto cache = resources_.Get<double>(4);
  const auto raw = resources_.Get<T>(5);
  for (std::size_t t = 0; t < outputs.size(); ++t) {
    const auto& block = plan_.blocks_.Span()[first + t];
    auto indices = block.shells;
    const auto present =
        function(reinterpret_cast<double*>(raw.data()), nullptr, indices.data(),
                 atoms.data(), GtoInteger(atoms.size() / ATM_SLOTS),
                 shells.data(), GtoInteger(shells.size() / BAS_SLOTS),
                 env.data(), nullptr, cache.data());
    ArrayRequire(present >= 0, ArrayErrorCode::kBackend);
    const auto& output = outputs[t];
    if (!present) {
      if (write == GtoWrite::kAssign) {
        FillInto(output, T{});
      }
    } else if (plan_.Rank() == 2) {
      CopyIntegralOutput<T, 2, true>(raw, output, block.shape, block.factors,
                                     factors, write);
    } else {
      CopyIntegralOutput<T, 4, true>(raw, output, block.shape, block.factors,
                                     factors, write);
    }
  }
#endif
}
void GtoEngine::ComputeBatch(std::span<const MoleView> current,
                             std::size_t first,
                             std::span<const NDArray<double>> outputs,
                             GtoWrite write) {
  Compute(current, first, outputs, write);
}
void GtoEngine::ComputeBatch(
    std::span<const MoleView> current, std::size_t first,
    std::span<const NDArray<std::complex<double>>> outputs, GtoWrite write) {
  Compute(current, first, outputs, write);
}

static std::size_t GtoPair(std::size_t i, std::size_t j) {
  if (i < j) {
    std::swap(i, j);
  }
  return ArraySizeAdd(ArrayMultiply(i, ArraySizeAdd(i, 1)) / 2, j);
}
GtoTensorPlan::GtoTensorPlan(GtoRequest request, MoleView molecule,
                             GtoSymmetry symmetry, Allocator allocator,
                             std::size_t worker_limit)
    : symmetry_(symmetry) {
  ArrayRequire(symmetry <= GtoSymmetry::kS8 &&
                   (symmetry == GtoSymmetry::kS1 ||
                    (request.op == GtoOperator::kCoulomb &&
                     request.representation != AoRepresentation::kSpinor)),
               ArrayErrorCode::kLayout);
  const std::array inputs{molecule};
  const auto capability = QueryGto(request, inputs);
  ArrayRequire(capability.support == GtoSupport::kNative ||
                   capability.support == GtoSupport::kAdapted,
               ArrayErrorCode::kBackend);
  const auto n = molecule.layout.counts
                     .nao[static_cast<std::size_t>(request.representation)];
  rank_ = GtoRank(request.op);
  std::fill_n(shape_.begin(), rank_, n);
  if (symmetry != GtoSymmetry::kS1) {
    const auto pairs = n == 0 ? 0 : GtoPair(n - 1, n - 1) + 1;
    rank_ = symmetry == GtoSymmetry::kS4 ? 2 : 1;
    shape_[0] = symmetry == GtoSymmetry::kS4 ? pairs
                : pairs == 0                 ? 0
                             : GtoPair(pairs - 1, pairs - 1) + 1;
    shape_[1] = pairs;
  }
  (void)ArrayMultiply(ArrayProduct(Shape()),
                      request.representation == AoRepresentation::kSpinor
                          ? sizeof(std::complex<double>)
                          : sizeof(double));
  const auto shells = molecule.layout.shells.size();
  const bool symmetric = request.op == GtoOperator::kCoulomb &&
                         request.representation != AoRepresentation::kSpinor;
  const auto pairs = shells == 0 ? 0 : GtoPair(shells - 1, shells - 1) + 1;
  const auto count = GtoRank(request.op) == 2 ? ArrayMultiply(shells, shells)
                     : symmetric
                         ? pairs == 0 ? 0 : GtoPair(pairs - 1, pairs - 1) + 1
                         : ArrayMultiply(ArrayMultiply(shells, shells),
                                         ArrayMultiply(shells, shells));
  auto tasks = GtoAllocate<GtoTask>(allocator, count);
  std::size_t t = 0;
  for (std::size_t i = 0; i < shells; ++i) {
    for (std::size_t j = 0; j < shells; ++j) {
      if (symmetric && i < j) {
        continue;
      }
      for (std::size_t k = 0; k < (GtoRank(request.op) == 2 ? 1 : shells);
           ++k) {
        for (std::size_t l = 0; l < (GtoRank(request.op) == 2 ? 1 : shells);
             ++l) {
          if (symmetric && (k < l || GtoPair(i, j) < GtoPair(k, l))) {
            continue;
          }
          tasks.Span()[t++] = GtoTask{
              {GtoShell{0, i}, GtoShell{0, j}, GtoShell{0, k}, GtoShell{0, l}}};
        }
      }
    }
  }
  ArrayRequire(t == count, ArrayErrorCode::kLayout);
  plan_.emplace(request, inputs, tasks.Span(), allocator, worker_limit);
}

template <class T>
void GtoTensorPlan::Compute(MoleView molecule, NDArray<T> output,
                            Allocator allocator,
                            ExecutionContext& context) const {
  const std::array inputs{molecule};
  plan_->RequireInputs(inputs);
  ValidateGtoInputs(inputs);
  ArrayRequire(
      context.Size() == 1 && context.Policy().mode != ExecutionMode::kInnerBlas,
      ArrayErrorCode::kThread);
  ArrayRequire(
      (std::is_same_v<T, std::complex<double>> ==
       (plan_->Request().representation == AoRepresentation::kSpinor)) &&
          output.Rank() == rank_ &&
          std::ranges::equal(output.shape(), Shape()) &&
          output.IsContiguous(ArrayOrder::kRowMajor) && !output.IsConjugated(),
      ArrayErrorCode::kLayout);
  const auto bytes = ArrayMultiply(output.Size(), sizeof(T));
  const auto disjoint = [&](auto values) {
    ArrayRequire(!ArrayRangesOverlap(output.data(), bytes, values.data(),
                                     values.size_bytes()),
                 ArrayErrorCode::kAliasing);
  };
  disjoint(std::span(inputs));
  disjoint(std::span(this, 1));
  disjoint(std::span(&context, 1));
  disjoint(plan_->blocks_.Span());
  disjoint(plan_->states_.Span());
  disjoint(plan_->normalized_.Span());
  disjoint(output.shape());
  disjoint(output.strides());
  disjoint(molecule.assignments);
  disjoint(molecule.centers);
  disjoint(molecule.bases);
  disjoint(molecule.layout.shells);
  disjoint(molecule.layout.atom_shell_offsets);
  disjoint(molecule.layout.center_basis_values);
  for (auto offsets : molecule.layout.ao_loc) {
    disjoint(offsets);
  }
  for (const auto& basis : molecule.bases) {
    disjoint(basis.shells);
    disjoint(basis.exponents);
    disjoint(basis.coefficients);
  }
  std::size_t block_size = 0;
  for (const auto& block : plan_->blocks_.Span()) {
    block_size = std::max(block_size, ArrayProduct(block.shape));
  }
  const auto count =
      std::min(plan_->Size(),
               context.Policy().mode == ExecutionMode::kOuterParallel
                   ? static_cast<std::size_t>(context.Policy().max_threads)
                   : std::size_t{1});
  constexpr std::size_t kBatchLimit = 32;
  const bool symmetric =
      plan_->Request().op == GtoOperator::kCoulomb &&
      plan_->Request().representation != AoRepresentation::kSpinor;
  const auto capacity =
      symmetric && plan_->Request().backend == GtoBackend::kMd
          ? std::min(
                kBatchLimit,
                std::max(std::size_t{1},
                         (std::size_t{256} << 10) /
                             ArrayMultiply(std::max(block_size, std::size_t{1}),
                                           sizeof(T))))
          : std::size_t{1};
  struct alignas(kDefaultAlignment) Worker {
    std::optional<GtoEngine> engine;
    Buffer<T> data;
    std::optional<std::pmr::vector<NDArray<T>>> views;
  };
  PmrResource resource(allocator);
  std::pmr::vector<Worker> workers(count, &resource);
  for (auto& worker : workers) {
    worker.data =
        GtoAllocate<T>(allocator, ArrayMultiply(block_size, capacity));
    worker.views.emplace(&resource);
    worker.views->reserve(capacity);
    worker.engine.emplace(*plan_, inputs, allocator,
                          GtoEngine::ValidatedInputs{});
  }
  const auto offsets =
      molecule.layout
          .ao_loc[static_cast<std::size_t>(plan_->Request().representation)];
  const auto n =
      molecule.layout.counts
          .nao[static_cast<std::size_t>(plan_->Request().representation)];
  std::atomic<std::size_t> next{0};
  context.ForEach(count, [&](std::size_t w, WorkerContext&) {
    auto& worker = workers[w];
    std::array<std::array<std::ptrdiff_t, 4>, kBatchLimit> strides{};
    auto& batch = *worker.views;
    for (auto first = next.fetch_add(capacity); first < plan_->Size();
         first = next.fetch_add(capacity)) {
      const auto size = std::min(capacity, plan_->Size() - first);
      batch.clear();
      for (std::size_t b = 0; b < size; ++b) {
        const auto shape = plan_->Shape(first + b);
        auto row_strides = std::span(strides[b]).first(plan_->Rank());
        ContiguousStrides(shape, row_strides, ArrayOrder::kRowMajor);
        batch.emplace_back(
            worker.data.Span().subspan(b * block_size, block_size), shape,
            row_strides);
      }
      worker.engine->ComputeBatch(inputs, first, batch);
      for (std::size_t b = 0; b < size; ++b) {
        const auto& block = plan_->blocks_.Span()[first + b];
        std::array<std::size_t, 4> begin{}, end{};
        for (std::size_t axis = 0; axis < plan_->Rank(); ++axis) {
          begin[axis] = offsets[static_cast<std::size_t>(block.shells[axis])];
          end[axis] = begin[axis] + block.shape[axis];
        }
        const auto* source = batch[b].data();
        if (plan_->Rank() == 2) {
          for (auto i = begin[0]; i < end[0]; ++i) {
            std::copy_n(source, block.shape[1],
                        output.data() + i * n + begin[1]);
            source += block.shape[1];
          }
          continue;
        }
        for (auto i = begin[0]; i < end[0]; ++i) {
          for (auto j = begin[1]; j < end[1]; ++j) {
            const auto p = GtoPair(i, j);
            for (auto k = begin[2]; k < end[2]; ++k) {
              if (!symmetric) {
                std::copy_n(
                    source, block.shape[3],
                    output.data() + ((i * n + j) * n + k) * n + begin[3]);
                source += block.shape[3];
                continue;
              }
              for (auto l = begin[3]; l < end[3]; ++l) {
                const auto value = *source++;
                const auto q = GtoPair(k, l);
                if (symmetry_ == GtoSymmetry::kS8) {
                  output.data()[GtoPair(p, q)] = value;
                } else if (symmetry_ == GtoSymmetry::kS4) {
                  output.data()[p * shape_[1] + q] = value;
                  output.data()[q * shape_[1] + p] = value;
                } else {
                  const auto put = [&](auto a, auto b, auto c, auto d) {
                    output.data()[((a * n + b) * n + c) * n + d] = value;
                  };
                  put(i, j, k, l);
                  put(j, i, k, l);
                  put(i, j, l, k);
                  put(j, i, l, k);
                  put(k, l, i, j);
                  put(l, k, i, j);
                  put(k, l, j, i);
                  put(l, k, j, i);
                }
              }
            }
          }
        }
      }
    }
  });
}
void GtoTensorPlan::Into(MoleView molecule, NDArray<double> output,
                         Allocator allocator, ExecutionContext& context) const {
  Compute(molecule, output, allocator, context);
}
void GtoTensorPlan::Into(MoleView molecule,
                         NDArray<std::complex<double>> output,
                         Allocator allocator, ExecutionContext& context) const {
  Compute(molecule, output, allocator, context);
}

}  // namespace autoqc
