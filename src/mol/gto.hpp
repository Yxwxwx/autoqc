#ifndef AUTOQC_GTO_HPP
#define AUTOQC_GTO_HPP

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

struct SpinorLabel {
  int kappa, two_j, two_mj;
};
constexpr std::size_t SpinorAngularSize(std::uint32_t l, int kappa = 0) {
  ArrayRequire(l <= 24, ArrayErrorCode::kLayout);
  if (kappa == 0) {
    return AngularSize(l, AoRepresentation::kSpinor);
  }
  ArrayRequire(kappa == -static_cast<int>(l) - 1 ||
                   (l > 0 && kappa == static_cast<int>(l)),
               ArrayErrorCode::kLayout);
  return kappa > 0 ? 2 * static_cast<std::size_t>(l)
                   : 2 * static_cast<std::size_t>(l) + 2;
}
constexpr SpinorLabel LabelSpinor(std::uint32_t l, std::size_t index,
                                  int kappa = 0) {
  ArrayRequire(index < SpinorAngularSize(l, kappa), ArrayErrorCode::kBounds);
  if (kappa == 0) {
    if (index < 2 * static_cast<std::size_t>(l)) {
      kappa = static_cast<int>(l);
    } else {
      kappa = -static_cast<int>(l) - 1;
      index -= 2 * static_cast<std::size_t>(l);
    }
  }
  const int two_j =
      kappa > 0 ? 2 * static_cast<int>(l) - 1 : 2 * static_cast<int>(l) + 1;
  return {kappa, two_j, -two_j + 2 * static_cast<int>(index)};
}
constexpr std::array<std::uint32_t, 3> CartesianPowers(std::uint32_t l,
                                                       std::size_t index) {
  ArrayRequire(l <= 24 && index < AngularSize(l, AoRepresentation::kCartesian),
               ArrayErrorCode::kBounds);
  for (std::uint32_t yz = 0; yz <= l; ++yz) {
    if (index <= yz) {
      return {l - yz, yz - static_cast<std::uint32_t>(index),
              static_cast<std::uint32_t>(index)};
    }
    index -= yz + 1;
  }
  throw ArrayError(ArrayErrorCode::kBounds);
}
constexpr int SphericalMagneticNumber(std::uint32_t l, std::size_t index) {
  ArrayRequire(l <= 24 && index < AngularSize(l, AoRepresentation::kSpherical),
               ArrayErrorCode::kBounds);
  if (l == 1) {
    return std::array{1, -1, 0}[index];
  }
  return static_cast<int>(index) - static_cast<int>(l);
}

// Unit-normalized angular Cartesian monomial, including s/p. The radial part
// uses integral r^(2*l+2) |R(r)|^2 dr = 1; no backend normalization is
// implicit.
double CartesianAngularNormalization(std::array<std::uint32_t, 3> powers);
void NormalizeRadialCoefficientsInto(BasisView basis, std::size_t shell,
                                     std::span<double> output);

// chi_sph = chi_cart * C, with fully normalized Cartesian components. This
// rectangular transform is an isometry in the AO metric, not the Euclidean one.
void CartesianToSphericalInto(std::uint32_t l, NDArray<double, 2> output);
// Rows are [alpha real-spherical AOs, beta real-spherical AOs]; columns use
// LabelSpinor. Condon–Shortley complex harmonics and real p=(px,py,pz).
void SphericalToSpinorInto(std::uint32_t l,
                           NDArray<std::complex<double>, 2> output,
                           int kappa = 0);

enum class GtoBackend : std::uint8_t { kLibcint, kMd, kLibintx, kLibint2 };
enum class GtoOperator : std::uint8_t {
  kOverlap,
  kKinetic,
  kNuclear,
  kCoulomb,
  // Unscaled PySCF RKB kernels: small components omit (1/2c) per S axis.
  // Gaunt kernels omit the physical minus sign; Breit includes -1/2.
  kSmallOverlap,
  kSmallNuclear,
  kCoulombSSLL,
  kCoulombSSSS,
  kGauntLSLS,
  kGauntLSSL,
  kGauntSLLS,
  kGauntSLSL,
  kBreitLSLS,
  kBreitLSSL,
  kBreitSLLS,
  kBreitSLSL
};
constexpr std::size_t GtoRank(GtoOperator op) {
  return op == GtoOperator::kCoulomb || op >= GtoOperator::kCoulombSSLL ? 4 : 2;
}
#ifdef AUTOQC_GTO_BACKEND
inline constexpr GtoBackend kGtoBackend =
    static_cast<GtoBackend>(AUTOQC_GTO_BACKEND);
#endif
enum class GtoSupport : std::uint8_t {
  kNative,
  kAdapted,
  kUnsupported,
  kUnavailable
};
enum class GtoPrecision : std::uint8_t { kBinary64, kExtended };
enum class GtoMemoryMode : std::uint8_t { kControlled, kAllowExternal };
enum class GtoWrite : std::uint8_t { kAssign, kAccumulate };
struct GtoRequest {
  constexpr GtoRequest(GtoBackend selected_backend,
                       GtoOperator selected_operator,
                       AoRepresentation selected_representation)
      : backend(selected_backend),
        op(selected_operator),
        representation(selected_representation) {}
  GtoBackend backend;
  GtoOperator op;
  AoRepresentation representation;
  GtoPrecision precision = GtoPrecision::kBinary64;
  GtoMemoryMode memory_mode = GtoMemoryMode::kControlled;
  double boys_tolerance = 1e-14;
  std::uint32_t derivative_order = 0;
  std::uint32_t derivative_center = 0;
  std::uint32_t components = 1;
  std::size_t nuclear_slot = 0;
  // Positive exponent-product screening cutoff; zero selects libcint's default.
  // This is not a bound on integral error or a validation tolerance.
  double exponent_cutoff = 0;
};
struct GtoCapability {
  GtoSupport support;
  std::string_view reason, build;
  bool external_allocations = false;
};
struct GtoShell {
  std::size_t slot, shell;
};
// Active axes are (mu,nu) or (mu,nu,lambda,sigma), in chemists' notation.
// Each axis may refer to a different Mole snapshot; no implicit basis merging.
struct GtoTask {
  std::array<GtoShell, 4> axes;
};
GtoCapability QueryGto(const GtoRequest& request,
                       std::span<const MoleView> inputs);

// Planning copies task metadata and snapshot identities using
// planner_allocator. Temporary backend packing is also charged to that resource
// and released before return. The execution plan separately reports its exact
// single-worker backing. For kAllowExternal, execution_limit also admits the
// reported external payloads; unbounded third-party scratch remains outside it.
struct GtoExternalMemory {
  // Requested payload, not a bound on capacity, allocator overhead or kernel
  // scratch.
  std::size_t packing_payload_bytes = 0, batch_payload_bytes = 0;
  bool unbounded_internal = false;
};
struct GtoMdState;
struct GtoLibintxState;
struct GtoLibint2State;
class GtoPlan {
 public:
  GtoPlan(GtoRequest request, std::span<const MoleView> inputs,
          std::span<const GtoTask> tasks, Allocator planner_allocator,
          std::size_t execution_limit = kMaxAllocation);
  GtoPlan(const GtoPlan&) = delete;
  GtoPlan& operator=(const GtoPlan&) = delete;
  ~GtoPlan() = default;
  const ModuleMemoryPlan<6>& Memory() const& {
    return *memory_;
  }
  const ModuleMemoryPlan<6>& Memory() const&& = delete;
  const GtoRequest& Request() const& {
    return request_;
  }
  const GtoRequest& Request() const&& = delete;
  std::size_t Rank() const {
    return GtoRank(request_.op);
  }
  std::size_t Size() const {
    return blocks_.Size();
  }
  std::span<const std::size_t> Shape(std::size_t block) const&;
  std::span<const std::size_t> Shape(std::size_t block) const&& = delete;
  std::size_t MetadataBytes() const {
    return ArraySizeAdd(ArraySizeAdd(blocks_.Bytes(), states_.Bytes()),
                        normalized_.Bytes());
  }
  GtoExternalMemory ExternalMemory() const {
    return external_;
  }
  const BasisDigest& Key() const& {
    return key_;
  }
  const BasisDigest& Key() const&& = delete;

 private:
  friend class GtoEngine;
  friend class GtoTensorPlan;
  friend struct GtoMdState;
  friend struct GtoLibintxState;
  friend struct GtoLibint2State;
  struct Block {
    std::array<int, 4> shells;
    std::array<std::size_t, 4> shape, factors;
  };
  void RequireInputs(std::span<const MoleView> inputs) const;
  GtoRequest request_;
  Buffer<Block> blocks_;
  Buffer<BasisDigest> states_;
  Buffer<double> normalized_;
  std::optional<ModuleMemoryPlan<6>> memory_;
  BasisDigest key_{};
  GtoExternalMemory external_{};
};

// One binding per worker; no concurrent calls on the same engine. Plan must
// outlive the engine. Bind copies backend data; Mole/Basis are only borrowed
// during binding and when their current identities are checked at batch entry.
class GtoEngine {
  friend class GtoTensorPlan;
  class ValidatedInputs {
    friend class GtoEngine;
    friend class GtoTensorPlan;
    explicit ValidatedInputs() = default;
  };

 public:
  GtoEngine(const GtoPlan& plan, std::span<const MoleView> inputs,
            Allocator allocator);
  // Tensor execution validates shared inputs once before binding its workers.
  GtoEngine(const GtoPlan& plan, std::span<const MoleView> inputs,
            Allocator allocator, ValidatedInputs);
  GtoEngine(GtoPlan&&, std::span<const MoleView>, Allocator) = delete;
  GtoEngine(const GtoPlan&&, std::span<const MoleView>, Allocator) = delete;
  GtoEngine(const GtoEngine&) = delete;
  GtoEngine& operator=(const GtoEngine&) = delete;
  ~GtoEngine();
  // Observable native vector capacities only; containers without a capacity
  // query and internal caches are omitted. ExternalMemory reports known
  // payload.
  std::size_t ExternalBindingBytes() const;
  void ComputeBatch(std::span<const MoleView> current, std::size_t first,
                    std::span<const NDArray<double>> outputs,
                    GtoWrite write = GtoWrite::kAssign);
  void ComputeBatch(std::span<const MoleView> current, std::size_t first,
                    std::span<const NDArray<std::complex<double>>> outputs,
                    GtoWrite write = GtoWrite::kAssign);

 private:
  template <class T>
  void Compute(std::span<const MoleView> current, std::size_t first,
               std::span<const NDArray<T>> outputs, GtoWrite write);
  const GtoPlan& plan_;
  Buffer<std::byte> backing_;
  ModuleResources<6> resources_;
  GtoMdState* md_ = nullptr;
  GtoLibintxState* libintx_ = nullptr;
  GtoLibint2State* libint2_ = nullptr;
};

enum class GtoSymmetry : std::uint8_t { kS1, kS4, kS8 };
class ExecutionContext;
// Whole-molecule chemists' integrals. s4 = [npair,npair], s8 = [npairpair],
// pair(i,j)=i*(i+1)/2+j, i>=j. Only real Coulomb permits pair packing.
// Into overwrites caller-owned output. It prepares explicit worker bindings
// before execution; numerical loops reuse their scratch. No MPI communication.
class GtoTensorPlan {
 public:
  GtoTensorPlan(GtoRequest request, MoleView molecule, GtoSymmetry symmetry,
                Allocator planner_allocator,
                std::size_t worker_limit = kMaxAllocation);
  std::span<const std::size_t> Shape() const& {
    return std::span(shape_).first(rank_);
  }
  std::span<const std::size_t> Shape() const&& = delete;
  const GtoPlan& ShellPlan() const& {
    return *plan_;
  }
  const GtoPlan& ShellPlan() const&& = delete;
  void Into(MoleView molecule, NDArray<double> output,
            Allocator worker_allocator, ExecutionContext& context) const;
  void Into(MoleView molecule, NDArray<std::complex<double>> output,
            Allocator worker_allocator, ExecutionContext& context) const;

 private:
  template <class T>
  void Compute(MoleView molecule, NDArray<T> output, Allocator worker_allocator,
               ExecutionContext& context) const;
  std::optional<GtoPlan> plan_;
  GtoSymmetry symmetry_;
  std::array<std::size_t, 4> shape_{};
  std::size_t rank_ = 0;
};

}  // namespace autoqc
#endif
