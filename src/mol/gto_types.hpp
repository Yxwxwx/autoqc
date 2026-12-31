#ifndef AUTOQC_GTO_TYPES_HPP
#define AUTOQC_GTO_TYPES_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <numbers>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

// Raw chemists' factors. Each pair is Hermitian, the product is bilinear.
// SS factors omit (1/2c)^2, matching the raw GTO kernels.
struct CoulombFactors {
  using Complex = std::complex<double>;
  AOFrame frame{};
  AoRepresentation representation{};
  BasisDigest identity{};
  std::size_t rank = 0;
  std::span<const double> spatial;
  std::span<const Complex> large, small, spin_free;
  // Real spatial LL expansion with time-even SS where present. A partial
  // trace of joint CD pivots cannot reconstruct the LL spinor row.
  bool large_from_spatial = false;
  std::size_t Rank() const {
    return rank;
  }
  NDArray<const double, 3> Real() const {
    const auto n = frame.dimension;
    return {spatial, {rank, n, n}};
  }
  NDArray<const Complex, 3> Spinor(bool ss = false, bool scalar = false) const {
    const auto n = ArrayMultiply(2, frame.dimension);
    const auto values = ss ? (scalar ? spin_free : small) : large;
    ArrayRequire(!values.empty(), ArrayErrorCode::kLayout);
    return {values, {rank, n, n}};
  }
  template <class F>
  void CheckDisjoint(F&& check) const {
    check(spatial);
    check(large);
    check(small);
    check(spin_free);
  }
};

template <class T, std::size_t rank>
void CheckGtoMoleculeOutput(MoleView molecule, NDArray<T, rank> output) {
  const auto disjoint = [&](auto range) { ArrayCheckScratch(range, output); };
  if (molecule.coulomb) {
    molecule.coulomb->CheckDisjoint(disjoint);
  }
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
}

struct SpinorLabel {
  int kappa, two_j, two_mj;
};
constexpr std::size_t SpinorAngularSize(std::uint32_t l, int kappa = 0) {
  ArrayRequire(l <= 24, ArrayErrorCode::kLayout);
  if (kappa == 0) {
    return AngularSize(l, AoRepresentation::kSpinor);
  }
  ArrayRequire(kappa == -as<int>(l) - 1 || (l > 0 && kappa == as<int>(l)),
               ArrayErrorCode::kLayout);
  return kappa > 0 ? 2 * as<std::size_t>(l) : 2 * as<std::size_t>(l) + 2;
}
constexpr SpinorLabel LabelSpinor(std::uint32_t l, std::size_t index,
                                  int kappa = 0) {
  ArrayRequire(index < SpinorAngularSize(l, kappa), ArrayErrorCode::kBounds);
  if (kappa == 0) {
    if (index < 2 * as<std::size_t>(l)) {
      kappa = as<int>(l);
    } else {
      kappa = -as<int>(l) - 1;
      index -= 2 * as<std::size_t>(l);
    }
  }
  const int two_j = kappa > 0 ? 2 * as<int>(l) - 1 : 2 * as<int>(l) + 1;
  return {kappa, two_j, -two_j + 2 * as<int>(index)};
}

struct SpinorPartner {
  std::size_t index;
  int phase;
};
// Libcint/Condon–Shortley convention: Theta=-i sigma_y K, Theta²=-1.
// The partner has the same j and opposite mj; each j block has even size.
constexpr SpinorPartner TimeReverseSpinor(std::uint32_t l, std::size_t index,
                                          int kappa = 0) {
  const auto label = LabelSpinor(l, index, kappa);
  return {label.two_mj < 0 ? index + as<std::size_t>(-label.two_mj)
                           : index - as<std::size_t>(label.two_mj),
          (l + index) % 2 == 0 ? -1 : 1};
}

// Exact check for a prevalidated native or RKB permutation. The same native
// order may repeat for the large and small rows of a stacked RKB matrix.
inline bool SpinorHasKramersPartners(
    NDArray<const std::complex<double>, 2> first,
    NDArray<const std::complex<double>, 2> second,
    std::span<const std::size_t> order) {
  const auto n = order.size();
  if (!n || n % 2 || first.shape()[0] % n ||
      !std::ranges::equal(first.shape(), second.shape())) {
    return false;
  }
  for (auto start = 0UZ; start < first.shape()[0]; start += n) {
    for (auto i = 0UZ; i < n / 2; ++i) {
      if (order[i] >= n || order[i + n / 2] >= n) {
        return false;
      }
      const auto a = start + order[i], b = start + order[i + n / 2];
      const auto read = [](const auto& c, auto r, auto j) {
        return c.Read(as<std::ptrdiff_t>(r) * c.strides()[0] +
                      as<std::ptrdiff_t>(j) * c.strides()[1]);
      };
      for (auto j = 0UZ; j < first.shape()[1]; ++j) {
        if (read(second, a, j) != -std::conj(read(first, b, j)) ||
            read(second, b, j) != std::conj(read(first, a, j))) {
          return false;
        }
      }
    }
  }
  return true;
}

// Caller-owned permutation: paired column j is native spinor AO order[j].
// Choose Theta-positive representatives, so [u,Theta u] needs no phase factors.
// RKB groups [large u,small u,large Theta u,small Theta u].
inline void SpinorKramersOrderInto(
    MoleView molecule, std::span<std::size_t> order,
    AOFrameLayout layout = AOFrameLayout::kNative) {
  ArrayRequire(
      layout == AOFrameLayout::kNative || layout == AOFrameLayout::kRkb,
      ArrayErrorCode::kLayout);
  const bool rkb = layout == AOFrameLayout::kRkb;
  const auto shells = molecule.layout.shells;
  const auto offsets = molecule.layout.ao_loc[2];
  ArrayRequire(shells.size() == molecule.layout.counts.shells &&
                   offsets.size() == ArraySizeAdd(shells.size(), 1),
               ArrayErrorCode::kLayout);
  const auto check_alias = [&](auto source) {
    ArrayRequire(!ArrayRangesOverlap(order.data(), order.size_bytes(),
                                     source.data(), source.size_bytes()),
                 ArrayErrorCode::kAliasing);
  };
  check_alias(shells);
  check_alias(offsets);
  check_alias(molecule.bases);
  std::size_t count = 0;
  for (std::size_t i = 0; i < shells.size(); ++i) {
    const auto instance = shells[i];
    ArrayRequire(instance.basis_slot < molecule.bases.size(),
                 ArrayErrorCode::kBounds);
    const auto radial = molecule.bases[instance.basis_slot].shells;
    check_alias(radial);
    ArrayRequire(instance.radial_shell < radial.size(),
                 ArrayErrorCode::kBounds);
    const auto shell = radial[instance.radial_shell];
    ArrayRequire(shell.nctr > 0 && offsets[i] == count,
                 ArrayErrorCode::kLayout);
    count = ArraySizeAdd(count,
                         ArrayMultiply(shell.nctr, SpinorAngularSize(shell.l)));
  }
  ArrayRequire(offsets.back() == count &&
                   molecule.layout.counts.nao[2] == count &&
                   order.size() == ArrayMultiply(count, rkb ? 2 : 1),
               ArrayErrorCode::kLayout);
  const auto partner_offset = rkb ? count : count / 2;
  std::size_t pair = 0;
  for (std::size_t i = 0; i < shells.size(); ++i) {
    const auto instance = shells[i];
    const auto shell =
        molecule.bases[instance.basis_slot].shells[instance.radial_shell];
    const auto angular = SpinorAngularSize(shell.l);
    for (std::size_t contraction = 0; contraction < shell.nctr; ++contraction) {
      const auto offset = offsets[i] + contraction * angular;
      for (std::size_t j = 0; j < angular; ++j) {
        const auto reversed = TimeReverseSpinor(shell.l, j);
        if (reversed.phase > 0) {
          order[pair] = offset + j;
          order[partner_offset + pair] = offset + reversed.index;
          if (rkb) {
            order[count / 2 + pair] = count + offset + j;
            order[count + count / 2 + pair] = count + offset + reversed.index;
          }
          ++pair;
        }
      }
    }
  }
}

constexpr std::array<std::uint32_t, 3> CartesianPowers(std::uint32_t l,
                                                       std::size_t index) {
  ArrayRequire(l <= 24 && index < AngularSize(l, AoRepresentation::kCartesian),
               ArrayErrorCode::kBounds);
  for (std::uint32_t yz = 0; yz <= l; ++yz) {
    if (index <= yz) {
      return {l - yz, yz - as<std::uint32_t>(index), as<std::uint32_t>(index)};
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
  return as<int>(index) - as<int>(l);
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

// Under inversion about the common center an SS pair gains two
// additional minus signs, so the same rule holds for LL and SS.
constexpr bool GtoOddTriple(std::uint32_t a, std::uint32_t b, std::uint32_t q) {
  return ((a + b + q) & 1U) != 0;
}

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
  kBreitSLSL,
  kScalarPNuclearP,  // Unscaled real p V p, for spin-free X2C.
  // Spin-free p.p derivative kernels; still omit (1/2c) per S axis.
  kScalarCoulombSSLL,
  kScalarCoulombSSSS,
  kP1VXP1  // Real three-component (p* cross p | ,), libcint int2e_p1vxp1.
};
constexpr std::size_t GtoRank(GtoOperator op) {
  return op == GtoOperator::kCoulomb || op == GtoOperator::kP1VXP1 ||
                 (op >= GtoOperator::kCoulombSSLL &&
                  op <= GtoOperator::kBreitSLSL) ||
                 (op >= GtoOperator::kScalarCoulombSSLL &&
                  op <= GtoOperator::kScalarCoulombSSSS)
             ? 4
             : 2;
}
#ifdef AUTOQC_GTO_BACKEND
inline constexpr GtoBackend kGtoBackend = as<GtoBackend>(AUTOQC_GTO_BACKEND);
#endif
constexpr bool IsFittedCoulomb(GtoOperator op) {
  return op == GtoOperator::kCoulomb || op == GtoOperator::kCoulombSSLL ||
         op == GtoOperator::kCoulombSSSS ||
         op == GtoOperator::kScalarCoulombSSLL ||
         op == GtoOperator::kScalarCoulombSSSS;
}

template <class T>
auto CoulombPairFactors(const CoulombFactors& f, GtoOperator op) {
  if constexpr (std::same_as<T, double>) {
    ArrayRequire(op == GtoOperator::kCoulomb, ArrayErrorCode::kLayout);
    return std::pair{f.Real(), f.Real()};
  } else {
    const bool scalar = op == GtoOperator::kScalarCoulombSSLL ||
                        op == GtoOperator::kScalarCoulombSSSS;
    return std::pair{f.Spinor(op != GtoOperator::kCoulomb, scalar),
                     f.Spinor(op == GtoOperator::kCoulombSSSS ||
                                  op == GtoOperator::kScalarCoulombSSSS,
                              scalar)};
  }
}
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
  // Experimental outer screening with padded diagonal norms for same-space
  // spherical Md Coulomb; zero disables it. The cutoff is per ERI, not an
  // accumulated J/K or energy-error guarantee.
  double schwarz_cutoff = 0;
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
enum class GtoSymmetry : std::uint8_t { kS1, kS4, kS8 };
class ExecutionContext;
class GtoPlan {
 public:
  GtoPlan(GtoRequest request, std::span<const MoleView> inputs,
          std::span<const GtoTask> tasks, Allocator planner_allocator,
          std::size_t execution_limit = kMaxAllocation);
  // Logical shell tasks and physical storage for one component. Backend
  // availability, numerical screening and worker scratch are separate.
  struct Layout {
    std::array<std::size_t, 4> shape{};
    std::size_t rank{}, count{}, stored_blocks{}, component_bytes{};
    GtoSymmetry symmetry{};
    bool compact{}, symmetric{};
    constexpr std::span<const std::size_t> Shape() const& {
      ArrayRequire(rank <= shape.size(), ArrayErrorCode::kLayout);
      return std::span(shape).first(rank);
    }
    constexpr std::span<const std::size_t> Shape() const&& = delete;
  };
  static constexpr Layout Describe(GtoRequest request,
                                   const BasisLayoutCounts& basis,
                                   GtoSymmetry symmetry) {
    const auto rep = request.representation;
    ArrayRequire(rep <= AoRepresentation::kSpinor &&
                     request.op <= GtoOperator::kP1VXP1 &&
                     request.backend <= GtoBackend::kLibint2,
                 ArrayErrorCode::kLayout);
    Layout out;
    out.symmetric =
        request.op == GtoOperator::kCoulomb && rep != AoRepresentation::kSpinor;
    ArrayRequire(symmetry <= GtoSymmetry::kS8 &&
                     (symmetry == GtoSymmetry::kS1 || out.symmetric),
                 ArrayErrorCode::kLayout);
    out.symmetry = symmetry;
    const auto n = basis.nao[as<std::size_t>(rep)], shells = basis.shells;
    const auto pairs = [](std::size_t size) {
      return PairCount(size, PairKind::kSymmetric);
    };
    const auto arity = GtoRank(request.op);
    if (symmetry == GtoSymmetry::kS1) {
      out.rank = arity;
      std::fill_n(out.shape.begin(), arity, n);
    } else if (symmetry == GtoSymmetry::kS4) {
      out.rank = 2;
      out.shape[0] = out.shape[1] = pairs(n);
    } else {
      out.rank = 1;
      out.shape[0] = pairs(pairs(n));
    }
    out.component_bytes = ArrayMultiply(ArrayProduct(out.Shape()),
                                        rep == AoRepresentation::kSpinor
                                            ? sizeof(std::complex<double>)
                                            : sizeof(double));
    const auto rows =
        out.symmetric ? pairs(shells) : ArrayMultiply(shells, shells);
    out.count = arity == 2      ? rows
                : out.symmetric ? pairs(rows)
                                : ArrayMultiply(rows, rows);
    out.compact = arity == 4 && (request.backend == GtoBackend::kMd ||
                                 request.backend == GtoBackend::kLibcint);
    out.stored_blocks = out.compact ? rows : out.count;
    return out;
  }
  // Whole-molecule output, or explicit shell tasks via the constructor above.
  // Native Md and libcint two-electron plans store shell pairs;
  // quartets are generated in bounded batches.
  GtoPlan(GtoRequest request, MoleView molecule, GtoSymmetry symmetry,
          Allocator planner_allocator,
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
    return whole_ ? whole_->count : blocks_.Size();
  }
  // Shape() describes whole output; Shape(block) describes explicit task
  // output. Components are separate: multicomponent ComputeBatch outputs
  // prepend request.components to this orbital shape. Whole Into is
  // scalar-only.
  std::span<const std::size_t> Shape() const&;
  std::span<const std::size_t> Shape() const&& = delete;
  std::span<const std::size_t> Shape(std::size_t block) const&;
  std::span<const std::size_t> Shape(std::size_t block) const&& = delete;
  // Whole-molecule shell indices, in ComputeBatch order (all slots are zero).
  // Real Coulomb enumerates unique s8 quartets, regardless of output layout;
  // spinor and other operators enumerate the full ordered domain.
  GtoTask ShellTask(std::size_t index) const;
  // Explicit O(nshell^4) expansion, with independent allocator-owned metadata.
  GtoPlan MaterializeShellPlan(Allocator allocator) const;
  // Overwrites caller-owned local contiguous row-major output; no MPI or I/O.
  void Into(MoleView molecule, NDArray<double> output,
            Allocator worker_allocator, ExecutionContext& context) const;
  // Real s4 only. Partition the shell work and zero the unowned output.
  // Summing all partitions reconstructs the full tensor. No MPI calls here.
  void Into(MoleView molecule, NDArray<double> output,
            Allocator worker_allocator, ExecutionContext& context,
            std::size_t partition, std::size_t partitions) const;
  void Into(MoleView molecule, NDArray<std::complex<double>> output,
            Allocator worker_allocator, ExecutionContext& context) const;
  std::size_t MetadataBytes() const {
    return ArraySizeAdd(
        ArraySizeAdd(ArraySizeAdd(blocks_.Bytes(), states_.Bytes()),
                     normalized_.Bytes()),
        ArraySizeAdd(ArraySizeAdd(pair_order_.Bytes(), pair_batches_.Bytes()),
                     ArraySizeAdd(schwarz_.Bytes(), cint_packing_.Bytes())));
  }
  // Conservative self-norm estimates in canonical shell-pair order. Empty
  // when disabled. Borrowed storage has the same lifetime as this plan.
  std::span<const double> SchwarzBounds() const& {
    return schwarz_.Span();
  }
  std::span<const double> SchwarzBounds() const&& = delete;
  GtoExternalMemory ExternalMemory() const {
    return external_;
  }
  const BasisDigest& Key() const& {
    return key_;
  }
  const BasisDigest& Key() const&& = delete;

 private:
  friend class GtoEngine;
  friend struct GtoMdState;
  friend struct GtoLibintxState;
  friend struct GtoLibint2State;
  struct Block {
    std::array<int, 4> shells;
    std::array<std::size_t, 4> shape, factors;
  };
  GtoPlan(const GtoPlan& source, Allocator allocator);
  void Prepare(std::span<const MoleView> inputs, std::span<const GtoTask> tasks,
               Allocator allocator, std::size_t execution_limit);
  void PrepareSchwarz(MoleView molecule, Allocator allocator,
                      std::size_t execution_limit);
  void PrepareCintOptimizer();
  struct CintDeleter {
    void operator()(void* pointer) const noexcept;
  };
  bool Keep(const Block& block) const;
  Block Quartet(std::size_t index) const;
  Block Quartet(std::size_t bra, std::size_t ket) const;
  template <class T>
  void Compute(MoleView molecule, NDArray<T> output, Allocator worker_allocator,
               ExecutionContext& context, std::size_t partition = 0,
               std::size_t partitions = 1) const;
  void RequireInputs(std::span<const MoleView> inputs) const;
  GtoRequest request_;
  Buffer<Block> blocks_;
  Buffer<BasisDigest> states_;
  Buffer<double> normalized_, schwarz_;
  Buffer<std::size_t> pair_order_, pair_batches_;
  Buffer<std::byte> cint_packing_;
  std::unique_ptr<void, CintDeleter> cint_optimizer_;
  std::optional<ModuleMemoryPlan<6>> memory_;
  BasisDigest key_{};
  std::optional<BasisDigest> fit_;
  GtoExternalMemory external_{};
  std::optional<Layout> whole_;
};

// One binding per worker; no concurrent calls on the same engine. Plan must
// outlive the engine. Bind copies backend data; Mole/Basis are only borrowed
// during binding and when their current identities are checked at batch entry.
class GtoEngine {
  friend class GtoPlan;
  class ValidatedInputs {
    friend class GtoEngine;
    friend class GtoPlan;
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
  // Whole-molecule plans accept at most this many caller-owned shell outputs.
  // Binding is reused; execution allocates no AutoQC metadata or payload.
  static constexpr std::size_t kBatchLimit = 64;
  void ComputeBatch(std::span<const MoleView> current, std::size_t first,
                    std::span<const NDArray<double>> outputs,
                    GtoWrite write = GtoWrite::kAssign);
  void ComputeBatch(std::span<const MoleView> current, std::size_t first,
                    std::span<const NDArray<std::complex<double>>> outputs,
                    GtoWrite write = GtoWrite::kAssign);

  // Ordered shell tasks on a whole-molecule compact libcint/mdgint plan.
  // Unlike ComputeBatch, these need not belong to the canonical s8 enumeration.
  // At most kBatchLimit tasks; no allocation or backend rebinding on execution.
  template <class T>
  void ComputeTasksInto(std::span<const MoleView> current,
                        std::span<const GtoTask> tasks,
                        std::span<const NDArray<T>> outputs,
                        GtoWrite write = GtoWrite::kAssign);

 private:
  struct S8Output {
    std::span<double> values;
    std::span<const std::size_t> ao_offsets;
  };
  template <class T>
  void Compute(std::span<const MoleView> current, std::size_t first,
               std::span<const NDArray<T>> outputs, GtoWrite write);
  template <class T, bool kDirectS8 = false, bool kExplicitTasks = false>
  void ComputeBlocks(std::span<const MoleView> current, std::size_t first,
                     std::span<const NDArray<T>> outputs, GtoWrite write,
                     std::span<const GtoPlan::Block> blocks,
                     std::size_t bra_count = 0,
                     const S8Output* packed = nullptr);
  const GtoPlan& plan_;
  Buffer<std::byte> backing_;
  ModuleResources<6> resources_;
  GtoMdState* md_ = nullptr;
  GtoLibintxState* libintx_ = nullptr;
  GtoLibint2State* libint2_ = nullptr;
};

inline long double GtoAngularLogNorm(std::array<std::uint32_t, 3> powers) {
  const auto l = ArraySizeAdd(ArraySizeAdd(powers[0], powers[1]), powers[2]);
  ArrayRequire(l <= 24, ArrayErrorCode::kLayout);
  long double result = std::lgamma(as<long double>(l) + 1.5L) - std::log(2.L);
  for (auto power : powers) {
    result -= std::lgamma(as<long double>(power) + .5L);
  }
  return result / 2;
}
inline double CartesianAngularNormalization(
    std::array<std::uint32_t, 3> powers) {
  return as<double>(std::exp(GtoAngularLogNorm(powers)));
}

inline void GtoCompensatedAdd(long double value, long double& sum,
                              long double& correction) {
  const auto next = sum + value;
  correction += std::abs(sum) >= std::abs(value) ? (sum - next) + value
                                                 : (value - next) + sum;
  sum = next;
}
inline void NormalizeRadialCoefficientsInto(BasisView basis,
                                            std::size_t shell_index,
                                            std::span<double> output) {
  ArrayRequire(shell_index < basis.shells.size(), ArrayErrorCode::kBounds);
  const auto& shell = basis.shells[shell_index];
  const auto* prepared = basis.Prepared();
  if (!prepared) {
    auto selected = basis;
    selected.shells = basis.shells.subspan(shell_index, 1);
    ValidateBasis(selected);
  }
  ArrayRequire(output.size() == ArrayMultiply(shell.nprim, shell.nctr));
  ArrayRequire(
      !ArrayRangesOverlap(output.data(), output.size_bytes(),
                          basis.exponents.data(),
                          basis.exponents.size_bytes()) &&
          !ArrayRangesOverlap(output.data(), output.size_bytes(),
                              basis.coefficients.data(),
                              basis.coefficients.size_bytes()) &&
          !ArrayRangesOverlap(output.data(), output.size_bytes(),
                              basis.shells.data(), basis.shells.size_bytes()),
      ArrayErrorCode::kAliasing);
  if (prepared) {
    ArrayRequire(ArraySizeAdd(shell.coefficient_offset, output.size()) <=
                     prepared->normalized.size(),
                 ArrayErrorCode::kLayout);
    ArrayRequire(!ArrayRangesOverlap(output.data(), output.size_bytes(),
                                     prepared->normalized.data(),
                                     prepared->normalized.size_bytes()),
                 ArrayErrorCode::kAliasing);
    std::ranges::copy(
        prepared->normalized.subspan(shell.coefficient_offset, output.size()),
        output.begin());
    return;
  }
  const auto exponents =
      basis.exponents.subspan(shell.exponent_offset, shell.nprim);
  const auto coefficients =
      basis.coefficients.subspan(shell.coefficient_offset, output.size());
  const long double power = as<long double>(shell.l) + 1.5L;
  for (std::size_t c = 0; c < shell.nctr; ++c) {
    double scale = 0;
    for (std::size_t p = 0; p < shell.nprim; ++p) {
      scale = std::max(scale, std::abs(coefficients[c * shell.nprim + p]));
    }
    long double norm = 0, correction = 0, absolute_sum = 0;
    for (std::size_t p = 0; p < shell.nprim; ++p) {
      const long double cp =
          as<long double>(coefficients[c * shell.nprim + p]) / scale;
      for (std::size_t q = 0; q <= p; ++q) {
        const long double cq =
            as<long double>(coefficients[c * shell.nprim + q]) / scale;
        const long double a = exponents[p], b = exponents[q];
        const auto ratio =
            std::sqrt(std::min(a, b)) / std::sqrt(std::max(a, b));
        const auto overlap = std::pow(2 * ratio / (1 + ratio * ratio), power);
        const auto term = (p == q ? 1.L : 2.L) * cp * cq * overlap;
        absolute_sum += std::abs(term);
        GtoCompensatedAdd(term, norm, correction);
      }
    }
    norm += correction;
    // shortcut: reject cancellation near extended roundoff; use higher
    // precision when such contractions are required instead of returning a
    // spurious norm.
    ArrayRequire(std::isfinite(norm) &&
                     norm > 32 * std::numeric_limits<long double>::epsilon() *
                                absolute_sum,
                 ArrayErrorCode::kNumeric);
    for (std::size_t p = 0; p < shell.nprim; ++p) {
      const long double cp =
          as<long double>(coefficients[c * shell.nprim + p]) / scale;
      if (cp == 0) {
        output[c * shell.nprim + p] = 0;
        continue;
      }
      const auto log_primitive =
          (std::log(2.L) +
           power * (std::log(2.L) + std::log(as<long double>(exponents[p]))) -
           std::lgamma(power)) /
          2;
      const auto value = std::copysign(
          std::exp(std::log(std::abs(cp)) + log_primitive - std::log(norm) / 2),
          cp);
      ArrayRequire(std::isfinite(value) &&
                       std::abs(value) <= std::numeric_limits<double>::max(),
                   ArrayErrorCode::kNumeric);
      const auto coefficient = as<double>(value);
      ArrayRequire(coefficient != 0, ArrayErrorCode::kNumeric);
      output[c * shell.nprim + p] = coefficient;
    }
  }
}

// Expand the associated Legendre polynomial and (x+i*y)^m, then divide by
// each Cartesian angular norm. Accumulation stays extended through
// cancellation.
inline long double GtoSolidHarmonic(
    std::uint32_t angular, int signed_m, std::array<std::uint32_t, 3> powers,
    const std::array<long double, 49>& factorial) {
  const int l = as<int>(angular), m = std::abs(signed_m);
  const int x = as<int>(powers[0]), y = as<int>(powers[1]);
  long double sum = 0, correction = 0;
  for (int k = 0; k <= (l - m) / 2; ++k) {
    for (int j = 0; j <= m; ++j) {
      if ((j % 2 == 0) != (signed_m >= 0) || x - m + j < 0 || y - j < 0 ||
          (x - m + j) % 2 || (y - j) % 2) {
        continue;
      }
      const int ix = (x - m + j) / 2, iy = (y - j) / 2, iz = k - ix - iy;
      if (iz < 0) {
        continue;
      }
      const auto term =
          factorial[2 * l - 2 * k] * factorial[m] /
          (std::ldexp(1.L, l) * factorial[l - k] * factorial[l - m - 2 * k] *
           factorial[ix] * factorial[iy] * factorial[iz] * factorial[j] *
           factorial[m - j]);
      GtoCompensatedAdd((k + j / 2) % 2 ? -term : term, sum, correction);
    }
  }
  const auto norm =
      std::sqrt((2 * l + 1) * factorial[l - m] /
                (4 * std::numbers::pi_v<long double> * factorial[l + m]));
  return (sum + correction) * norm * (m == 0 ? 1.L : std::sqrt(2.L));
}
inline void CartesianToSphericalInto(std::uint32_t l,
                                     NDArray<double, 2> output) {
  ArrayRequire(l <= 24, ArrayErrorCode::kLayout);
  const auto cart = AngularSize(l, AoRepresentation::kCartesian),
             sph = AngularSize(l, AoRepresentation::kSpherical);
  ArrayRequire(output.shape()[0] == cart && output.shape()[1] == sph);
  ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
  std::array<long double, 49> factorial{};
  factorial[0] = 1;
  for (std::size_t i = 1; i < factorial.size(); ++i) {
    factorial[i] = factorial[i - 1] * i;
  }
  for (std::size_t a = 0; a < cart; ++a) {
    const auto powers = CartesianPowers(l, a);
    const auto angular_norm = std::exp(GtoAngularLogNorm(powers));
    for (std::size_t b = 0; b < sph; ++b) {
      output.At({a, b}) =
          as<double>(GtoSolidHarmonic(l, SphericalMagneticNumber(l, b), powers,
                                      factorial) /
                     angular_norm);
    }
  }
}

// A fixed m couples to one real harmonic for m=0 and two otherwise.
// Emit in native row order within each column (p is px,py,pz).
template <class Emit>
void ComputeAngularSpinor(std::uint32_t l, int kappa, Emit&& emit) {
  using C = std::complex<double>;
  const auto spinor = SpinorAngularSize(l, kappa),
             sph = AngularSize(l, AoRepresentation::kSpherical);
  for (std::size_t column = 0; column < spinor; ++column) {
    const auto label = LabelSpinor(l, column, kappa);
    for (int spin = 0; spin < 2; ++spin) {
      const int magnetic = (label.two_mj + (spin == 0 ? -1 : 1)) / 2;
      const auto m = as<std::uint32_t>(std::abs(magnetic));
      if (m > l) {
        continue;
      }
      const auto ll = as<double>(2 * l + 1);
      const double fraction =
          (ll + (spin == 0 ? 1 : -1) * label.two_mj) / (2 * ll);
      const double cg = label.kappa < 0
                            ? std::sqrt(fraction)
                            : (spin == 0 ? -1 : 1) * std::sqrt(1 - fraction);
      const auto base = as<std::size_t>(spin) * sph;
      if (!m) {
        emit(base + (l == 1 ? 2U : l), column, C(cg));
        continue;
      }
      const auto coefficient = cg * std::numbers::sqrt2 / 2 *
                               (magnetic > 0 && magnetic % 2 ? -1 : 1);
      const C x(coefficient, 0),
          y(0, magnetic > 0 ? coefficient : -coefficient);
      if (l == 1) {
        emit(base, column, x);
        emit(base + 1, column, y);
      } else {
        emit(base + l - m, column, y);
        emit(base + l + m, column, x);
      }
    }
  }
}

struct SpinorAngularEntry {
  std::uint8_t row;
  std::complex<double> value;
};

template <class Emit>
void ForEachAngularSpinor(std::uint32_t l, int kappa, Emit&& emit) {
#ifdef AUTOQC_SDK_ANGULAR
  extern const SpinorAngularEntry kSpinorEntries[];
  extern const std::uint16_t kSpinorOffsets[];
  const auto width = SpinorAngularSize(l, kappa);
  // The complete l shell starts after sum(4k + 2, k < l) columns.
  const auto first = 2 * l * l + (kappa < 0 ? 2 * l : 0);
  for (auto j = 0UZ; j < width; ++j) {
    for (auto i = kSpinorOffsets[first + j]; i < kSpinorOffsets[first + j + 1];
         ++i) {
      const auto& entry = kSpinorEntries[i];
      emit(as<std::size_t>(entry.row), j, entry.value);
    }
  }
#else
  ComputeAngularSpinor(l, kappa, std::forward<Emit>(emit));
#endif
}

inline void SphericalToSpinorInto(std::uint32_t l,
                                  NDArray<std::complex<double>, 2> output,
                                  int kappa) {
  ArrayRequire(output.shape()[0] == SpinorAngularSize(l) &&
               output.shape()[1] == SpinorAngularSize(l, kappa));
  FillInto(output, std::complex<double>{});
  ForEachAngularSpinor(
      l, kappa, [&](auto i, auto j, auto value) { output.At({i, j}) = value; });
}

// Prepared shell-local spinor values and Cartesian derivatives. Owns normalized
// coefficients and angular transforms; the supplied allocator must outlive it.
// No borrowed BasisView survives construction. Coordinates are relative to the
// shell center, in bohr. Output [value/dx/dy/dz,alpha/beta,contraction*spinor].
class GtoSpinorShellValues {
 public:
  using Complex = std::complex<double>;
  GtoSpinorShellValues(BasisView basis, std::size_t shell_index,
                       Allocator allocator,
                       std::size_t byte_limit = kMaxAllocation) {
    ArrayRequire(shell_index < basis.shells.size(), ArrayErrorCode::kBounds);
    auto selected = basis;
    selected.shells = basis.shells.subspan(shell_index, 1);
    ValidateBasis(selected);
    const auto shell = selected.shells[0];
    angular_ = shell.l;
    ArrayRequire(angular_ <= 24, ArrayErrorCode::kLayout);
    nprim_ = shell.nprim;
    nctr_ = shell.nctr;
    cart_ = AngularSize(angular_, AoRepresentation::kCartesian);
    const auto sph = AngularSize(angular_, AoRepresentation::kSpherical);
    spinor_ = SpinorAngularSize(angular_);
    size_ = ArrayMultiply(nctr_, spinor_);
    const auto real_count = ArraySizeAdd(nprim_, ArrayMultiply(nprim_, nctr_));
    const auto transform_count =
        ArrayMultiply(ArrayMultiply(2, cart_), spinor_);
    const auto cs_count = ArrayMultiply(cart_, sph);
    const auto ss_count = ArrayMultiply(ArrayMultiply(2, sph), spinor_);
    const auto bytes = ArraySizeAdd(
        sizeof(*this) + sizeof(Buffer<double>) + sizeof(Buffer<Complex>),
        ArraySizeAdd(
            ArrayMultiply(ArraySizeAdd(real_count, cs_count), sizeof(double)),
            ArraySizeAdd(ArrayMultiply(ArraySizeAdd(transform_count, ss_count),
                                       sizeof(Complex)),
                         ArrayMultiply(cart_, sizeof(Powers)))));
    ArrayRequire(bytes <= byte_limit, ArrayErrorCode::kWorkspace);
    real_ = Allocate<double>(allocator, real_count);
    transform_ = Allocate<Complex>(allocator, transform_count);
    powers_ = Allocate<Powers>(allocator, cart_);
    std::ranges::copy(basis.exponents.subspan(shell.exponent_offset, nprim_),
                      real_.Span().begin());
    NormalizeRadialCoefficientsInto(basis, shell_index,
                                    real_.Span().subspan(nprim_));
    auto cart_sph = Allocate<double>(allocator, cs_count);
    auto sph_spin = Allocate<Complex>(allocator, ss_count);
    NDArray<double, 2> cs(cart_sph.Span(), {cart_, sph});
    NDArray<Complex, 2> ss(sph_spin.Span(), {2 * sph, spinor_});
    CartesianToSphericalInto(angular_, cs);
    SphericalToSpinorInto(angular_, ss);
    for (std::size_t a = 0; a < cart_; ++a) {
      const auto p = CartesianPowers(angular_, a);
      powers_.Span()[a] = p;
      const auto norm = CartesianAngularNormalization(p);
      for (std::size_t spin = 0; spin < 2; ++spin) {
        for (std::size_t j = 0; j < spinor_; ++j) {
          Complex value{};
          for (std::size_t m = 0; m < sph; ++m) {
            value += cs.At({a, m}) * ss.At({spin * sph + m, j});
          }
          transform_.Span()[(a * 2 + spin) * spinor_ + j] = norm * value;
        }
      }
    }
  }
  std::size_t Size() const {
    return size_;
  }
  // Synchronous, allocation-free overwrite; independent outputs allow
  // concurrent calls. Preflight errors preserve output; numerical overflow
  // invalidates it.
  void Into(std::array<double, 3> displacement,
            NDArray<Complex, 3> output) const {
    ArrayRequire(!output.IsConjugated() &&
                     std::ranges::equal(
                         output.shape(),
                         std::array{std::size_t{4}, std::size_t{2}, size_}),
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output);
    ArrayCheckScratch(real_.Span(), output);
    ArrayCheckScratch(transform_.Span(), output);
    ArrayCheckScratch(powers_.Span(), output);
    ArrayCheckScratch(std::span(this, 1), output);
    std::array<std::array<double, 25>, 3> powers{};
    double radius2 = 0;
    for (std::size_t d = 0; d < 3; ++d) {
      const auto x = displacement[d];
      ArrayRequire(std::isfinite(x), ArrayErrorCode::kNumeric);
      radius2 += x * x;
      powers[d][0] = 1;
      for (std::size_t k = 1; k <= angular_; ++k) {
        powers[d][k] = powers[d][k - 1] * x;
        ArrayRequire(std::isfinite(powers[d][k]), ArrayErrorCode::kNumeric);
      }
    }
    ArrayRequire(std::isfinite(radius2), ArrayErrorCode::kNumeric);
    FillInto(output, Complex{});
    for (std::size_t ctr = 0; ctr < nctr_; ++ctr) {
      double radial = 0, gradient = 0;
      for (std::size_t p = 0; p < nprim_; ++p) {
        const auto exponent = real_.Span()[p];
        const auto v = real_.Span()[nprim_ + ctr * nprim_ + p] *
                       std::exp(-exponent * radius2);
        radial += v;
        gradient -= 2 * exponent * v;
      }
      ArrayRequire(std::isfinite(radial) && std::isfinite(gradient),
                   ArrayErrorCode::kNumeric);
      for (std::size_t a = 0; a < cart_; ++a) {
        const auto p = powers_.Span()[a];
        const auto poly = powers[0][p[0]] * powers[1][p[1]] * powers[2][p[2]];
        std::array<double, 4> values{poly * radial, 0, 0, 0};
        for (std::size_t d = 0; d < 3; ++d) {
          double derivative = 0;
          if (p[d]) {
            derivative = p[d];
            for (std::size_t k = 0; k < 3; ++k) {
              derivative *= powers[k][p[k] - (k == d)];
            }
          }
          values[d + 1] =
              derivative * radial + poly * displacement[d] * gradient;
        }
        for (auto value : values) {
          ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
        }
        for (std::size_t spin = 0; spin < 2; ++spin) {
          for (std::size_t j = 0; j < spinor_; ++j) {
            const auto transform =
                transform_.Span()[(a * 2 + spin) * spinor_ + j];
            for (std::size_t d = 0; d < 4; ++d) {
              output.At({d, spin, ctr * spinor_ + j}) += values[d] * transform;
            }
          }
        }
      }
    }
  }

 private:
  using Powers = std::array<std::uint32_t, 3>;
  template <class T>
  static Buffer<T> Allocate(Allocator allocator, std::size_t n) {
    auto result = Buffer<T>::Create(allocator, n);
    if (!result) {
      throw std::bad_alloc();
    }
    return std::move(result).Value();
  }
  std::uint32_t angular_;
  std::size_t nprim_, nctr_, cart_, spinor_, size_;
  Buffer<double> real_;
  Buffer<Complex> transform_;
  Buffer<Powers> powers_;
};

}  // namespace autoqc
#endif  // AUTOQC_GTO_TYPES_HPP
