#ifndef AUTOQC_SCF_DRIVER_HPP
#define AUTOQC_SCF_DRIVER_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "mol/mole_builder.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/smh.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"

namespace autoqc {

enum class SCFStabilityChannel : std::uint8_t {
  kInternal,
  kRHFSpinBreaking,
  kUHFSpinMixing,
  kUHFRealToComplex,
  kRHFRealToComplex
};

constexpr bool IsImaginaryStabilityChannel(SCFStabilityChannel channel) {
  return channel == SCFStabilityChannel::kUHFRealToComplex ||
         channel == SCFStabilityChannel::kRHFRealToComplex;
}

class RHF;
class ComplexRHF;
class UHF;
class ROHF;
class GHF;
class KRHF;
class X2CHF;
struct RkbSCFOrbitals;
struct SCFStabilityOptions;
struct SCFStableOPTOptions;

// Shared molecular preparation and execution; the included method supplies
// its physical Fock and occupation contract through CRTP hooks. The iteration
// kernel also accepts ordinary functions without requiring inheritance.
template <class Derived, LapackScalar T>
class HartreeFock : public SCFIndependentOrbitals {
  template <class, LapackScalar>
  friend class HartreeFock;

 public:
  using Scalar = T;
  using IntegralScalar = double;

 protected:
  // Optional provider diagnostics are values; legacy return types are ignored.
  template <class Prepare>
  static AtomicPreparationReport CollectPreparation(Prepare&& prepare) {
    if constexpr (std::is_same_v<
                      std::remove_cvref_t<decltype(std::forward<Prepare>(
                          prepare)())>,
                      AtomicPreparationReport>) {
      return std::forward<Prepare>(prepare)();
    } else {
      (void)std::forward<Prepare>(prepare)();
      return {};
    }
  }
  explicit HartreeFock(const Mole& molecule)
      : molecule_(
            molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr)),
        spin_(static_cast<int>(molecule.View().electrons % 2)) {}
  ~HartreeFock() = default;

 public:
  HartreeFock(const HartreeFock&) = delete;
  HartreeFock& operator=(const HartreeFock&) = delete;
  const SCFResult<Scalar>& LatestResult() const& {
    ArrayRequire(latest_result_.has_value(), ArrayErrorCode::kLayout);
    return *latest_result_;
  }
  const SCFResult<Scalar>& LatestResult() const&& = delete;
  template <class Source, class OneBody>
    requires(std::same_as<Source, KRHF> &&
             std::same_as<T, std::complex<double>> &&
             (std::same_as<Derived, X2CHF> ||
              std::derived_from<Derived, RkbSCFOrbitals>))
  SCFResult<T> EmbedReference(const Source& source,
                              const SCFResult<T>& reference,
                              const OneBody& hamiltonian) const {
    const auto& target = static_cast<const Derived&>(*this);
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(
        reference.Channels() == 1 &&
            reference.Frame() == source.Frame(hamiltonian) &&
            reference.Frame() == Frame() &&
            reference.Molecule().View().state_hash ==
                molecule_.View().state_hash &&
            reference.Identity() == hamiltonian.Identity(source.Identity()),
        ArrayErrorCode::kLayout);
    const auto identity = [&] {
      if constexpr (std::derived_from<Derived, RkbSCFOrbitals>) {
        static_assert(requires { OneBody::kOptions.interaction; });
        ArrayRequire(
            OneBody::kOptions.light_speed == Derived::kOptions.light_speed &&
                OneBody::kOptions.interaction ==
                    Derived::kOptions.interaction &&
                OneBody::kOptions.with_ssss == Derived::kOptions.with_ssss &&
                !target.HasVisscherCorrection(),
            ArrayErrorCode::kLayout);
        return target.Identity();
      } else {
        return hamiltonian.Identity(target.Identity());
      }
    }();
    const auto n = reference.Frame().dimension, rank = reference.Report().rank;
    ArrayRequire(
        rank <= n && rank % 2 == 0 &&
            reference.Frame().representation == AoRepresentation::kSpinor,
        ArrayErrorCode::kShape);
    double electrons = 0;
    for (std::size_t i = 0; i < rank; i += 2) {
      const auto occupation = reference.Occupations()[i];
      ArrayRequire((occupation == 0 || occupation == 1) &&
                       reference.Occupations()[i + 1] == occupation &&
                       (target.SOSCFActive(rank, i) || occupation == 0),
                   ArrayErrorCode::kLayout);
      electrons += 2 * occupation;
    }
    ArrayRequire(electrons == molecule_.View().electrons,
                 ArrayErrorCode::kLayout);
    return SCFResult<T>(
        molecule_, 1, Frame(), identity,
        [&](const Mole&, auto overlap, auto hcore, auto state) {
          CopyInto(reference.Overlap(), overlap);
          CopyInto(reference.Hcore(), hcore);
          CopyInto(reference.Density(), state.Density(0));
          CopyInto(reference.Fock(), state.Fock(0));
          CopyInto(reference.Coefficients(), state.Coefficients(0));
          std::ranges::fill(state.occupations, 0.);
          std::ranges::fill(state.energies,
                            std::numeric_limits<double>::infinity());
          std::ranges::copy(reference.Occupations(), state.occupations.begin());
          std::ranges::copy(reference.Energies(), state.energies.begin());
          return reference.Report();
        });
  }
  auto Stability() const;
  template <class... OneBody>
  auto Stability(SCFStabilityOptions options,
                 const OneBody&... hamiltonian) const;
  auto StableOPT();
  template <class... OneBody>
  auto StableOPT(SCFStableOPTOptions options, const OneBody&... hamiltonian);
  template <class Target>
    requires(std::same_as<Derived, RHF> && std::same_as<Target, UHF>)
  auto StableOPT(Target& target) const;
  template <class Target, class... OneBody>
    requires(std::same_as<Derived, RHF> && std::same_as<Target, UHF>)
  auto StableOPT(Target& target, SCFStableOPTOptions options,
                 const OneBody&... hamiltonian) const;
  template <class Target>
    requires((std::same_as<Derived, UHF> && std::same_as<Target, GHF>) ||
             (std::same_as<Derived, RHF> && std::same_as<Target, ComplexRHF>) ||
             (std::same_as<Derived, ROHF> && std::same_as<Target, UHF>))
  auto Stability(const Target& target) const;
  template <class Target, class... OneBody>
    requires((std::same_as<Derived, UHF> && std::same_as<Target, GHF>) ||
             (std::same_as<Derived, RHF> && std::same_as<Target, ComplexRHF>) ||
             (std::same_as<Derived, ROHF> && std::same_as<Target, UHF>) ||
             (std::same_as<Derived, KRHF> && sizeof...(OneBody) == 1 &&
              (std::same_as<Target, X2CHF> ||
               std::derived_from<Target, RkbSCFOrbitals>)))
  auto Stability(const Target& target, SCFStabilityOptions options,
                 const OneBody&... hamiltonian) const;
  template <class Target>
    requires((std::same_as<Derived, UHF> && std::same_as<Target, GHF>) ||
             (std::same_as<Derived, RHF> && std::same_as<Target, ComplexRHF>) ||
             (std::same_as<Derived, ROHF> && std::same_as<Target, UHF>))
  auto StableOPT(Target& target) const;
  template <class Target, class... OneBody>
    requires((std::same_as<Derived, UHF> && std::same_as<Target, GHF>) ||
             (std::same_as<Derived, RHF> && std::same_as<Target, ComplexRHF>) ||
             (std::same_as<Derived, ROHF> && std::same_as<Target, UHF>) ||
             (std::same_as<Derived, KRHF> && sizeof...(OneBody) == 1 &&
              (std::same_as<Target, X2CHF> ||
               std::derived_from<Target, RkbSCFOrbitals>)))
  auto StableOPT(Target& target, SCFStableOPTOptions options,
                 const OneBody&... hamiltonian) const;
  Derived& WithOptions(SCFOptions options) {
    Derived::ValidateOptions(options);
    options_ = options;
    return static_cast<Derived&>(*this);
  }
  Derived& WithSOSCF(SOSCFOptions options = {}) {
    auto configured = options_;
    configured.soscf = options;
    return WithOptions(configured);
  }
  Derived& WithDIIS(DIISKind kind) {
    auto options = options_;
    options.diis = kind;
    return WithOptions(options);
  }
  Derived& WithJK(JKAlgorithm algorithm) {
    algorithm_ = algorithm;
    return static_cast<Derived&>(*this);
  }
  Derived& WithBackend(GtoBackend backend) {
    backend_ = backend;
    return static_cast<Derived&>(*this);
  }
  const Mole& Molecule() const {
    return molecule_;
  }
  std::size_t Channels() const {
    return Derived::kChannels;
  }
  AOFrame Frame() const {
    if constexpr (requires {
                    static_cast<const Derived&>(*this).ConfiguredFrame();
                  }) {
      return static_cast<const Derived&>(*this).ConfiguredFrame();
    } else {
      return static_cast<const Derived&>(*this).MakeFrame(molecule_.View());
    }
  }
  template <class OneBody>
  AOFrame FrameFor(const OneBody& hamiltonian) const {
    if constexpr (requires { hamiltonian.MakeFrame(molecule_.View()); }) {
      return hamiltonian.MakeFrame(molecule_.View());
    } else {
      return Frame();
    }
  }
  template <class OneBody>
  AOFrame IntegralFrameFor(MoleView molecule,
                           const OneBody& hamiltonian) const {
    if constexpr (requires { hamiltonian.MakeFrame(molecule); }) {
      return hamiltonian.MakeFrame(molecule);
    } else {
      return Derived::IntegralFrame(molecule);
    }
  }
  static AOFrame MakeFrame(MoleView molecule) {
    return MakeAOFrame(molecule, AoRepresentation::kSpherical);
  }
  static NDArray<T, 2> DensityBlock(SCFStateView<T> state,
                                    std::size_t channel) {
    return state.Density(channel);
  }
  static NDArray<const T, 2> DensityBlock(NDArray<const T, 3> density,
                                          std::size_t channel) {
    const auto slab =
        density.SliceAxis(0, NDArraySlice::Range(channel, channel + 1));
    return {density.Storage(),
            {density.shape()[1], density.shape()[2]},
            {density.strides()[1], density.strides()[2]},
            slab.Origin(),
            density.IsConjugated()};
  }
  template <class Build>
  static void OneBodyInto(Build&& build, const Mole&,
                          NDArray<double, 2> overlap, NDArray<double, 2> hcore,
                          NDArray<double, 2> scratch) {
    build(overlap, hcore, scratch);
  }
  static std::array<SCFOccupation, 2> Filling(std::int64_t electrons,
                                              std::int64_t spin) {
    ArrayRequire(electrons >= 0 && spin >= -electrons && spin <= electrons &&
                     electrons % 2 == std::abs(spin % 2),
                 ArrayErrorCode::kNumeric);
    const auto alpha =
        electrons / 2 + spin / 2 + (electrons % 2 + spin % 2) / 2;
    return {SCFOccupation{static_cast<std::size_t>(alpha), 0, 1},
            SCFOccupation{static_cast<std::size_t>(electrons - alpha), 0, 1}};
  }
  static AOFrame IntegralFrame(MoleView molecule) {
    return MakeAOFrame(molecule, AoRepresentation::kSpherical);
  }
  static constexpr GtoSymmetry IntegralStorage() {
    return GtoSymmetry::kS8;
  }
  template <class OneBody>
  AtomicPreparationReport PrepareOneBody(const Mole& owned, GtoRequest request,
                                         const OneBody& hamiltonian,
                                         NDArray<Scalar, 2> overlap,
                                         NDArray<Scalar, 2> hcore,
                                         NDArray<Scalar, 2> scratch,
                                         ExecutionContext& context) const {
    AtomicPreparationReport report;
    const auto build = [&](NDArray<double, 2> s, NDArray<double, 2> h,
                           NDArray<double, 2> work) {
      report.Add(CollectPreparation([&] {
        return hamiltonian.Into(owned.View(), request, s, h, work,
                                owned.GetAllocator(), context,
                                owned.MaxMemoryBytes());
      }));
    };
    Derived::OneBodyInto(build, owned, overlap, hcore, scratch);
    return report;
  }
  template <class OneBody, class Consume>
  decltype(auto) WithOrbitals(const Mole&, const OneBody&, std::size_t,
                              Consume&& consume) const {
    return consume(static_cast<const Derived&>(*this));
  }

  // UHF and ROHF share physical spin Focks, but optimize different orbitals.
  static void FockInto(SCFStateView<T> state, NDArray<const T, 2> hcore,
                       std::span<const JKOutput<T>> jk,
                       std::span<T> effective) {
    for (std::size_t channel = 0; channel < Derived::kChannels; ++channel) {
      auto fock = state.Fock(channel);
      CopyInto(hcore, fock);
      for (std::size_t h = 0; h < Derived::kJKChannels; ++h) {
        CopyInto(jk[h].j, fock, T{1}, T{1});
      }
      CopyInto(jk[channel].k, fock, T{-1}, T{1});
    }
    if (effective.data() != state.fock.data()) {
      std::ranges::copy(state.fock, effective.begin());
    }
  }
  static void EffectiveFockInto(const SCFProblemView<T>&, SCFStateView<T>,
                                std::span<const SCFOccupation>, std::span<T>,
                                std::span<T>) {}

  BasisDigest Identity() const {
    return static_cast<const Derived&>(*this).MakeIdentity();
  }
  BasisDigest MakeIdentity() const {
    BasisHash hash;
    hash.Text("autoqc-nonrelativistic-coulomb-hf-v1");
    for (auto byte : molecule_.View().state_hash) {
      hash.Byte(byte);
    }
    hash.Word(static_cast<std::uint64_t>(Frame().representation));
    hash.Word(Derived::kIdentity);
    hash.Word(std::bit_cast<std::uint64_t>(static_cast<std::int64_t>(spin_)));
    return hash.Finish();
  }
  Derived& WithInitialDensity(std::span<const DensityView<Scalar>> densities) {
    return SetInitialDensity(densities, Frame());
  }

 protected:
  void ValidateInitialDensity(const AOFrame& frame) const {
    if (!initial_density_.Size()) {
      return;
    }
    ArrayRequire(initial_density_frame_ && *initial_density_frame_ == frame,
                 ArrayErrorCode::kLayout);
    ArrayRequire(initial_density_.Size() ==
                     ArrayMultiply(Channels(), ArrayMultiply(frame.dimension,
                                                             frame.dimension)),
                 ArrayErrorCode::kShape);
  }
  Derived& SetInitialDensity(std::span<const DensityView<Scalar>> densities,
                             const AOFrame& frame) {
    const auto n = frame.dimension;
    ArrayRequire(densities.size() == Channels(), ArrayErrorCode::kShape);
    for (const auto& density : densities) {
      ArrayRequire(density.frame == frame && density.matrix.shape()[0] == n &&
                       density.matrix.shape()[1] == n,
                   ArrayErrorCode::kLayout);
      SCFCheckHermitian(density.matrix);
    }
    auto data =
        GtoAllocate<Scalar>(molecule_.GetAllocator(),
                            ArrayMultiply(Channels(), ArrayMultiply(n, n)));
    for (std::size_t h = 0; h < Channels(); ++h) {
      CopyInto(
          densities[h].matrix,
          NDArray<Scalar, 2>(data.Span().subspan(h * n * n, n * n), {n, n}));
    }
    initial_density_ = std::move(data);
    initial_density_frame_ = frame;
    guess_density_ = false;
    restart_identity_.reset();
    return static_cast<Derived&>(*this);
  }

 public:
  // Explicitly project occupied source MOs through the target AO metric.
  // Unlike WithRestart, a different source basis or Hamiltonian is allowed.
  template <class Source, class OneBody = NonrelativisticOneBody>
  Derived& WithInitialGuess(const Source& source,
                            const OneBody& one_body = {}) {
    GtoRequest request(backend_, GtoOperator::kOverlap,
                       AoRepresentation::kSpherical);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const auto frame = FrameFor(one_body);
    auto density = ProjectInitialOrbitals<Scalar>(
        molecule_, frame, Channels(), source, request, options_.overlap_cutoff);
    initial_density_ = std::move(density);
    initial_density_frame_ = frame;
    guess_density_ = true;
    restart_identity_.reset();
    return static_cast<Derived&>(*this);
  }
  Derived& WithInitialGuess(InitialGuessKind kind) {
    ArrayRequire(kind <= InitialGuessKind::kSAP, ArrayErrorCode::kLayout);
    initial_density_ = {};
    initial_density_frame_.reset();
    restart_identity_.reset();
    guess_ = kind;
    guess_density_ = false;
    return static_cast<Derived&>(*this);
  }
  template <class Restart, class OneBody = NonrelativisticOneBody>
  Derived& WithRestart(const Restart& restart, const OneBody& one_body = {}) {
    ArrayRequire(restart.Identity() == one_body.Identity(Identity()),
                 ArrayErrorCode::kLayout);
    SetInitialDensity(restart.Densities(), FrameFor(one_body));
    restart_identity_ = restart.Identity();
    return static_cast<Derived&>(*this);
  }

 protected:
  template <class JK, class DensityBlock>
  static void FockWithJKInto(const AOFrame& integral_frame, JK& jk,
                             std::span<Scalar> values,
                             DensityBlock&& density_block,
                             SCFStateView<Scalar> state,
                             NDArray<const Scalar, 2> hcore,
                             std::span<Scalar> effective) {
    constexpr auto rhs = Derived::kJKChannels;
    const auto m = integral_frame.dimension, count = ArrayMultiply(m, m);
    ArrayRequire(values.size() >= ArrayMultiply(2 * rhs, count),
                 ArrayErrorCode::kWorkspace);
    std::array<DensityView<Scalar>, rhs> densities;
    std::array<JKOutput<Scalar>, rhs> outputs;
    for (std::size_t h = 0; h < rhs; ++h) {
      densities[h] = {integral_frame, density_block(h),
                      DensitySymmetry::kGeneral};
      outputs[h] = {
          NDArray<Scalar, 2>(values.subspan(2 * h * count, count), {m, m}),
          NDArray<Scalar, 2>(values.subspan((2 * h + 1) * count, count),
                             {m, m})};
    }
    if constexpr (!std::is_same_v<
                      JK,
                      JKWorkspace<typename Derived::IntegralScalar, Scalar>>) {
      CheckJKBindings(integral_frame, rhs,
                      std::span<const DensityView<Scalar>>(densities),
                      std::span<const JKOutput<Scalar>>(outputs), true, true,
                      GtoWrite::kAssign);
    }
    jk.Compute(densities, outputs, true, true, GtoWrite::kAssign);
    Derived::FockInto(state, hcore, outputs, effective);
  }
  template <SCFStabilityChannel channel = SCFStabilityChannel::kInternal,
            class JK, class Consume>
  static auto ConsumeResponse(const AOFrame& frame,
                              const AOFrame& integral_frame, JK& jk,
                              std::span<Scalar> values, std::size_t remaining,
                              Consume&& consume) {
    if constexpr (channel == SCFStabilityChannel::kRHFSpinBreaking) {
      return consume(typename Derived::SpinBreakingResponse(frame, jk),
                     remaining);
    } else {
      const auto response = [&](const AOFrame& actual,
                                NDArray<const Scalar, 3> d,
                                NDArray<Scalar, 3> f) {
        const auto n = frame.dimension;
        const std::array shape{Derived::kChannels, n, n};
        ArrayRequire(
            actual == frame && !d.IsDistributed() && !f.IsDistributed(),
            ArrayErrorCode::kLayout);
        ArrayRequire(std::ranges::equal(d.shape(), shape) &&
                         std::ranges::equal(f.shape(), shape),
                     ArrayErrorCode::kShape);
        ArrayRequire(f.IsContiguous(), ArrayErrorCode::kLayout);
        ArrayCheckOutput(f, d);
        const auto out = f.Storage().subspan(f.Origin(), f.Size());
        const std::array<Scalar, 1> zero{};
        FockWithJKInto(
            integral_frame, jk, values,
            [&](std::size_t h) { return Derived::DensityBlock(d, h); },
            SCFStateView<Scalar>{
                frame, Derived::kChannels, {}, out, {}, {}, {}},
            NDArray<const Scalar, 2>(zero, {n, n}, {0, 0}), out);
      };
      return consume(response, remaining);
    }
  }

 public:
  // The callback borrows prepared JK scratch for this synchronous call only.
  template <SCFStabilityChannel channel = SCFStabilityChannel::kInternal,
            class Consume, class OneBody = NonrelativisticOneBody>
  auto WithResponse(const SCFResult<Scalar>& reference, Consume&& consume,
                    std::size_t byte_limit = kMaxAllocation,
                    const OneBody& hamiltonian = {}) const {
    static_assert(channel == SCFStabilityChannel::kInternal ||
                  channel == SCFStabilityChannel::kRHFSpinBreaking);
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(reference.Frame() == FrameFor(hamiltonian) &&
                     reference.Channels() == Derived::kChannels &&
                     reference.Identity() == hamiltonian.Identity(Identity()),
                 ArrayErrorCode::kLayout);
    const auto& owned = reference.Molecule();
    const auto limit = std::min(
        {byte_limit, owned.MaxMemoryBytes(), molecule_.MaxMemoryBytes()});
    ArrayRequire(reference.Bytes() <= limit, ArrayErrorCode::kWorkspace);
    const auto available = limit - reference.Bytes();
    const auto allocator = owned.GetAllocator();
    Runtime runtime;
    ExecutionContext context(runtime);
    GtoRequest request(
        backend_, GtoOperator::kCoulomb,
        IntegralFrameFor(owned.View(), hamiltonian).representation);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const JKPlan<typename Derived::IntegralScalar> plan(
        owned.View(), request, algorithm_, Derived::IntegralStorage(),
        allocator, context, available);
    constexpr auto rhs = Derived::kJKChannels;
    JKWorkspace<typename Derived::IntegralScalar, Scalar> jk(plan, rhs,
                                                             allocator);
    const auto count =
        ArrayMultiply(plan.Frame().dimension, plan.Frame().dimension);
    const auto elements = channel == SCFStabilityChannel::kInternal
                              ? ArrayMultiply(2 * rhs, count)
                              : 0;
    auto used = ArraySizeAdd(plan.MetadataBytes(), plan.PayloadBytes());
    used = ArraySizeAdd(used, ArraySizeAdd(sizeof(jk), jk.ControlledBytes()));
    used = ArraySizeAdd(used,
                        ArraySizeAdd(jk.ExternalPayloadBytes(),
                                     ArrayMultiply(elements, sizeof(Scalar))));
    ArrayRequire(used <= available, ArrayErrorCode::kWorkspace);
    auto values = GtoAllocate<Scalar>(allocator, elements);
    auto result = ConsumeResponse<channel>(reference.Frame(), plan.Frame(), jk,
                                           values.Span(), available - used,
                                           std::forward<Consume>(consume));
    context.Close();
    runtime.Shutdown();
    return result;
  }
  SCFResult<Scalar> Run() const {
    return Run(NonrelativisticOneBody{});
  }
  template <class OneBody>
  SCFResult<Scalar> Run(const OneBody& hamiltonian) const {
    return RunWithOptimizer(nullptr, hamiltonian);
  }
  // prepare(owned_molecule, request, algorithm, context, rhs, consume) must
  // synchronously call consume(integral_frame, workspace) once. The workspace
  // supplies exact Coulomb Compute with the ordinary GetJKInto contract.
  template <class Prepare, class OneBody = NonrelativisticOneBody>
  SCFResult<Scalar> RunWithJK(const Prepare& prepare,
                              const OneBody& hamiltonian = {}) const {
    return RunWithOptimizer(nullptr, hamiltonian, prepare);
  }
  // Synchronous borrowed coefficient optimizer; no callback is retained.
  template <class WeightOptimizer, class OneBody = NonrelativisticOneBody>
  SCFResult<Scalar> RunWithMixingOptimizer(
      WeightOptimizer& weights, const OneBody& hamiltonian = {}) const {
    return RunWithOptimizer(nullptr, hamiltonian, nullptr, weights);
  }
  // Paper Appendix26/27: pair F/D mixing before the bounded model microloop.
  template <class OneBody = NonrelativisticOneBody,
            class Prepare = std::nullptr_t>
    requires(std::same_as<Derived, RHF> || std::same_as<Derived, ComplexRHF> ||
             std::same_as<Derived, UHF> || std::same_as<Derived, GHF> ||
             std::same_as<Derived, ROHF> || std::same_as<Derived, X2CHF> ||
             std::same_as<Derived, KRHF>)
  SCFResult<Scalar> RunWithSMH(SMHMicroOptions options = {},
                               const OneBody& hamiltonian = {},
                               std::size_t start_cycle = 3,
                               const Prepare& prepare = nullptr) const {
    options.Validate();
    ArrayRequire(!options_.soscf, ArrayErrorCode::kLayout);
    (void)ArrayMultiply(options_.max_cycles,
                        ArraySizeAdd(options.max_iterations, 1));
    const auto prepare_micro = [&](const Mole& owned, const auto& problem,
                                   auto filling, Allocator allocator,
                                   std::size_t limit, auto&& iterate,
                                   const auto& orbitals) {
      return WithSMHMicro(options, start_cycle, owned, problem, filling,
                          allocator, limit, iterate, orbitals);
    };
    return RunWithOptimizer(nullptr, hamiltonian, prepare, nullptr,
                            prepare_micro);
  }

 protected:
  template <class Filling, class Iterate, class Orbitals>
  auto WithSMHMicro(SMHMicroOptions options, std::size_t start_cycle,
                    const Mole& owned, const SCFProblemView<Scalar>& problem,
                    Filling filling, Allocator allocator, std::size_t limit,
                    Iterate&& iterate, const Orbitals& orbitals) const {
    limit = std::min(limit, owned.ResourceOwner()->AvailableBytes());
    constexpr bool kramers = std::same_as<Derived, KRHF>;
    constexpr bool no_pair = std::derived_from<Orbitals, RkbSCFOrbitals>;
    constexpr auto representation =
        (std::same_as<Derived, X2CHF> || kramers || no_pair)
            ? AoRepresentation::kSpinor
            : AoRepresentation::kSpherical;
    const SMHSpatialModel model(
        owned.View(), allocator, {}, {}, limit, representation,
        no_pair ? AOFrameLayout::kRkb : AOFrameLayout::kNative,
        no_pair ? problem.frame.small_component_scale : 1);
    constexpr bool spin_stacked = std::same_as<Derived, GHF>;
    constexpr bool shared_orbitals = std::same_as<Derived, ROHF>;
    const auto& frame = [&]() -> const AOFrame& {
      if constexpr (spin_stacked) {
        return model.SpinFrame();
      } else {
        return model.SourceFrame();
      }
    }();
    ArrayRequire(problem.frame == frame, ArrayErrorCode::kLayout);
    const auto order = [&]() -> std::span<const std::size_t> {
      if constexpr (kramers) {
        return orbitals.KramersOrder();
      } else {
        return {};
      }
    }();
    std::array<SCFOccupation, 2> micro_filling{};
    ArrayRequire(filling.size() <= micro_filling.size(),
                 ArrayErrorCode::kShape);
    std::ranges::copy(filling, micro_filling.begin());
    if constexpr (no_pair) {
      micro_filling[0].first = problem.frame.dimension / 2;
    }
    const auto fixed = ArraySizeAdd(model.Bytes(), sizeof(micro_filling));
    ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
    SMHMicroWorkspace<Scalar, spin_stacked, shared_orbitals, kramers, no_pair>
        micro(model, problem.overlap,
              std::span(micro_filling).first(filling.size()), allocator,
              options, limit - fixed, order);
    const auto orbital_operator = [&] {
      if constexpr (shared_orbitals) {
        return [&](auto proposed, auto overlap, auto scratch, auto effective) {
          Derived::EffectiveFockInto(
              SCFProblemView<Scalar>{proposed.frame, overlap, {}, 0}, proposed,
              filling, scratch, effective);
        };
      } else {
        return nullptr;
      }
    }();
    return iterate([&](std::size_t cycle, auto current, auto d, auto f,
                       SCFReport& report) {
      if (cycle < start_cycle) {
        return;
      }
      ++report.smh_calls;
      try {
        const auto step = micro.RefineInto(
            current, d, f,
            [&](auto proposed, auto zero, auto jk, auto output) {
              ++report.smh_model_builds;
              Derived::FockInto(proposed, zero, jk, output);
            },
            orbital_operator);
        report.smh_iterations += step.iterations;
        report.smh_sweeps = ArraySizeAdd(report.smh_sweeps, step.sweeps);
        report.smh_rotations =
            ArraySizeAdd(report.smh_rotations, step.rotations);
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kNumeric &&
            error.Code() != ArrayErrorCode::kBackend) {
          throw;
        }
        // RefineInto preserves the already prepared exact macro candidate.
        ++report.smh_fallbacks;
      }
    });
  }

 public:
  template <class Optimizer, class OneBody = NonrelativisticOneBody,
            class Prepare = std::nullptr_t,
            class WeightOptimizer = std::nullptr_t,
            class MicroPrepare = std::nullptr_t>
  SCFResult<Scalar> RunWithOptimizer(
      const Optimizer& optimizer, const OneBody& hamiltonian = {},
      const Prepare& prepare = nullptr,
      WeightOptimizer&& weight_optimizer = nullptr,
      const MicroPrepare& prepare_micro = nullptr) const {
    Derived::ValidateOptions(options_);
    ArrayRequire(molecule_.NumShells() > 0, ArrayErrorCode::kShape);
    if constexpr (!std::is_same_v<Optimizer, std::nullptr_t>) {
      ArrayRequire(!options_.soscf && options_.damping == 0,
                   ArrayErrorCode::kLayout);
    }
    const auto identity = hamiltonian.Identity(Identity());
    ArrayRequire(!restart_identity_ || *restart_identity_ == identity,
                 ArrayErrorCode::kLayout);
    const auto frame = FrameFor(hamiltonian);
    ValidateInitialDensity(frame);
    ArrayRequire(std::in_range<std::int64_t>(molecule_.View().electrons),
                 ArrayErrorCode::kOverflow);
    const auto electrons =
        static_cast<std::int64_t>(molecule_.View().electrons);
    const auto spin = static_cast<std::int64_t>(spin_);
    constexpr std::size_t channels = Derived::kChannels;
    const auto filling = Derived::Filling(electrons, spin);
    auto result = SCFResult<Scalar>(
        molecule_, channels, frame, identity,
        [&](const Mole& owned, NDArray<Scalar, 2> overlap,
            NDArray<Scalar, 2> hcore, SCFStateView<Scalar> state) {
          const auto allocator = owned.GetAllocator();
          const auto n = state.frame.dimension;
          const auto spatial_frame =
              IntegralFrameFor(owned.View(), hamiltonian);
          const auto m = spatial_frame.dimension;
          Runtime runtime;
          ExecutionContext context(runtime);
          GtoRequest request(backend_, GtoOperator::kOverlap,
                             spatial_frame.representation);
          request.memory_mode = GtoMemoryMode::kAllowExternal;
          const auto preparation = CollectPreparation([&] {
            return static_cast<const Derived&>(*this).PrepareOneBody(
                owned, request, hamiltonian, overlap, hcore, state.Fock(0),
                context);
          });
          request.op = GtoOperator::kCoulomb;
          constexpr std::size_t rhs = Derived::kJKChannels;
          std::size_t consumed = 0;
          bool completed = false;
          auto execute = [&](const AOFrame& integral_frame, auto& jk) {
            if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
              ArrayRequire(++consumed == 1, ArrayErrorCode::kLayout);
            }
            ArrayRequire(integral_frame == spatial_frame,
                         ArrayErrorCode::kLayout);
            auto jk_values = GtoAllocate<Scalar>(
                allocator, ArrayMultiply(2 * rhs, ArrayMultiply(m, m)));
            SCFWorkspace<Scalar, !std::is_same_v<MicroPrepare, std::nullptr_t>,
                         std::same_as<Derived, ROHF> &&
                             !std::is_same_v<MicroPrepare, std::nullptr_t>>
                workspace(n, channels, allocator, options_,
                          owned.MaxMemoryBytes());
            const SCFProblemView<Scalar> problem{
                state.frame, overlap.AsConst(), hcore.AsConst(),
                NuclearRepulsion(owned.View())};
            auto potential = [&](auto&& density_block,
                                 SCFStateView<Scalar> current,
                                 NDArray<const Scalar, 2> one_electron,
                                 std::span<Scalar> effective) {
              FockWithJKInto(
                  spatial_frame, jk, jk_values.Span(),
                  std::forward<decltype(density_block)>(density_block), current,
                  one_electron, effective);
            };
            auto build_physical = [&](SCFStateView<Scalar> current,
                                      std::span<Scalar> effective) {
              potential(
                  [&](std::size_t h) {
                    return Derived::DensityBlock(current, h).AsConst();
                  },
                  current, hcore.AsConst(), effective);
              Derived::EffectiveFockInto(problem, current, filling,
                                         jk_values.Span(), effective);
            };
            struct BuildFock {
              decltype(build_physical)& physical;
              const OneBody& model;
              void operator()(SCFStateView<Scalar> current,
                              std::span<Scalar> effective) const {
                physical(current, effective);
              }
              std::optional<double> EnergyCorrection(
                  SCFStateView<Scalar>) const {
                if constexpr (requires { model.EnergyOffset(); }) {
                  return model.EnergyOffset();
                } else {
                  return std::nullopt;
                }
              }
            };
            const BuildFock build{build_physical, hamiltonian};
            const bool guess_density =
                guess_density_ ||
                (!initial_density_.Size() && guess_ != InitialGuessKind::kCore);
            const bool have_density =
                initial_density_.Size() != 0 || guess_density;
            InitialGuessReport guess_report;
            if (initial_density_.Size()) {
              std::ranges::copy(initial_density_.Span(), state.density.begin());
            } else if (guess_density) {
              const auto guess = MakeInitialGuess<Scalar>(
                  owned, state.frame, channels, request, guess_,
                  options_.overlap_cutoff, filling, &guess_report);
              std::ranges::copy(guess.Span(), state.density.begin());
              if constexpr (requires(const Derived& method) {
                              method.MixInitialGuess(state);
                            }) {
                static_cast<const Derived&>(*this).MixInitialGuess(state);
              }
            }
            const auto external_payload = [&] {
              if constexpr (requires { jk.ExternalPayloadBytes(); }) {
                return jk.ExternalPayloadBytes();
              } else {
                return std::size_t{0};
              }
            }();
            return static_cast<const Derived&>(*this).WithOrbitals(
                owned, hamiltonian, external_payload,
                [&](const auto& orbitals) {
                  using Chart =
                      SCFOrbitalChartFor<std::decay_t<decltype(orbitals)>>;
                  std::optional<SCFSOSCFWorkspace<Scalar, Chart>> soscf;
                  if (options_.soscf) {
                    soscf.emplace(n, channels, allocator, *options_.soscf,
                                  orbitals,
                                  owned.MaxMemoryBytes() - workspace.Bytes());
                  }
                  const auto iterate = [&](auto&& micro) {
                    if constexpr (std::is_same_v<Optimizer, std::nullptr_t>) {
                      return workspace.Run(
                          problem, std::span(filling).first(channels), state,
                          build, have_density, orbitals,
                          soscf ? &*soscf : nullptr, nullptr, nullptr,
                          guess_density, weight_optimizer, micro);
                    } else {
                      const auto response = [&](const AOFrame& frame,
                                                NDArray<const Scalar, 3> d,
                                                NDArray<Scalar, 3> f) {
                        ArrayRequire(frame == state.frame,
                                     ArrayErrorCode::kLayout);
                        const std::array<Scalar, 1> zero{};
                        potential(
                            [&](std::size_t h) {
                              return Derived::DensityBlock(d, h);
                            },
                            SCFStateView<Scalar>{
                                frame, channels, {}, f.Storage(), {}, {}, {}},
                            NDArray<const Scalar, 2>(zero, {n, n}, {0, 0}),
                            f.Storage());
                      };
                      return workspace.Run(
                          problem, std::span(filling).first(channels), state,
                          build, have_density, orbitals,
                          static_cast<SCFSOSCFWorkspace<Scalar>*>(nullptr),
                          response,
                          [&](std::size_t rank, auto&& iterate) {
                            return optimizer(
                                state, identity, rank, orbitals, allocator,
                                owned.MaxMemoryBytes() - workspace.Bytes(),
                                iterate);
                          },
                          guess_density, weight_optimizer, micro);
                    }
                  };
                  auto report = [&] {
                    if constexpr (std::is_same_v<MicroPrepare,
                                                 std::nullptr_t>) {
                      return iterate(nullptr);
                    } else {
                      const auto available =
                          std::min(owned.ResourceOwner()->AvailableBytes(),
                                   owned.MaxMemoryBytes() - workspace.Bytes());
                      ArrayRequire(external_payload <= available,
                                   ArrayErrorCode::kWorkspace);
                      return prepare_micro(
                          owned, problem, std::span(filling).first(channels),
                          allocator, available - external_payload, iterate,
                          orbitals);
                    }
                  }();
                  report.initial_guess = guess_report;
                  report.hamiltonian_preparation = preparation;
                  if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
                    completed = true;
                  }
                  return report;
                });
          };
          const auto report = [&] {
            if constexpr (std::is_same_v<Prepare, std::nullptr_t>) {
              const JKPlan<typename Derived::IntegralScalar> plan(
                  owned.View(), request, algorithm_, Derived::IntegralStorage(),
                  allocator, context);
              JKWorkspace<typename Derived::IntegralScalar, Scalar> jk(
                  plan, rhs, allocator);
              return execute(plan.Frame(), jk);
            } else {
              return prepare(owned, request, algorithm_, context, rhs, execute);
            }
          }();
          if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
            ArrayRequire(consumed == 1 && completed, ArrayErrorCode::kLayout);
          }
          context.Close();
          runtime.Shutdown();
          return report;
        });
    latest_result_ = result;
    return result;
  }

 protected:
  void SetSpin(int spin) {
    spin_ = spin;
  }

 protected:
  Mole molecule_;
  mutable std::optional<SCFResult<Scalar>> latest_result_;
  int spin_;
  SCFOptions options_;
  Buffer<Scalar> initial_density_;
  std::optional<AOFrame> initial_density_frame_;
  InitialGuessKind guess_ = InitialGuessKind::kAtom;
  bool guess_density_ = false;
  std::optional<BasisDigest> restart_identity_;
  JKAlgorithm algorithm_ = JKAlgorithm::kInCore;
#ifdef AUTOQC_GTO_BACKEND
  GtoBackend backend_ = kGtoBackend;
#else
  GtoBackend backend_ = GtoBackend::kLibcint;
#endif
};

}  // namespace autoqc
#endif
