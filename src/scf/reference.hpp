#ifndef AUTOQC_SCF_REFERENCE_HPP
#define AUTOQC_SCF_REFERENCE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hamiltonian.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/soscf.hpp"
#include "spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

class RkbJKWorkspace;
template <MpiArrayScalar T, class JK, auto default_level>
class SCFJKService;
template <class JK>
struct SCFJKCapabilities {
  static constexpr SCFResponseKind kResponseKind =
      SCFResponseKind::kCallerDefined;
};
template <class A, class T>
struct SCFJKCapabilities<JKWorkspace<A, T>> {
  static constexpr SCFResponseKind kResponseKind =
      SCFResponseKind::kExactEnergyHessian;
};
template <>
struct SCFJKCapabilities<RkbJKWorkspace> {
  static constexpr SCFResponseKind kResponseKind =
      SCFResponseKind::kExactEnergyHessian;
};
template <MpiArrayScalar T, class JK, auto level>
struct SCFJKCapabilities<SCFJKService<T, JK, level>> : SCFJKCapabilities<JK> {};

template <class Backend>
using SCFBackendSpace = AoSpace<
    typename ReferenceTraits<typename Backend::WaveFunctionType>::Species,
    typename Backend::CoulombRepresentation, typename Backend::Scalar>;

template <class Backend, class Constraint, class Representation, class Scalar>
consteval bool SCFReferenceIs() {
  if constexpr (requires {
                  typename Backend::WaveFunctionType;
                  typename Backend::CoulombRepresentation;
                  typename Backend::Scalar;
                  typename ReferenceTraits<
                      typename Backend::WaveFunctionType>::Constraint;
                  typename ReferenceTraits<
                      typename Backend::WaveFunctionType>::Species;
                  ReferenceTraits<typename Backend::WaveFunctionType>::kValid;
                }) {
    return ReferenceTraits<typename Backend::WaveFunctionType>::kValid &&
           std::same_as<typename ReferenceTraits<
                            typename Backend::WaveFunctionType>::Species,
                        ElectronSpecies> &&
           std::same_as<typename ReferenceTraits<
                            typename Backend::WaveFunctionType>::Constraint,
                        Constraint> &&
           std::same_as<typename Backend::CoulombRepresentation,
                        Representation> &&
           std::same_as<typename Backend::Scalar, Scalar>;
  } else {
    return false;
  }
}

enum class SCFReferenceTransition : std::uint8_t {
  kNone,
  kOppositeSpin,
  kComplexOrbitals,
  kIndependentOrbitals,
  kSpinMixing,
  kUnpaired
};

// Only the reference/representation capability is static. Actual models must
// still prove equal scientific frames and physics before copying a state.
template <class Source, class Target>
consteval SCFReferenceTransition SCFReferenceTransitionFor() {
  using C = std::complex<double>;
  if constexpr (SCFReferenceIs<Source, ClosedShell, SpatialAo, double>() &&
                SCFReferenceIs<Target, CollinearUnrestricted, SpatialAo,
                               double>()) {
    return SCFReferenceTransition::kOppositeSpin;
  } else if constexpr (SCFReferenceIs<Source, ClosedShell, SpatialAo,
                                      double>() &&
                       SCFReferenceIs<Target, ClosedShell, SpatialAo, C>()) {
    return SCFReferenceTransition::kComplexOrbitals;
  } else if constexpr (SCFReferenceIs<Source, HighSpinRohf, SpatialAo,
                                      double>() &&
                       SCFReferenceIs<Target, CollinearUnrestricted, SpatialAo,
                                      double>()) {
    return SCFReferenceTransition::kIndependentOrbitals;
  } else if constexpr (SCFReferenceIs<Source, CollinearUnrestricted, SpatialAo,
                                      double>() &&
                       SCFReferenceIs<Target, GeneralSpinor, SpatialAo, C>()) {
    return SCFReferenceTransition::kSpinMixing;
  } else if constexpr ((SCFReferenceIs<Source, KramersPaired, Spinor2C, C>() ||
                        SCFReferenceIs<Source, KramersPaired, Rkb4C, C>()) &&
                       (SCFReferenceIs<Target, GeneralSpinor, Spinor2C, C>() ||
                        SCFReferenceIs<Target, GeneralSpinor, Rkb4C, C>())) {
    // KR's Hamiltonian selects native2C/RKB, so declared backend layouts alone
    // cannot certify a release. No 2C/4C conversion is performed here.
    return SCFReferenceTransition::kUnpaired;
  } else {
    return SCFReferenceTransition::kNone;
  }
}

template <class Source, class Target, bool explicit_model = false>
consteval bool SCFReferenceEmbedding() {
  constexpr auto transition = SCFReferenceTransitionFor<Source, Target>();
  return transition == SCFReferenceTransition::kComplexOrbitals ||
         transition == SCFReferenceTransition::kIndependentOrbitals ||
         transition == SCFReferenceTransition::kSpinMixing ||
         (explicit_model && transition == SCFReferenceTransition::kUnpaired);
}

// A same-reference constraint change requires explicit source/target models
// and an actual transport implementation, never just equal array dimensions.
template <class Source, class Target, class Models>
concept SCFConstraintRelease =
    kSeparateSCFModels<Models> &&
    requires(const Source& source, const Target& target,
             const SCFSourceModelType<Models>& from,
             const SCFTargetModelType<Models>& to,
             const SCFResult<typename Source::Scalar>& reference) {
      requires std::same_as<typename Source::Scalar, typename Target::Scalar>;
      requires std::same_as<typename Source::WaveFunctionType,
                            typename Target::WaveFunctionType>;
      {
        from.ReleaseReference(target, reference, to)
      } -> std::same_as<SCFResult<typename Target::Scalar>>;
    };

// Reference geometry is independent of Hamiltonian, AO representation and
// solver.
template <class Constraint>
struct SCFDeterminantReference : SCFIndependentOrbitals {
  static_assert(std::same_as<Constraint, GeneralSpinor> ||
                std::same_as<Constraint, SpinPolarized>);
  static constexpr std::size_t kChannels = 1;
  static std::array<SCFOccupation, 1> Filling(std::int64_t electrons,
                                              std::int64_t) {
    ArrayRequire(electrons >= 0, ArrayErrorCode::kNumeric);
    return {SCFOccupation{static_cast<std::size_t>(electrons), 0, 1}};
  }
  template <class T>
  static void EffectiveFockInto(const SCFProblemView<T>&, SCFStateView<T>,
                                std::span<const SCFOccupation>, std::span<T>,
                                std::span<T>) {}
};

template <>
struct SCFDeterminantReference<ClosedShell>
    : SCFDeterminantReference<GeneralSpinor> {
  static std::array<SCFOccupation, 1> Filling(std::int64_t electrons,
                                              std::int64_t spin) {
    ArrayRequire(spin == 0 && electrons >= 0 && electrons % 2 == 0,
                 ArrayErrorCode::kNumeric);
    return {SCFOccupation{static_cast<std::size_t>(electrons / 2), 0, 2}};
  }
};

template <>
struct SCFDeterminantReference<CollinearUnrestricted>
    : SCFDeterminantReference<GeneralSpinor> {
  static constexpr std::size_t kChannels = 2;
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
};

template <>
struct SCFDeterminantReference<KramersPaired>
    : SCFDeterminantReference<GeneralSpinor> {
  static std::array<SCFOccupation, 1> Filling(std::int64_t electrons,
                                              std::int64_t spin) {
    ArrayRequire(electrons >= 0 && electrons % 2 == 0 && spin == 0,
                 ArrayErrorCode::kShape);
    return {SCFOccupation{static_cast<std::size_t>(electrons), 0, 1}};
  }
};

template <>
struct SCFDeterminantReference<HighSpinRohf>
    : SCFDeterminantReference<CollinearUnrestricted> {
  static std::size_t OrbitalGroup(std::size_t) {
    return 0;
  }
  static void ValidateOptions(const SCFOptions& options) {
    options.Validate();
    // Density damping destroys the closed/open/virtual projector contract.
    ArrayRequire(options.damping == 0, ArrayErrorCode::kLayout);
  }
  static double ShiftWeight(SCFStateView<double> state,
                            std::span<const SCFOccupation>, std::size_t,
                            std::size_t, std::size_t column) {
    // One common orbital basis: closed/open/virtual shifts are 0, 1/2, 1.
    return 1 - .5 * (state.occupations[column] +
                     state.occupations[state.frame.dimension + column]);
  }
  static void ValidateInitial(const SCFProblemView<double>& problem,
                              std::span<const SCFOccupation> filling,
                              SCFStateView<double> state, bool initial,
                              NDArray<double, 2> product,
                              NDArray<double, 2> scratch) {
    ArrayRequire(state.channels == 2 && filling.size() == 2,
                 ArrayErrorCode::kShape);
    for (const auto occupation : filling) {
      ArrayRequire(occupation.first == 0 && occupation.weight == 1,
                   ArrayErrorCode::kLayout);
    }
    if (!initial) {
      return;
    }
    const auto check = [&](NDArray<const double, 2> expected) {
      double scale = 1, error = 0;
      for (std::size_t i = 0; i < expected.Size(); ++i) {
        ArrayRequire(std::isfinite(scratch.data()[i]),
                     ArrayErrorCode::kNumeric);
        scale = std::max(scale, std::abs(expected.data()[i]));
        error =
            std::max(error, std::abs(scratch.data()[i] - expected.data()[i]));
      }
      ArrayRequire(std::isfinite(error) && error <= 1e-8 * scale,
                   ArrayErrorCode::kNumeric);
    };
    for (std::size_t h = 0; h < 2; ++h) {
      const auto d = state.Density(h);
      SCFCheckHermitian(d.AsConst());
      MatmulInto(d, problem.overlap, product);
      double trace = 0;
      for (std::size_t i = 0; i < state.frame.dimension; ++i) {
        trace += product.At({i, i});
      }
      const auto count = static_cast<double>(filling[h].count);
      ArrayRequire(std::abs(trace - count) <= 1e-8 * std::max(1., count),
                   ArrayErrorCode::kNumeric);
      MatmulInto(product, d, scratch);
      check(d.AsConst());
    }
    const auto major = filling[0].count >= filling[1].count ? 0U : 1U;
    MatmulInto(state.Density(1 - major), problem.overlap, product);
    MatmulInto(product, state.Density(major), scratch);
    check(state.Density(1 - major).AsConst());
  }

  // Pc=Dminor S, Po=(Dmajor-Dminor)S, Pv=I-Dmajor S. Physical Focks are
  // untouched; the symmetrized Roothaan matrix is used only for orbital
  // updates.
  static void EffectiveFockInto(const SCFProblemView<double>& problem,
                                SCFStateView<double> state,
                                std::span<const SCFOccupation> filling,
                                std::span<double> scratch,
                                std::span<double> effective) {
    const auto n = state.frame.dimension, count = ArrayMultiply(n, n);
    ArrayRequire(filling.size() == 2 && state.channels == 2 &&
                     scratch.size() >= ArrayMultiply(4, count) &&
                     effective.size() == ArrayMultiply(2, count),
                 ArrayErrorCode::kWorkspace);
    const auto major = filling[0].count >= filling[1].count ? 0U : 1U;
    const auto pc = state.Matrix(scratch, 0), po = state.Matrix(scratch, 1),
               difference = state.Matrix(scratch, 2),
               tmp = state.Matrix(scratch, 3);
    const auto f = state.Matrix(effective, 0),
               delta = state.Matrix(effective, 1);
    MatmulInto(state.Density(1 - major), problem.overlap, pc);
    MatmulInto(state.Density(major), problem.overlap, po);
    CopyInto(pc, difference);
    CopyInto(po, difference, 1., 1.);
    for (std::size_t i = 0; i < n; ++i) {
      difference.At({i, i}) -= 1;
    }
    CopyInto(pc, po, -1., 1.);
    CopyInto(state.Fock(1 - major), delta, .5);
    CopyInto(state.Fock(major), delta, -.5, 1.);
    // Pc+Po+Pv=I gives Feff=Fc+Po^T (Fminor-Fmajor)/2 (Pc-Pv)+transpose.
    MatmulInto(delta, difference, tmp);
    MatmulInto(po.Adjoint(), tmp, f);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const auto value =
            f.At({i, j}) + f.At({j, i}) +
            .5 * (state.Fock(0).At({i, j}) + state.Fock(1).At({i, j}));
        f.At({i, j}) = f.At({j, i}) = value;
      }
    }
    CopyInto(f, delta);
  }

  static void MergeErrors(SCFStateView<double> state, std::span<double> error) {
    const auto first = state.Matrix(error, 0), second = state.Matrix(error, 1);
    CopyInto(second, first, 1., 1.);
    FillInto(second, 0.);
  }

  template <class Diagonalize>
  static void UpdateOrbitals(SCFStateView<double> state,
                             std::span<const SCFOccupation> filling,
                             std::size_t rank, bool initial,
                             NDArray<double, 2> scratch,
                             Diagonalize&& diagonalize) {
    const auto n = state.frame.dimension;
    const auto major = filling[0].count >= filling[1].count ? 0U : 1U;
    const auto core = filling[1 - major].count, occupied = filling[major].count;
    ArrayRequire(core <= occupied && occupied <= rank, ArrayErrorCode::kShape);
    diagonalize(0);
    CopyInto(state.Coefficients(0), state.Coefficients(1));
    std::copy_n(state.energies.data(), n, state.energies.data() + n);
    std::ranges::fill(state.occupations, 0.);
    for (std::size_t h = 0; h < 2; ++h) {
      std::fill_n(state.occupations.data() + h * n, core, 1.);
    }
    auto occupation = state.occupations.subspan(major * n, n);
    if (initial || core == occupied) {
      std::fill_n(occupation.begin(), occupied, 1.);
      return;
    }
    const NDArray<const double, 2> c(state.Coefficients(0).Storage(), {n, rank},
                                     {static_cast<std::ptrdiff_t>(n), 1});
    const NDArray<double, 2> fc(scratch.Storage(), {n, rank},
                                {scratch.strides()[0], scratch.strides()[1]},
                                scratch.Origin());
    MatmulInto(state.Fock(major), c, fc);
    for (std::size_t i = core; i < rank; ++i) {
      double energy = 0;
      for (std::size_t p = 0; p < n; ++p) {
        energy += c.At({p, i}) * fc.At({p, i});
      }
      ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
      fc.At({0, i}) = energy;
    }
    // Closed orbitals follow effective eigenvalues; open orbitals follow the
    // majority-spin physical Fock, including when beta is the majority.
    for (std::size_t open = core; open < occupied; ++open) {
      auto best = rank;
      double energy = std::numeric_limits<double>::infinity();
      for (std::size_t i = core; i < rank; ++i) {
        if (occupation[i] == 0 && fc.At({0, i}) < energy) {
          best = i;
          energy = fc.At({0, i});
        }
      }
      ArrayRequire(best < rank, ArrayErrorCode::kNumeric);
      occupation[best] = 1;
    }
  }
};

template <class W>
using SCFReferenceOrbitals =
    SCFDeterminantReference<typename ReferenceTraits<W>::Constraint>;

// Local reference x representation binding. Spin stacking is a space choice;
// native2C/RKB GeneralSpinor use the same filling without these four blocks.
template <class W, class Representation>
struct SCFReferenceBinding : SCFReferenceOrbitals<W> {
  using Constraint = typename ReferenceTraits<W>::Constraint;
  using Closure = DeterminantJKClosure<Constraint, Representation>;
  static constexpr std::size_t kChannels = Closure::kChannels;
  static constexpr std::size_t kJKChannels = Closure::kJKChannels;
  static_assert(kChannels == SCFReferenceOrbitals<W>::kChannels);

  template <class T>
  static NDArray<T, 2> DensityBlock(SCFStateView<T> state,
                                    std::size_t channel) {
    if constexpr (std::same_as<Constraint, GeneralSpinor> &&
                  std::same_as<Representation, SpatialAo>) {
      return SpinorBlock(state.Density(0), channel / 2, channel % 2);
    } else {
      return state.Density(channel);
    }
  }
  template <class T>
  static NDArray<const T, 2> DensityBlock(NDArray<const T, 3> density,
                                          std::size_t channel) {
    constexpr bool spin_stacked = std::same_as<Constraint, GeneralSpinor> &&
                                  std::same_as<Representation, SpatialAo>;
    const auto source = spin_stacked ? 0 : channel;
    const auto slab =
        density.SliceAxis(0, NDArraySlice::Range(source, source + 1));
    NDArray<const T, 2> matrix(density.Storage(),
                               {density.shape()[1], density.shape()[2]},
                               {density.strides()[1], density.strides()[2]},
                               slab.Origin(), density.IsConjugated());
    if constexpr (spin_stacked) {
      return SpinorBlock(matrix, channel / 2, channel % 2);
    } else {
      return matrix;
    }
  }
  template <LapackScalar T>
  static void FockInto(SCFStateView<T> state, NDArray<const T, 2> hcore,
                       std::span<const JKOutput<std::type_identity_t<T>>> jk,
                       std::span<std::type_identity_t<T>> effective) {
    std::array<NDArray<T, 2>, kChannels> outputs;
    for (std::size_t channel = 0; channel < kChannels; ++channel) {
      outputs[channel] = state.Fock(channel);
      CopyInto(hcore, outputs[channel]);
    }
    // JK may already combine several physical terms; closure is
    // reference-local.
    Closure::AccumulateInto(1., jk, std::span<const NDArray<T, 2>>(outputs));
    if (effective.data() != state.fock.data()) {
      std::ranges::copy(state.fock, effective.begin());
    }
  }
};

// RHF real spin-breaking chart: kappa_alpha=kappa, kappa_beta=-kappa.
// delta_density is the occupation-2 chart variation; the total physical
// density variation cancels. This is a Hessian response, not a trial Fock.
template <class JK>
JKReport SCFClosedShellSpinResponseInto(JK& jk, const AOFrame& frame,
                                        NDArray<const double, 2> delta_density,
                                        NDArray<double, 2> response) {
  const std::array input{
      DensityView<double>{frame, delta_density, DensitySymmetry::kGeneral}};
  const std::array output{JKOutput<double>{{}, response}};
  static_assert(SCFJKCapabilities<JK>::kResponseKind ==
                SCFResponseKind::kExactEnergyHessian);
  auto report = jk.Compute(input, output, false, true);
  CopyInto(response.AsConst(), response, -.5);
  return report;
}
// Borrows a prepared JK workspace for one synchronous response callback.
template <class JK>
class SCFClosedShellSpinResponseFor {
 public:
  static constexpr SCFResponseKind kResponseKind =
      SCFResponseKind::kExactEnergyHessian;
  SCFClosedShellSpinResponseFor(const AOFrame& frame, JK& jk)
      : frame_(frame), jk_(jk) {}
  void operator()(const AOFrame& actual, NDArray<const double, 3> density,
                  NDArray<double, 3> response) const {
    const auto n = frame_.dimension;
    const std::array shape{std::size_t{1}, n, n};
    ArrayRequire(actual == frame_, ArrayErrorCode::kLayout);
    ArrayRequire(std::ranges::equal(density.shape(), shape) &&
                     std::ranges::equal(response.shape(), shape),
                 ArrayErrorCode::kShape);
    ArrayRequire(response.IsContiguous(), ArrayErrorCode::kLayout);
    ArrayCheckOutput(response, density);
    SCFClosedShellSpinResponseInto(
        jk_, frame_,
        SCFReferenceBinding<RhfWaveFunction, SpatialAo>::DensityBlock(density,
                                                                      0),
        NDArray<double, 2>(
            response.Storage().subspan(response.Origin(), response.Size()),
            {n, n}));
  }
  void CoulombInto(NDArray<const double, 2> density,
                   NDArray<double, 2> output) const {
    const std::array input{
        DensityView<double>{frame_, density, DensitySymmetry::kGeneral}};
    const std::array result{JKOutput<double>{output, {}}};
    jk_.Compute(input, result, true, false);
  }

 private:
  AOFrame frame_;
  JK& jk_;
};
using SCFClosedShellSpinResponse =
    SCFClosedShellSpinResponseFor<JKWorkspace<double, double>>;

template <bool spin_stacked>
struct SCFRealToComplexOrbitals;
template <>
struct SCFRealToComplexOrbitals<false> : SCFIndependentOrbitals {
  using Scalar = std::complex<double>;
  explicit SCFRealToComplexOrbitals(const SCFResult<Scalar>& reference) {
    ArrayRequire(
        reference.Channels() == 1 &&
            reference.Frame().layout == AOFrameLayout::kNative &&
            reference.Frame().representation == AoRepresentation::kSpherical,
        ArrayErrorCode::kLayout);
    for (const auto& matrix :
         {reference.Coefficients(), reference.Density(), reference.Fock(),
          reference.Hcore(), reference.Overlap()}) {
      for (std::size_t i = 0; i < matrix.shape()[0]; ++i) {
        for (std::size_t j = 0; j < matrix.shape()[1]; ++j) {
          ArrayRequire(matrix.At({i, j}).imag() == 0, ArrayErrorCode::kLayout);
        }
      }
    }
    for (const auto occupation : reference.Occupations()) {
      ArrayRequire(occupation == 0 || occupation == 2, ArrayErrorCode::kLayout);
    }
  }
};

// Labels are proven by the exact spin support of interleaved columns.
struct SCFSpinMixingOrbitals : SCFIndependentOrbitals {
  using Scalar = std::complex<double>;
  explicit SCFSpinMixingOrbitals(const SCFResult<Scalar>& reference) {
    const auto n = reference.Frame().dimension;
    ArrayRequire(reference.Channels() == 1 && n % 2 == 0 &&
                     reference.Report().rank % 2 == 0 &&
                     reference.Frame().layout == AOFrameLayout::kSpinStacked,
                 ArrayErrorCode::kLayout);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        if (j < reference.Report().rank && i / (n / 2) != j % 2) {
          ArrayRequire(reference.Coefficients().At({i, j}) == Scalar{},
                       ArrayErrorCode::kLayout);
        }
        if (i / (n / 2) != j / (n / 2)) {
          ArrayRequire(reference.Density().At({i, j}) == Scalar{} &&
                           reference.Fock().At({i, j}) == Scalar{},
                       ArrayErrorCode::kLayout);
        }
      }
    }
  }
  static bool SOSCFPair(std::size_t, std::size_t p, std::size_t q) {
    return p % 2 != q % 2;
  }
};

template <>
struct SCFRealToComplexOrbitals<true> : SCFSpinMixingOrbitals {
  explicit SCFRealToComplexOrbitals(const SCFResult<Scalar>& reference)
      : SCFSpinMixingOrbitals(reference) {
    for (const auto& matrix :
         {reference.Coefficients(), reference.Density(), reference.Fock(),
          reference.Hcore(), reference.Overlap()}) {
      for (std::size_t i = 0; i < matrix.shape()[0]; ++i) {
        for (std::size_t j = 0; j < matrix.shape()[1]; ++j) {
          ArrayRequire(matrix.At({i, j}).imag() == 0, ArrayErrorCode::kLayout);
        }
      }
    }
  }
  static bool SOSCFPair(std::size_t, std::size_t p, std::size_t q) {
    return p % 2 == q % 2;
  }
};

// A local W x one-particle-space binding, reused by the ordinary driver.
// Physical models still supply their actual transformed/RKB frame and metric.
template <class W, class Space>
struct SCFSpaceBinding
    : SCFReferenceBinding<W, typename SpaceTraits<Space>::Representation> {
  static_assert(LocalSectorCompatible<W, Space>());
  using Scalar = typename SpaceTraits<Space>::Scalar;
  using Representation = typename SpaceTraits<Space>::Representation;
  using IntegralScalar =
      typename AoRepresentationTraits<Representation>::IntegralScalar;
  using Constraint = typename ReferenceTraits<W>::Constraint;
  static constexpr bool kSpinStacked =
      std::same_as<Constraint, GeneralSpinor> &&
      std::same_as<Representation, SpatialAo>;
  static AOFrame MakeFrame(MoleView molecule,
                           double small_component_scale = 1) {
    if constexpr (kSpinStacked) {
      return Space(MakeAOFrame(molecule, AoRepresentation::kSpherical,
                               AOFrameLayout::kSpinStacked))
          .Frame();
    } else {
      return Space::FromMolecule(
                 molecule,
                 AoRepresentationTraits<Representation>::kRepresentation,
                 small_component_scale)
          .Frame();
    }
  }
  static AOFrame IntegralFrame(MoleView molecule,
                               double small_component_scale = 1) {
    return Space::FromMolecule(
               molecule,
               AoRepresentationTraits<Representation>::kRepresentation,
               small_component_scale)
        .Frame();
  }
  static constexpr GtoSymmetry IntegralStorage() {
    return std::same_as<Representation, SpatialAo> ? GtoSymmetry::kS8
                                                   : GtoSymmetry::kS1;
  }
  template <class Build>
  static void OneBodyInto(Build&& build, const Mole& molecule,
                          NDArray<Scalar, 2> overlap, NDArray<Scalar, 2> hcore,
                          NDArray<Scalar, 2> scratch) {
    if constexpr (std::same_as<Scalar, IntegralScalar>) {
      std::forward<Build>(build)(overlap, hcore, scratch);
    } else {
      const auto n = overlap.shape()[0];
      ArrayRequire(overlap.shape()[1] == n && hcore.shape()[0] == n &&
                       hcore.shape()[1] == n && (!kSpinStacked || n % 2 == 0),
                   ArrayErrorCode::kShape);
      ArrayCheckOutput(overlap, hcore);
      ArrayCheckOutput(hcore, overlap);
      const auto m = n / (kSpinStacked ? 2 : 1), count = ArrayMultiply(m, m);
      auto values = GtoAllocate<IntegralScalar>(molecule.GetAllocator(),
                                                ArrayMultiply(3, count));
      const NDArray<IntegralScalar, 2> s(values.Span().first(count), {m, m}),
          h(values.Span().subspan(count, count), {m, m}),
          work(values.Span().subspan(2 * count), {m, m});
      std::forward<Build>(build)(s, h, work);
      if constexpr (kSpinStacked) {
        FillInto(overlap, Scalar{});
        FillInto(hcore, Scalar{});
        for (std::size_t spin = 0; spin < 2; ++spin) {
          CopyInto(s, SpinorBlock(overlap, spin, spin));
          CopyInto(h, SpinorBlock(hcore, spin, spin));
        }
      } else {
        CopyInto(s, overlap);
        CopyInto(h, hcore);
      }
    }
  }
};

// The caller validates source/target physics before owning a copied state.
// The destination Mole supplies the allocator, budget and retained result
// owner. Optional columns_into fills C/energies/occupations in the new state.
template <LapackScalar T, LapackScalar U, class ColumnsInto = std::nullptr_t>
  requires std::convertible_to<U, T>
SCFResult<T> SCFCopyReference(const Mole& molecule, const AOFrame& frame,
                              const BasisDigest& identity,
                              const SCFResult<U>& reference,
                              const ColumnsInto& columns_into = nullptr,
                              std::span<const std::uint64_t> definition = {}) {
  ArrayRequire(frame == reference.Frame(), ArrayErrorCode::kLayout);
  return SCFResult<T>(
      molecule, reference.Channels(), frame, identity,
      [&](const Mole&, auto overlap, auto hcore, auto state, auto words) {
        CopyInto(reference.Overlap(), overlap);
        CopyInto(reference.Hcore(), hcore);
        std::ranges::fill(state.occupations, 0.);
        std::ranges::fill(state.energies,
                          std::numeric_limits<double>::infinity());
        for (std::size_t h = 0; h < reference.Channels(); ++h) {
          CopyInto(reference.Density(h), state.Density(h));
          CopyInto(reference.Fock(h), state.Fock(h));
          if constexpr (std::same_as<ColumnsInto, std::nullptr_t>) {
            CopyInto(reference.Coefficients(h), state.Coefficients(h));
            std::ranges::copy(reference.Occupations(h),
                              state.occupations.data() + h * frame.dimension);
            std::ranges::copy(reference.Energies(h),
                              state.energies.data() + h * frame.dimension);
          }
        }
        auto report = reference.Report();
        if constexpr (!std::same_as<ColumnsInto, std::nullptr_t>) {
          if constexpr (std::is_invocable_v<ColumnsInto, decltype(state),
                                            SCFReport&, decltype(words),
                                            decltype(overlap.AsConst()),
                                            decltype(hcore.AsConst())>) {
            columns_into(state, report, words, overlap.AsConst(),
                         hcore.AsConst());
          } else if constexpr (std::is_invocable_v<ColumnsInto, decltype(state),
                                                   SCFReport&,
                                                   decltype(words)>) {
            columns_into(state, report, words);
          } else {
            columns_into(state, report);
          }
        }
        return report;
      },
      definition);
}

inline SCFResult<std::complex<double>> SCFStackSpinReference(
    const Mole& molecule, const AOFrame& frame, const BasisDigest& identity,
    const SCFResult<double>& reference) {
  using Scalar = std::complex<double>;
  const auto n = reference.Frame().dimension;
  const auto rank = reference.Report().rank;
  ArrayRequire(reference.Channels() == 2 && rank <= n &&
                   frame.dimension == ArrayMultiply(2, n) &&
                   frame.layout == AOFrameLayout::kSpinStacked,
               ArrayErrorCode::kShape);
  return SCFResult<Scalar>(
      molecule, 1, frame, identity,
      [&](const Mole&, auto overlap, auto hcore, auto state) {
        FillInto(overlap, Scalar{});
        FillInto(hcore, Scalar{});
        FillInto(state.Density(0), Scalar{});
        FillInto(state.Fock(0), Scalar{});
        FillInto(state.Coefficients(0), Scalar{});
        std::ranges::fill(state.occupations, 0.);
        std::ranges::fill(state.energies,
                          std::numeric_limits<double>::infinity());
        for (std::size_t spin = 0; spin < 2; ++spin) {
          CopyInto(reference.Overlap(), SpinorBlock(overlap, spin, spin));
          CopyInto(reference.Hcore(), SpinorBlock(hcore, spin, spin));
          CopyInto(reference.Density(spin),
                   SpinorBlock(state.Density(0), spin, spin));
          CopyInto(reference.Fock(spin),
                   SpinorBlock(state.Fock(0), spin, spin));
          // Interleave retained columns so removed metric directions stay last.
          for (std::size_t j = 0; j < rank; ++j) {
            const auto column = 2 * j + spin;
            state.occupations[column] = reference.Occupations(spin)[j];
            state.energies[column] = reference.Energies(spin)[j];
            for (std::size_t i = 0; i < n; ++i) {
              state.Coefficients(0).At({spin * n + i, column}) =
                  reference.Coefficients(spin).At({i, j});
            }
          }
        }
        auto report = reference.Report();
        report.rank = ArrayMultiply(2, rank);
        return report;
      });
}

// Solver geometry and initial-guess options are values, never a method handle.
// KR obtains its allocated paired physical policy through WithOrbitals instead.
template <class W, class Space>
class SCFPreparedReference : public SCFSpaceBinding<W, Space> {
  using Base = SCFSpaceBinding<W, Space>;
  using Constraint = typename ReferenceTraits<W>::Constraint;
  static_assert(!std::same_as<Constraint, KramersPaired>);
  static_assert(
      !std::same_as<typename Base::Representation, Rkb4C>,
      "RKB requires its physical metric and electronic-branch policy");
  using Initial = std::conditional_t<
      std::same_as<Constraint, CollinearUnrestricted>, std::tuple<double, bool>,
      std::conditional_t<Base::kSpinStacked, std::tuple<double>, std::tuple<>>>;

 public:
  using Scalar = typename Base::Scalar;
  using WaveFunctionType = W;
  using CoulombRepresentation = typename Base::Representation;
  explicit SCFPreparedReference(double initial_spin_mixing = 0,
                                bool supplied_density = false)
      : initial_(InitialState(initial_spin_mixing, supplied_density)) {}
  template <class Diagonalize>
  void UpdateOrbitals(SCFStateView<Scalar> state,
                      std::span<const SCFOccupation> filling, std::size_t rank,
                      bool initial, NDArray<Scalar, 2> scratch,
                      Diagonalize&& diagonalize) const {
    if constexpr (std::same_as<Constraint, CollinearUnrestricted>) {
      const bool mix =
          initial && std::get<0>(initial_) != 0 && !std::get<1>(initial_);
      if (mix) {
        ArrayRequire(state.channels == 2 && filling.size() == 2 &&
                         rank <= state.frame.dimension &&
                         filling[0].count == filling[1].count &&
                         filling[0].count <= rank && filling[0].first == 0 &&
                         filling[1].first == 0 && filling[0].weight == 1 &&
                         filling[1].weight == 1,
                     ArrayErrorCode::kLayout);
      }
      SCFIndependentOrbitals::UpdateOrbitals(
          state, filling, rank, initial, scratch,
          std::forward<Diagonalize>(diagonalize));
      if (!mix || filling[0].count == 0 || filling[0].count == rank) {
        return;
      }
      const auto occupied = filling[0].count - 1, unoccupied = filling[0].count;
      const double cosine = std::cos(std::get<0>(initial_)),
                   sine = std::sin(std::get<0>(initial_));
      for (std::size_t h = 0; h < 2; ++h) {
        const auto coefficients = state.Coefficients(h);
        const double signed_sine = h == 0 ? sine : -sine;
        for (std::size_t i = 0; i < state.frame.dimension; ++i) {
          const auto homo = coefficients.At({i, occupied}),
                     lumo = coefficients.At({i, unoccupied});
          coefficients.At({i, occupied}) = cosine * homo + signed_sine * lumo;
          coefficients.At({i, unoccupied}) =
              -signed_sine * homo + cosine * lumo;
        }
      }

    } else {
      Base::UpdateOrbitals(state, filling, rank, initial, scratch,
                           std::forward<Diagonalize>(diagonalize));
    }
  }
  void MixInitialGuess(SCFStateView<Scalar> state) const
    requires Base::kSpinStacked
  {
    ArrayRequire(state.channels == 1 && state.frame.dimension % 2 == 0 &&
                     state.frame.layout == AOFrameLayout::kSpinStacked &&
                     state.frame.representation == AoRepresentation::kSpherical,
                 ArrayErrorCode::kLayout);

    const auto half = state.frame.dimension / 2;
    auto density = state.Density(0);
    for (std::size_t i = 0; i < half; ++i) {
      const auto value = std::get<0>(initial_) * density.At({i, i});
      density.At({i, i + half}) = value;
      density.At({i + half, i}) = std::conj(value);
    }
  }

 private:
  static Initial InitialState(double mixing, bool supplied_density) {
    ArrayRequire(std::isfinite(mixing) && mixing >= 0,
                 ArrayErrorCode::kNumeric);
    if constexpr (std::same_as<Constraint, CollinearUnrestricted>) {
      ArrayRequire(mixing <= std::numbers::pi / 4, ArrayErrorCode::kNumeric);
      return {mixing, supplied_density};
    } else if constexpr (Base::kSpinStacked) {
      ArrayRequire(mixing <= 1, ArrayErrorCode::kNumeric);
      return {mixing};
    } else {
      ArrayRequire(mixing == 0, ArrayErrorCode::kLayout);
      return {};
    }
  }
  [[no_unique_address]] Initial initial_;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_REFERENCE_HPP
