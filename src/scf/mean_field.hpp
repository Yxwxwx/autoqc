#ifndef AUTOQC_SCF_MEAN_FIELD_HPP
#define AUTOQC_SCF_MEAN_FIELD_HPP

#include <algorithm>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <tuple>
#include <type_traits>

#include "hamiltonian.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/jk.hpp"
#include "spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

enum class SCFResponseKind : std::uint8_t {
  kCallerDefined,
  kExactEnergyHessian,
  kApproximateHessian,
  kFixedPointJacobian
};

// No callable/identity check alone proves the derivative of an energy.
template <class Response>
SCFResponseKind SCFResponseKindOf(const Response& response) {
  const auto kind = [&] {
    if constexpr (requires { response.ResponseKind(); }) {
      return response.ResponseKind();
    } else if constexpr (requires { Response::kResponseKind; }) {
      return Response::kResponseKind;
    } else {
      return SCFResponseKind::kCallerDefined;
    }
  }();
  ArrayRequire(kind <= SCFResponseKind::kFixedPointJacobian,
               ArrayErrorCode::kLayout);
  return kind;
}

struct AtomicPreparationReport {
  std::size_t atomic_calculations = 0, exact_fock_calls = 0;
  void Add(AtomicPreparationReport other) {
    *this = {ArraySizeAdd(atomic_calculations, other.atomic_calculations),
             ArraySizeAdd(exact_fock_calls, other.exact_fock_calls)};
  }
};

inline double NuclearRepulsion(MoleView molecule) {
  double energy = 0;
  for (std::size_t i = 0; i < molecule.centers.size(); ++i) {
    const auto& a = molecule.centers[i];
    for (std::size_t j = 0; j < i; ++j) {
      const auto& b = molecule.centers[j];
      if (!a.charge || !b.charge) {
        continue;
      }
      const double distance = std::hypot(a.position[0] - b.position[0],
                                         a.position[1] - b.position[1],
                                         a.position[2] - b.position[2]);
      ArrayRequire(std::isfinite(distance) && distance > 0,
                   ArrayErrorCode::kNumeric);
      energy += static_cast<double>(a.charge) * static_cast<double>(b.charge) /
                distance;
    }
  }
  ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
  return energy;
}

// Shared NR T+V preparation for the legacy policy and composed one-body terms.
// Scratch is caller-owned; beta=0/scale=1 keeps the direct T -> hcore path.
inline void NonrelativisticCoreInto(
    MoleView molecule, GtoRequest request, NDArray<double, 2> hcore,
    NDArray<double, 2> scratch, Allocator allocator, ExecutionContext& context,
    std::size_t limit, double scale = 1, double beta = 0) {
  ArrayRequire(std::isfinite(scale) && std::isfinite(beta),
               ArrayErrorCode::kNumeric);
  ArrayRequire(request.representation <= AoRepresentation::kSpherical &&
                   request.derivative_order == 0 && request.components == 1,
               ArrayErrorCode::kLayout);
  const auto n = molecule.layout.counts
                     .nao[static_cast<std::size_t>(request.representation)];
  for (auto output : {hcore, scratch}) {
    ArrayRequire(!output.IsDistributed() && output.shape()[0] == n &&
                     output.shape()[1] == n,
                 ArrayErrorCode::kShape);
    CheckJKMoleculeOutput(molecule, output);
  }
  ArrayCheckOutput(hcore, scratch);
  ArrayCheckOutput(scratch, hcore);
  request.op = GtoOperator::kKinetic;
  {
    const GtoPlan plan(request, molecule, GtoSymmetry::kS1, allocator, limit);
    if (scale == 1 && beta == 0) {
      plan.Into(molecule, hcore.AsDynamic(), allocator, context);
    } else {
      plan.Into(molecule, scratch.AsDynamic(), allocator, context);
      CopyInto(scratch.AsConst(), hcore, scale, beta);
    }
  }
  request.op = GtoOperator::kNuclear;
  const GtoPlan plan(request, molecule, GtoSymmetry::kS1, allocator, limit);
  plan.Into(molecule, scratch.AsDynamic(), allocator, context);
  CopyInto(scratch.AsConst(), hcore, scale, 1.);
}

// Unknown local combinations have no numerical fallback. Whole Hamiltonian
// and product-reference types are deliberately absent from this dispatch key.
template <class Term, class Closures, class Representations>
struct TermEvaluator {};

// Synchronous coefficient adapter; the original response must outlive use.
template <class Response>
struct ScaledCoulombResponse {
  const Response& response;
  double scale;
  SCFResponseKind ResponseKind() const {
    return SCFResponseKindOf(response);
  }
  decltype(auto) Identity() const
    requires requires { response.Identity(); }
  {
    return response.Identity();
  }
  template <class Frame, class D, class F>
  void operator()(const Frame& frame, D density, F output) const {
    response(frame, density, output);
    using T = typename F::ValueType;
    if (scale != 1) {
      CopyInto(output.AsConst(), output, T{scale});
    }
  }
  template <class D, class F>
    requires requires(const Response& r, D d, F f) { r.CoulombInto(d, f); }
  void CoulombInto(D density, F output) const {
    response.CoulombInto(density, output);
    using T = typename F::ValueType;
    if (scale != 1) {
      CopyInto(output.AsConst(), output, T{scale});
    }
  }
};

template <class C, class Representation>
struct DeterminantJKClosure {};

template <class C, class Representation>
  requires ReferenceTraits<
               WaveFunction<ElectronSpecies, SlaterDeterminant, C>>::kValid &&
           ((std::same_as<Representation, SpatialAo> &&
             (std::same_as<C, ClosedShell> ||
              std::same_as<C, CollinearUnrestricted> ||
              std::same_as<C, HighSpinRohf> ||
              std::same_as<C, SpinPolarized>)) ||
            ((std::same_as<Representation, Spinor2C> ||
              std::same_as<Representation, Rkb4C>) &&
             (std::same_as<C, GeneralSpinor> ||
              std::same_as<C, KramersPaired>)))
struct DeterminantJKClosure<C, Representation> {
  static constexpr std::size_t kChannels =
      std::same_as<C, CollinearUnrestricted> || std::same_as<C, HighSpinRohf>
          ? 2
          : 1;
  static constexpr std::size_t kJKChannels = kChannels;
  // J/K already correspond to physical channel densities. RHF uses occupation
  // two; native spinors and spin-polarized matter use occupation one.
  template <LapackScalar T>
  static void AccumulateInto(double scale, std::span<const JKOutput<T>> jk,
                             std::span<const NDArray<T, 2>> output) {
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    ArrayRequire(jk.size() == kChannels && output.size() == kChannels,
                 ArrayErrorCode::kShape);
    for (const auto& target : output) {
      ArrayRequire(!target.IsDistributed(), ArrayErrorCode::kLayout);
      ArrayRequire(target.shape()[0] == target.shape()[1],
                   ArrayErrorCode::kShape);
      ArrayCheckScratch(jk, target);
      ArrayCheckScratch(output, target);
      ArrayCheckScratch(std::span(&scale, 1), target);
      for (const auto& source : jk) {
        for (auto matrix : {source.j, source.k}) {
          ArrayRequire(!matrix.IsDistributed() &&
                           std::ranges::equal(target.shape(), matrix.shape()),
                       ArrayErrorCode::kShape);
          ArrayCheckOutput(target, matrix);
        }
      }
    }
    for (std::size_t a = 0; a < output.size(); ++a) {
      for (std::size_t b = 0; b < a; ++b) {
        ArrayCheckOutput(output[a], output[b]);
      }
    }
    for (std::size_t channel = 0; channel < kChannels; ++channel) {
      for (const auto& source : jk) {
        CopyInto(source.j, output[channel], T{scale}, T{1});
      }
      constexpr double exchange = std::same_as<C, ClosedShell> ? -.5 : -1.;
      CopyInto(jk[channel].k, output[channel], T{exchange * scale}, T{1});
    }
  }
};

// Spatial scalar integrals with coefficients in [alpha AO, beta AO] order.
// Four J/K inputs follow aa,ab,ba,bb density blocks; only diagonal J enters
// the charge density. Off-diagonal exchange preserves arbitrary spin coherence.
template <>
struct DeterminantJKClosure<GeneralSpinor, SpatialAo> {
  static constexpr std::size_t kChannels = 1;
  static constexpr std::size_t kJKChannels = 4;
  template <LapackScalar T>
  static void AccumulateInto(double scale, std::span<const JKOutput<T>> jk,
                             std::span<const NDArray<T, 2>> output) {
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    ArrayRequire(jk.size() == 4 && output.size() == 1, ArrayErrorCode::kShape);
    const auto target = output[0];
    ArrayRequire(!target.IsDistributed() &&
                     target.shape()[0] == target.shape()[1] &&
                     target.shape()[0] % 2 == 0,
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(target);
    ArrayCheckScratch(jk, target);
    ArrayCheckScratch(output, target);
    const auto n = target.shape()[0] / 2;
    const auto check = [&](auto source) {
      ArrayRequire(!source.IsDistributed() && source.shape()[0] == n &&
                       source.shape()[1] == n,
                   ArrayErrorCode::kShape);
      ArrayCheckOutput(target, source);
    };
    check(jk[0].j);
    check(jk[3].j);
    for (const auto& source : jk) {
      check(source.k);
    }
    for (std::size_t a = 0; a < 2; ++a) {
      for (std::size_t b = 0; b < 2; ++b) {
        const auto block = SpinorBlock(target, a, b);
        if (a == b) {
          CopyInto(jk[0].j, block, T{scale}, T{1});
          CopyInto(jk[3].j, block, T{scale}, T{1});
        }
        CopyInto(jk[2 * a + b].k, block, T{-scale}, T{1});
      }
    }
  }
};

// A physical term applies its coefficient once, then selects the local Wick
// closure. Already assembled DC/DCG/DCB J/K use the closure directly: treating
// those sums as a new Coulomb term would lose their operator provenance.
template <MatterSpecies S, class C, class Representation>
  requires ReferenceTraits<WaveFunction<S, SlaterDeterminant, C>>::kValid &&
           requires { DeterminantJKClosure<C, Representation>::kChannels; }
struct TermEvaluator<SameSpeciesCoulomb<S>, std::tuple<DeterminantClosure<C>>,
                     std::tuple<Representation>> {
  using Closure = DeterminantJKClosure<C, Representation>;
  static constexpr auto kChannels = Closure::kChannels;
  static constexpr auto kJKChannels = Closure::kJKChannels;
  template <LapackScalar T>
  static void AccumulateInto(const SameSpeciesCoulomb<S>& term,
                             std::span<const JKOutput<T>> jk,
                             std::span<const NDArray<T, 2>> output) {
    for (const auto& target : output) {
      ArrayCheckScratch(std::span(&term, 1), target);
    }
    Closure::AccumulateInto(term.scale, jk, output);
  }
};

// std::cref explicitly borrows a prepared provider without cloning its buffers.
template <class S, class Model>
struct TermTraits<OneBody<S, std::reference_wrapper<Model>>>
    : TermTraits<OneBody<S, std::remove_cv_t<Model>>> {};
template <class Model>
using CompositionProvider = std::remove_cvref_t<std::unwrap_reference_t<Model>>;

template <class C>
  requires ReferenceTraits<
      WaveFunction<ElectronSpecies, SlaterDeterminant, C>>::kValid
struct TermEvaluator<OneBody<ElectronSpecies, NonrelativisticModel>,
                     std::tuple<DeterminantClosure<C>>, std::tuple<SpatialAo>> {
  using Term = OneBody<ElectronSpecies, NonrelativisticModel>;
  static void Validate(const Term& term, MoleView, NDArray<double, 2> s,
                       NDArray<double, 2> h, NDArray<double, 2> scratch) {
    ArrayRequire(std::isfinite(term.scale), ArrayErrorCode::kNumeric);
    ArrayCheckScratch(std::span(&term, 1), s, h, scratch);
  }
  static void AppendIdentity(const Term& term, BasisHash& hash) {
    ArrayRequire(std::isfinite(term.scale), ArrayErrorCode::kNumeric);
    hash.Text("nonrelativistic-one-body-v1");
    hash.Word(std::bit_cast<std::uint64_t>(term.scale));
  }
  static void AccumulateCoreInto(const Term& term, MoleView molecule,
                                 GtoRequest request, NDArray<const double, 2>,
                                 NDArray<double, 2> output,
                                 NDArray<double, 2> scratch,
                                 Allocator allocator, ExecutionContext& context,
                                 std::size_t limit) {
    NonrelativisticCoreInto(molecule, request, output, scratch, allocator,
                            context, limit, term.scale, 1.);
  }
};

template <class R>
using CompositionCoreScalar =
    typename AoRepresentationTraits<R>::IntegralScalar;
template <class T>
concept CompositionPreparationResult =
    std::same_as<T, void> || std::same_as<T, AtomicPreparationReport>;

// A registered one-body provider supplies its own physical metric. Reusing
// Into preserves its decoupling, resource admission and atomic preparation.
template <class Model, class C, class R>
  requires ReferenceTraits<
               WaveFunction<ElectronSpecies, SlaterDeterminant, C>>::kValid &&
           requires {
             typename TermTraits<
                 OneBody<ElectronSpecies, Model>>::Representation;
           } &&
           std::same_as<typename TermTraits<
                            OneBody<ElectronSpecies, Model>>::Representation,
                        R> &&
           requires(const CompositionProvider<Model>& model, MoleView mol,
                    GtoRequest request,
                    NDArray<CompositionCoreScalar<R>, 2> out,
                    Allocator allocator, ExecutionContext& context,
                    std::size_t limit) {
             { model.Identity(BasisDigest{}) } -> std::same_as<BasisDigest>;
             {
               model.Into(mol, request, out, out, out, allocator, context,
                          limit)
             } -> CompositionPreparationResult;
             requires(
                 !requires { model.MakeFrame(mol); } ||
                 requires {
                   { model.MakeFrame(mol) } -> std::same_as<AOFrame>;
                 });
             requires(
                 !requires { model.EnergyOffset(); } ||
                 requires {
                   { model.EnergyOffset() } -> std::convertible_to<double>;
                 });
           }
struct TermEvaluator<OneBody<ElectronSpecies, Model>,
                     std::tuple<DeterminantClosure<C>>, std::tuple<R>> {
  using Term = OneBody<ElectronSpecies, Model>;
  using Scalar = CompositionCoreScalar<R>;
  using Provider = CompositionProvider<Model>;
  static const Provider& ProviderOf(const Term& term) {
    return term.model;
  }
  static AOFrame MakeFrame(const Term& term, MoleView mol)
    requires requires(const Provider& provider) {
      { provider.MakeFrame(mol) } -> std::same_as<AOFrame>;
    }
  {
    return ProviderOf(term).MakeFrame(mol);
  }
  static double EnergyOffset(const Term& term)
    requires requires(const Provider& provider) {
      { provider.EnergyOffset() } -> std::convertible_to<double>;
    }
  {
    // The MMF snapshot and its reconstruction constant are one fixed model.
    ArrayRequire(term.scale == 1., ArrayErrorCode::kLayout);
    const auto offset = static_cast<double>(ProviderOf(term).EnergyOffset());
    ArrayRequire(std::isfinite(offset), ArrayErrorCode::kNumeric);
    return offset;
  }
  static void Validate(const Term& term, MoleView mol, NDArray<Scalar, 2> s,
                       NDArray<Scalar, 2> h, NDArray<Scalar, 2> scratch) {
    ArrayRequire(std::isfinite(term.scale), ArrayErrorCode::kNumeric);
    ArrayCheckScratch(std::span(&term, 1), s, h, scratch);
    if constexpr (requires { MakeFrame(term, mol); }) {
      constexpr auto representation = std::same_as<R, SpatialAo>
                                          ? AoRepresentation::kSpherical
                                          : AoRepresentation::kSpinor;
      ArrayRequire(MakeFrame(term, mol) == MakeAOFrame(mol, representation),
                   ArrayErrorCode::kLayout);
    }
    if constexpr (requires { EnergyOffset(term); }) {
      (void)EnergyOffset(term);
    }
  }
  static void AppendIdentity(const Term& term, BasisHash& hash) {
    ArrayRequire(std::isfinite(term.scale), ArrayErrorCode::kNumeric);
    hash.Text("provider-one-body-v1");
    hash.Word(std::bit_cast<std::uint64_t>(term.scale));
    if constexpr (requires { EnergyOffset(term); }) {
      (void)EnergyOffset(term);
    }
    for (const auto byte : ProviderOf(term).Identity(BasisDigest{})) {
      hash.Byte(byte);
    }
  }
  static AtomicPreparationReport PrepareCoreInto(
      const Term& term, MoleView molecule, GtoRequest request,
      NDArray<Scalar, 2> overlap, NDArray<Scalar, 2> output,
      NDArray<Scalar, 2> scratch, Allocator allocator,
      ExecutionContext& context, std::size_t limit) {
    AtomicPreparationReport report;
    const auto prepare = [&] {
      return ProviderOf(term).Into(molecule, request, overlap, output, scratch,
                                   allocator, context, limit);
    };
    if constexpr (std::is_void_v<decltype(prepare())>) {
      prepare();
    } else {
      report.Add(prepare());
    }
    if (term.scale != 1) {
      CopyInto(output.AsConst(), output, Scalar{term.scale});
    }
    return report;
  }
};

template <class Term, class W, class R = SpatialAo>
using CompositionCoreEvaluator =
    TermEvaluator<Term, std::tuple<typename ReferenceTraits<W>::Closure>,
                  std::tuple<R>>;
template <class Term, class W>
using SpatialCoreEvaluator = CompositionCoreEvaluator<Term, W>;

template <class Term, class W, class R>
concept PreparesCompositionCore =
    requires(const Term& term, MoleView mol, GtoRequest request,
             NDArray<CompositionCoreScalar<R>, 2> out, Allocator allocator,
             ExecutionContext& context, std::size_t limit) {
      {
        CompositionCoreEvaluator<Term, W, R>::PrepareCoreInto(
            term, mol, request, out, out, out, allocator, context, limit)
      } -> std::same_as<AtomicPreparationReport>;
    };

template <class Term, class W, class R = SpatialAo>
consteval bool ElectronicCompositionTerm() {
  if constexpr (!requires {
                  requires TermTraits<Term>::kValid;
                  requires(std::same_as<typename TermTraits<Term>::Species,
                                        std::tuple<>> ||
                           std::same_as<typename TermTraits<Term>::Species,
                                        std::tuple<ElectronSpecies>>);
                }) {
    return false;
  } else if constexpr (std::same_as<Term,
                                    SameSpeciesCoulomb<ElectronSpecies>> ||
                       std::same_as<Term, ScalarEnergy> ||
                       std::same_as<Term, ClampedNucleiEnergy>) {
    return true;
  } else {
    using T = CompositionCoreScalar<R>;
    return requires(const Term& term, MoleView mol, BasisHash& hash,
                    NDArray<T, 2> out) {
      {
        CompositionCoreEvaluator<Term, W, R>::Validate(term, mol, out, out, out)
      } -> std::same_as<void>;
      {
        CompositionCoreEvaluator<Term, W, R>::AppendIdentity(term, hash)
      } -> std::same_as<void>;
    } && (PreparesCompositionCore<Term, W, R> ||
          requires(const Term& term, MoleView mol, GtoRequest request,
                   NDArray<const T, 2> s, NDArray<T, 2> out,
                   Allocator allocator, ExecutionContext& context,
                   std::size_t limit) {
            {
              CompositionCoreEvaluator<Term, W, R>::AccumulateCoreInto(
                  term, mol, request, s, out, out, allocator, context, limit)
            } -> std::same_as<void>;
          });
  }
}

template <class W, class R, class... Terms>
consteval bool CompositionMetricCompatible(
    std::type_identity<Hamiltonian<Terms...>>) {
  constexpr auto providers =
      (std::size_t{0} + ... +
       std::size_t{PreparesCompositionCore<Terms, W, R>});
  // Different decouplings define different metrics. Additional fixed
  // potentials may accumulate, but a second metric provider cannot.
  return providers <= 1 && (!std::same_as<R, Spinor2C> || providers == 1) &&
         (providers == 0 ||
          !(std::same_as<Terms,
                         OneBody<ElectronSpecies, NonrelativisticModel>> ||
            ...));
}

template <class W, class R, class... Terms>
consteval bool CompositionHasEnergyOffset(
    std::type_identity<Hamiltonian<Terms...>>) {
  return (requires(const Terms& term) {
    {
      CompositionCoreEvaluator<Terms, W, R>::EnergyOffset(term)
    } -> std::same_as<double>;
  } || ...);
}

// Borrows the complete operator. Native driver preparation builds the actual
// metric, hcore, occupations and JK workspace; this policy is not a ready
// token.
template <class H, class W, class R = SpatialAo>
class ComposedElectronicHamiltonian {
  static_assert(CompositionMetricCompatible<W, R>(std::type_identity<H>{}));

 public:
  using Scalar = CompositionCoreScalar<R>;
  using Representation = R;
  using HamiltonianType = H;
  using WaveFunctionType = W;
  explicit ComposedElectronicHamiltonian(const H& hamiltonian)
      : h_(hamiltonian) {}
  ComposedElectronicHamiltonian(const H&&) = delete;
  template <class Consume>
  void VisitSymmetrySources(Consume&& consume) const {
    h_.Visit([&](const auto& term) {
      using T = std::remove_cvref_t<decltype(term)>;
      if constexpr (requires {
                      CompositionCoreEvaluator<T, W, R>::ProviderOf(term)
                          .VisitSymmetrySources(consume);
                    }) {
        CompositionCoreEvaluator<T, W, R>::ProviderOf(term)
            .VisitSymmetrySources(consume);
      }
    });
  }
  AOFrame MakeFrame(MoleView molecule) const
    requires std::same_as<R, Spinor2C>
  {
    const auto expected =
        AoSpace<ElectronSpecies, R, Scalar>::FromMolecule(molecule).Frame();
    h_.Visit([&](const auto& term) {
      using T = std::remove_cvref_t<decltype(term)>;
      if constexpr (requires {
                      CompositionCoreEvaluator<T, W, R>::MakeFrame(term,
                                                                   molecule);
                    }) {
        ArrayRequire(CompositionCoreEvaluator<T, W, R>::MakeFrame(
                         term, molecule) == expected,
                     ArrayErrorCode::kLayout);
      }
    });
    return expected;
  }
  double EnergyOffset() const
    requires(CompositionHasEnergyOffset<W, R>(std::type_identity<H>{}))
  {
    ArrayRequire(CoulombScale() == 1., ArrayErrorCode::kLayout);
    double offset = 0;
    h_.Visit([&](const auto& term) {
      using T = std::remove_cvref_t<decltype(term)>;
      if constexpr (requires {
                      CompositionCoreEvaluator<T, W, R>::EnergyOffset(term);
                    }) {
        offset += CompositionCoreEvaluator<T, W, R>::EnergyOffset(term);
      }
    });
    ArrayRequire(std::isfinite(offset), ArrayErrorCode::kNumeric);
    return offset;
  }
  // Existing MP export constructs the standard frozen operator. Extra terms
  // must be handled by a future general export, never silently discarded.
  template <class Provider>
  void RequireReferenceModel(const Provider& provider) const {
    bool found = false, compatible = true;
    std::size_t clamped = 0;
    h_.Visit([&](const auto& term) {
      using T = std::remove_cvref_t<decltype(term)>;
      using Evaluation = CompositionCoreEvaluator<T, W, R>;
      if constexpr (PreparesCompositionCore<T, W, R>) {
        if constexpr (requires { Evaluation::ProviderOf(term); }) {
          if constexpr (std::same_as<
                            std::remove_cvref_t<decltype(Evaluation::ProviderOf(
                                term))>,
                            std::remove_cvref_t<Provider>>) {
            found = term.scale == 1. &&
                    Evaluation::ProviderOf(term).Identity(BasisDigest{}) ==
                        provider.Identity(BasisDigest{});
          } else {
            compatible = false;
          }
        } else {
          compatible = false;
        }
      } else if constexpr (std::same_as<T, ClampedNucleiEnergy>) {
        ++clamped;
      } else if constexpr (std::same_as<T, ScalarEnergy>) {
        compatible &= term.value == 0.;
      } else if constexpr (!std::same_as<T,
                                         SameSpeciesCoulomb<ElectronSpecies>>) {
        compatible = false;
      }
    });
    ArrayRequire(found && compatible && clamped == 1 && CoulombScale() == 1.,
                 ArrayErrorCode::kLayout);
  }
  double CoulombScale() const {
    double scale = 0;
    h_.Visit([&](const auto& term) {
      if constexpr (std::same_as<std::remove_cvref_t<decltype(term)>,
                                 SameSpeciesCoulomb<ElectronSpecies>>) {
        scale += term.scale;
      }
    });
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    return scale;
  }
  double ClassicalEnergy(MoleView molecule) const {
    double energy = 0;
    h_.Visit([&](const auto& term) {
      using Term = std::remove_cvref_t<decltype(term)>;
      if constexpr (std::same_as<Term, ScalarEnergy>) {
        energy += term.value;
      } else if constexpr (std::same_as<Term, ClampedNucleiEnergy>) {
        energy += NuclearRepulsion(molecule);
      }
    });
    ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
    return energy;
  }
  BasisDigest Identity(const BasisDigest& method) const {
    BasisHash hash;
    hash.Text("autoqc-electronic-composition-v1");
    for (auto byte : method) {
      hash.Byte(byte);
    }
    h_.Visit([&](const auto& term) {
      using Term = std::remove_cvref_t<decltype(term)>;
      if constexpr (std::same_as<Term, SameSpeciesCoulomb<ElectronSpecies>>) {
        ArrayRequire(std::isfinite(term.scale), ArrayErrorCode::kNumeric);
        hash.Text("same-electron-coulomb");
        hash.Word(std::bit_cast<std::uint64_t>(term.scale));
      } else if constexpr (std::same_as<Term, ScalarEnergy>) {
        ArrayRequire(std::isfinite(term.value), ArrayErrorCode::kNumeric);
        hash.Text("scalar");
        hash.Word(std::bit_cast<std::uint64_t>(term.value));
      } else if constexpr (std::same_as<Term, ClampedNucleiEnergy>) {
        hash.Text("clamped-nuclear-repulsion");
      } else {
        CompositionCoreEvaluator<Term, W, R>::AppendIdentity(term, hash);
      }
    });
    return hash.Finish();
  }
  AtomicPreparationReport Into(MoleView molecule, GtoRequest request,
                               NDArray<Scalar, 2> overlap,
                               NDArray<Scalar, 2> hcore,
                               NDArray<Scalar, 2> scratch, Allocator allocator,
                               ExecutionContext& context,
                               std::size_t limit) const {
    if constexpr (std::same_as<R, SpatialAo>) {
      ArrayRequire(request.representation <= AoRepresentation::kSpherical,
                   ArrayErrorCode::kLayout);
    } else {
      ArrayRequire(request.representation == AoRepresentation::kSpinor,
                   ArrayErrorCode::kLayout);
    }
    const auto frame = AoSpace<ElectronSpecies, R, Scalar>::FromMolecule(
                           molecule, request.representation)
                           .Frame();
    for (auto view : {overlap, hcore, scratch}) {
      ArrayRequire(!view.IsDistributed() &&
                       view.shape()[0] == frame.dimension &&
                       view.shape()[1] == frame.dimension,
                   ArrayErrorCode::kShape);
      CheckJKMoleculeOutput(molecule, view);
    }
    ArrayCheckOutput(overlap, hcore, scratch);
    ArrayCheckOutput(hcore, scratch);
    ArrayCheckScratch(std::span(&h_, 1), overlap, hcore, scratch);
    h_.Visit([&](const auto& term) {
      using Term = std::remove_cvref_t<decltype(term)>;
      if constexpr (!std::same_as<Term, SameSpeciesCoulomb<ElectronSpecies>> &&
                    !std::same_as<Term, ScalarEnergy> &&
                    !std::same_as<Term, ClampedNucleiEnergy>) {
        CompositionCoreEvaluator<Term, W, R>::Validate(term, molecule, overlap,
                                                       hcore, scratch);
      }
    });
    (void)CoulombScale();
    if constexpr (requires { EnergyOffset(); }) {
      (void)EnergyOffset();
    }
    (void)ClassicalEnergy(molecule);
    bool prepared = false;
    AtomicPreparationReport report;
    h_.Visit([&](const auto& term) {
      using Term = std::remove_cvref_t<decltype(term)>;
      if constexpr (PreparesCompositionCore<Term, W, R>) {
        report.Add(CompositionCoreEvaluator<Term, W, R>::PrepareCoreInto(
            term, molecule, request, overlap, hcore, scratch, allocator,
            context, limit));
        prepared = true;
      }
    });
    if (!prepared) {
      request.op = GtoOperator::kOverlap;
      const GtoPlan plan(request, molecule, GtoSymmetry::kS1, allocator, limit);
      plan.Into(molecule, overlap.AsDynamic(), allocator, context);
      FillInto(hcore, Scalar{});
    }
    h_.Visit([&](const auto& term) {
      using Term = std::remove_cvref_t<decltype(term)>;
      if constexpr (!std::same_as<Term, SameSpeciesCoulomb<ElectronSpecies>> &&
                    !std::same_as<Term, ScalarEnergy> &&
                    !std::same_as<Term, ClampedNucleiEnergy> &&
                    !PreparesCompositionCore<Term, W, R>) {
        CompositionCoreEvaluator<Term, W, R>::AccumulateCoreInto(
            term, molecule, request, overlap.AsConst(), hcore, scratch,
            allocator, context, limit);
      }
    });
    return report;
  }

 private:
  const H& h_;
};

// Fixed default scientific operator; legacy entry points lower to this binding.
// Its identity stays the existing NR identity so restart/reference users do not
// acquire a different operator merely by taking the canonical execution path.
using NonrelativisticElectronicHamiltonian =
    Hamiltonian<OneBody<ElectronSpecies, NonrelativisticModel>,
                SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy>;

template <class W>
class DefaultElectronicModel final
    : public ComposedElectronicHamiltonian<NonrelativisticElectronicHamiltonian,
                                           W> {
  static_assert(
      std::same_as<typename ReferenceTraits<W>::Species, ElectronSpecies>);
  using Base =
      ComposedElectronicHamiltonian<NonrelativisticElectronicHamiltonian, W>;

 public:
  DefaultElectronicModel() : Base(kHamiltonian) {}
  BasisDigest Identity(const BasisDigest& method) const {
    return method;
  }

 private:
  static constexpr NonrelativisticElectronicHamiltonian kHamiltonian{};
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_MEAN_FIELD_HPP
