#ifndef AUTOQC_SCF_DIRAC_COMPOSITION_HPP
#define AUTOQC_SCF_DIRAC_COMPOSITION_HPP

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <type_traits>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/composition.hpp"
#include "scf/dirac.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

template <class T>
struct DiracCoreInfo {
  static constexpr bool kValid = false;
};
template <DiracModelOptions options>
struct DiracCoreInfo<OneBody<ElectronSpecies, DiracModel<options>>> {
  static constexpr bool kValid = true;
  static constexpr auto kOptions = options;
};
template <class T>
struct DiracCoulombInfo {
  static constexpr bool kValid = false, kOmitSSSS = false;
};
template <CoulombApproximation approximation>
  requires(approximation == CoulombApproximation::kFull ||
           approximation == CoulombApproximation::kOmitSSSS)
struct DiracCoulombInfo<SameSpeciesCoulomb<ElectronSpecies, approximation>> {
  static constexpr bool kValid = true;
  static constexpr bool kOmitSSSS =
      approximation == CoulombApproximation::kOmitSSSS;
};

template <class H>
struct DiracCompositionConfiguration {
  static constexpr bool kValid = false;
};
template <class... Terms>
struct DiracCompositionConfiguration<Hamiltonian<Terms...>> {
  static constexpr auto kCoreCount =
      (std::size_t{0} + ... + std::size_t{DiracCoreInfo<Terms>::kValid});
  static constexpr bool kGaunt = (std::same_as<Terms, GauntInteraction> || ...);
  static constexpr bool kBreit = (std::same_as<Terms, BreitInteraction> || ...);
  static constexpr bool kOmit = (DiracCoulombInfo<Terms>::kOmitSSSS || ...);
  static constexpr bool kFull = ((DiracCoulombInfo<Terms>::kValid &&
                                  !DiracCoulombInfo<Terms>::kOmitSSSS) ||
                                 ...);
  static constexpr bool kValid =
      kCoreCount == 1 && !(kGaunt && kBreit) && !(kFull && kOmit) &&
      ((DiracCoreInfo<Terms>::kValid || DiracCoulombInfo<Terms>::kValid ||
        std::same_as<Terms, GauntInteraction> ||
        std::same_as<Terms, BreitInteraction> ||
        std::same_as<Terms, ScalarEnergy> ||
        std::same_as<Terms, ClampedNucleiEnergy>) &&
       ...);
  static constexpr auto kOptions = [] {
    DiracOptions result;
    const auto set_core = [&]<class T>() {
      if constexpr (DiracCoreInfo<T>::kValid) {
        result.light_speed = DiracCoreInfo<T>::kOptions.light_speed;
      }
    };
    (set_core.template operator()<Terms>(), ...);
    result.interaction = kGaunt   ? DiracInteraction::kGaunt
                         : kBreit ? DiracInteraction::kBreit
                                  : DiracInteraction::kCoulomb;
    result.with_ssss = !kOmit;
    return result;
  }();
};

template <DiracModelOptions options, class C>
  requires ReferenceTraits<
      WaveFunction<ElectronSpecies, SlaterDeterminant, C>>::kValid
struct TermEvaluator<OneBody<ElectronSpecies, DiracModel<options>>,
                     std::tuple<DeterminantClosure<C>>, std::tuple<Rkb4C>> {
  using Term = OneBody<ElectronSpecies, DiracModel<options>>;
  using Scalar = std::complex<double>;
  static void PrepareCoreInto(const Term& term, MoleView mol,
                              GtoRequest request, NDArray<Scalar, 2> overlap,
                              NDArray<Scalar, 2> hcore, Allocator allocator,
                              ExecutionContext& context, std::size_t limit) {
    ArrayRequire(std::isfinite(term.scale), ArrayErrorCode::kNumeric);
    ArrayCheckScratch(std::span(&term, 1), overlap, hcore);
    RkbOneBodyInto(mol, request,
                   DiracOptions{.light_speed = options.light_speed}, overlap,
                   hcore, allocator, context, limit);
    if (term.scale != 1) {
      CopyInto(hcore.AsConst(), hcore, Scalar{term.scale});
    }
  }
};

// Operator metadata is frozen by the term types. Runtime coefficients enter
// the original RKB kernel table once during preparation, never per ERI.
template <class H, class W>
class ComposedDiracHamiltonian {
  using Configuration = DiracCompositionConfiguration<H>;
  static_assert(Configuration::kValid);

 public:
  using Representation = Rkb4C;
  static constexpr auto kDiracOptions = Configuration::kOptions;
  static_assert(RkbHamiltonian<kDiracOptions>::kTerms.count > 0);
  using Scalar = std::complex<double>;
  explicit ComposedDiracHamiltonian(const H& h) : h_(h) {}
  ComposedDiracHamiltonian(const H&&) = delete;
  AOFrame MakeFrame(MoleView mol) const {
    return AoSpace<ElectronSpecies, Rkb4C, Scalar>::FromMolecule(
               mol, AoRepresentation::kSpinor, kDiracOptions.SmallScale())
        .Frame();
  }
  RkbSCFOrbitals Orbitals() const {
    return {};
  }
  std::array<double, 2> CouplingCoefficients() const {
    std::array<double, 2> coefficients{};
    h_.Visit([&](const auto& term) {
      using T = std::remove_cvref_t<decltype(term)>;
      if constexpr (DiracCoulombInfo<T>::kValid) {
        coefficients[0] += term.scale;
      } else if constexpr (std::same_as<T, GauntInteraction> ||
                           std::same_as<T, BreitInteraction>) {
        coefficients[1] += term.scale;
      }
    });
    for (const auto value : coefficients) {
      ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
    }
    return coefficients;
  }
  double ClassicalEnergy(MoleView mol) const {
    double energy = 0;
    h_.Visit([&](const auto& term) {
      using T = std::remove_cvref_t<decltype(term)>;
      if constexpr (std::same_as<T, ScalarEnergy>) {
        energy += term.value;
      } else if constexpr (std::same_as<T, ClampedNucleiEnergy>) {
        energy += NuclearRepulsion(mol);
      }
    });
    ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
    return energy;
  }
  BasisDigest Identity(const BasisDigest& method) const {
    BasisHash hash;
    hash.Text("autoqc-dirac-term-composition-v1");
    for (const auto byte : DiracHamiltonianIdentity(kDiracOptions, method)) {
      hash.Byte(byte);
    }
    h_.Visit([&](const auto& term) {
      using T = std::remove_cvref_t<decltype(term)>;
      if constexpr (std::same_as<T, ClampedNucleiEnergy>) {
        hash.Text("clamped-nuclear-repulsion");
      } else if constexpr (std::same_as<T, ScalarEnergy>) {
        ArrayRequire(std::isfinite(term.value), ArrayErrorCode::kNumeric);
        hash.Text("scalar");
        hash.Word(std::bit_cast<std::uint64_t>(term.value));
      } else {
        ArrayRequire(std::isfinite(term.scale), ArrayErrorCode::kNumeric);
        if constexpr (DiracCoreInfo<T>::kValid) {
          hash.Text("dirac-core");
        } else if constexpr (DiracCoulombInfo<T>::kValid) {
          hash.Text("coulomb");
        } else if constexpr (std::same_as<T, GauntInteraction>) {
          hash.Text("gaunt");
        } else {
          hash.Text("breit");
        }
        hash.Word(std::bit_cast<std::uint64_t>(term.scale));
      }
    });
    return hash.Finish();
  }
  AtomicPreparationReport Into(MoleView mol, GtoRequest request,
                               NDArray<Scalar, 2> overlap,
                               NDArray<Scalar, 2> hcore,
                               NDArray<Scalar, 2> scratch, Allocator allocator,
                               ExecutionContext& context,
                               std::size_t limit) const {
    const auto frame = MakeFrame(mol);
    for (auto view : {overlap, hcore, scratch}) {
      ArrayRequire(view.shape()[0] == frame.dimension &&
                       view.shape()[1] == frame.dimension,
                   ArrayErrorCode::kShape);
      CheckJKMoleculeOutput(mol, view);
    }
    ArrayCheckOutput(overlap, hcore, scratch);
    ArrayCheckOutput(hcore, scratch);
    ArrayCheckScratch(std::span(&h_, 1), overlap, hcore, scratch);
    (void)Identity(BasisDigest{});
    (void)CouplingCoefficients();
    (void)ClassicalEnergy(mol);
    h_.Visit([&](const auto& term) {
      using T = std::remove_cvref_t<decltype(term)>;
      if constexpr (DiracCoreInfo<T>::kValid) {
        using Evaluation =
            TermEvaluator<T, std::tuple<typename ReferenceTraits<W>::Closure>,
                          std::tuple<Rkb4C>>;
        Evaluation::PrepareCoreInto(term, mol, request, overlap, hcore,
                                    allocator, context, limit);
      }
    });
    return {};
  }
  template <class Consume>
  decltype(auto) WithJK(const Mole& mol, GtoRequest request,
                        JKAlgorithm algorithm, ExecutionContext& context,
                        std::size_t rhs, Consume&& consume,
                        std::size_t limit = kMaxAllocation) const {
    const auto weights = CouplingCoefficients();
    const RkbJKPlan plan(mol.View(), request, algorithm,
                         RkbHamiltonian<kDiracOptions>{}, mol.GetAllocator(),
                         context, limit, weights[0], weights[1]);
    RkbJKWorkspace workspace(
        plan, rhs, mol.GetAllocator(),
        JKContractionPolicy(algorithm, GtoSymmetry::kS1, rhs, context.Policy()),
        &context);
    return consume(plan.Frame(), workspace);
  }

 private:
  const H& h_;
};

// The default RKB entrance lowers to the same physical term evaluators.
template <DiracOptions physical>
constexpr auto MakeDiracElectronicHamiltonian() {
  using Core = OneBody<ElectronSpecies,
                       DiracModel<DiracModelOptions{physical.light_speed}>>;
  using Coulomb =
      SameSpeciesCoulomb<ElectronSpecies,
                         physical.with_ssss ? CoulombApproximation::kFull
                                            : CoulombApproximation::kOmitSSSS>;
  if constexpr (physical.interaction == DiracInteraction::kCoulomb) {
    return Hamiltonian{Core{}, Coulomb{}, ClampedNucleiEnergy{}};
  } else if constexpr (physical.interaction == DiracInteraction::kGaunt) {
    return Hamiltonian{Core{}, Coulomb{}, GauntInteraction{},
                       ClampedNucleiEnergy{}};
  } else {
    return Hamiltonian{Core{}, Coulomb{}, BreitInteraction{},
                       ClampedNucleiEnergy{}};
  }
}

template <class W, DiracOptions physical>
class DefaultDiracModel final
    : public ComposedDiracHamiltonian<
          decltype(MakeDiracElectronicHamiltonian<physical>()), W> {
  using H = decltype(MakeDiracElectronicHamiltonian<physical>());
  using Base = ComposedDiracHamiltonian<H, W>;
  static_assert(DiracCompositionConfiguration<H>::kOptions == physical);

 public:
  DefaultDiracModel() : Base(kHamiltonian) {}

 private:
  static constexpr H kHamiltonian = MakeDiracElectronicHamiltonian<physical>();
};

template <class Backend, class W, DiracOptions physical>
struct DiracCompositionBackend {
  static constexpr bool kValid = [] {
    if constexpr (ReferenceTraits<W>::kValid && requires {
                    typename Backend::WaveFunctionType;
                    typename Backend::Scalar;
                    typename Backend::CoulombRepresentation;
                    typename ReferenceTraits<W>::Species;
                    typename ReferenceTraits<W>::Constraint;
                    typename ReferenceTraits<W>::Closure;
                  }) {
      using Constraint = typename ReferenceTraits<W>::Constraint;
      using R = typename Backend::CoulombRepresentation;
      if constexpr (!std::same_as<typename Backend::WaveFunctionType, W> ||
                    !std::same_as<typename ReferenceTraits<W>::Species,
                                  ElectronSpecies> ||
                    !std::same_as<typename ReferenceTraits<W>::Closure,
                                  DeterminantClosure<Constraint>> ||
                    !std::same_as<typename Backend::Scalar,
                                  std::complex<double>>) {
        return false;
      } else if constexpr (std::same_as<Constraint, GeneralSpinor> &&
                           std::same_as<R, Rkb4C>) {
        return requires { requires(Backend::kOptions == physical); };
      } else {
        return std::same_as<Constraint, KramersPaired> &&
               std::same_as<R, Spinor2C>;
      }
    } else {
      return false;
    }
  }();
};
template <class... Terms, class W, class Backend>
  requires DiracCompositionConfiguration<Hamiltonian<Terms...>>::kValid &&
           DiracCompositionBackend<Backend, W,
                                   DiracCompositionConfiguration<Hamiltonian<
                                       Terms...>>::kOptions>::kValid &&
           requires(Backend& backend,
                    const ComposedDiracHamiltonian<Hamiltonian<Terms...>, W>&
                        model) {
             {
               backend.Run(model)
             } -> std::same_as<SCFResult<typename Backend::Scalar>>;
           }
struct MethodBindingTraits<Hamiltonian<Terms...>, W, NoSymmetry, Backend> {
  static constexpr bool kValid = true;
  static auto Bind(const Hamiltonian<Terms...>& h, Backend& backend) {
    using H = Hamiltonian<Terms...>;
    return BoundElectronicSCF<H, W, Backend, ComposedDiracHamiltonian<H, W>>(
        h, backend);
  }
  static auto Bind(const Hamiltonian<Terms...>&&, Backend&) = delete;
  static auto Bind(const Hamiltonian<Terms...>&, Backend&&) = delete;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_DIRAC_COMPOSITION_HPP
