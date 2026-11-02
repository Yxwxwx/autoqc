#include "scf/composition.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <numbers>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>

#include <gtest/gtest.h>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/atomic.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/mole_io.hpp"
#include "orbitals/uno.hpp"
#include "scf/atomic.hpp"
#include "scf/checkpoint.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/driver.hpp"
#include "scf/functional.hpp"
#include "scf/ghf.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/kdiis.hpp"
#include "scf/krhf.hpp"
#include "scf/mean_field.hpp"
#include "scf/newton.hpp"
#include "scf/reference.hpp"
#include "scf/response.hpp"
#include "scf/rhf.hpp"
#include "scf/rohf.hpp"
#include "scf/smh.hpp"
#include "scf/soscf.hpp"
#include "scf/symmetry.hpp"
#include "scf/symmetry_state.hpp"
#include "scf/uhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2camf.hpp"
#include "scf/x2chf.hpp"
#include "scf/x2cmmf.hpp"
#include "scf/x2cmp.hpp"
#include "scf/x2csap.hpp"
#include "scf/x2csnso.hpp"
#include "spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/checkpoint.hpp"
#include "utils/lapack.hpp"
#include "utils/mixing.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"
#include "utils/storage.hpp"
#include "wavefunction.hpp"

#ifdef AUTOQC_TEST_WEIGHT_LBFGS
#include "utils/mixing_lbfgs.hpp"
#endif

namespace autoqc {

template <class T>
concept AcceptsTemporarySCFModel = requires {
  SCFSourceModel(std::declval<T>());
  SCFTargetModel(std::declval<T>());
};
static_assert(!AcceptsTemporarySCFModel<NonrelativisticOneBody>);
static_assert(!AcceptsTemporarySCFModel<const NonrelativisticOneBody>);
template <class T>
concept RejectsExplicitTemporarySCFModel = !requires {
  SCFSourceModel<const T>(std::declval<T>());
} && !requires { SCFTargetModel<const T>(std::declval<T>()); };
static_assert(RejectsExplicitTemporarySCFModel<NonrelativisticOneBody>);
static_assert(RejectsExplicitTemporarySCFModel<const NonrelativisticOneBody>);
static_assert(
    RejectsExplicitTemporarySCFModel<
        SCFReferenceModels<NonrelativisticOneBody, NonrelativisticOneBody>>);

static_assert(
    AcceptsTemporarySCFModel<
        SCFReferenceModels<NonrelativisticOneBody, NonrelativisticOneBody>>);

TEST(Composition, BorrowedModelsPreserveSourceAndTargetLifetimes) {
  const NonrelativisticOneBody source, target;
  EXPECT_EQ(&SCFSourceModel(source), &source);
  EXPECT_EQ(&SCFTargetModel(target), &target);
  const auto& from = SCFSourceModel(SCFReferenceModels(source, target));
  const auto& to = SCFTargetModel(SCFReferenceModels(source, target));
  EXPECT_EQ(&from, &source);
  EXPECT_EQ(&to, &target);
}

// An SDK extension with no named HF class or nested stability-policy aliases.
template <class W, class R = SpatialAo, class T = double>
class CompositionReferenceBackend final
    : public HartreeFock<CompositionReferenceBackend<W, R, T>, T> {
  using Base = HartreeFock<CompositionReferenceBackend<W, R, T>, T>;

 public:
  using WaveFunctionType = W;
  using CoulombRepresentation = R;
  using IntegralScalar = typename AoRepresentationTraits<R>::IntegralScalar;
  static constexpr auto kChannels = SCFReferenceBinding<W, R>::kChannels;
  static constexpr auto kJKChannels = SCFReferenceBinding<W, R>::kJKChannels;
  static constexpr std::size_t kIdentity =
      100 + kChannels + 10 * std::same_as<T, std::complex<double>> +
      20 * std::same_as<W, RohfWaveFunction> + 40 * std::same_as<R, Spinor2C>;
  explicit CompositionReferenceBackend(const Mole& molecule) : Base(molecule) {}
  auto ReferenceOrbitals() const {
    return this->MakeReferenceOrbitals();
  }
};

struct DisabledCompositionReference {};
template <>
struct ReferenceTraits<DisabledCompositionReference> {
  static constexpr bool kValid = false;
  using Species = ElectronSpecies;
  using Constraint = ClosedShell;
};
struct DisabledCompositionBackend {
  using WaveFunctionType = DisabledCompositionReference;
  using CoulombRepresentation = SpatialAo;
  using Scalar = double;
};

TEST(Composition, ReferenceTransitionsUseConstraintsScalarAndRepresentation) {
  using C = std::complex<double>;
  using Closed = CompositionReferenceBackend<RhfWaveFunction>;
  using Independent = CompositionReferenceBackend<UhfWaveFunction>;
  using Shared = CompositionReferenceBackend<RohfWaveFunction>;
  using Complex = CompositionReferenceBackend<RhfWaveFunction, SpatialAo, C>;
  using Spin = CompositionReferenceBackend<GhfWaveFunction, SpatialAo, C>;
  using Native = CompositionReferenceBackend<GhfWaveFunction, Spinor2C, C>;
  static_assert(SCFReferenceTransitionFor<Closed, Independent>() ==
                SCFReferenceTransition::kOppositeSpin);
  static_assert(SCFReferenceTransitionFor<Closed, Complex>() ==
                SCFReferenceTransition::kComplexOrbitals);
  static_assert(SCFReferenceTransitionFor<Shared, Independent>() ==
                SCFReferenceTransition::kIndependentOrbitals);
  static_assert(SCFReferenceTransitionFor<Independent, Spin>() ==
                SCFReferenceTransition::kSpinMixing);
  static_assert(SCFReferenceTransitionFor<KRHF, Native>() ==
                SCFReferenceTransition::kUnpaired);
  static_assert(!SCFReferenceEmbedding<KRHF, Native>());
  static_assert(SCFReferenceEmbedding<KRHF, Native, true>());
  static_assert(SCFReferenceTransitionFor<Independent, Native>() ==
                SCFReferenceTransition::kNone);
  static_assert(SCFReferenceTransitionFor<Complex, Closed>() ==
                SCFReferenceTransition::kNone);
  static_assert(SCFReferenceTransitionFor<Spin, Independent>() ==
                SCFReferenceTransition::kNone);
  static_assert(SCFReferenceTransitionFor<int, Independent>() ==
                SCFReferenceTransition::kNone);
  static_assert(
      SCFReferenceTransitionFor<DisabledCompositionBackend, Independent>() ==
      SCFReferenceTransition::kNone);
  static_assert(std::same_as<GHF::SpinMixingOrbitals, SCFSpinMixingOrbitals>);
  static_assert(
      std::same_as<GHF::RealToComplexOrbitals, SCFRealToComplexOrbitals<true>>);
  static_assert(std::same_as<ComplexRHF::RealToComplexOrbitals,
                             SCFRealToComplexOrbitals<false>>);
  static_assert(
      std::same_as<RHF::SpinBreakingResponse, SCFClosedShellSpinResponse>);
  static_assert(requires(const ComplexRHF& target, const RHF& source,
                         const SCFResult<double>& reference) {
    target.template EmbedReference<NonrelativisticOneBody>(source, reference);
  });
  SUCCEED();
}

TEST(Composition, UserReferencesRunTheSameEmbeddingAndStabilityAlgorithms) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.5)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(64)
                       .Build();
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{.7},
                  SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{-3.25}};
  SCFOptions options;
  options.max_cycles = 128;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  const auto configure = [&](auto& method) {
    method.WithOptions(options).WithInitialGuess(InitialGuessKind::kCore);
  };
  CompositionReferenceBackend<RhfWaveFunction> real(mol);
  CompositionReferenceBackend<UhfWaveFunction> separate(mol);
  CompositionReferenceBackend<RhfWaveFunction, SpatialAo, C> complex(mol);
  configure(real);
  configure(separate);
  configure(complex);
  const auto r = Method<decltype(h), RhfWaveFunction>::Bind(h, real);
  const auto u = Method<decltype(h), UhfWaveFunction>::Bind(h, separate);
  const auto c = Method<decltype(h), RhfWaveFunction>::Bind(h, complex);
  const auto original = r.Run();
  ASSERT_TRUE(original.Report().converged);
  const auto imaginary = r.Stability(c);
  EXPECT_EQ(imaginary.step.stability.channel,
            SCFStabilityChannel::kRHFRealToComplex);
  EXPECT_EQ(imaginary.reference.Identity(), c.Identity());
  EXPECT_EQ(imaginary.reference.Report().energy, original.Report().energy);
  EXPECT_NE(
      static_cast<const void*>(imaginary.reference.Density().StorageBegin()),
      static_cast<const void*>(original.Density().StorageBegin()));
  EXPECT_THROW(complex.LatestResult(), ArrayError);
  const auto unstable = r.Stability(u);
  EXPECT_EQ(unstable.step.stability.status, SCFStabilityStatus::kUnstable);
  SCFStableOPTOptions release;
  release.max_cycles = 4;
  release.stability.channel = SCFStabilityChannel::kRHFSpinBreaking;
  const auto optimized = r.StableOPT(u, release);
  EXPECT_TRUE(optimized.changed_method);
  EXPECT_LT(optimized.result.Report().energy, original.Report().energy - .1);
  EXPECT_EQ(real.LatestResult().Density().StorageBegin(),
            original.Density().StorageBegin());

  CompositionReferenceBackend<GhfWaveFunction, SpatialAo, C> spin(mol);
  configure(spin);
  const auto g = Method<decltype(h), GhfWaveFunction>::Bind(h, spin);
  const auto lifted = u.Stability(g);
  EXPECT_EQ(lifted.reference.Frame().layout, AOFrameLayout::kSpinStacked);
  EXPECT_EQ(lifted.reference.Report().energy, optimized.result.Report().energy);
  SCFStabilityOptions same_spin_imaginary;
  same_spin_imaginary.channel = SCFStabilityChannel::kUHFRealToComplex;
  EXPECT_NO_THROW(u.Stability(g, same_spin_imaginary));
  SCFStabilityOptions spin_mixing;
  spin_mixing.channel = SCFStabilityChannel::kUHFSpinMixing;
  EXPECT_NO_THROW(u.Stability(g, spin_mixing));
  EXPECT_THROW(spin.LatestResult(), ArrayError);
  // The same domain guard rejects a RHF imaginary chart on spin-stacked GHF.
  SCFStabilityOptions wrong;
  wrong.channel = SCFStabilityChannel::kRHFRealToComplex;
  EXPECT_THROW(u.Stability(g, wrong), ArrayError);
  EXPECT_THROW(spin.LatestResult(), ArrayError);

  const auto open = Mole::Create()
                        .Atom("He", 0, 0, 0)
                        .Atom("H", 0, 0, 1.4)
                        .Bohr()
                        .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                        .MaxMemory(32)
                        .Build();
  CompositionReferenceBackend<RohfWaveFunction> shared(open);
  CompositionReferenceBackend<UhfWaveFunction> independent(open);
  configure(shared);
  configure(independent);
  const auto rohf = Method<decltype(h), RohfWaveFunction>::Bind(h, shared);
  const auto uhf = Method<decltype(h), UhfWaveFunction>::Bind(h, independent);
  const auto reference = rohf.Run();
  ASSERT_TRUE(reference.Report().converged);
  const auto released = rohf.Stability(uhf);
  EXPECT_EQ(released.reference.Identity(), uhf.Identity());
  EXPECT_EQ(released.reference.Report().energy, reference.Report().energy);
  for (std::size_t channel = 0; channel < 2; ++channel) {
    for (std::size_t i = 0; i < reference.Frame().dimension; ++i) {
      for (std::size_t j = 0; j < reference.Frame().dimension; ++j) {
        EXPECT_EQ(released.reference.Density(channel).At({i, j}),
                  reference.Density(channel).At({i, j}));
      }
    }
  }
  EXPECT_NO_THROW(rohf.StableOPT(uhf));
}

#ifdef AUTOQC_USE_ZQUATEV
TEST(Composition, UserNativeReferenceReleasesKramersOnlyInEqualActualFrames) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(64)
                       .Build();
  KRHF source(mol);
  source.WithInitialGuess(InitialGuessKind::kCore);
  CompositionReferenceBackend<GhfWaveFunction, Spinor2C, C> target(mol);
  const X2C1e<X2COneBodyOptions{.uncontract = false}> model;
  const auto reference = source.Run(model);
  ASSERT_TRUE(reference.Report().converged);
  const auto copied = target.EmbedReference(source, reference, model);
  EXPECT_EQ(copied.Frame(), reference.Frame());
  EXPECT_EQ(copied.Report().energy, reference.Report().energy);
  EXPECT_NO_THROW(source.Stability(target, SCFStabilityOptions{}, model));
  EXPECT_THROW(target.LatestResult(), ArrayError);
  const DiracHamiltonian<> four;
  const auto rkb = source.Run(four);
  ASSERT_TRUE(rkb.Report().converged);
  EXPECT_THROW(target.EmbedReference(source, rkb, four), ArrayError);
  EXPECT_THROW(target.LatestResult(), ArrayError);
  EXPECT_EQ(source.LatestResult().Frame().layout, AOFrameLayout::kRkb);
}
#endif

template <class T>
struct FunctionalOracleJK {
  std::size_t calls = 0;
  JKReport Compute(std::span<const DensityView<T>> input,
                   std::span<const JKOutput<T>> output, bool, bool, GtoWrite) {
    ++calls;
    for (std::size_t h = 0; h < input.size(); ++h) {
      const auto n = input[h].frame.dimension;
      T trace{};
      for (std::size_t i = 0; i < n; ++i) {
        trace += input[h].matrix.At({i, i});
      }
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          output[h].j.At({i, j}) = i == j ? trace : T{};
          output[h].k.At({i, j}) = input[h].matrix.At({j, i});
        }
      }
    }
    return {};
  }
};

TEST(Composition, PreparedFunctionalSharesPhysicalFockResponseAndActualSpaces) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(32)
                       .Build();
  const auto check = [&]<class W, class R, class T>() {
    using Space = AoSpace<ElectronSpecies, R, T>;
    using B = SCFSpaceBinding<W, Space>;
    using C = typename ReferenceTraits<W>::Constraint;
    const auto frame = B::MakeFrame(mol.View());
    const auto integral = B::IntegralFrame(mol.View());
    const auto n = frame.dimension, m = integral.dimension;
    const auto channels = B::kChannels, count = channels * n * n;
    std::array<T, 256> density{}, fock{}, effective{}, hcore{}, overlap{},
        delta{};
    std::array<T, 512> scratch{};
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          auto value = T(.1 * static_cast<double>(1 + i + j + h));
          if constexpr (!std::same_as<T, double>) {
            value +=
                T(0, .02 * (static_cast<double>(i) - static_cast<double>(j)));
          }
          density[h * n * n + i * n + j] = value;
        }
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      hcore[i * n + i] = T(.5 + static_cast<double>(i));
      overlap[i * n + i] = T(1);
    }
    const NDArray<const T, 2> core(std::span(hcore).first(n * n), {n, n});
    const SCFStateView<T> state{frame,
                                channels,
                                std::span(density).first(count),
                                std::span(fock).first(count),
                                {},
                                {},
                                {}};
    const SCFProblemView<T> problem{
        frame, {std::span(overlap).first(n * n), {n, n}}, core, 2.25};
    FunctionalOracleJK<T> jk;
    const auto available = mol.ResourceOwner()->AvailableBytes();
    double source_scale = .7;
    SCFJKPotential<W, Space, decltype(jk)> potential(mol.View(), Space(frame),
                                                     integral, frame.identity,
                                                     jk, scratch, source_scale);
    source_scale = .2;
    potential.FockInto(state, core, std::span(effective).first(count));
    EXPECT_EQ(potential.Frame(), frame);
    EXPECT_EQ(potential.SingleParticleSpace().Frame(), frame);
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          T coulomb{}, exchange{};
          if constexpr (std::same_as<C, GeneralSpinor> &&
                        std::same_as<R, SpatialAo>) {
            if (i / m == j / m && i % m == j % m) {
              for (std::size_t k = 0; k < n; ++k) {
                coulomb += density[k * n + k];
              }
            }
            exchange = density[(i / m * m + j % m) * n + (j / m * m + i % m)];
          } else {
            if (i == j) {
              for (std::size_t spin = 0; spin < channels; ++spin) {
                for (std::size_t k = 0; k < n; ++k) {
                  coulomb += density[spin * n * n + k * n + k];
                }
              }
            }
            exchange = density[h * n * n + j * n + i];
          }
          const double weight = std::same_as<C, ClosedShell> ? .5 : 1;
          const auto expected =
              core.At({i, j}) + T(.7) * (coulomb - T(weight) * exchange);
          EXPECT_NEAR(std::abs(fock[h * n * n + i * n + j] - expected), 0,
                      1e-12);
        }
      }
    }
    potential(frame,
              {std::span<const T>(density).first(count), {channels, n, n}},
              {std::span(delta).first(count), {channels, n, n}});
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          EXPECT_NEAR(std::abs(delta[h * n * n + i * n + j] -
                               (fock[h * n * n + i * n + j] - core.At({i, j}))),
                      0, 1e-12);
        }
      }
    }
    if constexpr (!std::same_as<C, HighSpinRohf>) {
      auto filling = SCFReferenceOrbitals<W>::Filling(2, 0);
      const auto original_filling = filling;
      double offset = -.125;
      const SCFDeterminantFunctional<decltype(potential)> functional(
          potential, problem, filling, offset);
      offset = 12;
      filling[0].weight += 1;
      EXPECT_THROW(functional.ValidateProblem(problem, filling), ArrayError);
      EXPECT_NO_THROW(functional.ValidateProblem(problem, original_filling));
      auto wrong_problem = problem;
      wrong_problem.nuclear_energy += 1;
      EXPECT_THROW(functional.ValidateProblem(wrong_problem, original_filling),
                   ArrayError);
      functional(state, std::span(effective).first(count));
      double energy = 2.25 - .125;
      for (std::size_t h = 0; h < channels; ++h) {
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            energy +=
                .5 * std::real(density[h * n * n + j * n + i] *
                               (core.At({i, j}) + fock[h * n * n + i * n + j]));
          }
        }
      }
      EXPECT_NEAR(functional.Energy(state), energy, 1e-12);
      EXPECT_EQ(functional.EnergyCorrection(state), -.125);
      EXPECT_EQ(functional.MetadataBytes(),
                sizeof(functional) + sizeof(potential));
    }
    const auto calls = jk.calls;
    auto bad = state;
    bad.fock = bad.density;
    EXPECT_THROW(
        potential.FockInto(bad, core, std::span(effective).first(count)),
        ArrayError);
    auto foreign = integral;
    foreign.identity[0] ^= 1;
    using Potential = decltype(potential);
    EXPECT_THROW((Potential(mol.View(), Space(frame), foreign, frame.identity,
                            jk, scratch)),
                 ArrayError);
    EXPECT_THROW(
        (Potential(mol.View(), Space(frame), integral, frame.identity, jk, {})),
        ArrayError);
    EXPECT_EQ(jk.calls, calls);
    EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
  };
  check.template operator()<RhfWaveFunction, SpatialAo, double>();
  check.template operator()<RhfWaveFunction, SpatialAo, std::complex<double>>();
  check.template operator()<UhfWaveFunction, SpatialAo, double>();
  check.template operator()<RohfWaveFunction, SpatialAo, double>();
  check.template operator()<GhfWaveFunction, SpatialAo, std::complex<double>>();
  check.template operator()<KrWaveFunction, Spinor2C, std::complex<double>>();
  check.template operator()<GhfWaveFunction, Rkb4C, std::complex<double>>();
  static_assert(
      std::same_as<SCFModelSpace<KRHF, DiracHamiltonian<>>,
                   AoSpace<ElectronSpecies, Rkb4C, std::complex<double>>>);
}

TEST(Composition, FrozenLinearizationRejectsForeignResponseBeforeWriting) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(32)
                       .Build();
  RHF method(mol);
  method.WithInitialGuess(InitialGuessKind::kCore);
  const auto result = method.Run();
  ASSERT_TRUE(result.Report().converged);
  SCFResponseWorkspace<double> work(result, method.ReferenceOrbitals(),
                                    mol.GetAllocator());
  const auto n = work.Coordinates();
  ASSERT_LE(n, 8U);
  std::array<double, 8> input{}, out{}, expected{};
  std::fill_n(input.begin(), n, .2);
  std::fill(out.begin(), out.end(), 7.);
  struct Response {
    BasisDigest identity;
    std::size_t& calls;
    const BasisDigest& Identity() const {
      return identity;
    }
    void operator()(const AOFrame&, NDArray<const double, 3>,
                    NDArray<double, 3> f) const {
      ++calls;
      FillInto(f, 0.);
    }
  };
  std::size_t calls = 0;
  auto wrong = result.Identity();
  wrong[0] ^= 1;
  Response response{wrong, calls};
  const NDArray<const double, 1> direction(std::span(input).first(n), {n});
  const NDArray<double, 1> output(std::span(out).first(n), {n});
  EXPECT_THROW(work.ApplyInto(direction, output, response), ArrayError);
  const ScaledCoulombResponse scaled{response, .8};
  EXPECT_THROW(work.ApplyInto(direction, output, scaled), ArrayError);
  EXPECT_EQ(calls, 0U);
  for (double value : out) {
    EXPECT_EQ(value, 7.);
  }
  response.identity = result.Identity();
  work.ApplyInto(direction, output, response);
  work.ApplyInto(direction, {std::span(expected).first(n), {n}},
                 [](const AOFrame&, NDArray<const double, 3>,
                    NDArray<double, 3> f) { FillInto(f, 0.); });
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_NEAR(out[i], expected[i], 1e-14);
  }
  EXPECT_EQ(calls, 1U);
}

TEST(Composition, ScopedLinearizationFreezesTheNumericalBaseWithoutAllocation) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(32)
                       .Build();
  RHF method(mol);
  method.WithInitialGuess(InitialGuessKind::kCore);
  const auto result = method.Run();
  ASSERT_TRUE(result.Report().converged);
  BudgetAllocator tracked(mol.GetAllocator());
  const auto orbitals = method.ReferenceOrbitals();
  SCFResponseWorkspace<double> work(
      result.Frame(), result.Identity(), result.Report().rank,
      result.Channels(),
      [&](std::size_t h, std::size_t j) { return result.Occupations(h)[j]; },
      orbitals, tracked.GetAllocator());
  const auto response = [](auto, auto, auto out) { FillInto(out, 0.); };
  EXPECT_THROW(work.Linearize(response), ArrayError);
  work.Rebase(result);
  ASSERT_EQ(work.Coordinates(), 1U);
  std::array<double, 1> input{.2}, out{19.}, expected{};
  const NDArray<const double, 1> x(input, {1});
  const NDArray<double, 1> y(out, {1});
  work.ApplyInto(x, {expected, {1}}, response);
  const auto allocations = tracked.Stats().allocations;
  std::size_t reads = 0;
  const auto coefficients = [&](std::size_t h) {
    ++reads;
    return result.Coefficients(h);
  };
  const auto rebase = [&] {
    work.Rebase(
        result.Frame(), result.Identity(), result.Report().rank, coefficients,
        [&](auto h) { return result.Density(h); },
        [&](auto h) { return result.Fock(h); },
        [&](auto h, auto j) { return result.Occupations(h)[j]; });
  };
  {
    auto scope = work.Linearize(response);
    EXPECT_THROW(rebase(), ArrayError);
    EXPECT_THROW(work.Rebase(result), ArrayError);
    EXPECT_EQ(reads, 0U);
    EXPECT_THROW(work.Linearize(response), ArrayError);
    EXPECT_THROW(work.ApplyInto(x, y, response), ArrayError);
    EXPECT_EQ(out[0], 19.);
    const auto& moved_from = scope;
    auto moved = std::move(scope);
    EXPECT_THROW(moved_from(x, y), ArrayError);
    moved(x, y);
    EXPECT_EQ(out, expected);
    work.GradientInto(y);
    moved(x, y);
    EXPECT_EQ(out, expected);
    // An independent workspace may linearize concurrently; no shared lock.
    SCFResponseWorkspace<double> other(result, orbitals, mol.GetAllocator());
    const auto independent = other.Linearize(response);
    independent(x, y);
    EXPECT_EQ(out, expected);
  }
  EXPECT_NO_THROW(rebase());
  EXPECT_GT(reads, 0U);
  auto wrong = result.Identity();
  wrong[0] ^= 1;
  EXPECT_THROW(work.Rebase(
                   result.Frame(), wrong, result.Report().rank, coefficients,
                   [&](auto h) { return result.Density(h); },
                   [&](auto h) { return result.Fock(h); },
                   [&](auto h, auto j) { return result.Occupations(h)[j]; }),
               ArrayError);
  {
    const auto scope = work.Linearize(response);
    scope(x, y);
    EXPECT_EQ(out, expected);
  }
  try {
    const auto scope = work.Linearize(response);
    EXPECT_EQ(scope.ResponseKind(), SCFResponseKindOf(response));
    throw 1;
  } catch (int code) {
    EXPECT_EQ(code, 1);
  }
  EXPECT_NO_THROW(rebase());
  EXPECT_EQ(tracked.Stats().allocations, allocations);
  EXPECT_THROW((SCFResponseWorkspace<double>(
                   result, orbitals, mol.GetAllocator(), work.Bytes() - 1)),
               ArrayError);
}

TEST(Composition,
     LinearizedResponseRejectsReentryAndMutationBeforeOutputCommit) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(32)
                       .Build();
  RHF method(mol);
  method.WithInitialGuess(InitialGuessKind::kCore);
  const auto result = method.Run();
  ASSERT_TRUE(result.Report().converged);
  BudgetAllocator tracked(mol.GetAllocator());
  SCFResponseWorkspace<double> work(result, method.ReferenceOrbitals(),
                                    tracked.GetAllocator());
  ASSERT_EQ(work.Coordinates(), 1U);
  std::array<double, 1> input{.2}, out{23.}, expected{};
  const NDArray<const double, 1> x(input, {1});
  const NDArray<double, 1> y(out, {1});
  const auto zero = [](auto, auto, auto f) { FillInto(f, 0.); };
  work.ApplyInto(x, {expected, {1}}, zero);
  int action = 0;
  auto identity = result.Identity();
  const auto callback = [&](const AOFrame&, NDArray<const double, 3>,
                            NDArray<double, 3> f) {
    if (action == 1) {
      work.Rebase(result);
    }
    if (action == 2) {
      work.GradientInto(y);
    }
    if (action == 3) {
      work.ApplyInto(x, y, zero);
    }
    if (action == 4) {
      identity[0] ^= 1;
    }
    FillInto(f, 0.);
  };
  struct Response {
    const BasisDigest& identity;
    const decltype(callback)& callback;
    const BasisDigest& Identity() const {
      return identity;
    }
    void operator()(const AOFrame& frame, NDArray<const double, 3> d,
                    NDArray<double, 3> f) const {
      callback(frame, d, f);
    }
  } response{identity, callback};
  const auto allocations = tracked.Stats().allocations;
  for (bool scoped : {false, true}) {
    for (action = 1; action <= 4; ++action) {
      out[0] = 23.;
      if (scoped) {
        const auto scope = work.Linearize(response);
        EXPECT_THROW(scope(x, y), ArrayError);
      } else {
        EXPECT_THROW(work.ApplyInto(x, y, response), ArrayError);
      }
      EXPECT_EQ(out[0], 23.);
      identity = result.Identity();
      work.Rebase(result);
    }
    action = 0;
    const auto scope = work.Linearize(response);
    scope(x, y);
    EXPECT_EQ(out, expected);
  }
  EXPECT_EQ(tracked.Stats().allocations, allocations);
}

class FunctionalHookBackend final
    : public HartreeFock<FunctionalHookBackend, double> {
 public:
  using WaveFunctionType = RhfWaveFunction;
  using CoulombRepresentation = SpatialAo;
  static constexpr std::size_t kChannels = 1, kJKChannels = 1, kIdentity = 1001;
  explicit FunctionalHookBackend(const Mole& mol) : HartreeFock(mol) {}
  auto ReferenceOrbitals() const {
    return MakeReferenceOrbitals();
  }
  static void FockInto(SCFStateView<double> state,
                       NDArray<const double, 2> core,
                       std::span<const JKOutput<double>> jk,
                       std::span<double> effective) {
    HartreeFock::FockInto(state, core, jk, effective);
    const auto f = state.Fock(0);
    for (std::size_t i = 0; i < f.shape()[0]; ++i) {
      for (std::size_t j = 0; j < f.shape()[1]; ++j) {
        f.At({i, j}) = .9 * f.At({i, j}) + .1 * core.At({i, j});
      }
    }
    if (effective.data() != state.fock.data()) {
      std::ranges::copy(state.fock, effective.begin());
    }
  }
};

TEST(Composition, PreparedFunctionalKeepsExplicitStaticFockHooks) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(32)
                       .Build();
  FunctionalHookBackend custom(mol);
  RHF ordinary(mol);
  custom.WithInitialGuess(InitialGuessKind::kCore);
  ordinary.WithInitialGuess(InitialGuessKind::kCore);
  const auto h = Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                             SameSpeciesCoulomb<ElectronSpecies>{.9},
                             ClampedNucleiEnergy{}};
  using Potential = SCFJKPotential<RhfWaveFunction,
                                   AoSpace<ElectronSpecies, SpatialAo, double>,
                                   JKWorkspace<double>>;
  const auto expected =
      Method<decltype(h), RhfWaveFunction>::Bind(h, ordinary).Run();
  const auto actual = custom.Run();
  ASSERT_TRUE(expected.Report().converged && actual.Report().converged);
  EXPECT_NEAR(actual.Report().energy, expected.Report().energy, 1e-11);
  std::array<double, 4> delta{.2, .1, .1, -.3}, a{}, b{};
  Method<decltype(h), RhfWaveFunction>::Bind(h, ordinary)
      .WithResponse(expected, [&](const auto& response, std::size_t) {
        static_assert(
            std::same_as<std::remove_cvref_t<decltype(response.response)>,
                         Potential>);
        response(expected.Frame(), NDArray<const double, 3>(delta, {1, 2, 2}),
                 NDArray<double, 3>(a, {1, 2, 2}));
      });
  custom.WithResponse(actual, [&](const auto& response, std::size_t) {
    static_assert(
        std::same_as<std::remove_cvref_t<decltype(response)>, Potential>);
    response(actual.Frame(), NDArray<const double, 3>(delta, {1, 2, 2}),
             NDArray<double, 3>(b, {1, 2, 2}));
  });
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(a[i], b[i], 1e-12);
  }
}

// User extension lives outside production code; no enum or driver edit.
struct CompositionPotential {
  AOFrame frame;
  NDArray<const double, 2> matrix;
  std::uint64_t revision;
};
template <>
struct TermTraits<CompositionPotential> {
  static constexpr bool kValid = true;
  using Species = std::tuple<ElectronSpecies>;
};
template <class C>
struct TermEvaluator<CompositionPotential, std::tuple<DeterminantClosure<C>>,
                     std::tuple<SpatialAo>> {
  static void Validate(const CompositionPotential& term, MoleView mol,
                       NDArray<double, 2> s, NDArray<double, 2> h,
                       NDArray<double, 2> scratch) {
    ArrayRequire(term.frame == MakeAOFrame(mol, AoRepresentation::kSpherical) &&
                     term.revision != 0,
                 ArrayErrorCode::kLayout);
    ArrayRequire(term.matrix.shape()[0] == term.frame.dimension &&
                     term.matrix.shape()[1] == term.frame.dimension,
                 ArrayErrorCode::kShape);
    SCFCheckHermitian(term.matrix);
    ArrayCheckOutput(s, term.matrix);
    ArrayCheckOutput(h, term.matrix);
    ArrayCheckOutput(scratch, term.matrix);
  }
  static void AppendIdentity(const CompositionPotential& term,
                             BasisHash& hash) {
    hash.Text("test-fixed-potential-v1");
    hash.Word(term.revision);
    for (auto byte : term.frame.identity) {
      hash.Byte(byte);
    }
  }
  static void AccumulateCoreInto(const CompositionPotential& term, MoleView,
                                 GtoRequest, NDArray<const double, 2>,
                                 NDArray<double, 2> output, NDArray<double, 2>,
                                 Allocator, ExecutionContext&, std::size_t) {
    CopyInto(term.matrix, output, 1., 1.);
  }
};

struct AtomicCompositionProvider {
  bool nonspherical_metric = false;
  double offset = .0625;
  BasisDigest Identity(const BasisDigest& basis) const {
    BasisHash hash;
    hash.Text("test-atomic-provider-v1");
    for (auto byte : basis) {
      hash.Byte(byte);
    }
    hash.Word(nonspherical_metric);
    hash.Word(std::bit_cast<std::uint64_t>(offset));
    return hash.Finish();
  }
  double EnergyOffset() const {
    return offset;
  }
  void Into(MoleView atom, GtoRequest request, NDArray<double, 2> overlap,
            NDArray<double, 2> hcore, NDArray<double, 2> scratch,
            Allocator allocator, ExecutionContext& context,
            std::size_t limit) const {
    NonrelativisticOneBody{}.Into(atom, request, overlap, hcore, scratch,
                                  allocator, context, limit);
    if (nonspherical_metric) {
      overlap.At({overlap.shape()[0] - 1, overlap.shape()[1] - 1}) += .02;
    }
  }
};
template <>
struct TermTraits<OneBody<ElectronSpecies, AtomicCompositionProvider>> {
  static constexpr bool kValid = true;
  using Species = std::tuple<ElectronSpecies>;
  using Representation = SpatialAo;
};

using CompositionH = Hamiltonian<OneBody<ElectronSpecies, NonrelativisticModel>,
                                 SameSpeciesCoulomb<ElectronSpecies>,
                                 ClampedNucleiEnergy, ScalarEnergy>;
static_assert(sizeof(OneBody<ElectronSpecies, NonrelativisticModel>) ==
              sizeof(double));
struct MissingOneBodyProvider {};
template <>
struct TermTraits<OneBody<ElectronSpecies, MissingOneBodyProvider>> {
  static constexpr bool kValid = true;
  using Species = std::tuple<ElectronSpecies>;
  using Representation = Spinor2C;
};
template <class H, class W, class S, class Backend>
concept CanBindComposition =
    requires(H& h, Backend& backend) { Method<H, W, S>::Bind(h, backend); };
static_assert(
    CanBindComposition<CompositionH, RhfWaveFunction, NoSymmetry, RHF>);
static_assert(
    !CanBindComposition<CompositionH, UhfWaveFunction, NoSymmetry, RHF>);
static_assert(
    CanBindComposition<CompositionH, RhfWaveFunction,
                       SymmetrySpec<PointGroupTable<PointGroup::kD2h>>, RHF>);
static_assert(
    !CanBindComposition<
        CompositionH, RhfWaveFunction,
        SymmetrySpec<PointGroupTable<PointGroup::kD2h>, FixedTotalSpin>, RHF>);
static_assert(!CanBindComposition<Hamiltonian<ScalarEnergy>, RhfWaveFunction,
                                  NoSymmetry, RHF>);
static_assert(
    !CanBindComposition<Hamiltonian<int>, RhfWaveFunction, NoSymmetry, RHF>);
template <class H>
concept AcceptsTemporaryHamiltonian = requires(H&& h, RHF& mf) {
  Method<H, RhfWaveFunction>::Bind(std::move(h), mf);
};
static_assert(!AcceptsTemporaryHamiltonian<CompositionH>);
template <class H>
concept AcceptsTemporaryBackend = requires(H& h, const RHF&& mf) {
  Method<H, RhfWaveFunction>::Bind(h, std::move(mf));
};
static_assert(!AcceptsTemporaryBackend<CompositionH>);
using RhfCompositionBinding =
    decltype(Method<CompositionH, RhfWaveFunction>::Bind(
        std::declval<CompositionH&>(), std::declval<RHF&>()));
template <class Binding, class Source>
concept AcceptsCompositionGuess =
    requires(const Binding& binding, const Source& source) {
      binding.WithInitialGuess(source);
    };
template <class Binding, class Source>
concept AcceptsCompositionRestart =
    requires(const Binding& binding, const Source& source) {
      binding.WithRestart(source);
    };
static_assert(!AcceptsCompositionGuess<RhfCompositionBinding, int>);
static_assert(
    AcceptsCompositionGuess<RhfCompositionBinding, SCFResult<double>>);
static_assert(!AcceptsCompositionGuess<RhfCompositionBinding,
                                       SCFResult<std::complex<double>>>);
static_assert(!AcceptsCompositionRestart<RhfCompositionBinding, int>);
#ifdef AUTOQC_USE_HDF5
static_assert(
    AcceptsCompositionRestart<RhfCompositionBinding, SCFRestart<double>>);
static_assert(!AcceptsCompositionRestart<RhfCompositionBinding,
                                         SCFRestart<std::complex<double>>>);
#endif
using ScalarX2CTerm = OneBody<ElectronSpecies, SFX2C1e<>>;
using SpinorX2CTerm = OneBody<ElectronSpecies, X2C1e<>>;
using ScalarX2CH =
    Hamiltonian<ScalarX2CTerm, SameSpeciesCoulomb<ElectronSpecies>>;
using SpinorX2CH =
    Hamiltonian<SpinorX2CTerm, SameSpeciesCoulomb<ElectronSpecies>>;
static_assert(CanBindComposition<ScalarX2CH, RhfWaveFunction, NoSymmetry, RHF>);
static_assert(
    CanBindComposition<SpinorX2CH, GhfWaveFunction, NoSymmetry, X2CHF>);
static_assert(CanBindComposition<SpinorX2CH, KrWaveFunction, NoSymmetry, KRHF>);
static_assert(
    !CanBindComposition<SpinorX2CH, RhfWaveFunction, NoSymmetry, RHF>);
static_assert(
    !CanBindComposition<ScalarX2CH, GhfWaveFunction, NoSymmetry, X2CHF>);
static_assert(!CanBindComposition<Hamiltonian<ScalarX2CTerm, ScalarX2CTerm>,
                                  RhfWaveFunction, NoSymmetry, RHF>);
static_assert(!CanBindComposition<Hamiltonian<ScalarX2CTerm, SpinorX2CTerm>,
                                  GhfWaveFunction, NoSymmetry, X2CHF>);
static_assert(
    !CanBindComposition<CompositionH, GhfWaveFunction, NoSymmetry, X2CHF>);
struct CompositionMetadataOnlyBackend {
  using Scalar = double;
  using WaveFunctionType = RhfWaveFunction;
  using CoulombRepresentation = SpatialAo;
};
static_assert(!CanBindComposition<
              Hamiltonian<OneBody<ElectronSpecies, MissingOneBodyProvider>>,
              GhfWaveFunction, NoSymmetry, X2CHF>);
static_assert(!std::copy_constructible<X2CMMF>);
static_assert(!std::copy_constructible<X2CMP<>>);
using BorrowedMMF =
    OneBody<ElectronSpecies, std::reference_wrapper<const X2CMMF>>;
static_assert(CanBindComposition<
              Hamiltonian<BorrowedMMF, SameSpeciesCoulomb<ElectronSpecies>>,
              GhfWaveFunction, NoSymmetry, X2CHF>);
static_assert(!CanBindComposition<CompositionH, RhfWaveFunction, NoSymmetry,
                                  CompositionMetadataOnlyBackend>);
using DiracCompositionH =
    Hamiltonian<OneBody<ElectronSpecies, DiracModel<>>,
                SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy>;
using BreitCompositionH =
    Hamiltonian<OneBody<ElectronSpecies, DiracModel<>>,
                SameSpeciesCoulomb<ElectronSpecies>, BreitInteraction>;
struct SkipsDiracJK
    : ComposedDiracHamiltonian<DiracCompositionH, GhfWaveFunction> {
  using ComposedDiracHamiltonian::ComposedDiracHamiltonian;
  template <class Consume>
  auto WithJK(const Mole&, GtoRequest, JKAlgorithm, ExecutionContext&,
              std::size_t, Consume&&, std::size_t = kMaxAllocation) const {
    using Result =
        std::invoke_result_t<Consume, const AOFrame&, RkbJKWorkspace&>;
    if constexpr (!std::same_as<Result, void>) {
      Result result{};
      result.converged = true;
      return result;
    }
  }
};
static_assert(
    CanBindComposition<DiracCompositionH, GhfWaveFunction, NoSymmetry, DHF<>>);
static_assert(
    CanBindComposition<DiracCompositionH, KrWaveFunction, NoSymmetry, KRHF>);
static_assert(
    !CanBindComposition<BreitCompositionH, GhfWaveFunction, NoSymmetry, DHF<>>);
static_assert(
    !CanBindComposition<DiracCompositionH, GhfWaveFunction, NoSymmetry, X2CHF>);
static_assert(
    !CanBindComposition<Hamiltonian<OneBody<ElectronSpecies, DiracModel<>>,
                                    GauntInteraction, BreitInteraction>,
                        KrWaveFunction, NoSymmetry, KRHF>);
static_assert(!CanBindComposition<
              Hamiltonian<OneBody<ElectronSpecies, DiracModel<>>,
                          SameSpeciesCoulomb<ElectronSpecies>,
                          SameSpeciesCoulomb<ElectronSpecies,
                                             CoulombApproximation::kOmitSSSS>>,
              KrWaveFunction, NoSymmetry, KRHF>);

// Records the actual model reaching native preparation, not a facade tag.
class DefaultCompositionProbe final
    : public HartreeFock<DefaultCompositionProbe, double> {
  using Base = HartreeFock<DefaultCompositionProbe, double>;

 public:
  using WaveFunctionType = RhfWaveFunction;
  using CoulombRepresentation = SpatialAo;
  static constexpr std::size_t kChannels = 1, kJKChannels = 1, kIdentity = 71;
  explicit DefaultCompositionProbe(const Mole& molecule) : Base(molecule) {}
  template <class Model>
  AtomicPreparationReport PrepareOneBody(const Mole& owned, GtoRequest request,
                                         const Model& model,
                                         NDArray<double, 2> s,
                                         NDArray<double, 2> h,
                                         NDArray<double, 2> work,
                                         ExecutionContext& context) const {
    prepared_default =
        std::same_as<Model, DefaultElectronicModel<WaveFunctionType>>;
    return Base::PrepareOneBody(owned, request, model, s, h, work, context);
  }
  mutable bool prepared_default = false;
};

// This name has no registration or scientific branch in the driver.
class CommonOrbitalReferenceProbe final
    : public HartreeFock<CommonOrbitalReferenceProbe, double> {
 public:
  using WaveFunctionType = RohfWaveFunction;
  using CoulombRepresentation = SpatialAo;
  using Binding = SCFReferenceBinding<WaveFunctionType, CoulombRepresentation>;
  static constexpr std::size_t kChannels = Binding::kChannels;
  static constexpr std::size_t kJKChannels = Binding::kJKChannels;
  static constexpr std::size_t kIdentity = 72;
  explicit CommonOrbitalReferenceProbe(const Mole& molecule)
      : HartreeFock(molecule) {}
  CommonOrbitalReferenceProbe& WithSpin(int spin) {
    SetSpin(spin);
    return *this;
  }
};

class StackedSpaceProbe final
    : public HartreeFock<StackedSpaceProbe, std::complex<double>> {
 public:
  using WaveFunctionType = GhfWaveFunction;
  using CoulombRepresentation = SpatialAo;
  static constexpr std::size_t kChannels = 1, kJKChannels = 4, kIdentity = 73;
  explicit StackedSpaceProbe(const Mole& molecule) : HartreeFock(molecule) {}
};

class ReferenceSnapshotProbe final
    : public HartreeFock<ReferenceSnapshotProbe, double> {
 public:
  using WaveFunctionType = UhfWaveFunction;
  using CoulombRepresentation = SpatialAo;
  static constexpr std::size_t kChannels = 2, kJKChannels = 2, kIdentity = 74;
  explicit ReferenceSnapshotProbe(const Mole& molecule)
      : HartreeFock(molecule) {}
  auto ReferenceOrbitals() const {
    ++snapshots;
    return MakeReferenceOrbitals();
  }
  mutable std::size_t snapshots = 0;
};

class LegacyReferenceProbe final
    : public HartreeFock<LegacyReferenceProbe, double> {
  using Base = HartreeFock<LegacyReferenceProbe, double>;

 public:
  using WaveFunctionType = RhfWaveFunction;
  using CoulombRepresentation = SpatialAo;
  static constexpr std::size_t kChannels = 1, kJKChannels = 1, kIdentity = 75;
  explicit LegacyReferenceProbe(const Mole& molecule) : Base(molecule) {}
  template <class Diagonalize>
  void UpdateOrbitals(SCFStateView<double> state,
                      std::span<const SCFOccupation> filling, std::size_t rank,
                      bool initial, NDArray<double, 2> scratch,
                      Diagonalize&& diagonalize) const {
    ++updates;
    Base::UpdateOrbitals(state, filling, rank, initial, scratch,
                         std::forward<Diagonalize>(diagonalize));
  }
  mutable std::size_t updates = 0;
};

struct LegacyReferenceModel : NonrelativisticOneBody {
  mutable std::size_t calls = 0;
  template <class Consume>
  auto WithOrbitals(const Mole&, const RHF& backend, std::size_t,
                    Consume&& consume) const {
    ++calls;
    return consume(backend);
  }
};

TEST(Composition,
     PreparedReferenceValuesOwnOptionsAfterMethodChangesAndDestruction) {
  using C = std::complex<double>;
  using Closed = decltype(std::declval<const RHF&>().ReferenceOrbitals());
  static_assert(sizeof(Closed) == 1);
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  const auto snapshots = [&] {
    UHF backend(mol);
    backend.WithInitialSpinMixing(.3);
    const auto mixed = backend.ReferenceOrbitals();
    backend.WithInitialSpinMixing(0);
    return std::pair{mixed, backend.ReferenceOrbitals()};
  }();
  using Policy = std::remove_cvref_t<decltype(snapshots.first)>;
  static_assert(
      std::same_as<
          Policy, SCFPreparedReference<UhfWaveFunction, SCFBackendSpace<UHF>>>);
  static_assert(sizeof(Policy) <= 2 * sizeof(double));
  std::array<double, 8> d{}, f{}, coefficients{};
  std::array<double, 4> eps{}, occ{}, scratch{};
  const SCFStateView<double> state{
      RHF::MakeFrame(mol.View()), 2, d, f, coefficients, eps, occ};
  const auto filling = UHF::Filling(2, 0);
  const auto diagonalize = [&](std::size_t h) {
    FillInto(state.Coefficients(h), 0.);
    for (std::size_t i = 0; i < 2; ++i) {
      state.Coefficients(h).At({i, i}) = 1;
    }
  };
  const auto check = [&](const auto& policy, bool initial, double angle) {
    policy.UpdateOrbitals(state, filling, 2, initial,
                          NDArray<double, 2>(scratch, {2, 2}), diagonalize);
    for (std::size_t h = 0; h < 2; ++h) {
      const auto c = state.Coefficients(h);
      const auto sign = h == 0 ? 1. : -1.;
      EXPECT_NEAR(c.At({0, 0}), std::cos(angle), 1e-15);
      EXPECT_NEAR(c.At({1, 1}), std::cos(angle), 1e-15);
      EXPECT_NEAR(c.At({1, 0}), sign * std::sin(angle), 1e-15);
      EXPECT_NEAR(c.At({0, 1}), -sign * std::sin(angle), 1e-15);
    }
  };
  check(snapshots.first, true, .3);
  check(snapshots.second, true, 0);
  check(snapshots.first, false, 0);
  check(Policy(.3, true), true, 0);
  EXPECT_THROW(Policy(-.1), ArrayError);
  EXPECT_THROW(Policy(1), ArrayError);
  const auto spinor = [&] {
    GHF backend(mol);
    backend.WithInitialSpinMixing(.2);
    const auto value = backend.ReferenceOrbitals();
    backend.WithInitialSpinMixing(.8);
    return value;
  }();
  std::array<C, 16> density{};
  density[0] = 1.;
  density[5] = .5;
  density[10] = .25;
  const auto saved = density;
  SCFStateView<C> general{
      GHF::MakeFrame(mol.View()), 1, density, {}, {}, {}, {}};
  spinor.MixInitialGuess(general);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(density[4 * i + i + 2], .2 * saved[4 * i + i]);
    EXPECT_EQ(density[4 * (i + 2) + i], std::conj(.2 * saved[4 * i + i]));
    EXPECT_EQ(density[4 * i + i], saved[4 * i + i]);
  }
  const auto mixed = density;
  general.frame.layout = AOFrameLayout::kNative;
  EXPECT_THROW(spinor.MixInitialGuess(general), ArrayError);
  EXPECT_EQ(density, mixed);
}

TEST(Composition,
     StandardSolversConsumePreparedReferenceAndPhysicalPolicyValues) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(32)
                       .Build();
  const auto check = [&]<class Backend>() {
    Backend backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore);
    bool observed = false;
    const auto observe = [&](auto state, const BasisDigest& id,
                             std::size_t rank, const auto& orbitals,
                             Allocator allocator, std::size_t limit,
                             auto&& iterate) {
      observed = true;
      using Actual = std::remove_cvref_t<decltype(orbitals)>;
      static_assert(!std::same_as<Actual, Backend>);
      static_assert(
          std::same_as<Actual, decltype(backend.ReferenceOrbitals())>);
      return SCFKDIIS{}(state, id, rank, orbitals, allocator, limit,
                        std::forward<decltype(iterate)>(iterate));
    };
    const auto result = [&] {
      if constexpr (std::same_as<Backend, X2CHF>) {
        return backend.RunWithOptimizer(observe, X2C1e{});
      } else {
        return backend.RunWithOptimizer(observe);
      }
    }();
    EXPECT_TRUE(observed && result.Report().converged);
  };
  check.template operator()<RHF>();
  check.template operator()<ComplexRHF>();
  check.template operator()<UHF>();
  check.template operator()<ROHF>();
  check.template operator()<GHF>();
  check.template operator()<X2CHF>();
  check.template operator()<DHF<>>();
  ReferenceSnapshotProbe snapshot(mol);
  snapshot.WithInitialGuess(InitialGuessKind::kCore);
  EXPECT_TRUE(snapshot.Run().Report().converged);
  EXPECT_EQ(snapshot.snapshots, 1);
  snapshot.snapshots = 0;
  EXPECT_TRUE(
      snapshot.RunWithSMH({}, NonrelativisticOneBody{}, 0).Report().converged);
  EXPECT_EQ(snapshot.snapshots, 1);
  using Sym = SymmetrySpec<PointGroupTable<PointGroup::kC2v>>;
  const NonrelativisticElectronicHamiltonian h;
  const auto grouped = [&]<class Backend>() {
    Backend backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore);
    bool observed = false;
    const auto observe = [&](auto state, const BasisDigest& id,
                             std::size_t rank, const auto& orbitals,
                             Allocator allocator, std::size_t limit,
                             auto&& iterate) {
      observed = true;
      using Expected =
          PointGroupSCFOrbitals<decltype(backend.ReferenceOrbitals())>;
      static_assert(
          std::same_as<std::remove_cvref_t<decltype(orbitals)>, Expected>);
      return SCFKDIIS{}(state, id, rank, orbitals, allocator, limit,
                        std::forward<decltype(iterate)>(iterate));
    };
    const auto result =
        Method<const NonrelativisticElectronicHamiltonian,
               typename Backend::WaveFunctionType, Sym>::Bind(h, backend)
            .RunWithOptimizer(observe);
    EXPECT_TRUE(observed && result.Report().converged);
  };
  grouped.template operator()<RHF>();
  grouped.template operator()<ComplexRHF>();
  grouped.template operator()<UHF>();
  grouped.template operator()<ROHF>();
}

TEST(Composition, ExplicitLegacyReferenceHooksRemainSynchronousAndEffective) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  LegacyReferenceProbe legacy(mol);
  legacy.WithInitialGuess(InitialGuessKind::kCore);
  bool observed = false;
  const auto old_optimizer = [&](auto state, const BasisDigest& id,
                                 std::size_t rank, const auto& orbitals,
                                 Allocator allocator, std::size_t limit,
                                 auto&& iterate) {
    static_assert(std::same_as<std::remove_cvref_t<decltype(orbitals)>,
                               LegacyReferenceProbe>);
    observed = true;
    return SCFKDIIS{}(state, id, rank, orbitals, allocator, limit,
                      std::forward<decltype(iterate)>(iterate));
  };
  const auto result = legacy.RunWithOptimizer(old_optimizer);
  EXPECT_TRUE(observed && result.Report().converged);
  EXPECT_GT(legacy.updates, 0);
  RHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore);
  bool typed_callback = false;
  backend.WithOrbitals(mol, NonrelativisticOneBody{}, 0,
                       [&](const RHF& original) {
                         typed_callback = true;
                         EXPECT_EQ(&original, &backend);
                       });
  EXPECT_TRUE(typed_callback);
  LegacyReferenceModel model;
  const auto mapped = backend.Run(model);
  EXPECT_TRUE(mapped.Report().converged);
  EXPECT_EQ(model.calls, 1);
  EXPECT_NEAR(mapped.Report().energy, result.Report().energy, 1e-12);
}

template <LapackScalar T>
void CheckFrozenRunResult(const SCFResult<T>& expected,
                          const SCFResult<T>& actual) {
  EXPECT_EQ(actual.Identity(), expected.Identity());
  EXPECT_EQ(actual.Frame(), expected.Frame());
  EXPECT_EQ(actual.Report().converged, expected.Report().converged);
  EXPECT_EQ(actual.Report().iterations, expected.Report().iterations);
  EXPECT_EQ(actual.Report().exact_fock_calls,
            expected.Report().exact_fock_calls);
  EXPECT_EQ(actual.Report().initial_guess.exact_fock_calls,
            expected.Report().initial_guess.exact_fock_calls);
  EXPECT_NEAR(actual.Report().energy, expected.Report().energy, 1e-10);
  for (std::size_t h = 0; h < expected.Channels(); ++h) {
    double density_error = 0, fock_error = 0;
    for (std::size_t i = 0; i < expected.Density(h).Size(); ++i) {
      density_error = std::max(
          density_error,
          std::abs(expected.Density(h).Read(i) - actual.Density(h).Read(i)));
      fock_error = std::max(fock_error, std::abs(expected.Fock(h).Read(i) -
                                                 actual.Fock(h).Read(i)));
    }
    EXPECT_LE(density_error, 1e-11);
    EXPECT_LE(fock_error, 1e-10);
  }
}

TEST(Composition, RunPreparationFreezesControlsAndTransfersInitialDensity) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<class Backend>() {
    using T = typename Backend::Scalar;
    Backend baseline(mol), changed(mol);
    baseline.WithInitialGuess(InitialGuessKind::kCore);
    const auto seed = baseline.Run();
    ASSERT_TRUE(seed.Report().converged);
    std::array<DensityView<T>, 2> densities{};
    for (std::size_t h = 0; h < seed.Channels(); ++h) {
      densities[h] = {seed.Frame(), seed.Density(h),
                      DensitySymmetry::kHermitian};
    }
    const auto input = std::span(densities).first(seed.Channels());
    SCFOptions frozen;
    frozen.max_cycles = 3;
    baseline.WithInitialDensity(input).WithOptions(frozen);
    const auto expected = baseline.Run();
    ASSERT_TRUE(expected.Report().converged);
    changed.WithInitialDensity(input).WithOptions(frozen);
    std::size_t calls = 0;
    const auto prepare = [&](const Mole& owned, GtoRequest request,
                             JKAlgorithm algorithm, ExecutionContext& context,
                             std::size_t rhs, auto&& consume) {
      ++calls;
      auto next = frozen;
      next.max_cycles = 1;
      changed.WithOptions(next)
          .WithInitialGuess(InitialGuessKind::kCore)
          .WithJK(JKAlgorithm::kDirect);
      if constexpr (requires { changed.WithInitialSpinMixing(.2); }) {
        changed.WithInitialSpinMixing(.2);
      }
      using I = typename Backend::IntegralScalar;
      const JKPlan<I> plan(owned.View(), request, algorithm,
                           Backend::IntegralStorage(), owned.GetAllocator(),
                           context);
      JKWorkspace<I, T> workspace(plan, rhs, owned.GetAllocator());
      return consume(plan.Frame(), workspace);
    };
    const auto actual = changed.RunWithJK(prepare);
    EXPECT_EQ(calls, 1U);
    CheckFrozenRunResult(expected, actual);
    EXPECT_EQ(changed.LatestResult().Density().data(), actual.Density().data());
    const auto future = changed.Run();
    EXPECT_EQ(future.Report().iterations, 0U);
    EXPECT_EQ(future.Report().exact_fock_calls, 1U);
    CheckFrozenRunResult(expected, actual);
  };
  check.template operator()<RHF>();
  check.template operator()<ComplexRHF>();
  check.template operator()<UHF>();
  check.template operator()<ROHF>();
  check.template operator()<GHF>();
}

TEST(Composition,
     OneBodyPreparationCannotRetargetAnInvocationOrPublishFailure) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(32)
                       .Build();
  RHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore);
  const auto seed = backend.Run();
  ASSERT_TRUE(seed.Report().converged);
  const std::array input{DensityView<double>{seed.Frame(), seed.Density(),
                                             DensitySymmetry::kHermitian}};
  SCFOptions frozen;
  frozen.max_cycles = 3;
  backend.WithInitialDensity(input).WithOptions(frozen);
  const auto expected = backend.Run();
  struct Core : NonrelativisticOneBody {
    RHF* method;
    bool fail;
    void Into(MoleView molecule, GtoRequest request, NDArray<double, 2> s,
              NDArray<double, 2> h, NDArray<double, 2> work,
              Allocator allocator, ExecutionContext& context,
              std::size_t limit) const {
      SCFOptions next;
      next.max_cycles = 1;
      method->WithOptions(next).WithInitialGuess(InitialGuessKind::kCore);
      ArrayRequire(!fail, ArrayErrorCode::kBackend);
      NonrelativisticOneBody::Into(molecule, request, s, h, work, allocator,
                                   context, limit);
    }
  };
  backend.WithInitialDensity(input).WithOptions(frozen);
  const auto actual = backend.Run(Core{{}, &backend, false});
  CheckFrozenRunResult(expected, actual);
  const auto snapshot = backend.LatestResult();
  backend.WithInitialDensity(input).WithOptions(frozen);
  EXPECT_THROW(backend.Run(Core{{}, &backend, true}), ArrayError);
  EXPECT_EQ(backend.LatestResult().Density().data(), snapshot.Density().data());
  CheckFrozenRunResult(expected, snapshot);
  const auto future = backend.Run();
  EXPECT_EQ(future.Report().iterations, 0U);
  EXPECT_EQ(future.Report().exact_fock_calls, 1U);
}

TEST(Composition, DiracPreparationFreezesStagingCorrectionAndOwnedSeed) {
  constexpr DiracOptions physical{.with_ssss = false};
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(64)
                       .Build();
  DHF<physical> baseline(mol), changed(mol);
  SCFOptions frozen;
  frozen.max_cycles = 16;
  const auto configure = [&](auto& method) {
    method.WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(frozen)
        .WithVisscherCorrection()
        .WithCoulombStaging(1);
  };
  configure(baseline);
  const auto seed = baseline.Run();
  ASSERT_TRUE(seed.Report().converged);
  const std::array input{DensityView<std::complex<double>>{
      seed.Frame(), seed.Density(), DensitySymmetry::kHermitian}};
  for (bool seeded : {false, true}) {
    configure(baseline);
    configure(changed);
    if (seeded) {
      baseline.WithInitialDensity(input);
      changed.WithInitialDensity(input);
    }
    const auto expected = baseline.Run();
    ASSERT_TRUE(expected.Report().converged);
    std::size_t calls = 0;
    const auto prepare = [&](const Mole& owned, GtoRequest request,
                             JKAlgorithm algorithm, auto actual_model,
                             ExecutionContext& context, std::size_t rhs,
                             auto&& consume) {
      ++calls;
      auto next = frozen;
      next.max_cycles = 1;
      changed.WithInitialGuess(InitialGuessKind::kCore)
          .WithOptions(next)
          .WithVisscherCorrection(false)
          .WithCoulombStaging(0);
      const RkbJKPlan plan(owned.View(), request, algorithm, actual_model,
                           owned.GetAllocator(), context);
      RkbJKWorkspace workspace(plan, rhs, owned.GetAllocator());
      return consume(plan.Frame(), workspace);
    };
    const auto actual = changed.RunWithJK(prepare);
    EXPECT_EQ(calls, 1U);
    EXPECT_EQ(actual.Report().dirac_preliminary_stages, seeded ? 0U : 1U);
    EXPECT_EQ(actual.Report().dirac_preliminary_iterations,
              expected.Report().dirac_preliminary_iterations);
    EXPECT_TRUE(actual.Report().energy_corrected);
    EXPECT_EQ(actual.Report().energy_correction,
              expected.Report().energy_correction);
    CheckFrozenRunResult(expected, actual);
    const auto future = changed.Run();
    EXPECT_EQ(future.Report().iterations, 0U);
    EXPECT_EQ(future.Report().exact_fock_calls, 1U);
    EXPECT_EQ(future.Report().dirac_preliminary_stages, 0U);
    EXPECT_FALSE(future.Report().energy_corrected);
    CheckFrozenRunResult(expected, actual);
  }
}

struct UserCollinearReference {};
template <>
struct ReferenceTraits<UserCollinearReference> {
  static constexpr bool kValid = true;
  using Species = ElectronSpecies;
  using Constraint = CollinearUnrestricted;
  using Closure = DeterminantClosure<CollinearUnrestricted>;
  using Sectors = std::tuple<UserCollinearReference>;
};

struct UserOpenReference {};
template <>
struct ReferenceTraits<UserOpenReference> : ReferenceTraits<RohfWaveFunction> {
  using Sectors = std::tuple<UserOpenReference>;
};

// No named HF class, duplicated channel metadata, geometry or private options.
template <class W>
class TraitReferenceDriver final
    : public SCFReferenceDriver<TraitReferenceDriver<W>, W, SpatialAo, double> {
  using Base =
      SCFReferenceDriver<TraitReferenceDriver<W>, W, SpatialAo, double>;
  using Constraint = typename ReferenceTraits<W>::Constraint;

 public:
  explicit TraitReferenceDriver(const Mole& molecule) : Base(molecule) {}
  // Preserve the established identity for the same physical variational domain.
  static constexpr std::size_t kIdentity =
      std::same_as<Constraint, HighSpinRohf> ? 3 : 1;
  TraitReferenceDriver& WithSpin(int spin) {
    return this->SetReferenceSpin(spin);
  }
  TraitReferenceDriver& WithInitialSpinMixing(double mixing = std::numbers::pi /
                                                              4)
    requires std::same_as<Constraint, CollinearUnrestricted>
  {
    return this->SetInitialSpinMixing(mixing);
  }
};
using UserReferenceDriver = TraitReferenceDriver<UserCollinearReference>;
using UserOpenDriver = TraitReferenceDriver<UserOpenReference>;

struct InconsistentReferenceClosure {};
template <>
struct ReferenceTraits<InconsistentReferenceClosure>
    : ReferenceTraits<UhfWaveFunction> {
  using Closure = DeterminantClosure<ClosedShell>;
};
struct IncompleteReferenceDriver;
template <class W, class R, class T>
concept CanFormReferenceDriver = requires {
  typename SCFReferenceDriver<IncompleteReferenceDriver, W, R, T>;
};
static_assert(
    CanFormReferenceDriver<UserCollinearReference, SpatialAo, double>);
static_assert(!CanFormReferenceDriver<int, SpatialAo, double>);
static_assert(
    !CanFormReferenceDriver<InconsistentReferenceClosure, SpatialAo, double>);
static_assert(!CanFormReferenceDriver<
              WaveFunction<ProtonSpecies, SlaterDeterminant, SpinPolarized>,
              SpatialAo, double>);
static_assert(
    !CanFormReferenceDriver<RhfWaveFunction, Spinor2C, std::complex<double>>);
static_assert(!CanFormReferenceDriver<GhfWaveFunction, SpatialAo, double>);
static_assert(!CanFormReferenceDriver<RhfWaveFunction, SpatialAo, float>);
static_assert(std::same_as<SCFReferenceOrbitals<UserCollinearReference>,
                           SCFReferenceOrbitals<UhfWaveFunction>>);
static_assert(UserReferenceDriver::kChannels == 2 &&
              UserReferenceDriver::kJKChannels == 2);
static_assert(
    std::same_as<typename UserReferenceDriver::IntegralScalar, double>);

TEST(Composition, ReferenceDriverUsesCustomTraitsAndExistingPhysicalSolvers) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(64)
                       .Build();
  UHF expected(mol);
  UserReferenceDriver actual(mol);
  expected.WithInitialGuess(InitialGuessKind::kCore).WithInitialSpinMixing(.2);
  actual.WithInitialGuess(InitialGuessKind::kCore).WithInitialSpinMixing(.2);
  const auto plain = expected.Run();
  ASSERT_TRUE(plain.Report().converged);
  CheckFrozenRunResult(plain, actual.Run());
  NonrelativisticElectronicHamiltonian h;
  using Group = SymmetrySpec<PointGroupTable<PointGroup::kC2v>>;
  const auto e = Method<decltype(h), UhfWaveFunction, Group>::Bind(h, expected);
  const auto a =
      Method<decltype(h), UserCollinearReference, Group>::Bind(h, actual);
  const auto grouped = e.Run();
  ASSERT_TRUE(grouped.Report().converged);
  CheckFrozenRunResult(grouped, a.Run());
  SCFCIAHOptions options;
  options.start_gradient = 10;
  const auto optimized = expected.RunWithOptimizer(SCFCIAH(options));
  ASSERT_TRUE(optimized.Report().converged);
  EXPECT_GT(optimized.Report().newton_steps, 0U);
  const auto custom = actual.RunWithOptimizer(SCFCIAH(options));
  CheckFrozenRunResult(optimized, custom);
  EXPECT_EQ(custom.Report().newton_hessian_calls,
            optimized.Report().newton_hessian_calls);
  EXPECT_GT(custom.Report().newton_steps, 0U);
}

TEST(Composition, ReferenceDriverKeepsSettingsAndSnapshotsIndependent) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(32)
                       .Build();
  UserReferenceDriver method(mol);
  std::array<double, 8> coefficients{};
  std::array<double, 4> scratch{};
  const SCFStateView<double> state{method.Frame(), 2,  {}, {},
                                   coefficients,   {}, {}};
  const auto filling = UserReferenceDriver::Filling(2, 0);
  const auto apply = [&](const auto& reference, double angle) {
    reference.UpdateOrbitals(state, filling, 2, true,
                             NDArray<double, 2>(scratch, {2, 2}),
                             [&](std::size_t h) {
                               FillInto(state.Coefficients(h), 0.);
                               state.Coefficients(h).At({0, 0}) = 1;
                               state.Coefficients(h).At({1, 1}) = 1;
                             });
    for (std::size_t h = 0; h < 2; ++h) {
      const auto c = state.Coefficients(h);
      const auto sign = h == 0 ? 1. : -1.;
      EXPECT_NEAR(c.At({0, 0}), std::cos(angle), 1e-15);
      EXPECT_NEAR(c.At({1, 1}), std::cos(angle), 1e-15);
      EXPECT_NEAR(c.At({1, 0}), sign * std::sin(angle), 1e-15);
      EXPECT_NEAR(c.At({0, 1}), -sign * std::sin(angle), 1e-15);
    }
  };
  const auto available = method.Molecule().ResourceOwner()->AvailableBytes();
  apply(method.ReferenceOrbitals(), 0);
  method.WithInitialSpinMixing(.3);
  const auto saved = method.ReferenceOrbitals();
  EXPECT_THROW(method.WithInitialSpinMixing(-.1), ArrayError);
  EXPECT_THROW(method.WithInitialSpinMixing(std::numbers::pi / 4 + .01),
               ArrayError);
  EXPECT_THROW(
      method.WithInitialSpinMixing(std::numeric_limits<double>::quiet_NaN()),
      ArrayError);
  EXPECT_THROW(method.WithSpin(2), ArrayError);
  apply(method.ReferenceOrbitals(), .3);
  method.WithInitialSpinMixing(.1);
  apply(method.ReferenceOrbitals(), .1);
  apply(saved, .3);
  method.WithInitialSpinMixing(0).WithSpin(2);
  EXPECT_THROW(method.WithInitialSpinMixing(.2), ArrayError);
  method.WithSpin(0).WithInitialSpinMixing();
  const auto unseeded = method.ReferenceOrbitals();
  apply(unseeded, std::numbers::pi / 4);
  EXPECT_EQ(method.Molecule().ResourceOwner()->AvailableBytes(), available);
  std::array<double, 4> density{1, 0, 0, 0};
  const std::array input{
      DensityView<double>{
          method.Frame(), {density, {2, 2}}, DensitySymmetry::kHermitian},
      DensityView<double>{
          method.Frame(), {density, {2, 2}}, DensitySymmetry::kHermitian}};
  method.WithInitialDensity(input);
  const auto seeded = method.ReferenceOrbitals();
  apply(seeded, 0);
  method.WithInitialGuess(InitialGuessKind::kCore);
  apply(seeded, 0);
  apply(unseeded, std::numbers::pi / 4);
  EXPECT_EQ(method.Molecule().ResourceOwner()->AvailableBytes(), available);
}

TEST(Composition, ReferenceDriverCustomOpenShellKeepsPointGroupRules) {
  const auto mol = Mole::Create()
                       .Atom("Li", 0, 0, 0)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(64)
                       .Build();
  ROHF expected(mol);
  UserOpenDriver actual(mol);
  expected.WithInitialGuess(InitialGuessKind::kCore).WithSpin(1);
  actual.WithInitialGuess(InitialGuessKind::kCore).WithSpin(1);
  NonrelativisticElectronicHamiltonian h;
  using Group = SymmetrySpec<PointGroupTable<PointGroup::kC2v>>;
  const auto e =
      Method<decltype(h), RohfWaveFunction, Group>::Bind(h, expected);
  const auto a = Method<decltype(h), UserOpenReference, Group>::Bind(h, actual);
  const auto baseline = e.Run();
  ASSERT_TRUE(baseline.Report().converged);
  const auto result = a.Run();
  CheckFrozenRunResult(baseline, result);
  const auto tags = result.PointGroupState();
  const auto expected_tags = baseline.PointGroupState();
  EXPECT_EQ(tags.Group(), expected_tags.Group());
  EXPECT_EQ(tags.Convention(), expected_tags.Convention());
  EXPECT_EQ(tags.Rank(), expected_tags.Rank());
  for (std::size_t channel = 0; channel < result.Channels(); ++channel) {
    EXPECT_TRUE(std::ranges::equal(tags.Irreps(channel),
                                   expected_tags.Irreps(channel)));
    EXPECT_TRUE(std::ranges::equal(result.Occupations(channel),
                                   baseline.Occupations(channel)));
  }
  PointGroupSCFRequest partial;
  partial.occupations[0] = std::array<std::size_t, 8>{2};
  EXPECT_THROW(e.WithSymmetry(partial).Run(), ArrayError);
  EXPECT_THROW(a.WithSymmetry(partial).Run(), ArrayError);
  EXPECT_EQ(actual.LatestResult().Density().data(), result.Density().data());
}

struct UserDiracReference {};
template <>
struct ReferenceTraits<UserDiracReference> : ReferenceTraits<GhfWaveFunction> {
  using Sectors = std::tuple<UserDiracReference>;
};
struct UserKramersReference {};
template <>
struct ReferenceTraits<UserKramersReference> : ReferenceTraits<KrWaveFunction> {
  using Sectors = std::tuple<UserKramersReference>;
};

// The extension supplies a reference and constructor, no physical solver.
template <DiracOptions physical = DiracOptions{}>
class UserRkbDriver final
    : public RkbReferenceDriver<UserRkbDriver<physical>, physical,
                                UserDiracReference> {
  using Base =
      RkbReferenceDriver<UserRkbDriver<physical>, physical, UserDiracReference>;

 public:
  explicit UserRkbDriver(const Mole& molecule) : Base(molecule) {}
};
class UserKramersDriver final
    : public KramersReferenceDriver<UserKramersDriver, UserKramersReference> {
 public:
  explicit UserKramersDriver(const Mole& molecule)
      : KramersReferenceDriver(molecule) {}
};

static_assert(CanBindComposition<DiracCompositionH, UserDiracReference,
                                 NoSymmetry, UserRkbDriver<>>);
static_assert(CanBindComposition<DiracCompositionH, UserKramersReference,
                                 NoSymmetry, UserKramersDriver>);
static_assert(!CanBindComposition<BreitCompositionH, UserDiracReference,
                                  NoSymmetry, UserRkbDriver<>>);
static_assert(!CanBindComposition<DiracCompositionH, GhfWaveFunction,
                                  NoSymmetry, UserRkbDriver<>>);
static_assert(!CanBindComposition<DiracCompositionH, UserKramersReference,
                                  NoSymmetry, UserRkbDriver<>>);
static_assert(!DiracCompositionBackend<int, int, DiracOptions{}>::kValid);
static_assert(
    !DiracCompositionBackend<CompositionMetadataOnlyBackend, RhfWaveFunction,
                             DiracOptions{}>::kValid);
static_assert(sizeof(UserRkbDriver<>) == sizeof(DHF<>));
static_assert(sizeof(UserKramersDriver) == sizeof(KRHF));

template <class W>
concept CanFormRkbDriver = requires {
  typename RkbReferenceDriver<IncompleteReferenceDriver, DiracOptions{}, W>;
};
template <class W>
concept CanFormKramersDriver =
    requires { typename KramersReferenceDriver<IncompleteReferenceDriver, W>; };
static_assert(CanFormRkbDriver<UserDiracReference>);
static_assert(!CanFormRkbDriver<UserKramersReference>);
static_assert(!CanFormRkbDriver<InconsistentReferenceClosure>);
static_assert(!CanFormRkbDriver<int>);
static_assert(CanFormKramersDriver<UserKramersReference>);
static_assert(!CanFormKramersDriver<UserDiracReference>);
static_assert(!CanFormKramersDriver<RhfWaveFunction>);
static_assert(!CanFormKramersDriver<int>);

TEST(Composition, RelativisticReferenceDriversUseUnregisteredPhysicalSolvers) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(96)
                       .Build();
  const auto check = [&]<DiracInteraction interaction>() {
    constexpr DiracOptions physical{.interaction = interaction};
    const auto h = [&] {
      const auto core = OneBody<ElectronSpecies, DiracModel<>>{.7};
      const auto coulomb = SameSpeciesCoulomb<ElectronSpecies>{.8};
      if constexpr (interaction == DiracInteraction::kCoulomb) {
        return Hamiltonian{core, coulomb, ClampedNucleiEnergy{},
                           ScalarEnergy{.125}};
      } else if constexpr (interaction == DiracInteraction::kGaunt) {
        return Hamiltonian{core, coulomb, GauntInteraction{.35},
                           ClampedNucleiEnergy{}, ScalarEnergy{.125}};
      } else {
        return Hamiltonian{core, coulomb, BreitInteraction{.35},
                           ClampedNucleiEnergy{}, ScalarEnergy{.125}};
      }
    }();
    DHF<physical> expected(mol);
    UserRkbDriver<physical> actual(mol);
    expected.WithInitialGuess(InitialGuessKind::kCore).WithCoulombStaging(8);
    actual.WithInitialGuess(InitialGuessKind::kCore).WithCoulombStaging(8);
    const auto before = Method<decltype(h), GhfWaveFunction>::Bind(h, expected);
    const auto after = Method<decltype(h), UserDiracReference>::Bind(h, actual);
    const auto reference = before.Run(), result = after.Run();
    ASSERT_TRUE(result.Report().converged);
    CheckFrozenRunResult(reference, result);
    EXPECT_EQ(result.Bytes(), reference.Bytes());
    EXPECT_EQ(result.Frame().layout, AOFrameLayout::kRkb);
    EXPECT_GT(result.Report().dirac_preliminary_stages, 0U);
    if constexpr (interaction == DiracInteraction::kCoulomb) {
      expected.WithCoulombStaging(0);
      actual.WithCoulombStaging(0);
      const auto a = before.RunWithOptimizer(SCFCIAH{});
      const auto b = after.RunWithOptimizer(SCFCIAH{});
      CheckFrozenRunResult(a, b);
      EXPECT_GT(b.Report().newton_steps, 0U);
    }
#ifdef AUTOQC_USE_ZQUATEV
    KRHF paired_expected(mol);
    UserKramersDriver paired_actual(mol);
    paired_expected.WithInitialGuess(InitialGuessKind::kCore);
    paired_actual.WithInitialGuess(InitialGuessKind::kCore);
    const auto paired_before =
        Method<decltype(h), KrWaveFunction>::Bind(h, paired_expected);
    const auto paired_after =
        Method<decltype(h), UserKramersReference>::Bind(h, paired_actual);
    const auto paired_reference = paired_before.Run(),
               paired_result = paired_after.Run();
    ASSERT_TRUE(paired_result.Report().converged);
    CheckFrozenRunResult(paired_reference, paired_result);
    EXPECT_EQ(paired_result.Bytes(), paired_reference.Bytes());
    EXPECT_EQ(paired_result.Frame(), result.Frame());
    if constexpr (interaction == DiracInteraction::kCoulomb) {
      const auto a = paired_before.RunWithOptimizer(SCFCIAH{});
      const auto b = paired_after.RunWithOptimizer(SCFCIAH{});
      CheckFrozenRunResult(a, b);
      EXPECT_GT(b.Report().newton_steps, 0U);
    }
#endif
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
#ifdef AUTOQC_USE_ZQUATEV
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  KRHF expected(mol);
  UserKramersDriver actual(mol);
  expected.WithInitialGuess(InitialGuessKind::kCore);
  actual.WithInitialGuess(InitialGuessKind::kCore);
  const auto before =
      Method<decltype(h), KrWaveFunction>::Bind(h, expected).Run();
  const auto after =
      Method<decltype(h), UserKramersReference>::Bind(h, actual).Run();
  ASSERT_TRUE(after.Report().converged);
  CheckFrozenRunResult(before, after);
  EXPECT_EQ(after.Frame().layout, AOFrameLayout::kNative);
  EXPECT_EQ(after.Frame().dimension, mol.NumAOs(AoRepresentation::kSpinor));
#endif
}

TEST(Composition, RelativisticReferenceDriversPreserveFailuresAndResultLease) {
  using C = std::complex<double>;
  const auto result = [] {
    const auto mol = Mole::Create()
                         .Atom("He", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .Charge(1)
                         .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                         .MaxMemory(64)
                         .Build();
    UserRkbDriver<> actual(mol);
    actual.WithInitialGuess(InitialGuessKind::kCore);
    DiracCompositionH h;
    const auto bound =
        Method<DiracCompositionH, UserDiracReference>::Bind(h, actual);
    auto result = bound.Run();
    EXPECT_TRUE(result.Report().converged);
    const auto available = mol.ResourceOwner()->AvailableBytes();
    bool consumed = false;
    EXPECT_THROW(
        bound.WithResponse(
            result, [&](const auto&, std::size_t) { consumed = true; }, 1),
        ArrayError);
    EXPECT_FALSE(consumed);
    EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
    std::get<0>(h.terms).scale = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(bound.Run(), ArrayError);
    EXPECT_EQ(actual.LatestResult().Density().data(), result.Density().data());
    EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
    return result;
  }();
  EXPECT_TRUE(result.Report().converged);
  EXPECT_TRUE(std::isfinite(std::abs(result.Density().Read(0))));
  EXPECT_TRUE(std::isfinite(std::abs(result.Fock().Read(0))));
  const auto n = result.Frame().dimension;
  EXPECT_EQ(result.Frame().layout, AOFrameLayout::kRkb);
  EXPECT_EQ(result.Density().Size(), n * n);
  static_assert(std::same_as<typename UserRkbDriver<>::Scalar, C>);
}

TEST(Composition, DefaultDiracTermsMatchExistingOneBodyAndPhysicalOptions) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<DiracOptions physical>() {
    using H = decltype(MakeDiracElectronicHamiltonian<physical>());
    using Model = DefaultDiracModel<UserDiracReference, physical>;
    static_assert(DiracCompositionConfiguration<H>::kOptions == physical);
    static_assert(DiracSCFModel<Model, physical>);
    static_assert(sizeof(Model) == sizeof(void*));
    const Model model;
    const DiracHamiltonian<physical> original;
    const auto frame = model.MakeFrame(mol.View());
    ASSERT_EQ(frame.dimension, 8U);
    EXPECT_EQ(frame, original.MakeFrame(mol.View()));
    EXPECT_NE(model.Identity(frame.identity), frame.identity);
    if constexpr (physical != DiracOptions{}) {
      const DefaultDiracModel<UserDiracReference, DiracOptions{}> dc;
      EXPECT_NE(model.Identity(BasisDigest{}), dc.Identity(BasisDigest{}));
    }
    EXPECT_EQ(
        model.CouplingCoefficients(),
        (std::array{
            1., physical.interaction == DiracInteraction::kCoulomb ? 0. : 1.}));
    EXPECT_EQ(model.ClassicalEnergy(mol.View()), NuclearRepulsion(mol.View()));
    std::array<C, 64> s{}, h{}, expected_s{}, expected_h{}, scratch{};
    Runtime runtime;
    ExecutionContext context(runtime);
    GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                       AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    original.Into(mol.View(), request, {expected_s, {8, 8}},
                  {expected_h, {8, 8}}, {scratch, {8, 8}}, mol.GetAllocator(),
                  context, mol.MaxMemoryBytes());
    model.Into(mol.View(), request, {s, {8, 8}}, {h, {8, 8}}, {scratch, {8, 8}},
               mol.GetAllocator(), context, mol.MaxMemoryBytes());
    for (std::size_t i = 0; i < 64; ++i) {
      EXPECT_NEAR(std::abs(s[i] - expected_s[i]), 0., 1e-13);
      EXPECT_NEAR(std::abs(h[i] - expected_h[i]), 0., 1e-13);
    }
    const auto saved_s = s, saved_h = h;
    EXPECT_THROW(model.Into(mol.View(), request, {s, {8, 8}}, {s, {8, 8}},
                            {scratch, {8, 8}}, mol.GetAllocator(), context,
                            mol.MaxMemoryBytes()),
                 ArrayError);
    EXPECT_EQ(s, saved_s);
    EXPECT_EQ(h, saved_h);
    context.Close();
    runtime.Shutdown();
  };
  check.template operator()<DiracOptions{}>();
  check.template
  operator()<DiracOptions{.interaction = DiracInteraction::kGaunt}>();
  check.template
  operator()<DiracOptions{.interaction = DiracInteraction::kBreit}>();
  check.template
  operator()<DiracOptions{.light_speed = 90, .with_ssss = false}>();
  check
      .template operator()<DiracOptions{.light_speed = 90,
                                        .interaction = DiracInteraction::kGaunt,
                                        .with_ssss = false}>();
  check
      .template operator()<DiracOptions{.light_speed = 90,
                                        .interaction = DiracInteraction::kBreit,
                                        .with_ssss = false}>();
}

TEST(Composition, DefaultDiracRunsShareTermPreparationResponseAndLegacyJK) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(96)
                       .Build();
  const auto check = [&]<DiracOptions physical>() {
    DHF<physical> method(mol);
    method.WithInitialGuess(InitialGuessKind::kCore).WithCoulombStaging(8);
    if constexpr (!physical.with_ssss) {
      method.WithVisscherCorrection();
    }
    const DefaultDiracModel<GhfWaveFunction, physical> model;
    const auto before = method.Run(), after = method.Run(model);
    ASSERT_TRUE(before.Report().converged);
    ASSERT_TRUE(after.Report().converged);
    EXPECT_EQ(after.Identity(), model.Identity(method.Identity()));
    EXPECT_NE(before.Identity(), after.Identity());
    EXPECT_NEAR(before.Report().energy, after.Report().energy, 1e-10);
    EXPECT_EQ(before.Report().iterations, after.Report().iterations);
    EXPECT_EQ(before.Report().exact_fock_calls,
              after.Report().exact_fock_calls);
    for (std::size_t i = 0; i < before.Density().Size(); ++i) {
      EXPECT_NEAR(std::abs(before.Density().Read(i) - after.Density().Read(i)),
                  0., 1e-11);
      EXPECT_NEAR(std::abs(before.Fock().Read(i) - after.Fock().Read(i)), 0.,
                  1e-10);
    }
    EXPECT_EQ(before.Identity(), method.Identity());
    EXPECT_EQ(before.Bytes(), after.Bytes());
    EXPECT_EQ(before.Report().dirac_preliminary_stages,
              after.Report().dirac_preliminary_stages);
    EXPECT_EQ(before.Report().energy_corrected, !physical.with_ssss);
    std::array<C, 64> default_values{}, explicit_values{};
    const NDArray<const C, 3> density(before.Density().Storage(), {1, 8, 8},
                                      {64, 8, 1}, before.Density().Origin());
    method.WithResponse(before, [&](const auto& response, std::size_t) {
      response(before.Frame(), density,
               NDArray<C, 3>(default_values, {1, 8, 8}));
    });
    EXPECT_EQ(method.WithResponse(
                  after,
                  [&](const auto& response, std::size_t) {
                    response(after.Frame(), density,
                             NDArray<C, 3>(explicit_values, {1, 8, 8}));
                    return 7;
                  },
                  kMaxAllocation, model),
              7);
    for (std::size_t i = 0; i < 64; ++i) {
      EXPECT_NEAR(std::abs(default_values[i] - explicit_values[i]), 0., 1e-12);
      EXPECT_NEAR(std::abs(default_values[i] - before.Fock().Read(i) +
                           before.Hcore().Read(i)),
                  0., 1e-10);
    }
    int mismatched_calls = 0;
    const auto mismatched = [&](const auto&, std::size_t) {
      ++mismatched_calls;
    };
    EXPECT_THROW(method.WithResponse(before, mismatched, kMaxAllocation, model),
                 ArrayError);
    EXPECT_THROW(method.WithResponse(after, mismatched), ArrayError);
    EXPECT_EQ(mismatched_calls, 0);
    const auto available = mol.ResourceOwner()->AvailableBytes();
    bool consumed = false;
    EXPECT_THROW(
        method.WithResponse(
            before, [&](const auto&, std::size_t) { consumed = true; }, 1),
        ArrayError);
    EXPECT_FALSE(consumed);
    EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
    if constexpr (physical == DiracOptions{}) {
      std::size_t prepared = 0;
      const auto prepare = [&](const Mole& owned, GtoRequest request,
                               JKAlgorithm algorithm, auto actual,
                               ExecutionContext& context, std::size_t rhs,
                               auto&& consume) {
        static_assert(std::same_as<decltype(actual), RkbHamiltonian<physical>>);
        ++prepared;
        const RkbJKPlan plan(owned.View(), request, algorithm, actual,
                             owned.GetAllocator(), context);
        RkbJKWorkspace workspace(plan, rhs, owned.GetAllocator());
        return consume(plan.Frame(), workspace);
      };
      const auto custom = method.RunWithJK(prepare);
      EXPECT_EQ(prepared, 1U);
      CheckFrozenRunResult(before, custom);
      method.WithCoulombStaging(0);
      const auto native = method.RunWithOptimizer(SCFCIAH{});
      const auto composed = method.RunWithOptimizer(SCFCIAH{}, model);
      EXPECT_EQ(composed.Identity(), model.Identity(method.Identity()));
      EXPECT_NEAR(native.Report().energy, composed.Report().energy, 1e-10);
      EXPECT_EQ(native.Report().newton_steps, composed.Report().newton_steps);
      EXPECT_GT(composed.Report().newton_steps, 0U);
    }
  };
  check.template operator()<DiracOptions{}>();
  check.template
  operator()<DiracOptions{.interaction = DiracInteraction::kGaunt}>();
  check.template
  operator()<DiracOptions{.interaction = DiracInteraction::kBreit}>();
  check.template operator()<DiracOptions{.with_ssss = false}>();
}

template <class S, class R, class T>
concept CanFormCompositionSpace = requires { typename AoSpace<S, R, T>; };

TEST(Composition, TypedSpacesKeepActualFramesAndRejectIncompatibleSectors) {
  using C = std::complex<double>;
  using Spatial = AoSpace<ElectronSpecies, SpatialAo, double>;
  using Complex = AoSpace<ElectronSpecies, SpatialAo, C>;
  using Native = AoSpace<ElectronSpecies, Spinor2C, C>;
  using Four = AoSpace<ElectronSpecies, Rkb4C, C>;
  using Proton = AoSpace<ProtonSpecies, SpatialAo, double>;
  using ProtonReference =
      WaveFunction<ProtonSpecies, SlaterDeterminant, SpinPolarized>;
  struct BadScalarBackend {
    using WaveFunctionType = GhfWaveFunction;
    using CoulombRepresentation = Spinor2C;
    using Scalar = double;
  };
  static_assert(!ElectronicCompositionCompatible<
                GhfWaveFunction, BadScalarBackend,
                OneBody<ElectronSpecies, NonrelativisticModel>>());
  static_assert(SpaceTraits<Spatial>::kValid && SpaceTraits<Proton>::kValid);
  static_assert(!SpaceTraits<int>::kValid);
  static_assert(!CanFormCompositionSpace<ElectronSpecies, Spinor2C, double>);
  static_assert(!CanFormCompositionSpace<ElectronSpecies, Rkb4C, double>);
  static_assert(LocalSectorCompatible<RhfWaveFunction, Spatial>() &&
                LocalSectorCompatible<RhfWaveFunction, Complex>() &&
                LocalSectorCompatible<GhfWaveFunction, Complex>() &&
                LocalSectorCompatible<GhfWaveFunction, Native>() &&
                LocalSectorCompatible<KrWaveFunction, Four>() &&
                LocalSectorCompatible<ProtonReference, Proton>());
  static_assert(!LocalSectorCompatible<RhfWaveFunction, Native>() &&
                !LocalSectorCompatible<GhfWaveFunction, Spatial>() &&
                !LocalSectorCompatible<KrWaveFunction, Complex>() &&
                !LocalSectorCompatible<RhfWaveFunction, Proton>() &&
                !LocalSectorCompatible<ProtonReference, Spatial>());
  const auto mol =
      Mole::Create().Atom("O", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto spatial = Spatial::FromMolecule(mol.View());
  const auto native = Native::FromMolecule(mol.View());
  const auto four =
      Four::FromMolecule(mol.View(), AoRepresentation::kSpinor, 1. / 182);
  EXPECT_EQ(spatial.Frame(),
            MakeAOFrame(mol.View(), AoRepresentation::kSpherical));
  EXPECT_EQ(native.Frame(), MakeAOFrame(mol.View(), AoRepresentation::kSpinor));
  EXPECT_EQ(four.Frame(), MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                                      AOFrameLayout::kRkb, 1. / 182));
  EXPECT_EQ(native.Frame().dimension, 2 * spatial.Frame().dimension);
  EXPECT_EQ(four.Frame().dimension, 2 * native.Frame().dimension);
  EXPECT_NO_THROW(spatial.Validate(mol.View()));
  EXPECT_NO_THROW(four.Validate(mol.View()));
  auto wrong = spatial.Frame();
  wrong.identity[0] ^= 1;
  EXPECT_THROW(Spatial(wrong).Validate(mol.View()), ArrayError);
  EXPECT_THROW((Native(four.Frame())), ArrayError);
  EXPECT_THROW((Four(native.Frame())), ArrayError);
  wrong = native.Frame();
  ++wrong.dimension;
  EXPECT_THROW((Native(wrong)), ArrayError);
  wrong = four.Frame();
  wrong.small_component_scale = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW((Four(wrong)), ArrayError);
}

TEST(Composition, SpacePreparationUsesExplicitScratchAndPreservesViewBounds) {
  using C = std::complex<double>;
  using Direct = SCFSpaceBinding<RhfWaveFunction,
                                 AoSpace<ElectronSpecies, SpatialAo, double>>;
  using Complex =
      SCFSpaceBinding<RhfWaveFunction, AoSpace<ElectronSpecies, SpatialAo, C>>;
  using Stacked =
      SCFSpaceBinding<GhfWaveFunction, AoSpace<ElectronSpecies, SpatialAo, C>>;
  const auto owner = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .Basis("sto-3g")
                         .Build();
  BudgetAllocator tracked(owner.GetAllocator());
  const auto view = owner.View();
  const Mole mol(view.assignments, view.bases, view.centers, view.charge,
                 LengthUnit::kBohr, tracked.GetAllocator());
  std::size_t calls = 0;
  const auto build = [&](auto s, auto h, auto work) {
    ++calls;
    EXPECT_EQ(s.shape()[0], 2);
    EXPECT_EQ(h.shape()[0], 2);
    EXPECT_EQ(work.shape()[0], 2);
    for (std::size_t i = 0; i < 4; ++i) {
      s.data()[i] = 1. + .125 * static_cast<double>(i);
      h.data()[i] = -2. + .25 * static_cast<double>(i);
    }
  };
  std::array<double, 4> s{}, h{}, work{};
  auto before = tracked.Stats();
  Direct::OneBodyInto(build, mol, {s, {2, 2}}, {h, {2, 2}}, {work, {2, 2}});
  EXPECT_EQ(tracked.Stats().allocations, before.allocations);
  std::array<C, 4> cs{}, ch{};
  before = tracked.Stats();
  Complex::OneBodyInto(build, mol, {cs, {2, 2}}, {ch, {2, 2}}, {});
  EXPECT_EQ(tracked.Stats().allocations, before.allocations + 1);
  EXPECT_EQ(tracked.Stats().live_bytes, before.live_bytes);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(cs[i], C(s[i]));
    EXPECT_EQ(ch[i], C(h[i]));
  }
  constexpr C kSentinel(-91, 17);
  std::array<C, 40> ss{}, sh{};
  ss.fill(kSentinel);
  sh.fill(kSentinel);
  const NDArray<C, 2> out_s(ss, {4, 4}, {6, 1}, 3),
      out_h(sh, {4, 4}, {6, 1}, 3);
  before = tracked.Stats();
  Stacked::OneBodyInto(build, mol, out_s, out_h, {});
  EXPECT_EQ(tracked.Stats().allocations, before.allocations + 1);
  EXPECT_EQ(tracked.Stats().live_bytes, before.live_bytes);
  EXPECT_EQ(calls, 3);
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      EXPECT_EQ(out_s.At({i, j}),
                i / 2 == j / 2 ? C(s[2 * (i % 2) + j % 2]) : C{});
      EXPECT_EQ(out_h.At({i, j}),
                i / 2 == j / 2 ? C(h[2 * (i % 2) + j % 2]) : C{});
    }
  }
  for (std::size_t i = 0; i < ss.size(); ++i) {
    if (i < 3 || (i - 3) / 6 >= 4 || (i - 3) % 6 >= 4) {
      EXPECT_EQ(ss[i], kSentinel);
      EXPECT_EQ(sh[i], kSentinel);
    }
  }
  const auto saved = ss;
  EXPECT_THROW(Stacked::OneBodyInto(build, mol, out_s, out_s, {}), ArrayError);
  EXPECT_EQ(ss, saved);
  EXPECT_EQ(calls, 3);
}

TEST(Composition, IndependentSpinStackedNameUsesTheSharedSpacePreparation) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, 1.43, 1.11)
                       .Atom("H", 0, -1.43, 1.11)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  const auto result = [&] {
    StackedSpaceProbe backend(mol);
    GHF original(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore);
    original.WithInitialGuess(InitialGuessKind::kCore);
    EXPECT_EQ(backend.Frame(), original.Frame());
    EXPECT_EQ(backend.IntegralFrame(mol.View()),
              GHF::IntegralFrame(mol.View()));
    const auto expected = original.Run();
    const auto actual = backend.Run();
    EXPECT_TRUE(expected.Report().converged && actual.Report().converged);
    EXPECT_DOUBLE_EQ(actual.Report().energy, expected.Report().energy);
    for (const auto& pair : {std::pair{actual.Overlap(), expected.Overlap()},
                             std::pair{actual.Hcore(), expected.Hcore()},
                             std::pair{actual.Density(), expected.Density()},
                             std::pair{actual.Fock(), expected.Fock()}}) {
      for (std::size_t i = 0; i < pair.first.Size(); ++i) {
        EXPECT_EQ(pair.first.data()[i], pair.second.data()[i]);
      }
    }
    return actual;
  }();
  EXPECT_TRUE(result.Report().converged);
  EXPECT_EQ(result.Frame().layout, AOFrameLayout::kSpinStacked);
  EXPECT_EQ(result.Frame().dimension,
            2 * mol.NumAOs(AoRepresentation::kSpherical));
}

TEST(Composition, ReferenceFillingComesFromWaveFunctionAndKeepsFailureCodes) {
  using Closed = SCFReferenceOrbitals<RhfWaveFunction>;
  using Collinear = SCFReferenceOrbitals<UhfWaveFunction>;
  using Common = SCFReferenceOrbitals<RohfWaveFunction>;
  using General = SCFReferenceOrbitals<GhfWaveFunction>;
  using Kramers = SCFReferenceOrbitals<KrWaveFunction>;
  static_assert(Closed::kChannels == 1 && Collinear::kChannels == 2 &&
                Common::kChannels == 2 && General::kChannels == 1);
  EXPECT_EQ(Closed::Filling(0, 0)[0].count, 0);
  EXPECT_EQ(Closed::Filling(6, 0)[0].count, 3);
  EXPECT_EQ(Closed::Filling(6, 0)[0].weight, 2);
  for (int spin : {-3, -1, 1, 3}) {
    const auto filling = Common::Filling(3, spin);
    EXPECT_EQ(filling[0].count + filling[1].count, 3);
    EXPECT_EQ(
        static_cast<int>(filling[0].count) - static_cast<int>(filling[1].count),
        spin);
    EXPECT_EQ(Collinear::Filling(3, spin)[0].count, filling[0].count);
    EXPECT_EQ(filling[0].first, 0);
    EXPECT_EQ(filling[0].weight, 1);
  }
  if constexpr (sizeof(std::size_t) >= sizeof(std::int64_t)) {
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    EXPECT_EQ(Collinear::Filling(maximum, maximum)[0].count,
              static_cast<std::size_t>(maximum));
    EXPECT_EQ(Collinear::Filling(maximum, -maximum)[1].count,
              static_cast<std::size_t>(maximum));
  }
  EXPECT_EQ(General::Filling(3, 1)[0].count, 3);
  EXPECT_EQ(Kramers::Filling(4, 0)[0].weight, 1);
  const auto reject = [](auto&& operation, ArrayErrorCode code) {
    try {
      operation();
      FAIL() << "Invalid reference filling accepted";
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), code);
    }
  };
  reject([] { (void)Closed::Filling(3, 0); }, ArrayErrorCode::kNumeric);
  reject([] { (void)Closed::Filling(2, 2); }, ArrayErrorCode::kNumeric);
  reject([] { (void)Collinear::Filling(3, 0); }, ArrayErrorCode::kNumeric);
  reject([] { (void)Common::Filling(3, 5); }, ArrayErrorCode::kNumeric);
  reject([] { (void)General::Filling(-1, 0); }, ArrayErrorCode::kNumeric);
  reject([] { (void)Kramers::Filling(3, 0); }, ArrayErrorCode::kShape);
  reject([] { (void)Kramers::Filling(4, 2); }, ArrayErrorCode::kShape);
}

TEST(Composition, LocalReferenceBindingKeepsSpinBlocksStrideAndConjugation) {
  using C = std::complex<double>;
  using Stacked = SCFReferenceBinding<GhfWaveFunction, SpatialAo>;
  using Native = SCFReferenceBinding<GhfWaveFunction, Spinor2C>;
  using Four = SCFReferenceBinding<GhfWaveFunction, Rkb4C>;
  static_assert(Stacked::kJKChannels == 4 && Native::kJKChannels == 1 &&
                Four::kJKChannels == 1);
  std::array<C, 16> values{};
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = C(static_cast<double>(i), .25 + static_cast<double>(i));
  }
  const NDArray<const C, 3> density(values, {1, 4, 4}, {16, -4, 1}, 12, true);
  const auto native = Native::DensityBlock(density, 0);
  const auto four = Four::DensityBlock(density, 0);
  for (std::size_t block = 0; block < 4; ++block) {
    const auto view = Stacked::DensityBlock(density, block);
    EXPECT_TRUE(view.IsConjugated());
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        const auto row = 2 * (block / 2) + i;
        const auto column = 2 * (block % 2) + j;
        const auto expected = std::conj(values[12 - 4 * row + column]);
        EXPECT_EQ(view.At({i, j}), expected);
        EXPECT_EQ(native.At({row, column}), expected);
        EXPECT_EQ(four.At({row, column}), expected);
      }
    }
  }
}

TEST(Composition, IndependentReferenceNameUsesCommonOrbitalsAndSMH) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, 1.43, 1.11)
                       .Atom("H", 0, -1.43, 1.11)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .Build();
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  for (int spin : {1, -1}) {
    CommonOrbitalReferenceProbe backend(mol);
    ROHF original(mol);
    backend.WithSpin(spin).WithOptions(options).WithInitialGuess(
        InitialGuessKind::kCore);
    original.WithSpin(spin).WithOptions(options).WithInitialGuess(
        InitialGuessKind::kCore);
    const auto expected = original.Run();
    const auto actual = backend.Run();
    ASSERT_TRUE(expected.Report().converged && actual.Report().converged);
    EXPECT_DOUBLE_EQ(actual.Report().energy, expected.Report().energy);
    EXPECT_EQ(backend.OrbitalGroup(0), backend.OrbitalGroup(1));
    for (std::size_t h = 0; h < 2; ++h) {
      for (std::size_t i = 0; i < actual.Density(h).Size(); ++i) {
        EXPECT_EQ(actual.Density(h).data()[i], expected.Density(h).data()[i]);
        EXPECT_EQ(actual.Fock(h).data()[i], expected.Fock(h).data()[i]);
        EXPECT_EQ(actual.Coefficients(0).data()[i],
                  actual.Coefficients(1).data()[i]);
      }
    }
    const auto micro = backend.RunWithSMH({}, NonrelativisticOneBody{}, 0);
    EXPECT_TRUE(micro.Report().converged);
    EXPECT_GT(micro.Report().smh_calls, 0);
    EXPECT_NEAR(micro.Report().energy, expected.Report().energy, 1e-10);
  }
}

TEST(Composition,
     NativeDefaultExecutesCanonicalOperatorBindingAndKeepsIdentity) {
  static_assert(
      std::same_as<DefaultElectronicModel<RhfWaveFunction>::HamiltonianType,
                   NonrelativisticElectronicHamiltonian>);
  static_assert(
      std::same_as<DefaultElectronicModel<UhfWaveFunction>::WaveFunctionType,
                   UhfWaveFunction>);
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .Build();
  const auto result = [&] {
    DefaultCompositionProbe backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore);
    const auto native = backend.Run();
    EXPECT_TRUE(backend.prepared_default);
    EXPECT_TRUE(native.Report().converged);
    EXPECT_EQ(native.Identity(), backend.Identity());
    backend.prepared_default = false;
    const auto legacy = backend.Run(NonrelativisticOneBody{});
    EXPECT_TRUE(backend.prepared_default);
    EXPECT_EQ(legacy.Identity(), native.Identity());
    EXPECT_DOUBLE_EQ(legacy.Report().energy, native.Report().energy);
    backend.prepared_default = false;
    const auto optimized_entry = backend.RunWithOptimizer(nullptr);
    EXPECT_TRUE(backend.prepared_default);
    EXPECT_EQ(optimized_entry.Identity(), native.Identity());
    CompositionH shifted;
    std::get<3>(shifted.terms).value = .125;
    const auto explicit_result =
        Method<CompositionH, RhfWaveFunction>::Bind(shifted, backend).Run();
    EXPECT_FALSE(backend.prepared_default);
    EXPECT_NEAR(explicit_result.Report().energy, native.Report().energy + .125,
                1e-12);
    EXPECT_NE(explicit_result.Identity(), native.Identity());
    EXPECT_EQ(backend.LatestResult().Identity(), explicit_result.Identity());
    return native;
  }();
  EXPECT_TRUE(result.Report().converged);
  EXPECT_NEAR(result.Report().electrons, 2., 1e-12);
  EXPECT_LT(result.Report().gradient_norm, 1e-8);
  EXPECT_EQ(result.Density().shape()[0],
            mol.NumAOs(AoRepresentation::kSpherical));
}

TEST(Composition, LoweredLegacyOneBodyKeepsCartesianAndSphericalContracts) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/cc-pvdz.1.nw")
                       .Build();
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kCartesian), 15);
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kSpherical), 14);
  Runtime runtime;
  ExecutionContext context(runtime);
  for (const auto representation :
       {AoRepresentation::kCartesian, AoRepresentation::kSpherical}) {
    const auto n = mol.NumAOs(representation);
    std::array<double, 15UZ * 15> s{}, h{}, work{}, expected_s{}, expected_h{};
    const NDArray<double, 2> overlap(s, {n, n}), core(h, {n, n}),
        scratch(work, {n, n}), reference_s(expected_s, {n, n}),
        reference_h(expected_h, {n, n});
    GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                       representation);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    NonrelativisticOneBody{}.Into(mol.View(), request, overlap, core, scratch,
                                  mol.GetAllocator(), context,
                                  mol.MaxMemoryBytes());
    {
      const GtoPlan plan(request, mol.View(), GtoSymmetry::kS1,
                         mol.GetAllocator(), mol.MaxMemoryBytes());
      plan.Into(mol.View(), reference_s.AsDynamic(), mol.GetAllocator(),
                context);
    }
    NonrelativisticCoreInto(mol.View(), request, reference_h, scratch,
                            mol.GetAllocator(), context, mol.MaxMemoryBytes());
    for (std::size_t i = 0; i < n * n; ++i) {
      EXPECT_NEAR(s[i], expected_s[i], 1e-12);
      EXPECT_NEAR(h[i], expected_h[i], 1e-12);
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(Composition, NoSymmetryMatchesNativeMethodsAndOwnsReturnedResult) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .Build();
  const CompositionH h{};
  const auto check = [&]<class Backend>() {
    Backend backend(mol);
    backend.WithBackend(GtoBackend::kLibcint);
    const auto before = backend.Run();
    const auto bound =
        Method<const CompositionH, typename Backend::WaveFunctionType>::Bind(
            h, backend);
    const auto after = bound.Run();
    ASSERT_TRUE(after.Report().converged);
    EXPECT_NEAR(after.Report().energy, before.Report().energy, 1e-12);
    EXPECT_NEAR(after.Report().electrons, 2., 1e-12);
    EXPECT_LT(after.Report().gradient_norm, 1e-8);
    EXPECT_NE(after.Identity(), before.Identity());
  };
  check.template operator()<RHF>();
  check.template operator()<ComplexRHF>();
  check.template operator()<UHF>();
  check.template operator()<ROHF>();
  check.template operator()<GHF>();
  const auto result = [&] {
    RHF backend(mol);
    CompositionH local{};
    return Method<CompositionH, RhfWaveFunction>::Bind(local, backend).Run();
  }();
  EXPECT_TRUE(result.Report().converged);
  EXPECT_NEAR(result.Report().energy, -1.1167143251757512, 1e-10);
}

TEST(Composition, CustomPotentialAndScalarHaveAnalyticEnergyAndTwoSolvers) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, 1.43, 1.11)
                       .Atom("H", 0, -1.43, 1.11)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .Build();
  RHF backend(mol);
  SCFOptions controls;
  controls.energy_tolerance = 1e-12;
  controls.gradient_tolerance = 1e-9;
  controls.density_tolerance = 1e-9;
  backend.WithOptions(controls);
  const auto before = backend.Run();
  std::array<double, 49> potential{};
  for (std::size_t i = 0; i < 7; ++i) {
    for (std::size_t j = 0; j < 7; ++j) {
      potential[7 * i + j] = .2 * before.Overlap().At({i, j});
    }
  }
  auto h = Hamiltonian{
      OneBody<ElectronSpecies, NonrelativisticModel>{},
      SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{},
      ScalarEnergy{.125},
      CompositionPotential{before.Frame(),
                           NDArray<const double, 2>(potential, {7, 7}), 1}};
  auto problem = Method<decltype(h), RhfWaveFunction>::Bind(h, backend);
  for (bool soscf : {false, true}) {
    auto options = controls;
    if (soscf) {
      options.soscf = SOSCFOptions{};
      options.soscf->start_gradient = 10;
    }
    backend.WithOptions(options);
    const auto result = problem.Run();
    ASSERT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy,
                before.Report().energy + .2 * before.Report().electrons + .125,
                1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-8);
    EXPECT_FALSE(result.Report().energy_corrected);
    if (soscf) {
      EXPECT_GT(result.Report().soscf_steps, 0U);
    }
  }
  const auto identity = backend.LatestResult().Identity();
  std::get<CompositionPotential>(h.terms).frame.identity[0] ^= 1;
  EXPECT_THROW(problem.Run(), ArrayError);
  EXPECT_EQ(backend.LatestResult().Identity(), identity);
}

template <class Check>
void ForEachCompositionConvergenceModel(Check&& check) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(96)
                       .Build();
  const auto spatial =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{.7},
                  SameSpeciesCoulomb<ElectronSpecies>{.8},
                  ClampedNucleiEnergy{}, ScalarEnergy{.125}};
  check.template operator()<RHF>(mol, spatial);
  check.template operator()<ComplexRHF>(mol, spatial);
  check.template operator()<UHF>(mol, spatial);
  check.template operator()<ROHF>(mol, spatial);
  check.template operator()<GHF>(mol, spatial);
  const auto scalar = Hamiltonian{
      OneBody<ElectronSpecies, SFX2C1e<X2COneBodyOptions{.uncontract = false}>>{
          .7},
      SameSpeciesCoulomb<ElectronSpecies>{.8}, ClampedNucleiEnergy{},
      ScalarEnergy{.125}};
  check.template operator()<RHF>(mol, scalar);
  const auto spinor = Hamiltonian{
      OneBody<ElectronSpecies, X2C1e<X2COneBodyOptions{.uncontract = false}>>{
          .7},
      SameSpeciesCoulomb<ElectronSpecies>{.8}, ClampedNucleiEnergy{},
      ScalarEnergy{.125}};
  check.template operator()<X2CHF>(mol, spinor);
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF>(mol, spinor);
#endif
  const auto dirac = [&]<class Backend, DiracInteraction interaction>() {
    const auto h = [&] {
      const auto core = OneBody<ElectronSpecies, DiracModel<>>{.7};
      const auto coulomb = SameSpeciesCoulomb<ElectronSpecies>{.8};
      if constexpr (interaction == DiracInteraction::kCoulomb) {
        return Hamiltonian{core, coulomb, ClampedNucleiEnergy{},
                           ScalarEnergy{.125}};
      } else if constexpr (interaction == DiracInteraction::kGaunt) {
        return Hamiltonian{core, coulomb, GauntInteraction{.35},
                           ClampedNucleiEnergy{}, ScalarEnergy{.125}};
      } else {
        return Hamiltonian{core, coulomb, BreitInteraction{.35},
                           ClampedNucleiEnergy{}, ScalarEnergy{.125}};
      }
    }();
    check.template operator()<Backend>(mol, h);
  };
  dirac.template operator()<DHF<>, DiracInteraction::kCoulomb>();
  dirac.template
  operator()<DHF<DiracOptions{.interaction = DiracInteraction::kGaunt}>,
             DiracInteraction::kGaunt>();
  dirac.template
  operator()<DHF<DiracOptions{.interaction = DiracInteraction::kBreit}>,
             DiracInteraction::kBreit>();
#ifdef AUTOQC_USE_ZQUATEV
  dirac.template operator()<KRHF, DiracInteraction::kCoulomb>();
  dirac.template operator()<KRHF, DiracInteraction::kGaunt>();
  dirac.template operator()<KRHF, DiracInteraction::kBreit>();
#endif
}

template <class Result>
void CheckCompositionConvergenceResult(const Result& result,
                                       const Result& reference) {
  ASSERT_TRUE(result.Report().converged);
  EXPECT_EQ(result.Identity(), reference.Identity());
  EXPECT_EQ(result.Frame(), reference.Frame());
  EXPECT_EQ(result.Bytes(), reference.Bytes());
  EXPECT_LT(result.Report().gradient_norm, 1e-7);
  EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-10);
  for (std::size_t channel = 0; channel < result.Channels(); ++channel) {
    for (std::size_t i = 0; i < result.Fock(channel).Size(); ++i) {
      const auto a = result.Fock(channel), b = reference.Fock(channel);
      EXPECT_LE(std::abs(a.Read(a.LinearOffset(i)) - b.Read(b.LinearOffset(i))),
                2e-7);
    }
  }
}

struct CompositionWeightFit {
  std::size_t calls = 0, first_dimension = 0, evaluations = 0;
  int failure = 0;
#ifdef AUTOQC_TEST_WEIGHT_LBFGS
  WeightLBFGS* solver = nullptr;
#endif
  bool operator()(NDArray<const double, 1> linear,
                  NDArray<const double, 2> quadratic,
                  NDArray<double, 1> coefficients, SimplexOptions options) {
    if (calls++ == 0) {
      first_dimension = linear.Size();
    }
    EXPECT_GT(linear.Size(), 0U);
    EXPECT_EQ(quadratic.shape()[0], linear.Size());
    EXPECT_EQ(quadratic.shape()[1], linear.Size());
    for (std::size_t i = 0; i < linear.Size(); ++i) {
      EXPECT_TRUE(std::isfinite(linear.At({i})));
      for (std::size_t j = 0; j < linear.Size(); ++j) {
        EXPECT_TRUE(std::isfinite(quadratic.At({i, j})));
        EXPECT_NEAR(quadratic.At({i, j}), quadratic.At({j, i}), 1e-12);
      }
    }
    if (failure == 1) {
      throw 42;
    }
    if (failure == 2) {
      FillInto(coefficients, -1.);
      return true;
    }
#ifdef AUTOQC_TEST_WEIGHT_LBFGS
    if (solver) {
      const bool candidate =
          (*solver)(linear, quadratic, coefficients, options);
      evaluations += solver->Evaluations();
      return candidate;
    }
#else
    (void)options;
#endif
    return false;
  }
};

TEST(Composition, EnergyDIISConsumesTheFrozenPhysicalModelAndResetsHistory) {
  ForEachCompositionConvergenceModel([&]<class Backend>(const Mole& mol,
                                                        const auto& h) {
    SCOPED_TRACE(typeid(Backend).name());
    SCOPED_TRACE(typeid(h).name());
    Backend backend(mol);
    SCFOptions controls;
    controls.max_cycles = 128;
    controls.energy_tolerance = 1e-12;
    controls.gradient_tolerance = controls.density_tolerance = 1e-9;
    backend.WithOptions(controls).WithInitialGuess(InitialGuessKind::kCore);
    const auto bound =
        Method<std::remove_reference_t<decltype(h)>,
               typename Backend::WaveFunctionType>::Bind(h, backend);
    const auto reference = bound.Run();
    ASSERT_TRUE(reference.Report().converged);
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      backend.WithJK(algorithm);
      for (auto kind : {DIISKind::kEDIIS, DIISKind::kADIIS}) {
        auto options = controls;
        options.diis = kind;
        options.diis_switch_gradient = 1e-4;
        backend.WithOptions(options);
        CompositionWeightFit fit;
        const auto check = [&] {
          const auto result = bound.RunWithMixingOptimizer(fit);
          CheckCompositionConvergenceResult(result, reference);
          EXPECT_GT(result.Report().energy_diis_steps, 0U);
          EXPECT_GE(fit.calls, result.Report().energy_diis_steps);
          EXPECT_EQ(fit.first_dimension, 1U);
          EXPECT_EQ(result.Report().diis_switches, 1U);
          EXPECT_EQ(result.Report().diis_kind, DIISKind::kCDIIS);
          EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
                    result.Density().StorageBegin());
          return result.Report();
        };
        const auto declined = check();
        EXPECT_EQ(declined.simplex_fallback_steps, declined.energy_diis_steps);
        fit = {};
        const auto repeated = check();
        EXPECT_EQ(repeated.energy_diis_steps, declined.energy_diis_steps);
        EXPECT_EQ(repeated.exact_fock_calls, declined.exact_fock_calls);
#ifdef AUTOQC_TEST_WEIGHT_LBFGS
        for (auto implementation :
             {WeightLBFGSBackend::kLite, WeightLBFGSBackend::kPlusPlus}) {
          WeightLBFGS weights(implementation, options.mixing.history,
                              mol.GetAllocator());
          EXPECT_EQ(weights.ControlledBytes(),
                    2 * options.mixing.history * sizeof(double));
          fit = {};
          fit.solver = &weights;
          const auto optimized = check();
          EXPECT_GT(fit.evaluations, 0U);
          EXPECT_LE(optimized.simplex_fallback_steps,
                    optimized.energy_diis_steps);
        }
#endif
      }
    }
  });
}

TEST(Composition, NativeOrbitalStrategiesKeepTheHamiltonianAndReferenceChart) {
  ForEachCompositionConvergenceModel(
      [&]<class Backend>(const Mole& mol, const auto& h) {
        SCOPED_TRACE(typeid(Backend).name());
        SCOPED_TRACE(typeid(h).name());
        Backend backend(mol);
        SCFOptions controls;
        controls.max_cycles = 128;
        controls.energy_tolerance = 1e-12;
        controls.gradient_tolerance = controls.density_tolerance = 1e-9;
        backend.WithOptions(controls).WithInitialGuess(InitialGuessKind::kCore);
        const auto bound =
            Method<std::remove_reference_t<decltype(h)>,
                   typename Backend::WaveFunctionType>::Bind(h, backend);
        const auto reference = bound.Run();
        ASSERT_TRUE(reference.Report().converged);
        for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
          backend.WithJK(algorithm).WithOptions(controls);
          const auto kdiis = bound.RunWithOptimizer(SCFKDIIS{});
          CheckCompositionConvergenceResult(kdiis, reference);
          EXPECT_GT(kdiis.Report().kdiis_steps, 0U);
          const auto newton = [&](const auto& optimizer) {
            const auto result = bound.RunWithOptimizer(optimizer);
            CheckCompositionConvergenceResult(result, reference);
            EXPECT_GT(result.Report().newton_steps, 0U);
            EXPECT_GT(result.Report().newton_hessian_calls, 0U);
          };
          SCFAH ah;
          ah.options.start_gradient = 1;
          newton(ah);
          newton(SCFCIAH{});
          newton(SCFTRAH{});
          auto options = controls;
          options.soscf.emplace();
          options.soscf->start_gradient = 1;
          backend.WithOptions(options);
          const auto soscf = bound.Run();
          CheckCompositionConvergenceResult(soscf, reference);
          EXPECT_GT(soscf.Report().soscf_steps, 0U);
        }
      });
}

TEST(Composition,
     EnergyDIISFailuresRetainThePreviousResultAndResourceCapacity) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(96)
                       .Build();
  RHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore);
  auto h = CompositionH{};
  const auto bound = Method<CompositionH, RhfWaveFunction>::Bind(h, backend);
  const auto reference = bound.Run();
  ASSERT_TRUE(reference.Report().converged);
  SCFOptions options;
  options.diis = DIISKind::kEDIIS;
  options.diis_switch_gradient = 1e-4;
  backend.WithOptions(options);
  CompositionWeightFit fit;
  fit.failure = 1;
  const auto available = mol.ResourceOwner()->AvailableBytes();
  EXPECT_THROW(bound.RunWithMixingOptimizer(fit), int);
  EXPECT_GT(fit.calls, 0U);
  EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
  EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
  fit = {};
  fit.failure = 2;
  const auto invalid = bound.RunWithMixingOptimizer(fit);
  CheckCompositionConvergenceResult(invalid, reference);
  EXPECT_EQ(invalid.Report().simplex_fallback_steps,
            invalid.Report().energy_diis_steps);
  const auto retained = backend.LatestResult();
  const auto remaining = mol.ResourceOwner()->AvailableBytes();
  ASSERT_GT(remaining, 1024U);
  const auto reservation =
      GtoAllocate<std::byte>(mol.GetAllocator(), remaining - 1024);
  EXPECT_THROW(bound.RunWithMixingOptimizer(fit), std::bad_alloc);
  EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
            retained.Density().StorageBegin());
}

TEST(Composition,
     CoulombCoefficientScalesEnergyAndResponseAndRejectsStaleSource) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .Build();
  RHF backend(mol);
  const auto before = backend.Run();
  CompositionH h{};
  std::get<0>(h.terms).scale = .7;
  std::get<1>(h.terms).scale = .8;
  auto problem = Method<CompositionH, RhfWaveFunction>::Bind(h, backend);
  const auto result = problem.Run();
  ASSERT_TRUE(result.Report().converged);
  const auto accelerated = problem.RunWithSMH(SMHMicroOptions{}, 0);
  ASSERT_TRUE(accelerated.Report().converged);
  EXPECT_GT(accelerated.Report().smh_calls, 0U);
  EXPECT_NEAR(accelerated.Report().energy, result.Report().energy, 1e-10);
  double one_body = 0, two_body = 0;
  for (std::size_t p = 0; p < 2; ++p) {
    for (std::size_t q = 0; q < 2; ++q) {
      two_body += .5 * before.Density().At({q, p}) *
                  (before.Fock().At({p, q}) - before.Hcore().At({p, q}));
      one_body += before.Density().At({q, p}) * before.Hcore().At({p, q});
    }
  }
  EXPECT_NEAR(result.Report().energy,
              before.Report().energy - .3 * one_body - .2 * two_body, 1e-10);
  std::array<double, 4> d{.2, .1, -.3, .4}, raw{}, scaled{};
  const NDArray<const double, 3> density(d, {1, 2, 2});
  backend.WithResponse(before, [&](const auto& response, std::size_t) {
    response(before.Frame(), density, NDArray<double, 3>(raw, {1, 2, 2}));
  });
  problem.WithResponse(result, [&](const auto& response, std::size_t) {
    response(result.Frame(), density, NDArray<double, 3>(scaled, {1, 2, 2}));
  });
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(scaled[i], .8 * raw[i], 1e-13);
  }
  std::array<double, 4> j{}, scaled_j{};
  backend.template WithResponse<SCFStabilityChannel::kRHFSpinBreaking>(
      before, [&](const auto& response, std::size_t) {
        response(before.Frame(), density, NDArray<double, 3>(raw, {1, 2, 2}));
        response.CoulombInto(NDArray<const double, 2>(d, {2, 2}),
                             NDArray<double, 2>(j, {2, 2}));
      });
  backend.template WithResponse<SCFStabilityChannel::kRHFSpinBreaking>(
      result,
      [&](const auto& response, std::size_t) {
        response(result.Frame(), density,
                 NDArray<double, 3>(scaled, {1, 2, 2}));
        response.CoulombInto(NDArray<const double, 2>(d, {2, 2}),
                             NDArray<double, 2>(scaled_j, {2, 2}));
      },
      kMaxAllocation, problem.HamiltonianModel());
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(scaled[i], .8 * raw[i], 1e-13);
    EXPECT_NEAR(scaled_j[i], .8 * j[i], 1e-13);
  }
  std::get<1>(h.terms).scale = .7;
  int calls = 0;
  EXPECT_THROW(
      problem.WithResponse(result, [&](const auto&, std::size_t) { ++calls; }),
      ArrayError);
  EXPECT_EQ(calls, 0);
  std::get<1>(h.terms).scale = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(problem.Run(), ArrayError);
  EXPECT_EQ(backend.LatestResult().Identity(), result.Identity());
}

TEST(Composition, StabilityBindingsKeepReferenceChartsAndPhysicalIdentity) {
  const auto closed = Mole::Create()
                          .Atom("He", 0, 0, 0)
                          .Atom("H", 0, 0, 1.4)
                          .Bohr()
                          .Charge(1)
                          .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                          .MaxMemory(32)
                          .Build();
  const auto check = [&]<class Backend, class Provider>(const Mole& mol) {
    Backend backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore);
    Provider provider;
    const auto original = [&] {
      if constexpr (std::same_as<Provider, NonrelativisticModel>) {
        return backend.Run();
      } else {
        return backend.Run(provider);
      }
    }();
    ASSERT_TRUE(original.Report().converged);
    const auto before = [&] {
      if constexpr (std::same_as<Provider, NonrelativisticModel>) {
        return backend.Stability();
      } else {
        return backend.Stability(SCFStabilityOptions{}, provider);
      }
    }();
    auto h = Hamiltonian{OneBody<ElectronSpecies, Provider>{},
                         SameSpeciesCoulomb<ElectronSpecies>{},
                         ClampedNucleiEnergy{}, ScalarEnergy{2.75}};
    const auto bound =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                      backend);
    const auto reference = bound.Run();
    ASSERT_TRUE(reference.Report().converged);
    EXPECT_NEAR(reference.Report().energy, original.Report().energy + 2.75,
                1e-10);
    const auto analysis = bound.Stability();
    EXPECT_EQ(analysis.step.stability.status, before.step.stability.status);
    if (before.step.stability.root.verified) {
      EXPECT_TRUE(analysis.step.stability.root.verified);
      EXPECT_NEAR(analysis.step.stability.root.value,
                  before.step.stability.root.value, 1e-8);
    }
    EXPECT_EQ(analysis.reference.Frame(), reference.Frame());
    EXPECT_EQ(analysis.reference.Identity(), reference.Identity());
    SCFStableOPTOptions limited;
    limited.max_cycles = 0;
    const auto optimized = bound.StableOPT(limited);
    EXPECT_EQ(optimized.cycles, 0U);
    EXPECT_EQ(optimized.energy_evaluations, 0U);
    const auto pointer = reference.Density().StorageBegin();
    EXPECT_EQ(backend.LatestResult().Density().StorageBegin(), pointer);
    SCFStabilityOptions invalid;
    invalid.eigen.nroots = 0;
    EXPECT_THROW(bound.Stability(invalid), ArrayError);
    std::get<ScalarEnergy>(h.terms).value += 1;
    EXPECT_THROW(bound.Stability(), ArrayError);
    EXPECT_THROW(bound.StableOPT(limited), ArrayError);
    EXPECT_EQ(backend.LatestResult().Density().StorageBegin(), pointer);
  };
  check.template operator()<RHF, NonrelativisticModel>(closed);
  check.template operator()<ComplexRHF, NonrelativisticModel>(closed);
  check.template operator()<UHF, NonrelativisticModel>(closed);
  check.template operator()<ROHF, NonrelativisticModel>(closed);
  check.template operator()<GHF, NonrelativisticModel>(closed);
  check.template
  operator()<RHF, SFX2C1e<X2COneBodyOptions{.uncontract = false}>>(closed);
  using SpinorProvider = X2C1e<X2COneBodyOptions{.uncontract = false}>;
  check.template operator()<X2CHF, SpinorProvider>(closed);
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF, SpinorProvider>(closed);
#endif
  const auto open = Mole::Create()
                        .Atom("He", 0, 0, 0)
                        .Atom("H", 0, 0, 1.4)
                        .Bohr()
                        .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                        .MaxMemory(32)
                        .Build();
  check.template operator()<ROHF, NonrelativisticModel>(open);
  RHF backend(closed);
  CompositionH h{};
  const auto bound = Method<CompositionH, RhfWaveFunction>::Bind(h, backend);
  EXPECT_THROW(bound.Stability(), ArrayError);
  EXPECT_THROW(bound.StableOPT(), ArrayError);
  const auto reference = bound.Run();
  ASSERT_TRUE(reference.Report().converged);
  const auto available = closed.ResourceOwner()->AvailableBytes();
  ASSERT_GT(available, 1024U);
  const auto reservation =
      GtoAllocate<std::byte>(closed.GetAllocator(), available - 1024);
  const auto reject = [&](auto&& run) {
    bool rejected = false;
    try {
      run();
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), ArrayErrorCode::kWorkspace);
      rejected = true;
    } catch (const std::bad_alloc&) {
      rejected = true;
    }
    EXPECT_TRUE(rejected);
    EXPECT_EQ(closed.ResourceOwner()->AvailableBytes(), 1024U);
    EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
  };
  reject([&] { bound.Stability(); });
  reject([&] { bound.StableOPT(); });
}

TEST(Composition, StableOPTUsesTheDeclaredConstantAndIndependentTrialEnergy) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.5)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(32)
                       .Build();
  std::array<double, 16> eri{};
  Runtime runtime;
  ExecutionContext context(runtime);
  const GtoPlan integrals(
      GtoRequest(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                 AoRepresentation::kSpherical),
      mol.View(), GtoSymmetry::kS1, mol.GetAllocator());
  const NDArray<double, 4> output(eri, {2, 2, 2, 2});
  integrals.Into(mol.View(), output.AsDynamic(), mol.GetAllocator(), context);
  context.Close();
  runtime.Shutdown();
  const auto check = [&]<bool clamped>(double constant) {
    auto h = [&] {
      auto core = OneBody<ElectronSpecies, NonrelativisticModel>{.7};
      auto coulomb = SameSpeciesCoulomb<ElectronSpecies>{.8};
      if constexpr (clamped) {
        return Hamiltonian{core, coulomb, ScalarEnergy{constant},
                           ClampedNucleiEnergy{}};
      } else {
        return Hamiltonian{core, coulomb, ScalarEnergy{constant}};
      }
    }();
    UHF backend(mol);
    SCFOptions controls;
    controls.max_cycles = 128;
    controls.energy_tolerance = 1e-12;
    controls.gradient_tolerance = controls.density_tolerance = 1e-9;
    backend.WithOptions(controls)
        .WithInitialGuess(InitialGuessKind::kCore)
        .WithInitialSpinMixing(0);
    const auto bound = Method<decltype(h), UhfWaveFunction>::Bind(h, backend);
    const auto reference = bound.Run();
    ASSERT_TRUE(reference.Report().converged);
    const auto analysis = bound.Stability();
    ASSERT_EQ(analysis.step.stability.status, SCFStabilityStatus::kUnstable);
    ASSERT_TRUE(analysis.step.accepted);
    const auto& positions = mol.View().centers;
    const auto distance =
        std::hypot(positions[0].position[0] - positions[1].position[0],
                   positions[0].position[1] - positions[1].position[1],
                   positions[0].position[2] - positions[1].position[2]);
    const auto energy = [&](const auto& density) {
      double value = constant + (clamped ? 1 / distance : 0);
      for (std::size_t p = 0; p < 2; ++p) {
        for (std::size_t q = 0; q < 2; ++q) {
          const auto d = density(0, p, q) + density(1, p, q);
          value += d * reference.Hcore().At({q, p});
          for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t s = 0; s < 2; ++s) {
              value += .4 * d * eri[((p * 2 + q) * 2 + r) * 2 + s] *
                       (density(0, r, s) + density(1, r, s));
              for (std::size_t spin = 0; spin < 2; ++spin) {
                value -= .4 * density(spin, p, q) *
                         eri[((p * 2 + r) * 2 + s) * 2 + q] *
                         density(spin, r, s);
              }
            }
          }
        }
      }
      return value;
    };
    EXPECT_NEAR(analysis.step.energy, energy([&](auto spin, auto p, auto q) {
                  return analysis.Density(spin).matrix.At({p, q});
                }),
                1e-10);
    const auto rotated_energy = [&](double alpha, double beta) {
      const auto element = [&](auto spin, auto p, auto q) {
        const double angle = spin == 0 ? alpha : beta;
        const auto c = [&](auto row) {
          return std::cos(angle) * reference.Coefficients(spin).At({row, 0}) +
                 std::sin(angle) * reference.Coefficients(spin).At({row, 1});
        };
        return c(p) * c(q);
      };
      return energy(element);
    };
    const auto base_energy = rotated_energy(0, 0);
    EXPECT_NEAR(base_energy, reference.Report().energy, 1e-10);
    for (double step : {1e-2, 1e-3, 1e-4}) {
      const auto a = (rotated_energy(step, 0) - 2 * base_energy +
                      rotated_energy(-step, 0)) /
                     (step * step);
      const auto c = (rotated_energy(0, step) - 2 * base_energy +
                      rotated_energy(0, -step)) /
                     (step * step);
      const auto b =
          (rotated_energy(step, step) - rotated_energy(step, -step) -
           rotated_energy(-step, step) + rotated_energy(-step, -step)) /
          (4 * step * step);
      const auto root = .5 * (a + c - std::hypot(a - c, 2 * b));
      const auto error = std::abs(root - analysis.step.stability.root.value);
      msg::println(
          "Stability FD clamped={} constant={} h={:.1e} root={:.9e} "
          "analytic={:.9e} error={:.9e}",
          clamped, constant, step, root, analysis.step.stability.root.value,
          error);
      if (step == 1e-4) {
        EXPECT_LE(
            error,
            std::max(1e-7,
                     1e-6 * std::abs(analysis.step.stability.root.value)));
      }
    }
    RHF restricted(mol);
    restricted.WithOptions(controls).WithInitialGuess(InitialGuessKind::kCore);
    const auto rhf = Method<decltype(h), RhfWaveFunction>::Bind(h, restricted);
    const auto rhf_reference = rhf.Run();
    ASSERT_TRUE(rhf_reference.Report().converged);
    SCFStabilityOptions external;
    external.channel = SCFStabilityChannel::kRHFSpinBreaking;
    const auto released = rhf.Stability(external);
    ASSERT_TRUE(released.step.accepted);
    EXPECT_NEAR(released.step.energy, energy([&](auto spin, auto p, auto q) {
                  return released.Density(spin).matrix.At({p, q});
                }),
                1e-10);
    const auto pointer = reference.Density().StorageBegin();
    std::array<double, 8> snapshot{};
    for (std::size_t spin = 0; spin < 2; ++spin) {
      for (std::size_t i = 0; i < 4; ++i) {
        snapshot[spin * 4 + i] = reference.Density(spin).At({i / 2, i % 2});
      }
    }
    SCFStableOPTOptions options;
    options.max_cycles = 0;
    EXPECT_EQ(bound.StableOPT(options).status,
              SCFStableOPTStatus::kIterationLimit);
    EXPECT_EQ(backend.LatestResult().Density().StorageBegin(), pointer);
    options.max_cycles = 4;
    const auto optimized = bound.StableOPT(options);
    EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
    EXPECT_GT(optimized.cycles, 0U);
    EXPECT_LT(optimized.result.Report().energy, reference.Report().energy - .1);
    EXPECT_TRUE(optimized.result.Report().converged);
    EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
              optimized.result.Density().StorageBegin());
    EXPECT_EQ(reference.Density().StorageBegin(), pointer);
    for (std::size_t spin = 0; spin < 2; ++spin) {
      for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(reference.Density(spin).At({i / 2, i % 2}),
                  snapshot[spin * 4 + i]);
      }
    }
    EXPECT_NEAR(optimized.result.Report().energy,
                energy([&](auto spin, auto p, auto q) {
                  return optimized.result.Density(spin).At({p, q});
                }),
                1e-10);
    const auto diagnosis = rhf.Stability(bound);
    EXPECT_EQ(diagnosis.step.stability.channel,
              SCFStabilityChannel::kRHFSpinBreaking);
    ASSERT_TRUE(diagnosis.step.accepted);
    EXPECT_NEAR(diagnosis.step.energy, energy([&](auto spin, auto p, auto q) {
                  return diagnosis.Density(spin).matrix.At({p, q});
                }),
                1e-10);
    auto changed_h = h;
    std::get<ScalarEnergy>(changed_h.terms).value += .5;
    const auto foreign =
        Method<decltype(h), UhfWaveFunction>::Bind(changed_h, backend);
    const auto accepted_pointer =
        backend.LatestResult().Density().StorageBegin();
    EXPECT_THROW(rhf.StableOPT(foreign), ArrayError);
    EXPECT_THROW(rhf.Stability(foreign), ArrayError);
    EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
              accepted_pointer);
    EXPECT_THROW(rhf.Stability(bound, SCFStabilityOptions{}), ArrayError);
    EXPECT_THROW(rhf.StableOPT(bound, SCFStableOPTOptions{}), ArrayError);
    SCFStableOPTOptions release_options;
    release_options.stability.channel = SCFStabilityChannel::kRHFSpinBreaking;
    release_options.max_cycles = 4;
    const auto external_result = rhf.StableOPT(bound, release_options);
    EXPECT_TRUE(external_result.changed_method);
    EXPECT_EQ(external_result.status, SCFStableOPTStatus::kNoInstabilityFound);
    EXPECT_NEAR(external_result.result.Report().energy,
                optimized.result.Report().energy, 1e-10);
    EXPECT_EQ(restricted.LatestResult().Density().StorageBegin(),
              rhf_reference.Density().StorageBegin());
  };
  for (double constant : {-3.25, 3.25}) {
    check.template operator()<true>(constant);
    check.template operator()<false>(constant);
  }
}

TEST(Composition, ExplicitBoundReleaseUsesTheTargetClosureAndOwnsItsResult) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.5)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(64)
                       .Build();
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{.7},
                  SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{-3.25}};
  UHF source(mol);
  GHF target(mol);
  source.WithInitialGuess(InitialGuessKind::kCore).WithInitialSpinMixing(0);
  SCFOptions controls;
  controls.max_cycles = 128;
  controls.energy_tolerance = 1e-12;
  controls.gradient_tolerance = controls.density_tolerance = 1e-9;
  source.WithOptions(controls);
  target.WithOptions(controls);
  const auto from = Method<decltype(h), UhfWaveFunction>::Bind(h, source);
  const auto to = Method<decltype(h), GhfWaveFunction>::Bind(h, target);
  const auto reference = from.Run();
  ASSERT_TRUE(reference.Report().converged);
  const auto analysis = from.Stability(to);
  EXPECT_EQ(analysis.reference.Frame().layout, AOFrameLayout::kSpinStacked);
  EXPECT_EQ(analysis.reference.Identity(),
            to.HamiltonianModel().Identity(target.Identity()));
  EXPECT_NEAR(analysis.reference.Report().energy, reference.Report().energy,
              1e-12);
  const auto n = reference.Frame().dimension;
  for (std::size_t i = 0; i < 2 * n; ++i) {
    for (std::size_t j = 0; j < 2 * n; ++j) {
      EXPECT_NEAR(
          std::abs(analysis.reference.Density().At({i, j}) -
                   (i / n == j / n ? reference.Density(i / n).At({i % n, j % n})
                                   : 0.)),
          0., 1e-13);
    }
  }
  EXPECT_THROW(target.LatestResult(), ArrayError);
  const auto result = from.StableOPT(to);
  EXPECT_TRUE(result.changed_method);
  EXPECT_EQ(result.status, SCFStableOPTStatus::kNoInstabilityFound);
  EXPECT_LT(result.result.Report().energy, reference.Report().energy - .1);
  EXPECT_LT(result.result.Report().gradient_norm, 1e-7);
  EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
  EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
            result.result.Density().StorageBegin());
  auto stale_h = h;
  auto foreign =
      Method<decltype(stale_h), GhfWaveFunction>::Bind(stale_h, target);
  std::get<0>(stale_h.terms).scale = .6;
  EXPECT_THROW(from.Stability(foreign), ArrayError);
  EXPECT_EQ(target.LatestResult().Density().StorageBegin(),
            result.result.Density().StorageBegin());

  const auto heh = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(32)
                       .Build();
  ROHF shared(heh);
  UHF independent(heh);
  const auto rohf = Method<decltype(h), RohfWaveFunction>::Bind(h, shared);
  const auto uhf = Method<decltype(h), UhfWaveFunction>::Bind(h, independent);
  const auto open = rohf.Run();
  ASSERT_TRUE(open.Report().converged);
  const auto released = rohf.Stability(uhf);
  EXPECT_EQ(released.reference.Identity(),
            uhf.HamiltonianModel().Identity(independent.Identity()));
  EXPECT_NEAR(released.reference.Report().energy, open.Report().energy, 1e-12);
  EXPECT_NO_THROW(rohf.StableOPT(uhf));
  EXPECT_EQ(shared.LatestResult().Density().StorageBegin(),
            open.Density().StorageBegin());

  const auto closed = Mole::Create()
                          .Atom("He", 0, 0, 0)
                          .Atom("H", 0, 0, 1.4)
                          .Bohr()
                          .Charge(1)
                          .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                          .MaxMemory(32)
                          .Build();
  RHF real(closed);
  ComplexRHF complex(closed);
  const auto r = Method<decltype(h), RhfWaveFunction>::Bind(h, real);
  const auto c = Method<decltype(h), RhfWaveFunction>::Bind(h, complex);
  const auto real_result = r.Run();
  ASSERT_TRUE(real_result.Report().converged);
  const auto imaginary = r.Stability(c);
  EXPECT_EQ(imaginary.step.stability.channel,
            SCFStabilityChannel::kRHFRealToComplex);
  EXPECT_EQ(imaginary.reference.Identity(),
            c.HamiltonianModel().Identity(complex.Identity()));
  const auto unchanged = r.StableOPT(c);
  EXPECT_EQ(unchanged.status, SCFStableOPTStatus::kNoInstabilityFound);
  EXPECT_FALSE(unchanged.changed_method);
  EXPECT_THROW(complex.LatestResult(), ArrayError);
  ComplexRHF foreign_geometry(mol);
  const auto different =
      Method<decltype(h), RhfWaveFunction>::Bind(h, foreign_geometry);
  EXPECT_THROW(r.Stability(different), ArrayError);
  EXPECT_THROW(foreign_geometry.LatestResult(), ArrayError);
  const auto limited = Mole::Create()
                           .Atom("He", 0, 0, 0)
                           .Atom("H", 0, 0, 1.4)
                           .Bohr()
                           .Charge(1)
                           .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                           .MaxMemory(1)
                           .Build();
  ComplexRHF tiny(limited);
  const auto small = Method<decltype(h), RhfWaveFunction>::Bind(h, tiny);
  const auto owner = limited.ResourceOwner();
  const auto held = GtoAllocate<std::byte>(limited.GetAllocator(),
                                           owner->AvailableBytes() - 1024);
  EXPECT_THROW(r.Stability(small), std::bad_alloc);
  EXPECT_THROW(r.StableOPT(small), std::bad_alloc);
  EXPECT_EQ(owner->AvailableBytes(), 1024U);
  EXPECT_THROW(tiny.LatestResult(), ArrayError);
  EXPECT_EQ(real.LatestResult().Density().StorageBegin(),
            real_result.Density().StorageBegin());
}

#ifdef AUTOQC_USE_ZQUATEV
TEST(Composition, BoundKramersReleasePreservesWeightedNativeAndRkbOperators) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.5)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<class Backend>(const auto& h) {
    KRHF source(mol);
    Backend target(mol);
    SCFOptions controls;
    controls.max_cycles = 128;
    controls.energy_tolerance = 1e-12;
    controls.gradient_tolerance = controls.density_tolerance = 1e-9;
    source.WithOptions(controls).WithInitialGuess(InitialGuessKind::kCore);
    target.WithOptions(controls);
    const auto from =
        Method<std::remove_reference_t<decltype(h)>, KrWaveFunction>::Bind(
            h, source);
    const auto to =
        Method<std::remove_reference_t<decltype(h)>, GhfWaveFunction>::Bind(
            h, target);
    const auto reference = from.Run();
    ASSERT_TRUE(reference.Report().converged);
    const auto released = from.Stability(to);
    EXPECT_EQ(released.reference.Frame(), reference.Frame());
    EXPECT_EQ(released.reference.Identity(),
              to.HamiltonianModel().Identity(target.Identity()));
    for (std::size_t i = 0; i < reference.Frame().dimension; ++i) {
      for (std::size_t j = 0; j < reference.Frame().dimension; ++j) {
        EXPECT_EQ(released.reference.Density().At({i, j}),
                  reference.Density().At({i, j}));
        EXPECT_EQ(released.reference.Fock().At({i, j}),
                  reference.Fock().At({i, j}));
      }
    }
    EXPECT_EQ(released.step.stability.status, SCFStabilityStatus::kUnstable);
    EXPECT_THROW(target.LatestResult(), ArrayError);
    const auto optimized = from.StableOPT(to);
    EXPECT_TRUE(optimized.changed_method);
    EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
    EXPECT_LT(optimized.result.Report().energy, reference.Report().energy - .1);
    EXPECT_LT(optimized.result.Report().gradient_norm, 1e-7);
    EXPECT_EQ(source.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
    EXPECT_EQ(target.LatestResult().Identity(), optimized.result.Identity());
  };
  const auto native = Hamiltonian{
      OneBody<ElectronSpecies, X2C1e<X2COneBodyOptions{.uncontract = false}>>{
          .7},
      SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{-3.25}};
  check.template operator()<X2CHF>(native);
  const auto four = [&]<DiracInteraction interaction>() {
    constexpr DiracOptions physical{.interaction = interaction};
    const auto h = [&] {
      const auto core = OneBody<ElectronSpecies, DiracModel<>>{.7};
      const auto coulomb = SameSpeciesCoulomb<ElectronSpecies>{.8};
      if constexpr (interaction == DiracInteraction::kCoulomb) {
        return Hamiltonian{core, coulomb, ScalarEnergy{-3.25}};
      } else if constexpr (interaction == DiracInteraction::kGaunt) {
        return Hamiltonian{core, coulomb, GauntInteraction{.35},
                           ScalarEnergy{-3.25}};
      } else {
        return Hamiltonian{core, coulomb, BreitInteraction{.35},
                           ScalarEnergy{-3.25}};
      }
    }();
    check.template operator()<DHF<physical>>(h);
  };
  four.template operator()<DiracInteraction::kCoulomb>();
  four.template operator()<DiracInteraction::kGaunt>();
  four.template operator()<DiracInteraction::kBreit>();
}
#endif

template <class Workspace, class T>
struct CompositionCountingJK {
  Workspace& workspace;
  std::size_t& calls;
  std::array<std::size_t, 3>& levels;
  template <class... Options>
  JKReport Compute(std::span<const DensityView<T>> densities,
                   std::span<const JKOutput<T>> outputs, bool j, bool k,
                   GtoWrite write, Options... options) {
    ++calls;
    ((++levels[static_cast<std::size_t>(options)]), ...);
    return workspace.Compute(densities, outputs, j, k, write, options...);
  }
};

TEST(Composition, CustomJKRetainsHamiltonianAndBothConvergenceAlgorithms) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<class Backend>(const auto& h) {
    using T = typename Backend::Scalar;
    Backend backend(mol);
    SCFOptions options;
    options.max_cycles = 96;
    options.energy_tolerance = 1e-12;
    options.gradient_tolerance = options.density_tolerance = 1e-9;
    backend.WithOptions(options).WithInitialGuess(InitialGuessKind::kCore);
    if constexpr (requires { backend.WithCoulombStaging(4); }) {
      backend.WithCoulombStaging(4);
    }
    const auto bound =
        Method<std::remove_reference_t<decltype(h)>,
               typename Backend::WaveFunctionType>::Bind(h, backend);
    const auto reference = bound.Run();
    ASSERT_TRUE(reference.Report().converged);
    std::size_t prepared = 0, calls = 0;
    std::array<std::size_t, 3> levels{};
    int failure = 0;
    const auto consume_workspace = [&](const AOFrame& frame, auto& workspace,
                                       auto&& consume) -> SCFReport {
      ++prepared;
      if (failure == 2) {
        return {};
      }
      auto actual_frame = frame;
      if (failure == 1) {
        actual_frame.identity[0] ^= 1;
      }
      CompositionCountingJK<std::remove_reference_t<decltype(workspace)>, T>
          provider{workspace, calls, levels};
      const auto result = consume(actual_frame, provider);
      if (failure == 3) {
        return consume(actual_frame, provider);
      }
      if (failure == 4) {
        throw ArrayError(ArrayErrorCode::kBackend);
      }
      return result;
    };
    const auto prepare_spatial = [&](const Mole& owned, GtoRequest request,
                                     JKAlgorithm, ExecutionContext& context,
                                     std::size_t rhs,
                                     auto&& consume) -> SCFReport {
      if constexpr (requires {
                      decltype(bound.HamiltonianModel())::kDiracOptions;
                    }) {
        return bound.HamiltonianModel().WithJK(
            owned, request, JKAlgorithm::kDirect, context, rhs,
            [&](const AOFrame& frame, auto& workspace) {
              return consume_workspace(frame, workspace, consume);
            });
      } else {
        const JKPlan<typename Backend::IntegralScalar> plan(
            owned.View(), request, JKAlgorithm::kDirect,
            Backend::IntegralStorage(), owned.GetAllocator(), context);
        JKWorkspace<typename Backend::IntegralScalar, T> workspace(
            plan, rhs, owned.GetAllocator());
        return consume_workspace(plan.Frame(), workspace, consume);
      }
    };
    const auto prepare_dirac = [&](const Mole& owned, GtoRequest request,
                                   JKAlgorithm, const auto& actual,
                                   ExecutionContext& context, std::size_t rhs,
                                   auto&& consume) -> SCFReport {
      EXPECT_EQ(actual.Identity({}), bound.HamiltonianModel().Identity({}));
      return actual.WithJK(owned, request, JKAlgorithm::kDirect, context, rhs,
                           [&](const AOFrame& frame, auto& workspace) {
                             return consume_workspace(frame, workspace,
                                                      consume);
                           });
    };
    const auto& prepare = [&]() -> const auto& {
      if constexpr (requires { backend.WithCoulombStaging(4); }) {
        return prepare_dirac;
      } else {
        return prepare_spatial;
      }
    }();
    const auto actual = bound.RunWithJK(prepare);
    ASSERT_TRUE(actual.Report().converged);
    EXPECT_EQ(prepared, 1U);
    EXPECT_EQ(calls, actual.Report().exact_fock_calls +
                         actual.Report().dirac_preliminary_fock_calls);
    EXPECT_EQ(actual.Frame(), reference.Frame());
    EXPECT_EQ(actual.Identity(), reference.Identity());
    EXPECT_NEAR(actual.Report().energy, reference.Report().energy, 1e-10);
    EXPECT_LT(actual.Report().gradient_norm, 1e-7);
    if constexpr (requires { backend.WithCoulombStaging(4); }) {
      for (const auto count : levels) {
        EXPECT_GT(count, 0U);
      }
    }
    const auto optimize = [&](const auto& optimizer) {
      const auto before = calls;
      const auto result = bound.RunWithOptimizer(optimizer, prepare);
      ASSERT_TRUE(result.Report().converged);
      EXPECT_GT(calls, before);
      EXPECT_GT(result.Report().newton_steps, 0U);
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-10);
      EXPECT_LT(result.Report().gradient_norm, 1e-7);
    };
    optimize(SCFCIAH{});
    optimize(SCFTRAH{});
    const auto retained = backend.LatestResult();
    for (failure = 1; failure <= 4; ++failure) {
      const auto available = mol.ResourceOwner()->AvailableBytes();
      EXPECT_THROW(bound.RunWithJK(prepare), ArrayError);
      EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
                retained.Density().StorageBegin());
      EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
    }
    failure = 0;
    const auto available = mol.ResourceOwner()->AvailableBytes();
    ASSERT_GT(available, 1024U);
    {
      auto reserve =
          GtoAllocate<std::byte>(mol.GetAllocator(), available - 1024);
      EXPECT_THROW(bound.RunWithJK(prepare), std::bad_alloc);
      EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), 1024U);
      EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
                retained.Density().StorageBegin());
    }
    EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
  };
  const auto nr =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{.7},
                  SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{.125}};
  check.template operator()<RHF>(nr);
  check.template operator()<ComplexRHF>(nr);
  check.template operator()<UHF>(nr);
  check.template operator()<ROHF>(nr);
  check.template operator()<GHF>(nr);
  const auto two = Hamiltonian{
      OneBody<ElectronSpecies, X2C1e<X2COneBodyOptions{.uncontract = false}>>{
          .7},
      SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{.125}};
  check.template operator()<X2CHF>(two);
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF>(two);
#endif
  const auto four = [&]<DiracInteraction interaction>() {
    constexpr DiracOptions physical{.interaction = interaction};
    const auto h = [&] {
      const OneBody<ElectronSpecies, DiracModel<>> core{.7};
      const SameSpeciesCoulomb<ElectronSpecies> coulomb{.8};
      if constexpr (interaction == DiracInteraction::kCoulomb) {
        return Hamiltonian{core, coulomb, ScalarEnergy{.125}};
      } else if constexpr (interaction == DiracInteraction::kGaunt) {
        return Hamiltonian{core, coulomb, GauntInteraction{.35},
                           ScalarEnergy{.125}};
      } else {
        return Hamiltonian{core, coulomb, BreitInteraction{.35},
                           ScalarEnergy{.125}};
      }
    }();
    check.template operator()<DHF<physical>>(h);
#ifdef AUTOQC_USE_ZQUATEV
    check.template operator()<KRHF>(h);
#endif
  };
  four.template operator()<DiracInteraction::kCoulomb>();
  four.template operator()<DiracInteraction::kGaunt>();
  four.template operator()<DiracInteraction::kBreit>();
}

TEST(Composition, UNOConsumesBoundResultAndOwnsItsMetricAndSourceIdentity) {
  const auto check = [&]<class Backend>() {
    std::array<double, 4> expected_density{}, expected_spin{};
    BasisDigest identity{};
    const auto natural = [&] {
      const auto mol = Mole::Create()
                           .Atom("He", 0, 0, 0)
                           .Atom("H", 0, 0, 1.4)
                           .Bohr()
                           .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                           .MaxMemory(32)
                           .Build();
      Backend backend(mol);
      backend.WithSpin(1).WithInitialGuess(InitialGuessKind::kCore);
      const auto h = Hamiltonian{
          OneBody<ElectronSpecies, NonrelativisticModel>{.7},
          SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{.125}};
      const auto result =
          Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                        backend)
              .Run();
      EXPECT_TRUE(result.Report().converged);
      EXPECT_EQ(result.Frame().dimension, 2U);
      identity = result.Identity();
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          const auto a = result.Density(0).At({i, j});
          const auto b = result.Density(1).At({i, j});
          expected_density[2 * i + j] = a + b;
          expected_spin[2 * i + j] = a - b;
        }
      }
      return MakeUNOs(result);
    }();
    EXPECT_EQ(natural.SourceIdentity(), identity);
    EXPECT_TRUE(natural.SourceConverged());
    EXPECT_EQ(natural.Report().rank, 2U);
    EXPECT_NEAR(natural.Report().electrons, 3., 1e-10);
    EXPECT_NEAR(natural.Report().retained_electrons, 3., 1e-10);
    const auto c = natural.Coefficients();
    const auto metric = natural.Overlap();
    const auto occupations = natural.Occupations();
    for (std::size_t i = 0; i < 2; ++i) {
      EXPECT_GE(occupations[i], 0.);
      EXPECT_LE(occupations[i], 2. + 1e-10);
      for (std::size_t j = 0; j < 2; ++j) {
        double density = 0, gram = 0;
        for (std::size_t k = 0; k < 2; ++k) {
          density += occupations[k] * c.At({i, k}) * c.At({j, k});
          for (std::size_t l = 0; l < 2; ++l) {
            gram += c.At({k, i}) * metric.At({k, l}) * c.At({l, j});
          }
        }
        EXPECT_NEAR(density, expected_density[2 * i + j], 1e-10);
        EXPECT_NEAR(gram, i == j ? 1. : 0., 1e-10);
        EXPECT_NEAR(natural.SpinDensity().At({i, j}), expected_spin[2 * i + j],
                    1e-10);
      }
    }
  };
  check.template operator()<UHF>();
  check.template operator()<ROHF>();
}

TEST(Composition,
     AtomicHamiltonianMatchesPrimitiveOracleAndRejectsNoncentralTerms) {
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpherical};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  auto basis =
      BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n.8 1\nHe S\n.8 1\nEND",
                             "atomic-oracle", SystemAllocator());
  ASSERT_TRUE(basis);
  for (const auto z : {1U, 2U}) {
    const auto atom = Mole::Create()
                          .Atom(z == 1 ? "H" : "He", 0, 0, 0)
                          .Basis(basis.Value().View())
                          .MaxMemory(32)
                          .Build();
    const auto h = Hamiltonian{
        OneBody<ElectronSpecies, NonrelativisticModel>{.7},
        SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{.125}};
    const auto result = MakeAtomicReference(atom, request, h);
    const double core =
        1.2 - 2 * static_cast<double>(z) * std::sqrt(1.6 / std::acos(-1.));
    const double j = 2 * std::sqrt(.8 / std::acos(-1.));
    EXPECT_NEAR(result.Report().energy,
                .7 * z * core + (z == 2 ? .8 * j : 0) + .125, 1e-10);
    EXPECT_NEAR(result.Hcore().At({0, 0}), .7 * core, 1e-12);
    EXPECT_NEAR(result.Fock().At({0, 0}), .7 * core + (z == 2 ? .8 * j : 0),
                1e-12);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_NEAR(result.Report().electrons, double(z), 1e-10);
  }
  const auto atom = Mole::Create()
                        .Atom("C", 0, 0, 0)
                        .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                        .MaxMemory(64)
                        .Build();
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  const auto reference = MakeAtomicReference(atom, request, options);
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{.7},
                  SameSpeciesCoulomb<ElectronSpecies>{.7}, ScalarEnergy{.125}};
  const auto scaled = MakeAtomicReference(atom, request, h, options);
  EXPECT_NEAR(scaled.Report().energy, .7 * reference.Report().energy + .125,
              1e-10);
  EXPECT_NE(scaled.Identity(), reference.Identity());
  EXPECT_EQ(scaled.Frame(), reference.Frame());
  const auto n = reference.Frame().dimension;
  ASSERT_EQ(n, 5U);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      EXPECT_NEAR(scaled.Density().At({i, j}), reference.Density().At({i, j}),
                  1e-10);
      EXPECT_NEAR(scaled.Fock().At({i, j}), .7 * reference.Fock().At({i, j}),
                  1e-10);
    }
  }
  EXPECT_EQ(std::ranges::count_if(
                scaled.Occupations(),
                [](double x) { return std::abs(x - 2. / 3.) < 1e-12; }),
            3);
  std::array<double, 25> potential{};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      potential[n * i + j] = .0625 * reference.Overlap().At({i, j});
    }
  }
  auto custom = Hamiltonian{
      OneBody<ElectronSpecies, NonrelativisticModel>{},
      SameSpeciesCoulomb<ElectronSpecies>{}, ScalarEnergy{.125},
      CompositionPotential{reference.Frame(), {potential, {n, n}}, 1}};
  EXPECT_NEAR(
      MakeAtomicReference(atom, request, custom, options).Report().energy,
      reference.Report().energy + 6 * .0625 + .125, 1e-10);
  const auto live = atom.ResourceOwner()->AvailableBytes();
  potential[24] += .1;
  EXPECT_THROW(MakeAtomicReference(atom, request, custom, options), ArrayError);
  EXPECT_EQ(atom.ResourceOwner()->AvailableBytes(), live);
  const auto corrected =
      Hamiltonian{OneBody<ElectronSpecies, AtomicCompositionProvider>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ScalarEnergy{.125}};
  const auto offset = MakeAtomicReference(atom, request, corrected, options);
  EXPECT_TRUE(offset.Report().energy_corrected);
  EXPECT_NEAR(offset.Report().energy_correction, .0625, 1e-13);
  EXPECT_NEAR(offset.Report().VariationalEnergy(),
              reference.Report().energy + .125, 1e-10);
  auto invalid = corrected;
  std::get<0>(invalid.terms).model.nonspherical_metric = true;
  const auto available = atom.ResourceOwner()->AvailableBytes();
  EXPECT_THROW(MakeAtomicReference(atom, request, invalid, options),
               ArrayError);
  EXPECT_EQ(atom.ResourceOwner()->AvailableBytes(), available);
  std::get<0>(invalid.terms).model.nonspherical_metric = false;
  std::get<0>(invalid.terms).model.offset =
      std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(MakeAtomicReference(atom, request, invalid, options),
               ArrayError);
}

TEST(Composition,
     AtomicDiracHamiltonianRetainsFractionsWeightsAndScopedResources) {
  using C = std::complex<double>;
  const auto atom = Mole::Create()
                        .Atom("C", 0, 0, 0)
                        .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                        .MaxMemory(64)
                        .Build();
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  const auto check = [&]<DiracInteraction interaction, bool full = true>() {
    constexpr DiracOptions physical{
        .light_speed = 90, .interaction = interaction, .with_ssss = full};
    const auto reference = MakeAtomicDiracReference(
        atom, request, RkbHamiltonian<physical>{}, options);
    const auto make = [&](double core, double coulomb, double magnetic) {
      const OneBody<ElectronSpecies, DiracModel<DiracModelOptions{90}>> one{
          core};
      constexpr auto approximation =
          full ? CoulombApproximation::kFull : CoulombApproximation::kOmitSSSS;
      const SameSpeciesCoulomb<ElectronSpecies, approximation> two{coulomb};
      if constexpr (interaction == DiracInteraction::kCoulomb) {
        return Hamiltonian{one, two, ScalarEnergy{.125}};
      } else if constexpr (interaction == DiracInteraction::kGaunt) {
        return Hamiltonian{one, two, GauntInteraction{magnetic},
                           ScalarEnergy{.125}};
      } else {
        return Hamiltonian{one, two, BreitInteraction{magnetic},
                           ScalarEnergy{.125}};
      }
    };
    const auto uniform =
        MakeAtomicDiracReference(atom, request, make(.7, .7, .7), options);
    ASSERT_TRUE(uniform.Report().converged);
    EXPECT_NEAR(uniform.Report().energy, .7 * reference.Report().energy + .125,
                1e-10);
    EXPECT_EQ(uniform.Frame(), reference.Frame());
    EXPECT_NE(uniform.Identity(), reference.Identity());
    EXPECT_TRUE(
        std::ranges::equal(uniform.Occupations(), reference.Occupations()));
    const auto n = uniform.Frame().dimension;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        EXPECT_LT(std::abs(uniform.Density().At({i, j}) -
                           reference.Density().At({i, j})),
                  1e-10);
        EXPECT_LT(std::abs(uniform.Fock().At({i, j}) -
                           .7 * reference.Fock().At({i, j})),
                  1e-10);
      }
    }
    const auto h = make(.7, .8, .35);
    const auto incore = MakeAtomicDiracReference(atom, request, h, options);
    const auto direct = MakeAtomicDiracReference(atom, request, h, options,
                                                 JKAlgorithm::kDirect);
    EXPECT_NEAR(incore.Report().energy, direct.Report().energy, 1e-10);
    EXPECT_NEAR(direct.Report().electrons, 6., 1e-10);
    EXPECT_LT(direct.Report().gradient_norm, 1e-7);
    Runtime runtime;
    ExecutionContext context(runtime);
    BudgetAllocator tracked(SystemAllocator(), 64'000'000);
    const auto default_resources = AcquireDefaultResources();
    const auto default_allocations = default_resources->Stats().allocations;
    std::size_t calls = 0;
    const auto populations = AtomicDiracPopulations(6);
    const auto consume = [&](const SCFProblemView<C>& problem,
                             SCFStateView<C> state, Allocator,
                             std::size_t remaining) {
      ++calls;
      EXPECT_GT(remaining, 0U);
      EXPECT_EQ(problem.frame, incore.Frame());
      EXPECT_NEAR(SCFEnergy(problem, state), incore.Report().energy, 1e-10);
    };
    const auto report = WithAtomicDiracReference(
        atom, populations, request, h, options, JKAlgorithm::kDirect,
        tracked.GetAllocator(), context, 64'000'000, consume);
    EXPECT_TRUE(report.converged);
    EXPECT_EQ(calls, 1U);
    EXPECT_EQ(tracked.Stats().live_bytes, 0U);
    EXPECT_EQ(default_resources->Stats().allocations, default_allocations);
    EXPECT_THROW(
        WithAtomicDiracReference(atom, populations, request, h, options,
                                 JKAlgorithm::kDirect, tracked.GetAllocator(),
                                 context, 1, consume),
        ArrayError);
    EXPECT_EQ(calls, 1U);
    EXPECT_THROW(
        WithAtomicDiracReference(atom, populations, request, h, options,
                                 JKAlgorithm::kDirect, tracked.GetAllocator(),
                                 context, 64'000'000,
                                 [](const auto&, auto, Allocator, std::size_t) {
                                   throw ArrayError(ArrayErrorCode::kNumeric);
                                 }),
        ArrayError);
    EXPECT_EQ(tracked.Stats().live_bytes, 0U);
    context.Close();
    runtime.Shutdown();
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
  check.template operator()<DiracInteraction::kBreit, false>();
}

TEST(Composition, GuessBindingsKeepExplicitDensityAndBuiltinSelection) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<class Backend>(const auto& h) {
    Backend backend(mol);
    const auto bound =
        Method<std::remove_reference_t<decltype(h)>,
               typename Backend::WaveFunctionType>::Bind(h, backend);
    const auto reference =
        bound.WithInitialGuess(InitialGuessKind::kCore).Run();
    ASSERT_TRUE(reference.Report().converged);
    EXPECT_EQ(bound.Frame(), reference.Frame());
    EXPECT_EQ(bound.Identity(), reference.Identity());
    EXPECT_EQ(bound.Channels(), reference.Channels());
    EXPECT_EQ(&bound.Molecule(), &backend.Molecule());
    for (const auto kind :
         {InitialGuessKind::kMinao, InitialGuessKind::kAtom,
          InitialGuessKind::kHuckel, InitialGuessKind::kModifiedHuckel,
          InitialGuessKind::kSAP, InitialGuessKind::kCore}) {
      const auto result = bound.WithInitialGuess(kind).Run();
      ASSERT_TRUE(result.Report().converged);
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-10);
      EXPECT_LT(result.Report().gradient_norm, 1e-7);
    }
    std::array<DensityView<typename Backend::Scalar>, 2> densities;
    for (std::size_t i = 0; i < reference.Channels(); ++i) {
      densities[i] = {reference.Frame(), reference.Density(i),
                      DensitySymmetry::kHermitian};
    }
    const auto supplied = std::span(densities).first(reference.Channels());
    const auto result = bound.WithInitialDensity(supplied).Run();
    ASSERT_TRUE(result.Report().converged);
    EXPECT_EQ(result.Report().initial_guess.atomic_calculations, 0U);
    EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-10);
    densities[0].frame.identity[0] ^= 1;
    EXPECT_THROW(bound.WithInitialDensity(supplied), ArrayError);
    EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
              result.Density().StorageBegin());
    EXPECT_THROW(bound.WithInitialGuess(static_cast<InitialGuessKind>(255)),
                 ArrayError);
    EXPECT_NEAR(bound.Run().Report().energy, reference.Report().energy, 1e-10);
  };
  const auto nr =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{.7},
                  SameSpeciesCoulomb<ElectronSpecies>{.8},
                  ClampedNucleiEnergy{}, ScalarEnergy{.125}};
  check.template operator()<RHF>(nr);
  check.template operator()<ComplexRHF>(nr);
  check.template operator()<UHF>(nr);
  check.template operator()<ROHF>(nr);
  check.template operator()<GHF>(nr);
  const auto two = Hamiltonian{
      OneBody<ElectronSpecies, X2C1e<X2COneBodyOptions{.uncontract = false}>>{
          .7},
      SameSpeciesCoulomb<ElectronSpecies>{.8}, ClampedNucleiEnergy{},
      ScalarEnergy{.125}};
  check.template operator()<X2CHF>(two);
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF>(two);
#endif
}

#ifdef AUTOQC_USE_HDF5
TEST(Composition, BoundCheckpointOwnsExactRestartAndProjectedGuess) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<class Backend>(const auto& h) {
    Backend source(mol), target(mol), projected(mol);
    SCFOptions once;
    once.max_cycles = 1;
    source.WithOptions(once);
    const auto from =
        Method<std::remove_reference_t<decltype(h)>,
               typename Backend::WaveFunctionType>::Bind(h, source);
    const auto to = Method<std::remove_reference_t<decltype(h)>,
                           typename Backend::WaveFunctionType>::Bind(h, target);
    const auto guess =
        Method<std::remove_reference_t<decltype(h)>,
               typename Backend::WaveFunctionType>::Bind(h, projected);
    const auto interrupted =
        from.WithInitialGuess(InitialGuessKind::kCore).Run();
    ASSERT_FALSE(interrupted.Report().converged);
    EXPECT_EQ(to.Frame(), interrupted.Frame());
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, mol.GetAllocator(), AUTOQC_TEST_TMP_DIR,
                             "composition-restart", "scf");
      const auto path =
          SaveSCFCheckpoint(session, interrupted, "bound.chk", 2, 32);
      {
        const auto restart = LoadSCFCheckpoint(to, path.View(), 32);
        EXPECT_EQ(restart.Identity(), interrupted.Identity());
        EXPECT_EQ(restart.Frame(), interrupted.Frame());
        EXPECT_EQ(restart.Channels(), interrupted.Channels());
        to.WithRestart(restart);
        const auto orbitals = LoadSCFOrbitals(to, path.View(), 32);
        guess.WithInitialGuess(orbitals);
        auto changed_h = h;
        std::get<ScalarEnergy>(changed_h.terms).value += 1;
        const auto foreign =
            Method<decltype(changed_h),
                   typename Backend::WaveFunctionType>::Bind(changed_h, target);
        EXPECT_THROW(LoadSCFCheckpoint(foreign, path.View(), 32), ArrayError);
        EXPECT_THROW(foreign.WithRestart(restart), ArrayError);
      }
      session.Remove(session.Register("bound.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
    source.WithOptions(SCFOptions{});
    const auto reference = from.Run();
    const auto restarted = to.Run();
    const auto seeded = guess.Run();
    ASSERT_TRUE(reference.Report().converged);
    ASSERT_TRUE(restarted.Report().converged);
    ASSERT_TRUE(seeded.Report().converged);
    EXPECT_EQ(restarted.Report().initial_guess.atomic_calculations, 0U);
    EXPECT_EQ(seeded.Report().initial_guess.atomic_calculations, 0U);
    EXPECT_NEAR(restarted.Report().energy, reference.Report().energy, 1e-10);
    EXPECT_NEAR(seeded.Report().energy, reference.Report().energy, 1e-10);
    EXPECT_LT(restarted.Report().gradient_norm, 1e-7);
    EXPECT_EQ(restarted.Identity(), interrupted.Identity());
    EXPECT_EQ(restarted.Frame(), interrupted.Frame());
  };
  const auto nr =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{.7},
                  SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{.125}};
  check.template operator()<RHF>(nr);
  check.template operator()<ComplexRHF>(nr);
  check.template operator()<UHF>(nr);
  check.template operator()<ROHF>(nr);
  check.template operator()<GHF>(nr);
  const auto two = Hamiltonian{
      OneBody<ElectronSpecies, X2C1e<X2COneBodyOptions{.uncontract = false}>>{
          .7},
      SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{.125}};
  check.template operator()<X2CHF>(two);
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF>(two);
#endif
  constexpr DiracOptions physical{.light_speed = 90,
                                  .interaction = DiracInteraction::kBreit};
  const auto four = Hamiltonian{
      OneBody<ElectronSpecies, DiracModel<DiracModelOptions{90}>>{.7},
      SameSpeciesCoulomb<ElectronSpecies>{.8}, BreitInteraction{.35},
      ScalarEnergy{.125}};
  check.template operator()<DHF<physical>>(four);
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF>(four);
#endif
}

TEST(Composition, BoundProjectedOrbitalsAllowBasisAndHamiltonianChanges) {
  const auto small = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                         .MaxMemory(32)
                         .Build();
  const auto large = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .BasisFile(AUTOQC_TEST_BASIS_DIR "/6-31g.1.nw")
                         .MaxMemory(32)
                         .Build();
  RHF low(small), high(large);
  auto source_h = CompositionH{};
  auto target_h = CompositionH{};
  std::get<0>(target_h.terms).scale = .7;
  std::get<1>(target_h.terms).scale = .8;
  const auto from = Method<CompositionH, RhfWaveFunction>::Bind(source_h, low);
  const auto to = Method<CompositionH, RhfWaveFunction>::Bind(target_h, high);
  const auto source = from.WithInitialGuess(InitialGuessKind::kCore).Run();
  const auto reference = to.WithInitialGuess(InitialGuessKind::kCore).Run();
  ASSERT_TRUE(source.Report().converged);
  ASSERT_TRUE(reference.Report().converged);
  EXPECT_NE(from.Frame(), to.Frame());
  const auto projected = to.WithInitialGuess(source).Run();
  ASSERT_TRUE(projected.Report().converged);
  EXPECT_NEAR(projected.Report().energy, reference.Report().energy, 1e-10);
  std::optional<SCFCheckpointOrbitals<double>> snapshot;
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    ScratchSession session(context, small.GetAllocator(), AUTOQC_TEST_TMP_DIR,
                           "basis-projection", "scf");
    const auto path = SaveSCFCheckpoint(session, source);
    const auto exact = LoadSCFOrbitals(from, path.View(), 32);
    EXPECT_THROW(to.WithRestart(exact), ArrayError);
    snapshot.emplace(path.View(), 32, 32);
    session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
  const auto restored = to.WithInitialGuess(*snapshot).Run();
  ASSERT_TRUE(restored.Report().converged);
  EXPECT_NEAR(restored.Report().energy, reference.Report().energy, 1e-10);
  EXPECT_NEAR(restored.Report().electrons, 2., 1e-10);
  EXPECT_EQ(restored.Report().initial_guess.atomic_calculations, 0U);
}

TEST(Composition, CorrectedNativeMmfCheckpointPreservesSchemaFrameAndEnergy) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  const auto reference =
      DHF(mol).WithInitialGuess(InitialGuessKind::kCore).Run();
  ASSERT_TRUE(reference.Report().converged);
  const X2CMMF model(reference);
  const auto check = [&]<class Backend>() {
    Backend backend(mol), fresh(mol);
    const auto h = Hamiltonian{BorrowedMMF{1., std::cref(model)},
                               SameSpeciesCoulomb<ElectronSpecies>{},
                               ClampedNucleiEnergy{}, ScalarEnergy{.125}};
    const auto from =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                      backend);
    const auto to =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h, fresh);
    const std::array density{DensityView<C>{from.Frame(), model.Density(),
                                            DensitySymmetry::kHermitian}};
    const auto result = from.WithInitialDensity(density).Run();
    ASSERT_TRUE(result.Report().converged);
    ASSERT_TRUE(result.Report().energy_corrected);
    EXPECT_TRUE(to.HasEnergyCorrection());
    EXPECT_EQ(result.Frame().layout, AOFrameLayout::kNative);
    std::optional<SCFCheckpointOrbitals<C>> discovered;
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, mol.GetAllocator(), AUTOQC_TEST_TMP_DIR,
                             "mmf-checkpoint", "scf");
      const auto path = SaveSCFCheckpoint(session, result, "mmf.chk", 3, 32);
      const auto payload = MoleInput::Payload::Pack(
          mol.View(), mol.GetAllocator(), mol.MaxMemoryBytes());
      const auto specs = SCFCheckpointArrays<C>(result.Frame().dimension,
                                                result.Channels(), payload);
      CheckpointReader reader(context, mol.GetAllocator(), path.View(),
                              std::span(specs).first(14));
      std::array<std::uint64_t, 24> header{};
      IOPlan<std::uint64_t, 1> io(mol.GetAllocator(), 32);
      reader.ReadBlockInto("scf_header", {0},
                           NDArray<std::uint64_t, 1>(header, {24}), io);
      EXPECT_EQ(header[1], 4U);
      reader.Close();
      {
        const auto restart = LoadSCFCheckpoint(to, path.View(), 32);
        to.WithRestart(restart);
        const auto exact_orbitals = LoadSCFOrbitals(to, path.View(), 32);
        EXPECT_EQ(exact_orbitals.Frame(), result.Frame());
        discovered.emplace(path.View(), 64, 32);
        EXPECT_EQ(discovered->Frame(), result.Frame());
        EXPECT_TRUE(std::ranges::equal(discovered->Coefficients().Storage(),
                                       result.Coefficients().Storage()));
      }
      session.Remove(session.Register("mmf.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
    const auto restarted = to.Run();
    ASSERT_TRUE(restarted.Report().converged);
    EXPECT_TRUE(restarted.Report().energy_corrected);
    EXPECT_NEAR(restarted.Report().energy, result.Report().energy, 1e-10);
    EXPECT_NEAR(restarted.Report().VariationalEnergy(),
                result.Report().VariationalEnergy(), 1e-10);
    EXPECT_NEAR(restarted.Report().energy_correction,
                result.Report().energy_correction, 1e-13);
    EXPECT_NEAR(to.WithInitialGuess(*discovered).Run().Report().energy,
                result.Report().energy, 1e-10);
  };
  check.template operator()<X2CHF>();
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF>();
#endif
}
#endif

TEST(Composition, SMHAuxiliaryScalingMatchesIndependentCenterKernel) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(8)
                       .Build();
  BudgetAllocator tracked(mol.GetAllocator());
  const std::array hardness{.4, .2};
  const auto check = [&]<class T>() {
    std::array<T, 4> data{}, j{}, k{};
    std::array<T, 8> scratch{};
    for (std::size_t i = 0; i < data.size(); ++i) {
      if constexpr (std::same_as<T, double>) {
        data[i] = .1 * static_cast<double>(i) - .2;
      } else {
        data[i] =
            T{.1 * static_cast<double>(i) - .2, .03 * static_cast<double>(i)};
      }
    }
    const auto density = NDArray<const T, 2>(data, {2, 2}, {-2, 1}, 2)
                             .TransposeView({1, 0})
                             .Conjugate();
    const NDArray<T, 2> jout(j, {2, 2}), kout(k, {2, 2}, {1, 2});
    for (double scale : {1., .6, 0., -.4}) {
      const SMHSpatialModel model(
          mol.View(), tracked.GetAllocator(), {}, hardness, kMaxAllocation,
          AoRepresentation::kSpherical, AOFrameLayout::kNative, 1, scale);
      EXPECT_EQ(tracked.Stats().live_bytes,
                model.Bytes() - sizeof(SMHSpatialModel));
      const auto allocations = tracked.Stats().allocations;
      for (bool with_j : {true, false}) {
        for (bool with_k : {true, false}) {
          std::ranges::fill(j, T{2});
          std::ranges::fill(k, T{3});
          for (auto write : {GtoWrite::kAssign, GtoWrite::kAccumulate}) {
            model.ComputeOAOInto(model.SourceFrame(), density, {jout, kout},
                                 std::span<T>(scratch), with_j, with_k, write);
            const auto gamma = [&](std::size_t a, std::size_t b, double power) {
              const double distance = a == b ? 0 : 1.4;
              return scale *
                     std::pow(
                         std::pow(distance, power) +
                             std::pow((hardness[a] + hardness[b]) / 2, -power),
                         -1 / power);
            };
            for (std::size_t a = 0; a < 2; ++a) {
              for (std::size_t b = 0; b < 2; ++b) {
                const auto factor = write == GtoWrite::kAssign ? 1 : 2;
                T ref_j{};
                for (std::size_t p = 0; p < 2 && a == b; ++p) {
                  ref_j += gamma(a, p, 1.92) * density.At({p, p});
                }
                EXPECT_NEAR(std::abs(jout.At({a, b}) -
                                     (with_j ? T(factor) * ref_j : T{2})),
                            0., 2e-15);
                EXPECT_NEAR(std::abs(kout.At({a, b}) -
                                     (with_k ? T(factor) * gamma(a, b, 2.27) *
                                                   density.At({a, b})
                                             : T{3})),
                            0., 2e-15);
              }
            }
          }
        }
      }
      EXPECT_EQ(tracked.Stats().allocations, allocations);
      const auto saved_j = j, saved_k = k;
      EXPECT_THROW(
          model.ComputeOAOInto(model.SourceFrame(), density, {jout, kout},
                               std::span<T>(scratch).first(7)),
          ArrayError);
      EXPECT_EQ(j, saved_j);
      EXPECT_EQ(k, saved_k);
    }
  };
  check.template operator()<double>();
  check.template operator()<std::complex<double>>();
  const auto allocations = tracked.Stats().allocations;
  for (double bad : {std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_THROW(
        (SMHSpatialModel(mol.View(), tracked.GetAllocator(), {}, hardness,
                         kMaxAllocation, AoRepresentation::kSpherical,
                         AOFrameLayout::kNative, 1, bad)),
        ArrayError);
  }
  EXPECT_EQ(tracked.Stats().allocations, allocations);
  EXPECT_EQ(tracked.Stats().live_bytes, 0U);
  EXPECT_THROW(
      (SMHSpatialModel(mol.View(), tracked.GetAllocator(), {}, hardness, 1)),
      ArrayError);
  EXPECT_EQ(tracked.Stats().allocations, allocations);
}

TEST(Composition, SMHBindingsRetainPhysicalFockAcrossReferenceTypes) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(32)
                       .Build();
  const auto check = [&]<class Backend, class Provider>() {
    Backend backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore);
    const auto h = Hamiltonian{OneBody<ElectronSpecies, Provider>{.7},
                               SameSpeciesCoulomb<ElectronSpecies>{.8},
                               ClampedNucleiEnergy{}, ScalarEnergy{.125}};
    const auto bound =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                      backend);
    const auto ordinary = bound.Run();
    SMHMicroOptions options;
    options.max_iterations = 3;
    const auto result = bound.RunWithSMH(options, 0);
    ASSERT_TRUE(ordinary.Report().converged);
    ASSERT_TRUE(result.Report().converged);
    EXPECT_GT(result.Report().smh_rotations, 0U);
    EXPECT_EQ(result.Report().smh_fallbacks, 0U);
    EXPECT_NEAR(result.Report().energy, ordinary.Report().energy, 1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_EQ(result.Frame(), ordinary.Frame());
    EXPECT_EQ(result.Identity(), ordinary.Identity());
    EXPECT_EQ(result.Bytes(), ordinary.Bytes());
    double maximum = 0;
    for (std::size_t channel = 0; channel < result.Channels(); ++channel) {
      for (std::size_t i = 0; i < result.Frame().dimension; ++i) {
        for (std::size_t j = 0; j < result.Frame().dimension; ++j) {
          const auto error = std::abs(result.Fock(channel).At({i, j}) -
                                      ordinary.Fock(channel).At({i, j}));
          maximum = std::max(maximum, error);
          EXPECT_LE(error, 2e-7);
        }
      }
    }
    msg::println(
        "SMH composed dimension={} channels={} max_fock_delta={:.9e} "
        "energy_delta={:.9e} gradient={:.9e} rotations={}",
        result.Frame().dimension, result.Channels(), maximum,
        result.Report().energy - ordinary.Report().energy,
        result.Report().gradient_norm, result.Report().smh_rotations);
    const auto identity = backend.LatestResult().Identity();
    options.level_shift = -1;
    EXPECT_THROW(bound.RunWithSMH(options), ArrayError);
    EXPECT_EQ(backend.LatestResult().Identity(), identity);
  };
  check.template operator()<RHF, NonrelativisticModel>();
  check.template operator()<ComplexRHF, NonrelativisticModel>();
  check.template operator()<UHF, NonrelativisticModel>();
  check.template operator()<ROHF, NonrelativisticModel>();
  check.template operator()<GHF, NonrelativisticModel>();
  using ScalarProvider = SFX2C1e<X2COneBodyOptions{.uncontract = false}>;
  check.template operator()<RHF, ScalarProvider>();
  using SpinorProvider = X2C1e<X2COneBodyOptions{.uncontract = false}>;
  check.template operator()<X2CHF, SpinorProvider>();
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF, SpinorProvider>();
#endif
  RHF backend(mol);
  CompositionH h{};
  const auto bound = Method<CompositionH, RhfWaveFunction>::Bind(h, backend);
  const auto reference = bound.RunWithSMH();
  ASSERT_TRUE(reference.Report().converged);
  const auto available = mol.ResourceOwner()->AvailableBytes();
  ASSERT_GT(available, 1024U);
  const auto reservation =
      GtoAllocate<std::byte>(mol.GetAllocator(), available - 1024);
  // Resource-bound PMR control metadata reports exhaustion as bad_alloc.
  EXPECT_THROW(bound.RunWithSMH(), std::bad_alloc);
  EXPECT_EQ(backend.LatestResult().Identity(), reference.Identity());
  EXPECT_EQ(backend.LatestResult().Report().energy, reference.Report().energy);
}

TEST(Composition, ScalarX2CUsesTheProviderMetricForEverySpatialReference) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", .8, .6, .1)
                       .Atom("H", -.7, .5, -.2)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<class Backend>() {
    using Provider = SFX2C1e<X2COneBodyOptions{80., false}>;
    Provider provider;
    Backend backend(mol);
    backend.WithBackend(GtoBackend::kLibcint);
    const auto before = backend.Run(provider);
    auto h = Hamiltonian{OneBody<ElectronSpecies, Provider>{1., provider},
                         SameSpeciesCoulomb<ElectronSpecies>{},
                         ClampedNucleiEnergy{}, ScalarEnergy{.125}};
    const auto bound =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                      backend);
    const auto after = bound.Run();
    ASSERT_TRUE(after.Report().converged);
    EXPECT_NEAR(after.Report().energy, before.Report().energy + .125, 1e-10);
    EXPECT_NEAR(after.Report().electrons, 10., 1e-9);
    EXPECT_LT(after.Report().gradient_norm, 1e-7);
    EXPECT_EQ(after.Bytes(), before.Bytes());
    for (std::size_t i = 0; i < after.Frame().dimension; ++i) {
      for (std::size_t j = 0; j < after.Frame().dimension; ++j) {
        EXPECT_NEAR(
            std::abs(after.Overlap().At({i, j}) - before.Overlap().At({i, j})),
            0., 1e-13);
        EXPECT_NEAR(
            std::abs(after.Hcore().At({i, j}) - before.Hcore().At({i, j})), 0.,
            1e-12);
      }
    }
    std::get<0>(h.terms).model.metric_cutoff *= 2;
    int calls = 0;
    EXPECT_THROW(
        bound.WithResponse(after, [&](const auto&, std::size_t) { ++calls; }),
        ArrayError);
    EXPECT_EQ(calls, 0);
  };
  check.template operator()<RHF>();
  check.template operator()<ComplexRHF>();
  check.template operator()<UHF>();
  check.template operator()<ROHF>();
  check.template operator()<GHF>();
}

TEST(Composition, ScalarX2CUsesItsClippedMetricInTheSharedIteration) {
  auto basis =
      BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n1 1 0\n2 0 1\nEND",
                             "composition-rank", SystemAllocator());
  ASSERT_TRUE(basis);
  const auto mol =
      Mole::Create().Atom("He", 0, 0, 0).Basis(basis.Value().View()).Build();
  using Provider = SFX2C1e<X2COneBodyOptions{.uncontract = false}>;
  Provider provider;
  provider.metric_cutoff = .1;
  RHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore);
  const auto before = backend.Run(provider);
  ASSERT_TRUE(before.Report().converged);
  ASSERT_EQ(before.Report().rank, 1U);
  auto h =
      Hamiltonian{OneBody<ElectronSpecies, Provider>{1., provider},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  const auto after =
      Method<decltype(h), RhfWaveFunction>::Bind(h, backend).Run();
  ASSERT_TRUE(after.Report().converged);
  EXPECT_EQ(after.Report().rank, 1U);
  EXPECT_NEAR(after.Report().energy, before.Report().energy, 1e-10);
  EXPECT_NEAR(after.Report().electrons, 2., 1e-12);
  EXPECT_LT(after.Report().orthogonality_error, 1e-12);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_NEAR(after.Overlap().At({i, j}), before.Overlap().At({i, j}),
                  1e-13);
    }
  }
  // Original normalized AO diagonal is 1; the clipped metric differs visibly.
  EXPECT_GT(std::abs(after.Overlap().At({0, 0}) - 1.), 1e-3);
}

TEST(Composition, NativeX2CAndAtomicMeanFieldRetainTheirPhysicalPreparation) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", .8, .6, .1)
                       .Atom("H", -.7, .5, -.2)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<class Backend, class Provider>() {
    Provider provider;
    Backend backend(mol);
    backend.WithBackend(GtoBackend::kLibcint);
    const auto before = backend.Run(provider);
    auto h = Hamiltonian{OneBody<ElectronSpecies, Provider>{1., provider},
                         SameSpeciesCoulomb<ElectronSpecies>{},
                         ClampedNucleiEnergy{}};
    const auto bound =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                      backend);
    const auto after = bound.Run();
    ASSERT_TRUE(after.Report().converged);
    EXPECT_EQ(after.Frame(), before.Frame());
    EXPECT_EQ(after.Frame().dimension, 14U);
    EXPECT_EQ(after.Frame().layout, AOFrameLayout::kNative);
    EXPECT_NEAR(after.Report().energy, before.Report().energy, 1e-10);
    EXPECT_LT(after.Report().gradient_norm, 1e-7);
    EXPECT_EQ(after.Bytes(), before.Bytes());
    EXPECT_EQ(after.Report().hamiltonian_preparation.atomic_calculations,
              before.Report().hamiltonian_preparation.atomic_calculations);
    EXPECT_EQ(after.Report().hamiltonian_preparation.exact_fock_calls,
              before.Report().hamiltonian_preparation.exact_fock_calls);
    if constexpr (std::same_as<Provider, X2C1e<X2COneBodyOptions{
                                             137.03599967994, false}>>) {
      // Frozen independent PySCF 2.14 contracted-X2C matrix, same AO phases.
      EXPECT_NEAR(std::abs(after.Hcore().At({6, 12}) -
                           C(1.562939414917322, -1.166970330741302)),
                  0., 1e-8);
    } else {
      EXPECT_EQ(after.Report().hamiltonian_preparation.atomic_calculations, 2U);
    }
  };
  using Contracted = X2C1e<X2COneBodyOptions{137.03599967994, false}>;
  using ContractedAMF =
      X2CAMF<DiracOptions{.interaction = DiracInteraction::kBreit}, false>;
  check.template operator()<X2CHF, Contracted>();
  check.template operator()<X2CHF, ContractedAMF>();
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF, Contracted>();
  check.template operator()<KRHF, ContractedAMF>();
#endif
}

TEST(Composition, NativeSpinorCoulombAndResponseUseTheSameCoefficient) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<class Backend>() {
    Backend backend(mol);
    const X2C1e provider;
    const auto before = backend.Run(provider);
    auto h = Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{.7, provider},
                         SameSpeciesCoulomb<ElectronSpecies>{.8},
                         ClampedNucleiEnergy{}};
    const auto bound =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                      backend);
    const auto after = bound.Run();
    ASSERT_TRUE(after.Report().converged);
    double e1 = 0, e2 = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        const auto d = before.Density().At({j, i});
        e1 += std::real(d * before.Hcore().At({i, j}));
        e2 += .5 * std::real(d * (before.Fock().At({i, j}) -
                                  before.Hcore().At({i, j})));
      }
    }
    EXPECT_NEAR(after.Report().energy,
                before.Report().energy - .3 * e1 - .2 * e2, 1e-10);
    std::array<C, 16> d{}, raw{}, scaled{};
    for (std::size_t i = 0; i < d.size(); ++i) {
      d[i] = C{.03 * static_cast<double>(i), .01 * static_cast<double>(i % 3)};
    }
    const NDArray<const C, 3> density(d, {1, 4, 4});
    const auto raw_status = backend.WithResponse(
        before,
        [&](const auto& response, std::size_t) {
          response(before.Frame(), density, NDArray<C, 3>(raw, {1, 4, 4}));
          return 7;
        },
        kMaxAllocation, provider);
    EXPECT_EQ(raw_status, 7);
    bound.WithResponse(after, [&](const auto& response, std::size_t) {
      response(after.Frame(), density, NDArray<C, 3>(scaled, {1, 4, 4}));
    });
    for (std::size_t i = 0; i < raw.size(); ++i) {
      EXPECT_NEAR(std::abs(scaled[i] - .8 * raw[i]), 0., 1e-12);
    }
    const auto identity = backend.LatestResult().Identity();
    std::get<0>(h.terms).scale = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(bound.Run(), ArrayError);
    EXPECT_EQ(backend.LatestResult().Identity(), identity);
  };
  check.template operator()<X2CHF>();
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF>();
#endif
}

TEST(Composition, ScreenedX2CProvidersKeepMetricAndNonzeroPhysicalCorrection) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", .8, .6, .1)
                       .Atom("H", -.7, .5, -.2)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(96)
                       .Build();
  constexpr auto options = X2COneBodyOptions{.uncontract = false};
  const auto check = [&]<class Backend, class Provider>(
                         const Provider& provider) {
    Backend backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore);
    const auto before = backend.Run(provider);
    const auto h = Hamiltonian{
        OneBody<ElectronSpecies, std::reference_wrapper<const Provider>>{
            1., std::cref(provider)},
        SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
    const auto bound =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                      backend);
    const auto after = bound.Run();
    ASSERT_TRUE(after.Report().converged);
    EXPECT_NEAR(after.Report().energy, before.Report().energy, 1e-10);
    EXPECT_LT(after.Report().gradient_norm, 1e-7);
    EXPECT_EQ(after.Bytes(), before.Bytes());
    const auto unscreened = [&] {
      if constexpr (std::same_as<typename Backend::CoulombRepresentation,
                                 SpatialAo>) {
        return backend.Run(SFX2C1e<options>{});
      } else {
        return backend.Run(X2C1e<options>{});
      }
    }();
    double correction = 0;
    for (std::size_t i = 0; i < after.Frame().dimension; ++i) {
      for (std::size_t j = 0; j < after.Frame().dimension; ++j) {
        EXPECT_NEAR(
            std::abs(after.Overlap().At({i, j}) - before.Overlap().At({i, j})),
            0., 1e-13);
        EXPECT_NEAR(
            std::abs(after.Hcore().At({i, j}) - before.Hcore().At({i, j})), 0.,
            1e-12);
        correction = std::max(
            correction,
            std::abs(after.Hcore().At({i, j}) - unscreened.Hcore().At({i, j})));
      }
    }
    EXPECT_GT(correction, 1e-10);
  };
  check.template operator()<RHF>(SFX2CSAP<options>{});
  check.template operator()<GHF>(SFX2CSAP<options>{});
  const auto native = [&]<class Provider>(const Provider& provider) {
    check.template operator()<X2CHF>(provider);
#ifdef AUTOQC_USE_ZQUATEV
    check.template operator()<KRHF>(provider);
#endif
  };
  native(X2CSAP<options>{});
  native(X2CSNSO<SNSOScheme::kBoettger, options>{});
  native(X2CSNSO<SNSOScheme::kDC, options>{});
  native(X2CSNSO<SNSOScheme::kDCB, options>{});
  native(X2CSNSO<SNSOScheme::kRowDependent, options>{});
}

TEST(Composition, BorrowedMmfPreservesSourceConstantsAndReportingWithoutCopy) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("F", .3, -.2, 1.7)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                       .MaxMemory(96)
                       .Build();
  constexpr auto physical =
      DiracOptions{.interaction = DiracInteraction::kBreit};
  DHF<physical> four(mol);
  four.WithInitialGuess(InitialGuessKind::kCore);
  const auto bare = four.Run();
  ASSERT_TRUE(bare.Report().converged);
  EXPECT_NEAR(bare.Report().energy, -98.63029032103174, 1e-8);
  const auto source_h =
      Hamiltonian{OneBody<ElectronSpecies, DiracModel<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, BreitInteraction{},
                  ClampedNucleiEnergy{}, ScalarEnergy{.125}};
  const auto source =
      Method<decltype(source_h), GhfWaveFunction>::Bind(source_h, four).Run();
  ASSERT_TRUE(source.Report().converged);
  const X2CMMF model(source), bare_model(bare);
  EXPECT_NEAR(model.EnergyOffset() - bare_model.EnergyOffset(), .125, 1e-10);
  const auto check = [&]<class Backend>() {
    Backend backend(mol);
    const std::array initial{DensityView<std::complex<double>>{
        model.MakeFrame(mol.View()), model.Density(),
        DensitySymmetry::kHermitian}};
    const auto before = [&] {
      if constexpr (std::same_as<Backend, KRHF>) {
        backend.WithInitialDensity(initial, model);
      } else {
        backend.WithInitialDensity(initial);
      }
      return backend.Run(model);
    }();
    const auto available = mol.ResourceOwner()->AvailableBytes();
    auto h = Hamiltonian{BorrowedMMF{1., std::cref(model)},
                         SameSpeciesCoulomb<ElectronSpecies>{},
                         ClampedNucleiEnergy{}, ScalarEnergy{.25}};
    EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
    EXPECT_EQ(&std::get<0>(h.terms).model.get(), &model);
    const auto bound =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                      backend);
    const auto after = bound.Run();
    ASSERT_TRUE(after.Report().converged);
    EXPECT_TRUE(after.Report().energy_corrected);
    EXPECT_NEAR(after.Report().energy_correction, model.EnergyOffset(), 1e-13);
    EXPECT_NEAR(after.Report().variational_energy,
                before.Report().variational_energy + .25, 1e-10);
    EXPECT_NEAR(after.Report().energy, source.Report().energy + .25, 1e-8);
    EXPECT_LT(after.Report().gradient_norm, 1e-7);
    const auto wrong = Mole::Create()
                           .Atom("H", 0, 0, 0)
                           .Atom("F", .3, -.2, 1.8)
                           .Bohr()
                           .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.0.nw")
                           .Build();
    EXPECT_THROW(bound.HamiltonianModel().MakeFrame(wrong.View()), ArrayError);
    std::get<0>(h.terms).scale = .7;
    EXPECT_THROW(bound.Run(), ArrayError);
    EXPECT_EQ(backend.LatestResult().Identity(), after.Identity());
    std::get<0>(h.terms).scale = 1.;
    std::get<1>(h.terms).scale = .8;
    EXPECT_THROW(bound.Run(), ArrayError);
    EXPECT_EQ(backend.LatestResult().Identity(), after.Identity());
  };
  check.template operator()<X2CHF>();
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF>();
#endif
  const auto detached = [&] {
    const X2CMMF local_model(source);
    X2CHF local_method(mol);
    const auto local_h = Hamiltonian{BorrowedMMF{1., std::cref(local_model)},
                                     SameSpeciesCoulomb<ElectronSpecies>{},
                                     ClampedNucleiEnergy{}, ScalarEnergy{0}};
    return Method<decltype(local_h), GhfWaveFunction>::Bind(local_h,
                                                            local_method)
        .Run();
  }();
  EXPECT_TRUE(detached.Report().converged);
  EXPECT_NEAR(detached.Report().energy, source.Report().energy, 1e-8);
  EXPECT_TRUE(std::isfinite(std::abs(detached.Hcore().At({0, 0}))));
  using C = std::complex<double>;
  std::array<C, 144> s{}, h{}, work{};
  s.fill(C{3, 2});
  h.fill(C{7, 4});
  const auto saved_s = s, saved_h = h;
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor};
  EXPECT_THROW(
      model.Into(mol.View(), request, NDArray<C, 2>(s, {12, 12}),
                 NDArray<C, 2>(h, {12, 12}), NDArray<C, 2>(work, {12, 12}),
                 mol.GetAllocator(), context, 1),
      ArrayError);
  EXPECT_EQ(s, saved_s);
  EXPECT_EQ(h, saved_h);
  EXPECT_THROW(
      model.Into(mol.View(), request, NDArray<C, 2>(s, {12, 12}),
                 NDArray<C, 2>(s, {12, 12}), NDArray<C, 2>(work, {12, 12}),
                 mol.GetAllocator(), context, mol.MaxMemoryBytes()),
      ArrayError);
  EXPECT_EQ(s, saved_s);
  context.Close();
  runtime.Shutdown();
}

TEST(Composition, BorrowedMpSupportsCheckedBackTransformAndActiveExport) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  constexpr auto physical =
      DiracOptions{.interaction = DiracInteraction::kBreit};
  const X2CMP<physical> model(mol);
  X2CHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore);
  const auto before = backend.Run(model);
  ASSERT_TRUE(before.Report().converged);
  const auto available = mol.ResourceOwner()->AvailableBytes();
  auto h = Hamiltonian{
      OneBody<ElectronSpecies, std::reference_wrapper<const X2CMP<physical>>>{
          1., std::cref(model)},
      SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{},
      ScalarEnergy{0}};
  EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
  const auto bound = Method<decltype(h), GhfWaveFunction>::Bind(h, backend);
  const auto after = bound.Run();
  ASSERT_TRUE(after.Report().converged);
  EXPECT_NEAR(after.Report().energy, before.Report().energy, 1e-10);
  EXPECT_FALSE(after.Report().energy_corrected);
  EXPECT_EQ(after.Report().hamiltonian_preparation.atomic_calculations, 0U);
  EXPECT_EQ(model.PreparationReport().atomic_calculations, 2U);
  std::array<C, 32> actual{}, expected{};
  model.BackTransformInto(bound, after, NDArray<C, 2>(actual, {8, 4}));
  MatmulInto(model.Decoupling(), after.Coefficients(),
             NDArray<C, 2>(expected, {8, 4}));
  for (std::size_t i = 0; i < actual.size(); ++i) {
    EXPECT_NEAR(std::abs(actual[i] - expected[i]), 0., 1e-13);
  }
  const std::array<std::size_t, 4> active{0, 1, 2, 3};
  const X2CCorrActiveSpace old_space(backend, before, model, {}, active);
  const X2CCorrActiveSpace new_space(bound, after, model, {}, active);
  EXPECT_EQ(new_space.NumElectrons(), 2U);
  EXPECT_NEAR(old_space.CoreEnergy(), new_space.CoreEnergy(), 1e-13);
  for (std::size_t i = 0; i < new_space.OneBody().Size(); ++i) {
    EXPECT_NEAR(
        std::abs(new_space.OneBody().Read(i) - old_space.OneBody().Read(i)), 0.,
        1e-11);
  }
  for (std::size_t i = 0; i < new_space.TwoBody().Size(); ++i) {
    EXPECT_NEAR(
        std::abs(new_space.TwoBody().Read(i) - old_space.TwoBody().Read(i)), 0.,
        1e-11);
  }
  std::get<3>(h.terms).value = .25;
  const auto shifted = bound.Run();
  ASSERT_TRUE(shifted.Report().converged);
  EXPECT_THROW((X2CCorrActiveSpace(bound, shifted, model, {}, active)),
               ArrayError);
  EXPECT_THROW(
      model.BackTransformInto(bound, after, NDArray<C, 2>(actual, {8, 4})),
      ArrayError);
}

TEST(Composition, DiracTermSetsRetainOriginalPhysicsAndElectronicBranch) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<DiracInteraction interaction, bool with_ssss>() {
    constexpr DiracOptions physical{.interaction = interaction,
                                    .with_ssss = with_ssss};
    constexpr auto approximation = with_ssss ? CoulombApproximation::kFull
                                             : CoulombApproximation::kOmitSSSS;
    auto h = [&] {
      auto core = OneBody<ElectronSpecies, DiracModel<>>{};
      auto coulomb = SameSpeciesCoulomb<ElectronSpecies, approximation>{};
      if constexpr (interaction == DiracInteraction::kCoulomb) {
        return Hamiltonian{core, coulomb, ClampedNucleiEnergy{},
                           ScalarEnergy{.125}};
      } else if constexpr (interaction == DiracInteraction::kGaunt) {
        return Hamiltonian{core, coulomb, GauntInteraction{},
                           ClampedNucleiEnergy{}, ScalarEnergy{.125}};
      } else {
        return Hamiltonian{core, coulomb, BreitInteraction{},
                           ClampedNucleiEnergy{}, ScalarEnergy{.125}};
      }
    }();
    const auto run = [&]<class Backend>() {
      for (const auto algorithm :
           {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
        Backend backend(mol);
        backend.WithJK(algorithm).WithInitialGuess(InitialGuessKind::kCore);
        if constexpr (requires { backend.WithCoulombStaging(8); }) {
          backend.WithCoulombStaging(8);
        }
        const auto before = [&] {
          if constexpr (std::same_as<Backend, KRHF>) {
            return backend.Run(DiracHamiltonian<physical>{});
          } else {
            return backend.Run();
          }
        }();
        const auto bound =
            Method<decltype(h), typename Backend::WaveFunctionType>::Bind(
                h, backend);
        const auto after = bound.Run();
        ASSERT_TRUE(after.Report().converged);
        EXPECT_NEAR(after.Report().energy, before.Report().energy + .125,
                    1e-10);
        EXPECT_EQ(after.Frame(), before.Frame());
        EXPECT_EQ(after.Frame().layout, AOFrameLayout::kRkb);
        EXPECT_EQ(after.Frame().dimension, 8U);
        EXPECT_EQ(after.Report().rank, 8U);
        EXPECT_NEAR(after.Report().electrons, 2., 1e-10);
        EXPECT_LT(after.Report().gradient_norm, 1e-7);
        EXPECT_EQ(after.Report().dirac_preliminary_stages,
                  before.Report().dirac_preliminary_stages);
        EXPECT_EQ(after.Bytes(), before.Bytes());
        for (std::size_t i = 0; i < 8; ++i) {
          EXPECT_EQ(after.Occupations()[i], i == 4 || i == 5 ? 1. : 0.);
          for (std::size_t j = 0; j < 8; ++j) {
            EXPECT_NEAR(std::abs(after.Overlap().At({i, j}) -
                                 before.Overlap().At({i, j})),
                        0., 1e-13);
            EXPECT_NEAR(
                std::abs(after.Hcore().At({i, j}) - before.Hcore().At({i, j})),
                0., 1e-12);
          }
        }
      }
    };
    run.template operator()<DHF<physical>>();
#ifdef AUTOQC_USE_ZQUATEV
    run.template operator()<KRHF>();
#endif
  };
  check.template operator()<DiracInteraction::kCoulomb, true>();
  check.template operator()<DiracInteraction::kGaunt, true>();
  check.template operator()<DiracInteraction::kBreit, true>();
  check.template operator()<DiracInteraction::kCoulomb, false>();
}

TEST(Composition, WeightedDiracResponseMatchesIndependentOperatorCombination) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<DiracInteraction interaction, bool with_ssss>() {
    constexpr DiracOptions physical{.interaction = interaction,
                                    .with_ssss = with_ssss};
    constexpr auto approximation = with_ssss ? CoulombApproximation::kFull
                                             : CoulombApproximation::kOmitSSSS;
    using Magnetic = std::conditional_t<interaction == DiracInteraction::kGaunt,
                                        GauntInteraction, BreitInteraction>;
    auto h = [&] {
      const auto core = OneBody<ElectronSpecies, DiracModel<>>{.7};
      const auto coulomb =
          SameSpeciesCoulomb<ElectronSpecies, approximation>{.8};
      if constexpr (interaction == DiracInteraction::kCoulomb) {
        return Hamiltonian{core, coulomb, ClampedNucleiEnergy{},
                           ScalarEnergy{.125}};
      } else {
        return Hamiltonian{core, coulomb, Magnetic{.35}, ClampedNucleiEnergy{},
                           ScalarEnergy{.125}};
      }
    }();
    const auto run = [&]<class Backend>() {
      Backend backend(mol);
      backend.WithInitialGuess(InitialGuessKind::kCore);
      if constexpr (requires { backend.WithCoulombStaging(2); }) {
        backend.WithCoulombStaging(2);
      }
      const auto bound =
          Method<decltype(h), typename Backend::WaveFunctionType>::Bind(
              h, backend);
      const auto ordinary = bound.Run();
      SMHMicroOptions micro;
      micro.max_iterations = 3;
      const auto result = bound.RunWithSMH(micro, 0);
      ASSERT_TRUE(ordinary.Report().converged);
      ASSERT_TRUE(result.Report().converged);
      EXPECT_GT(result.Report().smh_rotations, 0U);
      EXPECT_EQ(result.Report().smh_fallbacks, 0U);
      EXPECT_EQ(result.Report().dirac_preliminary_stages,
                ordinary.Report().dirac_preliminary_stages);
      EXPECT_NEAR(result.Report().energy, ordinary.Report().energy, 1e-10);
      EXPECT_LT(result.Report().gradient_norm, 1e-7);
      const auto stability = bound.Stability();
      EXPECT_TRUE(stability.step.stability.root.verified);
      EXPECT_EQ(stability.step.stability.status,
                SCFStabilityStatus::kNoInstabilityFound);
      SCFStableOPTOptions diagnose;
      diagnose.max_cycles = 0;
      EXPECT_EQ(bound.StableOPT(diagnose).status,
                SCFStableOPTStatus::kNoInstabilityFound);
      const auto frame = result.Frame();
      std::array<C, 64> raw_cj{}, raw_ck{}, raw_mj{}, raw_mk{},
          response_values{};
      const auto matrix = [](auto& data) {
        return NDArray<C, 2>(data, {8, 8});
      };
      Runtime runtime;
      ExecutionContext context(runtime);
      GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                         AoRepresentation::kSpinor};
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      const auto raw = [&]<DiracOptions options>(auto& j, auto& k) {
        const RkbJKPlan plan(mol.View(), request, JKAlgorithm::kDirect,
                             RkbHamiltonian<options>{}, mol.GetAllocator(),
                             context);
        RkbJKWorkspace workspace(plan, 1, mol.GetAllocator());
        const std::array densities{DensityView<C>{frame, result.Density(),
                                                  DensitySymmetry::kHermitian}};
        const std::array outputs{JKOutput<C>{matrix(j), matrix(k)}};
        workspace.Compute(densities, outputs);
      };
      constexpr auto coulomb = DiracOptions{.with_ssss = with_ssss};
      raw.template operator()<coulomb>(raw_cj, raw_ck);
      raw.template operator()<physical>(raw_mj, raw_mk);
      double energy = NuclearRepulsion(mol.View()) + .125, magnetic_norm = 0,
             maximum = 0, norm = 0, reference_norm = 0;
      for (std::size_t i = 0; i < 8; ++i) {
        for (std::size_t j = 0; j < 8; ++j) {
          const auto k = i * 8 + j;
          const auto c = raw_cj[k] - raw_ck[k];
          const auto m = raw_mj[k] - raw_mk[k] - c;
          const auto potential = .8 * c + .35 * m;
          magnetic_norm += std::norm(m);
          const auto expected = result.Hcore().At({i, j}) + potential;
          const double error = std::abs(result.Fock().At({i, j}) - expected);
          maximum = std::max(maximum, error);
          norm = std::hypot(norm, error);
          reference_norm = std::hypot(reference_norm, std::abs(expected));
          EXPECT_LE(error, 1e-11);
          energy += std::real(result.Density().At({j, i}) *
                              (result.Hcore().At({i, j}) + .5 * potential));
        }
      }
      if constexpr (interaction == DiracInteraction::kCoulomb) {
        EXPECT_EQ(magnetic_norm, 0.);
      } else {
        EXPECT_GT(magnetic_norm, 1e-16);
      }
      EXPECT_NEAR(result.Report().energy, energy, 1e-10);
      msg::println(
          "SMH Dirac interaction={} ssss={} kr={} max_abs={:.9e} "
          "normalized_norm={:.9e} energy_error={:.9e} gradient={:.9e}",
          static_cast<int>(interaction), with_ssss, std::same_as<Backend, KRHF>,
          maximum, norm / std::max(1., reference_norm),
          result.Report().energy - energy, result.Report().gradient_norm);
      const NDArray<const C, 3> density(result.Density().Storage(), {1, 8, 8},
                                        {64, 8, 1}, result.Density().Origin());
      bound.WithResponse(result, [&](const auto& response, std::size_t) {
        response(frame, density, NDArray<C, 3>(response_values, {1, 8, 8}));
      });
      for (std::size_t i = 0; i < 64; ++i) {
        const auto c = raw_cj[i] - raw_ck[i];
        EXPECT_NEAR(std::abs(response_values[i] - .8 * c -
                             .35 * (raw_mj[i] - raw_mk[i] - c)),
                    0., 1e-11);
      }
      context.Close();
      runtime.Shutdown();
      const auto identity = backend.LatestResult().Identity();
      auto& changed_coefficient = [&]() -> double& {
        if constexpr (interaction == DiracInteraction::kCoulomb) {
          return std::get<1>(h.terms).scale;
        } else {
          return std::get<2>(h.terms).scale;
        }
      }();
      const auto original_coefficient = changed_coefficient;
      changed_coefficient = .3;
      int calls = 0;
      EXPECT_THROW(bound.WithResponse(
                       result, [&](const auto&, std::size_t) { ++calls; }),
                   ArrayError);
      EXPECT_EQ(calls, 0);
      changed_coefficient = std::numeric_limits<double>::quiet_NaN();
      EXPECT_THROW(bound.Run(), ArrayError);
      EXPECT_THROW(bound.RunWithSMH(), ArrayError);
      EXPECT_EQ(backend.LatestResult().Identity(), identity);
      changed_coefficient = original_coefficient;
    };
    run.template operator()<DHF<physical>>();
#ifdef AUTOQC_USE_ZQUATEV
    run.template operator()<KRHF>();
#endif
  };
  check.template operator()<DiracInteraction::kCoulomb, true>();
  check.template operator()<DiracInteraction::kGaunt, true>();
  check.template operator()<DiracInteraction::kBreit, true>();
  check.template operator()<DiracInteraction::kBreit, false>();
}

TEST(Composition, DiracCombinationKeepsTheNativeAugmentedHessianSolvers) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  auto h = DiracCompositionH{};
  const auto check = [&]<class Backend, class Optimizer>() {
    Backend backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore);
    const auto before = [&] {
      if constexpr (std::same_as<Backend, KRHF>) {
        return backend.RunWithOptimizer(Optimizer{}, DiracHamiltonian<>{});
      } else {
        return backend.RunWithOptimizer(Optimizer{});
      }
    }();
    const auto result =
        Method<DiracCompositionH, typename Backend::WaveFunctionType>::Bind(
            h, backend)
            .RunWithOptimizer(Optimizer{});
    ASSERT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, before.Report().energy, 1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_GT(result.Report().newton_steps, 0U);
    EXPECT_GT(result.Report().newton_hessian_calls, 0U);
    EXPECT_NEAR(result.Report().electrons, 2., 1e-10);
  };
  check.template operator()<DHF<>, SCFAH>();
  check.template operator()<DHF<>, SCFCIAH>();
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF, SCFAH>();
  check.template operator()<KRHF, SCFCIAH>();
#endif
}

TEST(Composition, DiracCorePreflightPreservesOutputAndExplicitBudget) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .Build();
  DiracCompositionH h;
  DHF backend(mol);
  const auto bound =
      Method<DiracCompositionH, GhfWaveFunction>::Bind(h, backend);
  std::array<C, 64> s{}, core{}, scratch{};
  s.fill(C{3, 2});
  core.fill(C{7, 4});
  const auto saved_s = s, saved_core = core;
  const NDArray<C, 2> overlap(s, {8, 8}), output(core, {8, 8}),
      work(scratch, {8, 8});
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  BudgetAllocator budget(mol.GetAllocator(), 1);
  EXPECT_THROW(
      bound.HamiltonianModel().Into(mol.View(), request, overlap, output, work,
                                    budget.GetAllocator(), context, 1),
      ArrayError);
  EXPECT_EQ(s, saved_s);
  EXPECT_EQ(core, saved_core);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  EXPECT_THROW(bound.HamiltonianModel().Into(mol.View(), request, overlap,
                                             overlap, work, mol.GetAllocator(),
                                             context, mol.MaxMemoryBytes()),
               ArrayError);
  EXPECT_EQ(s, saved_s);
  std::get<1>(h.terms).scale = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(bound.HamiltonianModel().Into(mol.View(), request, overlap,
                                             output, work, mol.GetAllocator(),
                                             context, mol.MaxMemoryBytes()),
               ArrayError);
  EXPECT_EQ(s, saved_s);
  EXPECT_EQ(core, saved_core);
  context.Close();
  runtime.Shutdown();
  std::get<1>(h.terms).scale = 1.;
  const auto reference = backend.Run();
  ASSERT_TRUE(reference.Report().converged);
  EXPECT_THROW(backend.Run(SkipsDiracJK(h)), ArrayError);
  EXPECT_EQ(backend.LatestResult().Identity(), reference.Identity());
}

TEST(Composition, NativePreparedCoreRejectsResourcesBeforeChangingOutput) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .Build();
  auto h = Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{},
                       SameSpeciesCoulomb<ElectronSpecies>{}};
  X2CHF backend(mol);
  const auto bound = Method<decltype(h), GhfWaveFunction>::Bind(h, backend);
  std::array<C, 16> s{}, core{}, scratch{};
  s.fill(C{3, 2});
  core.fill(C{7, 4});
  const auto saved_s = s, saved_core = core;
  const NDArray<C, 2> overlap(s, {4, 4}), output(core, {4, 4}),
      work(scratch, {4, 4});
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  BudgetAllocator budget(mol.GetAllocator(), 1);
  EXPECT_THROW(
      bound.HamiltonianModel().Into(mol.View(), request, overlap, output, work,
                                    budget.GetAllocator(), context, 1),
      ArrayError);
  EXPECT_EQ(s, saved_s);
  EXPECT_EQ(core, saved_core);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  EXPECT_THROW(bound.HamiltonianModel().Into(mol.View(), request, overlap,
                                             overlap, work, mol.GetAllocator(),
                                             context, mol.MaxMemoryBytes()),
               ArrayError);
  EXPECT_EQ(s, saved_s);
  std::get<0>(h.terms).model.metric_cutoff =
      std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(bound.HamiltonianModel().Into(mol.View(), request, overlap,
                                             output, work, mol.GetAllocator(),
                                             context, mol.MaxMemoryBytes()),
               ArrayError);
  EXPECT_EQ(s, saved_s);
  EXPECT_EQ(core, saved_core);
  context.Close();
  runtime.Shutdown();
}

#ifdef AUTOQC_USE_ZQUATEV
TEST(Composition, LegacyKramersFourComponentResponseKeepsBothCallbackForms) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .MaxMemory(64)
                       .Build();
  KRHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore);
  const DiracHamiltonian provider;
  const auto result = backend.Run(provider);
  ASSERT_TRUE(result.Report().converged);
  ASSERT_EQ(result.Frame().layout, AOFrameLayout::kRkb);
  ASSERT_EQ(result.Frame().dimension, 8U);
  std::array<C, 64> first{}, second{};
  const NDArray<const C, 3> density(result.Density().Storage(), {1, 8, 8},
                                    {64, 8, 1}, result.Density().Origin());
  backend.WithResponse(
      result,
      [&](const auto& response, std::size_t) {
        response(result.Frame(), density, NDArray<C, 3>(first, {1, 8, 8}));
      },
      kMaxAllocation, provider);
  const auto returned = backend.WithResponse(
      result,
      [&](const auto& response, std::size_t) {
        response(result.Frame(), density, NDArray<C, 3>(second, {1, 8, 8}));
        return 13;
      },
      kMaxAllocation, provider);
  EXPECT_EQ(returned, 13);
  double norm = 0;
  for (std::size_t i = 0; i < first.size(); ++i) {
    EXPECT_TRUE(std::isfinite(std::abs(first[i])));
    EXPECT_NEAR(std::abs(first[i] - second[i]), 0., 1e-13);
    norm += std::norm(first[i]);
  }
  EXPECT_GT(norm, 0.);
}
#endif

}  // namespace autoqc
