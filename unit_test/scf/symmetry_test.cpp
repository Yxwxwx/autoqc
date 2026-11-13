#include "scf/symmetry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "scf/checkpoint.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/driver.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/kdiis.hpp"
#include "scf/krhf.hpp"
#include "scf/mean_field.hpp"
#include "scf/response.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "scf/rohf.hpp"
#include "scf/smh.hpp"
#include "scf/soscf.hpp"
#include "scf/symmetry_orbitals.hpp"
#include "scf/symmetry_state.hpp"
#include "scf/uhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/allocator.hpp"
#include "utils/double_group.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/symmetry_basis.hpp"
#include "wavefunction.hpp"

namespace autoqc {
// Existing checkpoint schema stores these fields at fixed word offsets.
static_assert(std::to_underlying(SCFPointGroupWord::kDimension) == 25);
static_assert(std::to_underlying(SCFPointGroupWord::kChannels) == 26);
static_assert(std::to_underlying(SCFPointGroupWord::kRank) == 27);
static_assert(std::to_underlying(SCFPointGroupWord::kOrbitalIdentity) == 28);

using PointGroupTestH =
    Hamiltonian<OneBody<ElectronSpecies, NonrelativisticModel>,
                SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy,
                ScalarEnergy>;
using C2vSCF = SymmetrySpec<PointGroupTable<PointGroup::kC2v>>;

struct FixedSymmetryPotential {
  AOFrame frame;
  NDArray<const double, 2> matrix;
  std::uint64_t version = 0;
};
struct UnknownCovariancePotential : FixedSymmetryPotential {};
template <>
struct TermTraits<FixedSymmetryPotential> {
  static constexpr bool kValid = true;
  using Species = std::tuple<ElectronSpecies>;
};
template <>
struct TermTraits<UnknownCovariancePotential>
    : TermTraits<FixedSymmetryPotential> {};
template <class C>
struct TermEvaluator<FixedSymmetryPotential, std::tuple<DeterminantClosure<C>>,
                     std::tuple<SpatialAo>> {
  static void Validate(const FixedSymmetryPotential& p, MoleView mol,
                       NDArray<double, 2> s, NDArray<double, 2> h,
                       NDArray<double, 2> work) {
    ArrayRequire(p.frame == MakeAOFrame(mol, AoRepresentation::kSpherical),
                 ArrayErrorCode::kLayout);
    SCFCheckHermitian(p.matrix);
    ArrayCheckOutput(s, p.matrix);
    ArrayCheckOutput(h, p.matrix);
    ArrayCheckOutput(work, p.matrix);
  }
  static void AppendIdentity(const FixedSymmetryPotential& p, BasisHash& hash) {
    hash.Text("fixed-test-potential-v1");
    hash.Word(p.version);
  }
  static void AccumulateCoreInto(const FixedSymmetryPotential& p, MoleView,
                                 GtoRequest, NDArray<const double, 2>,
                                 NDArray<double, 2> output, NDArray<double, 2>,
                                 Allocator, ExecutionContext&, std::size_t) {
    CopyInto(p.matrix, output, 1., 1.);
  }
};
template <class C>
struct TermEvaluator<UnknownCovariancePotential,
                     std::tuple<DeterminantClosure<C>>, std::tuple<SpatialAo>>
    : TermEvaluator<FixedSymmetryPotential, std::tuple<DeterminantClosure<C>>,
                    std::tuple<SpatialAo>> {};
template <>
inline constexpr bool kPointGroupScalarTerm<FixedSymmetryPotential> = true;
template <class H, class S>
concept CanBindPointGroupRHF =
    requires(H& h, RHF& mf) { Method<H, RhfWaveFunction, S>::Bind(h, mf); };
using UnknownPointGroupH =
    Hamiltonian<OneBody<ElectronSpecies, NonrelativisticModel>,
                SameSpeciesCoulomb<ElectronSpecies>,
                UnknownCovariancePotential>;
static_assert(CanBindPointGroupRHF<UnknownPointGroupH, NoSymmetry>);
static_assert(!CanBindPointGroupRHF<UnknownPointGroupH, C2vSCF>);
static_assert(!CanBindPointGroupRHF<
              PointGroupTestH,
              SymmetrySpec<PointGroupTable<PointGroup::kC2v>, FixedTotalSpin>>);

Mole PointGroupWater(int charge = 0) {
  return Mole::Create()
      .Atom("O", 0, 0, 0)
      .Atom("H", 0, 1.43, 1.11)
      .Atom("H", 0, -1.43, 1.11)
      .Bohr()
      .Charge(charge)
      .Basis("sto-3g", 1)
      .MaxMemory(96)
      .Build();
}
template <class T>
void CheckPointGroupResult(const SCFResult<T>& result,
                           const SCFResult<T>& dense) {
  ASSERT_TRUE(result.Report().converged);
  EXPECT_LT(result.Report().gradient_norm, 1e-7);
  EXPECT_NEAR(result.Report().energy, dense.Report().energy, 1e-10);
  EXPECT_EQ(result.Frame(), dense.Frame());
  EXPECT_EQ(result.Report().rank, dense.Report().rank);
  for (std::size_t h = 0; h < result.Channels(); ++h) {
    for (std::size_t i = 0; i < result.Frame().dimension; ++i) {
      for (std::size_t j = 0; j < result.Frame().dimension; ++j) {
        EXPECT_LE(
            std::abs(result.Fock(h).At({i, j}) - dense.Fock(h).At({i, j})),
            2e-7);
        EXPECT_LE(std::abs(result.Density(h).At({i, j}) -
                           dense.Density(h).At({i, j})),
                  2e-7);
      }
    }
  }
}

TEST(SCFPointGroup,
     MolecularMetricOccupationsAndNativeStrategiesAgreeWithDense) {
  const auto check = [&]<class Backend>(int charge) {
    const auto mol = PointGroupWater(charge);
    Backend mf(mol);
    SCFOptions options;
    options.energy_tolerance = 1e-12;
    options.gradient_tolerance = options.density_tolerance = 1e-9;
    mf.WithOptions(options).WithInitialGuess(InitialGuessKind::kCore);
    const PointGroupTestH h{};
    const auto dense =
        Method<const PointGroupTestH, typename Backend::WaveFunctionType>::Bind(
            h, mf)
            .Run();
    const auto bound =
        Method<const PointGroupTestH, typename Backend::WaveFunctionType,
               C2vSCF>::Bind(h, mf);
    const auto first = bound.Run();
    CheckPointGroupResult(first, dense);
    PointGroupSCFOrbitals<Backend> inspect(mol, mf, PointGroup::kC2v, {},
                                           mol.GetAllocator());
    inspect.PrepareReference(first);
    PointGroupSCFRequest request;
    for (std::size_t channel = 0; channel < first.Channels(); ++channel) {
      request.occupations[channel].emplace();
      const auto irreps = inspect.Irreps(channel);
      for (std::size_t i = 0; i < irreps.size(); ++i) {
        if (first.Occupations(channel)[i] > 0) {
          ++(*request.occupations[channel])[irreps[i]];
        }
      }
    }
    const auto fixed = bound.WithSymmetry(request);
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      mf.WithJK(algorithm);
      const auto result = fixed.Run();
      CheckPointGroupResult(result, dense);
      EXPECT_NE(result.Identity(), first.Identity());
      auto sos = options;
      sos.soscf.emplace();
      sos.soscf->start_gradient = 1;
      mf.WithOptions(sos);
      const auto optimized = fixed.Run();
      CheckPointGroupResult(optimized, dense);
      EXPECT_GT(optimized.Report().soscf_steps, 0U);
      mf.WithOptions(options);
      const auto kdiis = fixed.RunWithOptimizer(SCFKDIIS{});
      CheckPointGroupResult(kdiis, dense);
      EXPECT_GT(kdiis.Report().kdiis_steps, 0U);
    }
  };
  check.template operator()<RHF>(0);
  check.template operator()<ComplexRHF>(0);
  check.template operator()<UHF>(1);
  check.template operator()<ROHF>(1);
}

TEST(SCFPointGroup, BrokenOperatorsAndRequestsPreserveTheLastAcceptedResult) {
  const auto mol = PointGroupWater();
  RHF mf(mol);
  const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
  std::array<double, 49> v{};
  auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{},
                  FixedSymmetryPotential{frame, {v, {7, 7}}, 0}};
  const auto bound = Method<decltype(h), RhfWaveFunction, C2vSCF>::Bind(h, mf);
  const auto result = bound.Run();
  ASSERT_TRUE(result.Report().converged);
  const auto retained = result.Density().StorageBegin();
  const auto available = mol.ResourceOwner()->AvailableBytes();
  v[2] = v[14] = .1;
  ++std::get<FixedSymmetryPotential>(h.terms).version;
  EXPECT_THROW(bound.Run(), ArrayError);
  EXPECT_EQ(mf.LatestResult().Density().StorageBegin(), retained);
  EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
  v.fill(0);
  PointGroupSCFRequest impossible;
  impossible.occupations[0] = std::array<std::size_t, 8>{0, 0, 0, 5};
  EXPECT_THROW(bound.WithSymmetry(impossible).Run(), ArrayError);
  EXPECT_EQ(mf.LatestResult().Density().StorageBegin(), retained);
  PointGroupSCFRequest bad;
  bad.matrix_tolerance = 0;
  EXPECT_THROW(bound.WithSymmetry(bad), ArrayError);
  bad = {};
  bad.occupations[1].emplace();
  EXPECT_THROW(bound.WithSymmetry(bad).Run(), ArrayError);
  std::array<NuclearCenter, 3> centers{};
  std::ranges::copy(mol.View().centers, centers.begin());
  centers[1].position[0] = .001;
  const auto broken = mol.WithGeometry(centers, LengthUnit::kBohr);
  RHF other(broken);
  const PointGroupTestH ordinary{};
  const auto old =
      Method<const PointGroupTestH, RhfWaveFunction>::Bind(ordinary, other)
          .Run();
  ASSERT_TRUE(old.Report().converged);
  const auto wrong =
      Method<const PointGroupTestH, RhfWaveFunction, C2vSCF>::Bind(ordinary,
                                                                   other);
  EXPECT_THROW(wrong.Run(), ArrayError);
  EXPECT_EQ(other.LatestResult().Density().StorageBegin(),
            old.Density().StorageBegin());
  const auto remaining = mol.ResourceOwner()->AvailableBytes();
  ASSERT_GT(remaining, 1024U);
  const auto reservation =
      GtoAllocate<std::byte>(mol.GetAllocator(), remaining - 1024);
  EXPECT_THROW(bound.Run(), std::bad_alloc);
  EXPECT_EQ(mf.LatestResult().Density().StorageBegin(), retained);
}

template <class Owner>
concept RvaluePointState =
    requires(Owner&& owner) { std::move(owner).PointGroupState(); };
static_assert(!RvaluePointState<SCFResult<double>>);

template <class T>
PointGroupSCFRequest PointGroupFixedRequest(const SCFResult<T>& result) {
  PointGroupSCFRequest request;
  request.origin[2] = .37;
  request.matrix_tolerance = 2e-10;
  for (std::size_t c = 0; c < result.Channels(); ++c) {
    request.occupations[c].emplace();
    const auto labels = result.PointGroupState().Irreps(c);
    for (std::size_t j = 0; j < labels.size(); ++j) {
      if (result.Occupations(c)[j] > 0) {
        ++(*request.occupations[c])[labels[j]];
      }
    }
  }
  return request;
}

#ifdef AUTOQC_USE_HDF5
static_assert(!RvaluePointState<SCFRestart<double>>);
static_assert(!RvaluePointState<SCFCheckpointOrbitals<double>>);

TEST(SCFPointGroup, CheckpointPreservesAndRevalidatesTheOrbitalSnapshot) {
  const auto check = [&]<class Backend>(int charge) {
    using T = typename Backend::Scalar;
    const auto mol = PointGroupWater(charge);
    const PointGroupTestH h{};
    Backend backend(mol), target(mol);
    const auto bound =
        Method<const PointGroupTestH, typename Backend::WaveFunctionType,
               C2vSCF>::Bind(h, backend);
    const auto unconfigured =
        Method<const PointGroupTestH, typename Backend::WaveFunctionType,
               C2vSCF>::Bind(h, target);
    const auto first = bound.WithInitialGuess(InitialGuessKind::kCore).Run();
    const auto fixed = PointGroupFixedRequest(first);
    const auto source = bound.WithSymmetry(fixed).Run();
    const auto to = unconfigured.WithSymmetry(fixed);
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, mol.GetAllocator(), AUTOQC_TEST_TMP_DIR,
                             "point-group-state", "scf");
      const auto path = SaveSCFCheckpoint(session, source, "sym.chk", 3, 32);
      const auto words = source.PointGroupState().Words();
      {
        const auto density = LoadSCFCheckpoint(to, path.View(), 32);
        EXPECT_TRUE(
            std::ranges::equal(density.PointGroupState().Words(), words));
        EXPECT_THROW(density.Coefficients(), ArrayError);
        to.WithRestart(density);
      }
      const auto restarted = to.Run();
      CheckPointGroupResult(restarted, source);
      {
        const auto orbitals = LoadSCFOrbitals(to, path.View(), 32);
        const auto discovered = LoadSCFOrbitals<T>(path.View(), 96, 32);
        EXPECT_TRUE(
            std::ranges::equal(orbitals.PointGroupState().Words(), words));
        EXPECT_TRUE(
            std::ranges::equal(discovered.PointGroupState().Words(), words));
        EXPECT_TRUE(std::ranges::equal(discovered.Coefficients().Storage(),
                                       source.Coefficients().Storage()));
        to.WithInitialGuess(discovered);
      }
      CheckPointGroupResult(to.Run(), source);
      auto request = PointGroupSCFRequest{};
      request.origin[2] = .37;
      EXPECT_THROW(LoadSCFCheckpoint(to.WithSymmetry(request), path.View(), 32),
                   ArrayError);
      const auto no_sym =
          Method<const PointGroupTestH,
                 typename Backend::WaveFunctionType>::Bind(h, target);
      EXPECT_THROW(LoadSCFCheckpoint(no_sym, path.View(), 32), std::exception);
      const auto accepted = target.LatestResult();
      const auto modify_word = [&](std::size_t offset, std::uint64_t value) {
        HdfFile file(context, mol.GetAllocator(), path.View(),
                     HdfFileMode::kReadWrite, 0, {}, nullptr, {},
                     HdfFileState::kComplete);
        auto data = file.Open<std::uint64_t, 1>("scf_point_group");
        IOPlan<std::uint64_t, 1> io(mol.GetAllocator(), 32);
        data.WriteBlock(
            {offset}, NDArray<std::uint64_t, 1>(std::span(&value, 1), {1}), io);
        data.Close();
        file.Close();
      };
      for (std::size_t offset : {std::size_t{2}, std::size_t{3},
                                 SCFPointGroupStorage::kHeaderWords}) {
        modify_word(offset, offset == 3 ? std::bit_cast<std::uint64_t>(.125)
                                        : words[offset] ^ 1);
        EXPECT_THROW(LoadSCFOrbitals(to, path.View(), 32), ArrayError);
        EXPECT_THROW(LoadSCFOrbitals<T>(path.View(), 96, 32), ArrayError);
        modify_word(offset, words[offset]);
      }
      // A density-only read is an archive, not a validation of unloaded C.
      modify_word(
          std::to_underlying(SCFPointGroupWord::kOrbitalIdentity),
          words[std::to_underlying(SCFPointGroupWord::kOrbitalIdentity)] ^ 1);
      EXPECT_NO_THROW(LoadSCFCheckpoint(to, path.View(), 32));
      EXPECT_THROW(LoadSCFOrbitals(to, path.View(), 32), ArrayError);
      EXPECT_THROW(LoadSCFOrbitals<T>(path.View(), 96, 32), ArrayError);
      modify_word(
          std::to_underlying(SCFPointGroupWord::kOrbitalIdentity),
          words[std::to_underlying(SCFPointGroupWord::kOrbitalIdentity)]);
      EXPECT_EQ(target.LatestResult().Density().data(),
                accepted.Density().data());
      EXPECT_EQ(target.LatestResult().PointGroupState().Words().data(),
                accepted.PointGroupState().Words().data());
      session.Remove(session.Register("sym.chk", ScratchUse::kCheckpoint));
      // A pre-v5 file contains no labels, even with a matching point-group ID.
      const SCFResult<T> legacy(
          mol, source.Channels(), source.Frame(), source.Identity(),
          [&](const Mole&, NDArray<T, 2> overlap, NDArray<T, 2> core,
              SCFStateView<T> state) {
            CopyInto(source.Overlap(), overlap);
            CopyInto(source.Hcore(), core);
            const auto n = source.Frame().dimension;
            for (std::size_t c = 0; c < source.Channels(); ++c) {
              CopyInto(source.Density(c), state.Density(c));
              CopyInto(source.Fock(c), state.Fock(c));
              CopyInto(source.Coefficients(c), state.Coefficients(c));
              std::ranges::copy(source.Energies(c),
                                state.energies.begin() + c * n);
              std::ranges::copy(source.Occupations(c),
                                state.occupations.begin() + c * n);
            }
            auto report = source.Report();
            report.point_group = {};
            return report;
          });
      const auto old_path =
          SaveSCFCheckpoint(session, legacy, "legacy.chk", 1, 32);
      {
        const auto restart = LoadSCFCheckpoint(to, old_path.View(), 32);
        EXPECT_TRUE(restart.PointGroupState().Empty());
        const auto orbitals = LoadSCFOrbitals(to, old_path.View(), 32);
        EXPECT_TRUE(orbitals.PointGroupState().Empty());
        const auto discovered = LoadSCFOrbitals<T>(old_path.View(), 96, 32);
        EXPECT_TRUE(discovered.PointGroupState().Empty());
        to.WithRestart(restart);
      }
      const auto restored = to.Run();
      CheckPointGroupResult(restored, source);
      EXPECT_FALSE(restored.PointGroupState().Empty());
      session.Remove(session.Register("legacy.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
  };
  check.template operator()<RHF>(0);
  check.template operator()<ComplexRHF>(0);
  check.template operator()<UHF>(1);
  check.template operator()<ROHF>(1);
}
#endif

template <class Antiunitary, class Physical = SCFIndependentOrbitals>
void CheckAdaptedNativeSpinorSCF() {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<PointGroup::kC2v>;
  using Policy = SCFAdaptedOrbitals<G, Physical, Antiunitary>;
  constexpr bool rkb = std::same_as<Physical, RkbSCFOrbitals>;
  using Representation = std::conditional_t<rkb, Rkb4C, Spinor2C>;
  using Chart = typename Policy::OrbitalChart;
  constexpr bool paired = std::same_as<Antiunitary, RequireTimeReversal>;
  constexpr std::size_t n = rkb ? 28 : 14;
  const auto mol = PointGroupWater();
  const auto frame =
      MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                  rkb ? AOFrameLayout::kRkb : AOFrameLayout::kNative,
                  rkb ? DiracOptions{}.SmallScale() : 1.);
  ASSERT_EQ(frame.dimension, n);
  BudgetAllocator budget(mol.GetAllocator(), mol.MaxMemoryBytes());
  Runtime runtime;
  ExecutionContext context(runtime);
  std::array<C, n * n> s{}, h{}, scratch{}, j{}, k{};
  const NDArray<C, 2> overlap(s, {n, n}), core(h, {n, n});
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  if constexpr (rkb) {
    RkbOneBodyInto(mol.View(), request, DiracOptions{}, overlap, core,
                   budget.GetAllocator(), context);
  } else {
    for (auto op : {GtoOperator::kOverlap, GtoOperator::kKinetic,
                    GtoOperator::kNuclear}) {
      request.op = op;
      const GtoPlan plan(request, mol.View(), GtoSymmetry::kS1,
                         budget.GetAllocator());
      const auto output = op == GtoOperator::kOverlap ? overlap
                          : op == GtoOperator::kKinetic
                              ? core
                              : NDArray<C, 2>(scratch, {n, n});
      plan.Into(mol.View(), output.AsDynamic(), budget.GetAllocator(), context);
    }
    CopyInto(NDArray<const C, 2>(scratch, {n, n}), core, C{1}, C{1});
  }
  request.op = GtoOperator::kCoulomb;
  const auto jk_plan = [&] {
    if constexpr (rkb) {
      return RkbJKPlan(mol.View(), request, JKAlgorithm::kInCore,
                       RkbHamiltonian<DiracOptions{}>{}, budget.GetAllocator(),
                       context);
    } else {
      return JKPlan<C>(mol.View(), request, JKAlgorithm::kInCore,
                       GtoSymmetry::kS1, budget.GetAllocator(), context);
    }
  }();
  using JK = std::conditional_t<rkb, RkbJKWorkspace, JKWorkspace<C>>;
  JK jk(jk_plan, 1, budget.GetAllocator());
  const std::array outputs{
      JKOutput<C>{NDArray<C, 2>(j, {n, n}), NDArray<C, 2>(k, {n, n})}};
  const auto build = [&](SCFStateView<C> state, std::span<C> effective) {
    const std::array densities{DensityView<C>{frame, state.Density(0).AsConst(),
                                              DensitySymmetry::kHermitian}};
    jk.Compute(densities, outputs);
    CopyInto(core.AsConst(), state.Fock(0));
    const std::array targets{state.Fock(0)};
    DeterminantJKClosure<GeneralSpinor, Representation>::AccumulateInto(
        1., std::span<const JKOutput<C>>(outputs),
        std::span<const NDArray<C, 2>>(targets));
    std::ranges::copy(state.fock, effective.begin());
  };
  const auto owner_resource = AcquireDefaultResources();
  const auto owner_before = owner_resource->Stats().live_bytes;
  const SCFMolecularOrbitals<PointGroup::kC2v, Physical, Antiunitary> prepared(
      mol, frame);
  const auto& adapted = prepared.View();
  const auto prepared_bytes = prepared.Bytes();
  EXPECT_EQ(
      prepared_bytes,
      sizeof(prepared) + owner_resource->Stats().live_bytes - owner_before);
  EXPECT_GE(prepared.PreparationBytes(), prepared.AdmittedBytes());
  std::array<C, n * n> dense_d{}, dense_f{}, dense_c{}, adapted_d{},
      adapted_f{}, adapted_c{};
  std::array<double, n> dense_e{}, dense_o{}, adapted_e{}, adapted_o{};
  SCFStateView<C> dense_state{frame,   1,       dense_d, dense_f,
                              dense_c, dense_e, dense_o},
      state{frame, 1, adapted_d, adapted_f, adapted_c, adapted_e, adapted_o};
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  const std::array filling{SCFOccupation{10, 0, 1}};
  const SCFProblemView<C> problem{frame, overlap.AsConst(), core.AsConst(),
                                  NuclearRepulsion(mol.View())};
  SCFWorkspace<C> dense(n, 1, budget.GetAllocator(), options),
      workspace(n, 1, budget.GetAllocator(), options);
  const auto allocations = budget.Stats().allocations;
  const auto reference = dense.Run(problem, filling, dense_state, build, false,
                                   Physical{}, nullptr);
  ASSERT_TRUE(reference.converged);
  const auto result =
      workspace.Run(problem, filling, state, build, false, adapted, nullptr);
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_NEAR(result.energy, reference.energy, 1e-9);
  double error = 0, squared = 0, norm = 0;
  for (std::size_t i = 0; i < n * n; ++i) {
    error = std::max({error, std::abs(adapted_d[i] - dense_d[i]),
                      std::abs(adapted_f[i] - dense_f[i])});
    squared += std::norm(adapted_d[i] - dense_d[i]) +
               std::norm(adapted_f[i] - dense_f[i]);
    norm += std::norm(dense_d[i]) + std::norm(dense_f[i]);
  }
  EXPECT_LT(error, 1e-8);
  EXPECT_LT(std::sqrt(squared / norm), 1e-9);
  EXPECT_LT(prepared.Action().InvarianceError(state.Density(0).AsConst()),
            1e-10);
  if constexpr (paired) {
    EXPECT_LT(
        prepared.TimeReversal().InvarianceError(state.Density(0).AsConst()),
        1e-10);
    EXPECT_LT(SymmetryKramersPairingDefect<G>(prepared.TimeReversal(),
                                              state.Coefficients(0).AsConst(),
                                              adapted.SymmetryLabels(0)),
              1e-10);
  }
  if constexpr (!rkb) {
    const auto rhf = RHF(mol)
                         .WithOptions(options)
                         .WithInitialGuess(InitialGuessKind::kCore)
                         .Run();
    EXPECT_NEAR(result.energy, rhf.Report().energy, 1e-9);
  }
  options.soscf.emplace();
  options.soscf->start_gradient = 100.;
  SCFWorkspace<C> second(n, 1, budget.GetAllocator(), options);
  SCFSOSCFWorkspace<C, Chart> steps(n, 1, budget.GetAllocator(), *options.soscf,
                                    adapted);
  const auto second_allocations = budget.Stats().allocations;
  const auto accelerated =
      second.Run(problem, filling, state, build, false, adapted, &steps);
  ASSERT_TRUE(accelerated.converged);
  EXPECT_GT(accelerated.soscf_steps, 0U);
  EXPECT_NEAR(accelerated.energy, result.energy, 1e-9);
  EXPECT_EQ(budget.Stats().allocations, second_allocations);
  if constexpr (rkb) {
    std::size_t active_count = 0;
    const auto boundary =
        -DiracOptions{}.light_speed * DiracOptions{}.light_speed;
    for (std::size_t j = 0; j < n; ++j) {
      const bool positive = adapted_e[j] > boundary;
      EXPECT_EQ(adapted.SOSCFActive(n, j), positive);
      if (!positive) {
        EXPECT_EQ(adapted_o[j], 0.);
      }
      active_count += positive;
    }
    EXPECT_EQ(active_count, n / 2);
  }
  msg::println(
      "adapted SCF rkb={} paired={} dense={:.14f} adapted={:.14f} "
      "SOSCF={:.14f} DF_abs={:.12e} DF_norm={:.12e} steps={}",
      rkb, paired, reference.energy, result.energy, accelerated.energy, error,
      std::sqrt(squared / norm), accelerated.soscf_steps);
  if constexpr (!rkb) {
    // Freeze a nonstationary point in the same physical manifold, then compare
    // full AO response projected by E with the reduced response. Scalar spectra
    // and energy agreement alone do not validate this tangent/JK connection.
    const Chart trial(NDArray<const double, 2>(adapted_o, {1, n}),
                      adapted.SymmetryLabels(0), budget.GetAllocator());
    auto displacement =
        AllocateSolverBuffer<C>(budget.GetAllocator(), trial.Coordinates());
    for (std::size_t i = 0; i < trial.Coordinates(); ++i) {
      displacement.Span()[i] = C(
          .03 * std::sin(static_cast<double>(i + 1)),
          Chart::kRealCoordinates ? 0
                                  : .02 * std::cos(static_cast<double>(i + 1)));
    }
    std::array<C, n * n> displaced{}, weighted{}, effective{};
    trial.RotateInto(
        state.Coefficients(0).AsConst(),
        NDArray<const C, 1>(displacement.Span(), {trial.Coordinates()}),
        NDArray<C, 2>(displaced, {n, n}));
    CopyInto(NDArray<const C, 2>(displaced, {n, n}), state.Coefficients(0));
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t i = 0; i < n; ++i) {
        weighted[p * n + i] = adapted_c[p * n + i] * adapted_o[i];
      }
    }
    MatmulInto(NDArray<const C, 2>(weighted, {n, n}),
               state.Coefficients(0).Adjoint(), state.Density(0));
    build(state, effective);
    EXPECT_LT(prepared.Action().InvarianceError(state.Density(0).AsConst()),
              1e-10);
    if constexpr (paired) {
      EXPECT_LT(
          prepared.TimeReversal().InvarianceError(state.Density(0).AsConst()),
          1e-10);
      EXPECT_LT(SymmetryKramersPairingDefect<G>(prepared.TimeReversal(),
                                                state.Coefficients(0).AsConst(),
                                                adapted.SymmetryLabels(0)),
                1e-10);
    }
    const auto occupation = [&](std::size_t, std::size_t i) {
      return adapted_o[i];
    };
    SCFResponseWorkspace<C> full_response(frame, BasisDigest{}, n, 1,
                                          occupation, SCFIndependentOrbitals{},
                                          budget.GetAllocator());
    SCFResponseWorkspace<C, Chart> reduced_response(
        frame, BasisDigest{}, n, 1, occupation, adapted, budget.GetAllocator());
    const auto prepare = [&](auto& response) {
      response.Rebase(
          frame, BasisDigest{}, n,
          [&](std::size_t) { return state.Coefficients(0).AsConst(); },
          [&](std::size_t) { return state.Density(0).AsConst(); },
          [&](std::size_t) { return state.Fock(0).AsConst(); }, occupation);
    };
    prepare(full_response);
    prepare(reduced_response);
    const auto nr = reduced_response.Coordinates(),
               nf = full_response.Coordinates();
    auto rg = AllocateSolverBuffer<C>(budget.GetAllocator(), nr),
         rh = AllocateSolverBuffer<C>(budget.GetAllocator(), nr),
         rv = AllocateSolverBuffer<C>(budget.GetAllocator(), nr);
    auto fg = AllocateSolverBuffer<C>(budget.GetAllocator(), nf),
         fh = AllocateSolverBuffer<C>(budget.GetAllocator(), nf),
         fv = AllocateSolverBuffer<C>(budget.GetAllocator(), nf);
    const auto& reduced_chart = reduced_response.Chart(0);
    auto links =
        AllocateSolverBuffer<std::size_t>(budget.GetAllocator(), 2 * nr);
    std::fill(fv.Span().begin(), fv.Span().end(), C{});
    const auto pairs = full_response.Chart(0).Pairs();
    for (std::size_t k = 0; k < nr; ++k) {
      ASSERT_EQ(reduced_chart.RotationMembers(k), 2U);
      rv.Span()[k] = C(.1 * std::sin(static_cast<double>(k + 1)),
                       Chart::kRealCoordinates
                           ? 0
                           : .07 * std::cos(static_cast<double>(k + 1)));
      for (std::size_t row = 0; row < 2; ++row) {
        const auto pair = reduced_chart.RotationPair(k, row);
        const auto pos = std::lower_bound(pairs.begin(), pairs.end(), pair);
        ASSERT_NE(pos, pairs.end());
        ASSERT_EQ(*pos, pair);
        links.Span()[2 * k + row] = pos - pairs.begin();
        fv.Span()[pos - pairs.begin()] = rv.Span()[k] / std::sqrt(2.);
      }
    }
    const auto response_jk = [&](const AOFrame& input_frame,
                                 NDArray<const C, 3> delta,
                                 NDArray<C, 3> output) {
      EXPECT_EQ(input_frame, frame);
      const NDArray<const C, 2> dm(delta.Storage(), {n, n},
                                   {delta.strides()[1], delta.strides()[2]},
                                   delta.Origin(), delta.IsConjugated());
      const NDArray<C, 2> fock(output.Storage(), {n, n},
                               {output.strides()[1], output.strides()[2]},
                               output.Origin());
      const std::array input{
          DensityView<C>{frame, dm, DensitySymmetry::kHermitian}};
      jk.Compute(input, outputs);
      FillInto(fock, C{});
      const std::array target{fock};
      DeterminantJKClosure<GeneralSpinor, Representation>::AccumulateInto(
          1., std::span<const JKOutput<C>>(outputs),
          std::span<const NDArray<C, 2>>(target));
    };
    const auto response_allocations = budget.Stats().allocations;
    full_response.GradientInto(NDArray<C, 1>(fg.Span(), {nf}));
    reduced_response.GradientInto(NDArray<C, 1>(rg.Span(), {nr}));
    full_response.ApplyInto(NDArray<const C, 1>(fv.Span(), {nf}),
                            NDArray<C, 1>(fh.Span(), {nf}), response_jk);
    reduced_response.ApplyInto(NDArray<const C, 1>(rv.Span(), {nr}),
                               NDArray<C, 1>(rh.Span(), {nr}), response_jk);
    double g_abs = 0, h_abs = 0, g_squared = 0, h_squared = 0, g_norm = 0,
           h_norm = 0;
    for (std::size_t k = 0; k < nr; ++k) {
      const C expected_g = (fg.Span()[links.Span()[2 * k]] +
                            fg.Span()[links.Span()[2 * k + 1]]) /
                           std::sqrt(2.);
      const C expected_h = (fh.Span()[links.Span()[2 * k]] +
                            fh.Span()[links.Span()[2 * k + 1]]) /
                           std::sqrt(2.);
      g_abs = std::max(g_abs, std::abs(expected_g - rg.Span()[k]));
      h_abs = std::max(h_abs, std::abs(expected_h - rh.Span()[k]));
      g_squared += std::norm(expected_g - rg.Span()[k]);
      h_squared += std::norm(expected_h - rh.Span()[k]);
      g_norm += std::norm(expected_g);
      h_norm += std::norm(expected_h);
    }
    EXPECT_LT(g_abs, 1e-10);
    EXPECT_LT(h_abs, 1e-10);
    EXPECT_LT(std::sqrt(g_squared / g_norm), 1e-10);
    EXPECT_LT(std::sqrt(h_squared / h_norm), 1e-10);
    EXPECT_EQ(budget.Stats().allocations, response_allocations);
    msg::println(
        "native adapted response full={} reduced={} g_abs={:.12e} "
        "g_norm={:.12e} "
        "Hv_abs={:.12e} Hv_norm={:.12e}",
        nf, nr, g_abs, std::sqrt(g_squared / g_norm), h_abs,
        std::sqrt(h_squared / h_norm));
  }
  EXPECT_EQ(prepared.Bytes(), prepared_bytes);
  context.Close();
  runtime.Shutdown();
}

TEST(SCFPointGroup, AdaptedNativeSpinorSCFMatchesDenseAndRHFWithSharedJK) {
  CheckAdaptedNativeSpinorSCF<NoTimeReversalReduction>();
}

TEST(SCFPointGroup, JointRkbSCFClosesThePhysicalElectronicBranch) {
  CheckAdaptedNativeSpinorSCF<RequireTimeReversal, RkbSCFOrbitals>();
}

using DoubleGroupNativeTestH =
    Hamiltonian<OneBody<ElectronSpecies, X2C1e<>>,
                SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy>;
using DoubleGroupDiracTestH =
    decltype(MakeDiracElectronicHamiltonian<DiracOptions{}>());
template <PointGroup group, class Antiunitary = NoTimeReversalReduction>
using DoubleGroupTestS =
    SymmetrySpec<DoublePointGroupTable<group>, NoSpinRestriction, Antiunitary>;
template <class H, class W, class S, class Backend>
concept CanBindDoubleGroup =
    requires(H& h, Backend& backend) { Method<H, W, S>::Bind(h, backend); };
static_assert(CanBindDoubleGroup<DoubleGroupNativeTestH, GhfWaveFunction,
                                 DoubleGroupTestS<PointGroup::kC2v>, X2CHF>);
static_assert(CanBindDoubleGroup<
              DoubleGroupNativeTestH, KrWaveFunction,
              DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>, KRHF>);
static_assert(!CanBindDoubleGroup<DoubleGroupNativeTestH, KrWaveFunction,
                                  DoubleGroupTestS<PointGroup::kC2v>, KRHF>);
static_assert(!CanBindDoubleGroup<DoubleGroupNativeTestH, RhfWaveFunction,
                                  DoubleGroupTestS<PointGroup::kC2v>, RHF>);
static_assert(!CanBindDoubleGroup<DoubleGroupNativeTestH, GhfWaveFunction,
                                  DoubleGroupTestS<PointGroup::kC2v>, int>);
static_assert(CanBindDoubleGroup<DoubleGroupDiracTestH, GhfWaveFunction,
                                 DoubleGroupTestS<PointGroup::kC2v>, DHF<>>);
static_assert(CanBindDoubleGroup<
              DoubleGroupDiracTestH, KrWaveFunction,
              DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>, KRHF>);
static_assert(
    !CanBindDoubleGroup<
        DoubleGroupNativeTestH, GhfWaveFunction,
        SymmetrySpec<DoublePointGroupTable<PointGroup::kC2v>, FixedSz>, X2CHF>);

// Deliberately violates the inherited provider promise; numerical preparation
// must detect the actual matrix rather than trust its registered term type.
struct DoubleGroupBrokenCore : X2C1e<> {
  BasisDigest Identity(const BasisDigest& base) const {
    BasisHash hash;
    hash.Text("test-broken-spinor-core");
    for (auto byte : X2C1e<>::Identity(base)) {
      hash.Byte(byte);
    }
    return hash.Finish();
  }
  void Into(MoleView molecule, GtoRequest request,
            NDArray<std::complex<double>, 2> overlap,
            NDArray<std::complex<double>, 2> hcore,
            NDArray<std::complex<double>, 2> scratch, Allocator allocator,
            ExecutionContext& context, std::size_t limit) const {
    X2C1e<>::Into(molecule, request, overlap, hcore, scratch, allocator,
                  context, limit);
    ArrayRequire(hcore.shape()[0] == 4, ArrayErrorCode::kShape);
    std::array<std::size_t, 4> order{};
    SpinorKramersOrderInto(molecule, order);
    hcore.At({order[0], order[0]}) += .03;
    hcore.At({order[1], order[1]}) -= .03;
  }
};
template <>
struct TermTraits<OneBody<ElectronSpecies, DoubleGroupBrokenCore>>
    : TermTraits<OneBody<ElectronSpecies, X2C1e<>>> {};
using DoubleGroupBrokenTestH =
    Hamiltonian<OneBody<ElectronSpecies, DoubleGroupBrokenCore>,
                SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy>;
static_assert(!CanBindDoubleGroup<DoubleGroupNativeTestH,
                                  ProductReference<RhfWaveFunction>,
                                  DoubleGroupTestS<PointGroup::kC2v>, X2CHF>);
static_assert(
    !CanBindDoubleGroup<
        Hamiltonian<OneBody<ElectronSpecies, DiracModel<>>,
                    SameSpeciesCoulomb<ElectronSpecies>, BreitInteraction>,
        GhfWaveFunction, DoubleGroupTestS<PointGroup::kC2v>, DHF<>>);

template <class Bound>
concept DoubleGroupHasSMH =
    requires(const Bound& bound) { bound.RunWithSMH(SMHMicroOptions{}); };
using DoubleGroupBoundTest =
    decltype(Method<const DoubleGroupNativeTestH, KrWaveFunction,
                    DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::
                 Bind(std::declval<const DoubleGroupNativeTestH&>(),
                      std::declval<KRHF&>()));
static_assert(DoubleGroupHasSMH<DoubleGroupBoundTest>);

}  // namespace autoqc

namespace autoqc {}  // namespace autoqc

namespace autoqc {}  // namespace autoqc

namespace autoqc {}  // namespace autoqc
namespace autoqc {}  // namespace autoqc

namespace autoqc {}  // namespace autoqc
namespace autoqc {}  // namespace autoqc

namespace autoqc {

using LegacySMHSignature = SMHMicroReport (
    SMHMicroWorkspace<std::complex<double>>::*)(
    SCFStateView<std::complex<double>>, std::span<const std::complex<double>>,
    std::span<const std::complex<double>>, void (*&&)(), std::nullptr_t&&);
static_assert(requires {
  static_cast<LegacySMHSignature>(
      &SMHMicroWorkspace<std::complex<double>>::template RefineInto<
          void (*)()>);
});

}  // namespace autoqc

namespace autoqc {}  // namespace autoqc

namespace autoqc {
template <class Provider>
using SymmetryX2CHamiltonian = Hamiltonian<
    OneBody<ElectronSpecies, std::reference_wrapper<const Provider>>,
    SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy, ScalarEnergy>;

// Invariant physical h with an independent frozen source: h alone cannot prove
// that the source obeys the requested group or time reversal.
struct SymmetrySourceX2CTest : X2C1e<> {
  NDArray<const std::complex<double>, 2> source;
  template <class Consume>
  void VisitSymmetrySources(Consume&& consume) const {
    consume(source);
  }
  BasisDigest Identity(const BasisDigest& base) const {
    BasisHash hash;
    for (auto byte : X2C1e<>::Identity(base)) {
      hash.Byte(byte);
    }
    for (auto d : source.shape()) {
      hash.Word(d);
    }
    for (std::size_t p = 0; p < source.shape()[0]; ++p) {
      for (std::size_t q = 0; q < source.shape()[1]; ++q) {
        hash.Word(std::bit_cast<std::uint64_t>(source.At({p, q}).real()));
        hash.Word(std::bit_cast<std::uint64_t>(source.At({p, q}).imag()));
      }
    }
    return hash.Finish();
  }
};
template <>
struct TermTraits<OneBody<ElectronSpecies, SymmetrySourceX2CTest>>
    : TermTraits<OneBody<ElectronSpecies, X2C1e<>>> {};

}  // namespace autoqc
