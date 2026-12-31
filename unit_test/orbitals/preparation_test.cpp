#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <string_view>
#include <utility>

#include <gtest/gtest.h>

#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "mol/gto_types.hpp"
#include "mol/selection.hpp"
#include "orbitals/atomic.hpp"
#include "orbitals/avas.hpp"
#include "orbitals/pm.hpp"
#include "scf/guess.hpp"
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "scf/x2c.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/point_group.hpp"
#include "utils/storage.hpp"
#include "wavefunction.hpp"

#if defined(AUTOQC_TEST_SDK)
#include "ci/casci.hpp"
#include "hamiltonian.hpp"
#include "mcscf/mcscf.hpp"
#include "method.hpp"
#include "mol/mole.hpp"
#include "orbitals/prepared.hpp"
#include "scf/dhf.hpp"
#include "scf/rhf.hpp"
#include "scf/rohf.hpp"
#include "scf/x2chf.hpp"
#include "utils/double_group.hpp"
#include "utils/parallel.hpp"
#endif
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include <chrono>
#include <filesystem>
#include <span>
#include <string>

#include "ci/dmrg.hpp"
#endif
#if defined(AUTOQC_USE_HDF5)
#include "mcscf/checkpoint.hpp"
#include "utils/checkpoint.hpp"
#include "utils/scratch.hpp"
#endif

namespace autoqc {

TEST(AVAS, ExternalTargetMetricPreservesLossOutsideWorkingSpace) {
  const std::array metric{1.}, cross{0.5}, coefficients{1.};
  std::array factor{-1.}, weights{-1.}, rotation{-1.};
  const auto allocator = SystemAllocator();
  EXPECT_THROW(
      AVASTargetFactorInto<double>({metric, {1, 1}}, {cross, {1, 1}},
                                   {factor, {1, 1}}, allocator, 1e-10, 0),
      ArrayError);
  EXPECT_EQ(factor[0], -1.);
  const auto report = AVASTargetFactorInto<double>(
      {metric, {1, 1}}, {cross, {1, 1}}, {factor, {1, 1}}, allocator);
  ASSERT_EQ(report.rank, 1U);
  EXPECT_FALSE(report.spectrum_available);
  AVASBlockInto<double>({factor, {1, 1}}, {coefficients, {1, 1}},
                        {weights, {1}}, {rotation, {1, 1}}, allocator);
  EXPECT_NEAR(weights[0], 0.25, 1e-14);
  // Renormalizing the projected target in span(e1) instead gives unit weight.
  EXPECT_NEAR(weights[0] / (cross[0] * cross[0]), 1., 1e-14);
}

TEST(AVAS, SingularComplexTargetUsesOriginalRetainedMetric) {
  using T = std::complex<double>;
  const std::array metric{T{1}, T{0, 1}, T{0, -1}, T{1}};
  const std::array cross{T{0.4, -0.3}, T{-0.3, -0.4}};
  std::array<T, 2> factor{};
  const auto report = AVASTargetFactorInto<T>(
      {metric, {2, 2}}, {cross, {2, 1}}, {factor, {2, 1}}, SystemAllocator());
  ASSERT_EQ(report.rank, 1U);
  EXPECT_TRUE(report.spectrum_available);
  // Row 2 is -i times row 1. The metric has nonzero eigenvalue 2.
  EXPECT_NEAR(std::norm(factor[0]), std::norm(cross[0]), 1e-14);
  EXPECT_EQ(factor[1], T{});
}

TEST(AVAS, OccupiedVirtualCutoffAndSinglyOccupiedPolicy) {
  const std::array coefficients{1., 0., 0., 0., 0., 1., 0., 0.,
                                0., 0., 1., 0., 0., 0., 0., 1.};
  const std::array factor{.5, 0., 0., 0., 0., 0., .9, 0.};
  const std::array occupations{2., 1., 0., 0.}, energies{-2., -1., .1, .2};
  std::array<double, 16> rotation{};
  std::array<double, 4> weights{};
  std::array<OrbitalPartitionRole, 4> roles{};
  const auto run = [&](AVASOpenShell policy) {
    return SelectAVASInto<double>(
        {factor, {2, 4}}, {coefficients, {4, 4}}, occupations, energies, 2, 3,
        {}, {}, {rotation, {4, 4}}, weights, roles, SystemAllocator(),
        {.threshold = .25, .canonicalize = false, .open_shell = policy});
  };
  const auto keep = run(AVASOpenShell::kKeepSinglyOccupied);
  EXPECT_EQ(keep.active_orbitals, 3U);
  EXPECT_EQ(keep.active_electrons, 3U);
  EXPECT_EQ(keep.protected_orbitals, 1U);
  EXPECT_EQ(roles[0], OrbitalPartitionRole::kActive);
  EXPECT_DOUBLE_EQ(weights[0], .25);
  EXPECT_DOUBLE_EQ(weights[1], 0.);
  const auto together = run(AVASOpenShell::kProjectTogether);
  EXPECT_EQ(together.active_orbitals, 2U);
  EXPECT_EQ(together.active_electrons, 1U);
  EXPECT_EQ(together.protected_orbitals, 0U);
}

#if defined(AUTOQC_TEST_SDK)
static RuntimeOptions OrbitalPreparationRuntimeOptions() {
  return {.use_mpi = std::getenv("AUTOQC_ORBITALS_TEST_MPI") != nullptr,
          .topology = {.max_ranks_per_node = 2,
                       .node_threads = 4,
                       .node_memory_bytes = 128UZ * 1024 * 1024}};
}

TEST(AVAS, MolecularSpatialTargetsPrepareAnIndependentFrame) {
  constexpr AVASLabel bromine("Br 4p");
  static_assert(bromine.element == 35 && bromine.shell == 4 && bromine.l == 1);
  constexpr auto spec = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Basis("sto-3g")
                            .MaxMemory(32);
  static_assert(AVASLabel("H 1s").Count(spec) == 2);
  EXPECT_THROW((void)bromine.Count(spec), ArrayError);
  const auto mol = spec.Build();
  auto hf = RHF(mol);
  hf.WithInitialGuess(InitialGuessKind::kCore);
  const auto ref = hf.Run();
  ASSERT_TRUE(ref.Report().converged);
  const auto chosen = AVAS(hf, ref, {"H 1s"}, {.canonicalize = false});
  ASSERT_EQ(chosen.Selection().active_orbitals, 2U);
  EXPECT_EQ(chosen.Selection().active_electrons, 2U);
  EXPECT_EQ(chosen.TargetMetric().rank, 2U);
  EXPECT_EQ(chosen.AtomicTargets().labels.size(), 2U);
  EXPECT_TRUE(chosen.InactiveOrbitals().empty());
  EXPECT_NEAR(chosen.Density().At({0, 0}), 2., 1e-12);
  EXPECT_NEAR(chosen.Density().At({1, 1}), 0., 1e-12);
  const auto split = SplitPM(chosen);
  EXPECT_NEAR(split.Density().At({0, 1}), 0., 1e-12);
  const auto local = PM(chosen);
  ASSERT_TRUE(local.Localization()->converged);
  EXPECT_GT(local.Localization()->objective,
            local.Localization()->initial_objective + .1);
  EXPECT_EQ(local.Selection().active_electrons, 2U);
  EXPECT_NEAR(std::abs(local.Density().At({0, 1})), 1., 1e-12);
  const auto localized = local.Coefficients();
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      double value = 0;
      for (std::size_t p = 0; p < 2; ++p) {
        for (std::size_t q = 0; q < 2; ++q) {
          value += localized.At({i, p}) * local.Density().At({p, q}) *
                   localized.At({j, q});
        }
      }
      EXPECT_NEAR(value, ref.Density().At({i, j}), 1e-12);
    }
  }
  EXPECT_THROW(AVAS(hf, ref, {"H 2p"}), ArrayError);
  const std::initializer_list<std::string_view> invalid{"H 1p"};
  EXPECT_THROW(AVAS(hf, ref, invalid), ArrayError);
  Runtime runtime(OrbitalPreparationRuntimeOptions());
  ExecutionContext context(runtime);
  EXPECT_EQ(context.Size(), OrbitalPreparationRuntimeOptions().use_mpi ? 2 : 1);
  const auto exact = [&](const auto& orbitals) {
    const CASCI ci(hf, orbitals);
    std::pair<double, BasisDigest> result;
    ci.WithFCISolver(context, [&](const auto& solver) {
      const std::array guess{1., 0., 0., 0., 0., 0.};
      const auto state = solver.Solve({guess, {6, 1}});
      result = {state.Values()[0], state.Identity().orbitals.identity};
    });
    return result;
  };
  const auto [energy, canonical_id] = exact(chosen);
  const auto [local_energy, local_id] = exact(local);
  EXPECT_NEAR(local_energy, energy, 1e-10);
  EXPECT_NE(local_id, canonical_id);
  const MCSCF mc(
      hf, ref, MCSCFOrbitals{local.ActiveOrbitals(), local.InactiveOrbitals()},
      MCSCFSTP<>{});
  const auto casscf = mc.WithInitialOrbitals(local).Run(context, States(0));
  EXPECT_EQ(casscf.status, MCSCFStatus::kConverged);
  ASSERT_TRUE(casscf.frame);
  EXPECT_NEAR(casscf.energy, energy, 1e-10);
#if defined(AUTOQC_USE_HDF5)
  if (CheckpointWriteAvailable()) {
    const bool shared = context.Size() > 1;
    ScratchSession session(
        context, mol.GetAllocator(), AUTOQC_ORBITAL_TEST_SCRATCH, "avas-mcscf",
        "state",
        {.scope = shared ? StorageScope::kShared : StorageScope::kSerial,
         .retention = ScratchRetention::kDelete,
         .shared_path = shared});
    const auto path = SaveMCSCFCheckpoint(session, casscf);
    const auto restored = mc.WithInitialOrbitals(local).Run(
        context, States(0), MCSCFAlgorithm::kWMK,
        {.restart_checkpoint = path.View()});
    EXPECT_EQ(restored.status, MCSCFStatus::kConverged);
    EXPECT_NEAR(restored.energy, casscf.energy, 1e-10);
    ASSERT_TRUE(restored.frame);
    const auto reloaded = restored.frame->Coefficients(ref);
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        EXPECT_NEAR(reloaded.At({i, j}), localized.At({i, j}), 1e-10);
      }
    }
    session.Finish(true);
  }
#endif
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  auto tick = as<std::uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  context.Broadcast(std::span(&tick, 1), 0);
  const auto scratch =
      std::filesystem::path(AUTOQC_ORBITAL_TEST_SCRATCH) / std::to_string(tick);
  const auto ci_path = scratch / "ci", scf_path = scratch / "scf";
  context.Validate([&] {
    if (context.Rank() == 0) {
      ArrayRequire(std::filesystem::create_directories(ci_path) &&
                       std::filesystem::create_directories(scf_path),
                   ArrayErrorCode::kBackend);
    }
  });
  constexpr DMRGOptions kDMRG{.stack_bytes = 8UZ << 20,
                              .bond_dimension = 16,
                              .sweeps = 8,
                              .twice_spin = 0,
                              .energy_tolerance = 1e-11,
                              .davidson_tolerance = 1e-12};
  {
    DMRGSolver dmrg(ci_path.string(), mol.GetAllocator(), mol.MaxMemoryBytes(),
                    kDMRG, &context);
    const CASCI ci(hf, local);
    std::array<double, 1> root{};
    ci.SolveInto(context, dmrg, root);
    EXPECT_NEAR(root[0], energy, 1e-9);
  }
  {
    DMRGSolver dmrg(scf_path.string(), mol.GetAllocator(), mol.MaxMemoryBytes(),
                    kDMRG, &context);
    const MCSCF mc_dmrg(
        hf, ref,
        MCSCFOrbitals{local.ActiveOrbitals(), local.InactiveOrbitals()},
        MCSCFDMRG{dmrg});
    const auto result =
        mc_dmrg.WithInitialOrbitals(local).Run(context, States(0));
    EXPECT_EQ(result.status, MCSCFStatus::kConverged);
    EXPECT_NEAR(result.energy, energy, 1e-9);
    EXPECT_TRUE(result.frame);
  }
  context.Validate([&] {
    if (context.Rank() == 0) {
      std::filesystem::remove_all(scratch);
    }
  });
#endif
  context.Close();
  runtime.Shutdown();
}

TEST(AVAS, NitrogenPySCFOccupiedAndVirtualSpectra) {
  const auto run = []<class HF>(int charge) {
    const auto mol = Mole::Create()
                         .Atom("N", 0, 0, -1.04)
                         .Atom("N", 0, 0, 1.04)
                         .Bohr()
                         .Basis("cc-pvdz")
                         .Charge(charge)
                         .MaxMemory(96)
                         .Build();
    auto hf = HF(mol);
    hf.WithInitialGuess(InitialGuessKind::kCore);
    const auto ref = hf.Run();
    ASSERT_TRUE(ref.Report().converged);
    const auto selected =
        AVAS(hf, ref, {"N 2s", "N 2p"}, {.canonicalize = false});
    const auto spectrum = selected.SelectionWeights();
    ASSERT_EQ(selected.Selection().active_orbitals, 8U);
    EXPECT_EQ(selected.Selection().active_electrons, charge == 0 ? 10U : 9U);
    // PySCF 2.9.0 with the same ANO-RCC contractions and option 3.
    if (charge == 0) {
      EXPECT_NEAR(spectrum[1], .06404127483515755, 2e-6);
      EXPECT_NEAR(spectrum[6], .9992546409599212, 2e-6);
      EXPECT_EQ(selected.Selection().protected_orbitals, 0U);
      EXPECT_NEAR(spectrum[25], .9346471290435786, 2e-6);
    } else {
      const auto together =
          AVAS(hf, ref, {"N 2s", "N 2p"},
               {.canonicalize = false,
                .open_shell = AVASOpenShell::kProjectTogether});
      EXPECT_EQ(selected.Selection().protected_orbitals, 1U);
      EXPECT_EQ(together.Selection().active_orbitals, 8U);
      EXPECT_EQ(together.Selection().active_electrons, 9U);
      EXPECT_NEAR(spectrum[1], .06378977528795711, 2e-6);
      EXPECT_NEAR(together.SelectionWeights()[2], .9636669301758115, 2e-6);
      EXPECT_NEAR(spectrum[25], .9348665109955814, 2e-6);
    }
  };
  run.operator()<RHF>(0);
  run.operator()<ROHF>(1);
}

TEST(AVAS, NativeSpinorTargetKeepsKramersPairsInTheSamePartition) {
  using Group = DoublePointGroupTable<PointGroup::kD2h>;
  using Symmetry = SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -.7)
                       .Atom("H", 0, 0, .7)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(64)
                       .Build();
  constexpr X2COneBodyOptions kOptions{.uncontract = false};
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<kOptions>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  auto x2c = X2CHF(mol);
  x2c.WithInitialGuess(InitialGuessKind::kCore);
  const auto hf = Method<decltype(h), GhfWaveFunction, Symmetry>::Bind(h, x2c);
  Runtime runtime(OrbitalPreparationRuntimeOptions());
  ExecutionContext context(runtime);
  EXPECT_EQ(context.Size(), OrbitalPreparationRuntimeOptions().use_mpi ? 2 : 1);
  const auto ref = hf.Run(context);
  ASSERT_TRUE(ref.Report().converged);
  const auto chosen =
      AVAS(hf, ref, {"H 1s"},
           {.canonicalize = false, .kramers = KramersPolicy::kRequire});
  EXPECT_EQ(chosen.Selection().active_orbitals, 4U);
  EXPECT_EQ(chosen.Selection().active_electrons, 2U);
  const auto group = ref.PointGroupState();
  const std::array one_center{
      AtomicOrbitalTarget{MakeCenterId(mol.View(), 0), 1, 0}};
  EXPECT_THROW(AVAS(hf, ref, one_center), ArrayError);
  for (const auto i : chosen.ActiveOrbitals()) {
    EXPECT_EQ(chosen.Roles()[group.KramersPartner(i).first],
              OrbitalPartitionRole::kActive);
  }
  const auto localized = PM(chosen);
  ASSERT_TRUE(localized.Localization()->converged);
  EXPECT_LT(localized.Localization()->kramers_defect, 1e-10);
  context.Match(chosen.ActiveOrbitals(), 0, 0);
  for (const auto i : chosen.ActiveOrbitals()) {
    const auto [partner, phase] = group.KramersPartner(i);
    context.MatchWords(std::array<std::uint64_t, 5>{
        i, partner, phase == 1, group.Label(i).irrep,
        as<std::uint64_t>(std::llround(chosen.SelectionWeights()[i] * 1e10))});
  }
  // An odd-electron density in the same verified occupation eigenframe.
  // The partial pair must stay whole even when its target weight is zero.
  using T = std::complex<double>;
  std::array<T, 16> mo_identity{}, rotated{}, zero_factor{};
  std::array<double, 4> filling{}, weights{};
  std::array<OrbitalPartitionRole, 4> roles{};
  for (std::size_t i = 0; i < 4; ++i) {
    mo_identity[5 * i] = 1.;
  }
  const auto occupied = as<std::size_t>(
      std::ranges::find(ref.Occupations(), 1.) - ref.Occupations().begin());
  ASSERT_LT(occupied, 4U);
  filling[occupied] = 1.;
  const AVASDoubleGroupBlocks blocks(group, mol.GetAllocator());
  const auto odd = SelectAVASInto<T>(
      {zero_factor, {4, 4}}, {mo_identity, {4, 4}}, filling, ref.Energies(), 1,
      1, {}, {}, {rotated, {4, 4}}, weights, roles, mol.GetAllocator(),
      {.canonicalize = false}, mol.MaxMemoryBytes(), blocks);
  EXPECT_EQ(odd.active_orbitals, 2U);
  EXPECT_EQ(odd.active_electrons, 1U);
  EXPECT_EQ(odd.protected_orbitals, 2U);
  EXPECT_EQ(weights[occupied], 0.);
  EXPECT_EQ(roles[group.KramersPartner(occupied).first],
            OrbitalPartitionRole::kActive);
  context.Close();
  runtime.Shutdown();
}

TEST(AVAS, ExplicitRkbTargetUsesTheElectronicBranchAndFullMetric) {
  using T = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(32)
                       .Build();
  auto hf = DHF(mol);
  hf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  EXPECT_THROW(AVAS(hf, {"H 1s"}), ArrayError);
  const auto ref = hf.Run();
  ASSERT_TRUE(ref.Report().converged);
  std::array<T, 32> seed{};
  ASSERT_EQ(ref.Frame().dimension, 8U);
  for (std::size_t i = 0; i < 4; ++i) {
    seed[4 * i + i] = 1.;
  }
  const auto chosen =
      AVAS(hf, ref, NoPairProjectedAtomic{ref.Frame(), {seed, {8, 4}}},
           {.canonicalize = false});
  ASSERT_TRUE(chosen.NoPairIdentity());
  EXPECT_EQ(chosen.NoPairIdentity()->projector,
            ElectronicOrbitals(ref).identity);
  EXPECT_EQ(chosen.Selection().active_electrons, 2U);
  ASSERT_EQ(chosen.Selection().active_orbitals, 4U);
  // In this minimal basis the two atomic 1s pairs span the entire
  // large-component space, just like the four explicit columns above.
  const auto automatic = AVAS(hf, {"H 1s"}, {.canonicalize = false});
  EXPECT_EQ(automatic.NoPairIdentity(), chosen.NoPairIdentity());
  EXPECT_EQ(automatic.AtomicTargets().labels.size(), 4U);
  EXPECT_EQ(automatic.Selection().active_electrons, 2U);
  EXPECT_TRUE(std::ranges::equal(automatic.Roles(), chosen.Roles()));
  for (const auto i : chosen.ActiveOrbitals()) {
    EXPECT_NEAR(automatic.SelectionWeights()[i], chosen.SelectionWeights()[i],
                1e-11);
  }
  EXPECT_THROW(AVAS(hf, ref, {"H 1s"}, {}, ref.Bytes()), ArrayError);
  EXPECT_THROW(AVAS(hf, {"Br 4p"}), ArrayError);
  const auto c = chosen.Coefficients();
  const auto s = ref.Overlap();
  double small_component = 0;
  for (const auto i : chosen.ActiveOrbitals()) {
    for (std::size_t r = 4; r < 8; ++r) {
      small_component += std::norm(c.At({r, i}));
    }
    for (std::size_t j = 0; j < chosen.Rank(); ++j) {
      T value{};
      for (std::size_t p = 0; p < 8; ++p) {
        for (std::size_t q = 0; q < 8; ++q) {
          value += std::conj(c.At({p, i})) * s.At({p, q}) * c.At({q, j});
        }
      }
      EXPECT_LT(std::abs(value - T(i == j)), 1e-10);
    }
  }
  EXPECT_GT(small_component, 1e-6);
  EXPECT_EQ(std::ranges::count(chosen.Roles(), OrbitalPartitionRole::kExcluded),
            4);
}
#endif

TEST(PipekMezey, AtomicPopulationsConserveTheFullMetric) {
  const std::array coefficients{1., 0., 0., 1.}, metric{1., .6, .6, 1.};
  const std::array atoms{0UZ, 1UZ};
  std::array<double, 8> q{};
  const auto run = [&](PopulationMethod method) {
    PMPopulationsInto<double>({coefficients, {2, 2}}, {metric, {2, 2}}, atoms,
                              {q, {2, 2, 2}}, SystemAllocator(), method);
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_NEAR(q[i] + q[i + 4], metric[i], 1e-14);
    }
    EXPECT_NEAR(q[1], q[2], 1e-14);
    EXPECT_NEAR(q[5], q[6], 1e-14);
  };
  run(PopulationMethod::kMulliken);
  EXPECT_DOUBLE_EQ(q[3], 0.);
  EXPECT_DOUBLE_EQ(q[1], .3);
  run(PopulationMethod::kLowdin);
  // This metric has a positive square root with squared entries .9 and .1.
  EXPECT_NEAR(q[0], .9, 1e-14);
  EXPECT_NEAR(q[3], .1, 1e-14);
}

TEST(PipekMezey, ComplexOptimumNeedsAnImaginaryRotation) {
  using T = std::complex<double>;
  const std::array q0{T{.5}, T{0, .4}, T{0, -.4}, T{.5}};
  const std::array q1{T{.5}, T{0, -.4}, T{0, .4}, T{.5}};
  std::array<T, 8> cache{};
  std::ranges::copy(q0, cache.begin());
  std::ranges::copy(q1, cache.begin() + 4);
  std::array<T, 4> u{};
  const auto report = PipekMezeyInto<T>({cache, {2, 2, 2}}, {u, {2, 2}});
  EXPECT_TRUE(report.converged);
  EXPECT_NEAR(report.initial_objective, 1., 1e-14);
  EXPECT_NEAR(report.objective, 1.64, 1e-14);
  EXPECT_LT(report.gradient_norm, 1e-12);
  EXPECT_LT(report.unitarity_defect, 1e-14);
  EXPECT_GT(std::abs(std::imag(u[1])), .5);
  for (std::size_t a = 0; a < 2; ++a) {
    const auto& q = a == 0 ? q0 : q1;
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        T result{};
        for (std::size_t k = 0; k < 2; ++k) {
          for (std::size_t l = 0; l < 2; ++l) {
            result += std::conj(u[2 * k + i]) * q[2 * k + l] * u[2 * l + j];
          }
        }
        EXPECT_NEAR(std::abs(cache[4 * a + 2 * i + j] - result), 0., 1e-14);
      }
    }
  }
}

TEST(PipekMezey, IndependentComplexFrameTransportsANondiagonalDensity) {
  using T = std::complex<double>;
  const auto c = 1 / std::sqrt(2.);
  const std::array coefficients{T(c), T(0., c), T(0., c), T(c)};
  const std::array identity{T(1.), T{}, T{}, T(1.)};
  const std::array density{T(.6), T(.2, -.1), T(.2, .1), T(.4)};
  const std::array atom_of_ao{0UZ, 1UZ};
  std::array<T, 4> step{}, result{};
  const auto report = LocalizeOrbitalsInto<T>(
      {coefficients, {2, 2}}, {identity, {2, 2}}, {density, {2, 2}}, atom_of_ao,
      {step, {2, 2}}, {result, {2, 2}}, SystemAllocator(), {.split = false});
  EXPECT_TRUE(report.converged);
  EXPECT_NEAR(report.objective, 2., 1e-14);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      T value{};
      for (std::size_t p = 0; p < 2; ++p) {
        for (std::size_t q = 0; q < 2; ++q) {
          value +=
              std::conj(step[2 * p + i]) * density[2 * p + q] * step[2 * q + j];
        }
      }
      EXPECT_LT(std::abs(result[2 * i + j] - value), 1e-14);
    }
  }
}

TEST(PipekMezey, QuaternionTangentCanMixOppositePartners) {
  using T = std::complex<double>;
  std::array<T, 32> q{};
  const NDArray<T, 3> populations(q, {2, 4, 4});
  for (std::size_t i = 0; i < 4; ++i) {
    populations.At({0, i, i}) = i < 2 ? .8 : .2;
  }
  populations.At({0, 0, 3}) = populations.At({0, 1, 2}) = T(0., .2);
  populations.At({0, 3, 0}) = populations.At({0, 2, 1}) = T(0., -.2);
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      populations.At({1, i, j}) = T(i == j) - populations.At({0, i, j});
    }
  }
  double optimum = 0;
  for (const auto value : q) {
    optimum += std::norm(value);
  }
  const std::array signs{1., -1., 1., -1.};
  const auto project = [&](auto source, auto target) {
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        target.At({i, j}) =
            .5 * (source.At({i, j}) +
                  signs[i] * signs[j] * std::conj(source.At({i ^ 1U, j ^ 1U})));
      }
    }
  };
  std::array<T, 16> rotation{};
  const NDArray<T, 2> u(rotation, {4, 4});
  const auto report = ConstrainedPipekMezeyInto(
      populations, u, project, SystemAllocator(), {.max_sweeps = 180});
  EXPECT_TRUE(report.converged);
  EXPECT_NEAR(report.objective, optimum, 1e-12);
  EXPECT_GT(std::abs(u.At({0, 3})), .1);
  EXPECT_LT(report.unitarity_defect, 1e-12);
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      EXPECT_LT(std::abs(u.At({i ^ 1U, j ^ 1U}) -
                         signs[i] * signs[j] * std::conj(u.At({i, j}))),
                1e-12);
    }
  }
}

TEST(PipekMezey, SplittingUsesInclusiveBoundariesAndFreezesSingletons) {
  EXPECT_EQ(PMSplitGroup(.1, 2., .1, 1.9, SplitUnits::kOccupation), 0U);
  EXPECT_EQ(PMSplitGroup(1.9, 2., .1, 1.9, SplitUnits::kOccupation), 1U);
  EXPECT_EQ(PMSplitGroup(2., 2., .05, .95, SplitUnits::kFillingFraction), 2U);
  EXPECT_THROW(PMSplitGroup(.5, 1., .1, 1.9, SplitUnits::kOccupation),
               ArrayError);
  std::array q{.5, .4, .4, .5};
  std::array<double, 4> u{};
  const std::array groups{0UZ, 2UZ};
  const auto report =
      PipekMezeyInto<double>({q, {1, 2, 2}}, {u, {2, 2}}, groups);
  EXPECT_TRUE(report.converged);
  EXPECT_DOUBLE_EQ(report.initial_objective, report.objective);
  EXPECT_EQ(u, (std::array{1., 0., 0., 1.}));
  EXPECT_EQ(q, (std::array{.5, .4, .4, .5}));
}

}  // namespace autoqc
