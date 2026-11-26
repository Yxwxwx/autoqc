#include "ci/casci.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdlib>

#include <gtest/gtest.h>

#include "ci/dmrg.hpp"
#include "mol/mole_builder.hpp"
#include "scf/ghf.hpp"
#include "scf/rhf.hpp"
#include "scf/rohf.hpp"
#include "scf/uhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#endif

namespace autoqc {

template <class T, class Operator>
static double CASCIGround(Operator& op, std::size_t n, Allocator allocator) {
  const auto count = ArrayMultiply(n, n);
  auto input = AllocateSolverBuffer<T>(allocator, count);
  auto output = AllocateSolverBuffer<T>(allocator, count);
  auto vectors = AllocateSolverBuffer<T>(allocator, count);
  auto values = AllocateSolverBuffer<double>(allocator, n);
  const NDArraySpace<T> space(n);
  const auto eye = space.Bind(input.Span(), n);
  const auto matrix = space.Bind(output.Span(), n);
  FillInto(eye, T{});
  for (auto i = 0UZ; i < n; ++i) {
    eye.At({i, i}) = T{1};
  }
  op.ApplyBlock(eye.AsConst(), matrix);
  const auto plan = SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
      space, 0, 0, 0, 0, EighWorkspace<T>(n));
  auto memory = plan.Allocate(allocator);
  ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
  SolverWorkspace work(plan, space, memory.Value().Span());
  ArrayRequire(
      EighInto(matrix.AsConst(), NDArray<double, 1>(values.Span(), {n}),
               space.Bind(vectors.Span(), n), work.Lapack()) == 0,
      ArrayErrorCode::kNumeric);
  return values.Span().front();
}

template <class HF, bool use_uno>
static double CheckCASCI(const CASCI<HF, use_uno>& casci,
                         ExecutionContext& context, Allocator allocator) {
  using T = typename HF::Scalar;
  auto energy = 0.;
  casci.WithFCISolver(context, [&](const auto& solver) {
    if constexpr (!use_uno && std::same_as<typename HF::WaveFunctionType,
                                           UhfWaveFunction>) {
      const CISpatialSectorSelection sector{casci.ActiveElectrons(0)};
      auto distributed = solver.PrepareSTP(sector, {}, &context);
      EXPECT_EQ(distributed.Dimension(), casci.ActiveSpaceDimension());
      auto op = solver.PrepareSTP(sector);
      energy = CASCIGround<T>(op, op.Dimension(), allocator);
    } else {
      auto op = solver.PrepareOperator();
      EXPECT_EQ(solver.Dimension(), casci.ActiveSpaceDimension());
      energy = CASCIGround<T>(op, solver.Dimension(), allocator);
    }
  });
  return energy;
}

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
static std::filesystem::path CASCIScratch(ExecutionContext& context) {
  auto tag = std::uint64_t(
      std::chrono::steady_clock::now().time_since_epoch().count());
  context.Broadcast(std::span(&tag, 1), 0);
  const auto* directory = std::getenv("AUTOQC_DMRG_TEST_SCRATCH");
  return std::filesystem::path(directory ? directory : AUTOQC_TEST_TMP_DIR) /
         ("casci-" + std::to_string(tag));
}

template <block2::ElemOpTypes mode, class Scalar = double, class HF,
          bool use_uno>
static void CheckBlock2(
    const CASCI<HF, use_uno>& casci, ExecutionContext& context,
    const std::filesystem::path& scratch, Allocator allocator, double expected,
    DMRGOptions options = {.stack_bytes = 32UZ * 1024 * 1024,
                           .bond_dimension = 40,
                           .energy_tolerance = 1e-9,
                           .davidson_tolerance = 1e-11}) {
  context.Validate([&] {
    if (context.Rank() == 0) {
      ArrayRequire(std::filesystem::create_directories(scratch));
    }
  });
  const auto path = scratch.string();
  {
    DMRGSolver<mode, Scalar> solver(path, allocator, context.MemoryLimit(),
                                    options, &context);
    std::array<double, 1> energy{};
    casci.SolveInto(context, solver, energy);
    EXPECT_NEAR(energy[0], expected, 3e-9);
  }
  context.Validate([&] {
    if (context.Rank() == 0) {
      std::filesystem::remove_all(scratch);
    }
  });
}
#endif

static void CheckNonrelativisticReferences(ExecutionContext& context) {
  const auto molecule = Mole::Create()
                            .Atom("Li", 0, 0, 0)
                            .Atom("H", 0, 0, 1.6)
                            .Basis("sto-3g", 1)
                            .MaxMemory(128)
                            .Build();
  const auto allocator = molecule.GetAllocator();
  RHF rhf(molecule);
  UHF uhf(molecule);
  GHF ghf(molecule);
  rhf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  uhf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  ghf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto rhf_reference = rhf.Run(context);
  const auto uhf_reference = uhf.Run(context);
  const auto ghf_reference = ghf.Run(context);
  ASSERT_TRUE(rhf_reference.Report().converged &&
              uhf_reference.Report().converged &&
              ghf_reference.Report().converged);
  constexpr std::array core{0UZ};
  constexpr std::array active{1UZ, 2UZ, 3UZ, 4UZ, 5UZ};
  constexpr std::array beta{1UZ, 3UZ, 2UZ, 5UZ, 4UZ};
  constexpr std::array ghf_core{0UZ, 1UZ};
  constexpr std::array ghf_active{2UZ, 3UZ, 4UZ, 5UZ,  6UZ,
                                  7UZ, 8UZ, 9UZ, 10UZ, 11UZ};

  EXPECT_THROW((CASCI(rhf, rhf_reference, CASCIOrbitals{active, active})),
               ArrayError);
  const CASCI restricted(rhf, rhf_reference, CASCIOrbitals{active, core});
  const CASCI unrestricted(
      uhf, uhf_reference,
      std::array{CASCIOrbitals{active, core}, CASCIOrbitals{beta, core}});
  const CASCI general(ghf, ghf_reference, CASCIOrbitals{ghf_active, ghf_core});
  EXPECT_EQ(restricted.ActiveElectrons(), 2UZ);
  EXPECT_EQ(unrestricted.ActiveElectrons(0), 1UZ);
  EXPECT_EQ(unrestricted.ActiveElectrons(1), 1UZ);
  EXPECT_EQ(general.ActiveElectrons(), 2UZ);
  EXPECT_EQ(unrestricted.ActiveSpaceDimension(), 25UZ);
  EXPECT_EQ(general.ActiveSpaceDimension(), 45UZ);
  EXPECT_TRUE(std::ranges::equal(unrestricted.ActiveOrbitals(1), beta));

  const auto energy = CheckCASCI(restricted, context, allocator);
  EXPECT_NEAR(energy, -7.882096614162122, 3e-10);
  EXPECT_NEAR(CheckCASCI(unrestricted, context, allocator), energy, 3e-10);
  EXPECT_NEAR(CheckCASCI(general, context, allocator), energy, 3e-10);
  EXPECT_LT(energy, rhf_reference.Report().energy - .01);

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  const auto scratch = CASCIScratch(context);
  CheckBlock2<block2::ElemOpTypes::SU2>(restricted, context, scratch, allocator,
                                        energy);
  CheckBlock2<block2::ElemOpTypes::SZ>(restricted, context, scratch, allocator,
                                       energy);
  CheckBlock2<block2::ElemOpTypes::SZ>(unrestricted, context, scratch,
                                       allocator, energy);
  CheckBlock2<block2::ElemOpTypes::SGF>(general, context, scratch, allocator,
                                        energy);
#endif
}

static void CheckScalarX2CReferences(ExecutionContext& context) {
  const auto molecule = Mole::Create()
                            .Atom("Li", 0, 0, 0)
                            .Basis("sto-3g", 1)
                            .MaxMemory(128)
                            .Build();
  const auto allocator = molecule.GetAllocator();
  const Hamiltonian<OneBody<ElectronSpecies, SFX2C1e<>>,
                    SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy>
      h{};
  ROHF ro_backend(molecule);
  UHF u_backend(molecule);
  ro_backend.WithSpin(1)
      .WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  u_backend.WithSpin(1)
      .WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto rohf = Method<decltype(h), RohfWaveFunction>::Bind(h, ro_backend);
  const auto uhf = Method<decltype(h), UhfWaveFunction>::Bind(h, u_backend);
  const auto ro_result = rohf.Run(context);
  const auto u_result = uhf.Run(context);
  ASSERT_TRUE(ro_result.Report().converged && u_result.Report().converged);
  const auto uno = MakeUNOs(u_result);
  constexpr std::array all{0UZ, 1UZ, 2UZ, 3UZ, 4UZ};
  constexpr std::array active{1UZ, 2UZ, 3UZ, 4UZ};
  constexpr std::array core{0UZ};
  constexpr std::array singly_occupied{1UZ};
  constexpr std::array without_singly_occupied{0UZ, 2UZ, 3UZ, 4UZ};
  EXPECT_THROW((CASCI(rohf, ro_result,
                      CASCIOrbitals{without_singly_occupied, singly_occupied})),
               ArrayError);
  EXPECT_NEAR(uno.Occupations()[1], 1., 1e-10);
  EXPECT_THROW((CASCI(uhf, u_result, uno, CASCIOrbitals{singly_occupied})),
               ArrayError);
  const CASCI ro_full(rohf, ro_result, CASCIOrbitals{all});
  const CASCI ro_frozen(rohf, ro_result, CASCIOrbitals{active, core});
  const CASCI uno_full(uhf, u_result, uno, CASCIOrbitals{all});
  const CASCI uno_frozen(uhf, u_result, uno, CASCIOrbitals{active, core});
  EXPECT_EQ(ro_frozen.ActiveElectrons(), 1UZ);
  EXPECT_EQ(uno_full.ActiveElectrons(), 3UZ);
  EXPECT_EQ(uno_frozen.ActiveElectrons(), 1UZ);
  const auto full = CheckCASCI(ro_full, context, allocator);
  const auto frozen = CheckCASCI(ro_frozen, context, allocator);
  EXPECT_NEAR(frozen, ro_result.Report().energy, 3e-10);
  EXPECT_NEAR(CheckCASCI(uno_full, context, allocator), full, 3e-10);
  const auto frozen_uno = CheckCASCI(uno_frozen, context, allocator);
  EXPECT_GE(frozen_uno + 3e-10, full);
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  const auto scratch = CASCIScratch(context);
  constexpr std::array<block2::ubond_t, 3> bonds{8, 16, 24};
  constexpr std::array noises{1e-5, 1e-6, 0.};
  constexpr std::array thresholds{1e-6, 1e-8, 1e-12};
  const DMRGOptions options{.stack_bytes = 32UZ * 1024 * 1024,
                            .bond_dimension = 8,
                            .sweeps = 6,
                            .twice_spin = 1,
                            .bond_dimensions = bonds,
                            .noises = noises,
                            .davidson_thresholds = thresholds};
  const auto path = scratch.string();
  auto invalid = options;
  constexpr std::array negative_noise{-1e-5};
  invalid.noises = negative_noise;
  EXPECT_THROW(
      (DMRGSolver<>(path, allocator, context.MemoryLimit(), invalid, &context)),
      ArrayError);
  if (context.Size() > 1) {
    const std::array noise_on_rank{context.Rank() == 0 ? 0. : 1e-5};
    auto mismatched = options;
    mismatched.noises = noise_on_rank;
    EXPECT_THROW((DMRGSolver<>(path, allocator, context.MemoryLimit(),
                               mismatched, &context)),
                 ArrayError);
  }
  CheckBlock2<block2::ElemOpTypes::SU2>(ro_frozen, context, scratch, allocator,
                                        frozen, options);
  CheckBlock2<block2::ElemOpTypes::SU2>(uno_full, context, scratch, allocator,
                                        full, options);
  CheckBlock2<block2::ElemOpTypes::SU2>(uno_frozen, context, scratch, allocator,
                                        frozen_uno, options);
#endif
}

static void CheckSpinorX2CReference(ExecutionContext& context) {
  const auto molecule = Mole::Create()
                            .Atom("O", 0., 0., 0.)
                            .Atom("H", .88, .24, .29)
                            .Atom("H", -.25, .81, -.45)
                            .Basis("sto-3g")
                            .MaxMemory(96)
                            .Build();
  constexpr X2COneBodyOptions one_body{.uncontract = false};
  const auto hamiltonian = Hamiltonian{
      OneBody<ElectronSpecies, X2C1e<one_body>>{},
      SameSpeciesCoulomb<ElectronSpecies>{.scale = .8}, ClampedNucleiEnergy{}};
  X2CHF hf(molecule);
  hf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto method =
      Method<decltype(hamiltonian), GhfWaveFunction>::Bind(hamiltonian, hf);
  const auto reference = method.Run(context);
  EXPECT_TRUE(reference.Report().converged);
  constexpr std::array core{0UZ, 1UZ, 2UZ, 3UZ, 4UZ, 5UZ, 6UZ, 7UZ};
  constexpr std::array active{8UZ, 9UZ, 10UZ, 11UZ, 12UZ, 13UZ};
  const CASCI casci(method, reference, CASCIOrbitals{active, core});
  EXPECT_EQ(casci.ActiveElectrons(), 2UZ);
  EXPECT_EQ(casci.ActiveSpaceDimension(), 15UZ);
  // Contracted spinor X2C1e reference used by FCISolver.NativeSpinor.
  constexpr double expected = -82.96832818122820;
  EXPECT_NEAR(CheckCASCI(casci, context, molecule.GetAllocator()), expected,
              2e-9);
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  CheckBlock2<block2::ElemOpTypes::SGF, std::complex<double>>(
      casci, context, CASCIScratch(context), molecule.GetAllocator(), expected);
#endif
}

TEST(CASCI, References) {
  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_CASCI_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 512UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  CheckNonrelativisticReferences(context);
  CheckScalarX2CReferences(context);
  CheckSpinorX2CReference(context);
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc
