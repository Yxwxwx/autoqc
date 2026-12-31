#include "ci/casci.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "ao2mo/fitting.hpp"
#include "ao2mo/plan.hpp"
#include "ci/abelian_space.hpp"
#include "ci/dmrg.hpp"
#include "ci/double_group_space.hpp"
#include "ci/fcisolver.hpp"
#include "ci/integrals.hpp"
#include "ci/orbital_frame.hpp"
#include "ci/sigma.hpp"
#include "ci/space.hpp"
#include "ci/spatial_space.hpp"
#include "ci/stp_sigma.hpp"
#include "df.hpp"
#include "hamiltonian.hpp"
#include "mcscf/active.hpp"
#include "mcscf/checkpoint.hpp"
#include "mcscf/integrals.hpp"
#include "mcscf/mcscf.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/reference.hpp"
#include "mcscf/root_overlap.hpp"
#include "mcscf/states.hpp"
#include "mcscf/superci.hpp"
#include "mcscf/wmk.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "orbitals/avas.hpp"
#include "orbitals/prepared.hpp"
#include "orbitals/uno.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/ghf.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "scf/rohf.hpp"
#include "scf/soscf.hpp"
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "scf/symmetry_orbitals.hpp"
#include "scf/symmetry_state.hpp"
#include "scf/uhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/cast.hpp"
#include "utils/checkpoint.hpp"
#include "utils/combinatorics.hpp"
#include "utils/double_group.hpp"
#include "utils/eigensolver.hpp"
#include "utils/group_action.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/newton.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/symmetry_basis.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include <chrono>
#include <filesystem>
#include <string>

#include <core/integral_general.hpp>
#include <core/state_info.hpp>
#endif

namespace autoqc {

template <LapackScalar T>
static void CheckWMKPanels(MCSCFWMKIntegrals<T> panels,
                           CIHamiltonianView<T> full) {
  const auto n = panels.occupied_index.size();
  double one_error = 0., two_error = 0.;
  for (auto p = 0UZ; p < n; ++p) {
    for (auto q = 0UZ; q < n; ++q) {
      one_error = std::max(one_error, std::abs(panels.one.At({p, q}) -
                                               full.one_body.At({p, q})));
      for (auto r = 0UZ; r < n; ++r) {
        for (auto s = 0UZ; s < n; ++s) {
          const std::array points{p, q, r, s};
          const auto fixed = std::ranges::count_if(points, [&](auto i) {
            return panels.occupied_index[i] < panels.occupied;
          });
          if (fixed >= 2) {
            two_error = std::max(
                two_error,
                std::abs(panels.ERI(points) - full.chemists.At({p, q, r, s})));
          }
        }
      }
    }
  }
  EXPECT_LT(one_error, 1e-10);
  EXPECT_LT(two_error, 1e-10);
  for (auto i = 0UZ; i < n; ++i) {
    if (panels.occupied_index[i] >= panels.occupied) {
      EXPECT_THROW(panels.ERI({i, i, i, i}), ArrayError);
      break;
    }
  }
  msg::println("WMK source panels one {:.3e} two {:.3e}", one_error, two_error);
}

template <class T, class Operator, class Use = std::nullptr_t>
static double CASCIGround(Operator& op, std::size_t n, Allocator allocator,
                          Use use = nullptr) {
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
  if constexpr (std::invocable<Use, std::span<const double>,
                               NDArray<const T, 2>>) {
    use(std::span<const double>(values.Span()),
        space.Bind(vectors.Span(), n).AsConst());
  } else if constexpr (!std::same_as<Use, std::nullptr_t>) {
    use(space.Column(space.Bind(vectors.Span(), n).AsConst(), 0));
  }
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
      auto distributed = solver.Prepare(sector, {}, &context);
      EXPECT_EQ(distributed.Dimension(), casci.ActiveSpaceDimension());
      auto op = solver.Prepare(sector);
      EXPECT_EQ(op.Action(), CIAction::kBinSim);
      energy = CASCIGround<T>(op, op.Dimension(), allocator);
    } else {
      auto op = solver.Prepare();
      EXPECT_EQ(op.Action(), CIAction::kBinSim);
      EXPECT_EQ(solver.Dimension(), casci.ActiveSpaceDimension());
      energy = CASCIGround<T>(op, solver.Dimension(), allocator);
    }
  });
  return energy;
}

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
static std::filesystem::path CASCIScratch(ExecutionContext& context) {
  auto tag = as<std::uint64_t>(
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

  constexpr std::array trial_active{2UZ, 1UZ};
  constexpr std::array full_columns{0UZ, 1UZ, 2UZ, 3UZ, 4UZ, 5UZ};
  {
    DF df(molecule);
    df.BuildCD(1e-11);
    RHF fitted(df.Molecule());
    fitted.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto ref = fitted.Run(context);
    ASSERT_TRUE(ref.Report().converged);
    const CASCI frozen(fitted, ref, CASCIOrbitals{active, core});
    EXPECT_NEAR(CheckCASCI(frozen, context, df.Molecule().GetAllocator()),
                energy, 1e-8);
    const CASCI all(fitted, ref, CASCIOrbitals{full_columns});
    all.WithHamiltonian(context, [&](const auto& input) {
      WithMCSCFSpatialMixedFrame<true>(
          ref, nullptr, trial_active, GtoBackend::kLibcint, 1., context,
          [&](auto, auto panels) { CheckWMKPanels(panels, input); });
    });
  }
  const CASCI full(rhf, rhf_reference, CASCIOrbitals{full_columns});
  const CASCI reduced(rhf, rhf_reference, CASCIOrbitals{trial_active, core});
  std::array<double, 36> rotation_data{};
  const NDArray<double, 2> rotation(rotation_data, {6, 6});
  EXPECT_THROW((CITrialOrbitals(rhf_reference, rotation.AsConst(),
                                context.MemoryLimit())),
               ArrayError);
  for (auto p : full_columns) {
    rotation.At({p, p}) = 1.;
  }
  rotation.At({0, 0}) = rotation.At({2, 2}) = std::cos(.2);
  rotation.At({0, 2}) = std::sin(.2);
  rotation.At({2, 0}) = -std::sin(.2);
  const CITrialOrbitals trial(rhf_reference, rotation.AsConst(),
                              context.MemoryLimit());
  full.WithHamiltonian(context, [&](const auto& hf_input) {
    constexpr std::array wmk_columns{0UZ, 2UZ, 1UZ};
    WithMCSCFSpatialMixedFrame<true>(
        rhf_reference, nullptr, wmk_columns, GtoBackend::kLibcint, 1., context,
        [&](auto, auto panels) { CheckWMKPanels(panels, hf_input); });
    const auto h = [&](std::size_t p, std::size_t q) {
      double value = 0.;
      for (auto i : full_columns) {
        for (auto j : full_columns) {
          value += rotation.At({i, p}) * hf_input.one_body.At({i, j}) *
                   rotation.At({j, q});
        }
      }
      return value;
    };
    const auto g = [&](std::size_t p, std::size_t q, std::size_t r,
                       std::size_t s) {
      double value = 0.;
      for (auto i : full_columns) {
        for (auto j : full_columns) {
          for (auto k : full_columns) {
            for (auto l : full_columns) {
              value += rotation.At({i, p}) * rotation.At({j, q}) *
                       rotation.At({k, r}) * rotation.At({l, s}) *
                       hf_input.chemists.At({i, j, k, l});
            }
          }
        }
      }
      return value;
    };
    const auto c = trial.Coefficients(rhf_reference);
    const AO2MOSelection<double> selected{rhf_reference.Frame(),
                                          MCSCFMixedVersion(rhf_reference, c),
                                          c, wmk_columns};
    std::array<double, 81> packed_values{};
    const NDArray<double, 4> packed(packed_values, {3, 3, 3, 3});
    BudgetAllocator insufficient(allocator, packed.Bytes());
    ASSERT_FALSE(TryMCSCFSpatialPackedCoulombInto(
        molecule, GtoBackend::kLibcint, .5, selected, selected, selected,
        packed, {}, insufficient, context));
    EXPECT_EQ(insufficient.Stats().peak_bytes, 0UZ);
    BudgetAllocator packing_budget(allocator, 16UZ << 20);
    for (const auto provider : {GtoBackend::kLibcint
#if defined(AUTOQC_USE_MD) && AUTOQC_USE_MD
                                ,
                                GtoBackend::kMd
#endif
         }) {
      FillInto(packed, 0.);
      ASSERT_TRUE(TryMCSCFSpatialPackedCoulombInto(
          molecule, provider, .5, selected, selected, selected, packed, {},
          packing_budget, context));
      EXPECT_EQ(packing_budget.Stats().live_bytes, 0UZ);
      const auto unpacked_reference = packed_values;
      BudgetAllocator resident_budget(allocator, 16UZ << 20);
      const auto pairs =
          PairCount(rhf_reference.Frame().dimension, PairKind::kSymmetric);
      const auto resident = MCSCFPrepareSphericalCoulomb(
          molecule, provider, pairs, resident_budget, context, true);
      FillInto(packed, 0.);
      ASSERT_TRUE(TryMCSCFSpatialPackedCoulombInto(
          molecule, provider, .5, selected, selected, selected, packed, {},
          packing_budget, context, resident.Span()));
      EXPECT_EQ(packing_budget.Stats().live_bytes, 0UZ);
      for (auto i = 0UZ; i < packed_values.size(); ++i) {
        EXPECT_NEAR(packed_values[i], unpacked_reference[i], 1e-13);
      }
      for (auto i = 0UZ; i < wmk_columns.size(); ++i) {
        for (auto j = 0UZ; j < wmk_columns.size(); ++j) {
          for (auto k = 0UZ; k < wmk_columns.size(); ++k) {
            for (auto l = 0UZ; l < wmk_columns.size(); ++l) {
              EXPECT_NEAR(packed.At({i, j, k, l}),
                          .5 * g(wmk_columns[i], wmk_columns[j], wmk_columns[k],
                                 wmk_columns[l]),
                          1e-11);
            }
          }
        }
      }
    }
    WithMCSCFSpatialMixedFrame<true>(
        rhf_reference, &trial, wmk_columns, GtoBackend::kLibcint, 1., context,
        [&](auto, auto panels) {
          EXPECT_EQ(panels.one.shape()[0], wmk_columns.size());
          EXPECT_EQ(panels.cross.Size(), 0UZ);
          EXPECT_FALSE(panels.IsElectronic(3));
          for (auto p : wmk_columns) {
            for (auto q : wmk_columns) {
              EXPECT_NEAR(panels.OneBody(p, q), h(p, q), 1e-11);
              for (auto r : wmk_columns) {
                for (auto s : wmk_columns) {
                  EXPECT_NEAR(panels.ERI({p, q, r, s}), g(p, q, r, s), 1e-11);
                }
              }
            }
          }
        },
        context.MemoryLimit(), true);
    reduced.WithHamiltonian(
        context,
        [&](const auto& input) {
          EXPECT_NE(input.identity.orbitals.identity,
                    hf_input.identity.orbitals.identity);
          const auto core_energy =
              hf_input.core_energy + 2 * h(0, 0) + g(0, 0, 0, 0);
          EXPECT_NEAR(input.core_energy, core_energy, 1e-10);
          for (auto i = 0UZ; i < trial_active.size(); ++i) {
            for (auto j = 0UZ; j < trial_active.size(); ++j) {
              const auto p = trial_active[i], q = trial_active[j];
              EXPECT_NEAR(input.one_body.At({i, j}),
                          h(p, q) + 2 * g(p, q, 0, 0) - g(p, 0, 0, q), 1e-10);
              for (auto k = 0UZ; k < trial_active.size(); ++k) {
                for (auto l = 0UZ; l < trial_active.size(); ++l) {
                  EXPECT_NEAR(input.chemists.At({i, j, k, l}),
                              g(p, q, trial_active[k], trial_active[l]), 1e-10);
                }
              }
            }
          }
          const auto p = trial_active[0];
          const auto full_determinant =
              hf_input.core_energy + 2 * h(0, 0) + 2 * h(p, p) + g(0, 0, 0, 0) +
              g(p, p, p, p) + 4 * g(p, p, 0, 0) - 2 * g(p, 0, 0, p);
          EXPECT_NEAR(input.core_energy + 2 * input.one_body.At({0, 0}) +
                          input.chemists.At({0, 0, 0, 0}),
                      full_determinant, 1e-10);
          constexpr std::array occupied{0UZ, 2UZ, 1UZ};
          WithMCSCFSpatialMixedFrame(
              rhf_reference, &trial, occupied, GtoBackend::kLibcint, 1.,
              context, [&](auto, auto one, auto two) {
                std::array<double, 4> normal_h{};
                std::array<double, 16> normal_g{};
                const NDArray<double, 2> dh(normal_h, {2, 2});
                const NDArray<double, 4> dg(normal_g, {2, 2, 2, 2});
                const auto normal_core = MCSCFNormalOrderInto<true>(
                    one, two, occupied, hf_input.core_energy, dh, dg);
                EXPECT_NEAR(normal_core, input.core_energy, 1e-10);
                for (auto i = 0UZ; i < normal_h.size(); ++i) {
                  EXPECT_NEAR(normal_h[i], input.one_body.Storage()[i], 1e-10);
                }
                for (auto i = 0UZ; i < normal_g.size(); ++i) {
                  EXPECT_NEAR(normal_g[i], input.chemists.Storage()[i], 1e-10);
                }
              });
        },
        &trial);
  });

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  const auto scratch = CASCIScratch(context);
  context.Validate([&] {
    if (!context.Rank()) {
      ArrayRequire(std::filesystem::create_directories(scratch));
    }
  });
  struct GroundDensity {
    std::array<double, 4> one{};
    std::array<double, 16> two{};
    std::array<double, 1> energy{};
  };
  const auto compare_frames = [&]<block2::ElemOpTypes mode>() {
    const auto path =
        scratch / (mode == block2::ElemOpTypes::SU2 ? "su2" : "sz");
    context.Validate([&] {
      if (!context.Rank()) {
        ArrayRequire(std::filesystem::create_directories(path));
      }
    });
    DMRGSolver<mode> solver(path.string(), allocator, context.MemoryLimit(),
                            {.stack_bytes = 32UZ * 1024 * 1024,
                             .bond_dimension = 16,
                             .energy_tolerance = 1e-10,
                             .davidson_tolerance = 1e-12,
                             .two_site_only = true},
                            &context);
    const auto evaluate = [&](const CITrialOrbitals<double>* orbitals) {
      GroundDensity density;
      reduced.WithHamiltonian(
          context,
          [&](const auto& input) {
            CIDeterminantOperator direct(input, allocator,
                                         context.MemoryLimit());
            const auto expected = CASCIGround<double>(
                direct, direct.Space().Dimension(), allocator);
            solver.SolveInto(
                input, density.energy, {},
                orbitals ? DMRGSolveMode::kTrial : DMRGSolveMode::kInitial);
            EXPECT_NEAR(density.energy[0], expected, 1e-10);
            const bool owns = context.Rank() == 0;
            const auto d = owns ? NDArray<double, 2>(density.one, {2, 2})
                                : NDArray<double, 2>{};
            const auto g = owns ? NDArray<double, 4>(density.two, {2, 2, 2, 2})
                                : NDArray<double, 4>{};
            solver.SpinFreeRDMInto(0, 0, d, g);
            if (owns) {
              auto recovered = input.core_energy;
              auto exchange = 0.;
              for (auto p = 0UZ; p < 2; ++p) {
                for (auto q = 0UZ; q < 2; ++q) {
                  exchange += g.At({p, q, q, p});
                  recovered += input.one_body.At({p, q}) * d.At({q, p});
                  for (auto r = 0UZ; r < 2; ++r) {
                    for (auto s = 0UZ; s < 2; ++s) {
                      recovered += .5 * input.chemists.At({p, q, r, s}) *
                                   g.At({q, s, p, r});
                    }
                  }
                }
              }
              EXPECT_NEAR(recovered, expected, 1e-10);
              // For two electrons, <S^2> = 1 - exchange/2.
              EXPECT_NEAR(exchange, 2., 1e-10);
            }
          },
          orbitals);
      return density;
    };
    const auto initial = evaluate(nullptr), rotated = evaluate(&trial);
    EXPECT_GT(std::abs(rotated.energy[0] - initial.energy[0]), 1e-5);
    solver.RejectTrial();
    return std::array{initial, rotated};
  };
  const auto su2 =
      compare_frames.template operator()<block2::ElemOpTypes::SU2>();
  const auto sz = compare_frames.template operator()<block2::ElemOpTypes::SZ>();
  if (!context.Rank()) {
    for (auto frame = 0UZ; frame < su2.size(); ++frame) {
      for (auto i = 0UZ; i < su2[frame].one.size(); ++i) {
        EXPECT_NEAR(su2[frame].one[i], sz[frame].one[i], 1e-9);
      }
      for (auto i = 0UZ; i < su2[frame].two.size(); ++i) {
        EXPECT_NEAR(su2[frame].two[i], sz[frame].two[i], 1e-9);
      }
    }
  }
  context.Validate([&] {
    if (!context.Rank()) {
      std::filesystem::remove_all(scratch);
    }
  });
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

template <class Group>
static void CheckBinSimRoots(CIHamiltonianView<double> input,
                             CILocalBackend& backend,
                             CISpatialSectorSelection sector,
                             ExecutionContext& ctx) {
  const auto h = CISpatialHamiltonianView<double>::Restricted(input);
  const auto solver =
      Method<decltype(h), SpatialFCI, SymmetrySpec<Group, FixedSz>>::Bind(
          h, backend);
  auto op = solver.PrepareBinSim(sector, {.threads = 2});
  const auto n = op.Dimension();
  if (ctx.Size() > 1) {
    auto dist = solver.PrepareSTP(sector, {}, &ctx);
    const auto& space = dist.DistributedSpace();
    auto bank = space.MakeBank(1, backend.molecule.GetAllocator());
    auto buffer =
        AllocateSolverBuffer<double>(backend.molecule.GetAllocator(), n);
    space.WithLocal(space.Bind(bank), [&](auto local) {
      ASSERT_LT(local.shape()[0], n);
      EXPECT_THROW(op.ApplyBlock(local.AsConst(),
                                 {buffer.Span(), {local.shape()[0], 1}}),
                   ArrayError);
    });
    return;
  }
  auto stp = solver.PrepareSTP(sector);
  ASSERT_EQ(stp.Dimension(), n);
  ASSERT_GE(n, 3UZ);
  const NDArraySpace<double> space(n);
  const auto alloc = backend.molecule.GetAllocator();
  const auto block = space.StorageElements(3);
  auto store = AllocateSolverBuffer<double>(alloc, ArrayMultiply(3, block));
  CASCIGround<double>(
      stp, n, alloc, [&](std::span<const double> exact, auto basis) {
        for (auto roots : {1UZ, 3UZ}) {
          EigenSolverOptions options{};
          options.nroots = options.block_size = roots;
          options.max_subspace = 64;
          options.tolerance = {.absolute = 1e-11, .relative = 0};
          const auto result = solver.Solve(op, options);
          ASSERT_EQ(result.report.converged_roots, roots);
          auto image = space.Bind(store.Span().first(n * roots), roots);
          stp.ApplyBlock(result.Vectors(), image);
          if (roots == 3) {
            const NDArray<double, 2> x(store.Span().subspan(block, block),
                                       {n, roots});
            const NDArray<double, 2> y(store.Span().last(block), {n, roots});
            CopyInto(result.Vectors(), x);
            op.ApplyBlock(x.AsConst(), y);
            for (auto i = 0UZ; i < n; ++i) {
              for (auto j = 0UZ; j < roots; ++j) {
                EXPECT_NEAR(y.At({i, j}), image.At({i, j}), 1e-12);
              }
            }
          }
          double max_energy = 0, max_norm = 0, max_orth = 0, max_outside = 0;
          for (auto r = 0UZ; r < roots; ++r) {
            const auto c = result.State(r);
            const double energy = result.Values()[r];
            ASSERT_TRUE(std::isfinite(energy));
            max_energy = std::max(max_energy, std::abs(energy - exact[r]));
            auto residual = space.Column(image, r);
            space.Axpy(-energy, c, residual);
            const double norm = space.Norm(residual);
            ASSERT_TRUE(std::isfinite(norm));
            max_norm = std::max(max_norm, norm);
            for (auto j = 0UZ; j < roots; ++j) {
              max_orth =
                  std::max(max_orth, std::abs(space.Dotc(c, result.State(j)) -
                                              (r == j ? 1. : 0.)));
            }
            // At a multiplet boundary the returned basis within the cluster is
            // arbitrary.
            double outside = 0;
            for (auto j = 0UZ; j < n; ++j) {
              if (std::abs(exact[j] - exact[r]) > 1e-9) {
                const auto overlap = space.Dotc(c, space.Column(basis, j));
                outside += overlap * overlap;
              }
            }
            max_outside = std::max(max_outside, std::sqrt(outside));
          }
          EXPECT_LE(max_energy, 1e-10);
          EXPECT_LE(max_norm, 1e-9);
          EXPECT_LE(max_orth, 1e-12);
          EXPECT_LE(max_outside, 1e-7);
          msg::println(
              "BinSim D={} irrep={} roots={} |dE|={:.3e} residual={:.3e} "
              "orth={:.3e} outside={:.3e}",
              n, op.ActiveIrrep(), roots, max_energy, max_norm, max_orth,
              max_outside);
        }
      });
}

static void CheckBinSimNitrogen(ExecutionContext& ctx) {
  using D2h = PointGroupTable<PointGroup::kD2h>;
  const auto mol = Mole::Create()
                       .Atom("N", 0., 0., -.55)
                       .Atom("N", 0., 0., .55)
                       .Angstrom()
                       .Basis("sto-3g")
                       .MaxMemory(256)
                       .Build();
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  RHF rhf(mol);
  rhf.WithBackend(GtoBackend::kLibcint);
  const auto hf =
      Method<decltype(h), RhfWaveFunction, SymmetrySpec<D2h>>::Bind(h, rhf);
  const auto ref = hf.Run(ctx);
  ASSERT_TRUE(ref.Report().converged);
  std::array<std::size_t, 10> order{};
  std::iota(order.begin(), order.end(), 0UZ);
  std::ranges::sort(order, {}, [&](auto i) { return ref.Energies()[i]; });
  const auto frozen = std::span(order).first<4>();
  const auto active = std::span(order).last<6>();
  const auto irreps = ref.PointGroupState().Irreps(0);
  auto spin_labels = [&]<class T, std::size_t n>(std::span<T, n> orbitals) {
    std::array<std::uint16_t, 2 * n> labels{};
    for (auto i = 0UZ; i < n; ++i) {
      labels[i] = labels[i + n] = irreps[orbitals[i]];
    }
    return labels;
  };
  const auto labels = spin_labels(active);
  const auto core = spin_labels(frozen);
  CILocalBackend backend{mol, ctx.MemoryLimit()};
  const CASCI casci(hf, ref, CASCIOrbitals{active, frozen});
  casci.WithFCISolver<SymmetrySpec<D2h, FixedSz>>(ctx, [&](const auto& solver) {
    const CISpatialSectorSelection sector{3, {labels, 4, core}};
    const auto op = solver.Prepare(sector, {}, &ctx);
    EXPECT_EQ(op.Action(), CIAction::kBinSim);
    EXPECT_EQ(op.Dimension(), 56U);
  });
  casci.WithHamiltonian<SymmetrySpec<D2h>>(ctx, [&](auto ci) {
    CheckBinSimRoots<NoSymmetry::GroupType>(ci, backend, {3}, ctx);
    CheckBinSimRoots<D2h>(ci, backend, {3, {labels, D2h::kIdentity, core}},
                          ctx);
    CheckBinSimRoots<D2h>(ci, backend, {3, {labels, 4, core}}, ctx);
  });
}

// The separated Li 1s shell can trap a mixed Davidson start at a higher
// doublet with a small residual. Check the root index by full diagonalization.
static void CheckOpenShellLowestRoot(ExecutionContext& context) {
  const auto mol =
      Mole::Create().Atom("Li", 0, 0, 0).Basis("6-31g").MaxMemory(128).Build();
  ROHF hf(mol);
  hf.WithSpin(1)
      .WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = hf.Run(context);
  ASSERT_TRUE(reference.Report().converged);
  constexpr std::array active{0UZ, 1UZ, 2UZ, 3UZ, 4UZ};
  const CASCI cas(hf, reference, CASCIOrbitals{active});
  const CILocalBackend backend{mol, context.MemoryLimit()};
  cas.WithHamiltonian(context, [&](auto ci) {
    const auto sz = CISolver(ci, backend, FixedSz{});
    const auto su2 = CISolver(ci, backend, FixedTotalSpin{});
    auto exact = sz.PrepareSTP({2});
    const auto ground =
        CASCIGround<double>(exact, exact.Dimension(), mol.GetAllocator());
    const auto check = [&](auto&& op) {
      WithCISTPEigenstates(op, backend, context, MCSCFSTPOptions(3),
                           [&](auto&, auto, auto energies, auto) {
                             EXPECT_NEAR(energies.front(), ground, 1e-10);
                           });
    };
    check(sz.Prepare({2}, {}, &context));
    check(sz.PrepareSTP({2}, {}, &context));
    check(su2.Prepare({1}, {}, &context));
    check(su2.PrepareSTP({1}, {}, &context));
  });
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
  {
    CILocalBackend backend{molecule, context.MemoryLimit()};
    ro_full.WithHamiltonian(context, [&](auto ci) {
      CheckBinSimRoots<NoSymmetry::GroupType>(ci, backend, {2}, context);
    });
  }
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

static void CheckPackedSpinorMixedFrame(ExecutionContext& context) {
  constexpr auto spec =
      Mole::Create().Atom("He", 0., 0., 0.).Basis("cc-pvtz").MaxMemory(192);
  constexpr auto n = spec.NumAOs(AoRepresentation::kSpinor);
  static_assert(n >= 24);
  const auto mol = spec.Build();
  const auto allocator = mol.GetAllocator();
  constexpr X2COneBodyOptions one_body{.uncontract = false};
  const auto h = Hamiltonian{OneBody<ElectronSpecies, X2C1e<one_body>>{},
                             SameSpeciesCoulomb<ElectronSpecies>{.scale = .8},
                             ClampedNucleiEnergy{}};
  X2CHF x2c(mol);
  x2c.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto method = Method<decltype(h), GhfWaveFunction>::Bind(h, x2c);
  const auto ref = method.Run(context);
  ASSERT_TRUE(ref.Report().converged);
  ASSERT_EQ(ref.Report().rank, n);
  using T = std::complex<double>;
  std::array<std::size_t, n> columns{};
  std::iota(columns.begin(), columns.end(), 0UZ);
  std::array<T, n * n> unitary{};
  const NDArray<T, 2> rotation(unitary, {n, n});
  for (auto p = 0UZ; p < n; ++p) {
    rotation.At({p, p}) = 1.;
  }
  rotation.At({0, 0}) = rotation.At({8, 8}) = std::cos(.17);
  rotation.At({0, 8}) = rotation.At({8, 0}) = T(0., std::sin(.17));
  const CITrialOrbitals trial(ref, rotation.AsConst(), context.MemoryLimit());
  constexpr std::array occupied{1UZ, 0UZ, 8UZ, 6UZ, 9UZ};
  const auto c = trial.Coefficients(ref);
  const auto version = MCSCFMixedVersion(ref, c);
  auto buffer = AllocateSolverBuffer<T>(allocator, n * n + n * n * n * n);
  const NDArray<T, 2> h_mo(buffer.Span().first(n * n), {n, n});
  const NDArray<T, 4> g_mo(buffer.Span().subspan(n * n), {n, n, n, n});
  MCSCFMixedOneBodyInto(ref.Hcore(),
                        AO2MOSelection<T>{ref.Frame(), version, c, columns},
                        h_mo, allocator);
  {
    auto local = context.Local();
    GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor);
    request.schwarz_cutoff = 0.;
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const JKPlan<T> plan(mol.View(), request, JKAlgorithm::kDirect,
                         GtoSymmetry::kS1, allocator, local,
                         mol.MaxMemoryBytes());
    SpinorMOIntegralWorkspace workspace(plan, n, 1, allocator, {}, .8);
    workspace.Into(ref.Frame(), c, g_mo);
    local.Close();
  }
  const CIHamiltonianView<T> input{
      {}, h_mo.AsConst(), g_mo.AsConst(), 2, 0., CIOrbitalLayout::kSpinOrbital};
  constexpr auto o = occupied.size(), a = 3UZ;
  std::array<double, n> tags{};
  for (auto i = 0UZ; i < o; ++i) {
    tags[occupied[i]] = i < o - a ? 2. : 1.;
  }
  const SCFOrbitalChart chart({tags, {1, n}}, allocator);
  const auto m = chart.Coordinates();
  auto vectors = AllocateSolverBuffer<T>(allocator, 5 * m);
  const auto vector = [&](auto k) {
    return NDArray<T, 1>(vectors.Span().subspan(k * m, m), {m});
  };
  std::array<T, a * a> density{};
  std::array<T, a * a * a * a> density2{}, active_g{}, expected_g{};
  std::array<T, a * a> active_h{}, expected_h{};
  for (auto i = 0UZ; i < density.size(); ++i) {
    density[i] = std::polar(.3, .13 * as<double>(i));
  }
  for (auto i = 0UZ; i < density2.size(); ++i) {
    density2[i] = std::polar(.2, .41 * as<double>(i));
  }
  const NDArray<const T, 2> d1(density, {a, a});
  const NDArray<const T, 4> d2(density2, {a, a, a, a});
  const NDArray<T, 2> ah(active_h, {a, a});
  const NDArray<T, 4> ag(active_g, {a, a, a, a});
  double expected_core = 0.;
  const auto check_model = [&](auto panels, bool compact) {
    CheckWMKPanels(panels, input);
    ASSERT_EQ(panels.packed != nullptr, compact);
    MCSCFWMKModel<false, T, SCFOrbitalChart> model(chart, panels, occupied,
                                                   allocator, &context);
    if (compact) {
      EXPECT_FALSE(model.TryPrepareFockContraction(allocator, 0, a));
      ASSERT_TRUE(
          model.TryPrepareFockContraction(allocator, context.MemoryLimit(), a));
    }
    model.Freeze(d1, d2);
    for (auto k = 0UZ; k < m; ++k) {
      vector(0).At({k}) = std::polar(.013, .17 * as<double>(k));
    }
    model.Hessian(vector(0).AsConst(), d1, d2, vector(1), &context);
    if (compact) {
      const auto rank = as<std::size_t>(context.Rank());
      const auto ranks = as<std::size_t>(context.Size());
      const auto rows = n * (rank + 1) / ranks - n * rank / ranks;
      const auto bytes = rows * o * o * n * sizeof(T);
      ASSERT_GT(bytes, 0UZ);
      EXPECT_FALSE(model.TryPrepareMixedGemm(allocator, 2 * bytes - 1));
      for (auto blocks : {2UZ, 5UZ}) {
        ASSERT_TRUE(model.TryPrepareMixedGemm(allocator, blocks * bytes));
        model.Freeze(d1, d2);
        model.Hessian(vector(0).AsConst(), d1, d2, vector(2), &context);
        for (auto k = 0UZ; k < m; ++k) {
          EXPECT_LT(std::abs(vector(2).At({k}) - vector(1).At({k})), 1e-10);
        }
        if (blocks == 2) {
          ASSERT_TRUE(model.ReleaseMixedGemm());
        }
      }
    }
    const bool split = compact && context.Size() > 1;
    EXPECT_EQ(model.CanSplitActive(), split);
    double core = model.Active(vector(0).AsConst(), .5, ah, ag, split);
    model.Gradient(vector(0).AsConst(), d1, d2, vector(2));
    if (split) {
      context.Sum(std::span(&core, 1));
      context.Sum(ah.Storage());
      context.Sum(ag.Storage());
      context.Sum(vector(2).Storage());
    }
    if (!compact) {
      expected_h = active_h;
      expected_g = active_g;
      expected_core = core;
      CopyInto(vector(1).AsConst(), vector(3));
      CopyInto(vector(2).AsConst(), vector(4));
    } else {
      auto identity = AllocateSolverBuffer<T>(allocator, n * n);
      const NDArray<T, 2> unit(identity.Span(), {n, n});
      FillInto(unit, T{});
      for (auto i = 0UZ; i < n; ++i) {
        unit.At({i, i}) = 1.;
      }
      WithRebasedWMKPanels(
          panels, unit.AsConst(), occupied, allocator, context.MemoryLimit(),
          context,
          [&](auto transformed) { CheckWMKPanels(transformed, input); });
      EXPECT_NEAR(core, expected_core, 1e-11);
      for (auto k = 0UZ; k < active_h.size(); ++k) {
        EXPECT_LT(std::abs(active_h[k] - expected_h[k]), 1e-11);
      }
      for (auto k = 0UZ; k < active_g.size(); ++k) {
        EXPECT_LT(std::abs(active_g[k] - expected_g[k]), 1e-11);
      }
      for (auto k = 0UZ; k < m; ++k) {
        EXPECT_LT(std::abs(vector(1).At({k}) - vector(3).At({k})), 1e-10);
        EXPECT_LT(std::abs(vector(2).At({k}) - vector(4).At({k})), 1e-10);
      }
      decltype(model) serial(chart, panels, occupied, allocator);
      EXPECT_FALSE(
          serial.TryPrepareMixedGemm(allocator, context.MemoryLimit()));
      EXPECT_NEAR(serial.Active(vector(0).AsConst(), .5, ah, ag), expected_core,
                  1e-11);
      serial.Gradient(vector(0).AsConst(), d1, d2, vector(2));
      for (auto k = 0UZ; k < m; ++k) {
        EXPECT_LT(std::abs(vector(2).At({k}) - vector(4).At({k})), 1e-10);
      }
      ASSERT_TRUE(model.ReleaseFockContraction());
      EXPECT_FALSE(model.CanSplitActive());
      EXPECT_NEAR(model.Active(vector(0).AsConst(), .5, ah, ag), expected_core,
                  1e-11);
      model.Gradient(vector(0).AsConst(), d1, d2, vector(2));
      for (auto k = 0UZ; k < m; ++k) {
        EXPECT_LT(std::abs(vector(2).At({k}) - vector(4).At({k})), 1e-10);
      }
    }
    for (const auto k : {0UZ, m / 3, m / 2, m - 1}) {
      for (const auto z : {T{1.}, T{0., 1.}}) {
        FillInto(vector(0), T{});
        vector(0).At({k}) = z;
        model.Hessian(vector(0).AsConst(), d1, d2, vector(1), &context);
        EXPECT_NEAR(model.OriginHessianDiagonal(chart.Pairs()[k], z, d1, d2),
                    std::real(std::conj(z) * vector(1).At({k})), 1e-11);
      }
    }
    if (compact) {
      // Replace the frozen density at the same addresses.
      density[1] += T{.03, .04};
      density2[2] -= T{.07, .09};
      for (auto k = 0UZ; k < m; ++k) {
        vector(0).At({k}) = std::polar(.017, .23 * as<double>(k));
      }
      model.Freeze(d1, d2);
      model.Hessian(vector(0).AsConst(), d1, d2, vector(1), &context);
      ASSERT_TRUE(model.ReleaseMixedGemm());
      model.Hessian(vector(0).AsConst(), d1, d2, vector(2), &context);
      for (auto k = 0UZ; k < m; ++k) {
        EXPECT_LT(std::abs(vector(2).At({k}) - vector(1).At({k})), 1e-10);
      }
    }
  };
  WithMCSCFSpinorMixedFrame<true>(
      method, ref, &trial, occupied, GtoBackend::kLibcint, context,
      [&](auto, auto panels) { check_model(panels, false); });
  const auto tight =
      ref.Bytes() + trial.Bytes() + sizeof(T) * n * n * (3 * o * o + 4);
  WithMCSCFSpinorMixedFrame<true>(
      method, ref, &trial, occupied, GtoBackend::kLibcint, context,
      [&](auto, auto panels) { check_model(panels, true); }, tight);
  WithMCSCFSpinorMixedFrame<true>(
      method, ref, &trial, occupied, GtoBackend::kLibcint, context,
      [&](auto, auto panels) {
        ASSERT_EQ(panels.one.shape()[0], o);
        ASSERT_EQ(panels.same.Size(), o * o * o * o);
        EXPECT_FALSE(panels.IsElectronic(2));
        EXPECT_THROW(panels.OneBody(2, occupied[0]), ArrayError);
        for (auto i : occupied) {
          for (auto j : occupied) {
            EXPECT_LT(std::abs(panels.OneBody(i, j) - h_mo.At({i, j})), 1e-10);
            for (auto k : occupied) {
              for (auto l : occupied) {
                EXPECT_LT(
                    std::abs(panels.ERI({i, j, k, l}) - g_mo.At({i, j, k, l})),
                    1e-10);
              }
            }
          }
        }
      },
      tight, {}, true);
  WithMCSCFSpinorMixedFrame(
      method, ref, &trial, occupied, GtoBackend::kLibcint, context,
      [&](auto, auto one, auto two) {
        double error = 0.;
        for (auto p = 0UZ; p < occupied.size(); ++p) {
          for (auto q = 0UZ; q < n; ++q) {
            EXPECT_NEAR(std::abs(one.At({p, q}) - h_mo.At({occupied[p], q})),
                        0., 1e-10);
            for (auto r = 0UZ; r < occupied.size(); ++r) {
              for (auto s = 0UZ; s < occupied.size(); ++s) {
                error = std::max(error,
                                 std::abs(two.At({p, q, r, s}) -
                                          g_mo.At({occupied[p], q, occupied[r],
                                                   occupied[s]})));
              }
            }
          }
        }
        EXPECT_LT(error, 1e-10);
      });
  auto storage = AllocateSolverBuffer<T>(allocator, o * n * o * o);
  const NDArray<T, 4> two(storage.Span(), {o, n, o, o});
  FillInto(two, T{7.});
  BudgetAllocator budget(allocator, 1);
  EXPECT_FALSE(TryMCSCFSpinorCoulombInto<false>(mol, GtoBackend::kLibcint,
                                                version, c, occupied, .8, two,
                                                {}, {}, budget, context));
  EXPECT_TRUE(
      std::ranges::all_of(storage.Span(), [](T x) { return x == T{7.}; }));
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
  using T = std::complex<double>;
  constexpr auto n = core.size() + active.size();
  ASSERT_EQ(reference.Report().rank, n);
  std::array<T, n * n> unitary{};
  const NDArray<T, 2> rotation(unitary, {n, n});
  for (auto p = 0UZ; p < n; ++p) {
    rotation.At({p, p}) = 1.;
  }
  const auto p = active[0], q = active[2];
  rotation.At({p, p}) = rotation.At({q, q}) = std::cos(.17);
  rotation.At({p, q}) = rotation.At({q, p}) = T(0., std::sin(.17));
  const CITrialOrbitals trial(reference, rotation.AsConst(),
                              context.MemoryLimit());
  std::array<std::size_t, n> all{};
  std::iota(all.begin(), all.end(), 0UZ);
  const auto check_panels = [&](const auto& driver, const auto& result,
                                const auto& orbitals) {
    const CASCI full_spinor(driver, result, CASCIOrbitals{all});
    full_spinor.WithHamiltonian(
        context,
        [&](const auto& input) {
          constexpr std::array columns{5UZ, 10UZ, 8UZ, 2UZ};
          WithMCSCFSpinorMixedFrame<true>(
              driver, result, &orbitals, columns, GtoBackend::kLibcint, context,
              [&](auto, auto panels) { CheckWMKPanels(panels, input); });
          if (result.Molecule().View().coulomb) {
            constexpr std::array prefix{0UZ, 1UZ, 2UZ, 3UZ};
            WithMCSCFSpinorMixedFrame<true>(
                driver, result, &orbitals, prefix, GtoBackend::kLibcint,
                context,
                [&](auto, auto panels) { CheckWMKPanels(panels, input); });
            WithMCSCFSpinorMixedFrame(
                driver, result, &orbitals, columns, GtoBackend::kLibcint,
                context,
                [&](auto, auto h, auto g) {
                  constexpr auto o = columns.size();
                  std::array<T, o * n> one{};
                  std::array<T, o * n * o * o> two{};
                  const NDArray<T, 2> a(one, {o, n});
                  const NDArray<T, 4> b(two, {o, n, o, o});
                  CopyInto(h, a);
                  CopyInto(g, b);
                  context.Sum(a.Storage());
                  context.Sum(b.Storage());
                  for (auto i = 0UZ; i < o; ++i) {
                    for (auto q = 0UZ; q < n; ++q) {
                      EXPECT_NEAR(std::abs(a.At({i, q}) -
                                           input.one_body.At({columns[i], q})),
                                  0., 1e-10);
                      for (auto j = 0UZ; j < o; ++j) {
                        for (auto k = 0UZ; k < o; ++k) {
                          EXPECT_NEAR(std::abs(b.At({i, q, j, k}) -
                                               input.chemists.At({columns[i], q,
                                                                  columns[j],
                                                                  columns[k]})),
                                      0., 1e-10);
                        }
                      }
                    }
                  }
                },
                context.MemoryLimit(), {}, false, MCSCFMixedScope::kAdditive);
          }
        },
        &orbitals);
  };
  check_panels(method, reference, trial);
  {
    DF df(molecule);
    df.BuildCD(1e-11, DFSpace::kSpinor, GtoBackend::kLibcint);
    X2CHF fitted(df.Molecule());
    fitted.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto driver = Method<decltype(hamiltonian), GhfWaveFunction>::Bind(
        hamiltonian, fitted);
    const auto result = driver.Run(context);
    ASSERT_TRUE(result.Report().converged);
    const CASCI ci(driver, result, CASCIOrbitals{active, core});
    EXPECT_NEAR(CheckCASCI(ci, context, df.Molecule().GetAllocator()), expected,
                1e-8);
    const CITrialOrbitals rotated(result, rotation.AsConst(),
                                  context.MemoryLimit());
    check_panels(driver, result, rotated);

    // The ion has 70 determinants and both internal and external rotations.
    constexpr std::array shell{4UZ, 5UZ, 6UZ, 7UZ, 8UZ, 9UZ, 10UZ, 11UZ};
    const MCSCF ion(driver, result,
                    MCSCFOrbitals{shell, std::span(core).first(4)},
                    MCSCFSTP<>{});
    const auto anchored = ion.Run(context, States(0), MCSCFAlgorithm::kWMK,
                                  {.max_cycles = 1,
                                   .integrals = GtoBackend::kLibcint,
                                   .fixed_projector_electrons = 8});
    EXPECT_EQ(anchored.active_electrons, 4UZ);
    EXPECT_EQ(anchored.wmk_internal_steps, 1UZ);
    EXPECT_GT(anchored.wmk.solves, 0UZ);
    EXPECT_LT(anchored.roots[0].residual, 1e-9);
    const auto pair = ion.Run(context, States(0, 0).Weights(std::array{1., 1.}),
                              MCSCFAlgorithm::kWMK,
                              {.max_cycles = 1,
                               .integrals = GtoBackend::kLibcint,
                               .fixed_projector_electrons = 9});
    EXPECT_EQ(pair.active_electrons, 5UZ);
    EXPECT_GT(pair.wmk.solves, 0UZ);
    for (const auto& root : pair.roots) {
      EXPECT_LT(root.residual, 1e-9);
    }
    EXPECT_NEAR(pair.energy, .5 * (pair.roots[0].energy + pair.roots[1].energy),
                1e-12);
  }
  casci.WithHamiltonian(context, [&](const auto& initial) {
    casci.WithHamiltonian(
        context,
        [&](const auto& input) {
          EXPECT_NE(input.identity.orbitals, initial.identity.orbitals);
          EXPECT_NE(input.identity.hamiltonian, initial.identity.hamiltonian);
          EXPECT_EQ(input.identity.projection, CIProjection::kNativeSpinor);
          EXPECT_NEAR(input.core_energy, initial.core_energy, 1e-11);
          const auto delta =
              input.one_body.At({0, 2}) - initial.one_body.At({0, 2});
          EXPECT_GT(std::abs(delta), 1e-4);
          constexpr auto a = 4UZ;
          constexpr auto o = core.size() + a;
          constexpr std::array<std::size_t, o> occupied{0, 1, 2, 3, 4,  5,
                                                        6, 7, 8, 9, 10, 11};
          WithMCSCFSpinorMixedFrame(
              method, reference, &trial, occupied, GtoBackend::kLibcint,
              context, [&](auto, auto h, auto g) {
                EXPECT_EQ(g.shape()[1], n);
                EXPECT_GT(h.shape()[1], h.shape()[0]);
                std::array<T, a * a> one{};
                std::array<T, a * a * a * a> two{};
                const NDArray<T, 2> dh(one, {a, a});
                const NDArray<T, 4> dg(two, {a, a, a, a});
                const auto constant = MCSCFNormalOrderInto<false>(
                    h, g, occupied,
                    SCFClassicalEnergy(molecule.View(),
                                       method.HamiltonianModel()),
                    dh, dg);
                EXPECT_NEAR(constant, input.core_energy, 2e-11);
                for (auto p = 0UZ; p < a; ++p) {
                  for (auto q = 0UZ; q < a; ++q) {
                    EXPECT_NEAR(
                        std::abs(dh.At({p, q}) - input.one_body.At({p, q})), 0.,
                        2e-11);
                    for (auto r = 0UZ; r < a; ++r) {
                      for (auto s = 0UZ; s < a; ++s) {
                        EXPECT_NEAR(std::abs(dg.At({p, q, r, s}) -
                                             input.chemists.At({p, q, r, s})),
                                    0., 2e-11);
                      }
                    }
                  }
                }
              });
          CIDeterminantOperator<T> op(input, molecule.GetAllocator(),
                                      context.MemoryLimit());
          EXPECT_NEAR(CASCIGround<T>(op, op.Space().Dimension(),
                                     molecule.GetAllocator()),
                      expected, 2e-9);
          CILocalBackend resources{molecule, context.MemoryLimit()};
          const auto solver = Method<const std::remove_cvref_t<decltype(input)>,
                                     SpinorFCI>::Bind(input, resources);
          constexpr std::array widths{3UZ, 3UZ};
          auto sector = solver.PrepareSTP(widths, {}, &context);
          WithCISTPEigenstates(
              sector, resources, context, MCSCFSTPOptions(2),
              [&](auto&, auto, auto values, auto reports) {
                EXPECT_NEAR(values[0], expected, 2e-9);
                EXPECT_GT(values[1], values[0]);
                EXPECT_TRUE(reports[0].verified && reports[1].verified);
              });
        },
        &trial);
  });
  constexpr std::array optimized{8UZ, 9UZ, 10UZ, 11UZ};
  const CASCI subspace(method, reference, CASCIOrbitals{optimized, core});
  const auto initial_energy =
      CheckCASCI(subspace, context, molecule.GetAllocator());
  const MCSCF mc(method, reference, MCSCFOrbitals{optimized, core});
  constexpr auto targets = States(0);
  {
    std::array<OrbitalPartitionRole, n> roles{};
    roles.fill(OrbitalPartitionRole::kExternal);
    for (auto i : core) {
      roles[i] = OrbitalPartitionRole::kInactive;
    }
    for (auto i : optimized) {
      roles[i] = OrbitalPartitionRole::kActive;
    }
    const PreparedOrbitals<T> prepared(
        reference, rotation.AsConst(), reference.Occupations(), roles,
        std::array<double, n>{},
        {.active_orbitals = optimized.size(), .active_electrons = 3}, {},
        molecule.MaxMemoryBytes());
    const auto bound = mc.WithInitialOrbitals(prepared);
    MCSCFOptions fixed{.max_cycles = 1,
                       .integrals = GtoBackend::kLibcint,
                       .fixed_projector_electrons = core.size() + 3};
    const auto charged =
        bound.Run(context, targets, MCSCFAlgorithm::kWMK, fixed);
    EXPECT_EQ(charged.active_electrons, 3UZ);
    EXPECT_TRUE(std::isfinite(charged.energy));
    fixed.fixed_projector_electrons = core.size() + 2;
    EXPECT_THROW(bound.Run(context, targets, MCSCFAlgorithm::kWMK, fixed),
                 ArrayError);
  }
  const MCSCFOptions controls{.max_cycles = 80,
                              .integrals = GtoBackend::kLibcint};
  const auto sci = mc.Run(context, targets, MCSCFAlgorithm::kSuperCI, controls);
  const auto pt =
      mc.Run(context, targets, MCSCFAlgorithm::kSuperCIPT, controls);
  auto base_controls = controls;
  base_controls.super_ci_qn = false;
  base_controls.super_cipt_diis = false;
  const auto base_sci =
      mc.Run(context, targets, MCSCFAlgorithm::kSuperCI, base_controls);
  const auto base_pt =
      mc.Run(context, targets, MCSCFAlgorithm::kSuperCIPT, base_controls);
  if (!context.Rank()) {
    msg::println(
        "spinor X2C CAS(2,4) {} rank(s): SCI {:.14f} {}/{} cycles, "
        "{} QN steps, |g| {:.3e}; PT "
        "{:.14f} {}, |g| {:.3e}",
        context.Size(), sci.energy, sci.iterations, base_sci.iterations,
        sci.qn_steps, sci.gradient_max, pt.energy, pt.iterations,
        pt.gradient_max);
  }
  EXPECT_TRUE(sci.Converged());
  EXPECT_TRUE(base_sci.Converged());
  EXPECT_GT(sci.qn_steps, 0);
  EXPECT_EQ(base_sci.qn_steps, 0);
  EXPECT_NEAR(sci.energy, base_sci.energy, 2e-10);
  EXPECT_TRUE(pt.Converged());
  EXPECT_TRUE(base_pt.Converged());
  EXPECT_GT(pt.diis_extrapolations, 0);
  EXPECT_EQ(base_pt.diis_extrapolations, 0);
  EXPECT_LE(pt.gradient_max, controls.gradient_tolerance);
  EXPECT_LE(base_pt.gradient_max, controls.gradient_tolerance);
  EXPECT_NEAR(pt.energy, base_pt.energy, 2e-10);
  EXPECT_LT(sci.energy, initial_energy - 1e-6);
  EXPECT_NEAR(sci.energy, pt.energy, 2e-10);
  if (sci.frame) {
    subspace.WithHamiltonian(
        context,
        [&](const auto& input) {
          CIDeterminantOperator<T> op(input, molecule.GetAllocator(),
                                      context.MemoryLimit());
          EXPECT_NEAR(CASCIGround<T>(op, op.Space().Dimension(),
                                     molecule.GetAllocator()),
                      sci.energy, 2e-10);
        },
        &*sci.frame);
  }
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  CheckBlock2<block2::ElemOpTypes::SGF, std::complex<double>>(
      casci, context, CASCIScratch(context), molecule.GetAllocator(), expected);
  const auto scratch = CASCIScratch(context);
  const auto local = (scratch / std::to_string(context.Rank())).string();
  const auto shared = (scratch / "mps").string();
  context.Validate([&] {
    if (!context.Rank()) {
      ArrayRequire(std::filesystem::create_directories(shared));
    }
    ArrayRequire(std::filesystem::create_directories(local));
  });
  {
    constexpr std::array near_full{4UZ, 5UZ, 6UZ, 7UZ, 8UZ, 9UZ, 10UZ, 11UZ};
    const MCSCFOrbitals partition{near_full, std::span(core).first(4)};
    DMRGSolver<block2::ElemOpTypes::SGF, T> solver(
        local, molecule.GetAllocator(), context.MemoryLimit(),
        {.stack_bytes = 32UZ * 1024 * 1024,
         .bond_dimension = 16,
         .sweeps = 4,
         .two_site_only = true,
         .mps_directory = shared},
        &context);
    const MCSCF dmrg(method, reference, partition, MCSCFDMRG{solver}, targets);
    const auto result = dmrg.Run(context, MCSCFAlgorithm::kWMK,
                                 {.max_cycles = 1,
                                  .integrals = GtoBackend::kLibcint,
                                  .fixed_ci_restart_gradient = 0.});
    EXPECT_EQ(result.active_electrons, 6UZ);
    EXPECT_EQ(result.iterations, 1UZ);
    EXPECT_GT(result.wmk_internal_steps, 0UZ);
    EXPECT_GT(result.wmk_internal_solves, result.wmk_internal_steps);
    EXPECT_GT(result.wmk_internal_reduction, 0.);
    EXPECT_LT(result.energy_change, 0.);
    EXPECT_FALSE(solver.HasTrial());
  }
  context.Validate([&] {
    if (!context.Rank()) {
      std::filesystem::remove_all(scratch);
    }
  });
#endif
}

#if defined(AUTOQC_USE_HDF5) && defined(AUTOQC_TEST_TMP_DIR) && \
    defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
template <class Driver, class Solver, class Targets, class Result>
static void CheckMCSCFMPSCheckpoint(ExecutionContext& context, const Driver& mc,
                                    Solver& solver, const Targets& targets,
                                    const Result& expected,
                                    MCSCFAlgorithm algorithm,
                                    MCSCFOptions options,
                                    const Driver* reordered = nullptr) {
  if (!CheckpointWriteAvailable()) {
    return;
  }
  solver.ClearSectors();
  const bool shared = context.Size() > 1;
  ScratchSession session(
      context, expected.reference.Molecule().GetAllocator(),
      AUTOQC_TEST_TMP_DIR, "mcscf-mps", "states",
      {.scope = shared ? StorageScope::kShared : StorageScope::kSerial,
       .retention = ScratchRetention::kDelete,
       .shared_path = shared});
  constexpr auto name = "mps.chk";
  try {
    ScratchPath path;
    const MCSCFCheckpointOutput output{session, path, name, 1, 4096};
    auto first = options;
    first.max_cycles = 1;
    first.checkpoint_output = &output;
    const auto partial = mc.Run(context, targets, algorithm, first);
    EXPECT_FALSE(partial.Converged());
    EXPECT_EQ(partial.iterations, 1UZ);
    EXPECT_TRUE(
        solver.MatchesAcceptedMPSVersion(context, partial.native_mps_version));
    solver.ClearSectors();
    options.restart_checkpoint = path.View();
    if (reordered) {
      EXPECT_THROW(reordered->Run(context, targets, algorithm, options),
                   ArrayError);
      EXPECT_FALSE(solver.HasTrial());
    }
    const auto restored = mc.Run(context, targets, algorithm, options);
    EXPECT_TRUE(restored.Converged());
    EXPECT_NEAR(restored.energy, expected.energy, 2e-10);
    EXPECT_LE(restored.gradient_max, options.gradient_tolerance);
    EXPECT_TRUE(
        solver.MatchesAcceptedMPSVersion(context, restored.native_mps_version));
    EXPECT_FALSE(
        solver.MatchesAcceptedMPSVersion(context, partial.native_mps_version));
    const auto files = session.Stats().registered_files;
    EXPECT_THROW(SaveMCSCFCheckpoint(session, partial, "stale-mps.chk", 1, 4096,
                                     &solver),
                 ArrayError);
    EXPECT_EQ(session.Stats().registered_files, files);
    for (auto i = 0UZ; i < restored.roots.size(); ++i) {
      EXPECT_NEAR(restored.roots[i].energy, expected.roots[i].energy, 1e-7);
      EXPECT_GT(restored.roots[i].fidelity, .5);
    }
    if (!context.Rank()) {
      msg::println(
          "MPS checkpoint {} roots over {} rank(s), {} resumed macros, |dE| "
          "{:.3e} Eh",
          restored.roots.size(), context.Size(), restored.iterations,
          std::abs(restored.energy - expected.energy));
    }
    session.Remove(session.Register(name, ScratchUse::kCheckpoint));
  } catch (...) {
    session.Finish(false);
    throw;
  }
  session.Finish(true);
}
#endif

#if defined(AUTOQC_USE_HDF5) && defined(AUTOQC_TEST_TMP_DIR)
static void CheckMCSCFStateCheckpoint(
    ExecutionContext& context, const Mole& molecule, RHF& rhf,
    const SCFResult<double>& reference,
    std::span<const std::size_t> active_columns, const MCSCFStates<2>& targets,
    const auto& driver, const MCSCFOptions& options,
    const MCSCFResult<2>& optimized) {
  if (CheckpointWriteAvailable()) {
    auto controls = options;
    controls.max_cycles = 1;
    const auto partial =
        driver.Run(context, targets, MCSCFAlgorithm::kSuperCI, controls);
    EXPECT_FALSE(partial.Converged());
    EXPECT_EQ(partial.iterations, 1UZ);
    ScratchFaults faults;
    constexpr auto checkpoint = "states.chk";
    const bool shared = context.Size() > 1;
    ScratchSession session(
        context, molecule.GetAllocator(), AUTOQC_TEST_TMP_DIR,
        "mcscf-checkpoint", "states",
        {.scope = shared ? StorageScope::kShared : StorageScope::kSerial,
         .retention = ScratchRetention::kDelete,
         .shared_path = shared},
        &faults);
    try {
      const auto path = SaveMCSCFCheckpoint(session, partial, checkpoint);
      faults.fail_before_replace = true;
      EXPECT_THROW(SaveMCSCFCheckpoint(session, optimized, checkpoint, 2),
                   ArrayError);
      faults.fail_before_replace = false;
      auto resume = options;
      resume.restart_checkpoint = path.View();
      EXPECT_THROW(driver.Run(context, targets.Weights(std::array{1., 1.}),
                              MCSCFAlgorithm::kSuperCI, resume),
                   ArrayError);
      const std::array reversed{active_columns[1], active_columns[0]};
      const MCSCF reordered(rhf, reference, MCSCFOrbitals{reversed},
                            MCSCFSTP<>{});
      EXPECT_THROW(
          reordered.Run(context, targets, MCSCFAlgorithm::kSuperCI, resume),
          ArrayError);
      // A checkpoint from the former default keeps its exact basis.
      const MCSCF automatic(rhf, reference, MCSCFOrbitals{active_columns});
      const auto restored =
          automatic.Run(context, targets, MCSCFAlgorithm::kSuperCI, resume);
      EXPECT_EQ(restored.active_backend, MCSCFActiveBackend::kCASSCF);
      EXPECT_TRUE(restored.Converged());
      EXPECT_NEAR(restored.energy, optimized.energy, 2e-10);
      EXPECT_GT(restored.iterations, 0UZ);
      for (auto i = 0UZ; i < restored.roots.size(); ++i) {
        EXPECT_NEAR(restored.roots[i].energy, optimized.roots[i].energy, 1e-7);
      }
      if (shared) {
        auto single = context.Split(context.Rank(), 0);
        try {
          const auto replay =
              driver.Run(single, targets, MCSCFAlgorithm::kSuperCI, resume);
          EXPECT_TRUE(replay.Converged());
          EXPECT_NEAR(replay.energy, optimized.energy, 2e-10);
          single.Close();
        } catch (...) {
          single.Close();
          throw;
        }
      }
      session.Remove(session.Register(checkpoint, ScratchUse::kCheckpoint));
      session.Finish(true);
    } catch (...) {
      session.Finish(false);
      throw;
    }
  }
}
#endif

static void CheckMCSCFStateOptimizers(
    ExecutionContext& context, const Mole& molecule, RHF& rhf,
    const SCFResult<double>& reference,
    std::span<const std::size_t> active_columns, const MCSCFStates<2>& targets,
    [[maybe_unused]] const CASCI<RHF>& casci) {
  const MCSCF driver(rhf, reference, MCSCFOrbitals{active_columns},
                     MCSCFSTP<>{}, targets);
  static_assert(requires { driver.Run(); });
  MCSCFOptions options;
  options.integrals = GtoBackend::kLibcint;
  options.fixed_ci_restart_gradient = 0.;
  auto initial_options = options;
  initial_options.gradient_tolerance = 100.;
  const MCSCFOrbitals partition{active_columns};
  const CASSCF graph(rhf, reference, partition);
  const auto singlet = graph.Run(context, States(0), WMK{}, initial_options);
  EXPECT_EQ(singlet.ci_basis, MCSCFCIBasis::kSU2);
  const auto check_ground = [&](const auto& mc, MCSCFActiveBackend backend) {
    const auto result = mc.Run(context, States(0), WMK{}, initial_options);
    EXPECT_TRUE(result.Converged());
    EXPECT_EQ(result.ci_basis, MCSCFCIBasis::kSz);
    EXPECT_EQ(result.active_backend, backend);
    EXPECT_NEAR(result.energy, singlet.energy, 1e-10);
    EXPECT_NEAR(result.gradient_max, singlet.gradient_max, 1e-9);
  };
  check_ground(CASSCF(rhf, reference, partition, FixedSz{}),
               MCSCFActiveBackend::kCASSCF);
  check_ground(STPCASSCF(rhf, reference, partition, FixedSz{}),
               MCSCFActiveBackend::kSTP);
  const auto equal = driver.Run(context, MCSCFAlgorithm::kWMK, initial_options);
  ASSERT_TRUE(equal.Converged());
  EXPECT_EQ(equal.iterations, 0UZ);
  EXPECT_EQ(equal.active_backend, MCSCFActiveBackend::kSTP);
  EXPECT_EQ(equal.ci_basis, MCSCFCIBasis::kSU2);
  EXPECT_NEAR(equal.roots[0].energy, singlet.energy, 1e-11);
  EXPECT_EQ(equal.roots[0].level.target.index, 0UZ);
  EXPECT_EQ(equal.roots[1].level.target.index, 1UZ);
  EXPECT_DOUBLE_EQ(equal.roots[0].level.member_weight, .5);
  EXPECT_DOUBLE_EQ(equal.roots[1].level.member_weight, .5);
  EXPECT_NEAR(equal.energy,
              .5 * (equal.roots[0].energy + equal.roots[1].energy), 1e-12);
  auto restart = options;
  restart.fixed_ci_restart_gradient = 1e-3;
  const auto check_restart = [&](const auto& frozen, const auto& baseline,
                                 std::string_view backend) {
    EXPECT_TRUE(frozen.Converged());
    EXPECT_GT(frozen.fixed_ci_restarts, 0UZ);
    EXPECT_GE(frozen.fixed_ci_microsteps, frozen.fixed_ci_restarts);
    EXPECT_GT(frozen.active_evaluations, frozen.fixed_ci_restarts);
    EXPECT_LT(frozen.active_evaluations, baseline.active_evaluations);
    EXPECT_NEAR(frozen.energy, baseline.energy, 2e-10);
    EXPECT_LE(frozen.gradient_max, options.gradient_tolerance);
    for (auto i = 0UZ; i < frozen.roots.size(); ++i) {
      EXPECT_NEAR(frozen.roots[i].energy, baseline.roots[i].energy, 1e-7);
      EXPECT_GT(frozen.roots[i].fidelity, .5);
    }
    if (!context.Rank()) {
      msg::println(
          "{} fixed-CI restart: {} accepted, {} orbital microsteps, "
          "{} fixed models, {} / {} active evaluations, "
          "|dE| {:.3e} Eh, |g| {:.3e} Eh",
          backend, frozen.fixed_ci_restarts, frozen.fixed_ci_microsteps,
          frozen.fixed_ci_model_evaluations, frozen.active_evaluations,
          baseline.active_evaluations,
          std::abs(frozen.energy - baseline.energy), frozen.gradient_max);
    }
  };
  const auto optimized =
      driver.Run(context, targets, MCSCFAlgorithm::kSuperCI, options);
  if (context.Rank() == 0) {
    msg::println(
        "MCSCF Super-CI {} rank(s) {} cycles, energy {:.15f}, "
        "max gradient {:.3e}, energy change {:.3e}, {} rejects",
        context.Size(), optimized.iterations, optimized.energy,
        optimized.gradient_max, optimized.energy_change,
        optimized.rejected_steps);
  }
  EXPECT_TRUE(optimized.Converged());
  EXPECT_NEAR(optimized.energy, -1.0057048252880916, 1e-8);
  EXPECT_NEAR(optimized.roots[0].energy, -1.122554711507, 1e-7);
  EXPECT_NEAR(optimized.roots[1].energy, -0.655155166639, 1e-7);
  EXPECT_GT(optimized.roots[0].fidelity, .5);
  EXPECT_GT(optimized.roots[1].fidelity, .5);
  const auto pt =
      driver.Run(context, targets, MCSCFAlgorithm::kSuperCIPT, options);
  if (context.Rank() == 0) {
    msg::println(
        "MCSCF Super-CIPT {} rank(s) {} cycles, energy {:.15f}, "
        "max gradient {:.3e}",
        context.Size(), pt.iterations, pt.energy, pt.gradient_max);
  }
  EXPECT_TRUE(pt.Converged());
  EXPECT_NEAR(pt.energy, optimized.energy, 1e-9);
  EXPECT_NEAR(pt.roots[0].energy, optimized.roots[0].energy, 1e-7);
  EXPECT_NEAR(pt.roots[1].energy, optimized.roots[1].energy, 1e-7);
  const auto wmk = driver.Run(context, targets, MCSCFAlgorithm::kWMK, options);
  EXPECT_TRUE(wmk.Converged());
  EXPECT_GT(wmk.wall_seconds, 0.);
  EXPECT_GT(wmk.peak_scratch_bytes, 0UZ);
  EXPECT_LE(wmk.peak_scratch_bytes, molecule.MaxMemoryBytes());
  EXPECT_EQ(wmk.native_reservation_bytes, 0UZ);
  EXPECT_NEAR(wmk.energy, -1.0057048252880916, 1e-10);
  EXPECT_NEAR(wmk.roots[0].energy, -1.122554711507, 8e-9);
  EXPECT_NEAR(wmk.roots[1].energy, -.655155166639, 8e-9);
  EXPECT_GT(wmk.wmk.microsteps, wmk.iterations);
  EXPECT_GT(wmk.wmk.solves, wmk.wmk.microsteps);
  EXPECT_GT(wmk.wmk.updates, 0UZ);
  check_restart(driver.Run(context, targets, MCSCFAlgorithm::kSuperCI, restart),
                optimized, "STP");
  if (context.Rank() == 0) {
    msg::println(
        "H2 WMK {:.15f} Eh, {} macro, {} micro, {} CI solves, {} secants, |g| "
        "{:.3e}, wall {:.3f} s, scratch {} B",
        wmk.energy, wmk.iterations, wmk.wmk.microsteps, wmk.wmk.solves,
        wmk.wmk.updates, wmk.gradient_max, wmk.wall_seconds,
        wmk.peak_scratch_bytes);
  }
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  {
    constexpr std::array<std::uint16_t, 2> labels{};
    const auto scratch = CASCIScratch(context);
    const auto shared = (scratch / "mps").string();
    const auto local = (scratch / std::to_string(context.Rank())).string();
    context.Validate([&] {
      if (context.Rank() == 0) {
        ArrayRequire(std::filesystem::create_directories(shared));
      }
      ArrayRequire(std::filesystem::create_directories(local));
    });
    constexpr std::array<block2::ubond_t, 4> bonds{16, 16, 16, 16};
    constexpr std::array noises{0., 0., 0., 0.};
    {
      DMRGSolver solver(local, molecule.GetAllocator(), context.MemoryLimit(),
                        {.stack_bytes = 32UZ * 1024 * 1024,
                         .bond_dimension = 16,
                         .sweeps = 4,
                         .energy_tolerance = 1e-10,
                         .davidson_tolerance = 1e-12,
                         .bond_dimensions = bonds,
                         .noises = noises,
                         .two_site_only = true,
                         .mps_directory = shared},
                        &context);
      const DMRGSCF mc(rhf, reference, partition, solver);
      const auto dmrg = mc.Run(context, targets, MCSCFAlgorithm::kWMK, options);
      EXPECT_TRUE(dmrg.Converged());
      EXPECT_GT(dmrg.wall_seconds, 0.);
      EXPECT_GT(dmrg.peak_scratch_bytes, 0UZ);
      EXPECT_EQ(dmrg.native_reservation_bytes,
                solver.StackBytes() + 16UZ * sizeof(double));
      EXPECT_LE(dmrg.peak_scratch_bytes + dmrg.native_reservation_bytes,
                molecule.MaxMemoryBytes());
      EXPECT_NEAR(dmrg.energy, wmk.energy, 1e-10);
      EXPECT_GT(dmrg.wmk.solves, 1UZ);
      EXPECT_GT(dmrg.wmk.updates, 0UZ);
      for (auto i = 0UZ; i < dmrg.roots.size(); ++i) {
        EXPECT_NEAR(dmrg.roots[i].energy, wmk.roots[i].energy, 5e-9);
        EXPECT_GT(dmrg.roots[i].fidelity, .5);
        EXPECT_GT(dmrg.roots[i].sweeps, 1UZ);
        EXPECT_LE(dmrg.roots[i].dmrg_davidson_threshold, 1e-16);
        EXPECT_EQ(dmrg.roots[i].bond_dimension, 16UZ);
        EXPECT_EQ(dmrg.coefficients[i].Size(), 0UZ);
      }
      EXPECT_FALSE(solver.HasTrial());
      ArrayRequire(
          dmrg.frame &&
          dmrg.roots[0].dmrg_sector == dmrg.roots[1].dmrg_sector &&
          solver.MatchesAcceptedMPSVersion(context, dmrg.native_mps_version));
      solver.SelectSector(dmrg.roots[0].dmrg_sector);
      const auto bra = dmrg.roots[0].sector_root;
      const auto ket = dmrg.roots[1].sector_root;
      std::array<std::array<double, 4>, 3> one{};
      std::array<std::array<double, 16>, 3> two{};
      const auto d1 = [&](std::size_t i) {
        return !context.Rank() ? NDArray<double, 2>(one[i], {2, 2})
                               : NDArray<double, 2>{};
      };
      const auto d2 = [&](std::size_t i) {
        return !context.Rank() ? NDArray<double, 4>(two[i], {2, 2, 2, 2})
                               : NDArray<double, 4>{};
      };
      solver.SpinFreeRDMInto(bra, ket, d1(0), d2(0));
      solver.SpinFreeRDMInto(ket, bra, d1(1), d2(1));
      casci.WithHamiltonian(
          context,
          [&](auto input) {
            const CILocalBackend resources{molecule, context.MemoryLimit()};
            const auto selection = CISpinCSFSelection{0, {labels, 0}};
            EXPECT_TRUE(WithMCSCFSpatialSTP<NoSymmetry::GroupType>(
                input, selection, 2, resources, context,
                [&](auto& op, auto vectors, auto values, auto) {
                  EXPECT_NEAR(values[0], dmrg.roots[0].energy, 1e-9);
                  EXPECT_NEAR(values[1], dmrg.roots[1].energy, 1e-9);
                  const auto& space = op.DistributedSpace();
                  op.SpinFreeRDMInto(space.Column(vectors, 0),
                                     space.Column(vectors, 1), d1(2), d2(2));
                }));
          },
          &*dmrg.frame);
      if (!context.Rank()) {
        auto phase_overlap = 0.;
        for (auto i = 0UZ; i < one[0].size(); ++i) {
          phase_overlap += one[0][i] * one[2][i];
        }
        EXPECT_GT(std::abs(phase_overlap), 1e-4);
        const auto phase = std::copysign(1., phase_overlap);
        auto error = 0.;
        for (auto p = 0UZ; p < 2; ++p) {
          for (auto q = 0UZ; q < 2; ++q) {
            error = std::max(
                {error, std::abs(d1(0).At({p, q}) - phase * d1(2).At({p, q})),
                 std::abs(d1(0).At({p, q}) - d1(1).At({q, p}))});
            for (auto r = 0UZ; r < 2; ++r) {
              for (auto s = 0UZ; s < 2; ++s) {
                error = std::max({error,
                                  std::abs(d2(0).At({p, q, r, s}) -
                                           phase * d2(2).At({p, q, r, s})),
                                  std::abs(d2(0).At({p, q, r, s}) -
                                           d2(1).At({r, s, p, q}))});
              }
            }
          }
        }
        EXPECT_LT(error, 1e-9);
        msg::println("Final-frame H2 transition RDM max error {:.3e}", error);
      }
      solver.ClearSectors();
      check_restart(mc.Run(context, targets, MCSCFAlgorithm::kWMK, restart),
                    dmrg, "DMRG");
#if defined(AUTOQC_USE_HDF5) && defined(AUTOQC_TEST_TMP_DIR)
      const std::array reversed{active_columns[1], active_columns[0]};
      const DMRGSCF reordered(rhf, reference, MCSCFOrbitals{reversed}, solver);
      CheckMCSCFMPSCheckpoint(context, mc, solver, targets, optimized,
                              MCSCFAlgorithm::kSuperCI, options, &reordered);
#endif
      if (context.Rank() == 0) {
        msg::println(
            "WMK DMRG SA energy {:.15f}, max |g| {:.3e}, model solves {}, "
            "secants {}, wall {:.3f} s, scratch {} B, native reserve {} B",
            dmrg.energy, dmrg.gradient_max, dmrg.wmk.solves, dmrg.wmk.updates,
            dmrg.wall_seconds, dmrg.peak_scratch_bytes,
            dmrg.native_reservation_bytes);
      }
    }
    {
      const auto sz_local =
          (scratch / ("sz-" + std::to_string(context.Rank()))).string();
      const auto sz_shared = (scratch / "sz-mps").string();
      context.Validate([&] {
        if (!context.Rank()) {
          ArrayRequire(std::filesystem::create_directories(sz_shared));
        }
        ArrayRequire(std::filesystem::create_directories(sz_local));
      });
      DMRGSolver<block2::ElemOpTypes::SZ> solver(
          sz_local, molecule.GetAllocator(), context.MemoryLimit(),
          {.stack_bytes = 32UZ * 1024 * 1024,
           .bond_dimension = 16,
           .sweeps = 4,
           .energy_tolerance = 1e-10,
           .davidson_tolerance = 1e-12,
           .two_site_only = true,
           .mps_directory = sz_shared},
          &context);
      check_ground(DMRGSCF(rhf, reference, partition, solver),
                   MCSCFActiveBackend::kDMRG);
    }
    context.Validate([&] {
      if (context.Rank() == 0) {
        std::filesystem::remove_all(scratch);
      }
    });
  }
#endif
  const MCSCF direct(rhf, reference, MCSCFOrbitals{active_columns},
                     MCSCFFCI<>{});
  const auto fci =
      direct.Run(context, targets, MCSCFAlgorithm::kSuperCI, options);
  if (context.Rank() == 0) {
    msg::println("direct FCI spatial SA |dE| {:.3e} Eh, |g| {:.3e} Eh",
                 std::abs(fci.energy - optimized.energy), fci.gradient_max);
  }
  EXPECT_TRUE(fci.Converged());
  check_restart(direct.Run(context, targets, MCSCFAlgorithm::kSuperCI, restart),
                fci, "FCI");
#if defined(AUTOQC_USE_HDF5) && defined(AUTOQC_TEST_TMP_DIR)
  CheckMCSCFStateCheckpoint(context, molecule, rhf, reference, active_columns,
                            targets, driver, options, optimized);
#endif
  EXPECT_GT(fci.iterations, 0UZ);
  EXPECT_NEAR(fci.energy, optimized.energy, 2e-10);
  for (auto i = 0UZ; i < targets.Targets().size(); ++i) {
    EXPECT_NEAR(fci.roots[i].energy, optimized.roots[i].energy, 2e-8);
    EXPECT_LT(fci.roots[i].residual, 1e-9);
  }
}

static void CheckMCSCFCurrentStates(ExecutionContext& context) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0., 0., -.45)
                            .Atom("H", 0., 0., .45)
                            .Basis("cc-pvdz")
                            .MaxMemory(96)
                            .Build();
  RHF rhf(molecule);
  rhf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = rhf.Run(context);
  constexpr std::array active_columns{0UZ, 1UZ};
  constexpr std::array<std::uint16_t, 2> labels{};
  constexpr auto targets = States(0, 0).Weights(std::array{3., 1.});
  constexpr auto weights = targets.MemberWeights({1, 1});
  const CASCI casci(rhf, reference, CASCIOrbitals{active_columns});
  using D2h = SymmetrySpec<PointGroupTable<PointGroup::kD2h>>;
  EXPECT_THROW(casci.WithHamiltonian<D2h>(context, [](auto) {}), ArrayError);
  EXPECT_THROW(casci.WithFCISolver<D2h>(context, [](const auto&) {}),
               ArrayError);
  std::array<double, 4> ensemble_one{};
  std::array<double, 16> ensemble_two{};
  std::array<std::array<double, 4>, 2> member_one{};
  const auto check = [&](const CITrialOrbitals<double>* trial,
                         bool keep_density = false) {
    double weighted = 0.;
    casci.WithHamiltonian(
        context,
        [&](auto input) {
          const CILocalBackend resources{molecule, context.MemoryLimit()};
          const auto selection =
              CISpinCSFSelection{0, {labels, targets.Targets()[0].irrep}};
          const auto completed = WithMCSCFSpatialSTP<NoSymmetry::GroupType>(
              input, selection, targets.Targets().size(), resources, context,
              [&](auto& op, auto vectors, auto values, auto reports) {
                const auto& space = op.DistributedSpace();
                std::array<double, 4> d1_values{};
                std::array<double, 16> d2_values{};
                const bool root = context.Rank() == 0;
                const auto d1 = root ? NDArray<double, 2>(d1_values, {2, 2})
                                     : NDArray<double, 2>{};
                const auto d2 =
                    root ? NDArray<double, 4>(d2_values, {2, 2, 2, 2})
                         : NDArray<double, 4>{};
                for (auto i = 0UZ; i < values.size(); ++i) {
                  const auto state = space.Column(vectors, i);
                  op.SpinFreeRDMInto(state, state, d1, d2);
                  context.Validate([&] {
                    if (!root) {
                      return;
                    }
                    auto energy = input.core_energy;
                    auto trace = 0.;
                    for (auto p = 0UZ; p < 2; ++p) {
                      trace += d1.At({p, p});
                      for (auto q = 0UZ; q < 2; ++q) {
                        energy += input.one_body.At({p, q}) * d1.At({q, p});
                        auto contracted = 0.;
                        for (auto r = 0UZ; r < 2; ++r) {
                          contracted += d2.At({p, r, q, r});
                          for (auto s = 0UZ; s < 2; ++s) {
                            energy += .5 * input.chemists.At({p, q, r, s}) *
                                      d2.At({q, s, p, r});
                          }
                        }
                        EXPECT_NEAR(contracted, d1.At({p, q}), 1e-12);
                      }
                    }
                    EXPECT_NEAR(trace, 2., 1e-12);
                    EXPECT_NEAR(energy, values[i], 1e-10);
                    EXPECT_LT(reports[i].residual, 1e-10);
                    if (keep_density) {
                      member_one[i] = d1_values;
                      for (auto j = 0UZ; j < ensemble_one.size(); ++j) {
                        ensemble_one[j] += weights[i] * d1_values[j];
                      }
                      for (auto j = 0UZ; j < ensemble_two.size(); ++j) {
                        ensemble_two[j] += weights[i] * d2_values[j];
                      }
                    }
                  });
                  weighted += weights[i] * values[i];
                }
              });
          EXPECT_TRUE(completed);
        },
        trial);
    return weighted;
  };
  casci.WithFCISolver<FixedSz>(context, [&](const auto& solver) {
    const CISpatialSectorSelection sector{1};
    EXPECT_EQ(solver.Prepare(sector).Action(), CIAction::kBinSim);
    EXPECT_EQ(solver.PrepareSTP(sector).Action(), CIAction::kSTP);
  });
  casci.WithFCISolver<FixedTotalSpin>(context, [&](const auto& solver) {
    const CISpinCSFSelection sector{0};
    const auto graph = solver.Prepare(sector);
    EXPECT_EQ(graph.Action(), CIAction::kGraph);
    EXPECT_GT(graph.CachedLinkBytes(), 0UZ);
    EXPECT_EQ(solver.Prepare(sector, {}).CachedLinkBytes(), 0UZ);
    EXPECT_EQ(solver.PrepareSTP(sector).Action(), CIAction::kSTP);
  });
  const auto initial = check(nullptr, true);
  EXPECT_NEAR(initial, -1.00461419064278, 1e-9);
  CheckMCSCFStateOptimizers(context, molecule, rhf, reference, active_columns,
                            targets, casci);
  constexpr auto n = 10UZ;
  ASSERT_EQ(reference.Report().rank, n);
  std::array<double, n * n> values{};
  const NDArray<double, 2> rotation(values, {n, n});
  WithMCSCFOrbitalChart(reference, MCSCFOrbitals{active_columns},
                        molecule.GetAllocator(), context.MemoryLimit(),
                        [&](const auto& chart, auto partition) {
                          EXPECT_EQ(chart.Coordinates(), 16UZ);
                          EXPECT_EQ(partition[0], MCSCFOrbital::kActive);
                          EXPECT_EQ(partition[2], MCSCFOrbital::kExternal);
                        });
  for (auto i = 0UZ; i < n; ++i) {
    rotation.At({i, i}) = 1.;
  }
  rotation.At({1, 1}) = rotation.At({4, 4}) = std::cos(.19);
  rotation.At({1, 4}) = std::sin(.19);
  rotation.At({4, 1}) = -std::sin(.19);
  const CITrialOrbitals trial(reference, rotation.AsConst(),
                              context.MemoryLimit());
  EXPECT_GT(std::abs(check(&trial) - initial), 1e-4);
  EXPECT_NEAR(check(nullptr), initial, 1e-12);

  constexpr auto m = 2 * (n - 2);
  constexpr auto all = [] {
    std::array<std::size_t, n> columns{};
    std::iota(columns.begin(), columns.end(), 0UZ);
    return columns;
  }();
  const CASCI full(rhf, reference, CASCIOrbitals{all});
  const NDArray<const double, 2> one(ensemble_one, {2, 2});
  const NDArray<const double, 4> two(ensemble_two, {2, 2, 2, 2});
  context.Broadcast(std::span(ensemble_one), 0);
  context.Broadcast(std::span(ensemble_two), 0);
  for (auto& density : member_one) {
    context.Broadcast(std::span(density), 0);
  }
  std::array<double, m> step_data{};
  const NDArray<double, 1> step(step_data, {m});
  full.WithHamiltonian(context, [&](const auto& input) {
    std::array<double, n * n> effective{};
    const NDArray<double, 2> f(effective, {n, n});
    MCSCFFockInto(rhf, reference, nullptr, {}, active_columns, one, f, context,
                  context.MemoryLimit());
    std::array<double, 4> centered{};
    for (auto i = 0UZ; i < member_one.size(); ++i) {
      double mean = 0.;
      for (auto p : active_columns) {
        for (auto q : active_columns) {
          mean += f.At({p, q}) * member_one[i][2 * q + p];
        }
      }
      for (auto k = 0UZ; k < centered.size(); ++k) {
        centered[k] += weights[i] * mean * member_one[i][k];
      }
    }
    for (auto p : all) {
      for (auto q : all) {
        auto value = input.one_body.At({p, q});
        for (auto t : active_columns) {
          for (auto u : active_columns) {
            value += one.At({u, t}) * (input.chemists.At({p, q, t, u}) -
                                       .5 * input.chemists.At({p, u, t, q}));
          }
        }
        EXPECT_NEAR(f.At({p, q}), value, 1e-12);
      }
    }
    WithMCSCFSpatialMixedFrame(
        reference, nullptr, active_columns, GtoBackend::kLibcint, 1., context,
        [&](auto, auto h, auto g) {
          for (auto p : active_columns) {
            for (auto q : all) {
              EXPECT_NEAR(h.At({p, q}), input.one_body.At({p, q}), 1e-12);
              for (auto r : active_columns) {
                for (auto s : active_columns) {
                  EXPECT_NEAR(g.At({p, q, r, s}),
                              input.chemists.At({p, q, r, s}), 1e-12);
                }
              }
            }
          }
          std::array<double, n * 2> gf_storage{};
          const NDArray<double, 2> gf(gf_storage, {n, 2});
          MCSCFGeneralizedFockInto<true>(h, g, one, two, gf);
          WithMCSCFOrbitalChart(
              reference, MCSCFOrbitals{active_columns}, molecule.GetAllocator(),
              context.MemoryLimit(), [&](const auto& chart, auto partition) {
                ASSERT_EQ(chart.Coordinates(), m);
                std::array<MCSCFSingles, m> singles{};
                std::array<double, m> coupling{};
                for (auto i = 0UZ; i < m; ++i) {
                  const auto [p, q] = chart.Pairs()[i];
                  singles[i] = {q, p};
                  coupling[i] = gf.At({q, p});
                }
                std::array<double, m * m> metric_values{}, block_values{};
                std::array<double, 8> scratch{};
                const NDArray<double, 2> metric(metric_values, {m, m});
                const NDArray<double, 2> block(block_values, {m, m});
                MCSCFSuperCIBlocksInto<true>(
                    f.AsConst(), one, two, active_columns, partition, singles,
                    metric, block, scratch,
                    NDArray<const double, 2>(centered, {2, 2}));
                const auto result = MCSCFSuperCIStepInto(
                    metric.AsConst(), block.AsConst(),
                    NDArray<const double, 1>(coupling, {m}), step,
                    molecule.GetAllocator(), context.MemoryLimit(), .15);
                EXPECT_GT(result.step_norm, 0.);
                EXPECT_GE(result.metric_rank, 8UZ);
                std::array<double, n * n> identity{};
                const NDArray<double, 2> unit(identity, {n, n});
                for (auto i : all) {
                  unit.At({i, i}) = 1.;
                }
                chart.RotateInto(unit.AsConst(), step.AsConst(), rotation);
              });
        });
  });
  const CITrialOrbitals superci(reference, rotation.AsConst(),
                                context.MemoryLimit());
  const auto updated = check(&superci);
  EXPECT_LT(updated, initial - 1e-5);
  if (context.Rank() == 0) {
    msg::println(
        "H2 CAS(2,2) 3:1 over {} rank(s), Super-CI trial "
        "{:.15f} -> {:.15f} Eh",
        context.Size(), initial, updated);
  }
}

static void CheckMCSCFKramersDoublets(ExecutionContext& context) {
  using Group = DoublePointGroupTable<PointGroup::kD2h>;
  using Symmetry = SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>;
  constexpr auto even = Group::kBaseOrder, odd = even + 1;
  constexpr auto targets = States(even, odd).Weights(std::array{3., 1.});
  const auto mol = Mole::Create()
                       .Atom("H", 0., 0., -.45)
                       .Atom("H", 0., 0., .45)
                       .Basis("cc-pvdz")
                       .MaxMemory(160)
                       .Build();
  constexpr X2COneBodyOptions physical{.uncontract = false};
  const auto hamiltonian =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<physical>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  X2CHF hf(mol);
  hf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto method =
      Method<decltype(hamiltonian), GhfWaveFunction, Symmetry>::Bind(
          hamiltonian, hf);
  const auto reference = method.Run(context);
  ASSERT_TRUE(reference.Report().converged);
  const auto state = reference.PointGroupState();
  constexpr std::array active_irreps{even, odd, even};
  std::array<std::size_t, 2 * active_irreps.size()> active{};
  for (auto j = 0UZ; j < active_irreps.size(); ++j) {
    const auto used = std::span(active).first(2 * j);
    auto first = reference.Report().rank;
    for (auto i = 0UZ; i < reference.Report().rank; ++i) {
      const auto label = state.Label(i);
      if (label.irrep == active_irreps[j] && label.row == 0 &&
          std::ranges::find(used, i) == used.end() &&
          (first == reference.Report().rank ||
           reference.Energies()[i] < reference.Energies()[first])) {
        first = i;
      }
    }
    ASSERT_LT(first + 1, reference.Report().rank);
    active[2 * j] = first;
    active[2 * j + 1] = first + 1;
  }
  // Check every stored ket order against the independent full transform,
  // including the non-contiguous occupied selection and reordered virtuals.
  {
    using T = std::complex<double>;
    const auto c = reference.Coefficients();
    const auto n = c.shape()[1], o = active.size();
    const auto layout = MCSCFWMKSpinorPairs::Layout(n, o);
    BudgetAllocator budget(mol.GetAllocator(), 16UZ << 20);
    const auto allocator = budget.GetAllocator();
    auto external = AllocateSolverBuffer<std::size_t>(allocator, n - o);
    auto next = 0UZ;
    for (auto i = 0UZ; i < n; ++i) {
      if (std::ranges::find(active, i) == active.end()) {
        external.Data()[next++] = i;
      }
    }
    ASSERT_EQ(next, n - o);
    const auto version = MCSCFMixedVersion(reference, c);
    const auto transform = [&](std::span<T> data,
                               const SCFPointGroupStateView* symmetry) {
      const NDArray<T, 3> same(layout.Bind(data, 1),
                               {o, o, PairCount(n, PairKind::kSymmetric)});
      const NDArray<T, 4> mixed(
          layout.Bind(data, 2),
          {o, o, 2, PairCount(n - o, PairKind::kSymmetric)});
      return TryMCSCFSpinorCoulombInto<true>(
          mol, GtoBackend::kLibcint, version, c, active, 1., {}, {}, {}, budget,
          context, same, mixed, external.Span(), {}, symmetry);
    };
    auto full = AllocateSolverBuffer<T>(allocator, layout.elements);
    auto folded = AllocateSolverBuffer<T>(allocator, layout.elements);
    ASSERT_TRUE(transform(full.Span(), nullptr));
    ASSERT_TRUE(transform(folded.Span(), &state));
    for (auto block : {1UZ, 2UZ}) {
      const auto expected = layout.Bind(full.Span(), block);
      const auto actual = layout.Bind(folded.Span(), block);
      for (auto i = 0UZ; i < expected.size(); ++i) {
        ASSERT_NEAR(std::abs(actual[i] - expected[i]), 0., 1e-11);
      }
    }
  }
  const CASSCF mc(method, reference, MCSCFOrbitals{active});
  const auto result = mc.Run(
      context, targets, MCSCFAlgorithm::kSuperCIPT,
      {.integrals = GtoBackend::kLibcint, .fixed_projector_electrons = 1});
  const MCSCF direct(method, reference, MCSCFOrbitals{active},
                     MCSCFFCI<Group, RequireTimeReversal>{});
  const auto fci = direct.Run(
      context, targets, MCSCFAlgorithm::kSuperCIPT,
      {.integrals = GtoBackend::kLibcint, .fixed_projector_electrons = 1});
  const auto wmk = direct.Run(
      context, targets, MCSCFAlgorithm::kWMK,
      {.integrals = GtoBackend::kLibcint, .fixed_projector_electrons = 1});
  if (context.Rank() == 0) {
    msg::println("direct FCI Kramers SA |dE| {:.3e} Eh, |g| {:.3e} Eh",
                 std::abs(fci.energy - result.energy), fci.gradient_max);
  }
  EXPECT_TRUE(result.Converged());
  EXPECT_GT(result.iterations, 0UZ);
  EXPECT_TRUE(fci.Converged());
  EXPECT_GT(fci.iterations, 0UZ);
  EXPECT_NEAR(fci.energy, result.energy, 2e-10);
  EXPECT_TRUE(wmk.Converged());
  EXPECT_GT(wmk.wmk.microsteps, 0UZ);
  EXPECT_GT(wmk.wmk.updates, 0UZ);
  EXPECT_NEAR(wmk.energy, result.energy, 2e-10);
  // Lowest eigenvalues of the complete positive one-body frame by parity.
  EXPECT_NEAR(result.roots[0].energy, -.5943986220622, 2e-10);
  EXPECT_NEAR(result.roots[1].energy, -.0514364963150, 2e-10);
  EXPECT_NEAR(result.energy, -.4586580906254, 2e-10);
  for (auto j = 0UZ; j < targets.Targets().size(); ++j) {
    EXPECT_EQ(result.roots[j].level.target.irrep, targets.Targets()[j].irrep);
    EXPECT_EQ(result.roots[j].level.multiplicity, 2UZ);
    EXPECT_DOUBLE_EQ(result.roots[j].level.member_weight, j ? .125 : .375);
    EXPECT_LT(result.roots[j].residual, 1e-9);
    EXPECT_NEAR(fci.roots[j].energy, result.roots[j].energy, 2e-10);
    EXPECT_NEAR(wmk.roots[j].energy, result.roots[j].energy, 2e-10);
    EXPECT_LT(fci.roots[j].residual, 1e-9);
  }
  BasisHash published;
  for (const auto& root : wmk.coefficients) {
    double norm = 0.;
    for (const auto value : root.Span()) {
      norm += std::norm(value);
      published.Word(std::bit_cast<std::uint64_t>(value.real()));
      published.Word(std::bit_cast<std::uint64_t>(value.imag()));
    }
    EXPECT_NEAR(norm, 1., 1e-12);
  }
  const auto fingerprint =
      std::bit_cast<std::array<std::uint64_t, 4>>(published.Finish());
  context.MatchWords(fingerprint);
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  // The two odd-parity parent sectors have the same diagonal
  // working charge. The lifted x rotation distinguishes their parent irreps.
  constexpr auto parents = [] {
    std::array<std::uint16_t, 2> result{};
    for (auto irrep = std::uint16_t{}; irrep < Group::kBaseOrder; ++irrep) {
      bool odd_parity = false, even_z = false;
      for (auto g = std::uint16_t{}; g < Group::kBaseOrder; ++g) {
        const auto character = Group::Character(irrep, g).real();
        if (Group::CoordinateMask(g) == 7U) {
          odd_parity = character == -1.;
        } else if (Group::CoordinateMask(g) == 3U) {
          even_z = character == 1.;
        }
      }
      if (odd_parity && even_z) {
        const auto sign =
            CIDoubleGroupDeterminantSpace<Group>::RowSwapSign(irrep);
        result[sign == 1 ? 0 : 1] = irrep;
      }
    }
    return result;
  }();
  static_assert(parents[0] != parents[1]);
  constexpr auto neutral =
      States(parents[0], parents[1]).Weights(std::array{3., 1.});
  const auto scratch = CASCIScratch(context);
  const auto shared = (scratch / "mps").string();
  const auto local = (scratch / std::to_string(context.Rank())).string();
  context.Validate([&] {
    ArrayRequire(std::filesystem::create_directories(local));
    if (!context.Rank()) {
      ArrayRequire(std::filesystem::create_directories(shared));
    }
  });
  {
    constexpr std::array<block2::ubond_t, 4> bonds{8, 8, 8, 8};
    DMRGSolver<block2::ElemOpTypes::SGF, std::complex<double>> solver(
        local, mol.GetAllocator(), context.MemoryLimit(),
        {.stack_bytes = 32UZ * 1024 * 1024,
         .bond_dimension = 8,
         .sweeps = 4,
         .energy_tolerance = 1e-11,
         .davidson_tolerance = 1e-14,
         .bond_dimensions = bonds,
         .two_site_only = true,
         .mps_directory = shared},
        &context);
    const MCSCFOrbitals neutral_orbitals{std::span(active).first(4)};
    const MCSCF dmrg(method, reference, neutral_orbitals,
                     MCSCFDMRG<Group, RequireTimeReversal>{solver});
    const MCSCFOptions options{.max_cycles = 100,
                               .integrals = GtoBackend::kLibcint};
    constexpr auto algorithm = MCSCFAlgorithm::kSuperCIPT;
    const MCSCF neutral_stp(method, reference, neutral_orbitals,
                            MCSCFSTP<Group, RequireTimeReversal>{});
    const auto exact = neutral_stp.Run(context, neutral, algorithm, options);
    const auto optimized = dmrg.Run(context, neutral, algorithm, options);
    EXPECT_TRUE(exact.Converged());
    EXPECT_TRUE(optimized.Converged());
    EXPECT_GT(optimized.iterations, 0UZ);
    EXPECT_EQ(optimized.roots[0].dmrg_charge, optimized.roots[1].dmrg_charge);
    double error = 0., leakage = 0.;
    for (auto j = 0UZ; j < parents.size(); ++j) {
      EXPECT_EQ(optimized.roots[j].level.target.irrep, parents[j]);
      EXPECT_EQ(optimized.roots[j].level.multiplicity, 1UZ);
      EXPECT_NEAR(optimized.roots[j].energy, exact.roots[j].energy, 2e-9);
      EXPECT_LE(optimized.roots[j].dmrg_parent_leakage, 1e-9);
      error = std::max(
          error, std::abs(optimized.roots[j].energy - exact.roots[j].energy));
      leakage = std::max(leakage, optimized.roots[j].dmrg_parent_leakage);
    }
    if (!context.Rank()) {
      msg::println(
          "D2h* neutral DMRG {} rank(s), {} macros, |dEroot| {:.3e} Eh, "
          "parent leakage {:.3e}, |g| {:.3e} Eh",
          context.Size(), optimized.iterations, error, leakage,
          optimized.gradient_max);
    }
#if defined(AUTOQC_USE_HDF5) && defined(AUTOQC_TEST_TMP_DIR)
    CheckMCSCFMPSCheckpoint(context, dmrg, solver, neutral, exact, algorithm,
                            options);
#endif
  }
  context.Validate([&] {
    if (!context.Rank()) {
      std::filesystem::remove_all(scratch);
    }
  });
#endif
}

static void CheckMCSCFRootCrossing(const Mole& molecule,
                                   ExecutionContext& context) {
  constexpr std::array columns{0UZ, 1UZ};
  const AO2MODataVersion version{{}, 1};
  const std::array<double, 16> zero{};
  const CIActiveSpaceIdentity identity{
      MakeAOFrame(molecule.View(), AoRepresentation::kSpherical), version,
      version, columns};
  std::array<double, 2> original{}, updated{};
  const std::array<double, 4> diag{-.25, 0., 0., .25};
  const std::array<double, 4> cross{1., 0., 0., 1.};
  const CILocalBackend budget{molecule, context.MemoryLimit()};
  const auto check = [&](auto h, auto orbital_overlap, auto& next) {
    const CIHamiltonianView<double> input{
        identity, {h, {2, 2}}, {zero, {2, 2, 2, 2}},
        1,        0.,          CIOrbitalLayout::kInterleavedSpatial};
    const auto completed = WithMCSCFSpatialSTP<NoSymmetry::GroupType>(
        input, {1, {}}, 1, budget, context,
        [&](auto& op, auto vectors, auto values, auto, std::size_t scratch) {
          WithMCSCFSpatialHoming(
              op, vectors, values.size(), 2, 0, 1, 0, orbital_overlap,
              molecule.GetAllocator(), scratch, context, [&](auto find, auto) {
                const auto state = find(0, original, next);
                EXPECT_NEAR(state.fidelity, 1., 1e-13);
                if (orbital_overlap.Size()) {
                  EXPECT_EQ(state.index, 1UZ);
                  EXPECT_NEAR(values[state.index], .25, 1e-13);
                } else {
                  EXPECT_EQ(state.index, 0UZ);
                }
              });
        },
        orbital_overlap.Size() ? 1 : 0);
    EXPECT_TRUE(completed);
  };
  check(std::span(diag), NDArray<const double, 2>{}, original);
  const std::array<double, 4> swapped{.25, 0., 0., -.25};
  check(std::span(swapped), NDArray<const double, 2>(cross, {2, 2}), updated);
}

template <bool quartet = false>
static void CheckMCSCFSameIrrepKramers(ExecutionContext& context) {
  using T = std::complex<double>;
  using Group = DoublePointGroupTable<PointGroup::kCi>;
  using S = SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>;
  constexpr auto g = Group::kBaseOrder + (quartet ? 1 : 0);
  static_assert(Group::Dimension(g) == 1 && Group::Dual(g) == g);
  constexpr auto levels = quartet ? 3UZ : 2UZ;
  const auto mol = [] {
    if constexpr (quartet) {
      return Mole::Create()
          .Atom("He", 0., 0., 0.)
          .Basis("cc-pvtz")
          .MaxMemory(160)
          .Build();
    } else {
      return Mole::Create()
          .Atom("H", 0., 0., -.45)
          .Atom("H", 0., 0., .45)
          .Basis("cc-pvdz")
          .MaxMemory(160)
          .Build();
    }
  }();
  constexpr X2COneBodyOptions physical{.uncontract = false};
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<physical>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  X2CHF hf(mol);
  hf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto method = Method<decltype(h), GhfWaveFunction, S>::Bind(h, hf);
  const auto reference = method.Run(context);
  ASSERT_TRUE(reference.Report().converged);
  const auto state = reference.PointGroupState();
  const auto c = reference.Coefficients();
  const auto rank = c.shape()[1];
  const auto allocator = mol.GetAllocator();
  auto labels = AllocateSolverBuffer<std::size_t>(allocator, rank);
  auto count = 0UZ;
  for (auto i = 0UZ; i < rank; ++i) {
    if (state.Label(i).irrep == g) {
      labels.Span()[count++] = i;
    }
  }
  std::array<std::size_t, 2 * levels + (quartet ? 2 : 0)> active{};
  ASSERT_GT(count, 2 * levels);
  const auto same_irrep = labels.Span().first(count);
  std::ranges::sort(same_irrep, {},
                    [&](auto i) { return reference.Energies()[i]; });
  for (auto i = 0UZ; i < 2 * levels; i += 2) {
    const auto chosen = std::ranges::find_if(same_irrep, [&](auto j) {
      const auto earlier = std::span(active).first(i);
      return std::ranges::find(earlier, j) == earlier.end();
    });
    ASSERT_NE(chosen, same_irrep.end());
    active[i] = *chosen;
    active[i + 1] = state.KramersPartner(*chosen).first;
  }
  if constexpr (!quartet) {
    const auto a = std::span(active).first(2);
    const auto inactive = std::span(active).subspan(2, 2);
    WithMCSCFOrbitalChart<S>(
        reference, MCSCFOrbitals{a, inactive}, allocator, mol.MaxMemoryBytes(),
        [&](const auto& chart, auto partition) {
          constexpr auto kInactive = MCSCFOrbital::kInactive;
          constexpr auto kActive = MCSCFOrbital::kActive;
          constexpr auto kExternal = MCSCFOrbital::kExternal;
          constexpr std::array blocks{std::pair{kInactive, kActive},
                                      std::pair{kInactive, kExternal},
                                      std::pair{kActive, kExternal}};
          std::array<std::size_t, blocks.size()> counts{};
          for (const auto [p, q] : chart.Pairs()) {
            const auto roles = std::minmax(partition[p], partition[q]);
            const auto block =
                std::ranges::find(blocks, std::pair{roles.first, roles.second});
            ASSERT_NE(block, blocks.end());
            ++counts[block - blocks.begin()];
          }
          EXPECT_EQ(counts[0], 2UZ);
          EXPECT_GT(counts[1], 0UZ);
          EXPECT_EQ(counts[1], counts[2]);
        });
  }
  if constexpr (quartet) {
    const auto occupied = reference.Occupations();
    const auto first = std::ranges::find(occupied, 1.);
    ASSERT_NE(first, occupied.end());
    active[2 * levels] = as<std::size_t>(first - occupied.begin());
    active[2 * levels + 1] = state.KramersPartner(active[2 * levels]).first;
  }
  const auto one_body = reference.Hcore();
  auto projected = AllocateSolverBuffer<T>(allocator, count * count);
  auto vectors = AllocateSolverBuffer<T>(allocator, c.shape()[0] * count);
  auto tmp = AllocateSolverBuffer<T>(allocator, vectors.Size());
  NDArray<T, 2> subspace(vectors.Span(), {c.shape()[0], count});
  NDArray<T, 2> product(tmp.Span(), {c.shape()[0], count});
  for (auto i = 0UZ; i < c.shape()[0]; ++i) {
    for (auto j = 0UZ; j < count; ++j) {
      subspace.At({i, j}) = c.At({i, labels.Span()[j]});
    }
  }
  MatmulInto(one_body, subspace.AsConst(), product);
  const NDArray<T, 2> hs(projected.Span(), {count, count});
  MatmulInto(subspace.Adjoint(), product.AsConst(), hs);
  const NDArraySpace<T> space(count);
  const auto plan = SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
      space, 0, 0, 0, 0, EighWorkspace<T>(count));
  auto memory = plan.Allocate(allocator);
  ASSERT_TRUE(memory);
  SolverWorkspace work(plan, space, memory.Value().Span());
  auto eigenvalues = AllocateSolverBuffer<double>(allocator, count);
  auto eigenvectors = AllocateSolverBuffer<T>(allocator, count * count);
  ASSERT_EQ(
      EighInto(hs.AsConst(), NDArray<double, 1>(eigenvalues.Span(), {count}),
               space.Bind(eigenvectors.Span(), count), work.Lapack()),
      0);
  auto quartet_start = levels;
  if constexpr (quartet) {
    const auto v = eigenvalues.Span();
    quartet_start = std::abs(v[0] - v[2]) < 1e-9 ? 0UZ : 1UZ;
    EXPECT_NEAR(v[2 * quartet_start], v[2 * quartet_start + 3], 1e-9);
    EXPECT_GT(std::abs(v[4 * (1 - quartet_start)] - v[2]), 1e-8);
  }
  const auto targets = [&] {
    if constexpr (quartet) {
      constexpr auto first = States(g, g, g).Weights(std::array{2., 2., 1.});
      constexpr auto last = States(g, g, g).Weights(std::array{1., 2., 2.});
      return quartet_start == 0 ? first : last;
    } else {
      return States(g, g).Weights(std::array{3., 1.});
    }
  }();
  const auto nuclear = SCFClassicalEnergy(mol.View());
  const MCSCF stp(method, reference, MCSCFOrbitals{active},
                  MCSCFSTP<Group, RequireTimeReversal>{});
  const MCSCFOptions options{.integrals = GtoBackend::kLibcint,
                             .fixed_projector_electrons = 1,
                             .fixed_ci_restart_gradient = 0.};
  const auto verify = [&](const auto& solver, MCSCFAlgorithm algorithm,
                          std::string_view restart_backend = {}) {
    auto settings = options;
    if (!restart_backend.empty()) {
      settings.fixed_ci_restart_gradient = 1e-3;
    }
    const auto result = solver.Run(context, targets, algorithm, settings);
    EXPECT_TRUE(result.Converged());
    EXPECT_GT(result.iterations, 0);
    double max_error = 0.;
    for (auto j = 0UZ; j < levels; ++j) {
      EXPECT_EQ(result.roots[j].level.target, Root(g, j));
      EXPECT_EQ(result.roots[j].level.partner_irrep, g);
      EXPECT_EQ(result.roots[j].level.multiplicity, 2);
      EXPECT_EQ(result.roots[j].sector_root, j);
      EXPECT_GT(result.roots[j].fidelity, .99);
      const auto members =
          j >= quartet_start && j < quartet_start + 2 ? 2UZ : 1UZ;
      EXPECT_EQ(result.roots[j].subspace_size, members);
      const auto expected = nuclear + eigenvalues.Span()[2 * j];
      EXPECT_NEAR(result.roots[j].energy, expected, 2e-9);
      max_error =
          std::max(max_error, std::abs(result.roots[j].energy - expected));
    }
    if (!context.Rank()) {
      msg::println(
          "Ci* same-irrep KR algorithm {} over {} rank(s), "
          "{} macros, |dEroot| {:.3e} Eh, |g| {:.3e} Eh",
          as<unsigned>(algorithm), context.Size(), result.iterations, max_error,
          result.gradient_max);
    }
    if (!restart_backend.empty()) {
      EXPECT_GT(result.fixed_ci_restarts, 0UZ);
      EXPECT_GE(result.fixed_ci_microsteps, result.fixed_ci_restarts);
      EXPECT_GT(result.fixed_ci_model_evaluations, result.fixed_ci_restarts);
      EXPECT_GT(result.active_evaluations, result.fixed_ci_restarts);
      EXPECT_LE(result.gradient_max, settings.gradient_tolerance);
      if (!context.Rank()) {
        msg::println(
            "{} fixed-CI Kramers restart: {} accepted, {} orbital microsteps, "
            "{} active evaluations, |dEroot| {:.3e} Eh",
            restart_backend, result.fixed_ci_restarts,
            result.fixed_ci_microsteps, result.active_evaluations, max_error);
      }
    }
  };
  verify(stp, MCSCFAlgorithm::kSuperCI);
  if constexpr (!quartet) {
    const MCSCF direct(method, reference, MCSCFOrbitals{active},
                       MCSCFFCI<Group, RequireTimeReversal>{});
    verify(stp, MCSCFAlgorithm::kSuperCIPT, "STP");
    verify(direct, MCSCFAlgorithm::kSuperCIPT, "FCI");
  }

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  const auto scratch = CASCIScratch(context);
  const auto shared = (scratch / "mps").string();
  const auto local = (scratch / std::to_string(context.Rank())).string();
  context.Validate([&] {
    ArrayRequire(std::filesystem::create_directories(local));
    if (!context.Rank()) {
      ArrayRequire(std::filesystem::create_directories(shared));
    }
  });
  {
    constexpr std::array<block2::ubond_t, 4> bonds{8, 8, 8, 8};
    constexpr std::array noises{0., 0., 0., 0.};
    DMRGSolver<block2::ElemOpTypes::SGF, T> solver(
        local, allocator, context.MemoryLimit(),
        {.stack_bytes = 32UZ * 1024 * 1024,
         .bond_dimension = 8,
         .sweeps = 4,
         .energy_tolerance = 1e-11,
         .davidson_tolerance = 1e-14,
         .bond_dimensions = bonds,
         .noises = noises,
         .two_site_only = true,
         .mps_directory = shared},
        &context);
    const MCSCF dmrg(method, reference, MCSCFOrbitals{active},
                     MCSCFDMRG<Group, RequireTimeReversal>{solver});
    for (auto algorithm : {MCSCFAlgorithm::kSuperCI, MCSCFAlgorithm::kSuperCIPT,
                           MCSCFAlgorithm::kWMK}) {
      if (!context.Rank()) {
        msg::println(
            "Checking native DMRG for Ci* same-irrep KR with {} levels",
            levels);
      }
      const std::string_view restart_backend =
          !quartet && algorithm == MCSCFAlgorithm::kSuperCIPT ? "DMRG" : "";
      verify(dmrg, algorithm, restart_backend);
      solver.ClearSectors();
      if constexpr (quartet) {
        break;
      }
    }
    if constexpr (quartet) {
      constexpr auto unequal = States(g, g, g).Weights(std::array{1., 2., 3.});
      constexpr auto algorithm = MCSCFAlgorithm::kSuperCI;
      EXPECT_THROW((dmrg.Run(context, States(Root(g, quartet_start)), algorithm,
                             options)),
                   ArrayError);
      solver.ClearSectors();
      EXPECT_THROW((dmrg.Run(context, unequal, algorithm, options)),
                   ArrayError);
    }
  }
  context.Validate([&] {
    if (!context.Rank()) {
      std::filesystem::remove_all(scratch);
    }
  });
#endif
}

// A six-function auxiliary basis fits the spare RKB panel even for LiH.
static void CheckFittedWMKTrial(const Mole& mol,
                                const SCFResult<std::complex<double>>& ref,
                                std::span<const std::size_t> electronic,
                                ExecutionContext& context) {
  using T = std::complex<double>;
  using Model = MCSCFWMKModel<false, T, SCFOrbitalChart>;
  constexpr auto n = 12UZ, o = 7UZ, a = 2UZ;
  constexpr double scale = .75;
  static_assert(Model::FittedWorkspace(n, o, a, 6).elements <= o * n * o * o);
  const auto alloc = mol.GetAllocator();
  DF df(mol);
  const bool rkb = ref.Frame().layout == AOFrameLayout::kRkb;
  const auto extent = rkb ? 2 * n : n;
  ASSERT_EQ(ref.Report().rank, extent);
  df.Build(mol.View(), rkb ? DFSpace::kRkb : DFSpace::kSpinor);
  const auto view = df.Molecule().View();
  const AO2MOSelection<T> all{ref.Frame(),
                              MCSCFMixedVersion(ref, ref.Coefficients()),
                              ref.Coefficients(), electronic};
  std::array<std::size_t, o> occupied{};
  std::array<std::size_t, 2 * n> rows{}, columns{};
  rows.fill(o);
  columns.fill(n);
  for (auto i = 0UZ; i < n; ++i) {
    columns[electronic[i]] = i;
  }
  for (auto i = 0UZ; i < o; ++i) {
    occupied[i] = electronic[o - 1 - i];
    rows[occupied[i]] = i;
  }
  constexpr auto size = n * n * o * o;
  auto block = AllocateSolverBuffer<T>(alloc, 3 * size);
  const T poison{std::numeric_limits<double>::quiet_NaN()};
  std::ranges::fill(block.Span(), poison);
  const NDArray<T, 4> same(block.Span().first(size), {n, n, o, o}),
      cross(block.Span().subspan(size, size), {n, o, n, o}),
      opposite(block.Span().last(size), {n, o, o, n});
  BudgetAllocator budget(alloc, alloc.AvailableBytes());
  MCSCFWMKFittedInto(context, view, all, occupied, scale, same, cross, opposite,
                     budget);
  const auto finite = [](T z) {
    return std::isfinite(z.real()) && std::isfinite(z.imag());
  };
  ASSERT_TRUE(std::ranges::all_of(block.Span(), finite));
  if (!rkb) {
    constexpr auto c = o - a, count = o * o * o * n;
    auto mixed = AllocateSolverBuffer<T>(alloc, 2 * count);
    std::ranges::fill(mixed.Span(), poison);
    const NDArray<T, 4> full(mixed.Span().first(count), {o, o, o, n}),
        trace(mixed.Span().last(count), {o, o, o, n});
    ASSERT_TRUE(TryMCSCFMixedFittedInto(context, view, occupied, all, scale,
                                        full, budget));
    ASSERT_TRUE(TryMCSCFMixedFittedInto(context, view, occupied, all, scale,
                                        trace, budget, c));
    ASSERT_TRUE(std::ranges::all_of(mixed.Span(), finite));
    // Every Coulomb, exchange and active 2-RDM term in the physical Fock.
    double error = 0.;
    for (auto j = 0UZ; j < o; ++j) {
      for (auto k = 0UZ; k < o; ++k) {
        for (auto i = 0UZ; i < o; ++i) {
          if (j == k || i == k || (k >= c && (i >= c || j >= c))) {
            for (auto b = 0UZ; b < n; ++b) {
              error = std::max(error, std::abs(trace.At({j, k, i, b}) -
                                               full.At({j, k, i, b})));
            }
          }
        }
      }
    }
    EXPECT_LT(error, 1e-11);
  } else {
    // Include a prefix and a gap. Check both layouts against complex Q dots.
    constexpr auto m = 2 * n, d = 16UZ, length = m * m * d * d;
    std::array<std::size_t, m> orbitals{};
    std::iota(orbitals.begin(), orbitals.end(), 0UZ);
    auto space = all;
    space.columns = orbitals;
    const auto aux = view.coulomb->Rank();
    auto buf = AllocateSolverBuffer<T>(alloc, 3 * length + aux * m * m);
    std::ranges::fill(buf.Span().first(3 * length), poison);
    const NDArray<T, 4> pqij(buf.Span().first(length), {m, m, d, d}),
        piqj(buf.Span().subspan(length, length), {m, d, m, d}),
        pijq(buf.Span().subspan(2 * length, length), {m, d, d, m});
    const NDArray<T, 3> factors(buf.Span().subspan(3 * length), {aux, m, m});
    AO2MOFactorsInto(view, space, space, factors, alloc,
                     budget.AvailableBytes());
    std::array<std::size_t, d> occ{};
    std::iota(occ.begin(), occ.end(), 0UZ);
    occ.back() = m - 1;
    MCSCFWMKFittedInto(context, view, space, occ, scale, pqij, piqj, pijq,
                       budget);
    ASSERT_TRUE(std::ranges::all_of(buf.Span().first(3 * length), finite));
    double error = 0.;
    for (auto p = 0UZ; p < m; ++p) {
      for (auto i = 0UZ; i < d; ++i) {
        for (auto q = 0UZ; q < m; ++q) {
          for (auto j = 0UZ; j < d; ++j) {
            T direct{}, reverse{};
            for (auto l = 0UZ; l < aux; ++l) {
              const auto x = scale * factors.At({l, p, occ[i]});
              direct += x * factors.At({l, q, occ[j]});
              reverse += x * factors.At({l, occ[j], q});
            }
            error = std::max({error, std::abs(piqj.At({p, i, q, j}) - direct),
                              std::abs(pijq.At({p, i, j, q}) - reverse)});
          }
        }
      }
    }
    EXPECT_LT(error, 1e-11);
  }
  std::array<T, n * n> h{};
  const MCSCFWMKIntegrals<T> panels{{h, {n, n}},
                                    same.AsConst(),
                                    cross.AsConst(),
                                    opposite.AsConst(),
                                    std::span(rows).first(extent),
                                    o,
                                    std::span(columns).first(rkb ? extent : 0)};
  std::array<double, 2 * n> tags{};
  std::array<std::uint8_t, 2 * n> allowed{};
  allowed[occupied.front()] = allowed[occupied.back()] =
      allowed[electronic.back()] = 1;
  tags[occupied.front()] = 2.;
  tags[occupied.back()] = 1.;
  const SCFOrbitalChart chart({std::span(tags).first(extent), {1, extent}},
                              alloc, std::span(allowed).first(extent));
  ASSERT_EQ(chart.Coordinates(), 3UZ);
  Model model(chart, panels, occupied, alloc, &context);
  const std::array<T, 3> step{T{.12, -.04}, T{-.03, .08}, T{.01, .11}};
  const NDArray<const T, 1> x(step, {3});
  const auto trial = [&](auto& fit, NDArray<const T, 1> angles, bool split) {
    std::array<T, 24> values{};
    auto span = std::span<T>(values);
    const NDArray<T, 2> one(span.first(4), {a, a});
    const NDArray<T, 4> two(span.subspan(4, 16), {a, a, a, a});
    const NDArray<T, 1> gradient(span.subspan(20, 3), {3});
    values.back() = fit.Active(angles, .5, one, two, split);
    if (split) {
      context.Sum(span);
    }
    fit.Gradient(angles, one.AsConst(), two.AsConst(), gradient);
    if (split) {
      context.Sum(gradient.Storage());
    }
    return values;
  };
  const auto expected = trial(model, x, false);
  ASSERT_TRUE(model.TryPrepareActivePairs(alloc, mol.MaxMemoryBytes()));
  const auto bytes = view.coulomb->Rank() * n * n * sizeof(T);
  EXPECT_FALSE(model.TryPrepareFittedActive(context, view, all, a, scale, alloc,
                                            bytes - 1));
  for (bool use : {false, true}) {
    if (use) {
      ASSERT_TRUE(model.TryPrepareFittedActive(context, view, all, a, scale,
                                               alloc, alloc.AvailableBytes()));
    }
    const auto actual = trial(model, x, model.CanSplitActive());
    for (auto i = 0UZ; i < actual.size(); ++i) {
      EXPECT_LT(std::abs(expected[i] - actual[i]), 1e-10) << i;
    }
  }

  // A nearly external occupied column must retain the displacement model.
  MCSCFWMKModel<false, T, SCFOrbitalChart, true> exact(chart, panels, occupied,
                                                       alloc, &context);
  std::array<T, 3> large{};
  for (auto k = 0UZ; k < large.size(); ++k) {
    const auto [p, q] = chart.Pairs()[k];
    if (p == electronic.back() || q == electronic.back()) {
      large[k] = 1.4;
      break;
    }
  }
  const NDArray<const T, 1> far(large, {3});
  const auto fallback = trial(exact, far, false);
  ASSERT_TRUE(exact.TryPrepareActivePairs(alloc, alloc.AvailableBytes()));
  const auto packed = trial(exact, far, exact.CanSplitActive());
  for (auto i = 0UZ; i < packed.size(); ++i) {
    EXPECT_LT(std::abs(packed[i] - fallback[i]), 1e-10) << i;
  }

  // The determinant trace uses all four legs for DF and up to two
  // external legs for mixed panels. Test an active hole as well.
  const auto aux = view.coulomb->Rank();
  auto data = AllocateSolverBuffer<T>(alloc, aux * n * n);
  const NDArray<T, 3> factors(data.Span(), {aux, n, n});
  AO2MOFactorsInto(view, all, all, factors, alloc, budget.AvailableBytes());
  const auto energy = [&](const auto& angles, bool fitted, std::size_t filled) {
    std::array<T, 4 * n * n> id{}, rotation{};
    const NDArray<T, 2> identity(id, {extent, extent}),
        u(rotation, {extent, extent});
    for (auto i = 0UZ; i < extent; ++i) {
      identity.At({i, i}) = 1.;
    }
    chart.RotateInto(identity.AsConst(), NDArray<const T, 1>(angles, {3}), u);
    std::array<T, n * n> elements{};
    const NDArray<T, 2> d(elements, {n, n});
    for (auto i = 0UZ; i < n; ++i) {
      for (auto j = 0UZ; j < n; ++j) {
        for (auto p : std::span(occupied).first(filled)) {
          d.At({i, j}) +=
              u.At({electronic[i], p}) * std::conj(u.At({electronic[j], p}));
        }
      }
    }
    T e{.5};
    for (auto i = 0UZ; i < n; ++i) {
      for (auto j = 0UZ; j < n; ++j) {
        for (auto k = 0UZ; k < n; ++k) {
          for (auto l = 0UZ; l < n; ++l) {
            if (!fitted && (i >= o) + (j >= o) + (k >= o) + (l >= o) > 2) {
              continue;
            }
            T eri{};
            for (auto q = 0UZ; q < aux; ++q) {
              eri += factors.At({q, i, j}) * factors.At({q, k, l});
            }
            e += .5 * scale * eri *
                 (d.At({j, i}) * d.At({l, k}) - d.At({l, i}) * d.At({j, k}));
          }
        }
      }
    }
    return std::real(e);
  };
  std::array<T, 4> h1{};
  std::array<T, 16> h2{}, pair{};
  const NDArray<T, 2> one(h1, {a, a});
  const NDArray<T, 4> two(h2, {a, a, a, a});
  const NDArray<const T, 4> d2(pair, {a, a, a, a});
  for (bool fitted : {false, true}) {
    if (fitted) {
      ASSERT_TRUE(exact.TryPrepareFittedActive(context, view, all, a, scale,
                                               alloc, alloc.AvailableBytes()));
    }
    for (auto filled : {o - 1, o}) {
      const T last = filled == o ? 1. : 0.;
      const std::array<T, 4> density{1., 0., 0., last};
      const NDArray<const T, 2> d1(density, {a, a});
      pair[5] = pair[10] = last;
      pair[6] = pair[9] = -last;
      std::array<T, 3> gradient{};
      const bool split = exact.CanSplitActive();
      double core = exact.Active(x, .5, one, two, split);
      exact.Gradient(x, d1, d2, {gradient, {3}});
      if (split) {
        context.Sum(std::span(&core, 1));
        context.Sum(one.Storage());
        context.Sum(two.Storage());
        context.Sum(std::span<T>(gradient));
      }
      EXPECT_NEAR(
          MCSCFWMKExpectation(core, one.AsConst(), two.AsConst(), d1, d2),
          energy(step, fitted, filled), 1e-11);
      constexpr double dt = 1e-5;
      for (auto k = 0UZ; k < step.size(); ++k) {
        for (T z : {T{1.}, T{0., 1.}}) {
          auto plus = step, minus = step;
          plus[k] += dt * z;
          minus[k] -= dt * z;
          EXPECT_NEAR(
              std::real(std::conj(z) * gradient[k]),
              (energy(plus, fitted, filled) - energy(minus, fitted, filled)) /
                  (2 * dt),
              1e-8);
        }
      }
    }
  }
}

// A single Hermitian factor supplies consistent direct and exchange panels.
// The inactive determinant is large enough to use the sparse response.
static void CheckInactiveWMKResponse(Allocator alloc,
                                     ExecutionContext& context) {
  using T = std::complex<double>;
  constexpr auto n = 17UZ, a = 8UZ, size = n * n * n * n;
  std::array<std::size_t, 2 * n> ids{};
  std::iota(ids.begin(), ids.end(), 0UZ);
  auto buffer = AllocateSolverBuffer<T>(alloc, size);
  const NDArray<T, 4> eri(buffer.Span(), {n, n, n, n});
  const auto factor = [](auto i, auto j) {
    return T(as<double>(i + j + 1), as<double>(i) - as<double>(j)) / 64.;
  };
  for (auto i = 0UZ; i < n; ++i) {
    for (auto j = 0UZ; j < n; ++j) {
      for (auto k = 0UZ; k < n; ++k) {
        for (auto l = 0UZ; l < n; ++l) {
          eri.At({i, j, k, l}) = factor(i, j) * factor(k, l);
        }
      }
    }
  }
  std::array<T, n * n> h{};
  const MCSCFWMKIntegrals<T> panels{
      {h, {n, n}}, eri.AsConst(), eri.AsConst(), eri.AsConst(), ids, n, ids};
  std::array<double, 2 * n> tags{};
  std::array<std::uint8_t, 2 * n> allowed{};
  for (auto i = 0UZ; i < n; ++i) {
    tags[i] = i < n - a ? 2. : 1.;
    allowed[i] = 1;
  }
  for (const auto extent : {n, 2 * n}) {
    const SCFOrbitalChart chart({std::span(tags).first(extent), {1, extent}},
                                alloc, std::span(allowed).first(extent));
    auto frame = panels;
    frame.occupied_index = std::span(ids).first(extent);
    frame.electronic_index = std::span(ids).first(extent == n ? 0 : extent);
    MCSCFWMKModel<false, T, SCFOrbitalChart> model(
        chart, frame, std::span(ids).first(n), alloc, &context);
    constexpr auto m = (n - a) * a;
    ASSERT_EQ(chart.Coordinates(), m);
    std::array<T, m> direction{}, expected{}, actual{};
    const NDArray<T, 1> step(direction, {m});
    for (auto i = 0UZ; i < m; ++i) {
      step.At({i}) = std::polar(.01, as<double>(i));
    }
    std::array<T, a * a> d{};
    std::array<T, a * a * a * a> gamma{};
    const NDArray<T, 2> d1(d, {a, a});
    const NDArray<T, 4> d2(gamma, {a, a, a, a});
    for (auto i = 0UZ; i < a; ++i) {
      for (auto j = 0UZ; j < a; ++j) {
        d1.At({i, j}) = (i == j ? 1. : 0.) - 1. / a;
      }
    }
    d1.At({0, 1}) += T{0., .12};
    d1.At({1, 0}) = std::conj(d1.At({0, 1}));
    d2.At({0, 1, 0, 1}) = d2.At({1, 0, 1, 0}) = .375;
    d2.At({0, 1, 1, 0}) = d2.At({1, 0, 0, 1}) = -.375;
    // Exercise the last packed row and an imaginary response on both charts.
    d2.At({a - 1, 2, 0, 1}) = d2.At({2, a - 1, 1, 0}) = T{0., .25};
    d2.At({a - 1, 2, 1, 0}) = d2.At({2, a - 1, 0, 1}) = T{0., -.25};
    ASSERT_TRUE(model.TryPrepareActivePairs(alloc, alloc.AvailableBytes()));
    const auto apply = [&](auto& out) {
      model.Freeze(d1.AsConst(), d2.AsConst());
      model.Hessian(step.AsConst(), d1.AsConst(), d2.AsConst(), {out, {m}},
                    &context);
    };
    for (auto diagonal : {0., .3}) {
      gamma.front() = diagonal;
      apply(expected);
      ASSERT_TRUE(model.TryPrepareMixedGemm(alloc, alloc.AvailableBytes()));
      apply(actual);
      for (auto i = 0UZ; i < m; ++i) {
        EXPECT_LT(std::abs(actual[i] - expected[i]), 1e-11) << i;
      }
      ASSERT_TRUE(model.ReleaseMixedGemm());
    }
  }
}

static void CheckFittedDiracPanels(const Mole& mol, ExecutionContext& context) {
  using T = std::complex<double>;
  constexpr DiracOptions dc{};
  constexpr auto backend = GtoBackend::kLibcint;
  DF df(mol);
  df.Build("def2-universal-jkfit", DFSpace::kRkb);
  const auto& fitted = df.Molecule();
  const auto h = MakeDiracElectronicHamiltonian<dc>();
  DHF<dc> dhf(fitted);
  dhf.WithBackend(backend).WithInitialGuess(InitialGuessKind::kCore);
  const auto hf = Method<decltype(h), GhfWaveFunction>::Bind(h, dhf);
  const auto ref = hf.Run(context);
  ASSERT_TRUE(ref.Report().converged);
  ASSERT_EQ(ref.Report().rank, 24UZ);
  std::array<std::size_t, 12> electronic{};
  RkbSCFOrbitals::ElectronicColumnsInto(ref.Energies(), dc.light_speed,
                                        electronic);
  ASSERT_GT(electronic.front(), 0UZ);
  CheckFittedWMKTrial(mol, ref, electronic, context);
  {
    constexpr X2COneBodyOptions x2c{.uncontract = false};
    const auto h2 = Hamiltonian{OneBody<ElectronSpecies, X2C1e<x2c>>{},
                                SameSpeciesCoulomb<ElectronSpecies>{},
                                ClampedNucleiEnergy{}};
    X2CHF method(mol);
    method.WithBackend(backend).WithInitialGuess(InitialGuessKind::kCore);
    const auto spinor =
        Method<decltype(h2), GhfWaveFunction>::Bind(h2, method).Run(context);
    ASSERT_TRUE(spinor.Report().converged);
    std::array<std::size_t, 12> indices{};
    std::iota(indices.begin(), indices.end(), 0UZ);
    CheckFittedWMKTrial(mol, spinor, indices, context);
  }
  const std::array ids{electronic[3], electronic[0], electronic[6],
                       electronic[1], 0UZ};
  const auto occupied = std::span(ids).first<2>();
  // Independently stream the LL/SS quartets, including a negative-energy ket.
  std::array<T, 24UZ * 5> coefficients{};
  std::array<T, 5UZ * 5 * 5 * 5> values{};
  const NDArray<T, 2> c(coefficients, {24, 5});
  const NDArray<T, 4> eri(values, {5, 5, 5, 5});
  for (auto i = 0UZ; i < 24; ++i) {
    for (auto p = 0UZ; p < ids.size(); ++p) {
      c.At({i, p}) = ref.Coefficients().At({i, ids[p]});
    }
  }
  auto local = context.Local();
  GtoRequest request(backend, GtoOperator::kCoulomb, AoRepresentation::kSpinor);
  request.schwarz_cutoff = 0.;
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const RkbJKPlan plan(fitted.View(), request, JKAlgorithm::kDirect, dc,
                       mol.GetAllocator(), local, mol.MaxMemoryBytes());
  SpinorMOIntegralWorkspace workspace(plan, ids.size(), 1, mol.GetAllocator());
  workspace.Into(ref.Frame(), c.AsConst(), eri);
  local.Close();
  WithMCSCFSpinorMixedFrame<true>(
      hf, ref, nullptr, occupied, backend, context, [&](auto, auto panels) {
        EXPECT_FALSE(panels.IsElectronic(ids.back()));
        // Compare the compact electronic rows to the full chart polynomial,
        // including virtual shifts, occupied shifts and zero negative rows.
        std::array<T, 24UZ * 24> delta{};
        constexpr std::array offsets{0UZ, 2UZ, 4UZ};
        const std::array rows{ids[1], ids[2], ids[0], ids[3]};
        const NDArray<T, 2> shift(delta, {24, 24});
        for (auto i = 0UZ; i < rows.size(); ++i) {
          shift.At({rows[i], occupied[i / 2]}) =
              std::polar(.11, .4 * as<double>(i));
        }
        const MCSCFWMKShift<T> trial{shift.AsConst(), occupied, offsets, rows};
        const auto check = [&]<MCSCFWMKTransform mode>() {
          std::array<T, 2UZ * 24 * 2 * 2> actual{}, expected{};
          const std::array shape{2UZ, 24UZ, 2UZ, 2UZ};
          MCSCFWMKPolynomialInto<mode>(
              panels, trial, [&](auto p) { return panels.ERI(p); },
              NDArray<T, 4>(expected, shape));
          std::ranges::fill(actual, T{1});
          MCSCFWMKMixedERIInto<mode>(panels, trial,
                                     NDArray<T, 4>(actual, shape));
          EXPECT_EQ(actual, expected);
        };
        check.template operator()<MCSCFWMKTransform::kGradient>();
        check.template operator()<MCSCFWMKTransform::kHessian>();

        std::array<double, 24> tags{};
        std::array<std::uint8_t, 24> allowed{};
        for (auto p = 0UZ; p < 4; ++p) {
          tags[ids[p]] = p < 2 ? 1. : 0.;
          allowed[ids[p]] = 1;
        }
        const auto alloc = mol.GetAllocator();
        const SCFOrbitalChart chart({tags, {1, 24}}, alloc, allowed);
        ASSERT_EQ(chart.Coordinates(), 4UZ);
        MCSCFWMKModel<false, T, SCFOrbitalChart> model(chart, panels, occupied,
                                                       alloc, &context);
        std::array<T, 4> step{}, one{}, grad{}, action{};
        std::array<T, 16> two{};
        for (auto i = 0UZ; i < 4; ++i) {
          step[i] = std::polar(.08, .4 * as<double>(i));
        }
        const NDArray<const T, 1> x(step, {4});
        const auto evaluate = [&](bool split = false) {
          const NDArray<T, 2> h1(one, {2, 2});
          const NDArray<T, 4> h2(two, {2, 2, 2, 2});
          model.Active(x, .5, h1, h2, split);
          if (split) {
            context.Sum(h1.Storage());
            context.Sum(h2.Storage());
          }
          model.Gradient(x, h1.AsConst(), h2.AsConst(), {grad, {4}});
          if (split) {
            context.Sum(std::span<T>(grad));
          }
          model.Freeze(h1.AsConst(), h2.AsConst());
          model.Hessian(x, h1.AsConst(), h2.AsConst(), {action, {4}});
        };
        evaluate();
        const auto ref_one = one, ref_grad = grad, ref_action = action;
        const auto ref_two = two;
        // Synthetic alternating density and a perturbed, nonalternating
        // control. Compare the cached response with the polynomial action.
        const auto response = [&](T diagonal) {
          std::array<T, 16> gamma{};
          gamma[0] = diagonal;
          gamma[5] = gamma[10] = T{.375};
          gamma[6] = gamma[9] = T{-.375};
          const NDArray<const T, 2> d1(ref_one, {2, 2});
          const NDArray<const T, 4> d2(gamma, {2, 2, 2, 2});
          std::array<T, 4> y{};
          model.Freeze(d1, d2);
          model.Hessian(x, d1, d2, {y, {4}}, &context);
          return y;
        };
        const auto alternating = response(T{}), general = response(T{.2});
        const auto trial_step = step;
        step = {T{1}, T{}, T{}, T{}};
        const auto real_column = response(T{});
        step = {T{}, T{}, T{0, -1}, T{}};
        const auto imaginary_column = response(T{});
        step = trial_step;
        ASSERT_TRUE(model.TryPrepareActivePairs(alloc, mol.MaxMemoryBytes()));
        EXPECT_EQ(model.CanSplitActive(), context.Size() > 1);
        // Four permitted rotations, 24 possible electronic/occupied entries.
        // The projected maps fit in 1 KiB even on one rank, dense maps do not.
        EXPECT_FALSE(model.TryPrepareMixedGemm(alloc, 1));
        ASSERT_TRUE(model.TryPrepareMixedGemm(alloc, 1024));
        const auto compact = response(T{}), full = response(T{.2});
        step = {T{1}, T{}, T{}, T{}};
        const auto real_compact = response(T{});
        step = {T{}, T{}, T{0, -1}, T{}};
        const auto imaginary_compact = response(T{});
        step = trial_step;
        for (auto i = 0UZ; i < action.size(); ++i) {
          EXPECT_LT(std::abs(compact[i] - alternating[i]), 1e-11);
          EXPECT_LT(std::abs(full[i] - general[i]), 1e-11);
          EXPECT_LT(std::abs(real_compact[i] - real_column[i]), 1e-11);
          EXPECT_LT(std::abs(imaginary_compact[i] - imaginary_column[i]),
                    1e-11);
        }
        evaluate(context.Size() > 1);
        for (auto i = 0UZ; i < 4; ++i) {
          EXPECT_LT(std::abs(one[i] - ref_one[i]), 1e-11);
          EXPECT_LT(std::abs(grad[i] - ref_grad[i]), 1e-11);
          EXPECT_LT(std::abs(action[i] - ref_action[i]), 1e-11);
        }
        for (auto i = 0UZ; i < 16; ++i) {
          EXPECT_LT(std::abs(two[i] - ref_two[i]), 1e-11);
        }
        // Zero rotation preserves the nonmonotone occupied columns.
        step.fill(T{});
        EXPECT_DOUBLE_EQ(model.ActiveExactOccupied(x, .5, {one, {2, 2}},
                                                   {two, {2, 2, 2, 2}}),
                         .5);
        for (auto i = 0UZ; i < two.size(); ++i) {
          EXPECT_LT(
              std::abs(two[i] - eri.At({i / 8, i / 4 % 2, i / 2 % 2, i % 2})),
              1e-10);
        }
        for (auto p = 0UZ; p < 4; ++p) {
          for (auto q = 0UZ; q < 4; ++q) {
            for (const auto& indices :
                 {std::array{p, q, 0UZ, 1UZ}, std::array{p, 0UZ, q, 1UZ},
                  std::array{p, 0UZ, 1UZ, q}}) {
              const auto [a, b, r, s] = indices;
              EXPECT_LT(std::abs(panels.ERI({ids[a], ids[b], ids[r], ids[s]}) -
                                 eri.At({a, b, r, s})),
                        1e-10);
            }
          }
        }
      });
  WithMCSCFSpinorMixedFrame(
      hf, ref, nullptr, occupied, backend, context, [&](auto, auto, auto g) {
        for (auto q = 0UZ; q < ids.size(); ++q) {
          EXPECT_LT(std::abs(g.At({0, ids[q], 1, 0}) - eri.At({0, q, 1, 0})),
                    1e-10);
        }
      });
}

static void CheckDiracSinglesFock(ExecutionContext& context) {
  using T = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("Li", 0., 0., 0.)
                       .Atom("H", 0., 0., 1.6)
                       .Basis("sto-3g")
                       .MaxMemory(128)
                       .Build();
  CheckFittedDiracPanels(mol, context);
  CheckInactiveWMKResponse(mol.GetAllocator(), context);
  constexpr DiracOptions physical{.interaction = DiracInteraction::kBreit};
  const auto h = MakeDiracElectronicHamiltonian<physical>();
  DHF<physical> dhf(mol);
  dhf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto hf = Method<decltype(h), GhfWaveFunction>::Bind(h, dhf);
  const auto reference = hf.Run(context);
  ASSERT_TRUE(reference.Report().converged);
  constexpr auto rank = 24UZ;
  ASSERT_EQ(reference.Report().rank, rank);
  std::array<std::size_t, rank / 2> electronic{};
  RkbSCFOrbitals::ElectronicColumnsInto(reference.Energies(),
                                        physical.light_speed, electronic);
  const auto closed = std::span(electronic).first<2>();
  const auto active = std::span(electronic).subspan<2, 4>();
  std::array<MCSCFOrbital, rank> partition;
  partition.fill(MCSCFOrbital::kExcluded);
  for (const auto p : electronic) {
    partition[p] = MCSCFOrbital::kExternal;
  }
  for (const auto p : closed) {
    partition[p] = MCSCFOrbital::kInactive;
    EXPECT_EQ(reference.Occupations()[p], 1.);
  }
  std::array<T, 16> density{};
  for (auto i = 0UZ; i < active.size(); ++i) {
    partition[active[i]] = MCSCFOrbital::kActive;
    density[5 * i] = reference.Occupations()[active[i]];
  }
  std::array<T, rank * rank> values{}, half{}, expected{};
  const NDArray<T, 2> f(values, {rank, rank});
  const NDArray<T, 2> tmp(half, {rank, rank});
  const NDArray<T, 2> reference_fock(expected, {rank, rank});
  MCSCFFockInto(hf, reference, nullptr, closed, active,
                NDArray<const T, 2>(density, {4, 4}), f, context,
                mol.MaxMemoryBytes(), partition);
  const auto c = reference.Coefficients();
  MatmulInto(reference.Fock(), c, tmp);
  MatmulInto(c.Adjoint(), tmp.AsConst(), reference_fock);
  for (auto p = 0UZ; p < rank; ++p) {
    for (auto q = 0UZ; q < rank; ++q) {
      if (partition[p] == MCSCFOrbital::kExcluded ||
          partition[q] == MCSCFOrbital::kExcluded) {
        EXPECT_EQ(f.At({p, q}), T{});
      } else {
        EXPECT_NEAR(std::abs(f.At({p, q}) - reference_fock.At({p, q})), 0.,
                    1e-9);
      }
    }
  }
}

static void CheckWMKDistributedHessian(ExecutionContext& context) {
  constexpr auto n = kMCSCFWMKCompleteLimit + 1;
  constexpr auto target = 1e-5;
  const NDArraySpace<double> space(n);
  std::array<double, n> storage{};
  const NDArray<double, 1> step(storage, {n});
  const auto diagonal = [](auto i) { return 1. + double(i % 3); };
  const auto evaluate = [&](auto x,
                            auto gradient) -> std::optional<MCSCFWMKPoint> {
    double energy = 0.;
    for (auto i = 0UZ; i < n; ++i) {
      const auto dx = x.At({i}) - target;
      gradient.At({i}) = diagonal(i) * dx;
      energy += .5 * gradient.At({i}) * dx;
    }
    return MCSCFWMKPoint{energy, 0.};
  };
  const auto ranks = as<std::size_t>(context.Size());
  const auto rank = as<std::size_t>(context.Rank());
  const auto owned = (n + ranks - rank - 1) / ranks;
  std::array<double, n> refit_diagonal{};
  for (auto pass = 0UZ; pass < 3; ++pass) {
    const bool complete = pass == 0, reuse_diagonal = pass == 2;
    const auto evaluated = reuse_diagonal ? 0 : owned;
    const auto cache =
        complete ? std::span<double>{} : std::span<double>(refit_diagonal);
    auto actions = 0UZ;
    const auto hessian = [&](auto x, auto image) {
      for (auto i = 0UZ; i < n; ++i) {
        if (actions < evaluated && x.At({i}) != 0.) {
          EXPECT_EQ(i % ranks, rank);
        }
        image.At({i}) = diagonal(i) * x.At({i});
      }
      ++actions;
    };
    const auto report = MCSCFWMKMicroInto<true>(
        space, evaluate, hessian, [](bool) {}, step, .01, 1e-9, 8,
        SystemAllocator(), kMaxAllocation, context, false, complete,
        std::numeric_limits<double>::infinity(), nullptr, cache,
        reuse_diagonal);
    EXPECT_EQ(report.actions, (reuse_diagonal ? 0UZ : n) + actions - evaluated);
    if (complete) {
      EXPECT_EQ(actions, owned);
    } else {
      EXPECT_GT(actions, evaluated);
      for (auto i = 0UZ; i < n; ++i) {
        EXPECT_EQ(refit_diagonal[i], diagonal(i));
      }
    }
    for (auto value : storage) {
      EXPECT_NEAR(value, target, 1e-9);
    }
  }
  // A real-linear Hessian has a different diagonal for each quadrature.
  using T = std::complex<double>;
  constexpr auto m = n / 2 + 1;
  const SCFCoordinateSpace<T, SCFOrbitalChart> spinor(m);
  std::array<T, m> values{};
  std::array<double, 2 * m> curvatures{};
  const auto action = [](T z) { return T{2. * z.real(), 9. * z.imag()}; };
  constexpr T optimum{target, -2. * target};
  const auto quadratic = [&](auto x,
                             auto gradient) -> std::optional<MCSCFWMKPoint> {
    double energy = 0.;
    for (auto i = 0UZ; i < m; ++i) {
      const auto delta = x.At({i}) - optimum;
      gradient.At({i}) = action(delta);
      energy += .5 * std::real(std::conj(delta) * gradient.At({i}));
    }
    return MCSCFWMKPoint{energy, 0.};
  };
  const auto image = [&](auto x, auto y) {
    for (auto i = 0UZ; i < m; ++i) {
      y.At({i}) = action(x.At({i}));
    }
  };
  MCSCFWMKMicroInto<false>(
      spinor, quadratic, image, [](bool) {}, NDArray<T, 1>(values, {m}), .01,
      1e-10, 8, SystemAllocator(), kMaxAllocation, context, false, false,
      std::numeric_limits<double>::infinity(), nullptr, curvatures);
  for (auto i = 0UZ; i < m; ++i) {
    EXPECT_EQ(curvatures[i], 2.);
    EXPECT_EQ(curvatures[m + i], 9.);
    EXPECT_LT(std::abs(values[i] - optimum), 1e-10);
  }

  // A quartic term can reverse the fitted energy change without changing
  // the AH at the origin. A missing root must never yield a proposal.
  for (const bool root_available : {true, false}) {
    auto commits = 0UZ;
    const auto fit = [&](auto x, auto g) -> std::optional<MCSCFWMKPoint> {
      const auto squared = spinor.Dotc(x, x);
      if (!root_available && squared > 0.) {
        return std::nullopt;
      }
      auto point = quadratic(x, g);
      const auto scale = squared / std::norm(optimum);
      point->energy += scale * squared;
      spinor.Axpy(4. * scale, x, g);
      return point;
    };
    const auto report = MCSCFWMKMicroInto<false>(
        spinor, fit, image,
        [&](bool accept) { commits += as<std::size_t>(accept); },
        NDArray<T, 1>(values, {m}), .01, 1e-10, 8, SystemAllocator(),
        kMaxAllocation, context, false, false,
        std::numeric_limits<double>::infinity(), nullptr, curvatures, true, 0.,
        nullptr, EighDriver::kQr, false, true);
    EXPECT_EQ(commits, 1UZ);
    EXPECT_EQ(report.microsteps, 0UZ);
    EXPECT_EQ(report.reduction > 0., root_available);
    EXPECT_EQ(std::abs(values[0]) > 0., root_available);
    if (root_available) {
      EXPECT_EQ(report.solves, 2UZ);
    }
  }
}

static void CheckPackedSpatialPairExchange(const Mole& molecule,
                                           ExecutionContext& context) {
  const auto frame = MakeAOFrame(molecule.View(), AoRepresentation::kSpherical);
  ASSERT_EQ(frame.dimension, 2UZ);
  constexpr std::array coefficients{.7, -.4, .6, .2, .9, -.5};
  const NDArray<const double, 2> c(coefficients, {2, 3});
  constexpr std::array columns{1UZ, 0UZ, 2UZ};
  constexpr std::array selected{2UZ, 1UZ};
  const AO2MODataVersion version{frame.identity, 1};
  const AO2MOSelection<double> all{frame, version, c, columns};
  constexpr std::array payload{.3, .1, -.2, .1, .8, .4, -.2, .4, .9};
  constexpr std::array<std::array<std::size_t, 2>, 2> pair{{{0, 1}, {1, 2}}};
  constexpr double kScale = .7;
  BudgetAllocator budget(molecule.GetAllocator(), context.MemoryLimit());
  const auto reference = [&](std::size_t p, std::size_t q, std::size_t r,
                             std::size_t s) {
    double value = 0.;
    for (auto i = 0UZ; i < 2; ++i) {
      for (auto j = 0UZ; j < 2; ++j) {
        for (auto k = 0UZ; k < 2; ++k) {
          for (auto l = 0UZ; l < 2; ++l) {
            value += c.At({i, p}) * c.At({j, q}) * c.At({k, r}) * c.At({l, s}) *
                     payload[3 * pair[i][j] + pair[k][l]];
          }
        }
      }
    }
    return kScale * value;
  };
  // Empty owners and non-contiguous occupied rows on different ranks.
  for (auto o : {1UZ, 2UZ}) {
    const AO2MOSelection<double> occupied{frame, version, c,
                                          std::span(selected).first(o)};
    std::array<double, 36> same_values{}, cross_values{};
    same_values.fill(-7.);
    cross_values.fill(3.);
    const NDArray<double, 4> same(same_values, {3, 3, o, o}),
        cross(cross_values, {3, o, 3, o});
    ASSERT_TRUE(TryMCSCFSpatialPackedCoulombInto(
        molecule, GtoBackend::kMd, kScale, all, all, occupied, same, cross,
        budget, context, payload, true));
    EXPECT_EQ(budget.Stats().live_bytes, 0UZ);
    for (auto p = 0UZ; p < columns.size(); ++p) {
      for (auto q = 0UZ; q < columns.size(); ++q) {
        for (auto i = 0UZ; i < o; ++i) {
          for (auto j = 0UZ; j < o; ++j) {
            EXPECT_NEAR(
                same.At({p, q, i, j}),
                reference(columns[p], columns[q], selected[i], selected[j]),
                1e-13);
            EXPECT_NEAR(
                cross.At({p, i, q, j}),
                reference(columns[p], selected[i], columns[q], selected[j]),
                1e-13);
          }
        }
      }
    }
  }
}

TEST(CASCI, References) {
  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_CASCI_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 512UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  CheckWMKDistributedHessian(context);
  CheckNonrelativisticReferences(context);
  if (context.Size() == 1) {
    CheckBinSimNitrogen(context);
  }
  CheckOpenShellLowestRoot(context);
  CheckScalarX2CReferences(context);
  CheckSpinorX2CReference(context);
  CheckPackedSpinorMixedFrame(context);
  CheckMCSCFCurrentStates(context);
  CheckMCSCFKramersDoublets(context);
  CheckMCSCFSameIrrepKramers(context);
  CheckMCSCFSameIrrepKramers<true>(context);
  CheckDiracSinglesFock(context);
  const auto molecule = Mole::Create()
                            .Atom("H", 0., 0., -.45)
                            .Atom("H", 0., 0., .45)
                            .Basis("sto-3g")
                            .Build();
  CheckPackedSpatialPairExchange(molecule, context);
  CheckMCSCFRootCrossing(molecule, context);
  context.Close();
  runtime.Shutdown();
}

TEST(MCSCF, MacroWorkspace) {
  using Plan = MCSCFMacroPlan<double>;
  constexpr auto scalar =
      MCSCFLevels<NoSymmetry, true>(States(Root(0, 0, 1)), 3);
  constexpr auto spinor = MCSCFLevels<NoSymmetry, false>(States(Root(0, 0)), 8);
  static_assert(Plan::Determinants(5, 3, scalar)[0] == 50);
  static_assert(Plan::Determinants(10, 8, spinor)[0] == 45);
  EXPECT_THROW((void)Plan::Determinants(5, 4, scalar), ArrayError);
  constexpr auto wmk =
      Plan::Prepare({8, 4, 2, 3, 3}, MCSCFAlgorithm::kWMK, true);
  static_assert(Plan::Prepare({8, 4, 2, 3, 3}, WMK{}, true).peak == wmk.peak);
  static_assert(wmk.Memory({50}).peak == wmk.peak + 100 * sizeof(double));
  static_assert(wmk.values.elements == 2 * 64 + 6 * 3 && wmk.indices == 8 + 3);
  static_assert(wmk.bytes == sizeof(double) * (2 * 64 + 6 * 3) +
                                 11 * sizeof(std::size_t) +
                                 3 * (sizeof(MCSCFSingles) + sizeof(int)));
  constexpr auto reduced = MCSCFMacroPlan<std::complex<double>>::Prepare(
      {8, 4, 2, 3, 7, 2}, MCSCFAlgorithm::kSuperCI, false);
  static_assert(reduced.qn.has_value() &&
                reduced.values.elements == 9 * 64 + 6 * 3 + 7);
  constexpr auto diis =
      Plan::Prepare({8, 4, 2, 3, 3}, MCSCFAlgorithm::kSuperCIPT, false);
  static_assert(!diis.model.elements && !diis.fock && !reduced.model.elements);
  static_assert(wmk.fock == 32 && !wmk.model.elements &&
                wmk.restart.elements > 0);
  static_assert(
      Plan::Prepare({8, 4, 3, 3, 3}, MCSCFAlgorithm::kWMK, false).fock == 0);
  static_assert(diis.diis.has_value() &&
                diis.values.elements == 5 * 64 + 6 * 3);
  static_assert(Plan::Prepare({1, 1, 1, 0, 0}, MCSCFAlgorithm::kSuperCI, false)
                    .values.elements == 2);
  for (auto method : {MCSCFAlgorithm::kSuperCI, MCSCFAlgorithm::kSuperCIPT,
                      MCSCFAlgorithm::kWMK}) {
    const auto bound = Plan::Prepare({8, 4, 2, 3, 3}, method, true, {}).peak;
    EXPECT_NO_THROW(Plan::Prepare({8, 4, 2, 3, 3}, method, true, {}, bound));
    EXPECT_THROW(Plan::Prepare({8, 4, 2, 3, 3}, method, true, {}, bound - 1),
                 ArrayError);
  }
  EXPECT_THROW(
      Plan::Prepare({kMaxAllocation, 1, 1, 0, 0}, MCSCFAlgorithm::kWMK, false),
      ArrayError);
}

TEST(MCSCF, PhysicalMemberWeights) {
  constexpr auto targets =
      States(0, 0, Root(1, 2)).Weights(std::array{5., 3., 2.});
  static_assert(targets.Targets() ==
                std::array{Root(0, 0), Root(0, 1), Root(1, 2)});
  static_assert(targets.MemberWeights({2, 2, 2}) == std::array{.25, .15, .1});
  constexpr auto equal = States(std::array{Root(1, 1), Root(0, 0)});
  static_assert(equal.MemberWeights({2, 1}) == std::array{1. / 3, 1. / 3});
  EXPECT_THROW((States(0, Root(0, 0))), ArrayError);
  EXPECT_THROW((States(-1)), ArrayError);
  EXPECT_THROW((Root(65536, 0)), ArrayError);
  EXPECT_THROW((equal.Weights(std::array{1.})), ArrayError);
  EXPECT_THROW((equal.Weights(std::array{0., 0.})), ArrayError);
  EXPECT_THROW((equal.Weights(std::array{1., -1.})), ArrayError);
  using D2h = DoublePointGroupTable<PointGroup::kD2h>;
  using KR = SymmetrySpec<D2h, NoSpinRestriction, RequireTimeReversal>;
  constexpr auto six =
      States(D2h::kBaseOrder, D2h::kBaseOrder, D2h::kBaseOrder);
  constexpr auto levels = MCSCFLevels<KR, false>(six, 7);
  static_assert(levels[0].multiplicity == 2 && levels[2].target.index == 2 &&
                levels[2].member_weight == 1. / 6);
  EXPECT_THROW((MCSCFLevels<KR, false>(States(0), 7)), ArrayError);
  EXPECT_THROW((MCSCFLevels<NoSymmetry, true>(States(0, Root(0, 0, 0), 1), 2)),
               ArrayError);
}

TEST(MCSCF, SpatialPointGroupClearsOnlyValidatedRoundoff) {
  using Group = PointGroupTable<PointGroup::kD2h>;
  const std::array<std::uint16_t, 2> labels{0, 4};
  std::array<double, 4> one{};
  std::array<double, 16> two{};
  const NDArray<double, 2> h(one, {2, 2});
  const NDArray<double, 4> g(two, {2, 2, 2, 2});
  h.At({0, 1}) = 1e-14;
  g.At({0, 1, 0, 0}) = -1e-14;
  g.At({0, 1, 0, 1}) = .25;
  CIProjectSpatialPointGroup<Group>(h, g, labels);
  EXPECT_EQ(h.At({0, 1}), 0.);
  EXPECT_EQ(g.At({0, 1, 0, 0}), 0.);
  EXPECT_EQ(g.At({0, 1, 0, 1}), .25);
  g.At({0, 1, 0, 0}) = 1e-4;
  EXPECT_THROW(CIProjectSpatialPointGroup<Group>(h, g, labels), ArrayError);
}

TEST(MCSCF, ScalarOrbitalChartsCommuteWithCartesianSignFlips) {
  constexpr auto n = 32UZ;
  constexpr auto spec = Mole::Create().Atom("Ne", 0, 0, 0).Basis("cc-pvqz");
  static_assert(spec.NumAOs(AoRepresentation::kSpherical) >= n);
  const auto mol = spec.Build();
  const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
  // Each eight-column partition has all monomial parities in x, y and z.
  std::array<std::size_t, n> columns{};
  std::iota(columns.begin(), columns.end(), 0UZ);
  std::array<double, n * n> base{}, output{};
  const NDArray<double, 2> identity(base, {n, n}), rotation(output, {n, n});
  for (auto p = 0UZ; p < n; ++p) {
    identity.At({p, p}) = 1.;
  }
  // Bit m indicates the physical Cartesian sign flip m, including identity.
  constexpr std::array operations{0x01U, 0x81U, 0x09U, 0x11U,
                                  0x99U, 0x0fU, 0x69U, 0xffU};
  for (auto group_id = 0UZ; group_id < operations.size(); ++group_id) {
    SCFVisitPointGroup(as<PointGroup>(group_id), [&]<PointGroup group>() {
      using Group = PointGroupTable<group>;
      const auto allowed = operations[group_id];
      const auto invariant = [&](std::size_t p, std::size_t q) {
        for (auto mask = 0UZ; mask < 8; ++mask) {
          if ((allowed & (1U << mask)) && std::popcount((p ^ q) & mask) % 2) {
            return false;
          }
        }
        return true;
      };
      const auto definition = SCFPointGroupPackDefinition(group, {});
      const SCFResult<double> reference(
          mol, 1, frame, {},
          [&](auto&, auto, auto, auto, auto words) {
            words[std::to_underlying(SCFPointGroupWord::kRank)] = n;
            auto labels = words.subspan(SCFPointGroupStorage::kHeaderWords);
            for (auto p = 0UZ; p < n; ++p) {
              labels[p] = 0;
              for (auto g = 0UZ; g < Group::kRank; ++g) {
                labels[p] |=
                    std::uint64_t(std::popcount(p & Group::kGeneratorMasks[g]) %
                                  2)
                    << g;
              }
            }
            SCFReport report{};
            report.rank = n;
            report.point_group = {.active = true,
                                  .group = group,
                                  .convention = Group::kConvention};
            return report;
          },
          definition);
      const auto span = std::span(columns);
      WithMCSCFOrbitalChart<SymmetrySpec<Group>>(
          reference, {span.subspan(16, 8), span.subspan(8, 8), span.first(8)},
          mol.GetAllocator(), mol.MaxMemoryBytes(),
          [&](const auto& chart, auto) {
            ASSERT_EQ(chart.Coordinates(), 192UZ / std::popcount(allowed));
            std::array<bool, n * n> seen{};
            for (const auto& [i, j] : chart.Pairs()) {
              const auto [p, q] = std::minmax(i, j);
              ASSERT_LT(q, n);
              EXPECT_GE(p, 8UZ);
              EXPECT_NE(p / 8, q / 8);
              EXPECT_TRUE(invariant(p, q));
              EXPECT_FALSE(std::exchange(seen[p * n + q], true));
            }
            std::array<double, 192> angles;
            angles.fill(.041);
            const auto count = chart.Coordinates();
            chart.RotateInto(identity.AsConst(),
                             NDArray<const double, 1>(
                                 std::span(angles).first(count), {count}),
                             rotation);
            for (auto p = 0UZ; p < n; ++p) {
              for (auto q = 0UZ; q < n; ++q) {
                if (p < 8 || q < 8 || !invariant(p, q)) {
                  EXPECT_EQ(rotation.At({p, q}), double(p == q));
                }
              }
            }
          });
    });
  }
}

TEST(MCSCF, RealActiveERIKeepsChemistsSymmetry) {
  std::array<double, 16> values{};
  const NDArray<double, 4> g(values, {2, 2, 2, 2});
  g.At({1, 1, 0, 1}) = -0.001;
  g.At({1, 1, 1, 0}) = -0.001 - 1.6e-14;
  g.At({0, 1, 1, 1}) = -0.001;
  g.At({1, 0, 1, 1}) = -0.001;
  EXPECT_FALSE(
      CIHamiltonianView<double>::Equal(g.At({1, 1, 0, 1}), g.At({1, 1, 1, 0})));
  MCSCFProjectRealERI(g);
  EXPECT_NEAR(g.At({1, 1, 0, 1}), -0.001 - 4e-15, 1e-18);
  EXPECT_EQ(g.At({1, 1, 0, 1}), g.At({1, 1, 1, 0}));
  EXPECT_EQ(g.At({1, 1, 0, 1}), g.At({0, 1, 1, 1}));
  EXPECT_EQ(g.At({1, 1, 0, 1}), g.At({1, 0, 1, 1}));
  g.At({1, 0, 1, 1}) += 1e-16;
  const auto within_tolerance = values;
  MCSCFProjectRealERI(g);
  EXPECT_EQ(values, within_tolerance);
  g.At({0, 1, 0, 1}) = g.At({1, 0, 1, 0}) = .25;
  MCSCFProjectRealERI(g, true);
  EXPECT_EQ(g.At({1, 0, 1, 1}), g.At({0, 1, 1, 1}));
  EXPECT_EQ(g.At({0, 1, 0, 1}), .25);
  EXPECT_EQ(g.At({1, 0, 0, 1}), 0.);
  g.At({1, 0, 1, 1}) += 1e-8;
  EXPECT_THROW(MCSCFProjectRealERI(g), ArrayError);
}

TEST(MCSCF, SpinorActiveERIProjectsValidatedRoundoff) {
  using T = std::complex<double>;
  std::array<T, 16> values{};
  const NDArray<T, 4> g(values, {2, 2, 2, 2});
  const T v{.1, -.2};
  g.At({0, 0, 0, 1}) = v;
  g.At({0, 1, 0, 0}) = v + T{0., 2e-13};
  g.At({0, 0, 1, 0}) = g.At({1, 0, 0, 0}) = std::conj(v);
  g.At({1, 1, 1, 1}) = T{.3, 1e-13};
  MCSCFProjectSpinorERI(g);
  const auto q = g.At({0, 0, 0, 1});
  EXPECT_LT(std::abs(q - (v + T{0., 5e-14})), 1e-16);
  EXPECT_EQ(g.At({0, 1, 0, 0}), q);
  EXPECT_EQ(g.At({0, 0, 1, 0}), std::conj(q));
  EXPECT_EQ(g.At({1, 0, 0, 0}), std::conj(q));
  EXPECT_EQ(g.At({1, 1, 1, 1}), T{.3});
  g.At({1, 0, 0, 0}) += 1e-8;
  EXPECT_THROW(MCSCFProjectSpinorERI(g), ArrayError);
}

TEST(MCSCF, SinglesPullbackUsesRealKramersTangent) {
  using T = std::complex<double>;
  const auto scale = std::sqrt(.5);
  const std::array links{MCSCFSinglesLink{0, scale, scale},
                         MCSCFSinglesLink{0, scale, -scale}};
  const std::array gradient{T(.1, .2), T(.3, -.5)};
  const std::array metric{T{1}, T{}, T{}, T{1}};
  const std::array block{T{2}, T(.5, .25), T(.5, -.25), T{3}};
  std::array<T, 1> g{}, x{};
  MCSCFPullSinglesGradientInto(links, gradient, g);
  EXPECT_NEAR(g[0].real(), .4 * scale, 1e-15);
  EXPECT_NEAR(g[0].imag(), .7 * scale, 1e-15);
  MCSCFReducedSuperCIStepInto<true>(NDArray<const T, 2>(metric, {2, 2}),
                                    NDArray<const T, 2>(block, {2, 2}), links,
                                    false, g, x, SystemAllocator(), 65536, 1.);
  EXPECT_NEAR(3 * x[0].real() + .25 * x[0].imag(), -g[0].real(), 2e-14);
  EXPECT_NEAR(.25 * x[0].real() + 2 * x[0].imag(), -g[0].imag(), 2e-14);
  MCSCFReducedSuperCIStepInto<true>(NDArray<const T, 2>(metric, {2, 2}),
                                    NDArray<const T, 2>(block, {2, 2}), links,
                                    true, g, x, SystemAllocator(), 65536, 1.);
  EXPECT_NEAR(x[0].real(), -g[0].real() / 3., 2e-14);
  EXPECT_EQ(x[0].imag(), 0.);
}

TEST(MCSCF, SuperCIMetricNullSpace) {
  const std::array s{2., 0., 0., 1e-12};
  const std::array b{3., 0., 0., 100.};
  const std::array g{.1, 1e-6};
  std::array<double, 2> result{};
  constexpr auto bytes = MCSCFSuperCIWorkspace<double>(2).Bytes();
  BudgetAllocator budget(SystemAllocator(), bytes);
  const auto solve = [&](auto limit) {
    return MCSCFSuperCIStepInto(
        NDArray<const double, 2>(s, {2, 2}),
        NDArray<const double, 2>(b, {2, 2}), NDArray<const double, 1>(g, {2}),
        NDArray<double, 1>(result, {2}), budget.GetAllocator(), limit, 0.2);
  };
  result[0] = -.25;
  EXPECT_THROW(solve(bytes - 1), ArrayError);
  EXPECT_EQ(result[0], -.25);
  EXPECT_EQ(budget.Stats().allocations, 0UZ);
  const auto report = solve(bytes);
  EXPECT_EQ(budget.Stats().allocations, 1UZ);
  EXPECT_EQ(budget.Stats().peak_bytes, bytes);
  const double root = (.0 + 1.5 - std::sqrt(2.25 + .02)) / 2.;
  EXPECT_EQ(report.metric_rank, 1UZ);
  EXPECT_NEAR(report.model_energy_change, root, 1e-15);
  EXPECT_NEAR(result[0], root / .1, 1e-14);
  EXPECT_EQ(result[1], 0.);
}

TEST(MCSCF, SuperCIPTDyallBlocksMatchComplexDeterminants) {
  using T = std::complex<double>;
  using Word = CIDeterminantSpace::Word;
  constexpr auto n = 4UZ, a = 2UZ, d = 6UZ;
  constexpr std::array<std::size_t, a> active{1, 2};
  constexpr std::array all{0UZ, 1UZ, 2UZ, 3UZ};
  const std::array<T, 4> h{{.2, T(0., .3), T(0., -.3), .2}};
  const NDArray<const T, 2> active_h(h, {a, a});
  std::array<T, 16> active_eri{};
  const NDArray<T, 4> g(active_eri, {a, a, a, a});
  g.At({0, 0, 1, 1}) = g.At({1, 1, 0, 0}) = .75;
  const std::array<double, 2> weights{.7, .3};
  const std::array<double, 2> e{-.1, .5};
  const auto z = std::sqrt(.5);
  const std::array roots{std::array{T(z), T(0., z)},
                         std::array{T(z), T(0., -z)}};
  std::array<T, 4> density{};
  std::array<T, 16> gamma{};
  const NDArray<T, 2> rho(density, {a, a});
  for (auto i = 0UZ; i < a; ++i) {
    for (auto p = 0UZ; p < a; ++p) {
      for (auto q = 0UZ; q < a; ++q) {
        rho.At({p, q}) += weights[i] * roots[i][p] * std::conj(roots[i][q]);
      }
    }
  }
  std::array<T, n * n> f_values{}, h_values{};
  const NDArray<T, 2> f(f_values, {n, n}), dyall_h(h_values, {n, n});
  f.At({0, 0}) = dyall_h.At({0, 0}) = -2.;
  f.At({3, 3}) = dyall_h.At({3, 3}) = 2.;
  for (auto p = 0UZ; p < a; ++p) {
    for (auto q = 0UZ; q < a; ++q) {
      T value = dyall_h.At({p + 1, q + 1}) = active_h.At({p, q});
      for (auto v = 0UZ; v < a; ++v) {
        for (auto w = 0UZ; w < a; ++w) {
          value += rho.At({w, v}) * (g.At({p, q, v, w}) - g.At({p, w, v, q}));
        }
      }
      f.At({p + 1, q + 1}) = value;
    }
  }
  std::array<T, n * n * n * n> g_values{};
  const NDArray<T, 4> dyall_g(g_values, {n, n, n, n});
  dyall_g.At({1, 1, 2, 2}) = dyall_g.At({2, 2, 1, 1}) = .75;
  const AOFrame frame{{}, AoRepresentation::kSpinor, n};
  const AO2MODataVersion version{{}, 1};
  CIDeterminantOperator<T> op({{frame, version, version, all},
                               dyall_h.AsConst(),
                               dyall_g.AsConst(),
                               2,
                               0.,
                               CIOrbitalLayout::kSpinOrbital},
                              SystemAllocator(), 65536);
  constexpr std::array orbitals{MCSCFOrbital::kInactive, MCSCFOrbital::kActive,
                                MCSCFOrbital::kActive, MCSCFOrbital::kExternal};
  constexpr std::array singles{MCSCFSingles{3, 0}, MCSCFSingles{1, 0},
                               MCSCFSingles{2, 0}, MCSCFSingles{3, 1},
                               MCSCFSingles{3, 2}};
  constexpr auto m = singles.size();
  std::array<T, m * m> metric_values{}, block_values{}, expected{}, gram{};
  std::array<T, 2 * a * a> work{};
  const NDArray<T, 2> metric(metric_values, {m, m}),
      block(block_values, {m, m});
  MCSCFSuperCIBlocksInto<false, true>(
      f.AsConst(), rho.AsConst(), NDArray<const T, 4>(gamma, {a, a, a, a}),
      active, orbitals, singles, metric, block, work, active_h, g.AsConst());
  for (auto i = 0UZ; i < roots.size(); ++i) {
    std::array<std::array<T, d>, m> state{};
    for (auto k = 0UZ; k < m; ++k) {
      const auto [p, q] = singles[k];
      for (auto l = 0UZ; l < a; ++l) {
        Word bits = 1 | (Word{1} << active[l]);
        const Word annihilate = Word{1} << q, create = Word{1} << p;
        if ((bits & annihilate) && !(bits & create)) {
          auto parity = std::popcount(bits & (annihilate - 1));
          bits ^= annihilate;
          parity += std::popcount(bits & (create - 1));
          bits |= create;
          state[k][op.Space().Rank(std::span(&bits, 1))] +=
              parity % 2 ? -roots[i][l] : roots[i][l];
        }
      }
    }
    for (auto q = 0UZ; q < m; ++q) {
      std::array<T, d> image{};
      op({state[q], {d}}, {image, {d}});
      for (auto p = 0UZ; p < m; ++p) {
        for (auto k = 0UZ; k < d; ++k) {
          gram[p * m + q] += weights[i] * std::conj(state[p][k]) * state[q][k];
          expected[p * m + q] += weights[i] * std::conj(state[p][k]) *
                                 (image[k] - (e[i] - 2.) * state[q][k]);
        }
      }
    }
  }
  for (auto i = 0UZ; i < expected.size(); ++i) {
    EXPECT_NEAR(std::abs(metric_values[i] - gram[i]), 0., 1e-13);
    EXPECT_NEAR(std::abs(block_values[i] - expected[i]), 0., 1e-13);
  }
}

TEST(MCSCF, WMKFullValenceCarbonDimerFindsLowestSinglet) {
  Runtime runtime;
  ExecutionContext context(runtime);
  constexpr auto spec = Mole::Create()
                            .Atom("C", 0, 0, -.62125)
                            .Atom("C", 0, 0, .62125)
                            .Angstrom()
                            .Basis("cc-pvdz")
                            .MaxMemory(1800)
                            .Prepare();
  const auto mol = spec.Build();
  auto hf = RHF(mol);
  const auto ref = hf.Run(context);
  ASSERT_TRUE(ref.Report().converged);
  const auto active =
      AVAS(hf, ref, {"C 2s", "C 2p"}, {.threshold = .3, .ncore = 2});
  ASSERT_EQ(active.Selection().active_electrons, 8U);
  ASSERT_EQ(active.Selection().active_orbitals, 8U);
  CASSCF mc(hf, active);
  MCSCFOptions options;
  options.progress = [](std::size_t macro, double energy, double, double) {
    if (!macro) {
      // Full determinant diagonalization in the initial AVAS frame. The
      // lowest diagonal CSF belongs to a different invariant subspace.
      EXPECT_NEAR(energy, -75.615472839182, 1e-9);
    }
  };
  const auto& result = mc.Run(context, WMK{}, options);
  ASSERT_TRUE(result.Converged());
  EXPECT_NEAR(result.energy, -75.623144271177, 1e-9);
  EXPECT_LE(result.roots[0].residual, 1e-10);
}

TEST(MCSCF, WMKRitzKeepsAcceptedSeedUnderRejectionAndMemoryPressure) {
  Runtime runtime;
  ExecutionContext context(runtime);
  constexpr std::array first{1., 2., 3., 4.}, second{5., 6., 7., 8.};
  constexpr auto bytes = sizeof(first);
  BudgetAllocator budget(SystemAllocator(), 2 * bytes);
  MCSCFModelRitz<double> bank;
  const NDArray<const double, 2> a(first, {2UZ, 2UZ}), b(second, {2UZ, 2UZ});
  const auto resource = budget.GetAllocator();
  const auto verify = [&](const auto& expected) {
    const auto guess = bank.Guess(3, 2, 2);
    ASSERT_TRUE(guess);
    EXPECT_TRUE(std::ranges::equal(guess->Storage(), expected));
    EXPECT_FALSE(bank.Guess(4, 2, 2));
    EXPECT_FALSE(bank.Guess(3, 1, 4));
  };
  bank.Stage(a, 3, resource, bytes - 1, context);
  bank.Finish(true);
  EXPECT_FALSE(bank.Ready());
  EXPECT_FALSE(bank.HasStorage());
  bank.Stage(a, 3, resource, bytes, context);
  bank.Finish(true);
  {
    auto reservation = budget.ReserveBytes(bytes);
    ASSERT_TRUE(reservation);
    bank.Stage(b, 3, resource, bytes, context);
    bank.Finish(true);
    verify(first);
  }
  bank.Stage(b, 3, resource, bytes, context);
  bank.Finish(false);
  verify(first);
  bank.Stage(b, 3, resource, 0, context);
  bank.Finish(true);
  verify(second);
  MCSCFCSFExpansion expansion;
  expansion.count = 2;
  constexpr auto limit = 2UZ * 64 * sizeof(MCSCFCSFExpansion::Term);
  expansion.Prepare(resource, limit, context);
  EXPECT_EQ(expansion.terms.Size(), 0U);
  bank = {};
  expansion.Prepare(resource, limit - 1, context);
  EXPECT_EQ(expansion.terms.Size(), 0U);
  expansion.Prepare(resource, limit, context);
  EXPECT_EQ(expansion.terms.Size(), 2U);
  EXPECT_FALSE(expansion.ready);
}

TEST(MCSCF, SmallSpinorCIChecksDenseRootsAndWorkspace) {
  using T = std::complex<double>;
  constexpr auto n = 8UZ;
  constexpr std::array columns{0UZ, 1UZ, 2UZ, 3UZ, 4UZ, 5UZ, 6UZ, 7UZ};
  constexpr T coupling(.13, .17);
  constexpr double core = .25;
  Runtime runtime;
  ExecutionContext context(runtime);
  auto local = context.Local(context.Policy());
  constexpr auto spec = Mole::Create().Atom("He", 0, 0, 0).Basis("cc-pvdz");
  static_assert(spec.NumAOs(AoRepresentation::kSpinor) >= n);
  const auto mol = spec.Build();
  std::array<T, n * n> one{};
  std::array<T, n * n * n * n> two{};
  const NDArray<T, 2> h(one, {n, n});
  h.At({0, 0}) = -1.4;
  h.At({1, 1}) = -.9;
  h.At({0, 1}) = coupling;
  h.At({1, 0}) = std::conj(coupling);
  h.At({2, 2}) = -.7;
  h.At({3, 3}) = -.4;
  for (auto i = 4UZ; i < n; ++i) {
    h.At({i, i}) = .3 * as<double>(i);
  }
  const AO2MODataVersion version{BasisDigest{1}, 1};
  const auto molecule = mol.View();
  CIHamiltonianView<T> input{{MakeAOFrame(molecule, AoRepresentation::kSpinor),
                              version,
                              version,
                              columns,
                              0,
                              {},
                              CIProjection::kNativeSpinor,
                              molecule.state_hash},
                             h.AsConst(),
                             NDArray<const T, 4>(two, {n, n, n, n}),
                             2,
                             core,
                             CIOrbitalLayout::kSpinOrbital};
  CILocalBackend resources{mol, local.MemoryLimit()};
  const auto solver =
      Method<decltype(input), SpinorFCI>::Bind(input, resources);
  const std::array widths{4UZ, 4UZ};
  const double lower = -1.15 - std::hypot(.25, std::abs(coupling));
  const std::array expected{core - 2.3, core + lower - .7, core + lower - .4};
  auto calls = 0UZ;
  auto consume = [&](auto& prepared, auto vectors, auto values, auto reports,
                     std::size_t) {
    ++calls;
    ASSERT_EQ(values.size(), expected.size());
    ASSERT_EQ(reports.size(), expected.size());
    const auto& space = prepared.DistributedSpace();
    for (auto i = 0UZ; i < expected.size(); ++i) {
      EXPECT_NEAR(values[i], expected[i], 1e-12);
      EXPECT_TRUE(reports[i].verified);
      EXPECT_LE(reports[i].residual, reports[i].threshold);
      EXPECT_NEAR(space.Norm(space.Column(vectors, i)), 1., 1e-12);
    }
  };
  {
    auto op =
        solver.PrepareSTP(widths, {.cached_link_bytes = 1UZ << 20}, &local);
    EXPECT_FALSE(TryMCSCFDenseSpinorRoots(
        op, 1, 2, CILocalBackend{mol, op.Bytes()}, local, consume));
    EXPECT_EQ(calls, 0UZ);
    EXPECT_TRUE(TryMCSCFDenseSpinorRoots(op, 1, 2, resources, local, consume));
    EXPECT_EQ(calls, 1UZ);
  }
  {
    using Group = DoublePointGroupTable<PointGroup::kC1>;
    std::array<std::uint16_t, n> labels{};
    labels.fill(Group::kBaseOrder);
    const CISTPSectorSelection sector{labels, Group::kIdentity, {}};
    const auto grouped =
        Method<decltype(input), SpinorFCI, SymmetrySpec<Group>>::Bind(
            input, resources);
    const std::array full_width{n};
    const auto prepare = [&](CISTPOptions options) {
      return grouped.PrepareSTP(full_width, sector, options, &local);
    };
    EXPECT_TRUE((WithMCSCFPreparedSTP<false, true>(
        prepare, {}, 1, 2, resources, local, consume, nullptr,
        static_cast<const MCSCFModelRitz<T>*>(nullptr), true)));
    EXPECT_EQ(calls, 2UZ);
    auto op = prepare({});
    EXPECT_FALSE(TryMCSCFDenseSpinorRoots<true>(
        op, 1, 2, CILocalBackend{mol, op.Bytes()}, local, consume, &input));
    EXPECT_EQ(calls, 2UZ);
    EXPECT_TRUE((WithMCSCFPreparedSTP<true, true>(
        prepare, {}, 1, 2, resources, local, consume, nullptr,
        static_cast<const MCSCFModelRitz<T>*>(nullptr), true, &input)));
    EXPECT_EQ(calls, 3UZ);
  }
  // Four electrons in eight spinors give 70 determinants, above the
  // dense cutoff. Orbitals 3 and 4 contribute their lower eigenvalue.
  auto shifted = one;
  shifted[3 * n + 4] = coupling;
  shifted[4 * n + 3] = std::conj(coupling);
  const auto be = Mole::Create().Atom("Be", 0, 0, 0).Basis("sto-3g").Build();
  auto dirac = input;
  dirac.one_body = NDArray<const T, 2>(shifted, {n, n});
  dirac.electrons = 4;
  dirac.identity.frame =
      MakeAOFrame(be.View(), AoRepresentation::kSpinor, AOFrameLayout::kRkb,
                  DiracOptions{}.SmallScale());
  dirac.identity.molecule_state = be.View().state_hash;
  dirac.identity.projection = CIProjection::kDiracNoPair;
  ++dirac.identity.hamiltonian.revision;
  EXPECT_TRUE(WithMCSCFSpinorSTP(
      dirac, 1, CILocalBackend{be, local.MemoryLimit()}, local,
      [&](auto& prepared, auto, auto values, auto reports, std::size_t) {
        EXPECT_GT(prepared.CachedLinkBytes(), 0UZ);
        EXPECT_TRUE(reports.front().verified);
        EXPECT_NEAR(values.front(),
                    core - 3. + .4 - std::hypot(.8, std::abs(coupling)), 1e-11);
      },
      0));
  local.Close();
}

TEST(MCSCF, FixedCIRestartUsesGradientSubspace) {
  constexpr auto n = 64UZ;
  std::array<double, n> storage{};
  const NDArray<double, 1> step(storage, {n});
  const NDArraySpace<double> space(n);
  Runtime runtime;
  ExecutionContext context(runtime);
  const auto evaluate = [](auto x,
                           auto gradient) -> std::optional<MCSCFWMKPoint> {
    auto value = 0.;
    for (auto i = 0UZ; i < n; ++i) {
      const auto delta = x.At({i}) - 1e-6;
      gradient.At({i}) = delta;
      value += .5 * delta * delta;
    }
    return MCSCFWMKPoint{value, 0.};
  };
  const auto hessian = [](auto x, auto image) { CopyInto(x, image); };
  const auto report = MCSCFWMKMicroInto<true>(
      space, evaluate, hessian, [](bool) {}, step, .01, 1e-12, 2,
      SystemAllocator(), kMaxAllocation, context, true);
  EXPECT_EQ(report.microsteps, 1UZ);
  EXPECT_EQ(report.solves, 2UZ);
  EXPECT_LE(report.actions, 2UZ);
  for (auto value : storage) {
    EXPECT_NEAR(value, 1e-6, 1e-12);
  }
}

TEST(MCSCF, WMKRoundoffRequiresGradientImprovement) {
  std::array<double, 1> storage{};
  const NDArray<double, 1> step(storage, {1});
  const NDArraySpace<double> space(1);
  Runtime runtime;
  ExecutionContext context(runtime);
  const auto fit = [&](double noise, bool improving) {
    const auto evaluate = [&](auto x, auto gradient) {
      const auto value = x.At({0});
      gradient.At({0}) = (improving ? value : 0.) - 1e-7;
      return std::optional(
          MCSCFWMKPoint{-100. + (value != 0. ? 4e-13 : 0.), 0.});
    };
    const auto hessian = [](auto x, auto image) { CopyInto(x, image); };
    return MCSCFWMKMicroInto<true>(
        space, evaluate, hessian, [](bool) {}, step, .01, 1e-12, 2,
        SystemAllocator(), kMaxAllocation, context, false, true,
        std::numeric_limits<double>::infinity(), nullptr, {}, false, noise);
  };
  EXPECT_EQ(fit(0., true).microsteps, 0UZ);
  EXPECT_EQ(fit(1e-12, false).microsteps, 0UZ);
  EXPECT_EQ(fit(1e-12, true).microsteps, 1UZ);
  EXPECT_NEAR(storage[0], 1e-7, 1e-9);
}

TEST(MCSCF, WMKRejectedCurvatureReusesProjectedHessian) {
  std::array<double, 2> x{};
  const NDArraySpace<double> space(2);
  Runtime runtime;
  ExecutionContext context(runtime);
  const auto evaluate = [](auto v, auto gradient) {
    // The negative-curvature axis has a small linear term and a steep
    // quartic wall. Simply scaling the first AH vector misses the minimum.
    const auto a = v.At({0}), b = v.At({1});
    gradient.At({0}) = 1e-5 - a + 4800 * a * a * a;
    gradient.At({1}) = .1 + 4 * b;
    return std::optional(MCSCFWMKPoint{
        1e-5 * a - .5 * a * a + 1200 * a * a * a * a + .1 * b + 2 * b * b, 0.});
  };
  const auto hessian = [](auto v, auto image) {
    image.At({0}) = -v.At({0});
    image.At({1}) = 4 * v.At({1});
  };
  const auto fit = MCSCFWMKMicroInto<true>(
      space, evaluate, hessian, [](bool) {}, NDArray<double, 1>(x, {2}), 1.2,
      1e-12, 1, SystemAllocator(), kMaxAllocation, context, false, true);
  EXPECT_EQ(fit.microsteps, 1UZ);
  EXPECT_GT(fit.solves, 2UZ);
  EXPECT_EQ(fit.actions, 2UZ);
  EXPECT_LT(x[1], -.01);
  EXPECT_GT(fit.reduction, 1e-4);
}

TEST(MCSCF, WMKRefreshesLastCurvaturePair) {
  constexpr auto n = 8UZ;
  const NDArraySpace<double> space(n);
  Runtime runtime;
  ExecutionContext context(runtime);
  const auto fit = [&](bool refresh_last, bool rebuild = false,
                       bool near = false) {
    const auto scale = near ? .001 : 1.;
    const auto evaluate = [scale](auto x, auto gradient) {
      double energy = 0.;
      for (auto i = 0UZ; i < n; ++i) {
        const auto weight = as<double>(i + 1);
        const auto delta = x.At({i}) - scale * .06 * weight;
        gradient.At({i}) = weight * delta;
        energy += .5 * weight * delta * delta;
      }
      return std::optional(MCSCFWMKPoint{energy, 0.});
    };
    const auto hessian = [](auto x, auto image) { CopyInto(x, image, 10.); };
    std::array<double, n> values{};
    auto refreshes = 0UZ;
    const auto refresh = [&](auto, double) {
      refreshes += rebuild;
      return rebuild;
    };
    const auto report = MCSCFWMKMicroInto<true>(
        space, evaluate, hessian, [](bool) {}, NDArray<double, 1>(values, {n}),
        1.4, 1e-15, 12, SystemAllocator(), kMaxAllocation, context, false, true,
        std::numeric_limits<double>::infinity(), refresh, {}, false, 0.,
        nullptr, EighDriver::kQr, refresh_last, false, kMCSCFWMKSubspace, .8,
        near);
    EXPECT_GT(report.reduction, scale * scale);
    EXPECT_EQ(refreshes, rebuild ? 1UZ : 0UZ);
    EXPECT_EQ(report.actions, rebuild ? 2 * n : n);
    return report.updates;
  };
  EXPECT_EQ(fit(false), 6UZ);
  EXPECT_GT(fit(true), 6UZ);
  EXPECT_GT(fit(false, true), 0UZ);
  EXPECT_GT(fit(false, false, true), 6UZ);
}

TEST(MCSCF, WMKCompleteFitRetainsQRUnderMemoryPressure) {
  constexpr auto n = 32UZ;
  constexpr NDArraySpace<double> space(n);
  constexpr auto minimum =
      MCSCFWMKMicroPlan<NDArraySpace<double>>::Prepare(space, 1, false, true);
  static_assert(minimum.images == n * n && minimum.vectors == 7 * n &&
                !minimum.diagonal);
  const auto qr = CoiterativeAHWorkspace(space, n);
  const auto divide = CoiterativeAHWorkspace(space, n, kMaxAllocation, true,
                                             EighDriver::kDivideConquer);
  ASSERT_GT(divide.Bytes(), qr.Bytes());
  constexpr auto auxiliary = (7 * n + n * n) * sizeof(double);
  Runtime runtime;
  ExecutionContext context(runtime);
  const auto evaluate = [](auto x, auto g) -> std::optional<MCSCFWMKPoint> {
    double energy = 0.;
    for (auto i = 0UZ; i < n; ++i) {
      const auto delta = x.At({i}) - .001 * as<double>(i + 1);
      g.At({i}) = delta;
      energy += .5 * delta * delta;
    }
    return MCSCFWMKPoint{energy, 0.};
  };
  const auto hessian = [](auto x, auto image) { CopyInto(x, image); };
  const auto fit = [&](EighDriver driver, std::size_t limit) {
    std::array<double, n> result{};
    const auto report = MCSCFWMKMicroInto<true>(
        space, evaluate, hessian, [](bool) {}, NDArray<double, 1>(result, {n}),
        1., 1e-12, 1, SystemAllocator(), limit, context, false, true,
        std::numeric_limits<double>::infinity(), nullptr, {}, false, 0.,
        nullptr, driver);
    EXPECT_EQ(report.microsteps, 1UZ);
    EXPECT_GT(report.reduction, 0.);
    return result;
  };
  const auto expected = fit(EighDriver::kQr, auxiliary + qr.Bytes());
  EXPECT_THROW((void)fit(EighDriver::kQr, minimum.Bytes() - 1), ArrayError);
  const auto small = fit(EighDriver::kQr, minimum.Bytes());
  for (auto i = 0UZ; i < n; ++i) {
    EXPECT_NEAR(small[i], expected[i], 5e-15);
  }
  EXPECT_EQ(fit(EighDriver::kDivideConquer, auxiliary + qr.Bytes()), expected);
  const auto full = fit(EighDriver::kDivideConquer, auxiliary + divide.Bytes());
  for (auto i = 0UZ; i < n; ++i) {
    EXPECT_NEAR(full[i], expected[i], 5e-15);
  }
}

template <LapackScalar T, bool real_coulomb = false>
static void CheckWMKMixedRows() {
  constexpr auto n = 4UZ, o = 2UZ;
  constexpr std::array occupied{2UZ, 0UZ};
  constexpr std::array index{1UZ, o, 0UZ, o};
  constexpr std::array offsets{0UZ, 3UZ, 5UZ};
  constexpr std::array rows{0UZ, 1UZ, 2UZ, 2UZ, 3UZ};
  std::array<T, n * n * o * o> same{}, cross{}, opposite{};
  std::array<T, n * n> delta{};
  const auto value = [](double phase) -> T {
    if constexpr (std::same_as<T, double>) {
      return std::sin(phase);
    } else {
      return {std::sin(phase), std::cos(phase)};
    }
  };
  for (auto i = 0UZ; i < same.size(); ++i) {
    same[i] = value(as<double>(i + 1));
    cross[i] = value(.31 * as<double>(i + 1));
    opposite[i] = value(.27 * as<double>(i + 1));
  }
  for (auto i = 0UZ; i < delta.size(); ++i) {
    delta[i] = value(.17 * as<double>(i + 1));
  }
  const auto eri = [&](const std::array<std::size_t, 4>& p) {
    const auto pair = [](auto i, auto j) {
      return (std::min(i, j) + 1) * (std::max(i, j) + 2);
    };
    return value(.13 * double(pair(p[0], p[1]) * pair(p[2], p[3])));
  };
  if constexpr (real_coulomb) {
    for (auto p = 0UZ; p < n; ++p) {
      for (auto q = 0UZ; q < n; ++q) {
        for (auto r = 0UZ; r < o; ++r) {
          for (auto s = 0UZ; s < o; ++s) {
            same[((p * n + q) * o + r) * o + s] =
                eri({p, q, occupied[r], occupied[s]});
            cross[((p * o + r) * n + q) * o + s] =
                eri({p, occupied[r], q, occupied[s]});
          }
        }
      }
    }
  }
  const MCSCFWMKIntegrals<T> panels{{},
                                    {same, {n, n, o, o}},
                                    {cross, {n, o, n, o}},
                                    {opposite, {n, o, o, n}},
                                    index,
                                    o,
                                    {},
                                    real_coulomb};
  const MCSCFWMKShift<T> shift{{delta, {n, n}}, occupied, offsets, rows};
  std::array<T, n * o * o * o> actual{}, expected{};
  const NDArray<T, 4> output(actual, {o, n, o, o});
  constexpr std::array<std::size_t, o + 1> empty{};
  const auto check = [&]<MCSCFWMKTransform mode>() {
    for (const auto& trial :
         {shift, MCSCFWMKShift<T>{shift.delta, occupied, empty, {}}}) {
      MCSCFWMKPolynomialInto<mode>(
          panels, trial,
          [&](auto p) {
            if constexpr (real_coulomb) {
              return eri(p);
            } else {
              return panels.ERI(p);
            }
          },
          NDArray<T, 4>(expected, {o, n, o, o}));
      MCSCFWMKMixedERIInto<mode>(panels, trial, output);
      if constexpr (real_coulomb) {
        for (auto i = 0UZ; i < actual.size(); ++i) {
          EXPECT_NEAR(actual[i], expected[i], 1e-14);
        }
      } else {
        EXPECT_EQ(actual, expected);
      }
    }
  };
  check.template operator()<MCSCFWMKTransform::kGradient>();
  check.template operator()<MCSCFWMKTransform::kHessian>();
  if constexpr (real_coulomb) {
    std::array<T, o * o> compact_one{};
    auto compact = panels;
    compact.one = NDArray<const T, 2>(compact_one, {o, o});
    compact.electronic_index = index;
    const auto strided =
        NDArray<T, 4>(expected, {o, n, o, o}).TransposeView({0, 1, 3, 2});
    const auto read = [&](auto p) { return eri(p); };
    std::ranges::fill(actual, 1.);
    MCSCFWMKPolynomialInto<MCSCFWMKTransform::kHessian>(compact, shift, read,
                                                        output);
    MCSCFWMKPolynomialInto<MCSCFWMKTransform::kHessian>(compact, shift, read,
                                                        strided);
    for (auto i = 0UZ; i < actual.size(); ++i) {
      EXPECT_EQ(actual[i], strided.Read(strided.LinearOffset(i)));
    }
    constexpr std::array occupations{2., 0., 1., 0.};
    std::array<T, n * n> one{};
    auto frame = panels;
    frame.one = NDArray<const T, 2>(one, {n, n});
    const auto allocator = SystemAllocator();
    const SCFOrbitalChart chart({occupations, {1, n}}, allocator);
    using Model = MCSCFWMKModel<true, T, SCFOrbitalChart>;
    const auto bytes = Model::Workspace(chart, n, o, n).Bytes();
    BudgetAllocator tight(allocator, bytes - 1);
    EXPECT_THROW((void)Model(chart, frame, occupied, tight.GetAllocator()),
                 ArrayError);
    EXPECT_EQ(tight.Stats().allocations, 0UZ);
    BudgetAllocator exact(allocator, bytes);
    Model model(chart, frame, occupied, exact.GetAllocator());
    EXPECT_EQ(exact.Stats().live_bytes, bytes);
    std::array<T, n*(n - 1) / 2> point{};
    const auto size = chart.Coordinates();
    for (auto i = 0UZ; i < size; ++i) {
      point[i] = std::sin(.4 * as<double>(i + 1)) / 10;
    }
    const NDArray<const T, 1> x(std::span(point).first(size), {size});
    std::array<T, o * o> h{};
    std::array<T, o * o * o * o> g{};
    const NDArray<T, 2> active_h(h, {o, o});
    const NDArray<T, 4> active_g(g, {o, o, o, o});
    const auto reference_core = model.Active(x, .5, active_h, active_g);
    const auto reference_h = h;
    const auto reference_g = g;
    ASSERT_TRUE(model.TryPrepareActivePairs(allocator, kMaxAllocation));
    EXPECT_NEAR(model.Active(x, .5, active_h, active_g), reference_core, 1e-12);
    for (auto i = 0UZ; i < h.size(); ++i) {
      EXPECT_NEAR(h[i], reference_h[i], 1e-12);
    }
    for (auto i = 0UZ; i < g.size(); ++i) {
      EXPECT_NEAR(g[i], reference_g[i], 1e-12);
    }
  }
}

TEST(MCSCF, WMKMixedRowsMatchPolynomial) {
  CheckWMKMixedRows<double>();
  CheckWMKMixedRows<double, true>();
  CheckWMKMixedRows<std::complex<double>>();
}

TEST(MCSCF, KramersWMKCurvatureIncludesPartnerResponse) {
  using T = std::complex<double>;
  using Group = DoublePointGroupTable<PointGroup::kC2v>;
  using Chart = SCFMultipletOrbitalChart<Group, RequireTimeReversal>;
  constexpr auto n = 6UZ, o = 4UZ, a = 2UZ;
  constexpr std::array occupied{2UZ, 3UZ, 0UZ, 1UZ};
  constexpr std::array index{2UZ, 3UZ, 0UZ, 1UZ, 4UZ, 5UZ};
  constexpr std::array tags{1., 1., 2., 2., 0., 0.};
  std::array<SymmetryBasisLabel, n> labels{};
  for (auto i = 0UZ; i < n; ++i) {
    labels[i] = {Group::kConvention, i / 2, Group::kBaseOrder,
                 as<std::uint16_t>(i % 2)};
  }
  const auto allocator = SystemAllocator();
  const auto chart = Chart::FromPartitions({tags, {1, n}}, labels, allocator,
                                           {}, kMaxAllocation);
  ASSERT_EQ(chart.Coordinates(), 3UZ);
  std::array<T, n * n> one{};
  std::array<T, n * n * o * o> eri{};
  for (auto i = 0UZ; i < eri.size(); ++i) {
    eri[i] = std::polar(.2, .17 * as<double>(i));
  }
  const MCSCFWMKIntegrals<T> source{{one, {n, n}},
                                    {eri, {n, n, o, o}},
                                    {eri, {n, o, n, o}},
                                    {eri, {n, o, o, n}},
                                    index,
                                    o};
  MCSCFWMKModel<false, T, Chart> model(chart, source, occupied, allocator);
  std::array<T, a * a> one_rdm{.5, 0., 0., .5};
  std::array<T, a * a * a * a> two_rdm{};
  const NDArray<const T, 2> d1(one_rdm, {a, a});
  const NDArray<const T, 4> d2(two_rdm, {a, a, a, a});
  model.Freeze(d1, d2);
  std::array<T, 3> unit{}, image{};
  for (auto i = 0UZ; i < unit.size(); ++i) {
    unit[i] = 1.;
    model.Hessian({unit, {3}}, d1, d2, {image, {3}});
    EXPECT_NEAR(model.OriginHessianDiagonal(i, T{1}, d1, d2), image[i].real(),
                1e-12);
    unit[i] = 0.;
  }
}

TEST(MCSCF, RealWMKOriginDiagonalMatchesFullAction) {
  constexpr auto n = 5UZ, o = 3UZ, a = 2UZ;
  constexpr std::array occupied{2UZ, 0UZ, 4UZ};
  constexpr std::array index{1UZ, o, 0UZ, o, 2UZ};
  constexpr std::array occupations{1., 0., 2., 0., 1.};
  std::array<double, n * n> one{};
  std::array<double, n * n * o * o> same{}, cross{};
  std::array<double, a * a> d1{};
  std::array<double, a * a * a * a> d2{};
  const auto fill = [](auto& data, double phase) {
    for (auto i = 0UZ; i < data.size(); ++i) {
      data[i] = std::sin(phase * as<double>(i + 1));
    }
  };
  fill(one, .13);
  fill(same, .17);
  fill(cross, .19);
  fill(d1, .23);
  fill(d2, .29);
  const MCSCFWMKIntegrals<double> source{
      {one, {n, n}}, {same, {n, n, o, o}}, {cross, {n, o, n, o}}, {}, index, o};
  const auto allocator = SystemAllocator();
  const SCFOrbitalChart chart({occupations, {1, n}}, allocator);
  MCSCFWMKModel<true, double, SCFOrbitalChart> model(chart, source, occupied,
                                                     allocator);
  const NDArray<const double, 2> density(d1, {a, a});
  const NDArray<const double, 4> pair_density(d2, {a, a, a, a});
  model.Freeze(density, pair_density);
  std::array<double, n*(n - 1) / 2> unit{}, image{};
  const auto count = chart.Coordinates();
  for (auto j = 0UZ; j < count; ++j) {
    unit[j] = 1.;
    model.Hessian({std::span(unit).first(count), {count}}, density,
                  pair_density, {std::span(image).first(count), {count}});
    EXPECT_EQ(model.RealOriginHessianDiagonal(chart.Pairs()[j], density,
                                              pair_density),
              image[j]);
    unit[j] = 0.;
  }
  std::array<double, o * n> mixed_one{};
  std::array<double, o * n * o * o> mixed_response{};
  mixed_response.back() = .4;
  const NDArray<const double, 2> h(mixed_one, {o, n});
  const NDArray<const double, 4> g(mixed_response, {o, n, o, o});
  std::array<double, n * o> dense{}, sparse{};
  const auto compare_contractions = [&] {
    MCSCFGeneralizedFockInto<true>(h, g, density, pair_density,
                                   {dense, {n, o}});
    MCSCFGeneralizedFockInto<true>(h, g, density, pair_density,
                                   {sparse, {n, o}}, {}, true);
    for (auto i = 0UZ; i < dense.size(); ++i) {
      if (std::isnan(dense[i])) {
        EXPECT_TRUE(std::isnan(sparse[i]));
      } else {
        EXPECT_EQ(dense[i], sparse[i]);
      }
    }
  };
  compare_contractions();
  d2[0] = std::numeric_limits<double>::quiet_NaN();
  compare_contractions();
}

TEST(MCSCF, WMKTwoLegIntegralExpansion) {
  using T = std::complex<double>;
  constexpr auto n = 4UZ, o = 2UZ;
  constexpr std::array occupied{2UZ, 0UZ};
  const auto source = [](const std::array<std::size_t, 4>& p) {
    const auto [a, b, c, d] = p;
    const auto magnitude = 1. / (1. + as<double>((a + b + 1) * (c + d + 1)));
    const auto angle = .21 * (as<double>(b) - as<double>(a)) +
                       .21 * (as<double>(d) - as<double>(c));
    return std::polar(magnitude, angle);
  };
  const auto defect = [&](double t) {
    std::array<T, n * n> u_values{}, delta_values{};
    const NDArray<T, 2> u(u_values, {n, n}), delta(delta_values, {n, n});
    for (auto i = 0UZ; i < n; ++i) {
      u.At({i, i}) = 1.;
    }
    for (auto [p, q] : {std::array{0UZ, 1UZ}, {1UZ, 2UZ}, {2UZ, 3UZ}}) {
      const auto phase = std::polar(std::sin(t), .7 * as<double>(p + 1));
      for (auto i = 0UZ; i < n; ++i) {
        const auto a = u.At({i, p}), b = u.At({i, q});
        u.At({i, p}) = std::cos(t) * a + phase * b;
        u.At({i, q}) = std::cos(t) * b - std::conj(phase) * a;
      }
    }
    for (auto i = 0UZ; i < n; ++i) {
      for (auto j = 0UZ; j < n; ++j) {
        delta.At({i, j}) = u.At({i, j}) - T(i == j);
      }
    }
    std::array<T, o * o * o * o> values{};
    const NDArray<T, 4> model(values, {o, o, o, o});
    MCSCFWMKTransformInto(occupied, delta.AsConst(), source, model);
    double maximum = 0.;
    for (auto i = 0UZ; i < o; ++i) {
      for (auto j = 0UZ; j < o; ++j) {
        for (auto k = 0UZ; k < o; ++k) {
          for (auto l = 0UZ; l < o; ++l) {
            T actual{};
            for (auto a = 0UZ; a < n; ++a) {
              for (auto b = 0UZ; b < n; ++b) {
                for (auto c = 0UZ; c < n; ++c) {
                  for (auto d = 0UZ; d < n; ++d) {
                    actual += source({a, b, c, d}) *
                              std::conj(u.At({a, occupied[i]}) *
                                        u.At({c, occupied[k]})) *
                              u.At({b, occupied[j]}) * u.At({d, occupied[l]});
                  }
                }
              }
            }
            maximum =
                std::max(maximum, std::abs(actual - model.At({i, j, k, l})));
          }
        }
      }
    }
    return maximum;
  };
  EXPECT_EQ(defect(0.), 0.);
  const auto full = defect(.04), half = defect(.02);
  EXPECT_GT(half, 1e-12);
  EXPECT_NEAR(full / half, 8., .6);

  std::array<T, n * n> delta{}, direction{}, trial{};
  for (auto i = 0UZ; i < n * n; ++i) {
    delta[i] = std::polar(.03, .31 * as<double>(i));
    direction[i] = std::polar(.11, -.17 * as<double>(i));
  }
  constexpr auto size = o * o * o * o;
  std::array<T, size> gradient{}, lower{}, upper{};
  const std::array shape{o, o, o, o};
  MCSCFWMKTransformInto<true>(occupied, NDArray<const T, 2>(delta, {n, n}),
                              source, NDArray<T, 4>(gradient, shape),
                              NDArray<const T, 2>(direction, {n, n}));
  // Central differencing is exact for a quadratic before roundoff.
  constexpr double kStep = .01;
  for (auto sign : {-1, 1}) {
    for (auto i = 0UZ; i < trial.size(); ++i) {
      trial[i] = delta[i] + sign * kStep * direction[i];
    }
    MCSCFWMKTransformInto(occupied, NDArray<const T, 2>(trial, {n, n}), source,
                          NDArray<T, 4>(sign < 0 ? lower : upper, shape));
  }
  for (auto i = 0UZ; i < size; ++i) {
    EXPECT_NEAR(std::abs(gradient[i] - (upper[i] - lower[i]) / (2 * kStep)), 0.,
                3e-13);
  }
}

TEST(MCSCF, WMKDressedCIChangesRelaxedGradient) {
  using T = std::complex<double>;
  constexpr auto n = 5UZ, o = 4UZ, a = 3UZ;
  constexpr std::array occupied{2UZ, 0UZ, 3UZ, 1UZ};
  constexpr std::array index{1UZ, 3UZ, 0UZ, 2UZ, o};
  std::array<T, n * n> h{};
  std::array<T, n * n * o * o> same{}, cross{}, opposite{};
  const NDArray<T, 2> one(h, {n, n});
  const NDArray<T, 4> same_pair(same, {n, n, o, o});
  const NDArray<T, 4> cross_pair(cross, {n, o, n, o});
  const NDArray<T, 4> opposite_pair(opposite, {n, o, o, n});
  const auto charge = [](auto p, auto q) {
    return (.06 + .017 * (p + q)) *
           std::polar(1., .23 * (double(q) - double(p)));
  };
  for (auto p = 0UZ; p < n; ++p) {
    for (auto q = 0UZ; q < n; ++q) {
      one.At({p, q}) =
          p == q ? T(-1.4 + .37 * as<double>(p)) : 1.8 * charge(p, q);
      for (auto r = 0UZ; r < o; ++r) {
        for (auto s = 0UZ; s < o; ++s) {
          same_pair.At({p, q, r, s}) =
              charge(p, q) * charge(occupied[r], occupied[s]);
          cross_pair.At({p, r, q, s}) =
              charge(p, occupied[r]) * charge(q, occupied[s]);
          opposite_pair.At({p, r, s, q}) =
              charge(p, occupied[r]) * charge(occupied[s], q);
        }
      }
    }
  }
  const MCSCFWMKIntegrals<T> source{one.AsConst(),
                                    same_pair.AsConst(),
                                    cross_pair.AsConst(),
                                    opposite_pair.AsConst(),
                                    index,
                                    o};
  {
    Runtime runtime;
    ExecutionContext context(runtime);
    std::array<T, n * n> values{};
    const NDArray<T, 2> u(values, {n, n});
    for (auto p = 0UZ; p < n; ++p) {
      u.At({p, p}) = T{1};
    }
    const auto z = std::polar(std::sin(.37), .57);
    u.At({0, 0}) = u.At({2, 2}) = std::cos(.37);
    u.At({0, 2}) = z;
    u.At({2, 0}) = -std::conj(z);
    const auto rotate_charge = [&](auto p, auto q) {
      T value{};
      for (auto i = 0UZ; i < n; ++i) {
        for (auto j = 0UZ; j < n; ++j) {
          value += std::conj(u.At({i, p})) * charge(i, j) * u.At({j, q});
        }
      }
      return value;
    };
    WithRebasedWMKPanels(
        source, u.AsConst(), occupied, SystemAllocator(), 1UZ << 20, context,
        [&](auto rotated) {
          for (auto p = 0UZ; p < n; ++p) {
            for (auto q = 0UZ; q < n; ++q) {
              for (auto i : occupied) {
                for (auto j : occupied) {
                  EXPECT_NEAR(
                      std::abs(rotated.ERI({p, q, i, j}) -
                               rotate_charge(p, q) * rotate_charge(i, j)),
                      0., 2e-14);
                  EXPECT_NEAR(
                      std::abs(rotated.ERI({p, i, q, j}) -
                               rotate_charge(p, i) * rotate_charge(q, j)),
                      0., 2e-14);
                  EXPECT_NEAR(
                      std::abs(rotated.ERI({p, i, j, q}) -
                               rotate_charge(p, i) * rotate_charge(j, q)),
                      0., 2e-14);
                }
              }
            }
          }
        });
    EXPECT_THROW(
        WithRebasedWMKPanels(
            source, u.AsConst(), occupied, SystemAllocator(), 1, context,
            [](auto) { ADD_FAILURE() << "unexpected admission"; }),
        ArrayError);
  }
  const auto transform = [&](double t, auto delta, auto velocity) {
    constexpr T z(.6, .8);
    constexpr auto p = 1UZ, q = 4UZ;
    delta.At({p, p}) = delta.At({q, q}) = std::cos(t) - 1.;
    delta.At({q, p}) = z * std::sin(t);
    delta.At({p, q}) = -std::conj(z) * std::sin(t);
    velocity.At({p, p}) = velocity.At({q, q}) = -std::sin(t);
    velocity.At({q, p}) = z * std::cos(t);
    velocity.At({p, q}) = -std::conj(z) * std::cos(t);
  };
  struct State {
    std::array<T, a * a> d1{};
    std::array<T, a * a * a * a> d2{};
  };
  constexpr double kClassical = .41;
  const auto model = [&]<bool derivative>(double t, auto consume) {
    std::array<T, n * n> rotation{}, rate{};
    const NDArray<T, 2> delta(rotation, {n, n}), velocity(rate, {n, n});
    transform(t, delta, velocity);
    std::array<T, o * o> h_stage{};
    std::array<T, o * o * o * o> g_stage{};
    std::array<T, a * a> active_h{};
    std::array<T, a * a * a * a> active_g{};
    std::array<std::size_t, o> local{};
    const NDArray<T, 2> active_one(active_h, {a, a});
    const NDArray<T, 4> active_two(active_g, {a, a, a, a});
    const auto core = MCSCFWMKActiveInto<false, derivative>(
        source, occupied, local, delta.AsConst(), kClassical,
        NDArray<T, 2>(h_stage, {o, o}), NDArray<T, 4>(g_stage, {o, o, o, o}),
        active_one, active_two, velocity.AsConst());
    return consume(core, active_one.AsConst(), active_two.AsConst());
  };
  const auto energy = [&](double t, State& state) {
    return model.template operator()<false>(
        t, [&](double core, auto h, auto g) {
          const AO2MODataVersion version{BasisDigest{1}, 1};
          const CIHamiltonianView<T> input{
              {{BasisDigest{2}, AoRepresentation::kSpinor, n},
               version,
               version,
               std::span(occupied).last(a),
               0,
               std::span(occupied).first(1),
               CIProjection::kNativeSpinor,
               BasisDigest{3}},
              h,
              g,
              2,
              core,
              CIOrbitalLayout::kSpinOrbital};
          const auto owner = SystemAllocator();
          CIDeterminantOperator op(input, owner, 65536);
          return CASCIGround<T>(op, op.Space().Dimension(), owner, [&](auto c) {
            op.RDM1Into(c, c, {state.d1, {a, a}});
            op.RDM2Into(c, c, {state.d2, {a, a, a, a}});
          });
        });
  };
  const auto gradient = [&](double t, const State& state) {
    return model.template operator()<true>(t, [&](double core, auto h, auto g) {
      return MCSCFWMKExpectation(core, h, g, {state.d1, {a, a}},
                                 {state.d2, {a, a, a, a}});
    });
  };
  constexpr double t = .21, dt = 1e-5;
  State frozen, relaxed, low, high;
  (void)energy(0., frozen);
  (void)energy(t, relaxed);
  const auto central = (energy(t + dt, high) - energy(t - dt, low)) / (2 * dt);
  const auto actual = gradient(t, relaxed), old = gradient(t, frozen);
  EXPECT_NEAR(central, actual, 1e-8);
  EXPECT_GT(std::abs(actual - old), 1e-3);
  EXPECT_GT(std::abs(relaxed.d1[0] - frozen.d1[0]), 1e-4);
  const auto frozen_curvature =
      (gradient(dt, frozen) - gradient(-dt, frozen)) / (2 * dt);
  const std::array occupations{0., 1., 0., 0., 0.};
  const SCFOrbitalChart chart(NDArray<const double, 2>(occupations, {1, n}),
                              SystemAllocator(), {}, kMaxAllocation,
                              [](auto p, auto q) { return p == 1 && q == 4; });
  ASSERT_EQ(chart.Coordinates(), 1);
  MCSCFWMKModel<false, T, SCFOrbitalChart> production(chart, source, occupied,
                                                      SystemAllocator());
  constexpr T phase{.6, .8};
  std::array<T, 1> point{t * phase}, pulled{}, image_work{};
  std::array<T, a * a> model_h{};
  std::array<T, a * a * a * a> model_g{};
  const NDArray<T, 1> x(point, {1});
  const NDArray<T, 2> active_h(model_h, {a, a});
  const NDArray<T, 4> active_g(model_g, {a, a, a, a});
  const NDArray<const T, 2> frozen_d1(frozen.d1, {a, a});
  const NDArray<const T, 4> frozen_d2(frozen.d2, {a, a, a, a});
  const auto loop_core =
      production.Active(x.AsConst(), kClassical, active_h, active_g);
  const auto loop_h = model_h;
  const auto loop_g = model_g;
  EXPECT_FALSE(production.TryPrepareActivePairs(SystemAllocator(), 0));
  ASSERT_TRUE(
      production.TryPrepareActivePairs(SystemAllocator(), kMaxAllocation));
  EXPECT_NEAR(production.Active(x.AsConst(), kClassical, active_h, active_g),
              loop_core, 2e-14);
  for (auto i = 0UZ; i < model_h.size(); ++i) {
    EXPECT_LT(std::abs(model_h[i] - loop_h[i]), 2e-14);
  }
  for (auto i = 0UZ; i < model_g.size(); ++i) {
    EXPECT_LT(std::abs(model_g[i] - loop_g[i]), 2e-14);
  }
  EXPECT_TRUE(production.ReleaseActivePairs());
  production.Gradient(x.AsConst(), {relaxed.d1, {a, a}},
                      {relaxed.d2, {a, a, a, a}}, {pulled, {1}});
  const auto pullback_error =
      std::abs(std::real(std::conj(phase) * pulled[0]) - actual);
  EXPECT_LT(pullback_error, 2e-13);
  production.Freeze(frozen_d1, frozen_d2);
  point[0] = phase;
  production.Hessian(x.AsConst(), frozen_d1, frozen_d2, {image_work, {1}});
  const auto hessian_error =
      std::abs(std::real(std::conj(phase) * image_work[0]) - frozen_curvature);
  EXPECT_LT(hessian_error, 5e-9);
  point[0] = t * phase;
  production.Freeze(frozen_d1, frozen_d2, x.AsConst());
  point[0] = phase;
  production.Hessian(x.AsConst(), frozen_d1, frozen_d2, {image_work, {1}});
  const auto displaced_curvature =
      (gradient(t + dt, frozen) - gradient(t - dt, frozen)) / (2 * dt);
  EXPECT_NEAR(std::real(std::conj(phase) * image_work[0]), displaced_curvature,
              5e-9);
  production.Freeze(frozen_d1, frozen_d2);
  production.Hessian(x.AsConst(), frozen_d1, frozen_d2, {image_work, {1}});
  EXPECT_NEAR(std::real(std::conj(phase) * image_work[0]), frozen_curvature,
              5e-9);
  EXPECT_FALSE(production.TryPrepareMixedGemm(SystemAllocator(), 0));
  ASSERT_TRUE(
      production.TryPrepareMixedGemm(SystemAllocator(), kMaxAllocation));
  point[0] = t * phase;
  (void)production.Active(x.AsConst(), kClassical, active_h, active_g);
  production.Gradient(x.AsConst(), {relaxed.d1, {a, a}},
                      {relaxed.d2, {a, a, a, a}}, {pulled, {1}});
  EXPECT_NEAR(std::real(std::conj(phase) * pulled[0]), actual, 2e-13);
  production.Freeze(frozen_d1, frozen_d2, x.AsConst());
  point[0] = phase;
  production.Hessian(x.AsConst(), frozen_d1, frozen_d2, {image_work, {1}});
  EXPECT_NEAR(std::real(std::conj(phase) * image_work[0]), displaced_curvature,
              5e-9);
  EXPECT_TRUE(production.ReleaseMixedGemm());
  const SCFOrbitalChart multi_chart({occupations, {1, n}}, SystemAllocator());
  ASSERT_EQ(multi_chart.Coordinates(), n - 1);
  MCSCFWMKModel<false, T, SCFOrbitalChart> multi(multi_chart, source, occupied,
                                                 SystemAllocator());
  const std::array<T, n - 1> direction{
      {{.31, .42}, {-.42, .19}, {.12, -.8}, {-.57, -.37}}};
  std::array<T, n - 1> multi_image{}, low_gradient{}, high_gradient{};
  multi.Freeze(frozen_d1, frozen_d2);
  multi.Hessian({direction, {n - 1}}, frozen_d1, frozen_d2,
                {multi_image, {n - 1}});
  const auto differentiate = [&](double sign, auto& output) {
    auto displaced = direction;
    for (auto& value : displaced) {
      value *= sign * dt;
    }
    const NDArray<const T, 1> coordinates(displaced, {n - 1});
    (void)multi.Active(coordinates, kClassical, active_h, active_g);
    multi.Gradient(coordinates, frozen_d1, frozen_d2, {output, {n - 1}});
  };
  differentiate(-1., low_gradient);
  differentiate(1., high_gradient);
  for (auto k = 0UZ; k < n - 1; ++k) {
    const auto finite_difference =
        (high_gradient[k] - low_gradient[k]) / (2 * dt);
    EXPECT_LT(std::abs(multi_image[k] - finite_difference), 1e-8);
  }
  msg::println("WMK chart pullback error {:.3e}, Hessian error {:.3e}",
               pullback_error, hessian_error);
  const NDArraySpace<double> tangent(1);
  const std::array displacement{t};
  const std::array y{actual - gradient(0., frozen)};
  const std::array initial_image{frozen_curvature * t};
  auto image = initial_image;
  const NDArray<const double, 1> s(displacement, {1});
  const NDArray<const double, 1> difference(y, {1}), bs(initial_image, {1});
  const auto scales = PrepareBFGSHessianUpdate(tangent, s, difference, bs);
  ASSERT_TRUE(scales);
  AddBFGSHessianUpdateInto(tangent, s, difference, bs, *scales,
                           NDArray<double, 1>(image, {1}));
  EXPECT_NEAR(image[0], y[0], 2e-14);
  msg::println("WMK relaxed derivative error {:.3e}, frozen difference {:.3e}",
               std::abs(central - actual), std::abs(actual - old));
}

TEST(MCSCF, FixedParticleNumberRDMContraction) {
  using T = std::complex<double>;
  constexpr auto n = 4UZ;
  std::array<T, n * n> values{1., 0.,         0., 0., 0., .5, T(0., .5), 0.,
                              0., T(0., -.5), .5, 0., 0., 0., 0.,        1.};
  std::array<T, n * n * n * n> pairs{};
  const NDArray<T, 2> one(values, {n, n});
  const NDArray<T, 4> two(pairs, {n, n, n, n});
  for (auto p = 0UZ; p < n; ++p) {
    for (auto q = 0UZ; q < n; ++q) {
      for (auto r = 0UZ; r < n; ++r) {
        for (auto s = 0UZ; s < n; ++s) {
          two.At({p, q, r, s}) =
              one.At({p, r}) * one.At({q, s}) - one.At({p, s}) * one.At({q, r});
        }
      }
    }
  }
  EXPECT_TRUE(MCSCFConsistentRDM(one.AsConst(), two.AsConst(), 3));
  std::array<T, n * n> traced{};
  const NDArray<T, 2> recovered(traced, {n, n});
  MCSCFOneRDMFromTwoInto(two.AsConst(), 3, recovered);
  EXPECT_EQ(traced, values);
  EXPECT_THROW(MCSCFOneRDMFromTwoInto(two.AsConst(), 1, recovered), ArrayError);
  one.At({1, 2}) += T(0., .05);
  one.At({2, 1}) -= T(0., .05);
  EXPECT_FALSE(MCSCFConsistentRDM(one.AsConst(), two.AsConst(), 3));
  const std::array<double, 1> occupied{2.}, pair{2.}, half{1.};
  const NDArray<const double, 2> spin_free(occupied, {1, 1});
  const NDArray<const double, 4> spin_free_pair(pair, {1, 1, 1, 1});
  EXPECT_TRUE(MCSCFConsistentRDM(spin_free, spin_free_pair, 2));
  EXPECT_FALSE(MCSCFConsistentRDM(NDArray<const double, 2>(half, {1, 1}),
                                  {half, {1, 1, 1, 1}}, 2));
}

TEST(MCSCF, ComplexExteriorOverlapMatchesDeterminantMinors) {
  using T = std::complex<double>;
  constexpr auto closed = 2UZ, modes = 5UZ, n = closed + modes, d = 10UZ;
  const CIDeterminantSpace active(modes, 3, SystemAllocator(), 1024);
  std::array<T, n * n> cross_values{}, factors_values{};
  const NDArray<T, 2> cross(cross_values, {n, n});
  const NDArray<T, 2> factors(factors_values, {n, n});
  for (auto i = 0UZ; i < n; ++i) {
    for (auto j = 0UZ; j < n; ++j) {
      cross.At({i, j}) =
          T(i == j ? .65 : 0.) + std::polar(.13 / as<double>((1 + i + j)),
                                            .27 * as<double>((1 + i * j)));
    }
    std::swap(cross.At({i, 0}), cross.At({i, 1}));
    std::swap(cross.At({i, 2}), cross.At({i, 5}));
  }
  std::array<T, d * d> overlaps{};
  std::array<T, 25> minor_values{};
  std::array<T, d> inputs{}, outputs{};
  std::array<std::size_t, 5> rows{}, columns{}, pivots{};
  std::array<CIDeterminantSpace::Word, 1> bits{};
  const NDArray<T, 2> matrix(overlaps, {d, d});
  for (auto i = 0UZ; i < d; ++i) {
    inputs[i] = std::polar(.33, .73 * as<double>(i));
  }
  MCSCFDeterminantOverlapsInto(active, closed, cross.AsConst(), matrix,
                               NDArray<T, 2>(minor_values, {5, 5}), rows,
                               columns, bits);
  CopyInto(cross.AsConst(), factors);
  const auto core = MCSCFFactorClosedOverlapInto(factors, closed);
  ASSERT_TRUE(core);
  const auto tail = NDArraySlice::Range(closed, n);
  const auto reduced = factors.SliceAxis(0, tail).SliceAxis(1, tail).AsConst();
  std::array<T, d * d> active_overlaps{};
  const NDArray<T, 2> active_matrix(active_overlaps, {d, d});
  const NDArray<T, 2> minor(std::span(minor_values).first(9), {3, 3});
  MCSCFDeterminantOverlapsInto(active, 0, reduced, active_matrix, minor,
                               std::span(rows).first(3),
                               std::span(columns).first(3), bits);
  for (auto i = 0UZ; i < overlaps.size(); ++i) {
    EXPECT_NEAR(std::abs(overlaps[i] - *core * active_overlaps[i]), 0., 2e-15);
  }
  CopyInto(cross.AsConst(), factors, T(.1));
  EXPECT_FALSE(MCSCFFactorClosedOverlapInto(factors, closed));
  std::array<T, d * d> identity{};
  for (auto i = 0UZ; i < d; ++i) {
    identity[i * d + i] = 1.;
  }
  const NDArray<const T, 2> unit(identity, {d, d});
  ASSERT_TRUE(MCSCFExteriorOverlapInto(active, closed, cross.Adjoint(), unit,
                                       active_matrix, factors, pivots, bits));
  for (auto i = 0UZ; i < overlaps.size(); ++i) {
    EXPECT_NEAR(std::abs(overlaps[i] - active_overlaps[i]), 0., 2e-14);
  }
  const auto lifted = active_overlaps;
  auto weak = cross_values;
  weak[0] = weak[n] = .01;
  EXPECT_FALSE(MCSCFExteriorOverlapInto(active, closed,
                                        NDArray<const T, 2>(weak, {n, n}), unit,
                                        active_matrix, factors, pivots, bits));
  EXPECT_EQ(lifted, active_overlaps);
  const NDArray<T, 1> actual(outputs, {d});
  const NDArray<const T, 1> state(inputs, {d});
  ASSERT_TRUE(MCSCFExteriorOverlapInto(active, closed, cross.AsConst(), state,
                                       actual, factors, pivots, bits));
  EXPECT_NE(pivots[0], 0UZ);
  for (auto row = 0UZ; row < d; ++row) {
    T expected{};
    for (auto i = 0UZ; i < d; ++i) {
      expected += std::conj(matrix.At({i, row})) * inputs[i];
    }
    EXPECT_NEAR(std::abs(outputs[row] - expected), 0., 2e-14);
  }
  const auto saved = outputs;
  FillInto(cross.SliceAxis(0, NDArraySlice::Range(0, 1)), T{});
  EXPECT_FALSE(MCSCFExteriorOverlapInto(active, closed, cross.AsConst(), state,
                                        actual, factors, pivots, bits));
  EXPECT_EQ(saved, outputs);

  constexpr double kAngle = .2;
  const auto cosine = std::cos(kAngle), sine = std::sin(kAngle);
  const std::array<T, 9> internal{cosine, T(0., sine), {}, T(0., sine), cosine,
                                  {},     {},          {}, 1.};
  std::array<T, 9> schur{};
  const auto bound =
      MCSCFActiveOverlapError<false>(NDArray<const T, 2>(internal, {3, 3}),
                                     NDArray<T, 2>(schur, {3, 3}), 1, 1);
  // In the determinant basis {core+a, core+b} the overlap is diag(1, cos(t)).
  EXPECT_GE(bound, 1. - cosine);
  EXPECT_LT(bound, .05);
}

TEST(MCSCF, EqualWeightDegenerateSubspaceCanChangeBasis) {
  const auto root_mixing = 1. / std::sqrt(2.);
  const std::array<std::complex<double>, 4> overlap{
      root_mixing, {0., root_mixing}, {0., root_mixing}, root_mixing};
  double squared_overlap = 0.;
  for (const auto entry : overlap) {
    EXPECT_NEAR(std::norm(entry), .5, 1e-15);
    squared_overlap += std::norm(entry);
  }
  EXPECT_NEAR(MCSCFSubspaceFidelity(2, squared_overlap, .05), .9025, 1e-15);
  EXPECT_LT(MCSCFSubspaceFidelity(2, 1.25), .5);
  EXPECT_EQ(MCSCFSubspaceFidelity(2, 2., 1.), 0.);
  const auto groups = MCSCFDegenerateGroups<4>(
      [](auto i, auto j) { return i < 3 && i - j == 1; });
  EXPECT_EQ(groups, (std::array{0UZ, 0UZ, 0UZ, 3UZ}));

  using T = std::complex<double>;
  const std::array<T, 9> bank{
      0., 0., 1., overlap[0], overlap[1], 0., overlap[2], overlap[3], 0.};
  const std::array<std::array<T, 3>, 2> old{{{1., 0., 0.}, {0., 1., 0.}}};
  std::array<std::array<T, 3>, 2> next{};
  std::array<std::size_t, 2> selected{};
  constexpr std::array members{0UZ, 1UZ};
  Runtime runtime;
  ExecutionContext context(runtime);
  WithMCSCFRootBank<T>(
      bank, 3, true, SystemAllocator(), context, [](auto row) { return row; },
      [&](auto find, auto select) {
        EXPECT_NEAR(find(0, old[0], next[0]).fidelity, .5, 1e-15);
        const auto fidelity = select(
            members, [&](auto i) -> std::span<const T> { return old[i]; },
            [&](auto i) -> std::span<T> { return next[i]; }, selected);
        EXPECT_NEAR(fidelity, 1., 1e-15);
        EXPECT_EQ(selected, (std::array{1UZ, 2UZ}));
        EXPECT_EQ(next[0], (std::array<T, 3>{overlap[0], overlap[1], 0.}));
        EXPECT_EQ(next[1], (std::array<T, 3>{overlap[2], overlap[3], 0.}));
      });
  WithMCSCFRootBank<T>(
      std::span(bank).subspan(3), 3, true, SystemAllocator(), context,
      [](auto row) { return row; },
      [&](auto find, auto) {
        const auto choice = find(0, old[0], next[0]);
        EXPECT_EQ(choice.index, 0UZ);
        EXPECT_NEAR(choice.fidelity, 1., 1e-15);
      },
      2);
  constexpr std::array<std::size_t, 6> destinations{1, 0, 3, 2, 5, 4};
  constexpr std::array<std::uint8_t, 6> phases{0, 2, 0, 2, 0, 2};
  const MonomialAntiunitaryAction reversal(destinations, phases, -1);
  const CIDeterminantSpace spinors(6, 1, SystemAllocator(), 4096);
  std::array<CIDeterminantSpace::Word, 1> occupation{}, partner{};
  std::array<T, 24> eigenvectors{}, scrambled{}, basis{}, changed{};
  const NDArray<T, 2> plain(eigenvectors, {4, 6}), mixed(scrambled, {4, 6});
  for (auto j = 0UZ; j < 4; ++j) {
    plain.At({j, j}) = 1.;
    for (auto i = 0UZ; i < 4; ++i) {
      mixed.At({i, j}) = .5 * MonomialQuarterTurn((i * j) % 4, T{1});
    }
  }
  EXPECT_TRUE(MCSCFKramersBasisInto(plain.AsConst(), {basis, {4, 6}}, spinors,
                                    reversal, occupation, partner));
  EXPECT_TRUE(MCSCFKramersBasisInto(mixed.AsConst(), {changed, {4, 6}}, spinors,
                                    reversal, occupation, partner));
  for (auto i = 0UZ; i < basis.size(); ++i) {
    EXPECT_NEAR(std::abs(basis[i] - changed[i]), 0., 1e-14);
    EXPECT_NEAR(std::abs(basis[i] - eigenvectors[i]), 0., 1e-14);
  }
  plain.At({3, 3}) = 0.;
  plain.At({3, 4}) = 1.;
  EXPECT_FALSE(MCSCFKramersBasisInto(plain.AsConst(), {basis, {4, 6}}, spinors,
                                     reversal, occupation, partner));
  context.Close();
  runtime.Shutdown();
}

TEST(MCSCF, ComplexFrozenCoreOrbitalDerivative) {
  using T = std::complex<double>;
  using Word = CIDeterminantSpace::Word;
  constexpr auto n = 5UZ, o = 4UZ, a = 3UZ;
  std::array<T, n * n> h_data{};
  std::array<T, n * n * n * n> g_data{};
  const NDArray<T, 2> h(h_data, {n, n});
  const NDArray<T, 4> g(g_data, {n, n, n, n});
  const auto phase = [](std::size_t p, std::size_t q) {
    return .23 * (as<double>(q) - as<double>(p));
  };
  for (auto p = 0UZ; p < n; ++p) {
    for (auto q = 0UZ; q < n; ++q) {
      h.At({p, q}) =
          std::polar(1. / (1. + as<double>(p) + as<double>(q)), phase(p, q));
      for (auto r = 0UZ; r < n; ++r) {
        for (auto s = 0UZ; s < n; ++s) {
          const double amplitude =
              .17 / (1. + as<double>((p + q + 1) * (r + s + 1)));
          g.At({p, q, r, s}) = std::polar(amplitude, phase(p, q) + phase(r, s));
        }
      }
    }
  }
  auto owner = SystemAllocator();
  constexpr std::array active_columns{1UZ, 2UZ, 3UZ};
  constexpr std::array full_columns{0UZ, 1UZ, 2UZ, 3UZ, 4UZ};
  const AOFrame frame{{}, AoRepresentation::kSpinor, n};
  const AO2MODataVersion version{{}, 1};
  const CIActiveSpaceIdentity active_frame{frame, version, version,
                                           active_columns};
  const CIActiveSpaceIdentity full_frame{frame, version, version, full_columns};
  const auto spinors = CIOrbitalLayout::kSpinOrbital;
  auto active_h = CIHamiltonianView<T>{active_frame, {}, {}, 2, 0., spinors};
  std::array<T, a * a> active_h_data{};
  std::array<T, a * a * a * a> active_g_data{};
  active_h.one_body = {active_h_data, {a, a}};
  active_h.chemists = {active_g_data, {a, a, a, a}};
  CIDeterminantOperator<T> active(active_h, owner, 65536);
  std::array<T, 3> coefficients{};
  const Word alpha = 0b011, beta = 0b101;
  coefficients[active.Space().Rank(std::span(&alpha, 1))] = .6;
  coefficients[active.Space().Rank(std::span(&beta, 1))] = T(0., .8);
  const NDArray<const T, 1> state(coefficients, {coefficients.size()});
  std::array<T, a * a> one_values{};
  std::array<T, a * a * a * a> two_values{};
  const NDArray<T, 2> d1(one_values, {a, a});
  const NDArray<T, 4> d2(two_values, {a, a, a, a});
  active.RDM1Into(state, state, d1);
  active.RDM2Into(state, state, d2);
  EXPECT_GT(std::abs(d1.At({1, 2}).imag()), .4);
  for (auto p = 0UZ; p < a; ++p) {
    for (auto q = 0UZ; q < a; ++q) {
      T contracted{};
      for (auto r = 0UZ; r < a; ++r) {
        contracted += d2.At({p, r, q, r});
      }
      EXPECT_NEAR(std::abs(contracted - d1.At({p, q})), 0., 1e-14);
    }
  }
  const auto occupied = NDArraySlice::Range(0, o);
  const auto mixed_h = h.AsConst().SliceAxis(0, occupied);
  const auto mixed_g = g.AsConst()
                           .SliceAxis(0, occupied)
                           .SliceAxis(2, occupied)
                           .SliceAxis(3, occupied);
  std::array<T, n * o> f_values{}, reference_fock{};
  std::array<T, (n + a) * a * a * a + n * a> fock_scratch{};
  const NDArray<T, 2> f(f_values, {n, o}), direct(reference_fock, {n, o});
  MCSCFGeneralizedFockInto<false>(mixed_h, mixed_g, d1.AsConst(), d2.AsConst(),
                                  direct);
  MCSCFGeneralizedFockInto<false>(mixed_h, mixed_g, d1.AsConst(), d2.AsConst(),
                                  f, std::span<T>(fock_scratch));
  for (auto i = 0UZ; i < f_values.size(); ++i) {
    EXPECT_NEAR(std::abs(f_values[i] - reference_fock[i]), 0., 1e-14);
  }
  const auto reverse = NDArraySlice::Range({}, {}, -1);
  std::array<T, o * n * o * o> mirrored_eri{};
  std::array<T, a * a * a * a> mirrored_density{};
  const NDArray<T, 4> eri_backing(mirrored_eri, {o, n, o, o});
  const NDArray<T, 4> density_backing(mirrored_density, {a, a, a, a});
  CopyInto(mixed_g.SliceAxis(1, reverse).Conjugate(), eri_backing);
  CopyInto(d2.SliceAxis(2, reverse).Conjugate(), density_backing);
  MCSCFGeneralizedFockInto<false>(
      mixed_h, eri_backing.SliceAxis(1, reverse).Conjugate(), d1.AsConst(),
      density_backing.SliceAxis(2, reverse).Conjugate(), f);
  for (auto i = 0UZ; i < f_values.size(); ++i) {
    EXPECT_NEAR(std::abs(f_values[i] - reference_fock[i]), 0., 1e-14);
  }
  {
    // Broadcast one physical ket across a threaded panel with a short tail.
    constexpr auto columns = 1025UZ;
    Runtime runtime;
    ExecutionContext team(
        runtime, {.max_threads = 2, .mode = ExecutionMode::kOuterParallel});
    auto store = AllocateSolverBuffer<T>(owner, columns * o);
    const NDArray<T, 2> rows(store.Span(), {columns, o},
                             ArrayOrder::kColumnMajor);
    MCSCFGeneralizedFockInto<false, T>(
        {h_data, {o, columns}, {n, 0}},
        {g_data, {o, columns, o, o}, {n * n * n, 0, n, 1}}, d1.AsConst(),
        d2.AsConst(), rows, {}, false, &team);
    for (auto b = 0UZ; b < columns; ++b) {
      for (auto q = 0UZ; q < o; ++q) {
        ASSERT_NEAR(std::abs(rows.At({b, q}) - direct.At({0, q})), 0., 1e-14);
      }
    }
  }

  constexpr std::array pairs{SCFOrbitalChart::Pair{0UZ, 2UZ},
                             SCFOrbitalChart::Pair{0UZ, 4UZ},
                             SCFOrbitalChart::Pair{1UZ, 4UZ}};
  constexpr std::array occupations{2., 1., 1., 1., 0.};
  const SCFOrbitalChart chart(
      NDArray<const double, 2>(occupations, {1, n}), owner, {}, kMaxAllocation,
      [&](auto p, auto q) {
        return std::ranges::find(pairs, SCFOrbitalChart::Pair{p, q}) !=
               pairs.end();
      });
  ASSERT_EQ(chart.Coordinates(), pairs.size());
  constexpr auto dimension = 10UZ;
  const auto energy = [&](const auto& direction, double t) {
    std::array<T, n * n> u_values{}, h_trial_values{};
    std::array<T, n * n * n * n> g_trial_values{};
    const NDArray<T, 2> u(u_values, {n, n});
    const NDArray<T, 2> ht(h_trial_values, {n, n});
    const NDArray<T, 4> gt(g_trial_values, {n, n, n, n});
    for (auto i = 0UZ; i < n; ++i) {
      u.At({i, i}) = 1.;
    }
    for (auto k = 0UZ; k < direction.size(); ++k) {
      const auto [p, q] = chart.Pairs()[k];
      const auto length = std::abs(direction[k]);
      if (!length) {
        continue;
      }
      const auto c = std::cos(t * length);
      const auto s = std::sin(t * length) * (direction[k] / length);
      for (auto i = 0UZ; i < n; ++i) {
        const auto a = u.At({i, p}), b = u.At({i, q});
        u.At({i, p}) = c * a + s * b;
        u.At({i, q}) = c * b - std::conj(s) * a;
      }
    }
    for (auto i = 0UZ; i < n; ++i) {
      for (auto j = 0UZ; j < n; ++j) {
        for (auto x = 0UZ; x < n; ++x) {
          for (auto y = 0UZ; y < n; ++y) {
            ht.At({i, j}) +=
                std::conj(u.At({x, i})) * h.At({x, y}) * u.At({y, j});
          }
        }
        for (auto k = 0UZ; k < n; ++k) {
          for (auto l = 0UZ; l < n; ++l) {
            for (auto x = 0UZ; x < n; ++x) {
              for (auto y = 0UZ; y < n; ++y) {
                for (auto z = 0UZ; z < n; ++z) {
                  for (auto w = 0UZ; w < n; ++w) {
                    gt.At({i, j, k, l}) +=
                        std::conj(u.At({x, i}) * u.At({z, k})) *
                        g.At({x, y, z, w}) * u.At({y, j}) * u.At({w, l});
                  }
                }
              }
            }
          }
        }
      }
    }
    CIDeterminantOperator<T> full(
        {full_frame, ht.AsConst(), gt.AsConst(), 3, 0., spinors}, owner, 65536);
    std::array<T, dimension> embedded{}, action{};
    for (auto i = 0UZ; i < coefficients.size(); ++i) {
      Word bits{};
      active.Space().UnrankInto(i, std::span(&bits, 1));
      bits = (bits << 1) | Word{1};
      embedded[full.Space().Rank(std::span(&bits, 1))] = coefficients[i];
    }
    full({embedded, {dimension}}, {action, {dimension}});
    T expectation{};
    for (auto j = 0UZ; j < dimension; ++j) {
      expectation += std::conj(embedded[j]) * action[j];
    }
    EXPECT_NEAR(expectation.imag(), 0., 1e-13);
    return expectation.real();
  };
  for (auto k = 0UZ; k < pairs.size(); ++k) {
    const auto [p, q] = chart.Pairs()[k];
    for (auto direction : {T(1.), T(0., 1.)}) {
      const auto second = q < o ? f.At({p, q}) : T{};
      const auto expected = 2 * std::real(f.At({q, p}) * direction -
                                          second * std::conj(direction));
      std::array<T, pairs.size()> axis{};
      axis[k] = direction;
      for (double t : {1e-4, 1e-5}) {
        const auto numerical = (energy(axis, t) - energy(axis, -t)) / (2 * t);
        EXPECT_NEAR(expected, numerical, 1e-7);
      }
    }
  }

  constexpr std::array occupied_columns{0UZ, 1UZ, 2UZ, 3UZ};
  const MCSCFWMKIntegrals<T> panels{
      h.AsConst(),
      g.AsConst().SliceAxis(2, occupied).SliceAxis(3, occupied),
      g.AsConst().SliceAxis(1, occupied).SliceAxis(3, occupied),
      g.AsConst().SliceAxis(1, occupied).SliceAxis(2, occupied),
      full_columns,
      o};
  MCSCFWMKModel<false, T, SCFOrbitalChart> model(chart, panels,
                                                 occupied_columns, owner);
  constexpr std::array direction{T(.23, .41), T(-.55, .29), T(.61, -.35)};
  std::array<T, pairs.size()> response{};
  model.Freeze(d1.AsConst(), d2.AsConst());
  model.Hessian({direction, {pairs.size()}}, d1.AsConst(), d2.AsConst(),
                {response, {pairs.size()}});
  // Polarize exact determinant energies to recover each real Hessian component.
  constexpr std::array steps{2e-3, 1e-3, 5e-4, 2.5e-4};
  std::array<double, steps.size()> errors{};
  for (auto i = 0UZ; i < steps.size(); ++i) {
    const auto t = steps[i];
    for (auto k = 0UZ; k < pairs.size(); ++k) {
      for (const auto axis : {T(1.), T(0., 1.)}) {
        auto plus = direction, minus = direction;
        plus[k] += axis;
        minus[k] -= axis;
        const auto difference = ((energy(plus, t) - energy(minus, t)) +
                                 (energy(plus, -t) - energy(minus, -t))) /
                                (4 * t * t);
        errors[i] = std::max(
            errors[i],
            std::abs(difference - std::real(std::conj(axis) * response[k])));
      }
    }
    msg::println("WMK fixed-density Hessian step {:.2e}, max error {:.3e}", t,
                 errors[i]);
  }
  EXPECT_NEAR(errors[0], 4 * errors[1], .2 * errors[1]);
  EXPECT_LT(errors[2], 1e-6);
  EXPECT_LT(errors[3], 1e-6);

  constexpr std::array partition{MCSCFOrbital::kInactive, MCSCFOrbital::kActive,
                                 MCSCFOrbital::kActive, MCSCFOrbital::kActive,
                                 MCSCFOrbital::kExternal};
  constexpr std::array singles{MCSCFSingles{4, 0}, MCSCFSingles{2, 0},
                               MCSCFSingles{3, 0}, MCSCFSingles{4, 1},
                               MCSCFSingles{4, 2}};
  constexpr auto m = singles.size();
  std::array<T, m * m> overlaps{}, blocks{};
  std::array<T, 2 * a * a> scratch{};
  const NDArray<T, 2> metric(overlaps, {m, m});
  const NDArray<T, 2> block(blocks, {m, m});
  MCSCFSuperCIBlocksInto<false>(h.AsConst(), d1.AsConst(), d2.AsConst(),
                                active_columns, partition, singles, metric,
                                block, std::span(scratch));
  std::array<T, g_data.size()> zero_eri{};
  CIDeterminantOperator<T> fock(
      {full_frame, h.AsConst(), {zero_eri, {n, n, n, n}}, 3, 0., spinors},
      owner, 65536);
  const auto inner = [](const auto& left, const auto& right) {
    T value{};
    for (auto j = 0UZ; j < dimension; ++j) {
      value += std::conj(left[j]) * right[j];
    }
    return value;
  };
  std::array<T, dimension> base{}, image{};
  std::array<std::array<T, dimension>, m> excited{};
  for (auto i = 0UZ; i < coefficients.size(); ++i) {
    Word occupied_bits{};
    active.Space().UnrankInto(i, std::span(&occupied_bits, 1));
    occupied_bits = (occupied_bits << 1) | Word{1};
    base[fock.Space().Rank(std::span(&occupied_bits, 1))] = coefficients[i];
    for (auto j = 0UZ; j < m; ++j) {
      const auto [p, q] = singles[j];
      const Word from = Word{1} << q, to = Word{1} << p;
      if ((occupied_bits & from) != 0 && (occupied_bits & to) == 0) {
        auto bits = occupied_bits ^ from;
        const auto sign = std::popcount(occupied_bits & (from - 1)) +
                          std::popcount(bits & (to - 1));
        bits |= to;
        excited[j][fock.Space().Rank(std::span(&bits, 1))] +=
            sign % 2 ? -coefficients[i] : coefficients[i];
      }
    }
  }
  fock({base, {dimension}}, {image, {dimension}});
  const auto expectation = inner(base, image);
  for (auto j = 0UZ; j < m; ++j) {
    fock({excited[j], {dimension}}, {image, {dimension}});
    for (auto i = 0UZ; i < m; ++i) {
      const auto overlap = inner(excited[i], excited[j]);
      EXPECT_NEAR(std::abs(overlap - metric.At({i, j})), 0., 1e-13);
      EXPECT_NEAR(std::abs(inner(excited[i], image) - overlap * expectation -
                           block.At({i, j})),
                  0., 1e-13);
    }
  }
}

}  // namespace autoqc
