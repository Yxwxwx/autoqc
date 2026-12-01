#include <array>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <string_view>

#include "mcscf/mcscf.hpp"
#include "mol/mole_builder.hpp"
#include "scf/symmetry.hpp"
#include "scf/x2chf.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"

int main(int argc, char** argv) {
  using namespace autoqc;
  using Group = DoublePointGroupTable<PointGroup::kD2h>;
  using Symmetry = SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>;
  constexpr auto gerade = Group::kBaseOrder, ungerade = gerade + 1;
  constexpr auto targets = States(gerade, ungerade).Weights(std::array{3., 1.});
  const bool mpi = argc > 1 && std::string_view(argv[argc - 1]) == "mpi";
  const int arguments = argc - as<int>(mpi);
  const std::string_view strategy = arguments > 1 ? argv[1] : "wmk";
  const std::string_view backend = arguments > 2 ? argv[2] : "stp";
  if ((strategy != "wmk" && strategy != "sci" && strategy != "pt") ||
      (backend != "stp" && backend != "fci" && backend != "dmrg") ||
      (backend == "dmrg" ? arguments != 4 : arguments > 3)) {
    msg::println<0>(
        stderr, "usage: {} [wmk|sci|pt] [stp|fci|dmrg SCRATCH] [mpi]", argv[0]);
    return 1;
  }
#if !defined(AUTOQC_USE_BLOCK2) || !AUTOQC_USE_BLOCK2
  if (backend == "dmrg") {
    msg::println<0>(stderr, "DMRG requires the autoqc::dmrg CMake component");
    return 1;
  }
#endif
  const auto algorithm = strategy == "sci"  ? MCSCFAlgorithm::kSuperCI
                         : strategy == "pt" ? MCSCFAlgorithm::kSuperCIPT
                                            : MCSCFAlgorithm::kWMK;
  Runtime runtime(
      RuntimeOptions{.use_mpi = mpi,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 512UZ << 20}},
      &argc, &argv);
  ExecutionContext context(runtime);
  bool converged = false;
  try {
    const auto mol = Mole::Create()
                         .Atom("H", 0., 0., -.45)
                         .Atom("H", 0., 0., .45)
                         .Basis("cc-pvdz")
                         .MaxMemory(160)
                         .Build();
    constexpr X2COneBodyOptions physical{.uncontract = false};
    const auto h = Hamiltonian{OneBody<ElectronSpecies, X2C1e<physical>>{},
                               SameSpeciesCoulomb<ElectronSpecies>{},
                               ClampedNucleiEnergy{}};
    X2CHF x2c(mol);
    x2c.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto hf =
        Method<decltype(h), GhfWaveFunction, Symmetry>::Bind(h, x2c);
    const auto reference = hf.Run(context);
    context.Require(reference.Report().converged, ArrayErrorCode::kNumeric);
    const auto symmetry = reference.PointGroupState();
    const auto orbital_energies = reference.Energies();
    const auto lowest = [&](auto irrep) {
      auto choice = orbital_energies.size();
      for (auto i = 0UZ; i < orbital_energies.size(); ++i) {
        const auto label = symmetry.Label(i);
        if (symmetry.Active(i) && label.irrep == irrep && label.row == 0 &&
            (choice == orbital_energies.size() ||
             orbital_energies[i] < orbital_energies[choice])) {
          choice = i;
        }
      }
      context.Require(choice < orbital_energies.size(),
                      ArrayErrorCode::kLayout);
      return choice;
    };
    const auto g = lowest(gerade), u = lowest(ungerade);
    const std::array active{g, symmetry.KramersPartner(g).first, u,
                            symmetry.KramersPartner(u).first};
    // Keep the same 2C Hamiltonian and optimize the ion's one-electron states.
    const MCSCFOptions options{.integrals = GtoBackend::kLibcint,
                               .fixed_projector_electrons = 1};
    const auto solve = [&](auto solver) {
      const MCSCF mc(hf, reference, MCSCFOrbitals{active}, solver);
      const auto result = mc.Run(context, targets, algorithm, options);
      if (!context.Rank()) {
        msg::println("D2h* H2+ {} {:.15f} Eh, {} macro steps, max |g| {:.3e}",
                     backend, result.energy, result.iterations,
                     result.gradient_max);
        for (const auto& root : result.roots) {
          msg::println(
              "irrep {} root {} energy {:.15f} Eh, {} Kramers members at "
              "{:.3f}",
              root.level.target.irrep, root.sector_root, root.energy,
              root.level.multiplicity, root.level.member_weight);
        }
      }
      return result.Converged();
    };
    if (backend == "stp") {
      converged = solve(MCSCFSTP<Group, RequireTimeReversal>{});
    } else if (backend == "fci") {
      converged = solve(MCSCFFCI<Group, RequireTimeReversal>{});
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
    } else {
      const std::filesystem::path directory(argv[3]);
      const auto shared = (directory / "mps").string();
      const auto local = (directory / std::to_string(context.Rank())).string();
      context.Validate([&] {
        if (!context.Rank()) {
          ArrayRequire(std::filesystem::create_directories(directory),
                       ArrayErrorCode::kLayout);
          ArrayRequire(std::filesystem::create_directory(shared),
                       ArrayErrorCode::kLayout);
        }
      });
      context.Validate([&] {
        ArrayRequire(std::filesystem::create_directory(local),
                     ArrayErrorCode::kLayout);
      });
      constexpr std::array<block2::ubond_t, 4> bonds{8, 8, 8, 8};
      DMRGSolver<block2::ElemOpTypes::SGF, std::complex<double>> dmrg(
          local, mol.GetAllocator(), mol.MaxMemoryBytes(),
          {.stack_bytes = 32UZ << 20,
           .bond_dimension = 8,
           .sweeps = 4,
           .davidson_tolerance = 1e-12,
           .bond_dimensions = bonds,
           .two_site_only = true,
           .mps_directory = shared},
          &context);
      converged = solve(MCSCFDMRG<Group, RequireTimeReversal>{dmrg});
#endif
    }
  } catch (const std::exception& failure) {
    msg::println<0>(stderr, "rank {}: {}", context.Rank(), failure.what());
  }
  context.Close();
  runtime.Shutdown();
  return converged ? 0 : 1;
}
