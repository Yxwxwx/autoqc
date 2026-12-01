#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <string_view>

#include "mcscf/mcscf.hpp"
#include "mol/mole_builder.hpp"
#include "scf/rhf.hpp"
#include "scf/symmetry.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"

int main(int argc, char** argv) {
  using namespace autoqc;
  using Group = PointGroupTable<PointGroup::kD2h>;
  constexpr auto ag = Group::kIdentity;
  // The odd sigma orbital changes sign under the z reflection.
  constexpr std::uint16_t b1u = 4;
  constexpr auto targets = States(ag, b1u).Weights(std::array{3., 1.});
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
                                  .node_memory_bytes = 256UZ << 20}},
      &argc, &argv);
  ExecutionContext context(runtime);
  bool converged = false;
  try {
    const auto mol = Mole::Create()
                         .Atom("H", 0., 0., -.45)
                         .Atom("H", 0., 0., .45)
                         .Basis("cc-pvdz")
                         .MaxMemory(96)
                         .Build();
    const auto h = Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                               SameSpeciesCoulomb<ElectronSpecies>{},
                               ClampedNucleiEnergy{}};
    RHF rhf(mol);
    rhf.WithBackend(GtoBackend::kLibcint);
    const auto hf =
        Method<decltype(h), RhfWaveFunction, SymmetrySpec<Group>>::Bind(h, rhf);
    const auto reference = hf.Run(context);
    context.Require(reference.Report().converged, ArrayErrorCode::kNumeric);
    const auto labels = reference.PointGroupState().Irreps(0);
    const auto energies = reference.Energies();
    const auto occupations = reference.Occupations();
    std::array active{labels.size(), labels.size()};
    for (auto i = 0UZ; i < labels.size(); ++i) {
      if (labels[i] == ag && occupations[i] == 2.) {
        active[0] = i;
      }
      if (labels[i] == b1u &&
          (active[1] == labels.size() || energies[i] < energies[active[1]])) {
        active[1] = i;
      }
    }
    context.Require(active[0] < labels.size() && active[1] < labels.size(),
                    ArrayErrorCode::kLayout);
    const MCSCFOptions options{.integrals = GtoBackend::kLibcint};
    const auto solve = [&](auto solver) {
      const MCSCF mc(hf, reference, MCSCFOrbitals{active}, solver);
      const auto result = mc.Run(context, targets, algorithm, options);
      if (!context.Rank()) {
        msg::println("D2h total {:.15f} Eh, {} macro steps, max |g| {:.3e}, {}",
                     result.energy, result.iterations, result.gradient_max,
                     backend);
        if (algorithm == MCSCFAlgorithm::kWMK) {
          msg::println(
              "WMK {} micro steps, {} active solves, {} Hessian updates",
              result.wmk.microsteps, result.wmk.solves, result.wmk.updates);
        }
        for (const auto& root : result.roots) {
          msg::println("irrep {} root {} energy {:.15f} Eh",
                       root.level.target.irrep, root.sector_root, root.energy);
        }
      }
      return result.Converged();
    };
    if (backend == "stp") {
      converged = solve(MCSCFSTP<Group>{});
    } else if (backend == "fci") {
      converged = solve(MCSCFFCI<Group>{});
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
      DMRGSolver<> dmrg(local, mol.GetAllocator(), mol.MaxMemoryBytes(),
                        {.stack_bytes = 32UZ << 20,
                         .bond_dimension = 8,
                         .sweeps = 4,
                         .davidson_tolerance = 1e-12,
                         .bond_dimensions = bonds,
                         .two_site_only = true,
                         .mps_directory = shared},
                        &context);
      converged = solve(MCSCFDMRG<Group>{dmrg});
#endif
    }
  } catch (const std::exception& failure) {
    msg::println<0>(stderr, "rank {}: {}", context.Rank(), failure.what());
  }
  context.Close();
  runtime.Shutdown();
  return converged ? 0 : 1;
}
