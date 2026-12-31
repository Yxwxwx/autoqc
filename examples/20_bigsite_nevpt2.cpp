// Spin-free uncontracted BigSite-NEVPT2 and BigSite-MRCISD(+Q) on water.
#include <array>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <string_view>

#include "ci/dmrg.hpp"
#include "ic/dmrg_reference.hpp"
#include "ic/spaces.hpp"
#include "mcscf/mcscf.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "mrci/mps.hpp"
#include "mrci/mps_checkpoint.hpp"
#include "nevpt2/uncontracted.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/storage.hpp"

namespace autoqc {

static void RunBigSiteExample() {
  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_DMRG_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 4,
                                  .node_threads = 8,
                                  .node_memory_bytes = 4UZ << 30}});
  ExecutionContext context(runtime);
  constexpr auto mol_plan = Mole::Create()
                                .Atom("O", 0., 0., 0.)
                                .Atom("H", .758, 0., .504)
                                .Atom("H", -.746, .1, .514)
                                .Angstrom()
                                .Basis("sto-3g")
                                .MaxMemory(512)
                                .Prepare();
  const auto mol = mol_plan.Build();
  RHF hf(mol);
  hf.WithBackend(GtoBackend::kLibcint);
  const auto scf = hf.Run(context);

  const auto* work_directory = std::getenv("AUTOQC_DMRG_SCRATCH");
  context.Require(work_directory && work_directory[0] != '\0',
                  ArrayErrorCode::kLayout);
  const std::filesystem::path scratch(work_directory);
  const auto shared = scratch / "mps";
  const auto local = scratch / std::to_string(context.Rank());
  context.Validate([&] {
    if (context.Rank() == 0) {
      ArrayRequire(std::filesystem::create_directory(scratch));
      std::filesystem::create_directory(shared);
    }
  });
  context.Validate([&] { std::filesystem::create_directory(local); });

  {
    const auto shared_path = shared.string();
    const auto local_path = local.string();
    constexpr std::array<block2::ubond_t, 4> bonds{16, 32, 32, 32};
    constexpr std::array noises{0., 0., 0., 0.};
    DMRGSolver solver(local_path, mol.GetAllocator(), mol.MaxMemoryBytes(),
                      {.stack_bytes = 64UZ << 20,
                       .bond_dimension = 32,
                       .sweeps = 12,
                       .energy_tolerance = 1e-13,
                       .davidson_tolerance = 1e-24,
                       .bond_dimensions = bonds,
                       .noises = noises,
                       .two_site_only = true,
                       .mps_directory = shared_path},
                      &context);

    constexpr std::array active{3UZ, 4UZ, 5UZ};
    constexpr std::array inactive{0UZ, 1UZ, 2UZ};
    const DMRGSCF dmrg(hf, scf, MCSCFOrbitals{active, inactive}, solver);
    const auto cas =
        dmrg.Run(context, States(Root(0, 0, 0)), MCSCFAlgorithm::kWMK,
                 {.integrals = GtoBackend::kLibcint});
    const auto ref = DMRGReference(solver, cas);
    {
      const BigSiteNEVPT2 correction(hf, ref);
      const auto prepared = correction.Prepare(
          context, {.integral_backend = GtoBackend::kLibcint});
      const auto result = prepared.Run(context);
      context.Require(result.preparation_rdm.native_rank_requests[3] == 0 &&
                          result.preparation_rdm.native_rank_requests[4] == 0 &&
                          result.iteration_npdm_sweeps == 0,
                      ArrayErrorCode::kBackend);
      if (context.Rank() == 0) {
        msg::println("DMRG-SCF {:.12f} Eh", cas.energy);
        msg::println("{} {:.12f} Eh", result.MethodLabel(),
                     result.total_energies.Data()[0]);
        for (auto c = 0UZ; c < kICExternalSectors.size(); ++c) {
          const auto& data = result.sectors[c];
          msg::println("{} W={:.12f} Eh, |residual|={:.3e}",
                       ICSectorName(kICExternalSectors[c]),
                       std::real(data.coupling.Data()[0]),
                       data.columns.Data()[0].global_residual);
        }
      }
    }

    const BigSiteMRCISD ci(hf, ref);
    const BigSiteMRCISDOptions options{.roots = 2,
                                       .integral_backend = GtoBackend::kLibcint,
                                       .solver = {.bond_dimension = 64}};
    const auto result = [&] {
#if defined(AUTOQC_USE_HDF5)
      const auto* input = std::getenv("AUTOQC_MRCI_RESTART");
      const bool save = std::getenv("AUTOQC_MRCI_SAVE") != nullptr;
      if (input || save) {
        const bool shared_checkpoint = context.Size() > 1;
        const auto allocator = mol.GetAllocator();
        ScratchSession files(
            context, allocator, scratch.string(), "mrci", "checkpoints",
            {.scope = shared_checkpoint ? StorageScope::kShared
                                        : StorageScope::kSerial,
             .shared_path = shared_checkpoint});
        auto solved = [&] {
          if (input) {
            const auto prior = MRCIMPSCheckpoint::Load(files, allocator, input);
            return ci.Restart(context, prior, options);
          }
          return ci.Run(context, options);
        }();
        if (save) {
          const auto path =
              MRCIMPSCheckpoint::Save(files, allocator, solved.states);
          if (context.Rank() == 0) {
            msg::println("MRCISD checkpoint {}", path.View());
          }
        }
        files.Finish(true);
        return solved;
      }
#endif
      return ci.Run(context, options);
    }();
    context.Require(result.preparation_rdm.native_rank_requests[3] == 0 &&
                        result.preparation_rdm.native_rank_requests[4] == 0 &&
                        result.iteration_npdm_sweeps == 0 &&
                        result.states.Roots() == 2,
                    ArrayErrorCode::kBackend);
    if (context.Rank() == 0) {
      for (auto i = 0UZ; i < result.roots.Size(); ++i) {
        const auto& root = result.roots.Data()[i];
        msg::println(
            "{} root {} E={:.12f} E+Q={:.12f} E+Qr={:.12f} "
            "wCAS={:.6f} |residual|={:.3e}",
            result.MethodLabel(), i, root.energy, root.energy_q, root.energy_qr,
            root.cas_weight, root.projected_residual);
      }
    }
  }

  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc

int main() {
  // Keep the exception boundary separate from native solver instantiations.
  const auto run = &autoqc::RunBigSiteExample;
  try {
    run();
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    const std::array<std::string_view, 3> parts{"AutoQC: ", error.what(), "\n"};
    for (const auto part : parts) {
      if (autoqc::msg::write(stderr, part) != part.size()) {
        break;
      }
    }
    return EXIT_FAILURE;
  } catch (...) {
    return EXIT_FAILURE;
  }
}
