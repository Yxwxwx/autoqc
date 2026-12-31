// CASCI with AutoQC's native C++ block2 DMRG solver (SU2 + D2h symmetry).
// Runs N2 / sto-3g CAS(6e, 6o) using an explicit sweep schedule.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <span>

#include "ci/casci.hpp"
#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/rhf.hpp"
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "wavefunction.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include "ci/dmrg.hpp"
#endif

namespace autoqc {
static void RunCASCIDMRGExample() {
#if !defined(AUTOQC_USE_BLOCK2) || !AUTOQC_USE_BLOCK2
  msg::println("Build AutoQC with -DAUTOQC_ENABLE_BLOCK2=ON to run DMRG.");
  return;
#else
  Runtime runtime;
  ExecutionContext ctx(runtime);

  using D2h = PointGroupTable<PointGroup::kD2h>;
  constexpr auto mol_plan = Mole::Create()
                                .Atom("N", 0.0, 0.0, -0.55)
                                .Atom("N", 0.0, 0.0, 0.55)
                                .Angstrom()
                                .Basis("sto-3g")
                                .MaxMemory(512)
                                .Prepare();
  const auto mol = mol_plan.Build();
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  RHF rhf(mol);
  rhf.WithBackend(GtoBackend::kLibcint);
  const auto hf =
      Method<decltype(h), RhfWaveFunction, SymmetrySpec<D2h>>::Bind(h, rhf);
  const auto ref = hf.Run(ctx);

  std::array<std::size_t, 10> order{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::ranges::sort(order, [&](auto a, auto b) {
    return ref.Energies()[a] < ref.Energies()[b];
  });
  const std::span<const std::size_t> kInactive(order.data(), 4);
  const std::span<const std::size_t> kActive(order.data() + 4, 6);
  const auto all_irreps = ref.PointGroupState().Irreps(0);
  std::array<std::uint16_t, 6> active_irreps{};
  for (std::size_t i = 0; i < 6; ++i) {
    active_irreps[i] = all_irreps[kActive[i]];
  }

  const auto scratch =
      std::filesystem::temp_directory_path() / "autoqc_example_dmrg_n2";
  std::filesystem::remove_all(scratch);
  std::filesystem::create_directories(scratch);

  constexpr std::array<block2::ubond_t, 4> kBonds{32, 64, 128, 128};
  constexpr std::array<double, 4> kNoises{1e-4, 1e-5, 1e-6, 0.0};
  constexpr std::array<double, 4> kDavid{1e-6, 1e-7, 1e-8, 1e-10};

  std::array<double, 1> energy{};
  {
    // Destroy DMRGSolver before closing ExecutionContext.
    DMRGSolver<> dmrg(scratch.string(), mol.GetAllocator(),
                      mol.MaxMemoryBytes(),
                      DMRGOptions{.stack_bytes = 64UZ << 20,
                                  .bond_dimension = 128,
                                  .sweeps = 8,
                                  .twice_spin = 0,
                                  .bond_dimensions = kBonds,
                                  .noises = kNoises,
                                  .davidson_thresholds = kDavid},
                      &ctx);

    const CASCI casci(hf, ref, CASCIOrbitals{kActive, kInactive});
    casci.WithHamiltonian<SymmetrySpec<D2h>>(ctx, [&](auto h_ci) {
      dmrg.SolveInto(
          h_ci, energy,
          DMRGSector{.site_irreps = active_irreps, .irrep = D2h::kIdentity});
    });
  }

  msg::println("N2 / sto-3g CAS(6,6) D2h SU2-DMRG: E = {:.12f} Eh", energy[0]);

  std::filesystem::remove_all(scratch);
  ctx.Close();
  runtime.Shutdown();
#endif
}
}  // namespace autoqc

int main() try {
  autoqc::RunCASCIDMRGExample();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
}
