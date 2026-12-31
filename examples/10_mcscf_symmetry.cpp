// Point-group state-averaged CASSCF (H2 / cc-pVDZ CAS(2,2) in D2h).
// Averages Ag (weight 3) and B1u (weight 1) using the second-order WMK solver.

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>

#include "hamiltonian.hpp"
#include "mcscf/mcscf.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/rhf.hpp"
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "wavefunction.hpp"

namespace autoqc {
static void RunMCSCFSymmetryExample() {
  Runtime runtime;
  ExecutionContext ctx(runtime);

  using D2h = PointGroupTable<PointGroup::kD2h>;
  constexpr std::uint16_t kAg = D2h::kIdentity;
  constexpr std::uint16_t kB1u = 4;  // odd sigma_u orbital

  constexpr auto mol_plan = Mole::Create()
                                .Atom("H", 0.0, 0.0, -0.45)
                                .Atom("H", 0.0, 0.0, 0.45)
                                .Angstrom()
                                .Basis("cc-pvdz")
                                .MaxMemory(128)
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

  // Pick HOMO (Ag) and lowest B1u virtual as the CAS(2,2) active space.
  const auto irreps = ref.PointGroupState().Irreps(0);
  std::array<std::size_t, 2> active{0, 0};
  for (std::size_t i = 0; i < irreps.size(); ++i) {
    if (irreps[i] == kB1u) {
      active[1] = i;
      break;
    }
  }

  constexpr auto targets = States(kAg, kB1u).Weights(std::array{3.0, 1.0});
  const CASSCF mc(hf, ref, MCSCFOrbitals{active});
  const auto res = mc.Run(ctx, targets, MCSCFAlgorithm::kWMK,
                          MCSCFOptions{.integrals = GtoBackend::kLibcint});

  msg::println(
      "H2 / cc-pVDZ D2h SA-CASSCF: E_avg = {:.12f} Eh ({} cycles, |g|={:.2e})",
      res.energy, res.iterations, res.gradient_max);
  for (const auto& root : res.roots) {
    msg::println("  irrep={}  root={}  E = {:.12f} Eh", root.level.target.irrep,
                 root.sector_root, root.energy);
  }

  ctx.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

int main() try {
  const auto run = &autoqc::RunMCSCFSymmetryExample;
  run();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
} catch (...) {
  autoqc::msg::ReportError("Unexpected non-standard exception");
  return 1;
}
