// Relativistic Kramers SA-CASSCF under double point group D2h*.
// Uses X2C1e spinors and RequireTimeReversal to average the E1g (weight 3)
// and E1u (weight 1) Kramers doublets of H2+ / cc-pVDZ.

#include <array>
#include <cstddef>
#include <exception>

#include "hamiltonian.hpp"
#include "mcscf/mcscf.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/guess.hpp"
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/double_group.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "wavefunction.hpp"

namespace autoqc {
static void RunMCSCFRelativisticExample() {
  Runtime runtime;
  ExecutionContext ctx(runtime);

  using D2hStar = DoublePointGroupTable<PointGroup::kD2h>;
  using DoubleSym =
      SymmetrySpec<D2hStar, NoSpinRestriction, RequireTimeReversal>;
  constexpr auto kE1g = D2hStar::kBaseOrder;
  constexpr auto kE1u = kE1g + 1;

  constexpr auto mol_plan = Mole::Create()
                                .Atom("H", 0.0, 0.0, -0.45)
                                .Atom("H", 0.0, 0.0, 0.45)
                                .Angstrom()
                                .Basis("cc-pvdz")
                                .MaxMemory(256)
                                .Prepare();
  const auto mol = mol_plan.Build();
  constexpr X2COneBodyOptions kX2C{.uncontract = false};
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<kX2C>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  X2CHF x2c(mol);
  x2c.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto hf = Method<decltype(h), GhfWaveFunction, DoubleSym>::Bind(h, x2c);
  const auto ref = hf.Run(ctx);

  // Pick the lowest E1g and E1u Kramers pairs (4 active spinors).
  const auto sym = ref.PointGroupState();
  const auto lowest_pair = [&](auto irrep) {
    for (std::size_t i = 0; i < ref.Energies().size(); ++i) {
      if (sym.Active(i) && sym.Label(i).irrep == irrep &&
          sym.Label(i).row == 0) {
        return i;
      }
    }
    return std::size_t{0};
  };
  const auto g = lowest_pair(kE1g), u = lowest_pair(kE1u);
  const std::array active{g, sym.KramersPartner(g).first, u,
                          sym.KramersPartner(u).first};

  // Optimize H2+ (1 electron) in the same 2C X2C1e Hamiltonian frame.
  constexpr auto targets = States(kE1g, kE1u).Weights(std::array{3.0, 1.0});
  const CASSCF mc(hf, ref, MCSCFOrbitals{active});
  const auto res = mc.Run(ctx, targets, MCSCFAlgorithm::kWMK,
                          MCSCFOptions{.integrals = GtoBackend::kLibcint,
                                       .fixed_projector_electrons = 1});

  msg::println(
      "H2+ / cc-pVDZ X2C1e D2h* SA-CASSCF: E_avg = {:.12f} Eh ({} cycles)",
      res.energy, res.iterations);
  for (const auto& root : res.roots) {
    msg::println("  irrep={}  E = {:.12f} Eh  (Kramers mult={})",
                 root.level.target.irrep, root.energy, root.level.multiplicity);
  }

  ctx.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

int main() try {
  const auto run = &autoqc::RunMCSCFRelativisticExample;
  run();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
} catch (...) {
  autoqc::msg::ReportError("Unexpected non-standard exception");
  return 1;
}
