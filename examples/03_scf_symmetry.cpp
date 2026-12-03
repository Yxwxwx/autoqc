// Point-group symmetry-adapted SCF (H2O / cc-pVDZ in C2v).
// Binds Hamiltonian + WaveFunction + SymmetrySpec<PointGroupTable<kC2v>> at
// compile time and prints symmetry-labeled canonical MOs.

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "scf/composition.hpp"
#include "scf/rhf.hpp"
#include "scf/symmetry.hpp"
#include "utils/msg.hpp"
#include "utils/point_group.hpp"
#include "wavefunction.hpp"

int main() {
  using namespace autoqc;

  // Water aligned with the standard C2v axes (C2 along z, molecular plane yz).
  constexpr auto spec = Mole::Create()
                            .Atom("O", 0.0, 0.0, 0.0)
                            .Atom("H", 0.0, 0.757, 0.587)
                            .Atom("H", 0.0, -0.757, 0.587)
                            .Angstrom()
                            .Basis("cc-pvdz")
                            .MaxMemory(256);
  const auto mol = spec.Build();

  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  using C2v = SymmetrySpec<PointGroupTable<PointGroup::kC2v>>;

  const RHF mf(mol);
  const auto scf = Method<decltype(h), RhfWaveFunction, C2v>::Bind(h, mf);
  const auto res = scf.Run();

  msg::println("H2O / cc-pVDZ (C2v) RHF = {:.12f} Eh  (metric defect {:.2e})",
               res.Report().energy, res.Report().point_group.metric_error);

  const auto irreps = res.PointGroupState().Irreps(0);
  const auto eps = res.Energies();
  const auto occ = res.Occupations();
  for (std::size_t i = 0; i < eps.size(); ++i) {
    if (occ[i] > 0.0) {
      msg::println("  MO {:2d}  irrep={}  occ={:.0f}  eps={:+.6f} Eh", i,
                   irreps[i], occ[i], eps[i]);
    }
  }
}
