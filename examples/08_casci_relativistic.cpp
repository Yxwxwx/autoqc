// Relativistic spinor CASCI under double-group symmetry (D2h* + Kramers):
//   1. 2-component X2C1e spinors in D2h* (gerade bosonic sector)
//   2. 4-component Dirac-Coulomb positive-energy spinors

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>

#include "ci/casci.hpp"
#include "ci/double_group_space.hpp"
#include "ci/fcisolver.hpp"
#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/dhf.hpp"
#include "scf/guess.hpp"
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/double_group.hpp"
#include "utils/eigensolver.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "wavefunction.hpp"

namespace autoqc {
static void RunCASCIRelativisticExample() {
  Runtime runtime;
  ExecutionContext ctx(runtime);

  constexpr auto mol_plan = Mole::Create()
                                .Atom("H", 0.0, 0.0, -0.7)
                                .Atom("H", 0.0, 0.0, 0.7)
                                .Bohr()
                                .Basis("sto-3g")
                                .MaxMemory(128)
                                .Prepare();
  const auto mol = mol_plan.Build();
  const CILocalBackend backend{mol, ctx.MemoryLimit()};
  EigenSolverOptions eig{};
  eig.nroots = 1;

  // 1. 2-component X2C1e with D2h* double group + Kramers time-reversal.
  using D2hStar = DoublePointGroupTable<PointGroup::kD2h>;
  using DoubleSym =
      SymmetrySpec<D2hStar, NoSpinRestriction, RequireTimeReversal>;
  const auto h_x2c =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  X2CHF x2c(mol);
  x2c.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto hf_2c =
      Method<decltype(h_x2c), GhfWaveFunction, DoubleSym>::Bind(h_x2c, x2c);
  const auto ref_2c = hf_2c.Run(ctx);

  // Pair each Kramers doublet (row=0 orbital followed by its Kramers partner).
  const auto sym = ref_2c.PointGroupState();
  std::array<std::size_t, 4> active_2c{};
  std::array<std::uint16_t, 2> doublets{};
  std::size_t pair = 0;
  for (std::size_t i = 0; i < ref_2c.Energies().size(); ++i) {
    if (sym.Active(i) && sym.Label(i).row == 0) {
      active_2c[2 * pair] = i;
      active_2c[2 * pair + 1] = sym.KramersPartner(i).first;
      doublets[pair++] = sym.Label(i).irrep;
    }
  }
  const CASCI cas_2c(hf_2c, ref_2c, CASCIOrbitals{active_2c});
  cas_2c.WithFCISolver<SymmetrySpec<D2hStar>>(ctx, [&](const auto& solver) {
    constexpr std::array<std::size_t, 1> kWidths{4};
    auto op =
        solver.Prepare(kWidths, CIDoubleGroupSelection{doublets, 0}, {}, &ctx);
    WithCISTPEigenstates(
        op, backend, ctx, eig, [&](auto& s, auto, auto e, auto) {
          msg::println("H2 / sto-3g X2C1e D2h* Ag (dim={}): E = {:.12f} Eh",
                       s.DistributedSpace().Dimension(), e[0]);
        });
  });

  // 2. 4-component Dirac-Coulomb no-pair CASCI (positive-energy spinors).
  const auto h_dc =
      Hamiltonian{OneBody<ElectronSpecies, DiracModel<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  DHF<> dhf(mol);
  dhf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto hf_4c = Method<decltype(h_dc), GhfWaveFunction>::Bind(h_dc, dhf);
  const auto ref_4c = hf_4c.Run(ctx);

  // Positive-energy spinors start after the 4 negative-energy spinors.
  constexpr std::array<std::size_t, 4> kPosSpinors{4, 5, 6, 7};
  const CASCI cas_4c(hf_4c, ref_4c, CASCIOrbitals{kPosSpinors});
  cas_4c.WithFCISolver(ctx, [&](const auto& solver) {
    constexpr std::array<std::size_t, 2> kWidths{2, 2};
    auto op = solver.Prepare(kWidths, {}, &ctx);
    WithCISTPEigenstates(
        op, backend, ctx, eig, [&](auto& s, auto, auto e, auto) {
          msg::println("H2 / sto-3g 4c-DC C1     (dim={}): E = {:.12f} Eh",
                       s.DistributedSpace().Dimension(), e[0]);
        });
  });

  ctx.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

int main() try {
  autoqc::RunCASCIRelativisticExample();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
}
