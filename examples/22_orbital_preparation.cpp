#include "mol/mole_builder.hpp"
#include "orbitals/prepared.hpp"
#include "scf/rhf.hpp"
#include "scf/x2chf.hpp"
#include "utils/msg.hpp"

int main() {
  using namespace autoqc;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(64)
                       .Build();
  auto rhf = RHF(mol);
  rhf.WithInitialGuess(InitialGuessKind::kCore);
  const auto scalar_ref = rhf.Run();
  const auto spatial = AVAS(rhf, scalar_ref, {"H 1s"}, {.canonicalize = false});
  const auto spatial_local =
      SplitPM(spatial, {.split_low = .1,
                        .split_high = 1.9,
                        .split_units = SplitUnits::kOccupation});
  msg::println("Spatial CAS({}, {})  PM objective {:.10f}",
               spatial_local.Selection().active_electrons,
               spatial_local.Selection().active_orbitals,
               spatial_local.Localization()->objective);

  auto x2c = X2CHF(mol);
  x2c.WithInitialGuess(InitialGuessKind::kCore);
  constexpr X2COneBodyOptions kX2C{.uncontract = false};
  const auto spinor_ref = x2c.Run(X2C1e<kX2C>{});
  const auto spinor = AVAS(x2c, spinor_ref, {"H 1s"}, {.canonicalize = false});
  const auto spinor_local = SplitPM(spinor);
  msg::println("Spinor CAS({}, {})  PM objective {:.10f}",
               spinor_local.Selection().active_electrons,
               spinor_local.Selection().active_orbitals,
               spinor_local.Localization()->objective);
}
