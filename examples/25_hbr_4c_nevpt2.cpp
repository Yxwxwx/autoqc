// Four-component relativistic multi-reference pipeline on HBr:
// Density-fitted Dirac-Coulomb DHF -> atomic AVAS(H 1s, Br 4p) ->
// second-order WMK CASSCF -> relativistic spinor FIC-NEVPT2.

#include <exception>

#include "mcscf/mcscf.hpp"
#include "mol/mole.hpp"
#include "nevpt2/nevpt2.hpp"
#include "orbitals/prepared.hpp"
#include "scf/dhf.hpp"
#include "utils/msg.hpp"

namespace autoqc {
static void RunHBrExample() {
  constexpr auto mol = Mole::Create()
                           .Atom("H", 0, 0, 0)
                           .Atom("Br", 0, 0, 2.673)
                           .Bohr()
                           .Basis("cc-pvtz")
                           .MaxMemory(8400);

  auto mf = DHF(mol).DensityFit("cc-pvtz-jkfit");
  const auto ref = mf.Run();
  msg::println("DHF {:.12f} Eh", ref.Report().energy);

  const auto active = AVAS(mf, {"H 1s", "Br 4p"});
  msg::println("AVAS CAS({}e, {} spinors)", active.Selection().active_electrons,
               active.Selection().active_orbitals);
  auto mc = CASSCF(mf, active);
  const auto& cas = mc.Run(WMK{});
  msg::println("WMK CASSCF {:.12f} Eh ({} macrosteps)", cas.energy,
               cas.iterations);

  const auto pt = NEVPT2(mc).Run(FIC{});
  msg::println("FIC-NEVPT2 {:.12f} Eh", pt.total_energies.Span().front());
}
}  // namespace autoqc

int main() try {
  const auto run = &autoqc::RunHBrExample;
  run();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
} catch (...) {
  autoqc::msg::ReportError("Unexpected non-standard exception");
  return 1;
}
