// Single-reference correlation: build-time Wick-generated MP2 and CCSD.
// Demonstrates CorrelatedReference + frozen core for closed-shell RHF
// (RMP2 / RCCSD) and open-shell triplet O2 (ROHF-MP2 / UMP2 / UCCSD).

#include "cc/cc.hpp"
#include "mol/mole_builder.hpp"
#include "mp/mp.hpp"
#include "scf/rhf.hpp"
#include "scf/rohf.hpp"
#include "scf/uhf.hpp"
#include "utils/msg.hpp"

int main() {
  using namespace autoqc;

  // 1. Closed-shell H2O / cc-pVDZ: RHF -> RMP2 and RCCSD (freeze O 1s).
  constexpr auto h2o_spec = Mole::Create()
                                .Atom("O", 0.0, 0.0, 0.0)
                                .Atom("H", 0.0, 0.757, 0.587)
                                .Atom("H", 0.0, -0.757, 0.587)
                                .Angstrom()
                                .Basis("cc-pvdz")
                                .MaxMemory(512);
  const auto h2o = h2o_spec.Build();
  const RHF rhf(h2o);
  const auto r_scf = rhf.Run();
  const auto r_ref = CorrelatedReference(rhf, r_scf);

  const auto rmp2 = MP2(r_ref).WithFrozenCore(1).Run();
  const auto rccsd = CCSD(r_ref).WithFrozenCore(1).Run();

  msg::println("H2O / cc-pVDZ (1 frozen core):");
  msg::println("  RHF   = {:.12f} Eh", r_scf.Report().energy);
  msg::println("  RMP2  = {:.12f} Eh  (Ecorr = {:+.10f})", rmp2.TotalEnergy(),
               rmp2.CorrelationEnergy());
  msg::println("  RCCSD = {:.12f} Eh  (Ecorr = {:+.10f}, converged={})",
               rccsd.TotalEnergy(), rccsd.CorrelationEnergy(),
               rccsd.Converged());

  // 2. Open-shell triplet O2 / sto-3g: ROHF-MP2 (with singles) and UMP2/UCCSD.
  constexpr auto o2_spec = Mole::Create()
                               .Atom("O", 0.0, 0.0, -0.6035)
                               .Atom("O", 0.0, 0.0, 0.6035)
                               .Angstrom()
                               .Basis("sto-3g")
                               .MaxMemory(256);
  const auto o2 = o2_spec.Build();

  ROHF rohf(o2);
  rohf.WithSpin(2);
  const auto ro_ref = CorrelatedReference(rohf, rohf.Run());
  const auto rom2 = MP2(ro_ref).WithFrozenCore(2).Run();

  UHF uhf(o2);
  uhf.WithSpin(2);
  const auto u_ref = CorrelatedReference(uhf, uhf.Run());
  const auto ump2 = MP2(u_ref).WithFrozenCore(2).Run();
  const auto uccsd = CCSD(u_ref).WithFrozenCore(2).Run();

  msg::println("O2  / sto-3g triplet (2 frozen core):");
  msg::println("  ROHF-MP2 = {:.12f} Eh  (Ecorr = {:+.10f})",
               rom2.TotalEnergy(), rom2.CorrelationEnergy());
  msg::println("  UMP2     = {:.12f} Eh  (Ecorr = {:+.10f})",
               ump2.TotalEnergy(), ump2.CorrelationEnergy());
  msg::println("  UCCSD    = {:.12f} Eh  (Ecorr = {:+.10f}, converged={})",
               uccsd.TotalEnergy(), uccsd.CorrelationEnergy(),
               uccsd.Converged());
}
