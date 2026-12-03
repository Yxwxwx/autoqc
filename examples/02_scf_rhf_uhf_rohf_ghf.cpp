// Non-relativistic Hartree-Fock flavors: RHF, ROHF, UHF, and GHF.
// Shows default mdgint integrals, spin multiplicity selection, and SCF
// internal stability analysis on closed-shell H2O and triplet O2.

#include "mol/mole_builder.hpp"
#include "scf/ghf.hpp"
#include "scf/newton.hpp"
#include "scf/rhf.hpp"
#include "scf/rohf.hpp"
#include "scf/uhf.hpp"
#include "utils/msg.hpp"

int main() {
  using namespace autoqc;

  // 1. Closed-shell RHF + internal stability check on H2O / cc-pVDZ.
  constexpr auto h2o_spec = Mole::Create()
                                .Atom("O", 0.0, 0.0, 0.0)
                                .Atom("H", 0.0, 0.757, 0.587)
                                .Atom("H", 0.0, -0.757, 0.587)
                                .Angstrom()
                                .Basis("cc-pvdz")
                                .MaxMemory(256);
  const auto h2o = h2o_spec.Build();
  const RHF rhf(h2o);
  const auto r_res = rhf.Run();
  const auto stab = rhf.Stability();

  msg::println(
      "H2O / cc-pVDZ RHF  : E = {:.12f} Eh  (|g|={:.2e}, min curv={:.4f})",
      r_res.Report().energy, r_res.Report().gradient_norm,
      stab.step.stability.root.value);

  // 2. Open-shell triplet O2 / sto-3g with ROHF, UHF, and complex GHF.
  constexpr auto o2_spec = Mole::Create()
                               .Atom("O", 0.0, 0.0, -0.6035)
                               .Atom("O", 0.0, 0.0, 0.6035)
                               .Angstrom()
                               .Basis("sto-3g")
                               .MaxMemory(128);
  const auto o2 = o2_spec.Build();

  ROHF rohf(o2);
  rohf.WithSpin(2);
  const auto ro_res = rohf.Run();

  UHF uhf(o2);
  uhf.WithSpin(2);
  const auto u_res = uhf.Run();

  GHF ghf(o2);
  ghf.WithInitialSpinMixing(0.2);
  const auto g_res = ghf.Run();

  msg::println("O2  / sto-3g  ROHF : E = {:.12f} Eh  (iters={})",
               ro_res.Report().energy, ro_res.Report().iterations);
  msg::println("O2  / sto-3g  UHF  : E = {:.12f} Eh  (iters={})",
               u_res.Report().energy, u_res.Report().iterations);
  msg::println("O2  / sto-3g  GHF  : E = {:.12f} Eh  (iters={})",
               g_res.Report().energy, g_res.Report().iterations);
}
