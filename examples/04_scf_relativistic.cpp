// Relativistic Hartree-Fock hierarchy via type-safe Hamiltonian composition:
//   1. Non-relativistic RHF (reference)
//   2. SFX2C1e  (1-component spin-free exact two-component)
//   3. X2C1e    (2-component spinor with 1e spin-orbit coupling)
//   4. X2CAMF   (2-component spinor with atomic mean-field 2e SOC)
//   5. 4c-DHF   (4-component Dirac-Coulomb-Breit with SMH optimizer)

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "scf/composition.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/rhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2camf.hpp"
#include "scf/x2chf.hpp"
#include "utils/msg.hpp"
#include "wavefunction.hpp"

int main() {
  using namespace autoqc;

  constexpr auto spec = Mole::Create()
                            .Atom("H", 0.0, 0.0, 0.0)
                            .Atom("F", 0.0, 0.0, 0.917)
                            .Angstrom()
                            .Basis("sto-3g")
                            .MaxMemory(128);
  const auto mol = spec.Build();

  // 1. Non-relativistic RHF
  const RHF rhf(mol);
  const auto e_nr = rhf.Run().Report().energy;

  // 2. Spin-free X2C1e (1-component spatial orbitals)
  const auto h_sf =
      Hamiltonian{OneBody<ElectronSpecies, SFX2C1e<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  const auto e_sf = Method<decltype(h_sf), RhfWaveFunction>::Bind(h_sf, rhf)
                        .Run()
                        .Report()
                        .energy;

  // 3. 2-component spinor X2C1e and X2CAMF
  X2CHF x2c(mol);
  x2c.WithBackend(GtoBackend::kLibcint);

  const auto h_x2c1e =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  const auto e_x2c1e =
      Method<decltype(h_x2c1e), GhfWaveFunction>::Bind(h_x2c1e, x2c)
          .Run()
          .Report()
          .energy;

  const auto h_x2camf =
      Hamiltonian{OneBody<ElectronSpecies, X2CAMF<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  const auto e_x2camf =
      Method<decltype(h_x2camf), GhfWaveFunction>::Bind(h_x2camf, x2c)
          .Run()
          .Report()
          .energy;

  // 4. 4-component Dirac-Coulomb-Breit (DCB-DHF)
  constexpr DiracOptions dcb{.interaction = DiracInteraction::kBreit};
  const auto h_dcb = Hamiltonian{OneBody<ElectronSpecies, DiracModel<>>{},
                                 SameSpeciesCoulomb<ElectronSpecies>{},
                                 BreitInteraction{}, ClampedNucleiEnergy{}};
  DHF<dcb> dhf(mol);
  dhf.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto e_dcb = Method<decltype(h_dcb), GhfWaveFunction>::Bind(h_dcb, dhf)
                         .RunWithSMH(SMHMicroOptions{}, 0)
                         .Report()
                         .energy;

  msg::println("HF / sto-3g relativistic hierarchy:");
  msg::println("  NR-RHF   = {:.12f} Eh", e_nr);
  msg::println("  SFX2C1e  = {:.12f} Eh  (dE = {:+.6f} Eh)", e_sf, e_sf - e_nr);
  msg::println("  X2C1e    = {:.12f} Eh  (dE = {:+.6f} Eh)", e_x2c1e,
               e_x2c1e - e_nr);
  msg::println("  X2CAMF   = {:.12f} Eh  (dE = {:+.6f} Eh)", e_x2camf,
               e_x2camf - e_nr);
  msg::println("  DCB-DHF  = {:.12f} Eh  (dE = {:+.6f} Eh)", e_dcb,
               e_dcb - e_nr);
}
