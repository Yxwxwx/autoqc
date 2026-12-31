// Single-state internally contracted multireference (ICMR) methods:
// Reuses one CASSCF(8,6) reference on triplet O2 / cc-pVDZ across
// SC-NEVPT2, FIC-NEVPT2, SS-CASPT2 (unshifted + imaginary shift), and
// matrix-free FIC-MRCISD (+Q).

#include <array>
#include <cstddef>
#include <exception>

#include "caspt2/caspt2.hpp"
#include "hamiltonian.hpp"
#include "mcscf/mcscf.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "mrci/mrci.hpp"
#include "nevpt2/nevpt2.hpp"
#include "nevpt2/plan.hpp"
#include "scf/rohf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {
static void RunMRSingleStateExample() {
  Runtime runtime;
  ExecutionContext ctx(runtime);

  constexpr auto mol_plan = Mole::Create()
                                .Atom("O", 0.0, 0.0, -0.6035)
                                .Atom("O", 0.0, 0.0, 0.6035)
                                .Angstrom()
                                .Basis("cc-pvdz")
                                .MaxMemory(1024)
                                .Prepare();
  const auto mol = mol_plan.Build();
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  ROHF rohf(mol);
  rohf.WithSpin(2).WithBackend(GtoBackend::kLibcint);
  const auto hf = Method<decltype(h), RohfWaveFunction>::Bind(h, rohf);
  const auto ref = hf.Run(ctx);

  // Valence 2p active space: CAS(8e, 6o) = MOs {4..9}, inactive = {0..3}.
  constexpr std::array<std::size_t, 4> kInactive{0, 1, 2, 3};
  constexpr std::array<std::size_t, 6> kActive{4, 5, 6, 7, 8, 9};
  constexpr auto kTriplet = States(Root(0, 0, 2));

  const CASSCF mc(hf, ref, MCSCFOrbitals{kActive, kInactive});
  const auto cas = mc.Run(ctx, kTriplet, MCSCFAlgorithm::kWMK,
                          MCSCFOptions{.max_cycles = 50,
                                       .energy_tolerance = 1e-11,
                                       .gradient_tolerance = 1e-7,
                                       .integrals = GtoBackend::kLibcint});

  // Freeze O 1s (2 core orbitals) for dynamic correlation.
  constexpr std::size_t kFrozen = 2;

  const auto sc = NEVPT2(hf, cas).Run(
      ctx, NEVPT2Options{.method = NEVPT2Method::kSS,
                         .contraction = NEVPT2Contraction::kSC,
                         .extra_frozen = kFrozen,
                         .integral_backend = GtoBackend::kLibcint});
  const auto fic = NEVPT2(hf, cas).Run(
      ctx, NEVPT2Options{.method = NEVPT2Method::kSS,
                         .contraction = NEVPT2Contraction::kFIC,
                         .extra_frozen = kFrozen,
                         .integral_backend = GtoBackend::kLibcint});
  const auto pt0 = CASPT2(hf, cas).Run(
      ctx, CASPT2Options{.variant = CASPT2Variant::kSS,
                         .full_fock = true,
                         .extra_frozen = kFrozen,
                         .integral_backend = GtoBackend::kLibcint});
  const auto pt_im = CASPT2(hf, cas).Run(
      ctx, CASPT2Options{.variant = CASPT2Variant::kSS,
                         .full_fock = true,
                         .shift_kind = CASPT2ShiftKind::kImaginary,
                         .shift = 0.2,
                         .extra_frozen = kFrozen,
                         .integral_backend = GtoBackend::kLibcint});
  const auto ci = MRCI(hf, cas).Run(
      ctx, MRCIOptions{.nroots = 1,
                       .extra_frozen = kFrozen,
                       .integral_backend = GtoBackend::kLibcint});

  msg::println("O2 / cc-pVDZ triplet CAS(8,6) (2 frozen):");
  msg::println("  CASSCF       = {:.12f} Eh", cas.energy);
  msg::println("  SC-NEVPT2    = {:.12f} Eh  (Ecorr {:+.10f})", sc.e_total,
               sc.e_corr);
  msg::println("  FIC-NEVPT2   = {:.12f} Eh  (Ecorr {:+.10f})", fic.e_total,
               fic.e_corr);
  msg::println("  SS-CASPT2    = {:.12f} Eh  (Ecorr {:+.10f})", pt0.e_total,
               pt0.e_corr);
  msg::println("  SS-CASPT2(i) = {:.12f} Eh  (imag=0.2, Ecorr {:+.10f})",
               pt_im.e_total, pt_im.e_corr);
  msg::println("  FIC-MRCISD   = {:.12f} Eh  (+Q {:.12f}, c0^2={:.4f})",
               ci.e_variational, ci.e_plus_q, ci.ref_weight);

  ctx.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

int main() try {
  const auto run = &autoqc::RunMRSingleStateExample;
  run();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
} catch (...) {
  autoqc::msg::ReportError("Unexpected non-standard exception");
  return 1;
}
