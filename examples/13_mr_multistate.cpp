// Multistate ICMR on LiF / aug-cc-pVDZ SA2 CAS(2,2) near the avoided crossing.
// Reuses one SA2-CASSCF reference across QD-SC-NEVPT2 (Van Vleck & Bloch),
// MS-FIC-NEVPT2 (SS-SR & MS-MR), XMS-CASPT2, and 2-root FIC-MRCISD (+Q).

#include <array>
#include <cstddef>
#include <exception>
#include <string_view>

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
#include "scf/iteration.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {
static void RunMRMultistateExample() {
  Runtime runtime;
  ExecutionContext ctx(runtime);

  constexpr auto mol_plan = Mole::Create()
                                .Atom("Li", 0.0, 0.0, 0.0)
                                .Atom("F", 0.0, 0.0, 3.5)
                                .Angstrom()
                                .Basis("aug-cc-pvdz")
                                .MaxMemory(1024)
                                .Prepare();
  const auto mol = mol_plan.Build();
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  SCFOptions scf_opts{};
  scf_opts.max_cycles = 200;
  scf_opts.level_shift = 0.2;
  RHF rhf(mol);
  rhf.WithBackend(GtoBackend::kLibcint).WithOptions(scf_opts);
  const auto hf = Method<decltype(h), RhfWaveFunction>::Bind(h, rhf);
  const auto ref = hf.Run(ctx);

  // SA2 CAS(2,2): inactive = {0..4}, active = HOMO(5) + LUMO(6).
  constexpr std::array<std::size_t, 5> kInactive{0, 1, 2, 3, 4};
  constexpr std::array<std::size_t, 2> kActive{5, 6};
  constexpr auto kSA2 =
      States(Root(0, 0, 0), Root(0, 1, 0)).Weights(std::array{1.0, 1.0});

  const CASSCF mc(hf, ref, MCSCFOrbitals{kActive, kInactive});
  const auto cas = mc.Run(ctx, kSA2, MCSCFAlgorithm::kWMK,
                          MCSCFOptions{.max_cycles = 120,
                                       .energy_tolerance = 1e-11,
                                       .gradient_tolerance = 1e-7,
                                       .integrals = GtoBackend::kLibcint});

  constexpr std::size_t kFrozen = 2;  // F 1s + Li 1s
  const auto qd_vv = NEVPT2(hf, cas).Run(
      ctx, NEVPT2Options{.method = NEVPT2Method::kQD,
                         .qd_type = QDType::kVanVleck,
                         .extra_frozen = kFrozen,
                         .integral_backend = GtoBackend::kLibcint});
  const auto qd_bl = NEVPT2(hf, cas).Run(
      ctx, NEVPT2Options{.method = NEVPT2Method::kQD,
                         .qd_type = QDType::kBloch,
                         .extra_frozen = kFrozen,
                         .integral_backend = GtoBackend::kLibcint});
  const auto ms_sr = NEVPT2(hf, cas).Run(
      ctx, NEVPT2Options{.method = NEVPT2Method::kMS,
                         .ms_contraction = MSContraction::kSSSR,
                         .extra_frozen = kFrozen,
                         .integral_backend = GtoBackend::kLibcint});
  const auto ms_mr = NEVPT2(hf, cas).Run(
      ctx, NEVPT2Options{.method = NEVPT2Method::kMS,
                         .ms_contraction = MSContraction::kMSMR,
                         .extra_frozen = kFrozen,
                         .integral_backend = GtoBackend::kLibcint});
  const auto xms = CASPT2(hf, cas).Run(
      ctx, CASPT2Options{.variant = CASPT2Variant::kXMS,
                         .contraction = CASPT2Contraction::kMSMR,
                         .full_fock = true,
                         .extra_frozen = kFrozen,
                         .integral_backend = GtoBackend::kLibcint});
  const auto ci = MRCI(hf, cas).Run(
      ctx, MRCIOptions{.nroots = 2,
                       .extra_frozen = kFrozen,
                       .integral_backend = GtoBackend::kLibcint});

  auto show = [](std::string_view name, auto e) {
    msg::println("  {:16s} : S0={:.10f}  S1={:.10f}  dE={:.6f} Eh", name, e[0],
                 e[1], e[1] - e[0]);
  };
  msg::println("LiF / aug-cc-pVDZ SA2 CAS(2,2) at R = 3.5 A (2 frozen):");
  msg::println("  {:16s} : S0={:.10f}  S1={:.10f}  dE={:.6f} Eh", "SA-CASSCF",
               cas.roots[0].energy, cas.roots[1].energy,
               cas.roots[1].energy - cas.roots[0].energy);
  show("QD-SC-NEVPT2(VV)", qd_vv.total_energies.Span());
  show("QD-SC-NEVPT2(Bl)", qd_bl.total_energies.Span());
  show("MS-FIC (SS-SR)", ms_sr.total_energies.Span());
  show("MS-FIC (MS-MR)", ms_mr.total_energies.Span());
  show("XMS-CASPT2(MSMR)", xms.total_energies.Span());
  show("FIC-MRCISD(+Q)", ci.davidson_q_energies.Span());

  ctx.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

int main() try {
  const auto run = &autoqc::RunMRMultistateExample;
  run();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
} catch (...) {
  autoqc::msg::ReportError("Unexpected non-standard exception");
  return 1;
}
