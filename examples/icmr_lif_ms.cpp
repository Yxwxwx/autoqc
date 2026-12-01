// Single-file AutoQC ICMR example: LiF / aug-cc-pVDZ SA2 CAS(2,2) avoided
// crossing. Runs QD-SC-NEVPT2 (Van Vleck & Bloch), MS-FIC-NEVPT2 (SS-SR &
// MS-MR), MS-CASPT2 (SS-SR), XMS-CASPT2 (SS-SR & MS-MR), and 2-root FIC-MRCISD
// (+Q).

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <string_view>
#include <system_error>

#include "caspt2/caspt2.hpp"
#include "mcscf/mcscf.hpp"
#include "mol/mole_builder.hpp"
#include "mrci/mrci.hpp"
#include "nevpt2/nevpt2.hpp"
#include "scf/rhf.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"

namespace autoqc {

static int RunICMRLiF(int argc, char** argv) {
  const bool mpi = argc > 1 && std::string_view(argv[argc - 1]) == "mpi";
  const int n_args = argc - as<int>(mpi);
  double bond_angstrom = 3.5;
  if (n_args > 1) {
    const std::string_view value(argv[1]);
    const auto [end, error] = std::from_chars(
        value.data(), value.data() + value.size(), bond_angstrom);
    if (error != std::errc{} || end != value.data() + value.size() ||
        !std::isfinite(bond_angstrom) || bond_angstrom <= 0.0) {
      msg::println<0>(stderr, "usage: {} [bond_angstrom] [mpi]", argv[0]);
      return 1;
    }
  }

  Runtime runtime(RuntimeOptions{.use_mpi = mpi,
                                 .topology = {.max_ranks_per_node = 4,
                                              .node_threads = 16,
                                              .node_memory_bytes = 8UZ << 30}},
                  &argc, &argv);
  ExecutionContext context(runtime);
  int status = 0;
  try {
    const auto mol = Mole::Create()
                         .Atom("Li", 0.0, 0.0, 0.0)
                         .Atom("F", 0.0, 0.0, bond_angstrom)
                         .Angstrom()
                         .Basis("aug-cc-pvdz")
                         .MaxMemory(2048)
                         .Build();
    const auto h = Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                               SameSpeciesCoulomb<ElectronSpecies>{},
                               ClampedNucleiEnergy{}};
    RHF rhf(mol);
    SCFOptions scf_opts{};
    scf_opts.max_cycles = 200;
    scf_opts.level_shift = 0.2;
    rhf.WithBackend(GtoBackend::kLibcint).WithOptions(scf_opts);
    const auto hf =
        Method<decltype(h), RhfWaveFunction, NoSymmetry>::Bind(h, rhf);
    const auto ref_scf = hf.Run(context);
    if (!ref_scf.Report().converged && !context.Rank()) {
      msg::println<0>(stderr, "LiF RHF did not converge (iters={})",
                      ref_scf.Report().iterations);
    }
    context.Require(ref_scf.Report().converged, ArrayErrorCode::kNumeric);

    // SA2 CAS(2,2): inactive = {0..4}, active = HOMO (5) + LUMO (6)
    constexpr std::array<std::size_t, 5> inactive{0, 1, 2, 3, 4};
    constexpr std::array<std::size_t, 2> active{5, 6};
    constexpr auto targets =
        States(Root(0, 0, 0), Root(0, 1, 0)).Weights(std::array{1.0, 1.0});
    const MCSCFOptions mc_opts{.max_cycles = 120,
                               .energy_tolerance = 1e-11,
                               .gradient_tolerance = 1e-7,
                               .integrals = GtoBackend::kLibcint};
    const MCSCF mc(hf, ref_scf, MCSCFOrbitals{active, inactive}, MCSCFSTP<>{});
    const auto casscf = mc.Run(context, targets, MCSCFAlgorithm::kWMK, mc_opts);
    if (!casscf.Converged() && !context.Rank()) {
      msg::println<0>(stderr, "LiF CASSCF did not converge");
    }
    context.Require(casscf.Converged(), ArrayErrorCode::kNumeric);

    constexpr std::size_t kFrozen = 2;  // F 1s + Li 1s

    auto run_nev = [&](NEVPT2Variant v) {
      NEVPT2Options o;
      o.variant = v;
      o.extra_frozen = kFrozen;
      o.integral_backend = GtoBackend::kLibcint;
      return NEVPT2(hf, casscf).Run(context, o);
    };
    const auto qd_vv = run_nev(NEVPT2Variant::kQDSCVanVleck);
    const auto qd_bl = run_nev(NEVPT2Variant::kQDSCBloch);
    const auto ms_sr = run_nev(NEVPT2Variant::kMSFICSSSR);
    const auto ms_mr = run_nev(NEVPT2Variant::kMSFICMSMR);

    auto run_pt = [&](CASPT2Variant v, CASPT2Contraction c) {
      CASPT2Options o;
      o.variant = v;
      o.contraction = c;
      o.full_fock = true;
      o.extra_frozen = kFrozen;
      o.integral_backend = GtoBackend::kLibcint;
      return CASPT2(hf, casscf).Run(context, o);
    };
    const auto ms_pt = run_pt(CASPT2Variant::kMS, CASPT2Contraction::kSSSR);
    const auto xms_sr = run_pt(CASPT2Variant::kXMS, CASPT2Contraction::kSSSR);
    const auto xms_mr = run_pt(CASPT2Variant::kXMS, CASPT2Contraction::kMSMR);

    MRCIOptions ci_opts;
    ci_opts.nroots = 2;
    ci_opts.extra_frozen = kFrozen;
    ci_opts.integral_backend = GtoBackend::kLibcint;
    const auto ci = MRCI(hf, casscf).Run(context, ci_opts);

    if (!context.Rank()) {
      msg::println("LiF / aug-cc-pVDZ SA2 CAS(2,2) at R = {:.3f} A (2 frozen):",
                   bond_angstrom);
      msg::println("  SA-CASSCF        : S0={:.10f}  S1={:.10f}  dE={:.6f} Eh",
                   casscf.roots[0].energy, casscf.roots[1].energy,
                   casscf.roots[1].energy - casscf.roots[0].energy);
      auto show = [](std::string_view label, const auto& e) {
        msg::println("  {:16s} : S0={:.10f}  S1={:.10f}  dE={:.6f} Eh", label,
                     e[0], e[1], e[1] - e[0]);
      };
      show("QD-SC-NEVPT2(VV)", qd_vv.total_energies.Span());
      show("QD-SC-NEVPT2(Bl)", qd_bl.total_energies.Span());
      show("MS-FIC (SS-SR)", ms_sr.total_energies.Span());
      show("MS-FIC (MS-MR)", ms_mr.total_energies.Span());
      show("MS-CASPT2(SSSR)", ms_pt.total_energies.Span());
      show("XMS-CASPT2(SSSR)", xms_sr.total_energies.Span());
      show("XMS-CASPT2(MSMR)", xms_mr.total_energies.Span());
      show("FIC-MRCISD(var)", ci.variational_energies.Span());
      show("FIC-MRCISD(+Q)", ci.davidson_q_energies.Span());
    }
  } catch (const std::exception& err) {
    msg::println<0>(stderr, "rank {}: {}", context.Rank(), err.what());
    status = 1;
  }
  context.Close();
  runtime.Shutdown();
  return status;
}

}  // namespace autoqc

int main(int argc, char** argv) {
  try {
    return autoqc::RunICMRLiF(argc, argv);
  } catch (const std::exception& error) {
    const std::array<std::string_view, 2> parts{error.what(), "\n"};
    for (const auto part : parts) {
      if (autoqc::msg::write(stderr, part) != part.size()) {
        break;
      }
    }
    return 1;
  }
}
