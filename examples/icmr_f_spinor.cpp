// Single-file AutoQC ICMR example: Fluorine atom spinor SA6 CAS(7e, 16 spinors).
// Modes:
//   small : cc-pVTZ-DK + X2C1e (exact Coulomb 2e, matching socutils f_cas16_superci)
//   full  : dyall-v3z + X2CAMF(Breit) from F- -> neutral F
// Runs joint 6-root AND true 4+2 grouped models (preserving unchanged 6-state SA Fock!)
// across QD-SC-NEVPT2 (Van Vleck & Bloch), MS-FIC-NEVPT2 (SS-SR & MS-MR),
// MS/XMS-CASPT2 (SS-SR & MS-MR), and optionally matrix-free FIC-MRCISD (+Q).

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <span>
#include <string_view>

#include "caspt2/caspt2.hpp"
#include "mcscf/mcscf.hpp"
#include "mol/mole_builder.hpp"
#include "mrci/mrci.hpp"
#include "nevpt2/nevpt2.hpp"
#include "scf/symmetry.hpp"
#include "scf/x2camf.hpp"
#include "scf/x2chf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"

int main(int argc, char** argv) {
  using namespace autoqc;
  constexpr double kHartreeToCm1 = 219474.63136320;
  const bool mpi = argc > 1 && std::string_view(argv[argc - 1]) == "mpi";
  const int n_args = argc - static_cast<int>(mpi);
  const std::string_view mode = (n_args > 1) ? argv[1] : "small";
  const bool run_mrci = (n_args > 2 && std::string_view(argv[2]) == "mrci");

  Runtime runtime(
      RuntimeOptions{.use_mpi = mpi,
                     .topology = {.max_ranks_per_node = 4,
                                  .node_threads = 16,
                                  .node_memory_bytes = 44UZ << 30}},
      &argc, &argv);
  ExecutionContext context(runtime);
  int status = 0;

  auto report_6 = [&](std::string_view label, std::span<const double> e6,
                      double secs) {
    if (context.Rank() != 0) return;
    std::array<double, 6> s{};
    for (std::size_t i = 0; i < 6; ++i) s[i] = e6[i];
    std::ranges::sort(s);
    const double q_mean = 0.25 * (s[0] + s[1] + s[2] + s[3]);
    const double d_mean = 0.5 * (s[4] + s[5]);
    const double q_spread = (s[3] - s[0]) * kHartreeToCm1;
    const double d_spread = (s[5] - s[4]) * kHartreeToCm1;
    const double gap_cm = (d_mean - q_mean) * kHartreeToCm1;
    msg::println(
        "  {:24s} | gap={:9.4f} cm-1 | q_spr={:.3e} d_spr={:.3e} cm-1 | "
        "E0={:.10f} ({:.2f}s)",
        label, gap_cm, q_spread, d_spread, s[0], secs);
    msg::println(
        "    raw6: [{:.12f}, {:.12f}, {:.12f}, {:.12f}, {:.12f}, {:.12f}]",
        s[0], s[1], s[2], s[3], s[4], s[5]);
  };

  auto run_protocol = [&]<class OneBodyModel>(const Mole& mol,
                                              std::string_view title) {
    using Group = DoublePointGroupTable<PointGroup::kD2h>;
    using Symmetry =
        SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>;
    constexpr auto gerade = Group::kBaseOrder;
    constexpr auto ungerade = gerade + 1;
    // 3 Kramers doublets in ungerade E1u = 6 equal-weight states (2P3/2 + 2P1/2)
    constexpr auto targets = States(ungerade, ungerade, ungerade)
                                 .Weights(std::array{1.0, 1.0, 1.0});

    const auto h = Hamiltonian{OneBodyModel{},
                               SameSpeciesCoulomb<ElectronSpecies>{},
                               ClampedNucleiEnergy{}};
    X2CHF x2c(mol);
    x2c.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto hf =
        Method<decltype(h), GhfWaveFunction, Symmetry>::Bind(h, x2c);
    const auto ref_scf = hf.Run(context);
    context.Require(ref_scf.Report().converged, ArrayErrorCode::kNumeric);

    // Select 16 active spinors above 1s^2 (2 spinors closed -> MOs 2..17 in
    // energy order, preserving Kramers pairs!)
    const auto sym = ref_scf.PointGroupState();
    const auto eps = ref_scf.Energies();
    std::vector<std::size_t> reps;
    for (std::size_t i = 0; i < eps.size(); ++i) {
      if (sym.Active(i) && sym.Label(i).row == 0) reps.push_back(i);
    }
    std::ranges::sort(reps, [&](std::size_t a, std::size_t b) {
      return eps[a] < eps[b];
    });
    // Lowest Kramers pair (1s^2) is inactive; next 8 Kramers pairs = 16 active spinors!
    context.Require(reps.size() >= 9, ArrayErrorCode::kShape);
    const std::array<std::size_t, 2> inactive{
        reps[0], sym.KramersPartner(reps[0]).first};
    std::array<std::size_t, 16> active{};
    for (std::size_t k = 0; k < 8; ++k) {
      const auto p = reps[1 + k];
      active[2 * k] = p;
      active[2 * k + 1] = sym.KramersPartner(p).first;
    }

    const MCSCFOptions mc_opts{.max_cycles = 80,
                               .energy_tolerance = 1e-13,
                               .gradient_tolerance = 1e-9,
                               .integrals = GtoBackend::kLibcint,
                               .fixed_projector_electrons = 9};
    const MCSCF mc(hf, ref_scf, MCSCFOrbitals{active, inactive},
                   MCSCFSTP<Group, RequireTimeReversal>{});
    const auto casscf = mc.Run(context, targets, MCSCFAlgorithm::kWMK, mc_opts);
    context.Require(casscf.Converged(), ArrayErrorCode::kNumeric);

    if (!context.Rank()) {
      msg::println("=== Fluorine Spinor SA6 CAS(7e,16s): {} ===", title);
      std::array<double, 6> cas_e{};
      for (std::size_t k = 0; k < 3; ++k) {
        cas_e[2 * k] = cas_e[2 * k + 1] = casscf.roots[k].energy;
      }
      report_6("SA6-CASSCF", cas_e, 0.0);
    }

    constexpr std::array<std::size_t, 4> kQuartet{0, 1, 2, 3};
    constexpr std::array<std::size_t, 2> kDoublet{4, 5};

    auto run_nev = [&](NEVPT2Variant v, std::string_view name, bool grouped,
                       double real_shift = 0.0) {
      try {
        NEVPT2Options o;
        o.variant = v;
        o.shift = real_shift;
        o.workspace_limit = 8UZ << 30;
        o.integral_backend = GtoBackend::kLibcint;
        if (!grouped) {
          const auto r = NEVPT2(hf, casscf).Run(context, o);
          report_6(name, r.total_energies.Span(), r.wall_seconds);
        } else {
          const auto r4 = NEVPT2(hf, casscf).Run(context, o, kQuartet);
          const auto r2 = NEVPT2(hf, casscf).Run(context, o, kDoublet);
          std::array<double, 6> e6{};
          for (std::size_t i = 0; i < 4; ++i)
            e6[i] = r4.total_energies.Span()[i];
          for (std::size_t i = 0; i < 2; ++i)
            e6[4 + i] = r2.total_energies.Span()[i];
          report_6(name, e6, r4.wall_seconds + r2.wall_seconds);
        }
      } catch (const std::exception& err) {
        if (!context.Rank())
          msg::println<0>(stderr, "  {} FAILED: {}", name, err.what());
        status = 1;
      }
    };

    run_nev(NEVPT2Variant::kQDSCVanVleck, "QD-SC-NEVPT2(VV) 6", false);
    run_nev(NEVPT2Variant::kQDSCBloch, "QD-SC-NEVPT2(Bl) 6", false);
    run_nev(NEVPT2Variant::kMSFIC_SSSR, "MS-FIC(SSSR) 6", false);
    run_nev(NEVPT2Variant::kMSFIC_MSMR, "MS-FIC(MSMR) 6", false);
    run_nev(NEVPT2Variant::kMSFIC_MSMR, "MS-FIC(MSMR) 4+2", true);
    run_nev(NEVPT2Variant::kMSFIC_MSMR, "MS-FIC(MSMR) 6 s=0.2", false, 0.2);
    run_nev(NEVPT2Variant::kMSFIC_MSMR, "MS-FIC(MSMR) 4+2 s=0.2", true, 0.2);

    auto run_pt = [&](CASPT2Variant v, CASPT2Contraction c,
                      std::string_view name, bool grouped) {
      try {
        CASPT2Options o;
        o.variant = v;
        o.contraction = c;
        o.full_fock = true;
        o.residual_tolerance = 1e-11;
        o.workspace_limit = 8UZ << 30;
        o.integral_backend = GtoBackend::kLibcint;
        if (!grouped) {
          const auto r = CASPT2(hf, casscf).Run(context, o);
          report_6(name, r.total_energies.Span(), r.wall_seconds);
        } else {
          const auto r4 = CASPT2(hf, casscf).Run(context, o, kQuartet);
          const auto r2 = CASPT2(hf, casscf).Run(context, o, kDoublet);
          std::array<double, 6> e6{};
          for (std::size_t i = 0; i < 4; ++i)
            e6[i] = r4.total_energies.Span()[i];
          for (std::size_t i = 0; i < 2; ++i)
            e6[4 + i] = r2.total_energies.Span()[i];
          report_6(name, e6, r4.wall_seconds + r2.wall_seconds);
        }
      } catch (const std::exception& err) {
        if (!context.Rank())
          msg::println<0>(stderr, "  {} FAILED: {}", name, err.what());
        status = 1;
      }
    };

    run_pt(CASPT2Variant::kXMS, CASPT2Contraction::kMSMR, "XMS-CASPT2(MSMR) 6",
           false);
    run_pt(CASPT2Variant::kXMS, CASPT2Contraction::kMSMR,
           "XMS-CASPT2(MSMR) 4+2", true);
    run_pt(CASPT2Variant::kXMS, CASPT2Contraction::kSSSR, "XMS-CASPT2(SSSR) 6",
           false);

    if (run_mrci) {
      try {
        MRCIOptions ci_opts;
        ci_opts.nroots = 6;
        ci_opts.residual_tolerance = 1e-9;
        ci_opts.workspace_limit = 16UZ << 30;
        ci_opts.integral_backend = GtoBackend::kLibcint;
        const auto ci = MRCI(hf, casscf).Run(context, ci_opts);
        report_6("FIC-MRCISD(var) 6", ci.variational_energies.Span(),
                 ci.wall_seconds);
        report_6("FIC-MRCISD(+Q) 6", ci.davidson_q_energies.Span(), 0.0);
      } catch (const std::exception& err) {
        if (!context.Rank())
          msg::println<0>(stderr, "  FIC-MRCISD(6) FAILED: {}", err.what());
        status = 1;
      }
    }
  };

  try {
    if (mode == "full") {
      const auto mol = Mole::Create()
                           .Atom("F", 0.0, 0.0, 0.0)
                           .Charge(-1)
                           .Basis("dyall-v3z")
                           .MaxMemory(40960)
                           .Build();
      run_protocol.template operator()<OneBody<ElectronSpecies, X2CAMF<>>>(
          mol, "dyall-v3z X2CAMF(Breit)");
    } else {
      const auto mol = Mole::Create()
                           .Atom("F", 0.0, 0.0, 0.0)
                           .Charge(-1)
                           .Basis("cc-pvtz-dk")
                           .MaxMemory(40960)
                           .Build();
      constexpr X2COneBodyOptions phys{.uncontract = true};
      run_protocol
          .template operator()<OneBody<ElectronSpecies, X2C1e<phys>>>(
              mol, "cc-pVTZ-DK X2C1e");
    }
  } catch (const std::exception& err) {
    msg::println<0>(stderr, "rank {}: {}", context.Rank(), err.what());
    status = 1;
  }
  context.Close();
  runtime.Shutdown();
  return status;
}
