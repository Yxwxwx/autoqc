// Single-file AutoQC ICMR example: O2 / cc-pVDZ triplet CAS(8,6) at R = 1.207
// A. Demonstrates reusing one accepted CASSCF result across SC-NEVPT2,
// FIC-NEVPT2, SS-CASPT2 (full Fock, unshifted + real/imaginary shift + IPEA),
// and matrix-free FIC-MRCISD (+Q).

#include <array>
#include <charconv>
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
#include "scf/rohf.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"

namespace autoqc {

static int RunICMROxygen(int argc, char** argv) {
  const bool mpi = argc > 1 && std::string_view(argv[argc - 1]) == "mpi";
  const int arguments = argc - as<int>(mpi);
  std::size_t frozen = 0;
  if (arguments > 1) {
    const std::string_view value(argv[1]);
    const auto [end, error] =
        std::from_chars(value.data(), value.data() + value.size(), frozen);
    if (error != std::errc{} || end != value.data() + value.size()) {
      msg::println<0>(stderr, "usage: {} [frozen_core_count] [mpi]", argv[0]);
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
    constexpr double kHalfR = 0.5 * 1.207;
    const auto mol = Mole::Create()
                         .Atom("O", 0.0, 0.0, -kHalfR)
                         .Atom("O", 0.0, 0.0, kHalfR)
                         .Angstrom()
                         .Basis("cc-pvdz")
                         .MaxMemory(2048)
                         .Build();
    const auto h = Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                               SameSpeciesCoulomb<ElectronSpecies>{},
                               ClampedNucleiEnergy{}};
    ROHF rohf(mol);
    rohf.WithSpin(2).WithBackend(GtoBackend::kLibcint);  // Triplet (2 unpaired)
    const auto hf =
        Method<decltype(h), RohfWaveFunction, NoSymmetry>::Bind(h, rohf);
    const auto ref_scf = hf.Run(context);
    context.Require(ref_scf.Report().converged, ArrayErrorCode::kNumeric);

    // Valence 2p active space: CAS(8e, 6o) = MOs {4..9}, inactive = {0..3}
    constexpr std::array<std::size_t, 4> inactive{0, 1, 2, 3};
    constexpr std::array<std::size_t, 6> active{4, 5, 6, 7, 8, 9};
    constexpr auto target = States(Root(0, 0, 2));  // 3Sigma_g- triplet
    const MCSCFOptions mc_opts{.max_cycles = 50,
                               .energy_tolerance = 1e-11,
                               .gradient_tolerance = 1e-7,
                               .integrals = GtoBackend::kLibcint};
    const MCSCF mc(hf, ref_scf, MCSCFOrbitals{active, inactive}, MCSCFSTP<>{});
    const auto casscf = mc.Run(context, target, MCSCFAlgorithm::kWMK, mc_opts);
    context.Require(casscf.Converged(), ArrayErrorCode::kNumeric);

    // Correlate all orbitals by default (matching Block2's O2 benchmark);
    // pass a frozen-core count (e.g., 2 for O 1s) via argv[1] if desired.
    NEVPT2Options sc_opts;
    sc_opts.variant = NEVPT2Variant::kSC;
    sc_opts.extra_frozen = frozen;
    sc_opts.integral_backend = GtoBackend::kLibcint;
    const auto sc = NEVPT2(hf, casscf).Run(context, sc_opts);

    NEVPT2Options fic_opts = sc_opts;
    fic_opts.variant = NEVPT2Variant::kFIC;
    const auto fic = NEVPT2(hf, casscf).Run(context, fic_opts);

    CASPT2Options pt_opts;
    pt_opts.variant = CASPT2Variant::kSS;
    pt_opts.full_fock = true;
    pt_opts.extra_frozen = frozen;
    pt_opts.integral_backend = GtoBackend::kLibcint;
    const auto pt0 = CASPT2(hf, casscf).Run(context, pt_opts);

    pt_opts.shift_kind = CASPT2ShiftKind::kImaginary;
    pt_opts.shift = 0.2;
    const auto pt_im = CASPT2(hf, casscf).Run(context, pt_opts);

    MRCIOptions ci_opts;
    ci_opts.nroots = 1;
    ci_opts.extra_frozen = frozen;
    ci_opts.integral_backend = GtoBackend::kLibcint;
    const auto ci = MRCI(hf, casscf).Run(context, ci_opts);

    if (!context.Rank()) {
      msg::println("O2 / cc-pVDZ (R=1.207 A) triplet CAS(8,6), frozen={}:",
                   frozen);
      msg::println("  CASSCF       = {:.12f} Eh", casscf.energy);
      msg::println("  SC-NEVPT2    = {:.12f} Eh  (corr {:.12f}, {:.3f} s)",
                   sc.e_total, sc.e_corr, sc.wall_seconds);
      msg::println("  FIC-NEVPT2   = {:.12f} Eh  (corr {:.12f}, {:.3f} s)",
                   fic.e_total, fic.e_corr, fic.wall_seconds);
      msg::println(
          "  SS-CASPT2    = {:.12f} Eh  (corr {:.12f}, iters={}, {:.3f} s)",
          pt0.e_total, pt0.e_corr, pt0.total_iterations, pt0.wall_seconds);
      msg::println("  SS-CASPT2(i) = {:.12f} Eh  (imag=0.2, corr {:.12f})",
                   pt_im.e_total, pt_im.e_corr);
      msg::println(
          "  FIC-MRCISD   = {:.12f} Eh  (c0^2={:.6f}, +Q {:.12f}, +Q_R "
          "{:.12f}, {:.3f} s)",
          ci.e_variational, ci.ref_weight, ci.e_plus_q, ci.e_plus_qr,
          ci.wall_seconds);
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
    return autoqc::RunICMROxygen(argc, argv);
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
