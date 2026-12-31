// Relativistic 2-component spinor NEVPT2 with double-group & Kramers symmetry:
// Computes the 2P_3/2 - 2P_1/2 spin-orbit splitting of the Fluorine atom using
// X2CAMF(Breit), D2h* Kramers SA6-CASSCF(5e, 6s), and NEVPT2::Prepare() reused
// across joint 6-root and 4+2 grouped MS-FIC-NEVPT2 models.

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <span>
#include <string_view>

#include "hamiltonian.hpp"
#include "mcscf/mcscf.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "nevpt2/nevpt2.hpp"
#include "nevpt2/plan.hpp"
#include "scf/guess.hpp"
#include "scf/rkb.hpp"
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "scf/x2camf.hpp"
#include "scf/x2chf.hpp"
#include "utils/double_group.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "wavefunction.hpp"

namespace autoqc {
static void RunMRRelativisticNevpt2Example() {
  constexpr double kEhToCm1 = 219474.63136320;

  Runtime runtime;
  ExecutionContext ctx(runtime);

  using D2hStar = DoublePointGroupTable<PointGroup::kD2h>;
  using DoubleSym =
      SymmetrySpec<D2hStar, NoSpinRestriction, RequireTimeReversal>;
  constexpr auto kE1u = D2hStar::kBaseOrder + 1;

  // Closed-shell F- gives spherical Kramers-paired X2CAMF(Breit) spinors.
  constexpr auto mol_plan = Mole::Create()
                                .Atom("F", 0.0, 0.0, 0.0)
                                .Charge(-1)
                                .Basis("cc-pvdz-dk")
                                .MaxMemory(1024)
                                .Prepare();
  const auto mol = mol_plan.Build();
  constexpr DiracOptions kBreit{.interaction = DiracInteraction::kBreit};
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, X2CAMF<kBreit, false>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  X2CHF x2c(mol);
  x2c.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto hf = Method<decltype(h), GhfWaveFunction, DoubleSym>::Bind(h, x2c);
  const auto ref = hf.Run(ctx);

  // Collect the 5 occupied Kramers pairs of F- (1s, 2s inactive; 2p active).
  const auto sym = ref.PointGroupState();
  const auto eps = ref.Energies();
  const auto occ = ref.Occupations();
  std::array<std::size_t, 5> pairs{};
  std::size_t n_pairs = 0;
  for (std::size_t i = 0; i < eps.size() && n_pairs < 5; ++i) {
    if (sym.Active(i) && sym.Label(i).row == 0 && occ[i] > 0.5) {
      pairs[n_pairs++] = i;
    }
  }
  std::ranges::sort(pairs, [&](auto a, auto b) { return eps[a] < eps[b]; });

  const std::array<std::size_t, 4> inactive{
      pairs[0], sym.KramersPartner(pairs[0]).first, pairs[1],
      sym.KramersPartner(pairs[1]).first};
  const std::array<std::size_t, 6> active{
      pairs[2], sym.KramersPartner(pairs[2]).first,
      pairs[3], sym.KramersPartner(pairs[3]).first,
      pairs[4], sym.KramersPartner(pairs[4]).first};

  // Optimize neutral F (9 electrons) with 3 equal-weight E1u Kramers doublets
  // (6 roots).
  constexpr auto kSA6 =
      States(kE1u, kE1u, kE1u).Weights(std::array{1.0, 1.0, 1.0});
  const CASSCF mc(hf, ref, MCSCFOrbitals{active, inactive});
  const auto cas = mc.Run(ctx, kSA6, MCSCFAlgorithm::kWMK,
                          MCSCFOptions{.max_cycles = 80,
                                       .energy_tolerance = 1e-11,
                                       .gradient_tolerance = 1e-7,
                                       .integrals = GtoBackend::kLibcint,
                                       .fixed_projector_electrons = 9});

  // 1. QD-SC-NEVPT2 (Van Vleck) with automatic packed RDMs, D2h* blocking &
  // Kramers reuse.
  const auto qd = NEVPT2(hf, cas).Run(
      ctx, NEVPT2Options{.method = NEVPT2Method::kQD,
                         .qd_type = QDType::kVanVleck,
                         .storage = NEVPT2Storage::kAuto,
                         .integral_backend = GtoBackend::kLibcint});

  // 2. Prepare once, then solve both joint 6-root and 4+2 grouped
  // MS-FIC-NEVPT2.
  const NEVPT2Options ms_opts{.method = NEVPT2Method::kMS,
                              .ms_contraction = MSContraction::kMSMR,
                              .storage = NEVPT2Storage::kAuto,
                              .integral_backend = GtoBackend::kLibcint};
  const auto prep = NEVPT2(hf, cas).Prepare(ctx, ms_opts);
  const auto ms6 = prep.Run(ctx, ms_opts);
  constexpr std::array<std::size_t, 4> kQuartet{0, 1, 2, 3};
  constexpr std::array<std::size_t, 2> kDoublet{4, 5};
  const auto ms_q = prep.Run(ctx, ms_opts, kQuartet);
  const auto ms_d = prep.Run(ctx, ms_opts, kDoublet);

  auto report = [&](std::string_view label, std::span<const double> e) {
    std::array<double, 6> s{e[0], e[1], e[2], e[3], e[4], e[5]};
    std::ranges::sort(s);
    const double q = 0.25 * (s[0] + s[1] + s[2] + s[3]);
    const double d = 0.5 * (s[4] + s[5]);
    msg::println("  {:18s} : E0 = {:.10f} Eh  SOC(2P) = {:7.2f} cm-1", label,
                 s[0], (d - q) * kEhToCm1);
  };
  std::array<double, 6> cas_e{}, ms42_e{};
  for (std::size_t i = 0; i < 3; ++i) {
    cas_e[2 * i] = cas_e[2 * i + 1] = cas.roots[i].energy;
  }
  for (std::size_t i = 0; i < 4; ++i) {
    ms42_e[i] = ms_q.total_energies.Span()[i];
  }
  for (std::size_t i = 0; i < 2; ++i) {
    ms42_e[4 + i] = ms_d.total_energies.Span()[i];
  }

  msg::println("F atom / cc-pVDZ-DK X2CAMF(Breit) D2h* SA6 CAS(5e, 6s):");
  report("SA6-CASSCF", cas_e);
  report("QD-SC-NEVPT2 (VV)", qd.total_energies.Span());
  report("MS-FIC-NEVPT2 (6)", ms6.total_energies.Span());
  report("MS-FIC-NEVPT2(4+2)", ms42_e);

  ctx.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

int main() try {
  const auto run = &autoqc::RunMRRelativisticNevpt2Example;
  run();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
} catch (...) {
  autoqc::msg::ReportError("Unexpected non-standard exception");
  return 1;
}
