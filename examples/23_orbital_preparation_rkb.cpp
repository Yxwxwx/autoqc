#include <array>
#include <complex>
#include <cstddef>
#include <exception>

#include "ci/casci.hpp"
#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "orbitals/prepared.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac_composition.hpp"  // IWYU pragma: keep
#include "scf/guess.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {
static void RunOrbitalPreparationRKBExample() {
  constexpr auto mol_plan = Mole::Create()
                                .Atom("H", 0, 0, 0)
                                .Atom("H", 0, 0, 1.4)
                                .Bohr()
                                .Basis("sto-3g")
                                .MaxMemory(64)
                                .Prepare();
  const auto mol = mol_plan.Build();
  auto dhf = DHF(mol);
  dhf.WithInitialGuess(InitialGuessKind::kCore);
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, DiracModel<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  const auto hf = Method<decltype(h), GhfWaveFunction>::Bind(h, dhf);
  Runtime runtime;
  ExecutionContext ctx(runtime);
  const auto reference = hf.Run(ctx);
  using T = std::complex<double>;
  std::array<T, 32> seed{};
  // Embed the four large-component AO coordinate vectors in the full RKB
  // frame. NoPairProjectedAtomic projects using the complete 8x8 metric.
  for (std::size_t i = 0; i < 4; ++i) {
    seed[4 * i + i] = 1.;
  }
  const auto selected = AVAS(
      hf, reference, NoPairProjectedAtomic{reference.Frame(), {seed, {8, 4}}},
      {.canonicalize = false});
  const auto localized = PM(selected);
  msg::println("NoPairProjectedAtomic CAS({}, {})  target rank {}",
               localized.Selection().active_electrons,
               localized.Selection().active_orbitals,
               localized.TargetMetric().rank);
  const auto energy = [&](const auto& ci) {
    double value = 0;
    ci.WithFCISolver(ctx, [&](const auto& solver) {
      const std::array guess{T{1}, T{}, T{}, T{}, T{}, T{}};
      const auto result = solver.Solve({guess, {6, 1}});
      value = result.Values()[0];
    });
    return value;
  };
  const CASCI original(hf, reference, CASCIOrbitals{selected.ActiveOrbitals()});
  const CASCI rotated(hf, localized);
  msg::println("4C CASCI reference {:.12f} Eh  localized {:.12f} Eh",
               energy(original), energy(rotated));
  ctx.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

int main() try {
  autoqc::RunOrbitalPreparationRKBExample();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
}
