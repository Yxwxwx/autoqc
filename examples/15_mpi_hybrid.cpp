// Hybrid MPI + OpenMP execution: RHF -> SA-CASSCF -> MS-FIC-NEVPT2.
// Compiles cleanly in both serial/OpenMP and MPI builds. In MPI builds,
// launch with e.g. `mpirun --bind-to none -np 2 ./example_15_mpi_hybrid`.

#include <array>
#include <cstddef>

#include "hamiltonian.hpp"
#include "mcscf/mcscf.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "nevpt2/nevpt2.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"

int main(int argc, char** argv) {
  using namespace autoqc;

#if defined(AUTOQC_USE_MPI)
  constexpr bool kUseMpi = true;
#else
  constexpr bool kUseMpi = false;
#endif

  // Explicit node topology budget for multi-rank runs on a shared node.
  Runtime runtime(RuntimeOptions{.use_mpi = kUseMpi,
                                 .topology = {.max_ranks_per_node = 4,
                                              .node_threads = 8,
                                              .node_memory_bytes = 4UZ << 30}},
                  &argc, &argv);
  ExecutionContext ctx(runtime);

  const auto mol = Mole::Create()
                       .Atom("H", 0.0, 0.0, -0.45)
                       .Atom("H", 0.0, 0.0, 0.45)
                       .Angstrom()
                       .Basis("cc-pvdz")
                       .MaxMemory(256)
                       .Build();
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  RHF rhf(mol);
  rhf.WithBackend(GtoBackend::kLibcint);
  const auto hf = Method<decltype(h), RhfWaveFunction>::Bind(h, rhf);
  const auto ref = hf.Run(ctx);

  constexpr std::array<std::size_t, 2> kActive{0, 1};
  constexpr auto kSA2 =
      States(Root(0, 0, 0), Root(0, 1, 0)).Weights(std::array{1.0, 1.0});
  const MCSCF mc(hf, ref, MCSCFOrbitals{kActive}, MCSCFSTP<>{});
  const auto cas = mc.Run(ctx, kSA2, MCSCFAlgorithm::kWMK,
                          MCSCFOptions{.integrals = GtoBackend::kLibcint});

  const auto nev = NEVPT2(hf, cas).Run(
      ctx, NEVPT2Options{.method = NEVPT2Method::kMS,
                         .ms_contraction = MSContraction::kMSMR,
                         .integral_backend = GtoBackend::kLibcint});

  if (ctx.Rank() == 0) {
    msg::println("H2 / cc-pVDZ on {} MPI rank(s):", ctx.Size());
    msg::println("  SA2-CASSCF    : S0={:.10f}  S1={:.10f} Eh",
                 cas.roots[0].energy, cas.roots[1].energy);
    msg::println("  MS-FIC-NEVPT2 : S0={:.10f}  S1={:.10f} Eh",
                 nev.total_energies.Span()[0], nev.total_energies.Span()[1]);
  }

  ctx.Close();
  runtime.Shutdown();
}
