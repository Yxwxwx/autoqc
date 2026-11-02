#include "scf/dirac_composition.hpp"

#include <array>
#include <cstdio>
#include <exception>
#include <string_view>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/dhf.hpp"
#include "scf/guess.hpp"
#include "scf/rkb.hpp"
#include "scf/smh.hpp"
#include "utils/msg.hpp"
#include "wavefunction.hpp"

int main() {
  try {
    const auto mol = autoqc::Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .Basis("sto-3g")
                         .MaxMemory(64)
                         .Build();
    const auto h = autoqc::Hamiltonian{
        autoqc::OneBody<autoqc::ElectronSpecies, autoqc::DiracModel<>>{},
        autoqc::SameSpeciesCoulomb<autoqc::ElectronSpecies>{},
        autoqc::BreitInteraction{}, autoqc::ClampedNucleiEnergy{}};
    constexpr auto physical =
        autoqc::DiracOptions{.interaction = autoqc::DiracInteraction::kBreit};
    autoqc::DHF<physical> mf(mol);
    mf.WithBackend(autoqc::GtoBackend::kLibcint)
        .WithInitialGuess(autoqc::InitialGuessKind::kCore);
    const auto problem =
        autoqc::Method<decltype(h), autoqc::GhfWaveFunction>::Bind(h, mf);
    const auto result = problem.RunWithSMH(autoqc::SMHMicroOptions{}, 0);
    autoqc::msg::println("DCB E = {:.12f} Eh, gradient = {:.3e}",
                         result.Report().energy, result.Report().gradient_norm);
    return result.Report().converged ? 0 : 1;
  } catch (const std::exception& error) {
    const std::array<std::string_view, 3> parts{"error: ", error.what(), "\n"};
    for (const auto part : parts) {
      if (autoqc::msg::write(stderr, part) != part.size()) {
        return 2;
      }
    }
    return 1;
  } catch (...) {
    constexpr std::string_view message = "error: unknown exception\n";
    return autoqc::msg::write(stderr, message) == message.size() ? 1 : 2;
  }
}
