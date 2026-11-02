#include <array>
#include <cstdio>
#include <exception>
#include <string_view>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/composition.hpp"
#include "scf/x2camf.hpp"
#include "scf/x2chf.hpp"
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
    // The Hamiltonian type selects X2CAMF; the reference selects free spinors.
    const auto h = autoqc::Hamiltonian{
        autoqc::OneBody<autoqc::ElectronSpecies, autoqc::X2CAMF<>>{},
        autoqc::SameSpeciesCoulomb<autoqc::ElectronSpecies>{},
        autoqc::ClampedNucleiEnergy{}};
    autoqc::X2CHF mf(mol);
    mf.WithBackend(autoqc::GtoBackend::kLibcint);
    const auto problem =
        autoqc::Method<decltype(h), autoqc::GhfWaveFunction>::Bind(h, mf);
    const auto result = problem.Run();
    autoqc::msg::println("X2CAMF E = {:.12f} Eh, gradient = {:.3e}",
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
