#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <functional>
#include <string_view>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/composition.hpp"
#include "scf/x2chf.hpp"
#include "scf/x2cmp.hpp"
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
    const autoqc::X2CMP model(mol);
    const auto h = autoqc::Hamiltonian{
        autoqc::OneBody<autoqc::ElectronSpecies,
                        std::reference_wrapper<const autoqc::X2CMP<>>>{
            1., std::cref(model)},
        autoqc::SameSpeciesCoulomb<autoqc::ElectronSpecies>{},
        autoqc::ClampedNucleiEnergy{}};
    autoqc::X2CHF mf(mol);
    mf.WithBackend(autoqc::GtoBackend::kLibcint);
    const auto problem =
        autoqc::Method<decltype(h), autoqc::GhfWaveFunction>::Bind(h, mf);
    const auto result = problem.Run();
    if (!result.Report().converged) {
      return 1;
    }
    const std::array<std::size_t, 4> active{0, 1, 2, 3};
    const autoqc::X2CCorrActiveSpace space(problem, result, model, {}, active);
    autoqc::msg::println("MP E = {:.12f} Eh; X2Ccorr: {} electrons, {} spinors",
                         result.Report().energy, space.NumElectrons(),
                         space.OneBody().shape()[0]);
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
