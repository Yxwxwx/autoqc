#include <mol/mole_builder.hpp>

#include "utils/msg.hpp"

int main() {
  constexpr auto water = autoqc::Mole::Create()
                             .Atom("O", 0.0, 0.0, 0.0)
                             .Atom("H", 0.0, 0.757, 0.587)
                             .Atom("H", 0.0, -0.757, 0.587)
                             .Basis("cc-pvdz")
                             .Charge(0)
                             .Angstrom();
  static_assert(water.NumAOs(autoqc::AoRepresentation::kSpherical) == 24);
  static_assert(water.NumAOs(autoqc::AoRepresentation::kSpinor) == 48);
  static_assert(water.NumShells() == 7);
  static_assert(water.ShellAOs(6, autoqc::AoRepresentation::kSpherical).begin ==
                21);
  const auto mol = water.Build();
  autoqc::msg::print<3>("natm={} nao={} shells={}\n", mol.NumAtoms(),
                        mol.NumAOs(autoqc::AoRepresentation::kSpherical),
                        mol.NumShells());
}
