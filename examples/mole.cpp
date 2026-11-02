#include <array>
#include <cstdio>
#include <exception>
#include <string_view>

#include <mol/mole_builder.hpp>

#include "utils/msg.hpp"

int main() {
  try {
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
    static_assert(
        water.ShellAOs(6, autoqc::AoRepresentation::kSpherical).begin == 21);
    const auto mol = water.Build();
    autoqc::msg::print<3>("natm={} nao={} shells={}\n", mol.NumAtoms(),
                          mol.NumAOs(autoqc::AoRepresentation::kSpherical),
                          mol.NumShells());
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
