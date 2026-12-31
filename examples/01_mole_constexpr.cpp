// Compile-time molecule & basis construction (constexpr MoleSpec).
// Demonstrates static_assert checks on AO/shell dimensions across spherical,
// Cartesian, and spinor representations, mixed per-atom basis sets, and
// explicit memory budgets before any runtime allocation occurs.

#include <exception>

#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "utils/msg.hpp"

namespace autoqc {
static void RunMoleConstexprExample() {
  // 1. Standard molecule checked entirely at compile time.
  constexpr auto water = Mole::Create()
                             .Atom("O", 0.0, 0.0, 0.0)
                             .Atom("H", 0.0, 0.757, 0.587)
                             .Atom("H", 0.0, -0.757, 0.587)
                             .Angstrom()
                             .Basis("cc-pvdz")
                             .Charge(0)
                             .MaxMemory(256);

  static_assert(water.NumAtoms() == 3);
  static_assert(water.NumShells() == 7);
  static_assert(water.NumAOs(AoRepresentation::kSpherical) == 24);
  static_assert(water.NumAOs(AoRepresentation::kCartesian) == 25);
  static_assert(water.NumAOs(AoRepresentation::kSpinor) == 48);
  static_assert(water.ShellAOs(6, AoRepresentation::kSpherical).begin == 21);

  // 2. Per-atom mixed basis sets and ghost centers are also constexpr.
  constexpr auto mixed = water.BasisForAtom(0, "aug-cc-pvdz");
  static_assert(mixed.NumAOs(AoRepresentation::kSpherical) >
                water.NumAOs(AoRepresentation::kSpherical));

  // Build immutable runtime Mole objects from the compile-time specs.
  constexpr auto plan = water.Prepare();
  static_assert(plan.NumElectrons() == 10);
  static_assert(plan.PeakBytes() <= water.MaxMemoryBytes());
  constexpr GtoRequest eri{GtoBackend::kMd, GtoOperator::kCoulomb,
                           AoRepresentation::kSpherical};
  constexpr auto s8 =
      GtoPlan::Describe(eri, plan.Memory().layout, GtoSymmetry::kS8);
  static_assert(s8.count == 406 && s8.stored_blocks == 28);
  static_assert(s8.component_bytes == 45150 * sizeof(double));
  const auto mol = plan.Build();
  const auto mol_mixed = mixed.Build();

  msg::println(
      "H2O / cc-pVDZ      : natm={} shells={} sph={} cart={} spinor={}",
      mol.NumAtoms(), mol.NumShells(), mol.NumAOs(AoRepresentation::kSpherical),
      mol.NumAOs(AoRepresentation::kCartesian),
      mol.NumAOs(AoRepresentation::kSpinor));
  msg::println("H2O / mixed aug-O  : sph={} AOs, memory limit = {} MB",
               mol_mixed.NumAOs(AoRepresentation::kSpherical),
               mixed.MaxMemory());
}
}  // namespace autoqc

int main() try {
  autoqc::RunMoleConstexprExample();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
}
