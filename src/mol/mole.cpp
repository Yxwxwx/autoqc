#include "mol/mole.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace autoqc {

MoleMemory Mole::Plan(std::span<const CenterBasis> assignments,
                      std::span<const BasisView> bases) {
  ArrayRequire(!assignments.empty(), ArrayErrorCode::kLayout);
  for (const auto& basis : bases) {
    ArrayRequire(IdentifyBasis(basis) == basis.identity,
                 ArrayErrorCode::kLayout);
  }
  const auto counts = CountBasisLayout(assignments, bases);
  const auto offsets =
      ArraySizeAdd(ArraySizeAdd(assignments.size(), 1),
                   ArrayMultiply(3, ArraySizeAdd(counts.shells, 1)));
  auto bytes = ArrayMultiply(
      assignments.size(),
      sizeof(CenterBasis) + sizeof(NuclearCenter) + sizeof(BasisDigest));
  bytes = ArraySizeAdd(bytes, ArrayMultiply(bases.size(), sizeof(BasisView)));
  bytes = ArraySizeAdd(
      bytes, ArrayMultiply(counts.shells, sizeof(BasisShellInstance)));
  bytes = ArraySizeAdd(bytes, ArrayMultiply(offsets, sizeof(std::size_t)));
  return {counts, bytes};
}

Mole::Mole(std::span<const CenterBasis> assignments,
           std::span<const BasisView> bases,
           std::span<const NuclearCenter> centers, std::int64_t charge,
           LengthUnit unit, Allocator allocator)
    : resource_(allocator),
      assignments_(&resource_),
      bases_(&resource_),
      centers_(&resource_),
      shells_(&resource_),
      offsets_(&resource_),
      center_basis_values_(&resource_),
      charge_(charge) {
  const auto plan = Plan(assignments, bases);
  counts_ = plan.layout;
  ArrayRequire(centers.size() == assignments.size() &&
               unit <= LengthUnit::kAngstrom);
  std::uint64_t nuclear_charge = 0;
  for (const auto& center : centers) {
    ArrayRequire(center.charge <= 118 &&
                     center.model <= NuclearModel::kGaussian &&
                     std::isfinite(center.zeta) &&
                     (center.model == NuclearModel::kPoint ? center.zeta == 0
                                                           : center.zeta > 0),
                 ArrayErrorCode::kNumeric);
    for (double position : center.position) {
      ArrayRequire(std::isfinite(position) &&
                       (unit == LengthUnit::kBohr ||
                        std::isfinite(position / kBohrInAngstrom)),
                   ArrayErrorCode::kNumeric);
    }
    ArrayRequire(
        nuclear_charge <= static_cast<std::uint64_t>(
                              std::numeric_limits<std::int64_t>::max()) -
                              center.charge,
        ArrayErrorCode::kOverflow);
    nuclear_charge += center.charge;
  }
  if (charge >= 0) {
    ArrayRequire(static_cast<std::uint64_t>(charge) <= nuclear_charge,
                 ArrayErrorCode::kNumeric);
    electrons_ = nuclear_charge - static_cast<std::uint64_t>(charge);
  } else {
    const auto extra = static_cast<std::uint64_t>(-(charge + 1)) + 1;
    ArrayRequire(
        extra <= std::numeric_limits<std::uint64_t>::max() - nuclear_charge,
        ArrayErrorCode::kOverflow);
    electrons_ = nuclear_charge + extra;
  }
  assignments_.assign(assignments.begin(), assignments.end());
  bases_.assign(bases.begin(), bases.end());
  centers_.assign(centers.begin(), centers.end());
  for (auto& center : centers_) {
    for (double& position : center.position) {
      if (unit == LengthUnit::kAngstrom) {
        position /= kBohrInAngstrom;
      }
      if (position == 0) {
        position = 0.;
      }
    }
  }
  shells_.resize(counts_.shells);
  const auto atoms = assignments.size();
  const auto shell_offsets = ArraySizeAdd(counts_.shells, 1);
  offsets_.resize(ArraySizeAdd(atoms + 1, ArrayMultiply(3, shell_offsets)));
  const std::span offsets(offsets_);
  FillBasisLayout(
      assignments, bases, shells_, offsets.first(atoms + 1),
      {offsets.subspan(atoms + 1, shell_offsets),
       offsets.subspan(atoms + 1 + shell_offsets, shell_offsets),
       offsets.subspan(atoms + 1 + 2 * shell_offsets, shell_offsets)});
  center_basis_values_.resize(atoms);
  for (std::size_t i = 0; i < atoms; ++i) {
    center_basis_values_[i] =
        bases[assignments[i].basis_slot].identity.value_hash;
  }
  const auto identity = IdentifyMole(View());
  layout_hash_ = identity.layout;
  state_hash_ = identity.state;
}

MoleIdentity IdentifyMole(MoleView input) {
  ArrayRequire(input.assignments.size() == input.centers.size(),
               ArrayErrorCode::kLayout);
  const auto atoms = input.assignments.size();
  BasisHash layout, state;
  layout.Text("autoqc-mole-layout-v1");
  state.Text("autoqc-mole-state-v1");
  layout.Word(atoms);
  for (std::size_t i = 0; i < atoms; ++i) {
    const auto& assignment = input.assignments[i];
    ArrayRequire(assignment.basis_slot < input.bases.size(),
                 ArrayErrorCode::kBounds);
    const auto& basis = input.bases[assignment.basis_slot];
    layout.Word(assignment.element);
    layout.Word(assignment.basis_slot);
    for (auto byte : basis.identity.layout_hash) {
      layout.Byte(byte);
    }
    for (auto byte : basis.identity.value_hash) {
      state.Byte(byte);
    }
    const auto& center = input.centers[i];
    state.Word(center.charge);
    state.Word(static_cast<std::uint64_t>(center.model));
    state.Word(
        std::bit_cast<std::uint64_t>(center.zeta == 0 ? 0. : center.zeta));
    for (double position : center.position) {
      state.Word(std::bit_cast<std::uint64_t>(position));
    }
  }
  const auto layout_hash = layout.Finish();
  for (auto byte : layout_hash) {
    state.Byte(byte);
  }
  state.Word(std::bit_cast<std::uint64_t>(input.charge));
  return {layout_hash, state.Finish()};
}

MoleView Mole::View() const& {
  const auto atoms = assignments_.size(), shell_offsets = counts_.shells + 1;
  const std::span offsets(offsets_);
  const BasisLayoutView layout{
      shells_,
      offsets.first(atoms + 1),
      {offsets.subspan(atoms + 1, shell_offsets),
       offsets.subspan(atoms + 1 + shell_offsets, shell_offsets),
       offsets.subspan(atoms + 1 + 2 * shell_offsets, shell_offsets)},
      counts_,
      center_basis_values_};
  return {assignments_, centers_,   bases_,       layout,
          charge_,      electrons_, layout_hash_, state_hash_};
}
Mole Mole::WithGeometry(std::span<const NuclearCenter> centers, LengthUnit unit,
                        Allocator allocator) const {
  return Mole(assignments_, bases_, centers, charge_, unit, allocator);
}
void Mole::RequireLayout(BasisLayoutView expected) const {
  const auto actual = View().layout;
  ArrayRequire(actual.counts.nao == expected.counts.nao &&
                   actual.shells.size() == expected.shells.size() &&
                   actual.atom_shell_offsets.size() ==
                       expected.atom_shell_offsets.size() &&
                   actual.center_basis_values.size() ==
                       expected.center_basis_values.size(),
               ArrayErrorCode::kLayout);
  ArrayRequire(std::equal(actual.shells.begin(), actual.shells.end(),
                          expected.shells.begin()) &&
                   std::equal(actual.atom_shell_offsets.begin(),
                              actual.atom_shell_offsets.end(),
                              expected.atom_shell_offsets.begin()) &&
                   std::equal(actual.center_basis_values.begin(),
                              actual.center_basis_values.end(),
                              expected.center_basis_values.begin()),
               ArrayErrorCode::kLayout);
  for (std::size_t r = 0; r < 3; ++r) {
    ArrayRequire(
        actual.ao_loc[r].size() == expected.ao_loc[r].size() &&
            std::equal(actual.ao_loc[r].begin(), actual.ao_loc[r].end(),
                       expected.ao_loc[r].begin()),
        ArrayErrorCode::kLayout);
  }
}
}  // namespace autoqc
