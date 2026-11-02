#ifndef AUTOQC_MOL_SYMMETRY_HPP
#define AUTOQC_MOL_SYMMETRY_HPP

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "utils/double_group.hpp"
#include "utils/group_action.hpp"
#include "utils/point_group.hpp"

namespace autoqc {

// Sign-flip operations do not mix real scalar angular components. Spherical
// parity follows Re/Im (x+iy)^|m| and z^(l-|m|), including native px,py,pz
// order.
constexpr int ScalarAOOperationPhase(std::uint32_t l, std::size_t component,
                                     AoRepresentation representation,
                                     unsigned coordinate_mask) {
  ArrayRequire(
      coordinate_mask < 8 && representation != AoRepresentation::kSpinor,
      ArrayErrorCode::kLayout);
  std::array<std::uint32_t, 3> parity{};
  if (representation == AoRepresentation::kCartesian) {
    parity = CartesianPowers(l, component);
  } else {
    ArrayRequire(representation == AoRepresentation::kSpherical,
                 ArrayErrorCode::kLayout);
    const int m = SphericalMagneticNumber(l, component);
    const auto absolute_m = static_cast<std::uint32_t>(m < 0 ? -m : m);
    parity = {absolute_m - (m < 0 ? 1U : 0U), m < 0 ? 1U : 0U, l - absolute_m};
  }
  unsigned power = 0;
  for (unsigned axis = 0; axis < 3; ++axis) {
    if ((coordinate_mask & (1U << axis)) != 0) {
      power += parity[axis];
    }
  }
  return power % 2 == 0 ? 1 : -1;
}

template <PointGroup group>
struct MolecularPointGroupActionView {
  AOFrame frame;
  BasisDigest molecule_identity;
  std::array<double, 3> origin;
  double geometry_tolerance;
  SignedPointGroupAction<group> action;
};

// Shared preflight for borrowed output tables against immutable Mole sources.
inline void MolecularSymmetryCheckOutputs(
    const Mole& molecule, std::span<const std::span<std::byte>> outputs) {
  const auto input = molecule.View();
  const auto check_alias = [&](auto source) {
    for (auto output : outputs) {
      ArrayRequire(!ArrayRangesOverlap(output.data(), output.size_bytes(),
                                       source.data(), source.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
  };
  check_alias(std::span(&molecule, 1));
  check_alias(input.centers);
  check_alias(input.assignments);
  check_alias(input.bases);
  check_alias(input.layout.shells);
  check_alias(input.layout.atom_shell_offsets);
  check_alias(input.layout.center_basis_values);
  for (auto offsets : input.layout.ao_loc) {
    check_alias(offsets);
  }
  for (const auto& basis : input.bases) {
    check_alias(basis.shells);
    check_alias(basis.exponents);
    check_alias(basis.coefficients);
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      ArrayRequire(!ArrayRangesOverlap(outputs[i].data(), outputs[i].size(),
                                       outputs[j].data(), outputs[j].size()),
                   ArrayErrorCode::kAliasing);
    }
  }
}

// Actual center/basis matching, shared by scalar and spinor actions. Only
// caller scratch may change on failure; no geometry is moved or symmetrized.
template <PointGroup group>
void MolecularPointGroupCentersInto(const Mole& molecule,
                                    std::span<std::size_t> center_scratch,
                                    std::array<double, 3> origin = {},
                                    double geometry_tolerance = 1e-9) {
  using Table = PointGroupTable<group>;
  ArrayRequire(std::isfinite(geometry_tolerance) && geometry_tolerance >= 0,
               ArrayErrorCode::kNumeric);
  for (double x : origin) {
    ArrayRequire(std::isfinite(x), ArrayErrorCode::kNumeric);
  }
  const auto input = molecule.View();
  const auto centers = input.centers.size();
  const auto count = ArrayMultiply(Table::kOrder, centers);
  (void)ArrayMultiply(count, sizeof(std::size_t));
  ArrayRequire(center_scratch.size() == count, ArrayErrorCode::kShape);
  const std::array outputs{std::as_writable_bytes(center_scratch)};
  MolecularSymmetryCheckOutputs(molecule, outputs);
  const auto atom_offsets = input.layout.atom_shell_offsets;
  const auto shells = input.layout.shells;
  const auto radial = [&](std::size_t s) -> const RadialShell& {
    const auto instance = shells[s];
    return input.bases[instance.basis_slot].shells[instance.radial_shell];
  };
  const auto equivalent = [&](std::size_t a, std::size_t b) {
    const auto& x = input.centers[a];
    const auto& y = input.centers[b];
    if (x.charge != y.charge ||
        (x.charge != 0 && (x.model != y.model || x.zeta != y.zeta)) ||
        atom_offsets[a + 1] - atom_offsets[a] !=
            atom_offsets[b + 1] - atom_offsets[b]) {
      return false;
    }
    for (std::size_t k = 0; k < atom_offsets[a + 1] - atom_offsets[a]; ++k) {
      const auto si = atom_offsets[a] + k, ti = atom_offsets[b] + k;
      const auto& s = radial(si);
      const auto& t = radial(ti);
      if (s.l != t.l || s.nprim != t.nprim || s.nctr != t.nctr) {
        return false;
      }
      const auto& sb = input.bases[shells[si].basis_slot];
      const auto& tb = input.bases[shells[ti].basis_slot];
      for (std::size_t p = 0; p < s.nprim; ++p) {
        if (sb.exponents[s.exponent_offset + p] !=
            tb.exponents[t.exponent_offset + p]) {
          return false;
        }
      }
      for (std::size_t p = 0; p < ArrayMultiply(s.nprim, s.nctr); ++p) {
        if (sb.coefficients[s.coefficient_offset + p] !=
            tb.coefficients[t.coefficient_offset + p]) {
          return false;
        }
      }
    }
    return true;
  };
  for (std::uint16_t g = 0; g < Table::kOrder; ++g) {
    const auto mask = Table::CoordinateMask(g);
    for (std::size_t a = 0; a < centers; ++a) {
      std::size_t match = centers;
      for (std::size_t b = 0; b < centers; ++b) {
        bool same = true;
        for (unsigned axis = 0; axis < 3; ++axis) {
          const auto value =
              (mask & (1U << axis))
                  ? origin[axis] -
                        (input.centers[a].position[axis] - origin[axis])
                  : input.centers[a].position[axis];
          same = same && std::isfinite(value) &&
                 std::abs(value - input.centers[b].position[axis]) <=
                     geometry_tolerance;
        }
        if (same && equivalent(a, b)) {
          ArrayRequire(match == centers, ArrayErrorCode::kLayout);
          match = b;
        }
      }
      ArrayRequire(match != centers, ArrayErrorCode::kLayout);
      center_scratch[g * centers + a] = match;
    }
  }
  for (std::uint16_t g = 0; g < Table::kOrder; ++g) {
    for (std::uint16_t h = 0; h < Table::kOrder; ++h) {
      for (std::size_t a = 0; a < centers; ++a) {
        ArrayRequire(
            center_scratch[a] == a &&
                center_scratch[g * centers + center_scratch[h * centers + a]] ==
                    center_scratch[Table::Multiply(g, h) * centers + a],
            ArrayErrorCode::kLayout);
      }
    }
  }
}

// Scalar clamped-nuclei action. Result borrows destination/phase only.
// Preflight errors preserve output tables; center scratch may change.
template <PointGroup group>
MolecularPointGroupActionView<group> MolecularPointGroupActionInto(
    const Mole& molecule, AoRepresentation representation,
    std::span<std::size_t> destination, std::span<std::int8_t> phase,
    std::span<std::size_t> center_scratch, std::array<double, 3> origin = {},
    double geometry_tolerance = 1e-9) {
  using Table = PointGroupTable<group>;
  ArrayRequire(representation == AoRepresentation::kCartesian ||
                   representation == AoRepresentation::kSpherical,
               ArrayErrorCode::kLayout);
  const auto input = molecule.View();
  const auto n = molecule.NumAOs(representation),
             centers = input.centers.size();
  const auto count = ArrayMultiply(Table::kOrder, n);
  (void)ArrayMultiply(count, sizeof(std::size_t));
  (void)ArrayMultiply(ArrayMultiply(Table::kOrder, centers),
                      sizeof(std::size_t));
  ArrayRequire(
      destination.size() == count && phase.size() == count &&
          center_scratch.size() == ArrayMultiply(Table::kOrder, centers),
      ArrayErrorCode::kShape);
  const std::array outputs{std::as_writable_bytes(destination),
                           std::as_writable_bytes(phase),
                           std::as_writable_bytes(center_scratch)};
  MolecularSymmetryCheckOutputs(molecule, outputs);
  MolecularPointGroupCentersInto<group>(molecule, center_scratch, origin,
                                        geometry_tolerance);
  const auto atom_offsets = input.layout.atom_shell_offsets;
  const auto shells = input.layout.shells;
  const auto radial = [&](std::size_t shell) -> const RadialShell& {
    const auto instance = shells[shell];
    return input.bases[instance.basis_slot].shells[instance.radial_shell];
  };
  const auto offsets =
      input.layout.ao_loc[static_cast<std::size_t>(representation)];
  const auto frame = MakeAOFrame(input, representation);
  // All remaining phase/address operations have been bounded by Mole's layout.
  for (std::uint16_t g = 0; g < Table::kOrder; ++g) {
    for (std::size_t a = 0; a < centers; ++a) {
      const auto b = center_scratch[g * centers + a];
      for (std::size_t s = atom_offsets[a]; s < atom_offsets[a + 1]; ++s) {
        const auto target = atom_offsets[b] + s - atom_offsets[a];
        const auto& shell = radial(s);
        const auto angular = AngularSize(shell.l, representation);
        for (std::size_t c = 0; c < shell.nctr; ++c) {
          for (std::size_t k = 0; k < angular; ++k) {
            const auto index = offsets[s] + c * angular + k;
            destination[g * n + index] = offsets[target] + c * angular + k;
            phase[g * n + index] =
                static_cast<std::int8_t>(ScalarAOOperationPhase(
                    shell.l, k, representation, Table::CoordinateMask(g)));
          }
        }
      }
    }
  }
  return {frame, input.state_hash, origin, geometry_tolerance,
          SignedPointGroupAction<group>(n, destination, phase)};
}

struct SpinorAOOperation {
  std::size_t component;
  std::uint8_t phase;
};

// Active rotations in the native ascending-mj CG convention. Phase is the
// exponent of i; improper operations include scalar orbital parity (-1)^l.
constexpr SpinorAOOperation TransformSpinorAO(std::uint32_t l,
                                              std::size_t index,
                                              unsigned coordinate_mask,
                                              bool barred = false) {
  ArrayRequire(coordinate_mask < 8, ArrayErrorCode::kLayout);
  const auto label = LabelSpinor(l, index);
  const unsigned odd = std::popcount(coordinate_mask) & 1;
  const auto proper = coordinate_mask ^ (odd ? 7U : 0U);
  auto destination = index;
  int phase = 2 * (static_cast<int>((l & 1) * odd) + static_cast<int>(barred));
  if (proper == 3) {
    phase -= label.two_mj;
  }
  if (proper == 5 || proper == 6) {
    destination = TimeReverseSpinor(l, index).index;
    phase += label.two_j - label.two_mj;
    if (proper == 6) {
      phase -= label.two_mj;
    }
  }
  return {destination, static_cast<std::uint8_t>((phase % 4 + 4) % 4)};
}

template <PointGroup group>
struct MolecularSpinorPointGroupActionView {
  AOFrame frame;
  BasisDigest molecule_identity;
  std::array<double, 3> origin;
  double geometry_tolerance;
  MonomialGroupAction<DoublePointGroupTable<group>> action;
};

// Full native spinor or RKB coefficient space. The RKB small fields have
// opposite scalar parity, but Dirac beta under inversion cancels that sign:
// U_D(g) (sigma.p chi) = (sigma.p) U_L(g) chi. Thus the two coefficient blocks
// have equal actions; this is NOT assigning equal scalar L/S component labels.
// Requires |G_double|*frame.dimension destinations and quarter-turn exponents,
// plus |G_ordinary|*ncenter scratch. No numerical allocation or H/TR claim.
template <PointGroup group>
MolecularSpinorPointGroupActionView<group> MolecularSpinorPointGroupActionInto(
    const Mole& molecule, AOFrame frame, std::span<std::size_t> destination,
    std::span<std::uint8_t> phase, std::span<std::size_t> center_scratch,
    std::array<double, 3> origin = {}, double geometry_tolerance = 1e-9) {
  using Table = DoublePointGroupTable<group>;
  ArrayRequire(
      frame.representation == AoRepresentation::kSpinor &&
          (frame.layout == AOFrameLayout::kNative ||
           frame.layout == AOFrameLayout::kRkb) &&
          frame == MakeAOFrame(molecule.View(), frame.representation,
                               frame.layout, frame.small_component_scale),
      ArrayErrorCode::kLayout);
  const auto n = frame.dimension;
  const auto input = molecule.View();
  const auto count = ArrayMultiply(Table::kOrder, n);
  const auto center_count =
      ArrayMultiply(Table::kBaseOrder, input.centers.size());
  (void)ArrayMultiply(count, sizeof(std::size_t));
  (void)ArrayMultiply(center_count, sizeof(std::size_t));
  ArrayRequire(destination.size() == count && phase.size() == count &&
                   center_scratch.size() == center_count,
               ArrayErrorCode::kShape);
  const std::array outputs{std::as_writable_bytes(destination),
                           std::as_writable_bytes(phase),
                           std::as_writable_bytes(center_scratch)};
  MolecularSymmetryCheckOutputs(molecule, outputs);
  MolecularPointGroupCentersInto<group>(molecule, center_scratch, origin,
                                        geometry_tolerance);
  const auto shells = input.layout.shells;
  const auto offsets = input.layout.ao_loc[2];
  const auto atom_offsets = input.layout.atom_shell_offsets;
  const auto native = input.layout.counts.nao[2];
  const auto blocks = frame.layout == AOFrameLayout::kRkb ? 2U : 1U;
  for (std::uint16_t g = 0; g < Table::kOrder; ++g) {
    for (std::size_t a = 0; a < input.centers.size(); ++a) {
      const auto b =
          center_scratch[(g % Table::kBaseOrder) * input.centers.size() + a];
      for (std::size_t s = atom_offsets[a]; s < atom_offsets[a + 1]; ++s) {
        const auto target = atom_offsets[b] + s - atom_offsets[a];
        const auto instance = shells[s];
        const auto shell =
            input.bases[instance.basis_slot].shells[instance.radial_shell];
        const auto angular = SpinorAngularSize(shell.l);
        for (std::size_t c = 0; c < shell.nctr; ++c) {
          for (std::size_t j = 0; j < angular; ++j) {
            const auto op = TransformSpinorAO(
                shell.l, j, Table::CoordinateMask(g), g >= Table::kBaseOrder);
            for (unsigned block = 0; block < blocks; ++block) {
              const auto i = block * native + offsets[s] + c * angular + j;
              destination[g * n + i] =
                  block * native + offsets[target] + c * angular + op.component;
              phase[g * n + i] = op.phase;
            }
          }
        }
      }
    }
  }
  return {frame, input.state_hash, origin, geometry_tolerance,
          MonomialGroupAction<Table>(n, destination, phase)};
}

struct MolecularTimeReversalActionView {
  AOFrame frame;
  BasisDigest molecule_identity;
  MonomialAntiunitaryAction action;
};

// Native Condon-Shortley Theta=-i sigma_y K, including kinetic-balanced fields.
// Result borrows only the n destinations/exponents; it retains no Mole/scratch.
inline MolecularTimeReversalActionView MolecularTimeReversalActionInto(
    const Mole& molecule, AOFrame frame, std::span<std::size_t> destination,
    std::span<std::uint8_t> phase) {
  ArrayRequire(
      frame.representation == AoRepresentation::kSpinor &&
          (frame.layout == AOFrameLayout::kNative ||
           frame.layout == AOFrameLayout::kRkb) &&
          frame == MakeAOFrame(molecule.View(), frame.representation,
                               frame.layout, frame.small_component_scale),
      ArrayErrorCode::kLayout);
  const auto n = frame.dimension;
  (void)ArrayMultiply(n, sizeof(std::size_t));
  ArrayRequire(destination.size() == n && phase.size() == n,
               ArrayErrorCode::kShape);
  const std::array outputs{std::as_writable_bytes(destination),
                           std::as_writable_bytes(phase)};
  MolecularSymmetryCheckOutputs(molecule, outputs);
  const auto input = molecule.View();
  const auto shells = input.layout.shells;
  const auto offsets = input.layout.ao_loc[2];
  const auto native = input.layout.counts.nao[2];
  const auto blocks = frame.layout == AOFrameLayout::kRkb ? 2U : 1U;
  for (std::size_t s = 0; s < shells.size(); ++s) {
    const auto instance = shells[s];
    const auto shell =
        input.bases[instance.basis_slot].shells[instance.radial_shell];
    const auto angular = SpinorAngularSize(shell.l);
    for (std::size_t c = 0; c < shell.nctr; ++c) {
      for (std::size_t j = 0; j < angular; ++j) {
        const auto partner = TimeReverseSpinor(shell.l, j);
        for (unsigned block = 0; block < blocks; ++block) {
          const auto i = block * native + offsets[s] + c * angular + j;
          destination[i] =
              block * native + offsets[s] + c * angular + partner.index;
          phase[i] = partner.phase == 1 ? 0 : 2;
        }
      }
    }
  }
  return {frame, input.state_hash,
          MonomialAntiunitaryAction(destination, phase, -1)};
}

}  // namespace autoqc
#endif  // AUTOQC_MOL_SYMMETRY_HPP
