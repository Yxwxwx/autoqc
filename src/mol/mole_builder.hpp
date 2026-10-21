#ifndef AUTOQC_MOLE_BUILDER_HPP
#define AUTOQC_MOLE_BUILDER_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>

#include "mol/basis_catalog.hpp"  // IWYU pragma: export
#include "mol/mole.hpp"           // IWYU pragma: export

namespace autoqc {

struct MoleBasisSelection {
  const BasisCatalogEntry* catalog = nullptr;
  std::string_view file;
  BasisView custom;
  constexpr bool IsSet() const {
    return catalog || !file.empty() || !custom.shells.empty();
  }
};
struct MoleAtom {
  std::uint32_t element;
  NuclearCenter nucleus;
  MoleBasisSelection basis;
};
struct AORange {
  std::size_t begin, end;
};

// Called only by Build. Descriptions borrow custom views/filenames until then;
// the returned Mole owns numerical data independently of these inputs.
Mole BuildMole(std::span<const MoleAtom> atoms, MoleBasisSelection basis,
               std::int64_t charge, LengthUnit unit,
               std::string_view expected_catalog);

template <std::size_t atoms>
class MoleSpec {
 public:
  constexpr auto Atom(std::string_view symbol, double x, double y,
                      double z) const {
    const auto element = ElementNumber(symbol);
    if (!element) {
      throw BasisError(symbol, 0, 0, 0, "unknown element symbol");
    }
    constexpr auto kMax = std::numeric_limits<double>::max();
    for (double value : {x, y, z}) {
      const bool finite = value >= -kMax && value <= kMax;
      if (!finite) {
        throw BasisError(symbol, 0, element, 0, "coordinate must be finite");
      }
    }
    MoleSpec<atoms + 1> next;
    for (std::size_t i = 0; i < atoms; ++i) {
      next.atoms_[i] = atoms_[i];
    }
    next.atoms_[atoms] = {
        element, {{x, y, z}, element, NuclearModel::kPoint, 0}, {}};
    next.basis_ = basis_;
    next.charge_ = charge_;
    next.unit_ = unit_;
    return next;
  }
  constexpr auto GhostAtom(std::string_view symbol, double x, double y,
                           double z) const {
    auto next = Atom(symbol, x, y, z);
    next.atoms_[atoms].nucleus.charge = 0;
    return next;
  }
  constexpr auto Basis(std::string_view name, int version = -1) const {
    auto next = *this;
    next.basis_ = {&FindBasis(name, version), {}, {}};
    return next;
  }
  constexpr auto BasisForAtom(std::size_t index, std::string_view name,
                              int version = -1) const {
    ArrayRequire(index < atoms, ArrayErrorCode::kBounds);
    auto next = *this;
    next.atoms_[index].basis = {&FindBasis(name, version), {}, {}};
    return next;
  }
  constexpr auto BasisFile(std::string_view path) const {
    ArrayRequire(!path.empty(), ArrayErrorCode::kLayout);
    auto next = *this;
    next.basis_ = {nullptr, path, {}};
    return next;
  }
  constexpr auto Basis(BasisView basis) const {
    auto next = *this;
    next.basis_ = {nullptr, {}, basis};
    return next;
  }
  constexpr auto BasisForAtom(std::size_t index, BasisView basis) const {
    ArrayRequire(index < atoms, ArrayErrorCode::kBounds);
    auto next = *this;
    next.atoms_[index].basis = {nullptr, {}, basis};
    return next;
  }
  constexpr auto Nucleus(std::size_t index, NuclearModel model,
                         double zeta) const {
    ArrayRequire(index < atoms, ArrayErrorCode::kBounds);
    auto next = *this;
    next.atoms_[index].nucleus.model = model;
    next.atoms_[index].nucleus.zeta = zeta;
    return next;
  }
  constexpr auto Charge(std::int64_t charge) const {
    auto next = *this;
    next.charge_ = charge;
    return next;
  }
  constexpr auto Angstrom() const {
    auto next = *this;
    next.unit_ = LengthUnit::kAngstrom;
    return next;
  }
  constexpr auto Bohr() const {
    auto next = *this;
    next.unit_ = LengthUnit::kBohr;
    return next;
  }
  constexpr std::size_t NumAtoms() const {
    return atoms;
  }
  constexpr BasisLayoutCounts Counts() const {
    BasisLayoutCounts result;
    for (const auto& atom : atoms_) {
      const auto shells = StaticShells(atom);
      for (std::size_t i = 0; i < shells.count; ++i) {
        CountBasisShell(result, shells[i]);
      }
    }
    return result;
  }
  constexpr std::size_t NumShells() const {
    return Counts().shells;
  }
  constexpr std::size_t NumAOs(AoRepresentation representation) const {
    ArrayRequire(representation <= AoRepresentation::kSpinor);
    return Counts().nao[static_cast<std::size_t>(representation)];
  }
  constexpr AORange ShellAOs(std::size_t shell,
                             AoRepresentation representation) const {
    std::size_t index = 0, offset = 0;
    for (const auto& atom : atoms_) {
      const auto shells = StaticShells(atom);
      for (std::size_t i = 0; i < shells.count; ++i) {
        const auto end = ArraySizeAdd(
            offset, ArrayMultiply(shells[i].nctr,
                                  AngularSize(shells[i].l, representation)));
        if (index == shell) {
          return {offset, end};
        }
        offset = end;
        ++index;
      }
    }
    throw ArrayError(ArrayErrorCode::kBounds);
  }
  Mole Build() const {
    return BuildMole(atoms_, basis_, charge_, unit_, kBasisCatalogSnapshot);
  }

 private:
  friend class Mole;
  template <std::size_t>
  friend class MoleSpec;
  constexpr CatalogShells StaticShells(const MoleAtom& atom) const {
    const auto& selection = atom.basis.IsSet() ? atom.basis : basis_;
    if (!selection.catalog) {
      throw BasisError("Mole", 0, atom.element, 0,
                       "static layout requires an installed named basis");
    }
    return ElementShells(*selection.catalog, atom.element);
  }
  std::array<MoleAtom, atoms> atoms_{};
  MoleBasisSelection basis_;
  std::int64_t charge_ = 0;
  LengthUnit unit_ = LengthUnit::kAngstrom;
};

constexpr MoleSpec<0> Mole::Create() {
  return {};
}

}  // namespace autoqc
#endif
