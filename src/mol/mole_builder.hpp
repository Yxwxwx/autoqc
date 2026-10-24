#ifndef AUTOQC_MOLE_BUILDER_HPP
#define AUTOQC_MOLE_BUILDER_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "mol/basis_catalog.hpp"  // IWYU pragma: export
#include "mol/mole.hpp"           // IWYU pragma: export
#include "utils/resources.hpp"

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

inline std::pmr::string MoleBasisDirectory(
    std::pmr::memory_resource* resource) {
  std::pmr::string path(__FILE__, resource);
  const auto slash = path.find_last_of("/\\");
  ArrayRequire(slash != std::string_view::npos, ArrayErrorCode::kBackend);
  path.resize(slash + 1);
  path.append(AUTOQC_BASIS_FROM_HEADER);
  return path;
}

class MoleOwner {
 public:
  explicit MoleOwner(DefaultResourceLease resources)
      : resources_(std::move(resources)),
        resource_(resources_->GetAllocator()),
        payloads_(&resource_),
        selections_(&resource_),
        views_(&resource_) {}
  MoleOwner(const MoleOwner&) = delete;
  MoleOwner& operator=(const MoleOwner&) = delete;
  ~MoleOwner() = default;
  static std::shared_ptr<MoleOwner> Create() {
    auto resources = AcquireDefaultResources();
    return std::allocate_shared<MoleOwner>(
        ResourceAllocator<MoleOwner>(resources->GetAllocator(), resources),
        resources);
  }
  static Mole Snapshot(MoleView input, std::span<const NuclearCenter> centers,
                       LengthUnit unit,
                       std::shared_ptr<const MoleOwner> owner) {
    if (!owner) {
      auto owned = Create();
      owned->payloads_.reserve(input.bases.size());
      owned->views_.reserve(input.bases.size());
      for (const auto& basis : input.bases) {
        auto clone = BasisData::Clone(basis, owned->resources_->GetAllocator());
        if (!clone) {
          throw std::bad_alloc{};
        }
        owned->payloads_.push_back(std::move(clone).Value());
        owned->views_.push_back(owned->payloads_.back().View());
      }
      owner = std::move(owned);
    }
    return Mole(input.assignments, owner->views_, centers, input.charge, unit,
                owner, owner->resources_->GetAllocator());
  }
  Mole Build(std::span<const MoleAtom> atoms, MoleBasisSelection fallback,
             std::int64_t charge, LengthUnit unit,
             std::shared_ptr<const MoleOwner> owner) {
    const auto allocator = resources_->GetAllocator();
    std::pmr::vector<CenterBasis> assignments(&resource_);
    std::pmr::vector<NuclearCenter> centers(&resource_);
    assignments.reserve(atoms.size());
    centers.reserve(atoms.size());
    payloads_.reserve(atoms.size());
    views_.reserve(atoms.size());
    selections_.reserve(atoms.size());
    for (const auto& atom : atoms) {
      const auto selection = atom.basis.IsSet() ? atom.basis : fallback;
      if (!selection.IsSet()) {
        throw BasisError("Mole", 0, atom.element, 0,
                         "choose a basis before Build");
      }
      std::size_t slot = 0;
      for (; slot < selections_.size(); ++slot) {
        const auto& old = selections_[slot];
        if (old.catalog == selection.catalog && old.file == selection.file &&
            old.custom.shells.data() == selection.custom.shells.data() &&
            old.custom.shells.size() == selection.custom.shells.size() &&
            old.custom.exponents.data() == selection.custom.exponents.data() &&
            old.custom.coefficients.data() ==
                selection.custom.coefficients.data() &&
            old.custom.identity == selection.custom.identity &&
            old.custom.representation == selection.custom.representation) {
          break;
        }
      }
      if (slot == selections_.size()) {
        MemoryResult<BasisData> data = Load(selection);
        if (!data) {
          throw std::bad_alloc{};
        }
        payloads_.push_back(std::move(data).Value());
        const auto view = payloads_.back().View();
        if (selection.catalog &&
            (view.identity != selection.catalog->Identity() ||
             view.representation != selection.catalog->representation)) {
          throw BasisError(
              selection.catalog->name, 0, 0, 0,
              "installed payload identity differs from compiled catalog");
        }
        views_.push_back(view);
        selections_.push_back(selection);
      }
      if (selection.catalog) {
        const auto expected = ElementShells(*selection.catalog, atom.element);
        std::size_t shell = 0;
        for (const auto& radial : views_[slot].shells) {
          if (radial.element == atom.element) {
            ArrayRequire(shell < expected.count, ArrayErrorCode::kLayout);
            const auto topology = expected[shell++];
            ArrayRequire(radial.l == topology.l &&
                             radial.nprim == topology.nprim &&
                             radial.nctr == topology.nctr,
                         ArrayErrorCode::kLayout);
          }
        }
        ArrayRequire(shell == expected.count, ArrayErrorCode::kLayout);
      }
      assignments.push_back({atom.element, slot});
      centers.push_back(atom.nucleus);
    }
    // Selection views may borrow builder memory and are only preparation data.
    selections_.clear();
    return Mole(assignments, views_, centers, charge, unit, std::move(owner),
                allocator);
  }

 private:
  MemoryResult<BasisData> Load(const MoleBasisSelection& selection) {
    const auto allocator = resources_->GetAllocator();
    if (!selection.catalog && selection.file.empty()) {
      return BasisData::Clone(selection.custom, allocator);
    }
    std::pmr::string path(&resource_);
    if (selection.catalog) {
      path = MoleBasisDirectory(&resource_);
      path.append(selection.catalog->file);
    } else {
      path.assign(selection.file);
    }
    auto text = ReadBasisText(path.c_str(), allocator, resources_->Limit());
    if (!text) {
      throw std::bad_alloc{};
    }
    return BasisData::ParseNwchem({text.Value().Data(), text.Value().Size()},
                                  path, allocator);
  }
  DefaultResourceLease resources_;
  PmrResource resource_;
  std::pmr::vector<BasisData> payloads_;
  std::pmr::vector<MoleBasisSelection> selections_;
  std::pmr::vector<BasisView> views_;
};

inline Mole::Mole(std::span<const CenterBasis> assignments,
                  std::span<const BasisView> bases,
                  std::span<const NuclearCenter> centers, std::int64_t charge,
                  LengthUnit unit, std::shared_ptr<const MoleOwner> owner,
                  Allocator allocator)
    : Mole(assignments, bases, centers, charge, unit, allocator) {
  owner_ = std::move(owner);
}

inline Mole BuildMole(std::span<const MoleAtom> atoms, MoleBasisSelection basis,
                      std::int64_t charge, LengthUnit unit,
                      std::string_view expected_catalog) {
  if (expected_catalog != kBasisCatalogSnapshot) {
    throw BasisError("SDK", 0, 0, 0, "basis catalog snapshot mismatch");
  }
  auto owner = MoleOwner::Create();
  return owner->Build(atoms, basis, charge, unit, owner);
}

inline Mole Mole::WithGeometry(std::span<const NuclearCenter> centers,
                               LengthUnit unit) const {
  return MoleOwner::Snapshot(View(), centers, unit, owner_);
}

}  // namespace autoqc
#endif
