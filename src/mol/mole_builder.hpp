#ifndef AUTOQC_MOLE_BUILDER_HPP
#define AUTOQC_MOLE_BUILDER_HPP

#include <algorithm>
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
#include "utils/cast.hpp"
#include "utils/resources.hpp"

namespace autoqc {

struct MoleBasisSelection {
  const BasisCatalogEntry* catalog = nullptr;
  std::string_view file;
  BasisView custom;
  bool none = false;
  constexpr bool IsSet() const {
    return none || catalog || !file.empty() || !custom.shells.empty();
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
               std::string_view expected_catalog,
               std::size_t max_memory = kDefaultMoleMaxMemory);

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
    next.max_memory_ = max_memory_;
    return next;
  }
  constexpr auto GhostAtom(std::string_view symbol, double x, double y,
                           double z) const {
    auto next = Atom(symbol, x, y, z);
    next.atoms_[atoms].nucleus.charge = 0;
    return next;
  }
  // A physical nucleus at its own location, with no attached orbital basis.
  constexpr auto Nucleus(std::string_view symbol, double x, double y,
                         double z) const {
    return Atom(symbol, x, y, z).NoBasis(atoms);
  }
  constexpr auto NoBasis(std::size_t index) const {
    ArrayRequire(index < atoms, ArrayErrorCode::kBounds);
    auto next = *this;
    next.atoms_[index].basis = {nullptr, {}, {}, true};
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
  constexpr auto MaxMemory(std::size_t max_memory) const {
    (void)MoleMemoryBytes(max_memory);
    auto next = *this;
    next.max_memory_ = max_memory;
    return next;
  }
  constexpr std::size_t MaxMemory() const {
    return max_memory_;
  }
  constexpr std::size_t MaxMemoryBytes() const {
    return MoleMemoryBytes(max_memory_);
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
    return Counts().nao[as<std::size_t>(representation)];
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
    return BuildMole(atoms_, basis_, charge_, unit_, kBasisCatalogSnapshot,
                     max_memory_);
  }

 private:
  friend class Mole;
  template <std::size_t>
  friend class MoleSpec;
  constexpr CatalogShells StaticShells(const MoleAtom& atom) const {
    const auto& selection = atom.basis.IsSet() ? atom.basis : basis_;
    if (selection.none) {
      return {};
    }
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
  std::size_t max_memory_ = kDefaultMoleMaxMemory;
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

inline MemoryResult<BasisData> LoadMoleBasis(
    const MoleBasisSelection& selection, Allocator allocator,
    std::size_t byte_limit) {
  if (!selection.catalog && selection.file.empty()) {
    return BasisData::Clone(selection.custom, allocator);
  }
  PmrResource resource(allocator);
  std::pmr::string path(&resource);
  if (selection.catalog) {
    path = MoleBasisDirectory(&resource);
    path.append(selection.catalog->file);
  } else {
    path.assign(selection.file);
  }
  auto text = ReadBasisText(path.c_str(), allocator, byte_limit);
  if (!text) {
    throw std::bad_alloc{};
  }
  auto data = BasisData::ParseNwchem({text.Value().Data(), text.Value().Size()},
                                     path, allocator);
  if (data && selection.catalog) {
    const auto view = data.Value().View();
    if (view.identity != selection.catalog->Identity() ||
        view.representation != selection.catalog->representation) {
      throw BasisError(
          selection.catalog->name, 0, 0, 0,
          "installed payload identity differs from compiled catalog");
    }
  }
  return data;
}

class MoleOwner {
 public:
  explicit MoleOwner(DefaultResourceLease resources, std::size_t max_memory)
      : resources_(std::move(resources)),
        budget_(resources_->GetAllocator(), MoleMemoryBytes(max_memory)),
        programs_(budget_),
        max_memory_(max_memory),
        resource_(budget_.GetAllocator()),
        payloads_(&resource_),
        selections_(&resource_),
        views_(&resource_) {}
  MoleOwner(const MoleOwner&) = delete;
  MoleOwner& operator=(const MoleOwner&) = delete;
  ~MoleOwner() = default;
  Allocator GetAllocator() const {
    return budget_.GetAllocator();
  }
  std::size_t AvailableBytes() const {
    return std::min(budget_.AvailableBytes(), resources_->AvailableBytes());
  }
  // The owner must outlive these admission guards. No numerical storage is
  // allocated; both limits exclude the declared external capacity until reset.
  auto ReserveExternalBytes(std::size_t bytes) const {
    auto process = resources_->ReserveBytes(bytes);
    ArrayRequire(static_cast<bool>(process), ArrayErrorCode::kWorkspace);
    auto molecular = budget_.ReserveBytes(bytes);
    ArrayRequire(static_cast<bool>(molecular), ArrayErrorCode::kWorkspace);
    return std::pair{std::move(process).Value(), std::move(molecular).Value()};
  }
  // Same immutable buffer is charged once at each independent policy level.
  // Commit both guards after preparation; neither guard owns the static data.
  auto ReserveProgramBytes(const void* identity, std::size_t bytes) const {
    auto process = resources_->ReserveProgramBytes(identity, bytes);
    auto molecular = programs_.Reserve(identity, bytes);
    return std::pair{std::move(process), std::move(molecular)};
  }
  std::size_t ProgramBytes() const noexcept {
    return programs_.Bytes();
  }

  static std::shared_ptr<MoleOwner> Create(std::size_t max_memory) {
    // Bootstrap/control-block storage uses the process resource; all owned
    // basis, metadata and subsequent numerical payloads share this budget.
    ArrayRequire(MoleMemoryBytes(max_memory) >= sizeof(MoleOwner),
                 ArrayErrorCode::kWorkspace);
    auto resources = AcquireDefaultResources();
    return std::allocate_shared<MoleOwner>(
        ResourceAllocator<MoleOwner>(resources->GetAllocator(), resources),
        resources, max_memory);
  }
  static Mole Snapshot(MoleView input, std::span<const NuclearCenter> centers,
                       LengthUnit unit,
                       std::shared_ptr<const MoleOwner> owner) {
    if (!owner) {
      auto owned = Create(input.max_memory);
      owned->payloads_.reserve(input.bases.size());
      owned->views_.reserve(input.bases.size());
      for (const auto& basis : input.bases) {
        auto clone = BasisData::Clone(basis, owned->GetAllocator());
        if (!clone) {
          throw std::bad_alloc{};
        }
        owned->payloads_.push_back(std::move(clone).Value());
        owned->views_.push_back(owned->payloads_.back().View());
      }
      owner = std::move(owned);
    }
    return Mole(input.assignments, owner->views_, centers, input.charge, unit,
                owner, owner->GetAllocator(), input.max_memory);
  }
  Mole Build(std::span<const MoleAtom> atoms, MoleBasisSelection fallback,
             std::int64_t charge, LengthUnit unit,
             std::shared_ptr<const MoleOwner> owner) {
    const auto allocator = GetAllocator();
    std::pmr::vector<CenterBasis> assignments(&resource_);
    std::pmr::vector<NuclearCenter> centers(&resource_);
    assignments.reserve(atoms.size());
    centers.reserve(atoms.size());
    payloads_.reserve(atoms.size());
    views_.reserve(atoms.size());
    selections_.reserve(atoms.size());
    for (const auto& atom : atoms) {
      const auto selection = atom.basis.IsSet() ? atom.basis : fallback;
      if (selection.none) {
        assignments.push_back({atom.element, kNoBasis});
        centers.push_back(atom.nucleus);
        continue;
      }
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
        auto data =
            LoadMoleBasis(selection, allocator, MoleMemoryBytes(max_memory_));
        if (!data) {
          throw std::bad_alloc{};
        }
        payloads_.push_back(std::move(data).Value());
        views_.push_back(payloads_.back().View());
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
                allocator, max_memory_);
  }

 private:
  DefaultResourceLease resources_;
  mutable BudgetAllocator<true> budget_;
  mutable SharedMemoryReservations programs_;
  std::size_t max_memory_;
  PmrResource resource_;
  std::pmr::vector<BasisData> payloads_;
  std::pmr::vector<MoleBasisSelection> selections_;
  std::pmr::vector<BasisView> views_;
};

inline Mole::Mole(std::span<const CenterBasis> assignments,
                  std::span<const BasisView> bases,
                  std::span<const NuclearCenter> centers, std::int64_t charge,
                  LengthUnit unit, std::shared_ptr<const MoleOwner> owner,
                  Allocator allocator, std::size_t max_memory,
                  std::shared_ptr<const CoulombFactors> coulomb)
    : Mole(assignments, bases, centers, charge, unit, allocator, max_memory) {
  owner_ = std::move(owner);
  coulomb_ = std::move(coulomb);
  allocator_ =
      allocator;  // Owner budget outlives this descriptor when retained.
}

inline Mole BuildMole(std::span<const MoleAtom> atoms, MoleBasisSelection basis,
                      std::int64_t charge, LengthUnit unit,
                      std::string_view expected_catalog,
                      std::size_t max_memory) {
  if (expected_catalog != kBasisCatalogSnapshot) {
    throw BasisError("SDK", 0, 0, 0, "basis catalog snapshot mismatch");
  }
  auto owner = MoleOwner::Create(max_memory);
  return owner->Build(atoms, basis, charge, unit, owner);
}

inline Mole Mole::WithGeometry(std::span<const NuclearCenter> centers,
                               LengthUnit unit) const {
  // Preserve the selected integral source across method/result snapshots.
  // Geometry changes require a new fit, even when the basis is unchanged.
  if (coulomb_ && unit == LengthUnit::kBohr &&
      centers.data() == centers_.data() && centers.size() == centers_.size()) {
    return Mole(assignments_, bases_, centers, charge_, unit, owner_,
                allocator_, max_memory_, coulomb_);
  }
  return MoleOwner::Snapshot(View(), centers, unit, owner_);
}

}  // namespace autoqc
#endif  // AUTOQC_MOLE_BUILDER_HPP
