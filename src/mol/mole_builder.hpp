#ifndef AUTOQC_MOLE_BUILDER_HPP
#define AUTOQC_MOLE_BUILDER_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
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
  CatalogPayload compiled{catalog};
  std::array<CatalogPayload, 3> fits = [this] {
    std::array<CatalogPayload, 3> bindings{};
    if consteval {
      if (compiled) {
        const auto candidates = FitCandidates(*catalog);
        for (auto i = 0UZ; i < candidates.size(); ++i) {
          bindings[i] = CatalogPayload(candidates[i]);
        }
      }
    }
    return bindings;
  }();
  constexpr std::array<std::string_view, 3> PathParts() const {
    if (!catalog) {
      return {file, {}, {}};
    }
    constexpr std::string_view header = __FILE__;
    constexpr auto slash = header.find_last_of("/\\");
    ArrayRequire(slash != std::string_view::npos, ArrayErrorCode::kBackend);
    return {header.substr(0, slash + 1), AUTOQC_BASIS_FROM_HEADER,
            catalog->file};
  }
  constexpr std::size_t PathBytes() const {
    auto bytes = 1UZ;
    for (const auto part : PathParts()) {
      ArrayRequire(!part.contains('\0'), ArrayErrorCode::kLayout);
      bytes = ArraySizeAdd(bytes, part.size());
    }
    return bytes;
  }
  constexpr bool SameBasis(const MoleBasisSelection& other) const {
    const auto same = [](auto a, auto b) {
      return a.data() == b.data() && a.size() == b.size();
    };
    return catalog == other.catalog && file == other.file &&
           same(custom.shells, other.custom.shells) &&
           same(custom.exponents, other.custom.exponents) &&
           same(custom.coefficients, other.custom.coefficients) &&
           custom.identity == other.custom.identity &&
           custom.representation == other.custom.representation;
  }
  constexpr bool IsSet() const {
    return none || catalog || !file.empty() || !custom.shells.empty();
  }
};
// Immutable compiled arrays need budget admission but no heap storage.
struct CompiledMoleBasis {
  std::pair<BudgetAllocator<true>::Reservation,
            BudgetAllocator<true>::Reservation>
      reservation;
  const BasisCatalogEntry* orbital;
  std::array<CatalogPayload, 3> fits;
};
using MoleBasisStorage = std::variant<BasisData, CompiledMoleBasis>;

// Parsed arrays accumulate. Only the file currently being parsed is live.
struct BasisLoadPlan {
  std::size_t payload = 0, peak = 0, compiled = 0;

  constexpr void Add(BasisCounts counts, const BasisCatalogEntry* file,
                     CatalogPayload data = {}) {
    if (data) {
      ArrayRequire(file != nullptr, ArrayErrorCode::kLayout);
      const auto bytes = file->CompiledBytes();
      payload = ArraySizeAdd(payload, bytes);
      compiled = ArraySizeAdd(compiled, bytes);
      file = nullptr;
    } else {
      payload = ArraySizeAdd(payload, counts.Bytes());
    }
    const auto text =
        file ? ArraySizeAdd(MoleBasisSelection{file, {}, {}}.PathBytes(),
                            file->source_bytes)
             : 0UZ;
    peak = std::max(peak, ArraySizeAdd(payload, text));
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

// Deduplicate by identity and borrowed range, never by equal dimensions.
constexpr std::size_t BindMoleCenters(
    std::span<const MoleAtom> atoms, const MoleBasisSelection& fallback,
    std::span<CenterBasis> assignments, std::span<NuclearCenter> centers,
    std::span<MoleBasisSelection> selections) {
  ArrayRequire(atoms.size() == assignments.size() &&
               atoms.size() == centers.size() &&
               atoms.size() <= selections.size());
  std::size_t count = 0;
  for (auto i = 0UZ; i < atoms.size(); ++i) {
    const auto& atom = atoms[i];
    const auto& choice = atom.basis.IsSet() ? atom.basis : fallback;
    if (!choice.IsSet()) {
      throw BasisError("Mole", 0, atom.element, 0,
                       "choose a basis before Build");
    }
    centers[i] = atom.nucleus;
    auto slot = kNoBasis;
    if (!choice.none) {
      slot = 0;
      while (slot < count && !choice.SameBasis(selections[slot])) {
        ++slot;
      }
      if (slot == count) {
        selections[count++] = choice;
      }
    }
    assignments[i] = {atom.element, slot};
  }
  return count;
}

// Immutable preparation data. Custom numerical views are borrowed until Build.
template <std::size_t atoms>
class MolePlan {
 public:
  constexpr MoleMemory Memory() const {
    return memory_;
  }
  constexpr std::size_t ResidentBytes() const {
    return resident_;
  }
  constexpr std::size_t PeakBytes() const {
    return std::max(resident_, load_peak_);
  }
  constexpr std::size_t CompiledBytes() const {
    return compiled_;
  }
  constexpr std::uint64_t NumElectrons() const {
    return electrons_;
  }
  constexpr std::size_t NumAOs(AoRepresentation rep) const {
    ArrayRequire(rep <= AoRepresentation::kSpinor);
    return memory_.layout.nao[as<std::size_t>(rep)];
  }
  Mole Build() const;

 private:
  friend class MoleSpec<atoms>;
  constexpr MolePlan() = default;
  std::array<MoleBasisSelection, atoms> selections_{};
  std::array<CenterBasis, atoms> assignments_{};
  std::array<NuclearCenter, atoms> centers_{};
  MoleMemory memory_{};
  std::size_t slots_ = 0, resident_ = 0, load_peak_ = 0, compiled_ = 0,
              max_memory_ = 0;
  std::int64_t charge_ = 0;
  std::uint64_t electrons_ = 0;
};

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
    next.PrepareStatic();
    return next;
  }
  constexpr auto GhostAtom(std::string_view symbol, double x, double y,
                           double z) const {
    auto next = Atom(symbol, x, y, z);
    next.atoms_[atoms].nucleus.charge = 0;
    next.PrepareStatic();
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
    next.PrepareStatic();
    return next;
  }
  constexpr auto Basis(std::string_view name, int version = -1) const {
    auto next = *this;
    next.basis_ = {&FindBasis(name, version), {}, {}};
    next.PrepareStatic();
    return next;
  }
  constexpr auto BasisForAtom(std::size_t index, std::string_view name,
                              int version = -1) const {
    ArrayRequire(index < atoms, ArrayErrorCode::kBounds);
    auto next = *this;
    next.atoms_[index].basis = {&FindBasis(name, version), {}, {}};
    next.PrepareStatic();
    return next;
  }
  constexpr auto BasisFile(std::string_view path) const {
    ArrayRequire(!path.empty(), ArrayErrorCode::kLayout);
    auto next = *this;
    next.basis_ = {nullptr, path, {}};
    next.layout_ = {};
    return next;
  }
  constexpr auto Basis(BasisView basis) const {
    auto next = *this;
    next.basis_ = {nullptr, {}, basis};
    next.layout_ = {};
    return next;
  }
  constexpr auto BasisForAtom(std::size_t index, BasisView basis) const {
    ArrayRequire(index < atoms, ArrayErrorCode::kBounds);
    auto next = *this;
    next.atoms_[index].basis = {nullptr, {}, basis};
    next.layout_ = {};
    return next;
  }
  constexpr auto Nucleus(std::size_t index, NuclearModel model,
                         double zeta) const {
    ArrayRequire(index < atoms, ArrayErrorCode::kBounds);
    auto next = *this;
    next.atoms_[index].nucleus.model = model;
    next.atoms_[index].nucleus.zeta = zeta;
    next.PrepareStatic();
    return next;
  }
  constexpr auto Charge(std::int64_t charge) const {
    auto next = *this;
    next.charge_ = charge;
    next.PrepareStatic();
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
    next.PrepareStatic();
    return next;
  }
  constexpr auto Bohr() const {
    auto next = *this;
    next.unit_ = LengthUnit::kBohr;
    next.PrepareStatic();
    return next;
  }
  constexpr std::size_t NumAtoms() const {
    return atoms;
  }
  constexpr const MoleAtom& Center(std::size_t i) const {
    ArrayRequire(i < atoms, ArrayErrorCode::kBounds);
    return atoms_[i];
  }
  constexpr const MoleBasisSelection& Selection(std::size_t i) const {
    const auto& atom = Center(i);
    return atom.basis.IsSet() ? atom.basis : basis_;
  }
  template <class Emit>
  constexpr void ForEachShell(Emit&& emit) const {
    for (auto i = 0UZ; i < atoms; ++i) {
      const auto& selection = Selection(i);
      if (selection.none) {
        continue;
      }
      const auto z = atoms_[i].element;
      if (selection.catalog) {
        const auto shells = ElementShells(*selection.catalog, z);
        for (auto j = 0UZ; j < shells.count; ++j) {
          emit(shells[j]);
        }
      } else {
        bool found = false;
        for (const auto& shell : selection.custom.shells) {
          if (shell.element == z) {
            emit(shell);
            found = true;
          }
        }
        if (!found) {
          throw BasisError(
              "Mole", 0, z, 0,
              "static layout requires an element in a named or embedded basis");
        }
      }
    }
  }
  constexpr BasisLayoutCounts Counts() const {
    if (layout_.shells) {
      return layout_;
    }
    BasisLayoutCounts result;
    ForEachShell([&](const auto& shell) { CountBasisShell(result, shell); });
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
    std::size_t index = 0;
    AORange range{};
    ForEachShell([&](const auto& radial) {
      if (index++ <= shell) {
        range.begin = range.end;
        range.end = ArraySizeAdd(
            range.begin,
            ArrayMultiply(radial.nctr, AngularSize(radial.l, representation)));
      }
    });
    ArrayRequire(shell < index, ArrayErrorCode::kBounds);
    return range;
  }
  constexpr MolePlan<atoms> Prepare() const {
    MolePlan<atoms> plan;
    plan.slots_ = BindMoleCenters(atoms_, basis_, plan.assignments_,
                                  plan.centers_, plan.selections_);
    plan.max_memory_ = max_memory_;
    plan.charge_ = charge_;
    plan.electrons_ = layout_.shells
                          ? electrons_
                          : MoleElectronCount(plan.centers_, charge_, unit_);
    ConvertCentersToBohr(plan.centers_, unit_);
    plan.memory_ = PlanMoleMemory(atoms, plan.slots_, Counts());
    BasisLoadPlan bases;
    for (auto i = 0UZ; i < plan.slots_; ++i) {
      const auto& choice = plan.selections_[i];
      const auto& view = choice.custom;
      const auto counts =
          choice.catalog
              ? choice.catalog->Counts()
              : BasisCounts{view.shells.size(), view.exponents.size(),
                            view.coefficients.size()};
      bases.Add(counts, choice.catalog, choice.compiled);
    }
    const auto metadata = ArrayMultiply(
        plan.slots_, sizeof(MoleBasisStorage) + sizeof(BasisView));
    plan.compiled_ = bases.compiled;
    plan.load_peak_ = ArraySizeAdd(metadata, bases.peak);
    plan.resident_ = ArraySizeAdd(ArraySizeAdd(metadata, bases.payload),
                                  plan.memory_.payload_bytes);
    return plan;
  }
  Mole Build() const {
    for (auto i = 0UZ; i < atoms; ++i) {
      if (!Selection(i).file.empty()) {
        return BuildMole(atoms_, basis_, charge_, unit_, kBasisCatalogSnapshot,
                         max_memory_);
      }
    }
    return Prepare().Build();
  }

 private:
  friend class Mole;
  template <std::size_t>
  friend class MoleSpec;
  // A constexpr specification may cross a runtime constructor by reference.
  // Only cache complete, immutable catalog choices, never a borrowed view.
  constexpr void PrepareStatic() {
    layout_ = {};
    if consteval {
      std::array<NuclearCenter, atoms> centers{};
      for (auto i = 0UZ; i < atoms; ++i) {
        const auto& choice = Selection(i);
        if (!choice.none &&
            (!choice.catalog ||
             !LookupShells(*choice.catalog, atoms_[i].element).count)) {
          return;
        }
        centers[i] = atoms_[i].nucleus;
      }
      // A charged fragment can still acquire more nuclei before Prepare.
      if (charge_ > 0 &&
          as<std::uint64_t>(charge_) > MoleElectronCount(centers, 0, unit_)) {
        return;
      }
      layout_ = Counts();
      electrons_ = MoleElectronCount(centers, charge_, unit_);
    }
  }
  std::array<MoleAtom, atoms> atoms_{};
  BasisLayoutCounts layout_{};
  std::uint64_t electrons_ = 0;
  MoleBasisSelection basis_;
  std::int64_t charge_ = 0;
  LengthUnit unit_ = LengthUnit::kAngstrom;
  std::size_t max_memory_ = kDefaultMoleMaxMemory;
};

constexpr MoleSpec<0> Mole::Create() {
  return {};
}

inline MemoryResult<BasisData> LoadMoleBasis(
    const MoleBasisSelection& selection, Allocator allocator,
    std::size_t byte_limit) {
  if (!selection.catalog && selection.file.empty()) {
    return BasisData::Clone(selection.custom, allocator);
  }
  auto storage =
      Buffer<char>::CreateForOverwrite(allocator, selection.PathBytes());
  if (!storage) {
    return MemoryResult<BasisData>(storage.Error());
  }
  const auto path = storage.Value().Data();
  auto* end = path;
  for (const auto part : selection.PathParts()) {
    end = std::ranges::copy(part, end).out;
  }
  *end = '\0';
  const auto limit = selection.catalog
                         ? std::min(byte_limit, selection.catalog->source_bytes)
                         : byte_limit;
  auto text = ReadBasisText(path, allocator, limit);
  if (!text) {
    return MemoryResult<BasisData>(text.Error());
  }
  const std::string_view input(text.Value().Data(), text.Value().Size());
  auto data = selection.catalog
                  ? BasisData::ParseSizedNwchem(input, path, allocator,
                                                selection.catalog->Counts())
                  : BasisData::ParseNwchem(input, path, allocator);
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
        views_(&resource_) {}
  MoleOwner(const MoleOwner&) = delete;
  MoleOwner& operator=(const MoleOwner&) = delete;
  ~MoleOwner() = default;
  Allocator GetAllocator() const {
    return budget_.GetAllocator();
  }
  std::size_t LiveBytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t PeakBytes() const {
    return budget_.Stats().peak_bytes;
  }
  std::size_t AvailableBytes() const {
    return budget_.AvailableBytes();
  }
  std::size_t AvailableBytes(std::size_t process_limit) const {
    return process_limit >= resources_->Limit()
               ? AvailableBytes()
               : std::min(AvailableBytes(),
                          resources_->AvailableBytes(process_limit));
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
        owned->views_.push_back(clone.Value().View());
        owned->payloads_.emplace_back(std::move(clone).Value());
      }
      owner = std::move(owned);
    }
    return Mole(input.assignments, owner->views_, centers, input.charge, unit,
                owner, owner->GetAllocator(), input.max_memory);
  }
  Mole Build(std::span<const MoleAtom> atoms, MoleBasisSelection fallback,
             std::int64_t charge, LengthUnit unit,
             std::shared_ptr<const MoleOwner> owner) {
    std::pmr::vector<CenterBasis> assignments(atoms.size(), &resource_);
    std::pmr::vector<NuclearCenter> centers(atoms.size(), &resource_);
    std::pmr::vector<MoleBasisSelection> selections(atoms.size(), &resource_);
    const auto count =
        BindMoleCenters(atoms, fallback, assignments, centers, selections);
    return Build(assignments, centers, std::span(selections).first(count),
                 charge, unit, std::move(owner));
  }

 private:
  template <std::size_t>
  friend class MolePlan;
  friend class AuxiliaryBasis;
  std::pair<MoleBasisStorage, BasisView> BindBasis(
      const MoleBasisSelection& selection) const {
    if (selection.compiled) {
      ArrayRequire(selection.catalog != nullptr, ArrayErrorCode::kLayout);
      const auto& entry = *selection.catalog;
      return {CompiledMoleBasis{ReserveExternalBytes(entry.CompiledBytes()),
                                selection.catalog, selection.fits},
              selection.compiled.View(entry)};
    }
    auto data =
        LoadMoleBasis(selection, GetAllocator(), MoleMemoryBytes(max_memory_));
    if (!data) {
      throw std::bad_alloc{};
    }
    const auto view = data.Value().View();
    return {std::move(data).Value(), view};
  }

  Mole Build(std::span<const CenterBasis> assignments,
             std::span<const NuclearCenter> centers,
             std::span<const MoleBasisSelection> selections,
             std::int64_t charge, LengthUnit unit,
             std::shared_ptr<const MoleOwner> owner,
             std::optional<Mole::Prepared> prepared = {}) {
    ArrayRequire(owner.get() == this && views_.empty(),
                 ArrayErrorCode::kLayout);
    payloads_.reserve(selections.size());
    views_.reserve(selections.size());
    for (const auto& selection : selections) {
      auto [storage, view] = BindBasis(selection);
      payloads_.push_back(std::move(storage));
      views_.push_back(view);
    }
    for (const auto& atom : assignments) {
      if (!atom.HasBasis()) {
        continue;
      }
      const auto slot = atom.basis_slot;
      const auto& selection = selections[slot];
      if (selection.catalog && !selection.compiled) {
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
    }
    return Mole(assignments, views_, centers, charge, unit, std::move(owner),
                GetAllocator(), max_memory_, {}, prepared);
  }

  DefaultResourceLease resources_;
  mutable BudgetAllocator<true> budget_;
  mutable SharedMemoryReservations programs_;
  std::size_t max_memory_;
  PmrResource resource_;
  std::pmr::vector<MoleBasisStorage> payloads_;
  std::pmr::vector<BasisView> views_;
};

template <std::size_t atoms>
Mole MolePlan<atoms>::Build() const {
  auto owner = MoleOwner::Create(max_memory_);
  ArrayRequire(PeakBytes() <= owner->AvailableBytes(),
               ArrayErrorCode::kWorkspace);
  return owner->Build(assignments_, centers_,
                      std::span(selections_).first(slots_), charge_,
                      LengthUnit::kBohr, owner, {{memory_, electrons_}});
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

inline std::size_t Mole::AvailableBytes(std::size_t process_limit) const {
  ArrayRequire(as<bool>(owner_), ArrayErrorCode::kWorkspace);
  return owner_->AvailableBytes(process_limit);
}

inline Mole Mole::WithGeometry(std::span<const NuclearCenter> centers,
                               LengthUnit unit) const {
  // Preserve the selected integral source across method/result snapshots.
  // Geometry changes require a new fit, even when the basis is unchanged.
  if (owner_ && unit == LengthUnit::kBohr &&
      centers.data() == centers_.data() && centers.size() == centers_.size()) {
    return Mole(assignments_, bases_, centers, charge_, unit, owner_,
                allocator_, max_memory_, coulomb_, {}, this);
  }
  return MoleOwner::Snapshot(View(), centers, unit, owner_);
}

}  // namespace autoqc
#endif  // AUTOQC_MOLE_BUILDER_HPP
