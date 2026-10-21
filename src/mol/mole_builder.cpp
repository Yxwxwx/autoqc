#include "mol/mole_builder.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "utils/resources.hpp"

namespace autoqc {

static std::pmr::string BasisDirectory(std::pmr::memory_resource* resource) {
  std::pmr::string path(resource);
#if defined(_WIN32)
  HMODULE module = nullptr;
  std::array<char, 32768> name{};
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCSTR>(&BuildMole), &module)) {
    throw BasisError("SDK", 0, 0, 0, "cannot locate installed SDK library");
  }
  const auto size =
      GetModuleFileNameA(module, name.data(), static_cast<DWORD>(name.size()));
  ArrayRequire(size && size < name.size(), ArrayErrorCode::kBackend);
  path.assign(name.data(), size);
#else
  Dl_info info{};
  if (!dladdr(reinterpret_cast<const void*>(&BuildMole), &info) ||
      !info.dli_fname) {
    throw BasisError("SDK", 0, 0, 0, "cannot locate installed SDK library");
  }
  path.assign(info.dli_fname);
#endif
  const auto slash = path.find_last_of("/\\");
  ArrayRequire(slash != std::string_view::npos, ArrayErrorCode::kBackend);
  path.resize(slash + 1);
  path.append(AUTOQC_BASIS_FROM_LIBRARY);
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
      path = BasisDirectory(&resource_);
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

Mole::Mole(std::span<const CenterBasis> assignments,
           std::span<const BasisView> bases,
           std::span<const NuclearCenter> centers, std::int64_t charge,
           LengthUnit unit, std::shared_ptr<const MoleOwner> owner,
           Allocator allocator)
    : Mole(assignments, bases, centers, charge, unit, allocator) {
  owner_ = std::move(owner);
}

Mole BuildMole(std::span<const MoleAtom> atoms, MoleBasisSelection basis,
               std::int64_t charge, LengthUnit unit,
               std::string_view expected_catalog) {
  // Keep the library's identity local even if ELF interposes inline constants
  // from a consumer built against another installed header snapshot.
  static constexpr auto kLibrarySnapshot = [] {
    std::array<char, 64> result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
      result[i] = kBasisCatalogSnapshot[i];
    }
    return result;
  }();
  if (expected_catalog !=
      std::string_view(kLibrarySnapshot.data(), kLibrarySnapshot.size())) {
    throw BasisError("SDK", 0, 0, 0,
                     "header/library basis catalog mismatch; rebuild program");
  }
  auto owner = MoleOwner::Create();
  return owner->Build(atoms, basis, charge, unit, owner);
}

Mole Mole::WithGeometry(std::span<const NuclearCenter> centers,
                        LengthUnit unit) const {
  return MoleOwner::Snapshot(View(), centers, unit, owner_);
}

}  // namespace autoqc
