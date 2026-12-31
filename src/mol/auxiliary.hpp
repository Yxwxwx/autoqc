#ifndef AUTOQC_MOL_AUXILIARY_HPP
#define AUTOQC_MOL_AUXILIARY_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "mol/autoaux.hpp"
#include "mol/autoaux_data.hpp"
#include "mol/basis.hpp"
#include "mol/basis_catalog.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"

namespace autoqc {

// One auxiliary assignment per orbital center. Keep ghosts, omit bare nuclei.
// A borrowed Mole's allocator dies with its descriptor. Give the owned
// auxiliary data a resource lease in that case.
class AuxiliaryBasis {
 public:
  // Capture literal requests before crossing the runtime DF boundary.
  struct Request {
    std::string_view name;
    CatalogPayload compiled;
    constexpr Request() = default;
    explicit(false) constexpr Request(
        const std::convertible_to<std::string_view> auto& text)
        : name(text) {
      if consteval {
        compiled = CatalogPayload(LookupBasis(name));
      }
    }
    template <std::size_t n>
    explicit(false) consteval Request(const char (&text)[n])
        : name(text), compiled(LookupBasis(name)) {}
  };

  static constexpr AutoAuxPlan AutoAux(const BasisCatalogEntry& orbital,
                                       std::uint32_t z) {
    auto offset = ElementShells(orbital, z).autoaux_offset;
    AutoAuxPlan plan{z, CatalogWord(kCatalogAutoAux, offset++, 1)};
    ArrayRequire(plan.size && plan.size <= plan.channels.size(),
                 ArrayErrorCode::kLayout);
    for (auto& channel : std::span(plan.channels).first(plan.size)) {
      const auto bits =
          as<std::uint64_t>(CatalogWord(kCatalogAutoAux, offset, 4)) |
          (as<std::uint64_t>(CatalogWord(kCatalogAutoAux, offset + 4, 4))
           << 32);
      channel = {std::bit_cast<double>(bits),
                 CatalogWord(kCatalogAutoAux, offset + 8, 2)};
      offset += 10;
    }
    return plan;
  }

  struct Plan {
    std::string_view name;
    BasisLayoutCounts layout;
    std::size_t centers = 0, slots = 0, resident_bytes = 0, peak_bytes = 0;
    std::size_t compiled_bytes = 0;
    const BasisCatalogEntry* bound = nullptr;
    CatalogPayload compiled;
  };

  template <std::size_t capacity>
  struct Prepared : Plan {
    std::array<CatalogPayload, capacity> bindings{};
  };

  template <std::size_t atoms, std::size_t capacity = atoms>
  static constexpr Prepared<capacity> Prepare(const MoleSpec<atoms>& spec,
                                              std::string_view name = {}) {
    Prepared<capacity> result;
    result.centers = atoms;
    const auto* requested = Requested(name);
    result.name = requested      ? requested->name
                  : name.empty() ? std::string_view{}
                                 : std::string_view("autoaux");
    std::array<const BasisCatalogEntry*, atoms> chosen{};
    BasisLoadPlan bases;
    for (auto i = 0UZ; i < atoms; ++i) {
      const auto& selection = spec.Selection(i);
      if (selection.none) {
        continue;
      }
      const auto z = spec.Center(i).element;
      const auto* orbital =
          selection.catalog ? selection.catalog : Installed(selection.custom);
      const auto* entry = name.empty() ? DefaultFit(orbital, z) : requested;
      chosen[i] = entry;
      bool unique = true;
      for (auto j = 0UZ; j < i; ++j) {
        if (spec.Selection(j).none) {
          continue;
        }
        if (entry ? entry == chosen[j]
                  : (z == spec.Center(j).element &&
                     selection.SameBasis(spec.Selection(j)))) {
          unique = false;
          break;
        }
      }
      if (entry) {
        const auto shells = ElementShells(*entry, z);
        for (auto j = 0UZ; j < shells.count; ++j) {
          CountBasisShell(result.layout, shells[j]);
        }
        if (unique) {
          ArrayRequire(result.slots < capacity, ArrayErrorCode::kShape);
          const CatalogPayload payload(entry);
          result.bindings[result.slots] = payload;
          if (!result.bound) {
            result.bound = entry;
            result.compiled = payload;
          }
          bases.Add(entry->Counts(), entry, payload);
        }
      } else {
        if (!orbital) {
          throw BasisError(
              "AutoAux", 0, z, 0,
              "static AutoAux requires an installed orbital basis");
        }
        const auto aux = AutoAux(*orbital, z);
        aux.ForEach([&](const auto& radial, double) {
          CountBasisShell(result.layout, radial);
        });
        if (unique) {
          const auto n = aux.NumShells();
          bases.Add({n, n, 1}, nullptr);
        }
      }
      result.slots += as<std::size_t>(unique);
    }
    ArrayRequire(result.layout.shells != 0, ArrayErrorCode::kLayout);
    const auto descriptors = ArrayMultiply(result.slots, sizeof(Slot));
    const auto tmp =
        ArraySizeAdd(ArrayMultiply(atoms, sizeof(CenterBasis)),
                     ArrayMultiply(result.slots, sizeof(BasisView)));
    const auto storage =
        PlanMoleMemory(atoms, result.slots, result.layout).payload_bytes;
    result.resident_bytes =
        ArraySizeAdd(descriptors, ArraySizeAdd(bases.payload, storage));
    result.compiled_bytes = bases.compiled;
    result.peak_bytes = ArraySizeAdd(
        tmp,
        std::max(result.resident_bytes, ArraySizeAdd(descriptors, bases.peak)));
    return result;
  }
  template <std::size_t atoms>
  static constexpr BasisLayoutCounts Counts(const MoleSpec<atoms>& spec,
                                            std::string_view name = {}) {
    return Prepare(spec, name).layout;
  }

  explicit AuxiliaryBasis(const Mole& primary, Request request = {})
      : AuxiliaryBasis(primary, request, nullptr) {}
  AuxiliaryBasis(const Plan& plan, const Mole& primary)
      : AuxiliaryBasis(primary, plan.name, &plan) {}
  template <std::size_t capacity>
  AuxiliaryBasis(const Prepared<capacity>& plan, const Mole& primary)
      : AuxiliaryBasis(primary, plan.name, &plan, plan.bindings) {}

 private:
  friend class DF;
  using Slot = std::pair<std::string_view, MoleBasisStorage>;
  AuxiliaryBasis(const Mole& primary, Request request, const Plan* plan,
                 std::span<const CatalogPayload> bindings = {})
      : owner_(primary.ResourceOwner()
                   ? primary.ResourceOwner()
                   : MoleOwner::Create(primary.View().max_memory)),
        resource_(owner_->GetAllocator()),
        slots_(&resource_),
        molecule_(Build(primary, request, plan, bindings)) {
    if (plan) {
      const auto& layout = molecule_.View().layout.counts;
      ArrayRequire(layout == plan->layout && slots_.size() == plan->slots,
                   ArrayErrorCode::kLayout);
    }
  }
  Mole Build(const Mole& primary, Request request, const Plan* plan,
             std::span<const CatalogPayload> bindings) {
    const auto input = primary.View();
    const auto allocator = owner_->GetAllocator();
    const auto name = request.name;
    const auto* requested = Requested(name);
    if (plan) {
      ArrayRequire(plan->centers == input.assignments.size() &&
                       plan->slots > 0 && plan->slots <= plan->centers &&
                       plan->resident_bytes <= plan->peak_bytes,
                   ArrayErrorCode::kLayout);
      ArrayRequire(plan->peak_bytes <= allocator.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
    }
    std::pmr::vector<CenterBasis> centers(&resource_);
    centers.reserve(input.assignments.size());
    std::pmr::vector<BasisView> views(&resource_);
    if (plan) {
      slots_.reserve(plan->slots);
      views.reserve(plan->slots);
    }
    for (const auto center : input.assignments) {
      if (!center.HasBasis()) {
        centers.push_back(center);
        continue;
      }
      const auto z = center.element;
      std::size_t prev = 0;
      while (prev < centers.size() &&
             (input.assignments[prev].element != z ||
              input.assignments[prev].basis_slot != center.basis_slot)) {
        ++prev;
      }
      if (prev < centers.size()) {
        centers.push_back(centers[prev]);
        continue;
      }
      const auto orbital = input.bases[center.basis_slot];
      const auto* stored =
          center.basis_slot < owner_->payloads_.size() &&
                  orbital.shells.data() ==
                      owner_->views_[center.basis_slot].shells.data()
              ? std::get_if<CompiledMoleBasis>(
                    &owner_->payloads_[center.basis_slot])
              : nullptr;
      const auto* installed = requested ? nullptr
                              : stored  ? stored->orbital
                                        : Installed(orbital);
      const auto* entry = name.empty() ? DefaultFit(installed, z) : requested;
      if (entry) {
        (void)ElementShells(*entry, z);
        const auto found = std::ranges::find(slots_, entry->name, &Slot::first);
        if (found != slots_.end()) {
          centers.push_back({z, as<std::size_t>(found - slots_.begin())});
          continue;
        }
      }
      ArrayRequire(!plan || slots_.size() < plan->slots,
                   ArrayErrorCode::kLayout);
      centers.push_back({z, views.size()});
      if (entry) {
        auto compiled =
            plan && plan->bound == entry ? plan->compiled : request.compiled;
        if (!bindings.empty()) {
          ArrayRequire(slots_.size() < bindings.size(),
                       ArrayErrorCode::kLayout);
          compiled = bindings[slots_.size()];
        } else if (stored && !compiled && name.empty()) {
          for (const auto candidate : stored->fits) {
            if (candidate.Entry() == entry) {
              compiled = candidate;
              break;
            }
          }
        }
        auto [storage, view] =
            owner_->BindBasis({entry, {}, {}, false, compiled});
        slots_.emplace_back(entry->name, std::move(storage));
        views.push_back(view);
      } else {
        auto data = (installed ? AutoAux(*installed, z)
                               : PrepareAutoAux(orbital, z, &resource_))
                        .Build(orbital.identity.source_hash, allocator);
        if (!data) {
          throw std::bad_alloc{};
        }
        views.push_back(data.Value().View());
        slots_.emplace_back("autoaux", std::move(data).Value());
      }
    }
    ArrayRequire(!views.empty(), ArrayErrorCode::kLayout);
    // The primary owns the nuclear data. Rebind the basis independently of
    // the caller's plan, which might belong to a different primary.
    const auto storage = PlanMoleMemory(centers.size(), views.size(),
                                        CountBasisLayout(centers, views));
    return Mole(centers, views, input.centers, input.charge, LengthUnit::kBohr,
                owner_, allocator, input.max_memory, {},
                {{storage, input.electrons}});
  }

 public:
  MoleView View() const& {
    return molecule_.View();
  }
  MoleView View() const&& = delete;

  std::string_view Name(std::size_t center) const {
    const auto assignments = View().assignments;
    ArrayRequire(center < assignments.size(), ArrayErrorCode::kBounds);
    const auto slot = assignments[center].basis_slot;
    return slot == kNoBasis ? std::string_view{} : slots_[slot].first;
  }

 private:
  static constexpr const BasisCatalogEntry* Requested(std::string_view name) {
    return name.empty() || CompareBasisName(name, "autoaux") == 0
               ? nullptr
               : &FindBasis(name);
  }

  static constexpr const BasisCatalogEntry* Installed(BasisView basis) {
    for (const auto& entry : kBasisCatalog) {
      if (entry.shells == basis.shells.size() && entry.reason.empty() &&
          entry.Identity() == basis.identity) {
        return &entry;
      }
    }
    return nullptr;
  }

  std::shared_ptr<const MoleOwner> owner_;
  PmrResource resource_;
  std::pmr::vector<Slot> slots_;
  // The fitted payloads live here. Only a borrowing view can escape.
  Mole molecule_;
};

}  // namespace autoqc
#endif  // AUTOQC_MOL_AUXILIARY_HPP
