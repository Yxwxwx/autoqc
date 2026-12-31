#ifndef AUTOQC_BASIS_CATALOG_HPP
#define AUTOQC_BASIS_CATALOG_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "mol/basis.hpp"  // IWYU pragma: export
#include "utils/cast.hpp"

namespace autoqc {

// The catalog index stays small. Numerical arrays are compiled separately.
struct BasisCatalogEntry {
  std::string_view name;
  int version;
  std::string_view file, reason, identity_hex;
  std::size_t elements_offset, elements_count;
  AoRepresentation representation;
  std::size_t shells, exponents, coefficients, source_bytes;
  constexpr BasisCounts Counts() const {
    return {shells, exponents, coefficients, representation};
  }
  constexpr std::size_t CompiledBytes() const {
    return ArraySizeAdd(
        ArraySizeAdd(Counts().Bytes(), sizeof(PreparedBasis)),
        ArraySizeAdd(ArrayMultiply(shells, sizeof(PreparedBasis::Shell)),
                     ArrayMultiply(coefficients, sizeof(double))));
  }
  constexpr BasisIdentity Identity() const {
    BasisIdentity result;
    std::array digests{&result.source_hash, &result.value_hash,
                       &result.layout_hash};
    const auto digit = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    for (std::size_t d = 0; d < digests.size(); ++d) {
      for (std::size_t b = 0; b < 32; ++b) {
        const auto i = d * 64 + b * 2;
        (*digests[d])[b] = as<std::uint8_t>(16 * digit(identity_hex[i]) +
                                            digit(identity_hex[i + 1]));
      }
    }
    return result;
  }
};

}  // namespace autoqc

#include "mol/basis_catalog_data.hpp"  // IWYU pragma: export

namespace autoqc {

constexpr int CompareBasisName(std::string_view a, std::string_view b) {
  for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
    const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
    if (lower(a[i]) != lower(b[i])) {
      return lower(a[i]) < lower(b[i]) ? -1 : 1;
    }
  }
  return a.size() < b.size() ? -1 : (a.size() == b.size() ? 0 : 1);
}

// O(log versions + versions of this name); the installation locks the default.
constexpr const BasisCatalogEntry* LookupBasis(std::string_view name,
                                               int version = -1) {
  std::size_t lo = 0, hi = kBasisCatalog.size();
  while (lo < hi) {
    const auto mid = lo + (hi - lo) / 2;
    if (CompareBasisName(kBasisCatalog[mid].name, name) < 0) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const BasisCatalogEntry* match = nullptr;
  for (; lo < kBasisCatalog.size() &&
         CompareBasisName(kBasisCatalog[lo].name, name) == 0;
       ++lo) {
    if (version == -1 || kBasisCatalog[lo].version == version) {
      match = &kBasisCatalog[lo];
    }
  }
  return match;
}
constexpr const BasisCatalogEntry& FindBasis(std::string_view name,
                                             int version = -1) {
  const auto* match = LookupBasis(name, version);
  if (!match) {
    throw BasisError(name, 0, 0, 0, "unknown installed basis name or version");
  }
  if (!match->reason.empty()) {
    throw BasisError(name, 0, 0, 0, match->reason);
  }
  return *match;
}

// Only constant evaluation can bind a trusted static payload. Runtime names
// retain the versioned file path without pulling every archive member in.
class CatalogPayload {
 public:
  constexpr CatalogPayload() = default;
  constexpr explicit CatalogPayload(const BasisCatalogEntry* entry) {
    if consteval {
      if (entry) {
        view_ = CompiledBasis(*entry);
        entry_ = view_ ? entry : nullptr;
      }
    }
  }
  constexpr explicit operator bool() const {
    return view_ != nullptr;
  }
  constexpr const BasisCatalogEntry* Entry() const {
    return entry_;
  }
  const BasisView& View(const BasisCatalogEntry& entry) const {
    if (!view_ || !view_->Prepared() || !entry.reason.empty() ||
        view_->shells.size() != entry.shells ||
        view_->exponents.size() != entry.exponents ||
        view_->coefficients.size() != entry.coefficients ||
        view_->identity != entry.Identity() ||
        view_->representation != entry.representation) {
      throw BasisError(entry.name, 0, 0, 0,
                       "compiled payload identity differs from catalog");
    }
    return *view_;
  }

 private:
  const BasisView* view_ = nullptr;
  const BasisCatalogEntry* entry_ = nullptr;
};

template <std::size_t chunks>
constexpr std::size_t CatalogWord(
    const std::array<std::string_view, chunks>& data, std::size_t offset,
    std::size_t bytes) {
  ArrayRequire(bytes <= sizeof(std::size_t), ArrayErrorCode::kOverflow);
  std::size_t result = 0;
  for (std::size_t b = 0; b < bytes; ++b) {
    const auto index = offset + b;
    ArrayRequire(
        index / 4096 < chunks && index % 4096 < data[index / 4096].size(),
        ArrayErrorCode::kBounds);
    result |=
        as<std::size_t>(as<unsigned char>(data[index / 4096][index % 4096]))
        << (8 * b);
  }
  return result;
}

struct CatalogShells {
  std::uint32_t element;
  std::size_t offset, count, autoaux_offset;
  constexpr RadialShell operator[](std::size_t index) const {
    ArrayRequire(index < count, ArrayErrorCode::kBounds);
    const auto start = ArraySizeAdd(offset, ArrayMultiply(index, 3));
    return {element,
            as<std::uint32_t>(CatalogWord(kCatalogTopology, start, 1)),
            CatalogWord(kCatalogTopology, start + 1, 1),
            CatalogWord(kCatalogTopology, start + 2, 1),
            0,
            0};
  }
};

constexpr CatalogShells LookupShells(const BasisCatalogEntry& basis,
                                     std::uint32_t element) {
  std::size_t lo = 0, hi = basis.elements_count;
  while (lo < hi) {
    const auto mid = lo + (hi - lo) / 2;
    const auto record =
        ArraySizeAdd(basis.elements_offset, ArrayMultiply(mid, 11));
    if (CatalogWord(kCatalogElements, record, 1) < element) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo < basis.elements_count) {
    const auto record =
        ArraySizeAdd(basis.elements_offset, ArrayMultiply(lo, 11));
    if (CatalogWord(kCatalogElements, record, 1) == element) {
      return {element, CatalogWord(kCatalogElements, record + 1, 4),
              CatalogWord(kCatalogElements, record + 5, 2),
              CatalogWord(kCatalogElements, record + 7, 4)};
    }
  }
  return {};
}
constexpr CatalogShells ElementShells(const BasisCatalogEntry& basis,
                                      std::uint32_t element) {
  const auto shells = LookupShells(basis, element);
  if (!shells.count) {
    throw BasisError(basis.name, 0, element, 0,
                     "element absent from this basis");
  }
  return shells;
}

// Same priority for SDK bindings and the dynamic file fallback. Element
// coverage can differ even between two fits for the same orbital basis.
constexpr std::array<const BasisCatalogEntry*, 3> FitCandidates(
    const BasisCatalogEntry& orbital) {
  const auto name = orbital.name;
  static constexpr auto kLongest = [] {
    std::size_t length = 0;
    for (const auto& entry : kBasisCatalog) {
      length = std::max(length, entry.name.size());
    }
    return length;
  }();
  if (name.size() > kLongest) {
    return {};
  }
  std::array<char, kLongest + 6> key{};
  std::ranges::copy(name, key.begin());
  const auto fit = [&](std::string_view suffix) {
    std::ranges::copy(suffix, key.begin() + name.size());
    return LookupBasis({key.data(), name.size() + suffix.size()});
  };
  const bool universal = name.starts_with("def2-") ||
                         name.starts_with("sto-") || name == "3-21g" ||
                         name.starts_with("6-31");
  return {fit("-jkfit"), fit("-rifit"),
          universal ? LookupBasis("def2-universal-jkfit") : nullptr};
}

constexpr const BasisCatalogEntry* DefaultFit(const BasisCatalogEntry* orbital,
                                              std::uint32_t z) {
  if (orbital) {
    for (const auto* entry : FitCandidates(*orbital)) {
      if (entry && entry->reason.empty() && LookupShells(*entry, z).count) {
        return entry;
      }
    }
  }
  return nullptr;
}

}  // namespace autoqc
#endif  // AUTOQC_BASIS_CATALOG_HPP
