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

// Numeric arrays remain in versioned files; only indexed topology is public.
struct BasisCatalogEntry {
  std::string_view name;
  int version;
  std::string_view file, reason, identity_hex;
  std::size_t elements_offset, elements_count;
  AoRepresentation representation;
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
constexpr const BasisCatalogEntry& FindBasis(std::string_view name,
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
  if (!match) {
    throw BasisError(name, 0, 0, 0, "unknown installed basis name or version");
  }
  if (!match->reason.empty()) {
    throw BasisError(name, 0, 0, 0, match->reason);
  }
  return *match;
}

template <std::size_t chunks>
constexpr std::size_t CatalogWord(
    const std::array<std::string_view, chunks>& data, std::size_t offset,
    std::size_t bytes) {
  std::size_t result = 0;
  for (std::size_t b = 0; b < bytes; ++b) {
    const auto index = offset + b;
    result |=
        as<std::size_t>(as<unsigned char>(data[index / 4096][index % 4096]))
        << (8 * b);
  }
  return result;
}

struct CatalogShells {
  std::uint32_t element;
  std::size_t offset, count;
  constexpr RadialShell operator[](std::size_t index) const {
    ArrayRequire(index < count, ArrayErrorCode::kBounds);
    const auto start = offset + index * 3;
    return {element,
            as<std::uint32_t>(CatalogWord(kCatalogTopology, start, 1)),
            CatalogWord(kCatalogTopology, start + 1, 1),
            CatalogWord(kCatalogTopology, start + 2, 1),
            0,
            0};
  }
};

constexpr CatalogShells ElementShells(const BasisCatalogEntry& basis,
                                      std::uint32_t element) {
  std::size_t lo = 0, hi = basis.elements_count;
  while (lo < hi) {
    const auto mid = lo + (hi - lo) / 2;
    const auto record = basis.elements_offset + mid * 7;
    if (CatalogWord(kCatalogElements, record, 1) < element) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo < basis.elements_count) {
    const auto record = basis.elements_offset + lo * 7;
    if (CatalogWord(kCatalogElements, record, 1) == element) {
      return {element, CatalogWord(kCatalogElements, record + 1, 4),
              CatalogWord(kCatalogElements, record + 5, 2)};
    }
  }
  throw BasisError(basis.name, 0, element, 0, "element absent from this basis");
}

}  // namespace autoqc
#endif  // AUTOQC_BASIS_CATALOG_HPP
