#ifndef AUTOQC_IC_SPACES_HPP
#define AUTOQC_IC_SPACES_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/point_group.hpp"
#include "wick/contraction.hpp"

namespace autoqc {

// Canonical eight external excitation classes of the internally contracted
// first-order interacting space (FOIS), plus the reference CAS sector used in
// variational FIC-MRCISD.
enum class ICSector : std::uint8_t {
  kCCVV = 0,  // ijrs : (0)'  (-2I,  0A, +2E)
  kCAVV = 1,  // rsi  : (-1)' (-1I, -1A, +2E)
  kCCAV = 2,  // ijr  : (+1)' (-2I, +1A, +1E)
  kAAVV = 3,  // rs   : (0)   ( 0I, -2A, +2E)
  kCCAA = 4,  // ij   : (0)   (-2I, +2A,  0E)
  kCAAV = 5,  // ir   : (0)   (-1I,  0A, +1E) (includes CV single)
  kAAAV = 6,  // r    : (-1)  ( 0I, -1A, +1E) (includes AV single)
  kCAAA = 7,  // i    : (+1)  (-1I, +1A,  0E) (includes CA single)
  kReference = 8,
};

inline constexpr std::size_t kICExternalSectorCount = 8;

inline constexpr std::array<ICSector, kICExternalSectorCount>
    kICExternalSectors{ICSector::kCCVV, ICSector::kCAVV, ICSector::kCCAV,
                       ICSector::kAAVV, ICSector::kCCAA, ICSector::kCAAV,
                       ICSector::kAAAV, ICSector::kCAAA};

enum class ICClassSelection : std::uint8_t { kAll, kWithoutSemiInternal };

constexpr bool ICIncludesSector(ICClassSelection selection, ICSector sector) {
  return selection == ICClassSelection::kAll ||
         (sector != ICSector::kAAAV && sector != ICSector::kCAAA);
}

constexpr std::string_view ICSectorName(ICSector sector) {
  switch (sector) {
    case ICSector::kCCVV:
      return "ijrs";
    case ICSector::kCAVV:
      return "rsi";
    case ICSector::kCCAV:
      return "ijr";
    case ICSector::kAAVV:
      return "rs";
    case ICSector::kCCAA:
      return "ij";
    case ICSector::kCAAV:
      return "ir";
    case ICSector::kAAAV:
      return "r";
    case ICSector::kCAAA:
      return "i";
    case ICSector::kReference:
      return "ref";
  }
  return "unknown";
}

// Particle-number changes (dN_I, dN_A, dN_E) relative to the CAS reference.
constexpr std::array<int, 3> ICSectorDeltaParticles(ICSector sector) {
  switch (sector) {
    case ICSector::kCCVV:
      return {-2, 0, +2};
    case ICSector::kCAVV:
      return {-1, -1, +2};
    case ICSector::kCCAV:
      return {-2, +1, +1};
    case ICSector::kAAVV:
      return {0, -2, +2};
    case ICSector::kCCAA:
      return {-2, +2, 0};
    case ICSector::kCAAV:
      return {-1, 0, +1};
    case ICSector::kAAAV:
      return {0, -1, +1};
    case ICSector::kCAAA:
      return {-1, +1, 0};
    case ICSector::kReference:
      return {0, 0, 0};
  }
  return {0, 0, 0};
}

// Spin-adapted scalar IC families. Symmetric (+) and antisymmetric (-) pairs
// decouple inactive/external pair metrics and match OpenMolcas IPEA families.
enum class ICScalarFamily : std::uint8_t {
  kCCVVPlus = 0,   // i <= j, r <= s : N^+_{ij,rs} (E_{ri}E_{sj} + E_{si}E_{rj})
  kCCVVMinus = 1,  // i <  j, r <  s : 1/2         (E_{ri}E_{sj} - E_{si}E_{rj})
  kCAVVPlus = 2,   // i, r <= s      : N^+_{rs}    (E_{ri}E_{sa} + E_{si}E_{ra})
  kCAVVMinus = 3,  // i, r <  s      : 1/2         (E_{ri}E_{sa} - E_{si}E_{ra})
  kCCAVPlus = 4,   // i <= j, r      : N^+_{ij}    (E_{rj}E_{ai} + E_{ri}E_{aj})
  kCCAVMinus = 5,  // i <  j, r      : 1/2         (E_{rj}E_{ai} - E_{ri}E_{aj})
  kAAVVPlus = 6,   // r <= s, a <= b : N^+_{rs}    (E_{rb}E_{sa} + E_{sb}E_{ra})
  kAAVVMinus = 7,  // r <  s, a <  b : 1/2         (E_{rb}E_{sa} - E_{sb}E_{ra})
  kCCAAPlus = 8,   // i <= j, a <= b : N^+_{ij}    (E_{bi}E_{aj} + E_{bj}E_{ai})
  kCCAAMinus = 9,  // i <  j, a <  b : 1/2         (E_{bi}E_{aj} - E_{bj}E_{ai})
  kCAAV = 10,      // i, r           : {E_{ri}, E_{ri}E_{ab}, E_{ai}E_{rb}}
  kAAAV = 11,      // r              : {E_{ra}, E_{rb}E_{ac}}
  kCAAA = 12,      // i              : {E_{ai}, E_{bi}E_{ac}}
};

inline constexpr std::size_t kICScalarFamilyCount = 13;

constexpr ICSector ICScalarFamilySector(ICScalarFamily family) {
  switch (family) {
    case ICScalarFamily::kCCVVPlus:
    case ICScalarFamily::kCCVVMinus:
      return ICSector::kCCVV;
    case ICScalarFamily::kCAVVPlus:
    case ICScalarFamily::kCAVVMinus:
      return ICSector::kCAVV;
    case ICScalarFamily::kCCAVPlus:
    case ICScalarFamily::kCCAVMinus:
      return ICSector::kCCAV;
    case ICScalarFamily::kAAVVPlus:
    case ICScalarFamily::kAAVVMinus:
      return ICSector::kAAVV;
    case ICScalarFamily::kCCAAPlus:
    case ICScalarFamily::kCCAAMinus:
      return ICSector::kCCAA;
    case ICScalarFamily::kCAAV:
      return ICSector::kCAAV;
    case ICScalarFamily::kAAAV:
      return ICSector::kAAAV;
    case ICScalarFamily::kCAAA:
      return ICSector::kCAAA;
  }
  return ICSector::kReference;
}

constexpr std::string_view ICScalarFamilyName(ICScalarFamily family) {
  switch (family) {
    case ICScalarFamily::kCCVVPlus:
      return "ijrs+";
    case ICScalarFamily::kCCVVMinus:
      return "ijrs-";
    case ICScalarFamily::kCAVVPlus:
      return "rsi+";
    case ICScalarFamily::kCAVVMinus:
      return "rsi-";
    case ICScalarFamily::kCCAVPlus:
      return "ijr+";
    case ICScalarFamily::kCCAVMinus:
      return "ijr-";
    case ICScalarFamily::kAAVVPlus:
      return "rs+";
    case ICScalarFamily::kAAVVMinus:
      return "rs-";
    case ICScalarFamily::kCCAAPlus:
      return "ij+";
    case ICScalarFamily::kCCAAMinus:
      return "ij-";
    case ICScalarFamily::kCAAV:
      return "ir";
    case ICScalarFamily::kAAAV:
      return "r";
    case ICScalarFamily::kCAAA:
      return "i";
  }
  return "unknown";
}

// Universal pair normalization factor N^+_{p,q} = 1 / (2 * sqrt(1 +
// delta_{pq})) or N^+_{ij,rs} = 1 / (2 * sqrt((1 + delta_{ij}) * (1 +
// delta_{rs}))), which makes the active metric and active Dyall commutator
// strictly independent of whether p == q or p < q!
inline double ICScalarSymmetricPairScale(bool equal_first,
                                         bool equal_second = false) {
  const double denom =
      as<double>((1 + as<int>(equal_first)) * (1 + as<int>(equal_second)));
  return 0.5 / std::sqrt(denom);
}

struct ICSpaceDimensions {
  std::size_t n_inactive = 0;
  std::size_t n_active = 0;
  std::size_t n_external = 0;
  std::size_t n_frozen = 0;
  std::size_t n_active_electrons = 0;

  constexpr std::size_t Total() const {
    return ArraySizeAdd(ArraySizeAdd(n_inactive, n_active), n_external);
  }
  constexpr std::size_t CorrelatedOrbitals() const {
    return Total();
  }
  constexpr std::size_t OccupiedOrbitals() const {
    return ArraySizeAdd(ArraySizeAdd(n_frozen, n_inactive), n_active);
  }
  constexpr std::size_t TotalOrbitals() const {
    return ArraySizeAdd(n_frozen, Total());
  }
};

// Number of non-active (inactive/external) tuples for each spinor sector.
// Raw active dimension per external tuple (for 1 model state) in spinor IC.
constexpr std::size_t ICSpinorActiveRawDimension(ICSector sector,
                                                 std::size_t na) {
  const auto ca2 = WickCombinationCount(na, 2);
  switch (sector) {
    case ICSector::kCCVV:
      return 1;
    case ICSector::kCAVV:
    case ICSector::kCCAV:
      return na;
    case ICSector::kAAVV:
    case ICSector::kCCAA:
      return ca2;
    case ICSector::kCAAV:
      return ArraySizeAdd(1,
                          ArrayMultiply(na, na));  // C_r D_i + C_r C_a D_b D_i
    case ICSector::kAAAV:
    case ICSector::kCAAA:
      return ArraySizeAdd(na, ArrayMultiply(na, ca2));  // single + double
    case ICSector::kReference:
      return 1;
  }
  return 0;
}

// Number of non-active (inactive/external) tuples for each scalar family.
// Raw active dimension per external tuple (for 1 model state) in scalar IC.
constexpr std::size_t ICScalarActiveRawDimension(ICScalarFamily family,
                                                 std::size_t na) {
  const auto sa2 = WickCombinationCount(ArraySizeAdd(na, 1), 2);
  const auto aa2 = WickCombinationCount(na, 2);
  const auto na2 = ArrayMultiply(na, na);
  const auto na3 = ArrayMultiply(na2, na);
  switch (family) {
    case ICScalarFamily::kCCVVPlus:
    case ICScalarFamily::kCCVVMinus:
      return 1;
    case ICScalarFamily::kCAVVPlus:
    case ICScalarFamily::kCAVVMinus:
    case ICScalarFamily::kCCAVPlus:
    case ICScalarFamily::kCCAVMinus:
      return na;
    case ICScalarFamily::kAAVVPlus:
    case ICScalarFamily::kCCAAPlus:
      return sa2;
    case ICScalarFamily::kAAVVMinus:
    case ICScalarFamily::kCCAAMinus:
      return aa2;
    case ICScalarFamily::kCAAV:
      return ArraySizeAdd(1, ArrayMultiply(2, na2));  // single + ir1 + ir2
    case ICScalarFamily::kAAAV:
    case ICScalarFamily::kCAAA:
      return ArraySizeAdd(na, na3);  // single + double
  }
  return 0;
}

// Exact 1D Abelian character-group metadata for correlated orbitals [I | A |
// E]. Supports ordinary Abelian point groups (C1..D2h, up to 8 1D irreps) and
// double point groups via their maximal Abelian diagonal subgroup (C1*..C2h*,
// including C2h* with 8 1D irreps for D2h* spinors).
struct ICSymmetryInfo {
  PointGroup group = PointGroup::kC1;
  bool is_double_group = false;
  std::uint8_t irrep_count = 1;
  std::array<std::array<std::uint8_t, 8>, 8> mult_table{};
  std::array<std::uint8_t, 8> dual_table{};
  Buffer<std::uint8_t> mo_irreps;  // [n_I + n_A + n_E] in [I | A | E] order

  bool IsNontrivial() const noexcept {
    return irrep_count > 1 && mo_irreps.Size() > 0;
  }

  std::uint8_t Multiply(std::uint8_t a, std::uint8_t b) const noexcept {
    return mult_table[a][b];
  }

  std::uint8_t Dual(std::uint8_t a) const noexcept {
    return dual_table[a];
  }

  std::span<const std::uint8_t> InactiveIrreps(
      const ICSpaceDimensions& dims) const {
    return mo_irreps.Span().subspan(0, dims.n_inactive);
  }
  std::span<const std::uint8_t> ActiveIrreps(
      const ICSpaceDimensions& dims) const {
    return mo_irreps.Span().subspan(dims.n_inactive, dims.n_active);
  }
  std::span<const std::uint8_t> ExternalIrreps(
      const ICSpaceDimensions& dims) const {
    return mo_irreps.Span().subspan(dims.n_inactive + dims.n_active,
                                    dims.n_external);
  }

  static ICSymmetryInfo Trivial(std::size_t n_corr, Allocator allocator) {
    ICSymmetryInfo info;
    info.group = PointGroup::kC1;
    info.is_double_group = false;
    info.irrep_count = 1;
    auto buf = Buffer<std::uint8_t>::Create(allocator, n_corr);
    ArrayRequire(as<bool>(buf), ArrayErrorCode::kWorkspace);
    info.mo_irreps = std::move(buf.Value());
    std::ranges::fill(info.mo_irreps.Span(), std::uint8_t{0});
    return info;
  }

  ICSymmetryInfo Clone(Allocator allocator) const {
    ICSymmetryInfo out;
    out.group = group;
    out.is_double_group = is_double_group;
    out.irrep_count = irrep_count;
    out.mult_table = mult_table;
    out.dual_table = dual_table;
    if (mo_irreps.Size() > 0) {
      auto buf = Buffer<std::uint8_t>::Create(allocator, mo_irreps.Size());
      ArrayRequire(as<bool>(buf), ArrayErrorCode::kWorkspace);
      out.mo_irreps = std::move(buf.Value());
      std::ranges::copy(mo_irreps.Span(), out.mo_irreps.Span().begin());
    }
    return out;
  }
};

}  // namespace autoqc
#endif  // AUTOQC_IC_SPACES_HPP
