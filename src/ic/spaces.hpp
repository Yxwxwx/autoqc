#ifndef AUTOQC_IC_SPACES_HPP
#define AUTOQC_IC_SPACES_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/point_group.hpp"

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

constexpr std::size_t ICDyallRDMRank(ICClassSelection selection) {
  ArrayRequire(selection <= ICClassSelection::kWithoutSemiInternal,
               ArrayErrorCode::kLayout);
  return selection == ICClassSelection::kAll ? 4UZ : 3UZ;
}

enum class ICTimeReversalPolicy : std::uint8_t {
  kOff = 0,
  kAuto = 1,
  kRdmOnly = 2,
  kForce = 3,
};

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

enum class ICIntegralDemand : std::uint8_t {
  kActiveOnly = 0,
  kNEVPT2 = 1,
  kCASPT2 = 2,
  kMRCISDNoEEEE = 3,
  kMRCISDFull = 4,
};

constexpr std::size_t ICExternalDegree(ICIntegralDemand demand) {
  switch (demand) {
    case ICIntegralDemand::kActiveOnly:
      return 0;
    case ICIntegralDemand::kNEVPT2:
    case ICIntegralDemand::kCASPT2:
      return 2;
    case ICIntegralDemand::kMRCISDNoEEEE:
      return 3;
    case ICIntegralDemand::kMRCISDFull:
      return 4;
  }
  throw ArrayError(ArrayErrorCode::kLayout);
}

// Resident numerical payload of a complete IC MO frame and its orbital labels.
// Rotation scratch and AO-to-MO transformation buffers have separate lifetimes.
struct ICIntegralPlan {
  std::size_t one_body_bytes = 0, eri_bytes = 0, symmetry_bytes = 0,
              largest_block_bytes = 0;

  constexpr std::size_t Bytes() const {
    return ArraySizeAdd(ArraySizeAdd(one_body_bytes, eri_bytes),
                        symmetry_bytes);
  }
};

template <LapackScalar T>
constexpr ICIntegralPlan ICPlanIntegrals(ICSpaceDimensions dims,
                                         ICIntegralDemand demand) {
  const auto n = dims.Total();
  const auto e = dims.n_external;
  const auto a = dims.n_active;
  const auto i = dims.n_inactive;
  auto one = ArrayMultiply(4, ArrayMultiply(n, n));
  for (auto length : {i, a, e}) {
    one = ArraySizeAdd(one, ArrayMultiply(length, length));
  }
  ICIntegralPlan plan{.one_body_bytes = ArrayMultiply(one, sizeof(T)),
                      .symmetry_bytes = n};
  // Each power counts the allowed placements of external legs. Never form
  // the full n^4 size for methods which do not need four external indices.
  const auto degree = ICExternalDegree(demand);
  const auto inner = degree ? ArraySizeAdd(i, a) : a;
  const auto largest = degree ? std::max(i, a) : a;
  for (auto k = 0UZ; k <= degree; ++k) {
    if ((k && !e) || (k < 4 && !inner)) {
      continue;
    }
    auto size = sizeof(T), block = sizeof(T);
    for (auto leg = 0UZ; leg < 4; ++leg) {
      size = ArrayMultiply(size, leg < k ? e : inner);
      block = ArrayMultiply(block, leg < k ? e : largest);
    }
    plan.eri_bytes = ArraySizeAdd(plan.eri_bytes,
                                  ArrayMultiply(CombinationCount(4, k), size));
    plan.largest_block_bytes = std::max(plan.largest_block_bytes, block);
  }
  (void)plan.Bytes();
  return plan;
}

// Raw active dimension per external tuple (for 1 model state) in spinor IC.
constexpr std::size_t ICSpinorActiveRawDimension(ICSector sector,
                                                 std::size_t na) {
  const auto ca2 = PairCount(na, PairKind::kAntisymmetric);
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

// Raw active dimension per external tuple (for 1 model state) in scalar IC.
constexpr std::size_t ICScalarActiveRawDimension(ICScalarFamily family,
                                                 std::size_t na) {
  const auto sa2 = PairCount(na, PairKind::kSymmetric);
  const auto aa2 = PairCount(na, PairKind::kAntisymmetric);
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

  void Validate(ICSpaceDimensions dims,
                std::span<const std::uint8_t> states) const {
    const auto valid = [&](auto label) { return label < irrep_count; };
    ArrayRequire(irrep_count && irrep_count <= mult_table.size() &&
                     mo_irreps.Size() == dims.Total() &&
                     std::ranges::all_of(mo_irreps.Span(), valid) &&
                     std::ranges::all_of(states, valid),
                 ArrayErrorCode::kShape);
    for (auto g = 0UZ; g < irrep_count; ++g) {
      ArrayRequire(valid(dual_table[g]) &&
                       std::ranges::all_of(
                           std::span(mult_table[g]).first(irrep_count), valid),
                   ArrayErrorCode::kShape);
    }
  }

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

template <LapackScalar T>
constexpr ICSector ICClassSector(std::size_t cls) noexcept {
  if constexpr (std::same_as<T, double>) {
    return ICScalarFamilySector(as<ICScalarFamily>(cls));
  } else {
    return as<ICSector>(cls);
  }
}

template <LapackScalar T>
constexpr std::size_t ICClassCount(
    ICClassSelection selection = ICClassSelection::kAll) noexcept {
  constexpr auto count =
      std::same_as<T, double> ? kICScalarFamilyCount : kICExternalSectorCount;
  // The two semi-internal sectors are at the end in both layouts.
  constexpr auto kept = count - 2;
  static_assert(ICClassSector<T>(kept) == ICSector::kAAAV &&
                ICClassSector<T>(kept + 1) == ICSector::kCAAA);
  return selection == ICClassSelection::kAll ? count : kept;
}

template <LapackScalar T>
constexpr std::string_view ICClassName(std::size_t cls) noexcept {
  if constexpr (std::same_as<T, double>) {
    return ICScalarFamilyName(as<ICScalarFamily>(cls));
  } else {
    return ICSectorName(as<ICSector>(cls));
  }
}

template <LapackScalar T>
constexpr std::size_t ICClassActiveDim(std::size_t cls, std::size_t n_a) {
  if constexpr (std::same_as<T, double>) {
    return ICScalarActiveRawDimension(as<ICScalarFamily>(cls), n_a);
  } else {
    return ICSpinorActiveRawDimension(as<ICSector>(cls), n_a);
  }
}

// Inactive holes and external particles label independent canonical tuples.
template <LapackScalar T>
constexpr std::size_t ICExternalTupleCount(std::size_t cls,
                                           ICSpaceDimensions dims) {
  const auto delta = ICSectorDeltaParticles(ICClassSector<T>(cls));
  const auto with_diagonal = [&] {
    if constexpr (!std::same_as<T, double>) {
      return false;
    }
    const auto f = as<ICScalarFamily>(cls);
    return f == ICScalarFamily::kCCVVPlus || f == ICScalarFamily::kCAVVPlus ||
           f == ICScalarFamily::kCCAVPlus || f == ICScalarFamily::kAAVVPlus ||
           f == ICScalarFamily::kCCAAPlus;
  }();
  const auto count = [&](std::size_t n, int k) {
    if (k < 2) {
      return k ? n : 1UZ;
    }
    return PairCount(
        n, with_diagonal ? PairKind::kSymmetric : PairKind::kAntisymmetric);
  };
  return ArrayMultiply(count(dims.n_inactive, -delta[0]),
                       count(dims.n_external, delta[2]));
}

// Counts are in elements. Metric and active operator are both live for every
// retained class, but only classes with spectators enter the eigensolver.
template <LapackScalar T>
struct ICClassStorage {
  std::array<std::size_t, ICClassCount<T>()> matrix{};
  std::size_t matrices = 0, sources = 0, tuples = 0, largest = 0, tile = 0;
};

template <LapackScalar T>
constexpr ICClassStorage<T> ICPlanClasses(
    ICSpaceDimensions dims, std::size_t states, ICClassSelection selection,
    std::span<const std::size_t> largest_blocks = {},
    bool diagonal_only = false) {
  ArrayRequire(selection <= ICClassSelection::kWithoutSemiInternal,
               ArrayErrorCode::kLayout);
  const auto count = ICClassCount<T>(selection);
  ArrayRequire(
      states && (largest_blocks.empty() || largest_blocks.size() == count),
      ArrayErrorCode::kShape);
  ICClassStorage<T> plan;
  for (auto c = 0UZ; c < count; ++c) {
    const auto d = ICClassActiveDim<T>(c, dims.n_active);
    const auto md = ArrayMultiply(states, d);
    plan.matrix[c] = ArrayMultiply(md, md);
    const auto dyall = diagonal_only ? ArrayMultiply(md, d) : plan.matrix[c];
    plan.matrices =
        ArraySizeAdd(plan.matrices, ArraySizeAdd(plan.matrix[c], dyall));
    plan.tile = std::max(plan.tile, ArrayMultiply(d, d));
    const auto tuples = ICExternalTupleCount<T>(c, dims);
    if (diagonal_only) {
      // SC consumes one external sector (a pair of channels for real orbitals).
      plan.tuples = std::max(plan.tuples, tuples);
      plan.largest = std::max(plan.largest, d);
    } else if (tuples) {
      const auto block = largest_blocks.empty() ? md : largest_blocks[c];
      ArrayRequire(block <= md, ArrayErrorCode::kShape);
      plan.largest = std::max(plan.largest, block);
      plan.tuples = ArraySizeAdd(plan.tuples, tuples);
      plan.sources = ArraySizeAdd(
          plan.sources, ArrayMultiply(tuples, ArrayMultiply(md, states)));
    }
  }
  return plan;
}

// One unique external (inactive/virtual) index tuple in canonical order.
struct ICExternalTuple {
  std::array<std::size_t, 4> idx{};  // packed non-active indices
  std::size_t arity = 0;
  double delta_orb = 0.0;  // sum eps_E - sum eps_I
  double pair_scale =
      1.0;  // N^+_{ij,rs} for scalar +, 0.5 for scalar -, 1.0 else
};

template <LapackScalar T>
std::pmr::vector<ICExternalTuple> ICEnumerateExternalTuples(
    std::size_t cls, const ICSpaceDimensions& dims,
    std::span<const double> eps_i, std::span<const double> eps_e,
    std::pmr::memory_resource* resource) {
  std::pmr::vector<ICExternalTuple> out(resource);
  const auto count = ICExternalTupleCount<T>(cls, dims);
  out.reserve(count);
  const auto ni = dims.n_inactive, ne = dims.n_external;
  const auto ei = [&](std::size_t i) {
    return i < eps_i.size() ? eps_i[i] : 0.0;
  };
  const auto ee = [&](std::size_t r) {
    return r < eps_e.size() ? eps_e[r] : 0.0;
  };

  if constexpr (!std::same_as<T, double>) {
    switch (as<ICSector>(cls)) {
      case ICSector::kCCVV:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              for (std::size_t s = r + 1; s < ne; ++s) {
                out.push_back(
                    {{i, j, r, s}, 4, ee(r) + ee(s) - ei(i) - ei(j), 1.0});
              }
            }
          }
        }
        break;
      case ICSector::kCAVV:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t r = 0; r < ne; ++r) {
            for (std::size_t s = r + 1; s < ne; ++s) {
              out.push_back({{i, r, s, 0}, 3, ee(r) + ee(s) - ei(i), 1.0});
            }
          }
        }
        break;
      case ICSector::kCCAV:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              out.push_back({{i, j, r, 0}, 3, ee(r) - ei(i) - ei(j), 1.0});
            }
          }
        }
        break;
      case ICSector::kAAVV:
        for (std::size_t r = 0; r < ne; ++r) {
          for (std::size_t s = r + 1; s < ne; ++s) {
            out.push_back({{r, s, 0, 0}, 2, ee(r) + ee(s), 1.0});
          }
        }
        break;
      case ICSector::kCCAA:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            out.push_back({{i, j, 0, 0}, 2, -ei(i) - ei(j), 1.0});
          }
        }
        break;
      case ICSector::kCAAV:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t r = 0; r < ne; ++r) {
            out.push_back({{i, r, 0, 0}, 2, ee(r) - ei(i), 1.0});
          }
        }
        break;
      case ICSector::kAAAV:
        for (std::size_t r = 0; r < ne; ++r) {
          out.push_back({{r, 0, 0, 0}, 1, ee(r), 1.0});
        }
        break;
      case ICSector::kCAAA:
        for (std::size_t i = 0; i < ni; ++i) {
          out.push_back({{i, 0, 0, 0}, 1, -ei(i), 1.0});
        }
        break;
      default:
        break;
    }
  } else {
    switch (as<ICScalarFamily>(cls)) {
      case ICScalarFamily::kCCVVPlus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              for (std::size_t s = r; s < ne; ++s) {
                out.push_back({{i, j, r, s},
                               4,
                               ee(r) + ee(s) - ei(i) - ei(j),
                               ICScalarSymmetricPairScale(i == j, r == s)});
              }
            }
          }
        }
        break;
      case ICScalarFamily::kCCVVMinus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              for (std::size_t s = r + 1; s < ne; ++s) {
                out.push_back(
                    {{i, j, r, s}, 4, ee(r) + ee(s) - ei(i) - ei(j), 0.5});
              }
            }
          }
        }
        break;
      case ICScalarFamily::kCAVVPlus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t r = 0; r < ne; ++r) {
            for (std::size_t s = r; s < ne; ++s) {
              out.push_back({{i, r, s, 0},
                             3,
                             ee(r) + ee(s) - ei(i),
                             ICScalarSymmetricPairScale(r == s)});
            }
          }
        }
        break;
      case ICScalarFamily::kCAVVMinus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t r = 0; r < ne; ++r) {
            for (std::size_t s = r + 1; s < ne; ++s) {
              out.push_back({{i, r, s, 0}, 3, ee(r) + ee(s) - ei(i), 0.5});
            }
          }
        }
        break;
      case ICScalarFamily::kCCAVPlus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              out.push_back({{i, j, r, 0},
                             3,
                             ee(r) - ei(i) - ei(j),
                             ICScalarSymmetricPairScale(i == j)});
            }
          }
        }
        break;
      case ICScalarFamily::kCCAVMinus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              out.push_back({{i, j, r, 0}, 3, ee(r) - ei(i) - ei(j), 0.5});
            }
          }
        }
        break;
      case ICScalarFamily::kAAVVPlus:
        for (std::size_t r = 0; r < ne; ++r) {
          for (std::size_t s = r; s < ne; ++s) {
            out.push_back({{r, s, 0, 0},
                           2,
                           ee(r) + ee(s),
                           ICScalarSymmetricPairScale(r == s)});
          }
        }
        break;
      case ICScalarFamily::kAAVVMinus:
        for (std::size_t r = 0; r < ne; ++r) {
          for (std::size_t s = r + 1; s < ne; ++s) {
            out.push_back({{r, s, 0, 0}, 2, ee(r) + ee(s), 0.5});
          }
        }
        break;
      case ICScalarFamily::kCCAAPlus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i; j < ni; ++j) {
            out.push_back({{i, j, 0, 0},
                           2,
                           -ei(i) - ei(j),
                           ICScalarSymmetricPairScale(i == j)});
          }
        }
        break;
      case ICScalarFamily::kCCAAMinus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            out.push_back({{i, j, 0, 0}, 2, -ei(i) - ei(j), 0.5});
          }
        }
        break;
      case ICScalarFamily::kCAAV:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t r = 0; r < ne; ++r) {
            out.push_back({{i, r, 0, 0}, 2, ee(r) - ei(i), 1.0});
          }
        }
        break;
      case ICScalarFamily::kAAAV:
        for (std::size_t r = 0; r < ne; ++r) {
          out.push_back({{r, 0, 0, 0}, 1, ee(r), 1.0});
        }
        break;
      case ICScalarFamily::kCAAA:
        for (std::size_t i = 0; i < ni; ++i) {
          out.push_back({{i, 0, 0, 0}, 1, -ei(i), 1.0});
        }
        break;
    }
  }
  ArrayRequire(out.size() == count, ArrayErrorCode::kShape);
  return out;
}

// Strongly contracted preparation has no RHS. Keep the tuple cardinalities
// for its descriptors without materializing a second copy of the spectators.
template <LapackScalar T, std::size_t count_limit = ICClassCount<T>()>
auto ICClassTuples(std::size_t count, ICSpaceDimensions dims,
                   std::span<const double> eps_i, std::span<const double> eps_e,
                   std::pmr::memory_resource* resource) {
  ArrayRequire(count <= count_limit, ArrayErrorCode::kShape);
  const auto tuples = [&](auto c) {
    return c < count
               ? ICEnumerateExternalTuples<T>(c, dims, eps_i, eps_e, resource)
               : std::pmr::vector<ICExternalTuple>(resource);
  };
  return [&]<std::size_t... c>(std::index_sequence<c...>) {
    return std::array{tuples(c)...};
  }(std::make_index_sequence<count_limit>{});
}

// Compute the exact Abelian character irrep of every active operator basis
// element mu in [0, d_act) for class `cls`, matching MRSpinorChannelOp /
// MRScalarChannelOp and ICForEachActiveIndex.
template <LapackScalar T>
void ICActiveOperatorIrrepsInto(std::size_t cls,
                                std::span<const std::uint8_t> active_irreps,
                                const ICSymmetryInfo& sym,
                                std::span<std::uint8_t> out) {
  const auto na = active_irreps.size();
  const auto d = ICClassActiveDim<T>(cls, na);
  ArrayRequire(out.size() == d, ArrayErrorCode::kShape);
  auto mul = [&](std::uint8_t a, std::uint8_t b) { return sym.Multiply(a, b); };
  auto dual = [&](std::uint8_t a) { return sym.Dual(a); };
  if constexpr (!std::same_as<T, double>) {
    std::size_t mu = 0;
    switch (as<ICSector>(cls)) {
      case ICSector::kCCVV:
        out[0] = 0;
        break;
      case ICSector::kCAVV:  // a_a
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = dual(active_irreps[a]);
        }
        break;
      case ICSector::kCCAV:  // a†_a
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = active_irreps[a];
        }
        break;
      case ICSector::kAAVV:  // a_b a_a (a < b)
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            out[mu++] = mul(dual(active_irreps[a]), dual(active_irreps[b]));
          }
        }
        break;
      case ICSector::kCCAA:  // a†_a a†_b (a < b)
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            out[mu++] = mul(active_irreps[a], active_irreps[b]);
          }
        }
        break;
      case ICSector::kCAAV:  // 1 ; a†_a a_b
        out[mu++] = 0;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            out[mu++] = mul(active_irreps[a], dual(active_irreps[b]));
          }
        }
        break;
      case ICSector::kAAAV:  // a_a ; a†_a a_c a_b (b < c)
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = dual(active_irreps[a]);
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            const auto ab = mul(active_irreps[a], dual(active_irreps[b]));
            for (std::size_t c = b + 1; c < na; ++c) {
              out[mu++] = mul(ab, dual(active_irreps[c]));
            }
          }
        }
        break;
      case ICSector::kCAAA:  // a†_a ; a†_a a†_b a_c (a < b)
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = active_irreps[a];
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            const auto ab = mul(active_irreps[a], active_irreps[b]);
            for (std::size_t c = 0; c < na; ++c) {
              out[mu++] = mul(ab, dual(active_irreps[c]));
            }
          }
        }
        break;
      default:
        break;
    }
    ArrayRequire(mu == d || as<ICSector>(cls) == ICSector::kCCVV,
                 ArrayErrorCode::kShape);
  } else {
    // Scalar ordinary point groups have real self-dual 1D irreps.
    std::size_t mu = 0;
    switch (as<ICScalarFamily>(cls)) {
      case ICScalarFamily::kCCVVPlus:
      case ICScalarFamily::kCCVVMinus:
        out[0] = 0;
        break;
      case ICScalarFamily::kCAVVPlus:
      case ICScalarFamily::kCAVVMinus:
      case ICScalarFamily::kCCAVPlus:
      case ICScalarFamily::kCCAVMinus:
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = active_irreps[a];
        }
        break;
      case ICScalarFamily::kAAVVPlus:
      case ICScalarFamily::kCCAAPlus:
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a; b < na; ++b) {
            out[mu++] = mul(active_irreps[a], active_irreps[b]);
          }
        }
        break;
      case ICScalarFamily::kAAVVMinus:
      case ICScalarFamily::kCCAAMinus:
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            out[mu++] = mul(active_irreps[a], active_irreps[b]);
          }
        }
        break;
      case ICScalarFamily::kCAAV:
        out[mu++] = 0;
        for (std::size_t k = 0; k < 2; ++k) {
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = 0; b < na; ++b) {
              out[mu++] = mul(active_irreps[a], active_irreps[b]);
            }
          }
        }
        break;
      case ICScalarFamily::kAAAV:
      case ICScalarFamily::kCAAA:
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = active_irreps[a];
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            const auto ab = mul(active_irreps[a], active_irreps[b]);
            for (std::size_t c = 0; c < na; ++c) {
              out[mu++] = mul(ab, active_irreps[c]);
            }
          }
        }
        break;
    }
    ArrayRequire(mu == d ||
                     as<ICScalarFamily>(cls) == ICScalarFamily::kCCVVPlus ||
                     as<ICScalarFamily>(cls) == ICScalarFamily::kCCVVMinus,
                 ArrayErrorCode::kShape);
  }
}

// Compute the exact Abelian character irrep of the non-active (inactive +
// external) excitation operator O_ext(tup) for class `cls`.
template <LapackScalar T>
std::uint8_t ICExternalTupleIrrep(std::size_t cls, const ICExternalTuple& tup,
                                  std::span<const std::uint8_t> inactive_irreps,
                                  std::span<const std::uint8_t> external_irreps,
                                  const ICSymmetryInfo& sym) {
  auto mul = [&](std::uint8_t a, std::uint8_t b) { return sym.Multiply(a, b); };
  auto dual = [&](std::uint8_t a) { return sym.Dual(a); };
  const auto sec = ICClassSector<T>(cls);
  const auto& ix = tup.idx;
  switch (sec) {
    case ICSector::kCCVV:  // a†_r a†_s a_j a_i
      return mul(
          mul(external_irreps[ix[2]], external_irreps[ix[3]]),
          mul(dual(inactive_irreps[ix[0]]), dual(inactive_irreps[ix[1]])));
    case ICSector::kCAVV:  // a†_r a†_s a_i
      return mul(mul(external_irreps[ix[1]], external_irreps[ix[2]]),
                 dual(inactive_irreps[ix[0]]));
    case ICSector::kCCAV:  // a†_r a_j a_i
      return mul(external_irreps[ix[2]], mul(dual(inactive_irreps[ix[0]]),
                                             dual(inactive_irreps[ix[1]])));
    case ICSector::kAAVV:  // a†_r a†_s
      return mul(external_irreps[ix[0]], external_irreps[ix[1]]);
    case ICSector::kCCAA:  // a_j a_i
      return mul(dual(inactive_irreps[ix[0]]), dual(inactive_irreps[ix[1]]));
    case ICSector::kCAAV:  // a†_r a_i
      return mul(external_irreps[ix[1]], dual(inactive_irreps[ix[0]]));
    case ICSector::kAAAV:  // a†_r
      return external_irreps[ix[0]];
    case ICSector::kCAAA:  // a_i
      return dual(inactive_irreps[ix[0]]);
    default:
      return 0;
  }
}

}  // namespace autoqc
#endif  // AUTOQC_IC_SPACES_HPP
