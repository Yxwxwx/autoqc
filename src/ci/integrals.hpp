#ifndef AUTOQC_CI_INTEGRALS_HPP
#define AUTOQC_CI_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>

#include "ao2mo/plan.hpp"
#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

enum class CIOrbitalLayout : std::uint8_t { kSpinOrbital, kInterleavedSpatial };
enum class CIProjection : std::uint8_t {
  kNone,
  kX2CMolecularProjector,
  kDiracNoPair,
  kNativeSpinor
};

// Caller-supplied provenance for immutable, borrowed numerical data. The two
// revisions describe the operator (including its constant) and the selected
// coefficient family, respectively. A bare model may use an abstract frame.
struct CIActiveSpaceIdentity {
  AOFrame frame;
  AO2MODataVersion hamiltonian;
  AO2MODataVersion orbitals;
  std::span<const std::size_t> columns;
  std::size_t channel = 0;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::size_t> frozen_columns{};
  CIProjection projection = CIProjection::kNone;
  BasisDigest molecule_state{};
};

inline void ValidateCIColumns(std::span<const std::size_t> active,
                              std::span<const std::size_t> frozen,
                              std::size_t columns) {
  for (auto selection : {active, frozen}) {
    for (std::size_t i = 0; i < selection.size(); ++i) {
      ArrayRequire(selection[i] < columns, ArrayErrorCode::kBounds);
      const auto earlier = selection.first(i);
      ArrayRequire(std::ranges::find(earlier, selection[i]) == earlier.end(),
                   ArrayErrorCode::kLayout);
    }
  }
  for (auto column : frozen) {
    ArrayRequire(std::ranges::find(active, column) == active.end(),
                 ArrayErrorCode::kLayout);
  }
}

// Borrows a prepared Hermitian canonical pair matrix and its row cache.
// ReadRow is synchronous on the calling thread. Its result expires at the
// next read. Validation checks that the underlying generation is ready.
template <LapackScalar T>
struct CIPairRowsView {
  void* source;
  std::span<const T> diagonal, cache;
  std::span<const T> (*read_row)(void*, std::size_t);
  void (*validate)(void*);

  std::span<const T> ReadRow(std::size_t row) const {
    ArrayRequire(row < diagonal.size(), ArrayErrorCode::kBounds);
    const auto result = read_row(source, row);
    ArrayRequire(result.size() == diagonal.size(), ArrayErrorCode::kShape);
    return result;
  }

  void Validate(std::size_t pairs) const {
    ArrayRequire(source && read_row && validate && diagonal.size() == pairs,
                 ArrayErrorCode::kLayout);
    validate(source);
  }
};

struct CIPairBlockAddress {
  std::size_t block, local;
};

struct CIPairBlockLayout {
  std::size_t first, size, offset;
};

// Complete same-charge blocks in canonical channel order. Off-block
// entries are structural zeros, and each block is column-major for STP.
template <class T>
struct CIChargePairBlocks {
  std::span<T> values;
  std::span<const CIPairBlockAddress> addresses;
  std::span<const CIPairBlockLayout> layout;

  NDArray<T, 2> Block(std::size_t group) const {
    ArrayRequire(group < layout.size(), ArrayErrorCode::kBounds);
    const auto& block = layout[group];
    return ArrayColumnMatrix(values.subspan(block.offset), block.size,
                             block.size);
  }

  std::remove_const_t<T> At(std::size_t row, std::size_t column) const {
    ArrayRequire(row < addresses.size() && column < addresses.size(),
                 ArrayErrorCode::kBounds);
    const auto [a, i] = addresses[row];
    const auto [b, j] = addresses[column];
    if (a != b) {
      return {};
    }
    ArrayRequire(a < layout.size(), ArrayErrorCode::kBounds);
    const auto& block = layout[a];
    ArrayRequire(i < block.size && j < block.size, ArrayErrorCode::kBounds);
    const auto address = block.offset + j * block.size + i;
    ArrayRequire(address < values.size(), ArrayErrorCode::kBounds);
    return values[address];
  }

  void ValidateLayout(std::size_t pairs) const {
    ArrayRequire(addresses.size() == pairs, ArrayErrorCode::kShape);
    for (const auto address : addresses) {
      ArrayRequire(address.block < layout.size(), ArrayErrorCode::kLayout);
    }
    auto first = 0UZ, elements = 0UZ;
    for (auto g = 0UZ; g < layout.size(); ++g) {
      const auto& block = layout[g];
      ArrayRequire(block.first == first && block.offset == elements,
                   ArrayErrorCode::kLayout);
      auto count = 0UZ;
      for (const auto [group, local] : addresses) {
        if (group == g) {
          ArrayRequire(local == count++, ArrayErrorCode::kLayout);
        }
      }
      ArrayRequire(block.size == count, ArrayErrorCode::kShape);
      first = ArraySizeAdd(first, count);
      elements = ArraySizeAdd(elements, ArrayMultiply(count, count));
    }
    ArrayRequire(first == pairs && elements == values.size(),
                 ArrayErrorCode::kShape);
  }
};

struct CINativePartner {
  std::size_t index;
  bool negative;
};

struct CINativeCovariance {
  // Preserve partial aggregate initialization under
  // -Wmissing-field-initializers.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const CINativePartner> partners{};
  bool conjugate = false;

  void Validate(std::size_t extent) const {
    if (partners.empty()) {
      return;
    }
    ArrayRequire(partners.size() == extent, ArrayErrorCode::kShape);
    const auto first = partners.front();
    ArrayRequire(first.index < extent, ArrayErrorCode::kBounds);
    const bool square = first.negative != partners[first.index].negative;
    for (auto i = 0UZ; i < extent; ++i) {
      const auto [index, negative] = partners[i];
      ArrayRequire(index < extent, ArrayErrorCode::kBounds);
      ArrayRequire(partners[index].index == i &&
                       (negative != partners[index].negative) == square,
                   ArrayErrorCode::kLayout);
    }
  }
};

// A write-once destination. Finish validates and seals the complete matrix.
// A native producer may provide certified phases for checked roundoff repair.
template <LapackScalar T>
struct CIPairRowsTarget {
  CIPairRowsView<T> view;
  std::size_t tile_rows;
  void (*write)(void*, std::size_t, NDArray<const T, 2>);
  void (*finish)(void*);
  void (*finish_native)(void*, CINativeCovariance) = nullptr;
  std::size_t (*prepare_charges)(void*, std::span<const std::uint16_t>,
                                 std::size_t) = nullptr;
  void (*write_charge)(void*, std::size_t, std::size_t,
                       NDArray<const T, 2>) = nullptr;
};

template <LapackScalar T>
struct CIHamiltonianView {
  CIActiveSpaceIdentity identity;
  NDArray<const T, 2> one_body;
  NDArray<const T, 4> chemists;
  std::size_t electrons;
  double core_energy;
  CIOrbitalLayout layout;
  // Optional spin-orbital <pq||rs> with p<q, r<s in strict pair order.
  // The two-electron representation is exclusive.
  std::optional<NDArray<const T, 2>> pair_integrals{};
  std::optional<CIPairRowsView<T>> pair_rows{};
  std::optional<CIChargePairBlocks<const T>> pair_blocks{};

  bool HasCanonicalPairs() const {
    return pair_integrals || pair_rows || pair_blocks;
  }

  T CanonicalPair(std::size_t row, std::size_t column) const {
    if (pair_integrals) {
      return pair_integrals->At({row, column});
    }
    if (pair_blocks) {
      return pair_blocks->At(row, column);
    }
    ArrayRequire(pair_rows && column < pair_rows->diagonal.size(),
                 ArrayErrorCode::kBounds);
    return row == column ? pair_rows->diagonal[row]
                         : pair_rows->ReadRow(row)[column];
  }

  std::size_t Modes() const {
    return ArrayMultiply(
        one_body.shape()[0],
        layout == CIOrbitalLayout::kInterleavedSpatial ? 2 : 1);
  }

  void Validate() const {
    const auto n = one_body.shape()[0];
    ArrayRequire(layout == CIOrbitalLayout::kSpinOrbital ||
                     layout == CIOrbitalLayout::kInterleavedSpatial,
                 ArrayErrorCode::kLayout);
    ArrayRequire(one_body.shape()[1] == n && identity.columns.size() == n &&
                     electrons <= Modes(),
                 ArrayErrorCode::kShape);
    if (HasCanonicalPairs()) {
      ArrayRequire(layout == CIOrbitalLayout::kSpinOrbital &&
                       chemists.Size() == 0 &&
                       as<unsigned>(bool(pair_integrals)) +
                               as<unsigned>(bool(pair_rows)) +
                               as<unsigned>(bool(pair_blocks)) ==
                           1,
                   ArrayErrorCode::kLayout);
      const auto pairs = PairCount(n, PairKind::kAntisymmetric);
      const auto validate_block = [](NDArray<const T, 2> block) {
        for (auto a = 0UZ; a < block.shape()[0]; ++a) {
          for (auto b = 0UZ; b <= a; ++b) {
            ArrayRequire(
                Equal(block.At({a, b}), ArrayConjugate(block.At({b, a}))),
                ArrayErrorCode::kNumeric);
          }
        }
      };
      if (pair_blocks) {
        pair_blocks->ValidateLayout(pairs);
        for (auto g = 0UZ; g < pair_blocks->layout.size(); ++g) {
          validate_block(pair_blocks->Block(g));
        }
      } else if (pair_rows) {
        pair_rows->Validate(pairs);
      } else {
        ArrayRequire(pair_integrals->shape()[0] == pairs &&
                         pair_integrals->shape()[1] == pairs,
                     ArrayErrorCode::kShape);
        validate_block(*pair_integrals);
      }
    } else {
      ArrayRequire(std::ranges::all_of(chemists.shape(),
                                       [n](auto dim) { return dim == n; }),
                   ArrayErrorCode::kShape);
    }
    ArrayRequire(
        identity.hamiltonian.revision != 0 && identity.orbitals.revision != 0,
        ArrayErrorCode::kLayout);
    ValidateCIColumns(identity.columns, identity.frozen_columns,
                      identity.frame.dimension);
    if (identity.projection == CIProjection::kNone) {
      ArrayRequire(
          identity.frozen_columns.empty() ||
              (layout == CIOrbitalLayout::kInterleavedSpatial &&
               identity.frame.representation != AoRepresentation::kSpinor) ||
              (layout == CIOrbitalLayout::kSpinOrbital &&
               identity.frame.layout == AOFrameLayout::kSpinStacked &&
               identity.frame.representation == AoRepresentation::kSpherical),
          ArrayErrorCode::kLayout);
    } else {
      const auto& frame = identity.frame;
      ArrayRequire(layout == CIOrbitalLayout::kSpinOrbital &&
                       frame.representation == AoRepresentation::kSpinor &&
                       identity.channel == 0,
                   ArrayErrorCode::kLayout);
      switch (identity.projection) {
        case CIProjection::kX2CMolecularProjector:
          ArrayRequire(frame.layout == AOFrameLayout::kNative,
                       ArrayErrorCode::kLayout);
          break;
        case CIProjection::kDiracNoPair:
          ArrayRequire(frame.layout == AOFrameLayout::kRkb &&
                           frame.dimension % 4 == 0 &&
                           ArraySizeAdd(n, identity.frozen_columns.size()) <=
                               frame.dimension / 2 &&
                           identity.molecule_state != BasisDigest{},
                       ArrayErrorCode::kLayout);
          break;
        case CIProjection::kNativeSpinor:
          ArrayRequire(frame.layout == AOFrameLayout::kNative &&
                           frame.small_component_scale == 1. &&
                           identity.molecule_state != BasisDigest{},
                       ArrayErrorCode::kLayout);
          break;
        default:
          throw ArrayError(ArrayErrorCode::kLayout);
      }
    }
    ArrayRequire(std::isfinite(core_energy), ArrayErrorCode::kNumeric);

    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        ArrayRequire(
            Equal(one_body.At({p, q}), ArrayConjugate(one_body.At({q, p}))),
            ArrayErrorCode::kNumeric);
        if (HasCanonicalPairs()) {
          continue;
        }
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            const auto g = chemists.At({p, q, r, s});
            ArrayRequire(
                Equal(g, chemists.At({r, s, p, q})) &&
                    Equal(g, ArrayConjugate(chemists.At({q, p, s, r}))),
                ArrayErrorCode::kNumeric);
          }
        }
      }
    }
  }

  static bool Equal(T a, T b) {
    constexpr double kTolerance = 64 * std::numeric_limits<double>::epsilon();
    return std::isfinite(std::abs(a)) && std::isfinite(std::abs(b)) &&
           std::abs(a - b) <=
               kTolerance * std::max({1., std::abs(a), std::abs(b)});
  }

  T OneBody(std::size_t p, std::size_t q) const {
    if (layout == CIOrbitalLayout::kInterleavedSpatial) {
      return p % 2 == q % 2 ? one_body.At({p / 2, q / 2}) : T{};
    }
    return one_body.At({p, q});
  }

  // <pq||rs> in a†p a†q a_s a_r order. Spatial input is lifted in place.
  T Antisymmetrized(std::size_t p, std::size_t q, std::size_t r,
                    std::size_t s) const {
    if (HasCanonicalPairs()) {
      ArrayRequire(std::max({p, q, r, s}) < one_body.shape()[0],
                   ArrayErrorCode::kBounds);
      if (p == q || r == s) {
        return {};
      }
      const bool negative = (p > q) != (r > s);
      const auto a =
          PairIndex(std::max(p, q), std::min(p, q), PairKind::kAntisymmetric);
      const auto b =
          PairIndex(std::max(r, s), std::min(r, s), PairKind::kAntisymmetric);
      const auto value = CanonicalPair(a, b);
      return negative ? -value : value;
    }
    if (layout == CIOrbitalLayout::kInterleavedSpatial) {
      const auto direct = p % 2 == r % 2 && q % 2 == s % 2
                              ? chemists.At({p / 2, r / 2, q / 2, s / 2})
                              : T{};
      const auto exchange = p % 2 == s % 2 && q % 2 == r % 2
                                ? chemists.At({p / 2, s / 2, q / 2, r / 2})
                                : T{};
      return direct - exchange;
    }
    return chemists.At({p, r, q, s}) - chemists.At({p, s, q, r});
  }
};

// Matches the roundoff envelope of the native spinor MO contraction.
template <LapackScalar T>
bool CINativeWithinRoundoff(T a, T b) {
  const auto sa = std::abs(a), sb = std::abs(b);
  return std::isfinite(sa) && std::isfinite(sb) &&
         std::abs(a - b) <= 1e-11 * std::max({1., sa, sb});
}

// For integrals built from a certified real molecular symmetry frame, remove
// AO-to-MO roundoff from entries forbidden by the ordinary point group.
template <class Group>
void CIProjectSpatialPointGroup(NDArray<double, 2> h, NDArray<double, 4> g,
                                std::span<const std::uint16_t> labels) {
  const auto n = labels.size();
  ArrayRequire(std::ranges::equal(h.shape(), std::array{n, n}) &&
                   std::ranges::equal(g.shape(), std::array{n, n, n, n}),
               ArrayErrorCode::kShape);
  const auto clear = [](double& value) {
    ArrayRequire(CINativeWithinRoundoff(value, 0.), ArrayErrorCode::kNumeric);
    value = 0.;
  };
  for (auto p = 0UZ; p < n; ++p) {
    for (auto q = 0UZ; q < n; ++q) {
      const auto charge = Group::Multiply(labels[p], labels[q]);
      if (charge != Group::kIdentity) {
        clear(h.At({p, q}));
      }
      for (auto r = 0UZ; r < n; ++r) {
        for (auto s = 0UZ; s < n; ++s) {
          if (charge != Group::Multiply(labels[r], labels[s])) {
            clear(g.At({p, q, r, s}));
          }
        }
      }
    }
  }
}

template <LapackScalar T>
T CINativeMean(T a, T b) {
  // Hermitian and signed-partner projections commute, including rounding.
  return a == b ? a : .5 * a + .5 * b;
}

template <LapackScalar T>
bool CINativeHermitianEntries(T& a, T& b, bool project) {
  const auto reflected = ArrayConjugate(b);
  ArrayRequire(CINativeWithinRoundoff(a, reflected), ArrayErrorCode::kNumeric);
  const bool valid = CIHamiltonianView<T>::Equal(a, reflected);
  if (project) {
    const auto average = CINativeMean(a, reflected);
    a = average;
    b = ArrayConjugate(average);
  }
  return valid;
}

template <LapackScalar T>
bool CINativeCovariantRows(std::span<T> row, std::span<T> partner_row,
                           std::size_t i, CINativeCovariance covariance,
                           bool project) {
  const auto map = covariance.partners;
  const auto [other, row_negative] = map[i];
  bool valid = true;
  for (auto j = 0UZ; j < map.size(); ++j) {
    const auto [column, column_negative] = map[j];
    if (other == i && column < j) {
      continue;
    }
    const auto convert = [&](T value) {
      value = covariance.conjugate ? ArrayConjugate(value) : value;
      return row_negative == column_negative ? value : -value;
    };
    const auto reflected = convert(partner_row[column]);
    ArrayRequire(CINativeWithinRoundoff(row[j], reflected),
                 ArrayErrorCode::kNumeric);
    valid &= CIHamiltonianView<T>::Equal(row[j], reflected);
    if (project) {
      const auto average = CINativeMean(row[j], reflected);
      row[j] = average;
      partner_row[column] = convert(average);
    }
  }
  return valid;
}

template <LapackScalar T>
void CIProjectNativeMatrix(NDArray<T, 2> matrix,
                           CINativeCovariance covariance = {}) {
  const auto n = matrix.shape()[0];
  ArrayRequire(matrix.shape()[1] == n &&
                   matrix.IsContiguous(ArrayOrder::kRowMajor) &&
                   !matrix.IsConjugated(),
               ArrayErrorCode::kLayout);
  covariance.Validate(n);
  const auto hermitian = [&](bool project) {
    bool valid = true;
    for (auto i = 0UZ; i < n; ++i) {
      for (auto j = 0UZ; j <= i; ++j) {
        valid &= CINativeHermitianEntries(matrix.At({i, j}), matrix.At({j, i}),
                                          project);
      }
    }
    return valid;
  };
  const auto covariant = [&](bool project) {
    bool valid = true;
    for (auto i = 0UZ; i < covariance.partners.size(); ++i) {
      const auto other = covariance.partners[i].index;
      if (i <= other) {
        valid &= CINativeCovariantRows(std::span(matrix.data() + n * i, n),
                                       std::span(matrix.data() + n * other, n),
                                       i, covariance, project);
      }
    }
    return valid;
  };
  const bool has_hermiticity = hermitian(false);
  const bool has_covariance = covariant(false);
  if (!has_hermiticity || !has_covariance) {
    (void)covariant(true);
    (void)hermitian(true);
  }
}

// The readers use a common physical orbital order. A closed spatial orbital
// contributes two electrons, while a closed spinor contributes one.
template <bool spatial, LapackScalar T, LapackScalar Energy, class One,
          class ERI>
Energy CINormalOrderClosedInto(NDArray<T, 2> output, std::size_t active_first,
                               std::size_t closed_first, std::size_t closed_end,
                               Energy core, One one, ERI eri) {
  constexpr auto kFilling = spatial ? 2. : 1.;
  const auto interaction = [&](auto p, auto q, auto i) {
    return kFilling * eri(p, q, i, i) - eri(p, i, i, q);
  };
  const auto add = [&](T term) {
    if constexpr (std::is_floating_point_v<Energy>) {
      core += std::real(term);
    } else {
      core += term;
    }
  };
  for (auto i = closed_first; i < closed_end; ++i) {
    add(kFilling * one(i, i));
    for (auto j = closed_first; j < closed_end; ++j) {
      add((kFilling / 2) * interaction(i, i, j));
    }
  }
  ArrayRequire(std::isfinite(std::real(core)) &&
                   std::isfinite(std::imag(core)) &&
                   std::abs(std::imag(core)) <=
                       1e-10 * std::max(1., as<double>(std::abs(core))),
               ArrayErrorCode::kNumeric);
  for (auto p = 0UZ; p < output.shape()[0]; ++p) {
    for (auto q = 0UZ; q < output.shape()[1]; ++q) {
      const auto i = active_first + p, j = active_first + q;
      auto value = one(i, j);
      for (auto k = closed_first; k < closed_end; ++k) {
        value += interaction(i, j, k);
      }
      if constexpr (std::is_floating_point_v<Energy>) {
        ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kNumeric);
      }
      output.At({p, q}) = value;
    }
  }
  return core;
}

// Normal-order the occupied suffix in a common spatial MO frame. The input
// columns are ordered [active, frozen], with each frozen orbital doubly
// occupied. The output borrows the active ERI slice and both column lists
// from input, and the effective one-body matrix from one.
template <LapackScalar T>
CIHamiltonianView<T> FreezeRestrictedCIInto(CIHamiltonianView<T> input,
                                            NDArray<T, 2> one) {
  const auto orbitals = input.identity.columns.size();
  const auto active = one.shape()[0];
  ArrayRequire(
      input.layout == CIOrbitalLayout::kInterleavedSpatial &&
          input.identity.projection == CIProjection::kNone &&
          input.identity.frame.representation != AoRepresentation::kSpinor &&
          input.identity.frozen_columns.empty(),
      ArrayErrorCode::kLayout);
  ArrayRequire(one.shape()[1] == active && active <= orbitals,
               ArrayErrorCode::kShape);
  const auto frozen = orbitals - active;
  ArrayRequire(frozen <= input.electrons / 2, ArrayErrorCode::kLayout);
  input.Validate();
  ArrayCheckOutput(one, input.one_body, input.chemists);
  ArrayCheckScratch(input.identity.columns, one);

  input.core_energy = CINormalOrderClosedInto<true>(
      one, 0, active, orbitals, input.core_energy,
      [&](auto p, auto q) { return input.one_body.At({p, q}); },
      [&](auto p, auto q, auto r, auto s) {
        return input.chemists.At({p, q, r, s});
      });
  for (std::size_t axis = 0; axis < 4; ++axis) {
    input.chemists =
        input.chemists.SliceAxis(axis, NDArraySlice::Range(0, active));
  }
  input.identity.frozen_columns = input.identity.columns.subspan(active);
  input.identity.columns = input.identity.columns.first(active);
  input.electrons -= 2 * frozen;
  input.one_body = one.AsConst();
  return input;
}

// Collinear integrals in independent alpha and beta orbital frames. The mixed
// view is (alpha alpha | beta beta). Canonical mode order is alpha then beta.
template <LapackScalar T>
struct CISpatialHamiltonianView {
  std::array<CIActiveSpaceIdentity, 2> orbitals;
  std::array<NDArray<const T, 2>, 2> one_body;
  std::array<NDArray<const T, 4>, 2> same_spin;
  NDArray<const T, 4> mixed_spin;
  std::size_t electrons;
  double core_energy;

  static CISpatialHamiltonianView Restricted(CIHamiltonianView<T> input) {
    ArrayRequire(input.layout == CIOrbitalLayout::kInterleavedSpatial &&
                     !input.HasCanonicalPairs(),
                 ArrayErrorCode::kLayout);
    return {{input.identity, input.identity},
            {input.one_body, input.one_body},
            {input.chemists, input.chemists},
            input.chemists,
            input.electrons,
            input.core_energy};
  }
  std::size_t AlphaModes() const {
    return one_body[0].shape()[0];
  }
  std::size_t Modes() const {
    return ArraySizeAdd(AlphaModes(), one_body[1].shape()[0]);
  }
  void Validate() const {
    ArrayRequire(orbitals[0].hamiltonian == orbitals[1].hamiltonian &&
                     electrons <= Modes(),
                 ArrayErrorCode::kLayout);
    for (std::size_t spin = 0; spin < 2; ++spin) {
      auto identity = orbitals[spin];
      ValidateCIColumns(identity.columns, identity.frozen_columns,
                        identity.frame.dimension);
      identity.frozen_columns = {};
      CIHamiltonianView<T>{identity,        one_body[spin],
                           same_spin[spin], 0,
                           core_energy,     CIOrbitalLayout::kSpinOrbital}
          .Validate();
      ArrayRequire(
          identity.projection == CIProjection::kNone &&
              identity.frame.representation != AoRepresentation::kSpinor,
          ArrayErrorCode::kLayout);
    }
    const auto a = AlphaModes(), b = one_body[1].shape()[0];
    ArrayRequire(std::ranges::equal(mixed_spin.shape(), std::array{a, a, b, b}),
                 ArrayErrorCode::kShape);
    for (std::size_t p = 0; p < a; ++p) {
      for (std::size_t r = 0; r < a; ++r) {
        for (std::size_t q = 0; q < b; ++q) {
          for (std::size_t s = 0; s < b; ++s) {
            ArrayRequire(CIHamiltonianView<T>::Equal(
                             mixed_spin.At({p, r, q, s}),
                             ArrayConjugate(mixed_spin.At({r, p, s, q}))),
                         ArrayErrorCode::kNumeric);
          }
        }
      }
    }
  }
  T OneBody(std::size_t p, std::size_t q) const {
    const auto a = AlphaModes();
    if (p < a && q < a) {
      return one_body[0].At({p, q});
    }
    return p >= a && q >= a ? one_body[1].At({p - a, q - a}) : T{};
  }
  // Canonical pairs p<q and r<s. Opposite spin has only a direct term.
  T Antisymmetrized(std::size_t p, std::size_t q, std::size_t r,
                    std::size_t s) const {
    const auto a = AlphaModes();
    if ((p < a) != (r < a) || (q < a) != (s < a)) {
      return {};
    }
    if (q < a) {
      return same_spin[0].At({p, r, q, s}) - same_spin[0].At({p, s, q, r});
    }
    if (p < a) {
      return mixed_spin.At({p, r, q - a, s - a});
    }
    p -= a;
    q -= a;
    r -= a;
    s -= a;
    return same_spin[1].At({p, r, q, s}) - same_spin[1].At({p, s, q, r});
  }
};

// Small-space preparation for a selected SCF coefficient frame. The result
// borrows the column indices and must be used while the selection is alive.
template <LapackScalar T>
CIActiveSpaceIdentity ValidateCIOrbitals(
    const AO2MOSelection<T>& selected, NDArray<const T, 2> overlap,
    AO2MODataVersion hamiltonian, std::span<const std::size_t> frozen = {},
    double tolerance = 1e-10) {
  selected.Validate(selected.frame);
  const auto n = selected.frame.dimension;
  ArrayRequire(overlap.shape()[0] == n && overlap.shape()[1] == n);
  ArrayRequire(std::isfinite(tolerance) && tolerance >= 0,
               ArrayErrorCode::kNumeric);
  ValidateCIColumns(selected.columns, frozen, selected.coefficients.shape()[1]);
  const auto count = ArraySizeAdd(selected.columns.size(), frozen.size());
  const auto column = [&](std::size_t i) {
    return i < selected.columns.size() ? selected.columns[i]
                                       : frozen[i - selected.columns.size()];
  };
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = 0; j < count; ++j) {
      T inner{};
      for (std::size_t u = 0; u < n; ++u) {
        T sc{};
        for (std::size_t v = 0; v < n; ++v) {
          sc += overlap.At({u, v}) * selected.coefficients.At({v, column(j)});
        }
        inner += ArrayConjugate(selected.coefficients.At({u, column(i)})) * sc;
      }
      ArrayRequire(std::abs(inner - T(i == j)) <= tolerance,
                   ArrayErrorCode::kNumeric);
    }
  }
  return {selected.frame,   hamiltonian,      selected.version,
          selected.columns, selected.channel, frozen};
}

}  // namespace autoqc
#endif  // AUTOQC_CI_INTEGRALS_HPP
