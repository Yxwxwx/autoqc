#ifndef AUTOQC_CI_DOUBLE_GROUP_SPACE_HPP
#define AUTOQC_CI_DOUBLE_GROUP_SPACE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "ci/abelian_space.hpp"
#include "ci/integrals.hpp"
#include "ci/space.hpp"
#include "method.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/double_group.hpp"
#include "utils/group_action.hpp"
#include "utils/lapack.hpp"
#include "utils/point_group.hpp"
#include "utils/solver.hpp"

namespace autoqc {

template <CIQuaternionGroup Group>
using CIDoubleGroupDiagonal =
    DoublePointGroupTable<Group::kBaseOrder == 8 ? PointGroup::kC2h
                                                 : PointGroup::kC2>;

template <class Symmetry>
using CISpinorIntegralScalar = std::conditional_t<
    CIQuaternionGroup<typename Symmetry::GroupType> &&
        std::is_same_v<typename Symmetry::AntiunitaryType, RequireTimeReversal>,
    double, std::complex<double>>;

// Count and label pairs in the same p < q order used by canonical CI ERIs.
template <class Group>
auto CICanonicalPairChargesInto(std::span<const std::uint16_t> modes,
                                std::span<std::uint16_t> pairs) {
  ArrayRequire(
      pairs.size() == PairCount(modes.size(), PairKind::kAntisymmetric),
      ArrayErrorCode::kShape);
  ArrayRequire(!ArrayRangesOverlap(modes.data(), modes.size_bytes(),
                                   pairs.data(), pairs.size_bytes()),
               ArrayErrorCode::kAliasing);
  ArrayRequire(
      std::ranges::all_of(modes, [](auto g) { return g < Group::kIrrepCount; }),
      ArrayErrorCode::kBounds);
  std::array<std::size_t, Group::kIrrepCount + 1> counts{};
  for (auto q = 1UZ, i = 0UZ; q < modes.size(); ++q) {
    for (auto p = 0UZ; p < q; ++p, ++i) {
      const auto charge =
          CIAbelianDeterminantSpace<Group>::Product(modes[p], modes[q]);
      pairs[i] = charge;
      ++counts[charge + 1];
    }
  }
  return counts;
}

struct CIDoubleGroupSelection {
  // In the parent table gauge, the two adjacent columns of each doublet
  // carry rows 0 and 1. The fully occupied frozen doublets have determinant +1.
  std::span<const std::uint16_t> active_doublets;
  std::uint16_t irrep = 0;
  unsigned row = 0;
  // Preserve partial aggregate initialization under
  // -Wmissing-field-initializers.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::uint16_t> frozen_doublets{};
};

struct CIDoubleGroupKramersSelection {
  CIDoubleGroupSelection sector;
  MonomialAntiunitaryAction active;
  MonomialAntiunitaryAction frozen{{}, {}, -1};
};

// A partner row read may invalidate the source span even for a resident
// provider. Save one canonical row independently of the provider's cache.
// The pair map is an involution, and Compare tests reversible covariance.
template <LapackScalar T, class Partner, class Compare>
void ForCIStreamedPairCovariance(const CIPairRowsView<T>& rows,
                                 std::size_t modes, std::span<T> scratch,
                                 Partner partner, Compare compare) {
  const auto pairs = PairCount(modes, PairKind::kAntisymmetric);
  ArrayRequire(scratch.size() >= pairs, ArrayErrorCode::kWorkspace);
  auto saved = scratch.first(pairs);
  for (auto input : {rows.cache, rows.diagonal}) {
    ArrayRequire(!ArrayRangesOverlap(saved.data(), saved.size_bytes(),
                                     input.data(), input.size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  const auto map = [&](std::size_t p, std::size_t q) {
    const auto a = partner(p), b = partner(q);
    return std::pair{
        PairIndex(std::max(a, b), std::min(a, b), PairKind::kAntisymmetric),
        a > b};
  };
  std::size_t row = 0;
  for (std::size_t q = 1; q < modes; ++q) {
    for (std::size_t p = 0; p < q; ++p, ++row) {
      const auto [partner_row, row_reversed] = map(p, q);
      if (partner_row < row) {
        continue;
      }
      auto source = rows.ReadRow(row);
      auto mapped = source;
      if (row != partner_row) {
        ArrayRequire(!ArrayRangesOverlap(saved.data(), saved.size_bytes(),
                                         source.data(), source.size_bytes()),
                     ArrayErrorCode::kAliasing);
        std::ranges::copy(source, saved.begin());
        source = saved;
        mapped = rows.ReadRow(partner_row);
      }
      std::size_t column = 0;
      for (std::size_t s = 1; s < modes; ++s) {
        for (std::size_t r = 0; r < s; ++r, ++column) {
          const auto [partner_column, column_reversed] = map(r, s);
          if (row == partner_row && partner_column < column) {
            continue;
          }
          const T original =
              row == column ? rows.diagonal[row] : source[column];
          const T swapped = partner_row == partner_column
                                ? rows.diagonal[partner_row]
                                : mapped[partner_column];
          compare(p, q, r, s, original,
                  row_reversed != column_reversed ? -swapped : swapped);
        }
      }
    }
  }
}

enum class CICovarianceRoundoff : std::uint8_t { kStrict, kNative };

template <LapackScalar T>
bool CICovarianceEqual(T a, T b, CICovarianceRoundoff roundoff) {
  return roundoff == CICovarianceRoundoff::kNative
             ? CINativeWithinRoundoff(a, b)
             : CIHamiltonianView<T>::Equal(a, b);
}

template <LapackScalar T>
std::array<bool, 2> CheckCISpinorTimeReversal(
    CIHamiltonianView<T> h, const MonomialAntiunitaryAction& active,
    const MonomialAntiunitaryAction& frozen,
    std::span<std::type_identity_t<T>> pair_scratch = {},
    CICovarianceRoundoff roundoff = CICovarianceRoundoff::kStrict) {
  const auto modes = h.Modes();
  ArrayRequire(active.Dimension() == modes && active.SquareSign() == -1 &&
                   frozen.Dimension() == h.identity.frozen_columns.size() &&
                   frozen.SquareSign() == -1,
               ArrayErrorCode::kLayout);
  const auto d = active.Destinations();
  const auto phase = active.Phases();
  std::array exact{true, true};
  // The one- and two-body operators have an even number of spinor legs.
  for (std::size_t p = 0; p < modes; ++p) {
    if (p > d[p]) {
      continue;
    }
    for (std::size_t q = 0; q < modes; ++q) {
      const auto pq = 4U + phase[p] - phase[q];
      const auto value = h.one_body.At({d[p], d[q]});
      const auto transformed =
          MonomialQuarterTurn(pq & 3U, std::conj(h.one_body.At({p, q})));
      ArrayRequire(
          CICovarianceEqual<std::complex<double>>(value, transformed, roundoff),
          ArrayErrorCode::kLayout);
      exact[0] &= value == transformed;
      if (h.HasCanonicalPairs()) {
        continue;
      }
      for (std::size_t r = 0; r < modes; ++r) {
        for (std::size_t s = 0; s < modes; ++s) {
          const auto exponent = pq + 4U + phase[r] - phase[s];
          const auto raw = h.chemists.At({d[p], d[q], d[r], d[s]});
          const auto reversed = MonomialQuarterTurn(
              exponent & 3U, std::conj(h.chemists.At({p, q, r, s})));
          ArrayRequire(
              CICovarianceEqual<std::complex<double>>(raw, reversed, roundoff),
              ArrayErrorCode::kLayout);
          exact[1] &= raw == reversed;
        }
      }
    }
  }
  const auto compare_pairs = [&](auto p, auto q, auto r, auto s, auto value,
                                 auto reversed) {
    const auto exponent = 8U + phase[p] + phase[q] - phase[r] - phase[s];
    const auto transformed =
        MonomialQuarterTurn(exponent & 3U, std::conj(value));
    ArrayRequire(CICovarianceEqual<std::complex<double>>(reversed, transformed,
                                                         roundoff),
                 ArrayErrorCode::kLayout);
    exact[1] &= reversed == transformed;
  };
  if (h.pair_rows && !pair_scratch.empty()) {
    ForCIStreamedPairCovariance(
        *h.pair_rows, modes, pair_scratch, [&](auto p) { return d[p]; },
        compare_pairs);
  } else if (h.HasCanonicalPairs()) {
    for (std::size_t q = 1; q < modes; ++q) {
      for (std::size_t p = 0; p < q; ++p) {
        for (std::size_t s = 1; s < modes; ++s) {
          for (std::size_t r = 0; r < s; ++r) {
            const auto value = h.Antisymmetrized(d[p], d[q], d[r], d[s]);
            compare_pairs(p, q, r, s, h.Antisymmetrized(p, q, r, s), value);
          }
        }
      }
    }
  }
  return exact;
}

template <LapackScalar T>
void CheckCIDoubletTimeReversal(
    CIHamiltonianView<T> h, const CIDoubleGroupKramersSelection& selection,
    std::span<std::type_identity_t<T>> pair_scratch = {}) {
  const auto check = [](const MonomialAntiunitaryAction& action,
                        std::size_t count) {
    ArrayRequire(action.Dimension() == count && count % 2 == 0 &&
                     action.SquareSign() == -1,
                 ArrayErrorCode::kLayout);
    for (std::size_t p = 0; p < count; ++p) {
      ArrayRequire(action.Destinations()[p] == (p ^ 1U) &&
                       action.Phases()[p] == 2 * (p % 2),
                   ArrayErrorCode::kLayout);
    }
  };
  check(selection.active, h.Modes());
  check(selection.frozen, h.identity.frozen_columns.size());
  CheckCISpinorTimeReversal(h, selection.active, selection.frozen,
                            pair_scratch);
}

// A bit per colex address and a prefix per word suffice for rank/select.
struct CIDeterminantOrbitIndex {
  using Word = CIDeterminantSpace::Word;
  static constexpr auto kBits = CIDeterminantSpace::kWordBits;
  template <class Space, class Keep>
  void Prepare(const Space& strings, std::uint16_t irrep, std::span<Word> bits,
               Allocator allocator, Keep&& keep) {
    const auto count = strings.Dimension(irrep);
    leaders =
        AllocateSolverBuffer<Word>(allocator, CIDeterminantSpace::Words(count));
    prefix = AllocateSolverBuffer<std::size_t>(allocator,
                                               ArraySizeAdd(leaders.Size(), 1));
    for (std::size_t index = 0; index < count; ++index) {
      strings.UnrankInto(irrep, index, bits);
      if (keep(index, bits)) {
        CIDeterminantSpace::Toggle(leaders.Span(), index);
      }
    }
    for (std::size_t i = 0; i < leaders.Size(); ++i) {
      prefix.Data()[i + 1] =
          prefix.Data()[i] + std::popcount(leaders.Data()[i]);
    }
  }
  std::size_t Dimension() const {
    return prefix.Span().back();
  }
  bool Contains(std::size_t raw) const {
    return (leaders.Data()[raw / kBits] >> (raw % kBits)) & 1;
  }
  std::size_t Rank(std::size_t raw) const {
    const auto word = leaders.Data()[raw / kBits];
    const auto below = (Word{1} << (raw % kBits)) - 1;
    return prefix.Data()[raw / kBits] + std::popcount(word & below);
  }
  std::size_t Select(std::size_t row) const {
    const auto bound = std::ranges::upper_bound(prefix.Span(), row);
    const auto i = as<std::size_t>(bound - prefix.Span().begin()) - 1;
    auto word = leaders.Data()[i];
    for (auto skip = row - prefix.Data()[i]; skip; --skip) {
      word &= word - 1;
    }
    return i * kBits + std::countr_zero(word);
  }

  Buffer<Word> leaders;
  Buffer<std::size_t> prefix;
};

// Exterior power of the monomial doublet action. A multiplicity vector has
// one determinant on a fermion row, and at most two on a boson row.
template <CIQuaternionGroup Group>
class CIDoubleGroupDeterminantSpace {
  using C = std::complex<double>;
  using Word = CIDeterminantSpace::Word;
  using Sub = CIDoubleGroupDiagonal<Group>;
  using Abelian = CIAbelianDeterminantSpace<Sub>;
  static constexpr auto kBits = CIDeterminantSpace::kWordBits;
  static constexpr double kNormalizedPair = 0.707106781186547524400844362104849;
  static constexpr Word kEven = 0x5555555555555555ULL;

  enum class Occupation : std::uint8_t { kFirst, kFixed, kSecond };

  static Occupation PartnerOrder(std::span<const Word> bits) {
    for (auto word : std::views::reverse(bits)) {
      const auto single = (word ^ (word >> 1)) & kEven;
      if (single) {
        return word & std::bit_floor(single) ? Occupation::kFirst
                                             : Occupation::kSecond;
      }
    }
    return Occupation::kFixed;
  }

 public:
  template <LapackScalar T>
  CIDoubleGroupDeterminantSpace(
      CIDoubleGroupSelection selection, CIHamiltonianView<T> h,
      std::span<std::uint16_t> labels,
      std::span<std::type_identity_t<T>> pair_scratch = {})
      : modes_(h.Modes()),
        electrons_(h.electrons),
        irrep_(selection.irrep),
        row_(selection.row) {
    ArrayRequire(h.layout == CIOrbitalLayout::kSpinOrbital && modes_ % 2 == 0 &&
                     labels.size() == modes_ &&
                     selection.active_doublets.size() == modes_ / 2 &&
                     h.identity.frozen_columns.size() % 2 == 0 &&
                     selection.frozen_doublets.size() ==
                         h.identity.frozen_columns.size() / 2 &&
                     irrep_ < Group::kIrrepCount &&
                     row_ < Group::Dimension(irrep_) &&
                     Group::CentralSign(irrep_) == (electrons_ % 2 ? -1 : 1),
                 ArrayErrorCode::kLayout);
    const auto valid_doublet = [](auto irrep) {
      if (irrep >= Group::kIrrepCount || Group::Dimension(irrep) != 2 ||
          Group::CentralSign(irrep) != -1) {
        return false;
      }
      return Group::Representation(irrep, SwapElement()) ==
             std::array<C, 4>{C{}, C(0, -1), C(0, -1), C{}};
    };
    ArrayRequire(
        std::ranges::all_of(selection.active_doublets, valid_doublet) &&
            std::ranges::all_of(selection.frozen_doublets, valid_doublet),
        ArrayErrorCode::kLayout);
    for (std::size_t copy = 0; copy < selection.active_doublets.size();
         ++copy) {
      const auto irrep = selection.active_doublets[copy];
      for (unsigned row = 0; row < 2; ++row) {
        labels[2 * copy + row] = DiagonalLabel(irrep, row);
      }
    }
    first_irrep_ = DiagonalLabel(irrep_, 0);
    row_irrep_ = DiagonalLabel(irrep_, row_);
    eigen_sign_ = IsPairSector() ? RowSwapSign(irrep_) : 1.;
    exact_swap_ = ValidateRowSwap(h, pair_scratch);
  }

  void Prepare(const Abelian& strings, std::span<Word> bits,
               Allocator allocator) {
    strings_ = &strings;
    const auto count = strings.Dimension(first_irrep_);
    if (!IsPairSector()) {
      ArrayRequire(count == strings.Dimension(DiagonalLabel(irrep_, 1)),
                   ArrayErrorCode::kLayout);
      dimension_ = count;
      return;
    }
    target_.Prepare(strings, first_irrep_, bits, allocator,
                    [&](std::size_t, std::span<const Word> occupation) {
                      const auto order = PartnerOrder(occupation);
                      return order == Occupation::kFirst ||
                             (order == Occupation::kFixed && eigen_sign_ == 1.);
                    });
    dimension_ = target_.Dimension();
    CheckOrbitCount(count, dimension_, first_irrep_, electrons_,
                    eigen_sign_ == 1.);
  }

  // Only the one-dimensional parent sectors are closed under the swap.
  // Numerical covariance within tolerance alone does not justify folding.
  bool FoldSpectators(std::size_t degree) const {
    return IsPairSector() && exact_swap_[degree - 1];
  }
  bool ExactPairSwap() const {
    return exact_swap_[1];
  }
  static bool KeepOneBodyChannel(std::uint16_t irrep) {
    // The swap exchanges the +i and -i characters of the z half-turn.
    return Sub::Character(irrep, 1).imag() < 0.;
  }
  std::size_t PrepareSpectators(const Abelian& strings, std::uint16_t irrep,
                                std::span<Word> bits, Allocator allocator) {
    auto& index = spectators_[irrep];
    index.Prepare(strings, irrep, bits, allocator,
                  [](std::size_t, std::span<const Word> occupation) {
                    return PartnerOrder(occupation) != Occupation::kSecond;
                  });
    CheckOrbitCount(strings.Dimension(irrep), index.Dimension(), irrep,
                    electrons_ - 2, true);
    return index.Dimension();
  }
  std::optional<std::size_t> SpectatorRank(std::uint16_t irrep,
                                           std::size_t raw) const {
    const auto& index = spectators_[irrep];
    if (!index.Contains(raw)) {
      return std::nullopt;
    }
    return index.Rank(raw);
  }
  std::size_t SpectatorAddress(std::uint16_t irrep, std::size_t row) const {
    return spectators_[irrep].Select(row);
  }
  static bool Fixed(std::span<const Word> bits) {
    return PartnerOrder(bits) == Occupation::kFixed;
  }

  std::uint16_t Irrep() const {
    return irrep_;
  }
  unsigned Row() const {
    return row_;
  }
  std::uint16_t DiagonalIrrep() const {
    return row_irrep_;
  }
  bool IsPairSector() const {
    return electrons_ % 2 == 0;
  }
  std::size_t Dimension() const {
    return dimension_;
  }

  // The second weight is zero for a single determinant.
  std::array<double, 2> ComponentsInto(std::size_t row, std::span<Word> bits,
                                       std::span<Word> partner) const {
    ArrayRequire(strings_ && row < dimension_ &&
                     bits.size() == CIDeterminantSpace::Words(modes_) &&
                     partner.size() == bits.size(),
                 ArrayErrorCode::kBounds);
    ArrayRequire(!ArrayRangesOverlap(bits.data(), bits.size_bytes(),
                                     partner.data(), partner.size_bytes()),
                 ArrayErrorCode::kAliasing);
    if (!IsPairSector()) {
      if (row_ == 0) {
        strings_->UnrankInto(first_irrep_, row, bits);
        return {1., 0.};
      }
      strings_->UnrankInto(first_irrep_, row, partner);
      Swap(partner, bits);
      return {SwapSign(bits), 0.};
    }
    strings_->UnrankInto(first_irrep_, target_.Select(row), bits);
    if (Fixed(bits)) {
      return {1., 0.};
    }
    Swap(bits, partner);
    return {kNormalizedPair, kNormalizedPair * eigen_sign_ * SwapSign(bits)};
  }

  // Lookup in the selected diagonal slice, after degree/irrep routing.
  // A zero weight denotes a fixed determinant excluded by the full group.
  std::pair<std::size_t, double> Address(std::span<const Word> bits,
                                         std::span<Word> partner) const {
    if (!IsPairSector()) {
      if (row_ == 0) {
        return {strings_->Rank(first_irrep_, bits), 1.};
      }
      Swap(bits, partner);
      return {strings_->Rank(first_irrep_, partner), SwapSign(bits)};
    }
    const auto order = PartnerOrder(bits);
    const bool fixed = order == Occupation::kFixed;
    if (fixed && eigen_sign_ != 1.) {
      return {0, 0.};
    }
    if (order == Occupation::kSecond) {
      Swap(bits, partner);
      return {target_.Rank(strings_->Rank(first_irrep_, partner)),
              kNormalizedPair * eigen_sign_ * SwapSign(bits)};
    }
    return {target_.Rank(strings_->Rank(first_irrep_, bits)),
            fixed ? 1. : kNormalizedPair};
  }

  // The only off-diagonal within a pair orbit comes from swapping two
  // singly occupied adjacent doublets. Each within-doublet hop has phase +1.
  template <LapackScalar T>
  T PairElement(CIHamiltonianView<T> h, std::span<const Word> bits) const {
    std::array<std::size_t, 2> occupied{};
    std::size_t count = 0;
    for (std::size_t w = 0; w < bits.size(); ++w) {
      auto single = (bits[w] ^ (bits[w] >> 1)) & kEven;
      while (single) {
        if (count == occupied.size()) {
          return {};
        }
        const auto p = as<unsigned>(std::countr_zero(single));
        occupied[count++] = w * kBits + p + ((bits[w] >> p & 1) == 0);
        single &= single - 1;
      }
    }
    if (count != 2) {
      return {};
    }
    const auto [p, q] = occupied;
    return h.Antisymmetrized(p, q, p ^ 1, q ^ 1);
  }

 private:
  static constexpr std::uint16_t Embed(std::uint16_t g) {
    for (std::uint16_t h = 0; h < Group::kBaseOrder; ++h) {
      if (Group::CoordinateMask(h) == Sub::CoordinateMask(g)) {
        return h + (g >= Sub::kBaseOrder ? Group::kCentral : 0);
      }
    }
    throw std::logic_error("Missing diagonal subgroup element");
  }
  static constexpr std::uint16_t SwapElement() {
    for (auto mask : {6U, 1U}) {
      for (std::uint16_t g = 0; g < Group::kBaseOrder; ++g) {
        if (Group::CoordinateMask(g) == mask) {
          return g;
        }
      }
    }
    throw std::logic_error("Missing doublet swap");
  }

 public:
  static constexpr int RowSwapSign(std::uint16_t irrep) {
    ArrayRequire(Group::Dimension(irrep) == 1 && Group::CentralSign(irrep) == 1,
                 ArrayErrorCode::kLayout);
    return Group::Character(irrep, SwapElement()).real() > 0. ? 1 : -1;
  }

  static std::uint16_t DiagonalLabel(std::uint16_t irrep, unsigned row) {
    ArrayRequire(row < Group::Dimension(irrep), ArrayErrorCode::kLayout);
    for (std::uint16_t label = 0; label < Sub::kIrrepCount; ++label) {
      bool match = true;
      for (std::uint16_t g = 0; g < Sub::kOrder; ++g) {
        const auto matrix = Group::Representation(irrep, Embed(g));
        match &= matrix[3 * row] == Sub::Character(label, g);
      }
      if (match) {
        return label;
      }
    }
    throw ArrayError(ArrayErrorCode::kLayout);
  }

 private:
  static void Swap(std::span<const Word> bits, std::span<Word> partner) {
    for (std::size_t i = 0; i < bits.size(); ++i) {
      partner[i] = ((bits[i] & kEven) << 1) | ((bits[i] >> 1) & kEven);
    }
  }
  void CheckOrbitCount(std::size_t raw, std::size_t representatives,
                       std::uint16_t irrep, std::size_t electrons,
                       bool include_fixed) const {
    const auto fixed = irrep == Sub::kIdentity ? CIDeterminantSpace::Dimension(
                                                     modes_ / 2, electrons / 2)
                                               : 0;
    ArrayRequire(
        raw >= fixed && (raw - fixed) % 2 == 0 &&
            representatives == (raw - fixed) / 2 + (include_fixed ? fixed : 0),
        ArrayErrorCode::kLayout);
  }
  double SwapSign(std::span<const Word> bits) const {
    // The generator contributes (-i)^N, with one exterior permutation
    // sign per doubly occupied spinor doublet. For odd N divide by -i.
    unsigned parity = electrons_ / 2 % 2;
    for (auto word : bits) {
      parity ^= std::popcount(word & (word >> 1) & kEven) & 1;
    }
    return parity ? -1. : 1.;
  }

 public:
  template <LapackScalar T>
  static std::array<bool, 2> ValidateRowSwap(
      CIHamiltonianView<T> h, std::span<T> pair_scratch = {},
      CICovarianceRoundoff roundoff = CICovarianceRoundoff::kStrict) {
    ArrayRequire(h.Modes() % 2 == 0, ArrayErrorCode::kLayout);
    std::array exact{true, true};
    const auto compare = [&](std::size_t term, T value, T swapped) {
      if (value == swapped) {
        ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kLayout);
      } else {
        exact[term] = false;
        ArrayRequire(CICovarianceEqual(value, swapped, roundoff),
                     ArrayErrorCode::kLayout);
      }
    };
    for (std::size_t p = 0; p < h.Modes(); ++p) {
      for (std::size_t q = 0; q < h.Modes(); ++q) {
        if (h.electrons > 0) {
          compare(0, h.OneBody(p, q), h.OneBody(p ^ 1, q ^ 1));
        }
        if (h.electrons < 2 || p >= q ||
            (h.pair_rows && !pair_scratch.empty())) {
          continue;
        }
        for (std::size_t r = 0; r < h.Modes(); ++r) {
          for (std::size_t s = r + 1; s < h.Modes(); ++s) {
            compare(1, h.Antisymmetrized(p, q, r, s),
                    h.Antisymmetrized(p ^ 1, q ^ 1, r ^ 1, s ^ 1));
          }
        }
      }
    }
    if (h.electrons >= 2 && h.pair_rows && !pair_scratch.empty()) {
      ForCIStreamedPairCovariance(
          *h.pair_rows, h.Modes(), pair_scratch, [](auto p) { return p ^ 1UZ; },
          [&](auto, auto, auto, auto, T value, T swapped) {
            compare(1, value, swapped);
          });
    }
    return exact;
  }

 private:
  std::size_t modes_, electrons_;
  std::uint16_t irrep_, first_irrep_ = 0, row_irrep_ = 0;
  unsigned row_;
  double eigen_sign_ = 1.;
  const Abelian* strings_ = nullptr;
  std::size_t dimension_ = 0;
  std::array<bool, 2> exact_swap_{};
  CIDeterminantOrbitIndex target_;
  std::array<CIDeterminantOrbitIndex, Sub::kIrrepCount> spectators_;
};

template <class Group>
struct CISTPGroupTraits {
  using Diagonal = Group;
  struct CoupledSpace {};
};

template <CIQuaternionGroup Group>
struct CISTPGroupTraits<Group> {
  using Diagonal = CIDoubleGroupDiagonal<Group>;
  using CoupledSpace = std::optional<CIDoubleGroupDeterminantSpace<Group>>;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_DOUBLE_GROUP_SPACE_HPP
