#ifndef AUTOQC_SCF_SYMMETRY_STATE_HPP
#define AUTOQC_SCF_SYMMETRY_STATE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "mol/symmetry.hpp"
#include "scf/iteration.hpp"
#include "scf/reference.hpp"
#include "utils/allocator.hpp"
#include "utils/double_group.hpp"
#include "utils/group_action.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/point_group.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry_basis.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Fixed-axis ordinary groups only. The numerical orbital policy below is
// independent of group type; tables and geometry dispatch occur in preparation.
template <class F>
void SCFVisitPointGroup(PointGroup group, F&& f) {
  switch (group) {
    case PointGroup::kC1:
      return f.template operator()<PointGroup::kC1>();
    case PointGroup::kCi:
      return f.template operator()<PointGroup::kCi>();
    case PointGroup::kC2:
      return f.template operator()<PointGroup::kC2>();
    case PointGroup::kCs:
      return f.template operator()<PointGroup::kCs>();
    case PointGroup::kC2h:
      return f.template operator()<PointGroup::kC2h>();
    case PointGroup::kC2v:
      return f.template operator()<PointGroup::kC2v>();
    case PointGroup::kD2:
      return f.template operator()<PointGroup::kD2>();
    case PointGroup::kD2h:
      return f.template operator()<PointGroup::kD2h>();
  }
  ArrayRequire(false, ArrayErrorCode::kLayout);
}

struct PointGroupSCFRequest {
  // Numbers of occupied orbitals, not electrons. Empty means Aufbau. A set
  // row specifies every irrep; entries beyond this group's order must be zero.
  std::array<std::optional<std::array<std::size_t, 8>>, 2> occupations;
  std::array<double, 3> origin{};
  double geometry_tolerance = 1e-9, matrix_tolerance = 1e-10;
  void Validate() const {
    for (double value : origin) {
      ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
    }
    ArrayRequire(std::isfinite(geometry_tolerance) && geometry_tolerance >= 0 &&
                     std::isfinite(matrix_tolerance) && matrix_tolerance > 0,
                 ArrayErrorCode::kNumeric);
  }
};

struct DoubleGroupSCFRequest {
  std::optional<std::array<std::size_t, 10>> occupations;
  std::array<double, 3> origin{};
  double geometry_tolerance = 1e-9, matrix_tolerance = 1e-10;
  void Validate() const {
    PointGroupSCFRequest checks;
    checks.origin = origin;
    checks.geometry_tolerance = geometry_tolerance;
    checks.matrix_tolerance = matrix_tolerance;
    checks.Validate();
    ArrayRequire(matrix_tolerance < 1, ArrayErrorCode::kNumeric);
  }
};

template <PointGroup group, class Antiunitary = NoTimeReversalReduction>
auto SCFDoubleGroupPackDefinition(const DoubleGroupSCFRequest& request = {}) {
  using G = DoublePointGroupTable<group>;
  static_assert(std::same_as<Antiunitary, NoTimeReversalReduction> ||
                std::same_as<Antiunitary, RequireTimeReversal>);
  request.Validate();
  std::array<std::uint64_t, SCFPointGroupStorage::kHeaderWords> words{};
  words[0] = SCFPointGroupStorage::kDoubleMagic;
  words[1] = static_cast<unsigned>(group);
  words[2] = G::kConvention;
  for (std::size_t i = 0; i < 3; ++i) {
    words[3 + i] = std::bit_cast<std::uint64_t>(request.origin[i]);
  }
  words[6] = std::bit_cast<std::uint64_t>(request.geometry_tolerance);
  words[7] = std::bit_cast<std::uint64_t>(request.matrix_tolerance);
  words[8] = (request.occupations ? 1U : 0U) |
             (std::same_as<Antiunitary, RequireTimeReversal> ? 2U : 0U);
  if (request.occupations) {
    for (std::size_t g = 0; g < request.occupations->size(); ++g) {
      const auto count = (*request.occupations)[g];
      ArrayRequire(g < G::kIrrepCount || count == 0, ArrayErrorCode::kLayout);
      if (g < G::kIrrepCount) {
        ArrayRequire(count % G::Dimension(g) == 0 &&
                         (G::CentralSign(g) == -1 || count == 0),
                     ArrayErrorCode::kLayout);
        if constexpr (std::same_as<Antiunitary, RequireTimeReversal>) {
          const auto dual = G::Dual(g);
          ArrayRequire(dual == g ? count % 2 == 0
                                 : count == (*request.occupations)[dual],
                       ArrayErrorCode::kLayout);
        }
      }
      words[9 + g] = count;
    }
  }
  return words;
}

inline std::uint64_t SCFEncodeDoubleGroupLabel(SymmetryBasisLabel label,
                                               bool active) {
  ArrayRequire(label.irrep < SCFPointGroupStorage::kInvalidIrrep &&
                   label.copy <= 0x7fffffffU,
               ArrayErrorCode::kOverflow);
  return static_cast<std::uint64_t>(label.irrep) |
         (static_cast<std::uint64_t>(label.row) << 16) |
         (static_cast<std::uint64_t>(label.copy) << 32) |
         (static_cast<std::uint64_t>(active) << 63);
}

inline std::array<std::uint64_t, 4> SCFOrbitalDigestWords(BasisDigest digest) {
  auto words = std::bit_cast<std::array<std::uint64_t, 4>>(digest);
  if constexpr (std::endian::native == std::endian::little) {
    for (auto& word : words) {
      word = std::byteswap(word);
    }
  }
  return words;
}

template <class Coefficients, class Occupation>
std::array<std::uint64_t, 4> SCFPointGroupOrbitalIdentity(
    std::size_t n, std::size_t channels, std::size_t rank,
    const Coefficients& coefficients, const Occupation& occupation) {
  BasisHash hash;
  hash.Text("autoqc-point-group-orbitals-v1");
  hash.Word(n);
  hash.Word(channels);
  hash.Word(rank);
  for (std::size_t h = 0; h < channels; ++h) {
    const auto c = coefficients(h);
    for (std::size_t j = 0; j < rank; ++j) {
      for (std::size_t p = 0; p < n; ++p) {
        const auto value = c.At({p, j});
        hash.Word(std::bit_cast<std::uint64_t>(double(std::real(value))));
        hash.Word(std::bit_cast<std::uint64_t>(double(std::imag(value))));
      }
      hash.Word(std::bit_cast<std::uint64_t>(double(occupation(h, j))));
    }
  }
  return SCFOrbitalDigestWords(hash.Finish());
}

template <class Coefficients, class Occupation, class Labels>
auto SCFDoubleGroupOrbitalIdentity(std::size_t n, std::size_t rank,
                                   const Coefficients& coefficients,
                                   const Occupation& occupation,
                                   std::span<const std::uint64_t> definition,
                                   const Labels& label) {
  ArrayRequire(
      definition.size() >= std::to_underlying(SCFPointGroupWord::kDimension),
      ArrayErrorCode::kShape);
  BasisHash hash;
  hash.Text("autoqc-double-group-orbitals-v1");
  for (auto word :
       SCFPointGroupOrbitalIdentity(n, 1, rank, coefficients, occupation)) {
    hash.Word(word);
  }
  for (auto word :
       definition.first(std::to_underlying(SCFPointGroupWord::kDimension))) {
    hash.Word(word);
  }
  for (std::size_t j = 0; j < n; ++j) {
    hash.Word(j < rank ? label(j) : SCFPointGroupStorage::kInvalidIrrep);
  }
  return SCFOrbitalDigestWords(hash.Finish());
}

inline auto SCFPointGroupPackDefinition(PointGroup group,
                                        const PointGroupSCFRequest& request) {
  request.Validate();
  std::array<std::uint64_t, SCFPointGroupStorage::kHeaderWords> words{};
  words[0] = SCFPointGroupStorage::kMagic;
  words[1] = static_cast<std::uint64_t>(group);
  SCFVisitPointGroup(group, [&]<PointGroup g>() {
    words[2] = PointGroupTable<g>::kConvention;
  });
  for (std::size_t i = 0; i < 3; ++i) {
    words[3 + i] = std::bit_cast<std::uint64_t>(request.origin[i]);
  }
  words[6] = std::bit_cast<std::uint64_t>(request.geometry_tolerance);
  words[7] = std::bit_cast<std::uint64_t>(request.matrix_tolerance);
  for (std::size_t h = 0; h < 2; ++h) {
    if (request.occupations[h]) {
      words[8] |= std::uint64_t{1} << h;
      for (std::size_t g = 0; g < 8; ++g) {
        words[9 + 8 * h + g] = (*request.occupations[h])[g];
      }
    }
  }
  return words;
}

// Immutable archived description, borrowed from its result/restart owner.
// Reading metadata is not a substitute for validating current numerical H.
class SCFPointGroupStateView {
 public:
  SCFPointGroupStateView(std::span<const std::uint64_t> words, AOFrame frame,
                         BasisDigest method, BasisDigest molecule,
                         std::size_t channels, std::size_t rank)
      : words_(words), frame_(frame), method_(method), molecule_(molecule) {
    if (Empty()) {
      return;
    }
    ArrayRequire(
        words.size() ==
                SCFPointGroupStorage::Words(frame.dimension, channels) &&
            SCFPointGroupStorage::ValidMagic(words[0]) &&
            words[1] <= static_cast<std::uint64_t>(PointGroup::kD2h) &&
            words[std::to_underlying(SCFPointGroupWord::kDimension)] ==
                frame.dimension &&
            words[std::to_underlying(SCFPointGroupWord::kChannels)] ==
                channels &&
            words[std::to_underlying(SCFPointGroupWord::kRank)] == rank &&
            rank > 0 && rank <= frame.dimension && channels > 0 &&
            channels <= 2,
        ArrayErrorCode::kLayout);
    if (IsDoubleGroup()) {
      ValidateDoubleMetadata();
      return;
    }
    ArrayRequire(words[8] < (std::uint64_t{1} << channels),
                 ArrayErrorCode::kLayout);
    std::size_t order = 0;
    SCFVisitPointGroup(Group(), [&]<PointGroup g>() {
      order = PointGroupTable<g>::kIrrepCount;
      ArrayRequire(Convention() == PointGroupTable<g>::kConvention,
                   ArrayErrorCode::kLayout);
    });
    const auto request = Request();
    request.Validate();
    for (std::size_t h = 0; h < 2; ++h) {
      for (std::size_t g = 0; g < 8; ++g) {
        ArrayRequire(((words[8] & (std::uint64_t{1} << h)) ||
                      words[9 + 8 * h + g] == 0) &&
                         (g < order || words[9 + 8 * h + g] == 0) &&
                         words[9 + 8 * h + g] <= frame.dimension,
                     ArrayErrorCode::kLayout);
      }
    }
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t j = 0; j < frame.dimension; ++j) {
        const auto label =
            words[SCFPointGroupStorage::kHeaderWords + h * frame.dimension + j];
        ArrayRequire(j < rank ? label < order
                              : label == SCFPointGroupStorage::kInvalidIrrep,
                     ArrayErrorCode::kLayout);
      }
    }
  }
  bool Empty() const {
    return words_.empty();
  }
  bool IsDoubleGroup() const {
    return !Empty() && words_[0] == SCFPointGroupStorage::kDoubleMagic;
  }
  bool RequiresTimeReversal() const {
    return IsDoubleGroup() && (words_[8] & 2U);
  }
  SymmetryBasisLabel Label(std::size_t j) const {
    ArrayRequire(IsDoubleGroup() && j < Rank(), ArrayErrorCode::kBounds);
    const auto value = words_[SCFPointGroupStorage::kHeaderWords + j];
    return {Convention(), static_cast<std::size_t>((value >> 32) & 0x7fffffffU),
            static_cast<std::uint16_t>(value & 65535U),
            static_cast<std::uint16_t>((value >> 16) & 65535U)};
  }
  bool Active(std::size_t j) const {
    ArrayRequire(IsDoubleGroup() && j < Rank(), ArrayErrorCode::kBounds);
    return words_[SCFPointGroupStorage::kHeaderWords + j] >> 63;
  }
  // Theta e_j = sign*e_partner, in this convention's verified common gauge.
  std::pair<std::size_t, int> KramersPartner(std::size_t j) const {
    ArrayRequire(RequiresTimeReversal() && j < Rank(), ArrayErrorCode::kLayout);
    const auto labels =
        words_.subspan(SCFPointGroupStorage::kHeaderWords, Rank());
    const auto first = [&](std::uint16_t irrep) {
      return static_cast<std::size_t>(
          std::lower_bound(labels.begin(), labels.end(), irrep,
                           [](std::uint64_t word, std::uint16_t g) {
                             return (word & 65535U) < g;
                           }) -
          labels.begin());
    };
    const auto label = Label(j);
    std::pair<std::size_t, int> result;
    SCFVisitPointGroup(Group(), [&]<PointGroup g>() {
      using G = DoublePointGroupTable<g>;
      const auto dual = G::Dual(label.irrep);
      const auto start = first(label.irrep);
      const auto local = j - start;
      result = {
          dual == label.irrep ? start + (local ^ 1U) : first(dual) + local,
          dual == label.irrep ? (local % 2 ? -1 : 1)
                              : (label.irrep < dual ? 1 : -1)};
    });
    return result;
  }
  DoubleGroupSCFRequest DoubleGroupRequest() const {
    ArrayRequire(IsDoubleGroup(), ArrayErrorCode::kLayout);
    DoubleGroupSCFRequest request;
    for (std::size_t i = 0; i < 3; ++i) {
      request.origin[i] = std::bit_cast<double>(words_[3 + i]);
    }
    request.geometry_tolerance = std::bit_cast<double>(words_[6]);
    request.matrix_tolerance = std::bit_cast<double>(words_[7]);
    if (words_[8] & 1U) {
      request.occupations.emplace();
      for (std::size_t i = 0; i < 10; ++i) {
        (*request.occupations)[i] = MoleInputSizeWord(words_[9 + i]);
      }
    }
    return request;
  }
  void ValidateEnergies(std::span<const double> energies) const {
    ArrayRequire(IsDoubleGroup() && energies.size() == Rank(),
                 ArrayErrorCode::kShape);
    const bool rkb = frame_.layout == AOFrameLayout::kRkb;
    const auto c = .5 / frame_.small_component_scale;
    ArrayRequire(!rkb || (std::isfinite(c) && c > 0 && std::isfinite(c * c)),
                 ArrayErrorCode::kNumeric);
    for (std::size_t j = 0; j < Rank(); ++j) {
      ArrayRequire(std::isfinite(energies[j]), ArrayErrorCode::kNumeric);
      ArrayRequire(Active(j) == (!rkb || energies[j] > -c * c),
                   ArrayErrorCode::kLayout);
    }
  }
  PointGroup Group() const {
    Require();
    return static_cast<PointGroup>(words_[1]);
  }
  std::uint64_t Convention() const {
    Require();
    return words_[2];
  }
  AOFrame Frame() const {
    return frame_;
  }
  BasisDigest MethodIdentity() const {
    return method_;
  }
  BasisDigest MoleculeIdentity() const {
    return molecule_;
  }
  std::span<const std::uint64_t> Words() const {
    return words_;
  }
  std::size_t Rank() const {
    Require();
    return static_cast<std::size_t>(
        words_[std::to_underlying(SCFPointGroupWord::kRank)]);
  }
  std::size_t Channels() const {
    Require();
    return static_cast<std::size_t>(
        words_[std::to_underlying(SCFPointGroupWord::kChannels)]);
  }
  std::span<const std::uint64_t> Irreps(std::size_t channel) const {
    ArrayRequire(!IsDoubleGroup(), ArrayErrorCode::kLayout);
    ArrayRequire(channel < Channels(), ArrayErrorCode::kBounds);
    return words_.subspan(
        SCFPointGroupStorage::kHeaderWords + channel * frame_.dimension,
        Rank());
  }
  std::span<const std::uint64_t, 4> OrbitalIdentity() const {
    Require();
    return words_
        .subspan<std::to_underlying(SCFPointGroupWord::kOrbitalIdentity), 4>();
  }
  PointGroupSCFRequest Request() const {
    Require();
    ArrayRequire(!IsDoubleGroup(), ArrayErrorCode::kLayout);
    PointGroupSCFRequest result;
    for (std::size_t i = 0; i < 3; ++i) {
      result.origin[i] = std::bit_cast<double>(words_[3 + i]);
    }
    result.geometry_tolerance = std::bit_cast<double>(words_[6]);
    result.matrix_tolerance = std::bit_cast<double>(words_[7]);
    for (std::size_t h = 0; h < 2; ++h) {
      if (words_[8] & (std::uint64_t{1} << h)) {
        result.occupations[h].emplace();
        for (std::size_t g = 0; g < 8; ++g) {
          (*result.occupations[h])[g] =
              MoleInputSizeWord(words_[9 + 8 * h + g]);
        }
      }
    }
    return result;
  }
  void RequireDefinition(std::span<const std::uint64_t> definition) const {
    Require();
    ArrayRequire(
        definition.size() == SCFPointGroupStorage::kHeaderWords &&
            std::ranges::equal(
                words_.first(std::to_underlying(SCFPointGroupWord::kDimension)),
                definition.first(
                    std::to_underlying(SCFPointGroupWord::kDimension))),
        ArrayErrorCode::kLayout);
  }
  template <class Coefficients, class Occupation>
  void ValidateOrbitals(const Mole& molecule, const Coefficients& coefficients,
                        const Occupation& occupation, Allocator allocator,
                        std::size_t limit = kMaxAllocation) const {
    ValidateOrbitals(molecule, coefficients, occupation, allocator, limit,
                     nullptr);
  }
  template <class Coefficients, class Occupation, class Check>
  void ValidateOrbitals(const Mole& molecule, const Coefficients& coefficients,
                        const Occupation& occupation, Allocator allocator,
                        std::size_t limit, const Check& check) const {
    Require();
    if (IsDoubleGroup()) {
      ValidateDoubleOrbitals(molecule, coefficients, occupation, allocator,
                             limit, check);
      return;
    }
    ArrayRequire(molecule.View().state_hash == molecule_ &&
                     MakeAOFrame(molecule.View(),
                                 AoRepresentation::kSpherical) == frame_,
                 ArrayErrorCode::kLayout);
    const auto digest = SCFPointGroupOrbitalIdentity(
        frame_.dimension, Channels(), Rank(), coefficients, occupation);
    ArrayRequire(std::ranges::equal(digest, OrbitalIdentity()),
                 ArrayErrorCode::kLayout);
    SCFVisitPointGroup(Group(), [&]<PointGroup g>() {
      const auto count =
          ArrayMultiply(PointGroupTable<g>::kOrder, frame_.dimension);
      const auto centers = ArrayMultiply(PointGroupTable<g>::kOrder,
                                         molecule.View().centers.size());
      auto bytes = ArraySizeAdd(
          ArrayMultiply(count, sizeof(std::size_t) + sizeof(std::int8_t)),
          ArraySizeAdd(ArrayMultiply(centers, sizeof(std::size_t)),
                       ArrayMultiply(Rank(), sizeof(std::uint16_t))));
      ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
      auto maps = AllocateSolverBuffer<std::size_t>(
          allocator, ArraySizeAdd(count, centers));
      auto phases = AllocateSolverBuffer<std::int8_t>(allocator, count);
      auto labels = AllocateSolverBuffer<std::uint16_t>(allocator, Rank());
      const auto request = Request();
      const auto action = MolecularPointGroupActionInto<g>(
          molecule, frame_.representation, maps.Span().first(count),
          phases.Span(), maps.Span().subspan(count), request.origin,
          request.geometry_tolerance);
      if constexpr (!std::same_as<Check, std::nullptr_t>) {
        check(action.action, NoTimeReversalReduction{});
      }
      for (std::size_t h = 0; h < Channels(); ++h) {
        const auto c = coefficients(h);
        const auto retained = c.SliceAxis(1, NDArraySlice::Range(0, Rank()));
        action.action.OrbitalIrrepsInto(retained, labels.Span(),
                                        request.matrix_tolerance);
        std::array<std::size_t, 8> occupied{};
        for (std::size_t j = 0; j < Rank(); ++j) {
          ArrayRequire(labels.Span()[j] == Irreps(h)[j],
                       ArrayErrorCode::kLayout);
          const double filling = occupation(h, j);
          ArrayRequire(std::isfinite(filling) && filling >= 0 && filling <= 2,
                       ArrayErrorCode::kNumeric);
          if (filling > 0) {
            ++occupied[labels.Span()[j]];
          }
        }
        if (request.occupations[h]) {
          ArrayRequire(occupied == *request.occupations[h],
                       ArrayErrorCode::kLayout);
        }
      }
    });
  }

 private:
  void ValidateDoubleMetadata() const {
    ArrayRequire(Channels() == 1 &&
                     frame_.representation == AoRepresentation::kSpinor &&
                     (frame_.layout == AOFrameLayout::kNative ||
                      frame_.layout == AOFrameLayout::kRkb) &&
                     std::isfinite(frame_.small_component_scale) &&
                     frame_.small_component_scale > 0 &&
                     (frame_.layout == AOFrameLayout::kRkb ||
                      frame_.small_component_scale == 1) &&
                     words_[8] < 4,
                 ArrayErrorCode::kLayout);
    if (frame_.layout == AOFrameLayout::kRkb) {
      ArrayRequire(Rank() == frame_.dimension && Rank() % 4 == 0,
                   ArrayErrorCode::kLayout);
    }
    const auto request = DoubleGroupRequest();
    request.Validate();
    SCFVisitPointGroup(Group(), [&]<PointGroup group>() {
      using G = DoublePointGroupTable<group>;
      const auto expected =
          RequiresTimeReversal()
              ? SCFDoubleGroupPackDefinition<group, RequireTimeReversal>(
                    request)
              : SCFDoubleGroupPackDefinition<group>(request);
      ArrayRequire(
          std::ranges::equal(
              words_.first(std::to_underlying(SCFPointGroupWord::kDimension)),
              std::span(expected).first(
                  std::to_underlying(SCFPointGroupWord::kDimension))),
          ArrayErrorCode::kLayout);
      std::array<std::size_t, G::kIrrepCount> counts{};
      std::size_t active = 0;
      SymmetryBasisLabel previous{};
      for (std::size_t j = 0; j < Rank(); ++j) {
        const auto label = Label(j);
        ArrayRequire(label.irrep < G::kIrrepCount &&
                         G::CentralSign(label.irrep) == -1 &&
                         label.row < G::Dimension(label.irrep),
                     ArrayErrorCode::kLayout);
        if (j == 0 || label.irrep != previous.irrep) {
          ArrayRequire(label.copy == 0 && label.row == 0 &&
                           (j == 0 ||
                            (label.irrep > previous.irrep &&
                             previous.row + 1 == G::Dimension(previous.irrep))),
                       ArrayErrorCode::kLayout);
        } else {
          const bool next = previous.row + 1 == G::Dimension(label.irrep);
          ArrayRequire(
              label.copy == previous.copy + static_cast<std::size_t>(next) &&
                  label.row == (next ? 0 : previous.row + 1),
              ArrayErrorCode::kLayout);
        }
        ArrayRequire(Active(j) == Active(j - label.row),
                     ArrayErrorCode::kLayout);
        ++counts[label.irrep];
        active += Active(j);
        previous = label;
      }
      ArrayRequire(
          previous.row + 1 == G::Dimension(previous.irrep) &&
              active ==
                  (frame_.layout == AOFrameLayout::kRkb ? Rank() / 2 : Rank()),
          ArrayErrorCode::kLayout);
      for (std::size_t j = Rank(); j < frame_.dimension; ++j) {
        ArrayRequire(words_[SCFPointGroupStorage::kHeaderWords + j] ==
                         SCFPointGroupStorage::kInvalidIrrep,
                     ArrayErrorCode::kLayout);
      }
      if (RequiresTimeReversal()) {
        for (std::size_t g = 0; g < counts.size(); ++g) {
          const auto dual = G::Dual(g);
          ArrayRequire(
              counts[g] == counts[dual] &&
                  (dual != g || G::Dimension(g) != 1 || counts[g] % 2 == 0),
              ArrayErrorCode::kLayout);
        }
      }
    });
    if (RequiresTimeReversal()) {
      for (std::size_t j = 0; j < Rank(); ++j) {
        ArrayRequire(Active(j) == Active(KramersPartner(j).first),
                     ArrayErrorCode::kLayout);
      }
    }
  }
  template <class Coefficients, class Occupation, class Check>
  void ValidateDoubleOrbitals(const Mole& molecule,
                              const Coefficients& coefficients,
                              const Occupation& occupation, Allocator allocator,
                              std::size_t limit, const Check& check) const {
    using T = std::remove_cvref_t<decltype(coefficients(0).At({0, 0}))>;
    if constexpr (!std::same_as<T, std::complex<double>>) {
      ArrayRequire(false, ArrayErrorCode::kLayout);
    } else {
      ArrayRequire(
          molecule.View().state_hash == molecule_ &&
              MakeAOFrame(molecule.View(), frame_.representation, frame_.layout,
                          frame_.small_component_scale) == frame_,
          ArrayErrorCode::kLayout);
      const auto c = coefficients(0);
      MonomialCheckMatrix(c, frame_.dimension, frame_.dimension);
      const auto digest = SCFDoubleGroupOrbitalIdentity(
          frame_.dimension, Rank(), coefficients, occupation, words_,
          [&](std::size_t j) {
            return words_[SCFPointGroupStorage::kHeaderWords + j];
          });
      ArrayRequire(std::ranges::equal(digest, OrbitalIdentity()),
                   ArrayErrorCode::kLayout);
      const auto request = DoubleGroupRequest();
      SCFVisitPointGroup(Group(), [&]<PointGroup group>() {
        using G = DoublePointGroupTable<group>;
        const auto n = frame_.dimension, count = ArrayMultiply(G::kOrder, n);
        const auto centers =
            ArrayMultiply(G::kBaseOrder, molecule.View().centers.size());
        const auto maps = ArraySizeAdd(count, RequiresTimeReversal() ? n : 0);
        const auto bytes = ArraySizeAdd(
            ArrayMultiply(ArraySizeAdd(maps, centers), sizeof(std::size_t)),
            ArraySizeAdd(maps,
                         ArrayMultiply(Rank(), sizeof(SymmetryBasisLabel))));
        ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
        auto indices = AllocateSolverBuffer<std::size_t>(
            allocator, ArraySizeAdd(maps, centers));
        auto phases = AllocateSolverBuffer<std::uint8_t>(allocator, maps);
        PmrResource resource(allocator);
        std::pmr::vector<SymmetryBasisLabel> labels(&resource);
        labels.resize(Rank());
        for (std::size_t j = 0; j < Rank(); ++j) {
          labels[j] = Label(j);
        }
        const auto action = MolecularSpinorPointGroupActionInto<group>(
            molecule, frame_, indices.Span().first(count),
            phases.Span().first(count), indices.Span().subspan(maps),
            request.origin, request.geometry_tolerance);
        const auto retained = c.SliceAxis(1, NDArraySlice::Range(0, Rank()));
        ArrayRequire(
            SymmetryBasisCovarianceError(action.action, retained, labels) <=
                request.matrix_tolerance,
            ArrayErrorCode::kLayout);
        if (RequiresTimeReversal()) {
          const auto theta = MolecularTimeReversalActionInto(
              molecule, frame_, indices.Span().subspan(count, n),
              phases.Span().subspan(count, n));
          ArrayRequire(theta.action.CommutationError(action.action) <=
                               request.matrix_tolerance &&
                           SymmetryKramersPairingDefect<G>(theta.action,
                                                           retained, labels) <=
                               request.matrix_tolerance,
                       ArrayErrorCode::kLayout);
          if constexpr (!std::same_as<Check, std::nullptr_t>) {
            check(action.action, theta.action);
          }
        } else {
          if constexpr (!std::same_as<Check, std::nullptr_t>) {
            check(action.action, NoTimeReversalReduction{});
          }
        }
        std::array<std::size_t, 10> occupied{};
        std::size_t total = 0;
        for (std::size_t j = 0; j < Rank(); ++j) {
          const double value = occupation(0, j);
          ArrayRequire(value == 0 || value == 1, ArrayErrorCode::kLayout);
          ArrayRequire(value == occupation(0, j - labels[j].row) &&
                           (Active(j) || value == 0),
                       ArrayErrorCode::kLayout);
          if (RequiresTimeReversal()) {
            ArrayRequire(value == occupation(0, KramersPartner(j).first),
                         ArrayErrorCode::kLayout);
          }
          if (value > 0) {
            ++occupied[labels[j].irrep];
            ++total;
          }
        }
        ArrayRequire(
            total == molecule.View().electrons &&
                (!request.occupations || occupied == *request.occupations),
            ArrayErrorCode::kLayout);
      });
    }
  }
  void Require() const {
    ArrayRequire(!Empty(), ArrayErrorCode::kLayout);
  }
  static std::size_t MoleInputSizeWord(std::uint64_t value) {
    ArrayRequire(value <= std::numeric_limits<std::size_t>::max(),
                 ArrayErrorCode::kOverflow);
    return static_cast<std::size_t>(value);
  }
  std::span<const std::uint64_t> words_;
  AOFrame frame_;
  BasisDigest method_, molecule_;
};

template <LapackScalar T>
SCFPointGroupStateView SCFResult<T>::PointGroupState() const& {
  return {payload_->point_group.Span(), Frame(),    Identity(),
          Molecule().View().state_hash, Channels(), Report().rank};
}

// Explicit release into the same scientific AO frame. Only columns and their
// gauge move; the physical density/Fock and total energy are copied unchanged.
template <LapackScalar T, class Constraint, LapackScalar U>
  requires std::convertible_to<U, T>
SCFResult<T> SCFReleaseSymmetryReference(
    const Mole& target, AOFrame frame, const BasisDigest& identity,
    const SCFResult<U>& reference,
    std::span<const std::uint64_t> source_definition) {
  constexpr bool paired = std::same_as<Constraint, KramersPaired>;
  constexpr bool shared = std::same_as<Constraint, HighSpinRohf>;
  constexpr std::size_t channels =
      shared || std::same_as<Constraint, CollinearUnrestricted> ? 2 : 1;
  constexpr double weight = std::same_as<Constraint, ClosedShell> ? 2 : 1;
  const auto n = frame.dimension, rank = reference.Report().rank;
  ArrayRequire(
      reference.Report().converged && frame == reference.Frame() &&
          target.View().state_hash == reference.Molecule().View().state_hash &&
          reference.Channels() == channels && rank > 0 && rank <= n,
      ArrayErrorCode::kLayout);
  const auto owner = target.ResourceOwner();
  ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kLayout);
  const auto snapshot = reference.PointGroupState();
  snapshot.RequireDefinition(source_definition);
  snapshot.ValidateOrbitals(
      reference.Molecule(),
      [&](std::size_t h) { return reference.Coefficients(h); },
      [&](std::size_t h, std::size_t j) { return reference.Occupations(h)[j]; },
      target.GetAllocator(), owner->AvailableBytes());
  if (snapshot.IsDoubleGroup()) {
    snapshot.ValidateEnergies(reference.Energies().first(rank));
  }
  if constexpr (paired) {
    static_assert(std::same_as<T, std::complex<double>> && std::same_as<U, T>);
    ArrayRequire(snapshot.RequiresTimeReversal() && rank % 2 == 0,
                 ArrayErrorCode::kLayout);
  }
  std::size_t electrons = 0;
  for (std::size_t h = 0; h < channels; ++h) {
    for (std::size_t j = 0; j < rank; ++j) {
      const auto filling = reference.Occupations(h)[j];
      ArrayRequire((filling == 0 || filling == weight) &&
                       std::isfinite(reference.Energies(h)[j]),
                   ArrayErrorCode::kNumeric);
      electrons = ArraySizeAdd(electrons, std::size_t(filling));
      if constexpr (shared) {
        for (std::size_t p = 0; p < n; ++p) {
          ArrayRequire(reference.Coefficients(h).At({p, j}) ==
                           reference.Coefficients(0).At({p, j}),
                       ArrayErrorCode::kLayout);
        }
      }
    }
  }
  ArrayRequire(electrons == target.View().electrons, ArrayErrorCode::kLayout);
  constexpr std::size_t stride = paired ? 2 : 1;
  const auto roots = rank / stride, groups = shared ? 1 : channels;
  auto indices = AllocateSolverBuffer<std::size_t>(
      target.GetAllocator(), ArrayMultiply(roots, groups));
  for (std::size_t h = 0; h < groups; ++h) {
    auto order = indices.Span().subspan(h * roots, roots);
    std::size_t count = 0;
    for (std::size_t j = 0; j < rank; ++j) {
      if constexpr (paired) {
        const auto partner = snapshot.KramersPartner(j).first;
        ArrayRequire(reference.Energies(h)[j] == reference.Energies(h)[partner],
                     ArrayErrorCode::kLayout);
        if (j > partner) {
          continue;
        }
      }
      ArrayRequire(count < roots, ArrayErrorCode::kLayout);
      order[count++] = j;
    }
    ArrayRequire(count == roots, ArrayErrorCode::kLayout);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      const auto ea = reference.Energies(h)[a], eb = reference.Energies(h)[b];
      return ea < eb || (ea == eb && a < b);
    });
  }
  return SCFCopyReference<T>(
      target, frame, identity, reference,
      [&](SCFStateView<T> state, SCFReport& report) {
        for (std::size_t h = 0; h < channels; ++h) {
          FillInto(state.Coefficients(h), T{});
          const auto order =
              indices.Span().subspan((shared ? 0 : h) * roots, roots);
          for (std::size_t j = 0; j < rank; ++j) {
            const auto root = order[j / stride];
            const auto partner = [&] {
              if constexpr (paired) {
                return snapshot.KramersPartner(root);
              } else {
                return std::pair{root, 1};
              }
            }();
            const auto column = j % stride ? partner.first : root;
            const auto sign = j % stride ? partner.second : 1;
            state.energies[h * n + j] = reference.Energies(h)[column];
            state.occupations[h * n + j] = reference.Occupations(h)[column];
            for (std::size_t p = 0; p < n; ++p) {
              state.Coefficients(h).At({p, j}) =
                  T(reference.Coefficients(h).At({p, column})) * T(sign);
            }
          }
        }
        report.point_group = {};
      });
}

// Fixed-axis affine operations must form a true subgroup. A translation along
// an unchanged coordinate does not change that operation's origin.
inline void SCFRequireSymmetryRestriction(
    std::span<const std::uint64_t> source,
    std::span<const std::uint64_t> target) {
  ArrayRequire(source.size() == SCFPointGroupStorage::kHeaderWords &&
                   target.size() == source.size() && source[0] == target[0] &&
                   SCFPointGroupStorage::ValidMagic(source[0]) &&
                   source[1] <= static_cast<unsigned>(PointGroup::kD2h) &&
                   target[1] <= static_cast<unsigned>(PointGroup::kD2h),
               ArrayErrorCode::kLayout);
  const bool doubled = source[0] == SCFPointGroupStorage::kDoubleMagic;
  ArrayRequire(!doubled || !(target[8] & 2U) || (source[8] & 2U),
               ArrayErrorCode::kLayout);
  std::array<bool, 8> masks{};
  SCFVisitPointGroup(static_cast<PointGroup>(source[1]),
                     [&]<PointGroup group>() {
                       using G = PointGroupTable<group>;
                       for (std::uint16_t g = 0; g < G::kOrder; ++g) {
                         masks[G::CoordinateMask(g)] = true;
                       }
                     });
  SCFVisitPointGroup(
      static_cast<PointGroup>(target[1]), [&]<PointGroup group>() {
        using G = PointGroupTable<group>;
        for (std::uint16_t g = 0; g < G::kOrder; ++g) {
          const auto mask = G::CoordinateMask(g);
          ArrayRequire(masks[mask], ArrayErrorCode::kLayout);
          for (std::size_t axis = 0; axis < 3; ++axis) {
            if (mask & (1U << axis)) {
              ArrayRequire(std::bit_cast<double>(source[3 + axis]) ==
                               std::bit_cast<double>(target[3 + axis]),
                           ArrayErrorCode::kLayout);
            }
          }
        }
      });
}

// Reuse the molecular action allocated by snapshot validation; no SALC/eigen
// preparation is needed just to verify an already transported state.
template <LapackScalar T>
void SCFValidateTransportedReference(const Mole& molecule,
                                     const BasisDigest& identity,
                                     NDArray<const T, 2> overlap,
                                     NDArray<const T, 2> hcore,
                                     SCFStateView<T> state, SCFReport& report,
                                     std::span<const std::uint64_t> words) {
  const SCFPointGroupStateView snapshot(words, state.frame, identity,
                                        molecule.View().state_hash,
                                        state.channels, report.rank);
  const auto tolerance = std::bit_cast<double>(words[7]);
  report.point_group = {true, snapshot.Group(), snapshot.Convention()};
  snapshot.ValidateOrbitals(
      molecule, [&](std::size_t h) { return state.Coefficients(h).AsConst(); },
      [&](std::size_t h, std::size_t j) {
        return state.occupations[h * state.frame.dimension + j];
      },
      molecule.GetAllocator(), molecule.ResourceOwner()->AvailableBytes(),
      [&](const auto& action, const auto& theta) {
        const auto check = [&](NDArray<const T, 2> matrix) {
          const auto hermitian = CheckSolverHermitian(matrix);
          double error = action.InvarianceError(matrix);
          if constexpr (requires { theta.InvarianceError(matrix); }) {
            error = std::max(error, theta.InvarianceError(matrix));
          }
          ArrayRequire(hermitian.finite &&
                           hermitian.defect <= tolerance * hermitian.scale &&
                           error <= tolerance * hermitian.scale,
                       ArrayErrorCode::kLayout);
          return snapshot.IsDoubleGroup()
                     ? error / std::max(1., hermitian.scale)
                     : error;
        };
        report.point_group.metric_error = check(overlap);
        report.point_group.core_error = check(hcore);
        for (std::size_t h = 0; h < state.channels; ++h) {
          (void)check(state.Density(h).AsConst());
          (void)check(state.Fock(h).AsConst());
        }
      });
  if (snapshot.IsDoubleGroup()) {
    snapshot.ValidateEnergies(state.energies.first(report.rank));
  }
}

template <PointGroup group, bool paired>
SCFResult<std::complex<double>> SCFRestrictDoubleGroupReference(
    const Mole& molecule, AOFrame frame, const BasisDigest& identity,
    const SCFResult<std::complex<double>>& source,
    std::span<const std::uint64_t> definition) {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<group>;
  const auto snapshot = source.PointGroupState();
  const auto rank = source.Report().rank, square = ArrayMultiply(rank, rank);
  const auto count = ArrayMultiply(G::kOrder, rank);
  const auto maps = ArraySizeAdd(count, paired ? rank : 0);
  const auto salc = MonomialSALCWorkspace<G>(rank);
  const auto scratch = std::max(
      salc.scalar,
      paired ? ArraySizeAdd(ArrayMultiply(4, square), ArrayMultiply(3, rank))
             : 0);
  const auto scalars =
      ArraySizeAdd(ArrayMultiply(paired ? 2 : 1, square), scratch);
  auto bytes = ArraySizeAdd(
      ArrayMultiply(scalars, sizeof(C)),
      ArraySizeAdd(
          ArrayMultiply(ArraySizeAdd(maps, rank), sizeof(std::size_t)),
          ArraySizeAdd(maps, ArrayMultiply(rank, sizeof(SymmetryBasisLabel)))));
  ArrayRequire(bytes <= molecule.ResourceOwner()->AvailableBytes(),
               ArrayErrorCode::kWorkspace);
  const auto allocator = molecule.GetAllocator();
  auto indices =
      AllocateSolverBuffer<std::size_t>(allocator, ArraySizeAdd(maps, rank));
  auto phases = AllocateSolverBuffer<std::uint8_t>(allocator, maps);
  auto numeric = AllocateSolverBuffer<C>(allocator, scalars);
  PmrResource resource(allocator);
  std::pmr::vector<SymmetryBasisLabel> labels(&resource);
  labels.resize(rank);
  SCFVisitPointGroup(snapshot.Group(), [&]<PointGroup parent>() {
    using P = DoublePointGroupTable<parent>;
    for (std::uint16_t g = 0; g < G::kOrder; ++g) {
      std::uint16_t embedded = P::kOrder;
      for (std::uint16_t h = 0; h < P::kOrder; ++h) {
        if (P::CoordinateMask(h) == G::CoordinateMask(g) &&
            (h >= P::kBaseOrder) == (g >= G::kBaseOrder)) {
          embedded = h;
        }
      }
      ArrayRequire(embedded < P::kOrder, ArrayErrorCode::kLayout);
      for (std::size_t j = 0; j < rank; ++j) {
        const auto label = snapshot.Label(j);
        const auto d = P::Dimension(label.irrep);
        const auto matrix = P::Representation(label.irrep, embedded);
        bool found = false;
        for (unsigned row = 0; row < d; ++row) {
          const auto value = matrix[row * d + label.row];
          if (value == C{}) {
            continue;
          }
          ArrayRequire(!found, ArrayErrorCode::kLayout);
          const auto dest = j - label.row + row;
          ArrayRequire(
              dest < rank && source.Energies()[j] == source.Energies()[dest] &&
                  source.Occupations()[j] == source.Occupations()[dest] &&
                  snapshot.Active(j) == snapshot.Active(dest),
              ArrayErrorCode::kLayout);
          indices.Span()[g * rank + j] = dest;
          std::uint8_t phase = 0;
          while (phase < 4 && MonomialQuarterTurn(phase, C{1}) != value) {
            ++phase;
          }
          ArrayRequire(phase < 4, ArrayErrorCode::kLayout);
          phases.Span()[g * rank + j] = phase;
          found = true;
        }
        ArrayRequire(found, ArrayErrorCode::kLayout);
      }
    }
  });
  const MonomialGroupAction<G> action(rank, indices.Span().first(count),
                                      phases.Span().first(count));
  const NDArray<C, 2> basis(numeric.Span().first(square), {rank, rank});
  auto work = numeric.Span().subspan((paired ? 2 : 1) * square);
  MonomialSALCInto(action, basis, labels, work.first(salc.scalar),
                   indices.Span().subspan(maps, salc.index));
  auto transform = basis.AsConst();
  if constexpr (paired) {
    for (std::size_t j = 0; j < rank; ++j) {
      const auto [partner, sign] = snapshot.KramersPartner(j);
      ArrayRequire(source.Energies()[j] == source.Energies()[partner],
                   ArrayErrorCode::kLayout);
      indices.Span()[count + j] = partner;
      phases.Span()[count + j] = sign == 1 ? 0 : 2;
    }
    const MonomialAntiunitaryAction theta(indices.Span().subspan(count, rank),
                                          phases.Span().subspan(count, rank),
                                          -1);
    const NDArray<C, 2> paired_basis(numeric.Span().subspan(square, square),
                                     {rank, rank});
    const auto report = SymmetryKramersBasisInto(
        action, theta, basis.AsConst(), labels, paired_basis,
        indices.Span().subspan(maps, rank), work,
        std::bit_cast<double>(definition[7]));
    ArrayRequire(report.status == SolverStatus::kConverged,
                 ArrayErrorCode::kNumeric);
    transform = paired_basis.AsConst();
  }
  return SCFCopyReference<C>(
      molecule, frame, identity, source,
      [&](SCFStateView<C> state, SCFReport& report,
          std::span<std::uint64_t> words, auto overlap, auto hcore) {
        FillInto(state.Coefficients(0), C{});
        std::fill(state.energies.begin(), state.energies.end(),
                  std::numeric_limits<double>::infinity());
        std::fill(state.occupations.begin(), state.occupations.end(), 0.);
        for (std::size_t j = 0; j < rank; ++j) {
          std::size_t root = rank;
          for (std::size_t k = 0; k < rank; ++k) {
            const auto value = transform.At({k, j});
            if (value == C{}) {
              continue;
            }
            if (root == rank) {
              root = k;
            }
            ArrayRequire(
                source.Energies()[k] == source.Energies()[root] &&
                    source.Occupations()[k] == source.Occupations()[root] &&
                    snapshot.Active(k) == snapshot.Active(root),
                ArrayErrorCode::kLayout);
            CopyInto(source.Coefficients().SliceAxis(
                         1, NDArraySlice::Range(k, k + 1)),
                     state.Coefficients(0).SliceAxis(
                         1, NDArraySlice::Range(j, j + 1)),
                     value, C{1});
          }
          ArrayRequire(root < rank, ArrayErrorCode::kLayout);
          state.energies[j] = source.Energies()[root];
          state.occupations[j] = source.Occupations()[root];
          words[SCFPointGroupStorage::kHeaderWords + j] =
              SCFEncodeDoubleGroupLabel(labels[j], snapshot.Active(root));
        }
        words[std::to_underlying(SCFPointGroupWord::kRank)] = rank;
        const auto digest = SCFDoubleGroupOrbitalIdentity(
            frame.dimension, rank,
            [&](std::size_t) { return state.Coefficients(0).AsConst(); },
            [&](std::size_t, std::size_t j) { return state.occupations[j]; },
            words,
            [&](std::size_t j) {
              return words[SCFPointGroupStorage::kHeaderWords + j];
            });
        std::ranges::copy(
            digest, words.begin() + std::to_underlying(
                                        SCFPointGroupWord::kOrbitalIdentity));
        SCFValidateTransportedReference(molecule, identity, overlap, hcore,
                                        state, report, words);
      },
      definition);
}

template <LapackScalar T, LapackScalar U>
  requires std::convertible_to<U, T>
SCFResult<T> SCFRestrictSymmetryReference(const Mole& molecule, AOFrame frame,
                                          const BasisDigest& identity,
                                          const SCFResult<U>& source,
                                          std::span<const std::uint64_t> from,
                                          std::span<const std::uint64_t> to) {
  SCFRequireSymmetryRestriction(from, to);
  ArrayRequire(
      source.Report().converged && frame == source.Frame() &&
          molecule.View().state_hash == source.Molecule().View().state_hash,
      ArrayErrorCode::kLayout);
  const auto snapshot = source.PointGroupState();
  snapshot.RequireDefinition(from);
  snapshot.ValidateOrbitals(
      source.Molecule(), [&](std::size_t h) { return source.Coefficients(h); },
      [&](std::size_t h, std::size_t j) { return source.Occupations(h)[j]; },
      molecule.GetAllocator(), molecule.ResourceOwner()->AvailableBytes());
  if (snapshot.IsDoubleGroup()) {
    if constexpr (std::same_as<T, std::complex<double>> && std::same_as<T, U>) {
      snapshot.ValidateEnergies(source.Energies().first(source.Report().rank));
      std::optional<SCFResult<T>> result;
      SCFVisitPointGroup(
          static_cast<PointGroup>(to[1]), [&]<PointGroup group>() {
            if (to[8] & 2U) {
              result.emplace(SCFRestrictDoubleGroupReference<group, true>(
                  molecule, frame, identity, source, to));
            } else {
              result.emplace(SCFRestrictDoubleGroupReference<group, false>(
                  molecule, frame, identity, source, to));
            }
          });
      return std::move(*result);
    } else {
      ArrayRequire(false, ArrayErrorCode::kLayout);
    }
  }
  return SCFCopyReference<T>(
      molecule, frame, identity, source,
      [&](SCFStateView<T> state, SCFReport& report,
          std::span<std::uint64_t> words, auto overlap, auto hcore) {
        for (std::size_t h = 0; h < state.channels; ++h) {
          CopyInto(source.Coefficients(h), state.Coefficients(h));
          std::ranges::copy(source.Occupations(h),
                            state.occupations.begin() + h * frame.dimension);
          std::ranges::copy(source.Energies(h),
                            state.energies.begin() + h * frame.dimension);
        }
        words[std::to_underlying(SCFPointGroupWord::kRank)] = report.rank;
        SCFVisitPointGroup(snapshot.Group(), [&]<PointGroup parent>() {
          SCFVisitPointGroup(
              static_cast<PointGroup>(to[1]), [&]<PointGroup child>() {
                for (std::size_t h = 0; h < state.channels; ++h) {
                  for (std::size_t j = 0; j < report.rank; ++j) {
                    words[SCFPointGroupStorage::kHeaderWords +
                          h * frame.dimension + j] =
                        RestrictPointGroupIrrep<parent, child>(
                            snapshot.Irreps(h)[j]);
                  }
                }
              });
        });
        const auto digest = SCFPointGroupOrbitalIdentity(
            frame.dimension, state.channels, report.rank,
            [&](std::size_t h) { return state.Coefficients(h).AsConst(); },
            [&](std::size_t h, std::size_t j) {
              return state.occupations[h * frame.dimension + j];
            });
        std::ranges::copy(
            digest, words.begin() + std::to_underlying(
                                        SCFPointGroupWord::kOrbitalIdentity));
        SCFValidateTransportedReference(molecule, identity, overlap, hcore,
                                        state, report, words);
      },
      to);
}

}  // namespace autoqc
#endif  // AUTOQC_SCF_SYMMETRY_STATE_HPP
