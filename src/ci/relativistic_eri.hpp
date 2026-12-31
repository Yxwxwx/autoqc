#ifndef AUTOQC_CI_RELATIVISTIC_ERI_HPP
#define AUTOQC_CI_RELATIVISTIC_ERI_HPP

#include <algorithm>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "mol/mole.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/group_action.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

enum class CIDensityTimeParity : std::uint8_t { kEven, kOdd };

// Chemists' integrals for a certified Kramers frame. Coulomb is time-even on
// each density leg; Gaunt and Breit are time-odd. Keep those components apart.
// Optional charges describe the ordered densities p*K+q, with self-dual
// charges. A real payload requires the certified SI §1.2 spinor gauge.
template <class T = std::complex<double>>
class CIRawKramersERI {
  using Spinor = std::complex<double>;
  static_assert(std::is_same_v<T, Spinor> || std::is_same_v<T, double>);
  static constexpr auto kAbsent = std::numeric_limits<std::size_t>::max();

  struct Address {
    std::size_t slot = 0, orbit = kAbsent;
    bool negative = false;
  };
  struct DensityClass {
    std::size_t key, first;
    std::uint16_t charge;
  };
  struct Rectangle {
    std::size_t first, middle, left, right;
  };

 public:
  CIRawKramersERI(const MonomialAntiunitaryAction& action,
                  CIDensityTimeParity parity,
                  std::span<const std::uint16_t> density_charges,
                  Allocator allocator, std::size_t byte_limit)
      : modes_(action.Dimension()),
        component_(parity == CIDensityTimeParity::kEven
                       ? SpinorMOPairComponent::kCoulomb
                       : SpinorMOPairComponent::kMagnetic),
        budget_(allocator, byte_limit),
        resource_(budget_.GetAllocator()),
        addresses_(&resource_),
        classes_(&resource_),
        densities_(&resource_),
        primary_(&resource_),
        rectangles_(&resource_),
        blocks_(&resource_),
        roots_(&resource_) {
    const auto count = ArrayMultiply(modes_, modes_);
    ArrayRequire(
        action.SquareSign() == -1 &&
            (parity == CIDensityTimeParity::kEven ||
             parity == CIDensityTimeParity::kOdd) &&
            (density_charges.empty() || density_charges.size() == count),
        ArrayErrorCode::kLayout);
    const auto partner = action.Destinations();
    const auto phase = action.Phases();
    for (const auto turn : phase) {
      ArrayRequire(turn == 0 || turn == 2, ArrayErrorCode::kLayout);
    }
    const auto reversed = [&](auto key) {
      return partner[key % modes_] * modes_ + partner[key / modes_];
    };
    const auto negative = [&](auto key) {
      return (phase[key / modes_] != phase[key % modes_]) !=
             (parity == CIDensityTimeParity::kOdd);
    };
    const auto charge = [&](auto key) -> std::uint16_t {
      return density_charges.empty() ? 0 : density_charges[key];
    };
    const auto mate = [&](auto key) {
      const auto swapped = Swap(key);
      return std::min(swapped, reversed(swapped));
    };
    addresses_.resize(count);
    for (auto key = 0UZ; key < count; ++key) {
      const auto dual = reversed(key);
      ArrayRequire(
          charge(key) == charge(dual) && charge(key) == charge(Swap(key)),
          ArrayErrorCode::kLayout);
      if (key <= dual && key <= mate(key) && (key != dual || !negative(key))) {
        classes_.push_back({key, 0, charge(key)});
      }
    }
    // A self-conjugate row cannot distinguish conjugate columns. Put those
    // rows first so their stored prefix contains only self-conjugate columns.
    std::ranges::sort(classes_, {}, [&](const auto& entry) {
      return std::tuple{entry.charge, mate(entry.key) != entry.key, entry.key};
    });
    primary_.reserve(classes_.size());
    auto elements = 0UZ;
    for (auto first = 0UZ; first < classes_.size();) {
      const auto current = classes_[first].charge;
      const auto start = densities_.size();
      auto i = first;
      while (i < classes_.size() && classes_[i].charge == current) {
        auto& entry = classes_[i];
        entry.first = densities_.size();
        const auto add = [&](std::size_t key) {
          const auto slot = densities_.size();
          addresses_[key] = {slot, i, false};
          if (const auto dual = reversed(key); dual != key) {
            addresses_[dual] = {slot, i, negative(dual)};
          }
          densities_.push_back({key / modes_, key % modes_, key});
        };
        add(entry.key);
        primary_.push_back(densities_.back());
        if (const auto second = mate(entry.key); second != entry.key) {
          add(second);
        }
        elements = ArraySizeAdd(elements, densities_.size() - start);
        ++i;
      }
      first = i;
    }
    values_ = GtoAllocate<T>(budget_.GetAllocator(), elements);
    if (!classes_.empty()) {
      roots_.resize(std::size_t(classes_.back().charge) + 1, kAbsent);
    }
    const auto rectangles = ArrayMultiply(2, classes_.size());
    blocks_.reserve(rectangles);
    rectangles_.reserve(rectangles);
    auto offset = 0UZ;
    for (auto first = 0UZ; first < classes_.size();) {
      const auto id = classes_[first].charge;
      const auto end =
          std::ranges::upper_bound(classes_.begin() + first, classes_.end(), id,
                                   {}, &DensityClass::charge);
      const auto last = as<std::size_t>(end - classes_.begin());
      roots_[id] = Build(first, last, offset);
      first = last;
    }
    ArrayRequire(offset == elements, ArrayErrorCode::kLayout);
  }

  ~CIRawKramersERI() = default;
  CIRawKramersERI(const CIRawKramersERI&) = delete;
  CIRawKramersERI& operator=(const CIRawKramersERI&) = delete;

  std::size_t PairRows() const {
    return max_rows_;
  }
  std::size_t PairColumns() const {
    return max_columns_;
  }
  SpinorMODensityPanels Panels() const {
    return {primary_, densities_};
  }
  std::size_t PayloadBytes() const {
    return values_.Bytes();
  }
  std::size_t Bytes() const {
    return budget_.Stats().live_bytes;
  }
  // Sum matching shell shards before reconstructing the antisymmetrized rows.
  std::span<T> Representatives() {
    ArrayRequire(ready_, ArrayErrorCode::kLayout);
    return values_.Span();
  }

  template <class Plan>
  void Transform(SpinorMOIntegralWorkspace<Plan, T>& workspace,
                 const AOFrame& frame, NDArray<const Spinor, 2> coefficients) {
    ArrayRequire(!ready_, ArrayErrorCode::kLayout);
    workspace.PairBlocksInto(frame, coefficients, blocks_);
    ready_ = true;
  }

  template <class Plan>
  double TransformFrozenCore(SpinorMOIntegralWorkspace<Plan, T>& workspace,
                             const DensityView<Spinor>& core,
                             NDArray<const Spinor, 2> hcore,
                             NDArray<const Spinor, 2> coefficients,
                             NDArray<Spinor, 2> hactive, double nuclear,
                             CIRawKramersERI* magnetic = nullptr,
                             JKTaskRange tasks = {0, kMaxAllocation}) {
    ArrayRequire(
        !ready_ && component_ == SpinorMOPairComponent::kCoulomb &&
            (!magnetic ||
             (!magnetic->ready_ && magnetic->modes_ == modes_ &&
              magnetic->component_ == SpinorMOPairComponent::kMagnetic)),
        ArrayErrorCode::kLayout);
    const auto transform = [&](std::span<const SpinorMOPairBlockOf<T>> blocks) {
      if constexpr (std::same_as<T, double>) {
        workspace.TryPrepareRealPairCompensation(ArraySizeAdd(
            values_.Size(), magnetic ? magnetic->values_.Size() : 0));
      }
      workspace.TryCacheDensityPanels();
      return workspace
          .FrozenCoreAndPairBlocksInto(core, hcore, coefficients, hactive,
                                       blocks, nuclear, tasks)
          .first;
    };
    if (!magnetic) {
      const auto energy = transform(blocks_);
      ready_ = true;
      return energy;
    }
    std::pmr::vector<SpinorMOPairBlockOf<T>> both(&resource_);
    both.reserve(ArraySizeAdd(blocks_.size(), magnetic->blocks_.size()));
    both.insert(both.end(), blocks_.begin(), blocks_.end());
    both.insert(both.end(), magnetic->blocks_.begin(), magnetic->blocks_.end());
    const auto energy = transform(both);
    ready_ = magnetic->ready_ = true;
    return energy;
  }

  T At(std::size_t p, std::size_t q, std::size_t r, std::size_t s) const {
    ArrayRequire(ready_ && std::max({p, q, r, s}) < modes_,
                 ArrayErrorCode::kBounds);
    auto a = addresses_[p * modes_ + q], b = addresses_[r * modes_ + s];
    if (a.orbit == kAbsent || b.orbit == kAbsent ||
        classes_[a.orbit].charge != classes_[b.orbit].charge) {
      return {};
    }
    if (a.orbit < b.orbit) {
      std::swap(a, b);
    }
    bool negative = a.negative != b.negative;
    const bool conjugate = a.slot != classes_[a.orbit].first;
    if (conjugate) {
      a = addresses_[Swap(densities_[a.slot].address)];
      b = addresses_[Swap(densities_[b.slot].address)];
      negative ^= a.negative != b.negative;
    }
    auto node = roots_[classes_[a.orbit].charge];
    for (;;) {
      const auto [first, middle, left, right] = rectangles_[node];
      if (left == kAbsent || (a.orbit >= middle && b.orbit < middle)) {
        const auto value = blocks_[node].values.AsConst().At(
            {a.orbit - middle, b.slot - classes_[first].first});
        if constexpr (std::is_same_v<T, Spinor>) {
          const auto oriented = conjugate ? std::conj(value) : value;
          return negative ? -oriented : oriented;
        } else {
          return negative ? -value : value;
        }
      }
      node = a.orbit < middle ? left : right;
    }
  }

  T Antisymmetrized(std::size_t p, std::size_t q, std::size_t r,
                    std::size_t s) const {
    return At(p, r, q, s) - At(p, s, q, r);
  }

 private:
  std::size_t Swap(std::size_t key) const {
    return (key % modes_) * modes_ + key / modes_;
  }
  std::size_t FirstDensity(std::size_t begin) const {
    return begin == classes_.size() ? densities_.size() : classes_[begin].first;
  }

  // Split an exact staircase into dense rectangles. A leaf has one
  // representative row and the one or two densities of its class.
  std::size_t Build(std::size_t first, std::size_t last, std::size_t& offset) {
    const auto node = blocks_.size();
    const bool leaf = last - first == 1;
    const auto middle = leaf ? first : first + (last - first) / 2;
    const auto row =
        std::span<const SpinorMOPair>(primary_).subspan(middle, last - middle);
    const auto column =
        std::span<const SpinorMOPair>(densities_)
            .subspan(FirstDensity(first),
                     FirstDensity(leaf ? last : middle) - FirstDensity(first));
    const auto elements = ArrayMultiply(row.size(), column.size());
    blocks_.push_back({row,
                       column,
                       {values_.Span().subspan(offset, elements),
                        {row.size(), column.size()}},
                       component_,
                       middle,
                       FirstDensity(first)});
    rectangles_.push_back({first, middle, kAbsent, kAbsent});
    offset += elements;
    max_rows_ = std::max(max_rows_, row.size());
    max_columns_ = std::max(max_columns_, column.size());
    if (!leaf) {
      const auto left = Build(first, middle, offset);
      const auto right = Build(middle, last, offset);
      rectangles_[node].left = left;
      rectangles_[node].right = right;
    }
    return node;
  }

  std::size_t modes_, max_rows_ = 0, max_columns_ = 0;
  SpinorMOPairComponent component_;
  bool ready_ = false;
  BudgetAllocator<true> budget_;
  PmrResource resource_;
  std::pmr::vector<Address> addresses_;
  std::pmr::vector<DensityClass> classes_;
  std::pmr::vector<SpinorMOPair> densities_, primary_;
  std::pmr::vector<Rectangle> rectangles_;
  std::pmr::vector<SpinorMOPairBlockOf<T>> blocks_;
  std::pmr::vector<std::size_t> roots_;
  Buffer<T> values_;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_RELATIVISTIC_ERI_HPP
