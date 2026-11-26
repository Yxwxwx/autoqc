#ifndef AUTOQC_CC_COUPLING_HPP
#define AUTOQC_CC_COUPLING_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <utility>

#include "utils/allocator.hpp"
#include "wick/contraction.hpp"

namespace autoqc {

// Frozen host algebra: orbital codes are 2*spatial_tuple_position + beta.
// B expands raw E/k! coordinates; P is its biorthogonal dual, not B's VJP.
template <std::size_t rank>
struct PSACouplingTerm {
  std::size_t column;
  std::array<std::size_t, 2 * rank> orbitals;
  double primal, dual;
};
template <std::size_t rank>
struct PSACouplingPattern {
  std::array<std::size_t, 2 * rank> labels;
  std::size_t open_holes, open_particles, columns, first, count;
};

// Borrows static generated constants, owns only budgeted sparse numeric maps.
// General vectors use WickExcitationLayout colex representatives. No full
// tensor, determinant space, runtime CAR or metric inversion is constructed.
template <class Provider>
class PSAExcitationLayout {
 public:
  enum class Storage : std::uint8_t { kResident, kProcedural };
  static constexpr std::size_t kRank = Provider::kRank;
  static_assert(kRank > 0 && kRank <= kMaxAllocation / 2);
  PSAExcitationLayout(Allocator allocator, std::size_t doubly_occupied,
                      std::size_t open, std::size_t virtuals,
                      std::size_t budget, Storage storage = Storage::kResident)
      : resources_(allocator, budget),
        d_(doubly_occupied),
        o_(open),
        v_(virtuals),
        general_(ArraySizeAdd(ArrayMultiply(2, d_), o_),
                 ArraySizeAdd(o_, ArrayMultiply(2, v_))),
        storage_(storage) {
    if (storage_ == Storage::kProcedural) {
      elements_ = Count(d_, o_, v_);
      return;
    }
    std::size_t count = 0;
    Each([&](const auto&, const auto& pattern) {
      elements_ = ArraySizeAdd(elements_, pattern.columns);
      count = ArraySizeAdd(count, pattern.count);
      if (ArrayMultiply(count, sizeof(Entry)) > budget) {
        throw std::bad_alloc();
      }
    });
    auto entries = Buffer<Entry>::Create(resources_.GetAllocator(), count);
    if (!entries) {
      throw std::bad_alloc();
    }
    entries_ = std::move(entries).Value();
    std::size_t at = 0;
    GenerateCouplings(
        [&](const Entry& entry) { entries_.Span()[at++] = entry; });
  }
  PSAExcitationLayout(const PSAExcitationLayout&) = delete;
  PSAExcitationLayout& operator=(const PSAExcitationLayout&) = delete;
  PSAExcitationLayout(PSAExcitationLayout&&) = delete;
  PSAExcitationLayout& operator=(PSAExcitationLayout&&) = delete;
  ~PSAExcitationLayout() = default;
  std::size_t Elements() const {
    return elements_;
  }
  bool IsProcedural() const {
    return storage_ == Storage::kProcedural;
  }
  static std::size_t Count(std::size_t d, std::size_t o, std::size_t v) {
    if (kRank > std::min(ArraySizeAdd(ArrayMultiply(2, d), o),
                         ArraySizeAdd(o, ArrayMultiply(2, v)))) {
      return 0;
    }
    std::size_t count = 0;
    for (const auto& pattern : Provider::kPatterns) {
      if (!pattern.columns) {
        continue;
      }
      const auto holes = kRank - pattern.open_holes;
      const auto particles = kRank + pattern.open_particles;
      // Labels count distinct spatial indices within each ordered domain.
      const auto choices = [&](std::size_t n, std::size_t first,
                               std::size_t last) {
        return WickCombinationCount(
            n, first == last ? 0 : 1 + pattern.labels[last - 1]);
      };
      count = ArraySizeAdd(
          count,
          ArrayProduct(std::array{
              pattern.columns, choices(d, 0, holes), choices(o, holes, kRank),
              choices(o, kRank, particles), choices(v, particles, 2 * kRank)}));
    }
    return count;
  }
  std::size_t GeneralElements() const {
    return general_.Elements();
  }
  std::array<std::size_t, 3> Domains() const {
    return {d_, o_, v_};
  }
  std::array<std::size_t, 2> GeneralShape() const {
    return general_.PackedShape();
  }
  // All general rows coupled to a compact column have the same spatial tuple.
  std::array<std::size_t, 2 * kRank> SpatialTuple(std::size_t row) const {
    auto at = general_.Coordinates(row);
    for (std::size_t i = 0; i < kRank; ++i) {
      if (at[i] >= d_ + o_) {
        at[i] -= d_ + o_;
      }
      auto& particle = at[kRank + i];
      particle = particle < v_ ? particle + o_ : particle - v_;
    }
    std::sort(at.begin(), at.begin() + kRank);
    std::sort(at.begin() + kRank, at.end());
    return at;
  }
  template <class F>
  void ForEachCoupling(F&& visit) const {
    const auto emit = [&](const Entry& entry) {
      const auto& [column, row, primal, dual] = entry;
      visit(column, row, primal, dual);
    };
    if (storage_ == Storage::kProcedural) {
      GenerateCouplings(emit);
    } else {
      for (const auto& entry : entries_.Span()) {
        emit(entry);
      }
    }
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), resources_.Stats().live_bytes);
  }
  std::size_t Allocations() const {
    return resources_.Stats().allocations;
  }

  // Composing executors preflight all buffers before any external write.
  void CheckExternalBacking(std::span<const std::byte> bytes) const {
    for (const auto region :
         {std::pair<const void*, std::size_t>{this, sizeof(*this)},
          {entries_.Span().data(), entries_.Span().size_bytes()},
          {Provider::kTerms.data(), sizeof(Provider::kTerms)},
          {Provider::kPatterns.data(), sizeof(Provider::kPatterns)}}) {
      ArrayRequire(!ArrayRangesOverlap(bytes.data(), bytes.size_bytes(),
                                       region.first, region.second),
                   ArrayErrorCode::kAliasing);
    }
  }
  // Preparation-only canonical spatial tuples; never used by hot products.
  template <class F>
  void ForEachCoordinate(F&& visit) const {
    std::size_t offset = 0;
    Each([&](const auto& spatial, const auto& pattern) {
      for (std::size_t c = 0; c < pattern.columns; ++c) {
        visit(offset + c, spatial, c);
      }
      offset += pattern.columns;
    });
  }

  template <class T>
  void ExpandInto(std::span<const T> input, std::span<T> output) const {
    Apply<T, true, false>(input, output);
  }
  template <class T>
  void ProjectInto(std::span<const T> input, std::span<T> output) const {
    Apply<T, false, false>(input, output);
  }
  // True real-inner-product storage adjoints: add-to, preserving the seed.
  template <class T>
  void ExpandVjpInto(std::span<const T> seed, std::span<T> adjoint) const {
    Apply<T, true, true>(seed, adjoint);
  }
  template <class T>
  void ProjectVjpInto(std::span<const T> seed, std::span<T> adjoint) const {
    Apply<T, false, true>(seed, adjoint);
  }

 private:
  struct Entry {
    std::size_t column, row;
    double primal, dual;
  };
  template <class F>
  void GenerateCouplings(const F& emit) const {
    std::size_t offset = 0;
    Each([&](const auto& spatial, const auto& pattern) {
      ArrayRequire(pattern.first <= Provider::kTerms.size() &&
                       pattern.count <= Provider::kTerms.size() - pattern.first,
                   ArrayErrorCode::kLayout);
      for (const auto& term :
           std::span(Provider::kTerms).subspan(pattern.first, pattern.count)) {
        ArrayRequire(term.column < pattern.columns &&
                         std::isfinite(term.primal) && std::isfinite(term.dual),
                     ArrayErrorCode::kLayout);
        std::array<std::size_t, 2 * kRank> indices{};
        for (std::size_t a = 0; a < indices.size(); ++a) {
          const auto code = term.orbitals[a];
          ArrayRequire(code < 2 * kRank, ArrayErrorCode::kLayout);
          const auto p = spatial[(a < kRank ? 0 : kRank) + code / 2];
          const bool beta = code % 2;
          if (a < kRank) {
            ArrayRequire(!beta || p < d_, ArrayErrorCode::kLayout);
            indices[a] = beta ? d_ + o_ + p : p;
          } else {
            ArrayRequire(beta || p >= o_, ArrayErrorCode::kLayout);
            indices[a] = beta ? v_ + p : p - o_;
          }
        }
        const auto [row, sign] = general_.Map(indices);
        ArrayRequire(sign != 0, ArrayErrorCode::kLayout);
        emit(Entry{offset + term.column, row, sign * term.primal,
                   sign * term.dual});
      }
      offset += pattern.columns;
    });
    ArrayRequire(offset == elements_, ArrayErrorCode::kLayout);
  }
  template <class F>
  void Each(F&& visit) const {
    if (!general_.Elements()) {
      return;
    }
    std::array<std::size_t, 2 * kRank> spatial{}, labels{};
    const auto enumerate = [&](auto&& self, std::size_t at,
                               std::size_t open_count) -> void {
      if (at == spatial.size()) {
        std::size_t oh = 0, op = 0;
        for (std::size_t a = 0; a < kRank; ++a) {
          oh += spatial[a] >= d_;
          op += spatial[kRank + a] < o_;
        }
        const auto found =
            std::ranges::find_if(Provider::kPatterns, [&](const auto& pattern) {
              return pattern.open_holes == oh && pattern.open_particles == op &&
                     pattern.labels == labels;
            });
        ArrayRequire(found != Provider::kPatterns.end(),
                     ArrayErrorCode::kLayout);
        visit(spatial, *found);
        return;
      }
      const bool particle = at >= kRank;
      const auto local = at % kRank;
      const auto end = particle ? ArraySizeAdd(o_, v_) : ArraySizeAdd(d_, o_);
      const auto start = local ? spatial[at - 1] : 0;
      for (auto p = start; p < end; ++p) {
        const bool is_open = particle ? p < o_ : p >= d_;
        if (open_count + is_open > kRank) {
          continue;
        }
        if (local && p == spatial[at - 1] &&
            (is_open || (local > 1 && p == spatial[at - 2]))) {
          continue;
        }
        spatial[at] = p;
        const bool new_domain =
            local && (particle ? (p < o_) != (spatial[at - 1] < o_)
                               : (p < d_) != (spatial[at - 1] < d_));
        labels[at] =
            !local || new_domain ? 0 : labels[at - 1] + (p != spatial[at - 1]);
        self(self, at + 1, open_count + is_open);
      }
    };
    enumerate(enumerate, 0, 0);
  }
  template <class T, bool primal, bool transpose>
  void Apply(std::span<const T> input, std::span<T> output) const {
    ArrayRequire(storage_ == Storage::kResident, ArrayErrorCode::kLayout);
    constexpr bool expanding = primal != transpose;
    ArrayRequire(
        input.size() == (expanding ? Elements() : GeneralElements()) &&
            output.size() == (expanding ? GeneralElements() : Elements()),
        ArrayErrorCode::kShape);
    (void)ArrayMultiply(input.size(), sizeof(T));
    (void)ArrayMultiply(output.size(), sizeof(T));
    const auto check = [&](const void* data, std::size_t bytes) {
      ArrayRequire(
          !ArrayRangesOverlap(output.data(), output.size_bytes(), data, bytes),
          ArrayErrorCode::kAliasing);
    };
    check(input.data(), input.size_bytes());
    check(this, sizeof(*this));
    check(entries_.Span().data(), entries_.Span().size_bytes());
    check(Provider::kTerms.data(), sizeof(Provider::kTerms));
    check(Provider::kPatterns.data(), sizeof(Provider::kPatterns));
    if constexpr (!transpose) {
      std::fill(output.begin(), output.end(), T{});
    }
    for (const auto& entry : entries_.Span()) {
      const auto from = expanding ? entry.column : entry.row;
      const auto to = expanding ? entry.row : entry.column;
      output[to] += (primal ? entry.primal : entry.dual) * input[from];
    }
  }
  BudgetAllocator<> resources_;
  std::size_t d_, o_, v_, elements_ = 0;
  WickExcitationLayout<kRank> general_;
  const Storage storage_;
  Buffer<Entry> entries_;
};

}  // namespace autoqc

#endif  // AUTOQC_CC_COUPLING_HPP
