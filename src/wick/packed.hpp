#ifndef AUTOQC_WICK_PACKED_HPP
#define AUTOQC_WICK_PACKED_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <new>
#include <span>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "utils/cast.hpp"
#include "utils/symmetry.hpp"
#include "wick/contraction.hpp"

namespace autoqc {
template <ModuleMemoryElement T, class Data>
class WickContractionWorkspace;

enum class WickPackingKind : std::uint8_t {
  kDense,
  kAntisymmetricGroups,
  kJointPairs,
  kSplitPairs
};

inline constexpr std::size_t WickFastBinomial(std::size_t n,
                                              std::size_t k) noexcept {
  if (k == 0) {
    return 1;
  }
  if (n < k) {
    return 0;
  }
  if (k == 1) {
    return n;
  }
  if (k == 2) {
    return (n * (n - 1)) / 2;
  }
  if (k == 3 && n <= 2000000) {
    return (n * (n - 1) * (n - 2)) / 6;
  }
  if (k == 4 && n <= 10000) {
    return (n * (n - 1) * (n - 2) * (n - 3)) / 24;
  }
  return WickCombinationCount(n, k);
}

inline constexpr std::size_t WickMultisetCombinationCount(std::size_t n,
                                                          std::size_t k) {
  if (k == 0) {
    return 1;
  }
  if (n == 0) {
    return 0;
  }
  return WickCombinationCount(ArraySizeAdd(n, k - 1), k);
}

// Borrowed numerical storage with owned, small descriptor metadata. Packed
// groups contain raw colex representatives, never factorial-weighted values.
template <ModuleMemoryElement T, std::size_t rank>
class WickContractionInput {
 public:
  static WickContractionInput Dense(NDArray<const T> input,
                                    std::span<const IndexSpace> domains) {
    ArrayRequire(input.Rank() == domains.size(), ArrayErrorCode::kShape);
    WickContractionInput result;
    result.Initialize(input, domains);
    std::copy(input.shape().begin(), input.shape().end(),
              result.shape_.begin());
    return result;
  }
  // Explicit mathematical promise for an affine payload; no projection or
  // numerical scan. Storage layout and antisymmetry remain separate contracts.
  static WickContractionInput TrustedDense(
      NDArray<const T> input, std::span<const IndexSpace> domains,
      std::span<const std::size_t> groups) {
    auto result = Dense(input, domains);
    std::size_t begin = 0;
    for (std::size_t group = 0; group < groups.size(); ++group) {
      const auto width = groups[group];
      ArrayRequire(width > 0 && width <= domains.size() - begin,
                   ArrayErrorCode::kShape);
      for (std::size_t axis = 0; axis < width; ++axis) {
        ArrayRequire(domains[begin] == domains[begin + axis],
                     ArrayErrorCode::kShape);
      }
      result.groups_[group] = width;
      begin += width;
    }
    ArrayRequire(begin == domains.size(), ArrayErrorCode::kShape);
    result.group_count_ = groups.size();
    return result;
  }
  // Consecutive groups partition the logical axes. A group of length one is
  // uncompressed; longer groups are independently fully antisymmetric.
  static WickContractionInput Packed(NDArray<const T> payload,
                                     std::span<const IndexSpace> domains,
                                     std::span<const std::size_t> groups) {
    WickContractionInput result;
    result.Initialize(payload, domains);
    ArrayRequire(payload.Rank() == groups.size(), ArrayErrorCode::kShape);
    std::size_t axis = 0;
    for (std::size_t g = 0; g < groups.size(); ++g) {
      const auto width = groups[g];
      ArrayRequire(width > 0 && width <= domains.size() - axis,
                   ArrayErrorCode::kShape);
      for (std::size_t at = 0; at < width; ++at) {
        ArrayRequire(domains[axis] == domains[axis + at],
                     ArrayErrorCode::kShape);
        result.shape_[axis + at] = domains[axis].extent;
      }
      ArrayRequire(payload.shape()[g] ==
                       WickCombinationCount(domains[axis].extent, width),
                   ArrayErrorCode::kShape);
      result.groups_[g] = width;
      axis += width;
    }
    ArrayRequire(axis == domains.size(), ArrayErrorCode::kShape);
    (void)ArrayProduct(result.shape());
    result.group_count_ = groups.size();
    result.packed_ = groups.size() != domains.size();
    result.packing_kind_ = result.packed_
                               ? WickPackingKind::kAntisymmetricGroups
                               : WickPackingKind::kDense;
    return result;
  }
  // Exact joint-permutation symmetric pair packing for a rank-(2k) tensor
  // with axes [p_0..p_{k-1}, q_0..q_{k-1}] invariant under simultaneous S_k
  // permutations of pairs (p_m, q_m). Stores raw nondecreasing multiset
  // representatives 0 <= c_0 <= ... <= c_{k-1} < n_p * n_q in shifted colex
  // order. Setting transpose_pairs swaps (p_m, q_m) -> (q_m, p_m) zero-copy.
  static WickContractionInput JointPairs(NDArray<const T> payload,
                                         std::span<const IndexSpace> domains,
                                         std::size_t pair_count,
                                         bool transpose_pairs = false) {
    WickContractionInput result;
    ArrayRequire(pair_count > 0 && domains.size() == 2 * pair_count &&
                     payload.Rank() == 1,
                 ArrayErrorCode::kShape);
    result.Initialize(payload, domains);
    const auto dp = domains[0], dq = domains[pair_count];
    for (std::size_t m = 0; m < pair_count; ++m) {
      ArrayRequire(domains[m] == dp && domains[pair_count + m] == dq,
                   ArrayErrorCode::kShape);
      result.shape_[m] = dp.extent;
      result.shape_[pair_count + m] = dq.extent;
    }
    if (transpose_pairs) {
      ArrayRequire(dp == dq, ArrayErrorCode::kShape);
    }
    const auto n_pairs = ArrayMultiply(dp.extent, dq.extent);
    ArrayRequire(
        payload.shape()[0] == WickMultisetCombinationCount(n_pairs, pair_count),
        ArrayErrorCode::kShape);
    (void)ArrayProduct(result.shape());
    result.packed_ = true;
    result.packing_kind_ = WickPackingKind::kJointPairs;
    result.pair_left_ = pair_count;
    result.pair_right_ = 0;
    result.transpose_pairs_ = transpose_pairs;
    return result;
  }
  // Partial joint-permutation pair packing for a rank-(2k) tensor split into
  // left_pairs and right_pairs independently symmetric pair subsets. Payload is
  // 2D [H(n_p*n_q, left_pairs), H(n_p*n_q, right_pairs)].
  static WickContractionInput SplitPairs(NDArray<const T> payload,
                                         std::span<const IndexSpace> domains,
                                         std::size_t left_pairs,
                                         std::size_t right_pairs,
                                         bool transpose_pairs = false) {
    WickContractionInput result;
    const auto k = ArraySizeAdd(left_pairs, right_pairs);
    ArrayRequire(left_pairs > 0 && right_pairs > 0 && domains.size() == 2 * k &&
                     payload.Rank() == 2,
                 ArrayErrorCode::kShape);
    result.Initialize(payload, domains);
    const auto dp = domains[0], dq = domains[k];
    for (std::size_t m = 0; m < k; ++m) {
      ArrayRequire(domains[m] == dp && domains[k + m] == dq,
                   ArrayErrorCode::kShape);
      result.shape_[m] = dp.extent;
      result.shape_[k + m] = dq.extent;
    }
    if (transpose_pairs) {
      ArrayRequire(dp == dq, ArrayErrorCode::kShape);
    }
    const auto n_pairs = ArrayMultiply(dp.extent, dq.extent);
    ArrayRequire(payload.shape()[0] ==
                         WickMultisetCombinationCount(n_pairs, left_pairs) &&
                     payload.shape()[1] ==
                         WickMultisetCombinationCount(n_pairs, right_pairs),
                 ArrayErrorCode::kShape);
    (void)ArrayProduct(result.shape());
    result.packed_ = true;
    result.packing_kind_ = WickPackingKind::kSplitPairs;
    result.pair_left_ = left_pairs;
    result.pair_right_ = right_pairs;
    result.transpose_pairs_ = transpose_pairs;
    return result;
  }
  WickPackingKind PackingKind() const noexcept {
    return packing_kind_;
  }
  std::size_t PairLeftCount() const noexcept {
    return pair_left_;
  }
  std::size_t PairRightCount() const noexcept {
    return pair_right_;
  }
  bool IsTransposedPairs() const noexcept {
    return transpose_pairs_;
  }
  std::size_t Rank() const {
    return arity_;
  }
  bool IsPacked() const {
    return packed_;
  }
  auto shape() const {
    return std::span(shape_).first(arity_);
  }
  auto Domains() const {
    return std::span(domains_).first(arity_);
  }
  auto Groups() const {
    return std::span(groups_).first(group_count_);
  }
  auto Storage() const {
    return storage_;
  }
  NDArray<const T> Payload() const {
    return {storage_, std::span(payload_shape_).first(payload_rank_),
            std::span(strides_).first(payload_rank_), origin_, conjugated_};
  }
  NDArray<const T> DenseView() const {
    ArrayRequire(!packed_, ArrayErrorCode::kLayout);
    return Payload();
  }
  T Read(std::span<const std::size_t> coordinates) const {
    ArrayRequire(coordinates.size() == arity_, ArrayErrorCode::kShape);
    for (std::size_t axis = 0; axis < arity_; ++axis) {
      ArrayRequire(coordinates[axis] < shape_[axis], ArrayErrorCode::kBounds);
    }
    return ReadCoordinates(coordinates);
  }
  bool SameBinding(const WickContractionInput& other) const {
    return storage_.data() == other.storage_.data() &&
           storage_.size() == other.storage_.size() && shape_ == other.shape_ &&
           payload_shape_ == other.payload_shape_ && groups_ == other.groups_ &&
           strides_ == other.strides_ && domains_ == other.domains_ &&
           arity_ == other.arity_ && payload_rank_ == other.payload_rank_ &&
           origin_ == other.origin_ && packed_ == other.packed_ &&
           conjugated_ == other.conjugated_ &&
           packing_kind_ == other.packing_kind_ &&
           pair_left_ == other.pair_left_ && pair_right_ == other.pair_right_ &&
           transpose_pairs_ == other.transpose_pairs_;
  }
  bool SameLayout(const WickContractionInput& other) const {
    return storage_.size() == other.storage_.size() && shape_ == other.shape_ &&
           payload_shape_ == other.payload_shape_ && groups_ == other.groups_ &&
           strides_ == other.strides_ && domains_ == other.domains_ &&
           arity_ == other.arity_ && payload_rank_ == other.payload_rank_ &&
           packed_ == other.packed_ && conjugated_ == other.conjugated_ &&
           packing_kind_ == other.packing_kind_ &&
           pair_left_ == other.pair_left_ && pair_right_ == other.pair_right_ &&
           transpose_pairs_ == other.transpose_pairs_;
  }
  void RebindStorage(const WickContractionInput& other) {
    ArrayRequire(SameLayout(other), ArrayErrorCode::kLayout);
    storage_ = other.storage_;
    origin_ = other.origin_;
  }

 private:
  template <ModuleMemoryElement U, std::size_t r>
  friend class WickContractionPanels;
  template <ModuleMemoryElement U, class Data>
  friend class WickContractionWorkspace;
  static std::size_t MultisetColexAddress(std::span<std::size_t> values) {
    if (values.size() == 4) {
      auto a = values[0], b = values[1], c = values[2], d = values[3];
      if (a > b)
        std::swap(a, b);
      if (c > d)
        std::swap(c, d);
      if (a > c)
        std::swap(a, c);
      if (b > d)
        std::swap(b, d);
      if (b > c)
        std::swap(b, c);
      return a + WickFastBinomial(b + 1, 2) + WickFastBinomial(c + 2, 3) +
             WickFastBinomial(d + 3, 4);
    }
    if (values.size() == 2) {
      auto a = values[0], b = values[1];
      if (a > b)
        std::swap(a, b);
      return a + WickFastBinomial(b + 1, 2);
    }
    for (std::size_t i = 1; i < values.size(); ++i) {
      const auto v = values[i];
      auto j = i;
      while (j > 0 && values[j - 1] > v) {
        values[j] = values[j - 1];
        --j;
      }
      values[j] = v;
    }
    std::size_t code = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
      code += WickFastBinomial(values[i] + i, i + 1);
    }
    return code;
  }
  T ReadCoordinates(std::span<const std::size_t> coordinates) const {
    std::ptrdiff_t offset = 0;
    if (!packed_) {
      for (std::size_t axis = 0; axis < arity_; ++axis) {
        offset += as<std::ptrdiff_t>(coordinates[axis]) * strides_[axis];
      }
      return ReadPayload(offset);
    }
    if (packing_kind_ == WickPackingKind::kJointPairs) {
      const auto k = pair_left_;
      const auto n_q = shape_[k];
      std::array<std::size_t, rank> pairs{};
      if (!transpose_pairs_) {
        for (std::size_t m = 0; m < k; ++m) {
          pairs[m] = coordinates[m] * n_q + coordinates[k + m];
        }
      } else {
        for (std::size_t m = 0; m < k; ++m) {
          pairs[m] = coordinates[k + m] * n_q + coordinates[m];
        }
      }
      const auto code = MultisetColexAddress(std::span(pairs).first(k));
      return ReadPayload(as<std::ptrdiff_t>(code) * strides_[0]);
    }
    if (packing_kind_ == WickPackingKind::kSplitPairs) {
      const auto kl = pair_left_;
      const auto kr = pair_right_;
      const auto k = kl + kr;
      const auto n_q = shape_[k];
      std::array<std::size_t, rank> left{}, right{};
      if (!transpose_pairs_) {
        for (std::size_t m = 0; m < kl; ++m) {
          left[m] = coordinates[m] * n_q + coordinates[k + m];
        }
        for (std::size_t m = 0; m < kr; ++m) {
          right[m] = coordinates[kl + m] * n_q + coordinates[k + kl + m];
        }
      } else {
        for (std::size_t m = 0; m < kl; ++m) {
          left[m] = coordinates[k + m] * n_q + coordinates[m];
        }
        for (std::size_t m = 0; m < kr; ++m) {
          right[m] = coordinates[k + kl + m] * n_q + coordinates[kl + m];
        }
      }
      const auto cl = MultisetColexAddress(std::span(left).first(kl));
      const auto cr = MultisetColexAddress(std::span(right).first(kr));
      return ReadPayload(as<std::ptrdiff_t>(cl) * strides_[0] +
                         as<std::ptrdiff_t>(cr) * strides_[1]);
    }
    int sign = 1;
    std::size_t begin = 0;
    for (std::size_t group = 0; group < payload_rank_; ++group) {
      const auto width = groups_[group];
      std::size_t code = coordinates[begin];
      if (width > 1) {
        if (maps_[group]) {
          std::size_t tuple = 0;
          for (std::size_t axis = 0; axis < width; ++axis) {
            tuple = tuple * shape_[begin] + coordinates[begin + axis];
          }
          const auto entry = maps_[group][tuple];
          if (entry == 0) {
            return T{};
          }
          if (entry < 0) {
            sign = -sign;
          }
          code = ArrayMagnitude(entry) - 1;
        } else {
          std::array<std::size_t, rank> sorted{};
          std::ranges::copy(coordinates.subspan(begin, width), sorted.begin());
          const auto [index, parity] =
              GroupAddress(std::span(sorted).first(width));
          if (!parity) {
            return T{};
          }
          sign *= parity;
          code = index;
        }
      }
      offset += as<std::ptrdiff_t>(code) * strides_[group];
      begin += width;
    }
    const auto value = ReadPayload(offset);
    return sign < 0 ? -value : value;
  }
  static std::pair<std::size_t, int> GroupAddress(
      std::span<std::size_t> indices) {
    int sign = 1;
    for (std::size_t axis = 1; axis < indices.size(); ++axis) {
      for (auto at = axis; at && indices[at] < indices[at - 1]; --at) {
        std::swap(indices[at], indices[at - 1]);
        sign = -sign;
      }
    }
    std::size_t code = 0;
    for (std::size_t axis = 0; axis < indices.size(); ++axis) {
      if (axis && indices[axis] == indices[axis - 1]) {
        return {0, 0};
      }
      code = ArraySizeAdd(code, WickCombinationCount(indices[axis], axis + 1));
    }
    return {code, sign};
  }
  struct GroupMap {
    GroupMap(std::size_t n, std::size_t k, std::pmr::memory_resource* resource)
        : extent(n), width(k), addresses(resource) {}
    GroupMap(const GroupMap&) = delete;
    GroupMap& operator=(const GroupMap&) = delete;
    ~GroupMap() = default;
    GroupMap(GroupMap&&) noexcept = default;
    std::size_t extent, width;
    std::pmr::vector<std::ptrdiff_t> addresses;
  };
  // Tables encode only integer coordinates/signs, not numeric values or
  // permission to exchange different scientific spaces. Total bytes are capped.
  void PrepareMaps(std::pmr::vector<GroupMap>& cache,
                   std::pmr::memory_resource* resource, std::size_t& left) {
    if (!packed_ || packing_kind_ != WickPackingKind::kAntisymmetricGroups) {
      return;
    }
    std::size_t begin = 0;
    for (std::size_t group = 0; group < payload_rank_; ++group) {
      const auto width = groups_[group], extent = shape_[begin];
      begin += width;
      if (width == 1 || extent == 0) {
        continue;
      }
      const auto existing =
          std::find_if(cache.begin(), cache.end(), [&](const auto& map) {
            return map.width == width && map.extent == extent;
          });
      if (existing != cache.end()) {
        maps_[group] = existing->addresses.data();
        continue;
      }
      std::size_t count = 1;
      for (std::size_t axis = 0; axis < width; ++axis) {
        if (count > left / sizeof(std::ptrdiff_t) / extent) {
          count = 0;
          break;
        }
        count *= extent;
      }
      if (!count) {
        continue;
      }
      const auto prior = cache.size();
      try {
        cache.emplace_back(extent, width, resource);
        auto& table = cache.back().addresses;
        table.resize(count);
        for (std::size_t tuple = 0; tuple < count; ++tuple) {
          auto remaining = tuple;
          std::array<std::size_t, rank> coordinates{};
          for (auto axis = width; axis-- > 0;) {
            coordinates[axis] = remaining % extent;
            remaining /= extent;
          }
          const auto [code, sign] =
              GroupAddress(std::span(coordinates).first(width));
          table[tuple] = sign ? (sign < 0 ? -as<std::ptrdiff_t>(code + 1)
                                          : as<std::ptrdiff_t>(code + 1))
                              : 0;
        }
        maps_[group] = table.data();
        left -= count * sizeof(std::ptrdiff_t);
      } catch (const std::bad_alloc&) {
        if (cache.size() > prior) {
          cache.pop_back();
        }
        left = 0;
      }
    }
  }
  T ReadPayload(std::ptrdiff_t offset) const {
    const auto value = (storage_.data() + origin_)[offset];
    return conjugated_ ? ArrayConjugate(value) : value;
  }
  void Initialize(NDArray<const T> input, std::span<const IndexSpace> domains) {
    ArrayRequire(domains.size() <= rank && input.Rank() <= rank,
                 ArrayErrorCode::kShape);
    arity_ = domains.size();
    payload_rank_ = input.Rank();
    storage_ = input.Storage();
    origin_ = input.Origin();
    conjugated_ = input.IsConjugated();
    std::copy(input.shape().begin(), input.shape().end(),
              payload_shape_.begin());
    std::copy(input.strides().begin(), input.strides().end(), strides_.begin());
    std::copy(domains.begin(), domains.end(), domains_.begin());
    for (const auto& domain : domains) {
      ArrayRequire(domain.identity != 0 && domain.step != 0,
                   ArrayErrorCode::kLayout);
      ArrayRequire(
          domain.extent <= kMaxAllocation && domain.first <= kMaxAllocation,
          ArrayErrorCode::kOverflow);
      if (domain.extent > 1) {
        ArrayRequire(ArrayAdd(as<std::ptrdiff_t>(domain.first),
                              ArrayStrideProduct(
                                  domain.step,
                                  as<std::ptrdiff_t>(domain.extent - 1))) >= 0,
                     ArrayErrorCode::kBounds);
      }
    }
    if (input.Rank() == arity_) {
      for (std::size_t axis = 0; axis < arity_; ++axis) {
        ArrayRequire(input.shape()[axis] == domains[axis].extent,
                     ArrayErrorCode::kShape);
      }
    }
  }
  std::array<const std::ptrdiff_t*, rank> maps_{};
  std::span<const T> storage_;
  std::array<std::size_t, rank> shape_{}, payload_shape_{}, groups_{};
  std::array<std::ptrdiff_t, rank> strides_{};
  std::array<IndexSpace, rank> domains_{};
  std::size_t arity_ = 0, payload_rank_ = 0, group_count_ = 0;
  std::size_t origin_ = 0;
  std::size_t pair_left_ = 0, pair_right_ = 0;
  WickPackingKind packing_kind_ = WickPackingKind::kDense;
  bool packed_ = false, conjugated_ = false, transpose_pairs_ = false;
};

// Bounded panel lowering for a compiled unary/binary Wick step. Only packing
// reads non-affine storage; the multiply uses the ordinary BLAS backend.
template <ModuleMemoryElement T, std::size_t rank>
class WickContractionPanels {
 public:
  using Input = WickContractionInput<T, rank>;
  template <class Step>
  WickContractionPanels(const Step& step, const Input& a, const Input& b,
                        std::size_t inputs, std::size_t limit,
                        EinsumExecutionPolicy execution)
      : execution_(execution) {
    InitializeDomains(step, a, b, inputs);
    for (std::size_t id = 0; id < labels_count_; ++id) {
      const auto group = free_[id] ? (present_[id] == 3 ? 0 : present_[id])
                                   : (present_[id] == 3 ? 3 : present_[id] + 3);
      groups_[group][counts_[group]++] = id;
    }
    for (std::size_t group = 0; group < sizes_.size(); ++group) {
      sizes_[group] = 1;
      for (std::size_t axis = 0; axis < counts_[group]; ++axis) {
        sizes_[group] =
            ArrayMultiply(sizes_[group], domains_[groups_[group][axis]].extent);
      }
    }
    PrepareReduction();
    for (std::size_t g = 0; g < groups_.size(); ++g) {
      for (std::size_t p = 0; p < counts_[g]; ++p) {
        const auto id = groups_[g][p];
        label_group_[id] = as<std::uint8_t>(g);
        label_pos_[id] = as<std::uint8_t>(p);
      }
    }
    // Three independent panel extents shrink to the caller's explicit cap.
    tile_ = {std::min(sizes_[1], kMaxPanelTile),
             std::min(sizes_[2], kMaxPanelTile),
             std::min(sizes_[3], kMaxPanelTile)};
    if (sizes_[0] && sizes_[1] && sizes_[2] && sizes_[3] && sizes_[4] &&
        sizes_[5]) {
      while (PanelElements() > limit / sizeof(T)) {
        auto largest = std::max_element(tile_.begin(), tile_.end());
        ArrayRequire(*largest > 1, ArrayErrorCode::kWorkspace);
        *largest = (*largest + 1) / 2;
      }
      scratch_ = PanelElements();
    }
    ArrayRequire(execution_.max_threads > 0 &&
                     execution_.threading <= EinsumThreading::kGemm,
                 ArrayErrorCode::kThread);
    ArrayRequire(BlasCapabilitiesCompatible(execution_.blas),
                 ArrayErrorCode::kBackend);
    const auto backend = BlasCapabilitiesFor<T>(execution_.blas);
    threads_ = backend.local_thread_override &&
                       execution_.threading != EinsumThreading::kSerial &&
                       execution_.threading != EinsumThreading::kBatch
                   ? execution_.max_threads
                   : std::max(backend.fixed_threads, 1);
    ThreadingPlan{1, threads_}.Validate(backend, execution_.max_threads);
  }
  template <class Step>
  static auto DomainsFor(const Step& step, const Input& a, const Input& b,
                         std::size_t inputs) {
    WickContractionPanels result;
    result.InitializeDomains(step, a, b, inputs);
    return result.output_domains_;
  }
  auto OutputDomains() const {
    return std::span(output_domains_).first(output_rank_);
  }
  std::size_t WorkspaceElements() const {
    return scratch_;
  }
  void Rebind(const Input& a, const Input& b) {
    bindings_[0].RebindStorage(a);
    if (inputs_ == 2) {
      bindings_[1].RebindStorage(b);
    }
  }
  void Validate(const Input& a, const Input& b, NDArray<T> output,
                std::span<T> scratch) const {
    ArrayRequire(a.SameBinding(bindings_[0]) &&
                     (inputs_ == 1 || b.SameBinding(bindings_[1])),
                 ArrayErrorCode::kLayout);
    ArrayRequire(output.Rank() == output_rank_ && scratch.size() >= scratch_,
                 ArrayErrorCode::kWorkspace);
    for (std::size_t axis = 0; axis < output_rank_; ++axis) {
      ArrayRequire(output.shape()[axis] == output_domains_[axis].extent,
                   ArrayErrorCode::kShape);
    }
    const auto pa = a.Payload();
    if (inputs_ == 2) {
      const auto pb = b.Payload();
      ArrayCheckOutput(output, pa, pb);
      ArrayCheckScratch(scratch, pa, pb, output);
    } else {
      ArrayCheckOutput(output, pa);
      ArrayCheckScratch(scratch, pa, output);
    }
    const std::array regions{
        std::as_bytes(std::span(this, 1)), std::as_bytes(std::span(&a, 1)),
        std::as_bytes(std::span(&b, 1)), std::as_bytes(output.shape()),
        std::as_bytes(output.strides())};
    for (const auto region : regions) {
      ArrayRequire(!ArrayRangesOverlap(scratch.data(), scratch.size_bytes(),
                                       region.data(), region.size()) &&
                       !ArrayRangesOverlap(output.Storage().data(),
                                           output.Storage().size_bytes(),
                                           region.data(), region.size()),
                   ArrayErrorCode::kAliasing);
    }
    const auto backend = BlasCapabilitiesFor<T>(execution_.blas);
    (void)ThreadingPlan{1, threads_}.ForCurrentTeam(backend,
                                                    execution_.max_threads);
#if defined(AUTOQC_USE_OPENBLAS)
    ArrayRequire(backend.backend != BlasBackend::kOpenBlas ||
                     openblas_get_num_threads() == backend.fixed_threads,
                 ArrayErrorCode::kBackend);
#endif
  }
  void Execute(const Input& a, const Input& b, NDArray<T> output,
               std::span<T> scratch, T alpha, T beta) const {
    Validate(a, b, output, scratch);
    if (output.Size() == 0) {
      return;
    }
    if (alpha == T{} || scratch_ == 0) {
      CopyInto(output, output, T{}, beta);
      return;
    }
    if (has_free_groups_) {
      CopyInto(output, output, T{}, beta);
    }
    alpha *= T(multiplicity_);
    const auto backend = BlasCapabilitiesFor<T>(execution_.blas);
    const auto threading = ThreadingPlan{1, threads_}.ForCurrentTeam(
        backend, execution_.max_threads);
    int pack_threads = 1;
#ifdef _OPENMP
    // Packing and GEMM run in separate phases. Packing workers do not call
    // BLAS.
    if (execution_.threading != EinsumThreading::kSerial &&
        omp_get_level() == 0) {
      pack_threads = execution_.max_threads;
    }
#endif
    BlasThreadScope scope(backend.local_thread_override ? threading.blas_threads
                                                        : 0);
    auto* pa = scratch.data();
    auto* pb = pa + tile_[0] * tile_[2];
    auto* pc = pb + tile_[2] * tile_[1];
    std::array<std::size_t, 2 * rank> coordinate{};
    std::array<std::ptrdiff_t, 2 * rank> label_strides{};
    for (std::size_t axis = 0; axis < output_rank_; ++axis) {
      label_strides[output_axes_[axis]] = output.strides()[axis];
    }
    TileCoords m_vals{}, n_vals{}, k_vals{};
    auto decode_tile = [&](std::size_t start, std::size_t count,
                           std::size_t group, TileCoords& out_vals) {
      const auto n_ax = counts_[group];
      if (n_ax == 0) {
        return;
      }
      for (std::size_t i = 0; i < count; ++i) {
        std::array<std::size_t, 2 * rank> tmp{};
        Decode(start + i, group, tmp);
        for (std::size_t p = 0; p < n_ax; ++p) {
          out_vals[i][p] = tmp[groups_[group][p]];
        }
      }
    };
    for (std::size_t batch = 0; batch < sizes_[0]; ++batch) {
      Decode(batch, 0, coordinate);
      std::ptrdiff_t out_batch_off = 0;
      for (std::size_t axis = 0; axis < output_rank_; ++axis) {
        const auto id = output_axes_[axis];
        if (label_group_[id] == 0) {
          out_batch_off +=
              as<std::ptrdiff_t>(coordinate[id]) * output.strides()[axis];
        }
      }
      for (std::size_t m = 0; m < sizes_[1]; m += tile_[0]) {
        const auto rows = std::min(tile_[0], sizes_[1] - m);
        decode_tile(m, rows, 1, m_vals);
        std::array<std::ptrdiff_t, kMaxPanelTile> out_row_off{};
        if (!has_free_groups_) {
          for (std::size_t i = 0; i < rows; ++i) {
            std::ptrdiff_t off = out_batch_off;
            for (std::size_t axis = 0; axis < output_rank_; ++axis) {
              const auto id = output_axes_[axis];
              if (label_group_[id] == 1) {
                off += as<std::ptrdiff_t>(m_vals[i][label_pos_[id]]) *
                       output.strides()[axis];
              }
            }
            out_row_off[i] = off;
          }
        }
        for (std::size_t n = 0; n < sizes_[2]; n += tile_[1]) {
          const auto cols = std::min(tile_[1], sizes_[2] - n);
          decode_tile(n, cols, 2, n_vals);
          std::array<std::ptrdiff_t, kMaxPanelTile> out_col_off{};
          if (!has_free_groups_) {
            for (std::size_t j = 0; j < cols; ++j) {
              std::ptrdiff_t off = 0;
              for (std::size_t axis = 0; axis < output_rank_; ++axis) {
                const auto id = output_axes_[axis];
                if (label_group_[id] == 2) {
                  off += as<std::ptrdiff_t>(n_vals[j][label_pos_[id]]) *
                         output.strides()[axis];
                }
              }
              out_col_off[j] = off;
            }
          }
          for (std::size_t k = 0; k < sizes_[3]; k += tile_[2]) {
            const auto depth = std::min(tile_[2], sizes_[3] - k);
            decode_tile(k, depth, 3, k_vals);
            PackPanel(0, a, 1, rows, m_vals, 3, depth, k_vals, coordinate, pa,
                      pack_threads);
            if (inputs_ == 2) {
              PackPanel(1, b, 3, depth, k_vals, 2, cols, n_vals, coordinate, pb,
                        pack_threads);
            } else {
              std::fill_n(pb, depth * cols, T{1});
            }
            ArrayRequire(BlasGemm(BlasOperation::kNone, BlasOperation::kNone,
                                  rows, cols, depth, T{1}, pa, depth, pb, cols,
                                  k ? T{1} : T{}, pc, cols),
                         ArrayErrorCode::kBackend);
          }
          if (!has_free_groups_) {
            auto* out_data = output.data();
            const bool overwrite = (beta == T{});
            auto scatter_fast = [&](std::size_t i) {
              auto* base = out_data + out_row_off[i];
              const auto* prow = pc + i * cols;
              if (overwrite) {
                for (std::size_t j = 0; j < cols; ++j) {
                  base[out_col_off[j]] = alpha * prow[j];
                }
              } else {
                for (std::size_t j = 0; j < cols; ++j) {
                  auto& dst = base[out_col_off[j]];
                  dst = alpha * prow[j] + beta * dst;
                }
              }
            };
            if (pack_threads > 1 && rows * cols >= 4096 && rows >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
              for (std::size_t i = 0; i < rows; ++i) {
                scatter_fast(i);
              }
            } else {
              for (std::size_t i = 0; i < rows; ++i) {
                scatter_fast(i);
              }
            }
          } else {
            auto scatter_row = [&](std::size_t i) {
              auto coord = coordinate;
              for (std::size_t p = 0; p < counts_[1]; ++p) {
                coord[groups_[1][p]] = m_vals[i][p];
              }
              for (std::size_t j = 0; j < cols; ++j) {
                for (std::size_t p = 0; p < counts_[2]; ++p) {
                  coord[groups_[2][p]] = n_vals[j][p];
                }
                std::ptrdiff_t offset = 0;
                for (std::size_t axis = 0; axis < output_rank_; ++axis) {
                  offset += as<std::ptrdiff_t>(coord[output_axes_[axis]]) *
                            output.strides()[axis];
                }
                Scatter(1, 0, 0, coord, label_strides, output.data(), offset,
                        alpha * pc[i * cols + j], beta == T{});
              }
            };
            if (pack_threads > 1 && rows * cols >= 4096 && rows >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
              for (std::size_t i = 0; i < rows; ++i) {
                scatter_row(i);
              }
            } else {
              for (std::size_t i = 0; i < rows; ++i) {
                scatter_row(i);
              }
            }
          }
        }
      }
    }
  }

 private:
  static constexpr std::size_t kMaxPanelTile = 256;
  using TileCoords = std::array<std::array<std::size_t, rank>, kMaxPanelTile>;

  void PackPanel(std::size_t port, const Input& input, std::size_t row_group,
                 std::size_t rows, const TileCoords& row_vals,
                 std::size_t col_group, std::size_t cols,
                 const TileCoords& col_vals,
                 const std::array<std::size_t, 2 * rank>& base_coord, T* dst,
                 int pack_threads) const {
    const auto* src_base = input.storage_.data() + input.origin_;
    const bool do_conj = input.conjugated_ != conjugates_[port];
    const auto run_rows = [&](auto&& body) {
      if (pack_threads > 1 && rows * cols >= 4096 && rows >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
        for (std::size_t i = 0; i < rows; ++i) {
          body(i);
        }
      } else {
        for (std::size_t i = 0; i < rows; ++i) {
          body(i);
        }
      }
    };

    // Fast path 1: Dense input without internal trace summation.
    if (!input.packed_ && sizes_[4 + port] == 1) {
      std::ptrdiff_t base_off = 0;
      std::array<std::ptrdiff_t, kMaxPanelTile> row_off{};
      std::array<std::ptrdiff_t, kMaxPanelTile> col_off{};
      for (std::size_t ax = 0; ax < ranks_[port]; ++ax) {
        const auto id = axes_[port][ax];
        const auto lg = label_group_[id];
        const auto st = input.strides_[ax];
        if (lg == 0) {
          base_off += as<std::ptrdiff_t>(base_coord[id]) * st;
        } else if (lg == row_group) {
          const auto lp = label_pos_[id];
          for (std::size_t i = 0; i < rows; ++i) {
            row_off[i] += as<std::ptrdiff_t>(row_vals[i][lp]) * st;
          }
        } else if (lg == col_group) {
          const auto lp = label_pos_[id];
          for (std::size_t j = 0; j < cols; ++j) {
            col_off[j] += as<std::ptrdiff_t>(col_vals[j][lp]) * st;
          }
        }
      }
      const auto* sbase = src_base + base_off;
      run_rows([&](std::size_t i) {
        const auto* srow = sbase + row_off[i];
        auto* drow = dst + i * cols;
        if (do_conj) {
          for (std::size_t j = 0; j < cols; ++j) {
            drow[j] = ArrayConjugate(srow[col_off[j]]);
          }
        } else {
          for (std::size_t j = 0; j < cols; ++j) {
            drow[j] = srow[col_off[j]];
          }
        }
      });
      return;
    }

    // Fast path 2: Antisymmetric group-packed input with lookup tables and no
    // internal trace summation.
    if (input.packing_kind_ == WickPackingKind::kAntisymmetricGroups &&
        sizes_[4 + port] == 1) {
      bool all_mapped = true;
      for (std::size_t g = 0; g < input.payload_rank_; ++g) {
        if (input.groups_[g] > 1 && input.maps_[g] == nullptr) {
          all_mapped = false;
          break;
        }
      }
      if (all_mapped) {
        std::array<std::ptrdiff_t, kMaxPanelTile> row_base_off{};
        std::array<std::ptrdiff_t, kMaxPanelTile> col_base_off{};
        std::array<std::int8_t, kMaxPanelTile> row_sign{};
        std::array<std::int8_t, kMaxPanelTile> col_sign{};
        row_sign.fill(1);
        col_sign.fill(1);

        struct MixedGroup {
          std::size_t group = 0;
          std::size_t width = 0;
          std::ptrdiff_t stride = 0;
          const std::ptrdiff_t* map = nullptr;
          std::array<std::size_t, kMaxPanelTile> row_tup{};
          std::array<std::size_t, kMaxPanelTile> col_tup{};
        };
        std::array<MixedGroup, rank> mixed{};
        std::size_t n_mixed = 0;

        std::size_t begin = 0;
        for (std::size_t g = 0; g < input.payload_rank_; ++g) {
          const auto w = input.groups_[g];
          const auto ext = input.shape_[begin];
          const auto st = input.strides_[g];
          bool has_r = false, has_c = false;
          std::size_t b_tup = 0;
          std::array<std::size_t, kMaxPanelTile> r_tup{};
          std::array<std::size_t, kMaxPanelTile> c_tup{};
          std::size_t weight = 1;
          for (std::size_t k = w; k-- > 0;) {
            const auto id = axes_[port][begin + k];
            const auto lg = label_group_[id];
            if (lg == 0) {
              b_tup += base_coord[id] * weight;
            } else if (lg == row_group) {
              has_r = true;
              const auto lp = label_pos_[id];
              for (std::size_t i = 0; i < rows; ++i) {
                r_tup[i] += row_vals[i][lp] * weight;
              }
            } else if (lg == col_group) {
              has_c = true;
              const auto lp = label_pos_[id];
              for (std::size_t j = 0; j < cols; ++j) {
                c_tup[j] += col_vals[j][lp] * weight;
              }
            }
            weight *= ext;
          }
          begin += w;
          if (!has_c) {
            for (std::size_t i = 0; i < rows; ++i) {
              if (row_sign[i] == 0) {
                continue;
              }
              const auto tup = b_tup + r_tup[i];
              if (w == 1) {
                row_base_off[i] += as<std::ptrdiff_t>(tup) * st;
              } else {
                const auto e = input.maps_[g][tup];
                if (e == 0) {
                  row_sign[i] = 0;
                } else {
                  if (e < 0) {
                    row_sign[i] = -row_sign[i];
                  }
                  row_base_off[i] +=
                      as<std::ptrdiff_t>(ArrayMagnitude(e) - 1) * st;
                }
              }
            }
          } else if (!has_r) {
            for (std::size_t j = 0; j < cols; ++j) {
              if (col_sign[j] == 0) {
                continue;
              }
              const auto tup = b_tup + c_tup[j];
              if (w == 1) {
                col_base_off[j] += as<std::ptrdiff_t>(tup) * st;
              } else {
                const auto e = input.maps_[g][tup];
                if (e == 0) {
                  col_sign[j] = 0;
                } else {
                  if (e < 0) {
                    col_sign[j] = -col_sign[j];
                  }
                  col_base_off[j] +=
                      as<std::ptrdiff_t>(ArrayMagnitude(e) - 1) * st;
                }
              }
            }
          } else {
            auto& mg = mixed[n_mixed++];
            mg.group = g;
            mg.width = w;
            mg.stride = st;
            mg.map = input.maps_[g];
            for (std::size_t i = 0; i < rows; ++i) {
              mg.row_tup[i] = b_tup + r_tup[i];
            }
            for (std::size_t j = 0; j < cols; ++j) {
              mg.col_tup[j] = c_tup[j];
            }
          }
        }

        run_rows([&](std::size_t i) {
          auto* drow = dst + i * cols;
          const int rs = row_sign[i];
          if (rs == 0) {
            std::fill_n(drow, cols, T{});
            return;
          }
          const auto roff = row_base_off[i];
          if (n_mixed == 0) {
            for (std::size_t j = 0; j < cols; ++j) {
              const int cs = col_sign[j];
              if (cs == 0) {
                drow[j] = T{};
              } else {
                auto val = src_base[roff + col_base_off[j]];
                if (do_conj) {
                  val = ArrayConjugate(val);
                }
                drow[j] = (rs * cs < 0) ? -val : val;
              }
            }
          } else if (n_mixed == 1) {
            const auto& m0 = mixed[0];
            const auto rt0 = m0.row_tup[i];
            const auto* map0 = m0.map;
            const auto st0 = m0.stride;
            for (std::size_t j = 0; j < cols; ++j) {
              const int cs = col_sign[j];
              if (cs == 0) {
                drow[j] = T{};
                continue;
              }
              const auto e0 = map0[rt0 + m0.col_tup[j]];
              if (e0 == 0) {
                drow[j] = T{};
                continue;
              }
              const auto off = roff + col_base_off[j] +
                               as<std::ptrdiff_t>(ArrayMagnitude(e0) - 1) * st0;
              auto val = src_base[off];
              if (do_conj) {
                val = ArrayConjugate(val);
              }
              const bool neg = (rs * cs < 0) != (e0 < 0);
              drow[j] = neg ? -val : val;
            }
          } else {
            for (std::size_t j = 0; j < cols; ++j) {
              int s = rs * col_sign[j];
              if (s == 0) {
                drow[j] = T{};
                continue;
              }
              auto off = roff + col_base_off[j];
              for (std::size_t mi = 0; mi < n_mixed; ++mi) {
                const auto& mg = mixed[mi];
                const auto e = mg.map[mg.row_tup[i] + mg.col_tup[j]];
                if (e == 0) {
                  s = 0;
                  break;
                }
                if (e < 0) {
                  s = -s;
                }
                off += as<std::ptrdiff_t>(ArrayMagnitude(e) - 1) * mg.stride;
              }
              if (s == 0) {
                drow[j] = T{};
                continue;
              }
              auto val = src_base[off];
              if (do_conj) {
                val = ArrayConjugate(val);
              }
              drow[j] = s < 0 ? -val : val;
            }
          }
        });
        return;
      }
    }

    // Fast path 3: JointPairs / SplitPairs without internal trace summation.
    if ((input.packing_kind_ == WickPackingKind::kJointPairs ||
         input.packing_kind_ == WickPackingKind::kSplitPairs) &&
        sizes_[4 + port] == 1) {
      const auto kl = input.pair_left_;
      const auto kr = input.pair_right_;
      const auto k_tot = kl + kr;
      const auto n_q = input.shape_[k_tot];
      const bool tr = input.transpose_pairs_;
      std::array<std::array<std::size_t, kMaxPanelTile>, rank> row_c{};
      std::array<std::array<std::size_t, kMaxPanelTile>, rank> col_c{};
      for (std::size_t m = 0; m < k_tot; ++m) {
        const auto ax_p = tr ? (k_tot + m) : m;
        const auto ax_q = tr ? m : (k_tot + m);
        const auto id_p = axes_[port][ax_p];
        const auto id_q = axes_[port][ax_q];
        const auto gp = label_group_[id_p], gq = label_group_[id_q];
        std::size_t base_v = 0;
        if (gp == 0) {
          base_v += base_coord[id_p] * n_q;
        }
        if (gq == 0) {
          base_v += base_coord[id_q];
        }
        for (std::size_t i = 0; i < rows; ++i) {
          std::size_t v = base_v;
          if (gp == row_group) {
            v += row_vals[i][label_pos_[id_p]] * n_q;
          }
          if (gq == row_group) {
            v += row_vals[i][label_pos_[id_q]];
          }
          row_c[m][i] = v;
        }
        for (std::size_t j = 0; j < cols; ++j) {
          std::size_t v = 0;
          if (gp == col_group) {
            v += col_vals[j][label_pos_[id_p]] * n_q;
          }
          if (gq == col_group) {
            v += col_vals[j][label_pos_[id_q]];
          }
          col_c[m][j] = v;
        }
      }
      const auto s0 = input.strides_[0];
      const auto s1 = input.packing_kind_ == WickPackingKind::kSplitPairs
                          ? input.strides_[1]
                          : 0;
      if (input.packing_kind_ == WickPackingKind::kJointPairs && k_tot == 4) {
        run_rows([&](std::size_t i) {
          auto* drow = dst + i * cols;
          const auto r0 = row_c[0][i], r1 = row_c[1][i], r2 = row_c[2][i],
                     r3 = row_c[3][i];
          for (std::size_t j = 0; j < cols; ++j) {
            auto a = r0 + col_c[0][j];
            auto b = r1 + col_c[1][j];
            auto c = r2 + col_c[2][j];
            auto d = r3 + col_c[3][j];
            if (a > b)
              std::swap(a, b);
            if (c > d)
              std::swap(c, d);
            if (a > c)
              std::swap(a, c);
            if (b > d)
              std::swap(b, d);
            if (b > c)
              std::swap(b, c);
            const auto code = a + WickFastBinomial(b + 1, 2) +
                              WickFastBinomial(c + 2, 3) +
                              WickFastBinomial(d + 3, 4);
            auto val = src_base[as<std::ptrdiff_t>(code) * s0];
            drow[j] = do_conj ? ArrayConjugate(val) : val;
          }
        });
        return;
      }
      if (input.packing_kind_ == WickPackingKind::kSplitPairs && kl == 2 &&
          kr == 2) {
        run_rows([&](std::size_t i) {
          auto* drow = dst + i * cols;
          const auto r0 = row_c[0][i], r1 = row_c[1][i], r2 = row_c[2][i],
                     r3 = row_c[3][i];
          for (std::size_t j = 0; j < cols; ++j) {
            auto a = r0 + col_c[0][j];
            auto b = r1 + col_c[1][j];
            if (a > b)
              std::swap(a, b);
            const auto cl = a + WickFastBinomial(b + 1, 2);
            auto c = r2 + col_c[2][j];
            auto d = r3 + col_c[3][j];
            if (c > d)
              std::swap(c, d);
            const auto cr = c + WickFastBinomial(d + 1, 2);
            auto val = src_base[as<std::ptrdiff_t>(cl) * s0 +
                                as<std::ptrdiff_t>(cr) * s1];
            drow[j] = do_conj ? ArrayConjugate(val) : val;
          }
        });
        return;
      }
      run_rows([&](std::size_t i) {
        auto* drow = dst + i * cols;
        std::array<std::size_t, rank> tmp_l{}, tmp_r{};
        for (std::size_t j = 0; j < cols; ++j) {
          for (std::size_t m = 0; m < kl; ++m) {
            tmp_l[m] = row_c[m][i] + col_c[m][j];
          }
          const auto cl =
              Input::MultisetColexAddress(std::span(tmp_l).first(kl));
          std::ptrdiff_t off = as<std::ptrdiff_t>(cl) * s0;
          if (kr > 0) {
            for (std::size_t m = 0; m < kr; ++m) {
              tmp_r[m] = row_c[kl + m][i] + col_c[kl + m][j];
            }
            const auto cr =
                Input::MultisetColexAddress(std::span(tmp_r).first(kr));
            off += as<std::ptrdiff_t>(cr) * s1;
          }
          auto val = src_base[off];
          drow[j] = do_conj ? ArrayConjugate(val) : val;
        }
      });
      return;
    }

    // General fallback (uses pre-decoded row/col coordinates).
    run_rows([&](std::size_t i) {
      auto coord = base_coord;
      for (std::size_t p = 0; p < counts_[row_group]; ++p) {
        coord[groups_[row_group][p]] = row_vals[i][p];
      }
      auto* drow = dst + i * cols;
      for (std::size_t j = 0; j < cols; ++j) {
        for (std::size_t p = 0; p < counts_[col_group]; ++p) {
          coord[groups_[col_group][p]] = col_vals[j][p];
        }
        drow[j] = Load(input, port, coord);
      }
    });
  }

  WickContractionPanels() = default;
  template <class Step>
  void InitializeDomains(const Step& step, const Input& a, const Input& b,
                         std::size_t inputs) {
    bindings_ = {a, b};
    inputs_ = inputs;
    output_rank_ = step.output_rank;
    ArrayRequire(inputs == 1 || inputs == 2, ArrayErrorCode::kExpression);
    ArrayRequire(output_rank_ <= rank && a.Rank() == step.ranks[0] &&
                     (inputs == 1 || b.Rank() == step.ranks[1]),
                 ArrayErrorCode::kShape);
    ArrayRequire(ArraySizeAdd(a.Rank(), inputs == 2 ? b.Rank() : 0) <=
                         step.labels.size() &&
                     output_rank_ <= step.free_labels.size(),
                 ArrayErrorCode::kExpression);
    conjugates_ = step.conjugates;
    const std::array<const Input*, 2> ports{&a, &b};
    std::size_t at = 0;
    for (std::size_t port = 0; port < inputs; ++port) {
      ranks_[port] = ports[port]->Rank();
      for (std::size_t axis = 0; axis < ranks_[port]; ++axis) {
        const auto label = step.labels[at++];
        auto id =
            std::find(labels_.begin(), labels_.begin() + labels_count_, label) -
            labels_.begin();
        if (as<std::size_t>(id) == labels_count_) {
          ArrayRequire(labels_count_ < labels_.size(),
                       ArrayErrorCode::kExpression);
          labels_[labels_count_] = label;
          domains_[labels_count_++] = ports[port]->Domains()[axis];
        }
        ArrayRequire(domains_[id] == ports[port]->Domains()[axis],
                     ArrayErrorCode::kShape);
        axes_[port][axis] = as<std::size_t>(id);
        present_[id] |= 1U << port;
      }
    }
    for (std::size_t axis = 0; axis < output_rank_; ++axis) {
      const auto end = labels_.begin() + labels_count_;
      const auto found =
          std::find(labels_.begin(), end, step.free_labels[axis]);
      ArrayRequire(found != end, ArrayErrorCode::kExpression);
      const auto id = as<std::size_t>(found - labels_.begin());
      ArrayRequire(!free_[id], ArrayErrorCode::kExpression);
      free_[id] = true;
      output_axes_[axis] = id;
      output_domains_[axis] = domains_[id];
    }
  }
  void PrepareReduction() {
    std::array<std::array<bool, 2 * rank>, 4> selected{};
    std::array<std::array<std::size_t, 2 * rank>, 4> order{};
    std::array<std::size_t, 4> used{};
    const auto unique = [&](std::size_t id, std::size_t port) {
      return std::count(axes_[port].begin(), axes_[port].begin() + ranks_[port],
                        id) == 1;
    };
    const auto add = [&](std::size_t group, std::span<const std::size_t> ids) {
      if (ids.size() < 2) {
        return;
      }
      const auto count =
          WickCombinationCount(domains_[ids[0]].extent, ids.size());
      widths_[group][components_[group]] = ids.size();
      component_sizes_[group][components_[group]++] = count;
      for (std::size_t axis = 0; axis < ids.size(); ++axis) {
        order[group][used[group]++] = ids[axis];
        selected[group][ids[axis]] = true;
        if (group == 3 && count) {
          multiplicity_ = ArrayMultiply(multiplicity_, axis + 1);
        }
      }
      has_free_groups_ |= group != 3;
    };
    for (std::size_t port = 0; port < inputs_; ++port) {
      std::size_t begin = 0;
      for (const auto width : bindings_[port].Groups()) {
        std::array<std::size_t, rank> ids{};
        std::size_t count = 0;
        for (std::size_t axis = begin; axis < begin + width; ++axis) {
          const auto id = axes_[port][axis];
          if (free_[id] && present_[id] == (1U << port) && unique(id, port)) {
            ids[count++] = id;
          }
        }
        add(port + 1, std::span(ids).first(count));
        begin += width;
      }
    }
    // A shared contracted subgroup must lie inside an antisymmetric group of
    // each operand. The remaining axes stay fixed; the product is invariant.
    std::size_t begin = 0;
    for (const auto width : bindings_[0].Groups()) {
      std::size_t other_begin = 0;
      for (const auto other_width : bindings_[1].Groups()) {
        std::array<std::size_t, rank> ids{};
        std::size_t count = 0;
        for (std::size_t axis = begin; axis < begin + width; ++axis) {
          const auto id = axes_[0][axis];
          const auto end = axes_[1].begin() + other_begin + other_width;
          if (!free_[id] && present_[id] == 3 && unique(id, 0) &&
              unique(id, 1) &&
              std::find(axes_[1].begin() + other_begin, end, id) != end) {
            ids[count++] = id;
          }
        }
        add(3, std::span(ids).first(count));
        other_begin += other_width;
      }
      begin += width;
    }
    for (std::size_t group = 1; group < 4; ++group) {
      for (std::size_t axis = 0; axis < counts_[group]; ++axis) {
        const auto id = groups_[group][axis];
        if (!selected[group][id]) {
          order[group][used[group]++] = id;
          widths_[group][components_[group]] = 1;
          component_sizes_[group][components_[group]++] = domains_[id].extent;
        }
      }
      groups_[group] = order[group];
      sizes_[group] = ArrayProduct(
          std::span(component_sizes_[group]).first(components_[group]));
    }
  }
  void Scatter(std::size_t group, std::size_t component, std::size_t begin,
               const std::array<std::size_t, 2 * rank>& coordinate,
               const std::array<std::ptrdiff_t, 2 * rank>& strides, T* output,
               std::ptrdiff_t offset, T value, bool overwrite,
               int sign = 1) const {
    if (group == 3) {
      const auto term = sign < 0 ? -value : value;
      output[offset] = overwrite ? term : term + output[offset];
      return;
    }
    if (component == components_[group]) {
      Scatter(group + 1, 0, 0, coordinate, strides, output, offset, value,
              overwrite, sign);
      return;
    }
    const auto width = widths_[group][component];
    if (width == 1) {
      Scatter(group, component + 1, begin + 1, coordinate, strides, output,
              offset, value, overwrite, sign);
      return;
    }
    std::array<std::size_t, rank> permutation{};
    auto zero = offset;
    for (std::size_t at = 0; at < width; ++at) {
      const auto id = groups_[group][begin + at];
      permutation[at] = coordinate[id];
      // Zero one coordinate at a time, retaining a valid affine output index.
      zero -= as<std::ptrdiff_t>(coordinate[id]) * strides[id];
    }
    auto indices = std::span(permutation).first(width);
    do {
      int parity = sign;
      auto target = zero;
      for (std::size_t at = 0; at < width; ++at) {
        target += as<std::ptrdiff_t>(indices[at]) *
                  strides[groups_[group][begin + at]];
        for (std::size_t prior = 0; prior < at; ++prior) {
          if (indices[prior] > indices[at]) {
            parity = -parity;
          }
        }
      }
      Scatter(group, component + 1, begin + width, coordinate, strides, output,
              target, value, overwrite, parity);
    } while (std::next_permutation(indices.begin(), indices.end()));
  }
  std::size_t PanelElements() const {
    return ArraySizeAdd(ArraySizeAdd(ArrayMultiply(tile_[0], tile_[2]),
                                     ArrayMultiply(tile_[1], tile_[2])),
                        ArrayMultiply(tile_[0], tile_[1]));
  }
  void Decode(std::size_t index, std::size_t group,
              std::array<std::size_t, 2 * rank>& coordinates) const {
    if (group >= 1 && group <= 3) {
      auto end = counts_[group];
      for (auto component = components_[group]; component-- > 0;) {
        const auto width = widths_[group][component];
        auto code = index % component_sizes_[group][component];
        index /= component_sizes_[group][component];
        end -= width;
        if (width == 1) {
          coordinates[groups_[group][end]] = code;
          continue;
        }
        auto high = domains_[groups_[group][end]].extent;
        for (auto k = width; k > 0; --k) {
          auto low = k - 1;
          while (low + 1 < high) {
            const auto mid = low + (high - low) / 2;
            if (WickCombinationCount(mid, k) <= code) {
              low = mid;
            } else {
              high = mid;
            }
          }
          coordinates[groups_[group][end + k - 1]] = low;
          code -= WickCombinationCount(low, k);
          high = low;
        }
      }
      return;
    }
    for (std::size_t axis = counts_[group]; axis-- > 0;) {
      const auto id = groups_[group][axis], extent = domains_[id].extent;
      coordinates[id] = index % extent;
      index /= extent;
    }
  }
  T Load(const Input& input, std::size_t port,
         std::array<std::size_t, 2 * rank>& coordinate) const {
    T value{};
    std::array<std::size_t, rank> at{};
    for (std::size_t sum = 0; sum < sizes_[4 + port]; ++sum) {
      Decode(sum, 4 + port, coordinate);
      for (std::size_t axis = 0; axis < ranks_[port]; ++axis) {
        at[axis] = coordinate[axes_[port][axis]];
      }
      value += input.ReadCoordinates(std::span(at).first(ranks_[port]));
    }
    return conjugates_[port] ? ArrayConjugate(value) : value;
  }
  std::array<Input, 2> bindings_;
  std::array<int, 2 * rank> labels_{};
  std::array<IndexSpace, 2 * rank> domains_{};
  std::array<IndexSpace, rank> output_domains_{};
  std::array<std::array<std::size_t, rank>, 2> axes_{};
  std::array<std::size_t, rank> output_axes_{};
  std::array<std::array<std::size_t, 2 * rank>, 6> groups_{};
  std::array<std::size_t, 6> counts_{}, sizes_{};
  std::array<std::size_t, 3> tile_{};
  std::array<std::array<std::size_t, 2 * rank>, 4> widths_{},
      component_sizes_{};
  std::array<std::size_t, 4> components_{};
  bool has_free_groups_ = false;
  std::array<std::size_t, 2> ranks_{};
  std::array<std::uint8_t, 2 * rank> label_group_{}, label_pos_{};
  std::array<unsigned, 2 * rank> present_{};
  std::array<bool, 2 * rank> free_{};
  std::array<bool, 2> conjugates_{};
  std::size_t inputs_ = 0, output_rank_ = 0, labels_count_ = 0, scratch_ = 0;
  std::size_t multiplicity_ = 1;
  EinsumExecutionPolicy execution_;
  int threads_ = 1;
};

}  // namespace autoqc
#endif  // AUTOQC_WICK_PACKED_HPP
