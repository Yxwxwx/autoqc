#ifndef AUTOQC_WICK_PACKED_HPP
#define AUTOQC_WICK_PACKED_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory_resource>
#include <new>
#include <span>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "utils/symmetry.hpp"
#include "wick/contraction.hpp"

namespace autoqc {
template <ModuleMemoryElement T, class Data>
class WickContractionWorkspace;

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
    return result;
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
           conjugated_ == other.conjugated_;
  }

 private:
  template <ModuleMemoryElement U, std::size_t r>
  friend class WickContractionPanels;
  template <ModuleMemoryElement U, class Data>
  friend class WickContractionWorkspace;
  T ReadCoordinates(std::span<const std::size_t> coordinates) const {
    std::ptrdiff_t offset = 0;
    if (!packed_) {
      for (std::size_t axis = 0; axis < arity_; ++axis) {
        offset +=
            static_cast<std::ptrdiff_t>(coordinates[axis]) * strides_[axis];
      }
      return ReadPayload(offset);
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
      offset += static_cast<std::ptrdiff_t>(code) * strides_[group];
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
    if (!packed_) {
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
          table[tuple] =
              sign ? (sign < 0 ? -static_cast<std::ptrdiff_t>(code + 1)
                               : static_cast<std::ptrdiff_t>(code + 1))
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
        ArrayRequire(ArrayAdd(static_cast<std::ptrdiff_t>(domain.first),
                              ArrayStrideProduct(domain.step,
                                                 static_cast<std::ptrdiff_t>(
                                                     domain.extent - 1))) >= 0,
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
  bool packed_ = false, conjugated_ = false;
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
    // Three independent panel extents shrink to the caller's explicit cap.
    tile_ = {std::min(sizes_[1], 64UZ), std::min(sizes_[2], 64UZ),
             std::min(sizes_[3], 64UZ)};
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
    for (std::size_t batch = 0; batch < sizes_[0]; ++batch) {
      Decode(batch, 0, coordinate);
      for (std::size_t m = 0; m < sizes_[1]; m += tile_[0]) {
        const auto rows = std::min(tile_[0], sizes_[1] - m);
        for (std::size_t n = 0; n < sizes_[2]; n += tile_[1]) {
          const auto cols = std::min(tile_[1], sizes_[2] - n);
          for (std::size_t k = 0; k < sizes_[3]; k += tile_[2]) {
            const auto depth = std::min(tile_[2], sizes_[3] - k);
            if (pack_threads > 1 && rows * depth >= 4096 && rows >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
              for (std::size_t i = 0; i < rows; ++i) {
                auto coord = coordinate;
                Decode(m + i, 1, coord);
                for (std::size_t j = 0; j < depth; ++j) {
                  Decode(k + j, 3, coord);
                  pa[i * depth + j] = Load(a, 0, coord);
                }
              }
            } else if (pack_threads > 1 && rows * depth >= 4096 && depth >= 8) {
              for (std::size_t i = 0; i < rows; ++i) {
                auto row_coord = coordinate;
                Decode(m + i, 1, row_coord);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
                for (std::size_t j = 0; j < depth; ++j) {
                  auto coord = row_coord;
                  Decode(k + j, 3, coord);
                  pa[i * depth + j] = Load(a, 0, coord);
                }
              }
            } else {
              for (std::size_t i = 0; i < rows; ++i) {
                Decode(m + i, 1, coordinate);
                for (std::size_t j = 0; j < depth; ++j) {
                  Decode(k + j, 3, coordinate);
                  pa[i * depth + j] = Load(a, 0, coordinate);
                }
              }
            }
            if (pack_threads > 1 && depth * cols >= 4096 && depth >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
              for (std::size_t i = 0; i < depth; ++i) {
                auto coord = coordinate;
                Decode(k + i, 3, coord);
                for (std::size_t j = 0; j < cols; ++j) {
                  Decode(n + j, 2, coord);
                  pb[i * cols + j] = inputs_ == 2 ? Load(b, 1, coord) : T{1};
                }
              }
            } else if (pack_threads > 1 && depth * cols >= 4096 && cols >= 8) {
              for (std::size_t i = 0; i < depth; ++i) {
                auto row_coord = coordinate;
                Decode(k + i, 3, row_coord);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
                for (std::size_t j = 0; j < cols; ++j) {
                  auto coord = row_coord;
                  Decode(n + j, 2, coord);
                  pb[i * cols + j] = inputs_ == 2 ? Load(b, 1, coord) : T{1};
                }
              }
            } else {
              for (std::size_t i = 0; i < depth; ++i) {
                Decode(k + i, 3, coordinate);
                for (std::size_t j = 0; j < cols; ++j) {
                  Decode(n + j, 2, coordinate);
                  pb[i * cols + j] =
                      inputs_ == 2 ? Load(b, 1, coordinate) : T{1};
                }
              }
            }
            ArrayRequire(BlasGemm(BlasOperation::kNone, BlasOperation::kNone,
                                  rows, cols, depth, T{1}, pa, depth, pb, cols,
                                  k ? T{1} : T{}, pc, cols),
                         ArrayErrorCode::kBackend);
          }
          auto scatter_row = [&](std::size_t i,
                                 std::array<std::size_t, 2 * rank> coord) {
            Decode(m + i, 1, coord);
            for (std::size_t j = 0; j < cols; ++j) {
              Decode(n + j, 2, coord);
              std::ptrdiff_t offset = 0;
              for (std::size_t axis = 0; axis < output_rank_; ++axis) {
                offset +=
                    static_cast<std::ptrdiff_t>(coord[output_axes_[axis]]) *
                    output.strides()[axis];
              }
              if (has_free_groups_) {
                Scatter(1, 0, 0, coord, label_strides, output.data(), offset,
                        alpha * pc[i * cols + j], beta == T{});
              } else {
                auto& value = output.data()[offset];
                value = beta == T{} ? alpha * pc[i * cols + j]
                                    : alpha * pc[i * cols + j] + beta * value;
              }
            }
          };
          if (pack_threads > 1 && rows * cols >= 4096 && rows >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
            for (std::size_t i = 0; i < rows; ++i) {
              scatter_row(i, coordinate);
            }
          } else {
            for (std::size_t i = 0; i < rows; ++i) {
              scatter_row(i, coordinate);
            }
          }
        }
      }
    }
  }

 private:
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
        if (static_cast<std::size_t>(id) == labels_count_) {
          ArrayRequire(labels_count_ < labels_.size(),
                       ArrayErrorCode::kExpression);
          labels_[labels_count_] = label;
          domains_[labels_count_++] = ports[port]->Domains()[axis];
        }
        ArrayRequire(domains_[id] == ports[port]->Domains()[axis],
                     ArrayErrorCode::kShape);
        axes_[port][axis] = static_cast<std::size_t>(id);
        present_[id] |= 1U << port;
      }
    }
    for (std::size_t axis = 0; axis < output_rank_; ++axis) {
      const auto end = labels_.begin() + labels_count_;
      const auto found =
          std::find(labels_.begin(), end, step.free_labels[axis]);
      ArrayRequire(found != end, ArrayErrorCode::kExpression);
      const auto id = static_cast<std::size_t>(found - labels_.begin());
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
      zero -= static_cast<std::ptrdiff_t>(coordinate[id]) * strides[id];
    }
    auto indices = std::span(permutation).first(width);
    do {
      int parity = sign;
      auto target = zero;
      for (std::size_t at = 0; at < width; ++at) {
        target += static_cast<std::ptrdiff_t>(indices[at]) *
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
