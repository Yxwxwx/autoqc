#ifndef AUTOQC_CI_CSF_SIGMA_HPP
#define AUTOQC_CI_CSF_SIGMA_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "ci/abelian_space.hpp"
#include "ci/csf_space.hpp"
#include "ci/integrals.hpp"
#include "ci/sigma.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"

namespace autoqc {

enum class CISpinCSFSigma : std::uint8_t { kHybrid, kGraph };

// Sigma = Q† A Q, with Q = <intermediate|E_pq|owner CI>. Both Q factors
// use the same links. Reduce either intermediate panels or, for a compact
// C1 graph, the CI vectors. The scalar core term is handled by the caller.
template <LapackScalar T, class Group>
class CISpinGraphSigma {
  using Space = CISpinCSFSpace<Group>;
  using Abelian = CIAbelianDeterminantSpace<Group>;
  using Channel = std::array<std::size_t, 2>;
  struct Link {
    std::size_t middle, channel, row;
    double weight;
  };
  struct PackedLink {
    std::uint32_t middle, row_channel;
    double weight;
  };
  using WeightBits =
      std::array<std::uint32_t, sizeof(double) / sizeof(std::uint32_t)>;
  struct IndexedLink {
    std::uint32_t row_channel;
    WeightBits weight;
  };
  static constexpr auto kWeightSlots = 4096UZ;
  static constexpr auto kWeightTableBytes = 2 * kWeightSlots * sizeof(double);
  static constexpr auto kSharedWeightLinkBytes =
      sizeof(std::uint32_t) + sizeof(std::uint16_t);
  static_assert(2 * kWeightSlots - 1 <=
                std::numeric_limits<std::uint16_t>::max());
  static constexpr auto kLinksPerOffset = 8UZ;
  struct LinkPage {
    std::span<const Link> ready;
    std::size_t replay_begin = 0;
    std::span<const PackedLink> packed{};
    std::span<const std::uint32_t> offsets;
    std::size_t first = 0;
    bool transposed = false;
  };
  struct Page {
    std::size_t group, first, count;
  };
  struct Bin {
    std::optional<Space> middle;
    std::size_t first = 0, channels = 0;
    std::size_t folded_begin = 0, folded_channels = 0;
    std::size_t cached_rows = 0, cache_begin = 0, cache_end = 0;
    std::size_t offset_begin = 0;
    std::size_t mask_begin = 0, owner_begin = 0;

    std::size_t Dimension() const {
      return middle ? middle->Dimension() : 0;
    }
  };

 public:
  CISpinGraphSigma(const CISpatialHamiltonianView<T>& h, Space& owner,
                   std::span<const std::uint16_t> labels, std::uint16_t irrep,
                   std::size_t twice_spin, std::size_t spectra,
                   std::size_t pair_rows, std::size_t roots,
                   Allocator allocator, int threads = 1)
      : owner_(owner),
        eri_(h.same_spin[0]),
        irrep_(irrep),
        electrons_(h.electrons),
        page_rows_(spectra),
        tile_rows_(pair_rows),
        roots_(roots),
        threads_(threads) {
    if (!electrons_ || !owner.Dimension()) {
      return;
    }
    const auto k = h.AlphaModes();
    const auto pairs = ArrayMultiply(k, k);
    channels_ = AllocateSolverBuffer<Channel>(allocator, pairs);
    const auto charge = [&](std::size_t p, std::size_t q) {
      if constexpr (Group::kIrrepCount == 1) {
        return Group::kIdentity;
      } else {
        return Abelian::Product(labels[p], Group::Dual(labels[q]));
      }
    };
    for (std::size_t p = 0; p < k; ++p) {
      for (std::size_t q = 0; q < k; ++q) {
        ++bins_[charge(p, q)].channels;
      }
    }
    std::array<std::size_t, Group::kIrrepCount> next{};
    std::size_t first = 0, channels = 0, page = 0;
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      auto& bin = bins_[g];
      next[g] = bin.first = first;
      first += bin.channels;
      if (bin.channels) {
        bin.middle.emplace(k, electrons_, twice_spin, labels,
                           Abelian::Product(irrep, g), allocator);
        channels = std::max(channels, bin.channels);
        page = std::max(page, std::min(bin.Dimension(), page_rows_));
      }
    }
    effective_ = AllocateSolverBuffer<T>(allocator, pairs);
    const NDArray<T, 2> one(effective_.Span(), {k, k});
    for (std::size_t p = 0; p < k; ++p) {
      for (std::size_t q = 0; q < k; ++q) {
        channels_.Data()[next[charge(p, q)]++] = {p, q};
        T correction{};
        for (std::size_t r = 0; r < k; ++r) {
          correction += eri_.At({p, r, r, q});
        }
        one.At({p, q}) = h.one_body[0].At({p, q}) - .5 * correction;
      }
    }
    one_ = one.AsConst();
    const auto lanes = ArrayMultiply(page, roots_);
    ArrayRequire(channels <= BlasCapabilities::kIntegerLimit &&
                     lanes <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
    panels_ = AllocateSolverBuffer<T>(
        allocator, ArrayMultiply(2, ArrayMultiply(channels, lanes)));
    coefficients_ = AllocateSolverBuffer<T>(
        allocator, ArrayMultiply(channels, std::min(channels, tile_rows_)));
  }

  void PrepareOwner(std::size_t first, std::size_t rows,
                    std::size_t cache_bytes, Allocator allocator) {
    ArrayRequire(
        first <= owner_.Dimension() && rows <= owner_.Dimension() - first,
        ArrayErrorCode::kBounds);
    first_ = first;
    rows_ = rows;
    if (!rows) {
      return;
    }
    int middle_bits = 0, channel_bits = 0;
    for (const auto& bin : bins_) {
      if (const auto dim = bin.Dimension()) {
        middle_bits = std::max(middle_bits, std::bit_width(dim - 1));
        channel_bits = std::max(channel_bits, std::bit_width(bin.channels - 1));
      }
    }
    const auto shift = channel_bits + std::bit_width(rows - 1);
    constexpr auto bits = std::numeric_limits<std::uint32_t>::digits;
    packed_links_ = shift <= bits && middle_bits <= bits;
    if (packed_links_) {
      channel_shift_ = channel_bits;
      channel_mask_ = as<std::uint32_t>((std::uint64_t{1} << channel_bits) - 1);
    }
    const auto flat_capacity =
        cache_bytes / (packed_links_ ? sizeof(PackedLink) : sizeof(Link));
    if (!flat_capacity) {
      return;
    }
    const auto indexed_capacity =
        packed_links_ ? IndexedCacheCapacity(cache_bytes) : 0;
    const auto capacity = std::max(flat_capacity, indexed_capacity);
    const auto plan = [&](std::size_t slots) {
      const auto complete =
          PlanCompleteOwnerCache(slots, cache_bytes, allocator);
      return complete ? *complete : PlanCachePrefix(slots);
    };
    std::optional<std::size_t> planned;
    if (packed_links_ && cache_bytes > kWeightTableBytes) {
      const auto shared_capacity = IndexedCacheCapacity(
          cache_bytes - kWeightTableBytes, kSharedWeightLinkBytes);
      // A large allowance can hit the indexed format's 32-bit ceiling
      // even when the actual graph fits in a much smaller cache.
      if (shared_capacity > capacity ||
          shared_capacity == std::numeric_limits<std::uint32_t>::max()) {
        planned = plan(std::max(shared_capacity, capacity));
        if (*planned <= shared_capacity &&
            TryFillSharedWeightCache(*planned, flat_capacity, cache_bytes,
                                     allocator)) {
          return;
        }
        if (*planned > capacity) {
          planned.reset();
          for (auto& bin : bins_) {
            bin.cached_rows = bin.cache_begin = bin.cache_end = 0;
          }
        }
      }
    }
    const auto size = planned ? *planned : plan(capacity);
    if (indexed_capacity > flat_capacity &&
        TryFillIndexedCache(size, flat_capacity, cache_bytes, allocator)) {
      return;
    }
    if (packed_links_) {
      packed_cache_ = AllocateSolverBuffer<PackedLink>(allocator, size);
      FillCache(packed_cache_.Span(), [&](Link link) { return Pack(link); });
    } else {
      cache_ = AllocateSolverBuffer<Link>(allocator, size);
      FillCache(cache_.Span(), [](Link link) { return link; });
    }
  }

  std::size_t CachedLinkBytes() const {
    return cache_.Span().size_bytes() + packed_cache_.Span().size_bytes() +
           indexed_cache_.Span().size_bytes() + shared_addresses_.Bytes() +
           weight_codes_.Bytes() + weights_.Bytes() + cache_offsets_.Bytes() +
           middle_offsets_.Bytes() + middle_addresses_.Bytes() +
           middle_codes_.Bytes();
  }

  void PrepareSigmaLayout(Allocator allocator, ExecutionContext* context) {
    const auto prepare = [&] {
      if (channels_.Size()) {
        PrepareFoldedChannels(one_.shape()[0], allocator);
      }
      return Folded();
    };
    if (!(context ? context->AgreePrepared(prepare) : prepare())) {
      folded_channels_ = {};
      folded_indices_ = {};
    }
  }

  void PrepareCachedPanels(ExecutionContext& context, std::size_t mask_bytes,
                           std::size_t page_metadata_bytes,
                           Allocator allocator) {
    collectively_cached_ = context.AgreePrepared([&] {
      return !rows_ || std::ranges::all_of(bins_, [](const auto& bin) {
        return bin.cached_rows == bin.Dimension();
      });
    });
    if constexpr (Group::kIrrepCount == 1) {
      // shortcut: keep the panel route above 32K rows or across nodes
      // until the cost of exchanging longer CI vectors is measured.
      const auto d = owner_.Dimension();
      if (collectively_cached_ && context.Size() == context.NodeSize() &&
          d / as<std::size_t>(context.Size()) >= 1024 && d <= 32768 &&
          PrepareMiddleRows(context, mask_bytes, allocator)) {
        worker_roots_ = 1;
        return;
      }
    }
    if (!collectively_cached_) {
      if (context.NodeSize() != context.Size()) {
        collectively_staged_ = context.AgreePrepared([&] {
          if (!rows_) {
            return true;
          }
          // Leave room to stage two pages. High link multiplicities can
          // still overflow this estimate and replay the uncached tail.
          const auto entries = packed_page_links_.Size() + page_links_.Size();
          return std::ranges::all_of(bins_, [&](const Bin& bin) {
            const auto rows =
                std::min(page_rows_, bin.Dimension() - bin.cached_rows);
            return !rows || bin.channels <= entries / 2 / rows;
          });
        });
        if (owner_.Dimension() >= panels_.Size() / 2 &&
            (context.MaxNodeSize() > 1 || collectively_staged_) &&
            context.Policy().transfer_bytes >= sizeof(std::uint64_t)) {
          PrepareNodeOwners<true>(context, page_metadata_bytes, allocator);
        }
      }
      return;
    }
    std::size_t words = 0;
    const auto fits = context.AgreePrepared([&] {
      if (context.NodeSize() == context.Size() &&
          panels_.Span().size_bytes() / 2 <= context.Policy().transfer_bytes) {
        return false;
      }
      for (auto& bin : bins_) {
        bin.mask_begin = words;
        words = ArraySizeAdd(
            words, ArrayMultiply(bin.Dimension(),
                                 CIPanelMaskWords(SigmaChannels(bin).size())));
      }
      return words != 0 && words <= mask_bytes / sizeof(std::uint64_t);
    });
    if (fits) {
      const auto defer = CanTrySharedPanels(context);
      context.Validate([&] {
        auto masks =
            Buffer<std::uint64_t>::CreateForOverwrite(allocator, words);
        if (!masks) {
          throw std::bad_alloc();
        }
        mask_ = std::move(masks.Value());
        if (!defer) {
          FillCachedPanelMasks();
        }
      });
      cached_masks_ready_ = !defer;
      if (context.Size() > context.NodeSize() &&
          (context.MaxNodeSize() == 1 ||
           mask_.Span().size_bytes() >= panels_.Span().size_bytes() / 2) &&
          context.Policy().transfer_bytes >= sizeof(std::uint64_t)) {
        PrepareNodeOwners(context, mask_bytes - mask_.Bytes(), allocator);
      }
      constexpr auto kPanelBatches = 4UZ;
      const auto bytes = panels_.Bytes();
      if (context.Size() > context.NodeSize() && context.MaxNodeSize() > 1 &&
          bytes <= kMaxAllocation / kPanelBatches &&
          bytes / 2 <= mask_.Bytes() / kPanelBatches) {
        Buffer<T> wider;
        if (context.AgreePrepared([&] {
              auto storage = Buffer<T>::CreateForOverwrite(
                  allocator, kPanelBatches * panels_.Size());
              if (!storage) {
                return false;
              }
              wider = std::move(storage.Value());
              return true;
            })) {
          panels_ = std::move(wider);
        }
      }
      if (context.Size() > context.NodeSize() &&
          context.Policy().transfer_bytes >= sizeof(std::uint64_t)) {
        PrepareRankPanels(context, mask_bytes - mask_.Bytes(), allocator);
      }
    }
  }

  void PreparePageStorage(std::size_t bytes, Allocator allocator) {
    const auto entry_size = packed_links_ ? sizeof(PackedLink) : sizeof(Link);
    if (bytes < entry_size || !rows_ ||
        std::ranges::none_of(
            bins_,
            [](const auto& bin) {
              return bin.cached_rows < bin.Dimension();
            })) {
      return;
    }
    if (packed_links_) {
      packed_page_links_ =
          AllocateSolverBuffer<PackedLink>(allocator, bytes / entry_size);
    } else {
      page_links_ = AllocateSolverBuffer<Link>(allocator, bytes / entry_size);
    }
  }

  void PrepareContraction(std::size_t available_bytes, Allocator allocator,
                          ExecutionContext* context = nullptr) {
    // Bound reusable integral packing by one existing intermediate panel.
    const auto capacity =
        std::min(panels_.Size() / 2, available_bytes / sizeof(T));
    auto largest = coefficients_.Size();
    for (const auto& bin : bins_) {
      const auto n = SigmaChannels(bin).size();
      if (bin.Dimension() && n <= capacity / n) {
        largest = std::max(largest, n * n);
      }
    }
    if (largest > coefficients_.Size()) {
      coefficients_ = AllocateSolverBuffer<T>(allocator, largest);
    }
    const bool ready =
        context && context->Size() > 1
            ? collectively_cached_ &&
                  (vectors_.Size() || CanTrySharedPanels(*context))
            : std::ranges::all_of(bins_, [](const Bin& bin) {
                return bin.cached_rows == bin.Dimension();
              });
    if (!ready || !rows_ || threads_ < 2 ||
        !EinsumExecutionPolicy{}.AllowsOuter()) {
      return;
    }
    // Extra workers own a bounded root slice. Only the first writes through
    // to the caller, so the reduction never requires an atomic scatter.
    const auto room =
        std::min((available_bytes -
                  std::min(available_bytes, coefficients_.Bytes())) /
                     2,
                 CachedLinkBytes() / 2) /
        sizeof(T);
    const auto panel = ArraySizeAdd(panels_.Size(), coefficients_.Size());
    const auto extent = WorkerRows();
    if (panel >= room || extent > room - panel) {
      return;
    }
    worker_roots_ = vectors_.Size()
                        ? 1UZ
                        : std::min({roots_, 2UZ, (room - panel) / extent});
    worker_stride_ = panel + worker_roots_ * extent;
    const auto workers = std::min(
        {as<std::size_t>(threads_), 1 + room / worker_stride_, rows_ / 1024});
    if (workers > 1) {
      auto buf = Buffer<T>::CreateForOverwrite(allocator,
                                               (workers - 1) * worker_stride_);
      if (buf) {
        work_ = std::move(buf.Value());
        workers_ = as<int>(workers);
      }
    }
  }

  std::size_t ProjectedWorkspaceElements(std::size_t selected) const {
    std::size_t width = 0;
    for (const auto& bin : bins_) {
      width =
          std::max(width, ArrayMultiply(std::min(bin.Dimension(), page_rows_),
                                        SigmaChannels(bin).size()));
    }
    ArrayRequire(width <= BlasCapabilities::kIntegerLimit &&
                     selected <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
    return ArrayMultiply(selected, width);
  }

  // Each selected CSF supplies a sparse column of Q. Partition by intermediate
  // page so both factors of Q are local and only the small H block is reduced.
  void ProjectInto(std::span<const std::size_t> selected, NDArray<T, 2> output,
                   std::span<T> workspace, std::size_t rank,
                   std::size_t ranks) {
    FillInto(output, T{});
    if (selected.empty()) {
      return;
    }
    std::optional<std::size_t> prepared_bin;
    for (auto& bin : bins_) {
      const auto dim = bin.Dimension();
      const auto pages = dim / page_rows_ + (dim % page_rows_ != 0);
      const auto directed = Channels(bin);
      const auto channels = SigmaChannels(bin);
      const auto mapping = SigmaIndices(bin);
      if (rank >= pages) {
        continue;
      }
      const auto project = [&](std::size_t page) {
        const auto first = page * page_rows_;
        auto count = std::min(dim - first, page_rows_);
        auto width = count * channels.size();
        auto values = workspace.first(selected.size() * width);
        std::ranges::fill(values, T{});
        // The contraction will overwrite this panel, so it can first hold
        // one structural marker per intermediate row.
        const auto row_marks =
            panels_.Span().last(panels_.Size() / 2).first(count);
        std::ranges::fill(row_marks, T{});
        for (std::size_t i = 0; i < selected.size(); ++i) {
          owner_.ForGenerators(
              selected[i], directed, *bin.middle, first, first + count,
              [&](std::size_t channel, std::size_t middle, double weight) {
                channel = mapping.empty() ? channel : mapping[channel];
                values[i * width + (middle - first) * channels.size() +
                       channel] += T(weight);
                row_marks[middle - first] = T{1};
              });
        }
        const auto active_rows =
            std::size_t(std::ranges::count(row_marks, T{1}));
        if (!active_rows) {
          return;
        }
        if (active_rows < count) {
          const auto packed_width = active_rows * channels.size();
          for (std::size_t i = 0; i < selected.size(); ++i) {
            auto dst = i * packed_width;
            for (std::size_t row = 0; row < count; ++row) {
              if (row_marks[row] == T{}) {
                continue;
              }
              const auto src = i * width + row * channels.size();
              if (dst != src) {
                std::copy_n(values.data() + src, channels.size(),
                            values.data() + dst);
              }
              dst += channels.size();
            }
          }
          count = active_rows;
          width = packed_width;
        }
        const NDArray<const T, 2> left(values, {selected.size(), width});
        for (std::size_t j = 0; j < selected.size();) {
          const auto cols = std::min(roots_, selected.size() - j);
          const NDArray<const T, 2> right(values.subspan(j * width),
                                          {cols * count, channels.size()});
          const auto product = Contract(bin, right, prepared_bin);
          const NDArray<const T, 2> flattened(
              std::span(product.data(), product.Size()), {cols, width});
          MatmulInto(left, flattened.TransposeView({1, 0}),
                     output.SliceAxis(1, NDArraySlice::Range(j, j + cols)), {},
                     T{1}, T{1});
          j += cols;
        }
      };
      // A fixed window of owner-local page numbers bounds schedule storage.
      constexpr std::size_t kWordBits =
          std::numeric_limits<std::uint64_t>::digits;
      std::array<std::uint64_t, 64> active;
      const auto local_pages = 1 + (pages - 1 - rank) / ranks;
      for (std::size_t first = 0; first < local_pages;) {
        const auto size =
            std::min(local_pages - first, active.size() * kWordBits);
        const auto first_page = rank + first * ranks;
        const auto last_page = first_page + (size - 1) * ranks;
        const auto end =
            last_page == pages - 1 ? dim : (last_page + 1) * page_rows_;
        const auto words = size / kWordBits + (size % kWordBits != 0);
        std::ranges::fill(std::span(active).first(words), std::uint64_t{0});
        for (auto row : selected) {
          owner_.ForGenerators(
              row, directed, *bin.middle, first_page * page_rows_, end,
              [&](std::size_t, std::size_t middle, double) {
                const auto offset = middle / page_rows_ - first_page;
                if (offset % ranks == 0) {
                  const auto page = offset / ranks;
                  active[page / kWordBits] |= std::uint64_t{1}
                                              << (page % kWordBits);
                }
              });
        }
        for (std::size_t i = 0; i < words; ++i) {
          for (auto bits = active[i]; bits; bits &= bits - 1) {
            const auto page = i * kWordBits + std::countr_zero(bits);
            project(first_page + page * ranks);
          }
        }
        first += size;
      }
    }
  }

  template <class Read>
  void AddInto(NDArray<T, 2> output, Read&& read, ExecutionContext* context,
               BudgetAllocator<true>& budget) {
    if (!output.shape()[1] || !electrons_ || !owner_.Dimension()) {
      return;
    }
    if (vectors_.Size()) {
      ArrayRequire(context && context->Size() > 1, ArrayErrorCode::kLayout);
      const auto d = owner_.Dimension();
      auto x = vectors_.Span().first(d), y = vectors_.Span().last(d);
      for (auto col = 0UZ; col < output.shape()[1]; ++col) {
        context->Sum(x, [&] {
          std::ranges::fill(x, T{});
          for (auto i = 0UZ; i < rows_; ++i) {
            x[first_ + i] = read(i, col);
          }
        });
        auto get = [&](auto i, auto) { return x[i]; };
        context->Sum(y, [&] {
          std::ranges::fill(y, T{});
          AddLocal(NDArray<T, 2>(y, {d, 1}), get);
        });
        for (auto i = 0UZ; i < rows_; ++i) {
          output.At({i, col}) += y[first_ + i];
        }
      }
    } else if (context && context->Size() > 1) {
      AddDenseInto<true>(output, read, context, budget);
    } else if (workers_ > 1) {
      AddLocal(output, read);
    } else {
      AddDenseInto<false>(output, read, nullptr, budget);
    }
  }

 private:
  template <class U>
  static bool TryBuffer(Allocator allocator, Buffer<U>& storage,
                        std::size_t size) {
    auto trial = Buffer<U>::CreateForOverwrite(allocator, size);
    if (trial) {
      storage = std::move(trial.Value());
    }
    return bool(trial);
  }

  // In C1 the middle and owner spaces coincide and E_pq^T = E_qp in
  // the real CSF basis. Transpose the graph once to own complete middle
  // rows. Keep the original directional links for density contractions.
  bool PrepareMiddleRows(ExecutionContext& context, std::size_t bytes,
                         Allocator allocator) {
    const auto d = owner_.Dimension(), n = weight_codes_.Size();
    if (!context.AgreePrepared([&] {
          const auto fixed =
              (rows_ + 1) * sizeof(std::uint32_t) + 2 * d * sizeof(T);
          if (!n || !rows_ || std::bit_width(d - 1) + channel_shift_ > 32 ||
              bytes < fixed || n > (bytes - fixed) / kSharedWeightLinkBytes) {
            return false;
          }
          return TryBuffer(allocator, vectors_, 2 * d) &&
                 TryBuffer(allocator, middle_offsets_, rows_ + 1) &&
                 TryBuffer(allocator, middle_addresses_, n) &&
                 TryBuffer(allocator, middle_codes_, n);
        })) {
      vectors_ = {};
      middle_offsets_ = {};
      middle_addresses_ = {};
      middle_codes_ = {};
      return false;
    }
    auto* offsets = middle_offsets_.Data();
    std::ranges::fill(middle_offsets_.Span(), 0U);
    for (const auto x : shared_addresses_.Span()) {
      ++offsets[x >> channel_shift_];
    }
    for (auto i = 1UZ; i <= rows_; ++i) {
      offsets[i] += offsets[i - 1];
    }
    // These links are sigma-only. Encode an unordered pair once here.
    const auto folded = SigmaIndices(bins_[0]);
    for (auto i = d; i-- > 0;) {
      for (auto j = cache_offsets_.Data()[i + 1];
           j-- > cache_offsets_.Data()[i];) {
        const auto x = shared_addresses_.Data()[j];
        const auto channel = x & channel_mask_;
        const auto [p, q] = channels_.Data()[channel];
        const auto reverse =
            folded.empty() ? q * one_.shape()[0] + p : folded[channel];
        const auto slot = --offsets[x >> channel_shift_];
        middle_addresses_.Data()[slot] =
            as<std::uint32_t>((i << channel_shift_) | reverse);
        middle_codes_.Data()[slot] = weight_codes_.Data()[j];
      }
    }
    return true;
  }

  std::size_t WorkerRows() const {
    return vectors_.Size() ? owner_.Dimension() : rows_;
  }

  std::span<T> WorkerStorage(int id) {
    return work_.Span().subspan(as<std::size_t>(id - 1) * worker_stride_,
                                worker_stride_);
  }

  std::span<T> WorkerPanels(int id) {
    return id ? WorkerStorage(id).subspan(WorkerRows() * worker_roots_,
                                          panels_.Size())
              : panels_.Span();
  }

  std::span<T> WorkerCoefficients(int id) {
    return id ? WorkerStorage(id).last(coefficients_.Size())
              : coefficients_.Span();
  }

  NDArray<T, 2> WorkerOutput(int id, std::size_t roots) {
    const auto rows = WorkerRows();
    return ArrayColumnMatrix(WorkerStorage(id).first(rows * roots), rows,
                             roots);
  }

  void MergeWorkers(int used, NDArray<T, 2> target) {
    if (used < 2) {
      return;
    }
    ForEachWorker(used, [&](int id, int team) {
      const auto rows = target.shape()[0];
      auto chunk = NDArraySlice::Range(PartitionOffset(rows, team, id),
                                       PartitionOffset(rows, team, id + 1));
      for (int i = 1; i < used; ++i) {
        CopyInto(WorkerOutput(i, target.shape()[1]).SliceAxis(0, chunk),
                 target.SliceAxis(0, chunk), T{1}, T{1});
      }
    });
  }

  template <class Read>
  void AddLocal(NDArray<T, 2> output, Read& read) {
    const auto half = panels_.Size() / 2;
    for (auto root = 0UZ; root < output.shape()[1];) {
      const auto roots = std::min(worker_roots_, output.shape()[1] - root);
      const auto target =
          output.SliceAxis(1, NDArraySlice::Range(root, root + roots));
      int used = 1;
      ForEachWorker(workers_, [&](int id, int team) {
        const BlasThreadScope scope(1);
        if (!id) {
          used = team;
        }
        auto y = id ? WorkerOutput(id, roots) : target;
        if (id) {
          FillInto(y, T{});
        }
        auto buf = WorkerPanels(id);
        const auto coeff = WorkerCoefficients(id);
        std::optional<std::size_t> prepared;
        for (auto group = 0UZ; group < bins_.size(); ++group) {
          auto& bin = bins_[group];
          if (!bin.Dimension()) {
            continue;
          }
          const auto width = SigmaChannels(bin).size();
          const auto block = std::min(half / width / roots,
                                      BlasCapabilities::kIntegerLimit / roots);
          const auto dimension = vectors_.Size() ? rows_ : bin.Dimension();
          for (auto first = as<std::size_t>(id) * block; first < dimension;
               first += as<std::size_t>(team) * block) {
            const auto count = std::min(block, dimension - first);
            const auto links =
                vectors_.Size()
                    ? LinkPage{{},
                               first + count,
                               {},
                               middle_offsets_.Span().subspan(first, count + 1),
                               first,
                               true}
                    : CachedPage(bin, first, first + count);
            const auto values = buf.first(count * roots * width);
            Gather<true>(
                bin, first, count, roots, values,
                [&](auto i, auto j) { return read(i, root + j); }, links);
            const NDArray<const T, 2> a(values, {count * roots, width});
            auto result = Contract(bin, a, prepared, buf, coeff);
            ScatterPanel({group, first, count}, links, result.data(), y, 0,
                         roots);
          }
        }
      });
      MergeWorkers(used, target);
      root += roots;
    }
  }

  template <bool distributed, class Read>
  void AddDenseInto(NDArray<T, 2> output, Read& read, ExecutionContext* context,
                    [[maybe_unused]] BudgetAllocator<true>& budget) {
    const auto root_tile = std::min(roots_, output.shape()[1]);
    const bool combine = distributed
                             ? collectively_cached_
                             : std::ranges::all_of(bins_, [](const auto& bin) {
                                 return bin.cached_rows == bin.Dimension();
                               });
    const auto buffer = panels_.Span().first(panels_.Size() / 2);
    const bool cross_node =
        distributed && context->NodeSize() != context->Size();
    const bool network_paging =
        cross_node && !combine && owner_.Dimension() >= buffer.size();
    const bool grouped_paging = network_paging && context->MaxNodeSize() > 1;
    const bool batch_paging = network_paging && collectively_staged_;
    const auto transfer =
        cross_node && combine
            ? as<std::size_t>(
                  ArrayMpiCount(context->Policy().transfer_bytes / sizeof(T)))
            : 0;
    const auto gather = [&](const Page& page, std::size_t root,
                            std::size_t roots, std::span<T> values,
                            LinkPage links) {
      Gather<true>(
          bins_[page.group], page.first, page.count, roots, values,
          [&](auto row, auto j) { return read(row, root + j); }, links);
    };
    const auto run = [&]<PanelTransport transport>() {
      std::size_t group = 0, first = 0;
      // Cached masks let a one-rank node batch fill the work panel before
      // MPI splits its packed payload into transfer slices.
      const bool packed_flat =
          cross_node && context->MaxNodeSize() == 1 && cached_masks_ready_;
      const auto capacity = combine && cross_node &&
                                    transport == PanelTransport::kFlat &&
                                    !packed_flat
                                ? std::min(buffer.size(), transfer)
                                : buffer.size();
      const auto next = [&]() -> std::optional<Page> {
        while (group < bins_.size() && first == bins_[group].Dimension()) {
          ++group;
          first = 0;
        }
        if (group == bins_.size()) {
          return std::nullopt;
        }
        const auto& bin = bins_[group];
        const auto width = SigmaChannels(bin).size();
        auto panel_rows = page_rows_;
        if (combine) {
          // Reuse idle root lanes while keeping the cache's page size fixed.
          panel_rows =
              std::max(panel_rows,
                       std::min(capacity / width / root_tile,
                                BlasCapabilities::kIntegerLimit / root_tile));
        } else if (batch_paging) {
          const auto room =
              std::min(capacity / (root_tile * width),
                       BlasCapabilities::kIntegerLimit / root_tile);
          if (room > panel_rows) {
            panel_rows += std::min(panel_rows, room - panel_rows);
          }
        }
        const auto count = std::min(panel_rows, bin.Dimension() - first);
        const Page page{group, first, count};
        first += count;
        return page;
      };
      return AddPagesInto<transport>(
          output, distributed ? context : nullptr, next, gather,
          grouped_paging || batch_paging ||
              (combine && (cross_node || mask_.Size())));
    };
    if constexpr (distributed) {
      if (replay_packets_.Size() && TryReplay(output, *context, read)) {
        return;
      }
      if (rank_masks_.Size() &&
          run.template operator()<PanelTransport::kRankGather>()) {
        return;
      }
      // Amortize communicator setup over a substantial resident DRT.
      if (grouped_paging ||
          (cross_node && context->MaxNodeSize() > 1 &&
           mask_.Span().size_bytes() >= buffer.size_bytes())) {
        run.template operator()<PanelTransport::kGrouped>();
        return;
      }
#if defined(AUTOQC_USE_MPI)
      if (combine && CanTrySharedPanels(*context)) {
        constexpr auto kMaximumSharedPanels = 8UZ;
        const auto maximum =
            std::min(kMaximumSharedPanels, kMaxAllocation / buffer.size());
        for (auto panels = std::bit_floor(maximum); panels; panels /= 2) {
          if (AddSharedRanges(output, *context, budget, gather, panels,
                              buffer.size(), root_tile)) {
            return;
          }
        }
        // The flat fallback can reuse its reserved masks across applications.
        if (mask_.Size() && !cached_masks_ready_) {
          context->Validate([&] { FillCachedPanelMasks(); });
          cached_masks_ready_ = true;
        }
      }
#endif
    }
    run.template operator()<PanelTransport::kFlat>();
  }

 public:
  bool PreferSparse(std::size_t entries, ExecutionContext* context) const {
    const bool candidate = entries <= std::min(64UZ, owner_.Dimension());
    return context && context->Size() > 1
               ? context->AgreePrepared([&] { return candidate; })
               : candidate;
  }

  void AddSparseInto(NDArray<T, 2> output, std::span<const std::size_t> offsets,
                     std::span<const std::size_t> rows,
                     std::span<const T> coefficients,
                     ExecutionContext* context) {
    if (!output.shape()[1] || !electrons_ || !owner_.Dimension()) {
      return;
    }
    std::array<T, 512> reached;
    const bool distributed = context && context->Size() > 1;
    for (std::size_t group = 0; group < bins_.size(); ++group) {
      auto& bin = bins_[group];
      const auto dim = bin.Dimension();
      const auto channels = Channels(bin);
      const auto width = SigmaChannels(bin).size();
      const auto mapping = SigmaIndices(bin);
      const auto pages = dim / page_rows_ + (dim % page_rows_ != 0);
      for (std::size_t first = 0; first < pages;) {
        const auto count = std::min(reached.size(), pages - first);
        const auto end = first + count;
        const auto limit = end == pages ? dim : end * page_rows_;
        auto marked = std::span(reached).first(count);
        const auto mark = [&] {
          std::ranges::fill(marked, T{});
          for (const auto row : rows) {
            owner_.ForGenerators(first_ + row, channels, *bin.middle,
                                 first * page_rows_, limit,
                                 [&](std::size_t, std::size_t middle, double) {
                                   marked[middle / page_rows_ - first] = T{1};
                                 });
          }
        };
        if (distributed) {
          context->Sum(marked, mark);
        } else {
          mark();
        }
        auto page_index = std::size_t{0};
        const auto next = [&]() -> std::optional<Page> {
          while (page_index < marked.size() && marked[page_index] == T{}) {
            ++page_index;
          }
          if (page_index == marked.size()) {
            return std::nullopt;
          }
          const auto begin = (first + page_index++) * page_rows_;
          return Page{group, begin, std::min(page_rows_, dim - begin)};
        };
        AddPagesInto(
            output, context, next,
            [&](const Page& page, std::size_t root, std::size_t roots,
                std::span<T> values, LinkPage) {
              std::ranges::fill(values, T{});
              for (std::size_t j = 0; j < roots; ++j) {
                for (auto i = offsets[root + j]; i < offsets[root + j + 1];
                     ++i) {
                  owner_.ForGenerators(
                      first_ + rows[i], channels, *bin.middle, page.first,
                      page.first + page.count,
                      [&](std::size_t channel, std::size_t middle,
                          double weight) {
                        const auto lane = (middle - page.first) * roots + j;
                        const auto pair =
                            mapping.empty() ? channel : mapping[channel];
                        values[lane * width + pair] +=
                            T(weight) * coefficients[i];
                      });
                }
              }
            });
        first = end;
      }
    }
  }

  void SpinFreeRDMInto(NDArray<const T, 1> bra, CISpinGraphSigma& right_graph,
                       NDArray<const T, 1> ket, NDArray<T, 2> one,
                       NDArray<T, 4> two, ExecutionContext* context, int root,
                       bool share_panel) {
    if (context && context->Size() > 1 &&
        context->NodeSize() != context->Size()) {
      SpinFreeDensity<true>(bra, right_graph, ket, one, two, context, root,
                            share_panel);
    } else {
      SpinFreeDensity<false>(bra, right_graph, ket, one, two, context, root,
                             share_panel);
    }
  }

 private:
  enum class PanelTransport : std::uint8_t { kFlat, kGrouped, kRankGather };

  bool CanTrySharedPanels(const ExecutionContext& context) const {
    return context.NodeSize() == context.Size() &&
           owner_.Dimension() > panels_.Size() / 2;
  }

  template <bool paged = false>
  void PrepareNodeOwners(ExecutionContext& context, std::size_t bytes,
                         Allocator allocator) {
    Buffer<std::uint64_t> tags;
    const auto ready = context.AgreePrepared([&] {
      auto count = 0UZ;
      auto words = 0UZ;
      for (auto& bin : bins_) {
        bin.owner_begin = count;
        const auto dim = bin.Dimension();
        if constexpr (paged) {
          count =
              ArraySizeAdd(count, dim / page_rows_ + (dim % page_rows_ != 0));
          const auto base = std::min(page_rows_, dim);
          const auto rows =
              collectively_staged_ ? base + std::min(base, dim - base) : base;
          words = std::max(
              words,
              ArrayMultiply(rows, CIPanelMaskWords(SigmaChannels(bin).size())));
        } else {
          count = ArraySizeAdd(count, dim);
        }
      }
      if (words > bytes / sizeof(std::uint64_t) ||
          count > (bytes - words * sizeof(std::uint64_t)) /
                      (sizeof(std::uint64_t) + sizeof(PanelOwnership))) {
        return false;
      }
      auto workspace =
          Buffer<std::uint64_t>::CreateForOverwrite(allocator, count);
      auto owners =
          Buffer<PanelOwnership>::CreateForOverwrite(allocator, count);
      if (!workspace || !owners) {
        return false;
      }
      if constexpr (paged) {
        auto masks =
            Buffer<std::uint64_t>::CreateForOverwrite(allocator, words);
        if (!masks) {
          return false;
        }
        paged_masks_ = std::move(masks.Value());
      }
      tags = std::move(workspace.Value());
      node_owners_ = std::move(owners.Value());
      return true;
    });
    const auto mark = [&](std::span<std::uint64_t> entries, std::uint64_t tag) {
      if (!rows_) {
        return;
      }
      for (auto& bin : bins_) {
        if constexpr (paged) {
          auto pos = bin.owner_begin;
          for (auto first = 0UZ; first < bin.Dimension(); ++pos) {
            const auto end =
                first + std::min(page_rows_, bin.Dimension() - first);
            if (HasPageLinks(bin, first, end)) {
              entries[pos] = tag;
            }
            first = end;
          }
          continue;
        }
        if (bin.cache_begin == bin.cache_end) {
          continue;
        }
        const auto marks = entries.subspan(bin.owner_begin, bin.Dimension());
        if (cache_offsets_.Size()) {
          const auto offsets =
              cache_offsets_.Span().subspan(bin.offset_begin, marks.size() + 1);
          for (auto i = 0UZ; i < marks.size(); ++i) {
            if (offsets[i] != offsets[i + 1]) {
              marks[i] = tag;
            }
          }
        } else {
          Visit(bin, 0, marks.size(),
                [&](Link link) { marks[link.middle] = tag; });
        }
      }
    };
    if (!ready || !context.ResolvePanelOwnership(tags.Span(),
                                                 node_owners_.Span(), mark)) {
      node_owners_ = {};
      paged_masks_ = {};
    }
  }

  void PrepareRankPanels(ExecutionContext& context, std::size_t cache_bytes,
                         Allocator allocator) {
    using Packet = OwnerPreparedPanel<T>;
    const auto ranks = as<std::size_t>(context.Size());
    Buffer<std::uint64_t> masks, metadata;
    Buffer<int> layout;
    Buffer<T> payload;
    if (!context.AgreePrepared([&] {
          if (node_owners_.Bytes() > cache_bytes ||
              mask_.Bytes() > (cache_bytes - node_owners_.Bytes()) / ranks ||
              panels_.Bytes() / 2 > kMaxAllocation / ranks) {
            return false;
          }
          auto support = Buffer<std::uint64_t>::CreateForOverwrite(
              allocator, ranks * mask_.Size());
          auto counts = Buffer<std::uint64_t>::CreateForOverwrite(
              allocator, ranks * Packet::kMetadataWords);
          auto offsets = Buffer<int>::CreateForOverwrite(
              allocator, ranks * Packet::kLayoutWords);
          auto values = Buffer<T>::CreateForOverwrite(
              allocator, ranks * (panels_.Size() / 2));
          if (!support || !counts || !offsets || !values) {
            return false;
          }
          masks = std::move(support.Value());
          metadata = std::move(counts.Value());
          layout = std::move(offsets.Value());
          payload = std::move(values.Value());
          return true;
        })) {
      return;
    }
    // The owner gather requires contiguous rank groups on each node.
    if (!context.TryGatherOwnedPreparedPanels<T>(
            metadata.Span(), layout.Span(),
            []() -> std::optional<Packet> { return std::nullopt; })) {
      return;
    }
    auto own = masks.Span().subspan(
        as<std::size_t>(context.Rank()) * mask_.Size(), mask_.Size());
    context.Validate([&] {
      std::ranges::fill(own, std::uint64_t{});
      for (auto& bin : bins_) {
        const auto words = CIPanelMaskWords(SigmaChannels(bin).size());
        const auto mapping = SigmaIndices(bin);
        Visit(bin, 0, bin.Dimension(), [&](Link link) {
          const auto c = mapping.empty() ? link.channel : mapping[link.channel];
          own[bin.mask_begin + link.middle * words + c / 64] |= std::uint64_t{1}
                                                                << (c % 64);
        });
      }
    });
    for (int rank = 0; rank < context.Size(); ++rank) {
      context.Broadcast(masks.Span().subspan(
                            as<std::size_t>(rank) * mask_.Size(), mask_.Size()),
                        rank);
    }
    if (!context.AgreePrepared([&] {
          // Each supported rank partial occupies one entry. Charge duplicate
          // contributions and node-private rows against the packed reduction.
          auto outgoing = 0UZ;
          const auto first = context.Rank() - context.NodeRank();
          for (auto rank = first; rank < first + context.NodeSize(); ++rank) {
            for (auto bits : masks.Span().subspan(
                     as<std::size_t>(rank) * mask_.Size(), mask_.Size())) {
              outgoing += std::popcount(bits);
            }
          }
          auto shared = 0UZ;
          for (const auto& bin : bins_) {
            const auto words = CIPanelMaskWords(SigmaChannels(bin).size());
            for (auto row = 0UZ; row < bin.Dimension(); ++row) {
              if (node_owners_.Size() &&
                  node_owners_.Data()[bin.owner_begin + row] !=
                      PanelOwnership::kShared) {
                continue;
              }
              const auto begin = bin.mask_begin + row * words;
              for (auto bits : mask_.Span().subspan(begin, words)) {
                shared += std::popcount(bits);
              }
            }
          }
          return outgoing < shared;
        })) {
      return;
    }
    rank_masks_ = std::move(masks);
    rank_metadata_ = std::move(metadata);
    rank_layout_ = std::move(layout);
    rank_panel_ = std::move(payload);
    const auto used = node_owners_.Bytes() + rank_masks_.Bytes() +
                      rank_metadata_.Bytes() + rank_layout_.Bytes() +
                      rank_panel_.Bytes();
    PrepareReplay(context, cache_bytes - std::min(used, cache_bytes),
                  allocator);
  }

  struct ReplayPacket {
    Page page;
    std::size_t local_first, outgoing_first, outgoing_count, values, row_first;
  };
  // Row offsets delimit links with a packed coefficient/channel and an exact
  // weight code. The code identifies the source rank's weight table.
  static constexpr auto kReplayWeightTable = 2 * kWeightSlots;
  static constexpr auto kReplayRanks =
      (std::size_t{1} << 16) / kReplayWeightTable;

  void PrepareReplay(ExecutionContext& context, std::size_t cache_bytes,
                     Allocator allocator) {
    // Exchange each needed coefficient once per group of intermediate rows.
    constexpr auto width = 12'288UZ;
    const auto ranks = as<std::size_t>(context.Size());
    const auto local = as<std::size_t>(context.Rank());
    if (!context.AgreePrepared([&] {
          constexpr auto kMaxAddress =
              std::numeric_limits<std::uint32_t>::max();
          return ranks <= kReplayRanks && (!rows_ || weight_codes_.Size()) &&
                 owner_.Dimension() <= kMaxAddress &&
                 cache_bytes / kSharedWeightLinkBytes >= weight_codes_.Size();
        })) {
      return;
    }
    auto n = 0UZ;
    for (const auto& bin : bins_) {
      n += bin.Dimension() / width + (bin.Dimension() % width != 0);
    }
    Buffer<ReplayPacket> packets;
    Buffer<std::uint64_t> info;
    Buffer<std::uint32_t> marks;
    if (!context.AgreePrepared([&] {
          return sizeof(ReplayPacket) * n +
                         2 * sizeof(std::uint64_t) * n * ranks +
                         sizeof(std::uint32_t) * rows_ <=
                     cache_bytes &&
                 TryBuffer(allocator, packets, n) &&
                 TryBuffer(allocator, info, 2 * n * ranks) &&
                 TryBuffer(allocator, marks, rows_);
        })) {
      return;
    }
    const auto info_r = [&](std::size_t rank) {
      return info.Span().subspan(rank * 2 * n, 2 * n);
    };
    const auto links_r = [&](std::size_t pi, std::size_t rank) {
      return std::size_t(info_r(rank)[2 * pi]);
    };
    const auto rows_r = [&](std::size_t pi, std::size_t rank) {
      return std::size_t(info_r(rank)[2 * pi + 1]);
    };
    // Replay is built from complete indexed pages and their exact weight codes.
    const auto visit_codes = [&](const Page& page, auto&& visit) {
      const auto& bin = bins_[page.group];
      if (!rows_ || bin.cache_begin == bin.cache_end) {
        return;
      }
      const auto mapping = SigmaIndices(bin);
      const auto offsets = cache_offsets_.Span().subspan(
          bin.offset_begin + page.first, page.count + 1);
      for (auto i = 0UZ; i < page.count; ++i) {
        for (auto j = offsets[i]; j < offsets[i + 1]; ++j) {
          const auto address = shared_addresses_.Data()[j];
          const auto channel = address & channel_mask_;
          const auto packed_ch = mapping.empty() ? channel : mapping[channel];
          visit(packed_ch, address >> channel_shift_, weight_codes_.Data()[j]);
        }
      }
    };
    constexpr auto kUnseen = std::numeric_limits<std::uint32_t>::max();
    context.Validate([&] {
      auto pi = 0UZ;
      std::ranges::fill(marks.Span(), kUnseen);
      for (auto g = 0UZ; g < bins_.size(); ++g) {
        for (auto row = 0UZ; row < bins_[g].Dimension();) {
          const auto count = std::min(width, bins_[g].Dimension() - row);
          const Page panel{g, row, count};
          auto link_count = 0UZ, unique = 0UZ;
          visit_codes(panel, [&](auto, auto address, auto) {
            ++link_count;
            auto& hit = marks.Data()[address];
            if (hit != pi) {
              hit = as<std::uint32_t>(pi);
              ++unique;
            }
          });
          ArrayRequire(pi < kUnseen, ArrayErrorCode::kOverflow);
          packets.Data()[pi].page = panel;
          info_r(local)[2 * pi] = link_count;
          info_r(local)[2 * pi + 1] = unique;
          ++pi;
          row += count;
        }
      }
    });
    for (auto rank = 0UZ; rank < ranks; ++rank) {
      context.Broadcast(info_r(rank), as<int>(rank));
    }
    Buffer<std::uint32_t> links, offsets;
    Buffer<std::uint16_t> codes;
    Buffer<std::uint32_t> local_rows;
    Buffer<T> values;
    Buffer<double> weights;
    auto max_values = 0UZ, row_total = 0UZ, unique_total = 0UZ;
    auto offset_stride = 0UZ;
    std::array<std::size_t, kReplayRanks + 1> bounds{};
    if (!context.AgreePrepared([&] {
          for (auto pi = 0UZ; pi < n; ++pi) {
            auto& packet = packets.Data()[pi];
            packet.local_first = row_total;
            packet.row_first = offset_stride;
            offset_stride = ArraySizeAdd(offset_stride, packet.page.count);
            packet.outgoing_count = rows_r(pi, local);
            packet.values = 0;
            for (auto rank = 0UZ; rank < ranks; ++rank) {
              if (rank == local) {
                packet.outgoing_first = packet.values;
              }
              packet.values += rows_r(pi, rank);
              bounds[rank + 1] =
                  ArraySizeAdd(bounds[rank + 1], links_r(pi, rank));
            }
            row_total = ArraySizeAdd(row_total, packet.outgoing_count);
            unique_total = ArraySizeAdd(unique_total, packet.values);
            const auto channels =
                SigmaChannels(bins_[packet.page.group]).size();
            const auto shift = channels ? std::bit_width(channels - 1) : 0;
            using Address = std::numeric_limits<std::uint32_t>;
            if (packet.values >= owner_.Dimension() ||
                shift >= Address::digits ||
                packet.values > (Address::max() >> shift)) {
              return false;
            }
            max_values = std::max(max_values, packet.values);
          }
          auto channels = 0UZ;
          for (auto bits : rank_masks_.Span()) {
            channels += std::popcount(bits);
          }
          for (auto rank = 0UZ; rank < ranks; ++rank) {
            bounds[rank + 1] = ArraySizeAdd(bounds[rank + 1], bounds[rank]);
          }
          const auto link_total = bounds[ranks];
          // Require twofold payload savings before duplicating graph links.
          if (unique_total > channels / 2 ||
              link_total > std::numeric_limits<std::uint32_t>::max()) {
            return false;
          }
          const auto value_count = ArrayMultiply(max_values, roots_);
          auto bytes = packets.Bytes() + info.Bytes() + marks.Bytes();
          // Each rank's row offsets include a terminal entry.
          offset_stride = ArraySizeAdd(offset_stride, 1);
          const auto offset_count = ArrayMultiply(offset_stride, ranks);
          for (auto size : {ArrayMultiply(link_total, kSharedWeightLinkBytes),
                            ArrayMultiply(offset_count, sizeof(std::uint32_t)),
                            ArrayMultiply(row_total, sizeof(std::uint32_t)),
                            ArrayMultiply(value_count, sizeof(T)),
                            ranks * kReplayWeightTable * sizeof(double)}) {
            bytes = ArraySizeAdd(bytes, size);
          }
          return bytes <= cache_bytes &&
                 TryBuffer(allocator, links, link_total) &&
                 TryBuffer(allocator, codes, link_total) &&
                 TryBuffer(allocator, offsets, offset_count) &&
                 TryBuffer(allocator, local_rows, row_total) &&
                 TryBuffer(allocator, values, value_count) &&
                 TryBuffer(allocator, weights, ranks * kReplayWeightTable);
        })) {
      return;
    }
    const auto rank_offsets = [&](std::size_t rank) {
      return offsets.Span().subspan(rank * offset_stride, offset_stride);
    };
    const auto own_weights =
        weights.Span().subspan(local * kReplayWeightTable, kReplayWeightTable);
    if (rows_) {
      std::ranges::copy(weights_.Span(), own_weights.begin());
    } else {
      std::ranges::fill(own_weights, 0.);
    }
    for (auto rank = 0UZ; rank < ranks; ++rank) {
      context.Broadcast(
          weights.Span().subspan(rank * kReplayWeightTable, kReplayWeightTable),
          as<int>(rank));
    }
    context.Validate([&] {
      std::ranges::fill(marks.Span(), kUnseen);
      const auto own_offsets = rank_offsets(local);
      auto index = bounds[local];
      own_offsets.front() = as<std::uint32_t>(index);
      for (auto pi = 0UZ; pi < n; ++pi) {
        const auto& packet = packets.Data()[pi];
        const auto& page = packet.page;
        const auto& bin = bins_[page.group];
        const auto channels = SigmaChannels(bin).size();
        const auto shift = channels ? std::bit_width(channels - 1) : 0;
        const auto end_rows =
            own_offsets.subspan(packet.row_first + 1, page.count);
        const auto first = index;
        if (rows_ && bin.cache_begin != bin.cache_end) {
          const auto original = cache_offsets_.Span().subspan(
              bin.offset_begin + page.first, page.count + 1);
          for (auto i = 0UZ; i < page.count; ++i) {
            end_rows[i] =
                as<std::uint32_t>(first + original[i + 1] - original[0]);
          }
        } else {
          std::ranges::fill(end_rows, as<std::uint32_t>(first));
        }
        auto unique = 0UZ;
        ArrayRequire(links_r(pi, local) == end_rows.back() - first);
        visit_codes(page, [&](auto channel, auto address, auto code) {
          auto& mark = marks.Data()[address];
          if (mark == kUnseen) {
            mark = as<std::uint32_t>(packet.outgoing_first + unique);
            local_rows.Data()[packet.local_first + unique++] = address;
          }
          links.Data()[index] = (mark << shift) | as<std::uint32_t>(channel);
          codes.Data()[index++] =
              as<std::uint16_t>(local * kReplayWeightTable + code);
        });
        ArrayRequire(index == end_rows.back() &&
                     unique == packet.outgoing_count);
        for (auto j = 0UZ; j < unique; ++j) {
          marks.Data()[local_rows.Data()[packet.local_first + j]] = kUnseen;
        }
      }
      ArrayRequire(index == bounds[local + 1]);
    });
    for (auto rank = 0UZ; rank < ranks; ++rank) {
      const auto first = bounds[rank];
      const auto count = bounds[rank + 1] - first;
      context.Broadcast(rank_offsets(rank), as<int>(rank));
      context.Broadcast(links.Span().subspan(first, count), as<int>(rank));
      context.Broadcast(codes.Span().subspan(first, count), as<int>(rank));
    }
    replay_offset_stride_ = offset_stride;
    replay_codes_ = std::move(codes);
    replay_packets_ = std::move(packets);
    replay_links_ = std::move(links);
    replay_offsets_ = std::move(offsets);
    replay_rows_ = std::move(local_rows);
    replay_values_ = std::move(values);
    replay_weights_ = std::move(weights);
  }

  template <class Read>
  bool TryReplay(NDArray<T, 2> output, ExecutionContext& context,
                 const Read& read) {
    const auto ranks = as<std::size_t>(context.Size());
    const auto workspace = panels_.Span().first(panels_.Size() / 2);
    auto index = 0UZ, root = 0UZ, roots = 0UZ;
    std::optional<std::size_t> prepared_bin;
    const auto produce = [&]() -> std::optional<OwnerPreparedPanel<T>> {
      if (roots) {
        const auto& release = replay_packets_.Data()[index];
        const auto [group, first, count] = release.page;
        auto& bin = bins_[group];
        const auto channels = SigmaChannels(bin).size();
        if (rows_ && bin.cache_begin != bin.cache_end) {
          const auto shift = std::bit_width(channels - 1);
          const auto channel_mask = (std::size_t{1} << shift) - 1;
          const auto rows_per_panel = workspace.size() / (roots * channels);
          ArrayRequire(rows_per_panel != 0);
          for (auto offset = 0UZ; offset < count;) {
            const auto live = std::min(rows_per_panel, count - offset);
            const auto values = workspace.first(live * roots * channels);
            std::ranges::fill(values, T{});
            const auto local_rows = cache_offsets_.Span().subspan(
                bin.offset_begin + first + offset, live + 1);
            const auto accumulate = [&]<std::size_t width>(std::size_t nr) {
              const auto nroots = width ? width : nr;
              for (auto rank = 0UZ; rank < ranks; ++rank) {
                const auto offsets = replay_offsets_.Span().subspan(
                    rank * replay_offset_stride_ + release.row_first + offset,
                    live + 1);
                for (auto row = 0UZ; row < live; ++row) {
                  if (local_rows[row] == local_rows[row + 1]) {
                    continue;
                  }
                  const auto output_offset = row * nroots * channels;
                  for (auto it = offsets[row]; it < offsets[row + 1]; ++it) {
                    const auto address = std::size_t(replay_links_.Data()[it]);
                    const auto out = output_offset + (address & channel_mask);
                    const auto weight =
                        T(replay_weights_.Data()[replay_codes_.Data()[it]]);
                    const auto in = (address >> shift) * nroots;
                    for (auto j = 0UZ; j < nroots; ++j) {
                      values[out + j * channels] +=
                          weight * replay_values_.Data()[in + j];
                    }
                  }
                }
              }
            };
            if (roots == 2) {
              accumulate.template operator()<2>(roots);
            } else if (roots == 1) {
              accumulate.template operator()<1>(roots);
            } else {
              accumulate.template operator()<0>(roots);
            }
            const auto contraction = Contract(
                bin, NDArray<const T, 2>(values, {live * roots, channels}),
                prepared_bin);
            const Page page{group, first + offset, live};
            const auto links = PreparePage(bin, page.first, page.first + live);
            ScatterPanel(page, links, contraction.data(), output, root, roots);
            offset += live;
          }
        }
        root += roots;
        if (root == output.shape()[1]) {
          root = 0;
          ++index;
        }
      }
      if (index == replay_packets_.Size()) {
        return std::nullopt;
      }
      roots = std::min(roots_, output.shape()[1] - root);
      const auto& packet = replay_packets_.Data()[index];
      const auto first = packet.outgoing_first * roots;
      const auto send = replay_rows_.Span().subspan(packet.local_first,
                                                    packet.outgoing_count);
      for (auto i = 0UZ; i < send.size(); ++i) {
        for (auto j = 0UZ; j < roots; ++j) {
          replay_values_.Data()[first + i * roots + j] =
              read(send[i], root + j);
        }
      }
      return OwnerPreparedPanel<T>{
          replay_values_.Span().first(packet.values * roots), first,
          packet.outgoing_count * roots};
    };
    return context.TryGatherOwnedPreparedPanels<T>(
        rank_metadata_.Span(), rank_layout_.Span(), produce);
  }

  bool HasPageLinks(Bin& bin, std::size_t first, std::size_t end) {
    const auto ready = std::min(end, bin.cached_rows);
    if (first < ready) {
      const auto links = CachedPage(bin, first, ready);
      if (!links.ready.empty() || !links.packed.empty() ||
          (!links.offsets.empty() &&
           links.offsets.front() != links.offsets.back())) {
        return true;
      }
      first = ready;
    }
    return first < end &&
           !Enumerate(bin, first, end, [](Link) { return false; });
  }

  template <bool compact_panels>
  void SpinFreeDensity(NDArray<const T, 1> bra, CISpinGraphSigma& right_graph,
                       NDArray<const T, 1> ket, NDArray<T, 2> one,
                       NDArray<T, 4> two, ExecutionContext* context, int root,
                       bool share_panel) {
    const bool distributed = context && context->Size() > 1;
    const bool owns = !context || context->Rank() == root;
    const auto width = std::min(page_rows_, right_graph.page_rows_);
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      auto& l = bins_[g];
      const auto irrep = Abelian::Product(irrep_, g);
      auto& r =
          right_graph
              .bins_[Abelian::Product(Group::Dual(right_graph.irrep_), irrep)];
      const bool shared_support = &l == &r;
      const auto dimension = l.Dimension();
      if (!dimension || !l.channels || !r.channels) {
        continue;
      }
      const auto channels =
          share_panel ? l.channels : ArraySizeAdd(l.channels, r.channels);
      const auto mask_channels = shared_support ? l.channels : channels;
      auto panel_storage = panels_.Span();
      const auto base_rows = std::min(width, dimension);
      const auto packet_elements = base_rows * channels;
      auto available = panel_storage.size() - packet_elements;
      if constexpr (compact_panels) {
        const auto mask_bytes = base_rows * mask_channels;
        const auto masks =
            mask_bytes / sizeof(T) + (mask_bytes % sizeof(T) != 0);
        available -= std::min(available, masks);
      }
      const auto gram_elements =
          l.channels <= available / r.channels ? l.channels * r.channels : 0;
      auto page_rows = width;
      if constexpr (compact_panels) {
        const auto mask_elements =
            mask_channels / sizeof(T) + (mask_channels % sizeof(T) != 0);
        // Keep the Gram block and masks when coalescing pages.
        const auto capacity = (panel_storage.size() - gram_elements) /
                              ArraySizeAdd(channels, mask_elements);
        page_rows = std::max(
            width, std::min(capacity, BlasCapabilities::kIntegerLimit));
      }
      // Owner and non-owner ranks reserve the same space for the Gram tile.
      if (distributed && !compact_panels && shared_support &&
          collectively_cached_) {
        page_rows = std::min((panel_storage.size() - gram_elements) / channels,
                             BlasCapabilities::kIntegerLimit);
      }
      NDArray<T, 2> gram;
      if (owns && gram_elements) {
        auto matrix = panel_storage.last(gram_elements);
        std::ranges::fill(matrix, T{});
        gram = NDArray<T, 2>(matrix, {l.channels, r.channels});
        panel_storage =
            panel_storage.first(panel_storage.size() - gram_elements);
      }
      const auto gather = [&](std::size_t first, std::size_t count,
                              std::span<T> packet) {
        const auto split = count * l.channels;
        if (share_panel) {
          Gather(l, first, count, 1, packet,
                 [&](auto row, auto) { return ket.At({row}); });
        } else if (this == &right_graph) {
          std::ranges::fill(packet, T{});
          Visit(l, first, count, [&](Link link) {
            const auto lane = (link.middle - first) * l.channels + link.channel;
            packet[lane] += T(link.weight) * bra.At({link.row});
            packet[split + lane] += T(link.weight) * ket.At({link.row});
          });
        } else {
          Gather(l, first, count, 1, packet.first(split),
                 [&](auto row, auto) { return bra.At({row}); });
          right_graph.Gather(r, first, count, 1, packet.subspan(split),
                             [&](auto row, auto) { return ket.At({row}); });
        }
      };
      std::size_t first = 0;
      if (!distributed && gram_elements && this == &right_graph &&
          workers_ > 1) {
        int used = 1;
        const auto block = std::min(panel_storage.size() / channels,
                                    BlasCapabilities::kIntegerLimit);
        ForEachWorker(workers_, [&](int id, int team) {
          const BlasThreadScope scope(1);
          if (!id) {
            used = team;
          }
          auto storage = WorkerPanels(id);
          auto sum = NDArray<T, 2>(storage.last(gram_elements),
                                   {l.channels, r.channels});
          if (id) {
            FillInto(sum, T{});
          }
          for (auto first = as<std::size_t>(id) * block; first < dimension;
               first += as<std::size_t>(team) * block) {
            const auto count = std::min(block, dimension - first);
            auto packet = storage.first(count * channels);
            gather(first, count, packet);
            const NDArray<const T, 2> left(packet, {count, l.channels});
            const auto right =
                share_panel
                    ? left
                    : NDArray<const T, 2>(packet.subspan(count * l.channels),
                                          {count, r.channels});
            MatmulInto(left.Adjoint(), right, sum, {}, T{1}, T{1});
          }
        });
        for (auto i = 1; i < used; ++i) {
          CopyInto(NDArray<const T, 2>(WorkerPanels(i).last(gram_elements),
                                       {l.channels, r.channels}),
                   gram, T{1}, T{1});
        }
        first = dimension;
      }
      std::size_t count = 0, split = 0;
      std::size_t packet_size = 0, left_size = 0;
      std::span<T> packet;
      std::span<std::byte> support;
      const auto produce = [&]() -> std::optional<std::span<T>> {
        if (count && owns) {
          if (!support.empty()) {
            // Restore the later panel first to preserve both packed inputs.
            if (!share_panel) {
              ExpandSupported(packet.first(packet_size).subspan(left_size),
                              packet.subspan(split),
                              support.subspan(shared_support ? 0 : split,
                                              count * r.channels),
                              r.channels, 1);
            }
            ExpandSupported(packet.first(left_size), packet.first(split),
                            support.first(split), l.channels, 1);
          }
          const NDArray<const T, 2> left(packet.first(split),
                                         {count, l.channels});
          const auto right = share_panel
                                 ? left
                                 : NDArray<const T, 2>(packet.subspan(split),
                                                       {count, r.channels});
          if (share_panel) {
            AccumulateDensity<true>(Channels(l), left, right_graph.Channels(r),
                                    right, one, two, gram);
          } else {
            AccumulateDensity<false>(Channels(l), left, right_graph.Channels(r),
                                     right, one, two, gram);
          }
        }
        if (first == dimension) {
          if (gram.Size()) {
            if (share_panel) {
              StoreDensityTile<true>(Channels(l), right_graph.Channels(r),
                                     gram.AsConst(), 0, one, two);
            } else {
              StoreDensityTile<false>(Channels(l), right_graph.Channels(r),
                                      gram.AsConst(), 0, one, two);
            }
          }
          if (owns && share_panel && electrons_ > 1) {
            const auto labels = Channels(l);
            for (std::size_t i = 1; i < labels.size(); ++i) {
              const auto [p, r] = labels[i];
              for (std::size_t j = 0; j < i; ++j) {
                const auto [s, q] = labels[j];
                two.At({s, r, q, p}) = ArrayConjugate(two.At({p, q, r, s}));
              }
            }
          }
          return std::nullopt;
        }
        count = std::min(page_rows, dimension - first);
        split = count * l.channels;
        // Use one generator panel for a state and two for a transition.
        packet = panel_storage.first(count * channels);
        if constexpr (compact_panels) {
          // The unused panel tail and the density tile can both hold masks.
          const auto tail =
              std::as_writable_bytes(panel_storage.subspan(packet.size()));
          const auto tile = std::as_writable_bytes(coefficients_.Span());
          const auto storage = tail.size() >= tile.size() ? tail : tile;
          const auto mask_bytes = count * mask_channels;
          support = storage.size() >= mask_bytes ? storage.first(mask_bytes)
                                                 : std::span<std::byte>{};
        }
        gather(first, count, packet);
        packet_size = packet.size();
        left_size = split;
        if (!support.empty()) {
          left_size = PackSupported(l, first, count, 1, packet.first(split),
                                    packet, support.first(split));
          packet_size = left_size;
          if (!share_panel) {
            if (shared_support) {
              // The packed left panel ends before the right input.
              for (auto i = 0UZ; i < split; ++i) {
                if (support[i] != std::byte{}) {
                  packet[packet_size++] = packet[split + i];
                }
              }
            } else {
              packet_size += right_graph.PackSupported(
                  r, first, count, 1, packet.subspan(split),
                  packet.subspan(left_size), support.subspan(split));
            }
          }
        }
        first += count;
        return packet.first(packet_size);
      };
      if constexpr (compact_panels) {
        if (context->MaxNodeSize() > 1 && dimension > page_rows) {
          context->ReduceNodeGroupedPreparedPanels<T>(root, produce);
          continue;
        }
      }
      if (distributed) {
        context->ReducePreparedPanels<T>(root, produce);
      } else {
        while (produce()) {
        }
      }
    }
    if (owns && electrons_ > 1) {
      // Normal ordering E_rp E_sq subtracts delta_ps E_rq.
      const auto k = one.shape()[0];
      for (std::size_t p = 0; p < k; ++p) {
        for (std::size_t q = 0; q < k; ++q) {
          for (std::size_t r = 0; r < k; ++r) {
            two.At({p, q, r, p}) -= one.At({q, r});
          }
        }
      }
    }
  }

  // The destination may start at or before the source in the same buffer.
  std::size_t PackSupported(Bin& bin, std::size_t first, std::size_t count,
                            std::size_t roots, std::span<const T> values,
                            std::span<T> destination,
                            std::span<std::byte> support, bool sigma = false) {
    auto src = std::size_t{0}, used = std::size_t{0};
    const auto pairs = sigma ? SigmaChannels(bin) : Channels(bin);
    for (std::size_t row = 0; row < count; ++row) {
      auto flags = support.subspan(row * pairs.size(), pairs.size());
      bin.middle->GeneratorOutputSupportInto(first + row, pairs, flags,
                                             sigma && Folded());
      for (std::size_t j = 0; j < roots; ++j) {
        for (auto flag : flags) {
          if (flag != std::byte{}) {
            destination[used++] = values[src];
          }
          ++src;
        }
      }
    }
    return used;
  }

  std::size_t PackMasked(const Bin& bin, std::size_t first, std::size_t count,
                         std::size_t roots, std::span<T> data) const {
    const auto width = SigmaChannels(bin).size();
    const auto words = CIPanelMaskWords(width);
    return PackCIMaskedPanel(
        data,
        mask_.Span().subspan(bin.mask_begin + first * words, count * words),
        width, roots);
  }

  void ExpandMasked(const Bin& bin, std::size_t first, std::size_t count,
                    std::size_t roots, std::span<T> data,
                    std::size_t src) const {
    const auto width = SigmaChannels(bin).size();
    const auto words = CIPanelMaskWords(width);
    ExpandCIMaskedPanel(
        data,
        mask_.Span().subspan(bin.mask_begin + first * words, count * words),
        width, roots, src);
  }

  // The same links gather and scatter. A row with links on only one node
  // already has all of its channels available there.
  template <bool unpack, PanelOwnership scope = PanelOwnership::kShared>
  std::size_t TransferOwnedRows(const Bin& bin, const Page& page,
                                std::size_t roots, std::span<T> values,
                                std::span<T> staging) const {
    const auto width = SigmaChannels(bin).size();
    const auto words = CIPanelMaskWords(width);
    const bool paged = paged_masks_.Size() != 0;
    const auto owners = node_owners_.Span().subspan(bin.owner_begin);
    const auto masks =
        paged ? paged_masks_.Span().first(page.count * words)
              : mask_.Span().subspan(bin.mask_begin + page.first * words,
                                     page.count * words);
    auto shared = 0UZ;
    for (auto row = 0UZ; row < page.count; ++row) {
      const auto position = page.first + row;
      if (owners[paged ? position / page_rows_ : position] != scope) {
        continue;
      }
      for (auto j = 0UZ; j < roots; ++j) {
        const auto lane = values.subspan((row * roots + j) * width, width);
        for (auto w = 0UZ; w < words; ++w) {
          for (auto bits = masks[row * words + w]; bits; bits &= bits - 1) {
            auto& value = lane[w * 64 + std::countr_zero(bits)];
            auto& item = staging[shared++];
            if constexpr (unpack) {
              value = item;
            } else {
              item = value;
            }
          }
        }
      }
    }
    return shared;
  }

  void FillPanelMasks(Bin& bin, std::size_t first, std::size_t count,
                      std::span<std::uint64_t> masks) {
    const auto pairs = SigmaChannels(bin);
    const auto words = CIPanelMaskWords(pairs.size());
    const auto flags =
        std::as_writable_bytes(panels_.Span()).first(pairs.size());
    std::ranges::fill(masks, std::uint64_t{0});
    for (auto row = 0UZ; row < count; ++row) {
      bin.middle->GeneratorOutputSupportInto(first + row, pairs, flags,
                                             Folded());
      auto* const out = masks.data() + row * words;
      for (auto c = 0UZ; c < flags.size(); ++c) {
        if (flags[c] != std::byte{}) {
          out[c / 64] |= std::uint64_t{1} << (c % 64);
        }
      }
    }
  }

  void FillCachedPanelMasks() {
    for (auto& bin : bins_) {
      const auto width = CIPanelMaskWords(SigmaChannels(bin).size());
      FillPanelMasks(
          bin, 0, bin.Dimension(),
          mask_.Span().subspan(bin.mask_begin, bin.Dimension() * width));
    }
  }

  // Expansion runs backwards so either panel can supply its own payload.
  static void ExpandSupported(std::span<const T> compact, std::span<T> panel,
                              std::span<const std::byte> support,
                              std::size_t channels, std::size_t roots) {
    auto src = compact.size();
    auto dest = panel.size();
    for (auto row = support.size() / channels; row-- > 0;) {
      const auto flags = support.subspan(row * channels, channels);
      for (std::size_t j = 0; j < roots; ++j) {
        for (auto i = channels; i-- > 0;) {
          panel[--dest] = flags[i] == std::byte{} ? T{} : compact[--src];
        }
      }
    }
  }

  void ScatterPanel(Page page, LinkPage links, const T* panel,
                    NDArray<T, 2> output, std::size_t root, std::size_t roots) {
    auto& bin = bins_[page.group];
    const auto first = page.first, count = page.count;
    const auto channels = SigmaChannels(bin).size();
    // The validated output and prepared links bound both coordinates.
    const auto row_stride = output.strides()[0];
    const auto root_stride = output.strides()[1];
    auto* const column = output.data() + as<std::ptrdiff_t>(root) * root_stride;
    WithRootCount(roots, [&](auto nroots) {
      const auto lanes = std::size_t(nroots);
      VisitSigmaPage(bin, links, first, first + count, [&](Link link) {
        const auto lane = (link.middle - first) * lanes;
        auto* const row = column + std::ptrdiff_t(link.row) * row_stride;
        const auto* const values = panel + lane * channels + link.channel;
        const auto weight = T(link.weight);
        for (std::size_t j = 0; j < lanes; ++j) {
          row[as<std::ptrdiff_t>(j) * root_stride] +=
              weight * values[j * channels];
        }
      });
    });
  }

  template <class GatherPage>
  bool AddSharedRanges(NDArray<T, 2> output, ExecutionContext& context,
                       BudgetAllocator<true>& budget, GatherPage&& gather,
                       std::size_t panels, std::size_t buffer,
                       std::size_t root_tile) {
    constexpr auto kMaxRanges = 8UZ;
    std::array<Page, kMaxRanges> ranges{};
    std::size_t group = 0, first = 0, step = 0, root = 0, roots = 0,
                scheduled = 0;
    const int workers = output.shape()[1] <= worker_roots_ ? workers_ : 1;
    for (int id = 1; id < workers; ++id) {
      FillInto(WorkerOutput(id, output.shape()[1]), T{});
    }
    // Only fully cached bins reach the shared window. Slice each range
    // between workers without revisiting the generator or calling MPI.
    const auto visit = [&](int id, int team, std::span<const Page> pages,
                           auto use) {
      auto offset = 0UZ;
      for (const auto& page : pages) {
        auto lo = PartitionOffset(page.count, team, id);
        auto hi = PartitionOffset(page.count, team, id + 1);
        if (lo != hi) {
          auto start = page.first + lo;
          use(Page{page.group, start, hi - lo},
              CachedPage(bins_[page.group], start, page.first + hi),
              offset + lo);
        }
        offset += page.count;
      }
    };
    const auto ok = context.TrySumSharedPreparedPanels<T>(
        panels * buffer, budget,
        [&](std::span<T> staging, std::span<const T> previous)
            -> std::optional<std::array<std::size_t, 2>> {
          // Consume the previous panel and prepare the next in one team.
          const auto last = ranges;
          const auto previous_count = scheduled, last_root = root,
                     last_roots = roots;
          if (scheduled) {
            root += roots;
            if (root == output.shape()[1]) {
              root = 0;
              scheduled = 0;
              first += step;
            }
          }
          if (!scheduled) {
            while (group < bins_.size()) {
              auto& bin = bins_[group];
              const auto dim = bin.Dimension();
              if (!dim) {
                ++group;
                continue;
              }
              const auto channels = SigmaChannels(bin).size();
              const auto rows = std::min(panels * (buffer / channels),
                                         BlasCapabilities::kIntegerLimit) /
                                root_tile;
              ArrayRequire(rows != 0, ArrayErrorCode::kWorkspace);
              const auto parts =
                  dim <= rows
                      ? 1UZ
                      : std::min({kMaxRanges, as<std::size_t>(context.Size()),
                                  rows});
              const auto full = dim / parts, tail = dim % parts;
              if (first >= full + (tail != 0)) {
                first = 0;
                ++group;
                continue;
              }
              // Combine distant ranges in one excitation irrep to spread
              // the per-batch links among the rank-owned coefficient ranges.
              step = rows / parts;
              for (auto part = 0UZ; part < parts; ++part) {
                const auto size = full + (part < tail);
                if (first >= size) {
                  break;
                }
                const auto start = part * full + std::min(part, tail) + first;
                const auto count = std::min(step, size - first);
                ranges[scheduled++] = {group, start, count};
              }
              break;
            }
          }
          const auto channels =
              scheduled ? SigmaChannels(bins_[group]).size() : 0;
          roots = std::min(roots_, output.shape()[1] - root);
          ForEachWorker(workers, [&](int id, int team) {
            if (rows_ && previous_count) {
              const auto width =
                  last_roots * SigmaChannels(bins_[last[0].group]).size();
              auto result = id ? WorkerOutput(id, last_roots) : output;
              visit(id, team, std::span(last).first(previous_count),
                    [&](Page page, LinkPage links, auto offset) {
                      ScatterPanel(page, links,
                                   previous.data() + offset * width, result,
                                   last_root, last_roots);
                    });
            }
            visit(id, team, std::span(ranges).first(scheduled),
                  [&](Page page, LinkPage links, auto offset) {
                    const auto width = roots * channels;
                    gather(page, root, roots,
                           staging.subspan(offset * width, page.count * width),
                           links);
                  });
          });
          if (!scheduled) {
            return std::nullopt;
          }
          std::size_t count = 0;
          for (const auto& page : std::span(ranges).first(scheduled)) {
            count += page.count;
          }
          return std::array{count * roots * channels, channels};
        },
        [&](std::span<T> rows, std::size_t width) {
          // A rank can receive more rows than fit one private GEMM panel.
          ForEachWorker(workers, [&](int id, int team) {
            const BlasThreadScope scope(team > 1 ? 1 : 0);
            std::optional<std::size_t> prepared;
            const auto coeff = WorkerCoefficients(id);
            auto buf = WorkerPanels(id);
            const auto end = PartitionOffset(rows.size() / width, team, id + 1);
            for (auto i = PartitionOffset(rows.size() / width, team, id);
                 i < end;) {
              const auto n = std::min(buffer / width, end - i);
              auto segment = rows.subspan(i * width, n * width);
              const auto result = Contract(
                  bins_[group], NDArray<const T, 2>(segment, {n, width}),
                  prepared, buf, coeff);
              std::memcpy(segment.data(), result.data(), segment.size_bytes());
              i += n;
            }
          });
        });
    if (ok) {
      MergeWorkers(workers, output);
    }
    return ok;
  }

  std::span<const std::uint64_t> RankPanelMask(const Page& page,
                                               std::size_t rank,
                                               std::size_t words) const {
    const auto first =
        rank * mask_.Size() + bins_[page.group].mask_begin + page.first * words;
    return rank_masks_.Span().subspan(first, page.count * words);
  }

  template <class VisitSlot>
  void VisitRankChannels(const Page& page, std::size_t rank, std::size_t width,
                         std::size_t roots, VisitSlot&& visit) const {
    const auto words = CIPanelMaskWords(width);
    const auto masks = RankPanelMask(page, rank, words);
    for (auto row = 0UZ; row < page.count; ++row) {
      for (auto j = 0UZ; j < roots; ++j) {
        const auto base = (row * roots + j) * width;
        for (auto w = 0UZ; w < words; ++w) {
          for (auto bits = masks[row * words + w]; bits; bits &= bits - 1) {
            visit(base + w * 64 + std::countr_zero(bits));
          }
        }
      }
    }
  }

  OwnerPreparedPanel<T> PackRankPanel(const Page& page, std::size_t width,
                                      std::size_t roots,
                                      std::span<const T> values,
                                      const ExecutionContext& context) {
    auto first = 0UZ, count = 0UZ, total = 0UZ;
    const auto words = CIPanelMaskWords(width);
    for (int rank = 0; rank < context.Size(); ++rank) {
      auto channels = 0UZ;
      for (auto bits : RankPanelMask(page, rank, words)) {
        channels += std::popcount(bits);
      }
      const auto entries = channels * roots;
      if (rank == context.Rank()) {
        first = total;
        count = entries;
        auto destination = first;
        VisitRankChannels(page, rank, width, roots, [&](auto i) {
          rank_panel_.Data()[destination++] = values[i];
        });
      }
      total += entries;
    }
    return {rank_panel_.Span().first(total), first, count};
  }

  void ExpandRankPanel(const Page& page, std::size_t width, std::size_t roots,
                       std::span<T> values, const ExecutionContext& context) {
    std::ranges::fill(values, T{});
    auto source = 0UZ;
    for (int rank = 0; rank < context.Size(); ++rank) {
      VisitRankChannels(page, rank, width, roots, [&](auto i) {
        values[i] += rank_panel_.Data()[source++];
      });
    }
  }

  template <PanelTransport transport = PanelTransport::kFlat, class Next,
            class GatherPage>
  bool AddPagesInto(NDArray<T, 2> output, ExecutionContext* context,
                    Next&& next, GatherPage&& gather,
                    bool compact_panels = false) {
    constexpr bool grouped = transport == PanelTransport::kGrouped;
    constexpr bool rank_gather = transport == PanelTransport::kRankGather;
    using Packet =
        std::conditional_t<rank_gather, OwnerPreparedPanel<T>, std::span<T>>;
    std::optional<Page> page;
    std::optional<std::size_t> prepared_bin;
    LinkPage links;
    std::size_t root = 0, roots = 0;
    NDArray<T, 2> packed;
    auto panel_size = std::size_t{0};
    const auto buffer = panels_.Span().first(panels_.Size() / 2);
    // The contraction buffer is idle until the reduced panel is expanded.
    const auto contraction = panels_.Span().last(buffer.size());
    const auto support = std::as_writable_bytes(contraction);
    const bool cached_masks = cached_masks_ready_;
    const bool node_owned = compact_panels && node_owners_.Size();
    const auto produce = [&]() -> std::optional<Packet> {
      if (page) {
        const auto [group, first, count] = *page;
        auto& bin = bins_[group];
        const auto channels = SigmaChannels(bin).size();
        if constexpr (rank_gather) {
          if (rows_) {
            ExpandRankPanel(*page, channels, roots, buffer.first(packed.Size()),
                            *context);
          }
        } else if (compact_panels && rows_) {
          if (node_owned) {
            TransferOwnedRows<true>(bin, *page, roots,
                                    buffer.first(packed.Size()),
                                    contraction.first(panel_size));
            if constexpr (grouped) {
              TransferOwnedRows<true, PanelOwnership::kNode>(
                  bin, *page, roots, buffer.first(packed.Size()),
                  contraction.subspan(panel_size));
            }
          } else if (cached_masks) {
            ExpandMasked(bin, first, count, roots, buffer, panel_size);
          } else {
            ExpandSupported(buffer.first(panel_size),
                            buffer.first(packed.Size()),
                            support.first(count * channels), channels, roots);
          }
        }
        if (rows_) {
          const auto contracted = Contract(bin, packed.AsConst(), prepared_bin);
          ScatterPanel(*page, links, contracted.data(), output, root, roots);
        }
        root += roots;
        if (root == output.shape()[1]) {
          root = 0;
          page.reset();
        }
      }
      if (!page) {
        page = next();
        if (!page) {
          return std::nullopt;
        }
        auto& bin = bins_[page->group];
        links = PreparePage(bin, page->first, page->first + page->count);
        if (node_owned && paged_masks_.Size()) {
          const auto words = CIPanelMaskWords(SigmaChannels(bin).size());
          FillPanelMasks(bin, page->first, page->count,
                         paged_masks_.Span().first(page->count * words));
        }
      }
      auto& bin = bins_[page->group];
      const auto channels = SigmaChannels(bin).size();
      roots = std::min(roots_, output.shape()[1] - root);
      const auto values = buffer.first(page->count * roots * channels);
      packed = NDArray<T, 2>(values, {page->count * roots, channels});
      gather(*page, root, roots, values, links);
      if constexpr (rank_gather) {
        return PackRankPanel(*page, channels, roots, values, *context);
      } else {
        if (!compact_panels) {
          return values;
        }
        if (node_owned) {
          panel_size =
              TransferOwnedRows<false>(bin, *page, roots, values, contraction);
          auto local_size = 0UZ;
          if constexpr (grouped) {
            local_size = TransferOwnedRows<false, PanelOwnership::kNode>(
                bin, *page, roots, values, contraction.subspan(panel_size));
          }
          return contraction.first(panel_size + local_size);
        }
        panel_size =
            cached_masks
                ? PackMasked(bin, page->first, page->count, roots, values)
                : PackSupported(bin, page->first, page->count, roots, values,
                                buffer, support, true);
        return buffer.first(panel_size);
      }
    };
    if constexpr (rank_gather) {
      return context->TryGatherOwnedPreparedPanels<T>(
          rank_metadata_.Span(), rank_layout_.Span(), produce);
    } else {
      if (context && context->Size() > 1) {
        if constexpr (grouped) {
          if (node_owned) {
            context->SumNodeGroupedPreparedPanels<T>(
                [&]() -> std::optional<NodeGroupedPanel<T>> {
                  if (const auto values = produce()) {
                    return NodeGroupedPanel<T>{*values, panel_size};
                  }
                  return std::nullopt;
                });
          } else {
            context->SumNodeGroupedPreparedPanels<T>(produce);
          }
        } else if (context->MaxNodeSize() == 1 && cached_masks &&
                   compact_panels) {
          context->SumNodeGroupedPreparedPanels<T>(produce);
        } else {
          context->SumPreparedPanels<T>(produce);
        }
      } else {
        while (produce()) {
        }
      }
      return true;
    }
  }

  auto Channels(const Bin& bin) const {
    return channels_.Span().subspan(bin.first, bin.channels);
  }

  bool Folded() const {
    return folded_indices_.Size() != 0;
  }

  std::span<const Channel> SigmaChannels(const Bin& bin) const {
    return Folded() ? folded_channels_.Span().subspan(bin.folded_begin,
                                                      bin.folded_channels)
                    : Channels(bin);
  }

  std::span<const std::size_t> SigmaIndices(const Bin& bin) const {
    return Folded() ? folded_indices_.Span().subspan(bin.first, bin.channels)
                    : std::span<const std::size_t>{};
  }

  void PrepareFoldedChannels(std::size_t orbitals, Allocator allocator) {
    if (orbitals < 2) {
      return;
    }
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      if (Group::Dual(g) != g) {
        return;
      }
    }
    // Q_pq and Q_qp share a coefficient only when both axes of the
    // corrected two-generator contraction have exact pair symmetry.
    for (std::size_t p = 0; p < orbitals; ++p) {
      for (std::size_t q = 0; q < p; ++q) {
        if (one_.At({p, q}) != one_.At({q, p})) {
          return;
        }
        for (std::size_t r = 0; r < orbitals; ++r) {
          for (std::size_t s = 0; s < orbitals; ++s) {
            if (eri_.At({p, q, r, s}) != eri_.At({q, p, r, s}) ||
                eri_.At({r, s, p, q}) != eri_.At({r, s, q, p})) {
              return;
            }
          }
        }
      }
    }
    auto folded = Buffer<Channel>::CreateForOverwrite(
        allocator, channels_.Size() / 2 + (orbitals + 1) / 2);
    auto indices =
        Buffer<std::size_t>::CreateForOverwrite(allocator, channels_.Size());
    if (!folded || !indices) {
      return;
    }
    folded_channels_ = std::move(folded.Value());
    folded_indices_ = std::move(indices.Value());
    std::size_t next = 0;
    for (auto& bin : bins_) {
      bin.folded_begin = next;
      const auto directed = Channels(bin);
      for (auto pair : directed) {
        if (pair[0] <= pair[1]) {
          folded_channels_.Data()[next++] = pair;
        }
      }
      bin.folded_channels = next - bin.folded_begin;
      const auto folded = SigmaChannels(bin);
      for (std::size_t i = 0; i < directed.size(); ++i) {
        auto pair = directed[i];
        if (pair[0] > pair[1]) {
          std::swap(pair[0], pair[1]);
        }
        const auto at = std::ranges::lower_bound(folded, pair);
        ArrayRequire(at != folded.end() && *at == pair,
                     ArrayErrorCode::kLayout);
        folded_indices_.Data()[bin.first + i] = at - folded.begin();
      }
    }
  }

  std::size_t IndexedCacheCapacity(
      std::size_t bytes, std::size_t link_bytes = sizeof(IndexedLink)) const {
    // Reserve an offset per potential middle row plus one sentinel per bin.
    // This encoding is used only when it can hold more links than the flat one.
    auto available = bytes / sizeof(std::uint32_t);
    const auto initial = available;
    for (const auto& bin : bins_) {
      if (const auto dim = bin.Dimension()) {
        if (dim >= available) {
          return 0;
        }
        available -= dim + 1;
      }
    }
    return std::min(
        (bytes - (initial - available) * sizeof(std::uint32_t)) / link_bytes,
        as<std::size_t>(std::numeric_limits<std::uint32_t>::max()));
  }

  std::optional<std::size_t> PlanCompleteOwnerCache(std::size_t capacity,
                                                    std::size_t bytes,
                                                    Allocator allocator) {
    // Diagonals alone require at least one link per occupied orbital.
    const auto min_occupied = electrons_ / 2 + electrons_ % 2;
    if (!owner_.CanCountAllGeneratorLinks() ||
        capacity / rows_ < min_occupied) {
      return std::nullopt;
    }
    std::size_t size = 0;
    std::array<std::size_t, Group::kIrrepCount> counts{};
    if (packed_links_ && rows_ >= 1024 && owner_.CanBatchGenerators()) {
      // Complete sectors need just the root multiplicity. On a rank slice,
      // intersect the unchanged suffix intervals with the owned range.
      BudgetAllocator<true> budget(allocator, bytes);
      PmrResource resource(budget.GetAllocator());
      try {
        for (auto g = 0UZ; g < bins_.size(); ++g) {
          const auto& bin = bins_[g];
          if (!bin.Dimension()) {
            continue;
          }
          if (!bin.middle->CanBatchGenerators()) {
            return std::nullopt;
          }
          const auto runs = bin.middle->PrepareGeneratorRuns(
              owner_, Channels(bin), &resource);
          auto links = runs.root.links;
          // A saturated count must also fall back for a wide flat cache.
          if (links > std::numeric_limits<std::uint32_t>::max()) {
            return std::nullopt;
          }
          if (rows_ != owner_.Dimension()) {
            links = runs.CountOwned(first_, first_ + rows_);
          }
          if (links > capacity - size) {
            return std::nullopt;
          }
          counts[g] = as<std::size_t>(links);
          size += counts[g];
        }
      } catch (const std::bad_alloc&) {
        return std::nullopt;
      }
    } else {
      if (rows_ == owner_.Dimension()) {
        return std::nullopt;
      }
      // E_pq† = E_qp, so forward counts from owned rows size the inverse links.
      for (std::size_t row = first_; row < first_ + rows_; ++row) {
        if (!owner_.CountGeneratorLinksByCharge(row, counts, size, capacity)) {
          return std::nullopt;
        }
      }
    }
    // Keep the prefix plan untouched unless every bin fits.
    std::size_t begin = 0;
    for (std::size_t group = 0; group < bins_.size(); ++group) {
      auto& bin = bins_[group];
      bin.cache_begin = begin;
      bin.cache_end = begin + counts[group];
      bin.cached_rows = bin.Dimension();
      begin = bin.cache_end;
    }
    return size;
  }

  std::size_t PlanCachePrefix(std::size_t capacity) {
    // A cache prefix contains only complete pages.
    std::size_t size = 0;
    for (auto& bin : bins_) {
      bin.cache_begin = size;
      while (bin.cached_rows < bin.Dimension() && size < capacity) {
        const auto old_size = size;
        const auto end =
            bin.cached_rows +
            std::min(page_rows_, bin.Dimension() - bin.cached_rows);
        if (!CountCachePage(bin, end, size, capacity)) {
          size = old_size;
          break;
        }
        bin.cached_rows = end;
      }
      bin.cache_end = size;
      if (bin.cached_rows != bin.Dimension()) {
        break;
      }
    }
    return size;
  }

  bool CountCachePage(Bin& bin, std::size_t end, std::size_t& size,
                      std::size_t capacity) {
    if (rows_ == owner_.Dimension() &&
        bin.middle->CanCountAllGeneratorLinks()) {
      for (auto row = bin.cached_rows; row < end; ++row) {
        if (!bin.middle->CountAllGeneratorLinks(row, owner_, size, capacity)) {
          return false;
        }
      }
      return true;
    }
    return Enumerate(bin, bin.cached_rows, end, [&](Link) {
      if (size == capacity) {
        return false;
      }
      ++size;
      return true;
    });
  }

  template <class F>
  bool Enumerate(Bin& bin, std::size_t first, std::size_t end, F&& use) {
    const auto visit = [&]<bool bounded> {
      const auto channels = Channels(bin);
      for (auto middle = first; middle < end; ++middle) {
        bool keep = true;
        const auto emit = [&](auto channel, auto row, double weight) {
          if (keep) {
            keep = use(Link{middle, channel, row - first_, weight});
          }
        };
        if constexpr (bounded) {
          bin.middle->template ForGenerators<true>(
              middle, channels, owner_, first_, first_ + rows_, emit);
        } else {
          bin.middle->template ForGenerators<true>(middle, channels, owner_,
                                                   emit);
        }
        if (!keep) {
          return false;
        }
      }
      return true;
    };
    return rows_ == owner_.Dimension() ? visit.template operator()<false>()
                                       : visit.template operator()<true>();
  }

  template <class Entry, class Encode>
  void FillCache(std::span<Entry> cache, Encode&& encode) {
    for (auto& bin : bins_) {
      auto index = bin.cache_begin;
      Enumerate(bin, 0, bin.cached_rows, [&](Link link) {
        ArrayRequire(index < bin.cache_end, ArrayErrorCode::kBackend);
        cache[index++] = encode(link);
        return true;
      });
      ArrayRequire(index == bin.cache_end, ArrayErrorCode::kBackend);
    }
  }

  std::size_t IndexedOffsets() {
    std::size_t offsets = 0;
    for (auto& bin : bins_) {
      bin.offset_begin = offsets;
      if (bin.cache_begin != bin.cache_end) {
        offsets += bin.cached_rows + 1;
      }
    }
    return offsets;
  }

  bool TryFillIndexedCache(std::size_t size, std::size_t flat_capacity,
                           std::size_t cache_bytes, Allocator allocator) {
    const auto offsets = IndexedOffsets();
    constexpr auto kSavedBytes = sizeof(PackedLink) - sizeof(IndexedLink);
    if (offsets * sizeof(std::uint32_t) >= size * kSavedBytes) {
      return false;
    }
    // Sparse owner slices benefit from scanning links directly if both
    // layouts can retain the same pages.
    if (size <= flat_capacity && size / kLinksPerOffset < offsets) {
      return false;
    }
    indexed_cache_ = AllocateSolverBuffer<IndexedLink>(allocator, size);
    cache_offsets_ = AllocateSolverBuffer<std::uint32_t>(allocator, offsets);
    FillIndexedCache(cache_offsets_.Span(), cache_bytes - CachedLinkBytes(),
                     allocator, [&](std::size_t index, Link link) {
                       indexed_cache_.Data()[index] = {
                           PackRowChannel(link),
                           std::bit_cast<WeightBits>(link.weight)};
                       return true;
                     });
    return true;
  }

  bool TryFillSharedWeightCache(std::size_t size, std::size_t flat_capacity,
                                std::size_t cache_bytes, Allocator allocator) {
    constexpr auto kSavedBytes = sizeof(IndexedLink) - kSharedWeightLinkBytes;
    if (size <= kWeightTableBytes / kSavedBytes) {
      return false;
    }
    const auto offsets = IndexedOffsets();
    if (kWeightTableBytes + offsets * sizeof(std::uint32_t) >=
            size * (sizeof(PackedLink) - kSharedWeightLinkBytes) ||
        (size <= flat_capacity && size / kLinksPerOffset < offsets)) {
      return false;
    }
    auto weight_storage = Buffer<double>::Create(allocator, 2 * kWeightSlots);
    auto address_storage =
        Buffer<std::uint32_t>::CreateForOverwrite(allocator, size);
    auto code_storage =
        Buffer<std::uint16_t>::CreateForOverwrite(allocator, size);
    auto row_storage =
        Buffer<std::uint32_t>::CreateForOverwrite(allocator, offsets);
    if (!weight_storage || !address_storage || !code_storage || !row_storage) {
      return false;
    }
    auto& weights = weight_storage.Value();
    auto& addresses = address_storage.Value();
    auto& codes = code_storage.Value();
    auto& rows = row_storage.Value();
    std::atomic<std::size_t> unique{0};
    const auto spare = cache_bytes - kWeightTableBytes - rows.Bytes() -
                       addresses.Bytes() - codes.Bytes();
    const auto weight_code =
        [&](double weight) -> std::optional<std::uint16_t> {
      // Both signs share the same hash slot. Zero marks an unused slot.
      const auto magnitude = std::abs(weight);
      const auto bits = std::bit_cast<std::uint64_t>(magnitude);
      const std::uint64_t hash = (bits ^ (bits >> 32)) * 0x9e3779b97f4a7c15ULL;
      constexpr auto kShift = std::numeric_limits<std::uint64_t>::digits -
                              std::countr_zero(kWeightSlots);
      auto slot = as<std::size_t>(hash >> kShift);
      // Publish only the magnitude during parallel construction. The
      // winning worker installs its negative before the team joins.
      for (auto probe = 0UZ; probe < kWeightSlots; ++probe) {
        std::atomic_ref<double> entry(weights.Data()[2 * slot]);
        auto prev = entry.load(std::memory_order_relaxed);
        if (prev == 0. && entry.compare_exchange_strong(
                              prev, magnitude, std::memory_order_relaxed)) {
          if (unique.fetch_add(1, std::memory_order_relaxed) >=
              3 * kWeightSlots / 4) {
            return std::nullopt;
          }
          weights.Data()[2 * slot + 1] = -magnitude;
          prev = magnitude;
        }
        if (prev == magnitude) {
          return as<std::uint16_t>(2 * slot + std::signbit(weight));
        }
        slot = (slot + 1) % kWeightSlots;
      }
      return std::nullopt;
    };
    const auto store = [&](std::size_t index, std::uint32_t address,
                           std::uint16_t code) {
      addresses.Data()[index] = address;
      codes.Data()[index] = code;
    };
    const auto ready = FillIndexedCache(
        rows.Span(), spare, allocator,
        [&](std::size_t index, Link link) {
          if (auto code = weight_code(link.weight)) {
            store(index, PackRowChannel(link), *code);
            return true;
          }
          return false;
        },
        weight_code, store);
    if (ready) {
      weights_ = std::move(weights);
      shared_addresses_ = std::move(addresses);
      weight_codes_ = std::move(codes);
      cache_offsets_ = std::move(rows);
    }
    return ready;
  }

  struct StagedWeightLink {
    std::uint32_t middle;
    std::uint16_t channel, code;
  };

  template <class Record, class Encode, class Code, class Store>
  bool FillForwardIndexedBin(Bin& bin, std::span<std::uint32_t> offsets,
                             std::span<Record> staging, Encode& encode,
                             const Code& weight_code, const Store& store) {
    constexpr bool compact = std::same_as<Record, StagedWeightLink>;
    const auto channels = Channels(bin);
    std::ranges::fill(offsets, 0);
    auto size = 0UZ;
    for (auto row = 0UZ; row < rows_; ++row) {
      const auto header = size;
      if constexpr (compact) {
        ArrayRequire(size < staging.size(), ArrayErrorCode::kBackend);
        ++size;
      }
      bool ready = true;
      owner_.ForGenerators(
          first_ + row, channels, *bin.middle,
          [&](auto channel, auto middle, double weight) {
            if (!ready) {
              return;
            }
            ArrayRequire(size < staging.size(), ArrayErrorCode::kBackend);
            if constexpr (compact) {
              if (auto code = weight_code(weight)) {
                staging[size++] = {as<std::uint32_t>(middle),
                                   as<std::uint16_t>(channel), *code};
              } else {
                ready = false;
                return;
              }
            } else {
              staging[size++] = Pack({middle, channel, row, weight});
            }
            ++offsets[middle];
          });
      if constexpr (compact) {
        if (!ready) {
          return false;
        }
        // One header supplies the record count for this owner row.
        staging[header].middle = as<std::uint32_t>(size - header - 1);
      }
    }
    ArrayRequire(size == staging.size(), ArrayErrorCode::kBackend);
    auto start = as<std::uint32_t>(bin.cache_begin);
    for (auto& offset : offsets) {
      const auto next = start + offset;
      offset = start;
      start = next;
    }
    if constexpr (compact) {
      auto index = 0UZ;
      for (auto row = 0UZ; row < rows_; ++row) {
        const auto count = staging[index++].middle;
        const auto end = index + count;
        while (index < end) {
          const auto [middle, channel, code] = staging[index++];
          store(offsets[middle]++, PackRowChannel({middle, channel, row, 0.}),
                code);
        }
      }
    } else {
      for (const auto& entry : staging) {
        const Link link{entry.middle, entry.row_channel & channel_mask_,
                        entry.row_channel >> channel_shift_, entry.weight};
        if (!encode(offsets[entry.middle]++, link)) {
          return false;
        }
      }
    }
    // The fill cursors now hold the ends of their rows.
    std::move_backward(offsets.begin(), offsets.end() - 1, offsets.end());
    offsets.front() = as<std::uint32_t>(bin.cache_begin);
    return true;
  }

  template <class Code, class Store>
  std::optional<bool> FillRunCache(const Bin& bin,
                                   std::span<std::uint32_t> offsets,
                                   std::size_t bytes, Allocator allocator,
                                   const Code& code, const Store& store) const {
    if (!owner_.CanBatchGenerators() || !bin.middle->CanBatchGenerators() ||
        bytes / sizeof(std::uint32_t) < bin.cached_rows) {
      return std::nullopt;
    }
    BudgetAllocator<true> budget(allocator, bytes);
    PmrResource resource(budget.GetAllocator());
    try {
      const auto runs =
          bin.middle->PrepareGeneratorRuns(owner_, Channels(bin), &resource);
      std::pmr::vector<std::uint32_t> cursors(bin.cached_rows, 0U, &resource);
      // A worker owns complete intermediate rows. Keep the two scattered
      // link streams for its current slice within the private cache.
      const auto visit = [&](auto use) {
        constexpr auto kRows = 512UZ;
        const auto workers = as<int>(std::min(
            as<std::size_t>(threads_), 1 + (bin.cached_rows - 1) / kRows));
        ForEachWorker(workers, [&](int id, int team) {
          auto first = PartitionOffset(bin.cached_rows, team, id);
          const auto end = PartitionOffset(bin.cached_rows, team, id + 1);
          while (first < end) {
            const auto limit = std::min(first + kRows, end);
            use(first, limit);
            first = limit;
          }
        });
      };
      // Difference counts modulo 2^32. Each prefix is bounded by the
      // preflighted total number of links in this indexed cache.
      visit([&](auto first, auto end) {
        runs.Visit(first, end, first_, first_ + rows_,
                   [&](auto m, auto, auto count, auto, double) {
                     ++cursors[m];
                     if (m + count < end) {
                       --cursors[m + count];
                     }
                   });
        std::uint32_t sum = 0;
        for (auto i = first; i < end; ++i) {
          cursors[i] = sum += cursors[i];
        }
      });
      auto base = bin.cache_begin;
      offsets.front() = as<std::uint32_t>(base);
      for (auto i = 0UZ; i < bin.cached_rows; ++i) {
        const auto count = cursors[i];
        cursors[i] = as<std::uint32_t>(base);
        base += count;
        ArrayRequire(base <= bin.cache_end, ArrayErrorCode::kBackend);
        offsets[i + 1] = as<std::uint32_t>(base);
      }
      ArrayRequire(base == bin.cache_end, ArrayErrorCode::kBackend);
      std::atomic<bool> ready{true};
      visit([&](auto first, auto end) {
        runs.Visit(first, end, first_, first_ + rows_,
                   [&](auto m, auto row, auto count, auto channel, double w) {
                     if (const auto weight = code(w)) {
                       for (auto j = 0UZ; j < count; ++j) {
                         const auto index = cursors[m + j]++;
                         ArrayRequire(index < offsets[m + j + 1],
                                      ArrayErrorCode::kBackend);
                         store(index, PackRowChannel({0, channel, row + j, 0.}),
                               *weight);
                       }
                     } else {
                       ready.store(false, std::memory_order_relaxed);
                     }
                   });
      });
      return ready.load(std::memory_order_relaxed);
    } catch (const std::bad_alloc&) {
      // The optional paired graph and cursors share the link cache budget.
      return std::nullopt;
    }
  }

  template <class Encode, class Code = std::nullptr_t,
            class Store = std::nullptr_t>
  bool FillIndexedCache(std::span<std::uint32_t> offsets,
                        std::size_t scratch_bytes, Allocator allocator,
                        Encode&& encode, const Code& weight_code = nullptr,
                        const Store& store = nullptr) {
    constexpr bool compact = !std::same_as<Code, std::nullptr_t>;
    using Record = std::conditional_t<compact, StagedWeightLink, PackedLink>;
    constexpr auto kMaxChannel = std::numeric_limits<std::uint16_t>::max();
    const auto headers = compact ? rows_ : 0;
    const auto capacity = scratch_bytes / sizeof(Record);
    for (auto& bin : bins_) {
      if (bin.cache_begin == bin.cache_end) {
        continue;
      }
      const auto row_offsets =
          offsets.subspan(bin.offset_begin, bin.cached_rows + 1);
      const auto size = bin.cache_end - bin.cache_begin;
      if constexpr (compact) {
        if (auto filled = FillRunCache(bin, row_offsets, scratch_bytes,
                                       allocator, weight_code, store)) {
          if (!*filled) {
            return false;
          }
          continue;
        }
      }
      if (size <= capacity && headers <= capacity - size &&
          (!compact || bin.channels - 1 <= kMaxChannel) &&
          bin.cached_rows == bin.Dimension() && rows_ <= bin.Dimension() / 3 &&
          owner_.CanCountAllGeneratorLinks()) {
        auto staging =
            Buffer<Record>::CreateForOverwrite(allocator, size + headers);
        if (staging) {
          if (!FillForwardIndexedBin(bin, row_offsets, staging.Value().Span(),
                                     encode, weight_code, store)) {
            return false;
          }
          continue;
        }
      }
      auto index = bin.cache_begin;
      std::size_t middle = 0;
      if (!Enumerate(bin, 0, bin.cached_rows, [&](Link link) {
            ArrayRequire(index < bin.cache_end, ArrayErrorCode::kBackend);
            while (middle <= link.middle) {
              row_offsets[middle++] = as<std::uint32_t>(index);
            }
            return encode(index++, link);
          })) {
        return false;
      }
      ArrayRequire(index == bin.cache_end, ArrayErrorCode::kBackend);
      std::ranges::fill(row_offsets.subspan(middle), as<std::uint32_t>(index));
    }
    return true;
  }

  LinkPage CachedPage(const Bin& bin, std::size_t first,
                      std::size_t end) const {
    if (bin.cache_begin == bin.cache_end) {
      return {{}, end, {}, {}};
    }
    if (cache_offsets_.Size()) {
      return {{},
              end,
              {},
              cache_offsets_.Span().subspan(bin.offset_begin + first,
                                            end - first + 1),
              first};
    }
    const auto length = bin.cache_end - bin.cache_begin;
    // Gather and scatter reuse the same page-bounded slice.
    const auto interval = [&]<class Entry>(std::span<const Entry> cache) {
      const auto links = cache.subspan(bin.cache_begin, length);
      const auto begin =
          std::ranges::lower_bound(links, first, {}, &Entry::middle);
      const auto finish =
          std::ranges::lower_bound(begin, links.end(), end, {}, &Entry::middle);
      return std::span<const Entry>(begin, finish);
    };
    if (packed_cache_.Size()) {
      return {{}, end, interval(packed_cache_.Span()), {}};
    }
    return {interval(cache_.Span()), end, {}, {}};
  }

  std::uint32_t PackRowChannel(Link link) const {
    const auto row_channel =
        (std::uint64_t{link.row} << channel_shift_) | link.channel;
    return as<std::uint32_t>(row_channel);
  }

  PackedLink Pack(Link link) const {
    return {as<std::uint32_t>(link.middle), PackRowChannel(link), link.weight};
  }

  template <class Entry>
  LinkPage StagePage(Bin& bin, std::size_t first, std::size_t end,
                     std::span<Entry> scratch) {
    if (scratch.empty()) {
      return {{}, first, {}, {}};
    }
    std::size_t size = 0, replay = end;
    Enumerate(bin, first, end, [&](Link link) {
      if (size == scratch.size()) {
        replay = link.middle;
        return false;
      }
      if constexpr (std::same_as<Entry, PackedLink>) {
        scratch[size++] = Pack(link);
      } else {
        scratch[size++] = link;
      }
      return true;
    });
    auto ready = std::span<const Entry>(scratch.first(size));
    if (replay != end) {
      // Drop any incomplete row so gather and scatter replay it in order.
      const auto complete =
          std::ranges::lower_bound(ready, replay, {}, &Entry::middle);
      ready = ready.first(complete - ready.begin());
    }
    if constexpr (std::same_as<Entry, PackedLink>) {
      return {{}, replay, ready, {}};
    } else {
      return {ready, replay, {}, {}};
    }
  }

  LinkPage PreparePage(Bin& bin, std::size_t first, std::size_t end) {
    if (!rows_) {
      return {{}, end, {}, {}};
    }
    if (end <= bin.cached_rows) {
      return CachedPage(bin, first, end);
    }
    first = std::max(first, bin.cached_rows);
    if (packed_page_links_.Size()) {
      return StagePage(bin, first, end, packed_page_links_.Span());
    }
    return StagePage(bin, first, end, page_links_.Span());
  }

  template <class F>
  void VisitPage(Bin& bin, LinkPage links, std::size_t end, F&& use) {
    if (!links.offsets.empty()) {
      const auto visit = [&](auto load) {
        for (std::size_t i = 1; i < links.offsets.size(); ++i) {
          const auto middle = links.first + i - 1;
          for (auto j = links.offsets[i - 1]; j < links.offsets[i]; ++j) {
            const auto [row_channel, weight] = load(j);
            use(Link{middle, row_channel & channel_mask_,
                     row_channel >> channel_shift_, weight});
          }
        }
      };
      if (weight_codes_.Size()) {
        const auto* addresses = links.transposed ? middle_addresses_.Data()
                                                 : shared_addresses_.Data();
        const auto* codes =
            links.transposed ? middle_codes_.Data() : weight_codes_.Data();
        const auto* weights = weights_.Data();
        visit([&](std::size_t j) {
          return std::pair{addresses[j], weights[codes[j]]};
        });
      } else {
        visit([&](std::size_t j) {
          const auto& entry = indexed_cache_.Data()[j];
          return std::pair{entry.row_channel,
                           std::bit_cast<double>(entry.weight)};
        });
      }
      return;
    }
    for (const auto& link : links.ready) {
      use(link);
    }
    for (const auto& link : links.packed) {
      use(Link{link.middle, link.row_channel & channel_mask_,
               link.row_channel >> channel_shift_, link.weight});
    }
    if (links.replay_begin < end) {
      Enumerate(bin, links.replay_begin, end, [&](Link link) {
        use(link);
        return true;
      });
    }
  }

  template <class F>
  void VisitSigmaPage(Bin& bin, LinkPage links, std::size_t first,
                      std::size_t end, F&& use) {
    const auto visit = [&](auto&& emit) {
      // A merged panel can cross an owner-local cache boundary.
      if (first < bin.cached_rows && bin.cached_rows < end) {
        VisitPage(bin, CachedPage(bin, first, bin.cached_rows), bin.cached_rows,
                  emit);
      }
      VisitPage(bin, links, end, emit);
    };
    const auto mapping = SigmaIndices(bin);
    if (mapping.empty() || links.transposed) {
      visit(use);
    } else {
      visit([&](Link link) {
        link.channel = mapping[link.channel];
        use(link);
      });
    }
  }

  template <class F>
  void Visit(Bin& bin, std::size_t first, std::size_t count, F&& use) {
    if (!rows_) {
      return;
    }
    const auto end = first + count;
    if (first < bin.cached_rows) {
      const auto cached_end = std::min(end, bin.cached_rows);
      VisitPage(bin, CachedPage(bin, first, cached_end), cached_end, use);
      first = cached_end;
    }
    if (first < end) {
      Enumerate(bin, first, end, [&](Link link) {
        use(link);
        return true;
      });
    }
  }

  template <class Use>
  static void WithRootCount(std::size_t roots, Use&& use) {
    if (roots == 1) {
      use(std::integral_constant<std::size_t, 1>{});
    } else if (roots == 2) {
      use(std::integral_constant<std::size_t, 2>{});
    } else {
      use(roots);
    }
  }

  template <bool staged = false, class Read>
  void Gather(Bin& bin, std::size_t first, std::size_t count, std::size_t roots,
              std::span<T> packed, Read&& read, LinkPage links = {}) {
    const auto channels = staged ? SigmaChannels(bin).size() : bin.channels;
    std::ranges::fill(packed, T{});
    WithRootCount(roots, [&](auto nroots) {
      const auto lanes = std::size_t(nroots);
      const auto pack = [&](Link link) {
        // The prepared panel stores [middle, root, channel] in row-major order.
        const auto lane =
            (link.middle - first) * lanes * channels + link.channel;
        for (std::size_t j = 0; j < lanes; ++j) {
          packed[lane + j * channels] += T(link.weight) * read(link.row, j);
        }
      };
      if constexpr (staged) {
        VisitSigmaPage(bin, links, first, first + count, pack);
      } else {
        Visit(bin, first, count, pack);
      }
    });
  }

  template <bool hermitian>
  void AccumulateDensity(std::span<const Channel> left_channels,
                         NDArray<const T, 2> left,
                         std::span<const Channel> right_channels,
                         NDArray<const T, 2> right, NDArray<T, 2> one,
                         NDArray<T, 4> two, NDArray<T, 2> gram) {
    const auto adjoint = left.Adjoint();
    for (std::size_t first = 0; first < left_channels.size();) {
      const auto count = std::min(tile_rows_, left_channels.size() - first);
      const auto columns = hermitian ? first + count : right_channels.size();
      const auto rows = NDArraySlice::Range(first, first + count);
      const auto prefix = NDArraySlice::Range(0, columns);
      const auto block =
          gram.Size() ? gram.SliceAxis(0, rows).SliceAxis(1, prefix)
                      : NDArray<T, 2>(coefficients_.Span(), {count, columns});
      const auto left_tile = adjoint.SliceAxis(0, rows);
      const auto beta = T(gram.Size() != 0);
      if constexpr (hermitian) {
        MatmulInto(left_tile, right.SliceAxis(1, prefix), block, {}, T{1},
                   beta);
      } else {
        MatmulInto(left_tile, right, block, {}, T{1}, beta);
      }
      if (!gram.Size()) {
        StoreDensityTile<hermitian>(left_channels, right_channels,
                                    block.AsConst(), first, one, two);
      }
      first += count;
    }
  }

  template <bool hermitian>
  void StoreDensityTile(std::span<const Channel> left_channels,
                        std::span<const Channel> right_channels,
                        NDArray<const T, 2> block, std::size_t first,
                        NDArray<T, 2> one, NDArray<T, 4> two) {
    const auto inverse_electrons = 1. / as<double>(electrons_);
    for (std::size_t i = 0; i < block.shape()[0]; ++i) {
      const auto [p, r] = left_channels[first + i];
      const auto end = hermitian ? first + i + 1 : block.shape()[1];
      for (std::size_t j = 0; j < end; ++j) {
        const auto [s, q] = right_channels[j];
        const auto product = block.At({i, j});
        if (electrons_ > 1) {
          two.At({p, q, r, s}) += product;
        }
        // The left diagonal channels sum to N times the bra.
        if (p == r) {
          one.At({q, s}) += inverse_electrons * product;
        }
        if constexpr (hermitian) {
          if (s == q && j != first + i) {
            one.At({r, p}) += inverse_electrons * ArrayConjugate(product);
          }
        }
      }
    }
  }

  NDArray<const T, 2> Contract(const Bin& bin, NDArray<const T, 2> gathered,
                               std::optional<std::size_t>& prepared_bin,
                               std::span<T> panels = {},
                               std::span<T> coeff = {}) {
    const auto channels = SigmaChannels(bin);
    const auto n = channels.size();
    if (panels.empty()) {
      panels = panels_.Span();
    }
    if (coeff.empty()) {
      coeff = coefficients_.Span();
    }
    const NDArray<T, 2> output(panels.last(panels.size() / 2),
                               {gathered.shape()[0], n});
    // E_pq E_rs normal ordering contributes -δ_qr E_ps. Since sum E_kk
    // acts as N, the corrected one-body term fits the same contraction.
    const auto scale = .5 / as<double>(electrons_);
    const bool whole = n <= coeff.size() / n;
    const bool pack = !whole || prepared_bin != bin.first;
    for (std::size_t first = 0; first < n;) {
      const auto count = std::min(tile_rows_, n - first);
      // Fix (p,q) while packing the trailing ERI axes into one row.
      const auto slots = coeff.subspan(whole ? first * n : 0);
      const NDArray<T, 2> block(slots, {count, n});
      if (pack) {
        const auto strides = eri_.strides();
        const auto orbitals = one_.shape()[1];
        for (std::size_t i = 0; i < count; ++i) {
          const auto [q, p] = channels[first + i];
          const auto pq =
              std::ptrdiff_t(p) * strides[0] + std::ptrdiff_t(q) * strides[1];
          const auto pq_correction = scale * one_.data()[p * orbitals + q];
          auto* const row = block.data() + i * n;
          for (std::size_t j = 0; j < n; ++j) {
            const auto [r, s] = channels[j];
            auto value = .5 * eri_.Read(pq + std::ptrdiff_t(r) * strides[2] +
                                        std::ptrdiff_t(s) * strides[3]);
            if (p == q) {
              value += scale * one_.data()[r * orbitals + s];
            }
            if (r == s) {
              value += pq_correction;
            }
            row[j] = value;
          }
        }
      }
      MatmulInto(
          gathered, block.AsConst().TransposeView({1, 0}),
          output.SliceAxis(1, NDArraySlice::Range(first, first + count)));
      first += count;
    }
    if (whole) {
      prepared_bin = bin.first;
    } else {
      prepared_bin.reset();
    }
    return output.AsConst();
  }

  Space& owner_;
  NDArray<const T, 4> eri_;
  std::uint16_t irrep_;
  std::size_t electrons_, page_rows_, tile_rows_, roots_;
  std::size_t first_ = 0, rows_ = 0;
  int threads_ = 1, workers_ = 1;
  std::size_t worker_stride_ = 0, worker_roots_ = 0;
  Buffer<T> work_;
  bool collectively_cached_ = false, collectively_staged_ = false;
  bool cached_masks_ready_ = false;
  bool packed_links_ = false;
  int channel_shift_ = 0;
  std::uint32_t channel_mask_ = 0;
  std::array<Bin, Group::kIrrepCount> bins_{};
  Buffer<std::uint64_t> mask_, paged_masks_;
  Buffer<PanelOwnership> node_owners_;
  Buffer<std::uint64_t> rank_masks_, rank_metadata_;
  Buffer<int> rank_layout_;
  Buffer<T> rank_panel_;
  Buffer<ReplayPacket> replay_packets_;
  Buffer<std::uint32_t> replay_links_, replay_offsets_;
  Buffer<std::uint16_t> replay_codes_;
  std::size_t replay_offset_stride_ = 0;
  Buffer<std::uint32_t> replay_rows_;
  Buffer<T> replay_values_;
  Buffer<double> replay_weights_;
  Buffer<Channel> channels_, folded_channels_;
  Buffer<std::size_t> folded_indices_;
  Buffer<T> effective_, panels_, coefficients_;
  NDArray<const T, 2> one_;
  Buffer<Link> cache_, page_links_;
  Buffer<PackedLink> packed_cache_, packed_page_links_;
  Buffer<IndexedLink> indexed_cache_;
  Buffer<std::uint32_t> shared_addresses_;
  Buffer<std::uint16_t> weight_codes_;
  Buffer<double> weights_;
  Buffer<std::uint32_t> cache_offsets_;
  Buffer<std::uint32_t> middle_offsets_, middle_addresses_;
  Buffer<std::uint16_t> middle_codes_;
  Buffer<T> vectors_;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_CSF_SIGMA_HPP
