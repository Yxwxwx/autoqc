#ifndef AUTOQC_CI_PAIR_STORAGE_HPP
#define AUTOQC_CI_PAIR_STORAGE_HPP

#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/point_group.hpp"
#include "utils/scratch.hpp"

#if defined(AUTOQC_USE_HDF5)
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "ci/integrals.hpp"
#include "mol/mole_builder.hpp"
#include "utils/double_group.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"

namespace autoqc {

// Disposable rank-local canonical integrals. Keep this owner and its scratch
// session alive throughout the solve. It serves one caller thread at a time;
// all reads use preallocated row pages and bounded HDF5 I/O buffers.
template <LapackScalar T>
class CIPairScratch {
 public:
  CIPairScratch(const Mole& molecule, ScratchSession& session, ScratchFileId id,
                std::size_t modes, std::size_t rows,
                std::size_t io_bytes = 64UZ * 1024, HdfCacheLimits limits = {},
                StorageFaults* faults = nullptr)
      : owner_(molecule.ResourceOwner()),
        sieve_bytes_(limits.sieve_bytes),
        file_(Open(session, id, modes, rows, io_bytes, limits, faults)),
        first_{pairs_, pairs_} {}

  ~CIPairScratch() = default;
  CIPairScratch(const CIPairScratch&) = delete;
  CIPairScratch& operator=(const CIPairScratch&) = delete;

  void WriteRows(std::size_t first, NDArray<const T, 2> rows) {
    const auto count = rows.shape()[0];
    ArrayRequire(!sealed_ && !addresses_.Size() && first == written_ &&
                     count > 0 && count <= rows_ && count <= pairs_ - first &&
                     rows.shape()[1] == pairs_,
                 ArrayErrorCode::kLayout);
    if (!dataset_) {
      dataset_.emplace(file_, pairs_, "canonical_pairs");
    }
    dataset_->data.WriteBlock({first, 0}, rows, *io_);
    written_ += count;
  }

  void Seal() {
    ArrayRequire(!sealed_ && !addresses_.Size() && written_ == pairs_,
                 ArrayErrorCode::kLayout);
    if (dataset_) {
      (void)VisitHermitianBlocks(dataset_->data, {}, false, false);
    }
    Finish();
  }

  CIPairRowsView<T> View() & {
    ArrayRequire(sealed_, ArrayErrorCode::kLayout);
    return Binding();
  }

  CIPairRowsTarget<T> Target() & {
    ArrayRequire(!sealed_ && !addresses_.Size() && written_ == 0,
                 ArrayErrorCode::kLayout);
    return {Binding(),
            rows_,
            [](void* self, std::size_t row, NDArray<const T, 2> values) {
              static_cast<CIPairScratch*>(self)->WriteRows(row, values);
            },
            [](void* self) { static_cast<CIPairScratch*>(self)->Seal(); },
            [](void* self, CINativeCovariance covariance) {
              static_cast<CIPairScratch*>(self)->SealNative(covariance);
            },
            [](void* self, std::span<const std::uint16_t> charges,
               std::size_t capacity) {
              return static_cast<CIPairScratch*>(self)->PrepareCharges(
                  charges, capacity);
            },
            [](void* self, std::size_t group, std::size_t first,
               NDArray<const T, 2> values) {
              static_cast<CIPairScratch*>(self)->WriteCharge(group, first,
                                                             values);
            }};
  }

  const IOStats& Stats() const {
    return io_->Stats();
  }

  std::size_t StoredBytes() const {
    ArrayRequire(sealed_, ArrayErrorCode::kLayout);
    auto elements = 0UZ;
    if (addresses_.Size()) {
      for (const auto& block : charges_) {
        elements =
            ArraySizeAdd(elements, ArrayMultiply(block.size, block.size));
      }
    } else {
      elements = ArrayMultiply(pairs_, pairs_);
    }
    return ArrayMultiply(elements, sizeof(T));
  }

 private:
  using Data = HdfDataset<T, 2>;

  struct Dataset {
    Dataset(ScratchFile& file, std::size_t pairs, std::string_view name)
        : data(file.Create<T, 2>(name, {{pairs, pairs}})) {}
    Data data;
  };
  struct ChargeBlock {
    std::size_t first = 0, size = 0, written = 0;
    std::optional<Dataset> dataset;
  };
  using Reservation =
      decltype(std::declval<const MoleOwner&>().ReserveExternalBytes(
          std::size_t{}));

  std::size_t PrepareCharges(std::span<const std::uint16_t> labels,
                             std::size_t capacity) {
    ArrayRequire(
        !sealed_ && !dataset_ && !addresses_.Size() && labels.size() == pairs_,
        ArrayErrorCode::kLayout);
    std::array<std::size_t,
               DoublePointGroupTable<PointGroup::kC2h>::kIrrepCount>
        counts{};
    for (const auto label : labels) {
      ArrayRequire(label < counts.size(), ArrayErrorCode::kLayout);
      ++counts[label];
    }
    const auto groups = std::ranges::count_if(counts, [](auto n) { return n; });
    ArrayRequire(groups > 1, ArrayErrorCode::kLayout);
    const auto width = *std::ranges::max_element(counts);
    const auto stage = ArrayMultiply(rows_, width);
    const auto external = ArrayMultiply(groups - 1, sieve_bytes_);
    const auto bytes = ArraySizeAdd(
        external,
        ArraySizeAdd(
            ArrayMultiply(pairs_,
                          sizeof(CIPairBlockAddress) + sizeof(std::size_t)),
            ArraySizeAdd(ArrayMultiply(stage, sizeof(T)),
                         ArrayMultiply(width, sizeof(CINativePartner)))));
    ArrayRequire(
        bytes <= std::min(capacity, owner_->AvailableBytes(
                                        file_.File().Context().MemoryLimit())),
        ArrayErrorCode::kWorkspace);
    if (external) {
      charge_admission_.emplace(owner_->ReserveExternalBytes(external));
    }
    const auto allocator = owner_->GetAllocator();
    addresses_ = AllocateSolverBuffer<CIPairBlockAddress>(allocator, pairs_);
    order_ = AllocateSolverBuffer<std::size_t>(allocator, pairs_);
    charge_stage_ = AllocateSolverBuffer<T>(allocator, stage);
    charge_partners_ = AllocateSolverBuffer<CINativePartner>(allocator, width);
    auto first = 0UZ;
    for (auto g = 0UZ; g < counts.size(); ++g) {
      auto& block = charges_[g];
      block.first = first;
      block.size = counts[g];
      first += counts[g];
      if (block.size) {
        std::array<char, 32> name{};
        const auto written =
            msg::format_to_n(name.data(), name.size(), "pair_charge_{}", g);
        block.dataset.emplace(file_, block.size,
                              std::string_view(name.data(), written.size));
      }
    }
    counts.fill(0);
    for (auto i = 0UZ; i < pairs_; ++i) {
      const auto g = labels[i];
      const auto local = counts[g]++;
      addresses_.Data()[i] = {g, local};
      order_.Data()[charges_[g].first + local] = i;
    }
    return bytes;
  }

  void WriteCharge(std::size_t group, std::size_t first,
                   NDArray<const T, 2> values) {
    ArrayRequire(!sealed_ && addresses_.Size() && group < charges_.size(),
                 ArrayErrorCode::kLayout);
    auto& block = charges_[group];
    const auto count = values.shape()[0];
    ArrayRequire(block.dataset && first == block.written && count &&
                     count <= rows_ && count <= block.size - first &&
                     values.shape()[1] == block.size,
                 ArrayErrorCode::kLayout);
    block.dataset->data.WriteBlock({first, 0}, values, *io_);
    block.written += count;
  }

  std::span<const std::size_t> Order(const ChargeBlock& block) const {
    return order_.Span().subspan(block.first, block.size);
  }

  void Finish() {
    file_.Flush();
    sealed_ = true;
  }

  void SealNative(CINativeCovariance covariance) {
    ArrayRequire(!sealed_, ArrayErrorCode::kLayout);
    covariance.Validate(pairs_);
    if (addresses_.Size()) {
      for (const auto& block : charges_) {
        ArrayRequire(block.written == block.size, ArrayErrorCode::kLayout);
      }
      for (auto g = 0UZ; g < charges_.size(); ++g) {
        auto& block = charges_[g];
        if (!block.dataset) {
          continue;
        }
        const auto order = Order(block);
        if (!covariance.partners.empty()) {
          const auto partners = charge_partners_.Span().first(block.size);
          for (auto i = 0UZ; i < order.size(); ++i) {
            const auto [index, negative] = covariance.partners[order[i]];
            const auto address = addresses_.Data()[index];
            ArrayRequire(address.block == g, ArrayErrorCode::kLayout);
            partners[i] = {address.local, negative};
          }
          NormalizeNative(block.dataset->data, order,
                          {partners, covariance.conjugate});
        } else {
          NormalizeNative(block.dataset->data, order, {});
        }
      }
    } else {
      ArrayRequire(written_ == pairs_, ArrayErrorCode::kLayout);
      if (dataset_) {
        NormalizeNative(dataset_->data, {}, covariance);
      }
    }
    Finish();
  }

  void NormalizeNative(Data& data, std::span<const std::size_t> order,
                       CINativeCovariance covariance) {
    const bool hermitian = VisitHermitianBlocks(data, order, true, false);
    const bool covariant = VisitCovariantRows(data, covariance, false);
    if (!hermitian || !covariant) {
      (void)VisitCovariantRows(data, covariance, true);
      (void)VisitHermitianBlocks(data, order, true, true);
    }
  }

  bool VisitHermitianBlocks(Data& data, std::span<const std::size_t> order,
                            bool native, bool project) {
    const auto extent = data.Describe().shape[0];
    bool valid = true;
    const auto compare = [&](T& a, T& b) {
      if (native) {
        valid &= CINativeHermitianEntries(a, b, project);
      } else {
        CheckHermitian(a, b);
      }
    };
    // Read rectangular blocks in both orientations. This visits O(P²)
    // coefficients even if the full matrix exceeds the row page capacity.
    for (auto a = 0UZ; a < extent; a += rows_) {
      const auto height = std::min(rows_, extent - a);
      for (std::size_t b = 0; b <= a; b += rows_) {
        const auto width = std::min(rows_, extent - b);
        const NDArray<T, 2> block(Page(0), {height, width});
        data.ReadBlockInto({a, b}, block, *io_);
        if (a == b) {
          for (std::size_t i = 0; i < height; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
              compare(block.At({i, j}), block.At({j, i}));
            }
            const auto row = order.empty() ? a + i : order[a + i];
            diagonal_.Data()[row] = block.At({i, i});
          }
        } else {
          const NDArray<T, 2> mirror(Page(1), {width, height});
          data.ReadBlockInto({b, a}, mirror, *io_);
          for (std::size_t i = 0; i < height; ++i) {
            for (std::size_t j = 0; j < width; ++j) {
              compare(block.At({i, j}), mirror.At({j, i}));
            }
          }
          if (project) {
            data.WriteBlock({b, a}, mirror.AsConst(), *io_);
          }
        }
        if (project) {
          data.WriteBlock({a, b}, block.AsConst(), *io_);
        }
      }
    }
    return valid;
  }

  bool VisitCovariantRows(Data& data, CINativeCovariance covariance,
                          bool project) {
    const auto extent = data.Describe().shape[0];
    bool valid = true;
    for (auto i = 0UZ; i < covariance.partners.size(); ++i) {
      const auto other = covariance.partners[i].index;
      if (other < i) {
        continue;
      }
      const auto first = Page(0).first(extent);
      const auto second = other == i ? first : Page(1).first(extent);
      const NDArray<T, 2> row(first, {1, extent}), partner(second, {1, extent});
      data.ReadBlockInto({i, 0}, row, *io_);
      if (other != i) {
        data.ReadBlockInto({other, 0}, partner, *io_);
      }
      valid &= CINativeCovariantRows(first, second, i, covariance, project);
      if (project) {
        data.WriteBlock({i, 0}, row.AsConst(), *io_);
        if (other != i) {
          data.WriteBlock({other, 0}, partner.AsConst(), *io_);
        }
      }
    }
    return valid;
  }

  ScratchFile Open(ScratchSession& session, ScratchFileId id, std::size_t modes,
                   std::size_t rows, std::size_t io_bytes,
                   const HdfCacheLimits& limits, StorageFaults* faults) {
    auto& context = session.Context();
    context.MatchWords(std::array<std::uint64_t, 3>{modes, rows, io_bytes});
    context.Validate([&] {
      pairs_ = PairCount(modes, PairKind::kAntisymmetric);
      rows_ = std::min(rows, pairs_);
      page_elements_ = ArrayMultiply(rows_, pairs_);
      admission_.emplace(Admit(session, io_bytes, limits));
      cache_ = AllocateSolverBuffer<T>(owner_->GetAllocator(),
                                       ArrayMultiply(2, page_elements_));
      diagonal_ = AllocateSolverBuffer<T>(owner_->GetAllocator(), pairs_);
      io_.emplace(owner_->GetAllocator(), io_bytes);
    });
    return session.Open(id, HdfFileMode::kCreateExclusive, 0, limits, faults);
  }

  Reservation Admit(ScratchSession& session, std::size_t io_bytes,
                    const HdfCacheLimits& limits) const {
    ArrayRequire(owner_ && session.Scope() != StorageScope::kShared &&
                     (pairs_ == 0 || rows_ != 0),
                 ArrayErrorCode::kLayout);
    const auto external = ArraySizeAdd(
        sizeof(*this),
        ArraySizeAdd(limits.chunk_bytes,
                     ArraySizeAdd(limits.metadata_bytes, limits.sieve_bytes)));
    const auto transfer = IOPlan<T, 2>::Query(io_bytes);
    const auto work = ArraySizeAdd(
        ArrayMultiply(ArraySizeAdd(ArrayMultiply(2, page_elements_), pairs_),
                      sizeof(T)),
        ArraySizeAdd(transfer.packed_bytes, transfer.converted_bytes));
    const auto available =
        owner_->AvailableBytes(session.Context().MemoryLimit());
    ArrayRequire(ArraySizeAdd(external, work) <= available,
                 ArrayErrorCode::kWorkspace);
    return owner_->ReserveExternalBytes(external);
  }

  CIPairRowsView<T> Binding() {
    return {this, diagonal_.Span(), cache_.Span(),
            [](void* self, std::size_t row) {
              return static_cast<CIPairScratch*>(self)->ReadRow(row);
            },
            [](void* self) {
              ArrayRequire(static_cast<CIPairScratch*>(self)->sealed_,
                           ArrayErrorCode::kLayout);
            }};
  }

  static void CheckHermitian(T a, T b) {
    ArrayRequire(CIHamiltonianView<T>::Equal(a, ArrayConjugate(b)),
                 ArrayErrorCode::kNumeric);
  }

  std::span<T> Page(std::size_t page) {
    return cache_.Span().subspan(page * page_elements_, page_elements_);
  }

  void ReadChargePage(std::size_t begin, std::size_t count,
                      NDArray<T, 2> output) {
    FillInto(output, T{});
    for (auto& block : charges_) {
      if (!block.dataset) {
        continue;
      }
      const auto order = Order(block);
      const auto first = std::ranges::lower_bound(order, begin);
      const auto last =
          std::ranges::lower_bound(first, order.end(), begin + count);
      if (first == last) {
        continue;
      }
      const auto offset = as<std::size_t>(first - order.begin());
      const auto height = as<std::size_t>(last - first);
      const NDArray<T, 2> tile(charge_stage_.Span(), {height, block.size});
      block.dataset->data.ReadBlockInto({offset, 0}, tile, *io_);
      for (auto i = 0UZ; i < height; ++i) {
        auto* row = output.data() + (first[i] - begin) * pairs_;
        for (auto j = 0UZ; j < order.size(); ++j) {
          row[order[j]] = tile.At({i, j});
        }
      }
    }
  }

  std::span<const T> ReadRow(std::size_t row) {
    file_.File().Context().CheckThread();
    ArrayRequire(sealed_ && row < pairs_, ArrayErrorCode::kBounds);
    const auto begin = row - row % rows_;
    if (first_[last_] != begin) {
      last_ ^= 1UZ;
      if (first_[last_] != begin) {
        first_[last_] = pairs_;
        const auto count = std::min(rows_, pairs_ - begin);
        const NDArray<T, 2> output(Page(last_), {count, pairs_});
        if (addresses_.Size()) {
          ReadChargePage(begin, count, output);
        } else {
          dataset_->data.ReadBlockInto({begin, 0}, output, *io_);
        }
        first_[last_] = begin;
      }
    }
    return Page(last_).subspan((row - begin) * pairs_, pairs_);
  }

  std::shared_ptr<const MoleOwner> owner_;
  std::size_t sieve_bytes_;
  std::size_t pairs_ = 0, rows_ = 0, page_elements_ = 0;
  std::optional<Reservation> admission_, charge_admission_;
  Buffer<T> cache_, diagonal_, charge_stage_;
  Buffer<CIPairBlockAddress> addresses_;
  Buffer<std::size_t> order_;
  Buffer<CINativePartner> charge_partners_;
  std::optional<IOPlan<T, 2>> io_;
  ScratchFile file_;
  std::optional<Dataset> dataset_;
  std::array<ChargeBlock, DoublePointGroupTable<PointGroup::kC2h>::kIrrepCount>
      charges_{};
  std::array<std::size_t, 2> first_;
  std::size_t written_ = 0, last_ = 0;
  bool sealed_ = false;
};

}  // namespace autoqc
#endif
#endif  // AUTOQC_CI_PAIR_STORAGE_HPP
