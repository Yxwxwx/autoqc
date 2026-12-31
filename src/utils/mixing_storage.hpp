#ifndef AUTOQC_UTILS_MIXING_STORAGE_HPP
#define AUTOQC_UTILS_MIXING_STORAGE_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/lapack.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"

#if defined(AUTOQC_USE_HDF5)
namespace autoqc {

// The fit keeps its orthogonalization workspace. The original history slots
// beyond the resident prefix share one explicit staging vector.
template <LapackScalar T, class Space, bool blocked = false,
          bool streamed = false>
class DiskDIISWorkspace : public MixingWorkspace<Space, Space> {
  using Base = MixingWorkspace<Space, Space>;

 public:
  static constexpr bool kExternalHistory = true;
  static constexpr bool kBlockedFit = blocked;
  static constexpr HdfCacheLimits kCache{16UZ << 10, 32UZ << 10, 16UZ << 10};
  static constexpr auto kMinimumIoBytes = 4UZ << 10;
  static constexpr auto kRowsPerBlock = 64UZ;
  static constexpr auto kRealRows = std::is_arithmetic_v<T> ? 1UZ : 2UZ;
  static_assert(!streamed || blocked);
  static_assert(!blocked || std::same_as<typename Space::Scalar, double>);

  static std::size_t FactorElements(std::size_t history) {
    const auto rows = std::max(history, kRowsPerBlock * kRealRows);
    return ArrayMultiply(history, ArraySizeAdd(ArrayMultiply(4, history),
                                               ArraySizeAdd(rows, 2)));
  }

  static std::size_t ReadElements(const Space& space) {
    return blocked ? ArrayMultiply(streamed ? 3 : 2, kRowsPerBlock)
                   : space.StorageElements(1);
  }

  static std::size_t MinimumBytes(
      const Space& space, const MixingWorkspacePlan<Space, Space>& full) {
    const auto empty = MixingWorkspacePlan<Space, Space>::Prepare(
        space, space, full.Capacity(), kMaxAllocation, 0, !blocked, !streamed);
    const auto stage = ArrayMultiply(ReadElements(space), sizeof(T));
    const auto required = ArraySizeAdd(empty.Bytes(), stage);
    const auto payload =
        blocked ? ArraySizeAdd(required,
                               ArrayMultiply(FactorElements(full.Capacity()),
                                             sizeof(double)))
                : std::min(full.Bytes(), required);
    return ArraySizeAdd(kMinimumIoBytes + sizeof(ScratchPath), payload);
  }

  DiskDIISWorkspace(const MixingWorkspacePlan<Space, Space>& plan,
                    const Space& space, std::span<std::byte> memory,
                    std::span<T> staging, std::span<double> factor,
                    ScratchSession& scratch, ScratchFileId file,
                    Allocator allocator, std::size_t io_bytes)
      : Base(plan, space, space, memory, true),
        context_(scratch.Context()),
        staging_(staging),
        factor_(factor),
        io_(context_, allocator, io_bytes),
        file_(scratch.Open(file, HdfFileMode::kCreateExclusive, 0, kCache)),
        data_(file_.template Create<T, 3>(
            "diis", {{2, plan.Capacity() - plan.ResidentHistory(),
                      space.StorageElements(1)}})) {}

  auto StateSnapshot(std::size_t index) {
    return ReadSnapshot<false>(index);
  }
  auto ErrorSnapshot(std::size_t index) {
    return ReadSnapshot<true>(index);
  }
  template <class X, class E>
  void StoreSnapshot(std::size_t index, X state, E error) {
    const auto resident = this->Plan().ResidentHistory();
    context_.Validate([&] {
      if (index < resident) {
        Base::StoreSnapshot(index, state, error);
        return;
      }
      const auto size = this->States().StorageElements(1);
      const auto block = [&](auto view) {
        ArrayRequire(view.Size() == size && view.IsContiguous(),
                     ArrayErrorCode::kLayout);
        return NDArray<const T, 3>(std::span(view.data(), size), {1, 1, size});
      };
      data_.WriteBlock({0, index - resident, 0}, block(state), io_);
      data_.WriteBlock({1, index - resident, 0}, block(error), io_);
      written_ = ArraySizeAdd(written_,
                              ArrayMultiply(2, ArrayMultiply(size, sizeof(T))));
    });
  }
  // Called by a local tile sink inside a coordinated execution phase.
  void StoreErrorBlock(std::size_t index, std::size_t offset,
                       std::span<const T> values) {
    StoreBlock<true>(index, offset, values);
  }
  void StoreStateBlock(std::size_t index, std::size_t offset,
                       std::span<const T> values)
    requires(streamed)
  {
    StoreBlock<false>(index, offset, values);
  }

  void StoreStagedState(std::size_t index) {
    const auto resident = this->Plan().ResidentHistory();
    context_.Validate([&] {
      ArrayRequire(index < this->Plan().Capacity(), ArrayErrorCode::kBounds);
      const auto candidate = this->Candidate();
      if (index < resident) {
        this->States().Copy(candidate, Base::StateSnapshot(index));
      } else {
        WriteDiskBlock(index - resident, 0, 0,
                       std::span(candidate.data(), candidate.Size()));
      }
    });
  }

  // QR overwrites this storage only after all primal panels are consumed.
  std::span<T> PrimalScratch()
    requires(blocked && std::same_as<T, double>)
  {
    return factor_;
  }

  MixingReport FitBlocks(MixingHistory history, const MixingOptions& options)
    requires(blocked)
  {
    const auto n = history.size;
    const auto square = ArrayMultiply(n, n);
    auto local = factor_.first(square);
    auto merged = factor_.subspan(square, square);
    auto remote = factor_.subspan(2 * square, square);
    auto work = factor_.subspan(3 * square);
    const auto newest = this->Position(history, n - 1);
    std::ranges::fill(local, 0.);
    context_.Validate([&] {
      const auto length = this->States().StorageElements(1);
      for (std::size_t first = 0; first < length; first += kRowsPerBlock) {
        const auto count = std::min(kRowsPerBlock, length - first);
        const auto latest = staging_.first(count);
        const auto block = staging_.subspan(kRowsPerBlock, count);
        ReadBlock<true>(newest, first, latest);
        FoldMixingRows(
            local, work, n, kRealRows * count, [&](auto panel, std::size_t c) {
              if (c + 1 != n) {
                ReadBlock<true>(this->Position(history, c), first, block);
              }
              for (std::size_t i = 0; i < count; ++i) {
                const auto value =
                    c + 1 == n ? latest[i] : block[i] - latest[i];
                panel[kRealRows * i] = std::real(value);
                if constexpr (kRealRows == 2) {
                  panel[kRealRows * i + 1] = std::imag(value);
                }
              }
            });
      }
    });
    if (context_.Size() > 1) {
      std::ranges::fill(merged, 0.);
      for (int root = 0; root < context_.Size(); ++root) {
        if (context_.Rank() == root) {
          std::ranges::copy(local, remote.begin());
        }
        context_.Broadcast(remote, root);
        context_.Validate([&] {
          FoldMixingRows(merged, work, n, n, [&](auto panel, std::size_t c) {
            std::ranges::copy(remote.subspan(c * n, n), panel.begin());
          });
        });
      }
      local = merged;
    }
    const NDArraySpace<double> projected(n);
    auto matrix = projected.Bind(local, n);
    return FitMixingMatrixInto(*this, projected, matrix,
                               projected.Column(matrix, n - 1), history,
                               options, false);
  }

  template <class Output>
  void CopyLatestState(std::size_t index, Output output)
    requires(blocked)
  {
    context_.Validate([&] {
      ArrayRequire(output.IsContiguous(), ArrayErrorCode::kLayout);
      auto values = std::span(output.data(), output.Size());
      for (std::size_t first = 0; first < values.size();
           first += kRowsPerBlock) {
        const auto count = std::min(kRowsPerBlock, values.size() - first);
        ReadBlock<false>(index, first, values.subspan(first, count));
      }
    });
  }

  double ApplyBlocks(MixingHistory history, const MixingOptions& options,
                     std::span<const double> gamma, double last)
    requires(blocked && !streamed)
  {
    const auto candidate = this->Candidate();
    const auto values = std::span(candidate.data(), candidate.Size());
    return ApplyBlocksTo(
               history, options, gamma, last,
               [&](auto first, auto count) {
                 return values.subspan(first, count);
               },
               [](std::size_t, std::span<const T>) {})
        .first;
  }

  // The sink must target an unpublished generation. A non-finite
  // extrapolation is replaced by the newest snapshot before publication.
  template <class Emit>
  MixingReport DIISBlocksInto(MixingHistory history,
                              const MixingOptions& options, Emit&& emit)
    requires(streamed)
  {
    options.Validate();
    const BlasThreadScope threads(SolverThreads(options.execution));
    double last{};
    auto report = FitDIISCoefficients(*this, history, options, last);
    const auto output = staging_.subspan(2 * kRowsPerBlock, kRowsPerBlock);
    if (report.status == SolverStatus::kConverged) {
      const auto h = this->Plan().Capacity();
      const auto gamma = this->Small().subspan(h * h, history.size - 1);
      const auto [residual, state] = ApplyBlocksTo(
          history, options, gamma, last,
          [&](auto, auto count) { return output.first(count); }, emit);
      report.fitted_residual = residual;
      if (std::isfinite(residual) && std::isfinite(state)) {
        report.extrapolated = true;
        return report;
      }
      report.status = SolverStatus::kNonfinite;
    }
    const auto newest = this->Position(history, history.size - 1);
    context_.Validate([&] {
      const auto length = this->States().StorageElements(1);
      for (std::size_t first = 0; first < length; first += kRowsPerBlock) {
        const auto values =
            output.first(std::min(kRowsPerBlock, length - first));
        ReadBlock<false>(newest, first, values);
        emit(first, std::span<const T>(values));
      }
    });
    return report;
  }

  std::size_t WrittenBytes() const {
    return written_;
  }
  std::size_t ReadBytes() const {
    return read_;
  }

 private:
  template <bool error>
  void StoreBlock(std::size_t index, std::size_t offset,
                  std::span<const T> values) {
    const auto resident = this->Plan().ResidentHistory();
    const auto length = this->States().StorageElements(1);
    ArrayRequire(index < this->Plan().Capacity() && offset <= length &&
                     values.size() <= length - offset,
                 ArrayErrorCode::kBounds);
    if (index < resident) {
      const auto view =
          error ? Base::ErrorSnapshot(index) : Base::StateSnapshot(index);
      std::ranges::copy(values, std::span(view.data(), view.Size())
                                    .subspan(offset, values.size())
                                    .begin());
    } else {
      WriteDiskBlock(index - resident, error, offset, values);
    }
  }

  double ReduceNorm(double norm) const {
    if constexpr (requires { this->Errors().ReduceLocalNorm(norm); }) {
      return this->Errors().ReduceLocalNorm(norm);
    } else {
      return norm;
    }
  }

  template <class Block, class Emit>
  std::pair<double, double> ApplyBlocksTo(MixingHistory history,
                                          const MixingOptions& options,
                                          std::span<const double> gamma,
                                          double last, Block&& block,
                                          Emit&& emit)
    requires(blocked)
  {
    const auto newest = this->Position(history, history.size - 1);
    double norm = 0., state = 0.;
    context_.Validate([&] {
      const auto length = this->States().StorageElements(1);
      for (std::size_t first = 0; first < length; first += kRowsPerBlock) {
        const auto count = std::min(kRowsPerBlock, length - first);
        auto out = block(first, count);
        auto fit = staging_.first(count);
        auto part = staging_.subspan(kRowsPerBlock, count);
        ReadBlock<false>(newest, first, out);
        ReadBlock<true>(newest, first, fit);
        for (std::size_t i = 0; i < count; ++i) {
          out[i] *= 1 - options.damping + options.damping * last;
          fit[i] *= last;
        }
        for (std::size_t c = 0; c + 1 < history.size; ++c) {
          const auto index = this->Position(history, c);
          ReadBlock<false>(index, first, part);
          for (std::size_t i = 0; i < count; ++i) {
            out[i] += (options.damping * gamma[c]) * part[i];
          }
          ReadBlock<true>(index, first, part);
          for (std::size_t i = 0; i < count; ++i) {
            fit[i] += gamma[c] * part[i];
          }
        }
        for (const auto error : fit) {
          norm = std::hypot(norm, std::abs(error));
        }
        if constexpr (streamed) {
          for (const auto value : out) {
            state = std::hypot(state, std::abs(value));
          }
        }
        emit(first, std::span<const T>(out));
      }
    });
    norm = ReduceNorm(norm);
    if constexpr (streamed) {
      state = ReduceNorm(state);
    }
    return {norm, state};
  }

  template <bool error>
  void ReadBlock(std::size_t index, std::size_t offset, std::span<T> values) {
    const auto resident = this->Plan().ResidentHistory();
    if (index < resident) {
      auto snapshot =
          error ? Base::ErrorSnapshot(index) : Base::StateSnapshot(index);
      std::ranges::copy(std::span(snapshot.data(), snapshot.Size())
                            .subspan(offset, values.size()),
                        values.begin());
    } else {
      data_.ReadBlockInto({error, index - resident, offset},
                          NDArray<T, 3>(values, {1, 1, values.size()}), io_);
      read_ = ArraySizeAdd(read_, values.size_bytes());
    }
  }

  void WriteDiskBlock(std::size_t disk_index, std::size_t field,
                      std::size_t offset, std::span<const T> values) {
    if (!values.empty()) {
      data_.WriteBlock({field, disk_index, offset},
                       NDArray<const T, 3>(values, {1, 1, values.size()}), io_);
      written_ = ArraySizeAdd(written_, values.size_bytes());
    }
  }
  template <bool error>
  NDArray<T, 1> ReadSnapshot(std::size_t index) {
    const auto resident = this->Plan().ResidentHistory();
    context_.Validate([&] {
      if (index >= resident) {
        data_.ReadBlockInto({error, index - resident, 0},
                            NDArray<T, 3>(staging_, {1, 1, staging_.size()}),
                            io_);
        read_ = ArraySizeAdd(read_, staging_.size_bytes());
      }
    });
    if (index < resident) {
      if constexpr (error) {
        return Base::ErrorSnapshot(index);
      } else {
        return Base::StateSnapshot(index);
      }
    }
    return {staging_, {staging_.size()}};
  }

  ExecutionContext& context_;
  std::span<T> staging_;
  std::span<double> factor_;
  IOPlan<T, 3> io_;
  ScratchFile file_;
  HdfDataset<T, 3> data_;
  std::size_t written_ = 0, read_ = 0;
};

struct DiskDIISStats {
  std::size_t resident_bytes = 0, written_bytes = 0, read_bytes = 0;
};

// The caller reserves the provider cache before supplying the available
// controlled capacity. The scratch session and the plan's allocator may
// share the same upstream policy.
template <LapackScalar T, bool blocked = false, bool streamed = false,
          class Space, class Use>
static DiskDIISStats WithDiskDIISWorkspace(const Space& space,
                                           const MixingOptions& options,
                                           ScratchSession& scratch,
                                           std::string_view file_name,
                                           Allocator allocator,
                                           std::size_t available, Use&& use) {
  using Workspace = DiskDIISWorkspace<T, Space, blocked, streamed>;
  using Plan = MixingWorkspacePlan<Space, Space>;
  auto& context = scratch.Context();
  constexpr auto minimum_io = Workspace::kMinimumIoBytes;
  constexpr auto maximum_io = 64UZ << 10;
  std::size_t local_io = maximum_io;
  // ScratchFile uses the session allocator for its path.
  constexpr auto metadata = sizeof(ScratchPath);
  std::optional<Plan> plan;
  Buffer<std::byte> memory;
  Buffer<T> staging;
  Buffer<double> factor;
  DiskDIISStats stats;
  context.Validate([&] {
    ArrayRequire(scratch.Scope() == StorageScope::kRankLocal,
                 ArrayErrorCode::kLayout);
    const auto count = space.StorageElements(1);
    const auto fixed = ArraySizeAdd(minimum_io, metadata);
    const auto factor_elements =
        blocked ? Workspace::FactorElements(options.history) : 0;
    const auto factor_bytes = ArrayMultiply(factor_elements, sizeof(double));
    ArrayRequire(available >= ArraySizeAdd(fixed, factor_bytes),
                 ArrayErrorCode::kWorkspace);
    const auto limit = available - fixed - factor_bytes;
    const auto query = [&](std::size_t n) {
      return Plan::Prepare(space, space, options.history, kMaxAllocation, n,
                           !blocked, !streamed);
    };
    const auto full = query(options.history);
    if (!blocked && full.Bytes() <= limit) {
      plan.emplace(full);
    } else {
      const auto staging_bytes =
          ArrayMultiply(Workspace::ReadElements(space), sizeof(T));
      ArrayRequire(
          staging_bytes <= limit && query(0).Bytes() <= limit - staging_bytes,
          ArrayErrorCode::kWorkspace);
      if (full.Bytes() <= limit - staging_bytes) {
        plan.emplace(full);
      } else {
        std::size_t first = 0, last = options.history;
        while (last - first > 1) {
          const auto middle = first + (last - first) / 2;
          if (query(middle).Bytes() <= limit - staging_bytes) {
            first = middle;
          } else {
            last = middle;
          }
        }
        plan.emplace(query(first));
      }
      auto values = Buffer<T>::CreateForOverwrite(
          allocator, Workspace::ReadElements(space));
      ArrayRequire(bool(values), ArrayErrorCode::kWorkspace);
      staging = std::move(values).Value();
    }
    local_io = std::min(maximum_io, available - metadata - plan->Bytes() -
                                        staging.Bytes() - factor_bytes);
    auto storage = plan->Allocate(allocator);
    ArrayRequire(bool(storage), ArrayErrorCode::kWorkspace);
    memory = std::move(storage).Value();
    if constexpr (blocked) {
      auto compressed =
          Buffer<double>::CreateForOverwrite(allocator, factor_elements);
      ArrayRequire(bool(compressed), ArrayErrorCode::kWorkspace);
      factor = std::move(compressed).Value();
    }
    stats.resident_bytes =
        ArrayMultiply(ArrayMultiply(2, plan->ResidentHistory()),
                      ArrayMultiply(count, sizeof(T)));
  });
  const auto io_bytes = context.MinCount(local_io);
  const auto file = scratch.Register(file_name);
  try {
    Workspace history(*plan, space, memory.Span(), staging.Span(),
                      factor.Span(), scratch, file, allocator, io_bytes);
    use(history);
    stats.written_bytes = history.WrittenBytes();
    stats.read_bytes = history.ReadBytes();
  } catch (...) {
    scratch.Remove(file);
    throw;
  }
  scratch.Remove(file);
  return stats;
}

}  // namespace autoqc
#endif
#endif
