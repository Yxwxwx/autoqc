#ifndef AUTOQC_UTILS_LINEAR_SOLVER_STORAGE_HPP
#define AUTOQC_UTILS_LINEAR_SOLVER_STORAGE_HPP

#if defined(AUTOQC_USE_HDF5)
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/ga_solver.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"

namespace autoqc {

inline constexpr HdfCacheLimits kGmresFileCache{8UZ << 10, 16UZ << 10,
                                                16UZ << 10};

inline constexpr auto kGmresFileCacheBytes = kGmresFileCache.chunk_bytes +
                                             kGmresFileCache.metadata_bytes +
                                             kGmresFileCache.sieve_bytes;

// A variable right preconditioner needs both V and Z=P(V).
// Banks expose rank-local scalar rows; the space owns all global reductions.
template <class Space, class Operator, class Preconditioner, class Bank>
SolverReport GmresHistoryInto(const Space& space, Operator&& op,
                              Preconditioner&& pre,
                              typename Space::ConstVector rhs,
                              typename Space::Vector x,
                              const LinearSolverOptions& controls,
                              SolverWorkspace<Space>& work, Bank& rows) {
  using T = typename Space::StorageScalar;
  using C = typename Space::Scalar;
  const auto needed =
      GmresWorkspaceWithVectors(space, controls, 4, kMaxAllocation);
  auto report = PrepareLinearSolve(space, rhs, x, controls, work, needed);
  const BlasThreadScope threads(SolverThreads(controls.execution));
  ValidateSolverPreconditioner(pre, space, x, work);
  if (!space.Dimension()) {
    return report;
  }
  const auto vectors = work.Vectors();
  const auto r = space.Column(vectors, 0), base = space.Column(vectors, 1),
             q = space.Column(vectors, 2), z = space.Column(vectors, 3);
  constexpr bool identity =
      std::same_as<std::remove_cvref_t<Preconditioner>, IdentityPreconditioner>;
  const auto z0 = identity ? 0UZ : ArraySizeAdd(controls.restart, 1);
  // Interleave V[j] and Z[j] so short solves stay in memory. With
  // identity preconditioning both sequences have the same row handles.
  const auto slot = [&](std::size_t i) {
    if constexpr (identity) {
      return 4 + i;
    }
    return 4 + (i < z0 ? 2 * i : 2 * (i - z0) + 1);
  };
  const auto get = [&](std::size_t i, auto v) {
    SolverLocalPhase(space, [&] {
      if (slot(i) < work.Plan().Vectors()) {
        v = space.Column(vectors, slot(i));
      } else {
        rows.Read(i, 0, std::span<T>(v.data(), v.Size()));
      }
    });
    return v;
  };
  const auto put = [&](std::size_t i, auto v) {
    SolverLocalPhase(space, [&] {
      if (slot(i) < work.Plan().Vectors()) {
        space.Copy(v, space.Column(vectors, slot(i)));
      } else {
        rows.Write(i, 0, std::span<const T>(v.data(), v.Size()));
      }
    });
  };
  return GmresIterationsInto<true>(
      space, x, controls, work, report, r, x, base, SolverContinue{},
      [&](SolverReport& status) {
        return VerifyLinearResidual(space, op, rhs, x, r, z, controls, status);
      },
      [&](auto solution, auto start, auto residual, double norm) {
        space.Copy(solution, start);
        space.Copy(residual, q);
        SolverNormalize(space, q, norm);
        put(0, q);
      },
      [&](std::size_t j, auto h, auto tmp,
          SolverReport& status) -> std::optional<OrthogonalizationReport> {
        auto v = get(j, q);
        if constexpr (!identity) {
          if (!SolverPrecondition(space, pre, v, z, {status.iterations},
                                  status)) {
            return std::nullopt;
          }
          put(z0 + j, z);
          v = z;
        }
        if (!SolverApply(space, op, v, r, status, controls.max_matvecs)) {
          return std::nullopt;
        }
        const SolverTimingScope timing(
            status.profile ? &status.timings.orthogonalization : nullptr);
        const auto orth = OrthogonalizeProjectionsInto(
            space, r, h, tmp, j + 1, controls.orthogonalization, &status.work,
            [](std::span<C>) { return false; },
            [&](std::size_t k) { return space.Dotc(get(k, q), r); },
            [&](std::size_t k, C value) { space.Axpy(-value, get(k, q), r); });
        if (orth.rank) {
          put(j + 1, r);
        }
        return orth;
      },
      [&](auto start, std::span<C> y, auto solution) {
        space.Copy(start, solution);
        for (std::size_t j = 0; j < y.size(); ++j) {
          space.Axpy(y[j], get(z0 + j, z), solution);
        }
      });
}

// Row numbers are borrowed vector handles. Only the two block buffers have
// numerical storage in this space.
template <LapackScalar T>
struct DiskKrylovRows {
  using Scalar = double;
  ExecutionContext& context;
  HdfDataset<T, 2>& data;
  IOPlan<T, 2>& io;
  std::span<T> left, right;
  std::size_t local, dimension, operator_scratch;

  std::size_t Dimension() const {
    return dimension;
  }
  std::size_t ReadOnly(std::size_t row) const {
    return row;
  }
  void Read(std::size_t row, std::size_t first, std::span<T> values) const {
    data.ReadBlockInto({row, first}, NDArray<T, 2>(values, {1, values.size()}),
                       io);
  }
  void Write(std::size_t row, std::size_t first,
             std::span<const T> values) const {
    data.WriteBlock({row, first},
                    NDArray<const T, 2>(values, {1, values.size()}), io);
  }
  void Accumulate(std::size_t row, std::size_t first,
                  std::span<const T> values) const {
    for (std::size_t i = 0; i < values.size();) {
      auto work = right.first(std::min(right.size(), values.size() - i));
      Read(row, first + i, work);
      std::ranges::transform(work, values.subspan(i, work.size()), work.begin(),
                             std::plus<T>{});
      Write(row, first + i, work);
      i += work.size();
    }
  }
  template <class F>
  void ForBlocks(const F& f) const {
    for (std::size_t first = 0; first < local;) {
      const auto n = std::min(left.size(), local - first);
      f(first, left.first(n), right.first(n));
      first += n;
    }
  }
  double Norm(std::size_t row) const {
    double norm = 0;
    context.Validate([&] {
      ForBlocks([&](auto first, auto values, auto) {
        Read(row, first, values);
        norm = std::hypot(
            norm, autoqc::Norm(NDArray<const T, 1>(values, {values.size()})));
      });
    });
    return ReduceLocalSolverNorm(context, norm);
  }
  template <class Update>
  void Transform(std::size_t source, std::size_t dest,
                 const Update& update) const {
    context.Validate([&] {
      ForBlocks([&](auto first, auto values, auto other) {
        Read(source, first, values);
        update(first, values, other);
        Write(dest, first, values);
      });
    });
  }
  void Copy(std::size_t source, std::size_t dest) const {
    Transform(source, dest, [](auto, auto, auto) {});
  }
  void Scale(double scale, std::size_t row) const {
    Transform(row, row, [&](auto, auto values, auto) {
      for (auto& value : values) {
        value *= scale;
      }
    });
  }
  static double BlockDot(std::span<T> x, std::span<T> y) {
    const NDArraySpace<T, double> local(x.size());
    return local.Dotc(NDArray<const T, 1>(x, {x.size()}),
                      NDArray<const T, 1>(y, {y.size()}));
  }
  void Add(std::size_t row, std::size_t first, double alpha,
           std::span<T> values, std::span<T> other) const {
    Read(row, first, other);
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] += alpha * other[i];
    }
  }
};

// The caller initializes RHS and solution rows and provides a synchronous
// matrix action that overwrites the specified destination row. The additional
// operator scratch row is available to all callbacks. A communicating callback
// coordinates local failures before its own collectives.
struct DiskBlockSolution {
  ScratchFileId file{};
  std::size_t row = 0;
};

template <LapackScalar T, class Operator, class Prepare, class Consume>
static SolverReport DiskBlockGmresInto(ExecutionContext& context,
                                       std::size_t local_count,
                                       std::size_t global_count, Operator&& op,
                                       LinearSolverOptions options,
                                       ScratchSession& scratch,
                                       Allocator allocator, std::size_t bytes,
                                       Prepare&& prepare, Consume&& consume,
                                       DiskBlockSolution* retained = nullptr) {
  using Space = DiskKrylovRows<T>;
  using SmallSpace = NDArraySpace<T, double>;
  enum class Row : std::uint8_t {
    kRhs,
    kX,
    kBase,
    kResidual,
    kImage,
    kOperatorScratch,
    kBasis
  };
  constexpr std::size_t rhs = std::to_underlying(Row::kRhs);
  constexpr std::size_t x = std::to_underlying(Row::kX);
  constexpr std::size_t base = std::to_underlying(Row::kBase);
  constexpr std::size_t residual = std::to_underlying(Row::kResidual);
  constexpr std::size_t image = std::to_underlying(Row::kImage);
  constexpr std::size_t extra = std::to_underlying(Row::kOperatorScratch);
  constexpr std::size_t basis = std::to_underlying(Row::kBasis);
  constexpr auto io_bytes = 4096UZ;
  const auto block = std::min(local_count, 256UZ);
  Buffer<T> tiles;
  Buffer<std::byte> backing;
  std::optional<SolverWorkspacePlan<SmallSpace>> plan;
  std::size_t room = 0, local_restart = options.restart;
  context.Validate([&] {
    options.Validate();
    ArrayRequire(&scratch.Context() == &context &&
                     scratch.Scope() == StorageScope::kRankLocal &&
                     SolverThreads(options.execution) <= context.ThreadLimit(),
                 ArrayErrorCode::kLayout);
    const auto overhead =
        ArraySizeAdd(kGmresFileCacheBytes + sizeof(ScratchPath) + io_bytes,
                     ArrayMultiply(2 * block, sizeof(T)));
    const auto limit = std::min(bytes, context.MemoryLimit());
    ArrayRequire(overhead <= limit, ArrayErrorCode::kWorkspace);
    room = limit - overhead;
    auto allocation = Buffer<T>::CreateForOverwrite(allocator, 2 * block);
    ArrayRequire(bool(allocation), ArrayErrorCode::kWorkspace);
    tiles = std::move(allocation).Value();
  });
  context.MatchWords(std::array<std::uint64_t, 14>{
      0x4449534b474d5245ULL, ArrayMpiTypeTag<T>(), global_count,
      options.restart, options.max_iterations, options.max_matvecs,
      options.residual_check_interval, options.stagnation_cycles,
      std::bit_cast<std::uint64_t>(options.tolerance.absolute),
      std::bit_cast<std::uint64_t>(options.tolerance.relative),
      std::bit_cast<std::uint64_t>(options.breakdown_cutoff),
      std::to_underlying(options.orthogonalization.method),
      std::bit_cast<std::uint64_t>(options.orthogonalization.absolute_cutoff),
      std::bit_cast<std::uint64_t>(options.orthogonalization.relative_cutoff)});
  const auto dimension =
      ArrayMultiply(global_count, std::is_arithmetic_v<T> ? 1UZ : 2UZ);
  ArrayRequire((context.MaxCount(local_count) != 0) == (dimension != 0),
               ArrayErrorCode::kShape);
  const SmallSpace small_space(dimension ? 1UZ : 0UZ);
  const auto query = [&](std::size_t restart) {
    auto effective = options;
    effective.restart = restart;
    return GmresWorkspaceWithVectors(small_space, effective, 0, kMaxAllocation);
  };
  context.Validate([&] {
    const auto fits = [&](std::size_t restart) {
      try {
        return query(restart).Bytes() <= room;
      } catch (const ArrayError& error) {
        if (error.Code() == ArrayErrorCode::kOverflow ||
            error.Code() == ArrayErrorCode::kWorkspace) {
          return false;
        }
        throw;
      }
    };
    if (!fits(local_restart)) {
      auto end = local_restart;
      local_restart = 1;
      ArrayRequire(fits(local_restart), ArrayErrorCode::kWorkspace);
      while (end - local_restart > 1) {
        const auto middle = local_restart + (end - local_restart) / 2;
        if (fits(middle)) {
          local_restart = middle;
        } else {
          end = middle;
        }
      }
    }
  });
  options.restart -= context.MaxCount(options.restart - local_restart);
  context.Validate([&] {
    plan.emplace(query(options.restart));
    auto work = plan->Allocate(allocator);
    ArrayRequire(bool(work), ArrayErrorCode::kWorkspace);
    backing = std::move(work).Value();
  });
  SolverWorkspace workspace(*plan, small_space, backing.Span());
  const auto id = scratch.Register("arnoldi_blocks");
  SolverReport report;
  try {
    auto file =
        scratch.Open(id, HdfFileMode::kCreateExclusive, 0, kGmresFileCache);
    IOPlan<T, 2> io(context, allocator, io_bytes);
    auto data = file.template Create<T, 2>(
        "vectors", {{ArraySizeAdd(basis + 1, options.restart), local_count}});
    const Space space{context,
                      data,
                      io,
                      tiles.Span().first(block),
                      tiles.Span().last(block),
                      local_count,
                      dimension,
                      extra};
    CollectivePhase(context, [&] { prepare(space, rhs, x); });
    const BlasThreadScope threads(SolverThreads(options.execution));
    auto action = [&](std::size_t source, std::size_t dest) {
      bool success = false;
      try {
        success = SolverInvoke(op, space, source, dest);
      } catch (...) {
        success = false;
      }
      return context.MaxCount(!success) == 0;
    };
    report = LinearSolveReport(space, rhs, options, workspace);
    if (dimension) {
      report = GmresIterationsInto<true>(
          space, x, options, workspace, report, residual, x, base,
          SolverContinue{},
          [&](SolverReport& status) {
            return VerifyLinearResidualFrom(
                space, action, x, residual, image, options, status,
                [&](auto r, auto ax) {
                  space.Transform(rhs, r, [&](auto offset, auto v, auto w) {
                    space.Add(ax, offset, -1., v, w);
                  });
                });
          },
          [&](auto solution, auto start, auto r, double norm) {
            space.Copy(solution, start);
            space.Copy(r, basis);
            SolverNormalize(space, basis, norm);
          },
          [&](std::size_t j, auto h, auto temporary,
              SolverReport& status) -> std::optional<OrthogonalizationReport> {
            const auto w = basis + j + 1;
            if (!SolverApply(space, action, basis + j, w, status,
                             options.max_matvecs)) {
              return std::nullopt;
            }
            const SolverTimingScope timing(
                status.profile ? &status.timings.orthogonalization : nullptr);
            return OrthogonalizeProjectionsInto(
                space, w, h, temporary, j + 1, options.orthogonalization,
                &status.work,
                [&](std::span<double> projections) {
                  if (context.Policy().transfer_bytes < sizeof(double)) {
                    return false;
                  }
                  std::ranges::fill(projections, 0.);
                  context.Validate([&] {
                    space.ForBlocks([&](auto first, auto v, auto q) {
                      space.Read(w, first, v);
                      for (std::size_t i = 0; i < projections.size(); ++i) {
                        space.Read(basis + i, first, q);
                        projections[i] += space.BlockDot(q, v);
                      }
                    });
                  });
                  context.Sum(projections);
                  return true;
                },
                [&](std::size_t i) {
                  double value = 0.;
                  context.Validate([&] {
                    space.ForBlocks([&](auto first, auto v, auto q) {
                      space.Read(w, first, v);
                      space.Read(basis + i, first, q);
                      value += space.BlockDot(q, v);
                    });
                  });
                  return context.Sum(value);
                },
                [&](std::size_t i, double factor) {
                  space.Transform(w, w, [&](auto first, auto v, auto q) {
                    space.Add(basis + i, first, -factor, v, q);
                  });
                },
                [&](std::span<const double> factors) {
                  // Reuse one read/update/write of each block for this pass.
                  space.Transform(w, w, [&](auto first, auto v, auto q) {
                    for (std::size_t i = 0; i < factors.size(); ++i) {
                      space.Add(basis + i, first, -factors[i], v, q);
                    }
                  });
                });
          },
          [&](auto start, std::span<double> weights, auto dest) {
            space.Transform(start, dest, [&](auto first, auto v, auto q) {
              for (std::size_t i = 0; i < weights.size(); ++i) {
                space.Add(basis + i, first, weights[i], v, q);
              }
            });
          });
    }
    report.output_valid =
        report.status == SolverStatus::kConverged && report.final_verified;
    if (report.output_valid) {
      CollectivePhase(context, [&] { consume(space, x); });
    }
    report.backing_bytes = ArraySizeAdd(report.backing_bytes,
                                        ArraySizeAdd(tiles.Bytes(), io_bytes));
    report.scratch_read_bytes = io.Stats().read_bytes;
    report.scratch_written_bytes = io.Stats().written_bytes;
    report.scratch_external_bytes = kGmresFileCacheBytes;
    CollectivePhase(context, [&] {
      data.Close();
      file.Close();
    });
  } catch (...) {
    scratch.Remove(id);
    throw;
  }
  if (retained && report.output_valid) {
    *retained = {id, x};
  } else {
    scratch.Remove(id);
  }
  return report;
}

inline constexpr std::size_t kDiskIdentityIoBytes = 4096;
inline constexpr std::size_t kDiskIdentityBlockElements = 256;

template <LapackScalar T>
static std::size_t DiskIdentityGmresOverhead(std::size_t count) {
  return ArraySizeAdd(
      sizeof(ScratchPath) + kDiskIdentityIoBytes,
      ArrayMultiply(std::min(count, kDiskIdentityBlockElements), sizeof(T)));
}

template <LapackScalar T>
static std::size_t DiskIdentityGmresMinimumBytes(
    const GlobalArraySolverSpace<T, double>& space,
    LinearSolverOptions options) {
  options.restart = 1;
  return ArraySizeAdd(
      DiskIdentityGmresOverhead<T>(space.StorageElements(1)),
      GmresWorkspaceWithVectors(space, options, 2, kMaxAllocation).Bytes());
}

template <LapackScalar T, class Operator, class X, class Prepare,
          class Consume = std::nullptr_t>
static SolverReport DiskIdentityGmresInto(
    const GlobalArraySolverSpace<T, double>& space, Operator&& op, X x,
    LinearSolverOptions options, ScratchSession& scratch, Allocator allocator,
    std::size_t bytes, bool all_disk, Prepare&& prepare,
    Consume consume = nullptr) {
  auto& context = space.Context();
  using Space = GlobalArraySolverSpace<T, double>;
  using Plan = SolverWorkspacePlan<Space>;
  constexpr bool archived_solution = !std::same_as<Consume, std::nullptr_t>;
  constexpr auto full = 5UZ, compact = archived_solution ? 3UZ : 4UZ;
  constexpr auto io_bytes = kDiskIdentityIoBytes;
  constexpr auto block_values = kDiskIdentityBlockElements;
  const auto count = space.StorageElements(1);
  const auto block = std::min(count, block_values);
  std::size_t room = 0, local_restart = options.restart;
  bool needs_two = false;
  std::size_t fixed = full, resident = 0;
  std::optional<Plan> plan;
  Buffer<T> tile;
  Buffer<std::byte> backing;
  const auto query = [&](std::size_t restart, std::size_t vectors) {
    auto effective = options;
    effective.restart = restart;
    return GmresWorkspaceWithVectors(space, effective, vectors, kMaxAllocation);
  };
  context.Validate([&] {
    options.Validate();
    ArrayRequire(&scratch.Context() == &context &&
                     scratch.Scope() == StorageScope::kRankLocal &&
                     options.execution.max_threads <= context.ThreadLimit(),
                 ArrayErrorCode::kLayout);
    const auto overhead = DiskIdentityGmresOverhead<T>(count);
    ArrayRequire(overhead <= bytes, ArrayErrorCode::kWorkspace);
    room = bytes - overhead;
    needs_two = query(1, compact).Bytes() > room;
  });
  context.MatchWords(std::array<std::uint64_t, 14>{
      space.Dimension(), options.max_iterations, options.max_matvecs,
      options.restart, options.residual_check_interval,
      options.stagnation_cycles,
      std::bit_cast<std::uint64_t>(options.tolerance.absolute),
      std::bit_cast<std::uint64_t>(options.tolerance.relative),
      std::bit_cast<std::uint64_t>(options.breakdown_cutoff),
      std::to_underlying(options.orthogonalization.method),
      std::bit_cast<std::uint64_t>(options.orthogonalization.absolute_cutoff),
      std::bit_cast<std::uint64_t>(options.orthogonalization.relative_cutoff),
      all_disk, archived_solution});
  const bool two = context.MaxCount(needs_two) != 0;
  const auto minimum = two ? 2UZ : compact;
  const bool archived_base = two || archived_solution;
  context.Validate([&] {
    if (query(local_restart, minimum).Bytes() > room) {
      auto end = local_restart;
      local_restart = 1;
      ArrayRequire(query(local_restart, minimum).Bytes() <= room,
                   ArrayErrorCode::kWorkspace);
      while (end - local_restart > 1) {
        const auto middle = local_restart + (end - local_restart) / 2;
        if (query(middle, minimum).Bytes() <= room) {
          local_restart = middle;
        } else {
          end = middle;
        }
      }
    }
  });
  // The Arnoldi schedule must agree even when ranks own different vector sizes.
  options.restart -= context.MaxCount(options.restart - local_restart);
  const auto restart = options.restart;
  context.Validate([&] {
    if (two || archived_solution || query(restart, full).Bytes() > room) {
      fixed = minimum;
      ArrayRequire(query(restart, fixed).Bytes() <= room,
                   ArrayErrorCode::kWorkspace);
    }
    if (!all_disk && count) {
      std::size_t end = restart;
      while (end - resident > 1) {
        const auto middle = resident + (end - resident) / 2;
        if (query(restart, fixed + middle).Bytes() <= room) {
          resident = middle;
        } else {
          end = middle;
        }
      }
    }
    plan.emplace(query(restart, fixed + resident));
    auto work = plan->Allocate(allocator);
    auto buffer = Buffer<T>::CreateForOverwrite(allocator, block);
    ArrayRequire(bool(work) && bool(buffer), ArrayErrorCode::kWorkspace);
    backing = std::move(work).Value();
    tile = std::move(buffer).Value();
  });
  SolverWorkspace<Space> workspace(*plan, space, backing.Span());
  if constexpr (!archived_solution) {
    context.Validate([&] {
      space.ValidateVector(x);
      workspace.CheckDisjoint(x);
    });
  }
  if (!space.Dimension()) {
    return LinearSolveReport(space, x, options, workspace);
  }
  SolverReport report;
  report.output_valid = false;
  const auto vectors = workspace.Vectors();
  const bool residual_holds_image = fixed == minimum;
  const auto r = space.Column(vectors, two ? 1 : 0);
  auto q = space.Column(vectors, fixed - 2),
       w = space.Column(vectors, fixed - 1);
  const auto candidate = archived_base          ? q
                         : residual_holds_image ? r
                                                : space.Column(vectors, 1);
  const auto base =
      archived_base ? candidate : space.Column(vectors, fixed - 3);
  const auto ax = residual_holds_image ? r : candidate;
  if constexpr (archived_solution) {
    // The fixed candidate slot borrows an Arnoldi column between applications.
    x = candidate;
    FillInto(x, T{});
  }
  auto q_column = restart, w_column = restart;
  // Track the fixed candidate slot through swaps, including on empty owners.
  bool candidate_in_q = true;
  const auto memory = [&](std::size_t index) {
    return space.Column(vectors, fixed + index);
  };
  IOPlan<T, 2> io(context, allocator, io_bytes);
  const auto id = scratch.Register("arnoldi");
  struct File {
    File(ScratchSession& scratch, ScratchFileId id, std::size_t columns,
         std::size_t extent)
        : file(scratch.Open(id, HdfFileMode::kCreateExclusive, 0,
                            kGmresFileCache)),
          data(file.template Create<T, 2>("basis", {{columns, extent}})) {}
    ScratchFile file;
    HdfDataset<T, 2> data;
  };
  const BlasThreadScope threads(SolverThreads(options.execution));
  try {
    std::optional<File> disk;
    const auto base_row = ArraySizeAdd(restart - resident, 1);
    CollectivePhase(context, [&] {
      disk.emplace(scratch, id, ArraySizeAdd(base_row, archived_base), count);
    });
    const auto save = [&](std::size_t index, auto col) {
      context.Validate([&] {
        if (index < resident) {
          space.Copy(col, memory(index));
        } else if (count) {
          disk->data.WriteBlock(
              {index - resident + 1, 0},
              NDArray<const T, 2>(std::span(col.data(), count), {1, count}),
              io);
        }
      });
    };
    // The normalized previous output is already the next input.
    const auto load = [&](std::size_t index) {
      if (q_column == index) {
        return;
      }
      if (w_column == index) {
        std::swap(q, w);
        std::swap(q_column, w_column);
        candidate_in_q = !candidate_in_q;
        return;
      }
      context.Validate([&] {
        if (index < resident) {
          space.Copy(memory(index), q);
        } else if (count) {
          disk->data.ReadBlockInto(
              {index - resident + 1, 0},
              NDArray<T, 2>(std::span(q.data(), count), {1, count}), io);
        }
      });
      q_column = index;
    };
    const auto blocks = [&](std::size_t index, auto&& consume) {
      if (index == q_column) {
        consume(0, q.AsConst());
        return;
      }
      if (index == w_column) {
        consume(0, w.AsConst());
        return;
      }
      if (index < resident) {
        consume(0, memory(index).AsConst());
        return;
      }
      for (std::size_t first = 0; first < count; first += block_values) {
        const auto values =
            tile.Span().first(std::min(block_values, count - first));
        const NDArray<T, 1> row(values, {values.size()});
        disk->data.ReadBlockInto({index - resident + 1, first},
                                 NDArray<T, 2>(values, {1, values.size()}), io);
        consume(first, row.AsConst());
      }
    };
    const auto local_dot = [&](std::size_t index) {
      double result = 0.;
      blocks(index, [&](std::size_t first, auto row) {
        const NDArraySpace<T, double> local(row.Size());
        const auto part =
            std::span(w.data(), w.Size()).subspan(first, row.Size());
        result += local.Dotc(row, NDArray<const T, 1>(part, {part.size()}));
      });
      return result;
    };
    const auto add = [&](std::size_t index, double factor, auto out) {
      blocks(index, [&](std::size_t first, auto row) {
        const NDArraySpace<T, double> local(row.Size());
        const auto part =
            std::span(out.data(), out.Size()).subspan(first, row.Size());
        local.Axpy(factor, row, NDArray<T, 1>(part, {part.size()}));
      });
    };
    const auto action = [&](auto input, auto output) {
      context.Require(
          [&] {
            try {
              return SolverInvoke(op, input, output);
            } catch (...) {
              return false;
            }
          }(),
          ArrayErrorCode::kBackend);
    };
    // Row zero holds the immutable right-hand side. Form it in the
    // residual vector, then reload it only for true residual verification.
    std::size_t rhs_written = 0, rhs_read = 0;
    report.status = prepare(r);
    if (report.status == SolverStatus::kConverged) {
      report = LinearSolveReport(space, r.AsConst(), options, workspace);
      context.Validate([&] {
        if (count) {
          disk->data.WriteBlock(
              {0, 0},
              NDArray<const T, 2>(std::span(r.data(), count), {1, count}), io);
          rhs_written = ArrayMultiply(count, sizeof(T));
        }
      });
      report = GmresIterationsInto<archived_solution>(
          space, x, options, workspace, report, r, candidate, base,
          SolverContinue{},
          [&](SolverReport& status) {
            if (two) {
              // The image overwrites an Arnoldi slot whose column is saved.
              (candidate_in_q ? w_column : q_column) = restart;
            }
            // x owns the candidate by the time verification computes A*x.
            return VerifyLinearResidualFrom(
                space, action, x, r, ax, options, status,
                [&](auto out, auto image) {
                  const auto data = std::span(out.data(), count);
                  context.Validate([&] {
                    if (!count) {
                      return;
                    }
                    if (residual_holds_image) {
                      for (std::size_t first = 0; first < count;
                           first += block_values) {
                        const auto rhs = tile.Span().first(
                            std::min(block_values, count - first));
                        disk->data.ReadBlockInto(
                            {0, first}, NDArray<T, 2>(rhs, {1, rhs.size()}),
                            io);
                        const auto part = data.subspan(first, rhs.size());
                        std::ranges::transform(
                            rhs, part, part.begin(),
                            [](T b, T ax) { return b - ax; });
                      }
                    } else {
                      disk->data.ReadBlockInto(
                          {0, 0}, NDArray<T, 2>(data, {1, count}), io);
                    }
                    rhs_read = ArraySizeAdd(rhs_read, rhs_written);
                  });
                  if (!residual_holds_image) {
                    space.Axpy(-1., image, out);
                  }
                });
          },
          [&](auto solution, auto base, auto residual, double norm) {
            if (archived_base) {
              context.Validate([&] {
                if (count) {
                  disk->data.WriteBlock(
                      {base_row, 0},
                      NDArray<const T, 2>(std::span(solution.data(), count),
                                          {1, count}),
                      io);
                }
              });
            } else {
              space.Copy(solution, base);
            }
            if (two && !candidate_in_q) {
              std::swap(q, w);
              candidate_in_q = true;
            }
            space.Copy(residual, q);
            SolverNormalize(space, q, norm);
            save(0, q.AsConst());
            q_column = 0;
            w_column = restart;
          },
          [&](std::size_t j, auto h, auto temporary,
              SolverReport& status) -> std::optional<OrthogonalizationReport> {
            load(j);
            w_column = restart;
            if (!SolverApply(space, action, q, w, status,
                             options.max_matvecs)) {
              return std::nullopt;
            }
            OrthogonalizationReport orth;
            {
              const SolverTimingScope timing(
                  status.profile ? &status.timings.orthogonalization : nullptr);
              orth = OrthogonalizeProjectionsInto(
                  space, w, h, temporary, j + 1, options.orthogonalization,
                  &status.work,
                  [&](std::span<double> projections) {
                    context.Validate([&] {
                      for (std::size_t i = 0; i < projections.size(); ++i) {
                        projections[i] = local_dot(i);
                      }
                    });
                    context.Sum(projections);
                    return true;
                  },
                  [&](std::size_t i) {
                    double result = 0.;
                    context.Validate([&] { result = local_dot(i); });
                    return context.Sum(result);
                  },
                  [&](std::size_t i, double factor) {
                    context.Validate([&] { add(i, -factor, w); });
                  });
            }
            if (orth.rank && j + 1 < restart) {
              save(j + 1, w.AsConst());
              w_column = j + 1;
            }
            return orth;
          },
          [&](auto base, std::span<double> y, auto out) {
            context.Validate([&] {
              if (archived_base) {
                // The overwritten column can be reloaded from its saved row.
                (candidate_in_q ? q_column : w_column) = restart;
                if (count) {
                  disk->data.ReadBlockInto(
                      {base_row, 0},
                      NDArray<T, 2>(std::span(out.data(), count), {1, count}),
                      io);
                }
              } else {
                space.Copy(base, out);
              }
              for (std::size_t i = 0; i < y.size(); ++i) {
                add(i, y[i], out);
              }
            });
          });
    }
    if constexpr (archived_solution) {
      if (report.status == SolverStatus::kConverged && report.final_verified) {
        consume(x.AsConst());
      }
    }
    CollectivePhase(context, [&] {
      disk->data.Close();
      disk->file.Close();
    });
    report.scratch_read_bytes = io.Stats().read_bytes - rhs_read;
    report.scratch_rhs_read_bytes = rhs_read;
    report.scratch_rhs_written_bytes = rhs_written;
    report.scratch_written_bytes = io.Stats().written_bytes - rhs_written;
    report.scratch_external_bytes = kGmresFileCacheBytes;
  } catch (...) {
    scratch.Remove(id);
    throw;
  }
  scratch.Remove(id);
  return report;
}

}  // namespace autoqc
#endif

#endif
