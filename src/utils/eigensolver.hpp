#ifndef AUTOQC_UTILS_EIGENSOLVER_HPP
#define AUTOQC_UTILS_EIGENSOLVER_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"

namespace autoqc {

struct EigenSolverOptions {
  std::size_t nroots = 1, block_size = 2, max_subspace = 32, restart_keep = 8;
  std::size_t max_iterations = 500, max_matvecs = 4000;
  SolverTolerance tolerance;
  OrthogonalizationOptions orthogonalization;
  SolverExecutionPolicy execution;
  bool profile = false;
  double hermitian_relative = 512 * std::numeric_limits<double>::epsilon();
  // Adjacent Ritz values within this absolute gap form one restart cluster.
  std::optional<double> restart_cluster_gap;
  constexpr void Validate(std::size_t n) const {
    tolerance.Validate();
    orthogonalization.Validate();
    (void)SolverThreads(execution);
    ArrayRequire(nroots <= n && (max_subspace > 0 || nroots == 0) &&
                 block_size > 0);
    const auto capacity = std::min(n, max_subspace);
    ArrayRequire(nroots <= capacity && restart_keep >= nroots &&
                 (capacity == n || restart_keep < capacity));
    ArrayRequire(std::isfinite(hermitian_relative) && hermitian_relative >= 0,
                 ArrayErrorCode::kNumeric);
    ArrayRequire(!restart_cluster_gap || (std::isfinite(*restart_cluster_gap) &&
                                          *restart_cluster_gap >= 0),
                 ArrayErrorCode::kNumeric);
  }
};
// Trivial caller-owned metadata, so Buffer<EigenRootReport> has explicit
// origin.
struct EigenRootReport {
  double value, residual, scale, threshold;
  SolverStatus status;
  bool verified;
};
struct EigenSolverReport {
  SolverReport solve;
  SolverStatus termination = SolverStatus::kIterationLimit;
  std::size_t available_roots = 0, converged_roots = 0;
  double hermitian_defect = 0;
  int backend_info = 0;
  bool single_start_multiplicity_limited = false;
  std::size_t restart_required_keep = 0;
};

template <class Space>
concept EigenInPlaceRestart =
    requires(const Space& space, typename Space::Block basis,
             NDArray<const typename Space::Scalar, 2> coefficients,
             std::span<typename Space::Scalar> scratch) {
      space.CombinePrefixInPlace(basis, coefficients, scratch);
    };

template <class Space>
concept EigenBatchedNorms = requires(
    const Space& space, std::span<const typename Space::ConstBlock> blocks,
    std::span<double> norms) {
  { space.BatchesNorms() } -> std::same_as<bool>;
  space.NormsInto(blocks, norms, norms);
};

template <class Space>
constexpr auto EigenWorkspace(const Space& space,
                              const EigenSolverOptions& options = {},
                              std::size_t limit = kMaxAllocation,
                              bool optimal = true,
                              std::size_t image_vectors = std::dynamic_extent,
                              std::size_t trial_vectors = std::dynamic_extent) {
  options.Validate(space.Dimension());
  const auto m = std::min(space.Dimension(), options.max_subspace);
  const auto keep = std::min(m, options.restart_keep);
  const auto saved = EigenInPlaceRestart<Space> ? 0 : ArrayMultiply(2, keep);
  const auto vectors = ArraySizeAdd(
      ArraySizeAdd(
          ArraySizeAdd(
              trial_vectors == std::dynamic_extent ? m : trial_vectors,
              image_vectors == std::dynamic_extent ? m : image_vectors),
          saved),
      ArraySizeAdd(ArrayMultiply(3, options.nroots), 1));
  auto real = m;
  if constexpr (EigenBatchedNorms<Space>) {
    if (space.BatchesNorms()) {
      real = ArraySizeAdd(real, ArrayMultiply(6, options.nroots));
    }
  }
  return SolverWorkspacePlan<Space>::Prepare(
      space, vectors,
      ArraySizeAdd(ArrayMultiply(2, ArrayMultiply(m, m)), ArrayMultiply(5, m)),
      real, m, EighWorkspace<typename Space::Scalar>(m, optimal), limit);
}

// Shared Rayleigh-Ritz engine. Lanczos uses the OUTSIDE residual of the last
// Arnoldi column across restart; V and AV are both rotated, retaining the
// rank-1 residual coupling. It never restarts an unrelated three-term
// recurrence.
template <bool lanczos, class Space, class Operator, class P, class Initial,
          class Output, class Monitor = SolverContinue>
EigenSolverReport HermitianEigenInto(const Space& space, Operator&& op,
                                     P&& preconditioner, Initial initial,
                                     std::span<double> values, Output output,
                                     std::span<EigenRootReport> roots,
                                     const EigenSolverOptions& options,
                                     SolverWorkspace<Space>& workspace,
                                     Monitor monitor = {}) {
  using Scalar = typename Space::Scalar;
  const auto n = space.Dimension(), m = std::min(n, options.max_subspace);
  const auto keep_capacity = std::min(m, options.restart_keep),
             nr = options.nroots;
  using Block = decltype(space.Slice(workspace.Vectors(), 0, 0));
  constexpr bool image_border =
      requires(Block block, std::span<Scalar> storage) {
        op.ProjectImageBorderInto(block, block, 0UZ, storage);
      };
  constexpr bool image_storage =
      !lanczos &&
      requires(Block block, NDArray<Scalar, 2> coefficients) {
        op.CaptureImages(0UZ, block);
        op.CombineImages(block, coefficients.AsConst(), block);
        op.ImagesDense(block);
        op.DiscardImages();
      } &&
      (image_border || requires(Block block, NDArray<Scalar, 2> coefficients) {
        op.ProjectImages(block, block, coefficients);
      });
  constexpr bool dense_border =
      requires(Block block, std::span<Scalar> storage) {
        space.GramBorderInto(block, block, 0UZ, storage);
      };
  constexpr bool project_border = image_storage ? image_border : dense_border;
  constexpr bool can_bound_images = image_storage && requires(Block block) {
    { op.UsesBoundedImages() } -> std::same_as<bool>;
    { op.ImageBankVectors(options, 0UZ) } -> std::same_as<std::size_t>;
    { op.ImageStaging(block, 0UZ) } -> std::same_as<Block>;
    { op.StoreImages(0UZ, block, block, false) } -> std::same_as<bool>;
  };
  constexpr bool streams_trial_projection =
      requires(typename Space::Vector vec, std::span<Scalar> projection,
               SolverWorkCounts* counts) {
        {
          op.OrthogonalizeTrialInto(0UZ, vec, projection, projection,
                                    options.orthogonalization, counts)
        } -> std::same_as<OrthogonalizationReport>;
      };
  constexpr bool can_bound_trials =
      !lanczos && EigenInPlaceRestart<Space> &&
      (streams_trial_projection ||
       requires(Block block) { op.TrialOrthogonalization(block, 0UZ); }) &&
      requires(Block block, std::span<Scalar> storage,
               NDArray<const Scalar, 2> matrix) {
        { op.UsesBoundedTrials() } -> std::same_as<bool>;
        { op.TrialBankVectors(options, 0UZ) } -> std::same_as<std::size_t>;
        { op.TrialStaging(block, 0UZ) } -> std::same_as<Block>;
        { op.StoreTrials(0UZ, block, block, false) } -> std::same_as<bool>;
        op.CombineTrials(block, matrix, block);
        op.ProjectTrialBorderInto(block, block, 0UZ, 0UZ, storage);
      };
  bool bounded_images = false;
  bool bounded_trials = false;
  std::size_t image_vectors = m;
  std::size_t trial_vectors = m;
  std::size_t initial_columns = 0;
  int blas_threads = 1;
  SolverLocalPhase(space, [&] {
    options.Validate(space.Dimension());
    space.ValidateBlock(initial);
    space.ValidateBlock(output);
    initial_columns = space.Columns(initial);
    ArrayRequire(initial_columns <= m && space.Columns(output) == nr &&
                 values.size() >= nr && roots.size() >= nr);
    if constexpr (lanczos) {
      ArrayRequire(initial_columns == 1 || nr == 0);
    }
    ArrayRequire(!space.Overlaps(initial, output), ArrayErrorCode::kAliasing);
    const auto value_bytes = std::as_writable_bytes(values);
    const auto root_bytes = std::as_writable_bytes(roots);
    ArrayRequire(!ArrayRangesOverlap(value_bytes.data(), value_bytes.size(),
                                     root_bytes.data(), root_bytes.size()),
                 ArrayErrorCode::kAliasing);
    for (auto bytes : {value_bytes, root_bytes}) {
      space.CheckStorage(bytes, initial);
      space.CheckStorage(bytes, output);
    }
    workspace.CheckDisjoint(initial, output);
    if constexpr (can_bound_images) {
      bounded_images = op.UsesBoundedImages();
      if (bounded_images) {
        image_vectors = op.ImageBankVectors(options, initial_columns);
      }
    }
    if constexpr (can_bound_trials) {
      bounded_trials = op.UsesBoundedTrials();
      if (bounded_trials) {
        trial_vectors = op.TrialBankVectors(options, initial_columns);
      }
    }
    const auto needed = EigenWorkspace(space, options, kMaxAllocation, false,
                                       image_vectors, trial_vectors);
    ArrayRequire(workspace.Plan().Vectors() >= needed.Vectors() &&
                     workspace.Small().size() >=
                         needed.Memory().Slot(1).bytes / sizeof(Scalar) &&
                     workspace.Real().size() >=
                         needed.Memory().Slot(2).bytes / sizeof(double) &&
                     workspace.Integer().size() >= m,
                 ArrayErrorCode::kWorkspace);
    ArrayLapackSpace(workspace.Lapack(), EighWorkspace<Scalar>(m, false));
    // Small caller outputs cannot alias any workspace slot, including LAPACK.
    const auto check_small = [&](auto span) {
      const auto bytes = std::as_bytes(span);
      for (auto other :
           {std::as_bytes(workspace.Small()), std::as_bytes(workspace.Real()),
            std::as_bytes(workspace.Integer()),
            std::as_bytes(workspace.Lapack().scalar),
            std::as_bytes(workspace.Lapack().real),
            std::as_bytes(workspace.Lapack().integer)}) {
        ArrayRequire(!ArrayRangesOverlap(bytes.data(), bytes.size(),
                                         other.data(), other.size()),
                     ArrayErrorCode::kAliasing);
      }
      space.CheckStorage(
          std::span<std::byte>(const_cast<std::byte*>(bytes.data()),
                               bytes.size()),
          workspace.Vectors());
    };
    check_small(values);
    check_small(roots);
    blas_threads = SolverThreads(options.execution);
  });
  if constexpr (requires {
                  space.MatchSolver(std::span<const std::uint64_t>{});
                  space.MatchBank(initial);
                  space.MatchBank(output);
                  space.MatchBank(workspace.Vectors());
                }) {
    const auto bits = [](double value) {
      return std::bit_cast<std::uint64_t>(value);
    };
    space.MatchSolver(std::array<std::uint64_t, 22>{
        lanczos,
        initial_columns,
        workspace.Plan().Vectors(),
        nr,
        options.block_size,
        m,
        keep_capacity,
        options.max_iterations,
        options.max_matvecs,
        as<std::uint64_t>(blas_threads),
        bits(options.tolerance.absolute),
        bits(options.tolerance.relative),
        as<std::uint64_t>(options.orthogonalization.method),
        bits(options.orthogonalization.absolute_cutoff),
        bits(options.orthogonalization.relative_cutoff),
        bits(options.hermitian_relative),
        options.restart_cluster_gap.has_value(),
        bits(options.restart_cluster_gap.value_or(0.)),
        bounded_images,
        image_vectors,
        bounded_trials,
        trial_vectors});
    space.MatchBank(initial);
    space.MatchBank(output);
    space.MatchBank(workspace.Vectors());
  }
  const BlasThreadScope threads(blas_threads);
  SolverLocalPhase(space, [&] {
    ValidateSolverPreconditioner(preconditioner, space, output, workspace);
  });
  EigenSolverReport result;
  auto& report = result.solve;
  report.profile = options.profile;
  result.single_start_multiplicity_limited = lanczos;
  report.backing_bytes = workspace.Plan().Bytes();
  report.metadata_bytes = sizeof(workspace) + sizeof(workspace.Plan());
  report.capacity = m;
  report.output_valid = nr == 0;
  if (!nr) {
    report.initial_residual = 0;
    report.Verify(0);
    report.status = SolverStatus::kConverged;
    result.termination = report.status;
    return result;
  }
  for (auto& root : roots.first(nr)) {
    root = {std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::quiet_NaN(),
            0,
            0,
            SolverStatus::kPartial,
            false};
  }
  const auto all = workspace.Vectors();
  auto v = space.Slice(all, 0, trial_vectors);
  auto av = space.Slice(all, trial_vectors, image_vectors);
  const auto image_end = trial_vectors + image_vectors;
  const auto base =
      image_end + (EigenInPlaceRestart<Space> ? 0 : 2 * keep_capacity);
  auto x = space.Slice(all, base, nr), ax = space.Slice(all, base + nr, nr);
  auto residual = space.Slice(all, base + 2 * nr, nr);
  auto outside = space.Column(all, base + 3 * nr);
  std::span<double> norms, norm_scratch;
  if constexpr (EigenBatchedNorms<Space>) {
    if (space.BatchesNorms()) {
      norms = workspace.Real().subspan(m, 3 * nr);
      norm_scratch = workspace.Real().subspan(m + 3 * nr, 3 * nr);
    }
  }
  const bool batch_norms = !norms.empty();
  const auto form_residual = [&](std::size_t i, double value) {
    const auto ri = space.Column(residual, i);
    space.Copy(space.Column(ax, i), ri);
    space.Axpy(Scalar(-value), space.Column(x, i), ri);
  };
  const auto measure_block = [&](std::size_t count) {
    if constexpr (EigenBatchedNorms<Space>) {
      const std::array blocks{space.ReadOnly(space.Slice(residual, 0, count)),
                              space.ReadOnly(space.Slice(ax, 0, count)),
                              space.ReadOnly(space.Slice(x, 0, count))};
      space.NormsInto(blocks, norms.first(3 * count),
                      norm_scratch.first(3 * count));
      report.work.norms += 3 * count;
      ++report.work.reductions;
    }
  };
  const auto measure_root = [&](std::size_t i, std::size_t count,
                                bool measured) {
    if (measured) {
      return std::array{norms[i],
                        std::max(norms[count + i],
                                 std::abs(values[i]) * norms[2 * count + i])};
    }
    const auto rho = SolverNorm(space, space.Column(residual, i), &report.work);
    const auto scale =
        std::max(SolverNorm(space, space.Column(ax, i), &report.work),
                 std::abs(values[i]) *
                     SolverNorm(space, space.Column(x, i), &report.work));
    if (batch_norms) {
      norms[i] = rho;
    }
    return std::array{rho, scale};
  };
  const auto image_prefix = [&](std::size_t count) {
    return bounded_images ? av : space.Slice(av, 0, count);
  };
  const auto trial_block = [&](std::size_t first, std::size_t count) {
    if constexpr (can_bound_trials) {
      if (bounded_trials) {
        return op.TrialStaging(v, count);
      }
    }
    return space.Slice(v, first, count);
  };
  const auto retain_trials = [&](std::size_t first, Block source, bool reset) {
    if constexpr (can_bound_trials) {
      if (bounded_trials && !op.StoreTrials(first, v, source, reset)) {
        report.status = SolverStatus::kTrialCapacity;
        return false;
      }
    }
    return true;
  };
  const auto combine_trials = [&](auto selected, Block output) {
    if constexpr (can_bound_trials) {
      if (bounded_trials) {
        op.CombineTrials(v, selected.AsConst(), output);
        return;
      }
    }
    space.CombineInto(space.Slice(v, 0, selected.shape()[0]), selected, output);
  };
  const auto apply_images = [&](std::size_t first, std::size_t count) {
    const auto input = trial_block(first, count);
    if constexpr (can_bound_images) {
      if (bounded_images) {
        const auto staging = op.ImageStaging(av, count);
        if (!SolverApplyBlock(space, op, input, staging, report,
                              options.max_matvecs)) {
          return false;
        }
        if (!op.StoreImages(first, av, staging, false)) {
          report.status = SolverStatus::kImageCapacity;
          return false;
        }
        return true;
      }
    }
    const auto images = space.Slice(av, first, count);
    if (!SolverApplyBlock(space, op, input, images, report,
                          options.max_matvecs)) {
      return false;
    }
    if constexpr (image_storage) {
      op.CaptureImages(first, images);
    }
    return true;
  };
  auto small = workspace.Small();
  auto full_h = ArrayColumnMatrix(small.first(m * m), m, m);
  auto full_c = ArrayColumnMatrix(small.subspan(m * m, m * m), m, m);
  auto coefficients = small.subspan(2 * m * m, m),
       temporary = small.subspan(2 * m * m + m, m);
  auto init_scratch = small.subspan(2 * m * m, 3 * m);
  const auto small_view = [&](auto matrix, std::size_t rows,
                              std::size_t columns) {
    return NDArray<Scalar, 2>(matrix.Storage(), {rows, columns},
                              {1, std::ptrdiff_t(m)});
  };
  std::size_t active = 0;
  const auto orthogonalize_trial = [&](auto direction) {
    if constexpr (can_bound_trials) {
      if (bounded_trials) {
        if constexpr (streams_trial_projection) {
          return op.OrthogonalizeTrialInto(active, direction, coefficients,
                                           temporary, options.orthogonalization,
                                           &report.work);
        } else {
          const auto geometry = op.TrialOrthogonalization(v, active);
          return OrthogonalizeVectorInto(
              geometry, active, direction, coefficients, temporary,
              options.orthogonalization, &report.work);
        }
      }
    }
    return OrthogonalizeVectorInto(space, space.Slice(v, 0, active), direction,
                                   coefficients, temporary,
                                   options.orthogonalization, &report.work);
  };
  std::size_t projected = 0;
  HermitianCheck hermitian;
  const auto finish = [&](SolverStatus reason) {
    result.termination = reason;
    result.converged_roots = 0;
    bool all_verified = result.available_roots == nr;
    bool may_verify = reason == SolverStatus::kIterationLimit ||
                      reason == SolverStatus::kBreakdown ||
                      reason == SolverStatus::kStagnation ||
                      reason == SolverStatus::kRestartCapacity ||
                      reason == SolverStatus::kImageCapacity ||
                      reason == SolverStatus::kTrialCapacity;
    if constexpr (!lanczos &&
                  requires { preconditioner.TakeUnfilteredRestart(true); }) {
      if (may_verify && preconditioner.TakeUnfilteredRestart(true)) {
        may_verify = false;
      }
    }
    if (!may_verify) {
      for (const auto& root : roots.first(result.available_roots)) {
        result.converged_roots +=
            root.verified && root.status == SolverStatus::kConverged;
      }
      report.InvalidateResidual();
      report.status = result.converged_roots ? SolverStatus::kPartial : reason;
      return result;
    }
    double largest_residual = 0;
    {
      const SolverTimingScope timing(
          report.profile ? &report.timings.verification : nullptr);
      auto fresh = result.available_roots;
      bool batched = false;
      if constexpr (requires { op.ApplyBlock(space.ReadOnly(x), ax); }) {
        if (fresh && fresh <= options.max_matvecs - report.work.a_vectors) {
          batched = true;
          if (!SolverApplyBlock(space, op, space.Slice(x, 0, fresh),
                                space.Slice(ax, 0, fresh), report,
                                options.max_matvecs, true)) {
            fresh = 0;
            all_verified = false;
            result.termination = report.status;
          }
        }
      }
      const bool measured = batch_norms && batched && fresh != 0;
      if (measured) {
        for (std::size_t i = 0; i < fresh; ++i) {
          form_residual(i, values[i]);
        }
        measure_block(fresh);
      }
      for (std::size_t i = 0; i < fresh; ++i) {
        if (!batched &&
            !SolverApply(space, op, space.Column(x, i), space.Column(ax, i),
                         report, options.max_matvecs, true)) {
          all_verified = false;
          result.termination = report.status;
          break;
        }
        if (!measured) {
          form_residual(i, values[i]);
        }
        const auto [rho, scale] = measure_root(i, fresh, measured);
        if (!std::isfinite(rho) || !std::isfinite(scale)) {
          all_verified = false;
          result.termination = SolverStatus::kNonfinite;
          break;
        }
        roots[i] = {values[i],
                    rho,
                    scale,
                    options.tolerance.Threshold(scale),
                    rho <= options.tolerance.Threshold(scale)
                        ? SolverStatus::kConverged
                        : reason,
                    true};
        result.converged_roots += roots[i].status == SolverStatus::kConverged;
        largest_residual = std::max(largest_residual, rho);
      }
    }
    if (all_verified) {
      report.Verify(largest_residual);
    } else {
      report.InvalidateResidual();
    }
    if (result.converged_roots == nr && all_verified) {
      report.status = SolverStatus::kConverged;
      result.termination = report.status;
    } else {
      report.status =
          result.converged_roots ? SolverStatus::kPartial : result.termination;
    }
    return result;
  };
  if (!initial_columns) {
    return finish(SolverStatus::kBreakdown);
  }
  const auto starting_trials = trial_block(0, initial_columns);
  space.Copy(initial, starting_trials);
  NDArray<Scalar, 2> empty_projection({}, {0, initial_columns});
  const auto orth = [&] {
    const SolverTimingScope timing(
        report.profile ? &report.timings.orthogonalization : nullptr);
    return OrthogonalizeBlockInto(
        space, space.Slice(v, 0, 0), starting_trials, empty_projection,
        small_view(full_h, initial_columns, initial_columns),
        workspace.Integer(), init_scratch, options.orthogonalization,
        &report.work);
  }();
  if (orth.status != SolverStatus::kConverged) {
    return finish(orth.status);
  }
  active = orth.rank;
  if (!active) {
    return finish(SolverStatus::kBreakdown);
  }
  if (!retain_trials(0, trial_block(0, active), true) ||
      !apply_images(0, active)) {
    return finish(report.status);
  }
  while (report.iterations < options.max_iterations) {
    if constexpr (!std::same_as<Monitor, SolverContinue>) {
      const auto keep_running = [&] { return monitor(SolverSnapshot{report}); };
      if constexpr (requires { space.SolverAllTrue(true); }) {
        if (!SolverCallback(space, [&] { return bool(keep_running()); })) {
          return finish(SolverStatus::kUserStop);
        }
      } else if (!keep_running()) {
        return finish(SolverStatus::kUserStop);
      }
    }
    const auto h = project_border
                       ? small_view(full_h, active, active)
                       : ArrayColumnMatrix(full_h.Storage(), active, active);
    const auto c = ArrayColumnMatrix(full_c.Storage(), active, active);
    const auto packed =
        full_c.Storage().first(active * active - projected * projected);
    const auto [right, lower] = ArrayGramBorder(packed, active, projected);
    {
      const SolverTimingScope timing(report.profile ? &report.timings.projection
                                                    : nullptr);
      const auto images = image_prefix(active);
      const auto dense_basis = [&] {
        const auto basis = space.Slice(v, 0, active);
        if constexpr (image_storage) {
          if constexpr (image_border) {
            op.ProjectImageBorderInto(basis, images, projected, packed);
          } else {
            op.ProjectImages(basis, images, right);
          }
        } else if constexpr (dense_border) {
          space.GramBorderInto(basis, images, projected, packed);
        } else {
          space.GramInto(basis, images, right);
        }
      };
      if constexpr (can_bound_trials) {
        if (bounded_trials) {
          op.ProjectTrialBorderInto(v, images, active, projected, packed);
        } else {
          dense_basis();
        }
      } else {
        dense_basis();
      }
    }
    ++report.work.reductions;
    // The retained prefix is unchanged until restart. Check both orientations
    // of each new entry before letting its Hermitian average reach LAPACK.
    for (std::size_t i = projected; i < active; ++i) {
      const auto column = i - projected;
      const auto diagonal = right.At({i, column});
      hermitian.ObservePair(diagonal, diagonal);
      h.At({i, i}) = Scalar(std::real(diagonal));
      for (std::size_t j = 0; j < i; ++j) {
        const auto upper = right.At({j, column});
        const auto below = j < projected ? lower.At({column, j})
                                         : right.At({i, j - projected});
        hermitian.ObservePair(below, upper);
        const auto average = Scalar(.5) * (below + SolverConjugate(upper));
        h.At({i, j}) = average;
        h.At({j, i}) = SolverConjugate(average);
      }
    }
    result.hermitian_defect =
        std::max(result.hermitian_defect, hermitian.defect);
    if (!hermitian.finite) {
      return finish(SolverStatus::kNonfinite);
    }
    if (hermitian.defect > options.hermitian_relative * hermitian.scale) {
      return finish(SolverStatus::kInvalidAssumption);
    }
    if constexpr (project_border) {
      projected = active;
    } else {
      hermitian = {};
    }
    auto theta = NDArray<double, 1>(workspace.Real().first(active), {active});
    int info = 0;
    {
      const SolverTimingScope timing(
          report.profile ? &report.timings.small_matrix : nullptr);
      if constexpr (requires {
                      space.ProjectedEigh(h, theta, c, workspace.Lapack());
                    }) {
        info = space.ProjectedEigh(h, theta, c, workspace.Lapack());
      } else {
        info = EighInto(h, theta, c, workspace.Lapack());
      }
    }
    if (info) {
      result.backend_info = info;
      return finish(SolverStatus::kBackendFailure);
    }
    const auto wanted = std::min(nr, active);
    auto selected = ArrayColumnMatrix(full_c.Storage(), active, wanted);
    // Candidate generation may fail before values/vectors form a consistent
    // returned pair. Such a failure explicitly invalidates the outputs.
    report.output_valid = false;
    result.available_roots = 0;
    {
      const SolverTimingScope timing(report.profile ? &report.timings.projection
                                                    : nullptr);
      combine_trials(selected, space.Slice(x, 0, wanted));
      if constexpr (image_storage) {
        op.CombineImages(image_prefix(active), selected.AsConst(),
                         space.Slice(ax, 0, wanted));
      } else {
        space.CombineInto(space.Slice(av, 0, active), selected,
                          space.Slice(ax, 0, wanted));
      }
    }
    report.InvalidateResidual();
    report.estimated_residual = 0;
    bool ready = wanted == nr;
    if (batch_norms) {
      for (std::size_t i = 0; i < wanted; ++i) {
        form_residual(i, theta.At({i}));
      }
      measure_block(wanted);
    }
    for (std::size_t i = 0; i < wanted; ++i) {
      values[i] = theta.At({i});
      if (!batch_norms) {
        form_residual(i, values[i]);
      }
      const auto [rho, scale] = measure_root(i, wanted, batch_norms);
      if (!std::isfinite(rho) || !std::isfinite(scale)) {
        return finish(SolverStatus::kNonfinite);
      }
      roots[i] = {values[i],
                  std::numeric_limits<double>::quiet_NaN(),
                  scale,
                  options.tolerance.Threshold(scale),
                  SolverStatus::kPartial,
                  false};
      ready &= rho <= roots[i].threshold;
      report.estimated_residual = std::max(report.estimated_residual, rho);
    }
    space.Copy(space.Slice(x, 0, wanted), space.Slice(output, 0, wanted));
    result.available_roots = wanted;
    report.output_valid = true;
    ++report.iterations;
    if (!std::isfinite(report.initial_residual)) {
      report.initial_residual = report.estimated_residual;
    }
    if constexpr (!lanczos && requires {
                    preconditioner.ObserveResidual(report.estimated_residual);
                  }) {
      preconditioner.ObserveResidual(report.estimated_residual);
    }
    if constexpr (!lanczos &&
                  requires { preconditioner.TakeUnfilteredRestart(ready); }) {
      if (preconditioner.TakeUnfilteredRestart(ready)) {
        // Restore the original starting space after filtering. Ritz vectors
        // alone can span an invariant subspace with higher eigenvalues.
        report.output_valid = false;
        result.available_roots = 0;
        projected = 0;
        hermitian = {};
        if (report.iterations == options.max_iterations) {
          return finish(SolverStatus::kIterationLimit);
        }
        // An apparently converged filtered root may suppress expansion of
        // the restored seeds, so restart without those Ritz vectors.
        auto retained = !ready && initial_columns <= m - wanted ? wanted : 0;
        if constexpr (image_storage) {
          if (!bounded_images) {
            op.DiscardImages();
          }
        }
        if (!retain_trials(0, space.Slice(x, 0, retained), true)) {
          return finish(report.status);
        }
        if (retained) {
          if (!bounded_trials) {
            space.Copy(space.Slice(x, 0, retained),
                       space.Slice(v, 0, retained));
          }
          if (!bounded_images) {
            space.Copy(space.Slice(ax, 0, retained),
                       space.Slice(av, 0, retained));
          }
        }
        active = retained;
        const auto add_initial = [&] {
          const SolverTimingScope timing(
              report.profile ? &report.timings.orthogonalization : nullptr);
          for (std::size_t j = 0; j < initial_columns; ++j) {
            const auto staged = trial_block(retained, active - retained + 1);
            const auto latest = space.Slice(staged, active - retained, 1);
            const auto direction = space.Column(latest, 0);
            space.Copy(space.Column(initial, j), direction);
            const auto one = orthogonalize_trial(direction);
            if (one.status != SolverStatus::kConverged) {
              return one.status;
            }
            if (one.rank && !retain_trials(active, latest, false)) {
              return report.status;
            }
            active += one.rank;
          }
          return SolverStatus::kConverged;
        };
        if (const auto status = add_initial();
            status != SolverStatus::kConverged) {
          return finish(status);
        }
        if (active == retained && retained) {
          retained = active = 0;
          if (!retain_trials(0, space.Slice(x, 0, 0), true)) {
            return finish(report.status);
          }
          if (const auto status = add_initial();
              status != SolverStatus::kConverged) {
            return finish(status);
          }
        }
        if (!active) {
          return finish(SolverStatus::kBreakdown);
        }
        if constexpr (can_bound_images) {
          if (bounded_images &&
              !op.StoreImages(0, av, space.Slice(ax, 0, retained), true)) {
            return finish(SolverStatus::kImageCapacity);
          }
        }
        if (!apply_images(retained, active - retained)) {
          return finish(report.status);
        }
        ++report.restarts;
        continue;
      }
    }
    if (ready) {
      const auto verified = finish(SolverStatus::kIterationLimit);
      if (verified.solve.status == SolverStatus::kConverged ||
          verified.termination == SolverStatus::kMatvecLimit ||
          verified.termination == SolverStatus::kOperatorFailure ||
          verified.termination == SolverStatus::kNonfinite) {
        return verified;
      }
      // A false cached-convergence candidate continues with fresh residuals.
    }
    if (active == n || report.iterations == options.max_iterations) {
      return finish(SolverStatus::kIterationLimit);
    }
    if constexpr (lanczos) {
      space.Copy(space.Column(av, active - 1), outside);
      const auto one = [&] {
        const SolverTimingScope timing(
            report.profile ? &report.timings.orthogonalization : nullptr);
        return OrthogonalizeVectorInto(space, space.Slice(v, 0, active),
                                       outside, coefficients, temporary,
                                       options.orthogonalization, &report.work);
      }();
      if (one.status != SolverStatus::kConverged) {
        return finish(one.status);
      }
      if (!one.rank) {
        return finish(SolverStatus::kBreakdown);
      }
    }
    bool restart = active == m;
    if constexpr (!lanczos && requires {
                    { op.NeedsCapacityRestart(0UZ, 0UZ) } -> std::same_as<bool>;
                  }) {
      if (!restart && active > keep_capacity) {
        restart = op.NeedsCapacityRestart(
            active, std::min({wanted, options.block_size, m - active}));
      }
    }
    if (restart) {
      const SolverTimingScope timing(report.profile ? &report.timings.restart
                                                    : nullptr);
      auto keep = keep_capacity;
      if (options.restart_cluster_gap) {
        const auto joins = [&](std::size_t boundary) {
          return theta.At({boundary}) - theta.At({boundary - 1}) <=
                 *options.restart_cluster_gap;
        };
        // Drop a whole unwanted cluster at the cutoff. A cluster containing
        // requested roots must fit together in the preplanned restart slots.
        if (joins(keep)) {
          while (keep > 1 && joins(keep - 1)) {
            --keep;
          }
          --keep;
          if (keep < nr) {
            auto required = keep_capacity + 1;
            while (required < active && joins(required)) {
              ++required;
            }
            result.restart_required_keep = required;
            return finish(SolverStatus::kRestartCapacity);
          }
        }
      }
      auto retained = ArrayColumnMatrix(full_c.Storage(), active, keep);
      if constexpr (can_bound_images) {
        if (bounded_images) {
          const auto staging = op.ImageStaging(av, keep);
          op.CombineImages(av, retained.AsConst(), staging);
          if (!op.StoreImages(0, av, staging, true)) {
            return finish(SolverStatus::kImageCapacity);
          }
        }
      }
      if constexpr (image_storage) {
        if (!bounded_images) {
          op.ImagesDense(space.Slice(av, 0, active));
        }
      }
      if constexpr (EigenInPlaceRestart<Space>) {
        // The projected eigensystem is in full_c and Real(); full_h is idle.
        if (bounded_trials) {
          const auto staging = trial_block(0, keep);
          combine_trials(retained, staging);
          if (!retain_trials(0, staging, true)) {
            return finish(report.status);
          }
        } else {
          space.CombinePrefixInPlace(space.Slice(v, 0, active),
                                     retained.AsConst(), full_h.Storage());
        }
        if (!bounded_images) {
          space.CombinePrefixInPlace(space.Slice(av, 0, active),
                                     retained.AsConst(), full_h.Storage());
        }
      } else {
        const auto saved_v = space.Slice(all, image_end, keep);
        space.CombineInto(space.Slice(v, 0, active), retained, saved_v);
        space.Copy(saved_v, space.Slice(v, 0, keep));
        if (!bounded_images) {
          const auto saved_av =
              space.Slice(all, image_end + keep_capacity, keep);
          space.CombineInto(space.Slice(av, 0, active), retained, saved_av);
          space.Copy(saved_av, space.Slice(av, 0, keep));
        }
      }
      active = keep;
      projected = 0;
      hermitian = {};
      ++report.restarts;
    }
    const auto old_active = active;
    if constexpr (lanczos) {
      space.Copy(outside, space.Column(v, active++));
    } else {
      for (std::size_t i = 0;
           i < wanted && active < m && active - old_active < options.block_size;
           ++i) {
        const auto rho =
            batch_norms
                ? norms[i]
                : SolverNorm(space, space.Column(residual, i), &report.work);
        if (rho <= roots[i].threshold) {
          continue;
        }
        const auto staged = trial_block(old_active, active - old_active + 1);
        const auto latest = space.Slice(staged, active - old_active, 1);
        auto direction = space.Column(latest, 0);
        const auto expand = [&] {
          if (!SolverPrecondition(space, preconditioner,
                                  space.Column(residual, i), direction,
                                  {report.iterations, values[i]}, report)) {
            return OrthogonalizationReport{report.status};
          }
          space.Scale(Scalar{-1}, direction);
          const SolverTimingScope timing(
              report.profile ? &report.timings.orthogonalization : nullptr);
          return orthogonalize_trial(direction);
        };
        auto one = expand();
        if constexpr (requires { preconditioner.RelaxDirections(); }) {
          // A rejected filtered direction may still expand the space before
          // filtering. RelaxDirections must make the same choice on all ranks.
          if (one.status == SolverStatus::kConverged && !one.rank &&
              preconditioner.RelaxDirections()) {
            one = expand();
          }
        }
        if (one.status != SolverStatus::kConverged) {
          return finish(one.status);
        }
        if (one.rank && !retain_trials(active, latest, false)) {
          return finish(report.status);
        }
        active += one.rank;
      }
    }
    if (active == old_active) {
      return finish(SolverStatus::kStagnation);
    }
    if (!apply_images(old_active, active - old_active)) {
      return finish(report.status);
    }
  }
  return finish(SolverStatus::kIterationLimit);
}

template <class Space, class Operator, class P, class Initial, class Output,
          class Monitor = SolverContinue>
EigenSolverReport DavidsonInto(const Space& space, Operator&& op,
                               P&& preconditioner, Initial initial,
                               std::span<double> values, Output output,
                               std::span<EigenRootReport> roots,
                               const EigenSolverOptions& options,
                               SolverWorkspace<Space>& workspace,
                               Monitor monitor = {}) {
  return HermitianEigenInto<false>(
      space, std::forward<Operator>(op), std::forward<P>(preconditioner),
      initial, values, output, roots, options, workspace, std::move(monitor));
}
template <class Space, class Operator, class Initial, class Output,
          class Monitor = SolverContinue>
EigenSolverReport LanczosInto(const Space& space, Operator&& op,
                              Initial initial, std::span<double> values,
                              Output output, std::span<EigenRootReport> roots,
                              const EigenSolverOptions& options,
                              SolverWorkspace<Space>& workspace,
                              Monitor monitor = {}) {
  return HermitianEigenInto<true>(
      space, std::forward<Operator>(op), IdentityPreconditioner{}, initial,
      values, output, roots, options, workspace, std::move(monitor));
}

template <LapackScalar T>
class EigenSolverResult {
 public:
  EigenSolverResult(DefaultResourceLease lease, std::size_t n,
                    std::size_t roots)
      : lease_(std::move(lease)),
        dimension_(n),
        values_(AllocateSolverBuffer<double>(lease_->GetAllocator(), roots)),
        vectors_(AllocateSolverBuffer<T>(lease_->GetAllocator(),
                                         ArrayMultiply(n, roots))),
        roots_(AllocateSolverBuffer<EigenRootReport>(lease_->GetAllocator(),
                                                     roots)) {}
  ~EigenSolverResult() = default;
  EigenSolverResult(const EigenSolverResult&) = delete;
  EigenSolverResult& operator=(const EigenSolverResult&) = delete;
  EigenSolverResult(EigenSolverResult&&) noexcept = default;
  EigenSolverResult& operator=(EigenSolverResult&&) = delete;
  std::span<double> Values() {
    return values_.Span();
  }
  std::span<const double> Values() const {
    return values_.Span();
  }
  auto Vectors() {
    return NDArray<T, 2>(vectors_.Span(), {dimension_, values_.Size()},
                         ArrayOrder::kColumnMajor);
  }
  auto Vectors() const {
    return NDArray<const T, 2>(vectors_.Span(), {dimension_, values_.Size()},
                               ArrayOrder::kColumnMajor);
  }
  std::span<EigenRootReport> Roots() {
    return roots_.Span();
  }
  std::span<const EigenRootReport> Roots() const {
    return roots_.Span();
  }
  const DefaultResourceLease& Resources() const {
    return lease_;
  }
  EigenSolverReport report;

 private:
  DefaultResourceLease lease_;
  std::size_t dimension_;
  Buffer<double> values_;
  Buffer<T> vectors_;
  Buffer<EigenRootReport> roots_;
};
template <bool lanczos, class Operator, class Initial, class P, class Monitor>
auto SolveEigenAutomatically(Operator&& op, Initial initial,
                             const EigenSolverOptions& options,
                             P&& preconditioner, Monitor monitor) {
  using T = typename Initial::ValueType;
  ArrayRequire(initial.Rank() == 2);
  const NDArraySpace<T> space(initial.shape()[0]);
  const auto plan = EigenWorkspace(space, options);
  auto lease = AcquireDefaultResources();
  EigenSolverResult<T> result(lease, space.Dimension(), options.nroots);
  auto backing = plan.Allocate(lease->GetAllocator());
  if (!backing) {
    throw std::bad_alloc();
  }
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  result.report = HermitianEigenInto<lanczos>(
      space, std::forward<Operator>(op), std::forward<P>(preconditioner),
      space.ReadOnly(initial), result.Values(), result.Vectors(),
      result.Roots(), options, workspace, std::move(monitor));
  result.report.solve.result_bytes = ArraySizeAdd(
      ArrayMultiply(ArrayMultiply(space.Dimension(), options.nroots),
                    sizeof(T)),
      ArrayMultiply(options.nroots, sizeof(double) + sizeof(EigenRootReport)));
  return result;
}
template <class Operator, class Initial, class P = IdentityPreconditioner,
          class Monitor = SolverContinue>
auto Davidson(Operator&& op, Initial initial,
              const EigenSolverOptions& options = {}, P preconditioner = {},
              Monitor monitor = {}) {
  return SolveEigenAutomatically<false>(std::forward<Operator>(op), initial,
                                        options, std::move(preconditioner),
                                        std::move(monitor));
}
template <class Operator, class U, class Monitor = SolverContinue>
auto Lanczos(Operator&& op, NDArray<U, 1> initial,
             const EigenSolverOptions& options = {}, Monitor monitor = {}) {
  using T = typename NDArray<U, 1>::ValueType;
  const auto input = initial.AsConst();
  const auto block = NDArray<const T, 2>(input.Storage(), {input.Size(), 1},
                                         {input.strides()[0], 0},
                                         input.Origin(), input.IsConjugated());
  return SolveEigenAutomatically<true>(std::forward<Operator>(op), block,
                                       options, IdentityPreconditioner{},
                                       std::move(monitor));
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_EIGENSOLVER_HPP
