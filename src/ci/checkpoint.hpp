#ifndef AUTOQC_CI_CHECKPOINT_HPP
#define AUTOQC_CI_CHECKPOINT_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "mol/basis.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/checkpoint.hpp"
#include "utils/eigensolver.hpp"
#include "utils/ga_space.hpp"

namespace autoqc {

#if defined(AUTOQC_USE_HDF5)

struct FCICheckpointInfo {
  std::uint64_t generation;
  EigenSolverOptions controls;
};

using FCICheckpointHeader = std::array<std::uint64_t, 21>;
inline constexpr std::uint64_t kFCICheckpointMagic = 0x415143464349;
inline constexpr std::uint64_t kFCICheckpointVersion = 1;

template <LapackScalar T>
auto FCICheckpointArrays(std::size_t dimension, std::size_t roots) {
  return std::array{CheckpointArray<std::uint64_t, 1>(
                        "fci_header", {FCICheckpointHeader{}.size()}),
                    CheckpointArray<double, 2>("roots", {roots, 4}),
                    CheckpointArray<T, 2>("coefficients", {roots, dimension})};
}

inline FCICheckpointHeader EncodeFCICheckpoint(
    std::size_t dimension, std::size_t roots,
    std::array<std::uint64_t, 4> basis, const EigenSolverOptions& controls) {
  const auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
  return {kFCICheckpointMagic,
          kFCICheckpointVersion,
          dimension,
          roots,
          basis[0],
          basis[1],
          basis[2],
          basis[3],
          controls.nroots,
          controls.block_size,
          controls.max_subspace,
          controls.restart_keep,
          controls.max_iterations,
          controls.max_matvecs,
          bits(controls.tolerance.absolute),
          bits(controls.tolerance.relative),
          as<std::uint64_t>(controls.orthogonalization.method),
          bits(controls.orthogonalization.absolute_cutoff),
          bits(controls.orthogonalization.relative_cutoff),
          bits(controls.hermitian_relative),
          bits(controls.restart_cluster_gap.value_or(-1.))};
}

inline EigenSolverOptions DecodeFCICheckpoint(
    const FCICheckpointHeader& header, std::size_t dimension, std::size_t roots,
    std::array<std::uint64_t, 4> basis) {
  const auto& [magic, version, rows, saved, b0, b1, b2, b3, wanted, block,
               subspace, keep, iterations, matvecs, absolute, relative, gram,
               orth_absolute, orth_relative, hermitian, cluster] = header;
  ArrayRequire(magic == kFCICheckpointMagic &&
                   version == kFCICheckpointVersion && rows == dimension &&
                   saved == roots && std::array{b0, b1, b2, b3} == basis &&
                   roots <= wanted &&
                   gram <= as<std::uint64_t>(GramSchmidt::kCgs2),
               ArrayErrorCode::kLayout);
  for (auto x : {wanted, block, subspace, keep, iterations, matvecs}) {
    ArrayRequire(std::in_range<std::size_t>(x), ArrayErrorCode::kOverflow);
  }
  const auto number = [](std::uint64_t x) { return std::bit_cast<double>(x); };
  EigenSolverOptions controls{
      .nroots = static_cast<std::size_t>(wanted),
      .block_size = static_cast<std::size_t>(block),
      .max_subspace = static_cast<std::size_t>(subspace),
      .restart_keep = static_cast<std::size_t>(keep),
      .max_iterations = static_cast<std::size_t>(iterations),
      .max_matvecs = static_cast<std::size_t>(matvecs),
      .tolerance = {number(absolute), number(relative)},
      .orthogonalization = {static_cast<GramSchmidt>(gram),
                            number(orth_absolute), number(orth_relative)},
      .execution = {},
      .hermitian_relative = number(hermitian),
      .restart_cluster_gap = {}};
  if (number(cluster) != -1.) {
    controls.restart_cluster_gap = number(cluster);
  }
  controls.Validate(dimension);
  return controls;
}

inline void CheckFCICheckpointRoot(const EigenRootReport& root,
                                   SolverTolerance tolerance) {
  ArrayRequire(root.verified && root.status == SolverStatus::kConverged &&
                   std::isfinite(root.value) && std::isfinite(root.residual) &&
                   std::isfinite(root.scale) && std::isfinite(root.threshold) &&
                   root.residual >= 0. && root.scale >= 0. &&
                   root.threshold == tolerance.Threshold(root.scale) &&
                   root.residual <= root.threshold,
               ArrayErrorCode::kNumeric);
}

// Collective. The [root, logical coefficient] dataset has no MPI layout.
// Each rank contributes its owned coefficient interval from the borrowed bank.
template <class Operator>
ScratchPath SaveFCICheckpoint(
    ScratchSession& session, const Operator& op,
    typename Operator::Geometry::ConstBlock states,
    std::span<const EigenRootReport> roots, const EigenSolverOptions& controls,
    Allocator allocator, std::string_view name = "fci.chk",
    std::uint64_t generation = 1, std::size_t io_bytes = 64UZ * 1024,
    HdfBackend backend = HdfBackend::kAuto, bool allow_root_streaming = false) {
  using T = typename Operator::Geometry::Scalar;
  auto& context = session.Context();
  context.Validate([&] {
    const auto& space = op.DistributedSpace();
    ArrayRequire(&space.Context() == &context && !roots.empty() &&
                     space.Columns(states) == roots.size() &&
                     roots.size() <= controls.nroots,
                 ArrayErrorCode::kLayout);
    controls.Validate(space.Dimension());
    for (const auto& root : roots) {
      CheckFCICheckpointRoot(root, controls.tolerance);
    }
  });
  const auto& space = op.DistributedSpace();
  space.MatchBank(states);
  const auto header = EncodeFCICheckpoint(
      space.Dimension(), roots.size(), op.CoefficientBasisIdentity(), controls);
  context.MatchWords(header);
  Buffer<double> reports;
  BasisHash hash;
  context.Validate([&] {
    if (context.Rank() == 0) {
      reports = AllocateSolverBuffer<double>(allocator,
                                             ArrayMultiply(roots.size(), 4));
    }
    auto index = 0UZ;
    for (const auto& root : roots) {
      for (auto value :
           {root.value, root.residual, root.scale, root.threshold}) {
        hash.Word(std::bit_cast<std::uint64_t>(value));
        if (context.Rank() == 0) {
          reports.Data()[index++] = value;
        }
      }
    }
  });
  const auto digest = hash.Finish();
  std::array<std::uint64_t, BasisDigest{}.size()> words;
  std::ranges::copy(digest, words.begin());
  context.MatchWords(words);

  const auto specs = FCICheckpointArrays<T>(space.Dimension(), roots.size());
  CheckpointPlan plan(session, allocator, name, specs, backend,
                      allow_root_streaming);
  auto writer = plan.Begin(generation);
  try {
    const auto write = [&]<class U, std::size_t rank>(
                           std::string_view dataset,
                           const std::array<std::size_t, rank>& offset,
                           NDArray<U, rank> view) {
      IOPlan<std::remove_const_t<U>, rank> io(context, allocator, io_bytes);
      writer.WriteBlock(dataset, offset, view, io);
    };
    const auto header_data = context.Rank() == 0
                                 ? std::span<const std::uint64_t>(header)
                                 : std::span<const std::uint64_t>{};
    write("fci_header", std::array{0UZ},
          NDArray<const std::uint64_t, 1>(header_data, {header_data.size()}));
    write("roots", std::array{0UZ, 0UZ},
          NDArray<const double, 2>(reports.Span(), {reports.Size() / 4, 4}));
    space.WithLocal(states, [&](auto tile) {
      write("coefficients", std::array{0UZ, space.LocalBegin()},
            tile.TransposeView({1, 0}));
    });
    writer.Commit();
  } catch (...) {
    writer.Abort();
    throw;
  }
  ScratchPath path;
  path.Assign(plan.Path());
  return path;
}

// Collective. The returned root reports describe the saved solve. A fresh
// SolveInto on the loaded bank measures residuals in the current run.
template <class Operator>
FCICheckpointInfo LoadFCICheckpoint(const Operator& op, std::string_view path,
                                    typename Operator::Geometry::Block states,
                                    std::span<EigenRootReport> roots,
                                    Allocator allocator,
                                    HdfStoragePolicy policy = {},
                                    std::uint64_t expected_generation = 0,
                                    std::size_t io_bytes = 64UZ * 1024) {
  using T = typename Operator::Geometry::Scalar;
  const auto& space = op.DistributedSpace();
  auto& context = space.Context();
  Buffer<double> reports;
  context.Validate([&] {
    ArrayRequire(!roots.empty() && roots.size() <= space.Dimension() &&
                     space.Columns(states) == roots.size(),
                 ArrayErrorCode::kLayout);
    reports =
        AllocateSolverBuffer<double>(allocator, ArrayMultiply(roots.size(), 4));
  });
  space.MatchBank(states);
  const auto specs = FCICheckpointArrays<T>(space.Dimension(), roots.size());
  CheckpointReader reader(context, allocator, path, specs, policy,
                          expected_generation);
  try {
    const auto read = [&]<class U, std::size_t rank>(
                          std::string_view dataset,
                          const std::array<std::size_t, rank>& offset,
                          NDArray<U, rank> view) {
      IOPlan<U, rank> io(context, allocator, io_bytes);
      reader.ReadBlockInto(dataset, offset, view, io);
    };
    FCICheckpointHeader header{};
    const auto header_data = context.Rank() == 0
                                 ? std::span<std::uint64_t>(header)
                                 : std::span<std::uint64_t>{};
    read("fci_header", std::array{0UZ},
         NDArray<std::uint64_t, 1>(header_data, {header_data.size()}));
    context.Broadcast(std::span(header), 0);
    EigenSolverOptions controls;
    context.Validate([&] {
      controls = DecodeFCICheckpoint(header, space.Dimension(), roots.size(),
                                     op.CoefficientBasisIdentity());
    });
    const auto root_data =
        context.Rank() == 0 ? reports.Span() : std::span<double>{};
    read("roots", std::array{0UZ, 0UZ},
         NDArray<double, 2>(root_data, {root_data.size() / 4, 4}));
    context.Broadcast(reports.Span(), 0);
    const auto report = [&](std::size_t i) {
      const auto values = reports.Span().subspan(4 * i, 4);
      return EigenRootReport{
          values[0], values[1], values[2], values[3], SolverStatus::kConverged,
          true};
    };
    context.Validate([&] {
      for (auto i = 0UZ; i < roots.size(); ++i) {
        CheckFCICheckpointRoot(report(i), controls.tolerance);
      }
    });
    space.WithLocal(states, [&](auto tile) {
      read("coefficients", std::array{0UZ, space.LocalBegin()},
           tile.TransposeView({1, 0}));
    });
    const auto generation = reader.Generation();
    reader.Close();
    for (auto i = 0UZ; i < roots.size(); ++i) {
      roots[i] = report(i);
    }
    return {generation, controls};
  } catch (...) {
    reader.Close();
    throw;
  }
}

#endif

}  // namespace autoqc
#endif  // AUTOQC_CI_CHECKPOINT_HPP
