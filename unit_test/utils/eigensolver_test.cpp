#include "utils/eigensolver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

template <class T>
void CheckRestartedEigen() {
  constexpr std::size_t kN = 17;
  NDArraySpace<T> space(kN);
  std::array<T, kN * kN> matrix{};
  for (std::size_t i = 0; i < kN; ++i) {
    matrix[kN * i + i] = T(2. + .1 * static_cast<double>(i));
    if (i + 1 < kN) {
      T off(-.6);
      if constexpr (!std::same_as<T, double>) {
        off += T{0, .35};
      }
      matrix[kN * i + i + 1] = off;
      matrix[kN * (i + 1) + i] = ArrayConjugate(off);
    }
  }
  std::array<double, kN> oracle_values{};
  std::array<T, kN * kN> oracle_vectors{};
  const auto oracle_plan = SolverWorkspacePlan<decltype(space)>::Prepare(
      space, 0, 0, 0, 0, EighWorkspace<T>(kN));
  auto oracle_backing = oracle_plan.Allocate(SystemAllocator());
  ASSERT_TRUE(oracle_backing);
  SolverWorkspace oracle_workspace(oracle_plan, space,
                                   oracle_backing.Value().Span());
  ASSERT_EQ(EighInto(NDArray<const T, 2>(matrix, {kN, kN}),
                     NDArray<double, 1>(oracle_values, {kN}),
                     NDArray<T, 2>(oracle_vectors, {kN, kN}),
                     oracle_workspace.Lapack()),
            0);
  std::size_t calls = 0;
  auto op = [&](auto x, auto y) {
    ++calls;
    for (std::size_t i = 0; i < kN; ++i) {
      T value{};
      for (std::size_t j = 0; j < kN; ++j) {
        value += matrix[kN * i + j] * x.At({j});
      }
      y.At({i}) = value;
    }
  };
  std::array<T, 2UZ * kN> initial_raw{}, output_raw{};
  auto initial = space.Bind(initial_raw, 2), output = space.Bind(output_raw, 2);
  for (std::size_t i = 0; i < kN; ++i) {
    initial.At({i, 0}) = T(std::cos(1.3 * static_cast<double>(i + 1)));
    initial.At({i, 1}) = T(std::sin(.7 * static_cast<double>(i + 1)));
    if constexpr (!std::same_as<T, double>) {
      initial.At({i, 0}) += T{0, std::sin(static_cast<double>(i * i + 1))};
      initial.At({i, 1}) += T{0, std::cos(static_cast<double>(i + 2))};
    }
  }
  EigenSolverOptions options;
  options.nroots = 2;
  options.max_subspace = 7;
  options.restart_keep = 3;
  options.max_iterations = 300;
  options.max_matvecs = 1000;
  options.tolerance = {1e-12, 1e-10};
  const auto plan = EigenWorkspace(space, options);
  EXPECT_EQ(plan.Vectors(), 2 * options.max_subspace + 3 * options.nroots + 1);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  std::array<double, 2> values{};
  std::array<EigenRootReport, 2> roots{};
  for (bool lanczos : {false, true}) {
    calls = 0;
    const auto report =
        lanczos
            ? LanczosInto(space, op, space.ReadOnly(space.Slice(initial, 0, 1)),
                          std::span(values), output, std::span(roots), options,
                          workspace)
            : DavidsonInto(space, op, IdentityPreconditioner{},
                           space.ReadOnly(initial), std::span(values), output,
                           std::span(roots), options, workspace);
    ASSERT_EQ(report.solve.status, SolverStatus::kConverged)
        << "Lanczos " << lanczos << " status " << int(report.termination)
        << " iterations " << report.solve.iterations << " estimated "
        << report.solve.estimated_residual;
    EXPECT_GT(report.solve.restarts, 0);
    EXPECT_EQ(calls, report.solve.work.a_calls);
    EXPECT_EQ(budget.Stats().allocations, 1);
    EXPECT_EQ(report.single_start_multiplicity_limited, lanczos);
    for (std::size_t j = 0; j < 2; ++j) {
      EXPECT_NEAR(values[j], oracle_values[j], 2e-10);
      EXPECT_TRUE(roots[j].verified);
      EXPECT_LE(roots[j].residual, roots[j].threshold);
      for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_NEAR(std::abs(space.Dotc(space.Column(output, i),
                                        space.Column(output, j)) -
                             T(i == j)),
                    0, 4e-12);
      }
    }
  }
}
TEST(EigenSolver, RealDavidsonAndThickRestartLanczos) {
  CheckRestartedEigen<double>();
}
TEST(EigenSolver, ComplexDavidsonAndThickRestartLanczos) {
  CheckRestartedEigen<std::complex<double>>();
}

TEST(EigenSolver, RejectsAsymmetryBetweenOldAndNewDirections) {
  using T = std::complex<double>;
  const std::array<T, 2> seed{T{1}, T{}};
  const NDArray<const T, 2> initial(seed, {2, 1});
  const auto op = [](auto x, auto y) {
    y.At({0}) = x.At({0});
    y.At({1}) = T(0., .5) * x.At({0}) + 3. * x.At({1});
  };
  const auto result = Davidson(op, initial);
  EXPECT_EQ(result.report.termination, SolverStatus::kInvalidAssumption);
  EXPECT_EQ(result.report.solve.iterations, 1);
  EXPECT_EQ(result.report.solve.work.a_vectors, 2);
  EXPECT_DOUBLE_EQ(result.report.hermitian_defect, .5);
}

TEST(EigenSolver, GramBorderRejectsScratchOverlappingOldImages) {
  const NDArraySpace<double> space(3);
  std::array<double, 6> basis{}, images{1., 2., 3., 4., 5., 6.};
  const auto before = images;
  EXPECT_THROW(space.GramBorderInto(space.Bind(basis, 2), space.Bind(images, 2),
                                    1, std::span(images).first(3)),
               ArrayError);
  EXPECT_EQ(images, before);
}

TEST(EigenSolver, TallComplexGramBorderIncludesFinalRows) {
  using T = std::complex<double>;
  using Wide = std::complex<long double>;
  constexpr auto kRows = 65538UZ, kColumns = 3UZ, kPrevious = 2UZ;
  const NDArraySpace<T> space(kRows);
  const auto allocator = SystemAllocator();
  auto basis = AllocateSolverBuffer<T>(allocator, kRows * kColumns);
  auto images = AllocateSolverBuffer<T>(allocator, kRows * kColumns);
  const auto v = space.Bind(basis.Span(), kColumns);
  const auto w = space.Bind(images.Span(), kColumns);
  const auto normalization = 1. / std::sqrt(double(kRows));
  for (auto r = 0UZ; r < kRows; ++r) {
    const auto reflected = std::min(r, kRows - 1 - r);
    const auto diagonal = 106. + .005 * double(reflected % 1049);
    for (auto j = 0UZ; j < kColumns; ++j) {
      const auto phase = double((j + 1) * (reflected % 17749)) / 153.;
      const auto sign = j && r >= kRows / 2 ? -1. : 1.;
      v.At({r, j}) = normalization * sign * T(std::cos(phase), std::sin(phase));
      w.At({r, j}) = diagonal * v.At({r, j});
    }
  }
  const auto reference = [&](std::size_t i, std::size_t j) {
    Wide value{};
    for (auto r = 0UZ; r < kRows; ++r) {
      value += std::conj(Wide(v.At({r, i}))) * Wide(w.At({r, j}));
    }
    return T(value);
  };
  std::array<T, kColumns * kColumns - kPrevious * kPrevious> gram{};
  space.GramBorderInto(v.AsConst(), w.AsConst(), kPrevious, gram);
  const auto [right, lower] =
      ArrayGramBorder(std::span<T>(gram), kColumns, kPrevious);
  for (auto j = 0UZ; j < kColumns; ++j) {
    EXPECT_LT(std::abs(right.At({j, 0}) - reference(j, kPrevious)), 2e-12);
  }
  for (auto j = 0UZ; j < kPrevious; ++j) {
    EXPECT_LT(std::abs(lower.At({0, j}) - reference(kPrevious, j)), 2e-12);
  }
}

TEST(EigenSolver, RetriesARejectedFilteredDirection) {
  const NDArraySpace<double> space(2);
  const auto op = [](auto x, auto y) {
    y.At({0}) = x.At({0});
    y.At({1}) = 3. * x.At({1});
  };
  struct FilteredPreconditioner {
    bool filtered = true;
    void operator()(NDArray<const double, 1> input, NDArray<double, 1> output,
                    SolverStep) const {
      if (filtered) {
        FillInto(output, 0.);
      } else {
        CopyInto(input, output);
      }
    }
    bool RelaxDirections() {
      return std::exchange(filtered, false);
    }
  } preconditioner;
  std::array<double, 2> start{1., 1.}, result{};
  std::array<double, 1> values{};
  std::array<EigenRootReport, 1> roots{};
  EigenSolverOptions options;
  options.max_subspace = 2;
  options.restart_keep = 1;
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  const auto report =
      DavidsonInto(space, op, preconditioner, space.Bind(start, 1).AsConst(),
                   values, space.Bind(result, 1), roots, options, workspace);
  EXPECT_FALSE(preconditioner.filtered);
  EXPECT_EQ(report.solve.work.p_calls, 2U);
  EXPECT_EQ(report.solve.status, SolverStatus::kConverged);
  EXPECT_NEAR(values[0], 1., 1e-12);
  EXPECT_TRUE(roots[0].verified);
}

TEST(EigenSolver, RestoresStartingSpaceBeforeAcceptingFilteredRoots) {
  const NDArraySpace<double> space(3);
  const auto op = [](auto x, auto y) {
    constexpr std::array diagonal{1., 2., 4.};
    for (std::size_t i = 0; i < diagonal.size(); ++i) {
      y.At({i}) = diagonal[i] * x.At({i});
    }
  };
  struct FilteredPreconditioner {
    bool filtered = true;
    void operator()(NDArray<const double, 1> input, NDArray<double, 1> output,
                    SolverStep) const {
      if (filtered) {
        FillInto(output, 0.);
        output.At({1}) = 1.;
      } else {
        CopyInto(input, output);
      }
    }
    bool TakeUnfilteredRestart(bool ready) {
      return ready && std::exchange(filtered, false);
    }
  } preconditioner;
  std::array start{.1, 1., 1.};
  std::array<double, 3> result{};
  std::array<double, 1> values{};
  std::array<EigenRootReport, 1> roots{};
  EigenSolverOptions options;
  options.max_subspace = 3;
  options.restart_keep = 1;
  options.tolerance = {1e-12, 0.};
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  const auto report =
      DavidsonInto(space, op, preconditioner, space.Bind(start, 1).AsConst(),
                   values, space.Bind(result, 1), roots, options, workspace);
  EXPECT_EQ(report.solve.restarts, 1U);
  EXPECT_EQ(report.solve.status, SolverStatus::kConverged);
  EXPECT_NEAR(values[0], 1., 1e-12);
  EXPECT_TRUE(roots[0].verified);
}

TEST(EigenSolver, ReportsCapacityForUnconvergedRitzCluster) {
  const NDArraySpace<double> space(4);
  const std::array<double, 4> diagonal{0., -1., 2., 3.};
  auto op = [&](auto x, auto y) {
    for (std::size_t i = 0; i < diagonal.size(); ++i) {
      y.At({i}) = diagonal[i] * x.At({i});
    }
  };
  std::array<double, 8> start{1, 0, 1, 0, 0, 1, 0, 1};
  std::array<double, 4> output{};
  std::array<double, 1> values{};
  std::array<EigenRootReport, 1> roots{};
  EigenSolverOptions options;
  options.max_subspace = 2;
  options.restart_keep = 1;
  options.restart_cluster_gap = 1e-12;
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(SystemAllocator());
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  const auto report =
      DavidsonInto(space, op, IdentityPreconditioner{},
                   space.Bind(start, 2).AsConst(), std::span(values),
                   space.Bind(output, 1), std::span(roots), options, workspace);
  EXPECT_EQ(report.termination, SolverStatus::kRestartCapacity);
  EXPECT_EQ(report.restart_required_keep, 2);
  EXPECT_EQ(report.solve.restarts, 0);
  EXPECT_TRUE(roots[0].verified);
  EXPECT_GT(roots[0].residual, roots[0].threshold);
}

}  // namespace autoqc
