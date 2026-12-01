#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <span>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/eigensolver.hpp"
#include "utils/ga_space.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"

namespace autoqc {

static RuntimeOptions GAEigenRuntime() {
  return {.use_mpi = std::getenv("AUTOQC_GA_EIGEN_MPI") != nullptr,
          .topology = {.max_ranks_per_node = 2,
                       .node_threads = 4,
                       .node_memory_bytes = 512UZ * 1024 * 1024}};
}

TEST(GlobalArrayEigen, GeometryAndEmptyRank) {
  Runtime runtime(GAEigenRuntime());
  ExecutionContext context(runtime);
  BudgetAllocator budget(SystemAllocator());
  const auto allocator = budget.GetAllocator();
  using T = std::complex<double>;
  {
    constexpr std::array<std::uint64_t, 1> kBasis{7};
    const auto layout = GlobalArraySpace<T>::LayoutBytes(context, 1);
    GlobalArraySpace<T> space(context, 1, kBasis, allocator, layout);
    EXPECT_EQ(space.LocalRows(), context.Rank() == 0 ? 1 : 0);
    const auto required = space.BankRequirements(2);
    auto bank = space.MakeBank(2, allocator, required.TotalBytes());
    const auto a = space.Bind(bank);
    space.Fill(space.Column(a, 0), T(3, 4));
    space.Fill(space.Column(a, 1), T(-3, 4));
    EXPECT_DOUBLE_EQ(space.Norm(space.Column(a, 0)), 5);
    EXPECT_EQ(space.Dotc(space.Column(a, 0), space.Column(a, 1)), T(7, 24));
    std::array<T, 4> data{};
    const NDArray<T, 2> gram(data, {2, 2}, ArrayOrder::kColumnMajor);
    space.GramInto(a, a, gram);
    EXPECT_EQ(gram.At({0, 1}), T(7, 24));
    EXPECT_EQ(gram.At({1, 0}), T(7, -24));
    std::array<T, 3> border{};
    space.GramBorderInto(a, a, 1, border);
    EXPECT_EQ(border, (std::array{T(7, 24), T(25), T(7, -24)}));

    const auto second = space.Column(a, 1);
    std::array<T, 3> projection{T{}, T{}, T(9)};
    space.ProjectVectorInto(a, second, projection);
    EXPECT_EQ(projection[0], gram.At({0, 1}));
    EXPECT_EQ(projection[1], gram.At({1, 1}));
    EXPECT_EQ(projection[2], T(9));

    const double big = std::numeric_limits<double>::max() / 2;
    auto x = space.Column(a, 0);
    space.Fill(x, T(big, big));
    EXPECT_DOUBLE_EQ(space.Norm(x) / big, std::sqrt(2.));
    const std::array blocks{space.ReadOnly(space.Slice(a, 0, 1)),
                            space.ReadOnly(space.Slice(a, 1, 1))};
    std::array<double, 2> norms{}, norm_scratch{};
    const auto tiny = std::numeric_limits<double>::min() / 2;
    space.Fill(second, T(tiny, 0));
    const auto norm_allocations = budget.Stats().allocations;
    space.NormsInto(blocks, norms, norm_scratch);
    EXPECT_DOUBLE_EQ(norms[0] / big, std::sqrt(2.));
    EXPECT_EQ(norms[1], tiny);
    EXPECT_EQ(budget.Stats().allocations, norm_allocations);
    space.Fill(second);
    space.Fill(x, T(0, std::numeric_limits<double>::quiet_NaN()));
    EXPECT_TRUE(std::isnan(space.Norm(x)));
    space.NormsInto(blocks, norms, norm_scratch);
    EXPECT_TRUE(std::isnan(norms[0]));
    EXPECT_EQ(norms[1], 0.);

    constexpr std::array<std::uint64_t, 1> kOtherBasis{8};
    GlobalArraySpace<T> other(context, 1, kOtherBasis, allocator);
    EXPECT_THROW(other.Bind(bank), ArrayError);
    if (context.Size() > 1) {
      auto other_bank = other.MakeBank(2, allocator);
      const auto foreign = other.Column(other.Bind(other_bank), 1);
      EXPECT_THROW(space.Dotc(x, context.Rank() ? x : foreign), ArrayError);
      EXPECT_THROW(space.Norm(context.Rank() ? x : foreign), ArrayError);
      const std::array invalid_blocks{
          blocks[0],
          context.Rank() ? blocks[1] : other.ReadOnly(other.Bind(other_bank))};
      EXPECT_THROW(space.NormsInto(invalid_blocks, norms, norm_scratch),
                   ArrayError);
      const auto scratch_size = context.Rank() ? norms.size() : 1UZ;
      EXPECT_THROW(space.NormsInto(blocks, norms,
                                   std::span(norm_scratch).first(scratch_size)),
                   ArrayError);
      EXPECT_THROW(space.NormsInto(blocks, norms, norms), ArrayError);
      EXPECT_THROW(
          space.GramBorderInto(a, context.Rank() ? a : other.Bind(other_bank),
                               1, border),
          ArrayError);
      EXPECT_THROW(space.ProjectVectorInto(a, context.Rank() ? second : foreign,
                                           projection),
                   ArrayError);
      const auto available = context.Rank() ? projection.size() : 1UZ;
      EXPECT_THROW(space.ProjectVectorInto(
                       a, second, std::span(projection).first(available)),
                   ArrayError);
      const auto count = as<std::size_t>(context.Rank() != 0);
      const NDArray<T, 2> partial_gram(data, {count, 2},
                                       ArrayOrder::kColumnMajor);
      EXPECT_THROW(space.GramInto(space.Slice(a, 0, count), a, partial_gram),
                   ArrayError);

      constexpr auto wide_dimension = BlasCapabilities::kIntegerLimit + 1;
      GlobalArraySpace<T> wide(context, wide_dimension, kBasis, allocator);
      EXPECT_EQ(wide.Dimension(), wide_dimension);
      EXPECT_LE(wide.LocalRows(), BlasCapabilities::kIntegerLimit);
      EXPECT_EQ(wide.BankRequirements(1).elements, wide.LocalRows());
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

TEST(GlobalArrayEigen, ComplexNeighborActionAndCollectiveFailures) {
  Runtime runtime(GAEigenRuntime());
  ExecutionContext context(runtime);
  BudgetAllocator budget(SystemAllocator());
  const auto allocator = budget.GetAllocator();
  using T = std::complex<double>;
  {
    constexpr std::size_t kDimension = 9;
    constexpr std::array<std::uint64_t, 1> kBasis{9};
    const GlobalArraySpace<T> space(context, kDimension, kBasis, allocator);
    if (context.Size() == 2) {
      EXPECT_EQ(space.LocalRows(), context.Rank() == 0 ? 5 : 4);
    }
    EigenSolverOptions options;
    options.nroots = 2;
    options.max_subspace = 7;
    options.restart_keep = 3;
    options.tolerance = {1e-12, 0};
    options.orthogonalization.method = GramSchmidt::kCgs2;
    const auto plan = EigenWorkspace(space, options);
    auto backing = plan.Allocate(allocator);
    context.Require(static_cast<bool>(backing));
    SolverWorkspace workspace(plan, space, backing.Value().Span());
    const auto required = space.BankRequirements(plan.Vectors());
    const auto before_bank = budget.Stats().live_bytes;
    EXPECT_THROW(
        workspace.PrepareVectorBank(allocator, required.metadata_bytes - 1),
        ArrayError);
    workspace.PrepareVectorBank(allocator, required.metadata_bytes);
    EXPECT_EQ(budget.Stats().live_bytes - before_bank, required.metadata_bytes);
    EXPECT_EQ(required.elements, space.LocalRows() * plan.Vectors());

    auto input = space.MakeBank(2, allocator);
    auto output = space.MakeBank(2, allocator);
    const auto x = space.Bind(input);
    const auto y = space.Bind(output);
    if (context.Size() == 2) {
      const auto subnormal = std::numeric_limits<double>::denorm_min();
      const auto infinity = std::numeric_limits<double>::infinity();
      const auto nan = std::numeric_limits<double>::quiet_NaN();
      space.Fill(y);
      space.WithLocal(y, [&](auto tile) {
        tile.At({0, 0}) = tile.At({1, 0}) = T(subnormal);
        tile.At({0, 1}) = context.Rank() ? T(infinity, nan) : T(infinity);
      });
      const std::array blocks{space.ReadOnly(y)};
      std::array<double, 2> norms{}, scratch{};
      space.NormsInto(blocks, norms, scratch);
      EXPECT_EQ(norms[0], 2. * subnormal);
      EXPECT_TRUE(std::isnan(norms[1]));
      space.Fill(space.Column(y, 1), T(infinity));
      space.NormsInto(blocks, norms, scratch);
      EXPECT_EQ(norms[1], infinity);
    }
    space.Fill(x);
    space.WithLocal(x, [&](auto tile) {
      if (space.LocalBegin() == 0) {
        tile.At({0, 0}) = T{1};
        tile.At({1, 1}) = T{1};
      }
    });

    std::size_t nonzero_remote = 0;
    const auto apply = [&](auto source, auto target) {
      T left{}, right{};
      const auto rank = context.Rank();
      // Exchange endpoints only. The open-chain spectrum is independent of
      // the hopping phase and provides an analytic oracle for the full action.
      for (int owner = 0; owner < context.Size() && owner < int(kDimension);
           ++owner) {
        std::array<T, 2> endpoints{};
        if (rank == owner) {
          space.WithLocal(source, [&](auto tile) {
            endpoints = {tile.At({0}), tile.At({tile.Size() - 1})};
          });
        }
        if (context.Size() > 1) {
          context.Broadcast(std::span(endpoints), owner);
        }
        if (owner + 1 == rank) {
          left = endpoints[1];
        }
        if (owner - 1 == rank) {
          right = endpoints[0];
        }
      }
      nonzero_remote += left != T{} || right != T{};
      constexpr T hopping(.4, .3);
      space.WithLocal(source, [&](auto from) {
        space.WithLocal(target, [&](auto to) {
          for (std::size_t k = 0; k < from.Size(); ++k) {
            const auto prev = k == 0 ? left : from.At({k - 1});
            const auto next = k + 1 == from.Size() ? right : from.At({k + 1});
            to.At({k}) =
                std::conj(hopping) * prev + 3. * from.At({k}) + hopping * next;
          }
        });
      });
    };

    std::array<double, 2> energies{};
    std::array<EigenRootReport, 2> roots{};
    const auto solve = [&](auto op, auto p, auto monitor, const auto& chosen) {
      return DavidsonInto(space, op, p, space.ReadOnly(x), std::span(energies),
                          y, std::span(roots), chosen, workspace, monitor);
    };
    const auto failure = [&](auto, auto) {
      if (context.Rank() == 0) {
        throw ArrayError(ArrayErrorCode::kBackend);
      }
    };
    auto report =
        solve(failure, IdentityPreconditioner{}, SolverContinue{}, options);
    EXPECT_EQ(report.termination, SolverStatus::kOperatorFailure);
    EXPECT_EQ(report.solve.work.a_vectors, 1);

    const auto failed_preconditioner = [&](auto residual, auto direction,
                                           auto) {
      space.Copy(residual, direction);
      return context.Rank() != 0;
    };
    report = solve(apply, failed_preconditioner, SolverContinue{}, options);
    EXPECT_EQ(report.termination, SolverStatus::kPreconditionerFailure);
    report = solve(
        apply, IdentityPreconditioner{},
        [&](SolverSnapshot) { return context.Rank() != 0; }, options);
    EXPECT_EQ(report.termination, SolverStatus::kUserStop);

    if (context.Size() > 1) {
      auto differs = options;
      differs.tolerance.absolute *= context.Rank() + 1;
      EXPECT_THROW(
          solve(apply, IdentityPreconditioner{}, SolverContinue{}, differs),
          ArrayError);
      const auto value_count = context.Rank() == 0 ? 1UZ : energies.size();
      EXPECT_THROW(DavidsonInto(space, apply, IdentityPreconditioner{},
                                space.ReadOnly(x),
                                std::span(energies).first(value_count), y,
                                std::span(roots), options, workspace),
                   ArrayError);
    }

    const auto allocations = budget.Stats().allocations;
    report = solve(apply, IdentityPreconditioner{}, SolverContinue{}, options);
    EXPECT_EQ(report.termination, SolverStatus::kConverged);
    EXPECT_GT(report.solve.restarts, 0);
    EXPECT_EQ(report.solve.work.verification_vectors, 2);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    for (std::size_t i = 0; i < energies.size(); ++i) {
      const double expected =
          3. - std::cos((i + 1) * std::numbers::pi / (kDimension + 1));
      EXPECT_NEAR(energies[i], expected, 1e-12);
      EXPECT_TRUE(roots[i].verified);
      EXPECT_LE(roots[i].residual, 1e-12);
      for (std::size_t j = 0; j < energies.size(); ++j) {
        EXPECT_LE(std::abs(space.Dotc(space.Column(y, i), space.Column(y, j)) -
                           T(i == j)),
                  1e-12);
      }
    }
    if (context.Size() > 1) {
      EXPECT_GT(context.MaxCount(nonzero_remote), 0);
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::GAEigenRuntime(), &argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  const auto result = RUN_ALL_TESTS();
  autoqc::ExecutionContext context(runtime);
  const auto global = context.MaxCount(autoqc::as<std::size_t>(result));
  context.Close();
  runtime.Shutdown();
  return autoqc::as<int>(global);
} catch (const std::exception& error) {
  autoqc::msg::println<0>(stderr, "Distributed eigensolver test error: {}",
                          error.what());
  return 1;
}
