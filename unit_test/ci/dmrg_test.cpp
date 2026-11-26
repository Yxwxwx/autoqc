#include "ci/dmrg.hpp"

#include <array>
#include <chrono>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <ranges>
#include <string>

#include <gtest/gtest.h>

#include "ci/sigma.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

static std::array<std::string, 2> DMRGTestPaths(
    ExecutionContext& context, const std::filesystem::path& scratch) {
  const auto mps = scratch / "mps";
  const auto* local = std::getenv("AUTOQC_DMRG_TEST_OPERATOR_SCRATCH");
  auto parts = local ? std::filesystem::path(local) /
                           scratch.parent_path().filename() / scratch.filename()
                     : scratch;
  parts /= "operators-" + std::to_string(context.Rank());
  context.Validate([&] {
    if (context.Rank() == 0) {
      ArrayRequire(std::filesystem::create_directories(mps));
    }
    ArrayRequire(std::filesystem::create_directories(parts));
  });
  return {parts.string(), mps.string()};
}

template <block2::ElemOpTypes mode, class T>
static void CheckDMRGSolver(ExecutionContext& context,
                            const std::filesystem::path& scratch,
                            bool sparse = false) {
  using Solver = DMRGSolver<mode, T>;
  constexpr bool spatial =
      mode == block2::ElemOpTypes::SU2 || mode == block2::ElemOpTypes::SZ;
  constexpr auto sites = spatial ? 3UZ : 6UZ;
  std::array<std::size_t, sites> columns{};
  for (auto i = 0UZ; i < sites; ++i) {
    columns[i] = i;
  }
  std::array<T, sites * sites> h{};
  std::array<T, sites * sites * sites * sites> g{};
  NDArray<T, 2> one(h, {sites, sites});
  NDArray<T, 4> eri(g, {sites, sites, sites, sites});
  const auto orbital = [](auto p) { return spatial ? p : p / 2; };
  const auto same_spin = [](auto p, auto q) {
    return spatial || p % 2 == q % 2;
  };
  const auto charge = [&](auto p, auto q) {
    return same_spin(p, q) ? (p == q ? .13 * (orbital(p) + 1)
                                     : .027 * (orbital(p) + orbital(q) + 1))
                           : 0.;
  };
  const auto phase = [](std::size_t p) -> T {
    if constexpr (std::same_as<T, std::complex<double>>) {
      return std::polar(1., .37 * p);
    } else {
      return 1.;
    }
  };
  for (auto p = 0UZ; p < sites; ++p) {
    for (auto q = 0UZ; q < sites; ++q) {
      const auto pq = ArrayConjugate(phase(p)) * phase(q);
      one.At({p, q}) =
          pq * (p == q ? -.91 + .38 * orbital(p) : -.34 * charge(p, q));
      for (auto r = 0UZ; r < sites; ++r) {
        for (auto s = 0UZ; s < sites; ++s) {
          eri.At({p, q, r, s}) = pq * ArrayConjugate(phase(r)) * phase(s) *
                                 (charge(p, q) * charge(r, s));
        }
      }
    }
  }
  if (sparse) {
    FillInto(one, T{});
    FillInto(eri, T{});
    one.At({0, 0}) = T{-1};
  }
  const CIHamiltonianView<T> input{
      {{BasisDigest{1}, AoRepresentation::kSpherical, sites},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns},
      one.AsConst(),
      eri.AsConst(),
      2,
      .73,
      spatial ? CIOrbitalLayout::kInterleavedSpatial
              : CIOrbitalLayout::kSpinOrbital};
  const auto allocator = SystemAllocator();
  constexpr std::size_t budget = 96UZ * 1024 * 1024;
  CIDeterminantOperator<T> oracle(input, allocator, budget);
  const auto n = oracle.Space().Dimension();
  auto matrix = AllocateSolverBuffer<T>(allocator, n * n);
  auto vectors = AllocateSolverBuffer<T>(allocator, n * n);
  auto unit = AllocateSolverBuffer<T>(allocator, n * n);
  auto eigen = AllocateSolverBuffer<double>(allocator, n);
  NDArray<T, 2> in(unit.Span(), {n, n});
  NDArray<T, 2> sigma(matrix.Span(), {n, n});
  FillInto(in, T{});
  for (auto i = 0UZ; i < n; ++i) {
    in.At({i, i}) = T{1};
  }
  oracle.ApplyBlock(in.AsConst(), sigma);
  const NDArraySpace<T> space(n);
  const auto plan = SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
      space, 0, 0, 0, 0, EighWorkspace<T>(n));
  auto work = plan.Allocate(allocator);
  ASSERT_TRUE(work);
  SolverWorkspace workspace(plan, space, work.Value().Span());
  ASSERT_EQ(EighInto(sigma.AsConst(), NDArray<double, 1>(eigen.Span(), {n}),
                     space.Bind(vectors.Span(), n), workspace.Lapack()),
            0);
  const auto [parts, mps] = DMRGTestPaths(context, scratch);
  const DMRGOptions options{.stack_bytes = 64UZ * 1024 * 1024,
                            .bond_dimension = 32,
                            .energy_tolerance = 1e-9,
                            .davidson_tolerance = 1e-11,
                            .mps_directory = mps};
  Solver solver(parts, allocator, budget, options, &context);
  std::array<double, 1> result{};
  solver.SolveInto(input, result);
  EXPECT_NEAR(result[0], eigen.Data()[0], 1e-9);
  if constexpr (!spatial) {
    if (sparse) {
      return;
    }
    std::array<T, sites * sites> rho{}, ref_rho{};
    std::array<T, sites * sites * sites * sites> pair{}, ref_pair{};
    const auto root = context.Size() - 1;
    const bool owns = context.Rank() == root;
    const auto d = owns ? NDArray<T, 2>(rho, {sites, sites}) : NDArray<T, 2>{};
    const auto p = owns ? NDArray<T, 4>(pair, {sites, sites, sites, sites})
                        : NDArray<T, 4>{};
    solver.template RawRDMInto<1>(0, 0, d, root);
    solver.template RawRDMInto<2>(0, 0, p, root);
    if (owns) {
      const auto ground =
          space.Column(space.Bind(vectors.Span(), n).AsConst(), 0);
      oracle.RDM1Into(
          ground, ground,
          NDArray<T, 2>(ref_rho, {sites, sites}).TransposeView({1, 0}));
      oracle.RDM2Into(ground, ground,
                      NDArray<T, 4>(ref_pair, {sites, sites, sites, sites})
                          .TransposeView({3, 2, 0, 1}));
      double defect = 0.;
      for (auto i = 0UZ; i < rho.size(); ++i) {
        defect = std::max(defect, std::abs(ref_rho[i] - rho[i]));
      }
      for (auto i = 0UZ; i < pair.size(); ++i) {
        defect = std::max(defect, std::abs(ref_pair[i] - pair[i]));
      }
      EXPECT_LT(defect, 1e-5) << "mode " << static_cast<int>(mode);
    }
  }
}

template <class T>
static void CheckDMRGHighDensities(ExecutionContext& context,
                                   const std::filesystem::path& scratch) {
  constexpr auto n = 5UZ;
  constexpr std::array columns{0UZ, 1UZ, 2UZ, 3UZ, 4UZ};
  constexpr std::array orbital_energy{-1.2, -.7, -.23, .11, .8};
  std::array<T, n * n> one{};
  std::array<T, n * n * n * n> two{};
  for (auto i = 0UZ; i < n; ++i) {
    one[n * i + i] = orbital_energy[i];
  }
  const CIHamiltonianView<T> input{
      {{BasisDigest{1}, AoRepresentation::kSpinor, n},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns},
      {one, {n, n}},
      {two, {n, n, n, n}},
      4,
      0.,
      CIOrbitalLayout::kSpinOrbital};
  const auto allocator = SystemAllocator();
  const auto [parts, mps] = DMRGTestPaths(context, scratch);
  DMRGSolver<block2::ElemOpTypes::SGF, T> solver(
      parts, allocator, 96UZ * 1024 * 1024,
      {.stack_bytes = 64UZ * 1024 * 1024,
       .bond_dimension = 32,
       .energy_tolerance = 1e-9,
       .davidson_tolerance = 1e-11,
       .seed = 0,
       .mps_directory = mps},
      &context);
  std::array<double, 2> energy{};
  solver.SolveInto(input, energy);
  EXPECT_NEAR(energy[0], -2.02, 1e-10);
  EXPECT_NEAR(energy[1], -1.33, 1e-10);
  const int root = context.Size() - 1;
  const bool owns = context.Rank() == root;
  const std::array shape3{n, n, n, n, n, n};
  const std::array shape4{n, n, n, n, n, n, n, n};
  auto three =
      AllocateSolverBuffer<T>(allocator, owns ? ArrayProduct(shape3) : 0);
  auto four =
      AllocateSolverBuffer<T>(allocator, owns ? ArrayProduct(shape4) : 0);
  auto back =
      AllocateSolverBuffer<T>(allocator, owns ? ArrayProduct(shape4) : 0);
  const auto d3 = owns ? NDArray<T, 6>(three.Span(), shape3) : NDArray<T, 6>{};
  const auto d4 = owns ? NDArray<T, 8>(four.Span(), shape4) : NDArray<T, 8>{};
  const auto reverse =
      owns ? NDArray<T, 8>(back.Span(), shape4) : NDArray<T, 8>{};
  solver.template RawRDMInto<3>(0, 0, d3, root);
  solver.template RawRDMInto<4>(0, 0, d4, root);
  if (owns) {
    EXPECT_NEAR(std::abs(d3.At({0, 1, 2, 2, 1, 0}) - T{1}), 0., 1e-8);
    EXPECT_NEAR(std::abs(d4.At({0, 1, 2, 3, 3, 2, 1, 0}) - T{1}), 0., 1e-8);
  }
  solver.template RawRDMInto<3>(0, 1, d3, root);
  solver.template RawRDMInto<4>(0, 1, d4, root);
  solver.template RawRDMInto<4>(1, 0, reverse, root);
  if (!owns) {
    return;
  }
  EXPECT_NEAR(std::abs(d4.At({0, 1, 2, 3, 4, 2, 1, 0})), 1., 1e-8);
  const auto adjoint =
      reverse.TransposeView({7, 6, 5, 4, 3, 2, 1, 0}).Conjugate();
  double adjoint_error = 0., contraction_error = 0.;
  for (auto i = 0UZ; i < d4.Size(); ++i) {
    adjoint_error = std::max(
        adjoint_error,
        std::abs(four.Span()[i] - adjoint.Read(adjoint.LinearOffset(i))));
  }
  for (auto i = 0UZ; i < d3.Size(); ++i) {
    std::array<std::size_t, 6> x{};
    auto index = i;
    for (auto& digit : x | std::views::reverse) {
      digit = index % n;
      index /= n;
    }
    T contraction{};
    for (auto p = 0UZ; p < n; ++p) {
      contraction += d4.At({x[0], x[1], x[2], p, p, x[3], x[4], x[5]});
    }
    contraction_error =
        std::max(contraction_error, std::abs(contraction - three.Span()[i]));
  }
  EXPECT_LT(adjoint_error, 1e-8);
  EXPECT_LT(contraction_error, 1e-8);
}

TEST(DMRGSolver, NativeHamiltonianModes) {
  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_DMRG_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 256UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  auto tag = std::uint64_t(
      std::chrono::steady_clock::now().time_since_epoch().count());
  context.Broadcast(std::span(&tag, 1), 0);
  const auto* directory = std::getenv("AUTOQC_DMRG_TEST_SCRATCH");
  const auto base =
      std::filesystem::path(directory ? directory : AUTOQC_TEST_TMP_DIR) /
      ("dmrg-" + std::to_string(tag));
  context.Validate([&] {
    if (context.Rank() == 0) {
      ArrayRequire(std::filesystem::create_directories(base));
    }
  });
  const auto missing = (base / "missing").string();
  EXPECT_THROW(
      (DMRGSolver<>(
          base.string(), SystemAllocator(), 96UZ * 1024 * 1024,
          {.stack_bytes = 64UZ * 1024 * 1024, .mps_directory = missing},
          &context)),
      ArrayError);
  const auto check =
      [&]<block2::ElemOpTypes mode, class T = double>(bool sparse = false) {
        const auto scratch =
            base / (std::to_string(static_cast<int>(mode)) + "-" +
                    std::to_string(sizeof(T)) + (sparse ? "-sparse" : ""));
        CheckDMRGSolver<mode, T>(context, scratch, sparse);
      };
  EXPECT_NO_THROW(check.template operator()<block2::ElemOpTypes::SU2>());
  EXPECT_NO_THROW(check.template operator()<block2::ElemOpTypes::SZ>());
  EXPECT_NO_THROW(check.template operator()<block2::ElemOpTypes::SGF>());
  EXPECT_NO_THROW((check.template operator()<block2::ElemOpTypes::SGF,
                                             std::complex<double>>()));
  EXPECT_NO_THROW(check.template operator()<block2::ElemOpTypes::SU2>(true));
  const auto real_density = base / "high-density-real";
  const auto complex_density = base / "high-density-complex";
  EXPECT_NO_THROW(CheckDMRGHighDensities<double>(context, real_density));
  EXPECT_NO_THROW(
      CheckDMRGHighDensities<std::complex<double>>(context, complex_density));
  context.Validate([&] {
    if (context.Rank() == 0) {
      std::filesystem::remove_all(base);
    }
  });
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc
