#include "ci/dmrg.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ranges>
#include <span>
#include <string>

#include <gtest/gtest.h>

#include "ci/sigma.hpp"
#include "mcscf/root_overlap.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

template <class Solver>
static void RestoreDMRGTestArchive(Solver& solver, ExecutionContext& context,
                                   const std::filesystem::path& scratch) {
  const auto path = scratch / "accepted.native";
  std::array<char, 1024> buffer{};
  std::ofstream output;
  context.Validate([&] {
    if (context.Rank() == 0) {
      output.open(path, std::ios::binary | std::ios::noreplace);
      ArrayRequire(bool(output));
    }
  });
  solver.SaveAcceptedMPS(output, buffer);
  context.Validate([&] {
    if (context.Rank() == 0) {
      output.close();
      ArrayRequire(bool(output));
    }
  });
  const auto saved = solver.SweepReport();
  std::array diagnostics{saved.discarded_weight,
                         saved.energy_change.value_or(-1.)};
  context.Broadcast(std::span(diagnostics), 0);
  solver.ClearSectors();
  std::ifstream archive(path, std::ios::binary);
  solver.RestoreAcceptedMPS(archive, buffer);
  const auto restored = solver.SweepReport();
  EXPECT_EQ(restored.sweeps, saved.sweeps);
  EXPECT_EQ(restored.discarded_weight, diagnostics[0]);
  EXPECT_EQ(restored.energy_change.value_or(-1.), diagnostics[1]);
  EXPECT_EQ(restored.davidson_threshold, saved.davidson_threshold);
  EXPECT_EQ(restored.bond_dimension, saved.bond_dimension);
}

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
  if constexpr (spatial) {
    if (sparse) {
      return;
    }
    constexpr auto modes = 2 * sites;
    std::array<T, modes * modes> raw_one{};
    std::array<T, modes * modes * modes * modes> raw_two{};
    std::array<T, sites * sites> rho{};
    std::array<T, sites * sites * sites * sites> pair{};
    const auto root = context.Size() - 1;
    const auto owns = context.Rank() == root;
    const auto d = owns ? NDArray<T, 2>(rho, {sites, sites}) : NDArray<T, 2>{};
    const auto g = owns ? NDArray<T, 4>(pair, {sites, sites, sites, sites})
                        : NDArray<T, 4>{};
    solver.SpinFreeRDMInto(0, 0, d, g, root);
    if (owns) {
      const auto ground =
          space.Column(space.Bind(vectors.Span(), n).AsConst(), 0);
      const NDArray<T, 2> dref(raw_one, {modes, modes});
      const NDArray<T, 4> gref(raw_two, {modes, modes, modes, modes});
      oracle.RDM1Into(ground, ground, dref);
      oracle.RDM2Into(ground, ground, gref);
      double error = 0.;
      for (auto p = 0UZ; p < sites; ++p) {
        for (auto q = 0UZ; q < sites; ++q) {
          error =
              std::max(error, std::abs(d.At({p, q}) - dref.At({2 * p, 2 * q}) -
                                       dref.At({2 * p + 1, 2 * q + 1})));
          for (auto r = 0UZ; r < sites; ++r) {
            for (auto s = 0UZ; s < sites; ++s) {
              T expected{};
              for (auto a = 0UZ; a < 2; ++a) {
                for (auto b = 0UZ; b < 2; ++b) {
                  expected +=
                      gref.At({2 * p + a, 2 * q + b, 2 * r + a, 2 * s + b});
                }
              }
              error = std::max(error, std::abs(g.At({p, q, r, s}) - expected));
            }
          }
        }
      }
      EXPECT_LT(error, 1e-6) << "mode " << static_cast<int>(mode);
    }
  } else {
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

static void CheckDMRGWeightedSector(ExecutionContext& context,
                                    const std::filesystem::path& scratch) {
  constexpr auto n = 3UZ;
  constexpr std::array columns{0UZ, 1UZ, 2UZ};
  constexpr std::array<std::uint16_t, n> labels{0, 4, 4};
  constexpr std::array weights{3., 1.};
  std::array<double, n * n> h{-1.2, 0., 0., 0., .25, 0., 0., 0., .7};
  std::array<double, n * n * n * n> eri{};
  const CIHamiltonianView<double> input{
      {{BasisDigest{1}, AoRepresentation::kSpherical, n},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns},
      {h, {n, n}},
      {eri, {n, n, n, n}},
      2,
      .13,
      CIOrbitalLayout::kInterleavedSpatial};
  const auto [parts, mps] = DMRGTestPaths(context, scratch);
  DMRGSolver solver(parts, SystemAllocator(), 96UZ * 1024 * 1024,
                    {.stack_bytes = 64UZ * 1024 * 1024,
                     .bond_dimension = 8,
                     .energy_tolerance = 1e-10,
                     .davidson_tolerance = 1e-12,
                     .two_site_only = true,
                     .mps_directory = mps},
                    &context);
  std::array<double, 2> energy{};
  EXPECT_THROW(solver.SolveInto(input, energy, {labels, 8, weights}),
               ArrayError);
  h[1] = h[3] = .1;
  EXPECT_THROW(solver.SolveInto(input, energy, {labels, 4, weights}),
               ArrayError);
  h[1] = h[3] = 0.;
  solver.SolveInto(input, energy, {labels, 4, weights});
  const auto accepted = solver.CaptureAcceptedMPSVersion();
  EXPECT_TRUE(solver.MatchesAcceptedMPSVersion(context, accepted));
  EXPECT_NEAR(energy[0], -.82, 1e-10);
  EXPECT_NEAR(energy[1], -.37, 1e-10);
  const auto report = solver.SweepReport();
  EXPECT_GT(report.sweeps, 1UZ);
  ASSERT_TRUE(report.energy_change);
  EXPECT_LT(*report.energy_change, 1e-10);
  EXPECT_LT(report.discarded_weight, 1e-10);
  std::array<double, n * n> rho{};
  std::array<double, n * n * n * n> gamma{};
  const auto owns = context.Rank() == 0;
  const auto d = owns ? NDArray<double, 2>(rho, {n, n}) : NDArray<double, 2>{};
  const auto g =
      owns ? NDArray<double, 4>(gamma, {n, n, n, n}) : NDArray<double, 4>{};
  for (auto root = 0UZ; root < 2; ++root) {
    solver.SpinFreeRDMInto(root, root, d, g);
    if (owns) {
      EXPECT_NEAR(d.At({0, 0}), 1., 1e-9);
      EXPECT_NEAR(d.At({root + 1, root + 1}), 1., 1e-9);
      EXPECT_NEAR(d.At({2 - root, 2 - root}), 0., 1e-9);
      EXPECT_NEAR(g.At({0, root + 1, 0, root + 1}), 1., 1e-9);
    }
  }
  auto updated = input;
  ++updated.identity.hamiltonian.revision;
  ++updated.identity.orbitals.revision;
  h[5] = h[7] = .2;
  const auto split = std::hypot(.225, .2);
  const auto occupation = .5 * (1 + .225 / split);
  EXPECT_THROW(solver.SolveInto(updated, energy, {labels, 0, weights},
                                DMRGSolveMode::kTrial),
               ArrayError);
  solver.SolveInto(updated, energy, {labels, 4, weights},
                   DMRGSolveMode::kModel);
  EXPECT_NEAR(solver.TrialSiteOverlap(0, 0), std::sqrt(occupation), 1e-9);
  EXPECT_NEAR(solver.TrialSiteOverlap(0, 1), std::sqrt(1. - occupation), 1e-9);
  solver.AcceptTrial();
  EXPECT_TRUE(solver.MatchesAcceptedMPSVersion(context, accepted));
  solver.SpinFreeRDMInto(0, 0, d, g);
  if (owns) {
    EXPECT_NEAR(d.At({1, 1}), 1., 1e-9);
  }
  solver.ClearModel();
  const auto solve_trial = [&] {
    solver.SolveInto(updated, energy, {labels, 4, weights},
                     DMRGSolveMode::kTrial);
    EXPECT_NEAR(energy[0], -1.2 + .13 + .475 - split, 1e-10);
    EXPECT_NEAR(energy[1], -1.2 + .13 + .475 + split, 1e-10);
    solver.SpinFreeRDMInto(0, 0, d, g);
    if (owns) {
      EXPECT_NEAR(d.At({1, 1}), occupation, 1e-9);
    }
  };
  solve_trial();
  EXPECT_FALSE(solver.MatchesAcceptedMPSVersion(context, accepted));
  solver.RejectTrial();
  EXPECT_TRUE(solver.MatchesAcceptedMPSVersion(context, accepted));
  solver.SpinFreeRDMInto(0, 0, d, g);
  if (owns) {
    EXPECT_NEAR(d.At({1, 1}), 1., 1e-9);
  }
  solve_trial();
  solver.AcceptTrial();
  EXPECT_FALSE(solver.MatchesAcceptedMPSVersion(context, accepted));
  const auto committed = solver.CaptureAcceptedMPSVersion();
  EXPECT_TRUE(solver.MatchesAcceptedMPSVersion(context, committed));
  solver.SpinFreeRDMInto(0, 0, d, g);
  if (owns) {
    EXPECT_NEAR(d.At({1, 1}), occupation, 1e-9);
  }
  RestoreDMRGTestArchive(solver, context, scratch);
  EXPECT_FALSE(solver.MatchesAcceptedMPSVersion(context, committed));
  EXPECT_THROW(
      solver.SolveInto(updated, energy, {labels, 4, std::array{1., 1.}},
                       DMRGSolveMode::kTrial),
      ArrayError);
  solve_trial();
  for (auto i = 0UZ; i < energy.size(); ++i) {
    EXPECT_NEAR(solver.TrialSiteOverlap(i, i), 1., 1e-9);
  }
  solver.AcceptTrial();

  solver.ClearSectors();
  solver.PrepareSectors(2, context);
  h[5] = h[7] = 0.;
  std::array<double, 1> ground{};
  solver.SolveInto(input, ground, {labels, 0});
  solver.SelectSector(1);
  solver.SolveInto(input, energy, {labels, 4, weights});
  constexpr DMRGStateRoot bra{0, 0}, ket{1, 1};
  solver.SpinFreeRDMInto(bra, ket, d, g);
  const auto forward = rho;
  solver.SpinFreeRDMInto(ket, bra, d, g);
  if (owns) {
    EXPECT_NEAR(std::abs(d.At({0, 2})), std::sqrt(2.), 1e-9);
    for (auto p = 0UZ; p < n; ++p) {
      for (auto q = 0UZ; q < n; ++q) {
        EXPECT_NEAR(d.At({p, q}), forward[q * n + p], 1e-9);
        auto partial_trace = 0.;
        for (auto r = 0UZ; r < n; ++r) {
          partial_trace += g.At({p, r, q, r});
        }
        EXPECT_NEAR(partial_trace, d.At({p, q}), 1e-9);
      }
    }
  }
  h[5] = h[7] = .2;
  solver.SolveInto(updated, energy, {labels, 4, weights},
                   DMRGSolveMode::kTrial);
  solver.SpinFreeRDMInto(bra, ket, d, g);
  for (auto i = 0UZ; i < rho.size(); ++i) {
    EXPECT_NEAR(rho[i], forward[i], 1e-9);
  }
  solver.AcceptTrial();
  const auto saved_one = rho;
  const auto saved_two = gamma;
  EXPECT_THROW(solver.SpinFreeRDMInto(bra, ket, d, g), ArrayError);
  EXPECT_EQ(rho, saved_one);
  EXPECT_EQ(gamma, saved_two);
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

static void CheckDMRGSpinorCharge(ExecutionContext& context,
                                  const std::filesystem::path& scratch) {
  using T = std::complex<double>;
  constexpr std::size_t sites = 4;
  constexpr std::array columns{0UZ, 1UZ, 2UZ, 3UZ};
  constexpr std::array<std::uint16_t, sites> charges{0, 0, 1, 1};
  constexpr std::array diagonal{-1., -.8, .2, .4};
  std::array<T, sites * sites> h{}, density{};
  std::array<T, sites * sites * sites * sites> v{};
  const NDArray<T, 2> one(h, {sites, sites}), rdm(density, {sites, sites});
  const NDArray<const T, 4> two(v, {sites, sites, sites, sites});
  for (auto p = 0UZ; p < sites; ++p) {
    one.At({p, p}) = diagonal[p];
  }
  one.At({0, 1}) = T(.05, .07);
  one.At({2, 3}) = T(.04, -.03);
  one.At({1, 0}) = std::conj(one.At({0, 1}));
  one.At({3, 2}) = std::conj(one.At({2, 3}));
  const CIHamiltonianView<T> input{
      {{BasisDigest{1}, AoRepresentation::kSpinor, sites},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns},
      one.AsConst(),
      two,
      2,
      .25,
      CIOrbitalLayout::kSpinOrbital};
  const auto paths = DMRGTestPaths(context, scratch);
  DMRGSolver<block2::ElemOpTypes::SGF, T> solver(
      paths[0], SystemAllocator(), context.MemoryLimit(),
      {.stack_bytes = 32UZ * 1024 * 1024,
       .bond_dimension = 8,
       .sweeps = 4,
       .davidson_tolerance = 1e-12,
       .two_site_only = true,
       .mps_directory = paths[1]},
      &context);
  std::array<double, 1> energy{};
  const DMRGSector target{charges, 1};
  one.At({0, 2}) = one.At({2, 0}) = .01;
  EXPECT_THROW(solver.SolveInto(input, energy, target), ArrayError);
  one.At({0, 2}) = one.At({2, 0}) = 3e-14;
  solver.SolveInto(input, energy, target);
  const double stationary = energy[0];
  EXPECT_NEAR(energy[0],
              .25 - .9 - std::hypot(.1, std::abs(one.At({0, 1}))) + .3 -
                  std::hypot(.1, std::abs(one.At({2, 3}))),
              1e-10);
  solver.RawRDMInto<1>(0, 0, context.Rank() == 0 ? rdm : NDArray<T, 2>{});
  if (context.Rank() == 0) {
    EXPECT_NEAR(std::real(rdm.At({0, 0}) + rdm.At({1, 1})), 1., 1e-10);
    EXPECT_NEAR(std::real(rdm.At({2, 2}) + rdm.At({3, 3})), 1., 1e-10);
  }
  const auto before = density;
  RestoreDMRGTestArchive(solver, context, scratch);
  auto model_target = target;
  model_target.final_davidson_threshold = 1e-16;
  model_target.model_sweep_energy_tolerance = 1e-12;
  EXPECT_THROW(
      solver.SolveInto(input, energy, model_target, DMRGSolveMode::kTrial),
      ArrayError);
  solver.SolveInto(input, energy, model_target, DMRGSolveMode::kModel);
  EXPECT_EQ(solver.SweepReport().sweeps, 2UZ);
  EXPECT_NEAR(energy[0], stationary, 1e-10);
  solver.RejectTrial();
  const auto phase_shift = std::polar(1., .4);
  one.At({0, 1}) *= phase_shift;
  one.At({1, 0}) = std::conj(one.At({0, 1}));
  solver.SolveInto(input, energy, target, DMRGSolveMode::kTrial);
  EXPECT_NEAR(energy[0], stationary, 1e-10);
  std::array<T, sites * sites> mo_overlap{};
  const NDArray<T, 2> overlap(mo_overlap, {sites, sites});
  for (auto p = 0UZ; p < sites; ++p) {
    overlap.At({p, p}) = 1.;
  }
  const auto phase = std::polar(1., .6);
  overlap.At({0, 0}) = phase;
  std::array<double, 1> values{-1.};
  const NDArray<double, 2> scores(values, {1, 1});
  BudgetAllocator too_small(SystemAllocator(), 0);
  BudgetAllocator budget(SystemAllocator(), context.MemoryLimit());
  std::array<T, sites * sites> compact_one{};
  std::array<T, sites * sites * sites * sites> compact_two{}, native_two{};
  const NDArray<T, 2> d(compact_one, {sites, sites});
  const NDArray<T, 4> g(compact_two, {sites, sites, sites, sites});
  auto consumed = 0;
  const auto consume = [&](std::span<const T> trial) {
    ++consumed;
    CIDeterminantOperator<T> op(input, budget.GetAllocator(),
                                budget.AvailableBytes());
    const NDArray<const T, 1> row(trial, {trial.size()});
    op.RDM1Into(row, row, d);
    op.RDM2Into(row, row, g);
  };
  EXPECT_FALSE(MCSCFTryMPSOverlapsInto(solver, sites, 2, 0, overlap.AsConst(),
                                       scores, too_small, context, consume));
  EXPECT_EQ(consumed, 0);
  EXPECT_EQ(values.front(), -1.);
  EXPECT_TRUE(MCSCFTryMPSOverlapsInto(solver, sites, 2, 0, overlap.AsConst(),
                                      scores, budget, context, consume));
  EXPECT_EQ(consumed, context.Rank() == 0 ? 1 : 0);
  const auto population =
      .5 * (1. + .1 / std::hypot(.1, std::abs(one.At({0, 1}))));
  const auto minor = (1. - population) * std::conj(phase_shift);
  EXPECT_NEAR(solver.TrialSiteOverlap(0, 0), std::abs(population + minor),
              1e-9);
  EXPECT_NEAR(values.front(), std::norm(population * phase + minor), 1e-9);
  EXPECT_EQ(budget.ReservedBytes(), 0UZ);
  solver.RawRDMInto<1>(0, 0, context.Rank() == 0 ? rdm : NDArray<T, 2>{});
  const NDArray<T, 4> native(native_two, {sites, sites, sites, sites});
  solver.RawRDMInto<2>(0, 0,
                       context.Rank() == 0 ? native.TransposeView({2, 3, 1, 0})
                                           : NDArray<T, 4>{});
  if (context.Rank() == 0) {
    EXPECT_GT(std::abs(before[1] - density[1]), 1e-3);
    for (auto i = 0UZ; i < density.size(); ++i) {
      EXPECT_LT(std::abs(density[i] - d.At({i % sites, i / sites})), 1e-10);
    }
    for (auto i = 0UZ; i < native_two.size(); ++i) {
      EXPECT_LT(std::abs(native_two[i] - compact_two[i]), 1e-10);
    }
  }
  solver.AcceptTrial();

  solver.ClearSectors();
  solver.PrepareSectors(2, context);
  one.At({0, 2}) = one.At({2, 0}) = 0.;
  solver.SolveInto(input, energy, {charges, 0});
  solver.SelectSector(1);
  solver.SolveInto(input, energy, target);
  constexpr DMRGStateRoot left{0, 0}, right{1, 0};
  const auto root = context.Size() - 1;
  const bool owns = context.Rank() == root;
  const auto d1 = owns ? rdm : NDArray<T, 2>{};
  const auto d2 = owns ? native : NDArray<T, 4>{};
  solver.RawRDMInto<1>(left, right, d1, root);
  solver.RawRDMInto<2>(left, right, d2, root);
  const auto forward_one = density;
  const auto forward_two = native_two;
  solver.RawRDMInto<1>(right, left, d1, root);
  solver.RawRDMInto<2>(right, left, d2, root);
  if (owns) {
    CIDeterminantOperator op(input, budget.GetAllocator(),
                             budget.AvailableBytes());
    const auto& det = op.Space();
    const auto index = [&](auto p, auto q) {
      using Word = CIDeterminantSpace::Word;
      return det.Rank(std::array{(Word{1} << p) | (Word{1} << q)});
    };
    const auto lower = [&](std::size_t p) {
      const auto off_diagonal = one.At({p, p + 1});
      const auto half_difference = .5 * (diagonal[p + 1] - diagonal[p]);
      const auto second =
          half_difference - std::hypot(half_difference, std::abs(off_diagonal));
      const auto norm = std::hypot(std::abs(off_diagonal), second);
      return std::array{off_diagonal / norm, T{second / norm}};
    };
    const auto alpha = lower(0), beta = lower(2);
    std::array<T, 6> exact_left{}, exact_right{};
    exact_left[index(0, 1)] = 1.;
    for (auto p = 0UZ; p < 2; ++p) {
      for (auto q = 0UZ; q < 2; ++q) {
        exact_right[index(p, q + 2)] = alpha[p] * beta[q];
      }
    }
    const NDArray<const T, 1> bra(exact_left, {6}), ket(exact_right, {6});
    op.RDM1Into(bra, ket, d);
    op.RDM2Into(bra, ket, g);
    const auto ref_one = d.TransposeView({1, 0});
    const auto ref_two = g.TransposeView({2, 3, 1, 0});
    const auto check = [&]<std::size_t rank>(
                           std::span<const T> forward, auto reference,
                           NDArray<const T, rank> adjoint, T gauge) {
      auto error = 0.;
      for (auto i = 0UZ; i < forward.size(); ++i) {
        error = std::max(
            {error,
             std::abs(forward[i] -
                      gauge * reference.Read(reference.LinearOffset(i))),
             std::abs(forward[i] - adjoint.Read(adjoint.LinearOffset(i)))});
      }
      return error;
    };
    T phase_reference{};
    for (auto i = 0UZ; i < forward_one.size(); ++i) {
      phase_reference +=
          forward_one[i] * std::conj(ref_one.Read(ref_one.LinearOffset(i)));
    }
    EXPECT_GT(std::abs(phase_reference), .5);
    const auto gauge = std::polar(1., std::arg(phase_reference));
    const auto error = std::max(
        check(forward_one, ref_one,
              d1.TransposeView({1, 0}).Conjugate().AsConst(), gauge),
        check(forward_two, ref_two,
              d2.TransposeView({3, 2, 1, 0}).Conjugate().AsConst(), gauge));
    msg::println("Complex cross-sector SGF transition max error {:.3e}", error);
    EXPECT_LT(error, 1e-9);
  }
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
  EXPECT_NO_THROW(CheckDMRGWeightedSector(context, base / "weighted-sector"));
  EXPECT_NO_THROW(CheckDMRGSpinorCharge(context, base / "spinor-charge"));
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
