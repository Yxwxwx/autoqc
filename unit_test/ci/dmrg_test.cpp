#include "ci/dmrg.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "ci/dmrg_big_site.hpp"
#include "ci/dmrg_occupation.hpp"
#include "ci/dmrg_rdm.hpp"
#include "ci/sigma.hpp"
#include "icmr/l0_oracle.hpp"
#include "mcscf/root_overlap.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

#ifdef _USE_BIG_SITE
TEST(DMRGOccupation, TwoDefectEndpointContainsBothSpinMultiplets) {
  PmrResource resource(SystemAllocator());
  constexpr auto orbitals = 4UZ;
  using SU2Site = DMRGResponseBigSite<block2::SU2, double>;
  SU2Site::Basis spatial(orbitals + 1, block2::SiteBasis<block2::SU2>::get(0));
  using SZSite = DMRGResponseBigSite<block2::SZ, double>;
  SZSite::Basis magnetic(orbitals + 1, block2::SiteBasis<block2::SZ>::get(0));
  using SGFSite = DMRGResponseBigSite<block2::SGF, std::complex<double>>;
  SGFSite::Basis spinor(orbitals + 1, block2::SiteBasis<block2::SGF>::get(0));
  for (bool core : {false, true}) {
    const SU2Site scalar_site(spatial, orbitals, core, resource, 2);
    const auto& s = *scalar_site.BasisStates()[core ? 0 : 1];
    const int scalar_charge = core ? 6 : 2;
    const int singlet = s.find_state(block2::SU2(scalar_charge, 0, 0));
    const int triplet = s.find_state(block2::SU2(scalar_charge, 2, 0));
    ASSERT_GE(singlet, 0);
    ASSERT_GE(triplet, 0);
    EXPECT_EQ(s.n_states[singlet], 10);
    EXPECT_EQ(s.n_states[triplet], 6);
    EXPECT_EQ(s.n_states_total, 21);
    const SGFSite spinor_site(spinor, orbitals, core, resource, 2);
    const auto& g = *spinor_site.BasisStates()[core ? 0 : 1];
    EXPECT_EQ(g.n_states_total, 11);
    const SZSite sz_site(magnetic, orbitals, core, resource, 2);
    const auto& z = *sz_site.BasisStates()[core ? 0 : 1];
    const auto rows =
        DMRGSU2EndpointAudit(spatial, magnetic, scalar_site, sz_site, core,
                             block2::CG<block2::SU2>{}, resource);
    EXPECT_EQ(rows.size(), 37);
    auto begin = 0UZ;
    auto mixed = 0UZ;
    for (int k = 0; k < z.n; ++k) {
      const auto end = begin + z.n_states[k];
      for (auto i = begin; i < end; ++i) {
        if (rows[i].size == 2) {
          ++mixed;
          EXPECT_EQ(z.quanta[k], block2::SZ(scalar_charge, 0, 0));
          const auto a = rows[i].components[0], b = rows[i].components[1];
          EXPECT_NE(a.sector, b.sector);
          EXPECT_NEAR(std::abs(a.coefficient), std::sqrt(.5), 1e-14);
          EXPECT_NEAR(std::abs(b.coefficient), std::sqrt(.5), 1e-14);
        }
        for (auto j = begin; j < end; ++j) {
          double dot = 0.;
          for (const auto& a : rows[i].Terms()) {
            for (const auto& b : rows[j].Terms()) {
              if (a.sector == b.sector && a.slot == b.slot) {
                dot += a.coefficient * b.coefficient;
              }
            }
          }
          EXPECT_NEAR(dot, i == j ? 1. : 0., 1e-14);
        }
      }
      begin = end;
    }
    EXPECT_EQ(mixed, 12);
  }
}
#endif

TEST(DMRGOccupation, OrdinaryNativeSectorsMatchExplicitStateCounts) {
  const auto check = []<class S>(std::size_t ni, std::size_t na, std::size_t ne,
                                 int active_electrons, int spin, int irrep) {
    constexpr bool scalar = std::same_as<S, block2::SU2>;
    constexpr std::size_t capacity = scalar ? 2 : 1;
    const auto n = ni + na + ne;
    const auto electrons = capacity * ni + as<std::size_t>(active_electrons);
    const DMRGOccupation occupation{
        ni, na, ne, as<std::size_t>(active_electrons), capacity};
    const S vacuum(0, 0, 0);
    const S target(as<int>(electrons), spin, irrep);
    PmrResource resource(SystemAllocator());
    typename DMRGOccupationMPSInfo<S>::Basis basis;
    for (auto i = 0UZ; i < n; ++i) {
      basis.push_back(block2::SiteBasis<S>::get(i % 2));
    }

    std::array<std::array<int, 3>, 3> expected{};
    const auto core_mask = (1u << (capacity * ni)) - 1;
    const auto external_start = capacity * (ni + na);
    for (unsigned mask = 0; mask < (1u << (n * capacity)); ++mask) {
      if (as<std::size_t>(std::popcount(mask)) != electrons) {
        continue;
      }
      const auto holes = capacity * ni - std::popcount(mask & core_mask);
      const auto particles =
          as<std::size_t>(std::popcount(mask >> external_start));
      if (holes > 2 || particles > 2) {
        continue;
      }
      int character = 0;
      for (auto i = 1UZ; i < n; i += 2) {
        character ^=
            std::popcount((mask >> (capacity * i)) & ((1u << capacity) - 1)) %
            2;
      }
      if (character != irrep) {
        continue;
      }
      if constexpr (scalar) {
        const int twos = std::popcount(mask & 0x55555555u) -
                         std::popcount(mask & 0xaaaaaaaau);
        // Count multiplets at S by subtracting the M_S=S+1 sector.
        expected[holes][particles] += (twos == spin) - (twos == spin + 2);
      } else {
        ++expected[holes][particles];
      }
    }
    const auto dimension = [&](auto& info) {
      // Before truncation native dimensions hold path multiplicities.
      info.set_bond_dimension_full_fci(vacuum, vacuum);
      return block2::StateInfo<S>::tensor_product(*info.left_dims_fci[ni],
                                                  *info.right_dims_fci[ni],
                                                  block2::StateInfo<S>(target))
          .n_states_total;
    };
    int total = 0;
    for (auto h = 0UZ; h <= 2; ++h) {
      for (auto p = 0UZ; p <= 2; ++p) {
        const DMRGChargeDefects defects{h, p};
        DMRGOccupationMPSInfo<S> info(occupation, defects, vacuum, target,
                                      basis, ni, ne, resource);
        EXPECT_EQ(dimension(info), expected[h][p]) << h << ',' << p;
        if (expected[h][p]) {
          EXPECT_TRUE(occupation.Allows(defects));
        }
        total += expected[h][p];
      }
    }
    using Multi = block2::MultiMPSInfo<S>;
    DMRGOccupationMPSInfo<S, Multi> info(occupation, std::nullopt, vacuum,
                                         std::vector{target}, basis, ni, ne,
                                         resource);
    EXPECT_EQ(dimension(info), total);
    info.set_bond_dimension_fci();
    info.set_bond_dimension(40);
    EXPECT_EQ(dimension(info), total);
  };
  check.template operator()<block2::SU2>(2, 2, 2, 2, 0, 0);
  check.template operator()<block2::SU2>(2, 2, 1, 2, 2, 1);
  check.template operator()<block2::SGF>(3, 4, 3, 2, 0, 1);
  check.template operator()<block2::SGF>(0, 2, 1, 0, 0, 0);
  check.template operator()<block2::SGF>(1, 2, 0, 2, 0, 0);
  constexpr DMRGOccupation full{2, 4, 2, 2, 1};
  static_assert(full.Contains({2, 2}, DMRGOccupationProjection::kExternal));
  static_assert(full.Contains({}, DMRGOccupationProjection::kCAS));
  static_assert(!full.Contains({}, DMRGOccupationProjection::kExternal));
}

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
      EXPECT_LT(error, 1e-6) << "mode " << as<int>(mode);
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
      EXPECT_LT(defect, 1e-5) << "mode " << as<int>(mode);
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
  std::array<double, n * n> canonical{};
  DMRGCanonicalRDMInto(
      solver, bra, ket, 1, ICRDMStorageLayout::kFullPacked,
      owns ? std::span<double>(canonical) : std::span<double>{});
  solver.SpinFreeRDMInto(ket, bra, d, g);
  if (owns) {
    EXPECT_NEAR(std::abs(d.At({0, 2})), std::sqrt(2.), 1e-9);
    for (auto p = 0UZ; p < n; ++p) {
      for (auto q = 0UZ; q < n; ++q) {
        EXPECT_NEAR(canonical[p * n + q], forward[q * n + p], 1e-9);
        if (labels[p] == labels[q]) {
          EXPECT_LT(std::abs(canonical[p * n + q]), 1e-12);
        }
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
  std::array<T, sites * sites> canonical{};
  DMRGCanonicalRDMInto(solver, left, right, 1, ICRDMStorageLayout::kFullPacked,
                       owns ? std::span<T>(canonical) : std::span<T>{}, root);
  if (owns) {
    double allowed = 0.;
    for (std::size_t p = 0; p < sites; ++p) {
      for (std::size_t q = 0; q < sites; ++q) {
        const T value = canonical[p * sites + q];
        EXPECT_LT(std::abs(value - forward_one[p * sites + q]), 1e-10);
        if (charges[p] == charges[q]) {
          EXPECT_LT(std::abs(value), 1e-12);
        } else {
          allowed = std::max(allowed, std::abs(value));
        }
      }
    }
    EXPECT_GT(allowed, .1);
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

static void CheckCanonicalSU2(ExecutionContext& context,
                              const std::filesystem::path& scratch, int spin,
                              bool exhaustive) {
  constexpr auto n = 4UZ;
  constexpr std::array columns{0UZ, 1UZ, 2UZ, 3UZ};
  const auto sys =
      L0ScalarSystem::CreateRandom(0, n, 0, 2 + spin / 2, 2 - spin / 2);
  const CIHamiltonianView<double> input{
      {{BasisDigest{1}, AoRepresentation::kSpherical, n},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns},
      {sys.h1, {n, n}},
      {sys.g_chem, {n, n, n, n}},
      4,
      sys.e_nuc,
      CIOrbitalLayout::kInterleavedSpatial};
  const auto [parts, mps] = DMRGTestPaths(context, scratch);
  DMRGSolver<> solver(parts, SystemAllocator(), 120UZ << 20,
                      {.stack_bytes = 64UZ << 20,
                       .bond_dimension = 48,
                       .threads = 2,
                       .twice_spin = spin,
                       .energy_tolerance = 1e-14,
                       .davidson_tolerance = 1e-20,
                       .mps_directory = mps},
                      &context);
  std::array<double, 2> energies{};
  solver.PrepareSectors(2, context);
  solver.SolveInto(input, energies, {.root_weights = std::array{.7, .3}});
  std::array<std::size_t, 2> roots{};
  for (auto i = 0UZ; i < 2; ++i) {
    const auto match = std::ranges::min_element(
        sys.cas_energies, {},
        [&](double e) { return std::abs(e - energies[i]); });
    roots[i] = as<std::size_t>(match - sys.cas_energies.begin());
    ASSERT_NEAR(*match, energies[i], 1e-11);
  }
  const int root = context.Size() - 1;
  const bool owner = context.Rank() == root;
  const DMRGStateRoot b{0, 0}, k{0, 1};
  // Fix the one undetermined real relative phase from the rank-one transition.
  double phase = 1.;
  for (std::size_t degree = 1; degree <= 4; ++degree) {
    if (!exhaustive && degree == 3) {
      continue;
    }
    const auto dense =
        owner ? sys.ComputeCanonicalRDM(degree, sys.cas_states[roots[0]],
                                        sys.cas_states[roots[1]])
              : std::vector<double>{};
    const auto compare = [&](ICRDMStorageLayout layout) {
      const auto size = ICRDMElements<double>(n, degree, layout)[degree];
      auto result =
          AllocateSolverBuffer<double>(SystemAllocator(), owner ? size : 0);
      const auto profile = DMRGCanonicalRDMInto(solver, b, k, degree, layout,
                                                result.Span(), root);
      if (!owner) {
        return;
      }
      std::size_t at = 0;
      double error = 0., norm = 0., refnorm = 0.;
      const auto compare_at = [&](std::size_t ix) {
        const auto delta = result.Data()[at++] - phase * dense[ix];
        error = std::max(error, std::abs(delta));
        norm += delta * delta;
        refnorm += dense[ix] * dense[ix];
      };
      if (degree < 4 || layout == ICRDMStorageLayout::kDense) {
        if (degree == 1) {
          double dot = 0;
          for (std::size_t i = 0; i < size; ++i) {
            dot += dense[i] * result.Data()[i];
          }
          ASSERT_GT(std::abs(dot), 1e-8);
          phase = dot < 0 ? -1. : 1.;
        }
        for (std::size_t i = 0; i < size; ++i) {
          compare_at(i);
        }
      } else {
        const auto visit = [&](std::array<std::size_t, 4> pairs) {
          std::size_t p = 0, q = 0;
          for (auto pair : pairs) {
            p = p * n + pair / n;
            q = q * n + pair % n;
          }
          compare_at(p * n * n * n * n + q);
        };
        if (layout == ICRDMStorageLayout::kFullPacked) {
          for (auto d = 0UZ; d < n * n; ++d)
            for (auto c = 0UZ; c <= d; ++c)
              for (auto h = 0UZ; h <= c; ++h)
                for (auto a = 0UZ; a <= h; ++a) {
                  visit({a, h, c, d});
                }
        } else {
          for (auto h = 0UZ; h < n * n; ++h)
            for (auto a = 0UZ; a <= h; ++a)
              for (auto d = 0UZ; d < n * n; ++d)
                for (auto c = 0UZ; c <= d; ++c) {
                  visit({a, h, c, d});
                }
        }
      }
      if (exhaustive) {
        msg::println(
            "SU2 spin={} rank={} layout={} payload={} fragment_peak={} "
            "fragment_total={} sweep={:.6f} sort={:.6f} max_error={:.3e} "
            "norm_error={:.3e}",
            spin, degree, as<int>(layout), result.Bytes(),
            profile.fragment_peak_bytes, profile.fragment_total_bytes,
            profile.sweep_seconds, profile.sort_seconds, error,
            std::sqrt(norm / refnorm));
      }
      EXPECT_EQ(at, size);
      EXPECT_GT(refnorm, 1e-8);
      EXPECT_LT(error, 1e-9) << spin << " " << degree;
      EXPECT_LT(std::sqrt(norm / refnorm), 1e-9) << spin << " " << degree;
    };
    if (degree != 4 || exhaustive) {
      compare(ICRDMStorageLayout::kDense);
    }
    if (degree == 4) {
      if (exhaustive) {
        compare(ICRDMStorageLayout::kPartialPacked);
      }
      compare(ICRDMStorageLayout::kFullPacked);
    }
  }
  solver.SelectSector(1);
  std::array<double, 1> other_energy{};
  solver.SolveInto(input, other_energy, {.twice_spin = spin == 0 ? 2 : 0});
  std::array<double, n * n> forbidden;
  forbidden.fill(1.);
  const auto profile = DMRGCanonicalRDMInto(
      solver, b, {1, 0}, 1, ICRDMStorageLayout::kDense,
      owner ? std::span<double>(forbidden) : std::span<double>{}, root);
  EXPECT_EQ(profile.sweeps, 0UZ);
  if (owner) {
    EXPECT_TRUE(
        std::ranges::all_of(forbidden, [](double v) { return v == 0.; }));
  }
}

static void CheckCanonicalSGF(ExecutionContext& context,
                              const std::filesystem::path& scratch) {
  using T = std::complex<double>;
  constexpr auto n = 6UZ, electrons = 4UZ, dim = 15UZ;
  constexpr std::array columns{0UZ, 1UZ, 2UZ, 3UZ, 4UZ, 5UZ};
  const auto allocator = SystemAllocator();
  constexpr auto budget = 120UZ << 20;
  std::array<T, n * n> one{}, factor{};
  std::array<T, n * n * n * n> two{};
  for (auto p : columns) {
    for (auto q : columns) {
      const auto angle = as<double>(p) - as<double>(q);
      one[p * n + q] = p == q ? -.9 + .31 * p
                              : .17 * std::cos((p + 1) * (q + 1)) *
                                    std::polar(1., .31 * angle);
      factor[p * n + q] =
          .25 * std::sin(1. + (p + 1) * (q + 1)) * std::polar(1., .47 * angle);
    }
  }
  for (auto p = 0UZ; p < factor.size(); ++p) {
    for (auto q = 0UZ; q < factor.size(); ++q) {
      two[p * factor.size() + q] = factor[p] * factor[q];
    }
  }
  const CIHamiltonianView<T> input{
      {{BasisDigest{1}, AoRepresentation::kSpinor, n},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns},
      {one, {n, n}},
      {two, {n, n, n, n}},
      electrons,
      0.,
      CIOrbitalLayout::kSpinOrbital};
  CIDeterminantOperator<T> oracle(input, allocator, budget);
  const auto [parts, mps] = DMRGTestPaths(context, scratch);
  DMRGSolver<block2::ElemOpTypes::SGF, T> solver(parts, allocator, budget,
                                                 {.stack_bytes = 64UZ << 20,
                                                  .bond_dimension = 48,
                                                  .threads = 2,
                                                  .energy_tolerance = 1e-13,
                                                  .davidson_tolerance = 1e-19,
                                                  .mps_directory = mps},
                                                 &context);
  std::array<double, 2> energy{};
  solver.SolveInto(input, energy);
  std::array<std::array<T, dim>, 2> vectors{};
  for (auto i = 0UZ; i < 2; ++i) {
    solver.RootDeterminantsInto(
        false, i, context.Rank() == 0 ? &oracle.Space() : nullptr,
        context.Rank() == 0 ? std::span<T>(vectors[i]) : std::span<T>{});
    context.Broadcast(std::span(vectors[i]), 0);
    std::array<T, dim> hv{};
    oracle.ApplyBlock(NDArray<const T, 2>(vectors[i], {dim, 1}),
                      NDArray<T, 2>(hv, {dim, 1}));
    double residual = 0.;
    for (auto j = 0UZ; j < dim; ++j) {
      residual += std::norm(hv[j] - energy[i] * vectors[i][j]);
    }
    EXPECT_LT(std::sqrt(residual), 1e-9);
  }
  const int root = context.Size() - 1;
  const bool owns = context.Rank() == root;
  const DMRGStateRoot b{0, 0}, k{0, 1};
  Buffer<T> lower = AllocateSolverBuffer<T>(allocator, owns ? 1UZ : 0UZ);
  for (const auto state : {b, k}) {
    T overlap{};
    DMRGCanonicalRDMInto(solver, b, state, 0, ICRDMStorageLayout::kFullPacked,
                         owns ? std::span(&overlap, 1) : std::span<T>{}, root);
    if (owns) {
      T ref{};
      for (auto i = 0UZ; i < dim; ++i) {
        ref += std::conj(vectors[0][i]) * vectors[state.root][i];
      }
      EXPECT_NEAR(std::abs(ref - overlap), 0., 1e-11);
      if (state.root == k.root) {
        lower.Data()[0] = overlap;
      }
    }
  }
  const auto check = [&]<std::size_t degree>() {
    const auto m = CIParticleCombination(n, degree);
    auto ref = AllocateSolverBuffer<T>(allocator, owns ? m * m : 0);
    if (owns) {
      CIPackedRDMFromDeterminantsInto<degree, T>(
          n, electrons, {vectors[0], {dim}}, {vectors[1], {dim}},
          NDArray<T, 2>(ref.Span(), {m, m}), allocator);
    }
    std::array<std::size_t, 2 * degree> axes{};
    axes.fill(n);
    auto raw =
        AllocateSolverBuffer<T>(allocator, owns ? ArrayProduct(axes) : 0);
    solver.template RawRDMInto<degree>(
        b, k,
        owns ? NDArray<T, 2 * degree>(raw.Span(), axes)
             : NDArray<T, 2 * degree>{},
        root);
    constexpr auto power = [] {
      std::size_t size = 1;
      for (std::size_t i = 0; i < degree; ++i) {
        size *= n;
      }
      return size;
    }();
    struct Tuple {
      std::size_t index = 0, raw_reverse = 0;
      int sign = 0;
      bool canonical = false;
    };
    std::array<Tuple, power> tuples{};
    for (auto x = 0UZ; x < power; ++x) {
      auto t = x;
      std::array<std::size_t, degree> a{};
      unsigned mask = 0;
      int sign = 1;
      std::size_t reverse = 0;
      for (auto i = degree; i-- > 0;) {
        a[i] = t % n;
        t /= n;
        reverse = reverse * n + a[i];
        for (auto j = i + 1; j < degree; ++j) {
          if (a[i] == a[j]) {
            sign = 0;
          } else if (a[i] > a[j]) {
            sign = -sign;
          }
        }
        mask |= 1U << a[i];
      }
      std::size_t index = 0;
      for (unsigned z = 0; z < mask; ++z) {
        index += std::popcount(z) == as<int>(degree);
      }
      tuples[x] = {index, reverse, sign,
                   sign != 0 && std::ranges::is_sorted(a)};
    }
    for (auto layout :
         {ICRDMStorageLayout::kFullPacked, ICRDMStorageLayout::kPartialPacked,
          ICRDMStorageLayout::kDense}) {
      const auto extent = ICRDMElements<T>(n, degree, layout)[degree];
      auto out = AllocateSolverBuffer<T>(allocator, owns ? extent : 0);
      const auto profile =
          DMRGCanonicalRDMInto(solver, b, k, degree, layout, out.Span(), root);
      EXPECT_EQ(profile.sweeps, 1UZ);
      if (!owns) {
        continue;
      }
      double err = 0., raw_err = 0., mag = 0.;
      for (auto x = 0UZ; x < power; ++x) {
        const auto p = tuples[x];
        if (layout != ICRDMStorageLayout::kDense && !p.canonical) {
          continue;
        }
        for (auto y = 0UZ; y < power; ++y) {
          const auto q = tuples[y];
          if (layout == ICRDMStorageLayout::kFullPacked && !q.canonical) {
            continue;
          }
          const auto addr =
              layout == ICRDMStorageLayout::kFullPacked
                  ? p.index * m + q.index
                  : (layout == ICRDMStorageLayout::kPartialPacked ? p.index
                                                                  : x) *
                            power +
                        y;
          const auto expected = p.sign && q.sign
                                    ? as<double>(p.sign * q.sign) *
                                          ref.Data()[p.index * m + q.index]
                                    : T{};
          mag = std::max(mag, std::abs(expected));
          err = std::max(err, std::abs(out.Data()[addr] - expected));
          raw_err = std::max(raw_err,
                             std::abs(out.Data()[addr] -
                                      raw.Data()[x * power + q.raw_reverse]));
        }
      }
      EXPECT_GT(mag, 1e-4);
      EXPECT_LT(err, 1e-10) << degree << " " << as<int>(layout);
      EXPECT_LT(raw_err, 1e-11) << degree << " " << as<int>(layout);
      if (layout == ICRDMStorageLayout::kFullPacked) {
        // Inserting the contracted orbital at the end of each list adds
        // one sign per occupied orbital above it.
        auto i = 0UZ;
        for (unsigned p = 0; p < (1U << n); ++p) {
          if (std::popcount(p) != as<int>(degree - 1)) {
            continue;
          }
          for (unsigned q = 0; q < (1U << n); ++q) {
            if (std::popcount(q) != as<int>(degree - 1)) {
              continue;
            }
            T trace{};
            for (unsigned bit = 1; bit < (1U << n); bit <<= 1) {
              if ((p | q) & bit) {
                continue;
              }
              auto row = 0UZ, col = 0UZ;
              for (unsigned s = 0; s < std::max(p | bit, q | bit); ++s) {
                if (std::popcount(s) == as<int>(degree)) {
                  row += s < (p | bit);
                  col += s < (q | bit);
                }
              }
              const auto parity = std::popcount((p ^ q) & ~(bit - 1)) % 2;
              trace += (parity ? -1. : 1.) * out.Data()[row * m + col];
            }
            EXPECT_LT(std::abs(trace - as<double>(electrons + 1 - degree) *
                                           lower.Data()[i++]),
                      1e-10);
          }
        }
        EXPECT_EQ(i, lower.Size());
        lower = std::move(out);
      }
    }
  };
  std::array<T, n * n> plain{}, permuted{};
  constexpr std::array<std::uint64_t, n> new_index{2, 4, 1, 5, 0, 3};
  const auto bound = [&](auto& values) {
    return owns ? std::span<T>(values) : std::span<T>{};
  };
  DMRGCanonicalRDMInto(solver, b, k, 1, ICRDMStorageLayout::kFullPacked,
                       bound(plain), root);
  DMRGCanonicalRDMInto(solver, b, k, 1, ICRDMStorageLayout::kFullPacked,
                       bound(permuted), root, new_index);
  if (owns) {
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        EXPECT_LT(std::abs(permuted[new_index[p] * n + new_index[q]] -
                           plain[p * n + q]),
                  1e-11);
      }
    }
  }
  check.template operator()<1>();
  check.template operator()<2>();
  check.template operator()<3>();
  check.template operator()<4>();
}

static void CheckNativeSewing(ExecutionContext& context,
                              const std::filesystem::path& scratch) {
  using T = std::complex<double>;
  constexpr auto n = 4UZ;
  constexpr std::array columns{0UZ, 1UZ, 2UZ, 3UZ};
  constexpr std::array<std::uint16_t, n> charges{0, 1, 0, 1};
  std::array<T, n * n> matrix{};
  std::array<T, n * n * n * n> repulsion{};
  NDArray<T, 2> h(matrix, {n, n});
  h.At({0, 0}) = h.At({1, 1}) = -.6;
  h.At({2, 2}) = h.At({3, 3}) = .2;
  h.At({0, 2}) = h.At({3, 1}) = T{.31, .29};
  h.At({1, 3}) = h.At({2, 0}) = T{.31, -.29};
  const CIHamiltonianView<T> input{
      {{BasisDigest{1}, AoRepresentation::kSpherical, n},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns},
      h.AsConst(),
      {repulsion, {n, n, n, n}},
      1,
      0.,
      CIOrbitalLayout::kSpinOrbital};
  const auto [parts, mps] = DMRGTestPaths(context, scratch);
  const auto allocator = SystemAllocator();
  constexpr std::size_t limit = 96UZ << 20;
  DMRGSolver<block2::ElemOpTypes::SGF, T> solver(parts, allocator, limit,
                                                 {.stack_bytes = 32UZ << 20,
                                                  .bond_dimension = 16,
                                                  .threads = 2,
                                                  .mps_directory = mps},
                                                 &context);
  solver.PrepareSectors(2, context);
  const CIDeterminantSpace space(n, 1, allocator, limit);
  std::array<std::array<T, n>, 2> vectors{};
  for (std::size_t i = 0; i < 2; ++i) {
    solver.SelectSector(i);
    std::array<double, 1> energy{};
    solver.SolveInto(input, energy, {charges, as<std::uint16_t>(i)});
    solver.RootDeterminantsInto(
        false, 0, context.Rank() == 0 ? &space : nullptr,
        context.Rank() == 0 ? std::span<T>(vectors[i]) : std::span<T>{});
  }
  constexpr std::array<std::size_t, n> partners{1, 0, 3, 2};
  constexpr std::array<std::uint8_t, n> phases{1, 3, 1, 3};
  const MonomialAntiunitaryAction theta(partners, phases, -1);
  for (std::size_t b = 0; b < 2; ++b) {
    for (std::size_t k = 0; k < 2; ++k) {
      const T native =
          solver.AcceptedKramersSewing({b, 0}, {k, 0}, theta, allocator, limit);
      if (context.Rank() == 0) {
        T expected{};
        for (std::size_t p = 0; p < n; ++p) {
          expected += MonomialQuarterTurn(
              phases[p], std::conj(vectors[b][partners[p]] * vectors[k][p]));
        }
        EXPECT_LT(std::abs(native - expected), 1e-10);
        EXPECT_NEAR(std::abs(native), double(b != k), 1e-10);
      }
    }
  }
  const auto version = solver.CaptureAcceptedMPSVersion();
  ASSERT_TRUE(solver.MatchesAcceptedMPSVersion(context, version));
  const auto mate = solver.KramersPartner({0, 0}, theta, allocator, limit);
  const auto sewing =
      solver.AcceptedKramersSewing(mate, {0, 0}, theta, allocator, limit);
  EXPECT_NEAR(std::abs(sewing - T{1}), 0., 1e-10);
  const int root = context.Size() - 1;
  std::array<T, n * n> d1{};
  const auto out = context.Rank() == root ? std::span<T>(d1) : std::span<T>{};
  DMRGCanonicalRDMInto(solver, mate, mate, 1, ICRDMStorageLayout::kFullPacked,
                       out, root);
  context.Broadcast(std::span(d1), root);
  std::array<T, 36> absent;
  absent.fill(T{1});
  const auto empty_rank = DMRGCanonicalRDMInto(
      solver, mate, mate, 2, ICRDMStorageLayout::kFullPacked,
      context.Rank() == root ? std::span<T>(absent) : std::span<T>{}, root);
  EXPECT_EQ(empty_rank.sweeps, 0UZ);
  if (context.Rank() == root) {
    EXPECT_TRUE(std::ranges::all_of(absent, [](T v) { return v == T{}; }));
  }
  if (context.Rank() == 0) {
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        const auto expected =
            MonomialQuarterTurn(as<unsigned>((4 + phases[q] - phases[p]) & 3),
                                vectors[0][p] * std::conj(vectors[0][q]));
        EXPECT_LT(std::abs(d1[partners[p] * n + partners[q]] - expected),
                  1e-10);
      }
    }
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
            base / (std::to_string(as<int>(mode)) + "-" +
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
  const bool exhaustive = std::getenv("AUTOQC_DMRG_EXHAUSTIVE") != nullptr;
  EXPECT_NO_THROW(
      CheckCanonicalSU2(context, base / "canonical-singlet", 0, exhaustive));
  if (exhaustive) {
    EXPECT_NO_THROW(
        CheckCanonicalSU2(context, base / "canonical-triplet", 2, true));
  }
  EXPECT_NO_THROW(CheckCanonicalSGF(context, base / "canonical-sgf"));
  EXPECT_NO_THROW(CheckNativeSewing(context, base / "sewing"));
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
