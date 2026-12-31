#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "ci/dmrg.hpp"
#include "ci/dmrg_response.hpp"
#include "ci/integrals.hpp"
#include "ic/dmrg_reference.hpp"
#include "ic/integrals.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "icmr/l0_method_oracle.hpp"
#include "icmr/l0_oracle.hpp"
#include "mol/basis.hpp"
#include "nevpt2/plan.hpp"
#include "nevpt2/uncontracted.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "wick/multireference.hpp"

namespace autoqc {

using C = std::complex<double>;
constexpr auto kFixtureRoots = 6UZ;

using SectorTables = std::array<std::vector<C>, kICExternalSectorCount>;

struct ExactResponse {
  SectorTables w, n;
};

template <class System>
static ExactResponse SolveExact(const System& system,
                                std::span<const double> weights,
                                std::span<const C> phases, bool row_qd,
                                double shift,
                                std::span<const std::size_t> rows = {}) {
  using T = typename decltype(system.h1)::value_type;
  constexpr bool scalar = std::same_as<T, double>;
  constexpr std::array holes{2, 1, 2, 0, 2, 1, 0, 1};
  constexpr std::array particles{2, 2, 1, 2, 0, 1, 1, 0};
  const auto roots = phases.size();
  const auto na = system.dims.n_active;
  const auto ni = system.dims.n_inactive;
  const auto extent = system.full_space.Dim();
  const auto root = [&](std::size_t i) { return rows.empty() ? i : rows[i]; };
  std::vector<T> ensemble(na * na);
  std::vector<std::vector<T>> sources(roots, std::vector<T>(extent));
  std::vector<std::vector<T>> focks;
  for (auto i = 0UZ; i < roots; ++i) {
    const auto& state = system.cas_states[root(i)];
    system.ApplyHamiltonianAdd(state, sources[i]);
    for (auto& amplitude : sources[i]) {
      if constexpr (scalar) {
        amplitude *= std::real(phases[i]);
      } else {
        amplitude *= phases[i];
      }
    }
    const auto density = [&] {
      if constexpr (scalar) {
        return system.ComputeCanonicalRDM(1, state, state);
      } else {
        return system.ComputeDenseRDM(1, state, state);
      }
    }();
    if (row_qd) {
      focks.push_back(system.ComputeFock(density));
    } else {
      for (auto j = 0UZ; j < ensemble.size(); ++j) {
        ensemble[j] += weights[i] * density[j];
      }
    }
  }
  if (!row_qd) {
    focks.push_back(system.ComputeFock(ensemble));
  }
  ExactResponse out;
  for (auto c = 0UZ; c < holes.size(); ++c) {
    std::vector<std::size_t> indices;
    constexpr auto capacity = scalar ? 2 : 1;
    const auto core_mask = (1U << (capacity * ni)) - 1U;
    for (auto i = 0UZ; i < extent; ++i) {
      const auto det = system.full_space.dets[i];
      if (as<int>(capacity * ni) - std::popcount(det & core_mask) == holes[c] &&
          std::popcount(det >> (capacity * (ni + na))) == particles[c]) {
        indices.push_back(i);
      }
    }
    const auto m = indices.size();
    std::vector<T> trial(extent), image(extent), matrix(m * m);
    std::vector<int> pivots(m);
    std::vector<std::vector<T>> response(roots, std::vector<T>(extent));
    for (auto i = 0UZ; i < roots; ++i) {
      const auto& fock = focks[row_qd ? i : 0];
      std::vector<T> rhs(m);
      for (auto j = 0UZ; j < m; ++j) {
        const auto q = indices[j];
        trial[q] = 1.;
        std::ranges::fill(image, T{});
        if constexpr (scalar) {
          L0ApplyScalarDyallAdd(system, fock, trial, image);
        } else {
          L0ApplySpinorDyallAdd(system, fock, trial, image);
        }
        trial[q] = {};
        for (auto k = 0UZ; k < m; ++k) {
          matrix[j * m + k] = image[indices[k]];
        }
        matrix[j * m + j] += shift - system.cas_energies[root(i)];
        rhs[j] = -sources[i][q];
      }
      ArrayRequire(LapackSolve(as<int>(m), 1, matrix.data(), rhs.data(),
                               pivots.data()) == 0);
      for (auto j = 0UZ; j < m; ++j) {
        response[i][indices[j]] = rhs[j];
      }
    }
    const auto inner = [&](const auto& left, const auto& right) {
      T dot{};
      for (auto k : indices) {
        dot += ArrayConjugate(left[k]) * right[k];
      }
      return dot;
    };
    out.w[c].resize(roots * roots);
    out.n[c].resize(roots * roots);
    for (auto i = 0UZ; i < roots; ++i) {
      for (auto j = 0UZ; j < roots; ++j) {
        out.w[c][i * roots + j] = row_qd ? inner(response[i], sources[j])
                                         : inner(sources[i], response[j]);
        if (!row_qd || i == j) {
          out.n[c][i * roots + j] = inner(response[i], response[j]);
        }
      }
    }
  }
  return out;
}

template <LapackScalar T>
static void CheckModelMatrix(const NEVPT2UncontractedResult<T>& actual,
                             const ExactResponse& expected,
                             NDArray<const C, 2> transform = {},
                             std::span<const std::size_t> subset = {}) {
  const bool rotated = transform.Size() != 0;
  const auto n = actual.n_states;
  const auto m = !subset.empty() ? actual.ensemble_size : n;
  EXPECT_EQ(actual.preparation_rdm.native_rank_requests[3], 0UZ);
  EXPECT_EQ(actual.preparation_rdm.native_rank_requests[4], 0UZ);
  EXPECT_GE(actual.ao2mo_seconds, 0.);
  EXPECT_GT(actual.reference_seconds, 0.);
  for (const auto& sector : actual.sectors) {
    for (const auto& column : sector.columns.Span()) {
      EXPECT_GE(column.normalized_reference_residual, 0.);
      EXPECT_LE(column.normalized_reference_residual,
                column.reference_residual);
      EXPECT_GE(column.source_reference_seconds, 0.);
    }
  }
  for (auto i = 0UZ; i < n; ++i) {
    for (auto j = 0UZ; j < n; ++j) {
      const auto at = i * n + j;
      const auto element = [&](const auto& values, auto a, auto b) {
        if (!rotated) {
          return subset.empty() ? values[a * m + b]
                                : values[subset[a] * m + subset[b]];
        }
        C value{};
        for (auto p = 0UZ; p < n; ++p) {
          for (auto q = 0UZ; q < n; ++q) {
            value += std::conj(transform.At({p, a})) * values[p * n + q] *
                     transform.At({q, b});
          }
        }
        return value;
      };
      C heff = actual.h_ref.Data()[at];
      for (auto c = 0UZ; c < actual.sectors.size(); ++c) {
        SCOPED_TRACE(::testing::Message()
                     << "sector " << c << " row " << i << " column " << j);
        const auto& sector = actual.sectors[c];
        const auto w = element(expected.w[c], i, j);
        const auto overlap = element(expected.n[c], i, j);
        EXPECT_LT(std::abs(sector.coupling.Data()[at] - w), 1e-10);
        EXPECT_LT(std::abs(sector.overlap.Data()[at] - overlap), 1e-10);
        EXPECT_LT(std::abs(sector.functional_defect.Data()[at]), 1e-10);
        heff += actual.qd_type == QDType::kBloch
                    ? w
                    : .5 * (w + std::conj(element(expected.w[c], j, i)));
        heff -= actual.shift * overlap;
      }
      EXPECT_LT(std::abs(actual.h_eff.Data()[at] - heff), 1e-10);
    }
  }
  EXPECT_LT(actual.effective_report.right_residual, 1e-8);
  EXPECT_LT(actual.effective_report.left_residual, 1e-8);
}

static void CheckNativeMultirootUncontracted(NEVPT2SemiInternalSolver layout) {
  const auto* mpi = std::getenv("AUTOQC_ICMR_TEST_MPI");
  Runtime runtime(RuntimeOptions{.use_mpi = mpi && mpi[0] == '1',
                                 .topology = {.max_ranks_per_node = 2,
                                              .node_threads = 4,
                                              .node_memory_bytes = 2UZ << 30}});
  ExecutionContext context(runtime);
  const auto scratch = ICMRTestScratch(context, "nevpt2-ms-");
  const auto shared = scratch / "mps";
  const auto local = scratch / ("rank-" + std::to_string(context.Rank()));
  context.Validate([&] {
    if (context.Rank() == 0) {
      ArrayRequire(std::filesystem::create_directories(shared));
    }
  });
  context.Validate(
      [&] { ArrayRequire(std::filesystem::create_directories(local)); });
  {
    constexpr auto na = 4UZ;
    constexpr auto budget = 96UZ << 20;
    constexpr double shift = .15;
    constexpr std::array weights{.38, .26, .14, .10, .07, .05};
    const auto system = L0SpinorSystem::CreateRandom(2, na, 2, 2);
    auto dims = system.dims;
    dims.n_active_electrons = 2;
    const auto n = dims.Total();
    const auto allocator = SystemAllocator();
    const auto ints = ICMOIntegrals<C>::FromExplicitMO(
        dims, system.e_nuc, NDArray<const C, 2>(system.h1, {n, n}),
        NDArray<const C, 4>(system.v_phys, {n, n, n, n}),
        ICIntegralDemand::kNEVPT2, allocator);
    constexpr auto a = MROrbitalDomain::kActive;
    const auto g = ints.ERIBlock(a, a, a, a);
    auto chem = AllocateSolverBuffer<C>(allocator, g.Size());
    const NDArray<C, 4> chemists(chem.Span(), {na, na, na, na});
    for (auto i = 0UZ; i < na; ++i) {
      for (auto j = 0UZ; j < na; ++j) {
        for (auto k = 0UZ; k < na; ++k) {
          for (auto l = 0UZ; l < na; ++l) {
            chemists.At({i, j, k, l}) = .5 * g.At({i, k, j, l});
          }
        }
      }
    }
    const auto directory = shared.string();
    DMRGResponseSolver<C> solver(local.string(), allocator, 512UZ << 20,
                                 {.stack_bytes = 128UZ << 20,
                                  .bond_dimension = 32,
                                  .sweeps = 8,
                                  .threads = 1,
                                  .energy_tolerance = 1e-12,
                                  .davidson_tolerance = 1e-24,
                                  .cutoff = 0.,
                                  .mps_directory = directory},
                                 &context);
    const std::array orbitals{0UZ, 1UZ, 2UZ, 3UZ};
    std::array<double, kFixtureRoots> energy{};
    solver.SolveInto(CIHamiltonianView<C>{{{BasisDigest{1},
                                            AoRepresentation::kSpherical, na},
                                           {BasisDigest{2}, 1},
                                           {BasisDigest{3}, 1},
                                           orbitals},
                                          ints.OneBodyBlock(a, a),
                                          chemists.AsConst(),
                                          2,
                                          ints.e_closed,
                                          CIOrbitalLayout::kSpinOrbital},
                     energy, DMRGSector{.root_weights = weights});
    for (auto i = 0UZ; i < energy.size(); ++i) {
      EXPECT_NEAR(energy[i], system.cas_energies[i], 1e-10);
    }
    const auto generation = solver.CaptureAcceptedMPSVersion();
    const auto token =
        solver.BorrowLifetime(allocator, std::shared_ptr<const void>{});
    std::array<DMRGStateRoot, kFixtureRoots> rows{};
    using Density = DMRGTransitionSource<DMRGResponseSolver<C>, kFixtureRoots>;
    ICReference<C> ref;
    ref.n_states = ref.ensemble_size = kFixtureRoots;
    ref.n_active = na;
    ref.n_act_elec = 2;
    ref.rdm_rank_limit = 2;
    ref.native_coefficients =
        AllocateSolverBuffer<C>(allocator, kFixtureRoots * kFixtureRoots);
    ref.sa_weights = AllocateSolverBuffer<double>(allocator, kFixtureRoots);
    for (auto i = 0UZ; i < rows.size(); ++i) {
      rows[i].root = i;
      ref.native_coefficients.Data()[i * (kFixtureRoots + 1)] = 1.;
      ref.sa_weights.Data()[i] = weights[i];
    }
    ref.source = std::allocate_shared<Density>(
        ResourceAllocator<Density>(allocator), solver, context, token,
        generation, rows, kFixtureRoots, na, allocator,
        ICNativeRDMCache{.rank_limit = 2});
    ref.PopulateReferenceHamiltonian(ints, allocator, &context);

    std::array<C, kFixtureRoots> phases{1.};
    for (auto i = 1UZ; i < phases.size(); ++i) {
      const auto actual = ref.ComputeRDM(0, i, 1, allocator, &context);
      const auto exact =
          system.ComputeDenseRDM(1, system.cas_states[0], system.cas_states[i]);
      const auto pivot =
          std::ranges::max_element(exact, {}, [](C v) { return std::abs(v); });
      ASSERT_GT(std::abs(*pivot), 1e-5);
      phases[i] = actual.rdm1.Data()[pivot - exact.begin()] / *pivot;
      EXPECT_NEAR(std::abs(phases[i]), 1., 1e-11);
      phases[i] /= std::abs(phases[i]);
      for (auto k = 0UZ; k < exact.size(); ++k) {
        EXPECT_LT(std::abs(actual.rdm1.Data()[k] - phases[i] * exact[k]),
                  1e-10);
      }
    }
    constexpr std::array all{0UZ, 1UZ, 2UZ, 3UZ, 4UZ, 5UZ};
    const auto exact = SolveExact(system, weights, phases, false, shift);
    const NEVPT2UncontractedOptions ms{.method = NEVPT2Method::kMS,
                                       .shift = shift};
    const NEVPT2UncontractedPrepared<C> prepared(
        ints.Clone(allocator), ref.Subset(all, ints, allocator, &context), ms,
        context, allocator, budget);
    const auto run = [&](const auto& plan,
                         std::span<const std::size_t> submodel = {}) {
      if (layout == NEVPT2SemiInternalSolver::kBigSiteMPS) {
        auto result = plan.Run(context, submodel);
        EXPECT_TRUE(result.big_site);
        return result;
      }
      return plan.Solve(context, layout, submodel);
    };
    const auto before = ref.source->Profile();
    CheckModelMatrix(run(prepared), exact);
    constexpr std::array first_four{0UZ, 1UZ, 2UZ, 3UZ};
    constexpr std::array last_two{4UZ, 5UZ};
    CheckModelMatrix(run(prepared, first_four), exact, {}, first_four);
    CheckModelMatrix(run(prepared, last_two), exact, {}, last_two);
    EXPECT_EQ(ref.source->Profile().native_rank_requests,
              before.native_rank_requests);

    constexpr double scale = .7071067811865475244;
    std::array<C, kFixtureRoots * kFixtureRoots> u{};
    for (auto i = 2UZ; i < kFixtureRoots; ++i) {
      u[i * (kFixtureRoots + 1)] = 1.;
    }
    u[0] = u[kFixtureRoots + 1] = scale;
    u[1] = u[kFixtureRoots] = C{0., scale};
    const NDArray<const C, 2> rot(u, {kFixtureRoots, kFixtureRoots});
    auto alternate_ms = ms;
    alternate_ms.ms_contraction = MSContraction::kSSSR;
    const NEVPT2UncontractedPrepared<C> rotated(
        ints.Clone(allocator), ref.RotateStates(rot, ints, allocator, &context),
        alternate_ms, context, allocator, budget);
    const auto rotated_result = run(rotated);
    EXPECT_EQ(rotated_result.requested_ms_contraction, MSContraction::kSSSR);
    EXPECT_GT(std::abs(rotated_result.h_ref.Data()[1]), 1e-4);
    CheckModelMatrix(rotated_result, exact, rot);

    constexpr std::array qd_rows{0UZ, 1UZ};
    const auto qd_exact =
        SolveExact(system, {}, std::span(phases).first(2), true, 0.);
    double directional = 0.;
    for (const auto& w : qd_exact.w) {
      directional += std::abs(w[1] - std::conj(w[2]));
    }
    EXPECT_GT(directional, 1e-4);
    for (auto type : {QDType::kVanVleck, QDType::kBloch}) {
      const NEVPT2UncontractedOptions qd{
          .method = NEVPT2Method::kQD,
          .qd_type = type,
          .effective = {.imaginary_failure_tolerance = .1}};
      const NEVPT2UncontractedPrepared<C> qd_prep(
          ints.Clone(allocator), ref.Subset(all, ints, allocator, &context), qd,
          context, allocator, budget);
      const auto pre_solve = ref.source->Profile();
      CheckModelMatrix(run(qd_prep, qd_rows), qd_exact);
      EXPECT_EQ(ref.source->Profile().native_rank_requests,
                pre_solve.native_rank_requests);
    }
  }
  context.Validate([&] {
    if (context.Rank() == 0) {
      std::filesystem::remove_all(scratch);
    }
  });
  context.Close();
  runtime.Shutdown();
}

#ifdef _USE_BIG_SITE
TEST(NEVPT2, NativeBigSiteMultirootUncontracted) {
  CheckNativeMultirootUncontracted(NEVPT2SemiInternalSolver::kBigSiteMPS);
}

TEST(NEVPT2, NativeBigSiteScalarMultistate) {
  const auto* mpi = std::getenv("AUTOQC_ICMR_TEST_MPI");
  Runtime runtime(RuntimeOptions{.use_mpi = mpi && mpi[0] == '1',
                                 .topology = {.max_ranks_per_node = 2,
                                              .node_threads = 4,
                                              .node_memory_bytes = 1UZ << 30}});
  ExecutionContext context(runtime);
  const auto scratch = ICMRTestScratch(context, "nevpt2-scalar-ms-");
  const auto shared = scratch / "mps";
  const auto local = scratch / std::to_string(context.Rank());
  context.Validate([&] {
    if (context.Rank() == 0) {
      ArrayRequire(std::filesystem::create_directories(shared));
    }
  });
  context.Validate(
      [&] { ArrayRequire(std::filesystem::create_directories(local)); });
  {
    const auto system = L0ScalarSystem::CreateRandom(2, 2, 2, 1, 1);
    auto dims = system.dims;
    dims.n_active_electrons = 2;
    const auto n = dims.Total();
    const auto allocator = SystemAllocator();
    const auto integrals = ICMOIntegrals<double>::FromExplicitMO(
        dims, system.e_nuc, NDArray<const double, 2>(system.h1, {n, n}),
        NDArray<const double, 4>(system.g_chem, {n, n, n, n}),
        ICIntegralDemand::kNEVPT2, allocator);
    const auto shared_path = shared.string();
    DMRGResponseSolver<double> solver(local.string(), allocator, 256UZ << 20,
                                      {.stack_bytes = 64UZ << 20,
                                       .bond_dimension = 32,
                                       .sweeps = 8,
                                       .threads = 1,
                                       .energy_tolerance = 1e-13,
                                       .davidson_tolerance = 1e-24,
                                       .cutoff = 0.,
                                       .mps_directory = shared_path},
                                      &context);
    constexpr auto a = MROrbitalDomain::kActive;
    constexpr std::array orbitals{0UZ, 1UZ};
    constexpr std::array weights{.7, .3};
    std::array<double, 2> energy{};
    solver.SolveInto(
        CIHamiltonianView<double>{
            {{BasisDigest{1}, AoRepresentation::kSpherical, 2},
             {BasisDigest{2}, 1},
             {BasisDigest{3}, 1},
             orbitals},
            integrals.OneBodyBlock(a, a),
            integrals.ERIBlock(a, a, a, a),
            2,
            integrals.e_closed,
            CIOrbitalLayout::kInterleavedSpatial},
        energy, DMRGSector{.root_weights = weights, .twice_spin = 0});
    std::array<std::size_t, 2> exact_rows{};
    for (auto i = 0UZ; i < energy.size(); ++i) {
      const auto exact = std::ranges::min_element(
          system.cas_energies, {},
          [&](double e) { return std::abs(e - energy[i]); });
      EXPECT_NEAR(*exact, energy[i], 1e-10);
      exact_rows[i] = as<std::size_t>(exact - system.cas_energies.begin());
    }
    ASSERT_NE(exact_rows[0], exact_rows[1]);
    const auto token =
        solver.BorrowLifetime(allocator, std::shared_ptr<const void>{});
    const std::array rows{DMRGStateRoot{}, DMRGStateRoot{.root = 1}};
    using Source = DMRGTransitionSource<DMRGResponseSolver<double>, 2>;
    ICReference<double> reference;
    reference.n_states = reference.ensemble_size = 2;
    reference.n_active = reference.n_act_elec = 2;
    reference.n_act_alpha = reference.n_act_beta = 1;
    reference.rdm_rank_limit = 2;
    reference.native_coefficients = AllocateSolverBuffer<double>(allocator, 4);
    reference.native_coefficients.Data()[0] = 1.;
    reference.native_coefficients.Data()[3] = 1.;
    reference.sa_weights = AllocateSolverBuffer<double>(allocator, 2);
    std::ranges::copy(weights, reference.sa_weights.Span().begin());
    reference.source = std::allocate_shared<Source>(
        ResourceAllocator<Source>(allocator), solver, context, token,
        solver.CaptureAcceptedMPSVersion(), rows, 2, 2, allocator,
        ICNativeRDMCache{.rank_limit = 2});
    reference.PopulateReferenceHamiltonian(integrals, allocator, &context);
    const auto exact_transition = system.ComputeCanonicalRDM(
        1, system.cas_states[exact_rows[0]], system.cas_states[exact_rows[1]]);
    const auto actual_transition =
        reference.ComputeRDM(0, 1, 1, allocator, &context);
    const auto pivot = std::ranges::max_element(
        exact_transition, {}, [](auto x) { return std::abs(x); });
    ASSERT_GT(std::abs(*pivot), 1e-5);
    const auto phase =
        actual_transition.rdm1.Data()[pivot - exact_transition.begin()] /
        *pivot;
    EXPECT_NEAR(std::abs(phase), 1., 1e-10);
    const std::array phases{C{1.}, C{std::copysign(1., phase)}};
    constexpr std::array full{0UZ, 1UZ};
    constexpr auto budget = 96UZ << 20;
    constexpr double shift = .12;
    const auto exact =
        SolveExact(system, weights, phases, false, shift, exact_rows);
    const NEVPT2UncontractedPrepared<double> ms(
        integrals.Clone(allocator),
        reference.Subset(full, integrals, allocator, &context),
        {.method = NEVPT2Method::kMS, .shift = shift}, context, allocator,
        budget);
    CheckModelMatrix(ms.Run(context), exact);
    const auto qd_exact = SolveExact(system, {}, phases, true, 0., exact_rows);
    for (const auto qd_type : {QDType::kVanVleck, QDType::kBloch}) {
      const NEVPT2UncontractedPrepared<double> qd(
          integrals.Clone(allocator),
          reference.Subset(full, integrals, allocator, &context),
          {.method = NEVPT2Method::kQD, .qd_type = qd_type}, context, allocator,
          budget);
      CheckModelMatrix(qd.Run(context), qd_exact);
    }
  }
  context.Validate([&] {
    if (context.Rank() == 0) {
      std::filesystem::remove_all(scratch);
    }
  });
  context.Close();
  runtime.Shutdown();
}
#else
TEST(NEVPT2, NativeMultirootUncontracted) {
  CheckNativeMultirootUncontracted(NEVPT2SemiInternalSolver::kMPS);
}
#endif

}  // namespace autoqc
