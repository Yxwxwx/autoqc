#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "ci/dmrg.hpp"
#include "ci/dmrg_mps_norm.hpp"
#include "ci/dmrg_response.hpp"
#include "ci/integrals.hpp"
#include "ic/integrals.hpp"
#include "ic/mps_integrals.hpp"
#include "ic/spaces.hpp"
#include "icmr/l0_oracle.hpp"
#include "mol/basis.hpp"
#include "mrci/mps.hpp"
#include "mrci/mps_checkpoint.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/scratch.hpp"
#include "utils/storage.hpp"
#include "wick/multireference.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include <core/symmetry.hpp>
#endif

namespace autoqc {

template <class T>
static void CheckProjectedRoots(MRCIMPSLayout layout, int two_site_sweeps = 0) {
  constexpr bool scalar = std::same_as<T, double>;
  constexpr auto ni = scalar ? 2UZ : 3UZ;
  constexpr auto na = scalar ? 2UZ : 4UZ;
  constexpr auto ne = ni;
  constexpr auto electrons = 2UZ;
  constexpr auto capacity = scalar ? 2UZ : 1UZ;
  constexpr auto n = ni + na + ne;
  const auto system = [] {
    if constexpr (scalar) {
      return L0ScalarSystem::CreateRandom(ni, na, ne, 1, 1);
    } else {
      return L0SpinorSystem::CreateRandom(ni, na, ne, electrons);
    }
  }();
  const auto extent = system.full_space.Dim();
  std::vector<std::size_t> sd;
  for (auto i = 0UZ; i < extent; ++i) {
    const auto bits = system.full_space.dets[i];
    if (as<int>(capacity * ni) -
                std::popcount(bits & ((1U << (capacity * ni)) - 1)) <=
            2 &&
        std::popcount(bits >> (capacity * (ni + na))) <= 2) {
      sd.push_back(i);
    }
  }
  ASSERT_LT(sd.size(), extent);
  ASSERT_EQ(system.cas_det_indices.size(), scalar ? 4UZ : 6UZ);
  if constexpr (!scalar) {
    ASSERT_EQ(sd.size(), 216);
  }
  const auto dim = sd.size();
  std::vector<T> raw_matrix(dim * dim), trial(extent), image(extent);
  for (auto k = 0UZ; k < dim; ++k) {
    trial[sd[k]] = 1.;
    std::ranges::fill(image, T{});
    system.ApplyHamiltonianAdd(trial, image);
    if constexpr (scalar) {
      // At M_S=0 add a positive S_- S_+ penalty to isolate the singlets.
      // The eigenvalues and residual of a singlet use the unshifted H.
      const auto determinant = system.full_space.dets[sd[k]];
      for (auto p = 0UZ; p < n; ++p) {
        const auto [remove, a] =
            L0DeterminantSpace::Annihilate(determinant, 2 * p + 1);
        const auto [raised, b] = L0DeterminantSpace::Create(remove, 2 * p);
        if (a * b == 0) {
          continue;
        }
        for (auto q = 0UZ; q < n; ++q) {
          const auto [site, c] = L0DeterminantSpace::Annihilate(raised, 2 * q);
          const auto [lowered, d] = L0DeterminantSpace::Create(site, 2 * q + 1);
          if (c * d != 0) {
            const int row = system.full_space.det_to_index[lowered];
            ArrayRequire(row >= 0, ArrayErrorCode::kLayout);
            image[as<std::size_t>(row)] += 100. * a * b * c * d;
          }
        }
      }
    }
    for (auto j = 0UZ; j < dim; ++j) {
      raw_matrix[j * dim + k] = image[sd[j]];
    }
    trial[sd[k]] = 0.;
  }
  std::vector<T> eigenvectors(dim * dim);
  std::vector<double> energies(dim);
  const auto allocator = SystemAllocator();
  (void)SolveEffectiveHamiltonianInto(
      NDArray<const T, 2>(raw_matrix, {dim, dim}),
      NDArray<double, 1>(energies, {dim}), {},
      NDArray<T, 2>(eigenvectors, {dim, dim}), {}, {}, allocator);
  const auto* mpi = std::getenv("AUTOQC_ICMR_TEST_MPI");
  Runtime runtime(RuntimeOptions{.use_mpi = mpi && mpi[0] == '1',
                                 .topology = {.max_ranks_per_node = 2,
                                              .node_threads = 4,
                                              .node_memory_bytes = 2UZ << 30}});
  ExecutionContext context(runtime);
  const auto scratch = ICMRTestScratch(context, "mrci-native-");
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
    auto dims = system.dims;
    dims.n_active_electrons = electrons;
    const auto raw = [&]() -> const auto& {
      if constexpr (scalar) {
        return system.g_chem;
      } else {
        return system.v_phys;
      }
    };
    const NDArray<const T, 4> eri(raw(), {n, n, n, n});
    const auto integrals = ICMOIntegrals<T>::FromExplicitMO(
        dims, system.e_nuc, NDArray<const T, 2>(system.h1, {n, n}), eri,
        ICIntegralDemand::kMRCISDNoEEEE, allocator);
    constexpr auto active = MROrbitalDomain::kActive;
    const auto g = integrals.ERIBlock(active, active, active, active);
    auto packed = AllocateSolverBuffer<T>(allocator, g.Size());
    const NDArray<T, 4> chemists(packed.Span(), {na, na, na, na});
    for (auto p = 0UZ; p < na; ++p) {
      for (auto q = 0UZ; q < na; ++q) {
        for (auto r = 0UZ; r < na; ++r) {
          for (auto s = 0UZ; s < na; ++s) {
            if constexpr (scalar) {
              chemists.At({p, q, r, s}) = g.At({p, q, r, s});
            } else {
              chemists.At({p, q, r, s}) = .5 * g.At({p, r, q, s});
            }
          }
        }
      }
    }
    const auto directory = shared.string();
    DMRGResponseSolver<T> solver(local.string(), allocator, 512UZ << 20,
                                 {.stack_bytes = 128UZ << 20,
                                  .bond_dimension = 32,
                                  .sweeps = 8,
                                  .threads = 1,
                                  .energy_tolerance = 1e-12,
                                  .davidson_tolerance = 1e-24,
                                  .cutoff = 0.,
                                  .mps_directory = directory},
                                 &context);
    std::array<double, 1> reference_energy{};
    std::array<std::size_t, na> orbitals{};
    std::ranges::iota(orbitals, 0UZ);
    solver.SolveInto(
        CIHamiltonianView<T>{
            {{BasisDigest{1}, AoRepresentation::kSpherical, na},
             {BasisDigest{2}, 1},
             {BasisDigest{3}, 1},
             orbitals},
            integrals.OneBodyBlock(active, active),
            chemists.AsConst(),
            electrons,
            integrals.e_closed,
            scalar ? CIOrbitalLayout::kInterleavedSpatial
                   : CIOrbitalLayout::kSpinOrbital},
        reference_energy);
    const auto exact_ref = std::ranges::min_element(
        system.cas_energies, {},
        [&](double e) { return std::abs(e - reference_energy[0]); });
    const auto reference_root =
        as<std::size_t>(exact_ref - system.cas_energies.begin());
    EXPECT_NEAR(reference_energy[0], *exact_ref, 1e-10);
    const auto token =
        solver.BorrowLifetime(allocator, std::shared_ptr<const void>{});
    const std::array native_rows{DMRGStateRoot{}};
    const ICNativeMPSView<T> native{
        &solver, token, solver.CaptureAcceptedMPSVersion(), native_rows};
    constexpr std::array selected{0UZ};
    const auto phase = [] {
      if constexpr (scalar) {
        return T{1};
      } else {
        return T{0., 1.};
      }
    }();
    const std::array seed{phase};
    const auto solve = [&](const DMRGRetainedMPSFiles* prior = nullptr,
                           BasisHash hash = {}) {
      return MRCISolveProjectedMPS(
          integrals, native, selected, 2UZ,
          [&](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
            return eri.At({ni + na + p, ni + na + q, ni + na + r, ni + na + s});
          },
          context, allocator, 112UZ << 20,
          {.bond_dimension = 64, .two_site_sweeps = two_site_sweeps}, layout,
          NDArray<const T, 2>(seed, {1, 1}), nullptr, hash, prior);
    };
    const auto result = solve();
    EXPECT_LT(result.orthogonality_defect, 1e-10);
    EXPECT_EQ(result.states.Roots(), 2UZ);
    EXPECT_GT(result.states.Bytes(), 0UZ);
    EXPECT_EQ(result.projected_seeds, 1UZ);
    EXPECT_EQ(result.one_site_sweeps > 0, two_site_sweeps > 0);
    if (two_site_sweeps > 0) {
      EXPECT_GE(result.one_site_sweeps, 2UZ);
      EXPECT_EQ(result.sweeps,
                as<std::size_t>(two_site_sweeps) + result.one_site_sweeps);
    }
    ASSERT_EQ(result.reference_overlaps.Size(), 2UZ);
    auto covered = 0UZ;
    for (const auto& cluster : result.Clusters()) {
      EXPECT_EQ(cluster.first_root, covered);
      ASSERT_GT(cluster.root_count, 0UZ);
      ASSERT_LE(cluster.root_count, result.roots.Size() - covered);
      double residual = 0., weight = 0.;
      for (const auto& root :
           result.roots.Span().subspan(covered, cluster.root_count)) {
        residual = std::hypot(residual, root.projected_residual);
        weight += root.selected_weight;
      }
      EXPECT_DOUBLE_EQ(cluster.residual_norm, residual);
      EXPECT_DOUBLE_EQ(cluster.selected_weight, weight);
      covered += cluster.root_count;
    }
    EXPECT_EQ(covered, result.roots.Size());
    const bool profile =
        context.Rank() == 0 && std::getenv("AUTOQC_BIGSITE_PROFILE");
    if (profile) {
      msg::println(
          "UC-MRCISD solve={:.6f} mpo={:.6f} seed={:.6f} sweep={:.6f} "
          "audit={:.6f} retain={:.6f} last_io={:.6f} mpi={:.6f} last_stack={} "
          "scratch={} retained={} sweeps={}",
          result.solve_seconds, result.mpo_seconds, result.seed_seconds,
          result.sweep_seconds, result.audit_seconds, result.retain_seconds,
          result.last_sweep_partition_io_seconds,
          result.native_sweep_mpi_seconds, result.last_sweep_stack_peak_bytes,
          result.controlled_peak_bytes, result.states.Bytes(), result.sweeps);
    }
    if constexpr (!scalar) {
      // The original response session and its private files have gone.
      DMRGResponseSession<T> reload(native, context, allocator, selected);
      const auto occ = ICMPSOccupation(integrals);
      const auto left = layout == MRCIMPSLayout::kBigSite ? 1UZ : ni;
      const auto right = layout == MRCIMPSLayout::kBigSite ? 1UZ : ne;
      const auto x =
          reload.LoadRetained(result.states, "mrci-ritz-0", occ, left, right);
      const auto y =
          reload.LoadRetained(result.states, "mrci-ritz-1", occ, left, right);
      EXPECT_EQ(result.roots.Data()[0].retained_bond_dimension,
                x->info->bond_dim);
      EXPECT_EQ(result.roots.Data()[1].retained_bond_dimension,
                y->info->bond_dim);
      context.Validate([&] {
        if (context.Rank() == 0) {
          using Term = DMRGNormTerm<block2::SGF, T>;
          const std::array terms{Term{nullptr, x, T{1}},
                                 Term{nullptr, y, T{1}}};
          std::array<T, 4> gram{};
          (void)DMRGProductNormInto<block2::SGF, T>(
              terms, x->info->basis, reload.ActiveHamiltonian()->opf->cg,
              allocator, nullptr, NDArray<T, 2>(gram, {2, 2}));
          EXPECT_LT(std::abs(gram[0] - T{1}), 1e-10);
          EXPECT_LT(std::abs(gram[3] - T{1}), 1e-10);
          EXPECT_LT(std::abs(gram[1]), 1e-10);
        }
      });
    }
#if defined(AUTOQC_USE_HDF5)
    if constexpr (!scalar) {
      if (layout == MRCIMPSLayout::kBigSite) {
        const bool shared_checkpoint = context.Size() > 1;
        ScratchSession checkpoint(
            context, allocator, scratch.string(), "mrci", "restart",
            {.scope = shared_checkpoint ? StorageScope::kShared
                                        : StorageScope::kSerial,
             .retention = ScratchRetention::kDelete,
             .shared_path = shared_checkpoint});
        {
          const auto path =
              MRCIMPSCheckpoint::Save(checkpoint, allocator, result.states);
          const auto loaded =
              MRCIMPSCheckpoint::Load(checkpoint, allocator, path.View());
          EXPECT_EQ(loaded.Roots(), result.states.Roots());
          EXPECT_EQ(loaded.Bytes(), result.states.Bytes());
          BasisHash stale;
          stale.Text("changed scientific frame");
          EXPECT_THROW(solve(&loaded, stale), ArrayError);
          const auto restarted = solve(&loaded);
          ASSERT_EQ(restarted.roots.Size(), result.roots.Size());
          for (auto r = 0UZ; r < result.roots.Size(); ++r) {
            const auto a = restarted.roots.Data()[r];
            const auto b = result.roots.Data()[r];
            EXPECT_NEAR(a.energy, b.energy, 1e-10);
            EXPECT_NEAR(a.cas_weight, b.cas_weight, 1e-9);
            EXPECT_NEAR(a.energy_q, b.energy_q, 1e-9);
            EXPECT_NEAR(a.energy_qr, b.energy_qr, 1e-9);
          }
        }
        checkpoint.Finish(true);
      }
    }
#endif
    for (auto root = 0UZ; root < 2; ++root) {
      std::ranges::fill(trial, T{});
      for (auto k = 0UZ; k < dim; ++k) {
        trial[sd[k]] = eigenvectors[k * dim + root];
      }
      std::ranges::fill(image, T{});
      system.ApplyHamiltonianAdd(trial, image);
      double full_residual = 0.;
      for (auto k = 0UZ; k < extent; ++k) {
        full_residual = std::hypot(
            full_residual, std::abs(image[k] - energies[root] * trial[k]));
      }
      EXPECT_GT(full_residual, 1e-3);
      for (auto k = 0UZ; k < extent; ++k) {
        if (!std::ranges::binary_search(system.cas_det_indices, k)) {
          trial[k] = 0.;
        }
      }
      double weight = 0.;
      T overlap{}, cas_energy{};
      std::ranges::fill(image, T{});
      system.ApplyHamiltonianAdd(trial, image);
      for (const auto k : system.cas_det_indices) {
        weight += std::norm(trial[k]);
        overlap +=
            ArrayConjugate(system.cas_states[reference_root][k]) * trial[k];
        cas_energy += ArrayConjugate(trial[k]) * image[k];
      }
      const auto relaxed = std::real(cas_energy) / weight;
      const auto delta = (1. - weight) * (energies[root] - relaxed);
      const auto& actual = result.roots.Data()[root];
      if (profile) {
        msg::println(
            "UC-MRCISD root={} residual={:.3e} leakage={:.3e} E_error={:.3e} "
            "Q_error={:.3e} Qr_error={:.3e}",
            root, actual.projected_residual, actual.occupation_leakage,
            std::abs(actual.energy - energies[root]),
            std::abs(actual.energy_q - energies[root] - delta),
            std::abs(actual.energy_qr - energies[root] - delta / weight));
      }
      EXPECT_NEAR(actual.energy, energies[root], 1e-10);
      EXPECT_LT(actual.projected_residual, 1e-8);
      EXPECT_LT(actual.occupation_leakage, 1e-10);
      EXPECT_NEAR(actual.cas_weight, weight, 1e-10);
      EXPECT_NEAR(actual.selected_weight, std::norm(overlap), 1e-10);
      EXPECT_NEAR(std::norm(result.reference_overlaps.Data()[root]),
                  std::norm(overlap), 1e-10);
      EXPECT_NEAR(actual.relaxed_cas_energy, relaxed, 1e-10);
      EXPECT_NEAR(actual.energy_q, energies[root] + delta, 1e-10);
      EXPECT_NEAR(actual.energy_qr, energies[root] + delta / weight, 1e-10);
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

TEST(MRCI, NativeProjectedSpinorRootsMatchDeterminants) {
  using T = std::complex<double>;
  constexpr auto rows = 6UZ, cols = 7UZ;
  std::array<T, rows * cols> panel{};
  panel[0] = {1., 2.};
  panel[3] = {2., -1.};
  panel[2 * rows] = {0., 3.};
  panel[2 * rows + 3] = {1., 0.};
  panel[rows + 1] = {1., -2.};
  panel[4 * rows + 1] = {2., 1.};
  panel[6 * rows + 2] = {0., 2.};
  Buffer<T> factor;
  const auto rank = DMRGFactorSparsePanel(std::span<const T>(panel), rows, cols,
                                          factor, SystemAllocator());
  ASSERT_EQ(rank, 4UZ);
  for (auto p = 0UZ; p < cols; ++p) {
    for (auto q = 0UZ; q < cols; ++q) {
      T reference{}, reduced{};
      for (auto r = 0UZ; r < rows; ++r) {
        reference += std::conj(panel[p * rows + r]) * panel[q * rows + r];
      }
      for (auto r = 0UZ; r < *rank; ++r) {
        reduced += std::conj(factor.Data()[p * *rank + r]) *
                   factor.Data()[q * *rank + r];
      }
      EXPECT_NEAR(std::abs(reference - reduced), 0., 1e-12);
    }
  }
  CheckProjectedRoots<std::complex<double>>(MRCIMPSLayout::kOrdinary);
}

TEST(MRCI, NativeProjectedScalarRootsMatchDeterminants) {
  const auto allocator = SystemAllocator();
  const std::array<double, 16> h{0., 5e-11};
  const std::array<double, 256> v{};
  auto inputs = ICMOIntegrals<double>::FromExplicitMO(
      {.n_active = 2, .n_external = 2, .n_active_electrons = 2}, 0.,
      NDArray<const double, 2>(h, {4, 4}),
      NDArray<const double, 4>(v, {4, 4, 4, 4}),
      ICIntegralDemand::kMRCISDNoEEEE, allocator);
  auto& sym = inputs.symmetry;
  sym.group = PointGroup::kC2;
  sym.irrep_count = 2;
  sym.dual_table[1] = 1;
  sym.mult_table[0][1] = sym.mult_table[1][0] = 1;
  sym.mo_irreps.Data()[1] = sym.mo_irreps.Data()[3] = 1;
  const auto frozen = ICMPSUnfoldInactive(inputs, allocator);
  const ICMPSNativeIntegrals input(
      inputs, frozen, [](auto, auto, auto, auto) { return 2e-10; });
  EXPECT_EQ(input.t(0, 1), 0.);
  EXPECT_EQ(input.v(2, 2, 2, 2), 2e-10);
  EXPECT_NO_THROW(input.Check());
  EXPECT_EQ(input.v(2, 2, 2, 3), 0.);
  EXPECT_THROW(input.Check(), ArrayError);
  CheckProjectedRoots<double>(MRCIMPSLayout::kOrdinary);
}

#ifdef _USE_BIG_SITE
TEST(MRCI, NativeBigSiteSpinorRootsMatchDeterminants) {
  CheckProjectedRoots<std::complex<double>>(MRCIMPSLayout::kBigSite);
  CheckProjectedRoots<std::complex<double>>(MRCIMPSLayout::kBigSite, 5);
  CheckProjectedRoots<std::complex<double>>(MRCIMPSLayout::kBigSite, 6);
}

TEST(MRCI, NativeBigSiteScalarRootsMatchDeterminants) {
  CheckProjectedRoots<double>(MRCIMPSLayout::kBigSite);
  CheckProjectedRoots<double>(MRCIMPSLayout::kBigSite, 6);
}
#endif

}  // namespace autoqc
