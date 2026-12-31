#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "ci/rdm_layout.hpp"
#include "ci/space.hpp"
#include "ic/caspt2_kernels.hpp"
#include "ic/effective.hpp"
#include "ic/equations.hpp"
#include "ic/integrals.hpp"
#include "ic/metric.hpp"
#include "ic/mps_integrals.hpp"
#include "ic/mrcisd_kernels.hpp"
#include "ic/nevpt2_kernels.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "icmr/l0_oracle.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry.hpp"
#include "wick/multireference.hpp"
#include "wick/packed.hpp"
#include "wick/program.hpp"

namespace autoqc {

TEST(ICMPS, FrozenOnlyHamiltonianAndAllSourcesMatchRawOperator) {
  const auto check = []<class System>(const System& sys) {
    constexpr bool spinor = std::same_as<System, L0SpinorSystem>;
    using T = std::conditional_t<spinor, std::complex<double>, double>;
    constexpr auto capacity = spinor ? 1UZ : 2UZ;
    const auto n = sys.dims.Total();
    const auto& eri = [&]() -> const auto& {
      if constexpr (spinor) {
        return sys.v_phys;
      } else {
        return sys.g_chem;
      }
    }();
    const auto allocator = SystemAllocator();
    auto integrals = ICMOIntegrals<T>::FromExplicitMO(
        sys.dims, sys.e_nuc, NDArray<const T, 2>(sys.h1, {n, n}),
        NDArray<const T, 4>(eri, {n, n, n, n}), ICIntegralDemand::kNEVPT2,
        allocator);
    const auto frozen = ICMPSUnfoldInactive(integrals, allocator);
    EXPECT_NEAR(frozen.constant, sys.e_nuc, 1e-13);
    for (auto p = 0UZ; p < sys.h1.size(); ++p) {
      EXPECT_LT(std::abs(frozen.one_body.Data()[p] - sys.h1[p]), 1e-13);
    }
    const auto& ket = sys.cas_states.front();
    const auto& space = sys.full_space;
    const auto ncore = capacity * sys.dims.n_inactive;
    const auto start_external = ncore + capacity * sys.dims.n_active;
    const auto core_mask = (1u << ncore) - 1;
    std::vector<T> raw(space.Dim());
    sys.ApplyHamiltonianAdd(ket, raw);
    // Sector order is independent of the production charge lookup.
    constexpr std::array cases{std::pair{ICSector::kCCVV, std::pair{2, 2}},
                               std::pair{ICSector::kCAVV, std::pair{1, 2}},
                               std::pair{ICSector::kCCAV, std::pair{2, 1}},
                               std::pair{ICSector::kAAVV, std::pair{0, 2}},
                               std::pair{ICSector::kCCAA, std::pair{2, 0}},
                               std::pair{ICSector::kCAAV, std::pair{1, 1}},
                               std::pair{ICSector::kAAAV, std::pair{0, 1}},
                               std::pair{ICSector::kCAAA, std::pair{1, 0}}};
    for (const auto& [sector, defects] : cases) {
      std::vector<T> source(space.Dim());
      ICMPSForEachSourceWord(
          integrals, frozen, sector,
          [&]<std::size_t k>(std::array<std::size_t, k> word, T value) {
            if constexpr (k == 2) {
              if constexpr (spinor) {
                space.ApplyStringAdd(ket, source, std::array{word[0]},
                                     std::array{word[1]}, value);
              } else {
                sys.ApplyEAdd(word[0], word[1], ket, source, value);
              }
            } else if constexpr (spinor) {
              space.ApplyStringAdd(ket, source, std::array{word[0], word[1]},
                                   std::array{word[3], word[2]}, value);
            } else {
              sys.ApplySmallE2Add(word[0], word[3], word[1], word[2], ket,
                                  source, 0.5 * value);
            }
          });
      double norm = 0.;
      for (auto j = 0UZ; j < source.size(); ++j) {
        const auto mask = space.dets[j];
        const auto h = as<int>(ncore) - std::popcount(mask & core_mask);
        const auto p = std::popcount(mask >> start_external);
        const auto expected = std::pair{h, p} == defects ? raw[j] : T{};
        EXPECT_LT(std::abs(source[j] - expected), 1e-12) << h << ',' << p;
        norm += std::norm(source[j]);
      }
      EXPECT_GT(norm, 1e-10);
    }
    constexpr auto i = MROrbitalDomain::kInactive;
    integrals.has_eri[ICMOIntegrals<T>::Block2Index(i, i, i, i)] = false;
    EXPECT_THROW(ICMPSUnfoldInactive(integrals, allocator), ArrayError);
  };
  check(L0ScalarSystem::CreateRandom(1, 2, 1, 1, 1));
  check(L0SpinorSystem::CreateRandom(2, 4, 2, 2));
}

// Helper: execute any generated ICMR WickContractionProgram Data with given
// ICMOIntegrals, ICReferenceRDM, and optional amplitude channels.
template <LapackScalar T, class Data>
static void ExecuteICMRProgram(const ICMOIntegrals<T>& ints,
                               const ICReferenceRDM<T>& rdm,
                               std::span<const NDArray<const T>> amplitudes,
                               Allocator allocator, std::size_t workspace_limit,
                               auto&& consume_outputs) {
  std::array<WickContractionInput<T, Data::kRank>, Data::kLeaves> leaves{};
  const auto active_space = ints.SpaceFor(MROrbitalDomain::kActive);
  for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
    const auto slot = Data::bindings[leaf];
    if (slot < 5) {
      leaves[leaf] = rdm.template BindRDMLeaf<Data::kRank>(slot, active_space);
    } else if (slot < 107) {
      leaves[leaf] = ints.template BindIntegralLeaf<Data::kRank>(slot);
    } else {
      const auto ch = slot - 107;
      ArrayRequire(ch < amplitudes.size(), ArrayErrorCode::kBounds);
      constexpr bool kSpinor = !std::same_as<T, double>;
      const auto& desc =
          kSpinor ? kICSpinorChannels[ch] : kICScalarChannels[ch];
      std::array<IndexSpace, 4> sp{};
      for (std::size_t k = 0; k < desc.arity; ++k) {
        sp[k] = ints.SpaceFor(desc.domains[k]);
      }
      leaves[leaf] = WickContractionInput<T, Data::kRank>::Dense(
          amplitudes[ch], std::span<const IndexSpace>(sp).first(desc.arity));
    }
  }
  const auto val_elems =
      WickContractionWorkspace<T, Data>::ValueElements(leaves);
  auto values =
      AllocateSolverBuffer<T>(allocator, std::max<std::size_t>(1, val_elems));
  WickContractionWorkspace<T, Data> ws(
      allocator, leaves, values.Span().first(val_elems), workspace_limit);
  auto scratch = AllocateSolverBuffer<T>(
      allocator, std::max<std::size_t>(1, ws.WorkspaceElements()));
  ws.Execute(scratch.Span().first(ws.WorkspaceElements()));
  consume_outputs(ws);
  // Compare the union of disjoint output DAGs to the same full oracle
  // checked by the caller, including a second use after rebinding.
  if constexpr (std::same_as<Data, ICSpinorMRCISDSigmaData> ||
                std::same_as<Data, ICScalarCASPT2OffDiagData>) {
    using Workspace = WickContractionWorkspace<T, Data>;
    typename Workspace::OutputMask covered{};
    const WickExecutionPolicy policy{};
    for (int rank = 0; rank < 3; ++rank) {
      const auto mask = Workspace::PartitionOutputs(leaves, rank, 3);
      const auto count = Workspace::ValueElements(
          leaves, {}, policy.min_pack_intermediate_elems, mask);
      EXPECT_LE(count, val_elems);
      auto memory = AllocateSolverBuffer<T>(allocator, count);
      auto part = std::allocate_shared<Workspace>(
          ResourceAllocator<Workspace>(allocator), allocator, leaves,
          memory.Span(), workspace_limit, policy,
          std::span<const typename Workspace::CanonicalSpec>{}, mask);
      ASSERT_LE(part->WorkspaceElements(), scratch.Size());
      part->Execute(scratch.Span());
      part->RebindLeaves(leaves);
      part->Execute(scratch.Span());
      for (auto i = 0UZ; i < mask.size(); ++i) {
        ASSERT_EQ(part->HasOutput(i), mask[i]);
        if (!mask[i]) {
          EXPECT_THROW((void)part->Output(i), ArrayError);
          continue;
        }
        EXPECT_FALSE(covered[i]);
        covered[i] = true;
        const auto actual = part->Output(i), expected = ws.Output(i);
        ASSERT_EQ(actual.Size(), expected.Size());
        for (auto j = 0UZ; j < actual.Size(); ++j) {
          ASSERT_LT(std::abs(actual.data()[j] - expected.data()[j]), 1e-12);
        }
      }
    }
    EXPECT_TRUE(std::ranges::all_of(covered, [](bool x) { return x; }));
    EXPECT_THROW((void)Workspace::PartitionOutputs(leaves, 2, 2), ArrayError);
  }
}

// ============================================================================
// 1. Metric Orthogonalization & Effective Hamiltonian Unit Tests
// ============================================================================

TEST(ICMRKernels, PlannedMOFrameMatchesEveryIntegralDemand) {
  using D = ICIntegralDemand;
  constexpr ICSpaceDimensions dims{1, 2, 3};
  constexpr std::array demands{D::kActiveOnly, D::kNEVPT2, D::kCASPT2,
                               D::kMRCISDNoEEEE, D::kMRCISDFull};
  constexpr std::array sizes{16UZ, 891UZ, 891UZ, 1215UZ, 1296UZ};
  constexpr std::array counts{1UZ, 72UZ, 72UZ, 80UZ, 81UZ};
  static_assert(ICRequiredBlocks(D::kNEVPT2).size() == 72);
  constexpr auto kInvalidDemand = std::bit_cast<D>(std::uint8_t{5});
  EXPECT_THROW((void)ICRequiredBlocks(kInvalidDemand), ArrayError);
  static_assert(ICPlanIntegrals<double>(dims, D::kMRCISDFull).Bytes() ==
                (4 * 36 + 14 + 1296) * sizeof(double) + 6);
  static_assert(ICPlanIntegrals<std::complex<double>>(dims, D::kActiveOnly)
                    .largest_block_bytes == 16 * sizeof(std::complex<double>));
  if constexpr (sizeof(std::size_t) >= 8) {
    EXPECT_EQ(ICPlanIntegrals<double>({0, 2, 100000}, D::kActiveOnly).eri_bytes,
              16 * sizeof(double));
    EXPECT_THROW((void)ICPlanIntegrals<double>({0, 2, 100000}, D::kMRCISDFull),
                 ArrayError);
  }
  EXPECT_THROW(
      (void)ICPlanIntegrals<double>({0, 1, kMaxAllocation}, D::kNEVPT2),
      ArrayError);
  std::array<double, 36> h{};
  std::array<double, 1296> g{};
  for (auto i = 0UZ; i < demands.size(); ++i) {
    const auto demand = demands[i];
    const auto plan = ICPlanIntegrals<double>(dims, demand);
    const auto blocks = ICRequiredBlocks(demand);
    EXPECT_EQ(blocks.size(), counts[std::to_underlying(demand)]);
    auto next = 0UZ;
    for (const auto& [id, p, q, r, s] : blocks) {
      EXPECT_GE(id, next);
      EXPECT_EQ(id, ICMOIntegrals<double>::Block2Index(p, q, r, s));
      EXPECT_TRUE(ICBlockRequired(demand, p, q, r, s));
      next = id + 1UZ;
    }
    EXPECT_EQ(plan.eri_bytes, sizes[i] * sizeof(double));
    const auto build = [&](Allocator allocator) {
      return ICMOIntegrals<double>::FromExplicitMO(
          dims, 0.0, NDArray<const double, 2>(h, {6, 6}),
          NDArray<const double, 4>(g, {6, 6, 6, 6}), demand, allocator);
    };
    BudgetAllocator exact(SystemAllocator(), plan.Bytes());
    {
      const auto frame = build(exact.GetAllocator());
      EXPECT_EQ(frame.demand, demand);
      EXPECT_EQ(exact.Stats().live_bytes, plan.Bytes());
    }
    EXPECT_EQ(exact.Stats().live_bytes, 0UZ);
    BudgetAllocator short_by_one(SystemAllocator(), plan.Bytes() - 1);
    EXPECT_THROW((void)build(short_by_one.GetAllocator()), std::bad_alloc);
    EXPECT_EQ(short_by_one.Stats().live_bytes, 0UZ);
  }
}

TEST(ICMRKernels, TransitionAdjointsPreserveEveryExactLayout) {
  const auto allocator = SystemAllocator();
  auto check = [&]<class T>(std::size_t active, std::size_t dimension) {
    ICReference<T> ref;
    ref.n_active = active;
    ref.n_states = 2;
    ref.n_act_elec = 4;
    ref.n_act_alpha = 2;
    ref.n_act_beta = 2;
    ref.ci_dim = dimension;
    ref.ci_vectors = AllocateSolverBuffer<T>(allocator, 2 * dimension);
    for (std::size_t i = 0; i < 2 * dimension; ++i) {
      const auto angle = as<double>(i + 1);
      if constexpr (std::same_as<T, double>) {
        ref.ci_vectors.Data()[i] = std::sin(angle);
      } else {
        ref.ci_vectors.Data()[i] = {std::sin(angle), std::cos(2 * angle)};
      }
    }
    const auto expected =
        ref.ComputeRDM(1, 0, 4, allocator, nullptr, ICRDMStorageLayout::kDense);
    for (const auto layout :
         {ICRDMStorageLayout::kDense, ICRDMStorageLayout::kPartialPacked,
          ICRDMStorageLayout::kFullPacked}) {
      auto rdm = ref.ComputeRDM(0, 1, 4, allocator, nullptr, layout);
      EXPECT_EQ(rdm.PayloadBytes(), ICRDMPairBytes<T>(active, 4, layout));
      EXPECT_LT(rdm.MaxPartialTraceError(4), 1e-10);
      const auto reverse = rdm.MakeAdjoint(allocator);
      EXPECT_EQ(reverse.layout, layout);
      const auto direct = ref.ComputeRDM(1, 0, 4, allocator, nullptr, layout);
      for (const auto member :
           {&ICReferenceRDM<T>::rdm0_buf, &ICReferenceRDM<T>::rdm1,
            &ICReferenceRDM<T>::rdm2, &ICReferenceRDM<T>::rdm3,
            &ICReferenceRDM<T>::rdm4}) {
        const auto x = (reverse.*member).Span(), y = (direct.*member).Span();
        ASSERT_EQ(x.size(), y.size());
        double error = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
          error = std::max(error, std::abs(x[i] - y[i]));
        }
        EXPECT_LT(error, 1e-10);
      }
      if constexpr (std::same_as<T, double>) {
        const auto lower = ref.ComputeRDM(0, 1, 3, allocator);
        rdm.rdm1.Data()[0] += 2e-12;
        rdm.CloseScalarParticleTraces(4);
        for (const auto member :
             {&ICReferenceRDM<T>::rdm1, &ICReferenceRDM<T>::rdm2,
              &ICReferenceRDM<T>::rdm3}) {
          const auto x = (rdm.*member).Span();
          const auto y = (lower.*member).Span();
          ASSERT_EQ(x.size(), y.size());
          for (auto i = 0UZ; i < x.size(); ++i) {
            EXPECT_NEAR(x[i], y[i], 1e-13);
          }
        }
        rdm.rdm3.Data()[0] += 1e-5;
        EXPECT_THROW(rdm.CloseScalarParticleTraces(4), ArrayError);
      }
      for (std::size_t k = 0; k <= 4; ++k) {
        const IndexSpace space{.identity = 1, .extent = active};
        const auto adj = rdm.template BindRDMLeaf<8>(k, space, true);
        const auto want = expected.template BindRDMLeaf<8>(k, space);
        std::array<std::size_t, 8> at{};
        double error = 0;
        // Sample repeated and distinct tuples in the logical space.
        for (std::size_t q = 0; q < 257; ++q) {
          for (std::size_t j = 0; j < 2 * k; ++j) {
            at[j] = (q / (j + 1) + j) % active;
          }
          const auto point = std::span(at).first(2 * k);
          error = std::max(error, std::abs(adj.Read(point) - want.Read(point)));
        }
        EXPECT_LT(error, 1e-10);
      }
    }
  };
  check.template operator()<double>(3, 9);
  check.template operator()<std::complex<double>>(5, 5);
  EXPECT_THROW((void)ICRDMPairBytes<double>(kMaxAllocation, 4,
                                            ICRDMStorageLayout::kDense),
               ArrayError);
}

TEST(ICMetric, RankRevealingExtendedRefinementAndNegativeEigenvalueGate) {
  BudgetAllocator budget(SystemAllocator(), 16UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();

  // Complex Hermitian metric with one exact zero mode and one tiny positive
  // mode
  using C = std::complex<double>;
  std::array<C, 9> m_data{
      C{2.0, 0.0},   C{0.5, 0.25}, C{2.0, 0.0},  C{0.5, -0.25}, C{1.5, 0.0},
      C{0.5, -0.25}, C{2.0, 0.0},  C{0.5, 0.25}, C{2.0, 0.0},
  };
  ICMetricOptions opts;
  opts.threshold = 1e-10;
  opts.refine_gram = true;
  const auto space = ICMetricSpace<C>::Build(
      NDArray<const C, 2>(m_data, {3, 3}), alloc, alloc, opts);
  EXPECT_EQ(space.RawDimension(), 3UZ);
  EXPECT_EQ(space.KeptDimension(), 2UZ);
  EXPECT_EQ(space.Diagnostics().dropped_dimension, 1UZ);
  EXPECT_LT(space.Diagnostics().raw_hermitian_defect, 1e-14);
  EXPECT_LT(space.Diagnostics().orthonormality_defect, 1e-14);

  // A small Hermitian defect needs a projected matrix. The second mode
  // survives truncation but makes a refinement trial likely.
  constexpr auto peak = ICMetricSpace<C>::PeakBytes(2);
  static_assert(ICMetricSpace<C>::PeakBytes(0) == 0);
  static_assert(peak > ICMetricSpace<C>::PeakBytes(2, false));
  BudgetAllocator limited(SystemAllocator(), peak);
  {
    const std::array<C, 4> near{C{1., 1e-15}, C{.3, .4}, C{.3, -.4},
                                C{.2500002}};
    const auto refined = ICMetricSpace<C>::Build(
        NDArray<const C, 2>(near, {2, 2}), limited.GetAllocator(),
        limited.GetAllocator(), opts);
    EXPECT_EQ(refined.KeptDimension(), 2UZ);
    EXPECT_LE(refined.Diagnostics().orthonormality_defect,
              opts.gram_refinement_tolerance);
    EXPECT_LE(limited.Stats().peak_bytes, peak);
  }
  EXPECT_EQ(limited.Stats().live_bytes, 0UZ);

  // Odd, strided complex columns must keep their accumulation order in a team.
  {
    constexpr auto rows = 35UZ, cols = 7UZ;
    std::array<C, rows * 2> x{};
    std::array<C, rows * 3> op{};
    std::array<C, cols * 3> y{};
    std::array<C, 2 * cols> serial{}, threaded{};
    for (auto i = 0UZ; i < x.size(); ++i) {
      x[i] = C(.25, as<double>(i) / 16);
    }
    for (auto i = 0UZ; i < op.size(); ++i) {
      op[i] = C(as<double>(i) / 32, .5);
    }
    for (auto i = 0UZ; i < y.size(); ++i) {
      y[i] = C(as<double>(i) / 8, -.125);
    }
    const auto a =
        NDArray<const C, 2>(x, {rows, 2}, {-2, 1}, (rows - 1) * 2).Conjugate();
    const NDArray<const C, 2> b(op, {rows, 3}), c(y, {3, cols});
    const NDArray<C, 2> out(threaded, {2, cols}, {1, 2});
    ICMetricExtendedCongruenceInto<C>(a, b, c, {serial, {2, cols}}, alloc);
    BudgetAllocator work(SystemAllocator(),
                         rows * 2 * sizeof(ICMetricExtendedScalar<C>));
    ICMetricExtendedCongruenceInto<C>(a, b, c, out, work.GetAllocator(), 2);
    EXPECT_EQ(work.Stats().live_bytes, 0UZ);
    EXPECT_LE(work.Stats().peak_bytes,
              rows * 2 * sizeof(ICMetricExtendedScalar<C>));
    for (auto i = 0UZ; i < serial.size(); ++i) {
      EXPECT_EQ(out.At({i / cols, i % cols}), serial[i]);
    }
    EXPECT_THROW(ICMetricExtendedCongruenceInto<C>(
                     a, b, c, (NDArray<C, 2>(y, {2, cols})), alloc, 2),
                 ArrayError);
  }

  // Null-space RHS check: vector orthogonal to null space [1, 0, -1] passes;
  // vector with component along [1, 0, -1] has nonzero null_rhs_norm.
  const std::array<C, 3> rhs_in_range{C{1.0, 0.2}, C{-0.5, 0.1}, C{1.0, 0.2}};
  EXPECT_LT(space.NullSpaceRhsNorm(NDArray<const C, 2>(rhs_in_range, {3, 1})),
            1e-13);
  const std::array<C, 3> rhs_bad{C{1.0, 0.0}, C{0.0, 0.0}, C{-1.0, 0.0}};
  EXPECT_GT(space.NullSpaceRhsNorm(NDArray<const C, 2>(rhs_bad, {3, 1})), 1.0);

  // A complex retained direction and 65 discarded modes exercise a tile tail.
  constexpr auto n = 72UZ;
  std::array<C, n * n> metric{};
  std::array<C, n * 6> sources{};
  metric[0] = 1.;
  metric[65] = C{0., -1.};
  metric[65 * n] = C{0., 1.};
  for (auto i = 65UZ; i < n; ++i) {
    metric[i * n + i] = 1.;
  }
  const auto tiled = ICMetricSpace<C>::Build(
      NDArray<const C, 2>(metric, {n, n}), alloc, alloc, opts);
  ASSERT_EQ(tiled.DroppedDimension(), 65UZ);
  const NDArray<const C, 2> rhs(sources, {n, 6});
  sources[5] = 2.;
  sources[65 * 6 + 5] = C{0., 2.};
  sources[6 + 5] = .5;
  double norm = 0.;
  EXPECT_NEAR(tiled.NullSpaceRhsNorm(rhs, &norm), .5, 1e-12);
  EXPECT_NEAR(norm, std::sqrt(8.25), 1e-12);
  EXPECT_NEAR(tiled.NullSpaceRhsNorm(rhs.Conjugate()), norm, 1e-12);

  // Same rank-one complex metric, with room for divide-and-conquer or
  // only linear QR scratch. No input/output aliases in either case.
  {
    constexpr auto order = 512UZ;
    auto storage = AllocateSolverBuffer<C>(alloc, order * order);
    std::ranges::fill(storage.Span(), C{});
    storage.Data()[0] = 1;
    storage.Data()[1] = C{0, -1};
    storage.Data()[order] = C{0, 1};
    storage.Data()[order + 1] = 1;
    const NDArray<const C, 2> v(storage.Span(), {order, order});
    constexpr auto bytes = ICMetricSpace<C>::PeakBytes(order, false);
    for (const auto capacity : {bytes, 1UZ << 20}) {
      BudgetAllocator work(SystemAllocator(), capacity);
      opts.refine_gram = false;
      const auto eigen =
          ICMetricSpace<C>::Build(v, alloc, work.GetAllocator(), opts);
      ASSERT_EQ(eigen.KeptDimension(), 1UZ);
      EXPECT_NEAR(eigen.Diagnostics().max_eigenvalue, 2., 1e-13);
      EXPECT_LT(eigen.Diagnostics().orthonormality_defect, 1e-13);
      EXPECT_EQ(work.Stats().live_bytes, 0UZ);
      EXPECT_LE(work.Stats().peak_bytes, capacity);
      EXPECT_EQ(work.Stats().peak_bytes > 1UZ << 20, capacity == bytes);
    }
  }

  // Negative eigenvalue beyond tolerance MUST throw (hard correctness gate!).
  std::array<double, 4> bad_m{1.0, 0.0, 0.0, -1e-4};
  EXPECT_THROW((void)ICMetricSpace<double>::Build(
                   NDArray<const double, 2>(bad_m, {2, 2}), alloc, alloc, opts),
               ArrayError);
}

TEST(ICEffective, HermitianAndNonHermitianBlochEigenSolver) {
  BudgetAllocator budget(SystemAllocator(), 16UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();

  using C = std::complex<double>;
  // Mildly non-Hermitian Bloch matrix with distinct real eigenvalues 1 and 3:
  //   H = [[2, 2], [0.5, 2]] -> eigenvalues 3, 1.
  std::array<C, 4> h_bloch{C{2.0, 0.0}, C{2.0, 0.0}, C{0.5, 0.0}, C{2.0, 0.0}};
  std::array<double, 2> energies{};
  std::array<C, 2> ceigs{};
  std::array<C, 4> hvecs{}, lvecs{}, rvecs{};
  ICEffectiveOptions opts;
  opts.mode = ICEffectiveMode::kNonHermitian;
  const auto rep = SolveEffectiveHamiltonianInto<C>(
      NDArray<const C, 2>(h_bloch, {2, 2}), NDArray<double, 1>(energies, {2}),
      NDArray<C, 1>(ceigs, {2}), NDArray<C, 2>(hvecs, {2, 2}),
      NDArray<C, 2>(lvecs, {2, 2}), NDArray<C, 2>(rvecs, {2, 2}), alloc, opts);
  ASSERT_EQ(rep.dimension, 2UZ);
  EXPECT_NEAR(energies[0], 1.0, 1e-13);
  EXPECT_NEAR(energies[1], 3.0, 1e-13);
  EXPECT_LT(rep.max_imaginary_eigenvalue, 1e-14);
  EXPECT_LT(rep.biorthogonality_defect, 1e-13);
  EXPECT_LT(rep.right_residual, 1e-13);
  EXPECT_LT(rep.left_residual, 1e-13);

  const std::array<C, 4> rotated{C{2}, C{0, 2}, C{0, -.5}, C{2}};
  const NDArray<const C, 2> complex_h(rotated, {2, 2});
  const NDArray<C, 2> left(lvecs, {2, 2}), right(rvecs, {2, 2});
  const auto before = budget.Stats().allocations;
  EXPECT_THROW((void)SolveEffectiveHamiltonianInto<C>(
                   complex_h, NDArray<double, 1>(energies, {2}), {}, {}, left,
                   left, alloc, opts),
               ArrayError);
  EXPECT_EQ(budget.Stats().allocations, before);
  const auto complex_report = SolveEffectiveHamiltonianInto<C>(
      complex_h, NDArray<double, 1>(energies, {2}), {}, {}, left, right, alloc,
      opts);
  EXPECT_NEAR(energies[0], 1., 1e-13);
  EXPECT_NEAR(energies[1], 3., 1e-13);
  EXPECT_LT(complex_report.left_residual, 1e-13);
  EXPECT_LT(complex_report.right_residual, 1e-13);
  for (auto i = 0UZ; i < 2; ++i) {
    for (auto j = 0UZ; j < 2; ++j) {
      EXPECT_LT(std::abs(std::conj(left.At({0, i})) * right.At({0, j}) +
                         std::conj(left.At({1, i})) * right.At({1, j}) -
                         C{i == j ? 1. : 0.}),
                1e-13);
    }
  }

  // Complex-conjugate eigenvalue pair triggers diagnostic / error gate.
  std::array<C, 4> h_cplx{C{0.0, 0.0}, C{1.0, 0.0}, C{-1.0, 0.0}, C{0.0, 0.0}};
  EXPECT_THROW((void)SolveEffectiveHamiltonianInto<C>(
                   NDArray<const C, 2>(h_cplx, {2, 2}),
                   NDArray<double, 1>(energies, {2}), NDArray<C, 1>(ceigs, {2}),
                   NDArray<C, 2>(hvecs, {2, 2}), NDArray<C, 2>(lvecs, {2, 2}),
                   NDArray<C, 2>(rvecs, {2, 2}), alloc, opts),
               ArrayError);

  const std::array<C, 4> defective{C{1.0}, C{1.0}, C{}, C{1.0}};
  const auto saved_energies = energies;
  const auto saved_ceigs = ceigs;
  const auto saved_left = lvecs;
  const auto saved_right = rvecs;
  EXPECT_THROW((void)SolveEffectiveHamiltonianInto<C>(
                   NDArray<const C, 2>(defective, {2, 2}),
                   NDArray<double, 1>(energies, {2}), NDArray<C, 1>(ceigs, {2}),
                   {}, NDArray<C, 2>(lvecs, {2, 2}),
                   NDArray<C, 2>(rvecs, {2, 2}), alloc, opts),
               ArrayError);
  EXPECT_EQ(energies, saved_energies);
  EXPECT_EQ(ceigs, saved_ceigs);
  EXPECT_EQ(lvecs, saved_left);
  EXPECT_EQ(rvecs, saved_right);
}

// ============================================================================
// 2. Generated Complex Spinor ICMR Wick Kernels vs L0 Oracle (Packed RDMs!)
// ============================================================================

TEST(ICMRKernels, SpinorActiveMetricDyallFockRHSAndCASPT2OffDiagMatchL0) {
  // Complex Hermitian spinor system: n_I=2, n_A=4, n_E=2, N_act=2
  // All 8 sectors and all 17 active blocks are non-trivial!
  const auto sys = L0SpinorSystem::CreateRandom(2, 4, 2, 2, 0x2468ACE1ULL);
  const auto n = sys.dims.Total();
  const auto n_i = sys.dims.n_inactive;
  const auto n_a = sys.dims.n_active;

  BudgetAllocator budget(SystemAllocator(), 128UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();
  auto ints = ICMOIntegrals<std::complex<double>>::FromExplicitMO(
      sys.dims, sys.e_nuc,
      NDArray<const std::complex<double>, 2>(sys.h1, {n, n}),
      NDArray<const std::complex<double>, 4>(sys.v_phys, {n, n, n, n}),
      ICIntegralDemand::kMRCISDFull, alloc);

  // Build ICReference with 2 CAS eigenstates AND test a 2x2 complex unitary
  // rotated non-eigenstate reference!
  const CIDeterminantSpace sp(n_a, sys.n_act_elec, alloc, kMaxAllocation);
  auto extract_cas = [&](std::span<const std::complex<double>> full_vec) {
    std::vector<std::complex<double>> out(sp.Dimension(),
                                          std::complex<double>{});
    for (std::size_t idx = 0; idx < sys.cas_det_indices.size(); ++idx) {
      const auto mask = sys.full_space.dets[sys.cas_det_indices[idx]];
      CIDeterminantSpace::Word word = 0;
      for (std::size_t p = 0; p < n_a; ++p) {
        if ((mask & (1u << (n_i + p))) != 0u) {
          word |= (CIDeterminantSpace::Word{1} << p);
        }
      }
      const std::array bits{word};
      out[sp.RankOccupation(bits)] = full_vec[sys.cas_det_indices[idx]];
    }
    return out;
  };

  ICReference<std::complex<double>> ref;
  ref.n_active = n_a;
  ref.n_act_elec = sys.n_act_elec;
  ref.n_states = 2;
  ref.ci_dim = sp.Dimension();
  ref.sa_weights = AllocateSolverBuffer<double>(alloc, 2);
  ref.sa_weights.Span()[0] = 0.5;
  ref.sa_weights.Span()[1] = 0.5;
  ref.ci_vectors =
      AllocateSolverBuffer<std::complex<double>>(alloc, 2 * ref.ci_dim);
  const auto c0 = extract_cas(sys.cas_states[0]);
  const auto c1 = extract_cas(sys.cas_states[1]);
  std::ranges::copy(c0, ref.ci_vectors.Span().begin());
  std::ranges::copy(c1, ref.ci_vectors.Span().subspan(ref.ci_dim).begin());
  ref.PopulateReferenceHamiltonian(ints, alloc);

  EXPECT_NEAR(ref.cas_energies.Span()[0], sys.cas_energies[0], 1e-12);
  EXPECT_NEAR(ref.cas_energies.Span()[1], sys.cas_energies[1], 1e-12);

  // Rotate states by a genuine complex 2x2 unitary matrix so H_ref is NOT
  // diagonal
  using C = std::complex<double>;
  const double th = 0.43;
  const C ph = std::exp(C{0.0, 0.71});
  const std::array<C, 4> u_rot{C{std::cos(th), 0.0},
                               -std::conj(ph) * std::sin(th), ph * std::sin(th),
                               C{std::cos(th), 0.0}};
  const auto rot_ref =
      ref.RotateStates(NDArray<const C, 2>(u_rot, {2, 2}), ints, alloc);

  // Build matching rotated full-space states in L0 oracle
  std::array<std::vector<C>, 2> l0_rot;
  for (std::size_t j = 0; j < 2; ++j) {
    l0_rot[j].assign(sys.full_space.Dim(), C{});
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t d = 0; d < sys.full_space.Dim(); ++d) {
        l0_rot[j][d] += u_rot[i * 2 + j] * sys.cas_states[i][d];
      }
    }
  }

  // Update generalized Fock with state-0 RDM1
  const auto rdm00 = rot_ref.ComputeRDM(0, 0, 4, alloc);
  const auto rdm01 = rot_ref.ComputeRDM(0, 1, 4, alloc);
  EXPECT_LT(rdm00.MaxPartialTraceError(sys.n_act_elec), 1e-12);
  ints.UpdateFock(NDArray<const C, 2>(rdm00.rdm1.Span(), {n_a, n_a}), alloc);
  const auto l0_fock = sys.ComputeFock(
      std::span<const C>(rdm00.rdm1.Span().data(), rdm00.rdm1.Size()));

  // A. Check ALL 17 spinor active blocks for Metric, Dyall, and ActiveFock
  //    on BOTH diagonal (0,0) and off-diagonal transition (0,1) rotated states!
  auto check_active = [&]<class Data, class Meta>(
                          ICActiveKernelKind kind, const ICReferenceRDM<C>& rdm,
                          std::span<const C> l0_bra, std::span<const C> l0_ket,
                          const char* label) {
    ExecuteICMRProgram<C, Data>(
        ints, rdm, {}, alloc, 32UZ * 1024 * 1024, [&](const auto& ws) {
          for (std::size_t blk = 0; blk < kICSpinorActiveBlockCount; ++blk) {
            const auto expected =
                sys.ComputeActiveBlock(blk, kind, l0_bra, l0_ket, l0_fock);
            const auto out_slot = Meta::kOutputIndex[blk];
            double max_err = 0.0;
            if (out_slot == Meta::kEmptyOutput) {
              for (const auto& v : expected) {
                max_err = std::max(max_err, std::abs(v));
              }
            } else {
              const auto view = ws.Output(out_slot);
              ASSERT_EQ(view.Size(), expected.size())
                  << label << " blk=" << kICSpinorActiveBlocks[blk].name;
              for (std::size_t i = 0; i < expected.size(); ++i) {
                max_err = std::max(
                    max_err,
                    std::abs(view.Read(view.LinearOffset(i)) - expected[i]));
              }
            }
            EXPECT_LT(max_err, 1e-11)
                << label << " blk=" << kICSpinorActiveBlocks[blk].name;
          }
        });
  };

  check_active.template
  operator()<ICSpinorActiveMetricData, ICSpinorActiveMetricMeta>(
      ICActiveKernelKind::kMetric, rdm00, l0_rot[0], l0_rot[0], "Metric(0,0)");
  check_active.template
  operator()<ICSpinorActiveMetricData, ICSpinorActiveMetricMeta>(
      ICActiveKernelKind::kMetric, rdm01, l0_rot[0], l0_rot[1], "Metric(0,1)");
  check_active.template
  operator()<ICSpinorActiveDyallData, ICSpinorActiveDyallMeta>(
      ICActiveKernelKind::kDyall, rdm00, l0_rot[0], l0_rot[0], "Dyall(0,0)");
  check_active.template
  operator()<ICSpinorActiveDyallData, ICSpinorActiveDyallMeta>(
      ICActiveKernelKind::kDyall, rdm01, l0_rot[0], l0_rot[1], "Dyall(0,1)");
  check_active
      .template operator()<ICSpinorActiveFockData, ICSpinorActiveFockMeta>(
          ICActiveKernelKind::kActiveFock, rdm00, l0_rot[0], l0_rot[0],
          "ActiveFock(0,0)");
  check_active
      .template operator()<ICSpinorActiveFockData, ICSpinorActiveFockMeta>(
          ICActiveKernelKind::kActiveFock, rdm01, l0_rot[0], l0_rot[1],
          "ActiveFock(0,1)");

  // B. Check ALL 11 spinor RHS channels on rotated states (0,0) and (0,1)
  auto check_rhs = [&](const ICReferenceRDM<C>& rdm, std::span<const C> l0_bra,
                       std::span<const C> l0_ket, const char* label) {
    ExecuteICMRProgram<C, ICSpinorRHSData>(
        ints, rdm, {}, alloc, 32UZ * 1024 * 1024, [&](const auto& ws) {
          for (std::size_t ch = 0; ch < kICSpinorChannelCount; ++ch) {
            const auto expected = sys.ComputeRHSChannel(ch, l0_bra, l0_ket);
            const auto out_slot = ICSpinorRHSMeta::kOutputIndex[ch];
            ASSERT_NE(out_slot, ICSpinorRHSMeta::kEmptyOutput);
            const auto view = ws.Output(out_slot);
            ASSERT_EQ(view.Size(), expected.size());
            double max_err = 0.0;
            for (std::size_t i = 0; i < expected.size(); ++i) {
              max_err = std::max(
                  max_err,
                  std::abs(view.Read(view.LinearOffset(i)) - expected[i]));
            }
            EXPECT_LT(max_err, 1e-11)
                << label << " ch=" << kICSpinorChannels[ch].name;
          }
        });
  };
  check_rhs(rdm00, l0_rot[0], l0_rot[0], "RHS(0,0)");
  check_rhs(rdm01, l0_rot[0], l0_rot[1], "RHS(0,1)");

  // C. Check ALL 11 spinor CASPT2 Off-Diagonal Full-Fock Action channels and
  //    MRCISD Sigma (core + EEEE + H_act_comm + S*(H_ref-E_closed)) against
  //    direct Hilbert-space action on a random complex trial amplitude vector!
  std::array<Buffer<C>, kICSpinorChannelCount> amp_bufs;
  std::array<std::array<std::size_t, 4>, kICSpinorChannelCount> amp_shapes{};
  std::array<std::array<std::ptrdiff_t, 4>, kICSpinorChannelCount>
      amp_strides{};
  std::vector<NDArray<const C>> amp_views;
  amp_views.reserve(kICSpinorChannelCount);
  std::vector<C> trial_ket(sys.full_space.Dim(), C{});
  std::uint64_t rng = 0xCAFEBABE12345678ULL;
  auto next_c = [&]() -> C {
    auto r = [&]() {
      rng ^= rng << 13;
      rng ^= rng >> 7;
      rng ^= rng << 17;
      return (as<double>(rng & 0xFFFFFFFFULL) / as<double>(0xFFFFFFFFULL) -
              0.5);
    };
    return C{r(), r()};
  };

  for (std::size_t ch = 0; ch < kICSpinorChannelCount; ++ch) {
    const auto& cd = kICSpinorChannels[ch];
    auto& shape = amp_shapes[ch];
    auto& strides = amp_strides[ch];
    shape = {1, 1, 1, 1};
    std::size_t sz = 1;
    for (std::size_t k = 0; k < cd.arity; ++k) {
      shape[k] = ints.DomainExtent(cd.domains[k]);
      sz *= shape[k];
    }
    std::ptrdiff_t st = 1;
    for (std::size_t k = cd.arity; k-- > 0;) {
      strides[k] = st;
      st *= as<std::ptrdiff_t>(shape[k]);
    }
    amp_bufs[ch] = AllocateSolverBuffer<C>(alloc, sz);
    for (std::size_t lin = 0; lin < sz; ++lin) {
      const C tval = next_c();
      amp_bufs[ch].Span()[lin] = tval;
      std::vector<std::size_t> coords(cd.arity, 0);
      std::size_t rem = lin;
      for (std::size_t k = cd.arity; k-- > 0;) {
        coords[k] = rem % shape[k];
        rem /= shape[k];
      }
      const auto vec = sys.ApplyChannel(ch, coords, l0_rot[0]);
      for (std::size_t d = 0; d < trial_ket.size(); ++d) {
        trial_ket[d] += tval * vec[d];
      }
    }
    amp_views.emplace_back(
        amp_bufs[ch].Span(),
        std::span<const std::size_t>(shape).first(cd.arity),
        std::span<const std::ptrdiff_t>(strides).first(cd.arity));
  }

  // Off-diagonal Fock in Hilbert space: F_off = F - diag_blocks(F)
  std::vector<C> f_off_mat(n * n, C{});
  auto dom_of_orb = [&](std::size_t p) {
    return p < n_i ? 0 : (p < n_i + n_a ? 1 : 2);
  };
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      if (dom_of_orb(p) != dom_of_orb(q)) {
        f_off_mat[p * n + q] = l0_fock[p * n + q];
      }
    }
  }

  std::vector<C> f_off_trial(sys.full_space.Dim(), C{});
  sys.full_space.ApplyOneBodyAdd(trial_ket, f_off_trial, n, f_off_mat);

  ExecuteICMRProgram<C, ICSpinorCASPT2OffDiagData>(
      ints, rdm00, amp_views, alloc, 32UZ * 1024 * 1024, [&](const auto& ws) {
        for (std::size_t ch = 0; ch < kICSpinorChannelCount; ++ch) {
          const auto& cd = kICSpinorChannels[ch];
          const auto out_slot = ICSpinorCASPT2OffDiagMeta::kOutputIndex[ch];
          ASSERT_NE(out_slot, ICSpinorCASPT2OffDiagMeta::kEmptyOutput);
          const auto view = ws.Output(out_slot);
          std::array<std::size_t, 4> shape{1, 1, 1, 1};
          for (std::size_t k = 0; k < cd.arity; ++k) {
            shape[k] = ints.DomainExtent(cd.domains[k]);
          }
          double max_err = 0.0;
          for (std::size_t lin = 0; lin < view.Size(); ++lin) {
            std::vector<std::size_t> coords(cd.arity, 0);
            std::size_t rem = lin;
            for (std::size_t k = cd.arity; k-- > 0;) {
              coords[k] = rem % shape[k];
              rem /= shape[k];
            }
            const auto bra_vec = sys.ApplyChannel(ch, coords, l0_rot[0]);
            const C expected = L0DeterminantSpace::Inner(bra_vec, f_off_trial);
            const C actual = view.Read(view.LinearOffset(lin));
            max_err = std::max(max_err, std::abs(actual - expected));
          }
          EXPECT_LT(max_err, 1e-11)
              << "CASPT2OffDiag ch=" << kICSpinorChannels[ch].name;
        }
      });

  // Check MRCISD full sigma on an exact CAS eigenstate |Psi_0>:
  //   <Psi_0 | O_ch† (H - E_closed) sum_{ch'} O_{ch'} t_{ch'} | Psi_0>
  //   == SigmaCore[ch] + EEEE[ch] + (H_act_comm_diag * t)[ch]
  //      + (E_CAS - E_closed) * (S_diag * t)[ch]!
  // Let's verify on eigenstate 0 (where H_act |Psi_0> = (E_0 - E_closed)
  // |Psi_0>).
  const auto rdm_eig0 = ref.ComputeRDM(0, 0, 4, alloc);
  std::vector<C> eig_trial(sys.full_space.Dim(), C{});
  for (std::size_t ch = 0; ch < kICSpinorChannelCount; ++ch) {
    const auto& cd = kICSpinorChannels[ch];
    std::array<std::size_t, 4> shape{1, 1, 1, 1};
    std::size_t sz = 1;
    for (std::size_t k = 0; k < cd.arity; ++k) {
      shape[k] = ints.DomainExtent(cd.domains[k]);
      sz *= shape[k];
    }
    for (std::size_t lin = 0; lin < sz; ++lin) {
      std::vector<std::size_t> coords(cd.arity, 0);
      std::size_t rem = lin;
      for (std::size_t k = cd.arity; k-- > 0;) {
        coords[k] = rem % shape[k];
        rem /= shape[k];
      }
      const auto vec = sys.ApplyChannel(ch, coords, sys.cas_states[0]);
      const C tval = amp_bufs[ch].Span()[lin];
      for (std::size_t d = 0; d < eig_trial.size(); ++d) {
        eig_trial[d] += tval * vec[d];
      }
    }
  }
  // Compute full (H - E_closed) |eig_trial> minus H_act_diag |eig_trial>
  // by verifying CoreNoEEEE + EEEE directly equals <bra| (H - E_closed -
  // H_act_diag) |ket>!
  std::vector<C> h_eig_trial(sys.full_space.Dim(), C{});
  sys.ApplyHamiltonianAdd(eig_trial, h_eig_trial, true);
  for (std::size_t d = 0; d < h_eig_trial.size(); ++d) {
    h_eig_trial[d] -= sys.e_closed * eig_trial[d];
  }
  // Subtract H_act |eig_trial> ONLY on same-sector components: even simpler,
  // build H_act |eig_trial> and note H_act preserves (dN_I, dN_A, dN_E) so
  // <O_ch | H_act | O_ch'> is ZERO for ch, ch' in different sectors!
  // Wait: THAT'S AMAZING! H_act is strictly sector-diagonal!
  // So <(H - E_closed) - H_act> = CoreNoEEEE + EEEE for EVERY channel!
  std::vector<C> h_act_eig_trial(sys.full_space.Dim(), C{});
  for (std::size_t u = 0; u < n_a; ++u) {
    for (std::size_t w = 0; w < n_a; ++w) {
      const C val = sys.f_core[(n_i + u) * n + (n_i + w)];
      if (val != C{}) {
        const std::array c{n_i + u}, a{n_i + w};
        sys.full_space.ApplyStringAdd(eig_trial, h_act_eig_trial, c, a, val);
      }
    }
  }
  for (std::size_t u = 0; u < n_a; ++u) {
    for (std::size_t w = 0; w < n_a; ++w) {
      if (u != w) {
        for (std::size_t x = 0; x < n_a; ++x) {
          for (std::size_t y = 0; y < n_a; ++y) {
            if (x != y) {
              const C val =
                  sys.v_phys[(((n_i + u) * n + (n_i + w)) * n + (n_i + x)) * n +
                             (n_i + y)];
              if (val != C{}) {
                const std::array c{n_i + u, n_i + w}, a{n_i + x, n_i + y};
                sys.full_space.ApplyStringAdd(eig_trial, h_act_eig_trial, c, a,
                                              C{0.25} * val);
              }
            }
          }
        }
      }
    }
  }
  std::vector<C> diff_ket(sys.full_space.Dim(), C{});
  for (std::size_t d = 0; d < diff_ket.size(); ++d) {
    diff_ket[d] = h_eig_trial[d] - h_act_eig_trial[d];
  }

  std::array<std::vector<C>, kICSpinorChannelCount> sigma_sum;
  ExecuteICMRProgram<C, ICSpinorMRCISDSigmaData>(
      ints, rdm_eig0, amp_views, alloc, 64UZ * 1024 * 1024,
      [&](const auto& ws) {
        for (std::size_t ch = 0; ch < kICSpinorChannelCount; ++ch) {
          const auto out_slot = ICSpinorMRCISDSigmaMeta::kOutputIndex[ch];
          ASSERT_NE(out_slot, ICSpinorMRCISDSigmaMeta::kEmptyOutput);
          const auto view = ws.Output(out_slot);
          sigma_sum[ch].resize(view.Size());
          for (std::size_t i = 0; i < view.Size(); ++i) {
            sigma_sum[ch][i] = view.Read(view.LinearOffset(i));
          }
        }
      });
  ExecuteICMRProgram<C, ICSpinorMRCISDEEEEData>(
      ints, rdm_eig0, amp_views, alloc, 64UZ * 1024 * 1024,
      [&](const auto& ws) {
        for (std::size_t ch = 0; ch < 4; ++ch) {
          const auto out_slot = ICSpinorMRCISDEEEEMeta::kOutputIndex[ch];
          if (out_slot == ICSpinorMRCISDEEEEMeta::kEmptyOutput) {
            continue;
          }
          const auto view = ws.Output(out_slot);
          ASSERT_EQ(view.Size(), sigma_sum[ch].size());
          for (std::size_t i = 0; i < view.Size(); ++i) {
            sigma_sum[ch][i] += view.Read(view.LinearOffset(i));
          }
        }
      });
  for (std::size_t ch = 0; ch < kICSpinorChannelCount; ++ch) {
    const auto& cd = kICSpinorChannels[ch];
    std::array<std::size_t, 4> shape{1, 1, 1, 1};
    for (std::size_t k = 0; k < cd.arity; ++k) {
      shape[k] = ints.DomainExtent(cd.domains[k]);
    }
    double max_err = 0.0;
    for (std::size_t lin = 0; lin < sigma_sum[ch].size(); ++lin) {
      std::vector<std::size_t> coords(cd.arity, 0);
      std::size_t rem = lin;
      for (std::size_t k = cd.arity; k-- > 0;) {
        coords[k] = rem % shape[k];
        rem /= shape[k];
      }
      const auto bra_vec = sys.ApplyChannel(ch, coords, sys.cas_states[0]);
      const C expected = L0DeterminantSpace::Inner(bra_vec, diff_ket);
      max_err = std::max(max_err, std::abs(sigma_sum[ch][lin] - expected));
    }
    EXPECT_LT(max_err, 1e-11)
        << "Spinor MRCISD Sigma ch=" << kICSpinorChannels[ch].name;
  }
}

// ============================================================================
// 3. Generated Scalar Spin-Free ICMR Wick Kernels vs L0 Oracle
// ============================================================================

TEST(ICMRKernels, ScalarRHSAndCASPT2OffDiagAndMRCISDSigmaMatchL0) {
  // Real spatial system: n_I=2, n_A=2, n_E=2 (12 spin-orbitals), N_act=(1a, 1b)
  const auto sys = L0ScalarSystem::CreateRandom(2, 2, 2, 1, 1, 0x11223344ULL);
  const auto n = sys.dims.Total();
  const auto n_i = sys.dims.n_inactive;
  const auto n_a = sys.dims.n_active;

  BudgetAllocator budget(SystemAllocator(), 128UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();
  auto ints = ICMOIntegrals<double>::FromExplicitMO(
      sys.dims, sys.e_nuc, NDArray<const double, 2>(sys.h1, {n, n}),
      NDArray<const double, 4>(sys.g_chem, {n, n, n, n}),
      ICIntegralDemand::kMRCISDFull, alloc);

  // Build ICReferenceRDM directly from L0 canonical RDMs for state 0
  ICReferenceRDM<double> rdm00;
  rdm00.n_active = n_a;
  rdm00.max_rank = 4;
  rdm00.rdm0 = 1.0;
  rdm00.rdm0_buf = AllocateSolverBuffer<double>(alloc, 1);
  rdm00.rdm0_buf.Span()[0] = 1.0;
  auto copy_rdm = [&](std::size_t rank) {
    const auto v =
        sys.ComputeCanonicalRDM(rank, sys.cas_states[0], sys.cas_states[0]);
    auto buf = AllocateSolverBuffer<double>(alloc, v.size());
    std::ranges::copy(v, buf.Span().begin());
    return buf;
  };
  rdm00.rdm1 = copy_rdm(1);
  rdm00.rdm2 = copy_rdm(2);
  rdm00.rdm3 = copy_rdm(3);
  rdm00.rdm4 = copy_rdm(4);
  EXPECT_LT(rdm00.MaxPartialTraceError(2), 1e-12);

  ints.UpdateFock(NDArray<const double, 2>(rdm00.rdm1.Span(), {n_a, n_a}),
                  alloc);
  const auto l0_fock = sys.ComputeFock(
      std::span<const double>(rdm00.rdm1.Span().data(), rdm00.rdm1.Size()));

  // A. Scalar RHS (all 12 channels)
  ExecuteICMRProgram<double, ICScalarRHSData>(
      ints, rdm00, {}, alloc, 32UZ * 1024 * 1024, [&](const auto& ws) {
        for (std::size_t ch = 0; ch < kICScalarChannelCount; ++ch) {
          const auto expected =
              sys.ComputeRHSChannel(ch, sys.cas_states[0], sys.cas_states[0]);
          const auto out_slot = ICScalarRHSMeta::kOutputIndex[ch];
          ASSERT_NE(out_slot, ICScalarRHSMeta::kEmptyOutput);
          const auto view = ws.Output(out_slot);
          ASSERT_EQ(view.Size(), expected.size());
          double max_err = 0.0;
          for (std::size_t i = 0; i < expected.size(); ++i) {
            max_err = std::max(
                max_err,
                std::abs(view.Read(view.LinearOffset(i)) - expected[i]));
          }
          EXPECT_LT(max_err, 1e-11)
              << "Scalar RHS ch=" << kICScalarChannels[ch].name;
        }
      });

  // B. Scalar CASPT2 Off-Diagonal Full-Fock Action & MRCISD Sigma
  std::array<Buffer<double>, kICScalarChannelCount> amp_bufs;
  std::array<std::array<std::size_t, 4>, kICScalarChannelCount> amp_shapes{};
  std::array<std::array<std::ptrdiff_t, 4>, kICScalarChannelCount>
      amp_strides{};
  std::vector<NDArray<const double>> amp_views;
  amp_views.reserve(kICScalarChannelCount);
  std::vector<double> trial_ket(sys.full_space.Dim(), 0.0);
  std::uint64_t rng = 0xDEADBEEF87654321ULL;
  auto next_r = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (as<double>(rng & 0xFFFFFFFFULL) / as<double>(0xFFFFFFFFULL) - 0.5);
  };
  for (std::size_t ch = 0; ch < kICScalarChannelCount; ++ch) {
    const auto& cd = kICScalarChannels[ch];
    auto& shape = amp_shapes[ch];
    auto& strides = amp_strides[ch];
    shape = {1, 1, 1, 1};
    std::size_t sz = 1;
    for (std::size_t k = 0; k < cd.arity; ++k) {
      shape[k] = ints.DomainExtent(cd.domains[k]);
      sz *= shape[k];
    }
    std::ptrdiff_t st = 1;
    for (std::size_t k = cd.arity; k-- > 0;) {
      strides[k] = st;
      st *= as<std::ptrdiff_t>(shape[k]);
    }
    amp_bufs[ch] = AllocateSolverBuffer<double>(alloc, sz);
    for (std::size_t lin = 0; lin < sz; ++lin) {
      const double tval = next_r();
      amp_bufs[ch].Span()[lin] = tval;
      std::vector<std::size_t> coords(cd.arity, 0);
      std::size_t rem = lin;
      for (std::size_t k = cd.arity; k-- > 0;) {
        coords[k] = rem % shape[k];
        rem /= shape[k];
      }
      const auto vec = sys.ApplyChannel(ch, coords, sys.cas_states[0]);
      for (std::size_t d = 0; d < trial_ket.size(); ++d) {
        trial_ket[d] += tval * vec[d];
      }
    }
    amp_views.emplace_back(
        amp_bufs[ch].Span(),
        std::span<const std::size_t>(shape).first(cd.arity),
        std::span<const std::ptrdiff_t>(strides).first(cd.arity));
  }

  auto dom_of_orb = [&](std::size_t p) {
    return p < n_i ? 0 : (p < n_i + n_a ? 1 : 2);
  };
  std::vector<double> f_off_trial(sys.full_space.Dim(), 0.0);
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      if (dom_of_orb(p) != dom_of_orb(q)) {
        sys.ApplyEAdd(p, q, trial_ket, f_off_trial, l0_fock[p * n + q]);
      }
    }
  }

  ExecuteICMRProgram<double, ICScalarCASPT2OffDiagData>(
      ints, rdm00, amp_views, alloc, 32UZ * 1024 * 1024, [&](const auto& ws) {
        for (std::size_t ch = 0; ch < kICScalarChannelCount; ++ch) {
          const auto& cd = kICScalarChannels[ch];
          const auto out_slot = ICScalarCASPT2OffDiagMeta::kOutputIndex[ch];
          ASSERT_NE(out_slot, ICScalarCASPT2OffDiagMeta::kEmptyOutput);
          const auto view = ws.Output(out_slot);
          std::array<std::size_t, 4> shape{1, 1, 1, 1};
          for (std::size_t k = 0; k < cd.arity; ++k) {
            shape[k] = ints.DomainExtent(cd.domains[k]);
          }
          double max_err = 0.0;
          for (std::size_t lin = 0; lin < view.Size(); ++lin) {
            std::vector<std::size_t> coords(cd.arity, 0);
            std::size_t rem = lin;
            for (std::size_t k = cd.arity; k-- > 0;) {
              coords[k] = rem % shape[k];
              rem /= shape[k];
            }
            const auto bra_vec =
                sys.ApplyChannel(ch, coords, sys.cas_states[0]);
            const double expected =
                L0DeterminantSpace::Inner(bra_vec, f_off_trial);
            const double actual = view.Read(view.LinearOffset(lin));
            max_err = std::max(max_err, std::abs(actual - expected));
          }
          EXPECT_LT(max_err, 1e-11)
              << "Scalar CASPT2OffDiag ch=" << kICScalarChannels[ch].name;
        }
      });

  // Scalar MRCISD Sigma (CoreNoEEEE + EEEE) == <(H - E_closed) - H_act>
  std::vector<double> h_trial(sys.full_space.Dim(), 0.0);
  sys.ApplyHamiltonianAdd(trial_ket, h_trial, true);
  for (std::size_t d = 0; d < h_trial.size(); ++d) {
    h_trial[d] -= sys.e_closed * trial_ket[d];
  }
  std::vector<double> h_act_trial(sys.full_space.Dim(), 0.0);
  for (std::size_t u = 0; u < n_a; ++u) {
    for (std::size_t w = 0; w < n_a; ++w) {
      sys.ApplyEAdd(n_i + u, n_i + w, trial_ket, h_act_trial,
                    sys.f_core[(n_i + u) * n + (n_i + w)]);
    }
  }
  for (std::size_t u = 0; u < n_a; ++u) {
    for (std::size_t w = 0; w < n_a; ++w) {
      for (std::size_t x = 0; x < n_a; ++x) {
        for (std::size_t y = 0; y < n_a; ++y) {
          sys.ApplySmallE2Add(
              n_i + u, n_i + w, n_i + x, n_i + y, trial_ket, h_act_trial,
              0.5 *
                  sys.g_chem[(((n_i + u) * n + (n_i + w)) * n + (n_i + x)) * n +
                             (n_i + y)]);
        }
      }
    }
  }
  std::vector<double> diff_ket(sys.full_space.Dim(), 0.0);
  for (std::size_t d = 0; d < diff_ket.size(); ++d) {
    diff_ket[d] = h_trial[d] - h_act_trial[d];
  }

  std::array<std::vector<double>, kICScalarChannelCount> sigma_sum;
  ExecuteICMRProgram<double, ICScalarMRCISDSigmaData>(
      ints, rdm00, amp_views, alloc, 64UZ * 1024 * 1024, [&](const auto& ws) {
        for (std::size_t ch = 0; ch < kICScalarChannelCount; ++ch) {
          const auto out_slot = ICScalarMRCISDSigmaMeta::kOutputIndex[ch];
          ASSERT_NE(out_slot, ICScalarMRCISDSigmaMeta::kEmptyOutput);
          const auto view = ws.Output(out_slot);
          sigma_sum[ch].resize(view.Size());
          for (std::size_t i = 0; i < view.Size(); ++i) {
            sigma_sum[ch][i] = view.Read(view.LinearOffset(i));
          }
        }
      });
  ExecuteICMRProgram<double, ICScalarMRCISDEEEEData>(
      ints, rdm00, amp_views, alloc, 64UZ * 1024 * 1024, [&](const auto& ws) {
        for (std::size_t ch = 0; ch < 4; ++ch) {
          const auto out_slot = ICScalarMRCISDEEEEMeta::kOutputIndex[ch];
          if (out_slot == ICScalarMRCISDEEEEMeta::kEmptyOutput) {
            continue;
          }
          const auto view = ws.Output(out_slot);
          ASSERT_EQ(view.Size(), sigma_sum[ch].size());
          for (std::size_t i = 0; i < view.Size(); ++i) {
            sigma_sum[ch][i] += view.Read(view.LinearOffset(i));
          }
        }
      });
  for (std::size_t ch = 0; ch < kICScalarChannelCount; ++ch) {
    const auto& cd = kICScalarChannels[ch];
    std::array<std::size_t, 4> shape{1, 1, 1, 1};
    for (std::size_t k = 0; k < cd.arity; ++k) {
      shape[k] = ints.DomainExtent(cd.domains[k]);
    }
    double max_err = 0.0;
    for (std::size_t lin = 0; lin < sigma_sum[ch].size(); ++lin) {
      std::vector<std::size_t> coords(cd.arity, 0);
      std::size_t rem = lin;
      for (std::size_t k = cd.arity; k-- > 0;) {
        coords[k] = rem % shape[k];
        rem /= shape[k];
      }
      const auto bra_vec = sys.ApplyChannel(ch, coords, sys.cas_states[0]);
      const double expected = L0DeterminantSpace::Inner(bra_vec, diff_ket);
      max_err = std::max(max_err, std::abs(sigma_sum[ch][lin] - expected));
    }
    EXPECT_LT(max_err, 1e-11)
        << "Scalar MRCISD Sigma ch=" << kICScalarChannels[ch].name;
  }
}

}  // namespace autoqc
