#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "ci/rdm.hpp"
#include "ci/rdm_layout.hpp"
#include "ci/space.hpp"
#include "icmr/l0_oracle.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "wick/contraction.hpp"

namespace autoqc {

static bool MRRDMTestUseMpi() {
  const char* v = std::getenv("AUTOQC_FCI_STP_MPI");
  return v != nullptr && v[0] == '1';
}

TEST(MRRDM, SpinorPacked1To4RDMsAndTRDMsMatchL0Oracle) {
  // Complex Hermitian spinor system with 6 active spinors, 4 active electrons
  // (exercises all ranks k=1,2,3,4 with nonzero packed 4-RDM [C(6,4)=15, 15]).
  const auto sys = L0SpinorSystem::CreateRandom(0, 6, 0, 4, 0x91827364ULL);
  const auto n_a = sys.dims.n_active;
  const auto n_e = sys.n_act_elec;

  BudgetAllocator budget(SystemAllocator(), 32UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();
  const CIDeterminantSpace sp(n_a, n_e, alloc, kMaxAllocation);
  ASSERT_EQ(sp.Dimension(), sys.cas_det_indices.size());

  // Reorder L0 CAS state vectors into AutoQC's CIDeterminantSpace colex order.
  auto to_colex = [&](std::span<const std::complex<double>> full_vec) {
    auto out =
        AllocateSolverBuffer<std::complex<double>>(alloc, sp.Dimension());
    for (std::size_t idx = 0; idx < sys.cas_det_indices.size(); ++idx) {
      const auto mask = sys.full_space.dets[sys.cas_det_indices[idx]];
      const std::array<CIDeterminantSpace::Word, 1> bits{mask};
      out.Span()[sp.RankOccupation(bits)] = full_vec[sys.cas_det_indices[idx]];
    }
    return out;
  };
  const auto v0 = to_colex(sys.cas_states[0]);
  const auto v1 = to_colex(sys.cas_states[1]);

  const bool use_mpi = MRRDMTestUseMpi();
  Runtime runtime(
      RuntimeOptions{.use_mpi = use_mpi,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 256UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  ExecutionContext* ctx_ptr = use_mpi ? &context : nullptr;

  auto check_rank = [&]<std::size_t k>(std::size_t bra_id, std::size_t ket_id) {
    const auto& bra = (bra_id == 0) ? v0 : v1;
    const auto& ket = (ket_id == 0) ? v0 : v1;
    const auto& l0_bra = sys.cas_states[bra_id];
    const auto& l0_ket = sys.cas_states[ket_id];
    const auto c = WickCombinationCount(n_a, k);
    auto actual = AllocateSolverBuffer<std::complex<double>>(alloc, c * c);
    CIPackedRDMFromDeterminantsInto<k>(
        n_a, n_e,
        NDArray<const std::complex<double>, 1>(bra.Span(), {bra.Span().size()}),
        NDArray<const std::complex<double>, 1>(ket.Span(), {ket.Span().size()}),
        NDArray<std::complex<double>, 2>(actual.Span(), {c, c}), alloc, ctx_ptr,
        0, true);
    const auto expected = sys.ComputePackedRDM(k, l0_bra, l0_ket);
    ASSERT_EQ(expected.size(), c * c);
    double max_err = 0.0;
    for (std::size_t i = 0; i < c * c; ++i) {
      max_err = std::max(max_err, std::abs(actual.Span()[i] - expected[i]));
    }
    EXPECT_LT(max_err, 1e-12)
        << "rank=" << k << " bra=" << bra_id << " ket=" << ket_id;
  };

  for (const auto [b, k] : std::array<std::pair<std::size_t, std::size_t>, 3>{
           {{0, 0}, {0, 1}, {1, 0}}}) {
    check_rank.template operator()<1>(b, k);
    check_rank.template operator()<2>(b, k);
    check_rank.template operator()<3>(b, k);
    check_rank.template operator()<4>(b, k);
  }

  // A malformed broadcast target on a single rank must fail collectively,
  // before the root clears or writes its output.
  if (context.Size() > 1) {
    using Scalar = std::complex<double>;
    const std::array<Scalar, 2> state{1.0, 0.0};
    const NDArray<const Scalar, 1> vector(state, {2});
    const Scalar sentinel{9.0};
    std::array<Scalar, 4> output{sentinel, sentinel, sentinel, sentinel};
    const auto target = context.Rank() == 0 ? NDArray<Scalar, 2>(output, {2, 2})
                                            : NDArray<Scalar, 2>{};
    EXPECT_THROW(CIPackedRDMFromDeterminantsInto<1>(
                     2, 1, vector, vector, target, alloc, &context, 0, true),
                 ArrayError);
    EXPECT_TRUE(std::ranges::all_of(
        output, [&](const auto& value) { return value == sentinel; }));
  }

  context.Close();
  runtime.Shutdown();
}

TEST(MRRDM, ScalarCanonical1To4RDMsAndTRDMsFromDeterminantsMatchL0Oracle) {
  // Real spatial system: 4 active spatial orbitals, 4 active electrons (2a, 2b)
  // -> tests ranks k=1,2,3,4 canonical normal-ordered e_{p1 q1, ..., pk qk}!
  const auto sys = L0ScalarSystem::CreateRandom(0, 4, 0, 2, 2, 0x13572468ULL);
  const auto n_a = sys.dims.n_active;
  BudgetAllocator budget(SystemAllocator(), 64UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();
  const CIDeterminantSpace sa(n_a, 2, alloc, kMaxAllocation),
      sb(n_a, 2, alloc, kMaxAllocation);
  const auto da = sa.Dimension(), db = sb.Dimension();
  ASSERT_EQ(da * db, sys.cas_det_indices.size());

  // Map L0 interleaved spin-orbital determinants into AutoQC spatial product
  // convention: |alpha_det> |beta_det> with alpha bits first, then beta bits.
  // In L0, spin-orbitals are interleaved (0a, 0b, 1a, 1b, ...), so permuting
  // interleaved -> (all alpha, all beta) carries an exact Jordan-Wigner sign!
  auto to_spatial_product = [&](std::span<const double> full_vec) {
    auto out = AllocateSolverBuffer<double>(alloc, da * db);
    for (std::size_t idx = 0; idx < sys.cas_det_indices.size(); ++idx) {
      const auto mask = sys.full_space.dets[sys.cas_det_indices[idx]];
      CIDeterminantSpace::Word ma = 0, mb = 0;
      std::size_t pb = 0;
      std::size_t inversions = 0;
      for (std::size_t p = 0; p < n_a; ++p) {
        if ((mask & (1u << (2 * p))) != 0u) {
          ma |= (CIDeterminantSpace::Word{1} << p);
          // Each alpha orbital passes all beta orbitals with orbital index < p
          inversions += pb;
        }
        if ((mask & (1u << (2 * p + 1))) != 0u) {
          mb |= (CIDeterminantSpace::Word{1} << p);
          ++pb;
        }
      }
      const double sign = (inversions % 2 == 0) ? 1.0 : -1.0;
      const std::array ba{ma}, bb{mb};
      const auto ia = sa.RankOccupation(ba);
      const auto ib = sb.RankOccupation(bb);
      out.Span()[ia * db + ib] = sign * full_vec[sys.cas_det_indices[idx]];
    }
    return out;
  };

  const auto v0 = to_spatial_product(sys.cas_states[0]);
  const auto v1 = to_spatial_product(sys.cas_states[1]);

  const bool use_mpi = MRRDMTestUseMpi();
  Runtime runtime(
      RuntimeOptions{.use_mpi = use_mpi,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 256UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  ExecutionContext* ctx_ptr = use_mpi ? &context : nullptr;
  const bool owns = !use_mpi || context.Rank() == 0;

  static_assert(CISpinFreeJointPackedCount(4, 4) == 3876);
  static_assert(CIParticleCombination(259, 4) == 259ULL * 258 * 257 * 256 / 24);
  EXPECT_THROW(CISpinFreeJointPackedCount(kMaxAllocation, 4), ArrayError);
  EXPECT_THROW(CIParticleCombination(68, 34), ArrayError);
  auto joint = AllocateSolverBuffer<double>(
      alloc, owns ? CISpinFreeJointPackedCount(n_a, 4) : 0);
  const auto fill_joint = [&](std::span<const double> bra,
                              std::span<const double> ket,
                              std::span<double> packed, Allocator scratch) {
    CISpinFreeCanonicalRDM4JointPackedFromDeterminantsInto<double>(
        n_a, 2, 2, NDArray<const double, 1>(bra, {bra.size()}),
        NDArray<const double, 1>(ket, {ket.size()}), scratch, ctx_ptr, 0, {},
        {}, {}, packed);
  };
  if (owns) {
    joint.Data()[0] = 9.0;
  }
  EXPECT_THROW(fill_joint(v0.Span(), v1.Span(),
                          joint.Span().first(owns ? 3875 : 0), alloc),
               ArrayError);
  constexpr auto owner_peak =
      CISpinFreeRDMPlan::Prepare<double>(4, 2, 2, 4, true, true).peak_bytes;
  constexpr auto worker_peak =
      CISpinFreeRDMPlan::Prepare<double>(4, 2, 2, 4, true, true, false)
          .peak_bytes;
  const auto peak = owns ? owner_peak : worker_peak;
  BudgetAllocator low(alloc, peak - (context.Rank() == context.Size() - 1));
  EXPECT_THROW(
      fill_joint(v0.Span(), v1.Span(), joint.Span(), low.GetAllocator()),
      ArrayError);
  EXPECT_EQ(low.Stats().live_bytes, 0UZ);
  if (owns) {
    EXPECT_EQ(joint.Data()[0], 9.0);
  }

  const auto n1 = n_a * n_a;
  const auto n2 = n1 * n1;
  const auto n3 = n2 * n1;
  const auto n4 = n3 * n1;
  auto b1 = AllocateSolverBuffer<double>(alloc, n1);
  auto b2 = AllocateSolverBuffer<double>(alloc, n2);
  auto b3 = AllocateSolverBuffer<double>(alloc, n3);
  auto b4 = AllocateSolverBuffer<double>(alloc, n4);
  CISpinFreeRDMOutputs<double> outs{};
  if (owns) {
    outs = CISpinFreeRDMOutputs<double>{
        NDArray<double, 2>(b1.Span(), {n_a, n_a}),
        NDArray<double, 4>(b2.Span(), {n_a, n_a, n_a, n_a}),
        NDArray<double, 6>(b3.Span(), {n_a, n_a, n_a, n_a, n_a, n_a}),
        NDArray<double, 8>(b4.Span(),
                           {n_a, n_a, n_a, n_a, n_a, n_a, n_a, n_a})};
  }

  for (const auto [bi, ki] :
       std::array<std::pair<std::size_t, std::size_t>, 2>{{{0, 0}, {0, 1}}}) {
    const auto& bra = (bi == 0) ? v0 : v1;
    const auto& ket = (ki == 0) ? v0 : v1;
    CISpinFreeCanonicalRDMsFromDeterminantsInto<double>(
        n_a, 2, 2, NDArray<const double, 1>(bra.Span(), {bra.Span().size()}),
        NDArray<const double, 1>(ket.Span(), {ket.Span().size()}), alloc,
        ctx_ptr, 0, outs, 4);
    const auto bytes = bi != ki ? peak
                                : CISpinFreeRDMPlan::Prepare<double>(
                                      4, 2, 2, 4, false, true, owns)
                                      .peak_bytes;
    BudgetAllocator scratch(alloc, bytes);
    fill_joint(bra.Span(), ket.Span(), joint.Span(), scratch.GetAllocator());
    EXPECT_EQ(scratch.Stats().peak_bytes, bytes);
    EXPECT_EQ(scratch.Stats().live_bytes, 0UZ);
    if (owns) {
      std::size_t slot = 0;
      double error = 0;
      for (std::size_t d = 0; d < n1; ++d) {
        for (std::size_t c = 0; c <= d; ++c) {
          for (std::size_t b = 0; b <= c; ++b) {
            for (std::size_t a = 0; a <= b; ++a) {
              const auto value =
                  outs.rdm4.At({a / n_a, b / n_a, c / n_a, d / n_a, a % n_a,
                                b % n_a, c % n_a, d % n_a});
              error = std::max(error, std::abs(joint.Span()[slot++] - value));
            }
          }
        }
      }
      EXPECT_EQ(slot, joint.Span().size());
      EXPECT_LT(error, 1e-12);
      for (std::size_t rank = 1; rank <= 4; ++rank) {
        const auto expected = sys.ComputeCanonicalRDM(rank, sys.cas_states[bi],
                                                      sys.cas_states[ki]);
        const auto actual = (rank == 1)   ? b1.Span()
                            : (rank == 2) ? b2.Span()
                            : (rank == 3) ? b3.Span()
                                          : b4.Span();
        ASSERT_EQ(expected.size(), actual.size());
        double max_err = 0.0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
          max_err = std::max(max_err, std::abs(actual[i] - expected[i]));
        }
        EXPECT_LT(max_err, 1e-12) << "scalar canonical rank=" << rank
                                  << " bra=" << bi << " ket=" << ki;
      }
    }
  }

  // One determinant with (0a,1a,0b) has occupations (2,1,0).
  std::array<double, 9> state{};
  const CIDeterminantSpace alpha(3, 2, alloc, kMaxAllocation);
  // Above half filling the address ranks holes, so specify occupied bits.
  state[alpha.Rank(std::array<CIDeterminantSpace::Word, 1>{0b011}) * 3] = 1.0;
  std::array<double, 9> one{};
  std::array<double, CISpinFreeJointPackedCount(3, 4)> four{};
  four.fill(7.0);
  const NDArray<const double, 1> vec(state, {state.size()});
  CISpinFreeCanonicalRDM4JointPackedFromDeterminantsInto<double>(
      3, 2, 1, vec, vec, alloc, ctx_ptr, 0,
      owns ? NDArray<double, 2>(one, {3, 3}) : NDArray<double, 2>{}, {}, {},
      owns ? std::span<double>(four) : std::span<double>{});
  if (owns) {
    EXPECT_EQ(one, (std::array<double, 9>{2, 0, 0, 0, 1, 0, 0, 0, 0}));
    EXPECT_TRUE(std::ranges::all_of(four, [](double x) { return x == 0.0; }));
  }
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc
