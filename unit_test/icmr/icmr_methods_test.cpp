#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include "caspt2/caspt2.hpp"
#include "ic/integrals.hpp"
#include "ic/reference.hpp"
#include "icmr/l0_method_oracle.hpp"
#include "icmr/l0_oracle.hpp"
#include "mrci/mrci.hpp"
#include "nevpt2/nevpt2.hpp"
#include "utils/allocator.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"

namespace autoqc {

static bool ICMRMethodsUseMpi() {
  const char* env = std::getenv("AUTOQC_ICMR_TEST_MPI");
  return env != nullptr && env[0] == '1';
}

// ============================================================================
// 1. Complex Spinor L0 Exact Oracle Verification (M1 + M2 + M3 + M4)
// ============================================================================

TEST(ICMRMethods, SpinorAllMethodsMatchHilbertOracleAndRotationInvariance) {
  // Complex Hermitian spinor model: n_I=2, n_A=3, n_E=2, N_act=2
  // (full space dim = C(7, 4) = 35, CAS dim = C(3, 2) = 3).
  // Fast enough to run EVERY method + exact Hilbert-space L0 oracle in < 0.5 s!
  const auto sys = L0SpinorSystem::CreateRandom(2, 3, 2, 2, 0x31415926ULL);
  const auto n = sys.dims.Total();
  const auto n_i = sys.dims.n_inactive;
  const auto n_a = sys.dims.n_active;
  using C = std::complex<double>;

  const bool use_mpi = ICMRMethodsUseMpi();
  Runtime runtime(RuntimeOptions{
      .use_mpi = use_mpi,
      .topology = {.max_ranks_per_node = 2,
                   .node_threads = 4,
                   .node_memory_bytes = 512UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  ExecutionContext* ctx = use_mpi ? &context : nullptr;

  BudgetAllocator budget(SystemAllocator(), 128UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();

  const auto ints = ICMOIntegrals<C>::FromExplicitMO(
      sys.dims, sys.e_nuc, NDArray<const C, 2>(sys.h1, {n, n}),
      NDArray<const C, 4>(sys.v_phys, {n, n, n, n}),
      ICIntegralDemand::kMRCISDFull, alloc);

  const CIDeterminantSpace sp(n_a, sys.n_act_elec, alloc, kMaxAllocation);
  auto extract_cas = [&](std::span<const C> full_vec) {
    std::vector<C> out(sp.Dimension(), C{});
    for (std::size_t idx = 0; idx < sys.cas_det_indices.size(); ++idx) {
      const auto mask = sys.full_space.dets[sys.cas_det_indices[idx]];
      CIDeterminantSpace::Word word = 0;
      for (std::size_t p = 0; p < n_a; ++p) {
        if ((mask & (1u << (n_i + p))) != 0u)
          word |= (CIDeterminantSpace::Word{1} << p);
      }
      const std::array bits{word};
      out[sp.RankOccupation(bits)] = full_vec[sys.cas_det_indices[idx]];
    }
    return out;
  };

  // Build 2-state reference {0, 1}
  ICReference<C> ref2;
  ref2.n_active = n_a;
  ref2.n_act_elec = sys.n_act_elec;
  ref2.n_states = 2;
  ref2.ci_dim = sp.Dimension();
  ref2.sa_weights = AllocateSolverBuffer<double>(alloc, 2);
  ref2.sa_weights.Span()[0] = 0.5;
  ref2.sa_weights.Span()[1] = 0.5;
  ref2.ci_vectors = AllocateSolverBuffer<C>(alloc, 2 * ref2.ci_dim);
  const auto c0 = extract_cas(sys.cas_states[0]);
  const auto c1 = extract_cas(sys.cas_states[1]);
  std::ranges::copy(c0, ref2.ci_vectors.Span().begin());
  std::ranges::copy(c1, ref2.ci_vectors.Span().subspan(ref2.ci_dim).begin());
  ref2.PopulateReferenceHamiltonian(ints, alloc, ctx);

  // Also 1-state reference {0} and complex-unitary rotated 2-state reference!
  const std::array sel0{0UZ};
  const auto ref1 = ref2.Subset(sel0, ints, alloc, ctx);

  const double th = 0.47;
  const C ph = std::exp(C{0.0, 0.83});
  const std::array<C, 4> u_rot{
      C{std::cos(th), 0.0}, -std::conj(ph) * std::sin(th),
      ph * std::sin(th), C{std::cos(th), 0.0}};
  const auto ref2_rot =
      ref2.RotateStates(NDArray<const C, 2>(u_rot, {2, 2}), ints, alloc, ctx);

  // Build L0 exact Hilbert-space contracted spans (1-state and 2-state)
  const std::vector<std::vector<C>> l0_s1{sys.cas_states[0]};
  const std::vector<std::vector<C>> l0_s2{sys.cas_states[0], sys.cas_states[1]};
  const auto ext1 =
      L0OrthonormalizeSpan<C>(L0BuildSpinorContractedSpan(sys, l0_s1), 1e-12, alloc);
  const auto ext2 =
      L0OrthonormalizeSpan<C>(L0BuildSpinorContractedSpan(sys, l0_s2), 1e-12, alloc);

  const auto apply_h = [&](std::span<const C> ket, std::span<C> out) {
    sys.ApplyHamiltonianAdd(ket, out, true);
  };
  const auto r1_0 = ref1.ComputeRDM(0, 0, 1, alloc, ctx);
  const auto fock_ss =
      sys.ComputeFock(std::span<const C>(r1_0.rdm1.Span().data(), n_a * n_a));
  const auto fock_sa =
      sys.ComputeFock(std::span<const C>(ref2.sa_rdm1.Span().data(), n_a * n_a));

  const auto apply_hd_ss = [&](std::span<const C> ket, std::span<C> out) {
    L0ApplySpinorDyallAdd(sys, fock_ss, ket, out);
  };
  const auto apply_hd_sa = [&](std::span<const C> ket, std::span<C> out) {
    L0ApplySpinorDyallAdd(sys, fock_sa, ket, out);
  };
  const auto apply_f_ss = [&](std::span<const C> ket, std::span<C> out) {
    sys.full_space.ApplyOneBodyAdd(ket, out, n, fock_ss);
  };
  const auto apply_f_sa = [&](std::span<const C> ket, std::span<C> out) {
    sys.full_space.ApplyOneBodyAdd(ket, out, n, fock_sa);
  };

  // --- M1: Single-State SC-NEVPT2 and FIC-NEVPT2 ---
  const auto l0_fic1 =
      L0SolveMSMRPT2Oracle<C>(l0_s1, ext1, apply_h, apply_hd_ss, 0, 0.0, alloc);
  NEVPT2Options n_opt;
  n_opt.variant = NEVPT2Variant::kFIC;
  const auto fic1 = RunNEVPT2<C>(ints, ref1, n_opt, alloc, ctx);
  EXPECT_NEAR(fic1.e_total, l0_fic1.energies[0], 1e-10);

  n_opt.variant = NEVPT2Variant::kSC;
  const auto sc1 = RunNEVPT2<C>(ints, ref1, n_opt, alloc, ctx);
  // FIC variational upper bound: E_FIC <= E_SC!
  EXPECT_LE(fic1.e_total, sc1.e_total + 1e-11);

  // 1-root limits of QD-SC and MS-FIC match SS identically
  n_opt.variant = NEVPT2Variant::kQDSCVanVleck;
  const auto qd1_vv = RunNEVPT2<C>(ints, ref1, n_opt, alloc, ctx);
  n_opt.variant = NEVPT2Variant::kQDSCBloch;
  const auto qd1_bl = RunNEVPT2<C>(ints, ref1, n_opt, alloc, ctx);
  EXPECT_NEAR(qd1_vv.e_total, sc1.e_total, 1e-11);
  EXPECT_NEAR(qd1_bl.e_total, sc1.e_total, 1e-11);

  n_opt.variant = NEVPT2Variant::kMSFIC_MSMR;
  const auto msfic1_mr = RunNEVPT2<C>(ints, ref1, n_opt, alloc, ctx);
  n_opt.variant = NEVPT2Variant::kMSFIC_SSSR;
  const auto msfic1_sr = RunNEVPT2<C>(ints, ref1, n_opt, alloc, ctx);
  EXPECT_NEAR(msfic1_mr.e_total, fic1.e_total, 1e-11);
  EXPECT_NEAR(msfic1_sr.e_total, fic1.e_total, 1e-11);

  // --- M2: Single-State CASPT2 (full Fock, real shift, imag shift, IPEA) ---
  const auto l0_pt1 =
      L0SolveMSMRPT2Oracle<C>(l0_s1, ext1, apply_h, apply_f_ss, 0, 0.0, alloc);
  const auto l0_pt1_real =
      L0SolveMSMRPT2Oracle<C>(l0_s1, ext1, apply_h, apply_f_ss, 1, 0.25, alloc);
  const auto l0_pt1_imag =
      L0SolveMSMRPT2Oracle<C>(l0_s1, ext1, apply_h, apply_f_ss, 2, 0.25, alloc);

  CASPT2Options c_opt;
  c_opt.variant = CASPT2Variant::kSS;
  c_opt.full_fock = true;
  const auto pt1 = RunCASPT2<C>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_NEAR(pt1.e_total, l0_pt1.energies[0], 1e-10);
  EXPECT_GT(std::abs(pt1.fock_e0.Span()[0] - (pt1.e_ref - ints.e_closed)), 1e-4);

  c_opt.shift_kind = CASPT2ShiftKind::kReal;
  c_opt.shift = 0.25;
  const auto pt1_real = RunCASPT2<C>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_NEAR(pt1_real.e_total, l0_pt1_real.energies[0], 1e-10);

  c_opt.shift_kind = CASPT2ShiftKind::kImaginary;
  c_opt.shift = 0.25;
  const auto pt1_imag = RunCASPT2<C>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_NEAR(pt1_imag.e_total, l0_pt1_imag.energies[0], 1e-10);

  // Spinor diagonal IPEA smoke test (modifies energy cleanly)
  c_opt.shift_kind = CASPT2ShiftKind::kNone;
  c_opt.shift = 0.0;
  c_opt.ipea_kind = CASPT2IPEAKind::kSpinorDiagonal;
  c_opt.ipea_shift = 0.25;
  const auto pt1_ipea = RunCASPT2<C>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_TRUE(std::isfinite(pt1_ipea.e_total));
  EXPECT_GT(std::abs(pt1_ipea.e_total - pt1.e_total), 1e-6);

  // --- M3: Multistate PT2 (QD-SC, MS-FIC, MS/XMS-CASPT2) + Rotation Invariance ---
  const auto l0_msfic2 =
      L0SolveMSMRPT2Oracle<C>(l0_s2, ext2, apply_h, apply_hd_sa, 0, 0.0, alloc);
  const auto l0_msfic2_sh =
      L0SolveMSMRPT2Oracle<C>(l0_s2, ext2, apply_h, apply_hd_sa, 1, 0.2, alloc);
  const auto l0_xms2 =
      L0SolveMSMRPT2Oracle<C>(l0_s2, ext2, apply_h, apply_f_sa, 0, 0.0, alloc);
  const auto l0_xms2_sh =
      L0SolveMSMRPT2Oracle<C>(l0_s2, ext2, apply_h, apply_f_sa, 1, 0.2, alloc);

  n_opt.variant = NEVPT2Variant::kMSFIC_MSMR;
  n_opt.shift = 0.0;
  const auto msfic2 = RunNEVPT2<C>(ints, ref2, n_opt, alloc, ctx);
  const auto msfic2_rot = RunNEVPT2<C>(ints, ref2_rot, n_opt, alloc, ctx);
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_NEAR(msfic2.total_energies.Span()[r], l0_msfic2.energies[r], 1e-10);
    EXPECT_NEAR(msfic2_rot.total_energies.Span()[r],
                msfic2.total_energies.Span()[r], 1e-10);
  }

  n_opt.shift = 0.2;
  const auto msfic2_sh = RunNEVPT2<C>(ints, ref2, n_opt, alloc, ctx);
  const auto msfic2_sh_rot = RunNEVPT2<C>(ints, ref2_rot, n_opt, alloc, ctx);
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_NEAR(msfic2_sh.total_energies.Span()[r], l0_msfic2_sh.energies[r],
                1e-10);
    EXPECT_NEAR(msfic2_sh_rot.total_energies.Span()[r],
                msfic2_sh.total_energies.Span()[r], 1e-10);
  }

  n_opt.shift = 0.0;
  n_opt.variant = NEVPT2Variant::kMSFIC_SSSR;
  const auto msfic2_sr = RunNEVPT2<C>(ints, ref2, n_opt, alloc, ctx);
  EXPECT_TRUE(std::isfinite(msfic2_sr.total_energies.Span()[0]));

  n_opt.variant = NEVPT2Variant::kQDSCVanVleck;
  const auto qd2_vv = RunNEVPT2<C>(ints, ref2, n_opt, alloc, ctx);
  n_opt.variant = NEVPT2Variant::kQDSCBloch;
  // On a general complex non-Kramers Hamiltonian, Bloch H_eff is genuinely
  // complex non-Hermitian (Im(H_01 * H_10) != 0), so eigenvalues can acquire a
  // small imaginary component; audit residuals, biorthogonality, and imag bound.
  n_opt.effective.imaginary_failure_tolerance = 1e-2;
  const auto qd2_bl = RunNEVPT2<C>(ints, ref2, n_opt, alloc, ctx);
  EXPECT_LT(qd2_bl.effective_report.biorthogonality_defect, 1e-12);
  EXPECT_LT(qd2_bl.effective_report.right_residual, 1e-12);
  EXPECT_LT(qd2_bl.effective_report.left_residual, 1e-12);
  EXPECT_LT(qd2_bl.effective_report.max_imaginary_eigenvalue, 1e-2);
  EXPECT_GT(qd2_bl.effective_report.non_hermiticity_norm, 0.0);
  EXPECT_TRUE(std::isfinite(qd2_vv.total_energies.Span()[0]));
  EXPECT_TRUE(std::isfinite(qd2_bl.total_energies.Span()[0]));

  CASPT2Options xms_opt;
  xms_opt.variant = CASPT2Variant::kXMS;
  xms_opt.contraction = CASPT2Contraction::kMSMR;
  xms_opt.full_fock = true;
  const auto xms2 = RunCASPT2<C>(ints, ref2, xms_opt, alloc, ctx);
  const auto xms2_rot = RunCASPT2<C>(ints, ref2_rot, xms_opt, alloc, ctx);
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_NEAR(xms2.total_energies.Span()[r], l0_xms2.energies[r], 1e-10);
    EXPECT_NEAR(xms2_rot.total_energies.Span()[r],
                xms2.total_energies.Span()[r], 1e-10);
  }

  xms_opt.shift_kind = CASPT2ShiftKind::kReal;
  xms_opt.shift = 0.2;
  const auto xms2_sh = RunCASPT2<C>(ints, ref2, xms_opt, alloc, ctx);
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_NEAR(xms2_sh.total_energies.Span()[r], l0_xms2_sh.energies[r], 1e-10);
  }

  xms_opt.shift_kind = CASPT2ShiftKind::kNone;
  xms_opt.shift = 0.0;
  xms_opt.contraction = CASPT2Contraction::kSSSR;
  const auto xms2_sr = RunCASPT2<C>(ints, ref2, xms_opt, alloc, ctx);
  xms_opt.variant = CASPT2Variant::kMS;
  const auto ms2_sr = RunCASPT2<C>(ints, ref2, xms_opt, alloc, ctx);
  EXPECT_TRUE(std::isfinite(xms2_sr.total_energies.Span()[0]));
  EXPECT_TRUE(std::isfinite(ms2_sr.total_energies.Span()[0]));

  // --- M4: Matrix-Free FIC-MRCISD (+Q) 1-Root & 2-Root ---
  const auto l0_ci1 = L0SolveMRCISDOracle<C>(l0_s1, ext1, apply_h, alloc);
  const auto l0_ci2 = L0SolveMRCISDOracle<C>(l0_s2, ext2, apply_h, alloc);

  MRCIOptions m_opt;
  const auto ci1 = RunMRCI<C>(ints, ref1, m_opt, alloc, ctx);
  EXPECT_NEAR(ci1.e_variational, l0_ci1.energies[0], 1e-10);
  EXPECT_NEAR(ci1.ref_weight, l0_ci1.ref_weights[0], 1e-10);
  EXPECT_NEAR(ci1.e_plus_q, l0_ci1.plus_q_energies[0], 1e-10);

  const auto ci2 = RunMRCI<C>(ints, ref2, m_opt, alloc, ctx);
  const auto ci2_rot = RunMRCI<C>(ints, ref2_rot, m_opt, alloc, ctx);
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_NEAR(ci2.variational_energies.Span()[r], l0_ci2.energies[r], 1e-10);
    EXPECT_NEAR(ci2.ref_weights.Span()[r], l0_ci2.ref_weights[r], 1e-9);
    EXPECT_NEAR(ci2.davidson_q_energies.Span()[r], l0_ci2.plus_q_energies[r],
                1e-9);
    // Exact unitary invariance of multiroot FIC-MRCISD!
    EXPECT_NEAR(ci2_rot.variational_energies.Span()[r],
                ci2.variational_energies.Span()[r], 1e-10);
  }

  context.Close();
  runtime.Shutdown();
}

// ============================================================================
// 2. Real Spatial Spin-Free L0 Exact Oracle Verification (M1 + M2 + M3 + M4)
// ============================================================================

TEST(ICMRMethods, ScalarAllMethodsMatchHilbertOracleAndRotationInvariance) {
  // Real spatial system: n_I=2, n_A=2, n_E=2 (12 spin-orbitals), N_act=(1a, 1b)
  const auto sys = L0ScalarSystem::CreateRandom(2, 2, 2, 1, 1, 0x27182818ULL);
  const auto n = sys.dims.Total();
  const auto n_i = sys.dims.n_inactive;
  const auto n_a = sys.dims.n_active;

  const bool use_mpi = ICMRMethodsUseMpi();
  Runtime runtime(RuntimeOptions{
      .use_mpi = use_mpi,
      .topology = {.max_ranks_per_node = 2,
                   .node_threads = 4,
                   .node_memory_bytes = 512UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  ExecutionContext* ctx = use_mpi ? &context : nullptr;

  BudgetAllocator budget(SystemAllocator(), 128UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();

  const auto ints = ICMOIntegrals<double>::FromExplicitMO(
      sys.dims, sys.e_nuc, NDArray<const double, 2>(sys.h1, {n, n}),
      NDArray<const double, 4>(sys.g_chem, {n, n, n, n}),
      ICIntegralDemand::kMRCISDFull, alloc);

  const CIDeterminantSpace up(n_a, sys.n_act_alpha, alloc, kMaxAllocation);
  const CIDeterminantSpace dn(n_a, sys.n_act_beta, alloc, kMaxAllocation);
  const auto nb = dn.Dimension();
  const auto det_dim = up.Dimension() * nb;

  auto extract_cas = [&](std::span<const double> full_vec) {
    std::vector<double> out(det_dim, 0.0);
    for (std::size_t idx = 0; idx < sys.cas_det_indices.size(); ++idx) {
      const auto mask = sys.full_space.dets[sys.cas_det_indices[idx]];
      CIDeterminantSpace::Word wa = 0, wb = 0;
      for (std::size_t p = 0; p < n_a; ++p) {
        if ((mask & (1u << (2 * (n_i + p)))) != 0u)
          wa |= (CIDeterminantSpace::Word{1} << p);
        if ((mask & (1u << (2 * (n_i + p) + 1))) != 0u)
          wb |= (CIDeterminantSpace::Word{1} << p);
      }
      // Compute Jordan-Wigner permutation sign between interleaved (a,b) in L0
      // and separated (alpha-first, beta-second) in AutoQC product determinants!
      int sign = 1;
      for (std::size_t pa = 0; pa < n_a; ++pa) {
        if ((wa & (CIDeterminantSpace::Word{1} << pa)) == 0) continue;
        for (std::size_t pb = 0; pb < pa; ++pb) {
          if ((wb & (CIDeterminantSpace::Word{1} << pb)) != 0) sign = -sign;
        }
      }
      const std::array ba{wa}, bb{wb};
      const auto ia = up.RankOccupation(ba);
      const auto ib = dn.RankOccupation(bb);
      out[ia * nb + ib] =
          static_cast<double>(sign) * full_vec[sys.cas_det_indices[idx]];
    }
    return out;
  };

  // Pick 2 same-spin singlet CAS eigenstates (states 0 and 2, or states with
  // matching spin — let's select the two lowest singlets by checking <S^2> or
  // simply states 0 and 2; wait: for (1a,1b) in 2 orbitals, there are 3 singlets
  // and 1 triplet! Pick any two singlets where C[ia, ib] == C[ib, ia]!).
  std::vector<std::size_t> singlet_ids;
  for (std::size_t r = 0; r < sys.cas_states.size(); ++r) {
    const auto v = extract_cas(sys.cas_states[r]);
    // Symmetric matrix C[ia, ib] == C[ib, ia] => singlet S=0!
    double asym = 0.0;
    for (std::size_t ia = 0; ia < up.Dimension(); ++ia)
      for (std::size_t ib = 0; ib < nb; ++ib)
        asym = std::max(asym, std::abs(v[ia * nb + ib] - v[ib * nb + ia]));
    if (asym < 1e-8) singlet_ids.push_back(r);
  }
  ASSERT_GE(singlet_ids.size(), 2UZ);
  const auto s0 = singlet_ids[0], s1 = singlet_ids[1];

  ICReference<double> ref2;
  ref2.n_active = n_a;
  ref2.n_act_elec = sys.n_act_alpha + sys.n_act_beta;
  ref2.n_act_alpha = sys.n_act_alpha;
  ref2.n_act_beta = sys.n_act_beta;
  ref2.n_states = 2;
  ref2.ci_dim = det_dim;
  ref2.sa_weights = AllocateSolverBuffer<double>(alloc, 2);
  ref2.sa_weights.Span()[0] = 0.5;
  ref2.sa_weights.Span()[1] = 0.5;
  ref2.ci_vectors = AllocateSolverBuffer<double>(alloc, 2 * det_dim);
  const auto c0 = extract_cas(sys.cas_states[s0]);
  const auto c1 = extract_cas(sys.cas_states[s1]);
  std::ranges::copy(c0, ref2.ci_vectors.Span().begin());
  std::ranges::copy(c1, ref2.ci_vectors.Span().subspan(det_dim).begin());
  ref2.PopulateReferenceHamiltonian(ints, alloc, ctx);

  EXPECT_NEAR(ref2.cas_energies.Span()[0], sys.cas_energies[s0], 1e-11);
  EXPECT_NEAR(ref2.cas_energies.Span()[1], sys.cas_energies[s1], 1e-11);

  const std::array sel0{0UZ};
  const auto ref1 = ref2.Subset(sel0, ints, alloc, ctx);

  const double th = 0.59;
  const std::array<double, 4> u_rot{
      std::cos(th), -std::sin(th), std::sin(th), std::cos(th)};
  const auto ref2_rot =
      ref2.RotateStates(NDArray<const double, 2>(u_rot, {2, 2}), ints, alloc, ctx);

  const std::vector<std::vector<double>> l0_s1{sys.cas_states[s0]};
  const std::vector<std::vector<double>> l0_s2{sys.cas_states[s0],
                                               sys.cas_states[s1]};
  const auto ext1 = L0OrthonormalizeSpan<double>(
      L0BuildScalarContractedSpan(sys, l0_s1), 1e-12, alloc);
  const auto ext2 = L0OrthonormalizeSpan<double>(
      L0BuildScalarContractedSpan(sys, l0_s2), 1e-12, alloc);

  const auto apply_h = [&](std::span<const double> ket, std::span<double> out) {
    sys.ApplyHamiltonianAdd(ket, out, true);
  };
  const auto r1_0 = ref1.ComputeRDM(0, 0, 1, alloc, ctx);
  const auto fock_ss =
      sys.ComputeFock(std::span<const double>(r1_0.rdm1.Span().data(), n_a * n_a));
  const auto fock_sa = sys.ComputeFock(
      std::span<const double>(ref2.sa_rdm1.Span().data(), n_a * n_a));

  const auto apply_hd_ss = [&](std::span<const double> ket,
                               std::span<double> out) {
    L0ApplyScalarDyallAdd(sys, fock_ss, ket, out);
  };
  const auto apply_hd_sa = [&](std::span<const double> ket,
                               std::span<double> out) {
    L0ApplyScalarDyallAdd(sys, fock_sa, ket, out);
  };
  const auto apply_f_ss = [&](std::span<const double> ket,
                              std::span<double> out) {
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = 0; q < n; ++q)
        if (fock_ss[p * n + q] != 0.0)
          sys.ApplyEAdd(p, q, ket, out, fock_ss[p * n + q]);
  };
  const auto apply_f_sa = [&](std::span<const double> ket,
                              std::span<double> out) {
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = 0; q < n; ++q)
        if (fock_sa[p * n + q] != 0.0)
          sys.ApplyEAdd(p, q, ket, out, fock_sa[p * n + q]);
  };

  // --- M1: Scalar SC-NEVPT2 & FIC-NEVPT2 ---
  const auto l0_fic1 = L0SolveMSMRPT2Oracle<double>(
      l0_s1, ext1, apply_h, apply_hd_ss, 0, 0.0, alloc);
  NEVPT2Options n_opt;
  n_opt.variant = NEVPT2Variant::kFIC;
  const auto fic1 = RunNEVPT2<double>(ints, ref1, n_opt, alloc, ctx);
  EXPECT_NEAR(fic1.e_total, l0_fic1.energies[0], 1e-10);

  n_opt.variant = NEVPT2Variant::kSC;
  const auto sc1 = RunNEVPT2<double>(ints, ref1, n_opt, alloc, ctx);
  EXPECT_LE(fic1.e_total, sc1.e_total + 1e-11);

  // --- M2: Scalar SS-CASPT2 (full Fock, real shift, imag shift, IPEA) ---
  const auto l0_pt1 = L0SolveMSMRPT2Oracle<double>(
      l0_s1, ext1, apply_h, apply_f_ss, 0, 0.0, alloc);
  const auto l0_pt1_real = L0SolveMSMRPT2Oracle<double>(
      l0_s1, ext1, apply_h, apply_f_ss, 1, 0.25, alloc);
  const auto l0_pt1_imag = L0SolveMSMRPT2Oracle<double>(
      l0_s1, ext1, apply_h, apply_f_ss, 2, 0.25, alloc);

  CASPT2Options c_opt;
  c_opt.variant = CASPT2Variant::kSS;
  c_opt.full_fock = true;
  const auto pt1 = RunCASPT2<double>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_NEAR(pt1.e_total, l0_pt1.energies[0], 1e-10);

  c_opt.shift_kind = CASPT2ShiftKind::kReal;
  c_opt.shift = 0.25;
  const auto pt1_real = RunCASPT2<double>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_NEAR(pt1_real.e_total, l0_pt1_real.energies[0], 1e-10);

  c_opt.shift_kind = CASPT2ShiftKind::kImaginary;
  c_opt.shift = 0.25;
  const auto pt1_imag = RunCASPT2<double>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_NEAR(pt1_imag.e_total, l0_pt1_imag.energies[0], 1e-10);

  c_opt.shift_kind = CASPT2ShiftKind::kNone;
  c_opt.shift = 0.0;
  c_opt.ipea_kind = CASPT2IPEAKind::kScalarOpenMolcas;
  c_opt.ipea_shift = 0.25;
  const auto pt1_ipea = RunCASPT2<double>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_TRUE(std::isfinite(pt1_ipea.e_total));
  EXPECT_GT(std::abs(pt1_ipea.e_total - pt1.e_total), 1e-6);

  // --- M3: Scalar Multistate PT2 + Exact Rotation Invariance ---
  const auto l0_msfic2 = L0SolveMSMRPT2Oracle<double>(
      l0_s2, ext2, apply_h, apply_hd_sa, 0, 0.0, alloc);
  const auto l0_xms2 = L0SolveMSMRPT2Oracle<double>(
      l0_s2, ext2, apply_h, apply_f_sa, 0, 0.0, alloc);

  n_opt.variant = NEVPT2Variant::kMSFIC_MSMR;
  const auto msfic2 = RunNEVPT2<double>(ints, ref2, n_opt, alloc, ctx);
  const auto msfic2_rot = RunNEVPT2<double>(ints, ref2_rot, n_opt, alloc, ctx);
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_NEAR(msfic2.total_energies.Span()[r], l0_msfic2.energies[r], 1e-10);
    EXPECT_NEAR(msfic2_rot.total_energies.Span()[r],
                msfic2.total_energies.Span()[r], 1e-10);
  }

  n_opt.variant = NEVPT2Variant::kQDSCVanVleck;
  const auto qd2_vv = RunNEVPT2<double>(ints, ref2, n_opt, alloc, ctx);
  n_opt.variant = NEVPT2Variant::kQDSCBloch;
  const auto qd2_bl = RunNEVPT2<double>(ints, ref2, n_opt, alloc, ctx);
  EXPECT_LT(qd2_bl.effective_report.biorthogonality_defect, 1e-12);
  EXPECT_TRUE(std::isfinite(qd2_vv.total_energies.Span()[0]));

  CASPT2Options xms_opt;
  xms_opt.variant = CASPT2Variant::kXMS;
  xms_opt.contraction = CASPT2Contraction::kMSMR;
  xms_opt.full_fock = true;
  const auto xms2 = RunCASPT2<double>(ints, ref2, xms_opt, alloc, ctx);
  const auto xms2_rot = RunCASPT2<double>(ints, ref2_rot, xms_opt, alloc, ctx);
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_NEAR(xms2.total_energies.Span()[r], l0_xms2.energies[r], 1e-10);
    EXPECT_NEAR(xms2_rot.total_energies.Span()[r],
                xms2.total_energies.Span()[r], 1e-10);
  }

  // --- M4: Scalar FIC-MRCISD (+Q) 1-Root & 2-Root ---
  const auto l0_ci1 = L0SolveMRCISDOracle<double>(l0_s1, ext1, apply_h, alloc);
  const auto l0_ci2 = L0SolveMRCISDOracle<double>(l0_s2, ext2, apply_h, alloc);

  MRCIOptions m_opt;
  const auto ci1 = RunMRCI<double>(ints, ref1, m_opt, alloc, ctx);
  EXPECT_NEAR(ci1.e_variational, l0_ci1.energies[0], 1e-10);
  EXPECT_NEAR(ci1.ref_weight, l0_ci1.ref_weights[0], 1e-10);
  EXPECT_NEAR(ci1.e_plus_q, l0_ci1.plus_q_energies[0], 1e-10);

  const auto ci2 = RunMRCI<double>(ints, ref2, m_opt, alloc, ctx);
  const auto ci2_rot = RunMRCI<double>(ints, ref2_rot, m_opt, alloc, ctx);
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_NEAR(ci2.variational_energies.Span()[r], l0_ci2.energies[r], 1e-10);
    EXPECT_NEAR(ci2.ref_weights.Span()[r], l0_ci2.ref_weights[r], 1e-9);
    EXPECT_NEAR(ci2.davidson_q_energies.Span()[r], l0_ci2.plus_q_energies[r],
                1e-9);
    EXPECT_NEAR(ci2_rot.variational_energies.Span()[r],
                ci2.variational_energies.Span()[r], 1e-10);
  }

  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc

int main(int argc, char** argv) {
  const char* env = std::getenv("AUTOQC_ICMR_TEST_MPI");
  const bool use_mpi = env != nullptr && env[0] == '1';
  autoqc::Runtime runtime(
      autoqc::RuntimeOptions{
          .use_mpi = use_mpi,
          .topology = {.max_ranks_per_node = 2,
                       .node_threads = 4,
                       .node_memory_bytes = 512UZ * 1024 * 1024}},
      &argc, &argv);
  testing::InitGoogleTest(&argc, argv);
  const auto result = RUN_ALL_TESTS();
  runtime.Shutdown();
  return result;
}
