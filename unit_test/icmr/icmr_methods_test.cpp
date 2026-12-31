#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "caspt2/caspt2.hpp"
#include "ci/casci.hpp"
#include "ci/fcisolver.hpp"
#include "ci/rdm_layout.hpp"
#include "ci/space.hpp"
#include "df.hpp"
#include "hamiltonian.hpp"
#include "ic/active_space.hpp"
#include "ic/driver.hpp"
#include "ic/equations.hpp"
#include "ic/integrals.hpp"
#include "ic/iteration.hpp"
#include "ic/mrcisd_kernels.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "icmr/l0_method_oracle.hpp"
#include "icmr/l0_oracle.hpp"
#include "mcscf/active.hpp"
#include "mcscf/mcscf.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "mrci/external_integrals.hpp"
#include "mrci/mrci.hpp"
#include "nevpt2/nevpt2.hpp"
#include "nevpt2/plan.hpp"
#include "orbitals/prepared.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/guess.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "scf/symmetry.hpp"  // IWYU pragma: keep (point-group MethodBindingTraits)
#include "scf/x2c.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"
#include "wick/integrals.hpp"
#include "wick/multireference.hpp"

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

  {
    const std::array tuples{ICExternalTuple{{0, 1, 0, 1}, 4}};
    std::array<C, 16> data{};
    data[4] = {1., 2.};
    data[5] = {3., -4.};
    std::array<std::optional<NDArray<const C>>, kICSpinorChannelCount> channels;
    std::array<C, 1> result{};
    const NDArray<C, 2> out(result, {1, 1});
    for (auto step : {-1, 1}) {
      const NDArray<const C, 4> v(data, {2, 2, 2, 2}, {8, 4, 2, step},
                                  step < 0 ? 1UZ : 0UZ);
      channels[0] = v.AsDynamic().Conjugate();
      result[0] = 0.;
      ICGatherChannelsToClass<C>(as<std::size_t>(ICSector::kCCVV), tuples,
                                 sys.dims, channels, out);
      EXPECT_EQ(result[0], std::conj(data[step < 0 ? 4 : 5]));
    }
  }

  const bool use_mpi = ICMRMethodsUseMpi();
  Runtime runtime(
      RuntimeOptions{.use_mpi = use_mpi,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 512UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  ExecutionContext* ctx = use_mpi ? &context : nullptr;

  BudgetAllocator budget(SystemAllocator(), 128UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();

  // An odd number of CCVV tuples crosses the parallel row threshold.
  // Repeated lifts replace the amplitudes. Gather and projection are additive.
  {
    using Meta = ICSpinorMRCISDSigmaMeta;
    struct OutputView {
      NDArray<const C> amplitudes;
      bool HasOutput(std::size_t i) const {
        return i == Meta::kOutputIndex[0];
      }
      NDArray<const C> Output(std::size_t) const {
        return amplitudes;
      }
    };
    ICMOIntegrals<C> ints;
    ints.dims = {11, 1, 50};
    PmrResource arena(alloc);
    std::pmr::vector<ICActiveBasis<C>> bases(&arena);
    bases.reserve(ICClassCount<C>());
    for (auto i = 0UZ; i < ICClassCount<C>(); ++i) {
      bases.emplace_back(&arena);
    }
    constexpr auto cc = as<std::size_t>(ICSector::kCCVV);
    auto& b = bases[cc];
    b.tuples = ICEnumerateExternalTuples<C>(cc, ints.dims, {}, {}, &arena);
    b.n_tuples = b.tuples.size();
    b.d_raw = 2;
    b.r = 1;
    b.transform = AllocateSolverBuffer<C>(alloc, 2);
    b.transform.Data()[0] = C(0, 1);
    b.transform.Data()[1] = C(1, 0);
    auto x = AllocateSolverBuffer<C>(alloc, b.n_tuples);
    auto y = AllocateSolverBuffer<C>(alloc, b.n_tuples);
    ExecutionPolicy policy;
    if (EinsumExecutionPolicy{}.AllowsOuter()) {
      policy.mode = ExecutionMode::kOuterParallel;
      policy.max_threads =
          std::min({2, context.ThreadLimit(), DefaultThreadLimit()});
    }
    auto local = context.Local(policy);
    ICIterationChannels<C> map(ints, bases, 2, alloc, &local);
    for (auto phase : {1., -1.}) {
      for (auto i = 0UZ; i < x.Size(); ++i) {
        x.Data()[i] = {as<double>(i), phase};
      }
      std::ranges::fill(y.Span(), C{1});
      map.Lift(x.Span());
      for (auto ket : {0UZ, 1UZ, 0UZ}) {
        map.Gather<Meta>(ket, OutputView{map.Amplitudes(ket)[0]});
      }
      map.ProjectAdd(y.Span());
      EXPECT_TRUE(std::ranges::equal(y.Span(), x.Span(), [](C out, C in) {
        return out == C{1} + 3. * in;
      }));
    }
    local.Close();
  }

  if (ctx && ctx->Size() > 1) {
    ICWithSolverSpace<C>(
        ctx, alloc, 1,
        [&](const auto& space, ICDistributedCoordinates<C>* coordinates) {
          const auto count = space.StorageElements(1);
          EXPECT_EQ(count, ctx->Rank() == 0 ? 1UZ : 0UZ);
          std::array<C, 1> local{C{2, -3}}, full{};
          coordinates->Collect(std::span(local).first(count), full);
          EXPECT_EQ(full[0], local[0]);
          coordinates->ApplyAdditive(
              [](auto src, auto dst) { dst[0] = src[0]; },
              std::span(local).first(count), std::span(full).first(count));
          if (count) {
            EXPECT_EQ(full[0], as<double>(ctx->Size()) * local[0]);
          }
        });
  }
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
        if ((mask & (1u << (n_i + p))) != 0u) {
          word |= (CIDeterminantSpace::Word{1} << p);
        }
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
  ref2.sa_weights.Span()[0] = 0.7;
  ref2.sa_weights.Span()[1] = 0.3;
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
  const std::array<C, 4> u_rot{C{std::cos(th), 0.0},
                               -std::conj(ph) * std::sin(th), ph * std::sin(th),
                               C{std::cos(th), 0.0}};
  const auto ref2_rot =
      ref2.RotateStates(NDArray<const C, 2>(u_rot, {2, 2}), ints, alloc, ctx);

  EXPECT_TRUE(ref2_rot.has_immutable_sa_rdm1);
  EXPECT_GT(std::abs(ref2_rot.sa_weight_matrix.Data()[1]), 1e-3);
  for (std::size_t i = 0; i < ref2.sa_rdm1.Size(); ++i) {
    EXPECT_NEAR(std::abs(ref2_rot.sa_rdm1.Data()[i] - ref2.sa_rdm1.Data()[i]),
                0., 1e-13);
  }
  // Build L0 exact Hilbert-space contracted spans (1-state and 2-state)
  const std::vector<std::vector<C>> l0_s1{sys.cas_states[0]};
  const std::vector<std::vector<C>> l0_s2{sys.cas_states[0], sys.cas_states[1]};
  const auto ext1 = L0OrthonormalizeSpan<C>(
      L0BuildSpinorContractedSpan(sys, l0_s1), 1e-12, alloc);
  const auto ext2 = L0OrthonormalizeSpan<C>(
      L0BuildSpinorContractedSpan(sys, l0_s2), 1e-12, alloc);

  const auto apply_h = [&](std::span<const C> ket, std::span<C> out) {
    sys.ApplyHamiltonianAdd(ket, out, true);
  };
  const auto r1_0 = ref1.ComputeRDM(0, 0, 1, alloc, ctx);
  const auto fock_ss =
      sys.ComputeFock(std::span<const C>(r1_0.rdm1.Span().data(), n_a * n_a));
  const auto fock_sa = sys.ComputeFock(
      std::span<const C>(ref2.sa_rdm1.Span().data(), n_a * n_a));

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

  n_opt.variant = NEVPT2Variant::kMSFICMSMR;
  const auto msfic1_mr = RunNEVPT2<C>(ints, ref1, n_opt, alloc, ctx);
  n_opt.variant = NEVPT2Variant::kMSFICSSSR;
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
  EXPECT_GT(pt1.profile.memory.integral_bytes, 0UZ);
  EXPECT_EQ(pt1.profile.operator_applications, pt1.total_iterations + 1);
  EXPECT_GT(std::abs(pt1.fock_e0.Span()[0] - (pt1.e_ref - ints.e_closed)),
            1e-4);

  c_opt.shift_kind = CASPT2ShiftKind::kReal;
  c_opt.shift = 0.25;
  const auto pt1_real = RunCASPT2<C>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_NEAR(pt1_real.e_total, l0_pt1_real.energies[0], 1e-10);

  c_opt.shift_kind = CASPT2ShiftKind::kImaginary;
  c_opt.shift = 0.25;
  const auto pt1_imag = RunCASPT2<C>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_NEAR(pt1_imag.e_total, l0_pt1_imag.energies[0], 1e-10);
  EXPECT_EQ(pt1_imag.profile.root_written_bytes, 0UZ);
  EXPECT_EQ(pt1_imag.profile.root_read_bytes, 0UZ);
#if defined(AUTOQC_USE_HDF5)
  {
    auto disk = c_opt;
    disk.execution.storage = ICStorage::kOutOfCore;
    disk.gmres_restart = 3;
    const auto streamed = RunCASPT2<C>(ints, ref1, disk, alloc, ctx);
    EXPECT_NEAR(streamed.e_total, l0_pt1_imag.energies[0], 1e-10);
    EXPECT_NEAR(streamed.e_projected, pt1_imag.e_projected, 1e-10);
    EXPECT_NEAR(streamed.e_shift_correction, pt1_imag.e_shift_correction,
                1e-10);
    EXPECT_GT(streamed.profile.root_written_bytes, 0UZ);
    EXPECT_GT(streamed.profile.root_read_bytes, 0UZ);
    EXPECT_GT(streamed.profile.history_read_bytes, 0UZ);
    EXPECT_GT(streamed.profile.history_written_bytes, 0UZ);
  }
#endif

  // Spinor diagonal IPEA smoke test (modifies energy cleanly)
  c_opt.shift_kind = CASPT2ShiftKind::kNone;
  c_opt.shift = 0.0;
  c_opt.ipea_kind = CASPT2IPEAKind::kSpinorDiagonal;
  c_opt.ipea_shift = 0.25;
  const auto pt1_ipea = RunCASPT2<C>(ints, ref1, c_opt, alloc, ctx);
  EXPECT_TRUE(std::isfinite(pt1_ipea.e_total));
  EXPECT_GT(std::abs(pt1_ipea.e_total - pt1.e_total), 1e-6);

  // --- M3: Multistate PT2 (QD-SC, MS-FIC, MS/XMS-CASPT2) + Rotation Invariance
  // ---
  const auto l0_msfic2 =
      L0SolveMSMRPT2Oracle<C>(l0_s2, ext2, apply_h, apply_hd_sa, 0, 0.0, alloc);
  const auto l0_msfic2_sh =
      L0SolveMSMRPT2Oracle<C>(l0_s2, ext2, apply_h, apply_hd_sa, 1, 0.2, alloc);
  const auto l0_xms2 =
      L0SolveMSMRPT2Oracle<C>(l0_s2, ext2, apply_h, apply_f_sa, 0, 0.0, alloc);
  const auto l0_xms2_sh =
      L0SolveMSMRPT2Oracle<C>(l0_s2, ext2, apply_h, apply_f_sa, 1, 0.2, alloc);

  n_opt.variant = NEVPT2Variant::kMSFICMSMR;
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
  n_opt.variant = NEVPT2Variant::kMSFICSSSR;
  const auto msfic2_sr = RunNEVPT2<C>(ints, ref2, n_opt, alloc, ctx);
  EXPECT_TRUE(std::isfinite(msfic2_sr.total_energies.Span()[0]));

  n_opt.variant = NEVPT2Variant::kQDSCVanVleck;
  const auto qd2_vv = RunNEVPT2<C>(ints, ref2, n_opt, alloc, ctx);
  n_opt.variant = NEVPT2Variant::kQDSCBloch;
  // On a general complex non-Kramers Hamiltonian, Bloch H_eff is genuinely
  // complex non-Hermitian (Im(H_01 * H_10) != 0), so eigenvalues can acquire a
  // small imaginary component; audit residuals, biorthogonality, and imag
  // bound.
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
  auto ms_options = xms_opt;
  ms_options.variant = CASPT2Variant::kMS;
  const auto ms = RunCASPT2<C>(ints, ref2, ms_options, alloc, ctx);
  const auto exact_ms = L0SolveMSMRPT2Oracle<C>(
      l0_s2, ext2, apply_h, apply_f_sa, 0, 0.0, alloc, false);
  EXPECT_FALSE(ms.rotated_model_fock);
  EXPECT_EQ(ms.reference_rotation.Size(), 0UZ);
  EXPECT_EQ(ms.fock_policy, CASPT2FockPolicy::kEnsemble);
  ASSERT_EQ(xms2.reference_rotation.Size(), 4UZ);
  for (std::size_t j = 0; j < 2; ++j) {
    EXPECT_NEAR(ms.total_energies.Data()[j], exact_ms.energies[j], 1e-10);
    for (std::size_t i = 0; i < 2; ++i) {
      const auto& u = xms2.reference_rotation;
      const auto residual = ms.f_model.Data()[2 * i] * u.Data()[j] +
                            ms.f_model.Data()[2 * i + 1] * u.Data()[2 + j] -
                            u.Data()[2 * i + j] * xms2.fock_e0.Data()[j];
      EXPECT_LT(std::abs(residual), 1e-11);
    }
  }
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_NEAR(xms2.total_energies.Span()[r], l0_xms2.energies[r], 1e-10);
    EXPECT_NEAR(xms2_rot.total_energies.Span()[r],
                xms2.total_energies.Span()[r], 1e-10);
  }

  xms_opt.shift_kind = CASPT2ShiftKind::kReal;
  xms_opt.shift = 0.2;
  const auto xms2_sh = RunCASPT2<C>(ints, ref2, xms_opt, alloc, ctx);
  for (std::size_t r = 0; r < 2; ++r) {
    EXPECT_NEAR(xms2_sh.total_energies.Span()[r], l0_xms2_sh.energies[r],
                1e-10);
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
#if defined(AUTOQC_USE_HDF5)
  // The active-Fock Wick worker and the resident class matrices overlap.
  constexpr ICSpaceDimensions dims{
      .n_inactive = 2, .n_active = 6, .n_external = 2};
  const auto placement = [&](std::size_t limit) {
    return ICIterationPreflight<C>(
        dims, 2, ICIntegralDemand::kCASPT2, ICRDMStorageLayout::kFullPacked,
        limit, ICStorage::kAuto, {}, 0,
        ICSpinorActiveWorkerBytes(dims.n_active, true, false, true));
  };
  EXPECT_TRUE(placement(9'500'000).stream_active_matrices);
  EXPECT_FALSE(placement(32UZ << 20).stream_active_matrices);
  auto disk_mrci = m_opt;
  disk_mrci.execution.storage = ICStorage::kOutOfCore;
  disk_mrci.execution.rdm_layout = RDMLayoutPolicy::kPartialPacked;
  const auto disk_ci = RunMRCI<C>(ints, ref2, disk_mrci, alloc, ctx);
  EXPECT_GT(disk_ci.profile.rdm_written_bytes, 0UZ);
  EXPECT_GT(disk_ci.profile.history_written_bytes, 0UZ);
  EXPECT_GT(disk_ci.profile.history_read_bytes, 0UZ);
  EXPECT_GT(disk_ci.profile.class_read_bytes, 0UZ);
  EXPECT_GT(disk_ci.profile.class_written_bytes, 0UZ);
  EXPECT_GT(disk_ci.profile.eri_written_bytes, 0UZ);
  EXPECT_GE(disk_ci.profile.eri_read_bytes, disk_ci.profile.eri_written_bytes);
  EXPECT_EQ(disk_ci.profile.eri_written_bytes,
            disk_ci.profile.eri_packed_bytes);
  EXPECT_EQ(as<std::size_t>(
                context.Sum(as<double>(disk_ci.profile.local_solver_elements))),
            disk_ci.total_dimension);
  EXPECT_GE(disk_ci.profile.rdm_read_bytes, disk_ci.profile.rdm_written_bytes);
  EXPECT_EQ(disk_ci.profile.preparation.rdm_calls,
            as<std::size_t>(
                context.Sum(as<double>(disk_ci.profile.local_rdm_pairs))));
  EXPECT_LE(disk_ci.profile.wick_plan_builds, 4UZ);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_NEAR(disk_ci.variational_energies.Data()[i], l0_ci2.energies[i],
                1e-10);
  }
  auto disk_cas = xms_opt;
  disk_cas.shift_kind = CASPT2ShiftKind::kNone;
  disk_cas.shift = 0;
  disk_cas.contraction = CASPT2Contraction::kMSMR;
  disk_cas.execution = disk_mrci.execution;
  const auto pt = RunCASPT2<C>(ints, ref2, disk_cas, alloc, ctx);
  EXPECT_GT(pt.profile.rdm_written_bytes, 0UZ);
  EXPECT_GT(pt.profile.history_written_bytes, 0UZ);
  EXPECT_GT(pt.profile.history_read_bytes, 0UZ);
  EXPECT_GT(pt.profile.class_read_bytes, 0UZ);
  EXPECT_GT(pt.profile.class_written_bytes, 0UZ);
  EXPECT_GT(pt.profile.root_read_bytes, 0UZ);
  EXPECT_GT(pt.profile.root_written_bytes, 0UZ);
  EXPECT_GE(pt.profile.rdm_read_bytes, pt.profile.rdm_written_bytes);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_NEAR(pt.total_energies.Data()[i], l0_xms2.energies[i], 1e-10);
  }
  auto shifted_sr = disk_cas;
  shifted_sr.variant = CASPT2Variant::kXMS;
  shifted_sr.contraction = CASPT2Contraction::kSSSR;
  shifted_sr.shift_kind = CASPT2ShiftKind::kReal;
  shifted_sr.shift = 0.2;
  const auto disk_sr = RunCASPT2<C>(ints, ref2, shifted_sr, alloc, ctx);
  shifted_sr.execution.storage = ICStorage::kInCore;
  const auto resident_sr = RunCASPT2<C>(ints, ref2, shifted_sr, alloc, ctx);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(std::abs(disk_sr.h_eff.Data()[i] - resident_sr.h_eff.Data()[i]),
                0, 1e-11);
  }
  EXPECT_GT(disk_sr.profile.root_written_bytes, 0UZ);
  EXPECT_GT(disk_sr.profile.class_read_bytes, 0UZ);
  auto short_solve = disk_cas;
  short_solve.max_iterations = short_solve.gmres_restart = 1;
  short_solve.residual_tolerance = 1e-14;
  EXPECT_THROW((void)RunCASPT2<C>(ints, ref2, short_solve, alloc, ctx),
               ArrayError);
  disk_mrci.execution.memory_budget_bytes = 1;
  EXPECT_THROW((void)RunMRCI<C>(ints, ref2, disk_mrci, alloc, ctx), ArrayError);
#endif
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

TEST(ICMRMethods, IPEAShiftOfOneElectronPromotion) {
  BudgetAllocator memory(SystemAllocator(), 32UZ << 20);
  const auto alloc = memory.GetAllocator();
  const auto run = [&]<class T>() {
    constexpr bool scalar = std::same_as<T, double>;
    constexpr std::size_t active = scalar ? 1 : 2, n = active + 1;
    const auto amplitude = 1 / std::sqrt(as<double>(active));
    std::array<T, n * n> h{};
    std::array<T, n * n * n * n> eri{};
    for (std::size_t i = 0; i < active; ++i) {
      h[i * n + i] = -1;
      h[i * n + active] = h[active * n + i] = 0.2 * amplitude;
    }
    h.back() = 1;
    const auto ints = ICMOIntegrals<T>::FromExplicitMO(
        {0, active, 1}, 0, {h, {n, n}}, {eri, {n, n, n, n}},
        ICIntegralDemand::kCASPT2, alloc);
    ICReference<T> state;
    state.n_active = state.ci_dim = active;
    state.n_act_elec = state.n_states = 1;
    if constexpr (scalar) {
      state.n_act_alpha = 1;
    }
    state.sa_weights = AllocateSolverBuffer<double>(alloc, 1);
    state.sa_weights.Data()[0] = 1;
    state.ci_vectors = AllocateSolverBuffer<T>(alloc, active);
    std::ranges::fill(state.ci_vectors.Span(), T(amplitude));
    state.PopulateReferenceHamiltonian(ints, alloc, nullptr);
    CASPT2Options options;
    options.ipea_kind = scalar ? CASPT2IPEAKind::kScalarOpenMolcas
                               : CASPT2IPEAKind::kSpinorDiagonal;
    options.ipea_shift = 0.3;
    // The scalar primitive E_ra E_aa has one particle and two hole roles.
    // The spinor diagonal has two equally occupied, norm-one-half primitives.
    const double gap = 2 + options.ipea_shift * (scalar ? 1.5 : 0.25);
    EXPECT_NEAR(RunCASPT2<T>(ints, state, options, alloc).e_total,
                -1 - 0.04 / gap, 1e-11);
  };
  run.template operator()<double>();
  run.template operator()<std::complex<double>>();
}

TEST(ICMRMethods, InPlaceExternalLadderKeepsBothPairParities) {
  constexpr auto n = 8UZ, rhs = 10UZ;
  const WickRealPairLadder ladder(n, {});
  const auto eri = [](auto a, auto b, auto c, auto d) {
    return std::cos(
        as<double>((1 + a + b + a * b) * (1 + c + d + c * d) + a + b + c + d));
  };
  std::array<double, n * n * n * n> raw{};
  std::array<double, n * n * rhs> x{}, y{};
  for (auto i = 0UZ; i < raw.size(); ++i) {
    raw[i] = eri(i / (n * n * n), i / (n * n) % n, i / n % n, i % n);
  }
  for (auto i = 0UZ; i < x.size(); ++i) {
    x[i] = std::sin(as<double>(i));
  }
  const auto saved = raw;
  EXPECT_FALSE(ladder.FitsDense(rhs + 1));
  EXPECT_THROW(ladder.RecoupleInPlace(raw, rhs + 1), ArrayError);
  EXPECT_EQ(raw, saved);
  auto panel = ladder.RecoupleInPlace(raw, rhs);
  ASSERT_FALSE(panel.empty());
  const std::array shape{n, n, 1UZ, rhs};
  const NDArray<const double, 4> in(x, shape);
  const NDArray<double, 4> out(y, shape);
  ladder.Apply(in.AsDynamic(), out.AsDynamic(), 1., 0., panel);
  for (auto i = 0UZ; i < n * n; ++i) {
    for (auto k = 0UZ; k < rhs; ++k) {
      double expected = 0.;
      for (auto j = 0UZ; j < n * n; ++j) {
        expected += eri(i / n, j / n, i % n, j % n) * x[j * rhs + k];
      }
      EXPECT_NEAR(y[i * rhs + k], expected, 1e-12);
    }
  }
}

TEST(ICMRMethods, ExternalSpinorLadderMatchesFullDomain) {
  using T = std::complex<double>;
  constexpr auto n = 12UZ, rhs = 19UZ, pairs = n * (n - 1) / 2;
  constexpr auto minimal = pairs * sizeof(std::array<std::size_t, 2>) +
                           pairs * (pairs + 1) / 2 * sizeof(T);
  const auto element = [](auto a, auto b, auto c, auto d) {
    const double ab = as<double>(a) - as<double>(b),
                 cd = as<double>(c) - as<double>(d);
    return T{1, as<double>(a + b) - as<double>(c + d)} * (ab * cd / 4096.);
  };
  const T alpha{.7, -.2}, beta{.1, .3};
  const auto alloc = SystemAllocator();
  auto x = AllocateSolverBuffer<T>(alloc, n * n * rhs);
  auto y = AllocateSolverBuffer<T>(alloc, x.Size());
  for (auto i = 0UZ; i < x.Size(); ++i) {
    x.Data()[i] = {.01 * as<double>(i % 37), .02 * as<double>(i % 13)};
  }
  // A full first block, a short final block and multiple RHS columns.
  for (const auto spare : {0UZ, 20UZ, 65UZ}) {
    BudgetAllocator memory(alloc, minimal + spare * pairs * sizeof(T));
    ICExternalLadder<T> ladder(n, memory.GetAllocator(), nullptr, {},
                               memory.AvailableBytes());
    ladder.Publish([&](auto a, auto b, auto emit) {
      emit([&](auto c, auto d) { return element(a, b, c, d); });
    });
    std::ranges::fill(y.Span(), T{1});
    const NDArray<const T, 4> in(x.Span(), {n, n, 1, rhs});
    NDArray<T, 4> out(y.Span(), {n, n, 1, rhs});
    ladder.Apply(in.AsDynamic(), out.AsDynamic(), alpha, beta);
    for (auto i = 0UZ; i < n * n; ++i) {
      std::array<T, rhs> expected{};
      for (auto j = 0UZ; j < n * n; ++j) {
        const auto w = element(i / n, i % n, j / n, j % n);
        ASSERT_EQ(ladder.ReadValue(i / n, i % n, j / n, j % n), w);
        for (auto k = 0UZ; k < rhs; ++k) {
          expected[k] += w * x.Data()[j * rhs + k];
        }
      }
      for (auto k = 0UZ; k < rhs; ++k) {
        ASSERT_LT(
            std::abs(y.Data()[i * rhs + k] - (alpha * expected[k] + beta)),
            1e-13);
      }
    }
    // Same external integral with an explicitly odd spectator pair. Exercise
    // a short last panel, diagonal zeros and the signs of both exchanges.
    constexpr auto d = 4UZ;
    auto antisymmetric = AllocateSolverBuffer<T>(alloc, n * n * d * d);
    std::copy_n(x.Data(), antisymmetric.Size(), antisymmetric.Data());
    NDArray<T, 4> odd(antisymmetric.Span(), {n, n, d, d});
    for (auto i = 0UZ; i < n * n; ++i) {
      for (auto a = 0UZ; a < d; ++a) {
        for (auto b = 0UZ; b <= a; ++b) {
          auto& ab = odd.At({i / n, i % n, a, b});
          if (a == b) {
            ab = {};
          } else {
            odd.At({i / n, i % n, b, a}) = -ab;
          }
        }
      }
    }
    auto full = AllocateSolverBuffer<T>(alloc, odd.Size());
    const NDArray<T, 4> packed(y.Span().first(odd.Size()), {n, n, d, d});
    const NDArray<T, 4> dense(full.Span(), {n, n, d, d});
    FillInto(dense, T{1});
    FillInto(packed, T{1});
    const auto input = odd.AsConst();
    ladder.Apply(input.AsDynamic(), dense.AsDynamic(), alpha, beta);
    ladder.Apply(input.AsDynamic(), packed.AsDynamic(), alpha, beta, true);
    for (auto i = 0UZ; i < odd.Size(); ++i) {
      ASSERT_LT(std::abs(packed.data()[i] - dense.data()[i]), 1e-13);
    }
  }
}

TEST(ICMRMethods, FourElectronSpinorReferenceAndUncoupledRoot) {
  using C = std::complex<double>;
  BudgetAllocator memory(SystemAllocator(), 64UZ << 20);
  const auto alloc = memory.GetAllocator();
  constexpr ICSpaceDimensions dims{0, 4, 1};
  std::array<C, 25> h{};
  for (std::size_t i = 0; i < 4; ++i) {
    h[i * 5 + i] = as<double>(i) - 4;
  }
  h[24] = 1;
  h[19] = C{0, 0.2};
  h[23] = std::conj(h[19]);
  const std::array<C, 625> eri{};
  const auto ints = ICMOIntegrals<C>::FromExplicitMO(
      dims, 0, {h, {5, 5}}, {eri, {5, 5, 5, 5}}, ICIntegralDemand::kMRCISDFull,
      alloc);
  ICReference<C> ref;
  ref.n_active = ref.n_act_elec = 4;
  ref.n_states = ref.ci_dim = 1;
  ref.sa_weights = AllocateSolverBuffer<double>(alloc, 1);
  ref.sa_weights.Data()[0] = 1;
  ref.ci_vectors = AllocateSolverBuffer<C>(alloc, 1);
  ref.ci_vectors.Data()[0] = 1;
  ref.PopulateReferenceHamiltonian(ints, alloc, nullptr);
  const auto rdm = ref.ComputeRDM(0, 0, 4, alloc, nullptr);
  const auto rank4 =
      rdm.BindRDMLeaf<8>(4, ints.SpaceFor(MROrbitalDomain::kActive));
  EXPECT_NEAR(
      std::abs(rank4.Read(std::array<std::size_t, 8>{0, 1, 2, 3, 0, 1, 2, 3})),
      1, 1e-13);
  CASPT2Options pt;
  pt.semicanonicalize = false;
  EXPECT_NEAR(RunCASPT2<C>(ints, ref, pt, alloc).e_total, -10.02, 1e-11);
  MRCIOptions ci;
  ci.semicanonicalize = false;
  ci.nroots = 3;
  const auto result = RunMRCI<C>(ints, ref, ci, alloc);
  // The reference and its last occupied-to-external promotion form a 2x2 block.
  EXPECT_NEAR(result.e_variational, -9 - std::sqrt(1.04), 1e-11);
  EXPECT_NEAR(result.variational_energies.Data()[2], -7, 1e-11);
  EXPECT_FALSE(result.HasReferenceProjection(2));
  EXPECT_TRUE(std::isnan(result.relaxed_ref_energies.Data()[2]));
  EXPECT_TRUE(std::isnan(result.renormalized_q_energies.Data()[2]));

  // Two occupied spatial orbitals, one virtual, and a 0.4 Eh virtual-pair
  // repulsion.
  const auto closed_shell = [&]<class T>() {
    constexpr auto spin = std::same_as<T, double> ? 1UZ : 2UZ;
    constexpr std::size_t n = 3 * spin;
    constexpr ICSpaceDimensions shape{0, 2 * spin, spin};
    std::array<T, n * n> one{};
    std::array<T, n * n * n * n> two{};
    for (std::size_t i = 0; i < spin; ++i) {
      one[i * n + i] = -2;
      one[(i + spin) * n + i + spin] = -1;
      one[(i + 2 * spin) * n + i + 2 * spin] = 1;
      one[(i + spin) * n + i + 2 * spin] = one[(i + 2 * spin) * n + i + spin] =
          0.2;
    }
    if constexpr (spin == 1) {
      two.back() = 0.4;
    } else {
      for (std::size_t a = 4; a < 6; ++a) {
        const auto b = 9 - a;
        two[((a * n + b) * n + a) * n + b] = 0.4;
        two[((a * n + b) * n + b) * n + a] = -0.4;
      }
    }
    const auto mo = ICMOIntegrals<T>::FromExplicitMO(
        shape, 0, {one, {n, n}}, {two, {n, n, n, n}},
        ICIntegralDemand::kMRCISDFull, alloc);
    ICReference<T> state;
    state.n_active = 2 * spin;
    state.n_act_elec = 4;
    if constexpr (spin == 1) {
      state.n_act_alpha = state.n_act_beta = 2;
    }
    state.n_states = state.ci_dim = 1;
    state.sa_weights = AllocateSolverBuffer<double>(alloc, 1);
    state.sa_weights.Data()[0] = 1;
    state.ci_vectors = AllocateSolverBuffer<T>(alloc, 1);
    state.ci_vectors.Data()[0] = 1;
    state.PopulateReferenceHamiltonian(mo, alloc, nullptr);
    return std::array{RunCASPT2<T>(mo, state, pt, alloc).e_total,
                      RunMRCI<T>(mo, state, {}, alloc).e_variational};
  };
  const auto scalar = closed_shell.template operator()<double>();
  const auto spinor = closed_shell.template operator()<C>();
  // The single and double gaps are 2 and 4. Both the reference-to-single
  // source and the single-to-double Fock coupling have squared norm 0.08.
  EXPECT_NEAR(scalar[0], -6 - 0.08 / (2 - 0.08 / 4), 1e-11);
  EXPECT_NEAR(scalar[0], spinor[0], 1e-11);
  EXPECT_NEAR(scalar[1], spinor[1], 1e-11);
  // The full singlet Hamiltonian has diagonal (-6,-4,-1.6) and adjacent
  // coupling sqrt(2)*0.2.
  const auto e = scalar[1];
  EXPECT_LT(e, -6);
  EXPECT_NEAR((e + 6) * ((e + 4) * (e + 1.6) - 0.08) - 0.08 * (e + 1.6), 0,
              1e-10);
}

TEST(ICMRMethods, ScalarAllMethodsMatchHilbertOracleAndRotationInvariance) {
  // Real spatial system: n_I=2, n_A=2, n_E=2 (12 spin-orbitals), N_act=(1a, 1b)
  const auto sys = L0ScalarSystem::CreateRandom(2, 2, 2, 1, 1, 0x27182818ULL);
  const auto n = sys.dims.Total();
  const auto n_i = sys.dims.n_inactive;
  const auto n_a = sys.dims.n_active;

  const bool use_mpi = ICMRMethodsUseMpi();
  Runtime runtime(
      RuntimeOptions{.use_mpi = use_mpi,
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
        if ((mask & (1u << (2 * (n_i + p)))) != 0u) {
          wa |= (CIDeterminantSpace::Word{1} << p);
        }
        if ((mask & (1u << (2 * (n_i + p) + 1))) != 0u) {
          wb |= (CIDeterminantSpace::Word{1} << p);
        }
      }
      // Compute Jordan-Wigner permutation sign between interleaved (a,b) in L0
      // and separated (alpha-first, beta-second) in AutoQC product
      // determinants!
      int sign = 1;
      for (std::size_t pa = 0; pa < n_a; ++pa) {
        if ((wa & (CIDeterminantSpace::Word{1} << pa)) == 0) {
          continue;
        }
        for (std::size_t pb = 0; pb < pa; ++pb) {
          if ((wb & (CIDeterminantSpace::Word{1} << pb)) != 0) {
            sign = -sign;
          }
        }
      }
      const std::array ba{wa}, bb{wb};
      const auto ia = up.RankOccupation(ba);
      const auto ib = dn.RankOccupation(bb);
      out[ia * nb + ib] = as<double>(sign) * full_vec[sys.cas_det_indices[idx]];
    }
    return out;
  };

  // Pick 2 same-spin singlet CAS eigenstates (states 0 and 2, or states with
  // matching spin — let's select the two lowest singlets by checking <S^2> or
  // simply states 0 and 2; wait: for (1a,1b) in 2 orbitals, there are 3
  // singlets and 1 triplet! Pick any two singlets where C[ia, ib] == C[ib,
  // ia]!).
  std::vector<std::size_t> singlet_ids;
  for (std::size_t r = 0; r < sys.cas_states.size(); ++r) {
    const auto v = extract_cas(sys.cas_states[r]);
    // Symmetric matrix C[ia, ib] == C[ib, ia] => singlet S=0!
    double asym = 0.0;
    for (std::size_t ia = 0; ia < up.Dimension(); ++ia) {
      for (std::size_t ib = 0; ib < nb; ++ib) {
        asym = std::max(asym, std::abs(v[ia * nb + ib] - v[ib * nb + ia]));
      }
    }
    if (asym < 1e-8) {
      singlet_ids.push_back(r);
    }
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
  const std::array<double, 4> u_rot{std::cos(th), -std::sin(th), std::sin(th),
                                    std::cos(th)};
  const auto ref2_rot = ref2.RotateStates(
      NDArray<const double, 2>(u_rot, {2, 2}), ints, alloc, ctx);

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
  const auto fock_ss = sys.ComputeFock(
      std::span<const double>(r1_0.rdm1.Span().data(), n_a * n_a));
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
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        if (fock_ss[p * n + q] != 0.0) {
          sys.ApplyEAdd(p, q, ket, out, fock_ss[p * n + q]);
        }
      }
    }
  };
  const auto apply_f_sa = [&](std::span<const double> ket,
                              std::span<double> out) {
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        if (fock_sa[p * n + q] != 0.0) {
          sys.ApplyEAdd(p, q, ket, out, fock_sa[p * n + q]);
        }
      }
    }
  };

  // --- M1: Scalar SC-NEVPT2 & FIC-NEVPT2 ---
  const auto l0_fic1 = L0SolveMSMRPT2Oracle<double>(l0_s1, ext1, apply_h,
                                                    apply_hd_ss, 0, 0.0, alloc);
  NEVPT2Options n_opt;
  n_opt.variant = NEVPT2Variant::kFIC;
  const auto fic1 = RunNEVPT2<double>(ints, ref1, n_opt, alloc, ctx);
  EXPECT_NEAR(fic1.e_total, l0_fic1.energies[0], 1e-10);

  n_opt.variant = NEVPT2Variant::kSC;
  const auto sc1 = RunNEVPT2<double>(ints, ref1, n_opt, alloc, ctx);
  EXPECT_LE(fic1.e_total, sc1.e_total + 1e-11);

  // --- M2: Scalar SS-CASPT2 (full Fock, real shift, imag shift, IPEA) ---
  const auto l0_pt1 = L0SolveMSMRPT2Oracle<double>(l0_s1, ext1, apply_h,
                                                   apply_f_ss, 0, 0.0, alloc);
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
  const auto l0_xms2 = L0SolveMSMRPT2Oracle<double>(l0_s2, ext2, apply_h,
                                                    apply_f_sa, 0, 0.0, alloc);

  n_opt.variant = NEVPT2Variant::kMSFICMSMR;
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
  auto ms_options = xms_opt;
  ms_options.variant = CASPT2Variant::kMS;
  const auto ms = RunCASPT2<double>(ints, ref2, ms_options, alloc, ctx);
  const auto exact_ms = L0SolveMSMRPT2Oracle<double>(
      l0_s2, ext2, apply_h, apply_f_sa, 0, 0.0, alloc, false);
  EXPECT_FALSE(ms.rotated_model_fock);
  EXPECT_EQ(ms.reference_rotation.Size(), 0UZ);
  EXPECT_EQ(ms.fock_policy, CASPT2FockPolicy::kEnsemble);
  ASSERT_EQ(xms2.reference_rotation.Size(), 4UZ);
  for (std::size_t j = 0; j < 2; ++j) {
    EXPECT_NEAR(ms.total_energies.Data()[j], exact_ms.energies[j], 1e-10);
    for (std::size_t i = 0; i < 2; ++i) {
      const auto& u = xms2.reference_rotation;
      const auto residual = ms.f_model.Data()[2 * i] * u.Data()[j] +
                            ms.f_model.Data()[2 * i + 1] * u.Data()[2 + j] -
                            u.Data()[2 * i + j] * xms2.fock_e0.Data()[j];
      EXPECT_LT(std::abs(residual), 1e-11);
    }
  }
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

  const auto embedded = EmbedScalarToSpinor(ints, ref1, alloc, ctx);
  const auto zpt = RunCASPT2(embedded.ints, embedded.ref, {}, alloc, ctx);
  const auto zci = RunMRCI(embedded.ints, embedded.ref, {}, alloc, ctx);
  EXPECT_NEAR(zpt.e_total, pt1.e_total, 1e-10);
  EXPECT_NEAR(zci.e_variational, ci1.e_variational, 1e-10);
  EXPECT_NEAR(zci.ref_weight, ci1.ref_weight, 1e-9);

  const auto ci2 = RunMRCI<double>(ints, ref2, m_opt, alloc, ctx);
  const auto ci2_rot = RunMRCI<double>(ints, ref2_rot, m_opt, alloc, ctx);
  ASSERT_GT(ci2.total_dimension, 2UZ);
  m_opt.max_subspace = 2;
  EXPECT_THROW((void)RunMRCI<double>(ints, ref2, m_opt, alloc, ctx),
               ArrayError);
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

#if defined(AUTOQC_USE_LIBCINT)
// ============================================================================
// 3. Fast Molecular End-to-End Smoke & Symmetry/Relativistic Verification
// ============================================================================
TEST(ICMRMethods, FittedDiracNoPairReference) {
  using T = std::complex<double>;
  Runtime runtime(
      RuntimeOptions{.use_mpi = ICMRMethodsUseMpi(),
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 512UZ * 1024 * 1024}});
  ExecutionContext ctx(runtime);
  const auto mol = Mole::Create()
                       .Atom("Li", 0, 0, 0)
                       .Atom("H", 0, 0, 1.6)
                       .Angstrom()
                       .Basis("sto-3g")
                       .MaxMemory(192)
                       .Build();
  DF df(mol);
  df.Build(ctx, "def2-universal-jkfit", DFSpace::kRkb);
  constexpr DiracOptions dc{.interaction = DiracInteraction::kCoulomb};
  constexpr auto backend = GtoBackend::kLibcint;
  const auto h = MakeDiracElectronicHamiltonian<dc>();
  DHF<dc> dhf(df.Molecule());
  dhf.WithBackend(backend).WithInitialGuess(InitialGuessKind::kCore);
  const auto hf = Method<decltype(h), GhfWaveFunction>::Bind(h, dhf);
  const auto ref = hf.Run(ctx);
  ASSERT_TRUE(ref.Report().converged);
  std::array<std::size_t, 12> electronic{};
  RkbSCFOrbitals::ElectronicColumnsInto(ref.Energies(), dc.light_speed,
                                        electronic);
  const auto el = std::span(electronic);
  const MCSCF mc(hf, ref, MCSCFOrbitals{el.subspan<2, 4>(), el.first<2>()},
                 MCSCFSTP<>{});
  const auto cas = mc.Run(ctx, States(0), MCSCFAlgorithm::kWMK,
                          MCSCFOptions{.max_cycles = 80,
                                       .energy_tolerance = 1e-11,
                                       .gradient_tolerance = 1e-7,
                                       .integrals = backend});
  ASSERT_TRUE(cas.Converged());
  const auto alloc = mol.GetAllocator();
  auto part = ICOrbitalPartition::FromMCSCF(cas, alloc);
  EXPECT_EQ(part.n_external, 6UZ);
  EXPECT_TRUE(std::ranges::is_permutation(part.mo_order.Span(), el));
  // Reference values from independently streamed LL/SS quartets, explicit
  // MO antisymmetrization and the integral-level solvers on the same RI fit.
  NEVPT2Options no;
  no.integral_backend = backend;
  CASPT2Options po;
  po.integral_backend = backend;
  MRCIOptions co;
  co.integral_backend = backend;
  EXPECT_NEAR(NEVPT2(hf, cas).Run(ctx, no).e_total, -7.882450775710, 1e-9);
  EXPECT_NEAR(CASPT2(hf, cas).Run(ctx, po).e_total, -7.882796243390, 1e-9);
  const auto dense = MRCI(hf, cas).Run(ctx, co).e_variational;
  EXPECT_NEAR(dense, -7.882967208010, 1e-9);
  co.eeee_memory_budget = 4096;
  const auto packed = MRCI(hf, cas).Run(ctx, co);
  EXPECT_NEAR(packed.e_variational, dense, 1e-11);
  EXPECT_GT(ctx.MaxCount(packed.profile.eri_packed_bytes), 0UZ);
#if defined(AUTOQC_USE_HDF5)
  co.execution.storage = ICStorage::kOutOfCore;
  const auto disk = MRCI(hf, cas).Run(ctx, co);
  EXPECT_NEAR(disk.e_variational, dense, 1e-11);
  EXPECT_GT(ctx.MaxCount(disk.profile.eri_read_bytes), 0UZ);
  EXPECT_EQ(disk.profile.eri_written_bytes, disk.profile.eri_packed_bytes);
#endif

  // Compare canonical restoration with four explicit rotations of each
  // block, including the odd and conjugating spinor permutations.
  auto reduced = ICMOIntegrals<T>::FromMCSCF(
      ctx, hf, cas, part, ICIntegralDemand::kNEVPT2, alloc, backend);
  // Active-only lacks the inactive ERIs and must use the independent AO J/K.
  const auto core = [&](const ICOrbitalPartition& space) {
    return ICMOIntegrals<T>::FromMCSCF(
        ctx, hf, cas, space, ICIntegralDemand::kActiveOnly, alloc, backend);
  };
  const auto full = core(part);
  EXPECT_NEAR(reduced.e_closed, full.e_closed, 1e-11);
  ASSERT_EQ(reduced.f_core.Size(), full.f_core.Size());
  for (auto i = 0UZ; i < full.f_core.Size(); ++i) {
    EXPECT_LT(std::abs(reduced.f_core.Data()[i] - full.f_core.Data()[i]),
              1e-10);
  }
  auto direct = reduced.Clone(alloc);
  ASSERT_TRUE(direct.symmetric_blocks);
  direct.symmetric_blocks = false;
  (void)reduced.Semicanonicalize(alloc, &ctx);
  (void)direct.Semicanonicalize(alloc, &ctx);
  for (auto i = 0UZ; i < direct.eri_blocks.size(); ++i) {
    const auto a = direct.eri_blocks[i].Span(),
               b = reduced.eri_blocks[i].Span();
    ASSERT_EQ(a.size(), b.size());
    for (auto j = 0UZ; j < a.size(); ++j) {
      EXPECT_LT(std::abs(a[j] - b[j]), 1e-11);
    }
  }
  const auto frozen = core(ICOrbitalPartition::FromMCSCF(cas, alloc, 2));
  EXPECT_NEAR(full.e_closed, frozen.e_closed, 1e-11);
  for (auto i = 0UZ; i < frozen.dims.Total(); ++i) {
    for (auto j = 0UZ; j < frozen.dims.Total(); ++j) {
      EXPECT_LT(std::abs(full.CoreFock().At({i + 2, j + 2}) -
                         frozen.CoreFock().At({i, j})),
                1e-10);
    }
  }
  ASSERT_GT(electronic.front(), 0UZ);
  part.mo_order.Span().back() = 0;
  EXPECT_THROW((void)core(part), ArrayError);
  ctx.Close();
  runtime.Shutdown();
}

TEST(ICMRMethods, MolecularScalarH2H2OSymmetrySFX2C1eAndPreparedSubset) {
  const bool use_mpi = ICMRMethodsUseMpi();
  Runtime runtime(
      RuntimeOptions{.use_mpi = use_mpi,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 512UZ * 1024 * 1024}});
  ExecutionContext ctx(runtime);

  const auto h_nr =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  const MCSCFOptions mc_opts{.max_cycles = 80,
                             .energy_tolerance = 1e-12,
                             .gradient_tolerance = 1e-8,
                             .integrals = GtoBackend::kLibcint};

  // --- A. H2 / cc-pVDZ CAS(2,2) (0.9 A) + SA2 ICSubsetPreparedBundle ---
  std::weak_ptr<const MoleOwner> owner;
  {
    const auto results = [&] {
      const auto mol = Mole::Create()
                           .Atom("H", 0.0, 0.0, 0.0)
                           .Atom("H", 0.0, 0.0, 0.9)
                           .Angstrom()
                           .Basis("cc-pvdz")
                           .MaxMemory(128)
                           .Build();
      owner = mol.ResourceOwner();
      RHF rhf(mol);
      rhf.WithBackend(GtoBackend::kLibcint);
      const auto hf =
          Method<decltype(h_nr), RhfWaveFunction, NoSymmetry>::Bind(h_nr, rhf);
      const auto scf_res = hf.Run(ctx);
      ctx.Require(scf_res.Report().converged, ArrayErrorCode::kNumeric);

      constexpr std::array<std::size_t, 2> act{0, 1};
      const MCSCF mc(hf, scf_res, MCSCFOrbitals{act}, MCSCFSTP<>{});
      const auto cas =
          mc.Run(ctx, States(Root(0, 0, 0)), MCSCFAlgorithm::kWMK, mc_opts);
      ctx.Require(cas.Converged(), ArrayErrorCode::kNumeric);
      EXPECT_NEAR(cas.roots[0].energy, -1.139684317332, 1e-8);

      NEVPT2Options no;
      no.integral_backend = GtoBackend::kLibcint;
      no.variant = NEVPT2Variant::kSC;
      const auto sc = NEVPT2(hf, cas).Run(ctx, no);
      no.variant = NEVPT2Variant::kFIC;
      auto fic = NEVPT2(hf, cas).Run(ctx, no);
      EXPECT_NEAR(sc.e_total, -1.149082555598, 1e-7);
      EXPECT_NEAR(fic.e_total, -1.149082555598, 1e-7);

      CASPT2Options po;
      po.integral_backend = GtoBackend::kLibcint;
      po.full_fock = true;
      auto pt = CASPT2(hf, cas).Run(ctx, po);
      EXPECT_NEAR(pt.e_total, -1.151124220059, 1e-7);
      EXPECT_GT(pt.profile.memory.input_live_bytes, 0UZ);
      EXPECT_EQ(pt.profile.memory.integral_bytes, 0UZ);

      MRCIOptions co;
      co.integral_backend = GtoBackend::kLibcint;
      auto ci = MRCI(hf, cas).Run(ctx, co);
      EXPECT_NEAR(ci.e_variational, -1.153978036269, 1e-7);
      EXPECT_GT(ci.profile.memory.input_live_bytes, 0UZ);
      EXPECT_EQ(ci.profile.memory.integral_bytes, 0UZ);
      {
        DF df(mol);
        df.BuildCD(1e-11);
        RHF fitted(df.Molecule());
        fitted.WithBackend(GtoBackend::kLibcint);
        const auto method =
            Method<decltype(h_nr), RhfWaveFunction, NoSymmetry>::Bind(h_nr,
                                                                      fitted);
        const auto ref = method.Run(ctx);
        ctx.Require(ref.Report().converged, ArrayErrorCode::kNumeric);
        const MCSCF fitted_mc(method, ref, MCSCFOrbitals{act}, MCSCFSTP<>{});
        const auto state = fitted_mc.Run(ctx, States(Root(0, 0, 0)),
                                         MCSCFAlgorithm::kWMK, mc_opts);
        ctx.Require(state.Converged(), ArrayErrorCode::kNumeric);
        EXPECT_NEAR(state.roots[0].energy, cas.roots[0].energy, 1e-8);
        EXPECT_NEAR(NEVPT2(method, state).Run(ctx, no).e_total, fic.e_total,
                    1e-8);
        EXPECT_NEAR(CASPT2(method, state).Run(ctx, po).e_total, pt.e_total,
                    1e-8);
        EXPECT_NEAR(MRCI(method, state).Run(ctx, co).e_variational,
                    ci.e_variational, 1e-8);
#if defined(AUTOQC_USE_HDF5)
        auto disk = co;
        disk.execution.storage = ICStorage::kOutOfCore;
        const auto streamed_fit = MRCI(method, state).Run(ctx, disk);
        EXPECT_NEAR(streamed_fit.e_variational, ci.e_variational, 1e-8);
        EXPECT_GT(ctx.Sum(as<double>(streamed_fit.profile.eri_read_bytes)), 0.);
#endif
      }
#if defined(AUTOQC_USE_HDF5)
      co.execution.storage = ICStorage::kOutOfCore;
      const auto streamed = MRCI(hf, cas).Run(ctx, co);
      EXPECT_NEAR(streamed.e_variational, ci.e_variational, 1e-10);
      EXPECT_NEAR(streamed.ref_weight, ci.ref_weight, 1e-9);
      EXPECT_GT(ctx.Sum(as<double>(streamed.profile.eri_read_bytes)), 0.0);
      if (!streamed.profile.local_rdm_pairs) {
        EXPECT_EQ(streamed.profile.eri_read_bytes, 0UZ);
        EXPECT_EQ(streamed.profile.eri_packed_bytes, 0UZ);
      }
      EXPECT_EQ(streamed.profile.eri_written_bytes,
                streamed.profile.eri_packed_bytes);
#endif
      EXPECT_GT(ci.ref_weight, 0.9);
      EXPECT_LT(ci.e_plus_q, ci.e_variational);
      EXPECT_LT(ci.renormalized_q_energies.Span()[0], ci.e_plus_q);

      // SA2 H2: verify ICSubsetPreparedBundle + SolveFICOrMSFICFromPrepared
      // matches standalone NEVPT2(hf, cas2).Run(ctx, opts, subset) to < 1e-12
      // Eh while keeping the unchanged 2-state SA Fock!
      constexpr auto sa2 =
          States(Root(0, 0, 0), Root(0, 1, 0)).Weights(std::array{0.7, 0.3});
      const auto cas2 = mc.Run(ctx, sa2, MCSCFAlgorithm::kWMK, mc_opts);
      ctx.Require(cas2.Converged(), ArrayErrorCode::kNumeric);

      constexpr std::array<std::size_t, 1> kRoot0{0};
      NEVPT2Options sub_opts;
      sub_opts.variant = NEVPT2Variant::kMSFICMSMR;
      sub_opts.integral_backend = GtoBackend::kLibcint;
      const auto direct_sub = NEVPT2(hf, cas2).Run(ctx, sub_opts, kRoot0);

      const auto alloc = mol.GetAllocator();
      const auto part = ICOrbitalPartition::FromMCSCF(cas2, alloc, 0);
      const auto* trial = cas2.frame.has_value() ? &(*cas2.frame) : nullptr;
      auto ints = ICMOIntegrals<double>::FromMolecularSpatialHF(
          ctx, hf, cas2.reference, part, ICIntegralDemand::kNEVPT2, alloc,
          trial, GtoBackend::kLibcint);
      const auto ref2 = ICReference<double>::FromMCSCF(cas2, ints, alloc, &ctx);
      const NDArray<const double, 2> sa2_rdm1(ref2.sa_rdm1.Span(),
                                              {ref2.n_active, ref2.n_active});
      const auto sub_ref = ref2.Subset(kRoot0, ints, alloc, &ctx);
      const auto ss_sub = CASPT2(hf, cas2).Run(ctx, po, kRoot0);
      const auto ss_control = RunCASPT2(ints, sub_ref, po, alloc, &ctx);
      EXPECT_NEAR(ss_sub.e_total, ss_control.e_total, 1e-11);
      auto xms = po;
      xms.variant = CASPT2Variant::kXMS;
      const auto ensemble_sub = CASPT2(hf, cas2).Run(ctx, xms, kRoot0);
      const auto ensemble_control =
          RunCASPT2<double>(ints, sub_ref, xms, alloc, &ctx, sa2_rdm1);
      EXPECT_NEAR(ensemble_sub.e_total, ensemble_control.e_total, 1e-11);
      EXPECT_EQ(ss_sub.fock_policy, CASPT2FockPolicy::kStateSpecific);
      EXPECT_EQ(ensemble_sub.fock_policy, CASPT2FockPolicy::kEnsemble);
      EXPECT_EQ(ensemble_sub.ensemble_size, 2UZ);
      EXPECT_EQ(ensemble_sub.model_root_ids.Data()[0], 0UZ);
      Buffer<double> eps_i, eps_e;
      ICPrepareFockAndOrbitals(ints, sa2_rdm1, true, alloc, eps_i, eps_e, &ctx);
      ICPrepareFlags flags;
      flags.need_metric = true;
      flags.need_dyall = true;
      flags.need_rhs = true;
      flags.max_rdm_rank = 4;
      const auto bdl2 = ICPrepareBundle<double>(ints, ref2, flags, eps_i.Span(),
                                                eps_e.Span(), alloc, &ctx);
      const auto bdl_sub = ICSubsetPreparedBundle<double>(bdl2, kRoot0, alloc);
      const auto from_prep = SolveFICOrMSFICFromPrepared<double>(
          ints, bdl_sub, eps_i.Span(), eps_e.Span(), sub_opts, alloc, &ctx);
      EXPECT_NEAR(from_prep.total_energies.Span()[0],
                  direct_sub.total_energies.Span()[0], 1e-12);
      return std::tuple{std::move(fic), std::move(pt), std::move(ci)};
    }();
    EXPECT_FALSE(owner.expired());
    EXPECT_NEAR(std::get<0>(results).total_energies.Span().front(),
                -1.149082555598, 1e-7);
    EXPECT_NEAR(std::get<1>(results).total_energies.Span().front(),
                -1.151124220059, 1e-7);
    EXPECT_NEAR(std::get<2>(results).variational_energies.Span().front(),
                -1.153978036269, 1e-7);
  }

  EXPECT_TRUE(owner.expired());

  // --- B. H2O / cc-pVDZ CAS(6,5): C1 vs C2v point-group symmetry parity ---
  {
    const auto mol = Mole::Create()
                         .Atom("O", 0.0, 0.0, 0.0)
                         .Atom("H", 0.758, 0.0, 0.504)
                         .Atom("H", -0.758, 0.0, 0.504)
                         .Angstrom()
                         .Basis("cc-pvdz")
                         .MaxMemory(128)
                         .Build();
    RHF rhf(mol);
    rhf.WithBackend(GtoBackend::kLibcint);
    const auto hf_c1 =
        Method<decltype(h_nr), RhfWaveFunction, NoSymmetry>::Bind(h_nr, rhf);
    const auto scf_c1 = hf_c1.Run(ctx);
    // Energy ordering alone can lead C1 to a different stationary point.
    const auto valence = [](const auto& hf, const auto& reference) {
      return AVAS(hf, reference, {"O 2p", "H 1s"},
                  {.threshold = .30, .ncore = 2});
    };
    const auto active_c1 = valence(hf_c1, scf_c1);
    ASSERT_EQ(active_c1.ActiveOrbitals().size(), 5UZ);
    const CASSCF mc_c1(hf_c1, active_c1);
    const auto cas_c1 =
        mc_c1.Run(ctx, States(Root(0, 0, 0)), MCSCFAlgorithm::kWMK, mc_opts);
    ASSERT_TRUE(cas_c1.Converged());
    ASSERT_EQ(cas_c1.active_electrons, 6UZ);

    // Compare the two exact actions on the same optimized orbital space.
    ASSERT_TRUE(cas_c1.frame);
    const CASCI ci(hf_c1, active_c1);
    ci.WithHamiltonian(
        ctx,
        [&](auto h) {
          const CILocalBackend backend{mol, ctx.MemoryLimit()};
          auto op =
              CISolver(h, backend, FixedTotalSpin{}).PrepareSTP({0}, {}, &ctx);
          WithCISTPEigenstates(op, backend, ctx, MCSCFSTPOptions(1),
                               [&](auto&, auto, auto energies, auto reports) {
                                 EXPECT_NEAR(energies.front(), cas_c1.energy,
                                             1e-10);
                                 EXPECT_LE(reports.front().residual, 1e-10);
                               });
        },
        &*cas_c1.frame);

    // The active-only Fock uses the independent AO density response.
    // Limit one rank below the s4 payload to exercise collective fallback.
    {
      const auto allocator = mol.GetAllocator();
      const auto part = ICOrbitalPartition::FromMCSCF(cas_c1, allocator);
      const auto prepare = [&](ICIntegralDemand demand, Allocator work) {
        return ICMOIntegrals<double>::FromMCSCF(
            ctx, hf_c1, cas_c1, part, demand, work, GtoBackend::kLibcint);
      };
      const auto ao = prepare(ICIntegralDemand::kActiveOnly, allocator);
      constexpr auto demand = ICIntegralDemand::kCASPT2;
      const auto full = prepare(demand, allocator);
      EXPECT_NEAR(full.e_closed, ao.e_closed, 1e-10);
      for (auto i = 0UZ; i < full.f_core.Size(); ++i) {
        EXPECT_NEAR(full.f_core.Span()[i], ao.f_core.Span()[i], 1e-10);
      }
      const auto pairs = PairCount(mol.NumAOs(AoRepresentation::kSpherical),
                                   PairKind::kSymmetric);
      const auto resident =
          ICPlanIntegrals<double>(part.Dims(), demand).Bytes();
      BudgetAllocator<true> exhausted(
          allocator, ctx.Rank() == 0 ? resident : kMaxAllocation);
      EXPECT_THROW((void)prepare(demand, exhausted.GetAllocator()), ArrayError);
      EXPECT_EQ(exhausted.Stats().live_bytes, 0UZ);
      BudgetAllocator<true> limited(
          allocator, ctx.Rank() == ctx.Size() - 1
                         ? resident + pairs * pairs * sizeof(double) * 9 / 10
                         : kMaxAllocation);
      const auto streamed = prepare(demand, limited.GetAllocator());
      double error = 0.;
      for (auto k = 0UZ; k < full.eri_blocks.size(); ++k) {
        const auto a = full.eri_blocks[k].Span(),
                   b = streamed.eri_blocks[k].Span();
        ASSERT_EQ(a.size(), b.size());
        for (auto j = 0UZ; j < a.size(); ++j) {
          error = std::max(error, std::abs(a[j] - b[j]));
        }
      }
      EXPECT_LT(error, 1e-11);
    }

    using C2vSym = SymmetrySpec<PointGroupTable<PointGroup::kC2v>>;
    const auto hf_c2v =
        Method<decltype(h_nr), RhfWaveFunction, C2vSym>::Bind(h_nr, rhf);
    const auto scf_c2v = hf_c2v.Run(ctx);
    const auto active_c2v = valence(hf_c2v, scf_c2v);
    ASSERT_EQ(active_c2v.ActiveOrbitals().size(), 5UZ);
    const STPCASSCF mc_c2v(hf_c2v, active_c2v);
    const auto cas_c2v =
        mc_c2v.Run(ctx, States(Root(0, 0, 0)), MCSCFAlgorithm::kWMK, mc_opts);
    ASSERT_TRUE(cas_c2v.Converged());
    ASSERT_EQ(cas_c2v.active_electrons, 6UZ);
    EXPECT_NEAR(cas_c1.roots[0].energy, cas_c2v.roots[0].energy, 1e-9);

    NEVPT2Options no;
    no.integral_backend = GtoBackend::kLibcint;
    no.variant = NEVPT2Variant::kFIC;
    const auto fic_c1 = NEVPT2(hf_c1, cas_c1).Run(ctx, no);
    const auto fic_c2v = NEVPT2(hf_c2v, cas_c2v).Run(ctx, no);
    EXPECT_NEAR(fic_c1.e_total, fic_c2v.e_total, 1e-8);
    EXPECT_NEAR(fic_c1.e_total, -76.215687915166, 1e-6);

    CASPT2Options po;
    po.integral_backend = GtoBackend::kLibcint;
    po.full_fock = true;
    const auto pt_c1 = CASPT2(hf_c1, cas_c1).Run(ctx, po);
    const auto pt_c2v = CASPT2(hf_c2v, cas_c2v).Run(ctx, po);
    EXPECT_NEAR(pt_c1.e_total, pt_c2v.e_total, 1e-8);
    EXPECT_NEAR(pt_c1.e_total, -76.222611255495, 1e-6);

    auto ipea = po;
    ipea.ipea_kind = CASPT2IPEAKind::kScalarOpenMolcas;
    ipea.ipea_shift = .25;
    const auto shifted = CASPT2(hf_c1, cas_c1).Run(ctx, ipea);
    // Independent OpenMolcas all-electron CAS(6,5), quasi-canonical orbitals.
    EXPECT_NEAR(shifted.e_total, -76.2219463484, 1e-6);
    EXPECT_NEAR(CASPT2(hf_c2v, cas_c2v).Run(ctx, ipea).e_total, shifted.e_total,
                1e-6);

    MRCIOptions co;
    co.integral_backend = GtoBackend::kLibcint;
    const auto ci_c1 = MRCI(hf_c1, cas_c1).Run(ctx, co);
    const auto ci_c2v = MRCI(hf_c2v, cas_c2v).Run(ctx, co);
    EXPECT_NEAR(ci_c1.e_variational, ci_c2v.e_variational, 1e-8);
    EXPECT_NEAR(ci_c1.e_variational, -76.229505604500, 1e-6);
    const auto aaav = as<std::size_t>(ICScalarFamily::kAAAV);
    const auto& block = pt_c2v.class_reports[aaav];
    EXPECT_GT(block.active_space.blocks, 1UZ);
    EXPECT_LT(block.active_space.largest_block, block.raw_active_dim);
#if defined(AUTOQC_USE_HDF5)
    po.execution.storage = ICStorage::kOutOfCore;
    co.execution.storage = ICStorage::kOutOfCore;
    const auto disk_pt = CASPT2(hf_c2v, cas_c2v).Run(ctx, po);
    const auto disk_ci = MRCI(hf_c2v, cas_c2v).Run(ctx, co);
    EXPECT_NEAR(disk_pt.e_total, pt_c2v.e_total, 1e-10);
    EXPECT_NEAR(disk_ci.e_variational, ci_c2v.e_variational, 1e-10);
    EXPECT_NEAR(disk_ci.ref_weight, ci_c2v.ref_weight, 1e-9);
    EXPECT_EQ(disk_pt.class_reports[aaav].kept_active_dim,
              block.kept_active_dim);
    EXPECT_GT(disk_ci.profile.memory.retained_basis_bytes, 0UZ);
    EXPECT_LT(disk_ci.profile.memory.eigh_bytes,
              ci_c1.profile.memory.eigh_bytes);
#endif
  }

  // --- C. HF / cc-pVDZ-DK SFX2C1e CAS(2,2): scalar relativistic ICMR ---
  {
    const auto mol = Mole::Create()
                         .Atom("H", 0.0, 0.0, 0.0)
                         .Atom("F", 0.0, 0.0, 0.917)
                         .Angstrom()
                         .Basis("cc-pvdz-dk")
                         .MaxMemory(128)
                         .Build();
    const auto h_rel = Hamiltonian{OneBody<ElectronSpecies, SFX2C1e<>>{},
                                   SameSpeciesCoulomb<ElectronSpecies>{},
                                   ClampedNucleiEnergy{}};
    RHF rhf(mol);
    rhf.WithBackend(GtoBackend::kLibcint);
    const auto hf =
        Method<decltype(h_rel), RhfWaveFunction, NoSymmetry>::Bind(h_rel, rhf);
    const auto scf_res = hf.Run(ctx);
    ASSERT_TRUE(scf_res.Report().converged);
    constexpr std::array<std::size_t, 4> inact{0, 1, 2, 3};
    constexpr std::array<std::size_t, 2> act{4, 5};
    const MCSCF mc(hf, scf_res, MCSCFOrbitals{act, inact}, MCSCFSTP<>{});
    const auto cas =
        mc.Run(ctx, States(Root(0, 0, 0)), MCSCFAlgorithm::kWMK, mc_opts);
    ASSERT_TRUE(cas.Converged());

    NEVPT2Options no;
    no.integral_backend = GtoBackend::kLibcint;
    no.variant = NEVPT2Variant::kFIC;
    const auto fic = NEVPT2(hf, cas).Run(ctx, no);
    CASPT2Options po;
    po.integral_backend = GtoBackend::kLibcint;
    const auto pt = CASPT2(hf, cas).Run(ctx, po);
    MRCIOptions co;
    co.integral_backend = GtoBackend::kLibcint;
    const auto ci = MRCI(hf, cas).Run(ctx, co);
    EXPECT_LT(fic.e_total, cas.roots[0].energy);
    EXPECT_LT(pt.e_total, cas.roots[0].energy);
    EXPECT_LT(ci.e_variational, cas.roots[0].energy);
    EXPECT_LT(ci.e_plus_q, ci.e_variational);
  }

  ctx.Close();
  runtime.Shutdown();
}
#endif  // AUTOQC_USE_LIBCINT

}  // namespace autoqc

int main(int argc, char** argv) try {
  const bool use_mpi = autoqc::ICMRMethodsUseMpi();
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
} catch (const std::exception& error) {
  const std::array<std::string_view, 2> parts{error.what(), "\n"};
  for (const auto part : parts) {
    if (autoqc::msg::write(stderr, part) != part.size()) {
      break;
    }
  }
  return 1;
}
