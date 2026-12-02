#include "wick/wick.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <span>

#include <gtest/gtest.h>

#include "ic/equations.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry.hpp"
#include "wick/multireference.hpp"
#include "wick/packed.hpp"
#include "wick/program.hpp"
#include "wick/scalar.hpp"

namespace autoqc {

TEST(WickPacked, ThreadBudgetSupportsSerialPacking) {
  const std::array<double, 3> packed{1.0, 2.0, 3.0};
  const IndexSpace domain{.identity = 1, .extent = 3};
  const std::array domains{domain, domain};
  const std::array groups{2UZ};
  const std::array input_shape{3UZ};
  const std::array input_strides{std::ptrdiff_t{1}};
  const auto input = WickContractionInput<double, 2>::Packed(
      NDArray<const double>(packed, input_shape, input_strides), domains,
      groups);
  WickContractionStep<2> step{};
  step.ranks[0] = 2;
  step.output_rank = 2;
  step.labels = {0, 1};
  step.free_labels = {0, 1};
  std::array<double, 27> scratch{};
  const WickContractionPanels<double, 2> plan(
      step, input, {}, 1, sizeof(scratch), {.max_threads = 2});
  std::array<double, 9> result{};
  result.fill(9.0);
  const std::array shape{3UZ, 3UZ};
  const std::array strides{std::ptrdiff_t{3}, std::ptrdiff_t{1}};
  plan.Execute(input, {}, NDArray<double>(result, shape, strides), scratch, 1.0,
               0.5);
  EXPECT_EQ(result, (std::array{4.5, 5.5, 6.5, 3.5, 4.5, 7.5, 2.5, 1.5, 4.5}));
}

// Independent determinant oracle: literal occupation-vector actions, without
// production CAR ordering, permutation, phase or delta helpers.
template <std::size_t modes = 2>
static std::array<int, (1UZ << modes) * (1UZ << modes)> DeterminantMatrix(
    std::span<const WickFermion> word,
    std::span<const std::size_t> assignment) {
  constexpr auto states = 1UZ << modes;
  std::array<int, states * states> matrix{};
  for (std::size_t state = 0; state < states; ++state) {
    std::array<bool, modes> occupied{};
    auto state_code = state;
    for (auto& value : occupied) {
      value = state_code % 2 != 0;
      state_code /= 2;
    }
    int sign = 1;
    for (std::size_t position = word.size(); position-- > 0;) {
      const auto mode = assignment[word[position].index.label];
      const bool creation = word[position].kind == WickOperator::kCreation;
      if (occupied[mode] == creation) {
        sign = 0;
        break;
      }
      for (std::size_t prior = 0; prior < mode; ++prior) {
        if (occupied[prior]) {
          sign = -sign;
        }
      }
      occupied[mode] = creation;
    }
    std::size_t target = 0, weight = 1;
    for (const auto value : occupied) {
      target += value * weight;
      weight *= 2;
    }
    matrix[states * target + state] = sign;
  }
  return matrix;
}

static void CheckNormalOrdering(const WickTerm& word,
                                std::span<const std::size_t> assignment,
                                std::pmr::memory_resource* resource,
                                std::size_t reference = 0) {
  const auto expected = DeterminantMatrix(word.operators, assignment);
  const auto expanded = WickNormalOrder(word, resource);
  std::array<int, 16> actual{};
  for (const auto& term : expanded) {
    bool nonzero = true;
    for (const auto& delta : term.deltas) {
      nonzero &= assignment[delta.lhs.label] == assignment[delta.rhs.label];
    }
    if (!nonzero) {
      continue;
    }
    const auto contribution = DeterminantMatrix(term.operators, assignment);
    ASSERT_EQ(term.coefficient.real.Denominator(), 1);
    ASSERT_EQ(term.coefficient.imaginary, WickRational{});
    for (std::size_t i = 0; i < actual.size(); ++i) {
      actual[i] += as<int>(term.coefficient.real.Numerator()) * contribution[i];
    }
    for (std::size_t i = 1; i < term.operators.size(); ++i) {
      EXPECT_FALSE(!term.operators[i - 1].IsQuasiparticleCreator() &&
                   term.operators[i].IsQuasiparticleCreator());
    }
  }
  ASSERT_EQ(actual, expected);
  std::int64_t vacuum = 0;
  for (const auto& term : WickVacuumExpectation(word, resource)) {
    EXPECT_TRUE(term.operators.empty());
    bool nonzero = true;
    for (const auto& delta : term.deltas) {
      nonzero &= assignment[delta.lhs.label] == assignment[delta.rhs.label];
    }
    if (nonzero) {
      ASSERT_EQ(term.coefficient.real.Denominator(), 1);
      vacuum += term.coefficient.real.Numerator();
    }
  }
  ASSERT_EQ(vacuum, expected[4 * reference + reference]);
}

TEST(Wick, AllWordsThroughLengthSixAgainstIndependentDeterminants) {
  BudgetAllocator budget(SystemAllocator(), 1UZ << 20);
  PmrResource resource(budget.GetAllocator());
  const std::array<std::size_t, 2> assignment{0, 1};
  std::size_t words = 0;
  for (unsigned reference = 0; reference < 4; ++reference) {
    for (std::size_t length = 0, count = 1; length <= 6; ++length, count *= 4) {
      for (std::size_t encoded = 0; encoded < count; ++encoded) {
        WickTerm word(&resource);
        auto code = encoded;
        for (std::size_t i = 0; i < length; ++i, code /= 4) {
          const auto mode = code % 2;
          const auto occupation = (reference / (mode == 0 ? 1U : 2U)) % 2
                                      ? WickOccupation::kOccupied
                                      : WickOccupation::kVirtual;
          word.operators.push_back({{mode, 123, occupation},
                                    code % 4 < 2
                                        ? WickOperator::kCreation
                                        : WickOperator::kAnnihilation});
        }
        CheckNormalOrdering(word, assignment, &resource, reference);
        ++words;
      }
    }
  }
  EXPECT_EQ(words, 21844);
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

TEST(MultireferenceWick, SpinorAndSpinFreeEquationRankLimitsAndPairInvariance) {
  BudgetAllocator budget(SystemAllocator(), 64UZ * 1024 * 1024);
  PmrResource resource(budget.GetAllocator());

  // Verify spinor active metric, Dyall, active Fock, RHS, CASPT2 off-diag,
  // and MRCISD equations all obey max RDM rank <= 4 (<= 3 for RHS & CASPT2
  // off-diag).
  for (const auto kind :
       {ICActiveKernelKind::kMetric, ICActiveKernelKind::kDyall,
        ICActiveKernelKind::kActiveFock}) {
    const auto sp_eqs = MakeICSpinorActiveEquations(kind, &resource);
    ASSERT_EQ(sp_eqs.size(), kICSpinorActiveBlockCount);
    for (const auto& eq : sp_eqs) {
      EXPECT_LE(MRMaxRDMRank(eq), 4UZ);
    }
    // Scalar active equations verify equal-index vs distinct-index (+) pair
    // invariance algebraically term-for-term!
    const auto sc_eqs = MakeICScalarActiveEquations(kind, &resource, true);
    ASSERT_EQ(sc_eqs.size(), kICScalarActiveBlockCount);
    for (const auto& eq : sc_eqs) {
      EXPECT_LE(MRMaxRDMRank(eq), 4UZ);
    }
  }
  for (const auto& eq : MakeICSpinorRHSEquations(&resource)) {
    EXPECT_LE(MRMaxRDMRank(eq), 3UZ);
  }
  for (const auto& eq : MakeICScalarRHSEquations(&resource)) {
    EXPECT_LE(MRMaxRDMRank(eq), 3UZ);
  }
  for (const auto& eq : MakeICSpinorCASPT2OffDiagEquations(&resource)) {
    EXPECT_LE(MRMaxRDMRank(eq), 3UZ);
  }
  for (const auto& eq : MakeICScalarCASPT2OffDiagEquations(&resource)) {
    EXPECT_LE(MRMaxRDMRank(eq), 3UZ);
  }
  for (const auto part :
       {ICMRCISDPart::kCoreNoEEEE, ICMRCISDPart::kEEEELadder}) {
    for (const auto& eq : MakeICSpinorMRCISDEquations(part, &resource)) {
      EXPECT_LE(MRMaxRDMRank(eq), 4UZ);
    }
    for (const auto& eq : MakeICScalarMRCISDEquations(part, &resource)) {
      EXPECT_LE(MRMaxRDMRank(eq), 4UZ);
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

struct TestMatMulWickData {
  static constexpr std::size_t kLeaves = 2, kSlots = 4, kRank = 2, kAxes = 4;
  static constexpr std::array<std::size_t, kLeaves> bindings{{0, 1}};
  static constexpr std::array<std::pair<std::size_t, std::size_t>, kSlots>
      lifetimes{{{0, 2}, {0, 2}, {0, 2}, {0, 2}}};
  static constexpr std::array<bool, kSlots> retained{{true, true, true, true}};
  static constexpr std::array<WickContractionSlot<kRank>, kSlots> slots{{
      WickContractionSlot<kRank>{2, {{{0, 0}, {0, 1}}}},
      WickContractionSlot<kRank>{2, {{{1, 0}, {1, 1}}}},
      WickContractionSlot<kRank>{0, {{}}},
      WickContractionSlot<kRank>{2, {{{0, 0}, {1, 1}}}},
  }};
  static constexpr std::array<std::size_t, 1> outputs{{3}};
  static constexpr std::array<std::size_t, 0> zero_outputs{};
  static constexpr std::array<WickContractionStep<kAxes>, 1> steps{{
      WickContractionStep<kAxes>{{0, 1},
                                 {2, 2},
                                 {false, false},
                                 3,
                                 2,
                                 {0, 1, 1, 2},
                                 {0, 2, 0, 0},
                                 1.0,
                                 0.0,
                                 true},
  }};
};

TEST(WickPacked, PackedPanelFastPathsAndWorkspaceRebind) {
  BudgetAllocator budget(SystemAllocator(), 32UZ * 1024 * 1024);
  const auto alloc = budget.GetAllocator();

  // 1. Verify AntisymmetricGroups complex panel contraction + Rebind +
  // tight-limit shrinking on A[p,q,r,s] * B[r,s,t,u] -> C[p,q,t,u].
  {
    using C = std::complex<double>;
    constexpr std::size_t n = 5;
    constexpr std::size_t c2 = WickCombinationCount(n, 2);
    const IndexSpace dom{.identity = 1, .extent = n};
    const std::array doms{dom, dom, dom, dom};
    const std::array groups2{2UZ, 2UZ};
    const std::array sh2{c2, c2};
    const std::array st2{as<std::ptrdiff_t>(c2), std::ptrdiff_t{1}};
    const std::array st2_t{std::ptrdiff_t{1}, as<std::ptrdiff_t>(c2)};

    auto a_p1 = AllocateSolverBuffer<C>(alloc, c2 * c2);
    auto a_p2 = AllocateSolverBuffer<C>(alloc, c2 * c2);
    auto b_d1 = AllocateSolverBuffer<C>(alloc, n * n * n * n);
    auto b_d2 = AllocateSolverBuffer<C>(alloc, n * n * n * n);
    for (std::size_t i = 0; i < c2 * c2; ++i) {
      a_p1.Span()[i] = C(0.1 * as<double>((i * 7 + 1) % 13) - 0.5,
                         0.07 * as<double>((i * 5 + 3) % 11) - 0.3);
      a_p2.Span()[i] = C(-0.09 * as<double>((i * 11 + 2) % 17) + 0.4,
                         0.05 * as<double>((i * 3 + 7) % 13) - 0.2);
    }
    for (std::size_t i = 0; i < n * n * n * n; ++i) {
      b_d1.Span()[i] = C(0.13 * as<double>((i * 3 + 5) % 19) - 0.7,
                         -0.06 * as<double>((i * 13 + 1) % 7) + 0.15);
      b_d2.Span()[i] = C(0.08 * as<double>((i * 17 + 3) % 11) - 0.3,
                         0.04 * as<double>((i * 2 + 9) % 13) - 0.25);
    }

    const std::array<std::size_t, 4> dsh{n, n, n, n};
    const std::array<std::ptrdiff_t, 4> dst{as<std::ptrdiff_t>(n * n * n),
                                            as<std::ptrdiff_t>(n * n),
                                            as<std::ptrdiff_t>(n), 1};
    const auto a_in1 = WickContractionInput<C, 4>::Packed(
        NDArray<const C>(a_p1.Span(), sh2, st2), doms, groups2);
    const auto a_in2 = WickContractionInput<C, 4>::Packed(
        NDArray<const C>(a_p2.Span(), sh2, st2), doms, groups2);
    const auto a_adj = WickContractionInput<C, 4>::Packed(
        NDArray<const C>(a_p1.Span(), sh2, st2_t, 0, true), doms, groups2);
    const auto b_in1 = WickContractionInput<C, 4>::Dense(
        NDArray<const C>(b_d1.Span(), dsh, dst), doms);
    const auto b_in2 = WickContractionInput<C, 4>::Dense(
        NDArray<const C>(b_d2.Span(), dsh, dst), doms);

    auto build_dense = [&](const WickContractionInput<C, 4>& in) {
      auto out = AllocateSolverBuffer<C>(alloc, n * n * n * n);
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t s = 0; s < n; ++s) {
              out.Span()[((p * n + q) * n + r) * n + s] =
                  in.Read(std::array{p, q, r, s});
            }
          }
        }
      }
      return out;
    };

    WickContractionStep<8> step{};
    step.ranks = {4, 4};
    step.output_rank = 4;
    step.labels = {0, 1, 2, 3, 2, 3, 4, 5};
    step.free_labels = {0, 1, 4, 5, 0, 0, 0, 0};
    const EinsumExecutionPolicy policy{4, EinsumThreading::kAuto};

    for (const auto& [ain, bin] : std::array<
             std::pair<WickContractionInput<C, 4>, WickContractionInput<C, 4>>,
             2>{{{a_in1, b_in1}, {a_adj, b_in1}}}) {
      auto a_den = build_dense(ain);
      auto ref = AllocateSolverBuffer<C>(alloc, n * n * n * n);
      auto out_big = AllocateSolverBuffer<C>(alloc, n * n * n * n);
      auto out_small = AllocateSolverBuffer<C>(alloc, n * n * n * n);
      std::ranges::fill(ref.Span(), C{});
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          for (std::size_t t = 0; t < n; ++t) {
            for (std::size_t u = 0; u < n; ++u) {
              C acc{};
              for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t s = 0; s < n; ++s) {
                  acc += a_den.Span()[((p * n + q) * n + r) * n + s] *
                         b_d1.Span()[((r * n + s) * n + t) * n + u];
                }
              }
              ref.Span()[((p * n + q) * n + t) * n + u] = acc;
            }
          }
        }
      }

      const WickContractionPanels<C, 4> big(step, ain, bin, 2, 8UZ << 20,
                                            policy);
      const WickContractionPanels<C, 4> small(step, ain, bin, 2, 4096UZ,
                                              policy);
      auto scr_big = AllocateSolverBuffer<C>(alloc, big.WorkspaceElements());
      auto scr_small =
          AllocateSolverBuffer<C>(alloc, small.WorkspaceElements());
      big.Execute(ain, bin, NDArray<C>(out_big.Span(), dsh, dst),
                  scr_big.Span(), C{1}, C{});
      small.Execute(ain, bin, NDArray<C>(out_small.Span(), dsh, dst),
                    scr_small.Span(), C{1}, C{});
      for (std::size_t i = 0; i < ref.Size(); ++i) {
        EXPECT_NEAR(std::abs(out_big.Span()[i] - ref.Span()[i]), 0.0, 1e-12);
        EXPECT_NEAR(std::abs(out_small.Span()[i] - ref.Span()[i]), 0.0, 1e-12);
      }
    }

    // Verify Rebind on WickContractionPanels produces exact updated results.
    WickContractionPanels<C, 4> panel(step, a_in1, b_in1, 2, 8UZ << 20, policy);
    auto scr = AllocateSolverBuffer<C>(alloc, panel.WorkspaceElements());
    auto out_reb = AllocateSolverBuffer<C>(alloc, n * n * n * n);
    panel.Rebind(a_in2, b_in2);
    panel.Execute(a_in2, b_in2, NDArray<C>(out_reb.Span(), dsh, dst),
                  scr.Span(), C{1}, C{});
    auto a2_den = build_dense(a_in2);
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t t = 0; t < n; ++t) {
          for (std::size_t u = 0; u < n; ++u) {
            C acc{};
            for (std::size_t r = 0; r < n; ++r) {
              for (std::size_t s = 0; s < n; ++s) {
                acc += a2_den.Span()[((p * n + q) * n + r) * n + s] *
                       b_d2.Span()[((r * n + s) * n + t) * n + u];
              }
            }
            EXPECT_NEAR(
                std::abs(out_reb.Span()[((p * n + q) * n + t) * n + u] - acc),
                0.0, 1e-12);
          }
        }
      }
    }
  }

  // 2. Verify JointPairs and SplitPairs (rank-8, forward & transpose_pairs)
  // fast panel contraction against dense contraction.
  {
    constexpr std::size_t n = 3;
    constexpr std::size_t p_space = n * n;
    constexpr std::size_t h4 = WickMultisetCombinationCount(p_space, 4);
    constexpr std::size_t h2 = WickMultisetCombinationCount(p_space, 2);
    const IndexSpace dom{.identity = 1, .extent = n};
    const std::array<IndexSpace, 8> doms8{dom, dom, dom, dom,
                                          dom, dom, dom, dom};
    const std::array<IndexSpace, 4> doms4{dom, dom, dom, dom};
    const std::array<std::size_t, 4> dsh4{n, n, n, n};
    const std::array<std::ptrdiff_t, 4> dst4{as<std::ptrdiff_t>(n * n * n),
                                             as<std::ptrdiff_t>(n * n),
                                             as<std::ptrdiff_t>(n), 1};

    auto jp_buf = AllocateSolverBuffer<double>(alloc, h4);
    auto sp_buf = AllocateSolverBuffer<double>(alloc, h2 * h2);
    auto b_buf = AllocateSolverBuffer<double>(alloc, n * n * n * n);
    for (std::size_t i = 0; i < h4; ++i) {
      jp_buf.Span()[i] = 0.07 * as<double>((i * 11 + 3) % 23) - 0.8;
    }
    for (std::size_t i = 0; i < h2 * h2; ++i) {
      sp_buf.Span()[i] = 0.05 * as<double>((i * 13 + 7) % 19) - 0.5;
    }
    for (std::size_t i = 0; i < n * n * n * n; ++i) {
      b_buf.Span()[i] = 0.11 * as<double>((i * 5 + 1) % 17) - 0.9;
    }

    const std::array<std::size_t, 1> jsh{h4};
    const std::array<std::ptrdiff_t, 1> jst{1};
    const std::array<std::size_t, 2> ssh{h2, h2};
    const std::array<std::ptrdiff_t, 2> sst{as<std::ptrdiff_t>(h2), 1};
    const auto b_in = WickContractionInput<double, 8>::Dense(
        NDArray<const double>(b_buf.Span(), dsh4, dst4), doms4);

    WickContractionStep<12> step{};
    step.ranks = {8, 4};
    step.output_rank = 4;
    step.labels = {0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7};
    step.free_labels = {0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0};
    const EinsumExecutionPolicy policy{4, EinsumThreading::kAuto};

    for (bool tr : {false, true}) {
      const auto jp_in = WickContractionInput<double, 8>::JointPairs(
          NDArray<const double>(jp_buf.Span(), jsh, jst), doms8, 4, tr);
      const auto sp_in = WickContractionInput<double, 8>::SplitPairs(
          NDArray<const double>(sp_buf.Span(), ssh, sst), doms8, 2, 2, tr);

      for (const auto& ain : {jp_in, sp_in}) {
        auto out = AllocateSolverBuffer<double>(alloc, n * n * n * n);
        const WickContractionPanels<double, 8> panel(step, ain, b_in, 2,
                                                     4UZ << 20, policy);
        auto scr =
            AllocateSolverBuffer<double>(alloc, panel.WorkspaceElements());
        panel.Execute(ain, b_in, NDArray<double>(out.Span(), dsh4, dst4),
                      scr.Span(), 1.0, 0.0);
        for (std::size_t i0 = 0; i0 < n; ++i0) {
          for (std::size_t i1 = 0; i1 < n; ++i1) {
            for (std::size_t i2 = 0; i2 < n; ++i2) {
              for (std::size_t i3 = 0; i3 < n; ++i3) {
                double ref = 0.0;
                for (std::size_t k0 = 0; k0 < n; ++k0) {
                  for (std::size_t k1 = 0; k1 < n; ++k1) {
                    for (std::size_t k2 = 0; k2 < n; ++k2) {
                      for (std::size_t k3 = 0; k3 < n; ++k3) {
                        ref += ain.Read(
                                   std::array{i0, i1, i2, i3, k0, k1, k2, k3}) *
                               b_buf.Span()[((k0 * n + k1) * n + k2) * n + k3];
                      }
                    }
                  }
                }
                EXPECT_NEAR(out.Span()[((i0 * n + i1) * n + i2) * n + i3], ref,
                            1e-12);
              }
            }
          }
        }
      }
    }
  }

  // 3. Verify WickContractionWorkspace::RebindLeaves produces exact match.
  {
    constexpr std::size_t n = 4;
    const IndexSpace dom{.identity = 1, .extent = n};
    const std::array doms2{dom, dom};
    const std::array<std::size_t, 2> sh2{n, n};
    const std::array<std::ptrdiff_t, 2> st2{as<std::ptrdiff_t>(n), 1};

    auto a1 = AllocateSolverBuffer<double>(alloc, n * n);
    auto b1 = AllocateSolverBuffer<double>(alloc, n * n);
    auto a2 = AllocateSolverBuffer<double>(alloc, n * n);
    auto b2 = AllocateSolverBuffer<double>(alloc, n * n);
    for (std::size_t i = 0; i < n * n; ++i) {
      a1.Span()[i] = 0.2 * as<double>(i + 1);
      b1.Span()[i] = -0.15 * as<double>((i * 3) % 7 + 1);
      a2.Span()[i] = -0.3 * as<double>((i * 5) % 11 + 1);
      b2.Span()[i] = 0.25 * as<double>((i * 7) % 13 + 1);
    }
    using WS = WickContractionWorkspace<double, TestMatMulWickData>;
    using Binding = WS::Binding;
    const std::array<Binding, 2> bind1{
        Binding::Dense(NDArray<const double>(a1.Span(), sh2, st2), doms2),
        Binding::Dense(NDArray<const double>(b1.Span(), sh2, st2), doms2)};
    const std::array<Binding, 2> bind2{
        Binding::Dense(NDArray<const double>(a2.Span(), sh2, st2), doms2),
        Binding::Dense(NDArray<const double>(b2.Span(), sh2, st2), doms2)};

    auto vals = AllocateSolverBuffer<double>(alloc, WS::ValueElements(bind1));
    WS ws(alloc, bind1, vals.Span(), 4UZ << 20);
    auto scr = AllocateSolverBuffer<double>(alloc, ws.WorkspaceElements());
    ws.Execute(scr.Span());
    ws.RebindLeaves(bind2);
    ws.Execute(scr.Span());
    const auto out = ws.Output(0);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        double ref = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
          ref += a2.Span()[i * n + k] * b2.Span()[k * n + j];
        }
        EXPECT_NEAR(out.Read(out.LinearOffset(i * n + j)), ref, 1e-12);
      }
    }
  }

  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

}  // namespace autoqc
