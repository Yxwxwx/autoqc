#include "wick/wick.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory_resource>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "autoqc/wick_factors.hpp"
#include "ic/equations.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"
#include "wick/contraction.hpp"
#include "wick/graph.hpp"
#include "wick/multireference.hpp"
#include "wick/optimize.hpp"
#include "wick/packed.hpp"
#include "wick/program.hpp"
#include "wick/scalar.hpp"

namespace autoqc {

TEST(Wick, IndependentAuxiliaryIndicesAndConjugateFactors) {
  BudgetAllocator budget(SystemAllocator(), 1UZ << 20);
  PmrResource arena(budget.GetAllocator());
  const WickIndex i{0, 1, WickOccupation::kOccupied},
      j{1, 1, WickOccupation::kOccupied}, aux{0, 2, WickOccupation::kVirtual};
  const std::array axes{i, j, i, j};
  WickTerm term(&arena);
  term.summed_indices = {i, j};
  term.tensors = {{1, axes, true}, {1, axes}};
  const auto source =
      TensorEquation::FromExpression(std::span(&term, 1), {2, {}}, &arena);
  const std::array rules{WickCoulombRule{1, {3, 4}}};
  const auto equation = WickFactorizeCoulomb(source, rules, aux, &arena);
  ASSERT_EQ(equation.Terms().size(), 1UZ);
  const auto& product = equation.Terms().front();
  EXPECT_EQ(product.ReductionIndices().size(), 4UZ);
  EXPECT_EQ(product.Inputs().size(), 4UZ);
  EXPECT_EQ(
      std::ranges::count(product.Inputs(), true, &WickTensorUse::conjugates),
      2);
  EXPECT_THROW((void)WickFactorizeCoulomb(source, rules, i, &arena),
               ArrayError);
  EXPECT_THROW((void)WickFactorizeCoulomb(
                   source, std::array{rules[0], rules[0]}, aux, &arena),
               ArrayError);
}

TEST(Wick, ShareFactoredPermutationsWithOneOverallSign) {
  BudgetAllocator budget(SystemAllocator(), 1UZ << 20);
  PmrResource arena(budget.GetAllocator());
  const auto make = [&](std::uint64_t id, int sign, bool conjugate,
                        bool transpose_sign, bool nested = false,
                        bool reverse = false) {
    const WickIndex i{id, 1, WickOccupation::kOccupied},
        j{id + 1, 1, WickOccupation::kOccupied},
        k{id + 2, 1, WickOccupation::kOccupied},
        l{id + 3, 1, WickOccupation::kOccupied};
    const std::array ij{i, j}, ik{i, k}, kj{k, j}, jk{j, k}, il{i, l}, kl{k, l},
        lk{l, k}, lj{l, j}, jl{j, l};
    return TensorEquation::Generate({id, ij}, &arena, [&](auto emit) {
      WickTerm term(&arena);
      term.coefficient.real = WickRational{sign};
      term.summed_indices = {k};
      term.tensors = {{1, ik}, {2, kj, conjugate}};
      if (nested) {
        term.summed_indices.push_back(l);
        term.tensors = {{1, reverse ? kj : ik},
                        {2, reverse ? il : kl},
                        {3, reverse ? lk : lj}};
      }
      emit(term);
      if (transpose_sign) {
        term.coefficient = -term.coefficient;
      }
      term.tensors.back().indices = nested ? (reverse ? kl : jl) : jk;
      emit(term);
    });
  };
  const auto a = make(11, 1, false, true);
  const auto b = make(12, -1, false, true);
  const auto c = make(13, 1, true, true);
  const auto d = make(14, 1, false, false);
  const auto e = make(15, 1, false, true, true);
  const auto f = make(16, -1, false, true, true);
  const auto g = make(17, 1, false, true, true, true),
             h = make(18, -1, false, true, true, true);
  const auto program = WickContractionProgram::BuildFactored(
      std::array{&a, &b, &c, &d, &e, &f, &g, &h}, &arena,
      WickContractionProgram::AxisOrder::kFlexible);
  const auto root = [&](std::size_t idx) -> const TensorEquationTerm& {
    return program.Nodes()[program.Outputs()[idx]].Terms().front();
  };
  ASSERT_EQ(program.Outputs().size(), 8UZ);
  EXPECT_EQ(root(0).Inputs()[0].tensor, root(1).Inputs()[0].tensor);
  EXPECT_EQ(root(0).Coefficient(), -root(1).Coefficient());
  EXPECT_NE(root(0).Inputs()[0].tensor, root(2).Inputs()[0].tensor);
  EXPECT_NE(root(0).Inputs()[0].tensor, root(3).Inputs()[0].tensor);
  // Opposite signs must propagate through nested products in both axis orders.
  EXPECT_EQ(root(4).Inputs()[0].tensor, root(5).Inputs()[0].tensor);
  EXPECT_EQ(root(4).Coefficient(), -root(5).Coefficient());
  EXPECT_EQ(root(6).Inputs()[0].tensor, root(7).Inputs()[0].tensor);
  EXPECT_EQ(root(6).Coefficient(), -root(7).Coefficient());
}

TEST(Wick, ReuseLoweredSumsAcrossFreeIndexNames) {
  BudgetAllocator budget(SystemAllocator(), 1UZ << 20);
  PmrResource arena(budget.GetAllocator());
  // After extracting A, the inner sum B*C + D*E has no common input.
  const auto make = [&](std::uint64_t id, int sign, bool conjugate) {
    const WickIndex i{id, 1, WickOccupation::kOccupied},
        j{id + 1, 1, WickOccupation::kOccupied},
        k{id + 2, 1, WickOccupation::kOccupied},
        l{id + 3, 1, WickOccupation::kOccupied};
    const std::array ij{i, j}, ik{i, k}, kl{k, l}, lj{l, j};
    return TensorEquation::Generate({id, ij}, &arena, [&](auto emit) {
      WickTerm term(&arena);
      term.coefficient.real = WickRational{sign};
      term.summed_indices = {k, l};
      term.tensors = {{1, ik}, {2, kl}, {3, lj}};
      emit(term);
      term.tensors = {{1, ik}, {4, kl}, {5, lj, conjugate}};
      emit(term);
    });
  };
  const auto a = make(10, 1, false), b = make(20, -1, false),
             c = make(30, 1, true);
  const auto program =
      WickContractionProgram::BuildFactored(std::array{&a, &b, &c}, &arena);
  const auto root = [&](auto i) -> const TensorEquationTerm& {
    return program.Nodes()[program.Outputs()[i]].Terms().front();
  };
  ASSERT_EQ(program.Outputs().size(), 3UZ);
  EXPECT_EQ(root(0).Inputs()[0].tensor, root(1).Inputs()[0].tensor);
  EXPECT_EQ(root(0).Coefficient(), -root(1).Coefficient());
  EXPECT_NE(root(0).Inputs()[0].tensor, root(2).Inputs()[0].tensor);
  EXPECT_EQ(program.Stats().binary_steps, 5UZ);
}

TEST(Wick, GeneratedBilinearComplexFactors) {
  using C = std::complex<double>;
  BudgetAllocator budget(SystemAllocator(), 1UZ << 20);
  const std::array<C, 8> values{C{1, 2}, C{3, -1},  C{2, 0}, C{-1, 3},
                                C{3, 2}, C{-2, -1}, C{2, 2}, C{1, 0}};
  const NDArray<const C, 3> b(values, {2, 2, 2});
  const NDArray<const C, 2> d(std::span(values).first(4), {2, 2});
  std::array<C, 4> j{}, k{};
  std::array<C, 8> mo{};
  std::array<C, 16> eri{}, anti{};
  const NDArray<C, 2> j_out(j, {2, 2}), k_out(k, {2, 2});
  const NDArray<C, 3> mo_out(mo, {2, 2, 2});
  const NDArray<C, 4> g_out(eri, {2, 2, 2, 2}), v_out(anti, {2, 2, 2, 2});
  const auto run = [&]<class Plan>(const typename Plan::Inputs& inputs,
                                   const auto& result) {
    std::array<C, 256> scratch{};
    const Plan plan(budget.GetAllocator(), inputs, result.AsDynamic(),
                    sizeof(scratch));
    if constexpr (!std::same_as<Plan, WickFactorAntisymmetric<C>>) {
      EXPECT_EQ(plan.MetadataBytes(), 0UZ);
      EXPECT_EQ(budget.Stats().live_bytes, 0UZ);
    }
    const auto before = budget.Stats().allocations;
    plan.Execute(inputs, result.AsDynamic(), scratch);
    EXPECT_EQ(budget.Stats().allocations, before);
  };
  const auto f = b.AsDynamic(), density = d.AsDynamic();
  run.template operator()<WickFactorJ<C>>({f, f, density}, j_out);
  run.template operator()<WickFactorK<C>>({f, f, density}, k_out);
  run.template operator()<WickFactorERI<C>>({f, f}, g_out);
  run.template operator()<WickFactorAntisymmetric<C>>({f, f, f, f}, v_out);
  run.template operator()<WickFactorAO2MO<C>>({f, density, density}, mo_out);
#if defined(AUTOQC_TEST_HAS_AUTODIFF)
  {
    BudgetAllocator empty(SystemAllocator(), 0);
    using Recipe = WickFactorERI<C>;
    const Recipe::Inputs inputs{f, f};
    const Recipe plan(empty.GetAllocator(), inputs, g_out.AsDynamic());
    std::array<C, 256> work{};
    std::array<C, 16> tangent{};
    std::array<C, 8> left{}, right{};
    plan.JvpInto(inputs, {values, values}, tangent, work);
    plan.VjpInto(inputs, eri, {left, right}, work);
    double forward = 0, reverse = 0;
    for (auto i = 0UZ; i < eri.size(); ++i) {
      EXPECT_EQ(tangent[i], 2. * eri[i]);
      forward += std::real(std::conj(eri[i]) * tangent[i]);
    }
    for (auto i = 0UZ; i < values.size(); ++i) {
      reverse += std::real(std::conj(values[i]) * (left[i] + right[i]));
    }
    EXPECT_DOUBLE_EQ(forward, reverse);
  }
#endif
  const auto g = [&](std::size_t p, std::size_t q, std::size_t r,
                     std::size_t s) {
    return b.At({0, p, q}) * b.At({0, r, s}) +
           b.At({1, p, q}) * b.At({1, r, s});
  };
  for (std::size_t p = 0; p < 2; ++p) {
    for (std::size_t q = 0; q < 2; ++q) {
      C direct{}, exchange{};
      std::array<C, 2> transformed{};
      for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t s = 0; s < 2; ++s) {
          EXPECT_EQ(g_out.At({p, q, r, s}), g(p, q, r, s));
          EXPECT_EQ(v_out.At({p, q, r, s}), g(p, r, q, s) - g(p, s, q, r));
          direct += g(p, q, r, s) * d.At({s, r});
          exchange += g(p, r, s, q) * d.At({r, s});
          for (std::size_t x = 0; x < 2; ++x) {
            transformed[x] +=
                std::conj(d.At({r, p})) * b.At({x, r, s}) * d.At({s, q});
          }
        }
      }
      EXPECT_EQ(j_out.At({p, q}), direct);
      EXPECT_EQ(k_out.At({p, q}), exchange);
      for (std::size_t x = 0; x < 2; ++x) {
        EXPECT_EQ(mo_out.At({x, p, q}), transformed[x]);
      }
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0UZ);
}

TEST(WickPacked, ThreadBudgetSupportsSerialPacking) {
  EXPECT_THROW((void)WickFastBinomial(kMaxAllocation, 2), ArrayError);
  static_assert(MultisetColex4(9, 2, 6, 1) == 555);
  for (auto d : {256UZ, 257UZ}) {
    EXPECT_EQ(MultisetColex4(d, d, d, d),
              MultisetCombinationCount(d + 1, 4) - 1);
  }
  EXPECT_THROW((void)MultisetColex4(0, 1, 2, kMaxAllocation), ArrayError);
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

  {
    MRSpinorTerm term(&resource);
    const auto index = MRMakeIndex(2, MROrbitalDomain::kActive);
    const auto external = MRMakeIndex(2, MROrbitalDomain::kExternal);
    term.summed.push_back(index);
    term.deltas.push_back({index, external});
    std::array avoid{MRMakeIndex(1220, MROrbitalDomain::kInactive)};
    const auto changed = MRRelabelSpinorDummies(term, avoid, {}, &resource);
    EXPECT_EQ(changed.summed[0].label, 1221UZ);
    EXPECT_EQ(changed.deltas[0].lhs, changed.summed[0]);
    EXPECT_EQ(changed.deltas[0].rhs, external);
    EXPECT_EQ(term.summed[0], index);
    avoid[0].label = std::numeric_limits<std::uint64_t>::max();
    EXPECT_THROW((void)MRRelabelSpinorDummies(term, {}, avoid, &resource),
                 ArrayError);
  }
  // [a_i^+ a_j, a_k^+] = delta(j,k) a_i^+. Reversing the operands
  // changes both the sign and the order of the delta indices.
  {
    const auto i = MRMakeIndex(1, MROrbitalDomain::kActive);
    const auto j = MRMakeIndex(2, MROrbitalDomain::kActive);
    const auto k = MRMakeIndex(3, MROrbitalDomain::kActive);
    MRSpinorTerm one(&resource), create(&resource);
    one.operators = {{i, WickOperator::kCreation},
                     {j, WickOperator::kAnnihilation}};
    create.operators = {{k, WickOperator::kCreation}};
    for (bool reverse : {false, true}) {
      const auto terms =
          MRSpinorCommutator({reverse ? &create : &one, 1},
                             {reverse ? &one : &create, 1}, {}, &resource);
      ASSERT_EQ(terms.size(), 1UZ);
      const auto& term = terms.front();
      EXPECT_EQ(term.coefficient, reverse ? -one.coefficient : one.coefficient);
      ASSERT_EQ(term.operators.size(), 1UZ);
      EXPECT_EQ(term.operators.front(), one.operators.front());
      ASSERT_EQ(term.deltas.size(), 1UZ);
      EXPECT_EQ(term.deltas.front(),
                reverse ? (WickDelta{k, j}) : (WickDelta{j, k}));
    }
  }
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

// These members follow the generated Wick recipe interface.
// NOLINTBEGIN(readability-identifier-naming)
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
// NOLINTEND(readability-identifier-naming)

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
    constexpr auto layout = [] {
      constexpr std::array dims{4UZ, 4UZ};
      const WS::LeafShapes shapes{dims, dims};
      return WS::DenseLayout(shapes);
    }();
    static_assert(layout.Bytes() == (1 + n * n) * sizeof(double));
    static_assert([] {
      constexpr std::array dims{4UZ, 4UZ};
      const WS::LeafShapes shapes{dims, dims};
      return WS::PartitionOutputs(shapes, 0, 2)[0] &&
             !WS::PartitionOutputs(shapes, 1, 2)[0];
    }());
    const std::array<Binding, 2> bind1{
        Binding::Dense(NDArray<const double>(a1.Span(), sh2, st2), doms2),
        Binding::Dense(NDArray<const double>(b1.Span(), sh2, st2), doms2)};
    const std::array<Binding, 2> bind2{
        Binding::Dense(NDArray<const double>(a2.Span(), sh2, st2), doms2),
        Binding::Dense(NDArray<const double>(b2.Span(), sh2, st2), doms2)};

    auto vals = AllocateSolverBuffer<double>(alloc, WS::ValueElements(bind1));
    EXPECT_EQ(vals.Span().size_bytes(), layout.Bytes());
    EXPECT_THROW(
        (void)WS(alloc, std::span<const Binding>{}, vals.Span(), 4UZ << 20),
        ArrayError);
    const std::array short_axis{n};
    EXPECT_THROW((void)WS::DenseLayout(WS::LeafShapes{sh2, short_axis}),
                 ArrayError);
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

// These members follow the generated Wick recipe interface.
// NOLINTBEGIN(readability-identifier-naming)
struct TestW1PackedMapData {
  static constexpr std::size_t kLeaves = 2, kSlots = 4, kRank = 8, kAxes = 12;
  static constexpr std::array<std::pair<std::size_t, std::size_t>, kSlots>
      lifetimes{{{0, 1}, {0, 1}, {0, 1}, {0, 1}}};
  static constexpr std::array<bool, kSlots> retained{true, true, true, true};
  static constexpr std::array<WickContractionSlot<kRank>, kSlots> slots{{
      WickContractionSlot<kRank>{
          8,
          {{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 6}, {0, 7}}}},
      WickContractionSlot<kRank>{4, {{{1, 0}, {1, 1}, {1, 2}, {1, 3}}}},
      WickContractionSlot<kRank>{0, {{}}},
      WickContractionSlot<kRank>{4, {{{0, 0}, {0, 1}, {0, 4}, {0, 5}}}},
  }};
  static constexpr std::array<std::size_t, 1> outputs{3};
  static constexpr std::array<std::size_t, 0> zero_outputs{};
  static constexpr std::array<WickContractionStep<kAxes>, 1> steps{{
      WickContractionStep<kAxes>{{0, 1},
                                 {8, 4},
                                 {false, false},
                                 3,
                                 4,
                                 {0, 1, 2, 3, 4, 5, 6, 7, 2, 3, 6, 7},
                                 {0, 1, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0},
                                 1.25,
                                 -0.5,
                                 true},
  }};
};
// NOLINTEND(readability-identifier-naming)

TEST(WickTest, W1PackedReductionAndMicrokernels) {
  BudgetAllocator budget(SystemAllocator(), 64UZ << 20);
  const auto alloc = budget.GetAllocator();
  const EinsumExecutionPolicy policy{4, EinsumThreading::kAuto};

  // 1. Complex Packed({4,4}) * TrustedDense({2,2}) exercising n_mixed == 2
  //    slow/fast cache path, 2!*2! = 4 contracted-domain reduction, free-group
  //    fast scatter (m_perms = 4), conjugation, and beta=0 / beta=1.
  {
    constexpr std::size_t n = 6;
    const auto c4 = WickCombinationCount(n, 4);
    const IndexSpace dom{.identity = 11, .extent = n};
    const std::array doms8{dom, dom, dom, dom, dom, dom, dom, dom};
    const std::array doms4{dom, dom, dom, dom};
    const std::array<std::size_t, 2> psh{c4, c4};
    const std::array<std::ptrdiff_t, 2> pst{as<std::ptrdiff_t>(c4), 1};
    const std::array<std::ptrdiff_t, 2> pst_tr{1, as<std::ptrdiff_t>(c4)};
    const std::array<std::size_t, 4> dsh4{n, n, n, n};
    const std::array<std::ptrdiff_t, 4> dst4{as<std::ptrdiff_t>(n * n * n),
                                             as<std::ptrdiff_t>(n * n),
                                             as<std::ptrdiff_t>(n), 1};

    auto a_buf = AllocateSolverBuffer<std::complex<double>>(alloc, c4 * c4);
    auto b_buf =
        AllocateSolverBuffer<std::complex<double>>(alloc, n * n * n * n);
    for (std::size_t i = 0; i < c4 * c4; ++i) {
      a_buf.Span()[i] = {0.07 * as<double>((i * 11 + 3) % 19) - 0.5,
                         -0.05 * as<double>((i * 7 + 5) % 13) + 0.3};
    }
    // Construct genuinely antisymmetric B(p,q,r,s) = -B(q,p,r,s) = -B(p,q,s,r).
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            std::complex<double> val{};
            if (p != q && r != s) {
              const auto p0 = std::min(p, q), p1 = std::max(p, q);
              const auto r0 = std::min(r, s), r1 = std::max(r, s);
              const double sg = ((p < q) == (r < s)) ? 1.0 : -1.0;
              val = {sg * (0.13 * as<double>(p0 + 2 * p1 + 3 * r0 + 5 * r1)),
                     sg * (-0.09 * (as<double>(p1) + 2.0 * as<double>(r0) -
                                    as<double>(r1)))};
            }
            b_buf.Span()[((p * n + q) * n + r) * n + s] = val;
          }
        }
      }
    }

    const std::array<std::size_t, 2> g44{4, 4};
    const std::array<std::size_t, 2> g22{2, 2};
    const auto b_trusted =
        WickContractionInput<std::complex<double>, 8>::TrustedDense(
            NDArray<const std::complex<double>>(b_buf.Span(), dsh4, dst4),
            doms4, g22);

    // C(a,b,e,f) = sum_{c,d,g,h} A(a,b,c,d; e,f,g,h) * B(c,d,g,h)
    WickContractionStep<12> step{};
    step.ranks = {8, 4};
    step.output_rank = 4;
    step.labels = {0, 1, 2, 3, 4, 5, 6, 7, 2, 3, 6, 7};
    step.free_labels = {0, 1, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0};

    for (bool adj_a : {false, true}) {
      for (bool conj_b : {false, true}) {
        step.conjugates = {false, conj_b};
        const auto a_in = WickContractionInput<std::complex<double>, 8>::Packed(
            NDArray<const std::complex<double>>(a_buf.Span(), psh,
                                                adj_a ? pst_tr : pst, 0, adj_a),
            doms8, g44);
        EXPECT_TRUE(a_in.HasAntisymmetricGroups());
        EXPECT_TRUE(b_trusted.HasAntisymmetricGroups());

        const WickContractionPanels<std::complex<double>, 8> panel(
            step, a_in, b_trusted, 2, 4UZ << 20, policy);
        auto scr = AllocateSolverBuffer<std::complex<double>>(
            alloc, panel.WorkspaceElements());
        auto out =
            AllocateSolverBuffer<std::complex<double>>(alloc, n * n * n * n);
        WickStepProfile prof{};
        const std::complex<double> alpha{1.25, -0.5};
        panel.Execute(a_in, b_trusted,
                      NDArray<std::complex<double>>(out.Span(), dsh4, dst4),
                      scr.Span(), alpha, std::complex<double>{0.0, 0.0}, &prof);
        EXPECT_EQ(prof.multiplicity, 4UZ);
        EXPECT_EQ(prof.k_full, n * n * n * n);
        EXPECT_EQ(prof.k_eff,
                  WickCombinationCount(n, 2) * WickCombinationCount(n, 2));
        // Standalone panel has no GroupMap cache -> kFallback; workspace test
        // below verifies kAntisymMap with n_mixed_a == 2.
        EXPECT_EQ(prof.pack_a_path, WickPackPath::kFallback);

        // Also verify beta == 1 accumulation path doubles the result.
        auto out2 =
            AllocateSolverBuffer<std::complex<double>>(alloc, n * n * n * n);
        std::ranges::copy(out.Span(), out2.Span().begin());
        panel.Execute(a_in, b_trusted,
                      NDArray<std::complex<double>>(out2.Span(), dsh4, dst4),
                      scr.Span(), alpha, std::complex<double>{1.0, 0.0});

        // Independent explicit nested-sum oracle.
        for (std::size_t i0 = 0; i0 < n; ++i0) {
          for (std::size_t i1 = 0; i1 < n; ++i1) {
            for (std::size_t i4 = 0; i4 < n; ++i4) {
              for (std::size_t i5 = 0; i5 < n; ++i5) {
                std::complex<double> ref{};
                for (std::size_t c = 0; c < n; ++c) {
                  for (std::size_t d = 0; d < n; ++d) {
                    for (std::size_t g = 0; g < n; ++g) {
                      for (std::size_t h = 0; h < n; ++h) {
                        auto bv = b_buf.Span()[((c * n + d) * n + g) * n + h];
                        if (conj_b) {
                          bv = std::conj(bv);
                        }
                        ref +=
                            a_in.Read(std::array{i0, i1, c, d, i4, i5, g, h}) *
                            bv;
                      }
                    }
                  }
                }
                ref *= alpha;
                const auto idx = ((i0 * n + i1) * n + i4) * n + i5;
                EXPECT_NEAR(std::abs(out.Span()[idx] - ref), 0.0, 1e-11);
                EXPECT_NEAR(std::abs(out2.Span()[idx] - 2.0 * ref), 0.0, 1e-11);
              }
            }
          }
        }
        // Also verify via WickContractionWorkspace (which builds GroupMaps and
        // exercises PackPanel Fast path 2 with n_mixed_a == 2).
        if (!conj_b) {
          using WS = WickContractionWorkspace<std::complex<double>,
                                              TestW1PackedMapData>;
          const std::array<WS::Binding, 2> leaves{a_in, b_trusted};
          auto vals = AllocateSolverBuffer<std::complex<double>>(
              alloc, WS::ValueElements(leaves));
          WS ws(alloc, leaves, vals.Span(), 4UZ << 20, policy);
          auto wscr = AllocateSolverBuffer<std::complex<double>>(
              alloc, ws.WorkspaceElements());
          std::array<WickStepProfile, 1> sp_arr{};
          WickExecutionProfile eprof{};
          eprof.per_step = sp_arr;
          ws.Execute(wscr.Span(), &eprof);
          EXPECT_EQ(sp_arr[0].pack_a_path, WickPackPath::kAntisymMap);
          EXPECT_EQ(sp_arr[0].n_mixed_a, 2UZ);
          EXPECT_EQ(sp_arr[0].multiplicity, 4UZ);
          const auto wout = ws.Output(0);
          for (std::size_t idx = 0; idx < n * n * n * n; ++idx) {
            EXPECT_NEAR(
                std::abs(wout.Read(wout.LinearOffset(idx)) - out.Span()[idx]),
                0.0, 1e-11);
          }
        }
      }
    }
  }

  // 2. 3! contracted-domain reduction + TrustedDense * TrustedDense routing.
  {
    constexpr std::size_t n = 5;
    const IndexSpace dom{.identity = 12, .extent = n};
    const std::array doms4{dom, dom, dom, dom};
    const std::array<std::size_t, 4> sh4{n, n, n, n};
    const std::array<std::ptrdiff_t, 4> st4{as<std::ptrdiff_t>(n * n * n),
                                            as<std::ptrdiff_t>(n * n),
                                            as<std::ptrdiff_t>(n), 1};
    const std::array<std::size_t, 2> sh2{n, n};
    const std::array<std::ptrdiff_t, 2> st2{as<std::ptrdiff_t>(n), 1};

    auto a_buf =
        AllocateSolverBuffer<std::complex<double>>(alloc, n * n * n * n);
    auto b_buf =
        AllocateSolverBuffer<std::complex<double>>(alloc, n * n * n * n);
    auto fill_asym31 = [&](std::span<std::complex<double>> dst, double seed) {
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t s = 0; s < n; ++s) {
              std::array<std::size_t, 3> t{p, q, r};
              int parity = 1;
              for (std::size_t a = 1; a < 3; ++a) {
                for (std::size_t at = a; at > 0 && t[at] < t[at - 1]; --at) {
                  std::swap(t[at], t[at - 1]);
                  parity = -parity;
                }
              }
              if (t[0] == t[1] || t[1] == t[2]) {
                parity = 0;
              }
              const std::size_t code =
                  parity ? (t[0] + WickCombinationCount(t[1], 2) +
                            WickCombinationCount(t[2], 3))
                         : 0UZ;
              dst[((p * n + q) * n + r) * n + s] =
                  parity
                      ? std::complex<double>{as<double>(parity) *
                                                 (seed +
                                                  0.1 *
                                                      as<double>(code + 3 * s)),
                                             as<double>(parity) *
                                                 (-0.07 * as<double>(code + 1) +
                                                  0.03 * as<double>(s))}
                      : std::complex<double>{};
            }
          }
        }
      }
    };
    fill_asym31(a_buf.Span(), 0.25);
    fill_asym31(b_buf.Span(), -0.4);

    const std::array<std::size_t, 2> g31{3, 1};
    const auto a_in =
        WickContractionInput<std::complex<double>, 8>::TrustedDense(
            NDArray<const std::complex<double>>(a_buf.Span(), sh4, st4), doms4,
            g31);
    const auto b_in =
        WickContractionInput<std::complex<double>, 8>::TrustedDense(
            NDArray<const std::complex<double>>(b_buf.Span(), sh4, st4), doms4,
            g31);

    WickContractionStep<8> step{};
    step.ranks = {4, 4};
    step.output_rank = 2;
    step.labels = {0, 1, 2, 3, 0, 1, 2, 4};
    step.free_labels = {3, 4, 0, 0, 0, 0, 0, 0};

    EXPECT_TRUE(
        (WickContractionPanels<std::complex<double>,
                               8>::HasSharedContractedReduction(step, a_in,
                                                                b_in)));
    const WickContractionPanels<std::complex<double>, 8> panel(
        step, a_in, b_in, 2, 4UZ << 20, policy);
    auto scr = AllocateSolverBuffer<std::complex<double>>(
        alloc, panel.WorkspaceElements());
    auto out = AllocateSolverBuffer<std::complex<double>>(alloc, n * n);
    WickStepProfile prof{};
    panel.Execute(a_in, b_in,
                  NDArray<std::complex<double>>(out.Span(), sh2, st2),
                  scr.Span(), {1.0, 0.0}, {0.0, 0.0}, &prof);
    EXPECT_EQ(prof.multiplicity, 6UZ);
    EXPECT_EQ(prof.k_full, n * n * n);
    EXPECT_EQ(prof.k_eff, WickCombinationCount(n, 3));

    for (std::size_t s0 = 0; s0 < n; ++s0) {
      for (std::size_t s1 = 0; s1 < n; ++s1) {
        std::complex<double> ref{};
        for (std::size_t p = 0; p < n; ++p) {
          for (std::size_t q = 0; q < n; ++q) {
            for (std::size_t r = 0; r < n; ++r) {
              ref += a_buf.Span()[((p * n + q) * n + r) * n + s0] *
                     b_buf.Span()[((p * n + q) * n + r) * n + s1];
            }
          }
        }
        EXPECT_NEAR(std::abs(out.Span()[s0 * n + s1] - ref), 0.0, 1e-11);
      }
    }
  }

  // 3. Negative counterexample: single-sided antisymmetry must NOT apply 2!.
  {
    constexpr std::size_t n = 5;
    const auto c2 = WickCombinationCount(n, 2);
    const IndexSpace dom{.identity = 13, .extent = n};
    const std::array doms4{dom, dom, dom, dom};
    const std::array<std::size_t, 2> psh{c2, c2};
    const std::array<std::ptrdiff_t, 2> pst{as<std::ptrdiff_t>(c2), 1};
    const std::array<std::size_t, 2> sh2{n, n};
    const std::array<std::ptrdiff_t, 2> st2{as<std::ptrdiff_t>(n), 1};
    const std::array<std::size_t, 2> g22{2, 2};

    auto a_buf = AllocateSolverBuffer<double>(alloc, c2 * c2);
    auto b_buf = AllocateSolverBuffer<double>(alloc, n * n);
    for (std::size_t i = 0; i < c2 * c2; ++i) {
      a_buf.Span()[i] = 0.2 * as<double>(i + 1);
    }
    // Asymmetric B (neither symmetric nor antisymmetric).
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        b_buf.Span()[p * n + q] = 0.3 * as<double>(p) + 0.7 * as<double>(q * q);
      }
    }
    const auto a_in = WickContractionInput<double, 4>::Packed(
        NDArray<const double>(a_buf.Span(), psh, pst), doms4, g22);
    const auto b_in = WickContractionInput<double, 4>::Dense(
        NDArray<const double>(b_buf.Span(), sh2, st2), std::array{dom, dom});
    EXPECT_FALSE(b_in.HasAntisymmetricGroups());

    WickContractionStep<6> step{};
    step.ranks = {4, 2};
    step.output_rank = 2;
    step.labels = {0, 1, 2, 3, 2, 3};
    step.free_labels = {0, 1, 0, 0, 0, 0};

    const WickContractionPanels<double, 4> panel(step, a_in, b_in, 2, 4UZ << 20,
                                                 policy);
    auto scr = AllocateSolverBuffer<double>(alloc, panel.WorkspaceElements());
    auto out = AllocateSolverBuffer<double>(alloc, n * n);
    WickStepProfile prof{};
    panel.Execute(a_in, b_in, NDArray<double>(out.Span(), sh2, st2), scr.Span(),
                  1.0, 0.0, &prof);
    EXPECT_EQ(prof.multiplicity, 1UZ);
    EXPECT_EQ(prof.k_eff, n * n);

    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        double ref = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
          for (std::size_t l = 0; l < n; ++l) {
            ref += a_in.Read(std::array{i, j, k, l}) * b_buf.Span()[k * n + l];
          }
        }
        EXPECT_NEAR(out.Span()[i * n + j], ref, 1e-12);
      }
    }
  }

  // 4. Direct unary fast path (inputs=1, N=1, K=1) with width-3 and width-4
  //    free antisymmetric groups exercising expand_group_perms (w=3 and w>=4).
  {
    constexpr std::size_t n = 5;
    const auto c4 = WickCombinationCount(n, 4);
    const IndexSpace dom{.identity = 14, .extent = n};
    const std::array doms4{dom, dom, dom, dom};
    const std::array<std::size_t, 1> psh{c4};
    const std::array<std::ptrdiff_t, 1> pst{1};
    const std::array<std::size_t, 1> g4{4};
    const std::array<std::size_t, 4> dsh4{n, n, n, n};
    const std::array<std::ptrdiff_t, 4> dst4{as<std::ptrdiff_t>(n * n * n),
                                             as<std::ptrdiff_t>(n * n),
                                             as<std::ptrdiff_t>(n), 1};

    auto a_buf = AllocateSolverBuffer<double>(alloc, c4);
    for (std::size_t i = 0; i < c4; ++i) {
      a_buf.Span()[i] = 0.5 * as<double>(i + 1) - 1.2;
    }
    const auto a_in = WickContractionInput<double, 4>::Packed(
        NDArray<const double>(a_buf.Span(), psh, pst), doms4, g4);
    WickContractionStep<4> step{};
    step.ranks = {4, 0};
    step.output_rank = 4;
    step.labels = {0, 1, 2, 3};
    step.free_labels = {3, 1, 0, 2};  // non-trivial permutation

    const WickContractionPanels<double, 4> panel(
        step, a_in, WickContractionInput<double, 4>{}, 1, 4UZ << 20, policy);
    auto scr = AllocateSolverBuffer<double>(alloc, panel.WorkspaceElements());
    auto out = AllocateSolverBuffer<double>(alloc, n * n * n * n);
    WickStepProfile prof{};
    panel.Execute(a_in, WickContractionInput<double, 4>{},
                  NDArray<double>(out.Span(), dsh4, dst4), scr.Span(), 1.5, 0.0,
                  &prof);
    EXPECT_EQ(prof.gemm_calls, 0U);
    for (std::size_t a = 0; a < n; ++a) {
      for (std::size_t b = 0; b < n; ++b) {
        for (std::size_t c = 0; c < n; ++c) {
          for (std::size_t d = 0; d < n; ++d) {
            const double ref = 1.5 * a_in.Read(std::array{c, b, d, a});
            EXPECT_NEAR(out.Span()[((a * n + b) * n + c) * n + d], ref, 1e-12);
          }
        }
      }
    }
  }

  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

// These members follow the generated Wick recipe interface.
// NOLINTBEGIN(readability-identifier-naming)
struct TestW2MultiUseJointData {
  static constexpr std::size_t kLeaves = 2, kSlots = 5, kRank = 8, kAxes = 12;
  static constexpr std::array<std::pair<std::size_t, std::size_t>, kSlots>
      lifetimes{{{0, 2}, {0, 2}, {0, 2}, {0, 2}, {1, 2}}};
  static constexpr std::array<bool, kSlots> retained{true, true, true, true,
                                                     true};
  static constexpr std::array<WickContractionSlot<kRank>, kSlots> slots{{
      WickContractionSlot<kRank>{
          8,
          {{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 6}, {0, 7}}}},
      WickContractionSlot<kRank>{4, {{{1, 0}, {1, 1}, {1, 2}, {1, 3}}}},
      WickContractionSlot<kRank>{0, {{}}},
      WickContractionSlot<kRank>{4, {{{0, 0}, {0, 1}, {0, 2}, {0, 3}}}},
      WickContractionSlot<kRank>{4, {{{0, 0}, {0, 1}, {0, 4}, {0, 5}}}},
  }};
  static constexpr std::array<std::size_t, 2> outputs{3, 4};
  static constexpr std::array<std::size_t, 0> zero_outputs{};
  static constexpr std::array<WickContractionStep<kAxes>, 2> steps{{
      WickContractionStep<kAxes>{{0, 1},
                                 {8, 4},
                                 {false, false},
                                 3,
                                 4,
                                 {0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7},
                                 {0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0},
                                 1.0,
                                 0.0,
                                 true},
      WickContractionStep<kAxes>{{0, 1},
                                 {8, 4},
                                 {false, false},
                                 4,
                                 4,
                                 {0, 1, 2, 3, 4, 5, 6, 7, 2, 3, 6, 7},
                                 {0, 1, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0},
                                 0.5,
                                 0.0,
                                 true},
  }};
};
// NOLINTEND(readability-identifier-naming)

TEST(WickTest, W2OperandCacheEpochsAndOuterParallelism) {
  BudgetAllocator<true> budget(SystemAllocator(), 64UZ << 20);
  const auto alloc = budget.GetAllocator();

  // 1. Bounded JointPairs/SplitPairs dense expansion + same-address mutation
  //    invalidation + explicit epoch cache hit/miss.
  {
    constexpr std::size_t n = 3;
    constexpr std::size_t p_space = n * n;
    constexpr std::size_t h4 = WickMultisetCombinationCount(p_space, 4);
    const IndexSpace dom{.identity = 21, .extent = n};
    const std::array doms8{dom, dom, dom, dom, dom, dom, dom, dom};
    const std::array doms4{dom, dom, dom, dom};
    const std::array<std::size_t, 1> jsh{h4};
    const std::array<std::ptrdiff_t, 1> jst{1};
    const std::array<std::size_t, 4> dsh4{n, n, n, n};
    const std::array<std::ptrdiff_t, 4> dst4{as<std::ptrdiff_t>(n * n * n),
                                             as<std::ptrdiff_t>(n * n),
                                             as<std::ptrdiff_t>(n), 1};

    auto jp_buf = AllocateSolverBuffer<double>(alloc, h4);
    auto b_buf = AllocateSolverBuffer<double>(alloc, n * n * n * n);
    for (std::size_t i = 0; i < h4; ++i) {
      jp_buf.Span()[i] = 0.05 * as<double>((i * 11 + 3) % 23) - 0.6;
    }
    for (std::size_t i = 0; i < n * n * n * n; ++i) {
      b_buf.Span()[i] = 0.09 * as<double>((i * 5 + 1) % 17) - 0.4;
    }

    using WS = WickContractionWorkspace<double, TestW2MultiUseJointData>;
    const std::array<WS::Binding, 2> leaves{
        WS::Binding::JointPairs(NDArray<const double>(jp_buf.Span(), jsh, jst),
                                doms8, 4, false),
        WS::Binding::Dense(NDArray<const double>(b_buf.Span(), dsh4, dst4),
                           doms4)};

    // Tight operand_cache_bytes (1024 B < 3^8*8 = 52488 B) must NOT expand.
    {
      auto vals =
          AllocateSolverBuffer<double>(alloc, WS::ValueElements(leaves));
      WS ws_noexp(alloc, leaves, vals.Span(), 4UZ << 20,
                  WickExecutionPolicy{.einsum = {4, EinsumThreading::kAuto},
                                      .operand_cache_bytes = 1024UZ});
      EXPECT_FALSE(ws_noexp.IsLeafExpanded(0));
      EXPECT_EQ(ws_noexp.OperandCacheBytes(), 0UZ);
    }

    // Sufficient operand_cache_bytes expands leaf 0 once and reuses across both
    // steps.
    auto vals_ref =
        AllocateSolverBuffer<double>(alloc, WS::ValueElements(leaves));
    WS ws_ref(alloc, leaves, vals_ref.Span(), 4UZ << 20,
              EinsumExecutionPolicy{4, EinsumThreading::kAuto});
    auto scr_ref =
        AllocateSolverBuffer<double>(alloc, ws_ref.WorkspaceElements());

    auto vals_exp =
        AllocateSolverBuffer<double>(alloc, WS::ValueElements(leaves));
    WS ws_exp(alloc, leaves, vals_exp.Span(), 4UZ << 20,
              WickExecutionPolicy{.einsum = {4, EinsumThreading::kAuto},
                                  .operand_cache_bytes = 1UZ << 20});
    EXPECT_TRUE(ws_exp.IsLeafExpanded(0));
    EXPECT_EQ(ws_exp.OperandCacheBytes(),
              n * n * n * n * n * n * n * n * sizeof(double));
    auto scr_exp =
        AllocateSolverBuffer<double>(alloc, ws_exp.WorkspaceElements());

    WickExecutionProfile p1{};
    ws_ref.Execute(scr_ref.Span());
    ws_exp.Execute(scr_exp.Span(), &p1);
    EXPECT_EQ(p1.operand_cache_misses, 1ULL);
    EXPECT_EQ(p1.operand_cache_hits, 0ULL);
    for (std::size_t r = 0; r < 2; ++r) {
      const auto a = ws_ref.Output(r), b = ws_exp.Output(r);
      for (std::size_t idx = 0; idx < n * n * n * n; ++idx) {
        EXPECT_NEAR(a.Read(a.LinearOffset(idx)), b.Read(b.LinearOffset(idx)),
                    1e-12);
      }
    }

    // Mutate jp_buf IN-PLACE at the same memory address WITHOUT RebindLeaves:
    // default mode (no explicit epochs) MUST recompute and match the new data!
    for (std::size_t i = 0; i < h4; ++i) {
      jp_buf.Span()[i] = -0.07 * as<double>((i * 13 + 5) % 19) + 0.3;
    }
    WickExecutionProfile p2{};
    ws_ref.Execute(scr_ref.Span());
    ws_exp.Execute(scr_exp.Span(), &p2);
    EXPECT_EQ(p2.operand_cache_misses, 1ULL);
    for (std::size_t r = 0; r < 2; ++r) {
      const auto a = ws_ref.Output(r), b = ws_exp.Output(r);
      for (std::size_t idx = 0; idx < n * n * n * n; ++idx) {
        EXPECT_NEAR(a.Read(a.LinearOffset(idx)), b.Read(b.LinearOffset(idx)),
                    1e-12);
      }
    }

    // Explicit epoch mode: first bind with {10, 1} -> miss; rebind with same
    // {10, 1} -> cache hit; mutate in-place & bump epoch to {11, 1} -> miss!
    const std::array<std::uint64_t, 2> ep1{10ULL, 1ULL};
    ws_exp.RebindLeaves(leaves, ep1);
    WickExecutionProfile p3{};
    ws_exp.Execute(scr_exp.Span(), &p3);
    EXPECT_EQ(p3.operand_cache_misses, 1ULL);
    EXPECT_EQ(p3.operand_cache_hits, 0ULL);

    ws_exp.RebindLeaves(leaves, ep1);
    WickExecutionProfile p4{};
    ws_exp.Execute(scr_exp.Span(), &p4);
    EXPECT_EQ(p4.operand_cache_misses, 0ULL);
    EXPECT_EQ(p4.operand_cache_hits, 1ULL);

    for (std::size_t i = 0; i < h4; ++i) {
      jp_buf.Span()[i] *= -1.5;
    }
    const std::array<std::uint64_t, 2> ep2{11ULL, 1ULL};
    ws_exp.RebindLeaves(leaves, ep2);
    WickExecutionProfile p5{};
    ws_ref.Execute(scr_ref.Span());
    ws_exp.Execute(scr_exp.Span(), &p5);
    EXPECT_EQ(p5.operand_cache_misses, 1ULL);
    for (std::size_t r = 0; r < 2; ++r) {
      const auto a = ws_ref.Output(r), b = ws_exp.Output(r);
      for (std::size_t idx = 0; idx < n * n * n * n; ++idx) {
        EXPECT_NEAR(a.Read(a.LinearOffset(idx)), b.Read(b.LinearOffset(idx)),
                    1e-12);
      }
    }
  }

  // 2. WickComputeOuterWorkers budget admission & concurrent private
  //    workspaces via WickParallelForTasks.
  {
    const auto tight = WickComputeOuterWorkers(
        12, 8, 0, 2UZ << 30, 5UZ << 30);  // only 2 fit < 4 -> 1x8
    EXPECT_EQ(tight.outer_workers, 1);
    EXPECT_EQ(tight.inner_threads, 8);

    const auto wide = WickComputeOuterWorkers(12, 4, 0, 1UZ << 20, 16UZ << 20);
    EXPECT_LE(wide.outer_workers * wide.inner_threads, 4);
    EXPECT_GE(wide.outer_workers, 1);

    constexpr std::size_t n = 4;
    constexpr std::size_t n_tasks = 12;
    const IndexSpace dom{.identity = 22, .extent = n};
    const std::array doms2{dom, dom};
    const std::array<std::size_t, 2> sh2{n, n};
    const std::array<std::ptrdiff_t, 2> st2{as<std::ptrdiff_t>(n), 1};
    auto b_buf = AllocateSolverBuffer<double>(alloc, n * n);
    for (std::size_t i = 0; i < n * n; ++i) {
      b_buf.Span()[i] = 0.1 * as<double>(i + 1);
    }
    auto a_all = AllocateSolverBuffer<double>(alloc, n_tasks * n * n);
    for (std::size_t t = 0; t < n_tasks; ++t) {
      for (std::size_t i = 0; i < n * n; ++i) {
        a_all.Span()[t * n * n + i] =
            0.05 * as<double>((t + 1) * (i + 3) % 19) - 0.3;
      }
    }
    auto out_all = AllocateSolverBuffer<double>(alloc, n_tasks * n * n);

    using WS = WickContractionWorkspace<double, TestMatMulWickData>;
    WickParallelForTasks(
        n_tasks, wide,
        [&](int, int, EinsumExecutionPolicy inner_pol, auto&& next_task) {
          std::optional<WS> ws;
          Buffer<double> vals, scr;
          while (const auto tidx = next_task()) {
            const auto t = *tidx;
            const std::array<WS::Binding, 2> leaves{
                WS::Binding::Dense(
                    NDArray<const double>(
                        a_all.Span().subspan(t * n * n, n * n), sh2, st2),
                    doms2),
                WS::Binding::Dense(
                    NDArray<const double>(b_buf.Span(), sh2, st2), doms2)};
            if (!ws) {
              vals = AllocateSolverBuffer<double>(alloc,
                                                  WS::ValueElements(leaves));
              ws.emplace(alloc, leaves, vals.Span(), 4UZ << 20, inner_pol);
              scr =
                  AllocateSolverBuffer<double>(alloc, ws->WorkspaceElements());
            } else {
              ws->RebindLeaves(leaves);
            }
            ws->Execute(scr.Span());
            const auto out = ws->Output(0);
            for (std::size_t idx = 0; idx < n * n; ++idx) {
              out_all.Span()[t * n * n + idx] = out.Read(out.LinearOffset(idx));
            }
          }
        });

    for (std::size_t t = 0; t < n_tasks; ++t) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          double ref = 0.0;
          for (std::size_t k = 0; k < n; ++k) {
            ref +=
                a_all.Span()[t * n * n + i * n + k] * b_buf.Span()[k * n + j];
          }
          EXPECT_NEAR(out_all.Span()[t * n * n + i * n + j], ref, 1e-12);
        }
      }
    }
  }

  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

// C_{pq} = X_{pq} - X_{qp} (non-symmetric X -> antisymmetric full sum).
// These members follow the generated Wick recipe interface.
// NOLINTBEGIN(readability-identifier-naming)
struct TestWickExchanges {
  static constexpr std::size_t kLeaves = 1, kSlots = 3, kRank = 4, kAxes = 4;
  static constexpr std::array<std::pair<std::size_t, std::size_t>, kSlots>
      lifetimes{{{0, 17}, {0, 17}, {0, 17}}};
  static constexpr std::array<bool, kSlots> retained{true, true, true};
  static constexpr std::array<WickContractionSlot<4>, 3> slots{
      {{4, {{{0, 0}, {0, 1}, {0, 2}, {0, 3}}}},
       {},
       {4, {{{0, 0}, {0, 3}, {0, 1}, {0, 2}}}}}};
  static constexpr std::array<std::size_t, 1> outputs{2};
  static constexpr std::array<std::size_t, 0> zero_outputs{};
  static constexpr auto steps = [] {
    std::array<WickContractionStep<4>, 8> seq{};
    for (auto i = 0UZ; i < 8; ++i) {
      auto& s = seq[i];
      s = {{0, 1}, {4, 0},       {},           2,
           4,      {0, 1, 2, 3}, {0, 3, 1, 2}, i < 4 ? -.5 : -1.,
           0.,     i == 0};
      if (i % 2) {
        std::swap(s.free_labels[2], s.free_labels[3]);
        s.real = -s.real;
      }
      if (i / 2 % 2) {
        std::swap(s.free_labels[0], s.free_labels[1]);
        s.real = -s.real;
      }
    }
    return seq;
  }();
};

struct TestW3AntisymDiffData {
  static constexpr std::size_t kLeaves = 1, kSlots = 3, kRank = 2, kAxes = 2;
  static constexpr std::array<std::pair<std::size_t, std::size_t>, kSlots>
      lifetimes{{{0, 2}, {0, 2}, {0, 2}}};
  static constexpr std::array<bool, kSlots> retained{true, true, true};
  static constexpr std::array<WickContractionSlot<kRank>, kSlots> slots{{
      WickContractionSlot<kRank>{2, {{{0, 0}, {0, 1}}}},
      WickContractionSlot<kRank>{0, {{}}},
      WickContractionSlot<kRank>{2, {{{0, 0}, {0, 1}}}},
  }};
  static constexpr std::array<std::size_t, 1> outputs{2};
  static constexpr std::array<std::size_t, 0> zero_outputs{};
  static constexpr std::array<WickContractionStep<kAxes>, 2> steps{{
      WickContractionStep<kAxes>{
          {0, 1}, {2, 0}, {false, false}, 2, 2, {0, 1}, {0, 1}, 1.0, 0.0, true},
      WickContractionStep<kAxes>{{0, 1},
                                 {2, 0},
                                 {false, false},
                                 2,
                                 2,
                                 {0, 1},
                                 {1, 0},
                                 -1.0,
                                 0.0,
                                 false},
  }};
};
// NOLINTEND(readability-identifier-naming)

// Packed({4,4}) * TrustedDense({2,2}) -> single-writer intermediate (slot 3)
// -> bijective unary transpose -> canonical root output (slot 4).
// These members follow the generated Wick recipe interface.
// NOLINTBEGIN(readability-identifier-naming)
struct TestW3PackedIntermData {
  static constexpr std::size_t kLeaves = 2, kSlots = 5, kRank = 8, kAxes = 12;
  static constexpr std::array<std::pair<std::size_t, std::size_t>, kSlots>
      lifetimes{{{0, 2}, {0, 2}, {0, 2}, {0, 2}, {1, 2}}};
  static constexpr std::array<bool, kSlots> retained{true, true, true, false,
                                                     true};
  static constexpr std::array<WickContractionSlot<kRank>, kSlots> slots{{
      WickContractionSlot<kRank>{
          8,
          {{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 6}, {0, 7}}}},
      WickContractionSlot<kRank>{4, {{{1, 0}, {1, 1}, {1, 2}, {1, 3}}}},
      WickContractionSlot<kRank>{0, {{}}},
      WickContractionSlot<kRank>{4, {{{0, 0}, {0, 1}, {0, 4}, {0, 5}}}},
      WickContractionSlot<kRank>{4, {{{0, 0}, {0, 1}, {0, 4}, {0, 5}}}},
  }};
  static constexpr std::array<std::size_t, 1> outputs{4};
  static constexpr std::array<std::size_t, 0> zero_outputs{};
  static constexpr std::array<WickContractionStep<kAxes>, 2> steps{{
      WickContractionStep<kAxes>{{0, 1},
                                 {8, 4},
                                 {false, false},
                                 3,
                                 4,
                                 {0, 1, 2, 3, 4, 5, 6, 7, 2, 3, 6, 7},
                                 {1, 0, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0},
                                 1.0,
                                 0.0,
                                 true},
      WickContractionStep<kAxes>{{3, 2},
                                 {4, 0},
                                 {false, false},
                                 4,
                                 4,
                                 {0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0},
                                 {2, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
                                 -0.5,
                                 0.25,
                                 true},
  }};
};
// NOLINTEND(readability-identifier-naming)

TEST(Wick, OrderedDoubleExchange) {
  using C = std::complex<double>;
  using WS = WickContractionWorkspace<C, TestWickExchanges>;
  static_assert(kWickSlotUses<TestWickExchanges>.read ==
                std::array{true, false, false});
  static_assert(kWickSlotUses<TestW3PackedIntermData>.read[3]);
  static_assert(!kWickSlotUses<TestW3PackedIntermData>.derivative[3]);
  static_assert(kWickSlotUses<TestW3PackedIntermData>.end == 2);
  constexpr auto m = 9UZ, n = 23UZ;
  const auto alloc = SystemAllocator();
  auto x = AllocateSolverBuffer<C>(alloc, m * m * n * n);
  for (auto i = 0UZ; i < x.Size(); ++i) {
    x.Data()[i] = {std::sin(.37 * as<double>(i)),
                   std::cos(.013 * as<double>(i))};
  }
  const NDArray<const C, 4> input(x.Span(), {m, n, n, m});
  const std::array inputs{input.AsDynamic()};
  auto values = AllocateSolverBuffer<C>(alloc, WS::ValueElements(inputs));
  WS ws(alloc, inputs, values.Span(), 1UZ << 20, {2, EinsumThreading::kAuto});
  auto scratch = AllocateSolverBuffer<C>(alloc, ws.WorkspaceElements());
  ws.Execute(scratch.Span());
  const auto y = ws.Output(0);
  for (auto i = 0UZ; i < m; ++i) {
    for (auto j = 0UZ; j < m; ++j) {
      for (auto k = 0UZ; k < n; ++k) {
        for (auto l = 0UZ; l < n; ++l) {
          C sum{};
          for (const double scale : {.5, 1.}) {
            sum -= scale * input.At({i, k, l, j});
            sum += scale * input.At({i, l, k, j});
            sum += scale * input.At({j, k, l, i});
            sum -= scale * input.At({j, l, k, i});
          }
          ASSERT_EQ(y.At({i, j, k, l}), sum);
        }
      }
    }
  }
}

TEST(WickTest, W3CanonicalOutputsAndPackedIntermediates) {
  BudgetAllocator budget(SystemAllocator(), 64UZ << 20);
  const auto alloc = budget.GetAllocator();

  // 1. Non-symmetric term subtraction C_{pq} = X_{pq} - X_{qp} at canonical p<q
  {
    constexpr std::size_t n = 6;
    const IndexSpace dom{.identity = 31, .extent = n};
    const std::array doms2{dom, dom};
    const std::array<std::size_t, 2> sh2{n, n};
    const std::array<std::ptrdiff_t, 2> st2{as<std::ptrdiff_t>(n), 1};
    auto x_buf = AllocateSolverBuffer<double>(alloc, n * n);
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        // Deliberately non-symmetric X.
        x_buf.Span()[p * n + q] = 0.3 * as<double>(p) +
                                  1.1 * as<double>(q * q) -
                                  0.17 * as<double>(p * q);
      }
    }
    using WS = WickContractionWorkspace<double, TestW3AntisymDiffData>;
    const std::array<WS::Binding, 1> leaves{WS::Binding::Dense(
        NDArray<const double>(x_buf.Span(), sh2, st2), doms2)};
    const std::array<WS::CanonicalSpec, 1> cspecs{
        WS::CanonicalSpec::FromGroups({2})};
    const auto vals_n = WS::ValueElements(leaves, cspecs);
    EXPECT_LT(vals_n, WS::ValueElements(leaves));
    auto vals = AllocateSolverBuffer<double>(alloc, vals_n);
    WS ws(alloc, leaves, vals.Span(), 4UZ << 20,
          WickExecutionPolicy{.einsum = {4, EinsumThreading::kAuto}}, cspecs);
    EXPECT_TRUE(ws.IsCanonicalOutput(0));
    auto scr = AllocateSolverBuffer<double>(
        alloc, std::max<std::size_t>(1, ws.WorkspaceElements()));
    ws.Execute(scr.Span().first(ws.WorkspaceElements()));
    const auto out = ws.CanonicalOutput(0);
    ASSERT_EQ(out.size(), WickCombinationCount(n, 2));
    std::size_t idx = 0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q, ++idx) {
        const double ref = x_buf.Span()[p * n + q] - x_buf.Span()[q * n + p];
        EXPECT_NEAR(out[idx], ref, 1e-12);
      }
    }
  }

  // 2. Binary contraction into canonical {2} output splitting across A and B.
  {
    constexpr std::size_t n = 5;
    const IndexSpace dom{.identity = 32, .extent = n};
    const std::array doms2{dom, dom};
    const std::array<std::size_t, 2> sh2{n, n};
    const std::array<std::ptrdiff_t, 2> st2{as<std::ptrdiff_t>(n), 1};
    auto a_buf = AllocateSolverBuffer<double>(alloc, n * n);
    auto b_buf = AllocateSolverBuffer<double>(alloc, n * n);
    for (std::size_t i = 0; i < n * n; ++i) {
      a_buf.Span()[i] = 0.2 * as<double>((i * 7 + 1) % 13) - 0.5;
      b_buf.Span()[i] = -0.15 * as<double>((i * 5 + 3) % 11) + 0.4;
    }
    using WS = WickContractionWorkspace<double, TestMatMulWickData>;
    const std::array<WS::Binding, 2> leaves{
        WS::Binding::Dense(NDArray<const double>(a_buf.Span(), sh2, st2),
                           doms2),
        WS::Binding::Dense(NDArray<const double>(b_buf.Span(), sh2, st2),
                           doms2)};
    const std::array<WS::CanonicalSpec, 1> cspecs{
        WS::CanonicalSpec::FromGroups({2})};
    auto vals =
        AllocateSolverBuffer<double>(alloc, WS::ValueElements(leaves, cspecs));
    WS ws(alloc, leaves, vals.Span(), 4UZ << 20,
          WickExecutionPolicy{.einsum = {4, EinsumThreading::kAuto}}, cspecs);
    auto scr = AllocateSolverBuffer<double>(
        alloc, std::max<std::size_t>(1, ws.WorkspaceElements()));
    ws.Execute(scr.Span().first(ws.WorkspaceElements()));
    const auto out = ws.CanonicalOutput(0);
    ASSERT_EQ(out.size(), WickCombinationCount(n, 2));
    std::size_t idx = 0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q, ++idx) {
        double ref = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
          ref += a_buf.Span()[p * n + k] * b_buf.Span()[k * n + q];
        }
        EXPECT_NEAR(out[idx], ref, 1e-12);
      }
    }
  }

  // 3. Single-writer packed intermediate (with reversed axis order {1,0,4,5}!)
  //    + canonical unary transpose -> canonical root {2,2}, compared to dense.
  {
    using C = std::complex<double>;
    constexpr std::size_t n = 6;
    const auto c4 = WickCombinationCount(n, 4);
    const auto c2 = WickCombinationCount(n, 2);
    const IndexSpace dom{.identity = 33, .extent = n};
    const std::array doms8{dom, dom, dom, dom, dom, dom, dom, dom};
    const std::array doms4{dom, dom, dom, dom};
    const std::array<std::size_t, 2> psh{c4, c4};
    const std::array<std::ptrdiff_t, 2> pst{as<std::ptrdiff_t>(c4), 1};
    const std::array<std::size_t, 4> dsh4{n, n, n, n};
    const std::array<std::ptrdiff_t, 4> dst4{as<std::ptrdiff_t>(n * n * n),
                                             as<std::ptrdiff_t>(n * n),
                                             as<std::ptrdiff_t>(n), 1};
    auto a_buf = AllocateSolverBuffer<C>(alloc, c4 * c4);
    auto b_buf = AllocateSolverBuffer<C>(alloc, n * n * n * n);
    for (std::size_t i = 0; i < c4 * c4; ++i) {
      a_buf.Span()[i] = {0.06 * as<double>((i * 11 + 3) % 19) - 0.4,
                         -0.05 * as<double>((i * 7 + 1) % 13) + 0.25};
    }
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            C val{};
            if (p != q && r != s) {
              const auto p0 = std::min(p, q), p1 = std::max(p, q);
              const auto r0 = std::min(r, s), r1 = std::max(r, s);
              const double sg = ((p < q) == (r < s)) ? 1.0 : -1.0;
              val = {sg * (0.11 * as<double>(p0 + 2 * p1 + r0 + 3 * r1)),
                     sg * (-0.07 *
                           (as<double>(p1) + as<double>(r0) - as<double>(r1)))};
            }
            b_buf.Span()[((p * n + q) * n + r) * n + s] = val;
          }
        }
      }
    }

    using WS = WickContractionWorkspace<C, TestW3PackedIntermData>;
    const std::array<std::size_t, 2> g44{4, 4}, g22{2, 2};
    const std::array<WS::Binding, 2> leaves{
        WS::Binding::Packed(NDArray<const C>(a_buf.Span(), psh, pst), doms8,
                            g44),
        WS::Binding::TrustedDense(NDArray<const C>(b_buf.Span(), dsh4, dst4),
                                  doms4, g22)};
    const std::array<WS::CanonicalSpec, 1> cspecs{
        WS::CanonicalSpec::FromGroups({2, 2})};

    // Dense reference workspace.
    const auto dense_ve = WS::ValueElements(leaves, {}, 0);
    auto vals_ref = AllocateSolverBuffer<C>(alloc, dense_ve);
    WS ws_ref(alloc, leaves, vals_ref.Span(), 4UZ << 20,
              WickExecutionPolicy{.einsum = {4, EinsumThreading::kAuto},
                                  .min_pack_intermediate_elems = 0});
    auto scr_ref = AllocateSolverBuffer<C>(alloc, ws_ref.WorkspaceElements());
    ws_ref.Execute(scr_ref.Span());
    const auto ref_out = ws_ref.Output(0);

    // Canonical + packed intermediate workspace (min_pack_intermediate_elems =
    // 1).
    const auto canon_ve = WS::ValueElements(leaves, cspecs, 1);
    EXPECT_LT(canon_ve, dense_ve / 3);  // both slot 3 & slot 4 shrink ~5.7x!
    auto vals_c = AllocateSolverBuffer<C>(alloc, canon_ve);
    WS ws_c(alloc, leaves, vals_c.Span(), 4UZ << 20,
            WickExecutionPolicy{.einsum = {4, EinsumThreading::kAuto},
                                .min_pack_intermediate_elems = 1},
            cspecs);
    auto scr_c = AllocateSolverBuffer<C>(alloc, ws_c.WorkspaceElements());
    constexpr auto fixed = [](std::size_t) { return false; };
    constexpr auto bytes = c2 * c2 * sizeof(C);
    auto small = ws_c.PrepareRepeat<fixed>(alloc, bytes - 1);
    EXPECT_FALSE(small);
    ws_c.Execute(scr_c.Span(), small);
    auto batch = ws_c.PrepareRepeat<fixed>(alloc, bytes);
    ASSERT_TRUE(batch);
    EXPECT_THROW(ws_ref.Execute(scr_ref.Span(), batch), ArrayError);
    const auto allocations = budget.Stats().allocations;
    ws_c.Execute(scr_c.Span(), batch);
    std::ranges::fill(vals_c.Span(), C{});
    ws_c.Execute(scr_c.Span(), batch);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    const auto c_out = ws_c.CanonicalOutput(0);
    ASSERT_EQ(c_out.size(), c2 * c2);

    std::size_t idx = 0;
    for (std::size_t i0 = 0; i0 < n; ++i0) {
      for (std::size_t i1 = i0 + 1; i1 < n; ++i1) {
        for (std::size_t i2 = 0; i2 < n; ++i2) {
          for (std::size_t i3 = i2 + 1; i3 < n; ++i3, ++idx) {
            const auto flat = ((i0 * n + i1) * n + i2) * n + i3;
            const auto rv = ref_out.Read(ref_out.LinearOffset(flat));
            EXPECT_NEAR(std::abs(c_out[idx] - rv), 0.0, 1e-11);
          }
        }
      }
    }
    std::ranges::fill(b_buf.Span(), C{});
    batch.Reset();
    ws_c.Execute(scr_c.Span(), batch);
    EXPECT_TRUE(std::ranges::all_of(ws_c.CanonicalOutput(0),
                                    [](C value) { return value == C{}; }));
  }

  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

// These members follow the generated Wick recipe interface.
// NOLINTBEGIN(readability-identifier-naming)
struct TestW4MatmulData {
  static constexpr std::size_t kLeaves = 2, kSlots = 4, kRank = 2, kAxes = 4;
  static constexpr std::array<std::pair<std::size_t, std::size_t>, kSlots>
      lifetimes{{{0, 1}, {0, 1}, {0, 1}, {0, 1}}};
  static constexpr std::array<bool, kSlots> retained{true, true, true, true};
  static constexpr std::array<WickContractionSlot<kRank>, kSlots> slots{{
      WickContractionSlot<kRank>{2, {{{0, 0}, {0, 1}}}},
      WickContractionSlot<kRank>{2, {{{1, 0}, {1, 1}}}},
      WickContractionSlot<kRank>{0, {{}}},
      WickContractionSlot<kRank>{2, {{{0, 0}, {1, 1}}}},
  }};
  static constexpr std::array<std::size_t, 1> outputs{3};
  static constexpr std::array<std::size_t, 0> zero_outputs{};
  static constexpr std::array<WickContractionStep<kAxes>, 1> steps{{
      WickContractionStep<kAxes>{{0, 1},
                                 {2, 2},
                                 {false, false},
                                 3,
                                 2,
                                 {0, 2, 2, 1},
                                 {0, 1},
                                 1.0,
                                 0.0,
                                 true},
  }};
};
// NOLINTEND(readability-identifier-naming)

TEST(WickTest, W4aSymmetryBlockLowering) {
  WickAbelianGroup invalid_group{
      .irrep_count = 3,
      .mult = {{{0, 1, 2}, {1, 2, 255}, {2, 255, 1}}},
      .dual = {0, 2, 1}};
  EXPECT_THROW(invalid_group.Validate(), ArrayError);

  BudgetAllocator budget(SystemAllocator(), 64UZ << 20);
  const auto alloc = budget.GetAllocator();

  // Construct exact C2h* Abelian double-group table (Z4 x Z2, 8 irreps):
  //   0..3: bosonic (g/u x even/odd): 0=Ag, 1=Bg, 2=Au, 3=Bu
  //   4..7: fermionic (g/u x +1/2/-1/2): 4=E1/2g+, 5=E1/2g-, 6=E1/2u+, 7=E1/2u-
  // Encoding (z4 in {0,1,2,3}, parity p in {0,1}):
  //   0:(0,0), 1:(2,0), 2:(0,1), 3:(2,1), 4:(1,0), 5:(3,0), 6:(1,1), 7:(3,1).
  WickAbelianGroup c2h_star{};
  c2h_star.irrep_count = 8;
  constexpr std::array<std::pair<int, int>, 8> kEnc{
      {{0, 0}, {2, 0}, {0, 1}, {2, 1}, {1, 0}, {3, 0}, {1, 1}, {3, 1}}};
  auto find_code = [&](int z4, int p) -> std::uint8_t {
    for (std::uint8_t i = 0; i < 8; ++i) {
      if (kEnc[i].first == z4 && kEnc[i].second == p) {
        return i;
      }
    }
    return 0;
  };
  for (std::uint8_t a = 0; a < 8; ++a) {
    c2h_star.dual[a] = find_code((4 - kEnc[a].first) % 4, kEnc[a].second);
    for (std::uint8_t b = 0; b < 8; ++b) {
      c2h_star.mult[a][b] = find_code((kEnc[a].first + kEnc[b].first) % 4,
                                      (kEnc[a].second ^ kEnc[b].second));
    }
  }
  c2h_star.Validate();
  EXPECT_FALSE(c2h_star.IsSelfDual());
  EXPECT_EQ(c2h_star.Dual(4), 5);
  EXPECT_EQ(c2h_star.Dual(6), 7);

  // 1. Non-self-dual C2h* packed RDM4 * TrustedDense v -> packed intermediate
  // ->
  //    canonical unary transpose -> canonical root {2, 2}, with zero-sized
  //    bosonic buckets (only fermionic irreps {4,5,6,7} populated) and dynamic
  //    cross-irrep RebindLeaves without re-planning.
  {
    using C = std::complex<double>;
    constexpr std::size_t n = 8;
    const std::array<std::uint8_t, n> orb_ir{4, 5, 4, 5, 6, 7, 6, 7};
    const auto c4 = WickCombinationCount(n, 4);
    const IndexSpace dom{.identity = 41, .extent = n};
    const std::array doms8{dom, dom, dom, dom, dom, dom, dom, dom};
    const std::array doms4{dom, dom, dom, dom};
    const std::array<std::size_t, 2> psh{c4, c4};
    const std::array<std::ptrdiff_t, 2> pst{as<std::ptrdiff_t>(c4), 1};
    const std::array<std::size_t, 4> dsh4{n, n, n, n};
    const std::array<std::ptrdiff_t, 4> dst4{as<std::ptrdiff_t>(n * n * n),
                                             as<std::ptrdiff_t>(n * n),
                                             as<std::ptrdiff_t>(n), 1};

    // Build totally-symmetric (sector=0) antisymmetrized spinor v[p,q,r,s]:
    // dual={true, true, false, false}.
    auto b_buf = AllocateSolverBuffer<C>(alloc, n * n * n * n);
    std::ranges::fill(b_buf.Span(), C{});
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            if (p == q || r == s) {
              continue;
            }
            const auto ch =
                c2h_star.Multiply(c2h_star.Multiply(c2h_star.Dual(orb_ir[p]),
                                                    c2h_star.Dual(orb_ir[q])),
                                  c2h_star.Multiply(orb_ir[r], orb_ir[s]));
            if (ch != 0) {
              continue;
            }
            const auto p0 = std::min(p, q), p1 = std::max(p, q);
            const auto r0 = std::min(r, s), r1 = std::max(r, s);
            const double sg = ((p < q) == (r < s)) ? 1.0 : -1.0;
            b_buf.Span()[((p * n + q) * n + r) * n + s] = {
                sg * (0.09 * as<double>(p0 + 3 * p1 + r0 + 2 * r1 + 1)),
                sg * (-0.05 * (as<double>(p1) - as<double>(r0) + 0.5))};
          }
        }
      }
    }

    // Helper to build a symmetry-respecting packed 4-RDM for a given sector.
    std::vector<std::array<std::size_t, 4>> comb4;
    for (std::size_t d = 3; d < n; ++d) {
      for (std::size_t c = 2; c < d; ++c) {
        for (std::size_t b = 1; b < c; ++b) {
          for (std::size_t a = 0; a < b; ++a) {
            comb4.push_back({a, b, c, d});
          }
        }
      }
    }
    ASSERT_EQ(comb4.size(), c4);

    auto make_rdm4 = [&](std::uint8_t sec) {
      auto buf = AllocateSolverBuffer<C>(alloc, c4 * c4);
      std::ranges::fill(buf.Span(), C{});
      for (std::size_t p = 0; p < c4; ++p) {
        std::uint8_t cp = 0;
        for (auto x : comb4[p]) {
          cp = c2h_star.Multiply(cp, orb_ir[x]);
        }
        for (std::size_t q = 0; q < c4; ++q) {
          std::uint8_t cq = 0;
          for (auto x : comb4[q]) {
            cq = c2h_star.Multiply(cq, c2h_star.Dual(orb_ir[x]));
          }
          if (c2h_star.Multiply(cp, cq) == sec) {
            const auto h = p * 37 + q * 13 + as<std::size_t>(sec) * 7 + 1;
            buf.Span()[p * c4 + q] = {0.04 * as<double>(h % 23) - 0.3,
                                      -0.03 * as<double>((h * 5) % 19) + 0.2};
          }
        }
      }
      return buf;
    };

    using WS = WickContractionWorkspace<C, TestW3PackedIntermData>;
    const std::array<std::size_t, 2> g44{4, 4}, g22{2, 2};
    const std::array<WS::CanonicalSpec, 1> cspecs{
        WS::CanonicalSpec::FromGroups({2, 2})};

    WickTensorSymmetry<TestW3PackedIntermData::kRank> sym_a{};
    sym_a.group = c2h_star;
    sym_a.arity = 8;
    sym_a.active = true;
    for (std::size_t k = 0; k < 4; ++k) {
      sym_a.axis_irreps[k] = orb_ir;
      sym_a.axis_dual[k] = false;
      sym_a.axis_irreps[4 + k] = orb_ir;
      sym_a.axis_dual[4 + k] = true;
    }
    WickTensorSymmetry<TestW3PackedIntermData::kRank> sym_b{};
    sym_b.group = c2h_star;
    sym_b.arity = 4;
    sym_b.sector = 0;
    sym_b.active = true;
    for (std::size_t k = 0; k < 4; ++k) {
      sym_b.axis_irreps[k] = orb_ir;
      sym_b.axis_dual[k] = (k < 2);
    }

    auto rdm_sec0 = make_rdm4(0);
    sym_a.sector = 0;
    const std::array<WS::Binding, 2> sym_leaves0{
        WS::Binding::Packed(NDArray<const C>(rdm_sec0.Span(), psh, pst), doms8,
                            g44)
            .WithSymmetry(sym_a),
        WS::Binding::TrustedDense(NDArray<const C>(b_buf.Span(), dsh4, dst4),
                                  doms4, g22)
            .WithSymmetry(sym_b)};

    const auto ve = WS::ValueElements(sym_leaves0, cspecs, 1);
    auto vals_sym = AllocateSolverBuffer<C>(alloc, ve);
    WS ws_sym(alloc, sym_leaves0, vals_sym.Span(), 4UZ << 20,
              WickExecutionPolicy{.einsum = {4, EinsumThreading::kAuto},
                                  .min_pack_intermediate_elems = 1},
              cspecs);
    auto scr_sym = AllocateSolverBuffer<C>(alloc, ws_sym.WorkspaceElements());

    // Test sectors 0, 1, 2, 3 via RebindLeaves WITHOUT re-planning!
    for (const std::uint8_t sec :
         {std::uint8_t{0}, std::uint8_t{1}, std::uint8_t{2}, std::uint8_t{3}}) {
      auto rdm_s = make_rdm4(sec);
      sym_a.sector = sec;
      const std::array<WS::Binding, 2> sym_leaves{
          WS::Binding::Packed(NDArray<const C>(rdm_s.Span(), psh, pst), doms8,
                              g44)
              .WithSymmetry(sym_a),
          WS::Binding::TrustedDense(NDArray<const C>(b_buf.Span(), dsh4, dst4),
                                    doms4, g22)
              .WithSymmetry(sym_b)};
      ws_sym.RebindLeaves(sym_leaves);
      std::array<WickStepProfile, TestW3PackedIntermData::steps.size()> steps{};
      WickExecutionProfile prof{.per_step = steps};
      ws_sym.Execute(scr_sym.Span(), &prof);
      EXPECT_GT(prof.executed_sym_blocks, 0ULL);
      EXPECT_GT(prof.skipped_sym_blocks, 0ULL);
      EXPECT_LT(prof.actual_gemm_muls * 4ULL, prof.nominal_gemm_muls);
      const auto sym_out = ws_sym.CanonicalOutput(0);

      // Compare against unblocked dense oracle.
      const std::array<WS::Binding, 2> ref_leaves{
          WS::Binding::Packed(NDArray<const C>(rdm_s.Span(), psh, pst), doms8,
                              g44),
          WS::Binding::TrustedDense(NDArray<const C>(b_buf.Span(), dsh4, dst4),
                                    doms4, g22)};
      const auto ref_ve = WS::ValueElements(ref_leaves, {}, 0);
      auto vals_ref = AllocateSolverBuffer<C>(alloc, ref_ve);
      WS ws_ref(alloc, ref_leaves, vals_ref.Span(), 4UZ << 20,
                WickExecutionPolicy{.einsum = {4, EinsumThreading::kAuto},
                                    .min_pack_intermediate_elems = 0});
      auto scr_ref = AllocateSolverBuffer<C>(alloc, ws_ref.WorkspaceElements());
      ws_ref.Execute(scr_ref.Span());
      const auto ref_out = ws_ref.Output(0);

      std::size_t idx = 0;
      for (std::size_t i0 = 0; i0 < n; ++i0) {
        for (std::size_t i1 = i0 + 1; i1 < n; ++i1) {
          for (std::size_t i2 = 0; i2 < n; ++i2) {
            for (std::size_t i3 = i2 + 1; i3 < n; ++i3, ++idx) {
              const auto flat = ((i0 * n + i1) * n + i2) * n + i3;
              const auto rv = ref_out.Read(ref_out.LinearOffset(flat));
              EXPECT_NEAR(std::abs(sym_out[idx] - rv), 0.0, 1e-11);
            }
          }
        }
      }
    }
  }

  // 2. Dense real D2h (self-dual XOR 8-irrep) contraction + trivial
  // fallback.
  {
    WickAbelianGroup d2h{};
    d2h.irrep_count = 8;
    for (std::uint8_t a = 0; a < 8; ++a) {
      d2h.dual[a] = a;
      for (std::uint8_t b = 0; b < 8; ++b) {
        d2h.mult[a][b] = as<std::uint8_t>(a ^ b);
      }
    }
    d2h.Validate();
    EXPECT_TRUE(d2h.IsSelfDual());

    constexpr std::size_t n = 8;
    const std::array<std::uint8_t, n> ir{0, 1, 2, 3, 4, 5, 6, 7};
    const IndexSpace dom{.identity = 52, .extent = n};
    const std::array doms2{dom, dom};
    const std::array<std::size_t, 2> sh{n, n};
    const std::array<std::ptrdiff_t, 2> st{as<std::ptrdiff_t>(n), 1};

    auto make_mat = [&](std::uint8_t sec, int seed) {
      auto buf = AllocateSolverBuffer<double>(alloc, n * n);
      std::ranges::fill(buf.Span(), 0.0);
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          if ((ir[p] ^ ir[q]) == sec) {
            buf.Span()[p * n + q] =
                0.25 * as<double>(p + 1) - 0.13 * as<double>(q + seed);
          }
        }
      }
      return buf;
    };

    using WS = WickContractionWorkspace<double, TestW4MatmulData>;
    WickTensorSymmetry<TestW4MatmulData::kRank> sym_a{}, sym_b{};
    sym_a.group = d2h;
    sym_a.arity = 2;
    sym_a.sector = 0;
    sym_a.active = true;
    sym_a.axis_irreps[0] = ir;
    sym_a.axis_irreps[1] = ir;
    sym_b = sym_a;

    auto a0 = make_mat(0, 1);
    auto b0 = make_mat(0, 3);
    const std::array<WS::Binding, 2> l0{
        WS::Binding::Dense(NDArray<const double>(a0.Span(), sh, st), doms2)
            .WithSymmetry(sym_a),
        WS::Binding::Dense(NDArray<const double>(b0.Span(), sh, st), doms2)
            .WithSymmetry(sym_b)};
    const std::array<WS::CanonicalSpec, 1> cspec{
        WS::CanonicalSpec::FromGroups({2})};
    auto vals =
        AllocateSolverBuffer<double>(alloc, WS::ValueElements(l0, cspec));
    WS ws(alloc, l0, vals.Span(), 1UZ << 20,
          WickExecutionPolicy{.einsum = {2, EinsumThreading::kAuto}}, cspec);
    auto scr = AllocateSolverBuffer<double>(alloc, ws.WorkspaceElements());

    for (const std::uint8_t sec : {std::uint8_t{0}, std::uint8_t{3}}) {
      auto asrc = make_mat(sec, 2);
      sym_a.sector = sec;
      const std::array<WS::Binding, 2> ls{
          WS::Binding::Dense(NDArray<const double>(asrc.Span(), sh, st), doms2)
              .WithSymmetry(sym_a),
          WS::Binding::Dense(NDArray<const double>(b0.Span(), sh, st), doms2)
              .WithSymmetry(sym_b)};
      ws.RebindLeaves(ls);
      WickExecutionProfile prof{};
      ws.Execute(scr.Span(), &prof);
      EXPECT_GT(prof.executed_sym_blocks, 0ULL);
      EXPECT_GT(prof.skipped_sym_blocks, 0ULL);
      const auto out = ws.CanonicalOutput(0);
      std::size_t idx = 0;
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = p + 1; q < n; ++q, ++idx) {
          double ref = 0.0;
          for (std::size_t k = 0; k < n; ++k) {
            ref += asrc.Span()[p * n + k] * b0.Span()[k * n + q];
          }
          EXPECT_NEAR(out[idx], ref, 1e-12);
        }
      }
    }

    // Trivial group fallback must execute cleanly with 0 skipped blocks.
    WickTensorSymmetry<TestW4MatmulData::kRank> triv{};
    triv.group = WickAbelianGroup::Trivial();
    triv.arity = 2;
    triv.active = true;
    const std::array<WS::Binding, 2> lt{
        WS::Binding::Dense(NDArray<const double>(a0.Span(), sh, st), doms2)
            .WithSymmetry(triv),
        WS::Binding::Dense(NDArray<const double>(b0.Span(), sh, st), doms2)
            .WithSymmetry(triv)};
    EXPECT_FALSE(lt[0].HasSymmetry());
    auto vals_t =
        AllocateSolverBuffer<double>(alloc, WS::ValueElements(lt, cspec));
    WS ws_t(alloc, lt, vals_t.Span(), 1UZ << 20,
            WickExecutionPolicy{.einsum = {2, EinsumThreading::kAuto}}, cspec);
    auto scr_t = AllocateSolverBuffer<double>(alloc, ws_t.WorkspaceElements());
    WickExecutionProfile prof_t{};
    ws_t.Execute(scr_t.Span(), &prof_t);
    EXPECT_EQ(prof_t.skipped_sym_blocks, 0ULL);
  }

  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

TEST(WickTest, W4bGenericSemilinearTransform) {
  BudgetAllocator budget(SystemAllocator(), 32UZ << 20);
  const auto alloc = budget.GetAllocator();
  PmrResource pmr(alloc);
  using C = std::complex<double>;

  constexpr std::size_t n = 6;
  const IndexSpace sp_a{.identity = 71, .extent = n};
  const IndexSpace sp_b{.identity = 72, .extent = n};
  const std::array<std::size_t, n> perm1{3, 0, 5, 1, 4, 2};
  const std::array<std::size_t, n> perm2{1, 0, 3, 2, 5, 4};
  std::array<C, n> ph1{}, ph2{}, ph1_conj{};
  for (std::size_t i = 0; i < n; ++i) {
    const double a1 = 0.41 * as<double>(i) + 0.17;
    const double a2 = -0.63 * as<double>(i) + 0.29;
    ph1[i] = {std::cos(a1), std::sin(a1)};
    ph1_conj[i] = std::conj(ph1[i]);
    ph2[i] = {std::cos(a2), std::sin(a2)};
  }
  const C omega1{std::cos(0.73), std::sin(0.73)};
  const C omega2{std::cos(-0.52), std::sin(-0.52)};

  // 1. Dense rank-2 transform: composition, inverse, IndexSpace mismatch.
  {
    auto src_buf = AllocateSolverBuffer<C>(alloc, n * n);
    for (std::size_t i = 0; i < n * n; ++i) {
      src_buf.Span()[i] = {0.11 * as<double>(i % 13) - 0.5,
                           -0.07 * as<double>((i * 5) % 11) + 0.3};
    }
    const std::array doms{sp_a, sp_b};
    const std::array<std::size_t, 2> sh{n, n};
    const std::array<std::ptrdiff_t, 2> st{as<std::ptrdiff_t>(n), 1};
    const auto src = WickContractionInput<C, 4>::Dense(
        NDArray<const C>(src_buf.Span(), sh, st), doms);

    WickSemilinearTransform<C, 4> t1{};
    t1.arity = 2;
    t1.domains = {sp_a, sp_b};
    t1.partner = {perm1, perm2};
    t1.phase = {ph1, ph2};
    t1.omega = omega1;
    t1.conjugate = true;

    WickSemilinearTransform<C, 4> t2{};
    t2.arity = 2;
    t2.domains = {sp_a, sp_b};
    t2.partner = {perm2, perm1};
    t2.phase = {ph2, ph1};
    t2.omega = omega2;
    t2.conjugate = true;

    // Apply t1 then t2 sequentially vs composed (t2 o t1).
    auto mid_buf = AllocateSolverBuffer<C>(alloc, n * n);
    auto seq_buf = AllocateSolverBuffer<C>(alloc, n * n);
    auto cmp_buf = AllocateSolverBuffer<C>(alloc, n * n);
    WickSemilinearApplyDenseInto(t1, src, NDArray<C>(mid_buf.Span(), sh, st));
    const auto mid = WickContractionInput<C, 4>::Dense(
        NDArray<const C>(mid_buf.Span(), sh, st), doms);
    WickSemilinearApplyDenseInto(t2, mid, NDArray<C>(seq_buf.Span(), sh, st));

    std::array<std::array<std::size_t, n>, 4> cp_arr{};
    std::array<std::array<C, n>, 4> cph_arr{};
    const auto composed =
        WickSemilinearComposeInto(t2, t1, {cp_arr[0], cp_arr[1], {}, {}},
                                  {cph_arr[0], cph_arr[1], {}, {}});
    EXPECT_FALSE(composed.conjugate);  // antilinear o antilinear == linear
    WickSemilinearApplyDenseInto(composed, src,
                                 NDArray<C>(cmp_buf.Span(), sh, st));
    for (std::size_t i = 0; i < n * n; ++i) {
      EXPECT_NEAR(std::abs(seq_buf.Span()[i] - cmp_buf.Span()[i]), 0.0, 1e-12);
    }

    // Inverse check: (t1^{-1} o t1)(src) == src.
    std::array<std::array<std::size_t, n>, 4> ip_arr{};
    std::array<std::array<C, n>, 4> iph_arr{};
    const auto inv1 = WickSemilinearInverseInto(
        t1, {ip_arr[0], ip_arr[1], {}, {}}, {iph_arr[0], iph_arr[1], {}, {}});
    auto back_buf = AllocateSolverBuffer<C>(alloc, n * n);
    WickSemilinearApplyDenseInto(inv1, mid,
                                 NDArray<C>(back_buf.Span(), sh, st));
    for (std::size_t i = 0; i < n * n; ++i) {
      EXPECT_NEAR(std::abs(back_buf.Span()[i] - src_buf.Span()[i]), 0.0, 1e-12);
    }

    // IndexSpace mismatch must throw ArrayError.
    auto bad_t1 = t1;
    bad_t1.domains[1] = sp_a;  // wrong identity!
    EXPECT_THROW(WickSemilinearApplyDenseInto(
                     bad_t1, src, NDArray<C>(back_buf.Span(), sh, st)),
                 ArrayError);
  }

  // 2. Packed antisymmetric [C(n, 2), C(n, 2)] and [C(n, 4), C(n, 4)] vs
  // dense.
  auto test_packed = [&]<std::size_t deg>() {
    const auto c = WickCombinationCount(n, deg);
    auto src_p = AllocateSolverBuffer<C>(alloc, c * c);
    auto dst_p = AllocateSolverBuffer<C>(alloc, c * c);
    for (std::size_t i = 0; i < c * c; ++i) {
      src_p.Span()[i] = {0.07 * as<double>((i * 13 + 2) % 29) - 0.8,
                         0.05 * as<double>((i * 7 + 5) % 23) - 0.5};
    }
    WickSemilinearTransform<C, 8> tr{};
    tr.arity = 2 * deg;
    tr.omega = omega1;
    tr.conjugate = true;
    for (std::size_t m = 0; m < deg; ++m) {
      tr.domains[m] = sp_a;
      tr.partner[m] = perm1;
      tr.phase[m] = ph1_conj;
      tr.domains[deg + m] = sp_a;
      tr.partner[deg + m] = perm1;
      tr.phase[deg + m] = ph1;
    }
    WickSemilinearApplyAntisymPackedInto<deg>(
        tr, NDArray<const C, 2>(src_p.Span(), {c, c}),
        NDArray<C, 2>(dst_p.Span(), {c, c}), &pmr, 2);

    std::array<IndexSpace, 8> doms{};
    for (std::size_t m = 0; m < 2 * deg; ++m) {
      doms[m] = sp_a;
    }
    const std::array<std::size_t, 2> grps{deg, deg}, sh{c, c};
    const std::array<std::ptrdiff_t, 2> st{as<std::ptrdiff_t>(c), 1};
    const auto src_in = WickContractionInput<C, 8>::Packed(
        NDArray<const C>(src_p.Span(), sh, st),
        std::span<const IndexSpace>(doms).first(2 * deg), grps);
    const auto dst_in = WickContractionInput<C, 8>::Packed(
        NDArray<const C>(dst_p.Span(), sh, st),
        std::span<const IndexSpace>(doms).first(2 * deg), grps);

    // Check random/exhaustive coordinates against tr.Eval(src_in,
    // coords).
    std::array<std::size_t, 2 * deg> coords{};
    for (std::size_t trial = 0; trial < 200; ++trial) {
      for (std::size_t a = 0; a < 2 * deg; ++a) {
        coords[a] = (trial * 7 + a * 3 + (trial / (a + 1))) % n;
      }
      const C got = dst_in.Read(coords);
      const C expected = tr.Eval(src_in, coords);
      EXPECT_NEAR(std::abs(got - expected), 0.0, 1e-12);
    }
  };
  test_packed.template operator()<2>();
  test_packed.template operator()<4>();

  EXPECT_EQ(budget.Stats().live_bytes, 0);
}

}  // namespace autoqc
