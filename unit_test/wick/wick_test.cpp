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

}  // namespace autoqc
