#include "scf/jk.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <new>
#include <span>
#include <type_traits>

#include <gtest/gtest.h>

#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/rkb.hpp"
#include "scf/x2ccorr.hpp"
#include "utils/einsum.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

namespace autoqc {

TEST(JK, TaskSequenceCountChecksBoundariesWithoutOverflow) {
  for (std::size_t end = 0; end < 10; ++end) {
    for (std::size_t begin = 0; begin <= end; ++begin) {
      for (std::size_t step = 1; step < 8; ++step) {
        std::size_t expected = 0;
        for (auto task = begin; task < end; task += step) {
          ++expected;
        }
        EXPECT_EQ((JKTaskRange{begin, end, step}.Count()), expected);
      }
    }
  }
  const auto maximum = std::numeric_limits<std::size_t>::max();
  EXPECT_EQ((JKTaskRange{maximum - 1, maximum, maximum}.Count()), 1U);
  EXPECT_EQ((JKTaskRange{0, maximum, 1}.Count()), maximum);
  EXPECT_EQ((JKTaskRange{0, maximum, maximum}.Count()), 1U);
  EXPECT_THROW((JKTaskRange{0, 0, 0}.Count()), ArrayError);
  EXPECT_THROW((JKTaskRange{2, 1, 1}.Count()), ArrayError);
  const auto selected = JKTaskRange{3, 29, 5}.Intersect({7, 24});
  EXPECT_EQ(selected.begin, 1U);
  EXPECT_EQ(selected.end, 17U);
  EXPECT_EQ(selected.Count(), 4U);
  EXPECT_EQ((JKTaskRange{3, 29, 5}.Intersect({9, 12}).Count()), 0U);
  EXPECT_THROW((JKTaskRange{0, 2, 0}.Intersect({0, 2})), ArrayError);
}

TEST(JK, LibcintP1VXP1MatchesPySCFGeneralContractions) {
  BudgetAllocator<true> budget(SystemAllocator(), 8UZ * 1024 * 1024);
  const auto allocator = budget.GetAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.5 1\nHe P\n.7 1\nEND", "SOC", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole mol(assignments, bases, centers, 0, LengthUnit::kBohr, allocator);
  constexpr std::array scripts{
      JKContraction("ijkl,kl->ij"), JKContraction("ijkl,jk->il"),
      JKContraction("ijkl,li->kj"), JKContraction("ijkl,lk->ij")};
  // PySCF 2.14 int2e_p1vxp1, independently checked with full-domain NumPy
  // einsum.
  constexpr std::array<double, 192> expected{0,
                                             0,
                                             0.19387486147835523,
                                             -0.13685284339648604,
                                             0,
                                             0,
                                             0.10177071839054747,
                                             -0.078641009665423062,
                                             -0.19387486147835523,
                                             -0.10177071839054747,
                                             0,
                                             0.48605466194188635,
                                             0.13685284339648604,
                                             0.078641009665423062,
                                             -0.48605466194188635,
                                             0,
                                             0,
                                             -0.19387486147835523,
                                             0,
                                             0.079830825314616841,
                                             0.19387486147835523,
                                             0,
                                             0.12490042711567188,
                                             -0.53231407939213515,
                                             0,
                                             -0.12490042711567188,
                                             0,
                                             0.078641009665423062,
                                             -0.079830825314616841,
                                             0.53231407939213515,
                                             -0.078641009665423062,
                                             0,
                                             0,
                                             0.13685284339648604,
                                             -0.079830825314616841,
                                             0,
                                             -0.13685284339648604,
                                             0,
                                             0.57857349684238368,
                                             -0.12490042711567188,
                                             0.079830825314616841,
                                             -0.57857349684238368,
                                             0,
                                             0.10177071839054747,
                                             0,
                                             0.12490042711567188,
                                             -0.10177071839054747,
                                             0,
                                             -0.034213210849121489,
                                             0,
                                             -0.14825724701285983,
                                             0.1026396325473645,
                                             0,
                                             -0.013877825235074664,
                                             -0.064763184430348397,
                                             0.046259417450248849,
                                             0.25936872224667368,
                                             0.26522066004809353,
                                             0.18503766980099551,
                                             0.15821346036787201,
                                             -0.17693117610545706,
                                             -0.18349568921932052,
                                             -0.096534237100873554,
                                             -0.14803013584079638,
                                             0.06842642169824302,
                                             0.14825724701285983,
                                             0,
                                             -0.057022018081869158,
                                             -0.25936872224667368,
                                             -0.17270182514759583,
                                             -0.26830462121144344,
                                             -0.13508375164274761,
                                             0,
                                             0.069389126175373281,
                                             0.027755650470149322,
                                             -0.032381592215174192,
                                             0.094493629964240405,
                                             0.011725305108750632,
                                             0.10485467955389743,
                                             0.09868675722719758,
                                             -0.034213210849121503,
                                             -0.1026396325473645,
                                             0.057022018081869158,
                                             0,
                                             0.17693117610545711,
                                             0.12335844653399686,
                                             0.050274819650624553,
                                             0.18966361154602032,
                                             -0.094493629964240447,
                                             0.011404403616373862,
                                             -0.086350912573797803,
                                             -0.10793864071724733,
                                             0,
                                             -0.055511300940298616,
                                             0.037007533960199075,
                                             -0.013877825235074658,
                                             -0.034213210849121489,
                                             0,
                                             0.054415297255269363,
                                             -0.032258170229171643,
                                             0,
                                             -0.013877825235074637,
                                             -0.10793864071724739,
                                             0.10485467955389743,
                                             0.045617614465495344,
                                             0.037007533960199089,
                                             -0.14803013584079641,
                                             0.096534237100873554,
                                             -0.03421321084912151,
                                             -0.032381592215174192,
                                             -0.15821346036787201,
                                             0.18503766980099545,
                                             0.068426421698242992,
                                             -0.054415297255269363,
                                             0,
                                             0.010101043203073923,
                                             -0.045617614465495344,
                                             0.098686757227197622,
                                             -0.05551130094029863,
                                             -0.011725305108750632,
                                             0,
                                             0.18966361154602038,
                                             0.027755650470149294,
                                             -0.18349568921932052,
                                             0.022808807232747672,
                                             0.13508375164274761,
                                             0.046259417450248849,
                                             -0.17270182514759577,
                                             -0.034213210849121489,
                                             0.032258170229171629,
                                             -0.010101043203073909,
                                             0,
                                             0.03421321084912151,
                                             -0.086350912573797803,
                                             -0.011404403616373862,
                                             0.069389126175373267,
                                             -0.022808807232747672,
                                             -0.050274819650624553,
                                             0.12335844653399686,
                                             -0.064763184430348383,
                                             0,
                                             -0.26830462121144333,
                                             0.26522066004809342,
                                             -0.013877825235074658,
                                             0,
                                             0,
                                             0.19387486147835517,
                                             -0.13685284339648601,
                                             0,
                                             0,
                                             0.10177071839054747,
                                             -0.078641009665423062,
                                             -0.19387486147835517,
                                             -0.10177071839054747,
                                             0,
                                             0.48605466194188635,
                                             0.13685284339648601,
                                             0.078641009665423062,
                                             -0.48605466194188635,
                                             0,
                                             0,
                                             -0.19387486147835517,
                                             0,
                                             0.079830825314616827,
                                             0.19387486147835517,
                                             0,
                                             0.12490042711567188,
                                             -0.53231407939213515,
                                             0,
                                             -0.12490042711567188,
                                             0,
                                             0.078641009665423062,
                                             -0.079830825314616827,
                                             0.53231407939213515,
                                             -0.078641009665423062,
                                             0,
                                             0,
                                             0.13685284339648601,
                                             -0.079830825314616827,
                                             0,
                                             -0.13685284339648601,
                                             0,
                                             0.57857349684238368,
                                             -0.12490042711567188,
                                             0.079830825314616827,
                                             -0.57857349684238368,
                                             0,
                                             0.10177071839054747,
                                             0,
                                             0.12490042711567188,
                                             -0.10177071839054747,
                                             0};

  std::array<double, 16> density{};
  for (std::size_t i = 0; i < density.size(); ++i) {
    density[i] = .07 * static_cast<double>(i + 1);
  }
  std::array<double, 192> result{};
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kP1VXP1,
                     AoRepresentation::kSpherical);
  request.components = 3;
  const auto available = budget.Stats().live_bytes;
  WithJK(mol, request, scripts, [&](const AOFrame& frame, auto& workspace) {
    const DensityView<double> d{frame, {density, {4, 4}}};
    const std::array inputs{d, d, d, d};
    const std::array outputs{
        NDArray<double, 3>(std::span(result).subspan(0, 48), {3, 4, 4}),
        NDArray<double, 3>(std::span(result).subspan(48, 48), {3, 4, 4}),
        NDArray<double, 3>(std::span(result).subspan(96, 48), {3, 4, 4}),
        NDArray<double, 3>(std::span(result).subspan(144, 48), {3, 4, 4})};
    const auto remaining = budget.Stats().live_bytes;
    const auto allocations = budget.Stats().allocations;
    GetJKInto(workspace, inputs, outputs);
    double max_error = 0, error_norm = 0, reference_norm = 0;
    for (std::size_t i = 0; i < result.size(); ++i) {
      const auto error = result[i] - expected[i];
      max_error = std::max(max_error, std::abs(error));
      error_norm += error * error;
      reference_norm += expected[i] * expected[i];
    }
    RecordProperty("max_absolute_error", max_error);
    RecordProperty("normalized_norm_error",
                   std::sqrt(error_norm / reference_norm));
    RecordProperty("prepared_bytes",
                   static_cast<int>(workspace.PreparedBytes()));

    for (std::size_t i = 0; i < result.size(); ++i) {
      EXPECT_NEAR(result[i], expected[i], 2e-13);
    }
    GetJKInto(workspace, inputs, outputs, GtoWrite::kAccumulate);
    for (std::size_t i = 0; i < result.size(); ++i) {
      EXPECT_NEAR(result[i], 2 * expected[i], 4e-13);
    }
    EXPECT_EQ(budget.Stats().live_bytes, remaining);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    const auto saved = result;
    auto invalid = outputs;
    invalid[1] = outputs[0];
    EXPECT_THROW(GetJKInto(workspace, inputs, invalid), ArrayError);
    EXPECT_EQ(result, saved);
    auto wrong = inputs;
    ++wrong[0].frame.dimension;
    EXPECT_THROW(GetJKInto(workspace, wrong, outputs), ArrayError);
    EXPECT_EQ(result, saved);
    density.fill(0);
    GetJKInto(workspace, inputs, outputs);
    for (auto value : result) {
      EXPECT_DOUBLE_EQ(value, 0);
    }
  });
  EXPECT_EQ(budget.Stats().live_bytes, available);
  bool entered = false;
  const auto never = [&](const auto&, auto&) { entered = true; };
  EXPECT_THROW(WithJK(mol, request, scripts, never, 1), ArrayError);
  request.backend = GtoBackend::kMd;
  EXPECT_ANY_THROW(WithJK(mol, request, scripts, never));
  request.backend = GtoBackend::kLibcint;
  request.components = 1;
  EXPECT_ANY_THROW(WithJK(mol, request, scripts, never));
  EXPECT_FALSE(entered);
  EXPECT_THROW(JKContraction("iikl,kl->ii"), ArrayError);
  EXPECT_THROW(JKContraction("ijkl,kk->ij"), ArrayError);
}

TEST(JK, GeneralCoulombComplexStridesMatchAnalyticPrimitiveIntegrals) {
  using C = std::complex<double>;
  BudgetAllocator<true> budget(SystemAllocator(), 8UZ * 1024 * 1024);
  const auto allocator = budget.GetAllocator();
  auto parsed =
      BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nHe S\n1.1 1\nEND",
                             "analytic JK", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole mol(assignments, bases, centers, 0, LengthUnit::kBohr, allocator);
  constexpr std::array scripts{
      JKContraction("ijkl,kl->ij"), JKContraction("ijkl,jk->il"),
      JKContraction("ijkl,li->kj"), JKContraction("ijkl,lk->ij")};
  const std::array<C, 4> storage{C{.3, .4}, C{.7, -.2}, C{-.1, .6}, C{.8, .5}};
  const auto density =
      NDArray<const C, 2>(storage, {2, 2}, {-2, 1}, 2).Conjugate();
  std::array<C, 16> expected{}, values{};
  constexpr std::array exponents{.5, 1.1};
  const auto pi = std::acos(-1.0);
  // Closed-form normalized, same-center primitive s integrals; no GTO/index
  // helper.
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      for (std::size_t k = 0; k < 2; ++k) {
        for (std::size_t l = 0; l < 2; ++l) {
          const auto a = exponents[i], b = exponents[j], c = exponents[k],
                     d = exponents[l];
          const auto normalization =
              std::pow(16 * a * b * c * d / std::pow(pi, 4), .75);
          const auto eri = normalization * 2 * std::pow(pi, 2.5) /
                           ((a + b) * (c + d) * std::sqrt(a + b + c + d));
          const auto read = [&](std::size_t row, std::size_t col) {
            return std::conj(storage[(1 - row) * 2 + col]);
          };
          expected[i * 2 + j] += eri * read(k, l);
          expected[4 + i * 2 + l] += eri * read(j, k);
          expected[8 + k * 2 + j] += eri * read(l, i);
          expected[12 + i * 2 + j] += eri * read(l, k);
        }
      }
    }
  }
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical);
  WithJK<double, C>(
      mol, request, scripts, [&](const AOFrame& frame, auto& workspace) {
        const DensityView<C> d{frame, density};
        const std::array inputs{d, d, d, d};
        const std::array outputs{NDArray<C, 3>(std::span(values).subspan(0, 4),
                                               {1, 2, 2}, {4, -2, 1}, 2),
                                 NDArray<C, 3>(std::span(values).subspan(4, 4),
                                               {1, 2, 2}, {4, -2, 1}, 2),
                                 NDArray<C, 3>(std::span(values).subspan(8, 4),
                                               {1, 2, 2}, {4, -2, 1}, 2),
                                 NDArray<C, 3>(std::span(values).subspan(12, 4),
                                               {1, 2, 2}, {4, -2, 1}, 2)};
        const auto allocations = budget.Stats().allocations;
        for (const auto mode : {GtoWrite::kAssign, GtoWrite::kAccumulate}) {
          GetJKInto(workspace, inputs, outputs, mode);
          const auto scale = mode == GtoWrite::kAssign ? 1. : 2.;
          for (std::size_t h = 0; h < 4; ++h) {
            for (std::size_t i = 0; i < 2; ++i) {
              for (std::size_t j = 0; j < 2; ++j) {
                EXPECT_NEAR(std::abs(outputs[h].At({0, i, j}) -
                                     scale * expected[h * 4 + i * 2 + j]),
                            0, 2e-13);
              }
            }
          }
        }
        EXPECT_EQ(budget.Stats().allocations, allocations);
      });
}

TEST(JK, ScopedSDKReusesWorkspaceAndReleasesResourcesOnFailure) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Basis("sto-3g", 0)
                       .MaxMemory(8)
                       .Build();
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const auto available = mol.ResourceOwner()->AvailableBytes();
  const std::array<C, 2> density{C{1, .25}, C{-.4, .6}};
  std::array<C, 2> j{}, k{}, baseline{};
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    WithJK<double, C>(
        mol, request, algorithm, GtoSymmetry::kS8, 2,
        [&](const AOFrame& frame, auto& workspace) {
          const std::array inputs{
              DensityView<C>{frame, {std::span(density).first(1), {1, 1}}},
              DensityView<C>{frame, {std::span(density).subspan(1), {1, 1}}}};
          const std::array outputs{
              JKOutput<C>{{std::span(j).first(1), {1, 1}},
                          {std::span(k).first(1), {1, 1}}},
              JKOutput<C>{{std::span(j).subspan(1), {1, 1}},
                          {std::span(k).subspan(1), {1, 1}}}};
          const auto remaining = mol.ResourceOwner()->AvailableBytes();
          GetJKInto(workspace, inputs, outputs);
          EXPECT_EQ(j, k);
          EXPECT_NEAR(std::abs(j[1] * density[0] - j[0] * density[1]), 0,
                      1e-13);
          if (algorithm == JKAlgorithm::kInCore) {
            baseline = j;
          } else {
            EXPECT_NEAR(std::abs(j[0] - baseline[0]), 0, 1e-13);
          }
          GetJKInto(workspace, inputs, outputs, true, false,
                    GtoWrite::kAccumulate);
          EXPECT_NEAR(std::abs(j[0] - 2. * baseline[0]), 0, 1e-13);
          EXPECT_NEAR(std::abs(k[0] - baseline[0]), 0, 1e-13);
          EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), remaining);
        });
    EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
  }
  bool entered = false;
  const auto never = [&](const AOFrame&, auto&) { entered = true; };
  EXPECT_THROW(WithJK(mol, request, JKAlgorithm::kDirect, GtoSymmetry::kS8, 1,
                      never, {}, 1),
               ArrayError);
  EXPECT_THROW(
      WithJK(mol, request, JKAlgorithm::kDirect, GtoSymmetry::kS8, 0, never),
      ArrayError);
  EXPECT_FALSE(entered);
  const auto fail = [](const AOFrame&, auto&) {
    throw ArrayError(ArrayErrorCode::kNumeric);
  };
  EXPECT_THROW(
      WithJK(mol, request, JKAlgorithm::kDirect, GtoSymmetry::kS8, 1, fail),
      ArrayError);
  EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
  WithJK(mol, request, JKAlgorithm::kDirect, GtoSymmetry::kS8, 1, never);
  EXPECT_TRUE(entered);
  EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
}

TEST(JK, ScopedRkbSDKPreservesCompileTimeHamiltonianAndExpertResults) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Basis("sto-3g", 0)
                       .MaxMemory(16)
                       .Build();
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  std::array<C, 16> d{};
  for (std::size_t i = 0; i < d.size(); ++i) {
    d[i] = C{.01 * static_cast<double>(i), .02 * static_cast<double>(i % 3)};
  }
  std::array<C, 32> actual{}, expected{};
  const auto check = [&]<DiracOptions physical>() {
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      const auto available = mol.ResourceOwner()->AvailableBytes();
      Runtime runtime;
      ExecutionContext context(runtime);
      {
        RkbJKPlan plan(mol.View(), request, algorithm,
                       RkbHamiltonian<physical>{}, mol.GetAllocator(), context);
        RkbJKWorkspace workspace(plan, 1, mol.GetAllocator());
        const std::array input{DensityView<C>{plan.Frame(), {d, {4, 4}}}};
        const std::array output{
            JKOutput<C>{{std::span(expected).first(16), {4, 4}},
                        {std::span(expected).subspan(16), {4, 4}}}};
        GetJKInto(workspace, input, output);
      }
      context.Close();
      runtime.Shutdown();
      WithJK(mol, request, algorithm, RkbHamiltonian<physical>{}, 1,
             [&](const AOFrame& frame, auto& workspace) {
               EXPECT_EQ(frame.layout, AOFrameLayout::kRkb);
               const std::array input{DensityView<C>{frame, {d, {4, 4}}}};
               const std::array output{
                   JKOutput<C>{{std::span(actual).first(16), {4, 4}},
                               {std::span(actual).subspan(16), {4, 4}}}};
               GetJKInto(workspace, input, output);
             });
      EXPECT_EQ(actual, expected);
      EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
    }
  };
  check.template operator()<DiracOptions{}>();
  check.template
  operator()<DiracOptions{.interaction = DiracInteraction::kGaunt}>();
  check.template
  operator()<DiracOptions{.interaction = DiracInteraction::kBreit}>();
  const auto available = mol.ResourceOwner()->AvailableBytes();
  bool entered = false;
  const auto fail = [&](const AOFrame&, auto&) {
    entered = true;
    throw ArrayError(ArrayErrorCode::kNumeric);
  };
  EXPECT_THROW(WithJK(mol, request, JKAlgorithm::kDirect,
                      RkbHamiltonian<DiracOptions{}>{}, 1, fail, {}, 1),
               ArrayError);
  EXPECT_FALSE(entered);
  EXPECT_THROW(WithJK(mol, request, JKAlgorithm::kDirect,
                      RkbHamiltonian<DiracOptions{}>{}, 1, fail),
               ArrayError);
  EXPECT_TRUE(entered);
  EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
}

TEST(JK, AdmissionAndInvalidDensityLeaveOutputUnchanged) {
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "JK admission", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    BudgetAllocator tracked(allocator);
    {
      const JKPlan<double> plan(molecule.View(), request, algorithm,
                                GtoSymmetry::kS8, tracked.GetAllocator(),
                                context);
      EXPECT_THROW(JKWorkspace(plan, 0, tracked.GetAllocator()), ArrayError);
      BudgetAllocator empty(allocator, 0);
      EXPECT_THROW(JKWorkspace(plan, 1, empty.GetAllocator()), std::bad_alloc);
      EXPECT_EQ(empty.Stats().live_bytes, 0);
      JKWorkspace first(plan, 1, tracked.GetAllocator());
      JKWorkspace second(plan, 1, tracked.GetAllocator());
      EXPECT_EQ(first.PreparedBytes() - sizeof(plan) - sizeof(first) -
                    first.ExternalPayloadBytes(),
                tracked.Stats().live_bytes - second.ControlledBytes());
      std::array<double, 1> d{1}, j{71}, k{83}, other_j{}, other_k{};
      const std::array densities{DensityView<double>{
          plan.Frame(), NDArray<const double, 2>(d, {1, 1})}};
      const std::array outputs{JKOutput<double>{NDArray<double, 2>(j, {1, 1}),
                                                NDArray<double, 2>(k, {1, 1})}};
      const std::array other_outputs{
          JKOutput<double>{NDArray<double, 2>(other_j, {1, 1}),
                           NDArray<double, 2>(other_k, {1, 1})}};
      const auto allocations = tracked.Stats().allocations;
      d[0] = std::numeric_limits<double>::quiet_NaN();
      EXPECT_THROW(GetJKInto(first, densities, outputs), ArrayError);
      EXPECT_EQ(j[0], 71);
      EXPECT_EQ(k[0], 83);
      d[0] = 1;
      GetJKInto(first, densities, outputs);
      d[0] = 2;
      GetJKInto(second, densities, other_outputs);
      EXPECT_NEAR(other_j[0], 2 * j[0], 1e-14);
      EXPECT_NEAR(other_k[0], 2 * k[0], 1e-14);
      EXPECT_EQ(tracked.Stats().allocations, allocations);
    }
    EXPECT_EQ(tracked.Stats().live_bytes, 0);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(JK, PackedAndDirectMatchIndependentFullDomainComplexDensity) {
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.5 1 .2\n1.1 .3 1\nHe P\n.7 1\nEND",
      "JK mixed shells", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{1, .3, -.2}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  Runtime runtime;
  ExecutionContext context(runtime);
  for (auto representation :
       {AoRepresentation::kSpherical, AoRepresentation::kSpinor}) {
    const auto run = [&]<class A, class T>(GtoOperator op) {
      GtoRequest request{GtoBackend::kLibcint, op, representation};
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      SCOPED_TRACE(static_cast<int>(op));
      const auto n = molecule.NumAOs(representation);
      const std::array<std::size_t, 4> shape{n, n, n, n};
      const GtoPlan dense_plan(request, molecule.View(), GtoSymmetry::kS1,
                               allocator);
      auto eri = GtoAllocate<A>(allocator, ArrayProduct(shape));
      const NDArray<A, 4> eri_view(eri.Span(), shape);
      dense_plan.Into(molecule.View(), eri_view.AsDynamic(), allocator,
                      context);
      auto d = GtoAllocate<T>(allocator, 2 * n * n);
      auto expected = GtoAllocate<T>(allocator, 4 * n * n);
      auto actual = GtoAllocate<T>(allocator, 4 * n * n);
      for (std::size_t i = 0; i < d.Size(); ++i) {
        if constexpr (std::is_same_v<T, double>) {
          d.Span()[i] = std::sin(static_cast<double>(i + 1));
        } else {
          d.Span()[i] = {std::sin(static_cast<double>(i + 1)),
                         std::cos(static_cast<double>(2 * i + 1))};
        }
      }
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q <= p; ++q) {
          const auto value = (d.Span()[n * n + p * n + q] +
                              ArrayConjugate(d.Span()[n * n + q * n + p])) *
                             .5;
          d.Span()[n * n + p * n + q] = value;
          d.Span()[n * n + q * n + p] = ArrayConjugate(value);
        }
      }
      const auto frame = MakeAOFrame(molecule.View(), representation);
      const std::array inputs{
          DensityView<T>{
              frame, NDArray<const T, 2>(d.Span().first(n * n), {n, n},
                                         {-static_cast<std::ptrdiff_t>(n), 1},
                                         (n - 1) * n, true)},
          DensityView<T>{frame,
                         NDArray<const T, 2>(d.Span().subspan(n * n), {n, n}),
                         DensitySymmetry::kHermitian}};
      const std::array outputs{
          JKOutput<T>{
              NDArray<T, 2>(actual.Span().subspan(0, n * n), {n, n}),
              NDArray<T, 2>(actual.Span().subspan(n * n, n * n), {n, n})},
          JKOutput<T>{
              NDArray<T, 2>(actual.Span().subspan(2 * n * n, n * n), {n, n}),
              NDArray<T, 2>(actual.Span().subspan(3 * n * n, n * n), {n, n})}};
      // Independent four-index full-domain oracle; no production pair indexing.
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t s = 0; s < n; ++s) {
              const auto value = eri_view.At({p, q, r, s});
              for (std::size_t h = 0; h < 2; ++h) {
                expected.Span()[(2 * h) * n * n + p * n + q] +=
                    value * inputs[h].matrix.At({s, r});
                expected.Span()[(2 * h + 1) * n * n + p * n + s] +=
                    value * inputs[h].matrix.At({q, r});
              }
            }
          }
        }
      }
      for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
        for (auto storage :
             {GtoSymmetry::kS1, GtoSymmetry::kS4, GtoSymmetry::kS8}) {
          if (representation == AoRepresentation::kSpinor &&
              storage != GtoSymmetry::kS1) {
            continue;
          }
          SCOPED_TRACE(static_cast<int>(representation));
          SCOPED_TRACE(static_cast<int>(algorithm));
          SCOPED_TRACE(static_cast<int>(storage));
          BudgetAllocator tracked(allocator);
          const JKPlan<A> plan(molecule.View(), request, algorithm, storage,
                               tracked.GetAllocator(), context);
          JKWorkspace<A, T> workspace(plan, 2, tracked.GetAllocator());
          const auto allocations = tracked.Stats().allocations;
          std::ranges::fill(actual.Span(),
                            T{std::numeric_limits<double>::quiet_NaN()});
          const auto report =
              GetJKInto(workspace, std::span(inputs), std::span(outputs));
          EXPECT_EQ(report.shell_quartets, algorithm == JKAlgorithm::kDirect
                                               ? plan.Integrals().Size()
                                               : 0);
          for (std::size_t i = 0; i < actual.Size(); ++i) {
            EXPECT_NEAR(std::abs(actual.Span()[i] - expected.Span()[i]), 0,
                        2e-11);
          }
          {
            const auto tasks = workspace.TaskCount();
            std::size_t batches = 0;
            for (std::size_t part = 0; part < 3; ++part) {
              batches +=
                  workspace
                      .Compute(
                          inputs, outputs, true, true,
                          part == 0 ? GtoWrite::kAssign : GtoWrite::kAccumulate,
                          JKTaskRange{tasks * part / 3, tasks * (part + 1) / 3})
                      .integral_batches;
            }
            EXPECT_EQ(batches, workspace.TaskBatches({0, tasks}));
            workspace.Compute(inputs, outputs, true, true,
                              GtoWrite::kAccumulate, JKTaskRange{tasks, tasks});
            for (std::size_t i = 0; i < actual.Size(); ++i) {
              EXPECT_NEAR(std::abs(actual.Span()[i] - expected.Span()[i]), 0,
                          2e-11);
            }
            for (std::size_t owner = 0; owner < 3; ++owner) {
              workspace.Compute(
                  inputs, outputs, true, true,
                  owner == 0 ? GtoWrite::kAssign : GtoWrite::kAccumulate,
                  JKTaskRange{std::min(owner, tasks), tasks, 3});
            }
            for (std::size_t i = 0; i < actual.Size(); ++i) {
              EXPECT_NEAR(std::abs(actual.Span()[i] - expected.Span()[i]), 0,
                          2e-11);
            }
            const auto saved = actual.Span()[0];
            EXPECT_THROW(
                workspace.Compute(inputs, outputs, true, true,
                                  GtoWrite::kAssign, JKTaskRange{0, tasks, 0}),
                ArrayError);
            EXPECT_THROW(
                workspace.Compute(inputs, outputs, true, true,
                                  GtoWrite::kAssign, JKTaskRange{1, 0}),
                ArrayError);
            EXPECT_THROW(
                workspace.Compute(inputs, outputs, true, true,
                                  GtoWrite::kAssign, JKTaskRange{0, tasks + 1}),
                ArrayError);
            EXPECT_EQ(actual.Span()[0], saved);
          }
          GetJKInto(workspace, std::span(inputs), std::span(outputs), true,
                    false, GtoWrite::kAccumulate);
          for (std::size_t h = 0; h < 2; ++h) {
            for (std::size_t i = 0; i < n * n; ++i) {
              EXPECT_NEAR(std::abs(actual.Span()[(2 * h) * n * n + i] -
                                   2. * expected.Span()[(2 * h) * n * n + i]),
                          0, 4e-11);
              EXPECT_NEAR(std::abs(actual.Span()[(2 * h + 1) * n * n + i] -
                                   expected.Span()[(2 * h + 1) * n * n + i]),
                          0, 2e-11);
            }
          }
          const auto j_saved = actual.Span()[0];
          GetJKInto(workspace, std::span(inputs), std::span(outputs), false,
                    true);
          EXPECT_EQ(actual.Span()[0], j_saved);
          const auto no_op = GetJKInto(workspace, std::span(inputs),
                                       std::span(outputs), false, false);
          EXPECT_EQ(no_op.integral_batches, 0U);
          EXPECT_EQ(actual.Span()[0], j_saved);
          auto stale = inputs;
          stale[1].frame.identity[0] ^= 1;
          const auto saved = actual.Span()[0];
          EXPECT_THROW(
              GetJKInto(workspace, std::span<const DensityView<T>>(stale),
                        std::span(outputs)),
              ArrayError);
          EXPECT_EQ(actual.Span()[0], saved);
          auto aliases = outputs;
          aliases[1].k = outputs[0].j;
          EXPECT_THROW(GetJKInto(workspace, std::span(inputs),
                                 std::span<const JKOutput<T>>(aliases)),
                       ArrayError);
          EXPECT_EQ(actual.Span()[0], saved);
          auto strided = outputs;
          strided[0].k =
              NDArray<T, 2>(actual.Span().subspan(n * n, n * n), {n, n},
                            {-static_cast<std::ptrdiff_t>(n), 1}, (n - 1) * n);
          GetJKInto(workspace, std::span(inputs),
                    std::span<const JKOutput<T>>(strided), false, true);
          for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = 0; q < n; ++q) {
              EXPECT_NEAR(std::abs(strided[0].k.At({p, q}) -
                                   expected.Span()[n * n + p * n + q]),
                          0, 2e-11);
            }
          }
          for (auto& value : d.Span()) {
            value *= .5;
          }
          auto changed = inputs;
          ++changed[0].version;
          ++changed[1].version;
          GetJKInto(workspace, std::span<const DensityView<T>>(changed),
                    std::span(outputs));
          for (std::size_t i = 0; i < actual.Size(); ++i) {
            EXPECT_NEAR(std::abs(actual.Span()[i] - .5 * expected.Span()[i]), 0,
                        2e-11);
          }
          for (auto& value : d.Span()) {
            value *= 2.;
          }
          EXPECT_EQ(tracked.Stats().allocations, allocations);
        }
      }
    };
    if (representation == AoRepresentation::kSpinor) {
      for (auto op :
           {GtoOperator::kCoulomb, GtoOperator::kCoulombSSLL,
            GtoOperator::kCoulombSSSS, GtoOperator::kScalarCoulombSSLL,
            GtoOperator::kScalarCoulombSSSS, GtoOperator::kGauntLSSL,
            GtoOperator::kBreitSLLS}) {
        run.template operator()<std::complex<double>, std::complex<double>>(op);
      }
    } else {
      run.template operator()<double, double>(GtoOperator::kCoulomb);
      run.template operator()<double, std::complex<double>>(
          GtoOperator::kCoulomb);
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(JK, NativeAndScalarSpinorTaskPartitionsMatchFullDomain) {
  using C = std::complex<double>;
  const auto allocator = SystemAllocator();
  auto parsed =
      BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nHe P\n.7 1\nEND",
                             "spinor task domain", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0},
                               CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{1, .3, -.2}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{-.5, .8, .4}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  constexpr auto representation = AoRepresentation::kSpinor;
  const auto n = molecule.NumAOs(representation), square = n * n;
  ASSERT_EQ(n, 24U);
  const auto frame = MakeAOFrame(molecule.View(), representation);
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     representation};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const GtoPlan dense(request, molecule.View(), GtoSymmetry::kS1, allocator);
  auto eri = GtoAllocate<C>(allocator, square * square);
  const NDArray<C, 4> full(eri.Span(), {n, n, n, n});
  dense.Into(molecule.View(), full.AsDynamic(), allocator, context);
  auto data = GtoAllocate<C>(allocator, 5 * square);
  const NDArray<C, 2> d(data.Span().first(square), {n, n});
  const auto expected = data.Span().subspan(square, 2 * square);
  const auto actual = data.Span().last(2 * square);
  const std::array outputs{JKOutput<C>{{actual.first(square), {n, n}},
                                       {actual.last(square), {n, n}}}};
  for (auto symmetry :
       {DensitySymmetry::kGeneral, DensitySymmetry::kHermitian}) {
    for (std::size_t i = 0; i < square; ++i) {
      d.Storage()[i] = {std::sin(static_cast<double>(i + 1)),
                        std::cos(static_cast<double>(2 * i + 1))};
    }
    if (symmetry == DensitySymmetry::kHermitian) {
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q <= p; ++q) {
          const auto v = .5 * (d.At({p, q}) + std::conj(d.At({q, p})));
          d.At({p, q}) = v;
          d.At({q, p}) = std::conj(v);
        }
      }
    }
    const std::array inputs{DensityView<C>{frame, d.AsConst(), symmetry}};
    std::ranges::fill(expected, C{});
    // Full four-index oracle is independent of task/symmetry enumeration.
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            const auto v = full.At({p, q, r, s});
            expected[p * n + q] += v * d.At({s, r});
            expected[square + p * n + s] += v * d.At({q, r});
          }
        }
      }
    }
    for (int threads : {1, 2}) {
      ExecutionPolicy policy;
      policy.max_threads = threads;
      ExecutionContext workers(runtime, policy);
      for (bool scalar : {false, true}) {
        SCOPED_TRACE(scalar);
        SCOPED_TRACE(threads);
        SCOPED_TRACE(static_cast<int>(symmetry));
        BudgetAllocator tracked(allocator);
        const JKPlan<C> plan(molecule.View(), request, JKAlgorithm::kDirect,
                             GtoSymmetry::kS1, tracked.GetAllocator(), context);
        JKWorkspace<C> work(plan, 1, tracked.GetAllocator(), {},
                            JKIntegralOrder::kNative,
                            scalar ? &workers : nullptr);
        EXPECT_EQ(work.DirectTaskRepresentation(),
                  scalar ? AoRepresentation::kSpherical : representation);
        const auto allocations = tracked.Stats().allocations;
        const auto tasks = work.DirectTaskCount();
        for (auto flags : {std::array{true, true}, std::array{true, false},
                           std::array{false, true}}) {
          std::ranges::fill(actual, C{7, -3});
          for (std::size_t part = 0; part < 3; ++part) {
            const JKTaskRange range{tasks * part / 3, tasks * (part + 1) / 3};
            const auto report = work.Compute(
                inputs, outputs, flags[0], flags[1],
                part == 0 ? GtoWrite::kAssign : GtoWrite::kAccumulate, range);
            EXPECT_EQ(report.integral_batches, range.end - range.begin);
          }
          for (std::size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(std::abs(actual[i] -
                                 (flags[i / square] ? expected[i] : C{7, -3})),
                        0, 2e-11);
          }
          work.Compute(inputs, outputs, flags[0], flags[1], GtoWrite::kAssign,
                       JKTaskRange{tasks, tasks});
          for (std::size_t i = 0; i < actual.size(); ++i) {
            EXPECT_EQ(actual[i], flags[i / square] ? C{} : C(7, -3));
          }
        }
        EXPECT_EQ(tracked.Stats().allocations, allocations);
      }
      workers.Close();
    }
  }
  context.Close();
  runtime.Shutdown();
}

TEST(JK, ContextBudgetSelectsOneContractionThreadLayer) {
  ExecutionPolicy context;
  context.max_threads = 4;
  context.mode = ExecutionMode::kOuterParallel;
  for (auto storage : {GtoSymmetry::kS1, GtoSymmetry::kS4, GtoSymmetry::kS8}) {
    const auto direct =
        JKContractionPolicy(JKAlgorithm::kDirect, storage, 2, context);
    EXPECT_EQ(direct.max_threads, 1);
    const auto stored =
        JKContractionPolicy(JKAlgorithm::kInCore, storage, 2, context);
    EXPECT_EQ(stored.max_threads, storage == GtoSymmetry::kS8 ? 1 : 4);
    EXPECT_EQ(stored.threading, storage == GtoSymmetry::kS8
                                    ? EinsumThreading::kAuto
                                    : EinsumThreading::kBatch);
  }
  EXPECT_EQ(
      JKContractionPolicy(JKAlgorithm::kInCore, GtoSymmetry::kS8, 5, context)
          .max_threads,
      4);
  context.mode = ExecutionMode::kSerial;
  const auto serial =
      JKContractionPolicy(JKAlgorithm::kInCore, GtoSymmetry::kS1, 1, context);
  EXPECT_EQ(serial.max_threads, 1);
  EXPECT_EQ(serial.threading, EinsumThreading::kSerial);
  context.mode = ExecutionMode::kInnerBlas;
  const auto inner =
      JKContractionPolicy(JKAlgorithm::kInCore, GtoSymmetry::kS1, 1, context);
  EXPECT_EQ(inner.max_threads, 4);
  EXPECT_EQ(inner.threading, EinsumThreading::kGemm);
  context.max_threads = 0;
  EXPECT_THROW(
      JKContractionPolicy(JKAlgorithm::kInCore, GtoSymmetry::kS1, 1, context),
      ArrayError);
}

TEST(JK, SmallS8BatchesAndPanelFallbackMatchFullComplexOracle) {
  using C = std::complex<double>;
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.4 1 .2 .3\n.8 .2 1 .4\n1.5 .3 .4 1\nEND",
      "JK batch boundary", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  ASSERT_EQ(molecule.NumAOs(AoRepresentation::kSpherical), 3U);
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const GtoPlan dense(request, molecule.View(), GtoSymmetry::kS1, allocator);
  std::array<double, 81> eri{};
  const NDArray<double, 4> full(eri, {3, 3, 3, 3});
  dense.Into(molecule.View(), full.AsDynamic(), allocator, context);
  BudgetAllocator tracked(allocator);
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    SCOPED_TRACE(static_cast<int>(algorithm));
    const JKPlan<double> plan(molecule.View(), request, algorithm,
                              GtoSymmetry::kS8, tracked.GetAllocator(),
                              context);
    auto invalid = EinsumExecutionPolicy{};
    invalid.max_threads = 0;
    EXPECT_THROW((JKWorkspace<double, C>(plan, 1, allocator, invalid)),
                 ArrayError);
    for (std::size_t rhs = 1; rhs <= 5; ++rhs) {
      for (auto threading : {EinsumThreading::kAuto, EinsumThreading::kGemm}) {
        SCOPED_TRACE(rhs);
        SCOPED_TRACE(static_cast<int>(threading));
        auto execution = EinsumExecutionPolicy{};
        execution.threading = threading;
        JKWorkspace<double, C> workspace(plan, rhs, tracked.GetAllocator(),
                                         execution);
        std::array<C, 45> d{}, j{}, k{};
        std::array<DensityView<C>, 5> inputs{};
        std::array<JKOutput<C>, 5> outputs{};
        for (std::size_t h = 0; h < rhs; ++h) {
          for (std::size_t i = 0; i < 9; ++i) {
            d[9 * h + i] = {std::sin(static_cast<double>(9 * h + i)),
                            std::cos(static_cast<double>(3 * h + i))};
          }
          inputs[h] = {plan.Frame(),
                       NDArray<const C, 2>(std::span(d).subspan(9 * h, 9),
                                           {3, 3}, {-3, 1}, 6, true)};
          outputs[h] = {NDArray<C, 2>(std::span(j).subspan(9 * h, 9), {3, 3}),
                        NDArray<C, 2>(std::span(k).subspan(9 * h, 9), {3, 3})};
        }
        const auto allocations = tracked.Stats().allocations;
        GetJKInto(workspace, std::span(inputs).first(rhs),
                  std::span(outputs).first(rhs));
        EXPECT_EQ(tracked.Stats().allocations, allocations);
        for (std::size_t h = 0; h < rhs; ++h) {
          for (std::size_t p = 0; p < 3; ++p) {
            for (std::size_t q = 0; q < 3; ++q) {
              C expected_j{}, expected_k{};
              for (std::size_t r = 0; r < 3; ++r) {
                for (std::size_t s = 0; s < 3; ++s) {
                  expected_j +=
                      full.At({p, q, r, s}) * inputs[h].matrix.At({s, r});
                  expected_k +=
                      full.At({p, r, s, q}) * inputs[h].matrix.At({r, s});
                }
              }
              EXPECT_NEAR(std::abs(outputs[h].j.At({p, q}) - expected_j), 0.,
                          2e-12);
              EXPECT_NEAR(std::abs(outputs[h].k.At({p, q}) - expected_k), 0.,
                          2e-12);
            }
          }
        }
      }
    }
  }
  context.Close();
  runtime.Shutdown();
}

static std::size_t SplitRkbTasks(
    RkbJKWorkspace& work,
    std::span<const DensityView<std::complex<double>>> input,
    std::span<const JKOutput<std::complex<double>>> output,
    DiracCoulombLevel level) {
  const auto count = work.DirectTaskCount(level);
  std::size_t calls = 0;
  for (std::size_t rank = 0; rank < 3; ++rank) {
    const JKTaskRange range{std::min(rank, count), count, 3};
    const auto report = work.Compute(
        input, output, true, true,
        rank ? GtoWrite::kAccumulate : GtoWrite::kAssign, level, range);
    EXPECT_EQ(report.integral_batches, work.DirectTaskBatches(range, level));
    calls += report.integral_batches;
  }
  EXPECT_EQ(work.Compute(input, output, true, true, GtoWrite::kAccumulate,
                         level, JKTaskRange{count, count})
                .integral_batches,
            0);
  EXPECT_THROW(work.Compute(input, output, true, true, GtoWrite::kAssign, level,
                            JKTaskRange{0, count + 1}),
               ArrayError);
  EXPECT_THROW(work.Compute(input, output, true, true, GtoWrite::kAssign, level,
                            JKTaskRange{0, count, 0}),
               ArrayError);
  return calls;
}

TEST(JK, PhysicalRkbBlocksMatchFullFourComponentOracle) {
  using C = std::complex<double>;
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.5 1\nHe P\n.7 1\nEND", "RKB", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const auto m = molecule.NumAOs(AoRepresentation::kSpinor), n = 2 * m;
  auto integrals = GtoAllocate<C>(allocator, n * n * n * n);
  auto raw = GtoAllocate<C>(allocator, m * m * m * m);
  auto densities = GtoAllocate<C>(allocator, 2 * n * n);
  auto actual = GtoAllocate<C>(allocator, 4 * n * n);
  auto expected = GtoAllocate<C>(allocator, 4 * n * n);
  const NDArray<C, 4> eri(integrals.Span(), {n, n, n, n});
  const NDArray<C, 4> block(raw.Span(), {m, m, m, m});
  for (std::size_t i = 0; i < densities.Size(); ++i) {
    densities.Span()[i] = {std::sin(static_cast<double>(i + 1)),
                           std::cos(static_cast<double>(2 * i + 1))};
  }
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q <= p; ++q) {
      const auto value = (densities.Span()[n * n + p * n + q] +
                          std::conj(densities.Span()[n * n + q * n + p])) *
                         .5;
      densities.Span()[n * n + p * n + q] = value;
      densities.Span()[n * n + q * n + p] = std::conj(value);
    }
  }
  for (auto interaction : {DiracInteraction::kCoulomb, DiracInteraction::kGaunt,
                           DiracInteraction::kBreit}) {
    SCOPED_TRACE(static_cast<int>(interaction));
    for (auto coulomb : {RkbCoulomb::kFull, RkbCoulomb::kSpinFree}) {
      SCOPED_TRACE(static_cast<int>(coulomb));
      const DiracOptions options{137.03599967994, interaction};
      const auto c2 = 1. / (4 * options.light_speed * options.light_speed);
      const auto frame =
          MakeAOFrame(molecule.View(), AoRepresentation::kSpinor,
                      AOFrameLayout::kRkb, .5 / options.light_speed);
      const std::array input{
          DensityView<C>{
              frame, NDArray<const C, 2>(densities.Span().first(n * n), {n, n},
                                         {-static_cast<std::ptrdiff_t>(n), 1},
                                         (n - 1) * n, true)},
          DensityView<C>{
              frame,
              NDArray<const C, 2>(densities.Span().subspan(n * n), {n, n}),
              DensitySymmetry::kHermitian}};
      const std::array output{
          JKOutput<C>{
              NDArray<C, 2>(actual.Span().subspan(0, n * n), {n, n}),
              NDArray<C, 2>(actual.Span().subspan(n * n, n * n), {n, n})},
          JKOutput<C>{
              NDArray<C, 2>(actual.Span().subspan(2 * n * n, n * n), {n, n}),
              NDArray<C, 2>(actual.Span().subspan(3 * n * n, n * n), {n, n})}};
      std::ranges::fill(integrals.Span(), C{});
      // Independently assemble a full physical ERI, then sum every 4C index.
      const auto insert = [&](GtoOperator op,
                              std::array<std::size_t, 4> components,
                              double factor, bool add_exchanged = false) {
        auto raw_request = request;
        raw_request.op = op;
        GtoPlan raw_plan(raw_request, molecule.View(), GtoSymmetry::kS1,
                         allocator);
        raw_plan.Into(molecule.View(), block.AsDynamic(), allocator, context);
        for (std::size_t p = 0; p < m; ++p) {
          for (std::size_t q = 0; q < m; ++q) {
            for (std::size_t r = 0; r < m; ++r) {
              for (std::size_t s = 0; s < m; ++s) {
                const auto value = factor * block.At({p, q, r, s});
                eri.At({p + components[0] * m, q + components[1] * m,
                        r + components[2] * m, s + components[3] * m}) = value;
                if (add_exchanged) {
                  eri.At({r, s, p + m, q + m}) = value;
                }
              }
            }
          }
        }
      };
      insert(GtoOperator::kCoulomb, {0, 0, 0, 0}, 1);
      const auto ssll = coulomb == RkbCoulomb::kFull
                            ? GtoOperator::kCoulombSSLL
                            : GtoOperator::kScalarCoulombSSLL;
      const auto ssss = coulomb == RkbCoulomb::kFull
                            ? GtoOperator::kCoulombSSSS
                            : GtoOperator::kScalarCoulombSSSS;
      insert(ssll, {1, 1, 0, 0}, c2, true);
      insert(ssss, {1, 1, 1, 1}, c2 * c2);
      if (interaction == DiracInteraction::kGaunt) {
        insert(GtoOperator::kGauntLSLS, {0, 1, 0, 1}, -c2);
        insert(GtoOperator::kGauntLSSL, {0, 1, 1, 0}, -c2);
        insert(GtoOperator::kGauntSLLS, {1, 0, 0, 1}, -c2);
        insert(GtoOperator::kGauntSLSL, {1, 0, 1, 0}, -c2);
      } else if (interaction == DiracInteraction::kBreit) {
        insert(GtoOperator::kBreitLSLS, {0, 1, 0, 1}, c2);
        insert(GtoOperator::kBreitLSSL, {0, 1, 1, 0}, c2);
        insert(GtoOperator::kBreitSLLS, {1, 0, 0, 1}, c2);
        insert(GtoOperator::kBreitSLSL, {1, 0, 1, 0}, c2);
      }
      auto mo_coefficients = GtoAllocate<C>(allocator, n * 2);
      const NDArray<C, 2> mo(mo_coefficients.Span(), {n, 2});
      for (std::size_t i = 0; i < mo.Size(); ++i) {
        mo_coefficients.Span()[i] = C{std::sin(static_cast<double>(i + 1)),
                                      std::cos(static_cast<double>(i + 2))} /
                                    static_cast<double>(n);
      }
      // Independent full-domain four-index transform, not the JK contraction.
      std::array<C, 16> mo_expected{};
      for (std::size_t p = 0; p < 2; ++p) {
        for (std::size_t q = 0; q < 2; ++q) {
          for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t s = 0; s < 2; ++s) {
              C value{};
              for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                  for (std::size_t k = 0; k < n; ++k) {
                    for (std::size_t l = 0; l < n; ++l) {
                      value += std::conj(mo.At({i, p})) * mo.At({j, q}) *
                               std::conj(mo.At({k, r})) * mo.At({l, s}) *
                               eri.At({i, j, k, l});
                    }
                  }
                }
              }
              mo_expected[((p * 2 + q) * 2 + r) * 2 + s] = value;
            }
          }
        }
      }
      auto core_values = GtoAllocate<C>(allocator, 3 * n * n);
      const NDArray<C, 2> core_d(core_values.Span().first(n * n), {n, n});
      const NDArray<C, 2> core_h(core_values.Span().subspan(n * n, n * n),
                                 {n, n});
      const NDArray<C, 2> core_v(core_values.Span().last(n * n), {n, n});
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          core_d.At({i, j}) = mo.At({i, 0}) * std::conj(mo.At({j, 0}));
          core_h.At({i, j}) =
              C{1. / static_cast<double>(i + j + 1),
                (static_cast<double>(i) - static_cast<double>(j)) * .01};
        }
      }
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          C value{};
          for (std::size_t k = 0; k < n; ++k) {
            for (std::size_t l = 0; l < n; ++l) {
              value += (eri.At({i, j, k, l}) - eri.At({i, l, k, j})) *
                       core_d.At({l, k});
            }
          }
          core_v.At({i, j}) = value;
        }
      }
      double core_energy = .7;
      std::array<C, 4> core_expected{};
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          core_energy += std::real(
              core_d.At({i, j}) * (core_h.At({j, i}) + .5 * core_v.At({j, i})));
          for (std::size_t p = 0; p < 2; ++p) {
            for (std::size_t q = 0; q < 2; ++q) {
              core_expected[2 * p + q] +=
                  std::conj(mo.At({i, p})) *
                  (core_h.At({i, j}) + core_v.At({i, j})) * mo.At({j, q});
            }
          }
        }
      }
      const auto oracle = [&](DiracCoulombLevel level, bool with_ssss) {
        std::ranges::fill(expected.Span(), C{});
        for (std::size_t p = 0; p < n; ++p) {
          for (std::size_t q = 0; q < n; ++q) {
            for (std::size_t r = 0; r < n; ++r) {
              for (std::size_t s = 0; s < n; ++s) {
                const bool all_large = p < m && q < m && r < m && s < m;
                const bool all_small = p >= m && q >= m && r >= m && s >= m;
                const bool magnetic = (p < m) != (q < m);
                if ((!with_ssss && all_small) ||
                    (level == DiracCoulombLevel::kLLLL && !all_large) ||
                    (level == DiracCoulombLevel::kSSLL &&
                     (all_small ||
                      (magnetic && with_ssss &&
                       interaction == DiracInteraction::kBreit)))) {
                  continue;
                }
                for (std::size_t h = 0; h < 2; ++h) {
                  const auto value = eri.At({p, q, r, s});
                  expected.Span()[2 * h * n * n + p * n + q] +=
                      value * input[h].matrix.At({s, r});
                  expected.Span()[(2 * h + 1) * n * n + p * n + s] +=
                      value * input[h].matrix.At({q, r});
                }
              }
            }
          }
        }
      };
      for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
        SCOPED_TRACE(static_cast<int>(algorithm));
        {
          BudgetAllocator tracked(allocator);
          const RkbJKPlan plan(molecule.View(), request, algorithm, options,
                               tracked.GetAllocator(), context, 32'000'000,
                               coulomb);
          EXPECT_THROW(
              RkbMOIntegralWorkspace(plan, 2, 0, tracked.GetAllocator()),
              ArrayError);
          EXPECT_THROW(RkbMOIntegralWorkspace(
                           plan, std::numeric_limits<std::size_t>::max(), 1,
                           tracked.GetAllocator()),
                       ArrayError);
          EXPECT_THROW(
              RkbMOIntegralWorkspace(plan, 10000, 1, tracked.GetAllocator()),
              ArrayError);
          BudgetAllocator empty(allocator, 0);
          EXPECT_THROW(RkbMOIntegralWorkspace(plan, 2, 3, empty.GetAllocator()),
                       std::bad_alloc);
          RkbMOIntegralWorkspace transform(plan, 2, 3, tracked.GetAllocator());
          EXPECT_LE(transform.AdmittedBytes(), plan.Limit());
          EXPECT_EQ(plan.ControlledBytes() + transform.ControlledBytes(),
                    tracked.Stats().live_bytes);
          std::array<C, 16> transformed{};
          const NDArray<C, 4> result(transformed, {2, 2, 2, 2}, {-8, 4, 2, 1},
                                     8);
          const auto allocations = tracked.Stats().allocations;
          for (int repeat = 0; repeat < 2; ++repeat) {
            const auto report = transform.Into(frame, mo.AsConst(), result);
            std::size_t expected_batches = 0;
            if (algorithm == JKAlgorithm::kDirect) {
              for (std::size_t kernel = 0; kernel < plan.KernelCount();
                   ++kernel) {
                expected_batches += plan.Kernel(kernel).Integrals().Size();
              }
            }
            EXPECT_EQ(report.integral_batches, expected_batches);
            EXPECT_EQ(report.shell_quartets, expected_batches);
            for (std::size_t i = 0; i < transformed.size(); ++i) {
              EXPECT_NEAR(std::abs(result.Read(result.LinearOffset(i)) -
                                   mo_expected[i]),
                          0, 2e-12);
            }
          }
          for (std::size_t i = 0; i < n / 2; ++i) {
            for (std::size_t j = 0; j < 2; ++j) {
              const auto value = mo.At({i, j});
              mo.At({i, j}) = std::conj(mo.At({n - i - 1, j}));
              mo.At({n - i - 1, j}) = std::conj(value);
            }
          }
          const NDArray<const C, 2> reversed(mo_coefficients.Span(), {n, 2},
                                             {-2, 1}, (n - 1) * 2, true);
          transform.Into(frame, reversed, result);
          for (std::size_t i = 0; i < transformed.size(); ++i) {
            EXPECT_NEAR(
                std::abs(result.Read(result.LinearOffset(i)) - mo_expected[i]),
                0, 2e-12);
          }
          for (std::size_t i = 0; i < n / 2; ++i) {
            for (std::size_t j = 0; j < 2; ++j) {
              const auto value = mo.At({i, j});
              mo.At({i, j}) = std::conj(mo.At({n - i - 1, j}));
              mo.At({n - i - 1, j}) = std::conj(value);
            }
          }
          std::array<C, 4> hactive{};
          const NDArray<C, 2> hactive_view(hactive, {2, 2});
          const DensityView<C> frozen{frame, core_d.AsConst(),
                                      DensitySymmetry::kHermitian};
          for (int repeat = 0; repeat < 2; ++repeat) {
            EXPECT_NEAR(
                transform.FrozenCoreInto(frozen, core_h.AsConst(), mo.AsConst(),
                                         hactive_view, .7),
                core_energy, 2e-12);
            for (std::size_t i = 0; i < 4; ++i) {
              EXPECT_NEAR(std::abs(hactive[i] - core_expected[i]), 0, 2e-12);
            }
          }
          for (int repeat = 0; repeat < 2; ++repeat) {
            const auto [energy, report] = transform.FrozenCoreAndIntegralsInto(
                frozen, core_h.AsConst(), mo.AsConst(), hactive_view, result,
                .7);
            EXPECT_NEAR(energy, core_energy, 2e-12);
            std::size_t batches = 0;
            if (algorithm == JKAlgorithm::kDirect) {
              for (std::size_t kernel = 0; kernel < plan.KernelCount();
                   ++kernel) {
                batches += plan.Kernel(kernel).Integrals().Size();
              }
            }
            EXPECT_EQ(report.integral_batches, batches);
            EXPECT_EQ(report.shell_quartets, batches);
            for (std::size_t i = 0; i < 4; ++i) {
              EXPECT_NEAR(std::abs(hactive[i] - core_expected[i]), 0, 2e-12);
            }
            for (std::size_t i = 0; i < transformed.size(); ++i) {
              EXPECT_NEAR(std::abs(result.Read(result.LinearOffset(i)) -
                                   mo_expected[i]),
                          0, 2e-12);
            }
          }
          const auto saved_h = hactive;
          const auto saved_h00 = core_h.At({0, 0});
          core_h.At({0, 0}) += C{0, 1};
          EXPECT_THROW(transform.FrozenCoreInto(frozen, core_h.AsConst(),
                                                mo.AsConst(), hactive_view, .7),
                       ArrayError);
          const auto saved_integrals = transformed;
          EXPECT_THROW(transform.FrozenCoreAndIntegralsInto(
                           frozen, core_h.AsConst(), mo.AsConst(), hactive_view,
                           result, .7),
                       ArrayError);
          EXPECT_EQ(transformed, saved_integrals);
          core_h.At({0, 0}) = saved_h00;
          EXPECT_EQ(hactive, saved_h);
          EXPECT_THROW(transform.FrozenCoreInto(
                           frozen, core_h.AsConst(), mo.AsConst(), hactive_view,
                           std::numeric_limits<double>::infinity()),
                       ArrayError);
          const auto saved = transformed;
          auto wrong_frame = frame;
          wrong_frame.identity[0] ^= 1;
          EXPECT_THROW(transform.Into(wrong_frame, mo.AsConst(), result),
                       ArrayError);
          const auto saved_c = mo.At({0, 0});
          mo.At({0, 0}) = C{1e200};
          EXPECT_THROW(transform.Into(frame, mo.AsConst(), result), ArrayError);
          EXPECT_EQ(transformed, saved);
          mo.At({0, 0}) = C{std::numeric_limits<double>::quiet_NaN()};
          EXPECT_THROW(transform.Into(frame, mo.AsConst(), result), ArrayError);
          mo.At({0, 0}) = saved_c;
          EXPECT_EQ(transformed, saved);
          const NDArray<C, 4> alias(mo_coefficients.Span().first(16),
                                    {2, 2, 2, 2});
          EXPECT_THROW(transform.Into(frame, mo.AsConst(), alias), ArrayError);
          EXPECT_EQ(tracked.Stats().allocations, allocations);
          RkbMOIntegralWorkspace no_active(plan, 0, 1, tracked.GetAllocator());
          no_active.Into(frame, NDArray<const C, 2>({}, {n, 0}),
                         NDArray<C, 4>({}, {0, 0, 0, 0}));
          EXPECT_NEAR(no_active.FrozenCoreInto(frozen, core_h.AsConst(),
                                               NDArray<const C, 2>({}, {n, 0}),
                                               NDArray<C, 2>({}, {0, 0}), .7),
                      core_energy, 2e-12);
          const auto [empty_energy, empty_report] =
              no_active.FrozenCoreAndIntegralsInto(
                  frozen, core_h.AsConst(), NDArray<const C, 2>({}, {n, 0}),
                  NDArray<C, 2>({}, {0, 0}), NDArray<C, 4>({}, {0, 0, 0, 0}),
                  .7);
          EXPECT_NEAR(empty_energy, core_energy, 2e-12);
          EXPECT_EQ(empty_report.integral_batches == 0,
                    algorithm == JKAlgorithm::kInCore);
        }
        std::size_t full_bytes = 0;
        for (bool with_ssss : {true, false}) {
          SCOPED_TRACE(with_ssss);
          auto selected = options;
          selected.with_ssss = with_ssss;
          BudgetAllocator tracked(allocator);
          {
            const RkbJKPlan plan(molecule.View(), request, algorithm, selected,
                                 tracked.GetAllocator(), context, 32'000'000,
                                 coulomb);
            EXPECT_EQ(plan.Coulomb(), coulomb);
            EXPECT_EQ(plan.KernelCount(),
                      (interaction == DiracInteraction::kCoulomb ? 2 : 6) +
                          static_cast<std::size_t>(with_ssss));
            RkbJKWorkspace workspace(plan, 2, tracked.GetAllocator());
            EXPECT_LE(workspace.AdmittedBytes(), plan.Limit());
            EXPECT_EQ(workspace.PreparedBytes() - sizeof(plan) -
                          sizeof(workspace) - workspace.ExternalPayloadBytes(),
                      tracked.Stats().live_bytes);
            EXPECT_EQ(plan.ControlledBytes() + workspace.ControlledBytes(),
                      tracked.Stats().live_bytes);
            if (with_ssss) {
              full_bytes = workspace.AdmittedBytes();
            } else {
              EXPECT_LT(workspace.AdmittedBytes(), full_bytes);
              for (std::size_t i = 0; i < plan.KernelCount(); ++i) {
                EXPECT_NE(plan.Kernel(i).Integrals().Request().op, ssss);
              }
            }
            const auto allocations = tracked.Stats().allocations;
            for (auto level :
                 {DiracCoulombLevel::kLLLL, DiracCoulombLevel::kSSLL,
                  DiracCoulombLevel::kSSSS}) {
              SCOPED_TRACE(static_cast<int>(level));
              oracle(level, with_ssss);
              std::ranges::fill(actual.Span(),
                                C{std::numeric_limits<double>::quiet_NaN()});
              const auto full = GetJKInto(workspace, input, output, true, true,
                                          GtoWrite::kAssign, level);
              if (algorithm == JKAlgorithm::kDirect) {
                EXPECT_EQ(SplitRkbTasks(workspace, input, output, level),
                          full.integral_batches);
              } else {
                EXPECT_THROW(workspace.DirectTaskCount(level), ArrayError);
              }
              for (std::size_t i = 0; i < actual.Size(); ++i) {
                EXPECT_NEAR(std::abs(actual.Span()[i] - expected.Span()[i]), 0,
                            2e-12);
              }
              GetJKInto(workspace, input, output, true, false,
                        GtoWrite::kAccumulate, level);
              GetJKInto(workspace, input, output, false, true,
                        GtoWrite::kAccumulate, level);
              for (std::size_t i = 0; i < actual.Size(); ++i) {
                EXPECT_NEAR(
                    std::abs(actual.Span()[i] - 2. * expected.Span()[i]), 0,
                    4e-12);
              }
            }
            EXPECT_EQ(tracked.Stats().allocations, allocations);
            std::ranges::fill(actual.Span(), C{71});
            EXPECT_THROW(GetJKInto(workspace, input, output, false, false,
                                   GtoWrite::kAssign,
                                   static_cast<DiracCoulombLevel>(255)),
                         ArrayError);
            GetJKInto(workspace, input, output, false, false, GtoWrite::kAssign,
                      DiracCoulombLevel::kLLLL);

            auto bad = input;
            bad[1].frame.small_component_scale *= 2;
            EXPECT_THROW(GetJKInto(workspace, bad, output), ArrayError);
            bad = input;
            bad[1].matrix =
                NDArray<const C, 2>(actual.Span().first(n * n), {n, n});
            EXPECT_THROW(GetJKInto(workspace, bad, output), ArrayError);
            auto bad_output = output;
            bad_output[1].k = output[0].j;
            EXPECT_THROW(GetJKInto(workspace, input, bad_output), ArrayError);
            for (auto value : actual.Span()) {
              EXPECT_EQ(value, C{71});
            }
            BudgetAllocator empty(allocator, 0);
            EXPECT_THROW(RkbJKWorkspace(plan, 1, empty.GetAllocator()),
                         std::bad_alloc);
            EXPECT_EQ(empty.Stats().live_bytes, 0);
          }
          EXPECT_EQ(tracked.Stats().live_bytes, 0);
        }
      }
    }
  }
  // One-body RKB convention independently from four native spinor matrices.
  auto one_body = GtoAllocate<C>(allocator, 4 * n * n);
  NDArray<C, 2> overlap(one_body.Span().subspan(0, n * n), {n, n});
  NDArray<C, 2> hcore(one_body.Span().subspan(n * n, n * n), {n, n});
  NDArray<C, 2> expected_s(one_body.Span().subspan(2 * n * n, n * n), {n, n});
  NDArray<C, 2> expected_h(one_body.Span().subspan(3 * n * n, n * n), {n, n});
  request.op = GtoOperator::kOverlap;
  const auto rkb_frame = RkbOneBodyInto(molecule.View(), request, {}, overlap,
                                        hcore, allocator, context);
  EXPECT_EQ(rkb_frame.layout, AOFrameLayout::kRkb);
  EXPECT_NE(rkb_frame, MakeAOFrame(molecule.View(), AoRepresentation::kSpinor,
                                   AOFrameLayout::kRkb, 1. / 137.03599967994));
  const auto c2 = 1. / (4 * 137.03599967994 * 137.03599967994);
  NDArray<C, 2> matrix(raw.Span(), {m, m});
  for (auto op : {GtoOperator::kOverlap, GtoOperator::kSmallOverlap,
                  GtoOperator::kNuclear, GtoOperator::kSmallNuclear}) {
    auto raw_request = request;
    raw_request.op = op;
    GtoPlan raw_plan(raw_request, molecule.View(), GtoSymmetry::kS1, allocator);
    raw_plan.Into(molecule.View(), matrix.AsDynamic(), allocator, context);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < m; ++j) {
        const auto value = matrix.At({i, j});
        if (op == GtoOperator::kOverlap) {
          expected_s.At({i, j}) = value;
        } else if (op == GtoOperator::kSmallOverlap) {
          expected_s.At({m + i, m + j}) = c2 * value;
          expected_h.At({i, m + j}) = expected_h.At({m + i, j}) = .5 * value;
          expected_h.At({m + i, m + j}) = -.5 * value;
        } else if (op == GtoOperator::kNuclear) {
          expected_h.At({i, j}) = value;
        } else {
          expected_h.At({m + i, m + j}) += c2 * value;
        }
      }
    }
  }
  for (std::size_t i = 0; i < n * n; ++i) {
    EXPECT_NEAR(std::abs(overlap.data()[i] - expected_s.data()[i]), 0, 1e-13);
    EXPECT_NEAR(std::abs(hcore.data()[i] - expected_h.data()[i]), 0, 1e-13);
  }
  FillInto(overlap, C{71});
  FillInto(hcore, C{83});
  EXPECT_THROW(RkbOneBodyInto(molecule.View(), request, {}, overlap, hcore,
                              allocator, context, 1),
               ArrayError);
  EXPECT_THROW(RkbOneBodyInto(molecule.View(), request, {}, overlap, overlap,
                              allocator, context),
               ArrayError);
  BudgetAllocator insufficient(allocator, m * m * sizeof(C) + 1);
  EXPECT_THROW(RkbOneBodyInto(molecule.View(), request, {}, overlap, hcore,
                              insufficient.GetAllocator(), context),
               std::bad_alloc);
  EXPECT_EQ(insufficient.Stats().live_bytes, 0);
  EXPECT_EQ(overlap.At({0, 0}), C{71});
  EXPECT_EQ(hcore.At({0, 0}), C{83});
  request.op = GtoOperator::kCoulomb;
  EXPECT_THROW((DiracOptions{0}.SmallScale()), ArrayError);
  EXPECT_THROW((DiracOptions{std::numeric_limits<double>::max()}.SmallScale()),
               ArrayError);
  EXPECT_THROW((RkbJKPlan(molecule.View(), request, JKAlgorithm::kInCore, {},
                          allocator, context, 1)),
               ArrayError);
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc

namespace autoqc {
TEST(JK, SpinFreeRkbCapabilityDoesNotSelectOtherBackendsOrLayouts) {
  auto basis = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                      "scalar RKB", SystemAllocator());
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      SystemAllocator(), 32);
  const std::array inputs{molecule.View()};
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  const auto check = [&](GtoOperator op) {
    EXPECT_EQ(GtoRank(op), 4U);
    request.op = op;
    EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kNative);
    for (auto representation :
         {AoRepresentation::kCartesian, AoRepresentation::kSpherical}) {
      request.representation = representation;
      EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
    }
    request.representation = AoRepresentation::kSpinor;
    for (auto backend :
         {GtoBackend::kMd, GtoBackend::kLibint2, GtoBackend::kLibintx}) {
      request.backend = backend;
      EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kUnsupported);
    }
    request.backend = GtoBackend::kLibcint;
  };
  check(GtoOperator::kScalarCoulombSSLL);
  check(GtoOperator::kScalarCoulombSSSS);
  request.op = GtoOperator::kCoulomb;
  BudgetAllocator budget(SystemAllocator());
  const auto allocations = budget.Stats().allocations;
  EXPECT_THROW((RkbJKPlan(molecule.View(), request, JKAlgorithm::kDirect, {},
                          budget.GetAllocator(), context, 32'000'000,
                          static_cast<RkbCoulomb>(255))),
               ArrayError);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  context.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

namespace autoqc {
TEST(JK, CompiledRkbHamiltonianPreparesFixedPhysicalTerms) {
  using DC = RkbHamiltonian<>;
  using DG =
      RkbHamiltonian<DiracOptions{137.03599967994, DiracInteraction::kGaunt}>;
  using DB =
      RkbHamiltonian<DiracOptions{137.03599967994, DiracInteraction::kBreit}>;
  using NoSSSS =
      RkbHamiltonian<DiracOptions{200., DiracInteraction::kBreit, false},
                     RkbCoulomb::kSpinFree>;
  static_assert(DC::kTerms.kernels == 3 && DC::kTerms.count == 4);
  static_assert(DG::kTerms.kernels == 7 && DB::kTerms.count == 8);
  static_assert(DG::kTerms.terms[4].factor < 0 &&
                DB::kTerms.terms[4].factor > 0);
  static_assert(NoSSSS::kTerms.kernels == 6 && NoSSSS::kTerms.count == 7);
  static_assert(NoSSSS::kTerms.operators[1] == GtoOperator::kScalarCoulombSSLL);
  static_assert(NoSSSS::kTerms.operators[2] == GtoOperator::kBreitLSLS);
  static_assert(NoSSSS::kTerms.terms[2].order ==
                JKIntegralOrder::kPairExchange);
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.5 1\nEND",
                                       "compiled RKB", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole mol(assignments, bases, centers, 0, LengthUnit::kBohr, allocator);
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const auto check = [&]<class Physical>(Physical physics) {
    const RkbJKPlan plan(mol.View(), request, JKAlgorithm::kDirect, physics,
                         allocator, context);
    EXPECT_EQ(plan.KernelCount(), Physical::kTerms.kernels);
    EXPECT_EQ(plan.TermCount(), Physical::kTerms.count);
    EXPECT_DOUBLE_EQ(plan.Frame().small_component_scale,
                     .5 / Physical::kOptions.light_speed);
    for (std::size_t i = 0; i < plan.KernelCount(); ++i) {
      EXPECT_EQ(plan.Kernel(i).Integrals().Request().op,
                Physical::kTerms.operators[i]);
    }
    EXPECT_THROW(plan.Contraction(plan.TermCount()), ArrayError);
  };
  check(DC{});
  check(DG{});
  check(DB{});
  check(NoSSSS{});
  context.Close();
  runtime.Shutdown();
}

TEST(JK, NativeSpinorMOTransformMatchesIndependentFourIndexSum) {
  using C = std::complex<double>;
  const auto allocator = SystemAllocator();
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.5 1\nHe S\n1.2 1\nEND", "spinor MO", allocator);
  ASSERT_TRUE(parsed);
  const std::array bases{parsed.Value().View()};
  const std::array assignments{CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0}};
  const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                      allocator);
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const auto n = molecule.NumAOs(AoRepresentation::kSpinor);
  constexpr std::size_t kActive = 3;
  auto raw = GtoAllocate<C>(allocator, n * n * n * n);
  auto coeff = GtoAllocate<C>(allocator, n * kActive);
  const NDArray<C, 4> eri(raw.Span(), {n, n, n, n});
  const NDArray<C, 2> c(coeff.Span(), {n, kActive});
  const GtoPlan raw_plan(request, molecule.View(), GtoSymmetry::kS1, allocator);
  raw_plan.Into(molecule.View(), eri.AsDynamic(), allocator, context);
  for (std::size_t i = 0; i < coeff.Size(); ++i) {
    coeff.Span()[i] = C{std::sin(static_cast<double>(i + 1)),
                        std::cos(static_cast<double>(i + 2))} /
                      static_cast<double>(n);
  }
  std::array<C, 81> expected{}, actual{};
  for (std::size_t p = 0; p < kActive; ++p) {
    for (std::size_t q = 0; q < kActive; ++q) {
      for (std::size_t r = 0; r < kActive; ++r) {
        for (std::size_t t = 0; t < kActive; ++t) {
          C value{};
          for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              for (std::size_t k = 0; k < n; ++k) {
                for (std::size_t l = 0; l < n; ++l) {
                  value += std::conj(c.At({i, p})) * c.At({j, q}) *
                           std::conj(c.At({k, r})) * c.At({l, t}) *
                           eri.At({i, j, k, l});
                }
              }
            }
          }
          expected[((p * kActive + q) * kActive + r) * kActive + t] = value;
        }
      }
    }
  }
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    BudgetAllocator tracked(allocator);
    {
      const JKPlan<C> plan(molecule.View(), request, algorithm,
                           GtoSymmetry::kS1, tracked.GetAllocator(), context);
      SpinorMOIntegralWorkspace workspace(plan, kActive, 4,
                                          tracked.GetAllocator());
      EXPECT_EQ(plan.ControlledBytes() + workspace.ControlledBytes(),
                tracked.Stats().live_bytes);
      EXPECT_LE(workspace.AdmittedBytes(), plan.Limit());
      const auto allocations = tracked.Stats().allocations;
      const NDArray<C, 4> output(actual, {kActive, kActive, kActive, kActive});
      for (int repeat = 0; repeat < 2; ++repeat) {
        const auto report = workspace.Into(plan.Frame(), c.AsConst(), output);
        EXPECT_EQ(report.integral_batches, algorithm == JKAlgorithm::kDirect
                                               ? plan.Integrals().Size()
                                               : 0);
        for (std::size_t i = 0; i < actual.size(); ++i) {
          EXPECT_NEAR(std::abs(actual[i] - expected[i]), 0, 2e-13);
        }
      }
      auto bad_frame = plan.Frame();
      bad_frame.layout = AOFrameLayout::kRkb;
      const auto saved = actual;
      EXPECT_THROW(workspace.Into(bad_frame, c.AsConst(), output), ArrayError);
      EXPECT_EQ(actual, saved);
      EXPECT_EQ(tracked.Stats().allocations, allocations);
    }
    EXPECT_EQ(tracked.Stats().live_bytes, 0);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(JK, X2CCorrNormalOrderingMatchesFermionOperators) {
  using C = std::complex<double>;
  std::array<C, 256> four{}, nr{}, dg{};
  std::array<C, 16> d{}, dh{};
  const NDArray<C, 4> g4(four, {4, 4, 4, 4}), gnr(nr, {4, 4, 4, 4}),
      delta(dg, {4, 4, 4, 4});
  const NDArray<C, 2> density(d, {4, 4}), one(dh, {4, 4});
  // Hermitian factors produce complex pair-exchange integrals, without s8.
  for (std::size_t p = 0; p < 4; ++p) {
    for (std::size_t q = 0; q < 4; ++q) {
      for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t t = 0; t < 4; ++t) {
          C value{};
          for (std::size_t k = 1; k <= 3; ++k) {
            const auto factor = [k](std::size_t i, std::size_t j) {
              return C{
                  std::sin(static_cast<double>((i + j + 1) * k)),
                  std::sin((static_cast<double>(i) - static_cast<double>(j)) *
                           static_cast<double>(k))};
            };
            value += factor(p, q) * factor(r, t);
          }
          g4.At({p, q, r, t}) = value;
          gnr.At({p, q, r, t}) = .7 * value;
        }
      }
    }
  }
  const auto x = std::sqrt(.5);
  const std::array<C, 4> v{C{x}, C{}, C{0, x}, C{}}, w{C{}, C{x}, C{}, C{x}},
      vb{C{x}, C{}, C{0, -x}, C{}}, wb{C{}, C{x}, C{}, C{-x}};
  for (std::size_t p = 0; p < 4; ++p) {
    for (std::size_t q = 0; q < 4; ++q) {
      density.At({p, q}) = v[p] * std::conj(v[q]) + w[p] * std::conj(w[q]);
    }
  }
  const auto constant = X2CCorrNormalOrderInto(g4.AsConst(), gnr.AsConst(),
                                               density.AsConst(), delta, one);
  // Full Fock-space operator, independently applying creation/annihilation.
  std::array<C, 256> operator_matrix{}, two_body{};
  const auto apply = [](unsigned& state, unsigned orbital, bool create) {
    const auto bit = 1U << orbital;
    if (((state & bit) != 0) == create) {
      return 0;
    }
    const auto sign = std::popcount(state & (bit - 1U)) % 2 ? -1 : 1;
    state ^= bit;
    return sign;
  };
  for (unsigned ket = 0; ket < 16; ++ket) {
    operator_matrix[16 * ket + ket] = constant;
    for (unsigned p = 0; p < 4; ++p) {
      for (unsigned q = 0; q < 4; ++q) {
        auto bra = ket;
        auto sign = apply(bra, q, false);
        sign *= apply(bra, p, true);
        operator_matrix[16 * bra + ket] +=
            static_cast<double>(sign) * one.At({p, q});
        for (unsigned r = 0; r < 4; ++r) {
          for (unsigned t = 0; t < 4; ++t) {
            bra = ket;
            sign = apply(bra, q, false);
            sign *= apply(bra, t, false);
            sign *= apply(bra, r, true);
            sign *= apply(bra, p, true);
            const auto value = .5 * static_cast<double>(sign) *
                               (g4.At({p, q, r, t}) - gnr.At({p, q, r, t}));
            operator_matrix[16 * bra + ket] += value;
            two_body[16 * bra + ket] += value;
          }
        }
      }
    }
  }
  const auto determinant = [](const auto& a, const auto& b) {
    std::array<C, 16> state{};
    for (unsigned i = 0; i < 4; ++i) {
      for (unsigned j = i + 1; j < 4; ++j) {
        state[(1U << i) | (1U << j)] = a[i] * b[j] - a[j] * b[i];
      }
    }
    return state;
  };
  const auto ref = determinant(v, w);
  const auto element = [](const auto& bra, const auto& op, const auto& ket) {
    C value{};
    for (std::size_t i = 0; i < 16; ++i) {
      for (std::size_t j = 0; j < 16; ++j) {
        value += std::conj(bra[i]) * op[16 * i + j] * ket[j];
      }
    }
    return value;
  };
  EXPECT_NEAR(std::abs(element(ref, two_body, ref) - constant), 0, 2e-13);
  for (const auto& bra : {ref, determinant(vb, w), determinant(wb, w),
                          determinant(v, vb), determinant(v, wb)}) {
    EXPECT_NEAR(std::abs(element(bra, operator_matrix, ref)), 0, 2e-13);
  }
  EXPECT_GT(std::abs(element(determinant(vb, wb), operator_matrix, ref)), 1e-4);
  for (std::size_t i = 0; i < dg.size(); ++i) {
    EXPECT_NEAR(std::abs(dg[i] - .3 * four[i]), 0, 1e-14);
  }
  const auto saved_g = dg;
  const auto saved_h = dh;
  const NDArray<C, 4> reversed(dg, {4, 4, 4, 4}, {64, 16, 4, -1}, 3);
  const auto transposed = one.TransposeView({1, 0});
  EXPECT_NEAR(X2CCorrNormalOrderInto(
                  g4.AsConst().Conjugate(), gnr.AsConst().Conjugate(),
                  density.AsConst().Conjugate(), reversed, transposed),
              constant, 2e-13);
  for (std::size_t i = 0; i < dg.size(); ++i) {
    EXPECT_NEAR(std::abs(reversed.Read(reversed.LinearOffset(i)) -
                         std::conj(saved_g[i])),
                0, 1e-14);
  }
  for (std::size_t i = 0; i < dh.size(); ++i) {
    EXPECT_NEAR(std::abs(transposed.Read(transposed.LinearOffset(i)) -
                         std::conj(saved_h[i])),
                0, 1e-14);
  }
  dg = saved_g;
  dh = saved_h;
  density.At({0, 1}) += C{0, 1};
  EXPECT_THROW(X2CCorrNormalOrderInto(g4.AsConst(), gnr.AsConst(),
                                      density.AsConst(), delta, one),
               ArrayError);
  density.At({0, 1}) -= C{0, 1};
  EXPECT_EQ(dg, saved_g);
  EXPECT_EQ(dh, saved_h);

  g4.At({0, 1, 2, 3}) += C{1, 0};
  EXPECT_THROW(X2CCorrNormalOrderInto(g4.AsConst(), gnr.AsConst(),
                                      density.AsConst(), delta, one),
               ArrayError);
  EXPECT_EQ(dg, saved_g);
  EXPECT_EQ(dh, saved_h);
  g4.At({0, 1, 2, 3}) -= C{1, 0};
  EXPECT_THROW(X2CCorrNormalOrderInto(g4.AsConst(), gnr.AsConst(),
                                      density.AsConst(), g4, one),
               ArrayError);
  FillInto(density, C{});
  EXPECT_DOUBLE_EQ(X2CCorrNormalOrderInto(g4.AsConst(), gnr.AsConst(),
                                          density.AsConst(), delta, one),
                   0);
  for (const auto value : dh) {
    EXPECT_EQ(value, C{});
  }
  EXPECT_DOUBLE_EQ(X2CCorrNormalOrderInto(NDArray<const C, 4>({}, {0, 0, 0, 0}),
                                          NDArray<const C, 4>({}, {0, 0, 0, 0}),
                                          NDArray<const C, 2>({}, {0, 0}),
                                          NDArray<C, 4>({}, {0, 0, 0, 0}),
                                          NDArray<C, 2>({}, {0, 0})),
                   0);
}

// Fail exactly the optional product-spin values buffer; fallback must stay on
// the supplied resource and release the partially prepared control block.
struct PauliAllocationFailure {
  Allocator upstream;
  std::size_t bytes;
  std::size_t failures = 0;
  static const Allocator::VTable kTable;
};
inline const Allocator::VTable PauliAllocationFailure::kTable{
    [](void* p, std::size_t bytes, std::size_t alignment) noexcept -> void* {
      auto& self = *static_cast<PauliAllocationFailure*>(p);
      if (bytes == self.bytes && self.failures == 0) {
        ++self.failures;
        return nullptr;
      }
      auto result = self.upstream.AllocBytes(bytes, alignment);
      return result ? result.Value().data() : nullptr;
    },
    [](void*, void*, std::size_t, std::size_t, std::size_t) noexcept {
      return false;
    },
    [](void*, void*, std::size_t, std::size_t, std::size_t) noexcept -> void* {
      return nullptr;
    },
    [](void* p, void* memory, std::size_t bytes,
       std::size_t alignment) noexcept {
      static_cast<PauliAllocationFailure*>(p)->upstream.FreeBytes(
          {static_cast<std::byte*>(memory), bytes}, alignment);
    }};
static void CheckPublicPauli(bool spd, bool cache = false) {
  using C = std::complex<double>;
  const auto allocator = SystemAllocator();
  auto basis = BasisData::ParseNwchem(
      spd ? "BASIS SPHERICAL\nHe S\n.8 1\nHe P\n.7 1\nHe D\n.5 1\nEND"
          : "BASIS SPHERICAL\nHe S\n.8 .7 .2\n.2 .3 .9\nHe P\n.7 .6 .2\n.15 .4 "
            ".8\nEND",
      "probe", allocator);
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{.3, -.2, 1.7}, 2, NuclearModel::kPoint, 0}};
  const Mole mol(assignments, bases, centers, 0, LengthUnit::kBohr, allocator,
                 512);
  const std::array inputs{mol.View()};
  for (auto op : {GtoOperator::kCoulombSSLL, GtoOperator::kCoulombSSSS}) {
    GtoRequest request{GtoBackend::kLibcint, op, AoRepresentation::kSpherical};
    request.components = op == GtoOperator::kCoulombSSLL ? 4 : 16;
    EXPECT_EQ(QueryGto(request, inputs).support, GtoSupport::kNative);
    auto bad = request;
    bad.components = 1;
    EXPECT_EQ(QueryGto(bad, inputs).support, GtoSupport::kUnsupported);
    bad = request;
    bad.representation = AoRepresentation::kCartesian;
    EXPECT_EQ(QueryGto(bad, inputs).support, GtoSupport::kUnsupported);
    bad = request;
    bad.backend = GtoBackend::kMd;
    EXPECT_EQ(QueryGto(bad, inputs).support, GtoSupport::kUnsupported);
  }
  Runtime runtime;
  for (int threads : {1, 4}) {
#ifndef _OPENMP
    if (threads > 1) {
      continue;
    }
#endif
    ExecutionPolicy policy;
    policy.max_threads = threads;
    policy.mode =
        threads == 1 ? ExecutionMode::kSerial : ExecutionMode::kOuterParallel;
    ExecutionContext context(runtime, policy);
    for (double light_speed : {.5, 137.03599967994}) {
      GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                         AoRepresentation::kSpinor};
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      const DiracOptions options{.light_speed = light_speed,
                                 .with_ssss = !(spd && light_speed > 1.)};
      const RkbJKPlan reference(mol.View(), request, JKAlgorithm::kInCore,
                                options, allocator, context,
                                mol.MaxMemoryBytes());
      RkbJKWorkspace oracle(reference, 1, allocator, {}, &context);
      const RkbJKPlan plan(mol.View(), request, JKAlgorithm::kDirect, options,
                           allocator, context, mol.MaxMemoryBytes());
      const auto n = plan.Frame().dimension, square = n * n;
      auto storage = GtoAllocate<C>(allocator, 5 * square);
      const NDArray<C, 2> density(storage.Span().first(square), {n, n});
      const auto stride = static_cast<std::ptrdiff_t>(n);
      // Writable outputs also exercise non-contiguous and reversed axes.
      const std::array out{JKOutput<C>{
          {storage.Span().subspan(square, square), {n, n}, {1, stride}},
          {storage.Span().subspan(2 * square, square),
           {n, n},
           {-stride, 1},
           (n - 1) * n}}};
      const std::array ref{
          JKOutput<C>{{storage.Span().subspan(3 * square, square), {n, n}},
                      {storage.Span().subspan(4 * square, square), {n, n}}}};
      BudgetAllocator tracked(allocator);
      {
        PauliAllocationFailure failure{tracked.GetAllocator(), 0};
        RkbJKWorkspace candidate(
            plan, 1,
            cache ? Allocator(&failure, PauliAllocationFailure::kTable)
                  : tracked.GetAllocator(),
            {}, &context);
        if (cache) {
          EXPECT_THROW(oracle.CacheSSSS(), ArrayError);
          const auto original = tracked.Stats().live_bytes;
          if (options.with_ssss) {
            EXPECT_THROW(candidate.CacheSSSS(0), ArrayError);
            EXPECT_EQ(tracked.Stats().live_bytes, original);
            std::size_t prefix = 0, cells = 0;
            const auto loc = mol.View().layout.ao_loc[1];
            for (std::size_t i = 0; i + 1 < loc.size(); ++i) {
              for (std::size_t j = 0; j <= i; ++j) {
                const auto w = (loc[i + 1] - loc[i]) * (loc[j + 1] - loc[j]);
                prefix += w;
                cells += w * prefix;
              }
            }
            failure.bytes = cells * 128;
            EXPECT_THROW(candidate.CacheSSSS(), std::bad_alloc);
            EXPECT_EQ(failure.failures, 1);
            EXPECT_EQ(tracked.Stats().live_bytes, original);
            const auto bytes = candidate.CacheSSSS();
            EXPECT_EQ(tracked.Stats().live_bytes, original + bytes);
            const auto allocations = tracked.Stats().allocations;
            EXPECT_EQ(candidate.CacheSSSS(), bytes);
            EXPECT_EQ(tracked.Stats().allocations, allocations);
          } else {
            EXPECT_THROW(candidate.CacheSSSS(), ArrayError);
            EXPECT_EQ(tracked.Stats().live_bytes, original);
          }
        }
        EXPECT_GT(candidate.ExternalPayloadBytes(),
                  RkbJKWorkspace::ExternalPayloadBytes(plan));
        EXPECT_LE(candidate.AdmittedBytes(), plan.Limit());
        EXPECT_EQ(candidate.ControlledBytes(), tracked.Stats().live_bytes);
        const auto allocations = tracked.Stats().allocations;
        const auto verify = [&](double factor) {
          double maximum = 0, norm = 0, reference_norm = 0;
          for (std::size_t part = 0; part < 2; ++part) {
            const auto actual = part ? out[0].k : out[0].j;
            const auto expected = part ? ref[0].k : ref[0].j;
            for (std::size_t p = 0; p < n; ++p) {
              for (std::size_t q = 0; q < n; ++q) {
                const auto error =
                    std::abs(actual.At({p, q}) / factor - expected.At({p, q}));
                maximum = std::max(maximum, error);
                norm += error * error;
                reference_norm += std::norm(expected.At({p, q}));
              }
            }
          }
          const auto normalized =
              std::sqrt(norm) / std::max(1., std::sqrt(reference_norm));
          EXPECT_LT(maximum, 1e-9);
          EXPECT_LT(normalized, 5e-12);
        };
        for (int kind = 0; kind < 3; ++kind) {
          const auto value = [](std::size_t p, std::size_t q) {
            return C{std::sin(.7 * double(2 * p + 3 * q + 1)),
                     std::cos(.3 * double(5 * p + q + 2))};
          };
          for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = 0; q < n; ++q) {
              const auto a = value(p, q), b = std::conj(value(q, p));
              density.At({p, q}) =
                  kind == 0 ? a : (a + (kind == 1 ? b : -b)) * .5;
            }
          }
          auto view = density.AsConst();
          if (kind == 0) {
            view = NDArray<const C, 2>(density.Storage(), {n, n}, {-stride, 1},
                                       (n - 1) * n)
                       .Conjugate();
          }
          const std::array input{DensityView<C>{plan.Frame(), view}};
          for (auto level : {DiracCoulombLevel::kLLLL, DiracCoulombLevel::kSSLL,
                             DiracCoulombLevel::kSSSS}) {
            oracle.Compute(input, ref, true, true, GtoWrite::kAssign, level);
            FillInto(out[0].j, C{std::numeric_limits<double>::quiet_NaN()});
            FillInto(out[0].k, C{std::numeric_limits<double>::quiet_NaN()});
            const auto full = candidate.Compute(input, out, true, true,
                                                GtoWrite::kAssign, level);
            if (kind == 0 && threads == 1) {
              EXPECT_EQ(SplitRkbTasks(candidate, input, out, level),
                        full.integral_batches);
            }
            verify(1);
            const std::array only_j{JKOutput<C>{out[0].j, {}}};
            const std::array only_k{JKOutput<C>{{}, out[0].k}};
            candidate.Compute(input, only_j, true, false, GtoWrite::kAccumulate,
                              level);
            candidate.Compute(input, only_k, false, true, GtoWrite::kAccumulate,
                              level);
            verify(2);
          }
          auto bad = input;
          bad[0].frame.identity[0] ^= 1;
          FillInto(out[0].j, C{71});
          FillInto(out[0].k, C{71});
          EXPECT_THROW(candidate.Compute(bad, out), ArrayError);
          bad = input;
          bad[0].matrix = out[0].j.AsConst();
          EXPECT_THROW(candidate.Compute(bad, out), ArrayError);
          auto alias = out;
          alias[0].k = alias[0].j;
          EXPECT_THROW(candidate.Compute(input, alias), ArrayError);
          EXPECT_THROW(
              candidate.Compute(input, out, false, false, GtoWrite::kAssign,
                                static_cast<DiracCoulombLevel>(255)),
              ArrayError);
          for (auto item : storage.Span().subspan(square, 2 * square)) {
            EXPECT_EQ(item, C{71});
          }
        }
        // Public raw integral visitor retains native spinor ordering after
        // Compute.
        double maximum = 0;
        const auto report = candidate.ForEachIntegralBlock(
            [&](std::size_t kernel, const auto& first, auto block) {
              const auto expected = reference.Kernel(kernel).IntegralView();
              const auto shape = block.shape();
              for (std::size_t i = 0; i < shape[0]; ++i) {
                for (std::size_t j = 0; j < shape[1]; ++j) {
                  for (std::size_t k = 0; k < shape[2]; ++k) {
                    for (std::size_t l = 0; l < shape[3]; ++l) {
                      const std::array index{first[0] + i, first[1] + j,
                                             first[2] + k, first[3] + l};
                      maximum =
                          std::max(maximum, std::abs(block.At({i, j, k, l}) -
                                                     expected.Read(index)));
                    }
                  }
                }
              }
            });
        EXPECT_LT(maximum, 1e-12);
        EXPECT_EQ(report.integral_batches,
                  plan.KernelCount() * plan.Kernel(0).Integrals().Size());
        EXPECT_EQ(tracked.Stats().allocations, allocations);
      }
      EXPECT_EQ(tracked.Stats().live_bytes, 0);
      if (!spd && threads == 1 && light_speed == .5) {
        BudgetAllocator released(allocator);
        PauliAllocationFailure failure{released.GetAllocator(),
                                       (2 * square + square / 2) * sizeof(C)};
        {
          RkbJKWorkspace fallback(
              plan, 1, Allocator(&failure, PauliAllocationFailure::kTable), {},
              &context);
          EXPECT_EQ(failure.failures, 1U);
          EXPECT_EQ(fallback.ExternalPayloadBytes(),
                    RkbJKWorkspace::ExternalPayloadBytes(plan));
          const std::array input{
              DensityView<C>{plan.Frame(), density.AsConst()}};
          const auto allocations = released.Stats().allocations;
          oracle.Compute(input, ref);
          fallback.Compute(input, out);
          for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              EXPECT_NEAR(std::abs(out[0].j.At({i, j}) - ref[0].j.At({i, j})),
                          0., 1e-9);
              EXPECT_NEAR(std::abs(out[0].k.At({i, j}) - ref[0].k.At({i, j})),
                          0., 1e-9);
            }
          }
          EXPECT_EQ(released.Stats().allocations, allocations);
        }
        EXPECT_EQ(released.Stats().live_bytes, 0U);
        for (double coupling : {.7, 0.}) {
          const RkbJKPlan scaled_plan(
              mol.View(), request, JKAlgorithm::kDirect,
              RkbHamiltonian<DiracOptions{.light_speed = .5}>{}, allocator,
              context, mol.MaxMemoryBytes(), coupling);
          {
            RkbJKWorkspace scaled(scaled_plan, 1, released.GetAllocator(), {},
                                  &context);
            const std::array input{
                DensityView<C>{scaled_plan.Frame(), density.AsConst()}};
            oracle.Compute(input, ref);
            scaled.Compute(input, out);
            for (std::size_t i = 0; i < n; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                EXPECT_NEAR(std::abs(out[0].j.At({i, j}) -
                                     coupling * ref[0].j.At({i, j})),
                            0., 1e-9);
                EXPECT_NEAR(std::abs(out[0].k.At({i, j}) -
                                     coupling * ref[0].k.At({i, j})),
                            0., 1e-9);
              }
            }
          }
          EXPECT_EQ(released.Stats().live_bytes, 0U);
        }
        BudgetAllocator empty(allocator, 0);
        EXPECT_THROW(
            RkbJKWorkspace(plan, 1, empty.GetAllocator(), {}, &context),
            std::bad_alloc);
        EXPECT_EQ(empty.Stats().live_bytes, 0U);
        EXPECT_THROW(RkbJKWorkspace(plan, kMaxAllocation, empty.GetAllocator()),
                     ArrayError);
        EXPECT_EQ(empty.Stats().allocations, 0U);
      }
    }
    context.Close();
  }
  runtime.Shutdown();
}
TEST(JK, PauliRkbPublicSPDoubleContractAndFailure) {
  CheckPublicPauli(false);
}
TEST(JK, PauliRkbPublicSPDContractAndNativeVisitor) {
  CheckPublicPauli(true);
}
TEST(JK, ExplicitSSSSCacheSPDoubleMatchesNativeAndReleasesFailedPreparation) {
  CheckPublicPauli(false, true);
}
TEST(JK, ExplicitSSSSCacheSPDMatchesNativeAndRejectsDisabledSSSS) {
  CheckPublicPauli(true, true);
}
static void CheckS8Rows(std::size_t rhs, int threads) {
  const auto allocator = SystemAllocator();
  auto basis = BasisData::ParseNwchem("BASIS SPHERICAL\nHe S\n.7 1\nEND", "s",
                                      allocator);
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  constexpr std::size_t kN = 25, kSquare = kN * kN;
  const auto count = rhs * kSquare;
  std::array<CenterBasis, kN> assignments;
  std::ranges::fill(assignments, CenterBasis{2, 0});
  std::array<NuclearCenter, kN> centers;
  for (std::size_t i = 0; i < kN; ++i) {
    centers[i] = {
        {.8 * double(i), .3 * double(i % 3), .1}, 2, NuclearModel::kPoint, 0};
  }
  const Mole mol(assignments, bases, centers, 0, LengthUnit::kBohr, allocator,
                 64);
  Runtime runtime;
  ExecutionContext serial(runtime);
  ExecutionPolicy policy;
  policy.max_threads = std::max(1, threads);
  policy.mode =
      threads > 1 ? ExecutionMode::kOuterParallel : ExecutionMode::kSerial;
  ExecutionContext local(runtime, policy);
  auto* const context = threads ? &local : nullptr;
  BudgetAllocator budget(mol.GetAllocator(), mol.MaxMemoryBytes());
  {
    GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                       AoRepresentation::kSpherical);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const JKPlan<double> plan(mol.View(), request, JKAlgorithm::kInCore,
                              GtoSymmetry::kS8, budget.GetAllocator(), serial);
    JKWorkspace<double> work(plan, rhs, budget.GetAllocator(), {},
                             JKIntegralOrder::kNative, context);
    const auto caller_bytes = 3 * count * sizeof(double);
    const JKPlan<double> low(mol.View(), request, JKAlgorithm::kInCore,
                             GtoSymmetry::kS8, budget.GetAllocator(), serial,
                             work.PreparedBytes() + caller_bytes - 1);
    JKWorkspace<double> fallback(low, rhs, budget.GetAllocator(), {},
                                 JKIntegralOrder::kNative, context);
    EXPECT_EQ(work.ControlledBytes() - fallback.ControlledBytes(),
              std::max(1, threads) * 2 * count * sizeof(double));
    const GtoPlan full(request, mol.View(), GtoSymmetry::kS1,
                       budget.GetAllocator());
    auto raw = GtoAllocate<double>(budget.GetAllocator(), kSquare * kSquare);
    const NDArray<double, 4> eri(raw.Span(), {kN, kN, kN, kN});
    full.Into(mol.View(), eri.AsDynamic(), budget.GetAllocator(), serial);
    auto data = GtoAllocate<double>(budget.GetAllocator(), 18 * kSquare);
    const auto d = data.Span().first(count),
               expected = data.Span().subspan(count, 2 * count),
               actual = data.Span().subspan(3 * count, 2 * count),
               slow = data.Span().subspan(5 * count, 2 * count),
               saved = data.Span().subspan(7 * count, 2 * count);
    std::array<DensityView<double>, 2> input;
    std::array<JKOutput<double>, 2> output, slow_output;
    const auto allocations = budget.Stats().allocations;
    for (int phase = 0; phase < 3; ++phase) {
      for (std::size_t h = 0; h < rhs; ++h) {
        for (std::size_t i = 0; i < kN; ++i) {
          for (std::size_t j = 0; j < kN; ++j) {
            d[h * kSquare + i * kN + j] =
                std::sin(double((i + j) * (i + j) + std::min(i, j)) + .3 +
                         double(phase) + .37 * double(h)) +
                (phase == 1 && h == 1 ? .03 * (double(i) - double(j)) : 0.);
          }
        }
        input[h] = {plan.Frame(),
                    NDArray<const double, 2>(
                        d.subspan(h * kSquare, kSquare), {kN, kN},
                        {-static_cast<std::ptrdiff_t>(kN), -1}, kSquare - 1),
                    phase == 1 && h == 1 ? DensitySymmetry::kGeneral
                                         : DensitySymmetry::kHermitian};
        output[h] = {
            {actual.subspan(2 * h * kSquare, kSquare), {kN, kN}},
            {actual.subspan((2 * h + 1) * kSquare, kSquare), {kN, kN}}};
        slow_output[h] = {
            {slow.subspan(2 * h * kSquare, kSquare), {kN, kN}},
            {slow.subspan((2 * h + 1) * kSquare, kSquare), {kN, kN}}};
      }
      std::ranges::fill(expected, 0.);
      // Independent ordered dense domain; no production pair index helpers.
      for (std::size_t p = 0; p < kN; ++p) {
        for (std::size_t q = 0; q < kN; ++q) {
          for (std::size_t r = 0; r < kN; ++r) {
            for (std::size_t s = 0; s < kN; ++s) {
              for (std::size_t h = 0; h < rhs; ++h) {
                expected[2 * h * kSquare + p * kN + q] +=
                    eri.At({p, q, r, s}) * input[h].matrix.At({s, r});
                expected[(2 * h + 1) * kSquare + p * kN + s] +=
                    eri.At({p, q, r, s}) * input[h].matrix.At({q, r});
              }
            }
          }
        }
      }
      for (const auto enabled :
           {std::array{true, true}, std::array{true, false},
            std::array{false, true}, std::array{false, false}}) {
        std::ranges::fill(actual, 17.);
        std::ranges::fill(slow, 17.);
        for (int pass = 1; pass <= 2; ++pass) {
          const auto write =
              pass == 1 ? GtoWrite::kAssign : GtoWrite::kAccumulate;
          GetJKInto(work, std::span(input).first(rhs),
                    std::span(output).first(rhs), enabled[0], enabled[1],
                    write);
          if (pass == 1) {
            std::ranges::copy(actual, saved.begin());
            GetJKInto(work, std::span(input).first(rhs),
                      std::span(output).first(rhs), enabled[0], enabled[1]);
            EXPECT_TRUE(std::ranges::equal(actual, saved));
          }
          GetJKInto(fallback, std::span(input).first(rhs),
                    std::span(slow_output).first(rhs), enabled[0], enabled[1],
                    write);
          double max_abs = 0, error = 0, norm = 0;
          for (std::size_t i = 0; i < actual.size(); ++i) {
            const auto value =
                enabled[(i / kSquare) % 2] ? double(pass) * expected[i] : 17.;
            max_abs = std::max(max_abs, std::abs(actual[i] - value));
            error = std::hypot(error, actual[i] - value);
            norm = std::hypot(norm, value);
            EXPECT_LT(std::abs(slow[i] - value), 1e-10);
          }
          EXPECT_LT(max_abs, 1e-10);
          EXPECT_LT(error / std::max(norm, 1e-30), 1e-11);
        }
        const auto tasks = work.TaskCount();
        for (std::size_t owner = 0; owner < 3; ++owner) {
          const JKTaskRange selected{std::min(owner, tasks), tasks, 3};
          const auto write =
              owner == 0 ? GtoWrite::kAssign : GtoWrite::kAccumulate;
          work.Compute(std::span(input).first(rhs),
                       std::span(output).first(rhs), enabled[0], enabled[1],
                       write, selected);
          fallback.Compute(std::span(input).first(rhs),
                           std::span(slow_output).first(rhs), enabled[0],
                           enabled[1], write, selected);
        }
        for (std::size_t i = 0; i < actual.size(); ++i) {
          const auto value = enabled[(i / kSquare) % 2] ? expected[i] : 17.;
          EXPECT_NEAR(actual[i], value, 1e-10);
          EXPECT_NEAR(slow[i], value, 1e-10);
        }
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
    const JKPlan<double> insufficient(
        mol.View(), request, JKAlgorithm::kInCore, GtoSymmetry::kS8,
        budget.GetAllocator(), serial,
        fallback.PreparedBytes() + caller_bytes - 1);
    const auto before = budget.Stats().allocations;
    EXPECT_THROW((JKWorkspace<double>(insufficient, rhs, budget.GetAllocator(),
                                      {}, JKIntegralOrder::kNative, context)),
                 ArrayError);
    EXPECT_EQ(budget.Stats().allocations, before);
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0UZ);
  local.Close();
  serial.Close();
  runtime.Shutdown();
}

TEST(JK, S8RowsScratchFallbackAndRepeatMatchIndependentDenseDomain) {
  for (auto rhs : {1UZ, 2UZ}) {
    for (int threads : {0, 1, 4}) {
      SCOPED_TRACE(rhs);
      SCOPED_TRACE(threads);
      CheckS8Rows(rhs, threads);
    }
  }
}

}  // namespace autoqc
