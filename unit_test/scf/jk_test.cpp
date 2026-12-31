#include "scf/jk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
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
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

namespace autoqc {

static_assert([] {
  using enum DiracCoulombLevel;
  for (auto interaction : {DiracInteraction::kCoulomb, DiracInteraction::kGaunt,
                           DiracInteraction::kBreit}) {
    for (bool ssss : {true, false}) {
      const auto table = RkbTermTable::Make(
          {.interaction = interaction, .with_ssss = ssss}, RkbCoulomb::kFull);
      const auto mixed = table.Active(kSSLL);
      const auto magnetic = interaction != DiracInteraction::kCoulomb;
      if (table.Active(kLLLL).size() != 1 ||
          table.Active(kSSSS).size() != 3UZ + ssss + 4UZ * magnetic ||
          mixed.size() !=
              (magnetic && (!ssss || interaction == DiracInteraction::kGaunt)
                   ? 7UZ
                   : 3UZ)) {
        return false;
      }
      for (auto i = 0UZ; i < mixed.size(); ++i) {
        if (mixed[i] != i + (ssss && i >= 3)) {
          return false;
        }
      }
    }
  }
  return true;
}());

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
    density[i] = .07 * as<double>(i + 1);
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
    RecordProperty("prepared_bytes", as<int>(workspace.PreparedBytes()));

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
      SCOPED_TRACE(as<int>(op));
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
          d.Span()[i] = std::sin(as<double>(i + 1));
        } else {
          d.Span()[i] = {std::sin(as<double>(i + 1)),
                         std::cos(as<double>(2 * i + 1))};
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
          DensityView<T>{frame,
                         NDArray<const T, 2>(d.Span().first(n * n), {n, n},
                                             {-as<std::ptrdiff_t>(n), 1},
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
          SCOPED_TRACE(as<int>(representation));
          SCOPED_TRACE(as<int>(algorithm));
          SCOPED_TRACE(as<int>(storage));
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
                            {-as<std::ptrdiff_t>(n), 1}, (n - 1) * n);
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
      if constexpr (std::same_as<A, double> && std::same_as<T, double>) {
        const auto pairs = PairCount(n, PairKind::kSymmetric);
        const GtoPlan pair_plan(request, molecule.View(), GtoSymmetry::kS4,
                                allocator);
        auto pair_values = GtoAllocate<double>(allocator, pairs * pairs);
        const NDArray<double, 2> pair_matrix(pair_values.Span(),
                                             {pairs, pairs});
        pair_plan.Into(molecule.View(), pair_matrix.AsDynamic(), allocator,
                       context);
        const std::span<const double> borrowed = pair_values.Span();
        const auto prepare = [&](std::span<const double> data) {
          return JKPlan<double>(molecule.View(), request, JKAlgorithm::kInCore,
                                GtoSymmetry::kS4, allocator, context,
                                kMaxAllocation, data);
        };
        EXPECT_THROW((void)prepare(borrowed.first(borrowed.size() - 1)),
                     ArrayError);
        const auto plan = prepare(borrowed);
        EXPECT_EQ(plan.PayloadBytes(), 0U);
        const auto view = plan.IntegralView();
        EXPECT_EQ(view.Payload().data(), borrowed.data());
        JKWorkspace<double> work(plan, 2, allocator);
        auto overlap = outputs;
        overlap[0].j = {pair_values.Span().first(n * n), {n, n}};
        EXPECT_THROW(GetJKInto(work, std::span(inputs), std::span(overlap)),
                     ArrayError);
        GetJKInto(work, std::span(inputs), std::span(outputs));
        for (auto i = 0UZ; i < actual.Size(); ++i) {
          EXPECT_NEAR(actual.Span()[i], expected.Span()[i], 2e-11);
        }
        for (auto owner = 0UZ; owner < 3; ++owner) {
          work.Compute(inputs, outputs, true, true,
                       owner == 0 ? GtoWrite::kAssign : GtoWrite::kAccumulate,
                       JKTaskRange{owner, work.TaskCount(), 3});
        }
        for (auto i = 0UZ; i < actual.Size(); ++i) {
          EXPECT_NEAR(actual.Span()[i], expected.Span()[i], 2e-11);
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

TEST(JK, NativeSpinorTransformScalesActiveAndFrozenCoulomb) {
  using C = std::complex<double>;
  const auto molecule =
      Mole::Create().Atom("He", 0., 0., 0.).Basis("sto-3g").Build();
  const auto allocator = molecule.GetAllocator();
  const auto frame = MakeAOFrame(molecule.View(), AoRepresentation::kSpinor);
  constexpr std::size_t n = 2;
  ASSERT_EQ(frame.dimension, n);
  std::array<C, n * n> c_mem{1., 0., 0., 1.}, d_mem{1., 0., 0., 1.},
      h_mem{-1., C(.1, .2), C(.1, -.2), -.9}, h_eff_mem{}, h_ref_mem{};
  std::array<C, n * n * n * n> g_mem{}, g_ref_mem{};
  const NDArray<const C, 2> c(c_mem, {n, n}), h(h_mem, {n, n});
  const DensityView<C> core{frame, NDArray<const C, 2>(d_mem, {n, n}),
                            DensitySymmetry::kHermitian};
  const NDArray<C, 2> h_eff(h_eff_mem, {n, n}), h_ref(h_ref_mem, {n, n});
  const NDArray<C, 4> g(g_mem, {n, n, n, n}), g_ref(g_ref_mem, {n, n, n, n});
  Runtime runtime;
  ExecutionContext context(runtime);
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                           AoRepresentation::kSpinor);
  constexpr double scale = .37, constant = .2;
  {
    const JKPlan<C> plan(molecule.View(), request, JKAlgorithm::kDirect,
                         GtoSymmetry::kS1, allocator, context);
    SpinorMOIntegralWorkspace<JKPlan<C>> workspace(plan, n, 1, allocator);
    (void)workspace.FrozenCoreAndIntegralsInto(core, h, c, h_ref, g_ref,
                                               constant);
  }
  const auto one_energy = constant + std::real(h.At({0, 0}) + h.At({1, 1}));
  const auto core_coulomb =
      std::real(g_ref.At({0, 0, 1, 1}) - g_ref.At({0, 1, 1, 0}));
  EXPECT_GT(std::abs(core_coulomb), .1);
  for (const auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const JKPlan<C> plan(molecule.View(), request, algorithm, GtoSymmetry::kS1,
                         allocator, context);
    SpinorMOIntegralWorkspace<JKPlan<C>> workspace(plan, n, 1, allocator, {},
                                                   scale);
    const auto [energy, report] =
        workspace.FrozenCoreAndIntegralsInto(core, h, c, h_eff, g, constant);
    EXPECT_NEAR(energy, one_energy + scale * core_coulomb, 1e-12);
    for (std::size_t i = 0; i < h_eff_mem.size(); ++i) {
      const auto expected = h_mem[i] + scale * (h_ref_mem[i] - h_mem[i]);
      EXPECT_NEAR(std::abs(h_eff_mem[i] - expected), 0., 1e-12);
    }
    for (std::size_t i = 0; i < g_mem.size(); ++i) {
      EXPECT_NEAR(std::abs(g_mem[i] - scale * g_ref_mem[i]), 0., 1e-12);
    }
    if (algorithm == JKAlgorithm::kDirect) {
      SpinorMOIntegralWorkspace<JKPlan<C>> direct(
          plan, n, 1, allocator, {}, scale, SpinorMOIntegralLayout::kRowMajor);
      EXPECT_EQ(workspace.AdmittedBytes() - direct.AdmittedBytes(),
                g.Size() * sizeof(C));
      std::array<C, n * n * n * n + 2> buffer;
      const C sentinel(std::numeric_limits<double>::quiet_NaN(), 0.);
      buffer.fill(sentinel);
      const NDArray<C, 4> contiguous(buffer, {n, n, n, n}, {8, 4, 2, 1}, 1);
      const auto [row_energy, row_report] = direct.FrozenCoreAndIntegralsInto(
          core, h, c, h_eff, contiguous, constant);
      EXPECT_NEAR(row_energy, energy, 1e-12);
      EXPECT_EQ(row_report.integral_batches, report.integral_batches);
      for (std::size_t i = 0; i < g_mem.size(); ++i) {
        EXPECT_NEAR(std::abs(buffer[i + 1] - g_mem[i]), 0., 1e-12);
      }
      EXPECT_TRUE(std::isnan(buffer.front().real()));
      EXPECT_TRUE(std::isnan(buffer.back().real()));
      const NDArray<C, 4> reversed(buffer, {n, n, n, n}, {-8, 4, 2, 1}, 9);
      EXPECT_THROW(direct.Into(frame, c, reversed), ArrayError);
      EXPECT_THROW(direct.FrozenCoreAndIntegralsInto(core, h, c, h_eff,
                                                     reversed, constant),
                   ArrayError);
      for (std::size_t i = 0; i < g_mem.size(); ++i) {
        EXPECT_NEAR(std::abs(buffer[i + 1] - g_mem[i]), 0., 1e-12);
      }
      SpinorMOIntegralWorkspace<JKPlan<C>> packed(
          plan, n, 1, allocator, {}, scale,
          SpinorMOIntegralLayout::kCanonicalPairs);
      std::array<C, 1> pair_storage{};
      const NDArray<C, 2> pair(pair_storage, {1, 1});
      const auto [pair_energy, pair_report] =
          packed.FrozenCoreAndPairIntegralsInto(core, h, c, h_eff, pair,
                                                constant);
      EXPECT_NEAR(pair_energy, energy, 1e-12);
      EXPECT_EQ(pair_report.integral_batches, report.integral_batches);
      EXPECT_NEAR(
          std::abs(pair.At({0, 0}) - (g.At({0, 0, 1, 1}) - g.At({0, 1, 1, 0}))),
          0., 1e-12);
      const auto single_row = pair.At({0, 0});
      EXPECT_EQ(packed.PairRowsInto(frame, c, 0, pair).integral_batches,
                pair_report.integral_batches);
      EXPECT_EQ(pair.At({0, 0}), single_row);
      EXPECT_THROW(packed.PairRowsInto(frame, c, 1, pair), ArrayError);
      EXPECT_EQ(pair.At({0, 0}), single_row);
      EXPECT_THROW(packed.Into(frame, c, contiguous), ArrayError);
      EXPECT_THROW(direct.FrozenCoreAndPairIntegralsInto(core, h, c, h_eff,
                                                         pair, constant),
                   ArrayError);

      const std::array densities{SpinorMOPair{0, 0, 0}};
      std::array<double, 1> representative{};
      const std::array blocks{SpinorMOPairBlockOf<double>{
          densities, densities, NDArray<double, 2>(representative, {1, 1}),
          SpinorMOPairComponent::kCoulomb}};
      BudgetAllocator<true> budget(allocator, 1UZ << 20);
      {
        SpinorMOIntegralWorkspace<JKPlan<C>, double> real(
            plan, n, 1, budget.GetAllocator(), {}, scale,
            SpinorMOIntegralLayout::kDensityPairs, 1, 1,
            {{densities, densities}, {}});
        const auto mandatory = budget.Stats().live_bytes;
        const auto check = [&] {
          const auto [real_energy, real_report] =
              real.FrozenCoreAndPairBlocksInto(core, h, c, h_eff, blocks,
                                               constant);
          EXPECT_NEAR(real_energy, energy, 1e-12);
          EXPECT_EQ(real_report.integral_batches, report.integral_batches);
          EXPECT_NEAR(representative[0], scale * g_ref.At({0, 0, 0, 0}).real(),
                      1e-12);
        };
        {
          auto held =
              budget.ReserveBytes(budget.AvailableBytes() - sizeof(double));
          ASSERT_TRUE(held);
          EXPECT_FALSE(real.TryPrepareRealPairCompensation(1));
          EXPECT_FALSE(real.TryCacheDensityPanels());
          EXPECT_EQ(budget.Stats().live_bytes, mandatory);
          check();
        }
        ASSERT_TRUE(real.TryPrepareRealPairCompensation(1));
        EXPECT_EQ(budget.Stats().live_bytes,
                  mandatory + sizeof(double) + sizeof(float));
        check();
        const auto uncached_pair = representative[0];
        const auto compensated = budget.Stats().live_bytes;
        ASSERT_TRUE(real.TryCacheDensityPanels());
        const auto cached = budget.Stats().live_bytes;
        EXPECT_GT(cached, compensated);
        ASSERT_TRUE(real.TryCacheDensityPanels());
        EXPECT_EQ(budget.Stats().live_bytes, cached);
        check();
        EXPECT_EQ(representative[0], uncached_pair);
        auto scaled_coefficients = c_mem;
        for (auto& value : scaled_coefficients) {
          value *= .5;
        }
        (void)real.FrozenCoreAndPairBlocksInto(
            core, h, NDArray<const C, 2>(scaled_coefficients, {n, n}), h_eff,
            blocks, constant);
        EXPECT_NEAR(representative[0], uncached_pair / 16., 1e-12);
      }
      EXPECT_EQ(budget.Stats().live_bytes, 0U);
    }
  }
  context.Close();
  runtime.Shutdown();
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
    densities.Span()[i] = {std::sin(as<double>(i + 1)),
                           std::cos(as<double>(2 * i + 1))};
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
    SCOPED_TRACE(as<int>(interaction));
    for (auto coulomb : {RkbCoulomb::kFull, RkbCoulomb::kSpinFree}) {
      SCOPED_TRACE(as<int>(coulomb));
      const DiracOptions options{137.03599967994, interaction};
      const auto c2 = 1. / (4 * options.light_speed * options.light_speed);
      const auto frame =
          MakeAOFrame(molecule.View(), AoRepresentation::kSpinor,
                      AOFrameLayout::kRkb, .5 / options.light_speed);
      const std::array input{
          DensityView<C>{
              frame, NDArray<const C, 2>(densities.Span().first(n * n), {n, n},
                                         {-as<std::ptrdiff_t>(n), 1},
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
        mo_coefficients.Span()[i] =
            C{std::sin(as<double>(i + 1)), std::cos(as<double>(i + 2))} /
            as<double>(n);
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
          core_h.At({i, j}) = C{1. / as<double>(i + j + 1),
                                (as<double>(i) - as<double>(j)) * .01};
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
        SCOPED_TRACE(as<int>(algorithm));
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
          if (algorithm == JKAlgorithm::kDirect) {
            constexpr std::size_t kModes = 4, kPairs = 6, kRows = 4;
            constexpr auto kLayout = SpinorMOIntegralLayout::kCanonicalPairs;
            auto coefficients = GtoAllocate<C>(allocator, n * kModes);
            const NDArray<C, 2> selected(coefficients.Span(), {n, kModes});
            for (std::size_t i = 0; i < n; ++i) {
              for (std::size_t j = 0; j < kModes; ++j) {
                const auto x = as<double>(1 + i * kModes + j);
                selected.At({i, j}) = C{std::sin(x), std::cos(2 * x)};
              }
            }
            RkbMOIntegralWorkspace dense(plan, kModes, 1, allocator, {}, 1.,
                                         kLayout);
            std::array<C, kPairs * kPairs> full{};
            const NDArray<C, 2> all(full, {kPairs, kPairs});
            std::array<C, kModes * kModes> h_dense{}, h_panel{};
            const NDArray<C, 2> dense_h(h_dense, {kModes, kModes});
            const NDArray<C, 2> panel_h(h_panel, {kModes, kModes});
            const auto [full_energy, full_report] =
                dense.FrozenCoreAndPairIntegralsInto(frozen, core_h.AsConst(),
                                                     selected.AsConst(),
                                                     dense_h, all, .7);
            RkbMOIntegralWorkspace raw(plan, kModes, 1, allocator, {}, 1.,
                                       SpinorMOIntegralLayout::kRowMajor);
            std::array<C, kModes * kModes * kModes * kModes> chemists{};
            const NDArray<C, 4> raw_eri(chemists,
                                        {kModes, kModes, kModes, kModes});
            const auto [raw_energy, raw_report] =
                raw.FrozenCoreAndIntegralsInto(frozen, core_h.AsConst(),
                                               selected.AsConst(), panel_h,
                                               raw_eri, .7);
            EXPECT_LT(full_report.integral_batches,
                      raw_report.integral_batches);
            EXPECT_NEAR(full_energy, raw_energy, 2e-12);
            for (auto i = 0UZ; i < h_dense.size(); ++i) {
              EXPECT_NEAR(std::abs(h_dense[i] - h_panel[i]), 0., 2e-12);
            }
            for (auto i = 0UZ; i < kPairs; ++i) {
              const auto [q, p] =
                  PairCoordinates(i, kModes, PairKind::kAntisymmetric);
              for (auto j = 0UZ; j < kPairs; ++j) {
                const auto [s, r] =
                    PairCoordinates(j, kModes, PairKind::kAntisymmetric);
                const auto expected =
                    raw_eri.At({p, r, q, s}) - raw_eri.At({p, s, q, r});
                EXPECT_NEAR(std::abs(all.At({i, j}) - expected), 0., 2e-12);
              }
            }
            BudgetAllocator panel_budget(allocator);
            RkbMOIntegralWorkspace panel(plan, kModes, 1,
                                         panel_budget.GetAllocator(), {}, 1.,
                                         kLayout, kRows);
            const auto tile_bytes = panel.ControlledBytes();
            const auto tile_admitted = panel.FrozenCoreAdmittedBytes();
            EXPECT_EQ(dense.ControlledBytes() - tile_bytes,
                      (kPairs - kRows) * panel.CanonicalRowScratchBytes());
            EXPECT_LT(tile_admitted, dense.FrozenCoreAdmittedBytes());
            constexpr auto kCacheBytes = 4096UZ;
            EXPECT_EQ(panel.CacheCanonicalShellBlocks({0, kMaxAllocation},
                                                      kCacheBytes),
                      kCacheBytes);
            EXPECT_EQ(panel.ControlledBytes(), tile_bytes + kCacheBytes);
            EXPECT_EQ(panel.FrozenCoreAdmittedBytes(),
                      tile_admitted + kCacheBytes);
            const auto panel_allocations = panel_budget.Stats().allocations;
            constexpr C kSentinel(22., -17.);
            std::array<C, kRows * kPairs + 2> tile_storage;
            tile_storage.fill(kSentinel);
            const auto tile = [&](std::size_t rows) {
              return NDArray<C, 2>(tile_storage, {rows, kPairs}, {kPairs, 1},
                                   1);
            };
            const auto first = tile(kRows);
            EXPECT_THROW(
                panel.PairRowsInto(frame, selected.AsConst(), 3, first),
                ArrayError);
            EXPECT_THROW(panel.PairRowsInto(frame, selected.AsConst(), 0, all),
                         ArrayError);
            EXPECT_EQ(tile_storage[1], kSentinel);
            const auto check = [&](auto block, std::size_t begin) {
              for (std::size_t r = 0; r < block.shape()[0]; ++r) {
                for (std::size_t s = 0; s < kPairs; ++s) {
                  EXPECT_NEAR(
                      std::abs(block.At({r, s}) - all.At({begin + r, s})), 0.,
                      2e-12);
                }
              }
            };
            struct PairSinkState {
              const decltype(check)& check_block;
              std::size_t next = 0;
            } state{check};
            const SpinorMOPairRowSink sink{
                kRows, &state,
                [](void* context, std::size_t begin,
                   NDArray<const C, 2> block) {
                  auto& received = *static_cast<PairSinkState*>(context);
                  EXPECT_EQ(begin, received.next);
                  EXPECT_EQ(block.shape()[0],
                            std::min(std::size_t{kRows}, kPairs - begin));
                  received.check_block(block, begin);
                  received.next += block.shape()[0];
                }};
            const auto [tile_energy, tile_report] =
                panel.StreamFrozenCoreAndPairRows(
                    frozen, core_h.AsConst(), selected.AsConst(), panel_h,
                    std::span(tile_storage).subspan(1, kRows * kPairs), sink,
                    .7);
            EXPECT_EQ(state.next, kPairs);
            EXPECT_EQ(tile_energy, full_energy);
            EXPECT_EQ(h_panel, h_dense);
            EXPECT_LT(tile_report.integral_batches,
                      2 * full_report.integral_batches);
            EXPECT_GT(tile_report.integral_batches,
                      full_report.integral_batches);
            EXPECT_EQ(tile_report.shell_quartets,
                      2 * full_report.shell_quartets);
            EXPECT_EQ(
                panel.PairRowsInto(frame, selected.AsConst(), kPairs, tile(0))
                    .integral_batches,
                0U);
            EXPECT_EQ(tile_storage.front(), kSentinel);
            EXPECT_EQ(tile_storage.back(), kSentinel);
            EXPECT_EQ(panel_budget.Stats().allocations, panel_allocations);
          }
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
          RkbMOIntegralWorkspace no_active(plan, 0, 1, tracked.GetAllocator(),
                                           {}, 1.,
                                           SpinorMOIntegralLayout::kRowMajor);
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
                          as<std::size_t>(with_ssss));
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
              SCOPED_TRACE(as<int>(level));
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
            EXPECT_THROW(
                GetJKInto(workspace, input, output, false, false,
                          GtoWrite::kAssign, as<DiracCoulombLevel>(255)),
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
static void CheckPublicPauli(bool spd, bool cache = false,
                             GtoBackend backend = GtoBackend::kLibcint) {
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
                                 .with_ssss = !spd || light_speed <= 1.};
      const RkbJKPlan reference(mol.View(), request, JKAlgorithm::kInCore,
                                options, allocator, context,
                                mol.MaxMemoryBytes());
      RkbJKWorkspace oracle(reference, 1, allocator, {}, &context);
      request.backend = backend;
      const RkbJKPlan plan(mol.View(), request, JKAlgorithm::kDirect, options,
                           allocator, context, mol.MaxMemoryBytes());
      const auto n = plan.Frame().dimension, square = n * n;
      auto storage = GtoAllocate<C>(allocator, 5 * square);
      const NDArray<C, 2> density(storage.Span().first(square), {n, n});
      const auto stride = as<std::ptrdiff_t>(n);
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
        // Backend workspace placement does not determine which route was bound.
        EXPECT_EQ(candidate.DirectTaskRepresentation(),
                  AoRepresentation::kSpherical);
        EXPECT_LE(candidate.ExternalPayloadBytes(),
                  RkbJKWorkspace::ExternalPayloadBytes(plan, &context));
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
            return C{std::sin(.7 * as<double>(2 * p + 3 * q + 1)),
                     std::cos(.3 * as<double>(5 * p + q + 2))};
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
                                as<DiracCoulombLevel>(255)),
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
          EXPECT_EQ(fallback.DirectTaskRepresentation(),
                    AoRepresentation::kSpinor);
          EXPECT_LE(fallback.ExternalPayloadBytes(),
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

#ifdef AUTOQC_USE_MD

TEST(JK, MdPauliRkbSPDContractAndNativeVisitor) {
  CheckPublicPauli(true, false, GtoBackend::kMd);
}

#endif

}  // namespace autoqc
