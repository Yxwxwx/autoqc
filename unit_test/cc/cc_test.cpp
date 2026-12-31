#include "cc/cc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "cc/distributed_ccsd.hpp"
#include "cc/distributed_uccsd.hpp"  // IWYU pragma: keep
#include "cc/hierarchy_orbital.hpp"
#include "cc/iteration.hpp"
#include "cc/kernels.hpp"
#include "cc/molecular_distributed.hpp"  // IWYU pragma: keep
#include "df.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "mp/mp.hpp"
#include "scf/ghf.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/rhf.hpp"
#include "scf/uhf.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "wick/integrals.hpp"
#include "wick/program.hpp"
#include "wick/reference.hpp"

namespace autoqc {

static constexpr GtoBackend CCTestBackend() {
#if defined(AUTOQC_USE_MD)
  return GtoBackend::kMd;
#else
  return GtoBackend::kLibcint;
#endif
}

static SCFOptions CCTestSCFOptions() {
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = 1e-10;
  options.density_tolerance = 1e-10;
  return options;
}

static auto RestrictedReference() {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, .74)
                            .Atom("H", .2, 0, 3.0)
                            .Atom("H", .4, .3, 3.8)
                            .Basis("sto-3g")
                            .MaxMemory(256)
                            .Build();
  RHF hf(molecule);
  hf.WithBackend(CCTestBackend()).WithOptions(CCTestSCFOptions());
  return CorrelatedReference(hf, hf.Run());
}

static auto UnrestrictedReference() {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.3)
                            .Atom("H", .2, .1, 3)
                            .Atom("H", .4, .3, 4.3)
                            .Basis("sto-3g")
                            .MaxMemory(256)
                            .Build();
  std::array<double, 16> alpha{}, beta{};
  for (std::size_t i = 0; i < 4; ++i) {
    (i % 2 ? beta : alpha)[5 * i] = 1.;
  }
  UHF hf(molecule);
  auto options = CCTestSCFOptions();
  options.max_cycles = 128;
  hf.WithBackend(CCTestBackend()).WithOptions(options);
  const std::array initial{
      DensityView<double>{hf.Frame(), NDArray<const double, 2>(alpha, {4, 4})},
      DensityView<double>{hf.Frame(), NDArray<const double, 2>(beta, {4, 4})}};
  hf.WithInitialDensity(initial);
  return CorrelatedReference(hf, hf.Run());
}

static CCSDOptions CCSDTTestOptions() {
  CCSDOptions options;
  options.energy_tolerance = 1e-12;
  options.residual_tolerance = 1e-10;
  options.max_iterations = 100;
  return options;
}

TEST(CCSD, RealLadderKeepsBothPairParities) {
  constexpr CCSDFieldLayout reduced_fields{3, 5, 2, true},
      full_fields{3, 5, 2, false};
  static_assert(reduced_fields.Needs(9) && !reduced_fields.Needs(6));
  static_assert(reduced_fields.LocalBytes<double>(2, 0) <
                full_fields.LocalBytes<double>(2, 0));
  static_assert(reduced_fields.LocalBytes<double>(2, 1) <
                full_fields.LocalBytes<double>(2, 1));
  constexpr CCSDLayout<double, 1> compact({3}, {5}, true), dense({3}, {5});
  constexpr CCSDLayout<double, 1, true> disk({3}, {5});
  static_assert(compact.memory.Bytes() < dense.memory.Bytes() &&
                disk.memory.counts[19] == 0);
  static_assert(compact.shapes[21] == std::array{3UZ, 3UZ, 5UZ, 5UZ} &&
                compact.sources[16] == 7);
  static_assert(compact.amplitudes.offsets[1] == 15 &&
                compact.amplitudes.elements == 240);
  static_assert(compact.WorkingBytes(7, 11) ==
                compact.memory.Bytes() + 240 * sizeof(double) + 11);
  constexpr CCSDLayout<double, 2> spin({3, 2}, {5, 7}, true);
  static_assert(spin.shapes[59] == std::array{3UZ, 2UZ, 5UZ, 7UZ});
  // (oo|vv) shares (vv|oo) only for the same MO basis.
  static_assert(spin.sources[20] == 11 && spin.sources[36] == 36);
  EXPECT_THROW((void)(CCSDLayout<std::complex<double>, 1>({3}, {5}, true)),
               ArrayError);
  constexpr auto n = 5UZ, k = 3UZ;
  const WickRealPairLadder ladder(n, {});
  const CCSDLayout<double, 1> reduced({k}, {n}, true, &ladder);
  EXPECT_EQ(reduced.memory.counts[19], ladder.Elements(225));
  EXPECT_THROW((void)(CCSDLayout<double, 1>({k}, {n + 1}, true, &ladder)),
               ArrayError);
  std::array<double, k * n * n> factors{};
  std::array<double, n * n * 4> trial{}, result{};
  const NDArray<double, 3> b(factors, {k, n, n});
  const NDArray<double, 4> x(trial, {n, n, 2, 2}), y(result, {n, n, 2, 2});
  for (auto q = 0UZ; q < k; ++q) {
    for (auto i = 0UZ; i < n; ++i) {
      for (auto j = 0UZ; j < n; ++j) {
        b.At({q, i, j}) = std::cos(as<double>(q + i + j + q * i * j));
      }
    }
  }
  for (auto i = 0UZ; i < x.Size(); ++i) {
    trial[i] = std::sin(as<double>(i));
  }
  BudgetAllocator budget(SystemAllocator(), 1UZ << 20);
  auto gram = AllocateSolverBuffer<double>(budget.GetAllocator(), ladder.plus);
  auto work = AllocateSolverBuffer<double>(budget.GetAllocator(),
                                           ladder.Elements(x.Size()));
  ladder.Accumulate(b.AsConst(), gram.Span(), work.Span(), budget, 1., 0.);
  ladder.Recouple(
      [&](auto i, auto j) { return gram.Data()[i * ladder.even + j]; },
      work.Span());
  const auto input = x.AsConst();
  const auto apply = [&](auto data, double alpha, double beta) {
    ladder.Apply(input.AsDynamic(), y.AsDynamic(), alpha, beta, data);
  };
  EXPECT_THROW(apply(work.Span().first(work.Size() - 1), 1., 0.), ArrayError);
  result.fill(std::numeric_limits<double>::quiet_NaN());
  apply(work.Span(), 1., 0.);
  apply(work.Span(), -.25, .75);
  for (auto i = 0UZ; i < n; ++i) {
    for (auto j = 0UZ; j < n; ++j) {
      for (auto h = 0UZ; h < 4; ++h) {
        double expected = 0.;
        for (auto q = 0UZ; q < k; ++q) {
          for (auto r = 0UZ; r < n; ++r) {
            for (auto s = 0UZ; s < n; ++s) {
              expected += b.At({q, r, i}) * b.At({q, s, j}) *
                          x.At({r, s, h / 2, h % 2});
            }
          }
        }
        EXPECT_NEAR(y.At({i, j, h / 2, h % 2}), .5 * expected, 1e-12);
      }
    }
  }
}

TEST(CCSD, FittedLadderReusesOnlyFixedInputs) {
  using Data =
      WickExternalLadder<RestrictedCCSDS8ContractionData, false, 19, 19>;
  using Program = WickContractionWorkspace<double, Data>;
  constexpr std::array<std::size_t, 4> shape{2, 2, 2, 2};
  constexpr std::array<std::ptrdiff_t, 4> stride{8, 4, 2, 1};
  std::array<std::array<double, 16>, 22> data{};
  for (auto i = 0UZ; i < data.size(); ++i) {
    for (auto j = 0UZ; j < data[i].size(); ++j) {
      data[i][j] = std::sin(as<double>(i * 16 + j));
    }
  }
  const auto leaves = [&]<std::size_t... i>(std::index_sequence<i...>) {
    return std::array{NDArray<const double>(
        data[Data::bindings[i]], std::span(shape).last(Data::slots[i].arity),
        std::span(stride).last(Data::slots[i].arity))...};
  }(std::make_index_sequence<Data::kLeaves>{});
  BudgetAllocator budget(SystemAllocator(), 16UZ << 20);
  const auto allocator = budget.GetAllocator();
  auto values =
      AllocateSolverBuffer<double>(allocator, Program::ValueElements(leaves));
  Program plan(allocator, leaves, values.Span(), 1UZ << 20);
  auto scratch =
      AllocateSolverBuffer<double>(allocator, plan.WorkspaceElements());
  constexpr auto varies = [](auto i) { return Data::bindings[i] >= 20; };
  auto repeat = plan.PrepareRepeat<varies>(allocator, 1UZ << 20);
  ASSERT_TRUE(repeat);
  auto small = plan.PrepareRepeat<varies>(allocator, 0);
  EXPECT_FALSE(small);
  const auto check = [&](auto& batch, double scale) {
    const auto map = [&](auto x, auto y, double a, double b) {
      CopyInto(x, y, scale * a, b);
    };
    plan.ExecuteExternal(scratch.Span(), map);
    std::array<double, 21> expected{};
    auto first = expected.begin();
    for (auto i = 0UZ; i < Data::outputs.size(); ++i) {
      first = std::ranges::copy(plan.Output(i).Storage(), first).out;
    }
    std::ranges::fill(values.Span(), std::numeric_limits<double>::quiet_NaN());
    plan.ExecuteExternal(scratch.Span(), map, &batch);
    first = expected.begin();
    for (auto i = 0UZ; i < Data::outputs.size(); ++i) {
      for (auto v : plan.Output(i).Storage()) {
        EXPECT_DOUBLE_EQ(v, *first++);
      }
    }
  };
  const auto allocations = budget.Stats().allocations;
  check(small, 1.);
  check(repeat, 1.);
  data[20][0] += .5;
  data[21][1] -= .3;
  check(repeat, -.5);
  data[11][7] += 2.;
  repeat.Reset();
  check(repeat, .75);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(CCSD, FittedRHFReferenceForMP2AndCCSD) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.1)
                            .Basis("sto-3g")
                            .MaxMemory(256)
                            .Build();
  const auto run = [](const Mole& mol) {
    RHF hf(mol);
    hf.WithBackend(CCTestBackend()).WithOptions(CCTestSCFOptions());
    const auto reference = CorrelatedReference(hf, hf.Run());
    EXPECT_EQ(reference.SCF().Molecule().View().coulomb, mol.View().coulomb);
    const auto mp = RMP2(reference).WithBackend(CCTestBackend()).Run();
    const auto cc = RCCSD(reference)
                        .WithBackend(CCTestBackend())
                        .WithOptions(CCSDTTestOptions())
                        .Run();
    EXPECT_TRUE(mp.Report().converged);
    EXPECT_TRUE(cc.Converged());
    return std::array{mp.CorrelationEnergy(), cc.CorrelationEnergy()};
  };
  const auto exact = run(molecule);
  DF df(molecule);
  df.BuildCD(1e-11, DFSpace::kSpherical, CCTestBackend());
  const auto fitted = run(df.Molecule());
  for (std::size_t i = 0; i < exact.size(); ++i) {
    EXPECT_NEAR(fitted[i], exact[i], 1e-10);
  }
  // PySCF DFMP2 and DF-RCCSD, identical orbital and auxiliary BSE files.
  DF ri(molecule);
  ri.Build("cc-pvdz-rifit");
  const auto correlation = run(ri.Molecule());
  EXPECT_NEAR(correlation[0], -.02425787063951657, 1e-10);
  EXPECT_NEAR(correlation[1], -.04264903912477309, 1e-10);
}

template <class Result>
static void CheckCCSDT(const Result& result, double expected) {
  EXPECT_TRUE(result.Converged());
  EXPECT_NEAR(result.TotalEnergy(), expected, 1e-9);
  EXPECT_LT(result.Report().residual_norm, 1e-10);
  EXPECT_EQ(result.Report().hot_controlled_allocations, 0U);
}

// Compare both local and distributed fitted contractions with independent
// four-index transforms. The triplet has unequal alpha/beta dimensions.
template <class HF>
static void CheckFittedCCSD(const Mole& molecule, const Mole& fitted,
                            ExecutionContext& context) {
  const auto method = [&](const Mole& input) {
    HF hf(input);
    if constexpr (std::same_as<HF, UHF>) {
      hf.WithSpin(2);
    }
    hf.WithBackend(CCTestBackend())
        .WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(CCTestSCFOptions())
        .WithExecution(context.Policy());
    return CCSD(CorrelatedReference(hf, hf.Run()))
        .WithBackend(CCTestBackend())
        .WithExecution(context.Policy())
        .WithOptions(CCSDTTestOptions());
  };
  const auto reference = method(molecule).Run();
  EXPECT_TRUE(reference.Converged());
  const auto check = [&](const auto& result) {
    EXPECT_TRUE(result.Converged());
    EXPECT_NEAR(result.Report().reference_energy,
                reference.Report().reference_energy, 1e-9);
    EXPECT_LT(
        std::abs(result.CorrelationEnergy() - reference.CorrelationEnergy()),
        1e-9);
  };
  const auto cc = method(fitted);
  if (context.Size() > 1) {
    check(cc.Run(context));
  } else {
    check(cc.Run());
  }
}

TEST(CCSDT, Restricted) {
  constexpr double kEnergy = -2.2609295985960833;
  const auto reference = RestrictedReference();
  const auto method = RCC<3>(reference)
                          .WithBackend(CCTestBackend())
                          .WithOptions(CCSDTTestOptions());
  bool mpi = false;
#if defined(AUTOQC_USE_MPI)
  mpi = std::getenv("AUTOQC_CC_TEST_MPI") != nullptr;
#endif
  if (!mpi) {
    const auto result = method.Run();
    CheckCCSDT(result, kEnergy);
    EXPECT_TRUE(
        std::ranges::any_of(result.Amplitude(3).Storage(),
                            [](double x) { return std::abs(x) > 1e-6; }));
  }
  Runtime runtime({.use_mpi = mpi,
                   .topology = {.max_ranks_per_node = 2,
                                .node_threads = 2,
                                .node_memory_bytes = 512UZ << 20}});
  ExecutionContext context(runtime);
  EXPECT_EQ(context.Size(), mpi ? 2 : 1);
  {
    const auto result = method.Run(context);
    CheckCCSDT(result, kEnergy);
    DF fit(reference.SCF().Molecule());
    RHF hf(fit.BuildCD(context, 1e-11, DFSpace::kSpherical, CCTestBackend())
               .Molecule());
    hf.WithBackend(CCTestBackend()).WithOptions(CCTestSCFOptions());
    const auto fitted = RCC<3>(CorrelatedReference(hf, hf.Run()))
                            .WithBackend(CCTestBackend())
                            .WithOptions(CCSDTTestOptions());
    CheckCCSDT(fitted.Run(context), kEnergy);
    CheckFittedCCSD<UHF>(reference.SCF().Molecule(), fit.Molecule(), context);
    CheckFittedCCSD<GHF>(reference.SCF().Molecule(), fit.Molecule(), context);
    // More than 16 AOs selects the distributed Wick program. The last
    // virtual tile has fewer rows than its neighbours.
    const auto water = Mole::Create()
                           .Atom("O", 0, 0, 0)
                           .Atom("H", 0, .757, .587)
                           .Atom("H", 0, -.757, .587)
                           .Basis("cc-pvdz")
                           .MaxMemory(256)
                           .Build();
    DF water_fit(water);
    water_fit.BuildCD(context, 1e-11, DFSpace::kSpherical, CCTestBackend());
    CheckFittedCCSD<RHF>(water, water_fit.Molecule(), context);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(CCSDT, Unrestricted) {
  const auto reference = UnrestrictedReference();
  EXPECT_NEAR(reference.SCF().Report().energy, -1.9673795464529547, 1e-9);
  const auto result = UCC<3>(reference)
                          .WithBackend(CCTestBackend())
                          .WithOptions(CCSDTTestOptions())
                          .Run();
  CheckCCSDT(result, -2.0609995371286174);
  EXPECT_TRUE(std::ranges::any_of(result.Amplitude(3).Storage(),
                                  [](double x) { return std::abs(x) > 1e-6; }));
}

#if defined(AUTOQC_FINITE_KERNELS_COMPILE)
TEST(CCSDT, OrbitalOptimized) {
  const auto method =
      OO(RCC<3>(RestrictedReference()).WithBackend(CCTestBackend()))
          .WithGradientTolerance(1e-9);
  const auto fixed = method.WithMaxIterations(0);
  std::array<double, 4> point{};
  for (std::size_t i = 0; i < point.size(); ++i) {
    point[i] = .009 * std::sin(as<double>(i + 1));
  }
  const auto initial = fixed.Run(point);
  ASSERT_TRUE(initial.Report().output_valid);
  EXPECT_GT(initial.Report().gradient_norm, 1e-8);
  EXPECT_LT(initial.Report().adjoint_residual, 1e-11);
  const auto result = method.WithMaxIterations(1).Run(point);
  ASSERT_TRUE(result.Report().output_valid);
  EXPECT_EQ(result.Report().iterations, 1U);
  EXPECT_LE(result.TotalEnergy(), initial.TotalEnergy() + 1e-11);
  EXPECT_EQ(result.Report().hot_controlled_allocations, 0U);
}
#endif

}  // namespace autoqc
