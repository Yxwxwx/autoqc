#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>

#include <gtest/gtest.h>

#include "mol/mole_builder.hpp"
#include "scf/checkpoint.hpp"
#include "scf/collective.hpp"
#include "scf/composition.hpp"
#include "scf/dhf.hpp"
#include "scf/ghf.hpp"
#include "scf/kdiis.hpp"
#include "scf/krhf.hpp"
#include "scf/newton.hpp"
#include "scf/rhf.hpp"
#include "scf/rohf.hpp"
#include "scf/symmetry.hpp"
#include "scf/uhf.hpp"
#include "scf/x2chf.hpp"
#include "utils/msg.hpp"

namespace autoqc {

template <class T>
static void CompareSCF(const SCFResult<T>& actual,
                       const SCFResult<T>& expected) {
  ASSERT_TRUE(actual.Report().converged);
  ASSERT_TRUE(expected.Report().converged);
  EXPECT_NEAR(actual.Report().energy, expected.Report().energy, 1e-9);
  EXPECT_NEAR(actual.Report().electrons, expected.Report().electrons, 1e-10);
  EXPECT_LT(actual.Report().gradient_norm, 1e-7);
  EXPECT_LT(actual.Report().orthogonality_error, 1e-10);
  EXPECT_EQ(actual.Frame(), expected.Frame());
  EXPECT_EQ(actual.Identity(), expected.Identity());
  EXPECT_EQ(actual.Report().initial_guess.atomic_calculations,
            expected.Report().initial_guess.atomic_calculations);
  EXPECT_EQ(actual.Report().hamiltonian_preparation.atomic_calculations,
            expected.Report().hamiltonian_preparation.atomic_calculations);
  double maximum = 0, error = 0, norm = 0;
  for (std::size_t h = 0; h < actual.Channels(); ++h) {
    const std::array a{actual.Density(h), actual.Fock(h)},
        b{expected.Density(h), expected.Fock(h)};
    for (std::size_t part = 0; part < a.size(); ++part) {
      for (std::size_t i = 0; i < a[part].shape()[0]; ++i) {
        for (std::size_t j = 0; j < a[part].shape()[1]; ++j) {
          const auto delta = std::abs(a[part].At({i, j}) - b[part].At({i, j}));
          maximum = std::max(maximum, delta);
          error = std::hypot(error, delta);
          norm = std::hypot(norm, std::abs(b[part].At({i, j})));
        }
      }
    }
  }
  EXPECT_LT(maximum, 1e-8);
  EXPECT_LT(error / std::max(1., norm), 1e-8);
}

static RuntimeOptions SCFTestRuntimeOptions() {
  return {
#if defined(AUTOQC_USE_MPI)
      .use_mpi = true,
#endif
      .topology = {.max_ranks_per_node = 4,
                   .node_threads = 16,
                   .node_memory_bytes = 512 * 1024 * 1024}};
}

static ExecutionPolicy SCFTestPolicy() {
  ExecutionPolicy policy;
#ifdef _OPENMP
  policy.max_threads = std::min(16, omp_get_max_threads());
  policy.mode = policy.max_threads > 1 ? ExecutionMode::kOuterParallel
                                       : ExecutionMode::kSerial;
#endif
  policy.transfer_bytes = 7 * sizeof(std::complex<double>);
  return policy;
}

static void CheckTaskOwners(ExecutionContext& context, JKTaskRange range,
                            std::size_t tasks) {
  auto visits = GtoAllocate<unsigned>(SystemAllocator(), tasks);
  std::ranges::fill(visits.Span(), 0U);
  for (int owner = 0; owner < context.Size(); ++owner) {
    std::array<std::uint64_t, 3> bounds{range.begin, range.end, range.step};
    context.Broadcast(std::span(bounds), owner);
    ASSERT_LE(bounds[0], bounds[1]);
    ASSERT_LE(bounds[1], tasks);
    ASSERT_GT(bounds[2], 0U);
    for (auto task = bounds[0]; task < bounds[1]; task += bounds[2]) {
      ++visits.Span()[task];
    }
  }
  for (auto count : visits.Span()) {
    EXPECT_EQ(count, 1U);
  }
}

TEST(CollectiveSCF, DirectServiceMatchesDenseOracleAndOwnsUniqueTasks) {
  using C = std::complex<double>;
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  auto local = context.Local(context.Policy());
  const auto check = [&]<class A, class T>(
                         const Mole& molecule, AoRepresentation representation,
                         std::size_t rhs, bool hermitian = false,
                         JKAlgorithm algorithm = JKAlgorithm::kDirect,
                         bool cache = false) {
    const auto allocator = molecule.GetAllocator();
    const auto n = molecule.NumAOs(representation), square = n * n;
    const auto frame = MakeAOFrame(molecule.View(), representation);
    GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                       representation};
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan dense(request, molecule.View(), GtoSymmetry::kS1, allocator);
    auto integrals = GtoAllocate<A>(allocator, square * square);
    const NDArray<A, 4> full(integrals.Span(), {n, n, n, n});
    dense.Into(molecule.View(), full.AsDynamic(), allocator, local);
    auto data = GtoAllocate<T>(allocator, 5 * rhs * square);
    const auto input = data.Span().first(rhs * square);
    const auto expected = data.Span().subspan(rhs * square, 2 * rhs * square);
    const auto actual = data.Span().last(2 * rhs * square);
    std::array<DensityView<T>, 4> densities;
    std::array<JKOutput<T>, 4> outputs;
    for (std::size_t h = 0; h < rhs; ++h) {
      for (std::size_t i = 0; i < square; ++i) {
        const auto real = std::sin(static_cast<double>(i + h + 1));
        if constexpr (std::same_as<T, double>) {
          input[h * square + i] = real;
        } else {
          input[h * square + i] = {real,
                                   std::cos(static_cast<double>(2 * i + h))};
        }
      }
      if (hermitian) {
        for (std::size_t p = 0; p < n; ++p) {
          for (std::size_t q = 0; q <= p; ++q) {
            const auto value =
                .5 * (input[h * square + p * n + q] +
                      ArrayConjugate(input[h * square + q * n + p]));
            input[h * square + p * n + q] = value;
            input[h * square + q * n + p] = ArrayConjugate(value);
          }
        }
      }
      densities[h] = {
          frame,
          {input.subspan(h * square, square),
           {n, n},
           {-static_cast<std::ptrdiff_t>(n), hermitian ? -1 : 1},
           hermitian ? square - 1 : (n - 1) * n,
           true},
          hermitian ? DensitySymmetry::kHermitian : DensitySymmetry::kGeneral,
          h + 10};
      outputs[h] = {{actual.subspan(2 * h * square, square), {n, n}},
                    {actual.subspan((2 * h + 1) * square, square),
                     {n, n},
                     {-static_cast<std::ptrdiff_t>(n), 1},
                     (n - 1) * n}};
    }
    // No production pair indexing or symmetry expansion in this reference.
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            for (std::size_t h = 0; h < rhs; ++h) {
              expected[2 * h * square + p * n + q] +=
                  full.At({p, q, r, s}) * densities[h].matrix.At({s, r});
              expected[(2 * h + 1) * square + p * n + s] +=
                  full.At({p, q, r, s}) * densities[h].matrix.At({q, r});
            }
          }
        }
      }
    }
    BudgetAllocator tracked(allocator);
    std::optional<JKPlan<A>> plan;
    std::optional<JKWorkspace<A, T>> work;
    context.Validate([&] {
      // GTO preparation uses a local context, never the calculation group.
      plan.emplace(molecule.View(), request, algorithm,
                   representation == AoRepresentation::kSpinor
                       ? GtoSymmetry::kS1
                       : GtoSymmetry::kS8,
                   tracked.GetAllocator(), local);
      work.emplace(
          *plan, rhs, tracked.GetAllocator(),
          JKContractionPolicy(algorithm,
                              representation == AoRepresentation::kSpinor
                                  ? GtoSymmetry::kS1
                                  : GtoSymmetry::kS8,
                              rhs, local.Policy()),
          JKIntegralOrder::kNative, &local);
      if constexpr (std::same_as<A, C>) {
        if (cache) {
          EXPECT_THROW(work->CacheCoulomb(0), ArrayError);
          EXPECT_GT(work->CacheCoulomb(), 0U);
        }
      }
    });
    SCFJKService<T, JKWorkspace<A, T>> service(
        context, frame, rhs, *work, tracked.GetAllocator(),
        molecule.MaxMemoryBytes(), data.Bytes() + integrals.Bytes());
    CheckTaskOwners(context, service.LocalTasks(), work->TaskCount());
    const auto allocations = tracked.Stats().allocations;
    service.Run([&](auto& jk) {
      // A root-only context while other ranks wait must never enter WORLD.
      auto root_local = context.Local();
      EXPECT_EQ(root_local.Size(), 1);
      root_local.Close();
      std::ranges::fill(actual, T{7});
      double max_error = 0, error_norm = 0, reference_norm = 0;
      for (int call = 0; call < 3; ++call) {
        const auto report =
            jk.Compute(std::span(densities).first(rhs),
                       std::span(outputs).first(rhs), call != 2, call != 1,
                       call == 1 ? GtoWrite::kAccumulate : GtoWrite::kAssign);
        EXPECT_EQ(report.integral_batches,
                  work->TaskBatches({0, work->TaskCount()}));
        for (std::size_t h = 0; h < rhs; ++h) {
          for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              for (std::size_t part = 0; part < 2; ++part) {
                const auto reference =
                    T(part == 0 && call ? 2 : 1) *
                    expected[(2 * h + part) * square + i * n + j];
                const auto value = part == 0 ? outputs[h].j.At({i, j})
                                             : outputs[h].k.At({i, j});
                const auto error = std::abs(value - reference);
                max_error = std::max(max_error, error);
                error_norm = std::hypot(error_norm, error);
                reference_norm =
                    std::hypot(reference_norm, std::abs(reference));
              }
              EXPECT_NEAR(std::abs(outputs[h].j.At({i, j}) -
                                   T(call ? 2 : 1) *
                                       expected[2 * h * square + i * n + j]),
                          0, 2e-11);
              EXPECT_NEAR(std::abs(outputs[h].k.At({i, j}) -
                                   expected[(2 * h + 1) * square + i * n + j]),
                          0, 2e-11);
            }
          }
        }
      }
      if constexpr (std::same_as<T, double>) {
        if (rhs == 1) {
          SCFClosedShellSpinResponseFor response(frame, jk);
          response.CoulombInto(densities[0].matrix, outputs[0].j);
          SCFClosedShellSpinResponseInto(jk, frame, densities[0].matrix,
                                         outputs[0].k);
          for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              EXPECT_NEAR(outputs[0].j.At({i, j}), expected[i * n + j], 2e-11);
              EXPECT_NEAR(outputs[0].k.At({i, j}),
                          -.5 * expected[square + i * n + j], 2e-11);
            }
          }
        }
      }
      msg::println<0>(
          "JK-service ranks={} n={} rhs={} complex={} hermitian={} "
          "max_abs={:.4e} normalized_norm={:.4e} admitted_jk_bytes={} "
          "controlled_live={} external_payload={}",
          context.Size(), n, rhs, !std::same_as<T, double>, hermitian,
          max_error, error_norm / std::max(1., reference_norm),
          service.PreparedBytes(), tracked.Stats().live_bytes,
          service.ExternalPayloadBytes());
    });
    EXPECT_EQ(service.Requests(),
              (std::same_as<T, double> && rhs == 1 ? 5U : 3U));
    EXPECT_EQ(tracked.Stats().allocations, allocations);
    context.Require(true);
  };
  const auto he =
      Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").MaxMemory(64).Build();
  check.template operator()<double, double>(he, AoRepresentation::kSpherical,
                                            1);
  const auto li =
      Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").MaxMemory(64).Build();
  check.template operator()<double, double>(li, AoRepresentation::kSpherical,
                                            2);
  check.template operator()<double, double>(li, AoRepresentation::kSpherical,
                                            1);
  check.template operator()<double, double>(li, AoRepresentation::kSpherical, 2,
                                            true);
  check.template operator()<double, C>(li, AoRepresentation::kSpherical, 4);
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, .75, .58)
                         .Atom("H", 0, -.75, .58)
                         .Basis("6-31g")
                         .MaxMemory(64)
                         .Build();
  check.template operator()<C, C>(water, AoRepresentation::kSpinor, 1);
  check.template operator()<C, C>(water, AoRepresentation::kSpinor, 1, true);
  check.template operator()<double, double>(he, AoRepresentation::kSpherical, 1,
                                            false, JKAlgorithm::kInCore);
  check.template operator()<double, double>(li, AoRepresentation::kSpherical, 2,
                                            true, JKAlgorithm::kInCore);
  check.template operator()<double, C>(li, AoRepresentation::kSpherical, 4,
                                       false, JKAlgorithm::kInCore);
  check.template operator()<C, C>(water, AoRepresentation::kSpinor, 1, false,
                                  JKAlgorithm::kInCore);
  // The scalar bridge requires at least one spatial AO per local worker.
  if (static_cast<std::size_t>(context.Policy().max_threads) <=
      water.NumAOs(AoRepresentation::kSpherical)) {
    for (bool hermitian : {false, true}) {
      check.template operator()<C, C>(water, AoRepresentation::kSpinor, 1,
                                      hermitian, JKAlgorithm::kDirect, true);
    }
  }
  local.Close();
  context.Close();
  runtime.Shutdown();
}

template <class Work = JKWorkspace<double>, bool report_external = true>
struct SCFFailingJK {
  Work& work;
  bool fail = false;
  bool wrong_key = false;
  std::size_t extra_external = 0;
  auto Frame() const {
    return work.Frame();
  }
  auto RightHandSides() const {
    return work.RightHandSides();
  }
  auto DirectTaskIdentity() const {
    auto key = work.DirectTaskIdentity();
    if (wrong_key) {
      key[0] ^= 1;
    }
    return key;
  }
  template <class... Args>
  auto DirectTaskCount(Args&&... args) const {
    return work.DirectTaskCount(std::forward<Args>(args)...);
  }
  template <class... Args>
  auto DirectTaskBatches(Args&&... args) const {
    return work.DirectTaskBatches(std::forward<Args>(args)...);
  }
  template <class Level>
  auto DirectShellQuartets(Level level) const {
    return work.DirectShellQuartets(level);
  }
  auto DirectTaskRepresentation() const {
    return work.DirectTaskRepresentation();
  }
  auto PreparedBytes() const {
    return ArraySizeAdd(work.PreparedBytes(), extra_external);
  }
  auto ExternalPayloadBytes() const
    requires report_external
  {
    return ArraySizeAdd(work.ExternalPayloadBytes(), extra_external);
  }
  template <class... Args>
  JKReport Compute(Args&&... args) {
    if (fail) {
      throw ArrayError(ArrayErrorCode::kBackend);
    }
    return work.Compute(std::forward<Args>(args)...);
  }
};

struct SCFResponseHamiltonian : X2C1e<X2COneBodyOptions{.uncontract = false}> {
  template <class Consume>
  auto WithJK(const Mole& owned, GtoRequest request, JKAlgorithm algorithm,
              ExecutionContext& context, std::size_t rhs, Consume&& consume,
              std::size_t limit) const {
    using C = std::complex<double>;
    const JKPlan<C> plan(owned.View(), request, algorithm, GtoSymmetry::kS1,
                         owned.GetAllocator(), context, limit);
    JKWorkspace<C> work(plan, rhs, owned.GetAllocator());
    SCFFailingJK<JKWorkspace<C>, false> provider{work};
    return consume(plan.Frame(), provider);
  }
};

TEST(CollectiveSCF, AdmissionWorkerAndRootFailuresExitTogether) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  auto local = context.Local(context.Policy());
  const auto molecule =
      Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").MaxMemory(32).Build();
  const auto allocator = molecule.GetAllocator();
  const auto frame = MakeAOFrame(molecule.View(), AoRepresentation::kSpherical);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     frame.representation};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  std::optional<JKPlan<double>> plan;
  std::optional<JKWorkspace<double>> work;
  context.Validate([&] {
    plan.emplace(molecule.View(), request, JKAlgorithm::kDirect,
                 GtoSymmetry::kS8, allocator, local);
    work.emplace(*plan, 1, allocator, EinsumExecutionPolicy{},
                 JKIntegralOrder::kNative, &local);
  });
  SCFFailingJK provider{*work};
  const int bad_rank = std::min(1, context.Size() - 1);
  BudgetAllocator limited(allocator, context.Rank() == bad_rank ? 0 : 1024);
  EXPECT_THROW((SCFJKService<double, SCFFailingJK<>>(
                   context, frame, 1, provider, limited.GetAllocator())),
               ArrayError);
  context.Require(true);
  if (context.Size() > 1) {
    auto wrong_frame = frame;
    if (context.Rank() == bad_rank) {
      wrong_frame.identity[0] ^= 1;
    }
    EXPECT_THROW((SCFJKService<double, SCFFailingJK<>>(context, wrong_frame, 1,
                                                       provider, allocator)),
                 ArrayError);
    context.Require(true);
    provider.wrong_key = context.Rank() == bad_rank;
    EXPECT_THROW((SCFJKService<double, SCFFailingJK<>>(context, frame, 1,
                                                       provider, allocator)),
                 ArrayError);
    provider.wrong_key = false;
    context.Require(true);
  }
  for (int failure = 0; failure < 5; ++failure) {
    SCFJKService<double, SCFFailingJK<>> service(context, frame, 1, provider,
                                                 allocator);
    std::array<double, 1> d{2}, j{7}, k{9};
    const std::array input{DensityView<double>{frame, {d, {1, 1}}}};
    const std::array output{JKOutput<double>{{j, {1, 1}}, {k, {1, 1}}}};
    provider.fail = failure == 1 && context.Rank() == bad_rank;
    provider.wrong_key = failure == 4 && context.Rank() == bad_rank;
    EXPECT_THROW(service.Run([&](auto& jk) {
      if (failure == 0) {
        throw std::bad_alloc();
      }
      if (failure == 3) {
        auto invalid = input;
        invalid[0].frame.identity[0] ^= 1;
        jk.Compute(invalid, output);
      } else {
        jk.Compute(input, output);
      }
      throw ArrayError(ArrayErrorCode::kNumeric);
    }),
                 ArrayError);
    if (failure != 2) {
      EXPECT_EQ(j[0], 7);
      EXPECT_EQ(k[0], 9);
    }
    context.Require(true);
  }
  local.Close();
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, RkbStagingPreservesCoupledAndPauliTaskDomains) {
  using C = std::complex<double>;
  using Service = SCFJKService<C, RkbJKWorkspace, DiracCoulombLevel::kSSSS>;
  static_assert(SCFJKCapabilities<Service>::kResponseKind ==
                SCFResponseKind::kExactEnergyHessian);
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  auto local = context.Local(context.Policy());
  const auto check = [&](const Mole& molecule, DiracInteraction interaction,
                         RkbCoulomb coulomb, std::size_t rhs, bool with_ssss,
                         bool cache,
                         JKAlgorithm algorithm = JKAlgorithm::kDirect) {
    BudgetAllocator tracked(molecule.GetAllocator());
    const auto allocator = tracked.GetAllocator();
    const DiracOptions options{
        .light_speed = .5, .interaction = interaction, .with_ssss = with_ssss};
    const auto frame = MakeAOFrame(molecule.View(), AoRepresentation::kSpinor,
                                   AOFrameLayout::kRkb, 1.);
    const auto n = frame.dimension, square = n * n;
    auto values = GtoAllocate<C>(allocator, 9 * rhs * square);
    auto density = values.Span().first(rhs * square);
    auto actual = values.Span().subspan(rhs * square, 2 * rhs * square);
    auto expected = values.Span().last(6 * rhs * square);
    for (std::size_t i = 0; i < density.size(); ++i) {
      density[i] = {std::sin(.3 * double(i + 1)), std::cos(.2 * double(i + 2))};
    }
    std::array<DensityView<C>, 2> inputs;
    std::array<JKOutput<C>, 2> outputs;
    for (std::size_t h = 0; h < rhs; ++h) {
      const auto stride = static_cast<std::ptrdiff_t>(n);
      inputs[h] = {frame,
                   {density.subspan(h * square, square),
                    {n, n},
                    {-stride, 1},
                    (n - 1) * n,
                    true}};
      outputs[h] = {
          {{actual.subspan(2 * h * square, square)}, {n, n}, {1, stride}},
          {{actual.subspan((2 * h + 1) * square, square)},
           {n, n},
           {-stride, 1},
           (n - 1) * n}};
    }
    GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor};
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    // The large reference is transient and is gone before service admission.
    // Its full-domain physical contraction is independently checked in jk_test.
    SCFCollectivePhase(context, [&] {
      if (context.Rank() == 0) {
        const RkbJKPlan oracle_plan(molecule.View(), request,
                                    JKAlgorithm::kInCore, options, allocator,
                                    local, molecule.MaxMemoryBytes(), coulomb);
        RkbJKWorkspace oracle(oracle_plan, rhs, allocator);
        for (std::size_t stage = 0; stage < 3; ++stage) {
          std::array<JKOutput<C>, 2> target;
          for (std::size_t h = 0; h < rhs; ++h) {
            const auto begin = (2 * stage * rhs + 2 * h) * square;
            target[h] = {{expected.subspan(begin, square), {n, n}},
                         {expected.subspan(begin + square, square), {n, n}}};
          }
          oracle.Compute(
              std::span(inputs).first(rhs), std::span(target).first(rhs), true,
              true, GtoWrite::kAssign, static_cast<DiracCoulombLevel>(stage));
        }
      }
    });
    std::optional<RkbJKPlan> plan;
    std::optional<RkbJKWorkspace> work;
    SCFCollectivePhase(context, [&] {
      plan.emplace(molecule.View(), request, algorithm, options, allocator,
                   local, molecule.MaxMemoryBytes(), coulomb);
      work.emplace(
          *plan, rhs, allocator,
          JKContractionPolicy(algorithm, GtoSymmetry::kS1, rhs, local.Policy()),
          &local);
      if (cache) {
        (void)work->CacheSSSS();
      }
    });
    Service service(context, frame, rhs, *work, allocator,
                    molecule.MaxMemoryBytes(), values.Bytes());
    const auto allocations = tracked.Stats().allocations;
    service.Run([&](auto& jk) {
      for (std::size_t stage = 0; stage < 3; ++stage) {
        const auto level = static_cast<DiracCoulombLevel>(stage);
        FillInto(outputs[0].j, C{std::numeric_limits<double>::quiet_NaN()});
        const auto verify = [&](double factor) {
          double maximum = 0, error = 0, norm = 0;
          for (std::size_t h = 0; h < rhs; ++h) {
            for (std::size_t part = 0; part < 2; ++part) {
              const auto out = part ? outputs[h].k : outputs[h].j;
              for (std::size_t p = 0; p < n; ++p) {
                for (std::size_t q = 0; q < n; ++q) {
                  const auto ref =
                      expected[(2 * stage * rhs + 2 * h + part) * square +
                               p * n + q];
                  const auto delta = std::abs(out.At({p, q}) / factor - ref);
                  maximum = std::max(maximum, delta);
                  error = std::hypot(error, delta);
                  norm = std::hypot(norm, std::abs(ref));
                }
              }
            }
          }
          EXPECT_LT(maximum, 1e-9);
          EXPECT_LT(error / std::max(1., norm), 5e-12);
          msg::println(
              "RKB MPI n={} rhs={} stage={} cache={} max={:.3e} norm={:.3e}", n,
              rhs, stage, cache, maximum, error / std::max(1., norm));
        };
        const auto report = jk.Compute(std::span(inputs).first(rhs),
                                       std::span(outputs).first(rhs), true,
                                       true, GtoWrite::kAssign, level);
        EXPECT_EQ(report.integral_batches,
                  work->TaskBatches({0, work->TaskCount(level)}, level));
        verify(1);
        jk.Compute(std::span(inputs).first(rhs), std::span(outputs).first(rhs),
                   true, false, GtoWrite::kAccumulate, level);
        jk.Compute(std::span(inputs).first(rhs), std::span(outputs).first(rhs),
                   false, true, GtoWrite::kAccumulate, level);
        verify(2);
      }
    });
    EXPECT_EQ(service.Requests(), 9);
    EXPECT_EQ(tracked.Stats().allocations, allocations);
    CheckTaskOwners(context, service.LocalTasks(), work->TaskCount());
  };
  const auto small =
      Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").MaxMemory(32).Build();
  check(small, DiracInteraction::kCoulomb, RkbCoulomb::kFull, 1, true, false);
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nHe S\n.8 .7 .2\n.2 .3 .9\nHe P\n.7 .6 .2\n.15 .4 "
      ".8\nEND",
      "mpi-rkb", SystemAllocator());
  ASSERT_TRUE(basis);
  const std::array bases{basis.Value().View()};
  const std::array assignments{CenterBasis{2, 0}, CenterBasis{2, 0}};
  const std::array centers{
      NuclearCenter{{0, 0, 0}, 2, NuclearModel::kPoint, 0},
      NuclearCenter{{.3, -.2, 1.7}, 2, NuclearModel::kPoint, 0}};
  const Mole pair(assignments, bases, centers, 0, LengthUnit::kBohr,
                  SystemAllocator(), 112);
  check(pair, DiracInteraction::kCoulomb, RkbCoulomb::kFull, 1, true, false);
  check(pair, DiracInteraction::kCoulomb, RkbCoulomb::kFull, 1, true, true);
  check(pair, DiracInteraction::kCoulomb, RkbCoulomb::kFull, 1, false, false);
  const Mole atom(
      std::span(assignments).first(1), bases, std::span(centers).first(1), 0,
      LengthUnit::kBohr, SystemAllocator(),
      std::max(64UZ, 32UZ * ThreadingFor(context.Policy()).outer_threads));
  for (auto interaction : {DiracInteraction::kCoulomb, DiracInteraction::kGaunt,
                           DiracInteraction::kBreit}) {
    check(atom, interaction, RkbCoulomb::kFull, 2, true, false);
    check(atom, interaction, RkbCoulomb::kSpinFree, 2, false, false);
  }
  for (auto interaction : {DiracInteraction::kCoulomb, DiracInteraction::kGaunt,
                           DiracInteraction::kBreit}) {
    check(atom, interaction, RkbCoulomb::kFull, 1, true, false,
          JKAlgorithm::kInCore);
  }
  local.Close();
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, RkbRequestFailuresDoNotPublishAndExitTogether) {
  using C = std::complex<double>;
  using Service =
      SCFJKService<C, SCFFailingJK<RkbJKWorkspace>, DiracCoulombLevel::kSSSS>;
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  auto local = context.Local(context.Policy());
  const auto molecule =
      Mole::Create().Atom("He", 0, 0, 0).Basis("sto-3g").MaxMemory(32).Build();
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const auto allocator = molecule.GetAllocator();
  const RkbJKPlan plan(molecule.View(), request, JKAlgorithm::kDirect,
                       DiracOptions{}, allocator, local);
  RkbJKWorkspace work(plan, 1, allocator, {}, &local);
  SCFFailingJK provider{work};
  const auto frame = work.Frame();
  ASSERT_EQ(frame.dimension, 4);
  std::array<C, 16> density{}, j{}, k{};
  density.fill(C{.25, .3});
  const std::array input{DensityView<C>{frame, {density, {4, 4}}}};
  const std::array output{JKOutput<C>{{j, {4, 4}}, {k, {4, 4}}}};
  const auto bad = std::min(1, context.Size() - 1);
  for (int failure = 0; failure < 3; ++failure) {
    Service service(context, frame, 1, provider, allocator);
    j.fill(C{7});
    k.fill(C{9});
    provider.fail = failure == 0 && context.Rank() == bad;
    provider.wrong_key = failure == 2 && context.Rank() == bad;
    EXPECT_THROW(service.Run([&](auto& jk) {
      jk.Compute(input, output, true, true, GtoWrite::kAssign,
                 failure == 1 ? static_cast<DiracCoulombLevel>(255)
                              : DiracCoulombLevel::kSSLL);
    }),
                 ArrayError);
    provider.fail = provider.wrong_key = false;
    for (auto value : j)
      EXPECT_EQ(value, C{7});
    for (auto value : k)
      EXPECT_EQ(value, C{9});
    context.Require(true);
  }
  local.Close();
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, MolecularRunMatchesLocalAndResultOutlivesRuntime) {
  std::optional<SCFResult<std::complex<double>>> saved;
  {
    Runtime runtime(SCFTestRuntimeOptions());
    ExecutionContext context(runtime, SCFTestPolicy());
    const auto h2 = Mole::Create()
                        .Atom("H", 0, 0, 0)
                        .Atom("H", 0, 0, 1.4)
                        .Bohr()
                        .Basis("sto-3g")
                        .MaxMemory(32)
                        .Build();
    const auto li = Mole::Create()
                        .Atom("Li", 0, 0, 0)
                        .Basis("sto-3g")
                        .MaxMemory(32)
                        .Build();
    const auto check = [&](auto&& method, const auto& hamiltonian,
                           JKAlgorithm algorithm = JKAlgorithm::kDirect) {
      method.WithBackend(GtoBackend::kLibcint)
          .WithJK(algorithm)
          .WithExecution(context.Policy());
      const auto reference = method.Run(hamiltonian);
      const auto result = method.Run(context, hamiltonian);
      CompareSCF(result, reference);
      EXPECT_EQ(method.LatestResult().Density().Storage().data(),
                result.Density().Storage().data());
      if (context.Rank() == 0) {
        msg::println<0>(
            "SCF-run ranks={} channels={} n={} energy={:.15f} gradient={:.3e}",
            context.Size(), result.Channels(), result.Frame().dimension,
            result.Report().energy, result.Report().gradient_norm);
      }
      return result;
    };
    check(RHF(h2), NonrelativisticOneBody{});
    check(UHF(li), NonrelativisticOneBody{});
    check(ROHF(li), NonrelativisticOneBody{});
    check(GHF(li), NonrelativisticOneBody{});
    check(RHF(h2), NonrelativisticOneBody{}, JKAlgorithm::kInCore);
    check(UHF(li), NonrelativisticOneBody{}, JKAlgorithm::kInCore);
    check(ROHF(li), NonrelativisticOneBody{}, JKAlgorithm::kInCore);
    check(GHF(li), NonrelativisticOneBody{}, JKAlgorithm::kInCore);
    X2CHF native(li);
    native.WithBackend(GtoBackend::kLibcint)
        .WithJK(JKAlgorithm::kDirect)
        .WithExecution(context.Policy());
    const auto odd_reference = native.Run(X2C1e<>{});
    const auto odd_distributed = native.Run(context, X2C1e<>{});
    ASSERT_TRUE(odd_distributed.Report().converged);
    EXPECT_NEAR(odd_distributed.Report().energy, odd_reference.Report().energy,
                1e-9);
    EXPECT_NEAR(odd_distributed.Report().electrons, 3, 1e-10);
    EXPECT_LT(odd_distributed.Report().gradient_norm, 1e-7);
    {
      // Odd atomic X2C can select different orientations in a degenerate
      // Kramers pair. Verify its actual Fock independently, then pin the same
      // initial physical density for the strict cross-rank D/F comparison.
      using C = std::complex<double>;
      const auto n = odd_distributed.Frame().dimension;
      auto local = context.Local();
      GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                         AoRepresentation::kSpinor};
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      const GtoPlan plan(request, li.View(), GtoSymmetry::kS1,
                         li.GetAllocator());
      auto values = GtoAllocate<C>(li.GetAllocator(), n * n * n * n);
      const NDArray<C, 4> eri(values.Span(), {n, n, n, n});
      plan.Into(li.View(), eri.AsDynamic(), li.GetAllocator(), local);
      const auto density = odd_distributed.Density();
      double error = 0;
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          auto fock = odd_distributed.Hcore().At({p, q});
          for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t s = 0; s < n; ++s) {
              fock += eri.At({p, q, r, s}) * density.At({s, r}) -
                      eri.At({p, r, s, q}) * density.At({r, s});
            }
          }
          error = std::max(error,
                           std::abs(fock - odd_distributed.Fock().At({p, q})));
        }
      }
      EXPECT_LT(error, 2e-11);
      if (context.Rank() == 0) {
        msg::println<0>("odd-X2C full-domain Fock max_abs={:.4e}", error);
      }
      local.Close();
    }
    const std::array odd_input{DensityView<std::complex<double>>{
        native.Frame(), odd_reference.Density(), DensitySymmetry::kHermitian}};
    native.WithInitialDensity(odd_input);
    saved = check(native, X2C1e<>{});
    check(X2CHF(h2), X2CAMF<>{});
    // An actual complex, spin-mixed stationary density from a global SU(2)
    // rotation of the open-shell UHF reference, without projecting away ab/ba.
    const auto reference = UHF(li)
                               .WithBackend(GtoBackend::kLibcint)
                               .WithJK(JKAlgorithm::kDirect)
                               .Run();
    const auto n = reference.Frame().dimension;
    auto density =
        GtoAllocate<std::complex<double>>(li.GetAllocator(), 4 * n * n);
    const NDArray<std::complex<double>, 2> d(density.Span(), {2 * n, 2 * n});
    const auto c = std::cos(.4), s = std::sin(.4);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const auto a = reference.Density(0).At({i, j}),
                   b = reference.Density(1).At({i, j});
        d.At({i, j}) = c * c * a + s * s * b;
        d.At({n + i, n + j}) = s * s * a + c * c * b;
        d.At({i, n + j}) = {0, c * s * (b - a)};
        d.At({n + i, j}) = {0, c * s * (a - b)};
      }
    }
    GHF mixed(li);
    const std::array input{DensityView<std::complex<double>>{
        mixed.Frame(), d.AsConst(), DensitySymmetry::kHermitian}};
    mixed.WithInitialDensity(input);
    const auto complex_result = check(mixed, NonrelativisticOneBody{});
    double imaginary = 0;
    for (auto value : complex_result.Density().Storage()) {
      imaginary = std::max(imaginary, std::abs(value.imag()));
    }
    EXPECT_GT(imaginary, 1e-3);
    context.Close();
    runtime.Shutdown();
  }
  ASSERT_TRUE(saved);
  EXPECT_TRUE(saved->Report().converged);
  EXPECT_NEAR(saved->Report().energy, -7.3159550656905, 1e-9);
  EXPECT_EQ(saved->Molecule().NumAtoms(), 1U);
}

struct SCFFailingOneBody : NonrelativisticOneBody {
  template <class... Args>
  void Into(Args&&...) const {
    throw ArrayError(ArrayErrorCode::kBackend);
  }
};

TEST(CollectiveSCF, ConvergenceStrategiesUseTheSharedDistributedResponse) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("He", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Charge(1)
                            .Basis("sto-3g")
                            .MaxMemory(64)
                            .Build();
  const auto check = [&]<class Backend>(Backend&& method, const auto& h) {
    method.WithBackend(GtoBackend::kLibcint)
        .WithJK(JKAlgorithm::kDirect)
        .WithExecution(context.Policy())
        .WithInitialGuess(InitialGuessKind::kCore);
    for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
      SCOPED_TRACE(static_cast<int>(algorithm));
      method.WithJK(algorithm);
      const auto bound = Method<
          std::remove_reference_t<decltype(h)>,
          typename std::decay_t<Backend>::WaveFunctionType>::Bind(h, method);
      SCFOptions controls;
      controls.max_cycles = 128;
      controls.energy_tolerance = 1e-12;
      controls.gradient_tolerance = controls.density_tolerance = 1e-9;
      method.WithOptions(controls);
      const auto reference = bound.Run();
      for (auto kind : {DIISKind::kCDIIS, DIISKind::kEDIIS, DIISKind::kADIIS}) {
        auto options = controls;
        options.diis = kind;
        options.diis_switch_gradient = 1e-4;
        method.WithOptions(options);
        const auto result = bound.Run(context);
        CompareSCF(result, reference);
        if (kind != DIISKind::kCDIIS) {
          EXPECT_GT(result.Report().energy_diis_steps, 0U);
          EXPECT_EQ(result.Report().diis_switches, 1U);
        }
        // The optimizer is root-local; a declined model follows the same
        // existing fallback while peers continue servicing physical Fock calls.
        if (kind == DIISKind::kEDIIS) {
          std::size_t calls = 0;
          auto decline = [&](auto&&...) {
            ++calls;
            return false;
          };
          const auto fallback = bound.RunWithMixingOptimizer(context, decline);
          CompareSCF(fallback, reference);
          EXPECT_EQ(fallback.Report().simplex_fallback_steps,
                    fallback.Report().energy_diis_steps);
          EXPECT_EQ(calls > 0, context.Rank() == 0);
        }
      }
      method.WithOptions(controls);
      const auto kdiis = bound.RunWithOptimizer(context, SCFKDIIS{});
      CompareSCF(kdiis, reference);
      EXPECT_GT(kdiis.Report().kdiis_steps, 0U);
      const auto newton = [&](const auto& optimizer) {
        const auto result = bound.RunWithOptimizer(context, optimizer);
        CompareSCF(result, reference);
        EXPECT_GT(result.Report().newton_steps, 0U);
        EXPECT_GT(result.Report().newton_hessian_calls, 0U);
      };
      SCFAH ah;
      ah.options.start_gradient = 1;
      newton(ah);
      newton(SCFCIAH{});
      newton(SCFTRAH{});
      newton(SCFAH::Automatic(
          {.minimum_cycles = 0, .window = 2, .maximum_cycles = 1}));
      auto soscf = controls;
      soscf.soscf.emplace();
      soscf.soscf->start_gradient = 1;
      method.WithOptions(soscf);
      const auto second_order = bound.Run(context);
      CompareSCF(second_order, reference);
      EXPECT_GT(second_order.Report().soscf_steps, 0U);
      method.WithOptions(controls);
      const auto smh = bound.RunWithSMH(context, SMHMicroOptions{}, 0);
      CompareSCF(smh, reference);
      EXPECT_GT(smh.Report().smh_calls, 0U);
    }
  };
  const auto spatial =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  check(RHF(molecule), spatial);
  check(UHF(molecule), spatial);
  check(ROHF(molecule), spatial);
  check(GHF(molecule), spatial);
  const auto x2c =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  check(X2CHF(molecule), x2c);
  check(DHF(molecule), MakeDiracElectronicHamiltonian<DiracOptions{}>());
#ifdef AUTOQC_USE_ZQUATEV
  check(KRHF(molecule), x2c);
  check(KRHF(molecule), MakeDiracElectronicHamiltonian<DiracOptions{}>());
#endif
  context.Close();
  runtime.Shutdown();
}

template <class T>
static void CompareStabilityRestart(const SCFStabilityResult<T>& actual,
                                    const SCFStabilityResult<T>& expected) {
  EXPECT_EQ(actual.reference.Frame(), expected.reference.Frame());
  EXPECT_EQ(actual.Channels(), expected.Channels());
  EXPECT_EQ(actual.step.accepted, expected.step.accepted);
  EXPECT_EQ(actual.step.stability.status, expected.step.stability.status);
  EXPECT_EQ(actual.step.stability.channel, expected.step.stability.channel);
  EXPECT_EQ(actual.step.evaluations, expected.step.evaluations);
  EXPECT_NEAR(actual.step.energy, expected.step.energy, 1e-9);
  EXPECT_EQ(actual.step.stability.eigen.solve.work.a_calls,
            expected.step.stability.eigen.solve.work.a_calls);
  ASSERT_EQ(actual.density.Size(), expected.density.Size());
  ASSERT_EQ(actual.coefficients.Size(), expected.coefficients.Size());
  double maximum = 0, error = 0, norm = 0;
  for (std::size_t i = 0; i < actual.density.Size(); ++i) {
    const auto delta =
        std::abs(actual.density.Span()[i] - expected.density.Span()[i]);
    maximum = std::max(maximum, delta);
    error = std::hypot(error, delta);
    norm = std::hypot(norm, std::abs(expected.density.Span()[i]));
  }
  EXPECT_LT(maximum, 1e-8);
  EXPECT_LT(error / std::max(1., norm), 1e-9);
  // Orbital phases are arbitrary; the occupied density and its energy are
  // physical.
  for (const auto value : actual.coefficients.Span()) {
    EXPECT_TRUE(std::isfinite(std::abs(value)));
  }
}

TEST(CollectiveSCF, CustomJKUsesExistingIteratorAndPhysicalModel) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("He", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Charge(1)
                            .Basis("sto-3g")
                            .MaxMemory(64)
                            .Build();
  const auto check = [&](auto&& method, const auto& model) {
    using MethodType = std::remove_reference_t<decltype(method)>;
    using A = typename MethodType::IntegralScalar;
    using T = typename MethodType::Scalar;
    method.WithBackend(GtoBackend::kLibcint)
        .WithJK(JKAlgorithm::kInCore)
        .WithExecution(context.Policy())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto reference = method.Run(model);
    std::size_t prepared = 0;
    const auto prepare = [&](const Mole& owned, GtoRequest request, JKAlgorithm,
                             ExecutionContext& local, std::size_t rhs,
                             auto&& consume) {
      ++prepared;
      EXPECT_EQ(local.Size(), 1);
      const JKPlan<A> plan(owned.View(), request, JKAlgorithm::kDirect,
                           MethodType::IntegralStorage(), owned.GetAllocator(),
                           local, owned.ResourceOwner()->AvailableBytes());
      JKWorkspace<A, T> workspace(
          plan, rhs, owned.GetAllocator(),
          JKContractionPolicy(JKAlgorithm::kDirect,
                              MethodType::IntegralStorage(), rhs,
                              local.Policy()),
          JKIntegralOrder::kNative, &local);
      return consume(plan.Frame(), workspace);
    };
    CompareSCF(method.RunWithJK(context, prepare, model), reference);
    EXPECT_EQ(prepared, 1U);
    if constexpr (std::same_as<MethodType, decltype(RHF(molecule))>) {
      CompareSCF(
          method.RunWithJK(context, prepare, model, SCFTRAH::Automatic()),
          reference);
      EXPECT_EQ(prepared, 2U);
    }
    if constexpr (std::same_as<MethodType, X2CHF>) {
      SCFOptions controls;
      controls.diis = DIISKind::kEDIIS;
      method.WithOptions(controls);
      std::size_t calls = 0;
      auto decline = [&](auto&&...) {
        ++calls;
        return false;
      };
      const auto mixed = method.RunWithOptimizer(context, nullptr, model,
                                                 decline, nullptr, prepare);
      CompareSCF(mixed, reference);
      EXPECT_EQ(prepared, 2U);
      EXPECT_EQ(calls > 0, context.Rank() == 0);
      EXPECT_GT(mixed.Report().energy_diis_steps, 0U);
      EXPECT_EQ(mixed.Report().simplex_fallback_steps,
                mixed.Report().energy_diis_steps);
    }
  };
  check(RHF(molecule), NonrelativisticOneBody{});
  check(UHF(molecule), NonrelativisticOneBody{});
  check(ROHF(molecule), NonrelativisticOneBody{});
  check(GHF(molecule), NonrelativisticOneBody{});
  check(X2CHF(molecule), X2C1e<>{});
#ifdef AUTOQC_USE_ZQUATEV
  check(KRHF(molecule), X2C1e<>{});
#endif
  const auto dirac = MakeDiracElectronicHamiltonian<DiracOptions{}>();
  DHF dhf(molecule);
  dhf.WithBackend(GtoBackend::kLibcint)
      .WithJK(JKAlgorithm::kDirect)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto bound =
      Method<const decltype(dirac), GhfWaveFunction>::Bind(dirac, dhf);
  const auto reference = bound.Run(context);
  std::size_t prepared = 0;
  const auto prepare = [&](const Mole& owned, GtoRequest request,
                           JKAlgorithm algorithm, const auto& model,
                           ExecutionContext& local, std::size_t rhs,
                           auto&& consume) {
    ++prepared;
    EXPECT_EQ(local.Size(), 1);
    if constexpr (requires {
                    model.WithJK(owned, request, algorithm, local, rhs,
                                 consume);
                  }) {
      return model.WithJK(owned, request, algorithm, local, rhs, consume,
                          owned.ResourceOwner()->AvailableBytes());
    } else {
      const RkbJKPlan plan(owned.View(), request, algorithm, model,
                           owned.GetAllocator(), local,
                           owned.ResourceOwner()->AvailableBytes());
      RkbJKWorkspace workspace(
          plan, rhs, owned.GetAllocator(),
          JKContractionPolicy(algorithm, GtoSymmetry::kS1, rhs, local.Policy()),
          &local);
      return consume(plan.Frame(), workspace);
    }
  };
  CompareSCF(bound.RunWithJK(context, prepare, SCFTRAH::Automatic()),
             reference);
  EXPECT_EQ(prepared, 1U);
  CompareSCF(bound.RunWithOptimizer(context, SCFTRAH::Automatic(), prepare),
             reference);
  EXPECT_EQ(prepared, 2U);
  const auto dhf_reference = dhf.Run();
  CompareSCF(dhf.RunWithJK(context, prepare), dhf_reference);
#ifdef AUTOQC_USE_ZQUATEV
  KRHF kr(molecule);
  kr.WithBackend(GtoBackend::kLibcint)
      .WithJK(JKAlgorithm::kDirect)
      .WithInitialGuess(InitialGuessKind::kCore);
  const DiracHamiltonian<> model;
  const auto kr_prepare = [&](const Mole& owned, GtoRequest request,
                              JKAlgorithm algorithm, ExecutionContext& local,
                              std::size_t rhs, auto&& consume) {
    return prepare(owned, request, algorithm, model, local, rhs, consume);
  };
  const auto kr_reference = kr.Run(model);
  CompareSCF(kr.RunWithJK(context, kr_prepare, model), kr_reference);
#endif
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, CustomPreparationFailuresAndInputSnapshotAreCoordinated) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("He", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Charge(1)
                            .Basis("sto-3g")
                            .MaxMemory(32)
                            .Build();
  RHF method(molecule);
  method.WithBackend(GtoBackend::kLibcint)
      .WithJK(JKAlgorithm::kDirect)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto previous = method.Run(context);
  int mode = 0;
  const bool target = context.Rank() == std::min(1, context.Size() - 1);
  const auto prepare = [&](const Mole& owned, GtoRequest request,
                           JKAlgorithm algorithm, ExecutionContext& local,
                           std::size_t rhs, auto&& consume) {
    if (target && mode == 1) {
      throw std::bad_alloc();
    }
    if (target && mode == 2) {
      return SCFReport{};
    }
    const JKPlan<double> plan(owned.View(), request, algorithm,
                              GtoSymmetry::kS8, owned.GetAllocator(), local);
    JKWorkspace<double> workspace(
        plan, rhs, owned.GetAllocator(),
        JKContractionPolicy(algorithm, GtoSymmetry::kS8, rhs, local.Policy()),
        JKIntegralOrder::kNative, &local);
    auto frame = plan.Frame();
    if (target && mode == 3) {
      frame.identity[0] ^= 1;
    }
    if (mode == 7) {
      method.WithInitialGuess(InitialGuessKind::kAtom);
    }
    const auto report = consume(frame, workspace);
    if (target && mode == 4) {
      return consume(frame, workspace);
    }
    if (target && mode == 5) {
      throw std::bad_alloc();
    }
    if (target && mode == 6) {
      try {
        (void)consume(frame, workspace);
      } catch (const ArrayError&) {
      }
    }
    return report;
  };
  for (mode = 1; mode <= 6; ++mode) {
    EXPECT_THROW(method.RunWithJK(context, prepare), ArrayError);
    EXPECT_EQ(method.LatestResult().Density().data(),
              previous.Density().data());
    context.Require(true);
  }
  mode = 0;
  SCFOptions options;
  options.damping = .1;
  method.WithOptions(options);
  EXPECT_THROW(method.RunWithJK(context, prepare, NonrelativisticOneBody{},
                                SCFTRAH::Automatic()),
               ArrayError);
  method.WithOptions(SCFOptions{});
  EXPECT_EQ(method.LatestResult().Density().data(), previous.Density().data());
  const auto fail_optimizer = [](auto&&...) -> SCFReport {
    throw std::bad_alloc();
  };
  EXPECT_THROW(method.RunWithJK(context, prepare, NonrelativisticOneBody{},
                                fail_optimizer),
               ArrayError);
  EXPECT_EQ(method.LatestResult().Density().data(), previous.Density().data());
  SCFCollectivePhase(context, [&] {
    const std::array input{DensityView<double>{
        previous.Frame(), previous.Density(), DensitySymmetry::kHermitian}};
    method.WithInitialDensity(input);
  });
  mode = 7;
  CompareSCF(method.RunWithJK(context, prepare), previous);
  EXPECT_EQ(previous.Report().initial_guess.atomic_calculations, 0U);
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, ExternalJKCapacityRemainsChargedDuringRootSolver) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("He", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Charge(1)
                            .Basis("sto-3g")
                            .MaxMemory(32)
                            .Build();
  RHF method(molecule);
  method.WithBackend(GtoBackend::kLibcint)
      .WithJK(JKAlgorithm::kDirect)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto previous = method.Run(context);
  const auto owner = molecule.ResourceOwner();
  const auto available = owner->AvailableBytes();
  const auto prepare = [&](const Mole& owned, GtoRequest request,
                           JKAlgorithm algorithm, ExecutionContext& local,
                           std::size_t rhs, auto&& consume) {
    const JKPlan<double> plan(owned.View(), request, algorithm,
                              GtoSymmetry::kS8, owned.GetAllocator(), local);
    JKWorkspace<double> work(plan, rhs, owned.GetAllocator(), {},
                             JKIntegralOrder::kNative, &local);
    SCFFailingJK provider{work};
    const auto remaining = owned.ResourceOwner()->AvailableBytes();
    ArrayRequire(remaining > 65536, ArrayErrorCode::kWorkspace);
    // Model declared third-party capacity without allocating it in the fixture.
    provider.extra_external = remaining - 65536;
    return consume(plan.Frame(), provider);
  };
  std::size_t calls = 0;
  const auto probe = [&](auto, auto, auto, const auto&, Allocator allocator,
                         std::size_t remaining, auto&&) -> SCFReport {
    ++calls;
    EXPECT_LE(remaining, 65536U);
    EXPECT_FALSE(Buffer<std::byte>::Create(allocator, 131072));
    throw ArrayError(ArrayErrorCode::kWorkspace);
  };
  EXPECT_THROW(
      method.RunWithJK(context, prepare, NonrelativisticOneBody{}, probe),
      ArrayError);
  EXPECT_EQ(calls, context.Rank() == 0 ? 1U : 0U);
  EXPECT_EQ(owner->AvailableBytes(), available);
  EXPECT_EQ(method.LatestResult().Density().data(), previous.Density().data());
  EXPECT_THROW(
      method.RunWithOptimizer(probe, NonrelativisticOneBody{}, prepare),
      ArrayError);
  EXPECT_EQ(calls, context.Rank() == 0 ? 2U : 1U);
  EXPECT_EQ(owner->AvailableBytes(), available);
  context.Require(true);
  context.Close();
  runtime.Shutdown();
}

#ifdef AUTOQC_USE_ZQUATEV
TEST(CollectiveSCF, OrbitalExternalCapacityIsReservedAndReleased) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, -.37)
                            .Atom("H", 0, 0, .37)
                            .Basis("sto-3g")
                            .MaxMemory(32)
                            .Build();
  KRHF method(molecule);
  const auto owner = molecule.ResourceOwner();
  const auto resources = AcquireDefaultResources();
  const auto available = owner->AvailableBytes();
  const auto live = resources->Stats().live_bytes;
  const auto check = [&](std::size_t external) {
    EXPECT_GT(external, 0U);
    const auto controlled = resources->Stats().live_bytes - live;
    EXPECT_EQ(available - owner->AvailableBytes(), controlled + external);
    const auto rest = owner->ReserveExternalBytes(owner->AvailableBytes());
    EXPECT_FALSE(Buffer<std::byte>::Create(molecule.GetAllocator(), 1));
  };
  const X2C1e<X2COneBodyOptions{.uncontract = false}> hamiltonian;
  const auto frame = hamiltonian.MakeFrame(molecule.View());
  const auto external =
      KramersGeneralizedEighWorkspace(frame.dimension).external_bytes;
  for (const bool fail : {false, true}) {
    const auto prepare = [&] {
      method.WithOrbitals(molecule, hamiltonian, 0, [&](const auto&) {
        check(external);
        if (fail) {
          throw ArrayError(ArrayErrorCode::kNumeric);
        }
      });
    };
    if (fail) {
      EXPECT_THROW(prepare(), ArrayError);
    } else {
      EXPECT_NO_THROW(prepare());
    }
    EXPECT_EQ(owner->AvailableBytes(), available);
    EXPECT_EQ(resources->Stats().live_bytes, live);
    const auto prepare_group = [&] {
      const SCFMolecularOrbitals<PointGroup::kCi, SCFIndependentOrbitals,
                                 RequireTimeReversal>
          orbitals(molecule, frame);
      check(orbitals.ExternalPayloadBytes());
      if (fail) {
        throw ArrayError(ArrayErrorCode::kNumeric);
      }
    };
    if (fail) {
      EXPECT_THROW(prepare_group(), ArrayError);
    } else {
      EXPECT_NO_THROW(prepare_group());
    }
    EXPECT_EQ(owner->AvailableBytes(), available);
    EXPECT_EQ(resources->Stats().live_bytes, live);
  }
  const auto reference = method.WithBackend(GtoBackend::kLibcint)
                             .WithInitialGuess(InitialGuessKind::kCore)
                             .Run(hamiltonian);
  std::size_t calls = 0;
  method.WithResponse(
      reference,
      [&](const auto&, std::size_t remaining) {
        ++calls;
        EXPECT_GT(remaining, 0U);
      },
      kMaxAllocation, SCFResponseHamiltonian{});
  EXPECT_EQ(calls, 1U);
}
#endif

#ifdef AUTOQC_USE_HDF5
TEST(CollectiveSCF, CheckpointPublishesOneFileAndRestartsAllRepresentations) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("He", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Charge(1)
                            .Basis("sto-3g")
                            .MaxMemory(64)
                            .Build();
  const auto check = [&](auto& method, const auto& bound) {
    method.WithBackend(GtoBackend::kLibcint)
        .WithJK(JKAlgorithm::kDirect)
        .WithExecution(context.Policy())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto reference = bound.Run(context);
    ASSERT_TRUE(reference.Report().converged);
    const auto path = SaveSCFCheckpoint(
        context, reference,
        context.Rank() == 0 ? AUTOQC_TEST_TMP_DIR : "/must-not-open-on-peer",
        "restart.chk", 1, 128);
    EXPECT_TRUE(path.View().ends_with("restart.chk"));
    StorageMatchText(context, path.View());
    for (const bool orbitals : {false, true}) {
      const auto restart = LoadSCFCheckpoint(
          context, bound,
          context.Rank() == 0 ? path.View() : "/not-visible-on-peer.chk", 128,
          orbitals);
      EXPECT_EQ(restart.Frame(), reference.Frame());
      EXPECT_EQ(restart.Identity(), reference.Identity());
      EXPECT_EQ(restart.PointGroupState().Empty(),
                reference.PointGroupState().Empty());
      if (!reference.PointGroupState().Empty()) {
        EXPECT_EQ(restart.PointGroupState().Group(),
                  reference.PointGroupState().Group());
      }
      for (std::size_t h = 0; h < reference.Channels(); ++h) {
        EXPECT_TRUE(std::ranges::equal(restart.Densities()[h].matrix.Storage(),
                                       reference.Density(h).Storage()));
        if (orbitals) {
          EXPECT_TRUE(std::ranges::equal(restart.Coefficients(h).Storage(),
                                         reference.Coefficients(h).Storage()));
          EXPECT_TRUE(std::ranges::equal(restart.Occupations(h),
                                         reference.Occupations(h)));
        } else {
          EXPECT_THROW(restart.Coefficients(h), ArrayError);
        }
      }
      SCFCollectivePhase(context, [&] { bound.WithRestart(restart); });
      const auto resumed = bound.Run(context);
      CompareSCF(resumed, reference);
    }
    const auto orbitals = LoadSCFOrbitals(context, bound, path.View(), 128);
    EXPECT_TRUE(std::ranges::equal(orbitals.Coefficients().shape(),
                                   reference.Coefficients().shape()));
    SCFCollectivePhase(context, [&] {
      if (context.Rank() == 0) {
        EXPECT_EQ(std::remove(path.CStr()), 0);
      }
    });
  };
  const auto spatial =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  UHF uhf(molecule);
  const auto unrestricted =
      Method<const decltype(spatial), UhfWaveFunction>::Bind(spatial, uhf);
  check(uhf, unrestricted);
  const auto native =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  X2CHF x2c(molecule);
  const auto spinor =
      Method<const decltype(native), GhfWaveFunction>::Bind(native, x2c);
  check(x2c, spinor);
  const auto dirac = MakeDiracElectronicHamiltonian<DiracOptions{}>();
  DHF dhf(molecule);
  const auto four =
      Method<const decltype(dirac), GhfWaveFunction>::Bind(dirac, dhf);
  check(dhf, four);
#ifdef AUTOQC_USE_ZQUATEV
  using Symmetry = SymmetrySpec<DoublePointGroupTable<PointGroup::kC2v>,
                                NoSpinRestriction, RequireTimeReversal>;
  KRHF kr(molecule);
  const auto paired =
      Method<const decltype(native), KrWaveFunction, Symmetry>::Bind(native,
                                                                     kr);
  check(kr, paired);
#endif
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, CheckpointFailuresKeepStateAndRestartOwnsItsMolecule) {
  std::optional<SCFRestart<double>> retained;
  {
    Runtime runtime(SCFTestRuntimeOptions());
    ExecutionContext context(runtime, SCFTestPolicy());
    const auto molecule = Mole::Create()
                              .Atom("Li", 0, 0, 0)
                              .Basis("sto-3g")
                              .MaxMemory(32)
                              .Build();
    UHF method(molecule);
    method.WithBackend(GtoBackend::kLibcint)
        .WithJK(JKAlgorithm::kDirect)
        .WithExecution(context.Policy())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto reference = method.Run(context);
    ASSERT_TRUE(reference.Report().converged);
    const auto path = SaveSCFCheckpoint(context, reference, AUTOQC_TEST_TMP_DIR,
                                        "restart.chk", 1, 128);
    EXPECT_THROW(SaveSCFCheckpoint(context, reference, AUTOQC_TEST_TMP_DIR,
                                   "../invalid.chk"),
                 ArrayError);
    EXPECT_THROW(
        LoadSCFCheckpoint(context, method, "/missing/autoqc-restart.chk", 128),
        ArrayError);
    if (context.Size() > 1) {
      {
        const auto wide = Mole::Create()
                              .Atom("Li", 0, 0, 0)
                              .Basis("sto-3g")
                              .MaxMemory(context.Rank() == 1 ? 1024 : 32)
                              .Build();
        const auto local = UHF(wide)
                               .WithBackend(GtoBackend::kLibcint)
                               .WithJK(JKAlgorithm::kDirect)
                               .WithInitialGuess(InitialGuessKind::kCore)
                               .Run();
        const auto resources = AcquireDefaultResources();
        const auto before = resources->Stats().allocations;
        EXPECT_THROW(SaveSCFCheckpoint(context, local, AUTOQC_TEST_TMP_DIR),
                     ArrayError);
        EXPECT_EQ(resources->Stats().allocations, before);
      }
      {
        const auto changed = Mole::Create()
                                 .Atom("Li", 0, 0, 0)
                                 .Basis("sto-3g")
                                 .Charge(context.Rank() == 1 ? 1 : 0)
                                 .MaxMemory(32)
                                 .Build();
        EXPECT_EQ(MakeAOFrame(changed.View(), reference.Frame().representation),
                  reference.Frame());
        const auto resources = AcquireDefaultResources();
        const auto before = resources->Stats().allocations;
        EXPECT_THROW(
            (SCFRestart<double>(context, changed, reference.Frame(),
                                reference.Identity(), reference.Channels(),
                                path.View(), 128)),
            ArrayError);
        EXPECT_EQ(resources->Stats().allocations, before);
      }
      method.WithSpin(context.Rank() == 1 ? -1 : 1);
      EXPECT_THROW(LoadSCFCheckpoint(context, method, path.View(), 128),
                   ArrayError);
      method.WithSpin(1);
      EXPECT_THROW(
          LoadSCFCheckpoint(context, method, path.View(), 128,
                            NonrelativisticOneBody{}, context.Rank() == 0),
          ArrayError);
      const auto owner = molecule.ResourceOwner();
      const auto resources = AcquireDefaultResources();
      const auto before = owner->AvailableBytes();
      std::size_t clone_bytes = 0, clone_allocations = 0;
      {
        const auto allocations = resources->Stats().allocations;
        const auto clone =
            molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr);
        clone_bytes = before - owner->AvailableBytes();
        clone_allocations = resources->Stats().allocations - allocations;
      }
      Buffer<std::byte> reserve;
      if (context.Rank() == 1) {
        reserve = GtoAllocate<std::byte>(molecule.GetAllocator(),
                                         owner->AvailableBytes() - clone_bytes);
        // Prove snapshot construction fits; the following receive payload
        // cannot.
        const auto clone =
            molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr);
        EXPECT_EQ(owner->AvailableBytes(), 0U);
      }
      const auto allocations = resources->Stats().allocations;
      EXPECT_THROW(LoadSCFCheckpoint(context, method, path.View(), 128),
                   ArrayError);
      if (context.Rank() == 1) {
        EXPECT_EQ(resources->Stats().allocations - allocations,
                  clone_allocations);
      }
    }
    EXPECT_EQ(method.LatestResult().Density().data(),
              reference.Density().data());
    {
      const auto restart = LoadSCFOrbitals(context, method, path.View(), 128);
      SCFCollectivePhase(context, [&] { method.WithRestart(restart); });
      CompareSCF(method.Run(context), reference);
    }
    retained.emplace(context, molecule, reference.Frame(), reference.Identity(),
                     reference.Channels(), path.View(), 128, false, true);
    SCFCollectivePhase(context, [&] {
      if (context.Rank() == 0) {
        EXPECT_EQ(std::remove(path.CStr()), 0);
      }
    });
    context.Close();
    runtime.Shutdown();
  }
  ASSERT_TRUE(retained);
  EXPECT_EQ(retained->Molecule().NumAtoms(), 1U);
  EXPECT_TRUE(std::isfinite(retained->Densities()[0].matrix.At({0, 0})));
  EXPECT_TRUE(std::isfinite(retained->Coefficients().At({0, 0})));
}
#endif

TEST(CollectiveSCF, StabilityRestartsAndInternalOptimizationOwnTheirResults) {
  std::optional<SCFStabilityResult<double>> saved;
  {
    Runtime runtime(SCFTestRuntimeOptions());
    ExecutionContext context(runtime, SCFTestPolicy());
    const auto molecule = Mole::Create()
                              .Atom("H", 0, 0, 0)
                              .Atom("H", 0, 0, 2.5)
                              .Basis("sto-3g")
                              .MaxMemory(32)
                              .Build();
    SCFOptions controls;
    controls.max_cycles = 128;
    controls.energy_tolerance = 1e-12;
    controls.gradient_tolerance = controls.density_tolerance = 1e-9;
    for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
      UHF method(molecule), local(molecule);
      for (auto* mf : {&method, &local}) {
        mf->WithBackend(GtoBackend::kLibcint)
            .WithJK(algorithm)
            .WithOptions(controls)
            .WithExecution(context.Policy())
            .WithInitialGuess(InitialGuessKind::kCore);
      }
      EXPECT_THROW(method.Stability(context), ArrayError);
      EXPECT_THROW(method.StableOPT(context), ArrayError);
      const auto reference = method.Run(context);
      const auto local_reference = local.Run();
      CompareSCF(reference, local_reference);
      const auto restart = method.Stability(context);
      CompareStabilityRestart(restart, local.Stability());
      EXPECT_EQ(restart.step.stability.status, SCFStabilityStatus::kUnstable);
      EXPECT_TRUE(restart.step.accepted);
      EXPECT_EQ(method.LatestResult().Density().data(),
                reference.Density().data());
      SCFStableOPTOptions options;
      options.max_cycles = 0;
      const auto exhausted = method.StableOPT(context, options);
      EXPECT_EQ(exhausted.status, SCFStableOPTStatus::kIterationLimit);
      EXPECT_EQ(exhausted.cycles, 0U);
      EXPECT_EQ(exhausted.energy_evaluations, 0U);
      options.max_cycles = 4;
      auto reject = options;
      reject.step.max_step = reject.step.minimum_step = 1000;
      reject.step.max_trials = 1;
      const auto rejected = method.StableOPT(context, reject);
      EXPECT_EQ(rejected.status, SCFStableOPTStatus::kStepRejected);
      EXPECT_EQ(method.LatestResult().Density().data(),
                reference.Density().data());
      const auto optimized = method.StableOPT(context, options);
      const auto expected = local.StableOPT(options);
      EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
      EXPECT_GT(optimized.cycles, 0U);
      EXPECT_GT(optimized.hessian_calls, 0U);
      EXPECT_LT(optimized.result.Report().energy,
                reference.Report().energy - .1);
      CompareSCF(optimized.result, expected.result);
      EXPECT_EQ(method.LatestResult().Density().data(),
                optimized.result.Density().data());
      CompareSCF(reference, local_reference);
      saved.emplace(method.Stability(context));
      EXPECT_EQ(saved->step.stability.status,
                SCFStabilityStatus::kNoInstabilityFound);
    }
    const auto atom = Mole::Create()
                          .Atom("He", 0, 0, 0)
                          .Basis("sto-3g")
                          .MaxMemory(32)
                          .Build();
    RHF method(atom);
    method.WithBackend(GtoBackend::kLibcint).WithJK(JKAlgorithm::kDirect);
    const auto reference = method.Run(context);
    const auto empty = method.Stability(context);
    EXPECT_EQ(empty.step.stability.status,
              SCFStabilityStatus::kNoInstabilityFound);
    EXPECT_EQ(empty.step.stability.eigen.solve.work.a_calls, 0U);
    EXPECT_FALSE(empty.step.accepted);
    EXPECT_NEAR(empty.Density().matrix.At({0, 0}),
                reference.Density().At({0, 0}), 1e-12);
    context.Close();
    runtime.Shutdown();
  }
  ASSERT_TRUE(saved);
  EXPECT_TRUE(std::isfinite(saved->Density().matrix.At({0, 0})));
  EXPECT_EQ(saved->reference.Molecule().NumAtoms(), 2U);
}

TEST(CollectiveSCF, ExplicitTargetStableOPTReusesTransitionsAndKeepsSnapshots) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 2.5)
                            .Basis("sto-3g")
                            .MaxMemory(64)
                            .Build();
  SCFOptions controls;
  controls.max_cycles = 128;
  controls.energy_tolerance = 1e-12;
  controls.gradient_tolerance = controls.density_tolerance = 1e-9;
  const auto configure = [&](auto& method, JKAlgorithm algorithm) {
    method.WithBackend(GtoBackend::kLibcint)
        .WithJK(algorithm)
        .WithOptions(controls)
        .WithExecution(context.Policy())
        .WithInitialGuess(InitialGuessKind::kCore);
  };
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
    RHF source(molecule), local_source(molecule);
    UHF target(molecule), local_target(molecule);
    configure(source, algorithm);
    configure(local_source, algorithm);
    configure(target, algorithm);
    configure(local_target, algorithm);
    const auto from =
        Method<const decltype(h), RhfWaveFunction>::Bind(h, source);
    const auto to = Method<const decltype(h), UhfWaveFunction>::Bind(h, target);
    const auto local_from =
        Method<const decltype(h), RhfWaveFunction>::Bind(h, local_source);
    const auto local_to =
        Method<const decltype(h), UhfWaveFunction>::Bind(h, local_target);
    const auto reference = from.Run(context);
    const auto local_reference = local_from.Run();
    const auto restart = from.Stability(context, to);
    CompareStabilityRestart(restart, local_from.Stability(local_to));
    EXPECT_EQ(restart.Channels(), 2U);
    EXPECT_TRUE(restart.step.accepted);
    SCFStableOPTOptions zero;
    zero.max_cycles = 0;
    zero.stability.channel = SCFStabilityChannel::kRHFSpinBreaking;
    const auto exhausted = from.StableOPT(context, to, zero);
    EXPECT_EQ(exhausted.cycles, 0U);
    EXPECT_FALSE(exhausted.changed_method);
    EXPECT_THROW(target.LatestResult(), ArrayError);
    const auto result = from.StableOPT(context, to);
    SCFStableOPTOptions options;
    options.stability.channel = SCFStabilityChannel::kRHFSpinBreaking;
    const auto expected = local_from.StableOPT(local_to, options);
    EXPECT_TRUE(result.changed_method);
    EXPECT_EQ(result.status, SCFStableOPTStatus::kNoInstabilityFound);
    CompareSCF(result.result, expected.result);
    EXPECT_EQ(source.LatestResult().Density().data(),
              reference.Density().data());
    CompareSCF(reference, local_reference);

    UHF uhf(molecule), serial_uhf(molecule);
    GHF ghf(molecule), serial_ghf(molecule);
    configure(uhf, algorithm);
    configure(serial_uhf, algorithm);
    configure(ghf, algorithm);
    configure(serial_ghf, algorithm);
    const auto saddle = uhf.Run(context);
    (void)serial_uhf.Run();
    CompareStabilityRestart(uhf.Stability(context, ghf),
                            serial_uhf.Stability(serial_ghf));
    const auto generalized = uhf.StableOPT(context, ghf);
    const auto serial = serial_uhf.StableOPT(serial_ghf);
    EXPECT_TRUE(generalized.changed_method);
    EXPECT_EQ(generalized.status, serial.status);
    EXPECT_NEAR(generalized.result.Report().energy,
                serial.result.Report().energy, 1e-9);
    EXPECT_EQ(uhf.LatestResult().Density().data(), saddle.Density().data());
    EXPECT_LT(generalized.result.Report().energy, saddle.Report().energy - .1);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, KramersReleaseKeepsTheElectronicSpaceAndSource) {
#ifdef AUTOQC_USE_ZQUATEV
  using C = std::complex<double>;
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 2.5)
                            .Basis("sto-3g", 0)
                            .MaxMemory(64)
                            .Build();
  const auto check = [&]<class Target>(const auto& h) {
    for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
      KRHF source(molecule);
      Target target(molecule);
      SCFOptions controls;
      controls.max_cycles = 128;
      controls.energy_tolerance = 1e-12;
      controls.gradient_tolerance = controls.density_tolerance = 1e-9;
      const auto configure = [&](auto& method) {
        method.WithBackend(GtoBackend::kLibcint)
            .WithJK(algorithm)
            .WithOptions(controls)
            .WithExecution(context.Policy())
            .WithInitialGuess(InitialGuessKind::kCore);
      };
      configure(source);
      configure(target);
      const auto reference = source.Run(context, h);
      ASSERT_TRUE(reference.Report().converged);
      EXPECT_EQ(source.Stability(context, SCFStabilityOptions{}, h)
                    .step.stability.status,
                SCFStabilityStatus::kNoInstabilityFound);
      const auto candidate = source.Stability(context, target, {}, h);
      CompareStabilityRestart(candidate, source.Stability(target, {}, h));
      EXPECT_TRUE(candidate.step.accepted);
      EXPECT_EQ(candidate.step.stability.status, SCFStabilityStatus::kUnstable);
      const auto n = reference.Frame().dimension;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          C density{};
          for (std::size_t k = 0; k < reference.Report().rank; ++k) {
            density += candidate.coefficients.Span()[i * n + k] *
                       reference.Occupations()[k] *
                       std::conj(candidate.coefficients.Span()[j * n + k]);
          }
          EXPECT_NEAR(std::abs(density - candidate.Density().matrix.At({i, j})),
                      0, 2e-13);
          if constexpr (std::derived_from<Target, RkbSCFOrbitals>) {
            if (j < n / 2) {
              EXPECT_EQ(candidate.coefficients.Span()[i * n + j],
                        reference.Coefficients().At({i, j}));
            }
          }
        }
      }
      SCFStableOPTOptions options;
      options.max_cycles = 0;
      EXPECT_FALSE(
          source.StableOPT(context, target, options, h).changed_method);
      EXPECT_THROW(target.LatestResult(), ArrayError);
      options.max_cycles = 4;
      const auto optimized = source.StableOPT(context, target, options, h);
      EXPECT_TRUE(optimized.changed_method);
      EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
      EXPECT_TRUE(optimized.result.Report().converged);
      EXPECT_LT(optimized.result.Report().energy,
                reference.Report().energy - .1);
      EXPECT_LT(optimized.result.Report().gradient_norm, 1e-7);
      EXPECT_EQ(source.LatestResult().Density().data(),
                reference.Density().data());
      EXPECT_EQ(target.LatestResult().Density().data(),
                optimized.result.Density().data());
      options.max_cycles = 0;
      EXPECT_FALSE(
          source.StableOPT(context, target, options, h).changed_method);
      EXPECT_EQ(target.LatestResult().Density().data(),
                optimized.result.Density().data());
    }
  };
  check.template operator()<X2CHF>(
      X2C1e<X2COneBodyOptions{.uncontract = false}>{});
  check.template operator()<DHF<>>(DiracHamiltonian<>{});
  context.Close();
  runtime.Shutdown();
#endif
}

TEST(CollectiveSCF, RealToComplexStableOPTPreservesRestrictedOccupations) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 2.5, 0, 0)
                            .Atom("H", 2.5, 2.5, 0)
                            .Atom("H", 0, 2.5, 0)
                            .Basis("sto-3g")
                            .MaxMemory(64)
                            .Build();
  for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
    RHF source(molecule);
    ComplexRHF target(molecule);
    SCFOptions controls;
    controls.max_cycles = 128;
    controls.energy_tolerance = 1e-12;
    controls.gradient_tolerance = controls.density_tolerance = 1e-9;
    const auto configure = [&](auto& method) {
      method.WithBackend(GtoBackend::kLibcint)
          .WithJK(algorithm)
          .WithOptions(controls)
          .WithExecution(context.Policy())
          .WithInitialGuess(InitialGuessKind::kCore);
    };
    configure(source);
    configure(target);
    const auto reference = source.RunWithOptimizer(context, SCFCIAH{});
    ASSERT_TRUE(reference.Report().converged);
    SCFStableOPTOptions options;
    options.max_cycles = 1;
    options.stability.channel = SCFStabilityChannel::kRHFRealToComplex;
    options.stability.eigen.nroots = options.stability.eigen.block_size =
        options.stability.eigen.max_subspace =
            options.stability.eigen.restart_keep = 32;
    const auto candidate = source.Stability(context, target, options.stability);
    EXPECT_TRUE(candidate.step.accepted);
    EXPECT_NEAR(candidate.step.stability.root.value, -.001963630145774, 1e-10);
    const auto optimized = source.StableOPT(context, target, options);
    EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
    EXPECT_TRUE(optimized.changed_method);
    EXPECT_EQ(optimized.cycles, 1U);
    EXPECT_TRUE(optimized.result.Report().converged);
    EXPECT_NEAR(optimized.result.Report().energy, -1.401098906928518, 1e-9);
    EXPECT_LT(optimized.result.Report().gradient_norm, 1e-9);
    double imaginary = 0;
    for (const auto occupation : optimized.result.Occupations()) {
      EXPECT_TRUE(occupation == 0 || occupation == 2);
    }
    for (const auto value : optimized.result.Density().Storage()) {
      imaginary = std::max(imaginary, std::abs(value.imag()));
    }
    EXPECT_GT(imaginary, .01);
    EXPECT_EQ(source.LatestResult().Density().data(),
              reference.Density().data());
    EXPECT_EQ(target.LatestResult().Density().data(),
              optimized.result.Density().data());
  }
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, ROHFReleaseUsesTheUnrestrictedPhysicalGradient) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("O", 0, 0, 0)
                            .Atom("H", 0, 0, .97)
                            .Basis("sto-3g")
                            .MaxMemory(64)
                            .Build();
  for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
    ROHF source(molecule);
    UHF target(molecule);
    SCFOptions controls;
    controls.max_cycles = 128;
    controls.energy_tolerance = 1e-12;
    controls.gradient_tolerance = controls.density_tolerance = 1e-9;
    const auto configure = [&](auto& method) {
      method.WithBackend(GtoBackend::kLibcint)
          .WithJK(algorithm)
          .WithOptions(controls)
          .WithExecution(context.Policy());
    };
    configure(source);
    configure(target);
    const auto reference = source.Run(context);
    ASSERT_TRUE(reference.Report().converged);
    const auto candidate = source.Stability(context, target);
    EXPECT_EQ(candidate.step.stability.status,
              SCFStabilityStatus::kNotStationary);
    EXPECT_GT(candidate.step.stability.gradient_norm, .01);
    EXPECT_TRUE(candidate.step.accepted);
    const auto optimized = source.StableOPT(context, target);
    EXPECT_TRUE(optimized.changed_method);
    EXPECT_TRUE(optimized.result.Report().converged);
    EXPECT_LT(optimized.result.Report().energy,
              reference.Report().energy - 1e-5);
    EXPECT_EQ(source.LatestResult().Density().data(),
              reference.Density().data());
    EXPECT_EQ(target.LatestResult().Density().data(),
              optimized.result.Density().data());
  }
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, SubgroupStableOPTReleasesOnlyTheRequestedConstraints) {
#ifdef AUTOQC_USE_ZQUATEV
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, -1.25)
                            .Atom("H", 0, 0, 1.25)
                            .Basis("sto-3g", 1)
                            .MaxMemory(96)
                            .Build();
  const auto check = [&]<class Target>(const auto& h) {
    using H = std::remove_cvref_t<decltype(h)>;
    using Parent = SymmetrySpec<DoublePointGroupTable<PointGroup::kD2h>,
                                NoSpinRestriction, RequireTimeReversal>;
    using Subgroup = SymmetrySpec<DoublePointGroupTable<PointGroup::kC2>,
                                  NoSpinRestriction, NoTimeReversalReduction>;
    KRHF paired(molecule);
    Target general(molecule);
    SCFOptions controls;
    controls.max_cycles = 128;
    controls.energy_tolerance = 1e-12;
    controls.gradient_tolerance = controls.density_tolerance = 1e-9;
    const auto configure = [&](auto& method) {
      method.WithBackend(GtoBackend::kLibcint)
          .WithJK(JKAlgorithm::kDirect)
          .WithOptions(controls)
          .WithExecution(context.Policy())
          .WithInitialGuess(InitialGuessKind::kCore);
    };
    configure(paired);
    configure(general);
    const auto source =
        Method<const H, KrWaveFunction, Parent>::Bind(h, paired);
    const auto target =
        Method<const H, GhfWaveFunction, Subgroup>::Bind(h, general);
    const auto reference = source.Run(context);
    ASSERT_TRUE(reference.Report().converged);
    EXPECT_EQ(source.Stability(context).step.stability.status,
              SCFStabilityStatus::kNoInstabilityFound);
    const auto candidate = source.Stability(context, target);
    EXPECT_EQ(candidate.step.stability.status, SCFStabilityStatus::kUnstable);
    EXPECT_EQ(candidate.reference.PointGroupState().Group(), PointGroup::kC2);
    const auto optimized = source.StableOPT(context, target);
    EXPECT_TRUE(optimized.changed_method);
    EXPECT_TRUE(optimized.result.Report().converged);
    ASSERT_TRUE(optimized.external_stability.has_value());
    EXPECT_EQ(optimized.external_stability->status,
              SCFStabilityStatus::kUnstable);
    EXPECT_LT(optimized.result.Report().energy,
              reference.Report().energy - .01);
    EXPECT_EQ(optimized.result.Identity(), target.Identity());
    EXPECT_EQ(optimized.result.PointGroupState().Group(), PointGroup::kC2);
    EXPECT_FALSE(optimized.result.PointGroupState().RequiresTimeReversal());
    EXPECT_EQ(paired.LatestResult().Density().data(),
              reference.Density().data());
    EXPECT_EQ(general.LatestResult().Density().data(),
              optimized.result.Density().data());
  };
  const auto native =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  check.template operator()<X2CHF>(native);
  check.template operator()<DHF<>>(
      MakeDiracElectronicHamiltonian<DiracOptions{}>());
  context.Close();
  runtime.Shutdown();
#endif
}

TEST(CollectiveSCF, StabilityPublicationAndControlFailuresKeepStateUsable) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 2.5)
                            .Basis("sto-3g")
                            .MaxMemory(32)
                            .Build();
  UHF method(molecule);
  method.WithBackend(GtoBackend::kLibcint)
      .WithJK(JKAlgorithm::kDirect)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = method.Run(context);
  const auto same = [&] {
    EXPECT_EQ(method.LatestResult().Density().data(),
              reference.Density().data());
    context.Require(true);
  };
  SCFStableOPTOptions invalid;
  invalid.stability.eigen.max_subspace = 0;
  EXPECT_THROW(method.StableOPT(context, invalid), ArrayError);
  same();
  if (context.Size() > 1) {
    auto mismatch = SCFStableOPTOptions{};
    mismatch.max_cycles += context.Rank() == 0;
    EXPECT_THROW(method.StableOPT(context, mismatch), ArrayError);
    same();
  }
  {
    std::optional<SCFStabilityResult<double>> candidate;
    if (context.Rank() == 0) {
      candidate.emplace(method.Stability());
    }
    Buffer<std::byte> reserve;
    if (context.Rank() == std::min(1, context.Size() - 1) &&
        context.Size() > 1) {
      const auto available = molecule.ResourceOwner()->AvailableBytes();
      auto buffer = Buffer<std::byte>::CreateForOverwrite(
          molecule.GetAllocator(), available - 1);
      ASSERT_TRUE(buffer);
      reserve = std::move(buffer).Value();
    } else if (context.Size() == 1) {
      candidate.reset();
    }
    EXPECT_THROW(PublishStabilityRestart(context, reference, candidate,
                                         molecule.MaxMemoryBytes()),
                 ArrayError);
    same();
  }
  {
    Buffer<std::byte> reserve;
    if (context.Rank() == std::min(1, context.Size() - 1)) {
      auto allocation = Buffer<std::byte>::CreateForOverwrite(
          molecule.GetAllocator(),
          molecule.ResourceOwner()->AvailableBytes() - 64);
      ASSERT_TRUE(allocation);
      reserve = std::move(allocation).Value();
    }
    EXPECT_THROW(method.StableOPT(context), ArrayError);
    same();
  }
  const auto result = method.StableOPT(context);
  EXPECT_EQ(result.status, SCFStableOPTStatus::kNoInstabilityFound);
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, StandaloneResponsesMatchLocalForGeneralPerturbations) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("He", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Charge(1)
                            .Basis("sto-3g")
                            .MaxMemory(64)
                            .Build();
  const auto check = [&](auto&& method, const auto& hamiltonian) {
    using MethodType = std::remove_cvref_t<decltype(method)>;
    using T = typename MethodType::Scalar;
    method.WithBackend(GtoBackend::kLibcint)
        .WithExecution(context.Policy())
        .WithInitialGuess(InitialGuessKind::kCore);
    for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
      SCOPED_TRACE(static_cast<int>(algorithm));
      method.WithJK(algorithm);
      const auto bound =
          Method<std::remove_reference_t<decltype(hamiltonian)>,
                 typename MethodType::WaveFunctionType>::Bind(hamiltonian,
                                                              method);
      const auto reference = bound.Run(context);
      ASSERT_TRUE(reference.Report().converged);
      const auto n = reference.Frame().dimension;
      const auto count = reference.Channels() * n * n;
      auto values = GtoAllocate<T>(molecule.GetAllocator(), 3 * count);
      const auto source = values.Span().first(count);
      for (std::size_t i = 0; i < count; ++i) {
        if constexpr (std::same_as<T, double>) {
          source[i] = std::sin(static_cast<double>(i + 1));
        } else {
          source[i] = {std::sin(static_cast<double>(i + 1)),
                       std::cos(static_cast<double>(2 * i + 1))};
        }
      }
      const std::array shape{reference.Channels(), n, n};
      const NDArray<const T, 3> density(source, shape,
                                        {static_cast<std::ptrdiff_t>(n * n),
                                         static_cast<std::ptrdiff_t>(n), -1},
                                        n - 1);
      const NDArray<T, 3> expected(values.Span().subspan(count, count), shape),
          actual(values.Span().last(count), shape);
      const auto owner = molecule.ResourceOwner();
      const auto resources = AcquireDefaultResources();
      const auto available_before = owner->AvailableBytes();
      const auto live_before = resources->Stats().live_bytes;
      const auto check_admission = [&](std::size_t available) {
        const auto controlled = resources->Stats().live_bytes - live_before;
        const auto charged = available_before - owner->AvailableBytes();
        EXPECT_LE(available, owner->AvailableBytes());
        EXPECT_GE(charged, controlled);
        if (algorithm == JKAlgorithm::kDirect) {
          EXPECT_GT(charged, controlled);
        }
      };
      bound.WithResponse(reference,
                         [&](const auto& response, std::size_t available) {
                           check_admission(available);
                           response(reference.Frame(), density, expected);
                         });
      EXPECT_EQ(owner->AvailableBytes(), available_before);
      EXPECT_THROW(
          bound.WithResponse(reference,
                             [&](const auto&, std::size_t available) {
                               check_admission(available);
                               throw ArrayError(ArrayErrorCode::kNumeric);
                             }),
          ArrayError);
      EXPECT_EQ(owner->AvailableBytes(), available_before);
      std::size_t calls = 0;
      bound.WithResponse(context, reference,
                         [&](const auto& response, std::size_t available) {
                           ++calls;
                           EXPECT_GT(available, 0U);
                           for (int repeat = 0; repeat < 2; ++repeat) {
                             response(reference.Frame(), density, actual);
                           }
                         });
      EXPECT_EQ(calls, context.Rank() == 0 ? 1U : 0U);
      context.Broadcast(values.Span().last(count), 0);
      double maximum = 0, error = 0, norm = 0;
      for (std::size_t i = 0; i < count; ++i) {
        const auto a = values.Span()[2 * count + i];
        const auto b = values.Span()[count + i];
        maximum = std::max(maximum, std::abs(a - b));
        error = std::hypot(error, std::abs(a - b));
        norm = std::hypot(norm, std::abs(b));
      }
      EXPECT_LT(maximum, 1e-10);
      EXPECT_LT(error / std::max(1., norm), 1e-11);
      CompareStabilityRestart(bound.Stability(context), bound.Stability());
      const auto stable = bound.StableOPT(context);
      EXPECT_EQ(stable.cycles, 0U);
      EXPECT_EQ(stable.result.Density().data(), reference.Density().data());
      const auto local_stability = AnalyzeStability(bound, reference);
      const auto distributed_stability =
          AnalyzeStability(context, bound, reference);
      EXPECT_EQ(distributed_stability.status, local_stability.status);
      EXPECT_EQ(distributed_stability.channel, local_stability.channel);
      EXPECT_EQ(distributed_stability.domain.electronic_frame,
                local_stability.domain.electronic_frame);
      EXPECT_EQ(distributed_stability.domain.real_coordinates,
                local_stability.domain.real_coordinates);
      EXPECT_EQ(distributed_stability.domain.allow_time_reversal_breaking,
                local_stability.domain.allow_time_reversal_breaking);
      EXPECT_EQ(distributed_stability.root.verified,
                local_stability.root.verified);
      EXPECT_EQ(distributed_stability.eigen.solve.work.a_calls,
                local_stability.eigen.solve.work.a_calls);
      EXPECT_GT(distributed_stability.eigen.solve.work.a_calls, 0U);
      EXPECT_NEAR(distributed_stability.root.value, local_stability.root.value,
                  1e-9);
      EXPECT_NEAR(distributed_stability.root.residual,
                  local_stability.root.residual, 1e-9);
      EXPECT_EQ(method.LatestResult().Density().data(),
                reference.Density().data());
    }
  };
  const auto spatial =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  check(RHF(molecule), spatial);
  check(UHF(molecule), spatial);
  check(ROHF(molecule), spatial);
  check(GHF(molecule), spatial);
  const auto x2c =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  check(X2CHF(molecule), x2c);
  check(DHF(molecule), MakeDiracElectronicHamiltonian<DiracOptions{}>());
#ifdef AUTOQC_USE_ZQUATEV
  check(KRHF(molecule), x2c);
  check(KRHF(molecule), MakeDiracElectronicHamiltonian<DiracOptions{}>());
#endif
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, ResponseFailuresAndSpinBreakingLeaveReferenceUsable) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.5)
                            .Basis("sto-3g")
                            .MaxMemory(32)
                            .Build();
  auto method = RHF(molecule);
  method.WithBackend(GtoBackend::kLibcint)
      .WithJK(JKAlgorithm::kDirect)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = method.Run(context);
  ASSERT_TRUE(reference.Report().converged);
  const auto n = reference.Frame().dimension, count = n * n;
  auto values = GtoAllocate<double>(molecule.GetAllocator(), 3 * count);
  const NDArray<double, 3> density(values.Span().first(count), {1, n, n}),
      expected(values.Span().subspan(count, count), {1, n, n}),
      actual(values.Span().last(count), {1, n, n});
  for (std::size_t i = 0; i < count; ++i) {
    values.Span()[i] = std::sin(static_cast<double>(i + 1));
  }
  const auto same = [&] {
    EXPECT_EQ(method.LatestResult().Density().data(),
              reference.Density().data());
    context.Require(true);
  };
  const auto empty = [](const auto&, std::size_t) {};
  const auto limit = context.Rank() == std::min(1, context.Size() - 1)
                         ? reference.Bytes() - 1
                         : molecule.MaxMemoryBytes();
  EXPECT_THROW(method.WithResponse(context, reference, empty, limit),
               ArrayError);
  same();
  method.WithBackend(context.Rank() == 0 ? GtoBackend::kLibcint
                                         : GtoBackend::kMd);
  if (context.Size() > 1) {
    EXPECT_THROW(method.WithResponse(context, reference, empty), ArrayError);
    same();
  }
  method.WithBackend(GtoBackend::kLibcint);
  EXPECT_THROW(method.WithResponse(
                   context, reference,
                   [](const auto&, std::size_t) { throw std::bad_alloc(); }),
               std::exception);
  same();
  EXPECT_THROW(method.WithResponse(context, reference,
                                   [&](const auto& response, std::size_t) {
                                     response(reference.Frame(),
                                              density.AsConst(), actual);
                                     throw ArrayError(ArrayErrorCode::kNumeric);
                                   }),
               ArrayError);
  same();
  for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
    method.WithJK(algorithm);
    method.template WithResponse<SCFStabilityChannel::kRHFSpinBreaking>(
        reference, [&](const auto& response, std::size_t) {
          response(reference.Frame(), density.AsConst(), expected);
        });
    method.template WithResponse<SCFStabilityChannel::kRHFSpinBreaking>(
        context, reference, [&](const auto& response, std::size_t) {
          response(reference.Frame(), density.AsConst(), actual);
        });
    context.Broadcast(values.Span().last(count), 0);
    for (std::size_t i = 0; i < count; ++i) {
      EXPECT_NEAR(values.Span()[count + i], values.Span()[2 * count + i],
                  1e-12);
    }
    SCFStabilityOptions options;
    options.channel = SCFStabilityChannel::kRHFSpinBreaking;
    const auto expected_report = AnalyzeStability(method, reference, options);
    const auto report = AnalyzeStability(context, method, reference, options);
    EXPECT_EQ(report.status, expected_report.status);
    EXPECT_EQ(report.channel, options.channel);
    EXPECT_GT(report.eigen.solve.work.a_calls, 0U);
    EXPECT_NEAR(report.root.value, expected_report.root.value, 1e-11);
    options.orbitals = SCFOrbitalDomain::kDiracStationarity;
    EXPECT_THROW(AnalyzeStability(context, method, reference, options),
                 ArrayError);
    same();
  }
  context.Close();
  runtime.Shutdown();
}

TEST(CollectiveSCF, DiracRunStagesCommitOnlyCompletedResults) {
  std::optional<SCFResult<std::complex<double>>> saved;
  {
    Runtime runtime(SCFTestRuntimeOptions());
    ExecutionContext context(runtime, SCFTestPolicy());
    const auto molecule = Mole::Create()
                              .Atom("H", 0, 0, 0)
                              .Atom("H", 0, 0, 1.4)
                              .Bohr()
                              .Basis("sto-3g")
                              .MaxMemory(64)
                              .Build();
    DHF method(molecule);
    method.WithBackend(GtoBackend::kLibcint)
        .WithJK(JKAlgorithm::kDirect)
        .WithExecution(context.Policy())
        .WithCoulombStaging(3);
    const auto reference = method.Run();
    saved = method.Run(context);
    CompareSCF(*saved, reference);
    EXPECT_EQ(saved->Report().dirac_preliminary_stages, 2U);
    EXPECT_EQ(saved->Report().dirac_preliminary_fock_calls,
              reference.Report().dirac_preliminary_fock_calls);
    const auto previous = method.LatestResult().Density().Storage().data();
    const auto fail = [](auto&&...) -> SCFReport { throw std::bad_alloc(); };
    EXPECT_THROW(method.RunWithOptimizer(context, fail), ArrayError);
    EXPECT_EQ(method.LatestResult().Density().Storage().data(), previous);
    const auto invalid_report = [](SCFStateView<std::complex<double>> state,
                                   auto&&...) -> SCFReport {
      SCFReport report;
      report.rank = state.frame.dimension + 1;
      return report;
    };
    EXPECT_THROW(method.RunWithOptimizer(context, invalid_report), ArrayError);
    EXPECT_EQ(method.LatestResult().Density().Storage().data(), previous);
    const std::array density{DensityView<std::complex<double>>{
        saved->Frame(), saved->Density(), DensitySymmetry::kHermitian}};
    method.WithInitialDensity(density);
    const auto local_restart = method.Run();
    const auto restarted = method.Run(context);
    CompareSCF(restarted, local_restart);
    EXPECT_NEAR(restarted.Report().energy, reference.Report().energy, 1e-9);
    EXPECT_EQ(restarted.Report().dirac_preliminary_stages, 0U);
    context.Close();
    runtime.Shutdown();
  }
  ASSERT_TRUE(saved.has_value());
  EXPECT_TRUE(std::isfinite(saved->Density().At({0, 0}).real()));
}

TEST(CollectiveSCF, ReportWireHasExplicitFieldsAndRejectsInvalidEncoding) {
  const auto check = []<class Report>() {
    Report report;
    std::size_t field = 0;
    std::apply(
        [&](auto&... values) {
          const auto assign = [&](auto& value) {
            using T = std::remove_reference_t<decltype(value)>;
            ++field;
            if constexpr (std::same_as<T, bool>) {
              value = field % 2;
            } else if constexpr (std::same_as<T, double>) {
              value = -static_cast<double>(field) / 3;
            } else if constexpr (!std::is_enum_v<T>) {
              value = static_cast<T>(field);
            }
          };
          (assign(values), ...);
        },
        SCFReportFields(report));
    SCFReportWireFor<Report> wire;
    wire.Encode(report);
    auto restored = wire.Decode();
    EXPECT_EQ(SCFReportFields(report), SCFReportFields(restored));
    wire.words[0] = 2;
    EXPECT_THROW(wire.Decode(), ArrayError);
    wire.Encode(report);
    field = 0;
    std::apply(
        [&](auto&... values) {
          const auto corrupt = [&](auto& value) {
            ++field;
            if constexpr (std::same_as<std::remove_reference_t<decltype(value)>,
                                       bool>) {
              wire.words[field] = 2;
            }
          };
          (corrupt(values), ...);
        },
        SCFReportFields(report));
    EXPECT_THROW(wire.Decode(), ArrayError);
  };
  check.template operator()<SCFReport>();
  check.template operator()<SCFStabilityReport>();
  check.template operator()<SCFStabilityStepReport>();
}

TEST(CollectiveSCF, RunFailuresKeepPreviousResultAndContextUsable) {
  Runtime runtime(SCFTestRuntimeOptions());
  ExecutionContext context(runtime, SCFTestPolicy());
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Basis("sto-3g")
                            .MaxMemory(32)
                            .Build();
  RHF method(molecule);
  method.WithBackend(GtoBackend::kLibcint).WithJK(JKAlgorithm::kDirect);
  const auto previous = method.Run();
  const auto same = [&] {
    EXPECT_EQ(method.LatestResult().Density().Storage().data(),
              previous.Density().Storage().data());
    context.Require(true);
  };
  EXPECT_THROW(method.Run(context, SCFFailingOneBody{}), ArrayError);
  same();
  const auto fail_optimizer = [](auto&&...) -> SCFReport {
    throw std::bad_alloc();
  };
  EXPECT_THROW(method.RunWithOptimizer(context, fail_optimizer), ArrayError);
  same();
  // Encoding succeeds and Finish is sent; fixed result-phase validation must
  // reject this on every rank without sending another service-loop header.
  const auto invalid_report = [](SCFStateView<double> state,
                                 auto&&...) -> SCFReport {
    SCFReport report;
    report.rank = state.frame.dimension + 1;
    return report;
  };
  EXPECT_THROW(method.RunWithOptimizer(context, invalid_report), ArrayError);
  same();
  {
    Buffer<std::byte> reserve;
    if (context.Rank() == std::min(1, context.Size() - 1)) {
      const auto available = molecule.ResourceOwner()->AvailableBytes();
      auto allocation = Buffer<std::byte>::CreateForOverwrite(
          molecule.GetAllocator(), available - 64);
      ASSERT_TRUE(allocation);
      reserve = std::move(allocation).Value();
    }
    EXPECT_THROW(method.Run(context), ArrayError);
    same();
  }
  method.WithJK(JKAlgorithm::kInCore);
  CompareSCF(method.Run(context), previous);
  method.WithJK(JKAlgorithm::kDirect);
  CompareSCF(method.Run(context), previous);
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::SCFTestRuntimeOptions(), &argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  int result = 1;
  try {
    result = RUN_ALL_TESTS();
#if defined(AUTOQC_USE_MPI)
    int global = 1;
    MPI_Allreduce(&result, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    result = global;
#endif
    runtime.Shutdown();
  } catch (...) {
#if defined(AUTOQC_USE_MPI)
    MPI_Abort(MPI_COMM_WORLD, 3);
#endif
    return 3;
  }
  return result;
} catch (...) {
#if defined(AUTOQC_USE_MPI)
  int initialized = 0, finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized && !finalized) {
    MPI_Abort(MPI_COMM_WORLD, 3);
  }
#endif
  return 3;
}
