#include "utils/cast.hpp"

#if defined(AUTOQC_USE_MPI)
#include <mpi.h>

#include <concepts>
#include <utility>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "scf/dirac.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/driver.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/reference.hpp"
#include "scf/rkb.hpp"
#include "utils/allocator.hpp"
#include "utils/double_group.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/resources.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"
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
#include <type_traits>

#include <gtest/gtest.h>

#include "df.hpp"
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
// Supplies MethodBindingTraits specializations for double-group backends.
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "scf/uhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2camf.hpp"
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
                   .node_memory_bytes = 512UZ * 1024 * 1024}};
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
        const auto real = std::sin(as<double>(i + h + 1));
        if constexpr (std::same_as<T, double>) {
          input[h * square + i] = real;
        } else {
          input[h * square + i] = {real, std::cos(as<double>(2 * i + h))};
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
           {-as<std::ptrdiff_t>(n), hermitian ? -1 : 1},
           hermitian ? square - 1 : (n - 1) * n,
           true},
          hermitian ? DensitySymmetry::kHermitian : DensitySymmetry::kGeneral,
          h + 10};
      outputs[h] = {{actual.subspan(2 * h * square, square), {n, n}},
                    {actual.subspan((2 * h + 1) * square, square),
                     {n, n},
                     {-as<std::ptrdiff_t>(n), 1},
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
                   tracked.GetAllocator(), local, kMaxAllocation,
                   std::span<const A>{}, cache ? rhs : 0);
      if (cache && algorithm == JKAlgorithm::kInCore) {
        EXPECT_TRUE(plan->SphericalCache());
        EXPECT_EQ(plan->PayloadBytes(), 0UZ);
        EXPECT_THROW((void)plan->IntegralView(), ArrayError);
      }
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
  for (bool hermitian : {false, true}) {
    check.template operator()<C, C>(water, AoRepresentation::kSpinor, 1,
                                    hermitian, JKAlgorithm::kInCore, true);
  }
  // The scalar bridge requires at least one spatial AO per local worker.
  if (as<std::size_t>(context.Policy().max_threads) <=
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

TEST(CollectiveSCF, MolecularRunMatchesLocalAndResultOutlivesRuntime) {
  std::optional<SCFResult<std::complex<double>>> saved;
  {
    Runtime runtime(SCFTestRuntimeOptions());
    ExecutionContext context(runtime, SCFTestPolicy());
    constexpr auto h2_spec = Mole::Create()
                                 .Atom("H", 0, 0, 0)
                                 .Atom("H", 0, 0, 1.4)
                                 .Bohr()
                                 .Basis("sto-3g")
                                 .MaxMemory(32);
    const auto h2 = h2_spec.Build();
    const auto li = Mole::Create()
                        .Atom("Li", 0, 0, 0)
                        .Basis("sto-3g")
                        .MaxMemory(32)
                        .Build();
    const auto check = [&](auto&& method, const auto& hamiltonian,
                           JKAlgorithm algorithm = JKAlgorithm::kDirect,
                           GtoBackend backend = GtoBackend::kLibcint) {
      method.WithBackend(backend).WithJK(algorithm).WithExecution(
          context.Policy());
      const auto reference = method.Run(hamiltonian);
      auto result = method.Run(context, hamiltonian);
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
    {
      DF fit(h2);
      if (context.Size() > 1) {
        EXPECT_THROW(fit.Build(context, "cc-pvdz-rifit", DFSpace::kRkb,
                               context.Rank() == 0 ? 1e-10 : 1e-8),
                     ArrayError);
        EXPECT_THROW((void)fit.Molecule(), ArrayError);
      }
      constexpr DFPlan<h2_spec.NumShells()> plan(h2_spec, "cc-pvdz-rifit",
                                                 DFSpace::kRkb);
      static_assert(plan.Rows().back() == 3);
      fit.Build(context, plan);
      DF local_fit(h2);
      local_fit.Build("cc-pvdz-rifit", DFSpace::kRkb);
      EXPECT_EQ(local_fit.Factors().identity, fit.Factors().identity);
      EXPECT_EQ(local_fit.GetNAux(), fit.GetNAux());
      EXPECT_EQ(plan.AuxiliaryCount(), fit.GetNAux());
      const auto verify = [](auto actual, auto expected) {
        ASSERT_EQ(actual.size(), expected.size());
        for (auto i = 0UZ; i < actual.size(); ++i) {
          ASSERT_NEAR(std::abs(actual[i] - expected[i]), 0., 1e-10);
        }
      };
      verify(fit.Factors().large, local_fit.Factors().large);
      verify(fit.Factors().small, local_fit.Factors().small);
      verify(fit.Factors().spin_free, local_fit.Factors().spin_free);
      const auto& fitted = fit.Molecule();
      const auto fitted_hf = check(RHF(fitted), NonrelativisticOneBody{});
      EXPECT_NE(fitted_hf.Identity(), RHF(h2).Run().Identity());
      check(UHF(fitted), NonrelativisticOneBody{}, JKAlgorithm::kInCore);
      check(GHF(fitted), NonrelativisticOneBody{});
      check(X2CHF(fitted), X2C1e<>{});
      check(X2CHF(fitted), X2CAMF<>{});
#ifdef AUTOQC_USE_ZQUATEV
      check(KRHF(fitted), X2C1e<>{});
      const auto dirac = MakeDiracElectronicHamiltonian<DiracOptions{}>();
      KRHF kr(fitted);
      kr.WithBackend(GtoBackend::kLibcint).WithExecution(context.Policy());
      const auto four =
          Method<decltype(dirac), KrWaveFunction>::Bind(dirac, kr);
      const auto reference = four.Run();
      CompareSCF(four.Run(context), reference);
#endif
      DF pivots(li);
      if (context.Size() > 1) {
        EXPECT_THROW(pivots.BuildCD(context, context.Rank() ? 1e-9 : 1e-10),
                     ArrayError);
        EXPECT_THROW((void)pivots.Molecule(), ArrayError);
      }
      pivots.BuildCD(context, 1e-10);
      EXPECT_LE(pivots.MaxResidual(), 1e-10);
      check(UHF(pivots.Molecule()), NonrelativisticOneBody{});
      check(ROHF(pivots.Molecule()), NonrelativisticOneBody{});
      DF joint(h2), serial(h2);
      serial.BuildCD(1e-14, DFSpace::kRkb);
      joint.BuildCD(context, 1e-14, DFSpace::kRkb);
      ASSERT_EQ(joint.GetNAux(), serial.GetNAux());
      EXPECT_EQ(joint.Factors().identity, serial.Factors().identity);
      EXPECT_LE(joint.MaxResidual(), 1e-14);
      for (bool small : {false, true}) {
        const auto a = joint.Factors().Spinor(small),
                   b = serial.Factors().Spinor(small);
        for (auto i = 0UZ; i < a.Size(); ++i) {
          EXPECT_LT(std::abs(a.data()[i] - b.data()[i]), 1e-10);
        }
      }
      for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
        DHF dirac(fitted);
        dirac.WithBackend(GtoBackend::kLibcint)
            .WithJK(algorithm)
            .WithExecution(context.Policy());
        const auto local = dirac.Run();
        CompareSCF(dirac.Run(context), local);
      }
    }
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
    // Only the collective result has the same Kramers orientation on every
    // rank.
    const std::array odd_input{DensityView<std::complex<double>>{
        native.Frame(), odd_distributed.Density(),
        DensitySymmetry::kHermitian}};
    native.WithInitialDensity(odd_input);
    saved = check(native, X2C1e<>{});
    check(X2CHF(h2), X2CAMF<>{});
    X2CHF spinor(h2);
    SCFOptions spinor_options;
    spinor_options.convergence = SCFConvergence::kPySCFSpinor;
    spinor.WithOptions(spinor_options);
    const auto spinor_result = check(spinor, X2CAMF<>{});
    const auto coefficients = spinor_result.Coefficients();
    const auto f = spinor_result.Fock();
    double norm = 0;
    for (auto a = 2UZ; a < spinor_result.Report().rank; ++a) {
      for (auto i = 0UZ; i < 2; ++i) {
        std::complex<double> entry{};
        for (auto p = 0UZ; p < coefficients.shape()[0]; ++p) {
          for (auto q = 0UZ; q < coefficients.shape()[0]; ++q) {
            entry += std::conj(coefficients.At({p, a})) * f.At({p, q}) *
                     coefficients.At({q, i});
          }
        }
        norm = std::hypot(norm, std::abs(entry));
      }
    }
    EXPECT_NEAR(spinor_result.Report().gradient_norm, 2 * norm, 1e-12);
#ifdef AUTOQC_USE_MD
    check(RHF(h2), NonrelativisticOneBody{}, JKAlgorithm::kDirect,
          GtoBackend::kMd);
    check(UHF(h2), NonrelativisticOneBody{}, JKAlgorithm::kDirect,
          GtoBackend::kMd);
    check(GHF(h2), NonrelativisticOneBody{}, JKAlgorithm::kDirect,
          GtoBackend::kMd);
    check(RHF(h2), SFX2C1e{}, JKAlgorithm::kDirect, GtoBackend::kMd);
    check(UHF(h2), SFX2C1e{}, JKAlgorithm::kDirect, GtoBackend::kMd);
    check(GHF(h2), SFX2C1e{}, JKAlgorithm::kDirect, GtoBackend::kMd);
    {
      DHF method(h2);
      method.WithBackend(GtoBackend::kMd)
          .WithJK(JKAlgorithm::kDirect)
          .WithExecution(context.Policy());
      const auto reference = method.Run();
      CompareSCF(method.Run(context), reference);
    }
    check(X2CHF(h2), X2CAMF<>{}, JKAlgorithm::kDirect, GtoBackend::kMd);
#endif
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
      SCOPED_TRACE(as<int>(algorithm));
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
      CollectivePhase(context, [&] { bound.WithRestart(restart); });
      const auto resumed = bound.Run(context);
      CompareSCF(resumed, reference);
    }
    const auto orbitals = LoadSCFOrbitals(context, bound, path.View(), 128);
    EXPECT_TRUE(std::ranges::equal(orbitals.Coefficients().shape(),
                                   reference.Coefficients().shape()));
    CollectivePhase(context, [&] {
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
