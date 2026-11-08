#include "scf/symmetry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "mol/symmetry.hpp"
#include "scf/checkpoint.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/driver.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/kdiis.hpp"
#include "scf/krhf.hpp"
#include "scf/mean_field.hpp"
#include "scf/newton.hpp"
#include "scf/response.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "scf/rohf.hpp"
#include "scf/smh.hpp"
#include "scf/soscf.hpp"
#include "scf/symmetry_orbitals.hpp"
#include "scf/symmetry_state.hpp"
#include "scf/uhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2camf.hpp"
#include "scf/x2chf.hpp"
#include "scf/x2cmmf.hpp"
#include "scf/x2cmp.hpp"
#include "scf/x2csap.hpp"
#include "scf/x2csnso.hpp"
#include "utils/allocator.hpp"
#include "utils/double_group.hpp"
#include "utils/group_action.hpp"
#include "utils/kramers.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/symmetry_basis.hpp"
#include "wavefunction.hpp"

namespace autoqc {
// Existing checkpoint schema stores these fields at fixed word offsets.
static_assert(std::to_underlying(SCFPointGroupWord::kDimension) == 25);
static_assert(std::to_underlying(SCFPointGroupWord::kChannels) == 26);
static_assert(std::to_underlying(SCFPointGroupWord::kRank) == 27);
static_assert(std::to_underlying(SCFPointGroupWord::kOrbitalIdentity) == 28);

using PointGroupTestH =
    Hamiltonian<OneBody<ElectronSpecies, NonrelativisticModel>,
                SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy,
                ScalarEnergy>;
using C2vSCF = SymmetrySpec<PointGroupTable<PointGroup::kC2v>>;

struct FixedSymmetryPotential {
  AOFrame frame;
  NDArray<const double, 2> matrix;
  std::uint64_t version = 0;
};
struct UnknownCovariancePotential : FixedSymmetryPotential {};
template <>
struct TermTraits<FixedSymmetryPotential> {
  static constexpr bool kValid = true;
  using Species = std::tuple<ElectronSpecies>;
};
template <>
struct TermTraits<UnknownCovariancePotential>
    : TermTraits<FixedSymmetryPotential> {};
template <class C>
struct TermEvaluator<FixedSymmetryPotential, std::tuple<DeterminantClosure<C>>,
                     std::tuple<SpatialAo>> {
  static void Validate(const FixedSymmetryPotential& p, MoleView mol,
                       NDArray<double, 2> s, NDArray<double, 2> h,
                       NDArray<double, 2> work) {
    ArrayRequire(p.frame == MakeAOFrame(mol, AoRepresentation::kSpherical),
                 ArrayErrorCode::kLayout);
    SCFCheckHermitian(p.matrix);
    ArrayCheckOutput(s, p.matrix);
    ArrayCheckOutput(h, p.matrix);
    ArrayCheckOutput(work, p.matrix);
  }
  static void AppendIdentity(const FixedSymmetryPotential& p, BasisHash& hash) {
    hash.Text("fixed-test-potential-v1");
    hash.Word(p.version);
  }
  static void AccumulateCoreInto(const FixedSymmetryPotential& p, MoleView,
                                 GtoRequest, NDArray<const double, 2>,
                                 NDArray<double, 2> output, NDArray<double, 2>,
                                 Allocator, ExecutionContext&, std::size_t) {
    CopyInto(p.matrix, output, 1., 1.);
  }
};
template <class C>
struct TermEvaluator<UnknownCovariancePotential,
                     std::tuple<DeterminantClosure<C>>, std::tuple<SpatialAo>>
    : TermEvaluator<FixedSymmetryPotential, std::tuple<DeterminantClosure<C>>,
                    std::tuple<SpatialAo>> {};
template <>
inline constexpr bool kPointGroupScalarTerm<FixedSymmetryPotential> = true;
template <class H, class S>
concept CanBindPointGroupRHF =
    requires(H& h, RHF& mf) { Method<H, RhfWaveFunction, S>::Bind(h, mf); };
using UnknownPointGroupH =
    Hamiltonian<OneBody<ElectronSpecies, NonrelativisticModel>,
                SameSpeciesCoulomb<ElectronSpecies>,
                UnknownCovariancePotential>;
static_assert(CanBindPointGroupRHF<UnknownPointGroupH, NoSymmetry>);
static_assert(!CanBindPointGroupRHF<UnknownPointGroupH, C2vSCF>);
static_assert(!CanBindPointGroupRHF<
              PointGroupTestH,
              SymmetrySpec<PointGroupTable<PointGroup::kC2v>, FixedTotalSpin>>);

Mole PointGroupWater(int charge = 0) {
  return Mole::Create()
      .Atom("O", 0, 0, 0)
      .Atom("H", 0, 1.43, 1.11)
      .Atom("H", 0, -1.43, 1.11)
      .Bohr()
      .Charge(charge)
      .Basis("sto-3g", 1)
      .MaxMemory(96)
      .Build();
}
template <class T>
void CheckPointGroupResult(const SCFResult<T>& result,
                           const SCFResult<T>& dense) {
  ASSERT_TRUE(result.Report().converged);
  EXPECT_LT(result.Report().gradient_norm, 1e-7);
  EXPECT_NEAR(result.Report().energy, dense.Report().energy, 1e-10);
  EXPECT_EQ(result.Frame(), dense.Frame());
  EXPECT_EQ(result.Report().rank, dense.Report().rank);
  for (std::size_t h = 0; h < result.Channels(); ++h) {
    for (std::size_t i = 0; i < result.Frame().dimension; ++i) {
      for (std::size_t j = 0; j < result.Frame().dimension; ++j) {
        EXPECT_LE(
            std::abs(result.Fock(h).At({i, j}) - dense.Fock(h).At({i, j})),
            2e-7);
        EXPECT_LE(std::abs(result.Density(h).At({i, j}) -
                           dense.Density(h).At({i, j})),
                  2e-7);
      }
    }
  }
}

TEST(SCFPointGroup, AllEightGroupsUseTheSamePhysicalKernels) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -.7)
                       .Atom("H", 0, 0, .7)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .MaxMemory(96)
                       .Build();
  RHF mf(mol);
  mf.WithInitialGuess(InitialGuessKind::kCore);
  const PointGroupTestH h{};
  const auto dense =
      Method<const PointGroupTestH, RhfWaveFunction>::Bind(h, mf).Run();
  SCFVisitPointGroup(PointGroup::kC1, []<PointGroup>() {});
  for (auto group : {PointGroup::kC1, PointGroup::kCi, PointGroup::kC2,
                     PointGroup::kCs, PointGroup::kC2h, PointGroup::kC2v,
                     PointGroup::kD2, PointGroup::kD2h}) {
    SCFVisitPointGroup(group, [&]<PointGroup g>() {
      const auto problem =
          Method<const PointGroupTestH, RhfWaveFunction,
                 SymmetrySpec<PointGroupTable<g>>>::Bind(h, mf);
      for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
        mf.WithJK(algorithm);
        const auto result = problem.Run();
        CheckPointGroupResult(result, dense);
        EXPECT_EQ(result.Report().point_group.active, g != PointGroup::kC1);
        if constexpr (g != PointGroup::kC1) {
          EXPECT_EQ(result.Report().point_group.group, g);
          EXPECT_EQ(result.Report().point_group.convention,
                    PointGroupTable<g>::kConvention);
          EXPECT_LE(result.Report().point_group.metric_error, 1e-12);
          EXPECT_LE(result.Report().point_group.core_error, 1e-12);
          EXPECT_EQ(result.PointGroupState().Group(), g);
          if constexpr (g == PointGroup::kCi) {
            for (std::size_t j = 0; j < 2; ++j) {
              const double phase =
                  result.PointGroupState().Irreps(0)[j] == 0 ? 1 : -1;
              EXPECT_NEAR(result.Coefficients().At({0, j}),
                          phase * result.Coefficients().At({1, j}), 1e-12);
            }
          }
        } else {
          EXPECT_TRUE(result.PointGroupState().Empty());
        }
      }
    });
  }
}

TEST(SCFPointGroup,
     MolecularMetricOccupationsAndNativeStrategiesAgreeWithDense) {
  const auto check = [&]<class Backend>(int charge) {
    const auto mol = PointGroupWater(charge);
    Backend mf(mol);
    SCFOptions options;
    options.energy_tolerance = 1e-12;
    options.gradient_tolerance = options.density_tolerance = 1e-9;
    mf.WithOptions(options).WithInitialGuess(InitialGuessKind::kCore);
    const PointGroupTestH h{};
    const auto dense =
        Method<const PointGroupTestH, typename Backend::WaveFunctionType>::Bind(
            h, mf)
            .Run();
    const auto bound =
        Method<const PointGroupTestH, typename Backend::WaveFunctionType,
               C2vSCF>::Bind(h, mf);
    const auto first = bound.Run();
    CheckPointGroupResult(first, dense);
    PointGroupSCFOrbitals<Backend> inspect(mol, mf, PointGroup::kC2v, {},
                                           mol.GetAllocator());
    inspect.PrepareReference(first);
    PointGroupSCFRequest request;
    for (std::size_t channel = 0; channel < first.Channels(); ++channel) {
      request.occupations[channel].emplace();
      const auto irreps = inspect.Irreps(channel);
      for (std::size_t i = 0; i < irreps.size(); ++i) {
        if (first.Occupations(channel)[i] > 0) {
          ++(*request.occupations[channel])[irreps[i]];
        }
      }
    }
    const auto fixed = bound.WithSymmetry(request);
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      mf.WithJK(algorithm);
      const auto result = fixed.Run();
      CheckPointGroupResult(result, dense);
      EXPECT_NE(result.Identity(), first.Identity());
      auto sos = options;
      sos.soscf.emplace();
      sos.soscf->start_gradient = 1;
      mf.WithOptions(sos);
      const auto optimized = fixed.Run();
      CheckPointGroupResult(optimized, dense);
      EXPECT_GT(optimized.Report().soscf_steps, 0U);
      mf.WithOptions(options);
      const auto kdiis = fixed.RunWithOptimizer(SCFKDIIS{});
      CheckPointGroupResult(kdiis, dense);
      EXPECT_GT(kdiis.Report().kdiis_steps, 0U);
    }
  };
  check.template operator()<RHF>(0);
  check.template operator()<ComplexRHF>(0);
  check.template operator()<UHF>(1);
  check.template operator()<ROHF>(1);
}

TEST(SCFPointGroup,
     ScopedMetricClippingHasAnExactControlledBudgetAndNoHotAllocation) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -.7)
                       .Atom("H", 0, 0, .7)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .Build();
  RHF mf(mol);
  BudgetAllocator budget(SystemAllocator());
  PointGroupSCFOrbitals<RHF> work(mol, mf, PointGroup::kCi, {},
                                  budget.GetAllocator());
  EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
  EXPECT_EQ(work.PreparationBytes(), sizeof(work) + budget.Stats().peak_bytes);
  const auto live = budget.Stats().live_bytes;
  EXPECT_THROW(
      (PointGroupSCFOrbitals<RHF>(mol, mf, PointGroup::kCi, {},
                                  budget.GetAllocator(), work.Bytes() - 1)),
      ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, live);
  std::array<double, 4> s{1, 1, 1, 1}, h{-1, 0, 0, -1}, x{}, d{}, f{}, c{};
  std::array<double, 2> eps{}, occ{};
  const SCFProblemView<double> problem{
      MakeAOFrame(mol.View(), AoRepresentation::kSpherical),
      {s, {2, 2}},
      {h, {2, 2}},
      0};
  SCFStateView<double> state{problem.frame, 1, d, f, c, eps, occ};
  const auto before = budget.Stats().allocations;
  for (int repeat = 0; repeat < 2; ++repeat) {
    EXPECT_EQ(work.Orthogonalize(problem, {x, {2, 2}}, 1e-10), 1U);
    EXPECT_NEAR(std::abs(x[0]), .5, 1e-14);
    EXPECT_NEAR(std::abs(x[2]), .5, 1e-14);
    work.Diagonalize(problem.hcore, state, 0, {1, 0, 2},
                     NDArray<const double, 2>(x, {2, 1}, {2, 1}));
    EXPECT_EQ(occ[0], 2.);
    EXPECT_EQ(work.Irreps(0)[0], 0U);
  }
  EXPECT_EQ(budget.Stats().allocations, before);
  const auto saved = x;
  EXPECT_THROW(work.Orthogonalize(problem, {s, {2, 2}}, 1e-10), ArrayError);
  EXPECT_EQ(x, saved);
  s = {1, 2, 2, 1};
  EXPECT_THROW(work.Orthogonalize(problem, {x, {2, 2}}, 1e-10), ArrayError);
  EXPECT_EQ(x, saved);
  EXPECT_THROW(work.Irreps(0), ArrayError);
  s = {1.7e308, 1.6e308, 1.6e308, 1.7e308};
  EXPECT_THROW(work.Orthogonalize(problem, {x, {2, 2}}, 1e-10), ArrayError);
  EXPECT_EQ(x, saved);
  s = {1, 0, 0, 1};
  h = {0, 1, 1, 0};
  ASSERT_EQ(work.Orthogonalize(problem, {x, {2, 2}}, 1e-10), 2U);
  work.Diagonalize(problem.hcore, state, 0, {1, 0, 2}, {x, {2, 2}});
  EXPECT_GT(eps[0], eps[1]);
  EXPECT_EQ(occ, (std::array<double, 2>{0, 2}));
  const std::array<std::uint16_t, 2> labels{work.Irreps(0)[0],
                                            work.Irreps(0)[1]};
  h = {0, -1, -1, 0};
  work.Diagonalize(problem.hcore, state, 0, {1, 0, 2}, {x, {2, 2}});
  EXPECT_EQ(occ, (std::array<double, 2>{2, 0}));
  EXPECT_EQ(work.Irreps(0)[0], labels[0]);
  EXPECT_EQ(work.Irreps(0)[1], labels[1]);
  EXPECT_EQ(budget.Stats().allocations, before);
}

TEST(SCFPointGroup, BrokenOperatorsAndRequestsPreserveTheLastAcceptedResult) {
  const auto mol = PointGroupWater();
  RHF mf(mol);
  const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
  std::array<double, 49> v{};
  auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{},
                  FixedSymmetryPotential{frame, {v, {7, 7}}, 0}};
  const auto bound = Method<decltype(h), RhfWaveFunction, C2vSCF>::Bind(h, mf);
  const auto result = bound.Run();
  ASSERT_TRUE(result.Report().converged);
  const auto retained = result.Density().StorageBegin();
  const auto available = mol.ResourceOwner()->AvailableBytes();
  v[2] = v[14] = .1;
  ++std::get<FixedSymmetryPotential>(h.terms).version;
  EXPECT_THROW(bound.Run(), ArrayError);
  EXPECT_EQ(mf.LatestResult().Density().StorageBegin(), retained);
  EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
  v.fill(0);
  PointGroupSCFRequest impossible;
  impossible.occupations[0] = std::array<std::size_t, 8>{0, 0, 0, 5};
  EXPECT_THROW(bound.WithSymmetry(impossible).Run(), ArrayError);
  EXPECT_EQ(mf.LatestResult().Density().StorageBegin(), retained);
  PointGroupSCFRequest bad;
  bad.matrix_tolerance = 0;
  EXPECT_THROW(bound.WithSymmetry(bad), ArrayError);
  bad = {};
  bad.occupations[1].emplace();
  EXPECT_THROW(bound.WithSymmetry(bad).Run(), ArrayError);
  std::array<NuclearCenter, 3> centers{};
  std::ranges::copy(mol.View().centers, centers.begin());
  centers[1].position[0] = .001;
  const auto broken = mol.WithGeometry(centers, LengthUnit::kBohr);
  RHF other(broken);
  const PointGroupTestH ordinary{};
  const auto old =
      Method<const PointGroupTestH, RhfWaveFunction>::Bind(ordinary, other)
          .Run();
  ASSERT_TRUE(old.Report().converged);
  const auto wrong =
      Method<const PointGroupTestH, RhfWaveFunction, C2vSCF>::Bind(ordinary,
                                                                   other);
  EXPECT_THROW(wrong.Run(), ArrayError);
  EXPECT_EQ(other.LatestResult().Density().StorageBegin(),
            old.Density().StorageBegin());
  const auto remaining = mol.ResourceOwner()->AvailableBytes();
  ASSERT_GT(remaining, 1024U);
  const auto reservation =
      GtoAllocate<std::byte>(mol.GetAllocator(), remaining - 1024);
  EXPECT_THROW(bound.Run(), std::bad_alloc);
  EXPECT_EQ(mf.LatestResult().Density().StorageBegin(), retained);
}

TEST(SCFPointGroup, StabilitySeparatesPreservedAndReleasedSpatialTangents) {
  const auto mol = PointGroupWater();
  RHF mf(mol);
  const PointGroupTestH h{};
  const auto bound =
      Method<const PointGroupTestH, RhfWaveFunction, C2vSCF>::Bind(h, mf);
  const auto reference = bound.RunWithOptimizer(SCFCIAH{});
  ASSERT_TRUE(reference.Report().converged);
  EXPECT_GT(reference.Report().newton_steps, 0U);
  SCFStabilityOptions preserve, release;
  release.spatial_symmetry = SCFSpatialSymmetryDomain::kRelease;
  std::size_t small = 0, full = 0;
  bound.WithPhysicalResponse(
      reference,
      [&](auto& physical, auto&&, auto) {
        small = physical.Coordinates();
        return 0;
      },
      preserve);
  bound.WithPhysicalResponse(
      reference,
      [&](auto& physical, auto&&, auto) {
        full = physical.Coordinates();
        return 0;
      },
      release);
  EXPECT_GT(small, 0U);
  EXPECT_LT(small, full);
  bound.WithPhysicalResponse(
      reference,
      [&](auto& reduced, auto&& response, auto) {
        return bound.WithPhysicalResponse(
            reference,
            [&](auto& dense, auto&& dense_response, auto) {
              std::array<std::size_t, 21> map{};
              std::array<double, 21> x{}, all{}, hx{}, hall{}, g{}, gall{};
              const auto pairs = reduced.Chart(0).Pairs(),
                         full_pairs = dense.Chart(0).Pairs();
              for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto found =
                    std::find(full_pairs.begin(), full_pairs.end(), pairs[i]);
                ArrayRequire(found != full_pairs.end());
                map[i] = static_cast<std::size_t>(found - full_pairs.begin());
                x[i] = .1 * std::sin(static_cast<double>(i + 1));
                all[map[i]] = x[i];
              }
              reduced.GradientInto(
                  NDArray<double, 1>(std::span(g).first(small), {small}));
              dense.GradientInto(
                  NDArray<double, 1>(std::span(gall).first(full), {full}));
              reduced.ApplyInto(
                  NDArray<const double, 1>(std::span(x).first(small), {small}),
                  NDArray<double, 1>(std::span(hx).first(small), {small}),
                  response);
              dense.ApplyInto(
                  NDArray<const double, 1>(std::span(all).first(full), {full}),
                  NDArray<double, 1>(std::span(hall).first(full), {full}),
                  dense_response);
              for (std::size_t i = 0; i < small; ++i) {
                EXPECT_NEAR(g[i], gall[map[i]], 1e-12);
                EXPECT_NEAR(hx[i], hall[map[i]], 1e-10);
              }
              for (std::size_t i = 0; i < full; ++i) {
                if (std::find(map.begin(), map.begin() + small, i) ==
                    map.begin() + small) {
                  EXPECT_NEAR(hall[i], 0., 1e-10);
                }
              }
              return 0;
            },
            release);
      },
      preserve);
  const auto a =
      AnalyzeStability(mf, reference, preserve, bound.HamiltonianModel());
  const auto b =
      AnalyzeStability(mf, reference, release, bound.HamiltonianModel());
  EXPECT_EQ(a.spatial_symmetry, SCFSpatialSymmetryDomain::kPreserve);
  EXPECT_EQ(b.spatial_symmetry, SCFSpatialSymmetryDomain::kRelease);
  EXPECT_LE(b.root.value, a.root.value + 1e-7);
  EXPECT_TRUE(a.mode_valid);
  EXPECT_TRUE(b.mode_valid);
  auto invalid = preserve;
  invalid.spatial_symmetry = static_cast<SCFSpatialSymmetryDomain>(255);
  EXPECT_THROW(bound.WithPhysicalResponse(
                   reference, [](auto&, auto&&, auto) { return 0; }, invalid),
               ArrayError);
  auto changed = PointGroupSCFRequest{};
  changed.matrix_tolerance = 1e-9;
  EXPECT_THROW(bound.WithSymmetry(changed).WithPhysicalResponse(
                   reference, [](auto&, auto&&, auto) { return 0; }, preserve),
               ArrayError);
  SCFStableOPTOptions options;
  options.stability = release;
  EXPECT_THROW(bound.StableOPT(options), ArrayError);
  EXPECT_EQ(mf.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
}

template <class Owner>
concept RvaluePointState =
    requires(Owner&& owner) { std::move(owner).PointGroupState(); };
static_assert(!RvaluePointState<SCFResult<double>>);

template <class T>
PointGroupSCFRequest PointGroupFixedRequest(const SCFResult<T>& result) {
  PointGroupSCFRequest request;
  request.origin[2] = .37;
  request.matrix_tolerance = 2e-10;
  for (std::size_t c = 0; c < result.Channels(); ++c) {
    request.occupations[c].emplace();
    const auto labels = result.PointGroupState().Irreps(c);
    for (std::size_t j = 0; j < labels.size(); ++j) {
      if (result.Occupations(c)[j] > 0) {
        ++(*request.occupations[c])[labels[j]];
      }
    }
  }
  return request;
}

TEST(SCFPointGroup, ImmutableOrbitalStateSharesTheResultLifetime) {
  const auto check = [&]<class Backend>(int charge) {
    const auto result = [&] {
      const auto mol = PointGroupWater(charge);
      Backend backend(mol);
      backend.WithInitialGuess(InitialGuessKind::kCore);
      const PointGroupTestH h{};
      const auto bound =
          Method<const PointGroupTestH, typename Backend::WaveFunctionType,
                 C2vSCF>::Bind(h, backend);
      const auto first = bound.Run();
      const auto request = PointGroupFixedRequest(first);
      auto fixed = bound.WithSymmetry(request).Run();
      EXPECT_EQ(fixed.PointGroupState().Request().occupations,
                request.occupations);
      const auto dense =
          Method<const PointGroupTestH,
                 typename Backend::WaveFunctionType>::Bind(h, backend)
              .Run();
      EXPECT_TRUE(dense.PointGroupState().Empty());
      EXPECT_EQ(fixed.Bytes() - dense.Bytes(),
                SCFPointGroupStorage::Words(fixed.Frame().dimension,
                                            fixed.Channels()) *
                    sizeof(std::uint64_t));
      return fixed;
    }();
    auto copy = result;
    const auto retained = std::move(copy);
    std::size_t arity = 0;
    const SCFResult<typename Backend::Scalar> generic(
        result.Molecule(), result.Channels(), result.Frame(), result.Identity(),
        [&](auto&&... arguments) {
          arity = sizeof...(arguments);
          return SCFReport{};
        });
    EXPECT_EQ(arity, 4U);
    EXPECT_TRUE(generic.PointGroupState().Empty());
    const auto point = result.PointGroupState();
    ASSERT_FALSE(point.Empty());
    EXPECT_EQ(retained.PointGroupState().Words().data(), point.Words().data());
    EXPECT_EQ(point.Group(), PointGroup::kC2v);
    EXPECT_EQ(point.Convention(),
              PointGroupTable<PointGroup::kC2v>::kConvention);
    EXPECT_EQ(point.Frame(), result.Frame());
    EXPECT_EQ(point.MethodIdentity(), result.Identity());
    EXPECT_EQ(point.MoleculeIdentity(), result.Molecule().View().state_hash);
    EXPECT_EQ(point.Rank(), result.Report().rank);
    EXPECT_DOUBLE_EQ(point.Request().origin[2], .37);
    const auto validate = [&](const SCFPointGroupStateView& view,
                              std::size_t limit = kMaxAllocation) {
      view.ValidateOrbitals(
          result.Molecule(),
          [&](std::size_t h) { return result.Coefficients(h); },
          [&](std::size_t h, std::size_t j) {
            return result.Occupations(h)[j];
          },
          result.Molecule().GetAllocator(), limit);
    };
    EXPECT_NO_THROW(validate(point));
    Backend inspect_backend(result.Molecule());
    PointGroupSCFOrbitals<Backend> foreign_request(
        result.Molecule(), inspect_backend, point.Group(), {},
        result.Molecule().GetAllocator());
    EXPECT_THROW(foreign_request.PrepareReference(result), ArrayError);
    EXPECT_THROW(validate(point, 0), ArrayError);
    BudgetAllocator budget(SystemAllocator(), 0);
    EXPECT_THROW(point.ValidateOrbitals(
                     result.Molecule(),
                     [&](std::size_t h) { return result.Coefficients(h); },
                     [&](std::size_t h, std::size_t j) {
                       return result.Occupations(h)[j];
                     },
                     budget.GetAllocator()),
                 std::bad_alloc);
    EXPECT_EQ(budget.Stats().live_bytes, 0U);
    std::array<std::uint64_t, 46> changed{};
    ASSERT_LE(point.Words().size(), changed.size());
    const auto words = std::span(changed).first(point.Words().size());
    const auto view = [&] {
      return SCFPointGroupStateView(words, result.Frame(), result.Identity(),
                                    result.Molecule().View().state_hash,
                                    result.Channels(), result.Report().rank);
    };
    for (std::size_t offset : std::array<std::size_t, 6>{
             0, 2, 8, std::to_underlying(SCFPointGroupWord::kDimension),
             std::to_underlying(SCFPointGroupWord::kRank),
             SCFPointGroupStorage::kHeaderWords}) {
      std::ranges::copy(point.Words(), words.begin());
      words[offset] = std::numeric_limits<std::uint64_t>::max();
      EXPECT_THROW(view(), ArrayError) << offset;
    }
    std::ranges::copy(point.Words(), words.begin());
    words[std::to_underlying(SCFPointGroupWord::kOrbitalIdentity)] ^= 1;
    EXPECT_THROW(validate(view()), ArrayError);
    std::ranges::copy(point.Words(), words.begin());
    words[SCFPointGroupStorage::kHeaderWords] =
        (words[SCFPointGroupStorage::kHeaderWords] + 1) % 4;
    EXPECT_THROW(validate(view()), ArrayError);
    auto definition =
        SCFPointGroupPackDefinition(point.Group(), point.Request());
    EXPECT_NO_THROW(point.RequireDefinition(definition));
    definition[3] ^= 1;
    EXPECT_THROW(point.RequireDefinition(definition), ArrayError);
  };
  check.template operator()<RHF>(0);
  check.template operator()<ComplexRHF>(0);
  check.template operator()<UHF>(1);
  check.template operator()<ROHF>(1);
  EXPECT_THROW(
      SCFPointGroupStorage::Words(std::numeric_limits<std::size_t>::max(), 2),
      ArrayError);
}

#ifdef AUTOQC_USE_HDF5
static_assert(!RvaluePointState<SCFRestart<double>>);
static_assert(!RvaluePointState<SCFCheckpointOrbitals<double>>);

TEST(SCFPointGroup, CheckpointPreservesAndRevalidatesTheOrbitalSnapshot) {
  const auto check = [&]<class Backend>(int charge) {
    using T = typename Backend::Scalar;
    const auto mol = PointGroupWater(charge);
    const PointGroupTestH h{};
    Backend backend(mol), target(mol);
    const auto bound =
        Method<const PointGroupTestH, typename Backend::WaveFunctionType,
               C2vSCF>::Bind(h, backend);
    const auto unconfigured =
        Method<const PointGroupTestH, typename Backend::WaveFunctionType,
               C2vSCF>::Bind(h, target);
    const auto first = bound.WithInitialGuess(InitialGuessKind::kCore).Run();
    const auto fixed = PointGroupFixedRequest(first);
    const auto source = bound.WithSymmetry(fixed).Run();
    const auto to = unconfigured.WithSymmetry(fixed);
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, mol.GetAllocator(), AUTOQC_TEST_TMP_DIR,
                             "point-group-state", "scf");
      const auto path = SaveSCFCheckpoint(session, source, "sym.chk", 3, 32);
      const auto words = source.PointGroupState().Words();
      {
        const auto density = LoadSCFCheckpoint(to, path.View(), 32);
        EXPECT_TRUE(
            std::ranges::equal(density.PointGroupState().Words(), words));
        EXPECT_THROW(density.Coefficients(), ArrayError);
        to.WithRestart(density);
      }
      const auto restarted = to.Run();
      CheckPointGroupResult(restarted, source);
      {
        const auto orbitals = LoadSCFOrbitals(to, path.View(), 32);
        const auto discovered = LoadSCFOrbitals<T>(path.View(), 96, 32);
        EXPECT_TRUE(
            std::ranges::equal(orbitals.PointGroupState().Words(), words));
        EXPECT_TRUE(
            std::ranges::equal(discovered.PointGroupState().Words(), words));
        EXPECT_TRUE(std::ranges::equal(discovered.Coefficients().Storage(),
                                       source.Coefficients().Storage()));
        to.WithInitialGuess(discovered);
      }
      CheckPointGroupResult(to.Run(), source);
      auto request = PointGroupSCFRequest{};
      request.origin[2] = .37;
      EXPECT_THROW(LoadSCFCheckpoint(to.WithSymmetry(request), path.View(), 32),
                   ArrayError);
      const auto no_sym =
          Method<const PointGroupTestH,
                 typename Backend::WaveFunctionType>::Bind(h, target);
      EXPECT_THROW(LoadSCFCheckpoint(no_sym, path.View(), 32), std::exception);
      const auto accepted = target.LatestResult();
      const auto modify_word = [&](std::size_t offset, std::uint64_t value) {
        HdfFile file(context, mol.GetAllocator(), path.View(),
                     HdfFileMode::kReadWrite, 0, {}, nullptr, {},
                     HdfFileState::kComplete);
        auto data = file.Open<std::uint64_t, 1>("scf_point_group");
        IOPlan<std::uint64_t, 1> io(mol.GetAllocator(), 32);
        data.WriteBlock(
            {offset}, NDArray<std::uint64_t, 1>(std::span(&value, 1), {1}), io);
        data.Close();
        file.Close();
      };
      for (std::size_t offset : {std::size_t{2}, std::size_t{3},
                                 SCFPointGroupStorage::kHeaderWords}) {
        modify_word(offset, offset == 3 ? std::bit_cast<std::uint64_t>(.125)
                                        : words[offset] ^ 1);
        EXPECT_THROW(LoadSCFOrbitals(to, path.View(), 32), ArrayError);
        EXPECT_THROW(LoadSCFOrbitals<T>(path.View(), 96, 32), ArrayError);
        modify_word(offset, words[offset]);
      }
      // A density-only read is an archive, not a validation of unloaded C.
      modify_word(
          std::to_underlying(SCFPointGroupWord::kOrbitalIdentity),
          words[std::to_underlying(SCFPointGroupWord::kOrbitalIdentity)] ^ 1);
      EXPECT_NO_THROW(LoadSCFCheckpoint(to, path.View(), 32));
      EXPECT_THROW(LoadSCFOrbitals(to, path.View(), 32), ArrayError);
      EXPECT_THROW(LoadSCFOrbitals<T>(path.View(), 96, 32), ArrayError);
      modify_word(
          std::to_underlying(SCFPointGroupWord::kOrbitalIdentity),
          words[std::to_underlying(SCFPointGroupWord::kOrbitalIdentity)]);
      EXPECT_EQ(target.LatestResult().Density().data(),
                accepted.Density().data());
      EXPECT_EQ(target.LatestResult().PointGroupState().Words().data(),
                accepted.PointGroupState().Words().data());
      session.Remove(session.Register("sym.chk", ScratchUse::kCheckpoint));
      // A pre-v5 file contains no labels, even with a matching point-group ID.
      const SCFResult<T> legacy(
          mol, source.Channels(), source.Frame(), source.Identity(),
          [&](const Mole&, NDArray<T, 2> overlap, NDArray<T, 2> core,
              SCFStateView<T> state) {
            CopyInto(source.Overlap(), overlap);
            CopyInto(source.Hcore(), core);
            const auto n = source.Frame().dimension;
            for (std::size_t c = 0; c < source.Channels(); ++c) {
              CopyInto(source.Density(c), state.Density(c));
              CopyInto(source.Fock(c), state.Fock(c));
              CopyInto(source.Coefficients(c), state.Coefficients(c));
              std::ranges::copy(source.Energies(c),
                                state.energies.begin() + c * n);
              std::ranges::copy(source.Occupations(c),
                                state.occupations.begin() + c * n);
            }
            auto report = source.Report();
            report.point_group = {};
            return report;
          });
      const auto old_path =
          SaveSCFCheckpoint(session, legacy, "legacy.chk", 1, 32);
      {
        const auto restart = LoadSCFCheckpoint(to, old_path.View(), 32);
        EXPECT_TRUE(restart.PointGroupState().Empty());
        const auto orbitals = LoadSCFOrbitals(to, old_path.View(), 32);
        EXPECT_TRUE(orbitals.PointGroupState().Empty());
        const auto discovered = LoadSCFOrbitals<T>(old_path.View(), 96, 32);
        EXPECT_TRUE(discovered.PointGroupState().Empty());
        to.WithRestart(restart);
      }
      const auto restored = to.Run();
      CheckPointGroupResult(restored, source);
      EXPECT_FALSE(restored.PointGroupState().Empty());
      session.Remove(session.Register("legacy.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
  };
  check.template operator()<RHF>(0);
  check.template operator()<ComplexRHF>(0);
  check.template operator()<UHF>(1);
  check.template operator()<ROHF>(1);
}
#endif

template <std::size_t n, class G, class Physical = SCFIndependentOrbitals,
          class Antiunitary = NoTimeReversalReduction>
void CheckPhysicalAdaptedFock(
    const MonomialGroupAction<G>& action, AOFrame frame,
    NDArray<const std::complex<double>, 2> metric,
    NDArray<const std::complex<double>, 2> core,
    const typename SCFAdaptedOrbitals<G, Physical, Antiunitary>::Theta& theta =
        {}) {
  using C = std::complex<double>;
  using Policy = SCFAdaptedOrbitals<G, Physical, Antiunitary>;
  constexpr bool paired = std::same_as<Antiunitary, RequireTimeReversal>;
  constexpr auto salc_size = MonomialSALCWorkspace<G>(n);
  std::array<C, n * n> b{}, x{}, c{}, d{}, f{};
  std::array<C, salc_size.scalar> salc_work{};
  std::array<std::size_t, salc_size.index> indices{};
  std::array<SymmetryBasisLabel, n> labels{}, retained{};
  const NDArray<C, 2> basis(b, {n, n}), transform(x, {n, n});
  MonomialSALCInto(action, basis, labels, salc_work, indices);
  if constexpr (paired) {
    std::array<C, 4UZ * n * n + 3 * n> pair_work{};
    std::array<std::size_t, n> pair_order{};
    const auto report =
        SymmetryKramersBasisInto(action, theta, basis.AsConst(), labels,
                                 transform, pair_order, pair_work);
    ASSERT_EQ(report.status, SolverStatus::kConverged);
    CopyInto(transform, basis);
  }
#ifndef AUTOQC_USE_ZQUATEV
  if constexpr (paired && G::Dimension(G::kBaseOrder) == 1 &&
                G::Dual(G::kBaseOrder) == G::kBaseOrder) {
    return;
  }
#endif
  const auto needed = SCFAdaptedOrbitalWorkspace<G, Antiunitary>(labels);
  std::array<C, 10UZ * n * n + 128> scalar{};
  std::array<double, 4UZ * n * n + 16 * n + 128> real{};
  std::array<int, 10UZ * n + 128> integer{};
  std::array<std::size_t, n> sorting{};
  std::array<std::uint8_t, n> active{};
  ASSERT_LE(needed.scalar, scalar.size());
  ASSERT_LE(needed.real, real.size());
  ASSERT_LE(needed.integer, integer.size());
  const Policy orbitals(
      frame, action, basis.AsConst(), labels,
      LapackWorkspace<C>{std::span(scalar).first(needed.scalar),
                         std::span(real).first(needed.real),
                         std::span(integer).first(needed.integer)},
      retained, sorting, active, {}, kMaxAllocation, 1e-10, theta);
  EXPECT_THROW(
      (Policy(
          frame, action, basis.AsConst(), labels,
          LapackWorkspace<C>{std::span(scalar).first(needed.scalar),
                             std::span(real).first(needed.real),
                             std::span(integer).first(needed.integer)},
          retained, sorting, active, {},
          ArraySizeAdd(orbitals.Bytes(), orbitals.ExternalPayloadBytes()) - 1,
          1e-10, theta)),
      ArrayError);
  std::array<double, n> energies{}, occupations{};
  SCFStateView<C> state{frame, 1, d, f, c, energies, occupations};
  const SCFProblemView<C> problem{frame, metric, core, 0};
  const std::array filling{SCFOccupation{2, 0, 1}};
  if (paired || G::Dimension(labels.front().irrep) == 2) {
    const std::array odd{SCFOccupation{1, 0, 1}};
    EXPECT_THROW(orbitals.ValidateInitial(problem, odd, state, false,
                                          NDArray<C, 2>(d, {n, n}),
                                          NDArray<C, 2>(f, {n, n})),
                 ArrayError);
  } else {
    const std::array odd{SCFOccupation{1, 0, 1}};
    EXPECT_NO_THROW(orbitals.ValidateInitial(problem, odd, state, false,
                                             NDArray<C, 2>(d, {n, n}),
                                             NDArray<C, 2>(f, {n, n})));
  }
  orbitals.ValidateInitial(problem, filling, state, false,
                           NDArray<C, 2>(d, {n, n}), NDArray<C, 2>(f, {n, n}));
  const auto rank = orbitals.Orthogonalize(problem, transform, 1e-12);
  ASSERT_EQ(rank, n);
  orbitals.UpdateOrbitals(state, filling, rank, true, NDArray<C, 2>(d, {n, n}),
                          [&](std::size_t channel) {
                            orbitals.Diagonalize(core, state, channel,
                                                 filling[0],
                                                 transform.AsConst());
                          });
  const auto coefficients = state.Coefficients(0);
  EXPECT_LT(SymmetryBasisCovarianceError(action, coefficients.AsConst(),
                                         orbitals.SymmetryLabels(0)),
            1e-9);
  if constexpr (paired) {
    EXPECT_LT(SymmetryKramersPairingDefect<G>(theta, coefficients.AsConst(),
                                              orbitals.SymmetryLabels(0)),
              1e-10);
    EXPECT_EQ(orbitals.ExternalPayloadBytes(),
              SymmetryKramersEighWorkspace<G>(labels).external_bytes);
  }
  double gram = 0, residual = 0, scale = 0, squared = 0, norm = 0;
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t j = 0; j < n; ++j) {
      C hc{}, sc{}, inner{};
      for (std::size_t q = 0; q < n; ++q) {
        hc += core.At({p, q}) * coefficients.At({q, j});
        sc += metric.At({p, q}) * coefficients.At({q, j});
        for (std::size_t k = 0; k < n; ++k) {
          inner += std::conj(coefficients.At({k, p})) * metric.At({k, q}) *
                   coefficients.At({q, j});
        }
      }
      gram = std::max(gram, std::abs(inner - C(p == j)));
      const auto error = std::abs(hc - sc * energies[j]);
      residual = std::max(residual, error);
      scale = std::max(scale, std::abs(hc));
      squared += error * error;
      norm += std::norm(hc);
    }
  }
  EXPECT_LT(gram, 1e-9);
  EXPECT_LT(residual / std::max(1., scale), 1e-10);
  EXPECT_LT(std::sqrt(squared / std::max(1e-300, norm)), 1e-10);
  double occupied = 0;
  std::size_t active_count = 0;
  for (std::size_t j = 0; j < n; ++j) {
    occupied += occupations[j];
    active_count += orbitals.SOSCFActive(rank, j);
    EXPECT_EQ(occupations[j], occupations[j - retained[j].row]);
    if constexpr (std::same_as<Physical, RkbSCFOrbitals>) {
      if (energies[j] < -1. / (4 * frame.small_component_scale *
                               frame.small_component_scale)) {
        EXPECT_EQ(occupations[j], 0.);
        EXPECT_FALSE(orbitals.SOSCFActive(rank, j));
      }
    }
  }
  EXPECT_EQ(occupied, 2.);
  EXPECT_EQ(active_count, (std::same_as<Physical, RkbSCFOrbitals> ? n / 2 : n));
  if constexpr (std::same_as<Physical, RkbSCFOrbitals>) {
    auto sorted = energies;
    std::sort(sorted.begin(), sorted.end());
    EXPECT_EQ(
        Physical::ElectronicFirst(sorted, .5 / frame.small_component_scale),
        n / 2);
  }
  msg::println(
      "adapted Fock n={} convention={} rkb={} paired={} gram={:.12e} "
      "residual_abs={:.12e} residual_scaled={:.12e} residual_norm={:.12e}",
      n, G::kConvention, std::same_as<Physical, RkbSCFOrbitals>, paired, gram,
      residual, residual / std::max(1., scale),
      std::sqrt(squared / std::max(1e-300, norm)));
  if constexpr (std::same_as<Physical, RkbSCFOrbitals>) {
    std::array<C, n * n> shifted{};
    const double scale =
        1 / (frame.small_component_scale * frame.small_component_scale);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        shifted[i * n + j] = core.At({i, j}) + scale * metric.At({i, j});
      }
    }
    EXPECT_THROW(orbitals.UpdateOrbitals(
                     state, filling, rank, false, NDArray<C, 2>(d, {n, n}),
                     [&](std::size_t channel) {
                       orbitals.Diagonalize(
                           NDArray<const C, 2>(shifted, {n, n}), state, channel,
                           filling[0], transform.AsConst());
                     }),
                 ArrayError);
  }
  std::array<std::size_t, G::kIrrepCount> target{};
  const auto selected = labels.back().irrep;
  const auto dual = paired ? G::Dual(selected) : selected;
  if (dual == selected) {
    target[selected] = 2;
  } else {
    target[selected] = target[dual] = 1;
  }
  const Policy constrained(
      frame, action, basis.AsConst(), labels,
      LapackWorkspace<C>{std::span(scalar).first(needed.scalar),
                         std::span(real).first(needed.real),
                         std::span(integer).first(needed.integer)},
      retained, sorting, active, target, kMaxAllocation, 1e-10, theta);
  constrained.ValidateInitial(problem, filling, state, false,
                              NDArray<C, 2>(d, {n, n}),
                              NDArray<C, 2>(f, {n, n}));
  ASSERT_EQ(constrained.Orthogonalize(problem, transform, 1e-12), n);
  constrained.UpdateOrbitals(state, filling, n, true, NDArray<C, 2>(d, {n, n}),
                             [&](std::size_t channel) {
                               constrained.Diagonalize(core, state, channel,
                                                       filling[0],
                                                       transform.AsConst());
                             });
  for (std::size_t i = 0; i < n; ++i) {
    if (occupations[i]) {
      EXPECT_TRUE(retained[i].irrep == selected || retained[i].irrep == dual);
      EXPECT_TRUE(constrained.SOSCFActive(n, i));
    }
  }
  if constexpr (paired) {
    const auto old_c = c;
    const auto old_active = active;
    auto bad_core = std::array<C, n * n>{};
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        bad_core[i * n + j] = core.At({i, j});
      }
    }
    bad_core[0] += .1;
    EXPECT_THROW(
        constrained.Diagonalize(NDArray<const C, 2>(bad_core, {n, n}), state, 0,
                                filling[0], transform.AsConst()),
        ArrayError);
    EXPECT_EQ(c, old_c);
    EXPECT_EQ(active, old_active);
    auto bad_basis = b;
    for (std::size_t i = 0; i < n; ++i) {
      bad_basis[i * n] *= C(0, 1);
    }
    EXPECT_THROW(
        (Policy(frame, action, NDArray<const C, 2>(bad_basis, {n, n}), labels,
                LapackWorkspace<C>{std::span(scalar).first(needed.scalar),
                                   std::span(real).first(needed.real),
                                   std::span(integer).first(needed.integer)},
                retained, sorting, active, {}, kMaxAllocation, 1e-10, theta)),
        ArrayError);
    EXPECT_EQ(active, old_active);
    d[0] += .1;
    const auto old_d = d;
    EXPECT_THROW(orbitals.ValidateInitial(problem, filling, state, true,
                                          NDArray<C, 2>(d, {n, n}),
                                          NDArray<C, 2>(f, {n, n})),
                 ArrayError);
    EXPECT_EQ(c, old_c);
    EXPECT_EQ(d, old_d);
    target.fill(0);
    target[selected] = 1;
    EXPECT_THROW(
        (Policy(frame, action, basis.AsConst(), labels,
                LapackWorkspace<C>{std::span(scalar).first(needed.scalar),
                                   std::span(real).first(needed.real),
                                   std::span(integer).first(needed.integer)},
                retained, sorting, active, target, kMaxAllocation, 1e-10,
                theta)),
        ArrayError);
    EXPECT_EQ(active, old_active);
  }
}

template <std::size_t n, class G>
void CheckPhysicalAdaptedMetric(const MonomialGroupAction<G>& action,
                                NDArray<const std::complex<double>, 2> metric,
                                NDArray<const std::complex<double>, 2> core,
                                const MonomialAntiunitaryAction& theta) {
  using C = std::complex<double>;
  constexpr auto size = MonomialSALCWorkspace<G>(n);
  std::array<C, n * n> basis_raw{}, output_raw{};
  std::array<C, size.scalar> salc_work{};
  std::array<std::size_t, size.index> indices{};
  std::array<SymmetryBasisLabel, n> labels{}, output_labels{};
  const NDArray<C, 2> basis(basis_raw, {n, n}), output(output_raw, {n, n});
  MonomialSALCInto(action, basis, labels, salc_work, indices);
  const auto needed = SymmetryKramersMetricWorkspace<G>(labels).controlled;
  std::array<C, 10UZ * n * n + 128> scalar{};
  std::array<double, 4UZ * n * n + 10 * n + 128> real{};
  std::array<double, 10UZ * n + 128> values{};
  std::array<int, 10UZ * n + 128> integer{};
  ASSERT_LE(needed.scalar, scalar.size());
  ASSERT_LE(needed.real, real.size());
  ASSERT_LE(needed.integer, integer.size());
  const auto pair_size = SymmetryKramersBasisWorkspace<G>(n, labels);
  ASSERT_LE(pair_size, scalar.size());
  std::array<std::size_t, n> pair_order{};
  const auto pairs =
      SymmetryKramersBasisInto(action, theta, basis.AsConst(), labels, output,
                               pair_order, std::span(scalar).first(pair_size));
  ASSERT_EQ(pairs.status, SolverStatus::kConverged);
  EXPECT_LT(pairs.final_gram, 1e-11);
  EXPECT_LT(pairs.final_covariance, 1e-11);
  EXPECT_LT(pairs.partner_defect, 1e-11);
  msg::println(
      "physical Kramers SALC convention={} n={} Gram={:.12e} "
      "covariance={:.12e} partner={:.12e} bytes={}",
      G::kConvention, n, pairs.final_gram, pairs.final_covariance,
      pairs.partner_defect, pair_size * sizeof(C));
  CopyInto(output, basis);
  const NDArray<C, 2> product(std::span(scalar).first(n * n), {n, n}),
      projected(std::span(scalar).subspan(n * n, n * n), {n, n});
  for (const auto& op : {metric, core}) {
    MatmulInto(op, basis, product);
    MatmulInto(basis.Adjoint(), product, projected);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        output.At({i, j}) = projected.At({pair_order[i], pair_order[j]});
      }
    }
    EXPECT_NO_THROW(KramersCheckHermitian(output.AsConst(), 1e-10));
  }
  const auto report = SymmetryKramersMetricInto(
      action, theta, basis.AsConst(), labels, metric, output, output_labels,
      NDArray<double, 1>(std::span(values).first(n), {n}),
      LapackWorkspace<C>{std::span(scalar).first(needed.scalar),
                         std::span(real).first(needed.real),
                         std::span(integer).first(needed.integer)});
#ifndef AUTOQC_USE_ZQUATEV
  if constexpr (G::Dimension(G::kBaseOrder) == 1 &&
                G::Dual(G::kBaseOrder) == G::kBaseOrder) {
    EXPECT_EQ(report.metric.backend_info,
              std::to_underlying(LapackError::kUnavailable));
    return;
  }
#endif
  ASSERT_EQ(report.metric.status, SolverStatus::kConverged);
  EXPECT_EQ(report.metric.rank, n);
  EXPECT_LT(report.basis_gram, 1e-11);
  EXPECT_LT(report.final_gram, 1e-11);
  EXPECT_LT(report.final_covariance, 1e-11);
  EXPECT_LT(report.final_pairing_defect, 1e-11);
}

TEST(SCFPointGroup,
     PhysicalRkbAndX2CLiftsRespectActualDoubleGroupAndThetaActions) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .MaxMemory(96)
                       .Build();
  constexpr std::size_t n = 10, m = 2 * n;
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kSpinor), n);
  const DiracOptions options{};
  const auto native = MakeAOFrame(mol.View(), AoRepresentation::kSpinor);
  BudgetAllocator tracked(mol.GetAllocator(), mol.MaxMemoryBytes());
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  std::array<C, n * n> overlap{}, kinetic{}, nuclear{}, small_nuclear{}, x2c{},
      direct{};
  const auto matrix = [](auto& a) { return NDArray<C, 2>(a, {n, n}); };
  for (auto op : {GtoOperator::kOverlap, GtoOperator::kKinetic,
                  GtoOperator::kNuclear, GtoOperator::kSmallNuclear}) {
    request.op = op;
    const GtoPlan plan(request, mol.View(), GtoSymmetry::kS1,
                       tracked.GetAllocator());
    auto output = op == GtoOperator::kOverlap   ? matrix(overlap)
                  : op == GtoOperator::kKinetic ? matrix(kinetic)
                  : op == GtoOperator::kNuclear ? matrix(nuclear)
                                                : matrix(small_nuclear);
    plan.Into(mol.View(), output.AsDynamic(), tracked.GetAllocator(), context);
  }
  std::array<C, m * m> metric4{}, hamiltonian4{};
  std::array<C, m * n> lift_data{};
  const NDArray<C, 2> s4(metric4, {m, m}), h4(hamiltonian4, {m, m}),
      lift(lift_data, {m, n});
  request.op = GtoOperator::kOverlap;
  const auto rkb = RkbOneBodyInto(mol.View(), request, options, s4, h4,
                                  tracked.GetAllocator(), context);
  {
    X2CWorkspace<C> workspace(n, tracked.GetAllocator());
    workspace.Decouple(s4.AsConst(), h4.AsConst(), matrix(x2c), lift,
                       options.light_speed);
    workspace.Compute(matrix(overlap).AsConst(), matrix(kinetic).AsConst(),
                      matrix(nuclear).AsConst(),
                      matrix(small_nuclear).AsConst(), matrix(direct),
                      options.light_speed);
  }
  double max_core_difference = 0, max_metric_difference = 0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      max_core_difference = std::max(
          max_core_difference, std::abs(x2c[i * n + j] - direct[i * n + j]));
      C gram{};
      for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t q = 0; q < m; ++q) {
          gram += std::conj(lift.At({p, i})) * s4.At({p, q}) * lift.At({q, j});
        }
      }
      max_metric_difference =
          std::max(max_metric_difference, std::abs(gram - overlap[i * n + j]));
    }
  }
  EXPECT_LT(max_core_difference, 1e-9);
  EXPECT_LT(max_metric_difference, 1e-10);
  std::array<std::size_t, 16UZ * m> d4{};
  std::array<std::uint8_t, 16UZ * m> p4{}, wrong{};
  std::array<std::size_t, 16UZ * n> d2{};
  std::array<std::uint8_t, 16UZ * n> p2{};
  std::array<std::size_t, 8> centers{};
  std::array<std::size_t, m> t4{};
  std::array<std::uint8_t, m> t4_phase{};
  std::array<std::size_t, n> t2{};
  std::array<std::uint8_t, n> t2_phase{};
  const auto theta4 = MolecularTimeReversalActionInto(mol, rkb, t4, t4_phase);
  const auto theta2 =
      MolecularTimeReversalActionInto(mol, native, t2, t2_phase);
  const auto max_abs = [](auto a) {
    double value = 1.;
    for (std::size_t i = 0; i < a.Size(); ++i) {
      value = std::max(value, std::abs(a.Read(a.LinearOffset(i))));
    }
    return value;
  };
  double max_absolute = 0, max_scaled = 0, max_lift = 0;
  const auto record = [&](double error, auto a) {
    max_absolute = std::max(max_absolute, error);
    max_scaled = std::max(max_scaled, error / max_abs(a));
    EXPECT_LE(error, 2e-10 * max_abs(a));
  };
  record(theta4.action.InvarianceError(s4.AsConst()), s4);
  record(theta4.action.InvarianceError(h4.AsConst()), h4);
  record(theta2.action.InvarianceError(matrix(x2c).AsConst()), matrix(x2c));
  max_lift = theta4.action.IntertwiningError(theta2.action, lift.AsConst());
  EXPECT_LE(max_lift, 2e-10 * max_abs(lift));
  const auto allocations = tracked.Stats().allocations;
  for (auto group : {PointGroup::kC1, PointGroup::kCi, PointGroup::kC2,
                     PointGroup::kCs, PointGroup::kC2h, PointGroup::kC2v,
                     PointGroup::kD2, PointGroup::kD2h}) {
    SCFVisitPointGroup(group, [&]<PointGroup g>() {
      using G = DoublePointGroupTable<g>;
      const auto four = MolecularSpinorPointGroupActionInto<g>(
          mol, rkb, std::span(d4).first(G::kOrder * m),
          std::span(p4).first(G::kOrder * m),
          std::span(centers).first(G::kBaseOrder));
      const auto two = MolecularSpinorPointGroupActionInto<g>(
          mol, native, std::span(d2).first(G::kOrder * n),
          std::span(p2).first(G::kOrder * n),
          std::span(centers).first(G::kBaseOrder));
      CheckPhysicalAdaptedMetric<m>(four.action, s4.AsConst(), h4.AsConst(),
                                    theta4.action);
      CheckPhysicalAdaptedMetric<n>(two.action, matrix(overlap).AsConst(),
                                    matrix(x2c).AsConst(), theta2.action);
      CheckPhysicalAdaptedFock<m, G, RkbSCFOrbitals>(
          four.action, rkb, s4.AsConst(), h4.AsConst());
      CheckPhysicalAdaptedFock<n>(two.action, native, matrix(overlap).AsConst(),
                                  matrix(x2c).AsConst());
      CheckPhysicalAdaptedFock<m, G, RkbSCFOrbitals, RequireTimeReversal>(
          four.action, rkb, s4.AsConst(), h4.AsConst(), theta4.action);
      CheckPhysicalAdaptedFock<n, G, SCFIndependentOrbitals,
                               RequireTimeReversal>(
          two.action, native, matrix(overlap).AsConst(), matrix(x2c).AsConst(),
          theta2.action);
      record(four.action.InvarianceError(s4.AsConst()), s4);
      record(four.action.InvarianceError(h4.AsConst()), h4);
      record(two.action.InvarianceError(matrix(overlap).AsConst()),
             matrix(overlap));
      record(two.action.InvarianceError(matrix(x2c).AsConst()), matrix(x2c));
      const auto error =
          four.action.IntertwiningError(two.action, lift.AsConst());
      max_lift = std::max(max_lift, error);
      EXPECT_LE(error, 2e-10 * max_abs(lift));
      EXPECT_EQ(theta4.action.CommutationError(four.action), 0.);
      EXPECT_EQ(theta2.action.CommutationError(two.action), 0.);
      if constexpr (g == PointGroup::kCi) {
        std::ranges::copy(p4, wrong.begin());
        for (std::uint16_t element = 0; element < G::kOrder; ++element) {
          if (std::popcount(G::CoordinateMask(element)) % 2) {
            for (std::size_t i = n; i < m; ++i) {
              wrong[element * m + i] = (wrong[element * m + i] + 2) & 3;
            }
          }
        }
        const MonomialGroupAction<G> false_scalar_small(
            m, std::span(d4).first(G::kOrder * m),
            std::span(wrong).first(G::kOrder * m));
        EXPECT_GT(false_scalar_small.InvarianceError(h4.AsConst()), 1.);
      }
    });
  }
  EXPECT_EQ(tracked.Stats().allocations, allocations);
  auto time_odd = x2c;
  time_odd[0] += .1;
  EXPECT_GT(theta2.action.InvarianceError(matrix(time_odd).AsConst()), .09);
  msg::println(
      "spinor-action maxima: matrix_abs={:.6e} matrix_scaled={:.6e} "
      "lift_abs={:.6e} metric_abs={:.6e} x2c_abs={:.6e}",
      max_absolute, max_scaled, max_lift, max_metric_difference,
      max_core_difference);
  context.Close();
  runtime.Shutdown();
}

TEST(SCFPointGroup, FullComplexCoulombIntegralsRespectPhysicalSpinorActions) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .MaxMemory(96)
                       .Build();
  constexpr std::size_t n = 10;
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kSpinor), n);
  const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpinor);
  BudgetAllocator tracked(mol.GetAllocator(), mol.MaxMemoryBytes());
  std::array<C, n * n * n * n> data{};
  const NDArray<C, 4> eri(data, {n, n, n, n});
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  {
    const GtoPlan plan(request, mol.View(), GtoSymmetry::kS1,
                       tracked.GetAllocator());
    plan.Into(mol.View(), eri.AsDynamic(), tracked.GetAllocator(), context);
  }
  EXPECT_THROW(
      (GtoPlan(request, mol.View(), GtoSymmetry::kS8, tracked.GetAllocator())),
      ArrayError);
  std::array<std::size_t, 16UZ * n> destination{};
  std::array<std::uint8_t, 16UZ * n> phase{};
  std::array<std::size_t, 8> centers{};
  std::array<std::size_t, n> partner{};
  std::array<std::uint8_t, n> theta_phase{};
  const auto theta =
      MolecularTimeReversalActionInto(mol, frame, partner, theta_phase);
  double max_absolute = 0, error_norm2 = 0, reference_norm2 = 0;
  const auto compare = [&](auto d, auto p, bool antiunitary) {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t k = 0; k < n; ++k) {
          for (std::size_t l = 0; l < n; ++l) {
            const auto exponent = (p[j] + p[l] + 8 - p[i] - p[k]) & 3;
            auto expected = eri.At({i, j, k, l});
            if (antiunitary) {
              expected = std::conj(expected);
            }
            const auto actual =
                MonomialQuarterTurn(exponent, eri.At({d[i], d[j], d[k], d[l]}));
            const auto difference = actual - expected;
            max_absolute = std::max(max_absolute, std::abs(difference));
            error_norm2 += std::norm(difference);
            reference_norm2 += std::norm(expected);
          }
        }
      }
    }
  };
  const auto allocations = tracked.Stats().allocations;
  for (auto group : {PointGroup::kC1, PointGroup::kCi, PointGroup::kC2,
                     PointGroup::kCs, PointGroup::kC2h, PointGroup::kC2v,
                     PointGroup::kD2, PointGroup::kD2h}) {
    SCFVisitPointGroup(group, [&]<PointGroup g>() {
      using G = DoublePointGroupTable<g>;
      const auto action = MolecularSpinorPointGroupActionInto<g>(
          mol, frame, std::span(destination).first(G::kOrder * n),
          std::span(phase).first(G::kOrder * n),
          std::span(centers).first(G::kBaseOrder));
      for (std::uint16_t element = 0; element < G::kOrder; ++element) {
        compare(action.action.Destinations(element),
                action.action.Phases(element), false);
      }
    });
  }
  compare(theta.action.Destinations(), theta.action.Phases(), true);
  const auto normalized = std::sqrt(error_norm2 / reference_norm2);
  EXPECT_LT(max_absolute, 1e-12);
  EXPECT_LT(normalized, 1e-12);
  EXPECT_EQ(tracked.Stats().allocations, allocations);
  msg::println(
      "spinor Coulomb defects: max_abs={:.6e} normalized_frobenius={:.6e}",
      max_absolute, normalized);
  context.Close();
  runtime.Shutdown();
}

TEST(SCFPointGroup, SchurMetricUsesCopySpaceAndDropsWholeRowMultiplets) {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<PointGroup::kD2>;
  constexpr std::size_t n = 6;
  std::array<std::size_t, G::kOrder * n> maps{};
  std::array<std::uint8_t, G::kOrder * n> phases{};
  // Three spin-1/2 copies. No integral provider or production SALC indexing
  // participates in the independent copy-space metric below.
  for (std::uint16_t g = 0; g < G::kOrder; ++g) {
    const auto u = G::Representation(4, g);
    for (unsigned j = 0; j < 2; ++j) {
      for (unsigned i = 0; i < 2; ++i) {
        if (std::abs(u[2 * i + j]) > .5) {
          unsigned exponent = 0;
          while (exponent < 4 &&
                 std::abs(std::polar(1., exponent * std::acos(-1.) / 2) -
                          u[2 * i + j]) > 1e-12) {
            ++exponent;
          }
          ASSERT_LT(exponent, 4);
          for (std::size_t copy = 0; copy < 3; ++copy) {
            maps[g * n + 2 * copy + j] = 2 * copy + i;
            phases[g * n + 2 * copy + j] = exponent;
          }
        }
      }
    }
  }
  const MonomialGroupAction<G> action(n, maps, phases);
  constexpr auto size = MonomialSALCWorkspace<G>(n);
  std::array<C, n * n> b{}, s{}, x{};
  std::array<C, size.scalar> salc_work{};
  std::array<std::size_t, size.index> indices{};
  std::array<SymmetryBasisLabel, n> labels{}, output_labels{};
  const NDArray<C, 2> basis(b, {n, n}), metric(s, {n, n}), output(x, {n, n});
  MonomialSALCInto(action, basis, labels, salc_work, indices);
  const auto fill_metric = [&](double small) {
    FillInto(metric, C{});
    const std::array<double, 3> diagonal{small, 2., 4.};
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        C value{};
        for (unsigned k = 0; k < 3; ++k) {
          value += diagonal[k] / 3 *
                   std::polar(1., 2 * std::acos(-1.) *
                                      (static_cast<double>(i) -
                                       static_cast<double>(j)) *
                                      k / 3);
        }
        for (unsigned row = 0; row < 2; ++row) {
          metric.At({2 * i + row, 2 * j + row}) = value;
        }
      }
    }
  };
  const auto needed = SymmetryMetricWorkspace<G>(labels);
  BudgetAllocator budget(SystemAllocator());
  auto scalar = AllocateSolverBuffer<C>(budget.GetAllocator(), needed.scalar);
  auto real = AllocateSolverBuffer<double>(budget.GetAllocator(), needed.real);
  auto integer =
      AllocateSolverBuffer<int>(budget.GetAllocator(), needed.integer);
  const LapackWorkspace<C> workspace{scalar.Span(), real.Span(),
                                     integer.Span()};
  const auto allocations = budget.Stats().allocations;
  std::array<double, n> values{};
  const auto run = [&](WhiteningOptions options = {}) {
    return SymmetryMetricInto(
        action, basis.AsConst(), labels, metric.AsConst(), output,
        output_labels, NDArray<double, 1>(values, {n}), workspace, options);
  };
  fill_metric(1e-14);
  const auto report = run();
  ASSERT_EQ(report.metric.status, SolverStatus::kConverged);
  ASSERT_EQ(report.metric.rank, 4);
  EXPECT_LT(report.final_gram, 1e-12);
  EXPECT_LT(report.final_covariance, 1e-12);
  EXPECT_EQ(output_labels[0].row, 0);
  EXPECT_EQ(output_labels[1].row, 1);
  EXPECT_EQ(output_labels[2].copy, 1);
  EXPECT_EQ(output_labels[4].irrep, std::numeric_limits<std::uint16_t>::max());
  for (std::size_t j = 0; j < n; ++j) {
    EXPECT_NEAR(values[j], j < 2 ? 0. : (j < 4 ? 2. : 4.), 2e-14);
    for (std::size_t k = 0; k < 4; ++k) {
      C sum{};
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          sum += std::conj(output.At({p, j})) * metric.At({p, q}) *
                 output.At({q, k});
        }
      }
      EXPECT_NEAR(std::abs(sum - C(j == k)), 0., 2e-13);
    }
    EXPECT_EQ(output.At({j, 4}), C{});
    EXPECT_EQ(output.At({j, 5}), C{});
  }
  const auto original = x;
  const auto original_labels = output_labels;
  auto short_space = workspace;
  short_space.scalar = short_space.scalar.first(needed.scalar - 1);
  EXPECT_THROW(SymmetryMetricInto(action, basis.AsConst(), labels,
                                  metric.AsConst(), output, output_labels,
                                  NDArray<double, 1>(values, {n}), short_space),
               ArrayError);
  EXPECT_EQ(x, original);
  EXPECT_EQ(output_labels, original_labels);
  EXPECT_THROW(SymmetryMetricInto(action, basis.AsConst(), labels,
                                  metric.AsConst(), basis, output_labels,
                                  NDArray<double, 1>(values, {n}), workspace),
               ArrayError);
  EXPECT_EQ(x, original);
  metric.At({0, 0}) += .01;
  EXPECT_EQ(run().metric.status, SolverStatus::kInvalidAssumption);
  EXPECT_EQ(x, original);
  fill_metric(-.1);
  EXPECT_EQ(run().metric.status, SolverStatus::kInvalidAssumption);
  EXPECT_EQ(x, original);
  fill_metric(0);
  metric.At({0, 1}) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(run().metric.status, SolverStatus::kNonfinite);
  EXPECT_EQ(x, original);
  fill_metric(1e-8);
  metric.At({0, 0}) +=
      2e-12;  // Tiny broken row symmetry amplified by whitening.
  auto options = WhiteningOptions{};
  options.relative_cutoff = 1e-14;
  const auto amplified = run(options);
  EXPECT_EQ(amplified.metric.status, SolverStatus::kInvalidAssumption);
  EXPECT_GT(amplified.final_gram, 1e-7);
  fill_metric(1.);
  std::array<C, 2UZ * n * n> strided_basis{}, strided_metric{},
      strided_output{};
  std::array<double, 2UZ * n> strided_spectrum{};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      strided_basis[2 * n * i + 2 * (n - 1 - j)] = std::conj(basis.At({i, j}));
      strided_metric[2 * n * i + 2 * (n - 1 - j)] =
          std::conj(metric.At({i, j}));
    }
  }
  const NDArray<const C, 2> packed_b(strided_basis, {n, n},
                                     {static_cast<std::ptrdiff_t>(2 * n), -2},
                                     2 * (n - 1), true),
      packed_s(strided_metric, {n, n}, {static_cast<std::ptrdiff_t>(2 * n), -2},
               2 * (n - 1), true);
  const NDArray<C, 2> packed_x(strided_output, {n, n},
                               {static_cast<std::ptrdiff_t>(2 * n), -2},
                               2 * (n - 1));
  const auto strided = SymmetryMetricInto(
      action, packed_b, labels, packed_s, packed_x, output_labels,
      NDArray<double, 1>(strided_spectrum, {n}, {-2}, 2 * (n - 1)), workspace);
  ASSERT_EQ(strided.metric.status, SolverStatus::kConverged);
  EXPECT_EQ(strided.metric.rank, n);
  EXPECT_LT(strided.final_gram, 1e-12);
  EXPECT_LT(strided.final_covariance, 1e-12);
  const auto contiguous = run();
  ASSERT_EQ(contiguous.metric.status, SolverStatus::kConverged);
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_NEAR(strided_spectrum[2 * (n - 1 - i)], values[i], 2e-14);
    for (std::size_t j = 0; j < n; ++j) {
      EXPECT_NEAR(std::abs(packed_x.At({i, j}) - output.At({i, j})), 0., 2e-13);
    }
  }
  auto fake_labels = labels;
  fake_labels[1].row = 0;
  const auto saved_output = x;
  EXPECT_THROW(SymmetryMetricInto(action, basis.AsConst(), fake_labels,
                                  metric.AsConst(), output, output_labels,
                                  NDArray<double, 1>(values, {n}), workspace),
               ArrayError);
  EXPECT_EQ(x, saved_output);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

template <class G>
struct MultipletTestOrbitals : SCFIndependentOrbitals {
  using OrbitalChart = SCFMultipletOrbitalChart<G>;
  explicit MultipletTestOrbitals(std::span<const SymmetryBasisLabel> labels)
      : labels(labels) {}
  static std::size_t OrbitalGroup(std::size_t) {
    return 0;
  }
  std::span<const SymmetryBasisLabel> SymmetryLabels(std::size_t group) const {
    ArrayRequire(group == 0, ArrayErrorCode::kBounds);
    return labels;
  }
  std::span<const SymmetryBasisLabel> labels;
};

TEST(SCFPointGroup,
     MultipletChartConnectsSharedResponseAndSOSCFWithExactBudget) {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<PointGroup::kD2>;
  using Chart = SCFMultipletOrbitalChart<G>;
  constexpr std::size_t n = 6;
  const AOFrame frame{{}, AoRepresentation::kSpinor, n};
  const BasisDigest identity{};
  std::array<SymmetryBasisLabel, n> labels{};
  for (std::size_t p = 0; p < n; ++p) {
    labels[p] = {G::kConvention, p / 2, 4, static_cast<std::uint16_t>(p % 2)};
  }
  const MultipletTestOrbitals<G> orbitals(labels);
  std::array<C, n * n> c{}, d{}, f{}, core{}, overlap{}, effective{};
  std::array<double, n> energies{}, occ{1, 1, 0, 0, 0, 0};
  for (std::size_t i = 0; i < n; ++i) {
    c[i * n + i] = overlap[i * n + i] = 1.;
    for (std::size_t j = 0; j < n; ++j) {
      if (i % 2 != j % 2) {
        continue;
      }
      core[i * n + j] = i == j
                            ? C(static_cast<double>(labels[i].copy) - 1.)
                            : C(.12 * static_cast<double>(1 + labels[i].copy +
                                                          labels[j].copy),
                                .03 * (static_cast<double>(labels[i].copy) -
                                       static_cast<double>(labels[j].copy)));
    }
  }
  SCFStateView<C> state{frame, 1, d, f, c, energies, occ};
  const auto density = [&](std::size_t) {
    FillInto(state.Density(0), C{});
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t k = 0; k < n; ++k) {
          d[i * n + j] += c[i * n + k] * occ[k] * std::conj(c[j * n + k]);
        }
      }
    }
  };
  const auto build = [&](SCFStateView<C> current, std::span<C> iteration_fock) {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        current.Fock(0).At({i, j}) =
            core[i * n + j] +
            .07 * (1 + .1 * static_cast<double>(labels[i].copy)) *
                (1 + .1 * static_cast<double>(labels[j].copy)) *
                current.Density(0).At({i, j});
      }
    }
    std::ranges::copy(current.fock, iteration_fock.begin());
  };
  const auto energy = [&] {
    double value = 0;
    for (std::size_t i = 0; i < n * n; ++i) {
      value += std::real(.5 * (core[i] + f[i]) * std::conj(d[i]));
    }
    return value;
  };
  density(0);
  build(state, effective);
  BudgetAllocator budget(SystemAllocator());
  const auto occupation = [&](std::size_t, std::size_t i) { return occ[i]; };
  SCFResponseWorkspace<C, Chart> response(frame, identity, n, 1, occupation,
                                          orbitals, budget.GetAllocator());
  EXPECT_EQ(response.Bytes(), sizeof(response) + budget.Stats().live_bytes);
  response.Rebase(
      frame, identity, n,
      [&](std::size_t) { return NDArray<const C, 2>(c, {n, n}); },
      [&](std::size_t) { return NDArray<const C, 2>(d, {n, n}); },
      [&](std::size_t) { return NDArray<const C, 2>(f, {n, n}); }, occupation);
  ASSERT_EQ(response.Coordinates(), 2U);
  std::array<C, 2> gradient{}, direction{C(.2, .1), C(-.3, .11)}, hv{},
      expected{};
  std::array<double, 2> diagonal{};
  response.GradientInto(NDArray<C, 1>(gradient, {2}));
  response.OrbitalDiagonalInto(NDArray<double, 1>(diagonal, {2}));
  for (std::size_t k = 0; k < 2; ++k) {
    const auto q = 2 * (k + 1);
    EXPECT_NEAR(std::abs(gradient[k] - 2 * std::sqrt(2.) * f[q * n]), 0.,
                1e-12);
    EXPECT_NEAR(diagonal[k], 2 * std::real(f[q * n + q] - f[0]), 1e-12);
  }
  const auto ao_response = [&](const AOFrame& input_frame,
                               NDArray<const C, 3> delta,
                               NDArray<C, 3> output) {
    EXPECT_EQ(input_frame, frame);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        output.At({0, i, j}) = .07 *
                               (1 + .1 * static_cast<double>(labels[i].copy)) *
                               (1 + .1 * static_cast<double>(labels[j].copy)) *
                               delta.At({0, i, j});
      }
    }
  };
  const Chart chart(NDArray<const double, 2>(occ, {1, n}), labels,
                    budget.GetAllocator());
  auto work = AllocateSolverBuffer<C>(budget.GetAllocator(),
                                      chart.HessianWorkspaceElements());
  std::array<C, n * n> dd{}, df{};
  chart.DensityResponseAtOriginInto(NDArray<const C, 1>(direction, {2}),
                                    NDArray<C, 3>(dd, {1, n, n}));
  ao_response(frame, NDArray<const C, 3>(dd, {1, n, n}),
              NDArray<C, 3>(df, {1, n, n}));
  chart.HessianAtOriginInto(NDArray<const C, 3>(f, {1, n, n}),
                            NDArray<const C, 3>(df, {1, n, n}),
                            NDArray<const C, 1>(direction, {2}),
                            NDArray<C, 1>(expected, {2}), work.Span());
  const auto allocations = budget.Stats().allocations;
  response.ApplyInto(NDArray<const C, 1>(direction, {2}),
                     NDArray<C, 1>(hv, {2}), ao_response);
  for (std::size_t k = 0; k < 2; ++k) {
    EXPECT_NEAR(std::abs(hv[k] - expected[k]), 0., 1e-12);
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  {
    const auto live = budget.Stats().live_bytes;
    SCFResponseWorkspace<C, Chart> exact(frame, identity, n, 1, occupation,
                                         orbitals, budget.GetAllocator(),
                                         response.Bytes());
    EXPECT_EQ(exact.Bytes(), sizeof(exact) + budget.Stats().live_bytes - live);
  }
  const auto before = budget.Stats().live_bytes;
  EXPECT_THROW((SCFResponseWorkspace<C, Chart>(
                   frame, identity, n, 1, occupation, orbitals,
                   budget.GetAllocator(), response.Bytes() - 1)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, before);
  SOSCFOptions options;
  options.start_gradient = 10.;
  options.history = 2;
  SCFSOSCFWorkspace<C, Chart> steps(n, 1, budget.GetAllocator(), options,
                                    orbitals);
  EXPECT_EQ(steps.Bytes(), sizeof(steps) + budget.Stats().live_bytes - before);
  const SCFProblemView<C> problem{frame, NDArray<const C, 2>(overlap, {n, n}),
                                  NDArray<const C, 2>(core, {n, n}), 0};
  steps.Validate(problem, state, orbitals, options);
  SCFReport report;
  report.energy = energy();
  report.gradient_norm = .5;
  const auto old_energy = report.energy;
  const auto step_allocations = budget.Stats().allocations;
  EXPECT_TRUE(steps.TryStep(state, effective, n, orbitals, build, density,
                            energy, report));
  EXPECT_LT(energy(), old_energy);
  EXPECT_GT(report.soscf_steps, 0U);
  EXPECT_EQ(budget.Stats().allocations, step_allocations);
  // Every copied row has the same finite rotation; off-row entries stay zero.
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      EXPECT_NEAR(
          std::abs(c[2 * i * n + 2 * j] - c[(2 * i + 1) * n + 2 * j + 1]), 0.,
          1e-12);
      EXPECT_EQ(c[2 * i * n + 2 * j + 1], C{});
    }
  }
  {
    BudgetAllocator second(SystemAllocator());
    SCFSOSCFWorkspace<C, Chart> shared(n, 2, second.GetAllocator(), options,
                                       orbitals);
    EXPECT_EQ(shared.Bytes(), sizeof(shared) + second.Stats().live_bytes);
    EXPECT_THROW(
        (SCFSOSCFWorkspace<C, Chart>(n, 2, second.GetAllocator(), options,
                                     orbitals, shared.Bytes() - 1)),
        ArrayError);
  }
}

template <PointGroup group>
void CheckScalarSchurEigh() {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<group>;
  constexpr std::size_t n = [] {
    std::size_t count = 0;
    for (std::uint16_t g = 0; g < G::kIrrepCount; ++g) {
      count += 2 * G::Dimension(g);
    }
    return count;
  }();
  std::array<SymmetryBasisLabel, n> labels{};
  std::array<C, n * n> matrix{}, vectors{}, dense_vectors{};
  std::array<double, n> values{}, dense_values{}, oracle{};
  std::size_t first = 0;
  for (std::uint16_t g = 0; g < G::kIrrepCount; ++g) {
    const auto d = G::Dimension(g);
    const double a = static_cast<double>(g) - .5,
                 b = static_cast<double>(g) + .7;
    const C off{.2, .1};
    for (unsigned row = 0; row < d; ++row) {
      labels[first + row] = {G::kConvention, 0, g,
                             static_cast<std::uint16_t>(row)};
      labels[first + d + row] = {G::kConvention, 1, g,
                                 static_cast<std::uint16_t>(row)};
      matrix[(first + row) * n + first + row] = a;
      matrix[(first + d + row) * n + first + d + row] = b;
      matrix[(first + row) * n + first + d + row] = off;
      matrix[(first + d + row) * n + first + row] = std::conj(off);
      const auto gap = std::sqrt(.25 * (a - b) * (a - b) + std::norm(off));
      oracle[first + row] = .5 * (a + b) - gap;
      oracle[first + d + row] = .5 * (a + b) + gap;
    }
    first += 2 * d;
  }
  BudgetAllocator budget(SystemAllocator());
  const auto size = SymmetryEighWorkspace<G>(labels);
  auto scalar = AllocateSolverBuffer<C>(budget.GetAllocator(), size.scalar);
  auto real = AllocateSolverBuffer<double>(budget.GetAllocator(), size.real);
  auto integer = AllocateSolverBuffer<int>(budget.GetAllocator(), size.integer);
  const LapackWorkspace<C> workspace{scalar.Span(), real.Span(),
                                     integer.Span()};
  const auto allocations = budget.Stats().allocations;
  const NDArray<const C, 2> input(matrix, {n, n});
  const NDArray<C, 2> output(vectors, {n, n});
  auto result = SymmetryEighInto<G>(
      input, labels, NDArray<double, 1>(values, {n}), output, workspace);
  ASSERT_EQ(result.status, SolverStatus::kConverged);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  for (std::size_t j = 0; j < n; ++j) {
    EXPECT_NEAR(values[j], oracle[j], 1e-12);
  }
  double residual = 0, gram = 0, squared = 0, norm = 0;
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t j = 0; j < n; ++j) {
      C hv{}, inner{};
      for (std::size_t k = 0; k < n; ++k) {
        hv += matrix[p * n + k] * vectors[k * n + j];
        inner += std::conj(vectors[k * n + p]) * vectors[k * n + j];
      }
      const double defect = std::abs(hv - vectors[p * n + j] * values[j]);
      residual = std::max(residual, defect);
      gram = std::max(gram, std::abs(inner - C(p == j)));
      squared += defect * defect;
      norm += std::norm(hv);
    }
  }
  EXPECT_LT(residual, 1e-11);
  EXPECT_LT(gram, 1e-12);
  EXPECT_LT(std::sqrt(squared / norm), 1e-12);
  const auto dense_size = EighWorkspace<C>(n, false);
  auto dense_scalar =
      AllocateSolverBuffer<C>(budget.GetAllocator(), dense_size.scalar);
  auto dense_real =
      AllocateSolverBuffer<double>(budget.GetAllocator(), dense_size.real);
  auto dense_integer =
      AllocateSolverBuffer<int>(budget.GetAllocator(), dense_size.integer);
  ASSERT_EQ(EighInto(input, NDArray<double, 1>(dense_values, {n}),
                     NDArray<C, 2>(dense_vectors, {n, n}),
                     LapackWorkspace<C>{dense_scalar.Span(), dense_real.Span(),
                                        dense_integer.Span()}),
            0);
  auto ordered = values;
  std::sort(ordered.begin(), ordered.end());
  for (std::size_t j = 0; j < n; ++j) {
    EXPECT_NEAR(ordered[j], dense_values[j], 1e-12);
  }
  std::array<C, 2UZ * n * n> strided_input{}, strided_vectors{};
  std::array<double, 2UZ * n> strided_values{};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      strided_input[2 * n * i + 2 * (n - 1 - j)] = std::conj(matrix[i * n + j]);
    }
  }
  const NDArray<const C, 2> input_view(strided_input, {n, n},
                                       {static_cast<std::ptrdiff_t>(2 * n), -2},
                                       2 * (n - 1), true);
  const NDArray<C, 2> vector_view(strided_vectors, {n, n},
                                  {static_cast<std::ptrdiff_t>(2 * n), -2},
                                  2 * (n - 1));
  const NDArray<double, 1> value_view(strided_values, {n}, {-2}, 2 * (n - 1));
  const auto stable_allocations = budget.Stats().allocations;
  ASSERT_EQ(SymmetryEighInto<G>(input_view, labels, value_view, vector_view,
                                workspace)
                .status,
            SolverStatus::kConverged);
  EXPECT_EQ(budget.Stats().allocations, stable_allocations);
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_NEAR(value_view.At({i}), values[i], 1e-12);
    for (std::size_t j = 0; j < n; ++j) {
      EXPECT_NEAR(std::abs(vector_view.At({i, j}) - output.At({i, j})), 0.,
                  1e-12);
    }
  }
  const auto saved_vectors = vectors;
  const auto saved_values = values;
  auto short_space = workspace;
  short_space.scalar = short_space.scalar.first(size.scalar - 1);
  EXPECT_THROW(
      SymmetryEighInto<G>(input, labels, NDArray<double, 1>(values, {n}),
                          output, short_space),
      ArrayError);
  EXPECT_EQ(vectors, saved_vectors);
  EXPECT_EQ(values, saved_values);
  matrix[2] = .031;
  matrix[2 * n] = .031;
  EXPECT_EQ(SymmetryEighInto<G>(input, labels, NDArray<double, 1>(values, {n}),
                                output, workspace)
                .status,
            SolverStatus::kInvalidAssumption);
  EXPECT_EQ(vectors, saved_vectors);
  EXPECT_EQ(values, saved_values);
  msg::println(
      "scalar Schur group={} n={} residual={:.12e} residual_norm={:.12e} "
      "Gram={:.12e}",
      static_cast<unsigned>(group), n, residual, std::sqrt(squared / norm),
      gram);
}

TEST(SCFPointGroup, ScalarSchurEighKeepsRowsAndMatchesIndependentFullSpectrum) {
  CheckScalarSchurEigh<PointGroup::kC1>();
  CheckScalarSchurEigh<PointGroup::kCi>();
  CheckScalarSchurEigh<PointGroup::kC2>();
  CheckScalarSchurEigh<PointGroup::kCs>();
  CheckScalarSchurEigh<PointGroup::kC2h>();
  CheckScalarSchurEigh<PointGroup::kC2v>();
  CheckScalarSchurEigh<PointGroup::kD2>();
  CheckScalarSchurEigh<PointGroup::kD2h>();
}

template <class Antiunitary, class Physical = SCFIndependentOrbitals>
void CheckAdaptedNativeSpinorSCF() {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<PointGroup::kC2v>;
  using Policy = SCFAdaptedOrbitals<G, Physical, Antiunitary>;
  constexpr bool rkb = std::same_as<Physical, RkbSCFOrbitals>;
  using Representation = std::conditional_t<rkb, Rkb4C, Spinor2C>;
  using Chart = typename Policy::OrbitalChart;
  constexpr bool paired = std::same_as<Antiunitary, RequireTimeReversal>;
  constexpr std::size_t n = rkb ? 28 : 14;
  const auto mol = PointGroupWater();
  const auto frame =
      MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                  rkb ? AOFrameLayout::kRkb : AOFrameLayout::kNative,
                  rkb ? DiracOptions{}.SmallScale() : 1.);
  ASSERT_EQ(frame.dimension, n);
  BudgetAllocator budget(mol.GetAllocator(), mol.MaxMemoryBytes());
  Runtime runtime;
  ExecutionContext context(runtime);
  std::array<C, n * n> s{}, h{}, scratch{}, j{}, k{};
  const NDArray<C, 2> overlap(s, {n, n}), core(h, {n, n});
  GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpinor};
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  if constexpr (rkb) {
    RkbOneBodyInto(mol.View(), request, DiracOptions{}, overlap, core,
                   budget.GetAllocator(), context);
  } else {
    for (auto op : {GtoOperator::kOverlap, GtoOperator::kKinetic,
                    GtoOperator::kNuclear}) {
      request.op = op;
      const GtoPlan plan(request, mol.View(), GtoSymmetry::kS1,
                         budget.GetAllocator());
      const auto output = op == GtoOperator::kOverlap ? overlap
                          : op == GtoOperator::kKinetic
                              ? core
                              : NDArray<C, 2>(scratch, {n, n});
      plan.Into(mol.View(), output.AsDynamic(), budget.GetAllocator(), context);
    }
    CopyInto(NDArray<const C, 2>(scratch, {n, n}), core, C{1}, C{1});
  }
  request.op = GtoOperator::kCoulomb;
  const auto jk_plan = [&] {
    if constexpr (rkb) {
      return RkbJKPlan(mol.View(), request, JKAlgorithm::kInCore,
                       RkbHamiltonian<DiracOptions{}>{}, budget.GetAllocator(),
                       context);
    } else {
      return JKPlan<C>(mol.View(), request, JKAlgorithm::kInCore,
                       GtoSymmetry::kS1, budget.GetAllocator(), context);
    }
  }();
  using JK = std::conditional_t<rkb, RkbJKWorkspace, JKWorkspace<C>>;
  JK jk(jk_plan, 1, budget.GetAllocator());
  const std::array outputs{
      JKOutput<C>{NDArray<C, 2>(j, {n, n}), NDArray<C, 2>(k, {n, n})}};
  const auto build = [&](SCFStateView<C> state, std::span<C> effective) {
    const std::array densities{DensityView<C>{frame, state.Density(0).AsConst(),
                                              DensitySymmetry::kHermitian}};
    jk.Compute(densities, outputs);
    CopyInto(core.AsConst(), state.Fock(0));
    const std::array targets{state.Fock(0)};
    DeterminantJKClosure<GeneralSpinor, Representation>::AccumulateInto(
        1., std::span<const JKOutput<C>>(outputs),
        std::span<const NDArray<C, 2>>(targets));
    std::ranges::copy(state.fock, effective.begin());
  };
  const auto owner_resource = AcquireDefaultResources();
  const auto owner_before = owner_resource->Stats().live_bytes;
  const SCFMolecularOrbitals<PointGroup::kC2v, Physical, Antiunitary> prepared(
      mol, frame);
  const auto& adapted = prepared.View();
  const auto prepared_bytes = prepared.Bytes();
  EXPECT_EQ(
      prepared_bytes,
      sizeof(prepared) + owner_resource->Stats().live_bytes - owner_before);
  EXPECT_GE(prepared.PreparationBytes(), prepared.AdmittedBytes());
  std::array<C, n * n> dense_d{}, dense_f{}, dense_c{}, adapted_d{},
      adapted_f{}, adapted_c{};
  std::array<double, n> dense_e{}, dense_o{}, adapted_e{}, adapted_o{};
  SCFStateView<C> dense_state{frame,   1,       dense_d, dense_f,
                              dense_c, dense_e, dense_o},
      state{frame, 1, adapted_d, adapted_f, adapted_c, adapted_e, adapted_o};
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  const std::array filling{SCFOccupation{10, 0, 1}};
  const SCFProblemView<C> problem{frame, overlap.AsConst(), core.AsConst(),
                                  NuclearRepulsion(mol.View())};
  SCFWorkspace<C> dense(n, 1, budget.GetAllocator(), options),
      workspace(n, 1, budget.GetAllocator(), options);
  const auto allocations = budget.Stats().allocations;
  const auto reference = dense.Run(problem, filling, dense_state, build, false,
                                   Physical{}, nullptr);
  ASSERT_TRUE(reference.converged);
  const auto result =
      workspace.Run(problem, filling, state, build, false, adapted, nullptr);
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_NEAR(result.energy, reference.energy, 1e-9);
  double error = 0, squared = 0, norm = 0;
  for (std::size_t i = 0; i < n * n; ++i) {
    error = std::max({error, std::abs(adapted_d[i] - dense_d[i]),
                      std::abs(adapted_f[i] - dense_f[i])});
    squared += std::norm(adapted_d[i] - dense_d[i]) +
               std::norm(adapted_f[i] - dense_f[i]);
    norm += std::norm(dense_d[i]) + std::norm(dense_f[i]);
  }
  EXPECT_LT(error, 1e-8);
  EXPECT_LT(std::sqrt(squared / norm), 1e-9);
  EXPECT_LT(prepared.Action().InvarianceError(state.Density(0).AsConst()),
            1e-10);
  if constexpr (paired) {
    EXPECT_LT(
        prepared.TimeReversal().InvarianceError(state.Density(0).AsConst()),
        1e-10);
    EXPECT_LT(SymmetryKramersPairingDefect<G>(prepared.TimeReversal(),
                                              state.Coefficients(0).AsConst(),
                                              adapted.SymmetryLabels(0)),
              1e-10);
  }
  if constexpr (!rkb) {
    const auto rhf = RHF(mol)
                         .WithOptions(options)
                         .WithInitialGuess(InitialGuessKind::kCore)
                         .Run();
    EXPECT_NEAR(result.energy, rhf.Report().energy, 1e-9);
  }
  options.soscf.emplace();
  options.soscf->start_gradient = 100.;
  SCFWorkspace<C> second(n, 1, budget.GetAllocator(), options);
  SCFSOSCFWorkspace<C, Chart> steps(n, 1, budget.GetAllocator(), *options.soscf,
                                    adapted);
  const auto second_allocations = budget.Stats().allocations;
  const auto accelerated =
      second.Run(problem, filling, state, build, false, adapted, &steps);
  ASSERT_TRUE(accelerated.converged);
  EXPECT_GT(accelerated.soscf_steps, 0U);
  EXPECT_NEAR(accelerated.energy, result.energy, 1e-9);
  EXPECT_EQ(budget.Stats().allocations, second_allocations);
  if constexpr (rkb) {
    std::size_t active_count = 0;
    const auto boundary =
        -DiracOptions{}.light_speed * DiracOptions{}.light_speed;
    for (std::size_t j = 0; j < n; ++j) {
      const bool positive = adapted_e[j] > boundary;
      EXPECT_EQ(adapted.SOSCFActive(n, j), positive);
      if (!positive) {
        EXPECT_EQ(adapted_o[j], 0.);
      }
      active_count += positive;
    }
    EXPECT_EQ(active_count, n / 2);
  }
  msg::println(
      "adapted SCF rkb={} paired={} dense={:.14f} adapted={:.14f} "
      "SOSCF={:.14f} DF_abs={:.12e} DF_norm={:.12e} steps={}",
      rkb, paired, reference.energy, result.energy, accelerated.energy, error,
      std::sqrt(squared / norm), accelerated.soscf_steps);
  if constexpr (!rkb) {
    // Freeze a nonstationary point in the same physical manifold, then compare
    // full AO response projected by E with the reduced response. Scalar spectra
    // and energy agreement alone do not validate this tangent/JK connection.
    const Chart trial(NDArray<const double, 2>(adapted_o, {1, n}),
                      adapted.SymmetryLabels(0), budget.GetAllocator());
    auto displacement =
        AllocateSolverBuffer<C>(budget.GetAllocator(), trial.Coordinates());
    for (std::size_t i = 0; i < trial.Coordinates(); ++i) {
      displacement.Span()[i] = C(
          .03 * std::sin(static_cast<double>(i + 1)),
          Chart::kRealCoordinates ? 0
                                  : .02 * std::cos(static_cast<double>(i + 1)));
    }
    std::array<C, n * n> displaced{}, weighted{}, effective{};
    trial.RotateInto(
        state.Coefficients(0).AsConst(),
        NDArray<const C, 1>(displacement.Span(), {trial.Coordinates()}),
        NDArray<C, 2>(displaced, {n, n}));
    CopyInto(NDArray<const C, 2>(displaced, {n, n}), state.Coefficients(0));
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t i = 0; i < n; ++i) {
        weighted[p * n + i] = adapted_c[p * n + i] * adapted_o[i];
      }
    }
    MatmulInto(NDArray<const C, 2>(weighted, {n, n}),
               state.Coefficients(0).Adjoint(), state.Density(0));
    build(state, effective);
    EXPECT_LT(prepared.Action().InvarianceError(state.Density(0).AsConst()),
              1e-10);
    if constexpr (paired) {
      EXPECT_LT(
          prepared.TimeReversal().InvarianceError(state.Density(0).AsConst()),
          1e-10);
      EXPECT_LT(SymmetryKramersPairingDefect<G>(prepared.TimeReversal(),
                                                state.Coefficients(0).AsConst(),
                                                adapted.SymmetryLabels(0)),
                1e-10);
    }
    const auto occupation = [&](std::size_t, std::size_t i) {
      return adapted_o[i];
    };
    SCFResponseWorkspace<C> full_response(frame, BasisDigest{}, n, 1,
                                          occupation, SCFIndependentOrbitals{},
                                          budget.GetAllocator());
    SCFResponseWorkspace<C, Chart> reduced_response(
        frame, BasisDigest{}, n, 1, occupation, adapted, budget.GetAllocator());
    const auto prepare = [&](auto& response) {
      response.Rebase(
          frame, BasisDigest{}, n,
          [&](std::size_t) { return state.Coefficients(0).AsConst(); },
          [&](std::size_t) { return state.Density(0).AsConst(); },
          [&](std::size_t) { return state.Fock(0).AsConst(); }, occupation);
    };
    prepare(full_response);
    prepare(reduced_response);
    const auto nr = reduced_response.Coordinates(),
               nf = full_response.Coordinates();
    auto rg = AllocateSolverBuffer<C>(budget.GetAllocator(), nr),
         rh = AllocateSolverBuffer<C>(budget.GetAllocator(), nr),
         rv = AllocateSolverBuffer<C>(budget.GetAllocator(), nr);
    auto fg = AllocateSolverBuffer<C>(budget.GetAllocator(), nf),
         fh = AllocateSolverBuffer<C>(budget.GetAllocator(), nf),
         fv = AllocateSolverBuffer<C>(budget.GetAllocator(), nf);
    const auto& reduced_chart = reduced_response.Chart(0);
    auto links =
        AllocateSolverBuffer<std::size_t>(budget.GetAllocator(), 2 * nr);
    std::fill(fv.Span().begin(), fv.Span().end(), C{});
    const auto pairs = full_response.Chart(0).Pairs();
    for (std::size_t k = 0; k < nr; ++k) {
      ASSERT_EQ(reduced_chart.RotationMembers(k), 2U);
      rv.Span()[k] = C(.1 * std::sin(static_cast<double>(k + 1)),
                       Chart::kRealCoordinates
                           ? 0
                           : .07 * std::cos(static_cast<double>(k + 1)));
      for (std::size_t row = 0; row < 2; ++row) {
        const auto pair = reduced_chart.RotationPair(k, row);
        const auto pos = std::lower_bound(pairs.begin(), pairs.end(), pair);
        ASSERT_NE(pos, pairs.end());
        ASSERT_EQ(*pos, pair);
        links.Span()[2 * k + row] = pos - pairs.begin();
        fv.Span()[pos - pairs.begin()] = rv.Span()[k] / std::sqrt(2.);
      }
    }
    const auto response_jk = [&](const AOFrame& input_frame,
                                 NDArray<const C, 3> delta,
                                 NDArray<C, 3> output) {
      EXPECT_EQ(input_frame, frame);
      const NDArray<const C, 2> dm(delta.Storage(), {n, n},
                                   {delta.strides()[1], delta.strides()[2]},
                                   delta.Origin(), delta.IsConjugated());
      const NDArray<C, 2> fock(output.Storage(), {n, n},
                               {output.strides()[1], output.strides()[2]},
                               output.Origin());
      const std::array input{
          DensityView<C>{frame, dm, DensitySymmetry::kHermitian}};
      jk.Compute(input, outputs);
      FillInto(fock, C{});
      const std::array target{fock};
      DeterminantJKClosure<GeneralSpinor, Representation>::AccumulateInto(
          1., std::span<const JKOutput<C>>(outputs),
          std::span<const NDArray<C, 2>>(target));
    };
    const auto response_allocations = budget.Stats().allocations;
    full_response.GradientInto(NDArray<C, 1>(fg.Span(), {nf}));
    reduced_response.GradientInto(NDArray<C, 1>(rg.Span(), {nr}));
    full_response.ApplyInto(NDArray<const C, 1>(fv.Span(), {nf}),
                            NDArray<C, 1>(fh.Span(), {nf}), response_jk);
    reduced_response.ApplyInto(NDArray<const C, 1>(rv.Span(), {nr}),
                               NDArray<C, 1>(rh.Span(), {nr}), response_jk);
    double g_abs = 0, h_abs = 0, g_squared = 0, h_squared = 0, g_norm = 0,
           h_norm = 0;
    for (std::size_t k = 0; k < nr; ++k) {
      const C expected_g = (fg.Span()[links.Span()[2 * k]] +
                            fg.Span()[links.Span()[2 * k + 1]]) /
                           std::sqrt(2.);
      const C expected_h = (fh.Span()[links.Span()[2 * k]] +
                            fh.Span()[links.Span()[2 * k + 1]]) /
                           std::sqrt(2.);
      g_abs = std::max(g_abs, std::abs(expected_g - rg.Span()[k]));
      h_abs = std::max(h_abs, std::abs(expected_h - rh.Span()[k]));
      g_squared += std::norm(expected_g - rg.Span()[k]);
      h_squared += std::norm(expected_h - rh.Span()[k]);
      g_norm += std::norm(expected_g);
      h_norm += std::norm(expected_h);
    }
    EXPECT_LT(g_abs, 1e-10);
    EXPECT_LT(h_abs, 1e-10);
    EXPECT_LT(std::sqrt(g_squared / g_norm), 1e-10);
    EXPECT_LT(std::sqrt(h_squared / h_norm), 1e-10);
    EXPECT_EQ(budget.Stats().allocations, response_allocations);
    msg::println(
        "native adapted response full={} reduced={} g_abs={:.12e} "
        "g_norm={:.12e} "
        "Hv_abs={:.12e} Hv_norm={:.12e}",
        nf, nr, g_abs, std::sqrt(g_squared / g_norm), h_abs,
        std::sqrt(h_squared / h_norm));
  }
  EXPECT_EQ(prepared.Bytes(), prepared_bytes);
  context.Close();
  runtime.Shutdown();
}

TEST(SCFPointGroup, AdaptedNativeSpinorSCFMatchesDenseAndRHFWithSharedJK) {
  CheckAdaptedNativeSpinorSCF<NoTimeReversalReduction>();
}
TEST(SCFPointGroup, JointNativeSpinorSCFUsesThePhysicalPairedManifold) {
  CheckAdaptedNativeSpinorSCF<RequireTimeReversal>();
}

TEST(SCFPointGroup, JointRkbSCFClosesThePhysicalElectronicBranch) {
  CheckAdaptedNativeSpinorSCF<RequireTimeReversal, RkbSCFOrbitals>();
}

TEST(SCFPointGroup, MolecularOrbitalPreparationOwnsAllEightGroupGauges) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -.7)
                       .Atom("H", 0, 0, .7)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .MaxMemory(96)
                       .Build();
  for (auto group : {PointGroup::kC1, PointGroup::kCi, PointGroup::kC2,
                     PointGroup::kCs, PointGroup::kC2h, PointGroup::kC2v,
                     PointGroup::kD2, PointGroup::kD2h}) {
    SCFVisitPointGroup(group, [&]<PointGroup g>() {
      using G = DoublePointGroupTable<g>;
      const auto check = [&]<class Physical, class Antiunitary>() {
        constexpr bool rkb = std::same_as<Physical, RkbSCFOrbitals>;
        const auto frame =
            MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                        rkb ? AOFrameLayout::kRkb : AOFrameLayout::kNative,
                        rkb ? DiracOptions{}.SmallScale() : 1.);
#ifndef AUTOQC_USE_ZQUATEV
        if constexpr (std::same_as<Antiunitary, RequireTimeReversal> &&
                      G::Dimension(G::kBaseOrder) == 1 &&
                      G::Dual(G::kBaseOrder) == G::kBaseOrder) {
          return;
        }
#endif
        using Prepared = SCFMolecularOrbitals<g, Physical, Antiunitary>;
        const auto resource = AcquireDefaultResources();
        const auto before = resource->Stats().live_bytes;
        const Prepared prepared(mol, frame);
        EXPECT_EQ(prepared.Frame(), frame);
        EXPECT_EQ(prepared.Molecule().View().state_hash, mol.View().state_hash);
        EXPECT_EQ(prepared.Bytes(),
                  sizeof(prepared) + resource->Stats().live_bytes - before);
        EXPECT_GE(prepared.PreparationBytes(), prepared.AdmittedBytes());
        EXPECT_LT(SymmetryBasisCovarianceError(
                      prepared.Action(), prepared.Basis(), prepared.Labels()),
                  1e-11);
        if constexpr (std::same_as<Antiunitary, RequireTimeReversal>) {
          EXPECT_EQ(prepared.TimeReversal().CommutationError(prepared.Action()),
                    0.);
          EXPECT_LT(
              SymmetryKramersPairingDefect<G>(
                  prepared.TimeReversal(), prepared.Basis(), prepared.Labels()),
              1e-11);
        }
        msg::println(
            "molecular preparation group={} rkb={} paired={} n={} "
            "controlled={} admitted={} peak={}",
            static_cast<unsigned>(g), rkb,
            std::same_as<Antiunitary, RequireTimeReversal>, frame.dimension,
            prepared.Bytes(), prepared.AdmittedBytes(),
            prepared.PreparationBytes());
      };
      check.template
      operator()<SCFIndependentOrbitals, NoTimeReversalReduction>();
      check.template operator()<SCFIndependentOrbitals, RequireTimeReversal>();
      check.template operator()<RkbSCFOrbitals, NoTimeReversalReduction>();
      check.template operator()<RkbSCFOrbitals, RequireTimeReversal>();
    });
  }
}

TEST(SCFPointGroup,
     MolecularOrbitalPreparationRetainsSourcesAndRejectsLowBudgets) {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<PointGroup::kC2>;
  using Prepared = SCFMolecularOrbitals<PointGroup::kC2, SCFIndependentOrbitals,
                                        RequireTimeReversal>;
  auto resources = AcquireDefaultResources();
  const auto original = resources->Stats().live_bytes;
  std::optional<Prepared> prepared;
  std::weak_ptr<const MoleOwner> owner;
  {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, -.7)
                         .Atom("H", 0, 0, .7)
                         .Bohr()
                         .Basis("sto-3g", 1)
                         .MaxMemory(96)
                         .Build();
    owner = mol.ResourceOwner();
    std::array<std::size_t, G::kIrrepCount> occupations{};
    occupations[G::kBaseOrder] = occupations[G::Dual(G::kBaseOrder)] = 1;
    prepared.emplace(mol, MakeAOFrame(mol.View(), AoRepresentation::kSpinor),
                     occupations);
    occupations.fill(0);
  }
  ASSERT_FALSE(owner.expired());
  constexpr std::size_t n = 4;
  ASSERT_EQ(prepared->Frame().dimension, n);
  const auto bytes = prepared->Bytes(), peak = prepared->PreparationBytes();
  std::array<C, n * n> s{}, h{}, x{}, c{}, d{}, f{};
  std::array<double, n> energies{}, occupations{};
  for (std::size_t p = 0; p < n; ++p) {
    s[p * n + p] = 1.;
    h[p * n + p] = p < 2 ? -1. : 1.;
  }
  const SCFProblemView<C> problem{prepared->Frame(),
                                  NDArray<const C, 2>(s, {n, n}),
                                  NDArray<const C, 2>(h, {n, n}), 0};
  SCFStateView<C> state{prepared->Frame(), 1, d, f, c, energies, occupations};
  const std::array filling{SCFOccupation{2, 0, 1}};
  const auto& policy = prepared->View();
  const auto allocations = resources->Stats().allocations;
  for (int repeat = 0; repeat < 3; ++repeat) {
    policy.ValidateInitial(problem, filling, state, false,
                           NDArray<C, 2>(d, {n, n}), NDArray<C, 2>(f, {n, n}));
    ASSERT_EQ(policy.Orthogonalize(problem, NDArray<C, 2>(x, {n, n}), 1e-12),
              n);
    policy.UpdateOrbitals(state, filling, n, true, NDArray<C, 2>(d, {n, n}),
                          [&](std::size_t channel) {
                            policy.Diagonalize(problem.hcore, state, channel,
                                               filling[0],
                                               NDArray<const C, 2>(x, {n, n}));
                          });
    EXPECT_EQ(std::count(occupations.begin(), occupations.end(), 1.), 2);
    EXPECT_LT(SymmetryKramersPairingDefect<G>(prepared->TimeReversal(),
                                              state.Coefficients(0).AsConst(),
                                              policy.SymmetryLabels(0)),
              1e-11);
    EXPECT_EQ(prepared->Bytes(), bytes);
  }
  EXPECT_EQ(resources->Stats().allocations, allocations);
  const auto live = resources->Stats().live_bytes;
  EXPECT_THROW((Prepared(prepared->Molecule(), prepared->Frame(), {}, {}, 1e-9,
                         1e-10, peak - 1)),
               ArrayError);
  EXPECT_EQ(resources->Stats().live_bytes, live);
  {
    const Prepared exact(prepared->Molecule(), prepared->Frame(), {}, {}, 1e-9,
                         1e-10, peak);
    EXPECT_EQ(exact.PreparationBytes(), peak);
  }
  EXPECT_EQ(resources->Stats().live_bytes, live);
  const auto rejected_before = resources->Stats().allocations;
  auto bad = prepared->Frame();
  ++bad.dimension;
  EXPECT_THROW((Prepared(prepared->Molecule(), bad)), ArrayError);
  EXPECT_EQ(resources->Stats().allocations, rejected_before);
  prepared.reset();
  EXPECT_TRUE(owner.expired());
  owner.reset();
  EXPECT_EQ(resources->Stats().live_bytes, original);
}

using DoubleGroupNativeTestH =
    Hamiltonian<OneBody<ElectronSpecies, X2C1e<>>,
                SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy>;
using DoubleGroupDiracTestH =
    decltype(MakeDiracElectronicHamiltonian<DiracOptions{}>());
template <PointGroup group, class Antiunitary = NoTimeReversalReduction>
using DoubleGroupTestS =
    SymmetrySpec<DoublePointGroupTable<group>, NoSpinRestriction, Antiunitary>;
template <class H, class W, class S, class Backend>
concept CanBindDoubleGroup =
    requires(H& h, Backend& backend) { Method<H, W, S>::Bind(h, backend); };
static_assert(CanBindDoubleGroup<DoubleGroupNativeTestH, GhfWaveFunction,
                                 DoubleGroupTestS<PointGroup::kC2v>, X2CHF>);
static_assert(CanBindDoubleGroup<
              DoubleGroupNativeTestH, KrWaveFunction,
              DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>, KRHF>);
static_assert(!CanBindDoubleGroup<DoubleGroupNativeTestH, KrWaveFunction,
                                  DoubleGroupTestS<PointGroup::kC2v>, KRHF>);
static_assert(!CanBindDoubleGroup<DoubleGroupNativeTestH, RhfWaveFunction,
                                  DoubleGroupTestS<PointGroup::kC2v>, RHF>);
static_assert(!CanBindDoubleGroup<DoubleGroupNativeTestH, GhfWaveFunction,
                                  DoubleGroupTestS<PointGroup::kC2v>, int>);
static_assert(CanBindDoubleGroup<DoubleGroupDiracTestH, GhfWaveFunction,
                                 DoubleGroupTestS<PointGroup::kC2v>, DHF<>>);
static_assert(CanBindDoubleGroup<
              DoubleGroupDiracTestH, KrWaveFunction,
              DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>, KRHF>);
static_assert(
    !CanBindDoubleGroup<
        DoubleGroupNativeTestH, GhfWaveFunction,
        SymmetrySpec<DoublePointGroupTable<PointGroup::kC2v>, FixedSz>, X2CHF>);

SCFOptions DoubleGroupPublicTestOptions() {
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  return options;
}
Mole DoubleGroupPublicTestHydrogen(int charge = 0) {
  return Mole::Create()
      .Atom("H", 0, 0, -.7)
      .Atom("H", 0, 0, .7)
      .Bohr()
      .Charge(charge)
      .Basis("sto-3g", 1)
      .MaxMemory(96)
      .Build();
}
void CheckDoubleGroupPublicResult(const SCFResult<std::complex<double>>& result,
                                  const SCFResult<std::complex<double>>& dense,
                                  std::string_view method) {
  ASSERT_TRUE(result.Report().converged);
  EXPECT_LT(result.Report().gradient_norm, 1e-7);
  ASSERT_EQ(result.Frame(), dense.Frame());
  EXPECT_EQ(result.Report().rank, dense.Report().rank);
  EXPECT_NEAR(result.Report().energy, dense.Report().energy, 1e-10);
  const auto point = result.PointGroupState();
  ASSERT_TRUE(point.IsDoubleGroup());
  EXPECT_TRUE(result.Report().point_group.active);
  EXPECT_EQ(point.Convention(), result.Report().point_group.convention);
  point.ValidateOrbitals(
      result.Molecule(), [&](std::size_t) { return result.Coefficients(); },
      [&](std::size_t, std::size_t j) { return result.Occupations()[j]; },
      result.Molecule().GetAllocator(),
      result.Molecule().ResourceOwner()->AvailableBytes());
  point.ValidateEnergies(result.Energies().first(point.Rank()));
  double error = 0, squared = 0, norm = 0;
  for (std::size_t p = 0; p < result.Frame().dimension; ++p) {
    for (std::size_t q = 0; q < result.Frame().dimension; ++q) {
      for (const auto pair :
           {std::pair{result.Density().At({p, q}), dense.Density().At({p, q})},
            std::pair{result.Fock().At({p, q}), dense.Fock().At({p, q})}}) {
        error = std::max(error, std::abs(pair.first - pair.second));
        squared += std::norm(pair.first - pair.second);
        norm += std::norm(pair.second);
      }
    }
  }
  EXPECT_LT(error, 2e-7);
  EXPECT_LT(std::sqrt(squared / std::max(1., norm)), 1e-9);
  msg::println(
      "public group={} rkb={} tr={} method={} energy={:.14f} dE={:.12e} "
      "DF_abs={:.12e} DF_norm={:.12e} SOSCF={} Newton={}",
      static_cast<unsigned>(point.Group()),
      result.Frame().layout == AOFrameLayout::kRkb,
      point.RequiresTimeReversal(), method, result.Report().energy,
      std::abs(result.Report().energy - dense.Report().energy), error,
      std::sqrt(squared / std::max(1., norm)), result.Report().soscf_steps,
      result.Report().newton_steps);
}

TEST(SCFPointGroup, DoubleGroupPublicNativeMethodsPreserveAllEightGroups) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const DoubleGroupNativeTestH h;
  X2CHF general(mol);
  KRHF paired(mol);
  general.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  paired.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto dense =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction>::Bind(h, general)
          .Run();
  for (auto group : {PointGroup::kC1, PointGroup::kCi, PointGroup::kC2,
                     PointGroup::kCs, PointGroup::kC2h, PointGroup::kC2v,
                     PointGroup::kD2, PointGroup::kD2h}) {
    SCFVisitPointGroup(group, [&]<PointGroup g>() {
      const auto unitary = Method<const DoubleGroupNativeTestH, GhfWaveFunction,
                                  DoubleGroupTestS<g>>::Bind(h, general);
      const auto result = unitary.Run();
      CheckDoubleGroupPublicResult(result, dense, "native-general");
      EXPECT_EQ(result.Identity(), unitary.Identity());
      EXPECT_EQ(general.LatestResult().Coefficients().StorageBegin(),
                result.Coefficients().StorageBegin());
#ifndef AUTOQC_USE_ZQUATEV
      using G = DoublePointGroupTable<g>;
      if constexpr (G::Dimension(G::kBaseOrder) == 1 &&
                    G::Dual(G::kBaseOrder) == G::kBaseOrder) {
        return;
      }
#endif
      const auto joint =
          Method<const DoubleGroupNativeTestH, KrWaveFunction,
                 DoubleGroupTestS<g, RequireTimeReversal>>::Bind(h, paired);
      const auto restricted = joint.Run();
      CheckDoubleGroupPublicResult(restricted, dense, "native-KR");
      EXPECT_EQ(restricted.Identity(), joint.Identity());
      EXPECT_TRUE(restricted.PointGroupState().RequiresTimeReversal());
    });
  }
}

TEST(SCFPointGroup, DoubleGroupPublicRkbMethodsUseTheSamePreparedPolicy) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const DoubleGroupDiracTestH h;
  DHF<> general(mol);
  KRHF paired(mol);
  general.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  paired.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto dense =
      Method<const DoubleGroupDiracTestH, GhfWaveFunction>::Bind(h, general)
          .Run();
  const auto check = [&]<PointGroup g>() {
    const auto unitary = Method<const DoubleGroupDiracTestH, GhfWaveFunction,
                                DoubleGroupTestS<g>>::Bind(h, general);
    CheckDoubleGroupPublicResult(unitary.Run(), dense, "RKB-general");
    const auto joint =
        Method<const DoubleGroupDiracTestH, GhfWaveFunction,
               DoubleGroupTestS<g, RequireTimeReversal>>::Bind(h, general);
    CheckDoubleGroupPublicResult(joint.Run(), dense, "RKB-general-TR");
    const auto restricted =
        Method<const DoubleGroupDiracTestH, KrWaveFunction,
               DoubleGroupTestS<g, RequireTimeReversal>>::Bind(h, paired);
    CheckDoubleGroupPublicResult(restricted.Run(), dense, "RKB-KR");
    if constexpr (g == PointGroup::kC2v) {
      general.WithCoulombStaging(2);
      const auto staged = joint.Run();
      CheckDoubleGroupPublicResult(staged, dense, "RKB-staged");
      EXPECT_EQ(staged.Report().dirac_preliminary_stages, 2U);
      EXPECT_GT(staged.Report().dirac_preliminary_fock_calls, 0U);
      general.WithCoulombStaging(0);
      std::size_t calls = 0;
      const auto provider = [&](const Mole& owned, GtoRequest request,
                                JKAlgorithm algorithm, const auto& model,
                                ExecutionContext& context, std::size_t rhs,
                                auto&& consume) {
        ++calls;
        EXPECT_EQ(model.SymmetryDefinition()[0],
                  SCFPointGroupStorage::kDoubleMagic);
        return model.WithJK(owned, request, algorithm, context, rhs, consume);
      };
      CheckDoubleGroupPublicResult(joint.RunWithJK(provider), dense,
                                   "RKB-custom-JK");
      EXPECT_EQ(calls, 1U);
    }
  };
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<PointGroup::kC1>();
#endif
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kC2v>();
}

TEST(SCFPointGroup, DoubleGroupPublicDiracTermsKeepGauntAndBreitCovariance) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const auto check = [&]<DiracInteraction interaction>() {
    constexpr auto physical = DiracOptions{.interaction = interaction};
    const auto h = MakeDiracElectronicHamiltonian<physical>();
    using H = std::remove_cv_t<decltype(h)>;
    DHF<physical> backend(mol);
    backend.WithOptions(DoubleGroupPublicTestOptions())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto dense = Method<const H, GhfWaveFunction>::Bind(h, backend).Run();
    const auto bound = Method<
        const H, GhfWaveFunction,
        DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                       backend);
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      backend.WithJK(algorithm);
      CheckDoubleGroupPublicResult(
          bound.Run(), dense,
          interaction == DiracInteraction::kGaunt ? "RKB-Gaunt" : "RKB-Breit");
    }
  };
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
}

TEST(SCFPointGroup, DoubleGroupPublicWaterKeepsSOSCFAndNativeNewton) {
  const auto mol = PointGroupWater();
  const auto check = [&]<class H, class Backend>() {
    const H h;
    Backend backend(mol);
    auto options = DoubleGroupPublicTestOptions();
    backend.WithOptions(options).WithInitialGuess(InitialGuessKind::kCore);
    using W = typename Backend::WaveFunctionType;
    using S = DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>;
    const auto dense = [&] {
#ifndef AUTOQC_USE_ZQUATEV
      if constexpr (std::same_as<H, DoubleGroupNativeTestH>) {
        X2CHF full(mol);
        full.WithOptions(options).WithInitialGuess(InitialGuessKind::kCore);
        return Method<const H, GhfWaveFunction>::Bind(h, full).Run();
      } else
#endif
      {
        return Method<const H, W>::Bind(h, backend).Run();
      }
    }();
    const auto bound = Method<const H, W, S>::Bind(h, backend);
    const auto reference = bound.Run();
    CheckDoubleGroupPublicResult(reference, dense, "water-DIIS");
    options.soscf.emplace();
    options.soscf->start_gradient = 100.;
    backend.WithOptions(options);
    const auto second = bound.Run();
    CheckDoubleGroupPublicResult(second, dense, "water-SOSCF");
    EXPECT_GT(second.Report().soscf_steps, 0U);
    if constexpr (std::same_as<H, DoubleGroupNativeTestH>) {
      options.soscf.reset();
      backend.WithOptions(options);
      const auto ciah = bound.RunWithOptimizer(SCFCIAH{});
      CheckDoubleGroupPublicResult(ciah, dense, "water-CIAH");
      EXPECT_GT(ciah.Report().newton_steps, 0U);
      const auto trah = bound.RunWithOptimizer(SCFTRAH{});
      CheckDoubleGroupPublicResult(trah, dense, "water-TRAH");
      EXPECT_GT(trah.Report().newton_steps, 0U);
    }
    DoubleGroupSCFRequest request;
    request.occupations.emplace();
    const auto point = reference.PointGroupState();
    for (std::size_t j = 0; j < point.Rank(); ++j) {
      if (reference.Occupations()[j] > 0) {
        ++(*request.occupations)[point.Label(j).irrep];
      }
    }
    const auto configured = bound.WithSymmetry(request);
    EXPECT_NE(configured.Identity(), bound.Identity());
    CheckDoubleGroupPublicResult(configured.Run(), dense,
                                 "water-explicit-populations");
  };
  check.template operator()<DoubleGroupNativeTestH, KRHF>();
  check.template operator()<DoubleGroupDiracTestH, DHF<>>();
}

TEST(SCFPointGroup,
     DoubleGroupPublicBindingRejectsBrokenScientificConstraints) {
  const auto mol = DoubleGroupPublicTestHydrogen(1);
  const DoubleGroupNativeTestH h;
  X2CHF general(mol);
  general.WithInitialGuess(InitialGuessKind::kCore);
  const auto allowed =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2>>::Bind(h, general);
  EXPECT_TRUE(allowed.Run().Report().converged);
  const auto paired = Method<
      const DoubleGroupNativeTestH, GhfWaveFunction,
      DoubleGroupTestS<PointGroup::kC2, RequireTimeReversal>>::Bind(h, general);
  EXPECT_THROW(paired.Run(), ArrayError);
  const auto nonabelian =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2v>>::Bind(h, general);
  EXPECT_THROW(nonabelian.Run(), ArrayError);
  DoubleGroupSCFRequest bad;
  bad.occupations.emplace();
  (*bad.occupations)[0] = 1;
  EXPECT_THROW(allowed.WithSymmetry(bad), ArrayError);
  const auto water = PointGroupWater();
  X2CHF asymmetric(water);
  asymmetric.WithInitialGuess(InitialGuessKind::kCore);
  const auto inversion =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kCi>>::Bind(h, asymmetric);
  EXPECT_THROW(inversion.Run(), ArrayError);
  const auto model = allowed.HamiltonianModel();
  bool consumed = false;
  EXPECT_THROW(
      model.WithOrbitals(mol, general,
                         ArraySizeAdd(mol.ResourceOwner()->AvailableBytes(), 1),
                         [&](const auto&, std::size_t) { consumed = true; }),
      ArrayError);
  EXPECT_FALSE(consumed);
}

// Deliberately violates the inherited provider promise; numerical preparation
// must detect the actual matrix rather than trust its registered term type.
struct DoubleGroupBrokenCore : X2C1e<> {
  BasisDigest Identity(const BasisDigest& base) const {
    BasisHash hash;
    hash.Text("test-broken-spinor-core");
    for (auto byte : X2C1e<>::Identity(base)) {
      hash.Byte(byte);
    }
    return hash.Finish();
  }
  void Into(MoleView molecule, GtoRequest request,
            NDArray<std::complex<double>, 2> overlap,
            NDArray<std::complex<double>, 2> hcore,
            NDArray<std::complex<double>, 2> scratch, Allocator allocator,
            ExecutionContext& context, std::size_t limit) const {
    X2C1e<>::Into(molecule, request, overlap, hcore, scratch, allocator,
                  context, limit);
    ArrayRequire(hcore.shape()[0] == 4, ArrayErrorCode::kShape);
    std::array<std::size_t, 4> order{};
    SpinorKramersOrderInto(molecule, order);
    hcore.At({order[0], order[0]}) += .03;
    hcore.At({order[1], order[1]}) -= .03;
  }
};
template <>
struct TermTraits<OneBody<ElectronSpecies, DoubleGroupBrokenCore>>
    : TermTraits<OneBody<ElectronSpecies, X2C1e<>>> {};
using DoubleGroupBrokenTestH =
    Hamiltonian<OneBody<ElectronSpecies, DoubleGroupBrokenCore>,
                SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy>;
static_assert(!CanBindDoubleGroup<DoubleGroupNativeTestH,
                                  ProductReference<RhfWaveFunction>,
                                  DoubleGroupTestS<PointGroup::kC2v>, X2CHF>);
static_assert(
    !CanBindDoubleGroup<
        Hamiltonian<OneBody<ElectronSpecies, DiracModel<>>,
                    SameSpeciesCoulomb<ElectronSpecies>, BreitInteraction>,
        GhfWaveFunction, DoubleGroupTestS<PointGroup::kC2v>, DHF<>>);

TEST(SCFPointGroup, DoubleGroupPublicPreparationChecksTheActualCoreOperator) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const DoubleGroupBrokenTestH h;
  X2CHF general(mol);
  general.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto dense =
      Method<const DoubleGroupBrokenTestH, GhfWaveFunction>::Bind(h, general)
          .Run();
  const auto valid =
      Method<const DoubleGroupBrokenTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2>>::Bind(h, general);
  CheckDoubleGroupPublicResult(valid.Run(), dense, "time-odd-C2");
  const auto time_even = Method<
      const DoubleGroupBrokenTestH, GhfWaveFunction,
      DoubleGroupTestS<PointGroup::kC2, RequireTimeReversal>>::Bind(h, general);
  EXPECT_THROW(time_even.Run(), ArrayError);
  const auto nonabelian =
      Method<const DoubleGroupBrokenTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2v>>::Bind(h, general);
  EXPECT_THROW(nonabelian.Run(), ArrayError);
}

template <class Bound>
concept DoubleGroupHasSMH =
    requires(const Bound& bound) { bound.RunWithSMH(SMHMicroOptions{}); };
using DoubleGroupBoundTest =
    decltype(Method<const DoubleGroupNativeTestH, KrWaveFunction,
                    DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::
                 Bind(std::declval<const DoubleGroupNativeTestH&>(),
                      std::declval<KRHF&>()));
static_assert(DoubleGroupHasSMH<DoubleGroupBoundTest>);

TEST(SCFPointGroup, DoubleGroupPublicResponseRestoresTheSavedChartAndGauge) {
  const auto mol = PointGroupWater();
  const auto check = [&]<class H, class Backend>() {
    const H h;
    Backend backend(mol);
    backend.WithOptions(DoubleGroupPublicTestOptions())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto bound = Method<
        const H, typename Backend::WaveFunctionType,
        DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                       backend);
    const auto reference = bound.Run();
    std::size_t coordinates = 0;
    bound.WithPhysicalResponse(
        reference,
        [&](auto& physical, auto&& response, auto) {
          using C = std::complex<double>;
          coordinates = physical.Coordinates();
          ArrayRequire(coordinates > 0 && coordinates <= 128);
          std::array<C, 128> x{}, g{}, hx{};
          auto source = std::span(x).first(coordinates);
          for (std::size_t k = 0; k < coordinates; ++k) {
            source[k] = .01 * std::sin(static_cast<double>(k + 1));
          }
          const auto owner = AcquireDefaultResources();
          const auto allocations = owner->Stats().allocations;
          physical.GradientInto(
              NDArray<C, 1>(std::span(g).first(coordinates), {coordinates}));
          physical.ApplyInto(
              NDArray<const C, 1>(source, {coordinates}),
              NDArray<C, 1>(std::span(hx).first(coordinates), {coordinates}),
              response);
          EXPECT_EQ(owner->Stats().allocations, allocations);
          for (std::size_t k = 0; k < coordinates; ++k) {
            EXPECT_LT(std::abs(g[k]), 1e-7);
            EXPECT_TRUE(SolverFinite(hx[k]));
          }
          return 0;
        },
        SCFStabilityOptions{});
    EXPECT_GT(coordinates, 0U);
    auto release = SCFStabilityOptions{};
    release.spatial_symmetry = SCFSpatialSymmetryDomain::kRelease;
    bool consumed = false;
    EXPECT_THROW(bound.WithPhysicalResponse(
                     reference,
                     [&](auto&, auto&&, auto) {
                       consumed = true;
                       return 0;
                     },
                     release),
                 ArrayError);
    EXPECT_FALSE(consumed);
  };
  check.template operator()<DoubleGroupNativeTestH, KRHF>();
  check.template operator()<DoubleGroupDiracTestH, DHF<>>();
}

TEST(SCFPointGroup,
     DoubleGroupPublicElectronicBranchFeedsMMFWithoutColumnAssumptions) {
  using C = std::complex<double>;
  const auto mol = DoubleGroupPublicTestHydrogen();
  const DoubleGroupDiracTestH h;
  DHF<> backend(mol);
  backend.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto dense =
      Method<const DoubleGroupDiracTestH, GhfWaveFunction>::Bind(h, backend)
          .Run();
  const auto reference =
      Method<
          const DoubleGroupDiracTestH, GhfWaveFunction,
          DoubleGroupTestS<PointGroup::kC2, RequireTimeReversal>>::Bind(h,
                                                                        backend)
          .Run();
  ASSERT_FALSE(std::ranges::is_sorted(reference.Energies()));
  EXPECT_THROW(ElectronicOrbitals(reference), ArrayError);
  std::array<C, 32> packed{};
  std::array<double, 4> energies{}, occupations{};
  std::array<std::size_t, 4> columns{};
  const NDArray<C, 2> output(packed, {8, 4});
  const auto electronic =
      ElectronicOrbitalsInto(reference, output, energies, occupations, columns);
  std::size_t positive = 0;
  const auto boundary =
      -DiracOptions{}.light_speed * DiracOptions{}.light_speed;
  for (std::size_t j = 0; j < 8; ++j) {
    if (reference.Energies()[j] > boundary) {
      EXPECT_EQ(columns[positive++], j);
    }
  }
  EXPECT_EQ(positive, 4U);
  EXPECT_EQ(electronic.NoPairSpace().identity.hamiltonian,
            reference.Identity());
  for (std::size_t p = 0; p < 8; ++p) {
    for (std::size_t q = 0; q < 8; ++q) {
      C value{};
      for (std::size_t j = 0; j < 4; ++j) {
        value += electronic.coefficients.At({p, j}) * occupations[j] *
                 std::conj(electronic.coefficients.At({q, j}));
      }
      EXPECT_LT(std::abs(value - reference.Density().At({p, q})), 1e-11);
    }
  }
  const auto saved = packed;
  const auto saved_e = energies, saved_o = occupations;
  EXPECT_THROW(ElectronicOrbitalsInto(reference, NDArray<C, 2>(packed, {8, 3}),
                                      energies, occupations, columns),
               ArrayError);
  EXPECT_EQ(packed, saved);
  EXPECT_EQ(energies, saved_e);
  EXPECT_EQ(occupations, saved_o);
  const NDArray<C, 2> alias(
      std::span(const_cast<C*>(reference.Coefficients().data()), 32), {8, 4});
  EXPECT_THROW(
      ElectronicOrbitalsInto(reference, alias, energies, occupations, columns),
      ArrayError);
  EXPECT_EQ(energies, saved_e);
  const auto regular =
      ElectronicOrbitalsInto(dense, output, energies, occupations, columns);
  EXPECT_EQ(regular.identity, ElectronicOrbitals(dense).identity);
  std::array<std::size_t, 2> small{9, 9};
  RkbSCFOrbitals::ElectronicColumnsInto(std::array{-10., 1., -5., 0.}, 2.,
                                        small);
  EXPECT_EQ(small, (std::array<std::size_t, 2>{1, 3}));
  const auto selected = small;
  EXPECT_THROW(RkbSCFOrbitals::ElectronicColumnsInto(
                   std::array{-10., -5., -4., 1.}, 2., small),
               ArrayError);
  EXPECT_EQ(small, selected);
  const X2CMMF reference_model(dense), canonical_model(reference);
  EXPECT_NEAR(canonical_model.EnergyOffset(), reference_model.EnergyOffset(),
              1e-10);
  for (std::size_t p = 0; p < 4; ++p) {
    for (std::size_t q = 0; q < 4; ++q) {
      EXPECT_LT(std::abs(canonical_model.Density().At({p, q}) -
                         reference_model.Density().At({p, q})),
                1e-10);
    }
  }
  X2CHF two_component(mol);
  two_component.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto recovered = two_component.Run(canonical_model);
  ASSERT_TRUE(recovered.Report().converged);
  EXPECT_NEAR(recovered.Report().energy, reference.Report().energy, 1e-10);
}

#ifdef AUTOQC_USE_HDF5
TEST(SCFPointGroup,
     DoubleGroupPublicCheckpointRestartsTheBoundScientificModel) {
  const auto check = [&]<class H, class Backend>() {
    const auto mol = DoubleGroupPublicTestHydrogen();
    const H h;
    Backend backend(mol);
    backend.WithOptions(DoubleGroupPublicTestOptions())
        .WithInitialGuess(InitialGuessKind::kCore);
    using W = typename Backend::WaveFunctionType;
    const auto bound = Method<
        const H, W,
        DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                       backend);
    const auto result = bound.Run();
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, mol.GetAllocator(), AUTOQC_TEST_TMP_DIR,
                             "double-binding", "scf");
      const auto path =
          SaveSCFCheckpoint(session, result, "public.chk", 1, 128);
      const auto restart = LoadSCFCheckpoint(bound, path.View(), 128, true);
      const auto resumed = bound.WithRestart(restart).Run();
      CheckDoubleGroupPublicResult(resumed, result, "bound-restart");
      const auto read =
          LoadSCFOrbitals<std::complex<double>>(path.View(), 96, 128);
      EXPECT_TRUE(read.PointGroupState().IsDoubleGroup());
      EXPECT_TRUE(std::ranges::equal(read.PointGroupState().Words(),
                                     result.PointGroupState().Words()));
      auto changed = DoubleGroupSCFRequest{};
      changed.matrix_tolerance = 1e-9;
      EXPECT_THROW(bound.WithSymmetry(changed).WithRestart(restart),
                   ArrayError);
      session.Remove(session.Register("public.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
  };
  check.template operator()<DoubleGroupNativeTestH, KRHF>();
  check.template operator()<DoubleGroupDiracTestH, DHF<>>();
  const auto detached = [] {
    const auto source = DoubleGroupPublicTestHydrogen();
    const DoubleGroupNativeTestH physical;
    KRHF method(source);
    method.WithOptions(DoubleGroupPublicTestOptions())
        .WithInitialGuess(InitialGuessKind::kCore);
    return Method<const DoubleGroupNativeTestH, KrWaveFunction,
                  DoubleGroupTestS<PointGroup::kC2v,
                                   RequireTimeReversal>>::Bind(physical, method)
        .Run();
  }();
  EXPECT_TRUE(detached.Report().converged);
  detached.PointGroupState().ValidateOrbitals(
      detached.Molecule(), [&](std::size_t) { return detached.Coefficients(); },
      [&](std::size_t, std::size_t j) { return detached.Occupations()[j]; },
      detached.Molecule().GetAllocator());
}
#endif

template <PointGroup group, class Physical, class Antiunitary>
SCFResult<std::complex<double>> MakeDoubleGroupOneBodySnapshot(
    int charge = 0, std::span<const std::complex<double>> initial = {}) {
  using C = std::complex<double>;
  constexpr bool rkb = std::same_as<Physical, RkbSCFOrbitals>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -.7)
                       .Atom("H", 0, 0, .7)
                       .Bohr()
                       .Charge(charge)
                       .Basis("sto-3g", 1)
                       .MaxMemory(96)
                       .Build();
  const auto frame =
      MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                  rkb ? AOFrameLayout::kRkb : AOFrameLayout::kNative,
                  rkb ? DiracOptions{}.SmallScale() : 1.);
  const auto definition = SCFDoubleGroupPackDefinition<group, Antiunitary>();
  BasisHash hash;
  hash.Text("independent-one-body-test-state");
  hash.Word(static_cast<unsigned>(group));
  hash.Word(rkb);
  hash.Word(std::same_as<Antiunitary, RequireTimeReversal>);
  return SCFResult<C>(
      mol, 1, frame, hash.Finish(),
      [&](const Mole& owned, NDArray<C, 2> overlap, NDArray<C, 2> core,
          SCFStateView<C> state, std::span<std::uint64_t> words) {
        Runtime runtime;
        ExecutionContext context(runtime);
        GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpinor);
        request.memory_mode = GtoMemoryMode::kAllowExternal;
        if constexpr (rkb) {
          RkbOneBodyInto(owned.View(), request, DiracOptions{}, overlap, core,
                         owned.GetAllocator(), context);
        } else {
          auto values = AllocateSolverBuffer<C>(
              owned.GetAllocator(), frame.dimension * frame.dimension);
          const NDArray<C, 2> temporary(values.Span(),
                                        {frame.dimension, frame.dimension});
          for (auto op : {GtoOperator::kOverlap, GtoOperator::kKinetic,
                          GtoOperator::kNuclear}) {
            request.op = op;
            const GtoPlan plan(request, owned.View(), GtoSymmetry::kS1,
                               owned.GetAllocator());
            plan.Into(
                owned.View(),
                (op == GtoOperator::kOverlap ? overlap : temporary).AsDynamic(),
                owned.GetAllocator(), context);
            if (op == GtoOperator::kKinetic) {
              CopyInto(temporary.AsConst(), core);
            }
            if (op == GtoOperator::kNuclear) {
              CopyInto(temporary.AsConst(), core, C{1}, C{1});
            }
          }
        }
        const SCFMolecularOrbitals<group, Physical, Antiunitary> preparation(
            owned, frame);
        const SCFProblemView<C> problem{frame, overlap.AsConst(),
                                        core.AsConst(),
                                        NuclearRepulsion(owned.View())};
        const std::array filling{SCFOccupation{
            static_cast<std::size_t>(owned.View().electrons), 0, 1}};
        SCFOptions options;
        options.energy_tolerance = 1e-12;
        options.gradient_tolerance = options.density_tolerance = 1e-9;
        SCFWorkspace<C> work(frame.dimension, 1, owned.GetAllocator(), options);
        if (!initial.empty()) {
          CopyInto(
              NDArray<const C, 2>(initial, {frame.dimension, frame.dimension}),
              state.Density(0));
        }
        const auto build = [&](SCFStateView<C> current,
                               std::span<C> effective) {
          CopyInto(core.AsConst(), current.Fock(0));
          std::ranges::copy(current.fock, effective.begin());
        };
        auto report = work.Run(problem, filling, state, build, !initial.empty(),
                               preparation.View(), nullptr);
        preparation.View().AnnotateReport(report, state, words);
        context.Close();
        runtime.Shutdown();
        return report;
      },
      definition);
}

TEST(SCFPointGroup,
     DoubleGroupSnapshotsOwnCanonicalRowsPartnersAndActiveSpaces) {
  const auto check = [&]<PointGroup group, class Physical,
                         class Antiunitary>() {
    using G = DoublePointGroupTable<group>;
#ifndef AUTOQC_USE_ZQUATEV
    if constexpr (std::same_as<Antiunitary, RequireTimeReversal> &&
                  G::Dimension(G::kBaseOrder) == 1 &&
                  G::Dual(G::kBaseOrder) == G::kBaseOrder) {
      return;
    }
#endif
    const auto result =
        MakeDoubleGroupOneBodySnapshot<group, Physical, Antiunitary>();
    ASSERT_TRUE(result.Report().converged);
    const auto point = result.PointGroupState();
    EXPECT_TRUE(point.IsDoubleGroup());
    EXPECT_EQ(point.Group(), group);
    EXPECT_EQ(point.RequiresTimeReversal(),
              (std::same_as<Antiunitary, RequireTimeReversal>));
    EXPECT_EQ(point.Convention(), G::kConvention);
    EXPECT_EQ(point.Words().size(), 32 + result.Frame().dimension);
    EXPECT_THROW(point.Irreps(0), ArrayError);
    EXPECT_THROW(point.Request(), ArrayError);
    point.ValidateEnergies(result.Energies());
    point.ValidateOrbitals(
        result.Molecule(), [&](std::size_t) { return result.Coefficients(); },
        [&](std::size_t, std::size_t j) { return result.Occupations()[j]; },
        result.Molecule().GetAllocator());
    std::array<std::size_t, 8> theta_maps{};
    std::array<std::uint8_t, 8> theta_phases{};
    ASSERT_LE(result.Frame().dimension, 8U);
    const auto theta = MolecularTimeReversalActionInto(
        result.Molecule(), result.Frame(),
        std::span(theta_maps).first(result.Frame().dimension),
        std::span(theta_phases).first(result.Frame().dimension));
    double partner_error = 0, partner_squared = 0, partner_norm = 0;
    std::size_t active = 0;
    for (std::size_t j = 0; j < point.Rank(); ++j) {
      const auto label = point.Label(j);
      EXPECT_EQ(label.convention, G::kConvention);
      EXPECT_EQ(G::CentralSign(label.irrep), -1);
      active += point.Active(j);
      if constexpr (std::same_as<Antiunitary, RequireTimeReversal>) {
        const auto [partner, sign] = point.KramersPartner(j);
        EXPECT_NE(partner, j);
        EXPECT_EQ(point.KramersPartner(partner).first, j);
        EXPECT_EQ(sign * point.KramersPartner(partner).second, -1);
        for (std::size_t p = 0; p < result.Frame().dimension; ++p) {
          const auto actual =
              MonomialQuarterTurn(theta.action.Phases()[p],
                                  std::conj(result.Coefficients().At({p, j})));
          const auto expected =
              double(sign) * result.Coefficients().At(
                                 {theta.action.Destinations()[p], partner});
          const auto error = std::abs(actual - expected);
          partner_error = std::max(partner_error, error);
          partner_squared += error * error;
          partner_norm += std::norm(expected);
        }
        EXPECT_EQ(result.Occupations()[j], result.Occupations()[partner]);
        const auto dual = point.Label(partner);
        EXPECT_EQ(dual.irrep, G::Dual(label.irrep));
        if (G::Dimension(label.irrep) == 2) {
          EXPECT_EQ(dual.copy, label.copy);
          EXPECT_NE(dual.row, label.row);
        } else if (dual.irrep == label.irrep) {
          EXPECT_EQ(dual.copy, (label.copy ^ 1U));
        } else {
          EXPECT_EQ(dual.copy, label.copy);
        }
      } else {
        EXPECT_THROW(point.KramersPartner(j), ArrayError);
      }
    }
    EXPECT_EQ(active, (std::same_as<Physical, RkbSCFOrbitals> ? point.Rank() / 2
                                                              : point.Rank()));
    EXPECT_LT(partner_error, 1e-10);
    EXPECT_LT(std::sqrt(partner_squared / std::max(1., partner_norm)), 1e-10);
    msg::println(
        "archived group={} rkb={} tr={} n={} words={} partner_abs={:.12e} "
        "partner_norm={:.12e}",
        static_cast<unsigned>(group), std::same_as<Physical, RkbSCFOrbitals>,
        point.RequiresTimeReversal(), result.Frame().dimension,
        point.Words().size(), partner_error,
        std::sqrt(partner_squared / std::max(1., partner_norm)));
    auto copy = result;
    const auto retained = std::move(copy);
    EXPECT_EQ(retained.PointGroupState().Words().data(), point.Words().data());
    EXPECT_THROW(
        point.ValidateOrbitals(
            result.Molecule(),
            [&](std::size_t) { return result.Coefficients(); },
            [&](std::size_t, std::size_t j) { return result.Occupations()[j]; },
            result.Molecule().GetAllocator(), 0),
        ArrayError);
  };
  for (auto group : {PointGroup::kC1, PointGroup::kCi, PointGroup::kC2,
                     PointGroup::kCs, PointGroup::kC2h, PointGroup::kC2v,
                     PointGroup::kD2, PointGroup::kD2h}) {
    SCFVisitPointGroup(group, [&]<PointGroup g>() {
      check.template
      operator()<g, SCFIndependentOrbitals, NoTimeReversalReduction>();
      check.template
      operator()<g, SCFIndependentOrbitals, RequireTimeReversal>();
      check.template operator()<g, RkbSCFOrbitals, NoTimeReversalReduction>();
      check.template operator()<g, RkbSCFOrbitals, RequireTimeReversal>();
    });
  }
}

TEST(SCFPointGroup,
     DoubleGroupStateRejectsBrokenMetadataAndSupportsPairPadding) {
  const auto result =
      MakeDoubleGroupOneBodySnapshot<PointGroup::kC2, SCFIndependentOrbitals,
                                     RequireTimeReversal>();
  const auto original = result.PointGroupState().Words();
  auto words = AllocateSolverBuffer<std::uint64_t>(
      result.Molecule().GetAllocator(), original.size());
  std::ranges::copy(original, words.Span().begin());
  const auto validate = [&] {
    const SCFPointGroupStateView view(
        words.Span(), result.Frame(), result.Identity(),
        result.Molecule().View().state_hash, 1, result.Report().rank);
    view.ValidateOrbitals(
        result.Molecule(), [&](std::size_t) { return result.Coefficients(); },
        [&](std::size_t, std::size_t j) { return result.Occupations()[j]; },
        result.Molecule().GetAllocator());
  };
  for (auto offset :
       {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{8},
        std::size_t{19}, std::size_t{25}, std::size_t{26}, std::size_t{27},
        std::size_t{28}, std::size_t{32}}) {
    words.Span()[offset] ^= 1U;
    EXPECT_THROW(validate(), ArrayError);
    words.Span()[offset] = original[offset];
  }
  for (auto mask : {std::uint64_t{1} << 16, std::uint64_t{1} << 32,
                    std::uint64_t{1} << 63}) {
    words.Span()[32] ^= mask;
    EXPECT_THROW(validate(), ArrayError);
    words.Span()[32] = original[32];
  }
  words.Span()[3] ^= 1U;
  EXPECT_THROW(validate(), ArrayError);
  std::ranges::copy(original, words.Span().begin());
  auto label = result.PointGroupState().Label(0);
  label.copy = std::size_t{0x80000000ULL};
  EXPECT_THROW(SCFEncodeDoubleGroupLabel(label, true), ArrayError);
  words.Span()[27] = 2;
  words.Span()[32] = SCFEncodeDoubleGroupLabel({original[2], 0, 2, 0}, true);
  words.Span()[33] = SCFEncodeDoubleGroupLabel({original[2], 0, 3, 0}, true);
  words.Span()[34] = words.Span()[35] = SCFPointGroupStorage::kInvalidIrrep;
  const SCFPointGroupStateView padded(
      words.Span(), result.Frame(), result.Identity(),
      result.Molecule().View().state_hash, 1, 2);
  EXPECT_EQ(padded.KramersPartner(0).first, 1U);
  EXPECT_EQ(padded.KramersPartner(1).first, 0U);
  EXPECT_THROW(padded.Label(2), ArrayError);
  std::array<double, 2> nonfinite{0, std::numeric_limits<double>::infinity()};
  EXPECT_THROW(padded.ValidateEnergies(nonfinite), ArrayError);
}

#ifdef AUTOQC_USE_HDF5
TEST(SCFPointGroup, DoubleGroupCheckpointKeepsTheActualGaugeAndRestarts) {
  const auto check = [&]<PointGroup group, class Physical, class Antiunitary>(
                         int charge) {
    using C = std::complex<double>;
    const auto source =
        MakeDoubleGroupOneBodySnapshot<group, Physical, Antiunitary>(charge);
    const auto definition = SCFDoubleGroupPackDefinition<group, Antiunitary>();
    const auto point = source.PointGroupState();
    EXPECT_EQ(
        SCFCheckpointSchema(source.Frame(), false, true, point.IsDoubleGroup()),
        6U);
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, source.Molecule().GetAllocator(),
                             AUTOQC_TEST_TMP_DIR, "double-state", "scf");
      const auto path = SaveSCFCheckpoint(session, source, "dg.chk", 1, 128);
      {
        const SCFRestart<C> restart(source.Molecule(), source.Frame(),
                                    source.Identity(), 1, path.View(), 128,
                                    false, true, definition);
        EXPECT_TRUE(std::ranges::equal(restart.PointGroupState().Words(),
                                       point.Words()));
        const auto resumed =
            MakeDoubleGroupOneBodySnapshot<group, Physical, Antiunitary>(
                charge, restart.Densities()[0].matrix.Storage());
        EXPECT_TRUE(resumed.Report().converged);
        EXPECT_NEAR(resumed.Report().energy, source.Report().energy, 1e-10);
        const auto discovered = LoadSCFOrbitals<C>(path.View(), 96, 128);
        EXPECT_TRUE(std::ranges::equal(discovered.PointGroupState().Words(),
                                       point.Words()));
        EXPECT_TRUE(std::ranges::equal(discovered.Coefficients().Storage(),
                                       source.Coefficients().Storage()));
      }
      const auto modify = [&](std::size_t offset, std::uint64_t value) {
        HdfFile file(context, source.Molecule().GetAllocator(), path.View(),
                     HdfFileMode::kReadWrite, 0, {}, nullptr, {},
                     HdfFileState::kComplete);
        auto data = file.Open<std::uint64_t, 1>("scf_point_group");
        IOPlan<std::uint64_t, 1> io(source.Molecule().GetAllocator(), 128);
        data.WriteBlock(
            {offset}, NDArray<std::uint64_t, 1>(std::span(&value, 1), {1}), io);
        data.Close();
        file.Close();
      };
      for (auto offset : {std::size_t{2}, std::size_t{3}, std::size_t{8},
                          SCFPointGroupStorage::kHeaderWords}) {
        const auto original = point.Words()[offset];
        modify(offset, original ^ 1U);
        EXPECT_THROW(
            (SCFRestart<C>(source.Molecule(), source.Frame(), source.Identity(),
                           1, path.View(), 128, false, true, definition)),
            ArrayError);
        EXPECT_THROW(LoadSCFOrbitals<C>(path.View(), 96, 128), ArrayError);
        modify(offset, original);
      }
      if constexpr (std::same_as<Physical, RkbSCFOrbitals> &&
                    std::same_as<Antiunitary, RequireTimeReversal>) {
        std::size_t positive = point.Rank(), negative = point.Rank();
        for (std::size_t j = 0; j < point.Rank(); ++j) {
          if (point.Active(j) && source.Occupations()[j] == 0) {
            positive = j;
          }
          if (!point.Active(j)) {
            negative = j;
          }
        }
        ASSERT_LT(positive, point.Rank());
        ASSERT_LT(negative, point.Rank());
        const std::array swaps{positive, point.KramersPartner(positive).first,
                               negative, point.KramersPartner(negative).first};
        for (auto j : swaps) {
          modify(32 + j, point.Words()[32 + j] ^ (std::uint64_t{1} << 63));
        }
        EXPECT_THROW(
            (SCFRestart<C>(source.Molecule(), source.Frame(), source.Identity(),
                           1, path.View(), 128, false, false, definition)),
            ArrayError);
        EXPECT_THROW(LoadSCFOrbitals<C>(path.View(), 96, 128), ArrayError);
        for (auto j : swaps) {
          modify(32 + j, point.Words()[32 + j]);
        }
      }
      session.Remove(session.Register("dg.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
  };
#ifdef AUTOQC_USE_ZQUATEV
  check.template
  operator()<PointGroup::kC1, SCFIndependentOrbitals, RequireTimeReversal>(0);
#endif
  check.template
  operator()<PointGroup::kC2, SCFIndependentOrbitals, RequireTimeReversal>(0);
  check.template
  operator()<PointGroup::kC2v, RkbSCFOrbitals, RequireTimeReversal>(0);
  check.template operator()<PointGroup::kC2, SCFIndependentOrbitals,
                            NoTimeReversalReduction>(1);
}
#endif

template <class G, std::size_t n, std::size_t copies = 4>
void PrepareJointSymmetryTestFrame(
    std::array<SymmetryBasisLabel, n>& labels,
    std::array<std::size_t, G::kIrrepCount + 1>& first,
    std::array<std::size_t, G::kOrder * n>& maps,
    std::array<std::uint8_t, G::kOrder * n>& phases,
    std::array<std::size_t, n>& partners, std::array<std::uint8_t, n>& signs) {
  std::size_t column = 0;
  for (std::uint16_t g = 0; g < G::kIrrepCount; ++g) {
    first[g] = column;
    if (g < G::kBaseOrder) {
      continue;
    }
    const auto d = G::Dimension(g);
    for (std::size_t copy = 0; copy < copies; ++copy) {
      for (unsigned row = 0; row < d; ++row) {
        const auto j = column + copy * d + row;
        labels[j] = {G::kConvention, copy, g, static_cast<std::uint16_t>(row)};
        for (std::uint16_t op = 0; op < G::kOrder; ++op) {
          const auto rep = G::Representation(g, op);
          bool found = false;
          for (unsigned to = 0; to < d; ++to) {
            for (std::uint8_t phase = 0; phase < 4; ++phase) {
              if (rep[to * d + row] == MonomialQuarterTurn(phase, 1.)) {
                ASSERT_FALSE(found);
                maps[op * n + j] = column + copy * d + to;
                phases[op * n + j] = phase;
                found = true;
              }
            }
          }
          ASSERT_TRUE(found);
        }
      }
    }
    column += copies * d;
  }
  first.back() = column;
  ASSERT_EQ(column, n);
  for (std::size_t j = 0; j < n; ++j) {
    const auto label = labels[j];
    if (G::Dimension(label.irrep) == 2) {
      partners[j] = first[label.irrep] + 2 * label.copy + (label.row ^ 1);
      signs[j] = label.row ? 2 : 0;
    } else if (G::Dual(label.irrep) == label.irrep) {
      partners[j] = first[label.irrep] + (label.copy ^ 1);
      signs[j] = label.copy % 2 ? 2 : 0;
    } else {
      partners[j] = first[G::Dual(label.irrep)] + label.copy;
      signs[j] = G::Dual(label.irrep) < label.irrep ? 2 : 0;
    }
  }
}

TEST(SCFPointGroup, JointPhysicalOrbitalsKeepPairsThroughRankTruncation) {
  using G = DoublePointGroupTable<PointGroup::kC2>;
  using C = std::complex<double>;
  using Policy =
      SCFAdaptedOrbitals<G, SCFIndependentOrbitals, RequireTimeReversal>;
  constexpr std::size_t n = 8;
  std::array<SymmetryBasisLabel, n> labels{}, retained{};
  std::array<std::size_t, G::kIrrepCount + 1> first{};
  std::array<std::size_t, G::kOrder * n> maps{};
  std::array<std::uint8_t, G::kOrder * n> phases{};
  std::array<std::size_t, n> partners{}, sorting{};
  std::array<std::uint8_t, n> signs{}, active{};
  PrepareJointSymmetryTestFrame<G>(labels, first, maps, phases, partners,
                                   signs);
  const MonomialGroupAction<G> action(n, maps, phases);
  const MonomialAntiunitaryAction theta(partners, signs, -1);
  std::array<C, n * n> basis{}, metric{}, core{}, transform{}, c{}, d{}, f{};
  std::array<double, n> energies{}, occupations{};
  for (std::size_t p = 0; p < n; ++p) {
    basis[p * n + p] = 1.;
    metric[p * n + p] = p % 4 == 3 ? 1e-15 : 1.;
    core[p * n + p] = metric[p * n + p] * static_cast<double>(4 - p % 4);
  }
  AOFrame frame{};
  frame.dimension = n;
  frame.representation = AoRepresentation::kSpinor;
  const SCFProblemView<C> problem{frame, NDArray<const C, 2>(metric, {n, n}),
                                  NDArray<const C, 2>(core, {n, n}), 0};
  SCFStateView<C> state{frame, 1, d, f, c, energies, occupations};
  const auto needed =
      SCFAdaptedOrbitalWorkspace<G, RequireTimeReversal>(labels);
  BudgetAllocator budget(SystemAllocator(), 1 << 20);
  auto scalar = AllocateSolverBuffer<C>(budget.GetAllocator(), needed.scalar);
  auto real = AllocateSolverBuffer<double>(budget.GetAllocator(), needed.real);
  auto integer =
      AllocateSolverBuffer<int>(budget.GetAllocator(), needed.integer);
  const Policy policy(frame, action, NDArray<const C, 2>(basis, {n, n}), labels,
                      {scalar.Span(), real.Span(), integer.Span()}, retained,
                      sorting, active, {}, kMaxAllocation, 1e-10, theta);
  const std::array filling{SCFOccupation{2, 0, 1}};
  const auto count = budget.Stats().allocations;
  policy.ValidateInitial(problem, filling, state, false,
                         NDArray<C, 2>(d, {n, n}), NDArray<C, 2>(f, {n, n}));
  ASSERT_EQ(
      policy.Orthogonalize(problem, NDArray<C, 2>(transform, {n, n}), 1e-10),
      6U);
  const auto x = NDArray<const C, 2>(transform, {n, n})
                     .SliceAxis(1, NDArraySlice::Range(0, 6));
  policy.UpdateOrbitals(
      state, filling, 6, true, NDArray<C, 2>(d, {n, n}), [&](std::size_t h) {
        policy.Diagonalize(problem.hcore, state, h, filling[0], x);
      });
  EXPECT_LT(
      SymmetryKramersPairingDefect<G>(theta,
                                      state.Coefficients(0).AsConst().SliceAxis(
                                          1, NDArraySlice::Range(0, 6)),
                                      policy.SymmetryLabels(0)),
      1e-11);
  EXPECT_EQ(std::count(occupations.begin(), occupations.end(), 1.), 2);
  const auto offsets = SymmetryKramersOffsets<G>(policy.SymmetryLabels(0));
  for (std::size_t j = 0; j < 6; ++j) {
    const auto partner = SymmetryKramersEigensolver<G>::Partner(
                             offsets, policy.SymmetryLabels(0), j)
                             .first;
    EXPECT_EQ(occupations[j], occupations[partner]);
    EXPECT_EQ(policy.SOSCFActive(6, j), policy.SOSCFActive(6, partner));
  }
  for (std::size_t j = 6; j < n; ++j) {
    EXPECT_EQ(occupations[j], 0.);
    EXPECT_TRUE(std::isinf(energies[j]));
    EXPECT_FALSE(policy.SOSCFActive(6, j));
    for (std::size_t p = 0; p < n; ++p) {
      EXPECT_EQ(c[p * n + j], C{});
    }
  }
  const auto old_c = c, old_transform = transform;
  const std::array odd{SCFOccupation{1, 0, 1}};
  EXPECT_THROW(policy.ValidateInitial(problem, odd, state, false,
                                      NDArray<C, 2>(d, {n, n}),
                                      NDArray<C, 2>(f, {n, n})),
               ArrayError);
  EXPECT_EQ(c, old_c);
  EXPECT_EQ(transform, old_transform);
  EXPECT_EQ(budget.Stats().allocations, count);

  // Byte writes are legal; the SCF density must not overwrite a borrowed map.
  auto phase_bytes = std::as_writable_bytes(std::span(d)).first(n);
  for (std::size_t p = 0; p < n; ++p) {
    phase_bytes[p] = std::byte(signs[p]);
  }
  const MonomialAntiunitaryAction alias_theta(
      partners, {reinterpret_cast<const std::uint8_t*>(d.data()), n}, -1);
  const Policy alias_policy(
      frame, action, NDArray<const C, 2>(basis, {n, n}), labels,
      {scalar.Span(), real.Span(), integer.Span()}, retained, sorting, active,
      {}, kMaxAllocation, 1e-10, alias_theta);
  const auto old_d = d;
  try {
    alias_policy.ValidateInitial(problem, filling, state, false,
                                 NDArray<C, 2>(f, {n, n}),
                                 NDArray<C, 2>(c, {n, n}));
    FAIL() << "Theta/output alias was accepted";
  } catch (const ArrayError& error) {
    EXPECT_EQ(error.Code(), ArrayErrorCode::kAliasing);
  }
  EXPECT_EQ(d, old_d);
  EXPECT_EQ(c, old_c);
}

template <PointGroup group>
void CheckJointKramersEigenAndMetric() {
  using G = DoublePointGroupTable<group>;
  using C = std::complex<double>;
  constexpr std::size_t n = [] {
    std::size_t size = 0;
    for (std::uint16_t g = G::kBaseOrder; g < G::kIrrepCount; ++g) {
      size += 4 * G::Dimension(g);
    }
    return size;
  }();
  std::array<SymmetryBasisLabel, n> labels{}, retained{};
  std::array<std::size_t, G::kIrrepCount + 1> first{};
  std::array<std::size_t, G::kOrder * n> maps{};
  std::array<std::uint8_t, G::kOrder * n> phases{};
  std::array<std::size_t, n> partners{};
  std::array<std::uint8_t, n> signs{};
  PrepareJointSymmetryTestFrame<G>(labels, first, maps, phases, partners,
                                   signs);
  const MonomialGroupAction<G> action(n, maps, phases);
  const MonomialAntiunitaryAction theta(partners, signs, -1);
  std::array<C, n * n> raw{}, rotations{}, basis_raw{}, metric_raw{},
      output_raw{};
  std::array<double, n> values{}, spectrum{};
  const NDArray<C, 2> matrix(raw, {n, n}), vectors(rotations, {n, n}),
      basis(basis_raw, {n, n}), metric(metric_raw, {n, n}),
      output(output_raw, {n, n});
  for (std::size_t i = 0; i < n; ++i) {
    basis.At({i, i}) = 1.;
  }
  for (std::uint16_t g = G::kBaseOrder; g < G::kIrrepCount; ++g) {
    const auto start = first[g];
    const auto dual = G::Dual(g);
    const auto d = G::Dimension(g);
    if (dual < g) {
      continue;
    }
    if (d == 1 && dual == g) {
      const std::array<C, 4> a{1., C(.2, .1), C(.2, -.1), 2.};
      const std::array<C, 4> b{0., C(.3, .07), C(-.3, -.07), 0.};
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          matrix.At({start + 2 * i, start + 2 * j}) = a[2 * i + j];
          matrix.At({start + 2 * i + 1, start + 2 * j + 1}) =
              std::conj(a[2 * i + j]);
          matrix.At({start + 2 * i + 1, start + 2 * j}) = b[2 * i + j];
          matrix.At({start + 2 * i, start + 2 * j + 1}) =
              -std::conj(b[2 * i + j]);
        }
      }
    } else {
      for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
          const C x =
              i == j ? C(1. + static_cast<double>(i % 2) + .1 * g)
                     : (i / 2 == j / 2 ? C(.2, d == 2 ? 0. : (i < j ? .1 : -.1))
                                       : C{});
          for (unsigned row = 0; row < d; ++row) {
            matrix.At({start + d * i + row, start + d * j + row}) = x;
          }
          if (dual != g) {
            matrix.At({first[dual] + i, first[dual] + j}) = std::conj(x);
          }
        }
      }
    }
  }
  BudgetAllocator budget(SystemAllocator());
  const auto allocator = budget.GetAllocator();
  const auto needed = SymmetryKramersMetricWorkspace<G>(labels);
  const auto eigen_size = SymmetryKramersEighWorkspace<G>(labels);
  auto scalar = AllocateSolverBuffer<C>(allocator, needed.controlled.scalar);
  auto real = AllocateSolverBuffer<double>(allocator, needed.controlled.real);
  auto integer =
      AllocateSolverBuffer<int>(allocator, needed.controlled.integer);
  const LapackWorkspace<C> work{scalar.Span(), real.Span(), integer.Span()};
  const auto allocations = budget.Stats().allocations;
  const auto result = SymmetryKramersEighInto<G>(
      matrix.AsConst(), labels, NDArray<double, 1>(values, {n}), vectors, work);
#ifndef AUTOQC_USE_ZQUATEV
  if constexpr (group == PointGroup::kC1 || group == PointGroup::kCi) {
    EXPECT_EQ(result.status, SolverStatus::kBackendFailure);
    EXPECT_EQ(result.backend_info,
              std::to_underlying(LapackError::kUnavailable));
    return;
  }
#endif
  ASSERT_EQ(result.status, SolverStatus::kConverged);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  double residual = 0, gram = 0, norm = 0, squared = 0;
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t j = 0; j < n; ++j) {
      C hv{}, inner{};
      for (std::size_t k = 0; k < n; ++k) {
        hv += matrix.At({p, k}) * vectors.At({k, j});
        inner += std::conj(vectors.At({k, p})) * vectors.At({k, j});
      }
      const auto error = std::abs(hv - vectors.At({p, j}) * values[j]);
      residual = std::max(residual, error);
      gram = std::max(gram, std::abs(inner - C(p == j)));
      squared += error * error;
      norm += std::norm(hv);
      const auto expected =
          MonomialQuarterTurn(signs[p], std::conj(vectors.At({p, j})));
      const auto actual =
          MonomialQuarterTurn(signs[j], vectors.At({partners[p], partners[j]}));
      EXPECT_NEAR(std::abs(expected - actual), 0., 2e-11);
    }
  }
  EXPECT_LT(residual, 1e-11);
  EXPECT_LT(gram, 1e-11);
  EXPECT_LT(std::sqrt(squared / norm), 1e-11);
  const auto dense_size = EighWorkspace<C>(n, false);
  auto ds = AllocateSolverBuffer<C>(allocator, dense_size.scalar);
  auto dr = AllocateSolverBuffer<double>(allocator, dense_size.real);
  std::array<C, n * n> dense_raw{};
  std::array<double, n> dense_values{};
  ASSERT_EQ(EighInto(matrix.AsConst(), NDArray<double, 1>(dense_values, {n}),
                     NDArray<C, 2>(dense_raw, {n, n}),
                     LapackWorkspace<C>{ds.Span(), dr.Span(), {}}),
            0);
  auto ordered = values;
  std::sort(ordered.begin(), ordered.end());
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_NEAR(ordered[i], dense_values[i], 1e-12);
  }
  const auto saved_matrix = raw, saved_vectors = rotations;
  const auto saved_values = values;
  const auto g = labels.front().irrep;
  const auto d = G::Dimension(g);
  if (d == 2) {
    for (unsigned row = 0; row < 2; ++row) {
      matrix.At({row, 2 + row}) += C(0, .07);
      matrix.At({2 + row, row}) -= C(0, .07);
    }
  } else {
    matrix.At({0, 0}) += .15;
  }
  EXPECT_EQ(
      SymmetryKramersEighInto<G>(matrix.AsConst(), labels,
                                 NDArray<double, 1>(values, {n}), vectors, work)
          .status,
      SolverStatus::kInvalidAssumption);
  EXPECT_EQ(rotations, saved_vectors);
  EXPECT_EQ(values, saved_values);
  raw = saved_matrix;
  auto short_work = work;
  short_work.real = short_work.real.first(eigen_size.controlled.real - 1);
  EXPECT_THROW(SymmetryKramersEighInto<G>(matrix.AsConst(), labels,
                                          NDArray<double, 1>(values, {n}),
                                          vectors, short_work),
               ArrayError);
  EXPECT_EQ(rotations, saved_vectors);
  EXPECT_EQ(values, saved_values);
  EXPECT_THROW(
      SymmetryKramersEighInto<G>(matrix.AsConst(), labels,
                                 NDArray<double, 1>(values, {n}), matrix, work),
      ArrayError);
  std::array<C, 2UZ * n * n> input_stride{}, output_stride{};
  std::array<double, 2UZ * n> value_stride{};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      input_stride[2 * n * i + 2 * (n - 1 - j)] = std::conj(matrix.At({i, j}));
    }
  }
  const NDArray<const C, 2> strided_input(
      input_stride, {n, n}, {static_cast<std::ptrdiff_t>(2 * n), -2},
      2 * (n - 1), true);
  const NDArray<C, 2> strided_output(output_stride, {n, n},
                                     {static_cast<std::ptrdiff_t>(2 * n), -2},
                                     2 * (n - 1));
  const NDArray<double, 1> strided_values(value_stride, {n}, {-2}, 2 * (n - 1));
  ASSERT_EQ(SymmetryKramersEighInto<G>(strided_input, labels, strided_values,
                                       strided_output, work)
                .status,
            SolverStatus::kConverged);
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_NEAR(strided_values.At({i}), values[i], 1e-12);
    for (std::size_t j = 0; j < n; ++j) {
      EXPECT_NEAR(std::abs(strided_output.At({i, j}) - vectors.At({i, j})), 0.,
                  1e-12);
    }
  }
  const auto metric_allocations = budget.Stats().allocations;
  CopyInto(matrix, metric);
  auto report = SymmetryKramersMetricInto(
      action, theta, basis.AsConst(), labels, metric.AsConst(), output,
      retained, NDArray<double, 1>(spectrum, {n}), work);
  ASSERT_EQ(report.metric.status, SolverStatus::kConverged);
  EXPECT_EQ(report.metric.rank, n);
  EXPECT_LT(report.final_pairing_defect, 1e-11);
  FillInto(metric, C{});
  std::size_t expected_rank = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto label = labels[i];
    const bool discard =
        G::Dimension(label.irrep) == 1 && G::Dual(label.irrep) == label.irrep
            ? label.copy < 2
            : label.copy == 0;
    const auto retained_copy = label.copy / 2;
    metric.At({i, i}) =
        discard ? 1e-14 : 1. + static_cast<double>(retained_copy);
    expected_rank += !discard;
  }
  report = SymmetryKramersMetricInto(action, theta, basis.AsConst(), labels,
                                     metric.AsConst(), output, retained,
                                     NDArray<double, 1>(spectrum, {n}), work);
  ASSERT_EQ(report.metric.status, SolverStatus::kConverged);
  ASSERT_EQ(report.metric.rank, expected_rank);
  EXPECT_EQ(report.metric.rank % 2, 0);
  EXPECT_LT(report.final_pairing_defect, 1e-11);
  EXPECT_LT(report.final_gram, 1e-11);
  EXPECT_EQ(budget.Stats().allocations, metric_allocations);
  const auto saved_output = output_raw;
  auto bad_theta_signs = signs;
  for (auto& phase : bad_theta_signs) {
    phase ^= 2;
  }
  const MonomialAntiunitaryAction wrong_theta(partners, bad_theta_signs, -1);
  EXPECT_EQ(SymmetryKramersMetricInto(
                action, wrong_theta, basis.AsConst(), labels, metric.AsConst(),
                output, retained, NDArray<double, 1>(spectrum, {n}), work)
                .metric.status,
            SolverStatus::kInvalidAssumption);
  EXPECT_EQ(output_raw, saved_output);
  msg::println(
      "joint eigen group={} n={} residual={:.12e} residual_norm={:.12e} "
      "Gram={:.12e} rank={} bytes={} external={}",
      static_cast<unsigned>(group), n, residual, std::sqrt(squared / norm),
      gram, report.metric.rank, needed.Bytes() - needed.external_bytes,
      needed.external_bytes);
}

TEST(SCFPointGroup, JointKramersEigenAndMetricKeepAllThreePartnerPatterns) {
  CheckJointKramersEigenAndMetric<PointGroup::kC1>();
  CheckJointKramersEigenAndMetric<PointGroup::kCi>();
  CheckJointKramersEigenAndMetric<PointGroup::kC2>();
  CheckJointKramersEigenAndMetric<PointGroup::kCs>();
  CheckJointKramersEigenAndMetric<PointGroup::kC2h>();
  CheckJointKramersEigenAndMetric<PointGroup::kC2v>();
  CheckJointKramersEigenAndMetric<PointGroup::kD2>();
  CheckJointKramersEigenAndMetric<PointGroup::kD2h>();
}

TEST(SCFPointGroup,
     JointKramersEigenRejectsIncompletePairsAndHandlesEmptySpace) {
  using G = DoublePointGroupTable<PointGroup::kC1>;
  using C = std::complex<double>;
  const std::array<SymmetryBasisLabel, 1> odd{{{G::kConvention, 0, 1, 0}}};
  EXPECT_THROW((void)SymmetryKramersEighWorkspace<G>(odd), ArrayError);
  const MonomialGroupAction<G> action(0, {}, {});
  const MonomialAntiunitaryAction theta({}, {}, -1);
  const std::span<const SymmetryBasisLabel> labels;
  const NDArray<const C, 2> input({}, {0, 0});
  const NDArray<C, 2> output({}, {0, 0});
  const NDArray<double, 1> values({}, {0});
  EXPECT_EQ(SymmetryKramersEighWorkspace<G>(labels).Bytes(), 0);
  EXPECT_EQ(
      SymmetryKramersEighInto<G>(input, labels, values, output, {}).status,
      SolverStatus::kConverged);
  EXPECT_EQ(SymmetryKramersMetricInto(action, theta, input, labels, input,
                                      output, {}, values, {})
                .metric.status,
            SolverStatus::kConverged);
}

template <class G>
struct JointChartTestOrbitals : SCFIndependentOrbitals {
  using OrbitalChart = SCFJointOrbitalChart<G>;
  explicit JointChartTestOrbitals(std::span<const SymmetryBasisLabel> value)
      : labels(value) {}
  std::span<const SymmetryBasisLabel> SymmetryLabels(std::size_t) const {
    return labels;
  }
  std::span<const SymmetryBasisLabel> labels;
};

template <class Chart, std::size_t n>
void CheckJointChartStorage(
    const Chart& chart, const std::array<double, n>& occ,
    const std::array<SymmetryBasisLabel, n>& labels,
    const std::array<std::complex<double>, n * n>& identity,
    const std::array<std::complex<double>, n>& direction, Allocator allocator) {
  using C = std::complex<double>;
  const auto size = chart.Coordinates();
  const auto view = [&](const auto& values) {
    return NDArray<const C, 1>(std::span(values).first(size), {size});
  };
  {
    BudgetAllocator reserved_budget(SystemAllocator());
    auto reserved = Chart::Reserve(n, 1, reserved_budget.GetAllocator());
    EXPECT_EQ(reserved.Bytes(),
              sizeof(reserved) + reserved_budget.Stats().live_bytes);
    const auto allocations = reserved_budget.Stats().allocations;
    reserved.Reset(NDArray<const double, 2>(occ, {1, n}), labels);
    EXPECT_EQ(reserved.Coordinates(), size);
    EXPECT_EQ(reserved_budget.Stats().allocations, allocations);
    auto invalid = occ;
    invalid[0] = 0;
    EXPECT_THROW(
        reserved.Reset(NDArray<const double, 2>(invalid, {1, n}), labels),
        ArrayError);
    EXPECT_EQ(reserved.Coordinates(), size);
    std::array<C, n * n> expected{}, actual{};
    chart.RotateInto(NDArray<const C, 2>(identity, {n, n}), view(direction),
                     NDArray<C, 2>(expected, {n, n}));
    reserved.RotateInto(NDArray<const C, 2>(identity, {n, n}), view(direction),
                        NDArray<C, 2>(actual, {n, n}));
    EXPECT_EQ(actual, expected);
    EXPECT_THROW((Chart::Reserve(n, 1, reserved_budget.GetAllocator(),
                                 reserved.Bytes() - 1)),
                 ArrayError);
    EXPECT_EQ(reserved_budget.Stats().allocations, allocations);
  }
  auto bad_occ = occ;
  bad_occ[0] = 0;
  EXPECT_THROW(
      (Chart(NDArray<const double, 2>(bad_occ, {1, n}), labels, allocator)),
      ArrayError);
  std::array<std::uint8_t, n> active;
  active.fill(1);
  active[0] = 0;
  EXPECT_THROW(
      (Chart(NDArray<const double, 2>(occ, {1, n}), labels, allocator, active)),
      ArrayError);
  EXPECT_THROW(
      (Chart(NDArray<const double, 2>(occ, {1, n}), labels, allocator, {},
             kMaxAllocation,
             [](std::size_t p, std::size_t q) { return p != 0 || q != 2; })),
      ArrayError);
  EXPECT_THROW((Chart(NDArray<const double, 2>(occ, {1, n}), labels, allocator,
                      {}, chart.Bytes() - 1)),
               ArrayError);
}

template <PointGroup group>
void CheckJointOrbitalGeometry() {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<group>;
  using Chart = SCFJointOrbitalChart<G>;
  constexpr std::size_t n = [] {
    std::size_t size = 0;
    for (std::uint16_t g = G::kBaseOrder; g < G::kIrrepCount; ++g) {
      size += 4 * G::Dimension(g);
    }
    return size;
  }();
  std::array<SymmetryBasisLabel, n> labels{};
  std::array<std::size_t, G::kIrrepCount + 1> first{};
  std::array<std::size_t, G::kOrder * n> maps{};
  std::array<std::uint8_t, G::kOrder * n> phases{};
  std::array<std::size_t, n> partners{};
  std::array<std::uint8_t, n> signs{};
  PrepareJointSymmetryTestFrame<G>(labels, first, maps, phases, partners,
                                   signs);
  std::array<double, n> occ{}, weights{}, energies{};
  for (std::size_t p = 0; p < n; ++p) {
    occ[p] = labels[p].copy < 2 ? 1 : 0;
    weights[p] = 1 + .1 * std::min(labels[p].copy, labels[partners[p]].copy);
  }
  BudgetAllocator budget(SystemAllocator());
  const auto allocator = budget.GetAllocator();
  const Chart chart(NDArray<const double, 2>(occ, {1, n}), labels, allocator);
  EXPECT_EQ(chart.Bytes(), sizeof(chart) + budget.Stats().live_bytes);
  const auto size = chart.Coordinates();
  ASSERT_EQ(size, n / 2);
  const auto dimension = Chart::kRealCoordinates ? size : 2 * size;
  SCFCoordinateSpace<C, Chart> space(size);
  ASSERT_EQ(space.Dimension(), dimension);
  SCFStabilitySpace<C, Chart> stability_space(size,
                                              SCFStabilityChannel::kInternal);
  ASSERT_EQ(stability_space.Dimension(), dimension);
  auto scratch = AllocateSolverBuffer<C>(
      allocator, std::max(chart.GradientWorkspaceElements(),
                          chart.HessianWorkspaceElements()));
  const auto numerical_allocations = budget.Stats().allocations;
  std::array<C, n * n> identity{}, h0{}, h{}, c{}, d{}, f{}, fmo{}, dd{}, df{};
  std::array<C, n> x{}, direction{}, gradient{}, plus{}, minus{}, hv{},
      shared{};
  std::array<C, 4> quarter{1., C(0, 1), -1., C(0, -1)};
  const NDArray<C, 2> coefficients(c, {n, n});
  for (std::size_t p = 0; p < n; ++p) {
    identity[p * n + p] = 1.;
    for (std::size_t q = 0; q < n; ++q) {
      if (labels[p].irrep == labels[q].irrep &&
          labels[p].row == labels[q].row) {
        h0[p * n + q] =
            p == q
                ? C(-2 + .6 * labels[p].copy)
                : C(.017 * (1 + labels[p].copy + labels[q].copy),
                    .013 * (double(labels[p].copy) - double(labels[q].copy)));
      }
    }
  }
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      h[p * n + q] = .5 * (h0[p * n + q] +
                           quarter[signs[p]] * quarter[signs[q]] *
                               std::conj(h0[partners[p] * n + partners[q]]));
    }
  }
  const auto view = [&](const auto& values) {
    return NDArray<const C, 1>(std::span(values).first(size), {size});
  };
  const auto output = [&](auto& values) {
    return NDArray<C, 1>(std::span(values).first(size), {size});
  };
  const auto rebuild = [&] {
    d.fill(C{});
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t k = 0; k < n; ++k) {
          d[p * n + q] += c[p * n + k] * occ[k] * std::conj(c[q * n + k]);
        }
        f[p * n + q] =
            h[p * n + q] + .17 * weights[p] * weights[q] * d[p * n + q];
      }
    }
    double energy = 0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        energy += std::real(h[p * n + q] * d[q * n + p]) +
                  .085 * weights[p] * weights[q] * std::norm(d[p * n + q]);
      }
    }
    return energy;
  };
  const auto evaluate = [&](const auto& point) {
    chart.RotateInto(NDArray<const C, 2>(identity, {n, n}), view(point),
                     coefficients);
    const auto energy = rebuild();
    fmo.fill(C{});
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            fmo[p * n + q] +=
                std::conj(c[i * n + p]) * f[i * n + j] * c[j * n + q];
          }
        }
      }
    }
    return energy;
  };
  for (std::size_t k = 0; k < size; ++k) {
    x[k] = C(.13 * std::cos(static_cast<double>(k) + 1.),
             Chart::kRealCoordinates
                 ? 0
                 : .09 * std::sin(static_cast<double>(k) + 1.));
    direction[k] = C(.17 * std::sin(static_cast<double>(k) + 1.),
                     Chart::kRealCoordinates
                         ? 0
                         : .12 * std::cos(static_cast<double>(k) + 1.));
  }
  evaluate(x);
  const auto geometry = [&] {
    double symmetry = 0, pairing = 0, gram = 0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        C inner{};
        for (std::size_t i = 0; i < n; ++i) {
          inner += std::conj(c[i * n + p]) * c[i * n + q];
        }
        gram = std::max(gram, std::abs(inner - C(p == q)));
        pairing =
            std::max(pairing, std::abs(c[partners[p] * n + partners[q]] -
                                       quarter[signs[p]] * quarter[signs[q]] *
                                           std::conj(c[p * n + q])));
        for (std::size_t op = 0; op < G::kOrder; ++op) {
          symmetry = std::max(
              symmetry, std::abs(c[maps[op * n + p] * n + maps[op * n + q]] -
                                 quarter[phases[op * n + p]] *
                                     std::conj(quarter[phases[op * n + q]]) *
                                     c[p * n + q]));
        }
      }
    }
    return std::array{symmetry, pairing, gram};
  };
  const auto [symmetry, pairing, gram] = geometry();
  EXPECT_LT(gram, 1e-11);
  EXPECT_LT(pairing, 1e-11);
  EXPECT_LT(symmetry, 1e-11);
  std::array<C, 2UZ * n> strided_point{};
  std::array<C, 2UZ * n * n> strided_coefficients{};
  for (std::size_t k = 0; k < size; ++k) {
    strided_point[2 * (size - 1 - k)] = std::conj(x[k]);
  }
  const NDArray<const C, 1> point_view(strided_point, {size}, {-2},
                                       2 * (size - 1), true);
  const NDArray<C, 2> coefficients_view(
      strided_coefficients, {n, n}, {static_cast<std::ptrdiff_t>(2 * n), -2},
      2 * (n - 1));
  chart.RotateInto(NDArray<const C, 2>(identity, {n, n}), point_view,
                   coefficients_view);
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      EXPECT_NEAR(std::abs(coefficients_view.At({p, q}) - c[p * n + q]), 0.,
                  1e-12);
    }
  }
  chart.GradientInto(NDArray<const C, 3>(fmo, {1, n, n}), view(x),
                     output(gradient), scratch.Span());
  constexpr double step = 1e-5;
  double gradient_error = 0, gradient_norm = 0, gradient_scale = 0;
  for (std::size_t k = 0; k < size; ++k) {
    for (unsigned part = 0; part < (Chart::kRealCoordinates ? 1U : 2U);
         ++part) {
      const C unit = part ? C(0, 1) : C(1);
      auto changed = x;
      changed[k] += step * unit;
      const auto ep = evaluate(changed);
      changed[k] -= 2 * step * unit;
      const auto em = evaluate(changed);
      const auto expected = (ep - em) / (2 * step);
      const auto actual = part ? gradient[k].imag() : gradient[k].real();
      const auto error = std::abs(expected - actual);
      gradient_error = std::max(gradient_error, error);
      gradient_norm += error * error;
      gradient_scale += expected * expected;
    }
  }
  EXPECT_LT(gradient_error, 1e-6);
  plus = direction;
  minus = direction;
  for (std::size_t k = 0; k < size; ++k) {
    plus[k] *= step;
    minus[k] *= -step;
  }
  evaluate(plus);
  const auto positive_point = plus;
  chart.GradientInto(NDArray<const C, 3>(fmo, {1, n, n}), view(positive_point),
                     output(plus), scratch.Span());
  evaluate(minus);
  const auto negative_point = minus;
  chart.GradientInto(NDArray<const C, 3>(fmo, {1, n, n}), view(negative_point),
                     output(minus), scratch.Span());
  x.fill(C{});
  evaluate(x);
  chart.DensityResponseAtOriginInto(view(direction),
                                    NDArray<C, 3>(dd, {1, n, n}));
  std::array<C, n * n> generator{};
  for (std::size_t k = 0; k < size; ++k) {
    const auto [p, q] = chart.Pairs()[k];
    const C z = direction[k] / std::sqrt(2.);
    generator[q * n + p] += z;
    generator[p * n + q] -= std::conj(z);
    const C partner = quarter[signs[p]] * quarter[signs[q]] * std::conj(z);
    generator[partners[q] * n + partners[p]] += partner;
    generator[partners[p] * n + partners[q]] -= std::conj(partner);
  }
  double density_norm = 0, coordinate_norm = 0;
  for (std::size_t k = 0; k < size; ++k) {
    coordinate_norm += std::norm(direction[k]);
  }
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      EXPECT_NEAR(
          std::abs(dd[p * n + q] - generator[p * n + q] * (occ[q] - occ[p])),
          0., 1e-12);
      density_norm += std::norm(dd[p * n + q]);
      df[p * n + q] = .17 * weights[p] * weights[q] * dd[p * n + q];
    }
  }
  EXPECT_NEAR(density_norm, 2 * coordinate_norm, 1e-12);
  chart.HessianAtOriginInto(NDArray<const C, 3>(fmo, {1, n, n}),
                            NDArray<const C, 3>(df, {1, n, n}), view(direction),
                            output(hv), scratch.Span());
  double hessian_error = 0, hessian_norm = 0, hessian_scale = 0;
  for (std::size_t k = 0; k < size; ++k) {
    const C expected = (plus[k] - minus[k]) / (2 * step);
    const double error = std::abs(hv[k] - expected);
    hessian_error = std::max(hessian_error, error);
    hessian_norm += error * error;
    hessian_scale += std::norm(expected);
  }
  EXPECT_LT(hessian_error, 1e-6);
  EXPECT_EQ(budget.Stats().allocations, numerical_allocations);
  const AOFrame frame{{}, AoRepresentation::kSpinor, n};
  const JointChartTestOrbitals<G> orbitals(labels);
  SCFStateView<C> state{frame, 1, d, f, c, energies, occ};
  const auto occupation = [&](std::size_t, std::size_t i) { return occ[i]; };
  const auto before = budget.Stats().live_bytes;
  SCFResponseWorkspace<C, Chart> response(frame, BasisDigest{}, n, 1,
                                          occupation, orbitals, allocator);
  EXPECT_EQ(response.Bytes(),
            sizeof(response) + budget.Stats().live_bytes - before);
  const auto rebase = [&] {
    response.Rebase(
        frame, BasisDigest{}, n,
        [&](std::size_t) { return state.Coefficients(0).AsConst(); },
        [&](std::size_t) { return state.Density(0).AsConst(); },
        [&](std::size_t) { return state.Fock(0).AsConst(); }, occupation);
  };
  rebase();
  const auto induced = [&](const AOFrame& actual, NDArray<const C, 3> delta,
                           NDArray<C, 3> output) {
    EXPECT_EQ(actual, frame);
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        output.At({0, p, q}) =
            .17 * weights[p] * weights[q] * delta.At({0, p, q});
      }
    }
  };
  const auto hot_allocations = budget.Stats().allocations;
  response.ApplyInto(view(direction), output(shared), induced);
  for (std::size_t k = 0; k < size; ++k) {
    EXPECT_NEAR(std::abs(shared[k] - hv[k]), 0., 1e-11);
  }
  EXPECT_EQ(budget.Stats().allocations, hot_allocations);
  ASSERT_NO_FATAL_FAILURE(CheckJointChartStorage(chart, occ, labels, identity,
                                                 direction, allocator));
  const auto saved = c;
  std::array<C, n> sentinel;
  sentinel.fill(C(91, 3));
  const auto saved_sentinel = sentinel;
  EXPECT_THROW(
      chart.GradientInto(
          NDArray<const C, 3>(fmo, {1, n, n}), view(x), output(sentinel),
          scratch.Span().first(chart.GradientWorkspaceElements() - 1)),
      ArrayError);
  EXPECT_EQ(sentinel, saved_sentinel);
  EXPECT_THROW(chart.RotateInto(coefficients.AsConst(), view(x), coefficients),
               ArrayError);
  EXPECT_EQ(c, saved);
  if constexpr (Chart::kRealCoordinates) {
    auto imaginary = x;
    imaginary[0] = C(0, .1);
    EXPECT_THROW(chart.RotateInto(NDArray<const C, 2>(identity, {n, n}),
                                  view(imaginary), coefficients),
                 ArrayError);
    EXPECT_EQ(c, saved);
  }
  const auto coupled_h = h;
  // A stationary diagonal physical model gives an independent analytic
  // spectrum, with no extra imaginary roots in the real copy tangent.
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      if (p != q) {
        h[p * n + q] = 0;
      }
    }
  }
  evaluate(x);
  rebase();
  std::array<C, 2UZ * n * n> seeds{};
  for (std::size_t k = 0; k < dimension; ++k) {
    seeds[(k % size) * dimension + k] = k < size ? C(1) : C(0, 1);
  }
  SCFStabilityOptions stable_options;
  stable_options.eigen.nroots = dimension;
  stable_options.eigen.restart_keep = dimension;
  SCFStabilityWorkspace<C, Chart> stability(size, allocator, stable_options);
  const auto stable = stability.AnalyzeInto(
      response, induced,
      NDArray<const C, 2>(std::span(seeds).first(size * dimension),
                          {size, dimension}),
      output(shared));
  ASSERT_EQ(stable.eigen.converged_roots, dimension);
  std::array<double, 2UZ * n> oracle{};
  for (std::size_t k = 0; k < size; ++k) {
    const auto [p, q] = chart.Pairs()[k];
    const double value = 2 * (occ[p] - occ[q]) *
                         (h[q * n + q].real() - h[p * n + p].real() +
                          .17 * weights[p] * (weights[q] - weights[p]));
    oracle[k] = value;
    if constexpr (!Chart::kRealCoordinates) {
      oracle[size + k] = value;
    }
  }
  std::sort(oracle.begin(), oracle.begin() + dimension);
  for (std::size_t k = 0; k < dimension; ++k) {
    EXPECT_NEAR(stability.Roots()[k].value, oracle[k], 1e-10);
  }
  if constexpr (Chart::kRealCoordinates) {
    EXPECT_THROW((SCFStabilitySpace<C, Chart>(
                     size, SCFStabilityChannel::kRHFRealToComplex)),
                 ArrayError);
    SCFStabilityWorkspace<C> wrong_domain(size, allocator, stable_options);
    const auto saved_mode = shared;
    EXPECT_THROW(
        wrong_domain.AnalyzeInto(
            response, induced,
            NDArray<const C, 2>(std::span(seeds).first(size * dimension),
                                {size, dimension}),
            output(shared)),
        ArrayError);
    EXPECT_EQ(shared, saved_mode);
  }

  if constexpr (group == PointGroup::kC1 || group == PointGroup::kC2 ||
                group == PointGroup::kD2) {
    h = coupled_h;
    x.fill(C{});
    evaluate(x);
    std::array<C, n * n> effective{};
    const SCFProblemView<C> problem{frame,
                                    NDArray<const C, 2>(identity, {n, n}),
                                    NDArray<const C, 2>(h, {n, n}), 0};
    const auto build = [&](SCFStateView<C>, std::span<C> iteration) {
      rebuild();
      std::ranges::copy(f, iteration.begin());
    };
    const auto density = [&](std::size_t) { rebuild(); };
    const auto energy = [&] { return rebuild(); };
    SOSCFOptions options;
    options.start_gradient = 10;
    const auto before_prepare = budget.Stats().live_bytes;
    SCFSOSCFWorkspace<C, Chart> steps(n, 1, allocator, options, orbitals);
    EXPECT_EQ(steps.Bytes(),
              sizeof(steps) + budget.Stats().live_bytes - before_prepare);
    steps.Validate(problem, state, orbitals, options);
    SCFReport report;
    report.energy = energy();
    report.gradient_norm = 1;
    const auto before_energy = report.energy;
    const auto before_steps = budget.Stats().allocations;
    EXPECT_TRUE(steps.TryStep(state, effective, n, orbitals, build, density,
                              energy, report));
    EXPECT_LT(energy(), before_energy);
    EXPECT_GT(report.soscf_steps, 0U);
    EXPECT_EQ(budget.Stats().allocations, before_steps);
    for (const auto error : geometry()) {
      EXPECT_LT(error, 1e-11);
    }
    const auto newton_step = [&](const auto& options) {
      x.fill(C{});
      evaluate(x);
      using Options = std::remove_cvref_t<decltype(options)>;
      SCFOptions scf_options;
      const auto before_prepare = budget.Stats().live_bytes;
      SCFNewtonWorkspace<C, Options, Chart> newton(
          frame, BasisDigest{}, n, 1, occupation, orbitals, allocator, options);
      EXPECT_EQ(newton.Bytes(),
                sizeof(newton) + budget.Stats().live_bytes - before_prepare);
      newton.Validate(problem, state, orbitals, scf_options);
      SCFReport report;
      report.energy = energy();
      report.gradient_norm = 1;
      const auto before = report.energy;
      const auto allocations = budget.Stats().allocations;
      const bool accepted =
          newton.TryStep(state, effective, n, orbitals, build, density, energy,
                         report, 1e-10, induced);
      msg::println(
          "joint solver group={} algorithm={} accepted={} gradient={:.12e} "
          "predicted={:.12e} trials={} hv={} fallback={}",
          static_cast<unsigned>(group),
          std::same_as<Options, SCFCIAHOptions>
              ? "CIAH"
              : (std::same_as<Options, SCFAHOptions> ? "AH" : "TRAH"),
          accepted, report.newton_gradient_norm,
          report.newton_predicted_reduction, report.newton_trials,
          report.newton_hessian_calls, report.newton_fallbacks);
      EXPECT_TRUE(accepted);
      EXPECT_LT(energy(), before);
      EXPECT_GT(report.newton_steps, 0U);
      EXPECT_EQ(budget.Stats().allocations, allocations);
      for (const auto error : geometry()) {
        EXPECT_LT(error, 1e-11);
      }
    };
    newton_step(SCFCIAHOptions{});
    if constexpr (group == PointGroup::kD2) {
      SCFAHOptions ah;
      ah.start_gradient = 10;
      newton_step(ah);
      newton_step(SCFTRAHOptions{});
    }
  }
  msg::println(
      "joint chart group={} n={} coordinates={} real_dimension={} "
      "symmetry={:.12e} partner={:.12e} Gram={:.12e} gradient_abs={:.12e} "
      "gradient_norm={:.12e} Hessian_abs={:.12e} Hessian_norm={:.12e}",
      static_cast<unsigned>(group), n, size, dimension, symmetry, pairing, gram,
      gradient_error, std::sqrt(gradient_norm / std::max(1., gradient_scale)),
      hessian_error, std::sqrt(hessian_norm / std::max(1., hessian_scale)));
}

TEST(SCFPointGroup,
     JointOrbitalChartsKeepFiniteRotationsAndPhysicalDerivatives) {
  CheckJointOrbitalGeometry<PointGroup::kC1>();
  CheckJointOrbitalGeometry<PointGroup::kCi>();
  CheckJointOrbitalGeometry<PointGroup::kC2>();
  CheckJointOrbitalGeometry<PointGroup::kCs>();
  CheckJointOrbitalGeometry<PointGroup::kC2h>();
  CheckJointOrbitalGeometry<PointGroup::kC2v>();
  CheckJointOrbitalGeometry<PointGroup::kD2>();
  CheckJointOrbitalGeometry<PointGroup::kD2h>();
}

TEST(SCFPointGroup, JointOrbitalChartHandlesEmptyAndPaddedSpaces) {
  using G = DoublePointGroupTable<PointGroup::kD2>;
  using Chart = SCFJointOrbitalChart<G>;
  using C = std::complex<double>;
  BudgetAllocator budget(SystemAllocator());
  const Chart empty(NDArray<const double, 2>({}, {1, 0}), {},
                    budget.GetAllocator());
  EXPECT_EQ(empty.Coordinates(), 0U);
  EXPECT_EQ(Chart::MaxCoordinates(0), 0U);
  EXPECT_THROW(
      (void)Chart::MaxCoordinates(std::numeric_limits<std::size_t>::max() - 1),
      ArrayError);
  EXPECT_THROW((void)Chart::Reserve(1, 1, budget.GetAllocator()), ArrayError);
  EXPECT_THROW((void)Chart::Reserve(4, 2, budget.GetAllocator()), ArrayError);
  EXPECT_NO_THROW(empty.RotateInto(NDArray<const C, 2>({}, {0, 0}),
                                   NDArray<const C, 1>({}, {0}),
                                   NDArray<C, 2>({}, {0, 0})));
  constexpr std::array<SymmetryBasisLabel, 4> labels{
      {{G::kConvention, 0, 4, 0},
       {G::kConvention, 0, 4, 1},
       {G::kConvention, 1, 4, 0},
       {G::kConvention, 1, 4, 1}}};
  std::array<double, 6> occupations{1, 1, 0, 0, 0, 0};
  const Chart padded(NDArray<const double, 2>(occupations, {1, 6}), labels,
                     budget.GetAllocator());
  EXPECT_EQ(padded.Coordinates(), 1U);
  EXPECT_EQ(padded.Orbitals(), 6U);
  occupations[4] = 1;
  EXPECT_THROW((Chart(NDArray<const double, 2>(occupations, {1, 6}), labels,
                      budget.GetAllocator())),
               ArrayError);
}

}  // namespace autoqc

namespace autoqc {
template <class T>
void CheckReleasedSCFReference(const SCFResult<T>& source,
                               const SCFResult<T>& target) {
  ASSERT_TRUE(target.Report().converged);
  EXPECT_TRUE(target.PointGroupState().Empty());
  EXPECT_FALSE(target.Report().point_group.active);
  EXPECT_EQ(source.Frame(), target.Frame());
  EXPECT_EQ(source.Report().energy, target.Report().energy);
  EXPECT_NE(source.Identity(), target.Identity());
  EXPECT_NE(source.Density().StorageBegin(), target.Density().StorageBegin());
  for (std::size_t h = 0; h < source.Channels(); ++h) {
    EXPECT_TRUE(std::ranges::equal(source.Density(h).Storage(),
                                   target.Density(h).Storage()));
    EXPECT_TRUE(
        std::ranges::equal(source.Fock(h).Storage(), target.Fock(h).Storage()));
    const auto n = target.Frame().dimension;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        T value{};
        for (std::size_t j = 0; j < target.Report().rank; ++j) {
          value += target.Coefficients(h).At({p, j}) *
                   target.Occupations(h)[j] *
                   ArrayConjugate(target.Coefficients(h).At({q, j}));
        }
        EXPECT_NEAR(std::abs(value - target.Density(h).At({p, q})), 0, 3e-8);
      }
    }
  }
  EXPECT_TRUE(std::ranges::equal(source.Overlap().Storage(),
                                 target.Overlap().Storage()));
  EXPECT_TRUE(
      std::ranges::equal(source.Hcore().Storage(), target.Hcore().Storage()));
}

TEST(SCFPointGroup, ConstraintReleaseOrdinaryReferencesUseTheSamePhysics) {
  const PointGroupTestH h{};
  const auto check = [&]<class Backend>(const Mole& mol, int spin) {
    Backend from(mol), to(mol);
    from.WithSpin(spin)
        .WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
    to.WithSpin(spin)
        .WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
    using W = typename Backend::WaveFunctionType;
    const auto source = Method<const PointGroupTestH, W, C2vSCF>::Bind(h, from);
    const auto target = Method<const PointGroupTestH, W>::Bind(h, to);
    const auto reference = source.Run();
    ASSERT_TRUE(reference.Report().converged);
    EXPECT_EQ(source.PhysicalIdentity(), target.PhysicalIdentity());
    EXPECT_NE(source.SymmetryIdentity(), target.SymmetryIdentity());
    const auto released = target.EmbedReference(source, reference);
    EXPECT_EQ(released.Identity(), target.Identity());
    CheckReleasedSCFReference(reference, released);
    EXPECT_THROW(to.LatestResult(), ArrayError);
    EXPECT_EQ(from.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
    if constexpr (std::same_as<Backend, ROHF>) {
      EXPECT_TRUE(std::ranges::equal(released.Coefficients(0).Storage(),
                                     released.Coefficients(1).Storage()));
    }
    to.WithSpin(spin + 2);
    EXPECT_THROW(target.EmbedReference(source, reference), ArrayError);
    to.WithSpin(spin);
    const auto stability = source.Stability(target);
    EXPECT_EQ(stability.reference.Identity(), target.Identity());
    EXPECT_EQ(stability.step.stability.spatial_symmetry,
              SCFSpatialSymmetryDomain::kRelease);
  };
  check.template operator()<RHF>(PointGroupWater(), 0);
  check.template operator()<UHF>(PointGroupWater(1), 1);
  check.template operator()<ROHF>(PointGroupWater(1), 1);
}

template <PointGroup group, class H, class General>
void CheckDoubleGroupConstraintRelease(const Mole& mol, const H& h) {
  KRHF from(mol), paired(mol);
  General general(mol);
  const auto prepare = [&](auto& backend) {
    backend.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
  };
  prepare(from);
  prepare(paired);
  prepare(general);
  const auto source =
      Method<const H, KrWaveFunction,
             DoubleGroupTestS<group, RequireTimeReversal>>::Bind(h, from);
  const auto kr = Method<const H, KrWaveFunction>::Bind(h, paired);
  const auto full = Method<const H, GhfWaveFunction>::Bind(h, general);
  const auto reference = source.Run();
  ASSERT_TRUE(reference.Report().converged);
  EXPECT_EQ(source.PhysicalIdentity(), kr.PhysicalIdentity());
  const auto kept = kr.EmbedReference(source, reference);
  const auto released = full.EmbedReference(source, reference);
  CheckReleasedSCFReference(reference, kept);
  CheckReleasedSCFReference(reference, released);
  const auto n = kept.Frame().dimension;
  auto order = AllocateSolverBuffer<std::size_t>(mol.GetAllocator(), n);
  SpinorKramersOrderInto(mol.View(), order.Span(), kept.Frame().layout);
  for (std::size_t j = 0; j < kept.Report().rank; j += 2) {
    EXPECT_EQ(kept.Energies()[j], kept.Energies()[j + 1]);
    EXPECT_EQ(kept.Occupations()[j], kept.Occupations()[j + 1]);
    for (std::size_t p = 0; p < n / 2; ++p) {
      const auto u = order.Span()[p], v = order.Span()[n / 2 + p];
      EXPECT_NEAR(std::abs(kept.Coefficients().At({u, j + 1}) +
                           std::conj(kept.Coefficients().At({v, j}))),
                  0, 2e-9);
      EXPECT_NEAR(std::abs(kept.Coefficients().At({v, j + 1}) -
                           std::conj(kept.Coefficients().At({u, j}))),
                  0, 2e-9);
    }
  }
  EXPECT_TRUE(
      std::is_sorted(released.Energies().begin(),
                     released.Energies().begin() + released.Report().rank));
  if constexpr (std::derived_from<General, RkbSCFOrbitals>) {
    EXPECT_LT(released.Energies()[released.Report().rank / 2 - 1],
              released.Energies()[released.Report().rank / 2]);
    for (std::size_t j = 0; j < released.Report().rank / 2; ++j) {
      EXPECT_EQ(released.Occupations()[j], 0);
    }
  }
  EXPECT_THROW(paired.LatestResult(), ArrayError);
  EXPECT_THROW(general.LatestResult(), ArrayError);
  const auto stability = source.Stability(full);
  EXPECT_EQ(stability.reference.Identity(), full.Identity());
  EXPECT_EQ(stability.step.stability.spatial_symmetry,
            SCFSpatialSymmetryDomain::kRelease);
  EXPECT_EQ(stability.step.stability.status,
            SCFStabilityStatus::kNoInstabilityFound);
  const auto preserved = source.Stability(kr);
  EXPECT_EQ(preserved.reference.Identity(), kr.Identity());
  EXPECT_EQ(preserved.step.stability.status,
            SCFStabilityStatus::kNoInstabilityFound);
  const auto dense = full.WithInitialGuess(released).Run();
  ASSERT_TRUE(dense.Report().converged);
  const auto oracle = full.Stability();
  EXPECT_NEAR(oracle.step.stability.root.value,
              stability.step.stability.root.value, 1e-8);
}

TEST(SCFPointGroup, ConstraintReleaseTransportsAllKramersCategories) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const DoubleGroupNativeTestH native{};
  const DoubleGroupDiracTestH dirac{};
  const auto check = [&]<PointGroup group>() {
    CheckDoubleGroupConstraintRelease<group, DoubleGroupNativeTestH, X2CHF>(
        mol, native);
    CheckDoubleGroupConstraintRelease<group, DoubleGroupDiracTestH, DHF<>>(
        mol, dirac);
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kC2v>();
}

TEST(SCFPointGroup, ConstraintReleaseFindsAndOptimizesHiddenSpinorInstability) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -1.25)
                       .Atom("H", 0, 0, 1.25)
                       .Basis("sto-3g", 1)
                       .MaxMemory(96)
                       .Build();
  const auto check = [&]<class H, class General>(const H& h) {
    KRHF from(mol);
    General to(mol);
    from.WithBackend(GtoBackend::kLibcint)
        .WithOptions(DoubleGroupPublicTestOptions())
        .WithInitialGuess(InitialGuessKind::kCore);
    to.WithBackend(GtoBackend::kLibcint)
        .WithOptions(DoubleGroupPublicTestOptions())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto source = Method<
        const H, KrWaveFunction,
        DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h, from);
    const auto target = Method<const H, GhfWaveFunction>::Bind(h, to);
    const auto reference = source.Run();
    ASSERT_TRUE(reference.Report().converged);
    const auto preserved = source.Stability();
    EXPECT_EQ(preserved.step.stability.status,
              SCFStabilityStatus::kNoInstabilityFound);
    const auto released = source.Stability(target);
    EXPECT_EQ(released.step.stability.status, SCFStabilityStatus::kUnstable);
    EXPECT_TRUE(released.step.accepted);
    EXPECT_LT(released.step.energy, reference.Report().energy);
    const auto optimized = source.StableOPT(target);
    EXPECT_TRUE(optimized.changed_method);
    ASSERT_TRUE(optimized.external_stability.has_value());
    EXPECT_EQ(optimized.external_stability->status,
              SCFStabilityStatus::kUnstable);
    EXPECT_EQ(optimized.external_stability->spatial_symmetry,
              SCFSpatialSymmetryDomain::kRelease);
    EXPECT_LT(optimized.result.Report().energy,
              reference.Report().energy - .01);
    EXPECT_EQ(optimized.result.Identity(), target.Identity());
    EXPECT_TRUE(optimized.result.PointGroupState().Empty());
    EXPECT_EQ(to.LatestResult().Density().StorageBegin(),
              optimized.result.Density().StorageBegin());
    EXPECT_EQ(from.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
    msg::println<0>("constraint-release energy {:.14f} -> {:.14f}",
                    reference.Report().energy,
                    optimized.result.Report().energy);
  };
  check.template operator()<DoubleGroupNativeTestH, X2CHF>(
      DoubleGroupNativeTestH{});
  check.template operator()<DoubleGroupDiracTestH, DHF<>>(
      DoubleGroupDiracTestH{});
}
}  // namespace autoqc

namespace autoqc {
TEST(SCFPointGroup,
     ConstraintReleaseRejectsIncompatibleInputsWithoutPublishing) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const DoubleGroupNativeTestH h{};
  KRHF from(mol);
  X2CHF to(mol);
  from.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  to.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto source = Method<
      const DoubleGroupNativeTestH, KrWaveFunction,
      DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h, from);
  const auto target =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction>::Bind(h, to);
  const auto reference = source.Run();
  const auto old = target.Run();
  const auto live = mol.ResourceOwner()->AvailableBytes();
  auto request = DoubleGroupSCFRequest{};
  request.matrix_tolerance = 1e-9;
  EXPECT_THROW(target.EmbedReference(source.WithSymmetry(request), reference),
               ArrayError);
  const auto constrained =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kCi>>::Bind(h, to);
  EXPECT_THROW(constrained.EmbedReference(source, reference), ArrayError);
  const auto other_h = Hamiltonian{
      OneBody<ElectronSpecies, X2C1e<X2COneBodyOptions{.uncontract = false}>>{},
      SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  const auto wrong_h =
      Method<const decltype(other_h), GhfWaveFunction>::Bind(other_h, to);
  EXPECT_THROW(wrong_h.EmbedReference(source, reference), ArrayError);
  EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), live);
  EXPECT_EQ(from.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
  EXPECT_EQ(to.LatestResult().Density().StorageBegin(),
            old.Density().StorageBegin());
  const auto tiny_mol = Mole::Create()
                            .Atom("H", 0, 0, -.7)
                            .Atom("H", 0, 0, .7)
                            .Bohr()
                            .Basis("sto-3g", 1)
                            .MaxMemory(1)
                            .Build();
  X2CHF tiny(tiny_mol);
  const auto tiny_bound =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction>::Bind(h, tiny);
  const auto owner = tiny_mol.ResourceOwner();
  auto held = AllocateSolverBuffer<std::byte>(tiny_mol.GetAllocator(),
                                              owner->AvailableBytes() - 512);
  const auto remaining = owner->AvailableBytes();
  EXPECT_THROW(tiny_bound.EmbedReference(source, reference), std::bad_alloc);
  EXPECT_EQ(owner->AvailableBytes(), remaining);
  EXPECT_THROW(tiny.LatestResult(), ArrayError);
  held = {};
  EXPECT_NO_THROW(tiny_bound.EmbedReference(source, reference));
  const auto wrong_mol = Mole::Create()
                             .Atom("H", 0, 0, -.8)
                             .Atom("H", 0, 0, .8)
                             .Bohr()
                             .Basis("sto-3g", 1)
                             .MaxMemory(16)
                             .Build();
  X2CHF wrong(wrong_mol);
  const auto wrong_geometry =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction>::Bind(h, wrong);
  EXPECT_THROW(wrong_geometry.EmbedReference(source, reference), ArrayError);
}

TEST(SCFPointGroup,
     ConstraintReleaseGeneralAndSharedBackendPreserveTheLastResult) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const DoubleGroupNativeTestH h{};
  X2CHF backend(mol);
  backend.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto source = Method<
      const DoubleGroupNativeTestH, GhfWaveFunction,
      DoubleGroupTestS<PointGroup::kC2, RequireTimeReversal>>::Bind(h, backend);
  const auto target =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction>::Bind(h, backend);
  const auto reference = source.Run();
  const auto released = target.EmbedReference(source, reference);
  CheckReleasedSCFReference(reference, released);
  const auto stable = source.StableOPT(target);
  EXPECT_FALSE(stable.changed_method);
  EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
  EXPECT_EQ(stable.result.Identity(), target.Identity());
  EXPECT_TRUE(stable.result.PointGroupState().Empty());
  SCFStableOPTOptions limited;
  limited.stability.eigen.nroots = 0;
  EXPECT_THROW(source.StableOPT(target, limited), ArrayError);
  EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
  const auto unitary =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2>>::Bind(h, backend);
  const auto no_tr = unitary.Run();
  EXPECT_FALSE(no_tr.PointGroupState().RequiresTimeReversal());
  const auto general = target.EmbedReference(unitary, no_tr);
  CheckReleasedSCFReference(no_tr, general);
}

#ifdef AUTOQC_USE_HDF5
TEST(SCFPointGroup,
     ConstraintReleaseOwnsItsReferenceAndRestartsWithoutOldConstraints) {
  const auto detached = [] {
    const auto mol = DoubleGroupPublicTestHydrogen();
    const DoubleGroupNativeTestH h{};
    KRHF source_backend(mol);
    X2CHF target_backend(mol);
    source_backend.WithOptions(DoubleGroupPublicTestOptions())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto source =
        Method<const DoubleGroupNativeTestH, KrWaveFunction,
               DoubleGroupTestS<PointGroup::kC2v,
                                RequireTimeReversal>>::Bind(h, source_backend);
    const auto target =
        Method<const DoubleGroupNativeTestH, GhfWaveFunction>::Bind(
            h, target_backend);
    return target.EmbedReference(source, source.Run());
  }();
  ASSERT_TRUE(detached.Report().converged);
  EXPECT_TRUE(detached.PointGroupState().Empty());
  X2CHF backend(detached.Molecule());
  backend.WithOptions(DoubleGroupPublicTestOptions());
  const DoubleGroupNativeTestH h{};
  const auto target =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction>::Bind(h, backend);
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    ScratchSession session(context, detached.Molecule().GetAllocator(),
                           AUTOQC_TEST_TMP_DIR, "constraint-release", "scf");
    const auto path =
        SaveSCFCheckpoint(session, detached, "released.chk", 1, 128);
    const auto read =
        LoadSCFOrbitals<std::complex<double>>(path.View(), 96, 128);
    EXPECT_TRUE(read.PointGroupState().Empty());
    const auto restart = LoadSCFCheckpoint(target, path.View(), 128, true);
    const auto resumed = target.WithRestart(restart).Run();
    EXPECT_NEAR(resumed.Report().energy, detached.Report().energy, 1e-10);
    EXPECT_EQ(resumed.Identity(), target.Identity());
    EXPECT_TRUE(resumed.PointGroupState().Empty());
    session.Remove(session.Register("released.chk", ScratchUse::kCheckpoint));
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
}
#endif
}  // namespace autoqc

namespace autoqc {
template <class T>
void CheckSubgroupReference(const SCFResult<T>& source,
                            const SCFResult<T>& target) {
  ASSERT_TRUE(target.Report().converged);
  EXPECT_EQ(source.Frame(), target.Frame());
  EXPECT_EQ(source.Report().energy, target.Report().energy);
  EXPECT_NE(source.Density().StorageBegin(), target.Density().StorageBegin());
  double error = 0, squared = 0, norm = 0, gram = 0;
  const auto n = target.Frame().dimension, rank = target.Report().rank;
  for (std::size_t h = 0; h < target.Channels(); ++h) {
    EXPECT_TRUE(std::ranges::equal(source.Density(h).Storage(),
                                   target.Density(h).Storage()));
    EXPECT_TRUE(
        std::ranges::equal(source.Fock(h).Storage(), target.Fock(h).Storage()));
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        T value{};
        for (std::size_t j = 0; j < rank; ++j) {
          value += target.Coefficients(h).At({p, j}) *
                   target.Occupations(h)[j] *
                   ArrayConjugate(target.Coefficients(h).At({q, j}));
        }
        const auto delta = std::abs(value - target.Density(h).At({p, q}));
        error = std::max(error, delta);
        squared += delta * delta;
        norm += std::norm(target.Density(h).At({p, q}));
      }
    }
    for (std::size_t i = 0; i < rank; ++i) {
      for (std::size_t j = 0; j < rank; ++j) {
        T value{};
        for (std::size_t p = 0; p < n; ++p) {
          for (std::size_t q = 0; q < n; ++q) {
            value += ArrayConjugate(target.Coefficients(h).At({p, i})) *
                     target.Overlap().At({p, q}) *
                     target.Coefficients(h).At({q, j});
          }
        }
        gram = std::max(gram, std::abs(value - T(i == j)));
      }
    }
  }
  EXPECT_LT(error, 1e-10);
  EXPECT_LT(gram, 1e-10);
  const auto state = target.PointGroupState();
  if (!state.Empty()) {
    const auto coefficients = [&](std::size_t h) {
      return target.Coefficients(h);
    };
    const auto occupation = [&](std::size_t h, std::size_t j) {
      return target.Occupations(h)[j];
    };
    using Verify = void (SCFPointGroupStateView::*)(
        const Mole&, const decltype(coefficients)&, const decltype(occupation)&,
        Allocator, std::size_t) const;
    const Verify verify = &SCFPointGroupStateView::template ValidateOrbitals<
        decltype(coefficients), decltype(occupation)>;
    (state.*verify)(target.Molecule(), coefficients, occupation,
                    target.Molecule().GetAllocator(), kMaxAllocation);
  }
  msg::println<0>(
      "subgroup parent={} target={} double={} tr={} n={} density_abs={:.17g} "
      "density_norm={:.17g} gram={:.17g} bytes={}",
      unsigned(source.PointGroupState().Group()),
      unsigned(state.Empty() ? PointGroup::kC1 : state.Group()),
      state.IsDoubleGroup(), state.RequiresTimeReversal(), n, error,
      std::sqrt(squared) / std::max(1., std::sqrt(norm)), gram, target.Bytes());
}

TEST(SCFPointGroup, SubgroupOrdinaryReferencesRetainThePhysicalState) {
  const PointGroupTestH h{};
  const auto check = [&]<class Backend>(int charge, int spin) {
    const auto mol = DoubleGroupPublicTestHydrogen(charge);
    Backend source_backend(mol);
    source_backend.WithSpin(spin)
        .WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
    using W = typename Backend::WaveFunctionType;
    const auto source = Method<
        const PointGroupTestH, W,
        SymmetrySpec<PointGroupTable<PointGroup::kD2h>>>::Bind(h,
                                                               source_backend);
    const auto reference = source.Run();
    ASSERT_TRUE(reference.Report().converged);
    const auto target = [&]<PointGroup group>() {
      Backend backend(mol);
      backend.WithSpin(spin)
          .WithInitialGuess(InitialGuessKind::kCore)
          .WithOptions(DoubleGroupPublicTestOptions());
      const auto bound =
          Method<const PointGroupTestH, W,
                 SymmetrySpec<PointGroupTable<group>>>::Bind(h, backend);
      const auto result = bound.EmbedReference(source, reference);
      EXPECT_EQ(result.Identity(), bound.Identity());
      if constexpr (group == PointGroup::kC1) {
        EXPECT_TRUE(result.PointGroupState().Empty());
      } else {
        EXPECT_EQ(result.PointGroupState().Group(), group);
      }
      CheckSubgroupReference(reference, result);
      if constexpr (group != PointGroup::kC1) {
        constexpr std::array<unsigned, 8> masks{1,   129, 9,   17,
                                                153, 15,  105, 255};
        const auto descend = [&]<PointGroup child>() {
          Backend child_backend(mol);
          child_backend.WithSpin(spin);
          const auto child_bound =
              Method<const PointGroupTestH, W,
                     SymmetrySpec<PointGroupTable<child>>>::Bind(h,
                                                                 child_backend);
          if constexpr ((masks[static_cast<unsigned>(child)] &
                         ~masks[static_cast<unsigned>(group)]) == 0) {
            const auto descendant = child_bound.EmbedReference(bound, result);
            CheckSubgroupReference(result, descendant);
          } else {
            EXPECT_THROW(child_bound.EmbedReference(bound, result), ArrayError);
          }
        };
        descend.template operator()<PointGroup::kC1>();
        descend.template operator()<PointGroup::kCi>();
        descend.template operator()<PointGroup::kC2>();
        descend.template operator()<PointGroup::kCs>();
        descend.template operator()<PointGroup::kC2h>();
        descend.template operator()<PointGroup::kC2v>();
        descend.template operator()<PointGroup::kD2>();
        descend.template operator()<PointGroup::kD2h>();
      }
      if constexpr (group == PointGroup::kC2) {
        const auto stability = source.Stability(bound);
        EXPECT_EQ(stability.reference.Identity(), bound.Identity());
        EXPECT_EQ(stability.step.stability.spatial_symmetry,
                  SCFSpatialSymmetryDomain::kPreserve);
      }
      EXPECT_THROW(backend.LatestResult(), ArrayError);
    };
    target.template operator()<PointGroup::kC1>();
    target.template operator()<PointGroup::kCi>();
    target.template operator()<PointGroup::kC2>();
    target.template operator()<PointGroup::kCs>();
    target.template operator()<PointGroup::kC2h>();
    target.template operator()<PointGroup::kC2v>();
    target.template operator()<PointGroup::kD2>();
    target.template operator()<PointGroup::kD2h>();
  };
  check.template operator()<RHF>(0, 0);
  check.template operator()<UHF>(1, 1);
  check.template operator()<ROHF>(1, 1);
}

template <class H, class General>
void CheckSpinorSubgroupReferences(
    const H& h, const Mole& mol = DoubleGroupPublicTestHydrogen()) {
  KRHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto source = Method<
      const H, KrWaveFunction,
      DoubleGroupTestS<PointGroup::kD2h, RequireTimeReversal>>::Bind(h,
                                                                     backend);
  const auto reference = source.Run();
  ASSERT_TRUE(reference.Report().converged);
  const auto check = [&]<PointGroup group>() {
    KRHF paired_backend(mol);
    General general_backend(mol);
    paired_backend.WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
    general_backend.WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
    const auto paired = Method<
        const H, KrWaveFunction,
        DoubleGroupTestS<group, RequireTimeReversal>>::Bind(h, paired_backend);
    const auto general =
        Method<const H, GhfWaveFunction, DoubleGroupTestS<group>>::Bind(
            h, general_backend);
    const auto kept = paired.EmbedReference(source, reference);
    const auto released = general.EmbedReference(source, reference);
    EXPECT_EQ(kept.Identity(), paired.Identity());
    EXPECT_EQ(released.Identity(), general.Identity());
    EXPECT_TRUE(kept.PointGroupState().RequiresTimeReversal());
    EXPECT_FALSE(released.PointGroupState().RequiresTimeReversal());
    CheckSubgroupReference(reference, kept);
    CheckSubgroupReference(reference, released);
    constexpr std::array<unsigned, 8> masks{1, 129, 9, 17, 153, 15, 105, 255};
    const auto descend = [&]<PointGroup child>() {
      General child_backend(mol);
      const auto child_bound =
          Method<const H, GhfWaveFunction, DoubleGroupTestS<child>>::Bind(
              h, child_backend);
      if constexpr ((masks[static_cast<unsigned>(child)] &
                     ~masks[static_cast<unsigned>(group)]) == 0) {
        const auto descendant = child_bound.EmbedReference(paired, kept);
        CheckSubgroupReference(kept, descendant);
      } else {
        EXPECT_THROW(child_bound.EmbedReference(paired, kept), ArrayError);
      }
    };
    descend.template operator()<PointGroup::kC1>();
    descend.template operator()<PointGroup::kCi>();
    descend.template operator()<PointGroup::kC2>();
    descend.template operator()<PointGroup::kCs>();
    descend.template operator()<PointGroup::kC2h>();
    descend.template operator()<PointGroup::kC2v>();
    descend.template operator()<PointGroup::kD2>();
    descend.template operator()<PointGroup::kD2h>();
    if constexpr (group == PointGroup::kC2) {
      const auto diagnosis = source.Stability(general);
      EXPECT_EQ(diagnosis.reference.Identity(), general.Identity());
      const auto dense = general.WithInitialGuess(released).Run();
      ASSERT_TRUE(dense.Report().converged);
      const auto oracle = general.Stability();
      EXPECT_NEAR(diagnosis.step.stability.root.value,
                  oracle.step.stability.root.value, 1e-8);
    }
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kCi>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kCs>();
  check.template operator()<PointGroup::kC2h>();
  check.template operator()<PointGroup::kC2v>();
  check.template operator()<PointGroup::kD2>();
  check.template operator()<PointGroup::kD2h>();
}
TEST(SCFPointGroup, SubgroupSpinorsTransportRowsParityAndKramersGauges) {
  CheckSpinorSubgroupReferences<DoubleGroupNativeTestH, X2CHF>(
      DoubleGroupNativeTestH{});
  CheckSpinorSubgroupReferences<DoubleGroupDiracTestH, DHF<>>(
      DoubleGroupDiracTestH{});
}
}  // namespace autoqc

namespace autoqc {
TEST(SCFPointGroup, SubgroupStableOPTBreaksTheParentAndKeepsTheWorkingGroup) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -1.25)
                       .Atom("H", 0, 0, 1.25)
                       .Basis("sto-3g", 1)
                       .MaxMemory(96)
                       .Build();
  const auto check = [&]<class H, class General>(const H& h) {
    KRHF from(mol);
    General to(mol);
    from.WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
    to.WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
    const auto source = Method<
        const H, KrWaveFunction,
        DoubleGroupTestS<PointGroup::kD2h, RequireTimeReversal>>::Bind(h, from);
    const auto target = Method<const H, GhfWaveFunction,
                               DoubleGroupTestS<PointGroup::kC2>>::Bind(h, to);
    const auto reference = source.Run();
    const auto kept = source.Stability();
    EXPECT_EQ(kept.step.stability.status,
              SCFStabilityStatus::kNoInstabilityFound);
    const auto released = source.Stability(target);
    EXPECT_EQ(released.step.stability.status, SCFStabilityStatus::kUnstable);
    EXPECT_EQ(released.reference.PointGroupState().Group(), PointGroup::kC2);
    const auto result = source.StableOPT(target);
    EXPECT_TRUE(result.changed_method);
    ASSERT_TRUE(result.external_stability.has_value());
    EXPECT_EQ(result.external_stability->status, SCFStabilityStatus::kUnstable);
    EXPECT_LT(result.result.Report().energy, reference.Report().energy - .01);
    EXPECT_EQ(result.result.Identity(), target.Identity());
    EXPECT_EQ(result.result.PointGroupState().Group(), PointGroup::kC2);
    EXPECT_FALSE(result.result.PointGroupState().RequiresTimeReversal());
    EXPECT_EQ(from.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
    EXPECT_EQ(to.LatestResult().Density().StorageBegin(),
              result.result.Density().StorageBegin());
#ifdef AUTOQC_USE_HDF5
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchSession session(context, mol.GetAllocator(), AUTOQC_TEST_TMP_DIR,
                             "subgroup-opt", "scf");
      const auto path =
          SaveSCFCheckpoint(session, result.result, "accepted.chk", 1, 128);
      EXPECT_THROW(LoadSCFCheckpoint(source, path.View(), 128, true),
                   ArrayError);
      const auto restart = LoadSCFCheckpoint(target, path.View(), 128, true);
      const auto resumed = target.WithRestart(restart).Run();
      EXPECT_EQ(resumed.Identity(), target.Identity());
      EXPECT_EQ(resumed.PointGroupState().Group(), PointGroup::kC2);
      EXPECT_NEAR(resumed.Report().energy, result.result.Report().energy,
                  1e-10);
      session.Remove(session.Register("accepted.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
#endif
    msg::println<0>("subgroup optimized rkb={} energy {:.14f} -> {:.14f}",
                    result.result.Frame().layout == AOFrameLayout::kRkb,
                    reference.Report().energy, result.result.Report().energy);
  };
  check.template operator()<DoubleGroupNativeTestH, X2CHF>(
      DoubleGroupNativeTestH{});
  check.template operator()<DoubleGroupDiracTestH, DHF<>>(
      DoubleGroupDiracTestH{});
}
}  // namespace autoqc

namespace autoqc {
TEST(SCFPointGroup,
     SubgroupRejectsStrongerConstraintsAndPreservesResourceOwnership) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const DoubleGroupNativeTestH h{};
  KRHF paired(mol);
  X2CHF general(mol);
  paired.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  general.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto source = Method<
      const DoubleGroupNativeTestH, KrWaveFunction,
      DoubleGroupTestS<PointGroup::kD2h, RequireTimeReversal>>::Bind(h, paired);
  const auto target =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2>>::Bind(h, general);
  const auto reference = source.Run();
  const auto before = target.Run();
  const auto capacity = mol.ResourceOwner()->AvailableBytes();
  DoubleGroupSCFRequest origin;
  origin.origin[0] = .001;
  EXPECT_THROW(target.WithSymmetry(origin).EmbedReference(source, reference),
               ArrayError);
  origin.origin = {0, 0, 2};
  const auto shifted =
      target.WithSymmetry(origin).EmbedReference(source, reference);
  CheckSubgroupReference(reference, shifted);
  const auto shifted_capacity = mol.ResourceOwner()->AvailableBytes();
  DoubleGroupSCFRequest wrong_occupation;
  wrong_occupation.occupations.emplace();
  wrong_occupation.occupations->fill(0);
  const auto kept_tr = Method<
      const DoubleGroupNativeTestH, GhfWaveFunction,
      DoubleGroupTestS<PointGroup::kC2, RequireTimeReversal>>::Bind(h, general);
  EXPECT_THROW(
      kept_tr.WithSymmetry(wrong_occupation).EmbedReference(source, reference),
      ArrayError);
  EXPECT_THROW(kept_tr.EmbedReference(target, before), ArrayError);
  SCFStabilityOptions release;
  release.spatial_symmetry = SCFSpatialSymmetryDomain::kRelease;
  EXPECT_THROW(source.Stability(target, release), ArrayError);
  EXPECT_EQ(general.LatestResult().Density().StorageBegin(),
            before.Density().StorageBegin());
  EXPECT_EQ(paired.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
  // Only the successful shifted result remains live after failed preparations.
  EXPECT_LT(mol.ResourceOwner()->AvailableBytes(), capacity);
  EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), shifted_capacity);
  const auto tiny_mol = Mole::Create()
                            .Atom("H", 0, 0, -.7)
                            .Atom("H", 0, 0, .7)
                            .Bohr()
                            .Basis("sto-3g", 1)
                            .MaxMemory(1)
                            .Build();
  X2CHF tiny(tiny_mol);
  const auto tiny_bound =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2>>::Bind(h, tiny);
  const auto owner = tiny_mol.ResourceOwner();
  auto held = AllocateSolverBuffer<std::byte>(tiny_mol.GetAllocator(),
                                              owner->AvailableBytes() - 256);
  EXPECT_THROW(tiny_bound.EmbedReference(source, reference), ArrayError);
  EXPECT_EQ(owner->AvailableBytes(), 256U);
  EXPECT_THROW(tiny.LatestResult(), ArrayError);
  held = {};
  EXPECT_NO_THROW(tiny_bound.EmbedReference(source, reference));
  const auto shared = Method<
      const DoubleGroupNativeTestH, KrWaveFunction,
      DoubleGroupTestS<PointGroup::kC2, RequireTimeReversal>>::Bind(h, paired);
  const auto stable = source.StableOPT(shared);
  EXPECT_FALSE(stable.changed_method);
  EXPECT_EQ(paired.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
  EXPECT_EQ(stable.result.PointGroupState().Group(), PointGroup::kC2);
  auto bad = SCFStableOPTOptions{};
  bad.stability.eigen.nroots = 0;
  EXPECT_THROW(source.StableOPT(shared, bad), ArrayError);
  EXPECT_EQ(paired.LatestResult().Density().StorageBegin(),
            reference.Density().StorageBegin());
}

#ifdef AUTOQC_USE_HDF5
TEST(SCFPointGroup, SubgroupCheckpointRetainsItsNewGaugeAndOutlivesItsInputs) {
  const auto detached = [] {
    const auto mol = DoubleGroupPublicTestHydrogen();
    const DoubleGroupNativeTestH h{};
    KRHF backend(mol);
    X2CHF general(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
    const auto source = Method<
        const DoubleGroupNativeTestH, KrWaveFunction,
        DoubleGroupTestS<PointGroup::kD2h, RequireTimeReversal>>::Bind(h,
                                                                       backend);
    const auto target =
        Method<const DoubleGroupNativeTestH, GhfWaveFunction,
               DoubleGroupTestS<PointGroup::kC2>>::Bind(h, general);
    return target.EmbedReference(source, source.Run());
  }();
  const DoubleGroupNativeTestH h{};
  X2CHF backend(detached.Molecule());
  backend.WithOptions(DoubleGroupPublicTestOptions());
  const auto target =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2>>::Bind(h, backend);
  const auto wrong =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kD2h>>::Bind(h, backend);
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    ScratchSession session(context, detached.Molecule().GetAllocator(),
                           AUTOQC_TEST_TMP_DIR, "subgroup", "scf");
    const auto path =
        SaveSCFCheckpoint(session, detached, "subgroup.chk", 1, 128);
    EXPECT_THROW(LoadSCFCheckpoint(wrong, path.View(), 128, true), ArrayError);
    const auto restart = LoadSCFCheckpoint(target, path.View(), 128, true);
    const auto result = target.WithRestart(restart).Run();
    EXPECT_EQ(result.Identity(), detached.Identity());
    EXPECT_EQ(result.PointGroupState().Group(), PointGroup::kC2);
    EXPECT_NEAR(result.Report().energy, detached.Report().energy, 1e-10);
    session.Remove(session.Register("subgroup.chk", ScratchUse::kCheckpoint));
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
}
#endif
}  // namespace autoqc

namespace autoqc {
TEST(SCFPointGroup,
     SubgroupAngularAndOddUnitaryReferencesKeepTheirActualDomains) {
  const auto atom = Mole::Create()
                        .Atom("Be", 0, 0, 0)
                        .Bohr()
                        .Basis("sto-3g", 1)
                        .MaxMemory(96)
                        .Build();
  CheckSpinorSubgroupReferences<DoubleGroupNativeTestH, X2CHF>(
      DoubleGroupNativeTestH{}, atom);
  CheckSpinorSubgroupReferences<DoubleGroupDiracTestH, DHF<>>(
      DoubleGroupDiracTestH{}, atom);
  const auto mol = DoubleGroupPublicTestHydrogen(1);
  const DoubleGroupNativeTestH h{};
  X2CHF from(mol), to(mol);
  from.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto source = Method<const DoubleGroupNativeTestH, GhfWaveFunction,
                             DoubleGroupTestS<PointGroup::kC2>>::Bind(h, from);
  const auto target = Method<const DoubleGroupNativeTestH, GhfWaveFunction,
                             DoubleGroupTestS<PointGroup::kC1>>::Bind(h, to);
  const auto reference = source.Run();
  ASSERT_TRUE(reference.Report().converged);
  const auto result = target.EmbedReference(source, reference);
  CheckSubgroupReference(reference, result);
  EXPECT_FALSE(result.PointGroupState().RequiresTimeReversal());
  double electrons = 0;
  for (auto value : result.Occupations()) {
    electrons += value;
  }
  EXPECT_EQ(electrons, 1);
  const auto paired =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC1, RequireTimeReversal>>::Bind(h,
                                                                           to);
  EXPECT_THROW(paired.EmbedReference(source, reference), ArrayError);
}
}  // namespace autoqc

namespace autoqc {
template <class Response>
struct ResponseDomainDeclaredResponse {
  Response& response;
  SCFResponseKind kind;
  SCFResponseKind ResponseKind() const {
    return kind;
  }
  template <class... Args>
  void operator()(Args&&... args) const {
    response(std::forward<Args>(args)...);
  }
};

TEST(SCFPointGroup, ResponseDomainFullDiracUsesActualSeaCoordinates) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const auto check = [&]<DiracInteraction interaction>() {
    constexpr auto physical = DiracOptions{.interaction = interaction};
    const auto h = MakeDiracElectronicHamiltonian<physical>();
    using H = std::remove_cv_t<decltype(h)>;
    DHF<physical> backend(mol);
    backend.WithOptions(DoubleGroupPublicTestOptions())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto bound = Method<const H, GhfWaveFunction>::Bind(h, backend);
    const auto reference = bound.Run();
    ASSERT_TRUE(reference.Report().converged);
    BudgetAllocator budget(mol.GetAllocator());
    const auto before = budget.Stats();
    EXPECT_THROW((SCFResponseWorkspace<std::complex<double>>(
                     reference, backend, SCFOrbitalDomain::kDiracStationarity,
                     budget.GetAllocator(), 0)),
                 ArrayError);
    EXPECT_EQ(budget.Stats().allocations, before.allocations);
    {
      SCFResponseWorkspace<std::complex<double>> point(
          reference, backend, SCFOrbitalDomain::kDiracStationarity,
          budget.GetAllocator());
      EXPECT_EQ(point.Bytes(),
                sizeof(point) + budget.Stats().live_bytes - before.live_bytes);
      EXPECT_FALSE(point.AllowsMinimumSearch());
    }
    EXPECT_EQ(budget.Stats().live_bytes, before.live_bytes);
    const auto frozen = bound.Stability();
    ASSERT_TRUE(frozen.step.stability.mode_valid);
    EXPECT_EQ(frozen.step.stability.domain.orbitals,
              SCFOrbitalDomain::kFrozenElectronic);
    EXPECT_EQ(frozen.step.stability.domain.active_orbitals, 4U);
    EXPECT_EQ(frozen.step.stability.domain.real_coordinates, 8U);
    EXPECT_EQ(frozen.step.stability.domain.stationarity,
              SCFStationarityClass::kEnergyMinimum);
    EXPECT_EQ(frozen.step.stability.domain.response,
              SCFResponseKind::kExactEnergyHessian);
    SCFStabilityOptions options;
    options.orbitals = SCFOrbitalDomain::kDiracStationarity;
    const auto full = bound.Stability(options);
    const auto& report = full.step.stability;
    ASSERT_TRUE(report.mode_valid);
    EXPECT_EQ(report.status, SCFStabilityStatus::kDiracSaddle);
    EXPECT_EQ(report.domain.real_coordinates, 24U);
    EXPECT_EQ(report.domain.active_orbitals, 8U);
    EXPECT_EQ(report.domain.stationarity, SCFStationarityClass::kDiracMinimax);
    EXPECT_EQ(report.domain.electronic_frame,
              frozen.step.stability.domain.electronic_frame);
    EXPECT_LT(report.root.value, -10000);
    EXPECT_GT(report.dirac_sea_weight, .99);
    WithSCFStability(
        bound, reference,
        [&](auto& point, auto& work, auto& response, auto initial, auto mode) {
          auto memory = AllocateSolverBuffer<std::complex<double>>(
              mol.GetAllocator(),
              reference.Frame().dimension * reference.Frame().dimension);
          std::ranges::fill(memory.Span(), std::complex<double>(19));
          const NDArray<std::complex<double>, 3> c(
              memory.Span(),
              {1, reference.Frame().dimension, reference.Frame().dimension});
          bool evaluated = false;
          EXPECT_THROW(work.DescendInto(point, response, initial, mode, c,
                                        reference.Report().VariationalEnergy(),
                                        [&](auto) {
                                          evaluated = true;
                                          return 0.;
                                        }),
                       ArrayError);
          EXPECT_FALSE(evaluated);
          EXPECT_TRUE(std::ranges::all_of(memory.Span(),
                                          [](auto v) { return v == 19.; }));
        },
        options, mol.ResourceOwner()->AvailableBytes());
    EXPECT_FALSE(full.step.accepted);
    EXPECT_EQ(full.step.evaluations, 0U);
    EXPECT_TRUE(
        std::ranges::equal(full.density.Span(), reference.Density().Storage()));
    EXPECT_TRUE(std::ranges::equal(full.coefficients.Span(),
                                   reference.Coefficients().Storage()));
    EXPECT_EQ(backend.LatestResult().Coefficients().StorageBegin(),
              reference.Coefficients().StorageBegin());
    SCFStableOPTOptions optimization;
    optimization.stability = options;
    EXPECT_THROW(bound.StableOPT(optimization), ArrayError);
    EXPECT_EQ(backend.LatestResult().Coefficients().StorageBegin(),
              reference.Coefficients().StorageBegin());
    msg::println(
        "ResponseDomain interaction={} frozen={} full={} sea={:.12g} "
        "curvature={:.12g}",
        static_cast<int>(interaction),
        frozen.step.stability.domain.real_coordinates,
        report.domain.real_coordinates, report.dirac_sea_weight,
        report.root.value);
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
}

TEST(SCFPointGroup, ResponseDomainDerivativeKindAndLeaseAreEnforced) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  RHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore);
  const PointGroupTestH h{};
  const auto bound =
      Method<const PointGroupTestH, RhfWaveFunction>::Bind(h, backend);
  const auto reference = bound.Run();
  ASSERT_TRUE(reference.Report().converged);
  WithSCFStability(
      bound, reference,
      [&](auto& physical, auto& work, auto& response, auto initial, auto mode) {
        using Response = std::remove_reference_t<decltype(response)>;
        EXPECT_EQ(SCFResponseKindOf(response),
                  SCFResponseKind::kExactEnergyHessian);
        ResponseDomainDeclaredResponse<Response> declared{
            response, SCFResponseKind::kApproximateHessian};
        auto report = work.AnalyzeInto(physical, declared, initial, mode);
        ASSERT_TRUE(report.mode_valid);
        EXPECT_EQ(report.status, SCFStabilityStatus::kInconclusive);
        EXPECT_EQ(report.domain.response, SCFResponseKind::kApproximateHessian);
        declared.kind = SCFResponseKind::kFixedPointJacobian;
        std::ranges::fill(mode.Storage(), 17.);
        EXPECT_THROW(work.AnalyzeInto(physical, declared, initial, mode),
                     ArrayError);
        EXPECT_TRUE(std::ranges::all_of(mode.Storage(),
                                        [](auto v) { return v == 17.; }));
        declared.kind = SCFResponseKind::kExactEnergyHessian;
        auto memory = AllocateSolverBuffer<double>(mol.GetAllocator(),
                                                   physical.Coordinates());
        const NDArray<double, 1> direction(memory.Span(),
                                           {physical.Coordinates()});
        std::ranges::fill(direction.Storage(), .1);
        {
          const auto action = physical.Linearize(declared);
          EXPECT_EQ(action.ResponseKind(),
                    SCFResponseKind::kExactEnergyHessian);
          EXPECT_THROW(physical.Rebase(reference), ArrayError);
          declared.kind = SCFResponseKind::kFixedPointJacobian;
          EXPECT_THROW(action(direction.AsConst(), mode), ArrayError);
          EXPECT_TRUE(std::ranges::all_of(mode.Storage(),
                                          [](auto v) { return v == 17.; }));
        }
        physical.Rebase(reference);
      },
      SCFStabilityOptions{}, mol.ResourceOwner()->AvailableBytes());
  SCFStabilityOptions invalid;
  invalid.orbitals = SCFOrbitalDomain::kDiracStationarity;
  EXPECT_THROW(bound.Stability(invalid), ArrayError);
}
}  // namespace autoqc
namespace autoqc {
template <class Bound>
void CheckResponseDomainDifferences(
    const Bound& bound, const SCFResult<std::complex<double>>& reference,
    DiracInteraction interaction,
    SCFOrbitalDomain domain = SCFOrbitalDomain::kDiracStationarity) {
  using T = std::complex<double>;
  const auto& mol = reference.Molecule();
  SCFStabilityOptions options;
  options.orbitals = domain;
  WithSCFPhysicalResponse(
      bound, reference,
      [&](auto& point, auto& response, std::size_t) {
        using Chart =
            typename std::remove_cvref_t<decltype(point)>::OrbitalChart;
        const auto n = reference.Frame().dimension;
        const auto size = point.Coordinates();
        ASSERT_GT(size, 0U);
        BudgetAllocator budget(mol.GetAllocator());
        auto matrices =
            AllocateSolverBuffer<T>(budget.GetAllocator(), 3 * n * n);
        auto vectors = AllocateSolverBuffer<T>(budget.GetAllocator(), 8 * size);
        const NDArray<T, 3> c(matrices.Span().first(n * n), {1, n, n});
        const NDArray<T, 3> d(matrices.Span().subspan(n * n, n * n), {1, n, n});
        const NDArray<T, 3> f(matrices.Span().subspan(2 * n * n), {1, n, n});
        const auto vector = [&](std::size_t i) {
          return NDArray<T, 1>(vectors.Span().subspan(i * size, size), {size});
        };
        const auto evaluate = [&](auto x, auto g) {
          point.RotateInto(x, c);
          for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = 0; q < n; ++q) {
              T value{};
              for (std::size_t i = 0; i < n; ++i) {
                value += reference.Occupations()[i] * c.At({0, p, i}) *
                         std::conj(c.At({0, q, i}));
              }
              d.At({0, p, q}) = value;
            }
          }
          response(reference.Frame(), d.AsConst(), f);
          double energy = NuclearRepulsion(mol.View());
          for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = 0; q < n; ++q) {
              f.At({0, p, q}) += reference.Hcore().At({p, q});
              energy +=
                  .5 *
                  std::real(d.At({0, q, p}) *
                            (reference.Hcore().At({p, q}) + f.At({0, p, q})));
            }
          }
          point.GradientAtInto(reference.Frame(), x, f.AsConst(), g);
          return energy;
        };
        const auto allocations = budget.Stats().allocations;
        const auto resources = AcquireDefaultResources();
        const auto upstream_allocations = resources->Stats().allocations;
        NDArraySpace<T, double> space(size);
        for (int kind = 0; kind < (kSCFRealCoordinates<Chart> ? 1 : 3);
             ++kind) {
          for (std::size_t i = 0; i < size; ++i) {
            const auto real = std::sin(static_cast<double>(i + 1));
            const auto imag = std::cos(static_cast<double>(i + 2));
            vector(0).At({i}) = kind == 0   ? T(real)
                                : kind == 1 ? T(0, imag)
                                            : T(real, imag);
            vector(1).At({i}) = T(std::cos(static_cast<double>(i + 1)),
                                  kSCFRealCoordinates<Chart>
                                      ? 0
                                      : std::sin(static_cast<double>(i + 2)));
          }
          CopyInto(vector(0), vector(0), T(1 / space.Norm(vector(0))));
          CopyInto(vector(1), vector(1), T(1 / space.Norm(vector(1))));
          point.ApplyInto(vector(0).AsConst(), vector(2), response);
          point.ApplyInto(vector(1).AsConst(), vector(3), response);
          EXPECT_NEAR(space.Dotc(vector(0), vector(3)),
                      space.Dotc(vector(1), vector(2)), 1e-8);
          std::ranges::fill(vector(4).Storage(), T{});
          const auto energy0 = evaluate(vector(4).AsConst(), vector(7));
          const auto gradient0 = space.Dotc(vector(0), vector(7));
          const auto curvature = space.Dotc(vector(0), vector(2));
          for (double h : {1e-5, 5e-6, 2.5e-6}) {
            CopyInto(vector(0), vector(4), T(h));
            const auto plus = evaluate(vector(4).AsConst(), vector(5));
            CopyInto(vector(0), vector(4), T(-h));
            const auto minus = evaluate(vector(4).AsConst(), vector(6));
            double error = 0, sum = 0, norm = 0;
            for (std::size_t i = 0; i < size; ++i) {
              const auto exact = vector(2).At({i});
              const auto diff =
                  (vector(5).At({i}) - vector(6).At({i})) / (2 * h) - exact;
              error = std::max(error, std::abs(diff));
              sum += std::norm(diff);
              norm += std::norm(exact);
            }
            EXPECT_LT(error, 2e-3);
            EXPECT_LT(std::sqrt(sum / std::max(1., norm)), 2e-7);
            EXPECT_NEAR((plus - minus) / (2 * h), gradient0, 1e-7);
            EXPECT_NEAR((plus + minus - 2 * energy0) / (h * h), curvature, .05);
            msg::println(
                "ResponseDifference interaction={} group={} coordinates={} "
                "kind={} h={} abs={:.12g} norm={:.12g} "
                "energy_curvature_error={:.12g}",
                static_cast<int>(interaction),
                reference.Report().point_group.convention, size, kind, h, error,
                std::sqrt(sum / std::max(1., norm)),
                std::abs((plus + minus - 2 * energy0) / (h * h) - curvature));
          }
        }
        EXPECT_EQ(budget.Stats().allocations, allocations);
        EXPECT_EQ(resources->Stats().allocations, upstream_allocations);
      },
      options, mol.ResourceOwner()->AvailableBytes());
}

TEST(SCFPointGroup, ResponseDomainDiracFiniteDifferencesAndDoubleGroup) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const auto check = [&]<DiracInteraction interaction>() {
    constexpr auto physical = DiracOptions{.interaction = interaction};
    const auto h = MakeDiracElectronicHamiltonian<physical>();
    using H = std::remove_cv_t<decltype(h)>;
    DHF<physical> backend(mol);
    backend.WithOptions(DoubleGroupPublicTestOptions())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto bound = Method<const H, GhfWaveFunction>::Bind(h, backend);
    const auto reference = bound.Run();
    ASSERT_TRUE(reference.Report().converged);
    CheckResponseDomainDifferences(bound, reference, interaction);
    const auto paired = Method<
        const H, GhfWaveFunction,
        DoubleGroupTestS<PointGroup::kC2, RequireTimeReversal>>::Bind(h,
                                                                      backend);
    const auto selected = paired.Run();
    ASSERT_TRUE(selected.Report().converged);
    CheckResponseDomainDifferences(paired, selected, interaction);
    const auto real = Method<
        const H, GhfWaveFunction,
        DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                       backend);
    const auto selected_real = real.Run();
    ASSERT_TRUE(selected_real.Report().converged);
    CheckResponseDomainDifferences(real, selected_real, interaction);
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
}
}  // namespace autoqc
namespace autoqc {
TEST(SCFPointGroup, ResponseDomainReportsActualSelectedConstraints) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const PointGroupTestH h;
  const auto spatial = [&]<class Backend>() {
    Backend backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore);
    using W = typename Backend::WaveFunctionType;
    const auto bound = Method<const PointGroupTestH, W>::Bind(h, backend);
    ASSERT_TRUE(bound.Run().Report().converged);
    const auto result = bound.Stability();
    const auto& domain = result.step.stability.domain;
    EXPECT_TRUE(domain.constraints_verified);
    EXPECT_EQ(domain.allow_spin_breaking, (std::same_as<Backend, UHF>));
    EXPECT_EQ(
        domain.allow_time_reversal_breaking,
        (std::same_as<Backend, UHF> || std::same_as<Backend, ComplexRHF>));
    EXPECT_EQ(domain.allow_spatial_breaking, true);
    EXPECT_FALSE(domain.within_selected_symmetry);
    EXPECT_EQ(domain.response, SCFResponseKind::kExactEnergyHessian);
    EXPECT_EQ(domain.stationarity, SCFStationarityClass::kEnergyMinimum);
  };
  spatial.template operator()<RHF>();
  spatial.template operator()<ComplexRHF>();
  spatial.template operator()<UHF>();
  spatial.template operator()<ROHF>();
  const DoubleGroupDiracTestH dirac;
  KRHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto bound = Method<
      const DoubleGroupDiracTestH, KrWaveFunction,
      DoubleGroupTestS<PointGroup::kC2, RequireTimeReversal>>::Bind(dirac,
                                                                    backend);
  const auto reference = bound.Run();
  ASSERT_TRUE(reference.Report().converged);
  SCFStabilityOptions options;
  options.orbitals = SCFOrbitalDomain::kDiracStationarity;
  const auto full = bound.Stability(options);
  const auto& domain = full.step.stability.domain;
  EXPECT_TRUE(full.step.stability.mode_valid);
  EXPECT_EQ(full.step.stability.status, SCFStabilityStatus::kDiracSaddle);
  EXPECT_FALSE(domain.allow_time_reversal_breaking);
  EXPECT_TRUE(domain.within_selected_symmetry);
  EXPECT_FALSE(domain.allow_spatial_breaking);
  EXPECT_EQ(domain.source_group_convention,
            reference.Report().point_group.convention);
  EXPECT_EQ(domain.working_group_convention, domain.source_group_convention);
  EXPECT_LT(domain.real_coordinates, 24U);
  EXPECT_GT(domain.real_coordinates, 0U);
  DHF<> target_backend(mol);
  const auto target =
      Method<const DoubleGroupDiracTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC1>>::Bind(dirac, target_backend);
  const auto released = bound.Stability(target, options);
  const auto& release = released.step.stability.domain;
  EXPECT_EQ(release.source_group_convention, domain.source_group_convention);
  EXPECT_NE(release.working_group_convention, release.source_group_convention);
  EXPECT_TRUE(release.within_selected_symmetry);
  EXPECT_TRUE(release.allow_spatial_breaking);
  EXPECT_TRUE(release.allow_time_reversal_breaking);
  EXPECT_EQ(release.real_coordinates, 24U);
  DHF<DiracOptions{.with_ssss = false}> corrected(mol);
  corrected.WithInitialGuess(InitialGuessKind::kCore).WithVisscherCorrection();
  const auto corrected_reference = corrected.Run();
  ASSERT_TRUE(corrected_reference.Report().converged);
  ASSERT_TRUE(corrected_reference.Report().energy_corrected);
  const auto corrected_diagnostic = corrected.Stability();
  EXPECT_TRUE(
      corrected_diagnostic.step.stability.domain.excludes_post_correction);
  const DoubleGroupNativeTestH native;
  X2CHF native_backend(mol);
  native_backend.WithInitialGuess(InitialGuessKind::kCore);
  const auto native_bound =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction>::Bind(
          native, native_backend);
  ASSERT_TRUE(native_bound.Run().Report().converged);
  EXPECT_THROW(native_bound.Stability(options), ArrayError);
}
}  // namespace autoqc

namespace autoqc {
template <class Bound>
void CheckDoubleGroupKDIISRun(
    const Bound& bound,
    const SCFResult<std::complex<double>>* reference = nullptr) {
  const auto dense = bound.Run();
  ASSERT_TRUE(dense.Report().converged);
  const auto optimized = bound.RunWithOptimizer(SCFKDIIS{});
  CheckDoubleGroupPublicResult(optimized, reference ? *reference : dense,
                               "KDIIS");
  EXPECT_NEAR(optimized.Report().energy, dense.Report().energy, 1e-10);
  EXPECT_GT(optimized.Report().kdiis_steps, 0U);
  EXPECT_GT(optimized.Report().kdiis_gradient_norm, 0);
  msg::println(
      "KDIIS group={} rkb={} tr={} steps={} fallback={} calls={} iterations={} "
      "bytes={}",
      unsigned(optimized.PointGroupState().Group()),
      optimized.Frame().layout == AOFrameLayout::kRkb,
      optimized.PointGroupState().RequiresTimeReversal(),
      optimized.Report().kdiis_steps, optimized.Report().kdiis_fallbacks,
      optimized.Report().exact_fock_calls, optimized.Report().iterations,
      optimized.Bytes());
}

TEST(SCFPointGroup, DoubleGroupKDIISNativeUsesMultipletAndKramersCoordinates) {
  const auto mol = PointGroupWater();
  const DoubleGroupNativeTestH h;
  X2CHF general(mol);
  general.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto reference =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction>::Bind(h, general)
          .Run();
  const auto unpaired =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2v>>::Bind(h, general);
  CheckDoubleGroupKDIISRun(unpaired, &reference);
  const auto paired = Method<
      const DoubleGroupNativeTestH, GhfWaveFunction,
      DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                     general);
  CheckDoubleGroupKDIISRun(paired, &reference);
  KRHF kr(mol);
  kr.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto restricted =
      Method<const DoubleGroupNativeTestH, KrWaveFunction,
             DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                            kr);
  CheckDoubleGroupKDIISRun(restricted, &reference);
}

TEST(SCFPointGroup, DoubleGroupKDIISPhysicalDiracInteractions) {
  const auto mol = PointGroupWater();
  const auto check = [&]<DiracInteraction interaction>() {
    constexpr auto physical = DiracOptions{.interaction = interaction};
    const auto h = MakeDiracElectronicHamiltonian<physical>();
    using H = std::remove_cv_t<decltype(h)>;
    DHF<physical> backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
    const auto reference =
        Method<const H, GhfWaveFunction>::Bind(h, backend).Run();
    const auto bound = Method<
        const H, GhfWaveFunction,
        DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                       backend);
    CheckDoubleGroupKDIISRun(bound, &reference);
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
}
}  // namespace autoqc
namespace autoqc {
struct KDIISMetadataAllocatorForTest {
  Allocator parent;
  std::size_t occupation_bytes;
  void* occupations = nullptr;
  Allocator GetAllocator() {
    static const Allocator::VTable kTable{
        [](void* context, std::size_t bytes,
           std::size_t alignment) noexcept -> void* {
          auto& self = *static_cast<KDIISMetadataAllocatorForTest*>(context);
          auto memory = self.parent.AllocBytes(bytes, alignment);
          if (!memory) {
            return nullptr;
          }
          auto* pointer = memory.Value().data();
          if (bytes == self.occupation_bytes && !self.occupations) {
            self.occupations = pointer;
          }
          return pointer;
        },
        [](void*, void*, std::size_t, std::size_t, std::size_t) noexcept {
          return false;
        },
        [](void*, void*, std::size_t, std::size_t,
           std::size_t) noexcept -> void* { return nullptr; },
        [](void* context, void* pointer, std::size_t bytes,
           std::size_t alignment) noexcept {
          auto& self = *static_cast<KDIISMetadataAllocatorForTest*>(context);
          self.parent.FreeBytes({static_cast<std::byte*>(pointer), bytes},
                                alignment);
        }};
    return {this, kTable};
  }
};

template <class G, class Antiunitary>
struct KDIISDomainOrbitalsForTest : SCFIndependentOrbitals {
  using OrbitalChart = SCFMultipletOrbitalChart<G, Antiunitary>;
  std::span<const SymmetryBasisLabel> labels;
  std::span<const std::uint8_t> active;
  std::size_t rank;
  std::span<const SymmetryBasisLabel> SymmetryLabels(std::size_t) const {
    return labels.first(rank);
  }
  bool SOSCFActive(std::size_t r, std::size_t i) const {
    ArrayRequire(r == rank, ArrayErrorCode::kShape);
    return i < rank && active[i];
  }
};

template <PointGroup group, class Antiunitary = RequireTimeReversal>
void CheckDoubleGroupKDIISGeometry(bool frozen, bool truncate = false) {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<group>;
  using Chart = SCFMultipletOrbitalChart<G, Antiunitary>;
  constexpr bool paired = std::same_as<Antiunitary, RequireTimeReversal>;
  constexpr std::size_t n = [] {
    std::size_t count = 0;
    for (std::uint16_t g = G::kBaseOrder; g < G::kIrrepCount; ++g) {
      count += 8 * G::Dimension(g);
    }
    return count;
  }();
  const auto rank = truncate ? n - 2 : n;
  std::array<SymmetryBasisLabel, n> labels{};
  std::array<std::size_t, G::kIrrepCount + 1> first{};
  std::array<std::size_t, G::kOrder * n> maps{};
  std::array<std::uint8_t, G::kOrder * n> phases{};
  std::array<std::size_t, n> partners{};
  std::array<std::uint8_t, n> signs{}, active{};
  PrepareJointSymmetryTestFrame<G, n, 8>(labels, first, maps, phases, partners,
                                         signs);
  const std::array<C, 4> quarter{1., C(0, 1), -1., C(0, -1)};
  std::array<double, n> weights{}, energies{}, occ{}, spectrum{};
  std::array<C, n * n> s{}, h0{}, h{}, c{}, d{}, f{}, effective{}, generator{},
      eigenvectors{}, expected{}, trial{};
  for (std::size_t p = 0; p < n; ++p) {
    const auto copy = labels[p].copy;
    const auto family = G::Dimension(labels[p].irrep) == 1 &&
                                G::Dual(labels[p].irrep) == labels[p].irrep
                            ? copy / 2
                            : copy;
    active[p] = p < rank && (!frozen || family % 2 == 1);
    occ[p] = p < rank && active[p] && copy < (frozen ? 4 : 2);
    weights[p] = 1 + .1 * std::min(copy, labels[partners[p]].copy);
    s[p * n + p] = weights[p];
    c[p * n + p] = p < rank ? 1 / std::sqrt(weights[p]) : 0;
    for (std::size_t q = 0; q < n; ++q) {
      if (labels[p].irrep == labels[q].irrep &&
          labels[p].row == labels[q].row) {
        h0[p * n + q] = p == q
                            ? C(-2 + .6 * copy)
                            : C(.017 * (1 + copy + labels[q].copy),
                                .013 * (double(copy) - double(labels[q].copy)));
      }
    }
  }
  double gradient_norm = 0, direction_norm = 0;
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      h[p * n + q] =
          paired ? .5 * (h0[p * n + q] +
                         quarter[signs[p]] * quarter[signs[q]] *
                             std::conj(h0[partners[p] * n + partners[q]]))
                 : h0[p * n + q];
      f[p * n + q] = h[p * n + q] * std::sqrt(weights[p] * weights[q]);
    }
  }
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = p + 1; q < n; ++q) {
      const auto weight = occ[p] - occ[q];
      if (weight != 0 && active[p] && active[q]) {
        const auto off = h[q * n + p];
        const auto gap = std::real(h[q * n + q] - h[p * n + p]);
        generator[q * n + p] = -off / gap;
        generator[p * n + q] = -std::conj(generator[q * n + p]);
        gradient_norm = std::hypot(gradient_norm, std::abs(2 * weight * off));
        direction_norm =
            std::hypot(direction_norm, std::abs(generator[q * n + p]));
      }
    }
  }
  SCFKDIISOptions options;
  options.max_step = .05;
  const double scale =
      direction_norm > options.max_step ? options.max_step / direction_norm : 1;
  double derivative = 0;
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      generator[p * n + q] *= scale;
    }
  }
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = p + 1; q < n; ++q) {
      derivative += 2 * (occ[p] - occ[q]) *
                    std::real(std::conj(h[q * n + p]) * generator[q * n + p]);
    }
  }
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      eigenvectors[p + n * q] = C(0, 1) * generator[p * n + q];
    }
  }
  std::array<C, 3UZ * n> scalar{};
  std::array<double, 3UZ * n> real{};
  ASSERT_EQ(LapackEigh(int(n), eigenvectors.data(), spectrum.data(),
                       scalar.data(), int(scalar.size()), real.data()),
            0);
  const auto spectral = [&](double t, auto& output) {
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        C value{};
        for (std::size_t k = 0; k < n; ++k) {
          value += eigenvectors[p + n * k] * std::exp(C(0, -t * spectrum[k])) *
                   std::conj(eigenvectors[q + n * k]);
        }
        output[p * n + q] = p < rank ? value / std::sqrt(weights[p]) : C{};
      }
    }
  };
  const auto energy = [&](const auto& coefficients) {
    double value = 0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        C rho{};
        for (std::size_t k = 0; k < rank; ++k) {
          rho += coefficients[q * n + k] * occ[k] *
                 std::conj(coefficients[p * n + k]);
        }
        value += std::real(f[p * n + q] * rho);
      }
    }
    return value;
  };
  for (double step : {1e-4, 5e-5, 2.5e-5}) {
    spectral(step, trial);
    const auto plus = energy(trial);
    spectral(-step, trial);
    EXPECT_NEAR((plus - energy(trial)) / (2 * step), derivative, 1e-7);
  }
  spectral(1., expected);
  AOFrame frame{{}, AoRepresentation::kSpinor, n};
  frame.layout = frozen ? AOFrameLayout::kRkb : AOFrameLayout::kNative;
  const SCFStateView<C> state{frame, 1, d, f, c, energies, occ};
  const SCFProblemView<C> problem{frame, NDArray<const C, 2>(s, {n, n}), {}, 0};
  const KDIISDomainOrbitalsForTest<G, Antiunitary> orbitals{
      {}, labels, active, rank};
  const auto density = [&](std::size_t) {
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        C value{};
        for (std::size_t k = 0; k < rank; ++k) {
          value += c[p * n + k] * occ[k] * std::conj(c[q * n + k]);
        }
        d[p * n + q] = value;
      }
    }
  };
  density(0);
  BudgetAllocator budget{SystemAllocator()};
  KDIISMetadataAllocatorForTest tracked{budget.GetAllocator(),
                                        n * sizeof(double)};
  SCFKDIISWorkspace<C, Chart> work(state, rank, orbitals,
                                   tracked.GetAllocator(), options);
  EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
  const auto bytes = work.Bytes(), allocations = budget.Stats().allocations;
  EXPECT_THROW(
      (SCFKDIISWorkspace<C, Chart>(state, rank, orbitals,
                                   tracked.GetAllocator(), options, bytes - 1)),
      ArrayError);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  work.Validate(problem, state, orbitals, SCFOptions{});
  SCFReport report;
  const auto base = c;
  const auto build = [](auto, auto) {};
  const auto execute = [&](auto current, SCFReport& result) {
    return work.TryStep(
        current, std::span(effective), rank, orbitals, build, density,
        [] { return 0.; }, result, 1e-12, nullptr);
  };
  EXPECT_EQ(execute(state, report), gradient_norm > 0);
  EXPECT_NEAR(report.kdiis_gradient_norm, gradient_norm, 1e-11);
  double error = 0, squared = 0, norm = 0, gram = 0, symmetry = 0, pairing = 0;
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      const auto diff = c[p * n + q] - expected[p * n + q];
      error = std::max(error, std::abs(diff));
      squared += std::norm(diff);
      norm += std::norm(expected[p * n + q]);
      C inner{};
      for (std::size_t k = 0; k < n; ++k) {
        inner += std::conj(c[k * n + p]) * weights[k] * c[k * n + q];
      }
      gram = std::max(gram, std::abs(inner - C(p == q && p < rank)));
      for (std::size_t op = 0; op < G::kOrder; ++op) {
        const auto a = maps[op * n + p], b = maps[op * n + q];
        symmetry = std::max(
            symmetry, std::abs(c[a * n + b] * std::sqrt(weights[a]) -
                               quarter[phases[op * n + p]] *
                                   std::conj(quarter[phases[op * n + q]]) *
                                   c[p * n + q] * std::sqrt(weights[p])));
      }
      if constexpr (paired) {
        pairing =
            std::max(pairing, std::abs(c[partners[p] * n + partners[q]] *
                                           std::sqrt(weights[partners[p]]) -
                                       quarter[signs[p]] * quarter[signs[q]] *
                                           std::conj(c[p * n + q]) *
                                           std::sqrt(weights[p])));
      }
      if (frozen && !active[q]) {
        EXPECT_EQ(c[p * n + q], base[p * n + q]);
      }
    }
  }
  EXPECT_LT(error, 1e-9);
  EXPECT_LT(gram, 1e-11);
  EXPECT_LT(symmetry, 1e-11);
  EXPECT_LT(pairing, 1e-11);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  ASSERT_NE(tracked.occupations, nullptr);
  const auto saved = c;
  auto alias = state;
  alias.occupations = {static_cast<double*>(tracked.occupations), n};
  EXPECT_THROW(execute(alias, report), ArrayError);
  EXPECT_EQ(c, saved);
  const auto label = labels[0];
  labels[0].copy += 100;
  EXPECT_THROW(execute(state, report), ArrayError);
  EXPECT_EQ(c, saved);
  labels[0] = label;
  const auto original_active = active;
  active.fill(0);
  EXPECT_THROW(execute(state, report), ArrayError);
  EXPECT_EQ(c, saved);
  work.Reset();
  EXPECT_FALSE(execute(state, report));
  EXPECT_EQ(c, saved);
  active = original_active;
  work.Reset();
  SCFReport restarted;
  EXPECT_EQ(execute(state, restarted), gradient_norm > 0);
  EXPECT_FALSE(restarted.kdiis_extrapolations);
  const auto rebound = c;
  const auto original_occupations = occ;
  occ.fill(0);
  EXPECT_THROW(execute(state, restarted), ArrayError);
  EXPECT_EQ(c, rebound);
  work.Reset();
  work.Validate(problem, state, orbitals, SCFOptions{});
  EXPECT_FALSE(execute(state, restarted));
  EXPECT_EQ(c, rebound);
  occ = original_occupations;
  density(0);
  work.Reset();
  EXPECT_EQ(execute(state, restarted), gradient_norm > 0);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  msg::println(
      "KDIISGeometry group={} tr={} frozen={} rank={} n={} abs={:.12g} "
      "norm={:.12g} gram={:.12g} symmetry={:.12g} pairing={:.12g} bytes={} "
      "allocations={}",
      static_cast<unsigned>(group), paired, frozen, rank, n, error,
      std::sqrt(squared / std::max(1., norm)), gram, symmetry, pairing, bytes,
      allocations);
}

TEST(SCFPointGroup, DoubleGroupKDIISIndependentGeometryAndResetBudgets) {
  const auto check = []<PointGroup group>() {
    CheckDoubleGroupKDIISGeometry<group>(false);
    CheckDoubleGroupKDIISGeometry<group>(true);
    CheckDoubleGroupKDIISGeometry<group, NoTimeReversalReduction>(false);
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kCi>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kCs>();
  check.template operator()<PointGroup::kD2>();
  check.template operator()<PointGroup::kC2v>();
  check.template operator()<PointGroup::kC2h>();
  check.template operator()<PointGroup::kD2h>();
  CheckDoubleGroupKDIISGeometry<PointGroup::kC1>(false, true);
}
}  // namespace autoqc
namespace autoqc {
TEST(SCFPointGroup, DoubleGroupKDIISAllEightMolecularGroups) {
  const auto mol = Mole::Create()
                       .Atom("Be", 0, 0, 0)
                       .Bohr()
                       .Basis("6-31g", 1)
                       .MaxMemory(96)
                       .Build();
  const auto check = [&]<PointGroup group>() {
    const auto physical = [&]<class H, class Backend>() {
      const H h;
      Backend backend(mol);
      backend.WithInitialGuess(InitialGuessKind::kCore)
          .WithOptions(DoubleGroupPublicTestOptions());
      const auto reference =
          Method<const H, GhfWaveFunction>::Bind(h, backend).Run();
      const auto unpaired =
          Method<const H, GhfWaveFunction, DoubleGroupTestS<group>>::Bind(
              h, backend);
      CheckDoubleGroupKDIISRun(unpaired, &reference);
      const auto paired =
          Method<const H, GhfWaveFunction,
                 DoubleGroupTestS<group, RequireTimeReversal>>::Bind(h,
                                                                     backend);
      CheckDoubleGroupKDIISRun(paired, &reference);
    };
    physical.template operator()<DoubleGroupNativeTestH, X2CHF>();
    physical.template operator()<DoubleGroupDiracTestH, DHF<>>();
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kCi>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kCs>();
  check.template operator()<PointGroup::kD2>();
  check.template operator()<PointGroup::kC2v>();
  check.template operator()<PointGroup::kC2h>();
  check.template operator()<PointGroup::kD2h>();
}
}  // namespace autoqc

namespace autoqc {
template <class Bound>
void CheckDoubleGroupSMHRun(const Bound& bound,
                            const SCFResult<std::complex<double>>& reference) {
  SMHMicroOptions micro;
  const auto result = bound.RunWithSMH(micro, 0);
  CheckDoubleGroupPublicResult(result, reference, "SMH");
  EXPECT_GT(result.Report().smh_calls, 0U);
  EXPECT_GT(result.Report().smh_model_builds, 0U);
  EXPECT_GT(result.Report().smh_rotations, 0U);
  msg::println(
      "SMH group={} rkb={} tr={} calls={} iterations={} rotations={} "
      "fallback={} fock={} cycles={} bytes={}",
      unsigned(result.PointGroupState().Group()),
      result.Frame().layout == AOFrameLayout::kRkb,
      result.PointGroupState().RequiresTimeReversal(),
      result.Report().smh_calls, result.Report().smh_iterations,
      result.Report().smh_rotations, result.Report().smh_fallbacks,
      result.Report().exact_fock_calls, result.Report().iterations,
      result.Bytes());
}
using LegacySMHSignature = SMHMicroReport (
    SMHMicroWorkspace<std::complex<double>>::*)(
    SCFStateView<std::complex<double>>, std::span<const std::complex<double>>,
    std::span<const std::complex<double>>, void (*&&)(), std::nullptr_t&&);
static_assert(requires {
  static_cast<LegacySMHSignature>(
      &SMHMicroWorkspace<std::complex<double>>::template RefineInto<
          void (*)()>);
});

TEST(SCFPointGroup, DoubleGroupSMHNativeAndKramersShareTheMicrokernel) {
  const auto mol = PointGroupWater();
  const DoubleGroupNativeTestH h;
  X2CHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto reference =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction>::Bind(h, backend)
          .Run();
  const auto unitary =
      Method<const DoubleGroupNativeTestH, GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2v>>::Bind(h, backend);
  CheckDoubleGroupSMHRun(unitary, reference);
  const auto paired = Method<
      const DoubleGroupNativeTestH, GhfWaveFunction,
      DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                     backend);
  CheckDoubleGroupSMHRun(paired, reference);
  KRHF kr(mol);
  kr.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto restricted =
      Method<const DoubleGroupNativeTestH, KrWaveFunction,
             DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                            kr);
  CheckDoubleGroupSMHRun(restricted, reference);
}
TEST(SCFPointGroup, DoubleGroupSMHPhysicalDiracInteractions) {
  const auto mol = PointGroupWater();
  const auto check = [&]<DiracInteraction interaction>() {
    constexpr auto physical = DiracOptions{.interaction = interaction};
    const auto h = MakeDiracElectronicHamiltonian<physical>();
    using H = std::remove_cv_t<decltype(h)>;
    DHF<physical> backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(DoubleGroupPublicTestOptions());
    const auto reference =
        Method<const H, GhfWaveFunction>::Bind(h, backend).Run();
    const auto bound = Method<
        const H, GhfWaveFunction,
        DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                       backend);
    CheckDoubleGroupSMHRun(bound, reference);
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
}
}  // namespace autoqc

namespace autoqc {
template <PointGroup group, class H, class Backend>
void CheckDoubleGroupSMHAnalytic(const H& h, const Mole& mol) {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<group>;
  Backend backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto bound =
      Method<const H, GhfWaveFunction,
             DoubleGroupTestS<group, RequireTimeReversal>>::Bind(h, backend);
  const auto reference = bound.Run();
  ASSERT_TRUE(reference.Report().converged);
  const auto model = bound.HamiltonianModel();
  model.WithOrbitals(mol, backend, 0, [&](const auto& orbitals, std::size_t) {
    using Chart = SCFOrbitalChartFor<std::decay_t<decltype(orbitals)>>;
    constexpr bool no_pair =
        std::derived_from<std::decay_t<decltype(orbitals)>, RkbSCFOrbitals>;
    orbitals.PrepareReference(reference);
    const auto n = reference.Frame().dimension, square = n * n;
    const auto labels = orbitals.SymmetryLabels(0);
    BudgetAllocator budget(mol.GetAllocator());
    const auto allocator = budget.GetAllocator();
    auto matrices = AllocateSolverBuffer<C>(allocator, 8 * square);
    auto reals = AllocateSolverBuffer<double>(allocator, 2 * n);
    const auto matrix = [&](std::size_t slot) {
      return NDArray<C, 2>(matrices.Span().subspan(slot * square, square),
                           {n, n});
    };
    CopyInto(reference.Coefficients(), matrix(0));
    CopyInto(reference.Density(), matrix(1));
    std::ranges::copy(reference.Energies(), reals.Span().begin());
    std::ranges::copy(reference.Occupations(), reals.Span().begin() + n);
    const auto occ = reals.Span().subspan(n);
    std::size_t p = n, q = n;
    for (std::size_t i = 0; i < n && p == n; ++i) {
      for (std::size_t j = i + 1; j < n; ++j) {
        if (labels[i].row == 0 && labels[j].row == 0 &&
            labels[i].irrep == labels[j].irrep && orbitals.SOSCFActive(n, i) &&
            orbitals.SOSCFActive(n, j) && occ[i] == 1 && occ[j] == 0) {
          p = i;
          q = j;
          break;
        }
      }
    }
    ASSERT_LT(p, n);
    ASSERT_LT(q, n);
    // Independent convention lookup: do not use chart pair/member indices.
    const auto partner = [&](std::size_t j) {
      const auto label = labels[j];
      auto target = label;
      int sign = 1;
      if (G::Dimension(label.irrep) == 2) {
        target.row ^= 1;
        sign = label.row ? -1 : 1;
      } else if (G::Dual(label.irrep) == label.irrep) {
        target.copy ^= 1;
        sign = label.copy % 2 ? -1 : 1;
      } else {
        target.irrep = G::Dual(label.irrep);
        sign = label.irrep < target.irrep ? 1 : -1;
      }
      std::size_t index = n;
      for (std::size_t i = 0; i < n; ++i) {
        if (labels[i] == target) {
          index = i;
          break;
        }
      }
      ArrayRequire(index < n, ArrayErrorCode::kLayout);
      return std::pair{index, sign};
    };
    const auto [pp, sp] = partner(p);
    const auto [pq, sq] = partner(q);
    const std::array<std::array<std::size_t, 2>, 2> members{{{p, q}, {pp, pq}}};
    const C off = G::Dimension(labels[p].irrep) == 2 ? C(.2) : C(.2, .07);
    const auto hmo = matrix(2);
    for (std::size_t i = 0; i < n; ++i) {
      hmo.At({i, i}) = orbitals.SOSCFActive(n, i) ? C(occ[i] ? -1 : .5)
                                                  : C(reference.Energies()[i]);
    }
    hmo.At({q, p}) = off;
    hmo.At({p, q}) = std::conj(off);
    hmo.At({pq, pp}) = double(sp * sq) * std::conj(off);
    hmo.At({pp, pq}) = std::conj(hmo.At({pq, pp}));
    MatmulInto(reference.Overlap(), reference.Coefficients(), matrix(3));
    MatmulInto(matrix(3), hmo, matrix(4));
    MatmulInto(matrix(4), matrix(3).Adjoint(), matrix(5));
    const SCFStateView<C> state{reference.Frame(),
                                1,
                                matrix(1).Storage(),
                                matrix(5).Storage(),
                                matrix(0).Storage(),
                                reals.Span().first(n),
                                occ};
    CopyInto(reference.Coefficients(), matrix(6));
    const auto angle = .5 * std::atan2(std::abs(off), .75);
    const auto cosine = std::cos(angle);
    for (const auto member : members) {
      const auto i = member[0], a = member[1];
      const auto sine = -hmo.At({a, i}) / std::abs(off) * std::sin(angle);
      for (std::size_t row = 0; row < n; ++row) {
        const auto cp = reference.Coefficients().At({row, i});
        const auto ca = reference.Coefficients().At({row, a});
        matrix(6).At({row, i}) = cosine * cp + sine * ca;
        matrix(6).At({row, a}) = -std::conj(sine) * cp + cosine * ca;
      }
    }
    const SMHSpatialModel spatial(mol.View(), allocator, {}, {}, kMaxAllocation,
                                  AoRepresentation::kSpinor,
                                  reference.Frame().layout,
                                  reference.Frame().small_component_scale);
    const auto electrons =
        static_cast<std::size_t>(std::accumulate(occ.begin(), occ.end(), 0.));
    const std::array<SCFOccupation, 1> filling{
        {{electrons, no_pair ? n / 2 : 0, 1.}}};
    SMHMicroOptions options;
    options.max_iterations = options.max_sweeps = 1;
    options.level_shift = 0;
    options.density_tolerance = 1e-14;
    const auto before = budget.Stats();
    using Micro = SMHMicroWorkspace<C, false, false, false, no_pair, Chart>;
    KDIISMetadataAllocatorForTest metadata{allocator, n * sizeof(double)};
    Micro micro(spatial, reference.Overlap(), filling, metadata.GetAllocator(),
                options);
    EXPECT_EQ(micro.Bytes(),
              sizeof(micro) + budget.Stats().live_bytes - before.live_bytes);
    EXPECT_EQ(micro.PreparationBytes(),
              sizeof(micro) + budget.Stats().peak_bytes - before.live_bytes);
    const auto allocations = budget.Stats().allocations;
    EXPECT_THROW((Micro(spatial, reference.Overlap(), filling, allocator,
                        options, micro.PreparationBytes() - 1)),
                 ArrayError);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    const auto combine = [](auto current, auto, auto jk, auto) {
      CopyInto(jk[0].j, current.Fock(0));
      CopyInto(jk[0].k, current.Fock(0), C(-1), C(1));
    };
    const auto report =
        micro.RefineInto(state, reference.Density().Storage(),
                         matrix(5).Storage(), combine, nullptr, orbitals);
    EXPECT_GT(report.rotations, 0U);
    double error = 0, squared = 0, norm = 0, density_error = 0, gram = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const auto delta = matrix(0).At({i, j}) - matrix(6).At({i, j});
        error = std::max(error, std::abs(delta));
        squared += std::norm(delta);
        norm += std::norm(matrix(6).At({i, j}));
        C expected{}, inner{};
        for (std::size_t k = 0; k < n; ++k) {
          expected +=
              matrix(6).At({i, k}) * occ[k] * std::conj(matrix(6).At({j, k}));
          for (std::size_t l = 0; l < n; ++l) {
            inner += std::conj(matrix(0).At({k, i})) *
                     reference.Overlap().At({k, l}) * matrix(0).At({l, j});
          }
        }
        density_error =
            std::max(density_error, std::abs(matrix(1).At({i, j}) - expected));
        gram = std::max(gram, std::abs(inner - C(i == j)));
        if (no_pair && !orbitals.SOSCFActive(n, j)) {
          EXPECT_EQ(matrix(0).At({i, j}), reference.Coefficients().At({i, j}));
        }
      }
    }
    EXPECT_LT(error, 1e-10);
    EXPECT_LT(density_error, 1e-10);
    EXPECT_LT(gram, 1e-11);
    EXPECT_EQ(budget.Stats().allocations, allocations);
    msg::println(
        "SMHAnalytic group={} rkb={} n={} abs={:.12g} norm={:.12g} "
        "density={:.12g} gram={:.12g} bytes={} preparation={} allocations={}",
        static_cast<unsigned>(group), no_pair, n, error,
        std::sqrt(squared / std::max(1., norm)), density_error, gram,
        micro.Bytes(), micro.PreparationBytes(),
        allocations - before.allocations);
    // Faulting callbacks and rejected model symmetry cannot publish candidates.
    const auto restore = [&] {
      CopyInto(reference.Coefficients(), matrix(0));
      CopyInto(reference.Density(), matrix(1));
    };
    restore();
    std::size_t calls = 0;
    const auto fail = [&](auto current, auto zero, auto jk, auto out) {
      combine(current, zero, jk, out);
      if (++calls == 2) {
        throw ArrayError(ArrayErrorCode::kBackend);
      }
    };
    EXPECT_THROW(micro.RefineInto(state, reference.Density().Storage(),
                                  matrix(5).Storage(), fail, nullptr, orbitals),
                 ArrayError);
    EXPECT_TRUE(std::ranges::equal(matrix(0).Storage(),
                                   reference.Coefficients().Storage()));
    EXPECT_TRUE(
        std::ranges::equal(matrix(1).Storage(), reference.Density().Storage()));
    const auto broken = [&](auto current, auto zero, auto jk, auto out) {
      combine(current, zero, jk, out);
      current.Fock(0).At({0, 0}) += C(.25);
    };
    EXPECT_THROW(
        micro.RefineInto(state, reference.Density().Storage(),
                         matrix(5).Storage(), broken, nullptr, orbitals),
        ArrayError);
    EXPECT_TRUE(std::ranges::equal(matrix(0).Storage(),
                                   reference.Coefficients().Storage()));
    EXPECT_TRUE(
        std::ranges::equal(matrix(1).Storage(), reference.Density().Storage()));
    ASSERT_NE(metadata.occupations, nullptr);
    auto aliased = state;
    aliased.occupations = {static_cast<double*>(metadata.occupations), n};
    EXPECT_THROW(
        micro.RefineInto(aliased, reference.Density().Storage(),
                         matrix(5).Storage(), combine, nullptr, orbitals),
        ArrayError);
    EXPECT_TRUE(std::ranges::equal(matrix(0).Storage(),
                                   reference.Coefficients().Storage()));
    EXPECT_TRUE(
        std::ranges::equal(matrix(1).Storage(), reference.Density().Storage()));
    EXPECT_EQ(budget.Stats().allocations, allocations);
    std::ranges::fill(occ, 0.);
    FillInto(matrix(1), C{});
    const std::array<SCFOccupation, 1> empty_filling{
        {{0, no_pair ? n / 2 : 0, 1.}}};
    Micro empty(spatial, reference.Overlap(), empty_filling, allocator,
                options);
    const auto empty_allocations = budget.Stats().allocations;
    const auto empty_report =
        empty.RefineInto(state, matrix(1).Storage(), matrix(5).Storage(),
                         combine, nullptr, orbitals);
    EXPECT_EQ(empty_report.rotations, 0U);
    EXPECT_TRUE(std::ranges::all_of(matrix(1).Storage(),
                                    [](auto value) { return value == C{}; }));
    EXPECT_EQ(budget.Stats().allocations, empty_allocations);
  });
}
TEST(SCFPointGroup,
     DoubleGroupSMHIndependentLinkedJacobiAndPrivatePublication) {
  const auto mol = DoubleGroupPublicTestHydrogen();
  const auto check = [&]<PointGroup group>() {
    CheckDoubleGroupSMHAnalytic<group, DoubleGroupNativeTestH, X2CHF>(
        DoubleGroupNativeTestH{}, mol);
    CheckDoubleGroupSMHAnalytic<group, DoubleGroupDiracTestH, DHF<>>(
        DoubleGroupDiracTestH{}, mol);
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kC2v>();
}
}  // namespace autoqc

namespace autoqc {
TEST(SCFPointGroup, DoubleGroupSMHAllEightMolecularGroups) {
  const auto mol = Mole::Create()
                       .Atom("Be", 0, 0, 0)
                       .Bohr()
                       .Basis("6-31g", 1)
                       .MaxMemory(96)
                       .Build();
  const auto check = [&]<PointGroup group>() {
    const auto physical = [&]<class H, class Backend>() {
      const H h;
      Backend backend(mol);
      backend.WithInitialGuess(InitialGuessKind::kCore)
          .WithOptions(DoubleGroupPublicTestOptions());
      const auto reference =
          Method<const H, GhfWaveFunction>::Bind(h, backend).Run();
      const auto unpaired =
          Method<const H, GhfWaveFunction, DoubleGroupTestS<group>>::Bind(
              h, backend);
      CheckDoubleGroupSMHRun(unpaired, reference);
      const auto paired =
          Method<const H, GhfWaveFunction,
                 DoubleGroupTestS<group, RequireTimeReversal>>::Bind(h,
                                                                     backend);
      CheckDoubleGroupSMHRun(paired, reference);
    };
    physical.template operator()<DoubleGroupNativeTestH, X2CHF>();
    physical.template operator()<DoubleGroupDiracTestH, DHF<>>();
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kCi>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kCs>();
  check.template operator()<PointGroup::kD2>();
  check.template operator()<PointGroup::kC2v>();
  check.template operator()<PointGroup::kC2h>();
  check.template operator()<PointGroup::kD2h>();
}
}  // namespace autoqc

namespace autoqc {
template <class Provider>
using SymmetryX2CHamiltonian = Hamiltonian<
    OneBody<ElectronSpecies, std::reference_wrapper<const Provider>>,
    SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy, ScalarEnergy>;
template <class Provider>
auto MakeSymmetryX2CHamiltonian(const Provider& provider, double constant = 0) {
  return SymmetryX2CHamiltonian<Provider>{
      OneBody<ElectronSpecies, std::reference_wrapper<const Provider>>{
          1., std::cref(provider)},
      SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{},
      ScalarEnergy{constant}};
}
template <class Provider>
void CheckSymmetryX2CWater(const Provider& provider, const Mole& mol,
                           std::string_view name) {
  const auto h = MakeSymmetryX2CHamiltonian(provider);
  X2CHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto dense =
      Method<decltype(h), GhfWaveFunction>::Bind(h, backend).Run();
  const auto bound = Method<
      decltype(h), GhfWaveFunction,
      DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                     backend);
  const auto result = bound.Run();
  CheckDoubleGroupPublicResult(result, dense, name);
  EXPECT_EQ(result.Report().hamiltonian_preparation.atomic_calculations,
            dense.Report().hamiltonian_preparation.atomic_calculations);
  EXPECT_EQ(result.Report().energy_correction,
            dense.Report().energy_correction);
  for (std::size_t p = 0; p < result.Frame().dimension; ++p) {
    for (std::size_t q = 0; q < result.Frame().dimension; ++q) {
      EXPECT_EQ(result.Overlap().At({p, q}), dense.Overlap().At({p, q}));
      EXPECT_EQ(result.Hcore().At({p, q}), dense.Hcore().At({p, q}));
    }
  }
}
TEST(SCFPointGroup, DoubleGroupX2CScreeningUsesExistingPhysicalProviders) {
  const auto mol = PointGroupWater();
  CheckSymmetryX2CWater(X2CSAP<>{}, mol, "SAP");
  CheckSymmetryX2CWater(X2CSNSO<SNSOScheme::kBoettger>{}, mol, "SNSO-Boettger");
  CheckSymmetryX2CWater(X2CSNSO<SNSOScheme::kDC>{}, mol, "SNSO-DC");
  CheckSymmetryX2CWater(X2CSNSO<SNSOScheme::kDCB>{}, mol, "SNSO-DCB");
  CheckSymmetryX2CWater(X2CSNSO<SNSOScheme::kRowDependent>{}, mol, "SNSO-row");
}
TEST(SCFPointGroup, DoubleGroupX2CAMFPreservesAtomicPhysicalPreparation) {
  const auto mol = PointGroupWater();
  const auto check = [&]<DiracInteraction interaction>() {
    constexpr DiracOptions physical{.interaction = interaction};
    CheckSymmetryX2CWater(X2CAMF<physical, false>{}, mol, "AMF-contracted");
  };
  check.template operator()<DiracInteraction::kCoulomb>();
  check.template operator()<DiracInteraction::kGaunt>();
  check.template operator()<DiracInteraction::kBreit>();
  CheckSymmetryX2CWater(X2CAMF<>{}, mol, "AMF-uncontracted");
}
TEST(SCFPointGroup, DoubleGroupX2CMPChecksLiftAndReusesPreparedAtoms) {
  const auto mol = PointGroupWater();
  const X2CMP<> provider(mol);
  EXPECT_EQ(provider.PreparationReport().atomic_calculations, 2U);
  CheckSymmetryX2CWater(provider, mol, "MP");
  std::size_t count = 0;
  provider.VisitSymmetrySources([&](const auto block) {
    EXPECT_EQ(block.shape()[0], provider.MakeFrame(mol.View()).dimension);
    EXPECT_EQ(block.shape()[0], block.shape()[1]);
    ++count;
  });
  EXPECT_EQ(count, 2U);
}
TEST(SCFPointGroup, DoubleGroupX2CMMFPreservesReferenceAndEnergyOffset) {
  const auto mol = PointGroupWater();
  const Hamiltonian source_h{OneBody<ElectronSpecies, DiracModel<>>{},
                             SameSpeciesCoulomb<ElectronSpecies>{},
                             ClampedNucleiEnergy{}, ScalarEnergy{.125}};
  DHF<> source(mol);
  source.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto four =
      Method<decltype(source_h), GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2v,
                              RequireTimeReversal>>::Bind(source_h, source)
          .Run();
  ASSERT_TRUE(four.Report().converged);
  const X2CMMF provider(four);
  CheckSymmetryX2CWater(provider, mol, "MMF");
  const auto h = MakeSymmetryX2CHamiltonian(provider, .25);
  X2CHF backend(mol);
  const std::array initial{DensityView<std::complex<double>>{
      provider.MakeFrame(mol.View()), provider.Density(),
      DensitySymmetry::kHermitian}};
  backend.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialDensity(initial);
  const auto result =
      Method<decltype(h), GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2v,
                              RequireTimeReversal>>::Bind(h, backend)
          .Run();
  ASSERT_TRUE(result.Report().converged);
  EXPECT_NEAR(result.Report().energy, four.Report().energy + .25, 1e-10);
  EXPECT_DOUBLE_EQ(result.Report().energy_correction, provider.EnergyOffset());
  std::size_t count = 0;
  provider.VisitSymmetrySources([&](const auto) { ++count; });
  EXPECT_EQ(count, 3U);
}
TEST(SCFPointGroup, DoubleGroupX2CPreparedMPUsesAllEightGroups) {
  const auto mol = Mole::Create()
                       .Atom("Ne", 0, 0, 0)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .MaxMemory(96)
                       .Build();
  const X2CMP<> provider(mol);
  const auto h = MakeSymmetryX2CHamiltonian(provider);
  X2CHF backend(mol);
  backend.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto dense =
      Method<decltype(h), GhfWaveFunction>::Bind(h, backend).Run();
  const auto check = [&]<PointGroup group>() {
    const auto bound =
        Method<decltype(h), GhfWaveFunction,
               DoubleGroupTestS<group, RequireTimeReversal>>::Bind(h, backend);
    CheckDoubleGroupPublicResult(bound.Run(), dense, "MP-eight");
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kCi>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kCs>();
  check.template operator()<PointGroup::kC2h>();
  check.template operator()<PointGroup::kC2v>();
  check.template operator()<PointGroup::kD2>();
  check.template operator()<PointGroup::kD2h>();
  EXPECT_EQ(provider.PreparationReport().atomic_calculations, 1U);
}
TEST(SCFPointGroup, DoubleGroupX2CSAPUsesTheSamePhysicalResponseAndSolvers) {
  const auto mol = PointGroupWater();
  const X2CSAP<> provider;
  const auto h = MakeSymmetryX2CHamiltonian(provider);
  X2CHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto dense =
      Method<decltype(h), GhfWaveFunction>::Bind(h, backend).Run();
  const auto check = [&]<class TR>() {
    const auto bound =
        Method<decltype(h), GhfWaveFunction,
               DoubleGroupTestS<PointGroup::kC2v, TR>>::Bind(h, backend);
    CheckResponseDomainDifferences(bound, bound.Run(),
                                   DiracInteraction::kCoulomb,
                                   SCFOrbitalDomain::kReference);
    CheckDoubleGroupPublicResult(bound.RunWithOptimizer(SCFCIAH{}), dense,
                                 "SAP-CIAH");
  };
  check.template operator()<NoTimeReversalReduction>();
  check.template operator()<RequireTimeReversal>();
#ifdef AUTOQC_USE_ZQUATEV
  KRHF kr(mol);
  kr.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(DoubleGroupPublicTestOptions());
  const auto bound =
      Method<decltype(h), KrWaveFunction,
             DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                            kr);
  CheckDoubleGroupKDIISRun(bound, &dense);
  CheckDoubleGroupSMHRun(bound, dense);
#endif
  CheckDoubleGroupSMHAnalytic<PointGroup::kC2v, decltype(h), X2CHF>(h, mol);
}
TEST(SCFPointGroup, ScalarX2CProvidersUseOrdinaryPointGroups) {
  const auto mol = PointGroupWater();
  const auto run = [&](const auto& provider) {
    const auto h = MakeSymmetryX2CHamiltonian(provider);
    RHF backend(mol);
    backend.WithOptions(DoubleGroupPublicTestOptions())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto dense =
        Method<decltype(h), RhfWaveFunction>::Bind(h, backend).Run();
    const auto result =
        Method<decltype(h), RhfWaveFunction, C2vSCF>::Bind(h, backend).Run();
    CheckPointGroupResult(result, dense);
  };
  run(SFX2C1e<>{});
  run(SFX2CSAP<>{});
}

// Invariant physical h with an independent frozen source: h alone cannot prove
// that the source obeys the requested group or time reversal.
struct SymmetrySourceX2CTest : X2C1e<> {
  NDArray<const std::complex<double>, 2> source;
  template <class Consume>
  void VisitSymmetrySources(Consume&& consume) const {
    consume(source);
  }
  BasisDigest Identity(const BasisDigest& base) const {
    BasisHash hash;
    for (auto byte : X2C1e<>::Identity(base)) {
      hash.Byte(byte);
    }
    for (auto d : source.shape()) {
      hash.Word(d);
    }
    for (std::size_t p = 0; p < source.shape()[0]; ++p) {
      for (std::size_t q = 0; q < source.shape()[1]; ++q) {
        hash.Word(std::bit_cast<std::uint64_t>(source.At({p, q}).real()));
        hash.Word(std::bit_cast<std::uint64_t>(source.At({p, q}).imag()));
      }
    }
    return hash.Finish();
  }
};
template <>
struct TermTraits<OneBody<ElectronSpecies, SymmetrySourceX2CTest>>
    : TermTraits<OneBody<ElectronSpecies, X2C1e<>>> {};
TEST(SCFPointGroup,
     DoubleGroupX2CFrozenSourceIsCheckedBeforeResultPublication) {
  using C = std::complex<double>;
  const auto mol = DoubleGroupPublicTestHydrogen();
  std::array<C, 16> storage{};
  NDArray<C, 2> source(storage, {4, 4});
  for (std::size_t j = 0; j < 4; ++j) {
    source.At({j, j}) = 1.;
  }
  SymmetrySourceX2CTest provider{{}, source.AsConst()};
  const auto h = MakeSymmetryX2CHamiltonian(provider);
  X2CHF backend(mol);
  backend.WithOptions(DoubleGroupPublicTestOptions())
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto bound = Method<
      decltype(h), GhfWaveFunction,
      DoubleGroupTestS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                     backend);
  const auto original = bound.Run();
  ASSERT_TRUE(original.Report().converged);
  const auto available = mol.ResourceOwner()->AvailableBytes();
  const auto rejects = [&] {
    EXPECT_THROW(bound.Run(), ArrayError);
    EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
    EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
              original.Density().StorageBegin());
  };
  source.At({0, 0}) = 2.;
  rejects();
  const auto spatial =
      Method<decltype(h), GhfWaveFunction,
             DoubleGroupTestS<PointGroup::kC2v>>::Bind(h, backend);
  EXPECT_THROW(spatial.Run(), ArrayError);
  const auto c1 = Method<decltype(h), GhfWaveFunction,
                         DoubleGroupTestS<PointGroup::kC1>>::Bind(h, backend);
  EXPECT_TRUE(c1.Run().Report().converged);
  const auto tr = Method<
      decltype(h), GhfWaveFunction,
      DoubleGroupTestS<PointGroup::kC1, RequireTimeReversal>>::Bind(h, backend);
  EXPECT_THROW(tr.Run(), ArrayError);
  source.At({0, 0}) = 1.;
  source.At({0, 1}) = std::numeric_limits<double>::quiet_NaN();
  // Use the newly published C1 result as the latest-result baseline.
  const auto latest = backend.LatestResult();
  EXPECT_THROW(bound.Run(), ArrayError);
  EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
            latest.Density().StorageBegin());
  source.At({0, 1}) = 0.;
  provider.source = NDArray<const C, 2>(storage, {2, 2});
  EXPECT_THROW(bound.Run(), ArrayError);
  provider.source = source.AsConst();
  EXPECT_TRUE(bound.Run().Report().converged);
  bool consumed = false;
  EXPECT_THROW(bound.HamiltonianModel().WithOrbitals(
                   mol, backend, mol.ResourceOwner()->AvailableBytes() + 1,
                   [&](const auto&, std::size_t) { consumed = true; }),
               ArrayError);
  EXPECT_FALSE(consumed);
}
}  // namespace autoqc
