#include "df.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "ao2mo/factors.hpp"
#include "ao2mo/fitting.hpp"
#include "ao2mo/plan.hpp"
#include "mol/basis.hpp"
#include "mol/cholesky.hpp"
#include "mol/df.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/atomic_radial.hpp"
#include "scf/guess.hpp"
#include "scf/jk.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

namespace autoqc {

TEST(DF, SpinorAngularProducts) {
  using C = std::complex<double>;
  for (auto l = 0; l <= 24; ++l) {
    for (auto kappa : {0, l, -l - 1}) {
      std::array<SpinorAngularEntry, 4UZ * 98> entries{};
      std::array<std::size_t, 4UZ * 98> columns{};
      auto count = 0UZ;
      ComputeAngularSpinor(l, kappa, [&](auto i, auto j, C z) {
        columns.at(count) = j;
        entries.at(count++) = {as<std::uint8_t>(i), z};
      });
      auto next = 0UZ;
      ForEachAngularSpinor(l, kappa, [&](auto i, auto j, C z) {
        ASSERT_LT(next, count);
        EXPECT_EQ(entries[next].row, i);
        EXPECT_EQ(columns[next], j);
        EXPECT_EQ(entries[next++].value, z);
      });
      ASSERT_EQ(next, count);
    }
  }
  using Integral = AtomicRadialIntegral;
  using enum Integral::Operator;
  const Integral::Primitive p{.75, .93}, q{1.25, 1.11};
  const Integral::Quartet quartet(p, q, p, q, 2 * Integral::kAngularLimit);
  for (auto op : {kCoulomb, kSpinFree, kGaunt, kBreit}) {
    for (auto a : {0UZ, 1UZ}) {
      for (auto c : {0UZ, 1UZ}) {
        const bool m = op >= kGaunt;
        const std::array roles{a, a ^ m, c, c ^ m};
        for (auto i = 0; i < Integral::kSectors; ++i) {
          for (auto j = 0; j < Integral::kSectors; ++j) {
            const auto expected = Integral(i, j, roles, true, op)(quartet);
            EXPECT_EQ(Integral::Exchange(i, j, roles, op)(quartet), expected);
          }
        }
      }
    }
  }
  using Product = GtoSpinorTransform::Product;
  constexpr auto spec = Mole::Create().Atom("O", 0, 0, 0).Basis("cc-pvtz");
  constexpr auto n = spec.NumAOs(AoRepresentation::kSpinor);
  constexpr auto bytes = GtoSpinorTransform::StorageBytes(n);
  static_assert(bytes < sizeof(C) * n * n);
  const auto mol = spec.Build();
  const auto alloc = mol.GetAllocator();
  static_assert(GtoOddTriple(1, 2, 2) && !GtoOddTriple(2, 1, 3));
  BudgetAllocator small(alloc, bytes - 1), fit(alloc, bytes);
  EXPECT_THROW((void)GtoSpinorTransform(mol.View(), small.GetAllocator()),
               ArrayError);
  const GtoSpinorTransform map(mol.View(), fit.GetAllocator());
  std::array<C, n * n> dense{}, v{}, out{}, expected{};
  const NDArray<C, 2> u(dense, {n, n}), y(out, {n, n}), ref(expected, {n, n});
  GtoMolecularSpinorTransformInto(mol.View(), u, alloc);
  for (auto i = 0UZ; i < v.size(); ++i) {
    v[i] = {std::sin(as<double>(i) + 1.), std::cos(2. * as<double>(i))};
  }
  const auto x = NDArray<const C, 2>(v, {n, n}).Adjoint();
  const auto check = [&]<Product op>(auto a, auto b) {
    auto work = GtoAllocate<C>(alloc, MatmulWorkspace(a, b, ref));
    MatmulInto(a, b, ref, work.Span());
    map.ApplyInto<op>(x, y);
    for (auto i = 0UZ; i < v.size(); ++i) {
      EXPECT_LT(std::abs(out[i] - expected[i]), 2.e-14);
    }
  };
  check.template operator()<Product::kLeft>(u.AsConst(), x);
  const GtoSpinorTransform inter(mol.View(), alloc,
                                 GtoSpinorTransform::Order::kInterleaved);
  inter.ApplyInto(x, y);
  for (auto i = 0UZ; i < n; ++i) {
    for (auto j = 0UZ; j < n; ++j) {
      EXPECT_LT(std::abs(y.At({i, j}) - ref.At({i / 2 + i % 2 * (n / 2), j})),
                2.e-14);
    }
  }
  check.template operator()<Product::kLeftAdjoint>(u.Adjoint(), x);
  check.template operator()<Product::kRight>(x, u.AsConst());
  check.template operator()<Product::kRightAdjoint>(x, u.Adjoint());
  map.ApplyInto<Product::kRightAdjoint, GtoWrite::kAccumulate>(x, y);
  for (auto i = 0UZ; i < v.size(); ++i) {
    EXPECT_LT(std::abs(out[i] - 2. * expected[i]), 4.e-14);
  }
  EXPECT_THROW(map.ApplyInto(y.AsConst(), y), ArrayError);
  EXPECT_THROW(map.ApplyInto(x.SliceAxis(1, NDArraySlice::Range(0, 1)), y),
               ArrayError);
}

TEST(DF, UncoupledJKMatchesSpinorFactors) {
  using C = std::complex<double>;
  constexpr auto spec = Mole::Create()
                            .Atom("O", 0, 0, 0)
                            .Atom("H", .758, 0, .504)
                            .Atom("H", -.758, 0, .504)
                            .Basis("cc-pvdz")
                            .MaxMemory(128);
  constexpr auto n = spec.NumAOs(AoRepresentation::kSpinor);
  constexpr auto plan = [&] {
    const char name[] = "cc-pvdz-rifit";
    return DFPlan<spec.NumShells()>(spec, name, DFSpace::kRkb);
  }();
  constexpr auto aux = plan.AuxiliaryCount();
  static_assert(plan.MetricBytes(false) == aux * aux * sizeof(double));
  static_assert(plan.MetricBytes() ==
                (2 * aux * aux + 4 * aux - 1) * sizeof(double));
  static_assert(plan.SpinorScratch() > 0);
  constexpr EinsumExecutionPolicy policy{
      4,
      EinsumThreading::kAuto,
      {.local_thread_override = true,
       .concurrent_calls = BlasSupport::kSupported}};
  constexpr auto rows =
      plan.Panel<C>(0, 1, aux, kMaxAllocation, policy, 12, 17, 19);
  constexpr auto left = plan.Panel<double>(0, 2, aux, kMaxAllocation, policy);
  constexpr auto right = plan.Panel<double>(1, 2, aux, kMaxAllocation, policy);
  static_assert(left.begin == 0 && left.end == right.begin &&
                right.end == spec.NumShells());
  static_assert(rows.columns == 2 * std::max(left.columns, right.columns));
  constexpr auto lane = rows.lane_elements * sizeof(C);
  constexpr auto extra = 12 * sizeof(C) + 17 * sizeof(double) + 19;
  constexpr auto workers = as<std::size_t>(rows.team.outer_workers);
  static_assert(rows.Bytes() == workers * lane + (workers - 1) * extra);
  static_assert(rows.panels.offsets[1] == workers * rows.lane_elements);
  static_assert(
      plan.Panel<C>(0, 1, aux, rows.Bytes(), policy, 12, 17, 19).Bytes() ==
      rows.Bytes());
  static_assert(plan.Panel<C>(0, 1, aux, 2 * aux * sizeof(C)).columns == 1);
  static_assert(plan.Panel<C>(1023, 1024, aux, 0).Bytes() == 0);
  EXPECT_THROW((void)plan.Panel<C>(0, 1, aux, 2 * aux * sizeof(C) - 1),
               ArrayError);
  EXPECT_THROW((void)plan.Panel<C>(1, 1, aux, kMaxAllocation), ArrayError);
  EXPECT_THROW((void)plan.Factors().FitBytes(aux, aux + 1, true), ArrayError);
  constexpr auto kInvalidDFSpace = std::bit_cast<DFSpace>(std::uint8_t{255});
  EXPECT_THROW((void)DFFactorLayout::SpinorScratch(kInvalidDFSpace, n),
               ArrayError);
  static_assert(plan.Factors(1).Bytes() * aux == plan.Factors().Bytes());
  EXPECT_THROW((void)plan.Factors(aux + 1), ArrayError);
  static_assert(plan.Factors().Bytes() ==
                plan.AuxiliaryCount() * 24 * 24 * 25 * sizeof(double));
  static_assert(plan.Factors().small.offsets[1] ==
                plan.AuxiliaryCount() * n * n);
  static_assert(DFFactorLayout::Prepare(DFSpace::kDirac, 3, 4).Bytes() ==
                4UZ * 9 * 17 * sizeof(double));
  EXPECT_THROW(
      (void)DFFactorLayout::Prepare(DFSpace::kDirac, kMaxAllocation, 1),
      ArrayError);
  const auto mol = spec.Build();
  {
    DF bounded(mol);
    const auto owner = mol.ResourceOwner();
    const auto before = owner->LiveBytes();
    {
      const auto reserved = owner->ReserveExternalBytes(
          owner->AvailableBytes() - plan.Factors().Bytes() + 1);
      EXPECT_THROW(bounded.Build(plan), ArrayError);
      EXPECT_THROW((void)bounded.Factors(), ArrayError);
      EXPECT_EQ(owner->LiveBytes(), before);
    }
    const auto wrong = spec.Basis("sto-3g").Build();
    DF wrong_fit(wrong);
    EXPECT_THROW(wrong_fit.Build(plan), ArrayError);
    bounded.Build(plan);
    const auto& f = bounded.Factors();
    EXPECT_EQ(f.rank, plan.AuxiliaryCount());
    EXPECT_EQ(f.spatial.size_bytes() + f.large.size_bytes() +
                  f.small.size_bytes() + f.spin_free.size_bytes(),
              plan.Factors().Bytes());
  }
  DF df(mol);
  df.BuildCD(1e-8, DFSpace::kSpinor);
  const auto& fitted = df.Molecule();
  GtoRequest request(kGtoBackend, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  std::array<C, n * n> density{}, j{}, k{};
  const NDArray<C, 2> d(density, {n, n});
  const std::array outputs{JKOutput<C>{{j, {n, n}}, {k, {n, n}}}};
  WithJK<C>(
      fitted, request, JKAlgorithm::kInCore, GtoSymmetry::kS1, 1,
      [&](const AOFrame& frame, auto& work) {
        ASSERT_EQ(work.DirectTaskRepresentation(),
                  AoRepresentation::kSpherical);
        const auto factors = df.Factors().Spinor();
        for (auto symmetry :
             {DensitySymmetry::kGeneral, DensitySymmetry::kHermitian}) {
          for (auto i = 0UZ; i < n; ++i) {
            for (auto a = 0UZ; a < n; ++a) {
              d.At({i, a}) = {1. / as<double>(1 + i + a),
                              as<double>(i) - as<double>(a)};
              if (symmetry == DensitySymmetry::kGeneral) {
                d.At({i, a}) += C{as<double>(a), .5};
              }
            }
          }
          const std::array inputs{DensityView<C>{frame, d.AsConst(), symmetry}};
          work.Compute(inputs, outputs, true, false);
          work.Compute(inputs, outputs, false, true);
          for (const auto& [p, q] : {std::pair{0UZ, 0UZ}, std::pair{3UZ, n - 1},
                                     std::pair{n - 2, 5UZ}}) {
            C vj{}, vk{};
            for (auto x = 0UZ; x < df.GetNAux(); ++x) {
              for (auto r = 0UZ; r < n; ++r) {
                for (auto s = 0UZ; s < n; ++s) {
                  vj += factors.At({x, p, q}) * factors.At({x, r, s}) *
                        d.At({s, r});
                  vk += factors.At({x, p, r}) * factors.At({x, s, q}) *
                        d.At({r, s});
                }
              }
            }
            EXPECT_LT(std::abs(j[p * n + q] - vj), 1e-10);
            EXPECT_LT(std::abs(k[p * n + q] - vk), 1e-10);
          }
        }
      });
}

static void CheckFittedMOPanels(const DF& ri) {
  using C = std::complex<double>;
  const auto& mol = ri.Molecule();
  const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical,
                                 AOFrameLayout::kSpinStacked);
  std::array<C, 16> coefficients{};
  for (auto i = 0UZ; i < coefficients.size(); ++i) {
    coefficients[i] = {.32 * std::sin(as<double>(i) + 1.),
                       .19 * std::cos(1. + 2. * as<double>(i))};
  }
  const NDArray<const C, 2> c(coefficients, {4, 4});
  constexpr std::array left{3UZ, 0UZ, 1UZ};
  constexpr std::array right{2UZ, 1UZ};
  const AO2MOSelection<C> a{frame, {frame.identity, 1}, c.Conjugate(), left};
  const AO2MOSelection<C> b{frame, {frame.identity, 2}, c, right};
  const auto spatial = ri.Factors().Real();
  const auto element = [&](auto row, auto i, auto j) {
    C value{};
    for (auto h = 0UZ; h < 4; h += 2) {
      for (auto u = 0UZ; u < 2; ++u) {
        for (auto v = 0UZ; v < 2; ++v) {
          value += std::conj(a.coefficients.At({h + u, left[i]})) *
                   spatial.At({row, u, v}) *
                   b.coefficients.At({h + v, right[j]});
        }
      }
    }
    return value;
  };
  constexpr FittedMOPairPlan<C> plan(2, 3, 2, AoRepresentation::kSpherical);
  static_assert(plan.Bytes() == (10 + 4 + 4 + 6) * sizeof(C));
  std::array<C, 36> values{};
  const NDArray<C, 3> panel(values, {6, 3, 2}, {6, -2, 1}, 4);
  const auto alloc = mol.GetAllocator();
  const C beta{.17, -.3};
  values.fill(C{2});
  const auto sentinel = values;
  EXPECT_THROW(AO2MOFactorsInto(mol.View(), a, b, panel, alloc,
                                plan.Bytes() - 1, {2}, beta, 3),
               ArrayError);
  EXPECT_EQ(values, sentinel);
  BudgetAllocator exact(alloc, plan.Bytes());
  AO2MOFactorsInto(mol.View(), a, b, panel, exact.GetAllocator(), plan.Bytes(),
                   {2}, beta, 3);
  EXPECT_EQ(exact.Stats().allocations, 1U);
  for (auto row = 0UZ; row < 6; ++row) {
    for (auto i = 0UZ; i < 3; ++i) {
      for (auto j = 0UZ; j < 2; ++j) {
        EXPECT_LT(std::abs(panel.At({row, i, j}) - 2. * beta -
                           element(row + 3, i, j)),
                  1.e-13);
      }
    }
  }
  // Both pairs reuse one row, even at the minimum viable byte limit.
  const auto request = GeneralAO2MO(a, b, a, b);
  const NDArray<C, 4> eri(values, request.Shape());
  constexpr auto limit = plan.Bytes() + 6 * sizeof(C);
  values = sentinel;
  EXPECT_THROW(AO2MOFittedInto(mol.View(), request, eri, alloc, limit - 1, {2}),
               ArrayError);
  EXPECT_EQ(values, sentinel);
  AO2MOFittedInto(mol.View(), request, eri, alloc, limit, {2});
  for (auto i = 0UZ; i < 6; ++i) {
    for (auto j = 0UZ; j < 6; ++j) {
      C ref{};
      for (auto row = 0UZ; row < ri.GetNAux(); ++row) {
        ref += element(row, i / 2, i % 2) * element(row, j / 2, j % 2);
      }
      EXPECT_LT(std::abs(values[6 * i + j] - ref), 1.e-13);
    }
  }
}

// An arbitrary occupied product need not be time-reversal invariant.
template <std::size_t n, std::size_t occ>
static void CheckFittedRkbProjection(const DF& ri) {
  using C = std::complex<double>;
  GtoRequest request(kGtoBackend, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  constexpr DiracOptions dc{.interaction = DiracInteraction::kCoulomb};
  using Fit = FittedJK<C, C>;
  static_assert(Fit::TileRows(n / 2, 139) == 9);
  static_assert(Fit::FactorWorkspace(n / 2, 139, true).elements ==
                20 * (n / 2) * (n / 2));
  static_assert(Fit::FactorWorkspace(n / 2, 128, false).elements ==
                2 * (n / 2) * (n / 2));
  constexpr auto lane = Fit::ProjectionWorkspace(n / 2, 9, occ, true);
  static_assert(lane.elements ==
                5 * (n / 2) * (n / 2) + 9 * (3 + 4 * (n / 2) * occ));
  const auto& mol = ri.Molecule();
  Runtime runtime;
  ExecutionContext local(runtime, JKLocalExecution(JKAlgorithm::kDirect,
                                                   EinsumExecutionPolicy{2}));
  {
    const RkbJKPlan plan(mol.View(), request, JKAlgorithm::kDirect,
                         RkbHamiltonian<dc>{}, mol.GetAllocator(), local,
                         mol.ResourceOwner()->AvailableBytes());
    const auto& frame = plan.Frame();
    for (auto pairing : {JKPairing::kGeneral, JKPairing::kKramers}) {
      RkbJKWorkspace work(plan, 1, mol.GetAllocator(), EinsumExecutionPolicy{2},
                          &local, pairing);
      ASSERT_EQ(work.OccupiedColumns(), occ);
      std::array<C, n * occ> coefficients{};
      for (auto i = 0UZ; i < coefficients.size(); ++i) {
        coefficients[i] = {.25 * std::sin(as<double>(i) + 1.),
                           .25 * std::cos(2. * as<double>(i))};
      }
      // The same prepared plan must work before and after breaking time
      // reversal.
      const auto check = [&]() {
        const NDArray<const C, 2> columns(coefficients, {n, occ});
        std::array<C, n * n> density{}, j{}, k{}, ref_j{}, ref_k{};
        const NDArray<C, 2> d(density, {n, n});
        MatmulInto(columns, columns.Adjoint(), d);
        const std::array reference{
            JKOutput<C>{{ref_j, {n, n}}, {ref_k, {n, n}}}};
        const std::array output{JKOutput<C>{{j, {n, n}}, {k, {n, n}}}};
        JKOccupied<C> occupied{columns, 1.};
        std::array input{
            DensityView<C>{frame, d.AsConst(), DensitySymmetry::kHermitian}};
        for (auto level : {DiracCoulombLevel::kLLLL, DiracCoulombLevel::kSSLL,
                           DiracCoulombLevel::kSSSS}) {
          input.front().occupied = nullptr;
          work.Compute(input, reference, true, true, GtoWrite::kAssign, level);
          input.front().occupied = &occupied;
          work.Compute(input, output, true, true, GtoWrite::kAssign, level);
          for (auto i = 0UZ; i < j.size(); ++i) {
            EXPECT_LT(std::abs(j[i] - ref_j[i]), 1e-11);
            EXPECT_LT(std::abs(k[i] - ref_k[i]), 1e-11);
          }
        }
        {
          BudgetAllocator limited(mol.GetAllocator(),
                                  work.ControlledBytes() - 1);
          RkbJKWorkspace smaller(plan, 1, limited.GetAllocator(),
                                 EinsumExecutionPolicy{2}, &local, pairing);
          EXPECT_LT(smaller.ControlledBytes(), work.ControlledBytes());
          EXPECT_EQ(smaller.OccupiedColumns(), occ);
          const auto allocations = limited.Stats().allocations;
          smaller.Compute(input, output);
          EXPECT_EQ(limited.Stats().allocations, allocations);
          for (auto i = 0UZ; i < j.size(); ++i) {
            EXPECT_LT(std::abs(j[i] - ref_j[i]), 1e-11);
            EXPECT_LT(std::abs(k[i] - ref_k[i]), 1e-11);
          }
        }
        occupied.weight = -1;
        const auto before = j;
        EXPECT_THROW(work.Compute(input, output), ArrayError);
        EXPECT_EQ(j, before);
      };
      check();
      if (pairing == JKPairing::kKramers) {
        std::array<std::size_t, n> order{};
        SpinorKramersOrderInto(mol.View(), order, AOFrameLayout::kRkb);
        for (auto i = 0UZ; i < n / 2; ++i) {
          const auto a = order[i] * occ, b = order[i + n / 2] * occ;
          for (auto j = 0UZ; j < occ; j += 2) {
            coefficients[a + j + 1] = -std::conj(coefficients[b + j]);
            coefficients[b + j + 1] = std::conj(coefficients[a + j]);
          }
        }
        check();
        coefficients[1] += .01;
        check();
      }
    }
  }
  local.Close();
  runtime.Shutdown();
}

TEST(DF, WhitenedPauliRowsMatchCoupledShellPanels) {
  using C = std::complex<double>;
  constexpr auto spec = Mole::Create()
                            .Atom("O", 0, 0, 0)
                            .Atom("H", .758, 0, .504)
                            .Atom("H", -.758, 0, .504)
                            .Basis("cc-pvdz")
                            .MaxMemory(128);
  // Deliberately use contracted s,p,d functions on both sides of the fit.
  constexpr auto n = spec.NumAOs(AoRepresentation::kSpherical);
  constexpr auto m = 2 * n, pairs = m * m;
  const auto mol = spec.Build();
  const auto alloc = mol.GetAllocator();
  DF df(mol);
  auto stale = mol.View();
  stale.state_hash.front() ^= 1;
  EXPECT_THROW(df.Build(stale, DFSpace::kRkb), ArrayError);
  EXPECT_THROW((void)df.Factors(), ArrayError);
  df.Build(mol.View(), DFSpace::kRkb, 1e-10, EinsumExecutionPolicy{2});
  const auto& f = df.Factors();
#ifdef AUTOQC_USE_LIBCINT
  GtoDFWorkspace<AoRepresentation::kSpherical> source(
      mol.View(), mol.View(), alloc, mol.MaxMemoryBytes());
  const auto initial = source.Bytes();
  source.PrepareSpinor();
  const auto spinor_bytes = source.Bytes() - initial;
  ASSERT_GT(spinor_bytes, 0U);
  BudgetAllocator budget(alloc, source.PreparationBytes() - sizeof(source));
  GtoDFWorkspace<AoRepresentation::kSpherical> retry(
      mol.View(), mol.View(), budget.GetAllocator(), mol.MaxMemoryBytes());
  {
    const auto reservation =
        budget.ReserveBytes(budget.AvailableBytes() - spinor_bytes + 1);
    ASSERT_TRUE(reservation);
    ASSERT_EQ(budget.AvailableBytes(), spinor_bytes - 1);
    try {
      retry.PrepareSpinor();
      FAIL() << "Expected insufficient spinor workspace";
    } catch (const ArrayError& error) {
      EXPECT_EQ(error.Code(), ArrayErrorCode::kWorkspace);
    }
    EXPECT_EQ(retry.Bytes(), initial);
  }
  retry.PrepareSpinor();
  retry.PrepareSpinor();
  EXPECT_EQ(retry.Bytes(), source.Bytes());
#else
  MDDFWorkspace<> source(mol.View(), mol.View(), alloc, mol.MaxMemoryBytes());
#endif
  std::array<double, n * n> metric{};
  source.MetricInto({metric, {n, n}});
  const AO2MOMetricWorkspace<double> whitening(
      NDArray<const double, 2>(metric, {n, n}), {f.identity, 1}, alloc,
      mol.MaxMemoryBytes(),
      WhiteningOptions{.absolute_cutoff = 1e-10, .relative_cutoff = 0}, 1);
  ASSERT_EQ(f.rank, whitening.Report().rank);
  auto raw = GtoAllocate<C>(alloc, n * pairs);
  ASSERT_TRUE(f.large_from_spatial);
  for (bool small : {false, true}) {
    const auto* coupled = f.Spinor(small).data();
    source.ReadSpinorPairPanelInto(0, {raw.Span(), {n, pairs}}, small);
    double largest = 0.;
    const auto transform = whitening.Transform();
    for (auto q = 0UZ; q < f.rank; ++q) {
      for (auto i = 0UZ; i < pairs; ++i) {
        C expected{};
        for (auto k = 0UZ; k < n; ++k) {
          expected += transform.At({q, k}) * raw.Span()[k * pairs + i];
        }
        largest =
            std::max(largest, std::abs(coupled[q * pairs + i] - expected));
      }
    }
    EXPECT_LT(largest, 1e-10);
  }
  CheckFittedRkbProjection<2 * m, 10>(df);
}

TEST(DF, MetricScratchIsBoundedAndCanReuseTheGauge) {
  using Metric = AO2MOMetricWorkspace<double>;
  constexpr auto bytes = Metric::ScratchBytes(3);
  BudgetAllocator budget(SystemAllocator(), bytes);
  const auto alloc = budget.GetAllocator();
  constexpr std::array<double, 9> initial{4, 0, 0, 0, 0, 0, 0, 0, 1};
  auto data = initial;
  const NDArray<const double, 2> metric(data, {3, 3});
  EXPECT_THROW(Metric::TransformInto(metric, data, alloc, bytes - 1, {}),
               ArrayError);
  EXPECT_EQ(data, initial);
  EXPECT_EQ(budget.Stats().allocations, 0U);
  const auto result = Metric::TransformInto(metric, data, alloc, bytes, {});
  ASSERT_EQ(result.rank, 2U);
  EXPECT_EQ(budget.Stats().peak_bytes, bytes);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  for (auto i = 0UZ; i < 2; ++i) {
    for (auto j = 0UZ; j < 2; ++j) {
      EXPECT_NEAR(
          4 * data[i * 3] * data[j * 3] + data[i * 3 + 2] * data[j * 3 + 2],
          i == j ? 1. : 0., 1e-14);
    }
  }
  data = initial;
  data[4] = -1.;
  const auto indefinite = data;
  EXPECT_THROW(Metric::TransformInto(metric, data, alloc, bytes, {}),
               ArrayError);
  EXPECT_EQ(data, indefinite);
  std::array<double, 10> overlap{};
  EXPECT_THROW(
      Metric::TransformInto({overlap, {3, 3}}, std::span(overlap).subspan(1),
                            alloc, bytes, {}),
      ArrayError);
}

TEST(DF, MolecularFactors) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", .1, .3, .6)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(128)
                       .Build();
  // PySCF 2.9.0 with the same local BSE files. These also detect a path
  // silently using exact integrals for a fitted molecule.
  DF ri(mol), cd(mol);
  EXPECT_THROW((void)ri.Molecule(), ArrayError);
  EXPECT_THROW(cd.BuildCD(-1), ArrayError);
  ri.Build("cc-pvdz-rifit", DFSpace::kRkb);
  cd.BuildCD(1e-11);
  EXPECT_EQ(ri.GetNAux(), 28U);
  DF generated(mol);
  generated.Build("autoaux");
  EXPECT_GT(generated.GetNAux(), 0U);
  EXPECT_LE(cd.MaxResidual(), 1e-11);
  EXPECT_THROW(ri.BuildCD(), ArrayError);
  EXPECT_EQ(mol.View().coulomb, nullptr);
  EXPECT_THROW((void)cd.Factors().Spinor(), ArrayError);
  Runtime runtime(false);
  ExecutionContext context(runtime);
  EXPECT_THROW(
      (void)CoulombCholesky(mol, AoRepresentation::kSpherical, kGtoBackend,
                            1e-9, mol.GetAllocator(), 1, &context),
      ArrayError);
  const auto raw = [&]<class T>(const DF& df, GtoOperator op, std::size_t index,
                                T value) {
    const auto& fitted = df.Molecule();
    GtoRequest request(kGtoBackend, op,
                       std::same_as<T, double> ? AoRepresentation::kSpherical
                                               : AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan plan(request, fitted.View(), GtoSymmetry::kS1,
                       fitted.GetAllocator());
    const auto n = fitted.NumAOs(request.representation);
    std::array<T, 256> eri{};
    const NDArray<T, 4> full(eri, {n, n, n, n});
    EXPECT_THROW(
        plan.Into(mol.View(), full.AsDynamic(), mol.GetAllocator(), context),
        ArrayError);
    plan.Into(fitted.View(), full.AsDynamic(), fitted.GetAllocator(), context);
    EXPECT_NEAR(std::abs(full.data()[index] - value), 0, 1e-10);
    if constexpr (std::same_as<T, double>) {
      const auto& frame = df.Factors().frame;
      const std::array coeff{1., 0., 0., 1.};
      const std::array columns{1UZ, 0UZ};
      const AO2MOSelection<double> c{
          frame, {frame.identity, 1}, {coeff, {2, 2}}, columns};
      std::array<double, 16> transformed{};
      df.AO2MOInto(GeneralAO2MO(c, c, c, c),
                   NDArray<double, 4>(transformed, {2, 2, 2, 2}));
      for (std::size_t i = 0; i < transformed.size(); ++i) {
        EXPECT_NEAR(transformed[i], eri[15 - i], 1e-12);
      }
      const GtoPlan s4(request, fitted.View(), GtoSymmetry::kS4,
                       fitted.GetAllocator());
      const GtoPlan s8(request, fitted.View(), GtoSymmetry::kS8,
                       fitted.GetAllocator());
      std::array<double, 9> matrix{};
      std::array<double, 6> packed{};
      const NDArray<double, 2> pairs(matrix, {3, 3});
      const NDArray<double, 1> triangle(packed, {6});
      s4.Into(fitted.View(), pairs.AsDynamic(), fitted.GetAllocator(), context);
      s8.Into(fitted.View(), triangle.AsDynamic(), fitted.GetAllocator(),
              context);
      EXPECT_THROW(JKPlan<double>(fitted.View(), request, JKAlgorithm::kInCore,
                                  GtoSymmetry::kS4, fitted.GetAllocator(),
                                  context, fitted.MaxMemoryBytes(), matrix),
                   ArrayError);
#ifdef AUTOQC_USE_MD
      request.backend = GtoBackend::kMd;
      request.schwarz_cutoff = 100.;
      WithJK<double, double>(
          fitted, request, JKAlgorithm::kInCore, GtoSymmetry::kS4, 1,
          [&](const AOFrame& ao, auto& work) {
            std::array<double, 4> j{1.}, k{1.};
            const std::array in{DensityView<double>{ao, {coeff, {2, 2}}}};
            const std::array out{JKOutput<double>{{j, {2, 2}}, {k, {2, 2}}}};
            work.Compute(in, out);
            EXPECT_EQ(j, (std::array<double, 4>{}));
            EXPECT_EQ(k, (std::array<double, 4>{}));
          });
#endif
      std::size_t pos = 0;
      for (auto i : {0, 2, 3}) {
        for (auto j : {0, 2, 3}) {
          EXPECT_NEAR(matrix[pos++], eri[i * 4 + j], 1e-12);
        }
      }
      pos = 0;
      for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
          EXPECT_NEAR(packed[pos++], matrix[i * 3 + j], 1e-12);
        }
      }
    }
  };
  raw(ri, GtoOperator::kCoulomb, 5, 0.597546953762188);
  raw(cd, GtoOperator::kCoulomb, 5, 0.597598320881252);
  raw(ri, GtoOperator::kCoulomb, 0, C(.774585682333335));
  raw(ri, GtoOperator::kCoulombSSLL, 0, C(1.1664732103012099));
  raw(ri, GtoOperator::kCoulombSSSS, 51,
      C(-.007595186536233735, .005696389902175303));
  {
    DF dirac(mol);
    dirac.Build(context, "cc-pvdz-rifit", DFSpace::kDirac);
    EXPECT_EQ(dirac.GetNAux(), ri.GetNAux());
    EXPECT_TRUE(dirac.Factors().spin_free.empty());
    EXPECT_THROW((void)dirac.Factors().Spinor(true, true), ArrayError);
    raw(dirac, GtoOperator::kCoulombSSLL, 0, C(1.1664732103012099));
    raw(dirac, GtoOperator::kCoulombSSSS, 51,
        C(-.007595186536233735, .005696389902175303));
  }
  CheckFittedMOPanels(ri);
  CheckFittedRkbProjection<8, 2>(ri);
  DF rkb(mol);
  rkb.BuildCD(context, 1e-14, DFSpace::kRkb);
  raw(rkb, GtoOperator::kCoulombSSSS, 51,
      C(-.0081271961707974, .006095397128098035));
  DF dirac_cd(mol);
  dirac_cd.BuildCD(context, 1e-14, DFSpace::kDirac);
  EXPECT_TRUE(dirac_cd.Factors().spin_free.empty());
  EXPECT_FALSE(dirac_cd.Factors().large_from_spatial);
  raw(dirac_cd, GtoOperator::kCoulombSSSS, 51,
      C(-.0081271961707974, .006095397128098035));
  context.Close();
  runtime.Shutdown();
  // Raw RKB pair factors omit kinetic balance. Check general complex
  // response densities, including both LL/SS cross terms in exchange.
  const auto check_spin = [&]<std::size_t n>() {
    std::array<C, n * n> d{}, j{}, k{};
    for (std::size_t i = 0; i < d.size(); ++i) {
      d[i] = {std::sin(as<double>(i) + 1.), std::cos(2. * as<double>(i))};
    }
    if constexpr (n <= 4) {
      ri.GetJKInto<C>({d, {n, n}}, {j, {n, n}}, {k, {n, n}});
    } else {
      ri.GetJKInto(RkbHamiltonian<>{}, {d, {n, n}}, {j, {n, n}}, {k, {n, n}});
    }
    const auto ll = ri.Factors().Spinor(), ss = ri.Factors().Spinor(true);
    const auto b = DiracOptions{}.SmallScale();
    const auto pair = [&](std::size_t q, std::size_t i, std::size_t a) {
      if constexpr (n == 2) {
        return C{ri.Factors().Real().At({q, i, a})};
      }
      if (i / 4 != a / 4) {
        return C{};
      }
      return i < 4 ? ll.At({q, i, a}) : b * b * ss.At({q, i - 4, a - 4});
    };
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t a = 0; a < n; ++a) {
        C vj{}, vk{};
        for (std::size_t q = 0; q < ri.GetNAux(); ++q) {
          for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t s = 0; s < n; ++s) {
              vj += pair(q, i, a) * pair(q, r, s) * d[s * n + r];
              vk += pair(q, i, r) * pair(q, s, a) * d[r * n + s];
            }
          }
        }
        EXPECT_NEAR(std::abs(j[i * n + a] - vj), 0., 1e-12);
        EXPECT_NEAR(std::abs(k[i * n + a] - vk), 0., 1e-12);
      }
    }
  };
  check_spin.template operator()<2>();
  check_spin.template operator()<4>();
  check_spin.template operator()<8>();
  std::array<double, 4> density{.8, -.4, .2, .6}, j{}, k{};
  ri.GetJKInto<double>({density, {2, 2}}, {j, {2, 2}}, {k, {2, 2}});
  EXPECT_NEAR(
      j[0],
      .8 * .774585682333335 - .2 * .665772146249826 + .6 * .710177298224310,
      1e-10);
  EXPECT_NEAR(
      k[0],
      .8 * .774585682333335 - .2 * .665772146249826 + .6 * .597546953762188,
      1e-10);
  for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
    const auto result = RHF(ri.Molecule())
                            .WithInitialGuess(InitialGuessKind::kCore)
                            .WithJK(algorithm)
                            .Run();
    ASSERT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, -.8063513582034869, 1e-10);
    EXPECT_EQ(result.Molecule().View().coulomb, ri.Molecule().View().coulomb);
  }
  const auto result = [&] {
    DF own(mol);
    own.BuildCD(1e-11);
    return RHF(own.Molecule()).WithInitialGuess(InitialGuessKind::kCore).Run();
  }();
  EXPECT_NEAR(result.Report().energy, -.8063218250088224, 1e-10);
  ASSERT_NE(result.Molecule().View().coulomb, nullptr);
  EXPECT_EQ(result.Molecule().View().coulomb->Rank(), cd.GetNAux());
}

}  // namespace autoqc
