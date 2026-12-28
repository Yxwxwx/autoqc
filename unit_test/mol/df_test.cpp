#include "df.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>

#include <gtest/gtest.h>

#include "ao2mo/factors.hpp"
#include "mol/df.hpp"
#include "mol/md_df.hpp"
#include "scf/jk.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "utils/cast.hpp"
#include "utils/orthogonalization.hpp"

namespace autoqc {

TEST(DF, UncoupledJKMatchesSpinorFactors) {
  using C = std::complex<double>;
  constexpr auto spec = Mole::Create()
                            .Atom("O", 0, 0, 0)
                            .Atom("H", .758, 0, .504)
                            .Atom("H", -.758, 0, .504)
                            .Basis("cc-pvdz")
                            .MaxMemory(128);
  constexpr auto n = spec.NumAOs(AoRepresentation::kSpinor);
  const auto mol = spec.Build();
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

// An arbitrary occupied product need not be time-reversal invariant.
template <std::size_t n, std::size_t occ>
static void CheckFittedRkbProjection(const DF& ri) {
  using C = std::complex<double>;
  GtoRequest request(kGtoBackend, GtoOperator::kCoulomb,
                     AoRepresentation::kSpinor);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  constexpr DiracOptions dc{.interaction = DiracInteraction::kCoulomb};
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
        coefficients[i] = {.25 * std::sin(i + 1.), .25 * std::cos(2. * i)};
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
  df.Build(mol.View(), DFSpace::kRkb, 1e-10, EinsumExecutionPolicy{2});
  const auto& f = df.Factors();
#ifdef AUTOQC_USE_LIBCINT
  GtoDFWorkspace<AoRepresentation::kSpherical> source(
      mol.View(), mol.View(), alloc, mol.MaxMemoryBytes());
  source.PrepareSpinor();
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
      d[i] = {std::sin(i + 1.), std::cos(2. * i)};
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
