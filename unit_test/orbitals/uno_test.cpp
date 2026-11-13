#include "orbitals/uno.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>

#include <gtest/gtest.h>

#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "orbitals/projection.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

#if defined(AUTOQC_TEST_SDK)
#include "scf/dhf.hpp"
#include "scf/rhf.hpp"
#include "scf/uhf.hpp"
#include "utils/resources.hpp"
#endif

namespace autoqc {

#if defined(AUTOQC_TEST_SDK)
TEST(MetricProjector, MolecularDHFNoPairSpaceAndOwningFactorsOutliveSource) {
  using C = std::complex<double>;
  auto projector = [] {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .Basis("sto-3g")
                         .MaxMemory(32)
                         .Build();
    auto mf = DHF(mol);
    mf.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto result = mf.Run();
    EXPECT_TRUE(result.Report().converged);
    const auto electronic = ElectronicOrbitals(result);
    const auto space = electronic.NoPairSpace();
    EXPECT_EQ(space.identity.hamiltonian, result.Identity());
    EXPECT_EQ(space.identity.projector, electronic.identity);
    const auto n = space.frame.dimension, k = space.coefficients.shape()[1];
    auto buffer = AllocateSolverBuffer<C>(mol.GetAllocator(), 2 * n);
    const auto s = result.Overlap();
    const NDArray<C, 2> a(buffer.Span(), {n, 2});
    FillInto(a, C{});
    a.At({0, 0}) = 1.;
    a.At({1, 1}) = 1.;
    NoPairMetricProjector p(mol, space, s, a.AsConst());
    EXPECT_EQ(p.Report().metric_rank, k);
    EXPECT_EQ(p.Report().target_rank, 2U);
    auto scratch =
        AllocateSolverBuffer<C>(mol.GetAllocator(), p.WeightsWorkspace(k));
    auto weights = AllocateSolverBuffer<C>(mol.GetAllocator(), k * k);
    const NDArray<C, 2> w(weights.Span(), {k, k});
    const auto negative =
        result.Coefficients().SliceAxis(1, NDArraySlice::Range(0, k));
    p.WeightsInto(space.frame, negative, w, scratch.Span());
    for (const auto value : weights.Span()) {
      EXPECT_LT(std::abs(value), 1e-12);
    }
    p.WeightsInto(space.frame, space.coefficients, w, scratch.Span());
    double trace = 0;
    for (std::size_t i = 0; i < k; ++i) {
      trace += w.At({i, i}).real();
    }
    EXPECT_NEAR(trace, 2., 1e-10);
    const auto wrong = Mole::Create()
                           .Atom("H", 0, 0, 0)
                           .Atom("H", 0, 0, 1.5)
                           .Bohr()
                           .Basis("sto-3g")
                           .Build();
    EXPECT_THROW((NoPairMetricProjector(wrong, space, s, a.AsConst())),
                 ArrayError);
    return p;
  }();
  const auto frame = projector.Frame();
  const auto rank = projector.Report().target_rank;
  auto scratch = AllocateSolverBuffer<C>(SystemAllocator(),
                                         projector.WeightsWorkspace(rank));
  std::array<C, 4> weights{};
  projector.WeightsInto(frame, projector.Basis(), {weights, {rank, rank}},
                        scratch.Span());
  for (std::size_t i = 0; i < rank; ++i) {
    for (std::size_t j = 0; j < rank; ++j) {
      EXPECT_LT(std::abs(weights[rank * i + j] - C(i == j)), 1e-10);
    }
  }
}
#endif

template <class T>
void CheckUNO(NDArray<const T, 2> s, NDArray<const T, 2> d,
              NDArray<const T, 2> c, std::span<const double> occupations) {
  const auto n = s.shape()[0], rank = occupations.size();
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      std::complex<double> rebuilt{};
      for (std::size_t k = 0; k < rank; ++k) {
        rebuilt += c.At({i, k}) * occupations[k] *
                   std::conj(std::complex<double>(c.At({j, k})));
      }
      EXPECT_LT(std::abs(rebuilt - d.At({i, j})), 1e-10);
    }
  }
  for (std::size_t i = 0; i < rank; ++i) {
    for (std::size_t j = 0; j < rank; ++j) {
      std::complex<double> metric{};
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          metric += std::conj(std::complex<double>(c.At({p, i}))) *
                    s.At({p, q}) * c.At({q, j});
        }
      }
      EXPECT_LT(std::abs(metric - double(i == j)), 1e-11);
    }
  }
}

TEST(UNO, NonorthogonalMetricIndependentAnalyticOccupationsAndNoAllocation) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  std::array<double, 9> s{1, .3, 0, .3, 4.09, .4, 0, .4, 1.04};
  std::array<double, 9> a{}, b{}, c{}, spin{}, total{};
  std::array<double, 3> occ{};
  BudgetAllocator budget(SystemAllocator());
  UNOWorkspace<double> workspace(3, budget.GetAllocator());
  const auto allocations = budget.Stats().allocations;
  for (double cosine : {0., .4, 1.}) {
    const double sine = std::sqrt(1 - cosine * cosine);
    const std::array ca{1., 0., 0.}, cb{cosine - .15 * sine, .5 * sine, 0.};
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        a[3 * i + j] = ca[i] * ca[j];
        b[3 * i + j] = cb[i] * cb[j];
        total[3 * i + j] = a[3 * i + j] + b[3 * i + j];
      }
    }
    const std::array densities{DensityView<double>{frame, {a, {3, 3}}},
                               DensityView<double>{frame, {b, {3, 3}}}};
    const auto report = workspace.Compute(frame, {s, {3, 3}}, densities,
                                          {{c, {3, 3}}, {spin, {3, 3}}, occ});
    EXPECT_EQ(report.rank, 3U);
    EXPECT_NEAR(occ[0], 1 + cosine, 1e-12);
    EXPECT_NEAR(occ[1], 1 - cosine, 1e-12);
    EXPECT_NEAR(occ[2], 0, 1e-12);
    EXPECT_NEAR(report.electrons, 2, 1e-12);
    EXPECT_NEAR(report.retained_electrons, 2, 1e-12);
    EXPECT_NEAR(report.spin_squared, 1 - cosine * cosine, 1e-12);
    EXPECT_LT(report.reconstruction_error, 1e-12);
    EXPECT_LT(report.orthogonality_error, 1e-12);
    for (std::size_t i = 0; i < 9; ++i) {
      EXPECT_NEAR(spin[i], a[i] - b[i], 1e-14);
    }
    CheckUNO<double>({s, {3, 3}}, {total, {3, 3}}, {c, {3, 3}}, occ);
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_EQ(budget.Stats().live_bytes + sizeof(workspace), workspace.Bytes());
}

#if defined(AUTOQC_TEST_SDK)

TEST(UNO, OwnsResultAfterSCFAndMoleculeDieAndSupportsBrokenSymmetry) {
  const auto uno = [] {
    const auto mol = Mole::Create()
                         .Atom("Li", 0, 0, 0)
                         .Bohr()
                         .Basis("sto-3g")
                         .MaxMemory(32)
                         .Build();
    const auto result =
        UHF(mol).WithSpin(1).WithBackend(GtoBackend::kLibcint).Run();
    EXPECT_TRUE(result.Report().converged);
    return MakeUNOs(result);
  }();
  EXPECT_NEAR(uno.Report().electrons, 3, 1e-10);
  EXPECT_NEAR(uno.Report().retained_electrons, 3, 1e-10);
  EXPECT_LT(uno.Report().reconstruction_error, 1e-10);
  EXPECT_TRUE(uno.SourceConverged());
  EXPECT_EQ(uno.Coefficients().shape()[1], uno.Occupations().size());
  EXPECT_NEAR(uno.Occupations()[1], 1, 1e-10);
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 4.)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(32)
                       .Build();
  const auto reference =
      UHF(mol).WithSpin(0).WithBackend(GtoBackend::kLibcint).Run();
  const auto restricted = MakeUNOs(reference);
  EXPECT_NEAR(restricted.Occupations()[0], 2, 1e-10);
  std::array<double, 4> a{1 / reference.Overlap().At({0, 0}), 0, 0, 0};
  std::array<double, 4> b{0, 0, 0, 1 / reference.Overlap().At({1, 1})};
  const std::array densities{
      DensityView<double>{reference.Frame(), {a, {2, 2}}},
      DensityView<double>{reference.Frame(), {b, {2, 2}}}};
  const auto broken = UHF(mol)
                          .WithSpin(0)
                          .WithBackend(GtoBackend::kLibcint)
                          .WithInitialDensity(densities)
                          .Run();
  ASSERT_TRUE(broken.Report().converged);
  const auto natural = MakeUNOs(broken);
  EXPECT_GT(natural.Occupations()[1], .8);
  EXPECT_LT(natural.Occupations()[0], 1.2);
  EXPECT_LT(natural.Report().reconstruction_error, 1e-11);
  EXPECT_GT(natural.Report().spin_squared, .9);
  SCFOptions options;
  options.max_cycles = 1;
  const auto unfinished =
      UHF(mol).WithOptions(options).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_FALSE(unfinished.Report().converged);
  EXPECT_THROW(MakeUNOs(unfinished), ArrayError);
  EXPECT_FALSE(
      MakeUNOs(unfinished, {.allow_unconverged = true}).SourceConverged());
  const auto rhf = RHF(mol).WithBackend(GtoBackend::kLibcint).Run();
  EXPECT_THROW(MakeUNOs(rhf), ArrayError);
}
#endif

}  // namespace autoqc
