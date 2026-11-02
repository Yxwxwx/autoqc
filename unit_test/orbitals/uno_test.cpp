#include "orbitals/uno.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>

#include <gtest/gtest.h>

#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/selection.hpp"
#include "orbitals/projection.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "utils/kramers.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

#if defined(AUTOQC_TEST_SDK)
#include "orbitals/atomic.hpp"
#include "scf/dhf.hpp"
#include "scf/rhf.hpp"
#include "scf/uhf.hpp"
#include "utils/resources.hpp"
#endif

namespace autoqc {

TEST(KramersSubspace, IndependentDenseOracleAndNonunitaryColumnGauge) {
  using C = std::complex<double>;
  const std::array<std::size_t, 4> order{1, 3, 0, 2};
  const double q = 1 / std::sqrt(2.);
  const std::array<C, 8> base{0., q, q, 0., 0., C(0, -q), C(0, q), 0.};
  const std::array<C, 4> gauge{1., C(.3, .2), 0., 2.},
      inverse_adjoint{1., 0., C(-.15, .1), .5};
  std::array<C, 8> b{}, d{};
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      for (std::size_t k = 0; k < 2; ++k) {
        b[2 * i + j] += base[2 * i + k] * gauge[2 * k + j];
        d[2 * i + j] += base[2 * i + k] * inverse_adjoint[2 * k + j];
      }
    }
  }
  std::array<C, 16> p{}, theta{};
  theta[4 * 0 + 1] = 1.;
  theta[4 * 2 + 3] = 1.;
  theta[4 * 1 + 0] = -1.;
  theta[4 * 3 + 2] = -1.;
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      for (std::size_t k = 0; k < 2; ++k) {
        p[4 * i + j] += b[2 * i + k] * std::conj(d[2 * j + k]);
      }
    }
  }
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      C reversed{};
      for (std::size_t k = 0; k < 4; ++k) {
        for (std::size_t l = 0; l < 4; ++l) {
          reversed += theta[4 * i + k] * std::conj(p[4 * k + l]) *
                      std::conj(theta[4 * j + l]);
        }
      }
      EXPECT_LT(std::abs(reversed - p[4 * i + j]), 1e-12);
    }
  }
  BudgetAllocator budget(SystemAllocator());
  auto scratch = AllocateSolverBuffer<C>(budget.GetAllocator(),
                                         KramersSubspaceWorkspace(4, 2));
  const auto allocations = budget.Stats().allocations;
  const auto report =
      KramersSubspaceDefect(order, {b, {4, 2}}, {d, {4, 2}}, scratch.Span());
  EXPECT_LT(report.basis_defect, 1e-12);
  EXPECT_LT(report.dual_defect, 1e-12);
  EXPECT_LT(report.duality_defect, 1e-12);
  const auto bv = NDArray<const C, 2>(b, {4, 2})
                      .SliceAxis(0, NDArraySlice::Range({}, {}, -1))
                      .Conjugate();
  const auto dv = NDArray<const C, 2>(d, {4, 2})
                      .SliceAxis(0, NDArraySlice::Range({}, {}, -1))
                      .Conjugate();
  const std::array<std::size_t, 4> reverse_order{2, 0, 3, 1};
  const auto reversed =
      KramersSubspaceDefect(reverse_order, bv, dv, scratch.Span());
  EXPECT_LT(reversed.basis_defect, 1e-12);
  EXPECT_LT(reversed.dual_defect, 1e-12);
  EXPECT_LT(reversed.duality_defect, 1e-12);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(KramersSubspace, RejectsNonclosedFactorsAndInvalidScratchOrPermutation) {
  using C = std::complex<double>;
  const std::array<std::size_t, 4> order{0, 1, 2, 3};
  std::array<C, 8> b{1., 0., 0., 1., 0., 0., 0., 0.}, d = b;
  auto scratch = AllocateSolverBuffer<C>(SystemAllocator(),
                                         KramersSubspaceWorkspace(4, 2));
  const auto report =
      KramersSubspaceDefect(order, {b, {4, 2}}, {d, {4, 2}}, scratch.Span());
  EXPECT_GT(report.basis_defect, .5);
  EXPECT_GT(report.dual_defect, .5);
  EXPECT_EQ(report.duality_defect, 0.);
  d[0] = 2.;
  EXPECT_GT(
      KramersSubspaceDefect(order, {b, {4, 2}}, {d, {4, 2}}, scratch.Span())
          .duality_defect,
      .5);
  d = b;
  const auto saved_b = b, saved_d = d;
  EXPECT_THROW(KramersSubspaceDefect(order, {b, {4, 2}}, {d, {4, 2}},
                                     scratch.Span().first(scratch.Size() - 1)),
               ArrayError);
  const std::array<std::size_t, 4> duplicate{0, 0, 2, 3},
      out_of_range{0, 1, 2, 4};
  EXPECT_THROW(KramersSubspaceDefect(duplicate, {b, {4, 2}}, {d, {4, 2}},
                                     scratch.Span()),
               ArrayError);
  EXPECT_THROW(KramersSubspaceDefect(out_of_range, {b, {4, 2}}, {d, {4, 2}},
                                     scratch.Span()),
               ArrayError);
  EXPECT_THROW(KramersSubspaceWorkspace(4, 1), ArrayError);
  EXPECT_THROW(KramersSubspaceWorkspace(3, 2), ArrayError);
  EXPECT_THROW(
      KramersSubspaceWorkspace(std::numeric_limits<std::size_t>::max() - 1, 2),
      ArrayError);
  std::ranges::copy(b, scratch.Span().begin());
  EXPECT_THROW(KramersSubspaceDefect(order, {scratch.Span().first(8), {4, 2}},
                                     {d, {4, 2}}, scratch.Span()),
               ArrayError);
  EXPECT_EQ(b, saved_b);
  EXPECT_EQ(d, saved_d);
  b[0] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(
      KramersSubspaceDefect(order, {b, {4, 2}}, {d, {4, 2}}, scratch.Span()),
      ArrayError);
  const NDArray<const C, 2> empty(std::span<const C>{}, {0, 0});
  EXPECT_EQ(KramersSubspaceDefect({}, empty, empty, {}).basis_defect, 0.);
  const NDArray<const C, 2> no_targets(std::span<const C>{}, {4, 0});
  EXPECT_EQ(KramersSubspaceDefect(order, no_targets, no_targets, scratch.Span())
                .dual_defect,
            0.);
}

TEST(MetricProjector, NoPairRestrictsComplexTargetsWithIndependentDenseOracle) {
  using C = std::complex<double>;
  const AOFrame frame{{},
                      AoRepresentation::kSpinor,
                      4,
                      AOFrameLayout::kRkb,
                      .5 / 137.03599967994};
  const std::array<double, 4> weights{2., 3., .2, .1};
  std::array<C, 16> metric{}, orbitals{};
  std::array<C, 8> electronic{}, targets{};
  std::array<C, 4> v{};
  for (std::size_t i = 0; i < 4; ++i) {
    metric[4 * i + i] = weights[i];
  }
  for (std::size_t p = 0; p < 2; ++p) {
    electronic[2 * p + p] = .6 / std::sqrt(weights[p]);
    electronic[2 * (p + 2) + p] = C(0, .8 / std::sqrt(weights[p + 2]));
    orbitals[4 * p + p + 2] = .8 / std::sqrt(weights[p]);
    orbitals[4 * (p + 2) + p + 2] = C(0, -.6 / std::sqrt(weights[p + 2]));
  }
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t p = 0; p < 2; ++p) {
      orbitals[4 * i + p] = electronic[2 * i + p];
    }
    v[i] = 1.2 * electronic[2 * i] + C(.3, .4) * electronic[2 * i + 1];
    targets[2 * i] =
        v[i] + 2. * orbitals[4 * i + 2] - C(1, 1) * orbitals[4 * i + 3];
    targets[2 * i + 1] = 2. * targets[2 * i];
  }
  BudgetAllocator budget(SystemAllocator());
  NoPairSpaceView<C> space{frame, {}, {electronic, {4, 2}}};
  space.identity.projector[0] = 3;
  NoPairMetricProjector projector(space, {metric, {4, 4}}, {targets, {4, 2}},
                                  budget.GetAllocator());
  ASSERT_EQ(projector.Report().metric_rank, 2U);
  ASSERT_EQ(projector.Report().target_rank, 1U);
  ASSERT_TRUE(projector.NoPairIdentity());
  EXPECT_EQ(*projector.NoPairIdentity(), space.identity);
  auto scratch = AllocateSolverBuffer<C>(
      budget.GetAllocator(),
      std::max(projector.ApplyWorkspace(4), projector.WeightsWorkspace(4)));
  std::array<C, 16> applied{}, w{};
  const auto allocations = budget.Stats().allocations;
  const NDArray<const C, 2> coefficients(orbitals, {4, 4});
  projector.ApplyInto(frame, coefficients, {applied, {4, 4}}, scratch.Span());
  const auto out = NDArray<C, 2>(w, {4, 4}).TransposeView({1, 0});
  projector.WeightsInto(frame, coefficients, out, scratch.Span());
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      C pc{}, wc{}, square{}, sp{}, adjoint{};
      for (std::size_t k = 0; k < 4; ++k) {
        const C pik = v[i] * std::conj(v[k]) * weights[k] / 1.69;
        pc += pik * orbitals[4 * k + j];
        for (std::size_t l = 0; l < 4; ++l) {
          wc += std::conj(orbitals[4 * k + i]) * weights[k] * v[k] *
                std::conj(v[l]) * weights[l] * orbitals[4 * l + j] / 1.69;
        }
        C pkj{};
        for (std::size_t r = 0; r < projector.Report().target_rank; ++r) {
          pkj += projector.Basis().At({k, r}) *
                 std::conj(projector.Dual().At({j, r}));
        }
        square += pik * pkj;
      }
      const C expected = v[i] * std::conj(v[j]) * weights[j] / 1.69;
      for (std::size_t r = 0; r < projector.Report().target_rank; ++r) {
        sp += weights[i] * projector.Basis().At({i, r}) *
              std::conj(projector.Dual().At({j, r}));
        adjoint += projector.Dual().At({i, r}) *
                   std::conj(projector.Basis().At({j, r})) * weights[j];
      }
      EXPECT_LT(std::abs(applied[4 * i + j] - pc), 1e-12);
      EXPECT_LT(std::abs(out.At({i, j}) - wc), 1e-12);
      EXPECT_LT(std::abs(square - expected), 1e-12);
      EXPECT_LT(std::abs(sp - adjoint), 1e-12);
      if (i >= 2 || j >= 2) {
        EXPECT_LT(std::abs(out.At({i, j})), 1e-12);
      }
    }
  }
  EXPECT_NEAR((out.At({0, 0}) + out.At({1, 1})).real(), 1., 1e-12);
  EXPECT_LT(std::abs(out.At({0, 0}) * out.At({1, 1}) -
                     out.At({0, 1}) * out.At({1, 0})),
            1e-12);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  const auto sea = coefficients.SliceAxis(1, NDArraySlice::Range(2, 3));
  NoPairMetricProjector absent(space, {metric, {4, 4}}, sea,
                               budget.GetAllocator());
  EXPECT_EQ(absent.Report().target_rank, 0U);
  EXPECT_THROW((MetricProjector<C>(frame, {metric, {4, 4}}, {targets, {4, 2}},
                                   budget.GetAllocator())),
               ArrayError);
}

TEST(MetricProjector, NoPairPreflightResourcesEmptyTargetsAndStridedSpace) {
  using C = std::complex<double>;
  const AOFrame frame{
      {}, AoRepresentation::kSpinor, 4, AOFrameLayout::kRkb, .01};
  std::array<C, 16> s{1., 0., 0., 0., 0., 1., 0., 0.,
                      0., 0., 1., 0., 0., 0., 0., 1.};
  std::array<C, 8> e{1., 0., 0., C(0, 1), 0., 0., 0., 0.};
  std::array<C, 4> a{1., 1., 2., 3.}, b{}, d{};
  BudgetAllocator budget(SystemAllocator());
  auto work = MetricProjectorWorkspace<C>::ForNoPairFactors(
      frame, 1, budget.GetAllocator());
  NoPairSpaceView<C> space{
      frame, {}, NDArray<const C, 2>(e, {4, 2}).Conjugate()};
  const auto allocations = budget.Stats().allocations;
  const auto compute = [&] {
    return work.ComputeFactors(space, {s, {4, 4}}, {a, {4, 1}}, {b, {4, 1}},
                               {d, {4, 1}});
  };
  ASSERT_EQ(compute().target_rank, 1U);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  const auto saved_b = b, saved_d = d;
  space.frame.identity[0] ^= 1;
  EXPECT_THROW(compute(), ArrayError);
  space.frame = frame;
  e[0] = 2.;
  EXPECT_THROW(compute(), ArrayError);
  e[0] = 1.;
  e[1] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(compute(), ArrayError);
  e[1] = 0.;
  EXPECT_EQ(b, saved_b);
  EXPECT_EQ(d, saved_d);
  const auto valid = space;
  space.coefficients = {std::span<const C>{}, {4, 0}};
  EXPECT_THROW(compute(), ArrayError);
  std::array<C, 12> too_many{};
  space.coefficients = {too_many, {4, 3}};
  EXPECT_THROW(compute(), ArrayError);
  space = valid;
  EXPECT_THROW(work.ComputeFactors(frame, {s, {4, 4}}, {a, {4, 1}}, {b, {4, 1}},
                                   {d, {4, 1}}),
               ArrayError);
  EXPECT_THROW(
      work.ComputeFactors(space, {s, {4, 4}}, {a, {4, 1}},
                          {std::span(e).first(4), {4, 1}}, {d, {4, 1}}),
      ArrayError);
  EXPECT_EQ(e[0], C(1));
  EXPECT_EQ(b, saved_b);
  EXPECT_EQ(d, saved_d);
  EXPECT_THROW((MetricProjectorWorkspace<C>::ForNoPairFactors(
                   frame, 1, budget.GetAllocator(), work.Bytes() - 1)),
               ArrayError);
  auto reversed = space;
  reversed.coefficients =
      space.coefficients.SliceAxis(0, NDArraySlice::Range({}, {}, -1));
  NoPairMetricProjector p(reversed, {s, {4, 4}}, {a, {4, 1}},
                          budget.GetAllocator());
  EXPECT_EQ(p.Report().target_rank, 1U);
  auto scratch =
      AllocateSolverBuffer<C>(budget.GetAllocator(), p.ApplyWorkspace(1));
  const auto saved = b;
  EXPECT_THROW(p.ApplyInto(frame, {a, {4, 1}}, {b, {4, 1}},
                           scratch.Span().first(scratch.Size() - 1)),
               ArrayError);
  EXPECT_EQ(b, saved);
  EXPECT_THROW(p.ApplyInto(frame, {a, {4, 1}}, {a, {4, 1}}, scratch.Span()),
               ArrayError);
  NoPairMetricProjector empty(space, {s, {4, 4}},
                              {std::span<const C>{}, {4, 0}},
                              budget.GetAllocator());
  EXPECT_EQ(empty.Report().metric_rank, 2U);
  EXPECT_EQ(empty.Report().target_rank, 0U);
  a.fill(0.);
  NoPairMetricProjector zero(space, {s, {4, 4}}, {a, {4, 1}},
                             budget.GetAllocator());
  EXPECT_EQ(zero.Report().target_rank, 0U);
  auto wrong = frame;
  wrong.layout = AOFrameLayout::kNative;
  EXPECT_THROW((MetricProjectorWorkspace<C>::ForNoPairFactors(
                   wrong, 1, budget.GetAllocator())),
               ArrayError);
  const auto total = p.Bytes() + work.Bytes();
  NoPairMetricProjector exact(reversed, {s, {4, 4}}, {a, {4, 1}},
                              budget.GetAllocator(), total);
  EXPECT_EQ(exact.Report().target_rank, 0U);
  const auto before = budget.Stats().live_bytes;
  EXPECT_THROW((NoPairMetricProjector(reversed, {s, {4, 4}}, {a, {4, 1}},
                                      budget.GetAllocator(), total - 1)),
               ArrayError);
  EXPECT_EQ(budget.Stats().live_bytes, before);
}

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

TEST(MetricProjector, ComplexRankOneIndependentFormulaAndNoAllocation) {
  using C = std::complex<double>;
  const AOFrame frame{{}, AoRepresentation::kSpinor, 2};
  const std::array<C, 4> s{2., C(0, .2), C(0, -.2), 1.};
  // Two dependent columns; the oracle below never calls production indexing.
  const std::array<C, 4> a{1., 2., C(0, 1), C(0, 2)};
  std::array<C, 4> p{};
  BudgetAllocator budget(SystemAllocator());
  MetricProjectorWorkspace<C> work(frame, 2, budget.GetAllocator());
  const auto allocations = budget.Stats().allocations;
  const auto report =
      work.Compute(frame, {s, {2, 2}}, {a, {2, 2}}, {p, {2, 2}});
  EXPECT_EQ(report.metric_rank, 2U);
  EXPECT_EQ(report.target_rank, 1U);
  const std::array<C, 2> v{1., C(0, 1)};
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      C dual{}, square{}, sp{}, adjoint{};
      for (std::size_t k = 0; k < 2; ++k) {
        dual += std::conj(v[k]) * s[2 * k + j];
        square += p[2 * i + k] * p[2 * k + j];
        sp += s[2 * i + k] * p[2 * k + j];
        adjoint += std::conj(p[2 * k + i]) * s[2 * k + j];
      }
      EXPECT_LT(std::abs(p[2 * i + j] - v[i] * dual / 2.6), 1e-12);
      EXPECT_LT(std::abs(square - p[2 * i + j]), 1e-12);
      EXPECT_LT(std::abs(sp - adjoint), 1e-12);
    }
  }
  const auto before = p;
  auto wrong = frame;
  wrong.identity[0] ^= 1;
  EXPECT_THROW(work.Compute(wrong, {s, {2, 2}}, {a, {2, 2}}, {p, {2, 2}}),
               ArrayError);
  EXPECT_EQ(p, before);
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
}

TEST(MetricProjector, SingularValueCutoffAndStridedViews) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  std::array<double, 9> s{1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<double, 6> a{1, 0, 0, 1e-8, 0, 0};
  std::array<double, 9> p{};
  MetricProjectorWorkspace<double> work(frame, 2, SystemAllocator());
  const NDArray<const double, 2> target(a, {3, 2});
  const auto reversed = target.SliceAxis(0, NDArraySlice::Range({}, {}, -1));
  const auto out = NDArray<double, 2>(p, {3, 3}).TransposeView({1, 0});
  auto report = work.Compute(frame, {s, {3, 3}}, reversed, out, 1e-12, 1e-7);
  EXPECT_EQ(report.target_rank, 1U);
  EXPECT_NEAR(p[8], 1., 1e-12);
  EXPECT_NEAR(p[4], 0., 1e-12);
  report = work.Compute(frame, {s, {3, 3}}, reversed, out, 1e-12, 1e-9);
  EXPECT_EQ(report.target_rank, 2U);
  EXPECT_NEAR(p[8], 1., 1e-12);
  EXPECT_NEAR(p[4], 1., 1e-12);
  EXPECT_NEAR(p[0], 0., 1e-12);
  a[0] = std::numeric_limits<double>::quiet_NaN();
  const auto before = p;
  EXPECT_THROW(work.Compute(frame, {s, {3, 3}}, reversed, out), ArrayError);
  EXPECT_EQ(p, before);
}

TEST(MetricProjector, RetainedMetricEmptyTargetsAndFailurePreserveOutput) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 2};
  std::array<double, 4> s{2., 0., 0., 0.}, a{1., 0., 3., 1.}, p{};
  MetricProjectorWorkspace<double> work(frame, 2, SystemAllocator());
  const auto report =
      work.Compute(frame, {s, {2, 2}}, {a, {2, 2}}, {p, {2, 2}});
  EXPECT_EQ(report.metric_rank, 1U);
  EXPECT_EQ(report.target_rank, 1U);
  EXPECT_NEAR(p[0], 1., 1e-12);
  for (std::size_t i = 1; i < 4; ++i) {
    EXPECT_NEAR(p[i], 0., 1e-12);
  }
  p.fill(7.);
  s[3] = -1.;
  EXPECT_THROW(work.Compute(frame, {s, {2, 2}}, {a, {2, 2}}, {p, {2, 2}}),
               ArrayError);
  EXPECT_EQ(p, (std::array{7., 7., 7., 7.}));
  s[3] = 1.;
  EXPECT_THROW(work.Compute(frame, {s, {2, 2}}, {a, {2, 2}}, {s, {2, 2}}),
               ArrayError);
  EXPECT_THROW(
      (MetricProjectorWorkspace<double>(frame, 2, SystemAllocator(), 1)),
      ArrayError);
  const std::array<double, 4> identity{1, 0, 0, 1};
  const std::array<double, 4> huge{1e308, 1e308, 1e308, 1e308};
  EXPECT_THROW(
      work.Compute(frame, {identity, {2, 2}}, {huge, {2, 2}}, {p, {2, 2}}),
      ArrayError);
  EXPECT_EQ(p, (std::array{7., 7., 7., 7.}));
  MetricProjectorWorkspace<double> empty(frame, 0, SystemAllocator());
  const auto zero = empty.Compute(
      frame, {s, {2, 2}}, {std::span<const double>{}, {2, 0}}, {p, {2, 2}});
  EXPECT_EQ(zero.target_rank, 0U);
  EXPECT_EQ(p, (std::array<double, 4>{}));
}

TEST(MetricProjector, LowRankComplexApplyWeightsAndFailureAtomicity) {
  using C = std::complex<double>;
  const AOFrame frame{{}, AoRepresentation::kSpinor, 2};
  const std::array<C, 4> s{2., C(0, .2), C(0, -.2), 1.};
  const std::array<C, 4> a{1., 2., C(0, 1), C(0, 2)};
  BudgetAllocator budget(SystemAllocator());
  const MetricProjector<C> projector(frame, {s, {2, 2}}, {a, {2, 2}},
                                     budget.GetAllocator());
  ASSERT_EQ(projector.Report().target_rank, 1U);
  EXPECT_EQ(projector.Bytes(), sizeof(projector) + budget.Stats().live_bytes);
  const auto b = projector.Basis(), d = projector.Dual();
  C norm{};
  for (std::size_t i = 0; i < 2; ++i) {
    norm += std::conj(b.At({i, 0})) * d.At({i, 0});
  }
  EXPECT_LT(std::abs(norm - C{1}), 1e-12);
  const std::array<C, 4> raw{C(1, -.4), C(.2, .3), C(-.6, .8), C(.5, -.7)};
  const auto c = NDArray<const C, 2>(raw, {2, 2})
                     .SliceAxis(0, NDArraySlice::Range({}, {}, -1))
                     .Conjugate();
  std::array<C, 4> applied{}, weights{};
  const auto out = NDArray<C, 2>(weights, {2, 2}).TransposeView({1, 0});
  auto scratch = AllocateSolverBuffer<C>(
      budget.GetAllocator(),
      std::max(projector.ApplyWorkspace(2), projector.WeightsWorkspace(2)));
  const auto allocations = budget.Stats().allocations;
  for (int repeat = 0; repeat < 2; ++repeat) {
    projector.ApplyInto(frame, c, {applied, {2, 2}}, scratch.Span());
    projector.WeightsInto(frame, c, out, scratch.Span());
    // Independent rank-one formula: P=v(v^dagger S)/(v^dagger S v).
    const std::array<C, 2> v{1., C(0, 1)};
    std::array<C, 2> z{};
    for (std::size_t j = 0; j < 2; ++j) {
      for (std::size_t q = 0; q < 2; ++q) {
        for (std::size_t r = 0; r < 2; ++r) {
          z[j] += std::conj(v[q]) * s[2 * q + r] * c.At({r, j});
        }
      }
      for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_LT(std::abs(applied[2 * i + j] - v[i] * z[j] / 2.6), 1e-12);
      }
    }
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        EXPECT_LT(std::abs(out.At({i, j}) - std::conj(z[i]) * z[j] / 2.6),
                  1e-12);
      }
    }
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  const auto before = weights;
  auto wrong = frame;
  wrong.identity[0] ^= 1;
  EXPECT_THROW(projector.WeightsInto(wrong, c, out, scratch.Span()),
               ArrayError);
  EXPECT_THROW(projector.WeightsInto(
                   frame, c, out,
                   scratch.Span().first(projector.WeightsWorkspace(2) - 1)),
               ArrayError);
  EXPECT_THROW(projector.WeightsInto(
                   frame, c, {scratch.Span().first(4), {2, 2}}, scratch.Span()),
               ArrayError);
  EXPECT_EQ(weights, before);
  auto bad = raw;
  bad[0] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(projector.WeightsInto(frame, {bad, {2, 2}}, out, scratch.Span()),
               ArrayError);
  EXPECT_EQ(weights, before);
  EXPECT_THROW(
      projector.ApplyWorkspace(std::numeric_limits<std::size_t>::max()),
      ArrayError);
  EXPECT_THROW(projector.ApplyInto(frame, {applied, {2, 2}}, {applied, {2, 2}},
                                   scratch.Span()),
               ArrayError);
}

TEST(MetricProjector, FactorWorkspaceRankLossStridesAndBudget) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  const std::array<double, 9> s{2, 0, 0, 0, 1, 0, 0, 0, 0};
  const std::array<double, 6> a{1, 2, 0, 0, 4, 3};
  std::array<double, 6> b{}, d{};
  BudgetAllocator budget(SystemAllocator());
  auto work = MetricProjectorWorkspace<double>::ForFactors(
      frame, 2, budget.GetAllocator());
  const auto allocations = budget.Stats().allocations;
  const auto bout = NDArray<double, 2>(b, {2, 3}).TransposeView({1, 0});
  const auto dout = NDArray<double, 2>(d, {3, 2}).SliceAxis(
      0, NDArraySlice::Range({}, {}, -1));
  const auto report =
      work.ComputeFactors(frame, {s, {3, 3}}, {a, {3, 2}}, bout, dout);
  EXPECT_EQ(report.metric_rank, 2U);
  ASSERT_EQ(report.target_rank, 1U);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(bout.At({i, 1}), 0, 1e-14);
    EXPECT_NEAR(dout.At({i, 1}), 0, 1e-14);
    EXPECT_NEAR(std::abs(bout.At({i, 0})), i == 0 ? 1 / std::sqrt(2.) : 0,
                1e-12);
    EXPECT_NEAR(dout.At({i, 0}), i == 0 ? 2 * bout.At({0, 0}) : 0, 1e-12);
  }
  EXPECT_EQ(budget.Stats().allocations, allocations);
  EXPECT_EQ(work.Bytes(), sizeof(work) + budget.Stats().live_bytes);
  EXPECT_THROW(work.ComputeFactors(frame, {s, {3, 3}}, {a, {3, 2}}, bout, bout),
               ArrayError);
  const auto before = b;
  EXPECT_THROW(work.ComputeFactors(frame, {s, {3, 3}}, {a, {3, 2}}, bout, dout,
                                   1e-12, 1),
               ArrayError);
  EXPECT_EQ(b, before);
  EXPECT_THROW((MetricProjectorWorkspace<double>::ForFactors(
                   frame, 2, SystemAllocator(), work.Bytes() - 1)),
               ArrayError);
  EXPECT_NO_THROW((MetricProjectorWorkspace<double>::ForFactors(
      frame, 2, SystemAllocator(), work.Bytes())));
  const MetricProjector<double> projector(frame, {s, {3, 3}}, {a, {3, 2}},
                                          SystemAllocator());
  const auto exact = projector.Bytes() + work.Bytes();
  EXPECT_NO_THROW((MetricProjector<double>(frame, {s, {3, 3}}, {a, {3, 2}},
                                           SystemAllocator(), exact)));
  EXPECT_THROW((MetricProjector<double>(frame, {s, {3, 3}}, {a, {3, 2}},
                                        SystemAllocator(), exact - 1)),
               ArrayError);
  auto rkb = frame;
  rkb.representation = AoRepresentation::kSpinor;
  rkb.layout = AOFrameLayout::kRkb;
  EXPECT_THROW(
      (MetricProjectorWorkspace<double>::ForFactors(rkb, 2, SystemAllocator())),
      ArrayError);
}

TEST(MetricProjector, OccupiedVirtualWeightsAndEmptySubspaces) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  const std::array<double, 9> s{4, 0, 0, 0, 1, 0, 0, 0, 9};
  const std::array<double, 3> a{.5, 0, 0};
  const MetricProjector<double> projector(frame, {s, {3, 3}}, {a, {3, 1}},
                                          SystemAllocator());
  // S-orthonormal columns; separate occupied (one) and virtual (two) blocks.
  const double t = 1 / std::sqrt(2.);
  const std::array<double, 9> c{.5 * t, .5 * t, 0, t, -t, 0, 0, 0, 1. / 3};
  const NDArray<const double, 2> orbitals(c, {3, 3});
  auto scratch = AllocateSolverBuffer<double>(SystemAllocator(),
                                              projector.WeightsWorkspace(2));
  std::array<double, 4> w{};
  projector.WeightsInto(frame, orbitals.SliceAxis(1, NDArraySlice::Range(0, 1)),
                        {std::span(w).first(1), {1, 1}}, scratch.Span());
  EXPECT_NEAR(w[0], .5, 1e-12);
  projector.WeightsInto(frame, orbitals.SliceAxis(1, NDArraySlice::Range(1, 3)),
                        {w, {2, 2}}, scratch.Span());
  EXPECT_NEAR(w[0], .5, 1e-12);
  EXPECT_NEAR(w[1], 0, 1e-12);
  EXPECT_NEAR(w[2], 0, 1e-12);
  EXPECT_NEAR(w[3], 0, 1e-12);
  const MetricProjector<double> empty(frame, {s, {3, 3}},
                                      {std::span<const double>{}, {3, 0}},
                                      SystemAllocator());
  auto empty_scratch = AllocateSolverBuffer<double>(SystemAllocator(),
                                                    empty.WeightsWorkspace(3));
  std::array<double, 9> zero{};
  zero.fill(7);
  empty.WeightsInto(frame, orbitals, {zero, {3, 3}}, empty_scratch.Span());
  EXPECT_EQ(zero, (std::array<double, 9>{}));
  const AOFrame none{{}, AoRepresentation::kSpherical, 0};
  const MetricProjector<double> n0(none, {std::span<const double>{}, {0, 0}},
                                   {std::span<const double>{}, {0, 0}},
                                   SystemAllocator());
  EXPECT_EQ(n0.Report().target_rank, 0U);
  n0.ApplyInto(none, {std::span<const double>{}, {0, 0}},
               {std::span<double>{}, {0, 0}}, {});
}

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

TEST(UNO, ComplexGaugeNegativeStrideAndDegenerateProjector) {
  using C = std::complex<double>;
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  const std::array<double, 9> real_s{1, .3, 0, .3, 4.09, .4, 0, .4, 1.04};
  const std::array<C, 3> phases{1., C(0, 1), std::polar(1., .7)};
  const std::array<double, 3> ca{1., 0., 0.}, cb{-.15, .5, 0.};
  std::array<C, 9> s{}, a{}, b{}, c{}, spin{}, total{};
  std::array<double, 3> occ{};
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      const auto phase = std::conj(phases[i]) * phases[j];
      s[3 * i + j] = phase * real_s[3 * i + j];
      a[3 * i + j] = phase * ca[i] * ca[j];
      b[3 * i + j] = phase * cb[i] * cb[j];
      total[3 * i + j] = a[3 * i + j] + b[3 * i + j];
    }
  }
  // Both axes reversed and conjugated, then packed back to the original values.
  std::array<C, 9> reversed{};
  for (std::size_t i = 0; i < 9; ++i) {
    reversed[8 - i] = std::conj(a[i]);
  }
  const auto strided =
      NDArray<const C, 2>(reversed, {3, 3}, {-3, -1}, 8).Conjugate();
  const std::array densities{DensityView<C>{frame, strided},
                             DensityView<C>{frame, {b, {3, 3}}}};
  BudgetAllocator budget(SystemAllocator());
  UNOWorkspace<C> workspace(3, budget.GetAllocator());
  const auto allocated = budget.Stats().allocations;
  const auto report = workspace.Compute(frame, {s, {3, 3}}, densities,
                                        {{c, {3, 3}}, {spin, {3, 3}}, occ});
  EXPECT_EQ(budget.Stats().allocations, allocated);
  EXPECT_NEAR(occ[0], 1, 1e-12);
  EXPECT_NEAR(occ[1], 1, 1e-12);
  EXPECT_NEAR(report.spin_squared, 1, 1e-12);
  CheckUNO<C>({s, {3, 3}}, {total, {3, 3}}, {c, {3, 3}}, occ);
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      C projector{};
      for (std::size_t k = 0; k < 2; ++k) {
        projector += c[3 * i + k] * std::conj(c[3 * j + k]);
      }
      projector *= phases[i] * std::conj(phases[j]);
      EXPECT_LT(std::abs(projector - (ca[i] * ca[j] + cb[i] * cb[j])), 1e-12);
    }
  }
}

TEST(UNO, RankLossFailureAtomicityAndMemoryPreflight) {
  AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  std::array<double, 9> s{1, 0, 0, 0, 1e-12, 0, 0, 0, 2};
  std::array<double, 9> a{1, 0, 0, 0, 1e12, 0, 0, 0, 0}, b{}, c{}, spin{};
  std::array<double, 3> occ{};
  std::array densities{DensityView<double>{frame, {a, {3, 3}}},
                       DensityView<double>{frame, {b, {3, 3}}}};
  const UNOOutput<double> output{{c, {3, 3}}, {spin, {3, 3}}, occ};
  BudgetAllocator budget(SystemAllocator());
  UNOWorkspace<double> workspace(3, budget.GetAllocator());
  EXPECT_THROW(
      (UNOWorkspace<double>(3, budget.GetAllocator(), workspace.Bytes() - 1)),
      ArrayError);
  EXPECT_THROW((UNOWorkspace<double>(std::numeric_limits<std::size_t>::max(),
                                     budget.GetAllocator())),
               ArrayError);
  const auto report = workspace.Compute(frame, {s, {3, 3}}, densities, output);
  EXPECT_EQ(report.rank, 2U);
  EXPECT_NEAR(report.electrons, 2, 1e-12);
  EXPECT_NEAR(report.retained_electrons, 1, 1e-12);
  EXPECT_NEAR(report.reconstruction_error, 1, 1e-12);
  EXPECT_EQ(occ[2], 0);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(c[3 * i + 2], 0);
  }
  const auto saved_c = c, saved_spin = spin;
  const auto saved_occ = occ;
  const auto rejected = [&] {
    EXPECT_THROW(workspace.Compute(frame, {s, {3, 3}}, densities, output),
                 ArrayError);
    EXPECT_EQ(c, saved_c);
    EXPECT_EQ(spin, saved_spin);
    EXPECT_EQ(occ, saved_occ);
  };
  densities[1].frame.identity[0] = 1;
  rejected();
  densities[1].frame = frame;
  a[1] = .1;
  rejected();
  a[1] = 0;
  s[8] = -1;
  rejected();
  s[8] = 2;
  a[0] = 3;
  rejected();
  a[0] = 1;
  EXPECT_THROW(workspace.Compute(frame, {s, {3, 3}}, densities,
                                 {{c, {3, 3}}, {c, {3, 3}}, occ}),
               ArrayError);
  a[0] = .5;
  const auto ensemble =
      workspace.Compute(frame, {s, {3, 3}}, densities, output);
  EXPECT_TRUE(std::isnan(ensemble.spin_squared));
}

TEST(UNO, OccupationAnalysisDoesNotSplitDegenerateWindow) {
  const std::array occ{2.,         1.980000001, 1.979999999, 1.,
                       .020000001, .019999999,  0.};
  const auto analysis = AnalyzeFractionalOccupations(occ);
  EXPECT_EQ(analysis.doubly, 1U);
  EXPECT_EQ(analysis.singly, 1U);
  EXPECT_EQ(analysis.empty, 1U);
  EXPECT_EQ(analysis.fractional, 4U);
  const auto active = SuggestActiveWindow(occ);
  EXPECT_EQ(active.first, 1U);
  EXPECT_EQ(active.count, 5U);
  EXPECT_NEAR(active.electrons, 5, 1e-12);
  EXPECT_EQ(SuggestActiveWindow(std::array{2., 2., 0.}).count, 0U);
  EXPECT_THROW(SuggestActiveWindow(std::array{0., 1.}), ArrayError);
  EXPECT_THROW(AnalyzeFractionalOccupations(std::array{2.1}), ArrayError);
  EXPECT_THROW(SuggestActiveWindow(occ, 0.), ArrayError);
}

TEST(UNO, EmptyAndSingleOrbitalAndChangedDensityIdentity) {
  const AOFrame empty{{}, AoRepresentation::kSpherical, 0};
  const std::array no_density{DensityView<double>{empty, {{}, {0, 0}}},
                              DensityView<double>{empty, {{}, {0, 0}}}};
  UNOWorkspace<double> no_work(0, SystemAllocator());
  EXPECT_EQ(no_work
                .Compute(empty, {{}, {0, 0}}, no_density,
                         {{{}, {0, 0}}, {{}, {0, 0}}, {}})
                .rank,
            0U);
  const AOFrame frame{{}, AoRepresentation::kSpherical, 1};
  std::array<double, 1> s{2}, a{.5}, b{}, c{}, spin{}, occ{};
  const std::array densities{DensityView<double>{frame, {a, {1, 1}}},
                             DensityView<double>{frame, {b, {1, 1}}}};
  const UNOOutput<double> output{{c, {1, 1}}, {spin, {1, 1}}, occ};
  UNOWorkspace<double> work(1, SystemAllocator());
  const auto first = work.Compute(frame, {s, {1, 1}}, densities, output);
  EXPECT_NEAR(occ[0], 1, 1e-14);
  EXPECT_NEAR(first.spin_squared, .75, 1e-14);
  b[0] = .5;
  const auto second = work.Compute(frame, {s, {1, 1}}, densities, output);
  EXPECT_NEAR(occ[0], 2, 1e-14);
  EXPECT_NEAR(second.spin_squared, 0, 1e-14);
  EXPECT_NE(first.density_identity, second.density_identity);
  EXPECT_THROW(work.Compute(frame, {s, {1, 1}}, densities,
                            {{a, {1, 1}}, {spin, {1, 1}}, occ}),
               ArrayError);
}

#if defined(AUTOQC_TEST_SDK)
TEST(AtomicSubspace,
     WaterReferenceProjectionMatchesIndependentPySCFDenseFormula) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, -1.43, 1.1)
                       .Atom("H", 0, 1.43, 1.1)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(64)
                       .Build();
  const AtomicValenceSelector selector(mol);
  const auto target = selector.Select({{selector.Center(0), 2, 1}});
  ASSERT_EQ(target.Frame().dimension, 7U);
  ASSERT_EQ(target.Labels().size(), 3U);
  // PySCF2.14 parses the same ANO-RCC.0/sto-3g.1 payloads. The independent
  // oracle forms A=S^-1 S_cross and P=A(A^T S A)^-1 A^T S.
  const std::array<double, 21> expected_columns{
      3.1882761396632037e-17,  1.1300561192893651e-17,  0.0074942357288556617,
      -1.5438002669691123e-16, -7.3735724871551822e-18, -0.059411164622836889,
      0.98365611762740801,     -1.0132144100457869e-16, -2.4110355140105764e-17,
      -3.1026061118546082e-17, 0.92362937057673189,     -1.2635789810149647e-17,
      -1.1984847027952899e-16, -6.2733532362801315e-17, 0.95457166603044707,
      2.6569040546822465e-16,  -0.096028842364672726,   0.060486870626233397,
      7.3892354184387625e-17,  0.096028842364672559,    0.060486870626233182};
  const std::array<double, 49> expected_projector{1.2966755853575029e-18,
                                                  -4.2776926527257871e-19,
                                                  3.2598302150111105e-17,
                                                  1.2298277429511713e-17,
                                                  0.0075800599588613359,
                                                  0.002137036208338659,
                                                  0.0021370362083386668,
                                                  -1.0279501399651223e-17,
                                                  3.3911757194725667e-18,
                                                  -1.5841802063945987e-16,
                                                  -1.4788452951782915e-17,
                                                  -0.060091543202051116,
                                                  -0.016941528739176488,
                                                  -0.016941528739176492,
                                                  1.4007978620253088e-17,
                                                  1.5207569354230841e-17,
                                                  1,
                                                  9.447802352408298e-18,
                                                  -1.4454482580574989e-17,
                                                  1.6609291774920328e-16,
                                                  7.5221596954249337e-17,
                                                  8.3277207997666242e-19,
                                                  -8.3094312126748291e-17,
                                                  6.4169175632155995e-17,
                                                  0.92918598826451193,
                                                  7.6541241822986227e-17,
                                                  -0.34055341851816257,
                                                  0.34055341851816245,
                                                  1.6516290901416819e-16,
                                                  -5.4486732870653441e-17,
                                                  -9.817438985145876e-17,
                                                  5.531276078397106e-17,
                                                  0.96550345163025852,
                                                  0.27220310216645932,
                                                  0.27220310216645921,
                                                  1.0379040843462571e-17,
                                                  5.186657594282222e-18,
                                                  2.6165358630762152e-16,
                                                  -0.096606558471391352,
                                                  0.061179568225397642,
                                                  0.052655280052614752,
                                                  -0.018158731682873262,
                                                  1.0552205840898342e-17,
                                                  -1.209181113963838e-17,
                                                  8.6570631230181858e-17,
                                                  0.096606558471391213,
                                                  0.06117956822539744,
                                                  -0.018158731682873266,
                                                  0.052655280052614613};

  for (std::size_t i = 0; i < expected_columns.size(); ++i) {
    EXPECT_NEAR(target.Coefficients().Storage()[i], expected_columns[i], 1e-11);
  }
  const auto result = RHF(mol).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(result.Report().converged);
  const auto projector = target.Projector(result.Frame(), result.Overlap());
  ASSERT_EQ(projector.Report().target_rank, 3U);
  for (std::size_t i = 0; i < 7; ++i) {
    for (std::size_t j = 0; j < 7; ++j) {
      double value = 0;
      for (std::size_t k = 0; k < 3; ++k) {
        value += projector.Basis().At({i, k}) * projector.Dual().At({j, k});
      }
      EXPECT_NEAR(value, expected_projector[7 * i + j], 1e-11);
    }
  }
}

TEST(AtomicSubspace, KramersReferenceCompletionAndProjectorOutliveSource) {
  using C = std::complex<double>;
  auto kept = [] {
    const auto mol = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .GhostAtom("H", 0, 0, 1.4)
                         .Bohr()
                         .Basis("cc-pvdz", 1)
                         .BasisForAtom(1, "sto-3g")
                         .MaxMemory(64)
                         .Build();
    const AtomicValenceSelector<C> selector(mol);
    const auto oxygen = selector.Center(0), ghost = selector.Center(1);
    const auto paired = selector.SelectKramers({{ghost, 1, 0, 0},
                                                {oxygen, 2, 1, 2},
                                                {oxygen, 2, 1, 0},
                                                {oxygen, 2, 1, 2}});
    const auto ordinary = selector.Select({{oxygen, 2, 1, 0},
                                           {oxygen, 2, 1, 1},
                                           {oxygen, 2, 1, 2},
                                           {oxygen, 2, 1, 5},
                                           {ghost, 1, 0, 0},
                                           {ghost, 1, 0, 1}});
    EXPECT_EQ(paired.Identity(), ordinary.Identity());
    EXPECT_EQ(paired.Labels().size(), 6U);
    EXPECT_TRUE(std::ranges::equal(paired.Coefficients().Storage(),
                                   ordinary.Coefficients().Storage()));
    const std::array<std::size_t, 6> components{0, 1, 2, 5, 0, 1};
    for (std::size_t i = 0;
         i < std::min(paired.Labels().size(), components.size()); ++i) {
      EXPECT_EQ(paired.Labels()[i].angular, components[i]);
    }
    const auto n = paired.Frame().dimension;
    auto data = AllocateSolverBuffer<C>(mol.GetAllocator(), n * n);
    const NDArray<C, 2> s(data.Span(), {n, n});
    auto request = AtomicValenceSelector<C>::DefaultRequest();
    CrossOverlapInto(mol.View(), mol.View(), request, s, mol.GetAllocator());
    auto projector = paired.KramersProjector(paired.Frame(), s.AsConst());
    EXPECT_EQ(projector.Report().target_rank, 6U);
    const auto wrong = [&] {
      auto frame = paired.Frame();
      frame.identity[0] ^= 1;
      return frame;
    }();
    EXPECT_THROW(paired.KramersProjector(wrong, s.AsConst()), ArrayError);
    EXPECT_THROW(
        paired.KramersProjector(paired.Frame(), s.AsConst(), 1e-12, 1e-10, -1.),
        ArrayError);
    return projector;
  }();
  const auto rank = kept.Report().target_rank;
  auto scratch =
      AllocateSolverBuffer<C>(SystemAllocator(), kept.WeightsWorkspace(rank));
  auto values = AllocateSolverBuffer<C>(SystemAllocator(), rank * rank);
  const NDArray<C, 2> weights(values.Span(), {rank, rank});
  kept.WeightsInto(kept.Frame(), kept.Basis(), weights, scratch.Span());
  for (std::size_t i = 0; i < rank; ++i) {
    for (std::size_t j = 0; j < rank; ++j) {
      EXPECT_LT(std::abs(weights.At({i, j}) - C(i == j)), 1e-10);
    }
  }
}

TEST(AtomicSubspace, KramersRejectsNonclosedTargetsAndCleansBudgetFailure) {
  using C = std::complex<double>;
  const auto mol =
      Mole::Create().Atom("O", 0, 0, 0).Basis("sto-3g").MaxMemory(32).Build();
  const AtomicValenceSelector<C> selector(mol);
  const auto oxygen = selector.Center(0);
  const auto single = selector.Select({{oxygen, 2, 1, 0}});
  const auto pair = selector.SelectKramers({{oxygen, 2, 1, 0}});
  ASSERT_EQ(pair.Labels().size(), 2U);
  const auto n = pair.Frame().dimension;
  auto data = AllocateSolverBuffer<C>(mol.GetAllocator(), n * n);
  const NDArray<C, 2> s(data.Span(), {n, n});
  CrossOverlapInto(mol.View(), mol.View(),
                   AtomicValenceSelector<C>::DefaultRequest(), s,
                   mol.GetAllocator());
  EXPECT_THROW(single.KramersProjector(single.Frame(), s.AsConst()),
               ArrayError);
  EXPECT_EQ(
      pair.KramersProjector(pair.Frame(), s.AsConst()).Report().target_rank,
      2U);
  const auto empty = selector.SelectKramers({});
  EXPECT_EQ(
      empty.KramersProjector(empty.Frame(), s.AsConst()).Report().target_rank,
      0U);
  EXPECT_THROW(selector.SelectKramers({{oxygen, 2, 1, 5, 1}}), ArrayError);
  EXPECT_THROW(selector.SelectKramers({{oxygen, 2, 1, 0}}, 1e-10, 1),
               ArrayError);
  const auto resources = AcquireDefaultResources();
  {
    const auto available = mol.ResourceOwner()->AvailableBytes();
    ASSERT_GT(available, 64U);
    auto reserve =
        Buffer<std::byte>::Create(mol.GetAllocator(), available - 64);
    ASSERT_TRUE(reserve);
    const auto before = resources->Stats().live_bytes;
    EXPECT_ANY_THROW(pair.KramersProjector(pair.Frame(), s.AsConst()));
    EXPECT_EQ(resources->Stats().live_bytes, before);
  }
  EXPECT_EQ(
      pair.KramersProjector(pair.Frame(), s.AsConst()).Report().target_rank,
      2U);
}

TEST(AtomicSubspace, CanonicalReferenceLabelsGhostsAndIndependentLifetime) {
  const auto subspace = [] {
    const auto mol = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .GhostAtom("O", 2, 0, 0)
                         .Bohr()
                         .Basis("sto-3g")
                         .BasisForAtom(2, "cc-pvdz", 1)
                         .MaxMemory(64)
                         .Build();
    const AtomicValenceSelector selector(mol);
    const auto left = selector.Center(0), right = selector.Center(2);
    const auto a =
        selector.Select({{right, 2, 1, 1}, {left, 2, 1, 2}, {right, 2, 1, 1}});
    const auto b = selector.Select({{left, 2, 1, 2}, {right, 2, 1, 1}});
    EXPECT_EQ(a.Identity(), b.Identity());
    EXPECT_EQ(a.Labels().size(), 2U);
    EXPECT_EQ(a.Labels()[0].center, left);
    EXPECT_EQ(a.Labels()[1].center, right);
    EXPECT_EQ(a.Labels()[0].n, 2U);
    EXPECT_EQ(a.Labels()[0].l, 1U);
    EXPECT_EQ(a.Labels()[0].angular, 2U);
    EXPECT_EQ(a.Labels()[1].angular, 1U);
    EXPECT_EQ(a.ProjectionReport().rank, a.Frame().dimension);
    EXPECT_EQ(a.ReferenceIdentity(), b.ReferenceIdentity());
    return selector.Select({{right, 2, 1, 1}, {left, 2, 1, 2}});
  }();
  EXPECT_EQ(subspace.Coefficients().shape()[1], 2U);
  for (const auto x : subspace.Coefficients().Storage()) {
    EXPECT_TRUE(std::isfinite(x));
  }
  EXPECT_GT(subspace.Bytes(), subspace.Coefficients().Size() * sizeof(double));
}

TEST(AtomicSubspace, RejectsStaleIdsUnknownLabelsAndInsufficientBudget) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(32)
                       .Build();
  const AtomicValenceSelector selector(mol);
  const auto center = MakeCenterId(mol.View(), 0);
  EXPECT_THROW(selector.Center(2), ArrayError);
  auto stale = center;
  stale.molecule[0] ^= 1;
  EXPECT_THROW(selector.Select({{stale, 1, 0, {}}}), ArrayError);
  EXPECT_THROW(selector.Select({{center, 2, 0, {}}}), ArrayError);
  EXPECT_THROW(selector.Select({{center, 1, 0, 1}}), ArrayError);
  EXPECT_THROW(selector.Select({{center, 1, 0, {}, -1}}), ArrayError);
  EXPECT_THROW(selector.Select({{center, 1, 0, {}}}, 0), ArrayError);
  EXPECT_THROW(selector.Select({{center, 1, 0, {}}}, 1e-10, 1), ArrayError);
  EXPECT_THROW(selector.Select({}, 1e-10, 0), ArrayError);
  const auto resources = AcquireDefaultResources();
  const auto live = resources->Stats().live_bytes;
  EXPECT_THROW(selector.Select({{center, 1, 0, {}}}, 1e-10, 4096), BasisError);
  EXPECT_EQ(resources->Stats().live_bytes, live);

  const auto empty = selector.Select({});
  EXPECT_EQ(empty.Coefficients().Size(), 0U);
  EXPECT_TRUE(empty.Labels().empty());
  const auto result = RHF(mol).WithBackend(GtoBackend::kLibcint).Run();
  const auto projector = empty.Projector(result.Frame(), result.Overlap());
  EXPECT_EQ(projector.Report().target_rank, 0U);
  auto wrong = result.Frame();
  wrong.identity[0] ^= 1;
  EXPECT_THROW(empty.Projector(wrong, result.Overlap()), ArrayError);
  const AtomicValenceSelector<std::complex<double>> spinor(mol);
  EXPECT_THROW(spinor.Select({{spinor.Center(0), 1, 0, {}, 1}}), ArrayError);
  const auto pair = spinor.Select({{spinor.Center(0), 1, 0, {}}});
  ASSERT_EQ(pair.Labels().size(), 2U);
  EXPECT_EQ(pair.Labels()[0].kappa, -1);
  EXPECT_EQ(pair.Labels()[0].two_mj, -1);
  EXPECT_EQ(pair.Labels()[1].two_mj, 1);
  EXPECT_EQ(pair.Frame().dimension, 4U);
  const auto oxygen = Mole::Create()
                          .Atom("O", 0, 0, 0)
                          .Bohr()
                          .Basis("sto-3g")
                          .MaxMemory(32)
                          .Build();
  const AtomicValenceSelector<std::complex<double>> oselector(oxygen);
  const auto o = oselector.Center(0);
  const auto jhalf = oselector.Select({{o, 2, 1, {}, 1}});
  ASSERT_EQ(jhalf.Labels().size(), 2U);
  EXPECT_EQ(jhalf.Labels()[0].kappa, 1);
  EXPECT_EQ(jhalf.Labels()[0].two_mj, -1);
  EXPECT_EQ(jhalf.Labels()[1].two_mj, 1);
  EXPECT_THROW(oselector.Select({{o, 2, 1, 3, 1}}), ArrayError);
}

TEST(MetricProjector,
     MolecularOccupiedVirtualWeightsMatchIndependentGramInverse) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, -1.43, 1.1)
                       .Atom("H", 0, 1.43, 1.1)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(32)
                       .Build();
  const auto result = RHF(mol).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(result.Report().converged);
  const auto frame = result.Frame();
  const auto s = result.Overlap(), c = result.Coefficients(0);
  const auto n = frame.dimension;
  ASSERT_EQ(n, 7U);
  std::array<double, 14> a{};
  a[0] = 1;
  a[5] = 1;  // Unit AO columns 0 and 2, not an atomic valence claim.
  const MetricProjector<double> projector(mol, frame, s, {a, {n, 2}});
  const double det = s.At({0, 0}) * s.At({2, 2}) - s.At({0, 2}) * s.At({2, 0});
  const std::array<double, 4> inverse{s.At({2, 2}) / det, -s.At({0, 2}) / det,
                                      -s.At({2, 0}) / det, s.At({0, 0}) / det};
  auto scratch = AllocateSolverBuffer<double>(mol.GetAllocator(),
                                              projector.WeightsWorkspace(5));
  std::array<double, 25> data{};
  for (const auto range :
       {std::array<std::size_t, 2>{0, 5}, std::array<std::size_t, 2>{5, 7}}) {
    const auto k = range[1] - range[0];
    const auto block = c.SliceAxis(1, NDArraySlice::Range(range[0], range[1]));
    const NDArray<double, 2> w(std::span(data).first(k * k), {k, k});
    projector.WeightsInto(frame, block, w, scratch.Span());
    for (std::size_t i = 0; i < k; ++i) {
      for (std::size_t j = 0; j < k; ++j) {
        double oracle = 0;
        for (std::size_t u = 0; u < 2; ++u) {
          for (std::size_t v = 0; v < 2; ++v) {
            for (std::size_t p = 0; p < n; ++p) {
              for (std::size_t q = 0; q < n; ++q) {
                oracle += block.At({p, i}) * s.At({p, 2 * u}) *
                          inverse[2 * u + v] * s.At({2 * v, q}) *
                          block.At({q, j});
              }
            }
          }
        }
        EXPECT_NEAR(w.At({i, j}), oracle, 1e-11);
        EXPECT_NEAR(w.At({i, j}), w.At({j, i}), 1e-12);
      }
    }
    std::array<double, 5> values{};
    std::array<double, 25> vectors{};
    const auto size = EighWorkspace<double>(k);
    auto backend =
        AllocateSolverBuffer<double>(mol.GetAllocator(), size.scalar);
    auto real = AllocateSolverBuffer<double>(mol.GetAllocator(), size.real);
    ASSERT_EQ(
        EighInto(w, NDArray<double, 1>(std::span(values).first(k), {k}),
                 NDArray<double, 2>(std::span(vectors).first(k * k), {k, k}),
                 LapackWorkspace<double>{backend.Span(), real.Span(), {}}),
        0);
    for (std::size_t i = 0; i < k; ++i) {
      EXPECT_GE(values[i], -1e-11);
      EXPECT_LE(values[i], 1 + 1e-11);
    }
  }
}

TEST(MetricProjector, RetainsMolecularOwnerAndRejectsDifferentFrame) {
  const auto projector = [] {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .Basis("sto-3g")
                         .MaxMemory(32)
                         .Build();
    const auto result = RHF(mol).WithBackend(GtoBackend::kLibcint).Run();
    EXPECT_TRUE(result.Report().converged);
    const std::array<double, 2> a{1, 0};
    auto wrong = result.Frame();
    wrong.identity[0] ^= 1;
    EXPECT_THROW(
        (MetricProjector<double>(mol, wrong, result.Overlap(), {a, {2, 1}})),
        ArrayError);
    return MetricProjector<double>(mol, result.Frame(), result.Overlap(),
                                   {a, {2, 1}});
  }();
  const auto frame = projector.Frame();
  std::array<double, 2> c{1, 0}, out{};
  auto scratch = AllocateSolverBuffer<double>(SystemAllocator(),
                                              projector.ApplyWorkspace(1));
  projector.ApplyInto(frame, {c, {2, 1}}, {out, {2, 1}}, scratch.Span());
  EXPECT_NEAR(out[0], 1, 1e-12);
  EXPECT_NEAR(out[1], 0, 1e-12);
}

TEST(UNO, DuplicateGhostAOUsesRetainedMetricSubspace) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .GhostAtom("H", 0, 0, 0)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(32)
                       .Build();
  const auto result =
      UHF(mol).WithSpin(1).WithBackend(GtoBackend::kLibcint).Run();
  ASSERT_TRUE(result.Report().converged);
  ASSERT_EQ(result.Report().rank, 1U);
  const auto uno = MakeUNOs(result);
  ASSERT_EQ(uno.Report().rank, 1U);
  EXPECT_NEAR(uno.Occupations()[0], 1, 1e-12);
  EXPECT_NEAR(uno.Report().electrons, 1, 1e-12);
  EXPECT_NEAR(uno.Report().retained_electrons, 1, 1e-12);
  EXPECT_LT(uno.Report().reconstruction_error, 1e-12);
  // Two identical normalized AOs give C=(1/2,1/2) and D_pq=1/4.
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_NEAR(uno.Coefficients().At({i, 0}), .5, 1e-12);
  }
}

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
