#include "mol/cholesky.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>

#include <gtest/gtest.h>

#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

namespace autoqc {

TEST(CoulombCholesky, ShellPivotsAndRkbAgainstFullIntegrals) {
  BudgetAllocator budget(SystemAllocator());
  {
    const auto allocator = budget.GetAllocator();
    auto basis = BasisData::ParseNwchem(
        "BASIS SPHERICAL\nHe S\n.8 1 0\n.4 0 1\nHe P\n.5 1\nHe D\n.9 1\nH "
        "S\n.6 1\nEND",
        "test", allocator);
    ASSERT_TRUE(basis);
    const std::array bases{basis.Value().View()};
    const std::array assignments{CenterBasis{2, 0}, CenterBasis{1, 0}};
    const std::array centers{
        NuclearCenter{{0., 0., 0.}, 2, NuclearModel::kPoint, 0},
        NuclearCenter{{.7, .3, -.8}, 1, NuclearModel::kPoint, 0}};
    const Mole mol(assignments, bases, centers, 0, LengthUnit::kBohr,
                   allocator);
    Runtime runtime(false);
    ExecutionPolicy policy;
#ifdef _OPENMP
    policy.mode = ExecutionMode::kOuterParallel;
    policy.max_threads = 2;
#endif
    ExecutionContext context(runtime, policy);
    constexpr double tolerance = 1e-9;
    const auto limit = mol.MaxMemoryBytes();
    for (const auto backend : {GtoBackend::kMd, GtoBackend::kLibcint}) {
#ifndef AUTOQC_USE_MD
      if (backend == GtoBackend::kMd) {
        continue;
      }
#endif
#ifndef AUTOQC_USE_LIBCINT
      if (backend == GtoBackend::kLibcint) {
        continue;
      }
#endif
      const auto compare = [&]<class T>(AoRepresentation rep, GtoOperator op,
                                        NDArray<const T, 3> left,
                                        NDArray<const T, 3> right,
                                        double scale) {
        const auto n = mol.NumAOs(rep);
        GtoRequest request(backend, op, rep);
        request.memory_mode = GtoMemoryMode::kAllowExternal;
        const GtoPlan plan(request, mol.View(), GtoSymmetry::kS1, allocator);
        auto values = GtoAllocate<T>(allocator, ArrayProduct(plan.Shape()));
        const NDArray<T, 4> full(values.Span(), {n, n, n, n});
        plan.Into(mol.View(), full.AsDynamic(), allocator, context);
        double error = 0;
        for (std::size_t i = 0; i < n * n; ++i) {
          for (std::size_t j = 0; j < n * n; ++j) {
            T value{};
            for (std::size_t p = 0; p < left.shape()[0]; ++p) {
              value += left.data()[p * n * n + i] * right.data()[p * n * n + j];
            }
            const auto delta =
                std::abs(value - full.data()[i * n * n + j]) * scale;
            ASSERT_TRUE(std::isfinite(delta));
            error = std::max(error, delta);
          }
        }
        EXPECT_LE(error, tolerance + 1e-12);
      };
      for (const auto rep :
           {AoRepresentation::kSpherical, AoRepresentation::kCartesian}) {
        const CoulombCholesky cd(mol, rep, backend, tolerance, allocator,
                                 limit);
        EXPECT_LE(cd.MaxResidual(), tolerance);
        EXPECT_GT(cd.Factors().shape()[0], 0U);
        compare(rep, GtoOperator::kCoulomb, cd.Factors(), cd.Factors(), 1.);
        EXPECT_THROW(CoulombCholesky(mol, rep, backend, 0., allocator, limit),
                     ArrayError);
        EXPECT_THROW(
            CoulombCholesky(mol, rep, backend, tolerance, allocator, 1),
            ArrayError);
        const CoulombCholesky empty(mol, rep, backend, 100., allocator, limit);
        EXPECT_EQ(empty.Factors().shape()[0], 0U);
      }
      constexpr auto spinor = AoRepresentation::kSpinor;
      constexpr double scale = .2;
      const SpinorCoulombCholesky rkb(mol, backend, tolerance, allocator, limit,
                                      true, scale, &context);
      EXPECT_LE(rkb.MaxResidual(), tolerance);
      compare(spinor, GtoOperator::kCoulomb, rkb.Factors(), rkb.Factors(), 1.);
      compare(spinor, GtoOperator::kCoulombSSLL, rkb.SmallFactors(),
              rkb.Factors(), scale * scale);
      compare(spinor, GtoOperator::kCoulombSSSS, rkb.SmallFactors(),
              rkb.SmallFactors(), scale * scale * scale * scale);
    }
    context.Close();
    runtime.Shutdown();
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
}

}  // namespace autoqc
