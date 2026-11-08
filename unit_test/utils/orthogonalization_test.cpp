#include "utils/orthogonalization.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <new>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "solver_test.hpp"
#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

TEST(Orthogonalization, HermitianCheckIncludesBothTrianglesAndComplexDiagonal) {
  using C = std::complex<double>;
  std::array<C, 4> values{C{1}, C{3, 4}, C{3, -4}, C{2}};
  const NDArray<const C, 2> matrix(values, {2, 2});
  auto check = CheckSolverHermitian(matrix);
  EXPECT_TRUE(check.finite);
  EXPECT_EQ(check.scale, 5);
  EXPECT_EQ(check.defect, 0);
  values[1] = C{30, 40};
  check = CheckSolverHermitian(matrix);
  EXPECT_EQ(check.scale, 50);
  EXPECT_EQ(check.defect, 45);
  values[1] = C{3, 4};
  values[0] = C{1, 2};
  EXPECT_EQ(CheckSolverHermitian(matrix).defect, 4);
  values[1] = C{std::numeric_limits<double>::infinity()};
  EXPECT_FALSE(CheckSolverHermitian(matrix).finite);
}

template <class T>
Buffer<T> SolverTestBuffer(Allocator allocator, std::size_t count) {
  auto result = Buffer<T>::Create(allocator, count);
  if (!result) {
    throw std::bad_alloc();
  }
  return std::move(result.Value());
}

TEST(SolverSpace, ComplexConjugationRealCoefficientFieldAndBlocks) {
  using C = std::complex<double>;
  NDArraySpace<C> space(3);
  std::array<C, 6> qraw{{{1, 2}, {2, -1}, {3, .2}, {2, 1}, {1, 3}, {-1, 2}}};
  auto q = space.Bind(qraw, 2);
  std::array<C, 4> gram_raw{};
  auto gram = ArrayColumnMatrix(std::span<C>(gram_raw), 2, 2);
  space.GramInto(q, q, gram);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      C oracle{};
      for (std::size_t k = 0; k < 3; ++k) {
        oracle += std::conj(qraw[3 * i + k]) * qraw[3 * j + k];
      }
      EXPECT_NEAR(std::abs(gram.At({i, j}) - oracle), 0, 2e-13);
    }
  }
  std::array<C, 6> result;
  result.fill({std::numeric_limits<double>::quiet_NaN(), 0});
  auto y = space.Bind(result, 2);
  space.CombineInto(q, gram, y);
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      C oracle{};
      for (std::size_t k = 0; k < 2; ++k) {
        oracle += qraw[3 * k + i] * gram.At({k, j});
      }
      EXPECT_NEAR(std::abs(y.At({i, j}) - oracle), 0, 2e-12);
    }
  }
  NDArraySpace<C, double> real_space(3);
  const auto x = space.Column(q, 0), z = space.Column(q, 1);
  EXPECT_DOUBLE_EQ(real_space.Dotc(x, z), std::real(space.Dotc(x, z)));
  EXPECT_GT(std::abs(std::imag(space.Dotc(x, z))), 1);
  EXPECT_THROW(space.CombineInto(q, gram, q), ArrayError);
}

TEST(SolverSpace, WorkspaceExactCapacityAndBlockCallbackCounts) {
  NDArraySpace<double> space(5);
  const auto plan =
      SolverWorkspacePlan<decltype(space)>::Prepare(space, 4, 17, 3, 2);
  BudgetAllocator budget(SystemAllocator(), plan.Bytes());
  auto backing = plan.Allocate(budget.GetAllocator());
  ASSERT_TRUE(backing);
  EXPECT_EQ(budget.Stats().live_bytes, plan.Bytes());
  EXPECT_FALSE(plan.Allocate(budget.GetAllocator()));
  EXPECT_THROW(
      (SolverWorkspace(plan, space,
                       backing.Value().Span().first(plan.Bytes() - 1))),
      ArrayError);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  auto q = space.Slice(workspace.Vectors(), 0, 2);
  auto y = space.Slice(workspace.Vectors(), 2, 2);
  space.Fill(q, 3);
  struct BlockOperator {
    int callbacks = 0;
    void ApplyBlock(NDArray<const double, 2> x, NDArray<double, 2> output) {
      ++callbacks;
      CopyInto(x, output, 2.0);
    }
  } op;
  SolverReport report;
  EXPECT_TRUE(SolverApplyBlock(space, op, q, y, report, 2));
  EXPECT_EQ(op.callbacks, 1);
  EXPECT_EQ(report.work.a_calls, 1);
  EXPECT_EQ(report.work.a_vectors, 2);
  EXPECT_FALSE(SolverApplyBlock(space, op, q, y, report, 3));
  EXPECT_EQ(op.callbacks, 1);
  auto scalar_op = [](auto x, auto output) { CopyInto(x, output); };
  EXPECT_TRUE(SolverApplyBlock(space, scalar_op, q, y, report, 4, true));
  EXPECT_EQ(report.work.a_calls, 3);
  EXPECT_EQ(report.work.verification_vectors, 2);
  EXPECT_EQ(budget.Stats().allocations, 1);
  EXPECT_THROW(workspace.CheckDisjoint(q), ArrayError);
  EXPECT_THROW(SolverWorkspacePlan<decltype(space)>::Prepare(
                   space, 4, 17, 3, 2, {}, plan.Bytes() - 1),
               ArrayError);
  EXPECT_THROW(space.StorageElements(kMaxAllocation), ArrayError);
}

TEST(SolverSpace, ComplexDotcHonorsConjugationNegativeStridesAndBroadcast) {
  using C = std::complex<double>;
  NDArraySpace<C> space(3);
  std::array<C, 3> first{{{1, 2}, {3, -1}, {2, 4}}},
      second{{{2, -1}, {-3, 2}, {1, 1}}};
  NDArray<const C, 1> a(first, {3}, {-1}, 2), b(second, {3});
  for (bool conjugate_a : {false, true}) {
    for (bool conjugate_b : {false, true}) {
      const auto x = conjugate_a ? a.Conjugate() : a;
      const auto y = conjugate_b ? b.Conjugate() : b;
      C oracle{};
      for (std::size_t i = 0; i < 3; ++i) {
        auto left = first[2 - i], right = second[i];
        if (conjugate_a) {
          left = std::conj(left);
        }
        if (conjugate_b) {
          right = std::conj(right);
        }
        oracle += std::conj(left) * right;
      }
      EXPECT_NEAR(std::abs(space.Dotc(x, y) - oracle), 0, 3e-14);
    }
  }
  NDArray<const C, 1> broadcast(first, {3}, {0});
  C oracle{};
  for (auto value : second) {
    oracle += std::conj(first[0]) * value;
  }
  EXPECT_NEAR(std::abs(space.Dotc(broadcast, b) - oracle), 0, 3e-14);
}

template <class T>
void CheckSolverOrthogonalization() {
  NDArraySpace<T> space(5);
  for (auto method : {GramSchmidt::kMgs2, GramSchmidt::kCgs2}) {
    std::array<T, 20> raw{};
    auto w = space.Bind(raw, 4);
    w.At({0, 0}) = T{1};
    w.At({1, 0}) = T{2};
    w.At({0, 1}) = T{2};
    w.At({1, 1}) = T{4};
    w.At({2, 2}) = T{1};
    w.At({3, 2}) = T{-1};
    if constexpr (!std::is_same_v<T, double>) {
      w.At({4, 2}) = T{0, 2};
    }
    const auto original = raw;
    std::array<T, 16> rraw{};
    auto r = ArrayColumnMatrix(std::span<T>(rraw), 4, 4);
    auto empty = space.Slice(w, 0, 0);
    std::array<T, 12> scratch{};
    std::array<int, 4> mapping{};
    NDArray<T, 2> h({}, {0, 4});
    const auto report = OrthogonalizeBlockInto(space, empty, w, h, r, mapping,
                                               std::span(scratch), {method});
    ASSERT_EQ(report.status, SolverStatus::kConverged);
    ASSERT_EQ(report.rank, 2);
    EXPECT_EQ(mapping[0], 0);
    EXPECT_EQ(mapping[1], 2);
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        EXPECT_NEAR(
            std::abs(space.Dotc(space.Column(w, i), space.Column(w, j)) -
                     T(i == j)),
            0, 2e-14);
      }
    }
    for (std::size_t i = 0; i < 5; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        T value{};
        for (std::size_t k = 0; k < 2; ++k) {
          value += w.At({i, k}) * r.At({k, j});
        }
        EXPECT_NEAR(std::abs(value - original[5 * j + i]), 0, 2e-14);
      }
    }
  }
}
TEST(Orthogonalization, RealMgs2Cgs2RankAndReconstruction) {
  CheckSolverOrthogonalization<double>();
}
TEST(Orthogonalization, ComplexMgs2Cgs2RankAndReconstruction) {
  CheckSolverOrthogonalization<std::complex<double>>();
}

TEST(Orthogonalization, StableExtremeScaleAndOldBasisProjection) {
  NDArraySpace<double> space(3);
  std::array<double, 3> old_raw{1, 0, 0};
  auto old = space.Bind(old_raw, 1);
  for (double scale : {1e200, 1e-310}) {
    std::array<double, 3> raw{0, scale, scale};
    auto w = space.Bind(raw, 1);
    std::array<double, 1> h{}, temp{};
    auto report = OrthogonalizeVectorInto(space, old, space.Column(w, 0),
                                          std::span(h), std::span(temp));
    ASSERT_EQ(report.rank, 1);
    EXPECT_NEAR(space.Norm(space.Column(w, 0)), 1, 1e-13);
  }
  std::array<double, 3> raw{1, 1e-15, 0};
  auto w = space.Bind(raw, 1);
  std::array<double, 1> h{}, r{};
  std::array<double, 4> scratch{};
  std::array<int, 1> mapping{};
  const auto report = OrthogonalizeBlockInto(
      space, old, w, ArrayColumnMatrix(std::span<double>(h), 1, 1),
      ArrayColumnMatrix(std::span<double>(r), 1, 1), mapping,
      std::span(scratch));
  EXPECT_EQ(report.rank, 0);
  EXPECT_NEAR(h[0], 1, 1e-15);
}

TEST(Orthogonalization, SafeComplexGivens) {
  using C = std::complex<double>;
  for (double scale : {1e-300, 1., 1e300}) {
    for (auto f : {C{}, C{2, 3}, C{-1, .7}}) {
      C x = scale * f, y = scale * C{-2, 1};
      const auto rotation = SolverGivens(x, y);
      SolverRotate(rotation, x, y);
      EXPECT_NEAR(std::abs(y) / scale, 0, 2e-15);
      EXPECT_NEAR(std::abs(x - rotation.result) / scale, 0, 2e-15);
      EXPECT_NEAR(rotation.cosine * rotation.cosine + std::norm(rotation.sine),
                  1, 4e-16);
    }
  }
}

TEST(Orthogonalization, OpaqueSegmentedSpaceUsesTheSameCoreWithoutFlattening) {
  SolverSegmentSpace space(5);
  std::array<double, 21> storage{};
  auto w = space.Bind(storage, 3);
  auto first = space.Column(w, 0), second = space.Column(w, 1);
  first.segments[0][0] = 1;
  first.segments[1][2] = 2;
  second.segments[0][1] = 3;
  second.segments[1][0] = -1;
  space.Copy(first, space.Column(w, 2));
  std::array<double, 9> r{}, scratch{};
  std::array<int, 3> accepted{};
  NDArray<double, 2> h({}, {0, 3});
  auto report =
      OrthogonalizeBlockInto(space, space.Slice(w, 0, 0), w, h,
                             ArrayColumnMatrix(std::span<double>(r), 3, 3),
                             accepted, std::span(scratch));
  ASSERT_EQ(report.rank, 2);
  EXPECT_NEAR(space.Norm(space.Column(w, 0)), 1, 2e-15);
  EXPECT_NEAR(space.Norm(space.Column(w, 1)), 1, 2e-15);
  EXPECT_NEAR(space.Dotc(space.Column(w, 0), space.Column(w, 1)), 0, 2e-15);
  for (std::size_t i : {2, 6, 9, 13, 16, 20}) {
    EXPECT_EQ(storage[i], 0);
  }
}

TEST(Orthogonalization, PackedFrobeniusGeometryMustWeightRawRepresentatives) {
  struct PackedSpace : NDArraySpace<double> {
    PackedSpace() : NDArraySpace(3) {}
    double Dotc(ConstVector x, ConstVector y) const {
      return x.At({0}) * y.At({0}) + 2 * x.At({1}) * y.At({1}) +
             x.At({2}) * y.At({2});
    }
    double Dotc(Vector x, Vector y) const {
      return Dotc(x.AsConst(), y.AsConst());
    }
    double Norm(Vector x) const {
      return std::hypot(x.At({0}), std::sqrt(2.) * x.At({1}), x.At({2}));
    }
  } space;
  std::array<double, 3> raw{0, 1, 0};
  auto w = space.Bind(raw, 1);
  std::array<double, 0> empty{};
  auto result =
      OrthogonalizeVectorInto(space, space.Slice(w, 0, 0), space.Column(w, 0),
                              std::span(empty), std::span(empty));
  ASSERT_EQ(result.rank, 1);
  EXPECT_NEAR(raw[1], 1 / std::sqrt(2.), 2e-15);
  EXPECT_NEAR(space.Dotc(space.Column(w, 0), space.Column(w, 0)), 1, 2e-15);
  EXPECT_NEAR(
      NDArraySpace<double>(3).Dotc(space.Column(w, 0), space.Column(w, 0)), .5,
      2e-15);
}

#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
template <class T>
void CheckHouseholderQr() {
  for (auto shape : {std::array<std::size_t, 2>{5, 3}, {3, 5}}) {
    const auto m = shape[0], n = shape[1], rank = std::min(m, n);
    std::array<T, 15> a{}, q{}, r{};
    NDArray<T, 2> input(a, shape);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        input.At({i, j}) = T(std::sin(static_cast<double>(i + 2 * j)));
        if constexpr (!std::is_same_v<T, double>) {
          input.At({i, j}) += T{0, std::cos(static_cast<double>(2 * i + j))};
        }
      }
    }
    // Deliberately retain a dependent column: QR must still reconstruct it.
    for (std::size_t i = 0; i < m; ++i) {
      input.At({i, 1}) = 2.0 * input.At({i, 0});
    }
    for (bool optimal : {false, true}) {
      const auto size = QrWorkspace<T>(m, n, optimal);
      BudgetAllocator budget(SystemAllocator());
      auto scalar = SolverTestBuffer<T>(budget.GetAllocator(), size.scalar);
      NDArray<T, 2> output(q, {m, rank}), triangle(r, {rank, n});
      const auto allocations = budget.Stats().allocations;
      ASSERT_EQ(
          QrInto(input.Conjugate(), output, triangle, {scalar.Span(), {}, {}}),
          0);
      EXPECT_EQ(budget.Stats().allocations, allocations);
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          T sum{};
          for (std::size_t k = 0; k < rank; ++k) {
            sum += output.At({i, k}) * triangle.At({k, j});
          }
          EXPECT_NEAR(std::abs(sum - ArrayConjugate(input.At({i, j}))), 0,
                      2e-13);
        }
      }
    }
  }
}
TEST(Orthogonalization, RealHouseholderQrTallWideRankDeficient) {
  CheckHouseholderQr<double>();
}
TEST(Orthogonalization, ComplexHouseholderQrTallWideRankDeficient) {
  CheckHouseholderQr<std::complex<double>>();
}

template <class T>
void CheckWhitening() {
  std::array<T, 9> raw{}, output{};
  NDArray<T, 2> s(raw, {3, 3}), x(output, {3, 3});
  // S=B^H B+I. Nonzero imaginary off-diagonals exercise true Hermitian data.
  std::array<T, 9> b{};
  for (std::size_t i = 0; i < 9; ++i) {
    b[i] = T(std::sin(static_cast<double>(i + 1)));
    if constexpr (!std::same_as<T, double>) {
      b[i] += T{0, std::cos(static_cast<double>(2 * i))};
    }
  }
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      T sum(i == j);
      for (std::size_t k = 0; k < 3; ++k) {
        sum += ArrayConjugate(b[3 * k + i]) * b[3 * k + j];
      }
      s.At({i, j}) = sum;
    }
  }
  const auto size = WhiteningWorkspace<T>(3);
  BudgetAllocator budget(SystemAllocator());
  auto scalar = SolverTestBuffer<T>(budget.GetAllocator(), size.scalar);
  auto real = SolverTestBuffer<double>(budget.GetAllocator(), size.real);
  std::array<double, 3> eigenvalues{};
  for (auto mode :
       {Whitening::kCanonical, Whitening::kSymmetric, Whitening::kCholesky}) {
    const auto before = budget.Stats().allocations;
    auto report =
        WhitenInto(s, x, NDArray<double, 1>(eigenvalues, {3}),
                   LapackWorkspace<T>{scalar.Span(), real.Span(), {}}, {mode});
    ASSERT_EQ(report.status, SolverStatus::kConverged);
    ASSERT_EQ(report.rank, 3);
    EXPECT_EQ(budget.Stats().allocations, before);
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        T value{};
        for (std::size_t k = 0; k < 3; ++k) {
          for (std::size_t l = 0; l < 3; ++l) {
            value += ArrayConjugate(x.At({k, i})) * s.At({k, l}) * x.At({l, j});
          }
        }
        EXPECT_NEAR(std::abs(value - T(i == j)), 0, 8e-14);
      }
    }
  }
  FillInto(s, T{});
  s.At({0, 0}) = T{4};
  s.At({1, 1}) = T{1};
  auto report = WhitenInto(s, x, NDArray<double, 1>(eigenvalues, {3}),
                           LapackWorkspace<T>{scalar.Span(), real.Span(), {}});
  ASSERT_EQ(report.rank, 2);
  EXPECT_EQ(report.status, SolverStatus::kConverged);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(x.At({i, 2}), T{});
  }
  const auto saved = output;
  report = WhitenInto(s, x, NDArray<double, 1>(eigenvalues, {3}),
                      LapackWorkspace<T>{scalar.Span(), real.Span(), {}},
                      {Whitening::kSymmetric});
  EXPECT_EQ(report.status, SolverStatus::kInvalidAssumption);
  EXPECT_EQ(output, saved);
  s.At({2, 2}) = T{-1};
  report = WhitenInto(s, x, NDArray<double, 1>(eigenvalues, {3}),
                      LapackWorkspace<T>{scalar.Span(), real.Span(), {}});
  EXPECT_EQ(report.status, SolverStatus::kInvalidAssumption);
  EXPECT_EQ(output, saved);
  s.At({0, 1}) = T{.1};
  report = WhitenInto(s, x, NDArray<double, 1>(eigenvalues, {3}),
                      LapackWorkspace<T>{scalar.Span(), real.Span(), {}});
  EXPECT_EQ(report.status, SolverStatus::kInvalidAssumption);
  EXPECT_EQ(output, saved);
}
TEST(Orthogonalization, RealWhiteningSpdPsdAndIndefiniteFailure) {
  CheckWhitening<double>();
}
TEST(Orthogonalization, ComplexWhiteningSpdPsdAndIndefiniteFailure) {
  CheckWhitening<std::complex<double>>();
}
#else
TEST(Orthogonalization, MissingLapackIsReportedWithoutWritingQrOutputs) {
  std::array<double, 4> raw{1, 0, 0, 1}, q{7, 7, 7, 7}, r{8, 8, 8, 8};
  NDArray<double, 2> input(raw, {2, 2}), output(q, {2, 2}), triangle(r, {2, 2});
  const auto size = QrWorkspace<double>(2, 2, false);
  auto scalar = SolverTestBuffer<double>(SystemAllocator(), size.scalar);
  EXPECT_EQ(QrInto(input, output, triangle, {scalar.Span(), {}, {}}),
            std::to_underlying(LapackError::kUnavailable));
  EXPECT_EQ(q, (std::array<double, 4>{7, 7, 7, 7}));
  EXPECT_EQ(r, (std::array<double, 4>{8, 8, 8, 8}));
  EXPECT_THROW(QrWorkspace<double>(2, 2), ArrayError);
}
#endif

TEST(Orthogonalization, AutomaticVectorAndBlockScratchUseTheExplicitKernels) {
  NDArraySpace<double> space(2);
  std::array<double, 4> raw{1, 2, 2, 1}, rraw{};
  auto block = space.Bind(raw, 2);
  NDArray<double, 2> empty_h({}, {0, 2});
  std::array<int, 2> accepted{};
  const auto report = OrthogonalizeBlockInto(
      space, space.Slice(block, 0, 0), block, empty_h,
      ArrayColumnMatrix(std::span<double>(rraw), 2, 2), std::span(accepted));
  ASSERT_EQ(report.rank, 2);
  EXPECT_NEAR(space.Dotc(space.Column(block, 0), space.Column(block, 1)), 0,
              2e-14);
  std::array<double, 2> vector{2, 1};
  const auto one = OrthogonalizeVectorInto(space, space.Slice(block, 0, 0),
                                           NDArray<double, 1>(vector, {2}),
                                           std::span<double>{});
  EXPECT_EQ(one.rank, 1);
  EXPECT_NEAR(Norm(NDArray<const double, 1>(vector, {2})), 1, 2e-14);
}

#if defined(AUTOQC_USE_MKL) || defined(AUTOQC_USE_CBLAS)
TEST(Orthogonalization, AutomaticQrAndWhiteningReturnNoScratchReferences) {
  std::array<double, 4> raw{3, .2, .2, 2}, qraw{}, rraw{}, xraw{};
  std::array<double, 2> values{};
  NDArray<double, 2> a(raw, {2, 2}), q(qraw, {2, 2}), r(rraw, {2, 2}),
      x(xraw, {2, 2});
  ASSERT_EQ(QrInto(a, q, r), 0);
  const auto report = WhitenInto(a, x, NDArray<double, 1>(values, {2}));
  ASSERT_EQ(report.status, SolverStatus::kConverged);
  ASSERT_EQ(report.rank, 2);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      double reconstructed = 0, white = 0;
      for (std::size_t k = 0; k < 2; ++k) {
        reconstructed += q.At({i, k}) * r.At({k, j});
        for (std::size_t l = 0; l < 2; ++l) {
          white += x.At({k, i}) * a.At({k, l}) * x.At({l, j});
        }
      }
      EXPECT_NEAR(reconstructed, a.At({i, j}), 2e-14);
      EXPECT_NEAR(white, i == j ? 1 : 0, 2e-14);
    }
  }
}
#endif

}  // namespace autoqc
