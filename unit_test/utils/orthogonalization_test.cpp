#include "utils/orthogonalization.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <new>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

template <class T>
Buffer<T> SolverTestBuffer(Allocator allocator, std::size_t count) {
  auto result = Buffer<T>::Create(allocator, count);
  if (!result) {
    throw std::bad_alloc();
  }
  return std::move(result.Value());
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

TEST(Orthogonalization, ComplexMgs2Cgs2RankAndReconstruction) {
  CheckSolverOrthogonalization<std::complex<double>>();
}

TEST(Orthogonalization, RealProjectionAcceptsStridedInput) {
  NDArraySpace<double> space(3);
  std::array<double, 6> basis{1., 2., 3., 4., 5., 6.};
  std::array<double, 5> data{2., 0., 3., 0., 4.};
  const auto q = space.Bind(basis, 2);
  const NDArray<const double, 1> direction(data, {3}, {-2}, 4);
  std::array<double, 3> coefficients{0., 0., -1.};
  space.ProjectVectorInto(q, direction, coefficients);
  EXPECT_DOUBLE_EQ(coefficients[0], 16.);
  EXPECT_DOUBLE_EQ(coefficients[1], 43.);
  EXPECT_DOUBLE_EQ(coefficients[2], -1.);
  EXPECT_THROW(space.ProjectVectorInto(q, direction, std::span(basis).first(2)),
               ArrayError);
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
        input.At({i, j}) = T(std::sin(as<double>(i + 2 * j)));
        if constexpr (!std::is_same_v<T, double>) {
          input.At({i, j}) += T{0, std::cos(as<double>(2 * i + j))};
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
    b[i] = T(std::sin(as<double>(i + 1)));
    if constexpr (!std::same_as<T, double>) {
      b[i] += T{0, std::cos(as<double>(2 * i))};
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
    const auto minimum = WhiteningWorkspace<T>(3, false, mode);
    const auto before = budget.Stats().allocations;
    auto report =
        WhitenInto(s, x, NDArray<double, 1>(eigenvalues, {3}),
                   LapackWorkspace<T>{scalar.Span().first(minimum.scalar),
                                      real.Span().first(minimum.real),
                                      {}},
                   {mode});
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

TEST(Orthogonalization, HermitianPartUsesSeparateOutputAndScratch) {
  using T = std::complex<double>;
  const std::array<T, 4> matrix{T{1, 3}, T{1, 2}, T{-.5, .5}, T{2, -1}};
  const NDArray<const T, 2> input(matrix, {2, 2});
  const auto work = LapackEighWorkspace<T>(2);
  constexpr auto output = 2 * sizeof(double) + 4 * sizeof(T);
  const auto scratch = work.scalar * sizeof(T) + work.real * sizeof(double);
  BudgetAllocator result(SystemAllocator(), output),
      temp(SystemAllocator(), scratch);
  {
    const auto reserved = temp.ReserveBytes(1);
    ASSERT_TRUE(reserved);
    EXPECT_THROW((void)HermitianPartEigenpairs(input, result.GetAllocator(),
                                               temp.GetAllocator()),
                 std::bad_alloc);
    EXPECT_EQ(result.Stats().live_bytes, 0U);
  }
  auto [values, vectors] = HermitianPartEigenpairs(input, result.GetAllocator(),
                                                   temp.GetAllocator());
  EXPECT_EQ(result.Stats().live_bytes, output);
  EXPECT_EQ(temp.Stats().live_bytes, 0U);
  EXPECT_EQ(temp.Stats().peak_bytes, scratch);
  const NDArray<const T, 2> vec(vectors.Span(), {2, 2});
  for (auto j = 0UZ; j < 2; ++j) {
    const auto x = vec.At({0, j}), y = vec.At({1, j});
    EXPECT_NEAR(std::norm(x) + std::norm(y), 1., 1e-14);
    EXPECT_LT(std::abs(x + T(.25, .75) * y - values.Data()[j] * x), 1e-14);
    EXPECT_LT(std::abs(T(.25, -.75) * x + 2. * y - values.Data()[j] * y),
              1e-14);
  }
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

}  // namespace autoqc
