#ifndef AUTOQC_UNIT_TEST_SOLVER_TEST_HPP
#define AUTOQC_UNIT_TEST_SOLVER_TEST_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <type_traits>

#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

template <class T>
struct SolverSegmentVector {
  std::array<std::span<T>, 2> segments;
};
template <class T>
struct SolverSegmentBlock {
  std::span<T> storage;
  std::size_t columns, first = 0;
};
// Test-only opaque handles deliberately have no data()/strides()/indexing.
// A guard gap separates each vector's two segments; it is never flattened.
class SolverSegmentSpace {
 public:
  using StorageScalar = double;
  using Scalar = double;
  explicit SolverSegmentSpace(std::size_t n) : dimension_(n) {}
  std::size_t Dimension() const {
    return dimension_;
  }
  std::size_t StorageElements(std::size_t columns) const {
    return ArrayMultiply(ArraySizeAdd(dimension_, 2), columns);
  }
  auto Bind(std::span<double> storage, std::size_t columns) const {
    ArrayRequire(storage.size() >= StorageElements(columns),
                 ArrayErrorCode::kWorkspace);
    return SolverSegmentBlock<double>{storage, columns};
  }
  template <class T>
  void Validate(SolverSegmentVector<T> v) const {
    ArrayRequire(v.segments[0].size() == dimension_ / 2 &&
                 v.segments[1].size() == dimension_ - dimension_ / 2);
  }
  template <class T>
  void Validate(SolverSegmentBlock<T> b) const {
    ArrayRequire(b.storage.size() >=
                 StorageElements(ArraySizeAdd(b.first, b.columns)));
  }
  template <class T>
  void ValidateVector(SolverSegmentVector<T> v) const {
    Validate(v);
  }
  template <class T>
  void ValidateBlock(SolverSegmentBlock<T> b) const {
    Validate(b);
  }
  template <class T>
  auto ReadOnly(SolverSegmentVector<T> v) const {
    return SolverSegmentVector<const double>{{v.segments[0], v.segments[1]}};
  }
  template <class T>
  auto ReadOnly(SolverSegmentBlock<T> b) const {
    return SolverSegmentBlock<const double>{b.storage, b.columns, b.first};
  }
  template <class T>
  std::size_t Columns(SolverSegmentBlock<T> b) const {
    return b.columns;
  }
  template <class T>
  auto Column(SolverSegmentBlock<T> b, std::size_t column) const {
    Validate(b);
    ArrayRequire(column < b.columns);
    const auto offset = (dimension_ + 2) * (b.first + column);
    return SolverSegmentVector<T>{
        {b.storage.subspan(offset, dimension_ / 2),
         b.storage.subspan(offset + dimension_ / 2 + 1,
                           dimension_ - dimension_ / 2)}};
  }
  template <class T>
  auto Slice(SolverSegmentBlock<T> b, std::size_t first,
             std::size_t columns) const {
    Validate(b);
    ArrayRequire(first <= b.columns && columns <= b.columns - first);
    return SolverSegmentBlock<T>{b.storage, columns, b.first + first};
  }
  template <class T, class F>
  void Visit(SolverSegmentVector<T> v, F&& f) const {
    Validate(v);
    for (auto s : v.segments) {
      f(s);
    }
  }
  template <class T, class F>
  void Visit(SolverSegmentBlock<T> b, F&& f) const {
    for (std::size_t j = 0; j < b.columns; ++j) {
      Visit(Column(b, j), f);
    }
  }
  template <class A, class B>
  bool Overlaps(A a, B b) const {
    bool overlaps = false;
    Visit(a, [&](auto x) {
      Visit(b, [&](auto y) {
        overlaps |= ArrayRangesOverlap(x.data(), x.size_bytes(), y.data(),
                                       y.size_bytes());
      });
    });
    return overlaps;
  }
  template <class V>
  void CheckStorage(std::span<std::byte> storage, V v) const {
    Visit(v, [&](auto s) {
      ArrayRequire(!ArrayRangesOverlap(storage.data(), storage.size(), s.data(),
                                       s.size_bytes()),
                   ArrayErrorCode::kAliasing);
    });
  }
  template <class T>
  void Copy(SolverSegmentVector<T> x, SolverSegmentVector<double> y) const {
    Validate(x);
    Validate(y);
    for (std::size_t s = 0; s < 2; ++s) {
      std::copy(x.segments[s].begin(), x.segments[s].end(),
                y.segments[s].begin());
    }
  }
  template <class T>
  void Copy(SolverSegmentBlock<T> x, SolverSegmentBlock<double> y) const {
    ArrayRequire(x.columns == y.columns);
    for (std::size_t j = 0; j < x.columns; ++j) {
      Copy(Column(x, j), Column(y, j));
    }
  }
  template <class V>
  void Fill(V v, double value = 0) const {
    Visit(v, [&](auto s) { std::fill(s.begin(), s.end(), value); });
  }
  template <class V>
  void Scale(double alpha, V v) const {
    Visit(v, [&](auto s) {
      for (auto& x : s) {
        x = alpha == 0 ? 0 : alpha * x;
      }
    });
  }
  template <class T>
  void Axpy(double alpha, SolverSegmentVector<T> x,
            SolverSegmentVector<double> y) const {
    Validate(x);
    Validate(y);
    for (std::size_t s = 0; s < 2; ++s) {
      for (std::size_t i = 0; i < x.segments[s].size(); ++i) {
        y.segments[s][i] += alpha * x.segments[s][i];
      }
    }
  }
  template <class X, class Y>
  double Dotc(SolverSegmentVector<X> x, SolverSegmentVector<Y> y) const {
    Validate(x);
    Validate(y);
    double sum = 0;
    for (std::size_t s = 0; s < 2; ++s) {
      for (std::size_t i = 0; i < x.segments[s].size(); ++i) {
        sum += x.segments[s][i] * y.segments[s][i];
      }
    }
    return sum;
  }
  template <class V>
  double Norm(V v) const {
    double norm = 0;
    Visit(v, [&](auto s) {
      for (double x : s) {
        norm = std::hypot(norm, x);
      }
    });
    return norm;
  }
  template <class Q, class W>
  void GramInto(Q q, W w, NDArray<double, 2> h) const {
    for (std::size_t i = 0; i < q.columns; ++i) {
      for (std::size_t j = 0; j < w.columns; ++j) {
        h.At({i, j}) = Dotc(Column(q, i), Column(w, j));
      }
    }
  }
  template <class Q, class C>
  void CombineInto(Q q, C c, SolverSegmentBlock<double> y, double alpha = 1,
                   double beta = 0) const {
    for (std::size_t j = 0; j < y.columns; ++j) {
      auto output = Column(y, j);
      Scale(beta, output);
      for (std::size_t i = 0; i < q.columns; ++i) {
        Axpy(alpha * c.At({i, j}), Column(q, i), output);
      }
    }
  }

 private:
  std::size_t dimension_;
};

}  // namespace autoqc
#endif  // AUTOQC_UNIT_TEST_SOLVER_TEST_HPP
