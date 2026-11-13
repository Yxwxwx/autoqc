#ifndef MDGINT_CORE_HPP
#define MDGINT_CORE_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "boys.hpp"
#include "kernels.hpp"
#include "mdgint.hpp"

#ifndef MDGINT_SIMD_WIDTH
#define MDGINT_SIMD_WIDTH 0
#endif
#if MDGINT_SIMD_WIDTH > 1
#include <immintrin.h>

#include "kernels.hpp"
#endif

namespace mdgint {

template <int kX, int kY, int kZ, int kN, typename Real>
struct RState {
  static constexpr std::array<int, 3> kPowers{kX, kY, kZ};
  Real value;
};

template <int kAxis, int kX, int kY, int kZ, int kN, typename Real,
          typename... Previous>
#if defined(__GNUC__) && !defined(__clang__) && defined(__SANITIZE_ADDRESS__)
[[gnu::noinline, gnu::optimize("fp-contract=off")]]
#elif defined(__GNUC__) || defined(__clang__)
[[gnu::always_inline]]
#endif
inline auto RaiseRState(const std::array<Real, 3>& delta,
                        const RState<kX, kY, kZ, kN, Real>& state,
                        const std::tuple<Previous...>& previous) {
  constexpr int dx = kAxis == 0, dy = kAxis == 1, dz = kAxis == 2;
  constexpr int weight = kAxis == 0 ? kX : kAxis == 1 ? kY : kZ;
  RState<kX + dx, kY + dy, kZ + dz, kN - 1, Real> next;
  next.value = delta[kAxis] * state.value;
  if constexpr (weight) {
    using Earlier = RState<kX - dx, kY - dy, kZ - dz, kN, Real>;
    next.value += Real(weight) * std::get<const Earlier&>(previous).value;
  }
  return next;
}

template <int kX, int kY, int kZ, typename Real, typename Emit,
          typename... Previous, typename... Radial>
#if defined(__GNUC__) && !defined(__clang__) && defined(__SANITIZE_ADDRESS__)
[[gnu::noinline, gnu::optimize("fp-contract=off")]]
#elif defined(__GNUC__) || defined(__clang__)
[[gnu::always_inline]]
#endif
inline void VisitRStates(Emit&& emit, const std::array<Real, 3>& delta,
                         const std::tuple<Previous...>& previous,
                         const RState<kX, kY, kZ, 0, Real>& state,
                         const Radial&... radial) {
  emit(state);
  if constexpr (sizeof...(radial)) {
    VisitRStates<kX, kY, kZ + 1>(emit, delta, std::tie(radial...),
                                 RaiseRState<2>(delta, radial, previous)...);
    if constexpr (!kZ) {
      VisitRStates<kX, kY + 1, kZ>(emit, delta, std::tie(radial...),
                                   RaiseRState<1>(delta, radial, previous)...);
    }
    if constexpr (!kY && !kZ) {
      VisitRStates<kX + 1, kY, kZ>(emit, delta, std::tie(radial...),
                                   RaiseRState<0>(delta, radial, previous)...);
    }
  }
}

template <int kOrder, typename Real, typename Emit, std::size_t... kN>
#if defined(__GNUC__) && !defined(__clang__) && defined(__SANITIZE_ADDRESS__)
[[gnu::noinline, gnu::optimize("fp-contract=off")]]
#elif defined(__GNUC__) || defined(__clang__)
[[gnu::always_inline]]
#endif
inline void VisitRStates(Emit&& emit, const std::array<Real, 3>& delta,
                         const std::array<Real, kOrder + 1>& radial,
                         std::index_sequence<kN...>) {
  VisitRStates<0, 0, 0>(emit, delta, std::tuple<>{},
                        RState<0, 0, 0, kN, Real>{radial[kN]}...);
}

// Shared integral kernels.

using Powers = std::array<int, 3>;
#if defined(MDGINT_NATIVE_BLAS)
inline constexpr bool kUseBlas = false;
#else
inline constexpr bool kUseBlas = true;
#endif
inline constexpr int kMaxAngular = 6;
inline constexpr int kMaxPairOrder = 2 * kMaxAngular + 2;
inline constexpr int kMaxROrder = 2 * kMaxPairOrder;

constexpr int HermiteCount(int degree) {
  return (degree + 1) * (degree + 2) * (degree + 3) / 6;
}
constexpr int RMapOffset(int degree, Powers p) {
  return HermiteCount(degree) - HermiteCount(degree - p[0]) +
         p[1] * (degree - p[0] + 1) - p[1] * (p[1] - 1) / 2 + p[2];
}

static_assert(HermiteCount(kMaxROrder) < 0x8000);
constexpr std::uint16_t RMapEntry(int order, Powers p, Powers q) {
  return static_cast<std::uint16_t>(
             RMapOffset(order, {p[0] + q[0], p[1] + q[1], p[2] + q[2]})) |
         (static_cast<std::uint16_t>((q[0] + q[1] + q[2]) % 2) << 15);
}

extern const std::array<Powers, HermiteCount(kMaxPairOrder)> kAngularPowers;
extern const std::array<
    std::array<std::uint16_t,
               static_cast<std::size_t>((kMaxROrder + 1) * (kMaxROrder + 1))>,
    kMaxROrder + 1>
    kROffsets;

// shortcut: larger primitive-pair caches are recomputed; tile them if high-l
// workloads dominate.
inline constexpr std::size_t kPairCacheLimit =
    static_cast<std::size_t>(32u * 1024 * 1024);
constexpr std::span<const Powers> PowersFor(int angular, bool exact) {
  assert(angular >= 0 && angular <= kMaxPairOrder);
  const int start = exact ? HermiteCount(angular - 1) : 0;
  return {kAngularPowers.data() + start,
          static_cast<std::size_t>(HermiteCount(angular) - start)};
}

inline std::vector<std::uint16_t> MakeRMap(int left, int right) {
  const auto a = PowersFor(left, false), b = PowersFor(right, false);
  std::vector<std::uint16_t> map(a.size() * b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    for (std::size_t j = 0; j < b.size(); ++j) {
      map[i * b.size() + j] = RMapEntry(left + right, a[i], b[j]);
    }
  }
  return map;
}

inline std::size_t BatchSize(const ShellBatchView& shells,
                             Representation representation,
                             const Accuracy& accuracy, bool spinor = false);
inline const std::vector<double>& Cart2Sph(int angular);
template <typename Real>
inline const std::vector<Real>& Cart2Sph(int angular);

template <typename Real>
std::vector<Real> OneImpl(Operator op, const Shell& a, const Shell& b,
                          const std::vector<Nucleus>& nuclei,
                          Representation representation,
                          const Accuracy& accuracy);
extern template std::vector<double> OneImpl<double>(Operator, const Shell&,
                                                    const Shell&,
                                                    const std::vector<Nucleus>&,
                                                    Representation,
                                                    const Accuracy&);
extern template std::vector<long double> OneImpl<long double>(
    Operator, const Shell&, const Shell&, const std::vector<Nucleus>&,
    Representation, const Accuracy&);

template <typename Real>
inline std::vector<Real> TwoImpl(const Shell& a, const Shell& b, const Shell& c,
                                 const Shell& d, Representation representation,
                                 const Accuracy& accuracy);

using Complex = std::complex<double>;

// One Cartesian MD recurrence serves both scalar and cross-quartet storage.
template <typename Value, typename Access>
[[gnu::always_inline]] inline void FillPairAxis(int left, int right, int width,
                                                const Value& exponent,
                                                const Value& shift_a,
                                                const Value& shift_b,
                                                Access&& e) {
  for (int i = 0; i <= left; ++i) {
    for (int j = 0; j <= right; ++j) {
      if (i + j == 0) {
        continue;
      }
      const int start = (i * (right + 1) + j) * width;
      const int previous = start - (j ? width : (right + 1) * width);
      const Value shift = j ? shift_b : shift_a;
      for (int t = 0; t <= i + j; ++t) {
        Value value{};
        if (t) {
          value += e(previous + t - 1) / (2 * exponent);
        }
        if (t < i + j) {
          value += shift * e(previous + t);
        }
        if (t + 1 < i + j) {
          value += (t + 1) * e(previous + t + 1);
        }
        e(start + t) = value;
      }
    }
  }
}

template <typename Real>
struct Pair {
  Real exponent{}, amplitude{};
  std::array<Real, 3> center{};
  int left{}, right{}, width{};
  std::vector<Real> axis_data;
  std::array<std::span<Real>, 3> axis;
  std::vector<Real> matrix;

  // Axis views follow the owning buffer on moves; copying would leave aliases.
  Pair(const Pair&) = delete;
  Pair& operator=(const Pair&) = delete;
  Pair(Pair&&) noexcept = default;
  Pair& operator=(Pair&&) noexcept = default;
  ~Pair() = default;

// Keep this hot constructor stable across unrelated link layout changes.
#if defined(__GNUC__)
  [[gnu::aligned(64)]]
#endif
  Pair(const Shell& a, int ia, const Shell& b, int ib, int extra_left = 0,
       int extra_right = 0, bool cartesian = true)
      : left(a.angular + extra_left),
        right(b.angular + extra_right),
        width(left + right + 1) {
    axis_data.assign(3 * (left + 1) * (right + 1) * width, Real(0));
    ResetAxes<false>(a, ia, b, ib, axis_data);
    if (cartesian && extra_left == 0 && extra_right == 0) {
      matrix.resize(PowersFor(a.angular, true).size() *
                    PowersFor(b.angular, true).size() *
                    PowersFor(a.angular + b.angular, false).size());
      ScalarHermiteInto<false>(a.angular, b.angular, matrix);
    }
  }

  Pair(const Shell& a, int ia, const Shell& b, int ib, int extra_left,
       int extra_right, std::span<Real> storage)
      : left(a.angular + extra_left),
        right(b.angular + extra_right),
        width(left + right + 1) {
    ResetAxes<true>(a, ia, b, ib, storage);
  }

  template <bool kClear = true>
  void ResetAxes(const Shell& a, int ia, const Shell& b, int ib,
                 std::span<Real> storage) {
    const Real alpha = a.exponents[ia], beta = b.exponents[ib];
    exponent = alpha + beta;
    const Real alpha_ratio = alpha / exponent, beta_ratio = beta / exponent;
    Real distance2 = 0;
    for (int d = 0; d < 3; ++d) {
      const Real difference = Real(a.center[d]) - Real(b.center[d]);
      distance2 += difference * difference;
      center[d] = Real(a.center[d]) - beta_ratio * difference;
    }
    amplitude = std::exp(-alpha * beta / exponent * distance2);
    const int size = (left + 1) * (right + 1) * width;
    assert(storage.size() == static_cast<std::size_t>(3 * size));
    if constexpr (kClear) {
      std::fill(storage.begin(), storage.end(), Real(0));
    }
    for (int d = 0; d < 3; ++d) {
      axis[d] = storage.subspan(static_cast<std::size_t>(d) * size, size);
      auto& e = axis[d];
      e[0] = 1;
      // Relative shifts avoid subtracting nearly equal absolute centers.
      const Real difference = Real(a.center[d]) - Real(b.center[d]);
      const Real shift_a = -beta_ratio * difference;
      const Real shift_b = alpha_ratio * difference;
      FillPairAxis(left, right, width, exponent, shift_a, shift_b,
                   [&](int i) -> Real& { return e[i]; });
    }
  }

  template <bool kClear = true>
  void ScalarHermiteInto(int angular_a, int angular_b,
                         std::span<Real> output) const {
    const auto lc = PowersFor(angular_a, true), rc = PowersFor(angular_b, true);
    const auto h = PowersFor(angular_a + angular_b, false);
    assert(output.size() == lc.size() * rc.size() * h.size());
    if constexpr (kClear) {
      std::fill(output.begin(), output.end(), Real(0));
    }
    for (std::size_t i = 0; i < lc.size(); ++i) {
      for (std::size_t j = 0; j < rc.size(); ++j) {
        std::array<const Real*, 3> e;
        Powers degree;
        for (int axis_id = 0; axis_id < 3; ++axis_id) {
          e[axis_id] = axis[axis_id].data() +
                       (lc[i][axis_id] * (right + 1) + rc[j][axis_id]) * width;
          degree[axis_id] = lc[i][axis_id] + rc[j][axis_id];
        }
        Real* row = output.data() + (i * rc.size() + j) * h.size();
        // Unsupported Hermite powers retain the zero from resize.
        for (int x = 0; x <= degree[0]; ++x) {
          for (int y = 0; y <= degree[1]; ++y) {
            for (int z = 0; z <= degree[2]; ++z) {
              const int t = x + y + z;
              const int index =
                  HermiteCount(t - 1) + (y + z) * (y + z + 1) / 2 + z;
              row[index] = e[0][x] * e[1][y] * e[2][z];
            }
          }
        }
      }
    }
  }

  Real Coefficient(Powers a, Powers b, Powers t) const {
    Real value = 1;
    for (int d = 0; d < 3; ++d) {
      if (a[d] < 0 || b[d] < 0 || t[d] > a[d] + b[d]) {
        return 0;
      }
      value *= axis[d][(a[d] * (right + 1) + b[d]) * width + t[d]];
    }
    return value;
  }
};

struct NuclearTerm {
  std::uint16_t hermite;
  std::uint8_t x, y, z;
};

struct NuclearPlan {
  static constexpr std::size_t kTerms =
      static_cast<std::size_t>(kMaxPairOrder + 1) * (kMaxPairOrder + 2) *
      (kMaxPairOrder + 3) * (kMaxPairOrder + 4) * (kMaxPairOrder + 5) *
      (kMaxPairOrder + 6) / 720;
  std::array<std::uint16_t, HermiteCount(kMaxPairOrder) + 1> starts;
  std::array<NuclearTerm, kTerms> terms;
};
static_assert(NuclearPlan::kTerms < 65536);
extern const NuclearPlan kNuclearPlan;
inline constexpr int kNuclearExpandedOrder = 8;
using NuclearContraction = double (*)(const double*, const double*,
                                      const double*, const double*,
                                      const std::uint16_t*);
extern const std::array<NuclearContraction, HermiteCount(kNuclearExpandedOrder)>
    kNuclearContractions;

template <typename Real>
inline Real ContractNuclearHermite(const Pair<Real>& pair, Powers a, Powers b,
                                   std::span<const Real> nuclear,
                                   bool finite_nuclear = false) {
  Powers degree;
  std::array<const Real*, 3> axis;
  for (int d = 0; d < 3; ++d) {
    if (a[d] < 0 || b[d] < 0) {
      return Real(0);
    }
    degree[d] = a[d] + b[d];
    axis[d] =
        pair.axis[d].data() + (a[d] * (pair.right + 1) + b[d]) * pair.width;
  }
  Real value = 0;
  const int order = degree[0] + degree[1] + degree[2];
  const int yz = degree[1] + degree[2];
  const int row = HermiteCount(order - 1) + yz * (yz + 1) / 2 + degree[2];
  if constexpr (std::is_same_v<Real, double>) {
    if (finite_nuclear && order <= kNuclearExpandedOrder) {
      return kNuclearContractions[row](
          axis[0], axis[1], axis[2], nuclear.data(),
          kROffsets[pair.left + pair.right].data());
    }
    long double result = 0;
    const auto* offsets = kROffsets[pair.left + pair.right].data();
    for (int x = 0; x <= degree[0]; ++x) {
      if (axis[0][x] == 0) {
        continue;
      }
      long double middle = 0;
      for (int y = 0; y <= degree[1]; ++y) {
        if (axis[1][y] == 0) {
          continue;
        }
        const auto* r = nuclear.data() + offsets[x * (kMaxROrder + 1) + y];
        long double inner = 0;
        for (int z = 0; z <= degree[2]; ++z) {
          if (axis[2][z] != 0) {
            inner += static_cast<long double>(axis[2][z]) * r[z];
          }
        }
        middle += static_cast<long double>(axis[1][y]) * inner;
      }
      result += static_cast<long double>(axis[0][x]) * middle;
    }
    return static_cast<double>(result);
  }
  for (int p = kNuclearPlan.starts[row]; p < kNuclearPlan.starts[row + 1];
       ++p) {
    const auto term = kNuclearPlan.terms[p];
    const Real e = axis[0][term.x] * axis[1][term.y] * axis[2][term.z];
    if (e != 0) {
      value += e * nuclear[term.hermite];
    }
  }
  return value;
}

// Keep the displacement relative to the first shell, before adding its origin.
template <typename Real>
inline std::array<Real, 3> PairShift(const Pair<Real>& pair, const Shell& a,
                                     const Shell& b, int ib) {
  std::array<Real, 3> shift;
  if (pair.left > 0) {
    const int index = (pair.right + 1) * pair.width;
    for (int axis = 0; axis < 3; ++axis) {
      shift[axis] = pair.axis[axis][index];
    }
  } else {
    const Real ratio = Real(b.exponents[ib]) / pair.exponent;
    for (int axis = 0; axis < 3; ++axis) {
      shift[axis] = -ratio * (Real(a.center[axis]) - Real(b.center[axis]));
    }
  }
  return shift;
}

inline void ExpandRMatrix(std::span<const std::uint16_t> map,
                          const double* values, double* output, double factor);
inline void ExpandRMatrix(int left, int right, const double* values,
                          double* output, double factor);

struct RStep {
  std::uint16_t out, first, second;
  std::uint8_t axis, weight;
};

constexpr RStep MakeRStep(int order, Powers p, int axis) {
  const int weight = p[axis] - 1;
  const auto out = RMapOffset(order, p);
  --p[axis];
  const auto first = RMapOffset(order, p);
  if (weight) {
    --p[axis];
  }
  return {static_cast<std::uint16_t>(out), static_cast<std::uint16_t>(first),
          static_cast<std::uint16_t>(RMapOffset(order, p)),
          static_cast<std::uint8_t>(axis), static_cast<std::uint8_t>(weight)};
}

template <int kOrder>
consteval auto MakeRPlan() {
  static_assert(kOrder <= kMaxPairOrder);
  constexpr int count =
      (kOrder + 1) * (kOrder + 2) * (kOrder + 3) * (kOrder + 4) / 24 -
      (kOrder + 1);
  struct Plan {
    std::array<RStep, count> steps{};
    std::array<int, kOrder + 2> starts{};
  } plan;
  int next = 0;
  for (int degree = 0; degree <= kOrder; ++degree) {
    plan.starts[degree] = next;
    const auto append = [&](Powers p, int axis) {
      plan.steps[next++] = MakeRStep(kOrder, p, axis);
    };
    for (int x = degree; x > 0; --x) {
      for (int y = degree - x; y >= 0; --y) {
        for (int z = 0; z <= degree - x - y; ++z) {
          append({x, y, z}, 0);
        }
      }
    }
    for (int y = degree; y > 0; --y) {
      for (int z = 0; z <= degree - y; ++z) {
        append({0, y, z}, 1);
      }
    }
    for (int z = degree; z > 0; --z) {
      append({0, 0, z}, 2);
    }
  }
  plan.starts[kOrder + 1] = next;
  return plan;
}

template <int kOrder, typename Step, typename Finish>
[[gnu::always_inline]] inline void ForRPlan(Step&& step, Finish&& finish) {
  static constexpr auto kPlan = MakeRPlan<kOrder>();
  const auto layer = [&]<std::size_t kDegree>() {
    constexpr int begin = kPlan.starts[kDegree],
                  end = kPlan.starts[kDegree + 1];
    [&]<std::size_t... kS>(std::index_sequence<kS...>) {
      (step(kPlan.steps[begin + kS]), ...);
    }(std::make_index_sequence<end - begin>{});
    finish(kOrder - kDegree);
  };
  [&]<std::size_t... kD>(std::index_sequence<kD...>) {
    (layer.template operator()<kD>(), ...);
  }(std::make_index_sequence<kOrder + 1>{});
}

template <typename Real, typename Storage>
inline void FillRTable(int maximum, int retained,
                       const std::array<Real, 3>& delta, const Real* boys,
                       std::array<Storage, 3>& values);

template <typename Real, typename Storage = std::vector<Real>>
class RTable {
 public:
  explicit RTable(int maximum, int retained = 0)
    requires std::is_same_v<Storage, std::vector<Real>>
      : maximum_(maximum),
        retained_(retained),
        offsets_(kROffsets[maximum].data()) {
    assert(maximum >= 0 && maximum <= kMaxROrder && retained >= 0 &&
           retained <= 2);
    for (int n = 0; n <= retained_; ++n) {
      values_[n].resize(HermiteCount(maximum_));
    }
  }

  RTable(int maximum, int retained, std::span<Real> storage)
    requires std::is_same_v<Storage, std::span<Real>>
      : maximum_(maximum),
        retained_(retained),
        offsets_(kROffsets[maximum].data()) {
    assert(maximum >= 0 && maximum <= kMaxROrder && retained >= 0 &&
           retained <= 2);
    const auto count = static_cast<std::size_t>(HermiteCount(maximum));
    assert(storage.size() == (retained + 1) * count);
    // Retained snapshots also copy padding, so initialize it once on binding.
    std::fill(storage.begin(), storage.end(), Real(0));
    for (int n = 0; n <= retained; ++n) {
      values_[n] = storage.subspan(n * count, count);
    }
  }

  template <bool kCoulomb = false>
  void Reset(Real exponent, std::array<Real, 3> delta, Real tolerance) {
    const Real argument =
        exponent *
        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
    std::array<Real, kMaxROrder + 1> f;
    if constexpr (kCoulomb && std::is_same_v<Real, double>) {
      // Reuse the full 4*LMAX+1 Boys table for low-order blocks.
      if (maximum_ <= 25) {
        ChebyshevBoys<25>(argument, std::span<double>(f.data(), maximum_ + 1));
      } else {
        ChebyshevBoys<28>(argument, std::span<double>(f.data(), maximum_ + 1));
      }
    } else {
      Boys(std::span<Real>(f.data(), maximum_ + 1), argument, tolerance);
    }
    Real power = 1;
    for (int n = 0; n <= maximum_; ++n) {
      f[n] *= power;
      power *= -2 * exponent;
    }
    FillRTable(maximum_, retained_, delta, f.data(), values_);
  }

  void Expand(std::span<Real> output, int left, int right,
              Real factor = Real(1),
              std::span<const std::uint16_t> map = {}) const {
    assert(left >= 0 && right >= 0 && left + right == maximum_);
    const auto a = PowersFor(left, false), b = PowersFor(right, false);
    assert(output.size() == a.size() * b.size());
    assert(map.empty() || map.size() == output.size());
    if constexpr (std::is_same_v<Real, double>) {
      if (!map.empty()) {
        ExpandRMatrix(map, values_[0].data(), output.data(), factor);
        return;
      }
      if (left <= 6 && right <= 6) {
        ExpandRMatrix(left, right, values_[0].data(), output.data(), factor);
        return;
      }
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
      for (std::size_t j = 0; j < b.size(); ++j) {
        const Real sign = (b[j][0] + b[j][1] + b[j][2]) % 2 ? -1 : 1;
        output[i * b.size() + j] =
            factor * sign *
            Get(a[i][0] + b[j][0], a[i][1] + b[j][1], a[i][2] + b[j][2]);
      }
    }
  }

  std::span<const Real> Compact() const {
    return values_[0];
  }

  Real Get(int x, int y, int z, int n = 0) const {
    assert(x >= 0 && y >= 0 && z >= 0 && n >= 0 && n <= retained_ &&
           x + y + z + n <= maximum_);
    return values_[n][Offset(x, y, z)];
  }

 private:
  std::size_t Offset(int x, int y, int z) const {
    return offsets_[x * (kMaxROrder + 1) + y] + z;
  }
  int maximum_, retained_;
  const std::uint16_t* offsets_;
  std::array<Storage, 3> values_;
};

#if MDGINT_SIMD_WIDTH > 1
inline void SumNuclearR(int order, double exponent, const Vec3& origin,
                        const Vec3& shift, std::span<const Nucleus> nuclei,
                        double tolerance, std::span<double> output);
#endif

template <typename Real>
inline void SumNuclearHermite(const Pair<Real>& pair, const Shell& a,
                              const Shell& b, int ib,
                              std::span<const Nucleus> nuclei, Real tolerance,
                              RTable<Real>& table, std::span<Real> output) {
  std::fill(output.begin(), output.end(), Real(0));
  const auto shift = PairShift(pair, a, b, ib);
#if MDGINT_SIMD_WIDTH > 1
  if constexpr (std::is_same_v<Real, double>) {
    if (nuclei.size() >= MDGINT_SIMD_WIDTH) {
      if (std::none_of(nuclei.begin(), nuclei.end(),
                       [](const Nucleus& n) { return n.zeta != 0; })) {
        SumNuclearR(pair.left + pair.right, pair.exponent, a.center, shift,
                    nuclei, tolerance, output);
        return;
      }
    }
  }
#endif
  const auto hermite = PowersFor(pair.left + pair.right, false);
  for (const auto& nucleus : nuclei) {
    if (nucleus.charge == 0) {
      continue;
    }
    std::array<Real, 3> delta;
    for (int d = 0; d < 3; ++d) {
      delta[d] = (Real(a.center[d]) - Real(nucleus.center[d])) + shift[d];
    }
    Real exponent = pair.exponent, normalization = 1;
    if (nucleus.zeta > 0) {
      const Real zeta = Real(nucleus.zeta);
      if (zeta >= exponent) {
        const Real ratio = exponent / zeta;
        exponent /= 1 + ratio;
        normalization = 1 / std::sqrt(1 + ratio);
      } else {
        const Real ratio = zeta / exponent;
        normalization =
            std::sqrt(zeta) / std::sqrt(exponent) / std::sqrt(1 + ratio);
        exponent = zeta / (1 + ratio);
      }
    }
    table.Reset(exponent, delta, tolerance);
    const Real charge = Real(nucleus.charge) * normalization;
    if constexpr (std::is_same_v<Real, double>) {
      const auto compact = table.Compact();
      for (std::size_t p = 0; p < output.size(); ++p) {
        output[p] -= charge * compact[p];
      }
    } else {
      for (std::size_t p = 0; p < hermite.size(); ++p) {
        const auto& h = hermite[p];
        output[p] -= charge * table.Get(h[0], h[1], h[2]);
      }
    }
  }
}

template <bool kClear = true, typename Real>
inline void TransformAxisInto(std::span<const Real> input,
                              std::span<const int> dims, int axis,
                              const Shell& shell, std::span<Real> result,
                              std::span<const decltype(std::real(Real{}))> t) {
  const int nc = (shell.angular + 1) * (shell.angular + 2) / 2;
  const int ns = 2 * shell.angular + 1;
  std::size_t inner = 1, outer = 1;
  for (int i = axis + 1; i < static_cast<int>(dims.size()); ++i) {
    inner *= dims[i];
  }
  for (int i = 0; i < axis; ++i) {
    outer *= dims[i];
  }
  assert(t.size() == static_cast<std::size_t>(nc) * ns);
  assert(input.size() == outer * shell.contractions * nc * inner);
  assert(result.size() == outer * shell.contractions * ns * inner);
  if constexpr (kClear) {
    std::fill(result.begin(), result.end(), Real{});
  }
  for (std::size_t o = 0; o < outer; ++o) {
    for (int ctr = 0; ctr < shell.contractions; ++ctr) {
      for (int c = 0; c < nc; ++c) {
        for (int s = 0; s < ns; ++s) {
          const Real weight = t[c * ns + s];
          if (weight == 0) {
            continue;
          }
          if (weight != decltype(weight){}) {
            std::transform(
                input.data() +
                    ((o * shell.contractions + ctr) * nc + c) * inner,
                (input.data() +
                 ((o * shell.contractions + ctr) * nc + c) * inner) +
                    (inner),
                result.data() +
                    ((o * shell.contractions + ctr) * ns + s) * inner,
                result.data() +
                    ((o * shell.contractions + ctr) * ns + s) * inner,
                [weight](const auto& from, const auto& into) {
                  return into + weight * from;
                });
          }
        }
      }
    }
  }
}

template <typename Real>
inline std::vector<Real> TransformAxis(const std::vector<Real>& input,
                                       std::vector<int>& dims, int axis,
                                       const Shell& shell) {
  using Weight = decltype(std::real(Real{}));
  const auto& t = Cart2Sph<Weight>(shell.angular);
  const int nc = (shell.angular + 1) * (shell.angular + 2) / 2;
  const int ns = 2 * shell.angular + 1;
  std::vector<Real> result(input.size() / nc * ns);
  TransformAxisInto<false>(std::span<const Real>(input),
                           std::span<const int>(dims), axis, shell,
                           std::span<Real>(result), std::span<const Weight>(t));
  dims[axis] = shell.contractions * ns;
  return result;
}

template <typename Real, bool kReorder = false>
inline void ContractRealHermite(const std::vector<Real>& left,
                                const std::vector<Real>& kernel,
                                const std::vector<Real>& right, int rows,
                                int hab, int hcd, int cols,
                                std::vector<Real>& intermediate,
                                std::vector<Real>& result) {
  if constexpr (kReorder && kUseBlas && std::is_same_v<Real, double>) {
    const std::uint64_t left_size = static_cast<std::uint64_t>(rows) * hcd;
    const std::uint64_t right_size = static_cast<std::uint64_t>(cols) * hab;
    // shortcut: mu01 GCC/MKL crossover; recheck on new hardware or workloads.
    if (cols >= 4 && right_size <= left_size &&
        5 * right_size * (rows + hcd) <= 4 * left_size * (hab + cols)) {
      // Form R H_right^T first without growing the scratch.
      if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                            mdgint::BlasOperation::kTranspose, hab, cols, hcd,
                            Real(1), kernel.data(), hcd, right.data(), hcd,
                            decltype(Real(1)){}, intermediate.data(), cols)) {
        throw std::invalid_argument("mdgint BLAS dimensions");
      }
      if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                            mdgint::BlasOperation::kNone, rows, cols, hab,
                            Real(1), left.data(), hab, intermediate.data(),
                            cols, decltype(Real(1)){}, result.data(), cols)) {
        throw std::invalid_argument("mdgint BLAS dimensions");
      }
      return;
    }
  }
  if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                        mdgint::BlasOperation::kNone, rows, hcd, hab, Real(1),
                        left.data(), hab, kernel.data(), hcd,
                        decltype(Real(1)){}, intermediate.data(), hcd)) {
    throw std::invalid_argument("mdgint BLAS dimensions");
  }
  if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                        mdgint::BlasOperation::kTranspose, rows, cols, hcd,
                        Real(1), intermediate.data(), hcd, right.data(), hcd,
                        decltype(Real(1)){}, result.data(), cols)) {
    throw std::invalid_argument("mdgint BLAS dimensions");
  }
}

template <typename Real, typename Kernel, bool kPacked = false, typename Output>
inline void ContractHermite(const std::vector<std::complex<Real>>& left,
                            const std::vector<Kernel>& kernel,
                            const std::vector<std::complex<Real>>& right,
                            int pab, int hab, int hcd, int pcd,
                            std::vector<std::complex<Real>>& intermediate,
                            Output& result, bool accumulate = true,
                            Real* row = nullptr) {
  // Packed rows store [real | imaginary]; caller scratch holds 2*hcd reals.
  static_assert(!kPacked || std::is_same_v<Kernel, Real>);
  using WorkComplex = std::complex<Real>;
  if constexpr (std::is_same_v<Kernel, WorkComplex>) {
    if (!mdgint::BlasGemm(
            mdgint::BlasOperation::kNone, mdgint::BlasOperation::kNone, pab,
            hcd, hab, WorkComplex(1), left.data(), hab, kernel.data(), hcd,
            decltype(WorkComplex(1)){}, intermediate.data(), hcd)) {
      throw std::invalid_argument("mdgint BLAS dimensions");
    }
  } else {
    static_assert(std::is_same_v<Kernel, Real>);
    const std::size_t left_size = static_cast<std::size_t>(pab) * hab;
    const std::size_t stride = static_cast<std::size_t>(2) * hcd;
    auto split =
        kPacked
            ? std::unique_ptr<Real[]>{}
            : std::make_unique_for_overwrite<Real[]>(2 * left_size + stride);
    if constexpr (!kPacked) {
      for (std::size_t i = 0; i < left_size; ++i) {
        split[i] = left[i].real();
        split[left_size + i] = left[i].imag();
      }
      row = split.get() + 2 * left_size;
    }
    assert(row != nullptr);
    // C++20 [complex.numbers]/4 permits real array access to complex storage.
    Real* output = reinterpret_cast<Real*>(intermediate.data());
    for (int part = 0; part < 2; ++part) {
      if (!mdgint::BlasGemm(
              mdgint::BlasOperation::kNone, mdgint::BlasOperation::kNone, pab,
              hcd, hab, Real(1),
              kPacked ? reinterpret_cast<const Real*>(left.data()) + part * hab
                      : split.get() + part * left_size,
              kPacked ? 2 * hab : hab, kernel.data(), hcd, Real(0),
              output + part * hcd, stride)) {
        throw std::invalid_argument("mdgint BLAS dimensions");
      }
    }
    for (int i = 0; i < pab; ++i) {
      std::copy_n(output + static_cast<std::size_t>(i) * stride, stride, row);
      for (int k = 0; k < hcd; ++k) {
        intermediate[static_cast<std::size_t>(i) * hcd + k] =
            WorkComplex(row[k], row[hcd + k]);
      }
    }
  }
  if (!mdgint::BlasGemm(
          mdgint::BlasOperation::kNone, mdgint::BlasOperation::kTranspose, pab,
          pcd, hcd, WorkComplex(1), intermediate.data(), hcd, right.data(), hcd,
          WorkComplex(accumulate ? 1 : 0), result.data(), pcd)) {
    throw std::invalid_argument("mdgint BLAS dimensions");
  }
}

// Cartesian p-p rows contain only three or four of the ten Hermite
// coefficients.
consteval auto MakePPContractionMap() {
  std::array<std::array<int, 4>, 9> result;
  for (auto& row : result) {
    row.fill(-1);
  }
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      int q = 0, term = 0;
      for (int degree = 0; degree <= 2; ++degree) {
        for (int x = degree; x >= 0; --x) {
          for (int y = degree - x; y >= 0; --y, ++q) {
            const Powers power{x, y, degree - x - y};
            bool allowed = true;
            for (int axis = 0; axis < 3; ++axis) {
              allowed &= power[axis] <= static_cast<int>(axis == a) +
                                            static_cast<int>(axis == b);
            }
            if (allowed) {
              result[a * 3 + b][term++] = q;
            }
          }
        }
      }
    }
  }
  return result;
}
inline void ContractKetPP(int rows, const double* kernel,
                          const double* coefficients, double* result);
inline void AccumulateProduct(std::span<const double> term,
                              std::span<double> sum, std::span<double> error,
                              double first, double second);

// Numerical tables and scalar kernels.

inline constexpr decltype(kAngularPowers) kAngularPowers = []() consteval {
  std::array<Powers, HermiteCount(kMaxPairOrder)> result{};
  int index = 0;
  for (int degree = 0; degree <= kMaxPairOrder; ++degree) {
    for (int x = degree; x >= 0; --x) {
      for (int y = degree - x; y >= 0; --y) {
        result[index++] = {x, y, degree - x - y};
      }
    }
  }
  return result;
}();

inline constexpr NuclearPlan kNuclearPlan = []() consteval {
  NuclearPlan plan{};
  int row = 0, next = 0;
  for (int order = 0; order <= kMaxPairOrder; ++order) {
    for (int dx = order; dx >= 0; --dx) {
      for (int dy = order - dx; dy >= 0; --dy) {
        const int dz = order - dx - dy;
        plan.starts[row++] = static_cast<std::uint16_t>(next);
        // Canonical order is retained for extended-precision contractions.
        for (int t = 0; t <= order; ++t) {
          for (int x = std::min(t, dx); x >= std::max(0, t - dy - dz); --x) {
            for (int y = std::min(t - x, dy); y >= std::max(0, t - x - dz);
                 --y) {
              const int z = t - x - y, yz = y + z;
              plan.terms[next++] = {
                  static_cast<std::uint16_t>(HermiteCount(t - 1) +
                                             yz * (yz + 1) / 2 + z),
                  static_cast<std::uint8_t>(x), static_cast<std::uint8_t>(y),
                  static_cast<std::uint8_t>(z)};
            }
          }
        }
      }
    }
  }
  plan.starts[row] = static_cast<std::uint16_t>(next);
  return plan;
}();
static_assert(kNuclearPlan.starts.back() == NuclearPlan::kTerms);

// Contract the longest axis first to reduce intermediate weighted sums.
template <int kRow>
[[gnu::flatten]] inline double ContractNuclearExpanded(
    const double* ex, const double* ey, const double* ez, const double* nuclear,
    const std::uint16_t* offsets) {
  constexpr auto p = kNuclearPlan.terms[kNuclearPlan.starts[kRow + 1] - 1];
  constexpr std::array<int, 3> degree{p.x, p.y, p.z};
  constexpr int inner_axis = degree[2] >= degree[0] && degree[2] >= degree[1]
                                 ? 2
                             : degree[0] >= degree[1] ? 0
                                                      : 1;
  constexpr int a = (inner_axis + 1) % 3, b = (inner_axis + 2) % 3;
  constexpr int middle_axis = degree[a] >= degree[b] ? a : b;
  constexpr int outer_axis = 3 - inner_axis - middle_axis;
  const std::array axis{ex, ey, ez};
  long double result = 0;
  for (int i = 0; i <= degree[outer_axis]; ++i) {
    long double middle = 0;
    for (int j = 0; j <= degree[middle_axis]; ++j) {
      long double inner = 0;
      for (int k = 0; k <= degree[inner_axis]; ++k) {
        std::array<int, 3> h;
        h[outer_axis] = i;
        h[middle_axis] = j;
        h[inner_axis] = k;
        const double r =
            nuclear[offsets[h[0] * (kMaxROrder + 1) + h[1]] + h[2]];
        if constexpr (degree[inner_axis] == 0) {
          if (axis[inner_axis][0] == 1.) {
            inner = r;
          } else {
            inner = static_cast<long double>(axis[inner_axis][0]) * r;
          }
        } else {
          inner += static_cast<long double>(axis[inner_axis][k]) * r;
        }
      }
      if constexpr (degree[middle_axis] == 0) {
        if (axis[middle_axis][0] == 1.) {
          middle = inner;
        } else {
          middle = static_cast<long double>(axis[middle_axis][0]) * inner;
        }
      } else {
        middle += static_cast<long double>(axis[middle_axis][j]) * inner;
      }
    }
    if constexpr (degree[outer_axis] == 0) {
      if (axis[outer_axis][0] == 1.) {
        result = middle;
      } else {
        result = static_cast<long double>(axis[outer_axis][0]) * middle;
      }
    } else {
      result += static_cast<long double>(axis[outer_axis][i]) * middle;
    }
  }
  return static_cast<double>(result);
}

inline constexpr decltype(kNuclearContractions) kNuclearContractions =
    []<std::size_t... kI>(std::index_sequence<kI...>) {
      return std::array<NuclearContraction, sizeof...(kI)>{
          &ContractNuclearExpanded<kI>...};
    }(std::make_index_sequence<HermiteCount(kNuclearExpandedOrder)>{});

inline constexpr decltype(kROffsets) kROffsets = []() consteval {
  std::array<std::array<std::uint16_t, static_cast<size_t>((kMaxROrder + 1) *
                                                           (kMaxROrder + 1))>,
             kMaxROrder + 1>
      result{};
  for (int degree = 0; degree <= kMaxROrder; ++degree) {
    int count = 0;
    for (int x = 0; x <= degree; ++x) {
      for (int y = 0; y <= degree - x; ++y) {
        result[degree][x * (kMaxROrder + 1) + y] = count;
        count += degree - x - y + 1;
      }
    }
  }
  return result;
}();
static_assert(HermiteCount(kMaxROrder) <=
              std::numeric_limits<std::uint16_t>::max());

// Group equal x+y degrees; each dependency describes a contiguous z row.
inline constexpr auto kRRows = []() consteval {
  std::array<RStep, HermiteCount(kMaxROrder) - kMaxROrder - 1> rows{};
  int next = 0;
  for (int order = 0; order <= kMaxROrder; ++order) {
    for (int degree = 1; degree <= order; ++degree) {
      for (int x = degree; x >= 0; --x) {
        rows[next++] = MakeRStep(order, {x, degree - x, 0}, x ? 0 : 1);
      }
    }
  }
  return rows;
}();

// Keep the expanded six-order kernel out of the generic loop's register
// allocation.
template <typename Real, typename Storage>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline void FillRSix(int retained, const std::array<Real, 3>& delta,
                     const Real* boys, std::array<Storage, 3>& values) {
  Real* work = values[0].data();
  const auto finish = [&](int n) {
    work[0] = boys[n];
    if (n > 0 && n <= 2 && n <= retained) {
      std::copy_n(work, values[0].size(), values[n].data());
    }
  };
  // The wrapper alone does not keep every arithmetic callback inline in GCC.
  struct RWriter {
    Real* work;
    const std::array<Real, 3>& delta;
#if defined(__GNUC__) || defined(__clang__)
    [[gnu::always_inline]]
#endif
    void operator()(RStep step) const {
      Real value = delta[step.axis] * work[step.first];
      if (step.weight) {
        value += step.weight * work[step.second];
      }
      work[step.out] = value;
    }
  };
  ForRPlan<6>(RWriter{work, delta}, finish);
}

template <int kOrder, typename Real>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline void FillRLocal(const std::array<Real, 3>& delta, const Real* boys,
                       Real* output) {
  // Snapshot inputs before output stores; all remaining states stay local.
  const auto displacement = delta;
  std::array<Real, kOrder + 1> radial;
  std::copy_n(boys, radial.size(), radial.data());
  const auto emit = [&](auto state) {
    output[RMapOffset(kOrder, decltype(state)::kPowers)] = state.value;
  };
  VisitRStates<kOrder>(emit, displacement, radial,
                       std::make_index_sequence<kOrder + 1>{});
}

template <typename Real, typename Storage>
inline void FillRTable(int maximum, int retained,
                       const std::array<Real, 3>& delta, const Real* boys,
                       std::array<Storage, 3>& values) {
  Real* work = values[0].data();
  const auto finish = [&](int n) {
    work[0] = boys[n];
    if (n > 0 && n <= 2 && n <= retained) {
      std::copy_n(work, values[0].size(), values[n].data());
    }
  };
  const auto small = [&]<int kOrder>() {
    ForRPlan<kOrder>(
        [&](RStep step) {
          Real value = delta[step.axis] * work[step.first];
          if (step.weight) {
            value += step.weight * work[step.second];
          }
          work[step.out] = value;
        },
        finish);
  };
  if (retained == 0) {
    switch (maximum) {
      case 0:
        FillRLocal<0>(delta, boys, work);
        return;
      case 1:
        FillRLocal<1>(delta, boys, work);
        return;
      case 2:
        FillRLocal<2>(delta, boys, work);
        return;
      case 3:
        FillRLocal<3>(delta, boys, work);
        return;
      case 4:
        FillRLocal<4>(delta, boys, work);
        return;
      case 5:
        FillRLocal<5>(delta, boys, work);
        return;
      case 6:
        FillRLocal<6>(delta, boys, work);
        return;
      case 7:
        FillRLocal<7>(delta, boys, work);
        return;
      case 8:
        FillRLocal<8>(delta, boys, work);
        return;
      case 9:
        FillRLocal<9>(delta, boys, work);
        return;
      case 10:
        FillRLocal<10>(delta, boys, work);
        return;
      case 11:
        FillRLocal<11>(delta, boys, work);
        return;
      case 12:
        FillRLocal<12>(delta, boys, work);
        return;
      default:
        break;
    }
  }
  switch (maximum) {
    case 0:
      small.template operator()<0>();
      return;
    case 1:
      small.template operator()<1>();
      return;
    case 2:
      small.template operator()<2>();
      return;
    case 3:
      small.template operator()<3>();
      return;
    case 4:
      small.template operator()<4>();
      return;
    case 5:
      small.template operator()<5>();
      return;
    case 6:
      FillRSix(retained, delta, boys, values);
      return;
    default:
      break;
  }
  const auto* rows = kRRows.data() + HermiteCount(maximum - 1) - maximum;
  for (int degree = 0; degree <= maximum; ++degree) {
    for (int xy = degree; xy > 0; --xy) {
      const auto* group = rows + (xy - 1) * (xy + 2) / 2;
      for (int r = 0; r <= xy; ++r) {
        const auto step = group[r];
        Real* row = work + step.out;
        const Real* first = work + step.first;
        const Real* second = work + step.second;
        const Real shift = delta[step.axis], weight = step.weight;
        if (step.weight) {
          for (int z = 0; z <= degree - xy; ++z) {
            row[z] = shift * first[z] + weight * second[z];
          }
        } else {
          for (int z = 0; z <= degree - xy; ++z) {
            row[z] = shift * first[z];
          }
        }
      }
    }
    for (int z = degree; z > 0; --z) {
      Real value = delta[2] * work[z - 1];
      if (z > 1) {
        value += (z - 1) * work[z - 2];
      }
      work[z] = value;
    }
    finish(maximum - degree);
  }
}

static_assert(HermiteCount(12) < 0x8000);

constexpr int RMapStart(int order) {
  return order * (order + 1) * (order + 2) * (order + 3) / 24;
}

// Low orders cover s/p and mixed fdps without constructing an index map per
// call.
inline constexpr auto kSmallRMap = []() consteval {
  constexpr int count = RMapStart(7);
  std::array<std::uint16_t, static_cast<std::size_t>(count) * count> result{};
  std::array<Powers, HermiteCount(6)> powers{};
  int next = 0;
  for (int l = 0; l <= 6; ++l) {
    for (int x = l; x >= 0; --x) {
      for (int y = l - x; y >= 0; --y) {
        powers[next++] = {x, y, l - x - y};
      }
    }
  }
  for (int l = 0; l <= 6; ++l) {
    for (int r = 0; r <= 6; ++r) {
      const int start = RMapStart(l) * count + HermiteCount(l) * RMapStart(r);
      for (int i = 0; i < HermiteCount(l); ++i) {
        for (int j = 0; j < HermiteCount(r); ++j) {
          result[start + i * HermiteCount(r) + j] =
              RMapEntry(l + r, powers[i], powers[j]);
        }
      }
    }
  }
  return result;
}();

inline void RFillScalar(const std::uint16_t* map, const double* r, double* out,
                        std::size_t count, double factor) {
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = factor * (map[i] >> 15 ? -1. : 1.) * r[map[i] & 0x7fffu];
  }
}

#if MDGINT_SIMD_WIDTH == 4
[[gnu::target("avx2")]]
inline void RFill(const std::uint16_t* map, const double* r, double* out,
                  std::size_t count, double factor) {
  const auto index_mask = _mm_set1_epi32(0x7fff);
  const auto sign_mask =
      _mm256_set1_epi64x(std::numeric_limits<std::int64_t>::min());
  std::size_t i = 0;
  for (; i + 4 <= count; i += 4) {
    const auto code =
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(map + i));
    const auto values = _mm256_i32gather_pd(
        r, _mm_and_si128(_mm_cvtepu16_epi32(code), index_mask), 8);
    const auto sign = _mm256_and_si256(_mm256_cvtepi16_epi64(code), sign_mask);
    _mm256_storeu_pd(
        out + i,
        _mm256_mul_pd(_mm256_set1_pd(factor),
                      _mm256_xor_pd(values, _mm256_castsi256_pd(sign))));
  }
  RFillScalar(map + i, r, out + i, count - i, factor);
}

#elif MDGINT_SIMD_WIDTH == 8
[[gnu::target("avx2,avx512f")]]
inline void RFill(const std::uint16_t* map, const double* r, double* out,
                  std::size_t count, double factor) {
  const auto index_mask = _mm256_set1_epi32(0x7fff);
  const auto sign_mask =
      _mm512_set1_epi64(std::numeric_limits<std::int64_t>::min());
  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const auto code =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(map + i));
    const auto values = _mm512_i32gather_pd(
        _mm256_and_si256(_mm256_cvtepu16_epi32(code), index_mask), r, 8);
    const auto sign = _mm512_and_si512(_mm512_cvtepi16_epi64(code), sign_mask);
    _mm512_storeu_pd(out + i,
                     _mm512_mul_pd(_mm512_set1_pd(factor),
                                   _mm512_castsi512_pd(_mm512_xor_si512(
                                       _mm512_castpd_si512(values), sign))));
  }
  RFillScalar(map + i, r, out + i, count - i, factor);
}
#else
inline void RFill(const std::uint16_t* map, const double* r, double* out,
                  std::size_t count, double factor) {
  RFillScalar(map, r, out, count, factor);
}
#endif

inline void ExpandRMatrix(std::span<const std::uint16_t> map,
                          const double* values, double* output, double factor) {
  RFill(map.data(), values, output, map.size(), factor);
}

inline void ExpandRMatrix(int left, int right, const double* values,
                          double* output, double factor) {
  const auto* map =
      kSmallRMap.data() +
      static_cast<std::ptrdiff_t>(RMapStart(left)) * RMapStart(7) +
      static_cast<std::ptrdiff_t>(HermiteCount(left)) * RMapStart(right);
  RFill(map, values, output,
        static_cast<std::size_t>(HermiteCount(left)) * HermiteCount(right),
        factor);
}

inline void Validate(Operator op, int centers, bool spinor) {
  if (centers == 2) {
    if (op <= Operator::Nuclear || op == Operator::ScalarNuclearSS ||
        (spinor && (op == Operator::OverlapSS || op == Operator::NuclearSS))) {
      return;
    }
  } else if (op == Operator::Coulomb ||
             (spinor && op >= Operator::CoulombSSLL &&
              (op <= Operator::BreitSLSL || op == Operator::ScalarCoulombSSLL ||
               op == Operator::ScalarCoulombSSSS))) {
    return;
  }
  throw std::invalid_argument(
      "Operator is not supported by this integral overload");
}

inline void Validate(const Shell& shell) {
  if (shell.angular < 0 || shell.angular > kMaxAngular ||
      shell.contractions <= 0 || shell.exponents.empty() ||
      shell.exponents.size() >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      shell.exponents.size() >
          std::numeric_limits<std::size_t>::max() /
              static_cast<std::size_t>(shell.contractions) ||
      shell.coefficients.size() !=
          shell.exponents.size() *
              static_cast<std::size_t>(shell.contractions)) {
    throw std::invalid_argument(
        "Invalid shell shape or angular momentum above 6");
  }
  for (double exponent : shell.exponents) {
    if (!std::isfinite(exponent) || exponent <= 0) {
      throw std::invalid_argument(
          "Primitive exponents must be positive and finite");
    }
  }
  for (double coefficient : shell.coefficients) {
    if (!std::isfinite(coefficient)) {
      throw std::invalid_argument("Contraction coefficients must be finite");
    }
  }
  for (double coordinate : shell.center) {
    if (!std::isfinite(coordinate)) {
      throw std::invalid_argument("Shell centers must be finite");
    }
  }
}

inline void Validate(const Accuracy& accuracy) {
  if (accuracy.arithmetic != Arithmetic::FP64 &&
      accuracy.arithmetic != Arithmetic::Extended) {
    throw std::invalid_argument("Unknown arithmetic mode");
  }
  if (!std::isfinite(accuracy.boys_tolerance) || accuracy.boys_tolerance <= 0 ||
      accuracy.boys_tolerance >= 1) {
    throw std::invalid_argument("Boys tolerance must be between zero and one");
  }
}

inline void Validate(const std::vector<Nucleus>& nuclei) {
  for (const auto& nucleus : nuclei) {
    if (!std::isfinite(nucleus.charge) || !std::isfinite(nucleus.zeta) ||
        nucleus.zeta < 0 ||
        !std::all_of(
            nucleus.center.begin(), nucleus.center.end(),
            [](double value) { return std::isfinite(value); })) {
      throw std::invalid_argument("Nucleus values must be finite");
    }
  }
}

inline bool SameShell(const Shell& a, const Shell& b) {
  return a.center == b.center && a.angular == b.angular &&
         a.exponents == b.exponents && a.coefficients == b.coefficients &&
         a.contractions == b.contractions;
}

// Exact existing normalization/order, stored sparsely and expanded at compile
// time.
struct SphericalCoefficient {
  std::uint8_t angular, cartesian, spherical;
  double value;
};
inline constexpr auto kSphericalEntries = std::to_array<SphericalCoefficient>({
    // l = 0
    {0, 0, 0, 0x1.20dd750429b6dp-2},
    // l = 1
    {1, 0, 0, 0x1.f45437857749ap-2},
    {1, 1, 1, 0x1.f45437857749ap-2},
    {1, 2, 2, 0x1.f45437857749ap-2},
    // l = 2
    {2, 0, 2, -0x1.42f601a8c679ap-2},
    {2, 0, 4, 0x1.17b14102b0694p-1},
    {2, 1, 0, 0x1.17b14102b0694p+0},
    {2, 2, 3, 0x1.17b14102b0694p+0},
    {2, 3, 2, -0x1.42f601a8c679ap-2},
    {2, 3, 4, -0x1.17b14102b0694p-1},
    {2, 4, 1, 0x1.17b14102b0694p+0},
    {2, 5, 2, 0x1.42f601a8c679ap-1},
    // l = 3
    {3, 0, 4, -0x1.d403d065e56e9p-2},
    {3, 0, 6, 0x1.2e1a3183e613bp-1},
    {3, 1, 0, 0x1.c5274a45d91d8p+0},
    {3, 1, 2, -0x1.d403d065e56e9p-2},
    {3, 2, 3, -0x1.1e9973d058e84p+0},
    {3, 2, 5, 0x1.71ff8e45cad2ep+0},
    {3, 3, 4, -0x1.d403d065e56e9p-2},
    {3, 3, 6, -0x1.c5274a45d91d8p+0},
    {3, 4, 1, 0x1.71ff8e45cad2ep+1},
    {3, 5, 4, 0x1.d403d065e56eap+0},
    {3, 6, 0, -0x1.2e1a3183e613bp-1},
    {3, 6, 2, -0x1.d403d065e56e9p-2},
    {3, 7, 3, -0x1.1e9973d058e84p+0},
    {3, 7, 5, -0x1.71ff8e45cad2ep+0},
    {3, 8, 2, 0x1.d403d065e56eap+0},
    {3, 9, 3, 0x1.7e21efc0768bp-1},
    // l = 4
    {4, 0, 4, 0x1.44f923a4aeedbp-2},
    {4, 0, 6, -0x1.e471027d29b67p-2},
    {4, 0, 8, 0x1.406d8aa0d83a4p-1},
    {4, 1, 0, 0x1.406d8aa0d83a4p+1},
    {4, 1, 2, -0x1.e471027d29b67p-1},
    {4, 2, 5, -0x1.00e9f3901edf5p+1},
    {4, 2, 7, 0x1.c5274a45d91d8p+0},
    {4, 3, 4, 0x1.44f923a4aeedbp-1},
    {4, 3, 8, -0x1.e0a44ff144576p+1},
    {4, 4, 1, 0x1.53dd77b462d62p+2},
    {4, 4, 3, -0x1.00e9f3901edf5p+1},
    {4, 5, 4, -0x1.44f923a4aeedap+1},
    {4, 5, 6, 0x1.6b54c1dddf48ep+1},
    {4, 6, 0, -0x1.406d8aa0d83a4p+1},
    {4, 6, 2, -0x1.e471027d29b67p-1},
    {4, 7, 5, -0x1.00e9f3901edf5p+1},
    {4, 7, 7, -0x1.53dd77b462d62p+2},
    {4, 8, 2, 0x1.6b54c1dddf48ep+2},
    {4, 9, 5, 0x1.568d44c02929bp+1},
    {4, 10, 4, 0x1.44f923a4aeedbp-2},
    {4, 10, 6, 0x1.e471027d29b67p-2},
    {4, 10, 8, 0x1.406d8aa0d83a4p-1},
    {4, 11, 1, -0x1.c5274a45d91d8p+0},
    {4, 11, 3, -0x1.00e9f3901edf5p+1},
    {4, 12, 4, -0x1.44f923a4aeedap+1},
    {4, 12, 6, -0x1.6b54c1dddf48ep+1},
    {4, 13, 3, 0x1.568d44c02929bp+1},
    {4, 14, 4, 0x1.b14c2f863e926p-1},
    // l = 5
    {5, 0, 6, 0x1.cfd13f36df79bp-2},
    {5, 0, 8, -0x1.f4fae28019a83p-2},
    {5, 0, 10, 0x1.50114f179e96cp-1},
    {5, 1, 0, 0x1.a415a2dd863c6p+1},
    {5, 1, 2, -0x1.77bc29e0133e2p+0},
    {5, 1, 4, 0x1.cfd13f36df79bp-2},
    {5, 2, 5, 0x1.c116d850e960cp+0},
    {5, 2, 7, -0x1.32c94e82e889dp+1},
    {5, 2, 9, 0x1.09af4d7ffa13bp+1},
    {5, 3, 6, 0x1.cfd13f36df79bp-1},
    {5, 3, 8, 0x1.f4fae28019a82p-1},
    {5, 3, 10, -0x1.a415a2dd863c6p+2},
    {5, 4, 1, 0x1.09af4d7ffa13bp+3},
    {5, 4, 3, -0x1.32c94e82e889dp+2},
    {5, 5, 6, -0x1.5bdcef69279b4p+2},
    {5, 5, 8, 0x1.f4fae28019a84p+1},
    {5, 6, 0, -0x1.a415a2dd863c6p+2},
    {5, 6, 2, -0x1.f4fae28019a82p-1},
    {5, 6, 4, 0x1.cfd13f36df79bp-1},
    {5, 7, 5, 0x1.c116d850e960cp+1},
    {5, 7, 9, -0x1.8e86f43ff71d9p+3},
    {5, 8, 2, 0x1.77bc29e0133e3p+3},
    {5, 8, 4, -0x1.5bdcef69279b4p+2},
    {5, 9, 5, -0x1.2b649035f0eb2p+2},
    {5, 9, 7, 0x1.32c94e82e889cp+2},
    {5, 10, 6, 0x1.cfd13f36df79bp-2},
    {5, 10, 8, 0x1.77bc29e0133e2p+0},
    {5, 10, 10, 0x1.a415a2dd863c6p+1},
    {5, 11, 1, -0x1.09af4d7ffa13bp+3},
    {5, 11, 3, -0x1.32c94e82e889dp+2},
    {5, 12, 6, -0x1.5bdcef69279b4p+2},
    {5, 12, 8, -0x1.77bc29e0133e3p+3},
    {5, 13, 3, 0x1.32c94e82e889cp+3},
    {5, 14, 6, 0x1.cfd13f36df79dp+1},
    {5, 15, 0, 0x1.50114f179e96cp-1},
    {5, 15, 2, 0x1.f4fae28019a83p-2},
    {5, 15, 4, 0x1.cfd13f36df79bp-2},
    {5, 16, 5, 0x1.c116d850e960cp+0},
    {5, 16, 7, 0x1.32c94e82e889dp+1},
    {5, 16, 9, 0x1.09af4d7ffa13bp+1},
    {5, 17, 2, -0x1.f4fae28019a84p+1},
    {5, 17, 4, -0x1.5bdcef69279b4p+2},
    {5, 18, 5, -0x1.2b649035f0eb2p+2},
    {5, 18, 7, -0x1.32c94e82e889cp+2},
    {5, 19, 4, 0x1.cfd13f36df79dp+1},
    {5, 20, 5, 0x1.df074d231b12p-1},
    // l = 6
    {6, 0, 6, -0x1.45796cbf7209dp-2},
    {6, 0, 8, 0x1.d7a8373d0a21dp-2},
    {6, 0, 10, -0x1.025654a6adc03p-1},
    {6, 0, 12, 0x1.5dca4e99e480ep-1},
    {6, 1, 0, 0x1.0657baf36b60bp+2},
    {6, 1, 2, -0x1.025654a6adc03p+1},
    {6, 1, 4, 0x1.d7a8373d0a21dp-1},
    {6, 2, 7, 0x1.74e0af1cec1a7p+1},
    {6, 2, 9, -0x1.61be296dc7996p+1},
    {6, 2, 11, 0x1.2eed606fefa75p+1},
    {6, 3, 6, -0x1.e836231f2b0ecp-1},
    {6, 3, 8, 0x1.d7a8373d0a21dp-2},
    {6, 3, 10, 0x1.42ebe9d059303p+1},
    {6, 3, 12, -0x1.47eda9b04638dp+3},
    {6, 4, 1, 0x1.7aa8b88beb912p+3},
    {6, 4, 3, -0x1.094e9f1255b3p+3},
    {6, 4, 5, 0x1.74e0af1cec1a7p+1},
    {6, 5, 6, 0x1.6e289a57604b2p+2},
    {6, 5, 8, -0x1.d7a8373d0a21cp+2},
    {6, 5, 10, 0x1.42ebe9d059304p+2},
    {6, 6, 0, -0x1.b53ce2405da12p+3},
    {6, 6, 4, 0x1.d7a8373d0a21dp+0},
    {6, 7, 7, 0x1.74e0af1cec1a7p+2},
    {6, 7, 9, 0x1.61be296dc7995p+2},
    {6, 7, 11, -0x1.7aa8b88beb912p+4},
    {6, 8, 2, 0x1.42ebe9d059304p+4},
    {6, 8, 4, -0x1.d7a8373d0a21cp+3},
    {6, 9, 7, -0x1.74e0af1cec1a8p+3},
    {6, 9, 9, 0x1.d7a8373d0a21dp+2},
    {6, 10, 6, -0x1.e836231f2b0ecp-1},
    {6, 10, 8, -0x1.d7a8373d0a21dp-2},
    {6, 10, 10, 0x1.42ebe9d059303p+1},
    {6, 10, 12, 0x1.47eda9b04638dp+3},
    {6, 11, 1, -0x1.7aa8b88beb912p+4},
    {6, 11, 3, -0x1.61be296dc7995p+2},
    {6, 11, 5, 0x1.74e0af1cec1a7p+2},
    {6, 12, 6, 0x1.6e289a57604b2p+3},
    {6, 12, 10, -0x1.e461deb885c86p+4},
    {6, 13, 3, 0x1.61be296dc7996p+4},
    {6, 13, 5, -0x1.74e0af1cec1a8p+3},
    {6, 14, 6, -0x1.e836231f2b0ecp+2},
    {6, 14, 8, 0x1.d7a8373d0a21ep+2},
    {6, 15, 0, 0x1.0657baf36b60bp+2},
    {6, 15, 2, 0x1.025654a6adc03p+1},
    {6, 15, 4, 0x1.d7a8373d0a21dp-1},
    {6, 16, 7, 0x1.74e0af1cec1a7p+1},
    {6, 16, 9, 0x1.094e9f1255b3p+3},
    {6, 16, 11, 0x1.7aa8b88beb912p+3},
    {6, 17, 2, -0x1.42ebe9d059304p+4},
    {6, 17, 4, -0x1.d7a8373d0a21cp+3},
    {6, 18, 7, -0x1.74e0af1cec1a8p+3},
    {6, 18, 9, -0x1.61be296dc7996p+4},
    {6, 19, 4, 0x1.d7a8373d0a21ep+3},
    {6, 20, 7, 0x1.2a4d58e3f015p+2},
    {6, 21, 6, -0x1.45796cbf7209dp-2},
    {6, 21, 8, -0x1.d7a8373d0a21dp-2},
    {6, 21, 10, -0x1.025654a6adc03p-1},
    {6, 21, 12, -0x1.5dca4e99e480ep-1},
    {6, 22, 1, 0x1.2eed606fefa75p+1},
    {6, 22, 3, 0x1.61be296dc7996p+1},
    {6, 22, 5, 0x1.74e0af1cec1a7p+1},
    {6, 23, 6, 0x1.6e289a57604b2p+2},
    {6, 23, 8, 0x1.d7a8373d0a21cp+2},
    {6, 23, 10, 0x1.42ebe9d059304p+2},
    {6, 24, 3, -0x1.d7a8373d0a21dp+2},
    {6, 24, 5, -0x1.74e0af1cec1a8p+3},
    {6, 25, 6, -0x1.e836231f2b0ecp+2},
    {6, 25, 8, -0x1.d7a8373d0a21ep+2},
    {6, 26, 5, 0x1.2a4d58e3f015p+2},
    {6, 27, 6, 0x1.046123cc5b3b5p+0},
});

template <typename Real>
constexpr Real NativeCoefficientSqrt(Real y) {
  Real x = 1;
  constexpr Real tolerance = std::is_same_v<Real, double>
                                 ? Real(1e-15)
                                 : 4 * std::numeric_limits<Real>::epsilon();
  const auto absolute = [](Real v) { return v < 0 ? -v : v; };
  while (absolute(x * x - y) / std::max(x * x, y) > tolerance) {
    x = (x + y / x) / 2;
  }
  return x;
}

template <typename Real = double>
constexpr Real NativePureCoefficient(int l, int m, Powers powers) {
  const auto [lx, ly, lz] = powers;
  const auto factorial = [](int n, int step = 1) {
    Real value = 1;
    for (int i = n; i > 0; i -= step) {
      value *= i;
    }
    return value;
  };
  const auto binomial = [&](int n, int k) {
    return std::int64_t(factorial(n) / (factorial(k) * factorial(n - k)));
  };
  const auto parity = [](int n) { return n % 2 ? -1 : 1; };
  const auto absolute = [](auto x) { return x < 0 ? -x : x; };
  const int abs_m = absolute(m), j = (lx + ly - abs_m) / 2;
  if (l != lx + ly + lz || (lx + ly - abs_m) % 2 || j < 0 ||
      (m >= 0 ? 1 : -1) != parity(absolute(abs_m - lx))) {
    return 0.;
  }
  Real prefactor = NativeCoefficientSqrt(
      (factorial(2 * lx) * factorial(2 * ly) * factorial(2 * lz)) /
      factorial(2 * l) * (factorial(l - abs_m) / factorial(l)) /
      factorial(l + abs_m) / (factorial(lx) * factorial(ly) * factorial(lz)));
  prefactor /= (1L << l);
  prefactor *= parity(m < 0 ? (abs_m - lx - 1) / 2 : (abs_m - lx) / 2);
  Real sum = 0;
  for (int i = j; i <= (l - abs_m) / 2; ++i) {
    Real weight = binomial(l, i) * binomial(i, j);
    weight *= parity(i) * factorial(2 * (l - i)) / factorial(l - abs_m - 2 * i);
    Real inner = 0;
    for (int k = std::max((lx - abs_m) / 2, 0); k <= std::min(j, lx / 2); ++k) {
      if (lx - 2 * k <= abs_m) {
        inner += binomial(j, k) * binomial(abs_m, lx - 2 * k) * parity(k);
      }
    }
    sum += weight * inner;
  }
  sum *= NativeCoefficientSqrt(
      factorial(2 * l - 1, 2) /
      (factorial(2 * lx - 1, 2) * factorial(2 * ly - 1, 2) *
       factorial(2 * lz - 1, 2)));
  return m == 0 ? prefactor * sum
                : std::numbers::sqrt2_v<Real> * prefactor * sum;
}

template <typename Real, int kAngular>
inline constexpr auto kAccurateSphericalCoefficients = []() consteval {
  constexpr int cart = (kAngular + 1) * (kAngular + 2) / 2,
                pure = 2 * kAngular + 1;
  constexpr Real norm = NativeCoefficientSqrt(
      static_cast<Real>(2 * kAngular + 1) / (4 * std::numbers::pi_v<Real>));
  std::array<Real, static_cast<std::size_t>(cart) * pure> result{};
  for (int c = 0; c < cart; ++c) {
    for (int p = 0; p < pure; ++p) {
      result[c * pure + p] =
          norm * NativePureCoefficient<Real>(
                     kAngular, (kAngular == 1 ? (p + 2) % 3 : p) - kAngular,
                     kAngularPowers[HermiteCount(kAngular - 1) + c]);
    }
  }
  return result;
}();

template <int kAngular>
inline constexpr auto kSphericalCoefficients = []() consteval {
  constexpr int cartesian = (kAngular + 1) * (kAngular + 2) / 2;
  constexpr int spherical = 2 * kAngular + 1;
  std::array<double, static_cast<std::size_t>(cartesian) * spherical> values{};
  for (const auto& term : kSphericalEntries) {
    if (term.angular == kAngular) {
      values[term.cartesian * spherical + term.spherical] = term.value;
    }
  }
  return values;
}();

template <typename Real>
inline std::span<const Real> Cart2SphView(int angular) {
  static constexpr auto kMatrices = []<std::size_t... kL>(
                                        std::index_sequence<kL...>) {
    if constexpr (std::is_same_v<Real, double>) {
      return std::array{std::span<const Real>(kSphericalCoefficients<kL>)...};
    } else {
      return std::array{
          std::span<const Real>(kAccurateSphericalCoefficients<Real, kL>)...};
    }
  }(std::make_index_sequence<kMaxAngular + 1>{});
  return kMatrices[angular];
}

inline const std::vector<double>& Cart2Sph(int angular) {
  static const std::array kMatrices{
      std::vector<double>(kSphericalCoefficients<0>.begin(),
                          kSphericalCoefficients<0>.end()),
      std::vector<double>(kSphericalCoefficients<1>.begin(),
                          kSphericalCoefficients<1>.end()),
      std::vector<double>(kSphericalCoefficients<2>.begin(),
                          kSphericalCoefficients<2>.end()),
      std::vector<double>(kSphericalCoefficients<3>.begin(),
                          kSphericalCoefficients<3>.end()),
      std::vector<double>(kSphericalCoefficients<4>.begin(),
                          kSphericalCoefficients<4>.end()),
      std::vector<double>(kSphericalCoefficients<5>.begin(),
                          kSphericalCoefficients<5>.end()),
      std::vector<double>(kSphericalCoefficients<6>.begin(),
                          kSphericalCoefficients<6>.end())};
  return kMatrices[angular];
}

template <typename Real>
inline const std::vector<Real>& Cart2Sph(int angular) {
  if constexpr (std::is_same_v<Real, double>) {
    return Cart2Sph(angular);
  } else {
    static const auto kMatrices =
        []<std::size_t... kI>(std::index_sequence<kI...>) {
          return std::array{std::vector<Real>(
              kAccurateSphericalCoefficients<Real, kI>.begin(),
              kAccurateSphericalCoefficients<Real, kI>.end())...};
        }(std::make_index_sequence<kMaxAngular + 1>{});
    return kMatrices[angular];
  }
}

#if MDGINT_SIMD_WIDTH <= 1
inline void ContractKetPP(int rows, const double* kernel,
                          const double* coefficients, double* result) {
  static constexpr auto kSupport = MakePPContractionMap();
  for (int row = 0; row < rows; ++row) {
    for (int column = 0; column < 9; ++column) {
      double high = 0, low = 0;
      for (int q : kSupport[column]) {
        if (q < 0) {
          continue;
        }
        const double a = kernel[row * 10 + q],
                     b = coefficients[column * 10 + q];
        const double product = a * b, product_error = std::fma(a, b, -product);
        const double sum = high + product, shift = sum - high;
        low += ((high - (sum - shift)) + (product - shift)) + product_error;
        high = sum;
      }
      result[row * 9 + column] = high + low;
    }
  }
}
inline void AccumulateProduct(std::span<const double> term,
                              std::span<double> sum, std::span<double> error,
                              double first, double second) {
  assert(term.size() == sum.size() && term.size() == error.size());
  if (first == 0 || second == 0) {
    return;
  }
  const double weight = first * second,
               weight_error = std::fma(first, second, -weight);
  for (std::size_t i = 0; i < term.size(); ++i) {
    const double product = weight * term[i];
    const double product_error =
        std::fma(weight, term[i], -product) + weight_error * term[i];
    const double next = sum[i] + product, shift = next - sum[i];
    error[i] += ((sum[i] - (next - shift)) + (product - shift)) + product_error;
    sum[i] = next;
  }
}

#endif

// SIMD kernels.
#if MDGINT_SIMD_WIDTH > 1

struct NuclearPacket {
  using Vector = typename QuartetPacket<MDGINT_SIMD_WIDTH>::Vector;
  Vector charge;
  std::array<Vector, 3> center;
};

inline void PackNuclei(std::span<const Nucleus> nuclei,
                       std::span<NuclearPacket> packets) {
  constexpr int width = MDGINT_SIMD_WIDTH;
  using Vector = NuclearPacket::Vector;
  for (std::size_t group = 0; group < packets.size(); ++group) {
    packets[group].charge = mdgint::SimdGenerate<Vector>([&](auto lane) {
      const std::size_t index = group * width + lane;
      return index < nuclei.size() ? nuclei[index].charge : 0.;
    });
    for (int axis = 0; axis < 3; ++axis) {
      packets[group].center[axis] =
          mdgint::SimdGenerate<Vector>([&](auto lane) {
            const auto index =
                std::min(group * width + lane, nuclei.size() - 1);
            return nuclei[index].center[axis];
          });
    }
  }
}

// Keep scalar rounding when cancellation amplifies last-bit changes.
template <int kWidth, int kOrder>
#if defined(__GNUC__) && !defined(__clang__)
[[gnu::optimize("fp-contract=off")]]
#endif
inline void SumNuclearPacket(double exponent, const Vec3& origin,
                             const Vec3& shift, std::span<const Nucleus> nuclei,
                             double tolerance, std::span<double> output) {
  using Packet = QuartetPacket<kWidth>;
  using Vector = typename Packet::Vector;
  std::array<Vector, HermiteCount(kOrder)> work;
  for (std::size_t offset = 0; offset < nuclei.size(); offset += kWidth) {
    const int count =
        static_cast<int>(std::min<std::size_t>(kWidth, nuclei.size() - offset));
    std::array<Packet, 3> delta;
    Packet charge;
    // Repeat a valid input in tail lanes; consume only the active outputs.
    charge.value = mdgint::SimdGenerate<Vector>([&](auto lane) {
      return nuclei[offset + std::min<int>(lane, count - 1)].charge;
    });
    for (int d = 0; d < 3; ++d) {
      delta[d].value = mdgint::SimdGenerate<Vector>([&](auto lane) {
        const auto& nucleus = nuclei[offset + std::min<int>(lane, count - 1)];
        return (origin[d] - nucleus.center[d]) + shift[d];
      });
    }
    Packet argument;
    argument.value = exponent * (delta[0].value * delta[0].value +
                                 delta[1].value * delta[1].value +
                                 delta[2].value * delta[2].value);
    std::array<Packet, kOrder + 1> boys;
    QuartetBoys<kWidth, kOrder>(argument, tolerance, boys);
    double power = 1;
    for (int n = 0; n <= kOrder; ++n) {
      boys[n].value *= power;
      power *= -2 * exponent;
    }
    const auto step_value = [&](RStep step) {
      Vector value = delta[step.axis].value * work[step.first];
      if (step.weight) {
        value += static_cast<double>(step.weight) * work[step.second];
      }
      work[step.out] = value;
    };
    if constexpr (kOrder <= 12) {
      const std::array<Vector, 3> displacement{delta[0].value, delta[1].value,
                                               delta[2].value};
      std::array<Vector, kOrder + 1> radial;
      for (int n = 0; n <= kOrder; ++n) {
        radial[n] = boys[n].value;
      }
      const auto emit = [&](auto state) {
        work[RMapOffset(kOrder, decltype(state)::kPowers)] = state.value;
      };
      VisitRStates<kOrder>(emit, displacement, radial,
                           std::make_index_sequence<kOrder + 1>{});
    } else {
      static constexpr auto kPlan = MakeRPlan<kOrder>();
      for (int degree = 0; degree <= kOrder; ++degree) {
        for (int p = kPlan.starts[degree]; p < kPlan.starts[degree + 1]; ++p) {
          step_value(kPlan.steps[p]);
        }
        work[0] = boys[kOrder - degree].value;
      }
    }
    // Retain the original charge summation order for every Hermite coefficient.
    for (std::size_t p = 0; p < output.size(); ++p) {
      const Vector weighted = charge.value * work[p];
      for (int lane = 0; lane < count; ++lane) {
        output[p] -= weighted.get(lane);
      }
    }
  }
}

inline void SumNuclearR(int order, double exponent, const Vec3& origin,
                        const Vec3& shift, std::span<const Nucleus> nuclei,
                        double tolerance, std::span<double> output) {
  assert(output.size() == std::size_t(HermiteCount(order)));
  const auto evaluate = [&]<int kOrder>() {
    SumNuclearPacket<MDGINT_SIMD_WIDTH, kOrder>(exponent, origin, shift, nuclei,
                                                tolerance, output);
  };
  switch (order) {
    case 0:
      evaluate.template operator()<0>();
      return;
    case 1:
      evaluate.template operator()<1>();
      return;
    case 2:
      evaluate.template operator()<2>();
      return;
    case 3:
      evaluate.template operator()<3>();
      return;
    case 4:
      evaluate.template operator()<4>();
      return;
    case 5:
      evaluate.template operator()<5>();
      return;
    case 6:
      evaluate.template operator()<6>();
      return;
    case 7:
      evaluate.template operator()<7>();
      return;
    case 8:
      evaluate.template operator()<8>();
      return;
    case 9:
      evaluate.template operator()<9>();
      return;
    case 10:
      evaluate.template operator()<10>();
      return;
    case 11:
      evaluate.template operator()<11>();
      return;
    case 12:
      evaluate.template operator()<12>();
      return;
    case 13:
      evaluate.template operator()<13>();
      return;
    case 14:
      evaluate.template operator()<14>();
      return;
    default:
      break;
  }
  throw std::logic_error("Unsupported nuclear Hermite order");
}

// Preserve nuclear rounding while enabling fused matrix contractions.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=fast")
#endif

// Keep the p kernel separate: GCC's combined dispatch regressed pppp.
[[gnu::flatten]] inline void ContractKetPP(int rows, const double* kernel,
                                           const double* coefficients,
                                           double* result) {
  using Vector = typename QuartetPacket<MDGINT_SIMD_WIDTH>::Vector;
  constexpr int width = Vector::size;
  static constexpr auto kSupport = MakePPContractionMap();
  for (int begin = 0; begin < rows; begin += width) {
    const int active = std::min(width, rows - begin);
    std::array<Vector, 10> r;
    for (int q = 0; q < 10; ++q) {
      r[q] = mdgint::SimdGenerate<Vector>([&](auto lane) {
        return kernel[(begin + std::min<int>(lane, active - 1)) * 10 + q];
      });
    }
    [&]<std::size_t... kColumn>(std::index_sequence<kColumn...>) {
      const auto column = [&](auto c) {
        Vector high{}, low{};
        [&]<std::size_t... kTerm>(std::index_sequence<kTerm...>) {
          const auto term = [&](auto t) {
            constexpr int q = kSupport[c][t];
            if constexpr (q >= 0) {
              const Vector b(coefficients[c * 10 + q]);
              const Vector product = r[q] * b;
              const Vector product_error = mdgint::SimdFma(r[q], b, -product);
              const Vector sum = high + product;
              const Vector shift = sum - high;
              low +=
                  ((high - (sum - shift)) + (product - shift)) + product_error;
              high = sum;
            }
          };
          (term(std::integral_constant<int, kTerm>{}), ...);
        }(std::make_index_sequence<4>{});
        const Vector value = high + low;
        for (int lane = 0; lane < active; ++lane) {
          result[(begin + lane) * 9 + c] = value.get(lane);
        }
      };
      (column(std::integral_constant<int, kColumn>{}), ...);
    }(std::make_index_sequence<9>{});
  }
}

[[gnu::flatten]] inline void AccumulateProduct(std::span<const double> term,
                                               std::span<double> sum,
                                               std::span<double> error,
                                               double first, double second) {
  assert(term.size() == sum.size() && term.size() == error.size());
  if (first == 0 || second == 0) {
    return;
  }
  using Vector = typename QuartetPacket<MDGINT_SIMD_WIDTH>::Vector;
  constexpr int width = Vector::size;
  const Vector a(first), b(second), weight = a * b;
  const Vector weight_error = mdgint::SimdFma(a, b, -weight);
  const auto accumulate = [&](Vector value, Vector high, Vector low) {
    const Vector product = weight * value;
    const Vector product_error =
        mdgint::SimdFma(weight, value, -product) + weight_error * value;
    const Vector next = high + product, shift = next - high;
    low += ((high - (next - shift)) + (product - shift)) + product_error;
    return std::array{next, low};
  };
  std::size_t begin = 0;
  for (; width <= term.size() - begin; begin += width) {
    const auto result =
        accumulate(Vector::load_unaligned(term.data() + begin),
                   Vector::load_unaligned(sum.data() + begin),
                   Vector::load_unaligned(error.data() + begin));
    result[0].store_unaligned(sum.data() + begin);
    result[1].store_unaligned(error.data() + begin);
  }
  if (begin != term.size()) {
    const auto active = term.size() - begin;
    const auto result = accumulate(
        mdgint::SimdLoadPartial<Vector>(term.data() + begin, active),
        mdgint::SimdLoadPartial<Vector>(sum.data() + begin, active),
        mdgint::SimdLoadPartial<Vector>(error.data() + begin, active));
    mdgint::SimdStorePartial(result[0], sum.data() + begin, active);
    mdgint::SimdStorePartial(result[1], error.data() + begin, active);
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif

}  // namespace mdgint
#endif
