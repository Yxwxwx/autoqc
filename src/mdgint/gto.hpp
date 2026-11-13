#ifndef MDGINT_GTO_HPP
#define MDGINT_GTO_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "boys.hpp"
#include "core.hpp"
#include "kernels.hpp"
#include "mdgint.hpp"

namespace mdgint {

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=fast")
#endif

[[gnu::always_inline]] constexpr int HermiteIndex(Powers p) {
  const int degree = p[0] + p[1] + p[2], yz = p[1] + p[2];
  return HermiteCount(degree - 1) + yz * (yz + 1) / 2 + p[2];
}

template <typename Real, int kA, int kB, int kP = kA + kB>
struct PairHermite {
  std::array<std::array<std::array<std::array<Real, kP + 1>, kB + 1>, kA + 1>,
             3>
      data;

  [[gnu::always_inline]] const Real* Axis(int axis, int a, int b) const {
    return data[axis][a][b].data();
  }

  [[gnu::always_inline]] PairHermite(Real alpha, Real beta,
                                     const std::array<Real, 3>& difference) {
    constexpr bool transpose = kB < kA;
    const auto set = [&](int a, int b, int p, int axis) -> Real& {
      if constexpr (transpose) {
        std::swap(a, b);
      }
      return data[axis][a][b][p];
    };
    if constexpr (transpose) {
      const std::array<Real, 3> reversed{-difference[0], -difference[1],
                                         -difference[2]};
      Init<kB, kA>(beta, alpha, reversed, set);
    } else {
      Init<kA, kB>(alpha, beta, difference, set);
    }
  }

 private:
  template <int kLimit, std::size_t kN>
  [[gnu::always_inline]] static void Raise(int degree, const Real& inverse,
                                           const Real& shift,
                                           std::array<Real, kN>& values) {
    if constexpr (kLimit > 0) {
      std::array<Real, kN> next{};
      next[0] = shift * values[0] + values[1];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 13
#endif
      for (int p = 1; p < degree; ++p) {
        next[p] = inverse * values[p - 1] + shift * values[p];
        next[p] += Real(p + 1) * values[p + 1];
      }
      next[degree] = inverse * values[degree - 1];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 13
#endif
      for (int p = 0; p <= degree; ++p) {
        values[p] = next[p];
      }
    }
  }

  template <int kFirst, int kSecond, typename Set>
  [[gnu::always_inline]] static void Init(Real alpha, Real beta,
                                          const std::array<Real, 3>& difference,
                                          Set&& set) {
#if defined(__clang__)
    // Keep three-coordinate SLP from dividing by zero in unused lanes.
#pragma clang fp exceptions(maytrap)
#endif
    constexpr int degree = kFirst + kSecond;
    const Real exponent = alpha + beta, inverse = Real(0.5) / exponent;
    const Real reduced = alpha * beta / exponent;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 3
#endif
    for (int axis = 0; axis < 3; ++axis) {
      const Real shift_a = -(reduced * difference[axis] / alpha);
      const Real shift_b = reduced * difference[axis] / beta;
      std::array<Real, kSecond + 1> ket{};
      ket[0] = 1;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 9
#endif
      for (int b = 0; b <= kSecond; ++b) {
        if (b) {
          Raise<degree>(b, inverse, shift_b, ket);
        }
        std::array<Real, std::max(degree + 1, kP + 1)> pair{};
        for (int p = 0; p <= b; ++p) {
          if (b + p > degree + kP) {
            break;
          }
          pair[p] = ket[p];
        }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 9
#endif
        for (int a = 0; a <= kFirst; ++a) {
          if (a) {
            Raise<degree + kP>(a + b, inverse, shift_a, pair);
          }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 13
#endif
          for (int p = 0; p <= kP; ++p) {
            set(a, b, p, axis) = pair[p];
          }
        }
      }
    }
  }
};

template <bool kPure>
constexpr int NativeOrbitalIndex(int component, int size) {
  if constexpr (kPure) {
    return size == 3 ? (component + 2) % 3 : component;
  } else {
    return component;
  }
}

template <int kAngular>
inline constexpr auto kNativePureCoefficients = []() consteval {
  constexpr int cartesian = (kAngular + 1) * (kAngular + 2) / 2,
                pure = 2 * kAngular + 1;
  std::array<double, static_cast<std::size_t>(cartesian) * pure> values{};
  for (int c = 0; c < cartesian; ++c) {
    for (int p = 0; p < pure; ++p) {
      values[c * pure + p] =
          NativePureCoefficient(kAngular, p - kAngular,
                                kAngularPowers[HermiteCount(kAngular - 1) + c]);
    }
  }
  return values;
}();

template <typename T>
struct NativeHermite {
  T exponent, coefficient;
  std::array<T, 3> shift;
  T inverse;
};

template <int kA, int kB, typename T>
inline void NativeCartesianPairToPure(const T* src, T* dst) {
  constexpr int ca = (kA + 1) * (kA + 2) / 2, cb = (kB + 1) * (kB + 2) / 2;
  constexpr int sa = 2 * kA + 1, sb = 2 * kB + 1;
  T intermediate[cb][sa];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 28
#endif
  for (int j = 0; j < cb; ++j) {
    [&]<std::size_t... kI>(std::index_sequence<kI...>) {
      const auto transform = [&](auto i) {
        T value(0);
        [&]<std::size_t... kC>(std::index_sequence<kC...>) {
          const auto term = [&](auto c) {
            constexpr double coefficient =
                kNativePureCoefficients<kA>[c * sa + i];
            if constexpr (coefficient != 0) {
              value += coefficient * src[c + j * ca];
            }
          };
          (term(std::integral_constant<int, kC>{}), ...);
        }(std::make_index_sequence<ca>{});
        intermediate[j][i] = value;
      };
      (transform(std::integral_constant<int, kI>{}), ...);
    }(std::make_index_sequence<sa>{});
  }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 13
#endif
  for (int i = 0; i < sa; ++i) {
    [&]<std::size_t... kJ>(std::index_sequence<kJ...>) {
      const auto transform = [&](auto j) {
        T value(0);
        [&]<std::size_t... kC>(std::index_sequence<kC...>) {
          const auto term = [&](auto c) {
            constexpr double coefficient =
                kNativePureCoefficients<kB>[c * sb + j];
            if constexpr (coefficient != 0) {
              value += coefficient * intermediate[c][i];
            }
          };
          (term(std::integral_constant<int, kC>{}), ...);
        }(std::make_index_sequence<cb>{});
        dst[i + j * sa] += value;
      };
      (transform(std::integral_constant<int, kJ>{}), ...);
    }(std::make_index_sequence<sb>{});
  }
}

template <int kA, int kB>
#if defined(MDGINT_PROJECTION_AVX512VL)
[[gnu::flatten, gnu::target("fma,avx512vl")]]
#elif defined(__GNUC__) || defined(__clang__)
[[gnu::flatten]]
#endif
inline void NativeCartesianPairToPure(const double* src, double* dst) {
  NativeCartesianPairToPure<kA, kB, double>(src, dst);
}

template <int kL, typename T>
inline void NativeSolidPairTransform(const std::array<T, 3>& shift,
                                     const T& inverse, T* matrix);

template <int kA, int kB, bool kProject, typename T>
inline void NativeMakePairBasis(const T& a1, const T& c1,
                                const std::array<T, 3>& r1, const T& a2,
                                const T& c2, const std::array<T, 3>& r2,
                                int phase, NativeHermite<T>* h,
                                T* hermite_to_ao) {
  constexpr int ca = (kA + 1) * (kA + 2) / 2, cb = (kB + 1) * (kB + 2) / 2;
  constexpr int nab = kProject ? (2 * kA + 1) * (2 * kB + 1) : ca * cb;
  using std::exp;
  std::array<T, 3> difference;
  T distance(0);
  for (int axis = 0; axis < 3; ++axis) {
    difference[axis] = r1[axis] - r2[axis];
    distance += difference[axis] * difference[axis];
  }
  const T kab = exp(-(a1 * a2) / (a1 + a2) * distance);
  h->exponent = a1 + a2;
  h->coefficient = c1 * c2 * kab;
  for (int axis = 0; axis < 3; ++axis) {
    h->shift[axis] = -(a2 / (a1 + a2)) * difference[axis];
  }
  T power(1);
  for (int i = 1; i <= kA + kB; ++i) {
    power *= phase * 2 * (a1 + a2);
  }
  h->inverse = T(1) / power;

  if constexpr ((kA == 0 || kB == 0) && kA + kB >= 2) {
    if constexpr (kProject) {
      auto shift = h->shift;
      if constexpr (kA == 0) {
        for (int axis = 0; axis < 3; ++axis) {
          shift[axis] = (a1 / (a1 + a2)) * difference[axis];
        }
      }
      // Harmonic self-traces vanish before the Hermite expansion.
      NativeSolidPairTransform<kA + kB>(shift, T(phase * .5) / (a1 + a2),
                                        hermite_to_ao);
      return;
    }
  }

  const PairHermite<T, kA, kB, kA + kB> e(a1, a2, difference);
  T phases[kA + kB + 1];
  phases[0] = T(1);
  for (int i = 1; i <= kA + kB; ++i) {
    phases[i] = phases[i - 1] * phase;
  }
  for (int ip = 0; ip < HermiteCount(kA + kB); ++ip) {
    const auto p = kAngularPowers[ip];
    T u[cb][ca]{};
    const T phase_p = phases[p[0] + p[1] + p[2]];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 28
#endif
    for (int ib = 0; ib < cb; ++ib) {
      const auto b = kAngularPowers[HermiteCount(kB - 1) + ib];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 28
#endif
      for (int ia = 0; ia < ca; ++ia) {
        const auto a = kAngularPowers[HermiteCount(kA - 1) + ia];
        T value(1);
        for (int axis = 0; axis < 3; ++axis) {
          value *= e.Axis(axis, a[axis], b[axis])[p[axis]];
        }
        u[ib][ia] = phase_p * value;
      }
    }
    auto* h_ao = hermite_to_ao + ip * nab;
    if constexpr (kProject) {
      std::fill_n(h_ao, nab, T(0));
      NativeCartesianPairToPure<kA, kB>(&u[0][0], h_ao);
    } else {
      for (int ib = 0; ib < cb; ++ib) {
        for (int ia = 0; ia < ca; ++ia) {
          h_ao[ia + ib * ca] = u[ib][ia];
        }
      }
    }
  }
}

// Limit expansion: high-order pair producers otherwise spill and grow code.
template <int kA, int kB, bool kProject>
  requires(kProject && kA + kB <= 7)
#if defined(MDGINT_PROJECTION_AVX512VL)
[[gnu::flatten, gnu::target("fma,avx512vl")]]
#elif defined(__GNUC__) || defined(__clang__)
[[gnu::flatten]]
#endif
inline void NativeMakePairBasis(const double& a1, const double& c1,
                                const std::array<double, 3>& r1,
                                const double& a2, const double& c2,
                                const std::array<double, 3>& r2, int phase,
                                NativeHermite<double>* h,
                                double* hermite_to_ao) {
  NativeMakePairBasis<kA, kB, kProject, double>(a1, c1, r1, a2, c2, r2, phase,
                                                h, hermite_to_ao);
}

template <int kA, int kB, typename T>
inline void NativeMakePairBasis(const T& a1, const T& c1,
                                const std::array<T, 3>& r1, const T& a2,
                                const T& c2, const std::array<T, 3>& r2,
                                int phase, bool project, NativeHermite<T>* h,
                                T* hermite_to_ao) {
  if (project) {
    NativeMakePairBasis<kA, kB, true>(a1, c1, r1, a2, c2, r2, phase, h,
                                      hermite_to_ao);
  } else {
    NativeMakePairBasis<kA, kB, false>(a1, c1, r1, a2, c2, r2, phase, h,
                                       hermite_to_ao);
  }
}

constexpr int NativeCartCount(int l) {
  return (l + 1) * (l + 2) / 2;
}
template <bool kPure>
constexpr int NativeAOCount(int a, int b = -1) {
  const int first = kPure ? 2 * a + 1 : NativeCartCount(a);
  return b < 0 ? first : first * (kPure ? 2 * b + 1 : NativeCartCount(b));
}
template <typename T>
inline constexpr int kNativeLaneCount = [] {
  if constexpr (std::is_scalar_v<T>) {
    return 1;
  } else {
    return static_cast<int>(T::size);
  }
}();
template <std::size_t... kI, typename F>
[[gnu::always_inline]] inline void NativeForEach(std::index_sequence<kI...>,
                                                 F&& f) {
  (f(std::integral_constant<std::size_t, kI>{}), ...);
}
template <std::size_t kN, typename F>
[[gnu::always_inline]] inline void NativeForEach(F&& f) {
  NativeForEach(std::make_index_sequence<kN>{}, std::forward<F>(f));
}
template <int kA, int kB, bool kPure>
struct NativePurePairTransform {
  double data[NativeCartCount(kA + kB)][NativeAOCount<kPure>(kB)]
             [NativeAOCount<kPure>(kA)]{};
  constexpr NativePurePairTransform() {
    for (int j = 0; j < NativeCartCount(kB); ++j) {
      const auto b = kAngularPowers[HermiteCount(kB - 1) + j];
      for (int i = 0; i < NativeCartCount(kA); ++i) {
        const auto a = kAngularPowers[HermiteCount(kA - 1) + i];
        const int p = HermiteIndex({a[0] + b[0], a[1] + b[1], a[2] + b[2]}) -
                      HermiteCount(kA + kB - 1);
        if constexpr (kPure) {
          for (int v = 0; v < 2 * kB + 1; ++v) {
            for (int u = 0; u < 2 * kA + 1; ++u) {
              data[p][v][u] +=
                  kNativePureCoefficients<kA>[i * (2 * kA + 1) + u] *
                  kNativePureCoefficients<kB>[j * (2 * kB + 1) + v];
            }
          }
        } else {
          data[p][j][i] = 1;
        }
      }
    }
  }
};
template <int kBra, int kKet, bool kPure>
struct NativeMD4 {
  static constexpr struct {
    int bra = 8;
  } kOptimize{};
  static constexpr auto kPOrbitals = [] {
    std::array<Powers, HermiteCount(kBra)> values{};
    std::copy_n(kAngularPowers.begin(), values.size(), values.begin());
    return values;
  }();
  static constexpr auto kQOrbitals = [] {
    std::array<Powers, HermiteCount(kKet)> values{};
    std::copy_n(kAngularPowers.begin(), values.size(), values.begin());
    return values;
  }();
  template <int kNP, int kNQ>
  static constexpr auto GatherIndices() {
    static_assert(HermiteCount(kBra + kKet) - 1 <=
                  std::numeric_limits<std::uint16_t>::max());
    std::array<std::uint16_t, static_cast<std::size_t>(kNP) * kNQ> values{};
    for (int iq = 0; iq < kNQ; ++iq) {
      for (int ip = 0; ip < kNP; ++ip) {
        const auto p = kPOrbitals[ip], q = kQOrbitals[iq];
        values[iq * kNP + ip] =
            HermiteIndex({p[0] + q[0], p[1] + q[1], p[2] + q[2]});
      }
    }
    return values;
  }
  template <int kNP, int kNQ, int kIQ = 0>
  static void ComputePQ(auto&& R, auto&& pq) {
    if constexpr (kNP * kNQ <= 84 * 84) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 455
#endif
      for (int iq = 0; iq < kNQ; ++iq) {
        auto q = kQOrbitals[kIQ + iq];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 455
#endif
        for (int ip = 0; ip < kNP; ++ip) {
          auto p = kPOrbitals[ip];
          pq[iq][ip] =
              R[HermiteIndex(Powers{p[0] + q[0], p[1] + q[1], p[2] + q[2]})];
        }
      }
    } else {
      for (int iq = 0; iq < kNQ; ++iq) {
        auto q = kQOrbitals[kIQ + iq];
        for (int ip = 0; ip < kNP; ++ip) {
          auto p = kPOrbitals[ip];
          pq[iq][ip] =
              R[HermiteIndex(Powers{p[0] + q[0], p[1] + q[1], p[2] + q[2]})];
        }
      }
    }
  }

  template <typename T, int kC, int kD>
  [[gnu::always_inline]]
  static void ProjectKet(auto&& R, auto&& pcd) {
    constexpr int np = HermiteCount(kBra);
    constexpr int nq = NativeCartCount(kKet);
    constexpr int ncd = NativeAOCount<kPure>(kC, kD);
    static_assert(kPOrbitals.size() >= np);

    if constexpr (ncd <= 49 && kBra <= kOptimize.bra) {
      constexpr auto pure_transform = NativePurePairTransform<kC, kD, kPure>();
      constexpr int tile = 16 - 1;
      NativeForEach<(np + tile - 1) / tile>([&](auto ip_batch) {
        constexpr int ip_tile = ip_batch * tile;
        T pq[nq][tile] = {};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 455
#endif
        for (std::size_t iq = 0; iq < nq; ++iq) {
          auto q = kQOrbitals[iq + HermiteCount(kKet - 1)];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
          for (int ip = 0; ip < tile; ++ip) {
            if (ip + ip_tile >= np) {
              break;
            }
            auto p = kPOrbitals[ip + ip_tile];
            auto r =
                R[HermiteIndex(Powers{p[0] + q[0], p[1] + q[1], p[2] + q[2]})];
            pq[iq][ip] = r;
          }
        }
        NativeForEach(std::make_index_sequence<ncd>{}, [&](auto icd) {
          constexpr int ic = icd % NativeAOCount<kPure>(kC);
          constexpr int id = icd / NativeAOCount<kPure>(kC);
          T p_icd[tile] = {};
          NativeForEach(std::make_index_sequence<nq>{}, [&](auto iq) {
            constexpr auto c_lm = pure_transform.data[iq.value][id][ic];
            if constexpr (!c_lm) {
              return;
            }
            for (std::size_t ip = 0; ip < tile; ++ip) {
              p_icd[ip] += c_lm * pq[iq][ip];
            }
          });
          for (std::size_t ip = 0; ip < tile; ++ip) {
            if (ip + ip_tile >= np) {
              break;
            }
            pcd[icd][ip + ip_tile] += p_icd[ip];
          }
        });
      });
    } else {
      static auto pure_transform = NativePurePairTransform<kC, kD, kPure>();
      T pq[nq][np];
      ComputePQ<np, nq, HermiteCount(kKet - 1)>(R, pq);
      std::size_t M = np;
      if constexpr (!std::is_scalar_v<T>) {
        M *= kNativeLaneCount<T>;
      }
      if (!mdgint::BlasGemm(
              mdgint::BlasOperation::kTranspose, mdgint::BlasOperation::kNone,
              ncd, M, nq, 1.0,
              reinterpret_cast<const double*>(pure_transform.data), ncd,
              reinterpret_cast<const double*>(pq), M, 1.0,
              reinterpret_cast<double*>(pcd), M)) {
        throw std::invalid_argument("mdgint BLAS dimensions");
      }
    }
  }

  enum class Transform1Mode : std::uint8_t {
    kEmpty,
    kTiled,
    kPureRow,
    kFused,
    kGemm
  };
  template <int kC, int kD, typename T>
  static constexpr Transform1Mode SelectTransform1() {
    constexpr int nq = HermiteCount(kKet - 1);
    constexpr int ncd = NativeAOCount<kPure>(kC, kD);
    if constexpr (nq == 0) {
      return Transform1Mode::kEmpty;
    } else if constexpr (kBra <= kOptimize.bra && 16 - nq - 1 >= 5) {
      return Transform1Mode::kTiled;
    } else if constexpr (kPure && !std::is_scalar_v<T> && kBra == 0 &&
                         kKet >= 5 && kKet <= 6 && ncd <= 49) {
      return Transform1Mode::kPureRow;
    } else if constexpr (!std::is_scalar_v<T> && kBra <= kOptimize.bra &&
                         ncd <= 49 &&
                         (kKet == 4 ||
                          (kNativeLaneCount<T> == 8 &&
                           ((kBra == 2 && kKet == 5 && ncd == 35) ||
                            ((kBra == 2 || kBra == 4) && kKet == 6 &&
                             ncd == 49))))) {
      return Transform1Mode::kFused;
    } else {
      return Transform1Mode::kGemm;
    }
  }
  template <int kC, int kD, typename T>
  static const BlasGemmKernel* PrepareTransform1() {
#if !defined(MDGINT_NATIVE_BLAS)
    constexpr int m = NativeAOCount<kPure>(kC, kD);
    constexpr int n = kNativeLaneCount<T> * HermiteCount(kBra);
    constexpr int k = HermiteCount(kKet - 1);
    if constexpr (SelectTransform1<kC, kD, T>() == Transform1Mode::kGemm &&
                  std::size_t{m} * n * k <= BlasGemmKernel::kWorkLimit) {
      if (!BlasGemmKernel::Enabled()) {
        return nullptr;
      }
      // Each fixed shape has one process-lifetime owner. The backend bounds
      // the total number of live code handles; execution only borrows it.
      static const BlasGemmKernel kernel(BlasOperation::kTranspose,
                                         BlasOperation::kNone, m, n, k, 1., m,
                                         n, 1., n);
      return kernel.Ready() ? &kernel : nullptr;
    }
#endif
    return nullptr;
  }

  template <int kC, int kD, typename T>
  [[gnu::always_inline]]
  static void Transform1(const auto* __restrict__ r1,
                         const auto* __restrict__ hcd, auto&& pq, auto&& p_cd,
                         const BlasGemmKernel* gemm) {
    static_assert(kKet == kC + kD);
    static constexpr int kNp = HermiteCount(kBra);
    static constexpr int kNq = HermiteCount(kKet - 1);
    static constexpr int kNcd = NativeAOCount<kPure>(kC, kD);

    constexpr auto mode = SelectTransform1<kC, kD, T>();
    if constexpr (mode != Transform1Mode::kEmpty) {
      if constexpr (mode == Transform1Mode::kTiled) {
        constexpr int tile = std::min(kNp, 16 - kNq - 1);
        static constexpr auto kIndices = GatherIndices<kNp, kNq>();

        if constexpr (kPure && !std::is_scalar_v<T> && kKet >= 2) {
          static_assert(kKet <= 3);
          static constexpr auto kTransform =
              NativePurePairTransform<kC, kD, true>();
          NativeForEach<kNcd>([&](auto icd) {
            constexpr int kCD = decltype(icd)::value;
            static constexpr auto kActive = [] {
              constexpr int nc = NativeAOCount<true>(kC);
              std::array<bool, kNq> active{};
              // Below degree four, only one factor can mix Cartesian monomials.
              for (int p = 0; p < NativeCartCount(kKet); ++p) {
                if (kTransform.data[p][kCD / nc][kCD % nc] == 0) {
                  continue;
                }
                const auto a = kQOrbitals[kNq + p];
                for (int q = 0; q < kNq; ++q) {
                  const auto b = kQOrbitals[q];
                  if (b[0] <= a[0] && b[1] <= a[1] && b[2] <= a[2]) {
                    active[q] = true;
                  }
                }
              }
              return active;
            }();
            for (int base = 0; base < kNp; base += tile) {
              T values[tile]{};
              NativeForEach<kNq>([&](auto q) {
                if constexpr (kActive[q]) {
                  const T h(hcd[kCD + q * kNcd]);
                  for (int p = 0; p < tile && base + p < kNp; ++p) {
                    values[p] += h * r1[kIndices[q * kNp + base + p]];
                  }
                }
              });
              for (int p = 0; p < tile && base + p < kNp; ++p) {
                p_cd[kCD][base + p] += values[p];
              }
            }
          });
        } else {
          for (int icd = 0; icd < kNcd; ++icd) {
            T h[kNq];
            for (int iq = 0; iq < kNq; ++iq) {
              h[iq] = hcd[icd + iq * kNcd];
            }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 455
#endif
            for (int ip_batch = 0; ip_batch < (kNp + tile - 1) / tile;
                 ++ip_batch) {
              int ip_tile = ip_batch * tile;
              T U[tile] = {};

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
              for (int iq = 0; iq < kNq; ++iq) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
                for (int ip = 0; ip < tile; ++ip) {
                  if (ip + ip_tile >= kNp) {
                    break;
                  }
                  const auto pq = r1[kIndices[iq * kNp + ip + ip_tile]];
                  U[ip] += h[iq] * pq;
                }
              }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
              for (int ip = 0; ip < tile; ++ip) {
                if (ip + ip_tile >= kNp) {
                  break;
                }
                p_cd[icd][ip + ip_tile] += U[ip];
              }
            }

          }  // ip_tile
        }

      }  // (NCD < 25)

      else if constexpr (mode == Transform1Mode::kPureRow) {
        // Fixed one-row SIMD GEMM consumes R directly, without packing or JIT.
        constexpr int tile = 16;
        const auto block = [&]<int kCount>(int cd) {
          T values[kCount]{};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
          for (int q = 0; q < kNq; ++q) {
            const T left = r1[q];
            NativeForEach<kCount>(
                [&](auto i) { values[i] += left * T(hcd[cd + i + q * kNcd]); });
          }
          NativeForEach<kCount>([&](auto i) { p_cd[cd + i][0] += values[i]; });
        };
        for (int cd = 0; cd < kNcd / tile * tile; cd += tile) {
          block.template operator()<tile>(cd);
        }
        if constexpr (kNcd % tile) {
          block.template operator()<kNcd % tile>(kNcd / tile * tile);
        }
      }

      else if constexpr (mode == Transform1Mode::kFused) {
        // Fuse the small GEMM with the R gather instead of materializing [p|q].
        static constexpr auto kIndices = GatherIndices<kNp, kNq>();
        constexpr bool wide_tile = kNativeLaneCount<T> == 8 && kNcd >= 21;
        constexpr int tile_p = kKet >= 5 ? 6 : (wide_tile ? 3 : 4);
        constexpr int tile_cd = kKet >= 5 ? 4 : (wide_tile ? 8 : 3);
        for (int cd = 0; cd < kNcd; cd += tile_cd) {
          for (int p = 0; p < kNp; p += tile_p) {
            T values[tile_cd][tile_p]{};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int q = 0; q < kNq; ++q) {
              if constexpr (wide_tile) {
                T left[tile_p]{};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
                for (int i = 0; i < tile_p; ++i) {
                  if (p + i >= kNp) {
                    break;
                  }
                  left[i] = r1[kIndices[q * kNp + p + i]];
                }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
                for (int c = 0; c < tile_cd; ++c) {
                  if (cd + c >= kNcd) {
                    break;
                  }
                  const T right(hcd[cd + c + q * kNcd]);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
                  for (int i = 0; i < tile_p; ++i) {
                    if (p + i >= kNp) {
                      break;
                    }
                    values[c][i] += left[i] * right;
                  }
                }
              } else {
                T right[tile_cd]{};
                for (int c = 0; c < tile_cd; ++c) {
                  if (cd + c >= kNcd) {
                    break;
                  }
                  right[c] = T(hcd[cd + c + q * kNcd]);
                }
                for (int i = 0; i < tile_p; ++i) {
                  if (p + i >= kNp) {
                    break;
                  }
                  const T left = r1[kIndices[q * kNp + p + i]];
                  for (int c = 0; c < tile_cd; ++c) {
                    if (cd + c >= kNcd) {
                      break;
                    }
                    values[c][i] += left * right[c];
                  }
                }
              }
            }
            for (int c = 0; c < tile_cd; ++c) {
              if (cd + c >= kNcd) {
                break;
              }
              for (int i = 0; i < tile_p; ++i) {
                if (p + i >= kNp) {
                  break;
                }
                p_cd[cd + c][p + i] += values[c][i];
              }
            }
          }
        }
      } else {
        ComputePQ<kNp, kNq>(r1, pq);

        {
          std::size_t M = kNp;
          if (!std::is_scalar_v<T>) {
            M *= kNativeLaneCount<T>;
          }
          if (!(gemm && gemm->ComputeInto(hcd, reinterpret_cast<double*>(pq),
                                          reinterpret_cast<double*>(p_cd))) &&
              !mdgint::BlasGemm(mdgint::BlasOperation::kTranspose,
                                mdgint::BlasOperation::kNone, kNcd, M, kNq, 1.0,
                                hcd, kNcd, reinterpret_cast<double*>(pq), M,
                                1.0, reinterpret_cast<double*>(p_cd), M)) {
            throw std::invalid_argument("mdgint BLAS dimensions");
          }
        }
      }
    }
  }

  template <int kA, int kB, typename T>
  static void Transform2(int ncd, auto&& bra, auto&& E, const auto& p_cd,
                         T* __restrict__ abcd) {
    constexpr bool use_project_ket = (kBra <= kOptimize.bra);
    static constexpr int kNab = NativeAOCount<kPure>(kA, kB);
    static constexpr int kNp = HermiteCount(kA + kB - use_project_ket);

    if constexpr (std::is_scalar_v<T> &&
                  (kNab >= 25 || (kBra > kOptimize.bra))) {
      if (!mdgint::BlasGemm(
              mdgint::BlasOperation::kNone, mdgint::BlasOperation::kNone, ncd,
              kNab, kNp, 1.0, reinterpret_cast<const double*>(p_cd),
              std::size(p_cd[0]), reinterpret_cast<const double*>(E), kNab, 1.0,
              reinterpret_cast<double*>(abcd), kNab)) {
        throw std::invalid_argument("mdgint BLAS dimensions");
      }
      goto ProjectKet;
    }

    static constexpr struct {
      int ab = (kNab < 16 ? kNab : (16 - 3 - 1) / 3);
      int cd = std::max(1, (16 - 1) / (ab + 1));
      int p = kNp / std::max(1, ((kNp + 60 - 1) / 60));
    } kTile;

    static_assert(kTile.cd == 1 || kTile.ab * kTile.cd + 1 + kTile.cd <= 16);
    static_assert(kTile.p || !kNp);

    for (int ip_tile = 0; ip_tile < kNp; ip_tile += kTile.p) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 169
#endif
      for (int iab_tile = 0; iab_tile < kNab; iab_tile += kTile.ab) {
        for (int icd_tile = 0; icd_tile < ncd; icd_tile += kTile.cd) {
          T V[kTile.cd][kTile.ab] = {};

          for (int ip = 0; ip < kTile.p; ++ip) {
            if (ip + ip_tile >= kNp) {
              break;
            }
            T p[kTile.cd] = {};
            for (int icd = 0; icd < kTile.cd; ++icd) {
              if (icd + icd_tile >= ncd) {
                break;
              }
              p[icd] = p_cd[icd + icd_tile][ip + ip_tile];
            }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
            for (int iab = 0; iab < kTile.ab; ++iab) {
              if (iab + iab_tile >= kNab) {
                break;
              }
              auto e = E[(iab + iab_tile) + (ip + ip_tile) * kNab];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
              for (int icd = 0; icd < kTile.cd; ++icd) {
                V[icd][iab] += e * p[icd];
              }
            }
          }

          for (int icd = 0; icd < kTile.cd; ++icd) {
            if (icd + icd_tile >= ncd) {
              break;
            }
            for (int iab = 0; iab < kTile.ab; ++iab) {
              if (iab_tile + iab >= kNab) {
                break;
              }
              abcd[(iab + iab_tile) + (icd + icd_tile) * kNab] += V[icd][iab];
            }  // iab
          }  // icd

        }  // icd_tile
      }  // iab_tile
    }

  [[maybe_unused]] ProjectKet:

    // Full unrolling lets Clang remove the constant zero coefficients.
    if constexpr (use_project_ket) {
      constexpr auto pure_transform = NativePurePairTransform<kA, kB, kPure>();
      for (int icd = 0; icd < ncd; ++icd) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 169
#endif
        for (int iab = 0; iab < kNab; ++iab) {
          T v = {};
          constexpr int n = NativeCartCount(kA + kB);
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 91
#endif
          for (std::size_t ip = 0; ip < n; ++ip) {
            auto p = p_cd[icd][ip + HermiteCount(kA + kB - 1)];
            int ia = (iab) % NativeAOCount<kPure>(kA);
            int ib = (iab) / NativeAOCount<kPure>(kA);
            auto c_lm = pure_transform.data[ip][ib][ia];
            if (!c_lm) {
              continue;
            }
            v += c_lm * p;
          }
          abcd[iab + icd * kNab] += bra.inverse * v;
        }
      }
    }
  }
};

template <int kL>
struct NativeRRecurrence {
  struct alignas(4) Index {
    std::uint32_t n : 6, idx0 : 12, axis : 2, idx1 : 12;
  };
  static_assert(sizeof(Index) == 4 && HermiteCount(kL) < 4096);
  static constexpr auto kTable = [] {
    std::array<Index, HermiteCount(kL)> result{};
    for (int degree = 1; degree <= kL; ++degree) {
      for (int x = degree; x >= 0; --x) {
        for (int y = degree - x; y >= 0; --y) {
          const Powers p{x, y, degree - x - y};
          for (int axis = 0; axis < 3; ++axis) {
            if (!p[axis]) {
              continue;
            }
            const int n = p[axis] - 1;
            auto a0 = n ? p : Powers{0, 0, 0};
            auto a1 = p;
            if (n) {
              a0[axis] -= 2;
            }
            --a1[axis];
            result[HermiteIndex(p)] = {
                static_cast<std::uint32_t>(n),
                static_cast<std::uint32_t>(HermiteIndex(a0)),
                static_cast<std::uint32_t>(axis),
                static_cast<std::uint32_t>(HermiteIndex(a1))};
            break;
          }
        }
      }
    }
    return result;
  }();
};

template <int kL, typename T>
inline void NativeSolidPairTransform(const std::array<T, 3>& shift,
                                     const T& inverse, T* matrix) {
  constexpr int np = HermiteCount(kL), ns = 2 * kL + 1,
                nc = NativeCartCount(kL);
  std::array<T, np> monomials;
  monomials[0] = T(1);
  NativeForEach<np - 1>([&](auto i) {
    constexpr auto step = NativeRRecurrence<kL>::kTable[i + 1];
    monomials[i + 1] = monomials[step.idx1] * shift[step.axis];
  });
  std::array<T, kL + 1> inverse_powers;
  inverse_powers[0] = T(1);
  for (int n = 1; n <= kL; ++n) {
    inverse_powers[n] = inverse_powers[n - 1] * inverse;
  }
  constexpr auto binomial = [](int n, int k) {
    int value = 1;
    for (int i = 1; i <= k; ++i) {
      value = value * (n - k + i) / i;
    }
    return value;
  };
  NativeForEach<np>([&](auto ip) {
    constexpr auto p = kAngularPowers[ip];
    NativeForEach<ns>([&](auto m) {
      T value(0);
      NativeForEach<nc>([&](auto ic) {
        constexpr auto c = kAngularPowers[HermiteCount(kL - 1) + ic];
        if constexpr (c[0] >= p[0] && c[1] >= p[1] && c[2] >= p[2]) {
          constexpr double weight = kNativePureCoefficients<kL>[ic * ns + m] *
                                    binomial(c[0], p[0]) *
                                    binomial(c[1], p[1]) * binomial(c[2], p[2]);
          if constexpr (weight != 0) {
            constexpr Powers remaining{c[0] - p[0], c[1] - p[1], c[2] - p[2]};
            value += weight * monomials[HermiteIndex(remaining)];
          }
        }
      });
      matrix[ip * ns + m] = inverse_powers[p[0] + p[1] + p[2]] * value;
    });
  });
}

template <int kL, typename T>
[[gnu::always_inline]] inline void NativeComputeRInline(
    const T& p, const T& q, const std::array<T, 3>& pq_center,
    const T& coefficient, T* __restrict__ result,
    const BoysPolynomial* boys_table) {
  using std::sqrt;
  const T pq = p * q;
  const T alpha = pq / (p + q);
  T norm(0);
  for (int axis = 0; axis < 3; ++axis) {
    norm += pq_center[axis] * pq_center[axis];
  }
  const T x = alpha * norm;
  std::array<T, kL + 1> s{};
  if constexpr (std::is_scalar_v<T>) {
    if constexpr (kL >= 20) {
      if (x < 117.) {
        ChebyshevBoys<25>(x, std::span<double>(s.data() + kL, 1),
                          boys_table + kL);
        const double exponential = std::exp(-x);
        for (int n = kL - 1; n >= 0; --n) {
          s[n] = (2 * x * s[n + 1] + exponential) / (2 * n + 1);
        }
      } else {
        ChebyshevBoys<25>(x, std::span<double>(s), boys_table);
      }
    } else {
      ChebyshevBoys<25>(x, std::span<double>(s), boys_table);
    }
  }
#if MDGINT_SIMD_WIDTH > 1
  else {
    constexpr int width = T::size;
    QuartetPacket<width> argument;
    argument.value = x;
    // Reuse the positive recurrence where one interpolation is cheaper.
    if constexpr (kL >= 20 || (kL >= 3 && kL <= 8) || (kL == 2 && width == 8)) {
      const auto interpolate = (x < T(117.));
      if (xsimd::any(!interpolate)) {
        const T inverse =
            xsimd::select(interpolate, T(0), T(1)) / xsimd::max(x, T(1));
        T value = .88622692545275801365 * sqrt(inverse);
        s[0] = value;
        for (int n = 1; n <= kL; ++n) {
          value = value * (n - .5) * inverse;
          s[n] = value;
        }
      }
      if (xsimd::any(interpolate)) {
        argument.value = xsimd::select(interpolate, argument.value, T(0));
        std::array<QuartetPacket<width>, 1> highest;
        QuartetBoys<width, 0, 25>(argument, 0., highest, boys_table + kL);
        T value = highest[0].value;
        s[kL] = xsimd::select(interpolate, value, s[kL]);
        const T exponential = xsimd::exp(-argument.value);
        for (int n = kL - 1; n >= 0; --n) {
          value = (2 * argument.value * value + exponential) / (2 * n + 1);
          s[n] = xsimd::select(interpolate, value, s[n]);
        }
      }
    } else {
      std::array<QuartetPacket<width>, kL + 1> values;
      QuartetBoys<width, kL, 25>(argument, 0., values, boys_table);
      for (int i = 0; i <= kL; ++i) {
        s[i] = values[i].value;
      }
    }
  }
#endif
  // Preserve FP64 multiplication and recurrence residuals in cancellation-prone
  // high orders.
  std::array<T, (kL >= 20 ? kL + 1 : 0)> seed_error;
  T scale_error(0);
  T scale = coefficient / sqrt(pq * pq * (p + q)) *
            34.986836655249725692525643359743107557510223563488;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 25
#endif
  for (int i = 0; i <= kL; ++i) {
    if constexpr (kL >= 20) {
      using std::fma;
      const T product = s[i] * scale;
      const T error = fma(s[i], scale, -product) + s[i] * scale_error;
      s[i] = product + error;
      seed_error[i] = error - (s[i] - product);
      const T next = scale * (-2 * alpha);
      scale_error = fma(scale, -2 * alpha, -next) + scale_error * (-2 * alpha);
      scale = next;
    } else {
      s[i] *= scale;
      scale *= -2 * alpha;
    }
  }
  if constexpr (kL <= 12) {
    const auto emit = [&](auto r) {
      result[HermiteIndex(decltype(r)::kPowers)] = r.value;
    };
    VisitRStates<kL>(emit, pq_center, s, std::make_index_sequence<kL + 1>{});
  } else if constexpr (kL >= 20) {
    using std::fma;
    std::array<T, HermiteCount(kL)> values, residual, errors;
    // Initial parity puts the final level in result without another copy.
    T* current = kL % 2 ? values.data() : result;
    T* next = kL % 2 ? result : values.data();
    T* current_low = residual.data();
    T* next_low = errors.data();
    current[0] = s[kL];
    current_low[0] = seed_error[kL];
    for (int l = 1; l <= kL; ++l) {
      const int count = HermiteCount(l) - 1;
      const auto* __restrict__ r = current;
      const auto* __restrict__ low = current_low;
      auto* __restrict__ out = next;
      auto* __restrict__ out_low = next_low;
      next[0] = s[kL - l];
      next_low[0] = seed_error[kL - l];
      for (int k = 0; k < count; ++k) {
        const auto [n, i0, axis, i1] = NativeRRecurrence<kL>::kTable[1 + k];
        const T a = pq_center[axis] * r[i1], b = T(n) * r[i0];
        const T sum = a + b, split = sum - a;
        const T error =
            ((a - (sum - split)) + (b - split)) +
            (fma(pq_center[axis], r[i1], -a) + fma(T(n), r[i0], -b)) +
            (pq_center[axis] * low[i1] + T(n) * low[i0]);
        out[k + 1] = sum + error;
        out_low[k + 1] = error - (out[k + 1] - sum);
      }
      std::swap(current, next);
      std::swap(current_low, next_low);
    }
  } else {
    for (int i = 0; i <= kL; ++i) {
      result[i] = s[i];
    }
    for (int l = 1; l <= kL; ++l) {
      const int count = HermiteCount(l) - 1;
      std::array<T, HermiteCount(kL)> values;
      auto* __restrict__ r = result + kL - l + 1;
      for (int k = 0; k < count; ++k) {
        const auto [n, i0, axis, i1] = NativeRRecurrence<kL>::kTable[1 + k];
        values[k] = pq_center[axis] * r[i1] + T(n) * r[i0];
      }
      std::copy_n(values.begin(), count, r);
    }
  }
}

template <int kL, typename T>
inline void NativeComputeR(const T& p, const T& q,
                           const std::array<T, 3>& pq_center,
                           const T& coefficient, T* __restrict__ result,
                           const BoysPolynomial* boys_table) {
  NativeComputeRInline<kL>(p, q, pq_center, coefficient, result, boys_table);
}

// Native basis preparation and kernel dispatch share the computation by bra
// order, avoiding a complete copy of the contraction loop for every quartet.
inline std::pmr::memory_resource* NativePairMemoryResource() {
  // Pool small temporary matrices; recompute every basis value from current
  // inputs.
  static thread_local std::pmr::unsynchronized_pool_resource pool(
      std::pmr::pool_options{1, std::size_t{2} * 1024 * 1024},
      std::pmr::new_delete_resource());
  return &pool;
}

// Pair matrices are fully overwritten before use; avoid a redundant zero pass.
template <typename T>
struct NativeOverwriteAllocator : std::pmr::polymorphic_allocator<T> {
  static_assert(std::is_nothrow_default_constructible_v<T> &&
                std::is_trivially_destructible_v<T>);
  using std::pmr::polymorphic_allocator<T>::polymorphic_allocator;
  template <typename U>
  explicit NativeOverwriteAllocator(const NativeOverwriteAllocator<U>& other)
      : std::pmr::polymorphic_allocator<T>(other.resource()) {}
  // Required allocator_traits customization name.
  // NOLINTNEXTLINE(readability-identifier-naming)
  void construct(T* p) {
    std::uninitialized_default_construct_n(p, 1);
  }
  // Required allocator_traits customization name.
  // NOLINTNEXTLINE(readability-identifier-naming)
  void destroy(T* p) {
    std::destroy_at(p);
  }
  // Required allocator_traits customization name.
  // NOLINTNEXTLINE(readability-identifier-naming)
  NativeOverwriteAllocator select_on_container_copy_construction() const {
    return NativeOverwriteAllocator{this->resource()};
  }
};

template <typename T>
struct NativePairBatch {
  std::size_t count;
  int order;
  std::vector<std::size_t> offsets;
  std::vector<NativeHermite<T>> hermites;
  std::vector<T, NativeOverwriteAllocator<T>> matrix;
  ShellRange origins;
};

template <typename T>
inline T NativeLoadLanes(const double* values) {
  if constexpr (std::is_scalar_v<T>) {
    return values[0];
  } else {
    return T::load_unaligned(values);
  }
}

inline std::size_t NativePairTriangle(std::size_t n) {
  const auto a = n % 2 == 0 ? n / 2 : n;
  const auto b = n % 2 == 0 ? n + 1 : n / 2 + 1;
  if (a > std::numeric_limits<std::size_t>::max() / b) {
    throw std::length_error("Primitive triangle exceeds size limits");
  }
  return a * b;
}

inline bool NativeFoldPair(const Shell& a, const Shell& b,
                           double normalization) {
  return &a == &b && a.exponents.size() > 1 &&
         std::all_of(a.coefficients.begin(), a.coefficients.end(),
                     [normalization](double c) {
                       return std::abs(c) <= 0x1p+510 / normalization;
                     });
}

template <int kA, int kB, typename T, bool kPure>
inline NativePairBatch<T> NativePreparePairs(ShellRange as, ShellRange bs,
                                             int phase, bool fold_pairs) {
  constexpr int width = kNativeLaneCount<T>;
  constexpr int np = HermiteCount(kA + kB), nab = NativeAOCount<kPure>(kA, kB);
  const auto normalization = [](int l) {
    if constexpr (kPure) {
      return std::sqrt((2 * l + 1) / (4 * std::numbers::pi));
    } else {
      return 1.;
    }
  };
  const double norm_a = normalization(kA), norm_b = normalization(kB);
  NativePairBatch<T> basis{
      as.size(),
      kA + kB,
      {},
      {},
      std::vector<T, NativeOverwriteAllocator<T>>{
          NativeOverwriteAllocator<T>{NativePairMemoryResource()}},
      as};
  const auto groups = (as.size() + width - 1) / width;
  basis.offsets.resize(groups + 1);
  for (std::size_t group = 0; group < groups; ++group) {
    std::size_t primitives = 0;
    for (std::size_t i = group * width;
         i < std::min(as.size(), (group + 1) * width); ++i) {
      const auto count = [&] {
        if constexpr (std::is_same_v<T, double> && kA == kB) {
          if (fold_pairs && NativeFoldPair(as[i], bs[i], norm_a)) {
            return NativePairTriangle(as[i].exponents.size());
          }
        }
        return as[i].exponents.size() * bs[i].exponents.size();
      }();
      primitives = std::max(primitives, count);
    }
    basis.offsets[group + 1] = basis.offsets[group] + primitives;
  }
  basis.hermites.resize(basis.offsets.back());
  basis.matrix.resize(basis.hermites.size() * np * nab);
  for (std::size_t group = 0; group < groups; ++group) {
    const auto ij = group * width;
    const int active =
        static_cast<int>(std::min<std::size_t>(width, as.size() - ij));
    const auto primitives = basis.offsets[group + 1] - basis.offsets[group];
    if constexpr (std::is_same_v<T, double> && kA == kB) {
      const auto& a = as[ij];
      if (fold_pairs && NativeFoldPair(a, bs[ij], norm_a)) {
        auto index = basis.offsets[group];
        // A common center makes the polynomial product independent of the
        // primitive order. Equal columns give two identical off-diagonal terms.
        for (std::size_t j = 0; j < a.exponents.size(); ++j) {
          for (std::size_t i = 0; i <= j; ++i, ++index) {
            NativeMakePairBasis<kA, kB, kPure>(
                a.exponents[i], norm_a * a.coefficients[i], a.center,
                a.exponents[j], norm_b * a.coefficients[j], a.center, phase,
                &basis.hermites[index], basis.matrix.data() + index * np * nab);
            if (i != j) {
              basis.hermites[index].coefficient *= 2;
            }
          }
        }
        continue;
      }
    }
    // Padding repeats finite geometry with zero coefficients.
    std::array<std::array<double, width>, 3> r1_lanes, r2_lanes;
    for (int axis = 0; axis < 3; ++axis) {
      r1_lanes[axis].fill(as[ij + active - 1].center[axis]);
      r2_lanes[axis].fill(bs[ij + active - 1].center[axis]);
    }
    for (int lane = 0; lane < width; ++lane) {
      if (lane >= active) {
        break;
      }
      const auto index = ij + lane;
      for (int axis = 0; axis < 3; ++axis) {
        r1_lanes[axis][lane] = as[index].center[axis];
        r2_lanes[axis][lane] = bs[index].center[axis];
      }
    }
    std::array<T, 3> r1, r2;
    for (int axis = 0; axis < 3; ++axis) {
      r1[axis] = NativeLoadLanes<T>(r1_lanes[axis].data());
      r2[axis] = NativeLoadLanes<T>(r2_lanes[axis].data());
    }
    for (std::size_t k = 0; k < primitives; ++k) {
      std::array<double, width> a1, a2, c1{}, c2{};
      a1.fill(1.);
      a2.fill(1.);
      for (int lane = 0; lane < width; ++lane) {
        if (lane >= active) {
          break;
        }
        const auto index = ij + lane;
        const auto& a = as[index];
        const auto& b = bs[index];
        const bool valid =
            lane < active && k < a.exponents.size() * b.exponents.size();
        const auto ia = valid ? k % a.exponents.size() : 0;
        const auto ib = valid ? k / a.exponents.size() : 0;
        a1[lane] = a.exponents[ia];
        a2[lane] = b.exponents[ib];
        c1[lane] = valid ? norm_a * a.coefficients[ia] : 0.;
        c2[lane] = norm_b * b.coefficients[ib];
      }
      const auto index = basis.offsets[group] + k;
      NativeMakePairBasis<kA, kB, kPure>(
          NativeLoadLanes<T>(a1.data()), NativeLoadLanes<T>(c1.data()), r1,
          NativeLoadLanes<T>(a2.data()), NativeLoadLanes<T>(c2.data()), r2,
          phase, &basis.hermites[index],
          basis.matrix.data() + index * np * nab);
    }
  }
  return basis;
}

template <int kA, int kB, typename T, bool kPure>
inline NativePairBatch<T> NativePreparePairs(ShellRange as, ShellRange bs,
                                             int phase) {
  return NativePreparePairs<kA, kB, T, kPure>(as, bs, phase, false);
}

template <int kBra, int kKet, int kNcd, typename T>
struct NativeMD4Scratch {
  using Row = std::array<T, HermiteCount(kBra)>;
  std::array<Row, HermiteCount(kKet - 1)> pq;
  std::array<Row, kNcd * std::max(64 / kNcd, 1) + 2> pcd;
};

template <int kBra, typename T>
struct NativeQuartetFunctions {
  using Row = std::array<T, HermiteCount(kBra)>;
  void (*transform2)(int, const NativeHermite<T>&, const T*, const Row*, T*);
};

template <int kA, int kB, typename T, bool kPure>
inline void NativeTransform2(int ncd, const NativeHermite<T>& bra, const T* e,
                             const std::array<T, HermiteCount(kA + kB)>* pcd,
                             T* result) {
  NativeMD4<kA + kB, 0, kPure>::template Transform2<kA, kB, T>(ncd, bra, e, pcd,
                                                               result);
}

// Shared native AO/lane layout to public quartet layout; fixed dimensions fold
// at the call site.
template <bool kPure, typename T>
[[gnu::always_inline]] inline void NativeStoreQuartets(
    const std::array<int, 4>& n, int active, std::size_t count,
    std::size_t begin, std::size_t bra_count, std::size_t ij, const T* result,
    double* output) {
  const int nab = n[0] * n[1], ncd = n[2] * n[3];
  if (active == 1) {
    const auto public_index = [](int i, int size) {
      return kPure && size == 3 ? (i + 1) % 3 : i;
    };
    // Read native contiguous order before scattering public AO order.
    for (std::size_t kl = 0; kl < count; ++kl) {
      for (int d = 0; d < n[3]; ++d) {
        for (int c = 0; c < n[2]; ++c) {
          for (int b = 0; b < n[1]; ++b) {
            for (int a = 0; a < n[0]; ++a) {
              const auto& value =
                  result[a + n[0] * (b + n[1] * (c + n[2] * (d + kl * n[3])))];
              const double scalar = [&] {
                if constexpr (std::is_scalar_v<T>) {
                  return value;
                } else {
                  return value.get(0);
                }
              }();
              const int position =
                  ((public_index(a, n[0]) * n[1] + public_index(b, n[1])) *
                       n[2] +
                   public_index(c, n[2])) *
                      n[3] +
                  public_index(d, n[3]);
              output[((begin + kl) * bra_count + ij) * nab * ncd + position] =
                  scalar;
            }
          }
        }
      }
    }
  } else {
    for (std::size_t kl = 0; kl < count; ++kl) {
      for (int a = 0; a < n[0]; ++a) {
        for (int b = 0; b < n[1]; ++b) {
          for (int c = 0; c < n[2]; ++c) {
            for (int d = 0; d < n[3]; ++d) {
              for (int lane = 0; lane < active; ++lane) {
                const auto& value =
                    result[NativeOrbitalIndex<kPure>(a, n[0]) +
                           NativeOrbitalIndex<kPure>(b, n[1]) * n[0] +
                           (NativeOrbitalIndex<kPure>(c, n[2]) +
                            NativeOrbitalIndex<kPure>(d, n[3]) * n[2] +
                            kl * ncd) *
                               nab];
                const auto scalar = [&] {
                  if constexpr (std::is_scalar_v<T>) {
                    return value;
                  } else {
                    return value.get(lane);
                  }
                }();
                output[((begin + kl) * bra_count + ij + lane) * nab * ncd +
                       ((static_cast<std::size_t>(a) * n[1] + b) * n[2] + c) *
                           n[3] +
                       d] = scalar;
              }
            }
          }
        }
      }
    }
  }
}

template <int kBra, int kC, int kD, typename T, bool kPure>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline std::vector<double> NativePreparedQuartets(
    const NativePairBatch<T>& bra, const NativePairBatch<double>& ket,
    const std::array<int, 4>& n,
    const NativeQuartetFunctions<kBra, T>& functions) {
  constexpr int width = kNativeLaneCount<T>, np = HermiteCount(kBra);
  using Row = std::array<T, np>;
  const auto* boys_table = BoysInterpolationTable<25>().data();
  const int nab = n[0] * n[1];
  constexpr int ncd = NativeAOCount<kPure>(kC, kD);
  constexpr int ket_order = kC + kD;
  using Kernel = NativeMD4<kBra, ket_order, kPure>;
  assert(ket.order == ket_order && ncd == n[2] * n[3]);
  constexpr int nq = HermiteCount(ket_order),
                nr = HermiteCount(kBra + ket_order);
  constexpr int ket_batch = std::max(64 / ncd, 1);
  std::vector<double> output(bra.count * ket.count * nab * ncd);
  auto result = std::make_unique_for_overwrite<T[]>(nab * ncd * ket_batch);
  auto scratch = std::make_unique_for_overwrite<
      NativeMD4Scratch<kBra, ket_order, ncd, T>>();
  auto& pq = scratch->pq;
  auto& pcd = scratch->pcd;
  const auto* gemm = Kernel::template PrepareTransform1<kC, kD, T>();
  for (std::size_t group = 0; group + 1 < bra.offsets.size(); ++group) {
    const auto ij = group * width;
    const int active =
        static_cast<int>(std::min<std::size_t>(width, bra.count - ij));
    std::array<T, 3> origin;
    for (int axis = 0; axis < 3; ++axis) {
      if constexpr (std::is_scalar_v<T>) {
        origin[axis] = bra.origins[ij].center[axis];
      } else {
        origin[axis] = mdgint::SimdGenerate<T>([&](auto lane) {
          return bra.origins[ij + std::min<int>(lane, active - 1)].center[axis];
        });
      }
    }
    for (std::size_t begin = 0; begin < ket.count; begin += ket_batch) {
      const auto count = std::min<std::size_t>(ket_batch, ket.count - begin);
      std::array<std::array<T, 3>, ket_batch> origin_delta;
      for (std::size_t kl = 0; kl < count; ++kl) {
        for (int axis = 0; axis < 3; ++axis) {
          origin_delta[kl][axis] =
              origin[axis] - T(ket.origins[begin + kl].center[axis]);
        }
      }
      std::fill_n(result.get(), count * ncd * nab, T(0));
      for (auto kab = bra.offsets[group]; kab < bra.offsets[group + 1]; ++kab) {
        const auto& p = bra.hermites[kab];
        for (std::size_t kl = 0; kl < count; ++kl) {
          std::array<T, nr> rk{};
          std::fill_n(pcd.data() + kl * ncd, ncd, Row{});
          for (auto kcd = ket.offsets[begin + kl];
               kcd < ket.offsets[begin + kl + 1]; ++kcd) {
            const auto& q = ket.hermites[kcd];
            std::array<T, nr> r;
            const std::array<T, 3> delta{
                origin_delta[kl][0] + p.shift[0] - q.shift[0],
                origin_delta[kl][1] + p.shift[1] - q.shift[1],
                origin_delta[kl][2] + p.shift[2] - q.shift[2]};
            if constexpr (ket_order <= 3) {
              NativeComputeRInline<kBra + ket_order>(
                  p.exponent, T(q.exponent), delta,
                  T(p.coefficient * q.coefficient), r.data(), boys_table);
            } else {
              NativeComputeR<kBra + ket_order>(p.exponent, T(q.exponent), delta,
                                               T(p.coefficient * q.coefficient),
                                               r.data(), boys_table);
            }
            for (int iq = HermiteCount(ket_order - 1); iq < nr; ++iq) {
              rk[iq] += q.inverse * r[iq];
            }
            Kernel::template Transform1<kC, kD, T>(
                r.data(), ket.matrix.data() + kcd * nq * ncd, pq.data(),
                pcd.data() + kl * ncd, gemm);
          }
          Kernel::template ProjectKet<T, kC, kD>(rk.data(),
                                                 pcd.data() + kl * ncd);
        }
        functions.transform2(count * ncd, p, bra.matrix.data() + kab * np * nab,
                             pcd.data(), result.get());
      }
      NativeStoreQuartets<kPure>(n, active, count, begin, bra.count, ij,
                                 result.get(), output.data());
    }
  }
  return output;
}

template <bool kFoldBra, bool kPure>
inline bool NativeCanFoldCoulomb(const ShellBatchView& shells) {
  for (std::size_t side = kFoldBra ? 0 : 2; side < 4; side += 2) {
    const int angular = shells[side][0].angular;
    if (angular != shells[side + 1][0].angular) {
      continue;
    }
    const double normalization =
        kPure ? std::sqrt((2 * angular + 1) / (4 * std::numbers::pi)) : 1.;
    for (std::size_t i = 0; i < shells[side].size(); ++i) {
      if (NativeFoldPair(shells[side][i], shells[side + 1][i], normalization)) {
        return true;
      }
    }
  }
  return false;
}

template <class Compute>
inline std::vector<double> NativeFoldCoulomb(bool fold,
                                             const Compute& compute) {
  auto values = compute(fold);
  if (fold && std::any_of(values.begin(), values.end(),
                          [](double x) { return !std::isfinite(x); })) {
    // Free the failed payload before retrying the original arithmetic path.
    std::vector<double>{}.swap(values);
    values = compute(false);
  }
  return values;
}

template <int kA, int kB, int kC, int kD, typename T, bool kPure>
inline std::vector<double> NativeFactoredQuartets(
    const ShellBatchView& shells) {
  const bool fold =
      NativeCanFoldCoulomb<std::is_same_v<T, double>, kPure>(shells);
  return NativeFoldCoulomb(fold, [&](bool fold_pairs) {
    const auto bra = NativePreparePairs<kA, kB, T, kPure>(shells[0], shells[1],
                                                          1, fold_pairs);
    const auto ket = NativePreparePairs<kC, kD, double, kPure>(
        shells[2], shells[3], -1, fold_pairs);
    const NativeQuartetFunctions<kA + kB, T> functions{
        &NativeTransform2<kA, kB, T, kPure>};
    return NativePreparedQuartets<kA + kB, kC, kD, T, kPure>(
        bra, ket,
        {NativeAOCount<kPure>(kA), NativeAOCount<kPure>(kB),
         NativeAOCount<kPure>(kC), NativeAOCount<kPure>(kD)},
        functions);
  });
}

template <int kA, int kB, int kC, int kD, typename T, bool kPure>
inline std::vector<double> NativeQuartetsKernel(const ShellBatchView& shells,
                                                bool fold_pairs) {
  constexpr int width = kNativeLaneCount<T>;
  constexpr int np = HermiteCount(kA + kB), nq = HermiteCount(kC + kD);
  constexpr int nr = HermiteCount(kA + kB + kC + kD);
  constexpr int na = NativeAOCount<kPure>(kA), nb = NativeAOCount<kPure>(kB);
  constexpr int nc = NativeAOCount<kPure>(kC), nd = NativeAOCount<kPure>(kD);
  constexpr int nab = na * nb, ncd = nc * nd;
  constexpr int ket_batch = std::max(64 / ncd, 1);
  using Kernel = NativeMD4<kA + kB, kC + kD, kPure>;
  const auto* gemm = Kernel::template PrepareTransform1<kC, kD, T>();
  const auto* boys_table = BoysInterpolationTable<25>().data();
  const auto bra_count = shells[0].size(), ket_count = shells[2].size();
  std::vector<double> output(bra_count * ket_count * nab * ncd);
  const auto normalization = [](int l) {
    if constexpr (kPure) {
      return std::sqrt((2 * l + 1) / (4 * std::numbers::pi));
    } else {
      return 1.;
    }
  };
  const double norm_a = normalization(kA), norm_b = normalization(kB);
  const double norm_c = normalization(kC), norm_d = normalization(kD);
  std::vector<std::size_t> ket_offsets(ket_count + 1);
  for (std::size_t kl = 0; kl < ket_count; ++kl) {
    const auto& c = shells[2][kl];
    const bool fold =
        fold_pairs && kC == kD && NativeFoldPair(c, shells[3][kl], norm_c);
    const auto count =
        fold ? NativePairTriangle(c.exponents.size())
             : c.exponents.size() * shells[3][kl].exponents.size();
    ket_offsets[kl + 1] = ket_offsets[kl] + count;
  }
  std::vector<NativeHermite<double>> ket(ket_offsets.back());
  std::vector<double> ket_e(ket.size() * nq * ncd);
  for (std::size_t kl = 0; kl < ket_count; ++kl) {
    const auto& c = shells[2][kl];
    const auto& d = shells[3][kl];
    const bool fold = fold_pairs && kC == kD && NativeFoldPair(c, d, norm_c);
    auto index = ket_offsets[kl];
    for (std::size_t id = 0; id < d.exponents.size(); ++id) {
      for (std::size_t ic = 0; ic < (fold ? id + 1 : c.exponents.size());
           ++ic, ++index) {
        NativeMakePairBasis<kC, kD, kPure>(
            c.exponents[ic], norm_c * c.coefficients[ic], c.center,
            d.exponents[id], norm_d * d.coefficients[id], d.center, -1,
            &ket[index], ket_e.data() + index * nq * ncd);
        if (fold && ic != id) {
          ket[index].coefficient *= 2;
        }
      }
    }
  }
  std::vector<NativeHermite<T>> bra;
  std::vector<T> bra_e;
  auto result = std::make_unique_for_overwrite<T[]>(nab * ncd * ket_batch);
  auto scratch = std::make_unique_for_overwrite<
      NativeMD4Scratch<kA + kB, kC + kD, ncd, T>>();
  auto& pq = scratch->pq;
  auto& pcd = scratch->pcd;
  for (std::size_t ij = 0; ij < bra_count; ij += width) {
    const int active =
        static_cast<int>(std::min<std::size_t>(width, bra_count - ij));
    std::size_t primitives = 0;
    for (int lane = 0; lane < active; ++lane) {
      primitives =
          std::max(primitives, shells[0][ij + lane].exponents.size() *
                                   shells[1][ij + lane].exponents.size());
    }
    bra.resize(primitives);
    bra_e.resize(primitives * np * nab);
    // Padding repeats finite geometry with zero coefficients.
    std::array<std::array<double, width>, 3> r1_lanes, r2_lanes;
    for (int axis = 0; axis < 3; ++axis) {
      r1_lanes[axis].fill(shells[0][ij + active - 1].center[axis]);
      r2_lanes[axis].fill(shells[1][ij + active - 1].center[axis]);
    }
    for (int lane = 0; lane < width; ++lane) {
      if (lane >= active) {
        break;
      }
      const auto index = ij + lane;
      for (int axis = 0; axis < 3; ++axis) {
        r1_lanes[axis][lane] = shells[0][index].center[axis];
        r2_lanes[axis][lane] = shells[1][index].center[axis];
      }
    }
    std::array<T, 3> r1, r2;
    for (int axis = 0; axis < 3; ++axis) {
      r1[axis] = NativeLoadLanes<T>(r1_lanes[axis].data());
      r2[axis] = NativeLoadLanes<T>(r2_lanes[axis].data());
    }
    for (std::size_t k = 0; k < primitives; ++k) {
      std::array<double, width> a1, a2, c1{}, c2{};
      a1.fill(1.);
      a2.fill(1.);
      for (int lane = 0; lane < width; ++lane) {
        if (lane >= active) {
          break;
        }
        const auto index = ij + lane;
        const auto& a = shells[0][index];
        const auto& b = shells[1][index];
        const bool valid =
            lane < active && k < a.exponents.size() * b.exponents.size();
        const auto ia = valid ? k % a.exponents.size() : 0;
        const auto ib = valid ? k / a.exponents.size() : 0;
        a1[lane] = a.exponents[ia];
        a2[lane] = b.exponents[ib];
        c1[lane] = valid ? norm_a * a.coefficients[ia] : 0.;
        c2[lane] = norm_b * b.coefficients[ib];
      }
      NativeMakePairBasis<kA, kB, kPure>(
          NativeLoadLanes<T>(a1.data()), NativeLoadLanes<T>(c1.data()), r1,
          NativeLoadLanes<T>(a2.data()), NativeLoadLanes<T>(c2.data()), r2, 1,
          &bra[k], bra_e.data() + k * np * nab);
    }
    for (std::size_t begin = 0; begin < ket_count; begin += ket_batch) {
      const auto count = std::min<std::size_t>(ket_batch, ket_count - begin);
      std::array<std::array<T, 3>, ket_batch> origin_delta;
      for (std::size_t kl = 0; kl < count; ++kl) {
        for (int axis = 0; axis < 3; ++axis) {
          origin_delta[kl][axis] =
              r1[axis] - T(shells[2][begin + kl].center[axis]);
        }
      }
      std::fill_n(result.get(), count * ncd * nab, T(0));
      for (std::size_t kab = 0; kab < primitives; ++kab) {
        const auto& p = bra[kab];
        for (std::size_t kl = 0; kl < count; ++kl) {
          std::array<T, nr> rk{};
          std::fill_n(pcd.data() + kl * ncd, ncd, std::array<T, np>{});
          for (std::size_t kcd = ket_offsets[begin + kl];
               kcd < ket_offsets[begin + kl + 1]; ++kcd) {
            const auto& q = ket[kcd];
            std::array<T, nr> r;
            const std::array<T, 3> delta{
                origin_delta[kl][0] + p.shift[0] - q.shift[0],
                origin_delta[kl][1] + p.shift[1] - q.shift[1],
                origin_delta[kl][2] + p.shift[2] - q.shift[2]};
            if constexpr (kC + kD <= 3) {
              NativeComputeRInline<kA + kB + kC + kD>(
                  p.exponent, T(q.exponent), delta,
                  T(p.coefficient * q.coefficient), r.data(), boys_table);
            } else {
              NativeComputeR<kA + kB + kC + kD>(
                  p.exponent, T(q.exponent), delta,
                  T(p.coefficient * q.coefficient), r.data(), boys_table);
            }
            for (int iq = HermiteCount(kC + kD - 1); iq < nr; ++iq) {
              rk[iq] += q.inverse * r[iq];
            }
            Kernel::template Transform1<kC, kD, T>(
                r.data(), ket_e.data() + kcd * nq * ncd, pq.data(),
                pcd.data() + kl * ncd, gemm);
          }
          Kernel::template ProjectKet<T, kC, kD>(rk.data(),
                                                 pcd.data() + kl * ncd);
        }
        Kernel::template Transform2<kA, kB, T>(count * ncd, p,
                                               bra_e.data() + kab * np * nab,
                                               pcd.data(), result.get());
      }
      NativeStoreQuartets<kPure>({na, nb, nc, nd}, active, count, begin,
                                 bra_count, ij, result.get(), output.data());
    }
  }
  return output;
}

template <int kA, int kB, int kC, int kD, typename T, bool kPure>
inline std::vector<double> NativeQuartets(const ShellBatchView& shells) {
  const bool fold = kC == kD && NativeCanFoldCoulomb<false, kPure>(shells);
  return NativeFoldCoulomb(fold, [&](bool fold_pairs) {
    return NativeQuartetsKernel<kA, kB, kC, kD, T, kPure>(shells, fold_pairs);
  });
}

// Keep the measured fixed-shape kernels; the other shapes share native
// scheduling.
bool NativeHotBatchAvailable(const ShellBatchView& shells);

std::vector<double> NativeHotBatch(const ShellBatchView& shells,
                                   Representation representation);

template <typename T, bool kPure>
NativePairBatch<T> NativePreparePairDispatch(ShellRange a, ShellRange b,
                                             int phase,
                                             bool fold_pairs = false);

template <int kBra, typename T, bool kPure>
inline NativeQuartetFunctions<kBra, T> NativeSelectQuartetFunctions(
    const std::array<int, 4>& angular) {
  using Functions = NativeQuartetFunctions<kBra, T>;
  using Transform = decltype(Functions::transform2);
  static constexpr auto kBraTable =
      []<std::size_t... kI>(std::index_sequence<kI...>) {
        std::array<Transform, sizeof...(kI)> result{};
        const auto set = [&]<std::size_t kJ>() {
          if constexpr (kJ / 7 + kJ % 7 == kBra) {
            result[kJ] = &NativeTransform2<kJ / 7, kJ % 7, T, kPure>;
          }
        };
        (set.template operator()<kI>(), ...);
        return result;
      }(std::make_index_sequence<49>{});
  const Functions result{kBraTable[angular[0] * 7 + angular[1]]};
  assert(result.transform2);
  return result;
}

template <typename T>
using NativeQuartetDispatch = std::vector<double>(
    const NativePairBatch<T>&, const NativePairBatch<double>&,
    const std::array<int, 4>&, const std::array<int, 4>&, bool);

template <int kBra, typename T>
std::vector<double> NativeDispatchQuartets(const NativePairBatch<T>& bra,
                                           const NativePairBatch<double>& ket,
                                           const std::array<int, 4>& n,
                                           const std::array<int, 4>& angular,
                                           bool pure) {
  using Functions = NativeQuartetFunctions<kBra, T>;
  using Compute = std::vector<double> (*)(
      const NativePairBatch<T>&, const NativePairBatch<double>&,
      const std::array<int, 4>&, const Functions&);
  static constexpr auto kPureTable =
      []<std::size_t... kI>(std::index_sequence<kI...>) {
        return std::array<Compute, sizeof...(kI)>{
            &NativePreparedQuartets<kBra, kI / 7, kI % 7, T, true>...};
      }(std::make_index_sequence<49>{});
  static constexpr auto kCartTable =
      []<std::size_t... kI>(std::index_sequence<kI...>) {
        return std::array<Compute, sizeof...(kI)>{
            &NativePreparedQuartets<kBra, kI / 7, kI % 7, T, false>...};
      }(std::make_index_sequence<49>{});
  const auto functions =
      pure ? NativeSelectQuartetFunctions<kBra, T, true>(angular)
           : NativeSelectQuartetFunctions<kBra, T, false>(angular);
  const auto& table = pure ? kPureTable : kCartTable;
  return table[angular[2] * 7 + angular[3]](bra, ket, n, functions);
}

#if MDGINT_SIMD_WIDTH > 1
using NativeMD4Vector = typename QuartetPacket<MDGINT_SIMD_WIDTH>::Vector;
#else
using NativeMD4Vector = double;
#endif

#if MDGINT_SIMD_WIDTH == 8
using NativeMD4HalfVector = typename QuartetPacket<4>::Vector;
extern template NativeQuartetDispatch<NativeMD4HalfVector>
    NativeDispatchQuartets<0, NativeMD4HalfVector>;
extern template NativeQuartetDispatch<NativeMD4HalfVector>
    NativeDispatchQuartets<1, NativeMD4HalfVector>;
extern template NativeQuartetDispatch<NativeMD4HalfVector>
    NativeDispatchQuartets<2, NativeMD4HalfVector>;
#endif

template <int kBra>
std::vector<double> NativeDispatchHotQuartets(const ShellBatchView& shells,
                                              Representation representation) {
  static_assert(kBra == 0 || kBra == 2 || kBra == 4 || kBra == 5);
  constexpr int kKet = kBra == 5 ? 1 : kBra;
#if MDGINT_SIMD_WIDTH == 8
  using Vector =
      std::conditional_t<(kBra <= 2), NativeMD4HalfVector, NativeMD4Vector>;
#else
  using Vector = NativeMD4Vector;
#endif
  using Function = std::vector<double> (*)(const ShellBatchView&);
  const auto functions = []<bool kPure>() {
    return []<std::size_t... kI>(std::index_sequence<kI...>) {
      return std::array<Function, sizeof...(kI)>{([] {
        constexpr int kA = kI / 7, kC = kI % 7;
        if constexpr (kA <= kBra && kC <= kKet) {
          return Function{
              &NativeQuartets<kA, kBra - kA, kC, kKet - kC, Vector, kPure>};
        } else {
          return Function{nullptr};
        }
      }())...};
    }(std::make_index_sequence<49>{});
  };
  static constexpr auto kCartesian = functions.template operator()<false>();
  static constexpr auto kSpherical = functions.template operator()<true>();
  const auto& table =
      representation == Representation::Spherical ? kSpherical : kCartesian;
  const auto function = table[shells[0][0].angular * 7 + shells[2][0].angular];
  if (!function) {
    throw std::logic_error("Unmigrated native quartet angular group");
  }
  return function(shells);
}
using NativeHotDispatch = std::vector<double>(const ShellBatchView&,
                                              Representation);
extern template NativeHotDispatch NativeDispatchHotQuartets<0>;
extern template NativeHotDispatch NativeDispatchHotQuartets<2>;
extern template NativeHotDispatch NativeDispatchHotQuartets<4>;
extern template NativeHotDispatch NativeDispatchHotQuartets<5>;

#if MDGINT_SIMD_WIDTH == 8 && defined(MDGINT_PROJECTION_AVX512VL)

// Keep short-batch specializations bounded to measured small-GEMM shapes.
template <int Bra>
inline std::vector<double> NativeLowHalfQuartets(const ShellBatchView& shells) {
  static_assert(Bra == 2 || Bra == 4 || Bra == 6);
  using T = NativeMD4HalfVector;
  const int ket = shells[2][0].angular * 7 + shells[3][0].angular;
  if constexpr (Bra == 2) {
    switch (ket) {
      case 17:
        return NativeQuartets<1, 1, 2, 3, T, true>(shells);
      case 23:
        return NativeQuartets<1, 1, 3, 2, T, true>(shells);
      case 24:
        return NativeQuartets<1, 1, 3, 3, T, true>(shells);
      case 32:
        return NativeQuartets<1, 1, 4, 4, T, true>(shells);
    }
  }
  if constexpr (Bra == 4) {
    switch (ket) {
      case 24:
        return NativeQuartets<2, 2, 3, 3, T, true>(shells);
    }
  }
  if constexpr (Bra == 6) {
    switch (ket) {
      case 12:
        return NativeQuartets<3, 3, 1, 5, T, true>(shells);
      case 36:
        return NativeQuartets<3, 3, 5, 1, T, true>(shells);
    }
  }
  throw std::logic_error("Unmatched short-batch quartet shape");
}
extern template std::vector<double> NativeLowHalfQuartets<2>(
    const ShellBatchView&);
extern template std::vector<double> NativeLowHalfQuartets<4>(
    const ShellBatchView&);
extern template std::vector<double> NativeLowHalfQuartets<6>(
    const ShellBatchView&);

using NativeHalfQuartetDispatch = std::vector<double>(
    const NativePairBatch<NativeMD4HalfVector>&, const NativePairBatch<double>&,
    const std::array<int, 4>&, const std::array<int, 4>&);

template <int Bra>
inline std::vector<double> NativeDispatchHighQuartets(
    const NativePairBatch<NativeMD4HalfVector>& bra,
    const NativePairBatch<double>& ket, const std::array<int, 4>& n,
    const std::array<int, 4>& angular) {
  static_assert(Bra >= 8 && Bra <= 12);
  using T = NativeMD4HalfVector;
  using Functions = NativeQuartetFunctions<Bra, T>;
  using Compute = std::vector<double> (*)(
      const NativePairBatch<T>&, const NativePairBatch<double>&,
      const std::array<int, 4>&, const Functions&);
  static constexpr auto table = []<std::size_t... kI>(
                                    std::index_sequence<kI...>) {
    return std::array<Compute, sizeof...(kI)>{([] {
      if constexpr (kI / 7 + kI % 7 >= 8)
        return Compute{&NativePreparedQuartets<Bra, kI / 7, kI % 7, T, true>};
      else
        return Compute{nullptr};
    }())...};
  }(std::make_index_sequence<49>{});
  const auto compute = table[angular[2] * 7 + angular[3]];
  assert(compute);
  return compute(bra, ket, n,
                 NativeSelectQuartetFunctions<Bra, T, true>(angular));
}

extern template NativeHalfQuartetDispatch NativeDispatchHighQuartets<8>;
extern template NativeHalfQuartetDispatch NativeDispatchHighQuartets<9>;
extern template NativeHalfQuartetDispatch NativeDispatchHighQuartets<10>;
extern template NativeHalfQuartetDispatch NativeDispatchHighQuartets<11>;
extern template NativeHalfQuartetDispatch NativeDispatchHighQuartets<12>;
#endif

// Separate angular-order instantiations keep each compiler process bounded.
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<0, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<1, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<2, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<3, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<4, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<5, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<6, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<7, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<8, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<9, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<10, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<11, NativeMD4Vector>;
extern template NativeQuartetDispatch<NativeMD4Vector>
    NativeDispatchQuartets<12, NativeMD4Vector>;

std::vector<double> NativeSingleContractionBatch(const ShellBatchView& shells,
                                                 Representation representation);

std::vector<double> NativeBatch(const ShellBatchView& shells,
                                Representation representation);

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

std::vector<double> NativeOne(Operator op, const Shell& a, const Shell& b,
                              const std::vector<Nucleus>& nuclei,
                              Representation representation,
                              const Accuracy& accuracy);

// Scalar and batch interfaces.

template <typename Real>
inline Pair<Real> ScalarPair(const Shell& x, int ix, const Shell& y, int iy,
                             bool project) {
  Pair<Real> pair(x, ix, y, iy);
  if (project && x.angular < 2 && y.angular < 2) {
    const Real left = Cart2Sph(x.angular)[0], right = Cart2Sph(y.angular)[0];
    // s/p transforms are diagonal; retain the two projection roundings.
    for (auto& value : pair.matrix) {
      value = Real(0) + right * (Real(0) + left * value);
    }
  } else if (project) {
    std::vector<int> dims{Components(x.angular, Representation::Cartesian),
                          Components(y.angular, Representation::Cartesian),
                          HermiteCount(x.angular + y.angular)};
    Shell first, second;
    first.angular = x.angular;
    second.angular = y.angular;
    auto stage = TransformAxis(pair.matrix, dims, 0, first);
    pair.matrix = TransformAxis(stage, dims, 1, second);
  }
  return pair;
}

// FP64 uses NativeBatch; this path supplies explicit extended arithmetic.
template <typename Real>
[[gnu::always_inline]] inline std::vector<Real> TwoExtended(
    const Shell& a, const Shell& b, const Shell& c, const Shell& d,
    Representation representation, const Accuracy& accuracy) {
  static_assert(!std::is_same_v<Real, double>);
  // Avoid pair projection when the opposite Hermite space is too short.
  const bool project = representation == Representation::Spherical &&
                       a.angular + b.angular >= 4 && c.angular + d.angular >= 4;
  const int na =
      project ? 2 * a.angular + 1 : (a.angular + 1) * (a.angular + 2) / 2;
  const int nb =
      project ? 2 * b.angular + 1 : (b.angular + 1) * (b.angular + 2) / 2;
  const int nc =
      project ? 2 * c.angular + 1 : (c.angular + 1) * (c.angular + 2) / 2;
  const int nd =
      project ? 2 * d.angular + 1 : (d.angular + 1) * (d.angular + 2) / 2;
  const int hab =
      static_cast<int>(PowersFor(a.angular + b.angular, false).size());
  const int hcd =
      static_cast<int>(PowersFor(c.angular + d.angular, false).size());
  const int ab_rows = na * nb, cd_rows = nc * nd;
  const std::size_t primitive_size =
      static_cast<std::size_t>(ab_rows) * cd_rows;
  const int dims_a = a.contractions * na, dims_b = b.contractions * nb;
  const int dims_c = c.contractions * nc, dims_d = d.contractions * nd;
  std::vector<Real> result(static_cast<std::size_t>(dims_a) * dims_b * dims_c *
                           dims_d);
  std::vector<Pair<Real>> ab, cd;
  const auto make_pair = [&](const Shell& x, int ix, const Shell& y, int iy) {
    return ScalarPair<Real>(x, ix, y, iy, project);
  };
  const auto cache_fits = [](const Shell& left, const Shell& right, int rows,
                             int hermites) {
    const long double entries = static_cast<long double>(rows) * hermites +
                                3 * (left.angular + 1) * (right.angular + 1) *
                                    (left.angular + right.angular + 1);
    return entries * sizeof(Real) * left.exponents.size() *
               right.exponents.size() <=
           kPairCacheLimit;
  };
  if (cache_fits(a, b, ab_rows, hab)) {
    for (int ia = 0; ia < static_cast<int>(a.exponents.size()); ++ia) {
      for (int ib = 0; ib < static_cast<int>(b.exponents.size()); ++ib) {
        ab.push_back(make_pair(a, ia, b, ib));
      }
    }
  }
  if (cache_fits(c, d, cd_rows, hcd)) {
    for (int ic = 0; ic < static_cast<int>(c.exponents.size()); ++ic) {
      for (int id = 0; id < static_cast<int>(d.exponents.size()); ++id) {
        cd.push_back(make_pair(c, ic, d, id));
      }
    }
  }
  RTable<Real> rtable(a.angular + b.angular + c.angular + d.angular);
  std::vector<Real> rmatrix(hab * hcd), intermediate(ab_rows * hcd),
      primitive(primitive_size);
  for (int ia = 0; ia < static_cast<int>(a.exponents.size()); ++ia) {
    for (int ib = 0; ib < static_cast<int>(b.exponents.size()); ++ib) {
      std::optional<Pair<Real>> local_left;
      if (ab.empty()) {
        local_left.emplace(make_pair(a, ia, b, ib));
      }
      const auto& left =
          ab.empty() ? *local_left : ab[ia * b.exponents.size() + ib];
      const auto left_shift = PairShift(left, a, b, ib);
      for (int ic = 0; ic < static_cast<int>(c.exponents.size()); ++ic) {
        for (int id = 0; id < static_cast<int>(d.exponents.size()); ++id) {
          std::optional<Pair<Real>> local_right;
          if (cd.empty()) {
            local_right.emplace(make_pair(c, ic, d, id));
          }
          const auto& right =
              cd.empty() ? *local_right : cd[ic * d.exponents.size() + id];
          const Real rho =
              left.exponent * right.exponent / (left.exponent + right.exponent);
          const auto right_shift = PairShift(right, c, d, id);
          std::array<Real, 3> delta{};
          for (int axis = 0; axis < 3; ++axis) {
            delta[axis] = (Real(a.center[axis]) - Real(c.center[axis])) +
                          (left_shift[axis] - right_shift[axis]);
          }
          rtable.template Reset<true>(rho, delta, accuracy.boys_tolerance);
          const Real prefactor = 2 *
                                 std::pow(std::numbers::pi_v<Real>, Real(2.5)) *
                                 left.amplitude * right.amplitude /
                                 (left.exponent * right.exponent *
                                  std::sqrt(left.exponent + right.exponent));
          rtable.Expand(rmatrix, a.angular + b.angular, c.angular + d.angular);
          ContractRealHermite(left.matrix, rmatrix, right.matrix, ab_rows, hab,
                              hcd, cd_rows, intermediate, primitive);
          for (int ca = 0; ca < a.contractions; ++ca) {
            for (int cb = 0; cb < b.contractions; ++cb) {
              for (int cc = 0; cc < c.contractions; ++cc) {
                for (int dc = 0; dc < d.contractions; ++dc) {
                  const Real weight =
                      Real(a.coefficients[ca * a.exponents.size() + ia]) *
                      Real(b.coefficients[cb * b.exponents.size() + ib]) *
                      Real(c.coefficients[cc * c.exponents.size() + ic]) *
                      Real(d.coefficients[dc * d.exponents.size() + id]) *
                      prefactor;
                  if (weight == 0) {
                    continue;
                  }
                  const int ctr =
                      ((ca * b.contractions + cb) * c.contractions + cc) *
                          d.contractions +
                      dc;
                  if (weight != decltype(weight){}) {
                    std::transform(
                        primitive.data(), (primitive.data()) + (primitive_size),
                        result.data() +
                            static_cast<std::size_t>(ctr) * primitive_size,
                        result.data() +
                            static_cast<std::size_t>(ctr) * primitive_size,
                        [weight](const auto& from, const auto& into) {
                          return into + weight * from;
                        });
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  // Reorder once after all primitives, keeping their accumulation contiguous.
  if (b.contractions != 1 || c.contractions != 1 || d.contractions != 1) {
    std::vector<Real> ordered(result.size());
    for (int ca = 0; ca < a.contractions; ++ca) {
      for (int cb = 0; cb < b.contractions; ++cb) {
        for (int cc = 0; cc < c.contractions; ++cc) {
          for (int dc = 0; dc < d.contractions; ++dc) {
            const int ctr = ((ca * b.contractions + cb) * c.contractions + cc) *
                                d.contractions +
                            dc;
            for (int i = 0; i < na; ++i) {
              for (int j = 0; j < nb; ++j) {
                for (int k = 0; k < nc; ++k) {
                  const std::size_t row =
                      (static_cast<std::size_t>(ca) * na + i) * dims_b +
                      static_cast<std::size_t>(cb) * nb + j;
                  const int col = (cc * nc + k) * dims_d + dc * nd;
                  std::copy_n(
                      result.data() +
                          static_cast<std::size_t>(ctr) * primitive_size +
                          (i * nb + j) * cd_rows + k * nd,
                      nd, ordered.data() + row * dims_c * dims_d + col);
                }
              }
            }
          }
        }
      }
    }
    result.swap(ordered);
  }
  if (representation == Representation::Cartesian || project) {
    return result;
  }
  std::vector<int> dims{dims_a, dims_b, dims_c, dims_d};
  auto stage_a = TransformAxis(result, dims, 0, a);
  auto stage_b = TransformAxis(stage_a, dims, 1, b);
  auto stage_c = TransformAxis(stage_b, dims, 2, c);
  const auto stage_d = TransformAxis(stage_c, dims, 3, d);
  return stage_d;
}
template <typename Real>
inline std::vector<Real> TwoImpl(const Shell& a, const Shell& b, const Shell& c,
                                 const Shell& d, Representation representation,
                                 const Accuracy& accuracy) {
  if constexpr (std::is_same_v<Real, double>) {
    const ShellBatchView shells{
        ShellRange{std::span(&a, 1), {}}, ShellRange{std::span(&b, 1), {}},
        ShellRange{std::span(&c, 1), {}}, ShellRange{std::span(&d, 1), {}}};
    if (a.contractions != 1 || b.contractions != 1 || c.contractions != 1 ||
        d.contractions != 1) {
      (void)BatchSize(shells, representation, accuracy);
    }
    return NativeBatch(shells, representation);
  } else {
    return TwoExtended<Real>(a, b, c, d, representation, accuracy);
  }
}

inline std::size_t BatchSize(const ShellBatchView& shells,
                             Representation representation,
                             const Accuracy& accuracy, bool spinor) {
  Validate(accuracy);
  if (representation != Representation::Cartesian &&
      representation != Representation::Spherical) {
    throw std::invalid_argument("Unknown integral representation");
  }
  if (shells[0].size() != shells[1].size() ||
      shells[2].size() != shells[3].size()) {
    throw std::invalid_argument("Batch pair lists have different lengths");
  }
  for (const auto axis : shells) {
    for (const auto index : axis.indices) {
      if (index >= axis.shells.size()) {
        throw std::out_of_range("Batch shell index exceeds borrowed storage");
      }
    }
    for (std::size_t i = 0; i < axis.size(); ++i) {
      const auto& shell = axis[i];
      Validate(shell);
      if (shell.angular != axis[0].angular ||
          shell.contractions != axis[0].contractions) {
        throw std::invalid_argument(
            "Batch needs uniform angular/contraction shapes");
      }
    }
  }
  if (shells[0].empty() || shells[2].empty()) {
    return 0;
  }
  std::size_t quartet = 1;
  for (const auto axis : shells) {
    const auto& shell = axis[0];
    const auto components = static_cast<std::size_t>(
        spinor ? SpinorComponents(shell.angular)
               : Components(shell.angular, representation));
    const auto contractions = static_cast<std::size_t>(shell.contractions);
    if (contractions >
        static_cast<std::size_t>(std::numeric_limits<int>::max()) / quartet /
            components) {
      throw std::length_error(
          "Quartet dimensions exceed integer kernel limits");
    }
    quartet *= contractions * components;
  }
  const auto limit = spinor ? std::vector<Complex>().max_size()
                            : std::vector<double>().max_size();
  auto total = quartet;
  for (const auto count : {shells[0].size(), shells[2].size()}) {
    if (total > limit / count) {
      throw std::length_error("Batch output exceeds vector limits");
    }
    total *= count;
  }
  return total;
}

template <typename Real>
inline std::vector<double> DirectBatch(const ShellBatchView& shells,
                                       Representation representation,
                                       const Accuracy& accuracy,
                                       std::size_t total) {
  std::vector<double> output(total);
  const auto nb = shells[0].size(), nk = shells[2].size(),
             block = total / (nb * nk);
  for (std::size_t kl = 0; kl < nk; ++kl) {
    for (std::size_t ij = 0; ij < nb; ++ij) {
      const auto values =
          TwoImpl<Real>(shells[0][ij], shells[1][ij], shells[2][kl],
                        shells[3][kl], representation, accuracy);
      std::copy(values.begin(), values.end(),
                output.data() + (kl * nb + ij) * block);
    }
  }
  return output;
}

}  // namespace mdgint
#endif
