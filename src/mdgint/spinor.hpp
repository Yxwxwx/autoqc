#ifndef MDGINT_SPINOR_HPP
#define MDGINT_SPINOR_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "core.hpp"
#include "gto.hpp"
#include "kernels.hpp"
#include "mdgint.hpp"

namespace mdgint {

struct SpinorCoefficients {
  int spherical{}, spinor{};
  std::array<std::vector<Complex>, 2> spin;

  explicit SpinorCoefficients(int angular);
};

// Spinor transforms and one-electron operators.

inline SpinorCoefficients::SpinorCoefficients(int angular)
    : spherical(2 * angular + 1), spinor(4 * angular + 2) {
  std::vector<Complex> pure(static_cast<std::size_t>(spherical) * spherical);
  constexpr double inv_sqrt2 = 0.707106781186547524400844362104849;
  if (angular == 1) {
    pure[0 * spherical + 1] = Complex(0, inv_sqrt2);
    pure[2 * spherical + 1] = Complex(0, inv_sqrt2);
    pure[0 * spherical + 0] = inv_sqrt2;
    pure[2 * spherical + 0] = -inv_sqrt2;
    pure[1 * spherical + 2] = 1;
  } else {
    pure[angular * spherical + angular] = 1;
    for (int m = 1; m <= angular; ++m) {
      const int minus = angular - m, plus = angular + m;
      pure[minus * spherical + minus] = Complex(0, inv_sqrt2);
      pure[plus * spherical + minus] =
          Complex(0, m % 2 ? inv_sqrt2 : -inv_sqrt2);
      pure[minus * spherical + plus] = inv_sqrt2;
      pure[plus * spherical + plus] = m % 2 ? -inv_sqrt2 : inv_sqrt2;
    }
  }
  for (auto& block : spin) {
    block.resize(static_cast<std::size_t>(spherical) * spinor);
  }
  int column = 0;
  for (int branch = 0; branch < 2; ++branch) {
    if (branch == 0 && angular == 0) {
      continue;
    }
    const int twice_j = 2 * angular + (branch == 0 ? -1 : 1);
    for (int twice_mj = -twice_j; twice_mj <= twice_j; twice_mj += 2) {
      for (int sigma = 0; sigma < 2; ++sigma) {
        const int spin_sign = sigma == 0 ? 1 : -1;
        const int ml = (twice_mj - spin_sign) / 2;
        if (ml < -angular || ml > angular) {
          continue;
        }
        const double numerator =
            2.0 * angular + 1 +
            (branch == 0 ? -spin_sign * twice_mj : spin_sign * twice_mj);
        const double cg = (branch == 0 && sigma == 0 ? -1 : 1) *
                          std::sqrt(numerator / (2.0 * (2 * angular + 1)));
        for (int real = 0; real < spherical; ++real) {
          spin[sigma][real * spinor + column] =
              std::conj(pure[(ml + angular) * spherical + real]) * cg;
        }
      }
      ++column;
    }
  }
}

inline const SpinorCoefficients& SphericalSpinors(int angular) {
  static const std::array kTables{SpinorCoefficients(0), SpinorCoefficients(1),
                                  SpinorCoefficients(2), SpinorCoefficients(3),
                                  SpinorCoefficients(4), SpinorCoefficients(5),
                                  SpinorCoefficients(6)};
  return kTables[angular];
}

template <int axis, bool bra, bool accumulate, typename Real, typename Input,
          typename Output>
inline void SpinorAxis(const Input& input, std::array<int, 4>& dims,
                       const SpinorCoefficients& coefficients, int sigma,
                       Output& output) {
  using WorkComplex = std::complex<Real>;
  const int spherical = coefficients.spherical, spinor = coefficients.spinor;
  const int contractions = dims[axis] / spherical;
  std::size_t inner = 1, outer = 1;
  for (int i = axis + 1; i < 4; ++i) {
    inner *= dims[i];
  }
  for (int i = 0; i < axis; ++i) {
    outer *= dims[i];
  }
  const std::size_t size = outer * contractions * spinor * inner;
  if constexpr (!accumulate) {
    output.assign(size, WorkComplex{});
  }
  assert(output.size() == size);
  assert(input.size() == outer * contractions * spherical * inner);
  for (std::size_t o = 0; o < outer; ++o) {
    for (int ctr = 0; ctr < contractions; ++ctr) {
      for (int p = 0; p < spherical; ++p) {
        for (int i = 0; i < spinor; ++i) {
          WorkComplex weight(coefficients.spin[sigma][p * spinor + i]);
          if constexpr (bra) {
            weight = std::conj(weight);
          }
          if (weight == WorkComplex{}) {
            continue;
          }
          const auto* source =
              input.data() + ((o * contractions + ctr) * spherical + p) * inner;
          WorkComplex* target =
              output.data() + ((o * contractions + ctr) * spinor + i) * inner;
          for (std::size_t k = 0; k < inner; ++k) {
            target[k] += weight * source[k];
          }
        }
      }
    }
  }
  dims[axis] = contractions * spinor;
}

struct SphericalPairCoefficients {
  std::vector<Complex> dense;
  std::vector<int> starts;
  std::vector<std::pair<int, Complex>> terms;
};

inline const SphericalPairCoefficients& SphericalPairs(int angular_a,
                                                       int angular_b) {
  constexpr int count = (kMaxAngular + 1) * (kMaxAngular + 1);
  static std::array<std::once_flag, count> ready;
  static std::array<SphericalPairCoefficients, count> matrices;
  const int index = angular_a * (kMaxAngular + 1) + angular_b;
  std::call_once(ready[index], [&] {
    const auto& a = SphericalSpinors(angular_a);
    const auto& b = SphericalSpinors(angular_b);
    SphericalPairCoefficients transform;
    auto& matrix = transform.dense;
    matrix.resize(static_cast<std::size_t>(a.spinor) * b.spinor * a.spherical *
                  b.spherical);
    for (int i = 0; i < a.spinor; ++i) {
      for (int j = 0; j < b.spinor; ++j) {
        for (int p = 0; p < a.spherical; ++p) {
          for (int q = 0; q < b.spherical; ++q) {
            for (int sigma = 0; sigma < 2; ++sigma) {
              matrix[((static_cast<std::size_t>(i) * b.spinor + j) *
                          a.spherical +
                      p) *
                         b.spherical +
                     q] += std::conj(a.spin[sigma][p * a.spinor + i]) *
                           b.spin[sigma][q * b.spinor + j];
            }
          }
        }
      }
    }
    const int rows = a.spinor * b.spinor, columns = a.spherical * b.spherical;
    transform.starts.resize(rows + 1);
    for (int row = 0; row < rows; ++row) {
      transform.starts[row] = static_cast<int>(transform.terms.size());
      for (int p = 0; p < columns; ++p) {
        if (matrix[row * columns + p] != Complex{}) {
          transform.terms.emplace_back(p, matrix[row * columns + p]);
        }
      }
    }
    transform.starts[rows] = static_cast<int>(transform.terms.size());
    // Publish only the completed cache entry; failed allocations can retry.
    matrices[index] = std::move(transform);
  });
  return matrices[index];
}

inline int KramersPartner(int angular, int index) {
  return (index < 2 * angular ? 2 * angular - 1 : 6 * angular + 1) - index;
}

inline void ExpandKramers(std::span<Complex> output, std::size_t count,
                          const Shell& a, const Shell& b, const Shell& c,
                          const Shell& d) {
  const int na = SpinorComponents(a.angular), nb = SpinorComponents(b.angular);
  const int nc = SpinorComponents(c.angular), nd = SpinorComponents(d.angular);
  const int half = na / 2 * nb, columns = nc * nd;
  const std::size_t block = static_cast<std::size_t>(na) * nb * columns;
  // Descending expansion keeps both destinations beyond every unread packed
  // row.
  for (std::size_t q = count; q-- > 0;) {
    for (int ip = na / 2; ip-- > 0;) {
      const int i = ip < a.angular ? ip : ip + a.angular;
      const int mate_i = KramersPartner(a.angular, i);
      for (int j = nb; j-- > 0;) {
        const auto* source =
            output.data() +
            (q * half + static_cast<std::size_t>(ip) * nb + j) * columns;
        auto* target = output.data() + q * block +
                       (static_cast<std::size_t>(i) * nb + j) * columns;
        if (source != target) {
          std::copy_n(source, columns, target);
        }
        auto* mate = output.data() + q * block +
                     (static_cast<std::size_t>(mate_i) * nb +
                      KramersPartner(b.angular, j)) *
                         columns;
        for (int k = 0; k < nc; ++k) {
          for (int l = 0; l < nd; ++l) {
            const auto value =
                std::conj(target[KramersPartner(c.angular, k) * nd +
                                 KramersPartner(d.angular, l)]);
            const int phase =
                (a.angular + b.angular + c.angular + d.angular + i + j + k +
                 l) % 2
                    ? -1
                    : 1;
            mate[k * nd + l] = static_cast<double>(phase) * value;
          }
        }
      }
    }
  }
}

template <typename Real, bool kTwice = false>
inline std::vector<Complex> SpinorOneImpl(Operator op, const Shell& a,
                                          const Shell& b,
                                          const std::vector<Nucleus>& nuclei,
                                          const Accuracy& accuracy) {
  using WorkComplex = std::complex<Real>;
  const auto spherical =
      OneImpl<Real>(op, a, b, nuclei, Representation::Spherical, accuracy);
  const auto& ua = SphericalSpinors(a.angular);
  const auto& ub = SphericalSpinors(b.angular);
  const std::size_t output_columns =
      static_cast<std::size_t>(b.contractions) * ub.spinor;
  std::vector<WorkComplex> work(static_cast<std::size_t>(a.contractions) *
                                ua.spinor * output_columns);
  if constexpr (std::is_same_v<Real, double>) {
    const auto& transform = SphericalPairs(a.angular, b.angular);
    const std::size_t input_columns =
        static_cast<std::size_t>(b.contractions) * ub.spherical;
    if (a.contractions == 1 && b.contractions == 1 && b.angular > 0) {
      // Real scalar operators share time-reversed Kramers partners.
      for (int ip = 0; ip < ua.spinor / 2; ++ip) {
        const int i = ip < a.angular ? ip : ip + a.angular;
        const int mate_i = KramersPartner(a.angular, i);
        for (int j = 0; j < ub.spinor; ++j) {
          const int row = i * ub.spinor + j;
          Complex value{};
          for (int t = transform.starts[row]; t < transform.starts[row + 1];
               ++t) {
            const auto& [column, coefficient] = transform.terms[t];
            value += coefficient * spherical[column];
          }
          work[row] = value;
          const Complex partner = std::conj(value);
          work[mate_i * ub.spinor + KramersPartner(b.angular, j)] =
              (a.angular + b.angular + i + j) % 2 ? -partner : partner;
        }
      }
    } else if (a.contractions == 1 && b.contractions == 1) {
      for (std::size_t row = 0; row < work.size(); ++row) {
        Complex value{};
        for (int t = transform.starts[row]; t < transform.starts[row + 1];
             ++t) {
          const auto& [column, coefficient] = transform.terms[t];
          value += coefficient * spherical[column];
        }
        work[row] = value;
      }
    } else {
      for (int ca = 0; ca < a.contractions; ++ca) {
        for (int cb = 0; cb < b.contractions; ++cb) {
          for (int i = 0; i < ua.spinor; ++i) {
            for (int j = 0; j < ub.spinor; ++j) {
              const int row = i * ub.spinor + j;
              Complex value{};
              for (int t = transform.starts[row]; t < transform.starts[row + 1];
                   ++t) {
                const auto& [column, coefficient] = transform.terms[t];
                value +=
                    coefficient *
                    spherical[(static_cast<std::size_t>(ca) * ua.spherical +
                               column / ub.spherical) *
                                  input_columns +
                              static_cast<std::size_t>(cb) * ub.spherical +
                              column % ub.spherical];
              }
              work[(static_cast<std::size_t>(ca) * ua.spinor + i) *
                       output_columns +
                   static_cast<std::size_t>(cb) * ub.spinor + j] = value;
            }
          }
        }
      }
    }
  } else {
    const std::array initial{a.contractions * ua.spherical,
                             b.contractions * ub.spherical, 1, 1};
    std::vector<WorkComplex> first;
    for (int sigma = 0; sigma < 2; ++sigma) {
      auto dims = initial;
      SpinorAxis<0, true, false, Real>(spherical, dims, ua, sigma, first);
      SpinorAxis<1, false, true, Real>(first, dims, ub, sigma, work);
    }
  }
  if constexpr (kTwice) {
    for (auto& value : work) {
      value *= Real(2);
    }
  }
  if constexpr (std::is_same_v<Real, double>) {
    return work;
  }
  return std::vector<Complex>(work.begin(), work.end());
}

template <typename Real, typename Output>
inline void SpinorTwoTransform(std::span<const Real> spherical, const Shell& a,
                               const Shell& b, const Shell& c, const Shell& d,
                               Output& work) {
  using WorkComplex = std::complex<Real>;
  // Dense BLAS wins on uncontracted quartets; contractions use sparse axes.
  if constexpr (kUseBlas && std::is_same_v<Real, double>) {
    if (a.contractions == 1 && b.contractions == 1 && c.contractions == 1 &&
        d.contractions == 1 &&
        a.angular + b.angular + c.angular + d.angular != 0) {
      const auto& left = SphericalPairs(a.angular, b.angular);
      const auto& right = SphericalPairs(c.angular, d.angular);
      const int sab = (2 * a.angular + 1) * (2 * b.angular + 1);
      const int scd = (2 * c.angular + 1) * (2 * d.angular + 1);
      const bool kramers = scd >= 9;
      const int bspin = SpinorComponents(b.angular);
      const int pab = SpinorComponents(a.angular) * bspin / (kramers ? 2 : 1);
      const int first_rows = kramers ? a.angular * bspin : pab;
      const int pcd = SpinorComponents(c.angular) * SpinorComponents(d.angular);
      const std::vector<Complex> kernel(spherical.begin(), spherical.end());
      std::vector<Complex> intermediate(static_cast<std::size_t>(pab) * scd);
      if (first_rows) {
        if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                              mdgint::BlasOperation::kNone, first_rows, scd,
                              sab, Complex(1), left.dense.data(), sab,
                              kernel.data(), scd, decltype(Complex(1)){},
                              intermediate.data(), scd)) {
          throw std::invalid_argument("mdgint BLAS dimensions");
        }
      }
      if (pab > first_rows) {
        if (!mdgint::BlasGemm(
                mdgint::BlasOperation::kNone, mdgint::BlasOperation::kNone,
                pab - first_rows, scd, sab, Complex(1),
                left.dense.data() +
                    2 * static_cast<std::size_t>(first_rows) * sab,
                sab, kernel.data(), scd, decltype(Complex(1)){},
                intermediate.data() +
                    static_cast<std::size_t>(first_rows) * scd,
                scd)) {
          throw std::invalid_argument("mdgint BLAS dimensions");
        }
      }
      if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                            mdgint::BlasOperation::kTranspose, pab, pcd, scd,
                            Complex(1), intermediate.data(), scd,
                            right.dense.data(), scd, decltype(Complex(1)){},
                            work.data(), pcd)) {
        throw std::invalid_argument("mdgint BLAS dimensions");
      }
      if (kramers) {
        ExpandKramers(std::span<Complex>(work), 1, a, b, c, d);
      }
      return;
    }
  }
  const auto& ua = SphericalSpinors(a.angular);
  const auto& ub = SphericalSpinors(b.angular);
  const auto& uc = SphericalSpinors(c.angular);
  const auto& ud = SphericalSpinors(d.angular);
  const int pa = a.contractions * ua.spinor, pb = b.contractions * ub.spinor;
  const int sc = c.contractions * uc.spherical,
            sd = d.contractions * ud.spherical;
  const std::array initial{a.contractions * ua.spherical,
                           b.contractions * ub.spherical, sc, sd};
  std::vector<WorkComplex> first,
      second(static_cast<std::size_t>(pa) * pb * sc * sd), third;
  assert(work.size() == static_cast<std::size_t>(pa) * pb * c.contractions *
                            uc.spinor * d.contractions * ud.spinor);
  std::fill(work.begin(), work.end(), WorkComplex{});
  auto dims = initial;
  for (int sigma = 0; sigma < 2; ++sigma) {
    dims = initial;
    SpinorAxis<0, true, false, Real>(spherical, dims, ua, sigma, first);
    SpinorAxis<1, false, true, Real>(first, dims, ub, sigma, second);
  }
  for (int sigma = 0; sigma < 2; ++sigma) {
    auto ket_dims = dims;
    SpinorAxis<2, true, false, Real>(second, ket_dims, uc, sigma, third);
    SpinorAxis<3, false, true, Real>(third, ket_dims, ud, sigma, work);
  }
}
template <typename Real>
inline std::vector<Complex> SpinorTwoImpl(const Shell& a, const Shell& b,
                                          const Shell& c, const Shell& d,
                                          const Accuracy& accuracy) {
  const auto spherical =
      TwoImpl<Real>(a, b, c, d, Representation::Spherical, accuracy);
  std::size_t size = 1;
  for (const auto* shell : {&a, &b, &c, &d}) {
    size *= static_cast<std::size_t>(shell->contractions) *
            SpinorComponents(shell->angular);
  }
  std::vector<std::complex<Real>> work(size);
  SpinorTwoTransform<Real>(spherical, a, b, c, d, work);
  if constexpr (std::is_same_v<Real, double>) {
    return work;
  }
  return {work.begin(), work.end()};
}

constexpr Complex Pauli(int axis, int row, int column) {
  if (axis == 0) {
    return row != column ? Complex(1) : Complex(0);
  }
  if (axis == 1) {
    if (row == 0 && column == 1) {
      return Complex(0, -1);
    }
    if (row == 1 && column == 0) {
      return Complex(0, 1);
    }
    return 0;
  }
  return row == column ? Complex(row == 0 ? 1 : -1) : Complex(0);
}

// shortcut: loop alignment is calibrated on mu01 GCC; remeasure on other CPUs.
template <typename Real, bool scalar = false>
#if defined(__GNUC__) && !defined(__clang__)
[[gnu::optimize("align-loops=32")]]
#endif
inline auto SmallNuclearOne(
    const Shell& a, const Shell& b, const std::vector<Nucleus>& nuclei,
    const Accuracy& accuracy,
    Representation representation = Representation::Spherical) {
  const auto ac = PowersFor(a.angular, true), bc = PowersFor(b.angular, true);
  const auto hermite = PowersFor(a.angular + b.angular + 2, false);
  const int na = static_cast<int>(ac.size()), nb = static_cast<int>(bc.size());
  const int rows = a.contractions * na, cols = b.contractions * nb;
  std::array<std::vector<Real>, scalar ? 1 : 9> cart;
  for (auto& block : cart) {
    block.resize(static_cast<std::size_t>(rows) * cols);
  }
  RTable<Real> rtable(a.angular + b.angular + 2);
  std::array<Real, HermiteCount(kMaxPairOrder)> nuclear_storage;
  std::span<Real> nuclear(nuclear_storage.data(), hermite.size());
  for (int ia = 0; ia < static_cast<int>(a.exponents.size()); ++ia) {
    if (nuclei.empty()) {
      break;
    }
    for (int ib = 0; ib < static_cast<int>(b.exponents.size()); ++ib) {
      Pair<Real> pair(a, ia, b, ib, 1, 1);
      SumNuclearHermite(pair, a, b, ib, std::span<const Nucleus>(nuclei),
                        Real(accuracy.boys_tolerance), rtable, nuclear);
      bool finite_nuclear = false;
      if constexpr (std::is_same_v<Real, double>) {
        finite_nuclear = std::all_of(nuclear.begin(), nuclear.end(),
                                     [](double x) { return std::isfinite(x); });
      }
      const Real factor =
          (2 * std::numbers::pi_v<Real> / pair.exponent) * pair.amplitude;
      for (int i = 0; i < na; ++i) {
        for (int j = 0; j < nb; ++j) {
          for (int u = 0; u < 3; ++u) {
            for (int v = 0; v < 3; ++v) {
              if constexpr (scalar) {
                if (u != v)
                  continue;
              }
              Powers a_low = ac[i], a_high = ac[i];
              Powers b_low = bc[j], b_high = bc[j];
              --a_low[u];
              ++a_high[u];
              --b_low[v];
              ++b_high[v];
              const std::array<Powers, 2> a_power{a_low, a_high};
              const std::array<Powers, 2> b_power{b_low, b_high};
              const std::array<Real, 2> a_weight{Real(ac[i][u]),
                                                 Real(-2) * a.exponents[ia]};
              const std::array<Real, 2> b_weight{Real(bc[j][v]),
                                                 Real(-2) * b.exponents[ib]};
              Real value = 0;
              for (int x = 0; x < 2; ++x) {
                for (int y = 0; y < 2; ++y) {
                  if (a_weight[x] == 0 || b_weight[y] == 0) {
                    continue;
                  }
                  const Real integral = ContractNuclearHermite(
                      pair, a_power[x], b_power[y],
                      std::span<const Real>(nuclear), finite_nuclear);
                  value += a_weight[x] * b_weight[y] * integral;
                }
              }
              for (int ca = 0; ca < a.contractions; ++ca) {
                const Real wa = a.coefficients[ca * a.exponents.size() + ia];
                for (int cb = 0; cb < b.contractions; ++cb) {
                  const Real wb = b.coefficients[cb * b.exponents.size() + ib];
                  cart[scalar ? 0 : u * 3 + v][(ca * na + i) * cols + cb * nb +
                                               j] += wa * wb * factor * value;
                }
              }
            }
          }
        }
      }
    }
  }
  if constexpr (scalar) {
    // Sum the derivative trace before C2S; no spin coupling or RKB scale.
    if (representation == Representation::Cartesian)
      return std::move(cart[0]);
    std::vector<int> dims{rows, cols};
    const auto first = TransformAxis(cart[0], dims, 0, a);
    return TransformAxis(first, dims, 1, b);
  } else {
    std::array<std::vector<Real>, 9> sph;
    for (int uv = 0; uv < 9; ++uv) {
      std::vector<int> dims{rows, cols};
      const auto first = TransformAxis(cart[uv], dims, 0, a);
      sph[uv] = TransformAxis(first, dims, 1, b);
    }
    using WorkComplex = std::complex<Real>;
    static constexpr auto kPauliProducts = [] {
      std::array<std::array<Complex, 9>, 4> products{};
      for (int s = 0; s < 2; ++s) {
        for (int t = 0; t < 2; ++t) {
          for (int u = 0; u < 3; ++u) {
            for (int v = 0; v < 3; ++v) {
              for (int middle = 0; middle < 2; ++middle) {
                const auto a = Pauli(u, s, middle), b = Pauli(v, middle, t);
                auto& value = products[s * 2 + t][u * 3 + v];
                value = Complex(
                    value.real() + a.real() * b.real() - a.imag() * b.imag(),
                    value.imag() + a.real() * b.imag() + a.imag() * b.real());
              }
            }
          }
        }
      }
      return products;
    }();
    const auto& ua = SphericalSpinors(a.angular);
    const auto& ub = SphericalSpinors(b.angular);
    const std::array initial{a.contractions * ua.spherical,
                             b.contractions * ub.spherical, 1, 1};
    std::vector<WorkComplex> input(sph[0].size()), first,
        work(static_cast<std::size_t>(a.contractions) * ua.spinor *
             b.contractions * ub.spinor);
    // Combine derivative channels before the sparse spinor transforms.
    for (int s = 0; s < 2; ++s) {
      for (int t = 0; t < 2; ++t) {
        std::fill(input.begin(), input.end(), WorkComplex{});
        for (int uv = 0; uv < 9; ++uv) {
          const WorkComplex weight(kPauliProducts[s * 2 + t][uv]);
          if (weight == WorkComplex{}) {
            continue;
          }
          for (std::size_t pq = 0; pq < input.size(); ++pq) {
            input[pq] += weight * sph[uv][pq];
          }
        }
        auto dims = initial;
        SpinorAxis<0, true, false, Real>(input, dims, ua, s, first);
        SpinorAxis<1, false, true, Real>(first, dims, ub, t, work);
      }
    }
    if constexpr (std::is_same_v<Real, double>) {
      return work;
    }
    return std::vector<Complex>(work.begin(), work.end());
  }
}

// Relativistic two-electron operators.

enum class PairMode : std::uint8_t {
  kScalar,
  kDoubleDerivative,
  kCurrentBra,
  kCurrentKet
};

inline constexpr int kTensorIds[3][3]{{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
inline constexpr int kHermiteTileSize = 64;
struct PauliTerm {
  int cart_channel, pauli_channel;
  Complex weight;
};
inline constexpr auto kBreitTerms = []() consteval {
  std::array<std::array<PauliTerm, 81>, 2> result{};
  const auto coefficient = [](bool bra, int u, int channel,
                              int derivative) -> Complex {
    if (channel == 0) {
      {
        return derivative == u ? Complex(0, bra ? 1 : -1) : Complex(0);
      }
    }
    const int k = channel - 1;
    if (u == derivative || u == k || derivative == k) {
      return 0;
    }
    return (u + 1) % 3 == derivative ? 1 : -1;
  };
  for (int bra = 0; bra < 2; ++bra) {
    int index = 0;
    for (int u = 0; u < 3; ++u) {
      for (int v = 0; v < 3; ++v) {
        for (int p = 0; p < 4; ++p) {
          for (int q = 0; q < 4; ++q) {
            for (int x = 0; x < 3; ++x) {
              for (int y = 0; y < 3; ++y) {
                const auto a = coefficient(false, u, p, x);
                const auto b = coefficient(bra, v, q, y);
                // Scalar products also constant-evaluate with Clang/libstdc++.
                const Complex weight(a.real() * b.real() - a.imag() * b.imag(),
                                     a.real() * b.imag() + a.imag() * b.real());
                if (weight != Complex(0)) {
                  result[bra][index++] = {kTensorIds[u][v] * 9 + x * 3 + y,
                                          p * 4 + q, weight};
                }
              }
            }
          }
        }
      }
    }
    if (index != static_cast<int>(result[bra].size())) {
      throw "Invalid Breit Pauli table";
    }
  }
  return result;
}();
template <typename Real>
inline constexpr Representation CartesianPauliRepresentation(const Shell& a,
                                                             const Shell& b,
                                                             const Shell& c,
                                                             const Shell& d) {
  return kUseBlas && std::is_same_v<Real, double> &&
                 a.angular + b.angular >= 4 && c.angular + d.angular >= 4
             ? Representation::Spherical
             : Representation::Cartesian;
}
template <typename Real, bool kHalf = false>
inline bool CartPauliPreferred(const Shell& a, const Shell& b, const Shell& c,
                               const Shell& d, int channels_a, int channels_b) {
  const long double cart_ab = Components(a.angular, Representation::Cartesian) *
                              Components(b.angular, Representation::Cartesian);
  const long double cart_cd = Components(c.angular, Representation::Cartesian) *
                              Components(d.angular, Representation::Cartesian);
  const long double spin_ab =
      SpinorComponents(a.angular) * SpinorComponents(b.angular);
  const long double spin_cd =
      SpinorComponents(c.angular) * SpinorComponents(d.angular);
  const int pauli_a = channels_a == 1 ? 1 : 4;
  const int pauli_b = channels_b == 1 ? 1 : 4;
  const long double contractions = static_cast<long double>(a.contractions) *
                                   b.contractions * c.contractions *
                                   d.contractions;
  constexpr bool kDenseBlas = kUseBlas && std::is_same_v<Real, double>;
  const auto representation = CartesianPauliRepresentation<Real>(a, b, c, d);
  const long double stored_ab = Components(a.angular, representation) *
                                Components(b.angular, representation);
  const long double stored_cd = Components(c.angular, representation) *
                                Components(d.angular, representation);
  const long double batch = std::min(
      contractions,
      static_cast<long double>(std::max(
          kDenseBlas ? 4 : 1,
          static_cast<int>(pauli_a * stored_ab / (pauli_b * stored_cd)))));
  const auto extra = [](int channels) {
    return channels == 1 ? 0 : channels == 4 ? 2 : 1;
  };
  const int hab = HermiteCount(a.angular + b.angular + extra(channels_a));
  const int hcd = HermiteCount(c.angular + d.angular + extra(channels_b));
  const int tensor_batch = kDenseBlas && channels_b == 18 ? 6 : 1;
  // The implementation projects eligible pairs before storing these buffers.
  const long double workspace =
      static_cast<std::size_t>(channels_a) * channels_b * sizeof(Real) *
          stored_ab * stored_cd * contractions +
      sizeof(std::complex<Real>) *
          (4 * stored_ab * spin_ab + 4 * stored_cd * spin_cd +
           batch * (pauli_a * pauli_b * stored_ab * stored_cd +
                    pauli_b * spin_ab * stored_cd + spin_ab * spin_cd)) +
      (tensor_batch - 1) * sizeof(Real) * hcd * (hab + channels_a * stored_ab);
  if (workspace > 64u * 1024 * 1024) {
    return false;
  }
  const long double pairs_ab =
      static_cast<long double>(a.exponents.size()) * b.exponents.size();
  const long double pairs_cd =
      static_cast<long double>(c.exponents.size()) * d.exponents.size();
  const long double ctr_ab =
      static_cast<long double>(a.contractions) * b.contractions;
  const long double ctr_cd =
      static_cast<long double>(c.contractions) * d.contractions;
  const int tensors = channels_b == 18 ? 6 : 1;
  const int products = channels_a == 3 ? (tensors == 6 ? 9 : 3) : 1;
  const long double first_weight =
      kDenseBlas || pauli_b * cart_cd < 8 ? 1 : 0.25L;
  const long double cart_work =
      pairs_ab * pairs_cd * 2 * channels_a * cart_ab * hcd *
          (tensors * hab + channels_b * cart_cd) +
      ctr_ab * ctr_cd * 8 * spin_ab * pauli_b * cart_cd *
          (first_weight * pauli_a * cart_ab + spin_cd);
  // shortcut: projection weights and BLAS batch floor are calibrated on mu01;
  // recalibrate if CPUs/backends change. FLOPs miss sparse CG/panel costs.
  constexpr int kProjectionWork = kDenseBlas ? 1024 : 256;
  const auto projection_weight = [](int channels) {
    return channels == 1 ? 0.5L : channels == 4 ? 1.0L : 2.0L;
  };
  // Cartesian pair exchange keeps its full-row estimate.
  constexpr long double kLeftFraction = kHalf ? 0.5L : 1;
  const long double hermite_work =
      pairs_ab * pairs_cd * products * 4 * (kLeftFraction * ctr_ab * spin_ab) *
          hcd * (hab + 2 * ctr_cd * spin_cd) +
      kProjectionWork *
          (kLeftFraction * pairs_ab * spin_ab *
               std::max(hab, kHermiteTileSize) * projection_weight(channels_a) +
           pairs_cd * spin_cd * std::max(hcd, kHermiteTileSize) *
               projection_weight(channels_b));
  return cart_work <= hermite_work;
}

template <typename Real, bool kBreit = false>
inline std::vector<Complex> CartesianPauliTwoImpl(
    PairMode left_mode, PairMode right_mode, const Shell& a, const Shell& b,
    const Shell& c, const Shell& d, const Accuracy& accuracy,
    bool swap_pairs = false);

template <typename Real, bool kBreit = false>
inline std::vector<Complex> CartesianPauliTwo(PairMode left_mode,
                                              PairMode right_mode,
                                              const Shell& a, const Shell& b,
                                              const Shell& c, const Shell& d,
                                              const Accuracy& accuracy) {
  if constexpr (kUseBlas && std::is_same_v<Real, double>) {
    if (left_mode == right_mode && (left_mode == PairMode::kDoubleDerivative ||
                                    left_mode == PairMode::kCurrentKet)) {
      const int channels = left_mode == PairMode::kDoubleDerivative ? 4 : 3;
      const int extra = channels == 4 ? 2 : 1;
      const std::size_t left_entries =
          static_cast<std::size_t>(
              Components(a.angular, Representation::Cartesian)) *
          Components(b.angular, Representation::Cartesian) *
          HermiteCount(a.angular + b.angular + extra);
      const std::size_t right_entries =
          static_cast<std::size_t>(
              Components(c.angular, Representation::Cartesian)) *
          Components(d.angular, Representation::Cartesian) *
          HermiteCount(c.angular + d.angular + extra);
      const auto margin = channels == 4 && left_entries < 4096 ? 4u : 1u;
      // Equal derivative modes permit electron exchange without conjugation.
      // shortcut: crossover calibrated on mu01 GCC/MKL; retune for new
      // workloads.
      if (right_entries >= 4096 && right_entries > margin * left_entries &&
          CartPauliPreferred<Real>(c, d, a, b, channels,
                                   kBreit ? 18 : channels)) {
        return CartesianPauliTwoImpl<Real, kBreit>(left_mode, right_mode, c, d,
                                                   a, b, accuracy, true);
      }
    }
  }
  return CartesianPauliTwoImpl<Real, kBreit>(left_mode, right_mode, a, b, c, d,
                                             accuracy);
}

template <typename Real, bool kSpherical = false>
inline const std::array<std::vector<std::complex<Real>>, 4>& Orbital2Spinor(
    int angular) {
  using WorkComplex = std::complex<Real>;
  static const auto kTables = [] {
    std::array<std::array<std::vector<WorkComplex>, 4>, kMaxAngular + 1> all;
    for (int l = 0; l <= kMaxAngular; ++l) {
      const SpinorCoefficients coefficients(l);
      const auto& spherical = Cart2Sph<Real>(l);
      const int cart = kSpherical ? 2 * l + 1 : (l + 1) * (l + 2) / 2;
      const int spinor = coefficients.spinor;
      for (auto& matrix : all[l]) {
        matrix.resize(spinor * cart);
      }
      for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < spinor; ++i) {
          for (int x = 0; x < cart; ++x) {
            WorkComplex value = 0;
            if constexpr (kSpherical) {
              value = WorkComplex(coefficients.spin[s][x * spinor + i]);
            } else {
              for (int p = 0; p < coefficients.spherical; ++p) {
                value += Real(spherical[x * coefficients.spherical + p]) *
                         WorkComplex(coefficients.spin[s][p * spinor + i]);
              }
            }
            all[l][s][i * cart + x] = value;
            all[l][s + 2][i * cart + x] = std::conj(value);
          }
        }
      }
    }
    return all;
  }();
  return kTables[angular];
}

template <typename Real>
struct ProjectionTerm {
  int source, target;
  Real factor;
};

#if MDGINT_SIMD_WIDTH == 8
[[gnu::target("avx2,avx512f")]]
#elif MDGINT_SIMD_WIDTH == 4
[[gnu::target("avx2")]]
#endif
inline void ProjectSpinorTerms(std::span<const ProjectionTerm<double>> terms,
                               const double* spherical, double* base,
                               int span) {
  for (std::size_t i = 0; i < terms.size(); ++i) {
    const auto& term = terms[i];
    const double* source =
        spherical + static_cast<std::size_t>(term.source) * span;
    double* target = base + static_cast<std::size_t>(term.target) * span;
    for (int h = 0; h < span; ++h) {
      target[h] += term.factor * source[h];
    }
  }
}

struct SphericalSpinorTerm {
  int index{};
  Complex weight;
};

// Each spin projection couples to at most two real spherical harmonics.
inline const auto& SphericalSpinorTerms(int angular) {
  static const auto kTables = [] {
    std::array<std::array<std::array<std::array<SphericalSpinorTerm, 2>,
                                     4 * kMaxAngular + 2>,
                          2>,
               kMaxAngular + 1>
        all{};
    for (int l = 0; l <= kMaxAngular; ++l) {
      const SpinorCoefficients coefficients(l);
      for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < coefficients.spinor; ++i) {
          int count = 0;
          for (int p = 0; p < coefficients.spherical; ++p) {
            const Complex weight =
                coefficients.spin[s][p * coefficients.spinor + i];
            if (weight != Complex(0)) {
              assert(count < 2);
              all[l][s][i][count++] = {p, weight};
            }
          }
        }
      }
    }
    return all;
  }();
  return kTables[angular];
}

template <typename Real>
struct SpinorPairTransform {
  using WorkComplex = std::complex<Real>;
  bool spherical;
  int angular_a, angular_b, spin_a, spin_b, orbital_a, orbital_b;

  SpinorPairTransform(const Shell& a, const Shell& b, bool spherical = false)
      : spherical(spherical),
        angular_a(a.angular),
        angular_b(b.angular),
        spin_a(SpinorComponents(a.angular)),
        spin_b(SpinorComponents(b.angular)),
        orbital_a(spherical ? 2 * a.angular + 1
                            : Components(a.angular, Representation::Cartesian)),
        orbital_b(spherical
                      ? 2 * b.angular + 1
                      : Components(b.angular, Representation::Cartesian)) {}
  ~SpinorPairTransform() = default;
  SpinorPairTransform(const SpinorPairTransform&) = delete;
  SpinorPairTransform& operator=(const SpinorPairTransform&) = delete;
  const std::vector<WorkComplex>& Weights() const {
    if (!weights_) {
      // Cache each orbital basis separately; their Pauli weights have different
      // sizes.
      if (angular_a <= 4 && angular_b <= 4) {
        static std::array<std::once_flag, 50> flags;
        static std::array<std::vector<WorkComplex>, 50> tables;
        const int index =
            static_cast<int>(spherical) * 25 + angular_a * 5 + angular_b;
        std::call_once(flags[index], [&] { tables[index] = MakeWeights(); });
        weights_ = &tables[index];
      } else {
        owned_weights_ = MakeWeights();
        weights_ = &owned_weights_;
      }
    }
    return *weights_;
  }

  const std::array<std::vector<Real>, 2>& SphericalWeights() const {
    if (spherical_weights_[1].empty()) {
      for (int axis = 0; axis < 2; ++axis) {
        const int angular = axis == 0 ? angular_a : angular_b;
        const int cart = axis == 0 ? orbital_a : orbital_b;
        const int sph = 2 * angular + 1;
        const auto& source = Cart2Sph<Real>(angular);
        auto& target = spherical_weights_[axis];
        target.resize(sph * cart);
        for (int p = 0; p < sph; ++p) {
          for (int x = 0; x < cart; ++x) {
            target[p * cart + x] = source[x * sph + p];
          }
        }
      }
    }
    return spherical_weights_;
  }

  template <PairMode kMode>
  const std::vector<ProjectionTerm<Real>>& ProjectionTerms(bool half) const {
    if (projection_ready_ && projection_mode_ == kMode &&
        projection_half_ == half) {
      return projection_terms_;
    }
    constexpr int kChannels = kMode == PairMode::kScalar             ? 1
                              : kMode == PairMode::kDoubleDerivative ? 4
                                                                     : 3;
    constexpr int kBlocks = kChannels == 3 ? 3 : 1;
    const int spin_a = this->spin_a / (half ? 2 : 1);
    const int spin_pairs = spin_a * spin_b;
    const int sph_a = 2 * angular_a + 1, sph_b = 2 * angular_b + 1;
    const auto& ua = SphericalSpinorTerms(angular_a);
    const auto& ub = SphericalSpinorTerms(angular_b);
    std::vector<ProjectionTerm<Real>> terms;
    // Each Pauli matrix selects two spin pairs and at most four orbital pairs.
    terms.reserve(static_cast<std::size_t>(spin_pairs) * kBlocks * kChannels *
                  8);
    for (int i = 0; i < spin_a; ++i) {
      for (int j = 0; j < spin_b; ++j) {
        for (int s = 0; s < 2; ++s) {
          for (int t = 0; t < 2; ++t) {
            if constexpr (kMode == PairMode::kScalar) {
              if (s != t) {
                continue;
              }
            }
            const std::array<WorkComplex, 4> sigma{
                Real(s == t), Real(s != t),
                WorkComplex(0, s == t   ? 0
                               : s == 0 ? -1
                                        : 1),
                Real(s == t ? (s == 0 ? 1 : -1) : 0)};
            for (const auto& left :
                 ua[s][half && i >= angular_a ? i + angular_a : i]) {
              if (left.weight == Complex(0)) {
                continue;
              }
              for (const auto& right : ub[t][j]) {
                if (right.weight == Complex(0)) {
                  continue;
                }
                const WorkComplex weight = std::conj(WorkComplex(left.weight)) *
                                           WorkComplex(right.weight);
                for (int u = 0; u < kBlocks; ++u) {
                  for (int v = 0; v < kChannels; ++v) {
                    WorkComplex factor;
                    if constexpr (kMode == PairMode::kScalar) {
                      factor = weight;
                    } else if constexpr (kMode == PairMode::kDoubleDerivative) {
                      factor = weight * sigma[v];
                      if (v) {
                        factor *= WorkComplex(0, 1);
                      }
                    } else {
                      constexpr int kPhase =
                          kMode == PairMode::kCurrentBra ? 1 : -1;
                      factor =
                          weight * (u == v ? WorkComplex(0, kPhase) * sigma[0]
                                           : Real((u + 1) % 3 == v ? 1 : -1) *
                                                 sigma[4 - u - v]);
                    }
                    if (factor == WorkComplex(0)) {
                      continue;
                    }
                    assert(factor.real() == 0 || factor.imag() == 0);
                    const bool imaginary = factor.real() == 0;
                    terms.push_back(
                        {(v * sph_a + left.index) * sph_b + right.index,
                         2 * ((i * spin_b + j) * kBlocks + u) + imaginary,
                         imaginary ? factor.imag() : factor.real()});
                  }
                }
              }
            }
          }
        }
      }
    }
    projection_terms_ = std::move(terms);
    projection_mode_ = kMode;
    projection_half_ = half;
    projection_ready_ = true;
    return projection_terms_;
  }

 private:
  // Invocation-local: geometry and primitive/contraction values are never
  // cached.
  mutable std::array<std::vector<Real>, 2> spherical_weights_;
  mutable std::vector<ProjectionTerm<Real>> projection_terms_;
  mutable PairMode projection_mode_ = PairMode::kScalar;
  mutable bool projection_half_ = false, projection_ready_ = false;
  mutable std::vector<WorkComplex> owned_weights_;
  mutable const std::vector<WorkComplex>* weights_ = nullptr;

  std::vector<WorkComplex> MakeWeights() const {
    // Four Pauli channels, with each row contiguous over the orbital pair.
    std::vector<WorkComplex> weights(static_cast<std::size_t>(spin_a) * spin_b *
                                     4 * orbital_a * orbital_b);
    const auto& wa = spherical ? Orbital2Spinor<Real, true>(angular_a)
                               : Orbital2Spinor<Real>(angular_a);
    const auto& wb = spherical ? Orbital2Spinor<Real, true>(angular_b)
                               : Orbital2Spinor<Real>(angular_b);
    const int orbital_pairs = orbital_a * orbital_b;
    for (int i = 0; i < spin_a; ++i) {
      for (int j = 0; j < spin_b; ++j) {
        for (int x = 0; x < orbital_a; ++x) {
          for (int y = 0; y < orbital_b; ++y) {
            const WorkComplex aa =
                wa[2][i * orbital_a + x] * wb[0][j * orbital_b + y];
            const WorkComplex ab =
                wa[2][i * orbital_a + x] * wb[1][j * orbital_b + y];
            const WorkComplex ba =
                wa[3][i * orbital_a + x] * wb[0][j * orbital_b + y];
            const WorkComplex bb =
                wa[3][i * orbital_a + x] * wb[1][j * orbital_b + y];
            const std::size_t base =
                static_cast<std::size_t>(i * spin_b + j) * 4 * orbital_pairs +
                static_cast<std::size_t>(x) * orbital_b + y;
            weights[base] = aa + bb;
            weights[base + orbital_pairs] = ab + ba;
            weights[base + 2 * static_cast<std::size_t>(orbital_pairs)] =
                WorkComplex(0, 1) * (ba - ab);
            weights[base + 3 * static_cast<std::size_t>(orbital_pairs)] =
                aa - bb;
          }
        }
      }
    }
    return weights;
  }
};

// Factor P0 I + P1 sigma_x + P2 sigma_y + P3 sigma_z before orbital projection.
template <typename Real, bool kScalar = false>
#if defined(__GNUC__) || defined(__clang__)
// Keep the four spin blocks outside the small-quartet contraction loop.
__attribute__((noinline))
#endif
inline void ProjectPauliPair(const SpinorPairTransform<Real>& transform,
                             int cols,
                             std::span<const std::complex<Real>> input,
                             std::span<std::complex<Real>> output,
                             std::span<std::complex<Real>> scratch) {
  using WorkComplex = std::complex<Real>;
  const int orbital_a = transform.orbital_a, orbital_b = transform.orbital_b;
  const int spin_a = transform.spin_a, spin_b = transform.spin_b;
  const std::size_t plane =
      static_cast<std::size_t>(orbital_a) * orbital_b * cols;
  assert(input.size() == (kScalar ? 1 : 4) * plane &&
         output.size() == static_cast<std::size_t>(spin_a) * spin_b * cols);
  assert(scratch.size() >=
         plane + static_cast<std::size_t>(spin_a) * orbital_b * cols);
  auto spin = scratch.first(plane);
  auto first = scratch.subspan(
      plane, static_cast<std::size_t>(spin_a) * orbital_b * cols);
  const auto& wa = transform.spherical
                       ? Orbital2Spinor<Real, true>(transform.angular_a)
                       : Orbital2Spinor<Real>(transform.angular_a);
  const auto& wb = transform.spherical
                       ? Orbital2Spinor<Real, true>(transform.angular_b)
                       : Orbital2Spinor<Real>(transform.angular_b);
  for (int s = 0; s < 2; ++s) {
    for (int t = 0; t < 2; ++t) {
      if constexpr (kScalar) {
        if (s != t) {
          continue;
        }
      } else {
        const auto* low = input.data() + (s == t ? 0 : plane);
        const auto* high = input.data() + (s == t ? 3 : 2) * plane;
        const WorkComplex phase =
            s == t ? WorkComplex(s ? -1 : 1) : WorkComplex(0, s ? 1 : -1);
        for (std::size_t i = 0; i < plane; ++i) {
          spin[i] = low[i] + phase * high[i];
        }
      }
      if (!mdgint::BlasGemm(
              mdgint::BlasOperation::kNone, mdgint::BlasOperation::kNone,
              spin_a, orbital_b * cols, orbital_a, WorkComplex(1),
              wa[s + 2].data(), orbital_a, kScalar ? input.data() : spin.data(),
              orbital_b * cols, decltype(WorkComplex(1)){}, first.data(),
              orbital_b * cols)) {
        throw std::invalid_argument("mdgint BLAS dimensions");
      }
      for (int i = 0; i < spin_a; ++i) {
        if (!mdgint::BlasGemm(
                mdgint::BlasOperation::kNone, mdgint::BlasOperation::kNone,
                spin_b, cols, orbital_b, WorkComplex(1), wb[t].data(),
                orbital_b,
                first.data() + static_cast<std::size_t>(i) * orbital_b * cols,
                cols, WorkComplex(s || t ? 1 : 0),
                output.data() + static_cast<std::size_t>(i) * spin_b * cols,
                cols)) {
          throw std::invalid_argument("mdgint BLAS dimensions");
        }
      }
    }
  }
}

template <PairMode kMode, typename Real>
inline void CartesianOperatorAxesInto(const Pair<Real>& pair, const Shell& a,
                                      int ia, const Shell& b, int ib,
                                      std::span<const std::span<Real>> axes) {
  static_assert(kMode != PairMode::kScalar);
  constexpr bool kBoth = kMode == PairMode::kDoubleDerivative;
  constexpr bool kBra = kMode == PairMode::kCurrentBra;
  assert(axes.size() == 9);
  const std::span<const std::span<Real>> da(axes.data(), 3),
      db(axes.data() + 3, 3), dab(axes.data() + 6, 3);
  for (int axis = 0; axis < 3; ++axis) {
    if (kBoth || kBra) {
      assert(da[axis].size() ==
             static_cast<std::size_t>((a.angular + 1) * (b.angular + 1) *
                                      pair.width));
    }
    if (kBoth || !kBra) {
      assert(db[axis].size() ==
             static_cast<std::size_t>((a.angular + 1) * (b.angular + 1) *
                                      pair.width));
    }
    if (kBoth) {
      assert(dab[axis].size() ==
             static_cast<std::size_t>((a.angular + 1) * (b.angular + 1) *
                                      pair.width));
    }
    // Pair axis rows are zero-padded to pair.width.
    const auto e = [&](int i, int j, int t) -> Real {
      if (i < 0 || j < 0) {
        return 0;
      }
      return pair.axis[axis][(i * (pair.right + 1) + j) * pair.width + t];
    };
    const Real alpha = a.exponents[ia], beta = b.exponents[ib];
    for (int i = 0; i <= a.angular; ++i) {
      for (int j = 0; j <= b.angular; ++j) {
        for (int t = 0; t < pair.width; ++t) {
          const int index = (i * (b.angular + 1) + j) * pair.width + t;
          if (kBoth || kBra) {
            da[axis][index] = i * e(i - 1, j, t) - 2 * alpha * e(i + 1, j, t);
          }
          if (kBoth || !kBra) {
            db[axis][index] = j * e(i, j - 1, t) - 2 * beta * e(i, j + 1, t);
          }
          if (kBoth) {
            dab[axis][index] = i * j * e(i - 1, j - 1, t) -
                               2 * alpha * j * e(i + 1, j - 1, t) -
                               2 * beta * i * e(i - 1, j + 1, t) +
                               4 * alpha * beta * e(i + 1, j + 1, t);
          }
        }
      }
    }
  }
}

template <PairMode kMode, typename Real>
inline std::array<std::vector<Real>, 9> CartesianOperatorAxes(
    const Pair<Real>& pair, const Shell& a, int ia, const Shell& b, int ib) {
  static_assert(kMode != PairMode::kScalar);
  std::array<std::vector<Real>, 9> axes;
  std::array<std::span<Real>, 9> views;
  const auto size =
      static_cast<std::size_t>(a.angular + 1) * (b.angular + 1) * pair.width;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if constexpr (kMode == PairMode::kDoubleDerivative ||
                  kMode == PairMode::kCurrentBra) {
      axes[axis].resize(size);
    }
    if constexpr (kMode == PairMode::kDoubleDerivative ||
                  kMode == PairMode::kCurrentKet) {
      axes[axis + 3].resize(size);
    }
    if constexpr (kMode == PairMode::kDoubleDerivative) {
      axes[axis + 6].resize(size);
    }
  }
  for (std::size_t i = 0; i < axes.size(); ++i) {
    views[i] = axes[i];
  }
  CartesianOperatorAxesInto<kMode>(pair, a, ia, b, ib,
                                   std::span<const std::span<Real>>(views));
  return axes;
}

template <PairMode kMode, bool kClear = true, typename Real>
inline void CartesianOperatorHermiteInto(
    const Pair<Real>& pair, const Shell& a, const Shell& b,
    std::span<const Powers> hermite,
    std::span<const std::span<const Real>> axes, std::span<Real> result) {
  static_assert(kMode != PairMode::kScalar);
  const auto ac = PowersFor(a.angular, true), bc = PowersFor(b.angular, true);
  const int cart_pairs = static_cast<int>(ac.size() * bc.size());
  const int count = static_cast<int>(hermite.size());
  constexpr bool kBoth = kMode == PairMode::kDoubleDerivative;
  constexpr bool kBra = kMode == PairMode::kCurrentBra;
  // Only exact zero shifts justify parity; a weighted center can differ by an
  // ulp.
  const bool coincident =
      a.angular + b.angular >= 4 && a.center == b.center &&
      std::equal(pair.center.begin(), pair.center.end(), a.center.begin());
  assert(result.size() ==
         static_cast<std::size_t>(kBoth ? 4 : 3) * cart_pairs * count);
  // Sparse paths leave unsupported powers untouched; owning wrappers prezero.
  if constexpr (kClear) {
    std::fill(result.begin(), result.end(), Real(0));
  }
  assert(axes.size() == 9);
  // Differentiate the one-dimensional E tables once, then form their
  // products.
  for (int i = 0; i < static_cast<int>(ac.size()); ++i) {
    for (int j = 0; j < static_cast<int>(bc.size()); ++j) {
      const int row = i * static_cast<int>(bc.size()) + j;
      std::array<const Real*, 3> e_rows, left_rows, right_rows, diagonal_rows;
      for (int u = 0; u < 3; ++u) {
        const int p = ac[i][u], q = bc[j][u];
        e_rows[u] =
            pair.axis[u].data() + (p * (pair.right + 1) + q) * pair.width;
        const int index = (p * (b.angular + 1) + q) * pair.width;
        if constexpr (kBoth || kBra) {
          left_rows[u] = axes[u].data() + index;
        }
        if constexpr (kBoth || !kBra) {
          right_rows[u] = axes[3 + u].data() + index;
        }
        if constexpr (kBoth) {
          diagonal_rows[u] = axes[6 + u].data() + index;
        }
      }
      const auto form = [&]<int kChannel = -1>(int h, const Powers& power) {
        Real e[3], left[3]{}, right[3]{}, diagonal[3]{};
        for (int u = 0; u < 3; ++u) {
          const int t = power[u];
          e[u] = e_rows[u][t];
          if (kBoth || kBra) {
            left[u] = left_rows[u][t];
          }
          if (kBoth || !kBra) {
            right[u] = right_rows[u][t];
          }
          if (kBoth) {
            diagonal[u] = diagonal_rows[u][t];
          }
        }
        if constexpr (kBoth) {
          if constexpr (kChannel <= 0) {
            result[static_cast<std::size_t>(row) * count + h] =
                diagonal[0] * e[1] * e[2] + e[0] * diagonal[1] * e[2] +
                e[0] * e[1] * diagonal[2];
          }
          if constexpr (kChannel < 0 || kChannel == 1) {
            result[(static_cast<std::size_t>(cart_pairs) + row) * count + h] =
                e[0] * (left[1] * right[2] - right[1] * left[2]);
          }
          if constexpr (kChannel < 0 || kChannel == 2) {
            result[(static_cast<std::size_t>(2 * cart_pairs) + row) * count +
                   h] = e[1] * (right[0] * left[2] - left[0] * right[2]);
          }
          if constexpr (kChannel < 0 || kChannel == 3) {
            result[(static_cast<std::size_t>(3 * cart_pairs) + row) * count +
                   h] = e[2] * (left[0] * right[1] - right[0] * left[1]);
          }
        } else {
          const Real* derivative = kBra ? left : right;
          for (int u = 0; u < 3; ++u) {
            if (kChannel < 0 || kChannel == u) {
              result[(static_cast<std::size_t>(u) * cart_pairs + row) * count +
                     h] = derivative[u] * e[(u + 1) % 3] * e[(u + 2) % 3];
            }
          }
        }
      };
      constexpr int kExtra = kBoth ? 2 : 1;
      // Sparse indexing repays its cost only for larger complete pair blocks.
      if (a.angular + b.angular >= 6 &&
          count == HermiteCount(a.angular + b.angular + kExtra)) {
        const int dx = ac[i][0] + bc[j][0];
        const int dy = ac[i][1] + bc[j][1];
        const int dz = ac[i][2] + bc[j][2];
        // Derivatives flip their axis parity and add at most kExtra powers.
        const auto visit = [&]<int kStride, int kChannel = -1>() {
          constexpr Powers kOdd =
              kBoth ? Powers{kChannel == 2 || kChannel == 3,
                             kChannel == 1 || kChannel == 3,
                             kChannel == 1 || kChannel == 2}
                    : Powers{kChannel == 0, kChannel == 1, kChannel == 2};
          constexpr bool kUnion = kChannel < 0 || (kBoth && kChannel == 0);
          for (int x = kStride == 1 ? 0 : (dx + kOdd[0]) & 1;
               x <= dx + (kUnion ? kExtra : kOdd[0]); x += kStride) {
            for (int y = kStride == 1 ? 0 : (dy + kOdd[1]) & 1;
                 y <= dy + (kUnion ? kExtra - std::max(0, x - dx) : kOdd[1]);
                 y += kStride) {
              const int start = kStride == 1 ? 0 : (dz + kOdd[2]) & 1;
              const int degree = x + y + start, yz = y + start;
              int h = HermiteCount(degree - 1) + yz * (yz + 1) / 2 + start;
              int step = (degree + 1) * (degree + 2) / 2 + yz + 2;
              int second = degree + 3;
              if constexpr (kStride == 2) {
                step = 2 * step + second;
                second = 4 * (second + 1);
              }
              for (int z = start;
                   z <= dz + (kUnion ? kExtra - std::max(0, x - dx) -
                                           std::max(0, y - dy)
                                     : kOdd[2]);
                   z += kStride) {
                form.template operator()<kChannel>(h, {x, y, z});
                h += step;
                step += second;
                second += kStride * kStride * kStride;
              }
            }
          }
        };
        if (coincident) {
          visit.template operator()<2, 0>();
          visit.template operator()<2, 1>();
          visit.template operator()<2, 2>();
          if constexpr (kBoth) {
            visit.template operator()<2, 3>();
          }
        } else {
          visit.template operator()<1>();
        }
      } else if (coincident) {
        for (int h = 0; h < count;) {
          const auto& power = hermite[h];
          const int degree = power[0] + power[1] + power[2];
          const int yz = power[1] + power[2];
          const int end = std::min(count, h + (degree + 1) * (degree + 2) / 2 -
                                              yz * (yz + 1) / 2 - power[2]);
          if ((degree + a.angular + b.angular + kExtra) % 2 == 0) {
            for (; h < end; ++h) {
              form(h, hermite[h]);
            }
          } else {
            h = end;
          }
        }
      } else {
        for (int h = 0; h < count; ++h) {
          form(h, hermite[h]);
        }
      }
    }
  }
}

template <PairMode kMode, typename Real>
inline std::vector<Real> CartesianOperatorHermite(
    const Pair<Real>& pair, const Shell& a, const Shell& b,
    std::span<const Powers> hermite, std::span<const std::vector<Real>> axes) {
  constexpr int kChannels = kMode == PairMode::kDoubleDerivative ? 4 : 3;
  std::vector<Real> result(static_cast<std::size_t>(kChannels) *
                           PowersFor(a.angular, true).size() *
                           PowersFor(b.angular, true).size() * hermite.size());
  std::array<std::span<const Real>, 9> views;
  assert(axes.size() == views.size());
  for (std::size_t i = 0; i < views.size(); ++i) {
    views[i] = axes[i];
  }
  CartesianOperatorHermiteInto<kMode, false>(
      pair, a, b, hermite, std::span<const std::span<const Real>>(views),
      std::span<Real>(result));
  return result;
}

template <typename Real>
inline std::vector<Real> CartesianOperatorHermite(
    const Pair<Real>& pair, const Shell& a, int ia, const Shell& b, int ib,
    PairMode mode, std::span<const Powers> hermite) {
  if (mode == PairMode::kScalar) {
    return pair.matrix;
  }
  const auto evaluate = [&]<PairMode kMode>() {
    const auto axes = CartesianOperatorAxes<kMode>(pair, a, ia, b, ib);
    return CartesianOperatorHermite<kMode>(
        pair, a, b, hermite, std::span<const std::vector<Real>>(axes));
  };
  if (mode == PairMode::kDoubleDerivative) {
    return evaluate.template operator()<PairMode::kDoubleDerivative>();
  }
  if (mode == PairMode::kCurrentBra) {
    return evaluate.template operator()<PairMode::kCurrentBra>();
  }
  assert(mode == PairMode::kCurrentKet);
  return evaluate.template operator()<PairMode::kCurrentKet>();
}

template <typename Real>
inline std::array<std::vector<std::complex<Real>>, 3> SpinorPairHermite(
    const Pair<Real>& pair, const Shell& a, int ia, const Shell& b, int ib,
    const SpinorPairTransform<Real>& transform, PairMode mode,
    std::span<const Powers> hermite, bool half = false) {
  // Canonical Kramers rows pack [real | imaginary] for both real GEMMs.
  // Share scratch across modes; returned pair blocks own their storage.
  static thread_local std::unique_ptr<Real[]> work;
  static thread_local std::size_t capacity = 0;
  const auto evaluate = [&]<PairMode kMode>() {
    using WorkComplex = std::complex<Real>;
    constexpr int kChannels = kMode == PairMode::kScalar             ? 1
                              : kMode == PairMode::kDoubleDerivative ? 4
                                                                     : 3;
    constexpr int kBlocks = kChannels == 3 ? 3 : 1;
    const int cart_a = transform.orbital_a, cart_b = transform.orbital_b;
    const int cart_pairs = cart_a * cart_b;
    const int spin_a = transform.spin_a / (half ? 2 : 1);
    const int spin_pairs = spin_a * transform.spin_b;
    const int sph_a = 2 * a.angular + 1, sph_b = 2 * b.angular + 1;
    const int hcount = static_cast<int>(hermite.size());
    const int rows = a.contractions * spin_a;
    const int cols = b.contractions * transform.spin_b;
    const auto& weights = transform.SphericalWeights();
    const auto& wa = weights[0];
    const auto& wb = weights[1];
    std::array<std::vector<WorkComplex>, 3> output;
    for (int u = 0; u < kBlocks; ++u) {
      output[u].resize(static_cast<std::size_t>(rows) * cols * hcount);
    }
    const int maximum_span = std::min(kHermiteTileSize, hcount);
    constexpr std::size_t kAlignment =
        sizeof(Real) == alignof(Real) && 64 % sizeof(Real) == 0 ? 64
                                                                : alignof(Real);
    constexpr std::size_t kPadding =
        (kAlignment + sizeof(Real) - 1) / sizeof(Real);
    const std::size_t intermediate_size =
        static_cast<std::size_t>(sph_a) * cart_b * maximum_span;
    const std::size_t projected_size =
        static_cast<std::size_t>(sph_a) * sph_b * maximum_span;
    const std::size_t base_size =
        2 * static_cast<std::size_t>(spin_pairs) * kBlocks * maximum_span;
    const std::size_t size =
        2 * intermediate_size + (1 + kChannels) * projected_size + base_size;
    if (capacity < size + kPadding) {
      work = std::make_unique_for_overwrite<Real[]>(size + kPadding);
      capacity = size + kPadding;
    }
    void* storage = work.get();
    std::size_t bytes = capacity * sizeof(Real);
    auto* data = static_cast<Real*>(
        std::align(kAlignment, size * sizeof(Real), storage, bytes));
    assert(data);
    std::span<Real> scratch(data, size);
    auto intermediate = scratch.first(intermediate_size);
    auto packed = scratch.subspan(intermediate_size, intermediate_size);
    auto projected = scratch.subspan(2 * intermediate_size, projected_size);
    auto spherical = scratch.subspan(2 * intermediate_size + projected_size,
                                     kChannels * projected_size);
    // Pure-phase CG terms update one contiguous real/imaginary plane each.
    auto base = scratch.last(base_size);
    const auto& terms = transform.template ProjectionTerms<kMode>(half);
    const auto derivative_axes = [&] {
      if constexpr (kMode == PairMode::kScalar) {
        return std::array<std::vector<Real>, 9>{};
      } else {
        return CartesianOperatorAxes<kMode>(pair, a, ia, b, ib);
      }
    }();
    for (int start = 0; start < hcount; start += kHermiteTileSize) {
      const int span = std::min(kHermiteTileSize, hcount - start);
      std::vector<Real> coefficients;
      if constexpr (kMode == PairMode::kScalar) {
        coefficients.resize(static_cast<std::size_t>(cart_pairs) * span);
        for (int cart = 0; cart < cart_pairs; ++cart) {
          std::copy_n(
              pair.matrix.data() + static_cast<std::size_t>(cart) * hcount +
                  start,
              span,
              coefficients.data() + static_cast<std::size_t>(cart) * span);
        }
      } else {
        coefficients = CartesianOperatorHermite<kMode>(
            pair, a, b, hermite.subspan(start, span),
            std::span<const std::vector<Real>>(derivative_axes));
      }
      // Compress real orbital coefficients before the sparse CG assembly.
      for (int v = 0; v < kChannels; ++v) {
        if (!mdgint::BlasGemm(
                mdgint::BlasOperation::kNone, mdgint::BlasOperation::kNone,
                sph_a, cart_b * span, cart_a, Real(1), wa.data(), cart_a,
                coefficients.data() +
                    static_cast<std::size_t>(v) * cart_pairs * span,
                cart_b * span, decltype(Real(1)){}, intermediate.data(),
                cart_b * span)) {
          throw std::invalid_argument("mdgint BLAS dimensions");
        }
        for (int p = 0; p < sph_a; ++p) {
          for (int h = 0; h < span; ++h) {
            for (int y = 0; y < cart_b; ++y) {
              packed[(static_cast<std::size_t>(p) * span + h) * cart_b + y] =
                  intermediate[(static_cast<std::size_t>(p) * cart_b + y) *
                                   span +
                               h];
            }
          }
        }
        if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                              mdgint::BlasOperation::kTranspose, sph_a * span,
                              sph_b, cart_b, Real(1), packed.data(), cart_b,
                              wb.data(), cart_b, decltype(Real(1)){},
                              projected.data(), sph_b)) {
          throw std::invalid_argument("mdgint BLAS dimensions");
        }
        for (int p = 0; p < sph_a; ++p) {
          for (int q = 0; q < sph_b; ++q) {
            for (int h = 0; h < span; ++h) {
              spherical[((static_cast<std::size_t>(v) * sph_a + p) * sph_b +
                         q) *
                            span +
                        h] =
                  projected[(static_cast<std::size_t>(p) * span + h) * sph_b +
                            q];
            }
          }
        }
      }
      std::fill_n(base.data(),
                  2 * static_cast<std::size_t>(spin_pairs) * kBlocks * span,
                  Real{});
      if constexpr (std::is_same_v<Real, double>) {
        ProjectSpinorTerms(terms, spherical.data(), base.data(), span);
      } else {
        for (const auto& term : terms) {
          const Real* source =
              spherical.data() + static_cast<std::size_t>(term.source) * span;
          Real* target =
              base.data() + static_cast<std::size_t>(term.target) * span;
          for (int h = 0; h < span; ++h) {
            target[h] += term.factor * source[h];
          }
        }
      }
      for (int ca = 0; ca < a.contractions; ++ca) {
        for (int cb = 0; cb < b.contractions; ++cb) {
          const Real scale =
              Real(a.coefficients[ca * a.exponents.size() + ia]) *
              Real(b.coefficients[cb * b.exponents.size() + ib]);
          if (scale == 0) {
            continue;
          }
          for (int i = 0; i < spin_a; ++i) {
            for (int j = 0; j < transform.spin_b; ++j) {
              const int row =
                  (ca * spin_a + i) * cols + cb * transform.spin_b + j;
              for (int u = 0; u < kBlocks; ++u) {
                const Real* Components =
                    base.data() +
                    2 *
                        (static_cast<std::size_t>(i * transform.spin_b + j) *
                             kBlocks +
                         u) *
                        span;
                if (half) {
                  // Emit contiguous real/imaginary rows for both real GEMMs.
                  Real* target = reinterpret_cast<Real*>(
                      output[u].data() +
                      static_cast<std::size_t>(row) * hcount);
                  for (int h = 0; h < span; ++h) {
                    target[start + h] = scale * Components[h];
                    target[hcount + start + h] = scale * Components[span + h];
                  }
                } else if constexpr (kUseBlas) {
                  for (int h = 0; h < span; ++h) {
                    output[u][static_cast<std::size_t>(row) * hcount + start +
                              h] = scale * WorkComplex(Components[h],
                                                       Components[span + h]);
                  }
                } else {
                  // C++20 permits scalar access; avoid a temporary complex
                  // product.
                  Real* target = reinterpret_cast<Real*>(
                      output[u].data() +
                      static_cast<std::size_t>(row) * hcount + start);
                  for (int h = 0; h < span; ++h) {
                    target[2 * static_cast<std::size_t>(h)] =
                        scale * Components[h];
                    target[2 * static_cast<std::size_t>(h) + 1] =
                        scale * Components[span + h];
                  }
                }
              }
            }
          }
        }
      }
    }
    return output;
  };
  if (mode == PairMode::kScalar) {
    return evaluate.template operator()<PairMode::kScalar>();
  }
  if (mode == PairMode::kDoubleDerivative) {
    return evaluate.template operator()<PairMode::kDoubleDerivative>();
  }
  if (mode == PairMode::kCurrentBra) {
    return evaluate.template operator()<PairMode::kCurrentBra>();
  }
  assert(mode == PairMode::kCurrentKet);
  return evaluate.template operator()<PairMode::kCurrentKet>();
}

struct KramersRow {
  int source, partner, phase;
};

inline std::vector<KramersRow> KramersPairRows(const Shell& a, const Shell& b,
                                               bool half) {
  const int na = SpinorComponents(a.angular), nb = SpinorComponents(b.angular);
  const int cols = b.contractions * nb;
  std::vector<KramersRow> rows;
  // Real AO/RKB phases: T U_i = (-1)^(l+i) U_partner, in both j branches.
  rows.reserve(static_cast<std::size_t>(a.contractions) * na * cols /
               (half ? 2 : 1));
  for (int ca = 0; ca < a.contractions; ++ca) {
    for (int i = 0; i < na; ++i) {
      if (half && i >= a.angular && (i < 2 * a.angular || i > 3 * a.angular)) {
        continue;
      }
      const int partner_i =
          (i < 2 * a.angular ? 2 * a.angular - 1 : 6 * a.angular + 1) - i;
      for (int cb = 0; cb < b.contractions; ++cb) {
        for (int j = 0; j < nb; ++j) {
          const int partner_j =
              (j < 2 * b.angular ? 2 * b.angular - 1 : 6 * b.angular + 1) - j;
          rows.push_back({(ca * na + i) * cols + cb * nb + j,
                          (ca * na + partner_i) * cols + cb * nb + partner_j,
                          (a.angular + b.angular + i + j) % 2 ? -1 : 1});
        }
      }
    }
  }
  return rows;
}

inline void RecoverKramers(std::span<Complex> result,
                           std::span<const KramersRow> left_rows,
                           std::span<const KramersRow> right_rows) {
  const int pab = static_cast<int>(left_rows.size());
  const int pcd = static_cast<int>(right_rows.size());
  assert(result.size() == 2 * static_cast<std::size_t>(pab) * pcd);
  // Expand backwards before filling disjoint partners; no second full tensor.
  for (int i = pab; i-- > 0;) {
    if (left_rows[i].source != i) {
      std::copy_n(
          result.data() + static_cast<std::size_t>(i) * pcd, pcd,
          result.data() + static_cast<std::size_t>(left_rows[i].source) * pcd);
    }
  }
  // Both Coulomb and two-current operators are even under time reversal.
  for (const auto& left : left_rows) {
    for (int j = 0; j < pcd; ++j) {
      const auto& right = right_rows[j];
      result[static_cast<std::size_t>(left.partner) * pcd + right.partner] =
          static_cast<double>(left.phase * right.phase) *
          std::conj(result[static_cast<std::size_t>(left.source) * pcd + j]);
    }
  }
}

inline void RecoverKramersProducts(std::span<Complex> result,
                                   std::span<const KramersRow> left_rows,
                                   std::span<const KramersRow> right_rows,
                                   std::span<const KramersRow> half_right,
                                   int parity, std::span<double> row) {
  const int pab = static_cast<int>(left_rows.size());
  const int pcd = static_cast<int>(half_right.size());
  assert(right_rows.size() == 2 * half_right.size() &&
         result.size() == 4 * static_cast<std::size_t>(pab) * pcd &&
         row.size() >= 4 * static_cast<std::size_t>(pcd));
  const double* packed = reinterpret_cast<const double*>(result.data());
  for (int i = 0; i < pab; ++i) {
    std::copy_n(packed + static_cast<std::size_t>(i) * 4 * pcd, 4 * pcd,
                row.data());
    for (int j = 0; j < pcd; ++j) {
      const double aa = row[2 * static_cast<std::size_t>(j)],
                   ab = row[2 * static_cast<std::size_t>(j) + 1];
      const double ba = row[2 * static_cast<std::size_t>(pcd) +
                            2 * static_cast<std::size_t>(j)],
                   bb = row[2 * static_cast<std::size_t>(pcd) +
                            2 * static_cast<std::size_t>(j) + 1];
      result[static_cast<std::size_t>(i) * 2 * pcd + half_right[j].source] =
          Complex(aa - bb, ab + ba);
      result[static_cast<std::size_t>(i) * 2 * pcd + half_right[j].partner] =
          static_cast<double>(parity * half_right[j].phase) *
          Complex(aa + bb, ba - ab);
    }
  }
  RecoverKramers(result, left_rows, right_rows);
}

template <typename Real>
inline std::vector<std::complex<Real>> SpinorHermite(
    const Pair<Real>& pair, const Shell& a, int ia, const Shell& b, int ib,
    const SpinorPairTransform<Real>& transform, bool derivatives,
    std::span<const Powers> hermite, bool half = false) {
  auto blocks = SpinorPairHermite(
      pair, a, ia, b, ib, transform,
      derivatives ? PairMode::kDoubleDerivative : PairMode::kScalar, hermite,
      half);
  return std::move(blocks[0]);
}

template <typename Real>
inline std::vector<Complex> SmallTwoImpl(Operator op, const Shell& a,
                                         const Shell& b, const Shell& c,
                                         const Shell& d,
                                         const Accuracy& accuracy) {
  using WorkComplex = std::complex<Real>;
  constexpr bool kHalf = kUseBlas && std::is_same_v<Real, double>;
  const bool right_derivatives = op == Operator::CoulombSSSS;
  if (CartPauliPreferred<Real>(a, b, c, d, 4, right_derivatives ? 4 : 1)) {
    return CartesianPauliTwo<Real>(
        PairMode::kDoubleDerivative,
        right_derivatives ? PairMode::kDoubleDerivative : PairMode::kScalar, a,
        b, c, d, accuracy);
  }
  const auto ab_h = PowersFor(a.angular + b.angular + 2, false);
  const auto cd_h =
      PowersFor(c.angular + d.angular + (right_derivatives ? 2 : 0), false);
  const int hab = static_cast<int>(ab_h.size());
  const int hcd = static_cast<int>(cd_h.size());
  const int pab = a.contractions * SpinorComponents(a.angular) *
                  b.contractions * SpinorComponents(b.angular) /
                  (kHalf ? 2 : 1);
  const int pcd = c.contractions * SpinorComponents(c.angular) *
                  d.contractions * SpinorComponents(d.angular) /
                  (kHalf ? 2 : 1);
  const SpinorPairTransform<Real> left_transform(a, b), right_transform(c, d);
  const auto left_rows =
      kHalf ? KramersPairRows(a, b, true) : std::vector<KramersRow>{};
  const auto right_rows =
      kHalf ? KramersPairRows(c, d, false) : std::vector<KramersRow>{};
  const auto half_right =
      kHalf ? KramersPairRows(c, d, true) : std::vector<KramersRow>{};
  std::vector<WorkComplex> result(static_cast<std::size_t>(pab) * pcd *
                                  (kHalf ? 4 : 1));
  std::vector<Real> rmatrix(static_cast<std::size_t>(hab) * hcd);
  std::vector<WorkComplex> intermediate(static_cast<std::size_t>(pab) * hcd);
  const auto row_size = 4 * static_cast<std::size_t>(pcd);
  auto row = kHalf ? std::make_unique_for_overwrite<Real[]>(row_size)
                   : std::unique_ptr<Real[]>{};
  RTable<Real> rtable(a.angular + b.angular + c.angular + d.angular +
                      (right_derivatives ? 4 : 2));
  struct CachedPair {
    Real exponent, amplitude;
    std::array<Real, 3> shift;
    std::vector<WorkComplex> coefficients;
  };
  const auto make_right = [&](int ic, int id) {
    const Pair<Real> pair(c, ic, d, id, right_derivatives ? 1 : 0,
                          right_derivatives ? 1 : 0);
    return CachedPair{pair.exponent, pair.amplitude, PairShift(pair, c, d, id),
                      SpinorHermite(pair, c, ic, d, id, right_transform,
                                    right_derivatives, cd_h, kHalf)};
  };
  const std::size_t right_pairs = c.exponents.size() * d.exponents.size();
  const long double right_bytes =
      static_cast<long double>(pcd) * hcd * sizeof(WorkComplex) +
      sizeof(CachedPair);
  const auto bounded_pairs = std::min(
      right_pairs, static_cast<std::size_t>(kPairCacheLimit / right_bytes));
  // A single left pair has no cross-pair reuse to repay panel storage.
  const bool single_left = a.exponents.size() == 1 && b.exponents.size() == 1;
  const auto right_capacity = single_left && bounded_pairs != right_pairs
                                  ? std::size_t{0}
                                  : bounded_pairs;
  std::vector<CachedPair> right_cache;
  right_cache.reserve(right_capacity);
  const bool reuse_left = right_derivatives && right_capacity != 0 &&
                          right_capacity == right_pairs && SameShell(a, c) &&
                          SameShell(b, d);
  // Full-cache order is unchanged; partial panels never alias the left cache.
  const auto panel_size = right_capacity == 0 ? right_pairs : right_capacity;
  for (std::size_t panel_begin = 0; panel_begin < right_pairs;
       panel_begin += std::min(panel_size, right_pairs - panel_begin)) {
    const auto panel_end =
        panel_begin + std::min(panel_size, right_pairs - panel_begin);
    right_cache.clear();
    if (right_capacity != 0) {
      for (auto pair_index = panel_begin; pair_index < panel_end;
           ++pair_index) {
        right_cache.push_back(make_right(pair_index / d.exponents.size(),
                                         pair_index % d.exponents.size()));
      }
    }
    for (int ia = 0; ia < static_cast<int>(a.exponents.size()); ++ia) {
      for (int ib = 0; ib < static_cast<int>(b.exponents.size()); ++ib) {
        const Pair<Real> left(a, ia, b, ib, 1, 1);
        const auto left_shift = PairShift(left, a, b, ib);
        auto local_left =
            reuse_left ? std::vector<WorkComplex>{}
                       : SpinorHermite(left, a, ia, b, ib, left_transform, true,
                                       ab_h, kHalf);
        const auto& left_e =
            reuse_left ? right_cache[ia * b.exponents.size() + ib].coefficients
                       : local_left;
        for (auto pair_index = panel_begin; pair_index < panel_end;
             ++pair_index) {
          const int ic = static_cast<int>(pair_index / d.exponents.size());
          const int id = static_cast<int>(pair_index % d.exponents.size());
          CachedPair local_right{};
          if (right_cache.empty()) {
            local_right = make_right(ic, id);
          }
          const auto& right = right_cache.empty()
                                  ? local_right
                                  : right_cache[pair_index - panel_begin];
          const auto& right_e = right.coefficients;
          const Real rho =
              left.exponent * right.exponent / (left.exponent + right.exponent);
          const auto& right_shift = right.shift;
          std::array<Real, 3> delta{};
          for (int axis = 0; axis < 3; ++axis) {
            delta[axis] = (Real(a.center[axis]) - Real(c.center[axis])) +
                          (left_shift[axis] - right_shift[axis]);
          }
          rtable.template Reset<true>(rho, delta, accuracy.boys_tolerance);
          const Real prefactor = Real(2) *
                                 std::pow(std::numbers::pi_v<Real>, Real(2.5)) *
                                 left.amplitude * right.amplitude /
                                 (left.exponent * right.exponent *
                                  std::sqrt(left.exponent + right.exponent));
          rtable.Expand(rmatrix, a.angular + b.angular + 2,
                        c.angular + d.angular + (right_derivatives ? 2 : 0),
                        prefactor);
          if constexpr (kHalf) {
            // Each real/imaginary row is contiguous for the SIMD GEMMs.
            if (!mdgint::BlasGemm(
                    mdgint::BlasOperation::kNone, mdgint::BlasOperation::kNone,
                    2 * pab, hcd, hab, Real(1),
                    reinterpret_cast<const Real*>(left_e.data()), hab,
                    rmatrix.data(), hcd, decltype(Real(1)){},
                    reinterpret_cast<Real*>(intermediate.data()), hcd)) {
              throw std::invalid_argument("mdgint BLAS dimensions");
            }
            if (!mdgint::BlasGemm(
                    mdgint::BlasOperation::kNone,
                    mdgint::BlasOperation::kTranspose, 2 * pab, 2 * pcd, hcd,
                    Real(1), reinterpret_cast<const Real*>(intermediate.data()),
                    hcd, reinterpret_cast<const Real*>(right_e.data()), hcd,
                    Real(1), reinterpret_cast<Real*>(result.data()), 2 * pcd)) {
              throw std::invalid_argument("mdgint BLAS dimensions");
            }
          } else {
            ContractHermite<Real, Real>(left_e, rmatrix, right_e, pab, hab, hcd,
                                        pcd, intermediate, result, true);
          }
        }
      }
    }
  }
  if constexpr (kHalf) {
    RecoverKramersProducts(result, left_rows, right_rows, half_right, 1,
                           {row.get(), row_size});
    return result;
  }
  std::vector<Complex> output(result.size());
  for (std::size_t i = 0; i < result.size(); ++i) {
    output[i] = Complex(static_cast<double>(result[i].real()),
                        static_cast<double>(result[i].imag()));
  }
  return output;
}

template <typename Real>
inline std::array<std::vector<std::complex<Real>>, 3> SpinorCurrentHermite(
    const Pair<Real>& pair, const Shell& a, int ia, const Shell& b, int ib,
    const SpinorPairTransform<Real>& transform, bool derivative_on_bra,
    std::span<const Powers> hermite, bool half = false) {
  return SpinorPairHermite(
      pair, a, ia, b, ib, transform,
      derivative_on_bra ? PairMode::kCurrentBra : PairMode::kCurrentKet,
      hermite, half);
}

template <typename Real, typename Storage>
#if defined(__GNUC__)
__attribute__((noinline))
#endif
inline Real TensorR(RTable<Real, Storage>& table, const Powers& order, auto u,
                    auto v, const std::array<Real, 3>& delta, Real rho) {
  const auto r = [&](Powers p, int n) -> Real {
    if (p[0] < 0 || p[1] < 0 || p[2] < 0) {
      return 0;
    }
    return table.Get(p[0], p[1], p[2], n);
  };
  Real value = (u == v ? -r(order, 1) / (2 * rho) : Real(0));
  // r_u r_v/r^3 = delta_uv/r - d_u d_v r; differentiate the base tensor.
  Real second = delta[u] * delta[v] * (-r(order, 1) - r(order, 2) / (2 * rho));
  Powers lower = order;
  --lower[u];
  second += order[u] * delta[v] * (-r(lower, 1) - r(lower, 2) / (2 * rho));
  lower = order;
  --lower[v];
  second += order[v] * delta[u] * (-r(lower, 1) - r(lower, 2) / (2 * rho));
  lower = order;
  --lower[u];
  --lower[v];
  const int multiplier =
      u == v ? order[u] * (order[u] - 1) : order[u] * order[v];
  if (multiplier) {
    second += multiplier * (-r(lower, 1) - r(lower, 2) / (2 * rho));
  }
  return value + second;
}

template <typename Real, bool kBreit>
inline std::vector<Complex> CartesianPauliTwoImpl(
    PairMode left_mode, PairMode right_mode, const Shell& a, const Shell& b,
    const Shell& c, const Shell& d, const Accuracy& accuracy, bool swap_pairs) {
  using WorkComplex = std::complex<Real>;
  const auto representation = CartesianPauliRepresentation<Real>(a, b, c, d);
  const bool spherical = representation == Representation::Spherical;
  const bool gaunt = left_mode == PairMode::kCurrentKet;
  const bool right_bra = right_mode == PairMode::kCurrentBra;
  const int channels_a = left_mode == PairMode::kScalar             ? 1
                         : left_mode == PairMode::kDoubleDerivative ? 4
                                                                    : 3;
  const int channels_b = right_mode == PairMode::kScalar             ? 1
                         : right_mode == PairMode::kDoubleDerivative ? 4
                                                                     : 3;
  const int tensor_components = kBreit ? 6 : 1;
  const int tensor_batch =
      kUseBlas && std::is_same_v<Real, double> && kBreit ? 6 : 1;
  constexpr int tensor_axes[6][2]{{0, 0}, {0, 1}, {0, 2},
                                  {1, 1}, {1, 2}, {2, 2}};
  const int extra_a = left_mode == PairMode::kDoubleDerivative ? 1 : 0;
  const int extra_b = left_mode != PairMode::kScalar ? 1 : 0;
  const int extra_c =
      right_mode == PairMode::kDoubleDerivative || right_bra ? 1 : 0;
  const int extra_d = right_mode == PairMode::kDoubleDerivative ||
                              right_mode == PairMode::kCurrentKet
                          ? 1
                          : 0;
  const int na = Components(a.angular, representation);
  const int nb = Components(b.angular, representation);
  const int nc = Components(c.angular, representation);
  const int nd = Components(d.angular, representation);
  const int ab_rows = na * nb, cd_rows = nc * nd;
  const int contractions =
      a.contractions * b.contractions * c.contractions * d.contractions;
  const std::size_t primitive_size =
      static_cast<std::size_t>(channels_a * ab_rows) * channels_b * cd_rows;
  const auto ab_h = PowersFor(a.angular + b.angular + extra_a + extra_b, false);
  const auto cd_h = PowersFor(c.angular + d.angular + extra_c + extra_d, false);
  const int hab = static_cast<int>(ab_h.size());
  const int hcd = static_cast<int>(cd_h.size());
  // Match primitive GEMM order within each contraction for one contiguous Axpy.
  std::vector<Real> cart(static_cast<std::size_t>(tensor_components) *
                         contractions * primitive_size);
  std::vector<Real> kernel(static_cast<std::size_t>(hab) * hcd * tensor_batch);
  std::vector<Real> intermediate(
      static_cast<std::size_t>(channels_a * ab_rows) * hcd * tensor_batch);
  std::vector<Real> primitive(primitive_size);
  const int maximum = a.angular + b.angular + c.angular + d.angular + extra_a +
                      extra_b + extra_c + extra_d;
  RTable<Real> table(maximum + (kBreit ? 2 : 0), kBreit ? 2 : 0);
  const int order_stride = maximum + 1;
  std::vector<std::array<Real, 6>> tensor_cache(
      kBreit
          ? static_cast<std::size_t>(order_stride) * order_stride * order_stride
          : 0);
  std::vector<unsigned char> tensor_seen(tensor_cache.size());
  struct CachedPair {
    Real exponent, amplitude;
    std::array<Real, 3> shift;
    std::vector<Real> coefficients;
  };
  // Spherical projection commutes with the real Hermite contraction.
  const auto project_pair = [&](std::vector<Real> coefficients, const Shell& x,
                                const Shell& y, int channels, int hermites) {
    if (spherical) {
      std::vector<int> dims{
          channels, Components(x.angular, Representation::Cartesian),
          Components(y.angular, Representation::Cartesian), hermites};
      Shell first, second;
      first.angular = x.angular;
      second.angular = y.angular;
      auto stage = TransformAxis(coefficients, dims, 1, first);
      coefficients = TransformAxis(stage, dims, 2, second);
    }
    return coefficients;
  };
  const auto make_right = [&](int ic, int id) {
    Pair<Real> pair(c, ic, d, id, extra_c, extra_d);
    return CachedPair{
        pair.exponent, pair.amplitude, PairShift(pair, c, d, id),
        project_pair(right_mode == PairMode::kScalar
                         ? std::move(pair.matrix)
                         : CartesianOperatorHermite(pair, c, ic, d, id,
                                                    right_mode, cd_h),
                     c, d, channels_b, hcd)};
  };
  const bool contract_ket =
      kUseBlas && std::is_same_v<Real, double> && !kBreit &&
      left_mode == PairMode::kDoubleDerivative &&
      right_mode == PairMode::kScalar && contractions == 1 &&
      c.exponents.size() * d.exponents.size() > 1 &&
      static_cast<std::size_t>(hab) * cd_rows <= intermediate.size();
  const std::size_t right_pairs = c.exponents.size() * d.exponents.size();
  const long double right_bytes =
      static_cast<long double>(channels_b) * cd_rows * hcd * sizeof(Real) +
      sizeof(CachedPair);
  const auto bounded_pairs = std::min(
      right_pairs, static_cast<std::size_t>(kPairCacheLimit / right_bytes));
  // Keep the compensated whole-ket reduction order unchanged.
  const bool single_left = a.exponents.size() == 1 && b.exponents.size() == 1;
  const auto right_capacity =
      (contract_ket || single_left) && bounded_pairs != right_pairs
          ? std::size_t{0}
          : bounded_pairs;
  std::vector<CachedPair> right_cache;
  right_cache.reserve(right_capacity);
  const bool reuse_left = left_mode == right_mode && right_capacity != 0 &&
                          right_capacity == right_pairs && SameShell(a, c) &&
                          SameShell(b, d);

  std::optional<RTable<long double>> precise_r;
  if (contract_ket) {
    precise_r.emplace(maximum);
  }
  std::vector<double> scaled_r(contract_ket ? HermiteCount(maximum) : 0);
  const int left_order = a.angular + b.angular + extra_a + extra_b;
  const int right_order = c.angular + d.angular + extra_c + extra_d;
  const auto r_map = contract_ket && (left_order > 6 || right_order > 6)
                         ? MakeRMap(left_order, right_order)
                         : std::vector<std::uint16_t>{};
  std::vector<Real> ket_term(
      contract_ket ? static_cast<std::size_t>(hab) * cd_rows : 0);
  std::vector<Real> ket_error(ket_term.size()),
      bra_error(contract_ket ? cart.size() : 0);
  const auto accumulate = [](std::span<const Real> term, std::span<Real> sum,
                             std::span<Real> error, double first,
                             double second) {
    if constexpr (std::is_same_v<Real, double>) {
      AccumulateProduct(term, sum, error, first, second);
    }
  };
  // Full-cache order is unchanged; partial panels never alias the left cache.
  const auto panel_size = right_capacity == 0 ? right_pairs : right_capacity;
  for (std::size_t panel_begin = 0; panel_begin < right_pairs;
       panel_begin += std::min(panel_size, right_pairs - panel_begin)) {
    const auto panel_end =
        panel_begin + std::min(panel_size, right_pairs - panel_begin);
    right_cache.clear();
    if (right_capacity != 0) {
      for (auto pair_index = panel_begin; pair_index < panel_end;
           ++pair_index) {
        right_cache.push_back(make_right(pair_index / d.exponents.size(),
                                         pair_index % d.exponents.size()));
      }
    }
    for (int ia = 0; ia < static_cast<int>(a.exponents.size()); ++ia) {
      for (int ib = 0; ib < static_cast<int>(b.exponents.size()); ++ib) {
        const Pair<Real> left(a, ia, b, ib, extra_a, extra_b);
        const auto left_shift = PairShift(left, a, b, ib);
        const auto local_left =
            reuse_left ? std::vector<Real>{}
                       : project_pair(CartesianOperatorHermite(
                                          left, a, ia, b, ib, left_mode, ab_h),
                                      a, b, channels_a, hab);
        const auto& left_e =
            reuse_left ? right_cache[ia * b.exponents.size() + ib].coefficients
                       : local_left;
        if (contract_ket) {
          std::fill_n(intermediate.data(), ket_term.size(), Real(0));
          std::fill(ket_error.begin(), ket_error.end(), Real(0));
        }
        for (auto pair_index = panel_begin; pair_index < panel_end;
             ++pair_index) {
          const int ic = static_cast<int>(pair_index / d.exponents.size());
          const int id = static_cast<int>(pair_index % d.exponents.size());
          CachedPair local_right{};
          if (right_cache.empty()) {
            local_right = make_right(ic, id);
          }
          const auto& right = right_cache.empty()
                                  ? local_right
                                  : right_cache[pair_index - panel_begin];
          const auto& right_e = right.coefficients;
          const Real rho =
              left.exponent * right.exponent / (left.exponent + right.exponent);
          std::array<Real, 3> delta{};
          for (int u = 0; u < 3; ++u) {
            delta[u] = (Real(a.center[u]) - Real(c.center[u])) +
                       (left_shift[u] - right.shift[u]);
          }
          long double precise_factor = 1;
          if (contract_ket) {
            const auto geometry = [](const Shell& x, int ix, const Shell& y,
                                     int iy) {
              std::array<long double, 5> data{};
              const long double alpha = x.exponents[ix], beta = y.exponents[iy];
              data[0] = alpha + beta;
              const long double ratio = beta / data[0];
              long double distance2 = 0;
              for (int axis = 0; axis < 3; ++axis) {
                const long double difference =
                    static_cast<long double>(x.center[axis]) - y.center[axis];
                distance2 += difference * difference;
                data[axis + 2] = -ratio * difference;
              }
              data[1] = std::exp(-alpha * beta / data[0] * distance2);
              return data;
            };
            const auto p = geometry(a, ia, b, ib), q = geometry(c, ic, d, id);
            std::array<long double, 3> shift;
            for (int axis = 0; axis < 3; ++axis) {
              shift[axis] =
                  (static_cast<long double>(a.center[axis]) - c.center[axis]) +
                  (p[axis + 2] - q[axis + 2]);
            }
            precise_r->Reset(
                p[0] * q[0] / (p[0] + q[0]), shift,
                std::min<long double>(accuracy.boys_tolerance, 1e-18L));
            precise_factor =
                34.986836655249725692525643359743107557510223563488L * p[1] *
                q[1] / (p[0] * q[0] * std::sqrt(p[0] + q[0]));
          } else {
            table.template Reset<true>(rho, delta, accuracy.boys_tolerance);
          }
          if (kBreit) {
            std::fill(tensor_seen.begin(), tensor_seen.end(), 0);
          }
          const Real prefactor = Real(2) *
                                 std::pow(std::numbers::pi_v<Real>, Real(2.5)) *
                                 left.amplitude * right.amplitude /
                                 (left.exponent * right.exponent *
                                  std::sqrt(left.exponent + right.exponent));
          // One wide NN product shares the left H across all six Breit panels.
          for (int tensor = 0; tensor < tensor_components; ++tensor) {
            if (contract_ket) {
              if constexpr (std::is_same_v<Real, double>) {
                // Scale each distinct terminal R once before repeated matrix
                // entries.
                const auto compact = precise_r->Compact();
                for (std::size_t i = 0; i < compact.size(); ++i) {
                  scaled_r[i] =
                      static_cast<double>(precise_factor * compact[i]);
                }
                if (r_map.empty()) {
                  ExpandRMatrix(left_order, right_order, scaled_r.data(),
                                kernel.data(), 1.);
                } else {
                  ExpandRMatrix(r_map, scaled_r.data(), kernel.data(), 1.);
                }
              }
            } else if (tensor == 0 || tensor_batch == 1) {
              for (int h = 0; h < hab; ++h) {
                for (int k = 0; k < hcd; ++k) {
                  const auto& p = ab_h[h];
                  const auto& q = cd_h[k];
                  const Real sign = (q[0] + q[1] + q[2]) % 2 ? -1 : 1;
                  const Powers order{p[0] + q[0], p[1] + q[1], p[2] + q[2]};
                  if (kBreit) {
                    const std::size_t index =
                        (static_cast<std::size_t>(order[0]) * order_stride +
                         order[1]) *
                            order_stride +
                        order[2];
                    if (!tensor_seen[index]) {
                      [&]<std::size_t... t>(std::index_sequence<t...>) {
                        ((tensor_cache[index][t] =
                              Real(-0.5) *
                              ((tensor_axes[t][0] == tensor_axes[t][1]
                                    ? table.Get(order[0], order[1], order[2])
                                    : Real(0)) +
                               TensorR(
                                   table, order,
                                   std::integral_constant<int,
                                                          tensor_axes[t][0]>{},
                                   std::integral_constant<int,
                                                          tensor_axes[t][1]>{},
                                   delta, rho))),
                         ...);
                      }(std::make_index_sequence<6>{});
                      tensor_seen[index] = 1;
                    }
                    if (tensor_batch > 1) {
                      for (int t = 0; t < tensor_batch; ++t) {
                        kernel[(static_cast<std::size_t>(h) * tensor_batch +
                                t) *
                                   hcd +
                               k] = prefactor * sign * tensor_cache[index][t];
                      }
                    } else {
                      kernel[h * hcd + k] =
                          prefactor * sign * tensor_cache[index][tensor];
                    }
                  } else {
                    kernel[h * hcd + k] =
                        prefactor * sign *
                        table.Get(order[0], order[1], order[2]);
                  }
                }
              }
              if (tensor_batch > 1) {
                if (!mdgint::BlasGemm(
                        mdgint::BlasOperation::kNone,
                        mdgint::BlasOperation::kNone, channels_a * ab_rows,
                        tensor_batch * hcd, hab, Real(1), left_e.data(), hab,
                        kernel.data(), tensor_batch * hcd, decltype(Real(1)){},
                        intermediate.data(), tensor_batch * hcd)) {
                  throw std::invalid_argument("mdgint BLAS dimensions");
                }
              }
            }
            if (contract_ket) {
              bool specialized = false;
              if constexpr (std::is_same_v<Real, double>) {
                if (hcd == 10 && cd_rows == 9) {
                  ContractKetPP(hab, kernel.data(), right_e.data(),
                                ket_term.data());
                  specialized = true;
                }
              }
              if (!specialized) {
                if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                                      mdgint::BlasOperation::kTranspose, hab,
                                      cd_rows, hcd, Real(1), kernel.data(), hcd,
                                      right_e.data(), hcd, Real(0),
                                      ket_term.data(), cd_rows)) {
                  throw std::invalid_argument("mdgint BLAS dimensions");
                }
              }
              accumulate(ket_term,
                         std::span<Real>(intermediate).first(ket_term.size()),
                         ket_error, c.coefficients[ic], d.coefficients[id]);
              continue;
            }
            if (tensor_batch > 1) {
              // Each tensor is a strided view; the right H keeps its transpose.
              if (!mdgint::BlasGemm(
                      mdgint::BlasOperation::kNone,
                      mdgint::BlasOperation::kTranspose, channels_a * ab_rows,
                      channels_b * cd_rows, hcd, Real(1),
                      intermediate.data() + tensor * hcd, tensor_batch * hcd,
                      right_e.data(), hcd, Real(0), primitive.data(),
                      channels_b * cd_rows)) {
                throw std::invalid_argument("mdgint BLAS dimensions");
              }
            } else {
              ContractRealHermite<Real, true>(
                  left_e, kernel, right_e, channels_a * ab_rows, hab, hcd,
                  channels_b * cd_rows, intermediate, primitive);
            }
            for (int ca = 0; ca < a.contractions; ++ca) {
              for (int cb = 0; cb < b.contractions; ++cb) {
                for (int cc = 0; cc < c.contractions; ++cc) {
                  for (int dc = 0; dc < d.contractions; ++dc) {
                    const Real weight =
                        Real(a.coefficients[ca * a.exponents.size() + ia]) *
                        Real(b.coefficients[cb * b.exponents.size() + ib]) *
                        Real(c.coefficients[cc * c.exponents.size() + ic]) *
                        Real(d.coefficients[dc * d.exponents.size() + id]);
                    if (weight == 0) {
                      continue;
                    }
                    const int ctr =
                        ((ca * b.contractions + cb) * c.contractions + cc) *
                            d.contractions +
                        dc;
                    if (weight != decltype(weight){}) {
                      std::transform(
                          primitive.data(),
                          (primitive.data()) + (primitive_size),
                          cart.data() + (static_cast<std::size_t>(ctr) *
                                             tensor_components +
                                         tensor) *
                                            primitive_size,
                          cart.data() + (static_cast<std::size_t>(ctr) *
                                             tensor_components +
                                         tensor) *
                                            primitive_size,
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
        if (contract_ket) {
          // H_left is independent of the ket primitive; contract that sum
          // first.
          for (std::size_t i = 0; i < ket_term.size(); ++i) {
            intermediate[i] += ket_error[i];
          }
          if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                                mdgint::BlasOperation::kNone,
                                channels_a * ab_rows, cd_rows, hab, Real(1),
                                left_e.data(), hab, intermediate.data(),
                                cd_rows, Real(0), primitive.data(), cd_rows)) {
            throw std::invalid_argument("mdgint BLAS dimensions");
          }
          accumulate(primitive, cart, bra_error, a.coefficients[ia],
                     b.coefficients[ib]);
        }
      }
    }
  }
  if (contract_ket) {
    for (std::size_t i = 0; i < cart.size(); ++i) {
      cart[i] += bra_error[i];
    }
  }
  const SpinorPairTransform<Real> left_transform(a, b, spherical),
      right_transform(c, d, spherical);
  const int spin_ab = left_transform.spin_a * left_transform.spin_b;
  const int spin_cd = right_transform.spin_a * right_transform.spin_b;
  const int pauli_a = left_mode == PairMode::kScalar ? 1 : 4;
  const int pauli_b = right_mode == PairMode::kScalar ? 1 : 4;
  const int ket_rows = pauli_b * cd_rows;
  constexpr int kMinBatch = kUseBlas && std::is_same_v<Real, double> ? 4 : 1;
  // Balance CG weight reuse against packed-panel cache traffic.
  const int batch =
      std::min(contractions, std::max(kMinBatch, pauli_a * ab_rows / ket_rows));
  const std::size_t factor_size = static_cast<std::size_t>(batch) * ket_rows *
                                  nb * (na + left_transform.spin_a);
  const std::size_t right_factor_size = static_cast<std::size_t>(spin_ab) *
                                        batch * nd *
                                        (nc + right_transform.spin_a);
  const bool right_factorized =
      kUseBlas && std::is_same_v<Real, double> && nc >= 6 && nd >= 6 &&
      (pauli_b == 4 || cd_rows >= 60) && spin_ab * batch >= 8 &&
      spin_ab <= pauli_a * ab_rows &&
      right_factor_size <=
          pauli_b * static_cast<std::size_t>(cd_rows) * spin_cd;
  // shortcut: crossover is calibrated on mu01 GCC/MKL; recheck for new
  // workloads. Share the omitted pair-weight budget between both projection
  // stages.
  const bool factorized =
      kUseBlas && std::is_same_v<Real, double> && pauli_a == 4 && na >= 6 &&
      nb >= 3 && batch * ket_rows >= 8 &&
      factor_size <=
          4 * static_cast<std::size_t>(ab_rows) * spin_ab +
              (right_factorized && ab_rows >= 60 && na >= nb
                   ? pauli_b * static_cast<std::size_t>(cd_rows) * spin_cd
                   : 0);
  const auto scalar_weights = [](const SpinorPairTransform<Real>& transform) {
    const int cart_pairs = transform.orbital_a * transform.orbital_b;
    const int spin_pairs = transform.spin_a * transform.spin_b;
    std::vector<WorkComplex> weights(static_cast<std::size_t>(spin_pairs) *
                                     cart_pairs);
    for (int row = 0; row < spin_pairs; ++row) {
      std::copy_n(transform.Weights().data() +
                      static_cast<std::size_t>(row) * 4 * cart_pairs,
                  cart_pairs,
                  weights.data() + static_cast<std::size_t>(row) * cart_pairs);
    }
    return weights;
  };
  const auto left_scalar = pauli_a == 1 ? scalar_weights(left_transform)
                                        : std::vector<WorkComplex>{};
  const auto right_scalar = pauli_b == 1 && !right_factorized
                                ? scalar_weights(right_transform)
                                : std::vector<WorkComplex>{};
  const auto& left_weights =
      pauli_a == 1 || factorized ? left_scalar : left_transform.Weights();
  const auto& right_weights = pauli_b == 1 || right_factorized
                                  ? right_scalar
                                  : right_transform.Weights();
  const int full_b = b.contractions * left_transform.spin_b;
  const int full_d = d.contractions * right_transform.spin_b;
  const int full_cd = c.contractions * right_transform.spin_a * full_d;
  const int full_ab = a.contractions * left_transform.spin_a * full_b;
  const bool direct_output = std::is_same_v<Real, double> &&
                             contractions == 1 && !swap_pairs &&
                             !right_factorized;
  std::vector<Complex> result(
      direct_output ? 0
                    : static_cast<std::size_t>(a.contractions) *
                          left_transform.spin_a * full_b * full_cd);
  std::vector<WorkComplex> pauli_kernel(
      static_cast<std::size_t>(pauli_a * ab_rows) * batch * ket_rows);
  std::vector<WorkComplex> spin_intermediate(static_cast<std::size_t>(spin_ab) *
                                             batch * ket_rows);
  std::vector<WorkComplex> block(static_cast<std::size_t>(spin_ab) * batch *
                                 spin_cd);
  std::vector<WorkComplex> factor_work(std::max(
      factorized ? factor_size : 0, right_factorized ? right_factor_size : 0));
  const auto indices = [&](int ctr) {
    if (contractions == 1) {
      return std::array<int, 4>{};
    }
    const int dc = ctr % d.contractions;
    ctr /= d.contractions;
    const int cc = ctr % c.contractions;
    ctr /= c.contractions;
    return std::array{ctr / b.contractions, ctr % b.contractions, cc, dc};
  };
  for (int start = 0; start < contractions; start += batch) {
    const int count = std::min(batch, contractions - start);
    const int packed_cols = count * ket_rows;
    for (int ctr = 0; ctr < count; ++ctr) {
      std::array<const Real*, kBreit ? 54 : 16> channel;
      assert(tensor_components * channels_a * channels_b <=
             static_cast<int>(channel.size()));
      for (int tensor = 0; tensor < tensor_components; ++tensor) {
        for (int u = 0; u < channels_a; ++u) {
          for (int v = 0; v < channels_b; ++v) {
            channel[(tensor * channels_a + u) * channels_b + v] =
                cart.data() +
                (static_cast<std::size_t>(start + ctr) * tensor_components +
                 tensor) *
                    primitive_size +
                (u * ab_rows * channels_b + v) * cd_rows;
          }
        }
      }
      for (int i = 0; i < na; ++i) {
        for (int j = 0; j < nb; ++j) {
          for (int k = 0; k < nc; ++k) {
            for (int l = 0; l < nd; ++l) {
              const std::size_t position =
                  static_cast<std::size_t>(i * nb + j) * channels_b * cd_rows +
                  static_cast<std::size_t>(k) * nd + l;
              const auto set = [&](int u, int v, WorkComplex value) {
                pauli_kernel[static_cast<std::size_t>(u * ab_rows + i * nb +
                                                      j) *
                                 packed_cols +
                             static_cast<std::size_t>(ctr) * ket_rows +
                             static_cast<std::size_t>(v) * cd_rows +
                             static_cast<std::size_t>(k) * nd + l] = value;
              };
              if (kBreit) {
                std::array<WorkComplex, 16> Pauli{};
                for (const auto& term : kBreitTerms[right_bra]) {
                  Pauli[term.pauli_channel] +=
                      WorkComplex(term.weight) *
                      channel[term.cart_channel][position];
                }
                for (int u = 0; u < 4; ++u) {
                  for (int v = 0; v < 4; ++v) {
                    set(u, v, Pauli[u * 4 + v]);
                  }
                }
                continue;
              }
              if (!gaunt) {
                for (int u = 0; u < channels_a; ++u) {
                  for (int v = 0; v < channels_b; ++v) {
                    const Real value = channel[u * channels_b + v][position];
                    const int phase =
                        static_cast<int>(u != 0) + static_cast<int>(v != 0);
                    set(u, v,
                        phase == 1 ? WorkComplex(0, value)
                                   : WorkComplex(phase == 2 ? -value : value));
                  }
                }
                continue;
              }
              Real derivative[3][3];
              for (int u = 0; u < 3; ++u) {
                for (int v = 0; v < 3; ++v) {
                  derivative[u][v] = channel[u * 3 + v][position];
                }
              }
              const Real trace =
                  derivative[0][0] + derivative[1][1] + derivative[2][2];
              const std::array<Real, 3> curl{
                  derivative[1][2] - derivative[2][1],
                  derivative[2][0] - derivative[0][2],
                  derivative[0][1] - derivative[1][0]};
              // Sum_u sigma_u sigma_v tensor sigma_u sigma_w in four Pauli
              // channels.
              set(0, 0, right_bra ? trace : -trace);
              for (int u = 0; u < 3; ++u) {
                set(0, u + 1, WorkComplex(0, -curl[u]));
                set(u + 1, 0, WorkComplex(0, right_bra ? -curl[u] : curl[u]));
                for (int v = 0; v < 3; ++v) {
                  set(u + 1, v + 1,
                      (u == v ? trace : Real(0)) - derivative[v][u]);
                }
              }
            }
          }
        }
      }
    }
    if (factorized) {
      ProjectPauliPair<Real>(
          left_transform, packed_cols,
          std::span<const WorkComplex>(pauli_kernel)
              .first(static_cast<std::size_t>(pauli_a * ab_rows) * packed_cols),
          std::span<WorkComplex>(spin_intermediate)
              .first(static_cast<std::size_t>(spin_ab) * packed_cols),
          factor_work);
    } else if (!mdgint::BlasGemm(
                   mdgint::BlasOperation::kNone, mdgint::BlasOperation::kNone,
                   spin_ab, packed_cols, pauli_a * ab_rows, WorkComplex(1),
                   left_weights.data(), pauli_a * ab_rows, pauli_kernel.data(),
                   packed_cols, decltype(WorkComplex(1)){},
                   spin_intermediate.data(), packed_cols)) {
      throw std::invalid_argument("mdgint BLAS dimensions");
    }
    if (right_factorized) {
      const int rows = spin_ab * count;
      // Reuse the consumed Pauli panel; (X W^T)^T = W X^T, without conjugation.
      for (int k = 0; k < ket_rows; ++k) {
        for (int i = 0; i < rows; ++i) {
          pauli_kernel[static_cast<std::size_t>(k) * rows + i] =
              spin_intermediate[static_cast<std::size_t>(i) * ket_rows + k];
        }
      }
      const auto input = std::span<const WorkComplex>(pauli_kernel)
                             .first(static_cast<std::size_t>(ket_rows) * rows);
      const auto output = std::span<WorkComplex>(block).first(
          static_cast<std::size_t>(spin_cd) * rows);
      if (pauli_b == 1) {
        ProjectPauliPair<Real, true>(right_transform, rows, input, output,
                                     factor_work);
      } else {
        ProjectPauliPair<Real>(right_transform, rows, input, output,
                               factor_work);
      }
    } else if (!mdgint::BlasGemm(
                   mdgint::BlasOperation::kNone,
                   mdgint::BlasOperation::kTranspose, spin_ab * count, spin_cd,
                   ket_rows, WorkComplex(1), spin_intermediate.data(), ket_rows,
                   right_weights.data(), ket_rows, decltype(WorkComplex(1)){},
                   block.data(), spin_cd)) {
      throw std::invalid_argument("mdgint BLAS dimensions");
    }
    if constexpr (std::is_same_v<Real, double>) {
      if (direct_output) {
        return block;
      }
    }
    const auto scatter = [&]<bool kTransposed, bool kSwapPairs>() {
      for (int ctr = 0; ctr < count; ++ctr) {
        const auto [ca, cb, cc, dc] = indices(start + ctr);
        for (int i = 0; i < left_transform.spin_a; ++i) {
          for (int j = 0; j < left_transform.spin_b; ++j) {
            for (int k = 0; k < right_transform.spin_a; ++k) {
              for (int l = 0; l < right_transform.spin_b; ++l) {
                const int p = (ca * left_transform.spin_a + i) * full_b +
                              cb * left_transform.spin_b + j;
                const int q = (cc * right_transform.spin_a + k) * full_d +
                              dc * right_transform.spin_b + l;
                const std::size_t row =
                    static_cast<std::size_t>(i * left_transform.spin_b + j) *
                        count +
                    ctr;
                const int col = k * right_transform.spin_b + l;
                const auto value =
                    block[kTransposed ? static_cast<std::size_t>(col) *
                                                spin_ab * count +
                                            row
                                      : row * spin_cd + col];
                result[kSwapPairs ? static_cast<std::size_t>(q) * full_ab + p
                                  : static_cast<std::size_t>(p) * full_cd + q] =
                    Complex(static_cast<double>(value.real()),
                            static_cast<double>(value.imag()));
              }
            }
          }
        }
      }
    };
    if (swap_pairs) {
      if (right_factorized) {
        scatter.template operator()<true, true>();
      } else {
        scatter.template operator()<false, true>();
      }
    } else if (right_factorized) {
      scatter.template operator()<true, false>();
    } else {
      scatter.template operator()<false, false>();
    }
  }
  return result;
}

template <typename Real>
inline std::vector<Complex> MagneticTwoImpl(Operator op, const Shell& a,
                                            const Shell& b, const Shell& c,
                                            const Shell& d,
                                            const Accuracy& accuracy) {
  using WorkComplex = std::complex<Real>;
  constexpr bool kHalf = kUseBlas && std::is_same_v<Real, double>;
  const bool right_bra = op == Operator::GauntLSSL || op == Operator::BreitLSSL;
  const bool breit = op == Operator::BreitLSLS || op == Operator::BreitLSSL;
  if (CartPauliPreferred<Real, kHalf>(a, b, c, d, 3, breit ? 18 : 3)) {
    return breit
               ? CartesianPauliTwo<Real, true>(
                     PairMode::kCurrentKet,
                     right_bra ? PairMode::kCurrentBra : PairMode::kCurrentKet,
                     a, b, c, d, accuracy)
               : CartesianPauliTwo<Real>(
                     PairMode::kCurrentKet,
                     right_bra ? PairMode::kCurrentBra : PairMode::kCurrentKet,
                     a, b, c, d, accuracy);
  }
  const auto ab_h = PowersFor(a.angular + b.angular + 1, false);
  const auto cd_h = PowersFor(c.angular + d.angular + 1, false);
  const int hab = static_cast<int>(ab_h.size());
  const int hcd = static_cast<int>(cd_h.size());
  const int maximum = a.angular + b.angular + c.angular + d.angular + 2;
  const auto* tensor_offsets = kROffsets[maximum].data();
  const int pab = a.contractions * SpinorComponents(a.angular) *
                  b.contractions * SpinorComponents(b.angular) /
                  (kHalf ? 2 : 1);
  const int pcd = c.contractions * SpinorComponents(c.angular) *
                  d.contractions * SpinorComponents(d.angular) /
                  (kHalf ? 2 : 1);
  const SpinorPairTransform<Real> left_transform(a, b), right_transform(c, d);
  const auto left_rows =
      kHalf ? KramersPairRows(a, b, true) : std::vector<KramersRow>{};
  const auto right_rows =
      kHalf ? KramersPairRows(c, d, false) : std::vector<KramersRow>{};
  assert(!kHalf || (left_rows.size() == static_cast<std::size_t>(pab) &&
                    right_rows.size() == 2 * static_cast<std::size_t>(pcd)));
  const auto half_right =
      kHalf ? KramersPairRows(c, d, true) : std::vector<KramersRow>{};
  std::vector<WorkComplex> result(static_cast<std::size_t>(pab) * pcd *
                                  (kHalf ? 4 : 1));
  std::vector<Real> kernel(static_cast<std::size_t>(hab) * hcd);
  std::vector<WorkComplex> intermediate(static_cast<std::size_t>(pab) * hcd);
  const bool fuse_currents = kHalf && breit;
  const auto row_size = 4 * static_cast<std::size_t>(pcd);
  auto row = kHalf ? std::make_unique_for_overwrite<Real[]>(row_size)
                   : std::unique_ptr<Real[]>{};
  std::vector<std::array<Real, 9>> tensor_cache(breit ? HermiteCount(maximum)
                                                      : 0);
  static_assert(HermiteCount(kMaxROrder) <=
                std::numeric_limits<std::uint16_t>::max() / 2);
  std::vector<std::uint16_t> tensor_indices(breit ? kernel.size() : 0);
  if (breit) {
    for (int h = 0; h < hab; ++h) {
      for (int k = 0; k < hcd; ++k) {
        const auto& p = ab_h[h];
        const auto& q = cd_h[k];
        const int index =
            tensor_offsets[(p[0] + q[0]) * (kMaxROrder + 1) + p[1] + q[1]] +
            p[2] + q[2];
        tensor_indices[h * hcd + k] = 2 * index + (q[0] + q[1] + q[2]) % 2;
      }
    }
  }
  RTable<Real> rtable(
      a.angular + b.angular + c.angular + d.angular + (breit ? 4 : 2),
      breit ? 2 : 0);
  struct CachedPair {
    Real exponent, amplitude;
    std::array<Real, 3> shift;
    std::array<std::vector<WorkComplex>, 3> coefficients;
  };
  const auto make_right = [&](int ic, int id) {
    const Pair<Real> pair(c, ic, d, id, right_bra ? 1 : 0, right_bra ? 0 : 1);
    return CachedPair{pair.exponent, pair.amplitude, PairShift(pair, c, d, id),
                      SpinorCurrentHermite(pair, c, ic, d, id, right_transform,
                                           right_bra, cd_h, kHalf)};
  };
  const std::size_t right_pairs = c.exponents.size() * d.exponents.size();
  const long double right_bytes =
      static_cast<long double>(pcd) * hcd * 3 * sizeof(WorkComplex) +
      sizeof(CachedPair);
  const auto bounded_pairs = std::min(
      right_pairs, static_cast<std::size_t>(kPairCacheLimit / right_bytes));
  // A single left pair has no cross-pair reuse to repay panel storage.
  const bool single_left = a.exponents.size() == 1 && b.exponents.size() == 1;
  const auto right_capacity = single_left && bounded_pairs != right_pairs
                                  ? std::size_t{0}
                                  : bounded_pairs;
  std::vector<CachedPair> right_cache;
  right_cache.reserve(right_capacity);
  const bool reuse_left = !right_bra && right_capacity != 0 &&
                          right_capacity == right_pairs && SameShell(a, c) &&
                          SameShell(b, d);
  // Full-cache order is unchanged; partial panels never alias the left cache.
  const auto panel_size = right_capacity == 0 ? right_pairs : right_capacity;
  for (std::size_t panel_begin = 0; panel_begin < right_pairs;
       panel_begin += std::min(panel_size, right_pairs - panel_begin)) {
    const auto panel_end =
        panel_begin + std::min(panel_size, right_pairs - panel_begin);
    right_cache.clear();
    if (right_capacity != 0) {
      for (auto pair_index = panel_begin; pair_index < panel_end;
           ++pair_index) {
        right_cache.push_back(make_right(pair_index / d.exponents.size(),
                                         pair_index % d.exponents.size()));
      }
    }
    for (int ia = 0; ia < static_cast<int>(a.exponents.size()); ++ia) {
      for (int ib = 0; ib < static_cast<int>(b.exponents.size()); ++ib) {
        const Pair<Real> left(a, ia, b, ib, 0, 1);
        const auto left_shift = PairShift(left, a, b, ib);
        auto local_left = reuse_left ? std::array<std::vector<WorkComplex>, 3>{}
                                     : SpinorCurrentHermite(left, a, ia, b, ib,
                                                            left_transform,
                                                            false, ab_h, kHalf);
        const auto& left_e =
            reuse_left ? right_cache[ia * b.exponents.size() + ib].coefficients
                       : local_left;
        for (auto pair_index = panel_begin; pair_index < panel_end;
             ++pair_index) {
          const int ic = static_cast<int>(pair_index / d.exponents.size());
          const int id = static_cast<int>(pair_index % d.exponents.size());
          CachedPair local_right{};
          if (right_cache.empty()) {
            local_right = make_right(ic, id);
          }
          const auto& right = right_cache.empty()
                                  ? local_right
                                  : right_cache[pair_index - panel_begin];
          const auto& right_e = right.coefficients;
          const Real rho =
              left.exponent * right.exponent / (left.exponent + right.exponent);
          const auto& right_shift = right.shift;
          std::array<Real, 3> delta{};
          for (int axis = 0; axis < 3; ++axis) {
            delta[axis] = (Real(a.center[axis]) - Real(c.center[axis])) +
                          (left_shift[axis] - right_shift[axis]);
          }
          rtable.template Reset<true>(rho, delta, accuracy.boys_tolerance);
          if (breit) {
            std::size_t index = 0;
            // Pair-power sums cover every compact order; fill once before
            // expansion.
            for (int x = 0; x <= maximum; ++x) {
              for (int y = 0; y <= maximum - x; ++y) {
                for (int z = 0; z <= maximum - x - y; ++z, ++index) {
                  for (int u = 0; u < 3; ++u) {
                    for (int v = 0; v < 3; ++v) {
                      tensor_cache[index][u * 3 + v] =
                          Real(-0.5) *
                          ((u == v ? rtable.Get(x, y, z) : Real(0)) +
                           TensorR(rtable, {x, y, z}, u, v, delta, rho));
                    }
                  }
                }
              }
            }
          }
          const Real prefactor = Real(2) *
                                 std::pow(std::numbers::pi_v<Real>, Real(2.5)) *
                                 left.amplitude * right.amplitude /
                                 (left.exponent * right.exponent *
                                  std::sqrt(left.exponent + right.exponent));
          for (int outer = 0; outer < 3; ++outer) {
            for (int inner = 0; inner < 3; ++inner) {
              const int u = fuse_currents ? inner : outer;
              const int v = fuse_currents ? outer : inner;
              if (!breit && u != v) {
                continue;
              }
              if (breit) {
                for (std::size_t i = 0; i < kernel.size(); ++i) {
                  const int index = tensor_indices[i];
                  kernel[i] = prefactor * (index & 1 ? Real(-1) : Real(1)) *
                              tensor_cache[index >> 1][u * 3 + v];
                }
              } else if (u ==
                         0) {  // All Gaunt Components share the Coulomb kernel.
                for (int h = 0; h < hab; ++h) {
                  for (int k = 0; k < hcd; ++k) {
                    const auto& p = ab_h[h];
                    const auto& q = cd_h[k];
                    const Powers order{p[0] + q[0], p[1] + q[1], p[2] + q[2]};
                    const Real sign = (q[0] + q[1] + q[2]) % 2 ? -1 : 1;
                    const Real value = rtable.Get(order[0], order[1], order[2]);
                    kernel[h * hcd + k] = prefactor * sign * value;
                  }
                }
              }
              const auto& current = left_e[u];
              if constexpr (kHalf) {
                if (!mdgint::BlasGemm(
                        mdgint::BlasOperation::kNone,
                        mdgint::BlasOperation::kNone, 2 * pab, hcd, hab,
                        Real(1), reinterpret_cast<const Real*>(current.data()),
                        hab, kernel.data(), hcd, Real(fuse_currents && u != 0),
                        reinterpret_cast<Real*>(intermediate.data()), hcd)) {
                  throw std::invalid_argument("mdgint BLAS dimensions");
                }
                if (!fuse_currents || u == 2) {
                  if (!mdgint::BlasGemm(
                          mdgint::BlasOperation::kNone,
                          mdgint::BlasOperation::kTranspose, 2 * pab, 2 * pcd,
                          hcd, Real(1),
                          reinterpret_cast<const Real*>(intermediate.data()),
                          hcd, reinterpret_cast<const Real*>(right_e[v].data()),
                          hcd, Real(1), reinterpret_cast<Real*>(result.data()),
                          2 * pcd)) {
                    throw std::invalid_argument("mdgint BLAS dimensions");
                  }
                }
              } else {
                ContractHermite<Real, Real>(current, kernel, right_e[v], pab,
                                            hab, hcd, pcd, intermediate, result,
                                            true);
              }
            }
          }
        }
      }
    }
  }
  if constexpr (kHalf) {
    RecoverKramersProducts(result, left_rows, right_rows, half_right, -1,
                           {row.get(), row_size});
    return result;
  }
  std::vector<Complex> output(result.size());
  for (std::size_t i = 0; i < result.size(); ++i) {
    output[i] = Complex(static_cast<double>(result[i].real()),
                        static_cast<double>(result[i].imag()));
  }
  return output;
}

inline std::size_t PauliProduct(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::length_error("Pauli capacity overflow");
  return a * b;
}
inline std::size_t PauliSum(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::length_error("Pauli offset overflow");
  return a + b;
}
template <class T>
void PreparedPauli::Reserve(Buffer slot, std::size_t count) {
  const auto offset = PauliSum(bytes_, Alignment() - 1) & ~(Alignment() - 1);
  const auto size = PauliProduct(count, sizeof(T));
  buffers_[static_cast<std::size_t>(slot)] = {offset, size};
  bytes_ = PauliSum(offset, size);
}
template <class T>
std::span<T> PreparedPauli::Get(Buffer slot,
                                std::span<std::byte> storage) const {
  const auto [offset, size] = buffers_[static_cast<std::size_t>(slot)];
  return {reinterpret_cast<T*>(storage.data() + offset), size / sizeof(T)};
}
template <class Real, bool scalar = false>
void ExecutePauli(const PreparedPauli&,
                  std::span<std::conditional_t<scalar, Real, double>>,
                  std::span<std::byte>, WriteMode);
template <class Real>
inline PreparedPauli MakePauliShape(Operator op,
                                    const std::array<ShellShape, 4>& shapes,
                                    Accuracy accuracy) {
  using PauliBuffer = PreparedPauli::Buffer;
  if (op != Operator::CoulombSSLL && op != Operator::CoulombSSSS)
    throw std::invalid_argument("Real Pauli supports SSLL/SSSS");
  Validate(accuracy);
  PreparedPauli p;
  p.op_ = op;
  p.accuracy_ = accuracy;
  p.channels_b_ = op == Operator::CoulombSSSS ? 4 : 1;
  p.output_ = 4 * p.channels_b_;
  for (std::size_t a = 0; a < 4; ++a) {
    const auto s = shapes[a];
    if (s.angular < 0 || s.angular > 6 || s.contractions <= 0 ||
        !s.primitives || s.primitives > std::numeric_limits<int>::max())
      throw std::invalid_argument("Invalid Pauli shell shape");
    (void)PauliProduct(PauliProduct(s.primitives, s.contractions),
                       sizeof(double));
    p.primitives_[a] = s.primitives;
    p.angular_[a] = s.angular;
    p.contractions_[a] = s.contractions;
    p.pure_[a] = 2 * s.angular + 1;
    p.cart_[a] = (s.angular + 1) * (s.angular + 2) / 2;
    p.shape_[a] = PauliProduct(s.contractions, p.pure_[a]);
    p.ctrs_ = PauliProduct(p.ctrs_, s.contractions);
    p.output_ = PauliProduct(p.output_, p.shape_[a]);
  }
  (void)PauliProduct(p.output_, sizeof(double));
  const int lo = p.angular_[0] + p.angular_[1] + 2;
  const int ro = p.angular_[2] + p.angular_[3] + (p.channels_b_ == 4 ? 2 : 0);
  p.hab_ = HermiteCount(lo);
  p.hcd_ = HermiteCount(ro);
  p.maximum_ = lo + ro;
  p.left_rows_ = 4 * p.pure_[0] * p.pure_[1];
  p.right_rows_ = p.channels_b_ * p.pure_[2] * p.pure_[3];
  p.right_pairs_ = PauliProduct(p.primitives_[2], p.primitives_[3]);
  const auto right_size = PauliProduct(p.right_rows_, p.hcd_);
  const auto row_bytes = PauliProduct(PauliSum(right_size, 5), sizeof(Real));
  p.capacity_ = std::min(p.right_pairs_, kPairCacheLimit / row_bytes);
  p.contract_ket_ = kUseBlas && std::is_same_v<Real, double> &&
                    p.channels_b_ == 1 && p.ctrs_ == 1 && p.right_pairs_ > 1;
  if ((p.contract_ket_ || (p.primitives_[0] == 1 && p.primitives_[1] == 1)) &&
      p.capacity_ != p.right_pairs_)
    p.capacity_ = 0;
  const auto left_axis =
      3 * (p.angular_[0] + 2) * (p.angular_[1] + 2) * (lo + 1);
  const int extra = p.channels_b_ == 4;
  const auto right_axis =
      3 * (p.angular_[2] + extra + 1) * (p.angular_[3] + extra + 1) * (ro + 1);
  const auto derivative_axis =
      std::max((p.angular_[0] + 1) * (p.angular_[1] + 1) * (lo + 1),
               (p.angular_[2] + 1) * (p.angular_[3] + 1) * (ro + 1));
  const auto cartesian =
      std::max(PauliProduct(4 * p.cart_[0] * p.cart_[1], p.hab_),
               PauliProduct(p.channels_b_ * p.cart_[2] * p.cart_[3], p.hcd_));
  p.Reserve<Real>(PauliBuffer::kLeftAxes, left_axis);
  p.Reserve<Real>(PauliBuffer::kRightAxes, right_axis);
  p.Reserve<Real>(PauliBuffer::kDerivativeAxes, 9 * derivative_axis);
  p.Reserve<Real>(PauliBuffer::kCartesian, cartesian);
  p.Reserve<Real>(PauliBuffer::kProjection, cartesian);
  p.Reserve<Real>(PauliBuffer::kLeft, PauliProduct(p.left_rows_, p.hab_));
  p.Reserve<Real>(
      PauliBuffer::kRight,
      PauliProduct(std::max(p.capacity_, std::size_t{1}), right_size));
  p.Reserve<Real>(PauliBuffer::kGeometry,
                  PauliProduct(std::max(p.capacity_, std::size_t{1}), 5));
  p.Reserve<Real>(PauliBuffer::kRadial,
                  p.contract_ket_ ? 0 : HermiteCount(p.maximum_));
  p.Reserve<Real>(PauliBuffer::kKernel, PauliProduct(p.hab_, p.hcd_));
  const auto intermediate = p.contract_ket_
                                ? PauliProduct(p.hab_, p.right_rows_)
                                : PauliProduct(p.left_rows_, p.hcd_);
  p.Reserve<Real>(PauliBuffer::kIntermediate, intermediate);
  p.Reserve<Real>(PauliBuffer::kPrimitive,
                  PauliProduct(p.left_rows_, p.right_rows_));
  const bool direct = p.ctrs_ == 1 && p.right_pairs_ == 1 &&
                      p.primitives_[0] == 1 && p.primitives_[1] == 1;
  p.Reserve<Real>(PauliBuffer::kAccumulation, direct ? 0 : p.output_);
  p.Reserve<Real>(PauliBuffer::kError, p.contract_ket_ ? p.output_ : 0);
  p.Reserve<Real>(PauliBuffer::kKetTerm, p.contract_ket_ ? intermediate : 0);
  p.Reserve<Real>(PauliBuffer::kKetError, p.contract_ket_ ? intermediate : 0);
  p.Reserve<long double>(PauliBuffer::kPreciseRadial,
                         p.contract_ket_ ? HermiteCount(p.maximum_) : 0);
  p.Reserve<double>(PauliBuffer::kScaledRadial,
                    p.contract_ket_ ? HermiteCount(p.maximum_) : 0);
  p.bytes_ = PauliSum(p.bytes_, 63) & ~std::size_t{63};
  return p;
}
template <class Real>
inline PreparedPauli BindPauli(Operator op,
                               const std::array<const Shell*, 4>& shells,
                               Accuracy accuracy) {
  std::array<ShellShape, 4> shapes{};
  for (std::size_t a = 0; a < 4; ++a) {
    if (!shells[a])
      throw std::invalid_argument("Null Pauli shell");
    const auto& s = *shells[a];
    if (s.contractions <= 0 ||
        s.exponents.size() > std::numeric_limits<int>::max() ||
        s.exponents.size() > std::numeric_limits<std::size_t>::max() /
                                 static_cast<std::size_t>(s.contractions))
      throw std::length_error("Pauli shell capacity overflow");
    Validate(s);
    shapes[a] = {s.angular, s.exponents.size(), s.contractions};
  }
  auto p = MakePauliShape<Real>(op, shapes, accuracy);
  p.shells_ = shells;
  p.execute_ = &ExecutePauli<Real>;
  for (std::size_t a = 0; a < 4; ++a) {
    const auto& s = *shells[a];
    p.bindings_[2 * a] = s.exponents.data();
    p.bindings_[2 * a + 1] = s.coefficients.data();
    p.empty_ |= std::all_of(s.coefficients.begin(), s.coefficients.end(),
                            [](double x) { return x == 0; });
  }
  if (p.empty_) {
    p.bytes_ = 0;
    p.buffers_ = {};
    return p;
  }
  if constexpr (std::is_same_v<Real, double>) {
    if (p.maximum_ > 25)
      p.shared_bytes_ =
          BoysInterpolationTable<28>().size() * sizeof(BoysPolynomial);
  }
  return p;
}
template <PairMode mode, class Real>
void PauliPairInto(const Pair<Real>& pair, const Shell& a, int ia,
                   const Shell& b, int ib, int count, std::span<Real> target,
                   std::span<Real> axes, std::span<Real> cart,
                   std::span<Real> projection) {
  constexpr int channels = mode == PairMode::kScalar             ? 1
                           : mode == PairMode::kDoubleDerivative ? 4
                                                                 : 3;
  const int nx = (a.angular + 1) * (a.angular + 2) / 2,
            ny = (b.angular + 1) * (b.angular + 2) / 2;
  const int sx = 2 * a.angular + 1, sy = 2 * b.angular + 1;
  auto coefficients =
      cart.first(static_cast<std::size_t>(channels) * nx * ny * count);
  if constexpr (mode == PairMode::kScalar) {
    pair.ScalarHermiteInto(a.angular, b.angular, coefficients);
  } else {
    const auto size =
        static_cast<std::size_t>(a.angular + 1) * (b.angular + 1) * pair.width;
    std::array<std::span<Real>, 9> write{};
    std::array<std::span<const Real>, 9> read{};
    if constexpr (mode == PairMode::kDoubleDerivative) {
      for (std::size_t i = 0; i < 9; ++i)
        read[i] = write[i] = axes.subspan(i * size, size);
    } else {
      for (std::size_t i = 0; i < 3; ++i) {
        const auto index = (mode == PairMode::kCurrentBra ? 0 : 3) + i;
        read[index] = write[index] = axes.subspan(i * size, size);
      }
    }
    CartesianOperatorAxesInto<mode>(pair, a, ia, b, ib,
                                    std::span<const std::span<Real>>(write));
    CartesianOperatorHermiteInto<mode>(
        pair, a, b, PowersFor(pair.left + pair.right, false),
        std::span<const std::span<const Real>>(read), coefficients);
  }
  auto stage =
      projection.first(static_cast<std::size_t>(channels) * sx * ny * count);
  std::array<int, 4> dims{channels, nx, ny, count};
  Shell unit;
  unit.angular = a.angular;
  TransformAxisInto(std::span<const Real>(coefficients),
                    std::span<const int>(dims), 1, unit, stage,
                    Cart2SphView<Real>(a.angular));
  dims[1] = sx;
  unit.angular = b.angular;
  TransformAxisInto(std::span<const Real>(stage), std::span<const int>(dims), 2,
                    unit, target, Cart2SphView<Real>(b.angular));
  if (target.size() != static_cast<std::size_t>(channels) * sx * sy * count)
    throw std::logic_error("pair packing shape");
}

template <class Real, bool scalar>
inline void ExecutePauli(
    const PreparedPauli& p,
    std::span<std::conditional_t<scalar, Real, double>> out,
    std::span<std::byte> work, WriteMode mode) {
  using PauliBuffer = PreparedPauli::Buffer;
  const bool add = mode == WriteMode::Add;
  if (p.empty_) {
    if (!add)
      std::fill(out.begin(), out.end(), 0.);
    return;
  }
  const auto& a = *p.shells_[0];
  const auto& b = *p.shells_[1];
  const auto& c = *p.shells_[2];
  const auto& d = *p.shells_[3];
  auto la = p.Get<Real>(PauliBuffer::kLeftAxes, work);
  auto ra = p.Get<Real>(PauliBuffer::kRightAxes, work);
  auto axes = p.Get<Real>(PauliBuffer::kDerivativeAxes, work);
  auto cart = p.Get<Real>(PauliBuffer::kCartesian, work);
  auto projection = p.Get<Real>(PauliBuffer::kProjection, work);
  auto left = p.Get<Real>(PauliBuffer::kLeft, work);
  auto right = p.Get<Real>(PauliBuffer::kRight, work);
  auto geometry = p.Get<Real>(PauliBuffer::kGeometry, work);
  auto kernel = p.Get<Real>(PauliBuffer::kKernel, work);
  auto intermediate = p.Get<Real>(PauliBuffer::kIntermediate, work);
  auto primitive = p.Get<Real>(PauliBuffer::kPrimitive, work);
  const bool direct = p.ctrs_ == 1 && p.right_pairs_ == 1 &&
                      p.primitives_[0] == 1 && p.primitives_[1] == 1;
  // One primitive owns the complete block; GEMM overwrites its accumulator.
  auto sum = direct ? primitive : p.Get<Real>(PauliBuffer::kAccumulation, work);
  auto error = p.Get<Real>(PauliBuffer::kError, work);
  auto ket = p.Get<Real>(PauliBuffer::kKetTerm, work);
  auto ket_error = p.Get<Real>(PauliBuffer::kKetError, work);
  auto scaled = p.Get<double>(PauliBuffer::kScaledRadial, work);
  if (!direct)
    std::fill(sum.begin(), sum.end(), Real(0));
  std::fill(error.begin(), error.end(), Real(0));
  std::optional<RTable<Real, std::span<Real>>> table;
  std::optional<RTable<long double, std::span<long double>>> precise;
  if (p.contract_ket_)
    precise.emplace(p.maximum_, 0,
                    p.Get<long double>(PauliBuffer::kPreciseRadial, work));
  else
    table.emplace(p.maximum_, 0, p.Get<Real>(PauliBuffer::kRadial, work));
  const int lo = p.angular_[0] + p.angular_[1] + 2;
  const int ro = p.angular_[2] + p.angular_[3] + (p.channels_b_ == 4 ? 2 : 0);
  const auto lh = PowersFor(lo, false), rh = PowersFor(ro, false);
  const auto prepare_pair = [&](const Pair<Real>& pair, const Shell& x, int ix,
                                const Shell& y, int iy, bool derivative,
                                int hcount, std::span<Real> target) {
    if (derivative)
      PauliPairInto<PairMode::kDoubleDerivative>(
          pair, x, ix, y, iy, hcount, target, axes, cart, projection);
    else
      PauliPairInto<PairMode::kScalar>(pair, x, ix, y, iy, hcount, target, axes,
                                       cart, projection);
  };
  const auto right_size = static_cast<std::size_t>(p.right_rows_) * p.hcd_;
  const auto make_right = [&](std::size_t index, std::size_t slot) {
    const int ic = static_cast<int>(index / d.exponents.size()),
              id = static_cast<int>(index % d.exponents.size());
    const int extra = p.channels_b_ == 4;
    const Pair<Real> pair(c, ic, d, id, extra, extra, ra);
    prepare_pair(pair, c, ic, d, id, extra, p.hcd_,
                 right.subspan(slot * right_size, right_size));
    geometry[slot * 5] = pair.exponent;
    geometry[slot * 5 + 1] = pair.amplitude;
    const auto shift = PairShift(pair, c, d, id);
    std::copy(shift.begin(), shift.end(), geometry.begin() + slot * 5 + 2);
  };
  const auto exact_geometry = [](const Shell& x, int ix, const Shell& y,
                                 int iy) {
    std::array<long double, 5> data{};
    const long double alpha = x.exponents[ix], beta = y.exponents[iy];
    data[0] = alpha + beta;
    const long double ratio = beta / data[0];
    long double distance2 = 0;
    for (int u = 0; u < 3; ++u) {
      const long double delta =
          static_cast<long double>(x.center[u]) - y.center[u];
      distance2 += delta * delta;
      data[u + 2] = -ratio * delta;
    }
    data[1] = std::exp(-alpha * beta / data[0] * distance2);
    return data;
  };
  const auto gemm = [&](BlasOperation trans, int m, int n, int k, const Real* x,
                        int ldx, const Real* y, int ldy, Real* z, int ldz) {
    if (!BlasGemm(BlasOperation::kNone, trans, m, n, k, Real(1), x, ldx, y, ldy,
                  Real(0), z, ldz))
      throw std::runtime_error("Pauli BLAS dimensions/backend failure");
  };
  const auto panel = p.capacity_ ? p.capacity_ : p.right_pairs_;
  for (std::size_t begin = 0; begin < p.right_pairs_;
       begin += std::min(panel, p.right_pairs_ - begin)) {
    const auto end = begin + std::min(panel, p.right_pairs_ - begin);
    if (p.capacity_)
      for (auto q = begin; q < end; ++q)
        make_right(q, q - begin);
    for (int ia = 0; ia < static_cast<int>(a.exponents.size()); ++ia) {
      for (int ib = 0; ib < static_cast<int>(b.exponents.size()); ++ib) {
        const Pair<Real> pair(a, ia, b, ib, 1, 1, la);
        const auto shift = PairShift(pair, a, b, ib);
        prepare_pair(pair, a, ia, b, ib, true, p.hab_, left);
        if (p.contract_ket_) {
          std::fill(intermediate.begin(), intermediate.end(), Real(0));
          std::fill(ket_error.begin(), ket_error.end(), Real(0));
        }
        for (auto q = begin; q < end; ++q) {
          const auto slot = p.capacity_ ? q - begin : 0;
          if (!p.capacity_)
            make_right(q, 0);
          const int ic = static_cast<int>(q / d.exponents.size()),
                    id = static_cast<int>(q % d.exponents.size());
          const auto e = geometry.subspan(slot * 5, 5);
          const auto re = right.subspan(slot * right_size, right_size);
          if (p.contract_ket_) {
            const auto pg = exact_geometry(a, ia, b, ib),
                       qg = exact_geometry(c, ic, d, id);
            std::array<long double, 3> delta{};
            for (int u = 0; u < 3; ++u)
              delta[u] = (static_cast<long double>(a.center[u]) - c.center[u]) +
                         (pg[u + 2] - qg[u + 2]);
            precise->Reset(
                pg[0] * qg[0] / (pg[0] + qg[0]), delta,
                std::min<long double>(p.accuracy_.boys_tolerance, 1e-18L));
            const long double prefactor =
                34.986836655249725692525643359743107557510223563488L * pg[1] *
                qg[1] / (pg[0] * qg[0] * std::sqrt(pg[0] + qg[0]));
            const auto compact = precise->Compact();
            for (std::size_t i = 0; i < compact.size(); ++i)
              scaled[i] = static_cast<double>(prefactor * compact[i]);
            for (int i = 0; i < p.hab_; ++i)
              for (int j = 0; j < p.hcd_; ++j) {
                const auto index = RMapEntry(p.maximum_, lh[i], rh[j]);
                kernel[static_cast<std::size_t>(i) * p.hcd_ + j] =
                    (index & 0x8000 ? -1. : 1.) * scaled[index & 0x7fff];
              }
            gemm(BlasOperation::kTranspose, p.hab_, p.right_rows_, p.hcd_,
                 kernel.data(), p.hcd_, re.data(), p.hcd_, ket.data(),
                 p.right_rows_);
            if constexpr (std::is_same_v<Real, double>)
              AccumulateProduct(ket, intermediate, ket_error,
                                c.coefficients[ic], d.coefficients[id]);
            continue;
          }
          const Real rho = pair.exponent * e[0] / (pair.exponent + e[0]);
          std::array<Real, 3> delta{};
          for (int u = 0; u < 3; ++u)
            delta[u] =
                (Real(a.center[u]) - Real(c.center[u])) + (shift[u] - e[u + 2]);
          table->template Reset<true>(rho, delta, p.accuracy_.boys_tolerance);
          const Real prefactor =
              Real(2) * std::pow(std::numbers::pi_v<Real>, Real(2.5)) *
              pair.amplitude * e[1] /
              (pair.exponent * e[0] * std::sqrt(pair.exponent + e[0]));
          table->Expand(kernel, lo, ro, prefactor);
          gemm(BlasOperation::kNone, p.left_rows_, p.hcd_, p.hab_, left.data(),
               p.hab_, kernel.data(), p.hcd_, intermediate.data(), p.hcd_);
          gemm(BlasOperation::kTranspose, p.left_rows_, p.right_rows_, p.hcd_,
               intermediate.data(), p.hcd_, re.data(), p.hcd_, primitive.data(),
               p.right_rows_);
          for (int ca = 0; ca < a.contractions; ++ca)
            for (int cb = 0; cb < b.contractions; ++cb) {
              const Real ab = Real(a.coefficients[static_cast<std::size_t>(ca) *
                                                      a.exponents.size() +
                                                  ia]) *
                              Real(b.coefficients[static_cast<std::size_t>(cb) *
                                                      b.exponents.size() +
                                                  ib]);
              for (int cc = 0; cc < c.contractions; ++cc)
                for (int dc = 0; dc < d.contractions; ++dc) {
                  const Real cd =
                      Real(c.coefficients[static_cast<std::size_t>(cc) *
                                              c.exponents.size() +
                                          ic]) *
                      Real(d.coefficients[static_cast<std::size_t>(dc) *
                                              d.exponents.size() +
                                          id]);
                  const Real weight = ab * cd;
                  if (weight == 0) {
                    if (direct)
                      std::fill(primitive.begin(), primitive.end(), Real(0));
                    continue;
                  }
                  const auto ctr =
                      ((static_cast<std::size_t>(ca) * b.contractions + cb) *
                           c.contractions +
                       cc) *
                          d.contractions +
                      dc;
                  auto dest =
                      sum.subspan(ctr * primitive.size(), primitive.size());
                  if (direct) {
                    for (std::size_t i = 0; i < dest.size(); ++i)
                      dest[i] = Real(0) + weight * primitive[i];
                  } else {
                    for (std::size_t i = 0; i < dest.size(); ++i)
                      dest[i] += weight * primitive[i];
                  }
                }
            }
        }
        if (p.contract_ket_) {
          for (std::size_t i = 0; i < intermediate.size(); ++i)
            intermediate[i] += ket_error[i];
          gemm(BlasOperation::kNone, p.left_rows_, p.right_rows_, p.hab_,
               left.data(), p.hab_, intermediate.data(), p.right_rows_,
               primitive.data(), p.right_rows_);
          if constexpr (std::is_same_v<Real, double>)
            AccumulateProduct(primitive, sum, error, a.coefficients[ia],
                              b.coefficients[ib]);
        }
      }
    }
  }
  if (p.contract_ket_)
    for (std::size_t i = 0; i < sum.size(); ++i)
      sum[i] += error[i];
  const auto spatial = p.output_ / (4 * p.channels_b_);
  const auto merge = [&]<bool kAdd>() {
    for (int ca = 0; ca < a.contractions; ++ca)
      for (int cb = 0; cb < b.contractions; ++cb)
        for (int cc = 0; cc < c.contractions; ++cc)
          for (int dc = 0; dc < d.contractions; ++dc) {
            const auto ctr =
                ((static_cast<std::size_t>(ca) * b.contractions + cb) *
                     c.contractions +
                 cc) *
                    d.contractions +
                dc;
            for (int u = 0; u < (scalar ? 1 : 4); ++u)
              for (int v = 0; v < (scalar ? 1 : p.channels_b_); ++v)
                for (int i = 0; i < p.pure_[0]; ++i)
                  for (int j = 0; j < p.pure_[1]; ++j)
                    for (int k = 0; k < p.pure_[2]; ++k)
                      for (int l = 0; l < p.pure_[3]; ++l) {
                        const auto row =
                            (static_cast<std::size_t>(u) * p.pure_[0] + i) *
                                p.pure_[1] +
                            j;
                        const auto col =
                            (static_cast<std::size_t>(v) * p.pure_[2] + k) *
                                p.pure_[3] +
                            l;
                        const auto component =
                            (u + 3) % 4 +
                            (p.channels_b_ == 4 ? 4 * ((v + 3) % 4) : 0);
                        const auto offset =
                            (((static_cast<std::size_t>(ca) * p.pure_[0] + i) *
                                  p.shape_[1] +
                              static_cast<std::size_t>(cb) * p.pure_[1] + j) *
                                 p.shape_[2] +
                             static_cast<std::size_t>(cc) * p.pure_[2] + k) *
                                p.shape_[3] +
                            static_cast<std::size_t>(dc) * p.pure_[3] + l;
                        using Output = std::conditional_t<scalar, Real, double>;
                        const Output value =
                            static_cast<Output>(sum[ctr * primitive.size() +
                                                    row * p.right_rows_ + col]);
                        const auto index =
                            scalar ? offset : component * spatial + offset;
                        if constexpr (kAdd)
                          out[index] += value;
                        else
                          out[index] = value;
                      }
          }
  };
  if (add)
    merge.template operator()<true>();
  else
    merge.template operator()<false>();
}

constexpr bool MagneticPauli(Operator op) {
  switch (op) {
    case Operator::GauntLSLS:
    case Operator::GauntLSSL:
    case Operator::GauntSLLS:
    case Operator::GauntSLSL:
    case Operator::BreitLSLS:
    case Operator::BreitLSSL:
    case Operator::BreitSLLS:
    case Operator::BreitSLSL:
      return true;
    default:
      return false;
  }
}
constexpr int MagneticPermutation(Operator op) {
  switch (op) {
    case Operator::GauntLSLS:
    case Operator::BreitLSLS:
      return 0;
    case Operator::GauntLSSL:
    case Operator::BreitLSSL:
      return 1;
    case Operator::GauntSLLS:
    case Operator::BreitSLLS:
      return 2;
    case Operator::GauntSLSL:
    case Operator::BreitSLSL:
      return 3;
    default:
      throw std::invalid_argument("Magnetic Pauli operator");
  }
}
constexpr bool MagneticBreit(Operator op) {
  return op == Operator::BreitLSLS || op == Operator::BreitLSSL ||
         op == Operator::BreitSLLS || op == Operator::BreitSLSL;
}
inline constexpr std::array<std::array<int, 2>, 6> kMagneticTensorAxes{
    {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}}};
constexpr int MagneticEpsilon(int u, int v, int w) {
  return u == v || u == w || v == w ? 0 : (v - u + 3) % 3 == 1 ? 1 : -1;
}
constexpr int MagneticCurrent(bool bra, int u, int a, int p) {
  return p == 3 ? int(u == a) : (bra ? -1 : 1) * MagneticEpsilon(u, a, p);
}
struct MagneticMapTerm {
  std::uint8_t component, a, b;
  std::int8_t factor;
};
struct MagneticMap {
  std::array<MagneticMapTerm, 144> terms{};
  std::size_t size = 0;
};
// Last index0 is Gaunt delta_uv;1..6 are symmetric Breit tensor components.
inline constexpr auto kMagneticMaps = []() consteval {
  std::array<std::array<MagneticMap, 7>, 4> result{};
  for (int mode = 0; mode < 4; ++mode) {
    const bool bra_left = mode >= 2, bra_right = (mode % 2) != 0;
    const int phase = -(bra_left ? 1 : -1) * (bra_right ? 1 : -1);
    for (int tensor = 0; tensor < 7; ++tensor) {
      auto& map = result[mode][tensor];
      for (int q = 0; q < 4; ++q)
        for (int p = 0; p < 4; ++p)
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
              int value = 0;
              for (int u = 0; u < 3; ++u)
                for (int v = 0; v < 3; ++v) {
                  const bool active =
                      tensor == 0
                          ? u == v
                          : ((u == kMagneticTensorAxes[tensor - 1][0] &&
                              v == kMagneticTensorAxes[tensor - 1][1]) ||
                             (v == kMagneticTensorAxes[tensor - 1][0] &&
                              u == kMagneticTensorAxes[tensor - 1][1]));
                  if (active)
                    value += phase * MagneticCurrent(bra_left, u, a, p) *
                             MagneticCurrent(bra_right, v, b, q);
                }
              if (value)
                map.terms[map.size++] = {static_cast<std::uint8_t>(p + 4 * q),
                                         static_cast<std::uint8_t>(a),
                                         static_cast<std::uint8_t>(b),
                                         static_cast<std::int8_t>(value)};
            }
    }
  }
  return result;
}();

template <class Real>
void ExecuteMagneticPauli(const PreparedPauli&, std::span<double>,
                          std::span<std::byte>, WriteMode);

template <class Real>
PreparedPauli MakeMagneticPauliShape(Operator op,
                                     const std::array<ShellShape, 4>& shapes,
                                     Accuracy accuracy) {
  using Buffer = PreparedPauli::Buffer;
  const int mode = MagneticPermutation(op);
  const bool breit = MagneticBreit(op), bra_left = mode >= 2,
             bra_right = mode % 2 != 0;
  PreparedPauli p =
      MakePauliShape<Real>(Operator::CoulombSSSS, shapes, accuracy);
  p.op_ = op;
  p.execute_ = &ExecuteMagneticPauli<Real>;
  p.contract_ket_ = false;
  p.bytes_ = 0;
  p.buffers_ = {};
  const int lo = p.angular_[0] + p.angular_[1] + 1;
  const int ro = p.angular_[2] + p.angular_[3] + 1;
  p.maximum_ = lo + ro + (breit ? 2 : 0);
  p.hab_ = HermiteCount(lo);
  p.hcd_ = HermiteCount(ro);
  p.left_rows_ = 3 * p.pure_[0] * p.pure_[1];
  p.right_rows_ = 3 * p.pure_[2] * p.pure_[3];
  const auto right_size = PauliProduct(p.right_rows_, p.hcd_);
  p.capacity_ = std::min(
      p.right_pairs_,
      kPairCacheLimit / PauliProduct(PauliSum(right_size, 5), sizeof(Real)));
  if (p.primitives_[0] == 1 && p.primitives_[1] == 1 &&
      p.capacity_ != p.right_pairs_)
    p.capacity_ = 0;
  const auto axis_size = [&](int side, bool bra, int order) {
    return PauliProduct(3 * (p.angular_[side] + int(bra) + 1) *
                            (p.angular_[side + 1] + int(!bra) + 1),
                        order + 1);
  };
  const auto derivative_size =
      std::max((p.angular_[0] + 1) * (p.angular_[1] + 1) * (lo + 1),
               (p.angular_[2] + 1) * (p.angular_[3] + 1) * (ro + 1));
  const auto cartesian =
      std::max(PauliProduct(3 * p.cart_[0] * p.cart_[1], p.hab_),
               PauliProduct(3 * p.cart_[2] * p.cart_[3], p.hcd_));
  p.Reserve<Real>(Buffer::kLeftAxes, axis_size(0, bra_left, lo));
  p.Reserve<Real>(Buffer::kRightAxes, axis_size(2, bra_right, ro));
  p.Reserve<Real>(Buffer::kDerivativeAxes, 3 * derivative_size);
  p.Reserve<Real>(Buffer::kCartesian, cartesian);
  p.Reserve<Real>(Buffer::kProjection, cartesian);
  p.Reserve<Real>(Buffer::kLeft, PauliProduct(p.left_rows_, p.hab_));
  p.Reserve<Real>(
      Buffer::kRight,
      PauliProduct(std::max(p.capacity_, std::size_t{1}), right_size));
  p.Reserve<Real>(Buffer::kGeometry, 5 * std::max(p.capacity_, std::size_t{1}));
  p.Reserve<Real>(Buffer::kRadial, (breit ? 3 : 1) * HermiteCount(p.maximum_));
  p.Reserve<Real>(Buffer::kKernel, PauliProduct(p.hab_, p.hcd_));
  p.Reserve<Real>(Buffer::kIntermediate, PauliProduct(p.left_rows_, p.hcd_));
  p.Reserve<Real>(Buffer::kPrimitive,
                  PauliProduct(p.left_rows_, p.right_rows_));
  p.Reserve<Real>(Buffer::kAccumulation, p.output_);
  p.Reserve<std::uint16_t>(Buffer::kMapping, PauliProduct(p.hab_, p.hcd_));
  p.Reserve<Real>(Buffer::kTensor, breit ? 6 * HermiteCount(lo + ro) : 0);
  p.bytes_ = PauliSum(p.bytes_, 63) & ~std::size_t{63};
  return p;
}

template <class Real>
PreparedPauli BindMagneticPauli(Operator op,
                                const std::array<const Shell*, 4>& shells,
                                Accuracy accuracy) {
  std::array<ShellShape, 4> shapes;
  for (std::size_t a = 0; a < 4; ++a) {
    if (!shells[a])
      throw std::invalid_argument("Null magnetic shell");
    Validate(*shells[a]);
    shapes[a] = {shells[a]->angular, shells[a]->exponents.size(),
                 shells[a]->contractions};
  }
  auto p = MakeMagneticPauliShape<Real>(op, shapes, accuracy);
  p.shells_ = shells;
  for (std::size_t a = 0; a < 4; ++a) {
    const auto& s = *shells[a];
    p.bindings_[2 * a] = s.exponents.data();
    p.bindings_[2 * a + 1] = s.coefficients.data();
    p.empty_ |= std::all_of(s.coefficients.begin(), s.coefficients.end(),
                            [](double x) { return x == 0; });
  }
  if (p.empty_) {
    p.bytes_ = 0;
    p.buffers_ = {};
  } else if constexpr (std::is_same_v<Real, double>) {
    if (p.maximum_ > 25)
      p.shared_bytes_ =
          BoysInterpolationTable<28>().size() * sizeof(BoysPolynomial);
  }
  return p;
}

template <class Real>
void ExecuteMagneticPauli(const PreparedPauli& p, std::span<double> out,
                          std::span<std::byte> work, WriteMode mode) {
  using Buffer = PreparedPauli::Buffer;
  if (p.empty_) {
    if (mode == WriteMode::Assign)
      std::fill(out.begin(), out.end(), 0.);
    return;
  }
  const int permutation = MagneticPermutation(p.op_);
  const bool breit = MagneticBreit(p.op_), bra_left = permutation >= 2,
             bra_right = permutation % 2 != 0;
  const auto& a = *p.shells_[0];
  const auto& b = *p.shells_[1];
  const auto& c = *p.shells_[2];
  const auto& d = *p.shells_[3];
  const int lo = a.angular + b.angular + 1, ro = c.angular + d.angular + 1;
  const int kernel_order = lo + ro, tensor_size = HermiteCount(kernel_order);
  const int ab = p.pure_[0] * p.pure_[1], cd = p.pure_[2] * p.pure_[3];
  const auto spatial = PauliProduct(ab, cd);
  auto left_axes = p.Get<Real>(Buffer::kLeftAxes, work);
  auto right_axes = p.Get<Real>(Buffer::kRightAxes, work);
  auto axes = p.Get<Real>(Buffer::kDerivativeAxes, work);
  auto cart = p.Get<Real>(Buffer::kCartesian, work);
  auto projection = p.Get<Real>(Buffer::kProjection, work);
  auto left = p.Get<Real>(Buffer::kLeft, work);
  auto right = p.Get<Real>(Buffer::kRight, work);
  auto geometry = p.Get<Real>(Buffer::kGeometry, work);
  auto kernel = p.Get<Real>(Buffer::kKernel, work);
  auto intermediate = p.Get<Real>(Buffer::kIntermediate, work);
  auto primitive = p.Get<Real>(Buffer::kPrimitive, work);
  auto sum = p.Get<Real>(Buffer::kAccumulation, work);
  auto mapping = p.Get<std::uint16_t>(Buffer::kMapping, work);
  auto tensors = p.Get<Real>(Buffer::kTensor, work);
  RTable<Real, std::span<Real>> table(p.maximum_, breit ? 2 : 0,
                                      p.Get<Real>(Buffer::kRadial, work));
  const auto lh = PowersFor(lo, false), rh = PowersFor(ro, false);
  for (int i = 0; i < p.hab_; ++i)
    for (int j = 0; j < p.hcd_; ++j)
      mapping[static_cast<std::size_t>(i) * p.hcd_ + j] =
          RMapEntry(kernel_order, lh[i], rh[j]);
  const auto dispatch_prepare =
      [&](bool bra, const Pair<Real>& pair, const Shell& x, int ix,
          const Shell& y, int iy, int hcount, std::span<Real> target) {
        if (bra)
          PauliPairInto<PairMode::kCurrentBra>(pair, x, ix, y, iy, hcount,
                                               target, axes, cart, projection);
        else
          PauliPairInto<PairMode::kCurrentKet>(pair, x, ix, y, iy, hcount,
                                               target, axes, cart, projection);
      };
  const auto right_size = static_cast<std::size_t>(p.right_rows_) * p.hcd_;
  const auto make_right = [&](std::size_t index, std::size_t slot) {
    const int ic = static_cast<int>(index / d.exponents.size()),
              id = static_cast<int>(index % d.exponents.size());
    const Pair<Real> pair(c, ic, d, id, bra_right, !bra_right, right_axes);
    dispatch_prepare(bra_right, pair, c, ic, d, id, p.hcd_,
                     right.subspan(slot * right_size, right_size));
    geometry[slot * 5] = pair.exponent;
    geometry[slot * 5 + 1] = pair.amplitude;
    const auto shift = PairShift(pair, c, d, id);
    std::copy(shift.begin(), shift.end(), geometry.begin() + slot * 5 + 2);
  };
  const auto gemm = [&](BlasOperation trans, int m, int n, int k, const Real* x,
                        int ldx, const Real* y, int ldy, Real* z, int ldz) {
    if (!BlasGemm(BlasOperation::kNone, trans, m, n, k, Real(1), x, ldx, y, ldy,
                  Real(0), z, ldz))
      throw std::runtime_error("Magnetic Pauli GEMM");
  };
  std::fill(sum.begin(), sum.end(), Real(0));
  const auto panel = p.capacity_ ? p.capacity_ : p.right_pairs_;
  for (std::size_t begin = 0; begin < p.right_pairs_;
       begin += std::min(panel, p.right_pairs_ - begin)) {
    const auto end = begin + std::min(panel, p.right_pairs_ - begin);
    if (p.capacity_)
      for (auto q = begin; q < end; ++q)
        make_right(q, q - begin);
    for (std::size_t ia = 0; ia < a.exponents.size(); ++ia)
      for (std::size_t ib = 0; ib < b.exponents.size(); ++ib) {
        const Pair<Real> pair(a, static_cast<int>(ia), b, static_cast<int>(ib),
                              bra_left, !bra_left, left_axes);
        const auto shift = PairShift(pair, a, b, static_cast<int>(ib));
        dispatch_prepare(bra_left, pair, a, static_cast<int>(ia), b,
                         static_cast<int>(ib), p.hab_, left);
        for (auto q = begin; q < end; ++q) {
          const auto slot = p.capacity_ ? q - begin : 0;
          if (!p.capacity_)
            make_right(q, 0);
          const auto e = geometry.subspan(slot * 5, 5);
          const auto re = right.subspan(slot * right_size, right_size);
          std::array<Real, 3> delta;
          for (int u = 0; u < 3; ++u)
            delta[u] =
                (Real(a.center[u]) - Real(c.center[u])) + (shift[u] - e[u + 2]);
          const Real rho = pair.exponent * e[0] / (pair.exponent + e[0]);
          table.template Reset<true>(rho, delta, p.accuracy_.boys_tolerance);
          const Real prefactor =
              Real(2) * std::pow(std::numbers::pi_v<Real>, Real(2.5)) *
              pair.amplitude * e[1] /
              (pair.exponent * e[0] * std::sqrt(pair.exponent + e[0]));
          if (breit) {
            for (int x = 0; x <= kernel_order; ++x)
              for (int y = 0; y <= kernel_order - x; ++y)
                for (int z = 0; z <= kernel_order - x - y; ++z) {
                  const Powers powers{x, y, z};
                  const auto index = RMapOffset(kernel_order, powers);
                  [&]<std::size_t... t>(std::index_sequence<t...>) {
                    ((tensors[t * tensor_size + index] =
                          Real(-.5) *
                          ((kMagneticTensorAxes[t][0] ==
                                    kMagneticTensorAxes[t][1]
                                ? table.Get(powers[0], powers[1], powers[2])
                                : Real(0)) +
                           TensorR(table, powers,
                                   std::integral_constant<
                                       int, kMagneticTensorAxes[t][0]>{},
                                   std::integral_constant<
                                       int, kMagneticTensorAxes[t][1]>{},
                                   delta, rho))),
                     ...);
                  }(std::make_index_sequence<6>{});
                }
          }
          for (int t = 0; t < (breit ? 6 : 1); ++t) {
            const auto radial =
                breit ? tensors.subspan(t * tensor_size, tensor_size)
                      : table.Compact();
            if constexpr (std::is_same_v<Real, double>)
              ExpandRMatrix(mapping, radial.data(), kernel.data(), prefactor);
            else
              for (std::size_t i = 0; i < mapping.size(); ++i)
                kernel[i] = (mapping[i] & 0x8000 ? -prefactor : prefactor) *
                            radial[mapping[i] & 0x7fff];
            gemm(BlasOperation::kNone, p.left_rows_, p.hcd_, p.hab_,
                 left.data(), p.hab_, kernel.data(), p.hcd_,
                 intermediate.data(), p.hcd_);
            gemm(BlasOperation::kTranspose, p.left_rows_, p.right_rows_, p.hcd_,
                 intermediate.data(), p.hcd_, re.data(), p.hcd_,
                 primitive.data(), p.right_rows_);
            const auto& map = kMagneticMaps[permutation][breit ? t + 1 : 0];
            const auto ic = q / d.exponents.size(), id = q % d.exponents.size();
            for (int ca = 0; ca < a.contractions; ++ca)
              for (int cb = 0; cb < b.contractions; ++cb)
                for (int cc = 0; cc < c.contractions; ++cc)
                  for (int dc = 0; dc < d.contractions; ++dc) {
                    const Real weight =
                        (Real(a.coefficients[ca * a.exponents.size() + ia]) *
                         Real(b.coefficients[cb * b.exponents.size() + ib])) *
                        (Real(c.coefficients[cc * c.exponents.size() + ic]) *
                         Real(d.coefficients[dc * d.exponents.size() + id]));
                    if (weight == 0)
                      continue;
                    const auto ctr =
                        ((static_cast<std::size_t>(ca) * b.contractions + cb) *
                             c.contractions +
                         cc) *
                            d.contractions +
                        dc;
                    for (std::size_t m = 0; m < map.size; ++m) {
                      const auto term = map.terms[m];
                      auto dest = sum.subspan(
                          (ctr * 16 + term.component) * spatial, spatial);
                      const Real factor = weight * Real(term.factor);
                      for (int i = 0; i < ab; ++i) {
                        const auto* from = primitive.data() +
                                           (term.a * ab + i) * p.right_rows_ +
                                           term.b * cd;
                        for (int j = 0; j < cd; ++j)
                          dest[static_cast<std::size_t>(i) * cd + j] +=
                              factor * from[j];
                      }
                    }
                  }
          }
        }
      }
  }
  const auto full_spatial = p.output_ / 16;
  for (int ca = 0; ca < a.contractions; ++ca)
    for (int cb = 0; cb < b.contractions; ++cb)
      for (int cc = 0; cc < c.contractions; ++cc)
        for (int dc = 0; dc < d.contractions; ++dc) {
          const auto ctr =
              ((static_cast<std::size_t>(ca) * b.contractions + cb) *
                   c.contractions +
               cc) *
                  d.contractions +
              dc;
          for (int component = 0; component < 16; ++component)
            for (int i = 0; i < p.pure_[0]; ++i)
              for (int j = 0; j < p.pure_[1]; ++j)
                for (int k = 0; k < p.pure_[2]; ++k)
                  for (int l = 0; l < p.pure_[3]; ++l) {
                    const auto local =
                        ((static_cast<std::size_t>(i) * p.pure_[1] + j) *
                             p.pure_[2] +
                         k) *
                            p.pure_[3] +
                        l;
                    const auto global =
                        (((static_cast<std::size_t>(ca) * p.pure_[0] + i) *
                              p.shape_[1] +
                          cb * p.pure_[1] + j) *
                             p.shape_[2] +
                         cc * p.pure_[2] + k) *
                            p.shape_[3] +
                        dc * p.pure_[3] + l;
                    const double value = static_cast<double>(
                        sum[(ctr * 16 + component) * spatial + local]);
                    if (mode == WriteMode::Add)
                      out[component * full_spatial + global] += value;
                    else
                      out[component * full_spatial + global] = value;
                  }
        }
}

}  // namespace mdgint
#endif
