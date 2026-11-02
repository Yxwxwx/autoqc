#ifndef AUTOQC_SCF_X2CCORR_HPP
#define AUTOQC_SCF_X2CCORR_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>

#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

// Equation (8), JCTC 2026, DOI 10.1021/acs.jctc.6c00321, in vacuum ordering.
// All arrays must describe the SAME orthonormal active MO basis. These raw
// views do not establish orbital identity or select an electronic reference.
// g is unantisymmetrized chemists' (pq|rs), D[p,q]=<a_q† a_p>.
// Writes dg=g4-gnr, dh=-V[dg,D], returns dc=Tr(D V)/2. Add all three to
// the corresponding MMF Hamiltonian; do not add dh/dc again to a frozen-core
// Hamiltonian already constructed with g4. D=0 gives the active-vacuum case.
// Caller owns all storage. No allocation/workspace. Preflight errors preserve
// outputs; overflow during arithmetic may leave outputs invalid.
inline double X2CCorrNormalOrderInto(
    NDArray<const std::complex<double>, 4> g4,
    NDArray<const std::complex<double>, 4> gnr,
    NDArray<const std::complex<double>, 2> density,
    NDArray<std::complex<double>, 4> delta_g,
    NDArray<std::complex<double>, 2> delta_h) {
  using C = std::complex<double>;
  const auto n = density.shape()[0];
  const std::array shape{n, n, n, n};
  const std::array matrix{n, n};
  ArrayRequire(!g4.IsDistributed() && !gnr.IsDistributed() &&
                   !density.IsDistributed() && !delta_g.IsDistributed() &&
                   !delta_h.IsDistributed() && !delta_g.IsConjugated() &&
                   !delta_h.IsConjugated() &&
                   std::ranges::equal(g4.shape(), shape) &&
                   std::ranges::equal(gnr.shape(), shape) &&
                   std::ranges::equal(delta_g.shape(), shape) &&
                   std::ranges::equal(density.shape(), matrix) &&
                   std::ranges::equal(delta_h.shape(), matrix),
               ArrayErrorCode::kLayout);
  ArrayCheckOutput(delta_g, g4, gnr, density, delta_h);
  ArrayCheckOutput(delta_h, g4, gnr, density);
  double scale = 0, defect = 0;
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      const auto d = density.At({p, q});
      const auto error = std::abs(d - std::conj(density.At({q, p})));
      ArrayRequire(std::isfinite(std::abs(d)) && std::isfinite(error),
                   ArrayErrorCode::kNumeric);
      scale = std::max(scale, std::abs(d));
      defect = std::max(defect, error);
    }
  }
  ArrayRequire(defect <= 1e-11 * std::max(1., scale), ArrayErrorCode::kNumeric);
  // Complex pair exchange and conjugate simultaneous reversal, not real s8.
  for (const auto& g : {g4, gnr}) {
    scale = 0;
    defect = 0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t s = 0; s < n; ++s) {
            const auto value = g.At({p, q, r, s});
            const auto pair = std::abs(value - g.At({r, s, p, q}));
            const auto hermitian =
                std::abs(value - std::conj(g.At({q, p, s, r})));
            ArrayRequire(std::isfinite(std::abs(value)) &&
                             std::isfinite(pair) && std::isfinite(hermitian),
                         ArrayErrorCode::kNumeric);
            scale = std::max(scale, std::abs(value));
            defect = std::max({defect, pair, hermitian});
          }
        }
      }
    }
    ArrayRequire(defect <= 1e-11 * std::max(1., scale),
                 ArrayErrorCode::kNumeric);
  }
  for (std::size_t i = 0; i < delta_g.Size(); ++i) {
    const auto value =
        g4.Read(g4.LinearOffset(i)) - gnr.Read(gnr.LinearOffset(i));
    ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kNumeric);
    delta_g.data()[delta_g.LinearOffset(i)] = value;
  }
  double constant = 0;
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      C value{};
      for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t s = 0; s < n; ++s) {
          value += (delta_g.At({p, q, r, s}) - delta_g.At({p, s, r, q})) *
                   density.At({s, r});
        }
      }
      ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kNumeric);
      delta_h.At({p, q}) = -value;
      constant += .5 * std::real(density.At({q, p}) * value);
    }
  }
  ArrayRequire(std::isfinite(constant), ArrayErrorCode::kNumeric);
  return constant;
}

}  // namespace autoqc
#endif
