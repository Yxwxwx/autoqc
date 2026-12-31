#ifndef AUTOQC_CI_DMRG_RDM_HPP
#define AUTOQC_CI_DMRG_RDM_HPP

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>

#include <core/integral_general.hpp>

#include "ci/dmrg.hpp"
#include "ci/rdm.hpp"
#include "ci/rdm_layout.hpp"
#include "utils/allocator.hpp"
#include "utils/combinatorics.hpp"

namespace autoqc {

// Block2 adds recoupling terms in raw operator order. Select exactly one
// physical coordinate per representative before accumulating any of its terms.
template <class T>
struct DMRGCanonicalSink {
  std::span<T> output;
  ICRDMStorageLayout layout;
  std::span<const std::uint64_t> site_to_active;
  std::size_t sites = 0, rank = 0, row_size = 0;
  double scale = 1.;

  bool adjoint = false;

  void Validate(std::size_t n, std::size_t k, bool owner) {
    sites = n;
    rank = k;
    const auto counts = ICRDMElements<T>(n, k, layout);
    ArrayRequire(output.size() == (owner ? counts[k] : 0),
                 ArrayErrorCode::kShape);
    ArrayRequire(site_to_active.empty() || site_to_active.size() == n,
                 ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < site_to_active.size(); ++i) {
      const auto prefix = site_to_active.first(i);
      ArrayRequire(
          site_to_active[i] < n &&
              std::ranges::find(prefix, site_to_active[i]) == prefix.end(),
          ArrayErrorCode::kLayout);
    }
    if constexpr (std::same_as<T, double>) {
      constexpr std::array factors{1., std::numbers::sqrt2, 2.,
                                   2. * std::numbers::sqrt2, 4.};
      scale = factors[k];
      if (k == 4 && layout == ICRDMStorageLayout::kPartialPacked) {
        row_size = MultisetCombinationCount(ArrayMultiply(n, n), 2);
        return;
      }
    } else if (layout == ICRDMStorageLayout::kFullPacked) {
      row_size = CombinationCount(n, k);
      return;
    }
    row_size = 1;
    for (std::size_t i = 0; i < k; ++i) {
      row_size = ArrayMultiply(row_size, n);
    }
  }

  void Add(std::uint64_t raw, T value) const {
    if (output.empty() || value == T{}) {
      return;
    }
    const auto next = [&] {
      const auto site = raw % sites;
      raw /= sites;
      return site_to_active.empty() ? site : site_to_active[site];
    };
    std::array<std::size_t, 4> q{}, p{};
    for (std::size_t i = 0; i < rank; ++i) {
      q[i] = next();
    }
    for (auto i = rank; i-- > 0;) {
      p[i] = next();
    }
    if constexpr (!std::same_as<T, double>) {
      if (adjoint) {
        p.swap(q);
        value = std::conj(value);
      }
    }
    std::size_t row = 0, col = 0;
    if constexpr (std::same_as<T, double>) {
      if (rank == 4 && layout != ICRDMStorageLayout::kDense) {
        std::array<std::size_t, 4> c{};
        for (std::size_t i = 0; i < 4; ++i) {
          c[i] = p[i] * sites + q[i];
        }
        if (c[0] > c[1] || c[2] > c[3]) {
          return;
        }
        row = c[0] + CIParticleCombination(c[1] + 1, 2);
        if (layout == ICRDMStorageLayout::kFullPacked) {
          if (c[1] > c[2]) {
            return;
          }
          col = row + CIParticleCombination(c[2] + 2, 3) +
                CIParticleCombination(c[3] + 3, 4);
          row = 0;
        } else {
          col = c[2] + CIParticleCombination(c[3] + 1, 2);
        }
        std::atomic_ref(output[row * row_size + col])
            .fetch_add(scale * value, std::memory_order_relaxed);
        return;
      }
    }
    for (std::size_t i = 0; i < rank; ++i) {
      if (!std::same_as<T, double> && layout != ICRDMStorageLayout::kDense) {
        if (i && p[i] <= p[i - 1]) {
          return;
        }
        row += CIParticleCombination(p[i], i + 1);
      } else {
        row = row * sites + p[i];
      }
      if (!std::same_as<T, double> &&
          layout == ICRDMStorageLayout::kFullPacked) {
        if (i && q[i] <= q[i - 1]) {
          return;
        }
        col += CIParticleCombination(q[i], i + 1);
      } else {
        col = col * sites + q[i];
      }
    }
    auto& dst = output[row * row_size + col];
    if constexpr (std::same_as<T, double>) {
      std::atomic_ref(dst).fetch_add(scale * value, std::memory_order_relaxed);
    } else {
      // std::complex guarantees array-oriented access to its two double
      // components.
      auto* parts = reinterpret_cast<double*>(&dst);
      std::atomic_ref(parts[0]).fetch_add(value.real(),
                                          std::memory_order_relaxed);
      std::atomic_ref(parts[1]).fetch_add(value.imag(),
                                          std::memory_order_relaxed);
    }
  }
  struct Entry {
    const DMRGCanonicalSink& sink;
    std::uint64_t raw;
    void operator+=(T value) const {
      sink.Add(raw, value);
    }
  };
  Entry operator[](std::uint64_t raw) const noexcept {
    return {*this, raw};
  }
};

template <block2::ElemOpTypes mode, class T>
DMRGNPDMProfile DMRGCanonicalRDMInto(
    DMRGSolver<mode, T>& solver, DMRGStateRoot bra, DMRGStateRoot ket,
    std::size_t degree, ICRDMStorageLayout layout, std::span<T> output,
    int root = 0, std::span<const std::uint64_t> site_to_active = {}) {
  DMRGCanonicalSink<T> sink{output, layout, site_to_active};
  if constexpr (!std::same_as<T, double>) {
    // For a mixed pair, use the accepted original as the native bra.
    // Scatter the Hermitian adjoint directly into the caller's indexing.
    sink.adjoint = bra.partner && !ket.partner;
    if (sink.adjoint) {
      std::swap(bra, ket);
    }
  }
  auto report = solver.CollectAcceptedNPDM(bra, ket, degree, sink, root);
  if constexpr (!std::same_as<T, double>) {
    if (sink.adjoint && degree == 0 && !output.empty()) {
      output.front() = std::conj(output.front());
    }
  }
  return report;
}

}  // namespace autoqc
#endif
#endif  // AUTOQC_CI_DMRG_RDM_HPP
