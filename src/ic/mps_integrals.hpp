#ifndef AUTOQC_IC_MPS_INTEGRALS_HPP
#define AUTOQC_IC_MPS_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

#include "ci/dmrg_occupation.hpp"
#include "ic/integrals.hpp"
#include "ic/spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"
#include "wick/multireference.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include <block2.hpp>
#endif

namespace autoqc {

constexpr DMRGChargeDefects ICMPSChargeDefects(ICSector sector) {
  const auto delta = ICSectorDeltaParticles(sector);
  return {as<std::size_t>(-delta[0]), as<std::size_t>(delta[2])};
}

template <LapackScalar T>
DMRGOccupation ICMPSOccupation(const ICMOIntegrals<T>& integrals) {
  const auto& dims = integrals.dims;
  return {dims.n_inactive, dims.n_active, dims.n_external,
          dims.n_active_electrons, ICMOIntegrals<T>::kSpinor ? 1UZ : 2UZ};
}

// Physical Hamiltonian with only true frozen orbitals integrated out.
// ERIs do not change under folding and remain in the supplied block source.
template <LapackScalar T>
struct ICMPSFrozenCore {
  double constant = 0.;
  Buffer<T> one_body;

  NDArray<const T, 2> OneBody(std::size_t orbitals) const {
    return NDArray<const T, 2>(one_body.Span(), {orbitals, orbitals});
  }
};

template <LapackScalar T>
ICMPSFrozenCore<T> ICMPSUnfoldInactive(const ICMOIntegrals<T>& integrals,
                                       Allocator allocator) {
  constexpr auto i = MROrbitalDomain::kInactive;
  constexpr std::array domains{i, MROrbitalDomain::kActive,
                               MROrbitalDomain::kExternal};
  constexpr bool spinor = ICMOIntegrals<T>::kSpinor;
  const auto n = integrals.dims.Total();
  const auto ni = integrals.dims.n_inactive;
  const auto fock = integrals.CoreFock();
  ICMPSFrozenCore<T> result{
      integrals.e_closed,
      AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, n))};
  for (auto p_domain : domains) {
    for (auto q_domain : domains) {
      const auto np = integrals.DomainExtent(p_domain);
      const auto nq = integrals.DomainExtent(q_domain);
      if (!np || !nq) {
        continue;
      }
      const auto op = integrals.DomainOffset(p_domain);
      const auto oq = integrals.DomainOffset(q_domain);
      NDArray<const T, 4> direct, exchange;
      if (ni) {
        if constexpr (spinor) {
          direct = integrals.ERIBlock(p_domain, i, q_domain, i);
        } else {
          direct = integrals.ERIBlock(p_domain, q_domain, i, i);
          exchange = integrals.ERIBlock(p_domain, i, i, q_domain);
        }
      }
      for (auto p = 0UZ; p < np; ++p) {
        for (auto q = 0UZ; q < nq; ++q) {
          T value = fock.At({op + p, oq + q});
          for (auto c = 0UZ; c < ni; ++c) {
            if constexpr (spinor) {
              value -= direct.At({p, c, q, c});
            } else {
              value -= 2. * direct.At({p, q, c, c}) - exchange.At({p, c, c, q});
            }
          }
          result.one_body.Data()[(op + p) * n + oq + q] = value;
        }
      }
    }
  }
  if (ni) {
    const auto g = integrals.ERIBlock(i, i, i, i);
    for (auto c = 0UZ; c < ni; ++c) {
      result.constant -= (spinor ? 1. : 2.) * std::real(fock.At({c, c}));
      for (auto d = 0UZ; d < ni; ++d) {
        if constexpr (spinor) {
          result.constant += .5 * std::real(g.At({c, d, c, d}));
        } else {
          result.constant += 2. * g.At({c, c, d, d}) - g.At({c, d, d, c});
        }
      }
    }
  }
  return result;
}

// Emit coherent Q_alpha H P_CAS words in the convention of
// DMRGResponseExpression. A word annihilating an E electron vanishes on CAS.
template <LapackScalar T, class Add>
void ICMPSForEachSourceWord(const ICMOIntegrals<T>& integrals,
                            const ICMPSFrozenCore<T>& frozen, ICSector sector,
                            Add&& add) {
  ArrayRequire(sector != ICSector::kReference, ArrayErrorCode::kLayout);
  constexpr auto e = MROrbitalDomain::kExternal;
  constexpr std::array domains{MROrbitalDomain::kInactive,
                               MROrbitalDomain::kActive, e};
  constexpr bool spinor = ICMOIntegrals<T>::kSpinor;
  const auto delta = ICSectorDeltaParticles(sector);
  const auto useful = [&]<std::size_t n>(std::array<MROrbitalDomain, n> ds) {
    std::array<int, 3> change{};
    for (auto k = 0UZ; k < n; ++k) {
      if (!integrals.DomainExtent(ds[k]) || (k >= n / 2 && ds[k] == e)) {
        return false;
      }
      change[MROrbitalDomainSlot(ds[k])] += k < n / 2 ? 1 : -1;
    }
    return change == delta;
  };
  const auto h = frozen.OneBody(integrals.dims.Total());
  const auto offset = [&](MROrbitalDomain d) {
    return integrals.DomainOffset(d);
  };
  for (auto a : domains) {
    for (auto b : domains) {
      if (useful(std::array{a, b})) {
        for (auto p = 0UZ; p < integrals.DomainExtent(a); ++p) {
          for (auto q = 0UZ; q < integrals.DomainExtent(b); ++q) {
            const std::array word{p + offset(a), q + offset(b)};
            add(word, h.At({word[0], word[1]}));
          }
        }
      }
      for (auto c : domains) {
        for (auto d : domains) {
          if (!useful(std::array{a, b, c, d})) {
            continue;
          }
          if constexpr (spinor) {
            // Choose one ordering in each antisymmetric pair.
            if (offset(a) > offset(b) || offset(c) > offset(d)) {
              continue;
            }
          }
          const auto g = [&] {
            if constexpr (spinor) {
              return integrals.ERIBlock(a, b, c, d);
            } else {
              return integrals.ERIBlock(a, c, b, d);
            }
          }();
          for (auto p = 0UZ; p < integrals.DomainExtent(a); ++p) {
            for (auto q = 0UZ; q < integrals.DomainExtent(b); ++q) {
              for (auto r = 0UZ; r < integrals.DomainExtent(c); ++r) {
                for (auto s = 0UZ; s < integrals.DomainExtent(d); ++s) {
                  const std::array word{p + offset(a), q + offset(b),
                                        s + offset(d), r + offset(c)};
                  if constexpr (spinor) {
                    if (word[0] < word[1] && word[3] < word[2]) {
                      add(word, g.At({p, q, r, s}));
                    }
                  } else {
                    add(word, g.At({p, r, q, s}));
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

// Fixed active Hamiltonian and the two semicanonical Fock blocks.
// Subtract the fully occupied I energy; retain the total-energy origin.
template <LapackScalar T>
struct ICMPSDyallOperator {
  const ICMOIntegrals<T>& integrals;
  std::span<const double> eps_i;
  std::span<const double> eps_e;

  double Constant() const {
    ArrayRequire(eps_i.size() == integrals.dims.n_inactive &&
                     eps_e.size() == integrals.dims.n_external,
                 ArrayErrorCode::kShape);
    auto value = integrals.e_closed;
    for (auto eps : eps_i) {
      value -= (ICMOIntegrals<T>::kSpinor ? 1. : 2.) * eps;
    }
    ArrayRequire(std::isfinite(value) &&
                     std::ranges::all_of(
                         eps_e, [](double eps) { return std::isfinite(eps); }),
                 ArrayErrorCode::kNumeric);
    return value;
  }

  template <class Add>
  void ForEachWord(Add&& add) const {
    constexpr auto a = MROrbitalDomain::kActive;
    const auto h = integrals.OneBodyBlock(a, a);
    const auto g = integrals.ERIBlock(a, a, a, a);
    const auto n = integrals.dims.n_active;
    const auto start = integrals.dims.n_inactive;
    for (auto p = 0UZ; p < n; ++p) {
      for (auto q = 0UZ; q < n; ++q) {
        add(std::array{start + p, start + q}, h.At({p, q}));
        for (auto r = 0UZ; r < n; ++r) {
          for (auto s = 0UZ; s < n; ++s) {
            if constexpr (ICMOIntegrals<T>::kSpinor) {
              if (p < q && r < s) {
                add(std::array{start + p, start + q, start + s, start + r},
                    g.At({p, q, r, s}));
              }
            } else {
              add(std::array{start + p, start + r, start + s, start + q},
                  g.At({p, q, r, s}));
            }
          }
        }
      }
    }
    for (auto i = 0UZ; i < eps_i.size(); ++i) {
      add(std::array{i, i}, T{eps_i[i]});
    }
    for (auto e = 0UZ; e < eps_e.size(); ++e) {
      const auto p = start + n + e;
      add(std::array{p, p}, T{eps_e[e]});
    }
  }
};

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

// Block2 uses the sign-character quotient at a fixed particle number. A
// spinor one-particle irrep first loses the same base character used by
// MCSCFSpinorSectors. Check the resulting multiplication against native XOR.
template <class S, LapackScalar T>
auto ICMPSLabels(const ICMOIntegrals<T>& integrals, std::size_t sites,
                 std::size_t offset = 0) {
  using Label = typename S::pg_t;
  const auto& sym = integrals.symmetry;
  ArrayRequire(offset <= integrals.dims.Total() &&
                   sites <= integrals.dims.Total() - offset,
               ArrayErrorCode::kLayout);
  std::vector<Label> labels(sites);
  if (!sym.IsNontrivial()) {
    return labels;
  }
  const auto signs =
      sym.is_double_group ? sym.irrep_count / 2 : sym.irrep_count;
  ArrayRequire(signs > 0 && sym.mo_irreps.Size() == integrals.dims.Total(),
               ArrayErrorCode::kLayout);
  for (int a = 0; a < signs; ++a) {
    ArrayRequire(sym.Dual(as<std::uint8_t>(a)) == a, ArrayErrorCode::kLayout);
    for (int b = 0; b < signs; ++b) {
      ArrayRequire(
          sym.Multiply(as<std::uint8_t>(a), as<std::uint8_t>(b)) == (a ^ b),
          ArrayErrorCode::kLayout);
    }
  }
  for (auto p = 0UZ; p < labels.size(); ++p) {
    auto irrep = sym.mo_irreps.Data()[p + offset];
    ArrayRequire(irrep < sym.irrep_count, ArrayErrorCode::kLayout);
    if (sym.is_double_group) {
      irrep = sym.Multiply(irrep, sym.Dual(as<std::uint8_t>(signs)));
    }
    ArrayRequire(irrep < signs, ArrayErrorCode::kLayout);
    labels[p] = as<Label>(irrep);
  }
  return labels;
}

// Back Block2's complementary operators with borrowed I/A/E blocks.
// The EEEE callback must be safe under the configured native threads.
template <LapackScalar T, class External>
class ICMPSNativeIntegrals final : public block2::FCIDUMP<T> {
 public:
  ICMPSNativeIntegrals(const ICMOIntegrals<T>& integrals,
                       const ICMPSFrozenCore<T>& frozen, External external)
      : one_(frozen.OneBody(integrals.dims.Total())),
        symmetry_(integrals.symmetry.IsNontrivial() ? &integrals.symmetry
                                                    : nullptr),
        inactive_(integrals.dims.n_inactive),
        active_end_(ArraySizeAdd(inactive_, integrals.dims.n_active)),
        external_(std::move(external)) {
    this->const_e = frozen.constant;
    this->general = ICMOIntegrals<T>::kSpinor;
    this->data = nullptr;
    constexpr auto e = MROrbitalDomain::kExternal;
    constexpr std::array domains{MROrbitalDomain::kInactive,
                                 MROrbitalDomain::kActive, e};
    for (const auto p : domains) {
      for (const auto q : domains) {
        for (const auto r : domains) {
          for (const auto s : domains) {
            if ((p != e || q != e || r != e || s != e) &&
                integrals.DomainExtent(p) && integrals.DomainExtent(q) &&
                integrals.DomainExtent(r) && integrals.DomainExtent(s)) {
              eri_[ICMOIntegrals<T>::Block2Index(p, q, r, s)] =
                  integrals.ERIBlock(p, q, r, s);
            }
          }
        }
      }
    }
  }

  T t(std::uint16_t p, std::uint16_t q) const override {
    const auto value = one_.At({p, q});
    return symmetry_ && PairIrrep(p, q) != 0 ? Forbidden(value) : value;
  }
  T t(std::uint8_t, std::uint16_t p, std::uint16_t q) const override {
    return t(p, q);
  }

  T v(std::uint16_t p, std::uint16_t q, std::uint16_t r,
      std::uint16_t s) const override {
    T value{};
    if constexpr (ICMOIntegrals<T>::kSpinor) {
      // HamiltonianQC consumes the chemists order. Half of the
      // antisymmetrized value leaves its summed fermionic action unchanged.
      value = T{.5} * Integral({p, r, q, s});
    } else {
      value = Integral({p, q, r, s});
    }
    return symmetry_ &&
                   symmetry_->Multiply(PairIrrep(p, q), PairIrrep(r, s)) != 0
               ? Forbidden(value)
               : value;
  }
  T v(std::uint8_t, std::uint8_t, std::uint16_t p, std::uint16_t q,
      std::uint16_t r, std::uint16_t s) const override {
    return v(p, q, r, s);
  }

  void Check() const {
    if constexpr (requires { external_.Check(); }) {
      external_.Check();
    }
    const auto defect = forbidden_max_.load(std::memory_order_relaxed);
    if (defect > 1e-10) {
      msg::println<1>(stderr, "Native MPO point-group integral defect {:.3e}",
                      defect);
      throw ArrayError(ArrayErrorCode::kNumeric);
    }
  }

 private:
  std::uint8_t PairIrrep(std::size_t p, std::size_t q) const noexcept {
    const auto labels = symmetry_->mo_irreps.Span();
    return symmetry_->Multiply(symmetry_->Dual(labels[p]), labels[q]);
  }

  // Mirror block2main's FCIDUMP symmetrization for streamed coefficients.
  // Audit the largest forbidden element because native requests can repeat.
  T Forbidden(T value) const noexcept {
    auto defect = std::abs(value);
    if (defect != 0.) {
      if (!std::isfinite(defect)) {
        defect = std::numeric_limits<double>::infinity();
      }
      auto maximum = forbidden_max_.load(std::memory_order_relaxed);
      while (defect > maximum &&
             !forbidden_max_.compare_exchange_weak(maximum, defect,
                                                   std::memory_order_relaxed)) {
      }
    }
    return {};
  }

  T Integral(std::array<std::size_t, 4> orbital) const {
    constexpr auto i = MROrbitalDomain::kInactive;
    constexpr auto a = MROrbitalDomain::kActive;
    constexpr auto e = MROrbitalDomain::kExternal;
    auto dir = [&](std::size_t& p) {
      if (p < inactive_) {
        return i;
      }
      if (p < active_end_) {
        p -= inactive_;
        return a;
      }
      p -= active_end_;
      return e;
    };
    const std::array d{dir(orbital[0]), dir(orbital[1]), dir(orbital[2]),
                       dir(orbital[3])};
    if (d == std::array{e, e, e, e}) {
      return external_(orbital[0], orbital[1], orbital[2], orbital[3]);
    }
    return eri_[ICMOIntegrals<T>::Block2Index(d[0], d[1], d[2], d[3])].At(
        {orbital[0], orbital[1], orbital[2], orbital[3]});
  }

  NDArray<const T, 2> one_;
  const ICSymmetryInfo* symmetry_;
  std::size_t inactive_, active_end_;
  std::array<NDArray<const T, 4>, 81> eri_{};
  External external_;
  mutable std::atomic<double> forbidden_max_{0.};
};

#endif

}  // namespace autoqc

#endif  // AUTOQC_IC_MPS_INTEGRALS_HPP
