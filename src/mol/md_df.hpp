#ifndef AUTOQC_MOL_MD_DF_HPP
#define AUTOQC_MOL_MD_DF_HPP

#ifdef AUTOQC_USE_MD
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <mdgint.hpp>
#include <numbers>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

// mdgint accepts positive exponents only. For each auxiliary primitive use the
// exact product R_lm exp(-a r²/2) * exp(-a r²/2) at the same center with
// normalization from the original contraction, never from the two factors.
template <AoRepresentation representation = AoRepresentation::kSpherical>
class MDDFWorkspace {
  using Complex = std::complex<double>;
  static constexpr std::size_t kMaxAngular = 6;  // mdgint::Shell contract
  struct Primitive {
    mdgint::Shell angular, scalar;
    std::size_t offset, count;
  };

 public:
  template <class Reserve = std::nullptr_t, class Primary = MoleView,
            class Auxiliary = MoleView>
  MDDFWorkspace(const Primary& primary, const Auxiliary& auxiliary,
                Allocator allocator, std::size_t byte_limit,
                Reserve&& reserve_external = nullptr)
      : MDDFWorkspace(
            std::array{CheckedGtoView(primary), CheckedGtoView(auxiliary)},
            allocator, byte_limit, std::forward<Reserve>(reserve_external)) {}

 private:
  template <class Reserve>
  MDDFWorkspace(const std::array<MoleView, 2>& inputs, Allocator allocator,
                std::size_t byte_limit, Reserve&& reserve_external)
      : budget_(allocator,
                std::min({byte_limit, MoleMemoryBytes(inputs[0].max_memory),
                          MoleMemoryBytes(inputs[1].max_memory)})),
        resource_(budget_.GetAllocator()),
        orbitals_(&resource_),
        primitives_(&resource_),
        offsets_(&resource_),
        scales_(&resource_) {
    static_assert(representation <= AoRepresentation::kSpherical);
    const auto& [primary, auxiliary] = inputs;
    const auto p = primary.layout.ao_loc[as<std::size_t>(representation)];
    const auto a = auxiliary.layout.ao_loc[as<std::size_t>(representation)];
    std::size_t shell_bytes = 0, max_ao = 0, max_aux = 0, primitives = 0;
    const auto plan = [&](MoleView mol, bool aux) {
      const auto loc = aux ? a : p;
      ArrayRequire(loc.size() == ArraySizeAdd(mol.layout.shells.size(), 1) &&
                       loc.front() == 0 && loc.back() > 0,
                   ArrayErrorCode::kShape);
      std::size_t index = 0;
      for (const auto s : mol.layout.shells) {
        const auto radial = mol.bases[s.basis_slot].shells[s.radial_shell];
        ArrayRequire(radial.l <= kMaxAngular, ArrayErrorCode::kBackend);
        const auto size =
            ArrayMultiply(AngularSize(radial.l, representation), radial.nctr);
        ArrayRequire(loc[index + 1] == ArraySizeAdd(loc[index], size),
                     ArrayErrorCode::kLayout);
        ++index;
        auto& limit = aux ? max_aux : max_ao;
        limit = std::max(limit, size);
        if (aux) {
          primitives = ArraySizeAdd(primitives, radial.nprim);
        }
        shell_bytes = ArraySizeAdd(
            shell_bytes,
            ArrayProduct(std::array{radial.nprim,
                                    ArraySizeAdd(radial.nctr, aux ? 3UZ : 1UZ),
                                    sizeof(double)}));
      }
    };
    plan(primary, false);
    plan(auxiliary, true);
    n_ = p.back();
    m_ = a.back();
    // mdgint::Shell's vector payloads and returned shell blocks are external.
    // Include the largest spinor quartet. Backend internal caches are separate.
    result_bytes_ = ArrayProduct(std::array{
        max_ao, max_ao, max_aux,
        representation == AoRepresentation::kCartesian ? sizeof(double)
                                                       : 16 * sizeof(Complex)});
    external_bytes_ = ArraySizeAdd(
        shell_bytes,
        std::max(result_bytes_,
                 ArrayProduct(std::array{max_aux, max_aux, sizeof(double)})));
    auto reservation =
        budget_.ReserveBytes(ArraySizeAdd(sizeof(*this), external_bytes_));
    ArrayRequire(static_cast<bool>(reservation), ArrayErrorCode::kWorkspace);
    external_ = std::move(reservation).Value();
    if constexpr (!std::is_same_v<std::remove_cvref_t<Reserve>,
                                  std::nullptr_t>) {
      reserve_external(external_bytes_);
    }
    orbitals_.reserve(primary.layout.shells.size());
    primitives_.reserve(primitives);
    offsets_.assign(p.begin(), p.end());
    scales_.resize(ArraySizeAdd(n_, m_), 1.);
    std::pmr::vector<double> normalized(&resource_);
    const auto prepare = [&](MoleView mol, bool aux) {
      auto loc = aux ? a : p;
      for (std::size_t i = 0; i < mol.layout.shells.size(); ++i) {
        const auto instance = mol.layout.shells[i];
        const auto center = mol.centers[instance.center].position;
        const auto basis = mol.bases[instance.basis_slot];
        const auto radial = basis.shells[instance.radial_shell];
        const auto exponents =
            basis.exponents.subspan(radial.exponent_offset, radial.nprim);
        normalized.resize(ArrayMultiply(radial.nprim, radial.nctr));
        NormalizeRadialCoefficientsInto(basis, instance.radial_shell,
                                        normalized);
        const auto l = GtoInteger(radial.l), nc = GtoInteger(radial.nctr);
        if (!aux) {
          orbitals_.push_back({center,
                               l,
                               {exponents.begin(), exponents.end()},
                               {normalized.begin(), normalized.end()},
                               nc});
        } else {
          const double unit = representation == AoRepresentation::kSpherical
                                  ? std::sqrt(4 * std::numbers::pi)
                                  : 1.;
          for (std::size_t k = 0; k < radial.nprim; ++k) {
            const auto half = exponents[k] / 2;
            ArrayRequire(half > 0, ArrayErrorCode::kNumeric);
            auto& prim = primitives_.emplace_back();
            prim.offset = loc[i];
            prim.count = loc[i + 1] - loc[i];
            prim.angular = {center, l, {half}, {}, nc};
            prim.scalar = {center, 0, {half}, {unit}, 1};
            prim.angular.coefficients.resize(radial.nctr);
            for (std::size_t c = 0; c < radial.nctr; ++c) {
              prim.angular.coefficients[c] = normalized[c * radial.nprim + k];
            }
          }
        }
        if constexpr (representation == AoRepresentation::kCartesian) {
          const auto angular = AngularSize(radial.l, representation);
          for (auto k = loc[i]; k < loc[i + 1]; ++k) {
            scales_[(aux ? n_ : 0) + k] = CartesianAngularNormalization(
                CartesianPowers(radial.l, (k - loc[i]) % angular));
          }
        }
      }
    };
    prepare(primary, false);
    prepare(auxiliary, true);
  }

 public:
  std::size_t ExternalBytes() const {
    return external_bytes_;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().live_bytes);
  }

  void MetricInto(NDArray<double, 2> output) const {
    ArrayRequire(output.shape()[0] == m_ && output.shape()[1] == m_,
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output);
    const BlasThreadScope threads(1);
    FillInto(output, 0.);
    for (const auto& a : primitives_) {
      for (const auto& b : primitives_) {
        if (a.offset < b.offset) {
          continue;
        }
        const auto block = Scalar(a.angular, a.scalar, b);
        for (std::size_t i = 0; i < a.count; ++i) {
          for (std::size_t j = 0; j < b.count; ++j) {
            const auto x = a.offset + i, y = b.offset + j;
            output.At({x, y}) +=
                block[i * b.count + j] * scales_[n_ + x] * scales_[n_ + y];
          }
        }
      }
    }
    for (std::size_t i = 0; i < m_; ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        output.At({j, i}) = output.At({i, j});
      }
    }
  }

  void ReadPairPanelInto(std::size_t first, NDArray<double, 2> output) const {
    Panel(first, output, false);
  }

  void ReadSpinorPairPanelInto(std::size_t first, NDArray<Complex, 2> output,
                               bool small) const {
    ArrayRequire(representation == AoRepresentation::kSpherical,
                 ArrayErrorCode::kLayout);
    Panel(first, output, small);
  }

 private:
  friend class DF;
  std::span<const std::size_t> PrimaryOffsets() const {
    return offsets_;
  }
  static auto Scalar(const mdgint::Shell& a, const mdgint::Shell& b,
                     const Primitive& q) {
    if constexpr (representation == AoRepresentation::kCartesian) {
      return mdgint::ComputeCart(mdgint::Operator::Coulomb, a, b, q.angular,
                                 q.scalar);
    } else {
      return mdgint::ComputeSph(mdgint::Operator::Coulomb, a, b, q.angular,
                                q.scalar);
    }
  }

  template <class T>
  void Panel(std::size_t first, NDArray<T, 2> output, bool small) const {
    constexpr bool kSpinor = std::is_same_v<T, Complex>;
    constexpr auto kScale = kSpinor ? 2UZ : 1UZ;
    const auto n = ArrayMultiply(kScale, n_), pairs = ArrayMultiply(n, n);
    ArrayRequire(output.shape()[0] == m_, ArrayErrorCode::kShape);
    ArrayRequire(first <= pairs && output.shape()[1] <= pairs - first,
                 ArrayErrorCode::kBounds);
    ArrayCheckOutput(output);
    if (output.Size() == 0) {
      return;
    }
    ReadPairs(first, n, output, small, nullptr, static_cast<T*>(nullptr));
  }
  template <bool pauli = false, class T>
  void ReadPairs(std::size_t first, std::size_t n, NDArray<T, 2> output,
                 bool small, double*, T*) const {
    constexpr bool kSpinor = std::is_same_v<T, Complex>;
    constexpr auto kScale = kSpinor ? 2UZ : 1UZ;
    static_assert(!pauli || kSpinor);
    constexpr auto kRows = pauli ? 1UZ : kScale;
    const BlasThreadScope threads(1);
    const auto end = first + output.shape()[1];
    FillInto(output, T{});
    constexpr auto kSide = SpinorAngularSize(kMaxAngular);
    std::array<Complex, kSide * kSide> transform;
    for (const auto& q : primitives_) {
      const auto l = as<std::uint32_t>(q.angular.angular);
      const auto ns = AngularSize(l, representation);
      if constexpr (kSpinor && !pauli) {
        SphericalToSpinorInto(l, {transform, {2 * ns, 2 * ns}});
      }
      for (std::size_t i = 0; i < orbitals_.size(); ++i) {
        const auto ib = kRows * offsets_[i], ie = kRows * offsets_[i + 1];
        if (ie * n <= first || ib * n >= end) {
          continue;
        }
        for (std::size_t j = 0;
             j < orbitals_.size() && kScale * offsets_[j] < n; ++j) {
          const auto jb = kScale * offsets_[j], je = kScale * offsets_[j + 1];
          if ((ie - 1) * n + je <= first || ib * n + jb >= end) {
            continue;
          }
          if (orbitals_[i].center == q.angular.center &&
              orbitals_[j].center == q.angular.center &&
              GtoOddTriple(orbitals_[i].angular, orbitals_[j].angular,
                           q.angular.angular)) {
            continue;
          }
          const auto raw = [&] {
            if constexpr (pauli) {
              return mdgint::ComputePauli(mdgint::Operator::CoulombSSLL,
                                          orbitals_[i], orbitals_[j], q.angular,
                                          q.scalar);
            } else if constexpr (kSpinor) {
              return mdgint::ComputeSpinor(small ? mdgint::Operator::CoulombSSLL
                                                 : mdgint::Operator::Coulomb,
                                           orbitals_[i], orbitals_[j],
                                           q.angular, q.scalar);
            } else {
              return Scalar(orbitals_[i], orbitals_[j], q);
            }
          }();
          for (auto mu = ib; mu < ie; ++mu) {
            const auto stop = std::min(end, mu * n + je);
            for (auto pair = std::max(first, mu * n + jb); pair < stop;
                 ++pair) {
              const auto nu = pair - mu * n;
              constexpr auto kChannels = pauli ? 2UZ : 1UZ;
              const auto row =
                  (((mu - ib) * (je - jb) + nu - jb) / kChannels) * q.count;
              for (std::size_t k = 0; k < q.count; ++k) {
                auto& value = output.At({q.offset + k, pair - first});
                if constexpr (pauli) {
                  value += GtoPauliAlpha(raw.data() + row + k, raw.size() / 4,
                                         nu % 2 != 0);
                } else if constexpr (kSpinor) {
                  // The auxiliary pair is spin scalar. Project its bra back to
                  // real Y_lm with alpha spin, fixing the s ket to m_j=+1/2.
                  const auto base = 4 * (row + (k / ns) * ns);
                  for (std::size_t c = 0; c < 2 * ns; ++c) {
                    value += transform[(k % ns) * 2 * ns + c] *
                             raw[base + 2 * c + 1];
                  }
                } else {
                  value += raw[row + k] * scales_[mu] * scales_[nu] *
                           scales_[n_ + q.offset + k];
                }
              }
            }
          }
        }
      }
    }
  }

  BudgetAllocator<> budget_;
  BudgetAllocator<>::Reservation external_;
  PmrResource resource_;
  std::pmr::vector<mdgint::Shell> orbitals_;
  std::pmr::vector<Primitive> primitives_;
  std::pmr::vector<std::size_t> offsets_;
  std::pmr::vector<double> scales_;
  std::size_t n_ = 0, m_ = 0, external_bytes_ = 0, result_bytes_ = 0;
};

}  // namespace autoqc
#endif
#endif  // AUTOQC_MOL_MD_DF_HPP
