#ifndef AUTOQC_MOL_DF_HPP
#define AUTOQC_MOL_DF_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"

#ifdef AUTOQC_USE_LIBCINT
extern "C" {
// Exported by libcint, but absent from its generated cint_funcs.h.
// NOLINTBEGIN(readability-identifier-naming)
extern CINTIntegralFunction int2c2e_sph;
extern CINTIntegralFunction int2c2e_cart;
// NOLINTEND(readability-identifier-naming)
}
#endif

namespace autoqc {

// Frozen real Coulomb DF source. Owns normalized basis/environment snapshots,
// shell offsets and one shell block/cache; no full three-center tensor or
// metric. One workspace per concurrent caller. It does not choose a fitting
// basis or approximation threshold. Libcint internal memory is external.
template <AoRepresentation representation = AoRepresentation::kSpherical>
class GtoDFWorkspace {
 public:
  // Optional parent admission runs before libcint acquires optimizer memory.
  template <class Reserve = std::nullptr_t>
  GtoDFWorkspace(MoleView primary, MoleView auxiliary, Allocator allocator,
                 std::size_t byte_limit, std::size_t panel_extent = 0,
                 Reserve&& reserve_external = nullptr)
      : budget_(allocator, BudgetLimit(primary, auxiliary, byte_limit)),
        primary_(MakeAOFrame(primary, representation)),
        auxiliary_(MakeAOFrame(auxiliary, representation)) {
    ArrayRequire(byte_limit >= sizeof(*this), ArrayErrorCode::kWorkspace);
    ArrayRequire(representation == AoRepresentation::kSpherical ||
                     representation == AoRepresentation::kCartesian,
                 ArrayErrorCode::kLayout);
#ifdef AUTOQC_USE_LIBCINT
    const std::array inputs{primary, auxiliary};
    ValidateGtoInputs(inputs);
    const auto resource = budget_.GetAllocator();
    const auto counts = CintPackingCounts(inputs, representation);
    memory_.emplace(
        CintMemory(counts, 0, 0, representation, byte_limit - sizeof(*this)));
    backing_ = GtoAllocate<std::byte>(resource, memory_->Bytes());
    resources_.emplace(*memory_, backing_.Span());
    resources_->BeginPhase(0);
    const auto p =
        primary.layout.ao_loc[static_cast<std::size_t>(representation)];
    const auto a =
        auxiliary.layout.ao_loc[static_cast<std::size_t>(representation)];
    offsets_ =
        GtoAllocate<std::size_t>(resource, ArraySizeAdd(p.size(), a.size()));
    std::ranges::copy(p, offsets_.Data());
    std::ranges::copy(a, offsets_.Data() + p.size());
    primary_shells_ = p.size() - 1;
    auxiliary_shells_ = a.size() - 1;
    {
      std::size_t count = 0;
      for (const auto& input : inputs) {
        for (const auto instance : input.layout.shells) {
          const auto shell =
              input.bases[instance.basis_slot].shells[instance.radial_shell];
          count = ArraySizeAdd(count, ArrayMultiply(shell.nprim, shell.nctr));
        }
      }
      auto normalized = GtoAllocate<double>(resource, count);
      // This table lives only during construction, after input validation.
      // Reuse requires identical radial topology and numerical storage.
      struct Normalization {
        const RadialShell* shell;
        const double* exponents;
        const double* coefficients;
        std::size_t offset;
      };
      auto prepared = GtoAllocate<Normalization>(
          resource, ArraySizeAdd(primary_shells_, auxiliary_shells_));
      std::size_t unique = 0;

      std::size_t offset = 0;
      for (const auto& input : inputs) {
        for (const auto instance : input.layout.shells) {
          const auto basis = input.bases[instance.basis_slot];
          const auto shell = basis.shells[instance.radial_shell];
          const auto length = ArrayMultiply(shell.nprim, shell.nctr);
          const auto* radial = basis.shells.data() + instance.radial_shell;
          const auto* exponents =
              basis.exponents.data() + shell.exponent_offset;
          const auto* coefficients =
              basis.coefficients.data() + shell.coefficient_offset;
          std::size_t previous = 0;
          while (previous < unique &&
                 (prepared.Span()[previous].shell != radial ||
                  prepared.Span()[previous].exponents != exponents ||
                  prepared.Span()[previous].coefficients != coefficients)) {
            ++previous;
          }
          const auto target = normalized.Span().subspan(offset, length);
          if (previous < unique) {
            std::ranges::copy(normalized.Span().subspan(
                                  prepared.Span()[previous].offset, length),
                              target.begin());
          } else {
            NormalizeRadialCoefficientsInto(basis, instance.radial_shell,
                                            target);
            prepared.Span()[unique++] = {radial, exponents, coefficients,
                                         offset};
          }
          offset += length;
        }
      }
      GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                         representation);
      request.representation = representation;
      PackCint(inputs, request, *resources_, normalized.Span());
    }
    std::size_t cache = 0, block = 0;
    // Query every actual shell combination without retaining a task table.
    for (std::size_t q = 0; q < auxiliary_shells_; ++q) {
      for (std::size_t r = 0; r < auxiliary_shells_; ++r) {
        std::array<int, 3> shells{GtoInteger(primary_shells_ + q),
                                  GtoInteger(primary_shells_ + r), 0};
        const auto required = Call(false, shells, nullptr, nullptr);
        ArrayRequire(required > 0, ArrayErrorCode::kBackend);
        cache = std::max(cache, static_cast<std::size_t>(required));
        block =
            std::max(block, ArrayMultiply(a[q + 1] - a[q], a[r + 1] - a[r]));
      }
      for (std::size_t i = 0; i < primary_shells_; ++i) {
        for (std::size_t j = 0; j < primary_shells_; ++j) {
          std::array<int, 3> shells{GtoInteger(i), GtoInteger(j),
                                    GtoInteger(primary_shells_ + q)};
          const auto required = Call(true, shells, nullptr, nullptr);
          ArrayRequire(required > 0, ArrayErrorCode::kBackend);
          cache = std::max(cache, static_cast<std::size_t>(required));
          block = std::max(
              block, ArrayProduct(std::array{p[i + 1] - p[i], p[j + 1] - p[j],
                                             a[q + 1] - a[q]}));
        }
      }
    }
    panel_extent_ = std::min(panel_extent, primary_.dimension);
    std::size_t max_auxiliary = 0;
    for (std::size_t q = 0; q < auxiliary_shells_; ++q) {
      max_auxiliary = std::max(max_auxiliary, a[q + 1] - a[q]);
    }
    panel_ = GtoAllocate<double>(
        resource, ArrayMultiply(max_auxiliary,
                                ArrayMultiply(panel_extent_, panel_extent_)));
    cache_ = GtoAllocate<double>(resource, cache);
    block_ = GtoAllocate<double>(resource, block);
    const auto atoms = resources_->template Get<int>(0);
    const auto shells = resources_->template Get<int>(1);
    external_bytes_ = CintOptimizerBytes(shells);
    auto reservation = budget_.ReserveBytes(external_bytes_);
    ArrayRequire(static_cast<bool>(reservation), ArrayErrorCode::kWorkspace);
    external_.emplace(std::move(reservation).Value());
    if constexpr (!std::is_same_v<std::remove_cvref_t<Reserve>,
                                  std::nullptr_t>) {
      reserve_external(external_bytes_);
    }
    CINTOpt* optimizer = nullptr;
    int3c2e_optimizer(&optimizer, atoms.data(),
                      GtoInteger(atoms.size() / ATM_SLOTS), shells.data(),
                      GtoInteger(shells.size() / BAS_SLOTS),
                      resources_->template Get<double>(2).data());
    optimizer_.reset(optimizer);
    ArrayRequire(optimizer != nullptr, ArrayErrorCode::kBackend);

#else
    (void)primary;
    (void)auxiliary;
    (void)panel_extent;
    (void)reserve_external;
    ArrayRequire(false, ArrayErrorCode::kBackend);
#endif
  }
  GtoDFWorkspace(const GtoDFWorkspace&) = delete;
  GtoDFWorkspace& operator=(const GtoDFWorkspace&) = delete;
  ~GtoDFWorkspace() = default;
  const AOFrame& PrimaryFrame() const {
    return primary_;
  }
  const AOFrame& AuxiliaryFrame() const {
    return auxiliary_;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().live_bytes);
  }
  // Conservative libcint optimizer capacity, separate from controlled bytes.
  std::size_t ExternalBytes() const {
    return external_bytes_;
  }
  std::size_t PreparationBytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().peak_bytes);
  }
  std::span<const std::size_t> PrimaryOffsets() const {
    return offsets_.Span().first(primary_shells_ + 1);
  }
  std::span<const std::size_t> AuxiliaryOffsets() const {
    return offsets_.Span().subspan(primary_shells_ + 1);
  }
  // Output order is [P,Q] for the metric, [P,mu,nu] for three-center integrals.
  void MetricShellInto(std::size_t p, std::size_t q,
                       NDArray<double, 2> output) {
    ArrayRequire(p < auxiliary_shells_ && q < auxiliary_shells_,
                 ArrayErrorCode::kBounds);
    const auto a = AuxiliaryOffsets();
    ArrayRequire(output.shape()[0] == a[p + 1] - a[p] &&
                     output.shape()[1] == a[q + 1] - a[q],
                 ArrayErrorCode::kShape);
    CheckOutput(output);
#ifdef AUTOQC_USE_LIBCINT
    std::array<int, 3> shells{GtoInteger(primary_shells_ + p),
                              GtoInteger(primary_shells_ + q), 0};
    const auto present = Call(false, shells, block_.Data(), cache_.Data());
    ArrayRequire(present >= 0, ArrayErrorCode::kBackend);
    const auto factors = resources_->template Get<double>(3);
    const auto base = primary_.dimension;
    for (std::size_t i = 0; i < output.shape()[0]; ++i) {
      for (std::size_t j = 0; j < output.shape()[1]; ++j) {
        output.At({i, j}) = present ? block_.Span()[i + output.shape()[0] * j] *
                                          factors[base + a[p] + i] *
                                          factors[base + a[q] + j]
                                    : 0.;
      }
    }
#endif
  }
  // Explicit full metric output; workspace remains bounded by one shell block.
  void MetricInto(NDArray<double, 2> output) {
    const auto n = auxiliary_.dimension;
    ArrayRequire(output.shape()[0] == n && output.shape()[1] == n,
                 ArrayErrorCode::kShape);
    CheckOutput(output);
    const auto a = AuxiliaryOffsets();
    for (std::size_t p = 0; p < auxiliary_shells_; ++p) {
      for (std::size_t q = 0; q < auxiliary_shells_; ++q) {
        const auto origin = static_cast<std::size_t>(
            ArrayAdd(static_cast<std::ptrdiff_t>(output.Origin()),
                     output.Offset(std::array{a[p], a[q]})));
        MetricShellInto(p, q,
                        {output.Storage(),
                         {a[p + 1] - a[p], a[q + 1] - a[q]},
                         {output.strides()[0], output.strides()[1]},
                         origin});
      }
    }
  }
  // Ordered pair mu*n+nu, raw (P|mu nu), not whitened or pair weighted.
  // A shell intersecting multiple panels is recomputed; no full 3c cache.
  void ReadPairPanelInto(std::size_t first, NDArray<double, 2> output) {
    const auto n = primary_.dimension, pairs = ArrayMultiply(n, n);
    ArrayRequire(output.shape()[0] == auxiliary_.dimension,
                 ArrayErrorCode::kShape);
    ArrayRequire(first <= pairs && output.shape()[1] <= pairs - first,
                 ArrayErrorCode::kBounds);
    CheckOutput(output);
    if (!output.Size()) {
      return;
    }
#ifdef AUTOQC_USE_LIBCINT
    const auto end = first + output.shape()[1];
    const auto a = AuxiliaryOffsets(), p = PrimaryOffsets();
    const auto f = resources_->template Get<double>(3);
    for (std::size_t i = 0; i < primary_shells_; ++i) {
      for (std::size_t j = 0; j < primary_shells_; ++j) {
        bool intersects = false;
        for (std::size_t mu = p[i]; mu < p[i + 1]; ++mu) {
          intersects |= mu * n + p[j] < end && mu * n + p[j + 1] > first;
        }
        if (!intersects) {
          continue;
        }
        for (std::size_t q = 0; q < auxiliary_shells_; ++q) {
          std::array<int, 3> shells{GtoInteger(i), GtoInteger(j),
                                    GtoInteger(primary_shells_ + q)};
          const auto present = Call(true, shells, block_.Data(), cache_.Data());
          ArrayRequire(present >= 0, ArrayErrorCode::kBackend);
          for (std::size_t mu = p[i]; mu < p[i + 1]; ++mu) {
            const auto begin = std::max(first, mu * n + p[j]);
            const auto stop = std::min(end, mu * n + p[j + 1]);
            for (std::size_t pair = begin; pair < stop; ++pair) {
              const auto nu = pair - mu * n;
              for (std::size_t k = a[q]; k < a[q + 1]; ++k) {
                const auto index =
                    mu - p[i] +
                    (p[i + 1] - p[i]) *
                        (nu - p[j] + (p[j + 1] - p[j]) * (k - a[q]));
                output.At({k, pair - first}) =
                    present ? block_.Span()[index] * f[mu] * f[nu] *
                                  f[primary_.dimension + k]
                            : 0.;
              }
            }
          }
        }
      }
    }
#endif
  }
  // One auxiliary function and a rectangular AO panel for pair transforms.
  template <class T>
  void ReadPanelInto(std::size_t q, std::size_t mu, std::size_t nu,
                     NDArray<T, 2> output) {
    static_assert(std::is_convertible_v<double, T>);
    const auto n = primary_.dimension;
    ArrayRequire(q < auxiliary_.dimension && mu <= n && nu <= n &&
                     output.shape()[0] <= n - mu && output.shape()[1] <= n - nu,
                 ArrayErrorCode::kBounds);
    CheckOutput(output);
    if (!output.Size()) {
      return;
    }
#ifdef AUTOQC_USE_LIBCINT
    const auto a = AuxiliaryOffsets(), p = PrimaryOffsets();
    const auto shell_q = static_cast<std::size_t>(
        std::upper_bound(a.begin(), a.end(), q) - a.begin() - 1);
    const bool cached = output.shape()[0] <= panel_extent_ &&
                        output.shape()[1] <= panel_extent_;
    const std::array key{shell_q, mu, nu, output.shape()[0], output.shape()[1]};
    const auto copy = [&] {
      const auto start = (q - a[shell_q]) * output.Size();
      for (std::size_t x = 0; x < output.shape()[0]; ++x) {
        for (std::size_t y = 0; y < output.shape()[1]; ++y) {
          output.At({x, y}) =
              T(panel_.Span()[start + x * output.shape()[1] + y]);
        }
      }
    };
    if (cached && panel_valid_ && panel_key_ == key) {
      copy();
      return;
    }
    if (cached) {
      panel_valid_ = false;
    }
    // Real Coulomb uses one immutable primary AO space on both axes.
    // Only equal AO intervals allow shell-pair transpose completion here.
    const bool symmetric = mu == nu && output.shape()[0] == output.shape()[1];
    const auto first_q = cached ? a[shell_q] : q;
    const auto end_q = cached ? a[shell_q + 1] : q + 1;
    const auto f = resources_->template Get<double>(3);
    for (std::size_t i = 0; i < primary_shells_; ++i) {
      const auto ib = std::max(mu, p[i]);
      const auto ie = std::min(mu + output.shape()[0], p[i + 1]);
      if (ib >= ie) {
        continue;
      }
      for (std::size_t j = 0; j < (symmetric ? i + 1 : primary_shells_); ++j) {
        const auto jb = std::max(nu, p[j]);
        const auto je = std::min(nu + output.shape()[1], p[j + 1]);
        if (jb >= je) {
          continue;
        }
        std::array<int, 3> shells{GtoInteger(i), GtoInteger(j),
                                  GtoInteger(primary_shells_ + shell_q)};
        const auto present = Call(true, shells, block_.Data(), cache_.Data());
        ArrayRequire(present >= 0, ArrayErrorCode::kBackend);
        for (std::size_t z = first_q; z < end_q; ++z) {
          for (std::size_t x = ib; x < ie; ++x) {
            for (std::size_t y = jb; y < je; ++y) {
              const auto index =
                  x - p[i] +
                  (p[i + 1] - p[i]) *
                      (y - p[j] + (p[j + 1] - p[j]) * (z - a[shell_q]));
              const double value = present
                                       ? block_.Span()[index] * f[x] * f[y] *
                                             f[primary_.dimension + z]
                                       : 0.;
              if (cached) {
                panel_.Span()[((z - first_q) * output.shape()[0] + x - mu) *
                                  output.shape()[1] +
                              y - nu] = value;
              } else {
                output.At({x - mu, y - nu}) = T(value);
              }
              if (symmetric && i != j) {
                if (cached) {
                  panel_.Span()[((z - first_q) * output.shape()[0] + y - mu) *
                                    output.shape()[1] +
                                x - nu] = value;
                } else {
                  output.At({y - mu, x - nu}) = T(value);
                }
              }
            }
          }
        }
      }
    }
    if (cached) {
      panel_key_ = key;
      panel_valid_ = true;
      copy();
    }
#endif
  }
  void ThreeCenterShellInto(std::size_t q, std::size_t i, std::size_t j,
                            NDArray<double, 3> output) {
    ArrayRequire(
        q < auxiliary_shells_ && i < primary_shells_ && j < primary_shells_,
        ArrayErrorCode::kBounds);
    const auto a = AuxiliaryOffsets(), p = PrimaryOffsets();
    ArrayRequire(output.shape()[0] == a[q + 1] - a[q] &&
                     output.shape()[1] == p[i + 1] - p[i] &&
                     output.shape()[2] == p[j + 1] - p[j],
                 ArrayErrorCode::kShape);
    CheckOutput(output);
#ifdef AUTOQC_USE_LIBCINT
    std::array<int, 3> shells{GtoInteger(i), GtoInteger(j),
                              GtoInteger(primary_shells_ + q)};
    const auto present = Call(true, shells, block_.Data(), cache_.Data());
    ArrayRequire(present >= 0, ArrayErrorCode::kBackend);
    const auto f = resources_->template Get<double>(3);
    for (std::size_t k = 0; k < output.shape()[0]; ++k) {
      for (std::size_t mu = 0; mu < output.shape()[1]; ++mu) {
        for (std::size_t nu = 0; nu < output.shape()[2]; ++nu) {
          const auto index =
              mu + output.shape()[1] * (nu + output.shape()[2] * k);
          output.At({k, mu, nu}) =
              present ? block_.Span()[index] * f[p[i] + mu] * f[p[j] + nu] *
                            f[primary_.dimension + a[q] + k]
                      : 0.;
        }
      }
    }
#endif
  }

 private:
  static std::size_t BudgetLimit(MoleView primary, MoleView auxiliary,
                                 std::size_t bytes) {
    bytes = std::min({bytes, MoleMemoryBytes(primary.max_memory),
                      MoleMemoryBytes(auxiliary.max_memory)});
    ArrayRequire(bytes >= sizeof(GtoDFWorkspace), ArrayErrorCode::kWorkspace);
    return bytes - sizeof(GtoDFWorkspace);
  }
  template <class T, std::size_t rank>
  void CheckOutput(NDArray<T, rank> output) const {
    ArrayCheckOutput(output);
    ArrayCheckScratch(backing_.Span(), output);
    ArrayCheckScratch(offsets_.Span(), output);
    ArrayCheckScratch(cache_.Span(), output);
    ArrayCheckScratch(block_.Span(), output);
    ArrayCheckScratch(panel_.Span(), output);
  }
#ifdef AUTOQC_USE_LIBCINT
  CACHE_SIZE_T Call(bool three, std::array<int, 3>& indices, double* output,
                    double* cache) {
    const auto atoms = resources_->template Get<int>(0),
               shells = resources_->template Get<int>(1);
    auto* function =
        three ? (representation == AoRepresentation::kSpherical ? int3c2e_sph
                                                                : int3c2e_cart)
              : (representation == AoRepresentation::kSpherical ? int2c2e_sph
                                                                : int2c2e_cart);
    return function(output, nullptr, indices.data(), atoms.data(),
                    GtoInteger(atoms.size() / ATM_SLOTS), shells.data(),
                    GtoInteger(shells.size() / BAS_SLOTS),
                    resources_->template Get<double>(2).data(),
                    three ? optimizer_.get() : nullptr, cache);
  }
#endif
#ifdef AUTOQC_USE_LIBCINT
  struct OptimizerDeleter {
    void operator()(CINTOpt* pointer) const noexcept {
      CINTdel_optimizer(&pointer);
    }
  };
#endif
  BudgetAllocator<> budget_;
  AOFrame primary_, auxiliary_;
  std::size_t primary_shells_ = 0, auxiliary_shells_ = 0;
  std::optional<ModuleMemoryPlan<6>> memory_;
  Buffer<std::byte> backing_;
  Buffer<std::size_t> offsets_;
  Buffer<double> cache_, block_, panel_;
  std::size_t panel_extent_ = 0;
  std::array<std::size_t, 5> panel_key_{};
  bool panel_valid_ = false;
  std::optional<ModuleResources<6>> resources_;
  std::size_t external_bytes_ = 0;
  std::optional<BudgetAllocator<>::Reservation> external_;
#ifdef AUTOQC_USE_LIBCINT
  std::unique_ptr<CINTOpt, OptimizerDeleter> optimizer_;
#endif
};
}  // namespace autoqc
#endif  // AUTOQC_MOL_DF_HPP
