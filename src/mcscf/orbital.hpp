#ifndef AUTOQC_MCSCF_ORBITAL_HPP
#define AUTOQC_MCSCF_ORBITAL_HPP

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "method.hpp"
#include "mol/mole.hpp"
#include "scf/dirac.hpp"
#include "scf/iteration.hpp"
#include "scf/soscf.hpp"
#include "scf/symmetry_orbitals.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry_basis.hpp"
#include "utils/threading.hpp"

namespace autoqc {

struct MCSCFOrbitals {
  std::span<const std::size_t> active;
  // Preserve partial aggregate initialization under
  // -Wmissing-field-initializers.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::size_t> inactive{};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::size_t> frozen{};
};

enum class MCSCFOrbital : std::uint8_t {
  kExcluded,
  kFrozen,
  kInactive,
  kActive,
  kExternal
};

// Pass the physical Dirac light speed for a fixed 4C electronic projector.
// The return chart is valid only within the callback.
template <class Symmetry = NoSymmetry, LapackScalar T, class Use>
void WithMCSCFOrbitalChart(const SCFResult<T>& reference,
                           MCSCFOrbitals orbitals, Allocator allocator,
                           std::size_t memory_limit, Use&& use,
                           double light_speed = 0.) {
  using Group = typename Symmetry::GroupType;
  const auto rank = reference.Report().rank;
  const auto group = reference.PointGroupState();
  constexpr bool kDouble = requires { Group::kDoubleGroup; };
  constexpr bool kPaired =
      std::same_as<typename Symmetry::AntiunitaryType, RequireTimeReversal>;
  if constexpr (kDouble) {
    ArrayRequire(group.IsDoubleGroup() &&
                     group.Convention() == Group::kConvention &&
                     group.RequiresTimeReversal() == kPaired,
                 ArrayErrorCode::kLayout);
  } else {
    static_assert(!kPaired);
    ArrayRequire(group.Empty() ? Group::kOrder == 1
                               : !group.IsDoubleGroup() &&
                                     group.Convention() == Group::kConvention,
                 ArrayErrorCode::kLayout);
  }
  const auto dirac = reference.Frame().layout == AOFrameLayout::kRkb;
  const auto bytes = ArraySizeAdd(
      ArrayMultiply(rank, sizeof(MCSCFOrbital) + sizeof(double) +
                              sizeof(std::uint8_t) +
                              (kDouble ? sizeof(SymmetryBasisLabel) : 0)),
      dirac ? ArrayMultiply(rank / 2, sizeof(std::size_t)) : 0);
  ArrayRequire(bytes <= memory_limit, ArrayErrorCode::kWorkspace);
  auto partition = AllocateSolverBuffer<MCSCFOrbital>(allocator, rank);
  auto values = AllocateSolverBuffer<double>(allocator, rank);
  auto eligible = AllocateSolverBuffer<std::uint8_t>(allocator, rank);
  std::ranges::fill(partition.Span(),
                    dirac ? MCSCFOrbital::kExcluded : MCSCFOrbital::kExternal);
  if (dirac) {
    auto electronic = AllocateSolverBuffer<std::size_t>(allocator, rank / 2);
    RkbSCFOrbitals::ElectronicColumnsInto(reference.Energies(), light_speed,
                                          electronic.Span());
    for (auto p : electronic.Span()) {
      partition.Span()[p] = MCSCFOrbital::kExternal;
    }
  }
  const auto assign = [&](std::span<const std::size_t> columns,
                          MCSCFOrbital role) {
    for (auto p : columns) {
      ArrayRequire(p < rank && partition.Span()[p] == MCSCFOrbital::kExternal,
                   ArrayErrorCode::kLayout);
      partition.Span()[p] = role;
    }
  };
  assign(orbitals.frozen, MCSCFOrbital::kFrozen);
  assign(orbitals.inactive, MCSCFOrbital::kInactive);
  assign(orbitals.active, MCSCFOrbital::kActive);
  for (auto p = 0UZ; p < rank; ++p) {
    const auto role = partition.Span()[p];
    eligible.Span()[p] =
        role != MCSCFOrbital::kFrozen && role != MCSCFOrbital::kExcluded;
    // The chart uses the integer rows only to distinguish coordinates.
    // These values must never be used in an HF Fock/occupation derivative.
    values.Span()[p] = role == MCSCFOrbital::kInactive ? 2.
                       : role == MCSCFOrbital::kActive ? 1.
                                                       : 0.;
    if constexpr (kDouble) {
      const auto label = group.Label(p);
      ArrayRequire(partition.Span()[p - label.row] == role,
                   ArrayErrorCode::kLayout);
      if constexpr (kPaired) {
        ArrayRequire(partition.Span()[group.KramersPartner(p).first] == role,
                     ArrayErrorCode::kLayout);
      }
    }
  }
  const NDArray<const double, 2> tags(values.Span(), {1, rank});
  if constexpr (kDouble) {
    PmrResource resource(allocator);
    std::pmr::vector<SymmetryBasisLabel> labels(&resource);
    labels.resize(rank);
    for (auto p = 0UZ; p < rank; ++p) {
      labels[p] = group.Label(p);
    }
    using Chart =
        SCFMultipletOrbitalChart<Group, typename Symmetry::AntiunitaryType>;
    const auto chart = Chart::FromPartitions(
        tags, labels, allocator, eligible.Span(), memory_limit - bytes);
    std::forward<Use>(use)(chart, partition.Span());
  } else {
    const auto select = [&](std::size_t p, std::size_t q) {
      if (group.Empty()) {
        return true;
      }
      for (auto channel = 0UZ; channel < reference.Channels(); ++channel) {
        const auto labels = group.Irreps(channel);
        if (labels[p] != labels[q]) {
          return false;
        }
      }
      return true;
    };
    const SCFOrbitalChart chart(tags, allocator, eligible.Span(),
                                memory_limit - bytes, select);
    std::forward<Use>(use)(chart, partition.Span());
  }
}

inline std::size_t MCSCFGeneralizedFockWorkspace(std::size_t n, std::size_t a) {
  const auto cube = ArrayMultiply(a, ArrayMultiply(a, a));
  return ArraySizeAdd(ArrayMultiply(n, cube),
                      ArrayMultiply(a, ArraySizeAdd(cube, n)));
}

// h[p,b] and g[p,b,r,s] use the occupied order (closed, active) on
// p/r/s and a shared selection of free MO columns on b.
// D1[p,q] = <q+ p>, D2[p,q,r,s] = <r+ s+ q p> in the active frame.
// The resulting orbital differential is 2 Re sum_bq f[b,q] K[b,occupied[q]].
// The inactive vacuum is a determinant. Its exchange term carries 1/2
// for a closed spatial shell and 1 for a single spinor.
template <bool spatial, LapackScalar T>
void MCSCFGeneralizedFockInto(NDArray<const T, 2> h, NDArray<const T, 4> g,
                              NDArray<const T, 2> d1, NDArray<const T, 4> d2,
                              NDArray<T, 2> f, std::span<T> scratch = {},
                              bool sparse_response = false,
                              ExecutionContext* context = nullptr) {
  const auto o = h.shape()[0], n = h.shape()[1], a = d1.shape()[0];
  ArrayRequire(a <= o && d1.shape()[1] == a &&
               std::ranges::equal(d2.shape(), std::array{a, a, a, a}) &&
               std::ranges::equal(g.shape(), std::array{o, n, o, o}) &&
               std::ranges::equal(f.shape(), std::array{n, o}));
  ArrayCheckOutput(f, h, g, d1, d2);
  const auto c = o - a;
  const bool packed = !scratch.empty();
  // Zero products preserve the dense contraction only for finite densities.
  const bool skip_zeros =
      sparse_response && !packed && d2.IsContiguous() &&
      std::ranges::all_of(std::span(d2.data(), d2.Size()),
                          [](auto value) { return SolverFinite(value); });
  std::size_t cube = 0;
  if (packed) {
    ArrayRequire(scratch.size() >= MCSCFGeneralizedFockWorkspace(n, a),
                 ArrayErrorCode::kWorkspace);
    ArrayCheckScratch(scratch, h, g, d1, d2, f);
    cube = ArrayMultiply(a, ArrayMultiply(a, a));
    ArrayRequire(std::max(n, cube) <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
  }
  // The validated shapes bound every index in the contractions below.
  const auto reader = [](NDArray<const T, 4> input) {
    const auto strides = input.strides();
    return [input, s0 = strides[0], s1 = strides[1], s2 = strides[2],
            s3 = strides[3]](std::size_t i, std::size_t j, std::size_t k,
                             std::size_t l) {
      return input.Read(
          as<std::ptrdiff_t>(i) * s0 + as<std::ptrdiff_t>(j) * s1 +
          as<std::ptrdiff_t>(k) * s2 + as<std::ptrdiff_t>(l) * s3);
    };
  };
  const auto eri_at = reader(g), density_at = reader(d2);
  constexpr auto kFilling = spatial ? 2. : 1.;
  const auto row = [&](std::size_t b) {
    for (auto p = 0UZ; p < o; ++p) {
      T value = h.At({p, b});
      for (auto i = 0UZ; i < c; ++i) {
        value += kFilling * eri_at(p, b, i, i) - eri_at(i, b, p, i);
      }
      if (p < c) {
        for (auto r = c; r < o; ++r) {
          for (auto s = c; s < o; ++s) {
            value += d1.At({s - c, r - c}) *
                     (eri_at(p, b, r, s) - eri_at(r, b, p, s) / kFilling);
          }
        }
        f.At({b, p}) = kFilling * value;
      } else {
        for (auto q = 0UZ; q < a; ++q) {
          f.At({b, c + q}) =
              (p == c ? T{} : f.At({b, c + q})) + d1.At({q, p - c}) * value;
        }
      }
    }
    if (packed) {
      return;
    }
    for (auto p = 0UZ; p < a; ++p) {
      for (auto r = 0UZ; r < a; ++r) {
        for (auto s = 0UZ; s < a; ++s) {
          const auto integral = eri_at(c + p, b, c + r, c + s);
          if (skip_zeros && integral == T{}) {
            continue;
          }
          for (auto q = 0UZ; q < a; ++q) {
            f.At({b, c + q}) += density_at(q, s, p, r) * integral;
          }
        }
      }
    }
  };
  if (context && g.Size() >= 65'536 &&
      ThreadingFor(context->Policy()).outer_threads > 1) {
    context->ForEach(n, [&](auto b, WorkerContext) { row(b); });
  } else {
    for (auto b = 0UZ; b < n; ++b) {
      row(b);
    }
  }
  if (packed && n && a) {
    // Keep (p,r,s) in the same order for the integral and density columns.
    const auto eri_size = n * cube, density_size = cube * a;
    const auto active = NDArraySlice::Range(c, o);
    const NDArray<T, 4> eri(scratch.first(eri_size), {n, a, a, a});
    const NDArray<T, 4> density(scratch.subspan(eri_size, density_size),
                                {a, a, a, a});
    const NDArray<T, 2> result(scratch.subspan(eri_size + density_size, n * a),
                               {n, a});
    CopyInto(g.SliceAxis(0, active)
                 .SliceAxis(2, active)
                 .SliceAxis(3, active)
                 .TransposeView({1, 0, 2, 3}),
             eri);
    CopyInto(d2.TransposeView({2, 3, 1, 0}), density);
    MatmulInto(eri.template Reshape<2>({n, cube}).AsConst(),
               density.template Reshape<2>({cube, a}).AsConst(), result);
    CopyInto(result.AsConst(), f.SliceAxis(1, active), T{1}, T{1});
  }
}

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_ORBITAL_HPP
