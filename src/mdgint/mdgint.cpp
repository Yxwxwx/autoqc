#include "mdgint.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "core.hpp"
#include "gto.hpp"
#ifdef MDGINT_SIMD_ENTRY
#include "runtime.hpp"
#endif

namespace mdgint {

bool NativeHotBatchAvailable(const ShellBatch& shells) {
  const int bra = shells[0][0].angular + shells[1][0].angular;
  const int ket = shells[2][0].angular + shells[3][0].angular;
  return (bra == 0 && ket == 0) || (bra == 2 && ket == 2) ||
         (bra == 4 && ket == 4) || (bra == 5 && ket == 1);
}

std::vector<double> NativeHotBatch(const ShellBatch& shells,
                                   Representation representation) {
  const int bra = shells[0][0].angular + shells[1][0].angular;
  const int ket = shells[2][0].angular + shells[3][0].angular;
  switch (13 * bra + ket) {
    case 0:
      return NativeDispatchHotQuartets<0>(shells, representation);
    case 28:
      return NativeDispatchHotQuartets<2>(shells, representation);
    case 56:
      return NativeDispatchHotQuartets<4>(shells, representation);
    case 66:
      return NativeDispatchHotQuartets<5>(shells, representation);
    default:
      throw std::logic_error("Unmigrated native quartet angular group");
  }
}

template <typename Vector>
static std::vector<double> NativeDefaultBatch(const ShellBatch& shells,
                                              Representation representation) {
  const bool pure = representation == Representation::Spherical;
  const auto prepare_bra = [&]<bool kPure>() {
#if MDGINT_SIMD_WIDTH == 8
    if constexpr (std::is_same_v<Vector, NativeMD4HalfVector>) {
      const auto a = shells[0], b = shells[1];
      switch (a[0].angular * 7 + b[0].angular) {
        case 0:
          return NativePreparePairs<0, 0, Vector, kPure>(a, b, 1);
        case 1:
          return NativePreparePairs<0, 1, Vector, kPure>(a, b, 1);
        case 2:
          return NativePreparePairs<0, 2, Vector, kPure>(a, b, 1);
        case 7:
          return NativePreparePairs<1, 0, Vector, kPure>(a, b, 1);
        case 8:
          return NativePreparePairs<1, 1, Vector, kPure>(a, b, 1);
        case 14:
          return NativePreparePairs<2, 0, Vector, kPure>(a, b, 1);
        default:
          throw std::logic_error("Unmatched narrow pair angular group");
      }
    } else
#endif
    {
      return NativePreparePairDispatch<Vector, kPure>(shells[0], shells[1], 1);
    }
  };
  const auto bra = pure ? prepare_bra.template operator()<true>()
                        : prepare_bra.template operator()<false>();
  const auto ket =
      pure ? NativePreparePairDispatch<double, true>(shells[2], shells[3], -1)
           : NativePreparePairDispatch<double, false>(shells[2], shells[3], -1);
  std::array<int, 4> n, angular;
  for (int axis = 0; axis < 4; ++axis) {
    angular[axis] = shells[axis][0].angular;
    n[axis] = Components(angular[axis], representation);
  }
  using Dispatch = std::vector<double> (*)(
      const NativePairBatch<Vector>&, const NativePairBatch<double>&,
      const std::array<int, 4>&, const std::array<int, 4>&, bool);
  constexpr int kOrders = std::is_same_v<Vector, NativeMD4Vector> ? 13 : 3;
  static constexpr auto kTable =
      []<std::size_t... kI>(std::index_sequence<kI...>) {
        return std::array<Dispatch, sizeof...(kI)>{
            &NativeDispatchQuartets<kI, Vector>...};
      }(std::make_index_sequence<kOrders>{});
  return kTable[bra.order](bra, ket, n, angular, pure);
}

std::vector<double> NativeSingleContractionBatch(
    const ShellBatch& shells, Representation representation) {
  if (NativeHotBatchAvailable(shells)) {
    return NativeHotBatch(shells, representation);
  }
#if MDGINT_SIMD_WIDTH == 8
  // LibintX I1 layout bounds the Hermite working set when most SIMD lanes are
  // empty.
  if (representation == Representation::Spherical && shells[0].size() < 4 &&
      shells[0][0].angular + shells[1][0].angular == 12 &&
      shells[2][0].angular + shells[3][0].angular == 12) {
    return NativeFactoredQuartets<6, 6, 6, 6, double, true>(shells);
  }
  // Keep the largest Hermite matrices in scalar ket storage for short batches.
  if (representation == Representation::Spherical && shells[0].size() < 4 &&
      shells[0][0].angular + shells[1][0].angular >= 11 &&
      shells[2][0].angular == 0 && shells[3][0].angular == 0) {
    const ShellBatch reversed{shells[2], shells[3], shells[0], shells[1]};
    const auto values = NativeSingleContractionBatch(reversed, representation);
    const auto bra_count = shells[0].size(), ket_count = shells[2].size();
    const int nab =
        (2 * shells[0][0].angular + 1) * (2 * shells[1][0].angular + 1);
    std::vector<double> output(values.size());
    for (std::size_t kl = 0; kl < ket_count; ++kl) {
      for (std::size_t ij = 0; ij < bra_count; ++ij) {
        std::copy_n(values.data() + (ij * ket_count + kl) * nab, nab,
                    output.data() + (kl * bra_count + ij) * nab);
      }
    }
    return output;
  }
#endif
#if MDGINT_SIMD_WIDTH == 8 && defined(MDGINT_PROJECTION_AVX512VL)
  if (representation == Representation::Spherical && shells[0].size() <= 4 &&
      shells[0][0].angular == shells[1][0].angular) {
    const int a = shells[0][0].angular;
    const int c = shells[2][0].angular, d = shells[3][0].angular;
    if (a == 1 && ((c == 2 && d == 3) || (c == 3 && (d == 2 || d == 3)) ||
                   (c == 4 && d == 4)))
      return NativeLowHalfQuartets<2>(shells);
    if (a == 2 && c == 3 && d == 3)
      return NativeLowHalfQuartets<4>(shells);
    if (a == 3 && ((c == 1 && d == 5) || (c == 5 && d == 1)))
      return NativeLowHalfQuartets<6>(shells);
  }
  // Short high-order batches halve Hermite storage without splitting occupied
  // lanes.
  if (representation == Representation::Spherical && shells[0].size() <= 4 &&
      shells[0][0].angular + shells[1][0].angular >= 8 &&
      shells[2][0].angular + shells[3][0].angular >= 8) {
    const auto bra = NativePreparePairDispatch<NativeMD4HalfVector, true>(
        shells[0], shells[1], 1);
    const auto ket =
        NativePreparePairDispatch<double, true>(shells[2], shells[3], -1);
    std::array<int, 4> n, angular;
    for (int axis = 0; axis < 4; ++axis) {
      angular[axis] = shells[axis][0].angular;
      n[axis] = 2 * angular[axis] + 1;
    }
    using Dispatch = std::vector<double> (*)(
        const NativePairBatch<NativeMD4HalfVector>&,
        const NativePairBatch<double>&, const std::array<int, 4>&,
        const std::array<int, 4>&);
    static constexpr auto table =
        []<std::size_t... kI>(std::index_sequence<kI...>) {
          return std::array<Dispatch, sizeof...(kI)>{
              &NativeDispatchHighQuartets<kI + 8>...};
        }(std::make_index_sequence<5>{});
    return table[bra.order - 8](bra, ket, n, angular);
  }
#endif
#if MDGINT_SIMD_WIDTH == 8
  if (shells[0].size() <= 4 &&
      shells[0][0].angular + shells[1][0].angular <= 2) {
    return NativeDefaultBatch<NativeMD4HalfVector>(shells, representation);
  }
#endif
  return NativeDefaultBatch<NativeMD4Vector>(shells, representation);
}

std::vector<double> NativeBatch(const ShellBatch& shells,
                                Representation representation) {
  std::array<std::size_t, 4> contractions, n;
  bool single = true;
  for (int axis = 0; axis < 4; ++axis) {
    contractions[axis] = static_cast<std::size_t>(shells[axis][0].contractions);
    n[axis] = static_cast<std::size_t>(
        Components(shells[axis][0].angular, representation));
    single &= contractions[axis] == 1;
  }
  if (single) {
    return NativeSingleContractionBatch(shells, representation);
  }
  // Each contraction is a native shell; batch them together to fill SIMD lanes.
  std::array<std::vector<Shell>, 4> expanded;
  for (int side = 0; side < 2; ++side) {
    const int a = 2 * side, b = a + 1;
    for (int axis : {a, b}) {
      expanded[axis].reserve(shells[a].size() * contractions[a] *
                             contractions[b]);
    }
    for (std::size_t pair = 0; pair < shells[a].size(); ++pair) {
      for (std::size_t ca = 0; ca < contractions[a]; ++ca) {
        for (std::size_t cb = 0; cb < contractions[b]; ++cb) {
          for (int axis : {a, b}) {
            const auto& source = shells[axis][pair];
            auto& shell = expanded[axis].emplace_back(source);
            const auto coefficients =
                std::span(source.coefficients)
                    .subspan((axis == a ? ca : cb) * source.exponents.size(),
                             source.exponents.size());
            // Remove exact zeros before primitive pairing and SIMD padding.
            std::size_t active = 0;
            for (std::size_t p = 0; p < source.exponents.size(); ++p) {
              if (coefficients[p] == 0) {
                continue;
              }
              shell.exponents[active] = source.exponents[p];
              shell.coefficients[active++] = coefficients[p];
            }
            if (!active) {
              shell.coefficients[0] = 0;
            }
            shell.exponents.resize(std::max(active, std::size_t{1}));
            shell.coefficients.resize(shell.exponents.size());
            shell.contractions = 1;
          }
        }
      }
    }
  }
  const auto values = NativeSingleContractionBatch(
      {expanded[0], expanded[1], expanded[2], expanded[3]}, representation);
  std::vector<double> output(values.size());
  const auto nb = shells[0].size(), nk = shells[2].size();
  const auto block = n[0] * n[1] * n[2] * n[3];
  const auto ab = contractions[0] * contractions[1],
             cd = contractions[2] * contractions[3];
  const auto db = n[1] * contractions[1];
  const auto dc = n[2] * contractions[2];
  const auto dd = n[3] * contractions[3];
  for (std::size_t kl = 0; kl < nk; ++kl) {
    for (std::size_t ij = 0; ij < nb; ++ij) {
      for (std::size_t ca = 0; ca < contractions[0]; ++ca) {
        for (std::size_t cb = 0; cb < contractions[1]; ++cb) {
          for (std::size_t cc = 0; cc < contractions[2]; ++cc) {
            for (std::size_t ce = 0; ce < contractions[3]; ++ce) {
              const auto source =
                  ((kl * cd + cc * contractions[3] + ce) * nb * ab + ij * ab +
                   ca * contractions[1] + cb) *
                  block;
              const auto target = (kl * nb + ij) * block * ab * cd;
              for (std::size_t a = 0; a < n[0]; ++a) {
                for (std::size_t b = 0; b < n[1]; ++b) {
                  for (std::size_t c = 0; c < n[2]; ++c) {
                    std::copy_n(
                        values.data() + source +
                            ((a * n[1] + b) * n[2] + c) * n[3],
                        n[3],
                        output.data() + target +
                            (((ca * n[0] + a) * db + cb * n[1] + b) * dc +
                             cc * n[2] + c) *
                                dd +
                            ce * n[3]);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return output;
}

template <Representation rep>
static std::vector<double> ComputeTwo(Operator op, const Shell& a,
                                      const Shell& b, const Shell& c,
                                      const Shell& d, Accuracy accuracy) {
  Validate(op, 4, false);
  Validate(a);
  Validate(b);
  Validate(c);
  Validate(d);
  Validate(accuracy);
  if (accuracy.arithmetic == Arithmetic::Extended) {
    const auto result = TwoImpl<long double>(a, b, c, d, rep, accuracy);
    return {result.begin(), result.end()};
  }
  return TwoImpl<double>(a, b, c, d, rep, accuracy);
}
template <Representation rep>
static std::vector<double> ComputeBatch(Operator op, const ShellBatch& shells,
                                        Accuracy accuracy) {
  Validate(op, 4, false);
  const auto total = BatchSize(shells, rep, accuracy);
  if (!total) {
    return {};
  }
  if (accuracy.arithmetic == Arithmetic::Extended) {
    return DirectBatch<long double>(shells, rep, accuracy, total);
  }
  return NativeBatch(shells, rep);
}
std::vector<double> ComputeCart(Operator op, const Shell& a, const Shell& b,
                                const Shell& c, const Shell& d,
                                Accuracy accuracy) {
  return ComputeTwo<Representation::Cartesian>(op, a, b, c, d, accuracy);
}
std::vector<double> ComputeSph(Operator op, const Shell& a, const Shell& b,
                               const Shell& c, const Shell& d,
                               Accuracy accuracy) {
  return ComputeTwo<Representation::Spherical>(op, a, b, c, d, accuracy);
}
std::vector<double> ComputeCart(Operator op, const ShellBatch& shells,
                                Accuracy accuracy) {
  return ComputeBatch<Representation::Cartesian>(op, shells, accuracy);
}
std::vector<double> ComputeSph(Operator op, const ShellBatch& shells,
                               Accuracy accuracy) {
  return ComputeBatch<Representation::Spherical>(op, shells, accuracy);
}

#ifdef MDGINT_SIMD_ENTRY
extern "C" const IntegralKernelTable* MDGINT_SIMD_ENTRY() {
  static constexpr IntegralKernelTable kKernels{
      {ComputeCart, ComputeCart, ComputeCart},
      {ComputeSph, ComputeSph, ComputeSph},
      {ComputeSpinor, ComputeSpinor, ComputeSpinor}};
  return &kKernels;
}
#endif

}  // namespace mdgint
