#ifndef MDGINT_RUNTIME_HPP
#define MDGINT_RUNTIME_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <type_traits>
#include <vector>

#include "mdgint.hpp"

namespace mdgint {

// Shared metadata/alias preflight; these helpers do not enter an ISA kernel.
PauliBatchRequirements PauliBatchBounds(std::span<const PreparedPauli> tasks);
void CheckPauliBatch(std::span<const PreparedPauli> tasks,
                     const PauliBatchRequirements& requirements,
                     std::span<double> output, std::span<std::byte> workspace,
                     WriteMode mode);

// Selected packet width (0, 4 or 8), local and allocation-free. Runtime builds
// include CPU/OS checks; fixed-ISA builds report their configured width.
int SimdWidth() noexcept;

// Require room for preparation/projection costs after primitive reuse and
// padding.
inline bool NativeHigherGeneralWorthwhile(const ShellBatchView& batch) {
  std::array<double, 2> old_work{}, new_work{};
  for (std::size_t side = 0; side < 2; ++side) {
    if (batch[2 * side].size() > 64) {
      return false;
    }
    for (std::size_t pair = 0; pair < batch[2 * side].size(); ++pair) {
      const auto& left = batch[2 * side][pair];
      const auto& right = batch[2 * side + 1][pair];
      std::array<std::size_t, 2> total{}, unique{};
      for (std::size_t axis = 0; axis < 2; ++axis) {
        const auto& shell = axis == 0 ? left : right;
        if (shell.exponents.size() > 16 || shell.contractions > 4) {
          return false;
        }
        std::array<std::size_t, 4> active{};
        for (std::size_t p = 0; p < shell.exponents.size(); ++p) {
          if (shell.exponents[p] < 0x1p-32 || shell.exponents[p] > 0x1p32) {
            return false;
          }
          bool any = false;
          for (int c = 0; c < shell.contractions; ++c) {
            const double coefficient =
                std::abs(shell.coefficients[c * shell.exponents.size() + p]);
            // Retain original arithmetic when scaling could lose finite values.
            if (coefficient != 0 &&
                (coefficient < 0x1p-200 || coefficient > 0x1p200)) {
              return false;
            }
            const bool nonzero = coefficient != 0;
            active[c] += nonzero;
            any |= nonzero;
          }
          unique[axis] += any;
        }
        for (int c = 0; c < shell.contractions; ++c) {
          total[axis] += std::max<std::size_t>(1, active[c]);
        }
      }
      double old = static_cast<double>(total[0] * total[1]);
      if (side == 1 && &left == &right) {
        for (int c = 0; c < left.contractions; ++c) {
          std::size_t active = 0;
          for (std::size_t p = 0; p < left.exponents.size(); ++p) {
            active += left.coefficients[c * left.exponents.size() + p] != 0;
          }
          active = std::max<std::size_t>(1, active);
          old -= static_cast<double>(active * (active - 1) / 2);
        }
      }
      const auto count = &left == &right ? unique[0] * (unique[0] + 1) / 2
                                         : unique[0] * unique[1];
      old_work[side] += old;
      new_work[side] +=
          static_cast<double>(side == 0 ? (count + 7) / 8 : count);
    }
  }
  // Lower bound on old eight-lane R work; require room for panel/weight costs.
  return old_work[0] * old_work[1] >= 2.0 * 8.0 * new_work[0] * new_work[1];
}

// Share primitive values only when the bounded contraction path is eligible.
inline bool GeneralCoulombBatch(const ShellBatchView& shells,
                                bool higher_order = true) {
  int order = 0;
  for (const auto axis : shells) {
    if (axis.empty()) {
      return false;
    }
    order += axis[0].angular;
    if ((!higher_order && order > 2) || axis[0].angular > 2) {
      return false;
    }
  }
  if ((shells[0][0].contractions == 1 && shells[1][0].contractions == 1) &&
      (shells[2][0].contractions == 1 && shells[3][0].contractions == 1)) {
    return false;
  }
  bool multiple_primitives = false;
  if (order != 0) {
    // Bound the extra angular projection; larger shapes retain the original
    // kernel.
    for (const auto axis : shells) {
      if (axis.size() > 64 || axis[0].contractions > 4) {
        return false;
      }
    }
    // Small contraction matrices already benefit from quartet SIMD.
    if (order == 2 && shells[0][0].angular + shells[1][0].angular == 1 &&
        shells[0][0].contractions * shells[1][0].contractions <= 2 &&
        shells[2][0].contractions * shells[3][0].contractions <= 2 &&
        shells[0].size() > 1) {
      return false;
    }
    for (std::size_t a = 0; a < 4; a += 2) {
      for (std::size_t i = 0; i < shells[a].size(); ++i) {
        const auto nb = shells[a + 1][i].exponents.size();
        if (nb == 0 || shells[a][i].exponents.size() > 128 / nb) {
          return false;
        }
        multiple_primitives |= nb > 1 || shells[a][i].exponents.size() > 1;
      }
    }
  }
  return order > 2 ? NativeHigherGeneralWorthwhile(shells)
                   : order != 2 || multiple_primitives;
}
template <typename T>
struct IntegralKernels {
  std::vector<T> (*one)(Operator, const Shell&, const Shell&,
                        const std::vector<Nucleus>&, Accuracy);
  std::vector<T> (*two)(Operator, const Shell&, const Shell&, const Shell&,
                        const Shell&, Accuracy);
  std::vector<T> (*batch)(Operator, const ShellBatchView&, Accuracy);
};
struct IntegralKernelTable {
  IntegralKernels<double> cartesian, spherical;
  IntegralKernels<std::complex<double>> spinor;
  std::size_t (*pauli_workspace)(Operator, const std::array<ShellShape, 4>&,
                                 Accuracy);
  PreparedPauli (*prepare_pauli)(Operator, const Shell&, const Shell&,
                                 const Shell&, const Shell&, Accuracy);
  std::size_t (*pauli_batch_workspace)(Operator,
                                       const std::array<ShellShape, 4>&,
                                       std::size_t, Accuracy);
  PauliBatchRequirements (*pauli_batch)(std::span<const PreparedPauli>);
  void (*pauli_batch_into)(std::span<const PreparedPauli>, std::span<double>,
                           std::span<std::byte>, WriteMode);
};
static_assert(std::is_trivially_copyable_v<PreparedPauli>);
static_assert(std::is_standard_layout_v<IntegralKernelTable> &&
              std::is_trivially_copyable_v<IntegralKernelTable>);

}  // namespace mdgint
#endif
