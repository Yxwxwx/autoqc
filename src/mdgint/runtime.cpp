#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include "boys.hpp"
#include "mdgint.hpp"

#ifdef MDGINT_RUNTIME_SIMD
#include "runtime.hpp"
#include "utils/simd.hpp"
#endif

namespace mdgint {

// One baseline initializer is shared by every ISA implementation.
const BoysInterpolation kBoysInterpolation = [] {
  BoysInterpolation data{};
  for (int k = 0; k < 8; ++k) {
    data.nodes[k] =
        std::cos(((2 * k + 1) * std::numbers::pi_v<long double>) / 16) / 2;
  }
  data.polynomial[0][0] = data.polynomial[1][1] = 1;
  for (int i = 2; i < 8; ++i) {
    for (int k = 0; k <= i; ++k) {
      data.polynomial[i][k] = (k ? 2 * data.polynomial[i - 1][k - 1] : 0) -
                              data.polynomial[i - 2][k];
    }
  }
  auto& matrix = data.lu;
  for (int row = 0; row < 8; ++row) {
    for (int column = 0; column < 8; ++column) {
      long double power = 1;
      for (int k = 0; k <= column; ++k) {
        matrix[row][column] += power * data.polynomial[column][k];
        power *= data.nodes[row];
      }
    }
  }
  const auto absolute = [](long double value) {
    return value < 0 ? -value : value;
  };
  for (int k = 0; k < 8; ++k) {
    int pivot_row = k, pivot_column = k;
    for (int column = k; column < 8; ++column) {
      for (int row = k; row < 8; ++row) {
        if (absolute(matrix[row][column]) >
            absolute(matrix[pivot_row][pivot_column])) {
          pivot_row = row;
          pivot_column = column;
        }
      }
    }
    data.row_swaps[k] = pivot_row;
    data.column_swaps[k] = pivot_column;
    std::swap(matrix[k], matrix[pivot_row]);
    for (auto& row : matrix) {
      std::swap(row[k], row[pivot_column]);
    }
    for (int row = k + 1; row < 8; ++row) {
      matrix[row][k] /= matrix[k][k];
    }
    for (int column = k + 1; column < 8; ++column) {
      for (int row = k + 1; row < 8; ++row) {
        matrix[row][column] -= matrix[row][k] * matrix[k][column];
      }
    }
  }
  return data;
}();

int Components(int angular, Representation representation) {
  if (angular < 0 || angular > 6) {
    throw std::invalid_argument("Angular momentum must be between 0 and 6");
  }
  return representation == Representation::Cartesian
             ? (angular + 1) * (angular + 2) / 2
             : 2 * angular + 1;
}

int SpinorComponents(int angular) {
  if (angular < 0 || angular > 6) {
    throw std::invalid_argument("Angular momentum must be between 0 and 6");
  }
  return 4 * angular + 2;
}

#ifdef MDGINT_RUNTIME_SIMD
extern "C" const IntegralKernelTable* AutoqcMdBaseline();
extern "C" const IntegralKernelTable* AutoqcMdAvx2();
extern "C" const IntegralKernelTable* AutoqcMdAvx512();

static const IntegralKernelTable& SelectedIntegralKernels() noexcept {
  static const IntegralKernelTable* const kKernels = [] {
    switch (autoqc::SimdRuntimeIsa()) {
      case autoqc::SimdIsa::kBaseline:
        return AutoqcMdBaseline();
      case autoqc::SimdIsa::kAvx2:
        return AutoqcMdAvx2();
      case autoqc::SimdIsa::kAvx512:
        return AutoqcMdAvx512();
    }
    return AutoqcMdBaseline();
  }();
  return *kKernels;
}

std::vector<double> ComputeCart(Operator op, const Shell& a, const Shell& b,
                                const std::vector<Nucleus>& nuclei,
                                Accuracy accuracy) {
  return SelectedIntegralKernels().cartesian.one(op, a, b, nuclei, accuracy);
}
std::vector<double> ComputeSph(Operator op, const Shell& a, const Shell& b,
                               const std::vector<Nucleus>& nuclei,
                               Accuracy accuracy) {
  return SelectedIntegralKernels().spherical.one(op, a, b, nuclei, accuracy);
}
std::vector<std::complex<double>> ComputeSpinor(
    Operator op, const Shell& a, const Shell& b,
    const std::vector<Nucleus>& nuclei, Accuracy accuracy) {
  return SelectedIntegralKernels().spinor.one(op, a, b, nuclei, accuracy);
}
std::vector<double> ComputeCart(Operator op, const Shell& a, const Shell& b,
                                const Shell& c, const Shell& d,
                                Accuracy accuracy) {
  return SelectedIntegralKernels().cartesian.two(op, a, b, c, d, accuracy);
}
std::vector<double> ComputeSph(Operator op, const Shell& a, const Shell& b,
                               const Shell& c, const Shell& d,
                               Accuracy accuracy) {
  return SelectedIntegralKernels().spherical.two(op, a, b, c, d, accuracy);
}
std::vector<std::complex<double>> ComputeSpinor(Operator op, const Shell& a,
                                                const Shell& b, const Shell& c,
                                                const Shell& d,
                                                Accuracy accuracy) {
  return SelectedIntegralKernels().spinor.two(op, a, b, c, d, accuracy);
}
std::vector<double> ComputeCart(Operator op, const ShellBatch& shells,
                                Accuracy accuracy) {
  return SelectedIntegralKernels().cartesian.batch(op, shells, accuracy);
}
std::vector<double> ComputeSph(Operator op, const ShellBatch& shells,
                               Accuracy accuracy) {
  return SelectedIntegralKernels().spherical.batch(op, shells, accuracy);
}
std::vector<std::complex<double>> ComputeSpinor(Operator op,
                                                const ShellBatch& shells,
                                                Accuracy accuracy) {
  return SelectedIntegralKernels().spinor.batch(op, shells, accuracy);
}
#endif

}  // namespace mdgint
