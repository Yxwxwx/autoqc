#include "boys.hpp"

#include <cmath>
#include <numbers>
#include <utility>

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

}  // namespace mdgint
