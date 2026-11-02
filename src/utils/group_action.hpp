#ifndef AUTOQC_UTILS_GROUP_ACTION_HPP
#define AUTOQC_UTILS_GROUP_ACTION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/point_group.hpp"

namespace autoqc {

// U(g)e_i = phase[g*n+i] e_destination[g*n+i]. Borrowed tables must remain
// immutable and alive throughout use. Validation establishes a representation,
// not geometry, operator, spin/TR or state symmetry. No owning tensor is added.
template <PointGroup group>
class SignedPointGroupAction {
 public:
  using Table = PointGroupTable<group>;
  SignedPointGroupAction(std::size_t dimension,
                         std::span<const std::size_t> destination,
                         std::span<const std::int8_t> phase)
      : n_(dimension), destination_(destination), phase_(phase) {
    const auto count = ArrayMultiply(n_, Table::kOrder);
    ArrayRequire(destination.size() == count && phase.size() == count,
                 ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < count; ++i) {
      ArrayRequire(destination[i] < n_ && (phase[i] == 1 || phase[i] == -1),
                   ArrayErrorCode::kLayout);
    }
    for (std::size_t i = 0; i < n_; ++i) {
      ArrayRequire(Destination(0, i) == i && Phase(0, i) == 1,
                   ArrayErrorCode::kLayout);
    }
    for (std::uint16_t g = 0; g < Table::kOrder; ++g) {
      for (std::uint16_t h = 0; h < Table::kOrder; ++h) {
        const auto gh = Table::Multiply(g, h);
        for (std::size_t i = 0; i < n_; ++i) {
          const auto j = Destination(h, i);
          ArrayRequire(Destination(g, j) == Destination(gh, i) &&
                           Phase(g, j) * Phase(h, i) == Phase(gh, i),
                       ArrayErrorCode::kLayout);
        }
      }
    }
  }
  std::size_t Dimension() const {
    return n_;
  }

  // Maximum absolute entry of U(g)^dagger A U(g)-A, over all elements.
  // This is a diagnostic, not a relative tolerance or a physical certificate.
  template <class T>
  double InvarianceError(NDArray<const T, 2> matrix) const {
    CheckMatrix(matrix);
    double error = 0;
    for (std::uint16_t g = 0; g < Table::kOrder; ++g) {
      for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t j = 0; j < n_; ++j) {
          const auto difference =
              matrix.At({Destination(g, i), Destination(g, j)}) *
                  static_cast<double>(Phase(g, i) * Phase(g, j)) -
              matrix.At({i, j});
          error = std::max(error, static_cast<double>(std::abs(difference)));
        }
      }
    }
    return error;
  }

  // Classify actual columns, including within degenerate eigenspaces. Labels
  // alone never certify the columns. Failure leaves labels partially written.
  template <class T>
  void OrbitalIrrepsInto(NDArray<const T, 2> coefficients,
                         std::span<std::uint16_t> labels,
                         double tolerance = 1e-10) const {
    ArrayRequire(!coefficients.IsDistributed() &&
                     coefficients.shape()[0] == n_ &&
                     labels.size() == coefficients.shape()[1],
                 ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(tolerance) && tolerance > 0,
                 ArrayErrorCode::kNumeric);
    ArrayCheckScratch(labels, coefficients);
    for (auto bytes : {std::as_bytes(destination_), std::as_bytes(phase_),
                       std::as_bytes(std::span(this, 1))}) {
      ArrayRequire(!ArrayRangesOverlap(labels.data(), labels.size_bytes(),
                                       bytes.data(), bytes.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    for (std::size_t j = 0; j < labels.size(); ++j) {
      double scale = 0;
      for (std::size_t p = 0; p < n_; ++p) {
        ArrayRequire(std::isfinite(std::abs(coefficients.At({p, j}))),
                     ArrayErrorCode::kNumeric);
        scale = std::max(
            scale, static_cast<double>(std::abs(coefficients.At({p, j}))));
      }
      ArrayRequire(scale > 0, ArrayErrorCode::kLayout);
      std::size_t match = Table::kIrrepCount;
      for (std::uint16_t irrep = 0; irrep < Table::kIrrepCount; ++irrep) {
        double error = 0;
        for (std::uint16_t g = 0; g < Table::kOrder; ++g) {
          for (std::size_t p = 0; p < n_; ++p) {
            error = std::max(error,
                             static_cast<double>(std::abs(
                                 T(Phase(g, p)) * coefficients.At({p, j}) -
                                 T(Table::Character(irrep, g)) *
                                     coefficients.At({Destination(g, p), j}))));
          }
        }
        if (error <= tolerance * std::max(1., scale)) {
          ArrayRequire(match == Table::kIrrepCount, ArrayErrorCode::kLayout);
          match = irrep;
        }
      }
      ArrayRequire(match < Table::kIrrepCount, ArrayErrorCode::kLayout);
      labels[j] = static_cast<std::uint16_t>(match);
    }
  }

  // Full Euclidean-orthonormal SALCs, grouped by irrep. Within each irrep,
  // one column per contributing coordinate orbit, seeded at its least index.
  // These columns are not in general S-orthonormal. Caller owns n*n output
  // and n labels; all scratch is fixed to at most |G| coordinates.
  void SALCInto(NDArray<double, 2> output,
                std::span<std::uint16_t> irreps) const {
    ArrayRequire(!output.IsDistributed() && output.shape()[0] == n_ &&
                     output.shape()[1] == n_ && irreps.size() == n_,
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output);
    ArrayCheckScratch(destination_, output);
    ArrayCheckScratch(phase_, output);
    ArrayCheckScratch(irreps, output);
    ArrayCheckScratch(std::span(this, 1), output);
    ArrayRequire(!ArrayRangesOverlap(irreps.data(), irreps.size_bytes(), this,
                                     sizeof(*this)),
                 ArrayErrorCode::kAliasing);
    for (auto metadata : {std::as_bytes(destination_), std::as_bytes(phase_)}) {
      ArrayRequire(!ArrayRangesOverlap(irreps.data(), irreps.size_bytes(),
                                       metadata.data(), metadata.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < n_; ++j) {
        output.At({i, j}) = 0;
      }
    }
    std::size_t column = 0;
    for (std::uint16_t irrep = 0; irrep < Table::kIrrepCount; ++irrep) {
      for (std::size_t seed = 0; seed < n_; ++seed) {
        std::array<std::size_t, Table::kOrder> rows{};
        std::array<double, Table::kOrder> values{};
        std::size_t count = 0;
        bool canonical = true;
        for (std::uint16_t g = 0; g < Table::kOrder; ++g) {
          const auto row = Destination(g, seed);
          if (row < seed) {
            canonical = false;
            break;
          }
          std::size_t position = 0;
          while (position < count && rows[position] != row) {
            ++position;
          }
          if (position == count) {
            rows[count++] = row;
          }
          values[position] += Table::Character(irrep, g) * Phase(g, seed);
        }
        if (!canonical) {
          continue;
        }
        double norm = 0;
        for (std::size_t k = 0; k < count; ++k) {
          norm += values[k] * values[k];
        }
        if (norm == 0) {
          continue;
        }
        norm = std::sqrt(norm);
        for (std::size_t k = 0; k < count; ++k) {
          output.At({rows[k], column}) = values[k] / norm;
        }
        irreps[column++] = irrep;
      }
    }
  }

 private:
  std::size_t Destination(std::uint16_t g, std::size_t i) const {
    return destination_[g * n_ + i];
  }
  int Phase(std::uint16_t g, std::size_t i) const {
    return phase_[g * n_ + i];
  }
  template <class T>
  void CheckMatrix(NDArray<const T, 2> matrix) const {
    ArrayRequire(!matrix.IsDistributed() && matrix.shape()[0] == n_ &&
                     matrix.shape()[1] == n_,
                 ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < n_; ++j) {
        ArrayRequire(std::isfinite(std::abs(matrix.At({i, j}))),
                     ArrayErrorCode::kNumeric);
      }
    }
  }
  std::size_t n_;
  std::span<const std::size_t> destination_;
  std::span<const std::int8_t> phase_;
};

// Exact multiplication by i^exponent, including signed-zero semantics.
constexpr std::complex<double> MonomialQuarterTurn(unsigned exponent,
                                                   std::complex<double> value) {
  switch (exponent) {
    case 0:
      return value;
    case 1:
      return {-value.imag(), value.real()};
    case 2:
      return {-value.real(), -value.imag()};
    case 3:
      return {value.imag(), -value.real()};
    default:
      ArrayRequire(false, ArrayErrorCode::kLayout);
      return {};
  }
}

inline void MonomialCheckMatrix(NDArray<const std::complex<double>, 2> a,
                                std::size_t rows, std::size_t columns) {
  ArrayRequire(
      !a.IsDistributed() && a.shape()[0] == rows && a.shape()[1] == columns,
      ArrayErrorCode::kShape);
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < columns; ++j) {
      ArrayRequire(std::isfinite(std::abs(a.At({i, j}))),
                   ArrayErrorCode::kNumeric);
    }
  }
}

// Maps have already been validated by their immutable group/antiunitary view.
template <bool conjugate>
inline void MonomialApplyInto(std::span<const std::size_t> destination,
                              std::span<const std::uint8_t> phase,
                              NDArray<const std::complex<double>, 2> input,
                              NDArray<std::complex<double>, 2> output) {
  MonomialCheckMatrix(input, destination.size(), input.shape()[1]);
  ArrayRequire(!output.IsDistributed() && !output.IsConjugated() &&
                   std::ranges::equal(output.shape(), input.shape()),
               ArrayErrorCode::kShape);
  ArrayCheckOutput(output, input);
  for (std::size_t i = 0; i < destination.size(); ++i) {
    for (std::size_t j = 0; j < input.shape()[1]; ++j) {
      auto value = input.At({i, j});
      if constexpr (conjugate) {
        value = {value.real(), -value.imag()};
      }
      output.At({destination[i], j}) = MonomialQuarterTurn(phase[i], value);
    }
  }
}

template <bool conjugate>
inline double MonomialInvarianceError(
    std::span<const std::size_t> destination,
    std::span<const std::uint8_t> phase,
    NDArray<const std::complex<double>, 2> a) {
  const auto n = destination.size();
  MonomialCheckMatrix(a, n, n);
  double error = 0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      auto expected = a.At({i, j});
      if constexpr (conjugate) {
        expected = {expected.real(), -expected.imag()};
      }
      const auto actual =
          MonomialQuarterTurn((phase[j] + 4 - phase[i]) & 3,
                              a.At({destination[i], destination[j]}));
      error = std::max(error, std::abs(actual - expected));
    }
  }
  return error;
}

template <bool conjugate>
inline double MonomialIntertwiningError(
    std::span<const std::size_t> left, std::span<const std::uint8_t> left_phase,
    std::span<const std::size_t> right,
    std::span<const std::uint8_t> right_phase,
    NDArray<const std::complex<double>, 2> a) {
  MonomialCheckMatrix(a, left.size(), right.size());
  double error = 0;
  for (std::size_t i = 0; i < left.size(); ++i) {
    for (std::size_t j = 0; j < right.size(); ++j) {
      auto value = a.At({i, j});
      if constexpr (conjugate) {
        value = {value.real(), -value.imag()};
      }
      error = std::max(
          error, std::abs(MonomialQuarterTurn(left_phase[i], value) -
                          MonomialQuarterTurn(right_phase[j],
                                              a.At({left[i], right[j]}))));
    }
  }
  return error;
}

// U(g)e_i=i^phase[g*n+i] e_destination[g*n+i]. This validates an actual
// unitary monomial representation, not geometry/H/state. Borrowed maps must
// remain immutable and alive. No dense group matrices or dynamic storage.
template <class Group>
class MonomialGroupAction {
 public:
  static_assert(Group::kIdentity < Group::kOrder);
  static_assert(Group::kOrder > 0 &&
                Group::kOrder <= std::numeric_limits<std::uint16_t>::max());
  MonomialGroupAction(std::size_t dimension,
                      std::span<const std::size_t> destination,
                      std::span<const std::uint8_t> phase)
      : n_(dimension), destination_(destination), phase_(phase) {
    const auto count = ArrayMultiply(n_, Group::kOrder);
    (void)ArrayMultiply(count, sizeof(std::size_t));
    ArrayRequire(destination.size() == count && phase.size() == count,
                 ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < count; ++i) {
      ArrayRequire(destination[i] < n_ && phase[i] < 4,
                   ArrayErrorCode::kLayout);
    }
    for (std::size_t i = 0; i < n_; ++i) {
      ArrayRequire(destination_[Group::kIdentity * n_ + i] == i &&
                       phase_[Group::kIdentity * n_ + i] == 0,
                   ArrayErrorCode::kLayout);
    }
    for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
      for (std::uint16_t h = 0; h < Group::kOrder; ++h) {
        const auto gh = Group::Multiply(g, h);
        ArrayRequire(gh < Group::kOrder, ArrayErrorCode::kLayout);
        for (std::size_t i = 0; i < n_; ++i) {
          const auto j = destination_[h * n_ + i];
          ArrayRequire(destination_[g * n_ + j] == destination_[gh * n_ + i] &&
                           ((phase_[g * n_ + j] + phase_[h * n_ + i]) & 3) ==
                               phase_[gh * n_ + i],
                       ArrayErrorCode::kLayout);
        }
      }
    }
  }
  std::size_t Dimension() const {
    return n_;
  }
  std::span<const std::size_t> Destinations(std::uint16_t g) const {
    ArrayRequire(g < Group::kOrder, ArrayErrorCode::kBounds);
    return destination_.subspan(g * n_, n_);
  }
  std::span<const std::uint8_t> Phases(std::uint16_t g) const {
    ArrayRequire(g < Group::kOrder, ArrayErrorCode::kBounds);
    return phase_.subspan(g * n_, n_);
  }
  void ApplyInto(std::uint16_t g, NDArray<const std::complex<double>, 2> input,
                 NDArray<std::complex<double>, 2> output) const {
    ArrayCheckScratch(destination_, output);
    ArrayCheckScratch(phase_, output);
    ArrayCheckScratch(std::span(this, 1), output);
    MonomialApplyInto<false>(Destinations(g), Phases(g), input, output);
  }
  // max|U^dagger A U-A|; no Hermiticity or metric-positivity assumption.
  double InvarianceError(NDArray<const std::complex<double>, 2> matrix) const {
    double error = 0;
    for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
      error = std::max(error, MonomialInvarianceError<false>(
                                  Destinations(g), Phases(g), matrix));
    }
    return error;
  }
  // max|U_left A-A U_right|, including rectangular frame/lift maps.
  double IntertwiningError(
      const MonomialGroupAction& right,
      NDArray<const std::complex<double>, 2> matrix) const {
    double error = 0;
    for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
      error =
          std::max(error, MonomialIntertwiningError<false>(
                              Destinations(g), Phases(g), right.Destinations(g),
                              right.Phases(g), matrix));
    }
    return error;
  }

 private:
  std::size_t n_;
  std::span<const std::size_t> destination_;
  std::span<const std::uint8_t> phase_;
};

// Theta=J K with quarter-turn monomial J, independently verified Theta^2=eta I.
// eta is a model-supplied +1/-1, not a TR eigenvalue or an irrep tag.
class MonomialAntiunitaryAction {
 public:
  MonomialAntiunitaryAction(std::span<const std::size_t> destination,
                            std::span<const std::uint8_t> phase,
                            int square_sign)
      : destination_(destination), phase_(phase), eta_(square_sign) {
    const auto n = destination.size();
    (void)ArrayMultiply(n, sizeof(std::size_t));
    ArrayRequire(phase.size() == n && (eta_ == 1 || eta_ == -1),
                 ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < n; ++i) {
      ArrayRequire(destination[i] < n && phase[i] < 4, ArrayErrorCode::kLayout);
    }
    for (std::size_t i = 0; i < n; ++i) {
      const auto j = destination[i];
      ArrayRequire(destination[j] == i &&
                       ((phase[j] + 4 - phase[i]) & 3) == (eta_ == 1 ? 0 : 2),
                   ArrayErrorCode::kLayout);
    }
  }
  std::size_t Dimension() const {
    return destination_.size();
  }
  int SquareSign() const {
    return eta_;
  }
  std::span<const std::size_t> Destinations() const {
    return destination_;
  }
  std::span<const std::uint8_t> Phases() const {
    return phase_;
  }
  void ApplyInto(NDArray<const std::complex<double>, 2> input,
                 NDArray<std::complex<double>, 2> output) const {
    ArrayCheckScratch(destination_, output);
    ArrayCheckScratch(phase_, output);
    ArrayCheckScratch(std::span(this, 1), output);
    MonomialApplyInto<true>(destination_, phase_, input, output);
  }
  // max|J^dagger A J-A*|, equivalent to J A* J^dagger=A for unitary J.
  double InvarianceError(NDArray<const std::complex<double>, 2> matrix) const {
    return MonomialInvarianceError<true>(destination_, phase_, matrix);
  }
  double IntertwiningError(
      const MonomialAntiunitaryAction& right,
      NDArray<const std::complex<double>, 2> matrix) const {
    ArrayRequire(eta_ == right.eta_, ArrayErrorCode::kLayout);
    return MonomialIntertwiningError<true>(
        destination_, phase_, right.destination_, right.phase_, matrix);
  }
  template <class Group>
  double CommutationError(const MonomialGroupAction<Group>& action) const {
    ArrayRequire(Dimension() == action.Dimension(), ArrayErrorCode::kShape);
    double error = 0;
    for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
      const auto d = action.Destinations(g);
      const auto p = action.Phases(g);
      for (std::size_t i = 0; i < Dimension(); ++i) {
        if (destination_[d[i]] != d[destination_[i]]) {
          error = std::max(error, 1.);
        } else {
          const auto left = (phase_[d[i]] + 4 - p[i]) & 3;
          const auto right = (phase_[i] + p[destination_[i]]) & 3;
          error = std::max(error, std::abs(MonomialQuarterTurn(left, 1.) -
                                           MonomialQuarterTurn(right, 1.)));
        }
      }
    }
    return error;
  }

 private:
  std::span<const std::size_t> destination_;
  std::span<const std::uint8_t> phase_;
  int eta_;
};

}  // namespace autoqc
#endif  // AUTOQC_UTILS_GROUP_ACTION_HPP
