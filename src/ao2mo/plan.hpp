#ifndef AUTOQC_AO2MO_PLAN_HPP
#define AUTOQC_AO2MO_PLAN_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "mol/mole.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

template <class T>
concept AO2MOScalar =
    std::same_as<T, double> || std::same_as<T, std::complex<double>>;

// Identity denotes a coefficient family or source, not a storage address.
// The caller increments revision after changing any borrowed numerical data.
struct AO2MODataVersion {
  BasisDigest identity{};
  std::uint64_t revision = 0;
  bool operator==(const AO2MODataVersion&) const = default;
};

// Both the matrix and the ordered column list are borrowed. Empty columns mean
// an empty MO space, never "all columns". Repetition is a valid linear map.
template <AO2MOScalar T>
struct AO2MOSelection {
  AOFrame frame;
  AO2MODataVersion version;
  NDArray<const T, 2> coefficients;
  std::span<const std::size_t> columns;
  std::size_t channel = 0;

  void Validate(const AOFrame& expected) const {
    ArrayRequire(frame == expected &&
                     coefficients.shape()[0] == frame.dimension &&
                     version.revision != 0 &&
                     frame.representation <= AoRepresentation::kSpinor &&
                     frame.layout <= AOFrameLayout::kRkb &&
                     std::isfinite(frame.small_component_scale) &&
                     frame.small_component_scale > 0,
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        (frame.layout == AOFrameLayout::kNative &&
         frame.small_component_scale == 1) ||
            (frame.layout == AOFrameLayout::kSpinStacked &&
             frame.representation == AoRepresentation::kSpherical &&
             frame.dimension % 2 == 0 && frame.small_component_scale == 1) ||
            (frame.layout == AOFrameLayout::kRkb &&
             frame.representation == AoRepresentation::kSpinor &&
             frame.dimension % 4 == 0),
        ArrayErrorCode::kLayout);
    (void)ArrayMultiply(ArrayMultiply(frame.dimension, columns.size()),
                        sizeof(T));
    for (const auto column : columns) {
      ArrayRequire(column < coefficients.shape()[1], ArrayErrorCode::kBounds);
    }
  }
  std::size_t PackingBytes() const {
    Validate(frame);
    return ArrayMultiply(ArrayMultiply(frame.dimension, columns.size()),
                         sizeof(T));
  }
  void ValidateValues() const {
    Validate(frame);
    for (std::size_t i = 0; i < frame.dimension; ++i) {
      for (const auto column : columns) {
        const auto value = coefficients.At({i, column});
        ArrayRequire(
            std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
            ArrayErrorCode::kNumeric);
      }
    }
  }
  void PackInto(NDArray<T, 2> output) const {
    Validate(frame);
    ArrayRequire(output.shape()[0] == frame.dimension &&
                     output.shape()[1] == columns.size(),
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output, coefficients);
    ArrayCheckScratch(columns, output);
    // Reject non-finite selected values before touching the caller's output.
    ValidateValues();
    for (std::size_t i = 0; i < frame.dimension; ++i) {
      for (std::size_t j = 0; j < columns.size(); ++j) {
        output.At({i, j}) =
            coefficients.Read(coefficients.Offset(std::array{i, columns[j]}));
      }
    }
  }
};

// No scalar conversion or inferred spin representation. Coefficient slots 0
// and 2 are conjugated by the transform, not by this preparation descriptor.
template <AO2MOScalar C1, AO2MOScalar C2, AO2MOScalar C3, AO2MOScalar C4>
struct AO2MORequest {
  std::tuple<AO2MOSelection<C1>, AO2MOSelection<C2>, AO2MOSelection<C3>,
             AO2MOSelection<C4>>
      coefficients;

  using CoefficientScalar = std::common_type_t<C1, C2, C3, C4>;
  template <AO2MOScalar Source>
  using Scalar = std::common_type_t<Source, CoefficientScalar>;

  std::array<std::size_t, 4> Shape() const {
    return std::apply(
        [](const auto&... slot) {
          return std::array<std::size_t, 4>{slot.columns.size()...};
        },
        coefficients);
  }
  void Validate(const std::array<AOFrame, 4>& source_frames) const {
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (std::get<i>(coefficients).Validate(source_frames[i]), ...);
    }(std::make_index_sequence<4>{});
    (void)ArrayProduct(Shape());
  }
  std::size_t PackingBytes() const {
    return std::apply(
        [](const auto&... slot) {
          std::size_t bytes = 0;
          ((bytes = ArraySizeAdd(bytes, slot.PackingBytes())), ...);
          return bytes;
        },
        coefficients);
  }
};

template <AO2MOScalar C1, AO2MOScalar C2, AO2MOScalar C3, AO2MOScalar C4>
auto GeneralAO2MO(AO2MOSelection<C1> c1, AO2MOSelection<C2> c2,
                  AO2MOSelection<C3> c3, AO2MOSelection<C4> c4) {
  return AO2MORequest<C1, C2, C3, C4>{{c1, c2, c3, c4}};
}

// Components of each MO family in a common scalar AO frame. They are not
// independent alpha/beta orbital families as in UHF. Identity, revision and
// ordered selections must agree slot by slot; numerical values may differ.
template <AO2MOScalar T>
auto ScalarSpinAO2MOChannels(
    const AOFrame& frame,
    const std::array<AO2MORequest<T, T, T, T>, 2>& components) {
  ArrayRequire(frame.layout == AOFrameLayout::kNative &&
                   frame.representation == AoRepresentation::kSpherical &&
                   frame.small_component_scale == 1,
               ArrayErrorCode::kLayout);
  const std::array frames{frame, frame, frame, frame};
  for (const auto& request : components) {
    request.Validate(frames);
  }
  [&]<std::size_t... i>(std::index_sequence<i...>) {
    const auto check = [](const auto& alpha, const auto& beta) {
      ArrayRequire(alpha.channel == 0 && beta.channel == 1 &&
                       alpha.version == beta.version &&
                       std::ranges::equal(alpha.columns, beta.columns),
                   ArrayErrorCode::kLayout);
    };
    (check(std::get<i>(components[0].coefficients),
           std::get<i>(components[1].coefficients)),
     ...);
  }(std::make_index_sequence<4>{});
  const auto channel = [&](std::size_t sigma, std::size_t tau) {
    return GeneralAO2MO(std::get<0>(components[sigma].coefficients),
                        std::get<1>(components[sigma].coefficients),
                        std::get<2>(components[tau].coefficients),
                        std::get<3>(components[tau].coefficients));
  };
  return std::array{channel(0, 0), channel(0, 1), channel(1, 0), channel(1, 1)};
}

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_PLAN_HPP
