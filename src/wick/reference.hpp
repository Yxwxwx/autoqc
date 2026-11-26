#ifndef AUTOQC_WICK_REFERENCE_HPP
#define AUTOQC_WICK_REFERENCE_HPP

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

#include "mol/basis.hpp"
#include "scf/iteration.hpp"
#include "scf/mean_field.hpp"
#include "utils/allocator.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "wavefunction.hpp"

namespace autoqc {

template <LapackScalar T>
void ValidateCanonicalCorrelatedOrbitals(const SCFResult<T>& reference,
                                         Allocator allocator,
                                         std::size_t byte_limit,
                                         const EinsumExecutionPolicy& execution,
                                         std::size_t channel = 0) {
  const auto n = reference.Frame().dimension, rank = reference.Report().rank;
  const auto original = reference.Coefficients(channel);
  const NDArray<const T, 2> c(original.Storage(), {n, rank},
                              {original.strides()[0], original.strides()[1]},
                              original.Origin(), original.IsConjugated());
  TensorMemoryPlan<T, 2> memory;
  memory.Add(std::array{n, rank});
  memory.Add(std::array{rank, rank});
  ArrayRequire(memory.Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
  auto backing = memory.Allocate(allocator);
  if (!backing) {
    throw std::bad_alloc();
  }
  auto& values = backing.Value();
  NDArray<T, 2> product(memory.Bind(values.Span(), 0), {n, rank});
  NDArray<T, 2> gram(memory.Bind(values.Span(), 1), {rank, rank});
  const auto adjoint = c.Adjoint();
  // Retained SCF columns have affine BLAS layouts; reject any unexpected pack
  // before writing scratch rather than allocate an unplanned temporary.
  ArrayRequire(MatmulWorkspace(reference.Overlap(), c, product) == 0 &&
                   MatmulWorkspace(adjoint, product.AsConst(), gram) == 0 &&
                   MatmulWorkspace(reference.Fock(channel), c, product) == 0,
               ArrayErrorCode::kWorkspace);
  MatmulInto(execution, reference.Overlap(), c, product);
  MatmulInto(execution, adjoint, product.AsConst(), gram);
  for (std::size_t i = 0; i < rank; ++i) {
    for (std::size_t j = 0; j < rank; ++j) {
      ArrayRequire(std::abs(gram.At({i, j}) - T(i == j ? 1 : 0)) <= 1e-8,
                   ArrayErrorCode::kNumeric);
    }
  }
  MatmulInto(execution, reference.Fock(channel), c, product);
  MatmulInto(execution, adjoint, product.AsConst(), gram);
  const auto energies = reference.Energies(channel);
  for (std::size_t i = 0; i < rank; ++i) {
    ArrayRequire(std::isfinite(energies[i]), ArrayErrorCode::kNumeric);
    for (std::size_t j = 0; j < rank; ++j) {
      const T expected = i == j ? T(energies[i]) : T{};
      ArrayRequire(std::abs(gram.At({i, j}) - expected) <=
                       1e-6 * (1 + std::abs(expected)),
                   ArrayErrorCode::kNumeric);
    }
  }
}

// Fill active occupied followed by virtual columns without assuming an
// occupation prefix. Frozen core follows the original occupied-column order.
inline std::pair<std::size_t, std::size_t> SelectCorrelatedColumns(
    std::span<const double> occupations, std::size_t frozen_core,
    std::span<std::size_t> columns, double filled = 1) {
  ArrayRequire(filled == 1 || filled == 2, ArrayErrorCode::kLayout);
  ArrayRequire(columns.size() >= occupations.size(),
               ArrayErrorCode::kWorkspace);
  ArrayRequire(
      !ArrayRangesOverlap(columns.data(),
                          ArrayMultiply(columns.size(), sizeof(std::size_t)),
                          occupations.data(),
                          ArrayMultiply(occupations.size(), sizeof(double))),
      ArrayErrorCode::kAliasing);
  std::size_t occupied = 0;
  for (const auto occupation : occupations) {
    ArrayRequire(occupation == 0 || occupation == filled,
                 ArrayErrorCode::kLayout);
    occupied += occupation == filled;
  }
  ArrayRequire(frozen_core <= occupied, ArrayErrorCode::kBounds);
  const auto active = occupied - frozen_core;
  std::size_t seen = 0, cursor = 0;
  for (std::size_t p = 0; p < occupations.size(); ++p) {
    if (occupations[p] == filled && seen++ >= frozen_core) {
      columns[cursor++] = p;
    }
  }
  ArrayRequire(cursor == active, ArrayErrorCode::kShape);
  for (std::size_t p = 0; p < occupations.size(); ++p) {
    if (occupations[p] == 0) {
      columns[cursor++] = p;
    }
  }
  return {active, cursor - active};
}

inline std::pair<std::size_t, std::size_t> SelectRestrictedCorrelatedColumns(
    std::span<const double> occupations, std::size_t frozen_core,
    std::span<std::size_t> columns) {
  return SelectCorrelatedColumns(occupations, frozen_core, columns, 2);
}

template <class Driver>
  requires(
      requires(const Driver& driver) { driver.HamiltonianModel(); } ||
      requires {
        typename Driver::CoulombRepresentation;
        requires std::same_as<typename Driver::CoulombRepresentation,
                              SpatialAo>;
      })
auto CorrelatedModelFor(const Driver& driver) {
  if constexpr (requires { driver.HamiltonianModel(); }) {
    return driver.HamiltonianModel();
  } else {
    return DefaultElectronicModel<typename Driver::WaveFunctionType>{};
  }
}

// Owns the shared immutable SCF result; the model retains its established
// borrowing contract. A composed Hamiltonian and its external providers must
// outlive this handle/method. Bare drivers are accepted only for their verified
// default model, never to recover a custom model from an identity hash.
template <class W, class Model, LapackScalar T>
  requires std::same_as<typename Model::Representation, SpatialAo>
class CorrelatedReference {
 public:
  using WaveFunctionType = W;
  using HamiltonianType = Model::HamiltonianType;
  using Scalar = T;
  template <class Driver>
    requires std::same_as<typename Driver::WaveFunctionType, W> &&
                 std::same_as<typename Driver::Scalar, T> &&
                 std::same_as<decltype(CorrelatedModelFor(
                                  std::declval<const Driver&>())),
                              Model>
  CorrelatedReference(const Driver& driver, SCFResult<T> result)
      : model_(CorrelatedModelFor(driver)),
        result_(std::move(result)),
        model_identity_(model_.Identity(BasisDigest{})) {
    const auto frame = [&] {
      if constexpr (requires { driver.HamiltonianModel(); }) {
        return driver.Frame();
      } else {
        return driver.FrameFor(model_);
      }
    }();
    ArrayRequire(result_.Frame() == frame &&
                     result_.Identity() == ([&] {
                       if constexpr (requires { driver.HamiltonianModel(); }) {
                         return driver.Identity();
                       } else {
                         return model_.Identity(driver.Identity());
                       }
                     }()) &&
                     result_.Channels() == driver.Channels(),
                 ArrayErrorCode::kLayout);
    Validate();
  }
  void Validate() const {
    ArrayRequire(model_.Identity(BasisDigest{}) == model_identity_,
                 ArrayErrorCode::kLayout);
    ArrayRequire(!result_.Report().point_group.active, ArrayErrorCode::kLayout);
    ArrayRequire(
        result_.Report().converged && !result_.Report().energy_corrected &&
            result_.Report().rank > 0 && std::isfinite(result_.Report().energy),
        ArrayErrorCode::kNumeric);
    for (std::size_t channel = 0; channel < result_.Channels(); ++channel) {
      const auto c = result_.Coefficients(channel);
      ArrayRequire(
          result_.Report().rank <= c.shape()[1] &&
              result_.Energies(channel).size() == result_.Report().rank &&
              result_.Occupations(channel).size() == result_.Report().rank,
          ArrayErrorCode::kShape);
    }
  }
  const SCFResult<T>& SCF() const& {
    return result_;
  }
  const SCFResult<T>& SCF() const&& = delete;
  Model HamiltonianModel() const {
    return model_;
  }

 private:
  Model model_;
  SCFResult<T> result_;
  BasisDigest model_identity_;
};

template <class Driver>
CorrelatedReference(const Driver&, SCFResult<typename Driver::Scalar>)
    -> CorrelatedReference<
        typename Driver::WaveFunctionType,
        decltype(CorrelatedModelFor(std::declval<const Driver&>())),
        typename Driver::Scalar>;

}  // namespace autoqc
#endif  // AUTOQC_WICK_REFERENCE_HPP
