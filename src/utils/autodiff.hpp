#ifndef AUTOQC_UTILS_AUTODIFF_HPP
#define AUTOQC_UTILS_AUTODIFF_HPP

#include <array>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "utils/allocator.hpp"

namespace autoqc {

template <class T>
concept DerivativeScalar =
    std::is_same_v<T, float> || std::is_same_v<T, double> ||
    std::is_same_v<T, std::complex<float>> ||
    std::is_same_v<T, std::complex<double>>;

template <DerivativeScalar T>
constexpr std::size_t AffineJvpWorkspaceElements(std::size_t count) {
  (void)ArrayMultiply(count, sizeof(T));
  return count;
}
template <DerivativeScalar T>
constexpr std::size_t AffineVjpWorkspaceElements(std::size_t count) {
  const auto elements = ArrayMultiply(count, 2);
  (void)ArrayMultiply(elements, sizeof(T));
  return elements;
}

// Derivatives of alpha * (conjugate_x ? conj(x) : x) + beta * y.
// x, y, alpha and beta are active; the size and conjugation flag are constant.
// The differentiation domain is finite inputs with finite intermediates.
// All spans have the same element count except workspace and scale_adjoint.
// Writable spans must be mutually disjoint and disjoint from all inputs.
// JVP overwrites tangent; VJP adds to x/y/scale adjoints and preserves seed.
// Complex VJP uses Re(sum(conj(adjoint) * tangent)), not a holomorphic
// derivative. Workspace is caller-owned, overwritten, and reusable after the
// call returns. No tape survives the call; VJP recomputes the primal.
// Valid calls do not allocate upstream; failures follow the ArrayError
// contract. Link autoqc::autodiff; ordinary callers do not load the Enzyme
// compiler plugin.
template <DerivativeScalar T>
void AffineJvpInto(std::span<const T> x, std::span<const T> dx,
                   std::span<const T> y, std::span<const T> dy,
                   std::array<T, 2> scale, std::array<T, 2> dscale,
                   std::span<T> tangent, std::span<T> workspace,
                   bool conjugate_x = false);

template <DerivativeScalar T>
void AffineVjpInto(std::span<const T> x, std::span<const T> y,
                   std::array<T, 2> scale, std::span<const T> seed,
                   std::span<T> x_adjoint, std::span<T> y_adjoint,
                   std::span<T, 2> scale_adjoint, std::span<T> workspace,
                   bool conjugate_x = false);

}  // namespace autoqc

#endif  // AUTOQC_UTILS_AUTODIFF_HPP
