#ifndef AUTOQC_SCF_SOSCF_HPP
#define AUTOQC_SCF_SOSCF_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/newton.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// Use one matrix scale: C^dagger F C has absolute roundoff even at tiny
// entries.
template <class T>
void SCFCheckHermitian(NDArray<const T, 2> matrix,
                       [[maybe_unused]] int threads) {
  const auto n = matrix.shape()[0];
  ArrayRequire(n == matrix.shape()[1], ArrayErrorCode::kLayout);
  // Component infinity norms bound the complex magnitudes from below and
  // by twice that value from above. Certify only unambiguous inputs.
  if constexpr (std::same_as<T, std::complex<double>>) {
    if (n >= 192 && matrix.IsContiguous()) {
      const auto* src = matrix.data();
      double scale = 1, defect = 0;
      bool safe = true;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static, 8) \
    reduction(max : scale, defect)                                \
    reduction(&& : safe) if (threads > 1 && !omp_get_level())
#endif
      for (auto i = 0UZ; i < n; ++i) {
        for (auto j = 0UZ; j <= i; ++j) {
          const auto x = src[i * n + j], y = src[j * n + i];
          constexpr double limit = std::numeric_limits<double>::max() / 4;
          const auto dx = std::abs(x.real() - y.real()),
                     dy = std::abs(x.imag() + y.imag());
          safe &= dx <= limit && dy <= limit && std::abs(x.real()) <= limit &&
                  std::abs(x.imag()) <= limit && std::abs(y.real()) <= limit &&
                  std::abs(y.imag()) <= limit;
          scale = std::max({scale, std::abs(x.real()), std::abs(x.imag())});
          defect = std::max({defect, dx, dy});
        }
      }
      if (safe && defect <= 5e-12 * scale) {
        return;
      }
    }
  }
  const auto check = [&] {
#ifdef _OPENMP
    if (threads > 1 && n >= 256 && !omp_get_level()) {
      double scale = 0, defect = 0;
      bool finite = true;
#pragma omp parallel for num_threads(threads) schedule(static, 8) \
    reduction(max : scale, defect) reduction(&& : finite)
      for (auto i = 0UZ; i < n; ++i) {
        HermitianCheck row;
        for (auto j = 0UZ; j <= i; ++j)
          row.ObservePair(matrix.At({i, j}), matrix.At({j, i}));
        scale = std::max(scale, row.scale);
        defect = std::max(defect, row.defect);
        finite = finite && row.finite;
      }
      return HermitianCheck{scale, defect, finite};
    }
#endif
    return CheckSolverHermitian(matrix);
  }();
  ArrayRequire(
      check.finite && check.defect <= 1e-11 * std::max(1., check.scale),
      ArrayErrorCode::kNumeric);
}

template <class T>
void SCFCheckHermitian(NDArray<const T, 2> matrix) {
  SCFCheckHermitian(matrix, 1);
}

// Fixed-base product of pair rotations for one common orbital matrix. Multiple
// occupation rows share that matrix (ROHF); independent UHF matrices use
// separate charts but a single coupled real-coordinate optimizer.
class SCFOrbitalChart {
  friend class SCFKramersOrbitalChart;
  template <class Group, class Antiunitary>
  friend class SCFMultipletOrbitalChart;

 public:
  // Select must return the same decision in the count and fill passes.
  template <class Select = std::nullptr_t>
  SCFOrbitalChart(NDArray<const double, 2> occupations, Allocator allocator,
                  std::span<const std::uint8_t> active = {},
                  std::size_t limit = kMaxAllocation, Select select = nullptr)
      : orbitals_(occupations.shape()[1]), channels_(occupations.shape()[0]) {
    Initialize(occupations, active, &allocator, limit, select);
  }
  static SCFOrbitalChart Reserve(std::size_t orbitals, std::size_t channels,
                                 Allocator allocator,
                                 std::size_t limit = kMaxAllocation) {
    return SCFOrbitalChart(orbitals, channels, allocator, limit);
  }
  static std::size_t MaxCoordinates(std::size_t orbitals) {
    return PairCapacity(orbitals, 1);
  }
  // Rebinding changes the coordinate system: discard any previous BFGS history.
  template <class Select = std::nullptr_t>
  void Reset(NDArray<const double, 2> occupations,
             std::span<const std::uint8_t> active = {},
             Select select = nullptr) {
    Initialize(occupations, active, nullptr, kMaxAllocation, select);
  }
  using Pair = std::array<std::size_t, 2>;
  std::size_t Coordinates() const {
    return selected_;
  }
  std::size_t Orbitals() const {
    return orbitals_;
  }
  std::size_t Channels() const {
    return channels_;
  }
  std::span<const Pair> Pairs() const& {
    return pairs_.Span().first(selected_);
  }
  std::span<const Pair> Pairs() const&& = delete;
  double Occupation(std::size_t channel, std::size_t orbital) const {
    ArrayRequire(channel < channels_ && orbital < orbitals_,
                 ArrayErrorCode::kBounds);
    return occupations_.Span()[channel * orbitals_ + orbital];
  }
  std::size_t MetadataBytes() const {
    return occupations_.Span().size_bytes() + pairs_.Span().size_bytes();
  }
  auto Storage() const& {
    return std::array<std::span<const std::byte>, 3>{
        std::as_bytes(occupations_.Span()), std::as_bytes(pairs_.Span()),
        std::as_bytes(std::span(this, 1))};
  }
  auto Storage() const&& = delete;
  std::size_t GradientWorkspaceElements() const {
    return ArraySizeAdd(ArrayMultiply(2, ArrayMultiply(orbitals_, orbitals_)),
                        Coordinates());
  }

  // C(x)=Cbase*U0(x0)*...*Um(xm); input Cbase must already be S-orthonormal.
  template <LapackScalar T>
  void RotateInto(NDArray<const T, 2> base, NDArray<const T, 1> coordinates,
                  NDArray<T, 2> output) const {
    CheckCoordinates(coordinates);
    ArrayRequire(base.shape()[1] == orbitals_ &&
                     output.shape()[1] == orbitals_ &&
                     base.shape()[0] == output.shape()[0],
                 ArrayErrorCode::kShape);
    CheckWritable(output);
    ArrayCheckOutput(output, base, coordinates);
    for (std::size_t i = 0; i < base.Size(); ++i) {
      ArrayRequire(SolverFinite(base.Read(base.LinearOffset(i))),
                   ArrayErrorCode::kNumeric);
    }
    CopyInto(base, output);
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      RotatePair(output, pairs_.Span()[k], coordinates.At({k}));
    }
  }

  std::size_t RotateJvpWorkspaceElements(std::size_t rows) const {
    const auto matrix = ArrayMultiply(rows, orbitals_);
    return Coordinates() && rows ? matrix : 0;
  }
  std::size_t RotateVjpWorkspaceElements(std::size_t rows) const {
    const auto matrix = RotateJvpWorkspaceElements(rows);
    return matrix ? ArraySizeAdd(ArrayMultiply(2, matrix), Coordinates()) : 0;
  }
  std::size_t RotateVjpJvpWorkspaceElements(std::size_t rows) const {
    const auto matrix = RotateJvpWorkspaceElements(rows);
    return matrix ? ArraySizeAdd(ArrayMultiply(4, matrix), Coordinates()) : 0;
  }

  // Fixed Cbase; direction addresses the complete original coordinate Storage.
  // Only logical output entries are overwritten; output padding is preserved.
  template <LapackScalar T>
  void RotateJvpInto(NDArray<const T, 2> base, NDArray<const T, 1> coordinates,
                     std::span<const std::type_identity_t<T>> direction,
                     NDArray<T, 2> output,
                     std::span<std::type_identity_t<T>> scratch) const {
    CheckRotationBase(base, coordinates);
    ArrayRequire(direction.size() == coordinates.Storage().size() &&
                     std::ranges::equal(output.shape(), base.shape()),
                 ArrayErrorCode::kShape);
    const auto d = coordinates.Rebind(direction, coordinates.Origin());
    CheckCoordinates(d);
    const auto count = RotateJvpWorkspaceElements(base.shape()[0]);
    ArrayRequire(scratch.size() >= count, ArrayErrorCode::kWorkspace);
    CheckWritable(output);
    CheckRotationBuffers<T>(
        std::array{base.Storage(), coordinates.Storage(), direction},
        std::array{output.Storage(), scratch});
    FillInto(output, T{});
    if (!count) {
      return;
    }
    NDArray<T, 2> c(scratch.first(count), {base.shape()[0], base.shape()[1]});
    CopyInto(base, c);
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      const auto pair = pairs_.Span()[k];
      const auto z = coordinates.At({k});
      const auto dz = d.At({k});
      if (z == T{} && dz == T{}) {
        continue;
      }
      const auto [dc, off] = PairDifferential(z, dz);
      RotatePair(output, pair, z);
      for (std::size_t i = 0; i < base.shape()[0]; ++i) {
        const auto cp = c.At({i, pair[0]}), cq = c.At({i, pair[1]});
        output.At({i, pair[0]}) += dc * cp + off * cq;
        output.At({i, pair[1]}) += -ArrayConjugate(off) * cp + dc * cq;
      }
      RotatePair(c, pair, z);
    }
  }

  // Real-inner-product pullback to complete coordinate Storage, with add-to
  // semantics. Repeated/conjugated coordinate addresses scatter with their true
  // adjoint. Reverse rotations reconstruct prefixes instead of keeping a tape.
  template <LapackScalar T>
  void RotateVjpInto(NDArray<const T, 2> base, NDArray<const T, 1> coordinates,
                     NDArray<const T, 2> seed,
                     std::span<std::type_identity_t<T>> adjoint,
                     std::span<std::type_identity_t<T>> scratch) const {
    CheckRotationBase(base, coordinates);
    ArrayRequire(std::ranges::equal(seed.shape(), base.shape()) &&
                     adjoint.size() == coordinates.Storage().size(),
                 ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < seed.Size(); ++i) {
      ArrayRequire(SolverFinite(seed.Read(seed.LinearOffset(i))),
                   ArrayErrorCode::kNumeric);
    }
    const auto count = RotateVjpWorkspaceElements(base.shape()[0]);
    ArrayRequire(scratch.size() >= count, ArrayErrorCode::kWorkspace);
    CheckRotationBuffers<T>(
        std::array{base.Storage(), coordinates.Storage(), seed.Storage()},
        std::array{adjoint, scratch});
    if (!count) {
      return;
    }
    const auto matrix = ArrayMultiply(base.shape()[0], orbitals_);
    // The forward and reverse sweeps both traverse pairs of columns.
    const auto columns = [&](std::span<T> values) {
      return NDArray<T, 2>(values, {orbitals_, base.shape()[0]})
          .TransposeView({1, 0});
    };
    const auto c = columns(scratch.first(matrix));
    const auto a = columns(scratch.subspan(matrix, matrix));
    const auto gradient = scratch.subspan(2 * matrix, Coordinates());
    CopyInto(base, c);
    CopyInto(seed, a);
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      RotatePair(c, pairs_.Span()[k], coordinates.At({k}));
    }
    for (std::size_t k = Coordinates(); k-- > 0;) {
      const auto pair = pairs_.Span()[k];
      const auto z = coordinates.At({k});
      RotatePair(c, pair, -z);
      // The diagonal differential is real. Both coordinate directions
      // share its trace and the off-diagonal inner product.
      double trace = 0;
      T coupling{};
      for (auto i = 0UZ; i < base.shape()[0]; ++i) {
        const auto cp = c.At({i, pair[0]}), cq = c.At({i, pair[1]});
        const auto ap = a.At({i, pair[0]}), aq = a.At({i, pair[1]});
        trace += std::real(ArrayConjugate(ap) * cp + ArrayConjugate(aq) * cq);
        coupling += ArrayConjugate(ap) * cq - aq * ArrayConjugate(cp);
      }
      const auto component = [&](T unit) {
        const auto [dc, off] = PairDifferential(z, unit);
        return std::real(dc) * trace + std::real(off * coupling);
      };
      if constexpr (std::same_as<T, double>)
        gradient[k] = component(1.);
      else
        gradient[k] = T(component(T{1, 0}), component(T{0, 1}));
      ArrayRequire(SolverFinite(gradient[k]), ArrayErrorCode::kNumeric);
      RotatePair(a, pair, -z);
    }
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      const auto offset = ArrayAdd(as<std::ptrdiff_t>(coordinates.Origin()),
                                   coordinates.LinearOffset(k));
      adjoint[as<std::size_t>(offset)] += coordinates.IsConjugated()
                                              ? ArrayConjugate(gradient[k])
                                              : gradient[k];
    }
  }

  // D[J_chart(x)* seed][direction, seed_direction], with fixed Cbase.
  // Prefixes and their tangents are reconstructed by inverse pair rotations;
  // the real-coordinate result is scattered only after the complete sweep.
  template <LapackScalar T>
  void RotateVjpJvpInto(NDArray<const T, 2> base,
                        NDArray<const T, 1> coordinates,
                        std::span<const std::type_identity_t<T>> direction,
                        NDArray<const T, 2> seed,
                        NDArray<const T, 2> seed_direction,
                        std::span<std::type_identity_t<T>> adjoint,
                        std::span<std::type_identity_t<T>> scratch) const {
    CheckRotationBase(base, coordinates);
    ArrayRequire(direction.size() == coordinates.Storage().size() &&
                     adjoint.size() == coordinates.Storage().size() &&
                     std::ranges::equal(seed.shape(), base.shape()) &&
                     std::ranges::equal(seed_direction.shape(), base.shape()),
                 ArrayErrorCode::kShape);
    const auto d = coordinates.Rebind(direction, coordinates.Origin());
    CheckCoordinates(d);
    for (const auto input : {seed, seed_direction}) {
      for (std::size_t i = 0; i < input.Size(); ++i) {
        ArrayRequire(SolverFinite(input.Read(input.LinearOffset(i))),
                     ArrayErrorCode::kNumeric);
      }
    }
    const auto count = RotateVjpJvpWorkspaceElements(base.shape()[0]);
    ArrayRequire(scratch.size() >= count, ArrayErrorCode::kWorkspace);
    CheckRotationBuffers<T>(
        std::array{base.Storage(), coordinates.Storage(), direction,
                   seed.Storage(), seed_direction.Storage()},
        std::array{adjoint, scratch});
    if (!count) {
      return;
    }
    const auto matrix = ArrayMultiply(base.shape()[0], orbitals_);
    const std::array shape{base.shape()[0], base.shape()[1]};
    NDArray<T, 2> c(scratch.first(matrix), shape),
        dc(scratch.subspan(matrix, matrix), shape),
        a(scratch.subspan(2 * matrix, matrix), shape),
        da(scratch.subspan(3 * matrix, matrix), shape);
    auto gradient = scratch.subspan(4 * matrix, Coordinates());
    CopyInto(base, c);
    FillInto(dc, T{});
    CopyInto(seed, a);
    CopyInto(seed_direction, da);
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      RotatePairJvp(c, dc, pairs_.Span()[k], coordinates.At({k}), d.At({k}));
    }
    for (std::size_t k = Coordinates(); k-- > 0;) {
      const auto pair = pairs_.Span()[k];
      const auto z = coordinates.At({k}), dz = d.At({k});
      RotatePairJvp(c, dc, pair, -z, -dz);
      const auto component = [&](T unit) {
        const auto [cosine, off] = PairDifferential(z, unit);
        const auto [dcosine, doff] = PairSecondDifferential(z, unit, dz);
        double value = 0;
        for (std::size_t i = 0; i < base.shape()[0]; ++i) {
          const auto cp = c.At({i, pair[0]}), cq = c.At({i, pair[1]}),
                     dp = dc.At({i, pair[0]}), dq = dc.At({i, pair[1]});
          value += std::real(
              ArrayConjugate(da.At({i, pair[0]})) * (cosine * cp + off * cq) +
              ArrayConjugate(da.At({i, pair[1]})) *
                  (-ArrayConjugate(off) * cp + cosine * cq) +
              ArrayConjugate(a.At({i, pair[0]})) *
                  (cosine * dp + off * dq + dcosine * cp + doff * cq) +
              ArrayConjugate(a.At({i, pair[1]})) *
                  (-ArrayConjugate(off) * dp + cosine * dq -
                   ArrayConjugate(doff) * cp + dcosine * cq));
        }
        return value;
      };
      if constexpr (std::same_as<T, double>) {
        gradient[k] = component(T{1});
      } else {
        gradient[k] = T(component(T{1, 0}), component(T{0, 1}));
      }
      ArrayRequire(SolverFinite(gradient[k]), ArrayErrorCode::kNumeric);
      RotatePairJvp(a, da, pair, -z, -dz);
    }
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      const auto offset = ArrayAdd(as<std::ptrdiff_t>(coordinates.Origin()),
                                   coordinates.LinearOffset(k));
      adjoint[as<std::size_t>(offset)] += coordinates.IsConjugated()
                                              ? ArrayConjugate(gradient[k])
                                              : gradient[k];
    }
  }

  // physical_fock[h] is C(x)^dagger F_h C(x), never a damped/effective Fock.
  // The output is the exact derivative in this fixed chart, including at x!=0.
  template <LapackScalar T>
  void GradientInto(NDArray<const T, 3> physical_fock,
                    NDArray<const T, 1> coordinates, NDArray<T, 1> output,
                    std::span<std::type_identity_t<T>> scratch) const {
    CheckCoordinates(coordinates);
    ArrayRequire(physical_fock.shape()[0] == channels_ &&
                     physical_fock.shape()[1] == orbitals_ &&
                     physical_fock.shape()[2] == orbitals_ &&
                     output.Size() == Coordinates(),
                 ArrayErrorCode::kShape);
    ArrayRequire(scratch.size() >= GradientWorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    CheckWritable(output);
    CheckWritable(NDArray<T, 1>(scratch, {scratch.size()}));
    ArrayCheckOutput(output, physical_fock, coordinates);
    ArrayCheckScratch(scratch, physical_fock, coordinates, output);
    CheckPhysicalMatrix(physical_fock);
    const auto square = ArrayMultiply(orbitals_, orbitals_);
    NDArray<T, 2> c(scratch.first(square), {orbitals_, orbitals_});
    NDArray<T, 2> a(scratch.subspan(square, square), {orbitals_, orbitals_});
    auto gradient = scratch.subspan(2 * square, Coordinates());
    FillInto(c, T{});
    FillInto(a, T{});
    for (std::size_t i = 0; i < orbitals_; ++i) {
      c.At({i, i}) = 1;
      for (std::size_t j = 0; j < orbitals_; ++j) {
        for (std::size_t h = 0; h < channels_; ++h) {
          a.At({i, j}) += physical_fock.At({h, i, j}) *
                          occupations_.Span()[h * orbitals_ + j];
        }
      }
    }
    for (std::size_t k = Coordinates(); k-- > 0;) {
      const auto pair = pairs_.Span()[k];
      const auto z = coordinates.At({k});
      RotatePair(c, pair, -z);
      const auto derivative = [&](T unit) {
        const auto radius = std::abs(z);
        const auto sinc = Sinc(radius);
        const auto component = std::real(ArrayConjugate(unit) * z);
        const auto dc = -sinc * component;
        // Series near zero; normalized factors avoid r^3 overflow at large r.
        const T off =
            sinc * unit +
            (radius < 1e-4
                 ? (-1. / 3 + radius * radius / 30) * component * z
                 : ((std::cos(radius) - sinc) * (component / radius)) *
                       (z / radius));
        double result = 0;
        for (std::size_t i = 0; i < orbitals_; ++i) {
          const auto cp = c.At({i, pair[0]}), cq = c.At({i, pair[1]});
          result += 2 * std::real(ArrayConjugate(a.At({i, pair[0]})) *
                                      (dc * cp + off * cq) +
                                  ArrayConjugate(a.At({i, pair[1]})) *
                                      (-ArrayConjugate(off) * cp + dc * cq));
        }
        return result;
      };
      if constexpr (std::is_same_v<T, double>) {
        gradient[k] = derivative(1.);
      } else {
        gradient[k] = T(derivative(T{1, 0}), derivative(T{0, 1}));
      }
      ArrayRequire(SolverFinite(gradient[k]), ArrayErrorCode::kNumeric);
      RotatePair(a, pair, -z);
    }
    CopyInto(NDArray<const T, 1>(gradient, {Coordinates()}), output);
  }

  std::size_t HessianWorkspaceElements() const {
    return ArraySizeAdd(ArrayMultiply(3, ArrayMultiply(orbitals_, orbitals_)),
                        Coordinates());
  }

  // MO density derivative at x=0; transform Cbase*dD*Cbase^dagger for AO JK.
  template <LapackScalar T>
  void DensityResponseAtOriginInto(NDArray<const T, 1> direction,
                                   NDArray<T, 3> output) const {
    CheckCoordinates(direction);
    ArrayRequire(output.shape()[0] == channels_ &&
                     output.shape()[1] == orbitals_ &&
                     output.shape()[2] == orbitals_,
                 ArrayErrorCode::kShape);
    CheckWritable(output);
    ArrayCheckOutput(output, direction);
    for (std::size_t h = 0; h < channels_; ++h) {
      for (std::size_t k = 0; k < Coordinates(); ++k) {
        const auto [p, q] = pairs_.Span()[k];
        ArrayRequire(SolverFinite(direction.At({k}) *
                                  (occupations_.Span()[h * orbitals_ + p] -
                                   occupations_.Span()[h * orbitals_ + q])),
                     ArrayErrorCode::kNumeric);
      }
    }
    FillInto(output, T{});
    for (std::size_t h = 0; h < channels_; ++h) {
      for (std::size_t k = 0; k < Coordinates(); ++k) {
        const auto [p, q] = pairs_.Span()[k];
        const auto value =
            direction.At({k}) * (occupations_.Span()[h * orbitals_ + p] -
                                 occupations_.Span()[h * orbitals_ + q]);
        output.At({h, q, p}) = value;
        output.At({h, p, q}) = ArrayConjugate(value);
      }
    }
  }

  // Exact real-coordinate Hessian at x=0 in this ordered product chart.
  // response[h]=Cbase^dagger*dF_h[dD_AO]*Cbase includes all coupled densities;
  // it excludes the moving-MO-frame commutator, added here without gap floors.
  template <LapackScalar T>
  void HessianAtOriginInto(NDArray<const T, 3> physical_fock,
                           NDArray<const T, 3> response,
                           NDArray<const T, 1> direction, NDArray<T, 1> output,
                           std::span<std::type_identity_t<T>> scratch) const {
    CheckCoordinates(direction);
    CheckPhysicalMatrix(physical_fock);
    CheckPhysicalMatrix(response);
    ArrayRequire(output.Size() == Coordinates(), ArrayErrorCode::kShape);
    ArrayRequire(scratch.size() >= HessianWorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    CheckWritable(output);
    CheckWritable(NDArray<T, 1>(scratch, {scratch.size()}));
    ArrayCheckOutput(output, physical_fock, response, direction);
    ArrayCheckScratch(scratch, physical_fock, response, direction, output);
    const auto square = ArrayMultiply(orbitals_, orbitals_);
    NDArray<T, 2> a(scratch.first(square), {orbitals_, orbitals_});
    NDArray<T, 2> da(scratch.subspan(square, square), {orbitals_, orbitals_});
    NDArray<T, 2> dc(scratch.subspan(2 * square, square),
                     {orbitals_, orbitals_});
    auto result = scratch.subspan(3 * square, Coordinates());
    FillInto(a, T{});
    FillInto(da, T{});
    FillInto(dc, T{});
    for (std::size_t h = 0; h < channels_; ++h) {
      const auto n = occupations_.Span().subspan(h * orbitals_, orbitals_);
      for (std::size_t i = 0; i < orbitals_; ++i) {
        for (std::size_t j = 0; j < orbitals_; ++j) {
          a.At({i, j}) += physical_fock.At({h, i, j}) * n[j];
          da.At({i, j}) += response.At({h, i, j}) * n[j];
        }
      }
      // dA = sum_h (response_h + [F_h,K])*n_h.
      for (std::size_t k = 0; k < Coordinates(); ++k) {
        const auto [p, q] = pairs_.Span()[k];
        const auto z = direction.At({k});
        for (std::size_t i = 0; i < orbitals_; ++i) {
          da.At({i, p}) += physical_fock.At({h, i, q}) * z * n[p];
          da.At({i, q}) -=
              physical_fock.At({h, i, p}) * ArrayConjugate(z) * n[q];
          da.At({p, i}) +=
              ArrayConjugate(z) * physical_fock.At({h, q, i}) * n[i];
          da.At({q, i}) -= z * physical_fock.At({h, p, i}) * n[i];
        }
      }
    }
    // Differentiate GradientInto's reverse sweep; the connection terms matter
    // away from a stationary point and restore the fixed-chart Hessian
    // symmetry.
    for (std::size_t k = Coordinates(); k-- > 0;) {
      const auto [p, q] = pairs_.Span()[k];
      const auto z = direction.At({k});
      dc.At({q, p}) -= z;
      dc.At({p, q}) += ArrayConjugate(z);
      const auto derivative = [&](T unit) {
        const double component = std::real(ArrayConjugate(unit) * z);
        T value = ArrayConjugate(da.At({q, p})) * unit -
                  ArrayConjugate(da.At({p, q})) * ArrayConjugate(unit) -
                  component * (ArrayConjugate(a.At({p, p})) +
                               ArrayConjugate(a.At({q, q})));
        for (std::size_t i = 0; i < orbitals_; ++i) {
          value += ArrayConjugate(a.At({i, p})) * dc.At({i, q}) * unit -
                   ArrayConjugate(a.At({i, q})) * dc.At({i, p}) *
                       ArrayConjugate(unit);
        }
        return 2 * std::real(value);
      };
      if constexpr (std::is_same_v<T, double>) {
        result[k] = derivative(1.);
      } else {
        result[k] = T(derivative(T{1, 0}), derivative(T{0, 1}));
      }
      ArrayRequire(SolverFinite(result[k]), ArrayErrorCode::kNumeric);
      for (std::size_t i = 0; i < orbitals_; ++i) {
        da.At({i, p}) -= a.At({i, q}) * z;
        da.At({i, q}) += a.At({i, p}) * ArrayConjugate(z);
      }
    }
    CopyInto(NDArray<const T, 1>(result, {Coordinates()}), output);
  }

 private:
  template <LapackScalar T>
  void CheckRotationBase(NDArray<const T, 2> base,
                         NDArray<const T, 1> coordinates) const {
    CheckCoordinates(coordinates);
    ArrayRequire(base.shape()[1] == orbitals_, ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < base.Size(); ++i) {
      ArrayRequire(SolverFinite(base.Read(base.LinearOffset(i))),
                   ArrayErrorCode::kNumeric);
    }
  }
  template <LapackScalar T, std::size_t reads, std::size_t writes>
  void CheckRotationBuffers(
      const std::array<std::span<const T>, reads>& inputs,
      const std::array<std::span<T>, writes>& outputs) const {
    for (std::size_t i = 0; i < writes; ++i) {
      const auto out = outputs[i];
      CheckWritable(NDArray<T, 1>(out, {out.size()}));
      const auto check = [&](auto in) {
        ArrayRequire(!ArrayRangesOverlap(
                         out.data(), ArrayMultiply(out.size(), sizeof(T)),
                         in.data(), ArrayMultiply(in.size(), sizeof(T))),
                     ArrayErrorCode::kAliasing);
      };
      for (auto in : inputs) {
        check(in);
      }
      for (std::size_t j = 0; j < i; ++j) {
        check(outputs[j]);
      }
    }
  }
  template <LapackScalar T>
  static std::array<T, 2> PairDifferential(T z, T direction) {
    const auto radius = std::abs(z), sinc = Sinc(radius);
    if (radius < 1e-4) {
      const auto component = std::real(ArrayConjugate(direction) * z);
      return {
          T(-sinc * component),
          sinc * direction + (-1. / 3 + radius * radius / 30) * component * z};
    }
    // Normalize before the dot product: large finite z need not form |z|^2.
    const auto radial = z / radius;
    const auto component = std::real(ArrayConjugate(direction) * radial);
    return {T(-std::sin(radius) * component),
            sinc * direction + (std::cos(radius) - sinc) * component * radial};
  }
  template <LapackScalar T>
  static std::array<T, 2> PairSecondDifferential(T z, T u, T v) {
    const auto r = std::abs(z), sinc = Sinc(r);
    const auto uv = std::real(ArrayConjugate(u) * v);
    if (r < .01) {
      const auto r2 = r * r;
      const auto f = -1. / 3 + r2 * (1. / 30 + r2 * (-1. / 840 + r2 / 45360));
      const auto h = 1. / 15 + r2 * (-1. / 210 + r2 / 7560);
      const auto a = std::real(ArrayConjugate(u) * z),
                 b = std::real(ArrayConjugate(v) * z);
      return {T(-sinc * uv - f * a * b),
              f * (b * u + uv * z + a * v) + h * a * b * z};
    }
    // Normalized radial components avoid forming |z|^2 or |z|^3.
    const auto radial = z / r;
    const auto a = std::real(ArrayConjugate(u) * radial),
               b = std::real(ArrayConjugate(v) * radial);
    const auto difference = std::cos(r) - sinc;
    return {T(-sinc * uv - difference * a * b),
            (difference / r) * (b * u + a * v + (uv - 3 * a * b) * radial) -
                std::sin(r) * a * b * radial};
  }
  template <LapackScalar T>
  static void RotatePairJvp(NDArray<T, 2> value, NDArray<T, 2> tangent,
                            Pair pair, T z, T dz) {
    if (z == T{} && dz == T{}) {
      return;
    }
    const auto radius = std::abs(z), cosine = std::cos(radius);
    const auto off = Sinc(radius) * z;
    const auto [dc, db] = PairDifferential(z, dz);
    for (std::size_t i = 0; i < value.shape()[0]; ++i) {
      const auto p = value.At({i, pair[0]}), q = value.At({i, pair[1]}),
                 dp = tangent.At({i, pair[0]}), dq = tangent.At({i, pair[1]});
      tangent.At({i, pair[0]}) = (cosine * dp + off * dq) + (dc * p + db * q);
      tangent.At({i, pair[1]}) = (-ArrayConjugate(off) * dp + cosine * dq) +
                                 (-ArrayConjugate(db) * p + dc * q);
      value.At({i, pair[0]}) = cosine * p + off * q;
      value.At({i, pair[1]}) = -ArrayConjugate(off) * p + cosine * q;
    }
  }
  static std::size_t PairCapacity(std::size_t orbitals, std::size_t channels) {
    ArrayRequire(channels > 0 && channels <= BlasCapabilities::kIntegerLimit &&
                     orbitals <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kShape);
    return orbitals ? ArrayMultiply(orbitals, orbitals - 1) / 2 : 0;
  }
  SCFOrbitalChart(std::size_t orbitals, std::size_t channels,
                  Allocator allocator, std::size_t limit)
      : SCFOrbitalChart(orbitals, channels, PairCapacity(orbitals, channels),
                        allocator, limit) {}
  SCFOrbitalChart(std::size_t orbitals, std::size_t channels, std::size_t pairs,
                  Allocator allocator, std::size_t limit)
      : orbitals_(orbitals), channels_(channels) {
    ArrayRequire(pairs <= PairCapacity(orbitals, channels),
                 ArrayErrorCode::kShape);
    const auto elements = ArrayMultiply(orbitals, channels);
    ArrayRequire(ArraySizeAdd(ArrayMultiply(pairs, sizeof(Pair)),
                              ArrayMultiply(elements, sizeof(double))) <= limit,
                 ArrayErrorCode::kWorkspace);
    occupations_ = AllocateSolverBuffer<double>(allocator, elements);
    pairs_ = AllocateSolverBuffer<Pair>(allocator, pairs);
  }
  template <class Select = std::nullptr_t>
  void Initialize(NDArray<const double, 2> occupations,
                  std::span<const std::uint8_t> active, Allocator* allocator,
                  std::size_t limit, Select select = nullptr) {
    ArrayRequire(occupations.shape()[0] == channels_ &&
                     occupations.shape()[1] == orbitals_ && channels_ > 0 &&
                     channels_ <= BlasCapabilities::kIntegerLimit &&
                     orbitals_ <= BlasCapabilities::kIntegerLimit &&
                     (active.empty() || active.size() == orbitals_),
                 ArrayErrorCode::kShape);
    (void)ArrayMultiply(orbitals_, orbitals_);
    for (auto flag : active) {
      ArrayRequire(flag <= 1, ArrayErrorCode::kNumeric);
    }
    for (std::size_t h = 0; h < channels_; ++h) {
      for (std::size_t i = 0; i < orbitals_; ++i) {
        const auto value = occupations.At({h, i});
        ArrayRequire(value == 0 || value == 1 || value == 2,
                     ArrayErrorCode::kNumeric);
      }
    }
    const auto selected = [&](std::size_t p, std::size_t q) {
      if constexpr (!std::same_as<Select, std::nullptr_t>) {
        if (!select(p, q)) {
          return false;
        }
      }
      if (!active.empty() && (!active[p] || !active[q])) {
        return false;
      }
      for (std::size_t h = 0; h < channels_; ++h) {
        if (occupations.At({h, p}) != occupations.At({h, q})) {
          return true;
        }
      }
      return false;
    };
    std::size_t count = 0;
    for (std::size_t p = 0; p < orbitals_; ++p) {
      for (std::size_t q = p + 1; q < orbitals_; ++q) {
        count = ArraySizeAdd(count, selected(p, q) ? 1 : 0);
      }
    }
    const auto elements = ArrayMultiply(channels_, orbitals_);
    const auto bytes = ArraySizeAdd(ArrayMultiply(elements, sizeof(double)),
                                    ArrayMultiply(count, sizeof(Pair)));
    ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
    if (allocator) {
      occupations_ = AllocateSolverBuffer<double>(*allocator, elements);
      pairs_ = AllocateSolverBuffer<Pair>(*allocator, count);
    } else {
      ArrayRequire(count <= pairs_.Size(), ArrayErrorCode::kWorkspace);
    }
    CopyInto(occupations,
             NDArray<double, 2>(occupations_.Span(), {channels_, orbitals_}));
    std::size_t index = 0;
    for (std::size_t p = 0; p < orbitals_; ++p) {
      for (std::size_t q = p + 1; q < orbitals_; ++q) {
        if (selected(p, q)) {
          ArrayRequire(index < count, ArrayErrorCode::kShape);
          pairs_.Span()[index++] = {p, q};
        }
      }
    }
    ArrayRequire(index == count, ArrayErrorCode::kShape);
    selected_ = count;
  }
  static double Sinc(double x) {
    return x < 1e-4 ? 1 - x * x / 6 + x * x * x * x / 120 : std::sin(x) / x;
  }
  template <class T>
  static void RotatePair(NDArray<T, 2> matrix, Pair pair, T z) {
    if (z == T{}) {
      return;
    }
    const auto radius = std::abs(z);
    const auto c = std::cos(radius);
    const auto b = Sinc(radius) * z;
    for (std::size_t i = 0; i < matrix.shape()[0]; ++i) {
      const auto p = matrix.At({i, pair[0]}), q = matrix.At({i, pair[1]});
      matrix.At({i, pair[0]}) = c * p + b * q;
      matrix.At({i, pair[1]}) = -ArrayConjugate(b) * p + c * q;
    }
  }
  template <LapackScalar T>
  void CheckPhysicalMatrix(NDArray<const T, 3> physical_fock) const {
    ArrayRequire(physical_fock.shape()[0] == channels_ &&
                     physical_fock.shape()[1] == orbitals_ &&
                     physical_fock.shape()[2] == orbitals_,
                 ArrayErrorCode::kShape);
    for (std::size_t h = 0; h < channels_; ++h) {
      const auto slab =
          physical_fock.SliceAxis(0, NDArraySlice::Range(h, h + 1));
      SCFCheckHermitian(NDArray<const T, 2>(
          physical_fock.Storage(), {orbitals_, orbitals_},
          {physical_fock.strides()[1], physical_fock.strides()[2]},
          slab.Origin(), physical_fock.IsConjugated()));
    }
  }

  template <class T>
  void CheckCoordinates(NDArray<const T, 1> coordinates) const {
    ArrayRequire(coordinates.Size() == Coordinates(), ArrayErrorCode::kShape);
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      ArrayRequire(SolverFinite(coordinates.At({k})) &&
                       std::isfinite(std::abs(coordinates.At({k}))),
                   ArrayErrorCode::kNumeric);
    }
  }
  template <class View>
  void CheckWritable(View view) const {
    ArrayRequire(!view.IsConjugated() && view.IsNonOverlapping(),
                 ArrayErrorCode::kLayout);
    ArrayCheckScratch(occupations_.Span(), view);
    ArrayCheckScratch(pairs_.Span(), view);
    ArrayRequire(
        !ArrayRangesOverlap(this, sizeof(*this), view.StorageBegin(),
                            ArrayMultiply(view.MaxStorageSpan(),
                                          sizeof(typename View::ValueType))),
        ArrayErrorCode::kAliasing);
  }
  std::size_t orbitals_, channels_, selected_ = 0;
  Buffer<double> occupations_;
  Buffer<Pair> pairs_;
};

struct SOSCFOptions {
  std::size_t history = 8, max_steps = 32, line_search_steps = 12,
              max_fock_calls = 128;
  double start_gradient = .01, max_step = .2, minimum_gap = 1e-3;
  bool operator==(const SOSCFOptions&) const = default;
  void Validate() const {
    ArrayRequire(history > 0 && max_steps > 0 && line_search_steps > 0 &&
                     max_fock_calls > 0,
                 ArrayErrorCode::kShape);
    for (double value : {start_gradient, max_step, minimum_gap}) {
      ArrayRequire(std::isfinite(value) && value > 0, ArrayErrorCode::kNumeric);
    }
  }
};

// Quaternion-constrained product chart. MO columns are interleaved [u,Theta u].
// Each coordinate drives two adjacent, disjoint rotations in the ordinary
// chart; their product is Theta-even at finite displacement, not only at zero.
class SCFKramersOrbitalChart {
 public:
  using Scalar = std::complex<double>;
  using Pair = SCFOrbitalChart::Pair;
  template <class Select = std::nullptr_t>
  SCFKramersOrbitalChart(NDArray<const double, 2> occupations,
                         std::span<const std::size_t> ao_order,
                         Allocator allocator,
                         std::span<const std::uint8_t> active = {},
                         std::size_t limit = kMaxAllocation,
                         Select select = nullptr)
      : SCFKramersOrbitalChart(
            Prepare(occupations, ao_order.size(), active, limit, select),
            occupations, ao_order, allocator, active, select) {}
  static std::size_t MaxCoordinates(std::size_t orbitals) {
    ArrayRequire(
        orbitals % 2 == 0 && orbitals <= BlasCapabilities::kIntegerLimit,
        ArrayErrorCode::kShape);
    const auto pairs = orbitals / 2;
    return ArrayMultiply(2, ArrayMultiply(pairs / 2, pairs - pairs / 2));
  }
  static std::size_t ReservedMetadataBytes(std::size_t orbitals,
                                           std::size_t ao_rows) {
    ArrayRequire(ao_rows >= orbitals && ao_rows % 2 == 0,
                 ArrayErrorCode::kShape);
    return ArraySizeAdd(
        ArrayMultiply(orbitals, sizeof(double)),
        ArraySizeAdd(ArrayMultiply(ArrayMultiply(3, MaxCoordinates(orbitals)),
                                   sizeof(Pair)),
                     ArrayMultiply(ao_rows, sizeof(std::size_t))));
  }
  SCFKramersOrbitalChart(std::size_t orbitals,
                         std::span<const std::size_t> ao_order,
                         Allocator allocator,
                         std::size_t limit = kMaxAllocation)
      : SCFKramersOrbitalChart(orbitals,
                               PrepareReserve(orbitals, ao_order.size(), limit),
                               ao_order, allocator) {}
  static SCFKramersOrbitalChart Reserve(std::size_t orbitals,
                                        std::span<const std::size_t> ao_order,
                                        Allocator allocator,
                                        std::size_t limit = kMaxAllocation) {
    return SCFKramersOrbitalChart(orbitals, ao_order, allocator, limit);
  }
  // Rebinding invalidates any BFGS/KDIIS history in these coordinates.
  template <class Select = std::nullptr_t>
  void Reset(NDArray<const double, 2> occupations,
             std::span<const std::uint8_t> active = {},
             Select select = nullptr) {
    ArrayRequire(occupations.shape()[1] == Orbitals(), ArrayErrorCode::kShape);
    const auto count = ArrayMultiply(
        2, Blocks(occupations, active, select, [](auto, auto) {}));
    ArrayRequire(count <= pairs_.Size() &&
                     ArrayMultiply(2, count) <= full_.pairs_.Size(),
                 ArrayErrorCode::kWorkspace);
    full_.Reset(occupations, active, select);
    BindPairs(occupations, active, select, count);
  }
  static Scalar PartnerCoordinate(std::size_t coordinate, Scalar value) {
    return Sign(coordinate) * std::conj(value);
  }
  ~SCFKramersOrbitalChart() = default;
  SCFKramersOrbitalChart(const SCFKramersOrbitalChart&) = delete;
  SCFKramersOrbitalChart& operator=(const SCFKramersOrbitalChart&) = delete;
  std::size_t Orbitals() const {
    return full_.Orbitals();
  }
  std::size_t Channels() const {
    return 1;
  }
  std::size_t Coordinates() const {
    return full_.Coordinates() / 2;
  }
  std::span<const Pair> Pairs() const& {
    return pairs_.Span().first(Coordinates());
  }
  std::span<const Pair> Pairs() const&& = delete;
  double Occupation(std::size_t channel, std::size_t orbital) const {
    return full_.Occupation(channel, orbital);
  }
  std::size_t MetadataBytes() const {
    return ArraySizeAdd(
        full_.MetadataBytes(),
        ArraySizeAdd(pairs_.Span().size_bytes(), order_.Span().size_bytes()));
  }
  auto Storage() const& {
    const auto full = full_.Storage();
    return std::array<std::span<const std::byte>, 5>{
        full[0], full[1], std::as_bytes(pairs_.Span()),
        std::as_bytes(order_.Span()), std::as_bytes(std::span(this, 1))};
  }
  auto Storage() const&& = delete;
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), MetadataBytes());
  }
  std::size_t GradientWorkspaceElements() const {
    return ArraySizeAdd(full_.GradientWorkspaceElements(),
                        ArrayMultiply(4, Coordinates()));
  }
  std::size_t HessianWorkspaceElements() const {
    return ArraySizeAdd(full_.HessianWorkspaceElements(),
                        ArrayMultiply(4, Coordinates()));
  }
  Pair RotationPair(std::size_t coordinate, std::size_t member) const {
    ArrayRequire(coordinate < Coordinates() && member < 2,
                 ArrayErrorCode::kBounds);
    return full_.Pairs()[2 * coordinate + member];
  }
  void ValidateBase(NDArray<const Scalar, 2> base) const {
    ArrayRequire(
        base.shape()[0] == order_.Size() && base.shape()[1] == Orbitals(),
        ArrayErrorCode::kShape);
    CheckPairing(base);
  }
  void RotateInto(NDArray<const Scalar, 2> base,
                  NDArray<const Scalar, 1> coordinates,
                  NDArray<Scalar, 2> output) const {
    CheckCoordinates(coordinates);
    ArrayRequire(base.shape()[0] == order_.Size() &&
                     base.shape()[1] == Orbitals() &&
                     std::ranges::equal(output.shape(), base.shape()),
                 ArrayErrorCode::kShape);
    CheckWritable(output);
    ArrayCheckOutput(output, base, coordinates);
    ValidateBase(base);
    CopyInto(base, output);
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      const auto z = coordinates.At({k});
      SCFOrbitalChart::RotatePair(output, full_.Pairs()[2 * k], z);
      SCFOrbitalChart::RotatePair(output, full_.Pairs()[2 * k + 1],
                                  PartnerCoordinate(k, z));
    }
  }
  void GradientInto(NDArray<const Scalar, 3> physical_fock,
                    NDArray<const Scalar, 1> coordinates,
                    NDArray<Scalar, 1> output,
                    std::span<Scalar> scratch) const {
    CheckCoordinates(coordinates);
    CheckOutput(output);
    ArrayCheckOutput(output, physical_fock, coordinates);
    scratch = CheckScratch(scratch, GradientWorkspaceElements(), physical_fock,
                           coordinates, output);
    const auto size = 2 * Coordinates();
    const NDArray<Scalar, 1> x(scratch.first(size), {size}),
        g(scratch.subspan(size, size), {size});
    Expand(coordinates, x);
    full_.GradientInto(physical_fock, x.AsConst(), g,
                       scratch.subspan(2 * size));
    Publish(g.AsConst(), x, output);
  }
  void DensityResponseAtOriginInto(NDArray<const Scalar, 1> direction,
                                   NDArray<Scalar, 3> output) const {
    CheckCoordinates(direction);
    ArrayRequire(
        std::ranges::equal(output.shape(),
                           std::array{std::size_t{1}, Orbitals(), Orbitals()}),
        ArrayErrorCode::kShape);
    CheckWritable(output);
    ArrayCheckOutput(output, direction);
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      for (std::size_t j = 0; j < 2; ++j) {
        const auto [p, q] = full_.Pairs()[2 * k + j];
        ArrayRequire(SolverFinite(direction.At({k}) *
                                  (Occupation(0, p) - Occupation(0, q))),
                     ArrayErrorCode::kNumeric);
      }
    }
    FillInto(output, Scalar{});
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      for (std::size_t j = 0; j < 2; ++j) {
        const auto [p, q] = full_.Pairs()[2 * k + j];
        const auto z =
            j == 0 ? direction.At({k}) : Sign(k) * std::conj(direction.At({k}));
        const auto value = z * (Occupation(0, p) - Occupation(0, q));
        output.At({0, q, p}) = value;
        output.At({0, p, q}) = std::conj(value);
      }
    }
  }
  void HessianAtOriginInto(NDArray<const Scalar, 3> physical_fock,
                           NDArray<const Scalar, 3> response,
                           NDArray<const Scalar, 1> direction,
                           NDArray<Scalar, 1> output,
                           std::span<Scalar> scratch) const {
    CheckCoordinates(direction);
    CheckOutput(output);
    ArrayCheckOutput(output, physical_fock, response, direction);
    scratch = CheckScratch(scratch, HessianWorkspaceElements(), physical_fock,
                           response, direction, output);
    const auto size = 2 * Coordinates();
    const NDArray<Scalar, 1> x(scratch.first(size), {size}),
        h(scratch.subspan(size, size), {size});
    Expand(direction, x);
    full_.HessianAtOriginInto(physical_fock, response, x.AsConst(), h,
                              scratch.subspan(2 * size));
    Publish(h.AsConst(), x, output);
  }

 private:
  static std::size_t PrepareReserve(std::size_t orbitals, std::size_t ao_rows,
                                    std::size_t limit) {
    ArrayRequire(
        ArraySizeAdd(sizeof(SCFKramersOrbitalChart),
                     ReservedMetadataBytes(orbitals, ao_rows)) <= limit,
        ArrayErrorCode::kWorkspace);
    return MaxCoordinates(orbitals);
  }
  struct Plan {
    std::size_t coordinates, full_bytes;
  };
  template <class Select, class Visit>
  static std::size_t Blocks(NDArray<const double, 2> occupations,
                            std::span<const std::uint8_t> active, Select select,
                            Visit&& visit) {
    const auto n = occupations.shape()[1];
    ArrayRequire(occupations.shape()[0] == 1 && n % 2 == 0 &&
                     n <= BlasCapabilities::kIntegerLimit &&
                     (active.empty() || active.size() == n),
                 ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < n; i += 2) {
      ArrayRequire(
          (occupations.At({0, i}) == 0 || occupations.At({0, i}) == 1) &&
              occupations.At({0, i + 1}) == occupations.At({0, i}),
          ArrayErrorCode::kLayout);
      if (!active.empty()) {
        ArrayRequire(active[i] <= 1 && active[i + 1] == active[i],
                     ArrayErrorCode::kLayout);
      }
    }
    const auto allowed = [&](std::size_t p, std::size_t q) {
      if constexpr (std::same_as<Select, std::nullptr_t>) {
        return true;
      } else {
        return bool(select(p, q));
      }
    };
    std::size_t count = 0;
    for (std::size_t p = 0; p < n; p += 2) {
      for (std::size_t q = p + 2; q < n; q += 2) {
        if ((!active.empty() && (!active[p] || !active[q])) ||
            occupations.At({0, p}) == occupations.At({0, q})) {
          continue;
        }
        const bool yes = allowed(p, q);
        ArrayRequire(allowed(p + 1, q + 1) == yes && allowed(p, q + 1) == yes &&
                         allowed(p + 1, q) == yes,
                     ArrayErrorCode::kLayout);
        if (yes) {
          visit(p, q);
          count = ArraySizeAdd(count, 1);
        }
      }
    }
    return count;
  }
  template <class Select>
  static Plan Prepare(NDArray<const double, 2> occupations, std::size_t ao_rows,
                      std::span<const std::uint8_t> active, std::size_t limit,
                      Select select) {
    const auto n = occupations.shape()[1];
    ArrayRequire(ao_rows % 2 == 0 && ao_rows >= n, ArrayErrorCode::kShape);
    const auto coordinates = ArrayMultiply(
        2, Blocks(occupations, active, select, [](auto, auto) {}));
    const auto full_bytes = ArraySizeAdd(
        ArrayMultiply(n, sizeof(double)),
        ArrayMultiply(ArrayMultiply(2, coordinates), sizeof(Pair)));
    const auto bytes = ArraySizeAdd(
        sizeof(SCFKramersOrbitalChart),
        ArraySizeAdd(
            full_bytes,
            ArraySizeAdd(ArrayMultiply(coordinates, sizeof(Pair)),
                         ArrayMultiply(ao_rows, sizeof(std::size_t)))));
    ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
    return {coordinates, full_bytes};
  }
  template <class Select>
  SCFKramersOrbitalChart(Plan plan, NDArray<const double, 2> occupations,
                         std::span<const std::size_t> ao_order,
                         Allocator allocator,
                         std::span<const std::uint8_t> active, Select select)
      : full_(occupations, allocator, active, plan.full_bytes, select),
        pairs_(AllocateSolverBuffer<Pair>(allocator, plan.coordinates)),
        order_(AllocateSolverBuffer<std::size_t>(allocator, ao_order.size())) {
    CopyOrder(ao_order);
    BindPairs(occupations, active, select, plan.coordinates);
  }
  SCFKramersOrbitalChart(std::size_t orbitals, std::size_t capacity,
                         std::span<const std::size_t> ao_order,
                         Allocator allocator)
      : full_(orbitals, 1, ArrayMultiply(2, capacity), allocator,
              kMaxAllocation),
        pairs_(AllocateSolverBuffer<Pair>(allocator, capacity)),
        order_(AllocateSolverBuffer<std::size_t>(allocator, ao_order.size())) {
    std::ranges::fill(full_.occupations_.Span(), 0.);
    CopyOrder(ao_order);
  }
  void CopyOrder(std::span<const std::size_t> ao_order) {
    std::ranges::copy(ao_order, order_.Span().begin());
    std::ranges::sort(order_.Span());
    ArrayRequire(
        std::ranges::adjacent_find(order_.Span()) == order_.Span().end(),
        ArrayErrorCode::kLayout);
    for (const auto i : order_.Span()) {
      ArrayRequire(i < ao_order.size(), ArrayErrorCode::kBounds);
    }
    std::ranges::copy(ao_order, order_.Span().begin());
  }
  template <class Select>
  void BindPairs(NDArray<const double, 2> occupations,
                 std::span<const std::uint8_t> active, Select select,
                 std::size_t count) {
    ArrayRequire(full_.Coordinates() == ArrayMultiply(2, count),
                 ArrayErrorCode::kLayout);
    std::size_t k = 0;
    Blocks(occupations, active, select, [&](std::size_t p, std::size_t q) {
      ArrayRequire(k <= count && count - k >= 2, ArrayErrorCode::kShape);
      pairs_.Span()[k] = {p, q};
      full_.pairs_.Span()[2 * k] = {p, q};
      full_.pairs_.Span()[2 * k + 1] = {p + 1, q + 1};
      ++k;
      pairs_.Span()[k] = {p, q + 1};
      full_.pairs_.Span()[2 * k] = {p, q + 1};
      full_.pairs_.Span()[2 * k + 1] = {p + 1, q};
      ++k;
    });
    ArrayRequire(k == count, ArrayErrorCode::kLayout);
  }
  static double Sign(std::size_t k) {
    return k % 2 == 0 ? 1. : -1.;
  }
  void CheckCoordinates(NDArray<const Scalar, 1> x) const {
    ArrayRequire(x.Size() == Coordinates(), ArrayErrorCode::kShape);
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      ArrayRequire(
          SolverFinite(x.At({k})) && std::isfinite(std::abs(x.At({k}))),
          ArrayErrorCode::kNumeric);
    }
  }
  template <class View>
  void CheckWritable(View output) const {
    full_.CheckWritable(output);
    ArrayCheckScratch(pairs_.Span(), output);
    ArrayCheckScratch(order_.Span(), output);
    ArrayCheckScratch(std::span(this, 1), output);
  }
  void CheckOutput(NDArray<Scalar, 1> output) const {
    ArrayRequire(output.Size() == Coordinates(), ArrayErrorCode::kShape);
    CheckWritable(output);
  }
  template <class... Views>
  std::span<Scalar> CheckScratch(std::span<Scalar> scratch, std::size_t needed,
                                 const Views&... views) const {
    ArrayRequire(scratch.size() >= needed, ArrayErrorCode::kWorkspace);
    scratch = scratch.first(needed);
    ArrayCheckScratch(scratch, views...);
    CheckWritable(NDArray<Scalar, 1>(scratch, {scratch.size()}));
    return scratch;
  }
  void CheckPairing(NDArray<const Scalar, 2> base) const {
    for (std::size_t j = 0; j < Orbitals(); j += 2) {
      double scale = 0;
      for (std::size_t i = 0; i < order_.Size(); ++i) {
        for (std::size_t k = 0; k < 2; ++k) {
          const double value = std::abs(base.At({i, j + k}));
          ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
          scale = std::max(scale, value);
        }
      }
      if (scale == 0) {
        // Rank-discarded columns may be padded only outside the tangent space.
        ArrayRequire(Occupation(0, j) == 0, ArrayErrorCode::kLayout);
        for (const auto& pair : full_.Pairs()) {
          ArrayRequire(pair[0] / 2 != j / 2 && pair[1] / 2 != j / 2,
                       ArrayErrorCode::kLayout);
        }
        continue;
      }
      for (std::size_t i = 0; i < order_.Size() / 2; ++i) {
        const auto u = order_.Span()[i],
                   v = order_.Span()[order_.Size() / 2 + i];
        ArrayRequire(std::abs(base.At({u, j + 1}) / scale +
                              std::conj(base.At({v, j})) / scale) <= 1e-9 &&
                         std::abs(base.At({v, j + 1}) / scale -
                                  std::conj(base.At({u, j})) / scale) <= 1e-9,
                     ArrayErrorCode::kLayout);
      }
    }
  }
  void Expand(NDArray<const Scalar, 1> input, NDArray<Scalar, 1> output) const {
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      output.At({2 * k}) = input.At({k});
      output.At({2 * k + 1}) = PartnerCoordinate(k, input.At({k}));
    }
  }
  void Publish(NDArray<const Scalar, 1> expanded, NDArray<Scalar, 1> stage,
               NDArray<Scalar, 1> output) const {
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      const auto value =
          expanded.At({2 * k}) + PartnerCoordinate(k, expanded.At({2 * k + 1}));
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
      stage.At({k}) = value;
    }
    CopyInto(
        stage.SliceAxis(0, NDArraySlice::Range(0, Coordinates())).AsConst(),
        output);
  }
  SCFOrbitalChart full_;
  Buffer<Pair> pairs_;
  Buffer<std::size_t> order_;
};

template <class Chart>
inline constexpr bool kSCFRealCoordinates = [] {
  if constexpr (requires { Chart::kRealCoordinates; }) {
    return Chart::kRealCoordinates;
  } else {
    return false;
  }
}();

// Real tangent coordinates may still travel in complex spinor buffers.
// Dimension and solver-seed projection must not add imaginary zero modes.
template <class T>
class SCFRealCoordinateSpace : public NDArraySpace<T, double> {
 public:
  using NDArraySpace<T, double>::NDArraySpace;
  std::size_t Dimension() const {
    return this->StorageElements(1);
  }
  void Project(NDArray<T, 1> vector) const {
    this->ValidateVector(vector);
    for (std::size_t i = 0; i < vector.Size(); ++i) {
      ArrayRequire(SolverFinite(vector.At({i})), ArrayErrorCode::kNumeric);
      vector.At({i}) = T(std::real(vector.At({i})));
    }
  }
};

template <class T, class Chart>
using SCFCoordinateSpace =
    std::conditional_t<kSCFRealCoordinates<Chart>, SCFRealCoordinateSpace<T>,
                       NDArraySpace<T, double>>;

// Ordinary function-based orbital policies need not declare a chart type.
template <class Orbitals>
using SCFOrbitalChartFor = typename decltype([] {
  if constexpr (requires { typename Orbitals::OrbitalChart; }) {
    return std::type_identity<typename Orbitals::OrbitalChart>{};
  } else {
    return std::type_identity<SCFOrbitalChart>{};
  }
}())::type;

// Prepared, bounded state for the shared SCF driver's optional orbital steps.
// Fock and density construction remain callbacks owned by the method/driver.
template <LapackScalar T, class Chart = SCFOrbitalChart>
class SCFSOSCFWorkspace {
 public:
  using OrbitalChart = Chart;
  template <class Orbitals>
  SCFSOSCFWorkspace(std::size_t n, std::size_t channels, Allocator allocator,
                    SOSCFOptions options, const Orbitals& orbitals,
                    std::size_t limit = kMaxAllocation)
      : n_(n),
        channels_(channels),
        groups_(ArraySizeAdd(orbitals.OrbitalGroup(channels ? channels - 1 : 0),
                             1)),
        pairs_(Chart::MaxCoordinates(n)),
        capacity_(ArrayMultiply(groups_, pairs_)),
        options_(options),
        space_(capacity_),
        bfgs_plan_(BFGSWorkspace(space_, options.history)) {
    static_assert(std::same_as<Chart, SCFOrbitalChartFor<Orbitals>>,
                  "SOSCF chart must match the orbital policy");
    if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
      static_assert(std::same_as<T, std::complex<double>>);
      ArrayRequire(
          channels == 1 && groups_ == 1 && orbitals.KramersOrder().size() == n,
          ArrayErrorCode::kLayout);
    }
    options.Validate();
    ArrayRequire(n > 0 && channels > 0 && channels <= 2 &&
                     (groups_ == 1 || groups_ == channels),
                 ArrayErrorCode::kShape);
    const auto square = ArrayMultiply(n, n),
               count = ArrayMultiply(channels, square);
    for (std::size_t h = 0; h < channels; ++h) {
      ArrayRequire(orbitals.OrbitalGroup(h) == (groups_ == 1 ? 0 : h),
                   ArrayErrorCode::kLayout);
    }
    numeric_plan_.Add(std::array{count});
    numeric_plan_.Add(std::array{ArrayMultiply(4, count)});
    numeric_plan_.Add(std::array{count});
    numeric_plan_.Add(std::array{square});
    const auto chart_scratch = [&] {
      if constexpr (requires { Chart::MaxGradientWorkspaceElements(n); }) {
        return Chart::MaxGradientWorkspaceElements(n);
      } else {
        return ArraySizeAdd(
            ArrayMultiply(2, square),
            ArrayMultiply(std::same_as<Chart, SCFKramersOrbitalChart> ? 6 : 1,
                          pairs_));
      }
    }();
    numeric_plan_.Add(std::array{chart_scratch});
    numeric_plan_.Add(std::array{ArrayMultiply(6, capacity_)});
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    numeric_ = Take(numeric_plan_.Allocate(allocator));
    gaps_ = AllocateSolverBuffer<double>(allocator, capacity_);
    active_columns_ = AllocateSolverBuffer<std::uint8_t>(allocator, n);
    bfgs_storage_ = Take(bfgs_plan_.Allocate(allocator));
    bfgs_.emplace(bfgs_plan_, space_, bfgs_storage_.Span());
    for (std::size_t g = 0; g < groups_; ++g) {
      if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
        charts_[g].emplace(n, orbitals.KramersOrder(), allocator);
      } else {
        charts_[g].emplace(
            Chart::Reserve(n, groups_ == 1 ? channels : 1, allocator));
      }
    }
  }
  ~SCFSOSCFWorkspace() = default;
  SCFSOSCFWorkspace(const SCFSOSCFWorkspace&) = delete;
  SCFSOSCFWorkspace& operator=(const SCFSOSCFWorkspace&) = delete;
  std::size_t Bytes() const {
    const auto metadata = [&] {
      if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
        return Chart::ReservedMetadataBytes(n_, n_);
      } else if constexpr (requires {
                             Chart::ReservedMetadataBytes(n_, channels_);
                           }) {
        return ArrayMultiply(groups_, Chart::ReservedMetadataBytes(
                                          n_, groups_ == 1 ? channels_ : 1));
      } else {
        return ArraySizeAdd(
            ArrayMultiply(ArrayMultiply(n_, channels_), sizeof(double)),
            ArrayMultiply(capacity_, sizeof(SCFOrbitalChart::Pair)));
      }
    }();
    return ArraySizeAdd(
        sizeof(*this),
        ArraySizeAdd(
            metadata,
            ArraySizeAdd(
                numeric_plan_.Bytes(),
                ArraySizeAdd(
                    bfgs_plan_.Bytes(),
                    ArraySizeAdd(ArrayMultiply(capacity_, sizeof(double)),
                                 n_)))));
  }
  void Reset() {
    started_ = disabled_ = false;
    history_ = {};
    steps_ = 0;
  }
  template <class Problem, class State, class Orbitals>
  void Validate(const Problem& problem, State state, const Orbitals& orbitals,
                const SOSCFOptions& options) const {
    ArrayRequire(options == options_, ArrayErrorCode::kLayout);
    if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
      ArrayRequire(problem.frame == state.frame &&
                       state.frame.representation ==
                           decltype(state.frame.representation)::kSpinor,
                   ArrayErrorCode::kLayout);
    }
    for (std::size_t h = 0; h < channels_; ++h) {
      ArrayRequire(orbitals.OrbitalGroup(h) == (groups_ == 1 ? 0 : h),
                   ArrayErrorCode::kLayout);
    }
    ArrayRequire(state.frame.dimension == n_ && state.channels == channels_,
                 ArrayErrorCode::kShape);
    const std::array regions{
        std::as_bytes(numeric_.Span()), std::as_bytes(gaps_.Span()),
        std::as_bytes(active_columns_.Span()),
        std::as_bytes(bfgs_storage_.Span()), std::as_bytes(std::span(this, 1))};
    for (auto region : regions) {
      ArrayCheckScratch(region, problem.overlap, problem.hcore);
      for (auto values : {state.density, state.fock, state.coefficients}) {
        ArrayRequire(!ArrayRangesOverlap(region.data(), region.size(),
                                         values.data(), values.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
      for (auto values : {state.occupations, state.energies}) {
        ArrayRequire(!ArrayRangesOverlap(region.data(), region.size(),
                                         values.data(), values.size_bytes()),
                     ArrayErrorCode::kAliasing);
      }
    }
  }
  template <class State, class Orbitals, class Build, class Density,
            class Energy, class Report>
  bool TryStep(State state, std::span<T> effective, std::size_t rank,
               const Orbitals& orbitals, Build&& build, Density&& density,
               Energy&& energy, Report& report, double gradient_tolerance = 0) {
    if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
      ArrayRequire(state.frame.representation ==
                       decltype(state.frame.representation)::kSpinor,
                   ArrayErrorCode::kLayout);
    }
    ArrayRequire(std::isfinite(gradient_tolerance) && gradient_tolerance >= 0,
                 ArrayErrorCode::kNumeric);
    ArrayRequire(state.frame.dimension == n_ && state.channels == channels_ &&
                     rank <= n_ &&
                     state.density.size() == channels_ * n_ * n_ &&
                     state.fock.size() == state.density.size() &&
                     state.coefficients.size() == state.density.size() &&
                     effective.size() == state.density.size() &&
                     state.occupations.size() == channels_ * n_,
                 ArrayErrorCode::kShape);
    for (std::size_t h = 0; h < channels_; ++h) {
      ArrayRequire(orbitals.OrbitalGroup(h) == (groups_ == 1 ? 0 : h),
                   ArrayErrorCode::kLayout);
    }
    if (disabled_ ||
        (!started_ && report.gradient_norm > options_.start_gradient)) {
      return false;
    }
    if (steps_ >= options_.max_steps ||
        report.soscf_trials >= options_.max_fock_calls) {
      disabled_ = true;
      ++report.soscf_fallbacks;
      return false;
    }
    if (!started_) {
      Start(state, rank, orbitals, report);
      if (report.soscf_starts == 0) {
        report.soscf_activation_cycle = report.iterations;
      }
      ++report.soscf_starts;
    }
    const auto x = Vector(0), g = Vector(1), p = Vector(2), trial = Vector(3),
               next_g = Vector(4), y = Vector(5);
    report.soscf_gradient_norm = space_.Norm(g);
    if (report.soscf_gradient_norm <= gradient_tolerance) {
      disabled_ = true;
      ++report.soscf_fallbacks;
      return false;
    }
    const auto inverse = [&](auto q, auto r) {
      for (std::size_t i = 0; i < capacity_; ++i) {
        r.At({i}) = q.At({i}) / gaps_.Span()[i];
      }
    };
    auto direction =
        BFGSDirectionInto(space_, *bfgs_, history_, inverse, g.AsConst(), p);
    if (!direction.output_valid) {
      history_ = {};
      ++report.soscf_restarts;
      direction =
          BFGSDirectionInto(space_, *bfgs_, history_, inverse, g.AsConst(), p);
    }
    if (!direction.output_valid || direction.norm == 0) {
      disabled_ = true;
      ++report.soscf_fallbacks;
      return false;
    }
    double length = std::min(1., options_.max_step / direction.norm);
    const auto count = state.density.size();
    auto saved = Part(1);
    std::ranges::copy(state.density, saved.begin());
    std::ranges::copy(state.fock, saved.begin() + count);
    std::ranges::copy(state.coefficients, saved.begin() + 2 * count);
    std::ranges::copy(effective, saved.begin() + 3 * count);
    const auto restore = [&] {
      std::copy_n(saved.begin(), count, state.density.begin());
      std::copy_n(saved.begin() + count, count, state.fock.begin());
      std::copy_n(saved.begin() + 2 * count, count, state.coefficients.begin());
      std::copy_n(saved.begin() + 3 * count, count, effective.begin());
    };
    try {
      for (std::size_t attempt = 0;
           attempt < options_.line_search_steps &&
           report.soscf_trials < options_.max_fock_calls;
           ++attempt) {
        for (std::size_t i = 0; i < capacity_; ++i) {
          trial.At({i}) = x.At({i}) + length * p.At({i});
        }
        for (std::size_t h = 0; h < channels_; ++h) {
          const auto group = orbitals.OrbitalGroup(h);
          charts_[group]->RotateInto(Matrix(0, h).AsConst(),
                                     Point(trial, group).AsConst(),
                                     state.Coefficients(h));
          density(h);
        }
        ++report.exact_fock_calls;
        ++report.soscf_trials;
        build(state, effective);
        const auto next_energy = energy();
        ArrayRequire(std::isfinite(next_energy), ArrayErrorCode::kNumeric);
        if (next_energy <=
            report.energy + 1e-4 * length * direction.directional_derivative) {
          Gradient(state, trial, next_g);
          for (std::size_t i = 0; i < capacity_; ++i) {
            p.At({i}) = trial.At({i}) - x.At({i});
            y.At({i}) = next_g.At({i}) - g.At({i});
          }
          const auto update = PushBFGSHistoryInto(space_, *bfgs_, history_,
                                                  p.AsConst(), y.AsConst());
          history_ = update.accepted ? update.history : BFGSHistory{};
          report.soscf_restarts += !update.accepted;
          space_.Copy(trial, x);
          space_.Copy(next_g, g);
          ++steps_;
          ++report.soscf_steps;
          return true;
        }
        ++report.soscf_rejected;
        length *= .5;
      }
    } catch (...) {
      restore();
      throw;
    }
    restore();
    disabled_ = true;
    ++report.soscf_fallbacks;
    return false;
  }

 private:
  template <class Result>
  static auto Take(Result result) {
    if (!result) {
      throw std::bad_alloc();
    }
    return std::move(result.Value());
  }
  std::span<T> Part(std::size_t index) {
    return numeric_plan_.Bind(numeric_.Span(), index);
  }
  NDArray<T, 2> Matrix(std::size_t slot, std::size_t channel = 0) {
    return {Part(slot).subspan(channel * n_ * n_, n_ * n_), {n_, n_}};
  }
  NDArray<T, 1> Vector(std::size_t index) {
    return {Part(5).subspan(index * capacity_, capacity_), {capacity_}};
  }
  NDArray<T, 1> Point(NDArray<T, 1> vector, std::size_t group) {
    const auto count = charts_[group]->Coordinates();
    return {vector.Storage().subspan(group * pairs_, count), {count}};
  }
  template <class State>
  void Gradient(State state, NDArray<T, 1> coordinates,
                NDArray<T, 1> gradient) {
    for (std::size_t h = 0; h < channels_; ++h) {
      const auto c = state.Coefficients(h);
      MatmulInto(state.Fock(h), c, Matrix(3));
      MatmulInto(c.Adjoint(), Matrix(3), Matrix(2, h));
    }
    space_.Fill(gradient);
    for (std::size_t group = 0; group < groups_; ++group) {
      const auto rows = groups_ == 1 ? channels_ : 1;
      const auto f = NDArray<const T, 3>(
          Part(2).subspan(group * n_ * n_, rows * n_ * n_), {rows, n_, n_});
      charts_[group]->GradientInto(f, Point(coordinates, group).AsConst(),
                                   Point(gradient, group), Part(4));
    }
  }
  template <class State, class Orbitals, class Report>
  void Start(State state, std::size_t rank, const Orbitals& orbitals,
             Report& report) {
    history_ = {};
    if (groups_ == 1 && channels_ > 1) {
      for (std::size_t i = 0; i < n_ * n_; ++i) {
        ArrayRequire(std::abs(state.coefficients[i] -
                              state.coefficients[n_ * n_ + i]) <= 1e-12,
                     ArrayErrorCode::kLayout);
      }
    }
    for (std::size_t i = 0; i < n_; ++i) {
      active_columns_.Span()[i] = orbitals.SOSCFActive(rank, i);
    }
    for (std::size_t group = 0; group < groups_; ++group) {
      const auto rows = groups_ == 1 ? channels_ : 1;
      const NDArray<const double, 2> occupations(
          state.occupations.subspan(group * n_, rows * n_), {rows, n_});
      if constexpr (requires { orbitals.SymmetryLabels(group); }) {
        charts_[group]->Reset(
            occupations, orbitals.SymmetryLabels(group), active_columns_.Span(),
            [&](std::size_t p, std::size_t q) {
              if constexpr (requires { orbitals.SOSCFPair(group, p, q); }) {
                return orbitals.SOSCFPair(group, p, q);
              } else {
                return true;
              }
            });
      } else if constexpr (requires {
                             orbitals.SOSCFPair(group, std::size_t{},
                                                std::size_t{});
                           }) {
        charts_[group]->Reset(occupations, active_columns_.Span(),
                              [&](std::size_t p, std::size_t q) {
                                return orbitals.SOSCFPair(group, p, q);
                              });
      } else {
        charts_[group]->Reset(occupations, active_columns_.Span());
      }
    }
    std::ranges::copy(state.coefficients, Part(0).begin());
    space_.Fill(Vector(0));
    Gradient(state, Vector(0), Vector(1));
    std::ranges::fill(gaps_.Span(), 1.);
    for (std::size_t group = 0; group < groups_; ++group) {
      std::size_t index = group * pairs_;
      for (auto pair : charts_[group]->Pairs()) {
        double gap = 0;
        const auto rows = groups_ == 1 ? channels_ : 1;
        for (std::size_t h = 0; h < rows; ++h) {
          const auto channel = group + h;
          gap += 2 *
                 (state.occupations[channel * n_ + pair[0]] -
                  state.occupations[channel * n_ + pair[1]]) *
                 std::real(Matrix(2, channel).At({pair[1], pair[1]}) -
                           Matrix(2, channel).At({pair[0], pair[0]}));
        }
        if constexpr (std::same_as<Chart, SCFKramersOrbitalChart>) {
          const auto other =
              charts_[group]->RotationPair(index - group * pairs_, 1);
          gap += 2 *
                 (state.occupations[other[0]] - state.occupations[other[1]]) *
                 std::real(Matrix(2, group).At({other[1], other[1]}) -
                           Matrix(2, group).At({other[0], other[0]}));
        }
        if constexpr (requires {
                        charts_[group]->OrbitalCurvature(
                            NDArray<const T, 3>(Part(2).subspan(group * n_ * n_,
                                                                rows * n_ * n_),
                                                {rows, n_, n_}),
                            index - group * pairs_);
                      }) {
          gap = charts_[group]->OrbitalCurvature(
              NDArray<const T, 3>(
                  Part(2).subspan(group * n_ * n_, rows * n_ * n_),
                  {rows, n_, n_}),
              index - group * pairs_);
        }
        ArrayRequire(std::isfinite(gap), ArrayErrorCode::kNumeric);
        report.soscf_gap_corrections += gap < options_.minimum_gap;
        gaps_.Span()[index++] = std::max(gap, options_.minimum_gap);
      }
    }
    started_ = true;
  }
  std::size_t n_, channels_, groups_, pairs_, capacity_, steps_ = 0;
  SOSCFOptions options_;
  SCFCoordinateSpace<T, Chart> space_;
  SolverWorkspacePlan<SCFCoordinateSpace<T, Chart>> bfgs_plan_;
  TensorMemoryPlan<T, 6> numeric_plan_;
  Buffer<T> numeric_;
  Buffer<double> gaps_;
  Buffer<std::uint8_t> active_columns_;
  Buffer<std::byte> bfgs_storage_;
  std::optional<SolverWorkspace<SCFCoordinateSpace<T, Chart>>> bfgs_;
  std::array<std::optional<Chart>, 2> charts_;
  BFGSHistory history_;
  bool started_ = false, disabled_ = false;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_SOSCF_HPP
