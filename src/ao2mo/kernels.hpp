#ifndef AUTOQC_AO2MO_KERNELS_HPP
#define AUTOQC_AO2MO_KERNELS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "ao2mo/plan.hpp"
#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/einsum.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/threading.hpp"

namespace autoqc {

enum class AO2MOPacking : std::uint8_t { kS1, kS2ij, kS2kl, kS4, kS8 };

// Borrowed flat physical sequence in chemists' order. Trusted asserts the
// declared real-AO pair symmetries, not orthogonality of subsequent MO C.
// No weights or conjugation are introduced by unpacking. Keep payload alive
// and advance version when its numerical values change.
template <AO2MOScalar A, AO2MOPacking packing>
class AO2MOArraySource {
 public:
  static AO2MOArraySource Trusted(NDArray<const A, 1> payload,
                                  std::array<AOFrame, 4> frames,
                                  AO2MODataVersion version) {
    static_assert(packing <= AO2MOPacking::kS8);
    ArrayRequire(version.revision != 0, ArrayErrorCode::kLayout);
    if constexpr (packing != AO2MOPacking::kS1) {
      ArrayRequire(std::same_as<A, double>, ArrayErrorCode::kLayout);
      for (const auto& frame : frames) {
        ArrayRequire(frame.layout == AOFrameLayout::kNative &&
                         frame.representation <= AoRepresentation::kSpherical &&
                         frame.small_component_scale == 1,
                     ArrayErrorCode::kLayout);
      }
    }
    const auto [a, b, c, d] = frames;
    auto bra = ArrayMultiply(a.dimension, b.dimension);
    auto ket = ArrayMultiply(c.dimension, d.dimension);
    if constexpr (packing == AO2MOPacking::kS2ij ||
                  packing == AO2MOPacking::kS4 ||
                  packing == AO2MOPacking::kS8) {
      ArrayRequire(a == b, ArrayErrorCode::kLayout);
      bra = PairCount(a.dimension, PairKind::kSymmetric);
    }
    if constexpr (packing == AO2MOPacking::kS2kl ||
                  packing == AO2MOPacking::kS4 ||
                  packing == AO2MOPacking::kS8) {
      ArrayRequire(c == d, ArrayErrorCode::kLayout);
      ket = PairCount(c.dimension, PairKind::kSymmetric);
    }
    std::size_t size = 0;
    if constexpr (packing == AO2MOPacking::kS8) {
      ArrayRequire(a == c, ArrayErrorCode::kLayout);
      size = PairCount(bra, PairKind::kSymmetric);
    } else {
      size = ArrayMultiply(bra, ket);
    }
    (void)ArrayMultiply(size, sizeof(A));
    ArrayRequire(payload.Size() == size, ArrayErrorCode::kShape);
    return AO2MOArraySource(payload, frames, version, ket);
  }
  const auto& Frames() const {
    return frames_;
  }
  AO2MODataVersion Version() const {
    return version_;
  }
  NDArray<const A, 1> Payload() const {
    return payload_;
  }

  template <AO2MOScalar T>
  void ReadPanelInto(std::size_t ket_pair, std::size_t mu, std::size_t nu,
                     NDArray<T, 2> output) const {
    static_assert(std::is_convertible_v<A, T>);
    const auto n0 = frames_[0].dimension, n1 = frames_[1].dimension;
    const auto n2 = frames_[2].dimension, n3 = frames_[3].dimension;
    ArrayRequire(ket_pair < ArrayMultiply(n2, n3) && mu <= n0 && nu <= n1 &&
                     output.shape()[0] <= n0 - mu &&
                     output.shape()[1] <= n1 - nu,
                 ArrayErrorCode::kBounds);
    ArrayCheckOutput(output, payload_);
    const auto pair = [](std::size_t i, std::size_t j) {
      return PairIndex(std::max(i, j), std::min(i, j), PairKind::kSymmetric);
    };
    auto ket = ket_pair;
    if constexpr (packing == AO2MOPacking::kS2kl ||
                  packing == AO2MOPacking::kS4 ||
                  packing == AO2MOPacking::kS8) {
      ket = pair(ket_pair / n3, ket_pair % n3);
    }
    for (std::size_t i = 0; i < output.shape()[0]; ++i) {
      for (std::size_t j = 0; j < output.shape()[1]; ++j) {
        auto bra = (mu + i) * n1 + nu + j;
        if constexpr (packing == AO2MOPacking::kS2ij ||
                      packing == AO2MOPacking::kS4 ||
                      packing == AO2MOPacking::kS8) {
          bra = pair(mu + i, nu + j);
        }
        const auto address = [&] {
          if constexpr (packing == AO2MOPacking::kS8) {
            return pair(bra, ket);
          } else {
            return bra * ket_size_ + ket;
          }
        }();
        output.At({i, j}) =
            autoqc::as<T>(payload_.Read(payload_.Offset(std::array{address})));
      }
    }
  }

 private:
  AO2MOArraySource(NDArray<const A, 1> payload, std::array<AOFrame, 4> frames,
                   AO2MODataVersion version, std::size_t ket_size)
      : payload_(payload),
        frames_(frames),
        version_(version),
        ket_size_(ket_size) {}
  NDArray<const A, 1> payload_;
  std::array<AOFrame, 4> frames_;
  AO2MODataVersion version_;
  std::size_t ket_size_;
};

// Explicitly prepared small-space path. One ket pair reuses the same AO J for
// all bra rows. This is not the full-space O(N^5) four-quarter algorithm.
template <AO2MOScalar T>
class AO2MODirectBuffers {
 public:
  template <AO2MOScalar... C>
  static TensorMemoryPlan<T, 9> Query(const AOFrame& frame,
                                      const AO2MORequest<C...>& request) {
    static_assert((std::is_convertible_v<C, T> && ...));
    request.Validate({frame, frame, frame, frame});
    const auto shape = request.Shape();
    const auto n = frame.dimension;
    const auto blas_limit = as<std::size_t>(std::numeric_limits<int>::max());
    ArrayRequire(n <= blas_limit, ArrayErrorCode::kOverflow);
    TensorMemoryPlan<T, 9> memory;
    for (const auto width : shape) {
      ArrayRequire(width <= blas_limit, ArrayErrorCode::kOverflow);
      memory.Add(std::array{n, width});
    }
    memory.Add(std::array{n, n});  // General transfer density.
    memory.Add(std::array{n, n});  // Partial J.
    memory.Add(std::array{n, shape[1]});
    memory.Add(std::array{shape[0], shape[1]});
    memory.Add(std::array{shape[0], shape[1]});  // Owner receive staging.
    return memory;
  }
  template <AO2MOScalar... C>
  AO2MODirectBuffers(const AOFrame& frame, const AO2MORequest<C...>& request,
                     Allocator allocator, std::size_t byte_limit)
      : frame_(frame), shape_(request.Shape()), memory_(Query(frame, request)) {
    ArrayRequire(Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
    auto storage = memory_.Allocate(allocator);
    if (!storage) {
      throw std::bad_alloc();
    }
    values_ = std::move(storage).Value();
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (Pack(i, std::get<i>(request.coefficients)), ...);
    }(std::make_index_sequence<4>{});
    ArrayRequire(MatmulWorkspace(J(), Coefficient(1), Temporary()) == 0 &&
                     MatmulWorkspace(Coefficient(0).Adjoint(), Temporary(),
                                     Projected()) == 0,
                 ArrayErrorCode::kWorkspace);
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), memory_.Bytes());
  }
  const AOFrame& Frame() const {
    return frame_;
  }
  const std::array<std::size_t, 4>& Shape() const {
    return shape_;
  }
  std::span<const T> Storage() const {
    return values_.Span();
  }
  NDArray<T, 2> J() {
    return Matrix(5, frame_.dimension, frame_.dimension);
  }
  NDArray<const T, 2> Density(std::size_t r, std::size_t s) {
    ArrayRequire(r < shape_[2] && s < shape_[3], ArrayErrorCode::kBounds);
    const auto c3 = Coefficient(2), c4 = Coefficient(3);
    auto density = Matrix(4, frame_.dimension, frame_.dimension);
    for (std::size_t i = 0; i < frame_.dimension; ++i) {
      for (std::size_t j = 0; j < frame_.dimension; ++j) {
        density.At({i, j}) = c4.At({i, s}) * ArrayConjugate(c3.At({j, r}));
      }
    }
    return density.AsConst();
  }
  std::span<const T> Project(const EinsumExecutionPolicy& execution) {
    MatmulInto(execution, J(), Coefficient(1), Temporary());
    MatmulInto(execution, Coefficient(0).Adjoint(), Temporary(), Projected());
    return memory_.Bind(values_.Span(), 7);
  }
  std::span<T> Receive() {
    return memory_.Bind(values_.Span(), 8);
  }

 private:
  template <AO2MOScalar C>
  void Pack(std::size_t slot, const AO2MOSelection<C>& source) {
    const auto target = Matrix(slot, frame_.dimension, shape_[slot]);
    for (std::size_t i = 0; i < frame_.dimension; ++i) {
      for (std::size_t j = 0; j < shape_[slot]; ++j) {
        const auto value = source.coefficients.Read(
            source.coefficients.Offset(std::array{i, source.columns[j]}));
        ArrayRequire(
            std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
            ArrayErrorCode::kNumeric);
        target.At({i, j}) = value;
      }
    }
  }
  NDArray<T, 2> Matrix(std::size_t slot, std::size_t rows,
                       std::size_t columns) {
    return {memory_.Bind(values_.Span(), slot), {rows, columns}};
  }
  NDArray<const T, 2> Coefficient(std::size_t slot) {
    return Matrix(slot, frame_.dimension, shape_[slot]).AsConst();
  }
  NDArray<T, 2> Temporary() {
    return Matrix(6, frame_.dimension, shape_[1]);
  }
  NDArray<T, 2> Projected() {
    return Matrix(7, shape_[0], shape_[1]);
  }
  AOFrame frame_;
  std::array<std::size_t, 4> shape_;
  TensorMemoryPlan<T, 9> memory_;
  Buffer<T> values_;
};

// Local incore four-quarter transform. Each step moves its contracted first
// axis to the end, so four steps restore chemists' (p,q,r,s) ordering.
// Intermediate tensors are resident; GEMM packing is bounded by panel_rows.
template <AO2MOScalar T>
class AO2MODenseWorkspace {
 public:
  template <AO2MOScalar... C>
  static TensorMemoryPlan<T, 8> Query(const std::array<AOFrame, 4>& frames,
                                      const AO2MORequest<C...>& request,
                                      std::size_t panel_rows = 64) {
    static_assert((std::is_convertible_v<C, T> && ...));
    request.Validate(frames);
    const auto shape = request.Shape();
    const auto limit = as<std::size_t>(std::numeric_limits<int>::max());
    ArrayRequire(panel_rows > 0 && panel_rows <= limit,
                 ArrayErrorCode::kBounds);
    TensorMemoryPlan<T, 8> memory;
    std::array<std::size_t, 4> dimensions{};
    std::size_t max_ao = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      dimensions[i] = frames[i].dimension;
      ArrayRequire(dimensions[i] <= limit && shape[i] <= limit,
                   ArrayErrorCode::kOverflow);
      memory.Add(std::array{dimensions[i], shape[i]});
      max_ao = std::max(max_ao, dimensions[i]);
    }
    std::array<std::size_t, 2> capacity{};
    const bool empty =
        ArrayProduct(dimensions) == 0 || ArrayProduct(shape) == 0;
    if (!empty) {
      for (std::size_t step = 0; step < 3; ++step) {
        std::rotate(dimensions.begin(), dimensions.begin() + 1,
                    dimensions.end());
        dimensions[3] = shape[step];
        capacity[step % 2] =
            std::max(capacity[step % 2], ArrayProduct(dimensions));
      }
    }
    memory.Add(std::array{capacity[0]});
    memory.Add(std::array{capacity[1]});
    memory.Add(std::array{empty ? 0UZ : panel_rows, max_ao});
    memory.Add(std::array{empty ? 0UZ : panel_rows, shape[3]});
    return memory;
  }
  template <AO2MOScalar... C>
  AO2MODenseWorkspace(const std::array<AOFrame, 4>& frames,
                      const AO2MORequest<C...>& request, Allocator allocator,
                      std::size_t byte_limit, std::size_t panel_rows = 64)
      : shape_(request.Shape()),
        frames_(frames),
        panel_rows_(panel_rows),
        memory_(Query(frames, request, panel_rows)) {
    ArrayRequire(Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
    for (std::size_t i = 0; i < 4; ++i) {
      ao_shape_[i] = frames[i].dimension;
    }
    // Every used element is assigned before reading, including beta=0 GEMMs.
    auto storage = Buffer<T>::CreateForOverwrite(
        allocator, memory_.elements,
        *std::max_element(memory_.alignments.begin(),
                          memory_.alignments.end()));
    if (!storage) {
      throw std::bad_alloc();
    }
    values_ = std::move(storage).Value();
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (Pack(i, std::get<i>(request.coefficients)), ...);
    }(std::make_index_sequence<4>{});
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), memory_.Bytes());
  }
  const std::array<std::size_t, 4>& Shape() const {
    return shape_;
  }

  // Source axes attest the frames used at preparation; source values are not
  // cached. Separate workspaces are required for concurrent calls. Backend
  // failure may leave output partially written; preflight errors do not.
  template <AO2MOScalar A>
  void ExecuteInto(NDArray<const A, 4> source, NDArray<T, 4> output,
                   const EinsumExecutionPolicy& execution = {}) {
    CheckExecution(source, output, execution);
    ExecuteChecked(source, output, execution);
  }

  // Read current coefficients on every call. No address/version-based numeric
  // cache: the caller still advances revisions and retains the borrowed data.
  template <AO2MOScalar A, AO2MOScalar... C>
  void ExecuteInto(NDArray<const A, 4> source,
                   const AO2MORequest<C...>& request, NDArray<T, 4> output,
                   const EinsumExecutionPolicy& execution = {}) {
    static_assert((std::is_convertible_v<C, T> && ...));
    CheckExecution(source, output, execution);
    CheckCurrentRequest(request, output);
    PackRequest(request);
    ExecuteChecked(source, output, execution);
  }

  // Scalar GHF spin sum, in (alpha,alpha), (alpha,beta), (beta,alpha),
  // (beta,beta) order. One prepared numerical workspace and one caller panel
  // are reused; no 2n-AO integral tensor or implicit allocation is introduced.
  void ExecuteInto(NDArray<const double, 4> source,
                   const std::array<AO2MORequest<T, T, T, T>, 2>& components,
                   NDArray<T, 4> output, std::span<T> panel,
                   const EinsumExecutionPolicy& execution = {}) {
    CheckExecution(source, output, execution);
    for (const auto& frame : frames_) {
      ArrayRequire(frame == frames_[0], ArrayErrorCode::kLayout);
    }
    const auto channels = ScalarSpinAO2MOChannels(frames_[0], components);
    ArrayCheckScratch(std::span(&components, 1), output);
    const auto panel_bytes = ArrayMultiply(panel.size(), sizeof(T));
    ArrayCheckScratch(panel, source, output);
    ArrayRequire(
        !ArrayRangesOverlap(&components, sizeof(components),
                            values_.Span().data(),
                            values_.Span().size_bytes()) &&
            !ArrayRangesOverlap(&components, sizeof(components), panel.data(),
                                panel_bytes) &&
            !ArrayRangesOverlap(panel.data(), panel_bytes,
                                values_.Span().data(),
                                values_.Span().size_bytes()) &&
            !ArrayRangesOverlap(panel.data(), panel_bytes, this, sizeof(*this)),
        ArrayErrorCode::kAliasing);
    for (const auto& request : components) {
      CheckCurrentRequest(request, output);
    }
    if (output.Size() == 0 || source.Size() == 0) {
      FillInto(output, T{});
      return;
    }
    ArrayRequire(panel.size() >= output.Size(), ArrayErrorCode::kWorkspace);
    const NDArray<T, 4> temporary(panel.first(output.Size()), shape_);
    CheckExecution(source, temporary, execution);
    for (const auto& request : components) {
      CheckCurrentRequest<false>(request, temporary);
    }
    FillInto(output, T{});
    const bool contiguous = output.IsContiguous();
    for (const auto& request : channels) {
      PackRequest(request);
      ExecuteChecked(source, temporary, execution);
      if (contiguous) {
        // Injectivity and every alias were already checked for both buffers.
        for (std::size_t i = 0; i < output.Size(); ++i) {
          output.data()[i] += panel[i];
        }
      } else {
        CopyInto(temporary.AsConst(), output, T{1}, T{1});
      }
    }
  }

 private:
  // A secondary destination needs only its own aliases checked: the same
  // immutable request and workspace have already passed complete validation.
  template <bool validate = true, AO2MOScalar... C>
  void CheckCurrentRequest(const AO2MORequest<C...>& request,
                           NDArray<T, 4> output) const {
    if constexpr (validate) {
      request.Validate(frames_);
      ArrayRequire(request.Shape() == shape_, ArrayErrorCode::kShape);
    }
    ArrayCheckScratch(std::span(&request, 1), output);
    ArrayRequire(
        !ArrayRangesOverlap(&request, sizeof(request), values_.Span().data(),
                            values_.Span().size_bytes()),
        ArrayErrorCode::kAliasing);
    std::apply(
        [&](const auto&... slot) {
          const auto check = [&](const auto& selection) {
            // CheckExecution already proved output's injective layout.
            ArrayRequire(!output.Overlaps(selection.coefficients),
                         ArrayErrorCode::kAliasing);
            ArrayCheckScratch(selection.columns, output);
            if constexpr (validate) {
              ArrayRequire(!ArrayRangesOverlap(selection.columns.data(),
                                               selection.columns.size_bytes(),
                                               values_.Span().data(),
                                               values_.Span().size_bytes()),
                           ArrayErrorCode::kAliasing);
              ArrayCheckScratch(values_.Span(), selection.coefficients);
            }
          };
          (check(slot), ...);
          // Validate every slot before replacing any prepared numerical pack.
          if constexpr (validate) {
            (slot.ValidateValues(), ...);
          }
        },
        request.coefficients);
  }
  template <AO2MOScalar... C>
  void PackRequest(const AO2MORequest<C...>& request) {
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (Pack(i, std::get<i>(request.coefficients)), ...);
    }(std::make_index_sequence<4>{});
  }
  template <AO2MOScalar A>
  void CheckExecution(NDArray<const A, 4> source, NDArray<T, 4> output,
                      const EinsumExecutionPolicy& execution) const {
    static_assert(std::is_convertible_v<A, T>);
    ArrayRequire(std::equal(source.shape().begin(), source.shape().end(),
                            ao_shape_.begin()) &&
                     std::equal(output.shape().begin(), output.shape().end(),
                                shape_.begin()) &&
                     !output.IsConjugated(),
                 ArrayErrorCode::kShape);
    ArrayRequire(execution.max_threads > 0, ArrayErrorCode::kThread);
    ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution.blas),
                 ArrayErrorCode::kBackend);
    ArrayCheckOutput(output, source);
    ArrayCheckScratch(values_.Span(), source, output);
    ArrayCheckScratch(std::span(this, 1), source, output);
  }

  template <AO2MOScalar A>
  void ExecuteChecked(NDArray<const A, 4> source, NDArray<T, 4> output,
                      const EinsumExecutionPolicy& execution) {
    if (output.Size() == 0) {
      return;
    }
    if (source.Size() == 0) {
      FillInto(output, T{});
      return;
    }
    auto dimensions = ao_shape_;
    std::span<const T> previous;
    for (std::size_t step = 0; step < 4; ++step) {
      const auto n = dimensions[0];
      const auto rows = ArrayProduct(std::span(dimensions).subspan(1));
      const auto width = shape_[step];
      auto packed = memory_.Bind(values_.Span(), 6);
      auto projected = memory_.Bind(values_.Span(), 7);
      const NDArray<const T, 2> coefficient(memory_.Bind(values_.Span(), step),
                                            {n, width});
      auto next = step == 3 ? std::span<T>{}
                            : memory_.Bind(values_.Span(), 4 + step % 2);
      constexpr auto limit = as<std::size_t>(std::numeric_limits<int>::max());
      const bool mixed = step == 0 && !std::is_same_v<A, T>;
      // The rotated tensor is a transposed matrix view. Keep one large GEMM
      // when BLAS can consume it directly; panel packing handles other layouts.
      if (rows <= limit && (!mixed || width <= limit / 2) &&
          (step != 0 || source.IsContiguous()) &&
          (step != 3 || output.IsContiguous())) {
        const auto target =
            step == 3 ? output.Storage().subspan(output.Origin(), output.Size())
                      : next;
        const NDArray<T, 2> result(target, {rows, width});
        const std::array<std::ptrdiff_t, 2> strides{1,
                                                    as<std::ptrdiff_t>(rows)};
        if (step == 0) {
          const NDArray<const A, 2> matrix(source.Storage(), {rows, n}, strides,
                                           source.Origin(),
                                           source.IsConjugated());
          MatmulInto(execution, matrix, coefficient, result);
        } else {
          const NDArray<const T, 2> matrix(previous, {rows, n}, strides);
          MatmulInto(execution, matrix, coefficient, result);
        }
      } else {
        for (std::size_t begin = 0; begin < rows;) {
          const auto count = std::min(panel_rows_, rows - begin);
          for (std::size_t k = 0; k < n; ++k) {
            for (std::size_t row = 0; row < count; ++row) {
              const auto index = k * rows + begin + row;
              packed[row * n + k] =
                  step == 0 ? T(source.Read(source.LinearOffset(index)))
                            : previous[index];
            }
          }
          const NDArray<const T, 2> matrix(packed.first(count * n), {count, n});
          const auto target = step == 3
                                  ? projected.first(count * width)
                                  : next.subspan(begin * width, count * width);
          const NDArray<T, 2> result(target, {count, width});
          MatmulInto(execution, matrix, coefficient, result);
          if (step == 3) {
            for (std::size_t i = 0; i < count * width; ++i) {
              output.data()[output.LinearOffset(begin * width + i)] =
                  projected[i];
            }
          }
          begin += count;
        }
      }
      previous = next;
      std::rotate(dimensions.begin(), dimensions.begin() + 1, dimensions.end());
      dimensions[3] = width;
    }
  }

  template <AO2MOScalar C>
  void Pack(std::size_t slot, const AO2MOSelection<C>& source) {
    auto target = memory_.Bind(values_.Span(), slot);
    for (std::size_t i = 0; i < ao_shape_[slot]; ++i) {
      for (std::size_t j = 0; j < shape_[slot]; ++j) {
        const auto value = source.coefficients.Read(
            source.coefficients.Offset(std::array{i, source.columns[j]}));
        ArrayRequire(
            std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
            ArrayErrorCode::kNumeric);
        target[i * shape_[slot] + j] =
            slot % 2 == 0 ? T(ArrayConjugate(value)) : T(value);
      }
    }
  }
  std::array<std::size_t, 4> ao_shape_{}, shape_{};
  std::array<AOFrame, 4> frames_;
  std::size_t panel_rows_;
  TensorMemoryPlan<T, 8> memory_;
  Buffer<T> values_;
};

// Incore real s4 source, two bounded contractions per row batch. Metadata and
// thread policy are frozen at preparation; source values are read anew on each
// call. The two AO pair spaces may differ. Source/output remain caller-owned.
class AO2MORealPackedWorkspace {
 public:
  using Source = AO2MOArraySource<double, AO2MOPacking::kS4>;
  using Request = AO2MORequest<double, double, double, double>;

  AO2MORealPackedWorkspace(const Source& source, const Request& request,
                           Allocator allocator, std::size_t byte_limit,
                           std::size_t rows = 32,
                           const EinsumExecutionPolicy& execution = {})
      : budget_(allocator, Capacity(byte_limit)),
        frames_(source.Frames()),
        shape_(request.Shape()) {
    request.Validate(frames_);
    ArrayRequire(rows > 0, ArrayErrorCode::kBounds);
    ArrayRequire(execution.max_threads > 0, ArrayErrorCode::kThread);
    ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution.blas),
                 ArrayErrorCode::kBackend);
    const auto n = frames_[0].dimension, k = frames_[2].dimension;
    const auto pairs = PairCount(k, PairKind::kSymmetric);
    const bool active = n != 0 && k != 0 && ArrayProduct(shape_) != 0;
    const auto bra = active ? ArrayMultiply(shape_[0], shape_[1]) : 0;
    rows_ = std::min(rows, std::max({pairs, bra, 1UZ}));
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (memory_.Add(std::array{frames_[i].dimension, shape_[i]}), ...);
    }(std::make_index_sequence<4>{});
    const auto largest = std::max(n, k);
    memory_.Add(std::array{active ? rows_ : 0UZ, largest, largest});
    const auto padded =
        active ? ArrayMultiply(pairs / rows_ + (pairs % rows_ != 0), rows_) : 0;
    memory_.Add(std::array{padded, bra});
    memory_.Add(std::array{active && bra % rows_ != 0 ? rows_ : 0UZ, shape_[2],
                           shape_[3]});
    ArrayRequire(memory_.Bytes() <= budget_.AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    values_ = Allocate(memory_.elements);
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      (std::get<i>(request.coefficients)
           .PackInto(NDArray<double, 2>(memory_.Bind(values_.Span(), i),
                                        {frames_[i].dimension, shape_[i]})),
       ...);
    }(std::make_index_sequence<4>{});
    if (!active) {
      return;
    }
    const auto prepare = [&](auto& plan, std::size_t slot) {
      const auto width = frames_[slot].dimension;
      const NDArray<const double, 3> panel(memory_.Bind(values_.Span(), 4),
                                           {width, width, rows_});
      const auto a = Coefficient(slot), b = Coefficient(slot + 1);
      const std::array<EinsumPlan<double>::Input, 3> inputs{
          panel.AsDynamic(), a.AsDynamic(), b.AsDynamic()};
      const std::array<std::ptrdiff_t, 3> strides{
          ArrayStrideProduct(as<std::ptrdiff_t>(shape_[slot]),
                             as<std::ptrdiff_t>(shape_[slot + 1])),
          as<std::ptrdiff_t>(shape_[slot + 1]), 1};
      plan.emplace(budget_.GetAllocator(), "ijb,ip,jq->bpq", inputs,
                   budget_.AvailableBytes(), EinsumOptimize::kAuto, execution,
                   std::span<const std::ptrdiff_t>(strides));
    };
    prepare(first_, 0);
    if (n != k || shape_[0] != shape_[2] || shape_[1] != shape_[3]) {
      prepare(second_, 2);
    }
    const auto& second = second_ ? *second_ : *first_;
    scratch_ = Allocate(
        std::max(first_->WorkspaceElements(), second.WorkspaceElements()));
    // Preserve the single-panel admission threshold. Independent rows
    // can share the plans and half transform, but never overwrite scratch.
    if (execution.AllowsOuter() && execution.max_threads > 1 && rows_ >= 8 &&
        largest >= 32) {
      const auto lane = ArraySizeAdd(memory_.counts[4], scratch_.Size());
      const auto blocks = std::max(padded / rows_, bra / rows_);
      const auto team = TaskTeamPlan::Prepare(
          blocks, execution.max_threads,
          1 + budget_.AvailableBytes() / sizeof(double) / lane, 0, 0);
      if (team.outer_workers > 1) {
        auto extra = Buffer<double>::CreateForOverwrite(
            budget_.GetAllocator(),
            ArrayMultiply(as<std::size_t>(team.outer_workers - 1), lane));
        if (extra) {
          extra_ = std::move(extra).Value();
          workers_ = team.outer_workers;
        }
      }
    }
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().live_bytes);
  }
  const auto& Shape() const {
    return shape_;
  }
  void ExecuteInto(const Source& source, NDArray<double, 4> output) {
    ExecuteWithHalfInto(source, output, [](auto, auto compute) { compute(); });
  }

  // The callback borrows [AO pair, p, q] for its duration. It must either
  // invoke compute() or fill the entire half transform from equivalent
  // integrals and coefficient columns. No numerical cache survives the call.
  template <class Prepare>
  void ExecuteWithHalfInto(const Source& source, NDArray<double, 4> output,
                           Prepare&& prepare) {
    const auto payload = source.Payload();
    ArrayRequire(source.Frames() == frames_, ArrayErrorCode::kLayout);
    ArrayRequire(payload.IsContiguous() && output.IsContiguous() &&
                     !output.IsConjugated() &&
                     std::ranges::equal(output.shape(), shape_),
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output, payload);
    ArrayCheckScratch(values_.Span(), payload, output);
    ArrayCheckScratch(scratch_.Span(), payload, output);
    ArrayCheckScratch(extra_.Span(), payload, output);
    ArrayCheckScratch(std::span(this, 1), payload, output);
    if (output.Size() == 0) {
      return;
    }
    const auto n = frames_[0].dimension, k = frames_[2].dimension;
    if (n == 0 || k == 0) {
      FillInto(output, 0.);
      return;
    }
    const auto pairs = PairCount(k, PairKind::kSymmetric),
               bra = shape_[0] * shape_[1];
    auto half = memory_.Bind(values_.Span(), 5);
    const auto pass = [&](const auto& plan, std::size_t slot, const double* src,
                          std::size_t width, std::size_t columns,
                          std::size_t total, std::span<double> dst,
                          std::size_t origin) {
      const auto stride = shape_[slot] * shape_[slot + 1];
      const auto panel = memory_.Bind(values_.Span(), 4);
      // Dynamic views borrow the fixed-rank metadata for the entire team.
      const auto x = Coefficient(slot), y = Coefficient(slot + 1);
      ForEachWorker(workers_, [&](int id, int team) {
        auto area = panel, scratch = scratch_.Span();
        if (id) {
          const auto lane = panel.size() + scratch.size();
          auto space =
              extra_.Span().subspan(as<std::size_t>(id - 1) * lane, lane);
          area = space.first(panel.size());
          scratch = space.subspan(panel.size());
        }
        const NDArray<const double, 3> block(area, {width, width, rows_});
        const std::array<EinsumPlan<double>::Input, 3> inputs{
            block.AsDynamic(), x.AsDynamic(), y.AsDynamic()};
        for (auto begin = as<std::size_t>(id) * rows_; begin < total;
             begin += as<std::size_t>(team) * rows_) {
          const auto count = std::min(rows_, total - begin);
          Load(src, width, columns, begin, count,
               area.first(width * width * rows_));
          // The half transform has padded rows. Only the unique final output
          // tail needs staging, so the workers share that slot.
          const bool tail = slot != 0 && count != rows_;
          const NDArray<double, 3> dest(
              tail ? memory_.Bind(values_.Span(), 6) : dst,
              {rows_, shape_[slot], shape_[slot + 1]},
              {as<std::ptrdiff_t>(stride), as<std::ptrdiff_t>(shape_[slot + 1]),
               1},
              tail ? 0 : origin + begin * stride);
          plan.Execute(inputs, dest.AsDynamic(), scratch);
          if (tail) {
            std::copy_n(dest.data(), count * stride,
                        dst.data() + origin + begin * stride);
          }
        }
      });
    };
    prepare(NDArray<double, 3>(half, {pairs, shape_[0], shape_[1]}), [&] {
      pass(*first_, 0, payload.data(), n, pairs, pairs, half, 0);
    });
    pass(second_ ? *second_ : *first_, 2, half.data(), k, bra, bra,
         output.Storage(), output.Origin());
  }

 private:
  static std::size_t Capacity(std::size_t bytes) {
    ArrayRequire(bytes >= sizeof(AO2MORealPackedWorkspace),
                 ArrayErrorCode::kWorkspace);
    return bytes - sizeof(AO2MORealPackedWorkspace);
  }
  Buffer<double> Allocate(std::size_t elements) {
    auto value =
        Buffer<double>::CreateForOverwrite(budget_.GetAllocator(), elements);
    if (!value) {
      throw std::bad_alloc();
    }
    return std::move(value).Value();
  }
  NDArray<const double, 2> Coefficient(std::size_t slot) {
    return {memory_.Bind(values_.Span(), slot),
            {frames_[slot].dimension, shape_[slot]}};
  }
  void Load(const double* source, std::size_t n, std::size_t columns,
            std::size_t begin, std::size_t count,
            std::span<double> panel) const {
    if (count != rows_) {
      std::fill(panel.begin(), panel.end(), 0.);
    }
    std::size_t pair = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j <= i; ++j, ++pair) {
        std::copy_n(source + pair * columns + begin, count,
                    panel.data() + (i * n + j) * rows_);
        if (i != j) {
          std::copy_n(source + pair * columns + begin, count,
                      panel.data() + (j * n + i) * rows_);
        }
      }
    }
  }
  BudgetAllocator<> budget_;
  std::array<AOFrame, 4> frames_;
  std::array<std::size_t, 4> shape_;
  std::size_t rows_ = 1;
  TensorMemoryPlan<double, 7> memory_;
  Buffer<double> values_;
  std::optional<EinsumPlan<double>> first_, second_;
  int workers_ = 1;
  Buffer<double> scratch_, extra_;
};

// Two single-index contractions: H[row,k,l] -> G[row,r,s]. The reader supplies
// complete logical rectangles, including any packed-pair decoding. No I/O or
// MPI lives here; callbacks may not retain borrowed panels or alias workspace.
template <AO2MOScalar T, std::size_t spins = 1>
  requires(spins == 1 || spins == 2)
class AO2MOPairWorkspace {
 public:
  template <AO2MOScalar C3, AO2MOScalar C4>
  static TensorMemoryPlan<T, 5> Query(const AO2MOSelection<C3>& c3,
                                      const AO2MOSelection<C4>& c4,
                                      std::size_t tile = 32,
                                      std::size_t row_batch = 1)
    requires(spins == 1)
  {
    return Query(std::array{c3}, std::array{c4}, tile, row_batch);
  }
  template <AO2MOScalar C3, AO2MOScalar C4>
  static TensorMemoryPlan<T, 5> Query(
      const std::array<AO2MOSelection<C3>, spins>& left,
      const std::array<AO2MOSelection<C4>, spins>& right, std::size_t tile = 32,
      std::size_t row_batch = 1) {
    static_assert(std::is_convertible_v<C3, T> && std::is_convertible_v<C4, T>);
    const auto& c3 = left[0];
    const auto& c4 = right[0];
    for (std::size_t spin = 0; spin < spins; ++spin) {
      left[spin].Validate(c3.frame);
      right[spin].Validate(c4.frame);
      ArrayRequire(left[spin].columns.size() == c3.columns.size() &&
                       right[spin].columns.size() == c4.columns.size(),
                   ArrayErrorCode::kShape);
    }
    const auto limit = as<std::size_t>(std::numeric_limits<int>::max());
    ArrayRequire(tile > 0 && tile <= limit && row_batch > 0,
                 ArrayErrorCode::kBounds);
    ArrayRequire(ArrayMultiply(tile, row_batch) <= limit &&
                     ArrayProduct(std::array{spins, c4.frame.dimension,
                                             row_batch}) <= limit,
                 ArrayErrorCode::kOverflow);
    for (const auto n : {c3.frame.dimension, c4.frame.dimension,
                         c3.columns.size(), c4.columns.size()}) {
      ArrayRequire(n <= limit, ArrayErrorCode::kOverflow);
    }
    TensorMemoryPlan<T, 5> memory;
    memory.Add(std::array{spins, c3.frame.dimension, c3.columns.size()});
    memory.Add(std::array{spins, c4.frame.dimension, c4.columns.size()});
    memory.Add(std::array{tile, tile, row_batch});
    memory.Add(std::array{std::min(tile, c3.columns.size()), spins,
                          c4.frame.dimension, row_batch});
    memory.Add(std::array{tile, tile, row_batch});
    return memory;
  }
  template <AO2MOScalar C3, AO2MOScalar C4>
  AO2MOPairWorkspace(const AO2MOSelection<C3>& c3, const AO2MOSelection<C4>& c4,
                     Allocator allocator, std::size_t byte_limit,
                     std::size_t tile = 32, std::size_t row_batch = 1)
    requires(spins == 1)
      : AO2MOPairWorkspace(std::array{c3}, std::array{c4}, allocator,
                           byte_limit, tile, row_batch) {}
  template <AO2MOScalar C3, AO2MOScalar C4>
  AO2MOPairWorkspace(const std::array<AO2MOSelection<C3>, spins>& c3,
                     const std::array<AO2MOSelection<C4>, spins>& c4,
                     Allocator allocator, std::size_t byte_limit,
                     std::size_t tile = 32, std::size_t row_batch = 1)
      : shape_{c3[0].frame.dimension, c4[0].frame.dimension,
               c3[0].columns.size(), c4[0].columns.size()},
        tile_(tile),
        row_batch_(row_batch),
        memory_(Query(c3, c4, tile, row_batch)) {
    ArrayRequire(Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
    auto storage = memory_.Allocate(allocator);
    if (!storage) {
      throw std::bad_alloc();
    }
    values_ = std::move(storage).Value();
    const auto pack = [&](std::size_t slot, std::size_t spin,
                          const auto& source) {
      auto target = memory_.Bind(values_.Span(), slot);
      const auto size = source.frame.dimension * source.columns.size();
      for (std::size_t i = 0; i < source.frame.dimension; ++i) {
        for (std::size_t j = 0; j < source.columns.size(); ++j) {
          const auto value = source.coefficients.Read(
              source.coefficients.Offset(std::array{i, source.columns[j]}));
          ArrayRequire(std::isfinite(std::real(value)) &&
                           std::isfinite(std::imag(value)),
                       ArrayErrorCode::kNumeric);
          target[spin * size + i * source.columns.size() + j] =
              slot == 0 ? T(ArrayConjugate(value)) : T(value);
        }
      }
    };
    for (std::size_t spin = 0; spin < spins; ++spin) {
      pack(0, spin, c3[spin]);
      pack(1, spin, c4[spin]);
    }
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), memory_.Bytes());
  }
  const std::array<std::size_t, 4>& Shape() const noexcept {
    return shape_;
  }
  // Prepared C is a snapshot. Caller attests H's remaining AO identities and
  // completes source/sink admission before execution. Failure invalidates
  // output. Returns logical source elements read, including rereads for each r
  // tile.
  template <class Read, class Write>
  std::size_t Execute(std::size_t rows, Read&& read, Write&& write,
                      const EinsumExecutionPolicy& execution = {}) {
    const auto reads = Validate(rows, execution);
    const auto [nk, nl, nr, ns] = shape_;
    if (rows == 0 || nr == 0 || ns == 0) {
      return 0;
    }
    if (row_batch_ > 1 || spins > 1) {
      ExecuteBatched(rows, read, write, execution);
      return reads;
    }
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t r = 0; r < nr; r += tile_) {
        const auto rn = std::min(tile_, nr - r);
        NDArray<T, 2> quarter(memory_.Bind(values_.Span(), 3), {rn, nl});
        if (nk == 0) {
          FillInto(quarter, T{});
        }
        for (std::size_t l = 0; l < nl; l += tile_) {
          const auto ln = std::min(tile_, nl - l);
          NDArray<T, 2> partial(quarter.Storage(), {rn, ln},
                                {as<std::ptrdiff_t>(nl), 1}, l);
          for (std::size_t k = 0; k < nk; k += tile_) {
            const auto kn = std::min(tile_, nk - k);
            NDArray<T, 2> panel(memory_.Bind(values_.Span(), 2), {kn, ln});
            read(row, k, l, panel);
            const NDArray<const T, 2> left(
                memory_.Bind(values_.Span(), 0), {rn, kn},
                {1, as<std::ptrdiff_t>(nr)}, k * nr + r);
            MatmulInto(execution, left, panel, partial, {}, T{1},
                       k == 0 ? T{} : T{1});
          }
        }
        for (std::size_t s = 0; s < ns; s += tile_) {
          const auto sn = std::min(tile_, ns - s);
          NDArray<T, 2> output(memory_.Bind(values_.Span(), 4), {rn, sn});
          if (nl == 0) {
            FillInto(output, T{});
          } else {
            const NDArray<const T, 2> right(memory_.Bind(values_.Span(), 1),
                                            {nl, sn},
                                            {as<std::ptrdiff_t>(ns), 1}, s);
            MatmulInto(execution, quarter, right, output);
          }
          write(row, r, s, output.AsConst());
        }
      }
    }
    return reads;
  }

  // Explicit batch sink receives (first_row,r,s,[batch,r_width,s_width]).
  // The row-major readonly block is borrowed until the sink returns.
  template <class Read, class Write>
  std::size_t ExecuteBatches(std::size_t rows, Read&& read, Write&& write,
                             const EinsumExecutionPolicy& execution = {}) {
    const auto reads = Validate(rows, execution);
    if (rows == 0 || shape_[2] == 0 || shape_[3] == 0) {
      return 0;
    }
    ExecuteBatched<true>(rows, read, write, execution);
    return reads;
  }

 private:
  std::size_t Validate(std::size_t rows,
                       const EinsumExecutionPolicy& execution) const {
    ArrayRequire(execution.max_threads > 0, ArrayErrorCode::kThread);
    ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution.blas),
                 ArrayErrorCode::kBackend);
    const auto [nk, nl, nr, ns] = shape_;
    (void)ArrayMultiply(ArrayMultiply(ArrayMultiply(rows, nr), ns), sizeof(T));
    return ArrayProduct(
        std::array{rows, nk, nl, nr / tile_ + (nr % tile_ != 0)});
  }
  // Interleave rows in the last axis, so the first contraction spans the
  // whole ket panel. The second GEMM uses ordinary transpose, never adjoint.
  template <bool batch_sink = false, class Read, class Write>
  void ExecuteBatched(std::size_t rows, Read&& read, Write&& write,
                      const EinsumExecutionPolicy& execution) {
    const auto [nk, nl, nr, ns] = shape_;
    std::array<std::span<T>, 5> buffers;
    for (std::size_t i = 0; i < buffers.size(); ++i) {
      buffers[i] = memory_.Bind(values_.Span(), i);
    }
    for (std::size_t row = 0; row < rows; row += row_batch_) {
      const auto batch = std::min(row_batch_, rows - row);
      const auto batch_stride = as<std::ptrdiff_t>(batch);
      for (std::size_t r = 0; r < nr; r += tile_) {
        const auto rn = std::min(tile_, nr - r);
        const NDArray<T, 2> quarter(buffers[3], {rn, spins * nl * batch});
        if (nk == 0) {
          FillInto(quarter, T{});
        }
        for (std::size_t l = 0; l < nl; l += tile_) {
          const auto ln = std::min(tile_, nl - l);
          std::array<NDArray<T, 2>, spins> partials;
          for (std::size_t spin = 0; spin < spins; ++spin) {
            partials[spin] =
                NDArray<T, 2>(buffers[3], {rn, ln * batch},
                              {as<std::ptrdiff_t>(spins * nl * batch), 1},
                              spin * nl * batch + l * batch);
          }
          for (std::size_t k = 0; k < nk; k += tile_) {
            const auto kn = std::min(tile_, nk - k);
            const NDArray<T, 2> panel(buffers[2], {kn, ln * batch});
            for (std::size_t b = 0; b < batch; ++b) {
              read(row + b, k, l,
                   NDArray<T, 2>(buffers[2], {kn, ln},
                                 {as<std::ptrdiff_t>(ln * batch), batch_stride},
                                 b));
            }
            for (std::size_t spin = 0; spin < spins; ++spin) {
              const NDArray<const T, 2> left(buffers[0], {rn, kn},
                                             {1, as<std::ptrdiff_t>(nr)},
                                             spin * nk * nr + k * nr + r);
              MatmulInto(execution, left, panel, partials[spin], {}, T{1},
                         k == 0 ? T{} : T{1});
            }
          }
        }
        for (std::size_t s = 0; s < ns; s += tile_) {
          const auto sn = std::min(tile_, ns - s);
          const NDArray<T, 2> output(buffers[4], {rn, sn * batch});
          if (nl == 0) {
            FillInto(output, T{});
          } else {
            const NDArray<const T, 2> left(buffers[1], {sn, spins * nl},
                                           {1, as<std::ptrdiff_t>(ns)}, s);
            for (std::size_t i = 0; i < rn; ++i) {
              const NDArray<const T, 2> right(buffers[3], {spins * nl, batch},
                                              {batch_stride, 1},
                                              i * spins * nl * batch);
              const NDArray<T, 2> target(buffers[4], {sn, batch},
                                         {batch_stride, 1}, i * sn * batch);
              MatmulInto(execution, left, right, target);
            }
          }
          if constexpr (batch_sink) {
            // The input panel is dead here; reuse it for contiguous I/O
            // batches.
            const NDArray<const T, 3> interleaved(
                buffers[4], {batch, rn, sn},
                {1, as<std::ptrdiff_t>(sn * batch), batch_stride});
            const NDArray<T, 3> contiguous(buffers[2], {batch, rn, sn});
            CopyInto(interleaved, contiguous);
            write(row, r, s, contiguous.AsConst());
          } else {
            for (std::size_t b = 0; b < batch; ++b) {
              write(row + b, r, s,
                    NDArray<const T, 2>(
                        buffers[4], {rn, sn},
                        {as<std::ptrdiff_t>(sn * batch), batch_stride}, b));
            }
          }
        }
      }
    }
  }
  std::array<std::size_t, 4> shape_;
  std::size_t tile_, row_batch_;
  TensorMemoryPlan<T, 5> memory_;
  Buffer<T> values_;
};

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_KERNELS_HPP
