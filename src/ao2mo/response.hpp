#ifndef AUTOQC_AO2MO_RESPONSE_HPP
#define AUTOQC_AO2MO_RESPONSE_HPP

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "ao2mo/kernels.hpp"
#include "utils/autodiff.hpp"
#include "utils/symmetry.hpp"

namespace autoqc {

template <AO2MOScalar T>
TensorMemoryPlan<T, 3> AO2MOSymmetricKetVjpWorkspace(std::size_t nao,
                                                     std::size_t nr,
                                                     std::size_t ns) {
  constexpr auto limit = std::numeric_limits<int>::max();
  ArrayRequire(std::max({nao, nr, ns}) <= static_cast<std::size_t>(limit),
               ArrayErrorCode::kOverflow);
  TensorMemoryPlan<T, 3> memory;
  if (nao != 0 && nr != 0 && ns != 0) {
    memory.Add(std::array{nao, nao});
    memory.Add(std::array{nr, nao});
    memory.Add(std::array{nr, nao});
  }
  return memory;
}

// Row-local pullback of g = left^H * half * right. Coefficients are selected
// row-major MO columns in ordinary (unconjugated) storage. Each half row
// contains the lower triangle of a symmetric, possibly complex AO matrix.
// All outputs accumulate, with both orientations contributing to each
// off-diagonal AO pair. One row of numerical scratch is reused across owners.
template <AO2MOScalar S, AO2MOScalar T>
void AO2MOSymmetricKetVjpInto(
    NDArray<const S, 2> half, NDArray<const T, 2> left,
    NDArray<const T, 2> right, NDArray<const T, 3> seed,
    NDArray<S, 2> half_adjoint, NDArray<T, 2> left_adjoint,
    NDArray<T, 2> right_adjoint, std::span<T> workspace,
    const EinsumExecutionPolicy& execution = {}) {
  static_assert(std::is_convertible_v<S, T>);
  const auto n = left.shape()[0], nr = left.shape()[1], ns = right.shape()[1];
  const auto rows = half.shape()[0];
  const auto pairs = PairCount(n, PairKind::kSymmetric);
  ArrayRequire(right.shape()[0] == n && half.shape()[1] == pairs &&
                   std::ranges::equal(seed.shape(), std::array{rows, nr, ns}) &&
                   (half_adjoint.Size() == 0 ||
                    std::ranges::equal(half_adjoint.shape(), half.shape())) &&
                   std::ranges::equal(left_adjoint.shape(), left.shape()) &&
                   std::ranges::equal(right_adjoint.shape(), right.shape()),
               ArrayErrorCode::kShape);
  const auto matrix = [](const auto& view) {
    return view.IsContiguous() && !view.IsConjugated();
  };
  ArrayRequire(matrix(left) && matrix(right) && matrix(seed) &&
                   matrix(left_adjoint) && matrix(right_adjoint) &&
                   !half_adjoint.IsConjugated(),
               ArrayErrorCode::kLayout);
  ArrayCheckOutput(half_adjoint, half, left, right, seed, left_adjoint,
                   right_adjoint);
  ArrayCheckOutput(left_adjoint, half, left, right, seed, right_adjoint);
  ArrayCheckOutput(right_adjoint, half, left, right, seed);
  ArrayCheckScratch(workspace, half, left, right, seed, half_adjoint,
                    left_adjoint, right_adjoint);
  if (!rows || !n || !nr || !ns) {
    return;
  }
  const auto memory = AO2MOSymmetricKetVjpWorkspace<T>(n, nr, ns);
  ArrayRequire(workspace.size() >= memory.elements, ArrayErrorCode::kWorkspace);
  const NDArray<T, 2> h(memory.Bind(workspace, 0), {n, n});
  const NDArray<T, 2> q(memory.Bind(workspace, 1), {nr, n});
  const NDArray<T, 2> dq(memory.Bind(workspace, 2), {nr, n});
  const auto row_size = nr * ns;
  for (std::size_t row = 0; row < rows; ++row) {
    std::size_t pair = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const auto value = half.At({row, pair++});
        h.At({i, j}) = h.At({j, i}) = value;
      }
    }
    const NDArray<const T, 2> dg(
        std::span(seed.data() + row * row_size, row_size), {nr, ns});
    MatmulInto(execution, left.Adjoint(), h.AsConst(), q);
    MatmulInto(execution, q.Adjoint(), dg, right_adjoint, {}, T{1}, T{1});
    MatmulInto(execution, dg, right.Adjoint(), dq);
    MatmulInto(execution, h.AsConst(), dq.Adjoint(), left_adjoint, {}, T{1},
               T{1});
    if (half_adjoint.Size() == 0) {
      continue;
    }
    MatmulInto(execution, left, dq.AsConst(), h);
    const auto add = [&](std::size_t index, T value) {
      if constexpr (std::same_as<S, T>) {
        half_adjoint.At({row, index}) += value;
      } else {
        half_adjoint.At({row, index}) += std::real(value);
      }
    };
    pair = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        add(pair++, h.At({i, j}) + h.At({j, i}));
      }
      add(pair++, h.At({i, i}));
    }
  }
}

enum class AO2MODirectionalSlot : std::uint8_t {
  kCoefficient = 15,
  kQuarter = 19,
  kAdjoint = 23,
  kCount = 25
};

template <class T>
static auto AO2MODerivativeBytes(std::span<T> values) {
  (void)ArrayMultiply(values.size(), sizeof(T));
  return std::as_bytes(values);
}

template <AO2MOScalar A, AO2MOScalar T, bool directional = false>
static auto PrepareAO2MODerivative(NDArray<const A, 4> source,
                                   const std::array<AOFrame, 4>& frames,
                                   const AO2MORequest<T, T, T, T>& request,
                                   bool reverse) {
  static_assert(std::is_convertible_v<A, T>);
  if constexpr (directional) {
    ArrayRequire(reverse, ArrayErrorCode::kLayout);
  }
  request.Validate(frames);
  std::array<std::array<std::size_t, 4>, 5> shapes{};
  for (std::size_t i = 0; i < 4; ++i) {
    ArrayRequire(source.shape()[i] == frames[i].dimension,
                 ArrayErrorCode::kShape);
  }
  std::copy(source.shape().begin(), source.shape().end(), shapes[0].begin());
  const auto widths = request.Shape();
  const bool empty = source.Size() == 0 || ArrayProduct(widths) == 0;
  std::size_t maximum = source.Size(), scratch = 0;
  for (std::size_t step = 0; step < 4; ++step) {
    shapes[step + 1] = shapes[step];
    std::rotate(shapes[step + 1].begin(), shapes[step + 1].begin() + 1,
                shapes[step + 1].end());
    shapes[step + 1][3] = widths[step];
    const auto count = ArrayProduct(shapes[step + 1]);
    maximum = std::max(maximum, count);
    if (!empty) {
      const auto rows = ArrayProduct(std::span(shapes[step]).subspan(1));
      (void)GemmJvpWorkspaceElements<T>({rows, widths[step], shapes[step][0]});
      // A is a transposed matrix. Its reverse may need a full logical tile;
      // reserving it also covers complex conjugate-only operand packing.
      scratch =
          std::max(scratch, reverse ? ArraySizeAdd(ArrayMultiply(count, 2),
                                                   ArrayProduct(shapes[step]))
                                    : count);
    }
  }
  TensorMemoryPlan<
      T, directional ? std::to_underlying(AO2MODirectionalSlot::kCount) : 15>
      memory;
  for (std::size_t i = 0; i < 8; ++i) {
    memory.Add(std::array{empty ? 0UZ
                                : ArrayMultiply(frames[i % 4].dimension,
                                                widths[i % 4])},
               alignof(T));
  }
  for (std::size_t i = 0; i < 4; ++i) {
    memory.Add(std::array{empty ? 0UZ : ArrayProduct(shapes[i])}, alignof(T));
  }
  memory.Add(std::array{empty ? 0UZ : maximum}, alignof(T));
  memory.Add(std::array{empty ? 0UZ : maximum}, alignof(T));
  memory.Add(std::array{scratch}, alignof(T));
  if constexpr (directional) {
    for (std::size_t i = 0; i < 4; ++i) {
      memory.Add(
          std::array{empty ? 0UZ
                           : ArrayMultiply(frames[i].dimension, widths[i])},
          alignof(T));
    }
    for (std::size_t i = 0; i < 4; ++i) {
      memory.Add(std::array{empty ? 0UZ : ArrayProduct(shapes[i])}, alignof(T));
    }
    for (std::size_t i = 0; i < 2; ++i) {
      memory.Add(std::array{empty ? 0UZ : maximum}, alignof(T));
    }
  }
  return std::pair{memory, shapes};
}

template <AO2MOScalar A, AO2MOScalar T>
static auto AO2MODerivativeReads(NDArray<const A, 4> source,
                                 const std::array<AOFrame, 4>& frames,
                                 const AO2MORequest<T, T, T, T>& request,
                                 std::span<const std::byte> control) {
  std::array<std::span<const std::byte>, 12> reads{};
  reads[0] = AO2MODerivativeBytes(source.Storage());
  reads[5] = std::as_bytes(std::span(&frames, 1));
  reads[6] = std::as_bytes(std::span(&request, 1));
  reads[11] = control;
  [&]<std::size_t... i>(std::index_sequence<i...>) {
    ((reads[1 + i] = AO2MODerivativeBytes(
          std::get<i>(request.coefficients).coefficients.Storage()),
      reads[7 + i] =
          AO2MODerivativeBytes(std::get<i>(request.coefficients).columns)),
     ...);
  }(std::make_index_sequence<4>{});
  return reads;
}

template <std::size_t reads, std::size_t writes>
static void CheckAO2MODerivativeBuffers(
    const std::array<std::span<const std::byte>, reads>& inputs,
    const std::array<std::span<const std::byte>, writes>& outputs,
    bool coalesce = false) {
  for (std::size_t i = 0; i < writes; ++i) {
    for (const auto input : inputs) {
      ArrayRequire(!ArrayRangesOverlap(outputs[i].data(), outputs[i].size(),
                                       input.data(), input.size()),
                   ArrayErrorCode::kAliasing);
    }
    for (std::size_t j = 0; j < i; ++j) {
      // Coefficient cotangents may share exactly one full buffer.
      // They are scattered sequentially by a single owner, never atomically.
      if (coalesce && i >= 1 && i + 1 < writes && j >= 1 &&
          outputs[i].data() == outputs[j].data() &&
          outputs[i].size() == outputs[j].size()) {
        continue;
      }
      ArrayRequire(!ArrayRangesOverlap(outputs[i].data(), outputs[i].size(),
                                       outputs[j].data(), outputs[j].size()),
                   ArrayErrorCode::kAliasing);
    }
  }
}

template <AO2MOScalar T>
static auto AO2MOQuarterMatrix(std::span<const T> values,
                               const std::array<std::size_t, 4>& shape) {
  const auto rows = ArrayProduct(std::span(shape).subspan(1));
  return NDArray<const T, 2>(values.first(ArrayProduct(shape)),
                             {rows, shape[0]},
                             {1, static_cast<std::ptrdiff_t>(rows)});
}

template <AO2MOScalar A, AO2MOScalar T, std::size_t slots>
static void PackAO2MODerivative(NDArray<const A, 4> source,
                                const AO2MORequest<T, T, T, T>& request,
                                const TensorMemoryPlan<T, slots>& memory,
                                std::span<T> workspace,
                                DerivativeGemm<T> gemm) {
  const auto coefficients =
      std::apply([](const auto&... slot) { return std::array{slot...}; },
                 request.coefficients);
  for (std::size_t slot = 0; slot < 4; ++slot) {
    const auto& selection = coefficients[slot];
    const NDArray<T, 2> target(
        memory.Bind(workspace, slot),
        {selection.frame.dimension, selection.columns.size()});
    selection.PackInto(target);
    if (slot % 2 == 0) {
      for (auto& value : memory.Bind(workspace, slot)) {
        value = ArrayConjugate(value);
      }
    }
  }
  auto input = memory.Bind(workspace, 8);
  for (std::size_t i = 0; i < source.Size(); ++i) {
    input[i] = T(source.Read(source.LinearOffset(i)));
  }
  std::array<std::size_t, 4> shape{};
  std::copy(source.shape().begin(), source.shape().end(), shape.begin());
  for (std::size_t step = 0; step < 3; ++step) {
    const auto a =
        AO2MOQuarterMatrix<T>(memory.Bind(workspace, 8 + step), shape);
    const auto width = coefficients[step].columns.size();
    const NDArray<const T, 2> c(memory.Bind(workspace, step),
                                {shape[0], width});
    const NDArray<T, 2> output(memory.Bind(workspace, 9 + step),
                               {a.shape()[0], width});
    ArrayMatmulInto(a, c, output, {}, T{1}, T{}, gemm);
    std::rotate(shape.begin(), shape.begin() + 1, shape.end());
    shape[3] = width;
  }
}

// Current values, no coefficient snapshot or persistent tape. Source and all
// four C legs are active; 0/2 carry the chemists' additional conjugation.
// Directions/adjoints cover full physical storage; tangent/seed are row-major
// logical MO tensors. JVP overwrites and VJP adds, preserving inputs and seed.
// Empty source direction means zero; empty source adjoint omits that output.
// Finite-domain first derivatives only; not distributed, packed-s8 or HVP AD.
template <AO2MOScalar A, AO2MOScalar T>
std::size_t AO2MOJvpWorkspaceElements(NDArray<const A, 4> source,
                                      const std::array<AOFrame, 4>& frames,
                                      const AO2MORequest<T, T, T, T>& request) {
  return PrepareAO2MODerivative(source, frames, request, false).first.elements;
}
template <AO2MOScalar A, AO2MOScalar T>
std::size_t AO2MOVjpWorkspaceElements(NDArray<const A, 4> source,
                                      const std::array<AOFrame, 4>& frames,
                                      const AO2MORequest<T, T, T, T>& request) {
  return PrepareAO2MODerivative(source, frames, request, true).first.elements;
}

template <AO2MOScalar A, AO2MOScalar T>
void AO2MOJvpInto(NDArray<const A, 4> source,
                  const std::array<AOFrame, 4>& frames,
                  const AO2MORequest<T, T, T, T>& request,
                  std::span<const A> source_direction,
                  const std::array<std::span<const T>, 4>& directions,
                  std::span<T> tangent, std::span<T> workspace,
                  DerivativeGemm<T> gemm = &BlasGemm<T>) {
  const auto [memory, shapes] =
      PrepareAO2MODerivative(source, frames, request, false);
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
  ArrayRequire((source_direction.empty() ||
                source_direction.size() == source.Storage().size()) &&
                   tangent.size() == ArrayProduct(shapes[4]),
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= memory.elements, ArrayErrorCode::kWorkspace);
  const auto base = AO2MODerivativeReads(
      source, frames, request, std::as_bytes(std::span(&directions, 1)));
  std::array<std::span<const std::byte>, 17> reads{};
  std::copy(base.begin(), base.end(), reads.begin());
  reads[12] = AO2MODerivativeBytes(source_direction);
  const auto coefficients =
      std::apply([](const auto&... slot) { return std::array{slot...}; },
                 request.coefficients);
  for (std::size_t i = 0; i < 4; ++i) {
    ArrayRequire(
        directions[i].size() == coefficients[i].coefficients.Storage().size(),
        ArrayErrorCode::kShape);
    reads[13 + i] = AO2MODerivativeBytes(directions[i]);
  }
  CheckAO2MODerivativeBuffers(reads,
                              std::array{AO2MODerivativeBytes(tangent),
                                         AO2MODerivativeBytes(workspace)});
  if (memory.elements == 0) {
    std::fill(tangent.begin(), tangent.end(), T{});
    return;
  }
  PackAO2MODerivative(source, request, memory, workspace, gemm);
  auto current = memory.Bind(workspace, 12).first(source.Size());
  if (source_direction.empty()) {
    std::fill(current.begin(), current.end(), T{});
  } else {
    const auto direction = source.Rebind(source_direction, source.Origin());
    for (std::size_t i = 0; i < source.Size(); ++i) {
      current[i] = T(direction.Read(direction.LinearOffset(i)));
    }
  }
  const std::array<T, 1> zero{};
  for (std::size_t step = 0; step < 4; ++step) {
    auto selection = coefficients[step];
    selection.coefficients = selection.coefficients.Rebind(
        directions[step], selection.coefficients.Origin());
    const NDArray<T, 2> packed_direction(
        memory.Bind(workspace, 4 + step),
        {shapes[step][0], selection.columns.size()});
    // Directions are a linear map, and need not themselves be valid orbitals.
    for (std::size_t i = 0; i < shapes[step][0]; ++i) {
      for (std::size_t j = 0; j < selection.columns.size(); ++j) {
        auto value = selection.coefficients.At({i, selection.columns[j]});
        packed_direction.At({i, j}) =
            step % 2 == 0 ? ArrayConjugate(value) : value;
      }
    }
    const auto a =
        AO2MOQuarterMatrix<T>(memory.Bind(workspace, 8 + step), shapes[step]);
    const NDArray<const T, 2> c(
        memory.Bind(workspace, step),
        {packed_direction.shape()[0], packed_direction.shape()[1]});
    const NDArray<const T, 2> old(zero, {a.shape()[0], c.shape()[1]}, {0, 0});
    const auto count = ArrayProduct(shapes[step + 1]);
    auto next = step == 3
                    ? tangent
                    : memory.Bind(workspace, 12 + (step + 1) % 2).first(count);
    MatmulJvpInto<T>(a.AsDynamic(), current, c.AsDynamic(),
                     memory.Bind(workspace, 4 + step), old.AsDynamic(), zero,
                     next, memory.Bind(workspace, 14), T{1}, T{}, gemm);
    current = next;
  }
}

template <AO2MOScalar A, AO2MOScalar T>
void AO2MOVjpInto(NDArray<const A, 4> source,
                  const std::array<AOFrame, 4>& frames,
                  const AO2MORequest<T, T, T, T>& request,
                  std::span<const T> seed, std::span<A> source_adjoint,
                  const std::array<std::span<T>, 4>& adjoints,
                  std::span<T> workspace,
                  DerivativeGemm<T> gemm = &BlasGemm<T>) {
  const auto [memory, shapes] =
      PrepareAO2MODerivative(source, frames, request, true);
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
  ArrayRequire((source_adjoint.empty() ||
                source_adjoint.size() == source.Storage().size()) &&
                   seed.size() == ArrayProduct(shapes[4]),
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= memory.elements, ArrayErrorCode::kWorkspace);
  const auto base = AO2MODerivativeReads(
      source, frames, request, std::as_bytes(std::span(&adjoints, 1)));
  std::array<std::span<const std::byte>, 13> reads{};
  std::copy(base.begin(), base.end(), reads.begin());
  reads[12] = AO2MODerivativeBytes(seed);
  std::array<std::span<const std::byte>, 6> writes{};
  writes[0] = AO2MODerivativeBytes(source_adjoint);
  writes[5] = AO2MODerivativeBytes(workspace);
  const auto coefficients =
      std::apply([](const auto&... slot) { return std::array{slot...}; },
                 request.coefficients);
  for (std::size_t i = 0; i < 4; ++i) {
    ArrayRequire(
        adjoints[i].size() == coefficients[i].coefficients.Storage().size(),
        ArrayErrorCode::kShape);
    writes[1 + i] = AO2MODerivativeBytes(adjoints[i]);
  }
  CheckAO2MODerivativeBuffers(reads, writes, true);
  if (memory.elements == 0) {
    return;
  }
  PackAO2MODerivative(source, request, memory, workspace, gemm);
  const std::array<T, 1> zero{};
  std::array<T, 1> ignored{};
  for (std::size_t step = 4; step-- > 0;) {
    const auto a =
        AO2MOQuarterMatrix<T>(memory.Bind(workspace, 8 + step), shapes[step]);
    const NDArray<const T, 2> c(memory.Bind(workspace, step),
                                {shapes[step][0], request.Shape()[step]});
    const NDArray<const T, 2> old(zero, {a.shape()[0], c.shape()[1]}, {0, 0});
    auto input_adjoint =
        memory.Bind(workspace, 12 + step % 2).first(ArrayProduct(shapes[step]));
    auto coefficient_adjoint = memory.Bind(workspace, 4 + step);
    std::fill(input_adjoint.begin(), input_adjoint.end(), T{});
    std::fill(coefficient_adjoint.begin(), coefficient_adjoint.end(), T{});
    MatmulVjpInto<T>(a.AsDynamic(), c.AsDynamic(), old.AsDynamic(), seed,
                     input_adjoint, coefficient_adjoint, ignored,
                     memory.Bind(workspace, 14), T{1}, T{}, gemm);
    const auto& selection = coefficients[step];
    const auto layout = selection.coefficients;
    for (std::size_t i = 0; i < shapes[step][0]; ++i) {
      for (std::size_t j = 0; j < selection.columns.size(); ++j) {
        auto value = coefficient_adjoint[i * selection.columns.size() + j];
        if ((step % 2 == 0) != layout.IsConjugated()) {
          value = ArrayConjugate(value);
        }
        const auto offset = layout.Offset(std::array{i, selection.columns[j]});
        adjoints[step][static_cast<std::ptrdiff_t>(layout.Origin()) + offset] +=
            value;
      }
    }
    seed = input_adjoint;
  }
  for (std::size_t i = 0; !source_adjoint.empty() && i < source.Size(); ++i) {
    auto value = source.IsConjugated() ? ArrayConjugate(seed[i]) : seed[i];
    const auto at =
        static_cast<std::ptrdiff_t>(source.Origin()) + source.LinearOffset(i);
    if constexpr (std::same_as<A, T>) {
      source_adjoint[at] += value;
    } else {
      source_adjoint[at] += std::real(value);
    }
  }
}

// Exact D[J(source,C)* seed][dsource,dC,dseed], using the same quarter
// ordering and real inner product as VJP. All outputs add to full Storage.
template <AO2MOScalar A, AO2MOScalar T>
std::size_t AO2MOVjpJvpWorkspaceElements(
    NDArray<const A, 4> source, const std::array<AOFrame, 4>& frames,
    const AO2MORequest<T, T, T, T>& request) {
  return PrepareAO2MODerivative<A, T, true>(source, frames, request, true)
      .first.elements;
}
template <AO2MOScalar A, AO2MOScalar T>
void AO2MOVjpJvpInto(NDArray<const A, 4> source,
                     const std::array<AOFrame, 4>& frames,
                     const AO2MORequest<T, T, T, T>& request,
                     std::span<const A> source_direction,
                     const std::array<std::span<const T>, 4>& directions,
                     std::span<const T> seed, std::span<const T> seed_direction,
                     std::span<A> source_adjoint,
                     const std::array<std::span<T>, 4>& adjoints,
                     std::span<T> workspace,
                     DerivativeGemm<T> gemm = &BlasGemm<T>) {
  const auto [memory, shapes] =
      PrepareAO2MODerivative<A, T, true>(source, frames, request, true);
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
  ArrayRequire((source_direction.empty() ||
                source_direction.size() == source.Storage().size()) &&
                   (source_adjoint.empty() ||
                    source_adjoint.size() == source.Storage().size()) &&
                   seed.size() == ArrayProduct(shapes[4]) &&
                   seed_direction.size() == seed.size(),
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= memory.elements, ArrayErrorCode::kWorkspace);
  const auto base = AO2MODerivativeReads(
      source, frames, request, std::as_bytes(std::span(&adjoints, 1)));
  std::array<std::span<const std::byte>, 20> reads{};
  std::copy(base.begin(), base.end(), reads.begin());
  reads[12] = AO2MODerivativeBytes(source_direction);
  reads[17] = AO2MODerivativeBytes(seed);
  reads[18] = AO2MODerivativeBytes(seed_direction);
  reads[19] = std::as_bytes(std::span(&directions, 1));
  std::array<std::span<const std::byte>, 6> writes{};
  writes[0] = AO2MODerivativeBytes(source_adjoint);
  writes[5] = AO2MODerivativeBytes(workspace);
  const auto coefficients =
      std::apply([](const auto&... slot) { return std::array{slot...}; },
                 request.coefficients);
  for (std::size_t i = 0; i < 4; ++i) {
    const auto count = coefficients[i].coefficients.Storage().size();
    ArrayRequire(directions[i].size() == count && adjoints[i].size() == count,
                 ArrayErrorCode::kShape);
    reads[13 + i] = AO2MODerivativeBytes(directions[i]);
    writes[1 + i] = AO2MODerivativeBytes(adjoints[i]);
  }
  CheckAO2MODerivativeBuffers(reads, writes, true);
  if (!memory.elements) {
    return;
  }
  PackAO2MODerivative(source, request, memory, workspace, gemm);
  const auto dc_slot = std::to_underlying(AO2MODirectionalSlot::kCoefficient),
             da_slot = std::to_underlying(AO2MODirectionalSlot::kQuarter),
             dg_slot = std::to_underlying(AO2MODirectionalSlot::kAdjoint);
  for (std::size_t step = 0; step < 4; ++step) {
    auto selection = coefficients[step];
    selection.coefficients = selection.coefficients.Rebind(
        directions[step], selection.coefficients.Origin());
    auto values = memory.Bind(workspace, dc_slot + step);
    selection.PackInto(
        NDArray<T, 2>(values, {shapes[step][0], selection.columns.size()}));
    if (step % 2 == 0) {
      for (auto& value : values) {
        value = ArrayConjugate(value);
      }
    }
  }
  auto first = memory.Bind(workspace, da_slot);
  if (source_direction.empty()) {
    std::fill(first.begin(), first.end(), T{});
  } else {
    const auto direction = source.Rebind(source_direction, source.Origin());
    for (std::size_t i = 0; i < source.Size(); ++i) {
      first[i] = T(direction.Read(direction.LinearOffset(i)));
    }
  }
  const std::array<T, 1> zero{};
  std::array<T, 1> ignored{};
  for (std::size_t step = 0; step < 3; ++step) {
    const auto a =
        AO2MOQuarterMatrix<T>(memory.Bind(workspace, 8 + step), shapes[step]);
    const NDArray<const T, 2> c(memory.Bind(workspace, step),
                                {shapes[step][0], request.Shape()[step]});
    const NDArray<const T, 2> old(zero, {a.shape()[0], c.shape()[1]}, {0, 0});
    MatmulJvpInto<T>(a.AsDynamic(), memory.Bind(workspace, da_slot + step),
                     c.AsDynamic(), memory.Bind(workspace, dc_slot + step),
                     old.AsDynamic(), zero,
                     memory.Bind(workspace, da_slot + step + 1),
                     memory.Bind(workspace, 14), T{1}, T{}, gemm);
  }
  for (std::size_t step = 4; step-- > 0;) {
    const auto a =
        AO2MOQuarterMatrix<T>(memory.Bind(workspace, 8 + step), shapes[step]);
    const auto da = AO2MOQuarterMatrix<T>(
        memory.Bind(workspace, da_slot + step), shapes[step]);
    const std::array cshape{shapes[step][0], request.Shape()[step]};
    const NDArray<const T, 2> c(memory.Bind(workspace, step), cshape),
        dc(memory.Bind(workspace, dc_slot + step), cshape),
        old(zero, {a.shape()[0], c.shape()[1]}, {0, 0});
    auto ga =
        memory.Bind(workspace, 12 + step % 2).first(ArrayProduct(shapes[step]));
    auto dga = memory.Bind(workspace, dg_slot + step % 2)
                   .first(ArrayProduct(shapes[step]));
    auto gc = memory.Bind(workspace, 4 + step);
    std::fill(ga.begin(), ga.end(), T{});
    std::fill(gc.begin(), gc.end(), T{});
    const auto work = memory.Bind(workspace, 14);
    MatmulVjpInto<T>(a.AsDynamic(), c.AsDynamic(), old.AsDynamic(), seed, ga,
                     gc, ignored, work, T{1}, T{}, gemm);
    std::fill(dga.begin(), dga.end(), T{});
    std::fill(gc.begin(), gc.end(), T{});
    MatmulVjpInto<T>(a.AsDynamic(), c.AsDynamic(), old.AsDynamic(),
                     seed_direction, dga, gc, ignored, work, T{1}, T{}, gemm);
    MatmulVjpInto<T>(da.AsDynamic(), dc.AsDynamic(), old.AsDynamic(), seed, dga,
                     gc, ignored, work, T{1}, T{}, gemm);
    const auto& selection = coefficients[step];
    const auto layout = selection.coefficients;
    for (std::size_t i = 0; i < shapes[step][0]; ++i) {
      for (std::size_t j = 0; j < selection.columns.size(); ++j) {
        auto value = gc[i * selection.columns.size() + j];
        if ((step % 2 == 0) != layout.IsConjugated()) {
          value = ArrayConjugate(value);
        }
        const auto offset = layout.Offset(std::array{i, selection.columns[j]});
        adjoints[step][static_cast<std::ptrdiff_t>(layout.Origin()) + offset] +=
            value;
      }
    }
    seed = ga;
    seed_direction = dga;
  }
  for (std::size_t i = 0; !source_adjoint.empty() && i < source.Size(); ++i) {
    auto value = source.IsConjugated() ? ArrayConjugate(seed_direction[i])
                                       : seed_direction[i];
    const auto at =
        static_cast<std::ptrdiff_t>(source.Origin()) + source.LinearOffset(i);
    if constexpr (std::same_as<A, T>) {
      source_adjoint[at] += value;
    } else {
      source_adjoint[at] += std::real(value);
    }
  }
}

template <AO2MOScalar T, bool directional = false>
static auto PrepareScalarSpinAO2MODerivative(
    NDArray<const double, 4> source, const AOFrame& frame,
    const std::array<AO2MORequest<T, T, T, T>, 2>& components, bool reverse) {
  const auto channels = ScalarSpinAO2MOChannels(frame, components);
  const std::array frames{frame, frame, frame, frame};
  std::size_t capacity = 0;
  for (const auto& request : channels) {
    capacity =
        std::max(capacity, PrepareAO2MODerivative<double, T, directional>(
                               source, frames, request, reverse)
                               .first.elements);
  }
  if (capacity && !reverse) {
    capacity = ArraySizeAdd(capacity, ArrayProduct(components[0].Shape()));
  }
  (void)ArrayMultiply(capacity, sizeof(T));
  return std::pair{channels, capacity};
}

// Scalar GHF overloads: two component requests, four additive spin channels.
// Each channel receives the same logical output seed, without a spin factor.
// Common full-storage C adjoints are accumulated sequentially across all legs.
template <AO2MOScalar T>
std::size_t AO2MOJvpWorkspaceElements(
    NDArray<const double, 4> source, const AOFrame& frame,
    const std::array<AO2MORequest<T, T, T, T>, 2>& components) {
  return PrepareScalarSpinAO2MODerivative(source, frame, components, false)
      .second;
}
template <AO2MOScalar T>
std::size_t AO2MOVjpWorkspaceElements(
    NDArray<const double, 4> source, const AOFrame& frame,
    const std::array<AO2MORequest<T, T, T, T>, 2>& components) {
  return PrepareScalarSpinAO2MODerivative(source, frame, components, true)
      .second;
}

template <AO2MOScalar T>
void AO2MOJvpInto(
    NDArray<const double, 4> source, const AOFrame& frame,
    const std::array<AO2MORequest<T, T, T, T>, 2>& components,
    std::span<const double> source_direction,
    const std::array<std::array<std::span<const T>, 4>, 2>& directions,
    std::span<T> tangent, std::span<T> workspace,
    DerivativeGemm<T> gemm = &BlasGemm<T>) {
  const auto [channels, capacity] =
      PrepareScalarSpinAO2MODerivative(source, frame, components, false);
  const auto count = ArrayProduct(components[0].Shape());
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
  ArrayRequire(tangent.size() == count &&
                   (source_direction.empty() ||
                    source_direction.size() == source.Storage().size()),
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= capacity, ArrayErrorCode::kWorkspace);
  const std::array frames{frame, frame, frame, frame};
  std::array<std::span<const std::byte>, 34> reads{};
  for (std::size_t spin = 0; spin < 2; ++spin) {
    const auto base =
        AO2MODerivativeReads(source, frames, components[spin],
                             std::as_bytes(std::span(&directions, 1)));
    std::copy(base.begin(), base.end(), reads.begin() + 12 * spin);
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      ((ArrayRequire(directions[spin][i].size() ==
                         std::get<i>(components[spin].coefficients)
                             .coefficients.Storage()
                             .size(),
                     ArrayErrorCode::kShape),
        reads[24 + 4 * spin + i] = AO2MODerivativeBytes(directions[spin][i])),
       ...);
    }(std::make_index_sequence<4>{});
  }
  reads[32] = AO2MODerivativeBytes(source_direction);
  reads[33] = std::as_bytes(std::span(&frame, 1));
  CheckAO2MODerivativeBuffers(reads,
                              std::array{AO2MODerivativeBytes(tangent),
                                         AO2MODerivativeBytes(workspace)});
  for (const auto& request : components) {
    std::apply([](const auto&... slot) { (slot.ValidateValues(), ...); },
               request.coefficients);
  }
  std::fill(tangent.begin(), tangent.end(), T{});
  if (!capacity) {
    return;
  }
  const auto inner = workspace.first(capacity - count);
  const auto panel = workspace.subspan(capacity - count, count);
  for (std::size_t channel = 0; channel < 4; ++channel) {
    const auto sigma = channel / 2, tau = channel % 2;
    const std::array direction{directions[sigma][0], directions[sigma][1],
                               directions[tau][2], directions[tau][3]};
    AO2MOJvpInto<double, T>(source, frames, channels[channel], source_direction,
                            direction, panel, inner, gemm);
    for (std::size_t i = 0; i < count; ++i) {
      tangent[i] += panel[i];
    }
  }
}

template <AO2MOScalar T>
void AO2MOVjpInto(NDArray<const double, 4> source, const AOFrame& frame,
                  const std::array<AO2MORequest<T, T, T, T>, 2>& components,
                  std::span<const T> seed, std::span<double> source_adjoint,
                  const std::array<std::array<std::span<T>, 4>, 2>& adjoints,
                  std::span<T> workspace,
                  DerivativeGemm<T> gemm = &BlasGemm<T>) {
  const auto [channels, capacity] =
      PrepareScalarSpinAO2MODerivative(source, frame, components, true);
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
  ArrayRequire(seed.size() == ArrayProduct(components[0].Shape()) &&
                   (source_adjoint.empty() ||
                    source_adjoint.size() == source.Storage().size()),
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= capacity, ArrayErrorCode::kWorkspace);
  const std::array frames{frame, frame, frame, frame};
  std::array<std::span<const std::byte>, 26> reads{};
  std::array<std::span<const std::byte>, 10> writes{};
  for (std::size_t spin = 0; spin < 2; ++spin) {
    const auto base =
        AO2MODerivativeReads(source, frames, components[spin],
                             std::as_bytes(std::span(&adjoints, 1)));
    std::copy(base.begin(), base.end(), reads.begin() + 12 * spin);
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      ((ArrayRequire(adjoints[spin][i].size() ==
                         std::get<i>(components[spin].coefficients)
                             .coefficients.Storage()
                             .size(),
                     ArrayErrorCode::kShape),
        writes[1 + 4 * spin + i] = AO2MODerivativeBytes(adjoints[spin][i])),
       ...);
    }(std::make_index_sequence<4>{});
  }
  reads[24] = AO2MODerivativeBytes(seed);
  reads[25] = std::as_bytes(std::span(&frame, 1));
  writes[0] = AO2MODerivativeBytes(source_adjoint);
  writes[9] = AO2MODerivativeBytes(workspace);
  CheckAO2MODerivativeBuffers(reads, writes, true);
  for (const auto& request : components) {
    std::apply([](const auto&... slot) { (slot.ValidateValues(), ...); },
               request.coefficients);
  }
  if (!capacity) {
    return;
  }
  for (std::size_t channel = 0; channel < 4; ++channel) {
    const auto sigma = channel / 2, tau = channel % 2;
    const std::array cotangent{adjoints[sigma][0], adjoints[sigma][1],
                               adjoints[tau][2], adjoints[tau][3]};
    AO2MOVjpInto<double, T>(source, frames, channels[channel], seed,
                            source_adjoint, cotangent, workspace, gemm);
  }
}

template <AO2MOScalar T>
std::size_t AO2MOVjpJvpWorkspaceElements(
    NDArray<const double, 4> source, const AOFrame& frame,
    const std::array<AO2MORequest<T, T, T, T>, 2>& components) {
  return PrepareScalarSpinAO2MODerivative<T, true>(source, frame, components,
                                                   true)
      .second;
}
template <AO2MOScalar T>
void AO2MOVjpJvpInto(
    NDArray<const double, 4> source, const AOFrame& frame,
    const std::array<AO2MORequest<T, T, T, T>, 2>& components,
    std::span<const double> source_direction,
    const std::array<std::array<std::span<const T>, 4>, 2>& directions,
    std::span<const T> seed, std::span<const T> seed_direction,
    std::span<double> source_adjoint,
    const std::array<std::array<std::span<T>, 4>, 2>& adjoints,
    std::span<T> workspace, DerivativeGemm<T> gemm = &BlasGemm<T>) {
  const auto [channels, capacity] = PrepareScalarSpinAO2MODerivative<T, true>(
      source, frame, components, true);
  ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
  ArrayRequire(seed.size() == ArrayProduct(components[0].Shape()) &&
                   seed_direction.size() == seed.size() &&
                   (source_direction.empty() ||
                    source_direction.size() == source.Storage().size()) &&
                   (source_adjoint.empty() ||
                    source_adjoint.size() == source.Storage().size()),
               ArrayErrorCode::kShape);
  ArrayRequire(workspace.size() >= capacity, ArrayErrorCode::kWorkspace);
  const std::array frames{frame, frame, frame, frame};
  std::array<std::span<const std::byte>, 37> reads{};
  std::array<std::span<const std::byte>, 10> writes{};
  for (std::size_t spin = 0; spin < 2; ++spin) {
    const auto base =
        AO2MODerivativeReads(source, frames, components[spin],
                             std::as_bytes(std::span(&adjoints, 1)));
    std::copy(base.begin(), base.end(), reads.begin() + 12 * spin);
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      ((ArrayRequire(directions[spin][i].size() ==
                             std::get<i>(components[spin].coefficients)
                                 .coefficients.Storage()
                                 .size() &&
                         adjoints[spin][i].size() == directions[spin][i].size(),
                     ArrayErrorCode::kShape),
        reads[24 + 4 * spin + i] = AO2MODerivativeBytes(directions[spin][i]),
        writes[1 + 4 * spin + i] = AO2MODerivativeBytes(adjoints[spin][i])),
       ...);
    }(std::make_index_sequence<4>{});
  }
  reads[32] = AO2MODerivativeBytes(seed);
  reads[33] = AO2MODerivativeBytes(seed_direction);
  reads[34] = AO2MODerivativeBytes(source_direction);
  reads[35] = std::as_bytes(std::span(&directions, 1));
  reads[36] = std::as_bytes(std::span(&frame, 1));
  writes[0] = AO2MODerivativeBytes(source_adjoint);
  writes[9] = AO2MODerivativeBytes(workspace);
  CheckAO2MODerivativeBuffers(reads, writes, true);
  for (std::size_t spin = 0; spin < 2; ++spin) {
    [&]<std::size_t... i>(std::index_sequence<i...>) {
      const auto validate = [&](auto slot, auto direction) {
        slot.ValidateValues();
        slot.coefficients =
            slot.coefficients.Rebind(direction, slot.coefficients.Origin());
        slot.ValidateValues();
      };
      (validate(std::get<i>(components[spin].coefficients),
                directions[spin][i]),
       ...);
    }(std::make_index_sequence<4>{});
  }
  if (!capacity) {
    return;
  }
  for (std::size_t channel = 0; channel < 4; ++channel) {
    const auto sigma = channel / 2, tau = channel % 2;
    const std::array direction{directions[sigma][0], directions[sigma][1],
                               directions[tau][2], directions[tau][3]};
    const std::array cotangent{adjoints[sigma][0], adjoints[sigma][1],
                               adjoints[tau][2], adjoints[tau][3]};
    AO2MOVjpJvpInto<double, T>(
        source, frames, channels[channel], source_direction, direction, seed,
        seed_direction, source_adjoint, cotangent, workspace, gemm);
  }
}

}  // namespace autoqc
#endif  // AUTOQC_AO2MO_RESPONSE_HPP
