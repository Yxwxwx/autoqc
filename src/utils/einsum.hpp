#ifndef AUTOQC_UTILS_EINSUM_HPP
#define AUTOQC_UTILS_EINSUM_HPP

#include <algorithm>
#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/simd.hpp"
#include "utils/threading.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace autoqc {

// Prepared rank-four panel kernels. The caller validates distinct axis pairs,
// matrix/packing/result capacities and non-aliasing before execution.
// Load/store own signs and accumulation; these kernels impose no physical
// symmetry.
template <std::size_t step, class A, class T, class Load, class Store>
void ContractPairPanelInto(const A* matrix, std::span<const std::size_t> shape,
                           std::array<std::size_t, 2> rows,
                           std::array<std::size_t, 2> cols,
                           std::array<std::size_t, 2> free,
                           std::array<std::size_t, 2> sum, T* packed, T* result,
                           Load&& load, Store&& store) {
  static_assert(step > 0);
  const auto stride = shape[cols[0]] * shape[cols[1]];
  const bool transpose = free[0] != rows[0] && free[0] != rows[1];
  if (transpose) {
    std::swap(rows, cols);
  }
  const auto m = shape[rows[0]] * shape[rows[1]],
             k = shape[cols[0]] * shape[cols[1]];
  for (std::size_t i = 0; i < shape[cols[0]]; ++i) {
    for (std::size_t j = 0; j < shape[cols[1]]; ++j) {
      packed[step * (i * shape[cols[1]] + j)] =
          load(cols, i, j, sum[0] != cols[0]);
    }
  }
  ArrayRequire(
      BlasGemm(transpose ? BlasOperation::kTranspose : BlasOperation::kNone,
               BlasOperation::kNone, m, 1, k, T{1}, matrix, stride, packed,
               step, T{}, result, step),
      ArrayErrorCode::kBackend);
  for (std::size_t i = 0; i < shape[rows[0]]; ++i) {
    for (std::size_t j = 0; j < shape[rows[1]]; ++j) {
      store(rows, i, j, free[0] != rows[0],
            result[step * (i * shape[rows[1]] + j)]);
    }
  }
}
template <class A>
void PermutePairPanelInto(const A* block, std::span<const std::size_t> shape,
                          std::size_t family, A* scratch) {
  if (family) {
    for (std::size_t i = 0; i < shape[0]; ++i) {
      for (std::size_t k = 0; k < shape[2]; ++k) {
        for (std::size_t j = 0; j < shape[1]; ++j) {
          const auto offset = ((i * shape[1] + j) * shape[2] + k) * shape[3];
          std::copy_n(block + offset, shape[3], scratch);
          scratch += shape[3];
        }
      }
    }
  } else {
    for (std::size_t i = 0; i < shape[0]; ++i) {
      for (std::size_t l = 0; l < shape[3]; ++l) {
        for (std::size_t j = 0; j < shape[1]; ++j) {
          const auto offset = (i * shape[1] + j) * shape[2] * shape[3] + l;
          for (std::size_t k = 0; k < shape[2]; ++k) {
            *scratch++ = block[offset + k * shape[3]];
          }
        }
      }
    }
  }
}

enum class EinsumOptimize : std::uint8_t {
  kAuto,
  kGreedy,
  kDynamicProgramming
};

struct ArrayEinsumPathState {
  long double cost = std::numeric_limits<long double>::infinity();
  long double size = 0, peak = 0;
  std::size_t split = 0;
  bool reverse = false;
};
template <class Product>
constexpr void ArrayOptimizeEinsumPath(std::span<ArrayEinsumPathState> states,
                                       std::size_t limit, Product product) {
  for (std::size_t mask = 1; mask < states.size(); ++mask) {
    if ((mask & (mask - 1)) == 0) {
      continue;
    }
    auto& state = states[mask];
    state.size = product(mask, 0);
    if (state.size > limit) {
      continue;
    }
    for (std::size_t a = (mask - 1) & mask; a; a = (a - 1) & mask) {
      const auto b = mask ^ a;
      if (a > b) {
        continue;
      }
      const auto& left = states[a];
      const auto& right = states[b];
      const auto cost = left.cost + right.cost + 2 * product(a, b);
      const auto held = left.size + right.size + state.size;
      const auto first_left =
          std::max({left.peak, left.size + right.peak, held});
      const auto first_right =
          std::max({right.peak, right.size + left.peak, held});
      const auto peak = std::min(first_left, first_right);
      if (cost < state.cost || (cost == state.cost && peak < state.peak)) {
        state = {cost, state.size, peak, a, first_right < first_left};
      }
    }
  }
  ArrayRequire(
      states.back().cost < std::numeric_limits<long double>::infinity(),
      ArrayErrorCode::kOverflow);
}
constexpr void ArrayEmitEinsumPath(
    std::span<const ArrayEinsumPathState> states, std::size_t mask,
    std::span<std::pair<std::size_t, std::size_t>> order, std::size_t& step) {
  if ((mask & (mask - 1)) == 0) {
    return;
  }
  auto a = states[mask].split, b = mask ^ a;
  if (states[mask].reverse) {
    std::swap(a, b);
  }
  ArrayEmitEinsumPath(states, a, order, step);
  ArrayEmitEinsumPath(states, b, order, step);
  ArrayRequire(step < order.size(), ArrayErrorCode::kExpression);
  order[step++] = {a, b};
}

template <class T, std::size_t n, std::size_t axes>
struct StaticEinsumPath {
  static_assert(n > 0 && n <= 12);
  std::array<std::size_t, n> ranks{};
  std::array<std::size_t, axes> shapes{};
  std::array<int, axes> labels{}, output{};
  std::array<std::pair<std::size_t, std::size_t>, n - 1> order{};
  std::size_t output_rank = 0;
  long double operations = 0;
};

template <class T, std::size_t... ranks>
consteval auto MakeEinsumPath(std::string_view equation,
                              const std::array<std::size_t, ranks>&... shapes);

// Bounded metadata storage for constant evaluation; never allocates.
template <class T, std::size_t capacity>
// STL names are required by the shared PMR/bounded container implementation.
class ArrayEinsumVector : public std::array<T, capacity == 0 ? 1 : capacity> {
  // A zero-capacity range still has a valid address for library comparisons.
  using Storage = std::array<T, capacity == 0 ? 1 : capacity>;

 public:
  constexpr ArrayEinsumVector() : Storage{} {}
  template <class Resource>
  constexpr explicit ArrayEinsumVector(Resource*) : ArrayEinsumVector() {}
  template <class Resource>
  constexpr ArrayEinsumVector(std::size_t count, T value, Resource*)
      : ArrayEinsumVector() {
    resize(count);
    std::fill(begin(), end(), value);
  }
  using Storage::begin;
  using Storage::data;
  using Storage::front;
  using Storage::operator[];
  constexpr auto end() {
    return data() + size_;
  }
  constexpr auto end() const {
    return data() + size_;
  }
  constexpr std::size_t size() const {
    return size_;
  }
  constexpr bool empty() const {
    return size_ == 0;
  }
  constexpr T& back() {
    return (*this)[size_ - 1];
  }
  constexpr const T& back() const {
    return (*this)[size_ - 1];
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void reserve(std::size_t n) const {
    ArrayRequire(n <= capacity, ArrayErrorCode::kWorkspace);
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void resize(std::size_t n) {
    reserve(n);
    while (size_ < n) {
      (*this)[size_++] = T{};
    }
    size_ = n;
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void clear() {
    size_ = 0;
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void pop_back() {
    --size_;
  }
  template <class... Args>
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr T& emplace_back(Args&&... args) {
    reserve(size_ + 1);
    return (*this)[size_++] = T(std::forward<Args>(args)...);
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void push_back(T value) {
    emplace_back(std::move(value));
  }
  template <class Iterator>
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr void assign(Iterator first, Iterator last) {
    clear();
    for (; first != last; ++first) {
      push_back(*first);
    }
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr T* insert(T* pos, T value) {
    reserve(size_ + 1);
    std::move_backward(pos, end(), end() + 1);
    *pos = std::move(value);
    ++size_;
    return pos;
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr T* erase(T* first, T* last) {
    std::move(last, end(), first);
    size_ -= last - first;
    return first;
  }
  // NOLINTNEXTLINE(readability-identifier-naming)
  constexpr T* erase(T* pos) {
    return erase(pos, pos + 1);
  }

 private:
  std::size_t size_ = 0;
};
struct ArrayEinsumStaticResource {
  constexpr explicit ArrayEinsumStaticResource(std::nullptr_t) {}
};

// Immutable after construction; runtime metadata uses the supplied allocator,
// constant plans own bounded metadata. Both borrow data and scratch at
// execution. Backend allocations remain external; this executor requests no
// upstream memory.
template <class T, std::size_t n_inputs = 0, std::size_t n_axes = 0>
class EinsumPlan {
  static_assert(n_inputs <= 12);
  using Origin = std::conditional_t<n_inputs == 0, Allocator, std::nullptr_t>;
  using Resource =
      std::conditional_t<n_inputs == 0, PmrResource, ArrayEinsumStaticResource>;
  template <class U, std::size_t capacity = n_axes>
  using Vector = std::conditional_t<n_inputs == 0, std::pmr::vector<U>,
                                    ArrayEinsumVector<U, capacity>>;

 public:
  using Input = NDArray<const T>;

  EinsumPlan(Allocator allocator, std::string_view expression,
             std::span<const Input> inputs,
             std::size_t workspace_limit = kMaxAllocation,
             EinsumOptimize optimize = EinsumOptimize::kAuto,
             EinsumExecutionPolicy execution = {},
             std::optional<std::span<const std::ptrdiff_t>> output_strides = {})
    requires(n_inputs == 0)
      : EinsumPlan(allocator, inputs, execution) {
    Parse(expression);
    BindOutput(output_strides);
    Build(workspace_limit, optimize);
  }
  EinsumPlan(Allocator allocator, std::span<const std::span<const int>> labels,
             std::span<const int> output, std::span<const Input> inputs,
             std::size_t workspace_limit = kMaxAllocation,
             EinsumOptimize optimize = EinsumOptimize::kAuto,
             EinsumExecutionPolicy execution = {},
             std::optional<std::span<const std::ptrdiff_t>> output_strides = {})
    requires(n_inputs == 0)
      : EinsumPlan(allocator, inputs, execution) {
    ImportLabels(labels, output);
    BindOutput(output_strides);
    Build(workspace_limit, optimize);
  }
  // Frozen numeric recipes can vary in arity without instantiating one C++
  // path type per term. Missing steps never request a new path search.
  EinsumPlan(Origin allocator, std::span<const std::span<const int>> labels,
             std::span<const int> output,
             std::span<const std::pair<std::size_t, std::size_t>> order,
             std::span<const Input> inputs,
             std::size_t workspace_limit = kMaxAllocation,
             EinsumExecutionPolicy execution = {},
             std::optional<std::span<const std::ptrdiff_t>> output_strides = {})
      : EinsumPlan(allocator, inputs, execution) {
    ArrayRequire(inputs.size() <= std::numeric_limits<std::size_t>::digits,
                 ArrayErrorCode::kOverflow);
    ArrayRequire(order.size() == inputs.size() - 1,
                 ArrayErrorCode::kExpression);
    ImportLabels(labels, output);
    BindOutput(output_strides);
    Build(workspace_limit, EinsumOptimize::kGreedy, order);
  }
  template <std::size_t n, std::size_t axes>
  EinsumPlan(Allocator allocator, const StaticEinsumPath<T, n, axes>& path,
             std::span<const Input> inputs,
             std::size_t workspace_limit = kMaxAllocation,
             EinsumExecutionPolicy execution = {},
             std::optional<std::span<const std::ptrdiff_t>> output_strides = {})
    requires(n_inputs == 0)
      : EinsumPlan(allocator, inputs, execution) {
    ImportPath(path);
    BindOutput(output_strides);
    // A compiled path is frozen: insufficient physical workspace is rejected.
    Build(workspace_limit, EinsumOptimize::kGreedy, path.order);
  }
  template <std::size_t n, std::size_t axes>
  explicit consteval EinsumPlan(
      const StaticEinsumPath<T, n, axes>& path,
      EinsumExecutionPolicy execution = {},
      std::size_t workspace_limit = kMaxAllocation,
      std::optional<std::array<std::ptrdiff_t, axes>> strides = {},
      std::array<bool, n> conjugated = {},
      std::optional<std::span<const std::ptrdiff_t>> output_strides = {})
    requires(n_inputs == n && n_axes == axes && n > 0)
      : EinsumPlan(nullptr, execution) {
    Init(n);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const auto rank = path.ranks[i];
      ArrayRequire(rank <= axes - offset);
      auto& node = nodes_[i];
      const auto shape = std::span(path.shapes).subspan(offset, rank);
      node.input_shape.assign(shape.begin(), shape.end());
      node.input_strides.resize(rank);
      if (strides) {
        std::copy_n(strides->begin() + offset, rank,
                    node.input_strides.begin());
      } else {
        ContiguousStrides(shape, node.input_strides);
      }
      node.conjugated = conjugated[i];
      offset += rank;
    }
    ImportPath(path);
    BindOutput(output_strides);
    Build(workspace_limit, EinsumOptimize::kGreedy, path.order);
  }
  constexpr ~EinsumPlan() = default;
  EinsumPlan(const EinsumPlan&) = delete;
  EinsumPlan& operator=(const EinsumPlan&) = delete;
  constexpr std::size_t WorkspaceElements() const {
    return capacity_ + packing_;
  }
  constexpr std::size_t WorkspaceBytes() const {
    return WorkspaceElements() * sizeof(T);
  }
  constexpr std::size_t PackingBytes() const {
    return packing_ * sizeof(T);
  }
  constexpr bool IsOutputBound() const {
    return output_bound_;
  }
  constexpr BlasCapabilities BackendCapabilities() const {
    return BlasCapabilitiesFor<T>(execution_.blas);
  }
  constexpr std::span<const std::size_t> OutputShape() const {
    return output_shape_;
  }
  constexpr long double Operations() const {
    return operations_;
  }
  constexpr std::size_t Steps() const {
    return nodes_.size() - inputs_;
  }

  constexpr EinsumSchedule Schedule(std::size_t step) const {
    ArrayRequire(step < Steps(), ArrayErrorCode::kBounds);
    return nodes_[inputs_ + step].schedule;
  }

  // Side-effect-free preflight lets generated multi-term equations reject all
  // predictable errors before the first output write. Backend faults during
  // execution can still invalidate a partially written result.
  template <std::size_t r>
  BlasCapabilities ValidateExecution(std::span<const Input> inputs,
                                     NDArray<T, r> output,
                                     std::span<T> workspace,
                                     T alpha = T{1}) const {
    return ValidateBuffers(inputs, output, workspace, alpha);
  }

 private:
  template <std::size_t r>
  BlasCapabilities ValidateBuffers(std::span<const Input> inputs,
                                   NDArray<T, r> output, std::span<T> workspace,
                                   T alpha, bool storage_order = false) const {
    ArrayRequire(inputs.size() == inputs_);
    ArrayRequire(std::ranges::equal(output.shape(), output_shape_));
    ArrayRequire(
        storage_order || !output_bound_ ||
            std::ranges::equal(output.strides(), bound_output_strides_),
        ArrayErrorCode::kLayout);
    ArrayRequire(output.IsNonOverlapping(), ArrayErrorCode::kAliasing);
    ArrayRequire(workspace.size() >= WorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    workspace = workspace.first(WorkspaceElements());
    ArrayCheckScratch(workspace, output);
    for (std::size_t i = 0; i < inputs_; ++i) {
      const auto& spec = nodes_[i];
      ArrayRequire(
          std::ranges::equal(inputs[i].shape(), spec.input_shape) &&
              std::ranges::equal(inputs[i].strides(), spec.input_strides) &&
              inputs[i].IsConjugated() == spec.conjugated,
          ArrayErrorCode::kLayout);
      ArrayRequire(!output.Overlaps(inputs[i]), ArrayErrorCode::kAliasing);
      ArrayCheckScratch(workspace, inputs[i]);
    }
    if (output.Size() == 0 || alpha == T{}) {
      return {};
    }
    const auto backend = BackendCapabilities();
    for (std::size_t s = inputs_; s < nodes_.size(); ++s) {
      const auto& node = nodes_[s];
      if (node.b == kNone || !node.size || !node.k) {
        continue;
      }
      (void)ThreadingFor(node.schedule)
          .ForCurrentTeam(backend, execution_.max_threads);
#if defined(AUTOQC_USE_OPENBLAS)
      ArrayRequire(backend.backend != BlasBackend::kOpenBlas ||
                       openblas_get_num_threads() == backend.fixed_threads,
                   ArrayErrorCode::kBackend);
#endif
    }
    return backend;
  }

 public:
  template <std::size_t r>
  void Execute(std::span<const Input> inputs, NDArray<T, r> output,
               std::span<T> workspace, T alpha = T{1}, T beta = T{}) const {
    const auto backend = ValidateExecution(inputs, output, workspace, alpha);
    ExecuteValidated(inputs, output, workspace, backend, alpha, beta);
  }

  // Keep real weights real when permuting complex tensors.
  template <std::size_t r, std::floating_point Scale>
    requires std::same_as<T, std::complex<Scale>>
  void Execute(std::span<const Input> inputs, NDArray<T, r> output,
               std::span<T> workspace, Scale alpha, Scale beta) const {
    if (root_ >= inputs_) {
      Execute(inputs, output, workspace, T{alpha}, T{beta});
      return;
    }
    ValidateExecution(inputs, output, workspace, alpha);
    CopyRoot(inputs, output, workspace, alpha, beta);
  }

  // Validate one fixed binding before executing a sequence of contractions.
  // next() populates the numeric payload, then returns true, or ends the
  // sequence with false. It keeps descriptors, thread team and BLAS state
  // fixed.
  template <std::size_t r, class Next>
  void ExecuteRepeated(std::span<const Input> inputs, NDArray<T, r> output,
                       std::span<T> workspace, T alpha, T beta,
                       Next&& next) const {
    const auto backend = ValidateExecution(inputs, output, workspace, alpha);
    ExecuteRepeatedValidated(inputs, output, workspace, backend, alpha, beta,
                             next);
  }

  // The callback supplies operands, and output is consumed after it finishes.
  template <std::size_t r, class Next>
  void AccumulateRepeated(std::span<const Input> inputs, NDArray<T, r> output,
                          std::span<T> workspace, T alpha, Next&& next) const {
    const auto backend = ValidateExecution(inputs, output, workspace, alpha);
    const auto& root = nodes_[root_];
    bool keep_root = root_ >= inputs_ && output.Size() && alpha != T{} &&
                     !InStorageOrder(output.strides());
    // The root may reuse scratch from earlier nodes during a single execution.
    for (std::size_t i = inputs_; keep_root && i < root_; ++i) {
      const auto& node = nodes_[i];
      keep_root = !node.size || node.offset >= root.offset + root.size ||
                  root.offset >= node.offset + node.size;
    }
    if (!keep_root) {
      ExecuteRepeatedValidated(inputs, output, workspace, backend, alpha, T{1},
                               next);
      return;
    }
    if (!next()) {
      return;
    }
    const NDArray<T> sum(workspace.subspan(root.offset, root.size),
                         output_shape_, output_strides_);
    ExecuteValidated(inputs, sum, workspace, backend, T{1}, T{});
    ExecuteRepeatedValidated(inputs, sum, workspace, backend, T{1}, T{1}, next);
    CopyInto(sum.AsConst(), output, alpha, T{1});
  }

  // Accumulate directly into the computed root layout, including for a plan
  // bound to another output layout. The returned strides borrow this plan.
  template <class Next>
  std::span<const std::ptrdiff_t> ExecuteRepeatedInStorageOrder(
      std::span<const Input> inputs, std::span<T> output,
      std::span<T> workspace, T alpha, T beta, Next&& next) const {
    ArrayRequire(root_ >= inputs_, ArrayErrorCode::kLayout);
    const NDArray<T> view(output, output_shape_, output_strides_);
    const auto backend = ValidateBuffers(inputs, view, workspace, alpha, true);
    ExecuteRepeatedValidated(inputs, view, workspace, backend, alpha, beta,
                             next);
    return output_strides_;
  }

 private:
  template <std::size_t r, class Next>
  void ExecuteRepeatedValidated(std::span<const Input> inputs,
                                NDArray<T, r> output, std::span<T> workspace,
                                BlasCapabilities backend, T alpha, T beta,
                                Next& next) const {
    while (next()) {
      ExecuteValidated(inputs, output, workspace, backend, alpha, beta);
    }
  }

  template <std::size_t r>
  void ExecuteValidated(std::span<const Input> inputs, NDArray<T, r> output,
                        std::span<T> workspace, BlasCapabilities backend,
                        T alpha, T beta) const {
    workspace = workspace.first(WorkspaceElements());
    if (output.Size() == 0) {
      return;
    }
    if (alpha == T{}) {
      CopyInto(output, output, T{}, beta);
      return;
    }
    const bool direct = root_ >= inputs_ && InStorageOrder(output.strides());
    const auto workspace_at = [&](std::size_t offset) {
      return offset ? workspace.data() + offset : workspace.data();
    };
    const auto data = [&](std::size_t node) -> const T* {
      return node < inputs_ ? inputs[node].data()
                            : workspace_at(nodes_[node].offset);
    };
    for (std::size_t s = inputs_; s < nodes_.size(); ++s) {
      const auto& node = nodes_[s];
      const bool final = direct && s == root_;
      T* result = final ? output.data() : workspace_at(node.offset);
      const T scale = final ? alpha : T{1}, accumulate = final ? beta : T{};
      if (!node.size) {
        continue;
      }
      const T* a = data(node.a);
      if (node.b == kNone) {
        for (std::size_t i = 0; i < node.m; ++i) {
          T sum{};
          const auto base = Offset(node, 0, node.m_end, i, false);
          for (std::size_t k = 0; k < node.k; ++k) {
            const T value =
                a[base + Offset(node, node.m_end, node.axes.size(), k, false)];
            sum += nodes_[node.a].conjugated ? ArrayConjugate(value) : value;
          }
          result[i] = !final ? sum
                             : (accumulate == T{}
                                    ? scale * sum
                                    : scale * sum + accumulate * result[i]);
        }
        continue;
      }
      const T* b = data(node.b);
      if (node.k == 0) {
        for (std::size_t i = 0; i < node.size; ++i) {
          result[i] = accumulate == T{} ? scale * T{}
                                        : scale * T{} + accumulate * result[i];
        }
        continue;
      }
      const auto execute_kernel = [&](auto gemm) {
        const auto run_batch = [&](std::size_t batch, T* scratch,
                                   int pack_threads) {
          const T* pa = a + Offset(node, 0, node.batch_end, batch, false);
          const T* pb = b + Offset(node, 0, node.batch_end, batch, true);
          auto la = node.la, lb = node.lb;
          if (node.reduce_slices) {
            const auto& axis = node.axes[node.n_end];
            const auto width = node.k / axis.extent;
            for (auto i = 0UZ; i < axis.extent; ++i) {
              const auto shift = as<std::ptrdiff_t>(i);
              if (!gemm(BlasOperation::kNone, lb.operation, node.m, node.n,
                        width, scale, pa + shift * axis.a, width,
                        pb + shift * axis.b, lb.leading, i ? T{1} : accumulate,
                        result + batch * node.m * node.n, node.n)) {
                return false;
              }
            }
            return true;
          }
          const bool same = node.shared_pack && pa == pb;
          if (!la.leading) {
            Pack(node, pa, scratch, false, nodes_[node.a].conjugated,
                 pack_threads);
            pa = scratch;
            la = {BlasOperation::kNone, node.k};
          }
          if (same) {
            pb = pa;
            lb = {nodes_[node.a].conjugated != nodes_[node.b].conjugated
                      ? BlasOperation::kAdjoint
                      : BlasOperation::kTranspose,
                  node.k};
          } else if (!lb.leading) {
            T* packed = scratch + (node.la.leading ? 0 : node.m * node.k);
            Pack(node, pb, packed, true, nodes_[node.b].conjugated,
                 pack_threads);
            pb = packed;
            lb = {BlasOperation::kTranspose, node.k};
          }
          return gemm(la.operation, lb.operation, node.m, node.n, node.k, scale,
                      pa, la.leading, pb, lb.leading, accumulate,
                      result + batch * node.m * node.n, node.n);
        };
        bool ok = true;
        const auto threading =
            ThreadingFor(node.schedule)
                .ForCurrentTeam(backend, execution_.max_threads);
#ifdef _OPENMP
        if (threading.outer_threads > 1) {
#pragma omp parallel num_threads(threading.outer_threads) reduction(&& : ok)
          {
            BlasThreadScope serial_blas(backend.local_thread_override ? 1 : 0);
            T* scratch =
                workspace_at(capacity_ + as<std::size_t>(omp_get_thread_num()) *
                                             node.Packing());
#pragma omp for schedule(static)
            for (std::size_t batch = 0; batch < node.batches; ++batch) {
              ok &= run_batch(batch, scratch, 1);
            }
          }
        } else
#endif
        {
          BlasThreadScope blas_threads(
              backend.local_thread_override ? threading.blas_threads : 0);
          for (std::size_t batch = 0; batch < node.batches; ++batch) {
            ok &= run_batch(batch, workspace_at(capacity_),
                            threading.blas_threads);
          }
        }
        ArrayRequire(ok, ArrayErrorCode::kBackend);
      };
#if defined(AUTOQC_RUNTIME_SIMD)
      if constexpr (SimdCompiledIsa() != SimdIsa::kAvx512 &&
                    BlasCapabilitiesFor<T>().backend == BlasBackend::kNative &&
                    (std::is_same_v<T, float> || std::is_same_v<T, double> ||
                     std::is_same_v<T, std::complex<float>> ||
                     std::is_same_v<T, std::complex<double>>)) {
        if (node.m >= 16 && node.n >= 32 && node.k >= 32 &&
            SimdRuntimeIsa() > SimdCompiledIsa()) {
          execute_kernel(BlasRuntimeGemm<T>());
          continue;
        }
      }
#endif
      execute_kernel([](auto... args) { return BlasGemm(args...); });
    }
    if (!direct) {
      CopyRoot(inputs, output, workspace, alpha, beta);
    }
  }

  template <std::size_t r, class Scale>
  void CopyRoot(std::span<const Input> inputs, NDArray<T, r> output,
                std::span<T> workspace, Scale alpha, Scale beta) const {
    const auto& root = nodes_[root_];
    const auto storage =
        root_ < inputs_
            ? inputs[root_].Storage()
            : std::span<const T>(workspace.subspan(root.offset, root.size));
    const auto origin = root_ < inputs_ ? inputs[root_].Origin() : 0;
    const Input source(storage, output_shape_, output_strides_, origin,
                       root.conjugated);
    ArrayCopyWithThreads(source, output, alpha, beta,
                         execution_.threading == EinsumThreading::kSerial
                             ? 1
                             : execution_.max_threads);
  }

  EinsumPlan(Origin allocator, std::span<const Input> inputs,
             EinsumExecutionPolicy execution)
      : EinsumPlan(allocator, execution) {
    Init(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      auto& node = nodes_[i];
      node.input_shape.assign(inputs[i].shape().begin(),
                              inputs[i].shape().end());
      node.input_strides.assign(inputs[i].strides().begin(),
                                inputs[i].strides().end());
      node.conjugated = inputs[i].IsConjugated();
    }
  }
  constexpr EinsumPlan(Origin origin, EinsumExecutionPolicy execution)
      : resource_(origin),
        nodes_(&resource_),
        ids_(&resource_),
        extents_(&resource_),
        output_(&resource_),
        output_shape_(&resource_),
        output_strides_(&resource_),
        bound_output_strides_(&resource_),
        execution_(execution) {}
  constexpr void BindOutput(
      std::optional<std::span<const std::ptrdiff_t>> strides) {
    output_bound_ = strides.has_value();
    if (strides) {
      bound_output_strides_.assign(strides->begin(), strides->end());
    }
  }
  // A length-one axis has just one address. SliceAxis may give it
  // stride zero, while the computed root carries a dense stride.
  constexpr bool InStorageOrder(std::span<const std::ptrdiff_t> strides) const {
    for (auto i = 0UZ; i < output_.size(); ++i) {
      if (output_shape_[i] > 1 && strides[i] != output_strides_[i]) {
        return false;
      }
    }
    return true;
  }
  constexpr bool CanWriteOutput(std::size_t root) const {
    if (!output_bound_ || root == kNone || root < inputs_) {
      return false;
    }
    for (std::size_t axis = 0; axis < output_.size(); ++axis) {
      if (output_shape_[axis] > 1 &&
          Stride(nodes_[root], output_[axis]) != bound_output_strides_[axis]) {
        return false;
      }
    }
    return true;
  }
  void ImportLabels(std::span<const std::span<const int>> labels,
                    std::span<const int> output) {
    ArrayRequire(labels.size() == inputs_, ArrayErrorCode::kExpression);
    for (std::size_t i = 0; i < inputs_; ++i) {
      nodes_[i].input_labels.assign(labels[i].begin(), labels[i].end());
    }
    output_.assign(output.begin(), output.end());
  }
  template <std::size_t n, std::size_t axes>
  constexpr void ImportPath(const StaticEinsumPath<T, n, axes>& path) {
    ArrayRequire(inputs_ == n && path.output_rank <= axes);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const auto rank = path.ranks[i];
      ArrayRequire(rank == nodes_[i].input_shape.size() &&
                   rank <= axes - offset);
      ArrayRequire(std::ranges::equal(
          nodes_[i].input_shape, std::span(path.shapes).subspan(offset, rank)));
      const auto labels = std::span(path.labels).subspan(offset, rank);
      nodes_[i].input_labels.assign(labels.begin(), labels.end());
      offset += rank;
    }
    ArrayRequire(offset == axes);
    output_.assign(path.output.begin(), path.output.begin() + path.output_rank);
  }
  static constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
  struct Axis {
    std::size_t extent;
    std::ptrdiff_t a, b;
  };
  struct Node {
    constexpr Node()
      requires(n_inputs > 0)
        : Node(nullptr) {}
    constexpr explicit Node(Resource* resource)
        : input_labels(resource),
          labels(resource),
          input_shape(resource),
          shape(resource),
          input_strides(resource),
          strides(resource),
          axes(resource) {}
    Vector<int> input_labels, labels;
    Vector<std::size_t> input_shape, shape;
    Vector<std::ptrdiff_t> input_strides, strides;
    Vector<Axis> axes;
    std::size_t a = kNone, b = kNone, offset = 0, size = 0;
    std::size_t batch_end = 0, m_end = 0, n_end = 0;
    std::size_t batches = 1, m = 1, n = 1, k = 1;
    MatrixLayout la{}, lb{};
    std::size_t packing = 0;
    EinsumSchedule schedule{};
    // Response kernels still use the full packed reduction domain.
    bool reduce_slices = false;
    constexpr std::size_t Packing() const {
      return reduce_slices ? 0 : packing;
    }
    bool shared_pack = false;
    bool conjugated = false;
  };
  static constexpr bool Has(std::span<const int> labels, int label) {
    return std::find(labels.begin(), labels.end(), label) != labels.end();
  }
  static constexpr std::ptrdiff_t Stride(const Node& node, int label) {
    const auto it = std::find(node.labels.begin(), node.labels.end(), label);
    return it == node.labels.end() ? 0 : node.strides[it - node.labels.begin()];
  }
  static std::ptrdiff_t Offset(const Node& node, std::size_t begin,
                               std::size_t end, std::size_t index, bool right) {
    if (begin == end) {
      return 0;
    }
    std::ptrdiff_t offset = 0;
    while (end > begin + 1) {
      const auto& axis = node.axes[--end];
      offset +=
          (right ? axis.b : axis.a) * as<std::ptrdiff_t>(index % axis.extent);
      index /= axis.extent;
    }
    // All callers bound the ordinal by the product of the axis extents.
    const auto& axis = node.axes[begin];
    return offset + (right ? axis.b : axis.a) * as<std::ptrdiff_t>(index);
  }
  static constexpr std::size_t Count(const Node& node, std::size_t begin,
                                     std::size_t end) {
    for (auto i = begin; i < end; ++i) {
      if (!node.axes[i].extent) {
        return 0;
      }
    }
    std::size_t count = 1;
    for (; begin < end; ++begin) {
      count = ArrayMultiply(count, node.axes[begin].extent);
    }
    return count;
  }
  struct TransferRun {
    std::size_t prefix_end, length = 1;
    std::ptrdiff_t step = 0;
  };
  static TransferRun FoldTransferRun(const Node& node, std::size_t begin,
                                     std::size_t end, bool right) {
    TransferRun run{end};
    for (; run.prefix_end > begin; --run.prefix_end) {
      const auto& axis = node.axes[run.prefix_end - 1];
      if (axis.extent == 1) {
        continue;
      }
      const auto stride = right ? axis.b : axis.a;
      const auto width = as<std::ptrdiff_t>(run.length);
      if (run.length == 1) {
        run.step = stride;
      } else if (stride % width || stride / width != run.step) {
        break;
      }
      run.length *= axis.extent;
    }
    return run;
  }
  template <bool conjugated, bool scatter = false>
  static void TransferRows(const Node& node, const T* source, T* dest,
                           bool right, std::size_t first, std::size_t last) {
    const auto begin = right ? node.m_end : node.batch_end;
    const auto end = right ? node.n_end : node.m_end;
    const auto rows = FoldTransferRun(node, begin, end, right);
    const auto cols =
        FoldTransferRun(node, node.n_end, node.axes.size(), right);
    std::array<std::ptrdiff_t, 32> group_offsets;
    const auto groups = cols.prefix_end > node.n_end && last - first > 1
                            ? node.k / cols.length
                            : 0UZ;
    const bool cache_offsets = groups > 1 && groups <= group_offsets.size();
    if (cache_offsets) {
      for (std::size_t group = 0; group < groups; ++group) {
        group_offsets[group] =
            Offset(node, node.n_end, cols.prefix_end, group, right);
      }
    }
    auto row_group = first / rows.length;
    auto row = first % rows.length;
    for (auto i = first; i < last;) {
      const auto prefix =
          Offset(node, begin, rows.prefix_end, row_group, right);
      const auto stop = i + std::min(last - i, rows.length - row);
      for (; i < stop; ++i, ++row) {
        const auto base = prefix + as<std::ptrdiff_t>(row) * rows.step;
        for (std::size_t k = 0, group = 0; k < node.k;
             k += cols.length, ++group) {
          const auto offset =
              base + (cache_offsets ? group_offsets[group]
                                    : Offset(node, node.n_end, cols.prefix_end,
                                             group, right));
          const auto packed = i * node.k + k;
          for (std::size_t j = 0; j < cols.length; ++j) {
            const auto at = offset + as<std::ptrdiff_t>(j) * cols.step;
            const T value = scatter ? source[packed + j] : source[at];
            const auto mapped = conjugated ? ArrayConjugate(value) : value;
            if constexpr (scatter) {
              dest[at] += mapped;
            } else {
              dest[packed + j] = mapped;
            }
          }
        }
      }
      ++row_group;
      row = 0;
    }
  }
  static void Pack(const Node& node, const T* source, T* dest, bool right,
                   bool conjugated, [[maybe_unused]] int threads) {
    const auto rows = right ? node.n : node.m;
    const auto pack = [&](std::size_t first, std::size_t last) {
      if (conjugated) {
        TransferRows<true>(node, source, dest, right, first, last);
      } else {
        TransferRows<false>(node, source, dest, right, first, last);
      }
    };
#ifdef _OPENMP
    // Batch workers pass one and never create an inner team, even an
    // inactive one.
    if (threads > 1 && rows * node.k >= 262144 / sizeof(T)) {
      const auto chunk = rows / threads + (rows % threads != 0);
#pragma omp parallel for num_threads(threads) schedule(static)
      for (std::size_t i = 0; i < rows; i += chunk) {
        pack(i, std::min(rows, i + chunk));
      }
      return;
    }
#endif
    pack(0, rows);
  }
  static constexpr std::ptrdiff_t Fold(const Node& node, std::size_t begin,
                                       std::size_t end, bool right) {
    std::ptrdiff_t stride = 1, expected = 1;
    bool found = false;
    while (end > begin) {
      const auto& axis = node.axes[--end];
      if (axis.extent <= 1) {
        continue;
      }
      const auto actual = right ? axis.b : axis.a;
      if (!found) {
        stride = expected = actual;
        found = true;
      }
      if (actual != expected) {
        return -1;
      }
      expected = ArrayStrideProduct(expected, axis.extent);
    }
    return stride;
  }
  static constexpr MatrixLayout Layout(const Node& node, bool right,
                                       bool conjugated) {
    const auto outer = Fold(node, right ? node.m_end : node.batch_end,
                            right ? node.n_end : node.m_end, right);
    const auto inner = Fold(node, node.n_end, node.axes.size(), right);
    const auto rows = right ? node.n : node.m;
    const bool conj = conjugated && !std::is_arithmetic_v<T>;
    if (!conj && (node.k <= 1 || inner == 1) &&
        (rows <= 1 || outer >= as<std::ptrdiff_t>(node.k))) {
      return {
          right ? BlasOperation::kTranspose : BlasOperation::kNone,
          rows <= 1 ? std::max(node.k, std::size_t{1}) : std::size_t(outer)};
    }
    if ((rows <= 1 || outer == 1) &&
        (node.k <= 1 || inner >= as<std::ptrdiff_t>(rows))) {
      if (right && conj) {
        return {};
      }
      return {
          right  ? BlasOperation::kNone
          : conj ? BlasOperation::kAdjoint
                 : BlasOperation::kTranspose,
          node.k <= 1 ? std::max(rows, std::size_t{1}) : std::size_t(inner)};
    }
    // A conjugated row-major right operand is directly a BLAS adjoint.
    if (right && conj && (node.k <= 1 || inner == 1) &&
        (rows <= 1 || outer >= as<std::ptrdiff_t>(node.k))) {
      return {BlasOperation::kAdjoint, rows <= 1
                                           ? std::max(node.k, std::size_t{1})
                                           : std::size_t(outer)};
    }
    return {};
  }
  constexpr EinsumSchedule SelectSchedule(const Node& node,
                                          std::size_t available) const {
    EinsumSchedule best{};
    if (node.b == kNone || !node.size || !node.k) {
      return best;
    }
    const auto mode = execution_.threading;
    const auto backend = BackendCapabilities();
    const long double work = 2.L * node.m * node.n * node.k;
    const long double pack = 4.L * node.Packing();
    bool supported = backend.SupportsThreads(1);
    long double cost = supported ? node.batches * (work + pack)
                                 : std::numeric_limits<long double>::infinity();
    // shortcut: fixed startup estimate; calibrate per machine before wider
    // use.
    [[maybe_unused]] constexpr long double overhead = 65536;
    [[maybe_unused]] const auto consider =
        [&](EinsumThreading kind, int threads, long double predicted) {
          if (mode != EinsumThreading::kAuto && mode != kind) {
            return;
          }
          if (kind == EinsumThreading::kBatch &&
              node.Packing() > available / threads) {
            return;
          }
          if (predicted < cost || (mode == kind && threads > best.threads)) {
            best = {kind, threads};
            cost = predicted;
            supported = true;
          }
        };
    for (int p = 2; p <= execution_.max_threads;) {
#ifdef _OPENMP
      const int workers = int(std::min(as<std::size_t>(p), node.batches));
      if (workers > 1 && backend.SupportsThreads(1) &&
          backend.concurrent_calls == BlasSupport::kSupported) {
        const auto batches_per_worker = (node.batches + workers - 1) / workers;
        consider(EinsumThreading::kBatch, workers,
                 batches_per_worker * (work + pack) + overhead);
      }
#endif
      if (backend.local_thread_override) {
        consider(EinsumThreading::kGemm, p,
                 node.batches * (work / p + pack + overhead * (1 + .1L * p)));
      }
      if (p == execution_.max_threads) {
        break;
      }
      p = p > execution_.max_threads / 2 ? execution_.max_threads : p * 2;
    }
    const int fixed = backend.fixed_threads;
    if (!backend.local_thread_override && fixed > 1 &&
        fixed <= execution_.max_threads) {
      consider(
          EinsumThreading::kGemm, fixed,
          node.batches * (work / fixed + pack + overhead * (1 + .1L * fixed)));
    }
    ArrayRequire(supported, ArrayErrorCode::kBackend);
    return best;
  }
  constexpr void Init(std::size_t count) {
    ArrayRequire(execution_.max_threads > 0);
    ArrayRequire(BlasCapabilitiesCompatible(execution_.blas),
                 ArrayErrorCode::kBackend);
    ArrayRequire(execution_.threading == EinsumThreading::kAuto ||
                     execution_.threading == EinsumThreading::kSerial ||
                     execution_.threading == EinsumThreading::kBatch ||
                     execution_.threading == EinsumThreading::kGemm,
                 ArrayErrorCode::kBackend);
    ArrayRequire(count > 0 && (n_inputs == 0 || count == n_inputs),
                 ArrayErrorCode::kExpression);
    inputs_ = count;
    nodes_.reserve(ArrayMultiply(inputs_, 3));
    for (std::size_t i = 0; i < count; ++i) {
      nodes_.emplace_back(&resource_);
    }
  }
  constexpr void Parse(std::string_view expression) {
    std::size_t operand = 0;
    bool explicit_output = false;
    for (std::size_t i = 0; i < expression.size();) {
      char c = expression[i++];
      if (c == ' ' || c == '\t' || c == '\n') {
        continue;
      }
      if (c == '-' && i < expression.size() && expression[i] == '>') {
        ArrayRequire(!explicit_output && operand + 1 == inputs_,
                     ArrayErrorCode::kExpression);
        explicit_output = true;
        ++i;
        continue;
      }
      if (c == ',') {
        ArrayRequire(!explicit_output && ++operand < inputs_,
                     ArrayErrorCode::kExpression);
        continue;
      }
      auto& labels = explicit_output ? output_ : nodes_[operand].input_labels;
      if (c == '.' && i + 1 < expression.size() &&
          expression.substr(i, 2) == "..") {
        ArrayRequire(!Has(labels, -1), ArrayErrorCode::kExpression);
        labels.push_back(-1);
        i += 2;
      } else {
        ArrayRequire((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'),
                     ArrayErrorCode::kExpression);
        labels.push_back(c);
      }
    }
    ArrayRequire(operand + 1 == inputs_, ArrayErrorCode::kExpression);
    std::size_t ellipsis = 0;
    for (std::size_t i = 0; i < inputs_; ++i) {
      const auto& labels = nodes_[i].input_labels;
      const bool ell = Has(labels, -1);
      ArrayRequire(!ell || !nodes_[i].input_shape.empty(),
                   ArrayErrorCode::kExpression);
      const auto named = labels.size() - ell;
      ArrayRequire(ell ? nodes_[i].input_shape.size() >= named
                       : nodes_[i].input_shape.size() == named);
      ellipsis = std::max(ellipsis, nodes_[i].input_shape.size() - named);
    }
    ArrayRequire(
        ellipsis <= as<std::size_t>(std::numeric_limits<int>::max() - 128),
        ArrayErrorCode::kOverflow);
    const auto expand = [&](Vector<int>& labels, std::size_t rank) {
      const auto it = std::find(labels.begin(), labels.end(), -1);
      if (it == labels.end()) {
        return;
      }
      const auto pos = std::size_t(it - labels.begin()),
                 count = rank - (labels.size() - 1);
      labels.erase(it);
      for (std::size_t j = 0; j < count; ++j) {
        labels.insert(labels.begin() + pos + j,
                      int(128 + ellipsis - count + j));
      }
    };
    for (std::size_t i = 0; i < inputs_; ++i) {
      expand(nodes_[i].input_labels, nodes_[i].input_shape.size());
    }
    if (explicit_output) {
      ArrayRequire(output_.size() != 1 || output_[0] != -1 || ellipsis != 0,
                   ArrayErrorCode::kExpression);
      expand(output_, output_.size() - Has(output_, -1) + ellipsis);
    } else {
      for (std::size_t j = 0; j < ellipsis; ++j) {
        output_.push_back(as<int>(128 + j));
      }
      for (int label = 'A'; label <= 'z'; ++label) {
        std::size_t count = 0;
        for (std::size_t i = 0; i < inputs_; ++i) {
          count += std::count(nodes_[i].input_labels.begin(),
                              nodes_[i].input_labels.end(), label);
        }
        if (count == 1) {
          output_.push_back(label);
        }
      }
    }
  }
  constexpr Vector<std::size_t, n_inputs> Prepare() {
    for (std::size_t i = 0; i < inputs_; ++i) {
      auto& leaf = nodes_[i];
      ArrayRequire(leaf.input_labels.size() == leaf.input_shape.size());
      for (std::size_t axis = 0; axis < leaf.input_shape.size(); ++axis) {
        const int label = leaf.input_labels[axis];
        const auto dim = leaf.input_shape[axis];
        auto it = std::find(ids_.begin(), ids_.end(), label);
        if (it == ids_.end()) {
          ids_.push_back(label);
          extents_.push_back(dim);
        } else {
          auto& extent = extents_[it - ids_.begin()];
          ArrayRequire(dim == extent || dim == 1 || extent == 1);
          if (extent == 1) {
            extent = dim;
          }
        }
        for (std::size_t previous = 0; previous < axis; ++previous) {
          if (leaf.input_labels[previous] == label) {
            ArrayRequire(leaf.input_shape[previous] == dim);
          }
        }
      }
    }
    for (std::size_t i = 0; i < output_.size(); ++i) {
      ArrayRequire(Has(ids_, output_[i]) &&
                       !Has(std::span(output_).first(i), output_[i]),
                   ArrayErrorCode::kExpression);
      output_shape_.push_back(Extent(output_[i]));
    }
    for (std::size_t i = 0; i < inputs_; ++i) {
      auto& leaf = nodes_[i];
      for (std::size_t axis = 0; axis < leaf.input_labels.size(); ++axis) {
        const auto label = leaf.input_labels[axis];
        const auto it =
            std::find(leaf.labels.begin(), leaf.labels.end(), label);
        const auto stride =
            leaf.input_shape[axis] == 1 ? 0 : leaf.input_strides[axis];
        if (it == leaf.labels.end()) {
          leaf.labels.push_back(label);
          leaf.strides.push_back(stride);
          leaf.shape.push_back(Extent(label));
        } else {
          leaf.strides[it - leaf.labels.begin()] =
              ArrayAdd(leaf.strides[it - leaf.labels.begin()], stride);
        }
      }
      leaf.size = ArrayProduct(leaf.shape);
      (void)ArrayMultiply(leaf.size, sizeof(T));
    }
    (void)ArrayMultiply(ArrayProduct(output_shape_), sizeof(T));
    Vector<std::size_t, n_inputs> active(&resource_);
    for (std::size_t i = 0; i < inputs_; ++i) {
      Vector<int> keep(&resource_);
      for (auto label : nodes_[i].labels) {
        bool needed = Has(output_, label);
        for (std::size_t j = 0; j < inputs_; ++j) {
          if (i != j) {
            needed |= Has(nodes_[j].labels, label);
          }
        }
        if (needed) {
          keep.push_back(label);
        }
      }
      if (keep.size() == nodes_[i].labels.size()) {
        active.push_back(i);
        continue;
      }
      const auto index = nodes_.size();
      auto& node = nodes_.emplace_back(&resource_);
      node.a = i;
      node.labels = std::move(keep);
      for (auto label : node.labels) {
        node.axes.push_back({Extent(label), Stride(nodes_[i], label), 0});
      }
      node.m_end = node.axes.size();
      for (auto label : nodes_[i].labels) {
        if (!Has(node.labels, label)) {
          node.axes.push_back({Extent(label), Stride(nodes_[i], label), 0});
        }
      }
      node.m = Count(node, 0, node.m_end);
      node.k = Count(node, node.m_end, node.axes.size());
      Dense(node);
      active.push_back(index);
      operations_ += as<long double>(node.m) * node.k;
    }
    return active;
  }
  constexpr void Build(std::size_t workspace_limit, EinsumOptimize optimize,
                       std::span<const std::pair<std::size_t, std::size_t>>
                           supplied_order = {}) {
    auto active = Prepare();
    if (output_bound_) {
      ArrayRequire(bound_output_strides_.size() == output_shape_.size(),
                   ArrayErrorCode::kLayout);
      ArrayRequire(
          ArrayIsNonOverlapping(output_shape_, bound_output_strides_,
                                ArrayProduct(output_shape_), sizeof(T)),
          ArrayErrorCode::kAliasing);
    }
    const auto binary_begin = nodes_.size();
    const auto unary_cost = operations_;
    const auto computed =
        supplied_order.empty()
            ? OptimalOrder(active, optimize)
            : Vector<std::pair<std::size_t, std::size_t>, n_inputs>(&resource_);
    const auto order =
        supplied_order.empty()
            ? std::span<const std::pair<std::size_t, std::size_t>>(computed)
            : supplied_order;
    ArrayRequire(order.empty() || order.size() == active.size() - 1,
                 ArrayErrorCode::kExpression);
    Vector<std::size_t, n_inputs> masks(&resource_);
    if (!order.empty()) {
      for (std::size_t i = 0; i < active.size(); ++i) {
        masks.push_back(std::size_t{1} << i);
      }
    }
    std::size_t step = 0;
    while (active.size() > 1) {
      std::size_t best_i = 0, best_j = 1;
      long double best = std::numeric_limits<long double>::infinity();
      bool connected = false;
      if (order.empty()) {
        for (std::size_t i = 0; i < active.size(); ++i) {
          for (std::size_t j = i + 1; j < active.size(); ++j) {
            const auto& a = nodes_[active[i]];
            const auto& b = nodes_[active[j]];
            bool shared = false;
            long double cost = 1;
            for (auto label : a.labels) {
              cost *= Extent(label);
              shared |= Has(b.labels, label);
            }
            for (auto label : b.labels) {
              if (!Has(a.labels, label)) {
                cost *= Extent(label);
              }
            }
            if ((shared && !connected) ||
                (shared == connected && cost < best)) {
              best = cost;
              best_i = i;
              best_j = j;
              connected = shared;
            }
          }
        }
      }
      if (!order.empty()) {
        best_i = std::find(masks.begin(), masks.end(), order[step].first) -
                 masks.begin();
        best_j = std::find(masks.begin(), masks.end(), order[step].second) -
                 masks.begin();
        ArrayRequire(
            best_i < masks.size() && best_j < masks.size() && best_i != best_j,
            ArrayErrorCode::kExpression);
        masks[best_i] |= masks[best_j];
        masks.erase(masks.begin() + best_j);
        ++step;
      }
      Contract(active, best_i, best_j);
    }
    AssignWorkspace(active.front());
    if (WorkspaceElements() > workspace_limit / sizeof(T) && inputs_ > 1 &&
        optimize != EinsumOptimize::kGreedy) {
      nodes_.erase(nodes_.begin() + binary_begin, nodes_.end());
      active.clear();
      for (std::size_t i = 0; i < inputs_; ++i) {
        active.push_back(i);
      }
      for (std::size_t i = inputs_; i < binary_begin; ++i) {
        active[nodes_[i].a] = i;
      }
      operations_ = unary_cost;
      packing_ = 0;
      BudgetOrder(active, workspace_limit / sizeof(T));
    }
    root_ = active.front();
    for (auto label : output_) {
      output_strides_.push_back(Stride(nodes_[root_], label));
    }
    if (output_bound_ && ArrayProduct(output_shape_) == 0) {
      operations_ = 0;
      return;
    }
    ArrayRequire(capacity_ <= workspace_limit / sizeof(T),
                 ArrayErrorCode::kWorkspace);
    packing_ = 0;
    for (std::size_t i = inputs_; i < nodes_.size(); ++i) {
      auto& node = nodes_[i];
      node.schedule =
          SelectSchedule(node, workspace_limit / sizeof(T) - capacity_);
      const auto copies = node.schedule.threading == EinsumThreading::kBatch
                              ? node.schedule.threads
                              : 1;
      packing_ = std::max(packing_, ArrayMultiply(node.Packing(), copies));
    }
    ArrayRequire(WorkspaceBytes() <= workspace_limit,
                 ArrayErrorCode::kWorkspace);
  }
  constexpr void Contract(Vector<std::size_t, n_inputs>& active, std::size_t i,
                          std::size_t j) {
    const auto ai = active[i], bi = active[j], index = nodes_.size();
    auto& node = nodes_.emplace_back(&resource_);
    node.a = ai;
    node.b = bi;
    const auto needed = [&](int label) {
      return Has(output_, label) ||
             std::ranges::any_of(active, [&](auto other) {
               return other != ai && other != bi &&
                      Has(nodes_[other].labels, label);
             });
    };
    const auto add = [&](int label, bool output_label) {
      node.axes.push_back({Extent(label), Stride(nodes_[ai], label),
                           Stride(nodes_[bi], label)});
      if (output_label) {
        node.labels.push_back(label);
      }
    };
    for (auto label : nodes_[ai].labels) {
      if (Has(nodes_[bi].labels, label) && needed(label)) {
        add(label, true);
      }
    }
    node.batch_end = node.axes.size();
    for (auto label : nodes_[ai].labels) {
      if (!Has(nodes_[bi].labels, label)) {
        add(label, true);
      }
    }
    node.m_end = node.axes.size();
    for (auto label : nodes_[bi].labels) {
      if (!Has(nodes_[ai].labels, label)) {
        add(label, true);
      }
    }
    node.n_end = node.axes.size();
    for (auto label : nodes_[ai].labels) {
      if (Has(nodes_[bi].labels, label) && !needed(label)) {
        add(label, false);
      }
    }
    node.batches = Count(node, 0, node.batch_end);
    node.m = Count(node, node.batch_end, node.m_end);
    node.n = Count(node, node.m_end, node.n_end);
    node.k = Count(node, node.n_end, node.axes.size());
    for (auto size : {node.m, node.n, node.k}) {
      ArrayRequire(size <= as<std::size_t>(std::numeric_limits<int>::max()),
                   ArrayErrorCode::kOverflow);
    }
    if constexpr (std::is_arithmetic_v<T>) {
      if (active.size() == 2 && output_bound_ && node.n_end == output_.size() &&
          node.m > 1 && node.n > 1 && node.batches) {
        const auto labels = std::span<const int>(node.labels);
        const auto output = std::span<const int>(output_);
        const auto m = node.m_end - node.batch_end;
        const auto n = node.n_end - node.m_end;
        std::size_t stride = 1;
        bool dense = true;
        for (auto axis = output.size(); axis-- > 0;) {
          dense &= output_shape_[axis] <= 1 ||
                   bound_output_strides_[axis] == as<std::ptrdiff_t>(stride);
          stride *= output_shape_[axis];
        }
        if (dense &&
            std::ranges::equal(output.first(node.batch_end),
                               labels.first(node.batch_end)) &&
            std::ranges::equal(output.subspan(node.batch_end, n),
                               labels.subspan(node.m_end, n)) &&
            std::ranges::equal(output.last(m),
                               labels.subspan(node.batch_end, m))) {
          // Keep the batch and K axes in order while computing B^T A^T.
          const auto transpose = [&](auto& values) {
            std::rotate(values.begin() + node.batch_end,
                        values.begin() + node.m_end,
                        values.begin() + node.n_end);
          };
          transpose(node.axes);
          transpose(node.labels);
          for (auto& axis : node.axes) {
            std::swap(axis.a, axis.b);
          }
          std::swap(node.a, node.b);
          std::swap(node.m, node.n);
          node.m_end = node.batch_end + n;
        }
      }
    }
    node.la = Layout(node, false, nodes_[node.a].conjugated);
    node.lb = Layout(node, true, nodes_[node.b].conjugated);
    // Packed rows can adopt the requested output order. Leave row groups
    // that already map to BLAS unchanged.
    if (active.size() == 2 &&
        ((!node.la.leading && !node.lb.leading) ||
         (output_bound_ && (!node.la.leading || !node.lb.leading)))) {
      bool grouped = true;
      std::size_t begin = 0;
      for (auto end : {node.batch_end, node.m_end, node.n_end}) {
        for (auto i = begin; i < end; ++i) {
          const auto pos = std::size_t(
              std::find(node.labels.begin(), node.labels.end(), output_[i]) -
              node.labels.begin());
          grouped &= pos >= begin && pos < end;
          if (i >= node.batch_end && pos != i) {
            grouped &= i < node.m_end ? !node.la.leading : !node.lb.leading;
          }
        }
        begin = end;
      }
      if (grouped) {
        for (std::size_t i = 0; i < node.labels.size(); ++i) {
          const auto pos =
              std::size_t(std::find(node.labels.begin() + i, node.labels.end(),
                                    output_[i]) -
                          node.labels.begin());
          std::rotate(node.labels.begin() + i, node.labels.begin() + pos,
                      node.labels.begin() + pos + 1);
          std::rotate(node.axes.begin() + i, node.axes.begin() + pos,
                      node.axes.begin() + pos + 1);
        }
      }
    }
    if (output_bound_ && node.axes.size() - node.n_end == 2 && node.k > 1 &&
        (!node.la.leading || !node.lb.leading)) {
      const auto packing_rows = [&](MatrixLayout left, MatrixLayout right) {
        return (left.leading ? 0UZ : node.m) + (right.leading ? 0UZ : node.n);
      };
      // Both operands must follow the same reduction order. Try the alternate
      // order only if it reduces the number of values to pack.
      auto& first = node.axes[node.n_end];
      auto& last = node.axes.back();
      std::swap(first, last);
      const auto la = Layout(node, false, nodes_[node.a].conjugated);
      const auto lb = Layout(node, true, nodes_[node.b].conjugated);
      if (packing_rows(la, lb) < packing_rows(node.la, node.lb)) {
        node.la = la;
        node.lb = lb;
      } else {
        std::swap(first, last);
      }
    }
    // Leading free axes of A have zero stride in B. Splitting them off as
    // batches exposes a direct GEMM for layouts such as ikpq,kj->ipqj.
    if (!node.la.leading && node.lb.leading && node.m && node.n && node.k &&
        node.batches) {
      const auto begin = node.batch_end, rows = node.m;
      // Keep thin suffixes packed when a batch cannot amortize a GEMM call.
      constexpr auto min_panel = 32768UZ / sizeof(T);
      const auto min_rows = std::max(node.n, 1 + (min_panel - 1) / node.k);
      for (auto cut = begin + 1; cut < node.m_end; ++cut) {
        const auto suffix = Count(node, cut, node.m_end);
        if (suffix < min_rows) {
          break;
        }
        node.batch_end = cut;
        node.m = suffix;
        const auto left = Layout(node, false, nodes_[node.a].conjugated);
        if (left.leading &&
            left.leading <= as<std::size_t>(std::numeric_limits<int>::max())) {
          node.la = left;
          node.batches = ArrayMultiply(node.batches, rows / suffix);
          break;
        }
        node.batch_end = begin;
        node.m = rows;
      }
    }
    for (auto leading : {node.la.leading, node.lb.leading}) {
      ArrayRequire(leading <= as<std::size_t>(std::numeric_limits<int>::max()),
                   ArrayErrorCode::kOverflow);
    }
    Dense(node);
    const auto pack_a = node.la.leading ? 0 : ArrayMultiply(node.m, node.k);
    // Input pointers can change on rebind. Prove layout equality here and
    // check addresses per batch, retaining workspace for distinct inputs.
    if (!node.la.leading && !node.lb.leading &&
        node.m_end - node.batch_end == node.n_end - node.m_end) {
      node.shared_pack = true;
      for (auto i = node.batch_end; i < node.m_end; ++i) {
        const auto& x = node.axes[i];
        const auto& y = node.axes[node.m_end + i - node.batch_end];
        node.shared_pack &= x.extent == y.extent && x.a == y.b;
      }
      for (auto i = node.n_end; i < node.axes.size(); ++i) {
        node.shared_pack &= node.axes[i].a == node.axes[i].b;
      }
    }
    const auto pack_b = node.lb.leading ? 0 : ArrayMultiply(node.n, node.k);
    node.packing = ArraySizeAdd(pack_a, pack_b);
    // ikpq,ipqj->kj: consume contiguous k-by-pq strips without a copy.
    if (pack_a && !pack_b && node.n && node.axes.size() > node.n_end + 1 &&
        !nodes_[node.a].conjugated) {
      const auto chunks = node.axes[node.n_end].extent;
      const auto width = node.k / chunks;
      node.reduce_slices =
          chunks > 1 && width >= node.n &&
          pack_a / chunks >= 32768 / sizeof(T) &&
          Fold(node, node.batch_end, node.m_end, false) ==
              as<std::ptrdiff_t>(width) &&
          Fold(node, node.n_end + 1, node.axes.size(), false) == 1;
    }
    packing_ = std::max(packing_, node.Packing());
    operations_ += 2.L * node.batches * node.m * node.n * node.k;
    active[i] = index;
    active.erase(active.begin() + j);
  }
  // Only invoked when the ordinary path exceeds the byte budget. Test real
  // layouts and workspace placement, including packing, not just tensor sizes.
  constexpr void BudgetOrder(Vector<std::size_t, n_inputs>& active,
                             std::size_t limit) {
    using Pair = std::pair<std::size_t, std::size_t>;
    Vector<Pair, n_inputs> path(&resource_), best(&resource_);
    path.reserve(active.size() - 1);
    best.reserve(active.size() - 1);
    long double best_cost = std::numeric_limits<long double>::infinity();
    // shortcut: bounded recovery search; use Pareto/layout DP if larger
    // memory-constrained networks need a globally optimal feasibility search.
    std::size_t remaining = active.size() <= 12 ? 8192 : 0;
    const auto search = [&](auto&& self) -> void {
      if (operations_ >= best_cost) {
        return;
      }
      if (active.size() == 1) {
        best = path;
        best_cost = operations_;
        return;
      }
      for (std::size_t i = 0; i < active.size(); ++i) {
        for (std::size_t j = 0; j < active.size(); ++j) {
          if (i == j) {
            continue;
          }
          if (!remaining) {
            return;
          }
          --remaining;
          const auto ai = active[i], bi = active[j], count = nodes_.size();
          const auto previous_cost = operations_;
          const auto previous_packing = packing_;
          bool contracted = false;
          try {
            Contract(active, i, j);
            contracted = true;
            AssignWorkspace(active.size() == 1 ? active.front() : kNone);
            if (WorkspaceElements() <= limit) {
              path.emplace_back(i, j);
              self(self);
              path.pop_back();
            }
          } catch (const ArrayError& error) {
            if (error.Code() != ArrayErrorCode::kOverflow) {
              throw;
            }
          }
          if (contracted) {
            active.insert(active.begin() + j, bi);
            active[i] = ai;
          }
          nodes_.erase(nodes_.begin() + count, nodes_.end());
          operations_ = previous_cost;
          packing_ = previous_packing;
        }
      }
    };
    search(search);
    ArrayRequire(!best.empty(), ArrayErrorCode::kWorkspace);
    for (auto [i, j] : best) {
      Contract(active, i, j);
    }
    AssignWorkspace(active.front());
  }
  // Exhaustive subset DP minimizes FLOPs; intermediate liveness breaks ties.
  // Auto bounds planning cost at ten operands; larger networks use greedy.
  constexpr Vector<std::pair<std::size_t, std::size_t>, n_inputs> OptimalOrder(
      std::span<const std::size_t> active, EinsumOptimize optimize,
      long double* cost = nullptr) {
    using Pair = std::pair<std::size_t, std::size_t>;
    Vector<Pair, n_inputs> order(&resource_);
    ArrayRequire(optimize == EinsumOptimize::kAuto ||
                     optimize == EinsumOptimize::kGreedy ||
                     optimize == EinsumOptimize::kDynamicProgramming,
                 ArrayErrorCode::kExpression);
    if (active.size() < 2 || optimize == EinsumOptimize::kGreedy ||
        (optimize == EinsumOptimize::kAuto && active.size() > 10)) {
      return order;
    }
    ArrayRequire(active.size() <= 12, ArrayErrorCode::kWorkspace);
    const std::size_t count = std::size_t{1} << active.size();
    Vector<ArrayEinsumPathState, std::size_t{1} << n_inputs> states(
        count, ArrayEinsumPathState{}, &resource_);
    Vector<std::size_t> occurrence(ids_.size(), 0, &resource_);
    Vector<bool> output_label(ids_.size(), false, &resource_);
    for (std::size_t label = 0; label < ids_.size(); ++label) {
      output_label[label] = Has(output_, ids_[label]);
      for (std::size_t i = 0; i < active.size(); ++i) {
        if (Has(nodes_[active[i]].labels, ids_[label])) {
          occurrence[label] |= std::size_t{1} << i;
        }
      }
    }
    const auto live = [&](std::size_t mask, std::size_t label) {
      return (occurrence[label] & mask) &&
             (output_label[label] || (occurrence[label] & ~mask));
    };
    const auto product = [&](std::size_t a, std::size_t b) {
      long double size = 1;
      for (std::size_t label = 0; label < ids_.size(); ++label) {
        if (live(a, label) || live(b, label)) {
          size *= extents_[label];
        }
      }
      return size;
    };
    for (std::size_t i = 0; i < active.size(); ++i) {
      auto& state = states[std::size_t{1} << i];
      state.cost = 0;
      state.size = active[i] < inputs_ ? 0 : nodes_[active[i]].size;
      state.peak = state.size;
    }
    ArrayOptimizeEinsumPath(states, kMaxAllocation / sizeof(T), product);
    order.resize(active.size() - 1);
    std::size_t step = 0;
    ArrayEmitEinsumPath(states, count - 1, order, step);
    if (cost) {
      *cost += states.back().cost;
    }
    return order;
  }
  constexpr std::size_t Extent(int label) const {
    return extents_[std::find(ids_.begin(), ids_.end(), label) - ids_.begin()];
  }
  constexpr void Dense(Node& node) {
    for (auto label : node.labels) {
      node.shape.push_back(Extent(label));
    }
    node.strides.resize(node.shape.size());
    ContiguousStrides(node.shape, node.strides);
    node.size = ArrayProduct(node.shape);
    (void)ArrayMultiply(node.size, sizeof(T));
  }
  constexpr void AssignWorkspace(std::size_t root) {
    capacity_ = 0;
    if (output_bound_ && ArrayProduct(output_shape_) == 0) {
      packing_ = 0;
      return;
    }
    struct Block {
      std::size_t offset, size;
    };
    Vector<Block, 3 * n_inputs> free(&resource_);
    const auto release = [&](std::size_t index) {
      if (index < inputs_ || index == kNone || !nodes_[index].size) {
        return;
      }
      free.push_back({nodes_[index].offset, nodes_[index].size});
      std::sort(free.begin(), free.end(),
                [](auto a, auto b) { return a.offset < b.offset; });
      for (std::size_t i = 1; i < free.size();) {
        if (free[i - 1].offset + free[i - 1].size == free[i].offset) {
          free[i - 1].size += free[i].size;
          free.erase(free.begin() + i);
        } else {
          ++i;
        }
      }
    };
    for (std::size_t i = inputs_; i < nodes_.size(); ++i) {
      auto& node = nodes_[i];
      if (i == root && CanWriteOutput(root)) {
        node.offset = 0;
        release(node.a);
        release(node.b);
        continue;
      }
      auto block = std::find_if(free.begin(), free.end(),
                                [&](auto b) { return b.size >= node.size; });
      if (block == free.end()) {
        node.offset = capacity_;
        capacity_ = ArraySizeAdd(capacity_, node.size);
      } else {
        node.offset = block->offset;
        block->offset += node.size;
        block->size -= node.size;
      }
      release(node.a);
      release(node.b);
    }
    (void)ArrayMultiply(ArraySizeAdd(capacity_, packing_), sizeof(T));
  }
  template <class U, std::size_t... ranks>
  friend consteval auto MakeEinsumPath(
      std::string_view equation,
      const std::array<std::size_t, ranks>&... shapes);
  template <class, std::size_t, std::size_t>
  friend struct EinsumDerivative;
  Resource resource_;
  Vector<Node, 3 * n_inputs> nodes_;
  Vector<int> ids_;
  Vector<std::size_t> extents_;
  Vector<int> output_;
  Vector<std::size_t> output_shape_;
  Vector<std::ptrdiff_t> output_strides_;
  Vector<std::ptrdiff_t> bound_output_strides_;
  bool output_bound_ = false;
  std::size_t inputs_ = 0, root_ = 0, capacity_ = 0, packing_ = 0;
  EinsumExecutionPolicy execution_;
  long double operations_ = 0;
};

// Compile-time and runtime paths share parsing, validation and logical DP.
template <class T, std::size_t... ranks>
consteval auto MakeEinsumPath(std::string_view equation,
                              const std::array<std::size_t, ranks>&... shapes) {
  constexpr auto n = sizeof...(ranks), axes = (ranks + ... + 0);
  StaticEinsumPath<T, n, axes> path;
  path.ranks = {ranks...};
  // Parsing temporarily needs one extra slot for a zero-width ellipsis.
  EinsumPlan<T, n, axes + 1> plan(nullptr, {});
  plan.Init(n);
  const std::array<std::span<const std::size_t>, n> dims{shapes...};
  for (std::size_t i = 0; i < n; ++i) {
    (void)ArrayMultiply(ArrayProduct(dims[i]), sizeof(T));
    auto& node = plan.nodes_[i];
    node.input_shape.assign(dims[i].begin(), dims[i].end());
    node.input_strides.resize(dims[i].size());
  }
  plan.Parse(equation);
  const auto active = plan.Prepare();
  path.operations = plan.operations_;
  const auto order = plan.OptimalOrder(
      active, EinsumOptimize::kDynamicProgramming, &path.operations);
  std::copy(order.begin(), order.end(), path.order.begin());
  std::size_t offset = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto& node = plan.nodes_[i];
    std::copy(node.input_shape.begin(), node.input_shape.end(),
              path.shapes.begin() + offset);
    std::copy(node.input_labels.begin(), node.input_labels.end(),
              path.labels.begin() + offset);
    offset += path.ranks[i];
  }
  path.output_rank = plan.output_.size();
  std::copy(plan.output_.begin(), plan.output_.end(), path.output.begin());
  return path;
}

template <class T, std::size_t n, std::size_t axes>
consteval auto MakeEinsumPlan(
    const StaticEinsumPath<T, n, axes>& path,
    EinsumExecutionPolicy execution = {},
    std::size_t workspace_limit = kMaxAllocation,
    std::type_identity_t<std::optional<std::array<std::ptrdiff_t, axes>>>
        strides = {},
    std::array<bool, n> conjugated = {},
    std::optional<std::span<const std::ptrdiff_t>> output_strides = {}) {
  return EinsumPlan<T, n, axes>(path, execution, workspace_limit, strides,
                                conjugated, output_strides);
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_EINSUM_HPP
