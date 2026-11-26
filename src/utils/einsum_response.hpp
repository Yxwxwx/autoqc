#ifndef AUTOQC_UTILS_EINSUM_RESPONSE_HPP
#define AUTOQC_UTILS_EINSUM_RESPONSE_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

#include "utils/autodiff.hpp"
#include "utils/einsum.hpp"

namespace autoqc {

template <DerivativeScalar T>
static void CheckEinsumDerivativeBuffers(
    std::span<const NDArray<const T>> inputs,
    std::span<const std::span<const T>> reads,
    std::span<const std::span<T>> writes,
    std::span<const std::byte> control = {}) {
  for (std::size_t i = 0; i < writes.size(); ++i) {
    const auto out = writes[i];
    const auto check = [&](const auto& range) {
      ArrayRequire(
          !ArrayRangesOverlap(
              out.data(), ArrayMultiply(out.size(), sizeof(T)), range.data(),
              ArrayMultiply(range.size(), sizeof(*range.data()))),
          ArrayErrorCode::kAliasing);
    };
    check(inputs);
    check(reads);
    check(writes);
    check(control);
    for (const auto input : inputs) {
      check(input.Storage());
      check(input.shape());
      check(input.strides());
    }
    for (const auto read : reads) {
      check(read);
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (i + 1 < writes.size() && out.data() == writes[j].data() &&
          out.size() == writes[j].size()) {
        continue;
      }
      check(writes[j]);
    }
  }
}

// Optional derivative execution of the existing immutable contraction tree.
// This borrows its nodes, never rebuilds a path or allocates metadata.
// Retaining every intermediate is deliberate; the caller admits this resident
// capacity.
template <class T, std::size_t n_inputs, std::size_t axes>
struct EinsumDerivative {
  using Plan = EinsumPlan<T, n_inputs, axes>;
  using Input = typename Plan::Input;
  const Plan& plan;
  std::span<const Input> values;

  std::size_t Prefix(std::size_t end, bool leaves = false) const {
    std::size_t result = 0;
    for (std::size_t i = leaves ? 0 : plan.inputs_; i < end; ++i) {
      result = ArraySizeAdd(
          result, leaves ? values[i].Storage().size() : plan.nodes_[i].size);
    }
    return result;
  }
  void ValidateInputs() const {
    ArrayRequire(values.size() == plan.inputs_, ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < values.size(); ++i) {
      const auto& node = plan.nodes_[i];
      const auto source = values[i];
      ArrayRequire(
          std::ranges::equal(source.shape(), node.input_shape) &&
              std::ranges::equal(source.strides(), node.input_strides) &&
              source.IsConjugated() == node.conjugated,
          ArrayErrorCode::kLayout);
      // Recheck borrowed dynamic metadata before any numerical write.
      (void)Input(source.Storage(), source.shape(), source.strides(),
                  source.Origin(), source.IsConjugated());
    }
  }
  std::array<std::size_t, 3> Capacity(bool reverse) const {
    ValidateInputs();
    if (ArrayProduct(plan.output_shape_) == 0) {
      return {};
    }
    const auto primal = Prefix(plan.nodes_.size());
    const auto leaf = reverse ? Prefix(plan.inputs_, true) : 0;
    std::size_t scratch = 0;
    for (std::size_t i = plan.inputs_; i < plan.nodes_.size(); ++i) {
      const auto& node = plan.nodes_[i];
      if (node.b == Plan::kNone) {
        continue;
      }
      const auto mn = ArrayMultiply(node.m, node.n);
      const auto mk = ArrayMultiply(node.m, node.k);
      const auto nk = ArrayMultiply(node.n, node.k);
      auto count = ArraySizeAdd(ArrayMultiply(node.packing, 2),
                                ArrayMultiply(mn, reverse ? 4 : 2));
      if (reverse) {
        count = ArraySizeAdd(count, ArrayMultiply(ArraySizeAdd(mk, nk), 2));
      }
      scratch = std::max(scratch, count);
    }
    const auto count =
        ArraySizeAdd(ArraySizeAdd(ArrayMultiply(primal, 2), leaf), scratch);
    (void)ArrayMultiply(count, sizeof(T));
    return {primal, leaf, count};
  }
  void CheckBuffers(std::span<const std::span<const T>> reads,
                    std::span<const std::span<T>> writes,
                    std::span<const std::byte> control) const {
    const auto check_metadata = [&](std::span<T> output) {
      const auto check = [&](const void* address, std::size_t bytes) {
        ArrayRequire(!ArrayRangesOverlap(output.data(), output.size_bytes(),
                                         address, bytes),
                     ArrayErrorCode::kAliasing);
      };
      const auto check_range = [&](const auto& range) {
        check(range.data(), ArrayMultiply(range.size(), sizeof(*range.data())));
      };
      check(&plan, sizeof(plan));
      check(this, sizeof(*this));
      check_range(values);
      check_range(control);
      check_range(reads);
      check_range(writes);
      check_range(plan.nodes_);
      check_range(plan.ids_);
      check_range(plan.extents_);
      check_range(plan.output_);
      check_range(plan.output_shape_);
      check_range(plan.output_strides_);
      check_range(plan.bound_output_strides_);
      for (const auto& node : plan.nodes_) {
        check_range(node.input_labels);
        check_range(node.labels);
        check_range(node.input_shape);
        check_range(node.shape);
        check_range(node.input_strides);
        check_range(node.strides);
        check_range(node.axes);
      }
      for (const auto value : values) {
        check_range(value.Storage());
        check_range(value.shape());
        check_range(value.strides());
      }
      for (const auto input : reads) {
        check_range(input);
      }
    };
    for (std::size_t i = 0; i < writes.size(); ++i) {
      (void)ArrayMultiply(writes[i].size(), sizeof(T));
      check_metadata(writes[i]);
      for (std::size_t j = 0; j < i; ++j) {
        // All but the last write are coefficient/input cotangents in reverse.
        if (i + 1 < writes.size() && writes[i].data() == writes[j].data() &&
            writes[i].size() == writes[j].size()) {
          continue;
        }
        ArrayRequire(
            !ArrayRangesOverlap(writes[i].data(), writes[i].size_bytes(),
                                writes[j].data(), writes[j].size_bytes()),
            ArrayErrorCode::kAliasing);
      }
    }
    ValidateBackend();
  }
  void ValidateBackend() const {
    ArrayRequire(plan.execution_.max_threads > 0, ArrayErrorCode::kThread);
    ArrayRequire(BlasCapabilitiesCompatible(plan.execution_.blas),
                 ArrayErrorCode::kBackend);
#if defined(AUTOQC_USE_OPENBLAS)
    // Match primal preflight without re-querying OpenBLAS's shared config.
    const auto backend = plan.BackendCapabilities();
    ArrayRequire(backend.backend != BlasBackend::kOpenBlas ||
                     openblas_get_num_threads() == backend.fixed_threads,
                 ArrayErrorCode::kBackend);
#endif
    for (std::size_t i = plan.inputs_; i < plan.nodes_.size(); ++i) {
      const auto& node = plan.nodes_[i];
      if (node.b != Plan::kNone && node.size && node.k) {
        (void)ThreadingFor(node.schedule)
            .ForCurrentTeam(plan.BackendCapabilities(),
                            plan.execution_.max_threads);
      }
    }
  }
  std::span<const T> Value(std::size_t i, std::span<T> workspace) const {
    return i < plan.inputs_ ? values[i].Storage()
                            : workspace.subspan(Prefix(i), plan.nodes_[i].size);
  }
  std::span<T> Gradient(std::size_t i, std::span<T> workspace,
                        std::size_t primal, std::size_t leaf) const {
    return i < plan.inputs_ ? workspace.subspan(primal + Prefix(i, true),
                                                values[i].Storage().size())
                            : workspace.subspan(primal + leaf + Prefix(i),
                                                plan.nodes_[i].size);
  }
  std::size_t Origin(std::size_t i) const {
    return i < plan.inputs_ ? values[i].Origin() : 0;
  }
  // la/lb are the original plan's proven affine GEMM layouts. Only unsupported
  // layouts pack; repeated/negative maps return their cotangents by
  // scatter-add.
  auto Matrix(const typename Plan::Node& node, bool right, std::size_t batch,
              std::span<const T> source, std::span<T> packed) const {
    const auto index = right ? node.b : node.a;
    const auto layout = right ? node.lb : node.la;
    const auto offset =
        ArrayAdd(static_cast<std::ptrdiff_t>(Origin(index)),
                 Plan::Offset(node, 0, node.batch_end, batch, right));
    ArrayRequire(offset >= 0, ArrayErrorCode::kBounds);
    if (!layout.leading) {
      const auto* data = source.data();
      if (offset) {
        data += offset;
      }
      Plan::Pack(node, data, packed.data(), right,
                 plan.nodes_[index].conjugated, 1);
      return NDArray<const T, 2>(
          packed,
          right ? std::array{node.k, node.n} : std::array{node.m, node.k},
          right ? std::array<std::ptrdiff_t, 2>{1, static_cast<std::ptrdiff_t>(
                                                       node.k)}
                : std::array<std::ptrdiff_t, 2>{
                      static_cast<std::ptrdiff_t>(node.k), 1});
    }
    const bool transpose = layout.operation != BlasOperation::kNone;
    const auto leading = static_cast<std::ptrdiff_t>(layout.leading);
    return NDArray<const T, 2>(
        source, right ? std::array{node.k, node.n} : std::array{node.m, node.k},
        transpose ? std::array<std::ptrdiff_t, 2>{1, leading}
                  : std::array<std::ptrdiff_t, 2>{leading, 1},
        static_cast<std::size_t>(offset),
        layout.operation == BlasOperation::kAdjoint);
  }
  void Scatter(const typename Plan::Node& node, bool right, std::size_t batch,
               std::span<const T> packed, std::span<T> target) const {
    const auto index = right ? node.b : node.a;
    const auto base =
        ArrayAdd(static_cast<std::ptrdiff_t>(Origin(index)),
                 Plan::Offset(node, 0, node.batch_end, batch, right));
    const auto rows = right ? node.n : node.m;
    // The packing traversal preserves row and reduction order even when
    // multiple logical indices add into the same physical cotangent.
    if (plan.nodes_[index].conjugated) {
      Plan::template TransferRows<true, true>(
          node, packed.data(), target.data() + base, right, 0, rows);
    } else {
      Plan::template TransferRows<false, true>(
          node, packed.data(), target.data() + base, right, 0, rows);
    }
  }
  template <bool differentiate, bool root_tangent = false, class Read>
  void Forward(std::span<T> workspace, std::span<T> scratch, Read direction,
               DerivativeGemm<T> gemm) const {
    const auto primal = Prefix(plan.nodes_.size());
    // Pullbacks use child values only; JVP alone needs the terminal tangent.
    static_assert(!root_tangent || differentiate);
    const auto end = root_tangent ? plan.nodes_.size() : plan.root_;
    for (std::size_t s = plan.inputs_; s < end; ++s) {
      const auto& node = plan.nodes_[s];
      const bool need_value = s != plan.root_;
      auto output = workspace.subspan(Prefix(s), node.size);
      auto tangent = workspace.subspan(primal + Prefix(s), node.size);
      if (!node.k) {
        std::fill(output.begin(), output.end(), T{});
        if constexpr (differentiate) {
          std::fill(tangent.begin(), tangent.end(), T{});
        }
        continue;
      }
      if (node.b == Plan::kNone) {
        for (std::size_t m = 0; m < node.m; ++m) {
          T value{}, derivative{};
          const auto base =
              ArrayAdd(static_cast<std::ptrdiff_t>(Origin(node.a)),
                       Plan::Offset(node, 0, node.m_end, m, false));
          for (std::size_t k = 0; k < node.k; ++k) {
            const auto at = static_cast<std::size_t>(ArrayAdd(
                base,
                Plan::Offset(node, node.m_end, node.axes.size(), k, false)));
            if (need_value) {
              const auto v = Value(node.a, workspace)[at];
              value += plan.nodes_[node.a].conjugated ? ArrayConjugate(v) : v;
            }
            if constexpr (differentiate) {
              const auto d = direction(node.a)[at];
              derivative +=
                  plan.nodes_[node.a].conjugated ? ArrayConjugate(d) : d;
            }
          }
          if (need_value) {
            output[m] = value;
          }
          if constexpr (differentiate) {
            tangent[m] = derivative;
          }
        }
        continue;
      }
      const auto mn = ArrayMultiply(node.m, node.n);
      const auto pa = node.la.leading ? 0 : ArrayMultiply(node.m, node.k);
      const auto pb = node.lb.leading ? 0 : ArrayMultiply(node.n, node.k);
      auto pack_a = scratch.first(pa), pack_b = scratch.subspan(pa, pb);
      auto dpack_a = scratch.subspan(node.packing, pa);
      auto dpack_b = scratch.subspan(node.packing + pa, pb);
      auto zero = scratch.subspan(2 * node.packing, mn);
      std::fill(zero.begin(), zero.end(), T{});
      auto work = scratch.subspan(2 * node.packing + mn);
      const auto threading = ThreadingFor(node.schedule)
                                 .ForCurrentTeam(plan.BackendCapabilities(),
                                                 plan.execution_.max_threads);
      BlasThreadScope scope(plan.BackendCapabilities().local_thread_override
                                ? threading.blas_threads
                                : 0);
      for (std::size_t batch = 0; batch < node.batches; ++batch) {
        const auto a =
            Matrix(node, false, batch, Value(node.a, workspace), pack_a);
        const auto b =
            Matrix(node, true, batch, Value(node.b, workspace), pack_b);
        const NDArray<T, 2> c(output.subspan(batch * mn, mn), {node.m, node.n});
        if (need_value) {
          ArrayMatmulInto(a, b, c, {}, T{1}, T{}, gemm);
        }
        if constexpr (differentiate) {
          const auto da =
              Matrix(node, false, batch, direction(node.a), dpack_a);
          const auto db = Matrix(node, true, batch, direction(node.b), dpack_b);
          const NDArray<const T, 2> old(zero, {node.m, node.n});
          MatmulJvpInto<T>(a.AsDynamic(), da.Storage(), b.AsDynamic(),
                           db.Storage(), old.AsDynamic(), zero,
                           tangent.subspan(batch * mn, mn), work, T{1}, T{},
                           gemm);
        }
      }
    }
  }
  void Jvp(std::span<const std::span<const T>> directions, std::span<T> tangent,
           std::span<T> workspace, T alpha, DerivativeGemm<T> gemm) const {
    const auto& call = *this;
    const auto inputs = values;
    const auto [primal, leaf, count] = call.Capacity(false);
    (void)leaf;
    ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
    ArrayRequire(directions.size() == inputs.size() &&
                     tangent.size() == ArrayProduct(plan.OutputShape()),
                 ArrayErrorCode::kShape);
    ArrayRequire(workspace.size() >= count, ArrayErrorCode::kWorkspace);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      ArrayRequire(directions[i].size() == inputs[i].Storage().size(),
                   ArrayErrorCode::kShape);
    }
    call.CheckBuffers(directions, std::array{tangent, workspace},
                      std::as_bytes(std::span(&directions, 1)));
    std::fill(tangent.begin(), tangent.end(), T{});
    if (tangent.empty() || alpha == T{}) {
      return;
    }
    auto used = workspace.first(count);
    const auto direction = [&](std::size_t i) -> std::span<const T> {
      return i < inputs.size()
                 ? directions[i]
                 : used.subspan(primal + call.Prefix(i), plan.nodes_[i].size);
    };
    call.template Forward<true, true>(used, used.subspan(2 * primal), direction,
                                      gemm);
    const auto root = plan.root_;
    const auto storage = direction(root);
    const NDArray<const T> result(storage, plan.output_shape_,
                                  plan.output_strides_, call.Origin(root),
                                  plan.nodes_[root].conjugated);
    PackRangeInto(result, 0, tangent);
    for (auto& value : tangent) {
      value *= alpha;
    }
  }
  template <bool frozen_product = false, class Read, class Add>
  void ReverseNode(std::size_t s, Read read, std::span<const T> gradient,
                   Add adjoint, std::span<T> scratch, DerivativeGemm<T> gemm,
                   std::span<const bool> active = {}) const {
    const auto& call = *this;
    const auto& node = plan.nodes_[s];
    ArrayRequire(active.empty() || active.size() == plan.inputs_,
                 ArrayErrorCode::kShape);
    // Frozen local trees need only dependency bits, never numeric zero tests.
    const auto depends = [&](auto&& self, std::size_t at) -> bool {
      if (active.empty()) {
        return true;
      }
      if (at < plan.inputs_) {
        return active[at];
      }
      const auto& source = plan.nodes_[at];
      return self(self, source.a) ||
             (source.b != Plan::kNone && self(self, source.b));
    };
    const bool active_a = depends(depends, node.a),
               active_b = node.b != Plan::kNone && depends(depends, node.b);
    if (!active_a && !active_b) {
      return;
    }
    if (!node.k) {
      return;
    }
    if (node.b == plan.kNone) {
      auto target = adjoint(node.a);
      for (std::size_t m = 0; m < node.m; ++m) {
        const auto base =
            ArrayAdd(static_cast<std::ptrdiff_t>(call.Origin(node.a)),
                     plan.Offset(node, 0, node.m_end, m, false));
        for (std::size_t k = 0; k < node.k; ++k) {
          const auto at = ArrayAdd(
              base, plan.Offset(node, node.m_end, node.axes.size(), k, false));
          target[static_cast<std::size_t>(at)] +=
              plan.nodes_[node.a].conjugated ? ArrayConjugate(gradient[m])
                                             : gradient[m];
        }
      }
      return;
    }
    const auto mn = ArrayMultiply(node.m, node.n);
    const auto pa = node.la.leading ? 0 : ArrayMultiply(node.m, node.k);
    const auto pb = node.lb.leading ? 0 : ArrayMultiply(node.n, node.k);
    auto pack_a = scratch.first(pa), pack_b = scratch.subspan(pa, pb);
    auto bar_a = scratch.subspan(node.packing, pa),
         bar_b = scratch.subspan(node.packing + pa, pb);
    auto zero = scratch.subspan(2 * node.packing, mn);
    auto bar_c = scratch.subspan(2 * node.packing + mn, mn);
    auto work = scratch.subspan(2 * node.packing + 2 * mn);
    if constexpr (!frozen_product) {
      std::fill(zero.begin(), zero.end(), T{});
    }
    const auto threading = ThreadingFor(node.schedule)
                               .ForCurrentTeam(plan.BackendCapabilities(),
                                               plan.execution_.max_threads);
    BlasThreadScope scope(plan.BackendCapabilities().local_thread_override
                              ? threading.blas_threads
                              : 0);
    for (std::size_t batch = 0; batch < node.batches; ++batch) {
      const auto a = call.Matrix(node, false, batch, read(node.a), pack_a);
      const auto b = call.Matrix(node, true, batch, read(node.b), pack_b);
      if (active_a) {
        std::fill(bar_a.begin(), bar_a.end(), T{});
      }
      if (active_b) {
        std::fill(bar_b.begin(), bar_b.end(), T{});
      }
      auto ga = node.la.leading ? adjoint(node.a) : bar_a;
      auto gb = node.lb.leading ? adjoint(node.b) : bar_b;
      const auto seed = gradient.subspan(batch * mn, mn);
      if constexpr (frozen_product) {
        FrozenMatmulVjp<T>::ProductInto(a, b, {active_a, active_b}, seed, ga,
                                        gb, work, gemm);
      } else {
        const NDArray<const T, 2> old(zero, {node.m, node.n});
        MatmulVjpInto<T>(a.AsDynamic(), b.AsDynamic(), old.AsDynamic(),
                         std::array{active_a, active_b, false}, seed, ga, gb,
                         bar_c, work, T{1}, T{}, gemm);
      }
      if (pa && active_a) {
        call.Scatter(node, false, batch, bar_a, adjoint(node.a));
      }
      if (pb && active_b) {
        call.Scatter(node, true, batch, bar_b, adjoint(node.b));
      }
    }
  }
  // Decode each affine suffix once; retain logical addition order when
  // broadcast/overlapping input layouts map several seeds to one address.
  void SeedRoot(std::span<const T> seed, std::span<T> gradient, T alpha) const {
    if (seed.empty()) {
      return;
    }
    const auto root = plan.root_;
    const NDArray<const T> view(gradient, plan.output_shape_,
                                plan.output_strides_, Origin(root),
                                plan.nodes_[root].conjugated);
    const bool dense = view.IsContiguous();
    auto run = dense || view.Rank() == 0 ? seed.size() : view.shape().back();
    const auto step = dense || view.Rank() == 0 ? 1 : view.strides().back();
    auto outer = dense || view.Rank() == 0 ? 0 : view.Rank() - 1;
    while (outer) {
      const auto stride = view.strides()[outer - 1];
      const auto width = static_cast<std::ptrdiff_t>(run);
      if (view.shape()[outer - 1] != 1 &&
          (stride % width || stride / width != step)) {
        break;
      }
      run *= view.shape()[--outer];
    }
    auto* target = gradient.data() + Origin(root);
    const auto scale = ArrayConjugate(alpha);
    std::ptrdiff_t offset = 0;
    for (std::size_t base = 0, row = 1; base < seed.size();
         base += run, ++row) {
      for (std::size_t j = 0; j < run; ++j) {
        const auto value = scale * seed[base + j];
        const auto mapped = view.IsConjugated() ? ArrayConjugate(value) : value;
        auto& out = target[offset + static_cast<std::ptrdiff_t>(j) * step];
        out += mapped;
      }
      auto next = row;
      for (auto axis = outer; axis-- > 0;) {
        const auto size = view.shape()[axis];
        const auto stride = view.strides()[axis];
        if (next % size) {
          offset += stride;
          break;
        }
        next /= size;
        offset -= static_cast<std::ptrdiff_t>(size - 1) * stride;
      }
    }
  }
  // The owning Wick bank has already checked the seed and leaf storage.
  // A permutation/diagonal of its contiguous leaf is injective.
  template <std::size_t rank>
  void SeedOwnedUnaryRoot(std::span<const T> seed, std::span<T> gradient,
                          T alpha) const {
    const auto& shape = plan.output_shape_;
    const auto& strides = plan.output_strides_;
    auto outer = shape.size();
    while (outer && shape[outer - 1] == 1) {
      --outer;
    }
    std::size_t run = 1;
    std::ptrdiff_t step = 1;
    if (outer) {
      --outer;
      run = shape[outer];
      step = strides[outer];
    }
    while (outer) {
      const auto axis = outer - 1;
      const auto width = static_cast<std::ptrdiff_t>(run);
      if (shape[axis] != 1 &&
          (strides[axis] % width || strides[axis] / width != step)) {
        break;
      }
      run *= shape[axis];
      --outer;
    }
    std::array<std::size_t, rank> coordinate{};
    std::ptrdiff_t offset = 0;
    const auto root = plan.root_;
    auto* target = gradient.data() + Origin(root);
    const auto scale = ArrayConjugate(alpha);
    const auto conjugated = plan.nodes_[root].conjugated;
    for (std::size_t base = 0; base < seed.size(); base += run) {
      for (std::size_t i = 0; i < run; ++i) {
        const auto value = scale * seed[base + i];
        // Match zero-initialized scratch and the ordinary nonzero add-back.
        const auto normalized =
            T{} + (conjugated ? ArrayConjugate(value) : value);
        if (normalized != T{}) {
          target[offset + static_cast<std::ptrdiff_t>(i) * step] += normalized;
        }
      }
      for (auto axis = outer; axis-- > 0;) {
        if (coordinate[axis] + 1 < shape[axis]) {
          ++coordinate[axis];
          offset += strides[axis];
          break;
        }
        offset -= static_cast<std::ptrdiff_t>(coordinate[axis]) * strides[axis];
        coordinate[axis] = 0;
      }
    }
  }
  void Vjp(std::span<const T> seed, std::span<const std::span<T>> adjoints,
           std::span<T> workspace, T alpha, DerivativeGemm<T> gemm,
           std::span<const bool> active = {}) const {
    const auto& call = *this;
    const auto inputs = values;
    const auto [primal, leaf, count] = call.Capacity(true);
    ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
    ArrayRequire((active.empty() || active.size() == inputs.size()) &&
                     adjoints.size() == inputs.size() &&
                     seed.size() == ArrayProduct(plan.OutputShape()),
                 ArrayErrorCode::kShape);
    ArrayRequire(workspace.size() >= count, ArrayErrorCode::kWorkspace);
    const auto enabled = [&](std::size_t i) {
      return active.empty() || active[i];
    };
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      ArrayRequire(
          adjoints[i].size() == (enabled(i) ? inputs[i].Storage().size() : 0UZ),
          ArrayErrorCode::kShape);
    }
    if (!active.empty()) {
      ArrayRequire(!ArrayRangesOverlap(workspace.data(), workspace.size_bytes(),
                                       active.data(), active.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    // The writable-span list remains caller-owned; check it without a new
    // vector.
    for (std::size_t i = 0; i < adjoints.size(); ++i) {
      if (!enabled(i)) {
        continue;
      }
      ArrayRequire(
          !ArrayRangesOverlap(adjoints[i].data(), adjoints[i].size_bytes(),
                              active.data(), active.size_bytes()),
          ArrayErrorCode::kAliasing);
      call.CheckBuffers(std::array{seed}, std::array{adjoints[i], workspace},
                        std::as_bytes(adjoints));
      for (std::size_t j = 0; j < i; ++j) {
        if (adjoints[i].data() == adjoints[j].data() &&
            adjoints[i].size() == adjoints[j].size()) {
          continue;
        }
        ArrayRequire(
            !ArrayRangesOverlap(adjoints[i].data(), adjoints[i].size_bytes(),
                                adjoints[j].data(), adjoints[j].size_bytes()),
            ArrayErrorCode::kAliasing);
      }
    }
    if (!count || alpha == T{} ||
        (!active.empty() &&
         std::ranges::none_of(active, [](bool x) { return x; }))) {
      return;
    }
    auto used = workspace.first(count);
    auto scratch = used.subspan(2 * primal + leaf);
    const auto no_direction = [](std::size_t) { return std::span<const T>{}; };
    call.template Forward<false>(used, scratch, no_direction, gemm);
    std::fill(used.begin() + primal, used.begin() + 2 * primal + leaf, T{});
    const auto root = plan.root_;
    call.SeedRoot(seed, call.Gradient(root, used, primal, leaf), alpha);
    const auto read = [&](std::size_t i) { return call.Value(i, used); };
    const auto adjoint = [&](std::size_t i) {
      return call.Gradient(i, used, primal, leaf);
    };
    for (auto s = plan.nodes_.size(); s-- > plan.inputs_;) {
      call.ReverseNode(s, read, adjoint(s), adjoint, scratch, gemm, active);
    }
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      if (!enabled(i)) {
        continue;
      }
      const auto source = call.Gradient(i, used, primal, leaf);
      for (std::size_t j = 0; j < source.size(); ++j) {
        if (source[j] != T{}) {
          adjoints[i][j] += source[j];
        }
      }
    }
  }
  std::size_t VjpJvpCapacity() const {
    const auto [primal, leaf, count] = Capacity(true);
    const auto result =
        ArraySizeAdd(count, ArraySizeAdd(ArrayMultiply(2, primal), leaf));
    (void)ArrayMultiply(result, sizeof(T));
    return result;
  }
  // D[J(x)* seed][directions, seed_direction], not a relaxed method HVP.
  // Bilinear reverse rules are linear in each primal factor; their exact
  // value derivative is the same rule at the forward tangent factors.
  void VjpJvp(std::span<const std::span<const T>> directions,
              std::span<const T> seed, std::span<const T> seed_direction,
              std::span<const std::span<T>> adjoints, std::span<T> workspace,
              T alpha, DerivativeGemm<T> gemm) const {
    const auto [primal, leaf, reverse_count] = Capacity(true);
    const auto count = ArraySizeAdd(
        reverse_count, ArraySizeAdd(ArrayMultiply(2, primal), leaf));
    (void)ArrayMultiply(count, sizeof(T));
    ArrayRequire(gemm != nullptr, ArrayErrorCode::kBackend);
    ArrayRequire(directions.size() == values.size() &&
                     adjoints.size() == values.size() &&
                     seed.size() == ArrayProduct(plan.OutputShape()) &&
                     seed_direction.size() == seed.size(),
                 ArrayErrorCode::kShape);
    ArrayRequire(workspace.size() >= count, ArrayErrorCode::kWorkspace);
    for (std::size_t i = 0; i < values.size(); ++i) {
      ArrayRequire(directions[i].size() == values[i].Storage().size() &&
                       adjoints[i].size() == values[i].Storage().size(),
                   ArrayErrorCode::kShape);
      CheckBuffers(directions, std::array{adjoints[i], workspace},
                   std::as_bytes(adjoints));
      CheckBuffers(std::array{seed, seed_direction},
                   std::array{adjoints[i], workspace},
                   std::as_bytes(std::span(&directions, 1)));
      for (std::size_t j = 0; j < i; ++j) {
        if (adjoints[i].data() == adjoints[j].data() &&
            adjoints[i].size() == adjoints[j].size()) {
          continue;
        }
        ArrayRequire(
            !ArrayRangesOverlap(adjoints[i].data(), adjoints[i].size_bytes(),
                                adjoints[j].data(), adjoints[j].size_bytes()),
            ArrayErrorCode::kAliasing);
      }
    }
    if (!count || alpha == T{}) {
      return;
    }
    auto used = workspace.first(count);
    auto scratch = used.subspan(4 * primal + 2 * leaf);
    const auto direction = [&](std::size_t i) -> std::span<const T> {
      return i < values.size()
                 ? directions[i]
                 : used.subspan(primal + Prefix(i), plan.nodes_[i].size);
    };
    Forward<true>(used, scratch, direction, gemm);
    // [primal P][tangent P][bar L+P][directional bar L+P][shared scratch].
    auto reverse = used.subspan(primal);
    auto directional = used.subspan(2 * primal + leaf);
    const auto adjoint = [&](std::size_t i) {
      return Gradient(i, reverse, primal, leaf);
    };
    const auto dadjoint = [&](std::size_t i) {
      return Gradient(i, directional, primal, leaf);
    };
    std::fill(used.begin() + 2 * primal, used.begin() + 4 * primal + 2 * leaf,
              T{});
    const auto root = plan.root_;
    SeedRoot(seed, adjoint(root), alpha);
    SeedRoot(seed_direction, dadjoint(root), alpha);
    const auto read = [&](std::size_t i) { return Value(i, used); };
    for (auto s = plan.nodes_.size(); s-- > plan.inputs_;) {
      ReverseNode(s, read, adjoint(s), adjoint, scratch, gemm);
    }
    for (auto s = plan.nodes_.size(); s-- > plan.inputs_;) {
      ReverseNode(s, read, dadjoint(s), dadjoint, scratch, gemm);
      if (plan.nodes_[s].b != Plan::kNone) {
        ReverseNode(s, direction, adjoint(s), dadjoint, scratch, gemm);
      }
    }
    for (std::size_t i = 0; i < values.size(); ++i) {
      const auto source = dadjoint(i);
      for (std::size_t k = 0; k < source.size(); ++k) {
        if (source[k] != T{}) {
          adjoints[i][k] += source[k];
        }
      }
    }
  }
};

// Tangent/seed are dense logical output order, independent of a primal output
// binding. The default overload differentiates every numerical input.
// Alpha is constant. JVP overwrites. VJP adds to full storage and permits
// identical complete adjoint aliases.
// This resident first-order traversal is serial outside the existing BLAS
// scope. No tape survives a call; use independent output/workspace for
// concurrency.
template <DerivativeScalar T, std::size_t n, std::size_t axes>
std::size_t EinsumJvpWorkspaceElements(
    const EinsumPlan<T, n, axes>& plan,
    std::span<const typename EinsumPlan<T, n, axes>::Input> inputs) {
  return EinsumDerivative<T, n, axes>{plan, inputs}.Capacity(false)[2];
}
template <DerivativeScalar T, std::size_t n, std::size_t axes>
std::size_t EinsumVjpWorkspaceElements(
    const EinsumPlan<T, n, axes>& plan,
    std::span<const typename EinsumPlan<T, n, axes>::Input> inputs) {
  return EinsumDerivative<T, n, axes>{plan, inputs}.Capacity(true)[2];
}
template <DerivativeScalar T, std::size_t n, std::size_t axes>
void EinsumJvpInto(
    const EinsumPlan<T, n, axes>& plan,
    std::span<const typename EinsumPlan<T, n, axes>::Input> inputs,
    std::span<const std::span<const T>> directions, std::span<T> tangent,
    std::span<T> workspace, T alpha = T{1},
    DerivativeGemm<T> gemm = &BlasGemm<T>) {
  EinsumDerivative<T, n, axes>{plan, inputs}.Jvp(directions, tangent, workspace,
                                                 alpha, gemm);
}
template <DerivativeScalar T, std::size_t n, std::size_t axes>
void EinsumVjpInto(
    const EinsumPlan<T, n, axes>& plan,
    std::span<const typename EinsumPlan<T, n, axes>::Input> inputs,
    std::span<const T> seed, std::span<const std::span<T>> adjoints,
    std::span<T> workspace, T alpha = T{1},
    DerivativeGemm<T> gemm = &BlasGemm<T>) {
  EinsumDerivative<T, n, axes>{plan, inputs}.Vjp(seed, adjoints, workspace,
                                                 alpha, gemm);
}

// The activity span has one entry per input. Inactive adjoints are empty.
template <DerivativeScalar T, std::size_t n, std::size_t axes>
void EinsumVjpInto(
    const EinsumPlan<T, n, axes>& plan,
    std::span<const typename EinsumPlan<T, n, axes>::Input> inputs,
    std::span<const T> seed, std::span<const std::span<T>> adjoints,
    std::span<const bool> active, std::span<T> workspace, T alpha = T{1},
    DerivativeGemm<T> gemm = &BlasGemm<T>) {
  EinsumDerivative<T, n, axes>{plan, inputs}.Vjp(seed, adjoints, workspace,
                                                 alpha, gemm, active);
}

// Exact directional pullback, including the changing seed. Adds to full input
// Storage and preserves all read buffers. Tangents follow the original input
// view layouts; no finite differences, cross-call tape or runtime AD.
template <DerivativeScalar T, std::size_t n, std::size_t axes>
std::size_t EinsumVjpJvpWorkspaceElements(
    const EinsumPlan<T, n, axes>& plan,
    std::span<const typename EinsumPlan<T, n, axes>::Input> inputs) {
  return EinsumDerivative<T, n, axes>{plan, inputs}.VjpJvpCapacity();
}
template <DerivativeScalar T, std::size_t n, std::size_t axes>
void EinsumVjpJvpInto(
    const EinsumPlan<T, n, axes>& plan,
    std::span<const typename EinsumPlan<T, n, axes>::Input> inputs,
    std::span<const std::span<const T>> directions, std::span<const T> seed,
    std::span<const T> seed_direction, std::span<const std::span<T>> adjoints,
    std::span<T> workspace, T alpha = T{1},
    DerivativeGemm<T> gemm = &BlasGemm<T>) {
  EinsumDerivative<T, n, axes>{plan, inputs}.VjpJvp(
      directions, seed, seed_direction, adjoints, workspace, alpha, gemm);
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_EINSUM_RESPONSE_HPP
