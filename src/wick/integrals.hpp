#ifndef AUTOQC_WICK_INTEGRALS_HPP
#define AUTOQC_WICK_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/fitting.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "autoqc/wick_factors.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// The virtual ladder maps the first two external axes of its right operand onto
// the first two axes of its output. All other Wick nodes and factors survive.
template <class Data, bool spinor, std::size_t integral, std::size_t witness>
struct WickExternalLadder : Data {
  static constexpr auto kIntegral = as<std::size_t>(
      std::ranges::find(Data::bindings, integral) - Data::bindings.begin());
  static_assert(as<std::size_t>(kIntegral) < Data::kLeaves);
  static constexpr bool ExternalStep(std::size_t i) {
    return Data::steps[i].inputs[0] == kIntegral;
  }
  // Generated Wick program descriptors use these three field names.
  // NOLINTBEGIN(readability-identifier-naming)
  static constexpr auto bindings = [] {
    auto b = Data::bindings;
    b[kIntegral] =
        witness;  // Scalar shape witness; no four-index payload is bound.
    return b;
  }();
  static constexpr auto slots = [] {
    auto s = Data::slots;
    s[kIntegral] = {};
    for (const auto& slot : s) {
      for (std::size_t i = 0; i < slot.arity; ++i) {
        ArrayRequire(slot.witnesses[i].first != kIntegral,
                     ArrayErrorCode::kLayout);
      }
    }
    return s;
  }();
  static constexpr auto steps = [] {
    auto result = Data::steps;
    for (auto& step : result) {
      ArrayRequire(step.inputs[1] != kIntegral, ArrayErrorCode::kLayout);
      if (step.inputs[0] != kIntegral) {
        continue;
      }
      ArrayRequire(step.ranks == std::array{4UZ, 4UZ} &&
                       step.output_rank == 4 && !step.conjugates[0] &&
                       !step.conjugates[1],
                   ArrayErrorCode::kLayout);
      constexpr std::array<std::size_t, 2> free =
          spinor ? std::array{0UZ, 1UZ} : std::array{1UZ, 3UZ};
      constexpr std::array<std::size_t, 2> sum =
          spinor ? std::array{2UZ, 3UZ} : std::array{0UZ, 2UZ};
      for (std::size_t i = 0; i < 2; ++i) {
        ArrayRequire(step.free_labels[i] == step.labels[free[i]] &&
                         step.labels[4 + i] == step.labels[sum[i]] &&
                         step.free_labels[2 + i] == step.labels[6 + i],
                     ArrayErrorCode::kLayout);
      }
      step.inputs = {step.inputs[1], Data::kLeaves};
      step.ranks[1] = 0;
      step.labels = step.free_labels;
    }
    return result;
  }();
  // NOLINTEND(readability-identifier-naming)
};

// (ca|db) commutes with simultaneous c<->d, a<->b. The two parity
// sectors are independent even for a trial tensor with no symmetry.
struct WickRealPairLadder {
  constexpr WickRealPairLadder(std::size_t virtuals,
                               EinsumExecutionPolicy policy)
      : n(virtuals), execution(policy) {}
  static constexpr std::size_t kMinOrbitals = 40;
  const std::size_t n;
  const EinsumExecutionPolicy execution;
  const std::size_t even = PairCount(n, PairKind::kSymmetric);
  const std::size_t odd = PairCount(n, PairKind::kAntisymmetric);
  const std::size_t plus = ArrayMultiply(even, even),
                    minus = ArrayMultiply(odd, odd);

  constexpr std::size_t Elements(std::size_t elements) const {
    return ArraySizeAdd(ArraySizeAdd(plus, minus), ArrayMultiply(2, elements));
  }
  template <class F>
  void Rows(std::size_t count, F&& run) const {
    ForEachWorker(execution.threading == EinsumThreading::kSerial ||
                          execution.threading == EinsumThreading::kGemm
                      ? 1
                      : execution.max_threads,
                  [&](int worker, int workers) {
                    for (auto i = as<std::size_t>(worker); i < count;
                         i += as<std::size_t>(workers)) {
                      run(i);
                    }
                  });
  }

  void Accumulate(NDArray<const double, 3> factors, std::span<double> gram,
                  std::span<double> stage, BudgetAllocator<>& budget,
                  double scale, double beta) const {
    ArrayRequire(factors.IsContiguous() &&
                     factors.shape()[1] == factors.shape()[2] &&
                     factors.shape()[1] >= n && gram.size() == plus,
                 ArrayErrorCode::kShape);
    const auto count = factors.shape()[0], width = factors.shape()[1],
               base = width - n;
    const NDArray<double, 3> b(stage, {count, even, 1});
    const NDArray<double, 4> matrix(gram, {even, 1, even, 1});
    ArrayCheckOutput(b, factors, matrix);
    ArrayCheckOutput(matrix, factors);
    Rows(count, [&](auto q) {
      auto* row = b.data() + q * even;
      for (auto i = 0UZ; i < n; ++i) {
        const auto* source =
            factors.data() + (q * width + base + i) * width + base;
        std::copy_n(source, i + 1, row);
        row += i + 1;
      }
    });
    ContractFittedPairsInto(b.AsConst(), b.AsConst(), matrix, budget, execution,
                            scale, beta);
  }

  template <class Value>
  void Recouple(Value&& eri, std::span<double> values) const {
    ArrayRequire(values.size() >= Elements(0), ArrayErrorCode::kWorkspace);
    // All triangular offsets fit because both pair squares were checked.
    const auto index = [](auto a, auto b) {
      const auto p = std::max(a, b);
      return p * (p + 1) / 2 + std::min(a, b);
    };
    Rows(even, [&](auto p) {
      const auto [a, b] = PairCoordinates(p, n, PairKind::kSymmetric);
      auto* sum = values.data() + p * even;
      auto* diff = values.data() + plus + (p - a) * odd;
      for (auto c = 0UZ; c < n; ++c) {
        const auto ac = index(a, c);
        const auto bc = index(b, c);
        for (auto d = 0UZ; d < c; ++d) {
          const auto x = eri(ac, index(b, d)), y = eri(bc, index(a, d));
          *sum++ = x + y;
          if (a > b) {
            *diff++ = x - y;
          }
        }
        *sum++ = eri(ac, index(b, c));
      }
    });
  }

  constexpr std::size_t Representatives() const {
    return PairCount(even, PairKind::kSymmetric);
  }
  constexpr bool FitsDense(std::size_t columns) const {
    const auto square = ArrayMultiply(n, n);
    return Elements(ArrayMultiply(columns, square)) <=
           ArrayMultiply(square, square) - Representatives();
  }

  // Consume an owned chemists' s1 block with eightfold symmetry. The s8
  // representatives precede the two recoupled matrices and trial panels.
  // Capacity is checked before overwriting any integral.
  std::span<double> RecoupleInPlace(std::span<double> eri,
                                    std::size_t columns) const {
    const auto square = ArrayMultiply(n, n);
    ArrayRequire(eri.size() == ArrayMultiply(square, square),
                 ArrayErrorCode::kShape);
    ArrayRequire(FitsDense(columns), ArrayErrorCode::kWorkspace);
    // Lower triangles in lexicographic order never overwrite an unread entry.
    auto pos = 0UZ;
    for (auto a = 0UZ; a < n; ++a) {
      for (auto b = 0UZ; b <= a; ++b) {
        const auto* row = eri.data() + (a * n + b) * square;
        for (auto c = 0UZ; c <= a; ++c) {
          const auto last = c == a ? b : c;
          for (auto d = 0UZ; d <= last; ++d) {
            eri[pos++] = row[c * n + d];
          }
        }
      }
    }
    auto work = eri.subspan(Representatives());
    Recouple(
        [&](auto p, auto q) {
          return eri[PairIndex(std::max(p, q), std::min(p, q),
                               PairKind::kSymmetric)];
        },
        work);
    return work;
  }

  void Apply(NDArray<const double> in, NDArray<double> out, double alpha,
             double beta, std::span<double> storage) const {
    ArrayRequire(in.Rank() == 4 && in.shape()[0] == n && in.shape()[1] == n &&
                     std::ranges::equal(in.shape(), out.shape()) &&
                     in.IsContiguous() && out.IsContiguous() &&
                     !out.Overlaps(in),
                 ArrayErrorCode::kLayout);
    ArrayRequire(storage.size() >= Elements(in.Size()),
                 ArrayErrorCode::kWorkspace);
    ArrayCheckScratch(storage, in, out);
    if (!out.Size()) {
      return;
    }
    if (alpha == 0.) {
      CopyInto(out.AsConst(), out, 0., beta);
      return;
    }
    const auto m = ArrayMultiply(in.shape()[2], in.shape()[3]);
    auto x = storage.subspan(plus + minus, in.Size()),
         y = storage.last(in.Size());
    const auto visit = [&]<bool pack>() {
      Rows(even, [&](auto p) {
        const auto [a, b] = PairCoordinates(p, n, PairKind::kSymmetric);
        const auto ab = (a * n + b) * m, ba = (b * n + a) * m;
        const auto s = p * m, t = (even + p - a) * m;
        if constexpr (pack) {
          if (a == b) {
            std::copy_n(in.data() + ab, m, x.data() + s);
            return;
          }
          for (auto i = 0UZ; i < m; ++i) {
            x[s + i] = .5 * (in.data()[ab + i] + in.data()[ba + i]);
            x[t + i] = .5 * (in.data()[ab + i] - in.data()[ba + i]);
          }
        } else {
          const auto store = [&](auto j, double value) {
            out.data()[j] = beta == 0. ? value : value + beta * out.data()[j];
          };
          for (auto i = 0UZ; i < m; ++i) {
            if (a == b) {
              store(ab + i, y[s + i]);
            } else {
              store(ab + i, y[s + i] + y[t + i]);
              store(ba + i, y[s + i] - y[t + i]);
            }
          }
        }
      });
    };
    visit.template operator()<true>();
    const auto run = [&](auto k, auto offset, auto start) {
      MatmulInto(execution,
                 NDArray<const double, 2>(storage.subspan(offset), {k, k}),
                 NDArray<const double, 2>(x.subspan(start), {k, m}),
                 NDArray<double, 2>(y.subspan(start), {k, m}), {}, alpha);
    };
    run(even, 0UZ, 0UZ);
    if (odd) {
      run(odd, plus, even * m);
    }
    visit.template operator()<false>();
  }
};

// Preparation only. The continuation consumes a borrowed spatial S1 source
// synchronously; it must not retain it. No spin-stacked AO tensor is built.
// Return the known external payload reservation and unbounded-capacity flag.
template <LapackScalar T, class Consume>
std::pair<std::size_t, bool> WithCorrelatedAOERI(
    const SCFResult<T>& reference, GtoBackend backend,
    const ExecutionPolicy& execution, Allocator allocator,
    std::size_t byte_limit, Consume&& consume) {
  const auto& molecule = reference.Molecule();
  const auto owner = molecule.ResourceOwner();
  ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
  const auto frame =
      MakeAOFrame(molecule.View(), reference.Frame().representation);
  ArrayRequire(frame.representation <= AoRepresentation::kSpherical,
               ArrayErrorCode::kLayout);
  const auto n = frame.dimension, count = ArrayProduct(std::array{n, n, n, n});
  ArrayRequire(ArrayMultiply(count, sizeof(double)) <= byte_limit,
               ArrayErrorCode::kWorkspace);
  auto values = GtoAllocate<double>(allocator, count);
  NDArray<double, 4> source(values.Span(), {n, n, n, n});
  Runtime runtime(false);
  // Integral engines have no inner-BLAS phase; retain that policy for the
  // subsequent transformations, but prepare their AO source serially.
  auto integral_execution = execution;
  if (integral_execution.mode == ExecutionMode::kInnerBlas) {
    integral_execution.mode = ExecutionMode::kSerial;
  }
  ExecutionContext context(runtime, integral_execution);
  std::size_t external_bytes = 0;
  bool unbounded = false;
  if (const auto* fit = molecule.View().coulomb) {
    // Orbital JVP/VJP and legacy distributed plans consume a spatial AO
    // tensor. Reconstruct it in one generated product, outside the iteration.
    ArrayRequire(fit->frame == frame, ArrayErrorCode::kLayout);
    const auto factors = fit->Real();
    const WickFactorERI<double>::Inputs inputs{factors.AsDynamic(),
                                               factors.AsDynamic()};
    const auto policy = EinsumPolicyFor(execution);
    BudgetAllocator budget(allocator, byte_limit - values.Bytes());
    const WickFactorERI<double> product(budget.GetAllocator(), inputs,
                                        source.AsDynamic(),
                                        budget.AvailableBytes(), policy);
    auto scratch =
        GtoAllocate<double>(budget.GetAllocator(), product.WorkspaceElements());
    product.Execute(inputs, source.AsDynamic(), scratch.Span());
  } else {
    GtoRequest request(backend, GtoOperator::kCoulomb, frame.representation);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan plan(request, molecule.View(), GtoSymmetry::kS1, allocator,
                       std::min(byte_limit, owner->AvailableBytes()));
    const auto external = plan.ExternalMemory();
    const auto workers = execution.mode == ExecutionMode::kOuterParallel
                             ? as<std::size_t>(execution.max_threads)
                             : 1UZ;
    external_bytes =
        ArrayMultiply(workers, ArraySizeAdd(external.packing_payload_bytes,
                                            external.batch_payload_bytes));
    unbounded = external.unbounded_internal;
    auto reservation = owner->ReserveExternalBytes(external_bytes);
    plan.Into(molecule.View(), source.AsDynamic(), allocator, context);
  }
  const auto readonly = source.AsConst();
  static_assert(std::is_void_v<
                    std::invoke_result_t<Consume, decltype(readonly), AOFrame>>,
                "Only owned method data may survive the AO continuation");
  std::forward<Consume>(consume)(readonly, frame);
  context.Close();
  runtime.Shutdown();
  return {external_bytes, unbounded};
}

// Keep the exact AO source shared across all requested spin blocks. With
// fitting, transform B[Q,mu,nu] directly without allocating AO^4 elements.
template <AO2MOScalar T, class Consume>
std::pair<std::size_t, bool> WithCorrelatedMOERI(
    const SCFResult<T>& reference, GtoBackend backend,
    const ExecutionPolicy& policy, Allocator allocator,
    const EinsumExecutionPolicy& execution, Consume&& consume) {
  const auto& molecule = reference.Molecule();
  const auto owner = molecule.ResourceOwner();
  ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
  const auto run = [&](const NDArray<const double, 4>* source, AOFrame frame) {
    const std::array frames{frame, frame, frame, frame};
    consume([&](const auto& request, NDArray<T, 4> output,
                std::span<T> panel = {}) {
      if (!source) {
        AO2MOFittedInto(molecule.View(), request, output, allocator,
                        owner->AvailableBytes(), execution);
      } else if constexpr (requires { request.coefficients; }) {
        AO2MODenseWorkspace<T> transform(frames, request, allocator,
                                         owner->AvailableBytes());
        transform.ExecuteInto(*source, output, execution);
      } else {
        Buffer<T> temporary;
        if (panel.empty()) {
          temporary = GtoAllocate<T>(allocator, output.Size());
          panel = temporary.Span();
        }
        AO2MODenseWorkspace<T> transform(frames, request[0], allocator,
                                         owner->AvailableBytes());
        transform.ExecuteInto(*source, request, output, panel, execution);
      }
    });
  };
  if (molecule.View().coulomb) {
    run(nullptr, {});
    return {};
  }
  return WithCorrelatedAOERI(reference, backend, policy, allocator,
                             owner->AvailableBytes(),
                             [&](NDArray<const double, 4> source,
                                 AOFrame frame) { run(&source, frame); });
}

}  // namespace autoqc
#endif  // AUTOQC_WICK_INTEGRALS_HPP
