#ifndef AUTOQC_CC_RESPONSE_HPP
#define AUTOQC_CC_RESPONSE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <utility>

#include "cc/rocc.hpp"
#include "utils/einsum_response.hpp"
#include "utils/linear_solver.hpp"

namespace autoqc {

template <class Method>
std::size_t CCAdjointWorkspaceElements(const Method& method) {
  const auto count = ArraySizeAdd(ArrayMultiply(3, method.AmplitudeElements()),
                                  method.FieldElements());
  (void)ArrayMultiply(count, sizeof(typename Method::T));
  return count;
}

// A verified R=0 root is required. The true real-inner-product transpose is
// solved by GMRES; numerical failure invalidates z and the field gradient.
template <class T, class Method, class Validate, class Pullback,
          class AmplitudePullback>
SolverReport CCAdjointInto(Method& method, std::span<const T> q, std::span<T> z,
                           std::span<T> field_gradient,
                           std::span<const T> physical_values,
                           const LinearSolverOptions& options,
                           SolverWorkspace<NDArraySpace<T>>& krylov,
                           std::span<T> scratch, double primal_tolerance,
                           Validate&& validate, Pullback&& pullback,
                           AmplitudePullback&& amplitude_pullback) {
  options.Validate();
  ArrayRequire(std::isfinite(primal_tolerance) && primal_tolerance > 0,
               ArrayErrorCode::kNumeric);
  validate(std::array{z, field_gradient, scratch}, krylov.Backing());
  const auto n = method.AmplitudeElements();
  ArrayRequire(z.size() == n && field_gradient.size() == method.FieldElements(),
               ArrayErrorCode::kShape);
  ArrayRequire(scratch.size() >= CCAdjointWorkspaceElements(method),
               ArrayErrorCode::kWorkspace);
  const NDArraySpace<T> space(n);
  space.ValidateBlock(krylov.Vectors());
  const auto needed = GmresWorkspace(space, options);
  ArrayRequire(
      krylov.Plan().Vectors() >= needed.Vectors() &&
          krylov.Small().size() >= needed.Memory().Slot(1).bytes / sizeof(T) &&
          krylov.Real().size() >=
              needed.Memory().Slot(2).bytes / sizeof(double),
      ArrayErrorCode::kWorkspace);
  const auto vector = [](auto x) {
    return NDArray<typename decltype(x)::element_type, 1>(x, {x.size()});
  };
  ArrayCheckScratch(krylov.Backing(), vector(q), vector(z),
                    vector(field_gradient), vector(scratch),
                    vector(physical_values));
  for (auto metadata : {std::as_bytes(std::span(&krylov, 1)),
                        std::as_bytes(std::span(&krylov.Plan(), 1)),
                        std::as_bytes(std::span(&options, 1))}) {
    ArrayCheckScratch(metadata, vector(q), vector(z), vector(field_gradient),
                      vector(scratch));
  }
  const auto clear = [](std::span<T> values) {
    std::fill(values.begin(), values.end(), T{});
  };
  const BlasThreadScope threads(SolverThreads(options.execution));
  auto seed = scratch.first(n), rhs = scratch.subspan(n, n),
       bar = scratch.subspan(2 * n, n),
       fields = scratch.subspan(3 * n, method.FieldElements());
  SolverReport report;
  report.output_valid = false;
  const auto energy = method.ValueResidualInto(q, bar);
  const auto residual = space.Norm(vector(bar));
  if (!SolverFinite(energy) || !std::isfinite(residual)) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  if (residual > primal_tolerance) {
    report.status = SolverStatus::kInvalidAssumption;
    return report;
  }
  clear(seed);
  clear(rhs);
  amplitude_pullback(T{1}, std::span<const T>(seed), rhs);
  for (auto& x : rhs) {
    x = -x;
  }
  constexpr bool kHasGaps =
      (std::same_as<T, double> || std::same_as<T, std::complex<double>>) &&
      requires(std::span<double> diagonal) {
        { method.GapsInto(diagonal) } -> std::same_as<void>;
      };
  std::span<double> diagonal;
  bool diagonal_ready = false;
  if constexpr (kHasGaps) {
    // The zero seed is dead after the energy VJP. Standard complex array
    // access guarantees interleaved real components; no complex read follows.
    diagonal = {reinterpret_cast<double*>(seed.data()), n};
    try {
      method.GapsInto(diagonal);
      diagonal_ready = true;
    } catch (const ArrayError& error) {
      if (error.Code() != ArrayErrorCode::kNumeric) {
        throw;
      }
      // A singular approximate diagonal does not make the true Jacobian
      // singular. Keep the original operator and use identity in that case.
    }
  }
  const auto action = [&](auto x, auto y) {
    clear(bar);
    ArrayRequire(x.strides()[0] == 1, ArrayErrorCode::kLayout);
    amplitude_pullback(T{}, std::span<const T>(x.data(), x.Size()), bar);
    space.Copy(vector(bar), y);
  };
  const auto precondition = [&](auto x, auto y, SolverStep) {
    if constexpr (kHasGaps) {
      if (diagonal_ready) {
        for (std::size_t i = 0; i < n; ++i) {
          y.At({i}) = x.At({i}) / diagonal[i];
        }
        return;
      }
    }
    space.Copy(x, y);
  };
  report =
      GmresInto(space, action, precondition, vector(std::span<const T>(rhs)),
                vector(z), options, krylov);
  report.output_valid = false;
  if (report.status != SolverStatus::kConverged) {
    return report;
  }
  clear(bar);
  clear(fields);
  pullback(T{1}, std::span<const T>(z), bar, fields);
  report.Verify(space.Norm(vector(bar)));
  if (!std::isfinite(report.true_residual) ||
      !std::ranges::all_of(fields,
                           [](T value) { return SolverFinite(value); })) {
    report.status = SolverStatus::kNonfinite;
  } else if (report.true_residual > report.threshold) {
    report.status = SolverStatus::kIterationLimit;
  } else {
    std::ranges::copy(fields, field_gradient.begin());
    report.output_valid = true;
  }
  return report;
}

template <class T, class Method, class Validate, class Pullback>
SolverReport CCAdjointInto(Method& method, std::span<const T> q, std::span<T> z,
                           std::span<T> field_gradient,
                           std::span<const T> physical_values,
                           const LinearSolverOptions& options,
                           SolverWorkspace<NDArraySpace<T>>& krylov,
                           std::span<T> scratch, double primal_tolerance,
                           Validate&& validate, Pullback&& pullback) {
  return CCAdjointInto<T>(
      method, q, z, field_gradient, physical_values, options, krylov, scratch,
      primal_tolerance, std::forward<Validate>(validate), pullback,
      [&](T energy, std::span<const T> seed, std::span<T> bar) {
        // The core validates scratch before invoking either callback.
        auto fields = scratch.subspan(3 * method.AmplitudeElements(),
                                      method.FieldElements());
        std::fill(fields.begin(), fields.end(), T{});
        pullback(energy, seed, bar, fields);
      });
}

template <class T, class Method, class Validate>
SolverReport CCAdjointInto(Method& method, std::span<const T> q, std::span<T> z,
                           std::span<T> field_gradient,
                           std::span<const T> physical_values,
                           const LinearSolverOptions& options,
                           SolverWorkspace<NDArraySpace<T>>& krylov,
                           std::span<T> scratch, double primal_tolerance,
                           Validate&& validate) {
  return CCAdjointInto<T>(method, q, z, field_gradient, physical_values,
                          options, krylov, scratch, primal_tolerance,
                          std::forward<Validate>(validate),
                          [&](T energy, std::span<const T> seed,
                              std::span<T> bar, std::span<T> fields) {
                            method.VjpInto(q, energy, seed, bar, fields);
                          });
}

template <DerivativeScalar T, std::size_t n, std::size_t m>
static void CheckPSACCSDPullback(const std::array<NDArray<const T>, n>& inputs,
                                 const std::array<NDArray<const T>, m>& seed,
                                 const std::array<std::span<T>, n>& adjoints) {
  const auto reads = [&]<std::size_t... i>(std::index_sequence<i...>) {
    return std::array{([&] {
      const auto view = i < n ? inputs[i] : seed[i - n];
      return view.Rebind(view.Storage(), view.Origin());
    }())...};
  }(std::make_index_sequence<n + m>{});
  std::array<std::span<T>, n + 1> writes{};
  for (std::size_t i = 0; i < n; ++i) {
    ArrayRequire(adjoints[i].size() == inputs[i].Storage().size(),
                 ArrayErrorCode::kShape);
    writes[i] = adjoints[i];
    ArrayRequire(
        !ArrayRangesOverlap(adjoints[i].data(), adjoints[i].size_bytes(),
                            seed.data(), sizeof(seed)),
        ArrayErrorCode::kAliasing);
    ArrayRequire(
        !ArrayRangesOverlap(adjoints[i].data(), adjoints[i].size_bytes(),
                            adjoints.data(), sizeof(adjoints)),
        ArrayErrorCode::kAliasing);
  }
  // The last empty write is the existing checker's scratch port; complete
  // shared adjoint spans may coalesce, but partially overlapping spans cannot.
  CheckEinsumDerivativeBuffers<T>(reads, {}, writes,
                                  std::as_bytes(std::span(&inputs, 1)));
}

// Both maps are linear. Their JVP reuses the corresponding forward map.
template <bool expand, DerivativeScalar T, std::size_t from, std::size_t to>
static void PSACCSDCoordinateVjpInto(
    const std::array<NDArray<const T>, from>& inputs,
    const std::array<NDArray<const T>, to>& seed,
    const std::array<std::span<T>, from>& adjoints,
    const std::array<std::size_t, 3>& domains) {
  CheckPSACCSDPullback(inputs, seed, adjoints);
  for (std::size_t block = 0; block < seed.size(); ++block) {
    const auto& field = seed[block];
    ForEachPSACCSDIndex(field.shape(), {}, [&](std::size_t i, auto at) {
      const auto value = field.Read(field.LinearOffset(i));
      VisitPSACCSDTerms<expand>(
          domains, block, at,
          [&](std::size_t slot, auto source, double weight) {
            const auto& input = inputs[slot];
            const auto index = std::span(source).first(input.Rank());
            const auto delta = T(weight) * value;
            (adjoints[slot].data() + input.Origin())[input.Offset(index)] +=
                input.IsConjugated() ? ArrayConjugate(delta) : delta;
          });
    });
  }
}

// Adjoints are additive in the original physical storage, including views
// with negative strides, broadcasting, or conjugation.
template <DerivativeScalar T>
void ExpandPSACCSDVjpInto(const std::array<NDArray<const T>, 9>& inputs,
                          const std::array<NDArray<const T>, 5>& seed,
                          const std::array<std::span<T>, 9>& adjoints) {
  const auto domains = CheckPSACCSDStorage(inputs);
  CheckPSACCSDSpinBlocks(seed, domains[0], domains[1], domains[2]);
  PSACCSDCoordinateVjpInto<true>(inputs, seed, adjoints, domains);
}

template <DerivativeScalar T>
void ProjectPSACCSDVjpInto(const std::array<NDArray<const T>, 5>& inputs,
                           const std::array<NDArray<const T>, 9>& seed,
                           const std::array<std::span<T>, 5>& adjoints) {
  const auto domains = CheckPSACCSDStorage(seed);
  CheckPSACCSDSpinBlocks(inputs, domains[0], domains[1], domains[2]);
  PSACCSDCoordinateVjpInto<false>(inputs, seed, adjoints, domains);
}

}  // namespace autoqc
#endif  // AUTOQC_CC_RESPONSE_HPP
