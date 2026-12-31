#ifndef AUTOQC_WICK_OO_HPP
#define AUTOQC_WICK_OO_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/linear_solver.hpp"
#include "utils/ndarray.hpp"
#include "utils/newton.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wick/orbital.hpp"

namespace autoqc {

template <class Method>
std::size_t CorrelatedResponseWorkspaceElements(Method& method) {
  const auto count =
      ArraySizeAdd(ArraySizeAdd(ArrayMultiply(4, method.AmplitudeElements()),
                                ArrayMultiply(2, method.FieldElements())),
                   method.VjpJvpWorkspaceElements());
  (void)ArrayMultiply(count, sizeof(typename Method::T));
  return count;
}

// Matrix-free implicit response shared by MP/CC; the binding validates its
// owned regions before the common shape/Krylov checks and numerical execution.
enum class CorrelatedAdjointPreconditioning : std::uint8_t { kIdentity, kGaps };
template <class T,
          CorrelatedAdjointPreconditioning preconditioning =
              CorrelatedAdjointPreconditioning::kIdentity,
          class Method, class Validate>
SolverReport CorrelatedResponseInto(
    Method& method, std::span<const T> q, std::span<const T> z,
    std::span<const T> field_direction, std::span<T> direction,
    std::span<T> z_direction, std::span<T> field_gradient,
    std::span<T> field_gradient_direction, std::span<const T> physical_values,
    const LinearSolverOptions& options,
    SolverWorkspace<NDArraySpace<T>>& krylov, std::span<T> scratch,
    double root_tolerance, Validate&& validate) {
  options.Validate();
  ArrayRequire(std::isfinite(root_tolerance) && root_tolerance > 0,
               ArrayErrorCode::kNumeric);
  validate(std::array{z, field_direction},
           std::array{direction, z_direction, field_gradient,
                      field_gradient_direction, scratch},
           krylov.Backing());
  const auto n = method.AmplitudeElements(), nf = method.FieldElements();
  ArrayRequire(z.size() == n && direction.size() == n &&
                   z_direction.size() == n && field_direction.size() == nf &&
                   field_gradient.size() == nf &&
                   field_gradient_direction.size() == nf,
               ArrayErrorCode::kShape);
  ArrayRequire(scratch.size() >= CorrelatedResponseWorkspaceElements(method),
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
                    vector(field_direction), vector(direction),
                    vector(z_direction), vector(field_gradient),
                    vector(field_gradient_direction), vector(scratch),
                    vector(physical_values));
  for (auto metadata : {std::as_bytes(std::span(&krylov, 1)),
                        std::as_bytes(std::span(&krylov.Plan(), 1)),
                        std::as_bytes(std::span(&options, 1))}) {
    ArrayCheckScratch(metadata, vector(direction), vector(z_direction),
                      vector(field_gradient), vector(field_gradient_direction),
                      vector(scratch));
  }
  const auto clear = [](std::span<T> values) {
    std::fill(values.begin(), values.end(), T{});
  };
  const BlasThreadScope threads(SolverThreads(options.execution));
  const auto zero = scratch.first(n), rhs = scratch.subspan(n, n),
             bar = scratch.subspan(2 * n, n),
             residual = scratch.subspan(3 * n, n),
             fields = scratch.subspan(4 * n, nf),
             dfields = scratch.subspan(ArraySizeAdd(4 * n, nf), nf),
             inner = scratch.subspan(ArraySizeAdd(4 * n, 2 * nf));
  SolverReport report;
  report.output_valid = false;
  const auto energy = method.ValueResidualInto(q, residual);
  clear(zero);
  clear(bar);
  clear(fields);
  method.VjpInto(q, T{1}, z, bar, fields);
  const auto primal = space.Norm(vector(residual)),
             left = space.Norm(vector(bar));
  if (!SolverFinite(energy) || !std::isfinite(primal) || !std::isfinite(left)) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  if (primal > root_tolerance || left > root_tolerance) {
    report.status = SolverStatus::kInvalidAssumption;
    return report;
  }
  constexpr bool kHasGaps =
      preconditioning == CorrelatedAdjointPreconditioning::kGaps &&
      (std::same_as<T, double> || std::same_as<T, std::complex<double>>) &&
      requires(std::span<double> diagonal) {
        { method.GapsInto(diagonal) } -> std::same_as<void>;
      };
  std::span<double> diagonal;
  bool diagonal_ready = false;
  if constexpr (kHasGaps) {
    // The checked primal residual is dead. Keep the same correction space
    // as the warm-started adjoint solve at nearby fields.
    diagonal = {reinterpret_cast<double*>(residual.data()), n};
    try {
      method.GapsInto(diagonal);
      diagonal_ready = true;
    } catch (const ArrayError& error) {
      if (error.Code() != ArrayErrorCode::kNumeric) {
        throw;
      }
    }
  }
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
  (void)method.JvpInto(q, zero, field_direction, rhs);
  for (auto& x : rhs) {
    x = -x;
  }
  const auto action = [&](auto x, auto y) {
    (void)method.JvpInto(q, std::span<const T>(x.data(), x.Size()), {},
                         std::span<T>(y.data(), y.Size()));
  };
  const auto identity = [&](auto x, auto y, SolverStep) { space.Copy(x, y); };
  clear(direction);
  report = GmresInto(space, action, identity, vector(std::span<const T>(rhs)),
                     vector(direction), options, krylov);
  report.output_valid = false;
  if (report.status != SolverStatus::kConverged) {
    return report;
  }
  clear(bar);
  clear(dfields);
  method.VjpJvpInto(q, direction, field_direction, T{1}, T{}, z, zero, bar,
                    dfields, inner);
  for (std::size_t i = 0; i < n; ++i) {
    rhs[i] = -bar[i];
  }
  const auto adjoint = [&](auto x, auto y) {
    clear(bar);
    clear(dfields);
    method.VjpInto(q, T{}, std::span<const T>(x.data(), x.Size()), bar,
                   dfields);
    space.Copy(vector(std::span<const T>(bar)), y);
  };
  clear(z_direction);
  const auto tangent_report = report;
  report =
      GmresInto(space, adjoint, precondition, vector(std::span<const T>(rhs)),
                vector(z_direction), options, krylov);
  // Both solves share backing; work and timings accumulate, final residuals
  // and status describe the adjoint response.
  report.work.a_calls += tangent_report.work.a_calls;
  report.work.a_vectors += tangent_report.work.a_vectors;
  report.work.p_calls += tangent_report.work.p_calls;
  report.work.p_vectors += tangent_report.work.p_vectors;
  report.work.b_calls += tangent_report.work.b_calls;
  report.work.b_vectors += tangent_report.work.b_vectors;
  report.work.adjoint_calls += tangent_report.work.adjoint_calls;
  report.work.reductions += tangent_report.work.reductions;
  report.work.norms += tangent_report.work.norms;
  report.work.verification_vectors += tangent_report.work.verification_vectors;
  report.work.denominator_corrections +=
      tangent_report.work.denominator_corrections;
  report.timings.action += tangent_report.timings.action;
  report.timings.preconditioner += tangent_report.timings.preconditioner;
  report.timings.orthogonalization += tangent_report.timings.orthogonalization;
  report.timings.projection += tangent_report.timings.projection;
  report.timings.small_matrix += tangent_report.timings.small_matrix;
  report.timings.restart += tangent_report.timings.restart;
  report.timings.verification += tangent_report.timings.verification;
  report.iterations += tangent_report.iterations;
  report.restarts += tangent_report.restarts;
  report.last_verified_iteration += tangent_report.iterations;
  report.output_valid = false;
  if (report.status != SolverStatus::kConverged) {
    return report;
  }
  clear(bar);
  clear(dfields);
  method.VjpJvpInto(q, direction, field_direction, T{1}, T{}, z, z_direction,
                    bar, dfields, inner);
  report.Verify(space.Norm(vector(bar)));
  if (!std::isfinite(report.true_residual) ||
      !std::ranges::all_of(fields, [](T x) { return SolverFinite(x); }) ||
      !std::ranges::all_of(dfields, [](T x) { return SolverFinite(x); })) {
    report.status = SolverStatus::kNonfinite;
  } else if (report.true_residual > report.threshold) {
    report.status = SolverStatus::kIterationLimit;
  } else {
    std::ranges::copy(fields, field_gradient.begin());
    std::ranges::copy(dfields, field_gradient_direction.begin());
    report.output_valid = true;
  }
  return report;
}

// Owns optimized coefficients and independent t/z/chart coordinates; the
// original SCF result and its resource lease survive every numerical buffer.
template <class Reference, class ReportType>
class CorrelatedOrbitalResult {
 public:
  using T = Reference::Scalar;
  using Physical = CorrelatedOrbitalWorkspace<Reference>;
  static constexpr auto kCoefficientSets = Physical::kCoefficientSets;
  CorrelatedOrbitalResult(const CorrelatedOrbitalResult&) = delete;
  CorrelatedOrbitalResult& operator=(const CorrelatedOrbitalResult&) = delete;
  CorrelatedOrbitalResult& operator=(CorrelatedOrbitalResult&&) = delete;
  bool Converged() const {
    return orbital_report.status == SolverStatus::kConverged;
  }
  double TotalEnergy() const {
    return orbital_report.total_energy;
  }
  double CorrelationEnergy() const {
    return orbital_report.total_energy - orbital_report.reference_energy;
  }
  const ReportType& Report() const {
    return orbital_report;
  }
  const Reference& ReferenceState() const& {
    return reference_state;
  }
  const Reference& ReferenceState() const&& = delete;
  NDArray<const T, 2> Coefficients(std::size_t set = 0) const& {
    ArrayRequire(orbital_report.output_valid, ArrayErrorCode::kNumeric);
    return CoefficientView(set);
  }
  NDArray<const T, 2> Coefficients(std::size_t = 0) const&& = delete;
  NDArray<const T, 1> Amplitudes() const& {
    ArrayRequire(orbital_report.output_valid, ArrayErrorCode::kNumeric);
    return {amplitude_buffer.Span(), {amplitude_buffer.Size()}};
  }
  NDArray<const T, 1> Amplitudes() const&& = delete;
  NDArray<const T, 1> Lambda() const& {
    ArrayRequire(orbital_report.output_valid, ArrayErrorCode::kNumeric);
    return {lambda_buffer.Span(), {lambda_buffer.Size()}};
  }
  NDArray<const T, 1> Lambda() const&& = delete;
  NDArray<const T, 1> Coordinates(std::size_t set = 0) const& {
    return CoordinateView(point_buffer, set);
  }
  NDArray<const T, 1> Coordinates(std::size_t = 0) const&& = delete;
  NDArray<const T, 1> OrbitalGradient(std::size_t set = 0) const& {
    return CoordinateView(gradient_buffer, set);
  }
  NDArray<const T, 1> OrbitalGradient(std::size_t = 0) const&& = delete;
  std::span<const SCFOrbitalChart::Pair> Pairs(std::size_t set = 0) const& {
    ArrayRequire(set < kCoefficientSets, ArrayErrorCode::kBounds);
    return pair_buffers[set].Span();
  }
  std::span<const SCFOrbitalChart::Pair> Pairs(std::size_t = 0) const&& =
      delete;

 protected:
  CorrelatedOrbitalResult(CorrelatedOrbitalResult&&) = default;
  ~CorrelatedOrbitalResult() = default;
  explicit CorrelatedOrbitalResult(Reference reference)
      : reference_state(std::move(reference)) {}
  // ROHF CC numbers occupied lists relative to the majority spin.
  template <class Occupied>
  void PrepareChart(std::size_t s, std::optional<SCFOrbitalChart>& chart,
                    NDArray<const T, 2> base, const Occupied& occupied,
                    EinsumExecutionPolicy execution, Allocator scratch,
                    std::size_t majority = 0) {
    const auto& scf = reference_state.SCF();
    const auto owner = scf.Molecule().ResourceOwner();
    const auto allocator = scf.Molecule().GetAllocator();
    const auto rank = scf.Report().rank, rows = base.shape()[0];
    ArrayRequire(!base.IsConjugated() && base.IsNonOverlapping(),
                 ArrayErrorCode::kLayout);
    // Check only the metric, not a canonical Fock gauge (ROHF differs).
    {
      auto sc = AllocateSolverBuffer<T>(scratch, ArrayMultiply(rows, rank));
      auto gram = AllocateSolverBuffer<T>(scratch, ArrayMultiply(rank, rank));
      NDArray<T, 2> product(sc.Span(), {rows, rank}),
          metric(gram.Span(), {rank, rank});
      ArrayRequire(
          MatmulWorkspace(scf.Overlap(), base, product) == 0 &&
              MatmulWorkspace(base.Adjoint(), product.AsConst(), metric) == 0,
          ArrayErrorCode::kWorkspace);
      MatmulInto(execution, scf.Overlap(), base, product);
      MatmulInto(execution, base.Adjoint(), product.AsConst(), metric);
      for (std::size_t p = 0; p < rank; ++p) {
        for (std::size_t q = 0; q < rank; ++q) {
          ArrayRequire(SolverFinite(metric.At({p, q})) &&
                           std::abs(metric.At({p, q}) - T(p == q)) <= 1e-8,
                       ArrayErrorCode::kNumeric);
        }
      }
    }
    constexpr auto occupation_rows =
        kCoefficientSets == 2 ? 1 : Physical::kFockChannels;
    {
      auto occupations = AllocateSolverBuffer<double>(
          scratch, ArrayMultiply(occupation_rows, rank));
      auto active = AllocateSolverBuffer<std::uint8_t>(scratch, rank);
      std::fill(active.Span().begin(), active.Span().end(), std::uint8_t{1});
      for (std::size_t h = 0; h < occupation_rows; ++h) {
        const auto spin = kCoefficientSets == 2 ? s : h;
        const auto o = occupied[spin ^ majority];
        for (std::size_t p = 0; p < rank; ++p) {
          const auto n = scf.Occupations(spin)[p];
          occupations.Span()[h * rank + p] = n;
          if (n > 0 && std::ranges::find(o, p) == o.end()) {
            active.Span()[p] = 0;
          }
        }
      }
      chart.emplace(
          NDArray<const double, 2>(occupations.Span(), {occupation_rows, rank}),
          scratch, active.Span(), owner->AvailableBytes());
    }
    const auto count = chart->Coordinates();
    coordinate_offsets[s + 1] = ArraySizeAdd(coordinate_offsets[s], count);
    orbital_report.coordinates[s] = count;
    pair_buffers[s] =
        AllocateSolverBuffer<SCFOrbitalChart::Pair>(allocator, count);
    std::ranges::copy(chart->Pairs(), pair_buffers[s].Span().begin());
    coefficient_buffers[s] =
        AllocateSolverBuffer<T>(allocator, base.Storage().size());
    std::ranges::copy(base.Storage(), coefficient_buffers[s].Span().begin());
  }
  void PrepareVariables(std::size_t count, std::span<const T> initial_point) {
    const auto allocator = reference_state.SCF().Molecule().GetAllocator();
    const auto coordinates = coordinate_offsets.back();
    ArrayRequire(initial_point.empty() || initial_point.size() == coordinates,
                 ArrayErrorCode::kShape);
    amplitude_buffer = AllocateSolverBuffer<T>(allocator, count);
    lambda_buffer = AllocateSolverBuffer<T>(allocator, count);
    point_buffer = AllocateSolverBuffer<T>(allocator, coordinates);
    gradient_buffer = AllocateSolverBuffer<T>(allocator, coordinates);
  }
  using Charts = std::array<std::optional<SCFOrbitalChart>, kCoefficientSets>;

  typename Physical::Coefficients Rotate(
      const Charts& charts, const typename Physical::Coefficients& base,
      std::span<const T> x) {
    typename Physical::Coefficients c{};
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      c[s] = CoefficientView(s);
      const auto xs =
          x.subspan(coordinate_offsets[s], orbital_report.coordinates[s]);
      NDArray<T, 2> target(
          coefficient_buffers[s].Span(), {c[s].shape()[0], c[s].shape()[1]},
          {c[s].strides()[0], c[s].strides()[1]}, c[s].Origin());
      charts[s]->RotateInto(base[s], {xs, {xs.size()}}, target);
    }
    return c;
  }
  void RotationGradient(const Charts& charts,
                        const typename Physical::Coefficients& base,
                        std::span<const T> x,
                        const typename Physical::Adjoints& cbars,
                        std::span<T> scratch) {
    auto gradient = gradient_buffer.Span();
    std::ranges::fill(gradient, T{});
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      const auto c = CoefficientView(s);
      const auto xs =
          x.subspan(coordinate_offsets[s], orbital_report.coordinates[s]);
      charts[s]->RotateVjpInto(
          base[s], {xs, {xs.size()}}, c.Rebind(cbars[s], c.Origin()),
          gradient.subspan(coordinate_offsets[s], xs.size()), scratch);
    }
  }
  std::size_t OrbitalResultBytes() const {
    auto bytes = ArraySizeAdd(
        ArraySizeAdd(amplitude_buffer.Bytes(), lambda_buffer.Bytes()),
        ArraySizeAdd(point_buffer.Bytes(), gradient_buffer.Bytes()));
    for (std::size_t s = 0; s < kCoefficientSets; ++s) {
      bytes = ArraySizeAdd(bytes, ArraySizeAdd(coefficient_buffers[s].Bytes(),
                                               pair_buffers[s].Bytes()));
    }
    return bytes;
  }
  NDArray<const T, 2> CoefficientView(std::size_t set) const {
    ArrayRequire(set < kCoefficientSets, ArrayErrorCode::kBounds);
    const auto original = reference_state.SCF().Coefficients(set);
    return {coefficient_buffers[set].Span(),
            {original.shape()[0], reference_state.SCF().Report().rank},
            {original.strides()[0], original.strides()[1]},
            original.Origin()};
  }
  NDArray<const T, 1> CoordinateView(const Buffer<T>& data,
                                     std::size_t set) const {
    ArrayRequire(orbital_report.output_valid, ArrayErrorCode::kNumeric);
    ArrayRequire(set < kCoefficientSets, ArrayErrorCode::kBounds);
    const auto count = coordinate_offsets[set + 1] - coordinate_offsets[set];
    return {data.Span().subspan(coordinate_offsets[set], count), {count}};
  }
  Reference reference_state;
  std::array<Buffer<T>, kCoefficientSets> coefficient_buffers;
  std::array<Buffer<SCFOrbitalChart::Pair>, kCoefficientSets> pair_buffers;
  std::array<std::size_t, kCoefficientSets + 1> coordinate_offsets{};
  Buffer<T> amplitude_buffer, lambda_buffer, point_buffer, gradient_buffer;
  ReportType orbital_report;
};

template <class Result>
void CheckCorrelatedHessianOutput(const Result& result,
                                  std::span<const typename Result::T> direction,
                                  std::span<typename Result::T> output) {
  ArrayRequire(result.Report().output_valid &&
                   result.Report().primal_status == SolverStatus::kConverged &&
                   result.Report().adjoint_status == SolverStatus::kConverged,
               ArrayErrorCode::kNumeric);
  std::size_t count = 0;
  for (std::size_t s = 0; s < Result::kCoefficientSets; ++s) {
    count = ArraySizeAdd(count, result.Coordinates(s).Size());
  }
  ArrayRequire(direction.size() == count && output.size() == count,
               ArrayErrorCode::kShape);
  for (auto x : direction) {
    ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
  }
  const auto vector = [](auto values) {
    return NDArray<typename decltype(values)::element_type, 1>(values,
                                                               {values.size()});
  };
  const auto bytes = std::as_bytes(output);
  const auto& scf = result.ReferenceState().SCF();
  ArrayCheckScratch(bytes, vector(direction), result.Amplitudes(),
                    result.Lambda(), scf.Hcore(), scf.Overlap());
  ArrayCheckScratch(std::as_bytes(std::span(&result, 1)), vector(output));
  ArrayCheckScratch(std::as_bytes(std::span(&scf, 1)), vector(output));
  for (std::size_t s = 0; s < Result::kCoefficientSets; ++s) {
    ArrayCheckScratch(bytes, result.Coordinates(s), result.OrbitalGradient(s),
                      result.Coefficients(s));
    ArrayCheckScratch(std::as_bytes(result.Pairs(s)), vector(output));
  }
  for (std::size_t s = 0; s < scf.Channels(); ++s) {
    ArrayCheckScratch(bytes, scf.Coefficients(s), scf.Fock(s),
                      vector(scf.Energies(s)), vector(scf.Occupations(s)));
  }
}

// Bind the response scratch to existing physical fields and chart. Each action
// reads the currently accepted result, so the same binding serves all steps.
template <class Result, class Physical, class Work, class Charts, class Consume>
static void WithCorrelatedHessianAction(
    const Result& result, Physical& physical, Work& work, const Charts& charts,
    const std::array<std::size_t, Physical::kCoefficientSets + 1>& offsets,
    BudgetAllocator<>& phase, const LinearSolverOptions& linear,
    SolverWorkspace<NDArraySpace<typename Physical::T>>& krylov,
    double root_tolerance, std::span<const std::byte> method_metadata,
    Consume&& consume) {
  using T = Physical::T;
  constexpr auto sets = Physical::kCoefficientSets;
  const auto allocate = [&](std::size_t count) {
    return AllocateSolverBuffer<T>(phase.GetAllocator(), count);
  };
  const auto base = physical.BaseCoefficients();
  typename Physical::Directions dc{};
  typename Physical::Adjoints cbar{}, dcbar{};
  std::array<Buffer<T>, sets> directions, bars, dbars;
  std::size_t chart_elements = 0;
  for (std::size_t s = 0; s < sets; ++s) {
    directions[s] = allocate(base[s].Storage().size());
    bars[s] = allocate(base[s].Storage().size());
    dbars[s] = allocate(base[s].Storage().size());
    dc[s] = directions[s].Span();
    cbar[s] = bars[s].Span();
    dcbar[s] = dbars[s].Span();
    chart_elements = std::max(
        {chart_elements,
         charts[s]->RotateJvpWorkspaceElements(base[s].shape()[0]),
         charts[s]->RotateVjpJvpWorkspaceElements(base[s].shape()[0])});
  }
  auto dt = allocate(work.AmplitudeElements()),
       dz = allocate(work.AmplitudeElements()),
       fields = allocate(work.FieldElements()),
       field_dot = allocate(work.FieldElements()),
       field_direction = allocate(work.FieldElements()),
       response_scratch = allocate(work.ResponseWorkspaceElements()),
       physical_scratch = allocate(std::max(
           {physical.JvpWorkspaceElements(), physical.VjpWorkspaceElements(),
            physical.VjpJvpWorkspaceElements()})),
       chart_scratch = allocate(chart_elements),
       candidate = allocate(offsets.back());
  const auto matrix = [](auto storage, auto model) {
    return NDArray<typename decltype(storage)::element_type, 2>(
        storage, {model.shape()[0], model.shape()[1]},
        {model.strides()[0], model.strides()[1]}, model.Origin());
  };
  const auto clear = [](auto values) {
    std::fill(values.begin(), values.end(), T{});
  };
  const auto apply = [&](std::span<const T> direction, std::span<T> output) {
    const auto allocations =
        phase.Stats().allocations + work.Allocations() + physical.Allocations();
    const auto check_allocations = [&] {
      ArrayRequire(allocations == phase.Stats().allocations +
                                      work.Allocations() +
                                      physical.Allocations(),
                   ArrayErrorCode::kWorkspace);
    };
    CheckCorrelatedHessianOutput(result, direction, output);
    typename Physical::Coefficients current = base;
    for (std::size_t s = 0; s < sets; ++s) {
      current[s] = result.Coefficients(s);
    }
    ArrayCheckScratch(method_metadata, NDArray<T, 1>(output, {output.size()}));
    for (std::size_t s = 0; s < sets; ++s) {
      clear(directions[s].Span());
      charts[s]->RotateJvpInto(
          base[s], result.Coordinates(s),
          direction.subspan(offsets[s], offsets[s + 1] - offsets[s]),
          matrix(directions[s].Span(), base[s]), chart_scratch.Span());
    }
    physical.JvpInto(current, dc, field_direction.Span(),
                     physical_scratch.Span());
    work.Update();
    auto report = work.ResponseInto(
        result.Amplitudes().Storage(), result.Lambda().Storage(),
        field_direction.Span(), dt.Span(), dz.Span(), fields.Span(),
        field_dot.Span(), linear, krylov, response_scratch.Span(),
        root_tolerance);
    if (!report.output_valid) {
      check_allocations();
      return report;
    }
    for (std::size_t s = 0; s < sets; ++s) {
      clear(cbar[s]);
      clear(dcbar[s]);
    }
    physical.VjpInto(current, fields.Span(), cbar, physical_scratch.Span());
    physical.VjpJvpInto(current, dc, fields.Span(), field_dot.Span(), dcbar,
                        physical_scratch.Span());
    clear(candidate.Span());
    for (std::size_t s = 0; s < sets; ++s) {
      charts[s]->RotateVjpJvpInto(
          base[s], result.Coordinates(s),
          direction.subspan(offsets[s], offsets[s + 1] - offsets[s]),
          matrix(std::span<const T>(cbar[s]), base[s]),
          matrix(std::span<const T>(dcbar[s]), base[s]),
          candidate.Span().subspan(offsets[s], offsets[s + 1] - offsets[s]),
          chart_scratch.Span());
    }
    check_allocations();
    if (!std::ranges::all_of(candidate.Span(),
                             [](T value) { return SolverFinite(value); })) {
      report.status = SolverStatus::kNonfinite;
      report.output_valid = false;
    } else {
      std::ranges::copy(candidate.Span(), output.begin());
    }
    return report;
  };
  static_assert(std::is_void_v<std::invoke_result_t<Consume, decltype(apply)&>>,
                "The prepared Hessian action cannot escape its callback");
  std::forward<Consume>(consume)(apply);
}

// The callback borrows one non-reentrant Hessian action. All numeric storage
// is prepared once; only a fully computed, finite HVP is published to output.
template <class Work, class Reference, class Result, class Consume>
void WithCorrelatedHessian(const Reference& reference, const Result& result,
                           GtoBackend backend, const ExecutionPolicy& execution,
                           LinearSolverOptions linear, double root_tolerance,
                           std::span<const std::byte> method_metadata,
                           Consume&& consume) {
#ifdef _OPENMP
  ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
  reference.Validate();
  result.ReferenceState().Validate();
  linear.Validate();
  ArrayRequire(std::isfinite(root_tolerance) && root_tolerance > 0,
               ArrayErrorCode::kNumeric);
  ArrayRequire(result.Report().output_valid &&
                   result.Report().primal_status == SolverStatus::kConverged &&
                   result.Report().adjoint_status == SolverStatus::kConverged,
               ArrayErrorCode::kNumeric);
  const auto& scf = reference.SCF();
  const auto& saved = result.ReferenceState().SCF();
  ArrayRequire(scf.Identity() == saved.Identity() &&
                   scf.Frame() == saved.Frame() &&
                   scf.Channels() == saved.Channels() &&
                   scf.Report().rank == saved.Report().rank &&
                   reference.HamiltonianModel().Identity(BasisDigest{}) ==
                       result.ReferenceState().HamiltonianModel().Identity(
                           BasisDigest{}),
               ArrayErrorCode::kLayout);
  for (std::size_t s = 0; s < scf.Channels(); ++s) {
    ArrayRequire(scf.Coefficients(s).Storage().data() ==
                     saved.Coefficients(s).Storage().data(),
                 ArrayErrorCode::kLayout);
  }
  const auto threading = ThreadingFor(execution);
  threading.Validate(execution.blas, execution.max_threads);
  const BlasThreadScope threads(threading.blas_threads);
  linear.execution = {threading.blas_threads, execution.blas};
  using T = Reference::Scalar;
  using Physical = CorrelatedOrbitalWorkspace<Reference>;
  constexpr auto sets = Physical::kCoefficientSets,
                 channels = Physical::kFockChannels;
  using Charts = std::array<std::optional<SCFOrbitalChart>, sets>;
  using Buffers = std::array<Buffer<T>, sets>;
  const auto owner = scf.Molecule().ResourceOwner();
  ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
  const auto fixed = ArraySizeAdd(
      sizeof(Physical) + sizeof(Work) + sizeof(Charts) + 3 * sizeof(Buffers),
      sizeof(SolverWorkspacePlan<NDArraySpace<T>>) +
          sizeof(SolverWorkspace<NDArraySpace<T>>));
  const auto admission = owner->ReserveExternalBytes(fixed);
  WithCorrelatedOrbitalWorkspace(
      result.ReferenceState(), backend, execution, [&](Physical& physical) {
        const auto local = EinsumPolicyFor(execution);
        Work work(physical, result.Report().frozen_core, local);
        BudgetAllocator phase(scf.Molecule().GetAllocator(),
                              owner->AvailableBytes());
        Charts charts;
        std::array<std::size_t, sets + 1> offsets{};
        const auto rank = scf.Report().rank;
        for (std::size_t s = 0; s < sets; ++s) {
          constexpr auto rows = sets == 2 ? 1 : channels;
          auto occupations = AllocateSolverBuffer<double>(
              phase.GetAllocator(), ArrayMultiply(rows, rank));
          for (std::size_t h = 0; h < rows; ++h) {
            std::ranges::copy(scf.Occupations(sets == 2 ? s : h),
                              occupations.Span().begin() + h * rank);
          }
          const auto pairs = result.Pairs(s);
          ArrayRequire(std::ranges::is_sorted(pairs), ArrayErrorCode::kLayout);
          charts[s].emplace(
              NDArray<const double, 2>(occupations.Span(), {rows, rank}),
              phase.GetAllocator(), std::span<const std::uint8_t>{},
              owner->AvailableBytes(), [pairs](auto p, auto q) {
                return std::ranges::binary_search(pairs,
                                                  SCFOrbitalChart::Pair{p, q});
              });
          ArrayRequire(std::ranges::equal(pairs, charts[s]->Pairs()) &&
                           result.Coordinates(s).Size() == pairs.size(),
                       ArrayErrorCode::kLayout);
          offsets[s + 1] = ArraySizeAdd(offsets[s], pairs.size());
        }
        const NDArraySpace<T> space(work.AmplitudeElements());
        linear.restart =
            std::max(1UZ, std::min(linear.restart, work.AmplitudeElements()));
        const auto plan =
            GmresWorkspace(space, linear, owner->AvailableBytes());
        auto backing = plan.Allocate(phase.GetAllocator());
        if (!backing) {
          throw std::bad_alloc();
        }
        SolverWorkspace krylov(plan, space, backing.Value().Span());
        if constexpr (requires { work.PrepareExecution(); }) {
          work.PrepareExecution();
        }
        WithCorrelatedHessianAction(
            result, physical, work, charts, offsets, phase, linear, krylov,
            root_tolerance, method_metadata, std::forward<Consume>(consume));
      });
}

// An inexact Newton solve still gives a merit descent direction when its
// verified residual is smaller than the orbital gradient.
template <class Space, class Gradient, class View, class Apply,
          class Preconditioner = IdentityPreconditioner>
static BFGSDirectionReport CorrelatedStationaryDirectionInto(
    const Space& space, double gradient_norm, Gradient gradient, View rhs,
    View direction, const LinearSolverOptions& options,
    SolverWorkspace<Space>& work, Apply&& apply, std::size_t& matvecs,
    Preconditioner preconditioner = {}) {
  space.Copy(gradient, rhs);
  space.Scale(-1., rhs);
  space.Fill(direction);
  const auto solved = GmresInto(space, apply, preconditioner, rhs.AsConst(),
                                direction, options, work);
  matvecs = ArraySizeAdd(matvecs, solved.work.a_calls);
  if (!solved.output_valid || !solved.final_verified) {
    return {.status = solved.status};
  }
  const auto norm = space.Norm(direction);
  const auto relative_residual = solved.true_residual / gradient_norm;
  if (!std::isfinite(norm) || norm <= 0 || !(relative_residual < 1)) {
    return {.status = SolverStatus::kInvalidAssumption};
  }
  return {.output_valid = true,
          .norm = norm,
          .directional_derivative = relative_residual - 1};
}

// evaluate(x) publishes the current gradient and returns the verified inner
// state. accept() commits method-owned q/z only at accepted points. History
// stays in one fixed chart; rebasing needs explicit transport or reset.
template <class Space, class View, class Options, class Report, class Evaluate,
          class Accept, class Restore = std::nullptr_t,
          class Newton = std::nullptr_t>
auto OptimizeCorrelatedOrbitalsInto(
    const Space& space, SolverWorkspace<Space>& workspace, View point,
    View gradient, View trial, View direction, View old_gradient, View step,
    View difference, const Options& options, Report& report,
    Evaluate&& evaluate, Accept&& accept, Restore&& restore = nullptr,
    Newton&& newton = nullptr) {
  constexpr bool stationary =
      !std::same_as<std::remove_cvref_t<Newton>, std::nullptr_t>;
  options.Validate();
  const std::array vectors{point,        gradient, trial,     direction,
                           old_gradient, step,     difference};
  for (std::size_t i = 0; i < vectors.size(); ++i) {
    space.ValidateVector(vectors[i]);
    workspace.CheckDisjoint(vectors[i]);
    ArrayRequire(vectors[i].strides()[0] == 1 && vectors[i].Origin() == 0 &&
                     vectors[i].Storage().size() == vectors[i].Size(),
                 ArrayErrorCode::kLayout);
    for (std::size_t j = 0; j < i; ++j) {
      ArrayRequire(!space.Overlaps(vectors[i], vectors[j]),
                   ArrayErrorCode::kAliasing);
    }
  }
  BFGSHistory history;
  double inverse_scale = 1;
  if constexpr (!stationary) {
    (void)ValidateBFGSHistory(workspace, history);
  }
  auto accepted = evaluate(point.Storage());
  report.initial_energy = std::real(accepted.energy);
  report.status = accepted.status;
  if (accepted.status == SolverStatus::kConverged) {
    report.output_valid = true;
    accept();
    report.status = SolverStatus::kIterationLimit;
    for (;;) {
      if (accepted.norm <= options.gradient_tolerance) {
        report.status = SolverStatus::kConverged;
        break;
      }
      if (report.iterations == options.max_iterations) {
        break;
      }
      const auto search = [&] {
        if constexpr (stationary) {
          return newton(accepted, workspace, gradient.AsConst(), step,
                        direction);
        } else {
          const auto initial = [&](auto x, auto y) {
            space.Copy(x, y);
            space.Scale(inverse_scale, y);
          };
          return BFGSDirectionInto(space, workspace, history, initial, gradient,
                                   direction);
        }
      }();
      if (!search.output_valid) {
        report.status = search.status;
        break;
      }
      const auto scale = std::min(1., options.max_step / search.norm);
      space.Scale(scale, direction);
      const auto slope = search.directional_derivative * scale;
      if constexpr (!stationary) {
        space.Copy(gradient, old_gradient);
      }
      bool found = false;
      double length = 1;
      for (std::size_t attempt = 0; attempt < options.line_search_steps;
           ++attempt) {
        space.Copy(point, trial);
        space.Axpy(length, direction, trial);
        auto next = evaluate(trial.Storage());
        const auto sufficient = [&] {
          if constexpr (stationary) {
            // Directional derivative of the normalized squared residual.
            const auto ratio = next.norm / accepted.norm;
            return (1 - ratio) * (1 + ratio) >=
                   -2 * options.armijo * length * slope;
          } else {
            return std::real(next.energy) <=
                   std::real(accepted.energy) + options.armijo * length * slope;
          }
        };
        if (next.status == SolverStatus::kConverged && sufficient()) {
          if constexpr (!stationary) {
            space.Copy(trial, step);
            space.Axpy(-1, point, step);
            space.Copy(gradient, difference);
            space.Axpy(-1, old_gradient, difference);
            const auto update = PushBFGSHistoryInto(space, workspace, history,
                                                    step, difference);
            if (update.accepted) {
              const auto scale =
                  update.curvature / space.Dotc(difference, difference);
              if (std::isfinite(scale) && scale > 0) {
                inverse_scale = std::min(1., scale);
              }
            }
            history = update.history;
            report.bfgs_updates += update.accepted;
          }
          space.Copy(trial, point);
          accepted = next;
          accept();
          ++report.iterations;
          found = true;
          break;
        }
        ++report.backtracks;
        length *= .5;
      }
      if (!found) {
        // A rejected evaluation can overwrite method work buffers. Restore the
        // accepted orbitals, root, adjoint and gradient before returning.
        if constexpr (std::same_as<std::remove_cvref_t<Restore>,
                                   std::nullptr_t>) {
          accepted = evaluate(point.Storage());
          report.output_valid = accepted.status == SolverStatus::kConverged;
          if (report.output_valid) {
            accept();
          }
        } else {
          restore();
        }
        if constexpr (!stationary) {
          if (report.output_valid && history.size) {
            // Retry the restored point with steepest descent before declaring
            // stagnation; an empty-history failure cannot retry again.
            history = {};
            inverse_scale = 1;
            ++report.bfgs_restarts;
            continue;
          }
        }
        report.status =
            report.output_valid ? SolverStatus::kStagnation : accepted.status;
        break;
      }
    }
  }
  return accepted;
}

}  // namespace autoqc
#endif  // AUTOQC_WICK_OO_HPP
