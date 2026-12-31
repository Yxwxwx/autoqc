#ifndef AUTOQC_UTILS_LINEAR_SOLVER_HPP
#define AUTOQC_UTILS_LINEAR_SOLVER_HPP

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"

namespace autoqc {

struct LinearSolverOptions {
  SolverTolerance tolerance;
  std::size_t max_iterations = 1000, max_matvecs = 2000;
  std::size_t restart = 30, residual_check_interval = 20, stagnation_cycles = 3;
  double breakdown_cutoff = 128 * std::numeric_limits<double>::epsilon();
  OrthogonalizationOptions orthogonalization;
  SolverExecutionPolicy execution;
  bool profile = false;
  constexpr void Validate() const {
    tolerance.Validate();
    orthogonalization.Validate();
    (void)SolverThreads(execution);
    ArrayRequire(restart > 0 && residual_check_interval > 0);
    ArrayRequire(restart <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
    ArrayRequire(std::isfinite(breakdown_cutoff) && breakdown_cutoff > 0 &&
                     breakdown_cutoff < 1,
                 ArrayErrorCode::kNumeric);
  }
};

template <class Space>
constexpr auto PcgWorkspace(const Space& space,
                            const LinearSolverOptions& options = {},
                            std::size_t limit = kMaxAllocation) {
  options.Validate();
  if (!space.Dimension()) {
    return SolverWorkspacePlan<Space>::Prepare(space, 0, 0, 0, 0, {}, limit);
  }
  return SolverWorkspacePlan<Space>::Prepare(space, 6, 0, 0, 0, {}, limit);
}
template <class Space>
constexpr auto MinresWorkspace(const Space& space,
                               const LinearSolverOptions& options = {},
                               std::size_t limit = kMaxAllocation) {
  options.Validate();
  if (!space.Dimension()) {
    return SolverWorkspacePlan<Space>::Prepare(space, 0, 0, 0, 0, {}, limit);
  }
  return SolverWorkspacePlan<Space>::Prepare(space, 10, 0, 0, 0, {}, limit);
}
template <class Space>
static constexpr auto GmresWorkspaceWithVectors(
    const Space& space, const LinearSolverOptions& options, std::size_t vectors,
    std::size_t limit) {
  options.Validate();
  if (!space.Dimension()) {
    return SolverWorkspacePlan<Space>::Prepare(space, 0, 0, 0, 0, {}, limit);
  }
  const auto m = options.restart;
  return SolverWorkspacePlan<Space>::Prepare(
      space, vectors,
      ArraySizeAdd(ArrayMultiply(ArraySizeAdd(m, 1), m),
                   ArraySizeAdd(ArrayMultiply(5, m), 1)),
      m, 0, {}, limit);
}

template <class Space>
constexpr auto GmresWorkspace(const Space& space,
                              const LinearSolverOptions& options = {},
                              std::size_t limit = kMaxAllocation,
                              bool identity_preconditioner = false) {
  return GmresWorkspaceWithVectors(
      space, options,
      ArraySizeAdd(
          ArrayMultiply(identity_preconditioner ? 1 : 2, options.restart), 5),
      limit);
}

template <class Space, class B, class X>
void ValidateLinearSolverInputs(const Space& space, B b, X x,
                                const SolverWorkspace<Space>& workspace,
                                const SolverWorkspacePlan<Space>& needed) {
  space.ValidateVector(b);
  space.ValidateVector(x);
  ArrayRequire(!space.Overlaps(b, x), ArrayErrorCode::kAliasing);
  workspace.CheckDisjoint(b, x);
  ArrayRequire(
      workspace.Plan().Vectors() >= needed.Vectors() &&
          workspace.Small().size() >=
              needed.Memory().Slot(1).bytes / sizeof(typename Space::Scalar) &&
          workspace.Real().size() >=
              needed.Memory().Slot(2).bytes / sizeof(double),
      ArrayErrorCode::kWorkspace);
}

template <class Space, class B, class Workspace>
static SolverReport LinearSolveReport(const Space& space, B b,
                                      const LinearSolverOptions& options,
                                      Workspace& workspace) {
  SolverReport report;
  report.profile = options.profile;
  report.backing_bytes = workspace.Plan().Bytes();
  report.metadata_bytes = sizeof(workspace) + sizeof(workspace.Plan());
  report.capacity = workspace.Plan().Vectors();
  report.tolerance_scale = SolverNorm(space, b, &report.work);
  report.threshold = options.tolerance.Threshold(report.tolerance_scale);
  if (space.Dimension() == 0) {
    report.initial_residual = 0;
    report.Verify(0);
    report.status = SolverStatus::kConverged;
  }
  return report;
}
template <class Space, class B, class X>
SolverReport PrepareLinearSolve(const Space& space, B b, X x,
                                const LinearSolverOptions& options,
                                SolverWorkspace<Space>& workspace,
                                const SolverWorkspacePlan<Space>& needed) {
  options.Validate();
  ValidateLinearSolverInputs(space, b, x, workspace, needed);
  return LinearSolveReport(space, b, options, workspace);
}
template <class Space, class Operator, class X, class R, class W, class Form>
static bool VerifyLinearResidualFrom(const Space& space, Operator& op, X x,
                                     R residual, W ax,
                                     const LinearSolverOptions& options,
                                     SolverReport& report, Form&& form) {
  const SolverTimingScope timing(report.profile ? &report.timings.verification
                                                : nullptr);
  if (!SolverApply(space, op, x, ax, report, options.max_matvecs, true)) {
    return false;
  }
  form(residual, ax);
  const double norm = SolverNorm(space, residual, &report.work);
  if (!std::isfinite(norm)) {
    report.status = SolverStatus::kNonfinite;
    return false;
  }
  report.Verify(norm);
  return true;
}
template <class Space, class Operator, class B, class X, class R, class W>
bool VerifyLinearResidual(const Space& space, Operator& op, B b, X x,
                          R residual, W ax, const LinearSolverOptions& options,
                          SolverReport& report) {
  return VerifyLinearResidualFrom(
      space, op, x, residual, ax, options, report, [&](auto out, auto image) {
        space.Copy(b, out);
        space.Axpy(typename Space::Scalar{-1}, image, out);
      });
}
template <class Space, class X, class Y>
bool PositiveSolverDot(const Space& space, X x, Y y, double& value,
                       SolverReport& report, bool allow_zero = false) {
  const auto dot = space.Dotc(x, y);
  ++report.work.reductions;
  if (!SolverFinite(dot)) {
    report.status = SolverStatus::kNonfinite;
    return false;
  }
  if constexpr (std::is_same_v<typename Space::Scalar, double>) {
    // A real coefficient field has identically zero imaginary part; norm
    // products are needed only for the complex roundoff-defect test below.
    value = dot;
    if (value > 0 ||
        (allow_zero && value == 0 && SolverNorm(space, x, &report.work) == 0)) {
      return true;
    }
    report.status = SolverStatus::kInvalidAssumption;
    return false;
  }
  const auto nx = SolverNorm(space, x, &report.work),
             ny = SolverNorm(space, y, &report.work);
  const auto scale = ny > 0 && nx > std::numeric_limits<double>::max() / ny
                         ? std::numeric_limits<double>::max()
                         : nx * ny;
  if (!SolverReal(dot, scale, value) ||
      (allow_zero ? value < 0 || (value == 0 && nx > 0) : value <= 0)) {
    report.status = SolverStatus::kInvalidAssumption;
    return false;
  }
  return true;
}

// Fixed, Hermitian SPD A and P. True-residual replacement restarts the entire
// PCG recurrence; a replaced r is never combined with stale search history.
template <class Space, class Operator, class P, class B, class X,
          class Monitor = SolverContinue>
SolverReport PcgInto(const Space& space, Operator&& op, P&& preconditioner, B b,
                     X x, const LinearSolverOptions& options,
                     SolverWorkspace<Space>& workspace, Monitor monitor = {}) {
  using Scalar = typename Space::Scalar;
  auto report = PrepareLinearSolve(space, b, x, options, workspace,
                                   PcgWorkspace(space, options));
  const BlasThreadScope threads(SolverThreads(options.execution));
  ValidateSolverPreconditioner(preconditioner, space, x, workspace);
  if (space.Dimension() == 0) {
    return report;
  }
  report.estimated_kind = SolverResidualKind::kEuclidean;
  const auto vectors = workspace.Vectors();
  auto r = space.Column(vectors, 0), z = space.Column(vectors, 1);
  auto p = space.Column(vectors, 2), ap = space.Column(vectors, 3);
  auto ax = space.Column(vectors, 4), candidate = space.Column(vectors, 5);
  if (!std::isfinite(report.tolerance_scale) ||
      !std::isfinite(SolverNorm(space, x, &report.work))) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  if (!VerifyLinearResidual(space, op, b, x, r, ax, options, report)) {
    return report;
  }
  report.initial_residual = report.true_residual;
  if (report.true_residual <= report.threshold) {
    report.status = SolverStatus::kConverged;
    return report;
  }
  double previous_rz = 0;
  bool restart = true;
  while (report.iterations < options.max_iterations) {
    if (!monitor(SolverSnapshot{report})) {
      report.status = SolverStatus::kUserStop;
      return report;
    }
    if (!SolverPrecondition(space, preconditioner, r, z, {report.iterations},
                            report)) {
      return report;
    }
    double rz = 0;
    if (!PositiveSolverDot(space, r, z, rz, report)) {
      return report;
    }
    if (restart) {
      space.Copy(z, p);
      restart = false;
    } else {
      space.Scale(Scalar(rz / previous_rz), p);
      space.Axpy(Scalar{1}, z, p);
    }
    if (!SolverApply(space, op, p, ap, report, options.max_matvecs)) {
      return report;
    }
    double curvature = 0;
    if (!PositiveSolverDot(space, p, ap, curvature, report)) {
      return report;
    }
    const double alpha = rz / curvature;
    space.Copy(x, candidate);
    space.Axpy(Scalar(alpha), p, candidate);
    if (!std::isfinite(SolverNorm(space, candidate, &report.work))) {
      report.status = SolverStatus::kNonfinite;
      return report;
    }
    space.Copy(candidate, x);
    ++report.iterations;
    report.InvalidateResidual();
    space.Axpy(Scalar(-alpha), ap, r);
    report.estimated_residual = SolverNorm(space, r, &report.work);
    if (!std::isfinite(report.estimated_residual)) {
      report.status = SolverStatus::kNonfinite;
      return report;
    }
    previous_rz = rz;
    if (report.estimated_residual <= report.threshold ||
        report.iterations % options.residual_check_interval == 0 ||
        report.iterations == options.max_iterations) {
      if (!VerifyLinearResidual(space, op, b, x, r, ax, options, report)) {
        return report;
      }
      if (report.true_residual <= report.threshold) {
        report.status = SolverStatus::kConverged;
        return report;
      }
      restart = true;
      ++report.restarts;
    }
  }
  report.status = SolverStatus::kIterationLimit;
  return report;
}

// Preconditioned Lanczos uses v=P*r/beta and beta^2=r^H*P*r.
// This is MINRES in the P^{-1} metric, not Euclidean Lanczos on P*A.
template <class Space, class Operator, class P, class B, class X,
          class Monitor = SolverContinue>
SolverReport MinresInto(const Space& space, Operator&& op, P&& preconditioner,
                        B b, X x, const LinearSolverOptions& options,
                        SolverWorkspace<Space>& workspace,
                        Monitor monitor = {}) {
  using Scalar = typename Space::Scalar;
  auto report = PrepareLinearSolve(space, b, x, options, workspace,
                                   MinresWorkspace(space, options));
  const BlasThreadScope threads(SolverThreads(options.execution));
  ValidateSolverPreconditioner(preconditioner, space, x, workspace);
  if (space.Dimension() == 0) {
    return report;
  }
  report.estimated_kind = SolverResidualKind::kPreconditioned;
  const auto vectors = workspace.Vectors();
  auto previous = space.Column(vectors, 0), residual = space.Column(vectors, 1);
  auto z = space.Column(vectors, 2), v = space.Column(vectors, 3);
  auto av = space.Column(vectors, 4),
       older_direction = space.Column(vectors, 5);
  auto old_direction = space.Column(vectors, 6),
       direction = space.Column(vectors, 7);
  auto ax = space.Column(vectors, 8), candidate = space.Column(vectors, 9);
  if (!std::isfinite(report.tolerance_scale) ||
      !std::isfinite(SolverNorm(space, x, &report.work))) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  if (!VerifyLinearResidual(space, op, b, x, residual, ax, options, report)) {
    return report;
  }
  report.initial_residual = report.true_residual;
  if (report.true_residual <= report.threshold) {
    report.status = SolverStatus::kConverged;
    return report;
  }
  while (report.iterations < options.max_iterations) {
    if (!SolverPrecondition(space, preconditioner, residual, z,
                            {report.iterations}, report)) {
      return report;
    }
    double rz = 0;
    if (!PositiveSolverDot(space, residual, z, rz, report)) {
      return report;
    }
    double beta = std::sqrt(rz), old_beta = 0, dbar = 0, epsilon = 0;
    double phibar = beta, cosine = -1, sine = 0;
    space.Fill(older_direction);
    space.Fill(old_direction);
    space.Fill(direction);
    std::size_t inner = 0;
    while (report.iterations < options.max_iterations) {
      if (!monitor(SolverSnapshot{report})) {
        report.status = SolverStatus::kUserStop;
        return report;
      }
      space.Copy(z, v);
      SolverNormalize(space, v, beta);
      if (!SolverApply(space, op, v, av, report, options.max_matvecs)) {
        return report;
      }
      if (inner) {
        space.Axpy(Scalar(-beta / old_beta), previous, av);
      }
      const auto alpha_dot = space.Dotc(v, av);
      ++report.work.reductions;
      if (!SolverFinite(alpha_dot)) {
        report.status = SolverStatus::kNonfinite;
        return report;
      }
      double alpha = std::real(alpha_dot);
      if constexpr (!std::is_same_v<Scalar, double>) {
        const auto action_scale = SolverNorm(space, v, &report.work) *
                                  SolverNorm(space, av, &report.work);
        if (!SolverReal(alpha_dot, action_scale, alpha)) {
          report.status = SolverStatus::kInvalidAssumption;
          return report;
        }
      }
      space.Axpy(Scalar(-alpha / beta), residual, av);
      space.Copy(residual, previous);
      space.Copy(av, residual);
      old_beta = beta;
      if (!SolverPrecondition(space, preconditioner, residual, z,
                              {report.iterations + 1}, report)) {
        return report;
      }
      if (!PositiveSolverDot(space, residual, z, rz, report, true)) {
        return report;
      }
      beta = std::sqrt(rz);
      const double old_epsilon = epsilon, delta = cosine * dbar + sine * alpha;
      const double gbar = sine * dbar - cosine * alpha;
      epsilon = sine * beta;
      dbar = -cosine * beta;
      const double gamma = std::hypot(gbar, beta);
      if (gamma == 0 || !std::isfinite(gamma)) {
        report.status = SolverStatus::kBreakdown;
        return report;
      }
      cosine = gbar / gamma;
      sine = beta / gamma;
      const double phi = cosine * phibar;
      phibar *= sine;
      space.Copy(v, direction);
      space.Axpy(Scalar(-old_epsilon), older_direction, direction);
      space.Axpy(Scalar(-delta), old_direction, direction);
      space.Scale(Scalar(1 / gamma), direction);
      space.Copy(x, candidate);
      space.Axpy(Scalar(phi), direction, candidate);
      if (!std::isfinite(SolverNorm(space, candidate, &report.work))) {
        report.status = SolverStatus::kNonfinite;
        return report;
      }
      space.Copy(candidate, x);
      ++report.iterations;
      ++inner;
      report.InvalidateResidual();
      report.estimated_residual = std::abs(phibar);
      const bool breakdown = beta == 0;
      if (breakdown || report.estimated_residual <= report.threshold ||
          report.iterations % options.residual_check_interval == 0 ||
          report.iterations == options.max_iterations) {
        if (!VerifyLinearResidual(space, op, b, x, residual, ax, options,
                                  report)) {
          return report;
        }
        if (report.true_residual <= report.threshold) {
          report.status = SolverStatus::kConverged;
          return report;
        }
        if (breakdown) {
          report.status = SolverStatus::kBreakdown;
          return report;
        }
        ++report.restarts;
        break;
      }
      std::swap(older_direction, old_direction);
      std::swap(old_direction, direction);
    }
  }
  report.status = SolverStatus::kIterationLimit;
  return report;
}

// Restart, the Hessenberg solve, and true residual checks are independent
// of where the basis columns are stored.
template <bool shared_solution = false, class Space, class X, class W,
          class Workspace, class Monitor, class Verify, class Begin,
          class Advance, class Combine>
static SolverReport GmresIterationsInto(const Space& space, X x,
                                        const LinearSolverOptions& options,
                                        Workspace& workspace,
                                        SolverReport report, W r, W candidate,
                                        W base, Monitor&& monitor,
                                        Verify&& verify, Begin&& begin,
                                        Advance&& advance, Combine&& combine) {
  using Scalar = typename Space::Scalar;
  const auto m = options.restart;
  auto small = workspace.Small();
  auto h = ArrayColumnMatrix(small.first((m + 1) * m), m + 1, m);
  auto g = small.subspan((m + 1) * m, m + 1);
  auto y = small.subspan((m + 1) * m + m + 1, m);
  auto sines = small.subspan((m + 1) * m + 2 * m + 1, m);
  auto coefficients = small.subspan((m + 1) * m + 3 * m + 1, m);
  auto temporary = small.subspan((m + 1) * m + 4 * m + 1, m);
  auto cosines = workspace.Real().first(m);
  if (!std::isfinite(report.tolerance_scale) ||
      !std::isfinite(SolverNorm(space, x, &report.work))) {
    report.status = SolverStatus::kNonfinite;
    return report;
  }
  if (!verify(report)) {
    return report;
  }
  report.initial_residual = report.true_residual;
  if (report.true_residual <= report.threshold) {
    report.status = SolverStatus::kConverged;
    return report;
  }
  std::size_t stagnant = 0;
  while (report.iterations < options.max_iterations) {
    const double initial = report.true_residual;
    {
      const SolverTimingScope timing(report.profile && report.restarts
                                         ? &report.timings.restart
                                         : nullptr);
      begin(x, base, r, initial);
      FillInto(h, Scalar{});
      std::fill(g.begin(), g.end(), Scalar{});
      g[0] = Scalar(initial);
    }
    for (std::size_t j = 0; j < m && report.iterations < options.max_iterations;
         ++j) {
      if (!monitor(SolverSnapshot{report})) {
        report.status = SolverStatus::kUserStop;
        return report;
      }
      const auto step =
          advance(j, coefficients.first(j + 1), temporary.first(j + 1), report);
      if (!step) {
        return report;
      }
      const auto& orth = *step;
      if (orth.status != SolverStatus::kConverged) {
        report.status = orth.status;
        return report;
      }
      double column_scale = orth.remaining_norm;
      {
        const SolverTimingScope timing(
            report.profile ? &report.timings.small_matrix : nullptr);
        for (std::size_t i = 0; i <= j; ++i) {
          h.At({i, j}) = coefficients[i];
        }
        h.At({j + 1, j}) = Scalar(orth.remaining_norm);
        for (std::size_t i = 0; i <= j; ++i) {
          column_scale = std::hypot(column_scale, std::abs(coefficients[i]));
        }
        for (std::size_t i = 0; i < j; ++i) {
          SolverRotate(SolverRotation<Scalar>{cosines[i], sines[i], {}},
                       h.At({i, j}), h.At({i + 1, j}));
        }
        const auto rotation = SolverGivens(h.At({j, j}), h.At({j + 1, j}));
        if (!SolverFinite(rotation.result)) {
          report.status = SolverStatus::kNonfinite;
          return report;
        }
        h.At({j, j}) = rotation.result;
        h.At({j + 1, j}) = Scalar{};
        cosines[j] = rotation.cosine;
        sines[j] = rotation.sine;
        SolverRotate(rotation, g[j], g[j + 1]);
      }
      ++report.iterations;
      report.estimated_residual = std::abs(g[j + 1]);
      const bool happy = orth.rank == 0;
      if (!happy && report.estimated_residual > report.threshold && j + 1 < m &&
          report.iterations < options.max_iterations &&
          report.iterations % options.residual_check_interval != 0) {
        continue;
      }
      {
        const SolverTimingScope timing(
            report.profile ? &report.timings.small_matrix : nullptr);
        for (std::size_t ii = j + 1; ii > 0; --ii) {
          const auto i = ii - 1;
          Scalar value = g[i];
          for (std::size_t k = i + 1; k <= j; ++k) {
            value -= h.At({i, k}) * y[k];
          }
          if (std::abs(h.At({i, i})) <=
              options.breakdown_cutoff * column_scale) {
            report.status = SolverStatus::kBreakdown;
            return report;
          }
          y[i] = value / h.At({i, i});
        }
      }
      {
        const SolverTimingScope timing(
            report.profile ? &report.timings.projection : nullptr);
        combine(base, y.first(j + 1), candidate);
      }
      if (!std::isfinite(SolverNorm(space, candidate, &report.work))) {
        report.status = SolverStatus::kNonfinite;
        return report;
      }
      if constexpr (!shared_solution) {
        space.Copy(candidate, x);
      }
      report.InvalidateResidual();
      if (!verify(report)) {
        return report;
      }
      if (report.true_residual <= report.threshold) {
        report.status = SolverStatus::kConverged;
        return report;
      }
      if (happy) {
        report.status = SolverStatus::kBreakdown;
        return report;
      }
      // Verification alone does not replace the Arnoldi relation or its base.
      if (j + 1 < m && report.iterations < options.max_iterations &&
          report.estimated_residual > report.threshold) {
        continue;
      }
      ++report.restarts;
      if (report.true_residual >= initial * (1 - options.breakdown_cutoff)) {
        ++stagnant;
      } else {
        stagnant = 0;
      }
      if (options.stagnation_cycles && stagnant >= options.stagnation_cycles) {
        report.status = SolverStatus::kStagnation;
        return report;
      }
      break;
    }
  }
  report.status = SolverStatus::kIterationLimit;
  return report;
}
// Z_j=P_j(V_j). Under the identity, V and Z share storage.
template <class Space, class Operator, class P, class B, class X,
          class Monitor = SolverContinue>
SolverReport FgmresInto(const Space& space, Operator&& op, P&& preconditioner,
                        B b, X x, const LinearSolverOptions& options,
                        SolverWorkspace<Space>& workspace,
                        Monitor monitor = {}) {
  using Scalar = typename Space::Scalar;
  constexpr bool identity =
      std::same_as<std::remove_cvref_t<P>, IdentityPreconditioner>;
  const auto needed = GmresWorkspace(space, options, kMaxAllocation, identity);
  auto report = PrepareLinearSolve(space, b, x, options, workspace, needed);
  const BlasThreadScope threads(SolverThreads(options.execution));
  ValidateSolverPreconditioner(preconditioner, space, x, workspace);
  if (space.Dimension() == 0) {
    return report;
  }
  const auto m = options.restart;
  const auto vectors = workspace.Vectors();
  auto v = space.Slice(vectors, 0, m + 1);
  auto z = space.Slice(vectors, identity ? 0 : m + 1, m);
  const auto fixed = (identity ? m : 2 * m) + 1;
  const auto r = space.Column(vectors, fixed);
  const auto ax = space.Column(vectors, fixed + 1);
  return GmresIterationsInto(
      space, x, options, workspace, report, r, space.Column(vectors, fixed + 2),
      space.Column(vectors, fixed + 3), monitor,
      [&](SolverReport& status) {
        return VerifyLinearResidual(space, op, b, x, r, ax, options, status);
      },
      [&](auto x, auto base, auto r, double initial) {
        space.Copy(x, base);
        auto first = space.Column(v, 0);
        space.Copy(r, first);
        SolverNormalize(space, first, initial);
      },
      [&](std::size_t j, auto h, auto temporary,
          SolverReport& status) -> std::optional<OrthogonalizationReport> {
        auto zj = space.Column(z, j), w = space.Column(v, j + 1);
        if constexpr (!identity) {
          if (!SolverPrecondition(space, preconditioner, space.Column(v, j), zj,
                                  {status.iterations}, status)) {
            return std::nullopt;
          }
        }
        if (!SolverApply(space, op, zj, w, status, options.max_matvecs)) {
          return std::nullopt;
        }
        const SolverTimingScope timing(
            status.profile ? &status.timings.orthogonalization : nullptr);
        return OrthogonalizeVectorInto(space, space.Slice(v, 0, j + 1), w, h,
                                       temporary, options.orthogonalization,
                                       &status.work);
      },
      [&](auto base, std::span<Scalar> y, auto candidate) {
        space.Copy(base, candidate);
        space.CombineInto(
            space.Slice(z, 0, y.size()), ArrayColumnMatrix(y, y.size(), 1),
            space.Slice(vectors, fixed + 2, 1), Scalar{1}, Scalar{1});
      });
}

template <class Space, class Operator, class P, class B, class X,
          class Monitor = SolverContinue>
SolverReport GmresInto(const Space& space, Operator&& op, P&& preconditioner,
                       B b, X x, const LinearSolverOptions& options,
                       SolverWorkspace<Space>& workspace,
                       Monitor monitor = {}) {
  return FgmresInto(space, std::forward<Operator>(op),
                    std::forward<P>(preconditioner), b, x, options, workspace,
                    std::move(monitor));
}

template <class Operator, class B, class Initial, class P, class Monitor,
          class Prepare, class Execute>
auto SolveLinearAutomatically(Operator&& op, B b, Initial initial,
                              const LinearSolverOptions& options,
                              P&& preconditioner, Monitor monitor,
                              Prepare prepare, Execute execute) {
  using T = typename B::ValueType;
  ArrayRequire(b.Rank() == 1 && initial.Rank() == 1 &&
               b.Size() == initial.Size());
  const NDArraySpace<T> space(b.Size());
  const auto plan = prepare(space, options);
  auto lease = AcquireDefaultResources();
  LinearSolverResult<T> result(lease, b.Size());
  auto backing = plan.Allocate(lease->GetAllocator());
  if (!backing) {
    throw std::bad_alloc();
  }
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  space.Copy(initial, result.Solution());
  result.report =
      execute(space, std::forward<Operator>(op),
              std::forward<P>(preconditioner), space.ReadOnly(b),
              result.Solution(), options, workspace, std::move(monitor));
  result.report.result_bytes = ArrayMultiply(b.Size(), sizeof(T));
  return result;
}

template <class Operator, class B, class Initial,
          class P = IdentityPreconditioner, class Monitor = SolverContinue>
auto Pcg(Operator&& op, B b, Initial initial,
         const LinearSolverOptions& options = {}, P preconditioner = {},
         Monitor monitor = {}) {
  return SolveLinearAutomatically(
      std::forward<Operator>(op), b, initial, options,
      std::move(preconditioner), std::move(monitor),
      [](const auto& s, const auto& o) { return PcgWorkspace(s, o); },
      [](auto&&... args) {
        return PcgInto(std::forward<decltype(args)>(args)...);
      });
}
template <class Operator, class B, class Initial,
          class P = IdentityPreconditioner, class Monitor = SolverContinue>
auto Minres(Operator&& op, B b, Initial initial,
            const LinearSolverOptions& options = {}, P preconditioner = {},
            Monitor monitor = {}) {
  return SolveLinearAutomatically(
      std::forward<Operator>(op), b, initial, options,
      std::move(preconditioner), std::move(monitor),
      [](const auto& s, const auto& o) { return MinresWorkspace(s, o); },
      [](auto&&... args) {
        return MinresInto(std::forward<decltype(args)>(args)...);
      });
}
template <class Operator, class B, class Initial,
          class P = IdentityPreconditioner, class Monitor = SolverContinue>
auto Gmres(Operator&& op, B b, Initial initial,
           const LinearSolverOptions& options = {}, P preconditioner = {},
           Monitor monitor = {}) {
  return SolveLinearAutomatically(
      std::forward<Operator>(op), b, initial, options,
      std::move(preconditioner), std::move(monitor),
      [](const auto& s, const auto& o) { return GmresWorkspace(s, o); },
      [](auto&&... args) {
        return GmresInto(std::forward<decltype(args)>(args)...);
      });
}
template <class Operator, class B, class Initial,
          class P = IdentityPreconditioner, class Monitor = SolverContinue>
auto Fgmres(Operator&& op, B b, Initial initial,
            const LinearSolverOptions& options = {}, P preconditioner = {},
            Monitor monitor = {}) {
  return SolveLinearAutomatically(
      std::forward<Operator>(op), b, initial, options,
      std::move(preconditioner), std::move(monitor),
      [](const auto& s, const auto& o) { return GmresWorkspace(s, o); },
      [](auto&&... args) {
        return FgmresInto(std::forward<decltype(args)>(args)...);
      });
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_LINEAR_SOLVER_HPP
