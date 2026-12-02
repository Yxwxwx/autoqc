#ifndef AUTOQC_UTILS_GA_SOLVER_HPP
#define AUTOQC_UTILS_GA_SOLVER_HPP

#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/ga.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"

namespace autoqc {

inline double ReduceLocalSolverNorm(const ExecutionContext& context,
                                    double local) {
  if (context.Size() == 1) {
    return local;
  }
  const auto scale = context.Max(
      std::isnan(local) ? std::numeric_limits<double>::infinity() : local);
  if (std::isinf(scale)) {
    return context.Max(as<double>(std::isnan(local))) > 0
               ? std::numeric_limits<double>::quiet_NaN()
               : scale;
  }
  if (scale == 0.) {
    return 0.;
  }
  const auto ratio = local / scale;
  return scale * std::sqrt(context.Sum(ratio * ratio));
}

// Each local vector uses the layout's compact tile order. The layout is
// sampled at preparation. The context must outlive the space and its work.
// Prepare valid local views on all ranks before using collective primitives.
template <LapackScalar T, LapackScalar C = T>
  requires(std::same_as<C, T> || std::same_as<C, double>)
class GlobalArraySolverSpace : public NDArraySpace<T, C> {
  using Local = NDArraySpace<T, C>;

 public:
  template <std::size_t rank>
  static GlobalArraySolverSpace Prepare(ExecutionContext& context,
                                        GlobalArrayView<const T, rank> model) {
    return Prepare(context, 0, model);
  }
  // Segment bases may be aligned independently in one compact local vector.
  // The caller keeps the inter-segment padding zero in all solver vectors.
  template <std::size_t... ranks>
  static GlobalArraySolverSpace Prepare(
      ExecutionContext& context, std::size_t local_padding,
      GlobalArrayView<const T, ranks>... models)
    requires(sizeof...(ranks) > 0)
  {
    std::size_t local = local_padding, global = 0;
    context.Validate([&] {
      const auto include = [&](auto model) {
        const auto& layout = model.Descriptor();
        ArrayRequire(
            &layout.Context() == &context &&
                layout.State() == GlobalArrayState::kComplete &&
                layout.Distribution() != GlobalArrayDistribution::kReplicated,
            ArrayErrorCode::kLayout);
        if (layout.HasPayload()) {
          local = ArraySizeAdd(local, layout.LocalStorage().size());
        } else {
          for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
            local = ArraySizeAdd(
                local, ArrayProduct(layout.TileShape(layout.LocalTileId(i))));
          }
        }
        global = ArraySizeAdd(global, ArrayProduct(layout.Shape()));
      };
      (include(models), ...);
      ArrayRequire(local <= BlasCapabilities::kIntegerLimit,
                   ArrayErrorCode::kOverflow);
      if constexpr (!std::same_as<C, T>) {
        global = ArrayMultiply(2, global);
      }
    });
    context.MatchWords(std::array<std::uint64_t, 2 + 2 * sizeof...(ranks)>{
        ArrayMpiTypeTag<T>(), ArrayMpiTypeTag<C>(),
        models.Descriptor().Identity()..., ranks...});
    return GlobalArraySolverSpace(context, local, global);
  }

  ExecutionContext& Context() const {
    return context_;
  }
  std::size_t Dimension() const {
    return global_;
  }

  template <class X>
  double Norm(X x) const {
    return ReduceLocalNorm(Local::Norm(x));
  }

  double ReduceLocalNorm(double local) const {
    return ReduceLocalSolverNorm(context_, local);
  }

  template <class X, class Y>
  C Dotc(X x, Y y) const {
    const auto local = Local::Dotc(x, y);
    return context_.Size() == 1 ? local : context_.Sum(local);
  }

  // CGS2 reduces all the projections in a pass with one collective.
  template <class Q, class W>
  void ProjectVectorInto(Q q, W w, std::span<C> projections) const {
    const auto columns = this->Columns(q);
    Local::ProjectVectorInto(q, w, projections);
    if (context_.Size() > 1) {
      context_.Sum(projections.first(columns));
    }
  }

  template <class Q, class W>
  void GramInto(Q q, W w, NDArray<C, 2> h) const {
    if (context_.Size() == 1) {
      Local::GramInto(q, w, h);
      return;
    }
    context_.Validate([&] {
      ArrayRequire(h.IsContiguous(ArrayOrder::kColumnMajor),
                   ArrayErrorCode::kLayout);
      Local::GramInto(q, w, h);
    });
    context_.Sum(std::span(h.data(), h.Size()));
  }

  template <class Q, class W>
  void GramBorderInto(Q q, W w, std::size_t previous, std::span<C> data) const {
    LocalPhase([&] { Local::GramBorderInto(q, w, previous, data); });
    if (context_.Size() > 1) {
      context_.Sum(data);
    }
  }
  template <class F>
  void LocalPhase(F&& work) const {
    CollectivePhase(context_, std::forward<F>(work));
  }
  bool SolverAllTrue(bool ok) const {
    return context_.Size() == 1 ? ok : context_.MaxCount(!ok) == 0;
  }

 private:
  GlobalArraySolverSpace(ExecutionContext& context, std::size_t local,
                         std::size_t global)
      : Local(local), context_(context), global_(global) {}

  ExecutionContext& context_;
  std::size_t global_;
};

// All ranks call with identical solver controls. A communicating action must
// coordinate failures before its internal collectives. Local action and
// preconditioner failures are delivered uniformly before the next reduction.
template <class T, class C, class Operator, class P, class B, class X,
          class Monitor = SolverContinue>
SolverReport GlobalArrayFgmresInto(
    const GlobalArraySolverSpace<T, C>& space, Operator&& op,
    P&& preconditioner, B b, X x, const LinearSolverOptions& options,
    SolverWorkspace<GlobalArraySolverSpace<T, C>>& workspace,
    Monitor monitor = {}) {
  auto& context = space.Context();
  context.CheckThread();
  constexpr bool identity =
      std::same_as<std::remove_cvref_t<P>, IdentityPreconditioner>;
  if (context.Size() == 1) {
    ArrayRequire(options.execution.max_threads <= context.ThreadLimit(),
                 ArrayErrorCode::kThread);
    return FgmresInto(space, std::forward<Operator>(op),
                      std::forward<P>(preconditioner), b, x, options, workspace,
                      std::move(monitor));
  }
  context.Validate([&] {
    ArrayRequire(options.execution.max_threads <= context.ThreadLimit(),
                 ArrayErrorCode::kThread);
    ArrayRequire(options.orthogonalization.method != GramSchmidt::kCgs2 ||
                     context.Policy().transfer_bytes >= sizeof(C),
                 ArrayErrorCode::kWorkspace);
    ValidateLinearSolverInputs(
        space, b, x, workspace,
        GmresWorkspace(space, options, kMaxAllocation, identity));
    ValidateSolverPreconditioner(preconditioner, space, x, workspace);
  });
  context.MatchWords(std::array<std::uint64_t, 14>{
      space.Dimension(), options.max_iterations, options.max_matvecs,
      options.restart, options.residual_check_interval,
      options.stagnation_cycles,
      std::bit_cast<std::uint64_t>(options.tolerance.absolute),
      std::bit_cast<std::uint64_t>(options.tolerance.relative),
      std::bit_cast<std::uint64_t>(options.breakdown_cutoff),
      as<std::uint64_t>(options.orthogonalization.method),
      std::bit_cast<std::uint64_t>(options.orthogonalization.absolute_cutoff),
      std::bit_cast<std::uint64_t>(options.orthogonalization.relative_cutoff),
      !std::same_as<Monitor, SolverContinue>, identity});
  const auto succeeds = [](auto&& callback) {
    try {
      return callback();
    } catch (...) {
      return false;
    }
  };
  const auto action = [&](auto input, auto output) {
    context.Require(succeeds([&] { return SolverInvoke(op, input, output); }),
                    ArrayErrorCode::kBackend);
  };
  const auto apply_preconditioner = [&](const auto& s, auto input, auto output,
                                        SolverStep step) {
    context.Require(
        succeeds([&] {
          if constexpr (requires { preconditioner(s, input, output, step); }) {
            return SolverInvoke(preconditioner, s, input, output, step);
          } else {
            return SolverInvoke(preconditioner, input, output, step);
          }
        }),
        ArrayErrorCode::kBackend);
  };
  const auto continue_solve = [&](SolverSnapshot snapshot) {
    if constexpr (std::same_as<Monitor, SolverContinue>) {
      return true;
    } else {
      return context.MaxCount(!succeeds([&] { return monitor(snapshot); })) ==
             0;
    }
  };
  if constexpr (identity) {
    return FgmresInto(space, action, IdentityPreconditioner{}, b, x, options,
                      workspace, continue_solve);
  } else {
    return FgmresInto(space, action, apply_preconditioner, b, x, options,
                      workspace, continue_solve);
  }
}

}  // namespace autoqc

#endif  // AUTOQC_UTILS_GA_SOLVER_HPP
