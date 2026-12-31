#ifndef AUTOQC_SCF_KRHF_HPP
#define AUTOQC_SCF_KRHF_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/driver.hpp"
#include "scf/functional.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/smh.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/kramers.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Expert conventional-SCF policy for native 2C spinors. Caller owns order and
// scratch for the synchronous Run; the driver owns the cached metric transform.
template <class Physical = SCFIndependentOrbitals>
class SCFKramersOrbitalsFor : public Physical {
 public:
  using Scalar = std::complex<double>;
  using OrbitalChart = SCFKramersOrbitalChart;
  SCFKramersOrbitalsFor(
      AOFrame frame, std::span<const std::size_t> order,
      LapackWorkspace<Scalar> workspace,
      std::size_t byte_limit = kMaxAllocation,
      double relative_tolerance = 512 * std::numeric_limits<double>::epsilon())
      : frame_(frame),
        order_(order),
        workspace_(workspace),
        relative_tolerance_(relative_tolerance) {
    ArrayRequire(std::isfinite(relative_tolerance) && relative_tolerance >= 0,
                 ArrayErrorCode::kNumeric);
    if constexpr (requires { Physical::ValidateFrame(frame); }) {
      Physical::ValidateFrame(frame);
    } else {
      ArrayRequire(frame.representation == AoRepresentation::kSpinor &&
                       frame.layout == AOFrameLayout::kNative,
                   ArrayErrorCode::kLayout);
    }
    const auto n = frame.dimension;
    ArrayRequire(n > 0 && order.size() == n, ArrayErrorCode::kShape);
    const auto size = KramersGeneralizedEighWorkspace(n, byte_limit);
    ArrayLapackSpace(workspace_, size.controlled);
    for (std::size_t i = 0; i < n; ++i) {
      ArrayRequire(order[i] < n, ArrayErrorCode::kBounds);
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(order[i] != order[j], ArrayErrorCode::kLayout);
      }
    }
    ArrayRequire(!ArrayRangesOverlap(order.data(), order.size_bytes(),
                                     workspace.scalar.data(),
                                     workspace.scalar.size_bytes()) &&
                     !ArrayRangesOverlap(order.data(), order.size_bytes(),
                                         workspace.real.data(),
                                         workspace.real.size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  static void ValidateOptions(const SCFOptions& options) {
    Physical::ValidateOptions(options);
  }
  static void ValidateOptimizer(bool enabled) {
    // Untyped independent orbital steps remain unsupported.
    ArrayRequire(!enabled, ArrayErrorCode::kLayout);
  }
  std::span<const std::size_t> KramersOrder() const& {
    return order_;
  }
  std::span<const std::size_t> KramersOrder() const&& = delete;
  template <class Steps>
  static void ValidateOptimizer(const Steps* steps) {
    if constexpr (std::same_as<SCFOrbitalChartFor<Steps>,
                               SCFKramersOrbitalChart>) {
      return;
    } else {
      ArrayRequire(steps == nullptr, ArrayErrorCode::kLayout);
    }
  }
  void ValidateInitial(const SCFProblemView<Scalar>& problem,
                       std::span<const SCFOccupation> filling,
                       SCFStateView<Scalar> state, bool supplied,
                       NDArray<Scalar, 2>, NDArray<Scalar, 2>) const {
    ArrayRequire(problem.frame == frame_ && state.frame == frame_ &&
                     state.channels == 1 && filling.size() == 1,
                 ArrayErrorCode::kLayout);
    CheckFilling(filling[0], frame_.dimension);
    const auto n = frame_.dimension;
    CheckWorkspace(problem.overlap, problem.hcore, state.Density(0),
                   state.Fock(0), state.Coefficients(0),
                   NDArray<double, 1>(state.energies, {n}),
                   NDArray<double, 1>(state.occupations, {n}));

    if (supplied) {
      PackPaired(state.Density(0).AsConst());
    }
  }
  std::size_t Orthogonalize(const SCFProblemView<Scalar>& problem,
                            NDArray<Scalar, 2> transform, double cutoff) const {
    ArrayRequire(problem.frame == frame_, ArrayErrorCode::kLayout);
    ArrayRequire(!transform.IsConjugated() &&
                     transform.shape()[0] == frame_.dimension &&
                     transform.shape()[1] == frame_.dimension,
                 ArrayErrorCode::kLayout);
    CheckWorkspace(problem.overlap, transform);
    ArrayCheckOutput(transform, problem.overlap);
    const auto n = frame_.dimension, square = n * n;
    // RKB uses one diagonal preconditioner per Kramers pair. Independent
    // square roots can break exact time reversal by a rounding unit.
    constexpr bool scaled = requires {
      Physical::ValidateMetric(problem);
      Physical::MetricScale(problem.overlap, 0);
    };
    const auto scale = [&](std::size_t i) {
      if constexpr (scaled) {
        return Physical::MetricScale(problem.overlap, order_[i % (n / 2)]);
      } else {
        return 1.;
      }
    };
    if constexpr (scaled) {
      Physical::ValidateMetric(problem);
      const auto factors = workspace_.real.first(n);
      for (auto i = 0UZ; i < n; ++i) {
        factors[i] = scale(i);
      }
      auto packed = Matrix(0, n, n);
      for (auto i = 0UZ; i < n; ++i) {
        for (auto j = 0UZ; j < n; ++j) {
          packed.At({i, j}) = problem.overlap.At({order_[i], order_[j]}) *
                              factors[i] * factors[j];
        }
      }
      SCFCheckHermitian(packed.AsConst());
    } else {
      PackPaired(Physical::PrepareMetric(problem, Matrix(1, n, n)));
    }
    const auto report = [&] {
      if constexpr (scaled) {
        if (SeparatedRkb(Matrix(0, n, n).AsConst(), n / 4) &&
            SplitKramersMetric(cutoff)) {
          return KramersEigenReport{n, 0};
        }
      }
      return KramersMetricInto(
          Matrix(0, n, n).AsConst(), Matrix(1, n, n),
          {workspace_.scalar.subspan(2 * square, 2 * square),
           workspace_.real,
           {}},
          cutoff, kMaxAllocation, relative_tolerance_);
    }();
    ArrayRequire(report.info == 0, ArrayErrorCode::kBackend);
    if constexpr (requires { Physical::ValidateRank(frame_, report.rank); }) {
      Physical::ValidateRank(frame_, report.rank);
    }
    const auto x = Matrix(1, n, n);
    for (auto i = 0UZ; i < n; ++i) {
      const auto factor = scale(i);
      for (auto j = 0UZ; j < n; ++j) {
        transform.At({order_[i], j}) = x.At({i, j}) * factor;
      }
    }
    if constexpr (!scaled) {
      Physical::FinishMetric(
          problem,
          NDArray<Scalar, 2>(transform.Storage(), {n, report.rank},
                             {transform.strides()[0], transform.strides()[1]},
                             transform.Origin()));
    }
    return report.rank;
  }
  void Diagonalize(NDArray<const Scalar, 2> fock, SCFStateView<Scalar> state,
                   std::size_t channel, SCFOccupation filling,
                   NDArray<const Scalar, 2> transform, int threads = 1) const {
    ArrayRequire(threads > 0, ArrayErrorCode::kThread);
#ifdef _OPENMP
    if (omp_get_level() != 0) {
      threads = 1;
    }
#endif
    const BlasThreadScope scope(threads);
    const auto n = frame_.dimension, rank = transform.shape()[1],
               half = rank / 2;
    ArrayRequire(state.frame == frame_ && state.channels == 1 && channel == 0 &&
                     transform.shape()[0] == n && rank > 0 && rank <= n &&
                     rank % 2 == 0,
                 ArrayErrorCode::kLayout);
    CheckFilling(filling, rank);
    auto c = state.Coefficients(0);
    const NDArray<double, 1> energies(state.energies, {n}),
        occupations(state.occupations, {n});
    CheckWorkspace(fock, transform, c, energies, occupations);
    ArrayCheckOutput(c, fock, transform, energies, occupations);
    ArrayCheckOutput(energies, fock, transform, occupations);
    ArrayCheckOutput(occupations, fock, transform);
    PackPaired(
        fock,
        threads);  // Reject a time-odd operator, never silently project it.
    const auto quarter = n / 4;
    const auto ranges = [&](auto i) {
      const auto row = (i % 2) * half;
      return std::pair{NDArraySlice::Range(row, row + half),
                       NDArraySlice::Range(i * quarter, (i + 1) * quarter)};
    };
    // A caller-supplied transform may have a different gauge.
    const bool split = rank == n && fock.IsContiguous() &&
                       transform.IsContiguous() && !fock.IsConjugated() &&
                       !transform.IsConjugated() &&
                       SeparatedRkb(transform, half);
    if (split) {
      auto tmp = Matrix(1, n, n), reduced = Matrix(2, n, n);
      for (auto i = 0UZ; i < 4; ++i) {
        const auto [row, col] = ranges(i);
        MatmulInto(fock.SliceAxis(1, row),
                   transform.SliceAxis(0, row).SliceAxis(1, col),
                   tmp.SliceAxis(1, col));
      }
      for (auto i = 0UZ; i < 4; ++i) {
        const auto [row, col] = ranges(i);
        MatmulInto(transform.SliceAxis(0, row).SliceAxis(1, col).Adjoint(),
                   tmp.SliceAxis(0, row), reduced.SliceAxis(0, col));
      }
    } else {
      MatmulInto(fock, transform, Matrix(1, n, rank),
                 Matrix(0, n, n).Storage());
      MatmulInto(transform.Adjoint(), Matrix(1, n, rank),
                 Matrix(2, rank, rank));
    }
    const auto square = n * n;
    const NDArray<double, 1> eigen(workspace_.real.first(half), {half});
    const int info = KramersEighInto(
        Matrix(2, rank, rank).AsConst(), eigen, Matrix(0, rank, rank),
        {workspace_.scalar.subspan(3 * square, square),
         workspace_.real.subspan(n / 2),
         {}},
        kMaxAllocation, relative_tolerance_, threads);
    ArrayRequire(info == 0, ArrayErrorCode::kBackend);
    // An expert-supplied metric need not have the paired gauge produced by
    // KramersMetricInto.
    const bool paired = SpinorHasKramersPartners(
        transform.SliceAxis(1, NDArraySlice::Range(0, half)),
        transform.SliceAxis(1, NDArraySlice::Range(half, rank)), order_);
    const auto width = paired ? half : rank;
    const auto vectors =
        Matrix(0, rank, rank).SliceAxis(1, NDArraySlice::Range(0, width));
    const auto solutions = Matrix(1, n, width);
    if (split) {
      for (auto i = 0UZ; i < 4; ++i) {
        const auto [row, col] = ranges(i);
        MatmulInto(transform.SliceAxis(0, row).SliceAxis(1, col),
                   vectors.SliceAxis(0, col), solutions.SliceAxis(0, row), {},
                   Scalar{1}, i < 2 ? Scalar{} : Scalar{1});
      }
    } else {
      MatmulInto(transform, vectors, solutions);
    }
    for (auto value : solutions.Storage().first(n * width)) {
      ArrayRequire(std::isfinite(value.real()) && std::isfinite(value.imag()),
                   ArrayErrorCode::kNumeric);
    }
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(static)
#endif
    for (auto i = 0UZ; i < n / 2; ++i) {
      const auto a = order_[i], b = order_[n / 2 + i];
      const auto* u = solutions.data() + a * width;
      const auto* v = solutions.data() + b * width;
      for (auto j = 0UZ; j < half; ++j) {
        c.At({a, 2 * j}) = u[j];
        c.At({b, 2 * j}) = v[j];
        c.At({a, 2 * j + 1}) = paired ? -std::conj(v[j]) : u[j + half];
        c.At({b, 2 * j + 1}) = paired ? std::conj(u[j]) : v[j + half];
      }
      for (auto j = rank; j < n; ++j) {
        c.At({a, j}) = c.At({b, j}) = Scalar{};
      }
    }
    for (std::size_t j = 0; j < n; ++j) {
      energies.At({j}) = j < rank ? eigen.At({j / 2})
                                  : std::numeric_limits<double>::infinity();
      occupations.At({j}) =
          j >= filling.first && j - filling.first < filling.count ? 1. : 0.;
    }
  }

 private:
  // Columns are [L,S,ΘL,ΘS]. Metric rows use that same order, whereas
  // the final transform has native [L,ΘL,S,ΘS] rows.
  bool SeparatedRkb(NDArray<const Scalar, 2> a, std::size_t rows) const {
    const auto n = frame_.dimension, k = n / 4;
    if (frame_.layout != AOFrameLayout::kRkb || n < 192 || n % 4) {
      return false;
    }
    for (auto i = 0UZ; i < n; ++i) {
      const auto other = (i / rows) % 2 ? 0UZ : k;
      for (auto j = other; j < other + k; ++j) {
        if (a.At({i, j}) != Scalar{} || a.At({i, j + 2 * k}) != Scalar{}) {
          return false;
        }
      }
    }
    return true;
  }

  // Use the two independent eigensystems only at full global metric rank.
  bool SplitKramersMetric(double cutoff) const {
    const auto n = frame_.dimension, h = n / 2, k = h / 2;
    const auto packed = Matrix(0, n, n);
    const auto x = Matrix(1, n, n), block = Matrix(2, h, h),
               v = Matrix(3, h, h);
    const auto levels = workspace_.real.first(h);
    FillInto(x, Scalar{});
    for (auto component : {0UZ, 1UZ}) {
      const auto entry = [&](auto i) {
        return i % k + (i / k) * h + component * k;
      };
      for (auto i = 0UZ; i < h; ++i) {
        for (auto j = 0UZ; j < h; ++j) {
          block.At({i, j}) = packed.At({entry(i), entry(j)});
        }
      }
      const NDArray<double, 1> values(levels.subspan(component * k, k), {k});
      const int info = KramersEighInto(
          block.AsConst(), values, v,
          {workspace_.scalar.last(h * h), workspace_.real.subspan(h, k), {}},
          kMaxAllocation, relative_tolerance_);
      if (info || !(values.At({0}) / values.At({k - 1}) > cutoff)) {
        return false;
      }
      for (auto j = 0UZ; j < h; ++j) {
        const auto norm = std::sqrt(values.At({j % k}));
        for (auto i = 0UZ; i < h; ++i) {
          const auto z = v.At({i, j}) / norm;
          ArrayRequire(SolverFinite(z), ArrayErrorCode::kNumeric);
          x.At({entry(i), entry(j)}) = z;
        }
      }
    }
    return cutoff > 0 && std::min(levels[0], levels[k]) /
                                 std::max(levels[k - 1], levels[h - 1]) >
                             cutoff;
  }

  static void CheckFilling(SCFOccupation filling, std::size_t rank) {
    ArrayRequire(filling.weight == 1 && filling.first % 2 == 0 &&
                     filling.count % 2 == 0 && filling.first <= rank &&
                     filling.count <= rank - filling.first,
                 ArrayErrorCode::kShape);
  }
  template <class T, std::size_t rank>
  void CheckOrder(NDArray<T, rank> array) const {
    ArrayRequire(!ArrayRangesOverlap(order_.data(), order_.size_bytes(),
                                     array.Storage().data(),
                                     array.Storage().size_bytes()),
                 ArrayErrorCode::kAliasing);
  }
  template <class... Arrays>
  void CheckWorkspace(const Arrays&... arrays) const {
    (CheckOrder(arrays), ...);
    ArrayLapackSpace(
        workspace_,
        KramersGeneralizedEighWorkspace(frame_.dimension).controlled,
        arrays...);
  }
  NDArray<Scalar, 2> Matrix(std::size_t slot, std::size_t rows,
                            std::size_t cols) const {
    const auto square = frame_.dimension * frame_.dimension;
    return {workspace_.scalar.subspan(slot * square, rows * cols),
            {rows, cols}};
  }
  void PackPaired(NDArray<const Scalar, 2> input, int threads = 1) const {
    const auto n = frame_.dimension;
    ArrayRequire(input.shape()[0] == n && input.shape()[1] == n);
    auto packed = Matrix(0, n, n);
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(static)
#endif
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        packed.At({i, j}) = input.At({order_[i], order_[j]});
      }
    }
    KramersCheckHermitian(packed.AsConst(), relative_tolerance_, threads);
  }
  AOFrame frame_;
  std::span<const std::size_t> order_;
  LapackWorkspace<Scalar> workspace_;
  double relative_tolerance_;
};

using SCFKramersOrbitals = SCFKramersOrbitalsFor<>;

// Kramers closed shell; representation and physical orbitals come from the
// Hamiltonian. Choose it explicitly so its type determines the 2C/4C frame.
template <class Derived, class W = KrWaveFunction>
  requires(SCFReferenceCompatible<W, Spinor2C, std::complex<double>> &&
           std::same_as<typename ReferenceTraits<W>::Constraint, KramersPaired>)
class KramersReferenceDriver
    : public SCFReferenceDriver<Derived, W, Spinor2C, std::complex<double>> {
  using Base = SCFReferenceDriver<Derived, W, Spinor2C, std::complex<double>>;
  using Core = HartreeFock<Derived, std::complex<double>>;

 public:
  using Scalar = typename Base::Scalar;
  using Base::Identity;
  using Base::LatestResult;
  using Base::Molecule;
  using OrbitalChart = SCFKramersOrbitalChart;
  static constexpr std::size_t kIdentity = 5;
  using Core::Frame;
  static AOFrame MakeFrame(MoleView) = delete;
  AOFrame ConfiguredFrame() const {
    return LatestResult().Frame();
  }
  template <class OneBody>
  AOFrame Frame(const OneBody& hamiltonian) const {
    return hamiltonian.MakeFrame(Molecule().View());
  }
  BasisDigest MakeIdentity() const {
    BasisHash hash;
    hash.Text("autoqc-kramers-restricted-hf-v1");
    for (auto byte : Molecule().View().state_hash) {
      hash.Byte(byte);
    }
    return hash.Finish();
  }
  static void ValidateOptions(const SCFOptions& options) {
    SCFKramersOrbitals::ValidateOptions(options);
  }
  template <class OneBody, class Consume>
  decltype(auto) WithOrbitals(const Mole& owned, const OneBody& hamiltonian,
                              std::size_t other_external,
                              Consume&& consume) const {
    if constexpr (requires {
                    hamiltonian.WithOrbitals(owned, *this, other_external,
                                             std::forward<Consume>(consume));
                  }) {
      return hamiltonian.WithOrbitals(owned, *this, other_external,
                                      std::forward<Consume>(consume));
    } else {
      const auto owner = owned.ResourceOwner();
      ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kLayout);
      const auto available = owner->AvailableBytes();
      const auto physical = [&] {
        if constexpr (requires { hamiltonian.Orbitals(); }) {
          return hamiltonian.Orbitals();
        } else {
          return SCFIndependentOrbitals{};
        }
      }();
      using Orbitals = SCFKramersOrbitalsFor<std::decay_t<decltype(physical)>>;
      const auto frame = hamiltonian.MakeFrame(owned.View());
      const auto n = frame.dimension;
      auto fixed = ArraySizeAdd(
          sizeof(Orbitals), sizeof(Buffer<Scalar>) + sizeof(Buffer<double>) +
                                sizeof(Buffer<std::size_t>));
      fixed = ArraySizeAdd(fixed, ArrayMultiply(n, sizeof(std::size_t)));
      fixed = ArraySizeAdd(fixed, other_external);
      ArrayRequire(fixed <= available, ArrayErrorCode::kWorkspace);
      const auto needed = KramersGeneralizedEighWorkspace(n, available - fixed);
      const auto external = owner->ReserveExternalBytes(needed.external_bytes);
      auto order = GtoAllocate<std::size_t>(owned.GetAllocator(), n);
      auto scalar =
          GtoAllocate<Scalar>(owned.GetAllocator(), needed.controlled.scalar);
      auto real =
          GtoAllocate<double>(owned.GetAllocator(), needed.controlled.real);
      SpinorKramersOrderInto(owned.View(), order.Span(), frame.layout);
      const Orbitals orbitals(frame, order.Span(),
                              {scalar.Span(), real.Span(), {}}, needed.Bytes(),
                              1e-11);
      if constexpr (std::is_invocable_v<Consume, const Orbitals&>) {
        return consume(orbitals);
      } else {
        return consume(orbitals,
                       ArraySizeAdd(fixed - other_external, needed.Bytes()));
      }
    }
  }
  SCFResult<Scalar> Run() const = delete;
  template <class OneBody>
  SCFResult<Scalar> Run(const OneBody& hamiltonian) const {
    return RunWithWeights(hamiltonian, nullptr);
  }
  template <class OneBody>
  SCFResult<Scalar> RunWithSMH(SMHMicroOptions options,
                               const OneBody& hamiltonian,
                               std::size_t start_cycle = 3) const {
    const auto frame = Frame(hamiltonian);
    ArrayRequire(frame.representation == AoRepresentation::kSpinor &&
                     (frame.layout == AOFrameLayout::kNative ||
                      frame.layout == AOFrameLayout::kRkb),
                 ArrayErrorCode::kLayout);
    const auto prepare = [&](const Mole& owned, GtoRequest request,
                             JKAlgorithm algorithm, ExecutionContext& context,
                             std::size_t rhs, auto&& consume) {
      return WithHamiltonianJK(owned, request, algorithm, context, rhs,
                               hamiltonian, consume);
    };
    return Core::RunWithSMH(options, hamiltonian, start_cycle, prepare);
  }
  template <class WeightOptimizer, class OneBody>
  SCFResult<Scalar> RunWithMixingOptimizer(WeightOptimizer& weights,
                                           const OneBody& hamiltonian) const {
    return RunWithWeights(hamiltonian, weights);
  }

 private:
  template <class OneBody, class Consume>
  static decltype(auto) WithHamiltonianJK(
      const Mole& owned, GtoRequest request, JKAlgorithm algorithm,
      ExecutionContext& context, std::size_t rhs, const OneBody& hamiltonian,
      Consume&& consume, std::size_t limit = kMaxAllocation) {
    if constexpr (requires {
                    hamiltonian.WithJK(owned, request, algorithm, context, rhs,
                                       consume, limit);
                  }) {
      return hamiltonian.WithJK(owned, request, algorithm, context, rhs,
                                consume, limit);
    } else if constexpr (requires {
                           hamiltonian.WithJK(owned, request, algorithm,
                                              context, rhs, consume);
                         }) {
      return hamiltonian.WithJK(owned, request, algorithm, context, rhs,
                                consume);
    } else {
      ArrayRequire(
          hamiltonian.MakeFrame(owned.View()).layout == AOFrameLayout::kNative,
          ArrayErrorCode::kLayout);
      const JKPlan<Scalar> plan(owned.View(), request, algorithm,
                                GtoSymmetry::kS1, owned.GetAllocator(), context,
                                limit, {}, rhs);
      JKWorkspace<Scalar> workspace(
          plan, rhs, owned.GetAllocator(),
          JKContractionPolicy(algorithm, GtoSymmetry::kS1, rhs,
                              context.Policy()),
          JKIntegralOrder::kNative, &context,
          JKProjection{as<std::size_t>(owned.View().electrons), false,
                       JKPairing::kKramers});
      return consume(plan.Frame(), workspace);
    }
  }
  template <class Optimizer, class OneBody, class WeightOptimizer>
  SCFResult<Scalar> RunPrepared(const Optimizer& optimizer,
                                const OneBody& hamiltonian,
                                WeightOptimizer&& weights) const {
    const auto prepare = [&](const Mole& owned, GtoRequest request,
                             JKAlgorithm algorithm, ExecutionContext& context,
                             std::size_t rhs, auto&& consume) {
      return WithHamiltonianJK(owned, request, algorithm, context, rhs,
                               hamiltonian, consume);
    };
    return Core::RunWithOptimizer(optimizer, hamiltonian, prepare, weights);
  }
  template <class OneBody, class WeightOptimizer>
  SCFResult<Scalar> RunWithWeights(const OneBody& hamiltonian,
                                   WeightOptimizer&& weights) const {
    return RunPrepared(nullptr, hamiltonian, weights);
  }

 public:
  template <class Prepare, class OneBody>
  SCFResult<Scalar> RunWithJK(const Prepare& prepare,
                              const OneBody& hamiltonian) const {
    return Core::RunWithJK(prepare, hamiltonian);
  }
  template <class Prepare, class OneBody, class Optimizer = std::nullptr_t>
  SCFResult<Scalar> RunWithJK(ExecutionContext& context, const Prepare& prepare,
                              const OneBody& hamiltonian,
                              const Optimizer& optimizer = nullptr) const {
    return Core::RunWithJK(context, prepare, hamiltonian, optimizer);
  }
  template <class OneBody>
  Derived& WithInitialDensity(std::span<const DensityView<Scalar>> densities,
                              const OneBody& hamiltonian) {
    return SetInitialDensity(densities, Frame(hamiltonian));
  }
  template <class Restart, class OneBody>
  Derived& WithRestart(const Restart& restart, const OneBody& hamiltonian) {
    return Core::WithRestart(restart, hamiltonian);
  }
  template <class OneBody>
  SCFResult<Scalar> Run(ExecutionContext& context,
                        const OneBody& hamiltonian) const {
    return Core::Run(context, hamiltonian);
  }
  template <class Optimizer, class OneBody>
  SCFResult<Scalar> RunWithOptimizer(ExecutionContext& context,
                                     const Optimizer& optimizer,
                                     const OneBody& hamiltonian) const {
    return Core::RunWithOptimizer(context, optimizer, hamiltonian);
  }
  template <class WeightOptimizer, class OneBody>
  SCFResult<Scalar> RunWithMixingOptimizer(ExecutionContext& context,
                                           WeightOptimizer& weights,
                                           const OneBody& hamiltonian) const {
    return Core::RunWithMixingOptimizer(context, weights, hamiltonian);
  }
  template <class OneBody>
  SCFResult<Scalar> RunWithSMH(ExecutionContext& context,
                               SMHMicroOptions options,
                               const OneBody& hamiltonian,
                               std::size_t start_cycle = 3) const {
    return Core::RunWithSMH(context, options, hamiltonian, start_cycle);
  }
  template <class Optimizer, class OneBody>
  SCFResult<Scalar> RunWithOptimizer(const Optimizer& optimizer,
                                     const OneBody& hamiltonian) const {
    return RunPrepared(optimizer, hamiltonian, nullptr);
  }
  template <class Optimizer, class OneBody, class Prepare>
    requires(!std::same_as<Optimizer, ExecutionContext>)
  SCFResult<Scalar> RunWithOptimizer(const Optimizer& optimizer,
                                     const OneBody& hamiltonian,
                                     const Prepare& prepare) const {
    return Core::RunWithOptimizer(optimizer, hamiltonian, prepare);
  }
  template <class Consume, class OneBody>
  auto WithResponse(const SCFResult<Scalar>& reference, Consume&& consume,
                    std::size_t byte_limit, const OneBody& hamiltonian) const {
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(reference.Frame() == Frame(hamiltonian) &&
                     reference.Channels() == 1 &&
                     reference.Identity() == hamiltonian.Identity(Identity()),
                 ArrayErrorCode::kLayout);
    const auto& owned = reference.Molecule();
    const auto limit = std::min(
        {byte_limit, owned.MaxMemoryBytes(), Molecule().MaxMemoryBytes()});
    ArrayRequire(reference.Bytes() <= limit, ArrayErrorCode::kWorkspace);
    const auto available = limit - reference.Bytes();
    Runtime runtime;
    ExecutionContext context(runtime, this->execution_);
    GtoRequest request(backend_, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    std::size_t consumed = 0;
    bool completed = false;
    const auto execute = [&](const AOFrame& integral_frame, auto& jk) {
      ArrayRequire(++consumed == 1 && integral_frame == reference.Frame(),
                   ArrayErrorCode::kLayout);
      const auto elements = ArrayMultiply(
          2, ArrayMultiply(integral_frame.dimension, integral_frame.dimension));
      const auto bindings =
          sizeof(DensityView<Scalar>) + sizeof(JKOutput<Scalar>);
      const auto used = ArraySizeAdd(
          jk.PreparedBytes(),
          ArraySizeAdd(ArrayMultiply(elements, sizeof(Scalar)), bindings));
      ArrayRequire(used <= available, ArrayErrorCode::kWorkspace);
      const auto owner = owned.ResourceOwner();
      const auto external = owner->ReserveExternalBytes([&] {
        if constexpr (requires { jk.ExternalPayloadBytes(); }) {
          return jk.ExternalPayloadBytes();
        } else {
          return std::size_t{0};
        }
      }());
      auto values = GtoAllocate<Scalar>(owned.GetAllocator(), elements);
      const auto remaining =
          std::min(available - used, owner->AvailableBytes());
      const auto run_response = [&]() {
        if constexpr (requires { hamiltonian.CoulombScale(); }) {
          const auto scale = hamiltonian.CoulombScale();
          const auto scaled_consume = [&](const auto& response,
                                          std::size_t remaining) {
            return consume(ScaledCoulombResponse{response, scale}, remaining);
          };
          return this->template ConsumeResponse<
              SCFStabilityChannel::kInternal, SCFModelSpace<Derived, OneBody>>(
              owned.View(), reference.Identity(), reference.Frame(),
              integral_frame, jk, values.Span(), remaining, scaled_consume);
        } else {
          return this->template ConsumeResponse<
              SCFStabilityChannel::kInternal, SCFModelSpace<Derived, OneBody>>(
              owned.View(), reference.Identity(), reference.Frame(),
              integral_frame, jk, values.Span(), remaining,
              std::forward<Consume>(consume));
        }
      };
      if constexpr (std::is_void_v<decltype(run_response())>) {
        run_response();
        completed = true;
      } else {
        auto result = run_response();
        completed = true;
        return result;
      }
    };
    const auto run = [&] {
      return WithHamiltonianJK(owned, request, algorithm_, context, 1,
                               hamiltonian, execute, available);
    };
    if constexpr (std::is_void_v<decltype(run())>) {
      run();
      ArrayRequire(consumed == 1 && completed, ArrayErrorCode::kLayout);
      context.Close();
      runtime.Shutdown();
    } else {
      auto result = run();
      ArrayRequire(consumed == 1 && completed, ArrayErrorCode::kLayout);
      context.Close();
      runtime.Shutdown();
      return result;
    }
  }
  template <class Consume, class OneBody>
  void WithResponse(ExecutionContext& context,
                    const SCFResult<Scalar>& reference, Consume&& consume,
                    std::size_t byte_limit, const OneBody& hamiltonian) const {
    Core::WithResponse(context, reference, std::forward<Consume>(consume),
                       byte_limit, hamiltonian);
  }
  using Core::Stability;
  using Core::StableOPT;

 private:
  friend Derived;
  KramersReferenceDriver(const KramersReferenceDriver&) = delete;
  KramersReferenceDriver& operator=(const KramersReferenceDriver&) = delete;
  explicit KramersReferenceDriver(const Mole& molecule) : Base(molecule) {}

 protected:
  ~KramersReferenceDriver() = default;

 private:
  using Base::algorithm_;
  using Base::backend_;
  using Base::ConsumeResponse;
  using Base::SetInitialDensity;
};

class KRHF final : public KramersReferenceDriver<KRHF> {
  using Base = KramersReferenceDriver<KRHF>;

 public:
  explicit KRHF(const Mole& molecule) : Base(molecule) {}
  template <class OneBody>
  KRHF& WithInitialDensity(std::span<const DensityView<Scalar>> densities,
                           const OneBody& hamiltonian) {
    return Base::WithInitialDensity(densities, hamiltonian);
  }
  template <class Restart, class OneBody>
  KRHF& WithRestart(const Restart& restart, const OneBody& hamiltonian) {
    return Base::WithRestart(restart, hamiltonian);
  }
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_KRHF_HPP
