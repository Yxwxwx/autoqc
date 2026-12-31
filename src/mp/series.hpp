#ifndef AUTOQC_MP_SERIES_HPP
#define AUTOQC_MP_SERIES_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "ao2mo/fitting.hpp"
#include "ao2mo/plan.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mp/fitted_kernels.hpp"
#include "mp/mp.hpp"
#include "mp/response.hpp"
#include "mp/series_kernels.hpp"
#include "scf/iteration.hpp"
#include "utils/autodiff.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/einsum_response.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"
#include "wick/contraction.hpp"
#include "wick/orbital.hpp"
#include "wick/orbital_kernels.hpp"
#include "wick/reference.hpp"

namespace autoqc {

// Missing compiled orders are explicit capabilities, never runtime fallbacks.
template <std::size_t order, class T>
struct MPSeriesProfile : WickBuildRequest<WickMethodKind::kMP, order> {};
template <std::size_t order, LapackScalar T>
  requires(order >= 2 && order <= MPGeneratedProvider<T>::kPerturbationOrder)
struct MPSeriesProfile<order, T> {
  using Kernels = MPGeneratedProvider<T>;
};

template <std::size_t count, class Tuple>
using MPSeriesPlanPrefix =
    decltype([]<std::size_t... i>(std::index_sequence<i...>)
                 -> std::tuple<std::tuple_element_t<i, Tuple>...> {
      return {};
    }(std::make_index_sequence<count>{}));

// General spin-orbital connected amplitudes, not spatial RCC or PSA layouts.
// R_g = Select([F_oo+F_vv,T_g] + source_g(T_<g)). Independent colex
// representatives have no factorial weight. Full-index lowering is explicit,
// resident and budgeted; numeric fields remain borrowed, without value caches.
enum class MPSeriesEquations : std::uint8_t { kResidual, kEnergyResidual };
enum class MPSeriesLinearSystem : std::uint8_t { kPrimal, kForward, kAdjoint };
// An immutable diagonal P defines E(Pq), P R(Pq)+(I-P)q. The identity rows
// remove forbidden null modes without modifying the allowed physical equations.
enum class MPSeriesCoordinates : std::uint8_t { kGeneral, kConstrained };

template <std::size_t order, DerivativeScalar T,
          MPSeriesEquations equations = MPSeriesEquations::kResidual,
          MPSeriesCoordinates coordinates = MPSeriesCoordinates::kGeneral>
class MPSeriesResidualWorkspace {
 public:
  using Kernels = MPSeriesProfile<order, T>::Kernels;
  static_assert(order >= 2 && order <= Kernels::kPerturbationOrder);
  static_assert(coordinates == MPSeriesCoordinates::kGeneral ||
                coordinates == MPSeriesCoordinates::kConstrained);
  static_assert(equations == MPSeriesEquations::kResidual ||
                equations == MPSeriesEquations::kEnergyResidual);
  static_assert(equations == MPSeriesEquations::kResidual ||
                MPSeriesDerivativeProfile<order, T>);
  static constexpr std::size_t kBlocks = (order / 2) * (order / 2 + 3) / 2;
  static constexpr std::size_t kAllBlocks = Kernels::kAmplitudeOrders.size();
  // The residual uses a prefix of the provider, ordered by grade, then rank.
  static_assert([] {
    auto block = 0UZ;
    for (auto grade = 1UZ; grade <= order / 2; ++grade) {
      for (auto rank = 1UZ; rank <= grade + 1; ++rank) {
        if (block >= kAllBlocks ||
            Kernels::kAmplitudeOrders[block] != std::array{grade, rank}) {
          return false;
        }
        ++block;
      }
    }
    return block == kBlocks;
  }());
  static constexpr std::size_t kPorts = 20 + kAllBlocks;
  static constexpr std::size_t kAxes =
      2 * (Kernels::kPerturbationOrder / 2 + 1);
  static constexpr std::size_t kMoments = MPSeriesMomentElements<order>();
  static constexpr std::size_t kOverlapWidth =
      order % 2 ? order / 2 : order / 2 - 1;
  static constexpr std::size_t kProviderOverlapWidth =
      Kernels::kPerturbationOrder % 2 ? Kernels::kPerturbationOrder / 2
                                      : Kernels::kPerturbationOrder / 2 - 1;
  static constexpr std::size_t kOverlapPlans =
      order <= 3 ? 0
                 : (kOverlapWidth - 1) * kProviderOverlapWidth +
                       std::min(kOverlapWidth, order - 2 - kOverlapWidth);
  using Fields = std::array<NDArray<const T>, 20>;
  using FieldDirections = std::array<std::span<const T>, 20>;
  using FieldAdjoints = std::array<std::span<T>, 20>;
  using SolveReports = std::array<SolverReport, kBlocks>;

  MPSeriesResidualWorkspace(Allocator allocator, std::size_t occupied,
                            std::size_t virtuals, const Fields& fields,
                            std::size_t budget,
                            EinsumExecutionPolicy execution = {},
                            std::span<const std::uint8_t> active = {})
      : phase_(allocator, Budget(budget)),
        occupied_(occupied),
        virtuals_(virtuals),
        inputs_([&]<std::size_t... p>(std::index_sequence<p...>) {
          return Inputs{fields[p < 20 ? p : 0]...};
        }(std::make_index_sequence<kPorts>{})) {
    for (std::size_t p = 0; p < 20; ++p) {
      const auto arity = p < 4 ? 2UZ : 4UZ, mask = p < 4 ? p : p - 4;
      ArrayRequire(fields[p].Rank() == arity, ArrayErrorCode::kShape);
      for (std::size_t a = 0; a < arity; ++a) {
        shapes_[p][a] = mask & (1UZ << a) ? virtuals : occupied;
        ArrayRequire(fields[p].shape()[a] == shapes_[p][a],
                     ArrayErrorCode::kShape);
        strides_[p][a] = fields[p].strides()[a];
      }
      inputs_[p] = NDArray<const T>(
          fields[p].Storage(), std::span(shapes_[p]).first(arity),
          std::span(strides_[p]).first(arity), fields[p].Origin(),
          fields[p].IsConjugated());
    }
    for (std::size_t b = 0; b < kAllBlocks; ++b) {
      const auto r = Kernels::kAmplitudeOrders[b][1];
      const auto shape = std::span(shapes_[20 + b]).first(2 * r);
      std::fill_n(shape.begin(), r, occupied);
      std::fill(shape.begin() + r, shape.end(), virtuals);
      const bool block_active =
          b < kBlocks && r <= std::min(occupied, virtuals);
      const auto count = block_active ? ArrayProduct(shape) : 1UZ;
      full_.Add(std::array{count});
      if (block_active) {
        ContiguousStrides(shape, std::span(strides_[20 + b]).first(2 * r));
        largest_ = std::max(largest_, count);
      }
      if (b < kBlocks) {
        offsets_[b + 1] = ArraySizeAdd(
            offsets_[b], ArrayMultiply(WickCombinationCount(occupied, r),
                                       WickCombinationCount(virtuals, r)));
      }
    }
    if constexpr (coordinates == MPSeriesCoordinates::kConstrained) {
      ArrayRequire(active.size() == AmplitudeElements(),
                   ArrayErrorCode::kShape);
      for (auto bit : active) {
        ArrayRequire(bit <= 1, ArrayErrorCode::kLayout);
      }
      auto mask =
          Buffer<std::uint8_t>::Create(phase_.GetAllocator(), active.size());
      if (!mask) {
        throw std::bad_alloc();
      }
      active_ = std::move(mask).Value();
      std::copy(active.begin(), active.end(), active_.Span().begin());
    } else {
      ArrayRequire(active.empty(), ArrayErrorCode::kLayout);
    }
    constexpr auto alignment = kDefaultAlignment / sizeof(T);
    full_.elements = ArrayMultiply(
        ArraySizeAdd(full_.elements, alignment - 1) / alignment, alignment);
    lowering_ = Allocate(ArraySizeAdd(ArrayMultiply(3, full_.elements),
                                      ArrayMultiply(2, largest_)));
    std::fill(lowering_.Span().begin(), lowering_.Span().end(), T{});
    for (std::size_t b = 0; b < kAllBlocks; ++b) {
      inputs_[20 + b] = Full(b, Bank(0)).AsConst();
    }
    plans_ = std::allocate_shared<Plans>(
        ResourceAllocator<Plans>(phase_.GetAllocator()));
    std::size_t scratch = 0;
    Each([&]<std::size_t b> {
      if (offsets_[b + 1] == offsets_[b]) {
        return;
      }
      const auto prepare = [&](auto& plan) {
        plan.emplace(phase_.GetAllocator(), inputs_, Output<b>(Panel(0)),
                     phase_.Limit(), execution);
        scratch = std::max({scratch, plan->WorkspaceElements(),
                            plan->JvpWorkspaceElements(inputs_),
                            plan->VjpWorkspaceElements(inputs_),
                            plan->VjpJvpWorkspaceElements(inputs_)});
      };
      prepare(std::get<b>(std::get<0>(*plans_)));
      prepare(std::get<b>(std::get<1>(*plans_)));
    });
    if constexpr (equations == MPSeriesEquations::kEnergyResidual) {
      ForMoments([&]<std::size_t m>(auto& plan) {
        if (!AmplitudeElements()) {
          return;
        }
        plan.emplace(phase_.GetAllocator(), inputs_, Scalar(m), phase_.Limit(),
                     execution);
        scratch = std::max({scratch, plan->WorkspaceElements(),
                            plan->JvpWorkspaceElements(inputs_),
                            plan->VjpWorkspaceElements(inputs_),
                            plan->VjpJvpWorkspaceElements(inputs_)});
      });
      scratch = std::max(scratch, MPSeriesVjpJvpWorkspaceElements<order, T>());
    }
    scratch_ = Allocate(scratch);
  }
  MPSeriesResidualWorkspace(const MPSeriesResidualWorkspace&) = delete;
  MPSeriesResidualWorkspace& operator=(const MPSeriesResidualWorkspace&) =
      delete;
  MPSeriesResidualWorkspace(MPSeriesResidualWorkspace&&) = delete;
  MPSeriesResidualWorkspace& operator=(MPSeriesResidualWorkspace&&) = delete;
  ~MPSeriesResidualWorkspace() = default;

  std::size_t AmplitudeElements() const {
    return offsets_.back();
  }
  std::size_t BlockOffset(std::size_t b) const {
    ArrayRequire(b <= kBlocks, ArrayErrorCode::kBounds);
    return offsets_[b];
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), phase_.Stats().live_bytes);
  }
  std::size_t Allocations() const {
    return phase_.Stats().allocations;
  }

  // Overwrite all independent residuals. No solver, allocation or path search.
  void ResidualInto(std::span<const T> q, std::span<T> residual) {
    Check(q, {}, std::array{residual});
    ArrayRequire(residual.size() == AmplitudeElements(),
                 ArrayErrorCode::kShape);
    Expand(q, 0);
    Each([&]<std::size_t b> {
      if (offsets_[b + 1] == offsets_[b]) {
        return;
      }
      const auto out = Output<b>(Panel(0));
      std::get<b>(std::get<0>(*plans_))->Execute(inputs_, out, scratch_.Span());
      std::get<b>(std::get<1>(*plans_))
          ->Execute(inputs_, out, scratch_.Span(), T{1}, T{1});
      Select<b>(Panel(0), Slice<b>(residual));
      Pin<b>(Slice<b>(residual), Slice<b>(q));
    });
  }
  // Field directions address each original field Storage(), including padding.
  void JvpInto(std::span<const T> q, std::span<const T> direction,
               const FieldDirections& fields, std::span<T> tangent) {
    const auto reads = Reads(q, direction, fields);
    Check(q, reads, std::array{tangent}, std::as_bytes(std::span(&fields, 1)));
    ArrayRequire(direction.size() == AmplitudeElements() &&
                     tangent.size() == AmplitudeElements(),
                 ArrayErrorCode::kShape);
    Expand(q, 0);
    Expand(direction, 1);
    const auto ports = Directions(fields);
    Each([&]<std::size_t b> {
      if (offsets_[b + 1] == offsets_[b]) {
        return;
      }
      const auto count = full_.counts[b];
      std::get<b>(std::get<0>(*plans_))
          ->JvpInto(inputs_, ports, Panel(0).first(count), scratch_.Span());
      std::get<b>(std::get<1>(*plans_))
          ->JvpInto(inputs_, ports, Panel(1).first(count), scratch_.Span());
      for (std::size_t i = 0; i < count; ++i) {
        Panel(0)[i] += Panel(1)[i];
      }
      Select<b>(Panel(0), Slice<b>(tangent));
      Pin<b>(Slice<b>(tangent), Slice<b>(direction));
    });
  }
  // Both adjoints add-to, seed is preserved. Select* injects canonical seeds;
  // Expand* sums every signed full component, rather than sampling one value.
  void VjpInto(std::span<const T> q, std::span<const T> seed,
               std::span<T> q_bar, const FieldAdjoints& fields) {
    Reverse<false>(q, {}, {}, seed, {}, q_bar, fields);
  }
  // Add the directional derivative of VJP, including a changing output seed.
  void VjpJvpInto(std::span<const T> q, std::span<const T> direction,
                  const FieldDirections& field_direction,
                  std::span<const T> seed, std::span<const T> seed_direction,
                  std::span<T> q_bar_direction,
                  const FieldAdjoints& field_bar_direction) {
    Reverse<true>(q, direction, field_direction, seed, seed_direction,
                  q_bar_direction, field_bar_direction);
  }

  void CorrectionsInto(std::span<const T> q, T reference_energy,
                       std::span<T> corrections)
    requires(equations == MPSeriesEquations::kEnergyResidual)
  {
    ArrayRequire(corrections.size() == order + 1, ArrayErrorCode::kShape);
    Check(q, {}, std::array{corrections});
    Expand(q, 0);
    Moments(reference_energy);
    MPSeriesCorrectionsInto<order, T>(Energy<0>(), corrections);
  }
  T ValueResidualInto(std::span<const T> q, T reference_energy,
                      std::span<T> residual)
    requires(equations == MPSeriesEquations::kEnergyResidual)
  {
    ResidualInto(q, residual);
    Moments(reference_energy);
    MPSeriesCorrectionsInto<order, T>(Energy<0>(), Correction<0>());
    T value{};
    for (const auto e : Correction<0>()) {
      value += e;
    }
    return value;
  }
  T EnergyJvpInto(std::span<const T> q, std::span<const T> direction,
                  const FieldDirections& fields, T reference_energy,
                  T reference_direction)
    requires(equations == MPSeriesEquations::kEnergyResidual)
  {
    const auto reads = Reads(q, direction, fields);
    Check(q, reads, {}, std::as_bytes(std::span(&fields, 1)));
    ArrayRequire(direction.size() == AmplitudeElements(),
                 ArrayErrorCode::kShape);
    Expand(q, 0);
    Expand(direction, 1);
    Moments(reference_energy);
    MomentDirections(fields, reference_direction);
    MPSeriesJvpInto<order, T>(Energy<0>(), Energy<1>(), Correction<1>(),
                              scratch_.Span());
    T value{};
    for (const auto e : Correction<1>()) {
      value += e;
    }
    return value;
  }
  // Return the Eref cotangent; q and original-Storage field bars add-to.
  T EnergyVjpInto(std::span<const T> q, T reference_energy, T seed,
                  std::span<T> q_bar, const FieldAdjoints& fields)
    requires(equations == MPSeriesEquations::kEnergyResidual)
  {
    return ReverseEnergy<false>(q, {}, {}, reference_energy, T{}, seed, T{},
                                q_bar, fields);
  }
  T EnergyVjpJvpInto(std::span<const T> q, std::span<const T> direction,
                     const FieldDirections& field_direction, T reference_energy,
                     T reference_direction, T seed, T seed_direction,
                     std::span<T> q_bar_direction, const FieldAdjoints& fields)
    requires(equations == MPSeriesEquations::kEnergyResidual)
  {
    return ReverseEnergy<true>(q, direction, field_direction, reference_energy,
                               reference_direction, seed, seed_direction,
                               q_bar_direction, fields);
  }

  // One shared caller backing: Krylov, an optional global RHS/accumulator,
  // largest canonical block RHS and original-Storage field zeros/adjoints.
  template <MPSeriesLinearSystem system>
  auto SolveWorkspace(const LinearSolverOptions& options,
                      std::size_t limit = kMaxAllocation) const
    requires ModuleMemoryElement<T>
  {
    static_assert(system >= MPSeriesLinearSystem::kPrimal &&
                  system <= MPSeriesLinearSystem::kAdjoint);
    std::size_t largest = 0, fields = 0;
    for (std::size_t b = 0; b < kBlocks; ++b) {
      largest = std::max(largest, offsets_[b + 1] - offsets_[b]);
    }
    if constexpr (system != MPSeriesLinearSystem::kPrimal) {
      if (AmplitudeElements()) {
        for (std::size_t p = 0; p < 20; ++p) {
          fields = ArraySizeAdd(fields, inputs_[p].Storage().size());
        }
      }
    }
    const auto krylov = GmresWorkspace(NDArraySpace<T>(largest), options);
    const std::array requests{
        ModuleMemorySlot::For<std::byte>(krylov.Bytes(), 0, 1,
                                         MemoryPurpose::kWorker),
        ModuleMemorySlot::For<T>(
            system == MPSeriesLinearSystem::kPrimal ? 0 : AmplitudeElements(),
            0, 1, MemoryPurpose::kWorker),
        ModuleMemorySlot::For<T>(largest, 0, 1, MemoryPurpose::kWorker),
        ModuleMemorySlot::For<T>(fields, 0, 1, MemoryPurpose::kWorker)};
    return ModuleMemoryPlan<4>::Prepare(requests, false, limit);
  }
  // Overwrite the root in increasing grade/rank. Reports are per block; any
  // nonconvergence invalidates the complete root, with no rollback promise.
  SolveReports SolveInto(std::span<T> q, LinearSolverOptions options,
                         std::span<std::byte> backing)
    requires ModuleMemoryElement<T>
  {
    Check(q, {}, {});
    CheckEinsumDerivativeBuffers<T>(std::span(inputs_).first(20), {},
                                    std::array{q});
    CheckBacking(backing, {}, std::array{q});
    const auto memory =
        SolveWorkspace<MPSeriesLinearSystem::kPrimal>(options, backing.size());
    ModuleResources<4> work(memory, backing);
    work.BeginPhase(0);
    std::fill(q.begin(), q.end(), T{});
    Expand(q, 0);
    SolveReports reports;
    bool failed = false;
    Each([&]<std::size_t b> {
      if (failed) {
        return;
      }
      if (offsets_[b + 1] == offsets_[b]) {
        reports[b].status = SolverStatus::kConverged;
        reports[b].Verify(0);
        return;
      }
      const auto rhs =
          work.template Get<T>(2).first(offsets_[b + 1] - offsets_[b]);
      std::get<b>(std::get<0>(*plans_))
          ->Execute(inputs_, Output<b>(Panel(0)), scratch_.Span());
      Select<b>(Panel(0), rhs);
      Project<b>(rhs);
      for (auto& value : rhs) {
        value = -value;
      }
      reports[b] = SolveBlock<b, false>(q, rhs, Slice<b>(q), options, work);
      ExpandBlock<b>(Slice<b>(q), 0);
      failed = reports[b].status != SolverStatus::kConverged;
    });
    return reports;
  }
  // Solve R_q x = rhs or its true real-inner-product adjoint. These linear
  // systems are defined at arbitrary q; ResponseInto additionally checks root.
  SolveReports LinearizedInto(std::span<const T> q, std::span<const T> rhs,
                              std::span<T> output, LinearSolverOptions options,
                              std::span<std::byte> backing)
    requires ModuleMemoryElement<T>
  {
    return LinearSolve<false>(q, rhs, output, options, backing);
  }
  SolveReports AdjointInto(std::span<const T> q, std::span<const T> rhs,
                           std::span<T> output, LinearSolverOptions options,
                           std::span<std::byte> backing)
    requires ModuleMemoryElement<T>
  {
    return LinearSolve<true>(q, rhs, output, options, backing);
  }
  SolveReports ResponseInto(std::span<const T> q, const FieldDirections& fields,
                            std::span<T> output, LinearSolverOptions options,
                            std::span<std::byte> backing,
                            double root_tolerance = 1e-10)
    requires ModuleMemoryElement<T>
  {
    ArrayRequire(output.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    ArrayRequire(std::isfinite(root_tolerance) && root_tolerance >= 0,
                 ArrayErrorCode::kNumeric);
    const auto reads = Reads(q, {}, fields);
    Check(q, reads, std::array{output}, std::as_bytes(std::span(&fields, 1)));
    CheckBacking(backing, reads, std::array{output},
                 std::as_bytes(std::span(&fields, 1)));
    const auto memory =
        SolveWorkspace<MPSeriesLinearSystem::kForward>(options, backing.size());
    ModuleResources<4> work(memory, backing);
    work.BeginPhase(0);
    const auto rhs = work.template Get<T>(1);
    ResidualInto(q, rhs);
    const NDArraySpace<T> space(AmplitudeElements());
    const auto norm = space.Norm(NDArray<const T, 1>(rhs, {rhs.size()}));
    ArrayRequire(std::isfinite(norm) && norm <= root_tolerance,
                 ArrayErrorCode::kNumeric);
    std::fill(output.begin(), output.end(), T{});
    JvpInto(q, output, fields, rhs);
    for (auto& value : rhs) {
      value = -value;
    }
    return TriangularSolve<false>(q, rhs, output, options, work);
  }

 private:
  using Inputs = std::array<NDArray<const T>, kPorts>;
  using Plans = std::tuple<
      MPSeriesPlanPrefix<kBlocks, typename Kernels::SourcePlans>,
      MPSeriesPlanPrefix<kBlocks, typename Kernels::ActionPlans>,
      MPSeriesPlanPrefix<
          equations == MPSeriesEquations::kEnergyResidual ? order / 2 : 0,
          typename Kernels::FockPlans>,
      MPSeriesPlanPrefix<
          equations == MPSeriesEquations::kEnergyResidual ? (order - 1) / 2 : 0,
          typename Kernels::PerturbationPlans>,
      MPSeriesPlanPrefix<
          equations == MPSeriesEquations::kEnergyResidual ? kOverlapPlans : 0,
          typename Kernels::OverlapPlans>>;
  static std::size_t Budget(std::size_t bytes) {
    ArrayRequire(bytes >= sizeof(MPSeriesResidualWorkspace),
                 ArrayErrorCode::kWorkspace);
    return bytes - sizeof(MPSeriesResidualWorkspace);
  }
  Buffer<T> Allocate(std::size_t count) {
    auto result = Buffer<T>::Create(phase_.GetAllocator(), count);
    if (!result) {
      throw std::bad_alloc();
    }
    return std::move(result).Value();
  }
  template <class F>
  static void Each(F&& f) {
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (f.template operator()<b>(), ...);
    }(std::make_index_sequence<kBlocks>{});
  }
  std::span<T> Bank(std::size_t bank) {
    return lowering_.Span().subspan(bank * full_.elements, full_.elements);
  }
  std::span<T> Panel(std::size_t panel) {
    return lowering_.Span().subspan(3 * full_.elements + panel * largest_,
                                    largest_);
  }
  NDArray<T> Full(std::size_t b, std::span<T> bank) {
    const auto r = Kernels::kAmplitudeOrders[b][1];
    return NDArray<T>(full_.Bind(bank, b),
                      std::span(shapes_[20 + b]).first(2 * r),
                      std::span(strides_[20 + b]).first(2 * r));
  }
  template <std::size_t b>
  auto Layout() const {
    return WickExcitationLayout<Kernels::kAmplitudeOrders[b][1]>(occupied_,
                                                                 virtuals_);
  }
  template <std::size_t b, class V>
  auto Slice(std::span<V> span) const {
    return span.subspan(offsets_[b], offsets_[b + 1] - offsets_[b]);
  }
  template <std::size_t b>
  NDArray<T> Output(std::span<T> span) {
    constexpr auto r = Kernels::kAmplitudeOrders[b][1];
    return NDArray<T>(span.first(full_.counts[b]),
                      std::span(shapes_[20 + b]).first(2 * r),
                      std::span(strides_[20 + b]).first(2 * r));
  }
  void Expand(std::span<const T> q, std::size_t bank) {
    std::fill(Bank(bank).begin(), Bank(bank).end(), T{});
    Each([&]<std::size_t b> {
      if (offsets_[b + 1] == offsets_[b]) {
        return;
      }
      ExpandBlock<b>(Slice<b>(q), bank);
    });
  }
  template <std::size_t b>
  void Select(std::span<T> full, std::span<T> output) {
    constexpr auto r = Kernels::kAmplitudeOrders[b][1];
    const auto layout = Layout<b>();
    layout.SelectInto(
        NDArray<const T, 2 * r>(full.first(full_.counts[b]), layout.Shape()),
        NDArray<T, 2>(output, layout.PackedShape()));
  }
  auto Reads(std::span<const T> q, std::span<const T> direction,
             const FieldDirections& fields) const {
    std::array<std::span<const T>, 22> reads;
    reads[0] = q;
    reads[1] = direction;
    for (std::size_t p = 0; p < 20; ++p) {
      ArrayRequire(fields[p].size() == inputs_[p].Storage().size(),
                   ArrayErrorCode::kShape);
      reads[p + 2] = fields[p];
    }
    return reads;
  }
  auto Directions(const FieldDirections& fields) {
    std::array<std::span<const T>, kPorts> ports;
    std::copy(fields.begin(), fields.end(), ports.begin());
    for (std::size_t b = 0; b < kAllBlocks; ++b) {
      ports[20 + b] = full_.Bind(Bank(1), b);
    }
    return ports;
  }
  auto Writes(std::span<T> q_bar, const FieldAdjoints& fields) const {
    ArrayRequire(q_bar.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    std::array<std::span<T>, 21> writes;
    std::copy(fields.begin(), fields.end(), writes.begin());
    writes.back() = q_bar;
    for (std::size_t p = 0; p < 20; ++p) {
      ArrayRequire(fields[p].size() == inputs_[p].Storage().size(),
                   ArrayErrorCode::kShape);
    }
    return writes;
  }
  auto AdjointPorts(const FieldAdjoints& fields) {
    std::array<std::span<T>, kPorts> ports;
    std::copy(fields.begin(), fields.end(), ports.begin());
    for (std::size_t b = 0; b < kAllBlocks; ++b) {
      ports[20 + b] = full_.Bind(Bank(2), b);
    }
    return ports;
  }
  template <bool readonly>
  auto FieldPieces(std::span<T> backing) const {
    std::array<std::span<std::conditional_t<readonly, const T, T>>, 20> pieces;
    std::size_t offset = 0;
    for (std::size_t p = 0; p < 20; ++p) {
      const auto size = inputs_[p].Storage().size();
      pieces[p] = backing.subspan(offset, size);
      offset = ArraySizeAdd(offset, size);
    }
    ArrayRequire(offset == backing.size(), ArrayErrorCode::kWorkspace);
    return pieces;
  }
  template <std::size_t b>
  void ExpandBlock(std::span<const T> q, std::size_t bank) {
    constexpr auto r = Kernels::kAmplitudeOrders[b][1];
    const auto layout = Layout<b>();
    if constexpr (coordinates == MPSeriesCoordinates::kConstrained) {
      const auto packed = Panel(0).first(q.size());
      std::copy(q.begin(), q.end(), packed.begin());
      Project<b>(packed);
      q = packed;
    }
    layout.ExpandInto(
        NDArray<const T, 2>(q, layout.PackedShape()),
        NDArray<T, 2 * r>(full_.Bind(Bank(bank), b), layout.Shape()));
  }
  template <std::size_t b>
  void Project(std::span<T> values) const {
    if constexpr (coordinates == MPSeriesCoordinates::kConstrained) {
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (!active_.Span()[offsets_[b] + i]) {
          values[i] = T{};
        }
      }
    }
  }
  template <std::size_t b>
  void Pin(std::span<T> values, std::span<const T> identity) const {
    if constexpr (coordinates == MPSeriesCoordinates::kConstrained) {
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (!active_.Span()[offsets_[b] + i]) {
          values[i] = identity[i];
        }
      }
    }
  }
  template <std::size_t b>
  std::span<const T> Scatter(std::span<const T> seed, std::size_t panel = 0) {
    constexpr auto r = Kernels::kAmplitudeOrders[b][1];
    const auto layout = Layout<b>();
    const auto target = Panel(panel).first(full_.counts[b]);
    std::fill(target.begin(), target.end(), T{});
    layout.SelectVjpInto(
        NDArray<const T, 2 * r>(full_.Bind(Bank(0), b), layout.Shape()), seed,
        target);
    if constexpr (coordinates == MPSeriesCoordinates::kConstrained) {
      const NDArray<const T, 2 * r> full(full_.Bind(Bank(0), b),
                                         layout.Shape());
      for (std::size_t i = 0; i < seed.size(); ++i) {
        if (!active_.Span()[offsets_[b] + i]) {
          target[as<std::size_t>(full.Offset(layout.Coordinates(i)))] = T{};
        }
      }
    }
    return target;
  }
  template <std::size_t b, bool adjoint>
  SolverReport SolveBlock(std::span<const T> q, std::span<const T> rhs,
                          std::span<T> output,
                          const LinearSolverOptions& options,
                          ModuleResources<4>& work) {
    const NDArraySpace<T> space(rhs.size());
    const auto memory = GmresWorkspace(space, options);
    SolverWorkspace workspace(memory, space, work.template Get<std::byte>(0));
    const auto apply = [&](auto x, auto y) {
      const std::span<const T> input(x.data(), x.Size());
      const std::span<T> result(y.data(), y.Size());
      auto& action = std::get<b>(std::get<1>(*plans_));
      if constexpr (adjoint) {
        const auto fields = work.template Get<T>(3);
        std::fill(fields.begin(), fields.end(), T{});
        std::fill(Bank(2).begin(), Bank(2).end(), T{});
        action->VjpInto(inputs_, Scatter<b>(input),
                        AdjointPorts(FieldPieces<false>(fields)),
                        scratch_.Span());
        std::fill(result.begin(), result.end(), T{});
        PullbackBlock<b>(q, result);
        Pin<b>(result, input);
      } else {
        ExpandBlock<b>(input, 0);
        action->Execute(inputs_, Output<b>(Panel(0)), scratch_.Span());
        Select<b>(Panel(0), result);
        Pin<b>(result, input);
      }
    };
    return GmresInto(space, apply, IdentityPreconditioner{},
                     NDArray<const T, 1>(rhs, {rhs.size()}),
                     NDArray<T, 1>(output, {output.size()}), options,
                     workspace);
  }
  template <bool adjoint>
  SolveReports LinearSolve(std::span<const T> q, std::span<const T> rhs,
                           std::span<T> output,
                           const LinearSolverOptions& options,
                           std::span<std::byte> backing) {
    ArrayRequire(rhs.size() == AmplitudeElements() &&
                     output.size() == AmplitudeElements(),
                 ArrayErrorCode::kShape);
    Check(q, std::array{rhs}, std::array{output});
    CheckBacking(backing, std::array{q, rhs}, std::array{output});
    constexpr auto system = adjoint ? MPSeriesLinearSystem::kAdjoint
                                    : MPSeriesLinearSystem::kForward;
    const auto memory = SolveWorkspace<system>(options, backing.size());
    ModuleResources<4> work(memory, backing);
    work.BeginPhase(0);
    return TriangularSolve<adjoint>(q, rhs, output, options, work);
  }
  template <bool adjoint>
  SolveReports TriangularSolve(std::span<const T> q, std::span<const T> rhs,
                               std::span<T> output,
                               const LinearSolverOptions& options,
                               ModuleResources<4>& work) {
    std::fill(output.begin(), output.end(), T{});
    Expand(q, 0);
    if constexpr (adjoint) {
      std::copy(rhs.begin(), rhs.end(), work.template Get<T>(1).begin());
    } else {
      std::fill(work.template Get<T>(3).begin(), work.template Get<T>(3).end(),
                T{});
      Expand(output, 1);
    }
    SolveReports reports;
    bool failed = false;
    Each([&]<std::size_t iteration> {
      constexpr auto b = adjoint ? kBlocks - 1 - iteration : iteration;
      if (failed) {
        return;
      }
      const auto count = offsets_[b + 1] - offsets_[b];
      if (!count) {
        reports[b].status = SolverStatus::kConverged;
        reports[b].Verify(0);
        return;
      }
      const auto block_rhs = work.template Get<T>(2).first(count);
      if constexpr (adjoint) {
        const auto accumulated = Slice<b>(work.template Get<T>(1));
        std::copy(accumulated.begin(), accumulated.end(), block_rhs.begin());
      } else {
        const auto ports =
            Directions(FieldPieces<true>(work.template Get<T>(3)));
        std::get<b>(std::get<0>(*plans_))
            ->JvpInto(inputs_, ports, Panel(0).first(full_.counts[b]),
                      scratch_.Span());
        Select<b>(Panel(0), block_rhs);
        Project<b>(block_rhs);
        for (std::size_t i = 0; i < count; ++i) {
          block_rhs[i] = Slice<b>(rhs)[i] - block_rhs[i];
        }
      }
      reports[b] =
          SolveBlock<b, adjoint>(q, block_rhs, Slice<b>(output), options, work);
      failed = reports[b].status != SolverStatus::kConverged;
      if constexpr (adjoint) {
        if (failed) {
          return;
        }
        for (std::size_t i = 0; i < count; ++i) {
          block_rhs[i] = -Slice<b>(output)[i];
        }
        const auto fields = work.template Get<T>(3);
        std::fill(fields.begin(), fields.end(), T{});
        std::fill(Bank(2).begin(), Bank(2).end(), T{});
        std::get<b>(std::get<0>(*plans_))
            ->VjpInto(inputs_, Scatter<b>(block_rhs),
                      AdjointPorts(FieldPieces<false>(fields)),
                      scratch_.Span());
        Pullback(q, work.template Get<T>(1));
      } else {
        ExpandBlock<b>(Slice<b>(q), 0);
        // Later rows only need the direction block just solved.
        if (!failed && offsets_[b + 1] < offsets_.back()) {
          ExpandBlock<b>(Slice<b>(output), 1);
        }
      }
    });
    return reports;
  }
  void Pullback(std::span<const T> q, std::span<T> q_bar) {
    Each([&]<std::size_t b> {
      if (offsets_[b + 1] == offsets_[b]) {
        return;
      }
      PullbackBlock<b>(q, Slice<b>(q_bar));
    });
  }
  template <std::size_t b>
  void PullbackBlock(std::span<const T> q, std::span<T> bar) {
    const auto layout = Layout<b>();
    const NDArray<const T, 2> input(Slice<b>(q), layout.PackedShape());
    if constexpr (coordinates == MPSeriesCoordinates::kConstrained) {
      const auto packed = Panel(1).first(bar.size());
      std::fill(packed.begin(), packed.end(), T{});
      layout.ExpandVjpInto(input, std::span<const T>(full_.Bind(Bank(2), b)),
                           packed);
      for (std::size_t i = 0; i < bar.size(); ++i) {
        if (active_.Span()[offsets_[b] + i]) {
          bar[i] += packed[i];
        }
      }
    } else {
      layout.ExpandVjpInto(input, std::span<const T>(full_.Bind(Bank(2), b)),
                           bar);
    }
  }
  template <std::size_t bank>
  std::span<T> Energy() {
    return std::span(energy_).subspan(bank * kMoments, kMoments);
  }
  template <std::size_t bank>
  std::span<T> Correction() {
    return std::span(energy_).subspan(4 * kMoments + bank * (order + 1),
                                      order + 1);
  }
  NDArray<T> Scalar(std::size_t moment) {
    return NDArray<T>(Energy<0>().subspan(moment, 1), {}, {});
  }
  template <class F>
  void ForMoments(F&& f)
    requires(equations == MPSeriesEquations::kEnergyResidual)
  {
    [&]<std::size_t... g>(std::index_sequence<g...>) {
      (f.template operator()<1 + g>(std::get<g>(std::get<2>(*plans_))), ...);
    }(std::make_index_sequence<order / 2>{});
    [&]<std::size_t... g>(std::index_sequence<g...>) {
      (f.template operator()<1 + order / 2 + g>(
           std::get<g>(std::get<3>(*plans_))),
       ...);
    }(std::make_index_sequence<(order - 1) / 2>{});
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (
          [&] {
            constexpr auto a = b / kProviderOverlapWidth,
                           c = b % kProviderOverlapWidth;
            if constexpr (a < kOverlapWidth && c < kOverlapWidth &&
                          a + c + 2 <= order - 2) {
              f.template operator()<1 + order / 2 + (order - 1) / 2 +
                                    a * kOverlapWidth + c>(
                  std::get<b>(std::get<4>(*plans_)));
            }
          }(),
          ...);
    }(std::make_index_sequence<kOverlapPlans>{});
  }
  void Moments(T reference_energy)
    requires(equations == MPSeriesEquations::kEnergyResidual)
  {
    std::fill(Energy<0>().begin(), Energy<0>().end(), T{});
    Energy<0>()[0] = reference_energy;
    ForMoments([&]<std::size_t m>(auto& plan) {
      if (plan) {
        plan->Execute(inputs_, Scalar(m), scratch_.Span());
      }
    });
  }
  void MomentDirections(const FieldDirections& fields, T reference_direction)
    requires(equations == MPSeriesEquations::kEnergyResidual)
  {
    std::fill(Energy<1>().begin(), Energy<1>().end(), T{});
    Energy<1>()[0] = reference_direction;
    const auto ports = Directions(fields);
    ForMoments([&]<std::size_t m>(auto& plan) {
      if (plan) {
        plan->JvpInto(inputs_, ports, Energy<1>().subspan(m, 1),
                      scratch_.Span());
      }
    });
  }
  template <bool directional>
  T ReverseEnergy(std::span<const T> q, std::span<const T> direction,
                  const FieldDirections& field_direction, T reference_energy,
                  T reference_direction, T seed, T seed_direction,
                  std::span<T> q_bar, const FieldAdjoints& fields)
    requires(equations == MPSeriesEquations::kEnergyResidual)
  {
    const auto writes = Writes(q_bar, fields);
    Check(q, {}, writes, std::as_bytes(std::span(&fields, 1)));
    if constexpr (directional) {
      ArrayRequire(direction.size() == AmplitudeElements(),
                   ArrayErrorCode::kShape);
      Check(q, Reads(q, direction, field_direction), writes,
            std::as_bytes(std::span(&field_direction, 1)));
    }
    Expand(q, 0);
    if constexpr (directional) {
      Expand(direction, 1);
    }
    Moments(reference_energy);
    std::fill(Energy<2>().begin(), Energy<2>().end(), T{});
    std::fill(Energy<3>().begin(), Energy<3>().end(), T{});
    std::fill(Correction<2>().begin(), Correction<2>().end(), seed);
    if constexpr (directional) {
      MomentDirections(field_direction, reference_direction);
      std::fill(Correction<3>().begin(), Correction<3>().end(), seed_direction);
      MPSeriesVjpJvpInto<order, T>(Energy<0>(), Energy<1>(), Correction<2>(),
                                   Correction<3>(), Energy<2>(), Energy<3>(),
                                   scratch_.Span());
    } else {
      MPSeriesVjpInto<order, T>(Energy<0>(), Correction<2>(), Energy<2>(),
                                scratch_.Span());
    }
    std::fill(Bank(2).begin(), Bank(2).end(), T{});
    const auto ports = AdjointPorts(fields);
    ForMoments([&]<std::size_t m>(auto& plan) {
      if (!plan) {
        return;
      }
      if constexpr (directional) {
        plan->VjpJvpInto(inputs_, Directions(field_direction),
                         std::span<const T>(Energy<2>().subspan(m, 1)),
                         std::span<const T>(Energy<3>().subspan(m, 1)), ports,
                         scratch_.Span());
      } else {
        plan->VjpInto(inputs_, std::span<const T>(Energy<2>().subspan(m, 1)),
                      ports, scratch_.Span());
      }
    });
    Pullback(q, q_bar);
    return directional ? Energy<3>()[0] : Energy<2>()[0];
  }
  template <bool directional>
  void Reverse(std::span<const T> q, std::span<const T> direction,
               const FieldDirections& field_direction, std::span<const T> seed,
               std::span<const T> seed_direction, std::span<T> q_bar,
               const FieldAdjoints& fields) {
    ArrayRequire(seed.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    const auto writes = Writes(q_bar, fields);
    if constexpr (directional) {
      ArrayRequire(direction.size() == AmplitudeElements() &&
                       seed_direction.size() == seed.size(),
                   ArrayErrorCode::kShape);
      const auto reads = Reads(q, direction, field_direction);
      Check(q, reads, writes, std::as_bytes(std::span(&field_direction, 1)));
    }
    Check(q, std::array{seed, seed_direction}, writes,
          std::as_bytes(std::span(&fields, 1)));
    Expand(q, 0);
    if constexpr (directional) {
      Expand(direction, 1);
    }
    std::fill(Bank(2).begin(), Bank(2).end(), T{});
    const auto ports = AdjointPorts(fields);
    Each([&]<std::size_t b> {
      if (offsets_[b + 1] == offsets_[b]) {
        return;
      }
      const auto full_seed = Scatter<b>(Slice<b>(seed));
      const auto apply = [&](auto& plan) {
        if constexpr (directional) {
          plan->VjpJvpInto(inputs_, Directions(field_direction), full_seed,
                           std::span<const T>(Panel(1).first(full_.counts[b])),
                           ports, scratch_.Span());
        } else {
          plan->VjpInto(inputs_, full_seed, ports, scratch_.Span());
        }
      };
      if constexpr (directional) {
        (void)Scatter<b>(Slice<b>(seed_direction), 1);
      }
      apply(std::get<b>(std::get<0>(*plans_)));
      apply(std::get<b>(std::get<1>(*plans_)));
    });
    Pullback(q, q_bar);
    if constexpr (coordinates == MPSeriesCoordinates::kConstrained) {
      const auto identity = directional ? seed_direction : seed;
      for (std::size_t i = 0; i < q_bar.size(); ++i) {
        if (!active_.Span()[i]) {
          q_bar[i] += identity[i];
        }
      }
    }
  }
  void Check(std::span<const T> q, std::span<const std::span<const T>> reads,
             std::span<const std::span<T>> writes,
             std::span<const std::byte> control = {}) const {
    ArrayRequire(q.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    CheckOwned(std::as_bytes(q));
    for (auto read : reads) {
      CheckOwned(std::as_bytes(read));
    }
    for (auto write : writes) {
      CheckOwned(std::as_bytes(write));
      ArrayRequire(!ArrayRangesOverlap(write.data(), write.size_bytes(),
                                       q.data(), q.size_bytes()),
                   ArrayErrorCode::kAliasing);
    }
    CheckEinsumDerivativeBuffers<T>(std::span(inputs_).first(20), reads, writes,
                                    control);
  }
  void CheckOwned(std::span<const std::byte> storage) const {
    if constexpr (coordinates == MPSeriesCoordinates::kConstrained) {
      ArrayRequire(!ArrayRangesOverlap(storage.data(), storage.size_bytes(),
                                       active_.Span().data(), active_.Bytes()),
                   ArrayErrorCode::kAliasing);
    }
    for (const auto region :
         {std::pair<const void*, std::size_t>{this, sizeof(*this)},
          {lowering_.Span().data(), lowering_.Bytes()},
          {scratch_.Span().data(), scratch_.Bytes()},
          {plans_.get(), sizeof(Plans)}}) {
      ArrayRequire(!ArrayRangesOverlap(storage.data(), storage.size_bytes(),
                                       region.first, region.second),
                   ArrayErrorCode::kAliasing);
    }
  }
  void CheckBacking(std::span<std::byte> storage,
                    std::span<const std::span<const T>> reads,
                    std::span<const std::span<T>> writes,
                    std::span<const std::byte> control = {}) const {
    CheckOwned(storage);
    const auto check = [&](auto span) {
      ArrayRequire(!ArrayRangesOverlap(storage.data(), storage.size_bytes(),
                                       span.data(), span.size_bytes()),
                   ArrayErrorCode::kAliasing);
    };
    check(reads);
    check(writes);
    check(control);
    for (std::size_t p = 0; p < 20; ++p) {
      check(inputs_[p].Storage());
      check(inputs_[p].shape());
      check(inputs_[p].strides());
    }
    for (auto read : reads) {
      check(read);
    }
    for (auto write : writes) {
      check(write);
    }
  }
  BudgetAllocator<> phase_;
  std::size_t occupied_, virtuals_, largest_ = 0;
  std::array<std::array<std::size_t, kAxes>, kPorts> shapes_{};
  std::array<std::array<std::ptrdiff_t, kAxes>, kPorts> strides_{};
  std::array<std::size_t, kBlocks + 1> offsets_{};
  TensorMemoryPlan<T, kAllBlocks> full_;
  Inputs inputs_;
  Buffer<T> lowering_, scratch_;
  std::shared_ptr<Plans> plans_;
  [[no_unique_address]] std::conditional_t<
      coordinates == MPSeriesCoordinates::kConstrained, Buffer<std::uint8_t>,
      std::tuple<>> active_;
  [[no_unique_address]] std::array<T, equations ==
                                              MPSeriesEquations::kEnergyResidual
                                          ? 4 * kMoments + 4 * (order + 1)
                                          : 0> energy_{};
};

template <std::size_t order, DerivativeScalar T,
          MPSeriesCoordinates coordinates = MPSeriesCoordinates::kGeneral>
using MPSeriesWorkspace =
    MPSeriesResidualWorkspace<order, T, MPSeriesEquations::kEnergyResidual,
                              coordinates>;

template <class T>
struct MPDistributedProvider;
template <LapackScalar T>
struct WickTileSource;
template <std::size_t order, class Ref, class Provider>
class DistributedMPSeriesResult;

template <std::size_t order, class Ref>
class MPSeriesMethod;

template <std::size_t order, class Ref>
class MPSeriesResult {
 public:
  using T = Ref::Scalar;
  using Kernels = MPSeriesProfile<order, T>::Kernels;
  static constexpr std::size_t kAmplitudeBlocks =
      Kernels::kAmplitudeOrders.size();
  static constexpr std::size_t kAxes =
      2 * (Kernels::kPerturbationOrder / 2 + 1);
  MPSeriesResult(const MPSeriesResult&) = delete;
  MPSeriesResult& operator=(const MPSeriesResult&) = delete;
  MPSeriesResult(MPSeriesResult&&) = default;
  MPSeriesResult& operator=(MPSeriesResult&&) = delete;
  ~MPSeriesResult() = default;
  double TotalEnergy() const {
    return report_.reference_energy + CorrelationEnergy();
  }
  double CorrelationEnergy() const {
    return report_.correlation_energy;
  }
  bool Converged() const {
    return report_.converged;
  }
  const MP2Report& Report() const {
    return report_;
  }
  std::span<const T> Corrections() const& {
    return corrections_;
  }
  std::span<const T> Corrections() const&& = delete;
  const SCFResult<T>& Reference() const& {
    return reference_;
  }
  const SCFResult<T>& Reference() const&& = delete;
  // Spin label and original SCF MO column, occupied first, then virtual.
  std::array<std::size_t, 2> Orbital(std::size_t index) const {
    ArrayRequire(index < report_.occupied + report_.virtuals,
                 ArrayErrorCode::kBounds);
    return {columns_.Span()[2 * index], columns_.Span()[2 * index + 1]};
  }
  NDArray<const T> Amplitudes(std::size_t grade, std::size_t rank) const& {
    ArrayRequire(
        grade > 0 && grade <= order / 2 && rank > 0 && rank <= grade + 1,
        ArrayErrorCode::kBounds);
    const auto slot = (grade - 1) * (grade + 2) / 2 + rank - 1;
    return {
        amplitudes_.Span().subspan(memory_.offsets[slot], memory_.counts[slot]),
        std::span(shapes_[slot]).first(2 * rank),
        std::span(strides_[slot]).first(2 * rank)};
  }
  NDArray<const T> Amplitudes(std::size_t, std::size_t) const&& = delete;

 private:
  friend class MPSeriesMethod<order, Ref>;
  explicit MPSeriesResult(SCFResult<T> reference)
      : reference_(std::move(reference)) {}
  SCFResult<T> reference_;
  Buffer<T> amplitudes_;
  Buffer<std::size_t> columns_;
  TensorMemoryPlan<T, kAmplitudeBlocks> memory_;
  std::array<std::array<std::size_t, kAxes>, kAmplitudeBlocks> shapes_{};
  std::array<std::array<std::ptrdiff_t, kAxes>, kAmplitudeBlocks> strides_{};
  std::array<T, order + 1> corrections_{};
  MP2Report report_;
};

// Resident full-index MO candidate. Reference family/partition is retained;
// existing MP2 spin-free/spin-block paths are separate and unchanged.
// shortcut: collinear higher orders use explicit MO spin coordinates; add
// measured spin-traced providers before claiming their performance gate.
template <std::size_t order, class Ref>
class MPSeriesMethod {
 public:
  using T = Ref::Scalar;
  using W = Ref::WaveFunctionType;
  using Kernels = MPSeriesProfile<order, T>::Kernels;
  using Result = MPSeriesResult<order, Ref>;
  using MethodType = Method<typename Ref::HamiltonianType,
                            CorrelatedWaveFunction<W, MPSpec<order>>>;
  static_assert(order > 2 && order <= Kernels::kPerturbationOrder);
  explicit MPSeriesMethod(Ref reference) : reference_(std::move(reference)) {}
  const Ref& ReferenceState() const& {
    return reference_;
  }
  const Ref& ReferenceState() const&& = delete;
  std::size_t FrozenCore() const {
    return frozen_core_;
  }
  GtoBackend Backend() const {
    return backend_;
  }
  ExecutionPolicy Execution() const {
    return execution_;
  }
  MPSeriesMethod WithFrozenCore(std::size_t count) const {
    auto configured = *this;
    configured.frozen_core_ = count;
    return configured;
  }
  MPSeriesMethod WithBackend(GtoBackend backend) const {
    auto configured = *this;
    configured.backend_ = backend;
    return configured;
  }
  MPSeriesMethod WithExecution(ExecutionPolicy execution) const {
    (void)ThreadingFor(execution);
    auto configured = *this;
    configured.execution_ = execution;
    return configured;
  }
  MPSeriesMethod WithLinearOptions(LinearSolverOptions options) const {
    options.Validate();
    auto configured = *this;
    configured.linear_ = options;
    return configured;
  }
  // Include mp/molecular_distributed.hpp for the collective molecular path.
  template <class Provider = MPDistributedProvider<T>>
  DistributedMPSeriesResult<order, Ref, Provider> Run(
      ExecutionContext& context) const;
  template <class Provider = MPDistributedProvider<T>>
    requires MPSeriesDerivativeProfile<order, T>
  DistributedMPSeriesResult<order, Ref, Provider> RunWithMOOrbitalGradientInto(
      ExecutionContext& context, NDArray<T, 2> gradient) const;
  static constexpr bool kDistributedOrbitalTrial =
      std::same_as<W, GhfWaveFunction> || std::same_as<W, UhfWaveFunction> ||
      std::same_as<W, RhfWaveFunction> || std::same_as<W, RohfWaveFunction>;
  // Packed steps traverse occupied then virtual within each coefficient set.
  template <class Provider = MPDistributedProvider<T>>
    requires(MPSeriesDerivativeProfile<order, T> && kDistributedOrbitalTrial)
  DistributedMPSeriesResult<order, Ref, Provider> RunWithOrbitalTrialInto(
      ExecutionContext& context, std::span<const T> coordinates,
      std::span<T> gradient) const;
  template <class Provider = MPDistributedProvider<T>>
    requires(MPSeriesDerivativeProfile<order, T> && kDistributedOrbitalTrial)
  DistributedMPSeriesResult<order, Ref, Provider> RunWithOrbitalHessianInto(
      ExecutionContext& context, std::span<const T> coordinates,
      std::span<const T> direction, std::span<T> gradient,
      std::span<T> hessian_direction) const;
  // Coordinates use the active occupied-first Givens chart.
  template <class Provider = MPDistributedProvider<T>>
    requires(MPSeriesDerivativeProfile<order, T> &&
             std::same_as<W, GhfWaveFunction>)
  DistributedMPSeriesResult<order, Ref, Provider> RunWithOrbitalTrialInto(
      ExecutionContext& context, std::span<const T> coordinates,
      NDArray<T, 2> gradient) const;
#if defined(AUTOQC_USE_HDF5)
  // Fixed-orbital MP snapshot; definitions are in mp/checkpoint.hpp.
  template <class Provider = MPDistributedProvider<T>>
  ScratchPath SaveCheckpoint(
      ScratchSession& session,
      const DistributedMPSeriesResult<order, Ref, Provider>& result,
      std::string_view name, std::uint64_t generation) const;
  template <class Provider = MPDistributedProvider<T>>
  auto RunToCheckpoint(ScratchSession& session, ScratchSession& scratch,
                       std::string_view name, std::uint64_t generation) const;
  template <class Provider = MPDistributedProvider<T>>
  DistributedMPSeriesResult<order, Ref, Provider> LoadCheckpoint(
      ExecutionContext& context, std::string_view path,
      std::uint64_t generation = 0) const;
  template <class Provider = MPDistributedProvider<T>>
  DistributedMPSeriesResult<order, Ref, Provider> Run(
      ScratchSession& scratch) const;
  template <class Provider = MPDistributedProvider<T>>
    requires MPSeriesDerivativeProfile<order, T>
  DistributedMPSeriesResult<order, Ref, Provider> RunWithMOOrbitalGradientInto(
      ScratchSession& scratch, NDArray<T, 2> gradient) const;
  template <class Provider = MPDistributedProvider<T>>
    requires(MPSeriesDerivativeProfile<order, T> && kDistributedOrbitalTrial)
  DistributedMPSeriesResult<order, Ref, Provider> RunWithOrbitalTrialInto(
      ScratchSession& scratch, std::span<const T> coordinates,
      std::span<T> gradient) const;
  template <class Provider = MPDistributedProvider<T>>
    requires(MPSeriesDerivativeProfile<order, T> && kDistributedOrbitalTrial)
  DistributedMPSeriesResult<order, Ref, Provider> RunWithOrbitalHessianInto(
      ScratchSession& scratch, std::span<const T> coordinates,
      std::span<const T> direction, std::span<T> gradient,
      std::span<T> hessian_direction) const;
#endif
  Result Run() const {
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
    reference_.Validate();
    const auto& scf = reference_.SCF();
    const auto& molecule = scf.Molecule();
    const auto owner = molecule.ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    const auto allocator = molecule.GetAllocator();
    BudgetAllocator phase(allocator, owner->AvailableBytes());
    const auto allocate = [&]<class V>(std::size_t count) {
      auto out = Buffer<V>::Create(phase.GetAllocator(), count);
      if (!out) {
        throw std::bad_alloc();
      }
      return std::move(out).Value();
    };
    const auto execution = EinsumPolicyFor(execution_);
    constexpr auto spins = std::same_as<W, GhfWaveFunction> ? 1UZ : 2UZ;
    constexpr auto channels = CorrelatedOrbitalWorkspace<Ref>::kFockChannels;
    const auto rank = scf.Report().rank;
    auto selected =
        allocate.template operator()<std::size_t>(ArrayMultiply(spins, rank));
    std::array<std::size_t, spins> no{}, nv{};
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      const auto sizes =
          SelectRohfMPColumns(scf.Occupations(0), scf.Occupations(1),
                              frozen_core_, selected.Span());
      for (std::size_t s = 0; s < spins; ++s) {
        no[s] = sizes[s].first;
        nv[s] = sizes[s].second;
      }
    } else {
      for (std::size_t s = 0; s < spins; ++s) {
        const auto physical = channels == 1 ? 0UZ : s;
        ValidateCanonicalCorrelatedOrbitals(scf, phase.GetAllocator(),
                                            owner->AvailableBytes(), execution,
                                            physical);
        const auto sizes =
            SelectCorrelatedColumns(scf.Occupations(physical), frozen_core_,
                                    selected.Span().subspan(s * rank, rank),
                                    std::same_as<W, RhfWaveFunction> ? 2 : 1);
        no[s] = sizes.first;
        nv[s] = sizes.second;
      }
    }
    Result result(scf);
    auto& report = result.report_;
    report.reference_energy = scf.Report().energy;
    report.frozen_core = frozen_core_;
    for (std::size_t s = 0; s < spins; ++s) {
      report.occupied = ArraySizeAdd(report.occupied, no[s]);
      report.virtuals = ArraySizeAdd(report.virtuals, nv[s]);
      report.spin_occupied[s] = no[s];
      report.spin_virtuals[s] = nv[s];
    }
    const auto occupied = report.occupied, virtuals = report.virtuals;
    const auto modes = ArraySizeAdd(occupied, virtuals);
    auto column_storage =
        Buffer<std::size_t>::Create(allocator, ArrayMultiply(2, modes));
    if (!column_storage) {
      throw std::bad_alloc();
    }
    result.columns_ = std::move(column_storage).Value();
    for (std::size_t part = 0; part < 2; ++part) {
      auto at = part ? occupied : 0UZ;
      for (std::size_t s = 0; s < spins; ++s) {
        for (std::size_t p = 0; p < (part ? nv[s] : no[s]); ++p, ++at) {
          result.columns_.Span()[2 * at] = s;
          result.columns_.Span()[2 * at + 1] =
              selected.Span()[s * rank + (part ? no[s] : 0) + p];
        }
      }
    }
    constexpr auto amplitudes = Result::kAmplitudeBlocks;
    std::size_t largest = 0;
    for (std::size_t b = 0; b < amplitudes; ++b) {
      const auto [g, r] = Kernels::kAmplitudeOrders[b];
      auto shape = std::span(result.shapes_[b]).first(2 * r);
      std::fill_n(shape.begin(), r, occupied);
      std::fill(shape.begin() + r, shape.end(), virtuals);
      const bool active = g <= order / 2 && r <= std::min(occupied, virtuals);
      if (active) {
        ContiguousStrides(shape, std::span(result.strides_[b]).first(2 * r));
      }
      const auto count = active ? ArrayProduct(shape) : 1UZ;
      result.memory_.Add(std::array{count});
      if (active) {
        largest = std::max(largest, count);
      }
    }
    ArrayRequire(result.memory_.Bytes() <= owner->AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    auto backing = result.memory_.Allocate(allocator);
    if (!backing) {
      throw std::bad_alloc();
    }
    result.amplitudes_ = std::move(backing).Value();
    std::fill(result.amplitudes_.Span().begin(),
              result.amplitudes_.Span().end(), T{});
    result.corrections_[0] = T(report.reference_energy);
    if (!occupied || !virtuals) {
      report.controlled_peak_upper_bound_bytes = ArraySizeAdd(
          phase.Stats().peak_bytes,
          ArraySizeAdd(
              result.memory_.Bytes(),
              ArrayMultiply(result.columns_.Size(), sizeof(std::size_t))));
      report.converged = true;
      return result;
    }
    // Changing the interaction ports leaves the amplitude recurrence, gaps,
    // linear solves and 2m+1 moments unchanged.
    const auto solve = [&]<class Provider, std::size_t fields>(
                           std::size_t physical_bytes, auto&& prepare) {
      static_assert(Provider::kAmplitudeOrders == Kernels::kAmplitudeOrders);
      constexpr auto pair_axes = fields == 8 ? 3UZ : 4UZ;
      auto program = ReserveProgramBytes<Provider>(owner);
      std::array<std::array<std::size_t, Result::kAxes>, fields> shapes{};
      std::array<std::array<std::ptrdiff_t, Result::kAxes>, fields> strides{};
      TensorMemoryPlan<T, fields> parameters;
      for (std::size_t slot = 0; slot < fields; ++slot) {
        const auto arity = slot < 4 ? 2UZ : pair_axes;
        const auto mask = slot < 4 ? slot : slot - 4;
        const auto offset = as<std::size_t>(arity == 3);
        if (offset) {
          shapes[slot][0] = molecule.View().coulomb->Rank();
        }
        for (std::size_t a = offset; a < arity; ++a) {
          shapes[slot][a] = mask & (1UZ << (a - offset)) ? virtuals : occupied;
        }
        const auto shape = std::span(shapes[slot]).first(arity);
        ContiguousStrides(shape, std::span(strides[slot]).first(arity));
        parameters.Add(shape);
      }
      ArrayRequire(parameters.Bytes() <= owner->AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      auto packed = parameters.Allocate(phase.GetAllocator());
      if (!packed) {
        throw std::bad_alloc();
      }
      prepare(parameters, packed.Value().Span(), shapes);
      const auto inputs =
          [&]<std::size_t... slot>(std::index_sequence<slot...>) {
            return std::array{([&] {
              if constexpr (slot < fields) {
                return NDArray<const T>(
                    parameters.Bind(packed.Value().Span(), slot),
                    std::span(shapes[slot]).first(slot < 4 ? 2 : pair_axes),
                    std::span(strides[slot]).first(slot < 4 ? 2 : pair_axes));
              } else {
                constexpr auto b = slot - fields,
                               r = Provider::kAmplitudeOrders[b][1];
                return NDArray<const T>(
                    result.memory_.Bind(result.amplitudes_.Span(), b),
                    std::span(result.shapes_[b]).first(2 * r),
                    std::span(result.strides_[b]).first(2 * r));
              }
            }())...};
          }(std::make_index_sequence<fields + amplitudes>{});
      // Check independent excitation gaps before any generated execution.
      // ROHF keeps its shared orbitals; eigenvalues here test invertibility
      // only and never rotate the reference or replace its physical Fock.
      {
        auto spectrum = allocate.template operator()<double>(
            std::same_as<W, RohfWaveFunction> ? modes : 0);
        if constexpr (std::same_as<W, RohfWaveFunction>) {
          const BlasThreadScope threads(
              execution_.blas.local_thread_override ? 1 : 0);
          for (std::size_t part = 0; part < 2; ++part) {
            const auto full_dim = part ? virtuals : occupied;
            const auto slot = part ? 3UZ : 0UZ;
            const auto values = parameters.Bind(packed.Value().Span(), slot);
            std::size_t begin = 0;
            for (std::size_t spin = 0; spin < spins; ++spin) {
              const auto dim = part ? nv[spin] : no[spin];
              if (!dim) {
                continue;
              }
              const NDArray<const T, 2> fock(values, {dim, dim},
                                             {as<std::ptrdiff_t>(full_dim), 1},
                                             begin * (full_dim + 1));
              for (std::size_t i = 0; i < dim; ++i) {
                for (std::size_t j = 0; j < dim; ++j) {
                  ArrayRequire(std::abs(fock.At({i, j}) -
                                        ArrayConjugate(fock.At({j, i}))) <=
                                   1e-10 * (1 + std::abs(fock.At({i, j}))),
                               ArrayErrorCode::kNumeric);
                }
              }
              const auto query = EighWorkspace<T>(dim, false);
              auto vectors =
                  allocate.template operator()<T>(ArrayMultiply(dim, dim));
              auto scalar_work = allocate.template operator()<T>(query.scalar);
              auto real_work = allocate.template operator()<double>(query.real);
              auto integer_work =
                  allocate.template operator()<int>(query.integer);
              const LapackWorkspace<T> work{
                  scalar_work.Span(), real_work.Span(), integer_work.Span()};
              ArrayRequire(EighInto(fock,
                                    NDArray<double, 1>(
                                        spectrum.Span().subspan(
                                            (part ? occupied : 0) + begin, dim),
                                        {dim}),
                                    NDArray<T, 2>(vectors.Span(), {dim, dim}),
                                    work) == 0,
                           ArrayErrorCode::kBackend);
              begin += dim;
            }
          }
        }
        for (std::size_t r = 1;
             r <= std::min(order / 2 + 1, std::min(occupied, virtuals)); ++r) {
          std::array<std::size_t, Result::kAxes> shape{};
          std::fill_n(shape.begin(), r, occupied);
          std::fill_n(shape.begin() + r, r, virtuals);
          const auto count = ArrayProduct(std::span(shape).first(2 * r));
          for (std::size_t p = 0; p < count; ++p) {
            auto code = p;
            std::array<std::size_t, Result::kAxes> at{};
            for (auto a = 2 * r; a-- > 0;) {
              at[a] = code % shape[a];
              code /= shape[a];
            }
            bool independent = true;
            for (std::size_t a = 1; a < r; ++a) {
              independent &= at[a - 1] < at[a] && at[r + a - 1] < at[r + a];
            }
            int spin_change = 0;
            for (std::size_t a = 0; a < r; ++a) {
              spin_change += as<int>(result.Orbital(at[a])[0]) -
                             as<int>(result.Orbital(occupied + at[r + a])[0]);
            }
            if (!independent || spin_change) {
              continue;
            }
            double gap = 0;
            for (std::size_t a = 0; a < 2 * r; ++a) {
              const auto index = at[a] + (a < r ? 0 : occupied);
              const auto column = result.Orbital(index);
              const auto energy = [&] {
                if constexpr (std::same_as<W, RohfWaveFunction>) {
                  return spectrum.Span()[index];
                } else {
                  return scf.Energies(channels == 1 ? 0UZ
                                                    : column[0])[column[1]];
                }
              }();
              gap += (a < r ? -1 : 1) * energy;
            }
            ArrayRequire(std::isfinite(gap) && gap != 0,
                         ArrayErrorCode::kNumeric);
          }
        }
      }
      auto residual = allocate.template operator()<T>(largest);
      auto action_output = allocate.template operator()<T>(largest);
      const auto output = [&](std::size_t b, std::span<T> data) {
        const auto r = Provider::kAmplitudeOrders[b][1];
        return NDArray<T>(data, std::span(result.shapes_[b]).first(2 * r),
                          std::span(result.strides_[b]).first(2 * r));
      };
      constexpr auto needed_amplitudes = (order / 2) * (order / 2 + 3) / 2;
      using Plans = std::tuple<
          MPSeriesPlanPrefix<needed_amplitudes, typename Provider::SourcePlans>,
          MPSeriesPlanPrefix<
              std::same_as<W, RohfWaveFunction> ? needed_amplitudes : 0,
              typename Provider::ActionPlans>,
          MPSeriesPlanPrefix<order / 2, typename Provider::FockPlans>,
          MPSeriesPlanPrefix<(order - 1) / 2,
                             typename Provider::PerturbationPlans>,
          typename Provider::OverlapPlans>;
      auto plans = std::allocate_shared<Plans>(
          ResourceAllocator<Plans>(phase.GetAllocator()));
      const auto each_source = [&](auto call) {
        [&]<std::size_t... b>(std::index_sequence<b...>) {
          (call.template operator()<b>(), ...);
        }(std::make_index_sequence<amplitudes>{});
      };
      std::size_t scratch_count = 0;
      each_source([&]<std::size_t b> {
        constexpr auto g = Provider::kAmplitudeOrders[b][0],
                       r = Provider::kAmplitudeOrders[b][1];
        if constexpr (g <= order / 2) {
          if (r <= std::min(occupied, virtuals)) {
            auto& plan = std::get<b>(std::get<0>(*plans));
            plan.emplace(phase.GetAllocator(), inputs,
                         output(b, residual.Span()), owner->AvailableBytes(),
                         execution);
            scratch_count = std::max(scratch_count, plan->WorkspaceElements());
            if constexpr (std::same_as<W, RohfWaveFunction>) {
              auto& action = std::get<b>(std::get<1>(*plans));
              action.emplace(phase.GetAllocator(), inputs,
                             output(b, action_output.Span()),
                             owner->AvailableBytes(), execution);
              scratch_count =
                  std::max(scratch_count, action->WorkspaceElements());
            }
          }
        }
      });
      std::array<T, 1> scalar{};
      const NDArray<T, 0> scalar_output(scalar, {});
      const auto prepare_scalar = [&](auto& plan) {
        plan.emplace(phase.GetAllocator(), inputs, scalar_output.AsDynamic(),
                     owner->AvailableBytes(), execution);
        scratch_count = std::max(scratch_count, plan->WorkspaceElements());
      };
      [&]<std::size_t... g>(std::index_sequence<g...>) {
        (prepare_scalar(std::get<g>(std::get<2>(*plans))), ...);
      }(std::make_index_sequence<order / 2>{});
      [&]<std::size_t... g>(std::index_sequence<g...>) {
        (prepare_scalar(std::get<g>(std::get<3>(*plans))), ...);
      }(std::make_index_sequence<(order - 1) / 2>{});
      constexpr auto width = Provider::kPerturbationOrder % 2
                                 ? Provider::kPerturbationOrder / 2
                                 : Provider::kPerturbationOrder / 2 - 1;
      constexpr auto overlaps =
          std::tuple_size_v<typename Provider::OverlapPlans>;
      [&]<std::size_t... b>(std::index_sequence<b...>) {
        (
            [&] {
              constexpr auto a = b / width + 1, c = b % width + 1;
              if constexpr (a <= order / 2 && c <= order / 2 &&
                            a + c <= order - 2) {
                prepare_scalar(std::get<b>(std::get<4>(*plans)));
              }
            }(),
            ...);
      }(std::make_index_sequence<overlaps>{});
      auto scratch = allocate.template operator()<T>(
          ArraySizeAdd(scratch_count, MPSeriesMomentElements<order>()));
      const auto contraction_scratch = scratch.Span().first(scratch_count);
      const auto moments = scratch.Span().subspan(scratch_count);
      std::fill(moments.begin(), moments.end(), T{});
      moments[0] = T(report.reference_energy);
      auto options = linear_;
      options.execution = {execution_.max_threads, execution_.blas};
      options.restart = std::max(1UZ, std::min(options.restart, largest));
      const NDArraySpace<T> largest_space(largest);
      std::optional<Buffer<std::byte>> krylov;
      if constexpr (std::same_as<W, RohfWaveFunction>) {
        const auto memory =
            GmresWorkspace(largest_space, options, owner->AvailableBytes());
        auto storage = memory.Allocate(phase.GetAllocator());
        if (!storage) {
          throw std::bad_alloc();
        }
        krylov.emplace(std::move(storage).Value());
      }
      program.first.Commit();
      program.second.Commit();
      const auto hot_allocations = phase.Stats().allocations;
      each_source([&]<std::size_t b> {
        constexpr auto g = Provider::kAmplitudeOrders[b][0],
                       r = Provider::kAmplitudeOrders[b][1];
        if constexpr (g <= order / 2) {
          if (r <= std::min(occupied, virtuals)) {
            const auto count = result.memory_.counts[b];
            auto t = result.memory_.Bind(result.amplitudes_.Span(), b);
            std::get<b>(std::get<0>(*plans))
                ->Execute(inputs, output(b, residual.Span()),
                          contraction_scratch);
            for (std::size_t p = 0; p < count; ++p) {
              residual.Span()[p] = -residual.Span()[p];
            }
            if constexpr (std::same_as<W, RohfWaveFunction>) {
              const NDArraySpace<T> space(count);
              const auto memory =
                  GmresWorkspace(space, options, krylov->Size());
              SolverWorkspace workspace(memory, space, krylov->Span());
              const auto apply = [&](auto x, auto y) {
                auto arguments = inputs;
                arguments[fields + b] = NDArray<const T>(
                    std::span<const T>(x.data(), x.Size()),
                    std::span(result.shapes_[b]).first(2 * r),
                    std::span(result.strides_[b]).first(2 * r));
                std::get<b>(std::get<1>(*plans))
                    ->Execute(arguments,
                              output(b, std::span<T>(y.data(), y.Size())),
                              contraction_scratch);
              };
              const auto solved = GmresInto(
                  space, apply, IdentityPreconditioner{},
                  NDArray<const T, 1>(residual.Span().first(count), {count}),
                  NDArray<T, 1>(t, {count}), options, workspace);
              ArrayRequire(solved.status == SolverStatus::kConverged,
                           ArrayErrorCode::kNumeric);
              report.residual_norm =
                  std::max(report.residual_norm, solved.true_residual);
            } else {
              for (std::size_t p = 0; p < count; ++p) {
                auto code = p;
                double gap = 0;
                std::array<std::size_t, Result::kAxes> at{};
                for (auto a = 2 * r; a-- > 0;) {
                  const auto dim = a < r ? occupied : virtuals;
                  at[a] = code % dim;
                  code /= dim;
                }
                bool repeated = false;
                for (std::size_t a = 0; a < r; ++a) {
                  for (std::size_t c = 0; c < a; ++c) {
                    repeated |= at[a] == at[c] || at[r + a] == at[r + c];
                  }
                }
                int spin_change = 0;
                for (std::size_t a = 0; a < r; ++a) {
                  spin_change +=
                      as<int>(result.Orbital(at[a])[0]) -
                      as<int>(result.Orbital(occupied + at[r + a])[0]);
                }
                if (repeated || spin_change) {
                  t[p] = T{};
                  continue;
                }
                for (std::size_t a = 0; a < 2 * r; ++a) {
                  const auto q = result.Orbital(at[a] + (a < r ? 0 : occupied));
                  gap += (a < r ? -1 : 1) *
                         scf.Energies(channels == 1 ? 0UZ : q[0])[q[1]];
                }
                ArrayRequire(std::isfinite(gap) && gap != 0,
                             ArrayErrorCode::kNumeric);
                t[p] = residual.Span()[p] / T(gap);
              }
            }
          }
        }
      });
      const auto value = [&](const auto& plan) {
        plan->Execute(inputs, scalar_output.AsDynamic(), contraction_scratch);
        return scalar[0];
      };
      [&]<std::size_t... m>(std::index_sequence<m...>) {
        ((moments[1 + m] = value(std::get<m>(std::get<2>(*plans)))), ...);
      }(std::make_index_sequence<order / 2>{});
      [&]<std::size_t... m>(std::index_sequence<m...>) {
        ((moments[1 + order / 2 + m] = value(std::get<m>(std::get<3>(*plans)))),
         ...);
      }(std::make_index_sequence<(order - 1) / 2>{});
      // All amplitudes are frozen here. Each overlap is reusable within
      // this evaluation; no numeric cache survives a changed amplitude.
      [&]<std::size_t... b>(std::index_sequence<b...>) {
        (
            [&] {
              constexpr auto a = b / width + 1, c = b % width + 1;
              if constexpr (a <= order / 2 && c <= order / 2 &&
                            a + c <= order - 2) {
                constexpr auto local_width =
                    order % 2 ? order / 2 : order / 2 - 1;
                moments[1 + order / 2 + (order - 1) / 2 +
                        (a - 1) * local_width + c - 1] =
                    value(std::get<b>(std::get<4>(*plans)));
              }
            }(),
            ...);
      }(std::make_index_sequence<overlaps>{});
      MPSeriesCorrectionsInto<order, T>(moments, result.corrections_);
      ArrayRequire(phase.Stats().allocations == hot_allocations,
                   ArrayErrorCode::kWorkspace);
      report.controlled_peak_upper_bound_bytes = ArraySizeAdd(
          ArraySizeAdd(phase.Stats().peak_bytes, physical_bytes),
          ArraySizeAdd(
              result.memory_.Bytes(),
              ArrayMultiply(result.columns_.Size(), sizeof(std::size_t))));
    };
    const auto dense = [&] {
      const auto external = WithCorrelatedAOERI(
          scf, backend_, execution_, phase.GetAllocator(),
          owner->AvailableBytes(),
          [&](NDArray<const double, 4> source, AOFrame frame) {
            CorrelatedOrbitalWorkspace<Ref> physical(reference_, source, frame,
                                                     execution);
            ArrayRequire(std::abs(physical.ReferenceEnergy(physical.Values()) -
                                  T(report.reference_energy)) <=
                             1e-8 * (1 + std::abs(report.reference_energy)),
                         ArrayErrorCode::kNumeric);
            solve.template operator()<Kernels, 20>(
                physical.Bytes(), [&](const auto& parameters, std::span<T> data,
                                      const auto& shapes) {
                  const auto coulomb = [&](const auto& at) -> T {
                    if constexpr (std::same_as<W, GhfWaveFunction>) {
                      std::array<std::size_t, 4> col{};
                      for (std::size_t a = 0; a < 4; ++a) {
                        col[a] = result.Orbital(at[a])[1];
                      }
                      return physical.Coulomb(physical.Values())
                          .At({col[0], col[1], col[2], col[3]});
                    } else {
                      std::array<std::size_t, 4> spin{}, col{};
                      for (std::size_t a = 0; a < 4; ++a) {
                        const auto p = result.Orbital(at[a]);
                        spin[a] = p[0];
                        col[a] = p[1];
                      }
                      if (spin[0] != spin[1] || spin[2] != spin[3]) {
                        return T{};
                      }
                      if constexpr (std::same_as<W, UhfWaveFunction>) {
                        if (spin[0] == 1 && spin[2] == 0) {
                          return physical.Coulomb(physical.Values(), 1)
                              .At({col[2], col[3], col[0], col[1]});
                        }
                        return physical
                            .Coulomb(physical.Values(), spin[0] + spin[2])
                            .At({col[0], col[1], col[2], col[3]});
                      } else {
                        return physical.Coulomb(physical.Values())
                            .At({col[0], col[1], col[2], col[3]});
                      }
                    }
                  };
                  for (std::size_t slot = 0; slot < 20; ++slot) {
                    const auto arity = slot < 4 ? 2UZ : 4UZ;
                    const auto mask = slot < 4 ? slot : slot - 4;
                    auto values = parameters.Bind(data, slot);
                    for (std::size_t linear = 0; linear < values.size();
                         ++linear) {
                      auto code = linear;
                      std::array<std::size_t, 4> at{};
                      for (auto a = arity; a-- > 0;) {
                        at[a] = code % shapes[slot][a] +
                                (mask & (1UZ << a) ? occupied : 0);
                        code /= shapes[slot][a];
                      }
                      if (arity == 2) {
                        const auto p = result.Orbital(at[0]),
                                   q = result.Orbital(at[1]);
                        values[linear] =
                            p[0] == q[0] ? physical
                                               .Fock(physical.Values(),
                                                     channels == 1 ? 0UZ : p[0])
                                               .At({p[1], q[1]})
                                         : T{};
                        if constexpr (!std::same_as<W, RohfWaveFunction>) {
                          if (mask == 0 || mask == 3) {
                            values[linear] =
                                at[0] == at[1]
                                    ? T(scf.Energies(
                                          channels == 1 ? 0UZ : p[0])[p[1]])
                                    : T{};
                          }
                        }
                      } else {
                        values[linear] =
                            coulomb(std::array{at[0], at[2], at[1], at[3]}) -
                            coulomb(std::array{at[0], at[3], at[1], at[2]});
                      }
                      ArrayRequire(std::isfinite(std::real(values[linear])) &&
                                       std::isfinite(std::imag(values[linear])),
                                   ArrayErrorCode::kNumeric);
                    }
                  }
                });
          });
      report.external_payload_bytes = external.first;
      report.unbounded_external |= external.second;
    };
    if constexpr (std::same_as<Kernels, MPGeneratedProvider<T>>) {
      const auto scale = reference_.HamiltonianModel().CoulombScale();
      if (molecule.View().coulomb && scale >= 0) {
        solve.template operator()<MPFittedProvider<T>, 8>(
            0, [&](const auto& parameters, std::span<T> data, const auto&) {
              PrepareFactors(parameters, data, no, nv, selected.Span(), scale,
                             phase.GetAllocator(), execution);
            });
      } else {
        // A real bilinear B B interaction cannot absorb a negative scale.
        dense();
      }
    } else {
      // Independently generated custom orders may only supply dense recipes.
      dense();
    }
    T correlation{};
    for (std::size_t n = 2; n <= order; ++n) {
      ArrayRequire(
          std::isfinite(std::real(result.corrections_[n])) &&
              std::abs(std::imag(result.corrections_[n])) <=
                  1e-10 * (1 + std::abs(std::real(result.corrections_[n]))),
          ArrayErrorCode::kNumeric);
      correlation += result.corrections_[n];
    }
    report.correlation_energy = std::real(correlation);
    report.imaginary_energy = std::imag(correlation);
    report.converged = true;
    return result;
  }

 private:
  // The normal-ordered Fock already contains the frozen orbitals. Project it
  // before selecting active columns. Unlike-spin pair densities are zero, and
  // the two spin components of a GHF orbital contribute to the same B.
  template <std::size_t spins>
  void PrepareFactors(const TensorMemoryPlan<T, 8>& fields, std::span<T> data,
                      const std::array<std::size_t, spins>& no,
                      const std::array<std::size_t, spins>& nv,
                      std::span<const std::size_t> selected, double scale,
                      Allocator allocator,
                      EinsumExecutionPolicy execution) const {
    const auto& scf = reference_.SCF();
    const auto mol = scf.Molecule().View();
    const auto owner = scf.Molecule().ResourceOwner();
    const auto rank = scf.Report().rank, aux = mol.coulomb->Rank();
    const AO2MODataVersion version{scf.Identity(), 1};
    constexpr auto channels = CorrelatedOrbitalWorkspace<Ref>::kFockChannels;
    ArrayRequire(scf.Channels() == channels && std::isfinite(scale),
                 ArrayErrorCode::kLayout);
    auto h = GtoAllocate<T>(allocator, ArrayMultiply(rank, rank));
    auto f = GtoAllocate<T>(allocator, h.Size());
    auto occ = GtoAllocate<T>(allocator, rank);
    const NDArray<T, 2> core(h.Span(), {rank, rank}),
        fock(f.Span(), {rank, rank});
    const NDArray<const T, 1> occupations(occ.Span(), {rank});
    const auto execute = [&]<class Plan>(const auto& inputs, NDArray<T> out) {
      const Plan plan(allocator, inputs, out, owner->AvailableBytes(),
                      execution);
      auto scratch = GtoAllocate<T>(allocator, plan.WorkspaceElements());
      plan.Execute(inputs, out, scratch.Span());
    };
    const auto total = [&](bool v) {
      const auto& dims = v ? nv : no;
      return ArraySizeAdd(dims.front(), spins == 2 ? dims.back() : 0UZ);
    };
    T energy(reference_.HamiltonianModel().ClassicalEnergy(mol));
    std::ranges::fill(data, T{});
    for (std::size_t s = 0; s < spins; ++s) {
      const auto channel = channels == 1 ? 0UZ : s;
      const auto c =
          scf.Coefficients(channel).SliceAxis(1, NDArraySlice::Range(0, rank));
      if constexpr (std::same_as<W, RohfWaveFunction>) {
        if (s) {
          const auto a = scf.Coefficients();
          for (std::size_t i = 0; i < c.shape()[0]; ++i) {
            for (std::size_t j = 0; j < rank; ++j) {
              ArrayRequire(std::abs(a.At({i, j}) - c.At({i, j})) <= 1e-12,
                           ArrayErrorCode::kLayout);
            }
          }
        }
      }
      if (s < channels) {
        const auto project = [&](NDArray<const T, 2> input,
                                 NDArray<T, 2> output) {
          execute.template operator()<CorrelatedOneBodyPlan<T>>(
              std::array{input.AsDynamic(), c.AsDynamic()}, output.AsDynamic());
        };
        project(scf.Hcore(), core);
        project(scf.Fock(channel), fock);
        std::ranges::copy(scf.Occupations(channel), occ.Span().begin());
        const NDArray<const T, 0> offset(std::span(&energy, 1), {});
        std::array<T, 1> value{};
        const NDArray<T, 0> result(value, {});
        execute.template operator()<CorrelatedReferenceEnergyPlan<T>>(
            std::array{offset.AsDynamic(), core.AsDynamic().AsConst(),
                       fock.AsDynamic().AsConst(), occupations.AsDynamic()},
            result.AsDynamic());
        energy = value[0];
      }
      const auto columns = [&](bool v) {
        return selected.subspan(s * rank + (v ? no[s] : 0), v ? nv[s] : no[s]);
      };
      for (std::size_t mask = 0; mask < 4; ++mask) {
        const bool left = mask & 1, right = mask & 2;
        const auto p = columns(left), q = columns(right);
        if (p.empty() || q.empty()) {
          continue;
        }
        const auto i0 = s ? (left ? nv[0] : no[0]) : 0UZ;
        const auto j0 = s ? (right ? nv[0] : no[0]) : 0UZ;
        const auto rows = total(left), cols = total(right);
        const NDArray<T, 2> block(fields.Bind(data, mask), {rows, cols});
        for (std::size_t i = 0; i < p.size(); ++i) {
          for (std::size_t j = 0; j < q.size(); ++j) {
            auto value = fock.At({p[i], q[j]});
            if constexpr (!std::same_as<W, RohfWaveFunction>) {
              if (left == right) {
                value = i == j ? T(scf.Energies(channel)[p[i]]) : T{};
              }
            }
            block.At({i0 + i, j0 + j}) = value;
          }
        }
        const NDArray<T, 3> b(fields.Bind(data, 4 + mask), {aux, rows, cols});
        const auto pair =
            b.SliceAxis(1, NDArraySlice::Range(i0, i0 + p.size()))
                .SliceAxis(2, NDArraySlice::Range(j0, j0 + q.size()));
        const AO2MOSelection<T> a{scf.Frame(), version, c, p, channel},
            d{scf.Frame(), version, c, q, channel};
        for (std::size_t first = 0; first < aux;) {
          const auto end = first + std::min(aux - first, 64UZ);
          AO2MOFactorsInto(
              mol, a, d, pair.SliceAxis(0, NDArraySlice::Range(first, end)),
              allocator, owner->AvailableBytes(), execution, T{}, first);
          first = end;
        }
      }
    }
    ArrayRequire(std::abs(energy - T(scf.Report().energy)) <=
                     1e-8 * (1 + std::abs(scf.Report().energy)),
                 ArrayErrorCode::kNumeric);
    const T weight(std::sqrt(scale));
    for (std::size_t slot = 0; slot < 8; ++slot) {
      for (auto& x : fields.Bind(data, slot)) {
        if (slot >= 4) {
          x *= weight;
        }
        ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
      }
    }
  }
#if defined(AUTOQC_USE_HDF5)
  template <class, class>
  friend class OOMPMethod;
  template <class U>
  struct CheckpointChart {
    std::span<U> point, gradient;
    SolverStatus status = SolverStatus::kPartial;
    std::size_t iterations = 0;
  };
  template <class Provider>
  ScratchPath SaveSeriesCheckpoint(
      ScratchSession& session,
      const DistributedMPSeriesResult<order, Ref, Provider>& result,
      std::string_view name, std::uint64_t generation,
      const CheckpointChart<const T>* chart,
      std::span<const WickTileSource<T>> sources = {}, std::span<T> panel = {},
      std::size_t* transfer_peak = nullptr,
      const std::array<std::uint64_t, 4>* archived_digest = nullptr) const;
  template <class Provider>
  DistributedMPSeriesResult<order, Ref, Provider> LoadSeriesCheckpoint(
      ExecutionContext& context, std::string_view path,
      std::uint64_t generation, CheckpointChart<T>* chart) const;
#endif
  struct CollectiveWorkspace;
  struct OrbitalHessian {
    std::span<const T> direction;
    std::span<T> output;
  };
  template <class Provider, bool differentiate = false,
            bool second_order = false, class Archive = std::nullptr_t>
  DistributedMPSeriesResult<order, Ref, Provider> RunCollective(
      ExecutionContext& context, ScratchSession* scratch,
      const NDArray<T, 2>* gradient = nullptr,
      const std::span<const T>* coordinates = nullptr,
      std::span<T> chart_gradient = {}, const OrbitalHessian* hessian = nullptr,
      Archive archive = nullptr) const;

  Ref reference_;
  std::size_t frozen_core_ = 0;
#ifdef AUTOQC_GTO_BACKEND
  GtoBackend backend_ = kGtoBackend;
#else
  GtoBackend backend_ = GtoBackend::kMd;
#endif
  ExecutionPolicy execution_;
  LinearSolverOptions linear_;
};

template <class H, class W, class Model, LapackScalar T, std::size_t n>
  requires(
      n > 2 && requires { typename MPSeriesProfile<n, T>::Kernels; } &&
      (std::same_as<W, RhfWaveFunction> || std::same_as<W, RohfWaveFunction> ||
       std::same_as<W, UhfWaveFunction> || std::same_as<W, GhfWaveFunction>))
struct MethodBindingTraits<H, CorrelatedWaveFunction<W, MPSpec<n>>, NoSymmetry,
                           const CorrelatedReference<W, Model, T>> {
  static constexpr bool kValid =
      std::same_as<std::remove_cv_t<H>,
                   std::remove_cv_t<typename Model::HamiltonianType>>;
  static auto Bind(const H& h,
                   const CorrelatedReference<W, Model, T>& reference) {
    const auto model = reference.HamiltonianModel();
    ArrayRequire(
        std::addressof(h) == std::addressof(model.HamiltonianDefinition()),
        ArrayErrorCode::kLayout);
    return MPSeriesMethod<n, CorrelatedReference<W, Model, T>>(reference);
  }
};
template <class H, class W, class Model, LapackScalar T, std::size_t n>
  requires(n > 2 && requires { typename MPSeriesProfile<n, T>::Kernels; })
struct MethodBindingTraits<H, CorrelatedWaveFunction<W, MPSpec<n>>, NoSymmetry,
                           CorrelatedReference<W, Model, T>>
    : MethodBindingTraits<H, CorrelatedWaveFunction<W, MPSpec<n>>, NoSymmetry,
                          const CorrelatedReference<W, Model, T>> {};

}  // namespace autoqc
#endif  // AUTOQC_MP_SERIES_HPP
