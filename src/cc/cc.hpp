#ifndef AUTOQC_CC_CC_HPP
#define AUTOQC_CC_CC_HPP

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
#include <type_traits>
#include <utility>

#include "ao2mo/fitting.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "autoqc/wick_factors.hpp"
#include "cc/iteration.hpp"
#include "cc/kernels.hpp"
#include "cc/rocc.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"
#include "wick/integrals.hpp"
#include "wick/program.hpp"
#include "wick/reference.hpp"

namespace autoqc {

// Real Coulomb bindings store virtual axes first. Pair exchange is
// available for one MO frame only, never across alpha and beta.
template <std::size_t slots>
constexpr std::size_t BindRealCCPairBlock(
    std::size_t base, std::size_t block, bool exchange,
    const std::array<std::array<std::size_t, 4>, slots>& shapes,
    std::array<std::array<std::ptrdiff_t, 4>, slots>& strides) {
  const auto slot = base + block;
  if (block == 15) {
    // Store the invariant particle ladder in matrix order, acbd.
    auto shape = shapes[slot];
    std::swap(shape[1], shape[2]);
    ContiguousStrides(shape, strides[slot]);
    std::swap(strides[slot][1], strides[slot][2]);
    return slot;
  }
  std::array<std::size_t, 4> order{0, 1, 2, 3};
  const auto virt = [&](auto i) { return (block >> i) & 1UZ; };
  if (virt(0) < virt(1)) {
    std::swap(order[0], order[1]);
  }
  if (virt(2) < virt(3)) {
    std::swap(order[2], order[3]);
  }
  if (exchange && virt(0) + virt(1) < virt(2) + virt(3)) {
    std::rotate(order.begin(), order.begin() + 2, order.end());
  }
  auto source = base;
  for (auto i = 0UZ; i < 4; ++i) {
    source += virt(order[i]) << i;
  }
  if (source != slot) {
    for (auto i = 0UZ; i < 4; ++i) {
      strides[slot][order[i]] = strides[source][i];
    }
  }
  return source;
}

template <std::size_t channels>
constexpr const auto& CCSDPorts() {
  static_assert(channels == 1 || channels == 2);
  if constexpr (channels == 1) {
    return kCanonicalCCSDSlots;
  } else {
    return kUnrestrictedCCSDSlots;
  }
}

template <std::size_t channels>
constexpr auto CCSDShape(std::size_t slot,
                         const std::array<std::size_t, channels>& no,
                         const std::array<std::size_t, channels>& nv) {
  ArrayRequire(slot < CCSDPorts<channels>().size(), ArrayErrorCode::kBounds);
  const auto [arity, virtuals, spins] = CCSDPorts<channels>()[slot];
  std::array<std::size_t, 4> shape{};
  for (auto axis = 0UZ; axis < arity; ++axis) {
    const auto spin = (spins >> axis) & 1UZ;
    shape[axis] = ((virtuals >> axis) & 1UZ) ? nv[spin] : no[spin];
  }
  return shape;
}

// Same physical slot indices as the generated Wick expressions. A real
// pair representative may be shared only within a coefficient set.
template <LapackScalar T, std::size_t channels, bool streamed = false>
struct CCSDLayout {
  static_assert(!streamed || channels == 1);
  static constexpr auto kInputs = CCSDPorts<channels>().size();
  static constexpr auto kFields = channels == 1 ? 20UZ : 56UZ;
  std::array<std::array<std::size_t, 4>, kInputs> shapes{};
  std::array<std::array<std::ptrdiff_t, 4>, kInputs> strides{};
  std::array<std::size_t, kInputs> ranks{};
  std::array<std::size_t, kFields> sources{};
  TensorMemoryPlan<T, kFields> memory;
  TensorMemoryPlan<T, kInputs - kFields> amplitudes;

  constexpr CCSDLayout(std::array<std::size_t, channels> no,
                       std::array<std::size_t, channels> nv,
                       bool real_pairs = false,
                       const WickRealPairLadder* ladder = nullptr) {
    ArrayRequire(!real_pairs || (!streamed && std::same_as<T, double>),
                 ArrayErrorCode::kLayout);
    ArrayRequire(!ladder || (real_pairs && channels == 1 && ladder->n &&
                             ladder->n == nv[0]),
                 ArrayErrorCode::kLayout);
    for (auto slot = 0UZ; slot < kInputs; ++slot) {
      ranks[slot] = CCSDPorts<channels>()[slot][0];
      shapes[slot] = CCSDShape(slot, no, nv);
      if constexpr (streamed) {
        constexpr auto& bindings =
            RestrictedCCSDStreamedContractionData::bindings;
        static_assert(std::ranges::find(bindings, 19) == bindings.end() &&
                      std::ranges::find(bindings, 1) != bindings.end() &&
                      std::ranges::find(bindings, 9) != bindings.end());
        if (slot < kFields &&
            std::ranges::find(bindings, slot) == bindings.end()) {
          shapes[slot][0] = 0;
        }
      }
      const auto shape = std::span(shapes[slot]).first(ranks[slot]);
      ContiguousStrides(shape, std::span(strides[slot]).first(ranks[slot]));
      if (slot >= kFields) {
        // The restricted and spin-orbital t1,t2 checkpoint is unpadded.
        amplitudes.Add(shape, channels == 1 ? alignof(T) : kDefaultAlignment);
        continue;
      }
      sources[slot] = slot;
      if (real_pairs && slot >= 4 * channels) {
        const auto group = (slot - 4 * channels) / 16;
        const auto base = 4 * channels + 16 * group;
        sources[slot] =
            BindRealCCPairBlock(base, slot - base, group != 1, shapes, strides);
      }
      if (slot == 19 && ladder) {
        ranks[slot] = 0;
        const auto singles = ArrayMultiply(no[0], nv[0]);
        memory.Add(
            std::array{ladder->Elements(ArrayMultiply(singles, singles))});
      } else if (sources[slot] == slot) {
        memory.Add(shape);
      } else {
        memory.Add(std::array{0UZ});
      }
    }
  }

  // A full residual and the integral fields survive both phases. The
  // independent output amplitudes have already been admitted by their owner.
  constexpr std::size_t WorkingBytes(std::size_t prepare,
                                     std::size_t iterate) const {
    return ArraySizeAdd(ArraySizeAdd(memory.Bytes(), amplitudes.Bytes()),
                        std::max(prepare, iterate));
  }

  // Dynamic-rank views borrow their descriptors from this layout.
  auto Inputs(std::span<T>, std::span<T>) const&& = delete;
  auto Inputs(std::span<T> packed, std::span<T> state) const& {
    const auto storage = [&](auto slot) -> std::span<const T> {
      return slot < kFields ? memory.Bind(packed, sources[slot])
                            : amplitudes.Bind(state, slot - kFields);
    };
    return [&]<std::size_t... slots>(std::index_sequence<slots...>) {
      return std::array{NDArray<const T>(
          storage(slots), std::span(shapes[slots]).first(ranks[slots]),
          std::span(strides[slots]).first(ranks[slots]))...};
    }(std::make_index_sequence<kInputs>{});
  }
};

// Map a Wick occupied/virtual mask to the corresponding Q slices.
// A spatial alpha-beta block permits swaps within, never between, pairs.
template <bool antisymmetric, AO2MOScalar T>
void ContractFittedCCTile(NDArray<const T, 3> left, NDArray<const T, 3> right,
                          std::array<std::size_t, 2> occupied, std::size_t mask,
                          std::array<std::size_t, 4> origin, NDArray<T, 4> tile,
                          BudgetAllocator<>& budget,
                          EinsumExecutionPolicy execution, T scale, T beta) {
  if (!tile.Size()) {
    return;
  }
  const auto range = [&](auto axis) {
    const auto lo =
        origin[axis] + (((mask >> axis) & 1) ? occupied[axis / 2] : 0);
    return NDArraySlice::Range(lo, lo + tile.shape()[axis]);
  };
  const auto pair = [&](auto factors, auto i, auto j) {
    return factors.SliceAxis(1, range(i)).SliceAxis(2, range(j));
  };
  if constexpr (antisymmetric) {
    const auto a = pair(left, 0, 2), b = pair(right, 1, 3),
               c = pair(left, 0, 3), d = pair(right, 1, 2);
    const typename WickFactorAntisymmetric<T>::Inputs inputs{
        a.AsDynamic(), b.AsDynamic(), c.AsDynamic(), d.AsDynamic()};
    const WickFactorAntisymmetric<T> plan(budget.GetAllocator(), inputs,
                                          tile.AsDynamic(),
                                          budget.AvailableBytes(), execution);
    auto scratch =
        GtoAllocate<T>(budget.GetAllocator(), plan.WorkspaceElements());
    plan.Execute(inputs, tile.AsDynamic(), scratch.Span(), scale, beta);
  } else {
    const auto a = pair(left, 0, 1), b = pair(right, 2, 3);
    // Bound transpose staging on the outer leg of a strided ladder.
    constexpr auto kMaxStagingBytes = 192UZ << 20;
    const auto rows = tile.shape()[0];
    const auto span = tile.IsContiguous()
                          ? rows
                          : std::max(1UZ, std::min(budget.AvailableBytes() / 2,
                                                   kMaxStagingBytes) /
                                              sizeof(T) / (tile.Size() / rows));
    for (auto start = 0UZ; start < rows;) {
      const auto stop = start + std::min(rows - start, span);
      const auto strip = NDArraySlice::Range(start, stop);
      ContractFittedPairsInto(a.SliceAxis(1, strip), b,
                              tile.SliceAxis(0, strip), budget, execution,
                              scale, beta);
      start = stop;
    }
  }
}

template <class, CCSinglesPolicy, class>
class OOCCSDMethod;

class ScratchSession;
#if defined(AUTOQC_USE_HDF5)
class ScratchPath;
struct CCArchivedRootTarget;
#endif

template <LapackScalar T>
class CCSDResult {
 public:
  CCSDResult(const CCSDResult&) = delete;
  CCSDResult& operator=(const CCSDResult&) = delete;
  CCSDResult(CCSDResult&&) = default;
  CCSDResult& operator=(CCSDResult&&) = delete;
  ~CCSDResult() = default;
  T CorrelationEnergy() const {
    if constexpr (std::is_arithmetic_v<T>) {
      return report_.correlation_energy;
    } else {
      return {report_.correlation_energy, report_.imaginary_energy};
    }
  }
  T TotalEnergy() const {
    return T(report_.reference_energy) + CorrelationEnergy();
  }
  bool Converged() const {
    return report_.converged;
  }
  const CCSDReport& Report() const {
    return report_;
  }
  NDArray<const T, 2> Singles() const& {
    return {amplitudes_.Span().first(
                ArrayMultiply(report_.occupied, report_.virtuals)),
            {report_.occupied, report_.virtuals}};
  }
  NDArray<const T, 2> Singles() const&& = delete;
  NDArray<const T, 4> Doubles() const& {
    return {amplitudes_.Span().subspan(
                ArrayMultiply(report_.occupied, report_.virtuals)),
            {report_.occupied, report_.occupied, report_.virtuals,
             report_.virtuals}};
  }
  NDArray<const T, 4> Doubles() const&& = delete;
  const SCFResult<T>& Reference() const& {
    return reference_;
  }
  const SCFResult<T>& Reference() const&& = delete;

 private:
  template <class>
  friend class CCSDMethod;
  CCSDResult(SCFResult<T> reference, Buffer<T> amplitudes, CCSDReport report,
             double coulomb_scale)
      : reference_(std::move(reference)),
        amplitudes_(std::move(amplitudes)),
        report_(report),
        coulomb_scale_(coulomb_scale) {}
  // Release numeric storage before releasing its originating Mole resource.
  SCFResult<T> reference_;
  Buffer<T> amplitudes_;
  CCSDReport report_;
  double coulomb_scale_;
};

constexpr std::size_t CCSDLadderWork(std::size_t no, std::size_t nv) {
  return ArrayMultiply(ArrayMultiply(no, nv), std::max(no, nv));
}

inline EinsumExecutionPolicy CCSDSharedExecution(EinsumExecutionPolicy policy,
                                                 std::size_t ladder_work) {
  // Small factored graphs cannot amortize repeated inner teams. The square of
  // this estimate is the leading particle or hole ladder cost.
  constexpr std::size_t kSerialLadderWork = 2048;
  if (policy.threading == EinsumThreading::kAuto &&
      ladder_work <= kSerialLadderWork && policy.blas.SupportsThreads(1)) {
    policy.threading = EinsumThreading::kSerial;
  }
  return policy;
}

template <class Data, class T, std::size_t n_inputs, std::size_t n_outputs,
          class F, class Apply = std::nullptr_t>
static bool WithFactoredCCContractions(
    BudgetAllocator<>& phase,
    const std::array<NDArray<const T>, n_inputs>& inputs,
    const std::array<NDArray<T>, n_outputs>& outputs,
    EinsumExecutionPolicy execution, F&& consume, Apply apply = nullptr) {
  static_assert(Data::outputs.size() == n_outputs + 1);
  static_assert(Data::bindings.size() == Data::kLeaves &&
                std::ranges::all_of(Data::bindings,
                                    [](auto port) { return port < n_inputs; }));
  using Program = WickContractionWorkspace<T, Data>;
  const auto allocator = phase.GetAllocator();
  const auto leaves = [&]<std::size_t... i>(std::index_sequence<i...>) {
    return std::array{inputs[Data::bindings[i]]...};
  }(std::make_index_sequence<Data::kLeaves>{});
  Buffer<T> values, scratch;
  std::optional<Program> program;
  try {
    values = GtoAllocate<T>(allocator, Program::ValueElements(leaves));
    program.emplace(allocator, leaves, values.Span(), phase.AvailableBytes(),
                    execution);
    scratch = GtoAllocate<T>(allocator, program->WorkspaceElements());
  } catch (const std::bad_alloc&) {
    return false;
  } catch (const ArrayError& error) {
    if (error.Code() != ArrayErrorCode::kWorkspace) {
      throw;
    }
    return false;
  }
  typename Program::Repeat repeat;
  if constexpr (!std::same_as<Data, RestrictedCCSDStreamedContractionData>) {
    // Each residual block has one corresponding variable amplitude at the
    // end of the binding list. Keep the streaming memory plan unchanged.
    static_assert((n_inputs == 22 && n_outputs == 2) ||
                  (n_inputs == 61 && n_outputs == 5));
    repeat = program->template PrepareRepeat<[](std::size_t i) {
      return Data::bindings[i] >= n_inputs - n_outputs;
    }>(allocator, phase.AvailableBytes());
  }
  consume([&] {
    if constexpr (std::same_as<Apply, std::nullptr_t>) {
      program->Execute(scratch.Span(), repeat);
    } else {
      program->ExecuteExternal(scratch.Span(), apply, &repeat);
    }
    for (std::size_t b = 0; b < outputs.size(); ++b) {
      PackRangeInto(program->Output(b + 1), 0, outputs[b].Storage());
    }
    return program->Output(0).Read(0);
  });
  return true;
}

template <class Reference>
class CCSDMethod {
 public:
  using T = Reference::Scalar;
  using W = Reference::WaveFunctionType;
  using MethodType = Method<
      typename Reference::HamiltonianType,
      CorrelatedWaveFunction<typename Reference::WaveFunctionType, CCSpec<2>>>;
  explicit CCSDMethod(Reference reference) : reference_(std::move(reference)) {}
  CCSDMethod WithFrozenCore(std::size_t count) const {
    auto configured = *this;
    configured.frozen_core_ = count;
    return configured;
  }
  CCSDMethod WithBackend(GtoBackend backend) const {
    auto configured = *this;
    configured.backend_ = backend;
    return configured;
  }
  CCSDMethod WithOptions(CCSDOptions options) const {
    options.Validate();
    auto configured = *this;
    configured.options_ = options;
    return configured;
  }
  CCSDMethod WithExecution(ExecutionPolicy execution) const {
    (void)ThreadingFor(execution);
    auto configured = *this;
    configured.execution_ = execution;
    return configured;
  }
  const Reference& ReferenceState() const& {
    return reference_;
  }
  const Reference& ReferenceState() const&& = delete;
  std::size_t FrozenCore() const {
    return frozen_core_;
  }
  GtoBackend Backend() const {
    return backend_;
  }
  ExecutionPolicy Execution() const {
    return execution_;
  }
  const CCSDOptions& Options() const& {
    return options_;
  }
  const CCSDOptions& Options() const&& = delete;
  CCSDResult<T> Run() const {
    return RunWithIntegrals(nullptr);
  }
  using CollectiveResult =
      DistributedCCSDResult<T, std::same_as<W, RhfWaveFunction>
                                   ? DistributedCCSDForm::kRestricted
                                   : DistributedCCSDForm::kCanonical>;
  // Include cc/molecular_distributed.hpp for the RHF and scalar GHF paths.
  CollectiveResult Run(ExecutionContext& context) const
    requires(std::same_as<W, RhfWaveFunction> ||
             std::same_as<W, GhfWaveFunction>);
  std::pair<DistributedCanonicalCCSDResult<T>, double> RunWithOrbitalDerivative(
      ExecutionContext& context, std::size_t occupied,
      std::size_t virtual_orbital, T direction,
      const LinearSolverOptions& solver = {}) const
    requires std::same_as<W, GhfWaveFunction>;
  CollectiveResult RunWithOrbitalGradientInto(
      ExecutionContext& context, NDArray<T, 2> gradient,
      const LinearSolverOptions& solver = {}) const
    requires(std::same_as<W, RhfWaveFunction> ||
             std::same_as<W, GhfWaveFunction>);
  // Ordered rotations K[a,i]=coordinates[i*nv+a] in the reference MO chart.
  CollectiveResult RunWithOrbitalGradientInto(
      ExecutionContext& context, std::span<const T> coordinates,
      NDArray<T, 2> gradient, const LinearSolverOptions& solver = {}) const
    requires(std::same_as<W, RhfWaveFunction> ||
             std::same_as<W, GhfWaveFunction>);
#if defined(AUTOQC_USE_HDF5)
  // Include cc/storage.hpp for the local real spherical RCCSD scratch path.
  CCSDResult<T> Run(ScratchSession& scratch) const
    requires(std::same_as<W, RhfWaveFunction> && std::same_as<T, double>);
  // Collective RHF AO→MO with RankLocal scratch belonging to context.
  CollectiveResult Run(ExecutionContext& context, ScratchSession& scratch) const
    requires std::same_as<W, RhfWaveFunction>;
  DistributedCanonicalCCSDResult<T> Run(ScratchSession& scratch) const
    requires std::same_as<W, GhfWaveFunction>;
  std::pair<DistributedCanonicalCCSDResult<T>, double> RunWithOrbitalDerivative(
      ScratchSession& scratch, std::size_t occupied,
      std::size_t virtual_orbital, T direction,
      const LinearSolverOptions& solver = {}) const
    requires std::same_as<W, GhfWaveFunction>;
  CollectiveResult RunWithOrbitalGradientInto(
      ScratchSession& scratch, NDArray<T, 2> gradient,
      const LinearSolverOptions& solver = {}) const
    requires(std::same_as<W, RhfWaveFunction> ||
             std::same_as<W, GhfWaveFunction>);
  CollectiveResult RunWithOrbitalGradientInto(
      ScratchSession& scratch, std::span<const T> coordinates,
      NDArray<T, 2> gradient, const LinearSolverOptions& solver = {}) const
    requires(std::same_as<W, RhfWaveFunction> ||
             std::same_as<W, GhfWaveFunction>);
  std::pair<CollectiveResult, ScratchPath> RunAndSaveCheckpoint(
      ScratchSession& session,
      std::string_view name = std::same_as<W, RhfWaveFunction> ? "rccsd.chk"
                                                               : "gccsd.chk",
      std::uint64_t generation = 1, ScratchSession* scratch = nullptr) const
    requires(std::same_as<W, GhfWaveFunction> ||
             std::same_as<W, RhfWaveFunction>);
  CollectiveResult RunCollectiveFromCheckpoint(
      ExecutionContext& context, std::string_view path,
      std::uint64_t generation = 0, ScratchSession* scratch = nullptr) const
    requires(std::same_as<W, GhfWaveFunction> ||
             std::same_as<W, RhfWaveFunction>);
  CollectiveResult RunWithOrbitalGradientFromCheckpointInto(
      ExecutionContext& context, std::string_view path, NDArray<T, 2> gradient,
      std::uint64_t generation = 0, const LinearSolverOptions& solver = {},
      ScratchSession* scratch = nullptr) const
    requires(std::same_as<W, GhfWaveFunction> ||
             std::same_as<W, RhfWaveFunction>);
  // Include cc/checkpoint.hpp for the stationary-amplitude snapshot API.
  ScratchPath SaveCheckpoint(ScratchSession& session,
                             const CCSDResult<T>& result,
                             std::string_view name = "ccsd.chk",
                             std::uint64_t generation = 1) const;
  CCSDResult<T> RunFromCheckpoint(ExecutionContext& context,
                                  std::string_view path,
                                  std::uint64_t generation = 0) const;
  CCSDResult<T> RunFromCheckpoint(ScratchSession& scratch,
                                  std::string_view path,
                                  std::uint64_t generation = 0) const
    requires(std::same_as<W, RhfWaveFunction> && std::same_as<T, double>);
#endif

 private:
  template <class, CCSinglesPolicy, class>
  friend class OOCCSDMethod;
  template <std::size_t, class>
  friend class CCHierarchyMethod;

  template <class Root>
  struct OrbitalResponseFor {
    const LinearSolverOptions& solver;
    std::size_t occupied = 0, virtual_orbital = 0;
    T value{};
    double derivative = 0.;
    NDArray<T, 2>* gradient = nullptr;
    std::optional<std::span<const T>> coordinates = std::nullopt;
    NDArray<T, 2>* coefficients = nullptr;
    NDArray<T, 2>* beta_coefficients = nullptr;
    const Root* seed = nullptr;
    double max_root_step = 0.;
    SolverReport adjoint{};
    bool root_rejected = false;
    std::span<const T> direction{};
    bool archive_right = false;
#if defined(AUTOQC_USE_HDF5)
    const CCArchivedRootTarget* archive_target = nullptr;
#endif
  };
  using OrbitalResponse = OrbitalResponseFor<CollectiveResult>;
  struct CollectiveCheckpoint;
  template <class Result, bool differentiate, bool hessian>
  struct CollectiveRun;
  template <class Result = CollectiveResult, bool differentiate = true,
            bool hessian = false>
  Result RunCollective(
      ExecutionContext& context, ScratchSession* scratch,
      std::type_identity_t<OrbitalResponseFor<Result>>* orbital = nullptr,
      CollectiveCheckpoint* checkpoint = nullptr,
      CCAmplitudeStorage amplitude_storage = CCAmplitudeStorage::kAuto,
      bool* coarsened = nullptr) const
    requires(std::same_as<W, RhfWaveFunction> ||
             std::same_as<W, GhfWaveFunction> ||
             (std::same_as<W, UhfWaveFunction> &&
              !std::same_as<Result, CollectiveResult>) ||
             (std::same_as<W, RohfWaveFunction> &&
              requires { typename Result::PSA; }));
#if defined(AUTOQC_USE_HDF5)
  Buffer<T> LoadCheckpoint(ExecutionContext& context, std::string_view path,
                           std::uint64_t generation) const;
#endif
  template <class Storage>
  CCSDResult<T> RunWithIntegrals(
      Storage storage, std::optional<Buffer<T>> restart = std::nullopt) const {
    constexpr bool streamed = !std::same_as<Storage, std::nullptr_t>;
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
    options_.Validate();
    reference_.Validate();
    const auto& scf = reference_.SCF();
    const auto& molecule = scf.Molecule();
    const auto owner = molecule.ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    const auto frame = MakeAOFrame(molecule.View(), scf.Frame().representation);
    ArrayRequire(scf.Channels() == 1 &&
                     frame.representation <= AoRepresentation::kSpherical,
                 ArrayErrorCode::kLayout);
    if constexpr (std::same_as<W, RhfWaveFunction>) {
      ArrayRequire(scf.Frame() == frame, ArrayErrorCode::kLayout);
    } else {
      static_assert(std::same_as<W, GhfWaveFunction>);
      ArrayRequire(
          scf.Frame() == MakeAOFrame(molecule.View(), frame.representation,
                                     AOFrameLayout::kSpinStacked),
          ArrayErrorCode::kLayout);
    }
    const auto allocator = molecule.GetAllocator();
    const auto available = [&] {
      auto bytes = owner->AvailableBytes();
      if constexpr (streamed) {
        bytes = std::min(bytes, storage.ContextAvailableBytes());
      }
      return bytes;
    };
    BudgetAllocator phase(allocator, available());
    const auto execution = EinsumPolicyFor(execution_);
    ValidateCanonicalCorrelatedOrbitals(scf, phase.GetAllocator(), available(),
                                        execution);
    const auto rank = scf.Report().rank, n = frame.dimension,
               rows = scf.Frame().dimension;
    auto columns = GtoAllocate<std::size_t>(phase.GetAllocator(), rank);
    const auto [no, nv] =
        SelectCorrelatedColumns(scf.Occupations(), frozen_core_, columns.Span(),
                                std::same_as<W, RhfWaveFunction> ? 2 : 1);
    const auto active = ArraySizeAdd(no, nv), ns = ArrayMultiply(no, nv);
    const auto count = ArraySizeAdd(ns, ArrayMultiply(ns, ns));
    CCSDReport report;
    report.reference_energy = scf.Report().energy;
    report.occupied = no;
    report.virtuals = nv;
    report.frozen_core = frozen_core_;
    const auto scale = reference_.HamiltonianModel().CoulombScale();
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    auto amplitudes = [&] {
      if (restart) {
        ArrayRequire(restart->Span().size() == count, ArrayErrorCode::kShape);
        return std::move(*restart);
      }
      ArrayRequire(ArrayMultiply(count, sizeof(T)) <= available(),
                   ArrayErrorCode::kWorkspace);
      return GtoAllocate<T>(allocator, count);
    }();
    if (!count) {
      report.converged = true;
      report.status = SolverStatus::kConverged;
      report.controlled_peak_upper_bound_bytes = phase.Stats().peak_bytes;
      return CCSDResult<T>(scf, std::move(amplitudes), report, scale);
    }

    const bool fitted = molecule.View().coulomb != nullptr;
    const bool reduced =
        !streamed && fitted && molecule.View().coulomb->Rank() &&
        std::same_as<W, RhfWaveFunction> && std::same_as<T, double>;
    // Keep both parity sectors, the packed input/output and a temporary
    // pair Gram within the original virtual quartet footprint.
    const bool compressed =
        reduced && nv >= WickRealPairLadder::kMinOrbitals && no <= nv / 4;
    const WickRealPairLadder ladder{compressed ? nv : 0UZ, execution};
    const CCSDLayout<T, 1, streamed> layout({no}, {nv}, reduced,
                                            compressed ? &ladder : nullptr);
    const auto& shapes = layout.shapes;
    const auto& strides = layout.strides;
    const auto& memory = layout.memory;
    const auto& sources = layout.sources;
    const auto coefficient = scf.Coefficients();
    const NDArray<const T, 2> c(
        coefficient.Storage(), {rows, rank},
        {coefficient.strides()[0], coefficient.strides()[1]},
        coefficient.Origin(), coefficient.IsConjugated());
    const AO2MODataVersion revision{scf.Identity(), 1};
    const auto request_for = [&](std::size_t sigma, std::size_t tau) {
      const auto left =
          c.SliceAxis(0, NDArraySlice::Range(sigma * n, (sigma + 1) * n));
      const auto right =
          c.SliceAxis(0, NDArraySlice::Range(tau * n, (tau + 1) * n));
      const AO2MOSelection<T> first{frame, revision, left,
                                    columns.Span().first(active), sigma},
          second{frame, revision, right, columns.Span().first(active), tau};
      return GeneralAO2MO(first, first, second, second);
    };
    const auto request = request_for(0, 0);
    const std::array frames{frame, frame, frame, frame};
    const auto mo_count =
        ArrayProduct(std::array{active, active, active, active});
    const auto aux = !streamed && fitted ? molecule.View().coulomb->Rank() : 0;
    NDArraySpace<T, double> space(count);
    auto mixing_options = options_.mixing;
    const auto threading =
        ThreadingFor(execution_)
            .ForCurrentTeam(execution_.blas, execution_.max_threads);
    mixing_options.execution = {threading.blas_threads, execution_.blas};
    const auto mixing_plan =
        DIISWorkspace(space, space, mixing_options, available());
    const auto fock_bytes = ArrayMultiply(
        ArraySizeAdd(ArrayMultiply(rows, rank), ArrayMultiply(rank, rank)),
        sizeof(T));
    std::size_t integral_bytes = 0;
    if constexpr (!streamed) {
      integral_bytes = ArrayMultiply(
          aux ? ArrayMultiply(active, active) : mo_count,
          sizeof(T) * (std::same_as<W, GhfWaveFunction> && !fitted ? 2 : 1));
      if (!fitted) {
        integral_bytes = ArraySizeAdd(
            integral_bytes, ArrayMultiply(ArrayProduct(std::array{n, n, n, n}),
                                          sizeof(double)));
        integral_bytes = ArraySizeAdd(
            integral_bytes,
            AO2MODenseWorkspace<T>::Query(frames, request).Bytes());
      }
    }
    integral_bytes = ArraySizeAdd(integral_bytes,
                                  ArrayMultiply(ladder.plus, sizeof(double)));
    const auto preparation_bytes = std::max(fock_bytes, integral_bytes);
    const auto iteration_bytes = ArraySizeAdd(
        ArrayMultiply(count, sizeof(T) + sizeof(double)), mixing_plan.Bytes());
    ArrayRequire(
        layout.WorkingBytes(preparation_bytes, iteration_bytes) <= available(),
        ArrayErrorCode::kWorkspace);
    auto packed_result = memory.Allocate(phase.GetAllocator());
    if (!packed_result) {
      throw std::bad_alloc();
    }
    auto& packed = packed_result.Value();
    const auto inputs = layout.Inputs(packed.Span(), amplitudes.Span());
    auto residual = GtoAllocate<T>(phase.GetAllocator(), count);
    Buffer<T> candidate;
    Buffer<double> gaps;
    Buffer<std::byte> history;

    const NDArray<T, 2> r1(residual.Span().first(ns), {no, nv});
    const NDArray<T, 4> r2(residual.Span().subspan(ns), {no, no, nv, nv});
    using EPlan = std::conditional_t<std::same_as<W, RhfWaveFunction>,
                                     RestrictedCCSDEnergyPlan<T>,
                                     CanonicalCCSDEnergyPlan<T>>;
    using SPlan = std::conditional_t<std::same_as<W, RhfWaveFunction>,
                                     RestrictedCCSDSinglesPlan<T>,
                                     CanonicalCCSDSinglesPlan<T>>;
    using DPlan = std::conditional_t<std::same_as<W, RhfWaveFunction>,
                                     RestrictedCCSDDoublesPlan<T>,
                                     CanonicalCCSDDoublesPlan<T>>;

    ArrayRequire(preparation_bytes <= available(), ArrayErrorCode::kWorkspace);
    if constexpr (!streamed) {
      if (aux) {
        // Produce each occupied/virtual block directly. No second MO^4
        // allocation or elementwise reindexing of the full ERI is needed.
        const AO2MOSelection<T> mo{scf.Frame(), revision, c,
                                   columns.Span().first(active), 0};
        auto gram = GtoAllocate<double>(phase.GetAllocator(), ladder.plus);
        ForEachFittedMOBlock(
            molecule.View(), mo, 0, aux, phase, execution,
            [&](auto factors, T beta) {
              for (auto slot = 4UZ; slot < 20; ++slot) {
                if (sources[slot] != slot) {
                  continue;
                }
                if constexpr (std::same_as<T, double>) {
                  if (slot == 19 && compressed) {
                    ladder.Accumulate(factors, gram.Span(),
                                      memory.Bind(packed.Span(), slot), phase,
                                      scale, beta);
                    continue;
                  }
                }
                const NDArray<T, 4> block(memory.Bind(packed.Span(), slot),
                                          shapes[slot], strides[slot]);
                ContractFittedCCTile<std::same_as<W, GhfWaveFunction>>(
                    factors, factors, {no, no}, slot - 4, {}, block, phase,
                    execution, T(scale), beta);
              }
            });
        if constexpr (std::same_as<T, double>) {
          if (compressed) {
            ladder.Recouple(
                [&](auto i, auto j) {
                  return gram.Data()[i * ladder.even + j];
                },
                memory.Bind(packed.Span(), 19));
          }
        }
        for (auto slot = 4UZ; slot < 20; ++slot) {
          auto block = memory.Bind(packed.Span(), slot);
          if (slot == 19 && compressed) {
            block = block.first(ladder.Elements(0));
          }
          for (const auto value : block) {
            ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
          }
        }
      } else {
        auto full = GtoAllocate<T>(phase.GetAllocator(), mo_count);
        NDArray<T, 4> g(full.Span(), {active, active, active, active});
        const auto external = WithCorrelatedMOERI(
            scf, backend_, execution_, phase.GetAllocator(), execution,
            [&](const auto& transform) {
              if constexpr (std::same_as<W, RhfWaveFunction>) {
                transform(request, g);
              } else {
                transform(std::array{request, request_for(1, 1)}, g);
              }
            });
        report.external_payload_bytes = external.first;
        report.unbounded_external |= external.second;
        for (std::size_t slot = 4; slot < 20; ++slot) {
          auto destination = memory.Bind(packed.Span(), slot);
          for (std::size_t number = 0; number < destination.size(); ++number) {
            auto code = number;
            std::array<std::size_t, 4> at{};
            for (std::size_t axis = 4; axis-- > 0;) {
              at[axis] = code % shapes[slot][axis] +
                         (((slot - 4) & (1UZ << axis)) ? no : 0);
              code /= shapes[slot][axis];
            }
            if constexpr (std::same_as<W, RhfWaveFunction>) {
              destination[number] = g.At({at[0], at[1], at[2], at[3]}) * scale;
            } else {
              destination[number] = (at[0] == at[1] || at[2] == at[3])
                                        ? T{}
                                        : (g.At({at[0], at[2], at[1], at[3]}) -
                                           g.At({at[0], at[3], at[1], at[2]})) *
                                              scale;
            }
            ArrayRequire(SolverFinite(destination[number]),
                         ArrayErrorCode::kNumeric);
          }
        }
      }
    }
    {
      auto product =
          GtoAllocate<T>(phase.GetAllocator(), ArrayMultiply(rows, rank));
      auto fock =
          GtoAllocate<T>(phase.GetAllocator(), ArrayMultiply(rank, rank));
      NDArray<T, 2> fc(product.Span(), {rows, rank}),
          mo(fock.Span(), {rank, rank});
      ArrayRequire(MatmulWorkspace(scf.Fock(), c, fc) == 0 &&
                       MatmulWorkspace(c.Adjoint(), fc.AsConst(), mo) == 0,
                   ArrayErrorCode::kWorkspace);
      MatmulInto(execution, scf.Fock(), c, fc);
      MatmulInto(execution, c.Adjoint(), fc.AsConst(), mo);
      for (std::size_t slot = 0; slot < 4; ++slot) {
        auto destination = memory.Bind(packed.Span(), slot);
        for (std::size_t i = 0; i < shapes[slot][0]; ++i) {
          for (std::size_t j = 0; j < shapes[slot][1]; ++j) {
            const auto p = columns.Span()[i + ((slot & 1U) ? no : 0)];
            const auto q = columns.Span()[j + ((slot & 2U) ? no : 0)];
            destination[i * shapes[slot][1] + j] = mo.At({p, q});
            ArrayRequire(SolverFinite(destination[i * shapes[slot][1] + j]),
                         ArrayErrorCode::kNumeric);
          }
        }
      }
    }
    const auto initialize = [&] {
      candidate = GtoAllocate<T>(phase.GetAllocator(), count);
      gaps = GtoAllocate<double>(phase.GetAllocator(), count);
      auto allocated = mixing_plan.Allocate(phase.GetAllocator());
      if (!allocated) {
        throw std::bad_alloc();
      }
      history = std::move(allocated).Value();
      for (std::size_t i = 0; i < no; ++i) {
        for (std::size_t a = 0; a < nv; ++a) {
          const auto at = i * nv + a;
          const auto eps = scf.Energies();
          const auto gap = eps[columns.Span()[no + a]] - eps[columns.Span()[i]];
          ArrayRequire(std::isfinite(gap) && gap != 0,
                       ArrayErrorCode::kNumeric);
          gaps.Span()[at] = gap;
          if (!restart) {
            amplitudes.Span()[at] = -inputs[1].Read(a * no + i) / gap;
          }
          for (std::size_t j = 0; j < no; ++j) {
            for (std::size_t b = 0; b < nv; ++b) {
              const auto at2 = ns + ((i * no + j) * nv + a) * nv + b;
              if constexpr (std::same_as<W, GhfWaveFunction>) {
                if (i == j || a == b) {
                  gaps.Span()[at2] = 1;
                  if (restart) {
                    ArrayRequire(amplitudes.Span()[at2] == T{},
                                 ArrayErrorCode::kLayout);
                  } else {
                    amplitudes.Span()[at2] = T{};
                  }
                  continue;
                }
              }
              const auto gap2 =
                  gap + eps[columns.Span()[no + b]] - eps[columns.Span()[j]];
              ArrayRequire(std::isfinite(gap2) && gap2 != 0,
                           ArrayErrorCode::kNumeric);
              gaps.Span()[at2] = gap2;
              if (restart) {
                continue;
              }
              // g[a,i,b,j], with all four complex coefficient legs already
              // transformed.
              if constexpr (std::same_as<W, RhfWaveFunction>) {
                amplitudes.Span()[at2] =
                    -inputs[9].Read(((a * no + i) * nv + b) * no + j) / gap2;
              } else {
                amplitudes.Span()[at2] =
                    -inputs[7].Read(((a * nv + b) * no + i) * no + j) / gap2;
              }
            }
          }
        }
      }
      for (const auto value : amplitudes.Span()) {
        ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
      }
    };
    const auto solve = [&](auto&& evaluate) {
      MixingWorkspace mixing(mixing_plan, space, space, history.Span());
      const auto initial_allocations = phase.Stats().allocations;
      CCSDIterateInto<T>(amplitudes.Span(), residual.Span(), candidate.Span(),
                         gaps.Span(), options_, mixing_options, mixing, report,
                         [&] {
                           const auto energy = evaluate();
                           if constexpr (std::same_as<W, GhfWaveFunction>) {
                             for (std::size_t i = 0; i < no; ++i) {
                               for (std::size_t j = 0; j < no; ++j) {
                                 for (std::size_t a = 0; a < nv; ++a) {
                                   for (std::size_t b = 0; b < nv; ++b) {
                                     if (i == j || a == b) {
                                       r2.At({i, j, a, b}) = T{};
                                     }
                                   }
                                 }
                               }
                             }
                           }
                           return energy;
                         });
      report.hot_controlled_allocations =
          phase.Stats().allocations - initial_allocations;
    };
    if constexpr (streamed) {
      const auto outputs = std::array{r1.AsDynamic(), r2.AsDynamic()};
      const auto schedule =
          CCSDSharedExecution(execution, CCSDLadderWork(no, nv));
      auto solver_bytes = iteration_bytes;
      {
        // Only the iteration phase needs DIIS, the candidate, and the gaps.
        const auto capacity = std::min(phase.AvailableBytes(), available());
        ArrayRequire(capacity >= iteration_bytes, ArrayErrorCode::kWorkspace);
        BudgetAllocator planning(phase.GetAllocator(),
                                 capacity - iteration_bytes);
        ArrayRequire(
            WithFactoredCCContractions<RestrictedCCSDStreamedContractionData>(
                planning, inputs, outputs, schedule, [](auto&&) {}),
            ArrayErrorCode::kWorkspace);
        solver_bytes = ArraySizeAdd(solver_bytes, planning.Stats().peak_bytes);
      }
      std::array<NDArray<T, 4>, 16> blocks;
      for (std::size_t slot = 4; slot < 20; ++slot) {
        blocks[slot - 4] = {memory.Bind(packed.Span(), slot), shapes[slot]};
      }
      storage.Prepare(molecule, backend_, request, no, nv, scale, blocks,
                      solver_bytes, phase, execution, report);
      storage.WithLadder(
          molecule, NDArray<const T, 2>(amplitudes.Span().first(ns), {no, nv}),
          NDArray<const T, 4>(amplitudes.Span().subspan(ns), {no, no, nv, nv}),
          r2, scale, phase, execution, [&](auto&& add_ladder) {
            initialize();
            const auto computed = WithFactoredCCContractions<
                RestrictedCCSDStreamedContractionData>(
                phase, inputs, outputs, schedule, [&](auto&& evaluate) {
                  solve([&] {
                    const auto energy = evaluate();
                    add_ladder();
                    return energy;
                  });
                });
            ArrayRequire(computed, ArrayErrorCode::kWorkspace);
          });
    } else {
      initialize();
      bool computed = false;
      if constexpr (std::same_as<W, RhfWaveFunction> &&
                    std::is_floating_point_v<T>) {
        if (compressed) {
          using Program = WickExternalLadder<RestrictedCCSDS8ContractionData,
                                             false, 19, 19>;
          computed = WithFactoredCCContractions<Program>(
              phase, inputs, std::array{r1.AsDynamic(), r2.AsDynamic()},
              CCSDSharedExecution(execution, CCSDLadderWork(no, nv)), solve,
              [&](auto in, auto out, double alpha, double beta) {
                ladder.Apply(in, out, alpha, beta,
                             memory.Bind(packed.Span(), 19));
              });
          ArrayRequire(computed, ArrayErrorCode::kWorkspace);
        } else {
          computed =
              WithFactoredCCContractions<RestrictedCCSDS8ContractionData>(
                  phase, inputs, std::array{r1.AsDynamic(), r2.AsDynamic()},
                  CCSDSharedExecution(execution, CCSDLadderWork(no, nv)),
                  solve);
        }
      } else if constexpr (std::same_as<W, GhfWaveFunction>) {
        if (fitted) {
          computed =
              WithFactoredCCContractions<CanonicalCCSDFactoredContractionData>(
                  phase, inputs, std::array{r1.AsDynamic(), r2.AsDynamic()},
                  CCSDSharedExecution(execution, CCSDLadderWork(no, nv)),
                  solve);
        }
      }
      if (!computed) {
        const auto a = phase.GetAllocator();
        std::array<T, 1> energy{};
        const NDArray<T, 0> eout(energy, {});
        const EPlan ep(a, inputs, eout.AsDynamic(), phase.AvailableBytes(),
                       execution);
        const SPlan sp(a, inputs, r1.AsDynamic(), phase.AvailableBytes(),
                       execution);
        const DPlan dp(a, inputs, r2.AsDynamic(), phase.AvailableBytes(),
                       execution);
        auto work = GtoAllocate<T>(
            a, std::max({ep.WorkspaceElements(), sp.WorkspaceElements(),
                         dp.WorkspaceElements()}));
        solve([&] {
          ep.Execute(inputs, eout.AsDynamic(), work.Span());
          sp.Execute(inputs, r1.AsDynamic(), work.Span());
          dp.Execute(inputs, r2.AsDynamic(), work.Span());
          return energy[0];
        });
      }
    }
    ArrayRequire(report.hot_controlled_allocations == 0,
                 ArrayErrorCode::kWorkspace);
    report.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(phase.Stats().peak_bytes, amplitudes.Bytes());
    return CCSDResult<T>(scf, std::move(amplitudes), report, scale);
  }

  Reference reference_;
  std::size_t frozen_core_ = 0;
#ifdef AUTOQC_GTO_BACKEND
  GtoBackend backend_ = kGtoBackend;
#else
  GtoBackend backend_ = GtoBackend::kMd;
#endif
  ExecutionPolicy execution_;
  CCSDOptions options_;
};

template <LapackScalar T>
class UnrestrictedCCSDResult {
 public:
  UnrestrictedCCSDResult(const UnrestrictedCCSDResult&) = delete;
  UnrestrictedCCSDResult& operator=(const UnrestrictedCCSDResult&) = delete;
  UnrestrictedCCSDResult(UnrestrictedCCSDResult&&) = default;
  UnrestrictedCCSDResult& operator=(UnrestrictedCCSDResult&&) = delete;
  ~UnrestrictedCCSDResult() = default;
  T CorrelationEnergy() const {
    if constexpr (std::is_arithmetic_v<T>) {
      return report_.correlation_energy;
    } else {
      return {report_.correlation_energy, report_.imaginary_energy};
    }
  }
  T TotalEnergy() const {
    return T(report_.reference_energy) + CorrelationEnergy();
  }
  bool Converged() const {
    return report_.converged;
  }
  const CCSDReport& Report() const {
    return report_;
  }
  const SCFResult<T>& Reference() const& {
    return reference_;
  }
  const SCFResult<T>& Reference() const&& = delete;
  NDArray<const T, 2> SinglesAlpha() const& {
    return Block<2>(0);
  }
  NDArray<const T, 2> SinglesAlpha() const&& = delete;
  NDArray<const T, 2> SinglesBeta() const& {
    return Block<2>(1);
  }
  NDArray<const T, 2> SinglesBeta() const&& = delete;
  NDArray<const T, 4> DoublesAA() const& {
    return Block<4>(2);
  }
  NDArray<const T, 4> DoublesAA() const&& = delete;
  NDArray<const T, 4> DoublesAB() const& {
    return Block<4>(3);
  }
  NDArray<const T, 4> DoublesAB() const&& = delete;
  NDArray<const T, 4> DoublesBB() const& {
    return Block<4>(4);
  }
  NDArray<const T, 4> DoublesBB() const&& = delete;

 private:
  template <class>
  friend class UnrestrictedCCSDMethod;
  UnrestrictedCCSDResult(SCFResult<T> reference, Buffer<T> amplitudes,
                         TensorMemoryPlan<T, 5> memory,
                         std::array<std::array<std::size_t, 4>, 5> shapes,
                         CCSDReport report, double coulomb_scale)
      : reference_(std::move(reference)),
        amplitudes_(std::move(amplitudes)),
        memory_(memory),
        shapes_(shapes),
        report_(report),
        coulomb_scale_(coulomb_scale) {}
  template <std::size_t rank>
  NDArray<const T, rank> Block(std::size_t block) const {
    std::array<std::size_t, rank> shape{};
    std::copy_n(shapes_[block].begin(), rank, shape.begin());
    return {amplitudes_.Span().subspan(memory_.offsets[block],
                                       memory_.counts[block]),
            shape};
  }
  SCFResult<T> reference_;
  Buffer<T> amplitudes_;
  TensorMemoryPlan<T, 5> memory_;
  std::array<std::array<std::size_t, 4>, 5> shapes_;
  CCSDReport report_;
  double coulomb_scale_;
};

constexpr auto UnrestrictedCCSDShape(std::size_t slot,
                                     const std::array<std::size_t, 2>& no,
                                     const std::array<std::size_t, 2>& nv) {
  return CCSDShape(slot, no, nv);
}

template <LapackScalar T, std::size_t blocks>
static Buffer<T> InitializeCCSDStorage(
    const TensorMemoryPlan<T, blocks>& memory, Allocator allocator,
    std::size_t available, std::optional<Buffer<T>>& restart) {
  if (restart) {
    ArrayRequire(restart->Size() == memory.elements, ArrayErrorCode::kShape);
    return std::move(*restart);
  }
  ArrayRequire(memory.Bytes() <= available, ArrayErrorCode::kWorkspace);
  auto result = memory.Allocate(allocator);
  if (!result) {
    throw std::bad_alloc();
  }
  auto storage = std::move(result).Value();
  std::ranges::fill(storage.Span(), T{});
  return storage;
}

template <class T, class F>
static void WithUnrestrictedCCSDContractions(
    BudgetAllocator<>& phase, const std::array<NDArray<const T>, 61>& inputs,
    const std::array<NDArray<T>, 5>& outputs, EinsumExecutionPolicy execution,
    F&& consume) {
  using Data = std::conditional_t<std::is_floating_point_v<T>,
                                  UnrestrictedCCSDCoulombContractionData,
                                  UnrestrictedCCSDFactoredContractionData>;
  auto shared_execution = execution;
  if constexpr (std::is_floating_point_v<T>) {
    const auto a = inputs[56].shape(), b = inputs[57].shape();
    shared_execution = CCSDSharedExecution(
        execution,
        std::max(CCSDLadderWork(a[0], a[1]), CCSDLadderWork(b[0], b[1])));
  }
  if (WithFactoredCCContractions<Data>(phase, inputs, outputs, shared_execution,
                                       consume)) {
    return;
  }
  const auto allocator = phase.GetAllocator();
  std::array<T, 1> energy{};
  const NDArray<T, 0> scalar(energy, {});
  const auto output = scalar.AsDynamic();
  const auto available = [&] { return phase.AvailableBytes(); };
  const UnrestrictedCCSDEnergyPlan<T> ep(allocator, inputs, output, available(),
                                         execution);
  const UnrestrictedCCSDSinglesAlphaPlan<T> sa(allocator, inputs, outputs[0],
                                               available(), execution);
  const UnrestrictedCCSDSinglesBetaPlan<T> sb(allocator, inputs, outputs[1],
                                              available(), execution);
  const UnrestrictedCCSDDoublesAAPlan<T> aa(allocator, inputs, outputs[2],
                                            available(), execution);
  const UnrestrictedCCSDDoublesABPlan<T> ab(allocator, inputs, outputs[3],
                                            available(), execution);
  const UnrestrictedCCSDDoublesBBPlan<T> bb(allocator, inputs, outputs[4],
                                            available(), execution);
  auto scratch = GtoAllocate<T>(
      allocator, std::max({ep.WorkspaceElements(), sa.WorkspaceElements(),
                           sb.WorkspaceElements(), aa.WorkspaceElements(),
                           ab.WorkspaceElements(), bb.WorkspaceElements()}));
  consume([&] {
    ep.Execute(inputs, output, scratch.Span());
    sa.Execute(inputs, outputs[0], scratch.Span());
    sb.Execute(inputs, outputs[1], scratch.Span());
    aa.Execute(inputs, outputs[2], scratch.Span());
    ab.Execute(inputs, outputs[3], scratch.Span());
    bb.Execute(inputs, outputs[4], scratch.Span());
    return energy[0];
  });
}

template <LapackScalar T>
class DistributedUnrestrictedCCSDResult;

template <class Reference>
class UnrestrictedCCSDMethod {
 public:
  using T = Reference::Scalar;
  using MethodType = Method<
      typename Reference::HamiltonianType,
      CorrelatedWaveFunction<typename Reference::WaveFunctionType, CCSpec<2>>>;
  explicit UnrestrictedCCSDMethod(Reference reference)
      : reference_(std::move(reference)) {
    static_assert(
        std::same_as<typename Reference::WaveFunctionType, UhfWaveFunction>);
  }
  UnrestrictedCCSDMethod WithFrozenCore(std::size_t count) const {
    auto copy = *this;
    copy.frozen_core_ = count;
    return copy;
  }
  UnrestrictedCCSDMethod WithBackend(GtoBackend backend) const {
    auto copy = *this;
    copy.backend_ = backend;
    return copy;
  }
  UnrestrictedCCSDMethod WithOptions(CCSDOptions options) const {
    options.Validate();
    auto copy = *this;
    copy.options_ = options;
    return copy;
  }
  UnrestrictedCCSDMethod WithExecution(ExecutionPolicy execution) const {
    (void)ThreadingFor(execution);
    auto copy = *this;
    copy.execution_ = execution;
    return copy;
  }
  const Reference& ReferenceState() const& {
    return reference_;
  }
  const Reference& ReferenceState() const&& = delete;
  std::size_t FrozenCore() const {
    return frozen_core_;
  }
  GtoBackend Backend() const {
    return backend_;
  }
  ExecutionPolicy Execution() const {
    return execution_;
  }
  const CCSDOptions& Options() const& {
    return options_;
  }
  const CCSDOptions& Options() const&& = delete;
  UnrestrictedCCSDResult<T> Run() const {
    return RunWithAmplitudes(std::nullopt);
  }
  // Include cc/distributed_uccsd.hpp for the molecular collective path.
  DistributedUnrestrictedCCSDResult<T> Run(ExecutionContext& context) const;
  std::pair<DistributedUnrestrictedCCSDResult<T>, double>
  RunWithOrbitalDerivative(ExecutionContext& context, std::size_t spin,
                           std::size_t occupied, std::size_t virtual_orbital,
                           T direction = T{1},
                           const LinearSolverOptions& solver = {}) const;
  DistributedUnrestrictedCCSDResult<T> RunWithOrbitalGradientInto(
      ExecutionContext& context, std::array<NDArray<T, 2>, 2> gradient,
      const LinearSolverOptions& solver = {}) const;
  DistributedUnrestrictedCCSDResult<T> RunWithOrbitalGradientInto(
      ExecutionContext& context, std::array<std::span<const T>, 2> coordinates,
      std::array<NDArray<T, 2>, 2> gradient,
      const LinearSolverOptions& solver = {}) const;
#if defined(AUTOQC_USE_HDF5)
  DistributedUnrestrictedCCSDResult<T> Run(
      ExecutionContext& context, ScratchSession& scratch,
      UCCSDAmplitudeStorage storage = UCCSDAmplitudeStorage::kAuto) const;
  std::pair<DistributedUnrestrictedCCSDResult<T>, double>
  RunWithOrbitalDerivative(
      ScratchSession& scratch, std::size_t spin, std::size_t occupied,
      std::size_t virtual_orbital, T direction = T{1},
      const LinearSolverOptions& solver = {},
      UCCSDAmplitudeStorage storage = UCCSDAmplitudeStorage::kAuto) const;
  DistributedUnrestrictedCCSDResult<T> RunWithOrbitalGradientInto(
      ScratchSession& scratch, std::array<NDArray<T, 2>, 2> gradient,
      const LinearSolverOptions& solver = {},
      UCCSDAmplitudeStorage storage = UCCSDAmplitudeStorage::kAuto) const;
  DistributedUnrestrictedCCSDResult<T> RunWithOrbitalGradientInto(
      ScratchSession& scratch, std::array<std::span<const T>, 2> coordinates,
      std::array<NDArray<T, 2>, 2> gradient,
      const LinearSolverOptions& solver = {},
      UCCSDAmplitudeStorage storage = UCCSDAmplitudeStorage::kAuto) const;
  std::pair<DistributedUnrestrictedCCSDResult<T>, ScratchPath>
  RunAndSaveCheckpoint(ScratchSession& session,
                       std::string_view name = "uccsd.chk",
                       std::uint64_t generation = 1,
                       ScratchSession* scratch = nullptr) const;
  DistributedUnrestrictedCCSDResult<T> RunCollectiveFromCheckpoint(
      ExecutionContext& context, std::string_view path,
      std::uint64_t generation = 0, ScratchSession* scratch = nullptr) const;
  ScratchPath SaveCheckpoint(ScratchSession& session,
                             const UnrestrictedCCSDResult<T>& result,
                             std::string_view name = "uccsd.chk",
                             std::uint64_t generation = 1) const;
  UnrestrictedCCSDResult<T> RunFromCheckpoint(
      ExecutionContext& context, std::string_view path,
      std::uint64_t generation = 0) const;
#endif

 private:
  struct OrbitalResponse;
  template <class, CCSinglesPolicy, class>
  friend class OOCCSDMethod;
  template <class Recipes, std::size_t n_fields>
  static void IterateCollective(
      ExecutionContext& context, ScratchSession* scratch,
      BudgetAllocator<>& phase, const auto& owner, const CCSDOptions& options,
      const EinsumExecutionPolicy& execution,
      DistributedUnrestrictedCCSDResult<T>& result, const auto& layout,
      const auto& eps, const auto& fields, const auto& apply, std::size_t width,
      bool selected_fields, bool seeded);
  DistributedUnrestrictedCCSDResult<T> RunCollective(
      ExecutionContext& context, ScratchSession* scratch,
      OrbitalResponse* orbital = nullptr,
      DistributedUnrestrictedCCSDResult<T>* restart = nullptr,
      bool checkpoint_layout = false,
      UCCSDAmplitudeStorage storage = UCCSDAmplitudeStorage::kAuto,
      std::size_t width = 0) const;
  UnrestrictedCCSDResult<T> RunWithAmplitudes(
      std::optional<Buffer<T>> restart) const {
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
    options_.Validate();
    reference_.Validate();
    const auto& scf = reference_.SCF();
    const auto& molecule = scf.Molecule();
    const auto owner = molecule.ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    const auto frame = scf.Frame();
    ArrayRequire(
        scf.Channels() == 2 &&
            frame.representation <= AoRepresentation::kSpherical &&
            frame == MakeAOFrame(molecule.View(), frame.representation),
        ArrayErrorCode::kLayout);
    const auto allocator = molecule.GetAllocator();
    BudgetAllocator phase(allocator, owner->AvailableBytes());
    const auto execution = EinsumPolicyFor(execution_);
    const auto rank = scf.Report().rank, n = frame.dimension;
    auto columns =
        GtoAllocate<std::size_t>(phase.GetAllocator(), ArrayMultiply(2, rank));
    std::array<std::span<const std::size_t>, 2> selected;
    std::array<std::size_t, 2> no{}, nv{}, active{};
    std::array<NDArray<const T, 2>, 2> coefficients;
    for (std::size_t spin = 0; spin < 2; ++spin) {
      ValidateCanonicalCorrelatedOrbitals(
          scf, phase.GetAllocator(), owner->AvailableBytes(), execution, spin);
      auto cols = columns.Span().subspan(spin * rank, rank);
      const auto sizes =
          SelectCorrelatedColumns(scf.Occupations(spin), frozen_core_, cols);
      no[spin] = sizes.first;
      nv[spin] = sizes.second;
      active[spin] = ArraySizeAdd(no[spin], nv[spin]);
      selected[spin] = cols.first(active[spin]);
      coefficients[spin] =
          scf.Coefficients(spin).SliceAxis(1, NDArraySlice::Range(0, rank));
    }
    CCSDReport report;
    report.reference_energy = scf.Report().energy;
    report.frozen_core = frozen_core_;
    report.spin_occupied = no;
    report.spin_virtuals = nv;
    report.occupied = ArraySizeAdd(no[0], no[1]);
    report.virtuals = ArraySizeAdd(nv[0], nv[1]);
    const bool fitted = molecule.View().coulomb != nullptr;
    const auto aux = fitted ? molecule.View().coulomb->Rank() : 0;
    const CCSDLayout<T, 2> layout(no, nv, aux && std::same_as<T, double>);
    const auto& shapes = layout.shapes;
    const auto& strides = layout.strides;
    const auto& sources = layout.sources;
    const auto& memory = layout.memory;
    const auto& amplitude_memory = layout.amplitudes;
    std::array<std::array<std::size_t, 4>, 5> amplitude_shapes{};
    std::copy_n(shapes.begin() + 56, amplitude_shapes.size(),
                amplitude_shapes.begin());
    auto amplitudes = InitializeCCSDStorage(amplitude_memory, allocator,
                                            owner->AvailableBytes(), restart);
    const auto count = amplitudes.Size();
    const auto model = reference_.HamiltonianModel();
    const auto scale = model.CoulombScale();
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    if (!count) {
      report.converged = true;
      report.status = SolverStatus::kConverged;
      report.controlled_peak_upper_bound_bytes = phase.Stats().peak_bytes;
      return {scf,
              std::move(amplitudes),
              amplitude_memory,
              amplitude_shapes,
              report,
              scale};
    }
    const AO2MODataVersion revision{scf.Identity(), 1};
    const auto request_for = [&](std::size_t left, std::size_t right) {
      const AO2MOSelection<T> a{frame, revision, coefficients[left],
                                selected[left], left},
          b{frame, revision, coefficients[right], selected[right], right};
      return GeneralAO2MO(a, a, b, b);
    };
    const std::array frames{frame, frame, frame, frame};
    std::size_t mo_count = 0, transform_bytes = 0;
    if (aux) {
      // Reserve the minimum Q plane. ForEachFittedMOBlock sizes the actual
      // panel from the budget remaining after the persistent allocations.
      mo_count = ArraySizeAdd(ArrayMultiply(active[0], active[0]),
                              ArrayMultiply(active[1], active[1]));
    }
    for (std::size_t block = 0; !aux && block < 3; ++block) {
      const auto left = block == 2 ? 1UZ : 0UZ, right = block ? 1UZ : 0UZ;
      mo_count = std::max(
          mo_count, ArrayProduct(std::array{active[left], active[left],
                                            active[right], active[right]}));
      if (fitted) {
        continue;
      }
      transform_bytes = std::max(
          transform_bytes,
          AO2MODenseWorkspace<T>::Query(frames, request_for(left, right))
              .Bytes());
    }
    auto mixing_options = options_.mixing;
    const auto threading =
        ThreadingFor(execution_)
            .ForCurrentTeam(execution_.blas, execution_.max_threads);
    mixing_options.execution = {threading.blas_threads, execution_.blas};
    const NDArraySpace<T, double> space(count);
    const auto mixing_plan =
        DIISWorkspace(space, space, mixing_options, owner->AvailableBytes());
    const auto integral_bytes = ArraySizeAdd(
        ArrayMultiply(mo_count, sizeof(T)),
        ArraySizeAdd(transform_bytes,
                     fitted
                         ? 0
                         : ArrayMultiply(ArrayProduct(std::array{n, n, n, n}),
                                         sizeof(double))));
    const auto fock_bytes = ArrayMultiply(
        ArraySizeAdd(ArrayMultiply(n, rank), ArrayMultiply(rank, rank)),
        sizeof(T));
    const auto preparation_bytes = std::max(integral_bytes, fock_bytes);
    const auto iteration_bytes = ArraySizeAdd(
        ArrayMultiply(count, sizeof(T) + sizeof(double)), mixing_plan.Bytes());
    ArrayRequire(layout.WorkingBytes(preparation_bytes, iteration_bytes) <=
                     owner->AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    auto packed_result = memory.Allocate(phase.GetAllocator());
    if (!packed_result) {
      throw std::bad_alloc();
    }
    auto& packed = packed_result.Value();
    const auto inputs = layout.Inputs(packed.Span(), amplitudes.Span());
    auto residual = GtoAllocate<T>(phase.GetAllocator(), count);
    ArrayRequire(preparation_bytes <= owner->AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    if (aux) {
      const auto mo = [&](auto spin) {
        return AO2MOSelection<T>{frame, revision, coefficients[spin],
                                 selected[spin], spin};
      };
      ForEachFittedMOBlock<false>(
          molecule.View(), std::array{mo(0UZ), mo(1UZ)}, 0, aux, phase,
          execution, nullptr, [&](const auto& slabs, T beta) {
            for (auto slot = 8UZ; slot < 56; ++slot) {
              if (sources[slot] != slot) {
                continue;
              }
              const auto group = (slot - 8) / 16;
              const auto l = group == 2 ? 1UZ : 0UZ, r = group == 0 ? 0UZ : 1UZ;
              const NDArray<T, 4> out(memory.Bind(packed.Span(), slot),
                                      shapes[slot], strides[slot]);
              ContractFittedCCTile<false>(slabs[l], slabs[r], {no[l], no[r]},
                                          (slot - 8) % 16, {}, out, phase,
                                          execution, T(scale), beta);
            }
          });
      for (auto slot = 8UZ; slot < 56; ++slot) {
        for (auto x : memory.Bind(packed.Span(), slot)) {
          ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
        }
      }
    } else {
      auto full = GtoAllocate<T>(phase.GetAllocator(), mo_count);
      const auto external = WithCorrelatedMOERI(
          scf, backend_, execution_, phase.GetAllocator(), execution,
          [&](const auto& transform) {
            for (std::size_t block = 0; block < 3; ++block) {
              const auto left = block == 2 ? 1UZ : 0UZ,
                         right = block ? 1UZ : 0UZ;
              const std::array shape{active[left], active[left], active[right],
                                     active[right]};
              NDArray<T, 4> g(full.Span().first(ArrayProduct(shape)), shape);
              transform(request_for(left, right), g);
              for (std::size_t mask = 0; mask < 16; ++mask) {
                const auto slot = 8 + 16 * block + mask;
                auto destination = memory.Bind(packed.Span(), slot);
                for (std::size_t p = 0; p < destination.size(); ++p) {
                  auto code = p;
                  std::array<std::size_t, 4> at{};
                  for (std::size_t axis = 4; axis-- > 0;) {
                    at[axis] =
                        code % shapes[slot][axis] +
                        ((mask & (1UZ << axis)) ? no[axis < 2 ? left : right]
                                                : 0);
                    code /= shapes[slot][axis];
                  }
                  destination[p] = g.Read(g.Offset(at)) * scale;
                  ArrayRequire(SolverFinite(destination[p]),
                               ArrayErrorCode::kNumeric);
                }
              }
            }
          });
      report.external_payload_bytes = external.first;
      report.unbounded_external |= external.second;
    }
    {
      auto product =
          GtoAllocate<T>(phase.GetAllocator(), ArrayMultiply(n, rank));
      auto full =
          GtoAllocate<T>(phase.GetAllocator(), ArrayMultiply(rank, rank));
      NDArray<T, 2> fc(product.Span(), {n, rank}), f(full.Span(), {rank, rank});
      for (std::size_t spin = 0; spin < 2; ++spin) {
        const auto c = coefficients[spin], adjoint = c.Adjoint();
        ArrayRequire(MatmulWorkspace(scf.Fock(spin), c, fc) == 0 &&
                         MatmulWorkspace(adjoint, fc.AsConst(), f) == 0,
                     ArrayErrorCode::kWorkspace);
        MatmulInto(execution, scf.Fock(spin), c, fc);
        MatmulInto(execution, adjoint, fc.AsConst(), f);
        for (std::size_t mask = 0; mask < 4; ++mask) {
          const auto slot = 4 * spin + mask;
          auto destination = memory.Bind(packed.Span(), slot);
          for (std::size_t i = 0; i < shapes[slot][0]; ++i) {
            for (std::size_t j = 0; j < shapes[slot][1]; ++j) {
              destination[i * shapes[slot][1] + j] =
                  f.At({selected[spin][i + ((mask & 1UZ) ? no[spin] : 0)],
                        selected[spin][j + ((mask & 2UZ) ? no[spin] : 0)]});
              ArrayRequire(SolverFinite(destination[i * shapes[slot][1] + j]),
                           ArrayErrorCode::kNumeric);
            }
          }
        }
      }
    }
    auto candidate = GtoAllocate<T>(phase.GetAllocator(), count);
    auto gaps = GtoAllocate<double>(phase.GetAllocator(), count);
    std::fill(residual.Span().begin(), residual.Span().end(), T{});
    std::fill(gaps.Span().begin(), gaps.Span().end(), 1.);
    const auto outputs = [&]<std::size_t... b>(std::index_sequence<b...>) {
      return std::array{NDArray<T>(
          amplitude_memory.Bind(residual.Span(), b),
          std::span(shapes[56 + b]).first(kUnrestrictedCCSDSlots[56 + b][0]),
          std::span(strides[56 + b])
              .first(kUnrestrictedCCSDSlots[56 + b][0]))...};
    }(std::make_index_sequence<5>{});
    auto history = mixing_plan.Allocate(phase.GetAllocator());
    if (!history) {
      throw std::bad_alloc();
    }
    MixingWorkspace mixing(mixing_plan, space, space, history.Value().Span());
    for (std::size_t spin = 0; spin < 2; ++spin) {
      auto t = amplitude_memory.Bind(amplitudes.Span(), spin);
      auto delta = gaps.Span().subspan(amplitude_memory.offsets[spin],
                                       amplitude_memory.counts[spin]);
      const auto eps = scf.Energies(spin);
      for (std::size_t i = 0; i < no[spin]; ++i) {
        for (std::size_t a = 0; a < nv[spin]; ++a) {
          const auto gap =
              eps[selected[spin][no[spin] + a]] - eps[selected[spin][i]];
          ArrayRequire(std::isfinite(gap) && gap != 0,
                       ArrayErrorCode::kNumeric);
          delta[i * nv[spin] + a] = gap;
          if (!restart) {
            t[i * nv[spin] + a] =
                -inputs[4 * spin + 1].Read(a * no[spin] + i) / gap;
          }
        }
      }
    }
    for (std::size_t block = 0; block < 3; ++block) {
      const auto left = block == 2 ? 1UZ : 0UZ, right = block ? 1UZ : 0UZ;
      const auto shape = shapes[58 + block];
      const NDArray<T, 4> t(amplitude_memory.Bind(amplitudes.Span(), block + 2),
                            shape);
      auto delta = gaps.Span().subspan(amplitude_memory.offsets[block + 2],
                                       amplitude_memory.counts[block + 2]);
      const auto eps_l = scf.Energies(left), eps_r = scf.Energies(right);
      const auto& integral = inputs[8 + 16 * block + 10];
      for (std::size_t i = 0; i < shape[0]; ++i) {
        for (std::size_t j = 0; j < shape[1]; ++j) {
          for (std::size_t a = 0; a < shape[2]; ++a) {
            for (std::size_t b = 0; b < shape[3]; ++b) {
              if (block != 1 && (i == j || a == b)) {
                if (restart) {
                  ArrayRequire(t.At({i, j, a, b}) == T{},
                               ArrayErrorCode::kLayout);
                }
                continue;
              }
              const auto gap = eps_l[selected[left][no[left] + a]] +
                               eps_r[selected[right][no[right] + b]] -
                               eps_l[selected[left][i]] -
                               eps_r[selected[right][j]];
              ArrayRequire(std::isfinite(gap) && gap != 0,
                           ArrayErrorCode::kNumeric);
              const auto at =
                  ((i * shape[1] + j) * shape[2] + a) * shape[3] + b;
              delta[at] = gap;
              if (!restart) {
                const T value = integral.At({i, a, j, b}) -
                                (block == 1 ? T{} : integral.At({i, b, j, a}));
                t.At({i, j, a, b}) = -ArrayConjugate(value) / gap;
              }
            }
          }
        }
      }
    }
    WithUnrestrictedCCSDContractions(
        phase, inputs, outputs, execution, [&](auto&& evaluate) {
          const auto allocations = phase.Stats().allocations;
          CCSDIterateInto<T>(
              amplitudes.Span(), residual.Span(), candidate.Span(), gaps.Span(),
              options_, mixing_options, mixing, report, [&] {
                const auto energy = evaluate();
                for (std::size_t block : {2UZ, 4UZ}) {
                  const auto shape = shapes[56 + block];
                  const NDArray<T, 4> r(
                      amplitude_memory.Bind(residual.Span(), block), shape);
                  for (std::size_t i = 0; i < shape[0]; ++i) {
                    for (std::size_t j = 0; j < shape[1]; ++j) {
                      for (std::size_t a = 0; a < shape[2]; ++a) {
                        for (std::size_t b = 0; b < shape[3]; ++b) {
                          if (i == j || a == b) {
                            r.At({i, j, a, b}) = T{};
                          }
                        }
                      }
                    }
                  }
                }
                return energy;
              });
          report.hot_controlled_allocations =
              phase.Stats().allocations - allocations;
        });
    ArrayRequire(report.hot_controlled_allocations == 0,
                 ArrayErrorCode::kWorkspace);
    report.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(phase.Stats().peak_bytes, amplitudes.Bytes());
    return {
        scf,  std::move(amplitudes), amplitude_memory, amplitude_shapes, report,
        scale};
  }

  Reference reference_;
  std::size_t frozen_core_ = 0;
#ifdef AUTOQC_GTO_BACKEND
  GtoBackend backend_ = kGtoBackend;
#else
  GtoBackend backend_ = GtoBackend::kMd;
#endif
  ExecutionPolicy execution_;
  CCSDOptions options_;
};

template <LapackScalar T>
class RestrictedOpenShellCCSDResult {
 public:
  RestrictedOpenShellCCSDResult(const RestrictedOpenShellCCSDResult&) = delete;
  RestrictedOpenShellCCSDResult& operator=(
      const RestrictedOpenShellCCSDResult&) = delete;
  RestrictedOpenShellCCSDResult(RestrictedOpenShellCCSDResult&&) = default;
  RestrictedOpenShellCCSDResult& operator=(RestrictedOpenShellCCSDResult&&) =
      delete;
  ~RestrictedOpenShellCCSDResult() = default;
  T CorrelationEnergy() const {
    if constexpr (std::is_arithmetic_v<T>) {
      return report_.correlation_energy;
    } else {
      return {report_.correlation_energy, report_.imaginary_energy};
    }
  }
  T TotalEnergy() const {
    return T(report_.reference_energy) + CorrelationEnergy();
  }
  bool Converged() const {
    return report_.converged;
  }
  const CCSDReport& Report() const {
    return report_;
  }
  std::array<std::size_t, 3> Domains() const {
    return domains_;
  }
  std::size_t MajoritySpin() const {
    return majority_;
  }
  const SCFResult<T>& Reference() const& {
    return reference_;
  }
  const SCFResult<T>& Reference() const&& = delete;
  std::span<const std::size_t> Columns() const& {
    return columns_.Span().first(domains_[0] + domains_[1] + domains_[2]);
  }
  std::span<const std::size_t> Columns() const&& = delete;
  NDArray<const T> Amplitudes(PSACCSDTensor tensor) const& {
    const auto block = as<std::size_t>(tensor),
               rank = PSACCSDStorageRank(tensor);
    return {amplitudes_.Span().subspan(memory_.offsets[block],
                                       memory_.counts[block]),
            std::span(shapes_[block]).first(rank),
            std::span(strides_[block]).first(rank)};
  }
  NDArray<const T> Amplitudes(PSACCSDTensor) const&& = delete;

 private:
  template <class>
  friend class RestrictedOpenShellCCSDMethod;
  RestrictedOpenShellCCSDResult(
      SCFResult<T> reference, Buffer<std::size_t> columns, Buffer<T> amplitudes,
      TensorMemoryPlan<T, 9> memory, std::array<std::size_t, 3> domains,
      std::size_t majority, CCSDReport report, double coulomb_scale)
      : reference_(std::move(reference)),
        columns_(std::move(columns)),
        amplitudes_(std::move(amplitudes)),
        memory_(memory),
        domains_(domains),
        shapes_(PSACCSDStorageShapes(domains[0], domains[1], domains[2])),
        majority_(majority),
        report_(report),
        coulomb_scale_(coulomb_scale) {
    for (std::size_t b = 0; b < 9; ++b) {
      const auto rank = PSACCSDStorageRank(as<PSACCSDTensor>(b));
      ContiguousStrides(std::span(shapes_[b]).first(rank),
                        std::span(strides_[b]).first(rank));
    }
  }
  // Numeric buffers and the ordered space mapping die before their Mole lease.
  SCFResult<T> reference_;
  Buffer<std::size_t> columns_;
  Buffer<T> amplitudes_;
  TensorMemoryPlan<T, 9> memory_;
  std::array<std::size_t, 3> domains_;
  std::array<std::array<std::size_t, 4>, 9> shapes_;
  std::array<std::array<std::ptrdiff_t, 4>, 9> strides_{};
  std::size_t majority_;
  CCSDReport report_;
  double coulomb_scale_;
};

template <LapackScalar T>
class DistributedRestrictedOpenShellCCSDResult;

template <LapackScalar T>
static void PreparePSACCSDProjectedFock(
    const SCFResult<T>& scf, std::span<const std::size_t> columns,
    std::size_t majority, const std::array<NDArray<T, 2>, 2>& output,
    std::span<T> workspace, const EinsumExecutionPolicy& execution) {
  const auto n = scf.Frame().dimension, rank = scf.Report().rank;
  const auto c = scf.Coefficients().SliceAxis(1, NDArraySlice::Range(0, rank));
  const auto cb =
      scf.Coefficients(1).SliceAxis(1, NDArraySlice::Range(0, rank));
  for (std::size_t mu = 0; mu < n; ++mu) {
    for (std::size_t p = 0; p < rank; ++p) {
      ArrayRequire(SolverFinite(c.At({mu, p})) &&
                       std::abs(c.At({mu, p}) - cb.At({mu, p})) <= 1e-12,
                   ArrayErrorCode::kLayout);
    }
  }
  const auto slice = ArrayMultiply(n, rank);
  NDArray<T, 2> fc(workspace.first(slice), {n, rank}),
      f(workspace.subspan(slice), {rank, rank});
  ArrayRequire(MatmulWorkspace(scf.Overlap(), c, fc) == 0 &&
                   MatmulWorkspace(c.Adjoint(), fc.AsConst(), f) == 0,
               ArrayErrorCode::kWorkspace);
  MatmulInto(execution, scf.Overlap(), c, fc);
  MatmulInto(execution, c.Adjoint(), fc.AsConst(), f);
  for (std::size_t p = 0; p < rank; ++p) {
    for (std::size_t q = 0; q < rank; ++q) {
      ArrayRequire(std::abs(f.At({p, q}) - T(p == q ? 1 : 0)) <= 1e-8,
                   ArrayErrorCode::kNumeric);
    }
  }
  for (std::size_t spin = 0; spin < output.size(); ++spin) {
    ArrayRequire(MatmulWorkspace(scf.Fock(spin ^ majority), c, fc) == 0,
                 ArrayErrorCode::kWorkspace);
    MatmulInto(execution, scf.Fock(spin ^ majority), c, fc);
    MatmulInto(execution, c.Adjoint(), fc.AsConst(), f);
    for (std::size_t p = 0; p < rank; ++p) {
      for (std::size_t q = 0; q < rank; ++q) {
        const auto value = f.At({p, q});
        ArrayRequire(SolverFinite(value) &&
                         std::abs(value - ArrayConjugate(f.At({q, p}))) <=
                             1e-10 * (1 + std::abs(value)),
                     ArrayErrorCode::kNumeric);
      }
    }
    for (std::size_t p = 0; p < columns.size(); ++p) {
      for (std::size_t q = 0; q < columns.size(); ++q) {
        output[spin].At({p, q}) = f.At({columns[p], columns[q]});
      }
    }
  }
}

// PSA-T[1]R[1]-biorthogonal-v1: shared C, restricted cluster and its own dual.
// The native spin-block polynomial kernels are only its numerical lowering.
template <class Reference>
class RestrictedOpenShellCCSDMethod {
 public:
  using T = Reference::Scalar;
  using MethodType = Method<
      typename Reference::HamiltonianType,
      CorrelatedWaveFunction<typename Reference::WaveFunctionType, CCSpec<2>>>;
  explicit RestrictedOpenShellCCSDMethod(Reference reference)
      : reference_(std::move(reference)) {
    static_assert(
        std::same_as<typename Reference::WaveFunctionType, RohfWaveFunction>);
  }
  RestrictedOpenShellCCSDMethod WithFrozenCore(std::size_t count) const {
    auto copy = *this;
    copy.frozen_core_ = count;
    return copy;
  }
  RestrictedOpenShellCCSDMethod WithBackend(GtoBackend backend) const {
    auto copy = *this;
    copy.backend_ = backend;
    return copy;
  }
  RestrictedOpenShellCCSDMethod WithOptions(CCSDOptions options) const {
    options.Validate();
    auto copy = *this;
    copy.options_ = options;
    return copy;
  }
  RestrictedOpenShellCCSDMethod WithExecution(ExecutionPolicy execution) const {
    (void)ThreadingFor(execution);
    auto copy = *this;
    copy.execution_ = execution;
    return copy;
  }
  const Reference& ReferenceState() const& {
    return reference_;
  }
  const Reference& ReferenceState() const&& = delete;
  std::size_t FrozenCore() const {
    return frozen_core_;
  }
  GtoBackend Backend() const {
    return backend_;
  }
  ExecutionPolicy Execution() const {
    return execution_;
  }
  const CCSDOptions& Options() const& {
    return options_;
  }
  const CCSDOptions& Options() const&& = delete;
  RestrictedOpenShellCCSDResult<T> Run() const {
    return RunWithAmplitudes(std::nullopt);
  }
  // Include cc/distributed_rocc.hpp for owner-local ROHF/PSA execution.
  DistributedRestrictedOpenShellCCSDResult<T> Run(
      ExecutionContext& context) const;
  std::pair<DistributedRestrictedOpenShellCCSDResult<T>, double>
  RunWithOrbitalDerivative(ExecutionContext& context, std::size_t p,
                           std::size_t q, T direction,
                           const LinearSolverOptions& solver = {}) const;
  DistributedRestrictedOpenShellCCSDResult<T> RunWithOrbitalGradientInto(
      ExecutionContext& context, NDArray<T, 2> gradient,
      const LinearSolverOptions& solver = {}) const;
  DistributedRestrictedOpenShellCCSDResult<T> RunWithOrbitalGradientInto(
      ExecutionContext& context, std::span<const T> coordinates,
      NDArray<T, 1> gradient, const LinearSolverOptions& solver = {}) const;
#if defined(AUTOQC_USE_HDF5)
  DistributedRestrictedOpenShellCCSDResult<T> Run(
      ScratchSession& scratch) const;
  std::pair<DistributedRestrictedOpenShellCCSDResult<T>, double>
  RunWithOrbitalDerivative(ScratchSession& scratch, std::size_t p,
                           std::size_t q, T direction,
                           const LinearSolverOptions& solver = {}) const;
  DistributedRestrictedOpenShellCCSDResult<T> RunWithOrbitalGradientInto(
      ScratchSession& scratch, NDArray<T, 2> gradient,
      const LinearSolverOptions& solver = {}) const;
  DistributedRestrictedOpenShellCCSDResult<T> RunWithOrbitalGradientInto(
      ScratchSession& scratch, std::span<const T> coordinates,
      NDArray<T, 1> gradient, const LinearSolverOptions& solver = {}) const;
  ScratchPath SaveCheckpoint(
      ScratchSession& session,
      const DistributedRestrictedOpenShellCCSDResult<T>& result,
      std::string_view name = "roccsd-mpi.chk",
      std::uint64_t generation = 1) const;
  DistributedRestrictedOpenShellCCSDResult<T> RunCollectiveFromCheckpoint(
      ExecutionContext& context, std::string_view path,
      std::uint64_t generation = 0, ScratchSession* scratch = nullptr) const;
  ScratchPath SaveCheckpoint(ScratchSession& session,
                             const RestrictedOpenShellCCSDResult<T>& result,
                             std::string_view name = "roccsd.chk",
                             std::uint64_t generation = 1) const;
  RestrictedOpenShellCCSDResult<T> RunFromCheckpoint(
      ExecutionContext& context, std::string_view path,
      std::uint64_t generation = 0) const;
#endif

 private:
  template <class, CCSinglesPolicy, class>
  friend class OOCCSDMethod;
  struct OrbitalDirection {
    std::size_t p, q;
    T direction;
    LinearSolverOptions solver;
    double value = 0.;
    std::optional<NDArray<T, 2>> gradient;
    std::span<const T> coordinates{};
    std::optional<NDArray<T, 1>> chart_gradient = std::nullopt;
    const NDArray<T, 2>* coefficients = nullptr;
    const DistributedRestrictedOpenShellCCSDResult<T>* seed = nullptr;
    double max_root_step = 0.;
    SolverReport adjoint{};
    bool root_rejected = false;
  };
  DistributedRestrictedOpenShellCCSDResult<T> RunCollective(
      ExecutionContext& context, ScratchSession* scratch,
      DistributedRestrictedOpenShellCCSDResult<T>* restart = nullptr,
      OrbitalDirection* orbital = nullptr) const;
  RestrictedOpenShellCCSDResult<T> RunWithAmplitudes(
      std::optional<Buffer<T>> restart) const {
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
    options_.Validate();
    reference_.Validate();
    const auto& scf = reference_.SCF();
    const auto& molecule = scf.Molecule();
    const auto owner = molecule.ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    const auto frame = scf.Frame();
    ArrayRequire(
        scf.Channels() == 2 &&
            frame.representation <= AoRepresentation::kSpherical &&
            frame == MakeAOFrame(molecule.View(), frame.representation),
        ArrayErrorCode::kLayout);
    const auto allocator = molecule.GetAllocator();
    const auto rank = scf.Report().rank, n = frame.dimension;
    ArrayRequire(
        ArrayMultiply(rank, sizeof(std::size_t)) <= owner->AvailableBytes(),
        ArrayErrorCode::kWorkspace);
    auto columns = GtoAllocate<std::size_t>(allocator, rank);
    const auto [domains, majority] = SelectPSACCSDColumns(
        scf.Occupations(0), scf.Occupations(1), frozen_core_, columns.Span());
    const auto [d, o, v] = domains;
    const auto m = ArraySizeAdd(ArraySizeAdd(d, o), v);
    const std::array<std::size_t, 2> no{d + o, d}, nv{v, o + v};
    const auto compact_shapes = PSACCSDStorageShapes(d, o, v);
    std::array<std::array<std::ptrdiff_t, 4>, 9> compact_strides{};
    TensorMemoryPlan<T, 9> compact;
    for (std::size_t b = 0; b < 9; ++b) {
      const auto arity = PSACCSDStorageRank(as<PSACCSDTensor>(b));
      const auto shape = std::span(compact_shapes[b]).first(arity);
      compact.Add(shape);
      ContiguousStrides(shape, std::span(compact_strides[b]).first(arity));
    }
    auto amplitudes = InitializeCCSDStorage(compact, allocator,
                                            owner->AvailableBytes(), restart);
    const auto model = reference_.HamiltonianModel();
    const auto scale = model.CoulombScale();
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    CCSDReport report;
    report.reference_energy = scf.Report().energy;
    report.frozen_core = frozen_core_;
    report.spin_occupied[majority] = no[0];
    report.spin_occupied[1 - majority] = no[1];
    report.spin_virtuals[majority] = nv[0];
    report.spin_virtuals[1 - majority] = nv[1];
    report.occupied = no[0] + no[1];
    report.virtuals = nv[0] + nv[1];
    if (compact.elements == 0) {
      report.converged = true;
      report.status = SolverStatus::kConverged;
      report.controlled_peak_upper_bound_bytes =
          ArraySizeAdd(amplitudes.Bytes(), columns.Bytes());
      return {scf,
              std::move(columns),
              std::move(amplitudes),
              compact,
              domains,
              majority,
              report,
              scale};
    }
    BudgetAllocator phase(allocator, owner->AvailableBytes());
    const auto execution = EinsumPolicyFor(execution_);
    const auto c =
        scf.Coefficients().SliceAxis(1, NDArraySlice::Range(0, rank));
    const auto fock_count = ArrayMultiply(2, ArrayMultiply(m, m));
    const auto work =
        ArraySizeAdd(ArrayMultiply(n, rank), ArrayMultiply(rank, rank));
    ArrayRequire(ArrayMultiply(ArraySizeAdd(fock_count, work), sizeof(T)) <=
                     owner->AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    auto focks = GtoAllocate<T>(phase.GetAllocator(), fock_count);
    const auto fock = [&](std::size_t spin) {
      return NDArray<T, 2>(focks.Span().subspan(spin * m * m, m * m), {m, m});
    };
    {
      auto workspace = GtoAllocate<T>(phase.GetAllocator(), work);
      PreparePSACCSDProjectedFock(scf, columns.Span().first(m), majority,
                                  {fock(0), fock(1)}, workspace.Span(),
                                  execution);
    }
    const AO2MOSelection<T> selection{
        frame, {scf.Identity(), 1}, c, columns.Span().first(m), 0};
    const auto request =
        GeneralAO2MO(selection, selection, selection, selection);
    const std::array frames{frame, frame, frame, frame};
    const auto g_count = ArrayProduct(std::array{m, m, m, m});
    const auto transform_bytes =
        molecule.View().coulomb
            ? 0
            : ArraySizeAdd(
                  AO2MODenseWorkspace<T>::Query(frames, request).Bytes(),
                  ArrayMultiply(ArrayProduct(std::array{n, n, n, n}),
                                sizeof(double)));
    ArrayRequire(ArraySizeAdd(ArrayMultiply(g_count, sizeof(T)),
                              transform_bytes) <= owner->AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    auto eri = GtoAllocate<T>(phase.GetAllocator(), g_count);
    const NDArray<T, 4> g(eri.Span(), {m, m, m, m});
    const auto external = WithCorrelatedMOERI(
        scf, backend_, execution_, phase.GetAllocator(), execution,
        [&](const auto& transform) { transform(request, g); });
    for (auto& value : eri.Span()) {
      value *= scale;
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    }
    report.external_payload_bytes = external.first;
    report.unbounded_external |= external.second;
    std::array<std::array<std::size_t, 4>, 61> shapes{};
    std::array<std::array<std::ptrdiff_t, 4>, 61> strides{};
    std::array<std::size_t, 61> origins{};
    TensorMemoryPlan<T, 5> native;
    for (std::size_t slot = 0; slot < 61; ++slot) {
      const auto [arity, virtual_mask, spin_mask] =
          kUnrestrictedCCSDSlots[slot];
      shapes[slot] = CCSDShape(slot, no, nv);
      for (std::size_t axis = 0; axis < arity; ++axis) {
        const auto spin = (spin_mask >> axis) & 1UZ;
        if (slot < 56) {
          strides[slot][axis] =
              slot < 8 ? fock(0).strides()[axis] : g.strides()[axis];
          if (virtual_mask & (1UZ << axis)) {
            origins[slot] = ArraySizeAdd(
                origins[slot],
                ArrayMultiply(no[spin], as<std::size_t>(strides[slot][axis])));
          }
        }
      }
      const auto shape = std::span(shapes[slot]).first(arity);
      if (slot >= 56) {
        native.Add(shape);
        ContiguousStrides(shape, std::span(strides[slot]).first(arity));
      }
      if (ArrayProduct(shape) == 0) {
        origins[slot] = 0;
      }
    }
    const auto count = compact.elements;
    auto mixing_options = options_.mixing;
    const auto threading =
        ThreadingFor(execution_)
            .ForCurrentTeam(execution_.blas, execution_.max_threads);
    mixing_options.execution = {threading.blas_threads, execution_.blas};
    const NDArraySpace<T, double> space(count);
    const auto mixing_plan =
        DIISWorkspace(space, space, mixing_options, owner->AvailableBytes());
    auto needed =
        ArraySizeAdd(ArrayMultiply(2, native.Bytes()),
                     ArrayMultiply(count, 2 * sizeof(T) + sizeof(double)));
    needed = ArraySizeAdd(needed, mixing_plan.Bytes());
    ArrayRequire(needed <= owner->AvailableBytes(), ArrayErrorCode::kWorkspace);
    auto nt_result = native.Allocate(phase.GetAllocator()),
         nr_result = native.Allocate(phase.GetAllocator());
    if (!nt_result || !nr_result) {
      throw std::bad_alloc();
    }
    auto& nt = nt_result.Value();
    auto& nr = nr_result.Value();
    std::fill(nr.Span().begin(), nr.Span().end(), T{});
    auto residual = GtoAllocate<T>(phase.GetAllocator(), count);
    auto candidate = GtoAllocate<T>(phase.GetAllocator(), count);
    auto gaps = GtoAllocate<double>(phase.GetAllocator(), count);
    std::fill(residual.Span().begin(), residual.Span().end(), T{});
    std::fill(gaps.Span().begin(), gaps.Span().end(), 1.);
    const auto compact_views = [&](std::span<T> storage) {
      return [&]<std::size_t... b>(std::index_sequence<b...>) {
        return std::array{NDArray<T>(
            compact.Bind(storage, b),
            std::span(compact_shapes[b])
                .first(PSACCSDStorageRank(as<PSACCSDTensor>(b))),
            std::span(compact_strides[b])
                .first(PSACCSDStorageRank(as<PSACCSDTensor>(b))))...};
      }(std::make_index_sequence<9>{});
    };
    const auto compact_t = compact_views(amplitudes.Span()),
               compact_r = compact_views(residual.Span());
    const auto native_views = [&](std::span<T> storage) {
      return [&]<std::size_t... b>(std::index_sequence<b...>) {
        return std::array{
            NDArray<T>(native.Bind(storage, b),
                       std::span(shapes[56 + b]).first(b < 2 ? 2 : 4),
                       std::span(strides[56 + b]).first(b < 2 ? 2 : 4))...};
      }(std::make_index_sequence<5>{});
    };
    const auto native_t = native_views(nt.Span()),
               native_r = native_views(nr.Span());
    const auto compact_in = [&]<std::size_t... b>(std::index_sequence<b...>) {
      return std::array{compact_t[b].AsConst()...};
    }(std::make_index_sequence<9>{});
    const auto native_in = [&]<std::size_t... b>(std::index_sequence<b...>) {
      return std::array{native_r[b].AsConst()...};
    }(std::make_index_sequence<5>{});
    const auto inputs = [&]<std::size_t... b>(std::index_sequence<b...>) {
      const auto storage = [&](std::size_t slot) -> std::span<const T> {
        return slot < 8    ? fock(slot / 4).Storage()
               : slot < 56 ? eri.Span()
                           : native.Bind(nt.Span(), slot - 56);
      };
      return std::array{NDArray<const T>(
          storage(b), std::span(shapes[b]).first(kUnrestrictedCCSDSlots[b][0]),
          std::span(strides[b]).first(kUnrestrictedCCSDSlots[b][0]),
          origins[b])...};
    }(std::make_index_sequence<61>{});
    std::array<T, 1> energy{};
    const NDArray<T, 0> eout(energy, {});
    const UnrestrictedCCSDEnergyPlan<T> ep(phase.GetAllocator(), inputs,
                                           eout.AsDynamic(),
                                           owner->AvailableBytes(), execution);
    const UnrestrictedCCSDSinglesAlphaPlan<T> sa(
        phase.GetAllocator(), inputs, native_r[0], owner->AvailableBytes(),
        execution);
    const UnrestrictedCCSDSinglesBetaPlan<T> sb(
        phase.GetAllocator(), inputs, native_r[1], owner->AvailableBytes(),
        execution);
    const UnrestrictedCCSDDoublesAAPlan<T> daa(
        phase.GetAllocator(), inputs, native_r[2], owner->AvailableBytes(),
        execution);
    const UnrestrictedCCSDDoublesABPlan<T> dab(
        phase.GetAllocator(), inputs, native_r[3], owner->AvailableBytes(),
        execution);
    const UnrestrictedCCSDDoublesBBPlan<T> dbb(
        phase.GetAllocator(), inputs, native_r[4], owner->AvailableBytes(),
        execution);
    auto workspace = GtoAllocate<T>(
        phase.GetAllocator(),
        std::max({ep.WorkspaceElements(), sa.WorkspaceElements(),
                  sb.WorkspaceElements(), daa.WorkspaceElements(),
                  dab.WorkspaceElements(), dbb.WorkspaceElements()}));
    auto history = mixing_plan.Allocate(phase.GetAllocator());
    if (!history) {
      throw std::bad_alloc();
    }
    MixingWorkspace mixing(mixing_plan, space, space, history.Value().Span());
    // A diagonal preconditioner only; all noncanonical F terms stay in E/R.
    const auto eps = [&](std::size_t p) {
      return .5 * std::real(fock(0).At({p, p}) + fock(1).At({p, p}));
    };
    for (std::size_t b = 0; b < 9; ++b) {
      for (std::size_t p = 0; p < compact.counts[b]; ++p) {
        const auto& shape = compact_shapes[b];
        std::array<std::size_t, 4> at{};
        auto code = p;
        const auto arity = PSACCSDStorageRank(as<PSACCSDTensor>(b));
        for (std::size_t axis = arity; axis-- > 0;) {
          at[axis] = code % shape[axis];
          code /= shape[axis];
        }
        const auto gap = PSACCSDCoordinateGap(domains, b, at, eps);
        ArrayRequire(std::isfinite(gap) && gap != 0, ArrayErrorCode::kNumeric);
        gaps.Span()[compact.offsets[b] + p] = gap;
      }
    }
    const auto allocations = phase.Stats().allocations;
    CCSDIterateInto<T>(amplitudes.Span(), residual.Span(), candidate.Span(),
                       gaps.Span(), options_, mixing_options, mixing, report,
                       [&] {
                         ExpandPSACCSDInto(compact_in, native_t);
                         ep.Execute(inputs, eout.AsDynamic(), workspace.Span());
                         sa.Execute(inputs, native_r[0], workspace.Span());
                         sb.Execute(inputs, native_r[1], workspace.Span());
                         daa.Execute(inputs, native_r[2], workspace.Span());
                         dab.Execute(inputs, native_r[3], workspace.Span());
                         dbb.Execute(inputs, native_r[4], workspace.Span());
                         ProjectPSACCSDInto(native_in, compact_r);
                         return energy[0];
                       });
    report.hot_controlled_allocations = phase.Stats().allocations - allocations;
    ArrayRequire(report.hot_controlled_allocations == 0,
                 ArrayErrorCode::kWorkspace);
    report.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(phase.Stats().peak_bytes,
                     ArraySizeAdd(amplitudes.Bytes(), columns.Bytes()));
    return {scf,
            std::move(columns),
            std::move(amplitudes),
            compact,
            domains,
            majority,
            report,
            scale};
  }

  Reference reference_;
  std::size_t frozen_core_ = 0;
#ifdef AUTOQC_GTO_BACKEND
  GtoBackend backend_ = kGtoBackend;
#else
  GtoBackend backend_ = GtoBackend::kMd;
#endif
  ExecutionPolicy execution_;
  CCSDOptions options_;
};

template <class H, class Model, LapackScalar T>
struct MethodBindingTraits<
    H, CorrelatedWaveFunction<RohfWaveFunction, CCSpec<2>>, NoSymmetry,
    const CorrelatedReference<RohfWaveFunction, Model, T>> {
  static constexpr bool kValid =
      std::same_as<std::remove_cv_t<H>,
                   std::remove_cv_t<typename Model::HamiltonianType>>;
  static auto Bind(
      const H& h,
      const CorrelatedReference<RohfWaveFunction, Model, T>& reference) {
    const auto model = reference.HamiltonianModel();
    ArrayRequire(
        std::addressof(h) == std::addressof(model.HamiltonianDefinition()),
        ArrayErrorCode::kLayout);
    return RestrictedOpenShellCCSDMethod(reference);
  }
};
template <class H, class Model, LapackScalar T>
struct MethodBindingTraits<
    H, CorrelatedWaveFunction<RohfWaveFunction, CCSpec<2>>, NoSymmetry,
    CorrelatedReference<RohfWaveFunction, Model, T>>
    : MethodBindingTraits<
          H, CorrelatedWaveFunction<RohfWaveFunction, CCSpec<2>>, NoSymmetry,
          const CorrelatedReference<RohfWaveFunction, Model, T>> {};

template <class H, class Model, LapackScalar T>
struct MethodBindingTraits<
    H, CorrelatedWaveFunction<RhfWaveFunction, CCSpec<2>>, NoSymmetry,
    const CorrelatedReference<RhfWaveFunction, Model, T>> {
  static constexpr bool kValid =
      std::same_as<std::remove_cv_t<H>,
                   std::remove_cv_t<typename Model::HamiltonianType>>;
  static auto Bind(
      const H& h,
      const CorrelatedReference<RhfWaveFunction, Model, T>& reference) {
    const auto model = reference.HamiltonianModel();
    ArrayRequire(
        std::addressof(h) == std::addressof(model.HamiltonianDefinition()),
        ArrayErrorCode::kLayout);
    return CCSDMethod(reference);
  }
};
template <class H, class Model, LapackScalar T>
struct MethodBindingTraits<
    H, CorrelatedWaveFunction<RhfWaveFunction, CCSpec<2>>, NoSymmetry,
    CorrelatedReference<RhfWaveFunction, Model, T>>
    : MethodBindingTraits<
          H, CorrelatedWaveFunction<RhfWaveFunction, CCSpec<2>>, NoSymmetry,
          const CorrelatedReference<RhfWaveFunction, Model, T>> {};

template <class H, class Model, LapackScalar T>
struct MethodBindingTraits<
    H, CorrelatedWaveFunction<GhfWaveFunction, CCSpec<2>>, NoSymmetry,
    const CorrelatedReference<GhfWaveFunction, Model, T>> {
  static constexpr bool kValid =
      std::same_as<std::remove_cv_t<H>,
                   std::remove_cv_t<typename Model::HamiltonianType>>;
  static auto Bind(
      const H& h,
      const CorrelatedReference<GhfWaveFunction, Model, T>& reference) {
    const auto model = reference.HamiltonianModel();
    ArrayRequire(
        std::addressof(h) == std::addressof(model.HamiltonianDefinition()),
        ArrayErrorCode::kLayout);
    return CCSDMethod(reference);
  }
};
template <class H, class Model, LapackScalar T>
struct MethodBindingTraits<
    H, CorrelatedWaveFunction<GhfWaveFunction, CCSpec<2>>, NoSymmetry,
    CorrelatedReference<GhfWaveFunction, Model, T>>
    : MethodBindingTraits<
          H, CorrelatedWaveFunction<GhfWaveFunction, CCSpec<2>>, NoSymmetry,
          const CorrelatedReference<GhfWaveFunction, Model, T>> {};

template <class H, class Model, LapackScalar T>
struct MethodBindingTraits<
    H, CorrelatedWaveFunction<UhfWaveFunction, CCSpec<2>>, NoSymmetry,
    const CorrelatedReference<UhfWaveFunction, Model, T>> {
  static constexpr bool kValid =
      std::same_as<std::remove_cv_t<H>,
                   std::remove_cv_t<typename Model::HamiltonianType>>;
  static auto Bind(
      const H& h,
      const CorrelatedReference<UhfWaveFunction, Model, T>& reference) {
    const auto model = reference.HamiltonianModel();
    ArrayRequire(
        std::addressof(h) == std::addressof(model.HamiltonianDefinition()),
        ArrayErrorCode::kLayout);
    return UnrestrictedCCSDMethod(reference);
  }
};
template <class H, class Model, LapackScalar T>
struct MethodBindingTraits<
    H, CorrelatedWaveFunction<UhfWaveFunction, CCSpec<2>>, NoSymmetry,
    CorrelatedReference<UhfWaveFunction, Model, T>>
    : MethodBindingTraits<
          H, CorrelatedWaveFunction<UhfWaveFunction, CCSpec<2>>, NoSymmetry,
          const CorrelatedReference<UhfWaveFunction, Model, T>> {};

template <std::size_t rank, class Reference>
  requires MethodBindingTraits<
      std::remove_cv_t<typename Reference::HamiltonianType>,
      CorrelatedWaveFunction<typename Reference::WaveFunctionType,
                             CCSpec<rank>>,
      NoSymmetry, const Reference>::kValid
auto CC(const Reference& reference) {
  const auto model = reference.HamiltonianModel();
  using H = std::remove_cv_t<typename Reference::HamiltonianType>;
  using W = CorrelatedWaveFunction<typename Reference::WaveFunctionType,
                                   CCSpec<rank>>;
  return Method<const H, W>::Bind(model.HamiltonianDefinition(), reference);
}
template <std::size_t rank, class Reference>
  requires(std::same_as<typename Reference::WaveFunctionType,
                        RhfWaveFunction> ||
           std::same_as<typename Reference::WaveFunctionType,
                        RohfWaveFunction>) &&
          requires(const Reference& reference) { CC<rank>(reference); }
auto RCC(const Reference& reference) {
  return CC<rank>(reference);
}
template <class Reference>
  requires requires(const Reference& reference) { CC<2>(reference); }
auto CCSD(const Reference& reference) {
  return CC<2>(reference);
}
template <class Reference>
  requires requires(const Reference& reference) { RCC<2>(reference); }
auto RCCSD(const Reference& reference) {
  return RCC<2>(reference);
}

template <std::size_t rank, class Reference>
  requires std::same_as<typename Reference::WaveFunctionType,
                        GhfWaveFunction> &&
           requires(const Reference& reference) { CC<rank>(reference); }
auto GCC(const Reference& reference) {
  return CC<rank>(reference);
}
template <class Reference>
  requires requires(const Reference& reference) { GCC<2>(reference); }
auto GCCSD(const Reference& reference) {
  return GCC<2>(reference);
}

template <std::size_t rank, class Reference>
  requires std::same_as<typename Reference::WaveFunctionType,
                        UhfWaveFunction> &&
           requires(const Reference& reference) { CC<rank>(reference); }
auto UCC(const Reference& reference) {
  return CC<rank>(reference);
}
template <class Reference>
  requires requires(const Reference& reference) { UCC<2>(reference); }
auto UCCSD(const Reference& reference) {
  return UCC<2>(reference);
}

}  // namespace autoqc
#endif  // AUTOQC_CC_CC_HPP
