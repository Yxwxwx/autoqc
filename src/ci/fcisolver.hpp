#ifndef AUTOQC_CI_FCISOLVER_HPP
#define AUTOQC_CI_FCISOLVER_HPP

#include <algorithm>
#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ci/abelian_space.hpp"
#include "ci/binsim.hpp"
#include "ci/csf_sigma.hpp"
#include "ci/double_group_space.hpp"
#include "ci/integrals.hpp"
#include "ci/sigma.hpp"
#include "ci/space.hpp"
#include "ci/spatial_space.hpp"
#include "ci/stp_sigma.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "utils/cast.hpp"
#include "utils/eigensolver.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "wavefunction.hpp"

namespace autoqc {

struct CILocalBackend {
  const Mole& molecule;
  // Upper bound for new CI allocations after reserving external
  // input/workspace.
  std::size_t memory_limit = kMaxAllocation;
  // Particle sector for an explicit attachment/ionization in the same
  // immutable spinor Hamiltonian and reference projector.
  std::optional<std::size_t> fixed_projector_electrons = std::nullopt;

  std::size_t AvailableBytes(ExecutionContext* context = nullptr) const {
    std::size_t limit = 0;
    const auto admit = [&] {
      const auto owner = molecule.ResourceOwner();
      ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
      limit = std::min(owner->AvailableBytes(context ? context->MemoryLimit()
                                                     : kMaxAllocation),
                       memory_limit);
    };
    if (context && context->Size() > 1) {
      context->Validate(admit);
    } else {
      admit();
    }
    return limit;
  }
};

constexpr double CISTPSeedElement(std::size_t row, std::size_t column) {
  auto bits = (as<std::uint64_t>(row) + 1) * 0x9e3779b97f4a7c15ULL + column;
  bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
  bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
  bits ^= bits >> 31;
  return as<double>(bits >> 11) * 0x1p-53 - .5;
}

// The callback borrows the prepared sector and its owner-distributed Ritz bank.
// The bank may be read for state or transition densities inside the callback.
// A custom seed writes the owner-local slice of the initial bank.
template <bool direct = false, class Operator, class Use,
          class Seed = std::nullptr_t>
bool TryWithCISTPEigenstates(Operator& op, const CILocalBackend& resources,
                             ExecutionContext& context,
                             const EigenSolverOptions& options, Use&& use,
                             Seed&& seed = nullptr) {
  const auto roots = options.nroots;
  context.MatchWords(std::array<std::uint64_t, 1>{roots});
  const auto& space = op.DistributedSpace();
  context.Require(&space.Context() == &context, ArrayErrorCode::kLayout);
  const auto allocator = resources.molecule.GetAllocator();
  const auto limit = resources.AvailableBytes(&context);
  const auto bank_bytes = space.BankRequirements(roots).TotalBytes();
  using Space = std::remove_cvref_t<decltype(space)>;
  std::optional<SolverWorkspacePlan<Space>> plan;
  Buffer<std::byte> memory;
  Buffer<double> values, diagonal;
  Buffer<EigenRootReport> reports;
  std::size_t metadata = 0, callback_bytes = 0;
  context.Validate([&] {
    options.Validate(space.Dimension());
    ArrayRequire(roots != 0, ArrayErrorCode::kShape);
    auto reserved = ArrayMultiply(2, bank_bytes);
    reserved = ArraySizeAdd(reserved,
                            ArrayMultiply(space.LocalRows(), sizeof(double)));
    reserved = ArraySizeAdd(
        reserved,
        ArrayMultiply(roots, sizeof(double) + sizeof(EigenRootReport)));
    if constexpr (direct) {
      reserved = ArraySizeAdd(reserved, op.DirectWorkspaceBytes());
    }
    const auto operator_bytes = op.Bytes();
    ArrayRequire(operator_bytes <= resources.memory_limit &&
                     reserved <= std::min(limit, resources.memory_limit -
                                                     operator_bytes),
                 ArrayErrorCode::kWorkspace);
    const auto remaining =
        std::min(limit, resources.memory_limit - operator_bytes) - reserved;
    plan.emplace(EigenWorkspace(space, options, remaining));
    metadata = space.BankRequirements(plan->Vectors()).metadata_bytes;
    ArrayRequire(ArraySizeAdd(metadata, plan->Bytes()) <= remaining,
                 ArrayErrorCode::kWorkspace);
    callback_bytes = remaining - metadata - plan->Bytes();
    if constexpr (!direct && std::same_as<Seed, std::nullptr_t> &&
                  requires { op.CSFGuessWorkspaceBytes(roots); }) {
      if (op.Action() == CIAction::kGraph) {
        ArrayRequire(op.CSFGuessWorkspaceBytes(roots) <= callback_bytes,
                     ArrayErrorCode::kWorkspace);
      }
    }
    auto backing = plan->Allocate(allocator);
    ArrayRequire(bool(backing), ArrayErrorCode::kWorkspace);
    memory = std::move(backing).Value();
    diagonal = AllocateSolverBuffer<double>(allocator, space.LocalRows());
    values = AllocateSolverBuffer<double>(allocator, roots);
    reports = AllocateSolverBuffer<EigenRootReport>(allocator, roots);
  });
  auto guess_bank = space.MakeBank(roots, allocator, bank_bytes);
  auto result_bank = space.MakeBank(roots, allocator, bank_bytes);
  SolverWorkspace workspace(*plan, space, memory.Span());
  workspace.PrepareVectorBank(allocator, metadata);
  const auto result = space.Bind(result_bank);
  const auto initial = space.Bind(guess_bank);
  const auto solve = [&] {
    if constexpr (direct) {
      if constexpr (requires {
                      op.SolveDeterminantInto(
                          space.ReadOnly(initial), values.Span(), result,
                          reports.Span(), options, workspace, diagonal.Span(),
                          callback_bytes);
                    }) {
        return op.SolveDeterminantInto(
            space.ReadOnly(initial), values.Span(), result, reports.Span(),
            options, workspace, diagonal.Span(), callback_bytes);
      } else {
        return op.SolveDeterminantInto(space.ReadOnly(initial), values.Span(),
                                       result, reports.Span(), options,
                                       workspace, diagonal.Span());
      }
    } else {
      return op.SolveInto(space.ReadOnly(initial), values.Span(), result,
                          reports.Span(), options, workspace, diagonal.Span());
    }
  };
  const auto found = [&] {
    if constexpr (!std::same_as<Seed, std::nullptr_t>) {
      context.Validate([&] { std::forward<Seed>(seed)(space, initial); });
      return solve();
    } else if constexpr (!direct &&
                         requires { op.CSFGuessWorkspaceBytes(roots); }) {
      // Hybrid CSFs share the operator type but have no projected graph.
      if (op.Action() == CIAction::kGraph) {
        return op.template SolveWithCSFGuessInto<Space, CISTPSeedElement>(
            space, roots, initial, values.Span(), result, reports.Span(),
            options, workspace, diagonal.Span());
      }
    }
    using T = typename Space::Scalar;
    space.WithLocal(initial, [&](auto local) {
      for (auto i = 0UZ; i < space.LocalRows(); ++i) {
        for (auto j = 0UZ; j < roots; ++j) {
          local.At({i, j}) = T(CISTPSeedElement(space.LocalBegin() + i, j));
        }
      }
    });
    return solve();
  }();
  if (context.MaxCount(found.converged_roots != roots)) {
    return false;
  }
  const std::span<const double> energies = values.Span();
  const std::span<const EigenRootReport> quality = reports.Span();
  const auto vectors = space.ReadOnly(result);
  if constexpr (requires {
                  std::forward<Use>(use)(op, vectors, energies, quality,
                                         callback_bytes);
                }) {
    std::forward<Use>(use)(op, vectors, energies, quality, callback_bytes);
  } else {
    std::forward<Use>(use)(op, vectors, energies, quality);
  }
  return true;
}

template <bool direct = false, class Operator, class Use,
          class Seed = std::nullptr_t>
void WithCISTPEigenstates(Operator& op, const CILocalBackend& resources,
                          ExecutionContext& context,
                          const EigenSolverOptions& options, Use&& use,
                          Seed&& seed = nullptr) {
  ArrayRequire(TryWithCISTPEigenstates<direct>(op, resources, context, options,
                                               std::forward<Use>(use),
                                               std::forward<Seed>(seed)),
               ArrayErrorCode::kNumeric);
}

template <class T, class W, class S>
concept LocalCIBinding =
    CIBasisTraits<W, S>::kValid && !std::same_as<W, SpatialFCI> &&
    !std::same_as<W, SpinCSFFCI> &&
    (!std::same_as<W, SpinorFCI> || std::same_as<T, std::complex<double>> ||
     (std::same_as<T, double> &&
      std::same_as<CISpinorIntegralScalar<S>, double>));

template <LapackScalar T>
struct CIWorkspacePlan {
  SolverWorkspacePlan<NDArraySpace<T>> eigen;
  std::size_t operator_bytes;
  std::size_t diagonal_bytes;
  std::size_t result_bytes;

  static constexpr std::size_t ResultBytes(std::size_t mapped_columns,
                                           std::size_t dimension,
                                           std::size_t roots) {
    return ArraySizeAdd(
        ArrayMultiply(mapped_columns, sizeof(std::size_t)),
        ArrayMultiply(roots,
                      ArraySizeAdd(ArrayMultiply(dimension, sizeof(T)),
                                   sizeof(double) + sizeof(EigenRootReport))));
  }

  // Full determinant basis. Symmetry-reduced spaces bind their actual
  // dimensions after labelling. Use the LAPACK minimum in static estimates.
  static constexpr CIWorkspacePlan Prepare(
      std::size_t modes, std::size_t electrons, std::size_t mapped_columns,
      const EigenSolverOptions& options = {},
      std::size_t limit = kMaxAllocation, bool optimal = false) {
    const auto n = CIDeterminantSpace::Dimension(modes, electrons);
    const auto op = CIDeterminantOperator<T>::Bytes(modes, electrons);
    const auto diagonal = ArrayMultiply(n, sizeof(double));
    const auto result = ResultBytes(mapped_columns, n, options.nroots);
    const auto retained = ArraySizeAdd(ArraySizeAdd(op, diagonal), result);
    ArrayRequire(retained <= limit, ArrayErrorCode::kWorkspace);
    return {
        EigenWorkspace(NDArraySpace<T>(n), options, limit - retained, optimal),
        op, diagonal, result};
  }
  constexpr std::size_t Bytes() const {
    return ArraySizeAdd(ArraySizeAdd(operator_bytes, diagonal_bytes),
                        ArraySizeAdd(eigen.Bytes(), result_bytes));
  }
  constexpr MemoryFootprint Memory() const {
    return {result_bytes, Bytes()};
  }
};

template <LapackScalar T>
class CIResult {
 public:
  static constexpr std::size_t StorageBytes(CIActiveSpaceIdentity identity,
                                            std::size_t dimension,
                                            std::size_t roots) {
    return CIWorkspacePlan<T>::ResultBytes(
        ArraySizeAdd(identity.columns.size(), identity.frozen_columns.size()),
        dimension, roots);
  }
  CIResult(const Mole& molecule, CIActiveSpaceIdentity identity,
           std::size_t dimension, std::size_t roots)
      : owner_(molecule.ResourceOwner()),
        identity_(identity),
        space_(dimension),
        columns_(AllocateSolverBuffer<std::size_t>(
            molecule.GetAllocator(),
            ArraySizeAdd(identity.columns.size(),
                         identity.frozen_columns.size()))),
        values_(AllocateSolverBuffer<double>(molecule.GetAllocator(), roots)),
        vectors_(AllocateSolverBuffer<T>(molecule.GetAllocator(),
                                         space_.StorageElements(roots))),
        roots_(AllocateSolverBuffer<EigenRootReport>(molecule.GetAllocator(),
                                                     roots)) {
    const auto active = columns_.Span().first(identity.columns.size());
    const auto frozen = columns_.Span().subspan(active.size());
    std::ranges::copy(identity.columns, active.begin());
    std::ranges::copy(identity.frozen_columns, frozen.begin());
    identity_.columns = active;
    identity_.frozen_columns = frozen;
  }

  CIActiveSpaceIdentity Identity() const {
    return identity_;
  }
  std::span<double> Values() {
    return values_.Span();
  }
  std::span<const double> Values() const {
    return values_.Span();
  }
  std::span<EigenRootReport> Roots() {
    return roots_.Span();
  }
  std::span<const EigenRootReport> Roots() const {
    return roots_.Span();
  }
  NDArray<T, 2> Vectors() {
    return space_.Bind(vectors_.Span(), values_.Size());
  }
  NDArray<const T, 2> Vectors() const {
    return {vectors_.Span(),
            {space_.Dimension(), values_.Size()},
            ArrayOrder::kColumnMajor};
  }
  NDArray<const T, 1> State(std::size_t root) const& {
    ArrayRequire(root < report.available_roots, ArrayErrorCode::kBounds);
    return space_.Column(Vectors(), root);
  }
  NDArray<const T, 1> State(std::size_t) const&& = delete;

  EigenSolverReport report;

 private:
  std::shared_ptr<const MoleOwner> owner_;
  CIActiveSpaceIdentity identity_;
  NDArraySpace<T> space_;
  Buffer<std::size_t> columns_;
  Buffer<double> values_;
  Buffer<T> vectors_;
  Buffer<EigenRootReport> roots_;
};

template <class H, class W, class S = NoSymmetry>
class FCISolver;

template <LapackScalar T, class W, class S>
  requires LocalCIBinding<T, W, S>
class FCISolver<CIHamiltonianView<T>, W, S> {
  using Group = typename S::GroupType;
  static constexpr bool kKramers =
      std::same_as<typename S::AntiunitaryType, RequireTimeReversal>;
  using Sector = std::conditional_t<
      kKramers,
      std::conditional_t<CIQuaternionGroup<Group>,
                         CIDoubleGroupKramersSelection,
                         CIAbelianKramersSelection>,
      std::conditional_t<CIQuaternionGroup<Group>, CIDoubleGroupSelection,
                         CISTPSectorSelection>>;

 public:
  FCISolver(CIHamiltonianView<T> hamiltonian, const CILocalBackend& backend)
      : hamiltonian_(hamiltonian), backend_(backend) {
    if constexpr (std::same_as<W, SpinorFCI>) {
      const auto molecule = backend_.molecule.View();
      const auto& identity = hamiltonian_.identity;
      const bool dirac = identity.projection == CIProjection::kDiracNoPair;
      const bool native = identity.projection == CIProjection::kNativeSpinor;
      const auto frame = dirac
                             ? MakeAOFrame(molecule, AoRepresentation::kSpinor,
                                           AOFrameLayout::kRkb,
                                           identity.frame.small_component_scale)
                             : MakeAOFrame(molecule, AoRepresentation::kSpinor);
      ArrayRequire(
          ((dirac || native)
               ? identity.molecule_state == molecule.state_hash
               : identity.projection == CIProjection::kX2CMolecularProjector) &&
              identity.frame == frame &&
              ArraySizeAdd(hamiltonian_.electrons,
                           identity.frozen_columns.size()) ==
                  backend_.fixed_projector_electrons.value_or(
                      molecule.electrons),
          ArrayErrorCode::kLayout);
    } else {
      ArrayRequire(hamiltonian_.identity.projection == CIProjection::kNone,
                   ArrayErrorCode::kLayout);
    }
  }

  std::size_t Dimension() const
    requires std::same_as<S, NoSymmetry>
  {
    return CIDeterminantSpace::Dimension(hamiltonian_.Modes(),
                                         hamiltonian_.electrons);
  }

  CIWorkspacePlan<T> Plan(const EigenSolverOptions& options = {}) const
    requires std::same_as<S, NoSymmetry>
  {
    auto plan = LocalPlan(options);
    const auto op = PrepareLocal(options, plan);
    plan.operator_bytes = op.PeakBytes();
    return plan;
  }

  // Explicit Slater-Condon reference in the same full colex basis.
  CIDeterminantOperator<T> PrepareOperator() const
    requires std::same_as<S, NoSymmetry>
  {
    return {hamiltonian_, backend_.molecule.GetAllocator(),
            backend_.AvailableBytes()};
  }

  template <CIAction action = CIAction::kBinSim>
  CISTPOperator<T> Prepare(std::span<const std::size_t> widths,
                           CISTPOptions options = {},
                           ExecutionContext* context = nullptr) const
    requires std::same_as<S, NoSymmetry>
  {
    options.action = action;
    return {hamiltonian_,
            widths,
            options,
            backend_.molecule.GetAllocator(),
            backend_.AvailableBytes(context),
            context};
  }

  auto Prepare() const
    requires std::same_as<S, NoSymmetry>
  {
    const auto m = hamiltonian_.Modes();
    return Prepare(std::span(&m, m != 0));
  }

  template <CIAction action = CIAction::kBinSim>
  auto Prepare(std::span<const std::size_t> widths, Sector selection,
               CISTPOptions options = {},
               ExecutionContext* context = nullptr) const
    requires(!std::same_as<S, NoSymmetry>)
  {
    using Scalar =
        std::conditional_t<kKramers && CIQuaternionGroup<Group>, double, T>;
    options.action = action;
    return CISTPOperator<Scalar, Group, CIHamiltonianView<T>>{
        hamiltonian_,
        widths,
        selection,
        options,
        backend_.molecule.GetAllocator(),
        backend_.AvailableBytes(context),
        context};
  }

  template <CIAction action = CIAction::kBinSim>
  auto PrepareKramersReal(std::span<const std::size_t> widths,
                          CIAbelianKramersSelection selection,
                          CISTPOptions options = {},
                          ExecutionContext* context = nullptr) const
    requires(CIComplexAbelianDoubleGroup<Group> && kKramers)
  {
    options.action = action;
    return CISTPOperator<double, Group, CIHamiltonianView<T>>{
        hamiltonian_,
        widths,
        selection,
        options,
        backend_.molecule.GetAllocator(),
        backend_.AvailableBytes(context),
        context};
  }

  auto PrepareSTP(std::span<const std::size_t> widths,
                  CISTPOptions options = {},
                  ExecutionContext* context = nullptr) const
    requires std::same_as<S, NoSymmetry>
  {
    return Prepare<CIAction::kSTP>(widths, options, context);
  }

  auto PrepareSTP(std::span<const std::size_t> widths, Sector selection,
                  CISTPOptions options = {},
                  ExecutionContext* context = nullptr) const
    requires(!std::same_as<S, NoSymmetry>)
  {
    return Prepare<CIAction::kSTP>(widths, selection, options, context);
  }

  auto PrepareKramersRealSTP(std::span<const std::size_t> widths,
                             CIAbelianKramersSelection selection,
                             CISTPOptions options = {},
                             ExecutionContext* context = nullptr) const
    requires(CIComplexAbelianDoubleGroup<Group> && kKramers)
  {
    return PrepareKramersReal<CIAction::kSTP>(widths, selection, options,
                                              context);
  }

  auto PrepareBinSim(std::span<const std::size_t> widths,
                     CISTPOptions options = {},
                     ExecutionContext* context = nullptr) const
    requires std::same_as<S, NoSymmetry>
  {
    return Prepare<CIAction::kBinSim>(widths, options, context);
  }

  auto PrepareBinSim(std::span<const std::size_t> widths, Sector selection,
                     CISTPOptions options = {},
                     ExecutionContext* context = nullptr) const
    requires(!std::same_as<S, NoSymmetry>)
  {
    return Prepare<CIAction::kBinSim>(widths, selection, options, context);
  }

  // Initial columns are expressed in the colex basis. They remain borrowed for
  // the duration of Solve, along with the integral payload.
  CIResult<T> Solve(NDArray<const T, 2> initial,
                    const EigenSolverOptions& options = {}) const
    requires std::same_as<S, NoSymmetry>
  {
    const auto plan = LocalPlan(options);
    const auto& molecule = backend_.molecule;
    const auto allocator = molecule.GetAllocator();
    const NDArraySpace<T> space(Dimension());
    space.ValidateBlock(initial);
    auto op = PrepareLocal(options, plan);
    CIResult<T> result(molecule, hamiltonian_.identity, space.Dimension(),
                       options.nroots);
    auto diagonal = AllocateSolverBuffer<double>(allocator, space.Dimension());
    op.DiagonalInto({diagonal.Span(), {diagonal.Size()}});
    auto backing = plan.eigen.Allocate(allocator);
    if (!backing) {
      throw std::bad_alloc();
    }
    SolverWorkspace workspace(plan.eigen, space, backing.Value().Span());
    const DiagonalPreconditioner preconditioner(diagonal.Span());
    result.report =
        DavidsonInto(space, op, preconditioner, initial, result.Values(),
                     result.Vectors(), result.Roots(), options, workspace);
    result.report.solve.result_bytes = plan.result_bytes;
    return result;
  }

 private:
  CIWorkspacePlan<T> LocalPlan(const EigenSolverOptions& options) const {
    const auto& id = hamiltonian_.identity;
    return CIWorkspacePlan<T>::Prepare(
        hamiltonian_.Modes(), hamiltonian_.electrons,
        ArraySizeAdd(id.columns.size(), id.frozen_columns.size()), options,
        backend_.AvailableBytes(), true);
  }

  CISTPOperator<T> PrepareLocal(const EigenSolverOptions& options,
                                const CIWorkspacePlan<T>& plan) const {
    const auto m = hamiltonian_.Modes();
    const auto reserved = plan.Bytes() - plan.operator_bytes;
    const auto limit = backend_.AvailableBytes();
    ArrayRequire(limit >= reserved, ArrayErrorCode::kWorkspace);
    return {hamiltonian_,
            std::span(&m, m != 0),
            {.roots = options.nroots,
             .action = CIAction::kBinSim,
             .threads = options.execution.max_threads},
            backend_.molecule.GetAllocator(),
            limit - reserved};
  }

  CIHamiltonianView<T> hamiltonian_;
  CILocalBackend backend_;
};

template <LapackScalar T, class S>
  requires CIBasisTraits<SpatialFCI, S>::kValid
class FCISolver<CISpatialHamiltonianView<T>, SpatialFCI, S> {
 public:
  FCISolver(CISpatialHamiltonianView<T> hamiltonian,
            const CILocalBackend& backend)
      : hamiltonian_(hamiltonian), backend_(backend) {}

  auto PrepareBinSim(CISpatialSectorSelection selection,
                     CIBinSimOptions options = {}) const
    requires(std::same_as<T, double> && CIBinSimGroup<typename S::GroupType>)
  {
    ArrayRequire(!backend_.fixed_projector_electrons, ArrayErrorCode::kLayout);
    return CIBinSimOperator<typename S::GroupType>(hamiltonian_, selection,
                                                   options, backend_.molecule,
                                                   backend_.AvailableBytes());
  }

  // The prepared operator owns the current Hamiltonian, including refreshes.
  // Optional starts are full local columns in that same FixedSz sector.
  template <CIBinSimGroup Group>
    requires(std::same_as<T, double> &&
             std::same_as<Group, typename S::GroupType>)
  CIResult<double> Solve(CIBinSimOperator<Group>& op,
                         const EigenSolverOptions& options = {},
                         NDArray<const double, 2> initial = {}) const {
    const auto& mol = backend_.molecule;
    const auto n = op.Dimension(), roots = options.nroots;
    const NDArraySpace<double> space(n);
    ArrayRequire(op.ResourceOwner() == mol.ResourceOwner() &&
                     !backend_.fixed_projector_electrons,
                 ArrayErrorCode::kLayout);
    options.Validate(n);
    ArrayRequire(roots > 0, ArrayErrorCode::kShape);
    const auto generate = initial.shape()[0] == 0 && initial.shape()[1] == 0;
    if (!generate) {
      space.ValidateBlock(initial);
      ArrayRequire(initial.shape()[1] > 0 &&
                       initial.shape()[1] <= std::min(n, options.max_subspace),
                   ArrayErrorCode::kShape);
    }
    const auto bytes = CIResult<double>::StorageBytes(op.Identity(), n, roots);
    const auto seed = generate ? space.StorageElements(roots) : 0;
    const auto retained =
        ArraySizeAdd(bytes, ArrayMultiply(seed, sizeof(double)));
    ArrayRequire(op.Bytes() <= backend_.memory_limit,
                 ArrayErrorCode::kWorkspace);
    const auto limit =
        std::min({backend_.AvailableBytes(), backend_.memory_limit - op.Bytes(),
                  op.AvailableBytes()});
    ArrayRequire(retained <= limit, ArrayErrorCode::kWorkspace);
    const auto plan = EigenWorkspace(space, options, limit - retained);
    const auto alloc = mol.GetAllocator();
    CIResult<double> result(mol, op.Identity(), n, roots);
    auto bank = AllocateSolverBuffer<double>(alloc, seed);
    const auto diagonal = op.Diagonal();
    if (generate) {
      const auto x = space.Bind(bank.Span(), roots);
      // Keep overlap with other spin/symmetry sectors of a degenerate
      // diagonal instead of starting from exactly decoupled unit vectors.
      std::pair<double, std::size_t> last{
          -std::numeric_limits<double>::infinity(), 0};
      for (auto j = 0UZ; j < roots; ++j) {
        std::pair<double, std::size_t> best{
            std::numeric_limits<double>::infinity(), n};
        for (auto i = 0UZ; i < n; ++i) {
          const std::pair key{diagonal[i], i};
          if (key > last && key < best) {
            best = key;
          }
          x.At({i, j}) = CISTPSeedElement(i, j);
        }
        auto col = space.Column(x, j);
        space.Scale(1e-4 / space.Norm(col), col);
        x.At({best.second, j}) += 1.;
        last = best;
      }
      initial = x.AsConst();
    }
    auto backing = plan.Allocate(alloc);
    if (!backing) {
      throw std::bad_alloc();
    }
    SolverWorkspace workspace(plan, space, backing.Value().Span());
    result.report = DavidsonInto(space, op, DiagonalPreconditioner(diagonal),
                                 initial, result.Values(), result.Vectors(),
                                 result.Roots(), options, workspace);
    result.report.solve.result_bytes = bytes;
    return result;
  }

  template <CIAction action = CIAction::kBinSim>
  CISTPOperator<T, typename S::GroupType, CISpatialHamiltonianView<T>> Prepare(
      CISpatialSectorSelection selection, CISTPOptions options = {},
      ExecutionContext* context = nullptr) const {
    options.action = action;
    return {hamiltonian_,
            selection,
            options,
            backend_.molecule.GetAllocator(),
            backend_.AvailableBytes(context),
            context};
  }

  auto PrepareSTP(CISpatialSectorSelection selection, CISTPOptions options = {},
                  ExecutionContext* context = nullptr) const {
    return Prepare<CIAction::kSTP>(selection, options, context);
  }

 private:
  CISpatialHamiltonianView<T> hamiltonian_;
  CILocalBackend backend_;
};

template <LapackScalar T, class S>
  requires CIBasisTraits<SpatialFCI, S>::kValid
struct MethodBindingTraits<CISpatialHamiltonianView<T>, SpatialFCI, S,
                           CILocalBackend> {
  static constexpr bool kValid = true;
  static auto Bind(const CISpatialHamiltonianView<T>& hamiltonian,
                   const CILocalBackend& backend) {
    return FCISolver<CISpatialHamiltonianView<T>, SpatialFCI, S>(hamiltonian,
                                                                 backend);
  }
};

template <LapackScalar T, class S>
  requires CIBasisTraits<SpinCSFFCI, S>::kValid
class FCISolver<CIHamiltonianView<T>, SpinCSFFCI, S> {
 public:
  FCISolver(CIHamiltonianView<T> hamiltonian, const CILocalBackend& backend)
      : hamiltonian_(hamiltonian), backend_(backend) {}

  template <CIAction action = CIAction::kGraph>
    requires(action == CIAction::kGraph || action == CIAction::kSTP)
  auto Prepare(CISpinCSFSelection selection) const {
    CISTPOptions options;
    if constexpr (action == CIAction::kGraph) {
      options.cached_link_bytes = kMaxAllocation;
    }
    return Prepare<action>(selection, options);
  }

  template <CIAction action = CIAction::kGraph>
    requires(action == CIAction::kGraph || action == CIAction::kSTP)
  CISTPOperator<T, typename S::GroupType, CISpatialHamiltonianView<T>, true>
  Prepare(CISpinCSFSelection selection, CISTPOptions options,
          ExecutionContext* context = nullptr) const {
    options.csf_sigma = action == CIAction::kGraph ? CISpinCSFSigma::kGraph
                                                   : CISpinCSFSigma::kHybrid;
    return {hamiltonian_,
            selection,
            options,
            backend_.molecule.GetAllocator(),
            backend_.AvailableBytes(context),
            context};
  }

  auto PrepareSTP(CISpinCSFSelection selection, CISTPOptions options = {},
                  ExecutionContext* context = nullptr) const {
    return Prepare<CIAction::kSTP>(selection, options, context);
  }

 private:
  CIHamiltonianView<T> hamiltonian_;
  CILocalBackend backend_;
};

template <LapackScalar T, class S>
  requires CIBasisTraits<SpinCSFFCI, S>::kValid
struct MethodBindingTraits<CIHamiltonianView<T>, SpinCSFFCI, S,
                           CILocalBackend> {
  static constexpr bool kValid = true;
  static auto Bind(const CIHamiltonianView<T>& hamiltonian,
                   const CILocalBackend& backend) {
    return FCISolver<CIHamiltonianView<T>, SpinCSFFCI, S>(hamiltonian, backend);
  }
};

template <LapackScalar T, class W, class S>
  requires LocalCIBinding<T, W, S>
struct MethodBindingTraits<CIHamiltonianView<T>, W, S, CILocalBackend> {
  static constexpr bool kValid = true;

  static auto Bind(const CIHamiltonianView<T>& hamiltonian,
                   const CILocalBackend& backend) {
    return FCISolver<CIHamiltonianView<T>, W, S>(hamiltonian, backend);
  }
};

template <class S>
using CISolverSymmetry =
    std::conditional_t<std::same_as<S, FixedSz> ||
                           std::same_as<S, FixedTotalSpin>,
                       SymmetrySpec<NoSymmetry::GroupType, S>, S>;

// Spin is a physical input. Selecting a different exact action on the
// returned solver never changes the basis or the requested sector.
template <class H, class Symmetry>
auto CISolver(const H& h, CILocalBackend backend, Symmetry) {
  using S = CISolverSymmetry<Symmetry>;
  if constexpr (std::same_as<typename S::SpinType, FixedSz>) {
    if constexpr (requires { h.AlphaModes(); }) {
      return Method<const H, SpatialFCI, S>::Bind(h, backend);
    } else {
      using T = decltype(h.OneBody(0, 0));
      const auto spatial = CISpatialHamiltonianView<T>::Restricted(h);
      return Method<decltype(spatial), SpatialFCI, S>::Bind(spatial, backend);
    }
  } else if constexpr (std::same_as<typename S::SpinType, FixedTotalSpin>) {
    return Method<const H, SpinCSFFCI, S>::Bind(h, backend);
  } else {
    return Method<const H, SpinorFCI, S>::Bind(h, backend);
  }
}

}  // namespace autoqc
#endif  // AUTOQC_CI_FCISOLVER_HPP
