#ifndef AUTOQC_CI_FCISOLVER_HPP
#define AUTOQC_CI_FCISOLVER_HPP

#include <algorithm>
#include <complex>
#include <concepts>
#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

#include "ci/sigma.hpp"
#include "ci/stp_sigma.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "utils/eigensolver.hpp"
#include "utils/solver.hpp"

namespace autoqc {

struct CILocalBackend {
  const Mole& molecule;
  // Upper bound for new CI allocations after reserving external
  // input/workspace.
  std::size_t memory_limit = kMaxAllocation;

  std::size_t AvailableBytes(ExecutionContext* context = nullptr) const {
    std::size_t limit = 0;
    const auto admit = [&] {
      const auto owner = molecule.ResourceOwner();
      ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
      limit = std::min(owner->AvailableBytes(), memory_limit);
    };
    if (context && context->Size() > 1) {
      context->Validate(admit);
    } else {
      admit();
    }
    return limit;
  }
};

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

  std::size_t Bytes() const {
    return ArraySizeAdd(ArraySizeAdd(operator_bytes, diagonal_bytes),
                        ArraySizeAdd(eigen.Bytes(), result_bytes));
  }
};

template <LapackScalar T>
class CIResult {
 public:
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
  using Sector =
      std::conditional_t<CIQuaternionGroup<Group>, CIDoubleGroupSelection,
                         CISTPSectorSelection>;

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
                  molecule.electrons,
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
    const auto limit = backend_.AvailableBytes();
    const auto n = Dimension();
    const NDArraySpace<T> space(n);
    const auto operator_bytes = CIDeterminantOperator<T>::Bytes(
        hamiltonian_.Modes(), hamiltonian_.electrons);
    const auto diagonal_bytes = ArrayMultiply(n, sizeof(double));
    const auto result_bytes = ArraySizeAdd(
        ArrayMultiply(ArraySizeAdd(hamiltonian_.identity.columns.size(),
                                   hamiltonian_.identity.frozen_columns.size()),
                      sizeof(std::size_t)),
        ArrayMultiply(options.nroots,
                      ArraySizeAdd(ArrayMultiply(n, sizeof(T)),
                                   sizeof(double) + sizeof(EigenRootReport))));
    const auto retained = ArraySizeAdd(
        ArraySizeAdd(operator_bytes, diagonal_bytes), result_bytes);
    ArrayRequire(retained <= limit, ArrayErrorCode::kWorkspace);
    return {EigenWorkspace(space, options, limit - retained), operator_bytes,
            diagonal_bytes, result_bytes};
  }

  CIDeterminantOperator<T> PrepareOperator() const
    requires std::same_as<S, NoSymmetry>
  {
    return {hamiltonian_, backend_.molecule.GetAllocator(),
            backend_.AvailableBytes()};
  }

  CISTPOperator<T> PrepareSTP(std::span<const std::size_t> widths,
                              CISTPOptions options = {},
                              ExecutionContext* context = nullptr) const
    requires std::same_as<S, NoSymmetry>
  {
    return {hamiltonian_,
            widths,
            options,
            backend_.molecule.GetAllocator(),
            backend_.AvailableBytes(context),
            context};
  }

  CISTPOperator<T, Group> PrepareSTP(std::span<const std::size_t> widths,
                                     Sector selection,
                                     CISTPOptions options = {},
                                     ExecutionContext* context = nullptr) const
    requires(!std::same_as<S, NoSymmetry> &&
             std::same_as<typename S::AntiunitaryType, NoTimeReversalReduction>)
  {
    return {hamiltonian_,
            widths,
            selection,
            options,
            backend_.molecule.GetAllocator(),
            backend_.AvailableBytes(context),
            context};
  }

  CISTPOperator<T, Group> PrepareSTP(std::span<const std::size_t> widths,
                                     CIAbelianKramersSelection selection,
                                     CISTPOptions options = {},
                                     ExecutionContext* context = nullptr) const
    requires(CIComplexAbelianDoubleGroup<Group> &&
             std::same_as<typename S::AntiunitaryType, RequireTimeReversal>)
  {
    return {hamiltonian_,
            widths,
            selection,
            options,
            backend_.molecule.GetAllocator(),
            backend_.AvailableBytes(context),
            context};
  }

  auto PrepareKramersRealSTP(std::span<const std::size_t> widths,
                             CIAbelianKramersSelection selection,
                             CISTPOptions options = {},
                             ExecutionContext* context = nullptr) const
    requires(CIComplexAbelianDoubleGroup<Group> &&
             std::same_as<typename S::AntiunitaryType, RequireTimeReversal>)
  {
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
                  CIDoubleGroupKramersSelection selection,
                  CISTPOptions options = {},
                  ExecutionContext* context = nullptr) const
    requires(CIQuaternionGroup<Group> &&
             std::same_as<typename S::AntiunitaryType, RequireTimeReversal>)
  {
    return CISTPOperator<double, Group, CIHamiltonianView<T>>{
        hamiltonian_,
        widths,
        selection,
        options,
        backend_.molecule.GetAllocator(),
        backend_.AvailableBytes(context),
        context};
  }

  // Initial columns are expressed in the colex basis. They remain borrowed for
  // the duration of Solve, along with the integral payload.
  CIResult<T> Solve(NDArray<const T, 2> initial,
                    const EigenSolverOptions& options = {}) const
    requires std::same_as<S, NoSymmetry>
  {
    const auto plan = Plan(options);
    const auto& molecule = backend_.molecule;
    const auto allocator = molecule.GetAllocator();
    const NDArraySpace<T> space(Dimension());
    space.ValidateBlock(initial);
    auto op = PrepareOperator();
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

  CISTPOperator<T, typename S::GroupType, CISpatialHamiltonianView<T>>
  PrepareSTP(CISpatialSectorSelection selection, CISTPOptions options = {},
             ExecutionContext* context = nullptr) const {
    return {hamiltonian_,
            selection,
            options,
            backend_.molecule.GetAllocator(),
            backend_.AvailableBytes(context),
            context};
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

  CISTPOperator<T, typename S::GroupType, CISpatialHamiltonianView<T>, true>
  PrepareSTP(CISpinCSFSelection selection, CISTPOptions options = {},
             ExecutionContext* context = nullptr) const {
    return {hamiltonian_,
            selection,
            options,
            backend_.molecule.GetAllocator(),
            backend_.AvailableBytes(context),
            context};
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

}  // namespace autoqc
#endif  // AUTOQC_CI_FCISOLVER_HPP
