#ifndef AUTOQC_SCF_X2CMP_HPP
#define AUTOQC_SCF_X2CMP_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <tuple>

#include "hamiltonian.hpp"
#include "mol/atomic.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "scf/atomic.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/rkb.hpp"
#include "scf/x2c.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/symmetry.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Model densities for Wang et al. JCTC 2026 Eq. (6), using atomic decoupling
// for D2 (Knecht et al. JCP 2022, Algorithm 2), not molecular decoupling of D4.
// Returns the number of distinct atomic HF calculations. Outputs are staged;
// failed atomic convergence or resource admission leaves both unchanged.
// Neutral spherical atoms, identical molecular basis/nuclear model; ghosts
// contribute zero. No exponent screening, ECP, or molecular SCF substitution.
template <DiracOptions physical>
std::size_t X2CAtomicModelDensitiesInto(
    MoleView molecule, NDArray<std::complex<double>, 2> density4,
    NDArray<std::complex<double>, 2> density2, GtoRequest request,
    const SCFOptions& options, JKAlgorithm algorithm, Allocator allocator,
    ExecutionContext& context, std::size_t byte_limit = kMaxAllocation,
    AtomicPreparationReport* preparation = nullptr) {
  using C = std::complex<double>;
  (void)RkbHamiltonian<physical>::kTerms;
  AtomicRkbOrbitals::ValidateOptions(options);
  ArrayRequire(request.backend == GtoBackend::kLibcint &&
                   request.representation == AoRepresentation::kSpinor &&
                   algorithm <= JKAlgorithm::kDirect,
               ArrayErrorCode::kBackend);
  request.op = GtoOperator::kCoulomb;
  const auto frame = MakeAOFrame(molecule, AoRepresentation::kSpinor);
  const auto n = frame.dimension, m = ArrayMultiply(2, n);
  const std::array shape2{n, n}, shape4{m, m};
  ArrayRequire(!density4.IsConjugated() && !density2.IsConjugated() &&
                   std::ranges::equal(density4.shape(), shape4) &&
                   std::ranges::equal(density2.shape(), shape2),
               ArrayErrorCode::kLayout);
  ArrayCheckOutput(density4, density2);
  ArrayCheckOutput(density2);
  if (preparation) {
    CheckJKMoleculeOutput(molecule, NDArray<AtomicPreparationReport, 2>(
                                        {preparation, 1}, {1, 1}));
    ArrayCheckScratch(std::span(preparation, 1), density4, density2);
  }
  CheckJKMoleculeOutput(molecule, density4);
  CheckJKMoleculeOutput(molecule, density2);
  for (std::size_t center = 0; center < molecule.centers.size(); ++center) {
    const auto charge = molecule.centers[center].charge;
    ArrayRequire(charge == 0 || charge == molecule.assignments[center].element,
                 ArrayErrorCode::kLayout);
  }
  const auto square = ArrayMultiply(n, n), count = ArrayMultiply(5, square);
  const auto fixed =
      ArraySizeAdd(ArrayMultiply(count, sizeof(C)),
                   sizeof(BudgetAllocator<true>) + sizeof(Buffer<C>));
  const auto limit = std::min(byte_limit, MoleMemoryBytes(molecule.max_memory));
  BudgetAllocator budget(allocator, RkbJKPlan::Remaining(limit, fixed));
  auto data = GtoAllocate<C>(budget.GetAllocator(), count);
  const NDArray<C, 2> d4(data.Span().first(4 * square), {m, m}),
      d2(data.Span().subspan(4 * square), {n, n});
  FillInto(d4, C{});
  FillInto(d2, C{});
  const auto offset = [&](std::size_t center) {
    return molecule.layout
        .ao_loc[2][molecule.layout.atom_shell_offsets[center]];
  };
  const auto block = [&](auto matrix, std::size_t center, std::size_t row,
                         std::size_t column) {
    return matrix
        .SliceAxis(0, NDArraySlice::Range(row * n + offset(center),
                                          row * n + offset(center + 1)))
        .SliceAxis(1, NDArraySlice::Range(column * n + offset(center),
                                          column * n + offset(center + 1)));
  };
  AtomicPreparationReport prepared;
  for (std::size_t center = 0; center < molecule.centers.size(); ++center) {
    const auto nucleus = molecule.centers[center];
    if (nucleus.charge == 0) {
      continue;
    }
    const auto assignment = molecule.assignments[center];
    ArrayRequire(assignment.HasBasis(), ArrayErrorCode::kLayout);
    std::size_t previous = 0;
    for (; previous < center; ++previous) {
      const auto other = molecule.centers[previous];
      const auto basis = molecule.assignments[previous];
      if (basis.element == assignment.element &&
          basis.basis_slot == assignment.basis_slot &&
          other.charge == nucleus.charge && other.model == nucleus.model &&
          other.zeta == nucleus.zeta) {
        break;
      }
    }
    if (previous < center) {
      CopyInto(block(d2, previous, 0, 0), block(d2, center, 0, 0));
      for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t col = 0; col < 2; ++col) {
          CopyInto(block(d4, previous, row, col), block(d4, center, row, col));
        }
      }
      continue;
    }
    const auto atom =
        BuildAtomicProblem(molecule, center, budget.GetAllocator());
    const auto populations = AtomicDiracPopulations(assignment.element);
    const auto report = WithAtomicDiracReference(
        atom, populations, request, RkbHamiltonian<physical>{}, options,
        algorithm, budget.GetAllocator(), context,
        limit - fixed - budget.Stats().live_bytes,
        [&](const auto& problem, auto state, Allocator resource,
            std::size_t available) {
          const auto atom_n = state.frame.dimension / 2;
          const auto atom_square = ArrayMultiply(atom_n, atom_n);
          ArrayRequire(atom_n == offset(center + 1) - offset(center),
                       ArrayErrorCode::kLayout);
          BudgetAllocator scratch(resource, available);
          auto values = GtoAllocate<C>(scratch.GetAllocator(),
                                       ArrayMultiply(5, atom_square));
          const NDArray<C, 2> lift(values.Span().first(2 * atom_square),
                                   {2 * atom_n, atom_n}),
              f2(values.Span().subspan(2 * atom_square, atom_square),
                 {atom_n, atom_n}),
              c2(values.Span().subspan(3 * atom_square, atom_square),
                 {atom_n, atom_n}),
              weighted(values.Span().subspan(4 * atom_square),
                       {atom_n, atom_n});
          const auto electronic =
              state.Coefficients(0)
                  .SliceAxis(1, NDArraySlice::Range(atom_n, 2 * atom_n))
                  .AsConst();
          {
            X2CWorkspace<C> pc(atom_n, scratch.GetAllocator(),
                               available - scratch.Stats().live_bytes);
            pc.PictureChange(electronic, problem.overlap,
                             state.Fock(0).AsConst(), f2, 1e-13, lift);
          }
          {
            const auto work = SolveWorkspace<C>(atom_n, atom_n);
            auto scalar = GtoAllocate<C>(scratch.GetAllocator(), work.scalar);
            auto integer =
                GtoAllocate<int>(scratch.GetAllocator(), work.integer);
            ArrayRequire(
                SolveInto(
                    lift.SliceAxis(0, NDArraySlice::Range(0, atom_n)),
                    electronic.SliceAxis(0, NDArraySlice::Range(0, atom_n)), c2,
                    {scalar.Span(), {}, integer.Span()}) == 0,
                ArrayErrorCode::kNumeric);
          }
          for (std::size_t i = 0; i < atom_n; ++i) {
            for (std::size_t j = 0; j < atom_n; ++j) {
              weighted.At({i, j}) =
                  c2.At({i, j}) * state.occupations[atom_n + j];
            }
          }
          MatmulInto(weighted, c2.Adjoint(), block(d2, center, 0, 0));
          SCFCheckHermitian(block(d2, center, 0, 0).AsConst());
          SCFCheckHermitian(state.Density(0).AsConst());
          for (std::size_t row = 0; row < 2; ++row) {
            for (std::size_t col = 0; col < 2; ++col) {
              CopyInto(SpinorBlock(state.Density(0), row, col),
                       block(d4, center, row, col));
            }
          }
        });
    ArrayRequire(report.converged, ArrayErrorCode::kNumeric);
    prepared.Add({1, report.exact_fock_calls});
  }
  CopyInto(d4, density4);
  CopyInto(d2, density2);
  if (preparation) {
    *preparation = prepared;
  }
  return prepared.atomic_calculations;
}

// Wang Eq. (6): hMP = U^dagger (h4 + G4[D4_atoms]) U - Gnr[D2_atoms].
// One-time preparation, not a hot kernel. U is retained by the caller for
// Eq. (10); no independent molecular 4C SCF or one-center approximation.
// byte_limit includes caller outputs. All outputs publish together on success.
template <DiracOptions physical>
std::size_t X2CModelPotentialInto(
    MoleView molecule, NDArray<std::complex<double>, 2> overlap,
    NDArray<std::complex<double>, 2> hcore,
    NDArray<std::complex<double>, 2> lift, GtoRequest request,
    const SCFOptions& atomic_options, JKAlgorithm algorithm,
    Allocator allocator, ExecutionContext& context,
    std::size_t byte_limit = kMaxAllocation,
    AtomicPreparationReport* preparation = nullptr) {
  using C = std::complex<double>;
  const auto frame = MakeAOFrame(molecule, AoRepresentation::kSpinor);
  const auto n = frame.dimension, m = ArrayMultiply(2, n);
  const auto square = ArrayMultiply(n, n);
  ArrayRequire(n > 0, ArrayErrorCode::kShape);
  for (auto output : {overlap, hcore, lift}) {
    ArrayRequire(!output.IsConjugated(), ArrayErrorCode::kLayout);
    CheckJKMoleculeOutput(molecule, output);
  }
  ArrayRequire(std::ranges::equal(overlap.shape(), std::array{n, n}) &&
                   std::ranges::equal(hcore.shape(), std::array{n, n}) &&
                   std::ranges::equal(lift.shape(), std::array{m, n}),
               ArrayErrorCode::kShape);
  ArrayCheckOutput(overlap, hcore, lift);
  ArrayCheckOutput(hcore, overlap, lift);
  ArrayCheckOutput(lift, overlap, hcore);
  if (preparation) {
    CheckJKMoleculeOutput(molecule, NDArray<AtomicPreparationReport, 2>(
                                        {preparation, 1}, {1, 1}));
    ArrayCheckScratch(std::span(preparation, 1), overlap, hcore, lift);
  }
  const auto bytes = [&](std::size_t matrices) {
    return ArrayMultiply(ArrayMultiply(matrices, square), sizeof(C));
  };
  const auto fixed =
      ArraySizeAdd(bytes(4), sizeof(BudgetAllocator<true>) + sizeof(Buffer<C>) +
                                 sizeof(RkbJKPlan) + sizeof(RkbJKWorkspace) +
                                 sizeof(JKPlan<C>) + sizeof(JKWorkspace<C>) +
                                 4 * sizeof(Buffer<C>));
  const auto limit = std::min(byte_limit, MoleMemoryBytes(molecule.max_memory));
  BudgetAllocator budget(allocator, RkbJKPlan::Remaining(limit, fixed));
  const auto resource = budget.GetAllocator();
  const auto available = [&] {
    return limit - fixed - budget.Stats().live_bytes;
  };
  auto data = GtoAllocate<C>(resource, ArrayMultiply(17, square));
  const auto matrix = [&](std::size_t slot, std::size_t rows,
                          std::size_t cols) {
    return NDArray<C, 2>(data.Span().subspan(slot * square, rows * cols),
                         {rows, cols});
  };
  auto s = matrix(0, n, n), h = matrix(1, n, n), u = matrix(2, m, n);
  auto d4 = matrix(4, m, m), d2 = matrix(8, n, n);
  auto s4 = matrix(9, m, m), f4 = matrix(13, m, m);
  AtomicPreparationReport prepared;
  const auto calculations = X2CAtomicModelDensitiesInto<physical>(
      molecule, d4, d2, request, atomic_options, algorithm, resource, context,
      ArraySizeAdd(available(), bytes(5)), &prepared);
  request.op = GtoOperator::kOverlap;
  const auto four =
      RkbOneBodyInto(molecule, request, physical, s4, f4, resource, context,
                     ArraySizeAdd(available(), bytes(8)));
  request.op = GtoOperator::kCoulomb;
  {
    const RkbJKPlan plan(molecule, request, algorithm,
                         RkbHamiltonian<physical>{}, resource, context,
                         available());
    RkbJKWorkspace workspace(plan, 1, resource);
    auto jk = GtoAllocate<C>(resource, ArrayMultiply(8, square));
    const NDArray<C, 2> j(jk.Span().first(4 * square), {m, m}),
        k(jk.Span().subspan(4 * square), {m, m});
    ArrayRequire(workspace.ExternalPayloadBytes() <= available(),
                 ArrayErrorCode::kWorkspace);
    const std::array densities{
        DensityView<C>{four, d4.AsConst(), DensitySymmetry::kHermitian}};
    const std::array outputs{JKOutput<C>{j, k}};
    GetJKInto(workspace, densities, outputs);
    CopyInto(j, f4, C{1}, C{1});
    CopyInto(k, f4, C{-1}, C{1});
  }
  CopyInto(SpinorBlock(s4, 0, 0), s);
  {
    X2CWorkspace<C> workspace(n, resource, available());
    workspace.Decouple(s4.AsConst(), f4.AsConst(), h, u, physical.light_speed,
                       atomic_options.overlap_cutoff);
  }
  {
    const JKPlan<C> plan(molecule, request, algorithm, GtoSymmetry::kS1,
                         resource, context, available());
    JKWorkspace<C> workspace(plan, 1, resource);
    // The four-component densities and Fock are dead after decoupling.
    auto j = matrix(4, n, n), k = matrix(5, n, n);
    ArrayRequire(workspace.ExternalPayloadBytes() <= available(),
                 ArrayErrorCode::kWorkspace);
    const std::array densities{
        DensityView<C>{frame, d2.AsConst(), DensitySymmetry::kHermitian}};
    const std::array outputs{JKOutput<C>{j, k}};
    GetJKInto(workspace, densities, outputs);
    CopyInto(j, h, C{-1}, C{1});
    CopyInto(k, h, C{1}, C{1});
  }
  SCFCheckHermitian(h.AsConst());
  CopyInto(s, overlap);
  CopyInto(h, hcore);
  CopyInto(u, lift);
  if (preparation) {
    *preparation = prepared;
  }
  return calculations;
}

// Prepared molecular MP Hamiltonian. Built Mole resources are retained;
// for a borrowed Mole, its explicit allocator must outlive this object.
// The supplied AO basis is unchanged; no implicit primitive-space projection.
template <DiracOptions physical = DiracOptions{}>
class X2CMP {
 public:
  using Scalar = std::complex<double>;
  static constexpr auto kDiracOptions = physical;
  explicit X2CMP(
      const Mole& molecule, JKAlgorithm algorithm = JKAlgorithm::kDirect,
      SCFOptions atomic_options =
          [] {
            SCFOptions options;
            options.energy_tolerance = 1e-12;
            options.gradient_tolerance = options.density_tolerance = 1e-9;
            return options;
          }())
      : owner_(molecule.ResourceOwner()),
        frame_(MakeAOFrame(molecule.View(), AoRepresentation::kSpinor)),
        molecule_identity_(molecule.View().state_hash) {
    const auto n = frame_.dimension;
    const auto count = ArrayMultiply(4, ArrayMultiply(n, n));
    const auto bytes = ArrayMultiply(count, sizeof(Scalar));
    const auto limit =
        owner_ ? owner_->AvailableBytes() : molecule.MaxMemoryBytes();
    ArrayRequire(ArraySizeAdd(bytes, sizeof(*this)) <= limit,
                 ArrayErrorCode::kWorkspace);
    data_ = GtoAllocate<Scalar>(molecule.GetAllocator(), count);
    Runtime runtime;
    ExecutionContext context(runtime);
    GtoRequest request{GtoBackend::kLibcint, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor};
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    X2CModelPotentialInto<physical>(molecule.View(), Matrix(0), Matrix(1),
                                    Lift(), request, atomic_options, algorithm,
                                    molecule.GetAllocator(), context,
                                    limit - sizeof(*this), &preparation_);
    context.Close();
    runtime.Shutdown();
    BasisHash hash;
    hash.Text("autoqc-molecular-model-potential-x2c-v1");
    for (auto byte : molecule_identity_) {
      hash.Byte(byte);
    }
    hash.Word(std::bit_cast<std::uint64_t>(physical.light_speed));
    hash.Word(as<std::uint64_t>(physical.interaction));
    hash.Word(physical.with_ssss);
    for (auto value : data_.Span()) {
      hash.Word(std::bit_cast<std::uint64_t>(value.real()));
      hash.Word(std::bit_cast<std::uint64_t>(value.imag()));
    }
    identity_ = hash.Finish();
  }
  AOFrame MakeFrame(MoleView molecule) const {
    ArrayRequire(molecule.state_hash == molecule_identity_,
                 ArrayErrorCode::kLayout);
    return frame_;
  }
  BasisDigest Identity(const BasisDigest& method) const {
    BasisHash hash;
    for (auto byte : identity_) {
      hash.Byte(byte);
    }
    for (auto byte : method) {
      hash.Byte(byte);
    }
    return hash.Finish();
  }
  NDArray<const Scalar, 2> Decoupling() const& {
    return Lift();
  }
  NDArray<const Scalar, 2> Decoupling() const&& = delete;
  template <class Consume>
  void VisitSymmetrySources(Consume&& consume) const {
    const auto n = frame_.dimension;
    consume(Decoupling().SliceAxis(0, NDArraySlice::Range(0, n)));
    consume(Decoupling().SliceAxis(0, NDArraySlice::Range(n, 2 * n)));
  }
  AtomicPreparationReport PreparationReport() const {
    return preparation_;
  }

  void Into(MoleView molecule, GtoRequest, NDArray<Scalar, 2> overlap,
            NDArray<Scalar, 2> hcore, NDArray<Scalar, 2>, Allocator,
            ExecutionContext&, std::size_t limit) const {
    (void)MakeFrame(molecule);
    for (auto output : {overlap, hcore}) {
      ArrayRequire(!output.IsConjugated(), ArrayErrorCode::kLayout);
    }
    ArrayRequire(std::ranges::equal(overlap.shape(), Matrix(0).shape()) &&
                     std::ranges::equal(hcore.shape(), Matrix(1).shape()),
                 ArrayErrorCode::kShape);
    ArrayRequire(ArrayMultiply(2 * frame_.dimension, frame_.dimension) <=
                     limit / sizeof(Scalar),
                 ArrayErrorCode::kWorkspace);
    ArrayCheckOutput(overlap, hcore);
    ArrayCheckOutput(hcore, overlap);
    ArrayCheckScratch(data_.Span(), overlap, hcore);
    ArrayCheckScratch(std::span(this, 1), overlap, hcore);
    CopyInto(Matrix(0), overlap);
    CopyInto(Matrix(1), hcore);
  }

  // Eq. (10), checked against the actual method/model identity of Run().
  template <class Method>
  void BackTransformInto(const Method& method,
                         const SCFResult<Scalar>& reference,
                         NDArray<Scalar, 2> coefficients4) const {
    (void)MakeFrame(reference.Molecule().View());
    ArrayRequire(reference.Report().converged && reference.Channels() == 1 &&
                     reference.Frame() == frame_ &&
                     reference.Identity() == SCFModelIdentity(method, *this),
                 ArrayErrorCode::kLayout);
    ArrayCheckScratch(data_.Span(), coefficients4);
    ArrayCheckScratch(std::span(this, 1), coefficients4);
    MatmulInto(Decoupling(), reference.Coefficients(), coefficients4);
  }

 private:
  NDArray<Scalar, 2> Matrix(std::size_t slot) {
    const auto n = frame_.dimension;
    return {data_.Span().subspan(slot * n * n, n * n), {n, n}};
  }
  NDArray<const Scalar, 2> Matrix(std::size_t slot) const {
    const auto n = frame_.dimension;
    return {data_.Span().subspan(slot * n * n, n * n), {n, n}};
  }
  NDArray<Scalar, 2> Lift() {
    const auto n = frame_.dimension;
    return {data_.Span().subspan(2 * n * n), {2 * n, n}};
  }
  NDArray<const Scalar, 2> Lift() const {
    const auto n = frame_.dimension;
    return {data_.Span().subspan(2 * n * n), {2 * n, n}};
  }
  std::shared_ptr<const MoleOwner> owner_;
  AOFrame frame_;
  BasisDigest molecule_identity_, identity_{};
  Buffer<Scalar> data_;
  AtomicPreparationReport preparation_;
};

// Wang section 2.1.2 in the inactive-reference, active-vacuum convention:
// Ecore + hactive + g4active, with raw chemists' integrals by default.
// All selections are explicit indices of the converged MP result; their order
// defines the output.
class X2CCorrActiveSpace {
 public:
  using Scalar = std::complex<double>;
  template <class Method, DiracOptions physical>
  X2CCorrActiveSpace(
      const Method& method, const SCFResult<Scalar>& reference,
      const X2CMP<physical>& model, std::span<const std::size_t> inactive,
      std::span<const std::size_t> active,
      JKAlgorithm algorithm = JKAlgorithm::kDirect,
      SpinorMOIntegralLayout layout = SpinorMOIntegralLayout::kRowMajor,
      ExecutionContext* local = nullptr,
      std::optional<SpinorMOPairRowSink> sink = {})
      : owner_(reference.Molecule().ResourceOwner()),
        frame_(reference.Frame()),
        ncore_(inactive.size()),
        nactive_(active.size()),
        canonical_pairs_(layout == SpinorMOIntegralLayout::kCanonicalPairs),
        streamed_(sink.has_value()) {
    const auto& molecule = reference.Molecule();
    ArrayRequire(
        reference.Report().converged && reference.Channels() == 1 &&
            model.MakeFrame(molecule.View()) == frame_ &&
            reference.Identity() == SCFModelIdentity(method, model) &&
            algorithm <= JKAlgorithm::kDirect &&
            (layout == SpinorMOIntegralLayout::kRowMajor ||
             (canonical_pairs_ && algorithm == JKAlgorithm::kDirect)) &&
            (!streamed_ || canonical_pairs_) && (!local || local->Size() == 1),
        ArrayErrorCode::kLayout);
    for (auto selected : {inactive, active}) {
      for (std::size_t i = 0; i < selected.size(); ++i) {
        ArrayRequire(selected[i] < reference.Report().rank,
                     ArrayErrorCode::kBounds);
        for (std::size_t j = 0; j < i; ++j) {
          ArrayRequire(selected[i] != selected[j], ArrayErrorCode::kLayout);
        }
      }
    }
    for (auto i : inactive) {
      ArrayRequire(reference.Occupations()[i] == 1. &&
                       std::ranges::find(active, i) == active.end(),
                   ArrayErrorCode::kLayout);
    }
    for (std::size_t i = 0; i < reference.Occupations().size(); ++i) {
      ArrayRequire(reference.Occupations()[i] == 0. ||
                       std::ranges::find(inactive, i) != inactive.end() ||
                       std::ranges::find(active, i) != active.end(),
                   ArrayErrorCode::kLayout);
    }
    const auto n = frame_.dimension, m = ArrayMultiply(2, n);
    const auto pairs = ArrayMultiply(nactive_, nactive_);
    const auto two_body_dimension =
        canonical_pairs_ ? PairCount(nactive_, PairKind::kAntisymmetric)
                         : pairs;
    const auto rows =
        sink ? sink->Rows(two_body_dimension) : two_body_dimension;
    const auto two_body_size = ArrayMultiply(rows, two_body_dimension);
    const auto payload = ArraySizeAdd(pairs, sink ? 0 : two_body_size);
    const auto selected = ArraySizeAdd(ncore_, nactive_);
    ArrayRequire(molecule.View().electrons >= 0 &&
                     ncore_ <= as<std::size_t>(molecule.View().electrons),
                 ArrayErrorCode::kLayout);
    electrons_ = as<std::size_t>(molecule.View().electrons) - ncore_;
    const auto fixed = ArraySizeAdd(
        sizeof(*this) + sizeof(BudgetAllocator<true>) +
            sizeof(TensorMemoryPlan<Scalar, 6>) + sizeof(Buffer<Scalar>),
        ArraySizeAdd(ArrayMultiply(payload, sizeof(Scalar)),
                     ArrayMultiply(selected, sizeof(std::size_t))));
    const auto available_in_molecule =
        owner_ ? owner_->AvailableBytes() : molecule.MaxMemoryBytes();
    const auto initial =
        local ? std::min(available_in_molecule, local->MemoryLimit())
              : available_in_molecule;
    ArrayRequire(fixed <= initial, ArrayErrorCode::kWorkspace);
    data_ = GtoAllocate<Scalar>(molecule.GetAllocator(), payload);
    indices_ = GtoAllocate<std::size_t>(molecule.GetAllocator(), selected);
    std::ranges::copy(inactive, indices_.Span().begin());
    std::ranges::copy(active,
                      indices_.Span().begin() + as<std::ptrdiff_t>(ncore_));
    BudgetAllocator budget(molecule.GetAllocator(), initial - fixed);
    const auto resource = budget.GetAllocator();
    const auto available = [&] {
      return initial - fixed - budget.Stats().live_bytes;
    };
    TensorMemoryPlan<Scalar, 6> memory;
    memory.Add(std::array{m, n});
    memory.Add(std::array{m, selected});
    for (int i = 0; i < 3; ++i) {
      memory.Add(std::array{m, m});
    }
    const auto tile = sink ? memory.Add(std::array{two_body_size}) : 0;
    auto scratch = GtoAllocate<Scalar>(resource, memory.elements);
    const NDArray<Scalar, 2> c4(memory.Bind(scratch.Span(), 0), {m, n}),
        chosen(memory.Bind(scratch.Span(), 1), {m, selected}),
        density(memory.Bind(scratch.Span(), 2), {m, m}),
        metric(memory.Bind(scratch.Span(), 3), {m, m}),
        h4(memory.Bind(scratch.Span(), 4), {m, m});
    model.BackTransformInto(method, reference, c4);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < selected; ++j) {
        chosen.At({i, j}) = c4.At({i, indices_.Span()[j]});
      }
    }
    const auto core = chosen.SliceAxis(1, NDArraySlice::Range(0, ncore_));
    const auto ca = chosen.SliceAxis(1, NDArraySlice::Range(ncore_, selected));
    MatmulInto(core, core.Adjoint(), density);
    std::optional<Runtime> runtime;
    std::optional<ExecutionContext> context;
    if (!local) {
      runtime.emplace();
      local = &context.emplace(*runtime);
    }
    GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                       AoRepresentation::kSpinor};
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const auto square4 = ArrayMultiply(m, m);
    const auto four = RkbOneBodyInto(
        molecule.View(), request, physical, metric, h4, resource, *local,
        ArraySizeAdd(available(), ArrayMultiply(2 * square4, sizeof(Scalar))));
    request.op = GtoOperator::kCoulomb;
    // The transform's admission includes these already-live caller arrays.
    const auto caller = ArrayMultiply(
        ArraySizeAdd(ArraySizeAdd(ArrayMultiply(m, nactive_), two_body_size),
                     ArraySizeAdd(ArrayMultiply(2, square4), pairs)),
        sizeof(Scalar));
    {
      const RkbJKPlan plan(molecule.View(), request, algorithm,
                           RkbHamiltonian<physical>{}, resource, *local,
                           ArraySizeAdd(available(), caller));
      RkbMOIntegralWorkspace workspace(
          plan, nactive_, 1, resource,
          JKContractionPolicy(algorithm, GtoSymmetry::kS1, 1, local->Policy()),
          1., layout, sink ? rows : 0);
      const DensityView<Scalar> frozen{four, density.AsConst(),
                                       DensitySymmetry::kHermitian};
      const NDArray<Scalar, 2> hactive(data_.Span().first(pairs),
                                       {nactive_, nactive_});
      const auto two = data_.Span().subspan(pairs);
      const auto nuclear_energy = NuclearRepulsion(molecule.View());
      const auto result = [&] {
        if (sink) {
          return workspace.StreamFrozenCoreAndPairRows(
              frozen, h4.AsConst(), ca.AsConst(), hactive,
              memory.Bind(scratch.Span(), tile), *sink, nuclear_energy);
        }
        if (canonical_pairs_) {
          return workspace.FrozenCoreAndPairIntegralsInto(
              frozen, h4.AsConst(), ca.AsConst(), hactive,
              {two, {two_body_dimension, two_body_dimension}}, nuclear_energy);
        }
        return workspace.FrozenCoreAndIntegralsInto(
            frozen, h4.AsConst(), ca.AsConst(), hactive,
            {two, {nactive_, nactive_, nactive_, nactive_}}, nuclear_energy);
      }();
      energy_ = result.first;
      report_ = result.second;
    }
    if (context) {
      context->Close();
      runtime->Shutdown();
    }
    BasisHash hash;
    hash.Text("autoqc-x2ccorr-inactive-reference-active-hamiltonian-v1");
    for (auto byte : reference.Identity()) {
      hash.Byte(byte);
    }
    hash.Word(ncore_);
    hash.Word(nactive_);
    for (auto i : indices_.Span()) {
      hash.Word(i);
    }
    for (auto value : chosen.Storage()) {
      hash.Word(std::bit_cast<std::uint64_t>(value.real()));
      hash.Word(std::bit_cast<std::uint64_t>(value.imag()));
    }
    identity_ = hash.Finish();
  }
  double CoreEnergy() const {
    return energy_;
  }
  const BasisDigest& Identity() const {
    return identity_;
  }
  const AOFrame& ReferenceFrame() const {
    return frame_;
  }
  std::size_t NumElectrons() const {
    return electrons_;
  }
  const JKReport& Report() const {
    return report_;
  }
  NDArray<const Scalar, 2> OneBody() const& {
    return {data_.Span().first(nactive_ * nactive_), {nactive_, nactive_}};
  }
  NDArray<const Scalar, 4> TwoBody() const& {
    ArrayRequire(!canonical_pairs_, ArrayErrorCode::kLayout);
    return {data_.Span().subspan(nactive_ * nactive_),
            {nactive_, nactive_, nactive_, nactive_}};
  }
  bool HasPairIntegrals() const {
    return canonical_pairs_ && !streamed_;
  }
  NDArray<const Scalar, 2> PairIntegrals() const& {
    ArrayRequire(HasPairIntegrals(), ArrayErrorCode::kLayout);
    const auto count = PairCount(nactive_, PairKind::kAntisymmetric);
    return {data_.Span().subspan(nactive_ * nactive_), {count, count}};
  }
  std::span<const std::size_t> InactiveOrbitals() const& {
    return indices_.Span().first(ncore_);
  }
  std::span<const std::size_t> ActiveOrbitals() const& {
    return indices_.Span().subspan(ncore_);
  }
  NDArray<const Scalar, 2> OneBody() const&& = delete;
  NDArray<const Scalar, 4> TwoBody() const&& = delete;
  NDArray<const Scalar, 2> PairIntegrals() const&& = delete;
  std::span<const std::size_t> InactiveOrbitals() const&& = delete;
  std::span<const std::size_t> ActiveOrbitals() const&& = delete;

 private:
  std::shared_ptr<const MoleOwner> owner_;
  AOFrame frame_;
  std::size_t ncore_, nactive_, electrons_ = 0;
  bool canonical_pairs_, streamed_;
  Buffer<Scalar> data_;
  Buffer<std::size_t> indices_;
  BasisDigest identity_{};
  double energy_ = 0;
  JKReport report_{};
};

template <DiracOptions physical>
struct TermTraits<OneBody<ElectronSpecies, X2CMP<physical>>> {
  static constexpr bool kValid = true;
  static constexpr bool kPointGroupScalar = true;
  using Species = std::tuple<ElectronSpecies>;
  using Representation = Spinor2C;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_X2CMP_HPP
