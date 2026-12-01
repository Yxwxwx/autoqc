#ifndef AUTOQC_MP_MP_HPP
#define AUTOQC_MP_MP_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "method.hpp"
#include "mol/gto.hpp"
#include "mol/gto_types.hpp"
#include "mp/kernels.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"
#include "wick/integrals.hpp"
#include "wick/reference.hpp"

namespace autoqc {

class ScratchSession;
class ScratchPath;
template <LapackScalar T>
class DistributedMP2Result;
template <LapackScalar T>
class DistributedMP2GradientResult;
template <class W, LapackScalar T>
class DistributedSpinMP2Result;
template <class W, LapackScalar T>
class DistributedSpinMP2GradientResult;
template <LapackScalar T>
using DistributedUnrestrictedMP2GradientResult =
    DistributedSpinMP2GradientResult<UhfWaveFunction, T>;

struct MP2Report {
  double reference_energy = 0, correlation_energy = 0, imaginary_energy = 0;
  double residual_norm = 0, singles_correlation_energy = 0;
  std::size_t occupied = 0, virtuals = 0, frozen_core = 0;
  std::array<std::size_t, 2> spin_occupied{}, spin_virtuals{};
  std::array<double, 3> block_correlation_energies{};
  std::size_t controlled_peak_upper_bound_bytes = 0, external_payload_bytes = 0;
  std::size_t integral_resident_bytes = 0, integral_spill_bytes = 0;
  std::uint64_t integral_io_read_bytes = 0, integral_io_written_bytes = 0;
  std::uint64_t response_io_read_bytes = 0, response_io_written_bytes = 0;
  double integral_io_seconds = 0.;
  // BLAS/LAPACK internal workspace is external and not capacity-controlled.
  bool unbounded_external = true, converged = false;
};

template <LapackScalar T>
static double RestrictedMP2PanelAmplitudesInto(
    NDArray<const T, 4> g, NDArray<T, 4> t, std::span<const std::size_t> owned,
    std::span<const std::size_t> occupied,
    std::span<const std::size_t> virtuals, std::span<const double> energies) {
  double residual = 0.;
  for (std::size_t i = 0; i < owned.size(); ++i) {
    for (std::size_t j = 0; j < occupied.size(); ++j) {
      for (std::size_t a = 0; a < virtuals.size(); ++a) {
        for (std::size_t b = 0; b < virtuals.size(); ++b) {
          const auto gap = energies[virtuals[a]] + energies[virtuals[b]] -
                           energies[owned[i]] - energies[occupied[j]];
          ArrayRequire(std::isfinite(gap) && gap != 0,
                       ArrayErrorCode::kNumeric);
          const auto numerator = ArrayConjugate(g.At({i, a, j, b}));
          const auto value = -numerator / gap;
          ArrayRequire(std::isfinite(std::real(value)) &&
                           std::isfinite(std::imag(value)),
                       ArrayErrorCode::kNumeric);
          t.At({i, j, a, b}) = value;
          residual = std::hypot(residual, std::abs(numerator + gap * value));
        }
      }
    }
  }
  return residual;
}

template <LapackScalar T>
class MP2Result {
 public:
  MP2Result(const MP2Result&) = delete;
  MP2Result& operator=(const MP2Result&) = delete;
  MP2Result(MP2Result&&) = default;
  MP2Result& operator=(MP2Result&&) = delete;
  ~MP2Result() = default;
  double TotalEnergy() const {
    return report_.reference_energy + report_.correlation_energy;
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
  NDArray<const T, 4> Amplitudes() const& {
    return {amplitudes_.Span(), shape_};
  }
  NDArray<const T, 4> Amplitudes() const&& = delete;
  const SCFResult<T>& Reference() const& {
    return reference_;
  }
  const SCFResult<T>& Reference() const&& = delete;

 private:
  template <class>
  friend class RestrictedMP2Method;
  MP2Result(SCFResult<T> reference, Buffer<T> amplitudes,
            std::array<std::size_t, 4> shape, MP2Report report)
      : reference_(std::move(reference)),
        amplitudes_(std::move(amplitudes)),
        shape_(shape),
        report_(report) {}
  // Keep the originating Mole resource alive until the Buffer is released.
  SCFResult<T> reference_;
  Buffer<T> amplitudes_;
  std::array<std::size_t, 4> shape_;
  MP2Report report_;
};

template <class Reference>
class RestrictedMP2Method {
 public:
  using T = Reference::Scalar;
  using MethodType = Method<
      typename Reference::HamiltonianType,
      CorrelatedWaveFunction<typename Reference::WaveFunctionType, MPSpec<2>>>;
  explicit RestrictedMP2Method(Reference reference)
      : reference_(std::move(reference)) {}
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
  RestrictedMP2Method WithFrozenCore(std::size_t count) const {
    auto configured = *this;
    configured.frozen_core_ = count;
    return configured;
  }
  RestrictedMP2Method WithBackend(GtoBackend backend) const {
    auto configured = *this;
    configured.backend_ = backend;
    return configured;
  }
  RestrictedMP2Method WithExecution(ExecutionPolicy execution) const {
    auto configured = *this;
    (void)ThreadingFor(execution);
    configured.execution_ = execution;
    return configured;
  }
  // Include mp/distributed.hpp for the owner-local result and execution path.
  DistributedMP2Result<T> Run(ExecutionContext& context) const;
  // Include mp/distributed_response.hpp and link autoqc::mp_autodiff.
  DistributedMP2GradientResult<T> RunWithCorrelationGradient(
      ExecutionContext& context) const;
#if defined(AUTOQC_USE_HDF5)
  DistributedMP2Result<T> Run(ScratchSession& scratch) const;
  DistributedMP2GradientResult<T> RunWithCorrelationGradient(
      ScratchSession& scratch) const;
  // Include mp/checkpoint.hpp to persist or restore owner-local amplitudes.
  ScratchPath SaveCheckpoint(ScratchSession& session,
                             const DistributedMP2Result<T>& result,
                             std::string_view name = "rmp2.chk",
                             std::uint64_t generation = 1) const;
  DistributedMP2Result<T> LoadCheckpoint(ExecutionContext& context,
                                         std::string_view path,
                                         std::uint64_t generation = 0) const;
#endif
  MP2Result<T> Run() const {
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
    reference_.Validate();
    const auto& scf = reference_.SCF();
    const auto& molecule = scf.Molecule();
    const auto owner = molecule.ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    const auto frame = scf.Frame();
    ArrayRequire(
        scf.Channels() == 1 && frame.layout == AOFrameLayout::kNative &&
            frame.representation <= AoRepresentation::kSpherical &&
            frame == MakeAOFrame(molecule.View(), frame.representation),
        ArrayErrorCode::kLayout);
    const auto allocator = molecule.GetAllocator();
    BudgetAllocator phase(allocator, owner->AvailableBytes());
    const EinsumExecutionPolicy execution{
        execution_.max_threads,
        execution_.mode == ExecutionMode::kSerial ? EinsumThreading::kSerial
        : execution_.mode == ExecutionMode::kInnerBlas ? EinsumThreading::kGemm
                                                       : EinsumThreading::kAuto,
        execution_.blas};
    ValidateCanonicalCorrelatedOrbitals(scf, phase.GetAllocator(),
                                        owner->AvailableBytes(), execution);
    const auto rank = scf.Report().rank, n = frame.dimension;
    auto columns = GtoAllocate<std::size_t>(phase.GetAllocator(), rank);
    const auto [active, virtuals] = SelectRestrictedCorrelatedColumns(
        scf.Occupations(), frozen_core_, columns.Span());
    const auto o = columns.Span().first(active),
               v = columns.Span().subspan(active, virtuals);
    const std::array<std::size_t, 4> amplitude_shape{active, active, virtuals,
                                                     virtuals};
    const std::array<std::size_t, 4> integral_shape{active, virtuals, active,
                                                    virtuals};
    const auto count = ArrayProduct(amplitude_shape);
    MP2Report report;
    report.reference_energy = scf.Report().energy;
    report.occupied = active;
    report.virtuals = virtuals;
    report.frozen_core = frozen_core_;
    const auto model = reference_.HamiltonianModel();
    const auto scale = model.CoulombScale();
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    const auto coefficient = scf.Coefficients();
    const NDArray<const T, 2> c(
        coefficient.Storage(), {n, rank},
        {coefficient.strides()[0], coefficient.strides()[1]},
        coefficient.Origin(), coefficient.IsConjugated());
    const AO2MODataVersion revision{scf.Identity(), 1};
    const AO2MOSelection<T> co{frame, revision, c, o},
        cv{frame, revision, c, v};
    const auto request = GeneralAO2MO(co, cv, co, cv);
    const std::array frames{frame, frame, frame, frame};
    const auto ao_count = count ? ArrayProduct(std::array{n, n, n, n}) : 0;
    const auto transform_bytes =
        count ? ArraySizeAdd(
                    sizeof(AO2MODenseWorkspace<T>),
                    AO2MODenseWorkspace<T>::Query(frames, request).Bytes())
              : 0;
    const auto data_bytes =
        ArraySizeAdd(ArrayMultiply(ArrayMultiply(count, 2), sizeof(T)),
                     ArrayMultiply(ao_count, sizeof(double)));
    ArrayRequire(
        ArraySizeAdd(data_bytes, transform_bytes) <= owner->AvailableBytes(),
        ArrayErrorCode::kWorkspace);
    auto amplitudes = GtoAllocate<T>(allocator, count);
    auto integrals = GtoAllocate<T>(phase.GetAllocator(), count);
    NDArray<T, 4> t(amplitudes.Span(), amplitude_shape),
        g(integrals.Span(), integral_shape);
    if (count) {
      auto ao = GtoAllocate<double>(phase.GetAllocator(), ao_count);
      NDArray<double, 4> source(ao.Span(), {n, n, n, n});
      Runtime runtime(false);
      ExecutionContext context(runtime, execution_);
      GtoRequest integral_request(backend_, GtoOperator::kCoulomb,
                                  frame.representation);
      integral_request.memory_mode = GtoMemoryMode::kAllowExternal;
      {
        const GtoPlan plan(integral_request, molecule.View(), GtoSymmetry::kS1,
                           phase.GetAllocator(), owner->AvailableBytes());
        const auto external = plan.ExternalMemory();
        const auto workers = execution_.mode == ExecutionMode::kOuterParallel
                                 ? as<std::size_t>(execution_.max_threads)
                                 : 1UZ;
        report.external_payload_bytes =
            ArrayMultiply(workers, ArraySizeAdd(external.packing_payload_bytes,
                                                external.batch_payload_bytes));
        report.unbounded_external |= external.unbounded_internal;
        auto reservation =
            owner->ReserveExternalBytes(report.external_payload_bytes);
        plan.Into(molecule.View(), source.AsDynamic(), phase.GetAllocator(),
                  context);
      }
      AO2MODenseWorkspace<T> transform(frames, request, phase.GetAllocator(),
                                       owner->AvailableBytes());
      transform.ExecuteInto(source.AsConst(), g, execution);
      context.Close();
      runtime.Shutdown();
      for (auto& value : integrals.Span()) {
        value *= scale;
        ArrayRequire(
            std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
            ArrayErrorCode::kNumeric);
      }
      report.residual_norm = RestrictedMP2PanelAmplitudesInto(
          g.AsConst(), t, o, o, v, scf.Energies());
    }
    std::array<T, 1> energy{};
    const auto cg = g.AsConst(), ct = t.AsConst();
    const std::array inputs{cg.AsDynamic(), ct.AsDynamic()};
    NDArray<T, 0> output(energy, {});
    RestrictedMP2OwnerEnergyInto(inputs, output.AsDynamic());
    report.correlation_energy = std::real(energy[0]);
    report.imaginary_energy = std::imag(energy[0]);
    ArrayRequire(std::isfinite(report.correlation_energy) &&
                     std::abs(report.imaginary_energy) <=
                         1e-10 * (1 + std::abs(report.correlation_energy)),
                 ArrayErrorCode::kNumeric);
    report.converged = report.residual_norm <=
                       1e-10 * (1 + std::abs(report.correlation_energy));
    report.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(phase.Stats().peak_bytes, amplitudes.Bytes());
    return MP2Result<T>(scf, std::move(amplitudes), amplitude_shape, report);
  }

 private:
  DistributedMP2GradientResult<T> RunCorrelationGradient(
      ExecutionContext& context, ScratchSession* scratch) const;
  template <class Differentiate = std::nullptr_t>
  DistributedMP2Result<T> RunDistributed(
      ExecutionContext& context, ScratchSession* scratch,
      Differentiate* differentiate = nullptr) const;
  Reference reference_;
  std::size_t frozen_core_ = 0;
#ifdef AUTOQC_GTO_BACKEND
  GtoBackend backend_ = kGtoBackend;
#else
  GtoBackend backend_ = GtoBackend::kMd;
#endif
  ExecutionPolicy execution_;
};

// Frozen columns are selected in the shared spatial basis, before any rotation.
inline std::array<std::pair<std::size_t, std::size_t>, 2> SelectRohfMPColumns(
    std::span<const double> alpha, std::span<const double> beta,
    std::size_t frozen, std::span<std::size_t> columns) {
  const auto rank = alpha.size();
  ArrayRequire(beta.size() == rank && columns.size() >= ArrayMultiply(2, rank),
               ArrayErrorCode::kShape);
  for (auto occupations : {alpha, beta}) {
    ArrayRequire(
        !ArrayRangesOverlap(
            columns.data(), ArrayMultiply(columns.size(), sizeof(std::size_t)),
            occupations.data(), ArrayMultiply(rank, sizeof(double))),
        ArrayErrorCode::kAliasing);
  }
  std::size_t closed = 0;
  bool open_alpha = false, open_beta = false;
  for (std::size_t p = 0; p < rank; ++p) {
    ArrayRequire(
        (alpha[p] == 0 || alpha[p] == 1) && (beta[p] == 0 || beta[p] == 1),
        ArrayErrorCode::kLayout);
    closed += alpha[p] == 1 && beta[p] == 1;
    open_alpha |= alpha[p] == 1 && beta[p] == 0;
    open_beta |= alpha[p] == 0 && beta[p] == 1;
  }
  ArrayRequire(!(open_alpha && open_beta), ArrayErrorCode::kLayout);
  ArrayRequire(frozen <= closed, ArrayErrorCode::kBounds);
  std::array<std::pair<std::size_t, std::size_t>, 2> sizes{};
  for (std::size_t spin = 0; spin < 2; ++spin) {
    const auto occupations = spin ? beta : alpha;
    std::size_t seen = 0, cursor = 0;
    for (std::size_t p = 0; p < rank; ++p) {
      const bool core = alpha[p] == 1 && beta[p] == 1 && seen++ < frozen;
      if (occupations[p] == 1 && !core) {
        columns[spin * rank + cursor++] = p;
      }
    }
    sizes[spin].first = cursor;
    for (std::size_t p = 0; p < rank; ++p) {
      if (occupations[p] == 0) {
        columns[spin * rank + cursor++] = p;
      }
    }
    sizes[spin].second = cursor - sizes[spin].first;
  }
  return sizes;
}

template <LapackScalar T>
void PrepareRohfMP2OrbitalsInto(
    const SCFResult<T>& reference,
    const std::array<std::span<const std::size_t>, 2>& columns,
    const std::array<std::size_t, 2>& no,
    const std::array<NDArray<T, 2>, 2>& output,
    const std::array<NDArray<T, 1>, 2>& energies,
    const std::array<NDArray<T, 2>, 2>& fov, Allocator allocator,
    std::size_t byte_limit, const EinsumExecutionPolicy& execution) {
  const auto rank = reference.Report().rank, n = reference.Frame().dimension;
  ArrayRequire(reference.Channels() == 2, ArrayErrorCode::kLayout);
  const auto c =
      reference.Coefficients().SliceAxis(1, NDArraySlice::Range(0, rank));
  const auto cb =
      reference.Coefficients(1).SliceAxis(1, NDArraySlice::Range(0, rank));
  const std::array outputs{output[0].AsDynamic(),   output[1].AsDynamic(),
                           energies[0].AsDynamic(), energies[1].AsDynamic(),
                           fov[0].AsDynamic(),      fov[1].AsDynamic()};
  for (std::size_t spin = 0; spin < 2; ++spin) {
    const auto active = columns[spin].size();
    ArrayRequire(no[spin] <= active && active <= rank &&
                     output[spin].shape()[0] == n &&
                     output[spin].shape()[1] == active &&
                     energies[spin].Size() == active &&
                     fov[spin].shape()[0] == no[spin] &&
                     fov[spin].shape()[1] == active - no[spin],
                 ArrayErrorCode::kShape);
    ArrayRequire(output[spin].IsContiguous(), ArrayErrorCode::kLayout);
    for (std::size_t p = 0; p < active; ++p) {
      ArrayRequire(columns[spin][p] < rank, ArrayErrorCode::kBounds);
      for (std::size_t q = 0; q < p; ++q) {
        ArrayRequire(columns[spin][p] != columns[spin][q],
                     ArrayErrorCode::kLayout);
      }
    }
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    ArrayCheckOutput(outputs[i], c, cb, reference.Overlap(), reference.Fock(0),
                     reference.Fock(1));
    for (const auto selected : columns) {
      ArrayCheckScratch(selected, outputs[i]);
    }
    for (std::size_t j = 0; j < i; ++j) {
      ArrayCheckOutput(outputs[i], outputs[j]);
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t p = 0; p < rank; ++p) {
      ArrayRequire(std::abs(c.At({i, p}) - cb.At({i, p})) <= 1e-12,
                   ArrayErrorCode::kLayout);
    }
  }
  TensorMemoryPlan<T, 5> memory;
  memory.Add(std::array{n, rank});
  memory.Add(std::array{rank, rank});
  memory.Add(std::array{n, rank});
  memory.Add(std::array{rank, rank});
  memory.Add(std::array{rank, rank});
  const auto work_size = EighWorkspace<T>(rank, false);
  auto needed =
      ArraySizeAdd(memory.Bytes(), ArrayMultiply(work_size.scalar, sizeof(T)));
  needed = ArraySizeAdd(
      needed,
      ArrayMultiply(ArraySizeAdd(work_size.real, rank), sizeof(double)));
  needed = ArraySizeAdd(needed, ArrayMultiply(work_size.integer, sizeof(int)));
  ArrayRequire(needed <= byte_limit, ArrayErrorCode::kWorkspace);
  auto backing = memory.Allocate(allocator);
  if (!backing) {
    throw std::bad_alloc();
  }
  auto scalar = GtoAllocate<T>(allocator, work_size.scalar);
  auto real = GtoAllocate<double>(allocator, work_size.real);
  auto integer = GtoAllocate<int>(allocator, work_size.integer);
  auto values = GtoAllocate<double>(allocator, rank);
  const LapackWorkspace<T> workspace{scalar.Span(), real.Span(),
                                     integer.Span()};
  auto& buffer = backing.Value();
  NDArray<T, 2> product(memory.Bind(buffer.Span(), 0), {n, rank}),
      matrix(memory.Bind(buffer.Span(), 1), {rank, rank});
  ArrayRequire(MatmulWorkspace(reference.Overlap(), c, product) == 0 &&
                   MatmulWorkspace(c.Adjoint(), product.AsConst(), matrix) == 0,
               ArrayErrorCode::kWorkspace);
  MatmulInto(execution, reference.Overlap(), c, product);
  MatmulInto(execution, c.Adjoint(), product.AsConst(), matrix);
  for (std::size_t p = 0; p < rank; ++p) {
    for (std::size_t q = 0; q < rank; ++q) {
      ArrayRequire(std::abs(matrix.At({p, q}) - T(p == q ? 1 : 0)) <= 1e-8,
                   ArrayErrorCode::kNumeric);
    }
  }
  const auto backend = execution.blas;
  const BlasThreadScope threads(backend.local_thread_override ? 1 : 0);
  for (std::size_t spin = 0; spin < 2; ++spin) {
    const auto active = columns[spin].size();
    MatmulInto(execution, reference.Fock(spin), c, product);
    MatmulInto(execution, c.Adjoint(), product.AsConst(), matrix);
    for (std::size_t p = 0; p < rank; ++p) {
      for (std::size_t q = 0; q < rank; ++q) {
        const auto value = matrix.At({p, q});
        ArrayRequire(std::isfinite(std::real(value)) &&
                         std::isfinite(std::imag(value)) &&
                         std::abs(value - ArrayConjugate(matrix.At({q, p}))) <=
                             1e-10 * (1 + std::abs(value)),
                     ArrayErrorCode::kNumeric);
      }
    }
    NDArray<T, 2> basis(
        memory.Bind(buffer.Span(), 2).first(ArrayMultiply(n, active)),
        {n, active});
    NDArray<T, 2> rotation(
        memory.Bind(buffer.Span(), 3).first(ArrayMultiply(active, active)),
        {active, active});
    std::fill(rotation.Storage().begin(), rotation.Storage().end(), T{});
    for (std::size_t mu = 0; mu < n; ++mu) {
      for (std::size_t p = 0; p < active; ++p) {
        basis.At({mu, p}) = c.At({mu, columns[spin][p]});
      }
    }
    for (std::size_t part = 0; part < 2; ++part) {
      const auto begin = part ? no[spin] : 0UZ,
                 dim = part ? active - no[spin] : no[spin];
      if (!dim) {
        continue;
      }
      const auto count = ArrayMultiply(dim, dim);
      NDArray<T, 2> block(memory.Bind(buffer.Span(), 4).first(count),
                          {dim, dim}),
          vectors(memory.Bind(buffer.Span(), 0).first(count), {dim, dim});
      for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = 0; j < dim; ++j) {
          block.At({i, j}) =
              matrix.At({columns[spin][begin + i], columns[spin][begin + j]});
        }
      }
      NDArray<double, 1> eigenvalues(values.Span().first(dim), {dim});
      ArrayRequire(
          EighInto(block.AsConst(), eigenvalues, vectors, workspace) == 0,
          ArrayErrorCode::kBackend);
      for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = 0; j < dim; ++j) {
          rotation.At({begin + i, begin + j}) = vectors.At({i, j});
        }
      }
    }
    MatmulInto(execution, basis.AsConst(), rotation.AsConst(), output[spin]);
    NDArray<T, 2> fc(
        memory.Bind(buffer.Span(), 0).first(ArrayMultiply(n, active)),
        {n, active}),
        semi(memory.Bind(buffer.Span(), 4).first(ArrayMultiply(active, active)),
             {active, active});
    MatmulInto(execution, reference.Fock(spin), output[spin].AsConst(), fc);
    MatmulInto(execution, output[spin].Adjoint(), fc.AsConst(), semi);
    for (std::size_t p = 0; p < active; ++p) {
      energies[spin].At({p}) = T(std::real(semi.At({p, p})));
      ArrayRequire(std::isfinite(std::real(energies[spin].At({p}))),
                   ArrayErrorCode::kNumeric);
    }
    for (std::size_t i = 0; i < no[spin]; ++i) {
      for (std::size_t a = 0; a < active - no[spin]; ++a) {
        fov[spin].At({i, a}) = semi.At({i, no[spin] + a});
      }
    }
  }
}

template <class W, LapackScalar T>
class SpinMP2Result {
 public:
  SpinMP2Result(const SpinMP2Result&) = delete;
  SpinMP2Result& operator=(const SpinMP2Result&) = delete;
  SpinMP2Result(SpinMP2Result&&) = default;
  SpinMP2Result& operator=(SpinMP2Result&&) = delete;
  ~SpinMP2Result() = default;
  double TotalEnergy() const {
    return report_.reference_energy + report_.correlation_energy;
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
  const SCFResult<T>& Reference() const& {
    return reference_;
  }
  const SCFResult<T>& Reference() const&& = delete;
  NDArray<const T, 4> Amplitudes() const&
    requires std::same_as<W, GhfWaveFunction>
  {
    return Block(0);
  }
  NDArray<const T, 4> Amplitudes() const&& = delete;
  NDArray<const T, 4> AmplitudesAA() const&
    requires(std::same_as<W, UhfWaveFunction> ||
             std::same_as<W, RohfWaveFunction>)
  {
    return Block(0);
  }
  NDArray<const T, 4> AmplitudesAA() const&& = delete;
  NDArray<const T, 4> AmplitudesAB() const&
    requires(std::same_as<W, UhfWaveFunction> ||
             std::same_as<W, RohfWaveFunction>)
  {
    return Block(1);
  }
  NDArray<const T, 4> AmplitudesAB() const&& = delete;
  NDArray<const T, 4> AmplitudesBB() const&
    requires(std::same_as<W, UhfWaveFunction> ||
             std::same_as<W, RohfWaveFunction>)
  {
    return Block(2);
  }
  NDArray<const T, 4> AmplitudesBB() const&& = delete;

  NDArray<const T, 2> SemiCanonicalCoefficients(std::size_t spin) const&
    requires std::same_as<W, RohfWaveFunction>
  {
    ArrayRequire(spin < 2, ArrayErrorCode::kBounds);
    const auto active =
        ArraySizeAdd(report_.spin_occupied[spin], report_.spin_virtuals[spin]);
    return {ReferenceSlot(spin), {reference_.Frame().dimension, active}};
  }
  NDArray<const T, 2> SemiCanonicalCoefficients(std::size_t) const&& = delete;
  std::span<const T> SemiCanonicalEnergies(std::size_t spin) const&
    requires std::same_as<W, RohfWaveFunction>
  {
    ArrayRequire(spin < 2, ArrayErrorCode::kBounds);
    return ReferenceSlot(2 + spin);
  }
  std::span<const T> SemiCanonicalEnergies(std::size_t) const&& = delete;
  NDArray<const T, 2> SinglesAlpha() const&
    requires std::same_as<W, RohfWaveFunction>
  {
    return {ReferenceSlot(4),
            {report_.spin_occupied[0], report_.spin_virtuals[0]}};
  }
  NDArray<const T, 2> SinglesAlpha() const&& = delete;
  NDArray<const T, 2> SinglesBeta() const&
    requires std::same_as<W, RohfWaveFunction>
  {
    return {ReferenceSlot(5),
            {report_.spin_occupied[1], report_.spin_virtuals[1]}};
  }
  NDArray<const T, 2> SinglesBeta() const&& = delete;

 private:
  template <class>
  friend class SpinMP2Method;
  template <class, LapackScalar>
  friend class DistributedSpinMP2Result;
  static constexpr std::size_t kBlocks =
      std::same_as<W, GhfWaveFunction> ? 1 : 3;
  using Memory = TensorMemoryPlan<T, kBlocks>;
  using Shapes = std::array<std::array<std::size_t, 4>, kBlocks>;
  struct SemiCanonicalData {
    TensorMemoryPlan<T, 6> memory;
    Buffer<T> values;
  };
  using ReferenceData =
      std::conditional_t<std::same_as<W, RohfWaveFunction>, SemiCanonicalData,
                         std::array<std::byte, 0>>;
  std::span<const T> ReferenceSlot(std::size_t slot) const
    requires std::same_as<W, RohfWaveFunction>
  {
    return reference_data_.values.Span().subspan(
        reference_data_.memory.offsets[slot],
        reference_data_.memory.counts[slot]);
  }
  SpinMP2Result(SCFResult<T> reference, Buffer<T> amplitudes, Memory memory,
                Shapes shapes, MP2Report report, ReferenceData reference_data)
      : reference_(std::move(reference)),
        amplitudes_(std::move(amplitudes)),
        memory_(memory),
        shapes_(shapes),
        report_(report),
        reference_data_(std::move(reference_data)) {}
  NDArray<const T, 4> Block(std::size_t block) const {
    return {amplitudes_.Span().subspan(memory_.offsets[block],
                                       memory_.counts[block]),
            shapes_[block]};
  }
  // The resource lease must outlive the amplitude buffer.
  SCFResult<T> reference_;
  Buffer<T> amplitudes_;
  Memory memory_;
  Shapes shapes_;
  MP2Report report_;
  [[no_unique_address]] ReferenceData reference_data_;
};

template <class Reference>
class SpinMP2Method {
 public:
  using T = Reference::Scalar;
  using W = Reference::WaveFunctionType;
  using MethodType = Method<typename Reference::HamiltonianType,
                            CorrelatedWaveFunction<W, MPSpec<2>>>;
  explicit SpinMP2Method(Reference reference)
      : reference_(std::move(reference)) {}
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
  SpinMP2Method WithFrozenCore(std::size_t count) const {
    auto configured = *this;
    configured.frozen_core_ = count;
    return configured;
  }
  SpinMP2Method WithBackend(GtoBackend backend) const {
    auto configured = *this;
    configured.backend_ = backend;
    return configured;
  }
  SpinMP2Method WithExecution(ExecutionPolicy execution) const {
    auto configured = *this;
    (void)ThreadingFor(execution);
    configured.execution_ = execution;
    return configured;
  }
  // Include mp/distributed.hpp for the owner-local execution path.
  DistributedSpinMP2Result<W, T> Run(ExecutionContext& context) const;
  // Include mp/distributed_response.hpp and link autoqc::mp_autodiff.
  DistributedSpinMP2GradientResult<W, T> RunWithCorrelationGradient(
      ExecutionContext& context) const
    requires(std::same_as<W, UhfWaveFunction> ||
             std::same_as<W, GhfWaveFunction> ||
             std::same_as<W, RohfWaveFunction>);

#if defined(AUTOQC_USE_HDF5)
  DistributedSpinMP2Result<W, T> Run(ScratchSession& scratch) const;
  ScratchPath SaveCheckpoint(ScratchSession& session,
                             const DistributedSpinMP2Result<W, T>& result,
                             std::string_view name,
                             std::uint64_t generation = 0) const;
  DistributedSpinMP2Result<W, T> LoadCheckpoint(
      ExecutionContext& context, std::string_view path,
      std::uint64_t generation = 0) const;

  DistributedSpinMP2GradientResult<W, T> RunWithCorrelationGradient(
      ScratchSession& scratch) const
    requires(std::same_as<W, UhfWaveFunction> ||
             std::same_as<W, GhfWaveFunction> ||
             std::same_as<W, RohfWaveFunction>);

#endif
  SpinMP2Result<W, T> Run() const {
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
    reference_.Validate();
    const auto& scf = reference_.SCF();
    const auto& molecule = scf.Molecule();
    const auto owner = molecule.ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    const auto frame = MakeAOFrame(molecule.View(), scf.Frame().representation);
    ArrayRequire(frame.representation <= AoRepresentation::kSpherical &&
                     scf.Channels() == kChannels,
                 ArrayErrorCode::kLayout);
    if constexpr (!std::same_as<W, GhfWaveFunction>) {
      ArrayRequire(scf.Frame() == frame, ArrayErrorCode::kLayout);
    } else {
      ArrayRequire(
          scf.Frame() == MakeAOFrame(molecule.View(), frame.representation,
                                     AOFrameLayout::kSpinStacked),
          ArrayErrorCode::kLayout);
    }
    const auto allocator = molecule.GetAllocator();
    BudgetAllocator phase(allocator, owner->AvailableBytes());
    const EinsumExecutionPolicy execution{
        execution_.max_threads,
        execution_.mode == ExecutionMode::kSerial ? EinsumThreading::kSerial
        : execution_.mode == ExecutionMode::kInnerBlas ? EinsumThreading::kGemm
                                                       : EinsumThreading::kAuto,
        execution_.blas};
    MP2Report report;
    auto orbitals = PrepareOrbitals(report, frame, phase, allocator, execution,
                                    [&] { return owner->AvailableBytes(); });
    const auto& occupied = orbitals.occupied;
    const auto& virtuals = orbitals.virtuals;
    const auto& eo = orbitals.eo;
    const auto& ev = orbitals.ev;
    const auto& coefficients = orbitals.coefficients;
    const auto& reference_data = orbitals.reference_data;
    const auto n = frame.dimension;
    const auto model = reference_.HamiltonianModel();
    const auto scale = model.CoulombScale();
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    typename SpinMP2Result<W, T>::Memory memory;
    typename SpinMP2Result<W, T>::Shapes shapes;
    const std::array frames{frame, frame, frame, frame};
    const AO2MODataVersion revision{scf.Identity(), 1};
    const auto request_for = [&](std::size_t left, std::size_t right,
                                 std::size_t sigma, std::size_t tau) {
      const AO2MOSelection<T> co{frame, revision, coefficients[sigma],
                                 occupied[left], sigma},
          cv{frame, revision, coefficients[sigma], virtuals[left], sigma},
          right_occupied{frame, revision, coefficients[tau], occupied[right],
                         tau},
          dv{frame, revision, coefficients[tau], virtuals[right], tau};
      return GeneralAO2MO(co, cv, right_occupied, dv);
    };
    std::size_t max_count = 0, transform_bytes = 0;
    for (std::size_t block = 0; block < kBlocks; ++block) {
      const auto left = block == 2 ? 1UZ : 0UZ, right = block ? 1UZ : 0UZ;
      shapes[block] = {occupied[left].size(), occupied[right].size(),
                       virtuals[left].size(), virtuals[right].size()};
      memory.Add(shapes[block]);
      const auto count = ArrayProduct(shapes[block]);
      // Fewer than two occupied/virtual orbitals has no same-spin pair.
      if (count &&
          (block == 1 || (shapes[block][0] >= 2 && shapes[block][2] >= 2))) {
        max_count = std::max(max_count, count);
        transform_bytes = std::max(
            transform_bytes,
            ArraySizeAdd(sizeof(AO2MODenseWorkspace<T>),
                         AO2MODenseWorkspace<T>::Query(
                             frames, request_for(left, right, left, right))
                             .Bytes()));
      }
    }
    const auto scratch_bytes =
        ArrayMultiply(ArrayMultiply(2, max_count), sizeof(T));
    const auto ao_bytes =
        max_count ? ArrayMultiply(ArrayProduct(std::array{n, n, n, n}),
                                  sizeof(double))
                  : 0;
    ArrayRequire(
        ArraySizeAdd(memory.Bytes(),
                     ArraySizeAdd(scratch_bytes,
                                  ArraySizeAdd(ao_bytes, transform_bytes))) <=
            owner->AvailableBytes(),
        ArrayErrorCode::kWorkspace);
    auto amplitude_result = memory.Allocate(allocator);
    if (!amplitude_result) {
      throw std::bad_alloc();
    }
    auto amplitudes = std::move(amplitude_result.Value());
    std::fill(amplitudes.Span().begin(), amplitudes.Span().end(), T{});
    auto accumulated = GtoAllocate<T>(phase.GetAllocator(), max_count);
    auto temporary = GtoAllocate<T>(phase.GetAllocator(), max_count);
    if (max_count) {
      const auto external = WithCorrelatedAOERI(
          scf, backend_, execution_, phase.GetAllocator(),
          owner->AvailableBytes(),
          [&](NDArray<const double, 4> source, AOFrame) {
            for (std::size_t block = 0; block < kBlocks; ++block) {
              const auto left = block == 2 ? 1UZ : 0UZ,
                         right = block ? 1UZ : 0UZ;
              const bool opposite =
                  !std::same_as<W, GhfWaveFunction> && block == 1;
              const auto shape = shapes[block];
              const auto count = ArrayProduct(shape);
              if (!count || (!opposite && (shape[0] < 2 || shape[2] < 2))) {
                continue;
              }
              const std::array integral_shape{shape[0], shape[2], shape[1],
                                              shape[3]};
              NDArray<T, 4> g(accumulated.Span().first(count), integral_shape);
              NDArray<T, 4> panel(temporary.Span().first(count),
                                  integral_shape);
              NDArray<T, 4> t(memory.Bind(amplitudes.Span(), block), shape);
              if constexpr (!std::same_as<W, GhfWaveFunction>) {
                const auto transform = [&](std::size_t sigma, std::size_t tau) {
                  const auto request = request_for(left, right, sigma, tau);
                  AO2MODenseWorkspace<T> workspace(frames, request,
                                                   phase.GetAllocator(),
                                                   owner->AvailableBytes());
                  workspace.ExecuteInto(source, panel, execution);
                  for (std::size_t p = 0; p < count; ++p) {
                    g.Storage()[p] += panel.Storage()[p];
                  }
                };
                std::fill(g.Storage().begin(), g.Storage().end(), T{});
                transform(left, right);
              } else {
                const std::array components{request_for(left, right, 0, 0),
                                            request_for(left, right, 1, 1)};
                AO2MODenseWorkspace<T> workspace(frames, components[0],
                                                 phase.GetAllocator(),
                                                 owner->AvailableBytes());
                workspace.ExecuteInto(source, components, g, panel.Storage(),
                                      execution);
              }
              for (auto& value : g.Storage()) {
                value *= scale;
                ArrayRequire(std::isfinite(std::real(value)) &&
                                 std::isfinite(std::imag(value)),
                             ArrayErrorCode::kNumeric);
              }
              NDArray<T, 4> antisymmetric(temporary.Span().first(count), shape);
              for (std::size_t i = 0; i < shape[0]; ++i) {
                for (std::size_t j = 0; j < shape[1]; ++j) {
                  for (std::size_t a = 0; a < shape[2]; ++a) {
                    for (std::size_t b = 0; b < shape[3]; ++b) {
                      if (!opposite && (i == j || a == b)) {
                        antisymmetric.At({i, j, a, b}) = T{};
                        t.At({i, j, a, b}) = T{};
                        continue;
                      }
                      const T value = g.At({i, a, j, b}) -
                                      (opposite ? T{} : g.At({i, b, j, a}));
                      if (!opposite) {
                        antisymmetric.At({i, j, a, b}) = value;
                      }
                      const auto gap =
                          std::real(ev[left].At({a}) + ev[right].At({b}) -
                                    eo[left].At({i}) - eo[right].At({j}));
                      ArrayRequire(std::isfinite(gap) && gap != 0,
                                   ArrayErrorCode::kNumeric);
                      const T amplitude = -ArrayConjugate(value) / gap;
                      ArrayRequire(std::isfinite(std::real(amplitude)) &&
                                       std::isfinite(std::imag(amplitude)),
                                   ArrayErrorCode::kNumeric);
                      t.At({i, j, a, b}) = amplitude;
                    }
                  }
                }
              }
              const auto ct = t.AsConst();
              std::array<T, 1> energy{};
              NDArray<T, 0> output(energy, {});
              NDArray<T, 4> residual(opposite ? temporary.Span().first(count)
                                              : accumulated.Span().first(count),
                                     shape);
              if (opposite) {
                const auto cg = g.AsConst();
                const std::array energy_inputs{cg.AsDynamic(), ct.AsDynamic()};
                OppositeSpinMP2EnergyInto(energy_inputs, output.AsDynamic());
                const std::array residual_inputs{
                    cg.AsDynamic(),       ct.AsDynamic(),
                    eo[left].AsDynamic(), eo[right].AsDynamic(),
                    ev[left].AsDynamic(), ev[right].AsDynamic()};
                OppositeSpinMP2ResidualInto(residual_inputs,
                                            residual.AsDynamic());
              } else {
                const auto cv = antisymmetric.AsConst();
                const std::array energy_inputs{cv.AsDynamic(), ct.AsDynamic()};
                CanonicalMP2EnergyInto(energy_inputs, output.AsDynamic());
                const std::array residual_inputs{cv.AsDynamic(), ct.AsDynamic(),
                                                 eo[left].AsDynamic(),
                                                 ev[left].AsDynamic()};
                CanonicalMP2ResidualInto(residual_inputs, residual.AsDynamic());
              }
              ArrayRequire(std::isfinite(std::real(energy[0])) &&
                               std::isfinite(std::imag(energy[0])),
                           ArrayErrorCode::kNumeric);
              report.block_correlation_energies[block] = std::real(energy[0]);
              report.correlation_energy += std::real(energy[0]);
              report.imaginary_energy += std::imag(energy[0]);
              for (const auto value : residual.Storage()) {
                ArrayRequire(std::isfinite(std::real(value)) &&
                                 std::isfinite(std::imag(value)),
                             ArrayErrorCode::kNumeric);
                report.residual_norm =
                    std::hypot(report.residual_norm, std::abs(value));
              }
            }
          });
      report.external_payload_bytes = external.first;
      report.unbounded_external |= external.second;
    }
    ArrayRequire(std::isfinite(report.correlation_energy) &&
                     std::abs(report.imaginary_energy) <=
                         1e-10 * (1 + std::abs(report.correlation_energy)),
                 ArrayErrorCode::kNumeric);
    report.converged = report.residual_norm <=
                       1e-10 * (1 + std::abs(report.correlation_energy));
    report.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(phase.Stats().peak_bytes, amplitudes.Bytes());
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      report.controlled_peak_upper_bound_bytes =
          ArraySizeAdd(report.controlled_peak_upper_bound_bytes,
                       reference_data.values.Bytes());
    }
    return SpinMP2Result<W, T>(scf, std::move(amplitudes), memory, shapes,
                               report, std::move(orbitals.reference_data));
  }

 private:
  static_assert(std::same_as<W, UhfWaveFunction> ||
                std::same_as<W, RohfWaveFunction> ||
                std::same_as<W, GhfWaveFunction>);
  static constexpr std::size_t kChannels =
      std::same_as<W, GhfWaveFunction> ? 1 : 2;
  static constexpr std::size_t kBlocks =
      std::same_as<W, GhfWaveFunction> ? 1 : 3;
  struct Orbitals {
    Buffer<std::size_t> columns;
    Buffer<T> epsilon;
    std::array<std::span<const std::size_t>, kChannels> occupied, virtuals;
    std::array<NDArray<const T, 1>, kChannels> eo, ev;
    std::array<NDArray<const T, 2>, 2> coefficients;
    SpinMP2Result<W, T>::ReferenceData reference_data{};
  };

  template <class Room>
  Orbitals PrepareOrbitals(MP2Report& report, AOFrame frame,
                           BudgetAllocator<>& phase, Allocator allocator,
                           EinsumExecutionPolicy execution,
                           Room&& available) const {
    const auto& scf = reference_.SCF();
    const auto rank = scf.Report().rank, n = frame.dimension;
    Orbitals orbitals;
    auto& [columns, epsilon, occupied, virtuals, eo, ev, coefficients,
           reference_data] = orbitals;
    const auto count = ArrayMultiply(kChannels, rank);
    constexpr auto energy_bytes =
        std::same_as<W, RohfWaveFunction> ? 0 : sizeof(T);
    ArrayRequire(
        ArrayMultiply(count, sizeof(std::size_t) + energy_bytes) <= available(),
        ArrayErrorCode::kWorkspace);
    columns = GtoAllocate<std::size_t>(phase.GetAllocator(), count);
    epsilon = GtoAllocate<T>(phase.GetAllocator(), energy_bytes ? count : 0);
    report.reference_energy = scf.Report().energy;
    report.frozen_core = frozen_core_;
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      const auto sizes = SelectRohfMPColumns(
          scf.Occupations(0), scf.Occupations(1), frozen_core_, columns.Span());
      std::array<std::span<const std::size_t>, 2> original;
      std::array<std::size_t, 2> no{};
      for (std::size_t spin = 0; spin < 2; ++spin) {
        no[spin] = sizes[spin].first;
        report.spin_occupied[spin] = no[spin];
        report.spin_virtuals[spin] = sizes[spin].second;
        const auto active = ArraySizeAdd(no[spin], sizes[spin].second);
        original[spin] = columns.Span().subspan(spin * rank, active);
        reference_data.memory.Add(std::array{n, active});
      }
      for (std::size_t spin = 0; spin < 2; ++spin) {
        reference_data.memory.Add(
            std::array{ArraySizeAdd(sizes[spin].first, sizes[spin].second)});
      }
      for (std::size_t spin = 0; spin < 2; ++spin) {
        reference_data.memory.Add(
            std::array{sizes[spin].first, sizes[spin].second});
      }
      const auto count_a = ArrayMultiply(sizes[0].first, sizes[0].second),
                 count_b = ArrayMultiply(sizes[1].first, sizes[1].second);
      const auto singles_bytes =
          ArrayMultiply(ArraySizeAdd(ArraySizeAdd(count_a, count_b),
                                     std::max(count_a, count_b)),
                        sizeof(T));
      ArrayRequire(ArraySizeAdd(reference_data.memory.Bytes(), singles_bytes) <=
                       available(),
                   ArrayErrorCode::kWorkspace);
      auto storage = reference_data.memory.Allocate(allocator);
      if (!storage) {
        throw std::bad_alloc();
      }
      reference_data.values = std::move(storage.Value());
      auto fov_storage =
          GtoAllocate<T>(phase.GetAllocator(), ArraySizeAdd(count_a, count_b));
      auto singles_scratch =
          GtoAllocate<T>(phase.GetAllocator(), std::max(count_a, count_b));
      std::array<NDArray<T, 2>, 2> rotated, fov;
      std::array<NDArray<T, 1>, 2> energies;
      for (std::size_t spin = 0; spin < 2; ++spin) {
        const auto active = original[spin].size();
        rotated[spin] = NDArray<T, 2>(
            reference_data.memory.Bind(reference_data.values.Span(), spin),
            {n, active});
        energies[spin] = NDArray<T, 1>(
            reference_data.memory.Bind(reference_data.values.Span(), 2 + spin),
            {active});
        fov[spin] =
            NDArray<T, 2>(fov_storage.Span().subspan(spin ? count_a : 0,
                                                     spin ? count_b : count_a),
                          {sizes[spin].first, sizes[spin].second});
      }
      PrepareRohfMP2OrbitalsInto(scf, original, no, rotated, energies, fov,
                                 phase.GetAllocator(), available(), execution);
      for (std::size_t spin = 0; spin < 2; ++spin) {
        const auto active = original[spin].size(), nv = sizes[spin].second;
        auto selected = columns.Span().subspan(spin * rank, active);
        for (std::size_t p = 0; p < active; ++p) {
          selected[p] = p;
        }
        occupied[spin] = selected.first(no[spin]);
        virtuals[spin] = selected.subspan(no[spin], nv);
        coefficients[spin] = rotated[spin].AsConst();
        const auto eps =
            reference_data.memory.Bind(reference_data.values.Span(), 2 + spin);
        eo[spin] = NDArray<const T, 1>(eps.first(no[spin]), {no[spin]});
        ev[spin] = NDArray<const T, 1>(eps.subspan(no[spin], nv), {nv});
        report.occupied = ArraySizeAdd(report.occupied, no[spin]);
        report.virtuals = ArraySizeAdd(report.virtuals, nv);
        const auto values =
            reference_data.memory.Bind(reference_data.values.Span(), 4 + spin);
        const NDArray<T, 2> t(values, {no[spin], nv});
        for (std::size_t i = 0; i < no[spin]; ++i) {
          for (std::size_t a = 0; a < nv; ++a) {
            const auto gap = std::real(ev[spin].At({a}) - eo[spin].At({i}));
            ArrayRequire(std::isfinite(gap) && gap != 0,
                         ArrayErrorCode::kNumeric);
            const auto amplitude = -ArrayConjugate(fov[spin].At({i, a})) / gap;
            ArrayRequire(std::isfinite(std::real(amplitude)) &&
                             std::isfinite(std::imag(amplitude)),
                         ArrayErrorCode::kNumeric);
            t.At({i, a}) = amplitude;
          }
        }
        const auto cf = fov[spin].AsConst(), ct = t.AsConst();
        std::array<T, 1> energy{};
        NDArray<T, 0> eout(energy, {});
        const std::array einputs{cf.AsDynamic(), ct.AsDynamic()};
        SemiCanonicalMP2SinglesEnergyInto(einputs, eout.AsDynamic());
        const NDArray<T, 2> residual(
            singles_scratch.Span().first(values.size()), {no[spin], nv});
        const std::array rinputs{cf.AsDynamic(), ct.AsDynamic(),
                                 eo[spin].AsDynamic(), ev[spin].AsDynamic()};
        SemiCanonicalMP2SinglesResidualInto(rinputs, residual.AsDynamic());
        report.singles_correlation_energy += std::real(energy[0]);
        report.correlation_energy += std::real(energy[0]);
        report.imaginary_energy += std::imag(energy[0]);
        for (auto value : residual.Storage()) {
          ArrayRequire(std::isfinite(std::real(value)) &&
                           std::isfinite(std::imag(value)),
                       ArrayErrorCode::kNumeric);
          report.residual_norm =
              std::hypot(report.residual_norm, std::abs(value));
        }
      }
    } else {
      for (std::size_t channel = 0; channel < kChannels; ++channel) {
        ValidateCanonicalCorrelatedOrbitals(scf, phase.GetAllocator(),
                                            available(), execution, channel);
        auto selected = columns.Span().subspan(channel * rank, rank);
        const auto [no, nv] = SelectCorrelatedColumns(scf.Occupations(channel),
                                                      frozen_core_, selected);
        occupied[channel] = selected.first(no);
        virtuals[channel] = selected.subspan(no, nv);
        auto energies = epsilon.Span().subspan(channel * rank, rank);
        for (std::size_t p = 0; p < no + nv; ++p) {
          energies[p] = scf.Energies(channel)[selected[p]];
        }
        eo[channel] = NDArray<const T, 1>(energies.first(no), {no});
        ev[channel] = NDArray<const T, 1>(energies.subspan(no, nv), {nv});
        report.spin_occupied[channel] = no;
        report.spin_virtuals[channel] = nv;
        report.occupied = ArraySizeAdd(report.occupied, no);
        report.virtuals = ArraySizeAdd(report.virtuals, nv);
        if constexpr (!std::same_as<W, GhfWaveFunction>) {
          coefficients[channel] = scf.Coefficients(channel).SliceAxis(
              1, NDArraySlice::Range(0, rank));
        }
      }
    }
    if constexpr (std::same_as<W, GhfWaveFunction>) {
      const auto c =
          scf.Coefficients().SliceAxis(1, NDArraySlice::Range(0, rank));
      coefficients[0] = c.SliceAxis(0, NDArraySlice::Range(0, n));
      coefficients[1] =
          c.SliceAxis(0, NDArraySlice::Range(n, ArrayMultiply(2, n)));
    }
    return orbitals;
  }

  template <class Differentiate = std::nullptr_t>
  DistributedSpinMP2Result<W, T> RunDistributed(
      ExecutionContext& context, ScratchSession* scratch,
      Differentiate* differentiate = nullptr) const;
  DistributedSpinMP2GradientResult<W, T> RunCorrelationGradient(
      ExecutionContext& context, ScratchSession* scratch) const
    requires(std::same_as<W, UhfWaveFunction> ||
             std::same_as<W, GhfWaveFunction> ||
             std::same_as<W, RohfWaveFunction>);
  Reference reference_;
  std::size_t frozen_core_ = 0;
#ifdef AUTOQC_GTO_BACKEND
  GtoBackend backend_ = kGtoBackend;
#else
  GtoBackend backend_ = GtoBackend::kMd;
#endif
  ExecutionPolicy execution_;
};

template <class H, class W, class Model, LapackScalar T>
  requires(std::same_as<W, UhfWaveFunction> ||
           std::same_as<W, RohfWaveFunction> ||
           std::same_as<W, GhfWaveFunction>)
struct MethodBindingTraits<H, CorrelatedWaveFunction<W, MPSpec<2>>, NoSymmetry,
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
    return SpinMP2Method(reference);
  }
};

template <class H, class W, class Model, LapackScalar T>
  requires(std::same_as<W, UhfWaveFunction> ||
           std::same_as<W, RohfWaveFunction> ||
           std::same_as<W, GhfWaveFunction>)
struct MethodBindingTraits<H, CorrelatedWaveFunction<W, MPSpec<2>>, NoSymmetry,
                           CorrelatedReference<W, Model, T>>
    : MethodBindingTraits<H, CorrelatedWaveFunction<W, MPSpec<2>>, NoSymmetry,
                          const CorrelatedReference<W, Model, T>> {};

template <class H, class Model, LapackScalar T>
struct MethodBindingTraits<
    H, CorrelatedWaveFunction<RhfWaveFunction, MPSpec<2>>, NoSymmetry,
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
    return RestrictedMP2Method(reference);
  }
};

template <class H, class Model, LapackScalar T>
struct MethodBindingTraits<
    H, CorrelatedWaveFunction<RhfWaveFunction, MPSpec<2>>, NoSymmetry,
    CorrelatedReference<RhfWaveFunction, Model, T>>
    : MethodBindingTraits<
          H, CorrelatedWaveFunction<RhfWaveFunction, MPSpec<2>>, NoSymmetry,
          const CorrelatedReference<RhfWaveFunction, Model, T>> {};

template <std::size_t n, class Reference>
  requires MethodBindingTraits<
      std::remove_cv_t<typename Reference::HamiltonianType>,
      CorrelatedWaveFunction<typename Reference::WaveFunctionType, MPSpec<n>>,
      NoSymmetry, const Reference>::kValid
auto MP(const Reference& reference) {
  const auto model = reference.HamiltonianModel();
  using H = std::remove_cv_t<typename Reference::HamiltonianType>;
  using W =
      CorrelatedWaveFunction<typename Reference::WaveFunctionType, MPSpec<n>>;
  return Method<const H, W>::Bind(model.HamiltonianDefinition(), reference);
}
template <std::size_t n, class Reference>
  requires(std::same_as<typename Reference::WaveFunctionType,
                        RhfWaveFunction> ||
           std::same_as<typename Reference::WaveFunctionType,
                        RohfWaveFunction>) &&
          requires(const Reference& reference) { MP<n>(reference); }
auto RMP(const Reference& reference) {
  return MP<n>(reference);
}
template <class Reference>
  requires requires(const Reference& reference) { MP<2>(reference); }
auto MP2(const Reference& reference) {
  return MP<2>(reference);
}
template <class Reference>
  requires requires(const Reference& reference) { RMP<2>(reference); }
auto RMP2(const Reference& reference) {
  return RMP<2>(reference);
}

template <std::size_t n, class Reference>
  requires std::same_as<typename Reference::WaveFunctionType,
                        UhfWaveFunction> &&
           requires(const Reference& reference) { MP<n>(reference); }
auto UMP(const Reference& reference) {
  return MP<n>(reference);
}
template <std::size_t n, class Reference>
  requires std::same_as<typename Reference::WaveFunctionType,
                        GhfWaveFunction> &&
           requires(const Reference& reference) { MP<n>(reference); }
auto GMP(const Reference& reference) {
  return MP<n>(reference);
}
template <class Reference>
  requires requires(const Reference& reference) { UMP<2>(reference); }
auto UMP2(const Reference& reference) {
  return UMP<2>(reference);
}
template <class Reference>
  requires requires(const Reference& reference) { GMP<2>(reference); }
auto GMP2(const Reference& reference) {
  return GMP<2>(reference);
}

}  // namespace autoqc
#endif  // AUTOQC_MP_MP_HPP
