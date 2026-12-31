#ifndef AUTOQC_CC_DISTRIBUTED_ORBITAL_HPP
#define AUTOQC_CC_DISTRIBUTED_ORBITAL_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cc/cc.hpp"
#include "cc/checkpoint.hpp"
#include "cc/coupling.hpp"
#include "cc/distributed_coupling.hpp"
#include "cc/distributed_hierarchy.hpp"
#include "cc/distributed_rocc.hpp"   // IWYU pragma: export
#include "cc/distributed_uccsd.hpp"  // IWYU pragma: export
#include "cc/iteration.hpp"
#include "cc/molecular_distributed.hpp"  // IWYU pragma: export
#include "cc/orbital.hpp"
#include "cc/rocc.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_io.hpp"
#include "scf/iteration.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/checkpoint.hpp"
#include "utils/ga.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

namespace autoqc {

template <class Reference, std::size_t excitation_rank>
class DistributedOOCCSDResult {
 public:
  using T = typename Reference::Scalar;
  static constexpr bool kUnrestricted =
      std::same_as<typename Reference::WaveFunctionType, UhfWaveFunction>;
  using W = typename Reference::WaveFunctionType;
  using Method =
      decltype(CC<excitation_rank>(std::declval<const Reference&>()));
  using Inner = decltype(std::declval<const Method&>().Run(
      std::declval<ExecutionContext&>()));
  ~DistributedOOCCSDResult() = default;
  DistributedOOCCSDResult(const DistributedOOCCSDResult&) = delete;
  DistributedOOCCSDResult& operator=(const DistributedOOCCSDResult&) = delete;
  DistributedOOCCSDResult(DistributedOOCCSDResult&&) = default;
  DistributedOOCCSDResult& operator=(DistributedOOCCSDResult&&) = delete;
  bool Converged() const {
    return report_.status == SolverStatus::kConverged;
  }
  double TotalEnergy() const {
    return std::real(State().TotalEnergy());
  }
  double CorrelationEnergy() const {
    return std::real(State().CorrelationEnergy());
  }
  const Reference& ReferenceState() const& {
    return reference_;
  }
  const Reference& ReferenceState() const&& = delete;
  const OOCCSDReport& Report() const& {
    return report_;
  }
  const OOCCSDReport& Report() const&& = delete;
  const Inner& State() const& {
    ArrayRequire(report_.output_valid && state_, ArrayErrorCode::kNumeric);
    return *state_;
  }
  const Inner& State() const&& = delete;
  NDArray<const T, 2> Coefficients(std::size_t spin = 0) const& {
    (void)State();
    ArrayRequire(spin < (kUnrestricted ? 2UZ : 1UZ), ArrayErrorCode::kBounds);
    const std::array shape{reference_.SCF().Frame().dimension,
                           reference_.SCF().Report().rank};
    const auto n = ArrayProduct(shape);
    return {coefficients_.Span().subspan(spin * n, n), shape};
  }
  NDArray<const T, 2> Coefficients(std::size_t = 0) const&& = delete;
  NDArray<const T, 2> Coordinates(std::size_t spin = 0) const& {
    return CoordinateView(point_.Span(), spin);
  }
  NDArray<const T, 2> Coordinates(std::size_t = 0) const&& = delete;
  NDArray<const T, 2> OrbitalGradient(std::size_t spin = 0) const& {
    return CoordinateView(gradient_.Span(), spin);
  }
  NDArray<const T, 2> OrbitalGradient(std::size_t = 0) const&& = delete;

 private:
  template <class, CCSinglesPolicy, class>
  friend class OOCCSDMethod;

  explicit DistributedOOCCSDResult(Reference reference)
      : reference_(std::move(reference)) {}

  NDArray<const T, 2> CoordinateView(std::span<const T> data,
                                     std::size_t spin) const {
    const auto& cc = State().Report();
    ArrayRequire(spin < (kUnrestricted ? 2UZ : 1UZ), ArrayErrorCode::kBounds);
    if constexpr (kUnrestricted) {
      const std::array shape{cc.spin_occupied[spin], cc.spin_virtuals[spin]};
      return {data.subspan(spin ? report_.coordinates[0] : 0,
                           report_.coordinates[spin]),
              shape};
    } else if constexpr (std::same_as<W, RohfWaveFunction>) {
      return {data, {report_.coordinates[0], 1}};
    } else if constexpr (excitation_rank > 2 &&
                         std::same_as<W, RhfWaveFunction>) {
      return {data, {cc.occupied / 2, cc.virtuals / 2}};
    } else {
      return {data, {cc.occupied, cc.virtuals}};
    }
  }

  Reference reference_;
  Buffer<T> coefficients_, point_, gradient_;
  std::optional<Inner> state_;
  OOCCSDReport report_;
  GtoBackend backend_{};
};

template <class W>
static std::array<std::size_t, 2> CCSDOrbitalShape(
    std::span<const double> occupations, std::size_t frozen) {
  constexpr double occupation = std::same_as<W, RhfWaveFunction> ? 2. : 1.;
  const auto occupied =
      as<std::size_t>(std::ranges::count(occupations, occupation));
  ArrayRequire(
      occupied + std::ranges::count(occupations, 0.) == occupations.size() &&
          frozen <= occupied,
      ArrayErrorCode::kLayout);
  return {occupied - frozen, occupations.size() - occupied};
}

template <class Reference, CCSinglesPolicy singles, class Work>
DistributedOOCCSDResult<Reference> OOCCSDMethod<Reference, singles, Work>::Run(
    ExecutionContext& context, std::span<const T> initial_point) const
  requires kDistributed
{
  return RunCollective(context, nullptr, initial_point);
}

template <class Reference, CCSinglesPolicy singles, class Work>
DistributedOOCCSDResult<Reference,
                        OOCCSDMethod<Reference, singles, Work>::kExcitationRank>
OOCCSDMethod<Reference, singles, Work>::Run(
    ExecutionContext& context, std::span<const T> initial_point) const
  requires kDistributedHierarchy
{
  return RunCollective<kExcitationRank>(context, nullptr, initial_point);
}

template <class Reference, CCSinglesPolicy singles, class Work>
DistributedOOCCSDResult<Reference,
                        OOCCSDMethod<Reference, singles, Work>::kExcitationRank>
OOCCSDMethod<Reference, singles, Work>::RunStationary(
    ExecutionContext& context, std::span<const T> initial_point) const
  requires kDistributedHierarchy
{
  if constexpr (kRestrictedOpenShell) {
    const auto& molecule = reference_.SCF().Molecule();
    const auto owner = molecule.ResourceOwner();
    if (context.Size() == 1 && owner &&
        amplitude_storage_ == CCAmplitudeStorage::kAuto &&
        execution_.max_threads <= context.ThreadLimit() &&
        molecule.AvailableBytes(context.MemoryLimit()) ==
            owner->AvailableBytes()) {
      context.CheckThread();
      try {
        std::pair<CCSDReport, SolverReport> inner_reports;
        auto local = RunLocal<true>(initial_point, &inner_reports);
        using Result = DistributedOOCCSDResult<Reference, kExcitationRank>;
        using Inner = typename Result::Inner;
        Result result(reference_);
        result.backend_ = backend_;
        auto& report = result.report_ = local.Report();
        if (!report.output_valid) {
          return result;
        }
        const auto allocator = molecule.GetAllocator();
        const auto coefficients = local.Coefficients();
        const std::array shape{coefficients.shape()[0],
                               coefficients.shape()[1]};
        std::array<GlobalArraySpec<1>, Work::kBlocks> specs;
        TensorMemoryPlan<T, Work::kBlocks> memory;
        std::size_t metadata = 0;
        for (std::size_t b = 0; b < specs.size(); ++b) {
          specs[b] = Inner::CompactSpec(context, local.Amplitude(b).Size());
          const auto required = GlobalArray<T, 1>::Query(context, specs[b]);
          memory.Add(std::array{required.elements}, required.alignment);
          metadata = ArraySizeAdd(metadata, required.metadata_bytes);
        }
        const auto banks =
            ArrayMultiply(2, ArraySizeAdd(memory.Bytes(), metadata));
        const auto publication =
            ArraySizeAdd(banks, ArrayMultiply(coefficients.Size(), sizeof(T)));
        context.Require(
            publication <= molecule.AvailableBytes(context.MemoryLimit()),
            ArrayErrorCode::kWorkspace);
        result.coefficients_ = GtoAllocate<T>(allocator, coefficients.Size());
        CopyInto(coefficients,
                 NDArray<T, 2>(result.coefficients_.Span(), shape));
        result.point_ = std::move(local.point_buffer);
        result.gradient_ = std::move(local.gradient_buffer);
        auto& state = result.state_.emplace(Inner{});
        state.owner_ = owner;
        for (auto* buffer : {&state.state_, &state.left_}) {
          auto allocated = memory.Allocate(allocator);
          ArrayRequire(bool(allocated), ArrayErrorCode::kWorkspace);
          *buffer = std::move(allocated).Value();
        }
        for (std::size_t b = 0; b < specs.size(); ++b) {
          const auto q = memory.Bind(state.state_.Span(), b);
          const auto z = memory.Bind(state.left_.Span(), b);
          std::ranges::copy(local.Amplitude(b).Storage(), q.begin());
          std::ranges::copy(local.Adjoint(b).Storage(), z.begin());
          state.blocks_[b].emplace(context, allocator, specs[b], q);
          state.left_blocks_[b].emplace(context, allocator, specs[b], z);
        }
        state.local_bytes_ = banks;
        state.left_report_ = inner_reports.second;
        auto& cc = state.report_ = inner_reports.first;
        cc.reference_energy = report.reference_energy;
        cc.correlation_energy = local.CorrelationEnergy();
        cc.frozen_core = frozen_core_;
        for (std::size_t s = 0; s < 2; ++s) {
          cc.spin_occupied[s ^ local.MajoritySpin()] = local.Occupied(s).size();
          cc.spin_virtuals[s ^ local.MajoritySpin()] = local.Virtuals(s).size();
        }
        cc.occupied = ArraySizeAdd(cc.spin_occupied[0], cc.spin_occupied[1]);
        cc.virtuals = ArraySizeAdd(cc.spin_virtuals[0], cc.spin_virtuals[1]);
        report.resident_allocation_bytes =
            std::max(report.resident_allocation_bytes,
                     ArraySizeAdd(report.result_bytes, publication));
        report.result_bytes = ArraySizeAdd(
            publication,
            ArraySizeAdd(result.point_.Bytes(), result.gradient_.Bytes()));
        cc.controlled_peak_upper_bound_bytes = report.resident_allocation_bytes;
        cc.external_payload_bytes = report.external_payload_bytes;
        return result;
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
      } catch (const std::bad_alloc&) {
        return RunCollective<kExcitationRank, true>(context, nullptr,
                                                    initial_point);
      }
    }
  }
  return RunCollective<kExcitationRank, true>(context, nullptr, initial_point);
}

#if defined(AUTOQC_USE_HDF5)
template <class Reference, CCSinglesPolicy singles, class Work>
DistributedOOCCSDResult<Reference> OOCCSDMethod<Reference, singles, Work>::Run(
    ScratchSession& scratch, std::span<const T> initial_point) const
  requires kDistributed
{
  return RunCollective(scratch.Context(), &scratch, initial_point);
}

template <class Reference, CCSinglesPolicy singles, class Work>
DistributedOOCCSDResult<Reference,
                        OOCCSDMethod<Reference, singles, Work>::kExcitationRank>
OOCCSDMethod<Reference, singles, Work>::Run(
    ScratchSession& scratch, std::span<const T> initial_point) const
  requires kDistributedHierarchy
{
  return RunCollective<kExcitationRank>(scratch.Context(), &scratch,
                                        initial_point);
}

template <class Reference, CCSinglesPolicy singles, class Work>
DistributedOOCCSDResult<Reference,
                        OOCCSDMethod<Reference, singles, Work>::kExcitationRank>
OOCCSDMethod<Reference, singles, Work>::RunStationary(
    ScratchSession& scratch, std::span<const T> initial_point) const
  requires kDistributedHierarchy
{
  return RunCollective<kExcitationRank, true>(scratch.Context(), &scratch,
                                              initial_point);
}

template <class Reference, CCSinglesPolicy singles, class Work>
struct OOCCSDMethod<Reference, singles, Work>::CheckpointOutput {
  ScratchSession& session;
  std::string_view name;
  std::uint64_t generation;
  ScratchPath& path;
};

template <class Reference, CCSinglesPolicy singles, class Work>
std::pair<OOCCSDReport, ScratchPath>
OOCCSDMethod<Reference, singles, Work>::RunToCheckpoint(
    ScratchSession& session, ScratchSession& scratch,
    std::span<const T> initial_point, std::string_view name,
    std::uint64_t generation, std::string_view restart_path,
    std::uint64_t restart_generation) const
  requires kDistributedHierarchy
{
  auto& context = scratch.Context();
  context.Validate([&] {
    ArrayRequire(
        &session.Context() == &context &&
            session.Scope() != StorageScope::kRankLocal &&
            scratch.Scope() == StorageScope::kRankLocal && generation &&
            (context.NodeSize() == context.Size() || scratch.SharedPath()),
        ArrayErrorCode::kLayout);
    ArrayRequire(
        restart_path.empty() ? restart_generation == 0 : initial_point.empty(),
        ArrayErrorCode::kLayout);
    CheckStorageName(name);
  });
  context.MatchWords(std::array<std::uint64_t, 3>{
      generation, restart_generation, !restart_path.empty()});
  StorageMatchText(context, name);
  ScratchPath path;
  CheckpointOutput checkpoint{session, name, generation, path};
  if (restart_path.empty()) {
    const auto result = RunCollective<kCheckpointRank>(
        context, &scratch, initial_point, nullptr, &checkpoint);
    return {result.Report(), path};
  }
  const auto& molecule = reference_.SCF().Molecule();
  ScratchSession seed_files(context, molecule.GetAllocator(),
                            scratch.Directory(),
                            kDistributedPSAHierarchy ? "psa-cc"
                            : kUnrestricted          ? "ucc-hierarchy"
                                                     : "gcc-hierarchy",
                            "oo-seed",
                            {.scope = StorageScope::kRankLocal,
                             .retention = ScratchRetention::kDelete,
                             .max_files = 1});
  OOCCSDReport report;
  try {
    std::size_t written = 0, read = 0;
    const CCArchivedRootTarget target{&seed_files, seed_files.Register("seed"),
                                      &written, &read};
    auto seed =
        LoadCheckpointImpl(context, restart_path, restart_generation, &target);
    seed.report_.root_spill_bytes = written;
    const auto result = RunCollective<kCheckpointRank>(context, &scratch, {},
                                                       &seed, &checkpoint);
    report = result.Report();
  } catch (...) {
    seed_files.Finish(false);
    throw;
  }
  seed_files.Finish(true);
  return {report, path};
}
#endif

// Orthogonalize the sampled images and transform their directions together.
// The resulting inverse on the sampled range is only a right preconditioner.
class OOHessianHistory {
 public:
  OOHessianHistory() = default;
  OOHessianHistory(std::span<double> storage, std::size_t dimension)
      : storage_(storage), dimension_(dimension) {}

  void Clear() {
    rank_ = 0;
    response_scale_ = 0.;
  }
  bool Empty() const {
    return rank_ == 0;
  }

  void Append(std::span<const double> direction,
              std::span<const double> image) {
    if (storage_.empty() || rank_ == storage_.size() / 2 / dimension_) {
      return;
    }
    const auto norm = std::sqrt(Dot(image, image));
    const auto scale = norm / std::sqrt(Dot(direction, direction));
    if (!(scale > 0.) || !std::isfinite(scale) || !std::isfinite(1. / scale)) {
      return;
    }
    response_scale_ = std::max(response_scale_, scale);
    auto x = Column(rank_, 0), y = Column(rank_, 1);
    std::ranges::copy(direction, x.begin());
    std::ranges::copy(image, y.begin());
    for (int pass = 0; pass < 2; ++pass) {
      for (std::size_t j = 0; j < rank_; ++j) {
        const auto u = Column(j, 1), z = Column(j, 0);
        const auto projection = Dot(u, y);
        for (std::size_t i = 0; i < dimension_; ++i) {
          y[i] -= projection * u[i];
          x[i] -= projection * z[i];
        }
      }
    }
    const auto residual = std::sqrt(Dot(y, y));
    if (!(residual > norm * 1e-8) || !std::isfinite(residual)) {
      return;
    }
    for (std::size_t i = 0; i < dimension_; ++i) {
      y[i] /= residual;
      x[i] /= residual;
    }
    if (std::ranges::all_of(
            x, [](double value) { return std::isfinite(value); })) {
      ++rank_;
    }
  }

  void Apply(std::span<const double> direction,
             std::span<double> output) const {
    const auto scale = 1. / response_scale_;
    for (std::size_t i = 0; i < dimension_; ++i) {
      output[i] = scale * direction[i];
    }
    for (std::size_t j = 0; j < rank_; ++j) {
      const auto u = Column(j, 1), z = Column(j, 0);
      const auto projection = Dot(u, direction);
      for (std::size_t i = 0; i < dimension_; ++i) {
        output[i] += projection * (z[i] - scale * u[i]);
      }
    }
  }

 private:
  static double Dot(std::span<const double> x, std::span<const double> y) {
    return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
  }
  std::span<double> Column(std::size_t column, std::size_t bank) const {
    return storage_.subspan((2 * column + bank) * dimension_, dimension_);
  }

  std::span<double> storage_;
  std::size_t dimension_ = 0, rank_ = 0;
  double response_scale_ = 0.;
};

template <class Reference, CCSinglesPolicy singles, class Work>
template <std::size_t excitation_rank, bool stationary>
DistributedOOCCSDResult<Reference, excitation_rank>
OOCCSDMethod<Reference, singles, Work>::RunCollective(
    ExecutionContext& context, ScratchSession* scratch,
    std::span<const T> initial_point,
    DistributedOOCCSDResult<Reference, excitation_rank>* restart,
    CheckpointOutput* checkpoint) const
  requires((excitation_rank == 2 && kDistributed) ||
           (excitation_rank == kExcitationRank && kDistributedHierarchy))
{
  using Result = DistributedOOCCSDResult<Reference, excitation_rank>;
  constexpr bool hierarchy = excitation_rank > 2;
  static_assert(!stationary || hierarchy);
  constexpr bool psa =
      hierarchy && (std::same_as<W, RhfWaveFunction> || kRestrictedOpenShell);
  [[maybe_unused]] constexpr bool parkable = hierarchy;
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto owner = molecule.ResourceOwner();
  const auto available = [&] {
    return molecule.AvailableBytes(context.MemoryLimit());
  };
  const auto allocator = molecule.GetAllocator();
  const std::array coefficient_shape{scf.Frame().dimension, scf.Report().rank};
  constexpr auto channels = kUnrestricted ? 2UZ : 1UZ;
  std::array<std::array<std::size_t, 2>, channels> shapes{};
  std::size_t count = 0, coefficient_count = 0;
  auto result = restart ? std::move(*restart) : Result(reference_);
  result.backend_ = backend_;
  auto& report = result.report_;
#if defined(AUTOQC_USE_HDF5)
  const auto seed_report = report;
#endif
  report = {};
#if defined(AUTOQC_USE_HDF5)
  if constexpr (parkable) {
    if (result.state_ && result.state_->parked_) {
      result.state_->parked_->read_bytes = &report.root_reload_bytes;
      report.root_spill_bytes = seed_report.root_spill_bytes;
      report.resident_allocation_bytes = seed_report.resident_allocation_bytes;
      report.external_payload_bytes = seed_report.external_payload_bytes;
    }
  }
#endif
  report.frozen_core = frozen_core_;
  Buffer<T> coefficients, vectors, full_chart;
  std::array<std::size_t, 2> full_shape{};
  [[maybe_unused]] std::array<std::size_t, 3> domains{};
  context.Validate([&] {
    reference_.Validate();
    options_.Validate();
    if constexpr (kUnrestricted || hierarchy) {
      ArrayRequire(amplitude_storage_ == CCAmplitudeStorage::kAuto || scratch,
                   ArrayErrorCode::kLayout);
    }
    ArrayRequire(bool(owner), ArrayErrorCode::kWorkspace);
    if constexpr (kRestrictedOpenShell) {
      const auto n = coefficient_shape[1];
      ArrayRequire(ArrayMultiply(n, sizeof(std::size_t)) <= available(),
                   ArrayErrorCode::kWorkspace);
      auto selected = GtoAllocate<std::size_t>(allocator, n);
      domains = SelectPSACCSDColumns(scf.Occupations(0), scf.Occupations(1),
                                     frozen_core_, selected.Span())
                    .first;
      const auto [d, o, v] = domains;
      count = ArraySizeAdd(ArrayMultiply(d, o), ArrayMultiply(d + o, v));
      shapes[0] = {count, 1};
      report.coordinates[0] = count;
    } else {
      for (std::size_t s = 0; s < channels; ++s) {
        shapes[s] = CCSDOrbitalShape<W>(scf.Occupations(s), frozen_core_);
        report.coordinates[s] = ArrayProduct(shapes[s]);
        count = ArraySizeAdd(count, report.coordinates[s]);
      }
    }
    ArrayRequire(initial_point.empty() || initial_point.size() == count,
                 ArrayErrorCode::kShape);
    ArrayRequire(
        std::ranges::all_of(initial_point, [](T x) { return SolverFinite(x); }),
        ArrayErrorCode::kNumeric);
    coefficient_count = ArrayProduct(coefficient_shape);
    const auto c = ArrayMultiply(channels, coefficient_count);
    auto elements = ArraySizeAdd(c, ArrayMultiply(6, count));
    if (!restart) {
      elements =
          ArraySizeAdd(elements, ArraySizeAdd(c, ArrayMultiply(2, count)));
    }
    if constexpr (hierarchy && kUnrestricted) {
      full_shape = {ArraySizeAdd(shapes[0][0], shapes[1][0]),
                    ArraySizeAdd(shapes[0][1], shapes[1][1])};
      elements = ArraySizeAdd(
          elements,
          ArrayMultiply(stationary ? 3 : 2, ArrayProduct(full_shape)));
    }
    if constexpr (psa) {
      if constexpr (!kRestrictedOpenShell) {
        domains = {shapes[0][0], 0, shapes[0][1]};
      }
      const auto n =
          ArraySizeAdd(ArraySizeAdd(domains[0], domains[1]), domains[2]);
      full_shape = {n, n};
      elements = ArraySizeAdd(elements, ArrayProduct(full_shape));
    }
    ArrayRequire(ArrayMultiply(elements, sizeof(T)) <= available(),
                 ArrayErrorCode::kWorkspace);
    if (!restart) {
      result.coefficients_ = GtoAllocate<T>(allocator, c);
      result.point_ = GtoAllocate<T>(allocator, count);
      result.gradient_ = GtoAllocate<T>(allocator, count);
      std::ranges::fill(result.point_.Span(), T{});
      std::ranges::copy(initial_point, result.point_.Span().begin());
    }
    coefficients = GtoAllocate<T>(allocator, c);
    vectors = GtoAllocate<T>(allocator, ArrayMultiply(6, count));
    if constexpr (hierarchy && kUnrestricted) {
      full_chart = GtoAllocate<T>(
          allocator,
          ArrayMultiply(stationary ? 3 : 2, ArrayProduct(full_shape)));
    }
    if constexpr (psa) {
      full_chart = GtoAllocate<T>(allocator, ArrayProduct(full_shape));
    }
  });

  context.MatchWords(std::array<std::uint64_t, 21>{
      0x4f4f4743435344ULL,
      checkpoint != nullptr,
      excitation_rank,
      channels,
      shapes[0][0],
      shapes[0][1],
      shapes.back()[0],
      shapes.back()[1],
      scratch != nullptr,
      stationary,
      options_.max_iterations,
      options_.history,
      options_.line_search_steps,
      std::bit_cast<std::uint64_t>(options_.gradient_tolerance),
      std::bit_cast<std::uint64_t>(options_.max_step),
      std::bit_cast<std::uint64_t>(options_.armijo),
      std::bit_cast<std::uint64_t>(options_.max_root_step),
      options_.adjoint.max_iterations,
      options_.adjoint.restart,
      as<std::uint64_t>(options_.adjoint.execution.max_threads),
      std::to_underlying(amplitude_storage_)});
  if (checkpoint) {
    const auto active = kUnrestricted ? full_shape : shapes[0];
    context.Require(hierarchy && active[0] && active[1],
                    ArrayErrorCode::kLayout);
  }
  const NDArraySpace<T, double> space(count);
  const auto vector = [&](std::span<T> data) {
    return NDArray<T, 1>(data, {count});
  };
  const auto block = [&](std::size_t k) {
    return vector(vectors.Span().subspan(k * count, count));
  };
  const auto gradient = block(0);
  const auto spin_coordinates = [&](auto values, std::size_t spin) {
    return values.subspan(spin ? report.coordinates[0] : 0,
                          report.coordinates[spin]);
  };
  std::array<NDArray<T, 2>, channels> candidate_coefficients, output;
  for (std::size_t s = 0; s < channels; ++s) {
    candidate_coefficients[s] = NDArray<T, 2>(
        coefficients.Span().subspan(s * coefficient_count, coefficient_count),
        coefficient_shape);
    output[s] =
        NDArray<T, 2>(spin_coordinates(gradient.Storage(), s), shapes[s]);
  }
  const auto extent = ArrayProduct(full_shape);
  const auto point_extent = psa ? 0UZ : extent;
  NDArray<T, 2> full_point(full_chart.Span().first(point_extent),
                           psa ? std::array<std::size_t, 2>{} : full_shape),
      full_gradient(full_chart.Span().subspan(point_extent, extent),
                    full_shape);
  const auto spin_block = [&](auto all, std::size_t spin) {
    const auto i = spin ? shapes[0][0] : 0;
    const auto a = spin ? shapes[0][1] : 0;
    return all.SliceAxis(0, NDArraySlice::Range(i, i + shapes[spin][0]))
        .SliceAxis(1, NDArraySlice::Range(a, a + shapes[spin][1]));
  };
  [[maybe_unused]] const auto embed_spin_point = [&](std::span<const T> x,
                                                     NDArray<T, 2> full) {
    FillInto(full, T{});
    for (std::size_t spin = 0; spin < shapes.size(); ++spin) {
      CopyInto(NDArray<const T, 2>(spin_coordinates(x, spin), shapes[spin]),
               spin_block(full, spin));
    }
  };
  [[maybe_unused]] const auto extract_chart = [&](std::span<T> flat) {
    if constexpr (psa) {
      const auto [d, o, v] = domains;
      std::size_t k = 0;
      for (std::size_t p = 0; p < d + o; ++p) {
        for (std::size_t q = p < d ? d : d + o; q < d + o + v; ++q) {
          flat[k++] = full_gradient.At({p, q});
        }
      }
    } else if constexpr (hierarchy && kUnrestricted) {
      for (std::size_t spin = 0; spin < shapes.size(); ++spin) {
        CopyInto(spin_block(full_gradient.AsConst(), spin),
                 NDArray<T, 2>(spin_coordinates(flat, spin), shapes[spin]));
      }
    }
  };
  auto solver = options_.adjoint;
  const auto threading =
      ThreadingFor(execution_)
          .ForCurrentTeam(execution_.blas, execution_.max_threads);
  solver.execution = {threading.blas_threads, execution_.blas};
  const auto base = [&] {
    if constexpr (hierarchy) {
      return CCSDMethod<Reference>(reference_);
    } else {
      return CCSD(reference_);
    }
  }();
  const auto method = base.WithFrozenCore(frozen_core_)
                          .WithOptions(options_.primal)
                          .WithBackend(backend_)
                          .WithExecution(execution_);
  using Method = std::remove_cvref_t<decltype(method)>;
  using Inner = typename Result::Inner;
  std::optional<Inner> candidate;
  struct Evaluation {
    SolverStatus status = SolverStatus::kPartial;
    CCSDReport primal;
    SolverReport adjoint;
    T energy{};
    double norm = 0.;
  };
  using Space = NDArraySpace<T, double>;
  auto outer_options = solver;
  if constexpr (stationary) {
    outer_options.restart =
        std::max(1UZ, std::min(space.Dimension(), solver.restart));
    outer_options.tolerance = {0., .01};
    context.MatchWords(std::array<std::uint64_t, 9>{
        solver.max_matvecs, solver.residual_check_interval,
        solver.stagnation_cycles,
        std::bit_cast<std::uint64_t>(solver.breakdown_cutoff),
        std::to_underlying(solver.orthogonalization.method),
        std::bit_cast<std::uint64_t>(solver.orthogonalization.absolute_cutoff),
        std::bit_cast<std::uint64_t>(solver.orthogonalization.relative_cutoff),
        std::bit_cast<std::uint64_t>(solver.tolerance.absolute),
        std::bit_cast<std::uint64_t>(solver.tolerance.relative)});
  }
  std::optional<SolverWorkspacePlan<Space>> plan;
  Buffer<std::byte> backing;
  context.Validate([&] {
    if constexpr (stationary) {
      plan.emplace(GmresWorkspace(space, outer_options, available(), true));
    } else {
      plan.emplace(BFGSWorkspace(space, options_.history, available()));
    }
    auto memory = plan->Allocate(allocator);
    ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
    backing = std::move(memory).Value();
  });
  SolverWorkspace work(*plan, space, backing.Span());
  std::optional<SolverWorkspacePlan<Space>> recycle_plan;
  Buffer<std::byte> recycle_backing;
  Buffer<double> recycle_values;
  std::optional<SolverWorkspace<Space>> recycle_work;
  OOHessianHistory previous_history, current_history;
  const auto release_recycling = [&] {
    previous_history = {};
    current_history = {};
    recycle_work.reset();
    recycle_backing = {};
    recycle_plan.reset();
    recycle_values = {};
  };
  [[maybe_unused]] const auto prepare_recycling = [&] {
    if constexpr (stationary && kRestrictedOpenShell) {
      if (context.Size() == 1 || options_.max_iterations < 2 || count == 0) {
        return;
      }
      const auto columns = std::min(options_.history, outer_options.restart);
      const auto elements = ArrayMultiply(ArrayMultiply(4, columns), count);
      const auto candidate_plan = GmresWorkspace(space, outer_options);
      const auto bytes = ArraySizeAdd(candidate_plan.Bytes(),
                                      ArrayMultiply(elements, sizeof(double)));
      if (context.MaxCount(bytes > available())) {
        return;
      }
      try {
        context.Validate([&] {
          auto memory = candidate_plan.Allocate(allocator);
          ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
          recycle_backing = std::move(memory).Value();
          recycle_values = AllocateSolverBuffer<double>(allocator, elements);
          recycle_plan.emplace(candidate_plan);
          recycle_work.emplace(*recycle_plan, space, recycle_backing.Span());
          previous_history = {recycle_values.Span().first(elements / 2), count};
          current_history = {recycle_values.Span().last(elements / 2), count};
        });
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
        release_recycling();
      }
    }
  };
  const auto orbital_bytes = ArraySizeAdd(
      result.coefficients_.Bytes(),
      ArraySizeAdd(result.point_.Bytes(), result.gradient_.Bytes()));
  const auto fixed = ArraySizeAdd(
      orbital_bytes,
      ArraySizeAdd(
          backing.Bytes(),
          ArraySizeAdd(ArraySizeAdd(coefficients.Bytes(), vectors.Bytes()),
                       full_chart.Bytes())));
  const auto live_fixed = [&] {
    return ArraySizeAdd(
        fixed, ArraySizeAdd(recycle_backing.Bytes(), recycle_values.Bytes()));
  };
  report.resident_allocation_bytes =
      std::max(report.resident_allocation_bytes, fixed);
  report.fixed_metadata_bytes = sizeof(result);
#if defined(AUTOQC_USE_HDF5)
  std::optional<ScratchSession> root_files;
  std::array<ScratchFileId, 2> root_ids{};
  const auto prepare_root_files = [&] {
    if (!root_files) {
      const bool trial_files = checkpoint || psa;
      root_files.emplace(context, allocator, scratch->Directory(),
                         psa             ? "psa-cc"
                         : kUnrestricted ? "ucc-hierarchy"
                                         : "gcc-hierarchy",
                         "oo-root",
                         ScratchPolicy{.scope = StorageScope::kRankLocal,
                                       .retention = ScratchRetention::kDelete,
                                       .max_files = trial_files ? 2UZ : 1UZ});
      root_ids[0] = root_files->Register("accepted");
      if (trial_files) {
        root_ids[1] = root_files->Register("trial");
      }
    }
  };
  const auto park_root = [&] {
    if constexpr (parkable) {
      if (!result.state_ || result.state_->parked_ ||
          !result.state_->Report().occupied ||
          !result.state_->Report().virtuals) {
        return false;
      }
      prepare_root_files();
      result.state_->ParkRoot(*root_files, root_ids[0], allocator, available(),
                              report.root_spill_bytes,
                              report.root_reload_bytes);
      report.external_payload_bytes =
          std::max(report.external_payload_bytes, Inner::kRootCacheBytes);
      return true;
    }
    return false;
  };
  [[maybe_unused]] const auto trial_target = [&] {
    if constexpr (parkable) {
      prepare_root_files();
      const auto id = result.state_ && result.state_->parked_ &&
                              result.state_->parked_->id == root_ids[0]
                          ? root_ids[1]
                          : root_ids[0];
      return CCArchivedRootTarget{&*root_files, id, &report.root_spill_bytes,
                                  &report.root_reload_bytes};
    }
  };
#endif
  const auto discard_candidate = [&] {
#if defined(AUTOQC_USE_HDF5)
    if constexpr (parkable) {
      if (candidate && candidate->parked_) {
        root_files->Remove(candidate->parked_->id);
      }
    }
#endif
    candidate.reset();
  };
  const auto evaluate = [&](std::span<const T> x) {
    discard_candidate();
    Evaluation value;
    auto response = [&] {
      if constexpr (psa) {
        return typename Method::template OrbitalResponseFor<Inner>{
            .solver = solver,
            .gradient = &full_gradient,
            .coordinates = x,
            .coefficients = &candidate_coefficients[0],
            .seed = result.state_ ? &*result.state_ : nullptr,
            .max_root_step = options_.max_root_step};
      } else if constexpr (hierarchy && kUnrestricted) {
        embed_spin_point(x, full_point);
        return typename Method::template OrbitalResponseFor<Inner>{
            .solver = solver,
            .gradient = &full_gradient,
            .coordinates = full_point.Storage(),
            .coefficients = &candidate_coefficients[0],
            .beta_coefficients = &candidate_coefficients[1],
            .seed = result.state_ ? &*result.state_ : nullptr,
            .max_root_step = options_.max_root_step};
      } else if constexpr (kUnrestricted) {
        using Response = typename Method::OrbitalResponse;
        Response response{.spin = 0,
                          .occupied = 0,
                          .virtual_orbital = 0,
                          .direction = T{},
                          .solver = solver,
                          .outputs = output,
                          .coordinates = std::array{spin_coordinates(x, 0),
                                                    spin_coordinates(x, 1)}};
        response.prepare_trial = &Response::Trial::Prepare;
        response.update_trial = &Response::Trial::UpdateFock;
        response.coefficients = &candidate_coefficients;
        response.seed = result.state_ ? &*result.state_ : nullptr;
        response.max_root_step = options_.max_root_step;
        return response;
      } else if constexpr (kRestrictedOpenShell) {
        return typename Method::OrbitalDirection{
            .p = 0,
            .q = 0,
            .direction = T{},
            .solver = solver,
            .gradient = std::nullopt,
            .coordinates = x,
            .chart_gradient = gradient,
            .coefficients = &candidate_coefficients[0],
            .seed = result.state_ ? &*result.state_ : nullptr,
            .max_root_step = options_.max_root_step};
      } else {
        return typename Method::template OrbitalResponseFor<Inner>{
            .solver = solver,
            .gradient = &output[0],
            .coordinates = x,
            .coefficients = &candidate_coefficients[0],
            .seed = result.state_ ? &*result.state_ : nullptr,
            .max_root_step = options_.max_root_step};
      }
    }();
    ++report.evaluations;
    try {
      if constexpr (psa) {
        const auto trial = [&](CCAmplitudeStorage storage) {
          candidate.emplace(method.template RunCollective<Inner, false>(
              context, scratch, &response, nullptr, storage));
        };
#if defined(AUTOQC_USE_HDF5)
        const auto archived_trial = [&] {
          const auto target = trial_target();
          response.archive_target = &target;
          try {
            trial(CCAmplitudeStorage::kHdf5);
          } catch (...) {
            target.files->Remove(target.id);
            throw;
          }
        };
        if (checkpoint || (result.state_ && result.state_->parked_ &&
                           amplitude_storage_ == CCAmplitudeStorage::kAuto)) {
          archived_trial();
        } else if (amplitude_storage_ == CCAmplitudeStorage::kHdf5) {
          park_root();
          trial(CCAmplitudeStorage::kHdf5);
        } else {
          try {
            trial(CCAmplitudeStorage::kAuto);
          } catch (const ArrayError& error) {
            if (error.Code() != ArrayErrorCode::kWorkspace ||
                !Inner::CanArchive(context, scratch)) {
              throw;
            }
            park_root();
            archived_trial();
          }
        }
#else
        trial(amplitude_storage_);
#endif
      } else if constexpr (kUnrestricted && !hierarchy) {
        candidate.emplace(method.RunCollective(
            context, scratch, &response, nullptr, false, amplitude_storage_));
      } else if constexpr (kRestrictedOpenShell) {
        candidate.emplace(
            method.RunCollective(context, scratch, nullptr, &response));
      } else if constexpr (hierarchy) {
        const auto trial = [&](CCAmplitudeStorage storage) {
          candidate.emplace(method.template RunCollective<Inner>(
              context, scratch, &response, nullptr, storage));
        };
#if defined(AUTOQC_USE_HDF5)
        if (checkpoint) {
          const auto target = trial_target();
          response.archive_target = &target;
          trial(CCAmplitudeStorage::kHdf5);
        } else if (amplitude_storage_ == CCAmplitudeStorage::kHdf5 ||
                   (result.state_ && result.state_->parked_)) {
          park_root();
          trial(CCAmplitudeStorage::kHdf5);
        } else {
          try {
            trial(CCAmplitudeStorage::kAuto);
          } catch (const ArrayError& error) {
            if (!scratch || error.Code() != ArrayErrorCode::kWorkspace ||
                (context.NodeSize() != context.Size() &&
                 !scratch->SharedPath())) {
              throw;
            }
            try {
              trial(CCAmplitudeStorage::kHdf5);
            } catch (const ArrayError& archive_error) {
              if (archive_error.Code() != ArrayErrorCode::kWorkspace ||
                  !park_root()) {
                throw;
              }
              trial(CCAmplitudeStorage::kHdf5);
            }
          }
        }
#else
        trial(amplitude_storage_);
#endif
      } else {
        candidate.emplace(method.RunCollective(context, scratch, &response));
      }
      value.primal = candidate->Report();
      value.adjoint = response.adjoint;
      value.energy = candidate->TotalEnergy();
      report.primal_iterations += value.primal.iterations;
      report.adjoint_matvecs += value.adjoint.work.a_calls;
      report.hot_controlled_allocations +=
          value.primal.hot_controlled_allocations;
      report.external_payload_bytes = std::max(
          report.external_payload_bytes, value.primal.external_payload_bytes);
      auto previous = result.state_ ? result.state_->LocalBytes() : 0;
#if defined(AUTOQC_USE_HDF5)
      if (root_files) {
        previous = ArraySizeAdd(previous, root_files->Stats().metadata_bytes);
      }
#endif
      report.resident_allocation_bytes = std::max(
          report.resident_allocation_bytes,
          ArraySizeAdd(ArraySizeAdd(live_fixed(), previous),
                       value.primal.controlled_peak_upper_bound_bytes));
      if (response.root_rejected) {
        value.status = SolverStatus::kInvalidAssumption;
        ++report.root_rejections;
        return value;
      }
      value.status =
          value.primal.converged ? value.adjoint.status : value.primal.status;
      if (value.primal.converged && value.adjoint.output_valid) {
        extract_chart(gradient.Storage());
        value.norm = space.Norm(gradient);
        if (std::isfinite(value.norm) && SolverFinite(value.energy)) {
          return value;
        }
        value.status = SolverStatus::kNonfinite;
      } else if (value.status == SolverStatus::kConverged) {
        value.status = SolverStatus::kBreakdown;
      }
    } catch (const ArrayError& error) {
      if (error.Code() != ArrayErrorCode::kNumeric) {
        throw;
      }
      value.status = SolverStatus::kBreakdown;
    }
    ++report.inner_failures;
    return value;
  };
  const auto accept = [&] {
#if defined(AUTOQC_USE_HDF5)
    if constexpr (parkable) {
      if (result.state_ && result.state_->parked_) {
        auto& root = *result.state_->parked_;
        root.files->Remove(root.id);
      }
    }
#endif
    result.state_.emplace(std::move(*candidate));
    candidate.reset();
    std::ranges::copy(coefficients.Span(), result.coefficients_.Span().begin());
    std::ranges::copy(gradient.Storage(), result.gradient_.Span().begin());
  };
  const auto restore = [&] {
    discard_candidate();
    std::ranges::copy(result.gradient_.Span(), gradient.Storage().begin());
  };
  const auto optimize = [&] {
    const auto evaluate_with_recovery = [&](std::span<const T> x) {
      try {
        return evaluate(x);
      } catch (const ArrayError& error) {
        if (!recycle_work || error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
        release_recycling();
        return evaluate(x);
      }
    };
    const auto run = [&](auto newton) {
      return OptimizeCorrelatedOrbitalsInto(
          space, work, vector(result.point_.Span()), gradient, block(1),
          block(2), block(3), block(4), block(5), options_, report,
          evaluate_with_recovery, accept, restore, newton);
    };
    const auto accepted = [&] {
      if constexpr (!stationary) {
        return run(nullptr);
      } else {
        return run([&](const Evaluation& current, auto& workspace, auto g,
                       auto rhs, auto delta) {
          if (!report.iterations) {
            prepare_recycling();
          }
          current_history.Clear();
          std::size_t zero_actions = 0;
          bool workspace_exhausted = false;
          const auto apply_hessian = [&](auto x, auto y) {
            std::span<const T> direction(x.data(), x.Size());
            const std::span<T> image(y.data(), y.Size());
            // The zero initial Krylov vector needs no molecular response.
            if (!context.MaxCount(std::ranges::any_of(
                    direction, [](T value) { return value != T{}; }))) {
              std::ranges::fill(image, T{});
              ++zero_actions;
              return true;
            }
            std::span<const T> coordinates = result.point_.Span();
            auto target = [&] {
              if constexpr (psa || kUnrestricted) {
                return full_gradient;
              } else {
                return NDArray<T, 2>(image, shapes[0]);
              }
            }();
            if constexpr (kUnrestricted) {
              const NDArray<T, 2> full_direction(full_chart.Span().last(extent),
                                                 full_shape);
              embed_spin_point(coordinates, full_point);
              embed_spin_point(direction, full_direction);
              coordinates = full_point.Storage();
              direction = full_direction.Storage();
            }
            typename Method::template OrbitalResponseFor<Inner> response{
                .solver = solver,
                .gradient = &target,
                .coordinates = coordinates,
                .seed = &*result.state_,
                .max_root_step = std::min(1e-8, options_.max_root_step),
                .direction = direction};
            auto storage = amplitude_storage_;
            auto previous = result.state_->LocalBytes();
#if defined(AUTOQC_USE_HDF5)
            if (result.state_->parked_) {
              storage = CCAmplitudeStorage::kHdf5;
            }
            if (root_files) {
              previous =
                  ArraySizeAdd(previous, root_files->Stats().metadata_bytes);
            }
#endif
            const auto hessian =
                method.template RunCollective<Inner, !psa, true>(
                    context, scratch, &response, nullptr, storage);
            const auto& stats = hessian.Report();
            report.primal_iterations += stats.iterations;
            report.adjoint_matvecs += response.adjoint.work.a_calls;
            report.hot_controlled_allocations +=
                stats.hot_controlled_allocations;
            report.resident_allocation_bytes =
                std::max(report.resident_allocation_bytes,
                         ArraySizeAdd(ArraySizeAdd(live_fixed(), previous),
                                      stats.controlled_peak_upper_bound_bytes));
            report.external_payload_bytes = std::max(
                report.external_payload_bytes, stats.external_payload_bytes);
            if (response.root_rejected || !hessian.Converged() ||
                !response.adjoint.output_valid ||
                !response.adjoint.final_verified) {
              report.root_rejections += response.root_rejected;
              return false;
            }
            extract_chart(image);
            if constexpr (kRestrictedOpenShell) {
              current_history.Append(direction, image);
            }
            return true;
          };
          const auto apply = [&](auto x, auto y) {
            try {
              return apply_hessian(x, y);
            } catch (const ArrayError& error) {
              if (error.Code() == ArrayErrorCode::kWorkspace) {
                workspace_exhausted = true;
              }
              throw;
            }
          };
          const auto identity = [&] {
            return CorrelatedStationaryDirectionInto(
                space, current.norm, g, rhs, delta, outer_options, workspace,
                apply, report.orbital_hessian_matvecs);
          };
          auto search = [&] {
            if constexpr (kRestrictedOpenShell) {
              if (recycle_work && !previous_history.Empty()) {
                return CorrelatedStationaryDirectionInto(
                    space, current.norm, g, rhs, delta, outer_options,
                    *recycle_work, apply, report.orbital_hessian_matvecs,
                    [&](auto x, auto y, SolverStep) {
                      previous_history.Apply(std::span(x.data(), x.Size()),
                                             std::span(y.data(), y.Size()));
                    });
              }
            }
            return identity();
          }();
          if (recycle_work && workspace_exhausted) {
            release_recycling();
            search = identity();
          } else if (recycle_work && !previous_history.Empty() &&
                     !search.output_valid) {
            current_history.Clear();
            search = identity();
          }
          std::swap(previous_history, current_history);
          report.orbital_hessian_matvecs -= zero_actions;
          return search;
        });
      }
    }();
    release_recycling();
    report.total_energy = std::real(accepted.energy);
    report.imaginary_energy = std::imag(accepted.energy);
    report.reference_energy = accepted.primal.reference_energy;
    report.gradient_norm = accepted.norm;
    report.primal_status = accepted.primal.status;
    report.adjoint_status = accepted.adjoint.status;
    report.primal_residual = accepted.primal.residual_norm;
    report.adjoint_residual = accepted.adjoint.true_residual;
  };
#if defined(AUTOQC_USE_HDF5)
  if constexpr (parkable) {
    try {
      optimize();
      discard_candidate();
      if (checkpoint || (result.state_ && result.state_->parked_)) {
        backing = {};
        vectors = {};
        coefficients = {};
        full_chart = {};
        if (checkpoint) {
          if (report.output_valid) {
            const bool parked = result.state_->parked_.has_value();
            checkpoint->path =
                SaveCheckpoint(checkpoint->session, result, checkpoint->name,
                               checkpoint->generation);
            report.external_payload_bytes =
                std::max(report.external_payload_bytes,
                         ArraySizeAdd(DistributedCCSDCheckpointCacheBytes(),
                                      parked ? Inner::kRootCacheBytes : 0));
          }
          result.state_.reset();
        } else {
          result.state_->UnparkRoot(context, allocator, available());
        }
      }
    } catch (...) {
      if (root_files) {
        root_files->Finish(false);
      }
      throw;
    }
    if (root_files) {
      root_files->Finish(true);
    }
  } else
#endif
  {
    optimize();
  }
  report.result_bytes = ArraySizeAdd(
      orbital_bytes, result.state_ ? result.state_->LocalBytes() : 0);
  return result;
}

#if defined(AUTOQC_USE_HDF5)
enum class OOCCSDCheckpointField : std::uint8_t {
  kBuild = 6,
  kReference,
  kStatus = 11,
  kIterations,
  kEvaluations,
  kInitialEnergy,
  kReferenceEnergy,
  kCorrelationReal,
  kCorrelationImaginary,
  kGradientNorm,
  kPrimalResidual,
  kAdjointResidual,
  kPayload
};

using OOCCSDCheckpointHeader =
    std::array<std::uint64_t,
               std::to_underlying(OOCCSDCheckpointField::kPayload) + 4>;

enum class OOCCSDCheckpointMatrix : std::uint8_t {
  kCoefficients,
  kCoordinates,
  kGradient
};

// The dataset names, logical dimensions and digest slots also define the
// layout reconstructed on a new communicator.
template <class W, std::size_t excitation_rank>
struct OOCCSDCheckpointLayout {
  static constexpr bool kUnrestricted = std::same_as<W, UhfWaveFunction>;
  static constexpr bool kOpenShell = std::same_as<W, RohfWaveFunction>;
  static constexpr bool kRestricted = std::same_as<W, RhfWaveFunction>;
  static constexpr std::size_t kChannels = kUnrestricted ? 2 : 1;
  static constexpr bool kHierarchy = excitation_rank > 2;
  static constexpr bool kPSA = kHierarchy && (kRestricted || kOpenShell);
  static_assert(!kHierarchy ||
                excitation_rank <= kHierarchyCheckpointAmplitudes.size());
  static constexpr std::size_t kBlocks = kHierarchy      ? excitation_rank
                                         : kOpenShell    ? 9
                                         : kUnrestricted ? 5
                                                         : 2;

  std::array<std::size_t, 2> orbitals;
  std::array<std::array<std::size_t, 2>, kChannels> shape{};
  std::array<std::size_t, 3> domains{};
  std::array<std::size_t, kBlocks> compact_counts{};
  std::size_t majority = 0;

  template <LapackScalar T>
  void SetShape(const SCFResult<T>& scf, std::size_t frozen,
                std::size_t limit) {
    if constexpr (kOpenShell) {
      const auto n = orbitals[1];
      ArrayRequire(ArrayMultiply(n, sizeof(std::size_t)) <= limit,
                   ArrayErrorCode::kWorkspace);
      auto columns = GtoAllocate<std::size_t>(scf.Molecule().GetAllocator(), n);
      std::tie(domains, majority) = SelectPSACCSDColumns(
          scf.Occupations(0), scf.Occupations(1), frozen, columns.Span());
      const auto [d, o, v] = domains;
      shape[0] = {ArraySizeAdd(ArrayMultiply(d, o), ArrayMultiply(d + o, v)),
                  1};
    } else {
      for (std::size_t s = 0; s < kChannels; ++s) {
        shape[s] = CCSDOrbitalShape<W>(scf.Occupations(s), frozen);
      }
      if constexpr (kPSA) {
        domains = {shape[0][0], 0, shape[0][1]};
      }
    }
  }

  template <class Inner>
  void SetCompactCounts()
    requires(kPSA)
  {
    const auto [d, o, v] = domains;
    using Couplings = typename Inner::PSA;
    Inner::Plan::ForBlocks([&]<std::size_t b, std::size_t> {
      compact_counts[b] =
          PSAExcitationLayout<std::tuple_element_t<b, Couplings>>::Count(d, o,
                                                                         v);
    });
  }

  std::array<std::size_t, 2> ActiveShape() const {
    if constexpr (kUnrestricted) {
      return {ArraySizeAdd(shape[0][0], shape[1][0]),
              ArraySizeAdd(shape[0][1], shape[1][1])};
    } else {
      return shape[0];
    }
  }

  template <class Visit>
  void Dense(Visit&& visit) const {
    constexpr std::array names = [] {
      if constexpr (kUnrestricted) {
        return std::array{
            std::array{"c_alpha", "kappa_alpha", "gradient_alpha"},
            std::array{"c_beta", "kappa_beta", "gradient_beta"}};
      } else {
        return std::array<std::array<const char*, 3>, 1>{
            {{"c", "kappa", "gradient"}}};
      }
    }();
    for (std::size_t s = 0; s < kChannels; ++s) {
      visit(names[s][0], OOCCSDCheckpointMatrix::kCoefficients, s, orbitals);
      visit(names[s][1], OOCCSDCheckpointMatrix::kCoordinates, s, shape[s]);
      visit(names[s][2], OOCCSDCheckpointMatrix::kGradient, s, shape[s]);
    }
  }

  template <std::size_t rank, class Visit>
  void Amplitudes(bool left, Visit&& visit) const {
    if constexpr (kHierarchy) {
      constexpr std::array adjoints{
          "lambda1",  "lambda2",  "lambda3",  "lambda4",
          "lambda5",  "lambda6",  "lambda7",  "lambda8",
          "lambda9",  "lambda10", "lambda11", "lambda12",
          "lambda13", "lambda14", "lambda15", "lambda16"};
      static_assert(adjoints.size() == kHierarchyCheckpointAmplitudes.size());
      const auto& names = left ? adjoints : kHierarchyCheckpointAmplitudes;
      if constexpr (kPSA) {
        static_assert(rank == 1);
        for (std::size_t b = 0; b < kBlocks; ++b) {
          visit(names[b], b, (left ? kBlocks : 0) + b,
                std::array{compact_counts[b]});
        }
      } else {
        static_assert(rank >= 2 && rank % 2 == 0 && rank / 2 <= kBlocks);
        constexpr auto excitation = rank / 2;
        constexpr auto b = excitation - 1;
        const auto [no, nv] = ActiveShape();
        std::array<std::size_t, rank> dims{};
        if (std::min(no, nv) >= excitation) {
          dims.fill(nv);
          std::fill_n(dims.begin(), excitation, no);
        }
        visit(names[b], 0, (left ? kBlocks : 0) + b, dims);
      }
    } else if constexpr (kOpenShell) {
      constexpr std::array names{
          std::array{"t_dv", "t_do", "t_ov", "t_ddvv", "t_ddvo", "t_ddoo",
                     "t_odvv", "t_odvo", "t_oovv"},
          std::array{"l_dv", "l_do", "l_ov", "l_ddvv", "l_ddvo", "l_ddoo",
                     "l_odvv", "l_odvo", "l_oovv"}};
      const auto shapes =
          PSACCSDStorageShapes(domains[0], domains[1], domains[2]);
      for (std::size_t b = 0; b < kBlocks; ++b) {
        if (PSACCSDStorageRank(as<PSACCSDTensor>(b)) == rank) {
          std::array<std::size_t, rank> dims;
          std::copy_n(shapes[b].begin(), rank, dims.begin());
          visit(names[left][b], b, (left ? kBlocks : 0) + b, dims);
        }
      }
    } else if constexpr (rank != 1) {
      constexpr auto names = [] {
        if constexpr (rank == 2) {
          if constexpr (kUnrestricted) {
            return std::array{std::array{"t1a", "t1b"},
                              std::array{"lambda1a", "lambda1b"}};
          } else {
            return std::array{std::array{"t1"}, std::array{"lambda1"}};
          }
        } else {
          if constexpr (kUnrestricted) {
            return std::array{
                std::array{"t2aa", "t2ab", "t2bb"},
                std::array{"lambda2aa", "lambda2ab", "lambda2bb"}};
          } else {
            return std::array{std::array{"t2"}, std::array{"lambda2"}};
          }
        }
      }();
      const auto start = left ? kBlocks : 0;
      for (std::size_t b = 0; b < names[left].size(); ++b) {
        if constexpr (rank == 2) {
          visit(names[left][b], b, start + b, shape[b]);
        } else {
          const auto& first = shape[b == 2];
          const auto& second = shape[b != 0];
          auto dims = std::array{first[0], second[0], first[1], second[1]};
          visit(names[left][b], b, start + kChannels + b, dims);
        }
      }
    }
  }

  template <class Visit>
  static void ForAmplitudeRanks(const Visit& visit) {
    if constexpr (kPSA) {
      visit.template operator()<1>();
    } else {
      if constexpr (kOpenShell) {
        visit.template operator()<1>();
      }
      [&]<std::size_t... k>(std::index_sequence<k...>) {
        (visit.template operator()<2 * (k + 1)>(), ...);
      }(std::make_index_sequence<excitation_rank>{});
    }
  }

  template <LapackScalar T>
  auto Arrays() const {
    std::array<CheckpointArraySpec, 1 + 3 * kChannels + 2 * kBlocks> specs;
    specs[0] = CheckpointArray<std::uint64_t, 1>(
        "oo_header", {OOCCSDCheckpointHeader{}.size()});
    std::size_t next = 1;
    const auto add = [&](auto name, auto, std::size_t, auto dims) {
      specs[next++] = CheckpointArray<T>(name, dims);
    };
    Dense(add);
    for (bool left : {false, true}) {
      ForAmplitudeRanks([&]<std::size_t rank> { Amplitudes<rank>(left, add); });
    }
    return specs;
  }
};

template <class Reference, std::size_t excitation_rank>
static OOCCSDCheckpointHeader DescribeOOCCSDCheckpoint(
    const Reference& reference, GtoBackend backend, std::size_t frozen,
    const OOCCSDCheckpointLayout<typename Reference::WaveFunctionType,
                                 excitation_rank>& layout) {
  using T = typename Reference::Scalar;
  using W = typename Reference::WaveFunctionType;
  using Key = OOCCSDCheckpointField;
  constexpr bool restricted = std::same_as<W, RhfWaveFunction>;
  constexpr auto form = restricted ? DistributedCCSDForm::kRestricted
                                   : DistributedCCSDForm::kCanonical;
  constexpr bool unrestricted = std::same_as<W, UhfWaveFunction>;
  constexpr bool open_shell = std::same_as<W, RohfWaveFunction>;
  constexpr bool psa = OOCCSDCheckpointLayout<W, excitation_rank>::kPSA;
  const auto recipes = [] {
    if constexpr (excitation_rank > 2) {
      using Inner =
          typename DistributedOOCCSDResult<Reference, excitation_rank>::Inner;
      BasisHash recipe;
      for (const auto id : Inner::Plan::RecipeIdentities()) {
        recipe.Word(id);
      }
      std::array<std::uint64_t, 4> words{};
      EncodeMoleDigest(recipe.Finish(), words);
      if constexpr (psa) {
        words = PSAHierarchyCheckpointRecipe<typename Inner::Plan,
                                             typename Inner::PSA>(words);
      }
      return std::array{words[0], words[1], words[2]};
    } else if constexpr (unrestricted || open_shell) {
      const auto words = UnrestrictedCCSDRecipeDigest<T>();
      return std::array{words[0], words[1], words[2]};
    } else {
      return DistributedCCSDRecipeIdentities<T, form>();
    }
  }();
  OOCCSDCheckpointHeader header{excitation_rank > 3 ? 0x41514f4f43484945ULL
                                : excitation_rank == 3
                                    ? (psa            ? 0x41514f4f50534354ULL
                                       : unrestricted ? 0x41514f4f55434354ULL
                                                      : 0x41514f4f47434354ULL)
                                : unrestricted ? 0x41514f4f55434344ULL
                                : restricted   ? 0x41514f4f52434344ULL
                                : open_shell   ? 0x41514f4f50434344ULL
                                               : 0x41514f4f47434344ULL,
                                1,
                                ArrayMpiTypeTag<T>(),
                                recipes[0],
                                recipes[1],
                                recipes[2]};
  header[std::to_underlying(Key::kBuild)] =
      CCSDCheckpointBuildIdentity(backend);
  BasisHash scientific;
  scientific.Text(
      excitation_rank == 3
          ? (psa ? (open_shell ? "autoqc-oo-roccsdt-psa-ordered-givens-v1"
                               : "autoqc-oo-rccsdt-psa-ordered-givens-v1")
             : unrestricted ? "autoqc-oo-uccsdt-ordered-givens-v1"
                            : "autoqc-oo-gccsdt-ordered-givens-v1")
      : unrestricted ? "autoqc-oo-uccsd-ordered-givens-v1"
      : restricted   ? "autoqc-oo-rccsd-ordered-givens-v1"
      : open_shell   ? "autoqc-oo-psa-ordered-givens-v1"
                     : "autoqc-oo-gccsd-ordered-givens-v1");
  if constexpr (excitation_rank > 3) {
    scientific.Text("autoqc-oo-hierarchy-v1");
    scientific.Word(excitation_rank);
  }
  scientific.Word(as<std::uint64_t>(backend));
  const auto scale = reference.HamiltonianModel().CoulombScale();
  const auto& shape = layout.shape;
  const auto reference_words = [&] {
    if constexpr (unrestricted) {
      return CCSDCheckpointHeader<W>(reference.SCF(), scale, frozen,
                                     shape[0][0], shape[0][1], shape[1][0],
                                     shape[1][1]);
    } else if constexpr (open_shell) {
      const auto [d, o, v] = layout.domains;
      return CCSDCheckpointHeader<W>(reference.SCF(), scale, frozen, d, o, v,
                                     layout.majority);
    } else {
      return CCSDCheckpointHeader<W>(reference.SCF(), scale, frozen,
                                     shape[0][0], shape[0][1]);
    }
  }();
  for (const auto word : reference_words) {
    scientific.Word(word);
  }
  if constexpr (psa) {
    for (const auto n : layout.compact_counts) {
      scientific.Word(n);
    }
  }
  EncodeMoleDigest(
      scientific.Finish(),
      std::span(header).subspan(std::to_underlying(Key::kReference), 4));
  return header;
}

template <LapackScalar T, class W, std::size_t excitation_rank, class Transfer>
static void TransferOOCCSDCheckpointAmplitudes(
    ExecutionContext& context, Allocator allocator, std::size_t bytes,
    const OOCCSDCheckpointLayout<W, excitation_rank>& layout,
    const Transfer& transfer) {
  layout.ForAmplitudeRanks([&]<std::size_t rank> {
    IOPlan<T, rank> io(context, allocator, bytes);
    for (bool left : {false, true}) {
      layout.template Amplitudes<rank>(
          left, [&](auto name, std::size_t block, std::size_t slot, auto) {
            transfer.template operator()<rank>(io, name, left, block, slot);
          });
    }
  });
}

template <class Reference, std::size_t excitation_rank>
static auto OOCCSDCheckpointDense(
    const DistributedOOCCSDResult<Reference, excitation_rank>& result,
    OOCCSDCheckpointMatrix kind, std::size_t spin) {
  if (kind == OOCCSDCheckpointMatrix::kCoefficients) {
    return result.Coefficients(spin);
  }
  return kind == OOCCSDCheckpointMatrix::kCoordinates
             ? result.Coordinates(spin)
             : result.OrbitalGradient(spin);
}

template <class Reference, std::size_t excitation_rank>
static auto OOCCSDCheckpointDenseDigest(
    ExecutionContext& context,
    const DistributedOOCCSDResult<Reference, excitation_rank>& result,
    const OOCCSDCheckpointLayout<typename Reference::WaveFunctionType,
                                 excitation_rank>& layout) {
  BasisHash dense;
  std::array<std::uint64_t, 4> replicated{};
  context.Validate([&] {
    layout.Dense(
        [&](auto, OOCCSDCheckpointMatrix kind, std::size_t spin, auto) {
          const auto view = OOCCSDCheckpointDense(result, kind, spin);
          for (const auto extent : view.shape()) {
            dense.Word(extent);
          }
          for (const auto x : view.Storage()) {
            ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
            for (const auto word : GlobalArrayScalarWords(x)) {
              dense.Word(word);
            }
          }
        });
    EncodeMoleDigest(dense.Finish(), replicated);
  });
  context.MatchWords(replicated);
  return replicated;
}

inline auto OOCCSDCheckpointDigest(
    ExecutionContext& context, const OOCCSDCheckpointHeader& header,
    const std::array<std::uint64_t, 4>& replicated,
    const std::array<std::uint64_t, 4>& local) {
  constexpr auto payload = std::to_underlying(OOCCSDCheckpointField::kPayload);
  std::array<std::uint64_t, payload + 4> metadata{};
  std::ranges::copy(std::span(header).first(payload), metadata.begin());
  std::ranges::copy(replicated, metadata.begin() + payload);
  return DistributedCCSDCheckpointDigest(context, local, metadata);
}

template <class Reference, std::size_t excitation_rank, class Access>
static auto OOCCSDCheckpointDigest(
    ExecutionContext& context, const OOCCSDCheckpointHeader& header,
    const DistributedOOCCSDResult<Reference, excitation_rank>& result,
    const OOCCSDCheckpointLayout<typename Reference::WaveFunctionType,
                                 excitation_rank>& layout,
    Access&& access) {
  const auto replicated = OOCCSDCheckpointDenseDigest(context, result, layout);
  std::array<std::uint64_t, 4> local{};
  context.Validate([&] {
    for (bool left : {false, true}) {
      layout.ForAmplitudeRanks([&]<std::size_t rank> {
        layout.template Amplitudes<rank>(
            left, [&](auto, std::size_t block, std::size_t slot, auto) {
              const auto view = access.template operator()<rank>(left, block);
              if constexpr (OOCCSDCheckpointLayout<
                                typename Reference::WaveFunctionType,
                                excitation_rank>::kPSA) {
                HashDistributedPSACoordinates(local, slot, view);
              } else {
                HashDistributedCCSDTiles(local, slot, view);
              }
            });
      });
    }
  });
  return OOCCSDCheckpointDigest(context, header, replicated, local);
}

template <class Reference, CCSinglesPolicy singles, class Work>
template <std::size_t rank, class State>
auto OOCCSDMethod<Reference, singles, Work>::CheckpointAmplitude(
    State& state, bool left, std::size_t block) {
  if constexpr (kDistributedPSAHierarchy) {
    static_assert(rank == 1);
    auto& bank = left ? state.left_blocks_ : state.blocks_;
    return bank[block]->Handle();
  } else if constexpr (kDistributedHierarchy) {
    auto& bank = left ? state.left_blocks_ : state.blocks_;
    return std::get<rank / 2 - 1>(bank)->Handle();
  } else if constexpr (kUnrestricted) {
    auto& source = left ? *state.left_ : state.right_;
    if constexpr (rank == 2) {
      return source.singles[block]->Handle();
    } else {
      return source.doubles[block]->Handle();
    }
  } else if constexpr (kRestrictedOpenShell) {
    auto& store = left ? *state.adjoints_ : *state.amplitudes_;
    const auto views = [&] {
      if constexpr (std::is_const_v<State>) {
        return store.Read();
      } else {
        return store.Write();
      }
    }();
    using Scalar = std::conditional_t<std::is_const_v<State>, const T, T>;
    return std::get<GlobalArrayView<Scalar, rank>>(views[block]);
  } else if constexpr (rank == 2) {
    return left ? state.left_->singles.Handle() : state.singles_.Handle();
  } else {
    return left ? state.left_->doubles.Handle() : state.doubles_.Handle();
  }
}

template <class Reference, CCSinglesPolicy singles, class Work>
ScratchPath OOCCSDMethod<Reference, singles, Work>::SaveCheckpoint(
    ScratchSession& session, const DistributedCheckpointResult& result,
    std::string_view name, std::uint64_t generation) const
  requires(kDistributed || kDistributedHierarchy)
{
  auto& context = session.Context();
  const auto& molecule = reference_.SCF().Molecule();
  using Key = OOCCSDCheckpointField;
  const auto index = [](Key key) { return std::to_underlying(key); };
  OOCCSDCheckpointHeader header{};
  const auto& scf = reference_.SCF();
  OOCCSDCheckpointLayout<W, kCheckpointRank> layout{
      {scf.Frame().dimension, scf.Report().rank}};
  bool parked = false;
  context.Validate([&] {
    reference_.Validate();
    result.ReferenceState().Validate();
    const auto& r = result.Report();
    const auto& state = result.State();
    const auto& cc = state.Report();
    const ExecutionContext* state_context = nullptr;
    if constexpr (kDistributedHierarchy && !kDistributedPSAHierarchy) {
      parked = bool(state.parked_);
      ArrayRequire(cc.occupied && cc.virtuals && (parked || state.left_ready_),
                   ArrayErrorCode::kLayout);
      if (parked) {
        state_context = &state.parked_->files->Context();
      }
    }
    if constexpr (kDistributedPSAHierarchy) {
      parked = state.parked_.has_value();
      ArrayRequire(state.left_report_ && state.left_report_->output_valid &&
                       (parked || (state.blocks_[0] && state.left_blocks_[0])),
                   ArrayErrorCode::kLayout);
      state_context =
          parked
              ? &state.parked_->files->Context()
              : &CheckpointAmplitude<1>(state, false, 0).Descriptor().Context();
    } else if (!parked) {
      state_context =
          &CheckpointAmplitude<2>(state, false, 0).Descriptor().Context();
    }
    ArrayRequire(session.Scope() != StorageScope::kRankLocal && generation &&
                     result.backend_ == backend_ &&
                     r.frozen_core == frozen_core_ && state_context == &context,
                 ArrayErrorCode::kLayout);
    ArrayRequire(cc.converged && r.primal_status == SolverStatus::kConverged &&
                     r.adjoint_status == SolverStatus::kConverged,
                 ArrayErrorCode::kNumeric);
    layout.SetShape(scf, frozen_core_,
                    molecule.AvailableBytes(context.MemoryLimit()));
    if constexpr (kDistributedPSAHierarchy) {
      layout.template SetCompactCounts<
          typename DistributedCheckpointResult::Inner>();
    }
    header =
        DescribeOOCCSDCheckpoint(reference_, backend_, frozen_core_, layout);
    auto actual = layout;
    if constexpr (kDistributedPSAHierarchy) {
      const std::size_t majority = cc.spin_occupied[1] > cc.spin_occupied[0];
      const auto d = cc.spin_occupied[majority ^ 1U];
      const auto o = cc.spin_occupied[majority] - d;
      const auto v = cc.spin_virtuals[majority];
      ArrayRequire(
          layout.domains == std::array{d, o, v} && layout.majority == majority,
          ArrayErrorCode::kLayout);
      if (parked) {
        ArrayRequire(state.parked_->shapes == layout.compact_counts,
                     ArrayErrorCode::kShape);
      } else {
        for (bool left : {false, true}) {
          for (std::size_t b = 0; b < layout.compact_counts.size(); ++b) {
            ArrayRequire(CheckpointAmplitude<1>(state, left, b).Size() ==
                             layout.compact_counts[b],
                         ArrayErrorCode::kShape);
          }
        }
      }
    } else if constexpr (kUnrestricted) {
      for (std::size_t spin = 0; spin < layout.shape.size(); ++spin) {
        actual.shape[spin] = {cc.spin_occupied[spin], cc.spin_virtuals[spin]};
      }
    } else if constexpr (kRestrictedOpenShell) {
      ArrayRequire(state.trial_ && state.adjoints_.has_value(),
                   ArrayErrorCode::kLayout);
      actual.domains = state.Domains();
      actual.majority = state.MajoritySpin();
    } else {
      actual.shape[0] = {cc.occupied, cc.virtuals};
    }
    ArrayRequire(header == DescribeOOCCSDCheckpoint(result.ReferenceState(),
                                                    result.backend_,
                                                    r.frozen_core, actual),
                 ArrayErrorCode::kLayout);
    header[index(Key::kStatus)] = std::to_underlying(r.status);
    header[index(Key::kIterations)] = r.iterations;
    header[index(Key::kEvaluations)] = r.evaluations;
    const std::array values{r.initial_energy,      cc.reference_energy,
                            cc.correlation_energy, cc.imaginary_energy,
                            r.gradient_norm,       r.primal_residual,
                            r.adjoint_residual};
    for (std::size_t i = 0; i < values.size(); ++i) {
      ArrayRequire(std::isfinite(values[i]), ArrayErrorCode::kNumeric);
      header[index(Key::kInitialEnergy) + i] =
          std::bit_cast<std::uint64_t>(values[i]);
    }
  });
  context.MatchWords(header);
  const auto access = [&]<std::size_t rank>(bool left, std::size_t block) {
    return CheckpointAmplitude<rank>(result.State(), left, block);
  };
  context.MatchWords(std::array<std::uint64_t, 1>{parked});
  if (!parked) {
    const auto digest =
        OOCCSDCheckpointDigest(context, header, result, layout, access);
    std::ranges::copy(digest, header.begin() + index(Key::kPayload));
  }
  const auto specs = layout.template Arrays<T>();
  BudgetAllocator budget(molecule.GetAllocator(),
                         molecule.AvailableBytes(context.MemoryLimit()));
  return WithDistributedCCSDCheckpointIO<T>(
      context, budget,
      [&](Allocator a, std::size_t bytes) {
        CheckpointPlan plan(session, a, name, specs, HdfBackend::kAuto, true);
        auto writer = plan.Begin(generation);
        try {
          {
            IOPlan<T, 2> io(context, a, bytes);
            layout.Dense([&](auto name, OOCCSDCheckpointMatrix kind,
                             std::size_t spin, auto) {
              const auto view = OOCCSDCheckpointDense(result, kind, spin);
              writer.WriteBlock(
                  name, {},
                  context.Rank() == 0 ? view : NDArray<const T, 2>({}, {0, 0}),
                  io);
            });
          }
          if constexpr (kDistributedPSAHierarchy) {
            if (parked) {
              using Inner = typename DistributedCheckpointResult::Inner;
              std::array<std::uint64_t, 4> local{};
              Inner::WithCheckpointRootTiles(
                  context, budget, layout.compact_counts, bytes,
                  [&](const auto& models, std::span<T> tile,
                      std::size_t shared_io, std::size_t root_io) {
                    result.State().template ReadParkedRoot<true>(
                        context, a, root_io, [&](const auto& read) {
                          TransferOOCCSDCheckpointAmplitudes<T>(
                              context, a, shared_io, layout,
                              [&]<std::size_t>(auto& io, auto name, bool left,
                                               std::size_t b,
                                               std::size_t slot) {
                                const auto view = models[b]->Handle();
                                const auto& d = view.Descriptor();
                                std::size_t offset = 0;
                                writer.WriteTiles(
                                    name, view, tile, io,
                                    [&](std::size_t id, std::span<T> values) {
                                      read(left, b, offset, values);
                                      offset += values.size();
                                      HashDistributedPSATile(
                                          local, slot, d.Shape()[0],
                                          d.TileOrigin(id)[0],
                                          std::span<const T>(values));
                                    });
                              });
                        });
                  });
              const auto dense =
                  OOCCSDCheckpointDenseDigest(context, result, layout);
              const auto digest =
                  OOCCSDCheckpointDigest(context, header, dense, local);
              std::ranges::copy(digest, header.begin() + index(Key::kPayload));
            }
          } else if constexpr (kDistributedHierarchy) {
            if (parked) {
              using Inner = typename DistributedCheckpointResult::Inner;
              const auto& state = result.State();
              const auto& root = state.parked_->layout;
              std::array<std::uint64_t, 4> local{};
              Inner::WithCheckpointRootTiles(
                  context, budget, root, bytes,
                  [&](const auto& models, std::span<T> tile,
                      std::size_t shared_io, std::size_t root_io) {
                    state.template ReadParkedRoot<true>(
                        a, root_io, [&](const auto& read) {
                          TransferOOCCSDCheckpointAmplitudes<T>(
                              context, a, shared_io, layout,
                              [&]<std::size_t rank>(auto& io, auto name,
                                                    bool left, std::size_t,
                                                    std::size_t slot) {
                                constexpr auto b = rank / 2 - 1;
                                const auto view = std::get<b>(models)->Handle();
                                const auto& d = view.Descriptor();
                                auto offset = root.memory.offsets[b];
                                writer.WriteTiles(
                                    name, view, tile, io,
                                    [&](std::size_t id, std::span<T> values) {
                                      read(left, offset, values);
                                      offset += values.size();
                                      HashDistributedCCSDTile(
                                          local, slot, d, id,
                                          NDArray<const T, rank>(
                                              values, d.TileShape(id)));
                                    });
                              });
                        });
                  });
              const auto dense =
                  OOCCSDCheckpointDenseDigest(context, result, layout);
              const auto digest =
                  OOCCSDCheckpointDigest(context, header, dense, local);
              std::ranges::copy(digest, header.begin() + index(Key::kPayload));
            }
          }
          if (!parked) {
            TransferOOCCSDCheckpointAmplitudes<T>(
                context, a, bytes, layout,
                [&]<std::size_t rank>(auto& io, auto name, bool left,
                                      std::size_t block, std::size_t) {
                  writer.WriteArray(
                      name, access.template operator()<rank>(left, block), io);
                });
          }
          {
            IOPlan<std::uint64_t, 1> io(context, a, bytes);
            const auto words = std::span(header).first(
                context.Rank() == 0 ? header.size() : 0);
            writer.WriteBlock("oo_header", {},
                              NDArray<std::uint64_t, 1>(words, {words.size()}),
                              io);
          }
          writer.Commit();
        } catch (...) {
          writer.Abort();
          plan.DiscardStaging();
          throw;
        }
        ScratchPath path;
        path.Assign(plan.Path());
        return path;
      },
      specs.size());
}

template <class Reference, CCSinglesPolicy singles, class Work>
auto OOCCSDMethod<Reference, singles, Work>::LoadCheckpoint(
    ExecutionContext& context, std::string_view path,
    std::uint64_t generation) const -> DistributedCheckpointResult
  requires(kDistributed || kDistributedHierarchy)
{
  return LoadCheckpointImpl(context, path, generation, nullptr);
}

template <class Reference, CCSinglesPolicy singles, class Work>
auto OOCCSDMethod<Reference, singles, Work>::LoadCheckpointImpl(
    ExecutionContext& context, std::string_view path, std::uint64_t generation,
    const CCArchivedRootTarget* target) const -> DistributedCheckpointResult
  requires(kDistributed || kDistributedHierarchy)
{
  using Inner = typename DistributedCheckpointResult::Inner;
  using Key = OOCCSDCheckpointField;
  const auto index = [](Key key) { return std::to_underlying(key); };
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto allocator = molecule.GetAllocator();
  const std::array orbitals{scf.Frame().dimension, scf.Report().rank};
  OOCCSDCheckpointLayout<W, kCheckpointRank> layout{orbitals};
  OOCCSDCheckpointHeader expected{}, header{};
  std::array<std::size_t, 2> no{}, nv{}, counts{};
  std::size_t c = 0, x = 0;
  context.Validate([&] {
    reference_.Validate();
    layout.SetShape(scf, frozen_core_,
                    molecule.AvailableBytes(context.MemoryLimit()));
    if constexpr (kDistributedPSAHierarchy) {
      layout.template SetCompactCounts<Inner>();
    } else if constexpr (kDistributedHierarchy) {
      const auto active = layout.ActiveShape();
      ArrayRequire(active[0] && active[1], ArrayErrorCode::kShape);
    }
    expected =
        DescribeOOCCSDCheckpoint(reference_, backend_, frozen_core_, layout);
    for (std::size_t spin = 0; spin < layout.shape.size(); ++spin) {
      no[spin] = layout.shape[spin][0];
      nv[spin] = layout.shape[spin][1];
      counts[spin] = ArrayProduct(layout.shape[spin]);
    }
    c = ArrayProduct(orbitals);
    x = ArraySizeAdd(counts[0], counts[1]);
  });
  context.MatchWords(
      std::array<std::uint64_t, 2>{as<bool>(target), generation});
  context.Require(!target || (kDistributedHierarchy &&
                              &target->files->Context() == &context),
                  ArrayErrorCode::kLayout);
  context.MatchWords(expected);
  const auto specs = layout.template Arrays<T>();
  const bool shared = context.Size() > 1;
  const HdfStoragePolicy policy{
      .scope = shared ? StorageScope::kShared : StorageScope::kSerial,
      .allow_root_streaming = shared,
      .shared_path = shared};
  DistributedCheckpointResult result(reference_);
  result.backend_ = backend_;
  if constexpr (kRestrictedOpenShell && !kDistributedPSAHierarchy) {
    result.state_.emplace(Inner(scf));
    auto& state = *result.state_;
    state.trial_ = true;
    state.domains_ = layout.domains;
    state.majority_ = layout.majority;
    state.backend_ = backend_;
    state.scale_ = reference_.HamiltonianModel().CoulombScale();
    state.amplitudes_.emplace(context, allocator, state.Domains(), state.kWidth,
                              molecule.AvailableBytes(context.MemoryLimit()));
    state.adjoints_.emplace(context, allocator, state.Domains(), state.kWidth,
                            molecule.AvailableBytes(context.MemoryLimit()));
  }
  BudgetAllocator budget(allocator,
                         molecule.AvailableBytes(context.MemoryLimit()));
  const auto query = [&] {
    if constexpr (kDistributedPSAHierarchy) {
      std::array<GlobalArraySpec<1>, layout.kBlocks> specs;
      TensorMemoryPlan<T, layout.kBlocks> memory;
      std::size_t metadata = 0;
      for (std::size_t b = 0; b < specs.size(); ++b) {
        specs[b] = Inner::CompactSpec(context, layout.compact_counts[b]);
        const auto required = GlobalArray<T, 1>::Query(context, specs[b]);
        memory.Add(std::array{required.elements}, required.alignment);
        metadata = ArraySizeAdd(metadata, required.metadata_bytes);
      }
      return std::pair{std::pair{memory, specs},
                       ArraySizeAdd(memory.Bytes(), metadata)};
    } else if constexpr (kRestrictedOpenShell) {
      return std::pair{0, 0UZ};
    } else if constexpr (kDistributedHierarchy) {
      const auto [occupied, virtuals] = layout.ActiveShape();
      const auto width = CCSDMOTileWidth(occupied);
      const auto distributed =
          Inner::QueryState(context, occupied, virtuals, {width, width});
      return std::pair{distributed, distributed.Bytes()};
    } else if constexpr (kUnrestricted) {
      typename Inner::StateLayout distributed(context, no, nv);
      return std::pair{distributed, distributed.Bytes()};
    } else {
      const auto width =
          CCSDMOTileWidth(no[0], std::same_as<W, RhfWaveFunction>);
      const auto o =
          no[0] && nv[0] ? std::min(no[0], width) : std::max(1UZ, no[0]);
      const auto v =
          no[0] && nv[0] ? std::min(nv[0], width) : std::max(1UZ, nv[0]);
      const GlobalArraySpec<2> singles_spec{layout.shape[0], {o, v}};
      const GlobalArraySpec<4> doubles_spec{{no[0], no[0], nv[0], nv[0]},
                                            {o, o, v, v}};
      const auto t1 = GlobalArray<T, 2>::Query(context, singles_spec);
      const auto t2 = GlobalArray<T, 4>::Query(context, doubles_spec);
      TensorMemoryPlan<T, 2> memory;
      memory.Add(std::array{t1.elements}, t1.alignment);
      memory.Add(std::array{t2.elements}, t2.alignment);
      const auto bytes = ArraySizeAdd(
          memory.Bytes(), ArraySizeAdd(t1.metadata_bytes, t2.metadata_bytes));
      return std::pair{std::tuple{memory, singles_spec, doubles_spec}, bytes};
    }
  };
  std::optional<decltype(query())> layouts;
  std::optional<BudgetAllocator<>::Reservation> retained;
  std::size_t coefficient_count = 0;
  context.Validate([&] {
    layouts.emplace(query());
    coefficient_count = ArrayMultiply(c, layout.kChannels);
    const auto bytes = ArraySizeAdd(
        target ? 0 : ArrayMultiply(2, layouts->second),
        ArrayMultiply(ArraySizeAdd(coefficient_count, ArrayMultiply(2, x)),
                      sizeof(T)));
    std::size_t spin_bytes = 0;
    if constexpr (kDistributedHierarchy && kUnrestricted) {
      spin_bytes = ArraySizeAdd(layouts->first.no, layouts->first.nv);
    }
    auto hold = budget.ReserveBytes(ArraySizeAdd(bytes, spin_bytes));
    ArrayRequire(bool(hold), ArrayErrorCode::kWorkspace);
    retained.emplace(std::move(hold).Value());
  });
  std::array<std::uint64_t, 4> local{};
  WithDistributedCCSDCheckpointIO<T>(
      context, budget,
      [&](Allocator a, std::size_t bytes) {
        CheckpointReader reader(context, a, path, specs, policy, generation);
        try {
          {
            IOPlan<std::uint64_t, 1> io(context, a, bytes);
            const auto words = std::span(header).first(
                context.Rank() == 0 ? header.size() : 0);
            reader.ReadBlockInto(
                "oo_header", {},
                NDArray<std::uint64_t, 1>(words, {words.size()}), io);
          }
          context.Broadcast(std::span(header), 0);
          context.Require(std::ranges::equal(
                              std::span(header).first(index(Key::kStatus)),
                              std::span(expected).first(index(Key::kStatus))),
                          ArrayErrorCode::kLayout);
          context.Validate([&] {
            result.coefficients_ = GtoAllocate<T>(allocator, coefficient_count);
            result.point_ = GtoAllocate<T>(allocator, x);
            result.gradient_ = GtoAllocate<T>(allocator, x);
          });
          if constexpr (kDistributedPSAHierarchy) {
            result.state_.emplace(Inner{});
            auto& state = *result.state_;
            state.owner_ = molecule.ResourceOwner();
            if (!target) {
              const auto& [memory, specs] = layouts->first;
              context.Validate([&] {
                for (auto* buffer : {&state.state_, &state.left_}) {
                  auto allocated = memory.Allocate(allocator);
                  ArrayRequire(bool(allocated), ArrayErrorCode::kWorkspace);
                  *buffer = std::move(allocated).Value();
                }
              });
              for (std::size_t b = 0; b < specs.size(); ++b) {
                state.blocks_[b].emplace(context, allocator, specs[b],
                                         memory.Bind(state.state_.Span(), b));
                state.left_blocks_[b].emplace(
                    context, allocator, specs[b],
                    memory.Bind(state.left_.Span(), b));
              }
              state.local_bytes_ = ArrayMultiply(2, layouts->second);
            }
          } else if constexpr (kUnrestricted && !kDistributedHierarchy) {
            result.state_.emplace(Inner(scf));
            auto& state = *result.state_;
            state.right_.Allocate(
                context, allocator, layouts->first,
                molecule.AvailableBytes(context.MemoryLimit()));
            state.left_.emplace().Allocate(
                context, allocator, layouts->first,
                molecule.AvailableBytes(context.MemoryLimit()));
          } else if constexpr (kDistributedHierarchy) {
            result.state_.emplace(Inner{});
            auto& state = *result.state_;
            state.owner_ = molecule.ResourceOwner();
            if constexpr (kUnrestricted) {
              context.Validate([&] {
                const auto [occupied, virtuals] = layout.ActiveShape();
                state.spin_labels_ = GtoAllocate<std::uint8_t>(
                    allocator, ArraySizeAdd(occupied, virtuals));
                auto labels = state.spin_labels_.Span();
                std::ranges::fill(labels, std::uint8_t{0});
                std::ranges::fill(labels.subspan(no[0], no[1]),
                                  std::uint8_t{1});
                std::ranges::fill(labels.subspan(occupied + nv[0], nv[1]),
                                  std::uint8_t{1});
              });
            }
            if (!target) {
              Inner::AllocateBank(
                  context, allocator, layouts->first,
                  molecule.AvailableBytes(context.MemoryLimit()), state.state_,
                  state.blocks_);
              Inner::AllocateBank(
                  context, allocator, layouts->first,
                  molecule.AvailableBytes(context.MemoryLimit()), state.left_,
                  state.left_blocks_);
              state.left_ready_ = true;
            }
          } else if constexpr (!kRestrictedOpenShell) {
            const auto& [memory, singles_spec, doubles_spec] = layouts->first;
            Buffer<T> amplitudes;
            context.Validate(
                [&] { amplitudes = Inner::Allocate(memory, allocator); });
            result.state_.emplace(Inner(context, allocator, singles_spec,
                                        doubles_spec, memory,
                                        std::move(amplitudes)));
            auto& state = *result.state_;
            state.owner_ = molecule.ResourceOwner();
            state.PrepareLeft(allocator,
                              molecule.AvailableBytes(context.MemoryLimit()));
            std::ranges::fill(state.left_->values.Span(), T{});
          }
          {
            IOPlan<T, 2> io(context, a, bytes);
            layout.Dense([&](auto name, OOCCSDCheckpointMatrix kind,
                             std::size_t spin, auto dims) {
              auto& buffer = kind == OOCCSDCheckpointMatrix::kCoefficients
                                 ? result.coefficients_
                             : kind == OOCCSDCheckpointMatrix::kCoordinates
                                 ? result.point_
                                 : result.gradient_;
              const auto data = kind == OOCCSDCheckpointMatrix::kCoefficients
                                    ? buffer.Span().subspan(spin * c, c)
                                    : buffer.Span().subspan(
                                          spin ? counts[0] : 0, counts[spin]);
              const NDArray<T, 2> view = context.Rank() == 0
                                             ? NDArray<T, 2>(data, dims)
                                             : NDArray<T, 2>({}, {0, 0});
              reader.ReadBlockInto(name, {}, view, io);
              context.Broadcast(data, 0);
            });
          }
          if constexpr (kDistributedPSAHierarchy) {
            if (target) {
              auto& state = *result.state_;
              typename Inner::ParkedRoot root{target->files, target->id,
                                              target->read_bytes,
                                              layout.compact_counts};
              context.Validate([&] {
                for (std::size_t b = 0; b < root.shapes.size(); ++b) {
                  root.offsets[b + 1] = ArraySizeAdd(
                      root.offsets[b], layouts->first.first.counts[b]);
                }
              });
              Inner::WithCheckpointRootTiles(
                  context, budget, root.shapes, bytes,
                  [&](const auto& models, std::span<T> tile,
                      std::size_t shared_io, std::size_t root_io) {
                    state.template WriteParkedRoot<true>(
                        root, a, root_io, *target->written_bytes,
                        [&](const auto& store) {
                          TransferOOCCSDCheckpointAmplitudes<T>(
                              context, a, shared_io, layout,
                              [&]<std::size_t>(auto& io, auto name, bool left,
                                               std::size_t b,
                                               std::size_t slot) {
                                const auto view = models[b]->Handle();
                                const auto& d = view.Descriptor();
                                std::size_t offset = 0;
                                reader.ReadTilesInto(
                                    name, view, tile, io,
                                    [&](std::size_t id, auto values) {
                                      HashDistributedPSATile(
                                          local, slot, d.Shape()[0],
                                          d.TileOrigin(id)[0],
                                          values.Storage());
                                      store(left, b, offset, values.Storage());
                                      offset += values.Size();
                                    });
                              });
                        });
                  });
            }
          } else if constexpr (kDistributedHierarchy) {
            if (target) {
              auto& state = *result.state_;
              const auto& root = layouts->first;
              Inner::WithCheckpointRootTiles(
                  context, budget, root, bytes,
                  [&](const auto& models, std::span<T> tile,
                      std::size_t shared_io, std::size_t root_io) {
                    state.template WriteParkedRoot<true>(
                        *target, *state.owner_, root, a, root_io,
                        [&](const auto& store) {
                          TransferOOCCSDCheckpointAmplitudes<T>(
                              context, a, shared_io, layout,
                              [&]<std::size_t rank>(auto& io, auto name,
                                                    bool left, std::size_t,
                                                    std::size_t slot) {
                                constexpr auto b = rank / 2 - 1;
                                const auto view = std::get<b>(models)->Handle();
                                const auto& d = view.Descriptor();
                                auto offset = root.memory.offsets[b];
                                reader.ReadTilesInto(
                                    name, view, tile, io,
                                    [&](std::size_t id, auto values) {
                                      HashDistributedCCSDTile(local, slot, d,
                                                              id, values);
                                      store(left, offset, values.Storage());
                                      offset += values.Size();
                                    });
                              });
                        });
                  });
            }
          }
          if (!target) {
            TransferOOCCSDCheckpointAmplitudes<T>(
                context, a, bytes, layout,
                [&]<std::size_t rank>(auto& io, auto name, bool left,
                                      std::size_t block, std::size_t) {
                  reader.ReadArrayInto(
                      name,
                      CheckpointAmplitude<rank>(*result.state_, left, block),
                      io);
                });
          }
        } catch (...) {
          reader.Close();
          throw;
        }
        reader.Close();
      },
      specs.size());
  const auto value = [&](Key key) {
    return std::bit_cast<double>(header[index(key)]);
  };
  auto& cc = result.state_->report_;
  cc.occupied = ArraySizeAdd(no[0], no[1]);
  cc.virtuals = ArraySizeAdd(nv[0], nv[1]);
  if constexpr (kUnrestricted) {
    cc.spin_occupied = no;
    cc.spin_virtuals = nv;
  } else if constexpr (kRestrictedOpenShell || kDistributedPSAHierarchy) {
    const auto [d, o, v] = layout.domains;
    cc.spin_occupied[layout.majority] = d + o;
    cc.spin_occupied[1 - layout.majority] = d;
    cc.spin_virtuals[layout.majority] = v;
    cc.spin_virtuals[1 - layout.majority] = o + v;
    cc.occupied = ArraySizeAdd(cc.spin_occupied[0], cc.spin_occupied[1]);
    cc.virtuals = ArraySizeAdd(cc.spin_virtuals[0], cc.spin_virtuals[1]);
  }
  cc.frozen_core = frozen_core_;
  cc.reference_energy = value(Key::kReferenceEnergy);
  cc.correlation_energy = value(Key::kCorrelationReal);
  cc.imaginary_energy = value(Key::kCorrelationImaginary);
  cc.residual_norm = value(Key::kPrimalResidual);
  cc.status = SolverStatus::kConverged;
  cc.converged = true;
  auto& report = result.report_;
  context.Validate([&] {
    ArrayRequire(
        header[index(Key::kStatus)] <=
                std::to_underlying(SolverStatus::kUserStop) &&
            header[index(Key::kIterations)] < header[index(Key::kEvaluations)],
        ArrayErrorCode::kLayout);
    for (std::size_t k = index(Key::kInitialEnergy); k < index(Key::kPayload);
         ++k) {
      ArrayRequire(std::isfinite(std::bit_cast<double>(header[k])),
                   ArrayErrorCode::kNumeric);
    }
  });
  report.status = as<SolverStatus>(header[index(Key::kStatus)]);
  report.iterations = header[index(Key::kIterations)];
  report.evaluations = header[index(Key::kEvaluations)];
  report.frozen_core = frozen_core_;
  report.coordinates = counts;
  report.initial_energy = value(Key::kInitialEnergy);
  report.reference_energy = cc.reference_energy;
  report.total_energy = cc.reference_energy + cc.correlation_energy;
  report.imaginary_energy = cc.imaginary_energy;
  report.gradient_norm = value(Key::kGradientNorm);
  report.primal_residual = cc.residual_norm;
  report.adjoint_residual = value(Key::kAdjointResidual);
  report.primal_status = report.adjoint_status = SolverStatus::kConverged;
  if constexpr (kDistributedPSAHierarchy) {
    auto& left = result.state_->left_report_.emplace();
    left.status = SolverStatus::kConverged;
    left.Verify(report.adjoint_residual);
    left.output_valid = true;
  }
  report.result_bytes = ArraySizeAdd(
      result.state_->LocalBytes(),
      ArraySizeAdd(
          result.coefficients_.Bytes(),
          ArraySizeAdd(result.point_.Bytes(), result.gradient_.Bytes())));
  report.resident_allocation_bytes =
      ArraySizeAdd(report.result_bytes, budget.Stats().peak_bytes);
  report.external_payload_bytes = DistributedCCSDCheckpointCacheBytes();
  report.output_valid = true;
  const auto access = [&]<std::size_t rank>(bool left, std::size_t block) {
    return CheckpointAmplitude<rank>(std::as_const(*result.state_), left,
                                     block);
  };
  const auto digest = [&] {
    if constexpr (kDistributedHierarchy) {
      if (target) {
        report.external_payload_bytes =
            ArraySizeAdd(report.external_payload_bytes, Inner::kRootCacheBytes);
        return OOCCSDCheckpointDigest(
            context, header,
            OOCCSDCheckpointDenseDigest(context, result, layout), local);
      }
    }
    return OOCCSDCheckpointDigest(context, header, result, layout, access);
  }();
  context.Require(std::ranges::equal(digest, std::span(header).last(4)),
                  ArrayErrorCode::kLayout);
  return result;
}

template <class Reference, CCSinglesPolicy singles, class Work>
auto OOCCSDMethod<Reference, singles, Work>::RunFromCheckpoint(
    ExecutionContext& context, std::string_view path, std::uint64_t generation,
    ScratchSession* scratch) const -> DistributedCheckpointResult
  requires(kDistributed || kDistributedHierarchy)
{
  auto seed = LoadCheckpoint(context, path, generation);
  return RunCollective(context, scratch, {}, &seed);
}
#endif

}  // namespace autoqc

#endif  // AUTOQC_CC_DISTRIBUTED_ORBITAL_HPP
