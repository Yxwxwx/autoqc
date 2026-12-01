#ifndef AUTOQC_MP_DISTRIBUTED_HPP
#define AUTOQC_MP_DISTRIBUTED_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "ao2mo/storage.hpp"
#include "mp/mp.hpp"
#include "utils/cast.hpp"
#include "utils/ga.hpp"
#include "utils/scratch.hpp"

namespace autoqc {

static constexpr GlobalArraySpec<2> RestrictedMP2AmplitudeLayout(
    std::size_t no, std::size_t nv) {
  const auto pairs = ArrayMultiply(no, nv);
  // Balance complete occupied groups; virtual exchange stays owner-local.
  return {.shape = {pairs, pairs},
          .tile_shape = {std::max(1UZ, nv), std::max(1UZ, pairs)}};
}

template <LapackScalar T>
class DistributedMP2Result {
 public:
  DistributedMP2Result(const DistributedMP2Result&) = delete;
  DistributedMP2Result& operator=(const DistributedMP2Result&) = delete;
  DistributedMP2Result(DistributedMP2Result&&) = default;
  DistributedMP2Result& operator=(DistributedMP2Result&&) = delete;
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

  // Matrix of composite (i,a) and (j,b) indices with complete a rows per i.
  GlobalArrayView<const T, 2> Amplitudes() const& {
    return amplitudes_.Handle();
  }
  GlobalArrayView<const T, 2> Amplitudes() const&& = delete;
  const SCFResult<T>& Reference() const& {
    return reference_;
  }
  const SCFResult<T>& Reference() const&& = delete;

 private:
  template <class>
  friend class RestrictedMP2Method;
  DistributedMP2Result(SCFResult<T> reference, GlobalArray<T, 2> amplitudes,
                       MP2Report report, double coulomb_scale)
      : reference_(std::move(reference)),
        amplitudes_(std::move(amplitudes)),
        report_(report),
        coulomb_scale_(coulomb_scale) {}

  SCFResult<T> reference_;
  GlobalArray<T, 2> amplitudes_;
  MP2Report report_;
  double coulomb_scale_;
};

template <class Reference>
DistributedMP2Result<typename RestrictedMP2Method<Reference>::T>
RestrictedMP2Method<Reference>::Run(ExecutionContext& context) const {
  return RunDistributed(context, nullptr);
}

#if defined(AUTOQC_USE_HDF5)
template <class Reference>
DistributedMP2Result<typename RestrictedMP2Method<Reference>::T>
RestrictedMP2Method<Reference>::Run(ScratchSession& scratch) const {
  return RunDistributed(scratch.Context(), &scratch);
}
#endif

template <class Reference>
template <class Differentiate>
DistributedMP2Result<typename RestrictedMP2Method<Reference>::T>
RestrictedMP2Method<Reference>::RunDistributed(
    ExecutionContext& context, ScratchSession* scratch,
    Differentiate* differentiate) const {
  constexpr bool gradient = !std::same_as<Differentiate, std::nullptr_t>;
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto owner = molecule.ResourceOwner();
  const auto frame = scf.Frame();
  const auto rank = scf.Report().rank;
  const auto coefficient = scf.Coefficients();
  const auto eps = scf.Energies();
  const auto process = AcquireDefaultResources();
  const auto context_room = [&] {
    const auto used = process->Limit() - process->AvailableBytes();
    return context.MemoryLimit() - std::min(context.MemoryLimit(), used);
  };
  const EinsumExecutionPolicy execution{
      execution_.max_threads,
      execution_.mode == ExecutionMode::kSerial      ? EinsumThreading::kSerial
      : execution_.mode == ExecutionMode::kInnerBlas ? EinsumThreading::kGemm
                                                     : EinsumThreading::kAuto,
      execution_.blas};
  double scale = 0.;
  context.Validate([&] {
    reference_.Validate();
    ArrayRequire(bool(owner), ArrayErrorCode::kWorkspace);
    ArrayRequire(
        scf.Channels() == 1 &&
            frame == MakeAOFrame(molecule.View(), AoRepresentation::kSpherical),
        ArrayErrorCode::kLayout);
    ArrayRequire(execution.max_threads <= context.ThreadLimit(),
                 ArrayErrorCode::kThread);
    ArrayRequire(!scratch || scratch->Scope() == StorageScope::kRankLocal,
                 ArrayErrorCode::kLayout);
    scale = reference_.HamiltonianModel().CoulombScale();
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
  });
  context.MatchWords(std::array<std::uint64_t, 4>{
      as<std::uint64_t>(backend_), frozen_core_,
      std::uint64_t(bool(scratch)) | (std::uint64_t(gradient) << 1),
      std::bit_cast<std::uint64_t>(scale)});
  if constexpr (gradient) {
    std::get<0> (*differentiate)();
  }
  BudgetAllocator phase(molecule.GetAllocator(),
                        std::min(owner->AvailableBytes(), context_room()));
  const auto available = [&] {
    return std::min(
        {phase.AvailableBytes(), owner->AvailableBytes(), context_room()});
  };
  const auto allocator = phase.GetAllocator();
  MP2Report report;
  report.reference_energy = scf.Report().energy;
  report.frozen_core = frozen_core_;
  Buffer<std::size_t> columns;
  const NDArray<const T, 2> c(
      coefficient.Storage(), {frame.dimension, rank},
      {coefficient.strides()[0], coefficient.strides()[1]},
      coefficient.Origin(), coefficient.IsConjugated());
  AO2MODataVersion revision{scf.Identity(), 1};
  context.Validate([&] {
    ValidateCanonicalCorrelatedOrbitals(scf, allocator, available(), execution);
    columns = GtoAllocate<std::size_t>(allocator, rank);
    const auto [no, nv] = SelectRestrictedCorrelatedColumns(
        scf.Occupations(), frozen_core_, columns.Span());
    report.occupied = no;
    report.virtuals = nv;
    if (context.Size() > 1) {
      // Reference identity alone does not fix the numerical orbital gauge.
      BasisHash hash;
      for (const auto word : revision.identity) {
        hash.Byte(word);
      }
      hash.Word(std::bit_cast<std::uint64_t>(report.reference_energy));
      for (const auto column : columns.Span().first(ArraySizeAdd(no, nv))) {
        hash.Word(column);
        hash.Word(std::bit_cast<std::uint64_t>(eps[column]));
        for (std::size_t i = 0; i < frame.dimension; ++i) {
          const auto value = c.At({i, column});
          hash.Word(std::bit_cast<std::uint64_t>(std::real(value)));
          if constexpr (!std::same_as<T, double>) {
            hash.Word(std::bit_cast<std::uint64_t>(std::imag(value)));
          }
        }
      }
      revision.identity = hash.Finish();
    }
  });
  const auto [no, nv] = std::pair{report.occupied, report.virtuals};
  std::array<std::uint64_t, 32> identity{};
  std::ranges::copy(revision.identity, identity.begin());
  context.MatchWords(identity);
  context.MatchWords(std::array<std::uint64_t, 2>{no, nv});
  const std::span<const std::size_t> occupied = columns.Span().first(no),
                                     virtuals = columns.Span().subspan(no, nv);
  const auto pairs = ArrayMultiply(no, nv);
  const auto output = RestrictedMP2AmplitudeLayout(no, nv);
  std::size_t result_bytes = 0;
  std::optional<BudgetAllocator<>::Reservation> result_reservation;
  context.Validate([&] {
    result_bytes = GlobalArray<T, 2>::Query(context, output).TotalBytes();
    ArrayRequire(result_bytes <= available(), ArrayErrorCode::kWorkspace);
    auto reserved = phase.ReserveBytes(result_bytes);
    ArrayRequire(bool(reserved), ArrayErrorCode::kWorkspace);
    result_reservation.emplace(std::move(reserved).Value());
  });
  GlobalArray<T, 2> amplitudes(context, molecule.GetAllocator(), output,
                               result_bytes);
  T energy{};
  double residual = 0.;
  if (pairs) {
    const std::array requests{
        GeneralAO2MO(AO2MOSelection<T>{frame, revision, c, occupied},
                     AO2MOSelection<T>{frame, revision, c, virtuals},
                     AO2MOSelection<T>{frame, revision, c, occupied},
                     AO2MOSelection<T>{frame, revision, c, virtuals})};
    using Work = AO2MOGtoOutcoreWorkspace<T>;
    std::optional<GtoPlan> plan;
    Buffer<T> integral;
    const auto ao_pairs = PairCount(frame.dimension, PairKind::kSymmetric);
    const auto producers =
        context.Size() == 1 ? 1UZ : std::max(4UZ, std::size_t(context.Size()));
    // Avoid splitting large ket shells into narrow producer windows.
    const auto ao_panel =
        std::min(256UZ, ao_pairs / producers + (ao_pairs % producers != 0));
    AO2MOGtoOutcoreOptions options{.ao_panel = ao_panel,
                                   .row_tile = nv,
                                   .allow_spill = false,
                                   .fixed_row_tile = true};
    std::size_t needed_half = 0;
    bool can_fit = false;
    const auto derivative_bytes = [&](const typename Work::Layout& layout) {
      if constexpr (gradient) {
        return std::get<1>(*differentiate)(layout);
      }
      return 0UZ;
    };
    context.Validate([&] {
      auto source =
          GtoRequest(backend_, GtoOperator::kCoulomb, frame.representation);
      source.memory_mode = GtoMemoryMode::kAllowExternal;
      plan.emplace(source, molecule.View(), GtoSymmetry::kS1, allocator,
                   available());
      integral = GtoAllocate<T>(allocator, amplitudes.LocalTileCount()
                                               ? ArrayMultiply(nv, pairs)
                                               : 0);
      const auto layout =
          Work::Query(context, *plan, molecule.View(), requests, options);
      needed_half =
          ArrayProduct(std::array{layout.local_rows, layout.pairs, sizeof(T)});
      can_fit =
          ArraySizeAdd(ArraySizeAdd(needed_half, derivative_bytes(layout)),
                       ArraySizeAdd(layout.controlled_bytes,
                                    layout.external_bytes)) <= available();
    });
    options.allow_spill = scratch && context.MaxCount(!can_fit) != 0;
    options.require_half_cache = gradient && options.allow_spill;
    // HDF5 stores its path through the session allocator. Leave that
    // capacity available for the actual allocation during the file phases.
    const auto path_bytes = options.allow_spill ? sizeof(ScratchPath) : 0UZ;
    std::size_t limit = 0;
    std::optional<decltype(owner->ReserveExternalBytes(0))> external;
    context.Validate([&] {
      const auto layout =
          Work::Query(context, *plan, molecule.View(), requests, options);
      const auto preflight = ArraySizeAdd(sizeof(Work), layout.external_bytes);
      report.external_payload_bytes = layout.external_bytes;
      report.unbounded_external |= layout.unbounded_external;
      limit = available();
      ArrayRequire(limit >= ArraySizeAdd(preflight, path_bytes),
                   ArrayErrorCode::kWorkspace);
      limit -= path_bytes;
      external.emplace(owner->ReserveExternalBytes(preflight));
    });
    const auto extra = [&](const typename Work::Layout& layout) {
      return ArraySizeAdd(options.allow_spill ? 0UZ : needed_half,
                          derivative_bytes(layout));
    };
    Work transform(context, *plan, molecule.View(), requests, allocator, limit,
                   options, extra, 0, execution);
    const auto& layout = transform.Memory();
    Buffer<T> half_memory;
    context.Validate([&] {
      const auto row_bytes = ArrayMultiply(layout.pairs, sizeof(T));
      const auto room = available();
      const auto fixed_bytes =
          ArraySizeAdd(derivative_bytes(layout), path_bytes);
      ArrayRequire(room >= fixed_bytes, ArrayErrorCode::kWorkspace);
      const auto kept =
          std::min(layout.local_rows, (room - fixed_bytes) / row_bytes);
      ArrayRequire(options.allow_spill || kept == layout.local_rows,
                   ArrayErrorCode::kWorkspace);
      half_memory =
          GtoAllocate<T>(allocator, ArrayMultiply(kept, layout.pairs));
      report.integral_resident_bytes = half_memory.Bytes();
      report.integral_spill_bytes =
          ArrayMultiply(layout.local_rows - kept, row_bytes);
    });
#if defined(AUTOQC_USE_HDF5)
    const bool spills =
        options.allow_spill && context.MaxCount(report.integral_spill_bytes);
    ScratchFileId file;
    if (spills) {
      file = scratch->Register("rmp2_half");
    }
#endif
    std::size_t completed = 0;
    const auto execute = [&](auto&& pullback) {
      const auto publish = [&](std::size_t row, std::size_t j, std::size_t b,
                               NDArray<const T, 3> block, auto... half_tile) {
        const auto i = row / nv;
        const auto first_a = row % nv;
        const NDArray<T, 3> panel(integral.Span(), {nv, no, nv});
        auto target =
            panel
                .SliceAxis(
                    0, NDArraySlice::Range(first_a, first_a + block.shape()[0]))
                .SliceAxis(1, NDArraySlice::Range(j, j + block.shape()[1]))
                .SliceAxis(2, NDArraySlice::Range(b, b + block.shape()[2]));
        CopyInto(block, target, T(scale));
        if (first_a + block.shape()[0] != nv || j + block.shape()[1] != no ||
            b + block.shape()[2] != nv) {
          return;
        }
        const auto tile = amplitudes.Handle().WriteLocalTile(i);
        const auto t = tile.View()
                           .template Reshape<4>({1, nv, no, nv})
                           .TransposeView({0, 2, 1, 3});
        const NDArray<const T, 4> g(integral.Span(), {1, nv, no, nv});
        residual = std::hypot(residual, RestrictedMP2PanelAmplitudesInto(
                                            g, t, occupied.subspan(i, 1),
                                            occupied, virtuals, eps));
        const auto amplitudes_const = t.AsConst();
        const auto inputs =
            std::array{g.AsDynamic(), amplitudes_const.AsDynamic()};
        std::array<T, 1> value{};
        const NDArray<T, 0> scalar(value, {});
        RestrictedMP2OwnerEnergyInto(inputs, scalar.AsDynamic());
        energy += value[0];
        if constexpr (gradient) {
          pullback(i, g, amplitudes_const, half_tile...);
        }
        ++completed;
      };
      bool complete = false;
#if defined(AUTOQC_USE_HDF5)
      if (spills) {
        complete = transform
                       .template Execute<gradient>(*scratch, file, 1, publish,
                                                   nullptr, half_memory.Span())
                       .complete;
      } else
#endif
      {
        complete = transform
                       .template ExecuteResident<gradient>(1, publish,
                                                           half_memory.Span())
                       .complete;
      }
      context.Require(complete && completed == amplitudes.LocalTileCount(),
                      ArrayErrorCode::kLayout);
    };
    if constexpr (gradient) {
      const auto relay = [&](auto&& consume) {
#if defined(AUTOQC_USE_HDF5)
        if (spills) {
          return transform.RelayReplacedHalfInto(*scratch, file, 1, 2,
                                                 half_memory.Span(), consume);
        }
#endif
        return transform.RelayReplacedHalfInto(2, half_memory.Span(), consume);
      };
      std::get<2> (*differentiate)(execute, relay, transform, requests[0], eps,
                                   scale, execution, allocator, available());
    } else {
      execute(nullptr);
    }
#if defined(AUTOQC_USE_HDF5)
    if (spills) {
      const auto& io = transform.IO().Stats();
      report.integral_io_written_bytes = io.written_bytes;
      report.integral_io_read_bytes = io.read_bytes;
      report.integral_io_seconds = io.io_seconds;
      scratch->Remove(file);
    }
#endif
  }
  energy = context.Sum(energy);
  ArrayRequire(std::isfinite(std::real(energy)) &&
                   std::abs(std::imag(energy)) <=
                       1e-10 * (1 + std::abs(std::real(energy))),
               ArrayErrorCode::kNumeric);
  report.correlation_energy = std::real(energy);
  report.imaginary_energy = std::imag(energy);
  const auto residual_scale = context.Max(residual);
  if (residual_scale > 0.) {
    const auto ratio = residual / residual_scale;
    report.residual_norm =
        residual_scale * std::sqrt(context.Sum(ratio * ratio));
  }
  report.converged =
      report.residual_norm <= 1e-10 * (1 + std::abs(report.correlation_energy));
  report.controlled_peak_upper_bound_bytes =
      ArraySizeAdd(phase.Stats().peak_bytes, result_bytes);
  return DistributedMP2Result<T>(scf, std::move(amplitudes), report, scale);
}

static inline GlobalArraySpec<4> SpinMP2AmplitudeLayout(const MP2Report& report,
                                                        std::size_t block) {
  const auto left = block == 2 ? 1UZ : 0UZ, right = block ? 1UZ : 0UZ;
  const auto no = report.spin_occupied[left], nj = report.spin_occupied[right];
  const auto nv = report.spin_virtuals[left], nb = report.spin_virtuals[right];
  return {.shape = {no, nj, nv, nb},
          .tile_shape = {1UZ, std::max(1UZ, nj), std::max(1UZ, nv),
                         std::max(1UZ, nb)}};
}

// Doubles tiles hold complete (j,a,b) panels for one occupied orbital i.
template <class W, LapackScalar T>
class DistributedSpinMP2Result {
 public:
  const SCFResult<T>& Reference() const& {
    return reference_;
  }
  const SCFResult<T>& Reference() const&& = delete;
  double TotalEnergy() const {
    return report_.reference_energy + report_.correlation_energy;
  }
  double CorrelationEnergy() const {
    return report_.correlation_energy;
  }
  bool Converged() const {
    return report_.converged;
  }
  const MP2Report& Report() const& {
    return report_;
  }
  const MP2Report& Report() const&& = delete;
  GlobalArrayView<const T, 4> Amplitudes() const&
    requires std::same_as<W, GhfWaveFunction>
  {
    return blocks_[0]->Handle();
  }
  GlobalArrayView<const T, 4> Amplitudes() const&& = delete;
  GlobalArrayView<const T, 4> AmplitudesAA() const&
    requires(!std::same_as<W, GhfWaveFunction>)
  {
    return blocks_[0]->Handle();
  }
  GlobalArrayView<const T, 4> AmplitudesAA() const&& = delete;
  GlobalArrayView<const T, 4> AmplitudesAB() const&
    requires(!std::same_as<W, GhfWaveFunction>)
  {
    return blocks_[1]->Handle();
  }
  GlobalArrayView<const T, 4> AmplitudesAB() const&& = delete;
  GlobalArrayView<const T, 4> AmplitudesBB() const&
    requires(!std::same_as<W, GhfWaveFunction>)
  {
    return blocks_[2]->Handle();
  }
  GlobalArrayView<const T, 4> AmplitudesBB() const&& = delete;
  NDArray<const T, 2> Singles(std::size_t spin) const&
    requires std::same_as<W, RohfWaveFunction>
  {
    ArrayRequire(spin < 2, ArrayErrorCode::kBounds);
    const auto& memory = reference_data_.memory;
    return {reference_data_.values.Span().subspan(memory.offsets[4 + spin],
                                                  memory.counts[4 + spin]),
            {report_.spin_occupied[spin], report_.spin_virtuals[spin]}};
  }
  NDArray<const T, 2> Singles(std::size_t) const&& = delete;

 private:
  template <class>
  friend class SpinMP2Method;
  explicit DistributedSpinMP2Result(SCFResult<T> reference)
      : reference_(std::move(reference)) {}
  SCFResult<T> reference_;
  typename SpinMP2Result<W, T>::ReferenceData reference_data_;
  std::array<std::optional<GlobalArray<T, 4>>, SpinMP2Result<W, T>::kBlocks>
      blocks_;
  MP2Report report_;
  double coulomb_scale_ = 1.;
};

template <class Reference>
DistributedSpinMP2Result<typename SpinMP2Method<Reference>::W,
                         typename SpinMP2Method<Reference>::T>
SpinMP2Method<Reference>::Run(ExecutionContext& context) const {
  return RunDistributed(context, nullptr);
}

#if defined(AUTOQC_USE_HDF5)
template <class Reference>
DistributedSpinMP2Result<typename SpinMP2Method<Reference>::W,
                         typename SpinMP2Method<Reference>::T>
SpinMP2Method<Reference>::Run(ScratchSession& scratch) const {
  return RunDistributed(scratch.Context(), &scratch);
}
#endif

template <class Reference>
template <class Differentiate>
DistributedSpinMP2Result<typename SpinMP2Method<Reference>::W,
                         typename SpinMP2Method<Reference>::T>
SpinMP2Method<Reference>::RunDistributed(ExecutionContext& context,
                                         ScratchSession* scratch,
                                         Differentiate* differentiate) const {
  constexpr bool gradient = !std::same_as<Differentiate, std::nullptr_t>;
  constexpr bool general = std::same_as<W, GhfWaveFunction>;
  constexpr auto components = general ? 2UZ : 1UZ;
  using Transform = AO2MOGtoOutcoreWorkspace<T, components>;
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto owner = molecule.ResourceOwner();
  const auto process = AcquireDefaultResources();
  const auto context_room = [&] {
    const auto used = process->Limit() - process->AvailableBytes();
    return context.MemoryLimit() - std::min(context.MemoryLimit(), used);
  };
  const auto frame = MakeAOFrame(molecule.View(), AoRepresentation::kSpherical);
  const EinsumExecutionPolicy execution{
      execution_.max_threads,
      execution_.mode == ExecutionMode::kSerial      ? EinsumThreading::kSerial
      : execution_.mode == ExecutionMode::kInnerBlas ? EinsumThreading::kGemm
                                                     : EinsumThreading::kAuto,
      execution_.blas};
  const auto scale = reference_.HamiltonianModel().CoulombScale();
  context.Validate([&] {
    reference_.Validate();
    ArrayRequire(bool(owner), ArrayErrorCode::kWorkspace);
    ArrayRequire(
        scf.Channels() == kChannels &&
            scf.Frame() ==
                (general ? MakeAOFrame(molecule.View(), frame.representation,
                                       AOFrameLayout::kSpinStacked)
                         : frame),
        ArrayErrorCode::kLayout);
    ArrayRequire(execution.max_threads <= context.ThreadLimit(),
                 ArrayErrorCode::kThread);
    ArrayRequire(!scratch || (&scratch->Context() == &context &&
                              scratch->Scope() == StorageScope::kRankLocal),
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
  });
  context.MatchWords(std::array<std::uint64_t, 6>{
      0x5350494e4d5032ULL, general, std::same_as<W, RohfWaveFunction>,
      std::to_underlying(backend_), frozen_core_,
      std::bit_cast<std::uint64_t>(scale)});
  context.MatchWords(
      std::array<std::uint64_t, 2>{scratch != nullptr, gradient});
  const auto allocator = molecule.GetAllocator();
  BudgetAllocator phase(allocator,
                        std::min(owner->AvailableBytes(), context_room()));
  const auto p = phase.GetAllocator();
  const auto available = [&] {
    return std::min(
        {phase.AvailableBytes(), owner->AvailableBytes(), context_room()});
  };
  DistributedSpinMP2Result<W, T> result(scf);
  result.coulomb_scale_ = scale;
  auto& report = result.report_;
  std::optional<Orbitals> orbitals;
  AO2MODataVersion revision{scf.Identity(), 1};
  context.Validate([&] {
    orbitals.emplace(
        PrepareOrbitals(report, frame, phase, allocator, execution, available));
    if (context.Size() == 1) {
      return;
    }
    BasisHash hash;
    for (auto byte : revision.identity) {
      hash.Byte(byte);
    }
    hash.Word(std::bit_cast<std::uint64_t>(report.reference_energy));
    for (std::size_t s = 0; s < kChannels; ++s) {
      for (auto view : {orbitals->eo[s], orbitals->ev[s]}) {
        for (const auto value : view.Storage()) {
          for (const auto word : GlobalArrayScalarWords(value)) {
            hash.Word(word);
          }
        }
      }
    }
    for (const auto& c : orbitals->coefficients) {
      for (std::size_t i = 0; i < c.shape()[0]; ++i) {
        for (std::size_t j = 0; j < c.shape()[1]; ++j) {
          for (const auto word : GlobalArrayScalarWords(c.At({i, j}))) {
            hash.Word(word);
          }
        }
      }
    }
    revision.identity = hash.Finish();
  });
  std::array<std::uint64_t, sizeof(BasisDigest)> words{};
  std::ranges::copy(revision.identity, words.begin());
  context.MatchWords(words);
  context.MatchWords(std::array<std::uint64_t, 4>{
      report.spin_occupied[0], report.spin_occupied[1], report.spin_virtuals[0],
      report.spin_virtuals[1]});
  const auto& data = *orbitals;
  std::array<std::array<std::size_t, 4>, kBlocks> shapes;
  std::array<bool, kBlocks> numeric{};
  std::size_t result_bytes = 0;
  for (std::size_t block = 0; block < kBlocks; ++block) {
    const auto layout = SpinMP2AmplitudeLayout(report, block);
    const auto& shape = shapes[block] = layout.shape;
    numeric[block] = ArrayProduct(shape) > 0 &&
                     (block == 1 || (shape[0] >= 2 && shape[2] >= 2));
    std::size_t bound = 0;
    context.Validate([&] {
      bound = GlobalArray<T, 4>::Query(context, layout).TotalBytes();
      ArrayRequire(bound <= available(), ArrayErrorCode::kWorkspace);
      result_bytes = ArraySizeAdd(result_bytes, bound);
    });
    result.blocks_[block].emplace(context, allocator, layout, bound);
    if (!numeric[block]) {
      Fill(context, result.blocks_[block]->Handle(), T{});
    }
  }
  std::optional<GtoPlan> plan;
  if (std::ranges::any_of(numeric, [](bool value) { return value; })) {
    context.Validate([&] {
      auto source =
          GtoRequest(backend_, GtoOperator::kCoulomb, frame.representation);
      source.memory_mode = GtoMemoryMode::kAllowExternal;
      plan.emplace(source, molecule.View(), GtoSymmetry::kS1, p, available());
    });
  }
  double residual = 0.;
  std::array<T, kBlocks> energies{};
  for (std::size_t block = 0; block < kBlocks; ++block) {
    if (!numeric[block]) {
      continue;
    }
    const auto left = block == 2 ? 1UZ : 0UZ, right = block ? 1UZ : 0UZ;
    const auto nj = shapes[block][1], nv = shapes[block][2],
               nb = shapes[block][3];
    const auto request = [&](std::size_t sigma, std::size_t tau) {
      const auto bind = [&](auto columns, std::size_t spin) {
        return AO2MOSelection<T>{frame, revision, data.coefficients[spin],
                                 columns, spin};
      };
      return GeneralAO2MO(
          bind(data.occupied[left], sigma), bind(data.virtuals[left], sigma),
          bind(data.occupied[right], tau), bind(data.virtuals[right], tau));
    };
    std::array requests{request(left, right)};
    const auto transforms = [&] {
      if constexpr (general) {
        return std::array{requests[0], request(1, 1)};
      } else {
        return requests;
      }
    }();
    const auto output = result.blocks_[block]->Handle();
    Buffer<T> integrals;
    const auto ao_pairs = PairCount(frame.dimension, PairKind::kSymmetric);
    const auto producers =
        context.Size() == 1 ? 1UZ : std::max(4UZ, std::size_t(context.Size()));
    AO2MOGtoOutcoreOptions options{
        .ao_panel = std::min(256UZ, (ao_pairs - 1) / producers + 1),
        .row_tile = nv,
        .cache = {8UZ << 10, 16UZ << 10, 16UZ << 10},
        .allow_spill = false,
        .fixed_row_tile = true};
    context.Validate([&] {
      const auto elements = output.Descriptor().LocalTileCount()
                                ? ArrayProduct(std::array{nv, nj, nb})
                                : 0;
      ArrayRequire(ArrayMultiply(elements, sizeof(T)) <= available(),
                   ArrayErrorCode::kWorkspace);
      integrals = GtoAllocate<T>(p, elements);
    });
    std::optional<decltype(owner->ReserveExternalBytes(0))> external;
    std::optional<Transform> work;
    Buffer<T> half;
    const auto derivative_bytes =
        [&](const typename Transform::Layout& layout) {
          if constexpr (gradient) {
            return Differentiate::WorkspaceBytes(layout);
          }
          return 0UZ;
        };
    const auto prepare = [&](bool may_spill) {
      options.allow_spill = may_spill;
      options.require_half_cache = gradient && may_spill;
      const auto path_bytes = may_spill ? sizeof(ScratchPath) : 0UZ;
      std::size_t limit = 0;
      context.Validate([&] {
        const auto layout = Transform::Query(context, *plan, molecule.View(),
                                             transforms, options);
        const auto estimate =
            ArraySizeAdd(sizeof(Transform), layout.external_bytes);
        limit = available();
        ArrayRequire(ArraySizeAdd(estimate, path_bytes) <= limit,
                     ArrayErrorCode::kWorkspace);
        limit -= path_bytes;
        external.emplace(owner->ReserveExternalBytes(estimate));
      });
      const auto extra = [&](const typename Transform::Layout& layout) {
        return ArraySizeAdd(
            derivative_bytes(layout),
            may_spill ? 0UZ
                      : ArrayProduct(std::array{layout.local_rows, layout.pairs,
                                                sizeof(T)}));
      };
      work.emplace(context, *plan, molecule.View(), transforms, p, limit,
                   options, extra, 0, execution);
      const auto& layout = work->Memory();
      context.Validate([&] {
        const auto row_bytes = ArrayMultiply(layout.pairs, sizeof(T));
        const auto room = available();
        const auto fixed = ArraySizeAdd(path_bytes, derivative_bytes(layout));
        ArrayRequire(fixed <= room, ArrayErrorCode::kWorkspace);
        const auto rows =
            std::min(layout.local_rows, (room - fixed) / row_bytes);
        ArrayRequire(may_spill || rows == layout.local_rows,
                     ArrayErrorCode::kWorkspace);
        half = GtoAllocate<T>(p, ArrayMultiply(rows, layout.pairs));
        report.external_payload_bytes =
            std::max(report.external_payload_bytes, layout.external_bytes);
        report.integral_resident_bytes =
            std::max(report.integral_resident_bytes, half.Bytes());
        report.integral_spill_bytes =
            std::max(report.integral_spill_bytes,
                     ArrayMultiply(layout.local_rows - rows, row_bytes));
      });
    };
    if (scratch) {
      try {
        prepare(false);
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
        work.reset();
        external.reset();
        half = {};
        prepare(true);
      }
    } else {
      prepare(false);
    }
    const auto& layout = work->Memory();
#if defined(AUTOQC_USE_HDF5)
    const auto local_values = ArrayMultiply(layout.local_rows, layout.pairs);
    const bool spills =
        options.allow_spill && context.MaxCount(half.Size() < local_values);
    ScratchFileId file;
    if (spills) {
      file = scratch->Register("spin_mp2_half");
    }
#endif
    const auto forward = [&](auto&& pullback) {
      std::size_t written = 0;
      const auto publish = [&](std::size_t row, std::size_t j, std::size_t b,
                               NDArray<const T, 3> panel, auto... owned_half) {
        const auto i = row / nv, a = row % nv;
        const NDArray<T, 3> g(integrals.Span(), {nv, nj, nb});
        auto target =
            g.SliceAxis(0, NDArraySlice::Range(a, a + panel.shape()[0]))
                .SliceAxis(1, NDArraySlice::Range(j, j + panel.shape()[1]))
                .SliceAxis(2, NDArraySlice::Range(b, b + panel.shape()[2]));
        CopyInto(panel, target, T(scale));
        if (a + panel.shape()[0] != nv || j + panel.shape()[1] != nj ||
            b + panel.shape()[2] != nb) {
          return;
        }
        const bool opposite = block == 1;
        // Each equal-spin (ij||ab) represents four signed copies in the
        // generated full-index energy. The opposite-spin block has weight one.
        const T factor = opposite ? T(1) : T(.25);
        const auto tile = output.WriteLocalTile(i);
        const auto t = tile.View();
        for (std::size_t k = 0; k < nj; ++k) {
          for (std::size_t x = 0; x < nv; ++x) {
            for (std::size_t y = 0; y < nb; ++y) {
              if (!opposite && (i == k || x == y)) {
                t.At({0, k, x, y}) = T{};
                continue;
              }
              const T v = g.At({x, k, y}) - (opposite ? T{} : g.At({y, k, x}));
              const auto gap =
                  std::real(data.ev[left].At({x}) + data.ev[right].At({y}) -
                            data.eo[left].At({i}) - data.eo[right].At({k}));
              ArrayRequire(std::isfinite(gap) && gap != 0,
                           ArrayErrorCode::kNumeric);
              const T numerator = ArrayConjugate(v), value = -numerator / gap;
              ArrayRequire(std::isfinite(std::real(value)) &&
                               std::isfinite(std::imag(value)),
                           ArrayErrorCode::kNumeric);
              t.At({0, k, x, y}) = value;
              energies[block] += factor * v * value;
              residual =
                  std::hypot(residual, std::abs(numerator + gap * value));
            }
          }
        }
        if constexpr (gradient) {
          pullback(i, g.AsConst(), t.AsConst(), owned_half...);
        }
        ++written;
      };
      bool complete = false;
#if defined(AUTOQC_USE_HDF5)
      if (spills) {
        complete = work->template Execute<gradient>(*scratch, file, 1, publish,
                                                    nullptr, half.Span())
                       .complete;
      } else
#endif
      {
        complete =
            work->template ExecuteResident<gradient>(1, publish, half.Span())
                .complete;
      }
      context.Require(
          complete && written == output.Descriptor().LocalTileCount(),
          ArrayErrorCode::kLayout);
    };
    if constexpr (gradient) {
      const auto relay = [&](auto&& consume) {
#if defined(AUTOQC_USE_HDF5)
        if (spills) {
          return work->RelayReplacedHalfInto(*scratch, file, 1, 2, half.Span(),
                                             consume);
        }
#endif
        return work->RelayReplacedHalfInto(2, half.Span(), consume);
      };
      differentiate->Pullback(context, *work, transforms, block, data.eo,
                              data.ev, scale, execution, p, available(),
                              forward, relay);
    } else {
      forward(nullptr);
    }
#if defined(AUTOQC_USE_HDF5)
    if (spills) {
      const auto& io = work->IO().Stats();
      report.integral_io_written_bytes =
          ArraySizeAdd(report.integral_io_written_bytes, io.written_bytes);
      report.integral_io_read_bytes =
          ArraySizeAdd(report.integral_io_read_bytes, io.read_bytes);
      report.integral_io_seconds += io.io_seconds;
      scratch->Remove(file);
    }
#endif
  }
  context.Sum(std::span(energies));
  for (std::size_t i = 0; i < energies.size(); ++i) {
    report.block_correlation_energies[i] = std::real(energies[i]);
    report.correlation_energy += std::real(energies[i]);
    report.imaginary_energy += std::imag(energies[i]);
  }
  ArrayRequire(std::isfinite(report.correlation_energy) &&
                   std::abs(report.imaginary_energy) <=
                       1e-10 * (1 + std::abs(report.correlation_energy)),
               ArrayErrorCode::kNumeric);
  const auto global_scale = context.Max(residual);
  if (global_scale > 0.) {
    const auto ratio = residual / global_scale;
    report.residual_norm =
        std::hypot(report.residual_norm,
                   global_scale * std::sqrt(context.Sum(ratio * ratio)));
  }
  report.converged =
      report.residual_norm <= 1e-10 * (1 + std::abs(report.correlation_energy));
  if constexpr (std::same_as<W, RohfWaveFunction>) {
    result_bytes =
        ArraySizeAdd(result_bytes, data.reference_data.values.Bytes());
    result.reference_data_ = std::move(orbitals->reference_data);
  }
  report.controlled_peak_upper_bound_bytes =
      ArraySizeAdd(result_bytes, phase.Stats().peak_bytes);
  return result;
}

}  // namespace autoqc
#endif  // AUTOQC_MP_DISTRIBUTED_HPP
