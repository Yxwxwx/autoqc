#ifndef AUTOQC_MP_MOLECULAR_DISTRIBUTED_HPP
#define AUTOQC_MP_MOLECULAR_DISTRIBUTED_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "ao2mo/plan.hpp"
#include "ao2mo/storage.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "mol/mole_io.hpp"
#include "mp/distributed_kernels.hpp"  // IWYU pragma: export
#include "mp/distributed_series.hpp"
#include "mp/mp.hpp"
#include "mp/response.hpp"
#include "mp/series.hpp"
#include "scf/collective.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/ga.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

namespace autoqc {

template <class W, LapackScalar T>
static void SelectDistributedMPColumns(const SCFResult<T>& scf,
                                       std::size_t frozen,
                                       std::span<std::size_t> selected,
                                       MP2Report& report) {
  constexpr bool spin_mixed = std::same_as<W, GhfWaveFunction>;
  constexpr bool rhf = std::same_as<W, RhfWaveFunction>;
  constexpr auto spins = spin_mixed ? 1UZ : 2UZ;
  const auto rank = scf.Report().rank;
  ArrayRequire(selected.size() == ArrayMultiply(spins, rank),
               ArrayErrorCode::kShape);
  if constexpr (std::same_as<W, RohfWaveFunction>) {
    const auto sizes = SelectRohfMPColumns(
        scf.Occupations(0), scf.Occupations(1), frozen, selected);
    for (std::size_t s = 0; s < spins; ++s) {
      std::tie(report.spin_occupied[s], report.spin_virtuals[s]) = sizes[s];
    }
  } else {
    for (std::size_t s = 0; s < spins; ++s) {
      std::tie(report.spin_occupied[s], report.spin_virtuals[s]) =
          SelectCorrelatedColumns(scf.Occupations(rhf ? 0 : s), frozen,
                                  selected.subspan(s * rank, rank),
                                  rhf ? 2 : 1);
    }
  }
  report.frozen_core = frozen;
  report.occupied =
      ArraySizeAdd(report.spin_occupied[0], report.spin_occupied[1]);
  report.virtuals =
      ArraySizeAdd(report.spin_virtuals[0], report.spin_virtuals[1]);
}

template <class W>
static std::array<std::size_t, 2> DistributedMPChartCounts(
    const MP2Report& report) {
  if constexpr (std::same_as<W, RohfWaveFunction>) {
    const auto [small, large] =
        std::minmax(report.spin_occupied[0], report.spin_occupied[1]);
    const auto virtuals =
        std::min(report.spin_virtuals[0], report.spin_virtuals[1]);
    return {ArraySizeAdd(ArrayMultiply(small, large - small),
                         ArrayMultiply(large, virtuals)),
            0UZ};
  }
  const auto count = [&](std::size_t spin) {
    return ArrayMultiply(report.spin_occupied[spin],
                         report.spin_virtuals[spin]);
  };
  return {count(0), std::same_as<W, UhfWaveFunction> ? count(1) : 0UZ};
}

template <std::size_t rank>
static GlobalArraySpec<2 * rank> DistributedMPAmplitudeLayout(
    std::size_t occupied, std::size_t virtuals) {
  GlobalArraySpec<2 * rank> spec;
  spec.tile_shape.fill(2);
  std::fill_n(spec.shape.begin(), rank, occupied);
  std::fill(spec.shape.begin() + rank, spec.shape.end(), virtuals);
  return spec;
}

template <std::size_t order, class Ref, class Provider>
class DistributedMPSeriesResult {
 public:
  using T = Ref::Scalar;
  using Plan = DistributedMPSeriesPlan<order, T, Provider>;
  using View = Plan::Inputs::value_type;
  static constexpr auto kBlocks = std::tuple_size_v<typename Plan::Residuals>;
  std::size_t LocalBytes() const {
    auto bytes = coefficients_.Bytes();
    const auto add_storage = [&](const auto& storage) {
      std::apply(
          [&](const auto&... block) {
            const auto add = [&](const auto& value) {
              if (value) {
                bytes = ArraySizeAdd(
                    bytes,
                    ArraySizeAdd(value->LocalBytes(), value->MetadataBytes()));
              }
            };
            (add(block), ...);
          },
          storage);
    };
    add_storage(blocks_);
    add_storage(left_);
    return bytes;
  }
  bool Converged() const {
    return report_.converged;
  }
  double TotalEnergy() const {
    return report_.reference_energy + report_.correlation_energy;
  }
  double CorrelationEnergy() const {
    return report_.correlation_energy;
  }
  const MP2Report& Report() const& {
    return report_;
  }
  const MP2Report& Report() const&& = delete;
  std::span<const T> Corrections() const& {
    return corrections_;
  }
  std::span<const T> Corrections() const&& = delete;
  const SCFResult<T>& Reference() const& {
    return scf_;
  }
  const SCFResult<T>& Reference() const&& = delete;
  NDArray<const T, 2> Coefficients() const& {
    return {
        coefficients_.Span(),
        {frame_.dimension, ArraySizeAdd(report_.occupied, report_.virtuals)}};
  }
  NDArray<const T, 2> Coefficients() const&& = delete;
  const AOFrame& Frame() const& {
    return frame_;
  }
  const AOFrame& Frame() const&& = delete;
  View Amplitudes(std::size_t grade, std::size_t rank) const& {
    return AmplitudeBlock(blocks_, grade, rank);
  }
  View Amplitudes(std::size_t, std::size_t) const&& = delete;
  View Lambda(std::size_t grade, std::size_t rank) const& {
    return AmplitudeBlock(left_, grade, rank);
  }
  View Lambda(std::size_t, std::size_t) const&& = delete;

 private:
  static View AmplitudeBlock(const auto& storage, std::size_t grade,
                             std::size_t rank) {
    View result;
    bool found = false;
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (
          [&] {
            constexpr auto id = Provider::kAmplitudeOrders[b];
            if (id == std::array{grade, rank}) {
              found = true;
              const auto& block = std::get<b>(storage);
              if (block) {
                result = block->Handle().AsConst();
              }
            }
          }(),
          ...);
    }(std::make_index_sequence<kBlocks>{});
    ArrayRequire(found, ArrayErrorCode::kBounds);
    return result;
  }
  friend class MPSeriesMethod<order, Ref>;
  template <std::size_t... b>
  static auto Storage(std::index_sequence<b...>) -> std::tuple<
      std::optional<GlobalArray<T, 2 * Provider::kAmplitudeOrders[b][1]>>...>;
  explicit DistributedMPSeriesResult(SCFResult<T> scf, AOFrame frame)
      : scf_(std::move(scf)), frame_(frame) {}
  SCFResult<T> scf_;
  AOFrame frame_;
  Buffer<T> coefficients_;
  decltype(Storage(std::make_index_sequence<kBlocks>{})) blocks_, left_;
  Plan::Corrections corrections_{};
  MP2Report report_;
#if defined(AUTOQC_USE_HDF5)
  GtoBackend backend_{};
  double scale_ = 0.;
  bool trial_ = false;
#endif
};

template <std::size_t order, class Ref>
template <class Provider>
DistributedMPSeriesResult<order, Ref, Provider> MPSeriesMethod<order, Ref>::Run(
    ExecutionContext& context) const {
  return RunCollective<Provider>(context, nullptr);
}

#if defined(AUTOQC_USE_HDF5)
template <std::size_t order, class Ref>
template <class Provider>
DistributedMPSeriesResult<order, Ref, Provider> MPSeriesMethod<order, Ref>::Run(
    ScratchSession& scratch) const {
  return RunCollective<Provider>(scratch.Context(), &scratch);
}
#endif

template <std::size_t order, class Ref>
template <class Provider>
  requires MPSeriesDerivativeProfile<order,
                                     typename MPSeriesMethod<order, Ref>::T>
DistributedMPSeriesResult<order, Ref, Provider>
MPSeriesMethod<order, Ref>::RunWithMOOrbitalGradientInto(
    ExecutionContext& context, NDArray<T, 2> gradient) const {
  return RunCollective<Provider, true>(context, nullptr, &gradient);
}

#if defined(AUTOQC_USE_HDF5)
template <std::size_t order, class Ref>
template <class Provider>
  requires MPSeriesDerivativeProfile<order,
                                     typename MPSeriesMethod<order, Ref>::T>
DistributedMPSeriesResult<order, Ref, Provider>
MPSeriesMethod<order, Ref>::RunWithMOOrbitalGradientInto(
    ScratchSession& scratch, NDArray<T, 2> gradient) const {
  return RunCollective<Provider, true>(scratch.Context(), &scratch, &gradient);
}

template <std::size_t order, class Ref>
template <class Provider>
  requires(MPSeriesDerivativeProfile<order,
                                     typename MPSeriesMethod<order, Ref>::T> &&
           MPSeriesMethod<order, Ref>::kDistributedOrbitalTrial)
DistributedMPSeriesResult<order, Ref, Provider>
MPSeriesMethod<order, Ref>::RunWithOrbitalTrialInto(
    ScratchSession& scratch, std::span<const T> coordinates,
    std::span<T> gradient) const {
  return RunCollective<Provider, true>(scratch.Context(), &scratch, nullptr,
                                       &coordinates, gradient);
}

template <std::size_t order, class Ref>
template <class Provider>
  requires(MPSeriesDerivativeProfile<order,
                                     typename MPSeriesMethod<order, Ref>::T> &&
           MPSeriesMethod<order, Ref>::kDistributedOrbitalTrial)
DistributedMPSeriesResult<order, Ref, Provider>
MPSeriesMethod<order, Ref>::RunWithOrbitalHessianInto(
    ScratchSession& scratch, std::span<const T> coordinates,
    std::span<const T> direction, std::span<T> gradient,
    std::span<T> hessian_direction) const {
  const OrbitalHessian hessian{direction, hessian_direction};
  return RunCollective<Provider, true, true>(
      scratch.Context(), &scratch, nullptr, &coordinates, gradient, &hessian);
}
#endif

template <std::size_t order, class Ref>
template <class Provider>
  requires(
      MPSeriesDerivativeProfile<order,
                                typename MPSeriesMethod<order, Ref>::T> &&
      std::same_as<typename MPSeriesMethod<order, Ref>::W, GhfWaveFunction>)
DistributedMPSeriesResult<order, Ref, Provider>
MPSeriesMethod<order, Ref>::RunWithOrbitalTrialInto(
    ExecutionContext& context, std::span<const T> coordinates,
    NDArray<T, 2> gradient) const {
  return RunCollective<Provider, true>(context, nullptr, &gradient,
                                       &coordinates);
}

template <std::size_t order, class Ref>
template <class Provider>
  requires(MPSeriesDerivativeProfile<order,
                                     typename MPSeriesMethod<order, Ref>::T> &&
           MPSeriesMethod<order, Ref>::kDistributedOrbitalTrial)
DistributedMPSeriesResult<order, Ref, Provider>
MPSeriesMethod<order, Ref>::RunWithOrbitalTrialInto(
    ExecutionContext& context, std::span<const T> coordinates,
    std::span<T> gradient) const {
  return RunCollective<Provider, true>(context, nullptr, nullptr, &coordinates,
                                       gradient);
}

template <std::size_t order, class Ref>
template <class Provider>
  requires(MPSeriesDerivativeProfile<order,
                                     typename MPSeriesMethod<order, Ref>::T> &&
           MPSeriesMethod<order, Ref>::kDistributedOrbitalTrial)
DistributedMPSeriesResult<order, Ref, Provider>
MPSeriesMethod<order, Ref>::RunWithOrbitalHessianInto(
    ExecutionContext& context, std::span<const T> coordinates,
    std::span<const T> direction, std::span<T> gradient,
    std::span<T> hessian_direction) const {
  const OrbitalHessian hessian{direction, hessian_direction};
  return RunCollective<Provider, true, true>(context, nullptr, nullptr,
                                             &coordinates, gradient, &hessian);
}

// Apply the anti-Hermitian extension of an occupied-virtual real cotangent.
template <LapackScalar T>
static void AddMPOrbitalSeed(NDArray<const T, 2> rotation,
                             NDArray<const T, 2> gradient, NDArray<T, 2> seed) {
  const auto occupied = gradient.shape()[0];
  for (std::size_t p = 0; p < rotation.shape()[0]; ++p) {
    for (std::size_t i = 0; i < occupied; ++i) {
      for (std::size_t a = 0; a < gradient.shape()[1]; ++a) {
        const auto g = T{.5} * gradient.At({i, a});
        seed.At({p, i}) += rotation.At({p, occupied + a}) * g;
        seed.At({p, occupied + a}) -= rotation.At({p, i}) * ArrayConjugate(g);
      }
    }
  }
}

// Each phase borrows the same rank-local budget and releases its scratch before
// the next.
template <std::size_t order, class Ref>
struct MPSeriesMethod<order, Ref>::CollectiveWorkspace {
  const MPSeriesMethod& method;
  ExecutionContext& context;
  ScratchSession* scratch;
  BudgetAllocator<>& phase;
  const MoleOwner& owner;
  const AOFrame& spatial;
  const EinsumExecutionPolicy& execution;
  MP2Report& report;
  double scale;

  std::size_t Available() const {
    return std::min(phase.AvailableBytes(),
                    owner.AvailableBytes(context.MemoryLimit()));
  }
  template <bool second_order>
  void MatchTrialFrame(AO2MODataVersion& revision,
                       std::span<const T> coordinates,
                       const OrbitalHessian* hessian) const {
    BasisHash hash;
    for (const auto byte : revision.identity) {
      hash.Byte(byte);
    }
    for (const auto value : coordinates) {
      for (const auto word : GlobalArrayScalarWords(value)) {
        hash.Word(word);
      }
    }
    if constexpr (second_order) {
      for (const auto value : hessian->direction) {
        for (const auto word : GlobalArrayScalarWords(value)) {
          hash.Word(word);
        }
      }
    }
    revision.identity = hash.Finish();
    std::array<std::uint64_t, 4> coordinate_digest{};
    EncodeMoleDigest(revision.identity, coordinate_digest);
    context.MatchWords(coordinate_digest);
  }

  void BuildTrialFock(NDArray<T, 2> delta, NDArray<T, 2> ao_fock,
                      Buffer<T>& jk_values, double& energy) const {
    const auto& scf = method.reference_.SCF();
    const auto& mol = scf.Molecule();
    const auto allocator = phase.GetAllocator();
    const auto n = spatial.dimension;
    constexpr bool spin_mixed = std::same_as<W, GhfWaveFunction>;
    constexpr bool rhf = std::same_as<W, RhfWaveFunction>;
    using Closure = DeterminantJKClosure<
        std::conditional_t<spin_mixed, GeneralSpinor, CollinearUnrestricted>,
        SpatialAo>;
    constexpr auto rhs = Closure::kJKChannels;
    using Work = JKWorkspace<double, T>;
    auto local = context.Local(method.execution_);
    std::optional<JKPlan<double>> jk_plan;
    std::optional<Work> jk;
    std::optional<decltype(owner.ReserveExternalBytes(0))> reserve;
    const auto limit = Available();
    context.Validate([&] {
      auto request = GtoRequest(method.backend_, GtoOperator::kCoulomb,
                                spatial.representation);
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      jk_plan.emplace(mol.View(), request, JKAlgorithm::kDirect,
                      GtoSymmetry::kS8, allocator, local, limit);
      jk.emplace(*jk_plan, rhs, allocator, EinsumExecutionPolicy{},
                 JKIntegralOrder::kNative, &local);
      report.external_payload_bytes = jk->ExternalPayloadBytes();
      reserve.emplace(
          owner.ReserveExternalBytes(report.external_payload_bytes));
    });
    SCFJKService<T, Work> service(context, spatial, rhs, *jk, allocator, limit);
    service.Run([&](auto& server) {
      std::array<DensityView<T>, rhs> density;
      std::array<JKOutput<T>, rhs> outputs;
      const auto block = ArrayMultiply(n, n);
      for (std::size_t s = 0; s < rhs; ++s) {
        const auto p = spin_mixed ? s / 2 : s;
        const auto q = spin_mixed ? s % 2 : s;
        density[s] = {
            spatial, SpinorBlock(delta.AsConst(), p, q),
            p == q ? DensitySymmetry::kHermitian : DensitySymmetry::kGeneral};
        const auto storage = jk_values.Span().subspan(2 * s * block, 2 * block);
        outputs[s] = {{storage.first(block), {n, n}},
                      {storage.last(block), {n, n}}};
      }
      server.Compute(density, outputs);
      std::array<NDArray<T, 2>, Closure::kChannels> response;
      if constexpr (spin_mixed) {
        response[0] = ao_fock;
      } else {
        response = {SpinorBlock(ao_fock, 0, 0), SpinorBlock(ao_fock, 1, 1)};
      }
      Closure::AccumulateInto(scale, std::span<const JKOutput<T>>(outputs),
                              std::span<const NDArray<T, 2>>(response));
      for (std::size_t spin = 0; spin < response.size(); ++spin) {
        const auto field = response[spin];
        const auto original = scf.Fock(rhf ? 0 : spin);
        const auto difference =
            spin_mixed ? delta : SpinorBlock(delta, spin, spin);
        for (std::size_t p = 0; p < field.shape()[0]; ++p) {
          for (std::size_t q = 0; q < field.shape()[1]; ++q) {
            auto& value = field.At({p, q});
            const auto baseline = original.At({p, q});
            energy +=
                std::real((baseline + T{.5} * value) * difference.At({q, p}));
            value += baseline;
          }
        }
      }
    });
    local.Close();
  }

  void TransformIntegrals(NDArray<const T, 2> c, AO2MODataVersion revision,
                          std::span<const std::size_t> columns,
                          std::size_t width, auto& two) const {
    const auto& mol = method.reference_.SCF().Molecule();
    const auto allocator = phase.GetAllocator();
    const auto n = spatial.dimension, m = c.shape()[1];
    const auto occupied = report.occupied;
    using Transform = AO2MOGtoOutcoreWorkspace<T, 2>;
    std::array<typename Transform::Request, 2> requests;
    for (std::size_t s = 0; s < requests.size(); ++s) {
      const AO2MOSelection<T> sel{
          spatial, revision,
          c.SliceAxis(0, NDArraySlice::Range(s * n, (s + 1) * n)), columns, s};
      requests[s] = GeneralAO2MO(sel, sel, sel, sel);
    }
    std::optional<GtoPlan> src;
    context.Validate([&] {
      auto req = GtoRequest(method.backend_, GtoOperator::kCoulomb,
                            spatial.representation);
      req.memory_mode = GtoMemoryMode::kAllowExternal;
      src.emplace(req, mol.View(), GtoSymmetry::kS1, allocator, Available());
    });
    const auto pairs = PairCount(n, PairKind::kSymmetric);
    const auto ranks = as<std::size_t>(context.Size());
    AO2MOGtoOutcoreOptions schedule{
        .ao_panel = std::min(128UZ, pairs / ranks + (pairs % ranks != 0)),
        .row_tile = ArrayMultiply(m, width),
        .allow_spill = false,
        .fixed_row_tile = true};
    const auto counts = [&](const Transform::Layout& layout) {
      if (!layout.local_rows) {
        return std::array<std::size_t, 3>{};
      }
      return std::array{ArrayMultiply(layout.local_rows, layout.pairs),
                        ArrayProduct(std::array{
                            width, m, m, std::min(m, layout.options.tile)}),
                        ArrayProduct(std::array{width, width, width, width})};
    };
    const auto extra = [&](const Transform::Layout& layout) {
      const auto [half, panel, tile] = counts(layout);
      return ArrayMultiply(ArraySizeAdd(layout.options.allow_spill ? 0UZ : half,
                                        ArraySizeAdd(panel, tile)),
                           sizeof(T));
    };
    const auto limit = Available();
#if defined(AUTOQC_USE_HDF5)
    if (scratch) {
      auto resident = schedule;
      for (;;) {
        bool fits = false;
        context.Validate([&] {
          const auto layout =
              Transform::Query(context, *src, mol.View(), requests, resident);
          fits = ArraySizeAdd(extra(layout),
                              ArraySizeAdd(layout.controlled_bytes,
                                           layout.external_bytes)) <= limit;
        });
        if (!context.MaxCount(!fits)) {
          schedule = resident;
          break;
        }
        if (resident.tile == width && resident.ao_panel == 1) {
          schedule.allow_spill = true;
          schedule.io_bytes = 64UZ << 10;
          schedule.cache = {.chunk_bytes = 1, .metadata_bytes = 64UZ << 10};
          break;
        }
        resident.tile = std::max(width, resident.tile / 2);
        resident.ao_panel = std::max(1UZ, resident.ao_panel / 2);
      }
    }
#endif
    const auto path_bytes = schedule.allow_spill ? sizeof(ScratchPath) : 0UZ;
    context.Require(limit >= path_bytes, ArrayErrorCode::kWorkspace);
    Transform transform(context, *src, mol.View(), requests, allocator,
                        limit - path_bytes, schedule, extra, 0, execution);
    Buffer<T> half, panel, tile;
    std::optional<decltype(owner.ReserveExternalBytes(0))> reservation;
    context.Validate([&] {
      const auto& layout = transform.Memory();
      report.external_payload_bytes =
          std::max(report.external_payload_bytes, layout.external_bytes);
      report.unbounded_external |= layout.unbounded_external;
      reservation.emplace(owner.ReserveExternalBytes(
          ArraySizeAdd(layout.external_bytes, sizeof(Transform))));
      const auto sizes = counts(layout);
      panel = GtoAllocate<T>(allocator, sizes[1]);
      tile = GtoAllocate<T>(allocator, sizes[2]);
      const auto room = Available();
      ArrayRequire(room >= path_bytes, ArrayErrorCode::kWorkspace);
      const auto row_bytes = ArrayMultiply(layout.pairs, sizeof(T));
      const auto kept =
          std::min(layout.local_rows, (room - path_bytes) / row_bytes);
      ArrayRequire(schedule.allow_spill || kept == layout.local_rows,
                   ArrayErrorCode::kWorkspace);
      half = GtoAllocate<T>(allocator, ArrayMultiply(kept, layout.pairs));
      report.integral_resident_bytes = half.Bytes();
      report.integral_spill_bytes =
          ArrayMultiply(layout.local_rows - kept, row_bytes);
    });
    const auto publish = [&](auto first, auto q, auto s, auto block) {
      PublishAntisymmetricAO2MOTiles(two, occupied, m, width, first, q, s,
                                     block, T(scale), panel.Span(),
                                     tile.Span());
    };
#if defined(AUTOQC_USE_HDF5)
    if (schedule.allow_spill && context.MaxCount(report.integral_spill_bytes)) {
      const auto file = scratch->Register("mp_series_half");
      context.Require(
          transform.Execute(*scratch, file, 1, publish, nullptr, half.Span())
              .complete,
          ArrayErrorCode::kLayout);
      const auto io = transform.IO().Stats();
      report.integral_io_read_bytes = io.read_bytes;
      report.integral_io_written_bytes = io.written_bytes;
      report.integral_io_seconds = io.io_seconds;
      scratch->Remove(file);
    } else
#endif
    {
      context.Require(
          transform.ExecuteResident(1, publish, half.Span()).complete,
          ArrayErrorCode::kLayout);
    }
  }

#if defined(AUTOQC_USE_HDF5)
  bool ShouldSpillLambda(std::size_t left_bytes, const auto& field_layout,
                         const auto& one, const auto& two) const {
    if (!scratch) {
      return false;
    }
    std::size_t needed = 0;
    context.Validate([&] {
      needed = ArrayMultiply(2, left_bytes);
      const auto add = [&]<std::size_t axes>(const auto& blocks) {
        for (auto s = 0UZ; s < blocks.size(); ++s) {
          const auto layout = field_layout.template operator()<axes>(s);
          const auto bytes =
              GlobalArray<T, axes>::Query(context, layout).TotalBytes();
          needed = ArraySizeAdd(needed, ArrayMultiply(2, bytes));
        }
      };
      add.template operator()<2>(one);
      add.template operator()<4>(two);
    });
    return context.MaxCount(report.integral_spill_bytes != 0 ||
                            needed > Available()) != 0;
  }

  template <class Provider>
  void WithSpilledLambda(
      DistributedMPSeriesResult<order, Ref, Provider>& result, auto& lambda,
      const auto& close, const auto& apply_response) const {
    using Result = DistributedMPSeriesResult<order, Ref, Provider>;
    const auto& mol = method.reference_.SCF().Molecule();
    const auto allocator = phase.GetAllocator();
    const auto occupied = report.occupied, virtuals = report.virtuals;
    std::array<std::size_t, Result::kBlocks + 1> offsets{};
    constexpr HdfCacheLimits caches{8192, 16384, 16384};
    constexpr auto external =
        caches.chunk_bytes + caches.metadata_bytes + caches.sieve_bytes;
    std::optional<BudgetAllocator<>::Reservation> phase_hold;
    std::optional<decltype(owner.ReserveExternalBytes(0))> owner_hold;
    context.Validate([&] {
      for (std::size_t b = 0; b < lambda.size(); ++b) {
        offsets[b + 1] = ArraySizeAdd(
            offsets[b],
            std::visit(
                [](auto view) {
                  return view.IsBound()
                             ? view.Descriptor().LocalStorage().size()
                             : 0UZ;
                },
                lambda[b]));
      }
      ArrayRequire(Available() >= external, ArrayErrorCode::kWorkspace);
      auto reservation = phase.ReserveBytes(external);
      ArrayRequire(as<bool>(reservation), ArrayErrorCode::kWorkspace);
      phase_hold.emplace(std::move(reservation).Value());
      owner_hold.emplace(owner.ReserveExternalBytes(external));
    });
    report.external_payload_bytes =
        std::max(report.external_payload_bytes, external);
    ScratchSession response_files(
        context, allocator, scratch->Directory(), "mp-series-response",
        "lambda", {.scope = StorageScope::kRankLocal, .max_files = 1});
    try {
      IOPlan<T, 2> io(context, allocator, 4UZ << 10);
      const auto id = response_files.Register("base");
      struct Writer {
        Writer(ScratchSession& scratch, ScratchFileId id, HdfCacheLimits limits,
               std::size_t count)
            : file(scratch.Open(id, HdfFileMode::kCreateExclusive, 1, limits)),
              data(file.template Create<T, 2>("lambda", {{1, count}})) {}
        ScratchFile file;
        HdfDataset<T, 2> data;
      };
      std::optional<Writer> writer;
      CollectivePhase(context, [&] {
        writer.emplace(response_files, id, caches, offsets.back());
        for (std::size_t b = 0; b < lambda.size(); ++b) {
          std::visit(
              [&](auto view) {
                if (view.IsBound()) {
                  const auto values = view.Descriptor().LocalStorage();
                  writer->data.WriteBlock(
                      {0, offsets[b]},
                      NDArray<const T, 2>(values, {1, values.size()}), io);
                }
              },
              lambda[b]);
        }
      });
      for (auto& view : lambda) {
        std::visit(close, view);
        view = {};
      }
      result.left_ = {};
      const auto read = [&](std::size_t b, std::size_t offset,
                            std::span<T> values) {
        ArrayRequire(offset <= offsets[b + 1] - offsets[b] &&
                         values.size() <= offsets[b + 1] - offsets[b] - offset,
                     ArrayErrorCode::kLayout);
        writer->data.ReadBlockInto({0, offsets[b] + offset},
                                   NDArray<T, 2>(values, {1, values.size()}),
                                   io);
      };
      apply_response(read);
      [&]<std::size_t... b>(std::index_sequence<b...>) {
        (
            [&] {
              if (std::get<b>(result.blocks_)) {
                constexpr auto r = Provider::kAmplitudeOrders[b][1];
                auto view = std::get<b>(result.left_)
                                .emplace(context, mol.GetAllocator(),
                                         DistributedMPAmplitudeLayout<r>(
                                             occupied, virtuals),
                                         Available())
                                .Handle();
                CollectivePhase(context, [&] {
                  const auto& d = view.Descriptor();
                  std::size_t offset = 0;
                  for (std::size_t t = 0; t < d.LocalTileCount(); ++t) {
                    const auto lease = view.WriteLocalTile(d.LocalTileId(t));
                    const auto values = lease.View().Storage();
                    read(b, offset, values);
                    offset += values.size();
                  }
                });
              }
            }(),
            ...);
      }(std::make_index_sequence<Result::kBlocks>{});
      report.response_io_read_bytes = io.Stats().read_bytes;
      report.response_io_written_bytes = io.Stats().written_bytes;
      CollectivePhase(context, [&] {
        writer->data.Close();
        writer->file.Close();
      });
    } catch (...) {
      response_files.Finish(false);
      throw;
    }
    response_files.Finish(true);
  }
#endif
};

template <std::size_t order, class Ref>
template <class Provider, bool differentiate, bool second_order, class Archive>
DistributedMPSeriesResult<order, Ref, Provider>
MPSeriesMethod<order, Ref>::RunCollective(ExecutionContext& context,
                                          ScratchSession* scratch,
                                          const NDArray<T, 2>* gradient,
                                          const std::span<const T>* coordinates,
                                          std::span<T> chart_gradient,
                                          const OrbitalHessian* hessian,
                                          Archive archive) const {
  constexpr bool spin_mixed = std::same_as<W, GhfWaveFunction>;
  constexpr bool rohf = std::same_as<W, RohfWaveFunction>;
  constexpr bool rhf = std::same_as<W, RhfWaveFunction>;
  constexpr auto spins = spin_mixed ? 1UZ : 2UZ;
  using Result = DistributedMPSeriesResult<order, Ref, Provider>;
  using Equations = DistributedMPSeriesPlan<order, T, Provider, differentiate>;

  const auto& scf = reference_.SCF();
  const auto& mol = scf.Molecule();
  const auto owner = mol.ResourceOwner();
  context.Require(bool(owner), ArrayErrorCode::kWorkspace);
  BudgetAllocator phase(mol.GetAllocator(),
                        owner->AvailableBytes(context.MemoryLimit()));
  const auto allocator = phase.GetAllocator();
  const auto execution = EinsumPolicyFor(execution_);
  const auto spatial = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
  const auto spinor = MakeAOFrame(mol.View(), spatial.representation,
                                  AOFrameLayout::kSpinStacked);
  const auto rank = scf.Report().rank, n = spatial.dimension;
  const auto scale = reference_.HamiltonianModel().CoulombScale();
  auto energy = scf.Report().energy;
  Result result(scf, spinor);
#if defined(AUTOQC_USE_HDF5)
  result.backend_ = backend_;
  result.scale_ = scale;
  result.trial_ = coordinates != nullptr;
#endif
  result.corrections_[0] = T(energy);
  auto& report = result.report_;
  const CollectiveWorkspace workspace{*this,     context, scratch,
                                      phase,     *owner,  spatial,
                                      execution, report,  scale};
  const auto complete = [&](std::size_t persistent, std::size_t inline_bytes) {
    T correlation{};
    for (std::size_t i = 2; i <= order; ++i) {
      const auto correction = result.corrections_[i];
      ArrayRequire(SolverFinite(correction) &&
                       std::abs(std::imag(correction)) <=
                           1e-10 * (1 + std::abs(std::real(correction))),
                   ArrayErrorCode::kNumeric);
      correlation += correction;
    }
    report.correlation_energy = std::real(correlation);
    report.imaginary_energy = std::imag(correlation);
    report.controlled_peak_upper_bound_bytes = ArraySizeAdd(
        ArraySizeAdd(persistent, phase.Stats().peak_bytes), inline_bytes);
    report.converged = true;
  };
  report.reference_energy = energy;
  Buffer<std::size_t> selected, columns;
  Buffer<double> energies;
  Buffer<T> fock;
  Buffer<std::uint8_t> labels;
  constexpr auto channels = rhf || spin_mixed ? 1UZ : 2UZ;
  std::size_t m = 0, chart_count = 0;
  context.Validate([&] {
    reference_.Validate();
    ArrayRequire(!scratch || (&scratch->Context() == &context &&
                              scratch->Scope() == StorageScope::kRankLocal),
                 ArrayErrorCode::kLayout);
    ArrayRequire(scf.Channels() == channels &&
                     scf.Frame() == (spin_mixed ? spinor : spatial),
                 ArrayErrorCode::kLayout);
    ArrayRequire(SolverFinite(energy) && SolverFinite(scale),
                 ArrayErrorCode::kNumeric);
    ArrayRequire(execution.max_threads <= context.ThreadLimit(),
                 ArrayErrorCode::kThread);
    selected = GtoAllocate<std::size_t>(allocator, ArrayMultiply(spins, rank));
    SelectDistributedMPColumns<W>(scf, frozen_core_, selected.Span(), report);
    if constexpr (!rohf) {
      if (context.Rank() == 0) {
        for (std::size_t s = 0; s < channels; ++s) {
          ValidateCanonicalCorrelatedOrbitals(
              scf, allocator, workspace.Available(), execution, s);
        }
      }
    }
    if constexpr (differentiate) {
      const auto check_output = [&](auto out) {
        if (coordinates) {
          ArrayCheckOutput(
              out, NDArray<const T, 1>(*coordinates, {coordinates->size()}));
        }
        ArrayCheckOutput(out, scf.Hcore(), scf.Overlap());
        for (std::size_t s = 0; s < channels; ++s) {
          ArrayCheckOutput(out, scf.Coefficients(s), scf.Fock(s),
                           scf.Density(s));
        }
      };
      if (coordinates) {
        const auto sizes = DistributedMPChartCounts<W>(report);
        chart_count = ArraySizeAdd(sizes[0], sizes[1]);
        ArrayRequire(coordinates->size() == chart_count,
                     ArrayErrorCode::kShape);
        ArrayRequire(
            std::ranges::all_of(*coordinates,
                                [](T value) { return SolverFinite(value); }),
            ArrayErrorCode::kNumeric);
      }
      if (gradient) {
        ArrayRequire(!gradient->IsConjugated() &&
                         gradient->IsNonOverlapping() &&
                         std::ranges::equal(
                             gradient->shape(),
                             std::array{report.occupied, report.virtuals}),
                     ArrayErrorCode::kShape);
        check_output(*gradient);
      } else {
        ArrayRequire(coordinates && chart_gradient.size() == chart_count,
                     ArrayErrorCode::kShape);
        check_output(NDArray<T, 1>(chart_gradient, {chart_count}));
      }
      if constexpr (second_order) {
        ArrayRequire(coordinates && hessian->direction.size() == chart_count &&
                         hessian->output.size() == chart_count,
                     ArrayErrorCode::kShape);
        const NDArray<T, 1> output(hessian->output, {chart_count});
        const NDArray<const T, 1> direction(hessian->direction, {chart_count});
        const NDArray<T, 1> first(chart_gradient, {chart_count});
        check_output(output);
        ArrayCheckOutput(output, direction, first);
        ArrayCheckOutput(first, direction);
        ArrayRequire(std::ranges::all_of(hessian->direction,
                                         [](T x) { return SolverFinite(x); }),
                     ArrayErrorCode::kNumeric);
      }
    }
    m = ArraySizeAdd(report.occupied, report.virtuals);
    const auto payload =
        ArrayMultiply(ArrayMultiply(spinor.dimension, m), sizeof(T));
    ArrayRequire(payload <= workspace.Available(), ArrayErrorCode::kWorkspace);
    result.coefficients_ =
        GtoAllocate<T>(mol.GetAllocator(), payload / sizeof(T));
    energies = GtoAllocate<double>(allocator, m);
    if constexpr (!spin_mixed) {
      labels = GtoAllocate<std::uint8_t>(allocator, m);
    }
    columns = GtoAllocate<std::size_t>(allocator, m);
    std::iota(columns.Span().begin(), columns.Span().end(), 0UZ);
    fock = GtoAllocate<T>(allocator, ArrayMultiply(m, m));
  });
  const auto& no = report.spin_occupied;
  const auto& nv = report.spin_virtuals;
  const auto occupied = report.occupied, virtuals = report.virtuals;
  const NDArray<T, 2> c(result.coefficients_.Span(), {spinor.dimension, m});
  const NDArray<T, 2> f(fock.Span(), {m, m});
  AO2MODataVersion revision{scf.Identity(), 1};
  const auto dest = [&](std::size_t spin, std::size_t i) {
    return i < no[spin] ? i + (spin ? no[0] : 0UZ)
                        : occupied + i - no[spin] + (spin ? nv[0] : 0UZ);
  };
  const auto pack = [&](std::size_t spin, NDArray<const T, 2> c_in,
                        auto eigenvalue) {
    const auto rows = spin_mixed ? spinor.dimension : n;
    for (std::size_t i = 0; i < no[spin] + nv[spin]; ++i) {
      const auto [column, value] = eigenvalue(i);
      const auto j = dest(spin, i);
      energies.Span()[j] = value;
      if constexpr (!spin_mixed) {
        labels.Span()[j] = as<std::uint8_t>(spin);
      }
      for (std::size_t mu = 0; mu < rows; ++mu) {
        c.At({spin * n + mu, j}) = c_in.At({mu, column});
      }
    }
  };
  context.Validate([&] {
    if (context.Rank() != 0) {
      return;
    }
    FillInto(c, T{});
    const auto pack_reference = [&] {
      for (std::size_t s = 0; s < spins; ++s) {
        const auto physical = channels == 1 ? 0UZ : s;
        pack(s, scf.Coefficients(rohf ? 0 : physical), [&](std::size_t i) {
          const auto col = selected.Span()[s * rank + i];
          return std::pair{col, scf.Energies(physical)[col]};
        });
      }
    };
    if constexpr (rohf) {
      if (chart_count) {
        pack_reference();
        return;
      }
      std::array<Buffer<T>, 2> coeff, eps, ov;
      std::array<NDArray<T, 2>, 2> rotated, fov;
      std::array<NDArray<T, 1>, 2> levels;
      std::array<std::span<const std::size_t>, 2> original;
      for (std::size_t s = 0; s < spins; ++s) {
        const auto active = no[s] + nv[s];
        coeff[s] = GtoAllocate<T>(allocator, ArrayMultiply(n, active));
        eps[s] = GtoAllocate<T>(allocator, active);
        ov[s] = GtoAllocate<T>(allocator, ArrayMultiply(no[s], nv[s]));
        rotated[s] = {coeff[s].Span(), {n, active}};
        levels[s] = {eps[s].Span(), {active}};
        fov[s] = {ov[s].Span(), {no[s], nv[s]}};
        original[s] = selected.Span().subspan(s * rank, active);
      }
      PrepareRohfMP2OrbitalsInto(scf, original, no, rotated, levels, fov,
                                 allocator, workspace.Available(), execution);
      for (std::size_t s = 0; s < spins; ++s) {
        pack(s, rotated[s].AsConst(), [&](std::size_t i) {
          return std::pair{i, std::real(eps[s].Span()[i])};
        });
      }
    } else {
      pack_reference();
    }
    if (occupied && virtuals && chart_count == 0) {
      const auto rows = spin_mixed ? spinor.dimension : n;
      auto product = GtoAllocate<T>(allocator, ArrayMultiply(rows, m));
      const NDArray<T, 2> tmp(product.Span(), {rows, m});
      for (std::size_t s = 0; s < spins; ++s) {
        const auto coeff =
            c.AsConst().SliceAxis(0, NDArraySlice::Range(s * n, s * n + rows));
        const auto physical = channels == 1 ? 0UZ : s;
        MatmulInto(execution, scf.Fock(physical), coeff, tmp);
        MatmulInto(execution, coeff.Adjoint(), tmp.AsConst(), f, {}, T{1},
                   T(s != 0));
      }
    }
  });
  if constexpr (!spin_mixed) {
    context.Broadcast(labels.Span(), 0);
  }
  std::array<std::uint64_t, 16> identity{
      order,
      occupied,
      virtuals,
      frozen_core_,
      std::to_underlying(backend_),
      std::bit_cast<std::uint64_t>(energy),
      std::bit_cast<std::uint64_t>(scale),
      scratch != nullptr,
      differentiate,
      coordinates != nullptr,
      second_order,
      !std::same_as<Archive, std::nullptr_t>};
  EncodeMoleDigest(revision.identity, std::span(identity).last(4));
  context.MatchWords(identity);
  std::optional<SCFOrbitalChart> chart;
  Buffer<T> chart_identity, rotation, gauge, tied_coordinates;
  Buffer<std::size_t> chart_index;
  const auto chart_modes = rohf ? no[0] + nv[0] : m;
  const auto chart_square = ArrayMultiply(chart_modes, chart_modes);
  std::span<const T> chart_input;
  const auto lift_shared = [&](NDArray<const T, 2> input,
                               NDArray<T, 2> output) {
    for (std::size_t p = 0; p < m; ++p) {
      for (std::size_t q = 0; q < m; ++q) {
        if (labels.Span()[p] == labels.Span()[q]) {
          output.At({p, q}) =
              input.At({chart_index.Span()[p], chart_index.Span()[q]});
        }
      }
    }
  };
  if constexpr (differentiate && kDistributedOrbitalTrial) {
    if (coordinates) {
      workspace.template MatchTrialFrame<second_order>(revision, *coordinates,
                                                       hessian);
      if (chart_count) {
        const auto rows = spinor.dimension;
        const auto square = ArrayMultiply(m, m);
        const auto ao_square = ArrayMultiply(rows, rows);
        const auto rectangle = ArrayMultiply(rows, m);
        using Closure =
            DeterminantJKClosure<std::conditional_t<spin_mixed, GeneralSpinor,
                                                    CollinearUnrestricted>,
                                 SpatialAo>;
        constexpr auto rhs = Closure::kJKChannels;
        Buffer<T> trial, delta_store, hamiltonian, jk_values;
        NDArray<T, 2> delta, trial_c, ao_fock;
        context.Validate([&] {
          if (context.Rank() != 0) {
            return;
          }
          constexpr auto occupation_rows = rohf ? 2UZ : 1UZ;
          auto occupations = GtoAllocate<double>(
              allocator, ArrayMultiply(occupation_rows, chart_modes));
          if constexpr (rohf) {
            ArrayRequire(no[1] + nv[1] == chart_modes, ArrayErrorCode::kLayout);
            auto ordered = GtoAllocate<std::size_t>(allocator, chart_modes);
            std::ranges::copy(selected.Span().first(chart_modes),
                              ordered.Span().begin());
            std::ranges::sort(ordered.Span());
            chart_index = GtoAllocate<std::size_t>(allocator, m);
            for (std::size_t spin = 0; spin < spins; ++spin) {
              for (std::size_t p = 0; p < chart_modes; ++p) {
                occupations.Span()[spin * chart_modes + p] =
                    scf.Occupations(spin)[ordered.Span()[p]];
                const auto col = selected.Span()[spin * rank + p];
                const auto found =
                    std::ranges::lower_bound(ordered.Span(), col);
                ArrayRequire(found != ordered.Span().end() && *found == col,
                             ArrayErrorCode::kLayout);
                chart_index.Span()[dest(spin, p)] =
                    as<std::size_t>(found - ordered.Span().begin());
              }
            }
          } else {
            std::ranges::fill(occupations.Span().first(occupied), 1.);
          }
          chart.emplace(NDArray<const double, 2>(
                            occupations.Span(), {occupation_rows, chart_modes}),
                        allocator, std::span<const std::uint8_t>{},
                        workspace.Available(),
                        [&](std::size_t p, std::size_t q) {
                          if constexpr (spin_mixed || rohf) {
                            return true;
                          } else {
                            return labels.Span()[p] == labels.Span()[q];
                          }
                        });
          chart_input = *coordinates;
          if constexpr (rhf) {
            tied_coordinates =
                GtoAllocate<T>(allocator, ArrayMultiply(2, chart_count));
            std::ranges::copy(*coordinates, tied_coordinates.Span().begin());
            std::ranges::copy(
                *coordinates,
                tied_coordinates.Span().subspan(chart_count).begin());
            chart_input = tied_coordinates.Span();
          }
          chart_identity = GtoAllocate<T>(allocator, chart_square);
          rotation = GtoAllocate<T>(allocator, square);
          gauge = GtoAllocate<T>(allocator, square);
          trial = GtoAllocate<T>(allocator, rectangle);
          delta_store = GtoAllocate<T>(allocator, ao_square);
          hamiltonian = GtoAllocate<T>(allocator, ao_square);
          jk_values = GtoAllocate<T>(
              allocator, ArrayMultiply(2 * rhs, ArrayMultiply(n, n)));
          const NDArray<T, 2> unit(chart_identity.Span(),
                                   {chart_modes, chart_modes});
          for (std::size_t p = 0; p < chart_modes; ++p) {
            unit.At({p, p}) = T{1};
          }
          const NDArray<T, 2> u(rotation.Span(), {m, m});
          const NDArray<const T, 1> x(chart_input, {chart_input.size()});
          if constexpr (rohf) {
            auto shared = GtoAllocate<T>(allocator, chart_square);
            const NDArray<T, 2> r(shared.Span(), {chart_modes, chart_modes});
            chart->RotateInto(unit.AsConst(), x, r);
            lift_shared(r.AsConst(), u);
          } else {
            chart->RotateInto(unit.AsConst(), x, u);
          }
          trial_c = {trial.Span(), {rows, m}};
          delta = {delta_store.Span(), {rows, rows}};
          ao_fock = {hamiltonian.Span(), {rows, rows}};
          MatmulInto(execution, c.AsConst(), u.AsConst(), trial_c);
          const auto base_o =
              c.AsConst().SliceAxis(1, NDArraySlice::Range(0, occupied));
          const auto trial_o =
              trial_c.AsConst().SliceAxis(1, NDArraySlice::Range(0, occupied));
          MatmulInto(execution, trial_o, trial_o.Adjoint(), delta);
          MatmulInto(execution, base_o, base_o.Adjoint(), delta, {}, T{-1},
                     T{1});
        });
        workspace.BuildTrialFock(delta, ao_fock, jk_values, energy);
        jk_values = {};
        delta_store = {};
        context.Validate([&] {
          if (context.Rank() != 0) {
            return;
          }
          ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
          auto product = GtoAllocate<T>(allocator, rectangle);
          const NDArray<T, 2> tmp(product.Span(), {rows, m});
          MatmulInto(execution, ao_fock.AsConst(), trial_c.AsConst(), tmp);
          MatmulInto(execution, trial_c.AsConst().Adjoint(), tmp.AsConst(), f);
          hamiltonian = {};
          SCFCheckHermitian(f.AsConst());
          const auto q = EighWorkspace<T>(std::max(occupied, virtuals), false);
          ArrayRequire(!q.info, ArrayErrorCode::kBackend);
          auto scalars = GtoAllocate<T>(allocator, q.scalar);
          auto reals = GtoAllocate<double>(allocator, q.real);
          auto integers = GtoAllocate<int>(allocator, q.integer);
          const LapackWorkspace<T> work{scalars.Span(), reals.Span(),
                                        integers.Span()};
          const NDArray<T, 2> v(gauge.Span(), {m, m});
          const BlasThreadScope threads(
              execution.blas.local_thread_override ? 1 : 0);
          const auto diagonalize = [&](std::size_t begin, std::size_t dim) {
            if (!dim) {
              return;
            }
            const auto range = NDArraySlice::Range(begin, begin + dim);
            ArrayRequire(
                EighInto(f.AsConst().SliceAxis(0, range).SliceAxis(1, range),
                         NDArray<double, 1>(energies.Span().subspan(begin, dim),
                                            {dim}),
                         v.SliceAxis(0, range).SliceAxis(1, range), work) == 0,
                ArrayErrorCode::kBackend);
          };
          for (std::size_t spin = 0; spin < spins; ++spin) {
            diagonalize(spin ? no[0] : 0UZ, no[spin]);
            diagonalize(occupied + (spin ? nv[0] : 0UZ), nv[spin]);
          }
          MatmulInto(execution, trial_c.AsConst(), v.AsConst(), c);
          const NDArray<T, 2> fv(product.Span().first(square), {m, m});
          MatmulInto(execution, f.AsConst(), v.AsConst(), fv);
          MatmulInto(execution, v.AsConst().Adjoint(), fv.AsConst(), f);
        });
        context.Broadcast(std::span(&energy, 1), 0);
        report.reference_energy = energy;
        result.corrections_[0] = T(energy);
      }
    }
  }
  context.Broadcast(result.coefficients_.Span(), 0);
  context.Broadcast(energies.Span(), 0);
  if (!occupied || !virtuals) {
    if constexpr (differentiate) {
      if (gradient) {
        FillInto(*gradient, T{});
      }
    }
    report.converged = true;
    report.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(result.coefficients_.Bytes(), phase.Stats().peak_bytes);
    return result;
  }
  context.Broadcast(fock.Span(), 0);

  const auto width = 2UZ;
  const auto field_layout = [&]<std::size_t axes>(std::size_t mask) {
    GlobalArraySpec<axes> spec;
    for (std::size_t i = 0; i < axes; ++i) {
      spec.shape[i] = (mask & (1UZ << i)) != 0 ? virtuals : occupied;
      spec.tile_shape[i] = width;
    }
    return spec;
  };
  typename Equations::Inputs inputs{};
  std::array<std::optional<GlobalArray<T, 2>>, 4> one;
  std::array<std::optional<GlobalArray<T, 4>>, 16> two;
  for (std::size_t slot = 0; slot < one.size(); ++slot) {
    const auto out = one[slot]
                         .emplace(context, allocator,
                                  field_layout.template operator()<2>(slot),
                                  workspace.Available())
                         .Handle();
    MapTiles(context, out, [&](auto origin, auto tile, WorkerContext&) {
      for (std::size_t p = 0; p < tile.shape()[0]; ++p) {
        for (std::size_t q = 0; q < tile.shape()[1]; ++q) {
          const auto x = origin[0] + p + ((slot & 1U) ? occupied : 0);
          const auto y = origin[1] + q + ((slot & 2U) ? occupied : 0);
          tile.At({p, q}) = slot == 0 || slot == 3
                                ? (x == y ? T(energies.Span()[x]) : T{})
                                : f.At({x, y});
        }
      }
    });
    inputs[slot] = out.AsConst();
  }
  fock = {};
  for (std::size_t slot = 0; slot < two.size(); ++slot) {
    inputs[one.size() + slot] =
        two[slot]
            .emplace(context, allocator,
                     field_layout.template operator()<4>(slot),
                     workspace.Available())
            .Handle()
            .AsConst();
  }
  const auto open = [&](const auto& field) {
    if (field.IsBound() && context.Size() > 1) {
      field.OpenRemoteAccess();
    }
  };
  const auto close = [&](const auto& field) {
    if (field.IsBound() && field.Descriptor().RemoteAccessOpen()) {
      field.CloseRemoteAccess();
    }
  };
  selected = {};
  try {
    for (const auto& block : two) {
      open(block->Handle());
    }
    workspace.TransformIntegrals(c.AsConst(), revision, columns.Span(), width,
                                 two);
    columns = {};
    for (const auto& block : two) {
      if (context.Size() > 1) {
        block->Handle().Sync();
      }
    }
    for (const auto& block : one) {
      open(block->Handle());
    }

    const typename Equations::Spectrum spectrum{
        energies.Span().first(occupied), energies.Span().subspan(occupied)};
    typename Equations::SpinLabels spin_labels;
    if constexpr (!spin_mixed) {
      spin_labels = {labels.Span().first(occupied),
                     labels.Span().subspan(occupied)};
    }
    if constexpr (!std::same_as<Archive, std::nullptr_t>) {
      static_assert(!differentiate);
      archive(
          result, inputs, spectrum, spin_labels, execution, phase,
          [&] { return workspace.Available(); }, complete,
          [&] {
            for (auto& slot : inputs) {
              std::visit(close, slot);
              slot = {};
            }
            one = {};
            two = {};
          });
      return result;
    }
    typename Equations::Residuals amplitudes{};
    auto persistent = result.coefficients_.Bytes();
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (
          [&] {
            constexpr auto r = Provider::kAmplitudeOrders[b][1];
            if (r <= std::min(occupied, virtuals)) {
              const auto spec =
                  DistributedMPAmplitudeLayout<r>(occupied, virtuals);
              const auto bound =
                  GlobalArray<T, 2 * r>::Query(context, spec).TotalBytes();
              auto output = std::get<b>(result.blocks_)
                                .emplace(context, mol.GetAllocator(), spec,
                                         workspace.Available())
                                .Handle();
              persistent = ArraySizeAdd(persistent, bound);
              inputs[20 + b] = output.AsConst();
              amplitudes[b] = output;
              open(output);
            }
          }(),
          ...);
    }(std::make_index_sequence<Result::kBlocks>{});
    Equations equations(context, allocator, inputs, workspace.Available(),
                        execution);
    result.corrections_ = equations.SolveCanonicalInto(T(energy), spectrum,
                                                       amplitudes, spin_labels);
    if constexpr (differentiate) {
      using Adjoint =
          std::variant<GlobalArrayView<T, 2>, GlobalArrayView<T, 4>>;
      std::array<Adjoint, 20> field_bars;
      typename Equations::FieldAdjoints bars;
      typename Equations::Residuals lambda{};
      decltype(one) one_bar;
      decltype(two) two_bar;
      decltype(result.blocks_) lambda_store;
      [[maybe_unused]] std::size_t left_bytes = 0;
      Buffer<T> output, remote;
      context.Validate([&] {
        output = GtoAllocate<T>(allocator, ArrayMultiply(occupied, virtuals));
        remote = GtoAllocate<T>(
            allocator, context.Size() > 1 ? ArrayProduct(std::array{
                                                width, width, width, width})
                                          : 0);
      });
      const auto prepare_field = [&](auto& array, std::size_t slot, auto spec) {
        const auto view =
            array.emplace(context, allocator, spec, workspace.Available())
                .Handle();
        bars[slot] = view;
        field_bars[slot] = view;
        Fill(context, view, T{});
        open(view);
      };
      const auto release = [&] {
        for (const auto& field : bars) {
          std::visit(close, field);
        }
        for (const auto& block : lambda) {
          std::visit(close, block);
        }
      };
      try {
        for (std::size_t slot = 0; slot < one_bar.size(); ++slot) {
          prepare_field(one_bar[slot], slot,
                        field_layout.template operator()<2>(slot));
        }
        for (std::size_t slot = 0; slot < two_bar.size(); ++slot) {
          prepare_field(two_bar[slot], slot + one_bar.size(),
                        field_layout.template operator()<4>(slot));
        }
        [&]<std::size_t... b>(std::index_sequence<b...>) {
          (
              [&] {
                constexpr auto r = Provider::kAmplitudeOrders[b][1];
                if (auto& amplitudes = std::get<b>(result.blocks_)) {
                  const auto spec =
                      DistributedMPAmplitudeLayout<r>(occupied, virtuals);
                  auto& target = coordinates ? std::get<b>(result.left_)
                                             : std::get<b>(lambda_store);
                  const auto resource =
                      coordinates ? mol.GetAllocator() : allocator;
                  if (coordinates) {
                    const auto bytes =
                        GlobalArray<T, 2 * r>::Query(context, spec)
                            .TotalBytes();
                    persistent = ArraySizeAdd(persistent, bytes);
                    left_bytes = ArraySizeAdd(left_bytes, bytes);
                  }
                  const auto view = target
                                        .emplace(context, resource, spec,
                                                 workspace.Available())
                                        .Handle();
                  lambda[b] = view;
                  open(view);
                }
              }(),
              ...);
        }(std::make_index_sequence<Result::kBlocks>{});
        typename Equations::Corrections seed;
        seed.fill(T{1});
        const auto ref_bar = equations.SolveAdjointInto(
            T(energy), seed, spectrum, lambda, bars, spin_labels);
        const NDArray<T, 2> staged(output.Span(), {occupied, virtuals});
        DistributedMOOrbitalGradient<false>(context, one, two, field_bars,
                                            width, staged, remote.Span(),
                                            ref_bar);
        if constexpr (!spin_mixed) {
          for (std::size_t i = 0; i < occupied; ++i) {
            for (std::size_t a = 0; a < virtuals; ++a) {
              if (labels.Span()[i] != labels.Span()[occupied + a]) {
                staged.At({i, a}) = T{};
              }
            }
          }
        }
        Buffer<T> moving_frame, raw_hessian, packed_hessian, tied_direction;
        std::span<const T> chart_direction;
        if constexpr (kDistributedOrbitalTrial) {
          if constexpr (second_order) {
            if (chart_count) {
              const auto apply_response = [&](const auto& read_lambda) {
                constexpr bool resident_lambda =
                    std::same_as<std::remove_cvref_t<decltype(read_lambda)>,
                                 std::nullptr_t>;
                const std::array dims{m, m};
                const auto square = ArrayMultiply(m, m);
                Buffer<T> generator;
                context.Validate([&] {
                  generator = GtoAllocate<T>(allocator, square);
                  raw_hessian = GtoAllocate<T>(allocator, output.Size());
                  packed_hessian = GtoAllocate<T>(allocator, chart_count);
                  if (context.Rank() != 0) {
                    return;
                  }
                  chart_direction = hessian->direction;
                  if constexpr (rhf) {
                    tied_direction =
                        GtoAllocate<T>(allocator, chart_input.size());
                    std::ranges::copy(chart_direction,
                                      tied_direction.Span().begin());
                    std::ranges::copy(
                        chart_direction,
                        tied_direction.Span().subspan(chart_count).begin());
                    chart_direction = tied_direction.Span();
                  }
                  moving_frame = GtoAllocate<T>(allocator, square);
                  auto derivative = GtoAllocate<T>(allocator, square);
                  auto frame = GtoAllocate<T>(allocator, square);
                  auto scratch = GtoAllocate<T>(
                      allocator,
                      chart->RotateJvpWorkspaceElements(chart_modes));
                  const std::array chart_dims{chart_modes, chart_modes};
                  const NDArray<const T, 2> unit(chart_identity.Span(),
                                                 chart_dims),
                      u(rotation.Span(), dims), v(gauge.Span(), dims);
                  const NDArray<const T, 1> x(chart_input,
                                              {chart_input.size()});
                  const NDArray<T, 2> du(derivative.Span(), dims),
                      uv(frame.Span(), dims), duv(moving_frame.Span(), dims),
                      k(generator.Span(), dims);
                  if constexpr (rohf) {
                    auto data = GtoAllocate<T>(allocator, chart_square);
                    const NDArray<T, 2> reduced(data.Span(), chart_dims);
                    chart->RotateJvpInto(unit, x, chart_direction, reduced,
                                         scratch.Span());
                    lift_shared(reduced.AsConst(), du);
                  } else {
                    chart->RotateJvpInto(unit, x, chart_direction, du,
                                         scratch.Span());
                  }
                  // Hold V fixed at the base point. Intrablock response is
                  // carried by the physical F0 direction, including its
                  // off-diagonal part.
                  MatmulInto(execution, u, v, uv);
                  MatmulInto(execution, du.AsConst(), v, duv);
                  MatmulInto(execution, uv.AsConst().Adjoint(), duv.AsConst(),
                             k);
                });
                context.Broadcast(generator.Span(), 0);
                decltype(one) one_dot, one_bar_dot;
                decltype(two) two_dot, two_bar_dot;
                typename Equations::FieldDirections directions{};
                typename Equations::FieldAdjoints bar_directions{};
                std::array<Adjoint, 20> typed_bars{};
                std::array<decltype(result.blocks_), 2> storage;
                std::array<typename Equations::Residuals, 2> bank{};
                [[maybe_unused]] typename Equations::Seeds base_lambda{};
                const auto release_direction = [&] {
                  for (const auto& direction : directions) {
                    std::visit(close, direction);
                  }
                  for (const auto& bar : bar_directions) {
                    std::visit(close, bar);
                  }
                  for (const auto& views : bank) {
                    for (const auto& array : views) {
                      std::visit(close, array);
                    }
                  }
                };
                try {
                  equations.PrepareAdjointResponse(workspace.Available());
                  const auto prepare = [&](auto& values, auto& bars,
                                           std::size_t slot, auto spec) {
                    directions[slot] = values
                                           .emplace(context, allocator, spec,
                                                    workspace.Available())
                                           .Handle()
                                           .AsConst();
                    const auto handle = bars.emplace(context, allocator, spec,
                                                     workspace.Available())
                                            .Handle();
                    typed_bars[slot] = handle;
                    bar_directions[slot] = handle;
                    Fill(context, handle, T{});
                    open(handle);
                  };
                  for (std::size_t slot = 0; slot < one.size(); ++slot) {
                    prepare(one_dot[slot], one_bar_dot[slot], slot,
                            field_layout.template operator()<2>(slot));
                  }
                  for (std::size_t slot = 0; slot < two.size(); ++slot) {
                    prepare(two_dot[slot], two_bar_dot[slot], slot + one.size(),
                            field_layout.template operator()<4>(slot));
                  }
                  const auto ref_direction = DistributedMOFieldsJvpInto(
                      context, one, two, one_dot, two_dot, occupied, width,
                      NDArray<const T, 2>(generator.Span(), dims),
                      remote.Span());
                  generator = {};
                  for (const auto& direction : directions) {
                    std::visit(open, direction);
                  }
                  [&]<std::size_t... b>(std::index_sequence<b...>) {
                    (
                        [&] {
                          constexpr auto r = Provider::kAmplitudeOrders[b][1];
                          if (std::get<b>(result.blocks_)) {
                            const auto spec = DistributedMPAmplitudeLayout<r>(
                                occupied, virtuals);
                            if constexpr (resident_lambda) {
                              base_lambda[b] =
                                  std::get<GlobalArrayView<T, 2 * r>>(lambda[b])
                                      .AsConst();
                            }
                            for (std::size_t i = 0; i < bank.size(); ++i) {
                              const auto view =
                                  std::get<b>(storage[i])
                                      .emplace(context, allocator, spec,
                                               workspace.Available())
                                      .Handle();
                              bank[i][b] = view;
                              if (i == 0) {
                                open(view);
                              }
                            }
                          }
                        }(),
                        ...);
                  }(std::make_index_sequence<Result::kBlocks>{});
                  (void)equations.SolveResponseInto(
                      T(energy), ref_direction, spectrum, directions, bank[0],
                      bank[1], spin_labels);
                  // The forward RHS is dead. Reuse it for the adjoint
                  // direction.
                  for (const auto& view : bank[1]) {
                    std::visit(open, view);
                  }
                  const auto ref_bar_direction = [&] {
                    if constexpr (resident_lambda) {
                      return equations.SolveAdjointResponseInto(
                          T(energy), ref_direction, seed, spectrum, directions,
                          bank[0], base_lambda, bank[1], bar_directions,
                          spin_labels);
                    } else {
                      return equations.SolveAdjointResponseFromTiles(
                          T(energy), ref_direction, seed, spectrum, directions,
                          bank[0], read_lambda, bank[1], bar_directions,
                          spin_labels);
                    }
                  }();
                  const NDArray<T, 2> tangent(raw_hessian.Span(),
                                              {occupied, virtuals});
                  DistributedMOOrbitalGradient<false>(
                      context, one_dot, two_dot, field_bars, width, tangent,
                      remote.Span(), ref_bar);
                  Buffer<T> add;
                  context.Validate(
                      [&] { add = GtoAllocate<T>(allocator, output.Size()); });
                  DistributedMOOrbitalGradient<false>(
                      context, one, two, typed_bars, width,
                      NDArray<T, 2>(add.Span(), {occupied, virtuals}),
                      remote.Span(), ref_bar_direction);
                  for (std::size_t k = 0; k < raw_hessian.Size(); ++k) {
                    raw_hessian.Span()[k] += add.Span()[k];
                  }
                } catch (...) {
                  release_direction();
                  throw;
                }
                release_direction();
              };
#if defined(AUTOQC_USE_HDF5)
              if (workspace.ShouldSpillLambda(left_bytes, field_layout, one,
                                              two)) {
                workspace.WithSpilledLambda(result, lambda, close,
                                            apply_response);
              } else
#endif
              {
                apply_response(nullptr);
              }
            }
          }
          if (chart_count) {
            Buffer<T> packed;
            context.Validate(
                [&] { packed = GtoAllocate<T>(allocator, chart_count); });
            context.Validate([&] {
              if (context.Rank() != 0) {
                return;
              }
              const auto dimensions = std::array{m, m};
              const auto square = ArrayMultiply(m, m);
              const auto count = chart->RotateVjpWorkspaceElements(chart_modes);
              auto temp = GtoAllocate<T>(
                  allocator, ArraySizeAdd(ArrayMultiply(3, square), count));
              const NDArray<const T, 2> u(rotation.Span(), dimensions),
                  v(gauge.Span(), dimensions),
                  unit(chart_identity.Span(), {chart_modes, chart_modes});
              const NDArray<T, 2> uv(temp.Span().first(square), dimensions),
                  semi_seed(temp.Span().subspan(square, square), dimensions),
                  seed(temp.Span().subspan(2 * square, square), dimensions);
              MatmulInto(execution, u, v, uv);
              AddMPOrbitalSeed(uv.AsConst(), staged.AsConst(), semi_seed);
              MatmulInto(execution, semi_seed.AsConst(), v.Adjoint(), seed);
              Buffer<T> untied;
              auto cotangent = packed.Span();
              if constexpr (rhf) {
                untied = GtoAllocate<T>(allocator, chart_input.size());
                cotangent = untied.Span();
              }
              const auto in_chart = [&](NDArray<const T, 2> input,
                                        Buffer<T>& shared) {
                if constexpr (rohf) {
                  shared = GtoAllocate<T>(allocator, chart_square);
                  const NDArray<T, 2> common(shared.Span(),
                                             {chart_modes, chart_modes});
                  // Both spin coefficient responses enter the shared chart.
                  for (std::size_t p = 0; p < m; ++p) {
                    for (std::size_t q = 0; q < m; ++q) {
                      if (labels.Span()[p] == labels.Span()[q]) {
                        common.At({chart_index.Span()[p],
                                   chart_index.Span()[q]}) += input.At({p, q});
                      }
                    }
                  }
                  return common.AsConst();
                } else {
                  return input;
                }
              };
              Buffer<T> shared;
              const auto chart_seed = in_chart(seed.AsConst(), shared);
              const NDArray<const T, 1> x(chart_input, {chart_input.size()});
              chart->RotateVjpInto(unit, x, chart_seed, cotangent,
                                   temp.Span().subspan(3 * square));
              if constexpr (second_order) {
                const NDArray<const T, 2> duv(moving_frame.Span(), dimensions);
                const NDArray<const T, 2> dg(raw_hessian.Span(),
                                             {occupied, virtuals});
                FillInto(semi_seed, T{});
                AddMPOrbitalSeed(duv, staged.AsConst(), semi_seed);
                AddMPOrbitalSeed(uv.AsConst(), dg, semi_seed);
                auto storage = GtoAllocate<T>(allocator, square);
                const NDArray<T, 2> tangent_seed(storage.Span(), dimensions);
                MatmulInto(execution, semi_seed.AsConst(), v.Adjoint(),
                           tangent_seed);
                Buffer<T> shared_tangent;
                const auto seed_direction =
                    in_chart(tangent_seed.AsConst(), shared_tangent);
                Buffer<T> split;
                auto output = packed_hessian.Span();
                if constexpr (rhf) {
                  split = GtoAllocate<T>(allocator, chart_input.size());
                  output = split.Span();
                }
                auto work = GtoAllocate<T>(
                    allocator,
                    chart->RotateVjpJvpWorkspaceElements(chart_modes));
                chart->RotateVjpJvpInto(unit, x, chart_direction, chart_seed,
                                        seed_direction, output, work.Span());
                if constexpr (rhf) {
                  for (std::size_t k = 0; k < chart_count; ++k) {
                    packed_hessian.Span()[k] =
                        output[k] + output[chart_count + k];
                  }
                }
              }
              if constexpr (rhf) {
                for (std::size_t k = 0; k < chart_count; ++k) {
                  packed.Span()[k] = cotangent[k] + cotangent[chart_count + k];
                }
              }
            });
            context.Broadcast(packed.Span(), 0);
            if constexpr (second_order) {
              context.Broadcast(packed_hessian.Span(), 0);
              std::ranges::copy(packed_hessian.Span(), hessian->output.begin());
            }
            if (gradient) {
              CopyInto(NDArray<const T, 2>(packed.Span(), {occupied, virtuals}),
                       *gradient);
            } else {
              std::ranges::copy(packed.Span(), chart_gradient.begin());
            }
          }
        }
        if (!coordinates) {
          CopyInto(staged.AsConst(), *gradient);
        }
      } catch (...) {
        release();
        throw;
      }
      release();
    }
    complete(persistent, sizeof(equations));
  } catch (...) {
    for (const auto& slot : inputs) {
      std::visit(close, slot);
    }
    throw;
  }
  for (const auto& slot : inputs) {
    std::visit(close, slot);
  }
  return result;
}
}  // namespace autoqc
#endif  // AUTOQC_MP_MOLECULAR_DISTRIBUTED_HPP
