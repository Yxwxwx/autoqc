#ifndef AUTOQC_DF_HPP
#define AUTOQC_DF_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "ao2mo/factors.hpp"
#include "ao2mo/fitting.hpp"
#include "ao2mo/plan.hpp"
#include "mol/auxiliary.hpp"
#include "mol/cholesky.hpp"
#include "mol/df.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/md_df.hpp"  // IWYU pragma: export
#include "mol/mole_builder.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// kDirac keeps the LL and SS pairs without the additional spin-free SS
// transform needed by scalar reductions of the RKB Hamiltonian.
enum class DFSpace : std::uint8_t {
  kSpherical,
  kCartesian,
  kSpinor,
  kRkb,
  kDirac
};

// Full ordered-pair output. RI discards the metric and pair panels before
// constructing the SS and optional scalar rows. CD owns its own pivot rows.
struct DFFactorLayout {
 private:
  friend class DF;
  template <AO2MOScalar>
  friend struct DFRowPlan;
  template <std::size_t>
  friend class DFPlan;
  static constexpr std::size_t Cut(std::span<const std::size_t> rows,
                                   std::size_t shells, std::size_t ranks,
                                   std::size_t boundary) {
    if (!boundary) {
      return 0UZ;
    }
    if (boundary == ranks) {
      return shells;
    }
    const auto at = PartitionOffset(rows.back(), ranks, boundary);
    const auto i = as<std::size_t>(
        std::lower_bound(rows.begin(), rows.end(), at) - rows.begin());
    return i && at - rows[i - 1] < rows[i] - at ? i - 1 : i;
  }
  static constexpr TaskTeamPlan RowsTeam(std::size_t tasks,
                                         EinsumExecutionPolicy execution,
                                         std::size_t bytes, std::size_t limit) {
    const bool serial = execution.threading == EinsumThreading::kSerial;

    const auto plan = TaskTeamPlan::Prepare(
        tasks, serial ? 1 : execution.max_threads,
        execution.AllowsOuter() ? tasks : 1, bytes, limit);
    const auto threads =
        ThreadingPlan{plan.outer_workers,
                      plan.outer_workers > 1 || !execution.blas.SupportsThreads(
                                                    plan.inner_threads)
                          ? 1
                          : plan.inner_threads}
            .ForCurrentTeam(execution.blas, execution.max_threads);
    return {threads.outer_threads, threads.blas_threads};
  }
  using C = std::complex<double>;

 public:
  // The minimum includes a single row worker. Extra lanes use the free budget.
  static constexpr std::size_t SpinorScratch(DFSpace space, std::size_t n,
                                             bool joint = false) {
    ArrayRequire(space <= DFSpace::kDirac, ArrayErrorCode::kLayout);
    ArrayRequire(n > 0, ArrayErrorCode::kShape);
    if (space == DFSpace::kCartesian || space == DFSpace::kSpherical) {
      return 0;
    }
    const auto m = ArrayMultiply(2, n);
    const auto support = GtoSpinorTransform::StorageBytes(m);
    const auto scratch = ArrayMultiply(
        sizeof(C),
        ArraySizeAdd(
            m, (joint || space == DFSpace::kRkb) ? ArrayMultiply(n, n) : 0));
    const auto order = joint ? 0 : ArrayMultiply(m, sizeof(std::size_t));
    return ArraySizeAdd(support, ArraySizeAdd(scratch, order));
  }

  static constexpr std::size_t MetricBytes(std::size_t m, bool root = true) {
    ArrayRequire(m > 0, ArrayErrorCode::kShape);
    return ArraySizeAdd(
        ArrayMultiply(ArrayMultiply(m, m), sizeof(double)),
        root ? AO2MOMetricWorkspace<double>::ScratchBytes(m) : 0);
  }
  // Gauge, source cache and MPI directory are already live here. Raw SS
  // rows temporarily occupy the LL payload until the metric is released.
  constexpr std::size_t FitBytes(std::size_t m, std::size_t rank,
                                 bool active) const {
    ArrayRequire(rank > 0 && rank <= m, ArrayErrorCode::kShape);
    const bool ss = small.elements != 0;
    const auto stored = ArraySizeAdd(ArrayMultiply(spatial, sizeof(double)),
                                     ss ? ArrayMultiply(large, sizeof(C)) : 0);
    return ArraySizeAdd(stored,
                        active ? ArrayMultiply(ArraySizeAdd(m, rank),
                                               ss ? sizeof(C) : sizeof(double))
                               : 0);
  }

  std::size_t spatial = 0, large = 0;
  TensorMemoryPlan<std::complex<double>, 2> small;

  static constexpr DFFactorLayout Prepare(DFSpace space, std::size_t n,
                                          std::size_t rank) {
    ArrayRequire(space <= DFSpace::kDirac, ArrayErrorCode::kLayout);
    ArrayRequire(n && rank, ArrayErrorCode::kShape);
    DFFactorLayout plan;
    plan.spatial = ArrayProduct(std::array{rank, n, n});
    if (space == DFSpace::kSpinor || space == DFSpace::kRkb ||
        space == DFSpace::kDirac) {
      plan.large = ArrayMultiply(4, plan.spatial);
    }
    if (space == DFSpace::kRkb || space == DFSpace::kDirac) {
      plan.small.Add(std::array{plan.large});
      if (space == DFSpace::kRkb) {
        plan.small.Add(std::array{plan.large});
      }
    }
    (void)plan.Bytes();
    return plan;
  }
  constexpr std::size_t Bytes() const {
    return ArraySizeAdd(
        ArrayMultiply(spatial, sizeof(double)),
        ArraySizeAdd(ArrayMultiply(large, sizeof(std::complex<double>)),
                     small.Bytes()));
  }
  // Gauge and the minimum number of row workers die before spinor expansion.
  // Integral-provider caches are checked separately at binding.
  static constexpr MemoryFootprint Memory(DFSpace space, std::size_t n,
                                          std::size_t m, std::size_t rank,
                                          bool root, bool active) {
    const auto factors = Prepare(space, n, rank);
    const auto fit =
        ArraySizeAdd(MetricBytes(m, false), factors.FitBytes(m, rank, active));
    const auto final = ArraySizeAdd(factors.Bytes(), SpinorScratch(space, n));
    return {factors.Bytes(), std::max({MetricBytes(m, root), fit, final})};
  }
};

constexpr std::size_t DFRowEnd(std::size_t previous, std::size_t begin,
                               std::size_t end) {
  ArrayRequire(end > begin, ArrayErrorCode::kLayout);
  return ArraySizeAdd(previous, ArrayMultiply(end, end - begin));
}

// One MPI rank's panels. The first worker borrows the source block/cache;
// all extra workers own disjoint subspans of the two backing buffers.
template <AO2MOScalar T>
struct DFRowPlan {
  std::size_t begin = 0, end = 0, columns = 0, lane_elements = 0,
              cache_elements = 0, external_bytes = 0;
  TaskTeamPlan team;
  TensorMemoryPlan<T, 2> panels;
  constexpr std::size_t Bytes() const {
    return ArraySizeAdd(
        panels.Bytes(),
        ArraySizeAdd(ArrayMultiply(cache_elements, sizeof(double)),
                     external_bytes));
  }

 private:
  friend class DF;
  template <std::size_t>
  friend class DFPlan;
  static constexpr DFRowPlan Prepare(std::size_t begin, std::size_t end,
                                     std::span<const std::size_t> offsets,
                                     std::size_t m, std::size_t retained,
                                     std::size_t available,
                                     EinsumExecutionPolicy execution,
                                     std::size_t block, std::size_t cache,
                                     std::size_t external) {
    constexpr auto step = std::same_as<T, double> ? 1UZ : 2UZ;
    ArrayRequire(
        retained && retained <= m && m <= BlasCapabilities::kIntegerLimit,
        ArrayErrorCode::kShape);
    DFRowPlan p;
    p.begin = begin;
    p.end = end;
    if (begin == end) {
      return p;
    }
    const auto width = ArraySizeAdd(m, retained);
    for (auto h = begin; h < end; ++h) {
      p.columns = std::max(p.columns, DFRowEnd(0, offsets[h], offsets[h + 1]));
    }
    p.columns =
        std::min({ArrayMultiply(step, p.columns), available / sizeof(T) / width,
                  BlasCapabilities::kIntegerLimit / step});
    ArrayRequire(p.columns > 0, ArrayErrorCode::kWorkspace);
    p.lane_elements = ArrayMultiply(width, p.columns);
    const auto bytes = ArrayMultiply(p.lane_elements, sizeof(T));
    const auto extra = ArraySizeAdd(
        external, ArraySizeAdd(ArrayMultiply(block, sizeof(T)),
                               ArrayMultiply(cache, sizeof(double))));
    const auto lanes = 1 + (available - bytes) / ArraySizeAdd(bytes, extra);
    p.team = DFFactorLayout::RowsTeam(std::min(end - begin, lanes), execution,
                                      bytes, available);
    const auto workers = as<std::size_t>(p.team.outer_workers);
    p.panels.Add(std::array{workers, p.lane_elements});
    p.panels.Add(std::array{workers - 1, block}, alignof(T));
    p.cache_elements = ArrayMultiply(workers - 1, cache);
    p.external_bytes = ArrayMultiply(workers - 1, external);
    ArrayRequire(p.Bytes() <= available, ArrayErrorCode::kWorkspace);
    return p;
  }
};

// Only shell geometry is frozen here. Re-evaluate the layout at the retained
// metric rank and cut the same prefix for the actual communicator.
template <std::size_t shells>
class DFPlan {
 public:
  template <std::size_t atoms>
  explicit constexpr DFPlan(const MoleSpec<atoms>& spec,
                            std::string_view auxiliary = {},
                            DFSpace space = DFSpace::kSpherical)
      : space_(space) {
    auxiliary_ = AuxiliaryBasis::Prepare<atoms, shells>(spec, auxiliary);
    const auto rep = space == DFSpace::kCartesian
                         ? AoRepresentation::kCartesian
                         : AoRepresentation::kSpherical;
    auto h = 0UZ;
    spec.ForEachShell([&](const auto& radial) {
      ArrayRequire(h < shells, ArrayErrorCode::kShape);
      max_l_ = std::max(max_l_, radial.l);
      offsets_[h + 1] = ArraySizeAdd(
          offsets_[h], ArrayMultiply(radial.nctr, AngularSize(radial.l, rep)));
      prefix_[h + 1] = DFRowEnd(prefix_[h], offsets_[h], offsets_[h + 1]);
      ++h;
    });
    ArrayRequire(h == shells && h > 0, ArrayErrorCode::kShape);
    (void)Factors();
  }
  constexpr std::size_t AuxiliaryCount() const {
    return auxiliary_.layout.nao[space_ == DFSpace::kCartesian ? 0UZ : 1UZ];
  }
  constexpr DFSpace Space() const {
    return space_;
  }
  constexpr const AuxiliaryBasis::Prepared<shells>& Auxiliary() const& {
    return auxiliary_;
  }
  constexpr const AuxiliaryBasis::Prepared<shells>& Auxiliary() const&& =
      delete;
  constexpr DFFactorLayout Factors() const {
    return Factors(AuxiliaryCount());
  }
  constexpr DFFactorLayout Factors(std::size_t retained) const {
    ArrayRequire(retained <= AuxiliaryCount(), ArrayErrorCode::kShape);
    return DFFactorLayout::Prepare(space_, offsets_.back(), retained);
  }
  constexpr std::size_t MetricBytes(bool root = true) const {
    return DFFactorLayout::MetricBytes(AuxiliaryCount(), root);
  }
  constexpr std::size_t SpinorScratch() const {
    return DFFactorLayout::SpinorScratch(space_, offsets_.back());
  }
  constexpr MemoryFootprint Memory(std::size_t retained, std::size_t owner = 0,
                                   std::size_t ranks = 1) const {
    ArrayRequire(owner < ranks, ArrayErrorCode::kBounds);
    const auto active = DFFactorLayout::Cut(prefix_, shells, ranks, owner) !=
                        DFFactorLayout::Cut(prefix_, shells, ranks, owner + 1);
    const auto factors =
        DFFactorLayout::Memory(space_, offsets_.back(), AuxiliaryCount(),
                               retained, owner == 0, active);
    const MemoryFootprint aux{auxiliary_.resident_bytes, auxiliary_.peak_bytes};
    return {factors.resident, aux.Then(factors).peak};
  }
  // Sum of useful payload received by the other ranks, excluding protocol
  // metadata. SS sends two complex columns per spatial row before coupling.
  constexpr std::size_t CommunicationBytes(std::size_t retained,
                                           std::size_t ranks) const {
    ArrayRequire(ranks && retained && retained <= AuxiliaryCount(),
                 ArrayErrorCode::kShape);
    if (ranks == 1) {
      return 0;
    }
    const auto width =
        sizeof(double) + (space_ == DFSpace::kDirac || space_ == DFSpace::kRkb
                              ? 2 * sizeof(std::complex<double>)
                              : 0UZ);
    const auto per_row =
        ArraySizeAdd(ArrayMultiply(AuxiliaryCount(), sizeof(double)),
                     ArrayMultiply(prefix_.back(), width));
    return ArrayMultiply(
        ranks - 1,
        ArraySizeAdd(sizeof(std::size_t), ArrayMultiply(retained, per_row)));
  }
  // Remaining bytes after the gauge, factors and first source workspace.
  template <AO2MOScalar T>
  constexpr DFRowPlan<T> Panel(std::size_t owner, std::size_t ranks,
                               std::size_t retained, std::size_t available,
                               EinsumExecutionPolicy execution = {},
                               std::size_t block = 0, std::size_t cache = 0,
                               std::size_t external = 0) const {
    ArrayRequire(owner < ranks, ArrayErrorCode::kBounds);
    if constexpr (!std::same_as<T, double>) {
      ArrayRequire(space_ == DFSpace::kRkb || space_ == DFSpace::kDirac,
                   ArrayErrorCode::kLayout);
    }
    return DFRowPlan<T>::Prepare(
        DFFactorLayout::Cut(prefix_, shells, ranks, owner),
        DFFactorLayout::Cut(prefix_, shells, ranks, owner + 1), offsets_,
        AuxiliaryCount(), retained, available, execution, block, cache,
        external);
  }
  constexpr std::span<const std::size_t> Rows() const& {
    return prefix_;
  }
  constexpr std::span<const std::size_t> Rows() const&& = delete;

 private:
  friend class DF;
  AuxiliaryBasis::Prepared<shells> auxiliary_{};
  DFSpace space_;
  std::uint32_t max_l_ = 0;
  std::array<std::size_t, shells + 1> offsets_{}, prefix_{};
};

// Explicit, immutable after Build. Methods snapshot the bound Mole, sharing
// the same factor storage and the original molecular memory budget.
class DF {
  using C = std::complex<double>;
  struct Storage {
    Storage(const MoleOwner& owner, std::size_t bytes)
        : budget(owner.GetAllocator(), owner.AvailableBytes(bytes)) {}
    BudgetAllocator<> budget;
    CoulombFactors factors;
    std::optional<CoulombCholesky> cd;
    std::optional<SpinorCoulombCholesky> rkb;
    Buffer<double> spatial;
    Buffer<C> large, small;
  };

 public:
  explicit DF(const Mole& molecule)
      : molecule_(
            molecule.WithGeometry(molecule.View().centers, LengthUnit::kBohr)) {
    molecule_.coulomb_.reset();
  }

  // Empty selects the local BSE catalog first. "autoaux" forces generation.
  DF& Build(AuxiliaryBasis::Request auxiliary = {},
            DFSpace space = DFSpace::kSpherical, double cutoff = 1e-10,
            EinsumExecutionPolicy execution = {}) & {
    const AuxiliaryBasis basis(molecule_, auxiliary);
    return BuildRI(nullptr, basis.molecule_, space, cutoff, execution);
  }
  DF& Build(MoleView auxiliary, DFSpace space = DFSpace::kSpherical,
            double cutoff = 1e-10, EinsumExecutionPolicy execution = {}) & {
    return BuildRI(nullptr, auxiliary, space, cutoff, execution);
  }
  DF& Build(ExecutionContext& context, AuxiliaryBasis::Request auxiliary = {},
            DFSpace space = DFSpace::kSpherical, double cutoff = 1e-10) & {
    std::optional<AuxiliaryBasis> basis;
    context.Validate([&] { basis.emplace(molecule_, auxiliary); });
    return BuildRI(&context, basis->molecule_, space, cutoff,
                   EinsumPolicyFor(context.Policy()));
  }
  DF& Build(ExecutionContext& context, MoleView auxiliary,
            DFSpace space = DFSpace::kSpherical, double cutoff = 1e-10) & {
    return BuildRI(&context, auxiliary, space, cutoff,
                   EinsumPolicyFor(context.Policy()));
  }

  template <std::size_t shells>
  DF& Build(const DFPlan<shells>& plan, double cutoff = 1e-10,
            EinsumExecutionPolicy execution = {}) & {
    return BuildPlanned(nullptr, plan, cutoff, execution);
  }
  template <std::size_t shells>
  DF& Build(ExecutionContext& context, const DFPlan<shells>& plan,
            double cutoff = 1e-10) & {
    return BuildPlanned(&context, plan, cutoff,
                        EinsumPolicyFor(context.Policy()));
  }

  DF& BuildCD(double tolerance = 1e-8, DFSpace space = DFSpace::kSpherical,
              GtoBackend backend = kGtoBackend,
              double light_speed = DiracOptions{}.light_speed) & {
    return BuildCDImpl(nullptr, tolerance, space, backend, light_speed);
  }
  DF& BuildCD(ExecutionContext& context, double tolerance = 1e-8,
              DFSpace space = DFSpace::kSpherical,
              GtoBackend backend = kGtoBackend,
              double light_speed = DiracOptions{}.light_speed) & {
    return BuildCDImpl(&context, tolerance, space, backend, light_speed);
  }

  const Mole& Molecule() const& {
    ArrayRequire(as<bool>(molecule_.coulomb_), ArrayErrorCode::kLayout);
    return molecule_;
  }
  const Mole& Molecule() const&& = delete;
  const CoulombFactors& Factors() const& {
    return *Molecule().View().coulomb;
  }
  const CoulombFactors& Factors() const&& = delete;
  std::size_t GetNAux() const {
    return Factors().Rank();
  }
  double MaxResidual() const {
    ArrayRequire(molecule_.coulomb_ && residual_.has_value(),
                 ArrayErrorCode::kLayout);
    return *residual_;
  }

  template <class T>
  void GetJKInto(NDArray<const T, 2> density, NDArray<T, 2> j, NDArray<T, 2> k,
                 EinsumExecutionPolicy execution = {}) const {
    const auto& f = Factors();
    const auto run = [&]<class A>(AoRepresentation rep) {
      GtoRequest request(kGtoBackend, GtoOperator::kCoulomb, rep);
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      WithJK<A, T>(
          Molecule(), request, JKAlgorithm::kInCore, GtoSymmetry::kS1, 1,
          [&](const AOFrame& frame, auto& workspace) {
            const std::array inputs{DensityView<T>{frame, density}};
            const std::array outputs{JKOutput<T>{j, k}};
            workspace.Compute(inputs, outputs);
          },
          execution, Origin().AvailableBytes());
    };
    if constexpr (std::same_as<T, C>) {
      if (!f.large.empty() && density.shape()[0] != f.frame.dimension) {
        run.template operator()<C>(AoRepresentation::kSpinor);
        return;
      }
    }
    run.template operator()<double>(f.representation);
  }

  template <DiracOptions options, RkbCoulomb coulomb>
  void GetJKInto(RkbHamiltonian<options, coulomb> hamiltonian,
                 NDArray<const C, 2> density, NDArray<C, 2> j, NDArray<C, 2> k,
                 EinsumExecutionPolicy execution = {}) const {
    GtoRequest request(kGtoBackend, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    WithJK(
        Molecule(), request, JKAlgorithm::kInCore, hamiltonian, 1,
        [&](const AOFrame& frame, auto& workspace) {
          const std::array inputs{DensityView<C>{frame, density}};
          const std::array outputs{JKOutput<C>{j, k}};
          workspace.Compute(inputs, outputs);
        },
        execution, Origin().AvailableBytes());
  }

  template <AO2MOScalar T>
  void AO2MOInto(const AO2MORequest<T, T, T, T>& request, NDArray<T, 4> output,
                 EinsumExecutionPolicy execution = {}) const {
    AO2MOFittedInto(Molecule().View(), request, output, Origin(),
                    Origin().AvailableBytes(), execution);
  }

 private:
  DF& BuildCDImpl(ExecutionContext* context, double tolerance, DFSpace space,
                  GtoBackend backend, double light_speed) {
    std::shared_ptr<Storage> data;
    CollectivePhase(context, [&] {
      data = Prepare(space, tolerance,
                     context ? context->MemoryLimit() : kMaxAllocation);
      auto& f = data->factors;
      ArrayRequire(std::isfinite(light_speed) && light_speed > 0,
                   ArrayErrorCode::kNumeric);
      BasisHash cd;
      cd.Text("ao-pivoted-cholesky");
      cd.Word(as<std::uint64_t>(backend));
      cd.Word(std::bit_cast<std::uint64_t>(light_speed));
      f.identity = Identity(space, tolerance, cd.Finish());
    });
    auto& f = data->factors;
    if (context && context->Size() > 1) {
      context->MatchWords(
          std::bit_cast<std::array<std::uint64_t, 4>>(f.identity));
    }
    const auto alloc = data->budget.GetAllocator();
    if (space == DFSpace::kRkb || space == DFSpace::kDirac) {
      data->rkb.emplace(molecule_, backend, tolerance, alloc,
                        alloc.AvailableBytes(), true, .5 / light_speed,
                        context);
      f.rank = data->rkb->Factors().shape()[0];
      f.large = data->rkb->Factors().Storage();
      f.small = data->rkb->SmallFactors().Storage();
    } else {
      data->cd.emplace(molecule_, f.representation, backend, tolerance, alloc,
                       alloc.AvailableBytes(), context);
      f.rank = data->cd->Factors().shape()[0];
      f.spatial = data->cd->Factors().Storage();
    }
    return Publish(
        std::move(data), space,
        context ? EinsumPolicyFor(context->Policy()) : EinsumExecutionPolicy{},
        context);
  }

  template <std::size_t shells>
  DF& BuildPlanned(ExecutionContext* context, const DFPlan<shells>& plan,
                   double cutoff, EinsumExecutionPolicy execution) {
    std::optional<AuxiliaryBasis> basis;
    CollectivePhase(context, [&] {
      const auto rep = plan.space_ == DFSpace::kCartesian ? 0UZ : 1UZ;
      ArrayRequire(plan.max_l_ == molecule_.View().layout.counts.max_l &&
                       std::ranges::equal(plan.offsets_,
                                          molecule_.View().layout.ao_loc[rep]),
                   ArrayErrorCode::kLayout);
      plan.Memory(1, context ? as<std::size_t>(context->Rank()) : 0UZ,
                  context ? as<std::size_t>(context->Size()) : 1UZ)
          .Require(molecule_.AvailableBytes(context ? context->MemoryLimit()
                                                    : kMaxAllocation));
      basis.emplace(plan.auxiliary_, molecule_);
    });
    return BuildRI(context, basis->molecule_, plan.space_, cutoff, execution,
                   plan.Rows());
  }

  DF& BuildRI(ExecutionContext* context, const auto& auxiliary, DFSpace space,
              double cutoff, EinsumExecutionPolicy execution,
              std::span<const std::size_t> rows = {}) {
    std::shared_ptr<Storage> data;
    std::size_t m = 0;
    CollectivePhase(context, [&] {
      data = Prepare(space, cutoff,
                     context ? context->MemoryLimit() : kMaxAllocation);
      auto& f = data->factors;
      const auto aux = [&] {
        if constexpr (std::same_as<std::remove_cvref_t<decltype(auxiliary)>,
                                   Mole>) {
          return MakeAOFrame(auxiliary.View(), f.representation);
        } else {
          return MakeAOFrame(auxiliary, f.representation);
        }
      }();
      ArrayRequire(aux.dimension > 0, ArrayErrorCode::kShape);
      BasisHash ri;
#ifdef AUTOQC_USE_LIBCINT
      ri.Text("ri-libcint");
#else
      ri.Text("ri-mdgint");
#endif
      for (auto byte : aux.identity) {
        ri.Byte(byte);
      }
      f.identity = Identity(space, cutoff, ri.Finish());
      m = aux.dimension;
      DFFactorLayout::Memory(space, f.frame.dimension, m, 1,
                             !context || context->Rank() == 0,
                             !context || context->Size() == 1)
          .Require(data->budget.AvailableBytes());
    });
    if (context && context->Size() > 1) {
      context->MatchWords(
          std::bit_cast<std::array<std::uint64_t, 4>>(data->factors.identity));
    }
    const auto make = [&]<AoRepresentation rep>() {
#if defined(AUTOQC_USE_LIBCINT) || defined(AUTOQC_USE_MD)
      const auto owner = molecule_.ResourceOwner();
      const auto alloc = data->budget.GetAllocator();
      std::optional<decltype(owner->ReserveExternalBytes(0))> reserved;
      BudgetAllocator<>::Reservation external;
      const auto reserve = [&](std::size_t bytes) {
        auto guard = data->budget.ReserveBytes(bytes);
        ArrayRequire(as<bool>(guard), ArrayErrorCode::kWorkspace);
        external = std::move(guard).Value();
        reserved.emplace(owner->ReserveExternalBytes(bytes));
      };
#ifdef AUTOQC_USE_LIBCINT
      std::optional<GtoDFWorkspace<rep>> source;
      CollectivePhase(context, [&] {
        source.emplace(molecule_, auxiliary, alloc, alloc.AvailableBytes(), 0,
                       reserve);
      });
#else
      std::optional<MDDFWorkspace<rep>> source;
      CollectivePhase(context, [&] {
        source.emplace(molecule_, auxiliary, alloc, alloc.AvailableBytes(),
                       reserve);
      });
#endif
      Fit<rep>(*data, *source, space, m, cutoff, execution, context, rows);
#else
      ArrayRequire(false, ArrayErrorCode::kBackend);
#endif
    };
    if (space == DFSpace::kCartesian) {
      make.template operator()<AoRepresentation::kCartesian>();
    } else {
      make.template operator()<AoRepresentation::kSpherical>();
    }
    return Publish(std::move(data), space, execution, context);
  }

  Allocator Origin() const {
    return molecule_.GetAllocator();
  }
  BasisDigest Identity(DFSpace space, double cutoff,
                       const BasisDigest& source) const {
    BasisHash hash;
    hash.Text("autoqc-coulomb-factors-v1");
    for (auto byte : molecule_.View().state_hash) {
      hash.Byte(byte);
    }
    for (auto byte : source) {
      hash.Byte(byte);
    }
    hash.Word(as<std::uint64_t>(space));
    hash.Word(std::bit_cast<std::uint64_t>(cutoff));
    return hash.Finish();
  }
  std::shared_ptr<Storage> Prepare(DFSpace space, double cutoff,
                                   std::size_t limit = kMaxAllocation) const {
    ArrayRequire(!molecule_.coulomb_ && space <= DFSpace::kDirac,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(cutoff) && cutoff > 0, ArrayErrorCode::kNumeric);
    auto data = std::allocate_shared<Storage>(
        ResourceAllocator<Storage, std::shared_ptr<const MoleOwner>>(
            Origin(), molecule_.ResourceOwner()),
        *molecule_.ResourceOwner(), limit);
    auto& f = data->factors;
    f.representation = space == DFSpace::kCartesian
                           ? AoRepresentation::kCartesian
                           : AoRepresentation::kSpherical;
    f.frame = MakeAOFrame(molecule_.View(), f.representation);
    ArrayRequire(f.frame.dimension > 0, ArrayErrorCode::kShape);
    return data;
  }

  template <class T>
  static std::span<T> AllocateFactors(Buffer<T>& backing, Allocator alloc,
                                      std::size_t rank, std::size_t cols,
                                      EinsumExecutionPolicy execution) {
    ArrayRequire(rank && cols, ArrayErrorCode::kShape);
    const auto team =
        DFFactorLayout::RowsTeam(rank, execution, 0, kMaxAllocation);
    auto memory = Buffer<T>::CreateParallel(alloc, ArrayMultiply(rank, cols),
                                            team.outer_workers);
    ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
    backing = std::move(memory).Value();
    return backing.Span();
  }
  // For a real auxiliary function, the upper quaternion pair of
  // (a,b) = (alpha-alpha,alpha-beta) is (conj(a),-b).
  template <class T>
  static void CompletePair(T* out, std::size_t n, std::size_t i, std::size_t j,
                           T value) {
    if constexpr (std::same_as<T, C>) {
      out[(j / 2) * n + 2 * i + j % 2] = j % 2 ? -value : std::conj(value);
    } else {
      out[j * n + i] = value;
    }
  }
  // Each rank owns lower shell rows and their conjugate images. Splitting
  // a row into smaller panels does not change its owner or its AO order.
  template <class T, class Source>
  void FitRows(Source& source, NDArray<const double, 2> transform,
               std::span<T> output, EinsumExecutionPolicy execution,
               BudgetAllocator<>& budget, std::span<const std::size_t> prefix,
               std::size_t begin, std::size_t end_shell) {
    constexpr bool spinor = std::same_as<T, C>;
    constexpr auto step = spinor ? 2UZ : 1UZ;
    const auto offsets = source.PrimaryOffsets();
    const auto n = ArrayMultiply(step, offsets.back()),
               square = ArrayMultiply(n, n);
    const auto rank = transform.shape()[0], m = transform.shape()[1];
    const auto tasks = end_shell - begin;
    if (!tasks) {
      return;
    }
    // Lane zero borrows the source's existing shell scratch. The metric
    // and spinor-cache queries have finished before the worker team starts.
    std::span<T> first_block;
    std::span<double> first_cache;
    std::size_t external = 0;
#ifdef AUTOQC_USE_LIBCINT
    if constexpr (spinor) {
      first_block = source.spinor_block_.Span();
      first_cache = source.spinor_cache_.Span();
    } else {
      first_block = source.block_.Span();
      first_cache = source.cache_.Span();
    }
#else
    external = source.result_bytes_;
#endif
    const auto block = first_block.size(), cache = first_cache.size();
    const auto allocator = budget.GetAllocator();
    const auto layout = DFRowPlan<T>::Prepare(
        begin, end_shell, offsets, m, rank, allocator.AvailableBytes(),
        execution, block, cache, external);
    const auto columns = layout.columns, data = layout.lane_elements,
               additional = layout.external_bytes;
    const auto reserved =
        molecule_.ResourceOwner()->ReserveExternalBytes(additional);
    auto ext = budget.ReserveBytes(additional);
    ArrayRequire(bool(ext), ArrayErrorCode::kWorkspace);
    const auto total = layout.panels.offsets[1];
    auto panels = GtoAllocate<T>(allocator, layout.panels.elements);
    auto scratch = GtoAllocate<double>(allocator, layout.cache_elements);
    ParallelForTasks(
        tasks, layout.team, execution.blas,
        [&](int lane, int, auto inner, auto next) {
          const BlasThreadScope threads(
              execution.blas.local_thread_override ? inner.max_threads : 0);
          const auto id = as<std::size_t>(lane);
          const auto panel = panels.Span().subspan(id * data, data);
          const auto temp = id ? scratch.Span().subspan((id - 1) * cache, cache)
                               : first_cache;
          const auto shell_block =
              id ? panels.Span().subspan(total + (id - 1) * block, block)
                 : first_block;
          while (const auto task = next()) {
            const auto shell = end_shell - 1 - *task;
            const auto first = step * offsets[shell],
                       end = step * offsets[shell + 1];
            const auto lo = offsets[shell] * end, hi = offsets[shell + 1] * end;
            for (auto pos = lo; pos < hi;) {
              const auto count = std::min(hi - pos, columns);
              const NDArray<T, 2> raw(panel.first(m * count), {m, count});
              source.template ReadPairs<spinor>(
                  pos, end, raw, spinor, temp.data(), shell_block.data());
              // A real metric acts independently on interleaved real and
              // imaginary parts.
              const auto fitted = panel.subspan(m * count, rank * count);
              MatmulInto(inner, transform,
                         NDArray<const double, 2>(
                             ArrayRealStorage(panel.first(m * count)),
                             {m, step * count}),
                         NDArray<double, 2>(ArrayRealStorage(fitted),
                                            {rank, step * count}));
              for (std::size_t q = 0; q < rank; ++q) {
                const auto* src = fitted.data() + q * count;
                if (!prefix.empty()) {
                  std::copy_n(src, count,
                              output.data() + q * square +
                                  step * prefix[shell] + (pos - lo));
                  continue;
                }
                auto* dst = output.data() + q * square;
                for (auto i = 0UZ; i < count;) {
                  const auto mu = (pos + i) / end, nu = (pos + i) % end;
                  const auto length = std::min(end - nu, count - i);
                  std::copy_n(src + i, length, dst + mu * n + nu);
                  for (auto j = nu; j < std::min(nu + length, first); ++j) {
                    CompletePair(dst, n, mu, j, src[i + (j - nu)]);
                  }
                  i += length;
                }
              }
              pos += count;
            }
          }
        });
  }

  template <AoRepresentation rep, class Source>
  void Fit(Storage& data, Source& source, DFSpace space, std::size_t m,
           double cutoff, EinsumExecutionPolicy execution,
           ExecutionContext* context, std::span<const std::size_t> rows) {
    auto& f = data.factors;
    const auto pairs = ArrayMultiply(f.frame.dimension, f.frame.dimension);
    const auto alloc = data.budget.GetAllocator();
    Buffer<double> gauge;
    // A single eigensolve fixes the same auxiliary gauge even for
    // degenerate eigenvalues. Reuse the input matrix for the transform.
    CollectivePhase(context, [&] {
      ArrayRequire(execution.max_threads > 0, ArrayErrorCode::kThread);
      ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                       BlasCapabilitiesCompatible(execution.blas),
                   ArrayErrorCode::kBackend);
      const bool root = !context || context->Rank() == 0;
      const auto count = ArrayMultiply(m, m);
      const auto bytes = DFFactorLayout::MetricBytes(m, root);
      ArrayRequire(bytes <= alloc.AvailableBytes(), ArrayErrorCode::kWorkspace);
      gauge = GtoAllocate<double>(alloc, count);
      if (root) {
        const NDArray<double, 2> matrix(gauge.Span(), {m, m});
        source.MetricInto(matrix);
        f.rank =
            AO2MOMetricWorkspace<double>::TransformInto(
                matrix.AsConst(), gauge.Span(), alloc, alloc.AvailableBytes(),
                WhiteningOptions{.absolute_cutoff = cutoff,
                                 .relative_cutoff = 0})
                .rank;
        ArrayRequire(f.rank != 0, ArrayErrorCode::kNumeric);
      }
    });
    const auto ranks = context ? as<std::size_t>(context->Size()) : 1UZ;
    const auto owner = context ? as<std::size_t>(context->Rank()) : 0UZ;
    if (ranks > 1) {
      context->Broadcast(std::span(&f.rank, 1), 0);
      context->Broadcast(gauge.Span().first(f.rank * m), 0);
    }
    const NDArray<const double, 2> transform(gauge.Span(), {f.rank, m});
    const auto offsets = source.PrimaryOffsets();
    Buffer<std::size_t> prefix;
    const auto cut = [&](std::size_t boundary) {
      return DFFactorLayout::Cut(rows, offsets.size() - 1, ranks, boundary);
    };
    std::size_t first_shell = 0, last_shell = 0;
    CollectivePhase(context, [&] {
      const auto plan = DFFactorLayout::Prepare(space, offsets.back(), f.rank);
      const auto scratch = plan.SpinorScratch(space, offsets.back());
      ArrayRequire(ArraySizeAdd(plan.Bytes(), scratch) <= data.budget.Limit(),
                   ArrayErrorCode::kWorkspace);
      if (ranks == 1) {
        rows = {};
      } else if (rows.empty()) {
        prefix = GtoAllocate<std::size_t>(alloc, offsets.size());
        auto sums = prefix.Span();
        sums.front() = 0;
        for (auto h = 1UZ; h < sums.size(); ++h) {
          sums[h] = DFRowEnd(sums[h - 1], offsets[h - 1], offsets[h]);
        }
        rows = sums;
      }
      if constexpr (rep == AoRepresentation::kSpherical &&
                    requires { source.PrepareSpinor(); }) {
        if (plan.small.elements) {
          source.PrepareSpinor();
        }
      }
      first_shell = cut(owner);
      last_shell = cut(owner + 1);
      ArrayRequire(plan.FitBytes(m, f.rank, first_shell != last_shell) <=
                       alloc.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
    });
    const auto fill = [&]<class T>(Buffer<T>& storage, std::size_t columns) {
      constexpr auto step = std::same_as<T, double> ? 1UZ : 2UZ;
      std::span<T> buffer;
      CollectivePhase(context, [&] {
        buffer = AllocateFactors<T>(storage, alloc, f.rank, columns, execution);
        FitRows(source, transform, buffer, execution, data.budget, rows,
                first_shell, last_shell);
      });
      if (ranks > 1) {
        const auto n = step * offsets.back();
        ShareFittedRows(*context, alloc, buffer, f.rank, columns,
                        [&](auto r) { return step * rows[cut(r)]; });
        // Expand backwards inside each independently writable Q plane.
        context->ForEach(f.rank, [&](std::size_t q, WorkerContext) {
          auto* out = buffer.data() + q * columns;
          for (auto h = rows.size() - 1; h > 0; --h) {
            const auto end = step * offsets[h], first = offsets[h - 1];
            for (auto i = offsets[h]; i-- > first;) {
              const auto* src = out + step * rows[h - 1] + (i - first) * end;
              if (src != out + i * n) {
                std::copy_backward(src, src + end, out + i * n + end);
              }
            }
          }
          for (auto h = 1UZ; h < rows.size(); ++h) {
            const auto first = step * offsets[h - 1];
            for (auto i = offsets[h - 1]; i < offsets[h]; ++i) {
              for (auto j = 0UZ; j < first; ++j) {
                CompletePair(out, n, i, j, out[i * n + j]);
              }
            }
          }
        });
      }
      return buffer;
    };
    f.spatial = fill(data.spatial, pairs);
    if constexpr (rep == AoRepresentation::kSpherical) {
      if (space == DFSpace::kRkb || space == DFSpace::kDirac) {
        // Stage the independent SS row in the future LL buffer, then
        // couple it in Spinors before filling LL. No extra factor array.
        fill(data.large, ArrayMultiply(pairs, 4));
      }
    }
  }

  // The spin-free SS pair is the scalar Pauli component in the uncoupled
  // frame. It shares the LL/SS auxiliary gauge even for joint RKB pivots.
  void Spinors(Storage& data, DFSpace space,
               EinsumExecutionPolicy execution) const {
    auto& f = data.factors;
    const auto alloc = data.budget.GetAllocator();
    const auto n = f.frame.dimension, m = ArrayMultiply(2, n),
               square = ArrayMultiply(m, m);
    enum class Action : std::uint8_t { kExpand, kTrace, kPauli };
    const bool joint = f.spatial.empty();
    std::span<C> large, spin_free, coupled;
    std::span<double> spatial;
    const auto layout = DFFactorLayout::Prepare(space, n, f.rank);
    const auto stored = ArraySizeAdd(
        f.spatial.size_bytes(),
        joint ? ArraySizeAdd(f.large.size_bytes(), f.small.size_bytes())
              : ArrayMultiply(data.large.Size(), sizeof(C)));
    ArrayRequire(stored <= layout.Bytes() &&
                     ArraySizeAdd(layout.Bytes() - stored,
                                  layout.SpinorScratch(space, n, joint)) <=
                         alloc.AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    if (joint) {
      spatial = AllocateFactors<double>(data.spatial, alloc, f.rank, square / 4,
                                        execution);
      f.spatial = spatial;
    } else if (data.large.Size()) {
      const auto storage = AllocateFactors<C>(
          data.small, alloc, f.rank, layout.small.elements / f.rank, execution);
      coupled = layout.small.Bind(storage, 0);
      if (space == DFSpace::kRkb) {
        spin_free = layout.small.Bind(storage, 1);
      }
      large = data.large.Span();
      f.small = coupled;
      f.large = large;
    } else {
      large = AllocateFactors<C>(data.large, alloc, f.rank, square, execution);
      f.large = large;
    }
    if (space == DFSpace::kRkb) {
      if (joint) {
        spin_free =
            AllocateFactors<C>(data.small, alloc, f.rank, square, execution);
      }
      f.spin_free = spin_free;
    }
    const GtoSpinorTransform support(molecule_.View(), alloc);
    const auto forward = support.Forward(), backward = support.Adjoint();
    f.large_from_spatial = !joint;
    auto order = GtoAllocate<std::size_t>(alloc, joint ? 0 : m);
    if (!joint) {
      SpinorKramersOrderInto(molecule_.View(), order.Span());
    }
    const auto partner = order.Span();
    const auto stride =
        joint || !spin_free.empty() ? ArraySizeAdd(m, square / 4) : m;
    const auto team = DFFactorLayout::RowsTeam(f.rank, execution,
                                               ArrayMultiply(stride, sizeof(C)),
                                               alloc.AvailableBytes());
    auto work = GtoAllocate<C>(
        alloc, ArrayMultiply(as<std::size_t>(team.outer_workers), stride));
    ParallelForTasks(
        f.rank, team, execution.blas, [&](int w, int, auto, auto next) {
          const auto part =
              work.Span().subspan(as<std::size_t>(w) * stride, stride);
          const BlasThreadScope threads(
              execution.blas.local_thread_override ? team.inner_threads : 0);
          while (const auto task = next()) {
            const auto q = *task;
            auto* scalar = part.data() + m;
            // The uncoupled scalar operator has only two identical spin blocks.
            // For the inverse transform only their trace is needed.
            const auto transform = [&]<Action action>(const auto* src, C* dst) {
              constexpr bool expand = action != Action::kTrace;
              const auto rows = expand ? backward : forward;
              const auto width = expand ? n : m;
              // Real scalar and Pauli rows commute with time reversal. The
              // inverse trace and general complex input need both partners.
              constexpr bool pair =
                  action == Action::kPauli ||
                  (action == Action::kExpand &&
                   std::is_same_v<std::remove_cvref_t<decltype(*src)>, double>);
              auto* temp = part.data();
              // Finite angular coefficients. Keep the Cartesian products
              // visible to the vectorizer in the interleaved Pauli loop.
              const auto product = [](C a, C b) {
                return C{a.real() * b.real() - a.imag() * b.imag(),
                         a.real() * b.imag() + a.imag() * b.real()};
              };
              for (auto ii = 0UZ; ii < (pair ? n : m); ++ii) {
                const auto i = pair ? partner[ii] : ii;
                const auto& row = rows[i];
                std::fill_n(temp, m, C{});
                for (auto k = 0UZ; k < row.count; ++k) {
                  const auto h = row.index[k];
                  if constexpr (action == Action::kPauli) {
                    const auto* from = src + (h % n) * m;
                    const auto z = row.value[k];
                    if (h < n) {
                      for (auto j = 0UZ; j < n; ++j) {
                        temp[j] += product(z, from[2 * j]);
                        temp[j + n] += product(z, from[2 * j + 1]);
                      }
                    } else {
                      // The beta row is (-conj(b),conj(a)).
                      for (auto j = 0UZ; j < n; ++j) {
                        temp[j] -= product(z, std::conj(from[2 * j + 1]));
                        temp[j + n] += product(z, std::conj(from[2 * j]));
                      }
                    }
                  } else {
                    const auto* from = src + (h % width) * width;
                    auto* to = temp + (h / width) * width;
                    const auto add = [&](auto z) {
                      for (auto j = 0UZ; j < width; ++j) {
                        to[j] += z * from[j];
                      }
                    };
                    auto z = row.value[k];
                    if (z.imag() == 0.) {
                      add(z.real());
                    } else {
                      add(z);
                    }
                  }
                }
                const auto eval = [&](auto j) {
                  const auto& col = rows[j];
                  C sum{};
                  for (auto k = 0UZ; k < col.count; ++k) {
                    sum += product(temp[col.index[k]], std::conj(col.value[k]));
                  }
                  return sum;
                };
                if constexpr (pair) {
                  auto* r = dst + i * m;
                  auto* t = dst + partner[n + ii] * m;
                  for (auto j = 0UZ; j < n; ++j) {
                    const auto a = partner[j], b = partner[n + j];
                    const auto x = eval(a), y = eval(b);
                    r[a] = x;
                    r[b] = y;
                    t[a] = -std::conj(y);
                    t[b] = std::conj(x);
                  }
                } else {
                  const auto first = expand || i < n ? 0UZ : n;
                  const auto last = expand ? m : first + n;
                  for (auto j = first; j < last; ++j) {
                    const auto sum = eval(j);
                    if constexpr (expand) {
                      dst[i * m + j] = sum;
                    } else if (i < n) {
                      dst[i * n + j] = .5 * sum;
                    } else {
                      dst[(i - n) * n + j - n] += .5 * sum;
                    }
                  }
                }
              }
            };
            if (!coupled.empty()) {
              const auto* raw = large.data() + q * square;
              transform.template operator()<Action::kPauli>(
                  raw, coupled.data() + q * square);
              if (!spin_free.empty()) {
                for (auto k = 0UZ; k < n * n; ++k) {
                  scalar[k] = raw[2 * k].real();
                }
              }
            }
            if (joint) {
              transform.template operator()<Action::kTrace>(
                  f.large.data() + q * square, scalar);
              for (auto k = 0UZ; k < n * n; ++k) {
                spatial.data()[q * n * n + k] = scalar[k].real();
              }
            } else {
              transform.template operator()<Action::kExpand>(
                  f.spatial.data() + q * n * n, large.data() + q * square);
            }
            if (!spin_free.empty()) {
              if (joint) {
                transform.template operator()<Action::kTrace>(
                    f.small.data() + q * square, scalar);
              }
              transform.template operator()<Action::kExpand>(
                  scalar, spin_free.data() + q * square);
            }
          }
        });
  }
  DF& Publish(std::shared_ptr<Storage> data, DFSpace space,
              EinsumExecutionPolicy execution = {},
              ExecutionContext* context = nullptr) {
    ArrayRequire(data->factors.rank != 0, ArrayErrorCode::kNumeric);
    if (space == DFSpace::kSpinor || space == DFSpace::kRkb ||
        space == DFSpace::kDirac) {
      CollectivePhase(context, [&] { Spinors(*data, space, execution); });
    }
    if (data->rkb) {
      residual_ = data->rkb->MaxResidual();
    } else if (data->cd) {
      residual_ = data->cd->MaxResidual();
    }
    const auto* view = &data->factors;
    molecule_.coulomb_ =
        std::shared_ptr<const CoulombFactors>(std::move(data), view);
    return *this;
  }
  Mole molecule_;
  std::optional<double> residual_;
};
}  // namespace autoqc
#endif  // AUTOQC_DF_HPP
