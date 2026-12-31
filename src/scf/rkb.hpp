#ifndef AUTOQC_SCF_RKB_HPP
#define AUTOQC_SCF_RKB_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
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
#include <vector>

#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/jk.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/einsum.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"

namespace autoqc {

enum class DiracInteraction : std::uint8_t { kCoulomb, kGaunt, kBreit };
// Operator-level scalar derivatives, not a projection of the resulting Fock.
enum class RkbCoulomb : std::uint8_t { kFull, kSpinFree };
// kSSSS executes every term retained by DiracOptions; earlier levels stage it.
enum class DiracCoulombLevel : std::uint8_t { kLLLL, kSSLL, kSSSS };
struct DiracOptions {
  double light_speed = 137.03599967994;
  DiracInteraction interaction = DiracInteraction::kCoulomb;
  // Omission changes the Hamiltonian; no energy-only correction is implicit.
  bool with_ssss = true;
  bool operator==(const DiracOptions&) const = default;
  double SmallScale() const {
    ArrayRequire(interaction <= DiracInteraction::kBreit &&
                     std::isfinite(light_speed) && light_speed > 0,
                 ArrayErrorCode::kNumeric);
    const auto scale = .5 / light_speed;
    const auto square = scale * scale;
    ArrayRequire(std::isfinite(square * square) && square * square > 0,
                 ArrayErrorCode::kNumeric);
    return scale;
  }
};

// One-time preparation, with explicit temporary allocation. Unlike JK Compute,
// this builder creates GTO plans; it is not an allocation-free iteration
// kernel.
inline AOFrame RkbOneBodyInto(MoleView molecule, GtoRequest request,
                              DiracOptions options,
                              NDArray<std::complex<double>, 2> overlap,
                              NDArray<std::complex<double>, 2> hcore,
                              Allocator allocator, ExecutionContext& context,
                              std::size_t byte_limit = kMaxAllocation) {
  using C = std::complex<double>;
  const auto scale = options.SmallScale(), square = scale * scale;
  const auto frame = MakeAOFrame(molecule, AoRepresentation::kSpinor,
                                 AOFrameLayout::kRkb, scale);
  const auto n = frame.dimension, m = n / 2;
  ArrayRequire(request.op == GtoOperator::kOverlap &&
                   request.representation == AoRepresentation::kSpinor,
               ArrayErrorCode::kLayout);
  const std::array shape{n, n};
  for (auto output : {overlap, hcore}) {
    ArrayRequire(
        !output.IsConjugated() && std::ranges::equal(output.shape(), shape),
        ArrayErrorCode::kLayout);
    ArrayCheckOutput(output);
    CheckJKMoleculeOutput(molecule, output);
  }
  ArrayCheckOutput(overlap, hcore);
  const auto limit = std::min(byte_limit, MoleMemoryBytes(molecule.max_memory));
  const auto fixed =
      ArraySizeAdd(sizeof(std::array<std::optional<GtoPlan>, 4>),
                   ArrayMultiply(ArrayMultiply(n, n), 2 * sizeof(C)));
  ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(allocator, limit - fixed);
  const std::array operators{GtoOperator::kOverlap, GtoOperator::kSmallOverlap,
                             GtoOperator::kNuclear, GtoOperator::kSmallNuclear};
  const std::array inputs{molecule};
  for (auto op : operators) {
    request.op = op;
    const auto capability = QueryGto(request, inputs);
    ArrayRequire(capability.support == GtoSupport::kNative ||
                     capability.support == GtoSupport::kAdapted,
                 ArrayErrorCode::kBackend);
  }
  auto raw = GtoAllocate<C>(budget.GetAllocator(), ArrayMultiply(m, m));
  const NDArray<C, 2> block(raw.Span(), {m, m});
  const auto count = ArrayMultiply(n, n);
  auto result = GtoAllocate<C>(budget.GetAllocator(), ArrayMultiply(2, count));
  const NDArray<C, 2> prepared_s(result.Span().first(count), {n, n});
  const NDArray<C, 2> prepared_h(result.Span().subspan(count), {n, n});
  // Keep caller outputs intact even if a later backend or allocation fails.
  {
    std::array<std::optional<GtoPlan>, 4> prepared;
    for (std::size_t i = 0; i < operators.size(); ++i) {
      request.op = operators[i];
      prepared[i].emplace(request, molecule, GtoSymmetry::kS1,
                          budget.GetAllocator(), limit - fixed);
    }
    for (auto output : {prepared_s, prepared_h}) {
      FillInto(output, C{});
    }
    for (std::size_t i = 0; i < operators.size(); ++i) {
      const auto external = prepared[i]->ExternalMemory();
      const auto reserved = ArraySizeAdd(external.packing_payload_bytes,
                                         external.batch_payload_bytes);
      const auto live = ArraySizeAdd(fixed, budget.Stats().live_bytes);
      ArrayRequire(live <= limit && reserved <= limit - live,
                   ArrayErrorCode::kWorkspace);
      BudgetAllocator execution_budget(budget.GetAllocator(),
                                       limit - live - reserved);
      prepared[i]->Into(molecule, block.AsDynamic(),
                        execution_budget.GetAllocator(), context);
      if (i == 0) {
        CopyInto(block, SpinorBlock(prepared_s, 0, 0));
      } else if (i == 1) {
        CopyInto(block, SpinorBlock(prepared_s, 1, 1), C{square});
        CopyInto(block, SpinorBlock(prepared_h, 0, 1), C{.5});
        CopyInto(block, SpinorBlock(prepared_h, 1, 0), C{.5});
        CopyInto(block, SpinorBlock(prepared_h, 1, 1), C{-.5});
      } else if (i == 2) {
        CopyInto(block, SpinorBlock(prepared_h, 0, 0));
      } else {
        CopyInto(block, SpinorBlock(prepared_h, 1, 1), C{square}, C{1});
      }
    }
  }
  CopyInto(prepared_s, overlap);
  CopyInto(prepared_h, hcore);
  return frame;
}

// The RKB frame describes basis coordinates, not an occupied-state projector.
// Independent J/K also accepts general response densities in these coordinates.
struct RkbContraction {
  std::size_t kernel;
  std::array<std::size_t, 4> components;
  double factor;
  JKIntegralOrder order = JKIntegralOrder::kNative;
};

// Fixed-size physical metadata; typed callers evaluate this table at compile
// time.
struct RkbTermTable {
  std::array<GtoOperator, 7> operators{};
  std::array<RkbContraction, 8> terms{};
  std::size_t kernels = 0, count = 0;
  std::array<std::uint8_t, 8> mixed{};
  std::size_t mixed_count = 0;

  constexpr std::span<const std::uint8_t> Active(
      DiracCoulombLevel level) const& {
    static constexpr std::array<std::uint8_t, 8> kAll{0, 1, 2, 3, 4, 5, 6, 7};
    ArrayRequire(level <= DiracCoulombLevel::kSSSS, ArrayErrorCode::kShape);
    if (level == DiracCoulombLevel::kSSLL) {
      return {mixed.data(), mixed_count};
    }
    return {kAll.data(), level == DiracCoulombLevel::kLLLL ? 1UZ : count};
  }
  constexpr std::span<const std::uint8_t> Active(DiracCoulombLevel) const&& =
      delete;
  static constexpr RkbTermTable Make(DiracOptions options, RkbCoulomb coulomb) {
    RkbTermTable table;
    const bool sf = coulomb == RkbCoulomb::kSpinFree;
    table.operators[table.kernels++] = GtoOperator::kCoulomb;
    table.operators[table.kernels++] =
        sf ? GtoOperator::kScalarCoulombSSLL : GtoOperator::kCoulombSSLL;
    if (options.with_ssss) {
      table.operators[table.kernels++] =
          sf ? GtoOperator::kScalarCoulombSSSS : GtoOperator::kCoulombSSSS;
    }
    const auto scale = .5 / options.light_speed, square = scale * scale;
    table.terms[table.count++] = {0, {0, 0, 0, 0}, 1.};
    table.terms[table.count++] = {1, {1, 1, 0, 0}, square};
    table.terms[table.count++] = {
        1, {0, 0, 1, 1}, square, JKIntegralOrder::kPairExchange};
    if (options.with_ssss) {
      table.terms[table.count++] = {2, {1, 1, 1, 1}, square * square};
    }
    if (options.interaction != DiracInteraction::kCoulomb) {
      constexpr std::array gaunt{
          GtoOperator::kGauntLSLS, GtoOperator::kGauntLSSL,
          GtoOperator::kGauntSLLS, GtoOperator::kGauntSLSL};
      constexpr std::array breit{
          GtoOperator::kBreitLSLS, GtoOperator::kBreitLSSL,
          GtoOperator::kBreitSLLS, GtoOperator::kBreitSLSL};
      constexpr std::array<std::array<std::size_t, 4>, 4> components{
          {{0, 1, 0, 1}, {0, 1, 1, 0}, {1, 0, 0, 1}, {1, 0, 1, 0}}};
      const bool is_gaunt = options.interaction == DiracInteraction::kGaunt;
      for (std::size_t i = 0; i < 4; ++i) {
        const auto kernel = table.kernels++;
        table.operators[kernel] = is_gaunt ? gaunt[i] : breit[i];
        // Raw Breit kernels already contain -1/2; DCB never adds Gaunt again.
        table.terms[table.count++] = {kernel, components[i],
                                      is_gaunt ? -square : square};
      }
    }
    // Defer Breit with SSSS, but include Gaunt in the mixed stage.
    for (auto i = 0UZ; i < table.count; ++i) {
      const auto [a, b, c, d] = table.terms[i].components;
      if (!(a && b && c && d) &&
          (a == b || !options.with_ssss ||
           options.interaction != DiracInteraction::kBreit)) {
        table.mixed[table.mixed_count++] = as<std::uint8_t>(i);
      }
    }
    return table;
  }
};

template <DiracOptions options = DiracOptions{},
          RkbCoulomb coulomb = RkbCoulomb::kFull>
struct RkbHamiltonian {
  static_assert(options.interaction <= DiracInteraction::kBreit &&
                coulomb <= RkbCoulomb::kSpinFree && options.light_speed > 0);
  static constexpr auto kOptions = options;
  static constexpr auto kCoulomb = coulomb;
  static constexpr auto kTerms = RkbTermTable::Make(options, coulomb);
  static_assert(kTerms.terms[1].factor > 0 &&
                kTerms.terms[1].factor <= std::numeric_limits<double>::max());
};

class RkbJKPlan {
 public:
  using Scalar = std::complex<double>;
  using Term = RkbContraction;
  RkbJKPlan(MoleView molecule, GtoRequest request, JKAlgorithm algorithm,
            DiracOptions options, Allocator allocator,
            ExecutionContext& context, std::size_t byte_limit = kMaxAllocation,
            RkbCoulomb coulomb = RkbCoulomb::kFull)
      : RkbJKPlan(molecule, request, algorithm, options, allocator, context,
                  byte_limit, coulomb, RkbTermTable::Make(options, coulomb)) {}
  template <DiracOptions options, RkbCoulomb coulomb>
  RkbJKPlan(MoleView molecule, GtoRequest request, JKAlgorithm algorithm,
            RkbHamiltonian<options, coulomb>, Allocator allocator,
            ExecutionContext& context, std::size_t byte_limit = kMaxAllocation,
            double coulomb_scale = 1, double magnetic_scale = 1)
      : RkbJKPlan(
            molecule, request, algorithm, options, allocator, context,
            byte_limit, coulomb,
            ScaledTerms(RkbHamiltonian<options, coulomb>::kTerms,
                        options.with_ssss, coulomb_scale, magnetic_scale)) {}

 private:
  static RkbTermTable ScaledTerms(RkbTermTable table, bool with_ssss,
                                  double coulomb_scale, double magnetic_scale) {
    ArrayRequire(std::isfinite(coulomb_scale) && std::isfinite(magnetic_scale),
                 ArrayErrorCode::kNumeric);
    const std::size_t coulomb_terms = with_ssss ? 4 : 3;
    for (std::size_t i = 0; i < table.count; ++i) {
      table.terms[i].factor *=
          i < coulomb_terms ? coulomb_scale : magnetic_scale;
      ArrayRequire(std::isfinite(table.terms[i].factor),
                   ArrayErrorCode::kNumeric);
    }
    return table;
  }
  RkbJKPlan(MoleView molecule, GtoRequest request, JKAlgorithm algorithm,
            DiracOptions options, Allocator allocator,
            ExecutionContext& context, std::size_t byte_limit,
            RkbCoulomb coulomb, RkbTermTable terms)
      : frame_(MakeAOFrame(molecule, AoRepresentation::kSpinor,
                           AOFrameLayout::kRkb, options.SmallScale())),
        options_(options),
        coulomb_(coulomb),
        terms_(terms),
        limit_(std::min(byte_limit, MoleMemoryBytes(molecule.max_memory))),
        budget_(allocator, Remaining(limit_, sizeof(*this))) {
    ArrayRequire(request.op == GtoOperator::kCoulomb &&
                     request.representation == AoRepresentation::kSpinor &&
                     coulomb <= RkbCoulomb::kSpinFree,
                 ArrayErrorCode::kLayout);
    const std::array inputs{molecule};
    // Reject missing magnetic kernels before preparing any numerical ERI.
    for (std::size_t i = 0; i < KernelCount(); ++i) {
      request.op = Operator(i);
      const auto capability = QueryGto(request, inputs);
      ArrayRequire(capability.support == GtoSupport::kNative ||
                       capability.support == GtoSupport::kAdapted,
                   ArrayErrorCode::kBackend);
    }
    for (std::size_t i = 0; i < KernelCount(); ++i) {
      request.op = Operator(i);
      kernels_[i].emplace(molecule, request, algorithm, GtoSymmetry::kS1,
                          budget_.GetAllocator(), context, limit_);
    }
  }

 public:
  RkbJKPlan(const RkbJKPlan&) = delete;
  RkbJKPlan& operator=(const RkbJKPlan&) = delete;
  ~RkbJKPlan() = default;
  const AOFrame& Frame() const {
    return frame_;
  }
  const DiracOptions& Options() const {
    return options_;
  }
  RkbCoulomb Coulomb() const {
    return coulomb_;
  }
  std::size_t Limit() const {
    return limit_;
  }
  std::size_t ControlledBytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t KernelCount() const {
    return terms_.kernels;
  }
  std::size_t TermCount() const {
    return terms_.count;
  }
  std::span<const std::uint8_t> ActiveTerms(DiracCoulombLevel level) const {
    return terms_.Active(level);
  }
  const JKPlan<Scalar>& Kernel(std::size_t index) const {
    ArrayRequire(index < KernelCount(), ArrayErrorCode::kBounds);
    return *kernels_[index];
  }
  Term Contraction(std::size_t index) const {
    ArrayRequire(index < TermCount(), ArrayErrorCode::kBounds);
    return terms_.terms[index];
  }
  bool MagneticKernel(std::size_t index) const {
    ArrayRequire(index < KernelCount(), ArrayErrorCode::kBounds);
    return index >= (options_.with_ssss ? 3UZ : 2UZ);
  }
  static std::size_t Remaining(std::size_t limit, std::size_t fixed) {
    ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
    return limit - fixed;
  }

 private:
  GtoOperator Operator(std::size_t index) const {
    return terms_.operators[index];
  }
  AOFrame frame_;
  DiracOptions options_;
  RkbCoulomb coulomb_;
  RkbTermTable terms_;
  std::size_t limit_;
  BudgetAllocator<true> budget_;
  std::array<std::optional<JKPlan<Scalar>>, 7> kernels_;
};

// A binding owns its scratch and borrows its read-only plan. Distinct bindings
// can execute concurrently. No AutoQC allocations occur in Compute.
class RkbJKWorkspace {
  struct Pauli;

 public:
  using Scalar = std::complex<double>;
  RkbJKWorkspace(const RkbJKPlan& plan, std::size_t rhs, Allocator allocator,
                 EinsumExecutionPolicy execution = {},
                 ExecutionContext* context = nullptr,
                 JKPairing pairing = JKPairing::kGeneral)
      : plan_(plan),
        rhs_(rhs),
        budget_(allocator, WorkspaceLimit(plan, rhs, context)),
        resource_(budget_.GetAllocator()),
        density_(&resource_),
        output_(&resource_) {
    const auto n = plan.Frame().dimension, m = n / 2;
    const auto count = ArrayMultiply(m, m), lanes = ArrayMultiply(2, rhs);
    density_.resize(ArrayMultiply(2, lanes));
    output_.resize(lanes);
    // Four lane matrices and eight full-result block matrices per RHS.
    values_ = GtoAllocate<Scalar>(budget_.GetAllocator(),
                                  ArrayMultiply(ArrayMultiply(12, count), rhs));
    for (std::size_t h = 0; h < lanes; ++h) {
      output_[h] = {
          NDArray<Scalar, 2>(values_.Span().subspan(2 * h * count, count),
                             {m, m}),
          NDArray<Scalar, 2>(values_.Span().subspan((2 * h + 1) * count, count),
                             {m, m})};
    }
    const bool prepare_pauli = rhs == 1 && PauliEligible(plan, context);
    // Reserve all required SS channels before the optional occupied LL
    // projection.
    const bool fitted = plan.Kernel(0).Fitted();
    for (auto slot = 0UZ; slot < plan.TermCount(); ++slot) {
      const auto i = fitted ? plan.TermCount() - 1 - slot : slot;
      const auto term = plan.Contraction(i);
      // Keep the raw native block visitor; Pauli uses its own derivative
      // workers.
      bindings_[i].emplace(
          plan.Kernel(term.kernel), ArrayMultiply(rhs, DensityCount(term)),
          budget_.GetAllocator(), execution, term.order,
          prepare_pauli && i != 0 ? nullptr : context,
          i == 0 && rhs == 1 && plan.Coulomb() == RkbCoulomb::kFull &&
                  plan.Options().interaction == DiracInteraction::kCoulomb
              ? JKProjection{as<std::size_t>(
                                 plan.Kernel(term.kernel).Molecule().electrons),
                             true, pairing}
              : JKProjection{},
          fitted ? &panels_ : nullptr);
      if (DensityCount(term) == 2 && bindings_[i]->fitted_) {
        bindings_[i]->fitted_->SplitChannels();
      }
      external_bytes_ =
          ArraySizeAdd(external_bytes_, bindings_[i]->ExternalPayloadBytes() -
                                            ReusedOptimizerBytes(plan, i));
    }
    if (fitted) {
      panels_.Prepare();
    }
    if (prepare_pauli && !PreparePauli(*context)) {
      for (std::size_t i = 1; i < plan.TermCount(); ++i) {
        bindings_[i].reset();
      }
      external_bytes_ = bindings_[0]->ExternalPayloadBytes();
      for (std::size_t i = 1; i < plan.TermCount(); ++i) {
        const auto term = plan.Contraction(i);
        bindings_[i].emplace(
            plan.Kernel(term.kernel), ArrayMultiply(rhs, DensityCount(term)),
            budget_.GetAllocator(), execution, term.order, context);
        external_bytes_ =
            ArraySizeAdd(external_bytes_, bindings_[i]->ExternalPayloadBytes() -
                                              ReusedOptimizerBytes(plan, i));
      }
    }
    ArrayRequire(AdmittedBytes() <= plan.Limit(), ArrayErrorCode::kWorkspace);
  }
  RkbJKWorkspace(const RkbJKWorkspace&) = delete;
  RkbJKWorkspace& operator=(const RkbJKWorkspace&) = delete;
  ~RkbJKWorkspace() = default;
  const AOFrame& Frame() const {
    return plan_.Frame();
  }
  std::size_t OccupiedColumns() const {
    return JointFitted() ? bindings_[0]->OccupiedColumns() : 0;
  }
  std::size_t RightHandSides() const {
    return rhs_;
  }
  BasisDigest DirectTaskIdentity() const;
  AoRepresentation DirectTaskRepresentation() const {
    return pauli_ ? AoRepresentation::kSpherical : AoRepresentation::kSpinor;
  }
  std::size_t DirectTaskCount(
      DiracCoulombLevel level = DiracCoulombLevel::kSSSS) const {
    ArrayRequire(plan_.Kernel(0).Algorithm() == JKAlgorithm::kDirect,
                 ArrayErrorCode::kLayout);
    return TaskCount(level);
  }
  std::size_t TaskCount(
      DiracCoulombLevel level = DiracCoulombLevel::kSSSS) const;
  std::size_t DirectTaskBatches(JKTaskRange range,
                                DiracCoulombLevel level) const {
    ArrayRequire(plan_.Kernel(0).Algorithm() == JKAlgorithm::kDirect,
                 ArrayErrorCode::kLayout);
    return TaskBatches(range, level);
  }
  std::size_t TaskBatches(JKTaskRange range, DiracCoulombLevel level) const;
  std::size_t DirectShellQuartets(DiracCoulombLevel level) const {
    std::size_t result = 0;
    for (auto i : plan_.ActiveTerms(level)) {
      result = ArraySizeAdd(
          result, plan_.Kernel(plan_.Contraction(i).kernel).Integrals().Size());
    }
    return result;
  }
  std::size_t CacheSSSS(std::size_t byte_limit = kMaxAllocation);
  std::size_t ControlledBytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t ExternalPayloadBytes() const {
    return external_bytes_;
  }
  static std::size_t ExternalPayloadBytes(const RkbJKPlan& plan,
                                          ExecutionContext* context = nullptr) {
    return ArraySizeAdd(
        NativeExternalPayloadBytes(plan, context),
        PauliEligible(plan, context) ? PauliExternalBytes(plan) : 0);
  }
  std::size_t PreparedBytes() const {
    return ArraySizeAdd(
        ArraySizeAdd(sizeof(plan_), plan_.ControlledBytes()),
        ArraySizeAdd(sizeof(*this),
                     ArraySizeAdd(ControlledBytes(), ExternalPayloadBytes())));
  }
  std::size_t AdmittedBytes() const {
    return ArraySizeAdd(PreparedBytes(), CallerBytes(plan_, rhs_));
  }
  JKReport Compute(std::span<const DensityView<Scalar>> densities,
                   std::span<const JKOutput<Scalar>> outputs,
                   bool with_j = true, bool with_k = true,
                   GtoWrite write = GtoWrite::kAssign,
                   DiracCoulombLevel level = DiracCoulombLevel::kSSSS,
                   std::optional<JKTaskRange> tasks = std::nullopt) {
    const Timer<> timer;
    ArrayRequire(densities.size() == rhs_ && outputs.size() == rhs_ &&
                     write <= GtoWrite::kAccumulate &&
                     level <= DiracCoulombLevel::kSSSS,
                 ArrayErrorCode::kShape);
    std::optional<TaskLayout> layout;
    if (tasks) {
      layout = Tasks(level);
      ArrayRequire(tasks->begin <= tasks->end && tasks->step > 0 &&
                       tasks->end <= layout->count,
                   ArrayErrorCode::kShape);
    }
    if (!with_j && !with_k) {
      return {};
    }
    CheckJKBindings(plan_.Frame(), rhs_, densities, outputs, with_j, with_k,
                    write);
    for (const auto& density : densities) {
      ArrayCheckScratch(values_.Span(), density.matrix);
    }
    const auto check = [&](auto output) {
      ArrayCheckScratch(values_.Span(), output);
      ArrayCheckScratch(std::span(this, 1), output);
      ArrayCheckScratch(std::span(&plan_, 1), output);
      ArrayCheckScratch(std::span(density_), output);
      ArrayCheckScratch(std::span(output_), output);
      CheckJKMoleculeOutput(plan_.Kernel(0).Molecule(), output);
      for (std::size_t i = 0; i < plan_.KernelCount(); ++i) {
        if (!plan_.Kernel(i).Fitted() &&
            plan_.Kernel(i).Algorithm() == JKAlgorithm::kInCore) {
          const auto eri = plan_.Kernel(i).IntegralView();
          ArrayCheckOutput(output, eri.Payload());
        }
      }
    };
    for (const auto& output : outputs) {
      if (with_j) {
        check(output.j);
      }
      if (with_k) {
        check(output.k);
      }
    }
    ArrayRequire(AdmittedBytes() <= plan_.Limit(), ArrayErrorCode::kWorkspace);
    if (pauli_) {
      CheckPauli(densities, outputs, with_j, with_k);
    }
    std::ranges::fill(Accumulation(), Scalar{});
    JKReport report;
    const auto* occupied = densities.front().occupied;
    const bool projected = with_j && with_k && rhs_ == 1 && occupied &&
                           OccupiedColumns() &&
                           occupied->columns.shape()[1] == OccupiedColumns() &&
                           bindings_[0]->fitted_->CanProject(*occupied);
    if (projected) {
      const auto range =
          tasks.value_or(JKTaskRange{0, bindings_[0]->TaskCount()});
      const bool mixed = level != DiracCoulombLevel::kLLLL;
      const bool ssss =
          level == DiracCoulombLevel::kSSSS && plan_.Options().with_ssss;
      bindings_[0]->fitted_->ComputeOccupied(
          *occupied, {Result(0, false), Result(0, true)}, range,
          mixed ? bindings_[1]->fitted_.get() : nullptr,
          {plan_.Contraction(0).factor,
           mixed ? plan_.Contraction(1).factor : 0.,
           ssss ? plan_.Contraction(3).factor : 0.});
      report.integral_batches = TaskBatches(range, level);
    }
    bool pair_ready = false;
    for (auto i : projected ? std::span<const std::uint8_t>{}
                            : plan_.ActiveTerms(level)) {
      const auto term = plan_.Contraction(i);
      const auto [a, b, c, d] = term.components;
      std::optional<JKTaskRange> selected;
      if (tasks) {
        selected = tasks->Intersect(layout->ranges[i]);
        if (selected->begin == selected->end) {
          continue;
        }
      }
      if (i == 1 && pauli_) {
        const auto part = ComputePauli(densities.front().matrix, with_j, with_k,
                                       level, selected);
        report.integral_batches =
            ArraySizeAdd(report.integral_batches, part.integral_batches);
        report.shell_quartets =
            ArraySizeAdd(report.shell_quartets, part.shell_quartets);
        break;
      }
      const auto& frame = plan_.Kernel(term.kernel).Frame();
      const auto lanes = DensityCount(term),
                 active = ArrayMultiply(rhs_, lanes);
      const auto bind_density = [&](const RkbContraction& item,
                                    std::span<DensityView<Scalar>> target) {
        const auto slots = DensityCount(item);
        for (std::size_t h = 0; h < rhs_; ++h) {
          target[slots * h] = {
              frame, SpinorBlock(densities[h].matrix, item.components[3],
                                 item.components[2])};
          if (slots == 2) {
            target[slots * h + 1] = {
                frame, SpinorBlock(densities[h].matrix, item.components[1],
                                   item.components[2])};
          }
        }
      };
      auto inputs = std::span(density_).first(active);
      const auto output = std::span(output_).first(active);
      bind_density(term, inputs);
      JKReport part;
      if (i == 1 && !bindings_[i]->fitted_ &&
          plan_.Kernel(term.kernel).Algorithm() == JKAlgorithm::kDirect) {
        auto other = std::span(density_).subspan(active, active);
        bind_density(plan_.Contraction(2), other);
        part = bindings_[1]->ComputeTogether(*bindings_[2], inputs, other,
                                             output, with_j, with_k, selected);
        pair_ready = true;
        bindings_[1]->StoreOutputs(output, with_j, with_k);
      } else if (i == 2 && pair_ready) {
        bindings_[2]->StoreOutputs(output, with_j, with_k);
      } else {
        part = bindings_[i]->Compute(inputs, output, with_j, with_k,
                                     GtoWrite::kAssign, selected);
      }
      if (i != 2 || !bindings_[i]->fitted_) {
        report.integral_batches =
            ArraySizeAdd(report.integral_batches, part.integral_batches);
      }
      report.shell_quartets =
          ArraySizeAdd(report.shell_quartets, part.shell_quartets);
      for (std::size_t h = 0; h < rhs_; ++h) {
        if (with_j) {
          CopyInto(output_[lanes * h].j, SpinorBlock(Result(h, false), a, b),
                   Scalar{term.factor}, Scalar{1});
        }
        if (with_k) {
          CopyInto(output_[lanes * h + lanes - 1].k,
                   SpinorBlock(Result(h, true), a, d), Scalar{term.factor},
                   Scalar{1});
        }
      }
    }
    const auto beta = Scalar{write == GtoWrite::kAccumulate ? 1. : 0.};
    for (std::size_t h = 0; h < rhs_; ++h) {
      if (with_j) {
        CopyInto(Result(h, false), outputs[h].j, Scalar{1}, beta);
      }
      if (with_k) {
        CopyInto(Result(h, true), outputs[h].k, Scalar{1}, beta);
      }
    }
    report.wall_seconds = timer.Elapsed().wall;
    return report;
  }

  // Evaluate each raw kernel once, even when multiple physical RKB terms
  // (e.g. SSLL and LLSS) use its shell block.
  template <class Consumer>
  JKReport ForEachIntegralBlock(Consumer&& consume,
                                JKTaskRange tasks = {0, kMaxAllocation}) {
    return VisitIntegralKernels([&](auto& binding, std::size_t kernel) {
      return binding.ForEachIntegralBlock(
          [&](const auto& first, const auto&, auto block) {
            consume(kernel, first, block);
          },
          tasks);
    });
  }

  template <class Consumer>
  JKReport ForEachSpinorMOPairBlock(Consumer&& consume,
                                    JKTaskRange tasks = {0, kMaxAllocation}) {
    return ForEachSpinorMOPairOrbit(
        [&](std::size_t kernel, const auto& first, auto block,
            std::optional<std::size_t> mate) {
          consume(kernel, first, block, JKIntegralOrder::kNative);
          if (mate) {
            consume(*mate, first, block, JKIntegralOrder::kPairExchange);
          }
        },
        tasks);
  }

  template <class Consumer>
  JKReport ForEachSpinorMOPairOrbit(
      Consumer&& consume, JKTaskRange tasks = {0, kMaxAllocation},
      JKShellBlockCache<Scalar>* cache = nullptr) {
    return VisitIntegralKernels([&](auto& binding, std::size_t kernel) {
      const auto op = plan_.Kernel(kernel).Integrals().Request().op;
      // Interchanging the electrons takes LSSL to SLLS with the same sign.
      if (op == GtoOperator::kGauntSLLS || op == GtoOperator::kBreitSLLS) {
        return JKReport{};
      }
      if (op == GtoOperator::kGauntLSSL || op == GtoOperator::kBreitLSSL) {
        const auto mate = plan_.Kernel(kernel + 1).Integrals().Request().op;
        ArrayRequire(
            mate == (op == GtoOperator::kGauntLSSL ? GtoOperator::kGauntSLLS
                                                   : GtoOperator::kBreitSLLS),
            ArrayErrorCode::kLayout);
        return binding.ForEachIntegralBlock(
            [&](const auto& first, const auto&, auto block) {
              consume(kernel, first, block, kernel + 1);
            },
            tasks, cache);
      }
      return binding.ForEachSpinorMOPairOrbit(
          [&](const auto& first, const auto&, auto block, bool paired) {
            consume(kernel, first, block,
                    paired ? std::optional{kernel} : std::nullopt);
          },
          tasks, cache);
    });
  }

 private:
  template <class Visit>
  JKReport VisitIntegralKernels(Visit&& visit) {
    JKReport result;
    for (std::size_t kernel = 0; kernel < plan_.KernelCount(); ++kernel) {
      std::size_t term = 0;
      while (plan_.Contraction(term).kernel != kernel) {
        ++term;
      }
      const auto report = visit(*bindings_[term], kernel);
      result.integral_batches =
          ArraySizeAdd(result.integral_batches, report.integral_batches);
      result.shell_quartets =
          ArraySizeAdd(result.shell_quartets, report.shell_quartets);
    }
    return result;
  }

  struct TaskLayout {
    std::array<JKTaskRange, 8> ranges{};
    std::size_t count = 0;
  };
  bool JointFitted() const {
    return bindings_[0]->fitted_ && bindings_[1] && bindings_[1]->fitted_ &&
           plan_.Options().interaction == DiracInteraction::kCoulomb &&
           plan_.Coulomb() == RkbCoulomb::kFull;
  }
  TaskLayout Tasks(DiracCoulombLevel level) const;
  static bool PauliEligible(const RkbJKPlan& plan, ExecutionContext* context) {
    const auto request = plan.Kernel(0).Integrals().Request();
    return context && !plan.Kernel(0).Fitted() &&
           plan.Frame().dimension >= 64 &&
           plan.Coulomb() == RkbCoulomb::kFull &&
           plan.Options().interaction == DiracInteraction::kCoulomb &&
           plan.Kernel(0).Algorithm() == JKAlgorithm::kDirect &&
           (request.backend == GtoBackend::kLibcint ||
            request.backend == GtoBackend::kMd) &&
           request.memory_mode == GtoMemoryMode::kAllowExternal &&
           request.precision == GtoPrecision::kBinary64;
  }
  static std::size_t PauliExternalBytes(const RkbJKPlan& plan) {
    std::size_t result = 0;
    // Real/spinor bindings share basis packing dimensions. libcint additionally
    // reserves the same operator-specific optimizer bound.
    for (std::size_t k = 1; k < plan.KernelCount(); ++k) {
      result = ArraySizeAdd(
          result,
          plan.Kernel(k).Integrals().ExternalMemory().packing_payload_bytes);
    }
    return result;
  }
  static std::size_t NativeExternalPayloadBytes(const RkbJKPlan& plan,
                                                ExecutionContext* context) {
    std::size_t external = 0;
    for (std::size_t i = 0; i < plan.TermCount(); ++i) {
      const auto& kernel = plan.Kernel(plan.Contraction(i).kernel);
      external = ArraySizeAdd(
          external, JKWorkspace<Scalar>::ExternalPayloadBytes(kernel, context) -
                        ReusedOptimizerBytes(plan, i));
    }
    return external;
  }
  bool PreparePauli(ExecutionContext& context);
  void CheckPauli(std::span<const DensityView<Scalar>> densities,
                  std::span<const JKOutput<Scalar>> outputs, bool with_j,
                  bool with_k);
  JKReport ComputePauli(NDArray<const Scalar, 2> density, bool with_j,
                        bool with_k, DiracCoulombLevel level,
                        std::optional<JKTaskRange> tasks);
  // J reads D[d,c], K reads D[b,c]; equal slots share a general density.
  static constexpr std::size_t DensityCount(const RkbContraction& term) {
    return term.components[1] == term.components[3] ? 1 : 2;
  }
  static std::size_t CallerBytes(const RkbJKPlan& plan, std::size_t rhs) {
    const auto n = plan.Frame().dimension;
    return ArrayMultiply(
        rhs,
        ArraySizeAdd(ArrayMultiply(ArrayMultiply(n, n), 3 * sizeof(Scalar)),
                     sizeof(DensityView<Scalar>) + sizeof(JKOutput<Scalar>)));
  }

  static std::size_t ReusedOptimizerBytes(const RkbJKPlan& plan,
                                          std::size_t term) {
    const auto index = plan.Contraction(term).kernel;
    const auto& integrals = plan.Kernel(index).Integrals();
    if (integrals.Request().backend == GtoBackend::kLibcint) {
      for (std::size_t i = 0; i < term; ++i) {
        if (plan.Contraction(i).kernel == index) {
          // SSLL and LLSS borrow the same plan-owned optimizer.
          return integrals.ExternalMemory().packing_payload_bytes;
        }
      }
    }
    return 0;
  }
  static std::size_t WorkspaceLimit(const RkbJKPlan& plan, std::size_t rhs,
                                    ExecutionContext* context) {
    ArrayRequire(rhs > 0, ArrayErrorCode::kShape);
    const auto external = NativeExternalPayloadBytes(plan, context);
    const auto fixed = ArraySizeAdd(
        ArraySizeAdd(sizeof(plan), plan.ControlledBytes()),
        ArraySizeAdd(sizeof(RkbJKWorkspace),
                     ArraySizeAdd(CallerBytes(plan, rhs), external)));
    return RkbJKPlan::Remaining(plan.Limit(), fixed);
  }
  std::span<Scalar> Accumulation() {
    return values_.Span().subspan(values_.Size() / 3);
  }
  NDArray<Scalar, 2> Result(std::size_t h, bool exchange) {
    const auto n = plan_.Frame().dimension, count = ArrayMultiply(n, n);
    return {Accumulation().subspan((2 * h + (exchange ? 1 : 0)) * count, count),
            {n, n}};
  }
  const RkbJKPlan& plan_;
  std::size_t rhs_, external_bytes_ = 0;
  BudgetAllocator<true> budget_;
  PmrResource resource_;
  std::pmr::vector<DensityView<Scalar>> density_;
  std::pmr::vector<JKOutput<Scalar>> output_;
  Buffer<Scalar> values_;
  FittedJK<Scalar, Scalar>::Panels panels_{budget_.GetAllocator()};
  std::array<std::optional<JKWorkspace<Scalar>>, 8> bindings_;
  std::optional<BudgetAllocator<true>> pauli_budget_;
  std::shared_ptr<Pauli> pauli_;
};
// Exact real-component contraction in the uncoupled product-spin basis.
// The public workspace retains native block visitation and Hamiltonian staging.
struct RkbJKWorkspace::Pauli {
  using C = std::complex<double>;
  Pauli(RkbJKWorkspace& parent, ExecutionContext& context, Allocator allocator,
        std::size_t limit)
      : parent_(parent),
        plan_(parent.plan_),
        context_(context),
        molecule_(plan_.Kernel(0).Molecule()),
        n_(plan_.Frame().dimension / 4),
        full_(ArrayMultiply(4, n_)),
        square_(ArrayMultiply(full_, full_)),
        allocator_(allocator),
        resource_(allocator),
        workers_(context.Policy().mode == ExecutionMode::kOuterParallel
                     ? std::min(as<std::size_t>(context.Policy().max_threads),
                                ArrayMultiply(
                                    PairCount(molecule_.layout.shells.size(),
                                              PairKind::kSymmetric),
                                    PairCount(molecule_.layout.shells.size(),
                                              PairKind::kSymmetric)))
                     : 1,
                 &resource_),
        angular_(molecule_, allocator_) {
    const auto& plan = plan_;
    context.CheckThread();
    ArrayRequire(
        n_ > 0 && plan.Contraction(1).factor == plan.Contraction(2).factor &&
            plan.Coulomb() == RkbCoulomb::kFull &&
            plan.Options().interaction == DiracInteraction::kCoulomb &&
            plan.Kernel(0).Algorithm() == JKAlgorithm::kDirect &&
            (plan.Kernel(0).Integrals().Request().backend ==
                 GtoBackend::kLibcint ||
             plan.Kernel(0).Integrals().Request().backend == GtoBackend::kMd),
        ArrayErrorCode::kLayout);
    values_ = GtoAllocate<C>(
        allocator_, ArraySizeAdd(ArrayMultiply(2, square_), square_ / 4));
    const auto ns = molecule_.layout.shells.size();
    pairs_ = GtoAllocate<std::array<std::size_t, 2>>(
        allocator_, PairCount(ns, PairKind::kSymmetric));
    std::size_t pair = 0;
    for (std::size_t i = 0; i < ns; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        pairs_.Span()[pair++] = {i, j};
      }
    }
    (void)ArraySizeAdd(ArrayMultiply(pairs_.Size(), pairs_.Size()),
                       workers_.size());
    const auto offsets = molecule_.layout.ao_loc[1];
    std::size_t extent = 0;
    for (std::size_t s = 1; s < offsets.size(); ++s) {
      extent = std::max(extent, offsets[s] - offsets[s - 1]);
    }
    const auto block = ArrayMultiply(ArrayMultiply(extent, extent),
                                     ArrayMultiply(extent, extent));
    const auto panel_pair = ArrayMultiply(4, ArrayMultiply(extent, extent));
    (void)GtoInteger(panel_pair);
    const auto gemm_elements =
        ArraySizeAdd(ArrayMultiply(32, block), ArrayMultiply(2, panel_pair));
    const std::array inputs{molecule_};
    for (std::size_t op = 0; op < (plan.Options().with_ssss ? 2U : 1U); ++op) {
      auto request = plan.Kernel(op + 1).Integrals().Request();
      request.representation = AoRepresentation::kSpherical;
      request.components = op == 0 ? 4 : 16;
      real_[op].emplace(request, molecule_, GtoSymmetry::kS1, allocator_,
                        limit);
      external_ = ArraySizeAdd(
          external_, real_[op]->ExternalMemory().packing_payload_bytes);
      for (auto& worker : workers_) {
        worker.engines[op].emplace(*real_[op], inputs, allocator_);
      }
    }
    for (auto& worker : workers_) {
      worker.gemm = GtoAllocate<C>(allocator_, gemm_elements);
      worker.block = GtoAllocate<double>(allocator_, ArrayMultiply(block, 16));
      worker.jk = GtoAllocate<C>(allocator_, ArrayMultiply(square_, 2));
    }
#ifdef AUTOQC_USE_MD
#include <runtime.hpp>
    if (plan.Kernel(0).Integrals().Request().backend == GtoBackend::kMd &&
        mdgint::SimdWidth() >= 4) {
      const auto eligible = [&](std::size_t id) {
        const auto instance = molecule_.layout.shells[id];
        const auto basis = molecule_.bases[instance.basis_slot];
        const auto radial = basis.shells[instance.radial_shell];
        if (radial.l != 0 || radial.nprim != 1 || radial.nctr != 1 ||
            std::ranges::any_of(
                molecule_.centers[instance.center].position,
                [](double x) { return std::abs(x) > 0x1p32; })) {
          return false;
        }
        const auto exponent = basis.exponents[radial.exponent_offset];
        const auto coefficient =
            std::abs(basis.coefficients[radial.coefficient_offset]);
        return exponent >= 0x1p-32 && exponent <= 0x1p32 && coefficient != 0 &&
               coefficient >= 0x1p-200 && coefficient <= 0x1p200;
      };
      std::size_t small = 0;
      for (std::size_t id = 0; id < ns; ++id) {
        small += eligible(id);
      }
      const auto pairs = PairCount(small, PairKind::kSymmetric);
      if (ArrayMultiply(pairs, pairs) >= ArrayMultiply(12, workers_.size())) {
        try {
          packet_shells_ = GtoAllocate<std::uint8_t>(allocator_, ns);
          for (std::size_t id = 0; id < ns; ++id) {
            packet_shells_.Span()[id] = eligible(id);
          }
          for (auto& worker : workers_) {
            for (std::size_t op = 0; op < (plan.Options().with_ssss ? 2U : 1U);
                 ++op) {
              worker.packets[op].emplace(&resource_);
              worker.packets[op]->reserve(GtoEngine::kBatchLimit);
            }
            static constexpr std::array kEmptyShape{0UZ};
            static constexpr std::array<std::ptrdiff_t, 1> kEmptyStrides{1};
            worker.packet_views.emplace(
                GtoEngine::kBatchLimit,
                NDArray<double>(std::span<double>{}, kEmptyShape,
                                kEmptyStrides),
                &resource_);
            // ContractSSLL uses block as permutation scratch between tasks.
            worker.packet_values =
                GtoAllocate<double>(allocator_, 16 * GtoEngine::kBatchLimit);
          }
        } catch (const std::bad_alloc&) {
          // Optional packet storage must not discard the established Pauli
          // path.
          for (auto& worker : workers_) {
            worker.packet_views.reset();
            worker.packet_values = {};
            for (auto& queue : worker.packets) {
              queue.reset();
            }
          }
          packet_shells_ = {};
        }
      }
    }
#endif
  }
  std::size_t ExternalPayloadBytes() const {
    return external_;
  }
  std::size_t CacheSSSS(std::size_t byte_limit) {
    context_.CheckThread();
    ArrayRequire(plan_.Options().with_ssss, ArrayErrorCode::kLayout);
    const auto loc = molecule_.layout.ao_loc[1];
    const auto weight = [&](std::size_t p) {
      const auto [i, j] = pairs_.Span()[p];
      return ArrayMultiply(loc[i + 1] - loc[i], loc[j + 1] - loc[j]);
    };
    std::size_t prefix = 0, cells = 0;
    for (std::size_t p = 0; p < pairs_.Size(); ++p) {
      const auto w = weight(p);
      prefix = ArraySizeAdd(prefix, w);
      cells = ArraySizeAdd(cells, ArrayMultiply(w, prefix));
    }
    const auto count = ArrayMultiply(16, cells);
    const auto bytes =
        ArraySizeAdd(ArrayMultiply(count, sizeof(double)),
                     ArrayMultiply(ArraySizeAdd(pairs_.Size(), 1),
                                   sizeof(std::array<std::size_t, 2>)));
    ArrayRequire(bytes <= byte_limit, ArrayErrorCode::kWorkspace);
    if (cached_.Size()) {
      return bytes;
    }
    auto index = GtoAllocate<std::array<std::size_t, 2>>(
        allocator_, ArraySizeAdd(pairs_.Size(), 1));
    index.Span()[0] = {};
    for (std::size_t p = 0; p < pairs_.Size(); ++p) {
      const auto w = weight(p);
      const auto sum = ArraySizeAdd(index.Span()[p][0], w);
      index.Span()[p + 1] = {
          sum, ArraySizeAdd(index.Span()[p][1], ArrayMultiply(w, sum))};
    }
    auto cached = GtoAllocate<double>(allocator_, count);
    ArrayRequire(parent_.AdmittedBytes() <= plan_.Limit(),
                 ArrayErrorCode::kWorkspace);
    std::atomic_size_t next{0};
    const auto np = pairs_.Size(), ns = molecule_.layout.shells.size();
    const auto tasks = ArrayMultiply(np, np);
    const BlasThreadScope threads(1);
    context_.ForEach(workers_.size(), [&](std::size_t worker, WorkerContext&) {
      for (;;) {
        const auto item = next.fetch_add(1, std::memory_order_relaxed);
        if (item >= tasks) {
          break;
        }
        const auto p = item / np, q = item % np;
        if (p < q) {
          continue;
        }
        const auto [i, j] = pairs_.Span()[p];
        const auto [k, l] = pairs_.Span()[q];
        const std::array shape{16UZ, loc[i + 1] - loc[i], loc[j + 1] - loc[j],
                               loc[k + 1] - loc[k], loc[l + 1] - loc[l]};
        const auto offset =
            16 * (index.Span()[p][1] + weight(p) * index.Span()[q][0]);
        const std::array inputs{molecule_};
        const NDArray<double, 5> tensor(
            cached.Span().subspan(offset, ArrayProduct(shape)), shape);
        const std::array target{tensor.AsDynamic()};
        workers_[worker].engines[1]->ComputeBatch(
            inputs, ((i * ns + j) * ns + k) * ns + l, target);
      }
    });
    cache_index_ = std::move(index);
    cached_ = std::move(cached);
    return bytes;
  }
  void Check(std::span<const DensityView<C>> densities,
             std::span<const JKOutput<C>> outputs, bool with_j, bool with_k) {
    context_.CheckThread();
    for (const auto& density : densities) {
      ArrayCheckScratch(values_.Span(), density.matrix);
      ArrayCheckScratch(pairs_.Span(), density.matrix);
      ArrayCheckScratch(cached_.Span(), density.matrix);
      ArrayCheckScratch(cache_index_.Span(), density.matrix);
      ArrayCheckScratch(packet_shells_.Span(), density.matrix);
      for (const auto& worker : workers_) {
        ArrayCheckScratch(worker.block.Span(), density.matrix);
        ArrayCheckScratch(worker.jk.Span(), density.matrix);
        ArrayCheckScratch(worker.gemm.Span(), density.matrix);
        CheckPackets(worker, density.matrix);
      }
    }
    const auto check = [&](auto output) {
      ArrayCheckScratch(std::span(this, 1), output);
      ArrayCheckScratch(std::span(workers_.data(), workers_.size()), output);
      ArrayCheckScratch(std::span(real_.data(), real_.size()), output);
      ArrayCheckScratch(values_.Span(), output);
      ArrayCheckScratch(pairs_.Span(), output);
      ArrayCheckScratch(cached_.Span(), output);
      ArrayCheckScratch(cache_index_.Span(), output);
      ArrayCheckScratch(packet_shells_.Span(), output);
      for (const auto& worker : workers_) {
        ArrayCheckScratch(worker.block.Span(), output);
        ArrayCheckScratch(worker.jk.Span(), output);
        ArrayCheckScratch(worker.gemm.Span(), output);
        CheckPackets(worker, output);
      }
    };
    for (const auto& output : outputs) {
      if (with_j) {
        check(output.j);
      }
      if (with_k) {
        check(output.k);
      }
    }
  }
  bool HasSSSSCache() const {
    return cached_.Size() != 0;
  }
  std::size_t TaskCount() const {
    return ArrayMultiply(pairs_.Size(), pairs_.Size());
  }
  std::size_t TaskBatches(JKTaskRange range, DiracCoulombLevel level) const {
    auto count = range.Count();
    if (count == 0) {
      return 0;
    }
    if (plan_.Options().with_ssss && level == DiracCoulombLevel::kSSSS &&
        !HasSSSSCache()) {
      // Number of lower-triangular cells in a row-major pair-matrix prefix.
      const auto prefix = [&](std::size_t end) {
        const auto row = end / pairs_.Size(), column = end % pairs_.Size();
        const auto start = pairs_.Size() - std::min(row + 1, pairs_.Size());
        const auto partial = row % 2 ? (column > start ? column - start : 0)
                                     : std::min(column, row + 1);
        return ArraySizeAdd(PairCount(row, PairKind::kSymmetric), partial);
      };
      if (range.step == 1) {
        count = ArraySizeAdd(count, prefix(range.end) - prefix(range.begin));
      } else {
        const auto np = pairs_.Size();
        for (auto row = range.begin / np; row <= (range.end - 1) / np; ++row) {
          const auto first = row % 2 ? row * np + np - row - 1 : row * np;
          count = ArraySizeAdd(
              count, range.Intersect({first, first + row + 1}).Count());
        }
      }
    }
    return count;
  }
  JKReport Compute(NDArray<const C, 2> input, bool with_j, bool with_k,
                   DiracCoulombLevel level, std::optional<JKTaskRange> subset) {
    const Timer<> timer;
    const BlasThreadScope threads(1);
    using Product = GtoSpinorTransform::Product;
    const auto temp = Temporary(), d = Matrix(0);
    // LLLL is already accumulated; its parent output lanes are free to pack
    // arbitrary signed strides and conjugation before the basis change.
    const NDArray<C, 2> native(parent_.values_.Span().first(square_),
                               {full_, full_});
    CopyInto(input, native);
    for (std::size_t a = 0; a < 2; ++a) {
      for (std::size_t b = 0; b < 2; ++b) {
        angular_.ApplyInto(SpinorBlock(native, a, b).AsConst(), temp);
        angular_.ApplyInto<Product::kRightAdjoint>(temp.AsConst(),
                                                   SpinorBlock(d, a, b));
      }
    }
    JKReport report;
    const bool with_ssss =
        plan_.Options().with_ssss && level == DiracCoulombLevel::kSSSS;
    for (auto& worker : workers_) {
      std::ranges::fill(worker.jk.Span(), C{});
      worker.calls = 0;
      worker.quartets = 0;
      for (auto& queue : worker.packets) {
        if (queue) {
          queue->clear();
        }
      }
    }
    std::atomic<std::size_t> next{0};
    const auto pair_count = pairs_.Size();
    const auto range = subset.value_or(JKTaskRange{0, TaskCount()});
    const auto tasks = range.Count();
    context_.ForEach(workers_.size(), [&](std::size_t w, WorkerContext&) {
      auto& worker = workers_[w];
      const auto ns = molecule_.layout.shells.size();
      const auto loc = molecule_.layout.ao_loc[1];
      for (;;) {
        const auto ordinal = next.fetch_add(1, std::memory_order_relaxed);
        if (ordinal >= tasks) {
          break;
        }
        const auto item = range.begin + ordinal * range.step;
        const auto bra = item / pair_count, column = item % pair_count;
        // Alternating rows spread unequal ket costs across cyclic MPI owners.
        const auto ket = bra % 2 ? pair_count - 1 - column : column;
        const auto [i, j] = pairs_.Span()[bra];
        const auto [k, l] = pairs_.Span()[ket];
        const std::array shells{i, j, k, l};
        const std::array first{loc[i], loc[j], loc[k], loc[l]};
        const std::array shape{loc[i + 1] - loc[i], loc[j + 1] - loc[j],
                               loc[k + 1] - loc[k], loc[l + 1] - loc[l]};
        const auto task = ((i * ns + j) * ns + k) * ns + l;
        const std::size_t multiplicity =
            (i == j ? 1UZ : 2UZ) * (k == l ? 1UZ : 2UZ);
        QueueBlock<false>(worker, shells, first, shape, task, with_j, with_k);
        worker.quartets = ArraySizeAdd(worker.quartets, 2 * multiplicity);
        if (with_ssss && bra >= ket) {
          QueueBlock<true>(worker, shells, first, shape, task, with_j, with_k);
          worker.quartets = ArraySizeAdd(worker.quartets,
                                         multiplicity * (bra == ket ? 1U : 2U));
        }
      }
      FlushPackets<false>(worker, with_j, with_k);
      if (with_ssss) {
        FlushPackets<true>(worker, with_j, with_k);
      }
    });
    for (std::size_t out = 0; out < 2; ++out) {
      if (out == 0 ? !with_j : !with_k) {
        continue;
      }
      auto sum = Matrix(1);
      FillInto(sum, C{});
      for (const auto& worker : workers_) {
        const NDArray<const C, 2> part(
            worker.jk.Span().subspan(out * square_, square_), {full_, full_});
        CopyInto(part, sum, C{1}, C{1});
      }
      for (std::size_t a = 0; a < 2; ++a) {
        for (std::size_t b = 0; b < 2; ++b) {
          if (out == 0 ? a != b : a == 0 && b == 0) {
            continue;
          }
          angular_.ApplyInto<Product::kLeftAdjoint>(
              SpinorBlock(sum, a, b).AsConst(), temp);
          angular_.ApplyInto<Product::kRight, GtoWrite::kAccumulate>(
              temp.AsConst(), SpinorBlock(parent_.Result(0, out != 0), a, b));
        }
      }
    }
    for (const auto& worker : workers_) {
      report.integral_batches =
          ArraySizeAdd(report.integral_batches, worker.calls);
      report.shell_quartets =
          ArraySizeAdd(report.shell_quartets, worker.quartets);
    }
    report.wall_seconds = timer.Elapsed().wall;
    return report;
  }

 private:
  struct Worker {
    std::array<std::optional<GtoEngine>, 2> engines;
    Buffer<double> block;
    Buffer<C> jk, gemm;
    std::array<std::optional<std::pmr::vector<GtoTask>>, 2> packets;
    Buffer<double> packet_values;
    std::optional<std::pmr::vector<NDArray<double>>> packet_views;
    // Logical quartet requests, as required by TaskBatches for MPI ownership.
    std::size_t calls = 0, quartets = 0;
  };
  template <class T>
  static void CheckPackets(const Worker& worker, NDArray<T, 2> output) {
    ArrayCheckScratch(worker.packet_values.Span(), output);
    if (worker.packet_views) {
      const auto storage = std::span(
          reinterpret_cast<const std::byte*>(worker.packet_views->data()),
          ArrayMultiply(worker.packet_views->capacity(),
                        sizeof(NDArray<double>)));
      ArrayCheckScratch(storage, output);
    }
    for (const auto& queue : worker.packets) {
      if (queue) {
        const auto storage =
            std::span(reinterpret_cast<const std::byte*>(queue->data()),
                      ArrayMultiply(queue->capacity(), sizeof(GtoTask)));
        ArrayCheckScratch(storage, output);
      }
    }
  }
  template <bool ssss>
  void FlushPackets(Worker& worker, bool with_j, bool with_k) {
    auto& optional = worker.packets[ssss ? 1 : 0];
    if (!optional || optional->empty()) {
      return;
    }
    auto& queue = *optional;
    constexpr std::size_t components = ssss ? 16 : 4;
    static constexpr std::array kDimensions{components, 1UZ, 1UZ, 1UZ, 1UZ};
    static constexpr std::array<std::ptrdiff_t, 5> kStrides{1, 1, 1, 1, 1};
    const auto raw = worker.packet_values.Span();
    auto views = std::span(*worker.packet_views).first(queue.size());
    for (std::size_t i = 0; i < queue.size(); ++i) {
      views[i] = NDArray<double>(raw.subspan(i * components, components),
                                 kDimensions, kStrides);
    }
    const std::array inputs{molecule_};
    worker.engines[ssss ? 1 : 0]->ComputeTasksInto<double>(inputs, queue,
                                                           views);
    worker.calls = ArraySizeAdd(worker.calls, queue.size());
    const auto loc = molecule_.layout.ao_loc[1];
    for (std::size_t i = 0; i < queue.size(); ++i) {
      std::array<std::size_t, 4> shells{}, first{};
      for (std::size_t axis = 0; axis < 4; ++axis) {
        shells[axis] = queue[i].axes[axis].shell;
        first[axis] = loc[shells[axis]];
      }
      RunBlock<ssss>(worker, shells, first, {1, 1, 1, 1}, 0, with_j, with_k,
                     raw.data() + i * components);
    }
    queue.clear();
  }
  template <bool ssss>
  void QueueBlock(Worker& worker, const std::array<std::size_t, 4>& shells,
                  const std::array<std::size_t, 4>& first,
                  const std::array<std::size_t, 4>& shape, std::size_t task,
                  bool with_j, bool with_k) {
    auto& optional = worker.packets[ssss ? 1 : 0];
    if (optional && (!ssss || !cached_.Size()) &&
        std::ranges::all_of(
            shells, [&](auto id) { return packet_shells_.Span()[id] != 0; })) {
      GtoTask selected;
      for (std::size_t axis = 0; axis < 4; ++axis) {
        selected.axes[axis] = {0, shells[axis]};
      }
      optional->push_back(selected);
      if (optional->size() == GtoEngine::kBatchLimit) {
        FlushPackets<ssss>(worker, with_j, with_k);
      }
      return;
    }
    RunBlock<ssss>(worker, shells, first, shape, task, with_j, with_k);
  }
  NDArray<C, 2> Temporary() {
    return {values_.Span().subspan(2 * square_, square_ / 4), {2 * n_, 2 * n_}};
  }
  NDArray<C, 2> Matrix(std::size_t index) {
    return {values_.Span().subspan(index * square_, square_), {full_, full_}};
  }
  static constexpr C SpinCoefficient(std::size_t component, std::size_t a,
                                     std::size_t b) {
    if (component == 3) {
      return a == b ? C{1} : C{};
    }
    if (component == 2) {
      return a == b ? C{0, a == 0 ? 1. : -1.} : C{};
    }
    if (a == b) {
      return {};
    }
    return component == 0 ? C{0, 1} : C{a == 0 ? 1. : -1.};
  }
  template <bool ssss>
  static constexpr auto Coefficients() {
    std::array<std::array<C, ssss ? 16 : 4>, 16> result{};
    for (std::size_t spin = 0; spin < 16; ++spin) {
      for (std::size_t b = 0; b < (ssss ? 4U : 1U); ++b) {
        for (std::size_t a = 0; a < 4; ++a) {
          const auto x = SpinCoefficient(a, (spin >> 3) & 1, (spin >> 2) & 1);
          const auto y =
              SpinCoefficient(ssss ? b : 3, (spin >> 1) & 1, spin & 1);
          result[spin][b * 4 + a] =
              C{x.real() * y.real() - x.imag() * y.imag(),
                x.real() * y.imag() + x.imag() * y.real()};
        }
      }
    }
    return result;
  }
  template <bool ssss>
  static constexpr auto NonzeroTerms() {
    struct Terms {
      std::array<std::size_t, ssss ? 4 : 2> index{};
      std::array<C, ssss ? 4 : 2> value{};
      std::size_t count = 0;
    };
    std::array<Terms, 16> result{};
    constexpr auto coefficients = Coefficients<ssss>();
    for (std::size_t spin = 0; spin < result.size(); ++spin) {
      auto& terms = result[spin];
      for (std::size_t c = 0; c < coefficients[spin].size(); ++c) {
        if (coefficients[spin][c] != C{}) {
          ArrayRequire(terms.count < terms.index.size());
          terms.index[terms.count] = c;
          terms.value[terms.count++] = coefficients[spin][c];
        }
      }
    }
    return result;
  }
  void ContractSSLL(Worker& worker, const double* raw,
                    const std::array<std::size_t, 4>& first,
                    const std::array<std::size_t, 4>& shape,
                    const std::array<bool, 8>& keep, bool with_j, bool with_k) {
    const auto cells = ArrayProduct(shape);
    const auto extent = *std::ranges::max_element(shape);
    auto* packed = worker.gemm.Data();
    auto* result = packed + 16 * extent * extent;
    // Four raw and four permuted lanes fit the existing sixteen-lane block.
    auto* scratch = worker.block.Data() + 4 * cells;
    const auto orbit = JKWorkspace<C>::SpinorOrbit({0, 1, 2, 3});
    const auto* density = values_.Data();
    const auto half = 2 * n_;
    // Each row of (i sigma_x, i sigma_y, i sigma_z, I) has one nonzero.
    const auto spin_value = []<std::size_t component>(std::size_t row,
                                                      C value) {
      if constexpr (component == 0 || component == 2) {
        value = C{-value.imag(), value.real()};
      }
      if constexpr (component == 1 || component == 2) {
        return row ? -value : value;
      }
      return value;
    };
    const auto contract = [&]<bool exchange, bool ll>(
                              const double* matrix,
                              std::array<std::size_t, 2> rows,
                              std::array<std::size_t, 2> cols,
                              std::array<std::size_t, 2> free,
                              std::array<std::size_t, 2> sum, std::size_t t) {
      const auto stride = shape[cols[0]] * shape[cols[1]];
      const bool transpose = free[0] != rows[0] && free[0] != rows[1];
      if (transpose) {
        std::swap(rows, cols);
      }
      const auto m = shape[rows[0]] * shape[rows[1]],
                 k = shape[cols[0]] * shape[cols[1]];
      constexpr auto lanes = exchange ? 4UZ : 1UZ;
      const auto pack = [&]<std::size_t component>() {
        const auto phase = (t & 1) && component < 3 ? -1. : 1.;
        for (std::size_t i = 0; i < shape[cols[0]]; ++i) {
          for (std::size_t j = 0; j < shape[cols[1]]; ++j) {
            auto p = first[cols[0]] + i, q = first[cols[1]] + j;
            if (sum[0] != cols[0]) {
              std::swap(p, q);
            }
            const auto base =
                ((transpose ? component * k : 0) + i * shape[cols[1]] + j) *
                lanes;
            if constexpr (exchange) {
              const auto read = [&](std::size_t u, std::size_t v) {
                return density[(p + u * n_ + (ll ? 0 : half)) * full_ + q +
                               v * n_ + (ll ? half : 0)];
              };
              for (std::size_t u = 0; u < 2; ++u) {
                for (std::size_t v = 0; v < 2; ++v) {
                  C value{};
                  if (transpose) {
                    const auto spin =
                        component < 2 ? 1 - (ll ? v : u) : (ll ? v : u);
                    value = phase * spin_value.template operator()<component>(
                                        ll ? spin : u,
                                        read(ll ? u : spin, ll ? spin : v));
                  } else {
                    value = read(u, v);
                  }
                  packed[base + 2 * u + v] = value;
                }
              }
            } else {
              C value{};
              for (std::size_t u = 0; u < 2; ++u) {
                const auto v = ll && component < 2 ? 1 - u : u;
                const auto element =
                    density[(p + u * n_ + (ll ? half : 0)) * full_ + q +
                            v * n_ + (ll ? half : 0)];
                if constexpr (ll) {
                  value +=
                      spin_value.template operator()<component>(v, element);
                } else {
                  value += element;
                }
              }
              packed[base] = (transpose ? phase : 1.) * value;
            }
          }
        }
      };
      if (transpose) {
        [&]<std::size_t... component>(std::index_sequence<component...>) {
          (pack.template operator()<component>(), ...);
        }(std::make_index_sequence<4>{});
      } else {
        pack.template operator()<0>();
      }
      // Component-major panels stack M for A or K for A^T; one GEMM covers
      // all four components, with Pauli factors on the matching side.
      ArrayRequire(
          BlasGemm(transpose ? BlasOperation::kTranspose : BlasOperation::kNone,
                   BlasOperation::kNone, m * (transpose ? 1 : 4), lanes,
                   k * (transpose ? 4 : 1), C{plan_.Contraction(1).factor},
                   matrix, stride, packed, lanes, C{}, result, lanes),
          ArrayErrorCode::kBackend);
      auto* output = worker.jk.Data() + (exchange ? square_ : 0);
      for (std::size_t i = 0; i < shape[rows[0]]; ++i) {
        for (std::size_t j = 0; j < shape[rows[1]]; ++j) {
          auto p = first[rows[0]] + i, q = first[rows[1]] + j;
          if (free[0] != rows[0]) {
            std::swap(p, q);
          }
          const auto base = (i * shape[rows[1]] + j) * lanes;
          for (std::size_t u = 0; u < 2; ++u) {
            for (std::size_t v = 0; v < 2; ++v) {
              C value{};
              if (transpose) {
                value = exchange ? result[base + 2 * u + v]
                                 : (u == v ? result[base] : C{});
              } else {
                const auto merge = [&]<std::size_t component>() {
                  const auto* part = result + component * m * lanes + base;
                  C term{};
                  if constexpr (exchange) {
                    const auto spin =
                        component < 2 ? 1 - (ll ? v : u) : (ll ? v : u);
                    term = spin_value.template operator()<component>(
                        ll ? spin : u, part[ll ? 2 * u + spin : 2 * spin + v]);
                  } else if (v == (component < 2 ? 1 - u : u)) {
                    term =
                        spin_value.template operator()<component>(u, part[0]);
                  }
                  value += ((t & 1) && component < 3 ? -1. : 1.) * term;
                };
                [&]<std::size_t... component>(
                    std::index_sequence<component...>) {
                  (merge.template operator()<component>(), ...);
                }(std::make_index_sequence<4>{});
              }
              output[(p + u * n_ + (ll ? 0 : half)) * full_ + q + v * n_ +
                     (exchange ? (ll ? half : 0) : (ll ? 0 : half))] += value;
            }
          }
        }
      }
    };
    if (with_j) {
      for (std::size_t t = 0; t < 4; ++t) {
        if (keep[t]) {
          const auto [a, b, c, d] = orbit[t];
          contract.template operator()<false, false>(raw, {0, 1}, {2, 3},
                                                     {a, b}, {d, c}, t);
          contract.template operator()<false, true>(raw, {0, 1}, {2, 3}, {c, d},
                                                    {b, a}, t);
        }
      }
    }
    if (with_k) {
      for (std::size_t family = 0; family < 2; ++family) {
        const std::array rows{0UZ, family ? 2UZ : 3UZ},
            cols{1UZ, family ? 3UZ : 2UZ};
        for (std::size_t component = 0; component < 4; ++component) {
          PermutePairPanelInto(raw + component * cells, shape, family,
                               scratch + component * cells);
        }
        for (std::size_t t = 0; t < 4; ++t) {
          if (keep[t] && ((t == 1 || t == 2) == (family == 1))) {
            const auto [a, b, c, d] = orbit[t];
            contract.template operator()<true, false>(scratch, rows, cols,
                                                      {a, d}, {b, c}, t);
            contract.template operator()<true, true>(scratch, rows, cols,
                                                     {c, b}, {d, a}, t);
          }
        }
      }
    }
  }
  template <bool ssss>
  void RunBlock(Worker& worker, const std::array<std::size_t, 4>& shells,
                const std::array<std::size_t, 4>& first,
                const std::array<std::size_t, 4>& shape, std::size_t task,
                bool with_j, bool with_k, const double* raw = nullptr) {
    constexpr std::size_t components = ssss ? 16 : 4;
    const std::array dimensions{components, shape[0], shape[1], shape[2],
                                shape[3]};
    if constexpr (ssss) {
      if (!raw && cached_.Size()) {
        const auto p = PairIndex(shells[0], shells[1], PairKind::kSymmetric);
        const auto q = PairIndex(shells[2], shells[3], PairKind::kSymmetric);
        raw = cached_.Data() +
              16 * (cache_index_.Span()[p][1] +
                    shape[0] * shape[1] * cache_index_.Span()[q][0]);
      }
    }
    if (!raw) {
      const NDArray<double, 5> tensor(worker.block.Span(), dimensions);
      const std::array target{tensor.AsDynamic()};
      const std::array inputs{molecule_};
      worker.engines[ssss ? 1 : 0]->ComputeBatch(inputs, task, target);
      ++worker.calls;
      raw = worker.block.Data();
    }
    const auto orbit = JKWorkspace<C>::SpinorOrbit({0, 1, 2, 3});
    std::array<bool, 8> keep{};
    for (std::size_t t = 0; t < (ssss ? 8U : 4U); ++t) {
      keep[t] = true;
      for (std::size_t previous = 0; previous < t; ++previous) {
        bool same = true;
        for (std::size_t axis = 0; axis < 4; ++axis) {
          same &= shells[orbit[t][axis]] == shells[orbit[previous][axis]];
        }
        keep[t] &= !same;
      }
    }
    if constexpr (!ssss) {
      ContractSSLL(worker, raw, first, shape, keep, with_j, with_k);
      return;
    }
    constexpr auto terms = NonzeroTerms<ssss>();
    const auto cells = ArrayProduct(shape);
    const std::array size{2 * shape[0], 2 * shape[1], 2 * shape[2],
                          2 * shape[3]};
    const auto spin_cells = ArrayMultiply(16, cells);
    const auto extent = *std::ranges::max_element(size);
    auto* matrix = worker.gemm.Data();
    auto* scratch = matrix + spin_cells;
    auto* packed = scratch + spin_cells;
    auto* result = packed + extent * extent;
    const auto* density = values_.Data();
    const auto half = 2 * n_;
    const double factor = plan_.Contraction(ssss ? 3 : 1).factor;
    const auto expand = [&]<std::size_t spin>() {
      constexpr auto coefficients = terms[spin];
      const auto [ni, nj, nk, nl] = shape;
      const auto count = cells;
      const auto scale = factor;
      const auto* source = raw;
      auto* target = matrix;
      std::size_t linear = 0;
      for (std::size_t i = 0; i < ni; ++i) {
        const auto p = i + ((spin >> 3) & 1) * ni;
        for (std::size_t j = 0; j < nj; ++j) {
          const auto q = j + ((spin >> 2) & 1) * nj;
          for (std::size_t k = 0; k < nk; ++k) {
            const auto r = k + ((spin >> 1) & 1) * nk;
            auto* row = target +
                        ((p * (2 * nj) + q) * (2 * nk) + r) * (2 * nl) +
                        (spin & 1) * nl;
            for (std::size_t l = 0; l < nl; ++l, ++linear) {
              C value{};
              for (std::size_t t = 0; t < coefficients.count; ++t) {
                value += coefficients.value[t] *
                         source[coefficients.index[t] * count + linear];
              }
              row[l] = scale * value;
            }
          }
        }
      }
    };
    [&]<std::size_t... spin>(std::index_sequence<spin...>) {
      (expand.template operator()<spin>(), ...);
    }(std::make_index_sequence<16>{});
    // Only the density and output pairs carry reversal phases; the mature
    // GEMM loop consumes contiguous matrices exactly as in ContractSpinorBlock.
    const auto pair = [&](std::array<std::size_t, 2> axes, std::size_t i,
                          std::size_t j, unsigned mask, bool swap) {
      std::array<std::size_t, 2> index{};
      int phase = 1;
      const std::array local{i, j};
      for (std::size_t a = 0; a < 2; ++a) {
        const auto axis = axes[a];
        auto spin = local[a] / shape[axis];
        if (mask & (1U << axis)) {
          phase *= spin ? -1 : 1;
          spin ^= 1;
        }
        index[a] = first[axis] + local[a] % shape[axis] + spin * n_;
      }
      if (swap) {
        std::swap(index[0], index[1]);
      }
      return std::pair{index, phase};
    };
    const auto contract =
        [&](const C* block, std::array<std::size_t, 2> rows,
            std::array<std::size_t, 2> cols, std::array<std::size_t, 2> free,
            std::array<std::size_t, 2> sum, unsigned mask,
            std::array<std::size_t, 2> input_slots,
            std::array<std::size_t, 2> output_slots, bool exchange) {
          auto* output = worker.jk.Data() + (exchange ? square_ : 0);
          ContractPairPanelInto<1>(
              block, size, rows, cols, free, sum, packed, result,
              [&](auto axes, auto i, auto j, bool swap) {
                const auto [index, phase] = pair(axes, i, j, mask, swap);
                return as<double>(phase) *
                       density[(index[0] + input_slots[0] * half) * full_ +
                               index[1] + input_slots[1] * half];
              },
              [&](auto axes, auto i, auto j, bool swap, C value) {
                const auto [index, phase] = pair(axes, i, j, mask, swap);
                output[(index[0] + output_slots[0] * half) * full_ + index[1] +
                       output_slots[1] * half] += as<double>(phase) * value;
              });
        };
    const auto apply = [&](const C* block, std::array<std::size_t, 2> rows,
                           std::array<std::size_t, 2> cols, std::size_t t,
                           bool exchange) {
      const auto [a, b, c, d] = orbit[t];
      const auto mask = (t & 1 ? 3U : 0U) | (t & 2 ? 12U : 0U);
      if constexpr (ssss) {
        contract(block, rows, cols, {a, exchange ? d : b},
                 {exchange ? b : d, c}, mask, {1, 1}, {1, 1}, exchange);
      } else {
        contract(block, rows, cols, {a, exchange ? d : b},
                 {exchange ? b : d, c}, mask, {exchange ? 1UZ : 0UZ, 0},
                 {1, exchange ? 0UZ : 1UZ}, exchange);
        contract(block, rows, cols, {c, exchange ? b : d},
                 {exchange ? d : b, a}, mask, {exchange ? 0UZ : 1UZ, 1},
                 {0, exchange ? 1UZ : 0UZ}, exchange);
      }
    };
    if (with_j) {
      for (std::size_t t = 0; t < (ssss ? 8U : 4U); ++t) {
        if (keep[t]) {
          apply(matrix, {0, 1}, {2, 3}, t, false);
        }
      }
    }
    if (!with_k) {
      return;
    }
    for (std::size_t family = 0; family < 2; ++family) {
      const std::array rows{0UZ, family ? 2UZ : 3UZ},
          cols{1UZ, family ? 3UZ : 2UZ};
      PermutePairPanelInto(matrix, size, family, scratch);
      for (std::size_t t = 0; t < (ssss ? 8U : 4U); ++t) {
        if (keep[t] && (((t & 3) == 1 || (t & 3) == 2) == (family == 1))) {
          apply(scratch, rows, cols, t, true);
        }
      }
    }
  }

  RkbJKWorkspace& parent_;
  const RkbJKPlan& plan_;
  ExecutionContext& context_;
  MoleView molecule_;
  std::size_t n_, full_, square_, external_ = 0;
  Allocator allocator_;
  PmrResource resource_;
  std::array<std::optional<GtoPlan>, 2> real_;
  std::pmr::vector<Worker> workers_;
  GtoSpinorTransform angular_;
  Buffer<C> values_;
  Buffer<std::array<std::size_t, 2>> pairs_;
  Buffer<double> cached_;
  Buffer<std::uint8_t> packet_shells_;
  Buffer<std::array<std::size_t, 2>> cache_index_;
};
inline std::size_t RkbJKWorkspace::CacheSSSS(std::size_t byte_limit) {
  ArrayRequire(static_cast<bool>(pauli_), ArrayErrorCode::kLayout);
  return pauli_->CacheSSSS(byte_limit);
}
inline bool RkbJKWorkspace::PreparePauli(ExecutionContext& context) {
  const auto extra = PauliExternalBytes(plan_), used = AdmittedBytes();
  if (ArraySizeAdd(used, extra) >= plan_.Limit()) {
    return false;
  }
  pauli_budget_.emplace(budget_.GetAllocator(), plan_.Limit() - used - extra);
  try {
    const auto allocator = pauli_budget_->GetAllocator();
    auto candidate =
        std::allocate_shared<Pauli>(ResourceAllocator<Pauli>(allocator), *this,
                                    context, allocator, pauli_budget_->Limit());
    ArrayRequire(candidate->ExternalPayloadBytes() <= extra,
                 ArrayErrorCode::kWorkspace);
    external_bytes_ =
        ArraySizeAdd(external_bytes_, candidate->ExternalPayloadBytes());
    pauli_ = std::move(candidate);
    return true;
  } catch (const std::bad_alloc&) {
    pauli_budget_.reset();
  } catch (const ArrayError& error) {
    pauli_budget_.reset();
    if (error.Code() != ArrayErrorCode::kWorkspace) {
      throw;
    }
  }
  return false;
}
inline void RkbJKWorkspace::CheckPauli(
    std::span<const DensityView<Scalar>> densities,
    std::span<const JKOutput<Scalar>> outputs, bool with_j, bool with_k) {
  pauli_->Check(densities, outputs, with_j, with_k);
}
inline JKReport RkbJKWorkspace::ComputePauli(NDArray<const Scalar, 2> density,
                                             bool with_j, bool with_k,
                                             DiracCoulombLevel level,
                                             std::optional<JKTaskRange> tasks) {
  return pauli_->Compute(density, with_j, with_k, level, tasks);
}
inline RkbJKWorkspace::TaskLayout RkbJKWorkspace::Tasks(
    DiracCoulombLevel level) const {
  const bool direct = plan_.Kernel(0).Algorithm() == JKAlgorithm::kDirect;
  TaskLayout result;
  for (auto i : plan_.ActiveTerms(level)) {
    if (i && JointFitted()) {
      result.ranges[i] = result.ranges[0];
      continue;
    }
    if (i == 2 && direct) {
      // SSLL and LLSS share one integral task and two private accumulators.
      result.ranges[i] = result.ranges[1];
      continue;
    }
    const auto count =
        i == 1 && pauli_ ? pauli_->TaskCount() : bindings_[i]->TaskCount();
    result.ranges[i] = {result.count, ArraySizeAdd(result.count, count)};
    result.count = result.ranges[i].end;
    if (i == 1 && pauli_) {
      break;
    }
  }
  return result;
}
inline std::size_t RkbJKWorkspace::TaskCount(DiracCoulombLevel level) const {
  return Tasks(level).count;
}
inline std::size_t RkbJKWorkspace::TaskBatches(JKTaskRange range,
                                               DiracCoulombLevel level) const {
  const auto layout = Tasks(level);
  ArrayRequire(
      range.begin <= range.end && range.step > 0 && range.end <= layout.count,
      ArrayErrorCode::kShape);
  if (plan_.Kernel(0).Algorithm() == JKAlgorithm::kInCore) {
    return 0;
  }
  std::size_t result = 0;
  for (auto i : plan_.ActiveTerms(level)) {
    if (i == 2) {
      continue;
    }
    const auto selected = range.Intersect(layout.ranges[i]);
    result = ArraySizeAdd(result, i == 1 && pauli_
                                      ? pauli_->TaskBatches(selected, level)
                                      : selected.Count());
  }
  return result;
}
inline BasisDigest RkbJKWorkspace::DirectTaskIdentity() const {
  BasisHash hash;
  hash.Text("autoqc-rkb-jk-tasks-v3-serpentine");
  hash.Word(static_cast<bool>(pauli_));
  hash.Word(pauli_ && pauli_->HasSSSSCache());
  for (std::size_t i = 0; i < plan_.TermCount(); ++i) {
    for (auto byte : bindings_[i]->DirectTaskIdentity()) {
      hash.Byte(byte);
    }
    const auto term = plan_.Contraction(i);
    for (auto component : term.components) {
      hash.Word(component);
    }
    hash.Word(std::bit_cast<std::uint64_t>(term.factor));
  }
  return hash.Finish();
}
inline JKReport GetJKInto(
    RkbJKWorkspace& workspace,
    std::span<const DensityView<std::complex<double>>> densities,
    std::span<const JKOutput<std::complex<double>>> outputs, bool with_j = true,
    bool with_k = true, GtoWrite write = GtoWrite::kAssign,
    DiracCoulombLevel level = DiracCoulombLevel::kSSSS) {
  return workspace.Compute(densities, outputs, with_j, with_k, write, level);
}

enum class SpinorMOIntegralLayout : std::uint8_t {
  kGeneral,
  kRowMajor,
  kCanonicalPairs,
  kDensityPairs
};

// The borrowed consumer must finish using each tile before returning.
struct SpinorMOPairRowSink {
  using Scalar = std::complex<double>;
  std::size_t tile_rows;
  void* state;
  void (*write)(void*, std::size_t, NDArray<const Scalar, 2>);

  std::size_t Rows(std::size_t pairs) const {
    ArrayRequire(state && write && (tile_rows || pairs == 0),
                 ArrayErrorCode::kLayout);
    return std::min(tile_rows, pairs);
  }
};

struct SpinorMOPair {
  std::size_t p, q, address;
};

enum class SpinorMOPairComponent : std::uint8_t { kAll, kCoulomb, kMagnetic };

template <class T>
struct SpinorMOPairBlockOf {
  std::span<const SpinorMOPair> bra, ket;
  NDArray<T, 2> values;
  SpinorMOPairComponent component = SpinorMOPairComponent::kAll;
  std::size_t bra_offset = 0, ket_offset = 0;
};
using SpinorMOPairBlock = SpinorMOPairBlockOf<std::complex<double>>;

// Optional ordered tables shared by the rectangles of each component.
struct SpinorMODensityPanels {
  std::span<const SpinorMOPair> bra, ket;
};
struct SpinorMODensityPanelSet {
  SpinorMODensityPanels coulomb, magnetic;
};

// Borrowed plan and caller-owned complex chemists' integrals. Direct mode
// uses shell pair panels and stages the quartic output for general layouts.
// Coefficient rows use the plan frame: native 2C or physical RKB coordinates.
// Direct mode streams each raw integral kernel once into active pair matrices.
template <class Plan, class PairScalar = std::complex<double>>
class SpinorMOIntegralWorkspace {
 public:
  using Scalar = std::complex<double>;
  using PairBlock = SpinorMOPairBlockOf<PairScalar>;
  static_assert(std::is_same_v<PairScalar, Scalar> ||
                std::is_same_v<PairScalar, double>);
  static_assert(std::is_same_v<Plan, RkbJKPlan> ||
                std::is_same_v<Plan, JKPlan<Scalar>>);
  using JKBinding = std::conditional_t<std::is_same_v<Plan, RkbJKPlan>,
                                       RkbJKWorkspace, JKWorkspace<Scalar>>;
  // interaction_scale multiplies the two-electron operator, including Jc-Kc.
  // The canonical pair bounds size the caller tile and the contraction scratch.
  // Zero uses the full pair count. A reduced column bound admits only blocks.
  // Density-pair layout accepts selected ordered (p,q) without a wedge.
  // The optional compensated real sum has one double and one residual per
  // value.
  SpinorMOIntegralWorkspace(
      const Plan& plan, std::size_t active, std::size_t batch,
      Allocator allocator, EinsumExecutionPolicy execution = {},
      double interaction_scale = 1.,
      SpinorMOIntegralLayout output_layout = SpinorMOIntegralLayout::kGeneral,
      std::size_t max_pair_rows = 0, std::size_t max_pair_columns = 0,
      SpinorMODensityPanelSet density_panels = {},
      std::size_t pair_accumulator_elements = 0)
      : plan_(plan),
        active_(active),
        batch_(batch),
        interaction_scale_(interaction_scale),
        output_layout_(output_layout),
        pair_rows_(PairRows(active, output_layout, max_pair_rows)),
        pair_columns_(PairRows(active, output_layout, max_pair_columns)),
        density_panels_(density_panels),
        fixed_bytes_(FixedBytes(plan, active, batch, output_layout, pair_rows_,
                                pair_columns_)),
        budget_(allocator, RkbJKPlan::Remaining(plan.Limit(), fixed_bytes_)),
        resource_(budget_.GetAllocator()),
        densities_(&resource_),
        outputs_(&resource_) {
    ArrayRequire(std::isfinite(interaction_scale_), ArrayErrorCode::kNumeric);
    const auto pairs = OutputPairs(active_, output_layout_);
    for (const auto panels :
         {density_panels_.coulomb, density_panels_.magnetic}) {
      ArrayRequire(
          panels.bra.empty() == panels.ket.empty() &&
              panels.bra.size() <= pairs && panels.ket.size() <= pairs &&
              (panels.bra.empty() ||
               output_layout_ == SpinorMOIntegralLayout::kDensityPairs),
          ArrayErrorCode::kLayout);
      for (const auto indices : {panels.bra, panels.ket}) {
        for (const auto& pair : indices) {
          ArrayRequire(pair.p < active_ && pair.q < active_,
                       ArrayErrorCode::kBounds);
        }
      }
    }
    if constexpr (std::is_same_v<PairScalar, double>) {
      ArrayRequire(UsesDensityPanels(), ArrayErrorCode::kLayout);
    }
    if (pair_accumulator_elements) {
      if constexpr (std::same_as<PairScalar, double>) {
        pair_sums_ = GtoAllocate<double>(budget_.GetAllocator(),
                                         pair_accumulator_elements);
        pair_residuals_ = GtoAllocate<float>(budget_.GetAllocator(),
                                             pair_accumulator_elements);
      } else {
        ArrayRequire(
            output_layout_ == SpinorMOIntegralLayout::kCanonicalPairs ||
                UsesDensityPanels(),
            ArrayErrorCode::kLayout);
        complex_pair_sums_ = GtoAllocate<std::complex<long double>>(
            budget_.GetAllocator(), pair_accumulator_elements);
      }
    }
    const auto n = plan.Frame().dimension;
    const auto square = ArrayMultiply(n, n), rect = ArrayMultiply(n, active);
    const auto lanes = ArrayMultiply(ArrayMultiply(2, batch), square);
    values_ = GtoAllocate<Scalar>(
        budget_.GetAllocator(),
        ArraySizeAdd(lanes, ArraySizeAdd(ArrayMultiply(2, rect),
                                         ArrayMultiply(active, active))));
    densities_.resize(batch);
    outputs_.resize(batch);
    for (std::size_t h = 0; h < batch; ++h) {
      densities_[h] = {plan.Frame(), Matrix(h * square, n, n).AsConst(),
                       DensitySymmetry::kGeneral};
      const auto j = Matrix((batch + h) * square, n, n);
      outputs_[h] = {j, j};
    }
    coeff_ = Matrix(lanes, n, active);
    temporary_ = Matrix(lanes + rect, n, active);
    projected_ = Matrix(lanes + 2 * rect, active, active);
    // Both contractions have continuous matrices; arbitrary caller strides are
    // handled once by the coefficient copy, not packed on every orbital pair.
    ArrayRequire(
        MatmulWorkspace(outputs_[0].j, coeff_, temporary_) == 0 &&
            MatmulWorkspace(coeff_.Adjoint(), temporary_, projected_) == 0,
        ArrayErrorCode::kWorkspace);
    if (Kernel(plan, 0).Algorithm() == JKAlgorithm::kDirect) {
      const auto& kernel = Kernel(plan, 0);
      const auto offsets =
          kernel.Molecule()
              .layout.ao_loc[as<std::size_t>(kernel.Frame().representation)];
      std::size_t extent = 0;
      for (std::size_t i = 1; i < offsets.size(); ++i) {
        extent = std::max(extent, offsets[i] - offsets[i - 1]);
      }
      const auto pair_extent = ArrayMultiply(extent, extent);
      const auto integer_limit =
          as<std::size_t>(std::numeric_limits<int>::max());
      ArrayRequire(pair_extent <= integer_limit && pairs <= integer_limit,
                   ArrayErrorCode::kOverflow);
      if constexpr (std::is_same_v<PairScalar, double>) {
        ArrayRequire(pair_extent <= integer_limit / 2,
                     ArrayErrorCode::kOverflow);
      }
      const auto width =
          std::max({pair_columns_, density_panels_.coulomb.ket.size(),
                    density_panels_.magnetic.ket.size()});
      const auto height =
          std::max({pair_rows_, density_panels_.coulomb.bra.size(),
                    density_panels_.magnetic.bra.size()});
      stream_panel_ = ArrayMultiply(pair_extent, width);
      const bool blocks =
          output_layout_ == SpinorMOIntegralLayout::kCanonicalPairs ||
          output_layout_ == SpinorMOIntegralLayout::kDensityPairs;
      stream_bra_panel_ =
          blocks ? ArrayMultiply(pair_extent, height) : stream_panel_;
      std::size_t staging = 0;
      if (output_layout_ == SpinorMOIntegralLayout::kGeneral) {
        staging = ArrayMultiply(pairs, pairs);
      } else if (blocks && pairs && !UsesDensityPanels()) {
        staging = ArrayMultiply(pair_extent, pair_extent);
      }
      stream_values_ = GtoAllocate<Scalar>(
          budget_.GetAllocator(),
          ArraySizeAdd(
              ArraySizeAdd(ArrayMultiply(2, stream_bra_panel_), stream_panel_),
              staging));
    }
    jk_.emplace(plan, batch, budget_.GetAllocator(), execution);
    ArrayRequire(
        jk_->ExternalPayloadBytes() <= JKBinding::ExternalPayloadBytes(plan),
        ArrayErrorCode::kWorkspace);
  }
  SpinorMOIntegralWorkspace(const SpinorMOIntegralWorkspace&) = delete;
  SpinorMOIntegralWorkspace& operator=(const SpinorMOIntegralWorkspace&) =
      delete;
  ~SpinorMOIntegralWorkspace() = default;
  std::size_t ControlledBytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t AdmittedBytes() const {
    return ArraySizeAdd(fixed_bytes_, ControlledBytes());
  }
  std::size_t FrozenCoreAdmittedBytes() const {
    const auto n = plan_.Frame().dimension;
    const auto caller =
        ArrayMultiply(ArraySizeAdd(ArrayMultiply(2, ArrayMultiply(n, n)),
                                   ArrayMultiply(active_, active_)),
                      sizeof(Scalar));
    return ArraySizeAdd(AdmittedBytes(), caller);
  }
  // Admit optional compensation after the mandatory shell workspace.
  bool TryPrepareRealPairCompensation(std::size_t elements)
    requires std::same_as<PairScalar, double>
  {
    if (pair_sums_.Size()) {
      return pair_sums_.Size() == elements;
    }
    constexpr auto bytes_per_element = sizeof(double) + sizeof(float);
    const auto slack =
        plan_.Limit() - std::min(plan_.Limit(), FrozenCoreAdmittedBytes());
    if (elements > slack / bytes_per_element) {
      return false;
    }
    const auto allocator = budget_.GetAllocator();
    auto sums = Buffer<double>::CreateForOverwrite(allocator, elements);
    if (!sums) {
      return false;
    }
    auto residuals = Buffer<float>::CreateForOverwrite(allocator, elements);
    if (!residuals) {
      return false;
    }
    pair_sums_ = std::move(sums).Value();
    pair_residuals_ = std::move(residuals).Value();
    return true;
  }
  bool TryCacheDensityPanels() {
    if (density_panel_cache_.Size()) {
      return true;
    }
    if (!UsesDensityPanels()) {
      return false;
    }
    const auto elements = ArraySizeAdd(stream_bra_panel_, stream_panel_);
    const auto slack =
        plan_.Limit() - std::min(plan_.Limit(), FrozenCoreAdmittedBytes());
    if (!elements || elements > slack / sizeof(Scalar)) {
      return false;
    }
    auto storage =
        Buffer<Scalar>::CreateForOverwrite(budget_.GetAllocator(), elements);
    if (!storage) {
      return false;
    }
    density_panel_cache_ = std::move(storage).Value();
    return true;
  }
  // Incremental provider scratch for a wider canonical tile. The caller
  // separately accounts for the added output rows.
  std::size_t CanonicalRowScratchBytes() const {
    ArrayRequire(output_layout_ == SpinorMOIntegralLayout::kCanonicalPairs &&
                     pair_rows_ != 0,
                 ArrayErrorCode::kLayout);
    const auto panels =
        ArrayMultiply(stream_bra_panel_ / pair_rows_, 2 * sizeof(Scalar));
    return ArraySizeAdd(
        panels,
        complex_pair_sums_.Size()
            ? ArrayMultiply(pair_columns_, sizeof(std::complex<long double>))
            : 0);
  }

  // Reserve a rank-local prefix for repeated canonical sweeps. Failure to
  // allocate the optional cache leaves the prepared direct path usable.
  std::size_t CacheCanonicalShellBlocks(JKTaskRange tasks,
                                        std::size_t byte_limit) {
    ArrayRequire(output_layout_ == SpinorMOIntegralLayout::kCanonicalPairs,
                 ArrayErrorCode::kLayout);
    (void)tasks.Count();
    const auto admitted = FrozenCoreAdmittedBytes();
    if (shell_cache_ || admitted >= plan_.Limit()) {
      return 0;
    }
    const auto bytes = std::min(byte_limit, plan_.Limit() - admitted);
    auto storage = Buffer<Scalar>::CreateForOverwrite(budget_.GetAllocator(),
                                                      bytes / sizeof(Scalar));
    if (storage && storage.Value().Size()) {
      const auto actual = storage.Value().Bytes();
      shell_cache_.emplace(std::move(storage).Value());
      shell_cache_tasks_ = tasks;
      return actual;
    }
    return 0;
  }

  // Overwrites g[p,q,r,s] = (pq|rs), without antisymmetrization or real-s8
  // assumptions. A backend failure can invalidate partially written output.
  JKReport Into(const AOFrame& frame, NDArray<const Scalar, 2> coefficients,
                NDArray<Scalar, 4> output) {
    const auto n = plan_.Frame().dimension;
    const std::array cshape{n, active_};
    ArrayRequire(frame == plan_.Frame() &&
                     std::ranges::equal(coefficients.shape(), cshape),
                 ArrayErrorCode::kLayout);
    CheckIntegralOutput(coefficients, output);
    if (output.Size() == 0) {
      return {};
    }
    CopyInto(coefficients, coeff_);
    if (Kernel(plan_, 0).Algorithm() == JKAlgorithm::kDirect) {
      return StreamInto(output);
    }
    const Timer<> timer;
    const auto pairs = ArrayMultiply(active_, active_);
    for (std::size_t begin = 0; begin < pairs;) {
      const auto count = std::min(batch_, pairs - begin);
      for (std::size_t h = 0; h < batch_; ++h) {
        const auto d = Matrix(h * n * n, n, n);
        if (h >= count) {
          FillInto(d, Scalar{});
          continue;
        }
        const auto r = (begin + h) / active_, s = (begin + h) % active_;
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            d.At({i, j}) = coeff_.At({i, s}) * std::conj(coeff_.At({j, r}));
          }
        }
      }
      GetJKInto(*jk_, densities_, outputs_, true, false);
      for (std::size_t h = 0; h < count; ++h) {
        MatmulInto(outputs_[h].j, coeff_, temporary_);
        MatmulInto(coeff_.Adjoint(), temporary_, projected_);
        const auto r = (begin + h) / active_, s = (begin + h) % active_;
        for (std::size_t p = 0; p < active_; ++p) {
          for (std::size_t q = 0; q < active_; ++q) {
            output.At({p, q, r, s}) =
                interaction_scale_ * projected_.At({p, q});
          }
        }
      }
      begin += count;
    }
    return {0, 0, timer.Elapsed().wall};
  }

  // Dc is a frozen occupied-spinor density in the same plan frame.
  // Returns Enuc + Tr[Dc (h4 + (Jc-Kc)/2)] and writes Ca†(h4+Jc-Kc)Ca.
  // This is an algebraic frozen-density transform, not a no-pair selector.
  double FrozenCoreInto(const DensityView<Scalar>& core,
                        NDArray<const Scalar, 2> hcore,
                        NDArray<const Scalar, 2> coefficients,
                        NDArray<Scalar, 2> output, double nuclear_energy) {
    CheckFrozenCore(core, hcore, coefficients, output, nuclear_energy);
    const auto n = plan_.Frame().dimension;
    CopyInto(coefficients, coeff_);
    CopyInto(core.matrix, Matrix(0, n, n));
    for (std::size_t h = 1; h < batch_; ++h) {
      FillInto(Matrix(h * n * n, n, n), Scalar{});
    }
    auto potential = outputs_[0].j;
    CopyInto(hcore, potential);
    MatmulInto(potential, coeff_, temporary_);
    MatmulInto(coeff_.Adjoint(), temporary_, projected_);
    double energy = nuclear_energy;
    const auto trace = [&](auto matrix) {
      double value = 0;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          value += std::real(core.matrix.At({i, j}) * matrix.At({j, i}));
        }
      }
      return value;
    };
    energy += trace(potential);
    // Two prepared sweeps reuse the same J/K buffer. This one-time core
    // preparation does not enlarge every active-pair lane to store both.
    for (const bool exchange : {false, true}) {
      GetJKInto(*jk_, densities_, outputs_, !exchange, exchange);
      const auto scale = exchange ? -interaction_scale_ : interaction_scale_;
      energy += .5 * scale * trace(potential);
      MatmulInto(potential, coeff_, temporary_);
      MatmulInto(coeff_.Adjoint(), temporary_, projected_, {}, Scalar{scale},
                 Scalar{1});
    }
    ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
    for (const auto value : projected_.Storage()) {
      ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kNumeric);
    }
    CopyInto(projected_, output);
    return energy;
  }

  // One direct shell traversal produces both the inactive Fock projection and
  // active ERIs. In-core uses the already evaluated integral cache. No new
  // workspace; backend/numerical failure may invalidate both outputs.
  std::pair<double, JKReport> FrozenCoreAndIntegralsInto(
      const DensityView<Scalar>& core, NDArray<const Scalar, 2> hcore,
      NDArray<const Scalar, 2> coefficients, NDArray<Scalar, 2> hactive,
      NDArray<Scalar, 4> integrals, double nuclear_energy) {
    return FrozenCoreAndIntegrals(core, hcore, coefficients, hactive, integrals,
                                  nuclear_energy);
  }

  // Direct-only <pq||rs> in row-major strict pair order. Both pairs ascend.
  std::pair<double, JKReport> FrozenCoreAndPairIntegralsInto(
      const DensityView<Scalar>& core, NDArray<const Scalar, 2> hcore,
      NDArray<const Scalar, 2> coefficients, NDArray<Scalar, 2> hactive,
      NDArray<Scalar, 2> integrals, double nuclear_energy) {
    const auto pairs = OutputPairs(active_, output_layout_);
    ArrayRequire(integrals.shape()[0] == pairs, ArrayErrorCode::kShape);
    return FrozenCoreAndPairRowsInto(core, hcore, coefficients, hactive, 0,
                                     integrals, nuclear_energy);
  }

  // Overwrites a contiguous interval of canonical bra rows, with every ket
  // column present in each row. One direct shell sweep per nonempty tile.
  JKReport PairRowsInto(const AOFrame& frame,
                        NDArray<const Scalar, 2> coefficients,
                        std::size_t first_row, NDArray<Scalar, 2> integrals) {
    const std::array cshape{plan_.Frame().dimension, active_};
    ArrayRequire(frame == plan_.Frame() &&
                     std::ranges::equal(coefficients.shape(), cshape),
                 ArrayErrorCode::kLayout);
    CheckIntegralOutput(coefficients, integrals, first_row);
    if (integrals.Size() == 0) {
      return {};
    }
    CopyInto(coefficients, coeff_);
    return StreamInto(integrals, first_row);
  }

  // Fuses one pair tile with frozen-core preparation. Remaining tiles use
  // PairRowsInto with the same coefficient frame and order.
  std::pair<double, JKReport> FrozenCoreAndPairRowsInto(
      const DensityView<Scalar>& core, NDArray<const Scalar, 2> hcore,
      NDArray<const Scalar, 2> coefficients, NDArray<Scalar, 2> hactive,
      std::size_t first_row, NDArray<Scalar, 2> integrals,
      double nuclear_energy) {
    return FrozenCoreAndIntegrals(core, hcore, coefficients, hactive, integrals,
                                  nuclear_energy, first_row);
  }

  // All blocks share a direct AO sweep. The workspace layout selects
  // ascending antisymmetric pairs or ordered chemists' density pairs.
  // A task subset returns additive outputs. Only a sequence starting at
  // zero includes the bare one-body and nuclear contributions.
  std::pair<double, JKReport> FrozenCoreAndPairBlocksInto(
      const DensityView<Scalar>& core, NDArray<const Scalar, 2> hcore,
      NDArray<const Scalar, 2> coefficients, NDArray<Scalar, 2> hactive,
      std::span<const PairBlock> blocks, double nuclear_energy,
      JKTaskRange tasks = {0, kMaxAllocation}) {
    if (blocks.empty()) {
      ArrayRequire(OutputPairs(active_, output_layout_) == 0,
                   ArrayErrorCode::kLayout);
    }
    return FrozenCoreAndIntegrals(core, hcore, coefficients, hactive,
                                  NDArray<Scalar, 2>{}, nuclear_energy, 0,
                                  blocks, tasks);
  }

  void PairBlocksInto(const AOFrame& frame,
                      NDArray<const Scalar, 2> coefficients,
                      std::span<const PairBlock> blocks,
                      JKTaskRange tasks = {0, kMaxAllocation},
                      const EinsumExecutionPolicy* contractions = nullptr) {
    ArrayRequire(frame == plan_.Frame() &&
                     coefficients.shape()[0] == frame.dimension &&
                     coefficients.shape()[1] == active_,
                 ArrayErrorCode::kLayout);
    CheckPairBlocks(coefficients, blocks);
    if (!blocks.empty()) {
      CopyInto(coefficients, coeff_);
      (void)StreamInto(NDArray<Scalar, 2>{}, 0, blocks, nullptr, tasks,
                       contractions);
    }
  }

  // Writes the inactive result and emits the complete pair matrix, reusing a
  // single caller-owned row tile. JKReport counts every direct shell sweep.
  std::pair<double, JKReport> StreamFrozenCoreAndPairRows(
      const DensityView<Scalar>& core, NDArray<const Scalar, 2> hcore,
      NDArray<const Scalar, 2> coefficients, NDArray<Scalar, 2> hactive,
      std::span<Scalar> tile, SpinorMOPairRowSink sink, double nuclear_energy) {
    const auto pairs = OutputPairs(active_, output_layout_);
    const auto rows = sink.Rows(pairs);
    ArrayRequire(tile.size() == ArrayMultiply(rows, pairs),
                 ArrayErrorCode::kShape);
    const auto [energy, first_report] =
        FrozenCoreAndPairRowsInto(core, hcore, coefficients, hactive, 0,
                                  {tile, {rows, pairs}}, nuclear_energy);
    auto report = first_report;
    if (rows) {
      sink.write(sink.state, 0, {tile, {rows, pairs}});
    }
    for (std::size_t first = rows; first < pairs;) {
      const auto count = std::min(rows, pairs - first);
      const NDArray<Scalar, 2> block(tile, {count, pairs});
      const auto additional =
          PairRowsInto(core.frame, coefficients, first, block);
      sink.write(sink.state, first, block.AsConst());
      report.integral_batches =
          ArraySizeAdd(report.integral_batches, additional.integral_batches);
      report.shell_quartets =
          ArraySizeAdd(report.shell_quartets, additional.shell_quartets);
      report.wall_seconds += additional.wall_seconds;
      first += count;
    }
    return {energy, report};
  }

 private:
  template <std::size_t rank>
  std::pair<double, JKReport> FrozenCoreAndIntegrals(
      const DensityView<Scalar>& core, NDArray<const Scalar, 2> hcore,
      NDArray<const Scalar, 2> coefficients, NDArray<Scalar, 2> hactive,
      NDArray<Scalar, rank> integrals, double nuclear_energy,
      std::size_t first_row = 0, std::span<const PairBlock> blocks = {},
      JKTaskRange tasks = {0, kMaxAllocation}) {
    CheckFrozenCore(core, hcore, coefficients, hactive, nuclear_energy);
    if constexpr (rank == 2) {
      if (blocks.empty()) {
        CheckIntegralOutput(coefficients, integrals, first_row);
      } else {
        CheckPairBlocks(coefficients, blocks);
        for (const auto& block : blocks) {
          ArrayCheckOutput(block.values, core.matrix, hcore, hactive);
        }
      }
    } else {
      CheckIntegralOutput(coefficients, integrals);
    }
    ArrayCheckOutput(integrals, core.matrix, hcore, hactive);
    ArrayCheckOutput(hactive, integrals);
    if constexpr (rank == 4) {
      if (Kernel(plan_, 0).Algorithm() == JKAlgorithm::kInCore) {
        const auto energy =
            FrozenCoreInto(core, hcore, coefficients, hactive, nuclear_energy);
        return {energy, Into(core.frame, coefficients, integrals)};
      }
    }
    const auto n = plan_.Frame().dimension;
    CopyInto(coefficients, coeff_);
    const auto density = Matrix(0, n, n), potential = outputs_[0].j;
    CopyInto(core.matrix, density);
    const bool include_reference = tasks.begin == 0;
    if (include_reference) {
      CopyInto(hcore, potential);
    } else {
      FillInto(potential, Scalar{});
    }
    const auto report = StreamInto(
        integrals, first_row, blocks,
        [&](const auto& first, auto block, const RkbContraction& term,
            const auto& axes, std::size_t base) {
          const auto shape = block.shape();
          const auto factor = interaction_scale_ * term.factor;
          for (std::size_t i = 0; i < shape[0]; ++i) {
            for (std::size_t j = 0; j < shape[1]; ++j) {
              for (std::size_t k = 0; k < shape[2]; ++k) {
                for (std::size_t l = 0; l < shape[3]; ++l) {
                  const std::array index{i, j, k, l};
                  const auto ao = [&](std::size_t leg) {
                    return first[axes[leg]] + index[axes[leg]] +
                           term.components[leg] * base;
                  };
                  const auto p = ao(0), q = ao(1), r = ao(2), t = ao(3);
                  const auto value = block.At({i, j, k, l}) * factor;
                  potential.At({p, q}) += value * density.At({t, r});
                  potential.At({p, t}) -= value * density.At({q, r});
                }
              }
            }
          }
        },
        tasks);
    double energy = include_reference ? nuclear_energy : 0.;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const auto reverse = hcore.At({j, i});
        energy += .5 * std::real(density.At({i, j}) *
                                 (potential.At({j, i}) +
                                  (include_reference ? reverse : Scalar{})));
      }
    }
    ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
    MatmulInto(potential, coeff_, temporary_);
    MatmulInto(coeff_.Adjoint(), temporary_, projected_);
    for (auto value : projected_.Storage()) {
      ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kNumeric);
    }
    CopyInto(projected_, hactive);
    return {energy, report};
  }

  void CheckPairBlocks(NDArray<const Scalar, 2> coefficients,
                       std::span<const PairBlock> blocks) const {
    const bool density =
        output_layout_ == SpinorMOIntegralLayout::kDensityPairs;
    ArrayRequire(
        density || output_layout_ == SpinorMOIntegralLayout::kCanonicalPairs,
        ArrayErrorCode::kLayout);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      const auto& [bra, ket, values, component, bra_offset, ket_offset] =
          blocks[i];
      ArrayRequire(bra.size() <= pair_rows_ && ket.size() <= pair_columns_ &&
                       values.shape()[0] == bra.size() &&
                       values.shape()[1] == ket.size() &&
                       !values.IsConjugated() &&
                       values.IsContiguous(ArrayOrder::kRowMajor),
                   ArrayErrorCode::kShape);
      ArrayRequire(component <= SpinorMOPairComponent::kMagnetic &&
                       (density || component == SpinorMOPairComponent::kAll),
                   ArrayErrorCode::kLayout);
      if (UsesDensityPanels()) {
        const auto panels = DensityPanels(component);
        const auto matches = [](auto whole, auto part, auto begin) {
          return begin <= whole.size() && part.size() <= whole.size() - begin &&
                 (part.empty() || whole.subspan(begin).data() == part.data());
        };
        ArrayRequire(component != SpinorMOPairComponent::kAll &&
                         matches(panels.bra, bra, bra_offset) &&
                         matches(panels.ket, ket, ket_offset),
                     ArrayErrorCode::kLayout);
      }
      for (auto indices : {bra, ket}) {
        for (const auto& pair : indices) {
          ArrayRequire(pair.p < active_ && pair.q < active_ &&
                           (density || pair.p < pair.q),
                       ArrayErrorCode::kBounds);
        }
        for (const auto& block : blocks) {
          ArrayCheckScratch(indices, block.values);
        }
      }
      CheckBindings(coefficients, values);
      ArrayCheckScratch(blocks, values);
      for (const auto& other : blocks.first(i)) {
        ArrayCheckOutput(values, other.values);
      }
    }
  }

  void CheckIntegralOutput(NDArray<const Scalar, 2> coefficients,
                           NDArray<Scalar, 2> output,
                           std::size_t first_row) const {
    const auto pairs = OutputPairs(active_, output_layout_);
    ArrayRequire(output_layout_ == SpinorMOIntegralLayout::kCanonicalPairs &&
                     !output.IsConjugated() &&
                     output.IsContiguous(ArrayOrder::kRowMajor),
                 ArrayErrorCode::kLayout);
    const auto rows = output.shape()[0];
    ArrayRequire(first_row <= pairs && rows <= pairs - first_row,
                 ArrayErrorCode::kBounds);
    ArrayRequire(output.shape()[1] == pairs && rows <= pair_rows_ &&
                     pair_columns_ == pairs,
                 ArrayErrorCode::kShape);
    CheckBindings(coefficients, output);
  }
  void CheckIntegralOutput(NDArray<const Scalar, 2> coefficients,
                           NDArray<Scalar, 4> output) const {
    ArrayRequire(
        (output_layout_ == SpinorMOIntegralLayout::kGeneral ||
         output_layout_ == SpinorMOIntegralLayout::kRowMajor) &&
            !output.IsConjugated() &&
            std::ranges::equal(output.shape(), std::array{active_, active_,
                                                          active_, active_}) &&
            (output_layout_ == SpinorMOIntegralLayout::kGeneral ||
             output.IsContiguous(ArrayOrder::kRowMajor)),
        ArrayErrorCode::kLayout);
    CheckBindings(coefficients, output);
  }
  void CheckFrozenCore(const DensityView<Scalar>& core,
                       NDArray<const Scalar, 2> hcore,
                       NDArray<const Scalar, 2> coefficients,
                       NDArray<Scalar, 2> output, double nuclear_energy) const {
    const auto n = plan_.Frame().dimension;
    const std::array square{n, n}, cshape{n, active_}, oshape{active_, active_};
    ArrayRequire(core.frame == plan_.Frame() &&
                     core.symmetry <= DensitySymmetry::kHermitian &&
                     !output.IsConjugated() &&
                     std::ranges::equal(core.matrix.shape(), square) &&
                     std::ranges::equal(hcore.shape(), square) &&
                     std::ranges::equal(coefficients.shape(), cshape) &&
                     std::ranges::equal(output.shape(), oshape),
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(nuclear_energy), ArrayErrorCode::kNumeric);
    CheckBindings(coefficients, output);
    ArrayCheckOutput(output, core.matrix, hcore);
    ArrayCheckScratch(values_.Span(), core.matrix, hcore);
    // Reserve the additional caller core/H4/hactive, while retaining the
    // active-integral output reservation so both outputs may coexist.
    ArrayRequire(FrozenCoreAdmittedBytes() <= plan_.Limit(),
                 ArrayErrorCode::kWorkspace);
    for (const auto& matrix : {core.matrix, hcore}) {
      double scale = 0, defect = 0;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
          const auto a = matrix.At({i, j}), b = matrix.At({j, i});
          ArrayRequire(std::isfinite(std::abs(a)) &&
                           std::isfinite(std::abs(b)) &&
                           std::isfinite(std::abs(a - std::conj(b))),
                       ArrayErrorCode::kNumeric);
          scale = std::max({scale, std::abs(a), std::abs(b)});
          defect = std::max(defect, std::abs(a - std::conj(b)));
        }
      }
      ArrayRequire(defect <= 1e-11 * std::max(1., scale),
                   ArrayErrorCode::kNumeric);
    }
  }
  bool UsesDensityPanels() const {
    return !density_panels_.coulomb.bra.empty() ||
           !density_panels_.magnetic.bra.empty();
  }

  SpinorMODensityPanels DensityPanels(SpinorMOPairComponent component) const {
    return component == SpinorMOPairComponent::kMagnetic
               ? density_panels_.magnetic
               : density_panels_.coulomb;
  }

  struct DensityPanelCache {
    using Key = std::array<std::size_t, 5>;
    std::array<std::optional<Key>, 2> keys;
    std::size_t recent = 0;
  };

  void ContractDensityPanels(std::size_t kernel, const auto& first,
                             NDArray<const Scalar, 4> block,
                             const RkbContraction& term,
                             const std::array<int, 4>& axes, std::size_t base,
                             std::span<const PairBlock> blocks,
                             std::array<DensityPanelCache, 2>& panel_caches) {
    const auto component = [&] {
      if constexpr (std::is_same_v<Plan, RkbJKPlan>) {
        if (plan_.MagneticKernel(kernel)) {
          return SpinorMOPairComponent::kMagnetic;
        }
      }
      return SpinorMOPairComponent::kCoulomb;
    }();
    const auto panels = DensityPanels(component);
    if (panels.bra.empty()) {
      return;
    }
    const auto shape = block.shape();
    auto* left = stream_values_.Data();
    auto* right = left + stream_bra_panel_;
    auto* half = right + stream_panel_;
    auto* alternate_bra = density_panel_cache_.Data();
    auto* alternate_ket =
        alternate_bra ? alternate_bra + stream_bra_panel_ : nullptr;
    const auto pack = [&]<bool transposed>(std::span<const SpinorMOPair> pairs,
                                           std::size_t leg, Scalar*& output,
                                           Scalar* alternate) {
      const auto a = axes[leg], b = axes[leg + 1];
      const auto left = first[a] + term.components[leg] * base;
      const auto right = first[b] + term.components[leg + 1] * base;
      const auto count = shape[a] * shape[b];
      if (alternate) {
        const typename DensityPanelCache::Key key{
            as<std::size_t>(component), left, right, shape[a], shape[b]};
        auto& cache = panel_caches[leg / 2];
        if (cache.keys[cache.recent] != key) {
          cache.recent ^= 1;
        }
        if (cache.recent) {
          output = alternate;
        }
        if (cache.keys[cache.recent] == key) {
          return count;
        }
        cache.keys[cache.recent] = key;
      }
      auto* out = output;
      for (auto i = 0UZ; i < shape[a]; ++i) {
        const auto* ci = coeff_.data() + (left + i) * active_;
        for (auto j = 0UZ; j < shape[b]; ++j) {
          const auto* cj = coeff_.data() + (right + j) * active_;
          if constexpr (transposed) {
            const auto ao = i * shape[b] + j;
            for (auto index = 0UZ; index < pairs.size(); ++index) {
              const auto& pair = pairs[index];
              out[index * count + ao] = std::conj(ci[pair.p]) * cj[pair.q];
            }
          } else {
            for (const auto& pair : pairs) {
              *out++ = std::conj(ci[pair.p]) * cj[pair.q];
            }
          }
        }
      }
      return count;
    };
    constexpr bool kReal = std::is_same_v<PairScalar, double>;
    const auto left_ao =
        pack.template operator()<false>(panels.bra, 0, left, alternate_bra);
    const auto right_ao =
        pack.template operator()<kReal>(panels.ket, 2, right, alternate_ket);
    const auto left_width = panels.bra.size(), right_width = panels.ket.size();
    constexpr auto kNone = BlasOperation::kNone;
    constexpr auto kTranspose = BlasOperation::kTranspose;
    const bool exchange = term.order == JKIntegralOrder::kPairExchange;
    // All rectangles share the same left contraction in chemists' order.
    ArrayRequire(
        BlasGemm(kTranspose, exchange ? kTranspose : kNone, left_width,
                 right_ao, left_ao, Scalar{1}, left, left_width, block.data(),
                 shape[2] * shape[3], Scalar{}, half, right_ao),
        ArrayErrorCode::kBackend);
    const auto factor = PairScalar{interaction_scale_ * term.factor};
    if constexpr (kReal) {
      // Re(a*b) is the Euclidean product of (Re(a), -Im(a)) and
      // (Re(b), Im(b)). Only the certified real component is accumulated.
      for (auto& value : std::span(half, left_width * right_ao)) {
        value = std::conj(value);
      }
    }
    for (const auto& group : blocks) {
      const auto elements = group.values.Size();
      if (group.component == component && elements) {
        const auto* a = half + group.bra_offset * right_ao;
        const auto m = group.bra.size(), n = group.ket.size();
        bool ok;
        if constexpr (kReal) {
          const auto* b = right + group.ket_offset * right_ao;
          ok = BlasGemm(kNone, kTranspose, m, n, 2 * right_ao, factor,
                        reinterpret_cast<const double*>(a), 2 * right_ao,
                        reinterpret_cast<const double*>(b), 2 * right_ao, 1.,
                        group.values.data(), n);
        } else {
          const auto* b = right + group.ket_offset;
          // Terminal Kramers rectangles are too small to amortize BLAS packing.
          if (elements <= 8 && factor != Scalar{}) {
            BlasNativeGemm<Scalar, kNone, kNone>(
                m, n, right_ao, factor, a, right_ao, b, right_width, Scalar{1},
                group.values.data(), n);
            continue;
          }
          ok = BlasGemm(kNone, kNone, m, n, right_ao, factor, a, right_ao, b,
                        right_width, Scalar{1}, group.values.data(), n);
        }
        ArrayRequire(ok, ArrayErrorCode::kBackend);
      }
    }
  }

  void MergeDensityPairs(std::span<const PairBlock> blocks, bool finish)
    requires std::same_as<PairScalar, double>
  {
    auto sums = pair_sums_.Span();
    auto residuals = pair_residuals_.Span();
    for (const auto& group : blocks) {
      auto tile = group.values.Storage().subspan(group.values.Origin(),
                                                 group.values.Size());
      for (auto i = 0UZ; i < tile.size(); ++i) {
        // TwoSum recovers the rounded-off part even for opposite signs.
        const auto previous = sums[i];
        const auto total = previous + tile[i];
        const auto rounding = total - previous;
        const auto error =
            (previous - (total - rounding)) + (tile[i] - rounding);
        const auto correction = as<double>(residuals[i]) + error;
        const auto updated = total + correction;
        if (finish) {
          tile[i] = updated;
        } else {
          // Renormalize before rounding the low part to its storage type.
          const auto folded = updated - total;
          residuals[i] =
              as<float>((total - (updated - folded)) + (correction - folded));
          sums[i] = updated;
          tile[i] = 0.;
        }
      }
      sums = sums.subspan(tile.size());
      residuals = residuals.subspan(tile.size());
    }
  }

  void MergeComplexPairs(std::span<const PairBlock> blocks, bool finish)
    requires std::same_as<PairScalar, Scalar>
  {
    auto sums = complex_pair_sums_.Span();
    for (const auto& group : blocks) {
      auto tile = group.values.Storage().subspan(group.values.Origin(),
                                                 group.values.Size());
      for (auto i = 0UZ; i < tile.size(); ++i) {
        sums[i] += tile[i];
        tile[i] = finish ? as<Scalar>(sums[i]) : Scalar{};
      }
      sums = sums.subspan(tile.size());
    }
  }

  template <std::size_t rank, class Accumulate = std::nullptr_t>
  JKReport StreamInto(NDArray<Scalar, rank> output, std::size_t first_row = 0,
                      std::span<const PairBlock> blocks = {},
                      Accumulate&& accumulate = nullptr,
                      JKTaskRange tasks = {0, kMaxAllocation},
                      const EinsumExecutionPolicy* contractions = nullptr) {
    const Timer<> timer;
    constexpr bool canonical = rank == 2;
    const bool density =
        canonical && output_layout_ == SpinorMOIntegralLayout::kDensityPairs;
    const bool antisymmetric =
        canonical && output_layout_ == SpinorMOIntegralLayout::kCanonicalPairs;
    const auto left_second = antisymmetric ? 2UZ : 1UZ;
    const auto right_first = antisymmetric ? 1UZ : 2UZ;
    const auto pairs = OutputPairs(active_, output_layout_);
    const bool staged = output_layout_ == SpinorMOIntegralLayout::kGeneral;
    const auto bra = canonical ? output.shape()[0] : pairs;
    const bool partial = canonical && bra < pairs;
    const auto start =
        canonical && bra
            ? PairCoordinates(first_row, active_, PairKind::kAntisymmetric)
            : std::array<std::size_t, 2>{};
    const auto temporary_offset = stream_bra_panel_ + stream_panel_;
    const auto staging_offset = temporary_offset + stream_bra_panel_;
    const auto result = [&] {
      if constexpr (canonical) {
        return output;
      } else {
        return staged ? NDArray<Scalar, 2>(
                            stream_values_.Span().subspan(staging_offset),
                            {pairs, pairs})
                      : output.template Reshape<2>({pairs, pairs});
      }
    }();
    if (complex_pair_sums_.Size()) {
      auto count = 0UZ;
      for (const auto& group : blocks) {
        count = ArraySizeAdd(count, group.values.Size());
      }
      ArrayRequire((antisymmetric || density) && count > 0 &&
                       count <= complex_pair_sums_.Size(),
                   ArrayErrorCode::kWorkspace);
      std::ranges::fill(complex_pair_sums_.Span(), std::complex<long double>{});
    }
    FillInto(result, Scalar{});
    for (const auto& group : blocks) {
      FillInto(group.values, PairScalar{});
    }
    [[maybe_unused]] const bool merge_pairs = pair_sums_.Size() != 0;
    if constexpr (std::same_as<PairScalar, double>) {
      if (merge_pairs) {
        auto elements = 0UZ;
        for (const auto& group : blocks) {
          elements = ArraySizeAdd(elements, group.values.Size());
        }
        ArrayRequire(elements == pair_sums_.Size(), ArrayErrorCode::kWorkspace);
        std::ranges::fill(pair_sums_.Span(), 0.);
        std::ranges::fill(pair_residuals_.Span(), 0.F);
      }
    }
    [[maybe_unused]] auto density_terms = 0UZ;
    // AO origins identify the packed data only within one coefficient sweep.
    std::array<DensityPanelCache, 2> panel_caches{};
    auto complex_terms = 0UZ;
    const auto merge_complex_pairs = [&] {
      if constexpr (std::same_as<PairScalar, Scalar>) {
        const auto interval = density ? 128UZ : 32UZ;
        if (complex_pair_sums_.Size() && ++complex_terms == interval) {
          MergeComplexPairs(blocks, false);
          complex_terms = 0;
        }
      }
    };
    const auto transform = [&](std::size_t kernel, const auto& first,
                               auto block, const RkbContraction& term,
                               bool paired = false) {
      const auto shape = block.shape();
      const bool exchange = term.order == JKIntegralOrder::kPairExchange;
      const std::array<int, 4> axes =
          exchange ? std::array{2, 3, 0, 1} : std::array{0, 1, 2, 3};
      const auto rows = shape[axes[0]] * shape[axes[left_second]];
      const auto base = Kernel(plan_, kernel).Frame().dimension;
      if constexpr (!std::is_same_v<Accumulate, std::nullptr_t>) {
        accumulate(first, block, term, axes, base);
        if (paired) {
          const auto [a, b, c, d] = term.components;
          const auto [i, j, k, l] = axes;
          const RkbContraction other{kernel, {c, d, a, b}, term.factor};
          accumulate(first, block, other, std::array{k, l, i, j}, base);
        }
      }
      if constexpr (canonical) {
        if (UsesDensityPanels()) {
          ContractDensityPanels(kernel, first, block, term, axes, base, blocks,
                                panel_caches);
          if constexpr (std::same_as<PairScalar, double>) {
            // Limit the number of DGEMM updates before merging each block.
            constexpr auto kTermsPerMerge = 64UZ;
            if (merge_pairs && ++density_terms == kTermsPerMerge) {
              MergeDensityPairs(blocks, false);
              density_terms = 0;
            }
          } else {
            merge_complex_pairs();
          }
          return;
        }
      }
      const auto pair_coefficients =
          [&](std::size_t slot, std::size_t leg0, std::size_t leg1,
              std::span<const SpinorMOPair> selected = {}) {
            const auto axis0 = axes[leg0], axis1 = axes[leg1];
            const auto count = shape[axis0] * shape[axis1];
            const auto width =
                selected.empty() ? (slot == 0 ? bra : pairs) : selected.size();
            const NDArray<Scalar, 2> panel(
                stream_values_.Span().subspan(slot * stream_bra_panel_,
                                              count * width),
                {count, width});
            for (std::size_t i = 0; i < shape[axis0]; ++i) {
              for (std::size_t j = 0; j < shape[axis1]; ++j) {
                const auto ci = first[axis0] + i + term.components[leg0] * base;
                const auto cj = first[axis1] + j + term.components[leg1] * base;
                if constexpr (canonical) {
                  const auto a = coeff_.data() + ci * active_;
                  const auto b = coeff_.data() + cj * active_;
                  auto* packed = panel.data() + (i * shape[axis1] + j) * width;
                  // Electron exchange reverses the ket wedge. Combining
                  // its mate gives a wedge on the bra as well.
                  const auto coefficient = [&](std::size_t p, std::size_t q) {
                    const auto direct = a[p] * b[q];
                    if (slot != 0) {
                      return direct - a[q] * b[p];
                    }
                    return std::conj(paired ? direct - a[q] * b[p] : direct);
                  };
                  if (!selected.empty()) {
                    if (density) {
                      for (const auto& [p, q, address] : selected) {
                        *packed++ = std::conj(a[p]) * b[q];
                      }
                    } else {
                      for (const auto& [p, q, address] : selected) {
                        *packed++ = coefficient(p, q);
                      }
                    }
                  } else if (slot == 0 && partial) {
                    auto [q, p] = start;
                    for (std::size_t r = 0; r < width; ++r) {
                      packed[r] = coefficient(p, q);
                      if (++p == q) {
                        ++q;
                        p = 0;
                      }
                    }
                  } else {
                    for (std::size_t q = 1UZ; q < active_; ++q) {
                      for (std::size_t p = 0UZ; p < q; ++p) {
                        *packed++ = coefficient(p, q);
                      }
                    }
                  }
                } else {
                  for (std::size_t p = 0; p < active_; ++p) {
                    for (std::size_t q = 0; q < active_; ++q) {
                      panel.At({i * shape[axis1] + j, p * active_ + q}) =
                          std::conj(coeff_.At({ci, p})) * coeff_.At({cj, q});
                    }
                  }
                }
              }
            }
            return panel;
          };
      if (!bra && blocks.empty()) {
        return;
      }
      const auto prefactor = Scalar{interaction_scale_ * term.factor};
      const auto scratch = stream_values_.Span().subspan(temporary_offset);
      if constexpr (canonical) {
        // The antisymmetric layout regroups the AO bra legs and uses a ket
        // wedge. The density layout preserves chemists' pairs.
        const auto ordered = block.TransposeView(
            {axes[0], axes[left_second], axes[right_first], axes[3]});
        const NDArray<Scalar, 4> raw(
            stream_values_.Span().subspan(staging_offset, block.Size()),
            {shape[axes[0]], shape[axes[left_second]], shape[axes[right_first]],
             shape[axes[3]]});
        CopyInto(ordered, raw);
        const auto multiply = [&](auto a, auto b, auto c,
                                  Scalar alpha = Scalar{1},
                                  Scalar beta = Scalar{}) {
          if (contractions) {
            MatmulInto(*contractions, a, b, c, {}, alpha, beta);
          } else {
            MatmulInto(a, b, c, {}, alpha, beta);
          }
        };
        const auto contract = [&](NDArray<Scalar, 2> values,
                                  std::span<const SpinorMOPair> selected_bra,
                                  std::span<const SpinorMOPair> selected_ket) {
          const auto left = pair_coefficients(0, 0, left_second, selected_bra);
          const auto right = pair_coefficients(1, right_first, 3, selected_ket);
          const auto matrix = raw.Reshape<2>({rows, right.shape()[0]});
          if (values.shape()[0] < values.shape()[1]) {
            // The shorter pair dimension bounds the intermediate width.
            const auto size = values.shape()[0];
            const NDArray<Scalar, 2> temporary(
                scratch.first(size * right.shape()[0]),
                {size, right.shape()[0]});
            multiply(left.TransposeView({1, 0}), matrix, temporary);
            multiply(temporary, right, values, prefactor, Scalar{1});
          } else {
            const auto size = values.shape()[1];
            const NDArray<Scalar, 2> temporary(scratch.first(rows * size),
                                               {rows, size});
            multiply(matrix, right, temporary);
            multiply(left.TransposeView({1, 0}), temporary, values, prefactor,
                     Scalar{1});
          }
        };
        if constexpr (std::is_same_v<PairScalar, Scalar>) {
          if (blocks.empty()) {
            contract(result, {}, {});
            return;
          }
          const auto component = [&] {
            if constexpr (std::is_same_v<Plan, RkbJKPlan>) {
              if (density && plan_.MagneticKernel(kernel)) {
                return SpinorMOPairComponent::kMagnetic;
              }
            }
            return SpinorMOPairComponent::kCoulomb;
          }();
          for (const auto& group : blocks) {
            if (group.values.Size() &&
                (group.component == SpinorMOPairComponent::kAll ||
                 group.component == component)) {
              contract(group.values, group.bra, group.ket);
            }
          }
          merge_complex_pairs();
        }
      } else {
        const auto left = pair_coefficients(0, 0, 1);
        const auto right = pair_coefficients(1, 2, 3);
        const NDArray<const Scalar, 2> raw(
            block.Storage(), {shape[0] * shape[1], shape[2] * shape[3]});
        const NDArray<Scalar, 2> temporary(scratch.first(rows * pairs),
                                           {rows, pairs});
        MatmulInto(exchange ? raw.TransposeView({1, 0}) : raw, right,
                   temporary);
        MatmulInto(left.TransposeView({1, 0}), temporary, result, {}, prefactor,
                   Scalar{1});
      }
    };
    auto* cache = antisymmetric && shell_cache_ && shell_cache_tasks_ == tasks
                      ? &*shell_cache_
                      : nullptr;
    if (cache) {
      cache->BeginSweep();
    }
    JKReport report;
    if constexpr (std::is_same_v<Plan, RkbJKPlan>) {
      const auto consume = [&](std::size_t kernel, const auto& first,
                               auto block, JKIntegralOrder order) {
        for (std::size_t i = 0; i < plan_.TermCount(); ++i) {
          auto term = plan_.Contraction(i);
          if (term.kernel == kernel && term.factor != 0.) {
            if (order == JKIntegralOrder::kPairExchange) {
              term.order = term.order == JKIntegralOrder::kNative
                               ? JKIntegralOrder::kPairExchange
                               : JKIntegralOrder::kNative;
            }
            transform(kernel, first, block, term);
          }
        }
      };
      if (antisymmetric) {
        report = jk_->ForEachSpinorMOPairOrbit(
            [&](std::size_t kernel, const auto& first, auto block,
                std::optional<std::size_t> mate) {
              for (auto i = 0UZ; i < plan_.TermCount(); ++i) {
                const auto term = plan_.Contraction(i);
                if (term.kernel != kernel) {
                  continue;
                }
                // SSLL and LLSS are adjacent uses of the same raw block.
                const bool ssll = i + 1 < plan_.TermCount() &&
                                  plan_.Contraction(i + 1).kernel == kernel;
                if (term.factor != 0.) {
                  transform(kernel, first, block, term, mate || ssll);
                }
                i += ssll;
              }
            },
            tasks, cache);
      } else {
        report =
            UsesDensityPanels()
                ? jk_->ForEachSpinorMOPairBlock(consume, tasks)
                : jk_->ForEachIntegralBlock(
                      [&](std::size_t kernel, const auto& first, auto block) {
                        consume(kernel, first, block, JKIntegralOrder::kNative);
                      },
                      tasks);
      }
    } else {
      if (antisymmetric) {
        report = jk_->ForEachSpinorMOPairOrbit(
            [&](const auto& first, const auto&, auto block, bool paired) {
              transform(0, first, block, {0, {0, 0, 0, 0}, 1.}, paired);
            },
            tasks, cache);
      } else if (UsesDensityPanels()) {
        report = jk_->ForEachSpinorMOPairBlock(
            [&](const auto& first, const auto&, auto block,
                JKIntegralOrder order) {
              transform(0, first, block, {0, {0, 0, 0, 0}, 1., order});
            },
            tasks);
      } else {
        report = jk_->ForEachIntegralBlock(
            [&](const auto& first, const auto&, auto block) {
              transform(0, first, block, {0, {0, 0, 0, 0}, 1.});
            },
            tasks);
      }
    }
    if (cache) {
      cache->FinishSweep();
    }
    if constexpr (std::same_as<PairScalar, double>) {
      if (merge_pairs) {
        MergeDensityPairs(blocks, true);
      }
    }
    if constexpr (std::same_as<PairScalar, Scalar>) {
      if (complex_pair_sums_.Size()) {
        MergeComplexPairs(blocks, true);
      }
    }
    for (const auto value :
         result.Storage().subspan(result.Origin(), result.Size())) {
      ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kNumeric);
    }
    for (const auto& group : blocks) {
      for (const auto value : group.values.Storage().subspan(
               group.values.Origin(), group.values.Size())) {
        ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kNumeric);
      }
    }
    if constexpr (!canonical) {
      if (staged) {
        CopyInto(result.AsConst().template Reshape<4>(
                     {active_, active_, active_, active_}),
                 output);
      }
    }
    report.wall_seconds = timer.Elapsed().wall;
    return report;
  }
  static std::size_t KernelCount(const Plan& plan) {
    if constexpr (std::is_same_v<Plan, RkbJKPlan>) {
      return plan.KernelCount();
    } else {
      return 1;
    }
  }
  static const JKPlan<Scalar>& Kernel(const Plan& plan, std::size_t index) {
    if constexpr (std::is_same_v<Plan, RkbJKPlan>) {
      return plan.Kernel(index);
    } else {
      ArrayRequire(index == 0, ArrayErrorCode::kBounds);
      return plan;
    }
  }
  static const JKPlan<Scalar>& Kernel(const Plan&&, std::size_t) = delete;
  template <class T, std::size_t rank>
  void CheckBindings(NDArray<const Scalar, 2> coefficients,
                     NDArray<T, rank> output) const {
    ArrayCheckOutput(output, coefficients);
    ArrayCheckScratch(values_.Span(), coefficients, output);
    ArrayCheckScratch(stream_values_.Span(), coefficients, output);
    ArrayCheckScratch(density_panel_cache_.Span(), coefficients, output);
    ArrayCheckScratch(pair_sums_.Span(), coefficients, output);
    ArrayCheckScratch(pair_residuals_.Span(), coefficients, output);
    ArrayCheckScratch(complex_pair_sums_.Span(), coefficients, output);
    ArrayCheckScratch(std::span(this, 1), coefficients, output);
    ArrayCheckScratch(std::span(&plan_, 1), output);
    ArrayCheckScratch(std::span(densities_), output);
    ArrayCheckScratch(std::span(outputs_), output);
    for (const auto panels :
         {density_panels_.coulomb, density_panels_.magnetic}) {
      ArrayCheckScratch(panels.bra, output);
      ArrayCheckScratch(panels.ket, output);
    }
    // Check molecular metadata and borrowed in-core ERIs before any writes.
    const NDArray<T, 2> storage(output.Storage(), {1, output.Storage().size()});
    CheckJKMoleculeOutput(Kernel(plan_, 0).Molecule(), storage);
    for (std::size_t k = 0; k < KernelCount(plan_); ++k) {
      if (!Kernel(plan_, k).Fitted() &&
          Kernel(plan_, k).Algorithm() == JKAlgorithm::kInCore) {
        const auto eri = Kernel(plan_, k).IntegralView();
        ArrayCheckOutput(output, eri.Payload());
      }
    }
    for (std::size_t i = 0; i < coefficients.Size(); ++i) {
      const auto value = coefficients.Read(coefficients.LinearOffset(i));
      ArrayRequire(std::isfinite(value.real()) && std::isfinite(value.imag()),
                   ArrayErrorCode::kNumeric);
    }
  }
  static std::size_t OutputPairs(std::size_t active,
                                 SpinorMOIntegralLayout layout) {
    return layout == SpinorMOIntegralLayout::kCanonicalPairs
               ? PairCount(active, PairKind::kAntisymmetric)
               : ArrayMultiply(active, active);
  }
  static std::size_t FixedBytes(const Plan& plan, std::size_t active,
                                std::size_t batch,
                                SpinorMOIntegralLayout layout,
                                std::size_t pair_rows,
                                std::size_t pair_columns) {
    ArrayRequire(batch > 0, ArrayErrorCode::kShape);
    ArrayRequire(layout <= SpinorMOIntegralLayout::kDensityPairs &&
                     ((layout != SpinorMOIntegralLayout::kCanonicalPairs &&
                       layout != SpinorMOIntegralLayout::kDensityPairs) ||
                      Kernel(plan, 0).Algorithm() == JKAlgorithm::kDirect),
                 ArrayErrorCode::kLayout);
    const auto n = plan.Frame().dimension;
    const auto limit = as<std::size_t>(std::numeric_limits<int>::max());
    ArrayRequire(n <= limit && active <= limit, ArrayErrorCode::kOverflow);
    const auto caller =
        ArraySizeAdd(ArrayMultiply(ArrayMultiply(n, active), sizeof(Scalar)),
                     ArrayMultiply(ArrayMultiply(pair_rows, pair_columns),
                                   sizeof(PairScalar)));
    return ArraySizeAdd(
        ArraySizeAdd(sizeof(SpinorMOIntegralWorkspace), caller),
        ArraySizeAdd(ArraySizeAdd(sizeof(plan), plan.ControlledBytes()),
                     JKBinding::ExternalPayloadBytes(plan)));
  }
  static std::size_t PairRows(std::size_t active, SpinorMOIntegralLayout layout,
                              std::size_t max_pair_rows) {
    const auto pairs = OutputPairs(active, layout);
    if (max_pair_rows == 0) {
      return pairs;
    }
    ArrayRequire((layout == SpinorMOIntegralLayout::kCanonicalPairs ||
                  layout == SpinorMOIntegralLayout::kDensityPairs),
                 ArrayErrorCode::kLayout);
    return std::min(pairs, max_pair_rows);
  }
  NDArray<Scalar, 2> Matrix(std::size_t offset, std::size_t rows,
                            std::size_t columns) {
    return {values_.Span().subspan(offset, ArrayMultiply(rows, columns)),
            {rows, columns}};
  }
  const Plan& plan_;
  std::size_t active_, batch_;
  double interaction_scale_;
  SpinorMOIntegralLayout output_layout_;
  std::size_t pair_rows_, pair_columns_;
  SpinorMODensityPanelSet density_panels_;
  std::size_t fixed_bytes_, stream_panel_ = 0;
  std::size_t stream_bra_panel_ = 0;
  BudgetAllocator<true> budget_;
  PmrResource resource_;
  std::pmr::vector<DensityView<Scalar>> densities_;
  std::pmr::vector<JKOutput<Scalar>> outputs_;
  Buffer<Scalar> values_, stream_values_, density_panel_cache_;
  Buffer<double> pair_sums_;
  Buffer<float> pair_residuals_;
  Buffer<std::complex<long double>> complex_pair_sums_;
  std::optional<JKShellBlockCache<Scalar>> shell_cache_;
  JKTaskRange shell_cache_tasks_{};
  NDArray<Scalar, 2> coeff_, temporary_, projected_;
  std::optional<JKBinding> jk_;
};

// Same scoped SDK contract, with compile-time RKB physical terms.
template <DiracOptions physical, RkbCoulomb coulomb, class Consume>
void WithJK(const Mole& molecule, GtoRequest request, JKAlgorithm algorithm,
            RkbHamiltonian<physical, coulomb> hamiltonian, std::size_t rhs,
            Consume&& consume, EinsumExecutionPolicy execution = {},
            std::size_t byte_limit = kMaxAllocation) {
  const auto limit = std::min(byte_limit, molecule.MaxMemoryBytes());
  constexpr auto fixed = sizeof(Runtime) + sizeof(ExecutionContext);
  ArrayRequire(rhs > 0, ArrayErrorCode::kShape);
  ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
  const auto policy = JKLocalExecution(algorithm, execution);
  auto contraction = execution;
  if (algorithm == JKAlgorithm::kDirect) {
    contraction.max_threads = 1;
  }
  Runtime runtime;
  ExecutionContext context(runtime, policy);
  {
    const RkbJKPlan plan(molecule.View(), request, algorithm, hamiltonian,
                         molecule.GetAllocator(), context, limit - fixed);
    RkbJKWorkspace workspace(plan, rhs, molecule.GetAllocator(), contraction,
                             &context);
    std::forward<Consume>(consume)(plan.Frame(), workspace);
  }
  context.Close();
  runtime.Shutdown();
}

using RkbMOIntegralWorkspace = SpinorMOIntegralWorkspace<RkbJKPlan>;

}  // namespace autoqc
#endif  // AUTOQC_SCF_RKB_HPP
