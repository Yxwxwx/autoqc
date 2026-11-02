#ifndef AUTOQC_SCF_RKB_HPP
#define AUTOQC_SCF_RKB_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/jk.hpp"
#include "utils/allocator.hpp"
#include "utils/einsum.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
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
    ArrayRequire(!output.IsDistributed() && !output.IsConjugated() &&
                     std::ranges::equal(output.shape(), shape),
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
  const JKPlan<Scalar>& Kernel(std::size_t index) const {
    ArrayRequire(index < KernelCount(), ArrayErrorCode::kBounds);
    return *kernels_[index];
  }
  Term Contraction(std::size_t index) const {
    ArrayRequire(index < TermCount(), ArrayErrorCode::kBounds);
    return terms_.terms[index];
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
 public:
  using Scalar = std::complex<double>;
  RkbJKWorkspace(const RkbJKPlan& plan, std::size_t rhs, Allocator allocator,
                 EinsumExecutionPolicy execution = {})
      : plan_(plan),
        rhs_(rhs),
        budget_(allocator, WorkspaceLimit(plan, rhs)),
        resource_(budget_.GetAllocator()),
        density_(&resource_),
        output_(&resource_) {
    const auto n = plan.Frame().dimension, m = n / 2;
    const auto count = ArrayMultiply(m, m), lanes = ArrayMultiply(2, rhs);
    density_.resize(lanes);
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
    for (std::size_t i = 0; i < plan.TermCount(); ++i) {
      const auto term = plan.Contraction(i);
      bindings_[i].emplace(plan.Kernel(term.kernel), lanes,
                           budget_.GetAllocator(), execution, term.order);
      external_bytes_ =
          ArraySizeAdd(external_bytes_, bindings_[i]->ExternalPayloadBytes());
    }
  }
  RkbJKWorkspace(const RkbJKWorkspace&) = delete;
  RkbJKWorkspace& operator=(const RkbJKWorkspace&) = delete;
  ~RkbJKWorkspace() = default;
  std::size_t ControlledBytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t ExternalPayloadBytes() const {
    return external_bytes_;
  }
  static std::size_t ExternalPayloadBytes(const RkbJKPlan& plan) {
    std::size_t external = 0;
    for (std::size_t i = 0; i < plan.TermCount(); ++i) {
      const auto& kernel = plan.Kernel(plan.Contraction(i).kernel);
      external = ArraySizeAdd(
          external, JKWorkspace<Scalar>::ExternalPayloadBytes(kernel));
    }
    return external;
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
                   DiracCoulombLevel level = DiracCoulombLevel::kSSSS) {
    const Timer<> timer;
    ArrayRequire(densities.size() == rhs_ && outputs.size() == rhs_ &&
                     write <= GtoWrite::kAccumulate &&
                     level <= DiracCoulombLevel::kSSSS,
                 ArrayErrorCode::kShape);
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
        if (plan_.Kernel(i).Algorithm() == JKAlgorithm::kInCore) {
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
    std::ranges::fill(Accumulation(), Scalar{});
    JKReport report;
    for (std::size_t i = 0; i < plan_.TermCount(); ++i) {
      const auto term = plan_.Contraction(i);
      const auto [a, b, c, d] = term.components;
      if ((level == DiracCoulombLevel::kLLLL && i != 0) ||
          (level == DiracCoulombLevel::kSSLL &&
           ((a == 1 && b == 1 && c == 1 && d == 1) ||
            (a != b && plan_.Options().with_ssss &&
             plan_.Options().interaction == DiracInteraction::kBreit)))) {
        continue;
      }
      const auto& frame = plan_.Kernel(term.kernel).Frame();
      for (std::size_t h = 0; h < rhs_; ++h) {
        // J consumes D[d,c], K consumes D[b,c]; these differ for mixed blocks.
        density_[2 * h] = {frame, SpinorBlock(densities[h].matrix, d, c)};
        density_[2 * h + 1] = {frame, SpinorBlock(densities[h].matrix, b, c)};
      }
      // shortcut: two RHS lanes also compute unused J/K partners. Retain one
      // direct ERI traversal; add separate J/K lane selection if profiling
      // warrants.
      const auto part =
          GetJKInto(*bindings_[i], density_, output_, with_j, with_k);
      report.integral_batches =
          ArraySizeAdd(report.integral_batches, part.integral_batches);
      report.shell_quartets =
          ArraySizeAdd(report.shell_quartets, part.shell_quartets);
      for (std::size_t h = 0; h < rhs_; ++h) {
        if (with_j) {
          CopyInto(output_[2 * h].j, SpinorBlock(Result(h, false), a, b),
                   Scalar{term.factor}, Scalar{1});
        }
        if (with_k) {
          CopyInto(output_[2 * h + 1].k, SpinorBlock(Result(h, true), a, d),
                   Scalar{term.factor}, Scalar{1});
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
  JKReport ForEachIntegralBlock(Consumer&& consume) {
    JKReport result;
    for (std::size_t kernel = 0; kernel < plan_.KernelCount(); ++kernel) {
      std::size_t term = 0;
      while (plan_.Contraction(term).kernel != kernel) {
        ++term;
      }
      const auto report = bindings_[term]->ForEachIntegralBlock(
          [&](const auto& first, const auto&, auto block) {
            consume(kernel, first, block);
          });
      result.integral_batches =
          ArraySizeAdd(result.integral_batches, report.integral_batches);
      result.shell_quartets =
          ArraySizeAdd(result.shell_quartets, report.shell_quartets);
    }
    return result;
  }

 private:
  static std::size_t CallerBytes(const RkbJKPlan& plan, std::size_t rhs) {
    const auto n = plan.Frame().dimension;
    return ArrayMultiply(
        rhs,
        ArraySizeAdd(ArrayMultiply(ArrayMultiply(n, n), 3 * sizeof(Scalar)),
                     sizeof(DensityView<Scalar>) + sizeof(JKOutput<Scalar>)));
  }

  static std::size_t WorkspaceLimit(const RkbJKPlan& plan, std::size_t rhs) {
    ArrayRequire(rhs > 0, ArrayErrorCode::kShape);
    const auto external = ExternalPayloadBytes(plan);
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
  std::array<std::optional<JKWorkspace<Scalar>>, 8> bindings_;
};
inline JKReport GetJKInto(
    RkbJKWorkspace& workspace,
    std::span<const DensityView<std::complex<double>>> densities,
    std::span<const JKOutput<std::complex<double>>> outputs, bool with_j = true,
    bool with_k = true, GtoWrite write = GtoWrite::kAssign,
    DiracCoulombLevel level = DiracCoulombLevel::kSSSS) {
  return workspace.Compute(densities, outputs, with_j, with_k, write, level);
}

// Borrowed plan, caller-owned complex chemists' integrals. Scratch scales as
// Direct scratch includes bounded shell pair panels and an active^4 staging
// buffer, never an nao^4 tensor.
// Coefficient rows use the plan frame: native 2C or physical RKB coordinates.
// Direct mode streams each raw integral kernel once into active pair matrices.
template <class Plan>
class SpinorMOIntegralWorkspace {
 public:
  using Scalar = std::complex<double>;
  static_assert(std::is_same_v<Plan, RkbJKPlan> ||
                std::is_same_v<Plan, JKPlan<Scalar>>);
  using JKBinding = std::conditional_t<std::is_same_v<Plan, RkbJKPlan>,
                                       RkbJKWorkspace, JKWorkspace<Scalar>>;
  SpinorMOIntegralWorkspace(const Plan& plan, std::size_t active,
                            std::size_t batch, Allocator allocator,
                            EinsumExecutionPolicy execution = {})
      : plan_(plan),
        active_(active),
        batch_(batch),
        fixed_bytes_(FixedBytes(plan, active, batch)),
        budget_(allocator, RkbJKPlan::Remaining(plan.Limit(), fixed_bytes_)),
        resource_(budget_.GetAllocator()),
        densities_(&resource_),
        outputs_(&resource_) {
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
          kernel.Molecule().layout.ao_loc[static_cast<std::size_t>(
              kernel.Frame().representation)];
      std::size_t extent = 0;
      for (std::size_t i = 1; i < offsets.size(); ++i) {
        extent = std::max(extent, offsets[i] - offsets[i - 1]);
      }
      const auto pair_extent = ArrayMultiply(extent, extent);
      const auto pairs = ArrayMultiply(active, active);
      const auto integer_limit =
          static_cast<std::size_t>(std::numeric_limits<int>::max());
      ArrayRequire(pair_extent <= integer_limit && pairs <= integer_limit,
                   ArrayErrorCode::kOverflow);
      stream_panel_ = ArrayMultiply(pair_extent, pairs);
      stream_values_ = GtoAllocate<Scalar>(
          budget_.GetAllocator(), ArraySizeAdd(ArrayMultiply(3, stream_panel_),
                                               ArrayMultiply(pairs, pairs)));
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
  // Overwrites g[p,q,r,s] = (pq|rs), without antisymmetrization or real-s8
  // assumptions. A backend failure can invalidate partially written output.
  JKReport Into(const AOFrame& frame, NDArray<const Scalar, 2> coefficients,
                NDArray<Scalar, 4> output) {
    const auto n = plan_.Frame().dimension;
    const std::array cshape{n, active_};
    const std::array oshape{active_, active_, active_, active_};
    ArrayRequire(frame == plan_.Frame() && !coefficients.IsDistributed() &&
                     !output.IsDistributed() && !output.IsConjugated() &&
                     std::ranges::equal(coefficients.shape(), cshape) &&
                     std::ranges::equal(output.shape(), oshape),
                 ArrayErrorCode::kLayout);
    CheckBindings(coefficients, output);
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
            output.At({p, q, r, s}) = projected_.At({p, q});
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
      const auto sign = exchange ? -1. : 1.;
      energy += .5 * sign * trace(potential);
      MatmulInto(potential, coeff_, temporary_);
      MatmulInto(coeff_.Adjoint(), temporary_, projected_, {}, Scalar{sign},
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
    CheckFrozenCore(core, hcore, coefficients, hactive, nuclear_energy);
    ArrayRequire(
        !integrals.IsDistributed() && !integrals.IsConjugated() &&
            std::ranges::equal(integrals.shape(),
                               std::array{active_, active_, active_, active_}),
        ArrayErrorCode::kLayout);
    CheckBindings(coefficients, integrals);
    ArrayCheckOutput(integrals, core.matrix, hcore, hactive);
    ArrayCheckOutput(hactive, integrals);
    if (Kernel(plan_, 0).Algorithm() == JKAlgorithm::kInCore) {
      const auto energy =
          FrozenCoreInto(core, hcore, coefficients, hactive, nuclear_energy);
      return {energy, Into(core.frame, coefficients, integrals)};
    }
    const auto n = plan_.Frame().dimension;
    CopyInto(coefficients, coeff_);
    const auto density = Matrix(0, n, n), potential = outputs_[0].j;
    CopyInto(core.matrix, density);
    CopyInto(hcore, potential);
    const auto report =
        StreamInto(integrals, [&](const auto& first, auto block,
                                  const RkbContraction& term, const auto& axes,
                                  std::size_t base) {
          const auto shape = block.shape();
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
                  const auto value = block.At({i, j, k, l}) * term.factor;
                  potential.At({p, q}) += value * density.At({t, r});
                  potential.At({p, t}) -= value * density.At({q, r});
                }
              }
            }
          }
        });
    double energy = nuclear_energy;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        energy += .5 * std::real(density.At({i, j}) *
                                 (hcore.At({j, i}) + potential.At({j, i})));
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

 private:
  void CheckFrozenCore(const DensityView<Scalar>& core,
                       NDArray<const Scalar, 2> hcore,
                       NDArray<const Scalar, 2> coefficients,
                       NDArray<Scalar, 2> output, double nuclear_energy) const {
    const auto n = plan_.Frame().dimension;
    const std::array square{n, n}, cshape{n, active_}, oshape{active_, active_};
    ArrayRequire(core.frame == plan_.Frame() &&
                     core.symmetry <= DensitySymmetry::kHermitian &&
                     !core.matrix.IsDistributed() && !hcore.IsDistributed() &&
                     !coefficients.IsDistributed() && !output.IsDistributed() &&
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
  template <class Accumulate = std::nullptr_t>
  JKReport StreamInto(NDArray<Scalar, 4> output,
                      Accumulate&& accumulate = nullptr) {
    const Timer<> timer;
    const auto pairs = ArrayMultiply(active_, active_);
    const NDArray<Scalar, 2> result(
        stream_values_.Span().subspan(3 * stream_panel_), {pairs, pairs});
    FillInto(result, Scalar{});
    const auto transform = [&](std::size_t kernel, const auto& first,
                               auto block, const RkbContraction& term) {
      const auto shape = block.shape();
      const bool exchange = term.order == JKIntegralOrder::kPairExchange;
      const std::array<std::size_t, 4> axes =
          exchange ? std::array<std::size_t, 4>{2, 3, 0, 1}
                   : std::array<std::size_t, 4>{0, 1, 2, 3};
      const auto rows = shape[axes[0]] * shape[axes[1]];
      const auto base = Kernel(plan_, kernel).Frame().dimension;
      if constexpr (!std::is_same_v<Accumulate, std::nullptr_t>) {
        accumulate(first, block, term, axes, base);
      }
      const auto pair_coefficients = [&](std::size_t slot, std::size_t leg) {
        const auto axis0 = axes[leg], axis1 = axes[leg + 1];
        const auto count = shape[axis0] * shape[axis1];
        const NDArray<Scalar, 2> panel(
            stream_values_.Span().subspan(slot * stream_panel_, count * pairs),
            {count, pairs});
        for (std::size_t i = 0; i < shape[axis0]; ++i) {
          for (std::size_t j = 0; j < shape[axis1]; ++j) {
            const auto ci = first[axis0] + i + term.components[leg] * base;
            const auto cj = first[axis1] + j + term.components[leg + 1] * base;
            for (std::size_t p = 0; p < active_; ++p) {
              for (std::size_t q = 0; q < active_; ++q) {
                panel.At({i * shape[axis1] + j, p * active_ + q}) =
                    std::conj(coeff_.At({ci, p})) * coeff_.At({cj, q});
              }
            }
          }
        }
        return panel;
      };
      const auto left = pair_coefficients(0, 0),
                 right = pair_coefficients(1, 2);
      const NDArray<Scalar, 2> temporary(
          stream_values_.Span().subspan(2 * stream_panel_, rows * pairs),
          {rows, pairs});
      const NDArray<const Scalar, 2> raw(
          block.Storage(), {shape[0] * shape[1], shape[2] * shape[3]});
      MatmulInto(exchange ? raw.TransposeView({1, 0}) : raw, right, temporary);
      MatmulInto(left.TransposeView({1, 0}), temporary, result, {},
                 Scalar{term.factor}, Scalar{1});
    };
    JKReport report;
    if constexpr (std::is_same_v<Plan, RkbJKPlan>) {
      report = jk_->ForEachIntegralBlock(
          [&](std::size_t kernel, const auto& first, auto block) {
            for (std::size_t i = 0; i < plan_.TermCount(); ++i) {
              const auto term = plan_.Contraction(i);
              if (term.kernel == kernel) {
                transform(kernel, first, block, term);
              }
            }
          });
    } else {
      report = jk_->ForEachIntegralBlock(
          [&](const auto& first, const auto&, auto block) {
            transform(0, first, block, RkbContraction{0, {0, 0, 0, 0}, 1.});
          });
    }
    for (const auto value : result.Storage()) {
      ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kNumeric);
    }
    const NDArray<const Scalar, 4> complete(
        result.Storage(), {active_, active_, active_, active_});
    CopyInto(complete, output);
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
  template <std::size_t rank>
  void CheckBindings(NDArray<const Scalar, 2> coefficients,
                     NDArray<Scalar, rank> output) const {
    ArrayCheckOutput(output, coefficients);
    ArrayCheckScratch(values_.Span(), coefficients, output);
    ArrayCheckScratch(stream_values_.Span(), coefficients, output);
    ArrayCheckScratch(std::span(this, 1), coefficients, output);
    ArrayCheckScratch(std::span(&plan_, 1), output);
    ArrayCheckScratch(std::span(densities_), output);
    ArrayCheckScratch(std::span(outputs_), output);
    // Check molecular metadata and borrowed in-core ERIs before any writes.
    const NDArray<Scalar, 2> storage(output.Storage(),
                                     {1, output.Storage().size()});
    CheckJKMoleculeOutput(Kernel(plan_, 0).Molecule(), storage);
    for (std::size_t k = 0; k < KernelCount(plan_); ++k) {
      if (Kernel(plan_, k).Algorithm() == JKAlgorithm::kInCore) {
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
  static std::size_t FixedBytes(const Plan& plan, std::size_t active,
                                std::size_t batch) {
    ArrayRequire(batch > 0, ArrayErrorCode::kShape);
    const auto n = plan.Frame().dimension;
    const auto limit =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    ArrayRequire(n <= limit && active <= limit, ArrayErrorCode::kOverflow);
    const auto pairs = ArrayMultiply(active, active);
    const auto caller = ArrayMultiply(
        ArraySizeAdd(ArrayMultiply(n, active), ArrayMultiply(pairs, pairs)),
        sizeof(Scalar));
    return ArraySizeAdd(
        ArraySizeAdd(sizeof(SpinorMOIntegralWorkspace), caller),
        ArraySizeAdd(ArraySizeAdd(sizeof(plan), plan.ControlledBytes()),
                     JKBinding::ExternalPayloadBytes(plan)));
  }
  NDArray<Scalar, 2> Matrix(std::size_t offset, std::size_t rows,
                            std::size_t columns) {
    return {values_.Span().subspan(offset, ArrayMultiply(rows, columns)),
            {rows, columns}};
  }
  const Plan& plan_;
  std::size_t active_, batch_, fixed_bytes_, stream_panel_ = 0;
  BudgetAllocator<true> budget_;
  PmrResource resource_;
  std::pmr::vector<DensityView<Scalar>> densities_;
  std::pmr::vector<JKOutput<Scalar>> outputs_;
  Buffer<Scalar> values_, stream_values_;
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
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    const RkbJKPlan plan(molecule.View(), request, algorithm, hamiltonian,
                         molecule.GetAllocator(), context, limit - fixed);
    RkbJKWorkspace workspace(plan, rhs, molecule.GetAllocator(), execution);
    std::forward<Consume>(consume)(plan.Frame(), workspace);
  }
  context.Close();
  runtime.Shutdown();
}

using RkbMOIntegralWorkspace = SpinorMOIntegralWorkspace<RkbJKPlan>;

}  // namespace autoqc
#endif
