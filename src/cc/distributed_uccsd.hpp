#ifndef AUTOQC_CC_DISTRIBUTED_UCCSD_HPP
#define AUTOQC_CC_DISTRIBUTED_UCCSD_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "ao2mo/storage.hpp"
#include "cc/cc.hpp"
#include "cc/distributed_ccsd.hpp"
#include "cc/uccsd_storage.hpp"
#include "mol/mole_io.hpp"
#include "scf/soscf.hpp"
#include "utils/cast.hpp"
#include "utils/ga_solver.hpp"
#include "utils/mixing_storage.hpp"
#include "utils/scratch.hpp"
#include "utils/storage.hpp"
#include "wick/distributed.hpp"
#include "wick/distributed_program.hpp"

namespace autoqc {

// Input fields and amplitudes are immutable within the caller's read epochs.
// Bound physical adjoints use caller-owned write epochs and accumulate only
// after the right root and left equation have both been verified.
template <LapackScalar T>
static SolverReport UnrestrictedCCSDFieldAdjointInto(
    ExecutionContext& context, Allocator allocator,
    const std::array<DistributedWickInput<T>, 61>& inputs,
    const std::array<DistributedWickAdjoint<T>, 56>& gradients,
    const LinearSolverOptions& options, double primal_tolerance,
    std::size_t byte_limit, EinsumExecutionPolicy execution,
    std::span<T> retained_left, std::span<const WickTileSource<T>> sources,
    [[maybe_unused]] ScratchSession* files,
    [[maybe_unused]] const MoleOwner& owner,
    [[maybe_unused]] bool force_basis) {
  BudgetAllocator scratch(allocator,
                          std::min(byte_limit, context.MemoryLimit()));
  const auto a = scratch.GetAllocator();
  TensorMemoryPlan<T, 5> layout;
  std::array<GlobalArraySpec<2>, 2> singles;
  std::array<GlobalArraySpec<4>, 3> doubles;
  Buffer<T> bar, rhs, left, panel;
  std::size_t padding = 0;
  const auto setup = [&]<std::size_t rank>(GlobalArraySpec<rank>& spec,
                                           std::size_t block) {
    const auto view =
        std::get<GlobalArrayView<const T, rank>>(inputs[56 + block]);
    const auto& array = view.Descriptor();
    ArrayRequire(
        &array.Context() == &context && !view.IsConjugated() &&
            array.Distribution() != GlobalArrayDistribution::kReplicated,
        ArrayErrorCode::kLayout);
    spec.shape = array.Shape();
    spec.distribution = array.Distribution();
    for (std::size_t i = 0; i < rank; ++i) {
      spec.boundaries[i] = array.Boundaries(i);
    }
    const auto q = GlobalArray<T, rank>::Query(context, spec);
    layout.Add(std::array{q.elements}, q.alignment);
    return q.elements;
  };
  context.Validate([&] {
    options.Validate();
    ArrayRequire(std::isfinite(primal_tolerance) && primal_tolerance > 0,
                 ArrayErrorCode::kNumeric);
    ArrayRequire(SolverThreads(options.execution) <= context.ThreadLimit(),
                 ArrayErrorCode::kThread);
    std::size_t elements = 0;
    for (std::size_t i = 0; i < singles.size(); ++i) {
      elements = ArraySizeAdd(elements, setup(singles[i], i));
    }
    for (std::size_t i = 0; i < doubles.size(); ++i) {
      elements = ArraySizeAdd(elements, setup(doubles[i], i + singles.size()));
    }
    padding = layout.elements - elements;
    std::size_t panel_elements = 0;
    for (std::size_t i : {0UZ, 2UZ}) {
      std::array<std::size_t, 4> width{};
      for (std::size_t d = 0; d < width.size(); ++d) {
        const auto edges = doubles[i].boundaries[d];
        width[d] = edges.size() > 1 ? edges[1] : 0UZ;
      }
      panel_elements = std::max(panel_elements, ArrayProduct(width));
    }
    bar = GtoAllocate<T>(a, layout.elements);
    if (retained_left.empty()) {
      left = GtoAllocate<T>(a, layout.elements);
      retained_left = left.Span();
      std::ranges::fill(retained_left, T{});
    }
    ArrayRequire(retained_left.size() == layout.elements,
                 ArrayErrorCode::kLayout);
    panel = GtoAllocate<T>(a, panel_elements);
  });
  context.MatchWords(std::array<std::uint64_t, 2>{
      0x55434341444a4f49ULL, std::bit_cast<std::uint64_t>(primal_tolerance)});
  std::array<std::optional<GlobalArray<T, 2>>, 2> b1;
  std::array<std::optional<GlobalArray<T, 4>>, 3> b2;
  std::array<DistributedWickAdjoint<T>, 61> amplitude_bars, field_bars;
  for (std::size_t i = 0; i < singles.size(); ++i) {
    b1[i].emplace(context, a, singles[i], layout.Bind(bar.Span(), i));
    amplitude_bars[56 + i] = b1[i]->Handle();
  }
  for (std::size_t i = 0; i < doubles.size(); ++i) {
    b2[i].emplace(context, a, doubles[i], layout.Bind(bar.Span(), i + 2));
    amplitude_bars[58 + i] = b2[i]->Handle();
  }
  const auto space = GlobalArraySolverSpace<T, double>::Prepare(
      context, padding, b1[0]->Handle().AsConst(), b1[1]->Handle().AsConst(),
      b2[0]->Handle().AsConst(), b2[1]->Handle().AsConst(),
      b2[2]->Handle().AsConst());
  std::ranges::copy(gradients, field_bars.begin());
  const auto prepare = [&]<class Recipe>(std::type_identity<Recipe>) {
    return DistributedWickEquationPlan<T, Recipe, true>(
        context, a, inputs, scratch.AvailableBytes(), execution, sources);
  };
  auto energy = prepare(
      std::type_identity<CompactUnrestrictedCCSDEnergyPlanRecipeData>{});
  auto sa = prepare(
      std::type_identity<CompactUnrestrictedCCSDSinglesAlphaPlanRecipeData>{});
  auto sb = prepare(
      std::type_identity<CompactUnrestrictedCCSDSinglesBetaPlanRecipeData>{});
  auto aa = prepare(
      std::type_identity<CompactUnrestrictedCCSDDoublesAAPlanRecipeData>{});
  auto ab = prepare(
      std::type_identity<CompactUnrestrictedCCSDDoublesABPlanRecipeData>{});
  auto bb = prepare(
      std::type_identity<CompactUnrestrictedCCSDDoublesBBPlanRecipeData>{});
  energy.ValidateAdjoints(field_bars);

  using Space = std::remove_cvref_t<decltype(space)>;
  const auto resident_plan =
      GmresWorkspace(space, options, kMaxAllocation, true);
  const auto resident_bytes =
      ArraySizeAdd(resident_plan.Bytes(), layout.Bytes());
#if defined(AUTOQC_USE_HDF5)
  const bool disk_basis =
      files && context.MaxCount(force_basis ||
                                resident_bytes > scratch.AvailableBytes());
#else
  constexpr bool disk_basis = false;
#endif
  Buffer<std::byte> backing;
  std::optional<SolverWorkspace<Space>> krylov;
  if (!disk_basis) {
    context.Validate([&] {
      ArrayRequire(resident_bytes <= scratch.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      rhs = GtoAllocate<T>(a, layout.elements);
      auto memory = resident_plan.Allocate(a);
      ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
      backing = std::move(memory).Value();
      krylov.emplace(resident_plan, space, backing.Span());
    });
  }
  const auto cache = [&](auto& recipe) {
    recipe.PrepareCotangentBuffer(scratch.AvailableBytes());
    recipe.PrepareRemotePanelCache(scratch.AvailableBytes(), inputs.size());
  };
  const auto prepare_caches = [&] {
    cache(aa);
    cache(ab);
    cache(bb);
    cache(sa);
    cache(sb);
    cache(energy);
  };
  if (!disk_basis) {
    prepare_caches();
  }

  const auto each_bar = [&](auto&& action) {
    for (const auto& value : std::span(amplitude_bars).subspan(56)) {
      std::visit(action, value);
    }
  };
  const auto vector = [](auto span) {
    return NDArray<typename decltype(span)::element_type, 1>(span,
                                                             {span.size()});
  };
  const auto clear_bars = [&] {
    std::ranges::fill(bar.Span(), T{});
    if (context.Size() > 1) {
      each_bar([](auto x) { x.Sync(); });
    }
  };
  const auto project = [&](std::span<T> output) {
    CollectivePhase(context, [&] {
      std::size_t end = 0;
      for (std::size_t block = 0; block < layout.used; ++block) {
        const auto offset = layout.offsets[block], count = layout.counts[block];
        std::ranges::fill(output.subspan(end, offset - end), T{});
        auto target = output.subspan(offset, count);
        if (block == 2 || block == 4) {
          ProjectCCSDDoubles<false>(b2[block - 2]->Handle().AsConst(), target,
                                    panel.Span());
        } else {
          std::ranges::copy(bar.Span().subspan(offset, count), target.begin());
        }
        end = offset + count;
      }
    });
  };
  const auto residual_pullback = [&](std::span<const T> seed,
                                     const auto& bars) {
    ArrayRequire(seed.size() == layout.elements, ArrayErrorCode::kShape);
    const auto block = [&](std::size_t i) {
      return seed.subspan(layout.offsets[i], layout.counts[i]);
    };
    sa.ResidualVjpInto(b1[0]->Handle().AsConst(), block(0), bars);
    sb.ResidualVjpInto(b1[1]->Handle().AsConst(), block(1), bars);
    aa.ResidualVjpInto(b2[0]->Handle().AsConst(), block(2), bars);
    ab.ResidualVjpInto(b2[1]->Handle().AsConst(), block(3), bars);
    bb.ResidualVjpInto(b2[2]->Handle().AsConst(), block(4), bars);
  };
  SolverReport report;
  report.output_valid = false;
  const auto form_rhs = [&](std::span<T> output) {
    const auto primal = energy.Value();
    double local_norm = 0.;
    const auto accumulate = [&]<std::size_t rank>(
                                auto& recipe,
                                GlobalArrayView<const T, rank> model,
                                bool same_spin = false) {
      recipe.ForEachResidualTile(model, [&](std::size_t tile, auto values) {
        const auto shape = values.shape();
        const auto origin = model.Descriptor().TileOrigin(tile);
        for (std::size_t i = 0; i < values.Size(); ++i) {
          if constexpr (rank == 4) {
            if (same_spin) {
              auto at = origin;
              auto linear = i;
              for (std::size_t d = rank; d-- > 0;) {
                at[d] += linear % shape[d];
                linear /= shape[d];
              }
              if (at[0] == at[1] || at[2] == at[3]) {
                continue;
              }
            }
          }
          local_norm = std::hypot(
              local_norm, std::abs(values.Read(values.LinearOffset(i))));
        }
      });
    };
    accumulate(sa, b1[0]->Handle().AsConst());
    accumulate(sb, b1[1]->Handle().AsConst());
    accumulate(aa, b2[0]->Handle().AsConst(), true);
    accumulate(ab, b2[1]->Handle().AsConst());
    accumulate(bb, b2[2]->Handle().AsConst(), true);
    const auto residual = space.ReduceLocalNorm(local_norm);
    if (!SolverFinite(primal) || !std::isfinite(residual)) {
      return SolverStatus::kNonfinite;
    }
    if (residual > primal_tolerance) {
      return SolverStatus::kInvalidAssumption;
    }
    clear_bars();
    energy.ValueVjpInto(T{1}, amplitude_bars);
    project(output);
    space.Scale(-1., vector(output));
    return SolverStatus::kConverged;
  };
  const auto solve = [&] {
    const auto action = [&](auto x, auto y) {
      clear_bars();
      residual_pullback(std::span(x.data(), x.Size()), amplitude_bars);
      project(std::span(y.data(), y.Size()));
    };
    const auto x = vector(retained_left);
#if defined(AUTOQC_USE_HDF5)
    if (disk_basis) {
      std::optional<BudgetAllocator<>::Reservation> held;
      std::optional<decltype(owner.ReserveExternalBytes(0))> external;
      context.Validate([&] {
        auto reservation = scratch.ReserveBytes(kGmresFileCacheBytes);
        ArrayRequire(bool(reservation), ArrayErrorCode::kWorkspace);
        held.emplace(std::move(reservation).Value());
        external.emplace(owner.ReserveExternalBytes(kGmresFileCacheBytes));
      });
      ScratchSession basis_files(context, a, files->Directory(), "uccsd",
                                 "adjoint",
                                 {.scope = StorageScope::kRankLocal,
                                  .retention = ScratchRetention::kDelete,
                                  .max_files = 1});
      try {
        report = DiskIdentityGmresInto(
            space, action, x, options, basis_files, a, scratch.AvailableBytes(),
            force_basis, [&](auto stage) {
              prepare_caches();
              return form_rhs(std::span(stage.data(), stage.Size()));
            });
      } catch (...) {
        basis_files.Finish(false);
        throw;
      }
      basis_files.Finish(true);
    } else
#endif
    {
      const auto b = vector(std::span<const T>(rhs.Span()));
      report.status = form_rhs(rhs.Span());
      if (report.status != SolverStatus::kConverged) {
        return;
      }
      report = GlobalArrayFgmresInto(space, action, IdentityPreconditioner{}, b,
                                     x, options, *krylov);
    }
    report.output_valid = false;
    if (report.status != SolverStatus::kConverged || !report.final_verified) {
      return;
    }
    energy.ValueVjpInto(T{1}, field_bars);
    residual_pullback(retained_left, field_bars);
    bool finite = true;
    for (const auto& value : gradients) {
      std::visit(
          [&](auto x) {
            if (x.IsBound()) {
              finite &=
                  std::ranges::all_of(x.Descriptor().LocalStorage(),
                                      [](T v) { return SolverFinite(v); });
            }
          },
          value);
    }
    report.output_valid = context.MaxCount(!finite) == 0;
    if (!report.output_valid) {
      report.status = SolverStatus::kNonfinite;
    }
  };
  const auto close = [&] {
    each_bar([](auto x) {
      if (x.Descriptor().RemoteAccessOpen()) {
        x.CloseRemoteAccess();
      }
    });
  };
  try {
    if (context.Size() > 1) {
      each_bar([](auto x) { x.OpenRemoteAccess(); });
    }
    solve();
  } catch (...) {
    close();
    throw;
  }
  close();
  return report;
}

template <LapackScalar T>
static double UnrestrictedCCSDOrbitalDerivative(
    ExecutionContext& context,
    const std::array<DistributedWickInput<T>, 61>& fields,
    const std::array<DistributedWickAdjoint<T>, 56>& gradients,
    std::array<std::size_t, 2> occupied_counts, std::size_t width,
    std::size_t spin, std::size_t occupied, std::size_t virtual_orbital,
    T direction, std::span<T> panels) {
  return DistributedCollinearCCSDOrbitalDerivative<false, T>(
      context, std::span(fields).template first<56>(), gradients,
      occupied_counts, width, spin, occupied, virtual_orbital, direction,
      panels);
}

template <LapackScalar T>
static void UnrestrictedCCSDOrbitalGradient(
    ExecutionContext& context,
    const std::array<DistributedWickInput<T>, 61>& fields,
    const std::array<DistributedWickAdjoint<T>, 56>& bars, std::size_t width,
    const std::array<NDArray<T, 2>, 2>& output, std::span<T> packed,
    std::span<T> panel, std::span<T> matrix_work) {
  DistributedCollinearCCSDOrbitalGradient<false, T>(
      context, std::span(fields).template first<56>(), bars, width, output,
      packed, panel, matrix_work, {output[0].shape()[0], output[1].shape()[0]});
}

template <LapackScalar T>
class DistributedUnrestrictedCCSDResult {
 public:
  DistributedUnrestrictedCCSDResult(DistributedUnrestrictedCCSDResult&&) =
      default;
  DistributedUnrestrictedCCSDResult& operator=(
      DistributedUnrestrictedCCSDResult&&) = delete;

  const CCSDReport& Report() const& {
    return report_;
  }
  const CCSDReport& Report() const&& = delete;
  bool Converged() const {
    return report_.converged;
  }
  T CorrelationEnergy() const {
    if constexpr (std::is_arithmetic_v<T>) {
      return report_.correlation_energy;
    } else {
      return {report_.correlation_energy, report_.imaginary_energy};
    }
  }
  T TotalEnergy() const {
    return T(report_.reference_energy) + CorrelationEnergy();
  }

  GlobalArrayView<const T, 2> SinglesAlpha() const& {
    return right_.singles[0]->Handle();
  }
  GlobalArrayView<const T, 2> SinglesAlpha() const&& = delete;
  GlobalArrayView<const T, 2> SinglesBeta() const& {
    return right_.singles[1]->Handle();
  }
  GlobalArrayView<const T, 2> SinglesBeta() const&& = delete;
  GlobalArrayView<const T, 4> DoublesAA() const& {
    return right_.doubles[0]->Handle();
  }
  GlobalArrayView<const T, 4> DoublesAA() const&& = delete;
  GlobalArrayView<const T, 4> DoublesAB() const& {
    return right_.doubles[1]->Handle();
  }
  GlobalArrayView<const T, 4> DoublesAB() const&& = delete;
  GlobalArrayView<const T, 4> DoublesBB() const& {
    return right_.doubles[2]->Handle();
  }
  GlobalArrayView<const T, 4> DoublesBB() const&& = delete;

  GlobalArrayView<const T, 2> LambdaSingles(std::size_t spin) const& {
    ArrayRequire(left_.has_value() && spin < 2, ArrayErrorCode::kLayout);
    return left_->singles[spin]->Handle();
  }
  GlobalArrayView<const T, 2> LambdaSingles(std::size_t) const&& = delete;
  GlobalArrayView<const T, 4> LambdaDoubles(std::size_t block) const& {
    ArrayRequire(left_.has_value() && block < 3, ArrayErrorCode::kLayout);
    return left_->doubles[block]->Handle();
  }
  GlobalArrayView<const T, 4> LambdaDoubles(std::size_t) const&& = delete;
  std::size_t LocalBytes() const {
    return ArraySizeAdd(right_.bytes, left_ ? left_->bytes : 0);
  }

 private:
  template <class>
  friend class UnrestrictedCCSDMethod;
  template <class, CCSinglesPolicy, class>
  friend class OOCCSDMethod;
  explicit DistributedUnrestrictedCCSDResult(SCFResult<T> reference)
      : reference_(std::move(reference)) {}

  static constexpr std::size_t kWidth = 4;

  template <std::size_t rank>
  static GlobalArraySpec<rank> TileSpec(std::size_t slot,
                                        std::array<std::size_t, 2> no,
                                        std::array<std::size_t, 2> nv,
                                        std::size_t width,
                                        bool single = false) {
    GlobalArraySpec<rank> spec;
    const auto full = UnrestrictedCCSDShape(slot, no, nv);
    std::copy_n(full.begin(), rank, spec.shape.begin());
    for (std::size_t i = 0; i < rank; ++i) {
      spec.tile_shape[i] = std::max(
          1UZ, single ? spec.shape[i] : std::min(width, spec.shape[i]));
    }
    return spec;
  }

  struct StateLayout {
    StateLayout(ExecutionContext& context, std::array<std::size_t, 2> no,
                std::array<std::size_t, 2> nv, bool single = false,
                std::size_t width = kWidth) {
      const auto add =
          [&]<std::size_t rank>(const GlobalArraySpec<rank>& spec) {
            const auto q = GlobalArray<T, rank>::Query(context, spec);
            memory.Add(std::array{q.elements}, q.alignment);
            overhead = ArraySizeAdd(overhead, q.metadata_bytes);
          };
      constexpr auto first = kUnrestrictedCCSDSlots.size() - 5;
      for (std::size_t i = 0; i < singles.size(); ++i) {
        add(singles[i] = TileSpec<2>(first + i, no, nv, width, single));
      }
      for (std::size_t i = 0; i < doubles.size(); ++i) {
        add(doubles[i] =
                TileSpec<4>(first + singles.size() + i, no, nv, width, single));
      }
    }
    std::size_t Bytes() const {
      return ArraySizeAdd(memory.Bytes(), overhead);
    }

    TensorMemoryPlan<T, 5> memory;
    std::array<GlobalArraySpec<2>, 2> singles;
    std::array<GlobalArraySpec<4>, 3> doubles;
    std::size_t overhead = 0;
  };

  struct State {
    void Bind(ExecutionContext& context, Allocator allocator,
              const StateLayout& layout) {
      bytes = layout.Bytes();
      for (std::size_t i = 0; i < singles.size(); ++i) {
        singles[i].emplace(context, allocator, layout.singles[i],
                           layout.memory.Bind(values.Span(), i));
      }
      for (std::size_t i = 0; i < doubles.size(); ++i) {
        doubles[i].emplace(
            context, allocator, layout.doubles[i],
            layout.memory.Bind(values.Span(), singles.size() + i));
      }
    }

    void Allocate(ExecutionContext& context, Allocator allocator,
                  const StateLayout& layout, std::size_t room,
                  const State* seed = nullptr) {
      context.Validate([&] {
        ArrayRequire(layout.Bytes() <= room, ArrayErrorCode::kWorkspace);
        auto storage = layout.memory.Allocate(allocator);
        ArrayRequire(bool(storage), ArrayErrorCode::kWorkspace);
        values = std::move(storage).Value();
        if (seed) {
          ArrayRequire(seed->values.Size() == values.Size(),
                       ArrayErrorCode::kLayout);
          std::ranges::copy(seed->values.Span(), values.Span().begin());
        } else {
          std::ranges::fill(values.Span(), T{});
        }
      });
      Bind(context, allocator, layout);
    }

    Buffer<T> values;
    std::array<std::optional<GlobalArray<T, 2>>, 2> singles;
    std::array<std::optional<GlobalArray<T, 4>>, 3> doubles;
    std::size_t bytes = 0;
  };

  static void AccumulateRootStep(std::array<double, 2>& norms,
                                 std::span<const T> current,
                                 std::span<const T> prior, double weight) {
    ArrayRequire(current.size() == prior.size(), ArrayErrorCode::kShape);
    for (std::size_t i = 0; i < current.size(); ++i) {
      norms[0] = std::hypot(norms[0], weight * std::abs(current[i] - prior[i]));
      norms[1] = std::hypot(norms[1], weight * std::abs(prior[i]));
    }
  }

  static bool WithinRootStep(ExecutionContext& context,
                             std::array<double, 2> norms, double radius) {
    const auto scale = context.Max(std::max({1., norms[0], norms[1]}));
    for (auto& norm : norms) {
      norm /= scale;
      norm *= norm;
    }
    context.Sum(std::span(norms));
    return std::sqrt(norms[0]) <=
           radius * std::max(1. / scale, std::sqrt(norms[1]));
  }

  bool WithinRootStep(ExecutionContext& context,
                      const DistributedUnrestrictedCCSDResult& previous,
                      double radius) const {
    std::array<double, 2> norms{};
    context.Validate([&] {
      const auto measure = [&](auto current, auto prior, double weight) {
        GlobalArrayMatchLayout(current, prior);
        AccumulateRootStep(norms, current.Descriptor().LocalStorage(),
                           prior.Descriptor().LocalStorage(), weight);
      };
      measure(SinglesAlpha(), previous.SinglesAlpha(), 1.);
      measure(SinglesBeta(), previous.SinglesBeta(), 1.);
      // The equal-spin doubles each have four signed copies per coordinate.
      measure(DoublesAA(), previous.DoublesAA(), .5);
      measure(DoublesAB(), previous.DoublesAB(), 1.);
      measure(DoublesBB(), previous.DoublesBB(), .5);
      ArrayRequire(std::isfinite(norms[0]) && std::isfinite(norms[1]),
                   ArrayErrorCode::kNumeric);
    });
    return WithinRootStep(context, norms, radius);
  }

  SCFResult<T> reference_;
  State right_;
  std::optional<State> left_;
  CCSDReport report_;
};

// A complete same-spin residual is antisymmetric on (ij) and on (ab).
// Each canonical tile can therefore publish its whole orbit to unique owners.
template <LapackScalar T, class Recipe>
static void PublishUCCSDSameSpinResidual(
    Recipe& recipe, GlobalArrayView<T, 4> output, std::span<T> buffer,
    DistributedWickRemoteScratch<T>* remote, std::size_t spin) {
  const auto& layout = output.Descriptor();
  const auto select = [&](std::size_t tile) {
    const auto at = layout.Coordinates(tile);
    const bool swap_virtual = (at[0] ^ at[1] ^ spin) & 1UZ;
    return at[0] >= at[1] && (swap_virtual ? at[2] <= at[3] : at[2] >= at[3]);
  };
  recipe.ForEachResidualTile(
      output.AsConst(),
      [&](std::size_t tile, auto panel) {
        const auto at = layout.Coordinates(tile);
        const auto storage = buffer.first(panel.Size());
        for (unsigned ij = 0; ij <= unsigned(at[0] != at[1]); ++ij) {
          for (unsigned ab = 0; ab <= unsigned(at[2] != at[3]); ++ab) {
            const std::array<int, 4> order{int(ij), int(1 - ij), int(2 + ab),
                                           int(3 - ab)};
            std::array<std::size_t, 4> shape{}, target{};
            std::array<std::ptrdiff_t, 4> strides{};
            for (std::size_t axis = 0; axis < order.size(); ++axis) {
              target[axis] = at[order[axis]];
            }
            const auto source = panel.TransposeView(order, shape, strides);
            CopyInto(source, NDArray<T, 4>(storage, shape),
                     ij == ab ? T{1} : T{-1});
            output.StageTileFrom(layout.TileId(target), storage);
          }
        }
      },
      remote, select);
}

template <class Reference>
DistributedUnrestrictedCCSDResult<typename UnrestrictedCCSDMethod<Reference>::T>
UnrestrictedCCSDMethod<Reference>::Run(ExecutionContext& context) const {
  return RunCollective(context, nullptr);
}

#if defined(AUTOQC_USE_HDF5)
template <class Reference>
DistributedUnrestrictedCCSDResult<typename UnrestrictedCCSDMethod<Reference>::T>
UnrestrictedCCSDMethod<Reference>::Run(ExecutionContext& context,
                                       ScratchSession& scratch,
                                       UCCSDAmplitudeStorage storage) const {
  return RunCollective(context, &scratch, nullptr, nullptr, false, storage);
}
#endif

template <class Reference>
struct UnrestrictedCCSDMethod<Reference>::OrbitalResponse {
  using Fields =
      std::array<DistributedWickInput<T>, kUnrestrictedCCSDSlots.size()>;
  using Coefficients = std::array<NDArray<const T, 2>, 2>;
  using Columns = std::array<std::span<const std::size_t>, 2>;
  struct Trial {
    std::array<std::optional<SCFOrbitalChart>, 2> chart;
    std::array<Buffer<std::size_t>, 2> selected;
    std::array<Buffer<T>, 2> identity, rotation, coefficients, fock;

    void Prepare(Allocator allocator, std::size_t limit,
                 std::array<std::size_t, 2> no,
                 const std::array<std::span<const T>, 2>& coordinates,
                 Coefficients& c, Columns& columns,
                 EinsumExecutionPolicy execution) {
      for (std::size_t s = 0; s < c.size(); ++s) {
        const auto n = columns[s].size(), rows = c[s].shape()[0];
        const auto square = ArrayMultiply(n, n);
        const auto rectangle = ArrayMultiply(rows, n);
        auto occupations = GtoAllocate<double>(allocator, n);
        std::ranges::fill(occupations.Span().first(no[s]), 1.);
        std::ranges::fill(occupations.Span().subspan(no[s]), 0.);
        chart[s].emplace(NDArray<const double, 2>(occupations.Span(), {1, n}),
                         allocator, std::span<const std::uint8_t>{}, limit);
        ArrayRequire(chart[s]->Coordinates() == coordinates[s].size(),
                     ArrayErrorCode::kShape);
        identity[s] = GtoAllocate<T>(allocator, square);
        rotation[s] = GtoAllocate<T>(allocator, square);
        coefficients[s] = GtoAllocate<T>(allocator, rectangle);
        auto packed = GtoAllocate<T>(allocator, rectangle);
        const NDArray<T, 2> eye(identity[s].Span(), {n, n}),
            u(rotation[s].Span(), {n, n}), base(packed.Span(), {rows, n}),
            trial(coefficients[s].Span(), {rows, n});
        FillInto(eye, T{});
        for (std::size_t i = 0; i < n; ++i) {
          eye.At({i, i}) = T{1};
        }
        chart[s]->RotateInto(
            eye.AsConst(),
            NDArray<const T, 1>(coordinates[s], {coordinates[s].size()}), u);
        for (std::size_t i = 0; i < rows; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            base.At({i, j}) = c[s].At({i, columns[s][j]});
          }
        }
        MatmulInto(execution, base.AsConst(), u.AsConst(), trial);
        c[s] = trial.AsConst();
        selected[s] = GtoAllocate<std::size_t>(allocator, n);
        std::iota(selected[s].Span().begin(), selected[s].Span().end(), 0UZ);
        columns[s] = selected[s].Span();
      }
    }

    double UpdateFock(ExecutionContext& context, Allocator allocator,
                      const Fields& fields, std::array<std::size_t, 2> no,
                      std::array<std::span<double>, 2> levels, double energy,
                      EinsumExecutionPolicy execution) {
      std::array<NDArray<T, 2>, 2> delta, potential;
      Buffer<T> storage;
      const auto sum = ArraySizeAdd(fock[0].Size(), fock[1].Size());
      context.Validate([&] {
        storage = GtoAllocate<T>(allocator, ArrayMultiply(2, sum));
        std::ranges::fill(storage.Span(), T{});
        std::size_t first = 0;
        for (std::size_t s = 0; s < fock.size(); ++s) {
          const auto n = levels[s].size(), square = fock[s].Size();
          delta[s] =
              NDArray<T, 2>(storage.Span().subspan(first, square), {n, n});
          potential[s] = NDArray<T, 2>(
              storage.Span().subspan(sum + first, square), {n, n});
          const auto u = NDArray<const T, 2>(rotation[s].Span(), {n, n})
                             .SliceAxis(0, NDArraySlice::Range(0, no[s]));
          for (std::size_t i = 0; i < no[s]; ++i) {
            delta[s].At({i, i}) = T{1};
          }
          // Old occupied density in trial coordinates is U_occ^H U_occ.
          MatmulInto(execution, u.Adjoint(), u, delta[s], {}, T{-1}, T{1});
          first += square;
        }
        UnrestrictedCCSDPotentialLocal<T>(
            std::span(fields).template first<56>(), no,
            {delta[0].AsConst(), delta[1].AsConst()}, potential);
      });
      context.Sum(storage.Span().subspan(sum));
      context.Validate([&] {
        for (std::size_t s = 0; s < fock.size(); ++s) {
          const auto n = levels[s].size();
          const NDArray<T, 2> f(fock[s].Span(), {n, n});
          for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              auto& x = f.At({i, j});
              const auto v = potential[s].At({i, j});
              energy += std::real((x + T{.5} * v) * delta[s].At({j, i}));
              x += v;
              ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
            }
            levels[s][i] = std::real(f.At({i, i}));
          }
        }
        ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
      });
      return energy;
    }

    void Pullback(Allocator allocator,
                  const std::array<std::span<const T>, 2>& coordinates,
                  const std::array<NDArray<T, 2>, 2>& gradient) const {
      for (std::size_t s = 0; s < gradient.size(); ++s) {
        if (coordinates[s].empty()) {
          continue;
        }
        const auto no = gradient[s].shape()[0], nv = gradient[s].shape()[1];
        const auto n = no + nv, square = rotation[s].Size();
        const auto count = chart[s]->RotateVjpWorkspaceElements(n);
        auto work = GtoAllocate<T>(allocator, ArraySizeAdd(square, count));
        const NDArray<const T, 2> u(rotation[s].Span(), {n, n}),
            eye(identity[s].Span(), {n, n});
        const NDArray<T, 2> seed(work.Span().first(square), {n, n});
        FillInto(seed, T{});
        for (std::size_t p = 0; p < n; ++p) {
          for (std::size_t i = 0; i < no; ++i) {
            for (std::size_t a = 0; a < nv; ++a) {
              const auto g = T{.5} * gradient[s].At({i, a});
              seed.At({p, i}) += u.At({p, no + a}) * g;
              seed.At({p, no + a}) -= u.At({p, i}) * ArrayConjugate(g);
            }
          }
        }
        auto output = gradient[s].Storage();
        std::ranges::fill(output, T{});
        chart[s]->RotateVjpInto(
            eye, NDArray<const T, 1>(coordinates[s], {coordinates[s].size()}),
            seed.AsConst(), output, work.Span().subspan(square));
      }
    }
  };
  std::size_t spin, occupied, virtual_orbital;
  T direction;
  const LinearSolverOptions& solver;
  std::optional<std::array<NDArray<T, 2>, 2>> outputs = std::nullopt;
  std::optional<std::array<std::span<const T>, 2>> coordinates = std::nullopt;
  double derivative = 0.;
  decltype(&Trial::Prepare) prepare_trial = nullptr;
  decltype(&Trial::UpdateFock) update_trial = nullptr;
  const std::array<NDArray<T, 2>, 2>* coefficients = nullptr;
  const DistributedUnrestrictedCCSDResult<T>* seed = nullptr;
  double max_root_step = 0.;
  SolverReport adjoint{};
  bool root_rejected = false;
  // Instantiate the field adjoint only when a response is requested.
  void (*evaluate)(OrbitalResponse&, ExecutionContext&, Allocator,
                   const Fields&, std::array<std::size_t, 2>, std::size_t,
                   double, std::size_t, EinsumExecutionPolicy, const Trial*,
                   std::span<T>, std::span<const WickTileSource<T>>,
                   ScratchSession*, const MoleOwner&, bool) = &Evaluate;

  static void Evaluate(OrbitalResponse& orbital, ExecutionContext& context,
                       Allocator allocator, const Fields& fields,
                       std::array<std::size_t, 2> no, std::size_t width,
                       double tolerance, std::size_t limit,
                       EinsumExecutionPolicy execution, const Trial* trial,
                       std::span<T> retained_left,
                       std::span<const WickTileSource<T>> sources,
                       ScratchSession* files, const MoleOwner& owner,
                       bool force_basis) {
    BudgetAllocator scratch(allocator, limit);
    const auto p = scratch.GetAllocator();
    const auto room = [&] { return scratch.AvailableBytes(); };
    std::array<std::optional<GlobalArray<T, 2>>, 8> fock_bars;
    std::array<std::optional<GlobalArray<T, 4>>, 48> integral_bars;
    std::array<DistributedWickAdjoint<T>, 56> gradients;
    const auto prepare = [&]<std::size_t r>(auto& arrays, std::size_t offset) {
      for (std::size_t i = 0; i < arrays.size(); ++i) {
        const auto model =
            std::get<GlobalArrayView<const T, r>>(fields[offset + i]);
        GlobalArraySpec<r> spec{
            .shape = model.Descriptor().Shape(),
            .distribution = model.Descriptor().Distribution()};
        for (std::size_t axis = 0; axis < r; ++axis) {
          spec.boundaries[axis] = model.Descriptor().Boundaries(axis);
        }
        auto& target = arrays[i].emplace(context, p, spec, room());
        Fill(context, target.Handle(), T{});
        gradients[offset + i] = target.Handle();
      }
    };
    prepare.template operator()<2>(fock_bars, 0);
    prepare.template operator()<4>(integral_bars, fock_bars.size());
    const auto each = [&](auto&& action) {
      for (const auto& bar : gradients) {
        std::visit(action, bar);
      }
    };
    const auto close_bars = [&] {
      each([](auto view) {
        if (view.Descriptor().RemoteAccessOpen()) {
          view.CloseRemoteAccess();
        }
      });
    };
    Buffer<T> gradient;
    std::array<NDArray<T, 2>, 2> staging;
    try {
      if (context.Size() > 1) {
        each([](auto view) { view.OpenRemoteAccess(); });
      }
      orbital.adjoint = UnrestrictedCCSDFieldAdjointInto<T>(
          context, p, fields, gradients, orbital.solver, tolerance, room(),
          execution, retained_left, sources, files, owner, force_basis);
      if (!orbital.adjoint.output_valid) {
        close_bars();
        context.Require(orbital.coefficients != nullptr,
                        ArrayErrorCode::kNumeric);
        return;
      }
      Buffer<T> panels;
      context.Validate([&] {
        const auto count = ArrayProduct(std::array{orbital.outputs ? 1UZ : 4UZ,
                                                   width, width, width, width});
        ArrayRequire(ArrayMultiply(count, sizeof(T)) <= room(),
                     ArrayErrorCode::kWorkspace);
        panels = GtoAllocate<T>(p, count);
      });
      if (orbital.outputs) {
        const auto& out = *orbital.outputs;
        context.Validate([&] {
          gradient =
              GtoAllocate<T>(p, ArraySizeAdd(out[0].Size(), out[1].Size()));
          staging[0] = NDArray<T, 2>(gradient.Span().first(out[0].Size()),
                                     {out[0].shape()[0], out[0].shape()[1]});
          staging[1] = NDArray<T, 2>(gradient.Span().subspan(out[0].Size()),
                                     {out[1].shape()[0], out[1].shape()[1]});
        });
        Buffer<T> matrix_work;
        context.Validate([&] {
          std::size_t squares = 0;
          for (const auto& view : out) {
            const auto n = ArraySizeAdd(view.shape()[0], view.shape()[1]);
            squares = ArraySizeAdd(squares, ArrayMultiply(n, n));
          }
          matrix_work = GtoAllocate<T>(p, ArrayMultiply(2, squares));
        });
        UnrestrictedCCSDOrbitalGradient<T>(context, fields, gradients, width,
                                           staging, gradient.Span(),
                                           panels.Span(), matrix_work.Span());
        if (trial) {
          context.Validate(
              [&] { trial->Pullback(p, *orbital.coordinates, staging); });
        }
      } else {
        orbital.derivative = UnrestrictedCCSDOrbitalDerivative<T>(
            context, fields, gradients, no, width, orbital.spin,
            orbital.occupied, no[orbital.spin] + orbital.virtual_orbital,
            orbital.direction, panels.Span());
      }
    } catch (...) {
      close_bars();
      throw;
    }
    close_bars();
    if (orbital.outputs) {
      for (std::size_t spin = 0; spin < staging.size(); ++spin) {
        CopyInto(staging[spin].AsConst(), (*orbital.outputs)[spin]);
      }
    }
  }
};

template <class Reference>
std::pair<DistributedUnrestrictedCCSDResult<
              typename UnrestrictedCCSDMethod<Reference>::T>,
          double>
UnrestrictedCCSDMethod<Reference>::RunWithOrbitalDerivative(
    ExecutionContext& context, std::size_t spin, std::size_t occupied,
    std::size_t virtual_orbital, T direction,
    const LinearSolverOptions& solver) const {
  OrbitalResponse orbital{spin, occupied, virtual_orbital, direction, solver};
  auto result = RunCollective(context, nullptr, &orbital);
  return {std::move(result), orbital.derivative};
}

template <class Reference>
DistributedUnrestrictedCCSDResult<typename UnrestrictedCCSDMethod<Reference>::T>
UnrestrictedCCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ExecutionContext& context, std::array<NDArray<T, 2>, 2> gradient,
    const LinearSolverOptions& solver) const {
  OrbitalResponse orbital{0, 0, 0, T{}, solver, gradient};
  return RunCollective(context, nullptr, &orbital);
}

template <class Reference>
DistributedUnrestrictedCCSDResult<typename UnrestrictedCCSDMethod<Reference>::T>
UnrestrictedCCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ExecutionContext& context, std::array<std::span<const T>, 2> coordinates,
    std::array<NDArray<T, 2>, 2> gradient,
    const LinearSolverOptions& solver) const {
  OrbitalResponse orbital{0, 0, 0, T{}, solver, gradient, coordinates};
  orbital.prepare_trial = &OrbitalResponse::Trial::Prepare;
  orbital.update_trial = &OrbitalResponse::Trial::UpdateFock;
  return RunCollective(context, nullptr, &orbital);
}

#if defined(AUTOQC_USE_HDF5)
template <class Reference>
std::pair<DistributedUnrestrictedCCSDResult<
              typename UnrestrictedCCSDMethod<Reference>::T>,
          double>
UnrestrictedCCSDMethod<Reference>::RunWithOrbitalDerivative(
    ScratchSession& scratch, std::size_t spin, std::size_t occupied,
    std::size_t virtual_orbital, T direction, const LinearSolverOptions& solver,
    UCCSDAmplitudeStorage storage) const {
  OrbitalResponse orbital{spin, occupied, virtual_orbital, direction, solver};
  auto result = RunCollective(scratch.Context(), &scratch, &orbital, nullptr,
                              false, storage);
  return {std::move(result), orbital.derivative};
}
template <class Reference>
DistributedUnrestrictedCCSDResult<typename UnrestrictedCCSDMethod<Reference>::T>
UnrestrictedCCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ScratchSession& scratch, std::array<NDArray<T, 2>, 2> gradient,
    const LinearSolverOptions& solver, UCCSDAmplitudeStorage storage) const {
  OrbitalResponse orbital{0, 0, 0, T{}, solver, gradient};
  return RunCollective(scratch.Context(), &scratch, &orbital, nullptr, false,
                       storage);
}
template <class Reference>
DistributedUnrestrictedCCSDResult<typename UnrestrictedCCSDMethod<Reference>::T>
UnrestrictedCCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ScratchSession& scratch, std::array<std::span<const T>, 2> coordinates,
    std::array<NDArray<T, 2>, 2> gradient, const LinearSolverOptions& solver,
    UCCSDAmplitudeStorage storage) const {
  OrbitalResponse orbital{0, 0, 0, T{}, solver, gradient, coordinates};
  orbital.prepare_trial = &OrbitalResponse::Trial::Prepare;
  orbital.update_trial = &OrbitalResponse::Trial::UpdateFock;
  return RunCollective(scratch.Context(), &scratch, &orbital, nullptr, false,
                       storage);
}

#endif

template <class Reference>
DistributedUnrestrictedCCSDResult<typename UnrestrictedCCSDMethod<Reference>::T>
UnrestrictedCCSDMethod<Reference>::RunCollective(
    ExecutionContext& context, ScratchSession* scratch,
    OrbitalResponse* orbital, DistributedUnrestrictedCCSDResult<T>* restart,
    bool checkpoint_layout, UCCSDAmplitudeStorage storage,
    std::size_t width) const try {
  const auto& scf = reference_.SCF();
  const auto& mol = scf.Molecule();
  const bool retain = orbital && orbital->coefficients;
  const auto owner = mol.ResourceOwner();
  const auto process = AcquireDefaultResources();
  context.Require(bool(owner), ArrayErrorCode::kWorkspace);
  const auto context_room = [&] {
    const auto used = process->Limit() - process->AvailableBytes();
    return context.MemoryLimit() - std::min(context.MemoryLimit(), used);
  };
  auto a = mol.GetAllocator();
  BudgetAllocator phase(a, std::min(owner->AvailableBytes(), context_room()));
  const auto p = phase.GetAllocator();
  const auto room = [&] {
    return std::min(
        {phase.AvailableBytes(), owner->AvailableBytes(), context_room()});
  };
  const auto frame = scf.Frame();
  const auto rank = scf.Report().rank, nao = frame.dimension;
  const auto execution = EinsumExecutionPolicy{
      execution_.max_threads,
      execution_.mode == ExecutionMode::kSerial      ? EinsumThreading::kSerial
      : execution_.mode == ExecutionMode::kInnerBlas ? EinsumThreading::kGemm
                                                     : EinsumThreading::kAuto,
      execution_.blas};
  auto options = options_;
  const auto scale = reference_.HamiltonianModel().CoulombScale();
  std::array<std::size_t, 2> no{}, nv{};
  std::array<NDArray<const T, 2>, 2> c{};
  std::array<std::span<const std::size_t>, 2> active;
  std::array<std::span<const double>, 2> eps;
  Buffer<std::size_t> columns;
  Buffer<double> levels;
  AO2MODataVersion revision{};
  std::optional<typename OrbitalResponse::Trial> trial;
  context.Validate([&] {
    reference_.Validate();
    options.Validate();
    if (orbital) {
      orbital->solver.Validate();
      ArrayRequire(orbital->spin < 2, ArrayErrorCode::kBounds);
      ArrayRequire(SolverFinite(orbital->direction), ArrayErrorCode::kNumeric);
    }
    ArrayRequire(!scratch || (&scratch->Context() == &context &&
                              scratch->Scope() == StorageScope::kRankLocal),
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        scf.Channels() == 2 &&
            frame == MakeAOFrame(mol.View(), AoRepresentation::kSpherical),
        ArrayErrorCode::kLayout);
    ArrayRequire(execution.max_threads <= context.ThreadLimit(),
                 ArrayErrorCode::kThread);
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    options.mixing.execution = {
        ThreadingFor(execution_)
            .ForCurrentTeam(execution_.blas, execution_.max_threads)
            .blas_threads,
        execution_.blas};
  });
  using Result = DistributedUnrestrictedCCSDResult<T>;
  constexpr auto n_fields = 56UZ;
  constexpr auto field_slots = kUnrestrictedCCSDSlots.size();
  constexpr bool real = std::is_arithmetic_v<T>;
  using Recipes = std::conditional_t<
      real,
      std::tuple<CoulombUnrestrictedCCSDEnergyPlanRecipeData,
                 CoulombUnrestrictedCCSDSinglesAlphaPlanRecipeData,
                 CoulombUnrestrictedCCSDSinglesBetaPlanRecipeData,
                 CoulombUnrestrictedCCSDDoublesAAPlanRecipeData,
                 CoulombUnrestrictedCCSDDoublesABPlanRecipeData,
                 CoulombUnrestrictedCCSDDoublesBBPlanRecipeData>,
      std::tuple<CompactUnrestrictedCCSDEnergyPlanRecipeData,
                 CompactUnrestrictedCCSDSinglesAlphaPlanRecipeData,
                 CompactUnrestrictedCCSDSinglesBetaPlanRecipeData,
                 CompactUnrestrictedCCSDDoublesAAPlanRecipeData,
                 CompactUnrestrictedCCSDDoublesABPlanRecipeData,
                 CompactUnrestrictedCCSDDoublesBBPlanRecipeData>>;
  constexpr auto used_fields = []<class... Recipe>(std::tuple<Recipe...>*) {
    std::array<bool, n_fields> used{};
    const auto add = [&](const auto& uses) {
      for (const auto use : uses) {
        if (use.binding < used.size()) {
          used[use.binding] = true;
        }
      }
    };
    (add(Recipe::uses), ...);
    return used;
  }(static_cast<Recipes*>(nullptr));
  const bool selected_fields =
      real && context.Size() > 1 && !orbital && !scratch;
  const auto shape = [&]<std::size_t r>(std::size_t slot) {
    return Result::template TileSpec<r>(slot, no, nv, width);
  };
  auto result = Result(scf);
  auto& report = result.report_;
  report.reference_energy = scf.Report().energy;
  report.frozen_core = frozen_core_;
  if (storage == UCCSDAmplitudeStorage::kAuto && !orbital && !restart &&
      !checkpoint_layout && context.Size() == 1 &&
      context_room() >= owner->AvailableBytes()) {
    std::optional<UnrestrictedCCSDResult<T>> local;
    try {
      local.emplace(Run());
    } catch (const ArrayError& error) {
      if (error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
    } catch (const std::bad_alloc&) {
      // Integral panels can fit without the full local AO/MO arrays.
    }
    if (local) {
      no = local->Report().spin_occupied;
      nv = local->Report().spin_virtuals;
      const typename Result::StateLayout layout(context, no, nv, true);
      const auto& plan = layout.memory;
      const auto& old = local->memory_;
      if (layout.overhead <= room() && old.offsets == plan.offsets &&
          old.counts == plan.counts) {
        result.right_.values = std::move(local->amplitudes_);
        result.right_.Bind(context, a, layout);
        report = local->Report();
        report.controlled_peak_upper_bound_bytes =
            std::max(report.controlled_peak_upper_bound_bytes, layout.Bytes());
        return result;
      }
    }
  }

  std::optional<typename Result::StateLayout> layout;
  context.Validate([&] {
    const auto count = ArrayMultiply(2, rank);
    ArrayRequire(
        ArrayMultiply(count, sizeof(std::size_t) + sizeof(double)) <= room(),
        ArrayErrorCode::kWorkspace);
    columns = GtoAllocate<std::size_t>(p, count);
    levels = GtoAllocate<double>(p, count);
    BasisHash hash;
    for (auto byte : scf.Identity()) {
      hash.Byte(byte);
    }
    hash.Word(std::bit_cast<std::uint64_t>(scf.Report().energy));
    hash.Word(std::bit_cast<std::uint64_t>(scale));
    for (std::size_t spin = 0; spin < 2; ++spin) {
      const auto cs = scf.Coefficients(spin);
      c[spin] = cs.SliceAxis(1, NDArraySlice::Range(0, rank));
      const auto selected = columns.Span().subspan(spin * rank, rank);
      const auto sizes = SelectCorrelatedColumns(scf.Occupations(spin),
                                                 frozen_core_, selected);
      no[spin] = sizes.first;
      nv[spin] = sizes.second;
      active[spin] = selected.first(no[spin] + nv[spin]);
      auto energies = levels.Span().subspan(spin * rank, active[spin].size());
      eps[spin] = energies;
      for (std::size_t j = 0; j < active[spin].size(); ++j) {
        const auto col = active[spin][j];
        hash.Word(col);
        energies[j] = scf.Energies(spin)[col];
        ArrayRequire(std::isfinite(energies[j]), ArrayErrorCode::kNumeric);
        hash.Word(std::bit_cast<std::uint64_t>(energies[j]));
        for (std::size_t i = 0; i < nao; ++i) {
          for (const auto w : GlobalArrayScalarWords(c[spin].At({i, col}))) {
            hash.Word(w);
          }
        }
      }
      const auto fock = scf.Fock(spin);
      for (std::size_t i = 0; i < nao; ++i) {
        for (std::size_t j = 0; j < nao; ++j) {
          for (const auto w : GlobalArrayScalarWords(fock.At({i, j}))) {
            hash.Word(w);
          }
        }
      }
    }
    revision = {hash.Finish(), 1};
    layout.emplace(context, no, nv);
  });
  std::array<std::uint64_t, 29> identity{
      0x55434353444741ULL,
      std::to_underlying(backend_),
      frozen_core_,
      scratch != nullptr,
      orbital != nullptr,
      restart != nullptr,
      checkpoint_layout,
      no[0],
      no[1],
      nv[0],
      nv[1],
      options.max_iterations,
      std::bit_cast<std::uint64_t>(options.energy_tolerance),
      std::bit_cast<std::uint64_t>(options.residual_tolerance),
      options.mixing.history,
      options.mixing.minimum_history,
      std::bit_cast<std::uint64_t>(options.mixing.damping),
      std::bit_cast<std::uint64_t>(options.mixing.rank_cutoff),
      std::bit_cast<std::uint64_t>(options.mixing.coefficient_limit),
      as<std::uint64_t>(execution.max_threads),
      std::to_underlying(execution.threading),
      as<std::uint64_t>(options.mixing.execution.max_threads),
      options.mixing.profile,
      std::to_underlying(storage),
      width};
  EncodeMoleDigest(revision.identity, std::span(identity).last(4));
  context.MatchWords(identity);
  if (!width) {
    width = Result::kWidth;
    const std::array domains{no[0], no[1], nv[0], nv[1]};
    // Select only after all ranks agree on the domains, so a budget failure
    // can retry the same layout on every rank.
    if (selected_fields && !restart && !checkpoint_layout) {
      // Fitted panels bypass the AO^4 transformation scratch. Retry with
      // smaller tiles if the Wick workspace does not fit.
      const auto coarse =
          std::clamp(ArraySizeAdd(std::ranges::max(domains), 1) / 2,
                     Result::kWidth + 1, mol.View().coulomb ? 28UZ : 16UZ);
      const auto tiles = [&](std::size_t edge) {
        std::size_t count = 1;
        for (const auto n : domains) {
          count = ArrayMultiply(count, n / edge + (n % edge != 0));
        }
        return count;
      };
      const auto count = tiles(coarse);
      if (count >= as<std::size_t>(context.Size()) &&
          count <= tiles(width) / 2) {
        width = coarse;
        context.Validate(
            [&] { layout.emplace(context, no, nv, false, width); });
      }
    }
  }
  if (orbital) {
    const auto words = GlobalArrayScalarWords(orbital->direction);
    context.MatchWords(std::array<std::uint64_t, 10>{
        orbital->outputs.has_value(), orbital->coordinates.has_value(),
        orbital->spin, orbital->occupied, orbital->virtual_orbital, words[0],
        words[1], retain, orbital->seed != nullptr,
        std::bit_cast<std::uint64_t>(orbital->max_root_step)});
    if (orbital->outputs) {
      context.Validate([&] {
        const auto& out = *orbital->outputs;
        for (std::size_t spin = 0; spin < out.size(); ++spin) {
          ArrayRequire(std::ranges::equal(out[spin].shape(),
                                          std::array{no[spin], nv[spin]}),
                       ArrayErrorCode::kShape);
          ArrayRequire(!out[spin].IsConjugated(), ArrayErrorCode::kLayout);
          ArrayCheckOutput(out[spin], out[1 - spin], scf.Overlap(), scf.Hcore(),
                           scf.Coefficients(0), scf.Coefficients(1),
                           scf.Density(0), scf.Density(1), scf.Fock(0),
                           scf.Fock(1));
        }
      });
      if (orbital->coordinates) {
        context.Validate([&] {
          ArrayRequire(!scf.Report().point_group.active,
                       ArrayErrorCode::kLayout);
          BasisHash hash;
          for (const auto byte : revision.identity) {
            hash.Byte(byte);
          }
          for (std::size_t spin = 0; spin < no.size(); ++spin) {
            const auto x = (*orbital->coordinates)[spin];
            ArrayRequire(x.size() == ArrayMultiply(no[spin], nv[spin]),
                         ArrayErrorCode::kShape);
            const NDArray<const T, 1> input(x, {x.size()});
            for (const auto& out : *orbital->outputs) {
              ArrayCheckOutput(out, input);
            }
            for (const auto v : x) {
              ArrayRequire(SolverFinite(v), ArrayErrorCode::kNumeric);
              for (const auto word : GlobalArrayScalarWords(v)) {
                hash.Word(word);
              }
            }
          }
          revision.identity = hash.Finish();
        });
        std::array<std::uint64_t, 4> chart_identity{};
        EncodeMoleDigest(revision.identity, chart_identity);
        context.MatchWords(chart_identity);
        context.Validate([&] {
          trial.emplace();
          ((*trial).*orbital->prepare_trial)(
              p, room(), no, *orbital->coordinates, c, active, execution);
          if (retain) {
            for (std::size_t s = 0; s < c.size(); ++s) {
              const auto original = scf.Coefficients(s).SliceAxis(
                  1, NDArraySlice::Range(0, rank));
              const auto out = (*orbital->coefficients)[s];
              CopyInto(original, out);
              const auto selected = columns.Span().subspan(s * rank, rank);
              for (std::size_t i = 0; i < nao; ++i) {
                for (std::size_t j = 0; j < active[s].size(); ++j) {
                  out.At({i, selected[j]}) = c[s].At({i, j});
                }
              }
            }
          }
        });
      }
    } else {
      context.Require(orbital->occupied < no[orbital->spin] &&
                          orbital->virtual_orbital < nv[orbital->spin],
                      ArrayErrorCode::kBounds);
    }
  }

  report.spin_occupied = no;
  report.spin_virtuals = nv;
  report.occupied = ArraySizeAdd(no[0], no[1]);
  report.virtuals = ArraySizeAdd(nv[0], nv[1]);

  const auto& plan = layout->memory;
  const auto* seed = orbital ? orbital->seed : restart;
  bool may_archive = false;
#if defined(AUTOQC_USE_HDF5)
  may_archive = scratch && !restart && !checkpoint_layout &&
                (context.NodeSize() == context.Size() || scratch->SharedPath());
#endif
  context.Require(storage == UCCSDAmplitudeStorage::kAuto ||
                      (storage == UCCSDAmplitudeStorage::kHdf5 && may_archive),
                  ArrayErrorCode::kLayout);
  const bool empty = context.MaxCount(plan.elements) == 0;
  if (restart) {
    result.right_ = std::move(restart->right_);
  } else if (!may_archive || empty) {
    result.right_.Allocate(context, a, *layout, room(),
                           seed ? &seed->right_ : nullptr);
  }
  const auto prepare_left = [&] {
    if (seed) {
      context.Require(seed->left_.has_value(), ArrayErrorCode::kLayout);
    }
    result.left_.emplace().Allocate(context, a, *layout, room(),
                                    seed ? &*seed->left_ : nullptr);
  };
  const auto account_peak = [&] {
    report.controlled_peak_upper_bound_bytes =
        ArraySizeAdd(result.LocalBytes(), phase.Stats().peak_bytes);
  };
  if (empty) {
    report.converged = true;
    report.status = SolverStatus::kConverged;
    if (retain) {
      prepare_left();
      orbital->adjoint.status = SolverStatus::kConverged;
      orbital->adjoint.initial_residual = orbital->adjoint.estimated_residual =
          0;
      orbital->adjoint.Verify(0);
      for (const auto view : *orbital->outputs) {
        FillInto(view, T{});
      }
    }
    account_peak();
    return result;
  }

  const auto included = [&](std::size_t slot) {
    // MP2 initialization still reads the original (ov|ov) orientation.
    return !selected_fields || slot < 8 || (slot - 8) % 16 == 10 ||
           used_fields[slot];
  };
  TensorMemoryPlan<T, n_fields> field_plan;
  Buffer<T> field_arena;
#if defined(AUTOQC_USE_MPI)
  if (selected_fields && width > Result::kWidth) {
    bool fits = false;
    context.Validate([&] {
      std::size_t metadata = 0;
      const auto ranks = as<std::size_t>(context.Size());
      const auto plan_slot = [&]<std::size_t r>(std::size_t slot) {
        if (!included(slot)) {
          field_plan.Add(std::array{0UZ});
          return;
        }
        const auto spec = shape.template operator()<r>(slot);
        const auto required = GlobalArray<T, r>::Query(context, spec);
        std::size_t tiles = 1;
        for (std::size_t axis = 0; axis < r; ++axis) {
          const auto length = spec.shape[axis], edge = spec.tile_shape[axis];
          tiles = ArrayMultiply(tiles, length / edge + (length % edge != 0));
        }
        // Uniform slot offsets let every rank address the shared window
        // without exchanging per-array displacements.
        const auto elements =
            ArrayMultiply(ArrayProduct(spec.tile_shape),
                          tiles / ranks + (tiles % ranks != 0));
        field_plan.Add(std::array{elements}, required.alignment);
        metadata = ArraySizeAdd(metadata, required.metadata_bytes);
      };
      for (std::size_t slot = 0; slot < n_fields; ++slot) {
        if (slot < 8) {
          plan_slot.template operator()<2>(slot);
        } else {
          plan_slot.template operator()<4>(slot);
        }
      }
      fits = ArraySizeAdd(field_plan.Bytes(), metadata) <= room();
    });
    if (!context.MaxCount(!fits)) {
      auto memory = field_plan.Allocate(p);
      if (!context.MaxCount(!memory)) {
        field_arena = std::move(memory).Value();
      }
    }
  }
#endif
  const auto bind_field = [&]<std::size_t r>(
                              std::optional<GlobalArray<T, r>>& target,
                              std::size_t slot) {
    const auto spec = shape.template operator()<r>(slot);
    if (field_arena.Size()) {
      target.emplace(context, p, spec,
                     field_plan.Bind(field_arena.Span(), slot));
    } else {
      target.emplace(context, p, spec, room());
    }
  };
  std::array<std::optional<GlobalArray<T, 2>>, 8> focks;
  std::array<std::array<std::optional<GlobalArray<T, 4>>, 16>, 3> integrals;
  std::array<DistributedWickInput<T>, field_slots> fields;
  for (std::size_t i = 0; i < focks.size(); ++i) {
    bind_field(focks[i], i);
    fields[i] = focks[i]->Handle().AsConst();
  }
  for (std::size_t group = 0; group < integrals.size(); ++group) {
    for (std::size_t i = 0; i < integrals[group].size(); ++i) {
      const auto slot = 8 + 16 * group + i;
      if (!included(slot)) {
        continue;
      }
      bind_field(integrals[group][i], slot);
      fields[slot] = integrals[group][i]->Handle().AsConst();
    }
  }
  const auto publish_fock = [&](std::size_t spin, std::span<const T> values) {
    for (std::size_t block = 0; block < 4; ++block) {
      const auto n = active[spin].size();
      MapTiles(
          context, focks[4 * spin + block]->Handle(),
          [&](const auto& origin, auto tile, WorkerContext&) {
            for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
              for (std::size_t j = 0; j < tile.shape()[1]; ++j) {
                const auto x = origin[0] + i + ((block & 1) ? no[spin] : 0UZ);
                const auto y = origin[1] + j + ((block & 2) ? no[spin] : 0UZ);
                tile.At({i, j}) = values[x * n + y];
              }
            }
          });
    }
  };
  for (std::size_t spin = 0; spin < 2; ++spin) {
    Buffer<T> terms;
    context.Validate([&] {
      const auto n = active[spin].size();
      ArrayRequire(
          ArrayMultiply(ArrayProduct(std::array{n, n}), sizeof(T)) <= room(),
          ArrayErrorCode::kWorkspace);
      terms = GtoAllocate<T>(p, ArrayProduct(std::array{n, n}));
      if (context.Rank() == 0) {
        ValidateCanonicalCorrelatedOrbitals(scf, p, room(), execution, spin);
        const auto nmo = c[spin].shape()[1];
        const auto count =
            ArraySizeAdd(ArrayMultiply(nao, nmo), ArrayMultiply(nmo, nmo));
        ArrayRequire(ArrayMultiply(count, sizeof(T)) <= room(),
                     ArrayErrorCode::kWorkspace);
        auto tmp = GtoAllocate<T>(p, count);
        const NDArray<T, 2> fc(tmp.Span().first(nao * nmo), {nao, nmo});
        const NDArray<T, 2> f(tmp.Span().subspan(nao * nmo), {nmo, nmo});
        MatmulInto(execution, scf.Fock(spin), c[spin], fc);
        MatmulInto(execution, c[spin].Adjoint(), fc.AsConst(), f);
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            terms.Span()[i * n + j] = f.At({active[spin][i], active[spin][j]});
          }
        }
      }
    });
    context.Broadcast(terms.Span(), 0);
    if (trial) {
      trial->fock[spin] = std::move(terms);
    } else {
      publish_fock(spin, terms.Span());
    }
  }
  const auto select = [&](std::size_t s) {
    return AO2MOSelection<T>{frame, revision, c[s], active[s], s};
  };
  const auto apply = [&](std::span<const DistributedWickInput<T>> views,
                         auto&& f) {
    for (const auto& view : views) {
      std::visit(
          [&](auto x) {
            if (x.IsBound()) {
              f(x);
            }
          },
          view);
    }
  };
  const auto all = std::span<const DistributedWickInput<T>>(fields);
  const auto fixed = all.template first<n_fields>();
#if defined(AUTOQC_USE_MPI)
  std::optional<GlobalArrayRemoteGroup<T, DistributedWickInput<T>, n_fields>>
      field_window;
  if (field_arena.Size()) {
    field_window.emplace(context, field_arena.Span(), fixed,
                         field_plan.offsets);
  }
#endif
  const auto close = [&] {
#if defined(AUTOQC_USE_MPI)
    if (field_window && field_window->IsOpen()) {
      field_window->Close();
    }
#endif
    apply(all, [](auto x) {
      if (x.IsBound() && x.Descriptor().RemoteAccessOpen()) {
        x.CloseRemoteAccess();
      }
    });
  };
  try {
    if (context.Size() > 1) {
#if defined(AUTOQC_USE_MPI)
      if (field_window) {
        field_window->Open();
      } else
#endif
      {
        apply(fixed, [](auto x) { x.OpenRemoteAccess(); });
      }
    }
    using Transform = AO2MOGtoOutcoreWorkspace<T, 1>;
    if (const auto* fit = mol.View().coulomb; fit && fit->Rank()) {
      BudgetAllocator workspace(p, room());
      ForEachFittedMOBlock<false>(
          mol.View(), std::array{select(0), select(1)}, 0, fit->Rank(),
          workspace, execution, &context, [&](const auto& slabs, T beta) {
            for (auto g = 0UZ; g < integrals.size(); ++g) {
              const auto l = g == 2 ? 1UZ : 0UZ, r = g == 0 ? 0UZ : 1UZ;
              for (auto mask = 0UZ; mask < integrals[g].size(); ++mask) {
                if (!integrals[g][mask]) {
                  continue;
                }
                const auto view = integrals[g][mask]->Handle();
                ForLocalCCSDTiles(view, [&](auto id, auto tile) {
                  ContractFittedCCTile<false>(
                      slabs[l], slabs[r], {no[l], no[r]}, mask,
                      view.Descriptor().TileOrigin(id), tile, workspace,
                      execution, T(scale), beta);
                });
              }
            }
          });
    } else {
      std::optional<GtoPlan> source;
      context.Validate([&] {
        auto req =
            GtoRequest(backend_, GtoOperator::kCoulomb, frame.representation);
        req.memory_mode = GtoMemoryMode::kAllowExternal;
        source.emplace(req, mol.View(), GtoSymmetry::kS1, p, room());
      });
      std::optional<typename Transform::Source::ShellCache> source_cache;
      for (std::size_t spin = 0; spin < 2; ++spin) {
        const auto group = 2 * spin;
        const auto left = select(spin);
        const std::array requests{GeneralAO2MO(left, left, left, left)};
        AO2MOGtoOutcoreOptions schedule;
        schedule.allow_spill = false;
        schedule.fixed_row_tile = true;
        const auto ranks = as<std::size_t>(context.Size());
        const auto orbitals = std::max(1UZ, active[spin].size());
        const auto p_tile =
            std::min(width, orbitals / ranks + (orbitals % ranks != 0));
        schedule.row_tile = ArrayMultiply(orbitals, p_tile);
        const auto pairs = PairCount(nao, PairKind::kSymmetric);
        schedule.ao_panel =
            std::min(128UZ, pairs / ranks + (pairs % ranks != 0));
        const auto tile_size = ArrayProduct(
            std::array{width, width, width > Result::kWidth + 1 ? width : 1UZ});
        const auto tile_bytes = ArrayMultiply(tile_size, sizeof(T));
        const auto beta = select(1);
        const auto replay_bytes = [&](const typename Transform::Layout& m) {
          if (spin != 0 || !m.local_rows) {
            return 0UZ;
          }
          const auto pair = AO2MOPairWorkspace<T>::Query(
              beta, beta, m.options.tile, m.options.row_tile);
          return ArraySizeAdd(sizeof(AO2MOPairWorkspace<T>), pair.Bytes());
        };
        const auto row_bytes = ArrayMultiply(pairs, sizeof(T));
        const auto half_bytes = [&](const typename Transform::Layout& m) {
          return ArrayMultiply(m.local_rows, row_bytes);
        };
        const auto limit = room();
        if (scratch) {
          auto resident = schedule;
          for (;;) {
            bool fits = false;
            context.Validate([&] {
              const auto m = Transform::Query(context, *source, mol.View(),
                                              requests, resident);
              const auto prep =
                  ArraySizeAdd(m.controlled_bytes, m.external_bytes);
              fits = ArraySizeAdd(ArraySizeAdd(half_bytes(m), tile_bytes),
                                  std::max(prep, replay_bytes(m))) <= limit;
            });
            if (!context.MaxCount(!fits)) {
              schedule = resident;
              break;
            }
            if (resident.tile == width && resident.ao_panel == 1) {
              schedule.allow_spill = true;
              schedule.io_bytes = 64UZ * 1024;
              schedule.cache = {.chunk_bytes = 1,
                                .metadata_bytes = 64UZ * 1024};
              break;
            }
            resident.tile = std::max(width, resident.tile / 2);
            resident.ao_panel = std::max(1UZ, resident.ao_panel / 2);
          }
        }
        const auto path_bytes =
            schedule.allow_spill ? sizeof(ScratchPath) : 0UZ;
        if (path_bytes) {
          context.Require(limit >= path_bytes, ArrayErrorCode::kWorkspace);
        }
        Buffer<T> half, tile;
        typename Transform::Layout memory;
        std::size_t stored = 0;
#if defined(AUTOQC_USE_HDF5)
        std::optional<ScratchFileId> file;
#endif
        const auto generation = spin + 1;
        {
          Transform transform(
              context, *source, mol.View(), requests, p, limit - path_bytes,
              schedule,
              [&](const auto& m) {
                return ArraySizeAdd(tile_bytes,
                                    schedule.allow_spill ? 0UZ : half_bytes(m));
              },
              0, execution);
          memory = transform.Memory();
          std::optional<decltype(owner->ReserveExternalBytes(0))> reservation;
          context.Validate([&] {
            reservation.emplace(owner->ReserveExternalBytes(
                ArraySizeAdd(memory.external_bytes, sizeof(Transform))));
            tile = GtoAllocate<T>(p, tile_size);
            auto free = room();
            if (spin == 0) {
              // The prefix remains live after AA while AB binds a different
              // ket.
              auto replay = ArraySizeAdd(replay_bytes(memory), tile_bytes);
              if (schedule.allow_spill) {
                replay = ArraySizeAdd(replay, memory.options.io_bytes);
                replay = ArraySizeAdd(replay, memory.external_bytes -
                                                  memory.source_external_bytes);
              }
              ArrayRequire(limit >= replay, ArrayErrorCode::kWorkspace);
              free = std::min(free, limit - replay);
            }
            ArrayRequire(free >= path_bytes, ArrayErrorCode::kWorkspace);
            const auto keep =
                std::min(memory.local_rows, (free - path_bytes) / row_bytes);
            ArrayRequire(schedule.allow_spill || keep == memory.local_rows,
                         ArrayErrorCode::kWorkspace);
            half = GtoAllocate<T>(p, ArrayMultiply(keep, pairs));
            stored = memory.local_rows - keep;
            report.integral_resident_bytes =
                std::max(report.integral_resident_bytes, half.Bytes());
            report.integral_spill_bytes = ArraySizeAdd(
                report.integral_spill_bytes, half_bytes(memory) - half.Bytes());
            report.external_payload_bytes =
                std::max(report.external_payload_bytes, memory.external_bytes);
            if (selected_fields && width > Result::kWidth + 1) {
              const auto count =
                  std::min(ArrayMultiply(tile_size, width),
                           context.Policy().transfer_bytes / sizeof(T));
              const auto remaining = room();
              if (count > tile_size &&
                  count * sizeof(T) <=
                      remaining - std::min(remaining, replay_bytes(memory))) {
                auto staging = Buffer<T>::CreateForOverwrite(p, count);
                if (staging) {
                  tile = std::move(staging).Value();
                }
              }
            }
            if (spin == 0 && selected_fields &&
                active[0].size() == active[1].size()) {
              constexpr auto kMaxSourceCacheBytes = 2UZ << 20;
              const auto remaining = room();
              source_cache.emplace(transform.PrepareSourceCache(
                  p, std::min(kMaxSourceCacheBytes,
                              remaining -
                                  std::min(remaining, replay_bytes(memory)))));
            }
          });
          const auto publish = [&](auto first, auto r0, auto s0, auto data) {
            PublishSpatialCCSDMoTiles(
                integrals[group], {no[spin], no[spin]},
                {active[spin].size(), active[spin].size()}, width, first, r0,
                s0, data, T(scale), tile.Span());
          };
#if defined(AUTOQC_USE_HDF5)
          if (schedule.allow_spill && context.MaxCount(stored)) {
            file.emplace(scratch->Register("uccsd_half"));
            context.Require(transform
                                .Execute(*scratch, *file, generation, publish,
                                         nullptr, half.Span())
                                .complete,
                            ArrayErrorCode::kLayout);
          } else
#endif
          {
            context.Require(
                transform
                    .ExecuteResident(generation, publish, half.Span(),
                                     source_cache ? &*source_cache : nullptr)
                    .complete,
                ArrayErrorCode::kLayout);
          }
        }
        if (spin == 0) {
          const auto batch = memory.options.row_tile;
          const auto kept = memory.local_rows - stored;
          std::optional<AO2MOPairWorkspace<T>> pair;
          context.Validate([&] {
            if (memory.local_rows) {
              pair.emplace(beta, beta, p, room(), memory.options.tile, batch);
            }
          });
          const auto replay = [&](auto&& read_rows, auto&& read_panel,
                                  std::span<T> cache = {}) {
            for (std::size_t first = 0; first < memory.local_rows;
                 first += batch) {
              const auto global =
                  (first / batch * ranks + as<std::size_t>(context.Rank())) *
                  batch;
              const auto count = std::min(batch, memory.local_rows - first);
              const auto start = std::min(first + count, std::max(first, kept));
              if (!cache.empty() && start < first + count) {
                read_rows(start - kept,
                          NDArray<T, 2>(cache, {first + count - start, pairs}));
              }
              pair->ExecuteBatches(
                  count,
                  [&](std::size_t i, std::size_t k, std::size_t l,
                      NDArray<T, 2> panel) {
                    const auto row = first + i;
                    if (row < kept || !cache.empty()) {
                      const auto* values =
                          row < kept ? half.Span().data() + row * pairs
                                     : cache.data() + (row - start) * pairs;
                      ReadAO2MOPackedPairPanel(values, k, l, panel);
                    } else {
                      read_panel(row - kept, k, l, panel);
                    }
                  },
                  [&](std::size_t i, auto r0, auto s0, auto data) {
                    PublishSpatialCCSDMoTiles(
                        integrals[1], no, {active[0].size(), active[1].size()},
                        width, global + i, r0, s0, data, T(scale), tile.Span());
                  },
                  execution);
            }
          };
#if defined(AUTOQC_USE_HDF5)
          if (file) {
            std::optional<IOPlan<T, 2>> io;
            std::optional<decltype(owner->ReserveExternalBytes(0))> cache;
            Buffer<T> cached_rows;
            context.Validate([&] {
              const auto bytes =
                  memory.external_bytes - memory.source_external_bytes;
              ArrayRequire(
                  ArraySizeAdd(path_bytes,
                               ArraySizeAdd(bytes, memory.options.io_bytes)) <=
                      room(),
                  ArrayErrorCode::kWorkspace);
              cache.emplace(owner->ReserveExternalBytes(bytes));
              io.emplace(p, memory.options.io_bytes);
              // Reuse space released by AA to read each spilled row once.
              const auto rows = std::min(stored, batch);
              const auto bytes_for_rows = ArrayMultiply(rows, row_bytes);
              if (ArraySizeAdd(bytes_for_rows, path_bytes) <= room()) {
                cached_rows = GtoAllocate<T>(p, ArrayMultiply(rows, pairs));
              }
            });
            WithAO2MOHalfDataset<T>(
                *scratch, *file, {stored, pairs}, generation,
                HdfFileMode::kReadOnly, true, *io,
                [&](auto& dataset, auto& transfer) {
                  replay(
                      [&](auto row, auto block) {
                        dataset.ReadBlockInto({row, 0}, block, transfer);
                      },
                      [&](auto row, auto k, auto l, auto panel) {
                        ReadAO2MOPackedPairPanel(dataset, row, k, l, panel,
                                                 transfer);
                      },
                      cached_rows.Span());
                },
                memory.options.cache);
          } else
#endif
          {
            CollectivePhase(context, [&] {
              const auto unexpected_read = [](auto...) {
                ArrayRequire(false, ArrayErrorCode::kLayout);
              };
              replay(unexpected_read, unexpected_read);
            });
          }
        }
#if defined(AUTOQC_USE_HDF5)
        if (file) {
          scratch->Remove(*file);
        }
#endif
      }
    }
    if (context.Size() > 1) {
#if defined(AUTOQC_USE_MPI)
      if (field_window) {
        field_window->Sync();
      } else
#endif
      {
        apply(fixed, [](auto x) { x.Sync(); });
      }
    }
    if (trial) {
      std::array<std::span<double>, 2> diagonal;
      for (std::size_t spin = 0; spin < no.size(); ++spin) {
        diagonal[spin] =
            levels.Span().subspan(spin * rank, active[spin].size());
        c[spin] = {};
        trial->coefficients[spin] = {};
      }
      report.reference_energy = ((*trial).*orbital->update_trial)(
          context, p, fields, no, diagonal, report.reference_energy, execution);
      for (std::size_t spin = 0; spin < no.size(); ++spin) {
        publish_fock(spin, trial->fock[spin].Span());
        trial->fock[spin] = {};
      }
      if (context.Size() > 1) {
        apply(all.first(focks.size()), [](auto x) { x.Sync(); });
      }
    }

#if defined(AUTOQC_USE_HDF5)
    if (may_archive) {
      const auto resident_extra =
          ArrayMultiply(plan.elements, sizeof(T) + sizeof(double));
      const auto resident_floor = ArraySizeAdd(
          layout->Bytes(),
          retain ? std::max(resident_extra, layout->Bytes()) : resident_extra);
      const auto archive = context.MaxCount(
          storage == UCCSDAmplitudeStorage::kHdf5 || resident_floor > room());
      if (archive) {
        const auto outputs = orbital ? orbital->outputs : std::nullopt;
        Buffer<T> archived_gradient;
        std::array<DistributedWickInput<T>, 5> initial{};
        if (seed) {
          initial = {seed->SinglesAlpha(), seed->SinglesBeta(),
                     seed->DoublesAA(), seed->DoublesAB(), seed->DoublesBB()};
        }
        RunArchivedUCCSD<T>(
            *scratch, *owner, phase, room, fields, layout->singles,
            layout->doubles, no, eps, options, execution, report,
            orbital != nullptr,
            seed ? std::span<const DistributedWickInput<T>>(initial)
                 : std::span<const DistributedWickInput<T>>{},
            [&](const auto& archived, auto sources, ScratchSession& archive) {
              context.Require(retain || result.Converged(),
                              ArrayErrorCode::kNumeric);
              if (!result.Converged()) {
                return;
              }
              if (seed) {
                std::array<double, 2> norms{};
                CollectivePhase(context, [&] {
                  constexpr auto edge = Result::kWidth;
                  std::array<T, edge * edge * edge * edge> tile_values;
                  for (std::size_t b = 0; b < initial.size(); ++b) {
                    const auto weight = b == 2 || b == 4 ? .5 : 1.;
                    const auto source = sources[b];
                    std::visit(
                        [&](auto v) {
                          const auto& d = v.Descriptor();
                          for (std::size_t i = 0; i < d.LocalTileCount(); ++i) {
                            const auto tile = d.LocalTileId(i);
                            const auto lease = v.LocalTile(tile);
                            const auto prior = lease.View().Storage();
                            auto current =
                                std::span(tile_values).first(prior.size());
                            source.read(source.provider, tile, current);
                            Result::AccumulateRootStep(norms, current, prior,
                                                       weight);
                          }
                        },
                        initial[b]);
                  }
                  ArrayRequire(
                      std::isfinite(norms[0]) && std::isfinite(norms[1]),
                      ArrayErrorCode::kNumeric);
                });
                if (!Result::WithinRootStep(context, norms,
                                            orbital->max_root_step)) {
                  orbital->root_rejected = true;
                  return;
                }
              }
              if (retain) {
                prepare_left();
              }
              if (outputs) {
                context.Validate([&] {
                  const auto& g = *outputs;
                  const auto n = g[0].Size();
                  archived_gradient =
                      GtoAllocate<T>(p, ArraySizeAdd(n, g[1].Size()));
                  orbital->outputs = std::array{
                      NDArray<T, 2>(archived_gradient.Span().first(n),
                                    {g[0].shape()[0], g[0].shape()[1]}),
                      NDArray<T, 2>(archived_gradient.Span().subspan(n),
                                    {g[1].shape()[0], g[1].shape()[1]})};
                });
              }
              orbital->evaluate(
                  *orbital, context, p, archived, no, width,
                  options.residual_tolerance, room(), execution,
                  trial ? &*trial : nullptr,
                  retain ? result.left_->values.Span() : std::span<T>{},
                  sources, &archive, *owner,
                  storage == UCCSDAmplitudeStorage::kHdf5);
              report.adjoint_workspace_vectors = orbital->adjoint.capacity;
              report.adjoint_workspace_bytes = orbital->adjoint.backing_bytes;
              report.adjoint_basis_spill_bytes =
                  orbital->adjoint.scratch_written_bytes;
              report.adjoint_basis_reload_bytes =
                  orbital->adjoint.scratch_read_bytes;
              report.adjoint_rhs_spill_bytes =
                  orbital->adjoint.scratch_rhs_written_bytes;
              report.adjoint_rhs_reload_bytes =
                  orbital->adjoint.scratch_rhs_read_bytes;
              report.external_payload_bytes =
                  std::max(report.external_payload_bytes,
                           orbital->adjoint.scratch_external_bytes);
            },
            [&](auto&& read) {
              close();
              for (auto& fock : focks) {
                fock.reset();
              }
              for (auto& group : integrals) {
                for (auto& integral : group) {
                  integral.reset();
                }
              }
              std::ranges::fill(fields, DistributedWickInput<T>{});
              columns = {};
              levels = {};
              const auto execution_peak =
                  ArraySizeAdd(result.LocalBytes(), phase.Stats().peak_bytes);
              if (retain && (!result.Converged() || orbital->root_rejected ||
                             !orbital->adjoint.output_valid)) {
                report.controlled_peak_upper_bound_bytes = execution_peak;
                return;
              }
              result.right_.Allocate(context, a, *layout, room());
              CollectivePhase(context, [&] {
                const auto copy = [&](std::size_t b, auto view) {
                  const auto& d = view.Descriptor();
                  for (std::size_t i = 0; i < d.LocalTileCount(); ++i) {
                    const auto tile = d.LocalTileId(i);
                    const auto lease = view.WriteLocalTile(tile);
                    read(b, tile, lease.View().Storage());
                  }
                };
                for (std::size_t s = 0; s < result.right_.singles.size(); ++s) {
                  copy(s, result.right_.singles[s]->Handle());
                }
                for (std::size_t b = 0; b < result.right_.doubles.size(); ++b) {
                  copy(b + 2, result.right_.doubles[b]->Handle());
                }
              });
              report.controlled_peak_upper_bound_bytes = std::max(
                  execution_peak,
                  ArraySizeAdd(result.LocalBytes(), phase.Stats().live_bytes));
            });
        if (outputs) {
          if (orbital->adjoint.output_valid && result.Converged() &&
              !orbital->root_rejected) {
            for (std::size_t spin = 0; spin < outputs->size(); ++spin) {
              CopyInto((*orbital->outputs)[spin].AsConst(), (*outputs)[spin]);
            }
          }
          orbital->outputs = outputs;
        }
        report.archived_amplitudes = true;
        return result;
      }
      result.right_.Allocate(context, a, *layout, room(),
                             seed ? &seed->right_ : nullptr);
    }
#endif
    for (std::size_t s = 0; s < result.right_.singles.size(); ++s) {
      fields[n_fields + s] = result.right_.singles[s]->Handle().AsConst();
    }
    for (std::size_t b = 0; b < result.right_.doubles.size(); ++b) {
      fields[n_fields + 2 + b] = result.right_.doubles[b]->Handle().AsConst();
    }
    {
      Buffer<double> gaps;
      context.Validate([&] {
        ArrayRequire(ArrayMultiply(plan.elements, sizeof(double)) <= room(),
                     ArrayErrorCode::kWorkspace);
        gaps = GtoAllocate<double>(p, plan.elements);
        std::ranges::fill(gaps.Span(), 1.);
      });

      CollectivePhase(context, [&] {
        const auto panel = width * width * width * width;
        const auto needed = seed ? 0UZ : 2 * panel;
        ArrayRequire(needed * sizeof(T) <= room(), ArrayErrorCode::kWorkspace);
        auto buffer = GtoAllocate<T>(p, needed);
        for (std::size_t block = 0; block < 5; ++block) {
          const auto [arity, virtual_mask, spin_mask] =
              kUnrestrictedCCSDSlots[n_fields + block];
          (void)arity;
          const auto init = [&]<std::size_t r>(GlobalArrayView<T, r> handle,
                                               auto source) {
            const bool same = r == 4 && block != 3;
            const auto& descriptor = handle.Descriptor();
            const auto load = [&](std::array<std::size_t, r> coords,
                                  std::size_t lane) {
              const auto id = source.Descriptor().TileId(coords);
              const auto extents = source.Descriptor().TileShape(id);
              const auto slab =
                  buffer.Span().subspan(lane * panel, ArrayProduct(extents));
              source.ReadTileInto(id, slab);
              return NDArray<const T, r>(slab, extents);
            };
            for (std::size_t k = 0; k < descriptor.LocalTileCount(); ++k) {
              const auto id = descriptor.LocalTileId(k);
              const auto origin = descriptor.TileOrigin(id),
                         coords = descriptor.Coordinates(id);
              const auto lease = handle.WriteLocalTile(id);
              const auto view = lease.View();
              NDArray<const T, r> direct, exchange;
              if (!seed) {
                if constexpr (r == 2) {
                  direct = load({coords[1], coords[0]}, 0);
                } else {
                  direct =
                      load({coords[0], coords[2], coords[1], coords[3]}, 0);
                  if (same) {
                    exchange =
                        coords[2] == coords[3]
                            ? direct
                            : load({coords[0], coords[3], coords[1], coords[2]},
                                   1);
                  }
                }
              }
              const auto offset = as<std::size_t>(
                  view.data() - result.right_.values.Span().data());
              for (std::size_t i = 0; i < view.Size(); ++i) {
                std::array<std::size_t, r> at{};
                auto n = i;
                for (std::size_t j = at.size(); j-- > 0;) {
                  at[j] = n % view.shape()[j];
                  n /= view.shape()[j];
                }
                if constexpr (r == 4) {
                  if (same && (origin[0] + at[0] == origin[1] + at[1] ||
                               origin[2] + at[2] == origin[3] + at[3])) {
                    continue;
                  }
                }
                double gap = 0.;
                for (std::size_t j = 0; j < at.size(); ++j) {
                  const auto spin = (spin_mask >> j) & 1UZ;
                  const bool vir = ((virtual_mask >> j) & 1UZ) != 0;
                  gap += (vir ? 1. : -1.) *
                         eps[spin][origin[j] + at[j] + (vir ? no[spin] : 0)];
                }
                ArrayRequire(std::isfinite(gap) && gap != 0.,
                             ArrayErrorCode::kNumeric);
                gaps.Span()[offset + i] = gap;
                if (seed) {
                  continue;
                }
                if constexpr (r == 2) {
                  view.Storage()[i] = -direct.At({at[1], at[0]}) / gap;
                } else {
                  const auto j = direct.At({at[0], at[2], at[1], at[3]});
                  const auto k =
                      same ? exchange.At({at[0], at[3], at[1], at[2]}) : T{};
                  view.Storage()[i] = -ArrayConjugate(j - k) / gap;
                }
              }
            }
          };
          if (block < 2) {
            init(result.right_.singles[block]->Handle(),
                 focks[4 * block + 1]->Handle().AsConst());
          } else {
            init(result.right_.doubles[block - 2]->Handle(),
                 integrals[block - 2][10]->Handle().AsConst());
          }
        }
      });
      const auto padding =
          plan.elements -
          result.SinglesAlpha().Descriptor().LocalStorage().size() -
          result.SinglesBeta().Descriptor().LocalStorage().size() -
          result.DoublesAA().Descriptor().LocalStorage().size() -
          result.DoublesAB().Descriptor().LocalStorage().size() -
          result.DoublesBB().Descriptor().LocalStorage().size();
      const auto space = GlobalArraySolverSpace<T, double>::Prepare(
          context, padding, result.SinglesAlpha(), result.SinglesBeta(),
          result.DoublesAA(), result.DoublesAB(), result.DoublesBB());
      using Space = std::remove_cvref_t<decltype(space)>;
      std::optional<MixingWorkspacePlan<Space, Space>> mixing_plan;
      std::optional<Buffer<std::byte>> history;
      context.Validate([&] {
        mixing_plan.emplace(DIISWorkspace(space, space, options.mixing));
        const auto needed = ArraySizeAdd(mixing_plan->Bytes(), layout->Bytes());
        if (scratch && needed > room()) {
          return;
        }
        ArrayRequire(needed <= room(), ArrayErrorCode::kWorkspace);
        auto h = mixing_plan->Allocate(p);
        ArrayRequire(bool(h), ArrayErrorCode::kWorkspace);
        history.emplace(std::move(h).Value());
      });
#if defined(AUTOQC_USE_MPI)
      if constexpr (std::same_as<T, double>) {
        if (selected_fields && width > Result::kWidth && history) {
          using Data = UnrestrictedCCSDCoulombContractionData;
          using Program = DistributedWickValueProgram<Data, n_fields>;
          Program::Shapes shapes{};
          context.Validate([&] {
            for (std::size_t i = 0; i < shapes.size(); ++i) {
              shapes[i] =
                  std::visit([](const auto view) { return view.shape(); },
                             fields[Data::bindings[i]]);
            }
          });
          typename Result::State residual;
          std::optional<Program> program;
          try {
            residual.Allocate(context, p, *layout, room());
            const auto ladder_work = std::max(CCSDLadderWork(no[0], nv[0]),
                                              CCSDLadderWork(no[1], nv[1]));
            program.emplace(context, p, shapes, width, room(),
                            CCSDSharedExecution(execution, ladder_work));
          } catch (const ArrayError& error) {
            if (error.Code() != ArrayErrorCode::kWorkspace) {
              throw;
            }
          }
          if (program) {
            CollectivePhase(context, [&] { program->Load(fields, false); });
            program->Open();
            try {
              MixingWorkspace mixing(*mixing_plan, space, space,
                                     history->Span());
              report.diis_history_resident_bytes =
                  ArrayMultiply(ArrayMultiply(2, mixing_plan->Capacity()),
                                ArrayMultiply(plan.elements, sizeof(T)));
              const auto before = phase.Stats().allocations;
              CCSDIterateInto<T>(
                  result.right_.values.Span(), residual.values.Span(),
                  gaps.Span(), options, options.mixing, mixing, report, [&] {
                    CollectivePhase(context,
                                    [&] { program->Load(fields, true); });
                    program->Evaluate();
                    CollectivePhase(context, [&] {
                      for (std::size_t spin = 0; spin < 2; ++spin) {
                        program->Store(spin + 1,
                                       residual.singles[spin]->Handle());
                      }
                      for (std::size_t b = 0; b < 3; ++b) {
                        program->Store(b + 3, residual.doubles[b]->Handle());
                      }
                      ZeroCCSDRepeatedDoubles(residual.doubles[0]->Handle());
                      ZeroCCSDRepeatedDoubles(residual.doubles[2]->Handle());
                    });
                    return program->Energy();
                  });
              report.hot_controlled_allocations =
                  phase.Stats().allocations - before;
            } catch (...) {
              program->Close();
              throw;
            }
            program->Close();
            close();
            account_peak();
            return result;
          }
        }
      }
#endif
      if (context.Size() > 1) {
        apply(all.subspan(n_fields), [](auto x) { x.OpenRemoteAccess(); });
      }
      const auto prepare = [&]<std::size_t index>() {
        using Plan =
            DistributedWickEquationPlan<T,
                                        std::tuple_element_t<index, Recipes>>;
        std::array < std::size_t, index == 0 ? 0 : index<3 ? 2 : 4> extent{};
        std::span<const std::size_t> exact;
        if constexpr (index != 0) {
          if (selected_fields && width > Result::kWidth) {
            const auto& out = [&]() -> const auto& {
              if constexpr (index < 3) {
                return result.right_.singles[index - 1]->Descriptor();
              } else {
                return result.right_.doubles[index - 3]->Descriptor();
              }
            }();
            if (out.LocalTileCount()) {
              extent = out.TileShape(out.LocalTileId(0));
              exact = extent;
              for (std::size_t i = 1; i < out.LocalTileCount(); ++i) {
                if (out.TileShape(out.LocalTileId(i)) != extent) {
                  exact = {};
                  break;
                }
              }
            }
          }
        }
        return Plan(context, p, fields, room(), execution, {},
                    selected_fields ? Plan::Bindings::kStructuralZeros
                                    : Plan::Bindings::kAll,
                    exact);
      };
      auto energy = prepare.template operator()<0>();
      auto sa = prepare.template operator()<1>();
      auto sb = prepare.template operator()<2>();
      auto aa = prepare.template operator()<3>();
      auto ab = prepare.template operator()<4>();
      auto bb = prepare.template operator()<5>();
      using RemoteScratch = DistributedWickRemoteScratch<T>;
      Buffer<typename RemoteScratch::Key> shared_keys;
      const auto shared_stride = width * width * width * width;
      Buffer<T> tile_error;
      const auto solve = [&](auto& mixing) {
        using Mixing = std::remove_cvref_t<decltype(mixing)>;
        typename Result::State residual;
        std::array<bool, 2> fold_same{};
        Buffer<T> mirror;
        if constexpr (!Mixing::kExternalHistory) {
          residual.Allocate(context, p, *layout, room());
          if (selected_fields) {
            for (std::size_t spin = 0; spin < fold_same.size(); ++spin) {
              const auto& spec = layout->doubles[2 * spin];
              fold_same[spin] = ArrayProduct(spec.shape) != 0 &&
                                (spec.tile_shape[0] < spec.shape[0] ||
                                 spec.tile_shape[2] < spec.shape[2]);
            }
            if (fold_same[0] || fold_same[1]) {
              context.Validate([&] {
                if (shared_stride * sizeof(T) <= room()) {
                  auto storage =
                      Buffer<T>::CreateForOverwrite(p, shared_stride);
                  if (storage) {
                    mirror = std::move(storage).Value();
                  }
                }
              });
              if (context.MaxCount(!mirror.Size())) {
                mirror = {};
                fold_same.fill(false);
              }
            }
          }
        }
        auto scratch_values = [&] {
          if constexpr (requires { mixing.PrimalScratch(); }) {
            return mixing.PrimalScratch();
          } else if constexpr (Mixing::kBlockedFit) {
            return std::span<T>{};
          } else {
            return mixing.FitStorage().Storage();
          }
        }();
        // Admit the solver before using spare capacity for optional RMA panels.
        aa.PrepareRemotePanelCache(room(), n_fields);
        ab.PrepareRemotePanelCache(room(), n_fields);
        bb.PrepareRemotePanelCache(room(), n_fields);
        sa.PrepareRemotePanelCache(room(), n_fields);
        sb.PrepareRemotePanelCache(room(), n_fields);
        energy.PrepareRemotePanelCache(room(), n_fields);
        const auto fixed_inputs = all.first(n_fields);
        const auto dynamic_inputs = all.subspan(n_fields);
        Buffer<T> cached_tiles;
        if constexpr (!Mixing::kExternalHistory) {
          if (context.Size() > 1) {
            using Key = typename RemoteScratch::Key;
            std::size_t tiles = 0;
            apply(all, [&](auto x) {
              const auto& d = x.Descriptor();
              tiles = ArraySizeAdd(tiles, d.TileCount() - d.LocalTileCount());
            });
            const auto tile_bytes = shared_stride * sizeof(T);
            const auto slots =
                std::min({768UZ, tiles, room() / (sizeof(Key) + tile_bytes)});
            if (slots) {
              auto keys = Buffer<Key>::CreateForOverwrite(p, slots);
              auto values = Buffer<T>::CreateForOverwrite(
                  p, ArrayMultiply(slots, shared_stride));
              if (keys && values) {
                shared_keys = std::move(keys).Value();
                cached_tiles = std::move(values).Value();
                scratch_values = cached_tiles.Span();
              }
            }
          }
        }
        using Scope = typename RemoteScratch::Scope;
        RemoteScratch shared(
            context, shared_keys.Span(), scratch_values, shared_stride,
            Mixing::kExternalHistory ? Scope::kRemoteAndExternal
                                     : Scope::kPrepared);
        bool refresh = false;
        auto* remote = shared_keys.Size() ? &shared : nullptr;
        if constexpr (!Mixing::kExternalHistory) {
          if (context.Size() > 1) {
            bool has_dynamic_tiles = false;
            CollectivePhase(context, [&] {
              if (!remote) {
                return;
              }
              const auto add = [&](std::size_t first) {
                energy.AddRemoteInputs(shared, first);
                sa.AddRemoteInputs(shared, first,
                                   residual.singles[0]->Handle());
                sb.AddRemoteInputs(shared, first,
                                   residual.singles[1]->Handle());
                aa.AddRemoteInputs(shared, first,
                                   residual.doubles[0]->Handle());
                ab.AddRemoteInputs(shared, first,
                                   residual.doubles[1]->Handle());
                bb.AddRemoteInputs(shared, first,
                                   residual.doubles[2]->Handle());
              };
              // Keep space for the per-iteration inputs before adding fields
              // that are already eligible for the ordinary equation caches.
              add(n_fields);
              has_dynamic_tiles = shared.HasPreparedTiles();
              add(0);
              shared.Seal();
              shared.Refresh(fixed_inputs);
            });
            remote = shared.HasPreparedTiles() ? &shared : nullptr;
            refresh = context.MaxCount(has_dynamic_tiles) != 0;
          }
        }
        bool first = true;
        const auto start_iteration = [&] {
          if (!std::exchange(first, false) && context.Size() > 1) {
            apply(dynamic_inputs, [](auto x) { x.Sync(); });
          }
          if constexpr (Mixing::kExternalHistory) {
            if (remote) {
              shared.Reset();
            }
          } else if (refresh) {
            CollectivePhase(context, [&] { shared.Refresh(dynamic_inputs); });
          }
          return energy.Value(remote);
        };
        const auto before = phase.Stats().allocations;
        if constexpr (Mixing::kExternalHistory) {
          const auto amplitudes = result.right_.values.Span();
          CCSDIterateResidualTiles<T>(
              amplitudes, gaps.Span(), options, options.mixing, mixing, report,
              [&](std::size_t slot, std::span<T> candidate) {
                const auto e = start_iteration();
                double norm = 0., step_norm = 0.;
                const auto emit = [&]<std::size_t r>(
                                      auto& recipe,
                                      GlobalArrayView<const T, r> model,
                                      bool same) {
                  const auto& array = model.Descriptor();
                  recipe.ForEachResidualTile(
                      model,
                      [&](std::size_t tile, auto sub) {
                        const auto lease = model.LocalTile(tile);
                        const auto offset = as<std::size_t>(
                            lease.View().data() - amplitudes.data());
                        auto step = tile_error.Span().first(sub.Size());
                        const auto origin = array.TileOrigin(tile);
                        for (std::size_t i = 0; i < step.size(); ++i) {
                          auto value = sub.Read(sub.LinearOffset(i));
                          if constexpr (r == 4) {
                            if (same) {
                              const auto n = sub.shape();
                              auto j = i;
                              std::array<std::size_t, r> at{};
                              for (std::size_t k = r; k-- > 0;) {
                                at[k] = origin[k] + j % n[k];
                                j /= n[k];
                              }
                              if (at[0] == at[1] || at[2] == at[3]) {
                                value = T{};
                              }
                            }
                          }
                          ArrayRequire(SolverFinite(value),
                                       ArrayErrorCode::kNumeric);
                          norm = std::hypot(norm, std::abs(value));
                          step[i] = -value / gaps.Span()[offset + i];
                          step_norm = std::hypot(step_norm, std::abs(step[i]));
                          candidate[offset + i] =
                              amplitudes[offset + i] + step[i];
                        }
                        mixing.StoreErrorBlock(slot, offset, step);
                      },
                      remote);
                };
                emit(sa, result.SinglesAlpha(), false);
                emit(sb, result.SinglesBeta(), false);
                emit(aa, result.DoublesAA(), true);
                emit(ab, result.DoublesAB(), false);
                emit(bb, result.DoublesBB(), true);
                context.Validate([&] {
                  for (std::size_t i = 1; i < plan.used; ++i) {
                    const auto end = plan.offsets[i - 1] + plan.counts[i - 1];
                    auto pad = candidate.subspan(end, plan.offsets[i] - end);
                    std::ranges::fill(pad, T{});
                    mixing.StoreErrorBlock(slot, end, pad);
                  }
                });
                return std::tuple{e, space.ReduceLocalNorm(norm),
                                  space.ReduceLocalNorm(step_norm)};
              });
        } else {
          const std::array same{residual.doubles[0]->Handle(),
                                residual.doubles[2]->Handle()};
          const auto close_mirrors = [&] {
            for (const auto x : same) {
              if (x.Descriptor().RemoteAccessOpen()) {
                x.CloseRemoteAccess();
              }
            }
          };
          try {
            for (std::size_t spin = 0; spin < same.size(); ++spin) {
              if (fold_same[spin]) {
                same[spin].OpenRemoteAccess();
              }
            }
            CCSDIterateInto<T>(
                result.right_.values.Span(), residual.values.Span(),
                gaps.Span(), options, options.mixing, mixing, report, [&] {
                  const auto e = start_iteration();
                  sa.ResidualInto(residual.singles[0]->Handle(), remote);
                  sb.ResidualInto(residual.singles[1]->Handle(), remote);
                  const auto same_spin = [&](auto& recipe, std::size_t spin) {
                    if (fold_same[spin]) {
                      PublishUCCSDSameSpinResidual(recipe, same[spin],
                                                   mirror.Span(), remote, spin);
                    } else {
                      recipe.ResidualInto(same[spin], remote);
                    }
                  };
                  same_spin(aa, 0);
                  ab.ResidualInto(residual.doubles[1]->Handle(), remote);
                  same_spin(bb, 1);
                  for (std::size_t spin = 0; spin < same.size(); ++spin) {
                    if (fold_same[spin]) {
                      same[spin].Sync();
                    }
                  }
                  CollectivePhase(context, [&] {
                    ZeroCCSDRepeatedDoubles(residual.doubles[0]->Handle());
                    ZeroCCSDRepeatedDoubles(residual.doubles[2]->Handle());
                  });
                  return e;
                });
          } catch (...) {
            close_mirrors();
            throw;
          }
          close_mirrors();
        }
        report.hot_controlled_allocations = phase.Stats().allocations - before;
      };
#if defined(AUTOQC_USE_HDF5)
      if (scratch && context.MaxCount(!history.has_value())) {
        history.reset();
        constexpr auto cache = DiskDIISWorkspace<T, Space>::kCache;
        constexpr auto external =
            cache.chunk_bytes + cache.metadata_bytes + cache.sieve_bytes;
        std::optional<BudgetAllocator<>::Reservation> tracked;
        std::optional<decltype(owner->ReserveExternalBytes(0))> reserved;
        context.Validate([&] {
          auto bytes = phase.ReserveBytes(external);
          ArrayRequire(bool(bytes), ArrayErrorCode::kWorkspace);
          tracked.emplace(std::move(bytes).Value());
          reserved.emplace(owner->ReserveExternalBytes(external));
          ArrayRequire(ArrayMultiply(shared_stride, sizeof(T)) <= room(),
                       ArrayErrorCode::kWorkspace);
          tile_error = GtoAllocate<T>(p, shared_stride);
        });
        std::size_t full_fit_minimum = 0;
        context.Validate([&] {
          full_fit_minimum =
              DiskDIISWorkspace<T, Space>::MinimumBytes(space, *mixing_plan);
        });
        const bool blocked_fit =
            context.MaxCount(full_fit_minimum > room()) != 0;
        if (context.NodeSize() < context.Size()) {
          // Keep enough for the disk solver before admitting remote panels.
          // Reloading small DIIS snapshots avoids repeated cross-node gets.
          std::size_t cache_room = 0;
          context.Validate([&] {
            const auto minimum =
                blocked_fit ? DiskDIISWorkspace<T, Space, true>::MinimumBytes(
                                  space, *mixing_plan)
                            : full_fit_minimum;
            const auto available = room();
            cache_room = available - std::min(available, minimum);
          });
          using Key = typename RemoteScratch::Key;
          const auto scratch_elements =
              blocked_fit
                  ? (std::same_as<T, double>
                         ? DiskDIISWorkspace<T, Space, true>::FactorElements(
                               options.mixing.history)
                         : 0UZ)
                  : space.StorageElements(options.mixing.history + 1);
          const auto slots = std::min({256UZ, cache_room / sizeof(Key),
                                       scratch_elements / shared_stride});
          if (slots) {
            auto keys = Buffer<Key>::CreateForOverwrite(p, slots);
            if (keys) {
              shared_keys = std::move(keys).Value();
            }
          }
          const auto lane = (cache_room - shared_keys.Bytes()) / 6;
          aa.PrepareRemotePanelCache(lane, n_fields);
          ab.PrepareRemotePanelCache(lane, n_fields);
          bb.PrepareRemotePanelCache(lane, n_fields);
          sa.PrepareRemotePanelCache(lane, n_fields);
          sb.PrepareRemotePanelCache(lane, n_fields);
          energy.PrepareRemotePanelCache(lane, n_fields);
        }
        report.blocked_diis = blocked_fit;
        const auto stats =
            blocked_fit
                ? WithDiskDIISWorkspace<T, true>(space, options.mixing,
                                                 *scratch, "uccsd_half", p,
                                                 room(), solve)
                : WithDiskDIISWorkspace<T>(space, options.mixing, *scratch,
                                           "uccsd_half", p, room(), solve);
        report.external_payload_bytes =
            std::max(report.external_payload_bytes, external);
        report.diis_history_resident_bytes = stats.resident_bytes;
        report.diis_history_spill_bytes = stats.written_bytes;
        report.diis_history_reload_bytes = stats.read_bytes;
      } else
#endif
      {
        MixingWorkspace mixing(*mixing_plan, space, space, history->Span());
        report.diis_history_resident_bytes =
            ArrayMultiply(ArrayMultiply(2, mixing_plan->Capacity()),
                          ArrayMultiply(plan.elements, sizeof(T)));
        solve(mixing);
      }
    }
    if (orbital) {
      context.Require(retain || result.Converged(), ArrayErrorCode::kNumeric);
      if (result.Converged()) {
        if (orbital->seed &&
            !result.WithinRootStep(context, *seed, orbital->max_root_step)) {
          orbital->root_rejected = true;
        } else {
          if (retain) {
            prepare_left();
          }
          orbital->evaluate(
              *orbital, context, p, fields, no, width,
              options.residual_tolerance, room(), execution,
              trial ? &*trial : nullptr,
              retain ? result.left_->values.Span() : std::span<T>{}, {},
              scratch, *owner, false);
          report.adjoint_workspace_vectors = orbital->adjoint.capacity;
          report.adjoint_workspace_bytes = orbital->adjoint.backing_bytes;
          report.adjoint_basis_spill_bytes =
              orbital->adjoint.scratch_written_bytes;
          report.adjoint_basis_reload_bytes =
              orbital->adjoint.scratch_read_bytes;
          report.adjoint_rhs_spill_bytes =
              orbital->adjoint.scratch_rhs_written_bytes;
          report.adjoint_rhs_reload_bytes =
              orbital->adjoint.scratch_rhs_read_bytes;
          report.external_payload_bytes =
              std::max(report.external_payload_bytes,
                       orbital->adjoint.scratch_external_bytes);
        }
      }
    }
    close();
  } catch (...) {
    close();
    throw;
  }
  account_peak();
  return result;
} catch (const ArrayError& error) {
  constexpr auto base = DistributedUnrestrictedCCSDResult<T>::kWidth;
  if (width > base && error.Code() == ArrayErrorCode::kWorkspace) {
    return RunCollective(context, scratch, orbital, restart, checkpoint_layout,
                         storage, base);
  }
  throw;
}

}  // namespace autoqc

#endif  // AUTOQC_CC_DISTRIBUTED_UCCSD_HPP
