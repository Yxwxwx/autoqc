#ifndef AUTOQC_MP_DISTRIBUTED_RESPONSE_HPP
#define AUTOQC_MP_DISTRIBUTED_RESPONSE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <span>
#include <tuple>
#include <utility>

#include "ao2mo/response.hpp"
#include "mp/distributed.hpp"
#include "mp/kernels.hpp"
#include "mp/response.hpp"
#include "utils/ga.hpp"

namespace autoqc {

template <LapackScalar T, std::size_t rank>
static void CheckMP2OwnerLayout(ExecutionContext& context,
                                GlobalArrayView<const T, rank> model,
                                GlobalArrayView<const T, rank> view) {
  ArrayRequire(view.IsBound() && !view.IsConjugated(), ArrayErrorCode::kLayout);
  const auto& d = view.Descriptor();
  ArrayRequire(&d.Context() == &context && d.HasPayload() &&
                   d.State() == GlobalArrayState::kComplete &&
                   d.Distribution() != GlobalArrayDistribution::kReplicated,
               ArrayErrorCode::kLayout);
  GlobalArrayMatchLayout(model, view);
}

static inline void MatchMP2OwnerEnergies(ExecutionContext& context,
                                         std::span<const double> fields) {
  context.Validate([&] {
    for (const auto value : fields) {
      ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
    }
  });
  std::array<std::uint64_t, 32> words{};
  for (std::size_t i = 0; i < fields.size();) {
    const auto count = std::min(words.size(), fields.size() - i);
    for (std::size_t j = 0; j < count; ++j) {
      words[j] = std::bit_cast<std::uint64_t>(fields[i + j]);
    }
    context.MatchWords(std::span(words).first(count));
    i += count;
  }
}

template <LapackScalar T, std::size_t rank, std::size_t read, std::size_t write,
          std::size_t fields>
static void CheckMP2OwnerResponse(
    ExecutionContext& context,
    std::array<GlobalArrayView<const T, rank>, 2> primals,
    const std::array<std::span<const double>, fields>& orbital_energies,
    std::span<const std::byte> plan, bool enough_workspace,
    const std::array<GlobalArrayView<const T, rank>, read>& read_arrays,
    const std::array<GlobalArrayView<T, rank>, write>& write_arrays,
    std::initializer_list<std::span<const std::byte>> read_buffers,
    std::initializer_list<std::span<const std::byte>> write_buffers) {
  using Bytes = std::span<const std::byte>;
  using Input = GlobalArrayView<const T, rank>;
  std::array<Input, write> outputs{};
  context.Validate([&] {
    ArrayRequire(enough_workspace, ArrayErrorCode::kWorkspace);
    for (const auto x : read_arrays) {
      CheckMP2OwnerLayout(context, primals[0], x);
    }
    for (std::size_t i = 0; i < write; ++i) {
      outputs[i] = write_arrays[i].AsConst();
      CheckMP2OwnerLayout(context, primals[0], outputs[i]);
    }
    const auto bytes = [](Input a) {
      return std::as_bytes(a.Descriptor().LocalStorage());
    };
    const auto disjoint = [](Bytes a, Bytes b) {
      ArrayRequire(!ArrayRangesOverlap(a.data(), a.size(), b.data(), b.size()),
                   ArrayErrorCode::kAliasing);
    };
    const auto check_read = [&](Bytes out) {
      for (const auto a : primals)
        disjoint(out, bytes(a));
      for (const auto a : read_arrays)
        disjoint(out, bytes(a));
      for (const auto v : read_buffers)
        disjoint(out, v);
      for (const auto field : orbital_energies) {
        disjoint(out, std::as_bytes(field));
      }
      disjoint(out, plan);
    };
    for (auto i = write_buffers.begin(); i != write_buffers.end(); ++i) {
      check_read(*i);
      for (auto j = write_buffers.begin(); j != i; ++j)
        disjoint(*i, *j);
    }
    for (std::size_t i = 0; i < write; ++i) {
      const auto out = bytes(outputs[i]);
      check_read(out);
      for (const auto b : write_buffers)
        disjoint(out, b);
      for (std::size_t j = 0; j < i; ++j)
        disjoint(out, bytes(outputs[j]));
    }
  });
  if (context.Size() > 1) {
    std::array<std::uint64_t, 2 + read + write> ids{};
    ids[0] = rank;
    ids[1] = read;
    auto next = ids.begin() + 2;
    for (const auto a : read_arrays)
      *next++ = a.Descriptor().Identity();
    for (const auto a : outputs)
      *next++ = a.Descriptor().Identity();
    context.MatchWords(ids);
  }
}

// Fixed-MO E/R and first derivatives. Every rank borrows the same real orbital
// energies and complete owner tiles with the layout of distributed RMP2. The
// context, fields and their owners must outlive the plan. Orbital energies
// are immutable for a prepared plan.
template <LapackScalar T>
class RestrictedMP2DistributedResponse {
  using Input = GlobalArrayView<const T, 2>;
  using Output = GlobalArrayView<T, 2>;
  using Bytes = std::span<const std::byte>;
  static constexpr auto kEnergy = MP2Kernel::kRestrictedOwnerEnergy;
  static constexpr auto kResidual = MP2Kernel::kRestrictedOwnerResidual;

 public:
  RestrictedMP2DistributedResponse(ExecutionContext& context, Input integrals,
                                   Input amplitudes,
                                   std::span<const double> occupied,
                                   std::span<const double> virtuals)
      : context_(context),
        integrals_(integrals),
        amplitudes_(amplitudes),
        occupied_(occupied),
        virtuals_(virtuals) {
    context_.Validate([&] {
      ArrayRequire(integrals_.IsBound(), ArrayErrorCode::kLayout);
      const auto& d = integrals_.Descriptor();
      CheckMP2OwnerLayout(context_, integrals_, integrals_);
      CheckMP2OwnerLayout(context_, integrals_, amplitudes_);
      const auto no = occupied_.size(), nv = virtuals_.size();
      const auto pairs = ArrayMultiply(no, nv);
      ArrayRequire(d.Shape() == std::array{pairs, pairs},
                   ArrayErrorCode::kShape);
      if (pairs) {
        ArrayRequire(d.TileCounts() == std::array{no, 1UZ},
                     ArrayErrorCode::kLayout);
        for (std::size_t i = 0; i < no; ++i) {
          ArrayRequire(d.Boundaries(0)[i + 1] == (i + 1) * nv,
                       ArrayErrorCode::kLayout);
        }
      }
      energies_ = ArraySizeAdd(no, nv);
      if (d.LocalTileCount()) {
        tile_elements_ = ArrayMultiply(pairs, nv);
        const auto packing = ArraySizeAdd(ArrayMultiply(2, tile_elements_),
                                          ArraySizeAdd(energies_, 1));
        const auto extra = ArraySizeAdd(1, tile_elements_);
        local_work_ = ArraySizeAdd(
            extra,
            MP2VjpPackedElements(packing, tile_elements_, tile_elements_));
      }
      const auto required =
          ArraySizeAdd(ArrayMultiply(2, energies_), local_work_);
      (void)ArrayMultiply(required, sizeof(T));
      ArrayRequire(
          context_.Size() == 1 || context_.Policy().transfer_bytes >= sizeof(T),
          ArrayErrorCode::kWorkspace);
    });
    context_.MatchWords(std::array{integrals_.Descriptor().Identity(),
                                   amplitudes_.Descriptor().Identity()});
    context_.MatchWords(
        std::array<std::uint64_t, 2>{occupied_.size(), virtuals_.size()});
    MatchMP2OwnerEnergies(context_, occupied_);
    MatchMP2OwnerEnergies(context_, virtuals_);
  }

  std::size_t WorkspaceElements() const {
    return 2 * energies_ + local_work_;
  }

  // Overwrite residual tiles and return one logical E, replicated to readers.
  T ValueResidualInto(Output residual, std::span<T> workspace) const {
    Preflight(std::array<Input, 0>{}, std::array{residual}, {},
              {std::as_bytes(workspace)}, workspace);
    auto work = Bind(workspace);
    T energy{};
    ForEachTile(work, [&](std::size_t id, std::size_t,
                          const MP2KernelInputs<kResidual, T>& inputs) {
      const auto tile = residual.WriteLocalTile(id);
      const auto r = Excitations(tile.View());
      RestrictedMP2OwnerResidualInto(inputs, r.AsDynamic());
      std::array<T, 1> value{};
      const NDArray<T, 0> scalar(value, {});
      RestrictedMP2OwnerEnergyInto(std::array{inputs[0], inputs[1]},
                                   scalar.AsDynamic());
      energy += value[0];
    });
    return context_.Size() == 1 ? energy : context_.Sum(energy);
  }

  // The energy tangent is replicated. Amplitude/integral directions and the
  // residual tangent use the same unique-owner layout as their primals.
  T JvpInto(Input g_direction, Input t_direction,
            std::span<const double> occupied_direction,
            std::span<const double> virtual_direction, Output tangent,
            std::span<T> workspace) const {
    Preflight(
        std::array{g_direction, t_direction}, std::array{tangent},
        {std::as_bytes(occupied_direction), std::as_bytes(virtual_direction)},
        {std::as_bytes(workspace)}, workspace);
    context_.Require(occupied_direction.size() == occupied_.size() &&
                         virtual_direction.size() == virtuals_.size(),
                     ArrayErrorCode::kShape);
    MatchMP2OwnerEnergies(context_, occupied_direction);
    MatchMP2OwnerEnergies(context_, virtual_direction);
    auto work = Bind(workspace);
    std::ranges::copy(occupied_direction, work.eo_aux.begin());
    std::ranges::copy(virtual_direction, work.ev_aux.begin());
    T energy{};
    ForEachTile(work, [&](std::size_t id, std::size_t i,
                          const MP2KernelInputs<kResidual, T>& inputs) {
      const auto dg = g_direction.LocalTile(id);
      const auto dt = t_direction.LocalTile(id);
      const std::array<std::span<const T>, 5> direction{
          dg.View().Storage(), dt.View().Storage(), work.eo_aux, work.ev_aux,
          work.eo_aux.subspan(i, 1)};
      std::array<T, 1> de{};
      MP2JvpInto<kEnergy, T>({inputs[0], inputs[1]},
                             {direction[0], direction[1]}, de, work.inner);
      energy += de[0];
      MP2JvpInto<kResidual, T>(inputs, direction, work.residual, work.inner);
      const auto tile = tangent.WriteLocalTile(id);
      const auto r = Excitations(tile.View());
      UnpackRangeInto(std::span<const T>(work.residual), 0, r);
    });
    return context_.Size() == 1 ? energy : context_.Sum(energy);
  }

  // Only rank 0 supplies the seed of the one logical E. Overwrite all
  // adjoints. Orbital-energy cotangents are summed and returned to every rank.
  void VjpInto(T energy_seed, Input residual_seed, Output integral_adjoint,
               Output amplitude_adjoint, std::span<double> occupied_adjoint,
               std::span<double> virtual_adjoint,
               std::span<T> workspace) const {
    Preflight(std::array{residual_seed},
              std::array{integral_adjoint, amplitude_adjoint}, {},
              {std::as_bytes(occupied_adjoint), std::as_bytes(virtual_adjoint),
               std::as_bytes(workspace)},
              workspace);
    context_.Validate([&] {
      ArrayRequire(occupied_adjoint.size() == occupied_.size() &&
                       virtual_adjoint.size() == virtuals_.size(),
                   ArrayErrorCode::kShape);
      ArrayRequire((context_.Rank() == 0 || energy_seed == T{}) &&
                       std::isfinite(std::real(energy_seed)) &&
                       std::isfinite(std::imag(energy_seed)),
                   ArrayErrorCode::kNumeric);
    });
    if (context_.Size() > 1) {
      context_.Broadcast(std::span(&energy_seed, 1), 0);
    }
    auto work = Bind(workspace);
    std::ranges::fill(work.eo_aux, T{});
    std::ranges::fill(work.ev_aux, T{});
    ForEachTile(work, [&](std::size_t id, std::size_t i,
                          const MP2KernelInputs<kResidual, T>& inputs) {
      const auto g = integral_adjoint.WriteLocalTile(id);
      const auto t = amplitude_adjoint.WriteLocalTile(id);
      const auto r = residual_seed.LocalTile(id);
      auto gbar = g.View().Storage(), tbar = t.View().Storage();
      std::ranges::fill(gbar, T{});
      std::ranges::fill(tbar, T{});
      if (energy_seed != T{}) {
        MP2VjpInto<kEnergy, T>({inputs[0], inputs[1]}, {&energy_seed, 1},
                               {gbar, tbar}, work.inner);
      }
      work.owner[0] = T{};
      PackRangeInto(Excitations(r.View()), 0, work.residual);
      MP2VjpInto<kResidual, T>(
          inputs, work.residual,
          {gbar, tbar, work.eo_aux, work.ev_aux, work.owner}, work.inner);
      work.eo_aux[i] += work.owner[0];
    });
    if (context_.Size() > 1) {
      context_.Sum(workspace.subspan(energies_, energies_));
    }
    std::ranges::transform(work.eo_aux, occupied_adjoint.begin(),
                           [](T v) { return std::real(v); });
    std::ranges::transform(work.ev_aux, virtual_adjoint.begin(),
                           [](T v) { return std::real(v); });
  }

 private:
  struct Work {
    std::span<T> eo, ev, eo_aux, ev_aux, owner, residual, inner;
  };

  Work Bind(std::span<T> values) const {
    const auto no = occupied_.size(), nv = virtuals_.size();
    const auto fields = values.first(2 * energies_);
    const auto tile = values.subspan(fields.size(), local_work_);
    const auto owner = tile.first(local_work_ != 0 ? 1 : 0);
    auto after_owner = tile.subspan(owner.size());
    Work work{fields.first(no),
              fields.subspan(no, nv),
              fields.subspan(energies_, no),
              fields.subspan(energies_ + no, nv),
              owner,
              after_owner.first(tile_elements_),
              after_owner.subspan(tile_elements_)};
    std::ranges::copy(occupied_, work.eo.begin());
    std::ranges::copy(virtuals_, work.ev.begin());
    return work;
  }

  template <class U>
  NDArray<U, 4> Excitations(NDArray<U, 2> tile) const {
    const auto nv = virtuals_.size();
    return tile.template Reshape<4>({1, nv, occupied_.size(), nv})
        .TransposeView({0, 2, 1, 3});
  }

  template <class F>
  void ForEachTile(Work work, F&& action) const {
    context_.Validate([&] {
      const auto& layout = integrals_.Descriptor();
      const auto nv = virtuals_.size();
      const NDArray<const T, 1> eo(work.eo, {work.eo.size()}),
          ev(work.ev, {work.ev.size()});
      for (std::size_t local = 0; local < layout.LocalTileCount(); ++local) {
        const auto id = layout.LocalTileId(local);
        const auto i = layout.TileOrigin(id)[0] / nv;
        const auto g = integrals_.LocalTile(id);
        const auto t = amplitudes_.LocalTile(id);
        const auto integrals =
            g.View().template Reshape<4>({1, nv, occupied_.size(), nv});
        const auto excitations = Excitations(t.View());
        const NDArray<const T, 1> owned(work.eo.subspan(i, 1), {1});
        action(id, i,
               MP2KernelInputs<kResidual, T>{
                   integrals.AsDynamic(), excitations.AsDynamic(),
                   eo.AsDynamic(), ev.AsDynamic(), owned.AsDynamic()});
      }
    });
  }

  template <std::size_t read, std::size_t write>
  void Preflight(const std::array<Input, read>& read_arrays,
                 const std::array<Output, write>& write_arrays,
                 std::initializer_list<Bytes> read_buffers,
                 std::initializer_list<Bytes> write_buffers,
                 std::span<T> workspace) const {
    CheckMP2OwnerResponse(context_, std::array{integrals_, amplitudes_},
                          std::array{occupied_, virtuals_},
                          std::as_bytes(std::span(this, 1)),
                          workspace.size() >= WorkspaceElements(), read_arrays,
                          write_arrays, read_buffers, write_buffers);
  }

  ExecutionContext& context_;
  Input integrals_, amplitudes_;
  std::span<const double> occupied_, virtuals_;
  std::size_t energies_ = 0, tile_elements_ = 0, local_work_ = 0;
};

// With antisymmetrization, the raw Coulomb tile is projected along a,b
// before entering the finite kernel. The owner i=j plane is zero in V.
enum class MP2OwnerInteraction : std::uint8_t {
  kAntisymmetrized,
  kOppositeSpin
};

// Rank-four operands use (i,j,a,b) tiles holding a complete (j,a,b) panel.
// Energy fields and their directions are replicated real spans in i,j,a,b
// order. VJP returns separate contributions for the four roles. Sum the
// appropriate roles when two axes use the same physical orbital energies.
template <LapackScalar T, MP2OwnerInteraction interaction>
class SpinMP2DistributedResponse {
  using Input = GlobalArrayView<const T, 4>;
  using Output = GlobalArrayView<T, 4>;
  using Bytes = std::span<const std::byte>;
  using Fields = std::array<std::span<const double>, 4>;
  static constexpr auto kE = MP2Kernel::kOppositeSpinEnergy;
  static constexpr auto kR = MP2Kernel::kOppositeSpinResidual;
  static constexpr bool kAntisymmetric =
      interaction == MP2OwnerInteraction::kAntisymmetrized;
  static_assert(kAntisymmetric ||
                interaction == MP2OwnerInteraction::kOppositeSpin);
  static constexpr double kWeight = kAntisymmetric ? .25 : 1.;

 public:
  SpinMP2DistributedResponse(ExecutionContext& context, Input coulomb,
                             Input amplitudes, Fields energies)
      : context_(context), g_(coulomb), t_(amplitudes), energies_(energies) {
    context_.Validate([&] {
      CheckMP2OwnerLayout(context_, g_, g_);
      CheckMP2OwnerLayout(context_, g_, t_);
      const auto& d = g_.Descriptor();
      std::array<std::size_t, 4> shape{};
      for (std::size_t i = 0; i < shape.size(); ++i) {
        shape[i] = energies_[i].size();
        energy_count_ = ArraySizeAdd(energy_count_, shape[i]);
      }
      ArrayRequire(d.Shape() == shape, ArrayErrorCode::kShape);
      CheckSharedEnergies(energies_);
      if (ArrayProduct(shape)) {
        ArrayRequire(d.TileCounts() == std::array{shape[0], 1UZ, 1UZ, 1UZ},
                     ArrayErrorCode::kLayout);
        const auto bounds = d.Boundaries(0);
        for (std::size_t i = 0; i < bounds.size(); ++i) {
          ArrayRequire(bounds[i] == i, ArrayErrorCode::kLayout);
        }
      }
      if (d.LocalTileCount()) {
        shape[0] = 1;
        tile_count_ = ArrayProduct(shape);
        const auto fields =
            ArraySizeAdd(ArrayMultiply(2, tile_count_),
                         ArraySizeAdd(1, energy_count_ - energies_[0].size()));
        const auto largest =
            std::ranges::max({tile_count_, shape[1], shape[2], shape[3], 1UZ});
        inner_count_ = MP2VjpPackedElements(fields, tile_count_, largest);
      }
      workspace_count_ = ArraySizeAdd(
          ArrayMultiply(2, energy_count_),
          ArraySizeAdd(inner_count_,
                       kAntisymmetric ? ArrayMultiply(2, tile_count_) : 0));
      (void)ArrayMultiply(workspace_count_, sizeof(T));
    });
    context_.MatchWords(
        std::array{std::uint64_t{0x53504d503244ULL},
                   std::uint64_t{std::to_underlying(interaction)},
                   g_.Descriptor().Identity(), t_.Descriptor().Identity()});
    for (const auto e : energies_) {
      MatchMP2OwnerEnergies(context_, e);
    }
  }

  std::size_t WorkspaceElements() const {
    return workspace_count_;
  }

  T ValueResidualInto(Output residual, std::span<T> workspace) const {
    Preflight(std::array<Input, 0>{}, std::array{residual}, {},
              {std::as_bytes(workspace)}, workspace);
    auto work = Bind(workspace);
    T energy{};
    ForEachTile(work, [&](std::size_t id, std::size_t, const auto& inputs) {
      const auto lease = residual.WriteLocalTile(id);
      OppositeSpinMP2ResidualInto(inputs, lease.View().AsDynamic());
      std::array<T, 1> local{};
      const NDArray<T, 0> out(local, {});
      OppositeSpinMP2EnergyInto(std::array{inputs[0], inputs[1]},
                                out.AsDynamic());
      energy += local[0];
    });
    return T(kWeight) * context_.Sum(energy);
  }

  T JvpInto(Input dg, Input dt, Fields direction, Output tangent,
            std::span<T> workspace) const {
    Preflight(std::array{dg, dt}, std::array{tangent},
              {std::as_bytes(direction[0]), std::as_bytes(direction[1]),
               std::as_bytes(direction[2]), std::as_bytes(direction[3])},
              {std::as_bytes(workspace)}, workspace);
    context_.Validate([&] {
      for (std::size_t j = 0; j < direction.size(); ++j) {
        ArrayRequire(direction[j].size() == energies_[j].size(),
                     ArrayErrorCode::kShape);
      }
      CheckSharedEnergies(direction);
    });
    auto work = Bind(workspace);
    for (std::size_t j = 0; j < direction.size(); ++j) {
      MatchMP2OwnerEnergies(context_, direction[j]);
      std::ranges::copy(direction[j], work.aux[j].begin());
    }
    T energy{};
    ForEachTile(work, [&](std::size_t id, std::size_t i, const auto& inputs) {
      const auto g = dg.LocalTile(id), t = dt.LocalTile(id);
      const auto d = Numerator(g.View(), i, work.projection_aux);
      const auto view = tangent.WriteLocalTile(id);
      const std::array<std::span<const T>, 6> seeds{
          d.Storage(), t.View().Storage(), work.aux[0].subspan(i, 1),
          work.aux[1], work.aux[2],        work.aux[3]};
      std::array<T, 1> local{};
      MP2JvpInto<kE, T>({inputs[0], inputs[1]}, {seeds[0], seeds[1]}, local,
                        work.inner);
      MP2JvpInto<kR, T>(inputs, seeds, view.View().Storage(), work.inner);
      energy += local[0];
    });
    return T(kWeight) * context_.Sum(energy);
  }

  void VjpInto(T energy_seed, Input residual_seed, Output dg, Output dt,
               std::array<std::span<double>, 4> adjoints,
               std::span<T> workspace) const {
    Preflight(std::array{residual_seed}, std::array{dg, dt}, {},
              {std::as_bytes(adjoints[0]), std::as_bytes(adjoints[1]),
               std::as_bytes(adjoints[2]), std::as_bytes(adjoints[3]),
               std::as_bytes(workspace)},
              workspace);
    context_.Validate([&] {
      for (std::size_t j = 0; j < adjoints.size(); ++j) {
        ArrayRequire(adjoints[j].size() == energies_[j].size(),
                     ArrayErrorCode::kShape);
      }
      ArrayRequire((context_.Rank() == 0 || energy_seed == T{}) &&
                       std::isfinite(std::real(energy_seed)) &&
                       std::isfinite(std::imag(energy_seed)),
                   ArrayErrorCode::kNumeric);
    });
    if (context_.Size() > 1) {
      context_.Broadcast(std::span(&energy_seed, 1), 0);
    }
    energy_seed *= T(kWeight);
    auto work = Bind(workspace);
    auto small = workspace.subspan(energy_count_, energy_count_);
    std::ranges::fill(small, T{});
    ForEachTile(work, [&](std::size_t id, std::size_t i, const auto& inputs) {
      const auto g = dg.WriteLocalTile(id), t = dt.WriteLocalTile(id);
      const auto r = residual_seed.LocalTile(id);
      auto gv = kAntisymmetric ? work.projection_aux : g.View().Storage();
      auto tv = t.View().Storage();
      std::ranges::fill(gv, T{});
      std::ranges::fill(tv, T{});
      if (energy_seed != T{}) {
        MP2VjpInto<kE, T>({inputs[0], inputs[1]}, {&energy_seed, 1}, {gv, tv},
                          work.inner);
      }
      MP2VjpInto<kR, T>(inputs, r.View().Storage(),
                        {gv, tv, work.aux[0].subspan(i, 1), work.aux[1],
                         work.aux[2], work.aux[3]},
                        work.inner);
      if constexpr (kAntisymmetric) {
        const auto shape = g.View().shape();
        const NDArray<const T, 4> prepared(
            gv, {shape[0], shape[1], shape[2], shape[3]});
        const auto pullback = Numerator(prepared, i, g.View().Storage());
        (void)pullback;
      }
    });
    if (context_.Size() > 1) {
      context_.Sum(small);
    }
    for (std::size_t j = 0; j < adjoints.size(); ++j) {
      std::ranges::transform(work.aux[j], adjoints[j].begin(),
                             [](T value) { return std::real(value); });
    }
  }

 private:
  struct Work {
    std::array<std::span<T>, 4> energies, aux;
    std::span<T> projection, projection_aux, inner;
  };
  Work Bind(std::span<T> workspace) const {
    Work work;
    std::size_t first = 0;
    for (std::size_t j = 0; j < energies_.size(); ++j) {
      work.energies[j] = workspace.subspan(first, energies_[j].size());
      work.aux[j] =
          workspace.subspan(energy_count_ + first, energies_[j].size());
      std::ranges::copy(energies_[j], work.energies[j].begin());
      first += energies_[j].size();
    }
    const auto panel = kAntisymmetric ? tile_count_ : 0;
    work.projection = workspace.subspan(2 * first, panel);
    work.projection_aux = workspace.subspan(2 * first + panel, panel);
    work.inner = workspace.subspan(2 * first + 2 * panel, inner_count_);
    return work;
  }

  static void CheckSharedEnergies(const Fields& e) {
    if constexpr (kAntisymmetric) {
      ArrayRequire(
          std::ranges::equal(e[0], e[1]) && std::ranges::equal(e[2], e[3]),
          ArrayErrorCode::kLayout);
    }
  }

  static NDArray<const T, 4> Numerator(NDArray<const T, 4> source,
                                       std::size_t i, std::span<T> projection) {
    if constexpr (kAntisymmetric) {
      const auto shape = source.shape();
      const NDArray<T, 4> out(projection,
                              {shape[0], shape[1], shape[2], shape[3]});
      for (std::size_t j = 0; j < shape[1]; ++j) {
        for (std::size_t a = 0; a < shape[2]; ++a) {
          for (std::size_t b = 0; b < shape[3]; ++b) {
            out.At({0, j, a, b}) =
                i == j ? T{}
                       : source.At({0, j, a, b}) - source.At({0, j, b, a});
          }
        }
      }
      return out.AsConst().TransposeView({0, 2, 1, 3});
    } else {
      return source.TransposeView({0, 2, 1, 3});
    }
  }

  template <class F>
  void ForEachTile(Work work, F&& action) const {
    context_.Validate([&] {
      const auto& layout = g_.Descriptor();
      for (std::size_t local = 0; local < layout.LocalTileCount(); ++local) {
        const auto id = layout.LocalTileId(local), i = layout.TileOrigin(id)[0];
        const auto g = g_.LocalTile(id), t = t_.LocalTile(id);
        const auto view = Numerator(g.View(), i, work.projection);
        const auto axis = [](std::span<const T> values) {
          return NDArray<const T, 1>(values, {values.size()});
        };
        const std::array levels{axis(work.energies[0].subspan(i, 1)),
                                axis(work.energies[1]), axis(work.energies[2]),
                                axis(work.energies[3])};
        action(id, i,
               MP2KernelInputs<kR, T>{
                   view.AsDynamic(), t.View().AsDynamic(),
                   levels[0].AsDynamic(), levels[1].AsDynamic(),
                   levels[2].AsDynamic(), levels[3].AsDynamic()});
      }
    });
  }

  template <std::size_t read, std::size_t write>
  void Preflight(const std::array<Input, read>& reads,
                 const std::array<Output, write>& writes,
                 std::initializer_list<Bytes> read_buffers,
                 std::initializer_list<Bytes> write_buffers,
                 std::span<T> workspace) const {
    CheckMP2OwnerResponse(context_, std::array{g_, t_}, energies_,
                          std::as_bytes(std::span(this, 1)),
                          workspace.size() >= WorkspaceElements(), reads,
                          writes, read_buffers, write_buffers);
  }

  ExecutionContext& context_;
  Input g_, t_;
  Fields energies_;
  std::size_t energy_count_ = 0, tile_count_ = 0, inner_count_ = 0,
              workspace_count_ = 0;
};

// Gradient of the correlation energy with respect to the independent
// coefficients and orbital energies supplied by the fixed reference.
template <LapackScalar T>
class DistributedMP2GradientResult {
 public:
  const DistributedMP2Result<T>& Result() const& {
    return result_;
  }
  const DistributedMP2Result<T>& Result() const&& = delete;
  NDArray<const T, 2> CoefficientGradient() const& {
    const auto& scf = result_.Reference();
    return {coefficients_.Span(), {scf.Frame().dimension, scf.Report().rank}};
  }
  NDArray<const T, 2> CoefficientGradient() const&& = delete;
  std::span<const double> OrbitalEnergyGradient() const& {
    return energies_.Span();
  }
  std::span<const double> OrbitalEnergyGradient() const&& = delete;

 private:
  template <class>
  friend class RestrictedMP2Method;
  DistributedMP2GradientResult(DistributedMP2Result<T> result,
                               Buffer<T> coefficients, Buffer<double> energies)
      : result_(std::move(result)),
        coefficients_(std::move(coefficients)),
        energies_(std::move(energies)) {}

  DistributedMP2Result<T> result_;
  Buffer<T> coefficients_;
  Buffer<double> energies_;
};

template <LapackScalar T>
struct RestrictedMP2PullbackMemory {
  explicit RestrictedMP2PullbackMemory(
      const typename AO2MOGtoOutcoreWorkspace<T>::Layout& layout) {
    const auto n = layout.n, no = layout.shape[0], nv = layout.shape[1];
    const auto columns = ArraySizeAdd(no, nv);
    const auto rows = layout.relay.shape[0], width = layout.options.ao_panel;
    coefficients = ArrayMultiply(2, ArrayMultiply(n, columns));
    orbital = ArraySizeAdd(ArrayMultiply(2, columns), 1);
    quarter = AO2MOSymmetricKetVjpWorkspace<T>(n, no, nv).elements;
    source = ArrayMultiply(width, layout.pairs);
    std::size_t tile_count = 0;
    if (layout.local_rows) {
      owner_tile = ArrayMultiply(rows, nv);
      tile_half = ArrayMultiply(nv, layout.pairs);
      const auto inputs =
          ArraySizeAdd(ArrayMultiply(2, owner_tile), ArraySizeAdd(columns, 1));
      tile_count =
          ArraySizeAdd(ArraySizeAdd(ArrayMultiply(3, owner_tile), tile_half),
                       MP2VjpPackedElements(inputs, owner_tile, owner_tile));
    }
    // The MO-tile work is dead before reverse AO windows start arriving.
    stage = std::max(tile_count, ArrayMultiply(rows, width));
  }
  std::size_t Bytes() const {
    const auto elements = ArraySizeAdd(ArraySizeAdd(coefficients, orbital),
                                       ArraySizeAdd(stage, quarter));
    return ArraySizeAdd(ArrayMultiply(elements, sizeof(T)),
                        ArrayMultiply(source, sizeof(double)));
  }
  std::size_t coefficients, orbital, stage, quarter, source;
  std::size_t owner_tile = 0, tile_half = 0;
};

template <LapackScalar T, class Execute, class Relay>
static void RestrictedMP2CorrelationPullback(
    ExecutionContext& context, Execute&& execute, Relay&& relay,
    AO2MOGtoOutcoreWorkspace<T>& transform,
    const AO2MORequest<T, T, T, T>& request, std::span<const double> eps,
    double scale, const EinsumExecutionPolicy& execution, Allocator allocator,
    std::size_t byte_limit, NDArray<T, 2> coefficient_gradient,
    std::span<double> energy_gradient) {
  const auto& occupied = std::get<0>(request.coefficients);
  const auto& virtuals = std::get<1>(request.coefficients);
  const auto n = occupied.frame.dimension;
  const auto no = occupied.columns.size(), nv = virtuals.columns.size();
  const auto& layout = transform.Memory();
  constexpr auto energy_kernel = MP2Kernel::kRestrictedOwnerEnergy;
  constexpr auto residual_kernel = MP2Kernel::kRestrictedOwnerResidual;
  Buffer<T> coefficients, orbital, stage, quarter;
  Buffer<double> source;
  std::size_t owner_tile = 0, tile_half = 0;
  context.Validate([&] {
    ArrayRequire(layout.options.row_tile == nv && layout.local_rows % nv == 0,
                 ArrayErrorCode::kLayout);
    const RestrictedMP2PullbackMemory<T> memory(layout);
    ArrayRequire(memory.Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
    owner_tile = memory.owner_tile;
    tile_half = memory.tile_half;
    coefficients = GtoAllocate<T>(allocator, memory.coefficients);
    orbital = GtoAllocate<T>(allocator, memory.orbital);
    stage = GtoAllocate<T>(allocator, memory.stage);
    quarter = GtoAllocate<T>(allocator, memory.quarter);
    source = GtoAllocate<double>(allocator, memory.source);
  });
  auto cs = coefficients.Span();
  const NDArray<T, 2> o(cs.first(n * no), {n, no}),
      v(cs.subspan(n * no, n * nv), {n, nv}),
      bar_o(cs.subspan(n * (no + nv), n * no), {n, no}),
      bar_v(cs.last(n * nv), {n, nv});
  auto es = orbital.Span();
  auto eo = es.first(no), ev = es.subspan(no, nv);
  auto bar_e = es.subspan(no + nv, no + nv);
  auto bar_owner = es.last(1);
  std::ranges::fill(bar_e, T{});
  FillInto(bar_o, T{});
  FillInto(bar_v, T{});
  context.Validate([&] {
    occupied.PackInto(o);
    virtuals.PackInto(v);
    for (std::size_t i = 0; i < no; ++i) {
      eo[i] = eps[occupied.columns[i]];
    }
    for (std::size_t a = 0; a < nv; ++a) {
      ev[a] = eps[virtuals.columns[a]];
    }
  });
  const auto values = stage.Span();
  const auto ket_pullback = [&](std::size_t i, NDArray<const T, 4> g,
                                NDArray<const T, 4> t, NDArray<T, 2> tile) {
    auto gbar = values.first(owner_tile);
    auto tbar = values.subspan(owner_tile, owner_tile);
    auto z = values.subspan(2 * owner_tile, owner_tile);
    auto halfbar = values.subspan(3 * owner_tile, tile_half);
    auto inner = values.subspan(3 * owner_tile + tile_half);
    const NDArray<const T, 1> e_o(eo, {no}), e_v(ev, {nv}),
        e_i(eo.subspan(i, 1), {1});
    const std::array<T, 1> seed{T{1}};
    std::ranges::fill(gbar, T{});
    std::ranges::fill(tbar, T{});
    MP2VjpInto<energy_kernel, T>({g.AsDynamic(), t.AsDynamic()}, seed,
                                 {gbar, tbar}, inner);
    const NDArray<const T, 3> et(tbar, {nv, no, nv});
    const NDArray<T, 3> lambda(z, {no, nv, nv});
    for (std::size_t j = 0; j < no; ++j) {
      for (std::size_t a = 0; a < nv; ++a) {
        for (std::size_t b = 0; b < nv; ++b) {
          const double gap = std::real(ev[a] + ev[b] - eo[i] - eo[j]);
          lambda.At({j, a, b}) = -et.At({a, j, b}) / gap;
        }
      }
    }
    bar_owner[0] = T{};
    MP2VjpInto<residual_kernel, T>(
        {g.AsDynamic(), t.AsDynamic(), e_o.AsDynamic(), e_v.AsDynamic(),
         e_i.AsDynamic()},
        z, {gbar, tbar, bar_e.first(no), bar_e.last(nv), bar_owner}, inner);
    bar_e[i] += bar_owner[0];
    for (auto& x : gbar) {
      x *= scale;
    }
    // The last consumer replaces the primal tile with its packed adjoint.
    std::ranges::fill(halfbar, T{});
    AO2MOSymmetricKetVjpInto(tile.AsConst(), o.AsConst(), v.AsConst(),
                             NDArray<const T, 3>(gbar, {nv, no, nv}),
                             NDArray<T, 2>(halfbar, {nv, layout.pairs}), bar_o,
                             bar_v, quarter.Span(), execution);
    CopyInto(NDArray<const T, 2>(halfbar, {nv, layout.pairs}), tile);
  };
  execute(ket_pullback);
  const auto rows = layout.relay.shape[0];
  const auto report =
      relay([&](std::size_t first, NDArray<const T, 2> weights) {
        const auto count = weights.shape()[1];
        const NDArray<double, 2> ao(source.Span(), {count, layout.pairs});
        transform.ReadCoulombPairsInto(first, ao);
        CopyInto(weights.TransposeView({1, 0}),
                 NDArray<T, 2>(values, {count, rows}));
        AO2MOSymmetricKetVjpInto(ao.AsConst(), o.AsConst(), v.AsConst(),
                                 NDArray<const T, 3>(values, {count, no, nv}),
                                 NDArray<double, 2>{}, bar_o, bar_v,
                                 quarter.Span(), execution);
      });
  context.Require(report.complete, ArrayErrorCode::kLayout);
  if (context.Size() > 1) {
    context.Sum(cs.last(n * (no + nv)));
    context.Sum(bar_e);
  }
  context.Validate([&] {
    for (auto x : cs.last(n * (no + nv))) {
      ArrayRequire(std::isfinite(std::abs(x)), ArrayErrorCode::kNumeric);
    }
    for (auto x : bar_e) {
      ArrayRequire(std::isfinite(std::abs(x)), ArrayErrorCode::kNumeric);
    }
    const auto scatter = [&](auto columns, auto bar, auto de) {
      for (std::size_t j = 0; j < columns.size(); ++j) {
        energy_gradient[columns[j]] = std::real(de[j]);
        for (std::size_t i = 0; i < n; ++i) {
          coefficient_gradient.At({i, columns[j]}) = bar.At({i, j});
        }
      }
    };
    scatter(occupied.columns, bar_o, bar_e.first(no));
    scatter(virtuals.columns, bar_v, bar_e.last(nv));
  });
}

template <class Reference>
DistributedMP2GradientResult<typename RestrictedMP2Method<Reference>::T>
RestrictedMP2Method<Reference>::RunWithCorrelationGradient(
    ExecutionContext& context) const {
  return RunCorrelationGradient(context, nullptr);
}

#if defined(AUTOQC_USE_HDF5)
template <class Reference>
DistributedMP2GradientResult<typename RestrictedMP2Method<Reference>::T>
RestrictedMP2Method<Reference>::RunWithCorrelationGradient(
    ScratchSession& scratch) const {
  return RunCorrelationGradient(scratch.Context(), &scratch);
}
#endif

template <class Reference>
DistributedMP2GradientResult<typename RestrictedMP2Method<Reference>::T>
RestrictedMP2Method<Reference>::RunCorrelationGradient(
    ExecutionContext& context, ScratchSession* scratch) const {
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto n = scf.Frame().dimension, rank = scf.Report().rank;
  Buffer<T> coefficients;
  Buffer<double> energies;
  const auto prepare = [&] {
    context.Validate([&] {
      const auto owner = molecule.ResourceOwner();
      const auto process = AcquireDefaultResources();
      const auto used = process->Limit() - process->AvailableBytes();
      const auto room =
          context.MemoryLimit() - std::min(context.MemoryLimit(), used);
      const auto count = ArrayMultiply(n, rank);
      const auto bytes = ArraySizeAdd(ArrayMultiply(count, sizeof(T)),
                                      ArrayMultiply(rank, sizeof(double)));
      ArrayRequire(owner && bytes <= std::min(owner->AvailableBytes(), room),
                   ArrayErrorCode::kWorkspace);
      coefficients = GtoAllocate<T>(molecule.GetAllocator(), count);
      energies = GtoAllocate<double>(molecule.GetAllocator(), rank);
      std::ranges::fill(coefficients.Span(), T{});
      std::ranges::fill(energies.Span(), 0.);
    });
  };
  const auto pullback = [&](auto&&... args) {
    RestrictedMP2CorrelationPullback(
        context, std::forward<decltype(args)>(args)...,
        NDArray<T, 2>(coefficients.Span(), {n, rank}), energies.Span());
  };
  const auto bytes = [](const auto& layout) {
    return RestrictedMP2PullbackMemory<T>(layout).Bytes();
  };
  auto differentiate = std::tuple{prepare, bytes, pullback};
  auto result = RunDistributed(context, scratch, &differentiate);
  result.report_.controlled_peak_upper_bound_bytes =
      ArraySizeAdd(result.report_.controlled_peak_upper_bound_bytes,
                   ArraySizeAdd(coefficients.Bytes(), energies.Bytes()));
  return {std::move(result), std::move(coefficients), std::move(energies)};
}

template <class W, LapackScalar T>
class DistributedSpinMP2GradientResult {
  static constexpr auto kChannels =
      std::same_as<W, UhfWaveFunction> ? 2UZ : 1UZ;

 public:
  const DistributedSpinMP2Result<W, T>& Result() const& {
    return result_;
  }
  const DistributedSpinMP2Result<W, T>& Result() const&& = delete;
  NDArray<const T, 2> CoefficientGradient(std::size_t spin = 0) const& {
    ArrayRequire(spin < kChannels, ArrayErrorCode::kBounds);
    const auto& scf = result_.Reference();
    const auto n = scf.Frame().dimension, rank = scf.Report().rank;
    const auto block = ArrayMultiply(n, rank);
    return {coefficients_.Span().subspan(spin * block, block), {n, rank}};
  }
  NDArray<const T, 2> CoefficientGradient(std::size_t = 0) const&& = delete;
  NDArray<const T, 2> FockGradient(std::size_t spin) const&
    requires std::same_as<W, RohfWaveFunction>
  {
    ArrayRequire(spin < 2, ArrayErrorCode::kBounds);
    const auto& scf = result_.Reference();
    const auto n = scf.Frame().dimension;
    const auto block = ArrayMultiply(n, n);
    const auto start = ArrayMultiply(n, scf.Report().rank);
    return {coefficients_.Span().subspan(start + spin * block, block), {n, n}};
  }
  NDArray<const T, 2> FockGradient(std::size_t) const&& = delete;
  std::span<const double> OrbitalEnergyGradient(std::size_t spin = 0) const&
    requires(!std::same_as<W, RohfWaveFunction>)
  {
    ArrayRequire(spin < kChannels, ArrayErrorCode::kBounds);
    const auto rank = result_.Reference().Report().rank;
    return energies_.Span().subspan(spin * rank, rank);
  }
  std::span<const double> OrbitalEnergyGradient(std::size_t = 0) const&& =
      delete;

 private:
  template <class>
  friend class SpinMP2Method;

  DistributedSpinMP2GradientResult(DistributedSpinMP2Result<W, T> result,
                                   Buffer<T> coefficients,
                                   Buffer<double> energies)
      : result_(std::move(result)),
        coefficients_(std::move(coefficients)),
        energies_(std::move(energies)) {}

  DistributedSpinMP2Result<W, T> result_;
  Buffer<T> coefficients_;
  Buffer<double> energies_;
};

template <LapackScalar T, std::size_t components>
struct SpinMP2Pullback {
  static constexpr auto kChannels = components == 2 ? 1UZ : 2UZ;
  using Transform = AO2MOGtoOutcoreWorkspace<T, components>;
  using Layout = typename Transform::Layout;
  struct Memory {
    std::size_t coefficients, energies, stage, quarter, ao;
    std::size_t mo = 0, half = 0;

    explicit Memory(const Layout& m) {
      const auto [ni, na, nj, nb] = m.shape;
      const auto fields =
          ArraySizeAdd(ArraySizeAdd(ni, na), ArraySizeAdd(nj, nb));
      coefficients = ArrayProduct(std::array{components, fields, m.n});
      energies = fields;
      quarter =
          std::max(AO2MOSymmetricKetVjpWorkspace<T>(m.n, ni, na).elements,
                   AO2MOSymmetricKetVjpWorkspace<T>(m.n, nj, nb).elements);
      ao = ArrayMultiply(m.options.ao_panel, m.pairs);
      stage = ArrayMultiply(m.options.ao_panel, m.relay.shape[0]);
      if (m.local_rows) {
        mo = ArrayProduct(std::array{na, nj, nb});
        half = ArrayMultiply(na, m.pairs);
        const auto inputs =
            ArraySizeAdd(ArrayMultiply(2, mo), ArraySizeAdd(1, fields - ni));
        const auto blocks = ArraySizeAdd(ArrayMultiply(4, mo), half);
        stage = std::max(
            stage, ArraySizeAdd(blocks, MP2VjpPackedElements(inputs, mo, mo)));
      }
    }
    std::size_t Bytes() const {
      return ArraySizeAdd(
          ArrayMultiply(ArraySizeAdd(ArrayMultiply(2, ArraySizeAdd(coefficients,
                                                                   energies)),
                                     ArraySizeAdd(stage, quarter)),
                        sizeof(T)),
          ArrayMultiply(ao, sizeof(double)));
    }
  };

  static std::size_t WorkspaceBytes(const Layout& m) {
    return Memory(m).Bytes();
  }

  template <class Forward, class Relay>
  void Pullback(
      ExecutionContext& context, Transform& transform,
      const std::array<AO2MORequest<T, T, T, T>, components>& requests,
      std::size_t block, const std::array<NDArray<const T, 1>, kChannels>& eo,
      const std::array<NDArray<const T, 1>, kChannels>& ev, double scale,
      const EinsumExecutionPolicy& execution, Allocator allocator,
      std::size_t room, Forward&& forward, Relay&& relay) const {
    const auto& layout = transform.Memory();
    const auto [ni, na, nj, nb] = layout.shape;
    const auto n = layout.n;
    const auto left = block == 2 ? 1UZ : 0UZ, right = block ? 1UZ : 0UZ;
    const bool opposite = block == 1;
    const Memory memory(layout);
    Buffer<T> c_values, e_values, stage, quarter;
    Buffer<double> source;
    using Matrices = std::array<NDArray<T, 2>, 4>;
    std::array<Matrices, components> c, c_bar;
    std::array<std::span<T>, 4> e, e_bar;
    const std::array orbital{eo[left], ev[left], eo[right], ev[right]};
    const auto selections = [&](std::size_t spin) {
      const auto& [oi, va, oj, vb] = requests[spin].coefficients;
      return std::array{oi, va, oj, vb};
    };
    context.Validate([&] {
      ArrayRequire(memory.Bytes() <= room && layout.options.row_tile == na,
                   ArrayErrorCode::kWorkspace);
      c_values =
          GtoAllocate<T>(allocator, ArrayMultiply(2, memory.coefficients));
      e_values = GtoAllocate<T>(allocator, ArrayMultiply(2, memory.energies));
      stage = GtoAllocate<T>(allocator, memory.stage);
      quarter = GtoAllocate<T>(allocator, memory.quarter);
      source = GtoAllocate<double>(allocator, memory.ao);
      std::ranges::fill(c_values.Span().last(memory.coefficients), T{});
      std::ranges::fill(e_values.Span().last(memory.energies), T{});
      std::size_t c_offset = 0;
      for (std::size_t spin = 0; spin < components; ++spin) {
        const auto selected = selections(spin);
        for (std::size_t axis = 0; axis < selected.size(); ++axis) {
          const auto count = selected[axis].columns.size();
          const auto panel = ArrayMultiply(n, count);
          c[spin][axis] = NDArray<T, 2>(
              c_values.Span().subspan(c_offset, panel), {n, count});
          c_bar[spin][axis] = NDArray<T, 2>(
              c_values.Span().subspan(memory.coefficients + c_offset, panel),
              {n, count});
          selected[axis].PackInto(c[spin][axis]);
          c_offset += panel;
        }
      }
      std::size_t e_offset = 0;
      for (std::size_t axis = 0; axis < orbital.size(); ++axis) {
        const auto count = orbital[axis].Size();
        e[axis] = e_values.Span().subspan(e_offset, count);
        e_bar[axis] =
            e_values.Span().subspan(memory.energies + e_offset, count);
        std::ranges::copy(orbital[axis].Storage(), e[axis].begin());
        e_offset += count;
      }
    });
    const auto values = stage.Span();
    const auto differentiate = [&](std::size_t i, NDArray<const T, 3> raw,
                                   NDArray<const T, 4> amplitudes,
                                   NDArray<T, 2> primal_half) {
      constexpr auto energy = MP2Kernel::kOppositeSpinEnergy;
      constexpr auto residual = MP2Kernel::kOppositeSpinResidual;
      const auto m = memory.mo;
      const NDArray<T, 4> v(values.first(m), {1, na, nj, nb});
      auto gbar = values.subspan(m, m), tbar = values.subspan(2 * m, m),
           seed = values.subspan(3 * m, m);
      auto hbar = values.subspan(4 * m, memory.half);
      auto inner = values.subspan(4 * m + memory.half);
      const auto forbidden = [&](std::size_t j, std::size_t a, std::size_t b) {
        return !opposite && (i == j || a == b);
      };
      for (std::size_t a = 0; a < na; ++a) {
        for (std::size_t j = 0; j < nj; ++j) {
          for (std::size_t b = 0; b < nb; ++b) {
            v.At({0, a, j, b}) =
                forbidden(j, a, b)
                    ? T{}
                    : raw.At({a, j, b}) - (opposite ? T{} : raw.At({b, j, a}));
          }
        }
      }
      const auto integrals = v.AsConst();
      const std::array<T, 1> weight{T(opposite ? 1. : .25)};
      std::ranges::fill(gbar, T{});
      std::ranges::fill(tbar, T{});
      MP2VjpInto<energy, T>({integrals.AsDynamic(), amplitudes.AsDynamic()},
                            weight, {gbar, tbar}, inner);
      const NDArray<const T, 4> db(tbar, {1, nj, na, nb});
      const NDArray<T, 4> z(seed, {1, nj, na, nb});
      for (std::size_t j = 0; j < nj; ++j) {
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < nb; ++b) {
            const auto gap = std::real(e[1][a] + e[3][b] - e[0][i] - e[2][j]);
            z.At({0, j, a, b}) =
                forbidden(j, a, b) ? T{} : -db.At({0, j, a, b}) / gap;
          }
        }
      }
      const NDArray<const T, 1> el(e[0].subspan(i, 1), {1}), er(e[2], {nj}),
          vl(e[1], {na}), vr(e[3], {nb});
      MP2VjpInto<residual, T>(
          {integrals.AsDynamic(), amplitudes.AsDynamic(), el.AsDynamic(),
           er.AsDynamic(), vl.AsDynamic(), vr.AsDynamic()},
          seed,
          {gbar, tbar, e_bar[0].subspan(i, 1), e_bar[2], e_bar[1], e_bar[3]},
          inner);
      // v's storage is dead. Reuse it for the pullback through virtual
      // exchange.
      const NDArray<const T, 3> projected(gbar, {na, nj, nb});
      const NDArray<T, 3> raw_bar(v.Storage(), {na, nj, nb});
      for (std::size_t a = 0; a < na; ++a) {
        for (std::size_t j = 0; j < nj; ++j) {
          for (std::size_t b = 0; b < nb; ++b) {
            raw_bar.At({a, j, b}) =
                forbidden(j, a, b)
                    ? T{}
                    : scale * (projected.At({a, j, b}) -
                               (opposite ? T{} : projected.At({b, j, a})));
          }
        }
      }
      std::ranges::fill(hbar, T{});
      const NDArray<T, 2> half_bar(hbar, {na, layout.pairs});
      for (std::size_t spin = 0; spin < components; ++spin) {
        AO2MOSymmetricKetVjpInto(primal_half.AsConst(), c[spin][2].AsConst(),
                                 c[spin][3].AsConst(), raw_bar.AsConst(),
                                 half_bar, c_bar[spin][2], c_bar[spin][3],
                                 quarter.Span(), execution);
      }
      CopyInto(half_bar.AsConst(), primal_half);
    };
    forward(differentiate);
    const auto relayed =
        relay([&](std::size_t first, NDArray<const T, 2> weights) {
          const auto count = weights.shape()[1];
          const NDArray<double, 2> ao(source.Span(), {count, layout.pairs});
          transform.ReadCoulombPairsInto(first, ao);
          CopyInto(weights.TransposeView({1, 0}),
                   NDArray<T, 2>(values, {count, layout.relay.shape[0]}));
          const NDArray<const T, 3> seed(values, {count, ni, na});
          for (std::size_t spin = 0; spin < components; ++spin) {
            AO2MOSymmetricKetVjpInto(ao.AsConst(), c[spin][0].AsConst(),
                                     c[spin][1].AsConst(), seed,
                                     NDArray<double, 2>{}, c_bar[spin][0],
                                     c_bar[spin][1], quarter.Span(), execution);
          }
        });
    context.Require(relayed.complete, ArrayErrorCode::kLayout);
    if (context.Size() > 1) {
      context.Sum(c_values.Span().last(memory.coefficients));
      context.Sum(e_values.Span().last(memory.energies));
    }
    context.Validate([&] {
      const auto selected = selections(0);
      for (std::size_t axis = 0; axis < selected.size(); ++axis) {
        const auto channel = axis < 2 ? left : right;
        for (std::size_t j = 0; j < selected[axis].columns.size(); ++j) {
          const auto de = std::real(e_bar[axis][j]);
          ArrayRequire(std::isfinite(de), ArrayErrorCode::kNumeric);
          energy_gradient[channel][selected[axis].columns[j]] += de;
        }
      }
      for (std::size_t spin = 0; spin < components; ++spin) {
        const auto columns = selections(spin);
        for (std::size_t axis = 0; axis < columns.size(); ++axis) {
          const auto channel = axis < 2 ? left : right;
          for (std::size_t j = 0; j < columns[axis].columns.size(); ++j) {
            for (std::size_t row = 0; row < n; ++row) {
              const auto dc = c_bar[spin][axis].At({row, j});
              ArrayRequire(std::isfinite(std::abs(dc)),
                           ArrayErrorCode::kNumeric);
              coefficient_gradient[channel].At(
                  {spin * n + row, columns[axis].columns[j]}) += dc;
            }
          }
        }
      }
    });
  }

  std::array<NDArray<T, 2>, kChannels> coefficient_gradient;
  std::array<std::span<double>, kChannels> energy_gradient;
};

// At the stationary MP2 amplitudes, the denominator derivative is <t,dL t>.
// Each tile covers all j,a,b. Only the first occupied axis needs a relay.
template <LapackScalar T>
static void RohfMP2DoublesFockVjpInto(ExecutionContext& context,
                                      GlobalArrayView<const T, 4> amplitudes,
                                      const std::array<NDArray<T, 2>, 2>& fock,
                                      bool opposite, std::span<T> relay) {
  const auto& layout = amplitudes.Descriptor();
  const auto [ni, nj, na, nb] = layout.Shape();
  if (layout.TileCount() == 0 || (!opposite && (ni < 2 || na < 2))) {
    return;
  }
  const T weight = opposite ? T{1} : T{.25};
  const auto tile_count = ArrayProduct(std::array{nj, na, nb});
  const auto left = fock[0], right = fock[1];
  const std::array matrices{right, left, right};
  const std::array dims{nj, na, nb};
  const std::array strides{na * nb, nb, 1UZ};
  const std::array offsets{0UZ, ni, nj};
  for (std::size_t local = 0; local < layout.LocalTileCount(); ++local) {
    const auto tile = amplitudes.LocalTile(layout.LocalTileId(local));
    const auto t = tile.View().Storage();
    for (std::size_t axis = 0; axis < dims.size(); ++axis) {
      const auto b = matrices[axis];
      const auto dim = dims[axis], stride = strides[axis], off = offsets[axis];
      for (std::size_t x = 0; x < dim; ++x) {
        for (std::size_t y = 0; y < dim; ++y) {
          T value{};
          for (std::size_t prefix = 0; prefix < tile_count / (dim * stride);
               ++prefix) {
            const auto base = prefix * dim * stride;
            for (std::size_t i = 0; i < stride; ++i) {
              value += t[base + x * stride + i] *
                       ArrayConjugate(t[base + y * stride + i]);
            }
          }
          if (axis == 0) {
            b.At({y, x}) -= weight * value;
          } else {
            b.At({off + x, off + y}) += weight * value;
          }
        }
      }
    }
  }
  const auto accumulate = [&](std::size_t k, std::span<const T> panel) {
    for (std::size_t local = 0; local < layout.LocalTileCount(); ++local) {
      const auto i = layout.LocalTileId(local);
      const auto tile = amplitudes.LocalTile(i);
      const auto t = tile.View().Storage();
      T value{};
      for (std::size_t j = 0; j < tile_count; ++j) {
        value += t[j] * ArrayConjugate(panel[j]);
      }
      left.At({k, i}) -= weight * value;
    }
  };
  for (std::size_t k = 0; k < ni; ++k) {
    if (context.Size() == 1) {
      const auto tile = amplitudes.LocalTile(k);
      accumulate(k, tile.View().Storage());
    } else {
      auto panel = relay.first(tile_count);
      const auto owner = layout.Owner(k);
      if (context.Rank() == owner) {
        const auto tile = amplitudes.LocalTile(k);
        std::ranges::copy(tile.View().Storage(), panel.begin());
      }
      context.Broadcast(panel, owner);
      accumulate(k, panel);
    }
  }
}

template <class Reference>
DistributedSpinMP2GradientResult<typename SpinMP2Method<Reference>::W,
                                 typename SpinMP2Method<Reference>::T>
SpinMP2Method<Reference>::RunWithCorrelationGradient(
    ExecutionContext& context) const
  requires(std::same_as<W, UhfWaveFunction> ||
           std::same_as<W, GhfWaveFunction> ||
           std::same_as<W, RohfWaveFunction>)
{
  return RunCorrelationGradient(context, nullptr);
}

#if defined(AUTOQC_USE_HDF5)
template <class Reference>
DistributedSpinMP2GradientResult<typename SpinMP2Method<Reference>::W,
                                 typename SpinMP2Method<Reference>::T>
SpinMP2Method<Reference>::RunWithCorrelationGradient(
    ScratchSession& scratch) const
  requires(std::same_as<W, UhfWaveFunction> ||
           std::same_as<W, GhfWaveFunction> ||
           std::same_as<W, RohfWaveFunction>)
{
  return RunCorrelationGradient(scratch.Context(), &scratch);
}
#endif

template <class Reference>
DistributedSpinMP2GradientResult<typename SpinMP2Method<Reference>::W,
                                 typename SpinMP2Method<Reference>::T>
SpinMP2Method<Reference>::RunCorrelationGradient(ExecutionContext& context,
                                                 ScratchSession* scratch) const
  requires(std::same_as<W, UhfWaveFunction> ||
           std::same_as<W, GhfWaveFunction> ||
           std::same_as<W, RohfWaveFunction>)
{
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto n = scf.Frame().dimension, rank = scf.Report().rank;
  const auto process = AcquireDefaultResources();
  Buffer<T> coefficients;
  Buffer<double> energies;
  constexpr auto components = std::same_as<W, GhfWaveFunction> ? 2UZ : 1UZ;
  SpinMP2Pullback<T, components> differentiate;
  context.Validate([&] {
    reference_.Validate();
    const auto owner = molecule.ResourceOwner();
    const auto used = process->Limit() - process->AvailableBytes();
    const auto limit = context.MemoryLimit();
    const auto slice = ArrayMultiply(n, rank);
    const auto elements = ArrayMultiply(kChannels, slice);
    const auto levels = ArrayMultiply(kChannels, rank);
    const auto bytes = ArraySizeAdd(ArrayMultiply(elements, sizeof(T)),
                                    ArrayMultiply(levels, sizeof(double)));
    ArrayRequire(owner && bytes <= std::min(owner->AvailableBytes(),
                                            limit - std::min(limit, used)),
                 ArrayErrorCode::kWorkspace);
    coefficients = GtoAllocate<T>(molecule.GetAllocator(), elements);
    energies = GtoAllocate<double>(molecule.GetAllocator(), levels);
    std::ranges::fill(coefficients.Span(), T{});
    std::ranges::fill(energies.Span(), 0.);
    for (std::size_t spin = 0; spin < kChannels; ++spin) {
      differentiate.coefficient_gradient[spin] = NDArray<T, 2>(
          coefficients.Span().subspan(spin * slice, slice), {n, rank});
      differentiate.energy_gradient[spin] =
          energies.Span().subspan(spin * rank, rank);
    }
  });
  auto result = RunDistributed(context, scratch, &differentiate);
  result.report_.controlled_peak_upper_bound_bytes =
      ArraySizeAdd(result.report_.controlled_peak_upper_bound_bytes,
                   ArraySizeAdd(coefficients.Bytes(), energies.Bytes()));
  if constexpr (std::same_as<W, RohfWaveFunction>) {
    energies = {};
    const auto owner = molecule.ResourceOwner();
    const auto allocator = molecule.GetAllocator();
    const auto slice = ArrayMultiply(n, rank);
    const auto ao_square = ArrayMultiply(n, n);
    const auto active = rank - frozen_core_;
    const auto mo_square = ArrayMultiply(active, active);
    const auto matrix = ArrayMultiply(n, active);
    const auto resident = std::accumulate(
        result.blocks_.begin(), result.blocks_.end(),
        result.reference_data_.values.Bytes(),
        [](std::size_t bytes, const auto& block) {
          return ArraySizeAdd(
              bytes, ArraySizeAdd(block->LocalBytes(), block->MetadataBytes()));
        });
    auto schedule = [&](std::size_t block) {
      return result.blocks_[block]->Descriptor().Shape();
    };
    Buffer<T> output, work;
    Buffer<std::size_t> selected;
    std::size_t relay_count = 0;
    context.Validate([&] {
      if (context.Size() > 1) {
        for (std::size_t block = 0; block < result.blocks_.size(); ++block) {
          const auto [ni, nj, na, nb] = schedule(block);
          if (ni && nj && na && nb && (block == 1 || (ni >= 2 && na >= 2))) {
            relay_count =
                std::max(relay_count, ArrayProduct(std::array{nj, na, nb}));
          }
        }
      }
      const auto output_count =
          ArraySizeAdd(slice, ArrayMultiply(2, ao_square));
      const auto columns = ArrayMultiply(2, rank);
      const auto per_spin = ArraySizeAdd(ArrayMultiply(2, matrix), mo_square);
      const auto shared = std::max(relay_count, per_spin);
      const auto work_count = ArraySizeAdd(ArrayMultiply(2, mo_square), shared);
      const auto bytes = ArraySizeAdd(
          ArrayMultiply(ArraySizeAdd(output_count, work_count), sizeof(T)),
          ArrayMultiply(columns, sizeof(std::size_t)));
      const auto used = process->Limit() - process->AvailableBytes();
      const auto limit = context.MemoryLimit();
      ArrayRequire(bytes <= std::min(owner->AvailableBytes(),
                                     limit - std::min(limit, used)),
                   ArrayErrorCode::kWorkspace);
      output = GtoAllocate<T>(allocator, output_count);
      work = GtoAllocate<T>(allocator, work_count);
      selected = GtoAllocate<std::size_t>(allocator, columns);
      (void)SelectRohfMPColumns(scf.Occupations(0), scf.Occupations(1),
                                frozen_core_, selected.Span());
      std::ranges::fill(output.Span(), T{});
      std::ranges::fill(work.Span().first(2 * mo_square), T{});
    });
    const NDArray<T, 2> shared_bar(output.Span().first(slice), {n, rank});
    const std::array mo_bar{
        NDArray<T, 2>(work.Span().first(mo_square), {active, active}),
        NDArray<T, 2>(work.Span().subspan(mo_square, mo_square),
                      {active, active})};
    auto reusable = work.Span().subspan(2 * mo_square);
    for (std::size_t block = 0; block < result.blocks_.size(); ++block) {
      const auto left = block == 2 ? 1UZ : 0UZ, right = block ? 1UZ : 0UZ;
      RohfMP2DoublesFockVjpInto(context,
                                result.blocks_[block]->Handle().AsConst(),
                                {mo_bar[left], mo_bar[right]}, block == 1,
                                reusable.first(relay_count));
    }
    if (context.Size() > 1) {
      context.Sum(work.Span().first(2 * mo_square));
    }
    const EinsumExecutionPolicy execution{
        execution_.max_threads,
        execution_.mode == ExecutionMode::kSerial ? EinsumThreading::kSerial
        : execution_.mode == ExecutionMode::kInnerBlas ? EinsumThreading::kGemm
                                                       : EinsumThreading::kAuto,
        execution_.blas};
    context.Validate([&] {
      for (std::size_t spin = 0; spin < 2; ++spin) {
        const auto t = result.Singles(spin);
        const auto [no, nv] = std::pair{t.shape()[0], t.shape()[1]};
        const auto bar = mo_bar[spin];
        for (std::size_t i = 0; i < no; ++i) {
          for (std::size_t a = 0; a < nv; ++a) {
            const auto value = t.At({i, a});
            bar.At({i, no + a}) += ArrayConjugate(value);
            bar.At({no + a, i}) += value;
            for (std::size_t j = 0; j < no; ++j) {
              bar.At({j, i}) -= value * ArrayConjugate(t.At({j, a}));
            }
            for (std::size_t b = 0; b < nv; ++b) {
              bar.At({no + a, no + b}) += value * ArrayConjugate(t.At({i, b}));
            }
          }
        }
        auto& data = result.reference_data_;
        const NDArray<const T, 2> semi(
            data.memory.Bind(data.values.Span(), spin), {n, active});
        const NDArray<T, 2> temp(reusable.first(matrix), {n, active}),
            original(reusable.subspan(matrix, matrix), {n, active}),
            rotation(reusable.subspan(2 * matrix, mo_square), {active, active}),
            fock_bar(output.Span().subspan(slice + spin * ao_square, ao_square),
                     {n, n});
        const auto cbar = differentiate.coefficient_gradient[spin].SliceAxis(
            1, NDArraySlice::Range(0, active));
        MatmulInto(execution, scf.Fock(spin), semi, temp);
        MatmulInto(execution, temp.AsConst(), bar.AsConst(), cbar, {}, T{2},
                   T{1});
        MatmulInto(execution, semi, bar.AsConst(), temp);
        MatmulInto(execution, temp.AsConst(), semi.Adjoint(), fock_bar);

        // The energy is invariant under separate occupied/virtual rotations.
        // Hold the semicanonical rotation fixed and map the adjoint back to C.
        const auto columns = selected.Span().subspan(spin * rank, active);
        const auto c = scf.Coefficients();
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < active; ++j) {
            original.At({i, j}) = c.At({i, columns[j]});
          }
        }
        MatmulInto(execution, scf.Overlap(), semi, temp);
        MatmulInto(execution, original.Adjoint(), temp.AsConst(), rotation);
        MatmulInto(execution, cbar.AsConst(), rotation.Adjoint(), temp);
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < active; ++j) {
            shared_bar.At({i, columns[j]}) += temp.At({i, j});
          }
        }
      }
      for (const auto value : output.Span()) {
        ArrayRequire(std::isfinite(std::abs(value)), ArrayErrorCode::kNumeric);
      }
    });
    auto& peak = result.report_.controlled_peak_upper_bound_bytes;
    peak = std::max(
        peak, ArraySizeAdd(
                  resident,
                  ArraySizeAdd(coefficients.Bytes(),
                               ArraySizeAdd(output.Bytes(),
                                            ArraySizeAdd(work.Bytes(),
                                                         selected.Bytes())))));
    return {std::move(result), std::move(output), {}};
  }
  return {std::move(result), std::move(coefficients), std::move(energies)};
}

}  // namespace autoqc
#endif  // AUTOQC_MP_DISTRIBUTED_RESPONSE_HPP
