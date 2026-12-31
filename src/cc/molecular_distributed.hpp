#ifndef AUTOQC_CC_MOLECULAR_DISTRIBUTED_HPP
#define AUTOQC_CC_MOLECULAR_DISTRIBUTED_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "ao2mo/plan.hpp"
#include "ao2mo/storage.hpp"
#include "cc/cc.hpp"
#include "cc/checkpoint.hpp"
#include "cc/distributed_ccsd.hpp"
#include "cc/distributed_coupling.hpp"
#include "cc/iteration.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "mol/mole_io.hpp"
#include "scf/iteration.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/ga.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"
#include "wick/distributed.hpp"

namespace autoqc {

template <LapackScalar T>
static double GCCSDOrbitalDerivative(
    ExecutionContext& context, const auto& one, const auto& two,
    const typename DistributedCanonicalCCSDResult<T>::FieldAdjoints& gradients,
    std::size_t no, std::size_t width, std::size_t occupied,
    std::size_t virtual_orbital, T direction, std::span<T> panels) {
  const auto tile_size = ArrayProduct(std::array{width, width, width, width});
  using Key = std::array<std::size_t, 2>;
  std::array<std::optional<Key>, 4> keys;
  const auto read = [&]<std::size_t rank>(const auto& fields,
                                          std::array<std::size_t, rank> at,
                                          std::size_t lane) {
    std::size_t slot = 0;
    std::array<std::size_t, rank> tile{};
    for (std::size_t axis = 0; axis < rank; ++axis) {
      if (at[axis] >= no) {
        slot |= 1UZ << axis;
        at[axis] -= no;
      }
      tile[axis] = at[axis] / width;
      at[axis] %= width;
    }
    const auto view = fields[slot]->Handle();
    const auto& layout = view.Descriptor();
    const auto id = layout.TileId(tile);
    if (layout.IsLocal(id)) {
      const auto lease = view.LocalTile(id);
      const auto local = lease.View();
      return local.Read(local.Offset(at));
    }
    const auto shape = layout.TileShape(id);
    const auto storage = panels.subspan(lane * tile_size, ArrayProduct(shape));
    const Key key{(rank == 2 ? 0UZ : 4UZ) + slot, id};
    if (keys[lane] != key) {
      view.ReadTileInto(id, storage);
      keys[lane] = key;
    }
    const NDArray<const T, rank> remote(storage, shape);
    return remote.Read(remote.Offset(at));
  };
  const auto rotated = [&]<std::size_t rank>(const auto& fields,
                                             std::array<std::size_t, rank> at) {
    T tangent{};
    for (std::size_t axis = 0; axis < rank; ++axis) {
      const auto index = at[axis];
      if (index == occupied || index == virtual_orbital) {
        at[axis] = index == occupied ? virtual_orbital : occupied;
        const auto weight =
            index == occupied ? direction : -ArrayConjugate(direction);
        tangent += (axis < rank / 2 ? ArrayConjugate(weight) : weight) *
                   read(fields, at, axis);
        at[axis] = index;
      }
    }
    return tangent;
  };
  double result = 0;
  CollectivePhase(context, [&] {
    if (context.Rank() == 0) {
      result =
          2. * std::real(ArrayConjugate(direction) *
                         read(one, std::array{virtual_orbital, occupied}, 0));
    }
    for (std::size_t slot = 0; slot < gradients.size(); ++slot) {
      const auto mask = slot < 4 ? slot : slot - 4;
      std::visit(
          [&]<std::size_t rank>(GlobalArrayView<T, rank> view) {
            const auto& layout = view.Descriptor();
            for (std::size_t local = 0; local < layout.LocalTileCount();
                 ++local) {
              const auto id = layout.LocalTileId(local);
              const auto origin = layout.TileOrigin(id);
              const auto lease = view.LocalTile(id);
              const auto tile = lease.View();
              for (std::size_t p = 0; p < tile.Size(); ++p) {
                auto at = origin;
                auto offset = p;
                for (std::size_t axis = rank; axis-- > 0;) {
                  at[axis] += offset % tile.shape()[axis] +
                              ((mask >> axis & 1U) ? no : 0);
                  offset /= tile.shape()[axis];
                }
                T tangent;
                if constexpr (rank == 2) {
                  const auto [p, q] = at;
                  // Fock rotates at its external indices and through its
                  // density.
                  tangent =
                      rotated(one, at) +
                      ArrayConjugate(direction) *
                          read(two, std::array{p, virtual_orbital, q, occupied},
                               2) +
                      direction *
                          read(two, std::array{p, occupied, q, virtual_orbital},
                               3);
                } else {
                  tangent = rotated(two, at);
                }
                result += std::real(ArrayConjugate(tile.Read(p)) * tangent);
              }
            }
          },
          gradients[slot]);
    }
    ArrayRequire(std::isfinite(result), ArrayErrorCode::kNumeric);
  });
  const auto total = context.Sum(result);
  ArrayRequire(std::isfinite(total), ArrayErrorCode::kNumeric);
  return total;
}

template <bool restricted, LapackScalar T>
static double CCSDTrialFockInto(
    ExecutionContext& context,
    const std::array<std::optional<GlobalArray<T, 4>>, 16>& fields,
    std::size_t occupied, NDArray<const T, 2> rotation, NDArray<T, 2> fock,
    NDArray<T, 2> delta, NDArray<T, 2> response, double energy,
    EinsumExecutionPolicy execution) {
  // In trial coordinates, delta is P_occ - U† P_occ U. Frozen density cancels.
  context.Validate([&] {
    FillInto(delta, T{});
    for (std::size_t i = 0; i < occupied; ++i) {
      delta.At({i, i}) = 1;
    }
    const auto u = rotation.SliceAxis(0, NDArraySlice::Range(0, occupied));
    ArrayRequire(MatmulWorkspace(u.Adjoint(), u, delta) == 0,
                 ArrayErrorCode::kWorkspace);
    MatmulInto(execution, u.Adjoint(), u, delta, {}, T{-1}, T{1});
    FillInto(response, T{});
    for (std::size_t slot = 0; slot < fields.size(); ++slot) {
      const auto view = fields[slot]->Handle().AsConst();
      const auto& layout = view.Descriptor();
      std::array<std::size_t, 4> offset{};
      for (std::size_t axis = 0; axis < offset.size(); ++axis) {
        offset[axis] = slot & (1UZ << axis) ? occupied : 0;
      }
      for (std::size_t local = 0; local < layout.LocalTileCount(); ++local) {
        const auto id = layout.LocalTileId(local);
        const auto start = layout.TileOrigin(id);
        const auto lease = view.LocalTile(id);
        const auto tile = lease.View();
        const auto shape = tile.shape();
        for (std::size_t p = 0; p < shape[0]; ++p) {
          for (std::size_t r = 0; r < shape[1]; ++r) {
            for (std::size_t q = 0; q < shape[2]; ++q) {
              if constexpr (restricted) {
                const auto global_p = offset[0] + start[0] + p;
                const auto global_q = offset[1] + start[1] + r;
                const auto global_r = offset[2] + start[2] + q;
                T j{};
                for (std::size_t s = 0; s < shape[3]; ++s) {
                  const auto global_s = offset[3] + start[3] + s;
                  const auto g = tile.At({p, r, q, s});
                  j += g * delta.At({global_s, global_r});
                  response.At({global_p, global_s}) -=
                      g * delta.At({global_q, global_r});
                }
                response.At({global_p, global_q}) += T{2} * j;
              } else {
                T value{};
                for (std::size_t s = 0; s < shape[3]; ++s) {
                  value += tile.At({p, r, q, s}) *
                           delta.At({offset[3] + start[3] + s,
                                     offset[1] + start[1] + r});
                }
                response.At({offset[0] + start[0] + p,
                             offset[2] + start[2] + q}) += value;
              }
            }
          }
        }
      }
    }
  });
  context.Sum(response.Storage());
  context.Validate([&] {
    for (std::size_t p = 0; p < fock.shape()[0]; ++p) {
      for (std::size_t q = 0; q < fock.shape()[1]; ++q) {
        const auto potential = response.At({p, q});
        auto& f = fock.At({p, q});
        energy += (restricted ? 2. : 1.) *
                  std::real((f + T{.5} * potential) * delta.At({q, p}));
        f += potential;
        ArrayRequire(SolverFinite(f), ArrayErrorCode::kNumeric);
      }
    }
    ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
  });
  return energy;
}

template <class Reference>
CCSDMethod<Reference>::CollectiveResult CCSDMethod<Reference>::Run(
    ExecutionContext& context) const
  requires(std::same_as<W, RhfWaveFunction> || std::same_as<W, GhfWaveFunction>)
{
  if constexpr ((std::same_as<W, RhfWaveFunction> && std::same_as<T, double>) ||
                std::same_as<W, GhfWaveFunction>) {
    if (context.Size() > 1 && (std::same_as<W, RhfWaveFunction> ||
                               reference_.SCF().Molecule().View().coulomb)) {
      bool coarsened = false;
      try {
        return RunCollective(context, nullptr, nullptr, nullptr,
                             CCAmplitudeStorage::kAuto, &coarsened);
      } catch (const ArrayError& error) {
        if (!coarsened || error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
      }
    }
  }
  return RunCollective(context, nullptr);
}

template <class Reference>
std::pair<DistributedCanonicalCCSDResult<typename CCSDMethod<Reference>::T>,
          double>
CCSDMethod<Reference>::RunWithOrbitalDerivative(
    ExecutionContext& context, std::size_t occupied,
    std::size_t virtual_orbital, T direction,
    const LinearSolverOptions& solver) const
  requires std::same_as<W, GhfWaveFunction>
{
  OrbitalResponse orbital{solver, occupied, virtual_orbital, direction};
  auto result = RunCollective(context, nullptr, &orbital);
  return {std::move(result), orbital.derivative};
}

template <class Reference>
CCSDMethod<Reference>::CollectiveResult
CCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ExecutionContext& context, NDArray<T, 2> gradient,
    const LinearSolverOptions& solver) const
  requires(std::same_as<W, RhfWaveFunction> || std::same_as<W, GhfWaveFunction>)
{
  OrbitalResponse orbital{.solver = solver, .gradient = &gradient};
  return RunCollective(context, nullptr, &orbital);
}

template <class Reference>
CCSDMethod<Reference>::CollectiveResult
CCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ExecutionContext& context, std::span<const T> coordinates,
    NDArray<T, 2> gradient, const LinearSolverOptions& solver) const
  requires(std::same_as<W, RhfWaveFunction> || std::same_as<W, GhfWaveFunction>)
{
  OrbitalResponse orbital{
      .solver = solver, .gradient = &gradient, .coordinates = coordinates};
  return RunCollective(context, nullptr, &orbital);
}

#if defined(AUTOQC_USE_HDF5)
template <class Reference>
CCSDMethod<Reference>::CollectiveResult CCSDMethod<Reference>::Run(
    ExecutionContext& context, ScratchSession& scratch) const
  requires std::same_as<W, RhfWaveFunction>
{
  return RunCollective(context, &scratch);
}

template <class Reference>
struct CCSDMethod<Reference>::CollectiveCheckpoint {
  std::string_view name;
  std::uint64_t generation;
  ScratchSession* writer = nullptr;
  ScratchPath* saved_path = nullptr;
  bool streamed = false;
  std::string_view restart_path;
  std::uint64_t restart_generation = 0;
};

template <class Reference>
DistributedCanonicalCCSDResult<typename CCSDMethod<Reference>::T>
CCSDMethod<Reference>::Run(ScratchSession& scratch) const
  requires std::same_as<W, GhfWaveFunction>
{
  return RunCollective(scratch.Context(), &scratch);
}

template <class Reference>
std::pair<DistributedCanonicalCCSDResult<typename CCSDMethod<Reference>::T>,
          double>
CCSDMethod<Reference>::RunWithOrbitalDerivative(
    ScratchSession& scratch, std::size_t occupied, std::size_t virtual_orbital,
    T direction, const LinearSolverOptions& solver) const
  requires std::same_as<W, GhfWaveFunction>
{
  OrbitalResponse orbital{solver, occupied, virtual_orbital, direction};
  auto result = RunCollective(scratch.Context(), &scratch, &orbital);
  return {std::move(result), orbital.derivative};
}

template <class Reference>
CCSDMethod<Reference>::CollectiveResult
CCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ScratchSession& scratch, NDArray<T, 2> gradient,
    const LinearSolverOptions& solver) const
  requires(std::same_as<W, RhfWaveFunction> || std::same_as<W, GhfWaveFunction>)
{
  OrbitalResponse orbital{.solver = solver, .gradient = &gradient};
  return RunCollective(scratch.Context(), &scratch, &orbital);
}

template <class Reference>
CCSDMethod<Reference>::CollectiveResult
CCSDMethod<Reference>::RunWithOrbitalGradientInto(
    ScratchSession& scratch, std::span<const T> coordinates,
    NDArray<T, 2> gradient, const LinearSolverOptions& solver) const
  requires(std::same_as<W, RhfWaveFunction> || std::same_as<W, GhfWaveFunction>)
{
  OrbitalResponse orbital{
      .solver = solver, .gradient = &gradient, .coordinates = coordinates};
  return RunCollective(scratch.Context(), &scratch, &orbital);
}

template <class Reference>
std::pair<typename CCSDMethod<Reference>::CollectiveResult, ScratchPath>
CCSDMethod<Reference>::RunAndSaveCheckpoint(ScratchSession& session,
                                            std::string_view name,
                                            std::uint64_t generation,
                                            ScratchSession* scratch) const
  requires(std::same_as<W, GhfWaveFunction> || std::same_as<W, RhfWaveFunction>)
{
  ScratchPath path;
  CollectiveCheckpoint checkpoint{name, generation, &session, &path};
  auto result = RunCollective(session.Context(), scratch, nullptr, &checkpoint);
  return {std::move(result), path};
}

template <class Reference>
CCSDMethod<Reference>::CollectiveResult
CCSDMethod<Reference>::RunCollectiveFromCheckpoint(
    ExecutionContext& context, std::string_view path, std::uint64_t generation,
    ScratchSession* scratch) const
  requires(std::same_as<W, GhfWaveFunction> || std::same_as<W, RhfWaveFunction>)
{
  CollectiveCheckpoint checkpoint{path, generation};
  return RunCollective(context, scratch, nullptr, &checkpoint);
}

template <class Reference>
CCSDMethod<Reference>::CollectiveResult
CCSDMethod<Reference>::RunWithOrbitalGradientFromCheckpointInto(
    ExecutionContext& context, std::string_view path, NDArray<T, 2> gradient,
    std::uint64_t generation, const LinearSolverOptions& solver,
    ScratchSession* scratch) const
  requires(std::same_as<W, GhfWaveFunction> || std::same_as<W, RhfWaveFunction>)
{
  CollectiveCheckpoint checkpoint{path, generation};
  OrbitalResponse orbital{.solver = solver, .gradient = &gradient};
  return RunCollective(context, scratch, &orbital, &checkpoint);
}
#endif

template <class Reference>
template <class Result, bool differentiate, bool hessian>
struct CCSDMethod<Reference>::CollectiveRun {
  static constexpr bool kPSA = requires { typename Result::PSA; };
  static constexpr bool kRHF = std::same_as<W, RhfWaveFunction>;
  static constexpr bool kROHF = std::same_as<W, RohfWaveFunction>;
  static constexpr bool kRestricted = kRHF && !kPSA;
  static constexpr bool kUnrestricted = std::same_as<W, UhfWaveFunction>;
  static constexpr bool kCollinear = kUnrestricted || kPSA;
  static constexpr std::size_t kFockChannels = kUnrestricted || kROHF ? 2 : 1;
  static constexpr std::size_t kSpinComponents = kRestricted ? 1 : 2;
  static constexpr bool kHierarchy = !std::same_as<Result, CollectiveResult>;
  static_assert(!hessian ||
                (kHierarchy && (differentiate || kPSA) && !kRestricted));
  static_assert(!kPSA || ((kRHF || kROHF) && !differentiate));

  CollectiveRun(const CCSDMethod& source, ExecutionContext& execution_context,
                ScratchSession* session, OrbitalResponseFor<Result>* response,
                CollectiveCheckpoint* saved, CCAmplitudeStorage storage,
                bool* resized,
                const std::shared_ptr<const MoleOwner>& resources)
      : method(source),
        context(execution_context),
        scratch(session),
        orbital(response),
        checkpoint(saved),
        amplitude_storage(storage),
        coarsened(resized),
        owner(resources) {}

  const CCSDMethod& method;
  ExecutionContext& context;
  ScratchSession* scratch;
  OrbitalResponseFor<Result>* orbital;
  CollectiveCheckpoint* checkpoint;
  CCAmplitudeStorage amplitude_storage;
  bool* coarsened;
  const std::shared_ptr<const MoleOwner>& owner;
  const SCFResult<T>& scf = method.reference_.SCF();
  const Mole& molecule = scf.Molecule();
  BudgetAllocator<> phase{molecule.GetAllocator(),
                          owner->AvailableBytes(context.MemoryLimit())};
  const Allocator allocator = phase.GetAllocator();
  const EinsumExecutionPolicy execution = EinsumPolicyFor(method.execution_);
  CCSDOptions options = method.options_;
  const AOFrame frame =
      MakeAOFrame(molecule.View(), AoRepresentation::kSpherical);
  const std::size_t rank = scf.Report().rank;
  const std::size_t physical_rows = scf.Frame().dimension;
  const std::size_t rows = ArrayMultiply(kCollinear ? 2 : 1, physical_rows);
  const NDArray<const T, 2> coefficient = scf.Coefficients();
  const bool retain_state = orbital && orbital->coefficients;
  const Result* root_seed =
      orbital && (retain_state || hessian) ? orbital->seed : nullptr;
  const bool retain_left =
      retain_state || (kUnrestricted && orbital && !hessian);
  Buffer<std::size_t> columns, source_columns;
  Buffer<double> energies;
  Buffer<std::uint8_t> spin_labels;
  std::array<std::size_t, 2> spin_occupied{}, spin_virtuals{};
  std::array<std::size_t, 3> psa_domains{};
  std::size_t majority = 0;
  Buffer<std::size_t> psa_columns;
  Buffer<T> spin_coefficients;
  Buffer<T> gradient, chart_identity, rotation, shared_rotation,
      trial_coefficients;
  Buffer<T> rotation_direction, gradient_direction;
  [[maybe_unused]] Buffer<std::array<std::size_t, 2>> shared_modes;
  std::optional<SCFOrbitalChart> chart;
  std::uint64_t direction_identity = 14695981039346656037ULL;
  std::size_t no = 0, nv = 0;
  double scale = 0.;
  double reference_energy = scf.Report().energy;
  AO2MODataVersion revision{scf.Identity(), 1};
  NDArray<const T, 2> c;
#if defined(AUTOQC_USE_HDF5)
  std::array<std::uint64_t, 4> checkpoint_identity{};
#endif
  bool may_archive = false;
  std::size_t active = 0, width = 0;
  std::array<std::optional<GlobalArray<T, 2>>, 4> one;
  std::array<std::optional<GlobalArray<T, 4>>, 16> two;
  typename Result::Fields fields;
  Buffer<T> trial_fock;

  std::size_t Available() const {
    return std::min(phase.AvailableBytes(),
                    owner->AvailableBytes(context.MemoryLimit()));
  }

  std::size_t SharedOrbital(std::size_t index) const {
    const auto [d, o, v] = psa_domains;
    if (index < no) {
      return index < d + o ? index : index - d - o;
    }
    index -= no;
    return index < v ? d + o + index : d + index - v;
  }

  void EmbedShared(auto spatial, auto spin) const {
    for (std::size_t p = 0; p < spin.shape()[0]; ++p) {
      for (std::size_t q = 0; q < spin.shape()[1]; ++q) {
        spin.At({p, q}) = spin_labels.Span()[p] == spin_labels.Span()[q]
                              ? spatial.At({SharedOrbital(p), SharedOrbital(q)})
                              : T{};
      }
    }
  }

  void PrepareOrbitals() {
#if defined(AUTOQC_USE_HDF5)
    if constexpr (kHierarchy) {
      may_archive =
          scratch && (!checkpoint || checkpoint->streamed) &&
          (!orbital || orbital->gradient || kPSA) &&
          (context.NodeSize() == context.Size() || scratch->SharedPath());
    }
#endif
    context.Validate([&] {
      method.reference_.Validate();
      options.Validate();
      ArrayRequire(
          amplitude_storage == CCAmplitudeStorage::kAuto ||
              (amplitude_storage == CCAmplitudeStorage::kHdf5 && may_archive),
          ArrayErrorCode::kLayout);
      ArrayRequire(!orbital || !orbital->archive_right || may_archive,
                   ArrayErrorCode::kLayout);
      if constexpr (hessian) {
        ArrayRequire(orbital && orbital->coordinates && orbital->gradient,
                     ArrayErrorCode::kLayout);
      }
      if constexpr (kRestricted) {
        ArrayRequire(!orbital || orbital->gradient, ArrayErrorCode::kLayout);
      }
      if constexpr (kPSA) {
        ArrayRequire(
            !orbital || ((!orbital->coordinates || orbital->gradient) &&
                         (!retain_state || orbital->coordinates) &&
                         !orbital->beta_coefficients && !checkpoint),
            ArrayErrorCode::kLayout);
#if defined(AUTOQC_USE_HDF5)
        ArrayRequire(
            !orbital || !orbital->archive_target ||
                (may_archive && retain_state && !hessian &&
                 &orbital->archive_target->files->Context() == &context),
            ArrayErrorCode::kLayout);
#endif
      }
      ArrayRequire(!scratch || (scratch->Scope() == StorageScope::kRankLocal &&
                                &scratch->Context() == &context),
                   ArrayErrorCode::kLayout);
      if constexpr (kUnrestricted) {
        ArrayRequire(
            (!orbital || (orbital->gradient &&
                          bool(orbital->beta_coefficients) == retain_state)) &&
                scf.Channels() == 2 && scf.Frame() == frame,
            ArrayErrorCode::kLayout);
      } else {
        ArrayRequire(
            scf.Channels() == kFockChannels &&
                scf.Frame() ==
                    ((kRHF || kROHF)
                         ? frame
                         : MakeAOFrame(molecule.View(), frame.representation,
                                       AOFrameLayout::kSpinStacked)),
            ArrayErrorCode::kLayout);
      }
      ArrayRequire(execution.max_threads <= context.ThreadLimit(),
                   ArrayErrorCode::kThread);
      const auto threading = ThreadingFor(method.execution_)
                                 .ForCurrentTeam(method.execution_.blas,
                                                 method.execution_.max_threads);
      options.mixing.execution = {threading.blas_threads,
                                  method.execution_.blas};
      scale = method.reference_.HamiltonianModel().CoulombScale();
      ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
      BasisHash hash;
      for (const auto byte : revision.identity) {
        hash.Byte(byte);
      }
      hash.Word(std::bit_cast<std::uint64_t>(scf.Report().energy));
      if constexpr (kCollinear) {
        auto order =
            GtoAllocate<std::size_t>(allocator, ArrayMultiply(2, rank));
        if constexpr (kROHF) {
          psa_columns = GtoAllocate<std::size_t>(allocator, rank);
          std::tie(psa_domains, majority) =
              SelectPSACCSDColumns(scf.Occupations(0), scf.Occupations(1),
                                   method.frozen_core_, psa_columns.Span());
          const auto [d, o, v] = psa_domains;
          spin_occupied = {d + o, d};
          spin_virtuals = {v, o + v};
          const auto selected = psa_columns.Span().first(d + o + v);
          std::ranges::copy(selected, order.Span().begin());
          std::ranges::copy(selected, order.Span().begin() + rank);
        } else {
          for (std::size_t spin = 0; spin < 2; ++spin) {
            const auto selected = order.Span().subspan(spin * rank, rank);
            const auto channel = kRHF ? 0 : spin;
            std::tie(spin_occupied[spin], spin_virtuals[spin]) =
                SelectCorrelatedColumns(scf.Occupations(channel),
                                        method.frozen_core_, selected,
                                        kRHF ? 2 : 1);
          }
          if constexpr (kPSA) {
            psa_domains = {spin_occupied[0], 0, spin_virtuals[0]};
          }
        }
        if constexpr (kPSA) {
          hash.Word(majority);
          for (const auto count : psa_domains) {
            hash.Word(count);
          }
        }
        no = ArraySizeAdd(spin_occupied[0], spin_occupied[1]);
        nv = ArraySizeAdd(spin_virtuals[0], spin_virtuals[1]);
        const auto active = ArraySizeAdd(no, nv);
        columns = GtoAllocate<std::size_t>(allocator, active);
        energies = GtoAllocate<double>(allocator, active);
        spin_labels = GtoAllocate<std::uint8_t>(allocator, active);
        spin_coefficients =
            GtoAllocate<T>(allocator, ArrayMultiply(rows, active));
        const NDArray<T, 2> packed(spin_coefficients.Span(), {rows, active});
        FillInto(packed, T{});
        std::iota(columns.Span().begin(), columns.Span().end(), 0UZ);
        if (retain_state) {
          source_columns = GtoAllocate<std::size_t>(allocator, active);
        }
        std::size_t dest = 0;
        for (bool occupied : {true, false}) {
          for (std::size_t spin = 0; spin < 2; ++spin) {
            const auto channel = kPSA ? 0 : spin;
            const auto mo = scf.Coefficients(channel);
            const auto level = scf.Energies(channel);
            const auto first =
                spin * rank + (occupied ? 0 : spin_occupied[spin]);
            const auto count =
                occupied ? spin_occupied[spin] : spin_virtuals[spin];
            hash.Word(count);
            for (const auto column : order.Span().subspan(first, count)) {
              hash.Word(column);
              if (retain_state) {
                source_columns.Span()[dest] = column;
              }
              energies.Span()[dest] = level[column];
              spin_labels.Span()[dest] = as<std::uint8_t>(spin);
              for (std::size_t ao = 0; ao < physical_rows; ++ao) {
                packed.At({spin * physical_rows + ao, dest}) =
                    mo.At({ao, column});
              }
              ++dest;
            }
          }
        }
        c = packed.AsConst();
      } else {
        c = NDArray<const T, 2>(
            coefficient.Storage(), {rows, rank},
            {coefficient.strides()[0], coefficient.strides()[1]},
            coefficient.Origin(), coefficient.IsConjugated());
        columns = GtoAllocate<std::size_t>(allocator, rank);
        const auto sizes =
            SelectCorrelatedColumns(scf.Occupations(), method.frozen_core_,
                                    columns.Span(), kRestricted ? 2 : 1);
        no = sizes.first;
        nv = sizes.second;
      }
      if (orbital) {
        orbital->solver.Validate();
        if constexpr (kPSA) {
          ArrayRequire(
              SolverThreads(orbital->solver.execution) <= context.ThreadLimit(),
              ArrayErrorCode::kThread);
        }
        orbital->adjoint.output_valid = false;
        if (const auto* out = orbital->gradient) {
          const auto spatial = (no + nv) / 2;
          const auto shape =
              kPSA ? std::array{spatial, spatial} : std::array{no, nv};
          ArrayRequire(std::ranges::equal(out->shape(), shape),
                       ArrayErrorCode::kShape);
          ArrayRequire(out->IsNonOverlapping() && !out->Overlaps(coefficient) &&
                           !out->Overlaps(scf.Hcore()) &&
                           !out->Overlaps(scf.Fock()) &&
                           !out->Overlaps(scf.Overlap()) &&
                           !out->Overlaps(scf.Density()),
                       ArrayErrorCode::kAliasing);
          if constexpr (kUnrestricted || kROHF) {
            ArrayCheckOutput(*out, scf.Coefficients(1), scf.Fock(1),
                             scf.Density(1));
          }
          ArrayRequire(ArrayMultiply(out->Size(), sizeof(T)) <= Available(),
                       ArrayErrorCode::kWorkspace);
          gradient = GtoAllocate<T>(allocator, out->Size());
          if constexpr (kPSA) {
            const auto size = ArraySizeAdd(no, nv);
            shared_modes =
                GtoAllocate<std::array<std::size_t, 2>>(allocator, size);
            for (std::size_t p = 0; p < size; ++p) {
              shared_modes.Span()[p] = {spin_labels.Span()[p],
                                        SharedOrbital(p)};
            }
          }
          if constexpr (hessian) {
            const auto direction = orbital->direction;
            const auto count =
                kPSA ? orbital->coordinates->size() : out->Size();
            ArrayRequire(direction.size() == count, ArrayErrorCode::kShape);
            ArrayCheckOutput(
                *out, NDArray<const T, 1>(direction, {direction.size()}));
            for (const auto value : direction) {
              ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
              for (const auto word : GlobalArrayScalarWords(value)) {
                direction_identity =
                    (direction_identity ^ word) * 1099511628211ULL;
              }
            }
            ArrayRequire(ArrayMultiply(out->Size(), sizeof(T)) <= Available(),
                         ArrayErrorCode::kWorkspace);
            gradient_direction = GtoAllocate<T>(allocator, out->Size());
          }
        } else if constexpr (!kPSA) {
          ArrayRequire(orbital->occupied < no && orbital->virtual_orbital < nv,
                       ArrayErrorCode::kBounds);
          ArrayRequire(SolverFinite(orbital->value), ArrayErrorCode::kNumeric);
        }
      }
      const auto active = ArraySizeAdd(no, nv);
      if constexpr (!kCollinear) {
        energies = GtoAllocate<double>(allocator, active);
      }
      for (std::size_t a = 0; a < active; ++a) {
        const auto column = columns.Span()[a];
        if constexpr (kCollinear) {
          hash.Word(spin_labels.Span()[a]);
        } else {
          energies.Span()[a] = scf.Energies()[column];
        }
        hash.Word(column);
        hash.Word(std::bit_cast<std::uint64_t>(energies.Span()[a]));
        for (std::size_t i = 0; i < rows; ++i) {
          for (const auto word : GlobalArrayScalarWords(c.At({i, column}))) {
            hash.Word(word);
          }
        }
      }
      for (const auto word : GlobalArrayScalarWords(T(scale))) {
        hash.Word(word);
      }
      // The same physical Fock and numerical MO gauge define every field.
      for (std::size_t spin = 0; spin < kFockChannels; ++spin) {
        const auto fock = scf.Fock(spin);
        for (std::size_t i = 0; i < physical_rows; ++i) {
          for (std::size_t j = 0; j < physical_rows; ++j) {
            for (const auto word : GlobalArrayScalarWords(fock.At({i, j}))) {
              hash.Word(word);
            }
          }
        }
      }
      if (orbital && orbital->coordinates) {
        const auto x = *orbital->coordinates;
        const auto pairs = [&] {
          if constexpr (kPSA) {
            const auto [d, o, v] = psa_domains;
            return ArraySizeAdd(ArrayMultiply(d, o + v), ArrayMultiply(o, v));
          } else {
            return ArrayMultiply(no, nv);
          }
        }();
        ArrayRequire(x.size() == pairs, ArrayErrorCode::kShape);
        ArrayCheckOutput(*orbital->gradient,
                         NDArray<const T, 1>(x, {x.size()}));
        if constexpr (kUnrestricted) {
          for (std::size_t i = 0; i < no; ++i) {
            for (std::size_t a = 0; a < nv; ++a) {
              if (spin_labels.Span()[i] != spin_labels.Span()[no + a]) {
                const auto k = i * nv + a;
                ArrayRequire(x[k] == T{}, ArrayErrorCode::kLayout);
                if constexpr (hessian) {
                  ArrayRequire(orbital->direction[k] == T{},
                               ArrayErrorCode::kLayout);
                }
              }
            }
          }
        }
        for (const auto z : x) {
          ArrayRequire(SolverFinite(z), ArrayErrorCode::kNumeric);
          for (const auto word : GlobalArrayScalarWords(z)) {
            hash.Word(word);
          }
        }
        if (!x.empty()) {
          const auto square = ArrayMultiply(active, active);
          const auto rectangular = ArrayMultiply(rows, active);
          const auto chart_rank = kPSA ? active / 2 : active;
          const auto chart_square = ArrayMultiply(chart_rank, chart_rank);
          const auto elements =
              ArraySizeAdd(ArraySizeAdd(square, ArrayMultiply(2, rectangular)),
                           ArrayMultiply(kPSA ? 2 : 1, chart_square));
          ArrayRequire(ArrayMultiply(elements, sizeof(T)) <= Available(),
                       ArrayErrorCode::kWorkspace);
          chart_identity = GtoAllocate<T>(allocator, chart_square);
          rotation = GtoAllocate<T>(allocator, square);
          trial_coefficients = GtoAllocate<T>(allocator, rectangular);
          auto storage = GtoAllocate<T>(allocator, rectangular);
          if constexpr (kPSA) {
            shared_rotation = GtoAllocate<T>(allocator, chart_square);
          }
          {
            constexpr auto kChannels = kPSA ? 2UZ : 1UZ;
            auto occupations = GtoAllocate<double>(
                allocator, ArrayMultiply(kChannels, chart_rank));
            std::ranges::fill(occupations.Span(), 0.);
            for (std::size_t spin = 0; spin < kChannels; ++spin) {
              const auto occupied = kPSA ? spin_occupied[spin] : no;
              std::ranges::fill(
                  occupations.Span().subspan(spin * chart_rank, occupied), 1.);
            }
            chart.emplace(NDArray<const double, 2>(occupations.Span(),
                                                   {kChannels, chart_rank}),
                          allocator, std::span<const std::uint8_t>{},
                          Available());
          }
          const std::array chart_shape{chart_rank, chart_rank};
          const NDArray<T, 2> identity(chart_identity.Span(), chart_shape),
              chart_rotation(kPSA ? shared_rotation.Span() : rotation.Span(),
                             chart_shape),
              u(rotation.Span(), {active, active}),
              packed(storage.Span(), {rows, active}),
              trial(trial_coefficients.Span(), {rows, active});
          FillInto(identity, T{});
          for (std::size_t p = 0; p < chart_rank; ++p) {
            identity.At({p, p}) = 1;
          }
          chart->RotateInto(identity.AsConst(),
                            NDArray<const T, 1>(x, {x.size()}), chart_rotation);
          if constexpr (kPSA) {
            EmbedShared(chart_rotation.AsConst(), u);
          }
          for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t p = 0; p < active; ++p) {
              packed.At({i, p}) = c.At({i, columns.Span()[p]});
            }
          }
          MatmulInto(execution, packed.AsConst(), u.AsConst(), trial);
          c = trial.AsConst();
          std::iota(columns.Span().first(active).begin(),
                    columns.Span().first(active).end(), 0UZ);
        }
      }
      if (retain_state) {
        const auto& out = *orbital->coefficients;
        ArrayRequire(
            std::ranges::equal(out.shape(), std::array{physical_rows, rank}),
            ArrayErrorCode::kShape);
        ArrayCheckOutput(out, coefficient, *orbital->gradient);
        if constexpr (kUnrestricted) {
          const auto& beta = *orbital->beta_coefficients;
          ArrayRequire(std::ranges::equal(beta.shape(), out.shape()),
                       ArrayErrorCode::kShape);
          ArrayCheckOutput(out, scf.Coefficients(1));
          ArrayCheckOutput(beta, coefficient, scf.Coefficients(1), out,
                           *orbital->gradient);
        }
      }
      revision.identity = hash.Finish();
    });
    std::array<std::uint64_t, 16> identity{
        as<std::uint64_t>(method.backend_),
        method.frozen_core_,
        no,
        nv,
        scratch != nullptr,
        orbital != nullptr,
        orbital && orbital->gradient,
        checkpoint != nullptr,
        orbital && orbital->coordinates,
        std::to_underlying(amplitude_storage),
        retain_state,
        orbital && orbital->seed};
    EncodeMoleDigest(revision.identity, std::span(identity).last(4));
    context.MatchWords(identity);
    if constexpr (hessian) {
      context.MatchWords(
          std::array<std::uint64_t, 2>{0x43434856ULL, direction_identity});
    }
    if (orbital && orbital->coordinates) {
      context.MatchWords(std::array<std::uint64_t, 3>{
          retain_state, orbital->seed != nullptr,
          std::bit_cast<std::uint64_t>(orbital->max_root_step)});
    }
#if defined(AUTOQC_USE_HDF5)
    if (checkpoint) {
      context.MatchWords(std::array<std::uint64_t, 5>{
          checkpoint->writer != nullptr, checkpoint->generation,
          checkpoint->streamed, !checkpoint->restart_path.empty(),
          checkpoint->restart_generation});
      StorageMatchText(context, checkpoint->name);
      if (!checkpoint->restart_path.empty()) {
        StorageMatchText(context, checkpoint->restart_path);
      }
      context.Validate([&] {
        ArrayRequire(no && nv, ArrayErrorCode::kShape);
        ArrayRequire(!checkpoint->name.empty(), ArrayErrorCode::kLayout);
        ArrayRequire(!checkpoint->restart_path.empty() ||
                         !checkpoint->restart_generation,
                     ArrayErrorCode::kLayout);
        ArrayRequire(!checkpoint->streamed || !orbital || !orbital->coordinates,
                     ArrayErrorCode::kLayout);
        if constexpr (kPSA) {
          ArrayRequire(!checkpoint->streamed || may_archive,
                       ArrayErrorCode::kLayout);
        }
        if (checkpoint->writer) {
          CheckStorageName(checkpoint->name);
          ArrayRequire(
              checkpoint->generation && checkpoint->saved_path &&
                  &checkpoint->writer->Context() == &context &&
                  checkpoint->writer->Scope() != StorageScope::kRankLocal,
              ArrayErrorCode::kLayout);
        }
      });
      BasisHash hash;
      if constexpr (kPSA) {
        hash.Text(kROHF ? "autoqc-molecular-psa-rohf-checkpoint-v1"
                        : "autoqc-molecular-psa-rhf-checkpoint-v1");
      } else {
        hash.Text(kUnrestricted ? "autoqc-molecular-uccsdt-checkpoint-v1"
                  : kHierarchy  ? "autoqc-molecular-gccsdt-checkpoint-v1"
                  : kRestricted ? "autoqc-molecular-rccsd-checkpoint-v1"
                                : "autoqc-molecular-gccsd-checkpoint-v1");
      }
      for (const auto& digest : {molecule.View().state_hash, frame.identity}) {
        for (const auto byte : digest) {
          hash.Byte(byte);
        }
      }
      for (const auto word : std::span(identity).first(4)) {
        hash.Word(word);
      }
      for (const auto word : std::span(identity).last(4)) {
        hash.Word(word);
      }
      EncodeMoleDigest(hash.Finish(), checkpoint_identity);
    }
#endif
    if (!kPSA && orbital && !orbital->gradient) {
      context.MatchWords(std::array<std::uint64_t, 2>{
          orbital->occupied, orbital->virtual_orbital});
      context.MatchWords(GlobalArrayScalarWords(orbital->value));
    }
  }

  void Finish(Result& result, std::size_t external) const {
    result.report_.reference_energy = reference_energy;
    result.report_.frozen_core = method.frozen_core_;
    result.report_.occupied = no;
    result.report_.virtuals = nv;
    if constexpr (kCollinear) {
      for (std::size_t spin = 0; spin < 2; ++spin) {
        result.report_.spin_occupied[spin ^ majority] = spin_occupied[spin];
        result.report_.spin_virtuals[spin ^ majority] = spin_virtuals[spin];
      }
    }
    result.report_.external_payload_bytes = external;
    result.report_.controlled_peak_upper_bound_bytes = std::max(
        phase.Stats().peak_bytes,
        ArraySizeAdd(phase.Stats().live_bytes,
                     result.report_.controlled_peak_upper_bound_bytes));
    result.owner_ = owner;
  }

  void TransformIntegrals(std::size_t& external, std::size_t& resident_bytes,
                          std::size_t& spilled_bytes) {
    using Transform = AO2MOGtoOutcoreWorkspace<T, kSpinComponents>;
    std::array<typename Transform::Request, kSpinComponents> requests;
    for (std::size_t spin = 0; spin < requests.size(); ++spin) {
      const auto start = spin * frame.dimension;
      const AO2MOSelection<T> selection{
          frame, revision,
          c.SliceAxis(0, NDArraySlice::Range(start, start + frame.dimension)),
          columns.Span().first(active), spin};
      requests[spin] = GeneralAO2MO(selection, selection, selection, selection);
    }
    if (const auto* factors = molecule.View().coulomb;
        factors && factors->Rank()) {
      const auto spaces = [&]<std::size_t... i>(std::index_sequence<i...>) {
        return std::array{std::get<0>(requests[i].coefficients)...};
      }(std::make_index_sequence<kSpinComponents>{});
      BudgetAllocator workspace(allocator, Available());
      resident_bytes = ForEachFittedMOBlock<true>(
          molecule.View(), spaces, 0, factors->Rank(), workspace, execution,
          &context, [&](const auto& slabs, T beta) {
            for (auto slot = 0UZ; slot < two.size(); ++slot) {
              if (!two[slot]) {
                continue;
              }
              const auto view = two[slot]->Handle();
              ForLocalCCSDTiles(view, [&](auto id, auto tile) {
                ContractFittedCCTile<!kRestricted>(
                    slabs[0], slabs[0], {no, no}, slot,
                    view.Descriptor().TileOrigin(id), tile, workspace,
                    execution, T(scale), beta);
              });
            }
          });
    } else {
      std::optional<GtoPlan> plan;
      AO2MOGtoOutcoreOptions schedule;
      context.Validate([&] {
        auto source = GtoRequest(method.backend_, GtoOperator::kCoulomb,
                                 frame.representation);
        source.memory_mode = GtoMemoryMode::kAllowExternal;
        plan.emplace(source, molecule.View(), GtoSymmetry::kS1, allocator,
                     Available());
        const auto pairs = PairCount(frame.dimension, PairKind::kSymmetric);
        const auto ranks = as<std::size_t>(context.Size());
        schedule.ao_panel =
            std::min(128UZ, pairs / ranks + (pairs % ranks != 0));
        schedule.row_tile = ArrayMultiply(active, width);
        schedule.allow_spill = false;
        schedule.fixed_row_tile = true;
      });
      const auto sizes = [&](const Transform::Layout& layout) {
        if (!layout.local_rows) {
          return std::array<std::size_t, 3>{};
        }
        return std::array{
            ArrayMultiply(layout.local_rows, layout.pairs),
            kRestricted ? 0UZ
                        : ArrayProduct(std::array{
                              width, active, active,
                              std::min(active, layout.options.tile)}),
            kRestricted ? ArrayMultiply(width, width)
                        : ArrayProduct(std::array{width, width, width, width})};
      };
      const auto additional = [&](const Transform::Layout& layout) {
        const auto [half, panel, tile] = sizes(layout);
        return ArrayMultiply(ArraySizeAdd(schedule.allow_spill ? 0UZ : half,
                                          ArraySizeAdd(panel, tile)),
                             sizeof(T));
      };
      const auto limit = Available();
      if (scratch) {
        auto resident = schedule;
        for (;;) {
          bool fits = false;
          context.Validate([&] {
            const auto layout = Transform::Query(
                context, *plan, molecule.View(), requests, resident);
            fits = ArraySizeAdd(additional(layout),
                                ArraySizeAdd(layout.controlled_bytes,
                                             layout.external_bytes)) <= limit;
          });
          if (!context.MaxCount(!fits)) {
            schedule = resident;
            break;
          }
          if (resident.tile == width && resident.ao_panel == 1) {
            schedule.allow_spill = true;
            schedule.io_bytes = 64UZ * 1024;
            // A single contiguous dataset has no raw chunk payload.
            schedule.cache = {.chunk_bytes = 1, .metadata_bytes = 64UZ * 1024};
            break;
          }
          resident.tile = std::max(width, resident.tile / 2);
          resident.ao_panel = std::max(1UZ, resident.ao_panel / 2);
        }
      }
      const auto path_bytes = schedule.allow_spill ? sizeof(ScratchPath) : 0UZ;
      if (path_bytes) {
        context.Require(limit >= path_bytes, ArrayErrorCode::kWorkspace);
      }
      Transform transform(context, *plan, molecule.View(), requests, allocator,
                          limit - path_bytes, schedule, additional, 0,
                          execution);
      const auto& layout = transform.Memory();
      std::optional<decltype(owner->ReserveExternalBytes(0))> reservation;
      Buffer<T> half, panel, tile;
      context.Validate([&] {
        const auto counts = sizes(layout);
        external = layout.external_bytes;
        reservation.emplace(owner->ReserveExternalBytes(
            ArraySizeAdd(external, sizeof(Transform))));
        panel = GtoAllocate<T>(allocator, counts[1]);
        const auto room = Available();
        const auto minimum =
            ArraySizeAdd(path_bytes, ArrayMultiply(counts[2], sizeof(T)));
        ArrayRequire(room >= minimum, ArrayErrorCode::kWorkspace);
        const auto row_bytes = ArrayMultiply(layout.pairs, sizeof(T));
        const auto kept =
            std::min(layout.local_rows, (room - minimum) / row_bytes);
        ArrayRequire(schedule.allow_spill || kept == layout.local_rows,
                     ArrayErrorCode::kWorkspace);
        half = GtoAllocate<T>(allocator, ArrayMultiply(kept, layout.pairs));
        auto stage = counts[2];
        if constexpr (kRestricted) {
          // Reserve resident rows first, then fuse adjacent remote writes.
          const auto max = std::min(context.Policy().transfer_bytes,
                                    room - path_bytes - half.Bytes());
          stage = std::max(
              stage, std::min(ArrayMultiply(stage, stage), max / sizeof(T)));
        }
        tile = GtoAllocate<T>(allocator, stage);
        resident_bytes = half.Bytes();
        spilled_bytes = ArrayMultiply(layout.local_rows - kept, row_bytes);
      });
      const auto publish = [&](auto first, auto r, auto s, auto values) {
        if constexpr (kRestricted) {
          PublishSpatialCCSDMoTiles(two, {no, no}, {active, active}, width,
                                    first, r, s, values, T(scale), tile.Span());
        } else {
          PublishAntisymmetricAO2MOTiles(two, no, active, width, first, r, s,
                                         values, T(scale), panel.Span(),
                                         tile.Span());
        }
      };
#if defined(AUTOQC_USE_HDF5)
      if (schedule.allow_spill && context.MaxCount(spilled_bytes)) {
        const auto file =
            scratch->Register(kRestricted ? "rccsd_half" : "gccsd_half");
        const auto complete =
            transform.Execute(*scratch, file, 1, publish, nullptr, half.Span())
                .complete;
        context.Require(complete, ArrayErrorCode::kLayout);
        scratch->Remove(file);
      } else
#endif
      {
        context.Require(
            transform.ExecuteResident(1, publish, half.Span()).complete,
            ArrayErrorCode::kLayout);
      }
    }
  }

  Result Solve(const CCSDFieldLayout& field_layout, const auto& initialize,
               const auto& publish_fock) {
    const auto bind = [&](const auto& bindings, auto&& action) {
      const auto each = [&](auto&& apply) {
        for (auto i = 0UZ; i < bindings.size(); ++i) {
          if (field_layout.Needs(i)) {
            std::visit(apply, bindings[i]);
          }
        }
      };
      const auto close = [&] {
        each([](auto view) {
          if (view.IsBound() && view.Descriptor().RemoteAccessOpen()) {
            view.CloseRemoteAccess();
          }
        });
      };
      try {
        if (context.Size() > 1) {
          each([](auto view) { view.OpenRemoteAccess(); });
        }
        auto result = action(each);
        close();
        return result;
      } catch (...) {
        close();
        throw;
      }
    };
    [[maybe_unused]] const auto with_field_bars = [&](auto&& action) {
      std::array<std::optional<GlobalArray<T, 2>>, 4> fock_bars;
      std::array<std::optional<GlobalArray<T, 4>>, 16> integral_bars;
      typename Result::FieldAdjoints gradients;
      initialize.template operator()<2>(fock_bars, gradients, 0);
      initialize.template operator()<4>(integral_bars, gradients, 4);
      action(gradients);
    };
    [[maybe_unused]] const auto pull_orbital_gradient =
        [&](const auto& gradients) {
          Buffer<T> panels;
          context.Validate([&] {
            const auto count = ArrayProduct(std::array{
                orbital->gradient ? 1UZ : 4UZ, width, width, width, width});
            ArrayRequire(ArrayMultiply(count, sizeof(T)) <= Available(),
                         ArrayErrorCode::kWorkspace);
            panels = GtoAllocate<T>(allocator, count);
          });
          if (orbital->gradient) {
            DistributedMOOrbitalGradient<kRestricted, T>(
                context, one, two, gradients, width,
                NDArray<T, 2>(gradient.Span(), {no, nv}), panels.Span());
          } else if constexpr (!kRestricted) {
            orbital->derivative = GCCSDOrbitalDerivative<T>(
                context, one, two, gradients, no, width, orbital->occupied,
                no + orbital->virtual_orbital, orbital->value, panels.Span());
          }
        };
    [[maybe_unused]] const auto pull_in_frame =
        [&](const auto& f, const auto& v, const auto& gradients,
            NDArray<T, 2> out, std::span<T> panel, T reference_seed = T{1}) {
          if constexpr (kPSA) {
            DistributedMOOrbitalGradient<false, T, true>(
                context, f, v, gradients, width, out, panel, reference_seed,
                shared_modes.Span(), psa_domains);
          } else {
            DistributedMOOrbitalGradient<false, T>(
                context, f, v, gradients, width, out, panel, reference_seed);
          }
        };
    [[maybe_unused]] const auto finish_orbital_hessian =
        [&](auto& root, const auto& gradients, std::span<T> left, auto source,
            auto left_source, std::size_t released_cache = 0,
            const auto&... after_import) {
          Buffer<T> panels, response_gradient;
          const auto square = chart_identity.Size();
          const auto m = chart->Orbitals();
          const std::array chart_shape{m, m};
          const std::array dimensions{active, active};
          context.Validate([&] {
            const auto count =
                ArrayProduct(std::array{width, width, width, width});
            const auto elements =
                ArraySizeAdd(ArraySizeAdd(square, count), gradient.Size());
            ArrayRequire(ArrayMultiply(elements, sizeof(T)) <= Available(),
                         ArrayErrorCode::kWorkspace);
            rotation_direction = GtoAllocate<T>(allocator, square);
            panels = GtoAllocate<T>(allocator, count);
            response_gradient = GtoAllocate<T>(allocator, gradient.Size());
          });
          decltype(one) one_direction;
          decltype(two) two_direction;
          typename Result::Fields direction;
          initialize.template operator()<2>(one_direction, direction, 0);
          initialize.template operator()<4>(two_direction, direction, 4);
          {
            Buffer<T> work, generator, spin_generator;
            context.Validate([&] {
              const auto count = chart->RotateJvpWorkspaceElements(m);
              const auto full = kPSA ? ArrayMultiply(active, active) : 0UZ;
              const auto elements =
                  ArraySizeAdd(ArraySizeAdd(count, square), full);
              ArrayRequire(ArrayMultiply(elements, sizeof(T)) <= Available(),
                           ArrayErrorCode::kWorkspace);
              work = GtoAllocate<T>(allocator, count);
              generator = GtoAllocate<T>(allocator, square);
              const auto x = *orbital->coordinates;
              const NDArray<const T, 2> identity(chart_identity.Span(),
                                                 chart_shape),
                  u(kPSA ? shared_rotation.Span() : rotation.Span(),
                    chart_shape);
              const NDArray<T, 2> du(rotation_direction.Span(), chart_shape),
                  k(generator.Span(), chart_shape);
              chart->RotateJvpInto(identity, NDArray<const T, 1>(x, {x.size()}),
                                   orbital->direction, du, work.Span());
              ArrayRequire(MatmulWorkspace(u.Adjoint(), du.AsConst(), k) == 0,
                           ArrayErrorCode::kWorkspace);
              MatmulInto(execution, u.Adjoint(), du.AsConst(), k);
              if constexpr (kPSA) {
                spin_generator = GtoAllocate<T>(allocator, full);
                EmbedShared(k.AsConst(),
                            NDArray<T, 2>(spin_generator.Span(), dimensions));
              }
            });
            DistributedMOFieldsJvpInto<T>(
                context, one, two, one_direction, two_direction, no, width,
                NDArray<const T, 2>(
                    kPSA ? spin_generator.Span() : generator.Span(),
                    dimensions),
                panels.Span());
          }
          bind(direction, [&](auto&&) {
            const auto shape = kPSA ? chart_shape : std::array{no, nv};
            const NDArray<T, 2> dg(gradient_direction.Span(), shape),
                response(response_gradient.Span(), shape);
            bind(gradients, [&](auto&&) {
              pull_in_frame(one_direction, two_direction, gradients, dg,
                            panels.Span());
              return true;
            });
            for (const auto& slot : gradients) {
              std::visit([&](auto view) { Fill(context, view, T{}); }, slot);
            }
            return bind(gradients, [&](auto&&) {
              if constexpr (kPSA) {
                using Response = Result::Response;
                const typename Result::ArchivedRight* archived = source;
                const typename Result::ArchivedLeft* saved_left = left_source;
                typename Response::Compact amplitudes, lambda;
                for (std::size_t b = 0; b < amplitudes.size(); ++b) {
                  amplitudes[b] = archived
                                      ? archived->models[b]
                                      : root.blocks_[b]->Handle().AsConst();
                  lambda[b] = saved_left
                                  ? amplitudes[b]
                                  : root.left_blocks_[b]->Handle().AsConst();
                }
                const bool pack_right =
                    archived || root.Report().archived_amplitudes ||
                    root.LambdaReport().scratch_external_bytes != 0;
                const auto imported = [&] { (after_import(), ...); };
                Response equations(
                    context, allocator, fields, amplitudes, psa_domains, width,
                    ArraySizeAdd(Available(), released_cache), execution,
                    pack_right,
                    archived ? archived->sources
                             : std::span<const WickTileSource<T>>{},
                    false, imported);
                orbital->adjoint = equations.RelaxedHessianInto(
                    lambda, direction, gradients, orbital->solver,
                    std::max(method.options_.residual_tolerance,
                             root.LambdaReport().threshold),
                    scratch, owner.get(),
                    amplitude_storage == CCAmplitudeStorage::kHdf5, saved_left);
                auto& linear = orbital->adjoint;
                auto& stats = root.report_;
                stats.adjoint_basis_spill_bytes =
                    ArraySizeAdd(stats.adjoint_basis_spill_bytes,
                                 linear.scratch_written_bytes);
                stats.adjoint_basis_reload_bytes =
                    ArraySizeAdd(stats.adjoint_basis_reload_bytes,
                                 linear.scratch_read_bytes);
                stats.adjoint_rhs_spill_bytes =
                    ArraySizeAdd(stats.adjoint_rhs_spill_bytes,
                                 linear.scratch_rhs_written_bytes);
                stats.adjoint_rhs_reload_bytes =
                    ArraySizeAdd(stats.adjoint_rhs_reload_bytes,
                                 linear.scratch_rhs_read_bytes);
                linear.scratch_external_bytes =
                    std::max(linear.scratch_external_bytes,
                             root.LambdaReport().scratch_external_bytes);
                stats.external_payload_bytes =
                    std::max(stats.external_payload_bytes,
                             linear.scratch_external_bytes);
              } else {
                context.Require(orbital->adjoint.final_verified,
                                ArrayErrorCode::kNumeric);
                orbital->adjoint = root.template AdjointIntoImpl<true, true>(
                    context, allocator, fields, gradients, orbital->solver,
                    method.options_.residual_tolerance, Available(), execution,
                    left, nullptr, &direction, source, left_source);
              }
              if (!orbital->adjoint.output_valid) {
                return false;
              }
              pull_in_frame(one, two, gradients, response, panels.Span(), T{});
              std::ranges::transform(dg.Storage(), response.Storage(),
                                     dg.data(), [](T a, T b) { return a + b; });
              return true;
            });
          });
        };
    return bind(fields, [&](auto&& each) {
      std::size_t external = 0, resident_bytes = 0, spilled_bytes = 0;
      TransformIntegrals(external, resident_bytes, spilled_bytes);
      if (context.Size() > 1) {
        each([](auto view) { view.Sync(); });
      }
      if (chart) {
        c = {};
        if (!retain_state) {
          trial_coefficients = {};
        }
        Buffer<T> work;
        const auto square = trial_fock.Size();
        context.Validate([&] {
          const auto count = ArrayMultiply(2, square);
          ArrayRequire(ArrayMultiply(count, sizeof(T)) <= Available(),
                       ArrayErrorCode::kWorkspace);
          work = GtoAllocate<T>(allocator, count);
        });
        const std::array dimensions{active, active};
        const NDArray<T, 2> fock(trial_fock.Span(), dimensions),
            delta(work.Span().first(square), dimensions),
            response(work.Span().subspan(square), dimensions);
        reference_energy = CCSDTrialFockInto<kRestricted>(
            context, two, no, NDArray<const T, 2>(rotation.Span(), dimensions),
            fock, delta, response, reference_energy, execution);
        context.Validate([&] {
          for (std::size_t p = 0; p < active; ++p) {
            energies.Span()[p] = std::real(fock.At({p, p}));
          }
        });
        publish_fock(fock.AsConst());
        if (context.Size() > 1) {
          for (const auto& field : one) {
            field->Handle().Sync();
          }
        }
        trial_fock = {};
      }
      const auto occupied = std::span<const double>(energies.Span().first(no));
      const auto virtuals =
          std::span<const double>(energies.Span().subspan(no));
      [[maybe_unused]] const auto psa_response =
          [&](auto& result, const auto* archived, const auto& room,
              std::size_t archive_live, auto* saved_left,
              const auto&... after_import) {
            if ((retain_state || hessian) && !result.Converged()) {
              orbital->adjoint.status = result.Report().status;
              return false;
            }
            if (orbital->seed && !result.WithinRootStep(
                                     context, allocator, room(), *orbital->seed,
                                     orbital->max_root_step, archived)) {
              orbital->root_rejected = true;
              return false;
            }
            const auto solve = [&](const auto& gradients) {
              const auto live =
                  ArraySizeAdd(phase.Stats().live_bytes, archive_live);
              const auto peak = result.SolveLambda(
                  context, allocator, room(), fields, psa_domains, width,
                  orbital->solver, execution, gradients, orbital->seed, scratch,
                  amplitude_storage == CCAmplitudeStorage::kHdf5, archived,
                  hessian && root_seed, saved_left);
              orbital->adjoint = result.LambdaReport();
              result.report_.controlled_peak_upper_bound_bytes =
                  std::max(result.report_.controlled_peak_upper_bound_bytes,
                           ArraySizeAdd(live, peak));
            };
            if (orbital->gradient) {
              with_field_bars([&](const auto& gradients) {
                bind(gradients, [&](auto&&) {
                  solve(gradients);
                  return true;
                });
                if (!orbital->adjoint.output_valid) {
                  context.Require(retain_state || hessian,
                                  ArrayErrorCode::kNumeric);
                  return;
                }
                Buffer<T> panel;
                context.Validate([&] {
                  panel = GtoAllocate<T>(
                      allocator,
                      ArrayProduct(std::array{width, width, width, width}));
                });
                const auto m = active / 2;
                const NDArray<T, 2> out(gradient.Span(), {m, m});
                pull_in_frame(one, two, gradients, out, panel.Span());
                result.report_.controlled_peak_upper_bound_bytes = std::max(
                    result.report_.controlled_peak_upper_bound_bytes,
                    ArraySizeAdd(
                        ArraySizeAdd(phase.Stats().live_bytes, archive_live),
                        result.local_bytes_));
                if constexpr (hessian) {
                  if (chart) {
                    panel = {};
                    finish_orbital_hessian(result, gradients, {}, archived,
                                           saved_left, after_import...);
                    result.report_.controlled_peak_upper_bound_bytes = std::max(
                        result.report_.controlled_peak_upper_bound_bytes,
                        ArraySizeAdd(ArraySizeAdd(phase.Stats().peak_bytes,
                                                  archive_live),
                                     result.LocalBytes()));
                  }
                }
              });
            } else {
              solve(typename Result::FieldAdjoints{});
            }
            return orbital->adjoint.output_valid;
          };
      bool psa_streamed = false;
      auto result = [&] {
        if constexpr (kPSA) {
#if defined(AUTOQC_USE_HDF5)
          if constexpr (hessian) {
            if (!retain_state && may_archive && orbital->archive_right) {
              psa_streamed = true;
              const auto outer_live = phase.Stats().live_bytes;
              std::size_t response_peak = 0;
              auto archived = Result::RunArchived(
                  *scratch, *owner, Available(), fields, psa_domains,
                  energies.Span(), width, options, execution,
                  [&](auto& archive_phase, auto room, auto& report,
                      const auto& models, const auto& store) {
                    Result::RestoreArchivedSeed(context, root_seed,
                                                archive_phase, room, report,
                                                models, store);
                  },
                  [](auto&&...) {},
                  [&](auto& archive_phase, auto, auto& state, const auto& right,
                      const auto& close) {
                    const auto archive_live = archive_phase.Stats().live_bytes;
                    const auto archive_cache = archive_phase.ReservedBytes();
                    std::optional<BudgetAllocator<>::Reservation> held;
                    context.Validate([&] {
                      auto reserve = phase.ReserveBytes(
                          ArraySizeAdd(archive_live, archive_cache));
                      ArrayRequire(bool(reserve), ArrayErrorCode::kWorkspace);
                      held.emplace(std::move(reserve).Value());
                    });
                    Finish(state,
                           std::max(external,
                                    state.Report().external_payload_bytes));
                    const auto empty = std::ranges::none_of(
                        state.blocks_,
                        [](const auto& block) { return block.has_value(); });
                    context.Require(empty, ArrayErrorCode::kLayout);
                    const auto imported = [&] {
                      close();
                      held.reset();
                      context.Validate([&] {
                        auto reserve = phase.ReserveBytes(
                            archive_phase.Stats().live_bytes);
                        ArrayRequire(bool(reserve), ArrayErrorCode::kWorkspace);
                        held.emplace(std::move(reserve).Value());
                      });
                    };
                    if (root_seed) {
                      (void)psa_response(
                          state, &right, [this] { return Available(); },
                          archive_live,
                          static_cast<Result::ArchivedLeft*>(nullptr),
                          archive_cache, imported);
                    } else {
                      ScratchSession lambda_files(
                          context, allocator, scratch->Directory(), "psa-cc",
                          "lambda",
                          {.scope = StorageScope::kRankLocal,
                           .retention = ScratchRetention::kDelete,
                           .max_files = 1});
                      typename Result::ArchivedLeft left{lambda_files, {}};
                      try {
                        (void)psa_response(
                            state, &right, [this] { return Available(); },
                            archive_live, &left, archive_cache, imported);
                      } catch (...) {
                        lambda_files.Finish(false);
                        throw;
                      }
                      lambda_files.Finish(true);
                    }
                    auto& report = state.report_;
                    report.external_payload_bytes = std::max(
                        report.external_payload_bytes,
                        ArraySizeAdd(ArraySizeAdd(external, archive_cache),
                                     orbital->adjoint.scratch_external_bytes));
                    response_peak = std::exchange(
                        report.controlled_peak_upper_bound_bytes, 0);
                  });
              auto& peak = archived.report_.controlled_peak_upper_bound_bytes;
              peak = std::max(response_peak, ArraySizeAdd(outer_live, peak));
              return archived;
            }
          } else {
            if (orbital && orbital->archive_target) {
              psa_streamed = true;
              return Result::RunArchivedTrial(
                  *scratch, *owner, Available(), fields, psa_domains,
                  energies.Span(), width, options, execution, orbital->seed,
                  *orbital->archive_target,
                  [&](auto& archived_phase, auto, auto& state,
                      const auto& right) {
                    Finish(state,
                           std::max(external,
                                    state.Report().external_payload_bytes));
                    const auto room = [&] {
                      return std::min(Available(),
                                      archived_phase.AvailableBytes());
                    };
                    return psa_response(
                        state, &right, room, archived_phase.Stats().live_bytes,
                        static_cast<Result::ArchivedLeft*>(nullptr));
                  });
            }
          }
          if (checkpoint) {
            return Result::RunMolecularCheckpoint(
                context, *owner, Available(), fields, psa_domains,
                energies.Span(), width, options, execution, *checkpoint,
                checkpoint_identity,
                CCSDCheckpointBuildIdentity(method.backend_), scratch);
          }
#endif
          return Result::Run(context, *owner, Available(), fields, psa_domains,
                             energies.Span(), width, options, execution,
                             scratch, amplitude_storage, root_seed);
        } else if constexpr (kHierarchy) {
          typename Result::SpinLabels spins{};
          if constexpr (kUnrestricted) {
            spins = {spin_labels.Span().first(no),
                     spin_labels.Span().subspan(no)};
          }
#if defined(AUTOQC_USE_HDF5)
          if (checkpoint && !checkpoint->streamed) {
            return Result::RunMolecularCheckpoint(
                context, molecule.GetAllocator(), fields, {occupied, virtuals},
                options, Available(), execution, spins, *checkpoint,
                checkpoint_identity,
                CCSDCheckpointBuildIdentity(method.backend_));
          }
#endif
          const auto resident = [&] {
            if (root_seed) {
              return Result::RunImpl(
                  context, molecule.GetAllocator(), fields,
                  {occupied, virtuals}, options, Available(), execution, spins,
                  [&](auto& candidate, auto&) {
                    context.Validate([&] {
                      candidate.CheckRootLayout(context, *root_seed);
                      std::ranges::copy(root_seed->state_.Span(),
                                        candidate.state_.Span().begin());
                    });
                  });
            }
            return Result::Run(context, molecule.GetAllocator(), fields,
                               {occupied, virtuals}, options, Available(),
                               execution, spins);
          };
#if defined(AUTOQC_USE_HDF5)
          if (may_archive) {
            std::size_t floor = 0;
            context.Validate([&] {
              const auto layout =
                  Result::QueryState(context, no, nv, {width, width});
              const auto count = layout.memory.elements;
              const NDArraySpace<T, double> space(count);
              floor = ArraySizeAdd(
                  ArrayMultiply(2, layout.metadata),
                  ArraySizeAdd(
                      ArrayMultiply(count, 3 * sizeof(T) + sizeof(double) +
                                               sizeof(std::uint8_t)),
                      DIISWorkspace(space, space, options.mixing).Bytes()));
            });
            if (!context.MaxCount((orbital && orbital->archive_right) ||
                                  amplitude_storage ==
                                      CCAmplitudeStorage::kHdf5 ||
                                  floor > Available())) {
              try {
                return resident();
              } catch (const ArrayError& error) {
                if (error.Code() != ArrayErrorCode::kWorkspace) {
                  throw;
                }
              }
            }
            return Result::RunArchived(
                *scratch, *owner, phase, [this] { return Available(); }, fields,
                {occupied, virtuals}, {width, width}, options, execution, spins,
                checkpoint, checkpoint_identity,
                checkpoint ? CCSDCheckpointBuildIdentity(method.backend_) : 0,
                root_seed,
                [&] {
                  each([](auto view) {
                    if (view.Descriptor().RemoteAccessOpen()) {
                      view.CloseRemoteAccess();
                    }
                  });
                  fields = {};
                  one = {};
                  two = {};
                },
                differentiate && orbital, !hessian,
                amplitude_storage == CCAmplitudeStorage::kHdf5,
                orbital ? orbital->archive_target : nullptr,
                [&](auto& archived, const auto& source) {
                  if constexpr (differentiate) {
                    if (!archived.Converged()) {
                      orbital->adjoint.status = archived.Report().status;
                      context.Require(retain_state || hessian,
                                      ArrayErrorCode::kNumeric);
                      return false;
                    }
                    if (root_seed &&
                        !Result::WithinRootStep(context, allocator, Available(),
                                                source, *root_seed,
                                                orbital->max_root_step)) {
                      orbital->root_rejected = true;
                      return false;
                    }
                    std::span<T> left_values;
                    std::size_t left_elements = 0, left_bytes = 0;
                    if (retain_left || hessian) {
                      const auto layout = [&] {
                        std::optional<typename Result::StateLayout> prepared;
                        context.Validate([&] {
                          prepared.emplace(Result::QueryState(context, no, nv,
                                                              {width, width}));
                        });
                        return *prepared;
                      }();
                      if (retain_left) {
                        if (orbital->archive_target) {
                          context.Validate([&] {
                            ArrayRequire(layout.memory.Bytes() <= Available(),
                                         ArrayErrorCode::kWorkspace);
                            auto memory =
                                layout.memory.Allocate(molecule.GetAllocator());
                            ArrayRequire(bool(memory),
                                         ArrayErrorCode::kWorkspace);
                            archived.left_ = std::move(memory).Value();
                          });
                        } else {
                          Result::AllocateBank(context, molecule.GetAllocator(),
                                               layout, Available(),
                                               archived.left_,
                                               archived.left_blocks_);
                        }
                        left_values = archived.left_.Span();
                        if (orbital->seed) {
                          if (orbital->seed->parked_) {
                            archived.report_.external_payload_bytes = std::max(
                                archived.report_.external_payload_bytes,
                                ArraySizeAdd(phase.ReservedBytes(),
                                             Result::kRootCacheBytes));
                          }
                          orbital->seed->ReadRootLeft(context, allocator,
                                                      Available(), left_values);
                        }
                      }
                      left_elements = layout.memory.elements;
                      left_bytes = layout.memory.Bytes();
                    }
                    const auto record = [&](const SolverReport& linear) {
                      auto& stats = archived.report_;
                      if (linear.final_verified) {
                        stats.adjoint_residual_norm = linear.true_residual;
                      }
                      stats.adjoint_workspace_vectors = std::max(
                          stats.adjoint_workspace_vectors, linear.capacity);
                      stats.adjoint_workspace_bytes = std::max(
                          stats.adjoint_workspace_bytes, linear.backing_bytes);
                      stats.adjoint_basis_spill_bytes =
                          ArraySizeAdd(stats.adjoint_basis_spill_bytes,
                                       linear.scratch_written_bytes);
                      stats.adjoint_basis_reload_bytes =
                          ArraySizeAdd(stats.adjoint_basis_reload_bytes,
                                       linear.scratch_read_bytes);
                      stats.adjoint_rhs_spill_bytes =
                          ArraySizeAdd(stats.adjoint_rhs_spill_bytes,
                                       linear.scratch_rhs_written_bytes);
                      stats.adjoint_rhs_reload_bytes =
                          ArraySizeAdd(stats.adjoint_rhs_reload_bytes,
                                       linear.scratch_rhs_read_bytes);
                      stats.external_payload_bytes =
                          std::max(stats.external_payload_bytes,
                                   ArraySizeAdd(phase.ReservedBytes(),
                                                linear.scratch_external_bytes));
                    };
                    with_field_bars([&](const auto& gradients) {
                      const auto respond =
                          [&](const Result::ArchivedLeft* saved) {
                            bind(gradients, [&](auto&&) {
                              orbital->adjoint = archived.AdjointIntoImpl(
                                  context, allocator, fields, gradients,
                                  orbital->solver,
                                  method.options_.residual_tolerance,
                                  Available(), execution, left_values, nullptr,
                                  nullptr, &source, saved);
                              record(orbital->adjoint);
                              archived.left_ready_ =
                                  retain_left && orbital->adjoint.output_valid;
                              if (!orbital->adjoint.output_valid) {
                                context.Require(retain_state || hessian,
                                                ArrayErrorCode::kNumeric);
                                return false;
                              }
                              pull_orbital_gradient(gradients);
                              return true;
                            });
                            if constexpr (hessian) {
                              if (orbital->adjoint.output_valid) {
                                finish_orbital_hessian(archived, gradients,
                                                       left_values, &source,
                                                       saved);
                                record(orbital->adjoint);
                              }
                            }
                          };
                      if constexpr (hessian) {
                        bool spill_left = false;
                        context.Validate([&] {
                          const NDArraySpace<T, double> space(left_elements);
                          const auto work = GmresWorkspace(
                              space, orbital->solver, kMaxAllocation, true);
                          const auto resident = ArraySizeAdd(
                              work.Bytes(), ArrayMultiply(5, left_bytes));
                          spill_left =
                              left_bytes > Result::kRootTransferBytes &&
                              (source.force_basis || resident > Available());
                        });
                        if (context.MaxCount(spill_left) &&
                            !context.MaxCount(Available() <
                                              Result::kRootTransferBytes)) {
                          Result::WithArchivedLeft(
                              source, phase, Available(), left_elements,
                              orbital->adjoint,
                              [&](const auto& saved) { respond(&saved); });
                          return;
                        }
                        Buffer<T> left;
                        context.Validate([&] {
                          ArrayRequire(left_bytes <= Available(),
                                       ArrayErrorCode::kWorkspace);
                          left =
                              AllocateSolverBuffer<T>(allocator, left_elements);
                        });
                        left_values = left.Span();
                        respond(nullptr);
                      } else {
                        respond(nullptr);
                      }
                    });
                    return orbital->adjoint.output_valid;
                  }
                  return false;
                });
          }
#endif
          return resident();
        } else {
#if defined(AUTOQC_USE_HDF5)
          if (checkpoint) {
            if (checkpoint->writer) {
              auto [saved, path] = Result::RunAndSaveCheckpointImpl(
                  Result::CheckpointBinding::kMolecule, *checkpoint->writer,
                  molecule.GetAllocator(), fields, occupied, virtuals,
                  checkpoint_identity, checkpoint->name, checkpoint->generation,
                  options, Available(), execution);
              *checkpoint->saved_path = path;
              return std::move(saved);
            }
            return Result::RunFromCheckpointImpl(
                Result::CheckpointBinding::kMolecule, context,
                molecule.GetAllocator(), fields, occupied, virtuals,
                checkpoint_identity, checkpoint->name, checkpoint->generation,
                options, Available(), execution);
          }
#endif
          if (retain_state && orbital->seed) {
            return Result::RunImpl(
                context, molecule.GetAllocator(), fields, occupied, virtuals,
                options, Available(), execution,
                typename Result::RestartFromResult{*orbital->seed});
          }
          if constexpr (!kRestricted || std::same_as<T, double>) {
            if (!orbital && !scratch) {
              return Result::RunImpl(context, molecule.GetAllocator(), fields,
                                     occupied, virtuals, options, Available(),
                                     execution, nullptr, width,
                                     coarsened && *coarsened);
            }
          }
          return Result::Run(context, molecule.GetAllocator(), fields, occupied,
                             virtuals, options, Available(), execution);
        }
      }();
      const auto archive_peak =
          result.report_.controlled_peak_upper_bound_bytes;
      if (!psa_streamed) {
        Finish(result,
               std::max(external, result.Report().external_payload_bytes));
      }
      if (!kPSA && result.report_.archived_amplitudes) {
        result.report_.controlled_peak_upper_bound_bytes = archive_peak;
      }
      result.report_.integral_resident_bytes = resident_bytes;
      result.report_.integral_spill_bytes = spilled_bytes;
      if constexpr (kPSA) {
        if (orbital) {
          if (!psa_streamed &&
              !psa_response(
                  result, static_cast<const Result::ArchivedRight*>(nullptr),
                  [this] { return Available(); }, 0,
                  static_cast<Result::ArchivedLeft*>(nullptr))) {
            return result;
          }
          if (orbital->gradient) {
            if (!orbital->adjoint.output_valid) {
              return result;
            }
            const auto m = active / 2;
            if (chart) {
              context.Validate([&] {
                const auto x = *orbital->coordinates;
                const auto square = ArrayMultiply(m, m);
                const auto seed_elements =
                    ArrayMultiply(hessian ? 2UZ : 1UZ, square);
                const auto prefix = ArraySizeAdd(seed_elements, x.size());
                const auto chart_elements =
                    hessian ? chart->RotateVjpJvpWorkspaceElements(m)
                            : chart->RotateVjpWorkspaceElements(m);
                const auto count = ArraySizeAdd(prefix, chart_elements);
                ArrayRequire(ArrayMultiply(count, sizeof(T)) <= Available(),
                             ArrayErrorCode::kWorkspace);
                auto work = GtoAllocate<T>(allocator, count);
                auto packed = work.Span().subspan(seed_elements, x.size());
                const NDArray<const T, 2> u(shared_rotation.Span(), {m, m}),
                    eye(chart_identity.Span(), {m, m});
                const NDArray<T, 2> seed(work.Span().first(square), {m, m}),
                    tangent(gradient.Span(), {m, m});
                // Within each D, O or V space the converged energy is
                // invariant.
                const auto lift = [&](auto frame, auto value, auto output) {
                  for (const auto [p, q] : chart->Pairs()) {
                    const auto g = T{.5} * value.At({p, q});
                    for (std::size_t i = 0; i < m; ++i) {
                      output.At({i, p}) += frame.At({i, q}) * g;
                      output.At({i, q}) -= frame.At({i, p}) * ArrayConjugate(g);
                    }
                  }
                };
                FillInto(seed, T{});
                lift(u, tangent, seed);
                std::ranges::fill(packed, T{});
                const NDArray<const T, 1> coordinates(x, {x.size()});
                if constexpr (hessian) {
                  const NDArray<const T, 2> du(rotation_direction.Span(),
                                               {m, m}),
                      dg(gradient_direction.Span(), {m, m});
                  const NDArray<T, 2> dseed(work.Span().subspan(square, square),
                                            {m, m});
                  FillInto(dseed, T{});
                  lift(du, tangent, dseed);
                  lift(u, dg, dseed);
                  chart->RotateVjpJvpInto(eye, coordinates, orbital->direction,
                                          seed.AsConst(), dseed.AsConst(),
                                          packed, work.Span().subspan(prefix));
                } else {
                  chart->RotateVjpInto(eye, coordinates, seed.AsConst(), packed,
                                       work.Span().subspan(prefix));
                }
                ArrayRequire(
                    std::ranges::all_of(
                        packed, [](T value) { return SolverFinite(value); }),
                    ArrayErrorCode::kNumeric);
                FillInto(tangent, T{});
                for (std::size_t i = 0; i < x.size(); ++i) {
                  const auto [p, q] = chart->Pairs()[i];
                  tangent.At({p, q}) = packed[i];
                }
                result.report_.controlled_peak_upper_bound_bytes =
                    std::max(result.report_.controlled_peak_upper_bound_bytes,
                             ArraySizeAdd(phase.Stats().live_bytes,
                                          result.local_bytes_));
              });
            }
            CopyInto(NDArray<const T, 2>(gradient.Span(), {m, m}),
                     *orbital->gradient);
          }
        }
      }
      if constexpr (differentiate) {
        if (orbital && !result.report_.archived_amplitudes) {
          if (retain_state || hessian) {
            if (!result.Converged()) {
              orbital->adjoint.status = result.Report().status;
              return result;
            }
            if (orbital->seed) {
              const auto nearby = [&] {
                if constexpr (kHierarchy) {
                  return result.WithinRootStep(context, *orbital->seed,
                                               orbital->max_root_step);
                } else {
                  return result.WithinRootStep(*orbital->seed,
                                               orbital->max_root_step);
                }
              }();
              if (!nearby) {
                orbital->root_rejected = true;
                return result;
              }
            }
            if constexpr (kHierarchy) {
              result.PrepareLeft(context, molecule.GetAllocator(), Available());
            } else {
              result.PrepareLeft(molecule.GetAllocator(), Available());
            }
          }
          if constexpr (kUnrestricted) {
            if (retain_left && !retain_state) {
              result.PrepareLeft(context, molecule.GetAllocator(), Available());
            }
          }
          context.Require(result.Converged(), ArrayErrorCode::kNumeric);
          with_field_bars([&](const auto& gradients) {
            bind(gradients, [&](auto&&) {
              if constexpr (kHierarchy) {
                orbital->adjoint = result.AdjointIntoImpl(
                    context, allocator, fields, gradients, orbital->solver,
                    method.options_.residual_tolerance, Available(), execution,
                    result.left_.Span(), root_seed);
                result.left_ready_ =
                    retain_left && orbital->adjoint.output_valid;
              } else {
                orbital->adjoint = result.AdjointIntoImpl(
                    allocator, fields, gradients, orbital->solver,
                    method.options_.residual_tolerance, Available(), execution,
                    retain_state ? result.left_->values.Span() : std::span<T>{},
                    retain_state, retain_state ? orbital->seed : nullptr);
              }
              if ((retain_state || hessian) && !orbital->adjoint.output_valid) {
                return false;
              }
              context.Require(orbital->adjoint.output_valid,
                              ArrayErrorCode::kNumeric);
              pull_orbital_gradient(gradients);
              return true;
            });
            if constexpr (hessian) {
              if (orbital->adjoint.output_valid) {
                finish_orbital_hessian(result, gradients, result.left_.Span(),
                                       nullptr, nullptr);
              }
            }
          });
          result.report_.controlled_peak_upper_bound_bytes = std::max(
              result.report_.controlled_peak_upper_bound_bytes,
              ArraySizeAdd(phase.Stats().peak_bytes, result.LocalBytes()));
        }
      }
      return result;
    });
  }

  Result Execute() {
    PrepareOrbitals();
    [[maybe_unused]] const auto copy_spin_coefficients = [&](auto packed) {
      context.Validate([&] {
        const std::array out{*orbital->coefficients,
                             *orbital->beta_coefficients};
        for (std::size_t spin = 0; spin < out.size(); ++spin) {
          CopyInto(
              scf.Coefficients(spin).SliceAxis(1, NDArraySlice::Range(0, rank)),
              out[spin]);
        }
        for (std::size_t p = 0; p < source_columns.Size(); ++p) {
          const auto spin = spin_labels.Span()[p];
          for (std::size_t i = 0; i < physical_rows; ++i) {
            out[spin].At({i, source_columns.Span()[p]}) =
                packed.At({spin * physical_rows + i, p});
          }
        }
      });
    };
    const auto empty = !no || !nv;
    if constexpr (kHierarchy) {
      static_assert(!kRestricted);
      if (empty) {
        Result result;
        result.report_.status = SolverStatus::kConverged;
        result.report_.converged = true;
        Finish(result, 0);
        if constexpr (kPSA) {
          if (orbital) {
            result.SolveLambda(context, allocator, Available(), {}, psa_domains,
                               0, orbital->solver, execution);
            orbital->adjoint = result.LambdaReport();
            if (orbital->gradient) {
              FillInto(*orbital->gradient, T{});
            }
            if (retain_state) {
              CopyInto(coefficient.SliceAxis(1, NDArraySlice::Range(0, rank)),
                       *orbital->coefficients);
            }
          }
        }
        if constexpr (differentiate) {
          if (retain_left || hessian) {
            result.left_ready_ = retain_left;
            if (retain_state) {
              if constexpr (kUnrestricted) {
                copy_spin_coefficients(c);
              } else {
                context.Validate([&] {
                  CopyInto(
                      coefficient.SliceAxis(1, NDArraySlice::Range(0, rank)),
                      *orbital->coefficients);
                });
              }
            }
            orbital->adjoint.status = SolverStatus::kConverged;
            orbital->adjoint.Verify(0.);
            orbital->adjoint.output_valid = true;
          }
        }
        return result;
      }
    } else if (empty || (!orbital && !checkpoint && context.Size() == 1 &&
                         owner->AvailableBytes(context.MemoryLimit()) >=
                             owner->AvailableBytes())) {
      const auto o = std::max(1UZ, no), v = std::max(1UZ, nv);
      const GlobalArraySpec<2> singles{{no, nv}, {o, v}};
      const GlobalArraySpec<4> doubles{{no, no, nv, nv}, {o, o, v, v}};
      TensorMemoryPlan<T, 2> layout;
      std::size_t metadata = 0;
      context.Validate([&] {
        const auto a = GlobalArray<T, 2>::Query(context, singles);
        const auto b = GlobalArray<T, 4>::Query(context, doubles);
        layout.Add(std::array{a.elements}, a.alignment);
        layout.Add(std::array{b.elements}, b.alignment);
        metadata = ArraySizeAdd(a.metadata_bytes, b.metadata_bytes);
        ArrayRequire(ArraySizeAdd(layout.Bytes(), metadata) <= Available(),
                     ArrayErrorCode::kWorkspace);
      });
      if (empty) {
        Result result(context, molecule.GetAllocator(), singles, doubles,
                      layout, {});
        result.report_.status = SolverStatus::kConverged;
        result.report_.converged = true;
        result.report_.controlled_peak_upper_bound_bytes = metadata;
        Finish(result, 0);
        if (retain_state) {
          result.PrepareLeft(molecule.GetAllocator(), Available());
          context.Validate([&] {
            CopyInto(coefficient.SliceAxis(1, NDArraySlice::Range(0, rank)),
                     *orbital->coefficients);
          });
          orbital->adjoint.status = SolverStatus::kConverged;
          orbital->adjoint.final_verified = orbital->adjoint.output_valid =
              true;
          orbital->adjoint.true_residual = 0;
          result.report_.controlled_peak_upper_bound_bytes =
              ArraySizeAdd(phase.Stats().peak_bytes, result.LocalBytes());
        }
        return result;
      }
      std::optional<CCSDResult<T>> resident;
      try {
        resident.emplace(method.Run());
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
      } catch (const std::bad_alloc&) {
        resident.reset();
      }
      if (resident) {
        const auto payload = resident->amplitudes_.Bytes();
        const bool aligned = layout.elements == resident->amplitudes_.Size();
        const auto additional =
            ArraySizeAdd(metadata, aligned ? 0UZ : layout.Bytes());
        if (additional <= Available()) {
          auto backing = [&] {
            if (aligned) {
              return std::move(resident->amplitudes_);
            }
            auto padded = Result::Allocate(layout, molecule.GetAllocator());
            std::ranges::copy(resident->Singles().Storage(),
                              layout.Bind(padded.Span(), 0).begin());
            std::ranges::copy(resident->Doubles().Storage(),
                              layout.Bind(padded.Span(), 1).begin());
            return padded;
          }();
          Result result(context, molecule.GetAllocator(), singles, doubles,
                        layout, std::move(backing));
          result.report_ = resident->Report();
          result.report_.controlled_peak_upper_bound_bytes =
              std::max(result.report_.controlled_peak_upper_bound_bytes,
                       ArraySizeAdd(payload, additional));
          Finish(result, result.report_.external_payload_bytes);
          return result;
        }
      }
    }
    active = ArraySizeAdd(no, nv);
    // With the same number of tiles, width three reduces padded contractions.
    // Checkpoint and orbital paths keep a stable logical tile layout.
    const auto fits_three = [](std::size_t n) {
      return (n - 1) / 3 == (n - 1) / 4;
    };
    width = kRestricted && !orbital && !checkpoint && !scratch &&
                    fits_three(no) && fits_three(nv)
                ? 3UZ
                : CCSDMOTileWidth(no, kRestricted);
    if constexpr (kPSA) {
      if (may_archive && !orbital && !checkpoint &&
          context.NodeSize() == context.Size()) {
        width = Result::ArchivedTileWidth(
            no, nv, as<std::size_t>(context.Size()), width);
      }
    }
    if constexpr (kHierarchy && !kCollinear && !std::is_arithmetic_v<T>) {
      if constexpr (Result::kBlocks >= 5 && Result::kBlocks <= 16) {
        bool balanced = !orbital && !checkpoint && !scratch;
#if defined(AUTOQC_USE_HDF5)
        balanced = balanced || (scratch && checkpoint && checkpoint->streamed &&
                                checkpoint->writer);
#endif
        if (balanced) {
          width = PSABalancedTileWidth<Result::kBlocks>(
              no, nv, as<std::size_t>(context.Size()), width);
        }
      }
    }
    if constexpr ((kRestricted && std::same_as<T, double>) ||
                  (!kHierarchy && std::same_as<W, GhfWaveFunction>)) {
      if (coarsened) {
        const auto output_tiles = [&](std::size_t candidate) {
          const auto pairs =
              ArrayMultiply((no - 1) / candidate + 1, (nv - 1) / candidate + 1);
          return ArrayMultiply(pairs, pairs);
        };
        auto tiles = output_tiles(width);
        const auto ranks = as<std::size_t>(context.Size());
        // Merge small tiles while retaining at least one doubles tile per rank.
        const auto parts = kRestricted ? ArrayMultiply(ranks, 2) : ranks;
        const auto maximum = std::clamp((nv - 1) / parts + 1, 8UZ, 48UZ);
        for (auto candidate = width + 1; candidate <= maximum; ++candidate) {
          const auto count = output_tiles(candidate);
          if (count < ranks) {
            break;
          }
          if (count < tiles) {
            width = candidate;
            tiles = count;
            *coarsened = true;
          }
        }
        // Tiny resident systems spend more time on MPI phases than on Wick
        // work.
        constexpr std::size_t kMaxResidentAOs = 16;
        if (kRestricted && frame.dimension <= kMaxResidentAOs &&
            !context.MaxCount(owner->AvailableBytes(context.MemoryLimit()) <
                              owner->AvailableBytes())) {
          try {
            Result::MatchSolveOptions(context, no, nv, options, execution,
                                      false);
            const GlobalArraySpec<2> singles{{no, nv}, {width, width}};
            const GlobalArraySpec<4> doubles{{no, no, nv, nv},
                                             {width, width, width, width}};
            const auto ns = ArrayMultiply(no, nv);
            const auto nd = ArrayMultiply(ns, ns);
            const auto count = ArraySizeAdd(ns, nd);
            std::optional<CCSDResult<T>> resident;
            context.Validate([&] {
              if (context.Rank() == 0) {
                resident.emplace(method.Run());
              }
            });
            CCSDReport report;
            if (resident) {
              report = resident->Report();
            }
            static_assert(std::is_trivially_copyable_v<CCSDReport>);
            context.Broadcast(std::as_writable_bytes(std::span(&report, 1)), 0);
            TensorMemoryPlan<T, 2> layout;
            Buffer<T> payload, result_values;
            std::size_t transfer_peak = 0;
            context.Validate([&] {
              const auto s = GlobalArray<T, 2>::Query(context, singles);
              const auto d = GlobalArray<T, 4>::Query(context, doubles);
              layout.Add(std::array{s.elements}, s.alignment);
              layout.Add(std::array{d.elements}, d.alignment);
              const auto result_bytes = ArraySizeAdd(
                  layout.Bytes(),
                  ArraySizeAdd(s.metadata_bytes, d.metadata_bytes));
              const auto payload_bytes = ArrayMultiply(count, sizeof(T));
              transfer_peak = ArraySizeAdd(result_bytes, payload_bytes);
              ArrayRequire(
                  (resident ? result_bytes : transfer_peak) <= Available(),
                  ArrayErrorCode::kWorkspace);
              if (!resident) {
                payload = GtoAllocate<T>(molecule.GetAllocator(), count);
              }
              result_values = Result::Allocate(layout, molecule.GetAllocator());
            });
            const auto values =
                resident ? resident->amplitudes_.Span() : payload.Span();
            context.Broadcast(values, 0);
            Result result(context, molecule.GetAllocator(), singles, doubles,
                          layout, std::move(result_values));
            const auto distribute = [&]<std::size_t r>(
                                        GlobalArrayView<T, r> out,
                                        NDArray<const T, r> full) {
              ForLocalCCSDTiles(out, [&](auto id, auto tile) {
                const auto origin = out.Descriptor().TileOrigin(id);
                auto from = full;
                for (std::size_t axis = 0; axis < r; ++axis) {
                  from = from.SliceAxis(
                      axis,
                      NDArraySlice::Range(origin[axis],
                                          origin[axis] + tile.shape()[axis]));
                }
                CopyInto(from, tile);
              });
            };
            context.Validate([&] {
              distribute(result.singles_.Handle(),
                         NDArray<const T, 2>(values.first(ns), singles.shape));
              distribute(
                  result.doubles_.Handle(),
                  NDArray<const T, 4>(values.subspan(ns, nd), doubles.shape));
            });
            result.report_ = report;
            result.report_.controlled_peak_upper_bound_bytes = std::max(
                report.controlled_peak_upper_bound_bytes, transfer_peak);
            Finish(result, report.external_payload_bytes);
            return result;
          } catch (const ArrayError& error) {
            if (error.Code() != ArrayErrorCode::kWorkspace) {
              throw;
            }
          }
        }
      }
    }
    const CCSDFieldLayout field_layout{no, nv, width,
                                       kRestricted && coarsened && *coarsened};
    context.Validate([&] {
      ArrayRequire(field_layout.LocalBytes<T>(
                       as<std::size_t>(context.Size()),
                       as<std::size_t>(context.Rank())) <= Available(),
                   ArrayErrorCode::kWorkspace);
    });
    const auto initialize = [&]<std::size_t rank>(auto& arrays, auto& bindings,
                                                  std::size_t offset) {
      for (std::size_t slot = 0; slot < arrays.size(); ++slot) {
        if (!field_layout.Needs(offset + slot)) {
          continue;
        }
        auto& array = arrays[slot].emplace(
            context, allocator, field_layout.Spec<rank>(slot), Available());
        const auto view = array.Handle();
        if constexpr (std::same_as<std::remove_reference_t<decltype(bindings)>,
                                   typename Result::FieldAdjoints>) {
          Fill(context, view, T{});
          bindings[offset + slot] = view;
        } else {
          bindings[offset + slot] = view.AsConst();
        }
      }
    };
    initialize.template operator()<2>(one, fields, 0);
    initialize.template operator()<4>(two, fields, one.size());
    const auto publish_fock = [&](NDArray<const T, 2> fmo) {
      context.Validate([&] {
        for (std::size_t slot = 0; slot < one.size(); ++slot) {
          const auto out = one[slot]->Handle();
          ForLocalCCSDTiles(out, [&](auto id, auto tile) {
            const auto at = out.Descriptor().TileOrigin(id);
            for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
              for (std::size_t j = 0; j < tile.shape()[1]; ++j) {
                const auto p =
                    columns.Span()[at[0] + i + ((slot & 1U) ? no : 0)];
                const auto q =
                    columns.Span()[at[1] + j + ((slot & 2U) ? no : 0)];
                tile.At({i, j}) = fmo.At({p, q});
              }
            }
          });
        }
      });
    };
    {
      const auto orbitals = c.shape()[1];
      Buffer<T> values;
      context.Validate([&] {
        const auto count = ArrayMultiply(orbitals, orbitals);
        ArrayRequire(ArrayMultiply(count, sizeof(T)) <= Available(),
                     ArrayErrorCode::kWorkspace);
        values = GtoAllocate<T>(allocator, count);
        if (context.Rank() == 0) {
          if constexpr (!kROHF) {
            for (std::size_t spin = 0; spin < kFockChannels; ++spin) {
              ValidateCanonicalCorrelatedOrbitals(scf, allocator, Available(),
                                                  execution, spin);
            }
          }
          const NDArray<T, 2> fmo(values.Span(), {orbitals, orbitals});
          if constexpr (kROHF) {
            const auto [d, o, v] = psa_domains;
            const auto m = d + o + v;
            const auto square = ArrayMultiply(m, m);
            const auto work = ArraySizeAdd(ArrayMultiply(physical_rows, rank),
                                           ArrayMultiply(rank, rank));
            auto data = GtoAllocate<T>(allocator, ArrayMultiply(2, square));
            auto fock_work = GtoAllocate<T>(allocator, work);
            const std::array focks{
                NDArray<T, 2>(data.Span().first(square), {m, m}),
                NDArray<T, 2>(data.Span().subspan(square), {m, m})};
            PreparePSACCSDProjectedFock(scf, psa_columns.Span().first(m),
                                        majority, focks, fock_work.Span(),
                                        execution);
            if (chart) {
              const NDArray<const T, 2> u(shared_rotation.Span(), {m, m});
              const NDArray<T, 2> product(fock_work.Span().first(square),
                                          {m, m});
              for (const auto fock : focks) {
                MatmulInto(execution, fock.AsConst(), u, product);
                MatmulInto(execution, u.Adjoint(), product.AsConst(), fock);
              }
            }
            for (std::size_t p = 0; p < orbitals; ++p) {
              const auto spin = spin_labels.Span()[p];
              for (std::size_t q = 0; q < orbitals; ++q) {
                fmo.At({p, q}) =
                    spin == spin_labels.Span()[q]
                        ? focks[spin].At({SharedOrbital(p), SharedOrbital(q)})
                        : T{};
              }
            }
          } else {
            const auto elements = ArrayMultiply(physical_rows, orbitals);
            ArrayRequire(ArrayMultiply(elements, sizeof(T)) <= Available(),
                         ArrayErrorCode::kWorkspace);
            auto product = GtoAllocate<T>(allocator, elements);
            const NDArray<T, 2> fc(product.Span(), {physical_rows, orbitals});
            for (std::size_t spin = 0; spin < (kCollinear ? 2 : 1); ++spin) {
              const auto fock = scf.Fock(kRHF ? 0 : spin);
              const auto first = spin * physical_rows;
              const auto coeff =
                  kCollinear ? c.SliceAxis(0, NDArraySlice::Range(
                                                  first, first + physical_rows))
                             : c;
              ArrayRequire(
                  MatmulWorkspace(fock, coeff, fc) == 0 &&
                      MatmulWorkspace(coeff.Adjoint(), fc.AsConst(), fmo) == 0,
                  ArrayErrorCode::kWorkspace);
              MatmulInto(execution, fock, coeff, fc);
              MatmulInto(execution, coeff.Adjoint(), fc.AsConst(), fmo, {},
                         T{1}, T(spin != 0));
            }
          }
        }
      });
      context.Broadcast(values.Span(), 0);
      if constexpr (kPSA) {
        const NDArray<const T, 2> fmo(values.Span(), {orbitals, orbitals});
        context.Validate([&] {
          for (std::size_t p = 0; p < orbitals; ++p) {
            energies.Span()[p] = std::real(fmo.At({p, p}));
            ArrayRequire(std::isfinite(energies.Span()[p]),
                         ArrayErrorCode::kNumeric);
          }
        });
      }
      if (chart) {
        trial_fock = std::move(values);
      } else {
        publish_fock(NDArray<const T, 2>(values.Span(), {orbitals, orbitals}));
      }
    }
    auto result = Solve(field_layout, initialize, publish_fock);
    if constexpr (kPSA) {
      if (retain_state && orbital->adjoint.output_valid) {
        context.Validate([&] {
          const auto out = *orbital->coefficients;
          const auto packed =
              chart ? NDArray<const T, 2>(trial_coefficients.Span(),
                                          {rows, active})
                    : c;
          CopyInto(coefficient.SliceAxis(1, NDArraySlice::Range(0, rank)), out);
          for (std::size_t p = 0; p < active; ++p) {
            if (spin_labels.Span()[p] == 0) {
              const auto col = source_columns.Span()[p];
              for (std::size_t i = 0; i < physical_rows; ++i) {
                out.At({i, col}) = packed.At({i, p});
              }
            }
          }
        });
      }
    }
    if constexpr (differentiate) {
      if (orbital && orbital->gradient &&
          (!(retain_state || hessian) || orbital->adjoint.output_valid)) {
        if (chart) {
          context.Validate([&] {
            const auto count =
                hessian ? chart->RotateVjpJvpWorkspaceElements(active)
                        : chart->RotateVjpWorkspaceElements(active);
            const auto square = chart_identity.Size();
            const auto seed_elements =
                ArrayMultiply(hessian ? 2UZ : 1UZ, square);
            const auto elements = ArraySizeAdd(seed_elements, count);
            ArrayRequire(ArrayMultiply(elements, sizeof(T)) <= Available(),
                         ArrayErrorCode::kWorkspace);
            auto workspace = GtoAllocate<T>(allocator, elements);
            const std::array dimensions{active, active};
            const NDArray<const T, 2> u(rotation.Span(), dimensions),
                identity(chart_identity.Span(), dimensions),
                tangent(gradient.Span(), {no, nv});
            const NDArray<T, 2> seed(workspace.Span().first(square),
                                     dimensions);
            FillInto(seed, T{});
            // Intra-space rotations leave the converged CC energy invariant.
            // Lift the occupied-virtual tangent to the anti-Hermitian seed U G.
            const auto lift = [&](auto frame, auto value, auto output) {
              for (std::size_t p = 0; p < active; ++p) {
                for (std::size_t i = 0; i < no; ++i) {
                  for (std::size_t a = 0; a < nv; ++a) {
                    const auto g = T{.5} * value.At({i, a});
                    output.At({p, i}) += frame.At({p, no + a}) * g;
                    output.At({p, no + a}) -=
                        frame.At({p, i}) * ArrayConjugate(g);
                  }
                }
              }
            };
            lift(u, tangent, seed);
            const auto x = *orbital->coordinates;
            const NDArray<const T, 1> coordinates(x, {x.size()});
            if constexpr (hessian) {
              const NDArray<const T, 2> du(rotation_direction.Span(),
                                           dimensions),
                  dg(gradient_direction.Span(), {no, nv});
              const NDArray<T, 2> dseed(
                  workspace.Span().subspan(square, square), dimensions);
              FillInto(dseed, T{});
              lift(du, tangent, dseed);
              lift(u, dg, dseed);
              std::ranges::fill(gradient.Span(), T{});
              chart->RotateVjpJvpInto(identity, coordinates, orbital->direction,
                                      seed.AsConst(), dseed.AsConst(),
                                      gradient.Span(),
                                      workspace.Span().subspan(seed_elements));
              ArrayRequire(std::ranges::all_of(
                               gradient.Span(),
                               [](T value) { return SolverFinite(value); }),
                           ArrayErrorCode::kNumeric);
            } else {
              std::ranges::fill(gradient.Span(), T{});
              chart->RotateVjpInto(identity, coordinates, seed.AsConst(),
                                   gradient.Span(),
                                   workspace.Span().subspan(seed_elements));
            }
          });
          result.report_.controlled_peak_upper_bound_bytes = std::max(
              result.report_.controlled_peak_upper_bound_bytes,
              ArraySizeAdd(phase.Stats().peak_bytes, result.LocalBytes()));
        }
        if (retain_state) {
          if constexpr (kUnrestricted) {
            const auto packed =
                chart ? NDArray<const T, 2>(trial_coefficients.Span(),
                                            {rows, active})
                      : c;
            copy_spin_coefficients(packed);
          } else {
            context.Validate([&] {
              auto out = *orbital->coefficients;
              CopyInto(coefficient.SliceAxis(1, NDArraySlice::Range(0, rank)),
                       out);
              SelectCorrelatedColumns(scf.Occupations(), method.frozen_core_,
                                      columns.Span(), kRestricted ? 2 : 1);
              const NDArray<const T, 2> trial(trial_coefficients.Span(),
                                              {rows, active});
              for (std::size_t i = 0; i < rows; ++i) {
                for (std::size_t p = 0; p < active; ++p) {
                  out.At({i, columns.Span()[p]}) = trial.At({i, p});
                }
              }
            });
          }
        }
        if constexpr (kUnrestricted) {
          for (std::size_t i = 0; i < no; ++i) {
            for (std::size_t a = 0; a < nv; ++a) {
              if (spin_labels.Span()[i] != spin_labels.Span()[no + a]) {
                gradient.Span()[i * nv + a] = T{};
              }
            }
          }
        }
        CopyInto(NDArray<const T, 2>(gradient.Span(), {no, nv}),
                 *orbital->gradient);
      }
    }
    return result;
  }
};

template <class Reference>
template <class Result, bool differentiate, bool hessian>
Result CCSDMethod<Reference>::RunCollective(
    ExecutionContext& context, ScratchSession* scratch,
    std::type_identity_t<OrbitalResponseFor<Result>>* orbital,
    CollectiveCheckpoint* checkpoint, CCAmplitudeStorage amplitude_storage,
    bool* coarsened) const
  requires(std::same_as<W, RhfWaveFunction> ||
           std::same_as<W, GhfWaveFunction> ||
           (std::same_as<W, UhfWaveFunction> &&
            !std::same_as<Result, CollectiveResult>) ||
           (std::same_as<W, RohfWaveFunction> &&
            requires { typename Result::PSA; }))
{
  const auto owner = reference_.SCF().Molecule().ResourceOwner();
  context.Require(bool(owner), ArrayErrorCode::kWorkspace);
  return CollectiveRun<Result, differentiate, hessian>(
             *this, context, scratch, orbital, checkpoint, amplitude_storage,
             coarsened, owner)
      .Execute();
}

}  // namespace autoqc

#endif  // AUTOQC_CC_MOLECULAR_DISTRIBUTED_HPP
