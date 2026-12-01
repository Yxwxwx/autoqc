#ifndef AUTOQC_SCF_CHECKPOINT_HPP
#define AUTOQC_SCF_CHECKPOINT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole.hpp"
#include "mol/mole_io.hpp"
#include "scf/driver.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/symmetry_state.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/checkpoint.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"
#include "utils/storage.hpp"

namespace autoqc {

template <class, class, class, class>
class BoundElectronicSCF;

#if defined(AUTOQC_USE_HDF5)

// v1..4: legacy; v5: ordinary point group; v6: spinor double-group snapshot.
inline std::uint64_t SCFCheckpointSchema(const AOFrame& frame, bool corrected,
                                         bool point_group = false,
                                         bool double_group = false) {
  ArrayRequire(!double_group || point_group, ArrayErrorCode::kLayout);
  if (point_group) {
    return double_group ? 6 : 5;
  }
  const bool rkb = frame.layout == AOFrameLayout::kRkb;
  return corrected ? (rkb ? 3U : 4U) : (rkb ? 2U : 1U);
}

template <class T>
auto SCFCheckpointArrays(std::size_t n, std::size_t channels,
                         const MoleInput::Payload& molecule,
                         std::size_t point_words = 0) {
  const std::array shape{channels, n, n};
  return std::array{
      CheckpointArray<std::uint64_t, 1>("scf_header", {24}),
      CheckpointArray<double, 1>("scf_report", {7}),
      CheckpointArray<std::uint64_t, 1>("mole_header", {8}),
      CheckpointArray<std::uint64_t, 1>("mole_words", {molecule.WordCount()}),
      CheckpointArray<double, 1>("mole_values", {molecule.ValueCount()}),
      CheckpointArray<T, 2>("overlap", {n, n}),
      CheckpointArray<T, 2>("hcore", {n, n}),
      CheckpointArray<T, 3>("density", shape),
      CheckpointArray<T, 3>("fock", shape),
      CheckpointArray<T, 3>("coefficients", shape),
      CheckpointArray<double, 2>("energies", {channels, n}),
      CheckpointArray<double, 2>("occupations", {channels, n}),
      CheckpointArray<double, 1>("scf_frame", {3}),
      CheckpointArray<double, 1>("scf_energy_correction", {2}),
      CheckpointArray<std::uint64_t, 1>("scf_point_group", {point_words})};
}

// Explicit serial I/O. The session controls the directory and retention;
// numerical methods do not perform hidden filesystem operations.
template <class T>
ScratchPath SaveSCFCheckpoint(ScratchSession& session,
                              const SCFResult<T>& result,
                              std::string_view name = "scf.chk",
                              std::uint64_t generation = 1,
                              std::size_t io_bytes = 4096) {
  StorageRequire(session.Scope() == StorageScope::kSerial,
                 StorageErrorCode::kSchema);
  const auto allocator = result.Molecule().GetAllocator();
  auto molecule = MoleInput::Payload::Pack(result.Molecule().View(), allocator,
                                           result.Molecule().MaxMemoryBytes());
  const auto n = result.Frame().dimension, channels = result.Channels();
  ArrayRequire(channels > 0 && channels <= 2 && result.Report().rank > 0 &&
                   result.Report().rank <= n,
               ArrayErrorCode::kLayout);
  const auto point_state = result.PointGroupState();
  const bool point_group = !point_state.Empty();
  if (point_state.IsDoubleGroup()) {
    point_state.ValidateOrbitals(
        result.Molecule(),
        [&](std::size_t h) { return result.Coefficients(h); },
        [&](std::size_t h, std::size_t j) { return result.Occupations(h)[j]; },
        allocator, result.Molecule().ResourceOwner()->AvailableBytes());
    point_state.ValidateEnergies(result.Energies());
  }
  const auto specs =
      SCFCheckpointArrays<T>(n, channels, molecule, point_state.Words().size());
  const bool rkb = result.Frame().layout == AOFrameLayout::kRkb;
  const auto& report = result.Report();
  ArrayRequire(std::isfinite(report.energy_correction) &&
                   (report.energy_corrected || report.energy_correction == 0),
               ArrayErrorCode::kLayout);
  const auto active = std::span(specs).first(
      point_group ? 15 : (report.energy_corrected ? 14 : (rkb ? 13 : 12)));
  CheckpointPlan plan(session, allocator, name, active);
  std::array<std::uint64_t, 24> header{
      0x415143534346,
      SCFCheckpointSchema(result.Frame(), report.energy_corrected, point_group,
                          point_state.IsDoubleGroup()),
      channels,
      n,
      report.rank,
      report.iterations,
      report.exact_fock_calls,
      report.converged};
  EncodeMoleDigest(result.Identity(), std::span(header).subspan(8, 4));
  EncodeMoleDigest(result.Frame().identity, std::span(header).subspan(12, 4));
  EncodeMoleDigest(result.Molecule().View().layout_hash,
                   std::span(header).subspan(16, 4));
  EncodeMoleDigest(result.Molecule().View().state_hash,
                   std::span(header).subspan(20, 4));
  std::array<double, 7> diagnostics{report.energy,
                                    report.energy_change,
                                    report.gradient_norm,
                                    report.density_change,
                                    report.electrons,
                                    report.orthogonality_error,
                                    as<double>(result.Frame().representation)};
  auto writer = plan.Begin(generation);
  try {
    const auto write = [&]<class U, std::size_t rank>(std::string_view key,
                                                      NDArray<U, rank> view) {
      IOPlan<std::remove_const_t<U>, rank> io(allocator, io_bytes);
      writer.WriteBlock(key, std::array<std::size_t, rank>{}, view, io);
    };
    write("scf_header", NDArray<std::uint64_t, 1>(header, {header.size()}));
    write("scf_report", NDArray<double, 1>(diagnostics, {diagnostics.size()}));
    if (report.energy_corrected || point_group) {
      const std::array correction{report.energy_correction,
                                  report.VariationalEnergy()};
      write("scf_energy_correction", NDArray<const double, 1>(correction, {2}));
    }
    if (rkb || report.energy_corrected || point_group) {
      std::array<double, 3> frame_definition{
          as<double>(result.Frame().representation),
          as<double>(result.Frame().layout),
          result.Frame().small_component_scale};
      write("scf_frame", NDArray<double, 1>(frame_definition, {3}));
    }
    write("mole_header", NDArray<std::uint64_t, 1>(molecule.header, {8}));
    write("mole_words", NDArray<std::uint64_t, 1>(molecule.words.Span(),
                                                  {molecule.WordCount()}));
    write("mole_values",
          NDArray<double, 1>(molecule.values.Span(), {molecule.ValueCount()}));
    write("overlap", result.Overlap());
    write("hcore", result.Hcore());
    const auto tensor = [&](NDArray<const T, 2> first) {
      return NDArray<const T, 3>(
          std::span(first.data(), ArrayMultiply(channels, ArrayMultiply(n, n))),
          {channels, n, n});
    };
    write("density", tensor(result.Density()));
    write("fock", tensor(result.Fock()));
    write("coefficients", tensor(result.Coefficients()));
    write("energies",
          NDArray<const double, 2>(
              std::span(result.Energies().data(), ArrayMultiply(channels, n)),
              {channels, n}));
    write("occupations",
          NDArray<const double, 2>(std::span(result.Occupations().data(),
                                             ArrayMultiply(channels, n)),
                                   {channels, n}));
    if (point_group) {
      write("scf_point_group",
            NDArray<const std::uint64_t, 1>(point_state.Words(),
                                            {point_state.Words().size()}));
    }
    writer.Commit();
  } catch (...) {
    writer.Abort();
    throw;
  }
  ScratchPath path;
  path.Assign(plan.Path());
  return path;
}

// Serial SDK save: retain a complete checkpoint in a unique run directory.
// The returned path owns its text; neither the result nor this session is kept.
template <class T>
ScratchPath SaveSCFCheckpoint(const SCFResult<T>& result,
                              std::string_view directory = ".",
                              std::string_view name = "scf.chk",
                              std::uint64_t generation = 1,
                              std::size_t io_bytes = 4096) {
  StorageRequire(CheckpointWriteAvailable(), StorageErrorCode::kUnavailable);
  StorageRequire(!directory.empty(), StorageErrorCode::kName);
  CheckStorageName(name);
  StorageRequire(name.size() <= 112, StorageErrorCode::kName);
  ArrayRequire(generation > 0, ArrayErrorCode::kLayout);
  (void)IOPlan<std::uint64_t, 1>::Query(io_bytes);
  (void)IOPlan<T, 3>::Query(io_bytes);
  Runtime runtime;
  ExecutionContext context(runtime);
  ScratchPath path;
  {
    ScratchPolicy policy;
    policy.max_files = 2;
    ScratchSession session(context, result.Molecule().GetAllocator(), directory,
                           "checkpoint", "scf", policy);
    path = SaveSCFCheckpoint(session, result, name, generation, io_bytes);
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
  return path;
}

// Collective output phase, called after Run has returned on every rank.
// Directory/name/generation and the numerical snapshot are supplied by root.
template <class T>
ScratchPath SaveSCFCheckpoint(ExecutionContext& context,
                              const SCFResult<T>& result,
                              std::string_view directory = ".",
                              std::string_view name = "scf.chk",
                              std::uint64_t generation = 1,
                              std::size_t io_bytes = 4096) {
  std::array<std::uint64_t, 16> identities{};
  EncodeMoleDigest(result.Identity(), std::span(identities).first(4));
  EncodeMoleDigest(result.Frame().identity,
                   std::span(identities).subspan(4, 4));
  EncodeMoleDigest(result.Molecule().View().layout_hash,
                   std::span(identities).subspan(8, 4));
  EncodeMoleDigest(result.Molecule().View().state_hash,
                   std::span(identities).subspan(12, 4));
  context.MatchWords(identities);
  context.MatchWords(std::array<std::uint64_t, 4>{
      ArrayMpiTypeTag<T>(), result.Frame().dimension, result.Channels(),
      result.Report().rank});
  ScratchPath path;
  std::array<char, 4096> text{};
  std::uint64_t length = 0;
  context.Validate([&] {
    ArrayRequire(result.Molecule().MaxMemoryBytes() <= context.MemoryLimit(),
                 ArrayErrorCode::kWorkspace);
  });
  CollectivePhase(context, [&] {
    if (context.Rank() == 0) {
      StorageRequire(CheckpointWriteAvailable(),
                     StorageErrorCode::kUnavailable);
      StorageRequire(!directory.empty(), StorageErrorCode::kName);
      ArrayRequire(generation > 0, ArrayErrorCode::kLayout);
      (void)IOPlan<std::uint64_t, 1>::Query(io_bytes);
      (void)IOPlan<T, 3>::Query(io_bytes);
      auto local = context.Local(context.Policy());
      {
        ScratchPolicy policy;
        policy.max_files = 2;
        ScratchSession session(local, result.Molecule().GetAllocator(),
                               directory, "checkpoint", "scf", policy);
        path = SaveSCFCheckpoint(session, result, name, generation, io_bytes);
        session.Finish(true);
      }
      local.Close();
      length = path.View().size();
      std::ranges::copy(path.View(), text.begin());
    }
  });
  context.Broadcast(std::span(&length, 1), 0);
  context.Validate(
      [&] { ArrayRequire(length < text.size(), ArrayErrorCode::kShape); });
  context.Broadcast(std::as_writable_bytes(std::span(text).first(length)), 0);
  context.Validate(
      [&] { path.Assign({text.data(), as<std::size_t>(length)}); });
  return path;
}

// An owning initial-density snapshot, not a newly converged SCF result. Exact
// restart requires the same scientific definition; cross-basis projection is
// a separate operation. Changed memory policy and numerical backend are
// allowed.
template <class T>
class SCFRestart {
 public:
  SCFRestart(const Mole& molecule, AOFrame frame, BasisDigest identity,
             std::size_t channels, std::string_view path,
             std::size_t io_bytes = 4096, bool energy_corrected = false,
             bool with_orbitals = false,
             std::span<const std::uint64_t> point_definition = {})
      : molecule_(std::in_place, molecule),
        identity_(identity),
        channels_(channels) {
    Runtime runtime;
    ExecutionContext context(runtime);
    ReadFrom(context, frame, path, io_bytes, energy_corrected, with_orbitals,
             point_definition);
    context.Close();
    runtime.Shutdown();
  }

  // Root alone reads HDF5. Every rank owns its snapshot after admission and
  // publication; no shared filesystem access is required on peers.
  SCFRestart(ExecutionContext& context, const Mole& molecule, AOFrame frame,
             BasisDigest identity, std::size_t channels, std::string_view path,
             std::size_t io_bytes = 4096, bool energy_corrected = false,
             bool with_orbitals = false,
             std::span<const std::uint64_t> point_definition = {})
      : identity_(identity), channels_(channels) {
    std::array<std::uint64_t, 16> identities{};
    EncodeMoleDigest(identity, std::span(identities).first(4));
    EncodeMoleDigest(frame.identity, std::span(identities).subspan(4, 4));
    EncodeMoleDigest(molecule.View().layout_hash,
                     std::span(identities).subspan(8, 4));
    EncodeMoleDigest(molecule.View().state_hash,
                     std::span(identities).subspan(12, 4));
    context.MatchWords(identities);
    context.MatchWords(std::array<std::uint64_t, 7>{
        ArrayMpiTypeTag<T>(), frame.dimension, channels, io_bytes,
        energy_corrected, with_orbitals, point_definition.size()});
    context.MatchWords(point_definition);
    CollectivePhase(context, [&] {
      ArrayRequire(channels > 0 && channels <= densities_.size(),
                   ArrayErrorCode::kShape);
      ArrayRequire(molecule.MaxMemoryBytes() <= context.MemoryLimit(),
                   ArrayErrorCode::kWorkspace);
      molecule_.emplace(molecule);
      ArrayRequire(
          frame == MakeAOFrame(Molecule().View(), frame.representation,
                               frame.layout, frame.small_component_scale),
          ArrayErrorCode::kLayout);
    });
    CollectivePhase(context, [&] {
      if (context.Rank() == 0) {
        auto local = context.Local(context.Policy());
        ReadFrom(local, frame, path, io_bytes, energy_corrected, with_orbitals,
                 point_definition);
        local.Close();
      }
    });
    std::array<std::uint64_t, 5> sizes{
        rank_, values_.Size(), coefficients_.Size(), occupations_.Size(),
        point_group_.Size()};
    context.Broadcast(std::span(sizes), 0);
    context.Validate([&] {
      const auto n = frame.dimension;
      const auto count = ArrayMultiply(channels, ArrayMultiply(n, n));
      const auto occupations = with_orbitals ? ArrayMultiply(channels, n) : 0;
      const auto point = point_definition.empty()
                             ? 0
                             : SCFPointGroupStorage::Words(n, channels);
      ArrayRequire(sizes[0] > 0 && sizes[0] <= n && sizes[1] == count &&
                       sizes[2] == (with_orbitals ? count : 0) &&
                       sizes[3] == occupations && sizes[4] == point,
                   ArrayErrorCode::kShape);
      auto bytes = ArrayMultiply(ArraySizeAdd(count, with_orbitals ? count : 0),
                                 sizeof(T));
      bytes = ArraySizeAdd(bytes, ArrayMultiply(occupations, sizeof(double)));
      bytes = ArraySizeAdd(bytes, ArrayMultiply(point, sizeof(std::uint64_t)));
      ArrayRequire(ArraySizeAdd(bytes, Molecule().LocalResourceBytes()) <=
                       Molecule().MaxMemoryBytes(),
                   ArrayErrorCode::kWorkspace);
      if (context.Rank() != 0) {
        const auto allocator = Molecule().GetAllocator();
        rank_ = as<std::size_t>(sizes[0]);
        values_ = GtoAllocate<T>(allocator, count);
        if (with_orbitals) {
          coefficients_ = GtoAllocate<T>(allocator, count);
          occupations_ = GtoAllocate<double>(allocator, occupations);
        }
        if (point) {
          point_group_ = GtoAllocate<std::uint64_t>(allocator, point);
        }
      }
    });
    context.Broadcast(values_.Span(), 0);
    context.Broadcast(coefficients_.Span(), 0);
    context.Broadcast(occupations_.Span(), 0);
    context.Broadcast(point_group_.Span(), 0);
    context.Validate([&] {
      const auto n = frame.dimension;
      for (std::size_t h = 0; h < channels; ++h) {
        densities_[h] = {frame,
                         NDArray<const T, 2>(
                             values_.Span().subspan(h * n * n, n * n), {n, n}),
                         DensitySymmetry::kHermitian};
      }
      if (!point_definition.empty()) {
        PointGroupState().RequireDefinition(point_definition);
      }
    });
  }
  SCFRestart(const SCFRestart&) = delete;
  SCFRestart& operator=(const SCFRestart&) = delete;
  ~SCFRestart() = default;
  const BasisDigest& Identity() const {
    return identity_;
  }
  SCFPointGroupStateView PointGroupState() const& {
    return {point_group_.Span(),          Frame(),   Identity(),
            Molecule().View().state_hash, channels_, rank_};
  }
  SCFPointGroupStateView PointGroupState() const&& = delete;
  std::span<const DensityView<T>> Densities() const& {
    return std::span(densities_).first(channels_);
  }
  std::span<const DensityView<T>> Densities() const&& = delete;
  const Mole& Molecule() const& {
    return molecule_->value;
  }
  const Mole& Molecule() const&& = delete;
  AOFrame Frame() const {
    return densities_[0].frame;
  }
  std::size_t Channels() const {
    return channels_;
  }
  NDArray<const T, 2> Coefficients(std::size_t channel = 0) const& {
    const auto n = Frame().dimension;
    ArrayRequire(channel < channels_ && coefficients_.Size() != 0,
                 ArrayErrorCode::kLayout);
    return {coefficients_.Span().subspan(channel * n * n, n * n), {n, n}};
  }
  std::span<const double> Occupations(std::size_t channel = 0) const& {
    ArrayRequire(channel < channels_ && occupations_.Size() != 0,
                 ArrayErrorCode::kLayout);
    return occupations_.Span().subspan(channel * Frame().dimension, rank_);
  }
  NDArray<const T, 2> Coefficients(std::size_t = 0) const&& = delete;
  std::span<const double> Occupations(std::size_t = 0) const&& = delete;

 private:
  struct Snapshot {
    explicit Snapshot(const Mole& source)
        : value(source.WithGeometry(source.View().centers, LengthUnit::kBohr)) {
    }
    Mole value;
  };
  void ReadFrom(ExecutionContext& context, AOFrame frame, std::string_view path,
                std::size_t io_bytes, bool energy_corrected, bool with_orbitals,
                std::span<const std::uint64_t> point_definition) {
    const auto& identity = identity_;
    const auto channels = channels_;
    ArrayRequire(
        point_definition.empty() ||
            (point_definition.size() == SCFPointGroupStorage::kHeaderWords &&
             SCFPointGroupStorage::ValidMagic(point_definition[0])),
        ArrayErrorCode::kLayout);
    ArrayRequire(channels > 0 && channels <= densities_.size(),
                 ArrayErrorCode::kShape);
    ArrayRequire(
        frame == MakeAOFrame(Molecule().View(), frame.representation,
                             frame.layout, frame.small_component_scale),
        ArrayErrorCode::kLayout);
    const auto allocator = Molecule().GetAllocator();
    const auto n = frame.dimension;
    const auto payload = MoleInput::Payload::Pack(Molecule().View(), allocator,
                                                  Molecule().MaxMemoryBytes());
    const bool expected_point = !point_definition.empty();
    const auto specs = SCFCheckpointArrays<T>(
        n, channels, payload,
        expected_point ? SCFPointGroupStorage::Words(n, channels) : 0);
    const bool rkb = frame.layout == AOFrameLayout::kRkb;
    const auto active = std::span(specs).first(
        expected_point ? 15 : (energy_corrected ? 14 : (rkb ? 13 : 12)));
    {
      CheckpointReader reader(
          context, allocator, path, active, {}, 0, {}, nullptr,
          expected_point ? CheckpointReadMode::kDiscoverShapes
                         : CheckpointReadMode::kExact);
      try {
        std::array<std::uint64_t, 24> header{};
        IOPlan<std::uint64_t, 1> metadata_io(allocator, io_bytes);
        reader.ReadBlockInto("scf_header", {0},
                             NDArray<std::uint64_t, 1>(header, {24}),
                             metadata_io);
        const bool point_group = header[1] == 5 || header[1] == 6;
        const auto entries = reader.Entries();
        ArrayRequire(
            entries.size() ==
                (point_group ? 15U
                             : (energy_corrected ? 14U : (rkb ? 13U : 12U))),
            ArrayErrorCode::kLayout);
        for (std::size_t i = 0; i < entries.size(); ++i) {
          ArrayRequire(entries[i].shape == specs[i].shape,
                       ArrayErrorCode::kShape);
        }
        ArrayRequire(
            header[0] == 0x415143534346 &&
                ((point_group && expected_point &&
                  header[1] ==
                      (point_definition[0] == SCFPointGroupStorage::kDoubleMagic
                           ? 6U
                           : 5U)) ||
                 header[1] == SCFCheckpointSchema(frame, energy_corrected)) &&
                header[2] == channels && header[3] == n && header[4] > 0 &&
                header[4] <= n && header[7] <= 1 &&
                DecodeMoleDigest(std::span(header).subspan(8, 4)) == identity &&
                DecodeMoleDigest(std::span(header).subspan(12, 4)) ==
                    frame.identity &&
                DecodeMoleDigest(std::span(header).subspan(16, 4)) ==
                    Molecule().View().layout_hash &&
                DecodeMoleDigest(std::span(header).subspan(20, 4)) ==
                    Molecule().View().state_hash,
            ArrayErrorCode::kLayout);
        rank_ = as<std::size_t>(header[4]);
        if (energy_corrected || point_group) {
          std::array<double, 2> correction{};
          IOPlan<double, 1> correction_io(allocator, io_bytes);
          reader.ReadBlockInto("scf_energy_correction", {0},
                               NDArray<double, 1>(correction, {2}),
                               correction_io);
          ArrayRequire(
              std::isfinite(correction[0]) && std::isfinite(correction[1]),
              ArrayErrorCode::kNumeric);
          ArrayRequire(energy_corrected || correction[0] == 0,
                       ArrayErrorCode::kLayout);
        }
        if (rkb || energy_corrected || point_group) {
          std::array<double, 3> definition{};
          IOPlan<double, 1> frame_io(allocator, io_bytes);
          reader.ReadBlockInto("scf_frame", {0},
                               NDArray<double, 1>(definition, {3}), frame_io);
          ArrayRequire(definition[0] == as<double>(frame.representation) &&
                           definition[1] == as<double>(frame.layout) &&
                           definition[2] == frame.small_component_scale,
                       ArrayErrorCode::kLayout);
        }
        values_ = GtoAllocate<T>(allocator,
                                 ArrayMultiply(channels, ArrayMultiply(n, n)));
        IOPlan<T, 3> io(allocator, io_bytes);
        reader.ReadBlockInto("density", {0, 0, 0},
                             NDArray<T, 3>(values_.Span(), {channels, n, n}),
                             io);
        if (with_orbitals) {
          coefficients_ = GtoAllocate<T>(allocator, values_.Size());
          occupations_ =
              GtoAllocate<double>(allocator, ArrayMultiply(channels, n));
          reader.ReadBlockInto(
              "coefficients", {0, 0, 0},
              NDArray<T, 3>(coefficients_.Span(), {channels, n, n}), io);
          IOPlan<double, 2> occupation_io(allocator, io_bytes);
          reader.ReadBlockInto(
              "occupations", {0, 0},
              NDArray<double, 2>(occupations_.Span(), {channels, n}),
              occupation_io);
          for (auto value : coefficients_.Span()) {
            ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
          }
          for (double value : occupations_.Span()) {
            ArrayRequire(std::isfinite(value) && value >= 0 && value <= 2,
                         ArrayErrorCode::kNumeric);
          }
        }
        for (std::size_t h = 0; h < channels; ++h) {
          densities_[h] = {
              frame,
              NDArray<const T, 2>(values_.Span().subspan(h * n * n, n * n),
                                  {n, n}),
              DensitySymmetry::kHermitian};
          SCFCheckHermitian(densities_[h].matrix);
        }
        if (point_group) {
          point_group_ = GtoAllocate<std::uint64_t>(
              allocator, SCFPointGroupStorage::Words(n, channels));
          reader.ReadBlockInto("scf_point_group", {0},
                               NDArray<std::uint64_t, 1>(point_group_.Span(),
                                                         {point_group_.Size()}),
                               metadata_io);
          const auto point = PointGroupState();
          point.RequireDefinition(point_definition);
          if (point.IsDoubleGroup()) {
            auto values = GtoAllocate<double>(allocator, n);
            IOPlan<double, 2> energy_io(allocator, io_bytes);
            reader.ReadBlockInto("energies", {0, 0},
                                 NDArray<double, 2>(values.Span(), {1, n}),
                                 energy_io);
            point.ValidateEnergies(values.Span().first(rank_));
          }
          if (with_orbitals) {
            point.ValidateOrbitals(
                Molecule(), [&](std::size_t h) { return Coefficients(h); },
                [&](std::size_t h, std::size_t j) { return Occupations(h)[j]; },
                allocator, Molecule().ResourceOwner()->AvailableBytes());
          }
        }
        reader.Close();
      } catch (...) {
        reader.Close();
        throw;
      }
    }
  }
  std::optional<Snapshot> molecule_;
  BasisDigest identity_;
  std::size_t channels_, rank_ = 0;
  Buffer<T> values_, coefficients_;
  Buffer<double> occupations_;
  Buffer<std::uint64_t> point_group_;
  std::array<DensityView<T>, 2> densities_;
};

template <class Derived, LapackScalar T, class OneBody = NonrelativisticOneBody>
SCFRestart<T> LoadSCFCheckpoint(const HartreeFock<Derived, T>& method,
                                std::string_view path,
                                std::size_t io_bytes = 4096,
                                const OneBody& one_body = {},
                                bool with_orbitals = false) {
  const auto& derived = static_cast<const Derived&>(method);
  const bool corrected = SCFHasEnergyCorrection(derived, one_body);
  const auto definition = SCFPointGroupDefinition(one_body);
  return {method.Molecule(),
          method.FrameFor(one_body),
          one_body.Identity(method.Identity()),
          method.Channels(),
          path,
          io_bytes,
          corrected,
          with_orbitals,
          std::span<const std::uint64_t>(definition)};
}

template <class H, class W, class Backend, class Model>
SCFRestart<typename Backend::Scalar> LoadSCFCheckpoint(
    const BoundElectronicSCF<H, W, Backend, Model>& method,
    std::string_view path, std::size_t io_bytes = 4096,
    bool with_orbitals = false) {
  const auto definition = SCFPointGroupDefinition(method.HamiltonianModel());
  return {method.Molecule(),
          method.Frame(),
          method.Identity(),
          method.Channels(),
          path,
          io_bytes,
          method.HasEnergyCorrection(),
          with_orbitals,
          std::span<const std::uint64_t>(definition)};
}

template <class Derived, LapackScalar T, class OneBody = NonrelativisticOneBody>
SCFRestart<T> LoadSCFCheckpoint(ExecutionContext& context,
                                const HartreeFock<Derived, T>& method,
                                std::string_view path,
                                std::size_t io_bytes = 4096,
                                const OneBody& one_body = {},
                                bool with_orbitals = false) {
  AOFrame frame;
  BasisDigest identity;
  bool corrected = false;
  decltype(SCFPointGroupDefinition(one_body)) definition{};
  CollectivePhase(context, [&] {
    const auto& derived = static_cast<const Derived&>(method);
    corrected = SCFHasEnergyCorrection(derived, one_body);
    frame = method.FrameFor(one_body);
    identity = one_body.Identity(method.Identity());
    definition = SCFPointGroupDefinition(one_body);
  });
  return {context,
          method.Molecule(),
          frame,
          identity,
          method.Channels(),
          path,
          io_bytes,
          corrected,
          with_orbitals,
          std::span<const std::uint64_t>(definition)};
}

template <class H, class W, class Backend, class Model>
SCFRestart<typename Backend::Scalar> LoadSCFCheckpoint(
    ExecutionContext& context,
    const BoundElectronicSCF<H, W, Backend, Model>& method,
    std::string_view path, std::size_t io_bytes = 4096,
    bool with_orbitals = false) {
  AOFrame frame;
  BasisDigest identity;
  bool corrected = false;
  decltype(SCFPointGroupDefinition(method.HamiltonianModel())) definition{};
  CollectivePhase(context, [&] {
    frame = method.Frame();
    identity = method.Identity();
    corrected = method.HasEnergyCorrection();
    definition = SCFPointGroupDefinition(method.HamiltonianModel());
  });
  return {context,
          method.Molecule(),
          frame,
          identity,
          method.Channels(),
          path,
          io_bytes,
          corrected,
          with_orbitals,
          std::span<const std::uint64_t>(definition)};
}

// Orbital-only snapshot discovered from one complete checkpoint generation.
// Its own explicit resource lease protects the decoded basis and C/occupations.
// It is an initial guess, not an identity-checked exact-density restart.
template <LapackScalar T>
class SCFCheckpointOrbitals {
 public:
  explicit SCFCheckpointOrbitals(std::string_view path,
                                 std::size_t max_memory = kDefaultMoleMaxMemory,
                                 std::size_t io_bytes = 4096)
      : resources_(AcquireDefaultResources()),
        budget_(resources_->GetAllocator(), MoleMemoryBytes(max_memory)) {
    const auto allocator = budget_.GetAllocator();
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      MoleInput::Payload payload;
      const auto prototypes = SCFCheckpointArrays<T>(0, 0, payload);
      CheckpointReader reader(context, allocator, path, prototypes, {}, 0, {},
                              nullptr, CheckpointReadMode::kDiscoverShapes);
      try {
        const auto entries = reader.Entries();
        ArrayRequire(entries.size() >= 12 && entries.size() <= 15 &&
                         entries[0].shape[0] == 24 &&
                         entries[1].shape[0] == 7 && entries[2].shape[0] == 8,
                     ArrayErrorCode::kLayout);
        std::array<std::uint64_t, 24> header{};
        std::array<double, 7> report{};
        IOPlan<std::uint64_t, 1> words(allocator, io_bytes);
        IOPlan<double, 1> real(allocator, io_bytes);
        reader.ReadBlockInto("scf_header", {0},
                             NDArray<std::uint64_t, 1>(header, {24}), words);
        reader.ReadBlockInto("scf_report", {0}, NDArray<double, 1>(report, {7}),
                             real);
        reader.ReadBlockInto("mole_header", {0},
                             NDArray<std::uint64_t, 1>(payload.header, {8}),
                             words);
        ArrayRequire(
            header[0] == 0x415143534346 && header[1] >= 1 && header[1] <= 6 &&
                header[2] > 0 && header[2] <= 2 && header[3] > 0 &&
                header[4] > 0 && header[4] <= header[3] && header[7] <= 1 &&
                entries.size() == (header[1] < 3 ? 11 + header[1]
                                                 : (header[1] >= 5 ? 15 : 14)),
            ArrayErrorCode::kLayout);
        channels_ = MoleInputSize(header[2]);
        const auto n = MoleInputSize(header[3]);
        rank_ = MoleInputSize(header[4]);
        identity_ = DecodeMoleDigest(std::span(header).subspan(8, 4));
        const auto expected = SCFCheckpointArrays<T>(
            n, channels_, payload,
            header[1] >= 5 ? SCFPointGroupStorage::Words(n, channels_) : 0);
        for (std::size_t i = 0; i < entries.size(); ++i) {
          ArrayRequire(entries[i].shape == expected[i].shape,
                       ArrayErrorCode::kShape);
        }
        const auto available = [&] {
          return MoleMemoryBytes(max_memory) - budget_.Stats().live_bytes;
        };
        payload.Allocate(allocator, available());
        reader.ReadBlockInto("mole_words", {0},
                             NDArray<std::uint64_t, 1>(payload.words.Span(),
                                                       {payload.WordCount()}),
                             words);
        reader.ReadBlockInto(
            "mole_values", {0},
            NDArray<double, 1>(payload.values.Span(), {payload.ValueCount()}),
            real);
        const auto decode_limit = ArraySizeAdd(available(), payload.Bytes());
        molecule_.emplace(std::move(payload), allocator, decode_limit);
        payload = {};
        const auto mol = molecule_->View();
        ArrayRequire(mol.layout_hash == DecodeMoleDigest(
                                            std::span(header).subspan(16, 4)) &&
                         mol.state_hash ==
                             DecodeMoleDigest(std::span(header).subspan(20, 4)),
                     ArrayErrorCode::kLayout);
        ArrayRequire(std::isfinite(report[6]) && report[6] >= 0 &&
                         report[6] <= 2 && report[6] == std::floor(report[6]),
                     ArrayErrorCode::kLayout);
        auto representation = as<AoRepresentation>(report[6]);
        auto layout = AOFrameLayout::kNative;
        double scale = 1.;
        if (header[1] >= 2) {
          std::array<double, 3> definition{};
          reader.ReadBlockInto("scf_frame", {0},
                               NDArray<double, 1>(definition, {3}), real);
          const bool native = header[1] >= 4 && header[1] != 6;
          const auto native_layout = as<double>(AOFrameLayout::kNative);
          const auto rkb_layout = as<double>(AOFrameLayout::kRkb);
          const bool valid_layout =
              header[1] == 6
                  ? (definition[1] == native_layout ||
                     definition[1] == rkb_layout)
                  : (native ? (definition[1] == native_layout ||
                               definition[1] ==
                                   as<double>(AOFrameLayout::kSpinStacked))
                            : definition[1] == rkb_layout);
          ArrayRequire(definition[0] == report[6] && valid_layout &&
                           std::isfinite(definition[2]) && definition[2] > 0 &&
                           (definition[1] == rkb_layout || definition[2] == 1),
                       ArrayErrorCode::kLayout);
          layout = as<AOFrameLayout>(definition[1]);
          scale = definition[2];
        } else if (representation == AoRepresentation::kSpherical &&
                   n == ArrayMultiply(2, mol.layout.counts.nao[1])) {
          layout = AOFrameLayout::kSpinStacked;
        }
        frame_ = MakeAOFrame(mol, representation, layout, scale);
        ArrayRequire(frame_.dimension == n &&
                         frame_.identity ==
                             DecodeMoleDigest(std::span(header).subspan(12, 4)),
                     ArrayErrorCode::kLayout);
        const auto count = ArrayMultiply(channels_, ArrayMultiply(n, n));
        coefficients_ = GtoAllocate<T>(allocator, count);
        occupations_ =
            GtoAllocate<double>(allocator, ArrayMultiply(channels_, n));
        IOPlan<T, 3> io(allocator, io_bytes);
        IOPlan<double, 2> occ_io(allocator, io_bytes);
        reader.ReadBlockInto(
            "coefficients", {0, 0, 0},
            NDArray<T, 3>(coefficients_.Span(), {channels_, n, n}), io);
        reader.ReadBlockInto(
            "occupations", {0, 0},
            NDArray<double, 2>(occupations_.Span(), {channels_, n}), occ_io);
        for (auto value : coefficients_.Span()) {
          ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
        }
        double electrons = 0;
        for (std::size_t i = 0; i < occupations_.Size(); ++i) {
          const auto value = occupations_.Span()[i];
          ArrayRequire(std::isfinite(value) && value >= 0 && value <= 2 &&
                           (i % n < rank_ || value == 0),
                       ArrayErrorCode::kNumeric);
          electrons += value;
        }
        ArrayRequire(std::abs(electrons - as<double>(mol.electrons)) <=
                         1e-10 * std::max(1., electrons),
                     ArrayErrorCode::kNumeric);
        if (header[1] >= 5) {
          point_group_ = GtoAllocate<std::uint64_t>(
              allocator, SCFPointGroupStorage::Words(n, channels_));
          reader.ReadBlockInto("scf_point_group", {0},
                               NDArray<std::uint64_t, 1>(point_group_.Span(),
                                                         {point_group_.Size()}),
                               words);
          const auto point = PointGroupState();
          ArrayRequire(point.IsDoubleGroup() == (header[1] == 6),
                       ArrayErrorCode::kLayout);
          if (point.IsDoubleGroup()) {
            auto values = GtoAllocate<double>(allocator, n);
            IOPlan<double, 2> energy_io(allocator, io_bytes);
            reader.ReadBlockInto("energies", {0, 0},
                                 NDArray<double, 2>(values.Span(), {1, n}),
                                 energy_io);
            point.ValidateEnergies(values.Span().first(rank_));
          }
          point.ValidateOrbitals(
              Molecule(), [&](std::size_t h) { return Coefficients(h); },
              [&](std::size_t h, std::size_t j) { return Occupations(h)[j]; },
              allocator, available());
        }
        reader.Close();
      } catch (...) {
        reader.Close();
        throw;
      }
    }
    context.Close();
    runtime.Shutdown();
  }
  SCFCheckpointOrbitals(const SCFCheckpointOrbitals&) = delete;
  SCFCheckpointOrbitals& operator=(const SCFCheckpointOrbitals&) = delete;
  ~SCFCheckpointOrbitals() = default;
  const Mole& Molecule() const& {
    return molecule_->Molecule();
  }
  const Mole& Molecule() const&& = delete;
  const AOFrame& Frame() const {
    return frame_;
  }
  const BasisDigest& Identity() const {
    return identity_;
  }
  SCFPointGroupStateView PointGroupState() const& {
    return {point_group_.Span(),          Frame(),   Identity(),
            Molecule().View().state_hash, channels_, rank_};
  }
  SCFPointGroupStateView PointGroupState() const&& = delete;
  std::size_t Channels() const {
    return channels_;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().live_bytes);
  }
  NDArray<const T, 2> Coefficients(std::size_t channel = 0) const& {
    ArrayRequire(channel < channels_, ArrayErrorCode::kBounds);
    const auto n = frame_.dimension;
    return {coefficients_.Span().subspan(channel * n * n, n * n), {n, n}};
  }
  std::span<const double> Occupations(std::size_t channel = 0) const& {
    ArrayRequire(channel < channels_, ArrayErrorCode::kBounds);
    return occupations_.Span().subspan(channel * frame_.dimension, rank_);
  }
  NDArray<const T, 2> Coefficients(std::size_t = 0) const&& = delete;
  std::span<const double> Occupations(std::size_t = 0) const&& = delete;

 private:
  DefaultResourceLease resources_;
  BudgetAllocator<> budget_;
  std::optional<MoleInput> molecule_;
  AOFrame frame_;
  BasisDigest identity_;
  std::size_t channels_ = 0, rank_ = 0;
  Buffer<T> coefficients_;
  Buffer<double> occupations_;
  Buffer<std::uint64_t> point_group_;
};

template <LapackScalar T = double>
SCFCheckpointOrbitals<T> LoadSCFOrbitals(
    std::string_view path, std::size_t max_memory = kDefaultMoleMaxMemory,
    std::size_t io_bytes = 4096) {
  return SCFCheckpointOrbitals<T>(path, max_memory, io_bytes);
}

template <class Derived, LapackScalar T, class OneBody = NonrelativisticOneBody>
SCFRestart<T> LoadSCFOrbitals(const HartreeFock<Derived, T>& source,
                              std::string_view path,
                              std::size_t io_bytes = 4096,
                              const OneBody& one_body = {}) {
  return LoadSCFCheckpoint(source, path, io_bytes, one_body, true);
}

template <class H, class W, class Backend, class Model>
SCFRestart<typename Backend::Scalar> LoadSCFOrbitals(
    const BoundElectronicSCF<H, W, Backend, Model>& source,
    std::string_view path, std::size_t io_bytes = 4096) {
  return LoadSCFCheckpoint(source, path, io_bytes, true);
}

template <class Derived, LapackScalar T, class OneBody = NonrelativisticOneBody>
SCFRestart<T> LoadSCFOrbitals(ExecutionContext& context,
                              const HartreeFock<Derived, T>& source,
                              std::string_view path,
                              std::size_t io_bytes = 4096,
                              const OneBody& one_body = {}) {
  return LoadSCFCheckpoint(context, source, path, io_bytes, one_body, true);
}

template <class H, class W, class Backend, class Model>
SCFRestart<typename Backend::Scalar> LoadSCFOrbitals(
    ExecutionContext& context,
    const BoundElectronicSCF<H, W, Backend, Model>& source,
    std::string_view path, std::size_t io_bytes = 4096) {
  return LoadSCFCheckpoint(context, source, path, io_bytes, true);
}

#endif

}  // namespace autoqc
#endif  // AUTOQC_SCF_CHECKPOINT_HPP
