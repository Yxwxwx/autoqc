#ifndef AUTOQC_MP_CHECKPOINT_HPP
#define AUTOQC_MP_CHECKPOINT_HPP

#include "mp/distributed.hpp"

#if defined(AUTOQC_USE_HDF5)
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <memory_resource>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "mol/mole_io.hpp"
#if __has_include("mp/distributed_kernels.hpp")
#include "mp/series_orbital.hpp"
#endif
#include "utils/checkpoint.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// Logical checkpoint schema. All words have a portable unsigned representation.
enum class RMP2CheckpointField : std::size_t {
  kMagic,
  kSchema,
  kScalar,
  kFrozen,
  kOccupied,
  kVirtual,
  kScale,
  kReferenceEnergy,
  kCorrelationEnergy,
  kImaginaryEnergy,
  kResidual,
  kReferenceDigest,
  kPayloadDigest = 15,
  kCount = 19
};

using RMP2CheckpointHeader =
    std::array<std::uint64_t,
               static_cast<std::size_t>(RMP2CheckpointField::kCount)>;

static constexpr std::size_t RMP2CheckpointIndex(RMP2CheckpointField field) {
  return static_cast<std::size_t>(field);
}

template <LapackScalar T>
static void HashMPCheckpointValue(BasisHash& hash, T value) {
  hash.Word(std::bit_cast<std::uint64_t>(std::real(value)));
  if constexpr (!std::same_as<T, double>) {
    hash.Word(std::bit_cast<std::uint64_t>(std::imag(value)));
  }
}

template <LapackScalar T>
static RMP2CheckpointHeader RMP2CheckpointReference(const SCFResult<T>& scf,
                                                    std::size_t frozen,
                                                    double scale,
                                                    std::size_t byte_limit) {
  const auto& molecule = scf.Molecule();
  const auto frame = scf.Frame();
  ArrayRequire(
      scf.Channels() == 1 &&
          frame == MakeAOFrame(molecule.View(), AoRepresentation::kSpherical),
      ArrayErrorCode::kLayout);
  ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
  const auto rank = scf.Report().rank;
  ArrayRequire(ArrayMultiply(rank, sizeof(std::size_t)) <= byte_limit,
               ArrayErrorCode::kWorkspace);
  auto columns = GtoAllocate<std::size_t>(molecule.GetAllocator(), rank);
  const auto [no, nv] = SelectRestrictedCorrelatedColumns(
      scf.Occupations(), frozen, columns.Span());
  BasisHash hash;
  hash.Text("RMP2/chemist-ia-jb/ordered-owner-rows/v1");
  for (const auto& digest :
       {scf.Identity(), frame.identity, molecule.View().state_hash}) {
    for (auto word : digest) {
      hash.Byte(word);
    }
  }
  const auto c = scf.Coefficients();
  for (const auto col : columns.Span().first(ArraySizeAdd(no, nv))) {
    hash.Word(col);
    HashMPCheckpointValue(hash, scf.Energies()[col]);
    for (std::size_t row = 0; row < frame.dimension; ++row) {
      HashMPCheckpointValue(hash, c.At({row, col}));
    }
  }
  RMP2CheckpointHeader words{0x4151524d5032,
                             1,
                             ArrayMpiTypeTag<T>(),
                             frozen,
                             no,
                             nv,
                             std::bit_cast<std::uint64_t>(scale),
                             std::bit_cast<std::uint64_t>(scf.Report().energy)};
  EncodeMoleDigest(
      hash.Finish(),
      std::span(words).subspan(
          RMP2CheckpointIndex(RMP2CheckpointField::kReferenceDigest), 4));
  return words;
}

template <LapackScalar T, std::size_t rank>
static std::array<std::uint64_t, 4> RMP2CheckpointPayloadDigest(
    ExecutionContext& context, std::span<const std::uint64_t> prefix,
    GlobalArrayView<const T, rank> value) {
  std::array<std::uint64_t, 4> local{}, global{};
  context.Validate([&] {
    const auto& shape = value.Descriptor();
    for (std::size_t i = 0; i < shape.LocalTileCount(); ++i) {
      const auto tile = shape.LocalTileId(i);
      BasisHash hash;
      hash.Word(shape.TileOrigin(tile)[0]);
      const auto lease = value.LocalTile(tile);
      for (const auto x : lease.View().Storage()) {
        ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
        HashMPCheckpointValue(hash, x);
      }
      std::array<std::uint64_t, 4> digest{};
      EncodeMoleDigest(hash.Finish(), digest);
      for (std::size_t j = 0; j < local.size(); ++j) {
        local[j] ^= digest[j];
      }
    }
  });
  // The same occupied-row tiles retain their identity at every rank count.
  for (int owner = 0; owner < context.Size(); ++owner) {
    auto digest = local;
    context.Broadcast(std::span(digest), owner);
    for (std::size_t j = 0; j < global.size(); ++j) {
      global[j] ^= digest[j];
    }
  }
  BasisHash hash;
  for (auto word : prefix) {
    hash.Word(word);
  }
  for (auto word : global) {
    hash.Word(word);
  }
  EncodeMoleDigest(hash.Finish(), global);
  return global;
}

static constexpr std::size_t kRMP2CheckpointTransferBytes = 64 * 1024;

static constexpr std::size_t RMP2CheckpointCacheBytes() {
  constexpr HdfCacheLimits cache;
  return cache.chunk_bytes + cache.metadata_bytes + cache.sieve_bytes;
}

static std::size_t RMP2CheckpointAvailable(const Mole& molecule,
                                           const ExecutionContext& context) {
  const auto process = AcquireDefaultResources();
  const auto used = process->Limit() - process->AvailableBytes();
  const auto limit = context.MemoryLimit();
  return std::min(molecule.ResourceOwner()->AvailableBytes(),
                  limit - std::min(limit, used));
}

template <LapackScalar T>
static auto RMP2CheckpointArrays(std::array<std::size_t, 2> shape) {
  return std::array{CheckpointArray<std::uint64_t, 1>(
                        "rmp2_header", {RMP2CheckpointHeader{}.size()}),
                    CheckpointArray<T, 2>("amplitudes", shape)};
}

static std::size_t RMP2CheckpointRoom(const Mole& molecule,
                                      const ExecutionContext& context,
                                      std::size_t payload_bytes = 0,
                                      std::size_t entries = 2) {
  // The bounded transfer is shared in time between metadata and amplitudes.
  const auto fixed = ArraySizeAdd(
      payload_bytes, RMP2CheckpointCacheBytes() +
                         ArrayMultiply(entries, sizeof(CheckpointEntry)) +
                         sizeof(ScratchPath));
  const auto available = RMP2CheckpointAvailable(molecule, context);
  ArrayRequire(
      available >= ArraySizeAdd(fixed, sizeof(std::complex<double>) * 2),
      ArrayErrorCode::kWorkspace);
  return std::min(kRMP2CheckpointTransferBytes, available - fixed);
}

template <class Reference>
ScratchPath RestrictedMP2Method<Reference>::SaveCheckpoint(
    ScratchSession& session, const DistributedMP2Result<T>& result,
    std::string_view name, std::uint64_t generation) const {
  auto& context = session.Context();
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto owner = molecule.ResourceOwner();
  const auto allocator = molecule.GetAllocator();
  const auto tensor = result.Amplitudes();
  RMP2CheckpointHeader header{};
  std::size_t local_room = 0;
  context.Validate([&] {
    reference_.Validate();
    const auto& r = result.Report();
    ArrayRequire(session.Scope() != StorageScope::kRankLocal && r.converged &&
                     &tensor.Descriptor().Context() == &context,
                 ArrayErrorCode::kLayout);
    const auto available = RMP2CheckpointAvailable(molecule, context);
    header = RMP2CheckpointReference(
        scf, frozen_core_, reference_.HamiltonianModel().CoulombScale(),
        available);
    ArrayRequire(
        header == RMP2CheckpointReference(result.Reference(), r.frozen_core,
                                          result.coulomb_scale_, available),
        ArrayErrorCode::kLayout);
    const auto layout = RestrictedMP2AmplitudeLayout(r.occupied, r.virtuals);
    ArrayRequire(
        tensor.Descriptor().Shape() == layout.shape &&
            tensor.Descriptor().Distribution() == layout.distribution &&
            r.occupied ==
                header[RMP2CheckpointIndex(RMP2CheckpointField::kOccupied)] &&
            r.virtuals ==
                header[RMP2CheckpointIndex(RMP2CheckpointField::kVirtual)],
        ArrayErrorCode::kLayout);
    header[RMP2CheckpointIndex(RMP2CheckpointField::kCorrelationEnergy)] =
        std::bit_cast<std::uint64_t>(r.correlation_energy);
    header[RMP2CheckpointIndex(RMP2CheckpointField::kImaginaryEnergy)] =
        std::bit_cast<std::uint64_t>(r.imaginary_energy);
    header[RMP2CheckpointIndex(RMP2CheckpointField::kResidual)] =
        std::bit_cast<std::uint64_t>(r.residual_norm);
    local_room = RMP2CheckpointRoom(molecule, context);
  });
  context.MatchWords(header);
  const auto digest = RMP2CheckpointPayloadDigest(
      context, std::span(header).first(header.size() - 4), tensor);
  std::ranges::copy(digest, header.end() - digest.size());
  const auto io_bytes =
      kRMP2CheckpointTransferBytes -
      context.MaxCount(kRMP2CheckpointTransferBytes - local_room);
  using Reserve = decltype(owner->ReserveExternalBytes(0));
  std::optional<Reserve> cache;
  context.Validate([&] {
    cache.emplace(owner->ReserveExternalBytes(RMP2CheckpointCacheBytes()));
  });
  const auto specs = RMP2CheckpointArrays<T>(tensor.Descriptor().Shape());
  CheckpointPlan plan(session, allocator, name, specs, HdfBackend::kAuto, true);
  auto writer = plan.Begin(generation);
  try {
    {
      IOPlan<std::uint64_t, 1> io(context, allocator, io_bytes);
      const auto data =
          std::span(header).first(context.Rank() == 0 ? header.size() : 0);
      writer.WriteBlock("rmp2_header", {},
                        NDArray<std::uint64_t, 1>(data, {data.size()}), io);
    }
    IOPlan<T, 2> io(context, allocator, io_bytes);
    writer.WriteArray("amplitudes", tensor, io);
    writer.Commit();
  } catch (...) {
    writer.Abort();
    plan.DiscardStaging();
    throw;
  }
  ScratchPath path;
  path.Assign(plan.Path());
  return path;
}

template <class Reference>
DistributedMP2Result<typename RestrictedMP2Method<Reference>::T>
RestrictedMP2Method<Reference>::LoadCheckpoint(ExecutionContext& context,
                                               std::string_view path,
                                               std::uint64_t generation) const {
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto owner = molecule.ResourceOwner();
  const auto allocator = molecule.GetAllocator();
  GlobalArraySpec<2> layout;
  RMP2CheckpointHeader expected{};
  MP2Report report;
  double scale = 0.;
  std::size_t local_room = 0, payload = 0;
  context.Validate([&] {
    reference_.Validate();
    scale = reference_.HamiltonianModel().CoulombScale();
    expected = RMP2CheckpointReference(
        scf, frozen_core_, scale, RMP2CheckpointAvailable(molecule, context));
    report.frozen_core = frozen_core_;
    report.occupied =
        expected[RMP2CheckpointIndex(RMP2CheckpointField::kOccupied)];
    report.virtuals =
        expected[RMP2CheckpointIndex(RMP2CheckpointField::kVirtual)];
    layout = RestrictedMP2AmplitudeLayout(report.occupied, report.virtuals);
    payload = GlobalArray<T, 2>::Query(context, layout).TotalBytes();
    local_room = RMP2CheckpointRoom(molecule, context, payload);
  });
  context.MatchWords(expected);
  const auto io_bytes =
      kRMP2CheckpointTransferBytes -
      context.MaxCount(kRMP2CheckpointTransferBytes - local_room);
  using Reserve = decltype(owner->ReserveExternalBytes(0));
  std::optional<Reserve> cache;
  context.Validate([&] {
    cache.emplace(owner->ReserveExternalBytes(RMP2CheckpointCacheBytes()));
  });
  const auto specs = RMP2CheckpointArrays<T>(layout.shape);
  const bool shared = context.Size() > 1;
  const HdfStoragePolicy policy{
      .scope = shared ? StorageScope::kShared : StorageScope::kSerial,
      .allow_root_streaming = shared,
      .shared_path = shared};
  CheckpointReader reader(context, allocator, path, specs, policy, generation);
  auto result = [&] {
    try {
      RMP2CheckpointHeader header{};
      {
        IOPlan<std::uint64_t, 1> io(context, allocator, io_bytes);
        auto data =
            std::span(header).first(context.Rank() == 0 ? header.size() : 0);
        reader.ReadBlockInto("rmp2_header", {},
                             NDArray<std::uint64_t, 1>(data, {data.size()}),
                             io);
      }
      context.Broadcast(std::span(header), 0);
      const auto matches = [&](std::size_t start, std::size_t count) {
        return std::ranges::equal(std::span(header).subspan(start, count),
                                  std::span(expected).subspan(start, count));
      };
      context.Require(
          matches(0, 8) && matches(RMP2CheckpointIndex(
                                       RMP2CheckpointField::kReferenceDigest),
                                   4),
          ArrayErrorCode::kLayout);
      GlobalArray<T, 2> amplitudes(context, allocator, layout, payload);
      {
        IOPlan<T, 2> io(context, allocator, io_bytes);
        reader.ReadArrayInto("amplitudes", amplitudes.Handle(), io);
      }
      const auto digest = RMP2CheckpointPayloadDigest(
          context, std::span(header).first(header.size() - 4),
          amplitudes.Handle().AsConst());
      context.Require(std::ranges::equal(std::span(header).last(4), digest),
                      ArrayErrorCode::kLayout);
      const auto number = [&](RMP2CheckpointField field) {
        return std::bit_cast<double>(header[RMP2CheckpointIndex(field)]);
      };
      report.reference_energy = number(RMP2CheckpointField::kReferenceEnergy);
      report.correlation_energy =
          number(RMP2CheckpointField::kCorrelationEnergy);
      report.imaginary_energy = number(RMP2CheckpointField::kImaginaryEnergy);
      report.residual_norm = number(RMP2CheckpointField::kResidual);
      context.Require(SolverFinite(report.correlation_energy) &&
                          SolverFinite(report.imaginary_energy) &&
                          report.residual_norm >= 0 &&
                          report.residual_norm <=
                              1e-10 * (1 + std::abs(report.correlation_energy)),
                      ArrayErrorCode::kNumeric);
      report.converged = true;
      report.controlled_peak_upper_bound_bytes =
          ArraySizeAdd(payload, io_bytes + 2 * sizeof(CheckpointEntry) +
                                    sizeof(ScratchPath));
      report.external_payload_bytes = RMP2CheckpointCacheBytes();
      reader.Close();
      return amplitudes;
    } catch (...) {
      reader.Close();
      throw;
    }
  }();
  return DistributedMP2Result<T>(scf, std::move(result), report, scale);
}

// Report fields and digests describe canonical tile indices independent of P.
enum class SpinMP2CheckpointWord : std::size_t {
  kCorrelation = 11,
  kImaginary,
  kResidual,
  kAA,
  kAB,
  kBB,
  kSingles,
  kReference,
  kGauge = 22,
  kPayload = 26,
  kCount = 30
};
enum class SpinMP2CheckpointFamily : std::uint64_t { kUhf, kRohf, kGhf };

static constexpr auto SpinMP2CheckpointIndex(SpinMP2CheckpointWord field) {
  return std::to_underlying(field);
}
using SpinMP2CheckpointHeader =
    std::array<std::uint64_t,
               SpinMP2CheckpointIndex(SpinMP2CheckpointWord::kCount)>;

template <class W, LapackScalar T>
static SpinMP2CheckpointHeader SpinMP2CheckpointReference(
    const SCFResult<T>& scf, const MP2Report& report, double scale) {
  using Family = SpinMP2CheckpointFamily;
  constexpr auto family = std::same_as<W, GhfWaveFunction>    ? Family::kGhf
                          : std::same_as<W, RohfWaveFunction> ? Family::kRohf
                                                              : Family::kUhf;
  const auto rank = scf.Report().rank;
  BasisHash hash;
  hash.Word(rank);
  for (const auto& digest : {scf.Identity(), scf.Frame().identity,
                             scf.Molecule().View().state_hash}) {
    for (const auto byte : digest) {
      hash.Byte(byte);
    }
  }
  for (std::size_t spin = 0; spin < scf.Channels(); ++spin) {
    for (const auto occ : scf.Occupations(spin)) {
      HashMPCheckpointValue(hash, occ);
    }
    for (const auto e : scf.Energies(spin)) {
      HashMPCheckpointValue(hash, e);
    }
    const auto c = scf.Coefficients(spin);
    for (std::size_t i = 0; i < c.shape()[0]; ++i) {
      for (std::size_t j = 0; j < rank; ++j) {
        HashMPCheckpointValue(hash, c.At({i, j}));
      }
    }
    if constexpr (family == Family::kRohf) {
      for (const auto value : scf.Fock(spin).Storage()) {
        HashMPCheckpointValue(hash, value);
      }
    }
  }
  if constexpr (family == Family::kRohf) {
    for (const auto value : scf.Overlap().Storage()) {
      HashMPCheckpointValue(hash, value);
    }
  }
  SpinMP2CheckpointHeader header{
      0x415153504d5032,
      1,
      std::to_underlying(family),
      ArrayMpiTypeTag<T>(),
      report.frozen_core,
      report.spin_occupied[0],
      report.spin_occupied[1],
      report.spin_virtuals[0],
      report.spin_virtuals[1],
      std::bit_cast<std::uint64_t>(scale),
      std::bit_cast<std::uint64_t>(report.reference_energy)};
  EncodeMoleDigest(
      hash.Finish(),
      std::span(header).subspan(
          SpinMP2CheckpointIndex(SpinMP2CheckpointWord::kReference), 4));
  return header;
}

// A restart must preserve the actual semicanonical gauge of the doubles.
template <LapackScalar T>
static void SpinMP2CheckpointGauge(SpinMP2CheckpointHeader& header,
                                   const TensorMemoryPlan<T, 6>& memory,
                                   std::span<const T> values) {
  BasisHash hash;
  for (std::size_t slot = 0; slot < memory.used; ++slot) {
    hash.Word(memory.counts[slot]);
    for (const auto value :
         values.subspan(memory.offsets[slot], memory.counts[slot])) {
      HashMPCheckpointValue(hash, value);
    }
  }
  EncodeMoleDigest(
      hash.Finish(),
      std::span(header).subspan(
          SpinMP2CheckpointIndex(SpinMP2CheckpointWord::kGauge), 4));
}

template <LapackScalar T, std::size_t blocks>
static auto SpinMP2CheckpointArrays(const MP2Report& report) {
  std::array<CheckpointArraySpec, blocks + 1> specs{};
  specs[0] = CheckpointArray<std::uint64_t, 1>(
      "spin_mp2_header", {SpinMP2CheckpointHeader{}.size()});
  constexpr std::array<std::string_view, 3> names{
      blocks == 1 ? "amplitudes" : "amplitudes_aa", "amplitudes_ab",
      "amplitudes_bb"};
  for (std::size_t block = 0; block < blocks; ++block) {
    specs[block + 1] = CheckpointArray<T, 4>(
        names[block], SpinMP2AmplitudeLayout(report, block).shape);
  }
  return specs;
}

template <LapackScalar T, std::size_t blocks>
static auto SpinMP2CheckpointPayload(
    ExecutionContext& context, const SpinMP2CheckpointHeader& header,
    const std::array<std::optional<GlobalArray<T, 4>>, blocks>& arrays) {
  const auto prefix = std::span(header).first(
      SpinMP2CheckpointIndex(SpinMP2CheckpointWord::kPayload));
  BasisHash hash;
  for (const auto& array : arrays) {
    for (const auto word :
         RMP2CheckpointPayloadDigest(context, prefix, array->Handle())) {
      hash.Word(word);
    }
  }
  std::array<std::uint64_t, 4> result{};
  EncodeMoleDigest(hash.Finish(), result);
  return result;
}

template <class Reference>
ScratchPath SpinMP2Method<Reference>::SaveCheckpoint(
    ScratchSession& session, const DistributedSpinMP2Result<W, T>& result,
    std::string_view name, std::uint64_t generation) const {
  using Word = SpinMP2CheckpointWord;
  const auto index = SpinMP2CheckpointIndex;
  auto& context = session.Context();
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto allocator = molecule.GetAllocator();
  const auto& report = result.Report();
  const auto scale = reference_.HamiltonianModel().CoulombScale();
  SpinMP2CheckpointHeader header{};
  std::size_t room = 0;
  context.Validate([&] {
    reference_.Validate();
    ArrayRequire(session.Scope() != StorageScope::kRankLocal &&
                     report.converged && report.frozen_core == frozen_core_ &&
                     report.reference_energy == scf.Report().energy &&
                     std::isfinite(scale) && result.coulomb_scale_ == scale,
                 ArrayErrorCode::kLayout);
    header = SpinMP2CheckpointReference<W>(scf, report, scale);
    ArrayRequire(header == SpinMP2CheckpointReference<W>(result.Reference(),
                                                         report, scale),
                 ArrayErrorCode::kLayout);
    for (std::size_t block = 0; block < kBlocks; ++block) {
      const auto& layout = result.blocks_[block]->Descriptor();
      ArrayRequire(
          &layout.Context() == &context &&
              layout.Shape() == SpinMP2AmplitudeLayout(report, block).shape,
          ArrayErrorCode::kLayout);
    }
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      const auto& data = result.reference_data_;
      SpinMP2CheckpointGauge(header, data.memory, data.values.Span());
    }
    header[index(Word::kCorrelation)] =
        std::bit_cast<std::uint64_t>(report.correlation_energy);
    header[index(Word::kImaginary)] =
        std::bit_cast<std::uint64_t>(report.imaginary_energy);
    header[index(Word::kResidual)] =
        std::bit_cast<std::uint64_t>(report.residual_norm);
    header[index(Word::kSingles)] =
        std::bit_cast<std::uint64_t>(report.singles_correlation_energy);
    for (std::size_t block = 0; block < kBlocks; ++block) {
      header[index(Word::kAA) + block] = std::bit_cast<std::uint64_t>(
          report.block_correlation_energies[block]);
    }
    room = RMP2CheckpointRoom(molecule, context, 0, kBlocks + 1);
  });
  context.MatchWords(header);
  const auto digest = SpinMP2CheckpointPayload(context, header, result.blocks_);
  std::ranges::copy(digest, header.end() - digest.size());
  const auto io_bytes = kRMP2CheckpointTransferBytes -
                        context.MaxCount(kRMP2CheckpointTransferBytes - room);
  const auto owner = molecule.ResourceOwner();
  std::optional<decltype(owner->ReserveExternalBytes(0))> cache;
  context.Validate([&] {
    cache.emplace(owner->ReserveExternalBytes(RMP2CheckpointCacheBytes()));
  });
  const auto specs = SpinMP2CheckpointArrays<T, kBlocks>(report);
  CheckpointPlan plan(session, allocator, name, specs, HdfBackend::kAuto, true);
  auto writer = plan.Begin(generation);
  try {
    {
      IOPlan<std::uint64_t, 1> io(context, allocator, io_bytes);
      const auto data =
          std::span(header).first(context.Rank() == 0 ? header.size() : 0);
      writer.WriteBlock(specs[0].name, {},
                        NDArray<std::uint64_t, 1>(data, {data.size()}), io);
    }
    IOPlan<T, 4> io(context, allocator, io_bytes);
    for (std::size_t block = 0; block < kBlocks; ++block) {
      writer.WriteArray(specs[block + 1].name, result.blocks_[block]->Handle(),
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
}

template <class Reference>
DistributedSpinMP2Result<typename SpinMP2Method<Reference>::W,
                         typename SpinMP2Method<Reference>::T>
SpinMP2Method<Reference>::LoadCheckpoint(ExecutionContext& context,
                                         std::string_view path,
                                         std::uint64_t generation) const {
  using Word = SpinMP2CheckpointWord;
  const auto index = SpinMP2CheckpointIndex;
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto allocator = molecule.GetAllocator();
  const auto owner = molecule.ResourceOwner();
  const auto frame = MakeAOFrame(molecule.View(), AoRepresentation::kSpherical);
  const auto scale = reference_.HamiltonianModel().CoulombScale();
  const auto available = [&] {
    return RMP2CheckpointAvailable(molecule, context);
  };
  DistributedSpinMP2Result<W, T> result(scf);
  auto& report = result.report_;
  result.coulomb_scale_ = scale;
  SpinMP2CheckpointHeader expected{};
  std::array<std::size_t, kBlocks> bounds{};
  std::size_t payload = 0, room = 0, setup_peak = 0;
  context.Validate([&] {
    reference_.Validate();
    ArrayRequire(
        scf.Channels() == kChannels && std::isfinite(scale) &&
            scf.Frame() ==
                (std::same_as<W, GhfWaveFunction>
                     ? MakeAOFrame(molecule.View(), frame.representation,
                                   AOFrameLayout::kSpinStacked)
                     : frame),
        ArrayErrorCode::kLayout);
    const EinsumExecutionPolicy serial{1, EinsumThreading::kSerial,
                                       execution_.blas};
    BudgetAllocator phase(allocator, available());
    auto data =
        PrepareOrbitals(report, frame, phase, allocator, serial, available);
    expected = SpinMP2CheckpointReference<W>(scf, report, scale);
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      auto& ref = data.reference_data;
      SpinMP2CheckpointGauge(expected, ref.memory,
                             std::span<const T>(ref.values.Span()));
      setup_peak = ref.values.Bytes();
      result.reference_data_ = std::move(ref);
    }
    setup_peak = ArraySizeAdd(setup_peak, phase.Stats().peak_bytes);
  });
  context.MatchWords(expected);
  context.Validate([&] {
    for (std::size_t block = 0; block < kBlocks; ++block) {
      bounds[block] = GlobalArray<T, 4>::Query(
                          context, SpinMP2AmplitudeLayout(report, block))
                          .TotalBytes();
      payload = ArraySizeAdd(payload, bounds[block]);
    }
    room = RMP2CheckpointRoom(molecule, context, payload, kBlocks + 1);
  });
  const auto io_bytes = kRMP2CheckpointTransferBytes -
                        context.MaxCount(kRMP2CheckpointTransferBytes - room);
  std::optional<decltype(owner->ReserveExternalBytes(0))> cache;
  context.Validate([&] {
    cache.emplace(owner->ReserveExternalBytes(RMP2CheckpointCacheBytes()));
  });
  const auto specs = SpinMP2CheckpointArrays<T, kBlocks>(report);
  const bool shared = context.Size() > 1;
  const HdfStoragePolicy policy{
      .scope = shared ? StorageScope::kShared : StorageScope::kSerial,
      .allow_root_streaming = shared,
      .shared_path = shared};
  CheckpointReader reader(context, allocator, path, specs, policy, generation);
  try {
    SpinMP2CheckpointHeader header{};
    {
      IOPlan<std::uint64_t, 1> io(context, allocator, io_bytes);
      auto data =
          std::span(header).first(context.Rank() == 0 ? header.size() : 0);
      reader.ReadBlockInto(specs[0].name, {},
                           NDArray<std::uint64_t, 1>(data, {data.size()}), io);
    }
    context.Broadcast(std::span(header), 0);
    const auto matches = [&](std::size_t start, std::size_t end) {
      return std::ranges::equal(
          std::span(header).subspan(start, end - start),
          std::span(expected).subspan(start, end - start));
    };
    context.Require(matches(0, index(Word::kCorrelation)) &&
                        matches(index(Word::kReference), index(Word::kPayload)),
                    ArrayErrorCode::kLayout);
    {
      IOPlan<T, 4> io(context, allocator, io_bytes);
      for (std::size_t block = 0; block < kBlocks; ++block) {
        auto& array = result.blocks_[block].emplace(
            context, allocator, SpinMP2AmplitudeLayout(report, block),
            bounds[block]);
        reader.ReadArrayInto(specs[block + 1].name, array.Handle(), io);
      }
    }
    const auto digest =
        SpinMP2CheckpointPayload(context, header, result.blocks_);
    context.Require(std::ranges::equal(std::span(header).last(4), digest),
                    ArrayErrorCode::kLayout);
    const auto number = [&](Word field) {
      return std::bit_cast<double>(header[index(field)]);
    };
    report.correlation_energy = number(Word::kCorrelation);
    report.imaginary_energy = number(Word::kImaginary);
    report.residual_norm = number(Word::kResidual);
    report.singles_correlation_energy = number(Word::kSingles);
    for (std::size_t block = 0; block < kBlocks; ++block) {
      report.block_correlation_energies[block] =
          std::bit_cast<double>(header[index(Word::kAA) + block]);
    }
    context.Require(SolverFinite(report.correlation_energy) &&
                        std::abs(report.imaginary_energy) <=
                            1e-10 * (1 + std::abs(report.correlation_energy)) &&
                        report.residual_norm >= 0 &&
                        report.residual_norm <=
                            1e-10 * (1 + std::abs(report.correlation_energy)),
                    ArrayErrorCode::kNumeric);
    report.converged = true;
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      payload = ArraySizeAdd(payload, result.reference_data_.values.Bytes());
    }
    report.controlled_peak_upper_bound_bytes = std::max(
        setup_peak,
        ArraySizeAdd(payload, io_bytes +
                                  (kBlocks + 1) * sizeof(CheckpointEntry) +
                                  sizeof(ScratchPath)));
    report.external_payload_bytes = RMP2CheckpointCacheBytes();
    reader.Close();
  } catch (...) {
    reader.Close();
    throw;
  }
  return result;
}

#if __has_include("mp/distributed_kernels.hpp")
enum class MPSeriesCheckpointWord : std::size_t {
  kReference = 9,
  kDigest = 13,
  kCount = 17
};
enum class MPSeriesCheckpointFamily : std::uint64_t { kRhf, kRohf, kUhf, kGhf };

// Fixed-orbital series use the same logical amplitude tiles at every rank
// count. Persist coefficients to retain the actual semicanonical gauge.
template <std::size_t order, class Provider, class W, LapackScalar T>
class MPSeriesCheckpointLayout {
  using Plan = DistributedMPSeriesPlan<order, T, Provider>;
  static constexpr auto kBlocks = std::tuple_size_v<typename Plan::Residuals>;

 public:
  using Header = std::array<std::uint64_t,
                            std::to_underlying(MPSeriesCheckpointWord::kCount)>;
  static constexpr std::string_view kHeader = "mp_series_header";
  static constexpr std::string_view kOrbitals = "mp_series_orbitals";
  static constexpr std::string_view kCorrections = "mp_series_corrections";
  static constexpr std::string_view kStatus = "oo_status";
  static constexpr std::string_view kPoint = "oo_coordinates";
  static constexpr std::string_view kGradient = "oo_gradient";

  MPSeriesCheckpointLayout(const MP2Report& report, std::size_t rows,
                           bool moving)
      : occupied_(report.occupied),
        virtuals_(report.virtuals),
        orbitals_{rows, ArraySizeAdd(occupied_, virtuals_)} {
    const auto add = [&](CheckpointArraySpec spec) { specs_[count_++] = spec; };
    add(CheckpointArray<std::uint64_t>(kHeader, std::array{Header{}.size()}));
    add(CheckpointArray<T>(kOrbitals, orbitals_));
    add(CheckpointArray<T>(kCorrections, std::array{order + 1}));
    if (moving) {
      const auto counts = DistributedMPChartCounts<W>(report);
      chart_size_ = ArraySizeAdd(counts[0], counts[1]);
      add(CheckpointArray<std::uint64_t>(kStatus, std::array{2UZ}));
      add(CheckpointArray<T>(kPoint, std::array{chart_size_}));
      add(CheckpointArray<T>(kGradient, std::array{chart_size_}));
    }
    for (const bool left : {false, true}) {
      if (left && !moving) {
        break;
      }
      Blocks([&]<std::size_t b>(const auto& spec) {
        const auto slot = b + (left ? kBlocks : 0);
        auto& name = names_[slot];
        name[0] = left ? 'z' : 't';
        const auto number =
            std::to_chars(name.data() + 1, name.data() + name.size(), b);
        ArrayRequire(number.ec == std::errc{}, ArrayErrorCode::kOverflow);
        name_size_[slot] = static_cast<std::size_t>(number.ptr - name.data());
        add(CheckpointArray<T>(Name(b, left), spec.shape));
      });
    }
  }
  std::string_view Name(std::size_t block, bool left = false) const {
    const auto slot = block + (left ? kBlocks : 0);
    return {names_[slot].data(), name_size_[slot]};
  }
  std::size_t ChartSize() const {
    return chart_size_;
  }
  std::span<const CheckpointArraySpec> Specs() const {
    return std::span(specs_).first(count_);
  }
  auto Orbitals() const {
    return orbitals_;
  }
  template <class Visit>
  void Blocks(Visit&& visit) const {
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (
          [&] {
            constexpr auto r = Provider::kAmplitudeOrders[b][1];
            if (r <= std::min(occupied_, virtuals_)) {
              visit.template operator()<b>(
                  DistributedMPAmplitudeLayout<r>(occupied_, virtuals_));
            }
          }(),
          ...);
    }(std::make_index_sequence<kBlocks>{});
  }

 private:
  std::size_t occupied_, virtuals_, count_ = 0, chart_size_ = 0;
  std::array<std::size_t, 2> orbitals_;
  std::array<CheckpointArraySpec, 2 * kBlocks + 6> specs_{};
  std::array<std::array<char, std::numeric_limits<std::size_t>::digits10 + 2>,
             2 * kBlocks>
      names_{};
  std::array<std::size_t, 2 * kBlocks> name_size_{};
};

template <std::size_t order, class Provider, class W, LapackScalar T>
static auto DescribeMPSeriesCheckpoint(const SCFResult<T>& scf,
                                       const MP2Report& report, AOFrame frame,
                                       GtoBackend backend, double scale,
                                       bool moving) {
  using Header =
      typename MPSeriesCheckpointLayout<order, Provider, W, T>::Header;
  using Family = MPSeriesCheckpointFamily;
  constexpr auto family = std::same_as<W, RhfWaveFunction>    ? Family::kRhf
                          : std::same_as<W, RohfWaveFunction> ? Family::kRohf
                          : std::same_as<W, UhfWaveFunction>  ? Family::kUhf
                                                              : Family::kGhf;
  Header result{moving ? 0x41514f4f4d505345ULL : 0x41514d5053455249ULL,
                1,
                order,
                ArrayMpiTypeTag<T>(),
                std::to_underlying(family),
                report.frozen_core,
                report.occupied,
                report.virtuals,
                std::to_underlying(backend)};
  BasisHash scientific;
  scientific.Word(
      DistributedMPSeriesPlan<order, T, Provider>::RecipeIdentity());
  scientific.Word(__cplusplus);
#ifdef __VERSION__
  scientific.Text(__VERSION__);
#endif
#ifdef __GLIBCXX__
  scientific.Word(__GLIBCXX__);
#endif
#ifdef _LIBCPP_VERSION
  scientific.Word(_LIBCPP_VERSION);
#endif
#ifdef AUTOQC_MD_BUILD
  if (backend == GtoBackend::kMd) {
    scientific.Text(AUTOQC_MD_BUILD);
  }
#endif
#ifdef AUTOQC_LIBCINT_BUILD
  if (backend == GtoBackend::kLibcint) {
    scientific.Text(AUTOQC_LIBCINT_BUILD);
  }
#endif
  for (const auto& identity :
       {scf.Identity(), scf.Frame().identity, frame.identity,
        scf.Molecule().View().state_hash}) {
    for (const auto byte : identity) {
      scientific.Byte(byte);
    }
  }
  const auto values = [&](auto storage) {
    for (const auto value : storage) {
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
      HashMPCheckpointValue(scientific, value);
    }
  };
  values(std::array{scf.Report().energy, scale});
  scientific.Word(scf.Report().rank);
  values(scf.Overlap().Storage());
  for (std::size_t spin = 0; spin < scf.Channels(); ++spin) {
    scientific.Word(report.spin_occupied[spin]);
    scientific.Word(report.spin_virtuals[spin]);
    values(scf.Occupations(spin));
    values(scf.Energies(spin));
    values(scf.Coefficients(spin).Storage());
    values(scf.Fock(spin).Storage());
  }
  EncodeMoleDigest(
      scientific.Finish(),
      std::span(result).subspan(
          std::to_underlying(MPSeriesCheckpointWord::kReference), 4));
  return result;
}

template <LapackScalar T, std::size_t rank>
static void ReadMPSeriesTile(std::span<const WickTileSource<T>> sources,
                             std::size_t block,
                             GlobalArrayView<const T, rank> model,
                             std::size_t id, std::span<T> out) {
  const auto source =
      std::ranges::find(sources, 20 + block, &WickTileSource<T>::binding);
  ArrayRequire(source != sources.end() && source->read && source->provider &&
                   source->identity == model.Descriptor().Identity(),
               ArrayErrorCode::kLayout);
  source->read(source->provider, id, out);
}

template <class T, std::size_t rank>
static void HashMPSeriesTile(std::array<std::uint64_t, 4>& digest,
                             std::size_t field,
                             const std::array<std::size_t, rank>& origin,
                             std::span<const T> values) {
  BasisHash hash;
  hash.Word(field);
  for (const auto index : origin) {
    hash.Word(index);
  }
  for (const auto value : values) {
    ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    HashMPCheckpointValue(hash, value);
  }
  std::array<std::uint64_t, 4> words{};
  EncodeMoleDigest(hash.Finish(), words);
  for (std::size_t j = 0; j < words.size(); ++j) {
    digest[j] ^= words[j];
  }
}

template <class Layout, class Result, class Tuple, class Chart>
static auto MPSeriesCheckpointDigest(
    ExecutionContext& context, std::span<const std::uint64_t> prefix,
    const Layout& layout, const Result& result, const Tuple& blocks,
    const Tuple& left, const Chart* chart,
    const std::array<std::uint64_t, 4>* archived_digest = nullptr) {
  std::array<std::uint64_t, 4> dense{}, local{}, global{};
  context.Validate([&] {
    BasisHash hash;
    const auto numbers = [&](auto values) {
      for (const auto value : values) {
        ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
        HashMPCheckpointValue(hash, value);
      }
    };
    for (const auto word : prefix) {
      hash.Word(word);
    }
    numbers(result.Coefficients().Storage());
    numbers(result.Corrections());
    if (chart) {
      hash.Word(std::to_underlying(chart->status));
      hash.Word(chart->iterations);
      numbers(chart->point);
      numbers(chart->gradient);
    }
    EncodeMoleDigest(hash.Finish(), dense);
    if (archived_digest) {
      ArrayRequire(!chart, ArrayErrorCode::kLayout);
      local = *archived_digest;
      return;
    }
    const auto fields = [&](const auto& tuple, bool adjoint) {
      layout.Blocks([&]<std::size_t b>(const auto& spec) {
        const auto& block = std::get<b>(tuple);
        ArrayRequire(
            block && &block->Descriptor().Context() == &context &&
                block->Descriptor().HasPayload() &&
                block->Descriptor().Shape() == spec.shape &&
                block->Descriptor().Distribution() == spec.distribution,
            ArrayErrorCode::kLayout);
        const auto view = block->Handle();
        const auto& desc = view.Descriptor();
        for (std::size_t i = 0; i < desc.LocalTileCount(); ++i) {
          const auto tile = desc.LocalTileId(i);
          const auto lease = view.LocalTile(tile);
          HashMPSeriesTile(local, b + (adjoint ? std::tuple_size_v<Tuple> : 0),
                           desc.TileOrigin(tile), lease.View().Storage());
        }
      });
    };
    fields(blocks, false);
    if (chart) {
      fields(left, true);
    }
  });
  context.MatchWords(dense);
  for (int rank = 0; rank < context.Size(); ++rank) {
    auto words = local;
    context.Broadcast(std::span(words), rank);
    for (std::size_t j = 0; j < global.size(); ++j) {
      global[j] ^= words[j];
    }
  }
  BasisHash hash;
  for (const auto words : {dense, global}) {
    for (const auto word : words) {
      hash.Word(word);
    }
  }
  EncodeMoleDigest(hash.Finish(), global);
  return global;
}

template <std::size_t order, class Ref>
template <class Provider>
ScratchPath MPSeriesMethod<order, Ref>::SaveCheckpoint(
    ScratchSession& session,
    const DistributedMPSeriesResult<order, Ref, Provider>& result,
    std::string_view name, std::uint64_t generation) const {
  return SaveSeriesCheckpoint<Provider>(session, result, name, generation,
                                        nullptr);
}

template <std::size_t order, class Ref>
template <class Provider>
ScratchPath MPSeriesMethod<order, Ref>::SaveSeriesCheckpoint(
    ScratchSession& session,
    const DistributedMPSeriesResult<order, Ref, Provider>& result,
    std::string_view name, std::uint64_t generation,
    const CheckpointChart<const T>* chart,
    std::span<const WickTileSource<T>> sources, std::span<T> panel,
    std::size_t* transfer_peak,
    const std::array<std::uint64_t, 4>* archived_digest) const {
  using Layout = MPSeriesCheckpointLayout<order, Provider, W, T>;
  using Header = typename Layout::Header;
  auto& context = session.Context();
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto owner = molecule.ResourceOwner();
  const auto allocator = molecule.GetAllocator();
  const auto scale = reference_.HamiltonianModel().CoulombScale();
  Header header{};
  std::optional<Layout> layout;
  std::size_t room = 0;
  context.Validate([&] {
    reference_.Validate();
    const auto& r = result.Report();
    ArrayRequire(session.Scope() != StorageScope::kRankLocal && r.converged &&
                     result.trial_ == bool(chart) &&
                     r.frozen_core == frozen_core_ &&
                     result.backend_ == backend_ && result.scale_ == scale,
                 ArrayErrorCode::kLayout);
    header = DescribeMPSeriesCheckpoint<order, Provider, W>(
        scf, r, result.Frame(), backend_, scale, chart != nullptr);
    ArrayRequire(header == DescribeMPSeriesCheckpoint<order, Provider, W>(
                               result.Reference(), r, result.Frame(), backend_,
                               scale, chart != nullptr),
                 ArrayErrorCode::kLayout);
    layout.emplace(r, result.Frame().dimension, chart != nullptr);
    ArrayRequire(bool(archived_digest) == !sources.empty(),
                 ArrayErrorCode::kLayout);
    ArrayRequire(!chart || (chart->point.size() == layout->ChartSize() &&
                            chart->gradient.size() == layout->ChartSize()),
                 ArrayErrorCode::kShape);
    room = RMP2CheckpointRoom(molecule, context, 0, layout->Specs().size());
  });
  context.MatchWords(header);
  const auto digest = MPSeriesCheckpointDigest(
      context,
      std::span(header).first(
          std::to_underlying(MPSeriesCheckpointWord::kDigest)),
      *layout, result, result.blocks_, result.left_, chart, archived_digest);
  std::ranges::copy(digest, header.end() - digest.size());
  const auto io_bytes = kRMP2CheckpointTransferBytes -
                        context.MaxCount(kRMP2CheckpointTransferBytes - room);
  if (transfer_peak) {
    *transfer_peak = ArraySizeAdd(
        ArraySizeAdd(io_bytes, sizeof(ScratchPath)),
        ArrayMultiply(layout->Specs().size(), sizeof(CheckpointEntry)));
  }
  std::optional<decltype(owner->ReserveExternalBytes(0))> cache;
  context.Validate([&] {
    cache.emplace(owner->ReserveExternalBytes(RMP2CheckpointCacheBytes()));
  });
  CheckpointPlan plan(session, allocator, name, layout->Specs(),
                      HdfBackend::kAuto, true);
  auto writer = plan.Begin(generation);
  try {
    const auto is_root = context.Rank() == 0;
    std::array<std::uint64_t, 4> copied{};
    const auto write_vector = [&]<class U, std::size_t extent>(
                                  std::string_view name,
                                  std::span<U, extent> values) {
      IOPlan<std::remove_const_t<U>, 1> io(context, allocator, io_bytes);
      const auto owned = values.first(is_root ? values.size() : 0);
      writer.WriteBlock(name, {}, NDArray<U, 1>(owned, {owned.size()}), io);
    };
    write_vector(Layout::kHeader, std::span(header));
    {
      IOPlan<T, 2> io(context, allocator, io_bytes);
      const auto c = result.Coefficients();
      writer.WriteBlock(
          Layout::kOrbitals, {},
          NDArray<const T, 2>(c.Storage().first(is_root ? c.Size() : 0),
                              {is_root ? c.shape()[0] : 0, c.shape()[1]}),
          io);
    }
    write_vector(Layout::kCorrections, result.Corrections());
    if (chart) {
      const std::array<std::uint64_t, 2> words{
          std::to_underlying(chart->status), chart->iterations};
      write_vector(Layout::kStatus, std::span(words));
      write_vector(Layout::kPoint, chart->point);
      write_vector(Layout::kGradient, chart->gradient);
    }
    layout->Blocks(
        [&]<std::size_t b, std::size_t rank>(const GlobalArraySpec<rank>&) {
          IOPlan<T, rank> io(context, allocator, io_bytes);
          const auto view = std::get<b>(result.blocks_)->Handle();
          if (view.Descriptor().HasPayload()) {
            writer.WriteArray(layout->Name(b), view, io);
          } else {
            writer.WriteTiles(
                layout->Name(b), view.AsConst(), panel, io,
                [&](std::size_t id, std::span<T> values) {
                  ReadMPSeriesTile(sources, b, view.AsConst(), id, values);
                  HashMPSeriesTile(copied, b, view.Descriptor().TileOrigin(id),
                                   std::span<const T>(values));
                });
          }
          if (chart) {
            writer.WriteArray(layout->Name(b, true),
                              std::get<b>(result.left_)->Handle(), io);
          }
        });
    if (archived_digest) {
      context.Require(copied == *archived_digest, ArrayErrorCode::kLayout);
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
}

template <std::size_t order, class Ref>
template <class Provider>
auto MPSeriesMethod<order, Ref>::RunToCheckpoint(
    ScratchSession& session, ScratchSession& scratch, std::string_view name,
    std::uint64_t generation) const {
  using Plan = DistributedMPSeriesPlan<order, T, Provider>;
  using Layout = MPSeriesCheckpointLayout<order, Provider, W, T>;
  constexpr auto blocks = std::tuple_size_v<typename Plan::Residuals>;
  struct Output {
    MP2Report report;
    ScratchPath path;
    std::array<T, order + 1> corrections;
    std::uint64_t amplitude_scratch_read_bytes = 0;
    std::uint64_t amplitude_scratch_written_bytes = 0;
  } output{};
  auto& context = session.Context();
  context.Require(&scratch.Context() == &context &&
                      scratch.Scope() == StorageScope::kRankLocal &&
                      session.Scope() != StorageScope::kRankLocal && generation,
                  ArrayErrorCode::kLayout);
  context.MatchWords(std::array{generation});
  StorageMatchText(context, name);
  const auto owner = reference_.SCF().Molecule().ResourceOwner();
  const auto archive = [&](auto& result, auto inputs, const auto& energies,
                           const auto& spins, auto execution, auto& phase,
                           const auto& room, const auto& complete,
                           const auto& release) {
    auto& report = result.report_;
    const auto a = phase.GetAllocator();
    const Layout layout(report, result.Frame().dimension, false);
    const auto ranks = static_cast<std::size_t>(context.Size());
    constexpr HdfCacheLimits caches{8192, 16384, 16384};
    constexpr auto cache_bytes =
        caches.chunk_bytes + caches.metadata_bytes + caches.sieve_bytes;
    auto entries = 0UZ, largest = 0UZ, metadata = result.coefficients_.Bytes();
    std::array<std::size_t, blocks> strides{};
    layout.Blocks([&]<std::size_t b, std::size_t rank>(
                      const GlobalArraySpec<rank>& spec) {
      context.Validate([&] {
        auto shape = spec.shape;
        for (std::size_t i = 0; i < rank; ++i) {
          shape[i] = std::min(shape[i], spec.tile_shape[i]);
        }
        strides[b] = ArrayProduct(shape);
        largest = std::max(largest, strides[b]);
        ++entries;
      });
      using Array = GlobalArray<T, rank>;
      auto model = Array::Layout(context, owner->GetAllocator(), spec, room());
      metadata = ArraySizeAdd(metadata, model.MetadataBytes());
      std::get<b>(result.blocks_).emplace(std::move(model));
      inputs[20 + b] = std::get<b>(result.blocks_)->Handle().AsConst();
    });
    std::size_t external = 0;
    std::optional<BudgetAllocator<>::Reservation> budget_hold;
    std::optional<decltype(owner->ReserveExternalBytes(0))> owner_hold;
    Buffer<T> panel;
    context.Validate([&] {
      external = ArraySizeAdd(
          ArrayMultiply(ArraySizeAdd(ArrayMultiply(entries, ranks), 1),
                        cache_bytes),
          64UZ << 10);
      ArrayRequire(external <= room(), ArrayErrorCode::kWorkspace);
      auto reservation = phase.ReserveBytes(external);
      ArrayRequire(bool(reservation), ArrayErrorCode::kWorkspace);
      budget_hold.emplace(std::move(reservation).Value());
      owner_hold.emplace(owner->ReserveExternalBytes(external));
      panel = GtoAllocate<T>(a, largest);
    });
    ScratchSession shards(
        context, a, scratch.Directory(), "mp-series", "t",
        {.scope = StorageScope::kRankLocal, .max_files = entries});
    try {
      auto serial = context.Local({1, ExecutionMode::kSerial});
      {
        struct Reader {
          HdfFile file;
          HdfDataset<T, 2> values;
          Reader(ExecutionContext& local, Allocator a, std::string_view path,
                 HdfCacheLimits limits, HdfRankShard shard,
                 std::array<std::size_t, 2> shape)
              : file(local, a, path, HdfFileMode::kReadOnly, 0, limits, nullptr,
                     {.scope = StorageScope::kRankLocal, .read_shard = shard}),
                values(file.template Open<T, 2>("t")) {
            ArrayRequire(
                file.Generation() == 1 && values.Describe().shape == shape,
                ArrayErrorCode::kLayout);
          }
        };
        struct Source {
          std::span<std::optional<Reader>*> owners;
          IOPlan<T, 2>* io = nullptr;
          std::size_t stride = 0;
          mutable Buffer<std::size_t> ids;
          mutable Buffer<T> values;
          Buffer<std::size_t> offsets;
          std::size_t Offset(std::size_t slot) const {
            return offsets.Size() ? offsets.Span()[slot] : slot * stride;
          }
          void Remember(std::size_t tile, std::span<const T> in) const {
            if (ids.Size()) {
              const auto slot = tile % ids.Size();
              std::ranges::copy(in, values.Span().begin() + Offset(slot));
              ids.Span()[slot] = tile;
            }
          }
          void Read(std::size_t tile, std::span<T> out) const {
            if (ids.Size()) {
              const auto slot = tile % ids.Size();
              if (ids.Span()[slot] == tile) {
                std::ranges::copy(
                    values.Span().subspan(Offset(slot), out.size()),
                    out.begin());
                return;
              }
            }
            const auto slot = owners[tile % owners.size()];
            ArrayRequire(slot && slot->has_value(), ArrayErrorCode::kLayout);
            (*slot)->values.ReadBlockInto({tile / owners.size(), 0},
                                          NDArray<T, 2>(out, {1, out.size()}),
                                          *io);
            Remember(tile, out);
          }
        };
        PmrResource resource(a);
        std::pmr::list<std::optional<Reader>> files(&resource);
        std::array<Source, blocks> sources{};
        std::array<WickTileSource<T>, blocks> bindings{};
        Buffer<std::optional<Reader>*> table;
        IOPlan<T, 2> io(context, a, 4UZ << 10);
        std::size_t count = 0;
        context.Validate([&] {
          const auto size = ArrayMultiply(entries, ranks);
          table = GtoAllocate<std::optional<Reader>*>(a, size);
          files.resize(size);
          auto next = table.Span().begin();
          for (auto& slot : files) {
            *next++ = &slot;
          }
          layout.Blocks([&]<std::size_t b>(const auto&) {
            const auto& d = std::get<b>(result.blocks_)->Descriptor();
            sources[b].owners = table.Span().subspan(count * ranks, ranks);
            sources[b].io = &io;
            sources[b].stride = strides[b];
            bindings[count++] = {
                20 + b, d.Identity(), &sources[b],
                [](const void* p, std::size_t tile, std::span<T> values) {
                  static_cast<const Source*>(p)->Read(tile, values);
                }};
          });
        });
        const auto bound =
            std::span<const WickTileSource<T>>(bindings).first(count);
        std::array<std::uint64_t, 4> tile_digest{};
        {
          Plan plan(context, a, inputs, room(), execution, bound);
          context.Validate([&] {
            // Producers are ordered by grade. Give early, smaller blocks
            // first use of the spare cache capacity for subsequent recipes.
            auto remaining = room() / 4;
            layout.Blocks([&]<std::size_t b>(const auto&) {
              const auto& d = std::get<b>(result.blocks_)->Descriptor();
              auto& source = sources[b];
              const auto elements = ArrayProduct(d.Shape());
              const auto dense = ArraySizeAdd(
                  ArrayMultiply(elements, sizeof(T)),
                  ArrayMultiply(d.TileCount(), 2 * sizeof(std::size_t)));
              if (dense <= remaining) {
                // Exact compact row offsets avoid padding every edge tile.
                source.offsets = GtoAllocate<std::size_t>(a, d.TileCount());
                std::size_t offset = 0;
                for (std::size_t tile = 0; tile < d.TileCount(); ++tile) {
                  source.offsets.Span()[tile] = offset;
                  offset += ArrayProduct(d.TileShape(tile));
                }
                ArrayRequire(offset == elements, ArrayErrorCode::kLayout);
                source.ids = GtoAllocate<std::size_t>(a, d.TileCount());
                source.values = GtoAllocate<T>(a, elements);
                remaining -= dense;
              } else {
                const auto slot_bytes = ArraySizeAdd(
                    sizeof(std::size_t), ArrayMultiply(strides[b], sizeof(T)));
                const auto slots =
                    std::min(d.TileCount(), remaining / slot_bytes);
                source.ids = GtoAllocate<std::size_t>(a, slots);
                source.values =
                    GtoAllocate<T>(a, ArrayMultiply(slots, strides[b]));
                remaining -= ArrayMultiply(slots, slot_bytes);
              }
              std::ranges::fill(source.ids.Span(),
                                std::numeric_limits<std::size_t>::max());
            });
          });
          const auto stage = [&](std::size_t b, const auto& emit) {
            std::visit(
                [&](auto model) {
                  const auto& d = model.Descriptor();
                  const auto id = shards.Register(layout.Name(b));
                  auto file =
                      shards.Open(id, HdfFileMode::kCreateExclusive, 1, caches);
                  auto data = file.template Create<T, 2>(
                      "t", {{d.LocalTileCount(), strides[b]}});
                  emit([&](std::size_t tile, std::span<const T> q) {
                    data.WriteBlock({tile / ranks, 0},
                                    NDArray<const T, 2>(q, {1, q.size()}), io);
                    HashMPSeriesTile(tile_digest, b, d.TileOrigin(tile), q);
                    sources[b].Remember(tile, q);
                  });
                  CollectivePhase(context, [&] {
                    data.Close();
                    file.Close();
                  });
                  for (int p = 0; p < context.Size(); ++p) {
                    const auto rows = d.TileCountForRank(p);
                    if (!rows) {
                      continue;
                    }
                    std::array<char, 4096> path{};
                    std::uint64_t size = 0;
                    if (context.Rank() == p) {
                      const auto view = shards.Path(id);
                      std::ranges::copy(view, path.begin());
                      size = view.size();
                    }
                    context.Broadcast(std::span(&size, 1), p);
                    context.Broadcast(
                        std::as_writable_bytes(std::span(path).first(size)), p);
                    CollectivePhase(context, [&] {
                      sources[b].owners[p]->emplace(
                          serial, a, std::string_view(path.data(), size),
                          caches, HdfRankShard{p, context.Size()},
                          std::array{rows, strides[b]});
                    });
                  }
                },
                inputs[20 + b]);
          };
          result.corrections_ = plan.SolveCanonicalTilesInto(
              T(report.reference_energy), energies, panel.Span(), stage, spins);
          complete(metadata, sizeof(plan));
        }
        release();
        for (auto& source : sources) {
          source.ids = {};
          source.values = {};
          source.offsets = {};
        }
        std::size_t checkpoint_bytes = 0;
        output.path = SaveSeriesCheckpoint<Provider>(
            session, result, name, generation, nullptr, bound, panel.Span(),
            &checkpoint_bytes, &tile_digest);
        report.controlled_peak_upper_bound_bytes = std::max(
            report.controlled_peak_upper_bound_bytes,
            ArraySizeAdd(ArraySizeAdd(metadata, phase.Stats().live_bytes),
                         checkpoint_bytes));
        report.external_payload_bytes =
            std::max(report.external_payload_bytes,
                     ArraySizeAdd(external, RMP2CheckpointCacheBytes()));
        output.amplitude_scratch_read_bytes = io.Stats().read_bytes;
        output.amplitude_scratch_written_bytes = io.Stats().written_bytes;
        CollectivePhase(context, [&] {
          for (auto& file : files) {
            if (file) {
              file->values.Close();
              file->file.Close();
            }
          }
        });
      }
      serial.Close();
    } catch (...) {
      shards.Finish(false);
      throw;
    }
    shards.Finish(true);
  };
  auto result = RunCollective<Provider>(context, &scratch, nullptr, nullptr, {},
                                        nullptr, archive);
  if (output.path.View().empty()) {
    output.path = SaveCheckpoint(session, result, name, generation);
  }
  output.report = result.Report();
  std::ranges::copy(result.Corrections(), output.corrections.begin());
  return output;
}

template <std::size_t order, class Ref>
template <class Provider>
DistributedMPSeriesResult<order, Ref, Provider>
MPSeriesMethod<order, Ref>::LoadCheckpoint(ExecutionContext& context,
                                           std::string_view path,
                                           std::uint64_t generation) const {
  return LoadSeriesCheckpoint<Provider>(context, path, generation, nullptr);
}

template <std::size_t order, class Ref>
template <class Provider>
DistributedMPSeriesResult<order, Ref, Provider>
MPSeriesMethod<order, Ref>::LoadSeriesCheckpoint(
    ExecutionContext& context, std::string_view path, std::uint64_t generation,
    CheckpointChart<T>* chart) const {
  using Layout = MPSeriesCheckpointLayout<order, Provider, W, T>;
  using Header = typename Layout::Header;
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto owner = molecule.ResourceOwner();
  const auto allocator = molecule.GetAllocator();
  const auto scale = reference_.HamiltonianModel().CoulombScale();
  const auto frame = MakeAOFrame(molecule.View(), AoRepresentation::kSpherical,
                                 AOFrameLayout::kSpinStacked);
  DistributedMPSeriesResult<order, Ref, Provider> result(scf, frame);
  result.backend_ = backend_;
  result.scale_ = scale;
  result.trial_ = chart != nullptr;
  auto& report = result.report_;
  Header expected{}, header{};
  std::optional<Layout> layout;
  std::size_t payload = 0, room = 0;
  std::array<std::size_t, decltype(result)::kBlocks> bounds{};
  context.Validate([&] {
    reference_.Validate();
    constexpr auto spins = std::same_as<W, GhfWaveFunction> ? 1UZ : 2UZ;
    const auto elements = ArrayMultiply(spins, scf.Report().rank);
    ArrayRequire(ArrayMultiply(elements, sizeof(std::size_t)) <=
                     RMP2CheckpointAvailable(molecule, context),
                 ArrayErrorCode::kWorkspace);
    {
      auto selected = GtoAllocate<std::size_t>(allocator, elements);
      SelectDistributedMPColumns<W>(scf, frozen_core_, selected.Span(), report);
    }
    report.reference_energy = scf.Report().energy;
    expected = DescribeMPSeriesCheckpoint<order, Provider, W>(
        scf, report, frame, backend_, scale, chart != nullptr);
    layout.emplace(report, frame.dimension, chart != nullptr);
    ArrayRequire(!chart || (chart->point.size() == layout->ChartSize() &&
                            chart->gradient.size() == layout->ChartSize()),
                 ArrayErrorCode::kShape);
    payload = ArrayMultiply(ArrayProduct(layout->Orbitals()), sizeof(T));
    layout->Blocks([&]<std::size_t b, std::size_t rank>(
                       const GlobalArraySpec<rank>& spec) {
      bounds[b] = GlobalArray<T, rank>::Query(context, spec).TotalBytes();
      payload =
          ArraySizeAdd(payload, ArrayMultiply(chart ? 2UZ : 1UZ, bounds[b]));
    });
    room =
        RMP2CheckpointRoom(molecule, context, payload, layout->Specs().size());
  });
  context.MatchWords(expected);
  const auto io_bytes = kRMP2CheckpointTransferBytes -
                        context.MaxCount(kRMP2CheckpointTransferBytes - room);
  std::optional<decltype(owner->ReserveExternalBytes(0))> cache;
  context.Validate([&] {
    cache.emplace(owner->ReserveExternalBytes(RMP2CheckpointCacheBytes()));
  });
  const bool shared = context.Size() > 1;
  const HdfStoragePolicy policy{
      .scope = shared ? StorageScope::kShared : StorageScope::kSerial,
      .allow_root_streaming = shared,
      .shared_path = shared};
  CheckpointReader reader(context, allocator, path, layout->Specs(), policy,
                          generation);
  try {
    const auto root = context.Rank() == 0;
    const auto read_vector = [&]<class U, std::size_t extent>(
                                 std::string_view name,
                                 std::span<U, extent> values) {
      IOPlan<U, 1> io(context, allocator, io_bytes);
      const auto owned = values.first(root ? values.size() : 0);
      reader.ReadBlockInto(name, {}, NDArray<U, 1>(owned, {owned.size()}), io);
      context.Broadcast(values, 0);
    };
    read_vector(Layout::kHeader, std::span(header));
    context.Require(
        std::equal(expected.begin(), expected.end() - 4, header.begin()),
        ArrayErrorCode::kLayout);
    context.Validate([&] {
      result.coefficients_ =
          GtoAllocate<T>(allocator, ArrayProduct(layout->Orbitals()));
    });
    {
      IOPlan<T, 2> io(context, allocator, io_bytes);
      const auto shape = layout->Orbitals();
      const auto data = result.coefficients_.Span().first(
          root ? result.coefficients_.Size() : 0);
      reader.ReadBlockInto(Layout::kOrbitals, {},
                           NDArray<T, 2>(data, {root ? shape[0] : 0, shape[1]}),
                           io);
    }
    context.Broadcast(result.coefficients_.Span(), 0);
    read_vector(Layout::kCorrections, std::span(result.corrections_));
    if (chart) {
      std::array<std::uint64_t, 2> words{};
      read_vector(Layout::kStatus, std::span(words));
      context.Require(words[0] <= std::to_underlying(SolverStatus::kUserStop) &&
                          std::in_range<std::size_t>(words[1]),
                      ArrayErrorCode::kLayout);
      chart->status = static_cast<SolverStatus>(words[0]);
      chart->iterations = static_cast<std::size_t>(words[1]);
      read_vector(Layout::kPoint, chart->point);
      read_vector(Layout::kGradient, chart->gradient);
    }
    layout->Blocks([&]<std::size_t b, std::size_t rank>(
                       const GlobalArraySpec<rank>& spec) {
      IOPlan<T, rank> io(context, allocator, io_bytes);
      const auto load = [&](auto& target, bool left) {
        auto& block =
            std::get<b>(target).emplace(context, allocator, spec, bounds[b]);
        reader.ReadArrayInto(layout->Name(b, left), block.Handle(), io);
      };
      load(result.blocks_, false);
      if (chart) {
        load(result.left_, true);
      }
    });
    const auto digest = MPSeriesCheckpointDigest(
        context,
        std::span(header).first(
            std::to_underlying(MPSeriesCheckpointWord::kDigest)),
        *layout, result, result.blocks_, result.left_, chart);
    context.Require(std::ranges::equal(std::span(header).last(4), digest),
                    ArrayErrorCode::kLayout);
    context.Validate([&] {
      if (chart) {
        report.reference_energy = std::real(result.corrections_[0]);
      }
      ArrayRequire(result.corrections_[0] == T(report.reference_energy) &&
                       result.corrections_[1] == T{},
                   ArrayErrorCode::kNumeric);
      T correlation{};
      for (const auto value : std::span(result.corrections_).subspan(2)) {
        ArrayRequire(
            SolverFinite(value) && std::abs(std::imag(value)) <=
                                       1e-10 * (1 + std::abs(std::real(value))),
            ArrayErrorCode::kNumeric);
        correlation += value;
      }
      ArrayRequire(SolverFinite(correlation), ArrayErrorCode::kNumeric);
      report.correlation_energy = std::real(correlation);
      report.imaginary_energy = std::imag(correlation);
      report.controlled_peak_upper_bound_bytes = ArraySizeAdd(
          payload,
          ArraySizeAdd(io_bytes,
                       ArraySizeAdd(ArrayMultiply(layout->Specs().size(),
                                                  sizeof(CheckpointEntry)),
                                    sizeof(ScratchPath))));
      report.external_payload_bytes = RMP2CheckpointCacheBytes();
      report.converged = true;
    });
    reader.Close();
  } catch (...) {
    reader.Close();
    throw;
  }
  return result;
}

template <class Reference, class Work>
ScratchPath OOMPMethod<Reference, Work>::SaveCheckpoint(
    ScratchSession& session,
    const DistributedOOMPResult<Reference, Work>& result, std::string_view name,
    std::uint64_t generation) const
  requires(kDistributed)
{
  auto& context = session.Context();
  context.Require(result.report_.output_valid && result.current_,
                  ArrayErrorCode::kLayout);
  const auto method = MP<Work::kPerturbationOrder>(reference_)
                          .WithFrozenCore(frozen_core_)
                          .WithBackend(backend_);
  using Method = std::remove_cvref_t<decltype(method)>;
  const typename Method::template CheckpointChart<const T> chart{
      result.point_.Span(), result.gradient_.Span(), result.report_.status,
      result.report_.iterations};
  return method.SaveSeriesCheckpoint(session, *result.current_, name,
                                     generation, &chart);
}

template <class Reference, class Work>
auto OOMPMethod<Reference, Work>::LoadCheckpoint(ExecutionContext& context,
                                                 std::string_view path,
                                                 std::uint64_t generation) const
  requires(kDistributed)
{
  using Provider = MPDistributedProvider<T>;
  auto result = DistributedOOMPResult<Reference, Work>(reference_);
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  context.Validate([&] {
    reference_.Validate();
    result.report_.coordinates =
        DistributedOOMPChartCounts<W>(scf, frozen_core_);
    const auto count = ArraySizeAdd(result.report_.coordinates[0],
                                    result.report_.coordinates[1]);
    ArrayRequire(ArrayMultiply(ArrayMultiply(2, count), sizeof(T)) <=
                     RMP2CheckpointAvailable(molecule, context),
                 ArrayErrorCode::kWorkspace);
    result.point_ = GtoAllocate<T>(molecule.GetAllocator(), count);
    result.gradient_ = GtoAllocate<T>(molecule.GetAllocator(), count);
  });
  const auto method = MP<Work::kPerturbationOrder>(reference_)
                          .WithFrozenCore(frozen_core_)
                          .WithBackend(backend_);
  using Method = std::remove_cvref_t<decltype(method)>;
  typename Method::template CheckpointChart<T> chart{result.point_.Span(),
                                                     result.gradient_.Span()};
  result.current_.emplace(method.template LoadSeriesCheckpoint<Provider>(
      context, path, generation, &chart));
  const auto& inner = result.current_->Report();
  auto& report = result.report_;
  report.perturbation_order = Work::kPerturbationOrder;
  report.frozen_core = inner.frozen_core;
  report.reference_energy = inner.reference_energy;
  report.total_energy = result.current_->TotalEnergy();
  report.imaginary_energy = inner.imaginary_energy;
  const auto view =
      NDArray<const T, 1>(result.gradient_.Span(), {result.gradient_.Size()});
  report.gradient_norm = NDArraySpace<T, double>(view.Size()).Norm(view);
  context.Require(SolverFinite(report.gradient_norm), ArrayErrorCode::kNumeric);
  report.primal_status = report.adjoint_status = SolverStatus::kConverged;
  report.status = chart.status;
  report.iterations = chart.iterations;
  const auto chart_bytes =
      ArraySizeAdd(result.point_.Bytes(), result.gradient_.Bytes());
  report.result_bytes =
      ArraySizeAdd(chart_bytes, result.current_->LocalBytes());
  report.resident_allocation_bytes =
      ArraySizeAdd(chart_bytes, inner.controlled_peak_upper_bound_bytes);
  report.external_payload_bytes = inner.external_payload_bytes;
  report.output_valid = true;
  return result;
}

template <class Reference, class Work>
auto OOMPMethod<Reference, Work>::RunFromCheckpoint(
    ExecutionContext& context, std::string_view path,
    std::uint64_t generation) const
  requires(kDistributed)
{
  auto result = LoadCheckpoint(context, path, generation);
  return RunCollective(context, {}, &result);
}

template <class Reference, class Work>
auto OOMPMethod<Reference, Work>::RunFromCheckpoint(
    ScratchSession& scratch, std::string_view path,
    std::uint64_t generation) const
  requires(kDistributed)
{
  auto& context = scratch.Context();
  context.Require(scratch.Scope() == StorageScope::kRankLocal,
                  ArrayErrorCode::kLayout);
  auto result = LoadCheckpoint(context, path, generation);
  return RunCollective(context, {}, &result, &scratch);
}

#endif  // Distributed MP recipes

}  // namespace autoqc
#endif  // AUTOQC_USE_HDF5

#endif  // AUTOQC_MP_CHECKPOINT_HPP
