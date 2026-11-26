#ifndef AUTOQC_CC_CHECKPOINT_HPP
#define AUTOQC_CC_CHECKPOINT_HPP

#include "cc/cc.hpp"

#if defined(AUTOQC_USE_HDF5)
#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cc/distributed_ccsd.hpp"
#include "cc/distributed_hierarchy.hpp"
#include "cc/distributed_psa.hpp"
#include "cc/distributed_rocc.hpp"
#include "cc/storage.hpp"
#include "mol/mole_io.hpp"
#include "utils/checkpoint.hpp"

namespace autoqc {

enum class CCSDCheckpointFamily : std::uint8_t {
  kRestricted,
  kGeneral,
  kUnrestricted,
  kPSA
};

template <class W, LapackScalar T, class... Dimensions>
static auto CCSDCheckpointHeader(const SCFResult<T>& scf, double scale,
                                 std::size_t frozen, Dimensions... dimensions) {
  constexpr auto family =
      std::same_as<W, RhfWaveFunction>   ? CCSDCheckpointFamily::kRestricted
      : std::same_as<W, GhfWaveFunction> ? CCSDCheckpointFamily::kGeneral
      : std::same_as<W, UhfWaveFunction> ? CCSDCheckpointFamily::kUnrestricted
                                         : CCSDCheckpointFamily::kPSA;
  // Equal SCF identities alone do not fix the numerical MO gauge.
  BasisHash hash;
  for (const auto& digest : {scf.Identity(), scf.Frame().identity,
                             scf.Molecule().View().state_hash}) {
    for (const auto byte : digest) {
      hash.Byte(byte);
    }
  }
  const auto value = [&]<class U>(U x) {
    hash.Word(std::bit_cast<std::uint64_t>(std::real(x)));
    if constexpr (!std::same_as<U, double>) {
      hash.Word(std::bit_cast<std::uint64_t>(std::imag(x)));
    }
  };
  const auto rank = scf.Report().rank;
  hash.Word(rank);
  value(scale);
  value(scf.Report().energy);
  if constexpr (family == CCSDCheckpointFamily::kPSA) {
    hash.Text("PSA-T[1]R[1]-biorthogonal-v1");
  }
  for (std::size_t spin = 0; spin < scf.Channels(); ++spin) {
    for (const auto x : scf.Occupations(spin)) {
      value(x);
    }
    for (const auto x : scf.Energies(spin)) {
      value(x);
    }
    const auto c = scf.Coefficients(spin), f = scf.Fock(spin);
    for (std::size_t i = 0; i < c.shape()[0]; ++i) {
      for (std::size_t j = 0; j < rank; ++j) {
        value(c.At({i, j}));
      }
      for (std::size_t j = 0; j < f.shape()[1]; ++j) {
        value(f.At({i, j}));
      }
    }
  }
  std::array<std::uint64_t, 8 + sizeof...(Dimensions)> header{
      0x41514343435344, 1, static_cast<std::uint64_t>(family), frozen,
      static_cast<std::uint64_t>(dimensions)...};
  EncodeMoleDigest(hash.Finish(), std::span(header).last(4));
  return header;
}

template <LapackScalar T>
static auto CCSDCheckpointArrays(std::size_t no, std::size_t nv) {
  return std::array{CheckpointArray<std::uint64_t, 1>("ccsd_header", {10}),
                    CheckpointArray<T, 2>("t1", {no, nv}),
                    CheckpointArray<T, 4>("t2", {no, no, nv, nv})};
}

template <LapackScalar T>
static auto ReserveCCSDCheckpoint(const Mole& molecule,
                                  const ExecutionContext& context,
                                  std::size_t entries,
                                  std::size_t payload_bytes = 0) {
  constexpr HdfCacheLimits cache;
  constexpr auto external =
      cache.chunk_bytes + cache.metadata_bytes + cache.sieve_bytes;
  const auto io = IOPlan<T, 4>::Query(4096);
  const auto header_io = IOPlan<std::uint64_t, 1>::Query(4096);
  const auto controlled =
      ArrayMultiply(entries, sizeof(CheckpointEntry)) + sizeof(ScratchPath) +
      std::max(io.packed_bytes + io.converted_bytes, header_io.packed_bytes);
  const auto owner = molecule.ResourceOwner();
  context.Require(context.Size() == 1, ArrayErrorCode::kLayout);
  context.Require(ArraySizeAdd(payload_bytes, external + controlled) <=
                      std::min(owner->AvailableBytes(), context.MemoryLimit()),
                  ArrayErrorCode::kWorkspace);
  return owner->ReserveExternalBytes(external);
}

template <LapackScalar T, std::size_t n>
static auto CCSDCheckpointMemory(
    const std::array<CheckpointArraySpec, n>& specs, std::size_t alignment) {
  TensorMemoryPlan<T, n - 1> memory;
  for (const auto& spec : std::span(specs).subspan(1)) {
    memory.Add(std::span(spec.shape).first(spec.rank), alignment);
  }
  return memory;
}

template <class T, std::size_t n, class Process>
static void VisitCCSDCheckpointBlocks(
    const std::array<CheckpointArraySpec, n>& specs, std::span<T> storage,
    std::size_t alignment, Process&& process) {
  const auto memory =
      CCSDCheckpointMemory<std::remove_const_t<T>>(specs, alignment);
  ArrayRequire(storage.size() == memory.elements, ArrayErrorCode::kShape);
  for (std::size_t block = 0; block + 1 < n; ++block) {
    const auto& spec = specs[block + 1];
    const auto data =
        storage.subspan(memory.offsets[block], memory.counts[block]);
    const auto apply = [&]<std::size_t rank> {
      std::array<std::size_t, rank> shape{};
      std::copy_n(spec.shape.begin(), rank, shape.begin());
      process(spec.name, NDArray<T, rank>(data, shape));
    };
    switch (spec.rank) {
      case 1:
        apply.template operator()<1>();
        break;
      case 2:
        apply.template operator()<2>();
        break;
      case 4:
        apply.template operator()<4>();
        break;
      default:
        throw ArrayError(ArrayErrorCode::kLayout);
    }
  }
}

template <LapackScalar T, std::size_t n, std::size_t words>
static ScratchPath SaveCCSDCheckpoint(
    ScratchSession& session, const Mole& molecule, std::string_view name,
    std::uint64_t generation, const std::array<std::uint64_t, words>& header,
    const std::array<CheckpointArraySpec, n>& specs,
    std::span<const T> amplitudes, std::size_t alignment) {
  ArrayRequire(session.Scope() == StorageScope::kSerial,
               ArrayErrorCode::kLayout);
  const auto reserve = ReserveCCSDCheckpoint<T>(molecule, session.Context(), n);
  const auto allocator = molecule.GetAllocator();
  CheckpointPlan plan(session, allocator, name, specs);
  auto writer = plan.Begin(generation);
  try {
    const auto write = [&]<class U, std::size_t rank>(
                           std::string_view key, NDArray<const U, rank> view) {
      IOPlan<U, rank> io(allocator, 4096);
      writer.WriteBlock(key, {}, view, io);
    };
    write("ccsd_header", NDArray<const std::uint64_t, 1>(header, {words}));
    VisitCCSDCheckpointBlocks(specs, amplitudes, alignment, write);
    writer.Commit();
  } catch (...) {
    writer.Abort();
    throw;
  }
  ScratchPath path;
  path.Assign(plan.Path());
  return path;
}

template <LapackScalar T, std::size_t n, std::size_t words>
static Buffer<T> ReadCCSDCheckpoint(
    ExecutionContext& context, const Mole& molecule, std::string_view path,
    std::uint64_t generation, const std::array<std::uint64_t, words>& expected,
    const std::array<CheckpointArraySpec, n>& specs, std::size_t alignment) {
  const auto memory = CCSDCheckpointMemory<T>(specs, alignment);
  const auto reserve =
      ReserveCCSDCheckpoint<T>(molecule, context, n, memory.Bytes());
  const auto allocator = molecule.GetAllocator();
  CheckpointReader reader(context, allocator, path, specs, {}, generation);
  Buffer<T> amplitudes;
  try {
    const auto read = [&]<class U, std::size_t rank>(std::string_view key,
                                                     NDArray<U, rank> view) {
      IOPlan<U, rank> io(allocator, 4096);
      reader.ReadBlockInto(key, {}, view, io);
    };
    std::array<std::uint64_t, words> header{};
    read("ccsd_header", NDArray<std::uint64_t, 1>(header, {words}));
    ArrayRequire(header == expected, ArrayErrorCode::kLayout);
    std::optional<Buffer<T>> cold;
    // Alignment padding participates in the solver's flat dot products.
    amplitudes = InitializeCCSDStorage(
        memory, allocator, molecule.ResourceOwner()->AvailableBytes(), cold);
    VisitCCSDCheckpointBlocks(specs, amplitudes.Span(), alignment, read);
    ArrayRequire(std::ranges::all_of(amplitudes.Span(),
                                     [](T x) { return SolverFinite(x); }),
                 ArrayErrorCode::kNumeric);
    reader.Close();
  } catch (...) {
    reader.Close();
    throw;
  }
  return amplitudes;
}

template <class Reference>
ScratchPath CCSDMethod<Reference>::SaveCheckpoint(
    ScratchSession& session, const CCSDResult<T>& result, std::string_view name,
    std::uint64_t generation) const {
  reference_.Validate();
  const auto& scf = reference_.SCF();
  const auto& report = result.Report();
  const auto no = report.occupied, nv = report.virtuals;
  const auto header = CCSDCheckpointHeader<W>(
      scf, reference_.HamiltonianModel().CoulombScale(), frozen_core_, no, nv);
  ArrayRequire(result.Reference().Frame() == scf.Frame() &&
                   header == CCSDCheckpointHeader<W>(
                                 result.Reference(), result.coulomb_scale_,
                                 report.frozen_core, no, nv),
               ArrayErrorCode::kLayout);
  return SaveCCSDCheckpoint(session, scf.Molecule(), name, generation, header,
                            CCSDCheckpointArrays<T>(no, nv),
                            result.amplitudes_.Span(), alignof(T));
}

template <class Reference>
Buffer<typename CCSDMethod<Reference>::T> CCSDMethod<Reference>::LoadCheckpoint(
    ExecutionContext& context, std::string_view path,
    std::uint64_t generation) const {
  reference_.Validate();
  context.Require(context.Size() == 1, ArrayErrorCode::kLayout);
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto [no, nv] = [&] {
    auto columns =
        GtoAllocate<std::size_t>(molecule.GetAllocator(), scf.Report().rank);
    return SelectCorrelatedColumns(scf.Occupations(), frozen_core_,
                                   columns.Span(),
                                   std::same_as<W, RhfWaveFunction> ? 2 : 1);
  }();
  const auto expected = CCSDCheckpointHeader<W>(
      scf, reference_.HamiltonianModel().CoulombScale(), frozen_core_, no, nv);
  return ReadCCSDCheckpoint<T>(context, molecule, path, generation, expected,
                               CCSDCheckpointArrays<T>(no, nv), alignof(T));
}

template <class Reference>
CCSDResult<typename CCSDMethod<Reference>::T>
CCSDMethod<Reference>::RunFromCheckpoint(ExecutionContext& context,
                                         std::string_view path,
                                         std::uint64_t generation) const {
  return RunWithIntegrals(nullptr, LoadCheckpoint(context, path, generation));
}

template <class Reference>
CCSDResult<typename CCSDMethod<Reference>::T>
CCSDMethod<Reference>::RunFromCheckpoint(ScratchSession& scratch,
                                         std::string_view path,
                                         std::uint64_t generation) const
  requires(std::same_as<W, RhfWaveFunction> && std::same_as<T, double>)
{
  return RunWithIntegrals(RCCSDDiskIntegrals(scratch),
                          LoadCheckpoint(scratch.Context(), path, generation));
}

template <LapackScalar T>
static auto UnrestrictedCCSDCheckpointArrays(
    const std::array<std::size_t, 2>& no, const std::array<std::size_t, 2>& nv,
    std::size_t words) {
  constexpr std::array<std::string_view, 5> names{"t1_alpha", "t1_beta",
                                                  "t2_aa", "t2_ab", "t2_bb"};
  std::array<CheckpointArraySpec, 6> specs{};
  specs[0] = CheckpointArray<std::uint64_t, 1>("ccsd_header", {words});
  for (std::size_t block = 0; block < names.size(); ++block) {
    const auto slot = block + 56;
    const auto shape = UnrestrictedCCSDShape(slot, no, nv);
    if (kUnrestrictedCCSDSlots[slot][0] == 2) {
      specs[block + 1] =
          CheckpointArray<T, 2>(names[block], {shape[0], shape[1]});
    } else {
      specs[block + 1] = CheckpointArray<T, 4>(names[block], shape);
    }
  }
  return specs;
}

template <class Reference>
ScratchPath UnrestrictedCCSDMethod<Reference>::SaveCheckpoint(
    ScratchSession& session, const UnrestrictedCCSDResult<T>& result,
    std::string_view name, std::uint64_t generation) const {
  reference_.Validate();
  const auto& scf = reference_.SCF();
  const auto& report = result.Report();
  const auto no = report.spin_occupied, nv = report.spin_virtuals;
  const auto header = CCSDCheckpointHeader<UhfWaveFunction>(
      scf, reference_.HamiltonianModel().CoulombScale(), frozen_core_, no[0],
      no[1], nv[0], nv[1]);
  ArrayRequire(
      result.Reference().Frame() == scf.Frame() &&
          header == CCSDCheckpointHeader<UhfWaveFunction>(
                        result.Reference(), result.coulomb_scale_,
                        report.frozen_core, no[0], no[1], nv[0], nv[1]),
      ArrayErrorCode::kLayout);
  return SaveCCSDCheckpoint(
      session, scf.Molecule(), name, generation, header,
      UnrestrictedCCSDCheckpointArrays<T>(no, nv, header.size()),
      result.amplitudes_.Span(), kDefaultAlignment);
}

template <class Reference>
UnrestrictedCCSDResult<typename UnrestrictedCCSDMethod<Reference>::T>
UnrestrictedCCSDMethod<Reference>::RunFromCheckpoint(
    ExecutionContext& context, std::string_view path,
    std::uint64_t generation) const {
  reference_.Validate();
  context.Require(context.Size() == 1, ArrayErrorCode::kLayout);
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  std::array<std::size_t, 2> no{}, nv{};
  {
    auto columns =
        GtoAllocate<std::size_t>(molecule.GetAllocator(), scf.Report().rank);
    for (std::size_t spin = 0; spin < 2; ++spin) {
      const auto [occupied, virtuals] = SelectCorrelatedColumns(
          scf.Occupations(spin), frozen_core_, columns.Span());
      no[spin] = occupied;
      nv[spin] = virtuals;
    }
  }
  const auto header = CCSDCheckpointHeader<UhfWaveFunction>(
      scf, reference_.HamiltonianModel().CoulombScale(), frozen_core_, no[0],
      no[1], nv[0], nv[1]);
  return RunWithAmplitudes(ReadCCSDCheckpoint<T>(
      context, molecule, path, generation, header,
      UnrestrictedCCSDCheckpointArrays<T>(no, nv, header.size()),
      kDefaultAlignment));
}

template <LapackScalar T>
static auto PSACCSDCheckpointArrays(const std::array<std::size_t, 3>& domains,
                                    std::size_t words) {
  constexpr std::array<std::string_view, 9> names{"t_dv",   "t_do",   "t_ov",
                                                  "t_ddvv", "t_ddvo", "t_ddoo",
                                                  "t_odvv", "t_odvo", "t_oovv"};
  const auto shapes = PSACCSDStorageShapes(domains[0], domains[1], domains[2]);
  std::array<CheckpointArraySpec, 10> specs{};
  specs[0] = CheckpointArray<std::uint64_t, 1>("ccsd_header", {words});
  for (std::size_t block = 0; block < names.size(); ++block) {
    const auto& shape = shapes[block];
    auto& spec = specs[block + 1];
    switch (PSACCSDStorageRank(static_cast<PSACCSDTensor>(block))) {
      case 1:
        spec = CheckpointArray<T, 1>(names[block], {shape[0]});
        break;
      case 2:
        spec = CheckpointArray<T, 2>(names[block], {shape[0], shape[1]});
        break;
      case 4:
        spec = CheckpointArray<T, 4>(names[block], shape);
        break;
      default:
        throw ArrayError(ArrayErrorCode::kLayout);
    }
  }
  return specs;
}

template <class Reference>
ScratchPath RestrictedOpenShellCCSDMethod<Reference>::SaveCheckpoint(
    ScratchSession& session, const RestrictedOpenShellCCSDResult<T>& result,
    std::string_view name, std::uint64_t generation) const {
  reference_.Validate();
  const auto& scf = reference_.SCF();
  const auto domains = result.Domains();
  const auto [d, o, v] = domains;
  const auto majority = result.MajoritySpin();
  const auto header = CCSDCheckpointHeader<RohfWaveFunction>(
      scf, reference_.HamiltonianModel().CoulombScale(), frozen_core_, d, o, v,
      majority);
  ArrayRequire(
      result.Reference().Frame() == scf.Frame() &&
          header == CCSDCheckpointHeader<RohfWaveFunction>(
                        result.Reference(), result.coulomb_scale_,
                        result.Report().frozen_core, d, o, v, majority),
      ArrayErrorCode::kLayout);
  return SaveCCSDCheckpoint(session, scf.Molecule(), name, generation, header,
                            PSACCSDCheckpointArrays<T>(domains, header.size()),
                            result.amplitudes_.Span(), kDefaultAlignment);
}

template <class Reference>
RestrictedOpenShellCCSDResult<
    typename RestrictedOpenShellCCSDMethod<Reference>::T>
RestrictedOpenShellCCSDMethod<Reference>::RunFromCheckpoint(
    ExecutionContext& context, std::string_view path,
    std::uint64_t generation) const {
  reference_.Validate();
  context.Require(context.Size() == 1, ArrayErrorCode::kLayout);
  const auto& scf = reference_.SCF();
  const auto& molecule = scf.Molecule();
  const auto [domains, majority] = [&] {
    auto columns =
        GtoAllocate<std::size_t>(molecule.GetAllocator(), scf.Report().rank);
    return SelectPSACCSDColumns(scf.Occupations(0), scf.Occupations(1),
                                frozen_core_, columns.Span());
  }();
  const auto [d, o, v] = domains;
  const auto header = CCSDCheckpointHeader<RohfWaveFunction>(
      scf, reference_.HamiltonianModel().CoulombScale(), frozen_core_, d, o, v,
      majority);
  return RunWithAmplitudes(ReadCCSDCheckpoint<T>(
      context, molecule, path, generation, header,
      PSACCSDCheckpointArrays<T>(domains, header.size()), kDefaultAlignment));
}

enum class DistributedCCSDCheckpointField : std::uint8_t {
  kReference = 8,
  kFields = 12,
  kBuild = 16,
  kStatus = 17,
  kIterations = 18,
  kEnergyReal = 19,
  kEnergyImaginary = 20,
  kResidual = 21,
  kPayload = 22
};

static constexpr auto DistributedCCSDCheckpointIndex(
    DistributedCCSDCheckpointField field) {
  return static_cast<std::size_t>(field);
}

using DistributedCCSDCheckpointHeader = std::array<std::uint64_t, 26>;

template <LapackScalar T, std::size_t rank>
static void HashDistributedCCSDTile(std::array<std::uint64_t, 4>& digest,
                                    std::size_t slot, const auto& array,
                                    std::size_t id,
                                    NDArray<const T, rank> values) {
  BasisHash hash;
  hash.Word(slot);
  hash.Word(rank);
  for (const auto& dimensions :
       {array.Shape(), array.TileOrigin(id), array.TileShape(id)}) {
    for (auto extent : dimensions) {
      hash.Word(extent);
    }
  }
  for (std::size_t j = 0; j < values.Size(); ++j) {
    const auto value = values.Read(j);
    ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    for (const auto word : GlobalArrayScalarWords(value)) {
      hash.Word(word);
    }
  }
  std::array<std::uint64_t, 4> words{};
  EncodeMoleDigest(hash.Finish(), words);
  for (std::size_t j = 0; j < digest.size(); ++j) {
    digest[j] ^= words[j];
  }
}
template <LapackScalar T, std::size_t rank>
static void HashDistributedCCSDTiles(std::array<std::uint64_t, 4>& digest,
                                     std::size_t slot,
                                     GlobalArrayView<const T, rank> view) {
  const auto& array = view.Descriptor();
  for (std::size_t i = 0; i < array.LocalTileCount(); ++i) {
    const auto id = array.LocalTileId(i);
    const auto tile = view.LocalTile(id);
    HashDistributedCCSDTile(digest, slot, array, id, tile.View());
  }
}

static inline auto DistributedCCSDCheckpointDigest(
    ExecutionContext& context, const std::array<std::uint64_t, 4>& local,
    std::span<const std::uint64_t> metadata = {}) {
  // Hash each logical tile once, independent of the number of owners.
  std::array<std::uint64_t, 4> digest{};
  for (int rank = 0; rank < context.Size(); ++rank) {
    auto words = local;
    context.Broadcast(std::span(words), rank);
    for (std::size_t i = 0; i < digest.size(); ++i) {
      digest[i] ^= words[i];
    }
  }
  BasisHash hash;
  for (const auto word : metadata) {
    hash.Word(word);
  }
  for (const auto word : digest) {
    hash.Word(word);
  }
  EncodeMoleDigest(hash.Finish(), digest);
  return digest;
}

template <LapackScalar T, DistributedCCSDForm form>
static constexpr auto DistributedCCSDRecipeIdentities() {
  const auto recipe = []<class R, class G> {
    constexpr bool restricted = form == DistributedCCSDForm::kRestricted;
    return DistributedWickEquationPlan<
        T, std::conditional_t<restricted, R, G>>::RecipeIdentity();
  };
  return std::array{
      recipe.template operator()<CompactRestrictedCCSDEnergyPlanRecipeData,
                                 CompactCanonicalCCSDEnergyPlanRecipeData>(),
      recipe.template operator()<CompactRestrictedCCSDSinglesPlanRecipeData,
                                 CompactCanonicalCCSDSinglesPlanRecipeData>(),
      recipe.template operator()<CompactRestrictedCCSDDoublesPlanRecipeData,
                                 CompactCanonicalCCSDDoublesPlanRecipeData>()};
}

template <LapackScalar T, DistributedCCSDForm form>
static DistributedCCSDCheckpointHeader DescribeDistributedCCSDCheckpoint(
    ExecutionContext& context,
    const typename DistributedCCSDResult<T, form>::Fields* fields,
    std::span<const double> occupied, std::span<const double> virtuals,
    const std::array<std::uint64_t, 4>& reference_identity) {
  using Key = DistributedCCSDCheckpointField;
  const auto index = DistributedCCSDCheckpointIndex;
  context.MatchWords(reference_identity);
  context.Require(std::ranges::any_of(reference_identity,
                                      [](auto word) { return word != 0; }),
                  ArrayErrorCode::kLayout);
  const auto recipes = DistributedCCSDRecipeIdentities<T, form>();
  DistributedCCSDCheckpointHeader header{
      0x41514443435344, fields ? 1UZ : 2UZ, ArrayMpiTypeTag<T>(),
      recipes[0],       recipes[1],         recipes[2],
      occupied.size(),  virtuals.size()};
  std::ranges::copy(reference_identity,
                    header.begin() + index(Key::kReference));
  std::array<std::uint64_t, 4> local{};
  std::array<std::uint64_t,
             1 + 4 * std::tuple_size_v<
                         typename DistributedCCSDResult<T, form>::Fields>>
      replicas{};
  BasisHash hash;
  // Molecular fields are re-derived from the bound scientific input.
  // AO-to-MO tiling can change their last bits with the execution budget.
  if (fields) {
    context.Validate([&] {
      for (std::size_t i = 0; i < fields->size(); ++i) {
        std::visit(
            [&](auto view) {
              if (view.Descriptor().Distribution() !=
                  GlobalArrayDistribution::kReplicated) {
                HashDistributedCCSDTiles(local, i, view);
                return;
              }
              replicas[0] |= std::uint64_t{1} << i;
              std::array<std::uint64_t, 4> replica{};
              HashDistributedCCSDTiles(replica, i, view);
              std::ranges::copy(replica,
                                replicas.begin() + 1 + i * replica.size());
              if (context.Rank() == 0) {
                for (std::size_t j = 0; j < local.size(); ++j) {
                  local[j] ^= replica[j];
                }
              }
            },
            (*fields)[i]);
      }
    });
    context.MatchWords(replicas);
    const auto digest = DistributedCCSDCheckpointDigest(context, local);
    for (const auto word : digest) {
      hash.Word(word);
    }
  }
  for (const auto energies : {occupied, virtuals}) {
    for (const auto value : energies) {
      hash.Word(std::bit_cast<std::uint64_t>(value));
    }
  }
  EncodeMoleDigest(hash.Finish(),
                   std::span(header).subspan(index(Key::kFields), 4));
  BasisHash build;
  build.Word(__cplusplus);
#if defined(__VERSION__)
  build.Text(__VERSION__);
#endif
  std::array<std::uint64_t, 4> compiler{};
  EncodeMoleDigest(build.Finish(), compiler);
  header[index(Key::kBuild)] = compiler[0];
  return header;
}

template <LapackScalar T>
static auto DistributedCCSDAmplitudeDigest(
    ExecutionContext& context, const DistributedCCSDCheckpointHeader& header,
    GlobalArrayView<const T, 2> t1, GlobalArrayView<const T, 4> t2) {
  std::array<std::uint64_t, 4> local{};
  context.Validate([&] {
    HashDistributedCCSDTiles(local, 0, t1);
    HashDistributedCCSDTiles(local, 1, t2);
  });
  return DistributedCCSDCheckpointDigest(
      context, local, std::span(header).first(header.size() - 4));
}

static constexpr std::size_t DistributedCCSDCheckpointCacheBytes() {
  constexpr HdfCacheLimits cache;
  return cache.chunk_bytes + cache.metadata_bytes + cache.sieve_bytes;
}

template <LapackScalar T, class Use>
static decltype(auto) WithDistributedCCSDCheckpointIO(ExecutionContext& context,
                                                      BudgetAllocator<>& budget,
                                                      Use&& use,
                                                      std::size_t entries = 3) {
  constexpr auto external = DistributedCCSDCheckpointCacheBytes();
  const auto fixed = ArraySizeAdd(
      ArrayMultiply(entries, sizeof(CheckpointEntry)), sizeof(ScratchPath));
  constexpr auto maximum_io = 64UZ << 10;
  constexpr auto minimum_io =
      sizeof(T) +
      (kStorageComplex<T> ? sizeof(typename IOPlan<T, 4>::Wire) : 0);
  const auto process = AcquireDefaultResources();
  std::optional<BudgetAllocator<>::Reservation> tracked;
  std::optional<BudgetAllocator<true>::Reservation> reserved;
  std::size_t local = 0;
  context.Validate([&] {
    const auto room = budget.AvailableBytes();
    ArrayRequire(room >= external + fixed + minimum_io,
                 ArrayErrorCode::kWorkspace);
    auto storage = budget.ReserveBytes(external);
    auto provider = process->ReserveBytes(external);
    ArrayRequire(static_cast<bool>(storage) && static_cast<bool>(provider),
                 ArrayErrorCode::kWorkspace);
    tracked.emplace(std::move(storage).Value());
    reserved.emplace(std::move(provider).Value());
    local = std::min(maximum_io, room - external - fixed);
  });
  const auto shared = maximum_io - context.MaxCount(maximum_io - local);
  return use(budget.GetAllocator(), shared);
}

template <LapackScalar T>
static auto UnrestrictedCCSDRecipeDigest() {
  const auto id = []<class Recipe> {
    return DistributedWickEquationPlan<T, Recipe>::RecipeIdentity();
  };
  BasisHash hash;
  for (const auto key : std::array{
           id.template
           operator()<CompactUnrestrictedCCSDEnergyPlanRecipeData>(),
           id.template
           operator()<CompactUnrestrictedCCSDSinglesAlphaPlanRecipeData>(),
           id.template
           operator()<CompactUnrestrictedCCSDSinglesBetaPlanRecipeData>(),
           id.template
           operator()<CompactUnrestrictedCCSDDoublesAAPlanRecipeData>(),
           id.template
           operator()<CompactUnrestrictedCCSDDoublesABPlanRecipeData>(),
           id.template
           operator()<CompactUnrestrictedCCSDDoublesBBPlanRecipeData>()}) {
    hash.Word(key);
  }
  std::array<std::uint64_t, 4> digest{};
  EncodeMoleDigest(hash.Finish(), digest);
  return digest;
}

static inline std::uint64_t CCSDCheckpointBuildIdentity(
    [[maybe_unused]] GtoBackend backend) {
  BasisHash build;
  build.Word(__cplusplus);
#if defined(__VERSION__)
  build.Text(__VERSION__);
#endif
#if defined(__GLIBCXX__)
  build.Word(__GLIBCXX__);
#endif
#if defined(_LIBCPP_VERSION)
  build.Word(_LIBCPP_VERSION);
#endif
#if defined(AUTOQC_MD_BUILD)
  if (backend == GtoBackend::kMd) {
    build.Text(AUTOQC_MD_BUILD);
  }
#endif
#if defined(AUTOQC_LIBCINT_BUILD)
  if (backend == GtoBackend::kLibcint) {
    build.Text(AUTOQC_LIBCINT_BUILD);
  }
#endif
  std::array<std::uint64_t, 4> version{};
  EncodeMoleDigest(build.Finish(), version);
  return version[0];
}

template <class Reference>
static DistributedCCSDCheckpointHeader DescribeFixedUnrestrictedCCSD(
    const Reference& reference, GtoBackend backend, std::size_t frozen,
    const std::array<std::size_t, 2>& no,
    const std::array<std::size_t, 2>& nv) {
  using T = Reference::Scalar;
  using Key = DistributedCCSDCheckpointField;
  const auto index = DistributedCCSDCheckpointIndex;
  DistributedCCSDCheckpointHeader header{0x4151554343534446ULL, 1,
                                         ArrayMpiTypeTag<T>()};
  const auto recipes = UnrestrictedCCSDRecipeDigest<T>();
  std::ranges::copy(recipes, header.begin() + 3);
  BasisHash scientific;
  scientific.Text("autoqc-uhf-fixed-distributed-ccsd-v1");
  scientific.Word(std::to_underlying(backend));
  for (const auto word : CCSDCheckpointHeader<UhfWaveFunction>(
           reference.SCF(), reference.HamiltonianModel().CoulombScale(), frozen,
           no[0], no[1], nv[0], nv[1])) {
    scientific.Word(word);
  }
  EncodeMoleDigest(scientific.Finish(),
                   std::span(header).subspan(index(Key::kReference), 4));
  header[index(Key::kBuild)] = CCSDCheckpointBuildIdentity(backend);
  return header;
}

template <std::size_t rank, class State, class Visit>
static void VisitUnrestrictedCCSDCheckpointState(
    State& state, std::span<const CheckpointArraySpec> specs, Visit&& visit) {
  auto& arrays = [&]() -> auto& {
    if constexpr (rank == 2) {
      return state.singles;
    } else {
      return state.doubles;
    }
  }();
  constexpr auto begin = rank == 2 ? 1UZ : 3UZ;
  for (std::size_t k = 0; k < arrays.size(); ++k) {
    visit(specs[begin + k].name, begin + k, arrays[k]->Handle());
  }
}

template <class State>
static auto FixedUnrestrictedCCSDDigest(
    ExecutionContext& context, const DistributedCCSDCheckpointHeader& header,
    std::span<const CheckpointArraySpec> specs, const State& state) {
  std::array<std::uint64_t, 4> local{};
  context.Validate([&] {
    const auto hash = [&](auto, std::size_t slot, auto array) {
      HashDistributedCCSDTiles(local, slot, array);
    };
    VisitUnrestrictedCCSDCheckpointState<2>(state, specs, hash);
    VisitUnrestrictedCCSDCheckpointState<4>(state, specs, hash);
  });
  return DistributedCCSDCheckpointDigest(
      context, local,
      std::span(header).first(DistributedCCSDCheckpointIndex(
          DistributedCCSDCheckpointField::kPayload)));
}

static inline std::size_t CCSDCheckpointAvailable(const Mole& molecule,
                                                  ExecutionContext& context) {
  const auto owner = molecule.ResourceOwner();
  ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
  const auto process = AcquireDefaultResources();
  const auto used = process->Limit() - process->AvailableBytes();
  const auto limit = context.MemoryLimit();
  return std::min(owner->AvailableBytes(), limit - std::min(limit, used));
}

template <class Reference>
std::pair<DistributedUnrestrictedCCSDResult<
              typename UnrestrictedCCSDMethod<Reference>::T>,
          ScratchPath>
UnrestrictedCCSDMethod<Reference>::RunAndSaveCheckpoint(
    ScratchSession& session, std::string_view name, std::uint64_t generation,
    ScratchSession* scratch) const {
  using Key = DistributedCCSDCheckpointField;
  const auto index = DistributedCCSDCheckpointIndex;
  auto& context = session.Context();
  context.Require(
      generation != 0 && session.Scope() != StorageScope::kRankLocal,
      ArrayErrorCode::kLayout);
  auto result = RunCollective(context, scratch, nullptr, nullptr, true);
  const auto& cc = result.Report();
  const auto specs = UnrestrictedCCSDCheckpointArrays<T>(
      cc.spin_occupied, cc.spin_virtuals,
      DistributedCCSDCheckpointHeader{}.size());
  auto header = DescribeFixedUnrestrictedCCSD(
      reference_, backend_, frozen_core_, cc.spin_occupied, cc.spin_virtuals);
  header[index(Key::kStatus)] = std::to_underlying(cc.status);
  header[index(Key::kIterations)] = cc.iterations;
  header[index(Key::kEnergyReal)] =
      std::bit_cast<std::uint64_t>(cc.correlation_energy);
  header[index(Key::kEnergyImaginary)] =
      std::bit_cast<std::uint64_t>(cc.imaginary_energy);
  header[index(Key::kResidual)] =
      std::bit_cast<std::uint64_t>(cc.residual_norm);
  context.MatchWords(header);
  std::ranges::copy(
      FixedUnrestrictedCCSDDigest(context, header, specs, result.right_),
      header.begin() + index(Key::kPayload));
  const auto& mol = reference_.SCF().Molecule();
  BudgetAllocator budget(mol.GetAllocator(),
                         CCSDCheckpointAvailable(mol, context));
  const auto path = WithDistributedCCSDCheckpointIO<T>(
      context, budget,
      [&](Allocator allocator, std::size_t bytes) {
        CheckpointPlan plan(session, allocator, name, specs, HdfBackend::kAuto,
                            true);
        auto writer = plan.Begin(generation);
        try {
          {
            IOPlan<std::uint64_t, 1> io(context, allocator, bytes);
            const auto words = std::span(header).first(
                context.Rank() == 0 ? header.size() : 0);
            writer.WriteBlock(specs[0].name, {},
                              NDArray<std::uint64_t, 1>(words, {words.size()}),
                              io);
          }
          const auto write = [&]<std::size_t rank> {
            IOPlan<T, rank> io(context, allocator, bytes);
            VisitUnrestrictedCCSDCheckpointState<rank>(
                std::as_const(result.right_), specs,
                [&](auto key, auto, auto array) {
                  writer.WriteArray(key, array, io);
                });
          };
          write.template operator()<2>();
          write.template operator()<4>();
          writer.Commit();
        } catch (...) {
          writer.Abort();
          plan.DiscardStaging();
          throw;
        }
        ScratchPath path;
        path.Assign(plan.Path());
        return path;
      },
      specs.size());
  result.report_.controlled_peak_upper_bound_bytes =
      std::max(result.report_.controlled_peak_upper_bound_bytes,
               ArraySizeAdd(result.LocalBytes(), budget.Stats().peak_bytes));
  result.report_.external_payload_bytes =
      std::max(result.report_.external_payload_bytes,
               DistributedCCSDCheckpointCacheBytes());
  return {std::move(result), path};
}

template <class Reference>
DistributedUnrestrictedCCSDResult<typename UnrestrictedCCSDMethod<Reference>::T>
UnrestrictedCCSDMethod<Reference>::RunCollectiveFromCheckpoint(
    ExecutionContext& context, std::string_view path, std::uint64_t generation,
    ScratchSession* scratch) const {
  using Result = DistributedUnrestrictedCCSDResult<T>;
  using Key = DistributedCCSDCheckpointField;
  const auto index = DistributedCCSDCheckpointIndex;
  const auto& scf = reference_.SCF();
  const auto& mol = scf.Molecule();
  const auto allocator = mol.GetAllocator();
  std::array<std::size_t, 2> no{}, nv{};
  DistributedCCSDCheckpointHeader expected{}, header{};
  std::optional<typename Result::StateLayout> layout;
  context.Validate([&] {
    reference_.Validate();
    ArrayRequire(bool(mol.ResourceOwner()), ArrayErrorCode::kWorkspace);
    for (std::size_t spin = 0; spin < no.size(); ++spin) {
      const auto occupation = scf.Occupations(spin);
      const auto filled =
          static_cast<std::size_t>(std::ranges::count(occupation, 1.));
      const auto empty =
          static_cast<std::size_t>(std::ranges::count(occupation, 0.));
      ArrayRequire(
          filled + empty == occupation.size() && frozen_core_ <= filled,
          ArrayErrorCode::kLayout);
      no[spin] = filled - frozen_core_;
      nv[spin] = empty;
    }
    layout.emplace(context, no, nv);
    expected = DescribeFixedUnrestrictedCCSD(reference_, backend_, frozen_core_,
                                             no, nv);
  });
  context.MatchWords(expected);
  const auto specs = UnrestrictedCCSDCheckpointArrays<T>(no, nv, header.size());
  const bool shared = context.Size() > 1;
  const HdfStoragePolicy policy{
      .scope = shared ? StorageScope::kShared : StorageScope::kSerial,
      .allow_root_streaming = shared,
      .shared_path = shared};
  Result loaded(scf);
  BudgetAllocator budget(allocator, CCSDCheckpointAvailable(mol, context));
  std::optional<BudgetAllocator<>::Reservation> retained;
  context.Validate([&] {
    auto hold = budget.ReserveBytes(layout->Bytes());
    ArrayRequire(bool(hold), ArrayErrorCode::kWorkspace);
    retained.emplace(std::move(hold).Value());
  });
  WithDistributedCCSDCheckpointIO<T>(
      context, budget,
      [&](Allocator a, std::size_t bytes) {
        CheckpointReader reader(context, a, path, specs, policy, generation);
        try {
          {
            IOPlan<std::uint64_t, 1> io(context, a, bytes);
            const auto words = std::span(header).first(
                context.Rank() == 0 ? header.size() : 0);
            reader.ReadBlockInto(
                specs[0].name, {},
                NDArray<std::uint64_t, 1>(words, {words.size()}), io);
          }
          context.Broadcast(std::span(header), 0);
          context.Require(std::ranges::equal(
                              std::span(header).first(index(Key::kStatus)),
                              std::span(expected).first(index(Key::kStatus))),
                          ArrayErrorCode::kLayout);
          loaded.right_.Allocate(context, allocator, *layout,
                                 CCSDCheckpointAvailable(mol, context));
          const auto read = [&]<std::size_t rank> {
            IOPlan<T, rank> io(context, a, bytes);
            VisitUnrestrictedCCSDCheckpointState<rank>(
                loaded.right_, specs, [&](auto key, auto, auto array) {
                  reader.ReadArrayInto(key, array, io);
                });
          };
          read.template operator()<2>();
          read.template operator()<4>();
          const auto digest = FixedUnrestrictedCCSDDigest(context, header,
                                                          specs, loaded.right_);
          context.Require(std::ranges::equal(digest, std::span(header).last(4)),
                          ArrayErrorCode::kLayout);
        } catch (...) {
          reader.Close();
          throw;
        }
        reader.Close();
      },
      specs.size());
  const auto io_peak =
      ArraySizeAdd(loaded.LocalBytes(), budget.Stats().peak_bytes);
  auto result = RunCollective(context, scratch, nullptr, &loaded);
  result.report_.controlled_peak_upper_bound_bytes =
      std::max(result.report_.controlled_peak_upper_bound_bytes, io_peak);
  result.report_.external_payload_bytes =
      std::max(result.report_.external_payload_bytes,
               DistributedCCSDCheckpointCacheBytes());
  return result;
}

template <LapackScalar T>
static auto DistributedCCSDCheckpointArrays(GlobalArrayView<const T, 2> t1,
                                            GlobalArrayView<const T, 4> t2) {
  return std::array{
      CheckpointArray<std::uint64_t, 1>(
          "ccsd_header", {DistributedCCSDCheckpointHeader{}.size()}),
      CheckpointArray<T, 2>("t1", t1.Descriptor().Shape()),
      CheckpointArray<T, 4>("t2", t2.Descriptor().Shape())};
}

template <LapackScalar T, DistributedCCSDForm form>
std::pair<DistributedCCSDResult<T, form>, ScratchPath>
DistributedCCSDResult<T, form>::RunAndSaveCheckpoint(
    ScratchSession& session, Allocator allocator, const Fields& fields,
    std::span<const double> occupied, std::span<const double> virtuals,
    const std::array<std::uint64_t, 4>& reference_identity,
    std::string_view name, std::uint64_t generation, const CCSDOptions& options,
    std::size_t byte_limit, EinsumExecutionPolicy execution) {
  return RunAndSaveCheckpointImpl(CheckpointBinding::kFields, session,
                                  allocator, fields, occupied, virtuals,
                                  reference_identity, name, generation, options,
                                  byte_limit, execution);
}

template <LapackScalar T, DistributedCCSDForm form>
std::pair<DistributedCCSDResult<T, form>, ScratchPath>
DistributedCCSDResult<T, form>::RunAndSaveCheckpointImpl(
    CheckpointBinding binding, ScratchSession& session, Allocator allocator,
    const Fields& fields, std::span<const double> occupied,
    std::span<const double> virtuals,
    const std::array<std::uint64_t, 4>& reference_identity,
    std::string_view name, std::uint64_t generation, const CCSDOptions& options,
    std::size_t byte_limit, EinsumExecutionPolicy execution) {
  auto& context = session.Context();
  context.Require(
      session.Scope() != StorageScope::kRankLocal && generation != 0,
      ArrayErrorCode::kLayout);
  auto result = Run(context, allocator, fields, occupied, virtuals, options,
                    byte_limit, execution);
  auto header = DescribeDistributedCCSDCheckpoint<T, form>(
      context, binding == CheckpointBinding::kFields ? &fields : nullptr,
      occupied, virtuals, reference_identity);
  using Key = DistributedCCSDCheckpointField;
  const auto index = DistributedCCSDCheckpointIndex;
  const auto& report = result.Report();
  header[index(Key::kStatus)] = static_cast<std::uint64_t>(report.status);
  header[index(Key::kIterations)] = report.iterations;
  header[index(Key::kEnergyReal)] =
      std::bit_cast<std::uint64_t>(report.correlation_energy);
  header[index(Key::kEnergyImaginary)] =
      std::bit_cast<std::uint64_t>(report.imaginary_energy);
  header[index(Key::kResidual)] =
      std::bit_cast<std::uint64_t>(report.residual_norm);
  const auto t1 = result.Singles();
  const auto t2 = result.Doubles();
  const auto digest = DistributedCCSDAmplitudeDigest(context, header, t1, t2);
  std::ranges::copy(digest, header.begin() + index(Key::kPayload));
  context.MatchWords(header);
  const auto limit = std::min(byte_limit, context.MemoryLimit());
  const auto live = ArraySizeAdd(result.amplitudes_.Bytes(),
                                 ArraySizeAdd(result.singles_.MetadataBytes(),
                                              result.doubles_.MetadataBytes()));
  context.Require(live <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(allocator, limit - live);
  const auto specs = DistributedCCSDCheckpointArrays(t1, t2);
  const auto path = WithDistributedCCSDCheckpointIO<T>(
      context, budget, [&](Allocator a, std::size_t io_bytes) {
        CheckpointPlan plan(session, a, name, specs, HdfBackend::kAuto, true);
        auto writer = plan.Begin(generation);
        try {
          {
            IOPlan<std::uint64_t, 1> io(context, a, io_bytes);
            const auto words = std::span(header).first(
                context.Rank() == 0 ? header.size() : 0);
            writer.WriteBlock("ccsd_header", {},
                              NDArray<std::uint64_t, 1>(words, {words.size()}),
                              io);
          }
          {
            IOPlan<T, 2> io(context, a, io_bytes);
            writer.WriteArray("t1", t1, io);
          }
          {
            IOPlan<T, 4> io(context, a, io_bytes);
            writer.WriteArray("t2", t2, io);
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
      });
  result.report_.controlled_peak_upper_bound_bytes =
      std::max(result.report_.controlled_peak_upper_bound_bytes,
               ArraySizeAdd(live, budget.Stats().peak_bytes));
  result.report_.external_payload_bytes = DistributedCCSDCheckpointCacheBytes();
  return {std::move(result), path};
}

template <LapackScalar T, DistributedCCSDForm form>
DistributedCCSDResult<T, form>
DistributedCCSDResult<T, form>::RunFromCheckpoint(
    ExecutionContext& context, Allocator allocator, const Fields& fields,
    std::span<const double> occupied, std::span<const double> virtuals,
    const std::array<std::uint64_t, 4>& reference_identity,
    std::string_view path, std::uint64_t generation, const CCSDOptions& options,
    std::size_t byte_limit, EinsumExecutionPolicy execution) {
  return RunFromCheckpointImpl(CheckpointBinding::kFields, context, allocator,
                               fields, occupied, virtuals, reference_identity,
                               path, generation, options, byte_limit,
                               execution);
}

template <LapackScalar T, DistributedCCSDForm form>
DistributedCCSDResult<T, form>
DistributedCCSDResult<T, form>::RunFromCheckpointImpl(
    CheckpointBinding binding, ExecutionContext& context, Allocator allocator,
    const Fields& fields, std::span<const double> occupied,
    std::span<const double> virtuals,
    const std::array<std::uint64_t, 4>& reference_identity,
    std::string_view path, std::uint64_t generation, const CCSDOptions& options,
    std::size_t byte_limit, EinsumExecutionPolicy execution) {
  auto result = RunImpl(
      context, allocator, fields, occupied, virtuals, options, byte_limit,
      execution, [&](auto t1, auto t2, auto& scratch) {
        const auto expected = DescribeDistributedCCSDCheckpoint<T, form>(
            context, binding == CheckpointBinding::kFields ? &fields : nullptr,
            occupied, virtuals, reference_identity);
        constexpr auto build = DistributedCCSDCheckpointIndex(
            DistributedCCSDCheckpointField::kBuild);
        const auto specs =
            DistributedCCSDCheckpointArrays(t1.AsConst(), t2.AsConst());
        const bool shared = context.Size() > 1;
        const HdfStoragePolicy policy{
            .scope = shared ? StorageScope::kShared : StorageScope::kSerial,
            .allow_root_streaming = shared,
            .shared_path = shared};
        WithDistributedCCSDCheckpointIO<T>(
            context, scratch, [&](Allocator a, std::size_t io_bytes) {
              CheckpointReader reader(context, a, path, specs, policy,
                                      generation);
              try {
                DistributedCCSDCheckpointHeader header{};
                {
                  IOPlan<std::uint64_t, 1> io(context, a, io_bytes);
                  auto words = std::span(header).first(
                      context.Rank() == 0 ? header.size() : 0);
                  reader.ReadBlockInto(
                      "ccsd_header", {},
                      NDArray<std::uint64_t, 1>(words, {words.size()}), io);
                }
                context.Broadcast(std::span(header), 0);
                context.Require(
                    std::ranges::equal(std::span(header).first(build),
                                       std::span(expected).first(build)),
                    ArrayErrorCode::kLayout);
                {
                  IOPlan<T, 2> io(context, a, io_bytes);
                  reader.ReadArrayInto("t1", t1, io);
                }
                {
                  IOPlan<T, 4> io(context, a, io_bytes);
                  reader.ReadArrayInto("t2", t2, io);
                }
                const auto digest = DistributedCCSDAmplitudeDigest(
                    context, header, t1.AsConst(), t2.AsConst());
                context.Require(
                    std::ranges::equal(std::span(header).last(4), digest),
                    ArrayErrorCode::kLayout);
              } catch (...) {
                reader.Close();
                throw;
              }
              reader.Close();
            });
      });
  result.report_.external_payload_bytes = DistributedCCSDCheckpointCacheBytes();
  return result;
}

static constexpr std::array kHierarchyCheckpointAmplitudes{
    "t1", "t2",  "t3",  "t4",  "t5",  "t6",  "t7",  "t8",
    "t9", "t10", "t11", "t12", "t13", "t14", "t15", "t16"};
template <LapackScalar T, class Plan, std::size_t blocks>
static auto MakeHierarchyCheckpointHeader(
    const std::array<std::uint64_t, 4>& reference, std::uint64_t build) {
  using Key = DistributedCCSDCheckpointField;
  constexpr auto index = DistributedCCSDCheckpointIndex;
  DistributedCCSDCheckpointHeader expected{0x4151434849455243ULL, 1,
                                           ArrayMpiTypeTag<T>(), blocks};
  BasisHash recipe;
  for (const auto id : Plan::RecipeIdentities()) {
    recipe.Word(id);
  }
  EncodeMoleDigest(recipe.Finish(), std::span(expected).subspan(4, 4));
  std::ranges::copy(reference, expected.begin() + index(Key::kReference));
  expected[index(Key::kBuild)] = build;
  return expected;
}

static inline void SetHierarchyCheckpointResult(
    DistributedCCSDCheckpointHeader& header, const CCSDReport& report) {
  using Key = DistributedCCSDCheckpointField;
  constexpr auto index = DistributedCCSDCheckpointIndex;
  header[index(Key::kStatus)] = std::to_underlying(report.status);
  header[index(Key::kIterations)] = report.iterations;
  header[index(Key::kEnergyReal)] =
      std::bit_cast<std::uint64_t>(report.correlation_energy);
  header[index(Key::kEnergyImaginary)] =
      std::bit_cast<std::uint64_t>(report.imaginary_energy);
  header[index(Key::kResidual)] =
      std::bit_cast<std::uint64_t>(report.residual_norm);
}

static inline DistributedCCSDCheckpointHeader ReadHierarchyCheckpointHeader(
    ExecutionContext& context, CheckpointReader& reader, Allocator allocator,
    std::size_t bytes, const DistributedCCSDCheckpointHeader& expected) {
  DistributedCCSDCheckpointHeader header{};
  {
    IOPlan<std::uint64_t, 1> io(context, allocator, bytes);
    const auto words =
        std::span(header).first(context.Rank() == 0 ? header.size() : 0);
    reader.ReadBlockInto("cc_header", {},
                         NDArray<std::uint64_t, 1>(words, {words.size()}), io);
  }
  context.Broadcast(std::span(header), 0);
  constexpr auto count =
      DistributedCCSDCheckpointIndex(DistributedCCSDCheckpointField::kStatus);
  context.Require(std::ranges::equal(std::span(header).first(count),
                                     std::span(expected).first(count)),
                  ArrayErrorCode::kLayout);
  return header;
}

template <LapackScalar T, class Plan, std::size_t blocks, class Models>
static auto PrepareHierarchyCheckpointTiles(ExecutionContext& context,
                                            Allocator allocator,
                                            const Models& models) {
  static_assert(blocks <= kHierarchyCheckpointAmplitudes.size());
  std::array<CheckpointArraySpec, blocks + 1> specs{};
  specs[0] = CheckpointArray<std::uint64_t, 1>(
      "cc_header", {std::tuple_size_v<DistributedCCSDCheckpointHeader>});
  Buffer<T> tile;
  context.Validate([&] {
    std::size_t capacity = 0;
    Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
      const auto& layout = std::get<b>(models).Descriptor();
      specs[b + 1] = CheckpointArray<T, 2 * rank>(
          kHierarchyCheckpointAmplitudes[b], layout.Shape());
      for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
        const auto id = layout.LocalTileId(i);
        capacity = std::max(capacity, ArrayProduct(layout.TileShape(id)));
      }
    });
    tile = GtoAllocate<T>(allocator, capacity);
  });
  return std::pair(specs, std::move(tile));
}

template <LapackScalar T, class Provider>
template <class Checkpoint, class Models, class Store>
bool DistributedCCHierarchyResult<T, Provider>::ReadArchivedCheckpoint(
    ExecutionContext& context, BudgetAllocator<>& budget,
    const Checkpoint& checkpoint, const std::array<std::uint64_t, 4>& reference,
    std::uint64_t build, std::size_t archive_cache, CCSDReport& report,
    const Models& models, const Store& store) {
  const auto expected =
      MakeHierarchyCheckpointHeader<T, Plan, kBlocks>(reference, build);
  context.MatchWords(expected);
  auto [specs, tile] = PrepareHierarchyCheckpointTiles<T, Plan, kBlocks>(
      context, budget.GetAllocator(), models);
  constexpr auto payload =
      DistributedCCSDCheckpointIndex(DistributedCCSDCheckpointField::kPayload);
  const bool valid = WithDistributedCCSDCheckpointIO<T>(
      context, budget,
      [&](Allocator a, std::size_t bytes) {
        const bool shared = context.Size() > 1;
        CheckpointReader reader(
            context, a, checkpoint.restart_path, specs,
            {.scope = shared ? StorageScope::kShared : StorageScope::kSerial,
             .allow_root_streaming = shared,
             .shared_path = shared},
            checkpoint.restart_generation);
        bool matches = false;
        try {
          const auto header = ReadHierarchyCheckpointHeader(context, reader, a,
                                                            bytes, expected);
          std::array<std::uint64_t, 4> local{};
          Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
            const auto view = std::get<b>(models).Handle();
            const auto& layout = view.Descriptor();
            IOPlan<T, 2 * rank> io(context, a, bytes);
            reader.ReadTilesInto(specs[b + 1].name, view, tile.Span(), io,
                                 [&](std::size_t id, auto values) {
                                   HashDistributedCCSDTile(local, b, layout, id,
                                                           values);
                                   store(b, id, values.Storage());
                                 });
          });
          matches = std::ranges::equal(
              DistributedCCSDCheckpointDigest(context, local,
                                              std::span(header).first(payload)),
              std::span(header).subspan(payload));
        } catch (...) {
          reader.Close();
          throw;
        }
        reader.Close();
        return matches;
      },
      specs.size());
  report.external_payload_bytes = std::max(
      report.external_payload_bytes,
      ArraySizeAdd(archive_cache, DistributedCCSDCheckpointCacheBytes()));
  return valid;
}

template <LapackScalar T, class Provider>
template <class Checkpoint, class Models, class Read>
void DistributedCCHierarchyResult<T, Provider>::WriteArchivedCheckpoint(
    ExecutionContext& context, BudgetAllocator<>& budget,
    const Checkpoint& checkpoint, const std::array<std::uint64_t, 4>& reference,
    std::uint64_t build, std::size_t archive_cache, CCSDReport& report,
    const Models& models, const Read& read) {
  static_assert(kBlocks <= kHierarchyCheckpointAmplitudes.size());
  using Key = DistributedCCSDCheckpointField;
  constexpr auto index = DistributedCCSDCheckpointIndex;
  auto header =
      MakeHierarchyCheckpointHeader<T, Plan, kBlocks>(reference, build);
  SetHierarchyCheckpointResult(header, report);
  context.MatchWords(header);
  context.Require(report.status == SolverStatus::kConverged ||
                      report.status == SolverStatus::kIterationLimit,
                  ArrayErrorCode::kNumeric);
  auto [specs, tile] = PrepareHierarchyCheckpointTiles<T, Plan, kBlocks>(
      context, budget.GetAllocator(), models);
  WithDistributedCCSDCheckpointIO<T>(
      context, budget,
      [&](Allocator a, std::size_t bytes) {
        CheckpointPlan plan(*checkpoint.writer, a, checkpoint.name, specs,
                            HdfBackend::kAuto, true);
        auto writer = plan.Begin(checkpoint.generation);
        try {
          std::array<std::uint64_t, 4> local{};
          Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
            const auto view = std::get<b>(models).Handle();
            const auto& layout = view.Descriptor();
            IOPlan<T, 2 * rank> io(context, a, bytes);
            writer.WriteTiles(
                specs[b + 1].name, view, tile.Span(), io,
                [&](std::size_t id, std::span<T> values) {
                  read(b, id, values);
                  HashDistributedCCSDTile(
                      local, b, layout, id,
                      NDArray<const T, 2 * rank>(values, layout.TileShape(id)));
                });
          });
          std::ranges::copy(DistributedCCSDCheckpointDigest(
                                context, local,
                                std::span(header).first(index(Key::kPayload))),
                            header.begin() + index(Key::kPayload));
          IOPlan<std::uint64_t, 1> io(context, a, bytes);
          const auto words =
              std::span(header).first(context.Rank() == 0 ? header.size() : 0);
          writer.WriteBlock(
              specs[0].name, {},
              NDArray<const std::uint64_t, 1>(words, {words.size()}), io);
          writer.Commit();
        } catch (...) {
          writer.Abort();
          plan.DiscardStaging();
          throw;
        }
        checkpoint.saved_path->Assign(plan.Path());
      },
      specs.size());
  report.external_payload_bytes = std::max(
      report.external_payload_bytes,
      ArraySizeAdd(archive_cache, DistributedCCSDCheckpointCacheBytes()));
}

// A compact PSA bank is repartitioned at each restart. Hash logical
// coordinates so the file remains valid across different tile boundaries.
template <LapackScalar T>
static void HashDistributedPSATile(std::array<std::uint64_t, 4>& digest,
                                   std::size_t slot, std::size_t size,
                                   std::size_t origin,
                                   std::span<const T> values) {
  for (std::size_t j = 0; j < values.size(); ++j) {
    BasisHash hash;
    hash.Word(slot);
    hash.Word(size);
    hash.Word(origin + j);
    ArrayRequire(SolverFinite(values[j]), ArrayErrorCode::kNumeric);
    for (const auto word : GlobalArrayScalarWords(values[j])) {
      hash.Word(word);
    }
    std::array<std::uint64_t, 4> words{};
    EncodeMoleDigest(hash.Finish(), words);
    for (std::size_t w = 0; w < digest.size(); ++w) {
      digest[w] ^= words[w];
    }
  }
}

template <LapackScalar T>
static void HashDistributedPSACoordinates(std::array<std::uint64_t, 4>& digest,
                                          std::size_t slot,
                                          GlobalArrayView<const T, 1> view) {
  const auto& layout = view.Descriptor();
  for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
    const auto id = layout.LocalTileId(i);
    const auto tile = view.LocalTile(id);
    HashDistributedPSATile(digest, slot, layout.Shape()[0],
                           layout.TileOrigin(id)[0], tile.View().Storage());
  }
}

template <LapackScalar T, std::size_t blocks, bool psa = false,
          class Checkpoint, class Visit>
static void TransferHierarchyMolecularCheckpoint(
    ExecutionContext& context, BudgetAllocator<>& budget,
    const Checkpoint& checkpoint,
    const DistributedCCSDCheckpointHeader& expected, const CCSDReport& report,
    const Visit& visit) {
  static_assert(blocks <= kHierarchyCheckpointAmplitudes.size());
  using Key = DistributedCCSDCheckpointField;
  constexpr auto index = DistributedCCSDCheckpointIndex;
  const auto& names = kHierarchyCheckpointAmplitudes;
  std::array<CheckpointArraySpec, blocks + 1> specs{};
  specs[0] = CheckpointArray<std::uint64_t, 1>("cc_header", {expected.size()});
  visit([&]<std::size_t b, std::size_t rank>(auto view) {
    specs[b + 1] =
        CheckpointArray<T, rank>(names[b], view.Descriptor().Shape());
  });
  const auto digest = [&](const auto& header) {
    std::array<std::uint64_t, 4> local{};
    context.Validate([&] {
      visit([&]<std::size_t b, std::size_t>(auto view) {
        if constexpr (psa) {
          HashDistributedPSACoordinates(local, b, view.AsConst());
        } else {
          HashDistributedCCSDTiles(local, b, view.AsConst());
        }
      });
    });
    return DistributedCCSDCheckpointDigest(
        context, local, std::span(header).first(index(Key::kPayload)));
  };
  WithDistributedCCSDCheckpointIO<T>(
      context, budget,
      [&](Allocator a, std::size_t bytes) {
        if (checkpoint.writer) {
          auto header = expected;
          SetHierarchyCheckpointResult(header, report);
          std::ranges::copy(digest(header),
                            header.begin() + index(Key::kPayload));
          context.MatchWords(header);
          CheckpointPlan plan(*checkpoint.writer, a, checkpoint.name, specs,
                              HdfBackend::kAuto, true);
          auto writer = plan.Begin(checkpoint.generation);
          try {
            {
              IOPlan<std::uint64_t, 1> io(context, a, bytes);
              const auto words = std::span(header).first(
                  context.Rank() == 0 ? header.size() : 0);
              writer.WriteBlock(
                  specs[0].name, {},
                  NDArray<const std::uint64_t, 1>(words, {words.size()}), io);
            }
            visit([&]<std::size_t b, std::size_t rank>(auto view) {
              IOPlan<T, rank> io(context, a, bytes);
              writer.WriteArray(names[b], view.AsConst(), io);
            });
            writer.Commit();
          } catch (...) {
            writer.Abort();
            plan.DiscardStaging();
            throw;
          }
          checkpoint.saved_path->Assign(plan.Path());
        } else {
          const bool shared = context.Size() > 1;
          const HdfStoragePolicy policy{
              .scope = shared ? StorageScope::kShared : StorageScope::kSerial,
              .allow_root_streaming = shared,
              .shared_path = shared};
          CheckpointReader reader(context, a, checkpoint.name, specs, policy,
                                  checkpoint.generation);
          try {
            const auto header = ReadHierarchyCheckpointHeader(
                context, reader, a, bytes, expected);
            visit([&]<std::size_t b, std::size_t rank>(auto view) {
              IOPlan<T, rank> io(context, a, bytes);
              reader.ReadArrayInto(names[b], view, io);
            });
            context.Require(
                std::ranges::equal(digest(header), std::span(header).last(4)),
                ArrayErrorCode::kLayout);
          } catch (...) {
            reader.Close();
            throw;
          }
          reader.Close();
        }
      },
      specs.size());
}

template <LapackScalar T, class Provider>
template <class Checkpoint>
DistributedCCHierarchyResult<T, Provider>
DistributedCCHierarchyResult<T, Provider>::RunMolecularCheckpoint(
    ExecutionContext& context, Allocator allocator, const Fields& fields,
    const Energies& energies, const CCSDOptions& options,
    std::size_t byte_limit, EinsumExecutionPolicy execution,
    const SpinLabels& spins, const Checkpoint& checkpoint,
    const std::array<std::uint64_t, 4>& reference, std::uint64_t build) {
  const auto expected =
      MakeHierarchyCheckpointHeader<T, Plan, kBlocks>(reference, build);
  context.MatchWords(expected);

  const auto transfer = [&](auto& state, auto& budget) {
    const auto visit = [&](auto&& operation) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
        operation.template operator()<b, 2 * rank>(
            std::get<b>(state.blocks_)->Handle());
      });
    };
    TransferHierarchyMolecularCheckpoint<T, kBlocks>(
        context, budget, checkpoint, expected, state.Report(), visit);
  };
  if (!checkpoint.writer) {
    auto result = RunImpl(context, allocator, fields, energies, options,
                          byte_limit, execution, spins, transfer);
    result.report_.external_payload_bytes =
        DistributedCCSDCheckpointCacheBytes();
    return result;
  }
  auto result = Run(context, allocator, fields, energies, options, byte_limit,
                    execution, spins);
  context.Require(result.Report().status == SolverStatus::kConverged ||
                      result.Report().status == SolverStatus::kIterationLimit,
                  ArrayErrorCode::kNumeric);
  const auto live = result.LocalBytes();
  const auto limit = std::min(byte_limit, context.MemoryLimit());
  context.Require(live <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(allocator, limit - live);
  transfer(result, budget);
  result.report_.controlled_peak_upper_bound_bytes =
      std::max(result.report_.controlled_peak_upper_bound_bytes,
               ArraySizeAdd(live, budget.Stats().peak_bytes));
  result.report_.external_payload_bytes = DistributedCCSDCheckpointCacheBytes();
  return result;
}

template <bool write, LapackScalar T, class Checkpoint, class Models,
          class Tile>
static void TransferArchivedPSACheckpoint(
    ExecutionContext& context, BudgetAllocator<>& phase, std::size_t limit,
    const Checkpoint& checkpoint, DistributedCCSDCheckpointHeader header,
    CCSDReport& report, const Models& models, const Tile& transfer) {
  constexpr auto blocks = std::tuple_size_v<Models>;
  static_assert(blocks <= kHierarchyCheckpointAmplitudes.size());
  if constexpr (write) {
    context.Require(report.status == SolverStatus::kConverged ||
                        report.status == SolverStatus::kIterationLimit,
                    ArrayErrorCode::kNumeric);
    SetHierarchyCheckpointResult(header, report);
  }
  context.MatchWords(header);
  BudgetAllocator budget(phase.GetAllocator(), limit);
  std::array<CheckpointArraySpec, blocks + 1> specs{};
  specs[0] = CheckpointArray<std::uint64_t, 1>("cc_header", {header.size()});
  const auto visit = [&](const auto& run) {
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (run(b, std::get<b>(models).Handle()), ...);
    }(std::make_index_sequence<blocks>{});
  };
  Buffer<T> tile;
  context.Validate([&] {
    std::size_t maximum = 0;
    visit([&](std::size_t b, auto view) {
      const auto& layout = view.Descriptor();
      specs[b + 1] = CheckpointArray<T, 1>(kHierarchyCheckpointAmplitudes[b],
                                           layout.Shape());
      for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
        maximum = std::max(maximum, layout.TileShape(layout.LocalTileId(i))[0]);
      }
    });
    tile = GtoAllocate<T>(budget.GetAllocator(), maximum);
  });
  WithDistributedCCSDCheckpointIO<T>(
      context, budget,
      [&](Allocator a, std::size_t bytes) {
        std::array<std::uint64_t, 4> local{};
        const auto hash = [&](auto view, auto b, auto id,
                              std::span<const T> values) {
          const auto& layout = view.Descriptor();
          HashDistributedPSATile(local, b, layout.Shape()[0],
                                 layout.TileOrigin(id)[0], values);
        };
        const auto digest = [&](const auto& metadata) {
          return DistributedCCSDCheckpointDigest(
              context, local, std::span(metadata).first(metadata.size() - 4));
        };
        if constexpr (write) {
          CheckpointPlan plan(*checkpoint.writer, a, checkpoint.name, specs,
                              HdfBackend::kAuto, true);
          auto writer = plan.Begin(checkpoint.generation);
          try {
            {
              IOPlan<T, 1> io(context, a, bytes);
              visit([&](auto b, auto view) {
                writer.WriteTiles(specs[b + 1].name, view, tile.Span(), io,
                                  [&](auto id, std::span<T> values) {
                                    transfer(b, id, values);
                                    hash(view, b, id, values);
                                  });
              });
            }
            std::ranges::copy(digest(header), header.end() - 4);
            IOPlan<std::uint64_t, 1> io(context, a, bytes);
            const auto words = std::span(header).first(
                context.Rank() == 0 ? header.size() : 0);
            writer.WriteBlock(
                specs[0].name, {},
                NDArray<const std::uint64_t, 1>(words, {words.size()}), io);
            writer.Commit();
          } catch (...) {
            writer.Abort();
            plan.DiscardStaging();
            throw;
          }
          checkpoint.saved_path->Assign(plan.Path());
        } else {
          const bool shared = context.Size() > 1;
          CheckpointReader reader(
              context, a,
              checkpoint.writer ? checkpoint.restart_path : checkpoint.name,
              specs,
              {.scope = shared ? StorageScope::kShared : StorageScope::kSerial,
               .allow_root_streaming = shared,
               .shared_path = shared},
              checkpoint.writer ? checkpoint.restart_generation
                                : checkpoint.generation);
          try {
            const auto saved = ReadHierarchyCheckpointHeader(context, reader, a,
                                                             bytes, header);
            IOPlan<T, 1> io(context, a, bytes);
            visit([&](auto b, auto view) {
              reader.ReadTilesInto(specs[b + 1].name, view, tile.Span(), io,
                                   [&](auto id, auto values) {
                                     hash(view, b, id, values.Storage());
                                     transfer(b, id, values.Storage());
                                   });
            });
            context.Require(
                std::ranges::equal(digest(saved), std::span(saved).last(4)),
                ArrayErrorCode::kLayout);
          } catch (...) {
            reader.Close();
            throw;
          }
          reader.Close();
        }
      },
      specs.size());
  report.external_payload_bytes =
      std::max(report.external_payload_bytes,
               ArraySizeAdd(phase.ReservedBytes(),
                            DistributedCCSDCheckpointCacheBytes()));
}

template <class Plan, class Couplings>
static auto PSAHierarchyCheckpointRecipe(std::span<const std::uint64_t> base) {
  BasisHash recipe;
  for (const auto word : base) {
    recipe.Word(word);
  }
  Plan::ForBlocks([&]<std::size_t b, std::size_t rank> {
    using Map = std::tuple_element_t<b, Couplings>;
    recipe.Word(rank);
    recipe.Word(Map::kPatterns.size());
    for (const auto& pattern : Map::kPatterns) {
      for (const auto label : pattern.labels) {
        recipe.Word(label);
      }
      for (const auto word : {pattern.open_holes, pattern.open_particles,
                              pattern.columns, pattern.first, pattern.count}) {
        recipe.Word(word);
      }
    }
    recipe.Word(Map::kTerms.size());
    for (const auto& term : Map::kTerms) {
      recipe.Word(term.column);
      for (const auto code : term.orbitals) {
        recipe.Word(code);
      }
      recipe.Word(std::bit_cast<std::uint64_t>(term.primal));
      recipe.Word(std::bit_cast<std::uint64_t>(term.dual));
    }
  });
  std::array<std::uint64_t, 4> digest{};
  EncodeMoleDigest(recipe.Finish(), digest);
  return digest;
}

template <LapackScalar T, class Provider, class Couplings>
template <class Checkpoint>
DistributedPSAHierarchyResult<T, Provider, Couplings>
DistributedPSAHierarchyResult<T, Provider, Couplings>::RunMolecularCheckpoint(
    ExecutionContext& context, const MoleOwner& owner, std::size_t limit,
    const Fields& fields, std::array<std::size_t, 3> domains,
    std::span<const double> energies, std::size_t width,
    const CCSDOptions& options, EinsumExecutionPolicy execution,
    const Checkpoint& checkpoint, const std::array<std::uint64_t, 4>& reference,
    std::uint64_t build, ScratchSession* scratch) {
  auto expected =
      MakeHierarchyCheckpointHeader<T, Plan, kBlocks>(reference, build);
  expected[0] = 0x4151435053414849ULL;
  const auto digest = PSAHierarchyCheckpointRecipe<Plan, Couplings>(
      std::span(expected).subspan(4, 4));
  std::ranges::copy(digest, expected.begin() + 4);
  context.MatchWords(expected);

  if (checkpoint.streamed) {
    context.Require(scratch && checkpoint.writer, ArrayErrorCode::kLayout);
    return RunArchived(
        *scratch, owner, limit, fields, domains, energies, width, options,
        execution,
        [&](auto& phase, auto room, auto& report, const auto& models,
            const auto& store) {
          if (!checkpoint.restart_path.empty()) {
            TransferArchivedPSACheckpoint<false, T>(context, phase, room,
                                                    checkpoint, expected,
                                                    report, models, store);
          }
        },
        [&](auto& phase, auto room, auto& archived, const auto&,
            const auto& models, const auto& read) {
          TransferArchivedPSACheckpoint<true, T>(
              context, phase, room, checkpoint, expected, archived.report_,
              models, read);
        });
  }
  const auto transfer = [&](auto& state, auto& budget) {
    const auto visit = [&](auto&& operation) {
      Plan::ForBlocks([&]<std::size_t b, std::size_t> {
        operation.template operator()<b, 1>(state.blocks_[b]->Handle());
      });
    };
    TransferHierarchyMolecularCheckpoint<T, kBlocks, true>(
        context, budget, checkpoint, expected, state.Report(), visit);
  };
  if (!checkpoint.writer) {
    auto result = [&] {
      try {
        return RunResident(context, owner, limit, fields, domains, energies,
                           width, options, execution, scratch, transfer);
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kWorkspace ||
            !CanArchive(context, scratch)) {
          throw;
        }
      }
      return RunArchivedResult(*scratch, owner, limit, fields, domains,
                               energies, width, options, execution,
                               [&](auto& phase, auto room, auto& report,
                                   const auto& models, const auto& store) {
                                 TransferArchivedPSACheckpoint<false, T>(
                                     context, phase, room, checkpoint, expected,
                                     report, models, store);
                               });
    }();
    result.report_.external_payload_bytes =
        std::max(result.report_.external_payload_bytes,
                 DistributedCCSDCheckpointCacheBytes());
    return result;
  }
  auto result = Run(context, owner, limit, fields, domains, energies, width,
                    options, execution, scratch, CCAmplitudeStorage::kAuto);
  context.Require(result.Report().status == SolverStatus::kConverged ||
                      result.Report().status == SolverStatus::kIterationLimit,
                  ArrayErrorCode::kNumeric);
  limit = std::min(limit, context.MemoryLimit());
  context.Require(result.local_bytes_ <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(owner.GetAllocator(), limit - result.local_bytes_);
  transfer(result, budget);
  result.report_.controlled_peak_upper_bound_bytes =
      std::max(result.report_.controlled_peak_upper_bound_bytes,
               ArraySizeAdd(result.local_bytes_, budget.Stats().peak_bytes));
  result.report_.external_payload_bytes =
      std::max(result.report_.external_payload_bytes,
               DistributedCCSDCheckpointCacheBytes());
  return result;
}

// Compact PSA blocks keep their logical tile boundaries when owners change.
template <LapackScalar T>
static auto DescribeDistributedPSACCSD(
    const SCFResult<T>& scf, GtoBackend backend, double scale,
    std::size_t frozen, const std::array<std::size_t, 3>& domains,
    std::size_t majority, std::size_t width) {
  using Key = DistributedCCSDCheckpointField;
  const auto index = DistributedCCSDCheckpointIndex;
  DistributedCCSDCheckpointHeader header{0x41515053414343ULL, 1,
                                         ArrayMpiTypeTag<T>()};
  const auto recipes = UnrestrictedCCSDRecipeDigest<T>();
  std::ranges::copy(recipes, header.begin() + 3);
  header[7] = width;
  BasisHash hash;
  hash.Text("autoqc-rohf-psa-t1r1-fixed-ccsd-v1");
  hash.Word(std::to_underlying(backend));
  for (const auto word : CCSDCheckpointHeader<RohfWaveFunction>(
           scf, scale, frozen, domains[0], domains[1], domains[2], majority)) {
    hash.Word(word);
  }
  EncodeMoleDigest(hash.Finish(),
                   std::span(header).subspan(index(Key::kReference), 4));
  header[index(Key::kBuild)] = CCSDCheckpointBuildIdentity(backend);
  return header;
}

template <LapackScalar T>
static auto DistributedPSACCSDCheckpointDigest(
    ExecutionContext& context, const DistributedCCSDCheckpointHeader& header,
    const DistributedPSACCSDCompact<const T>& arrays) {
  std::array<std::uint64_t, 4> local{};
  context.Validate([&] {
    for (std::size_t slot = 0; slot < arrays.size(); ++slot) {
      std::visit([&](auto x) { HashDistributedCCSDTiles(local, slot, x); },
                 arrays[slot]);
    }
  });
  return DistributedCCSDCheckpointDigest(
      context, local, std::span(header).first(header.size() - 4));
}

template <LapackScalar T, class Arrays, class Transfer>
static void TransferDistributedPSACCSDCheckpoint(
    ExecutionContext& context, Allocator allocator, std::size_t bytes,
    const Arrays& arrays, std::span<const CheckpointArraySpec> specs,
    Transfer&& transfer) {
  const auto stage = [&]<std::size_t rank> {
    IOPlan<T, rank> io(context, allocator, bytes);
    for (std::size_t b = 0; b < arrays.size(); ++b) {
      std::visit(
          [&]<class U, std::size_t r>(GlobalArrayView<U, r> x) {
            if constexpr (r == rank) {
              transfer(specs[b + 1].name, x, io);
            }
          },
          arrays[b]);
    }
  };
  stage.template operator()<1>();
  stage.template operator()<2>();
  stage.template operator()<4>();
}

template <class Reference>
ScratchPath RestrictedOpenShellCCSDMethod<Reference>::SaveCheckpoint(
    ScratchSession& session,
    const DistributedRestrictedOpenShellCCSDResult<T>& result,
    std::string_view name, std::uint64_t generation) const {
  using Key = DistributedCCSDCheckpointField;
  const auto index = DistributedCCSDCheckpointIndex;
  auto& context = session.Context();
  const auto& scf = reference_.SCF();
  const auto& mol = scf.Molecule();
  const auto& report = result.Report();
  DistributedCCSDCheckpointHeader header{};
  context.Validate([&] {
    reference_.Validate();
    ArrayRequire(generation && session.Scope() != StorageScope::kRankLocal &&
                     !result.trial_ && result.amplitudes_.has_value() &&
                     (report.status == SolverStatus::kConverged ||
                      report.status == SolverStatus::kIterationLimit),
                 ArrayErrorCode::kLayout);
    header = DescribeDistributedPSACCSD(
        scf, backend_, reference_.HamiltonianModel().CoulombScale(),
        frozen_core_, result.Domains(), result.MajoritySpin(), result.kWidth);
    ArrayRequire(
        header == DescribeDistributedPSACCSD(
                      result.Reference(), result.backend_, result.scale_,
                      report.frozen_core, result.Domains(),
                      result.MajoritySpin(), result.kWidth),
        ArrayErrorCode::kLayout);
    for (const auto& array : result.amplitudes_->Read()) {
      std::visit(
          [&](auto x) {
            ArrayRequire(&x.Descriptor().Context() == &context,
                         ArrayErrorCode::kLayout);
          },
          array);
    }
    header[index(Key::kStatus)] = std::to_underlying(report.status);
    header[index(Key::kIterations)] = report.iterations;
    header[index(Key::kEnergyReal)] =
        std::bit_cast<std::uint64_t>(report.correlation_energy);
    header[index(Key::kEnergyImaginary)] =
        std::bit_cast<std::uint64_t>(report.imaginary_energy);
    header[index(Key::kResidual)] =
        std::bit_cast<std::uint64_t>(report.residual_norm);
  });
  context.MatchWords(header);
  const auto arrays = result.amplitudes_->Read();
  const auto digest =
      DistributedPSACCSDCheckpointDigest(context, header, arrays);
  std::ranges::copy(digest, header.begin() + index(Key::kPayload));
  const auto specs =
      PSACCSDCheckpointArrays<T>(result.Domains(), header.size());
  BudgetAllocator budget(mol.GetAllocator(),
                         CCSDCheckpointAvailable(mol, context));
  return WithDistributedCCSDCheckpointIO<T>(
      context, budget,
      [&](Allocator allocator, std::size_t bytes) {
        CheckpointPlan plan(session, allocator, name, specs, HdfBackend::kAuto,
                            true);
        auto writer = plan.Begin(generation);
        try {
          {
            IOPlan<std::uint64_t, 1> io(context, allocator, bytes);
            const auto words = std::span(header).first(
                context.Rank() == 0 ? header.size() : 0);
            writer.WriteBlock(specs[0].name, {},
                              NDArray<std::uint64_t, 1>(words, {words.size()}),
                              io);
          }
          TransferDistributedPSACCSDCheckpoint<T>(
              context, allocator, bytes, arrays, specs,
              [&](auto key, auto array, auto& io) {
                writer.WriteArray(key, array, io);
              });
          writer.Commit();
        } catch (...) {
          writer.Abort();
          plan.DiscardStaging();
          throw;
        }
        ScratchPath path;
        path.Assign(plan.Path());
        return path;
      },
      specs.size());
}

template <class Reference>
DistributedRestrictedOpenShellCCSDResult<
    typename RestrictedOpenShellCCSDMethod<Reference>::T>
RestrictedOpenShellCCSDMethod<Reference>::RunCollectiveFromCheckpoint(
    ExecutionContext& context, std::string_view path, std::uint64_t generation,
    ScratchSession* scratch) const {
  using Key = DistributedCCSDCheckpointField;
  const auto index = DistributedCCSDCheckpointIndex;
  const auto& scf = reference_.SCF();
  const auto& mol = scf.Molecule();
  const auto allocator = mol.GetAllocator();
  DistributedRestrictedOpenShellCCSDResult<T> loaded(scf);
  loaded.backend_ = backend_;
  loaded.scale_ = reference_.HamiltonianModel().CoulombScale();
  DistributedCCSDCheckpointHeader expected{}, header{};
  context.Validate([&] {
    reference_.Validate();
    const auto rank = scf.Report().rank;
    ArrayRequire(ArrayMultiply(rank, sizeof(std::size_t)) <=
                     CCSDCheckpointAvailable(mol, context),
                 ArrayErrorCode::kWorkspace);
    auto columns = GtoAllocate<std::size_t>(allocator, rank);
    std::tie(loaded.domains_, loaded.majority_) = SelectPSACCSDColumns(
        scf.Occupations(0), scf.Occupations(1), frozen_core_, columns.Span());
    expected = DescribeDistributedPSACCSD(scf, backend_, loaded.scale_,
                                          frozen_core_, loaded.Domains(),
                                          loaded.MajoritySpin(), loaded.kWidth);
  });
  context.MatchWords(expected);
  const auto specs =
      PSACCSDCheckpointArrays<T>(loaded.Domains(), header.size());
  const bool shared = context.Size() > 1;
  const HdfStoragePolicy policy{
      .scope = shared ? StorageScope::kShared : StorageScope::kSerial,
      .allow_root_streaming = shared,
      .shared_path = shared};
  loaded.amplitudes_.emplace(context, allocator, loaded.Domains(),
                             loaded.kWidth,
                             CCSDCheckpointAvailable(mol, context));
  BudgetAllocator budget(allocator, CCSDCheckpointAvailable(mol, context));
  WithDistributedCCSDCheckpointIO<T>(
      context, budget,
      [&](Allocator a, std::size_t bytes) {
        CheckpointReader reader(context, a, path, specs, policy, generation);
        try {
          {
            IOPlan<std::uint64_t, 1> io(context, a, bytes);
            auto words = std::span(header).first(
                context.Rank() == 0 ? header.size() : 0);
            reader.ReadBlockInto(
                specs[0].name, {},
                NDArray<std::uint64_t, 1>(words, {words.size()}), io);
          }
          context.Broadcast(std::span(header), 0);
          const auto start = std::span(header).first(index(Key::kStatus));
          context.Require(std::ranges::equal(
                              start, std::span(expected).first(start.size())),
                          ArrayErrorCode::kLayout);
          TransferDistributedPSACCSDCheckpoint<T>(
              context, a, bytes, loaded.amplitudes_->Write(), specs,
              [&](auto key, auto array, auto& io) {
                reader.ReadArrayInto(key, array, io);
              });
          const auto digest = DistributedPSACCSDCheckpointDigest(
              context, header, loaded.amplitudes_->Read());
          context.Require(std::ranges::equal(digest, std::span(header).last(4)),
                          ArrayErrorCode::kLayout);
        } catch (...) {
          reader.Close();
          throw;
        }
        reader.Close();
      },
      specs.size());
  const auto io_peak =
      ArraySizeAdd(loaded.amplitudes_->Bytes(), budget.Stats().peak_bytes);
  auto result = RunCollective(context, scratch, &loaded);
  result.report_.controlled_peak_upper_bound_bytes =
      std::max(result.report_.controlled_peak_upper_bound_bytes, io_peak);
  result.report_.external_payload_bytes =
      std::max(result.report_.external_payload_bytes,
               DistributedCCSDCheckpointCacheBytes());
  return result;
}

}  // namespace autoqc
#endif  // AUTOQC_USE_HDF5

#endif  // AUTOQC_CC_CHECKPOINT_HPP
