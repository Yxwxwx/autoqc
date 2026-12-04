#ifndef AUTOQC_MRCI_MPS_CHECKPOINT_HPP
#define AUTOQC_MRCI_MPS_CHECKPOINT_HPP

#if defined(AUTOQC_USE_HDF5) && defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <span>
#include <string_view>
#include <utility>

#include "ci/dmrg_response.hpp"
#include "mcscf/checkpoint.hpp"
#include "mol/basis.hpp"
#include "utils/cast.hpp"
#include "utils/checkpoint.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// Keep Block2's bytes opaque. AutoQC owns the manifest and the transaction,
// while the matching native library interprets its tensor and gauge data.
struct MRCIMPSCheckpoint {
  static ScratchPath Save(ScratchSession& scratch, Allocator allocator,
                          const DMRGRetainedMPSFiles& states,
                          std::string_view name = "mrcisd.chk",
                          std::uint64_t generation = 1) {
    auto& context = scratch.Context();
    context.Require(states.roots_ > 0 && states.bytes_ > 0 &&
                        (context.Rank() != 0 || states.owned_),
                    ArrayErrorCode::kLayout);
    MCSCFCheckpointSpool spool(context, scratch.Directory());
    auto buffer = AllocateBuffer(context, allocator);
    std::ifstream archive;
    Header header{1,
                  states.roots_,
                  0,
                  states.forward_,
                  states.occupation_.inactive,
                  states.occupation_.active,
                  states.occupation_.external,
                  states.occupation_.active_electrons,
                  states.occupation_.capacity,
                  states.endpoint_sites_[0],
                  states.endpoint_sites_[1]};
    std::ranges::copy(states.native_abi_, header.begin() + 11);
    std::size_t bytes = 0;
    context.Validate([&] {
      if (context.Rank() != 0) {
        return;
      }
      std::ofstream output(spool.Path(), std::ios::binary | std::ios::trunc);
      ArrayRequire(!output.fail(), ArrayErrorCode::kBackend);
      std::size_t payload = 0;
      for (const auto& file :
           std::filesystem::directory_iterator(states.path_.CStr())) {
        const auto filename = file.path().filename().string();
        const auto length = file.file_size();
        ArrayRequire(file.is_regular_file() && ValidFileName(filename) &&
                         length > 0 && std::in_range<std::size_t>(length),
                     ArrayErrorCode::kLayout);
        payload = ArraySizeAdd(payload, as<std::size_t>(length));
        const std::array record{as<std::uint64_t>(filename.size()),
                                as<std::uint64_t>(length)};
        output.write(reinterpret_cast<const char*>(record.data()),
                     sizeof(record));
        output.write(filename.data(), as<std::streamsize>(filename.size()));
        std::ifstream input(file.path(), std::ios::binary);
        Copy(input, output, buffer.Span(), record[1]);
        ArrayRequire(++header[2] > 0, ArrayErrorCode::kOverflow);
      }
      output.close();
      ArrayRequire(output && payload == states.bytes_,
                   ArrayErrorCode::kBackend);
      archive.open(spool.Path(), std::ios::binary | std::ios::ate);
      const auto length = as<std::streamoff>(archive.tellg());
      ArrayRequire(length > 0 && std::in_range<std::size_t>(length),
                   ArrayErrorCode::kLayout);
      bytes = as<std::size_t>(length);
      archive.seekg(0);
    });
    context.Broadcast(std::span(header), 0);
    context.Broadcast(std::span(&bytes, 1), 0);
    const auto specs = Arrays(bytes);
    CheckpointPlan plan(scratch, allocator, name, specs, HdfBackend::kAuto,
                        true);
    auto writer = plan.Begin(generation);
    try {
      const auto write = [&]<class U>(std::string_view key,
                                      std::span<const U> values) {
        IOPlan<U, 1> io(context, allocator, kBufferBytes);
        writer.WriteBlock(key, std::array{0UZ},
                          context.Rank()
                              ? NDArray<const U, 1>{}
                              : NDArray<const U, 1>(values, {values.size()}),
                          io);
      };
      write("state", std::span<const std::uint64_t>(header));
      write("binding", std::span<const std::uint8_t>(states.identity_));
      IOPlan<std::byte, 1> io(context, allocator, kBufferBytes);
      BasisHash hash;
      writer.WriteByteStream(
          "tensors", std::as_writable_bytes(buffer.Span()), io,
          [&](auto values) {
            archive.read(reinterpret_cast<char*>(values.data()),
                         as<std::streamsize>(values.size()));
            ArrayRequire(!archive.fail(), ArrayErrorCode::kBackend);
            HashBytes(hash, values);
          });
      const auto digest = hash.Finish();
      write("tensor-digest", std::span<const std::uint8_t>(digest));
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

  // The returned lease is local to this run. The original checkpoint remains
  // available for another invocation or for a different rank count.
  static DMRGRetainedMPSFiles Load(ScratchSession& scratch, Allocator allocator,
                                   std::string_view path) {
    auto& context = scratch.Context();
    const auto specs = Arrays(0);
    const bool shared = context.Size() > 1;
    CheckpointReader reader(
        context, allocator, path, specs,
        {.scope = shared ? StorageScope::kShared : StorageScope::kSerial,
         .allow_root_streaming = shared,
         .shared_path = shared},
        0, {}, nullptr, CheckpointReadMode::kDiscoverShapes);
    Header header{};
    DMRGRetainedMPSFiles states;
    BasisDigest expected{};
    auto buffer = AllocateBuffer(context, allocator);
    MCSCFCheckpointSpool spool(context, scratch.Directory());
    try {
      const auto entries = reader.Entries();
      for (auto i = 0UZ; i + 1 < specs.size(); ++i) {
        context.Require(entries[i].shape == specs[i].shape,
                        ArrayErrorCode::kShape);
      }
      const auto read = [&]<class U>(std::string_view key,
                                     std::span<U> values) {
        IOPlan<U, 1> io(context, allocator, kBufferBytes);
        reader.ReadBlockInto(key, std::array{0UZ},
                             context.Rank()
                                 ? NDArray<U, 1>{}
                                 : NDArray<U, 1>(values, {values.size()}),
                             io);
        context.Broadcast(values, 0);
      };
      read("state", std::span<std::uint64_t>(header));
      read("binding", std::span<std::uint8_t>(states.identity_));
      read("tensor-digest", std::span<std::uint8_t>(expected));
      const auto bytes = entries.back().shape[0];
      context.Validate([&] {
        ArrayRequire(
            header[0] == 1 && header[1] > 0 && std::in_range<int>(header[1]) &&
                header[2] > 0 && header[2] <= bytes / 18 && header[3] <= 1 &&
                std::ranges::all_of(
                    std::span(header).subspan(4, 7),
                    [](auto word) { return std::in_range<std::size_t>(word); }),
            ArrayErrorCode::kLayout);
        states.roots_ = as<std::size_t>(header[1]);
        states.forward_ = header[3] != 0;
        states.occupation_ = {
            as<std::size_t>(header[4]), as<std::size_t>(header[5]),
            as<std::size_t>(header[6]), as<std::size_t>(header[7]),
            as<std::size_t>(header[8])};
        states.occupation_.Validate();
        states.endpoint_sites_ = {as<std::size_t>(header[9]),
                                  as<std::size_t>(header[10])};
        std::ranges::copy(std::span(header).last(4),
                          states.native_abi_.begin());
        states.path_.Assign(spool.Path());
        states.path_.Append("-states");
      });
      std::ofstream output;
      context.Validate([&] {
        if (context.Rank() == 0) {
          output.open(spool.Path(), std::ios::binary | std::ios::trunc);
          ArrayRequire(!output.fail(), ArrayErrorCode::kBackend);
        }
      });
      IOPlan<std::byte, 1> io(context, allocator, kBufferBytes);
      BasisHash hash;
      reader.ReadByteStream(
          "tensors", std::as_writable_bytes(buffer.Span()), io,
          [&](auto values) {
            output.write(reinterpret_cast<const char*>(values.data()),
                         as<std::streamsize>(values.size()));
            ArrayRequire(!output.fail(), ArrayErrorCode::kBackend);
            HashBytes(hash, values);
          });
      context.Validate([&] {
        if (context.Rank() == 0) {
          output.close();
          ArrayRequire(output && hash.Finish() == expected,
                       ArrayErrorCode::kBackend);
          Unpack(spool.Path(), as<std::uint64_t>(bytes), header[2],
                 buffer.Span(), states);
        }
      });
      context.Broadcast(std::span(&states.bytes_, 1), 0);
      reader.Close();
    } catch (...) {
      reader.Close();
      throw;
    }
    return states;
  }

 private:
  using Header = std::array<std::uint64_t, 15>;
  static constexpr std::size_t kBufferBytes = 64UZ * 1024;

  static std::array<CheckpointArraySpec, 4> Arrays(std::size_t bytes) {
    return std::array{
        CheckpointArray<std::uint64_t, 1>("state", {Header{}.size()}),
        CheckpointArray<std::uint8_t, 1>("binding", {BasisDigest{}.size()}),
        CheckpointArray<std::uint8_t, 1>("tensor-digest",
                                         {BasisDigest{}.size()}),
        CheckpointArray<std::byte, 1>("tensors", {bytes})};
  }

  static Buffer<char> AllocateBuffer(ExecutionContext& context,
                                     Allocator allocator) {
    Buffer<char> buffer;
    context.Validate(
        [&] { buffer = AllocateSolverBuffer<char>(allocator, kBufferBytes); });
    return buffer;
  }

  static void HashBytes(BasisHash& hash, std::span<const std::byte> bytes) {
    for (const auto byte : bytes) {
      hash.Byte(std::to_integer<std::uint8_t>(byte));
    }
  }

  static bool ValidFileName(std::string_view name) {
    return !name.empty() && name.size() < 256 && name != "." && name != ".." &&
           std::ranges::all_of(
               name,
               [](char c) {
                 return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' ||
                        c == '.';
               });
  }

  static void Copy(std::istream& input, std::ostream& output,
                   std::span<char> buffer, std::uint64_t bytes) {
    while (bytes) {
      const auto count = std::min<std::uint64_t>(bytes, buffer.size());
      input.read(buffer.data(), as<std::streamsize>(count));
      output.write(buffer.data(), as<std::streamsize>(count));
      ArrayRequire(input && output, ArrayErrorCode::kBackend);
      bytes -= count;
    }
  }

  static void Unpack(const char* archive, std::uint64_t remaining,
                     std::uint64_t records, std::span<char> buffer,
                     DMRGRetainedMPSFiles& states) {
    const std::filesystem::path directory(states.path_.CStr());
    states.owned_ = std::filesystem::create_directory(directory);
    ArrayRequire(states.owned_, ArrayErrorCode::kBackend);
    std::ifstream input(archive, std::ios::binary);
    for (auto i = 0UZ; i < records; ++i) {
      std::array<std::uint64_t, 2> record{};
      ArrayRequire(remaining >= sizeof(record), ArrayErrorCode::kLayout);
      input.read(reinterpret_cast<char*>(record.data()), sizeof(record));
      remaining -= sizeof(record);
      const auto [name_size, length] = record;
      std::array<char, 256> name{};
      ArrayRequire(input && name_size > 0 && name_size < name.size() &&
                       name_size <= remaining && length > 0 &&
                       length <= remaining - name_size &&
                       std::in_range<std::size_t>(length),
                   ArrayErrorCode::kLayout);
      input.read(name.data(), as<std::streamsize>(name_size));
      const auto filename =
          std::string_view(name.data(), as<std::size_t>(name_size));
      ArrayRequire(input && ValidFileName(filename), ArrayErrorCode::kLayout);
      const auto file = directory / name.data();
      ArrayRequire(!std::filesystem::exists(file), ArrayErrorCode::kLayout);
      std::ofstream output(file, std::ios::binary | std::ios::trunc);
      Copy(input, output, buffer, length);
      output.close();
      ArrayRequire(!output.fail(), ArrayErrorCode::kBackend);
      states.bytes_ = ArraySizeAdd(states.bytes_, as<std::size_t>(length));
      remaining -= name_size + length;
    }
    ArrayRequire(remaining == 0, ArrayErrorCode::kLayout);
  }
};

}  // namespace autoqc

#endif

#endif  // AUTOQC_MRCI_MPS_CHECKPOINT_HPP
