#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <memory_resource>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mol/basis.hpp"

namespace autoqc {

struct CatalogRecord {
  explicit CatalogRecord(std::pmr::memory_resource* resource)
      : name(resource), file(resource), reason(resource) {}
  std::pmr::string name, file, reason;
  int version = 0;
  BasisIdentity identity;
  AoRepresentation representation = AoRepresentation::kSpherical;
  std::size_t elements_offset = 0, elements_count = 0;
};

static void JsonString(std::FILE* file, std::string_view text) {
  std::fputc('"', file);
  for (unsigned char c : text) {
    if (c == '"' || c == '\\') {
      std::fputc('\\', file);
      std::fputc(c, file);
    } else if (c < 32) {
      std::fprintf(file, "\\u%04x", c);
    } else {
      std::fputc(c, file);
    }
  }
  std::fputc('"', file);
}
static void Hex(std::FILE* file, const BasisDigest& digest) {
  for (auto byte : digest) {
    std::fprintf(file, "%02x", static_cast<unsigned>(byte));
  }
}
static void Blob(std::FILE* file, const char* name,
                 std::span<const unsigned char> bytes) {
  const auto chunks = (bytes.size() + 4095) / 4096;
  std::fprintf(file, "inline constexpr std::array<std::string_view,%zu> %s{{\n",
               chunks, name);
  for (std::size_t offset = 0; offset < bytes.size(); offset += 4096) {
    const auto chunk = bytes.subspan(
        offset, std::min(std::size_t{4096}, bytes.size() - offset));
    std::fputs("{\"", file);
    for (std::size_t i = 0; i < chunk.size(); ++i) {
      if (i && i % 96 == 0) {
        std::fputs("\"\n\"", file);
      }
      std::fprintf(file, "\\%03o", static_cast<unsigned>(chunk[i]));
    }
    std::fprintf(file, "\",%zu},\n", chunk.size());
  }
  std::fputs("}};\n", file);
}
static void Word(std::pmr::vector<unsigned char>& bytes, std::size_t value,
                 std::size_t width) {
  for (std::size_t b = 0; b < width; ++b) {
    bytes.push_back(static_cast<unsigned char>(value & 255));
    value >>= 8;
  }
  ArrayRequire(value == 0, ArrayErrorCode::kOverflow);
}

// Invoked by the host codegen executable; same parser and identity as runtime.
int GenerateBasisCatalog(std::span<const char* const> args) {
  if (args.size() != 6) {
    std::fputs(
        "usage: basis_codegen --catalog inputs.txt basis_dir manifest.hpp "
        "catalog.json\n",
        stderr);
    return 2;
  }
  BudgetAllocator budget(SystemAllocator(), std::size_t{1024} * 1024 * 1024);
  const auto allocator = budget.GetAllocator();
  PmrResource resource(allocator);
  auto input = ReadBasisText(args[2], allocator, std::size_t{1024} * 1024);
  if (!input) {
    throw std::bad_alloc{};
  }
  std::string_view lines(input.Value().Data(), input.Value().Size());
  std::pmr::vector<CatalogRecord> records(&resource);
  std::pmr::vector<unsigned char> topology(&resource), elements(&resource);
  std::pmr::unordered_map<std::pmr::string, std::size_t> sequences(&resource);
  std::size_t supported = 0;
  while (!lines.empty()) {
    const auto end = lines.find('\n');
    const auto filename = lines.substr(0, end);
    lines.remove_prefix(filename.size() +
                        (end == std::string_view::npos ? 0 : 1));
    if (filename.empty()) {
      continue;
    }
    records.emplace_back(&resource);
    auto& record = records.back();
    record.file.assign(filename);
    ArrayRequire(filename.ends_with(".nw"), ArrayErrorCode::kExpression);
    const auto suffix = filename.substr(0, filename.size() - 3);
    const auto dot = suffix.rfind('.');
    ArrayRequire(dot != std::string_view::npos, ArrayErrorCode::kExpression);
    record.name.assign(suffix.substr(0, dot));
    for (auto& c : record.name) {
      if (c >= 'A' && c <= 'Z') {
        c = static_cast<char>(c + 32);
      }
    }
    const auto version = suffix.substr(dot + 1);
    const auto [stop, error] = std::from_chars(
        version.data(), version.data() + version.size(), record.version);
    ArrayRequire(error == std::errc{} &&
                 stop == version.data() + version.size() &&
                 record.version >= 0);
    std::pmr::string path(args[3], &resource);
    path += '/';
    path += filename;
    auto text = ReadBasisText(path.c_str(), allocator,
                              std::size_t{64} * std::size_t{1024} * 1024);
    if (!text) {
      throw std::bad_alloc{};
    }
    const std::string_view contents(text.Value().Data(), text.Value().Size());
    record.identity.source_hash = BasisSourceHash(contents);
    record.elements_offset = elements.size();
    try {
      auto parsed = BasisData::ParseNwchem(contents, filename, allocator);
      if (!parsed) {
        throw std::bad_alloc{};
      }
      const auto basis = parsed.Value().View();
      record.identity = basis.identity;
      record.representation = basis.representation;
      for (std::uint32_t z = 1; z <= 118; ++z) {
        std::pmr::string sequence(&resource);
        for (const auto& shell : basis.shells) {
          if (shell.element == z) {
            ArrayRequire(
                shell.l <= 255 && shell.nprim <= 255 && shell.nctr <= 255,
                ArrayErrorCode::kOverflow);
            sequence.push_back(static_cast<char>(shell.l));
            sequence.push_back(static_cast<char>(shell.nprim));
            sequence.push_back(static_cast<char>(shell.nctr));
          }
        }
        if (sequence.empty()) {
          continue;
        }
        const auto [position, inserted] =
            sequences.try_emplace(sequence, topology.size());
        if (inserted) {
          topology.insert(topology.end(), sequence.begin(), sequence.end());
        }
        Word(elements, z, 1);
        Word(elements, position->second, 4);
        Word(elements, sequence.size() / 3, 2);
        ++record.elements_count;
      }
      ++supported;
    } catch (const BasisError& error) {
      record.reason.assign(error.what());
    }
  }
  std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
    return a.name == b.name ? a.version < b.version : a.name < b.name;
  });
  ArrayRequire(!records.empty());
  BasisHash hash;
  hash.Text("autoqc-installed-catalog-v1");
  hash.Text(kBasisParserProfile);
  hash.Text(kAoConvention);
  for (std::size_t i = 0; i < records.size(); ++i) {
    const auto& record = records[i];
    ArrayRequire(!i || record.name != records[i - 1].name ||
                 record.version != records[i - 1].version);
    hash.Word(record.name.size());
    hash.Text(record.name);
    hash.Word(record.version);
    for (const auto& digest :
         {record.identity.source_hash, record.identity.value_hash,
          record.identity.layout_hash}) {
      for (auto byte : digest) {
        hash.Byte(byte);
      }
    }
    hash.Word(static_cast<std::uint64_t>(record.representation));
    hash.Word(record.reason.size());
    hash.Text(record.reason);
  }
  const auto snapshot = hash.Finish();
  using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
  File header(std::fopen(args[4], "wb"), std::fclose),
      manifest(std::fopen(args[5], "wb"), std::fclose);
  if (!header || !manifest) {
    throw BasisError("catalog", 0, 0, 0, "cannot create catalog outputs");
  }
  std::fputs(
      "// Generated by AutoQC's canonical parser; do not edit.\n"
      "#ifndef AUTOQC_BASIS_CATALOG_DATA_HPP\n#define "
      "AUTOQC_BASIS_CATALOG_DATA_HPP\n"
      "namespace autoqc {\ninline constexpr std::string_view "
      "kBasisCatalogSnapshot = \"",
      header.get());
  Hex(header.get(), snapshot);
  std::fputs("\";\n", header.get());
  Blob(header.get(), "kCatalogTopology", topology);
  Blob(header.get(), "kCatalogElements", elements);
  std::fprintf(
      header.get(),
      "inline constexpr std::array<BasisCatalogEntry,%zu> kBasisCatalog{{\n",
      records.size());
  std::fputs("{\"schema\":1,\"snapshot\":\"", manifest.get());
  Hex(manifest.get(), snapshot);
  std::fputs("\",\"entries\":[\n", manifest.get());
  bool comma = false;
  for (const auto& record : records) {
    std::fputc('{', header.get());
    JsonString(header.get(), record.name);
    std::fprintf(header.get(), ",%d,", record.version);
    JsonString(header.get(), record.file);
    std::fputc(',', header.get());
    JsonString(header.get(), record.reason);
    std::fputs(",\"", header.get());
    for (const auto& digest :
         {record.identity.source_hash, record.identity.value_hash,
          record.identity.layout_hash}) {
      Hex(header.get(), digest);
    }
    std::fprintf(header.get(), "\",%zu,%zu,AoRepresentation(%u)},\n",
                 record.elements_offset, record.elements_count,
                 static_cast<unsigned>(record.representation));
    std::fprintf(manifest.get(), "%s{\"name\":", comma ? ",\n" : "");
    JsonString(manifest.get(), record.name);
    std::fprintf(manifest.get(), ",\"version\":%d,\"file\":", record.version);
    JsonString(manifest.get(), record.file);
    std::fputs(",\"reason\":", manifest.get());
    JsonString(manifest.get(), record.reason);
    std::fputs(",\"source_sha256\":\"", manifest.get());
    Hex(manifest.get(), record.identity.source_hash);
    std::fputs("\"}", manifest.get());
    comma = true;
  }
  std::fputs("}};\n}\n#endif\n", header.get());
  std::fputs("\n]}\n", manifest.get());
  ArrayRequire(std::fflush(header.get()) == 0 &&
                   std::fflush(manifest.get()) == 0 &&
                   !std::ferror(header.get()) && !std::ferror(manifest.get()),
               ArrayErrorCode::kBackend);
  std::printf(
      "basis catalog: %zu versions, %zu supported; topology=%zu bytes\n",
      records.size(), supported, topology.size());
  return 0;
}

}  // namespace autoqc
