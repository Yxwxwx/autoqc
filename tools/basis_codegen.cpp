#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iterator>
#include <limits>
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

#include "mol/autoaux.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "scf/atomic_radial.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"

namespace autoqc {

int GenerateBasisCatalog(std::span<const char* const> args);

// Stdio's own bounded buffering is external memory in this host-only tool.
using BasisFile = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
static BasisFile OpenFile(const char* path, const char* mode) {
  BasisFile file(std::fopen(path, mode), std::fclose);
  if (!file) {
    throw BasisError(path, 0, 0, 0, "cannot open file");
  }
  return file;
}
static void Digest(std::FILE* file, const BasisDigest& digest) {
  autoqc::msg::print<0>(file, "{}", "BasisDigest{");
  for (auto byte : digest) {
    autoqc::msg::print<0>(file, "0x{:02x},", as<unsigned>(byte));
  }
  autoqc::msg::print<0>(file, "{}", "}");
}
static void Identity(std::FILE* file, const BasisIdentity& identity) {
  autoqc::msg::print<0>(file, "{}", "BasisIdentity{");
  for (const auto& digest :
       {identity.source_hash, identity.value_hash, identity.layout_hash}) {
    Digest(file, digest);
    autoqc::msg::print<0>(file, "{}", ",");
  }
  autoqc::msg::print<0>(file, "BasisTransform::{}}}",
                        identity.transform == BasisTransform::kPreserve
                            ? "kPreserve"
                            : "kUncontract");
}
static bool Identifier(std::string_view value) {
  const auto letter = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  return !value.empty() && value.size() <= 80 && letter(value.front()) &&
         std::all_of(value.begin(), value.end(), [&](char c) {
           return letter(c) || (c >= '0' && c <= '9');
         });
}
static void Shells(std::FILE* file, std::span<const RadialShell> shells) {
  for (const auto& shell : shells) {
    msg::print<0>(file, "{{{},{},{},{},{},{}}},\n", shell.element, shell.l,
                  shell.nprim, shell.nctr, shell.exponent_offset,
                  shell.coefficient_offset);
  }
}
static void Numbers(std::FILE* file, std::span<const double> values) {
  for (double value : values) {
    msg::print<0>(file, "{}{:a},\n", std::signbit(value) ? "-0x" : "0x",
                  std::abs(value));
  }
}
static void SpinorTable(std::FILE* file) {
  msg::print<0>(
      file, "{}",
      "#include \"mol/gto_types.hpp\"\nnamespace autoqc {\n"
      "extern constinit const SpinorAngularEntry kSpinorEntries[] = {\n");
  constexpr auto shells = 25UZ;
  std::array<std::uint16_t, 2 * shells * shells + 1> offsets{};
  auto column = 0UZ, count = 0UZ;
  for (auto l = 0U; l < shells; ++l) {
    ComputeAngularSpinor(l, 0, [&](auto row, auto j, auto value) {
      ArrayRequire(++count <= std::numeric_limits<std::uint16_t>::max() &&
                       row <= std::numeric_limits<std::uint8_t>::max(),
                   ArrayErrorCode::kOverflow);
      offsets.at(column + j + 1) = as<std::uint16_t>(count);
      msg::print<0>(file, "{{{},{{", row);
      Numbers(file, std::array{value.real(), value.imag()});
      msg::print<0>(file, "{}", "}},\n");
    });
    column += SpinorAngularSize(l);
  }
  msg::print<0>(
      file, "{}",
      "};\nextern constinit const std::uint16_t kSpinorOffsets[] = {\n");
  for (const auto offset : offsets) {
    msg::print<0>(file, "{},", offset);
  }
  msg::print<0>(file, "{}", "};\n}\n");
}

static void AtomicTable(std::FILE* file) {
  using Integral = AtomicRadialIntegral;
  msg::print<0>(file, "{}",
                "#include \"scf/atomic_radial.hpp\"\nnamespace autoqc {\n"
                "extern constinit const AtomicRadialIntegral::Expansion "
                "kAtomicExchange[8][AtomicRadialIntegral::kSectors]["
                "AtomicRadialIntegral::kSectors] = {\n");
  for (auto i = 0UZ; i < 8; ++i) {
    const auto a = (i / 2) % 2, c = i % 2, magnetic = i / 4;
    msg::print<0>(file, "{}", "{\n");
    for (auto p = 0; p < Integral::kSectors; ++p) {
      msg::print<0>(file, "{}", "{\n");
      for (auto q = 0; q < Integral::kSectors; ++q) {
        const Integral integral(p, q, {a, a ^ magnetic, c, c ^ magnetic}, true,
                                magnetic ? Integral::Operator::kBreit
                                         : Integral::Operator::kCoulomb);
        msg::print<0>(file, "{}", "{{");
        for (const auto& value : integral.Multipoles()) {
          msg::print<0>(file, "{}", "{");
          Numbers(file, std::span(&value.main, 1));
          if (magnetic) {
            msg::print<0>(file, "{}", "{");
            Numbers(file, value.divergence);
            msg::print<0>(file, "{}", "}");
          }
          msg::print<0>(file, "{}", "},");
        }
        msg::print<0>(file, "{}", "}},\n");
      }
      msg::print<0>(file, "{}", "},\n");
    }
    msg::print<0>(file, "{}", "},\n");
  }
  msg::print<0>(file, "{}", "};\n}\n");
}
static void Generate(BasisView basis, const char* header_path,
                     const char* source_path, const char* symbol) {
  auto header = OpenFile(header_path, "wb"),
       source = OpenFile(source_path, "wb");
  std::array<char, 81> guard{};
  const std::string_view name(symbol);
  std::transform(name.begin(), name.end(), guard.begin(), [](char c) {
    return c >= 'a' && c <= 'z' ? as<char>(c - 'a' + 'A') : c;
  });
  autoqc::msg::print<0>(
      header.get(),
      "// Generated from NWChem data; do not edit.\n#ifndef "
      "AUTOQC_GENERATED_BASIS_{}_HPP\n#define "
      "AUTOQC_GENERATED_BASIS_{}_HPP\n#include <array>\n#include "
      "\"mol/basis.hpp\"\nnamespace autoqc {{\ninline constexpr "
      "std::array<RadialShell,{}> k{}Shells{{{{\n",
      guard.data(), guard.data(), basis.shells.size(), symbol);
  Shells(header.get(), basis.shells);
  const auto* representation =
      basis.representation == AoRepresentation::kSpherical ? "kSpherical"
                                                           : "kCartesian";
  autoqc::msg::print<0>(header.get(),
                        "}}}};\ninline constexpr BasisManifest k{}{{k{}Shells,",
                        symbol, symbol);
  Identity(header.get(), basis.identity);
  autoqc::msg::print<0>(
      header.get(),
      ",AoRepresentation::{}}};\n"
      "extern const std::array<double,{}> k{}Exponents;\n"
      "extern const std::array<double,{}> k{}Coefficients;\n"
      "inline constexpr BasisView "
      "k{}View{{k{}Shells,k{}Exponents,k{}Coefficients,"
      "k{}.identity,k{}.representation}};\n"
      "BasisView {}Basis(const BasisIdentity& expected = k{}.identity);\n"
      "}}  // namespace autoqc\n#endif\n",
      representation, basis.exponents.size(), symbol, basis.coefficients.size(),
      symbol, symbol, symbol, symbol, symbol, symbol, symbol, symbol, symbol);
  const std::string_view path(header_path);
  const auto header_name = path.substr(path.find_last_of("/\\") + 1);
  ArrayRequire(header_name.find_first_of("\"\r\n") == std::string_view::npos,
               ArrayErrorCode::kExpression);
  autoqc::msg::print<0>(
      source.get(),
      "// Generated numerical payload; compile once.\n#include "
      "\"{}\"\nnamespace autoqc {{\n",
      header_name);
  for (std::size_t i = 0; i < 2; ++i) {
    const auto values = i == 0 ? basis.exponents : basis.coefficients;
    autoqc::msg::print<0>(
        source.get(), "const std::array<double,{}> k{}{}{{{{\n", values.size(),
        symbol, i == 0 ? "Exponents" : "Coefficients");
    Numbers(source.get(), values);
    autoqc::msg::print<0>(source.get(), "{}", "}};\n");
  }
  autoqc::msg::print<0>(source.get(),
                        "BasisView {}Basis(const BasisIdentity& expected) "
                        "{{\nstatic constexpr auto identity = ",
                        symbol);
  Identity(source.get(), basis.identity);
  autoqc::msg::print<0>(
      source.get(),
      ";\nArrayRequire(expected == identity, ArrayErrorCode::kLayout);\nreturn "
      "k{}View;\n}}\n}}  // namespace autoqc\n",
      symbol);
  ArrayRequire(std::fflush(header.get()) == 0 &&
                   std::fflush(source.get()) == 0 &&
                   !std::ferror(header.get()) && !std::ferror(source.get()),
               ArrayErrorCode::kBackend);
}
static int BasisCodegen(std::span<const char* const> args) {
  if (args.size() > 1 && std::string_view(args[1]) == "--catalog") {
    return GenerateBasisCatalog(args);
  }
  if ((args.size() != 5 && args.size() != 6) || !Identifier(args[4]) ||
      (args.size() == 6 && std::string_view(args[5]) != "--uncontract")) {
    autoqc::msg::print<0>(
        stderr, "{}",
        "usage: basis_codegen input.nwchem manifest.hpp payload.cpp Symbol "
        "[--uncontract]\n");
    return 2;
  }
  auto text_result =
      ReadBasisText(args[1], SystemAllocator(), std::size_t{64} * 1024 * 1024);
  ArrayRequire(static_cast<bool>(text_result), ArrayErrorCode::kWorkspace);
  const auto& text = text_result.Value();
  auto basis = BasisData::ParseNwchem({text.Data(), text.Size()}, args[1],
                                      SystemAllocator());
  ArrayRequire(static_cast<bool>(basis), ArrayErrorCode::kWorkspace);
  if (args.size() == 6) {
    auto transformed =
        BasisData::Uncontract(basis.Value().View(), SystemAllocator());
    ArrayRequire(static_cast<bool>(transformed), ArrayErrorCode::kWorkspace);
    basis = std::move(transformed);
  }
  Generate(basis.Value().View(), args[2], args[3], args[4]);
  return 0;
}
}  // namespace autoqc

int main(int argc, char** argv) {
  try {
    return autoqc::BasisCodegen({argv, autoqc::as<std::size_t>(argc)});
  } catch (const std::exception& error) {
    const std::array<std::string_view, 2> parts{error.what(), "\n"};
    for (const auto part : parts) {
      if (autoqc::msg::write(stderr, part) != part.size()) {
        break;
      }
    }
    return 1;
  }
}

namespace autoqc {

struct CatalogRecord {
  explicit CatalogRecord(std::pmr::memory_resource* resource)
      : name(resource), file(resource), reason(resource) {}
  std::pmr::string name, file, reason;
  int version = 0;
  BasisIdentity identity;
  BasisCounts counts;
  std::size_t source_bytes = 0;
  AoRepresentation representation = AoRepresentation::kSpherical;
  std::size_t elements_offset = 0, elements_count = 0;
  std::size_t payload = 0;
};

// Internal arrays and the exported view are all constant-initialized.
static void Payload(std::FILE* file, std::size_t id, BasisView basis,
                    std::pmr::memory_resource* resource) {
  std::pmr::vector<double> normalized(basis.coefficients.size(), resource);
  for (auto s = 0UZ; s < basis.shells.size(); ++s) {
    const auto& shell = basis.shells[s];
    NormalizeRadialCoefficientsInto(
        basis, s,
        std::span(normalized)
            .subspan(shell.coefficient_offset,
                     ArrayMultiply(shell.nprim, shell.nctr)));
  }
  msg::print<0>(file, "{}",
                "#include \"mol/basis.hpp\"\nnamespace autoqc {\n"
                "constexpr RadialShell kShells[] = {\n");
  Shells(file, basis.shells);
  msg::print<0>(file, "{}", "};\nconstexpr double kExponents[] = {\n");
  Numbers(file, basis.exponents);
  msg::print<0>(file, "{}", "};\nconstexpr double kCoefficients[] = {\n");
  Numbers(file, basis.coefficients);
  msg::print<0>(file, "{}", "};\nconstexpr double kNormalized[] = {\n");
  Numbers(file, normalized);
  msg::print<0>(file, "{}",
                "};\nconstexpr PreparedBasis::Shell kOrder[] = {\n");
  for (std::uint32_t z = 1; z <= 118; ++z) {
    BasisLayoutCounts counts;
    for (auto s = 0UZ; s < basis.shells.size(); ++s) {
      if (basis.shells[s].element == z) {
        CountBasisShell(counts, basis.shells[s]);
        msg::print<0>(file, "{{{},{},{}}},\n", s, counts.nao[0], counts.nao[1]);
      }
    }
  }
  msg::print<0>(file,
                "}};\nconstexpr PreparedBasis kPrepared{{kShells,kExponents,"
                "kCoefficients,kNormalized,kOrder}};\n"
                "extern constexpr BasisView kCatalogBasis{}{{kShells,"
                "kExponents,kCoefficients,",
                id);
  Identity(file, basis.identity);
  msg::print<0>(
      file, ",AoRepresentation({}),&kPrepared}};\n}}  // namespace autoqc\n",
      as<unsigned>(basis.representation));
}

static void JsonString(std::FILE* file, std::string_view text) {
  autoqc::msg::print<0>(file, "{}", '"');
  for (unsigned char c : text) {
    if (c == '"' || c == '\\') {
      autoqc::msg::print<0>(file, "{}", '\\');
      autoqc::msg::print<0>(file, "{}", as<char>(c));
    } else if (c < 32) {
      autoqc::msg::print<0>(file, "\\u{:04x}", c);
    } else {
      autoqc::msg::print<0>(file, "{}", as<char>(c));
    }
  }
  autoqc::msg::print<0>(file, "{}", '"');
}
static void Hex(std::FILE* file, const BasisDigest& digest) {
  for (auto byte : digest) {
    autoqc::msg::print<0>(file, "{:02x}", as<unsigned>(byte));
  }
}
static void Blob(std::FILE* file, const char* name,
                 std::span<const unsigned char> bytes) {
  const auto chunks = (bytes.size() + 4095) / 4096;
  autoqc::msg::print<0>(
      file, "inline constexpr std::array<std::string_view,{}> {}{{{{\n", chunks,
      name);
  for (std::size_t offset = 0; offset < bytes.size(); offset += 4096) {
    const auto chunk = bytes.subspan(
        offset, std::min(std::size_t{4096}, bytes.size() - offset));
    autoqc::msg::print<0>(file, "{}", "{\"");
    for (std::size_t i = 0; i < chunk.size(); ++i) {
      if (i && i % 96 == 0) {
        autoqc::msg::print<0>(file, "{}", "\"\n\"");
      }
      autoqc::msg::print<0>(file, "\\{:03o}", as<unsigned>(chunk[i]));
    }
    autoqc::msg::print<0>(file, "\",{}}},\n", chunk.size());
  }
  autoqc::msg::print<0>(file, "{}", "}};\n");
}
static void Word(std::pmr::vector<unsigned char>& bytes, std::uint64_t value,
                 std::size_t width) {
  for (std::size_t b = 0; b < width; ++b) {
    bytes.push_back(as<unsigned char>(value & 255));
    value >>= 8;
  }
  ArrayRequire(value == 0, ArrayErrorCode::kOverflow);
}

// Invoked by the host codegen executable; same parser and identity as runtime.
int GenerateBasisCatalog(std::span<const char* const> args) {
  if (args.size() < 6 || args.size() > 8) {
    autoqc::msg::print<0>(
        stderr, "{}",
        "usage: basis_codegen --catalog inputs.txt basis_dir manifest.hpp "
        "catalog.json [autoaux.hpp [payload_dir]]\n");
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
  if (args.size() == 8) {
    const auto generate = [&](const char* name, auto write) {
      std::pmr::string path(args[7], &resource);
      path += name;
      auto file = OpenFile(path.c_str(), "wb");
      write(file.get());
      ArrayRequire(std::fflush(file.get()) == 0 && !std::ferror(file.get()),
                   ArrayErrorCode::kBackend);
    };
    generate("/spinor.cpp", SpinorTable);
    generate("/atomic.cpp", AtomicTable);
  }
  std::pmr::vector<CatalogRecord> records(&resource);
  std::pmr::vector<unsigned char> topology(&resource), elements(&resource),
      aux(&resource);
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
        c = as<char>(c + 32);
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
    record.source_bytes = contents.size();
    record.elements_offset = elements.size();
    BasisFile payload(nullptr, std::fclose);
    if (args.size() == 8) {
      std::pmr::string output(args[7], &resource);
      msg::format_to(std::back_inserter(output), "/{}.cpp", records.size() - 1);
      payload = OpenFile(output.c_str(), "wb");
    }
    try {
      auto parsed = BasisData::ParseNwchem(contents, filename, allocator);
      if (!parsed) {
        throw std::bad_alloc{};
      }
      const auto basis = parsed.Value().View();
      record.identity = basis.identity;
      record.counts = {basis.shells.size(), basis.exponents.size(),
                       basis.coefficients.size(), basis.representation};
      record.representation = basis.representation;
      for (std::uint32_t z = 1; z <= 118; ++z) {
        std::pmr::string sequence(&resource);
        for (const auto& shell : basis.shells) {
          if (shell.element == z) {
            ArrayRequire(
                shell.l <= 255 && shell.nprim <= 255 && shell.nctr <= 255,
                ArrayErrorCode::kOverflow);
            sequence.push_back(as<char>(shell.l));
            sequence.push_back(as<char>(shell.nprim));
            sequence.push_back(as<char>(shell.nctr));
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
        Word(elements, aux.size(), 4);
        const auto plan = PrepareAutoAux(basis, z, &resource);
        Word(aux, plan.size, 1);
        for (const auto& channel : std::span(plan.channels).first(plan.size)) {
          Word(aux, std::bit_cast<std::uint64_t>(channel.first), 8);
          Word(aux, channel.count, 2);
        }
        ++record.elements_count;
      }
      if (payload) {
        record.payload = supported;
        Payload(payload.get(), supported, basis, &resource);
        ArrayRequire(
            std::fflush(payload.get()) == 0 && !std::ferror(payload.get()),
            ArrayErrorCode::kBackend);
      }
      ++supported;
    } catch (const BasisError& error) {
      record.identity.source_hash = BasisSourceHash(contents);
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
    hash.Word(as<std::uint64_t>(record.representation));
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
  autoqc::msg::print<0>(
      header.get(), "{}",
      "// Generated by AutoQC's canonical parser; do not edit.\n"
      "#ifndef AUTOQC_BASIS_CATALOG_DATA_HPP\n#define "
      "AUTOQC_BASIS_CATALOG_DATA_HPP\n"
      "namespace autoqc {\ninline constexpr std::string_view "
      "kBasisCatalogSnapshot = \"");
  Hex(header.get(), snapshot);
  autoqc::msg::print<0>(header.get(), "{}", "\";\n");
  Blob(header.get(), "kCatalogTopology", topology);
  Blob(header.get(), "kCatalogElements", elements);
  if (args.size() >= 7) {
    auto table = OpenFile(args[6], "wb");
    msg::print<0>(table.get(), "{}",
                  "#ifndef AUTOQC_MOL_AUTOAUX_DATA_HPP\n#define "
                  "AUTOQC_MOL_AUTOAUX_DATA_HPP\n#include <array>\n#include "
                  "<string_view>\nnamespace autoqc {\n");
    Blob(table.get(), "kCatalogAutoAux", aux);
    msg::print<0>(table.get(), "{}", "}\n#endif\n");
    ArrayRequire(std::fflush(table.get()) == 0 && !std::ferror(table.get()),
                 ArrayErrorCode::kBackend);
  } else {
    Blob(header.get(), "kCatalogAutoAux", aux);
  }
  autoqc::msg::print<0>(
      header.get(),
      "inline constexpr std::array<BasisCatalogEntry,{}> kBasisCatalog{{{{\n",
      records.size());
  autoqc::msg::print<0>(manifest.get(), "{}", "{\"schema\":1,\"snapshot\":\"");
  Hex(manifest.get(), snapshot);
  autoqc::msg::print<0>(manifest.get(), "{}", "\",\"entries\":[\n");
  bool comma = false;
  for (const auto& record : records) {
    autoqc::msg::print<0>(header.get(), "{}", '{');
    JsonString(header.get(), record.name);
    autoqc::msg::print<0>(header.get(), ",{},", record.version);
    JsonString(header.get(), record.file);
    autoqc::msg::print<0>(header.get(), "{}", ',');
    JsonString(header.get(), record.reason);
    autoqc::msg::print<0>(header.get(), "{}", ",\"");
    for (const auto& digest :
         {record.identity.source_hash, record.identity.value_hash,
          record.identity.layout_hash}) {
      Hex(header.get(), digest);
    }
    autoqc::msg::print<0>(header.get(),
                          "\",{},{},AoRepresentation({}),{},{},{},{}}},\n",
                          record.elements_offset, record.elements_count,
                          as<unsigned>(record.representation),
                          record.counts.shells, record.counts.exponents,
                          record.counts.coefficients, record.source_bytes);
    autoqc::msg::print<0>(manifest.get(), "{}{{\"name\":", comma ? ",\n" : "");
    JsonString(manifest.get(), record.name);
    autoqc::msg::print<0>(manifest.get(),
                          ",\"version\":{},\"file\":", record.version);
    JsonString(manifest.get(), record.file);
    autoqc::msg::print<0>(manifest.get(), "{}", ",\"reason\":");
    JsonString(manifest.get(), record.reason);
    autoqc::msg::print<0>(manifest.get(), "{}", ",\"source_sha256\":\"");
    Hex(manifest.get(), record.identity.source_hash);
    autoqc::msg::print<0>(manifest.get(), "{}", "\"}");
    comma = true;
  }
  msg::print<0>(header.get(), "{}", "}};\n");
  if (args.size() == 8) {
    for (auto i = 0UZ; i < supported; ++i) {
      msg::print<0>(header.get(), "extern const BasisView kCatalogBasis{};\n",
                    i);
    }
    msg::print<0>(header.get(), "{}",
                  "consteval const BasisView* CompiledBasis(const "
                  "BasisCatalogEntry& entry) {\n"
                  "  constexpr const BasisView* values[] = {\n");
    for (const auto& record : records) {
      if (record.reason.empty()) {
        msg::print<0>(header.get(), "&kCatalogBasis{},\n", record.payload);
      } else {
        msg::print<0>(header.get(), "{}", "nullptr,\n");
      }
    }
    msg::print<0>(header.get(), "{}",
                  "  };\n  return values[&entry - kBasisCatalog.data()];\n}\n");
  } else {
    msg::print<0>(
        header.get(), "{}",
        "consteval const BasisView* "
        "CompiledBasis(const BasisCatalogEntry&) { return nullptr; }\n");
  }
  msg::print<0>(header.get(), "{}", "}\n#endif\n");
  autoqc::msg::print<0>(manifest.get(), "{}", "\n]}\n");
  ArrayRequire(std::fflush(header.get()) == 0 &&
                   std::fflush(manifest.get()) == 0 &&
                   !std::ferror(header.get()) && !std::ferror(manifest.get()),
               ArrayErrorCode::kBackend);
  autoqc::msg::print<3>(
      "basis catalog: {} versions, {} supported; topology={} bytes\n",
      records.size(), supported, topology.size());
  return 0;
}

}  // namespace autoqc
