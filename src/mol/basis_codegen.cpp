#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <memory>
#include <span>
#include <string_view>
#include <utility>

#include "mol/basis.hpp"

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
  std::fputs("BasisDigest{", file);
  for (auto byte : digest) {
    std::fprintf(file, "0x%02x,", static_cast<unsigned>(byte));
  }
  std::fputs("}", file);
}
static void Identity(std::FILE* file, const BasisIdentity& identity) {
  std::fputs("BasisIdentity{", file);
  for (const auto& digest :
       {identity.source_hash, identity.value_hash, identity.layout_hash}) {
    Digest(file, digest);
    std::fputs(",", file);
  }
  std::fprintf(file, "BasisTransform::%s}",
               identity.transform == BasisTransform::kPreserve ? "kPreserve"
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
static void Generate(BasisView basis, const char* header_path,
                     const char* source_path, const char* symbol) {
  auto header = OpenFile(header_path, "wb"),
       source = OpenFile(source_path, "wb");
  std::array<char, 81> guard{};
  const std::string_view name(symbol);
  std::transform(name.begin(), name.end(), guard.begin(), [](char c) {
    return c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c;
  });
  std::fprintf(
      header.get(),
      "// Generated from NWChem data; do not edit.\n"
      "#ifndef AUTOQC_GENERATED_BASIS_%s_HPP\n#define "
      "AUTOQC_GENERATED_BASIS_%s_HPP\n"
      "#include <array>\n#include \"mol/basis.hpp\"\nnamespace autoqc {\n"
      "inline constexpr std::array<RadialShell,%zu> k%sShells{{\n",
      guard.data(), guard.data(), basis.shells.size(), symbol);
  for (const auto& shell : basis.shells) {
    std::fprintf(header.get(), "{%u,%u,%zu,%zu,%zu,%zu},\n", shell.element,
                 shell.l, shell.nprim, shell.nctr, shell.exponent_offset,
                 shell.coefficient_offset);
  }
  const auto* representation =
      basis.representation == AoRepresentation::kSpherical ? "kSpherical"
                                                           : "kCartesian";
  std::fprintf(header.get(),
               "}};\ninline constexpr BasisManifest k%s{k%sShells,", symbol,
               symbol);
  Identity(header.get(), basis.identity);
  std::fprintf(header.get(),
               ",AoRepresentation::%s};\nBasisView %sBasis(const "
               "BasisIdentity& expected = k%s.identity);\n}  // namespace "
               "autoqc\n#endif\n",
               representation, symbol, symbol);
  std::fprintf(source.get(),
               "// Generated numerical payload; compile once.\n#include "
               "\"mol/basis.hpp\"\nnamespace autoqc {\n"
               "static const std::array<RadialShell,%zu> k%sPayloadShells{{\n",
               basis.shells.size(), symbol);
  for (const auto& shell : basis.shells) {
    std::fprintf(source.get(), "{%u,%u,%zu,%zu,%zu,%zu},\n", shell.element,
                 shell.l, shell.nprim, shell.nctr, shell.exponent_offset,
                 shell.coefficient_offset);
  }
  std::fputs("}};\n", source.get());
  for (std::size_t i = 0; i < 2; ++i) {
    const auto values = i == 0 ? basis.exponents : basis.coefficients;
    std::fprintf(source.get(), "static const std::array<double,%zu> k%s%s{{\n",
                 values.size(), symbol, i == 0 ? "Exponents" : "Coefficients");
    for (double value : values) {
      std::fprintf(source.get(), "%a,\n", value);
    }
    std::fputs("}};\n", source.get());
  }
  std::fprintf(source.get(),
               "BasisView %sBasis(const BasisIdentity& expected) {\nstatic "
               "constexpr auto identity = ",
               symbol);
  Identity(source.get(), basis.identity);
  std::fprintf(
      source.get(),
      ";\nArrayRequire(expected == identity, ArrayErrorCode::kLayout);\n"
      "return "
      "{k%sPayloadShells,k%sExponents,k%sCoefficients,identity,"
      "AoRepresentation::%s};"
      "\n}\n}  // namespace autoqc\n",
      symbol, symbol, symbol, representation);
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
    std::fputs(
        "usage: basis_codegen input.nwchem manifest.hpp payload.cpp Symbol "
        "[--uncontract]\n",
        stderr);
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
    return autoqc::BasisCodegen({argv, static_cast<std::size_t>(argc)});
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
