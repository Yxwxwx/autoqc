#include "mol/basis.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>

namespace autoqc {

// SHA-256 with fixed storage. Fields are fed explicitly, never object bytes.
void BasisHash::Byte(std::uint8_t value) {
  block_[used_++] = value;
  ++bytes_;
  if (used_ == block_.size()) {
    Compress();
    used_ = 0;
  }
}

void BasisHash::Text(std::string_view text) {
  for (unsigned char value : text) {
    Byte(value);
  }
}

void BasisHash::Word(std::uint64_t word) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    Byte(static_cast<std::uint8_t>(word >> shift));
  }
}

BasisDigest BasisHash::Finish() {
  const auto bits = bytes_ * 8;
  Byte(0x80);
  while (used_ != 56) {
    Byte(0);
  }
  Word(bits);
  BasisDigest result{};
  for (std::size_t i = 0; i < result.size(); ++i) {
    result[i] = static_cast<std::uint8_t>(state_[i / 4] >> (24 - 8 * (i % 4)));
  }
  return result;
}

void BasisHash::Compress() {
  static constexpr std::array<std::uint32_t, 64> kRound{
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
      0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
      0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
      0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
      0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
      0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
      0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
      0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  std::array<std::uint32_t, 64> words{};
  for (std::size_t i = 0; i < 64; ++i) {
    if (i < 16) {
      for (std::size_t j = 0; j < 4; ++j) {
        words[i] = (words[i] << 8) | block_[4 * i + j];
      }
    } else {
      const auto x = words[i - 15], y = words[i - 2];
      words[i] =
          words[i - 16] + (std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3)) +
          words[i - 7] + (std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10));
    }
  }
  auto [a, b, c, d, e, f, g, h] = state_;
  for (std::size_t i = 0; i < 64; ++i) {
    const auto first = h +
                       (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25)) +
                       ((e & f) ^ (~e & g)) + kRound[i] + words[i];
    const auto second =
        (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22)) +
        ((a & b) ^ (a & c) ^ (b & c));
    h = g;
    g = f;
    f = e;
    e = d + first;
    d = c;
    c = b;
    b = a;
    a = first + second;
  }
  const std::array values{a, b, c, d, e, f, g, h};
  for (std::size_t i = 0; i < 8; ++i) {
    state_[i] += values[i];
  }
}

BasisDigest BasisSourceHash(std::string_view bytes) {
  BasisHash hash;
  hash.Text(bytes);
  return hash.Finish();
}

MemoryResult<Buffer<char>> ReadBasisText(const char* path, Allocator allocator,
                                         std::size_t max_bytes) {
  ArrayRequire(path != nullptr && max_bytes <= kMaxAllocation,
               ArrayErrorCode::kBounds);
  std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
      std::fopen(path, "rb"), std::fclose);
  if (!file) {
    throw BasisError(path, 0, 0, 0, "cannot open file");
  }
  std::array<char, 8192> chunk{};
  std::size_t bytes = 0;
  while (!std::feof(file.get())) {
    const auto count = std::fread(chunk.data(), 1, chunk.size(), file.get());
    if (std::ferror(file.get())) {
      throw BasisError(path, 0, 0, 0, "cannot read file");
    }
    bytes = ArraySizeAdd(bytes, count);
    if (bytes > max_bytes) {
      throw BasisError(path, 0, 0, 0, "basis text exceeds input budget");
    }
  }
  if (std::fseek(file.get(), 0, SEEK_SET) != 0) {
    throw BasisError(path, 0, 0, 0, "basis input must be seekable");
  }
  auto result = Buffer<char>::Create(allocator, bytes);
  if (!result) {
    return result;
  }
  if ((bytes &&
       std::fread(result.Value().Data(), 1, bytes, file.get()) != bytes) ||
      std::fgetc(file.get()) != EOF || std::ferror(file.get())) {
    throw BasisError(path, 0, 0, 0, "basis input changed or read failed");
  }
  return result;
}

BasisError::BasisError(std::string_view file, std::size_t line,
                       std::uint32_t element, std::size_t shell,
                       const char* reason) noexcept
    : BasisError(file, line, element, shell, std::string_view(reason)) {}
BasisError::BasisError(std::string_view file, std::size_t line,
                       std::uint32_t element, std::size_t shell,
                       std::string_view reason) noexcept {
  const auto length = static_cast<int>(std::min(file.size(), std::size_t{240}));
  std::snprintf(message_.data(), message_.size(),
                "%.*s%s:%zu: element=%u shell=%zu: %.*s", length,
                file.empty() ? "" : file.data(), file.size() > 240 ? "..." : "",
                line, element, shell,
                static_cast<int>(std::min(reason.size(), std::size_t{512})),
                reason.empty() ? "" : reason.data());
}
const char* BasisError::what() const noexcept {
  return message_.data();
}

static char Upper(char value) {
  return value >= 'a' && value <= 'z' ? static_cast<char>(value - 'a' + 'A')
                                      : value;
}
static bool EqualWord(std::string_view a, std::string_view b) {
  return a.size() == b.size() &&
         std::equal(a.begin(), a.end(), b.begin(),
                    [](char x, char y) { return Upper(x) == Upper(y); });
}
static bool Space(char value) {
  return value == ' ' || value == '\t' || value == '\r';
}
static std::string_view Token(std::string_view& line) {
  while (!line.empty() && Space(line.front())) {
    line.remove_prefix(1);
  }
  const auto count = line.find_first_of(" \t\r");
  const auto result = line.substr(0, count);
  line.remove_prefix(result.size());
  return result;
}

class NwchemParser {
 public:
  NwchemParser(std::string_view text, std::string_view file,
               NwchemOptions options, std::span<RadialShell> shells = {},
               std::span<double> exponents = {},
               std::span<double> coefficients = {})
      : rest_(text),
        file_(file),
        options_(options),
        shells_(shells),
        exponents_(exponents),
        coefficients_(coefficients) {
    if (rest_.starts_with("\xef\xbb\xbf")) {
      rest_.remove_prefix(3);
    }
  }
  BasisCounts Run() {
    bool block = false, had_header = false;
    if (options_.headerless_representation) {
      Require(options_.dialect.has_value(),
              "headerless input requires explicit dialect");
      Require(*options_.headerless_representation != AoRepresentation::kSpinor,
              "NWChem radial data do not specify spinors");
      counts_.representation = *options_.headerless_representation;
      block = true;
    }
    Next();
    while (!line_.empty()) {
      auto words = line_;
      const auto first = Token(words);
      if (EqualWord(first, "BASIS")) {
        Require(!block, "nested BASIS block or conflicting headerless options");
        Header(words, had_header);
        had_header = true;
        block = true;
        Next();
      } else if (EqualWord(first, "END")) {
        Require(block && Token(words).empty(),
                "unexpected END or trailing token");
        block = false;
        Next();
      } else {
        Require(block, "expected BASIS header");
        element_ = ElementNumber(first);
        Require(element_ != 0, "unsupported directive or unknown element");
        const auto angular = Token(words);
        Require(Token(words).empty(), "extra shell header token");
        bool sp = EqualWord(angular, "SP") ||
                  (options_.dialect == NwchemDialect::kLegacySp &&
                   EqualWord(angular, "L"));
        constexpr std::string_view letters = "SPDFGHIKLMNOQRTUVWXYZABCE";
        const auto l = angular.size() == 1 ? letters.find(Upper(angular[0]))
                                           : letters.npos;
        Require(sp || l != letters.npos, "unsupported angular momentum label");
        Shell(sp, sp ? 0 : static_cast<std::uint32_t>(l));
      }
    }
    Require(!block || !had_header, "missing END");
    Require(counts_.shells != 0, "empty basis");
    (void)counts_.Bytes();
    return counts_;
  }

 private:
  void Require(bool condition, const char* reason) const {
    if (!condition) {
      throw BasisError(file_, line_number_, element_, counts_.shells, reason);
    }
  }
  void Next() {
    line_ = {};
    while (!rest_.empty()) {
      ++line_number_;
      const auto end = rest_.find('\n');
      auto raw = rest_.substr(0, end);
      rest_.remove_prefix(end == rest_.npos ? rest_.size() : end + 1);
      bool quoted = false;
      for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '"') {
          quoted = !quoted;
        }
        if (!quoted && (raw[i] == '#' || raw[i] == '!')) {
          raw = raw.substr(0, i);
          break;
        }
      }
      while (!raw.empty() && Space(raw.front())) {
        raw.remove_prefix(1);
      }
      while (!raw.empty() && Space(raw.back())) {
        raw.remove_suffix(1);
      }
      if (!raw.empty()) {
        line_ = raw;
        return;
      }
    }
  }
  void Header(std::string_view words, bool previous) {
    while (!words.empty() && Space(words.front())) {
      words.remove_prefix(1);
    }
    if (words.starts_with('"')) {
      words.remove_prefix(1);
      const auto end = words.find('"');
      Require(end != words.npos, "unterminated BASIS name");
      words.remove_prefix(end + 1);
    }
    std::optional<AoRepresentation> representation;
    for (auto word = Token(words); !word.empty(); word = Token(words)) {
      if (EqualWord(word, "SPHERICAL") || EqualWord(word, "CARTESIAN")) {
        Require(!representation, "duplicate angular representation");
        representation = EqualWord(word, "SPHERICAL")
                             ? AoRepresentation::kSpherical
                             : AoRepresentation::kCartesian;
      } else {
        Require(EqualWord(word, "PRINT") || EqualWord(word, "NOPRINT"),
                "unsupported BASIS option");
      }
    }
    Require(representation.has_value(),
            "BASIS requires explicit SPHERICAL or CARTESIAN");
    Require(!previous || counts_.representation == *representation,
            "mixed angular representations");
    counts_.representation = *representation;
  }
  double Number(std::string_view token) const {
    // Bounded lexical scratch; oversized numeric tokens are rejected
    // explicitly.
    std::array<char, 128> buffer{};
    Require(!token.empty() && token.size() <= buffer.size(),
            "invalid or oversized numeric token");
    std::transform(token.begin(), token.end(), buffer.begin(), [](char value) {
      return value == 'd' || value == 'D' ? 'e' : value;
    });
    const char* begin = buffer.data();
    const char* end = begin + token.size();
    if (*begin == '+') {
      ++begin;
    }
    double value = 0;
    const auto result =
        std::from_chars(begin, end, value, std::chars_format::general);
    Require(
        result.ec == std::errc{} && result.ptr == end && std::isfinite(value),
        "invalid finite binary64 number");
    return value;
  }
  static bool Numeric(std::string_view line) {
    const char value = line.front();
    return (value >= '0' && value <= '9') || value == '+' || value == '-' ||
           value == '.';
  }
  void Shell(bool sp, std::uint32_t l) {
    Next();
    const auto rows_start = *this;
    std::size_t nprim = 0, columns = 0;
    while (!line_.empty() && Numeric(line_)) {
      auto words = line_;
      Require(Number(Token(words)) > 0, "exponent must be positive");
      std::size_t row_columns = 0;
      for (auto token = Token(words); !token.empty(); token = Token(words)) {
        (void)Number(token);
        row_columns = ArraySizeAdd(row_columns, 1);
      }
      Require(row_columns > 0 && (nprim == 0 || columns == row_columns),
              "inconsistent coefficient columns");
      columns = row_columns;
      nprim = ArraySizeAdd(nprim, 1);
      Next();
    }
    Require(nprim > 0 && (!sp || columns == 2),
            "empty shell or SP without exactly two coefficient columns");
    for (std::size_t branch = 0; branch < (sp ? 2U : 1U); ++branch) {
      const auto nctr = sp ? 1 : columns;
      const RadialShell shell{element_,
                              l + static_cast<std::uint32_t>(branch),
                              nprim,
                              nctr,
                              counts_.exponents,
                              counts_.coefficients};
      if (!shells_.empty()) {
        shells_[counts_.shells] = shell;
      }
      for (std::size_t c = 0; c < nctr; ++c) {
        auto rows = rows_start;
        bool nonzero = false;
        for (std::size_t p = 0; p < nprim; ++p) {
          auto words = rows.line_;
          const auto exponent = rows.Number(Token(words));
          const auto column = sp ? branch : c;
          for (std::size_t skip = 0; skip < column; ++skip) {
            (void)Token(words);
          }
          const auto value = rows.Number(Token(words));
          nonzero = nonzero || value != 0;
          if (!shells_.empty()) {
            exponents_[shell.exponent_offset + p] = exponent;
            coefficients_[shell.coefficient_offset + c * nprim + p] = value;
          }
          rows.Next();
        }
        Require(nonzero, "all-zero contraction");
      }
      counts_.shells = ArraySizeAdd(counts_.shells, 1);
      counts_.exponents = ArraySizeAdd(counts_.exponents, nprim);
      counts_.coefficients =
          ArraySizeAdd(counts_.coefficients, ArrayMultiply(nprim, nctr));
    }
  }
  std::string_view rest_, file_, line_;
  NwchemOptions options_;
  std::span<RadialShell> shells_;
  std::span<double> exponents_, coefficients_;
  BasisCounts counts_;
  std::size_t line_number_ = 0;
  std::uint32_t element_ = 0;
};

BasisCounts InspectNwchem(std::string_view text, std::string_view file,
                          NwchemOptions options) {
  return NwchemParser(text, file, options).Run();
}

MemoryResult<BasisData> BasisData::Allocate(BasisCounts counts,
                                            Allocator allocator) {
  using Result = MemoryResult<BasisData>;
  (void)counts.Bytes();
  auto shells = Buffer<RadialShell>::Create(allocator, counts.shells);
  if (!shells) {
    return Result(shells.Error());
  }
  auto exponents = Buffer<double>::Create(allocator, counts.exponents);
  if (!exponents) {
    return Result(exponents.Error());
  }
  auto coefficients = Buffer<double>::Create(allocator, counts.coefficients);
  if (!coefficients) {
    return Result(coefficients.Error());
  }
  return Result(
      BasisData(std::move(shells).Value(), std::move(exponents).Value(),
                std::move(coefficients).Value(), counts.representation));
}

MemoryResult<BasisData> BasisData::ParseNwchem(std::string_view text,
                                               std::string_view file,
                                               Allocator allocator,
                                               NwchemOptions options) {
  auto result = Allocate(InspectNwchem(text, file, options), allocator);
  if (!result) {
    return result;
  }
  auto& basis = result.Value();
  (void)NwchemParser(text, file, options, basis.shells_.Span(),
                     basis.exponents_.Span(), basis.coefficients_.Span())
      .Run();
  basis.Identify(BasisSourceHash(text), BasisTransform::kPreserve);
  return result;
}

void ValidateBasis(BasisView basis) {
  ArrayRequire(!basis.shells.empty() &&
                   basis.representation <= AoRepresentation::kSpherical,
               ArrayErrorCode::kLayout);
  for (const auto& shell : basis.shells) {
    ArrayRequire(shell.element > 0 && shell.element <= 118 && shell.l <= 24 &&
                     shell.nprim > 0 && shell.nctr > 0,
                 ArrayErrorCode::kLayout);
    ArrayRequire(ArraySizeAdd(shell.exponent_offset, shell.nprim) <=
                         basis.exponents.size() &&
                     ArraySizeAdd(shell.coefficient_offset,
                                  ArrayMultiply(shell.nprim, shell.nctr)) <=
                         basis.coefficients.size(),
                 ArrayErrorCode::kBounds);
    for (std::size_t p = 0; p < shell.nprim; ++p) {
      const double exponent = basis.exponents[shell.exponent_offset + p];
      ArrayRequire(std::isfinite(exponent) && exponent > 0,
                   ArrayErrorCode::kNumeric);
    }
    for (std::size_t c = 0; c < shell.nctr; ++c) {
      bool nonzero = false;
      for (std::size_t p = 0; p < shell.nprim; ++p) {
        const double value =
            basis.coefficients[shell.coefficient_offset + c * shell.nprim + p];
        ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
        nonzero = nonzero || value != 0;
      }
      ArrayRequire(nonzero, ArrayErrorCode::kNumeric);
    }
  }
}

BasisIdentity IdentifyBasis(BasisView basis) {
  ValidateBasis(basis);
  BasisHash layout, values;
  layout.Text(kAoConvention);
  layout.Word(basis.shells.size());
  layout.Word(static_cast<std::uint64_t>(basis.representation));
  values.Text("autoqc-basis-binary64-v1");
  values.Text(kAoConvention);
  values.Word(static_cast<std::uint64_t>(basis.identity.transform));
  for (const auto& shell : basis.shells) {
    for (const auto field :
         {static_cast<std::size_t>(shell.element),
          static_cast<std::size_t>(shell.l), shell.nprim, shell.nctr}) {
      layout.Word(field);
      values.Word(field);
    }
    for (std::size_t p = 0; p < shell.nprim; ++p) {
      values.Word(std::bit_cast<std::uint64_t>(
          basis.exponents[shell.exponent_offset + p]));
    }
    for (std::size_t cp = 0; cp < shell.nprim * shell.nctr; ++cp) {
      const double coefficient =
          basis.coefficients[shell.coefficient_offset + cp];
      values.Word(
          std::bit_cast<std::uint64_t>(coefficient == 0 ? 0. : coefficient));
    }
  }
  return {basis.identity.source_hash, values.Finish(), layout.Finish(),
          basis.identity.transform};
}

void BasisData::Identify(BasisDigest source_hash, BasisTransform transform) {
  auto basis = View();
  basis.identity.source_hash = source_hash;
  basis.identity.transform = transform;
  identity_ = IdentifyBasis(basis);
}

// Exact stable deduplication within element/l; rows unused by every contraction
// disappear.
static bool RetainPrimitive(BasisView source, std::size_t shell_index,
                            std::size_t primitive) {
  const auto& shell = source.shells[shell_index];
  const auto active = [&](const RadialShell& candidate, std::size_t p) {
    for (std::size_t c = 0; c < candidate.nctr; ++c) {
      if (source.coefficients[candidate.coefficient_offset +
                              c * candidate.nprim + p] != 0) {
        return true;
      }
    }
    return false;
  };
  if (!active(shell, primitive)) {
    return false;
  }
  const double exponent = source.exponents[shell.exponent_offset + primitive];
  for (std::size_t i = 0; i <= shell_index; ++i) {
    const auto& previous = source.shells[i];
    if (previous.element != shell.element || previous.l != shell.l) {
      continue;
    }
    const auto end = i == shell_index ? primitive : previous.nprim;
    for (std::size_t p = 0; p < end; ++p) {
      if (source.exponents[previous.exponent_offset + p] == exponent &&
          active(previous, p)) {
        return false;
      }
    }
  }
  return true;
}

MemoryResult<BasisData> BasisData::Clone(BasisView source,
                                         Allocator allocator) {
  ArrayRequire(IdentifyBasis(source) == source.identity,
               ArrayErrorCode::kLayout);
  auto result = Allocate({source.shells.size(), source.exponents.size(),
                          source.coefficients.size(), source.representation},
                         allocator);
  if (result) {
    auto& data = result.Value();
    std::copy(source.shells.begin(), source.shells.end(), data.shells_.Data());
    std::copy(source.exponents.begin(), source.exponents.end(),
              data.exponents_.Data());
    std::copy(source.coefficients.begin(), source.coefficients.end(),
              data.coefficients_.Data());
    data.identity_ = source.identity;
  }
  return result;
}

MemoryResult<BasisData> BasisData::Uncontract(BasisView source,
                                              Allocator allocator) {
  ValidateBasis(source);
  std::size_t count = 0;
  for (std::size_t i = 0; i < source.shells.size(); ++i) {
    for (std::size_t p = 0; p < source.shells[i].nprim; ++p) {
      if (RetainPrimitive(source, i, p)) {
        count = ArraySizeAdd(count, 1);
      }
    }
  }
  auto result =
      Allocate({count, count, count, source.representation}, allocator);
  if (!result) {
    return result;
  }
  auto& target = result.Value();
  std::size_t output = 0;
  for (std::size_t i = 0; i < source.shells.size(); ++i) {
    const auto& shell = source.shells[i];
    for (std::size_t p = 0; p < shell.nprim; ++p) {
      if (!RetainPrimitive(source, i, p)) {
        continue;
      }
      target.shells_.Span()[output] = {shell.element, shell.l, 1, 1,
                                       output,        output};
      target.exponents_.Span()[output] =
          source.exponents[shell.exponent_offset + p];
      target.coefficients_.Span()[output] = 1.;
      ++output;
    }
  }
  target.Identify(source.identity.source_hash, BasisTransform::kUncontract);
  return result;
}

}  // namespace autoqc
