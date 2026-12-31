#ifndef AUTOQC_BASIS_HPP
#define AUTOQC_BASIS_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>

#include "utils/allocator.hpp"  // IWYU pragma: export
#include "utils/cast.hpp"

namespace autoqc {

constexpr std::uint32_t ElementNumber(std::string_view symbol) {
  constexpr std::string_view kSymbols =
      "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
      "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb "
      "Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re "
      "Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es "
      "Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og";
  // Two-letter element lookup is also on the hot NWChem shell-header path.
  const auto index = [](std::string_view name) {
    std::size_t result = 0;
    for (const char c : name) {
      const auto lower = c >= 'A' && c <= 'Z' ? c + 32 : c;
      if (lower < 'a' || lower > 'z') {
        return 0UZ;
      }
      result = result * 26 + as<std::size_t>(lower - 'a' + 1);
    }
    return result;
  };
  static constexpr auto kNumbers = [=] {
    std::array<std::uint8_t, 1 + 26 + 26 * 26> numbers{};
    auto remaining = kSymbols;
    for (std::uint8_t z = 1; !remaining.empty(); ++z) {
      const auto end = remaining.find(' ');
      numbers[index(remaining.substr(0, end))] = z;
      if (end == std::string_view::npos) {
        break;
      }
      remaining.remove_prefix(end + 1);
    }
    return numbers;
  }();
  return symbol.size() <= 2 ? kNumbers[index(symbol)] : 0;
}

inline constexpr std::string_view kAoConvention = "autoqc-ao-v1";
inline constexpr std::string_view kBasisParserProfile = "bse-nwchem-v1";
using BasisDigest = std::array<std::uint8_t, 32>;
// Stable SHA-256 encoding for basis and molecular identities. Word is
// big-endian.
class BasisHash {
 public:
  void Byte(std::uint8_t value);
  void Text(std::string_view text);
  void Word(std::uint64_t word);
  // Checkpoints preserve signed zero and encode complex components in order.
  void Scalar(double x) {
    Word(std::bit_cast<std::uint64_t>(x));
  }
  void Scalar(std::complex<double> x) {
    Scalar(x.real());
    Scalar(x.imag());
  }
  BasisDigest Finish();

 private:
  void Compress();
  std::array<std::uint32_t, 8> state_{0x6a09e667, 0xbb67ae85, 0x3c6ef372,
                                      0xa54ff53a, 0x510e527f, 0x9b05688c,
                                      0x1f83d9ab, 0x5be0cd19};
  std::array<std::uint8_t, 64> block_{};
  std::size_t used_ = 0;
  std::uint64_t bytes_ = 0;
};
BasisDigest BasisSourceHash(std::string_view bytes);
// Explicit file I/O, separate from parsing and Mole construction. Stdio buffers
// and exception runtime storage are external; returned bytes use this
// allocator.
MemoryResult<Buffer<char>> ReadBasisText(const char* path, Allocator allocator,
                                         std::size_t max_bytes);

enum class AoRepresentation : std::uint8_t { kCartesian, kSpherical, kSpinor };
enum class NwchemDialect : std::uint8_t { kBse, kLegacySp };
enum class BasisTransform : std::uint8_t { kPreserve, kUncontract };

// Raw coefficients multiply normalized primitives; contraction-major,
// c*nprim+p. Element belongs to the reusable basis, not to a molecule's center
// index.
struct RadialShell {
  std::uint32_t element, l;
  std::size_t nprim, nctr, exponent_offset, coefficient_offset;
  friend bool operator==(const RadialShell&, const RadialShell&) = default;
};

constexpr std::size_t AngularSize(std::size_t l,
                                  AoRepresentation representation) {
  switch (representation) {
    case AoRepresentation::kCartesian:
      return ArrayMultiply(ArraySizeAdd(l, 1), ArraySizeAdd(l, 2)) / 2;
    case AoRepresentation::kSpherical:
      return ArraySizeAdd(ArrayMultiply(2, l), 1);
    case AoRepresentation::kSpinor:
      return ArraySizeAdd(ArrayMultiply(4, l), 2);
  }
  throw ArrayError(ArrayErrorCode::kLayout);
}

struct BasisIdentity {
  BasisDigest source_hash{}, value_hash{}, layout_hash{};
  BasisTransform transform = BasisTransform::kPreserve;
  friend bool operator==(const BasisIdentity&, const BasisIdentity&) = default;
};

// SDK data in element order. AO ends are local to an element, so the same
// records serve every geometry, ghost and repeated center. The original
// radial order and unnormalized coefficients define the scientific identity.
struct PreparedBasis {
  struct Shell {
    std::uint32_t radial, cartesian_end, spherical_end;
  };
  std::span<const RadialShell> radial;
  std::span<const double> exponents, coefficients, normalized;
  std::span<const Shell> order;

  constexpr std::span<const Shell> Element(std::uint32_t z) const {
    const auto part =
        std::ranges::equal_range(order, z, {}, [&](const auto& s) {
          ArrayRequire(s.radial < radial.size(), ArrayErrorCode::kLayout);
          return radial[s.radial].element;
        });
    ArrayRequire(!part.empty(), ArrayErrorCode::kLayout);
    return {part.begin(), part.end()};
  }
};

// All spans borrow immutable storage from a BasisData or embedded payload.
struct BasisView {
  std::span<const RadialShell> shells;
  std::span<const double> exponents, coefficients;
  BasisIdentity identity;
  AoRepresentation representation = AoRepresentation::kSpherical;
  const PreparedBasis* prepared = nullptr;
  // A copied view may have been sliced or rebound to a different contraction.
  constexpr const PreparedBasis* Prepared() const {
    const auto same = [](auto a, auto b) {
      return a.data() == b.data() && a.size() == b.size();
    };
    return prepared && prepared->order.size() == shells.size() &&
                   prepared->normalized.size() == coefficients.size() &&
                   same(shells, prepared->radial) &&
                   same(exponents, prepared->exponents) &&
                   same(coefficients, prepared->coefficients)
               ? prepared
               : nullptr;
  }
};

// Generated headers carry topology and identity; numerical arrays live in one
// TU.
struct BasisManifest {
  std::span<const RadialShell> shells;
  BasisIdentity identity;
  AoRepresentation representation = AoRepresentation::kSpherical;
};
inline constexpr std::size_t kNoBasis = std::numeric_limits<std::size_t>::max();

struct CenterBasis {
  std::uint32_t element;
  std::size_t basis_slot;
  constexpr bool HasBasis() const {
    return basis_slot != kNoBasis;
  }
};
struct BasisShellInstance {
  std::size_t center, basis_slot, radial_shell;
  friend bool operator==(const BasisShellInstance&,
                         const BasisShellInstance&) = default;
};
struct BasisLayoutCounts {
  std::size_t shells = 0;
  std::array<std::size_t, 3> nao{};
  std::size_t max_l = 0, max_nprim = 0, max_nctr = 0;
  friend bool operator==(const BasisLayoutCounts&,
                         const BasisLayoutCounts&) = default;
};

constexpr void UpdateBasisMaxima(BasisLayoutCounts& count,
                                 const RadialShell& shell) {
  ArrayRequire(shell.l <= 24 && shell.nprim > 0 && shell.nctr > 0,
               ArrayErrorCode::kLayout);
  count.max_l = std::max(count.max_l, as<std::size_t>(shell.l));
  count.max_nprim = std::max(count.max_nprim, shell.nprim);
  count.max_nctr = std::max(count.max_nctr, shell.nctr);
}

constexpr void CountBasisShell(BasisLayoutCounts& count,
                               const RadialShell& shell) {
  UpdateBasisMaxima(count, shell);
  count.shells = ArraySizeAdd(count.shells, 1);
  for (std::size_t r = 0; r < count.nao.size(); ++r) {
    count.nao[r] = ArraySizeAdd(
        count.nao[r],
        ArrayMultiply(shell.nctr,
                      AngularSize(shell.l, as<AoRepresentation>(r))));
  }
}

template <class Bases>
constexpr BasisLayoutCounts CountBasisLayout(
    std::span<const CenterBasis> centers, const Bases& bases) {
  BasisLayoutCounts count;
  for (const auto& center : centers) {
    ArrayRequire(center.element > 0 && center.element <= 118,
                 ArrayErrorCode::kBounds);
    if (!center.HasBasis()) {
      continue;
    }
    ArrayRequire(center.basis_slot < bases.size(), ArrayErrorCode::kBounds);
    const auto& basis = bases[center.basis_slot];
    if constexpr (requires { basis.Prepared(); }) {
      if (const auto* data = basis.Prepared()) {
        const auto part = data->Element(center.element);
        count.shells = ArraySizeAdd(count.shells, part.size());
        count.nao[0] = ArraySizeAdd(count.nao[0], part.back().cartesian_end);
        count.nao[1] = ArraySizeAdd(count.nao[1], part.back().spherical_end);
        count.nao[2] = ArrayMultiply(2, count.nao[1]);
        for (const auto& shell : part) {
          ArrayRequire(shell.radial < basis.shells.size(),
                       ArrayErrorCode::kLayout);
          UpdateBasisMaxima(count, basis.shells[shell.radial]);
        }
        continue;
      }
    }
    bool found = false;
    for (const auto& shell : basis.shells) {
      if (shell.element != center.element) {
        continue;
      }
      found = true;
      CountBasisShell(count, shell);
    }
    ArrayRequire(found, ArrayErrorCode::kLayout);
  }
  return count;
}

struct BasisLayoutView {
  std::span<const BasisShellInstance> shells;
  std::span<const std::size_t> atom_shell_offsets;
  std::array<std::span<const std::size_t>, 3> ao_loc;
  BasisLayoutCounts counts;
  std::span<const BasisDigest> center_basis_values;
};

// The same fill routine serves constexpr arrays and explicit runtime buffers.
template <class Bases>
constexpr void FillBasisLayout(std::span<const CenterBasis> centers,
                               const Bases& bases,
                               std::span<BasisShellInstance> shells,
                               std::span<std::size_t> atom_offsets,
                               std::array<std::span<std::size_t>, 3> ao_loc,
                               BasisLayoutCounts counts) {
  ArrayRequire(shells.size() == counts.shells);
  ArrayRequire(atom_offsets.size() == ArraySizeAdd(centers.size(), 1));
  for (auto offsets : ao_loc) {
    ArrayRequire(offsets.size() == ArraySizeAdd(shells.size(), 1));
  }
  for (auto offsets : ao_loc) {
    offsets[0] = 0;
  }
  std::size_t index = 0;
  for (std::size_t atom = 0; atom < centers.size(); ++atom) {
    atom_offsets[atom] = index;
    const auto& center = centers[atom];
    ArrayRequire(center.element && center.element <= 118,
                 ArrayErrorCode::kBounds);
    if (!center.HasBasis()) {
      continue;
    }
    ArrayRequire(center.basis_slot < bases.size(), ArrayErrorCode::kBounds);
    const auto& basis = bases[center.basis_slot];
    const auto radial = basis.shells;
    if constexpr (requires { basis.Prepared(); }) {
      if (const auto* data = basis.Prepared()) {
        const auto first = index;
        const auto part = data->Element(center.element);
        ArrayRequire(part.size() <= shells.size() - index,
                     ArrayErrorCode::kLayout);
        for (const auto& shell : part) {
          ArrayRequire(shell.radial < radial.size(), ArrayErrorCode::kLayout);
          shells[index++] = {atom, center.basis_slot, shell.radial};
          ao_loc[0][index] =
              ArraySizeAdd(ao_loc[0][first], shell.cartesian_end);
          ao_loc[1][index] =
              ArraySizeAdd(ao_loc[1][first], shell.spherical_end);
          ao_loc[2][index] = ArrayMultiply(2, ao_loc[1][index]);
        }
        continue;
      }
    }
    for (std::size_t s = 0; s < radial.size(); ++s) {
      const auto& shell = radial[s];
      if (shell.element != center.element) {
        continue;
      }
      ArrayRequire(
          index < shells.size() && shell.l <= 24 && shell.nprim && shell.nctr,
          ArrayErrorCode::kLayout);
      shells[index] = {atom, center.basis_slot, s};
      for (std::size_t r = 0; r < ao_loc.size(); ++r) {
        ao_loc[r][index + 1] = ArraySizeAdd(
            ao_loc[r][index],
            ArrayMultiply(shell.nctr,
                          AngularSize(shell.l, as<AoRepresentation>(r))));
      }
      ++index;
    }
    ArrayRequire(index > atom_offsets[atom], ArrayErrorCode::kLayout);
  }
  ArrayRequire(index == shells.size(), ArrayErrorCode::kLayout);
  for (auto r = 0UZ; r < ao_loc.size(); ++r) {
    ArrayRequire(ao_loc[r].back() == counts.nao[r], ArrayErrorCode::kLayout);
  }
  atom_offsets[centers.size()] = index;
}

template <class Bases>
constexpr void FillBasisLayout(std::span<const CenterBasis> centers,
                               const Bases& bases,
                               std::span<BasisShellInstance> shells,
                               std::span<std::size_t> atom_offsets,
                               std::array<std::span<std::size_t>, 3> ao_loc) {
  FillBasisLayout(centers, bases, shells, atom_offsets, ao_loc,
                  CountBasisLayout(centers, bases));
}

template <std::size_t centers, std::size_t shells>
struct StaticBasisLayout {
  std::array<BasisShellInstance, shells> instances{};
  std::array<std::size_t, centers + 1> atom_shell_offsets{};
  std::array<std::array<std::size_t, shells + 1>, 3> ao_loc{};
  BasisLayoutCounts counts;
  std::array<BasisDigest, centers> center_basis_values{};
  constexpr BasisLayoutView View() const& {
    return {instances,
            atom_shell_offsets,
            {ao_loc[0], ao_loc[1], ao_loc[2]},
            counts,
            center_basis_values};
  }
  BasisLayoutView View() const&& = delete;
};

template <std::size_t shells, std::size_t centers, std::size_t bases>
constexpr auto MakeStaticBasisLayout(
    const std::array<CenterBasis, centers>& atoms,
    const std::array<BasisManifest, bases>& manifests) {
  StaticBasisLayout<centers, shells> result;
  result.counts = CountBasisLayout(atoms, manifests);
  for (std::size_t i = 0; i < centers; ++i) {
    result.center_basis_values[i] =
        atoms[i].HasBasis() ? manifests[atoms[i].basis_slot].identity.value_hash
                            : BasisDigest{};
  }
  FillBasisLayout(atoms, manifests, result.instances, result.atom_shell_offsets,
                  {result.ao_loc[0], result.ao_loc[1], result.ao_loc[2]},
                  result.counts);
  return result;
}

struct NwchemOptions {
  // Headerless text requires both explicit choices. Otherwise the header wins.
  std::optional<NwchemDialect> dialect;
  std::optional<AoRepresentation> headerless_representation;
};

// Fixed diagnostics own their context; no diagnostic string allocation.
// The C++ exception runtime may allocate on a failing path.
class BasisError final : public std::exception {
 public:
  BasisError(std::string_view file, std::size_t line, std::uint32_t element,
             std::size_t shell, const char* reason) noexcept;
  BasisError(std::string_view file, std::size_t line, std::uint32_t element,
             std::size_t shell, std::string_view reason) noexcept;
  const char* what() const noexcept override;

 private:
  std::array<char, 512> message_{};
};

struct BasisCounts {
  std::size_t shells = 0, exponents = 0, coefficients = 0;
  AoRepresentation representation = AoRepresentation::kSpherical;
  constexpr std::size_t Bytes() const {
    return ArraySizeAdd(
        ArrayMultiply(shells, sizeof(RadialShell)),
        ArrayMultiply(ArraySizeAdd(exponents, coefficients), sizeof(double)));
  }
};

// Validates the complete input without allocation; count and fill share parser.
BasisCounts InspectNwchem(std::string_view text, std::string_view file,
                          NwchemOptions options = {});

class BasisData {
 public:
  BasisData(const BasisData&) = delete;
  BasisData& operator=(const BasisData&) = delete;
  BasisData(BasisData&&) noexcept = default;
  BasisData& operator=(BasisData&&) noexcept = default;
  ~BasisData() = default;
  BasisView View() const& {
    return {shells_.Span(), exponents_.Span(), coefficients_.Span(), identity_,
            representation_};
  }
  BasisView View() const&& = delete;

  static MemoryResult<BasisData> ParseNwchem(std::string_view text,
                                             std::string_view file,
                                             Allocator allocator,
                                             NwchemOptions options = {});
  static MemoryResult<BasisData> ParseSizedNwchem(std::string_view text,
                                                  std::string_view file,
                                                  Allocator allocator,
                                                  BasisCounts expected,
                                                  NwchemOptions options = {});
  static MemoryResult<BasisData> Uncontract(BasisView source,
                                            Allocator allocator);
  static MemoryResult<BasisData> Clone(BasisView source, Allocator allocator);

 private:
  friend struct AutoAuxPlan;
  BasisData(Buffer<RadialShell> shells, Buffer<double> exponents,
            Buffer<double> coefficients, AoRepresentation representation)
      : shells_(std::move(shells)),
        exponents_(std::move(exponents)),
        coefficients_(std::move(coefficients)),
        representation_(representation) {}
  static MemoryResult<BasisData> Allocate(BasisCounts counts,
                                          Allocator allocator);
  void Identify(BasisDigest source_hash, BasisTransform transform);
  Buffer<RadialShell> shells_;
  Buffer<double> exponents_, coefficients_;
  BasisIdentity identity_;
  AoRepresentation representation_;
};

// Validate externally assembled/embedded data before binding numerical plans.
void ValidateBasis(BasisView basis);
BasisIdentity IdentifyBasis(BasisView basis);

// SHA-256 with fixed storage. Fields are fed explicitly, never object bytes.
inline void BasisHash::Byte(std::uint8_t value) {
  block_[used_++] = value;
  ++bytes_;
  if (used_ == block_.size()) {
    Compress();
    used_ = 0;
  }
}

inline void BasisHash::Text(std::string_view text) {
  for (unsigned char value : text) {
    Byte(value);
  }
}

inline void BasisHash::Word(std::uint64_t word) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    Byte(static_cast<std::uint8_t>(word >> shift));
  }
}

inline BasisDigest BasisHash::Finish() {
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

inline void BasisHash::Compress() {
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

inline BasisDigest BasisSourceHash(std::string_view bytes) {
  BasisHash hash;
  hash.Text(bytes);
  return hash.Finish();
}

inline MemoryResult<Buffer<char>> ReadBasisText(const char* path,
                                                Allocator allocator,
                                                std::size_t max_bytes) {
  ArrayRequire(path != nullptr && max_bytes <= kMaxAllocation,
               ArrayErrorCode::kBounds);
  std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
      std::fopen(path, "rb"), std::fclose);
  if (!file) {
    throw BasisError(path, 0, 0, 0, "cannot open file");
  }
  if (std::fseek(file.get(), 0, SEEK_END) != 0) {
    throw BasisError(path, 0, 0, 0, "basis input must be seekable");
  }
  const auto end = std::ftell(file.get());
  if (end < 0 || std::fseek(file.get(), 0, SEEK_SET) != 0) {
    throw BasisError(path, 0, 0, 0, "cannot determine basis file size");
  }
  const auto bytes = as<std::size_t>(end);
  if (bytes > max_bytes) {
    throw BasisError(path, 0, 0, 0, "basis text exceeds input budget");
  }
  auto result = Buffer<char>::CreateForOverwrite(allocator, bytes);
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

inline BasisError::BasisError(std::string_view file, std::size_t line,
                              std::uint32_t element, std::size_t shell,
                              const char* reason) noexcept
    : BasisError(file, line, element, shell, std::string_view(reason)) {}
inline BasisError::BasisError(std::string_view file, std::size_t line,
                              std::uint32_t element, std::size_t shell,
                              std::string_view reason) noexcept {
  std::size_t used = 0;
  const auto append = [&](std::string_view text) {
    const auto count = std::min(text.size(), message_.size() - 1 - used);
    if (count != 0) {
      std::ranges::copy(text.substr(0, count), message_.data() + used);
    }
    used += count;
  };
  const auto number = [&](auto value) {
    std::array<char, 32> digits{};
    const auto result =
        std::to_chars(digits.data(), digits.data() + digits.size(), value);
    append({digits.data(), as<std::size_t>(result.ptr - digits.data())});
  };
  append(file.substr(0, 240));
  append(file.size() > 240 ? "...:" : ":");
  number(line);
  append(": element=");
  number(element);
  append(" shell=");
  number(shell);
  append(": ");
  append(reason.substr(0, 512));
  message_[used] = '\0';
}
inline const char* BasisError::what() const noexcept {
  return message_.data();
}

inline char BasisUpper(char value) {
  return value >= 'a' && value <= 'z' ? as<char>(value - 'a' + 'A') : value;
}
inline bool BasisEqualWord(std::string_view a, std::string_view b) {
  return a.size() == b.size() &&
         std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
           return BasisUpper(x) == BasisUpper(y);
         });
}
inline bool BasisSpace(char value) {
  return value == ' ' || value == '\t' || value == '\r';
}
inline std::string_view BasisToken(std::string_view& line) {
  while (!line.empty() && BasisSpace(line.front())) {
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
      const auto first = BasisToken(words);
      if (BasisEqualWord(first, "BASIS")) {
        Require(!block, "nested BASIS block or conflicting headerless options");
        Header(words, had_header);
        had_header = true;
        block = true;
        Next();
      } else if (BasisEqualWord(first, "END")) {
        Require(block && BasisToken(words).empty(),
                "unexpected END or trailing token");
        block = false;
        Next();
      } else {
        Require(block, "expected BASIS header");
        element_ = ElementNumber(first);
        Require(element_ != 0, "unsupported directive or unknown element");
        const auto angular = BasisToken(words);
        Require(BasisToken(words).empty(), "extra shell header token");
        bool sp = BasisEqualWord(angular, "SP") ||
                  (options_.dialect == NwchemDialect::kLegacySp &&
                   BasisEqualWord(angular, "L"));
        constexpr std::string_view letters = "SPDFGHIKLMNOQRTUVWXYZABCE";
        const auto l = angular.size() == 1
                           ? letters.find(BasisUpper(angular[0]))
                           : letters.npos;
        Require(sp || l != letters.npos, "unsupported angular momentum label");
        Shell(sp, sp ? 0 : as<std::uint32_t>(l));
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
      while (!raw.empty() && BasisSpace(raw.front())) {
        raw.remove_prefix(1);
      }
      while (!raw.empty() && BasisSpace(raw.back())) {
        raw.remove_suffix(1);
      }
      if (!raw.empty()) {
        line_ = raw;
        return;
      }
    }
  }
  void Header(std::string_view words, bool previous) {
    while (!words.empty() && BasisSpace(words.front())) {
      words.remove_prefix(1);
    }
    if (words.starts_with('"')) {
      words.remove_prefix(1);
      const auto end = words.find('"');
      Require(end != words.npos, "unterminated BASIS name");
      words.remove_prefix(end + 1);
    }
    std::optional<AoRepresentation> representation;
    for (auto word = BasisToken(words); !word.empty();
         word = BasisToken(words)) {
      if (BasisEqualWord(word, "SPHERICAL") ||
          BasisEqualWord(word, "CARTESIAN")) {
        Require(!representation, "duplicate angular representation");
        representation = BasisEqualWord(word, "SPHERICAL")
                             ? AoRepresentation::kSpherical
                             : AoRepresentation::kCartesian;
      } else {
        Require(
            BasisEqualWord(word, "PRINT") || BasisEqualWord(word, "NOPRINT"),
            "unsupported BASIS option");
      }
    }
    if (!representation) {
      throw BasisError(file_, line_number_, element_, counts_.shells,
                       "BASIS requires explicit SPHERICAL or CARTESIAN");
    }
    Require(!previous || counts_.representation == *representation,
            "mixed angular representations");
    counts_.representation = *representation;
  }
  double Number(std::string_view token) const {
    // Bounded lexical scratch; oversized numeric tokens are rejected
    // explicitly.
    std::array<char, 128> buffer;
    Require(!token.empty() && token.size() <= buffer.size(),
            "invalid or oversized numeric token");
    if (token.find_first_of("dD") != std::string_view::npos) {
      std::transform(token.begin(), token.end(), buffer.begin(),
                     [](char c) { return c == 'd' || c == 'D' ? 'e' : c; });
      token = {buffer.data(), token.size()};
    }
    const char* begin = token.data();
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
    std::size_t nprim = 0;
    while (!line_.empty() && Numeric(line_)) {
      ++nprim;
      Next();
    }
    auto words = rows_start.line_;
    (void)BasisToken(words);
    std::size_t columns = 0;
    while (!BasisToken(words).empty()) {
      ++columns;
    }
    Require(nprim && columns && (!sp || columns == 2),
            "empty shell or SP without exactly two coefficient columns");
    const auto branches = sp ? 2UZ : 1UZ;
    const auto coeff_count = ArrayMultiply(nprim, columns);
    const auto shell_end = ArraySizeAdd(counts_.shells, branches);
    const auto exp_end =
        ArraySizeAdd(counts_.exponents, ArrayMultiply(nprim, branches));
    const auto coeff_end = ArraySizeAdd(counts_.coefficients, coeff_count);
    const bool write = !shells_.empty();
    if (write) {
      Require(shell_end <= shells_.size() && exp_end <= exponents_.size() &&
                  coeff_end <= coefficients_.size(),
              "shell exceeds planned capacity");
    }
    // Validate nonzero columns in bounded batches, with no column-count cap.
    // Almost all BSE shells fit a single pass, including general contractions.
    for (std::size_t first = 0; first < columns; first += 64) {
      auto rows = rows_start;
      std::uint64_t nonzero = 0;
      const auto width = std::min(columns - first, 64UZ);
      for (std::size_t p = 0; p < nprim; ++p) {
        auto row = rows.line_;
        const auto exponent = rows.Number(BasisToken(row));
        rows.Require(exponent > 0, "exponent must be positive");
        if (write && !first) {
          for (auto b = 0UZ; b < branches; ++b) {
            exponents_[counts_.exponents + b * nprim + p] = exponent;
          }
        }
        for (auto c = 0UZ; c < first; ++c) {
          (void)BasisToken(row);
        }
        for (auto c = 0UZ; c < width; ++c) {
          const auto value = rows.Number(BasisToken(row));
          if (value != 0) {
            nonzero |= std::uint64_t{1} << c;
          }
          if (write) {
            coefficients_[counts_.coefficients + (first + c) * nprim + p] =
                value;
          }
        }
        rows.Require(first + width < columns || BasisToken(row).empty(),
                     "inconsistent coefficient columns");
        if (p + 1 < nprim) {
          rows.Next();
        }
      }
      Require(std::popcount(nonzero) == as<int>(width), "all-zero contraction");
    }
    if (write) {
      for (auto b = 0UZ; b < branches; ++b) {
        shells_[counts_.shells + b] = {element_,
                                       l + as<std::uint32_t>(b),
                                       nprim,
                                       sp ? 1UZ : columns,
                                       counts_.exponents + b * nprim,
                                       counts_.coefficients + b * nprim};
      }
    }
    counts_.shells = shell_end;
    counts_.exponents = exp_end;
    counts_.coefficients = coeff_end;
  }
  std::string_view rest_, file_, line_;
  NwchemOptions options_;
  std::span<RadialShell> shells_;
  std::span<double> exponents_, coefficients_;
  BasisCounts counts_;
  std::size_t line_number_ = 0;
  std::uint32_t element_ = 0;
};

inline BasisCounts InspectNwchem(std::string_view text, std::string_view file,
                                 NwchemOptions options) {
  return NwchemParser(text, file, options).Run();
}

inline MemoryResult<BasisData> BasisData::Allocate(BasisCounts counts,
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

inline MemoryResult<BasisData> BasisData::ParseNwchem(std::string_view text,
                                                      std::string_view file,
                                                      Allocator allocator,
                                                      NwchemOptions options) {
  return ParseSizedNwchem(text, file, allocator,
                          InspectNwchem(text, file, options), options);
}

inline MemoryResult<BasisData> BasisData::ParseSizedNwchem(
    std::string_view text, std::string_view file, Allocator allocator,
    BasisCounts expected, NwchemOptions options) {
  auto result = Allocate(expected, allocator);
  if (!result) {
    return result;
  }
  auto& basis = result.Value();
  const auto actual =
      NwchemParser(text, file, options, basis.shells_.Span(),
                   basis.exponents_.Span(), basis.coefficients_.Span())
          .Run();
  if (actual.shells != expected.shells ||
      actual.exponents != expected.exponents ||
      actual.coefficients != expected.coefficients ||
      actual.representation != expected.representation) {
    throw BasisError(file, 0, 0, 0, "basis dimensions differ from plan");
  }
  basis.Identify(BasisSourceHash(text), BasisTransform::kPreserve);
  return result;
}

inline void ValidateBasis(BasisView basis) {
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

inline BasisIdentity IdentifyBasis(BasisView basis) {
  ValidateBasis(basis);
  BasisHash layout, values;
  layout.Text(kAoConvention);
  layout.Word(basis.shells.size());
  layout.Word(as<std::uint64_t>(basis.representation));
  values.Text("autoqc-basis-binary64-v1");
  values.Text(kAoConvention);
  values.Word(as<std::uint64_t>(basis.identity.transform));
  for (const auto& shell : basis.shells) {
    for (const auto field :
         {as<std::size_t>(shell.element), as<std::size_t>(shell.l), shell.nprim,
          shell.nctr}) {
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

inline void BasisData::Identify(BasisDigest source_hash,
                                BasisTransform transform) {
  auto basis = View();
  basis.identity.source_hash = source_hash;
  basis.identity.transform = transform;
  identity_ = IdentifyBasis(basis);
}

// Exact stable deduplication within element/l; rows unused by every contraction
// disappear.
inline bool RetainPrimitive(BasisView source, std::size_t shell_index,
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

inline MemoryResult<BasisData> BasisData::Clone(BasisView source,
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

inline MemoryResult<BasisData> BasisData::Uncontract(BasisView source,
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
#endif  // AUTOQC_BASIS_HPP
