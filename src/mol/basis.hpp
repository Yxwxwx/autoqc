#ifndef AUTOQC_BASIS_HPP
#define AUTOQC_BASIS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "utils/allocator.hpp"  // IWYU pragma: export

namespace autoqc {

constexpr std::uint32_t ElementNumber(std::string_view symbol) {
  constexpr std::string_view kSymbols =
      "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
      "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb "
      "Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re "
      "Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es "
      "Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og";
  auto remaining = kSymbols;
  for (std::uint32_t z = 1; !remaining.empty(); ++z) {
    const auto end = remaining.find(' ');
    const auto token = remaining.substr(0, end);
    bool equal = token.size() == symbol.size();
    const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
    for (std::size_t i = 0; equal && i < token.size(); ++i) {
      equal = lower(token[i]) == lower(symbol[i]);
    }
    if (equal) {
      return z;
    }
    if (end == std::string_view::npos) {
      break;
    }
    remaining.remove_prefix(end + 1);
  }
  return 0;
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

// All spans borrow immutable storage from a BasisData or embedded payload.
struct BasisView {
  std::span<const RadialShell> shells;
  std::span<const double> exponents, coefficients;
  BasisIdentity identity;
  AoRepresentation representation = AoRepresentation::kSpherical;
};

// Generated headers carry topology and identity; numerical arrays live in one
// TU.
struct BasisManifest {
  std::span<const RadialShell> shells;
  BasisIdentity identity;
  AoRepresentation representation = AoRepresentation::kSpherical;
};
struct CenterBasis {
  std::uint32_t element;
  std::size_t basis_slot;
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
};

constexpr void CountBasisShell(BasisLayoutCounts& count,
                               const RadialShell& shell) {
  ArrayRequire(shell.l <= 24 && shell.nprim > 0 && shell.nctr > 0,
               ArrayErrorCode::kLayout);
  count.shells = ArraySizeAdd(count.shells, 1);
  for (std::size_t r = 0; r < count.nao.size(); ++r) {
    count.nao[r] = ArraySizeAdd(
        count.nao[r],
        ArrayMultiply(shell.nctr,
                      AngularSize(shell.l, static_cast<AoRepresentation>(r))));
  }
  count.max_l = std::max(count.max_l, static_cast<std::size_t>(shell.l));
  count.max_nprim = std::max(count.max_nprim, shell.nprim);
  count.max_nctr = std::max(count.max_nctr, shell.nctr);
}

template <class Bases>
constexpr BasisLayoutCounts CountBasisLayout(
    std::span<const CenterBasis> centers, const Bases& bases) {
  BasisLayoutCounts count;
  for (const auto& center : centers) {
    ArrayRequire(center.element > 0 && center.element <= 118 &&
                     center.basis_slot < bases.size(),
                 ArrayErrorCode::kBounds);
    bool found = false;
    for (const auto& shell : bases[center.basis_slot].shells) {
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
                               std::array<std::span<std::size_t>, 3> ao_loc) {
  const auto count = CountBasisLayout(centers, bases);
  ArrayRequire(shells.size() == count.shells &&
               atom_offsets.size() == ArraySizeAdd(centers.size(), 1));
  for (auto offsets : ao_loc) {
    ArrayRequire(offsets.size() == ArraySizeAdd(count.shells, 1));
    offsets[0] = 0;
  }
  std::size_t index = 0;
  for (std::size_t atom = 0; atom < centers.size(); ++atom) {
    atom_offsets[atom] = index;
    const auto& center = centers[atom];
    const auto radial = bases[center.basis_slot].shells;
    for (std::size_t s = 0; s < radial.size(); ++s) {
      const auto& shell = radial[s];
      if (shell.element != center.element) {
        continue;
      }
      shells[index] = {atom, center.basis_slot, s};
      for (std::size_t r = 0; r < ao_loc.size(); ++r) {
        ao_loc[r][index + 1] = ArraySizeAdd(
            ao_loc[r][index],
            ArrayMultiply(
                shell.nctr,
                AngularSize(shell.l, static_cast<AoRepresentation>(r))));
      }
      ++index;
    }
  }
  atom_offsets[centers.size()] = index;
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
        manifests[atoms[i].basis_slot].identity.value_hash;
  }
  FillBasisLayout(atoms, manifests, result.instances, result.atom_shell_offsets,
                  {result.ao_loc[0], result.ao_loc[1], result.ao_loc[2]});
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
  std::size_t Bytes() const {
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
  static MemoryResult<BasisData> Uncontract(BasisView source,
                                            Allocator allocator);
  static MemoryResult<BasisData> Clone(BasisView source, Allocator allocator);

 private:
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

}  // namespace autoqc
#endif
