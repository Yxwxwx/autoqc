#ifndef AUTOQC_UTILS_DOUBLE_GROUP_HPP
#define AUTOQC_UTILS_DOUBLE_GROUP_HPP

#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "utils/point_group.hpp"

namespace autoqc {

enum class IrrepReality : std::uint8_t { kReal, kComplex, kQuaternionic };
struct IrrepChannels {
  std::array<IrrepFusionChannel, 4> channels{};
  std::size_t count = 0;
  constexpr auto begin() const {
    return channels.begin();
  }
  constexpr auto end() const {
    return channels.begin() + count;
  }
  constexpr std::size_t size() const {
    return count;
  }
  constexpr const IrrepFusionChannel& operator[](std::size_t i) const {
    if (i >= count) {
      throw std::out_of_range("Irrep channel");
    }
    return channels[i];
  }
};

// Fixed Cartesian lifts U(R_pi)=-i sigma, with inversion an independent scalar.
// Elements are ordinary quotient labels followed by their barred partners.
// Boson irrep labels match PointGroupTable; fermion labels follow them.
// This is finite-group algebra, not a molecular or antiunitary certificate.
template <PointGroup group>
class DoublePointGroupTable {
  using Base = PointGroupTable<group>;
  using C = std::complex<double>;
  using Matrix = std::array<C, 4>;
  static constexpr bool kQuaternion = group == PointGroup::kC2v ||
                                      group == PointGroup::kD2 ||
                                      group == PointGroup::kD2h;
  static constexpr bool kCyclic = group == PointGroup::kC2 ||
                                  group == PointGroup::kCs ||
                                  group == PointGroup::kC2h;

 public:
  static constexpr bool kDoubleGroup = true;
  static constexpr std::size_t kBaseOrder = Base::kOrder;
  static constexpr std::size_t kOrder = 2 * kBaseOrder;
  static constexpr std::size_t kIrrepCount =
      kQuaternion ? kBaseOrder + (group == PointGroup::kD2h ? 2 : 1)
                  : 2 * kBaseOrder;
  static constexpr std::uint16_t kIdentity = 0, kCentral = kBaseOrder;
  // Includes axes, lift section, fermion row/parity ordering and CG gauge.
  static constexpr std::uint64_t kConvention =
      0x4151434447000100ULL + static_cast<unsigned>(group);
  static constexpr auto Generators() {
    std::array<std::uint16_t, Base::kRank + 1> generators{};
    for (std::size_t i = 0; i < Base::kRank; ++i) {
      generators[i] = std::uint16_t{1} << i;
    }
    generators.back() = kCentral;
    return generators;
  }
  static constexpr unsigned CoordinateMask(std::uint16_t element) {
    CheckElement(element);
    return Base::CoordinateMask(element % kBaseOrder);
  }
  static constexpr std::uint16_t Multiply(std::uint16_t a, std::uint16_t b) {
    CheckElement(a);
    CheckElement(b);
    const auto quotient = (a ^ b) % kBaseOrder;
    const auto actual = QuaternionProduct(Lift(a), Lift(b));
    const auto section = Lift(quotient);
    return quotient + ((actual ^ section) & 4 ? kBaseOrder : 0);
  }
  static constexpr std::uint16_t Inverse(std::uint16_t element) {
    CheckElement(element);
    return Multiply(element, element) == kIdentity
               ? element
               : static_cast<std::uint16_t>(element ^ kCentral);
  }
  static constexpr unsigned Dimension(std::uint16_t irrep) {
    CheckIrrep(irrep);
    return kQuaternion && irrep >= kBaseOrder ? 2 : 1;
  }
  static constexpr int CentralSign(std::uint16_t irrep) {
    CheckIrrep(irrep);
    return irrep < kBaseOrder ? 1 : -1;
  }
  static constexpr std::uint16_t Dual(std::uint16_t irrep) {
    CheckIrrep(irrep);
    return kCyclic && irrep >= kBaseOrder ? irrep ^ 1 : irrep;
  }
  static constexpr IrrepReality Reality(std::uint16_t irrep) {
    CheckIrrep(irrep);
    if (irrep < kBaseOrder) {
      return IrrepReality::kReal;
    }
    return kQuaternion
               ? IrrepReality::kQuaternionic
               : (kCyclic ? IrrepReality::kComplex : IrrepReality::kReal);
  }
  // Row-major Dimension(irrep)^2 values occupy the start of the fixed array.
  static constexpr Matrix Representation(std::uint16_t irrep,
                                         std::uint16_t element) {
    CheckIrrep(irrep);
    CheckElement(element);
    if (irrep < kBaseOrder) {
      return {C(Base::Character(irrep, element % kBaseOrder)), C{}, C{}, C{}};
    }
    const auto fermion = irrep - kBaseOrder;
    const auto spin = Spin(Lift(element));
    const bool odd = (std::popcount(CoordinateMask(element)) & 1) != 0;
    if constexpr (kQuaternion) {
      auto result = spin;
      if (odd && fermion) {
        for (auto& value : result) {
          value = Scale(value, -1.);
        }
      }
      return result;
    } else {
      const auto row = kCyclic ? fermion % 2 : 0;
      const auto parity = kCyclic ? fermion / 2 : fermion;
      const C value = Scale(spin[3 * row], odd && parity ? -1. : 1.);
      return {value, C{}, C{}, C{}};
    }
  }
  static constexpr C Character(std::uint16_t irrep, std::uint16_t element) {
    const auto matrix = Representation(irrep, element);
    return Add(matrix[0], Dimension(irrep) == 2 ? matrix[3] : C{});
  }
  static constexpr IrrepChannels Fuse(std::uint16_t a, std::uint16_t b) {
    CheckIrrep(a);
    CheckIrrep(b);
    IrrepChannels result;
    for (std::uint16_t c = 0; c < kIrrepCount; ++c) {
      C sum{};
      for (std::uint16_t g = 0; g < kOrder; ++g) {
        const auto x = Character(c, g);
        sum = Add(sum, Product(Product(Character(a, g), Character(b, g)),
                               C(x.real(), -x.imag())));
      }
      Append(result, c, Scale(sum, 1. / static_cast<double>(kOrder)));
    }
    return result;
  }
  // Multiplicity is explicit even though these binary groups are multiplicity
  // free. Gauge: +1 for 1D products, first intertwining quaternion for 1D x 2D,
  // and ordered singlet/phi+/phi-/psi+ Bell vectors for 2D x 2D.
  static constexpr C ClebschGordan(std::uint16_t a, std::uint16_t b,
                                   std::uint16_t c, unsigned row_a = 0,
                                   unsigned row_b = 0, unsigned row_c = 0,
                                   unsigned multiplicity = 0) {
    const auto da = Dimension(a), db = Dimension(b), dc = Dimension(c);
    if (row_a >= da || row_b >= db || row_c >= dc || multiplicity != 0) {
      throw std::out_of_range("Double-group CG row/channel");
    }
    bool allowed = false;
    for (const auto channel : Fuse(a, b)) {
      allowed |= channel.irrep == c;
    }
    if (!allowed) {
      return {};
    }
    if (da == 1 && db == 1) {
      return 1.;
    }
    if (dc == 2) {
      for (unsigned q = 0; q < 4; ++q) {
        const auto candidate = Spin(q);
        bool valid = true;
        for (std::uint16_t g = 0; g < kOrder; ++g) {
          auto product = Representation(da == 2 ? a : b, g);
          for (auto& value : product) {
            value = Product(value, Character(da == 1 ? a : b, g));
          }
          valid &= Product(product, candidate) ==
                   Product(candidate, Representation(c, g));
        }
        if (valid) {
          return candidate[(row_a * db + row_b) * 2 + row_c];
        }
      }
    } else {
      constexpr double s = .707106781186547524400844362104849;
      constexpr std::array<std::array<double, 4>, 4> vectors{
          {{0, s, -s, 0}, {s, 0, 0, s}, {s, 0, 0, -s}, {0, s, s, 0}}};
      for (const auto& candidate : vectors) {
        bool valid = true;
        for (std::uint16_t g = 0; g < kOrder; ++g) {
          const auto x = Representation(a, g), y = Representation(b, g);
          for (unsigned r = 0; r < 4; ++r) {
            C value{};
            for (unsigned t = 0; t < 4; ++t) {
              value = Add(value, Scale(Product(x[(r / 2) * 2 + t / 2],
                                               y[(r % 2) * 2 + t % 2]),
                                       candidate[t]));
            }
            valid &= value == Scale(Character(c, g), candidate[r]);
          }
        }
        if (valid) {
          return candidate[row_a * 2 + row_b];
        }
      }
    }
    throw std::logic_error("Missing double-group intertwiner");
  }

 private:
  // Clang/libstdc++13 complex arithmetic is not constant-evaluable; keep the
  // public scalar type and use Cartesian arithmetic for these finite tables.
  static constexpr C Add(C a, C b) {
    return {a.real() + b.real(), a.imag() + b.imag()};
  }
  static constexpr C Scale(C a, double b) {
    return {a.real() * b, a.imag() * b};
  }
  static constexpr C Product(C a, C b) {
    return {a.real() * b.real() - a.imag() * b.imag(),
            a.real() * b.imag() + a.imag() * b.real()};
  }
  static constexpr void CheckElement(std::uint16_t element) {
    if (element >= kOrder) {
      throw std::out_of_range("Double-group element");
    }
  }
  static constexpr void CheckIrrep(std::uint16_t irrep) {
    if (irrep >= kIrrepCount) {
      throw std::out_of_range("Double-group irrep");
    }
  }
  // Units 1,i,j,k with a separate sign bit; no floating-point group arithmetic.
  static constexpr unsigned QuaternionProduct(unsigned a, unsigned b) {
    const auto x = a & 3, y = b & 3;
    const bool negative =
        x && y &&
        (x == y ||
         ((x != 1 || y != 2) && (x != 2 || y != 3) && (x != 3 || y != 1)));
    return (x ^ y) | ((a ^ b ^ (negative ? 4U : 0U)) & 4);
  }
  static constexpr unsigned Lift(std::uint16_t element) {
    const auto mask = Base::CoordinateMask(element % kBaseOrder);
    const auto proper = mask ^ ((std::popcount(mask) & 1) ? 7U : 0U);
    const auto axis =
        proper == 6 ? 1U : (proper == 5 ? 2U : (proper == 3 ? 3U : 0U));
    return axis | (element >= kBaseOrder ? 4U : 0U);
  }
  static constexpr Matrix Spin(unsigned q) {
    const C i{0, 1};
    Matrix result{};
    switch (q & 3) {
      case 0:
        result = {1., 0., 0., 1.};
        break;
      case 1:
        result = {0., Scale(i, -1.), Scale(i, -1.), 0.};
        break;
      case 2:
        result = {0., -1., 1., 0.};
        break;
      default:
        result = {Scale(i, -1.), 0., 0., i};
        break;
    }
    if (q & 4) {
      for (auto& value : result) {
        value = Scale(value, -1.);
      }
    }
    return result;
  }
  static constexpr Matrix Product(const Matrix& a, const Matrix& b) {
    Matrix result{};
    for (unsigned i = 0; i < 2; ++i) {
      for (unsigned j = 0; j < 2; ++j) {
        for (unsigned k = 0; k < 2; ++k) {
          result[2 * i + j] =
              Add(result[2 * i + j], Product(a[2 * i + k], b[2 * k + j]));
        }
      }
    }
    return result;
  }
  static constexpr void Append(IrrepChannels& result, std::uint16_t irrep,
                               C n) {
    if (n.imag() != 0 || n.real() < 0 || n.real() > 2 ||
        n.real() != static_cast<unsigned>(n.real())) {
      throw std::logic_error("Nonintegral double-group multiplicity");
    }
    if (n.real() != 0) {
      if (result.count == result.channels.size()) {
        throw std::logic_error("Double-group channel capacity");
      }
      result.channels[result.count++] = {irrep,
                                         static_cast<std::uint16_t>(n.real())};
    }
  }
  template <PointGroup parent, PointGroup subgroup>
  friend constexpr IrrepChannels RestrictDoublePointGroupIrrep(std::uint16_t);
};

template <PointGroup parent, PointGroup subgroup>
constexpr IrrepChannels RestrictDoublePointGroupIrrep(std::uint16_t irrep) {
  using Parent = DoublePointGroupTable<parent>;
  using Sub = DoublePointGroupTable<subgroup>;
  (void)Parent::Dimension(irrep);
  std::array<std::uint16_t, Sub::kOrder> embedding{};
  for (std::uint16_t g = 0; g < Sub::kOrder; ++g) {
    bool found = false;
    for (std::uint16_t h = 0; h < Parent::kBaseOrder; ++h) {
      if (Parent::CoordinateMask(h) == Sub::CoordinateMask(g)) {
        embedding[g] = h + (g >= Sub::kBaseOrder ? Parent::kCentral : 0);
        found = true;
        break;
      }
    }
    if (!found) {
      throw std::invalid_argument("Double group is not a subgroup");
    }
  }
  IrrepChannels result;
  for (std::uint16_t c = 0; c < Sub::kIrrepCount; ++c) {
    std::complex<double> sum{};
    for (std::uint16_t g = 0; g < Sub::kOrder; ++g) {
      const auto chi = Sub::Character(c, g);
      sum = Parent::Add(sum,
                        Parent::Product(Parent::Character(irrep, embedding[g]),
                                        {chi.real(), -chi.imag()}));
    }
    Parent::Append(result, c, Parent::Scale(sum, 1. / double(Sub::kOrder)));
  }
  return result;
}

}  // namespace autoqc
#endif  // AUTOQC_UTILS_DOUBLE_GROUP_HPP
