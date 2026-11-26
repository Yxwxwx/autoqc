#ifndef AUTOQC_WICK_SCALAR_HPP
#define AUTOQC_WICK_SCALAR_HPP

#include <cstdint>
#include <limits>
#include <numeric>

#include "utils/allocator.hpp"

namespace autoqc {

// Build-time coefficients only. Every intermediate is checked; exceeding the
// integer backend's range is an error, never a floating-point approximation.
class WickRational {
 public:
  constexpr WickRational() = default;
  explicit constexpr WickRational(std::int64_t numerator,
                                  std::int64_t denominator = 1) {
    Assign(Magnitude(numerator), Magnitude(denominator),
           (numerator < 0) != (denominator < 0));
  }
  constexpr std::int64_t Numerator() const {
    return numerator_;
  }
  constexpr std::int64_t Denominator() const {
    return denominator_;
  }
  constexpr bool operator==(const WickRational&) const = default;

  constexpr WickRational operator-() const {
    return FromMagnitude(Magnitude(numerator_), denominator_, numerator_ >= 0);
  }
  constexpr WickRational operator+(WickRational rhs) const {
    return Add(rhs, false);
  }
  constexpr WickRational operator-(WickRational rhs) const {
    return Add(rhs, true);
  }
  constexpr WickRational operator*(WickRational rhs) const {
    const auto a = Magnitude(numerator_), b = Magnitude(rhs.numerator_);
    const auto c = static_cast<std::uint64_t>(denominator_);
    const auto d = static_cast<std::uint64_t>(rhs.denominator_);
    const auto g = std::gcd(a, d), h = std::gcd(b, c);
    return FromMagnitude(Product(a / g, b / h), Product(c / h, d / g),
                         (numerator_ < 0) != (rhs.numerator_ < 0));
  }
  constexpr WickRational operator/(WickRational rhs) const {
    ArrayRequire(rhs.numerator_ != 0, ArrayErrorCode::kNumeric);
    const auto a = Magnitude(numerator_), b = Magnitude(rhs.numerator_);
    const auto c = static_cast<std::uint64_t>(denominator_);
    const auto d = static_cast<std::uint64_t>(rhs.denominator_);
    const auto g = std::gcd(a, b), h = std::gcd(c, d);
    return FromMagnitude(Product(a / g, d / h), Product(c / h, b / g),
                         (numerator_ < 0) != (rhs.numerator_ < 0));
  }

 private:
  static constexpr std::uint64_t Magnitude(std::int64_t value) {
    return value < 0 ? std::uint64_t{0} - static_cast<std::uint64_t>(value)
                     : static_cast<std::uint64_t>(value);
  }
  static constexpr std::uint64_t Product(std::uint64_t a, std::uint64_t b) {
    ArrayRequire(b == 0 || a <= std::numeric_limits<std::uint64_t>::max() / b,
                 ArrayErrorCode::kOverflow);
    return a * b;
  }
  static constexpr WickRational FromMagnitude(std::uint64_t numerator,
                                              std::uint64_t denominator,
                                              bool negative) {
    WickRational result;
    result.Assign(numerator, denominator, negative);
    return result;
  }
  constexpr void Assign(std::uint64_t numerator, std::uint64_t denominator,
                        bool negative) {
    ArrayRequire(denominator != 0, ArrayErrorCode::kNumeric);
    const auto divisor = std::gcd(numerator, denominator);
    numerator /= divisor;
    denominator /= divisor;
    constexpr auto limit =
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    ArrayRequire(denominator <= limit && numerator <= limit + negative,
                 ArrayErrorCode::kOverflow);
    denominator_ = static_cast<std::int64_t>(denominator);
    numerator_ = numerator > limit
                     ? std::numeric_limits<std::int64_t>::min()
                     : (negative ? -static_cast<std::int64_t>(numerator)
                                 : static_cast<std::int64_t>(numerator));
  }
  constexpr WickRational Add(WickRational rhs, bool subtract) const {
    const auto c = static_cast<std::uint64_t>(denominator_);
    const auto d = static_cast<std::uint64_t>(rhs.denominator_);
    const auto divisor = std::gcd(c, d);
    const auto a = Product(Magnitude(numerator_), d / divisor);
    const auto b = Product(Magnitude(rhs.numerator_), c / divisor);
    const bool lhs_negative = numerator_ < 0;
    const bool rhs_negative = (rhs.numerator_ < 0) != subtract;
    std::uint64_t numerator = 0;
    bool negative = lhs_negative;
    if (lhs_negative == rhs_negative) {
      ArrayRequire(a <= std::numeric_limits<std::uint64_t>::max() - b,
                   ArrayErrorCode::kOverflow);
      numerator = a + b;
    } else {
      numerator = a >= b ? a - b : b - a;
      negative = a >= b ? lhs_negative : rhs_negative;
    }
    return FromMagnitude(numerator, Product(c / divisor, d), negative);
  }
  std::int64_t numerator_ = 0;
  std::int64_t denominator_ = 1;
};

struct WickExactScalar {
  WickRational real;
  WickRational imaginary;

  constexpr bool operator==(const WickExactScalar&) const = default;
  constexpr WickExactScalar Conjugate() const {
    return {real, -imaginary};
  }
  constexpr WickExactScalar operator-() const {
    return {-real, -imaginary};
  }
  constexpr WickExactScalar operator+(const WickExactScalar& rhs) const {
    return {real + rhs.real, imaginary + rhs.imaginary};
  }
  constexpr WickExactScalar operator-(const WickExactScalar& rhs) const {
    return {real - rhs.real, imaginary - rhs.imaginary};
  }
  constexpr WickExactScalar operator*(const WickExactScalar& rhs) const {
    return {real * rhs.real - imaginary * rhs.imaginary,
            real * rhs.imaginary + imaginary * rhs.real};
  }
};

}  // namespace autoqc
#endif  // AUTOQC_WICK_SCALAR_HPP
