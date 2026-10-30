#ifndef AUTOQC_MDGINT_SRC_MDGINT_HPP
#define AUTOQC_MDGINT_SRC_MDGINT_HPP

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace mdgint {

using Vec3 = std::array<double, 3>;
struct Nucleus {
  Vec3 center{};
  double charge = 0;
  // Zero is a point charge; positive zeta uses the normalized density
  // charge*(zeta/pi)^(3/2)*exp(-zeta*|r-center|^2), in Bohr^-2.
  double zeta = 0;
};
struct Shell {
  Vec3 center{};
  int angular = 0;
  std::vector<double> exponents;
  // Contraction-major coefficients multiply raw Cartesian monomials;
  // primitive/contraction normalization is supplied by the caller.
  std::vector<double> coefficients;
  int contractions = 1;
};
// Matching a/b and c/d lists; each list has uniform angular/contraction counts.
using ShellBatch = std::array<std::span<const Shell>, 4>;
// Borrowed shell descriptors, optionally selected in arbitrary order. All shell
// storage and indices must remain valid and unchanged throughout the call.
struct ShellRange {
  std::span<const Shell> shells;
  std::span<const std::size_t> indices;
  std::size_t size() const {
    return indices.empty() ? shells.size() : indices.size();
  }
  bool empty() const {
    return size() == 0;
  }
  const Shell& operator[](std::size_t i) const {
    return shells[indices.empty() ? i : indices[i]];
  }
};
using ShellBatchView = std::array<ShellRange, 4>;

// Preserve the established mdgint public enum names for source compatibility.
// NOLINTBEGIN(readability-identifier-naming)
enum class Representation : std::uint8_t { Cartesian, Spherical };
enum class Arithmetic : std::uint8_t { FP64, Extended };
enum class Operator : std::uint8_t {
  Overlap,
  Kinetic,
  Nuclear,
  Coulomb,
  // S denotes an unscaled (sigma.p) small component; order is a,b,c,d.
  OverlapSS,
  NuclearSS,
  CoulombSSLL,
  CoulombSSSS,
  GauntLSLS,
  GauntLSSL,
  BreitLSLS,
  BreitLSSL
};
// NOLINTEND(readability-identifier-naming)
struct Accuracy {
  Arithmetic arithmetic = Arithmetic::FP64;
  // Extended precision is retained through contraction and orbital transforms.
  // This relative series bound only controls extended arithmetic; FP64 uses
  // fixed Boys interpolation/asymptotic cutoffs.
  double boys_tolerance = 1e-14;
};

int Components(int angular, Representation representation);
int SpinorComponents(int angular);
// Last AO index is contiguous. Spherical p order is x,y,z; higher l: m=-l..+l.
// Two-shell spatial overloads accept Overlap/Kinetic/Nuclear; four-shell and
// batch spatial overloads accept Coulomb. Spinor overloads also accept matching
// SS/Gaunt/Breit operators; batch spinor currently accepts Coulomb only.
std::vector<double> ComputeCart(Operator op, const Shell& a, const Shell& b,
                                const std::vector<Nucleus>& nuclei = {},
                                Accuracy accuracy = {});
std::vector<double> ComputeSph(Operator op, const Shell& a, const Shell& b,
                               const std::vector<Nucleus>& nuclei = {},
                               Accuracy accuracy = {});
std::vector<std::complex<double>> ComputeSpinor(
    Operator op, const Shell& a, const Shell& b,
    const std::vector<Nucleus>& nuclei = {}, Accuracy accuracy = {});
std::vector<double> ComputeCart(Operator op, const Shell& a, const Shell& b,
                                const Shell& c, const Shell& d,
                                Accuracy accuracy = {});
std::vector<double> ComputeSph(Operator op, const Shell& a, const Shell& b,
                               const Shell& c, const Shell& d,
                               Accuracy accuracy = {});
std::vector<std::complex<double>> ComputeSpinor(Operator op, const Shell& a,
                                                const Shell& b, const Shell& c,
                                                const Shell& d,
                                                Accuracy accuracy = {});
// Dense batch output: [ket pair][bra pair][a][b][c][d]. Empty side returns {}.
std::vector<double> ComputeCart(Operator op, const ShellBatch& shells,
                                Accuracy accuracy = {});
std::vector<double> ComputeSph(Operator op, const ShellBatch& shells,
                               Accuracy accuracy = {});
std::vector<std::complex<double>> ComputeSpinor(Operator op,
                                                const ShellBatch& shells,
                                                Accuracy accuracy = {});

// Same layout/validation as ShellBatch; descriptors borrow existing shells.
std::vector<double> ComputeCartBatch(Operator op, const ShellBatchView& shells,
                                     Accuracy accuracy = {});
std::vector<double> ComputeSphBatch(Operator op, const ShellBatchView& shells,
                                    Accuracy accuracy = {});
std::vector<std::complex<double>> ComputeSpinorBatch(
    Operator op, const ShellBatchView& shells, Accuracy accuracy = {});

// Spherical output is the default; these forwarding calls inline in consumers.
inline std::vector<double> Compute(Operator op, const Shell& a, const Shell& b,
                                   const std::vector<Nucleus>& nuclei = {},
                                   Accuracy accuracy = {}) {
  return ComputeSph(op, a, b, nuclei, accuracy);
}
inline std::vector<double> Compute(Operator op, const Shell& a, const Shell& b,
                                   const Shell& c, const Shell& d,
                                   Accuracy accuracy = {}) {
  return ComputeSph(op, a, b, c, d, accuracy);
}
inline std::vector<double> Compute(Operator op, const ShellBatch& shells,
                                   Accuracy accuracy = {}) {
  return ComputeSph(op, shells, accuracy);
}

}  // namespace mdgint
#endif
