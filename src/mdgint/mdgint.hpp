#ifndef MDGINT_MDGINT_HPP
#define MDGINT_MDGINT_HPP

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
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
  BreitLSSL,
  // Append to retain established operator numeric values.
  GauntSLLS,
  GauntSLSL,
  BreitSLLS,
  BreitSLSL,
  // Spin-free derivative traces, without RKB factors; existing values stay
  // fixed.
  ScalarNuclearSS,
  ScalarCoulombSSLL,
  ScalarCoulombSSSS
};
// NOLINTEND(readability-identifier-naming)
struct Accuracy {
  Arithmetic arithmetic = Arithmetic::FP64;
  // Extended precision is retained through contraction and orbital transforms.
  // This relative series bound only controls extended arithmetic; FP64 uses
  // fixed Boys interpolation/asymptotic cutoffs.
  double boys_tolerance = 1e-14;
};

struct ShellShape {
  int angular = 0;
  std::size_t primitives = 0;
  int contractions = 1;
};
// Simultaneously live output vectors for one real Coulomb quartet; pair/R,
// projection, BLAS and retained pool storage are separate external memory.
std::size_t CoulombOutputBufferCount(const std::array<ShellShape, 4>& shapes,
                                     Accuracy accuracy = {}) noexcept;

enum class WriteMode : std::uint8_t { Assign, Add };

struct PauliBatchRequirements {
  std::size_t output_size = 0, workspace_bytes = 0, active_tasks = 0,
              issued_lanes = 0;
  int simd_width = 0;
};

// All four shells and their numerical arrays must remain immutable and alive.
// Copies borrow inputs; concurrent calls require independent output/workspace.
// Output is [component][a][b][c][d], last axis contiguous, without RKB factors.
// Components use (i*sigma_x,i*sigma_y,i*sigma_z,I), SSSS index P+4*Q.
class PreparedPauli {
 public:
  constexpr std::array<std::size_t, 4> Shape() const noexcept {
    return shape_;
  }
  constexpr std::size_t Components() const noexcept {
    return 4 * channels_b_;
  }
  constexpr std::size_t OutputSize() const noexcept {
    return output_;
  }
  constexpr std::size_t WorkspaceBytes() const noexcept {
    return bytes_;
  }
  static constexpr std::size_t Alignment() noexcept {
    return 64;
  }
  static constexpr std::size_t MetadataBytes() noexcept {
    return sizeof(PreparedPauli);
  }
  // Selected ISA's shared immutable Boys-table capacity; not per-plan scratch.
  constexpr std::size_t SharedTableBytes() const noexcept {
    return shared_bytes_;
  }
  void ComputeInto(std::span<double> output, std::span<std::byte> workspace,
                   WriteMode mode = WriteMode::Assign) const;

 private:
  enum class Buffer : std::uint8_t {
    kLeftAxes,
    kRightAxes,
    kDerivativeAxes,
    kCartesian,
    kProjection,
    kLeft,
    kRight,
    kGeometry,
    kRadial,
    kKernel,
    kIntermediate,
    kPrimitive,
    kAccumulation,
    kError,
    kKetTerm,
    kKetError,
    kPreciseRadial,
    kScaledRadial,
    kCount,
    // Magnetic and early-contraction workspaces are mutually exclusive.
    kMapping = kKetTerm,
    kTensor = kKetError
  };
  PreparedPauli() = default;
  template <class Real>
  friend PreparedPauli MakePauliShape(Operator,
                                      const std::array<ShellShape, 4>&,
                                      Accuracy);
  template <class Real>
  friend PreparedPauli BindPauli(Operator, const std::array<const Shell*, 4>&,
                                 Accuracy);
  template <class Real, bool scalar>
  friend void ExecutePauli(const PreparedPauli&,
                           std::span<std::conditional_t<scalar, Real, double>>,
                           std::span<std::byte>, WriteMode);
  template <class Real>
  friend PreparedPauli MakeMagneticPauliShape(Operator,
                                              const std::array<ShellShape, 4>&,
                                              Accuracy);
  template <class Real>
  friend PreparedPauli BindMagneticPauli(Operator,
                                         const std::array<const Shell*, 4>&,
                                         Accuracy);
  template <class Real>
  friend void ExecuteMagneticPauli(const PreparedPauli&, std::span<double>,
                                   std::span<std::byte>, WriteMode);
  template <int>
  friend struct PauliVectorBatch;
  friend PauliBatchRequirements PauliBatchBounds(
      std::span<const PreparedPauli>);
  friend void CheckPauliBatch(std::span<const PreparedPauli>,
                              const PauliBatchRequirements&, std::span<double>,
                              std::span<std::byte>, WriteMode);
  template <class T>
  void Reserve(Buffer, std::size_t);
  template <class T>
  std::span<T> Get(Buffer, std::span<std::byte>) const;
  void CheckBinding(std::span<double>, std::span<std::byte>) const;
  using Execute = void (*)(const PreparedPauli&, std::span<double>,
                           std::span<std::byte>, WriteMode);
  Execute execute_ = nullptr;
  std::array<const Shell*, 4> shells_{};
  std::array<const double*, 8> bindings_{};
  std::array<std::size_t, 4> primitives_{}, shape_{};
  std::array<int, 4> angular_{}, contractions_{}, pure_{}, cart_{};
  std::array<std::array<std::size_t, 2>,
             static_cast<std::size_t>(Buffer::kCount)>
      buffers_{};
  Operator op_{};
  Accuracy accuracy_{};
  std::size_t bytes_ = 0, output_ = 0, ctrs_ = 1, right_pairs_ = 0,
              capacity_ = 0, shared_bytes_ = 0;
  int hab_ = 0, hcd_ = 0, maximum_ = 0, channels_b_ = 1, left_rows_ = 0,
      right_rows_ = 0;
  bool contract_ket_ = false, empty_ = false;
};

// Shape-only admission query does not allocate or prepare numerical data.
// It uses the same configured backend and layout as PreparePauli; callers may
// supply constexpr shape data, while backend/resource admission stays local.
std::size_t PauliWorkspaceBytes(Operator op,
                                const std::array<ShellShape, 4>& shapes,
                                Accuracy accuracy = {});
PreparedPauli PreparePauli(Operator op, const Shell& a, const Shell& b,
                           const Shell& c, const Shell& d,
                           Accuracy accuracy = {});
std::vector<double> ComputePauli(Operator op, const Shell& a, const Shell& b,
                                 const Shell& c, const Shell& d,
                                 Accuracy accuracy = {});

// Concatenated [task][component][a][b][c][d] blocks in caller order.
// Plans/inputs stay immutable and alive. Metadata is borrowed, not copied.
// Query includes packing and numerical staging; simd_width=0 is the scalar
// fallback. Execute preflights every binding and cross-task alias before
// writing.
// Shape-only worst-case batch admission; metadata/output are caller-owned.
std::size_t PauliBatchWorkspaceBytes(Operator op,
                                     const std::array<ShellShape, 4>& shapes,
                                     std::size_t tasks, Accuracy accuracy = {});
PauliBatchRequirements QueryPauliBatch(std::span<const PreparedPauli> tasks);
void ComputePauliBatchInto(std::span<const PreparedPauli> tasks,
                           std::span<double> output,
                           std::span<std::byte> workspace,
                           WriteMode mode = WriteMode::Assign);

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
