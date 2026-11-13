#include <algorithm>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "mdgint.hpp"

#ifdef MDGINT_RUNTIME_SIMD
#include "runtime.hpp"

#endif

namespace mdgint {

int SimdWidth() noexcept {
#ifdef MDGINT_RUNTIME_SIMD
  static const int width = [] {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
      if (__builtin_cpu_supports("avx512f") &&
          __builtin_cpu_supports("avx512cd") &&
          __builtin_cpu_supports("avx512dq") &&
          __builtin_cpu_supports("avx512vl")) {
        return 8;
      }
      return 4;
    }
    return 0;
  }();
  return width;
#else
  return MDGINT_COMPILED_WIDTH;
#endif
}

std::size_t CoulombOutputBufferCount(const std::array<ShellShape, 4>& shapes,
                                     Accuracy accuracy) noexcept {
#if defined(MDGINT_RUNTIME_SIMD) && !defined(MDGINT_NATIVE_BLAS)
  if (accuracy.arithmetic == Arithmetic::FP64 && SimdWidth() == 8) {
    int bra = 0, ket = 0;
    for (std::size_t i = 0; i < shapes.size(); ++i) {
      const auto& shape = shapes[i];
      if (shape.angular < 0 || shape.angular > 6 || shape.primitives != 1 ||
          shape.contractions != 1) {
        return 1;
      }
      (i < 2 ? bra : ket) += shape.angular;
    }
    // Mirror the single-quartet scalar route's pair-exchange condition.
    return bra < 9 && ket >= 9 && bra + ket >= 10 ? 2 : 1;
  }
#else
  (void)shapes;
  (void)accuracy;
#endif
  return 1;
}

int Components(int angular, Representation representation) {
  if (angular < 0 || angular > 6) {
    throw std::invalid_argument("Angular momentum must be between 0 and 6");
  }
  return representation == Representation::Cartesian
             ? (angular + 1) * (angular + 2) / 2
             : 2 * angular + 1;
}

int SpinorComponents(int angular) {
  if (angular < 0 || angular > 6) {
    throw std::invalid_argument("Angular momentum must be between 0 and 6");
  }
  return 4 * angular + 2;
}

#ifdef MDGINT_RUNTIME_SIMD
extern "C" const IntegralKernelTable* MdgintBaseline();
extern "C" const IntegralKernelTable* MdgintAvx2();
extern "C" const IntegralKernelTable* MdgintAvx512();

static const IntegralKernelTable& SelectedIntegralKernels() noexcept {
  static const IntegralKernelTable* const kKernels = [] {
    switch (SimdWidth()) {
      case 8:
        return MdgintAvx512();
      case 4:
        return MdgintAvx2();
      default:
        return MdgintBaseline();
    }
  }();
  return *kKernels;
}

template <Representation rep>
static bool PreferScalarCoulomb(Operator op, const ShellBatchView& shells,
                                Accuracy accuracy) {
#ifdef MDGINT_NATIVE_BLAS
  constexpr bool kVendorBlas = false;
#else
  constexpr bool kVendorBlas = true;
#endif
  if (!kVendorBlas || op != Operator::Coulomb ||
      accuracy.arithmetic != Arithmetic::FP64 || SimdWidth() != 8)
    return false;
  int order = 0;
  for (const auto& axis : shells) {
    if (axis.size() != 1 || axis.shells.empty() ||
        (!axis.indices.empty() && axis.indices[0] >= axis.shells.size()))
      return false;
    const auto& s = axis[0];
    if (s.angular < 0 || s.angular > 6 || s.contractions != 1 ||
        s.exponents.size() != 1)
      return false;
    order += s.angular;
  }
  // Preserve the existing factored i^4 spherical kernel.
  return order >= 10 && !(rep == Representation::Spherical && order == 24);
}

template <Representation rep>
static std::vector<double> ScalarCoulomb(const ShellBatchView& shells,
                                         Accuracy accuracy) {
  const auto* table = MdgintBaseline();
  const auto compute = rep == Representation::Cartesian
                           ? table->cartesian.batch
                           : table->spherical.batch;
  const int bra = shells[0][0].angular + shells[1][0].angular;
  const int ket = shells[2][0].angular + shells[3][0].angular;
  // Crossing the bra-order threshold enables the existing GEMM transform.
  if (bra >= 9 || ket < 9)
    return compute(Operator::Coulomb, shells, accuracy);
  const ShellBatchView swapped{shells[2], shells[3], shells[0], shells[1]};
  const auto values = compute(Operator::Coulomb, swapped, accuracy);
  const auto ab =
      static_cast<std::size_t>(Components(shells[0][0].angular, rep)) *
      Components(shells[1][0].angular, rep);
  const auto cd =
      static_cast<std::size_t>(Components(shells[2][0].angular, rep)) *
      Components(shells[3][0].angular, rep);
  std::vector<double> output(values.size());
  for (std::size_t i = 0; i < ab; ++i)
    for (std::size_t j = 0; j < cd; ++j)
      output[i * cd + j] = values[j * ab + i];
  return output;
}

std::size_t PauliWorkspaceBytes(Operator op,
                                const std::array<ShellShape, 4>& shapes,
                                Accuracy accuracy) {
  return SelectedIntegralKernels().pauli_workspace(op, shapes, accuracy);
}
PreparedPauli PreparePauli(Operator op, const Shell& a, const Shell& b,
                           const Shell& c, const Shell& d, Accuracy accuracy) {
  return SelectedIntegralKernels().prepare_pauli(op, a, b, c, d, accuracy);
}

// A shorter packet wins the measured small Pauli batches even on AVX-512.
static const IntegralKernelTable& SelectedPauliBatchKernels() noexcept {
  static const auto* const kernels =
      SimdWidth() >= 4 ? MdgintAvx2() : &SelectedIntegralKernels();
  return *kernels;
}
std::size_t PauliBatchWorkspaceBytes(Operator op,
                                     const std::array<ShellShape, 4>& shapes,
                                     std::size_t tasks, Accuracy accuracy) {
  return SelectedPauliBatchKernels().pauli_batch_workspace(op, shapes, tasks,
                                                           accuracy);
}
PauliBatchRequirements QueryPauliBatch(std::span<const PreparedPauli> tasks) {
  return SelectedPauliBatchKernels().pauli_batch(tasks);
}
void ComputePauliBatchInto(std::span<const PreparedPauli> tasks,
                           std::span<double> output,
                           std::span<std::byte> workspace, WriteMode mode) {
  SelectedPauliBatchKernels().pauli_batch_into(tasks, output, workspace, mode);
}

std::vector<double> ComputeCart(Operator op, const Shell& a, const Shell& b,
                                const std::vector<Nucleus>& nuclei,
                                Accuracy accuracy) {
  return SelectedIntegralKernels().cartesian.one(op, a, b, nuclei, accuracy);
}
std::vector<double> ComputeSph(Operator op, const Shell& a, const Shell& b,
                               const std::vector<Nucleus>& nuclei,
                               Accuracy accuracy) {
  return SelectedIntegralKernels().spherical.one(op, a, b, nuclei, accuracy);
}
std::vector<std::complex<double>> ComputeSpinor(
    Operator op, const Shell& a, const Shell& b,
    const std::vector<Nucleus>& nuclei, Accuracy accuracy) {
  return SelectedIntegralKernels().spinor.one(op, a, b, nuclei, accuracy);
}
std::vector<double> ComputeCart(Operator op, const Shell& a, const Shell& b,
                                const Shell& c, const Shell& d,
                                Accuracy accuracy) {
  const ShellBatchView shells{
      ShellRange{std::span(&a, 1), {}}, ShellRange{std::span(&b, 1), {}},
      ShellRange{std::span(&c, 1), {}}, ShellRange{std::span(&d, 1), {}}};
  if (PreferScalarCoulomb<Representation::Cartesian>(op, shells, accuracy))
    return ScalarCoulomb<Representation::Cartesian>(shells, accuracy);
  return SelectedIntegralKernels().cartesian.two(op, a, b, c, d, accuracy);
}
std::vector<double> ComputeSph(Operator op, const Shell& a, const Shell& b,
                               const Shell& c, const Shell& d,
                               Accuracy accuracy) {
  const ShellBatchView shells{
      ShellRange{std::span(&a, 1), {}}, ShellRange{std::span(&b, 1), {}},
      ShellRange{std::span(&c, 1), {}}, ShellRange{std::span(&d, 1), {}}};
  if (PreferScalarCoulomb<Representation::Spherical>(op, shells, accuracy))
    return ScalarCoulomb<Representation::Spherical>(shells, accuracy);
  return SelectedIntegralKernels().spherical.two(op, a, b, c, d, accuracy);
}
std::vector<std::complex<double>> ComputeSpinor(Operator op, const Shell& a,
                                                const Shell& b, const Shell& c,
                                                const Shell& d,
                                                Accuracy accuracy) {
  return SelectedIntegralKernels().spinor.two(op, a, b, c, d, accuracy);
}
std::vector<double> ComputeCartBatch(Operator op, const ShellBatchView& shells,
                                     Accuracy accuracy) {
  if (PreferScalarCoulomb<Representation::Cartesian>(op, shells, accuracy))
    return ScalarCoulomb<Representation::Cartesian>(shells, accuracy);
  return SelectedIntegralKernels().cartesian.batch(op, shells, accuracy);
}
std::vector<double> ComputeSphBatch(Operator op, const ShellBatchView& shells,
                                    Accuracy accuracy) {
  if (PreferScalarCoulomb<Representation::Spherical>(op, shells, accuracy))
    return ScalarCoulomb<Representation::Spherical>(shells, accuracy);
  return SelectedIntegralKernels().spherical.batch(op, shells, accuracy);
}
std::vector<std::complex<double>> ComputeSpinorBatch(
    Operator op, const ShellBatchView& shells, Accuracy accuracy) {
  return SelectedIntegralKernels().spinor.batch(op, shells, accuracy);
}
#endif

static ShellBatchView BorrowShells(const ShellBatch& shells) {
  return {ShellRange{shells[0], {}}, ShellRange{shells[1], {}},
          ShellRange{shells[2], {}}, ShellRange{shells[3], {}}};
}
std::vector<double> ComputeCart(Operator op, const ShellBatch& shells,
                                Accuracy accuracy) {
  return ComputeCartBatch(op, BorrowShells(shells), accuracy);
}
std::vector<double> ComputeSph(Operator op, const ShellBatch& shells,
                               Accuracy accuracy) {
  return ComputeSphBatch(op, BorrowShells(shells), accuracy);
}
std::vector<std::complex<double>> ComputeSpinor(Operator op,
                                                const ShellBatch& shells,
                                                Accuracy accuracy) {
  return ComputeSpinorBatch(op, BorrowShells(shells), accuracy);
}

static bool PauliOverlap(const void* a, std::size_t na, const void* b,
                         std::size_t nb) {
  const auto x = reinterpret_cast<std::uintptr_t>(a),
             y = reinterpret_cast<std::uintptr_t>(b);
  if ((na && !a) || (nb && !b) ||
      na > std::numeric_limits<std::uintptr_t>::max() - x ||
      nb > std::numeric_limits<std::uintptr_t>::max() - y)
    throw std::length_error("Pauli address range");
  return na && nb && x < y + nb && y < x + na;
}
void PreparedPauli::CheckBinding(std::span<double> out,
                                 std::span<std::byte> work) const {
  const auto& p = *this;
  if (out.size() != p.output_ || work.size() < p.bytes_ ||
      (p.output_ &&
       reinterpret_cast<std::uintptr_t>(out.data()) % alignof(double)) ||
      (p.bytes_ && reinterpret_cast<std::uintptr_t>(work.data()) % 64))
    throw std::invalid_argument("Pauli output/workspace capacity or alignment");
  const auto output_bytes = out.size() * sizeof(double);
  if (PauliOverlap(out.data(), output_bytes, work.data(), p.bytes_) ||
      PauliOverlap(out.data(), output_bytes, &p, sizeof(p)) ||
      PauliOverlap(work.data(), p.bytes_, &p, sizeof(p)))
    throw std::invalid_argument("Pauli output/workspace alias");
  for (std::size_t a = 0; a < 4; ++a) {
    const auto& s = *p.shells_[a];
    if (s.angular != p.angular_[a] || s.contractions != p.contractions_[a] ||
        s.exponents.size() != p.primitives_[a] ||
        s.coefficients.size() != p.primitives_[a] * p.contractions_[a] ||
        s.exponents.data() != p.bindings_[2 * a] ||
        s.coefficients.data() != p.bindings_[2 * a + 1])
      throw std::invalid_argument("Pauli input binding changed");
    const auto check = [&](const void* data, std::size_t bytes) {
      if (PauliOverlap(out.data(), output_bytes, data, bytes) ||
          PauliOverlap(work.data(), p.bytes_, data, bytes))
        throw std::invalid_argument("Pauli input/output/workspace alias");
    };
    check(&s, sizeof(s));
    check(s.exponents.data(), s.exponents.size() * sizeof(double));
    check(s.coefficients.data(), s.coefficients.size() * sizeof(double));
  }
}

void PreparedPauli::ComputeInto(std::span<double> output,
                                std::span<std::byte> work,
                                WriteMode mode) const {
  if (!execute_ || (mode != WriteMode::Assign && mode != WriteMode::Add))
    throw std::invalid_argument("Unprepared Pauli plan or invalid write mode");
  CheckBinding(output, work);
  execute_(*this, output, work, mode);
}
std::vector<double> ComputePauli(Operator op, const Shell& a, const Shell& b,
                                 const Shell& c, const Shell& d,
                                 Accuracy accuracy) {
  const auto p = PreparePauli(op, a, b, c, d, accuracy);
  std::vector<double> output(p.OutputSize());
  if (p.WorkspaceBytes() >
      std::numeric_limits<std::size_t>::max() - (p.Alignment() - 1))
    throw std::length_error("Pauli owning workspace overflow");
  std::vector<std::byte> storage(
      p.WorkspaceBytes() ? p.WorkspaceBytes() + p.Alignment() - 1 : 0);
  std::span<std::byte> work;
  if (p.WorkspaceBytes()) {
    void* data = storage.data();
    auto space = storage.size();
    if (!std::align(p.Alignment(), p.WorkspaceBytes(), data, space))
      throw std::logic_error("Pauli owning workspace alignment");
    work = {static_cast<std::byte*>(data), p.WorkspaceBytes()};
  }
  p.ComputeInto(output, work);
  return output;
}

PauliBatchRequirements PauliBatchBounds(std::span<const PreparedPauli> tasks) {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  if ((tasks.size() && !tasks.data()) ||
      tasks.size() > maximum / sizeof(PreparedPauli))
    throw std::length_error("Pauli batch metadata capacity");
  PauliBatchRequirements result;
  for (const auto& p : tasks) {
    if (!p.execute_)
      throw std::invalid_argument("Unprepared Pauli batch input");
    if (p.output_ > maximum - result.output_size)
      throw std::length_error("Pauli batch output capacity");
    result.output_size += p.output_;
    result.workspace_bytes = std::max(result.workspace_bytes, p.bytes_);
    result.active_tasks += !p.empty_;
  }
  if (result.output_size > maximum / sizeof(double))
    throw std::length_error("Pauli batch output bytes");
  result.issued_lanes = result.active_tasks;
  return result;
}
void CheckPauliBatch(std::span<const PreparedPauli> tasks,
                     const PauliBatchRequirements& requirements,
                     std::span<double> output, std::span<std::byte> workspace,
                     WriteMode mode) {
  const auto used = requirements.workspace_bytes;
  if (output.size() != requirements.output_size || workspace.size() < used ||
      (output.size() &&
       (!output.data() ||
        reinterpret_cast<std::uintptr_t>(output.data()) % alignof(double))) ||
      (used && (!workspace.data() ||
                reinterpret_cast<std::uintptr_t>(workspace.data()) % 64)) ||
      (mode != WriteMode::Assign && mode != WriteMode::Add))
    throw std::invalid_argument("Pauli batch output/workspace/alignment/mode");
  const auto check = [&](const void* data, std::size_t bytes) {
    if (PauliOverlap(output.data(), output.size_bytes(), data, bytes) ||
        PauliOverlap(workspace.data(), used, data, bytes))
      throw std::invalid_argument("Pauli batch cross-task alias");
  };
  if (PauliOverlap(output.data(), output.size_bytes(), workspace.data(), used))
    throw std::invalid_argument("Pauli batch output/workspace alias");
  check(tasks.data(), tasks.size_bytes());
  std::size_t offset = 0;
  for (const auto& p : tasks) {
    p.CheckBinding(output.subspan(offset, p.output_),
                   workspace.first(p.bytes_));
    for (const auto* shell : p.shells_) {
      check(shell, sizeof(*shell));
      check(shell->exponents.data(), shell->exponents.size() * sizeof(double));
      check(shell->coefficients.data(),
            shell->coefficients.size() * sizeof(double));
    }
    offset += p.output_;
  }
}

}  // namespace mdgint
