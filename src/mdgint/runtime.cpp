#include <complex>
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
  return SelectedIntegralKernels().cartesian.two(op, a, b, c, d, accuracy);
}
std::vector<double> ComputeSph(Operator op, const Shell& a, const Shell& b,
                               const Shell& c, const Shell& d,
                               Accuracy accuracy) {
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
  return SelectedIntegralKernels().cartesian.batch(op, shells, accuracy);
}
std::vector<double> ComputeSphBatch(Operator op, const ShellBatchView& shells,
                                    Accuracy accuracy) {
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

}  // namespace mdgint
