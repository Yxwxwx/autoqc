#include "spinor.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "core.hpp"
#include "mdgint.hpp"
#include "utils/blas.hpp"

namespace mdgint {

std::vector<Complex> ComputeSpinor(Operator op, const Shell& a, const Shell& b,
                                   const std::vector<Nucleus>& nuclei,
                                   Accuracy accuracy) {
  Validate(op, 2, true);
  Validate(a);
  Validate(b);
  Validate(nuclei);
  Validate(accuracy);
  const auto evaluate = [&]<typename Real>() {
    if (op == Operator::OverlapSS) {
      return SpinorOneImpl<Real, true>(Operator::Kinetic, a, b, nuclei,
                                       accuracy);
    }
    if (op == Operator::NuclearSS) {
      return SmallNuclearOne<Real>(a, b, nuclei, accuracy);
    }
    return SpinorOneImpl<Real>(op, a, b, nuclei, accuracy);
  };
  return accuracy.arithmetic == Arithmetic::Extended
             ? evaluate.template operator()<long double>()
             : evaluate.template operator()<double>();
}

std::vector<Complex> ComputeSpinor(Operator op, const Shell& a, const Shell& b,
                                   const Shell& c, const Shell& d,
                                   Accuracy accuracy) {
  Validate(op, 4, true);
  Validate(a);
  Validate(b);
  Validate(c);
  Validate(d);
  Validate(accuracy);
  const auto evaluate = [&]<typename Real>() {
    if (op == Operator::Coulomb) {
      return SpinorTwoImpl<Real>(a, b, c, d, accuracy);
    }
    if (op == Operator::CoulombSSLL || op == Operator::CoulombSSSS) {
      return SmallTwoImpl<Real>(op, a, b, c, d, accuracy);
    }
    return MagneticTwoImpl<Real>(op, a, b, c, d, accuracy);
  };
  return accuracy.arithmetic == Arithmetic::Extended
             ? evaluate.template operator()<long double>()
             : evaluate.template operator()<double>();
}

std::vector<Complex> ComputeSpinorBatch(Operator op,
                                        const ShellBatchView& shells,
                                        Accuracy accuracy) {
  Validate(op, 4, false);
  const auto total =
      BatchSize(shells, Representation::Spherical, accuracy, true);
  if (!total) {
    return {};
  }
  const auto nb = shells[0].size(), nk = shells[2].size();
  if (nb == 1 && nk == 1) {
    return accuracy.arithmetic == Arithmetic::Extended
               ? SpinorTwoImpl<long double>(shells[0][0], shells[1][0],
                                            shells[2][0], shells[3][0],
                                            accuracy)
               : SpinorTwoImpl<double>(shells[0][0], shells[1][0], shells[2][0],
                                       shells[3][0], accuracy);
  }
  std::vector<Complex> output(total);
  const auto block = total / (nb * nk);
  if (accuracy.arithmetic == Arithmetic::Extended) {
    for (std::size_t kl = 0; kl < nk; ++kl) {
      for (std::size_t ij = 0; ij < nb; ++ij) {
        const auto values =
            SpinorTwoImpl<long double>(shells[0][ij], shells[1][ij],
                                       shells[2][kl], shells[3][kl], accuracy);
        std::copy(values.begin(), values.end(),
                  output.data() + (kl * nb + ij) * block);
      }
    }
    return output;
  }
  const auto spherical = ComputeSphBatch(Operator::Coulomb, shells, accuracy);
  const auto real_block = spherical.size() / (nb * nk);
  if constexpr (kUseBlas) {
    const auto& a = shells[0][0];
    const auto& b = shells[1][0];
    const auto& c = shells[2][0];
    const auto& d = shells[3][0];
    if (a.contractions == 1 && b.contractions == 1 && c.contractions == 1 &&
        d.contractions == 1 &&
        a.angular + b.angular + c.angular + d.angular != 0) {
      const auto& left = SphericalPairs(a.angular, b.angular);
      const auto& right = SphericalPairs(c.angular, d.angular);
      const int sab = (2 * a.angular + 1) * (2 * b.angular + 1);
      const int scd = (2 * c.angular + 1) * (2 * d.angular + 1);
      // Small ket transforms do not amortize Kramers output expansion.
      const bool kramers = scd >= 9;
      const int bspin = SpinorComponents(b.angular);
      const int pab = SpinorComponents(a.angular) * bspin / (kramers ? 2 : 1);
      const int first_rows = kramers ? a.angular * bspin : pab;
      const int pcd = SpinorComponents(c.angular) * SpinorComponents(d.angular);
      const auto stride = static_cast<std::size_t>(pab) * scd;
      const auto tile =
          std::min(nb * nk, kPairCacheLimit / (stride * sizeof(Complex)));
      const bool sparse = scd <= 9;
      const auto& starts = left.starts;
      const auto& terms = left.terms;
      std::vector<Complex> kernel(sparse ? 0 : real_block),
          intermediate(tile * stride);
      // Contiguous quartet rows share one ket GEMM and bounded scratch.
      for (std::size_t begin = 0; begin < nb * nk; begin += tile) {
        const auto count = std::min(tile, nb * nk - begin);
        for (std::size_t q = 0; q < count; ++q) {
          const auto* input = spherical.data() + (begin + q) * real_block;
          auto* target = intermediate.data() + q * stride;
          if (sparse) {
            const auto contract = [&]<int kColumns>() {
              const int columns = kColumns ? kColumns : scd;
              for (int row = 0; row < pab; ++row) {
                std::array<Complex, kColumns ? kColumns : 9> values{};
                const int original = row < first_rows ? row : row + first_rows;
                for (int p = starts[original]; p < starts[original + 1]; ++p) {
                  const auto* source =
                      input + static_cast<std::size_t>(terms[p].first) * scd;
                  for (int c = 0; c < columns; ++c) {
                    values[c] += terms[p].second * source[c];
                  }
                }
                std::copy_n(values.data(), columns,
                            target + static_cast<std::size_t>(row) * scd);
              }
            };
            if (scd == 3) {
              contract.template operator()<3>();
            } else if (scd == 9) {
              contract.template operator()<9>();
            } else {
              contract.template operator()<0>();
            }
          } else {
            std::copy_n(input, real_block, kernel.data());
            if (first_rows) {
              if (!autoqc::BlasGemm(autoqc::BlasOperation::kNone,
                                    autoqc::BlasOperation::kNone, first_rows,
                                    scd, sab, Complex(1), left.dense.data(),
                                    sab, kernel.data(), scd,
                                    decltype(Complex(1)){}, target, scd)) {
                throw std::invalid_argument("mdgint BLAS dimensions");
              }
            }
            if (pab > first_rows) {
              if (!autoqc::BlasGemm(
                      autoqc::BlasOperation::kNone,
                      autoqc::BlasOperation::kNone, pab - first_rows, scd, sab,
                      Complex(1),
                      left.dense.data() +
                          2 * static_cast<std::size_t>(first_rows) * sab,
                      sab, kernel.data(), scd, decltype(Complex(1)){},
                      target + static_cast<std::size_t>(first_rows) * scd,
                      scd)) {
                throw std::invalid_argument("mdgint BLAS dimensions");
              }
            }
          }
        }
        if (!autoqc::BlasGemm(autoqc::BlasOperation::kNone,
                              autoqc::BlasOperation::kTranspose, count * pab,
                              pcd, scd, Complex(1), intermediate.data(), scd,
                              right.dense.data(), scd, decltype(Complex(1)){},
                              output.data() + begin * block, pcd)) {
          throw std::invalid_argument("mdgint BLAS dimensions");
        }
        if (kramers) {
          ExpandKramers(
              std::span<Complex>(output).subspan(begin * block, count * block),
              count, a, b, c, d);
        }
      }
      return output;
    }
  }
  for (std::size_t kl = 0; kl < nk; ++kl) {
    for (std::size_t ij = 0; ij < nb; ++ij) {
      auto target =
          std::span<Complex>(output).subspan((kl * nb + ij) * block, block);
      SpinorTwoTransform<double>(std::span<const double>(spherical).subspan(
                                     (kl * nb + ij) * real_block, real_block),
                                 shells[0][ij], shells[1][ij], shells[2][kl],
                                 shells[3][kl], target);
    }
  }
  return output;
}

}  // namespace mdgint
