#include "spinor.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "core.hpp"
#include "kernels.hpp"
#include "mdgint.hpp"
#if MDGINT_SIMD_WIDTH > 1
#include "pauli.hpp"
#endif

namespace mdgint {

template <class Real>
static std::vector<Complex> ScalarSmallTwo(Operator op, const Shell& a,
                                           const Shell& b, const Shell& c,
                                           const Shell& d, Accuracy accuracy) {
  const auto full = op == Operator::ScalarCoulombSSLL ? Operator::CoulombSSLL
                                                      : Operator::CoulombSSSS;
  const auto plan = BindPauli<Real>(full, {&a, &b, &c, &d}, accuracy);
  std::vector<Real> spatial(plan.OutputSize() / plan.Components());
  std::vector<std::byte> storage(
      plan.WorkspaceBytes() ? PauliSum(plan.WorkspaceBytes(), 63) : 0);
  std::span<std::byte> work;
  if (plan.WorkspaceBytes()) {
    void* data = storage.data();
    auto size = storage.size();
    if (!std::align(plan.Alignment(), plan.WorkspaceBytes(), data, size))
      throw std::logic_error("Spin-free workspace alignment");
    work = {static_cast<std::byte*>(data), plan.WorkspaceBytes()};
  }
  // Select the I/I coefficient BEFORE CG coupling; retain Extended precision.
  ExecutePauli<Real, true>(plan, spatial, work, WriteMode::Assign);
  std::vector<std::complex<Real>> result(PauliProduct(spatial.size(), 16));
  SpinorTwoTransform<Real>(spatial, a, b, c, d, result);
  if constexpr (std::is_same_v<Real, double>)
    return result;
  return {result.begin(), result.end()};
}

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
  bool reverse = true;
  switch (op) {
    case Operator::GauntSLLS:
      op = Operator::GauntLSSL;
      break;
    case Operator::GauntSLSL:
      op = Operator::GauntLSLS;
      break;
    case Operator::BreitSLLS:
      op = Operator::BreitLSSL;
      break;
    case Operator::BreitSLSL:
      op = Operator::BreitLSLS;
      break;
    default:
      reverse = false;
      break;
  }
  std::array<std::size_t, 4> shape{};
  std::size_t total = 0;
  if (reverse || a.contractions != 1 || b.contractions != 1 ||
      c.contractions != 1 || d.contractions != 1) {
    const ShellBatchView shells{
        ShellRange{std::span(&a, 1), {}}, ShellRange{std::span(&b, 1), {}},
        ShellRange{std::span(&c, 1), {}}, ShellRange{std::span(&d, 1), {}}};
    total = BatchSize(shells, Representation::Spherical, accuracy, true);
    for (std::size_t axis = 0; axis < 4; ++axis) {
      shape[axis] = static_cast<std::size_t>(shells[axis][0].contractions) *
                    SpinorComponents(shells[axis][0].angular);
    }
  }
  const auto evaluate = [&]<typename Real>() {
    if (op == Operator::Coulomb) {
      return SpinorTwoImpl<Real>(a, b, c, d, accuracy);
    }
    if (op == Operator::ScalarCoulombSSLL ||
        op == Operator::ScalarCoulombSSSS) {
      return ScalarSmallTwo<Real>(op, a, b, c, d, accuracy);
    }
    if (op == Operator::CoulombSSLL || op == Operator::CoulombSSSS) {
      return SmallTwoImpl<Real>(op, a, b, c, d, accuracy);
    }
    if (!reverse) {
      return MagneticTwoImpl<Real>(op, a, b, c, d, accuracy);
    }
    // Both pair reversals require conjugation; raw signs/scales are unchanged.
    const auto source = MagneticTwoImpl<Real>(op, b, a, d, c, accuracy);
    std::vector<Complex> result(total);
    const auto [na, nb, nc, nd] = shape;
    for (std::size_t i = 0; i < na; ++i) {
      for (std::size_t j = 0; j < nb; ++j) {
        for (std::size_t k = 0; k < nc; ++k) {
          for (std::size_t l = 0; l < nd; ++l) {
            result[((i * nb + j) * nc + k) * nd + l] =
                std::conj(source[((j * na + i) * nd + l) * nc + k]);
          }
        }
      }
    }
    return result;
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
              if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                                    mdgint::BlasOperation::kNone, first_rows,
                                    scd, sab, Complex(1), left.dense.data(),
                                    sab, kernel.data(), scd,
                                    decltype(Complex(1)){}, target, scd)) {
                throw std::invalid_argument("mdgint BLAS dimensions");
              }
            }
            if (pab > first_rows) {
              if (!mdgint::BlasGemm(
                      mdgint::BlasOperation::kNone,
                      mdgint::BlasOperation::kNone, pab - first_rows, scd, sab,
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
        if (!mdgint::BlasGemm(mdgint::BlasOperation::kNone,
                              mdgint::BlasOperation::kTranspose, count * pab,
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

std::size_t PauliWorkspaceBytes(Operator op,
                                const std::array<ShellShape, 4>& shapes,
                                Accuracy accuracy) {
  const auto query = [&]<class Real>() {
    return MagneticPauli(op)
               ? MakeMagneticPauliShape<Real>(op, shapes, accuracy)
                     .WorkspaceBytes()
               : MakePauliShape<Real>(op, shapes, accuracy).WorkspaceBytes();
  };
  return accuracy.arithmetic == Arithmetic::Extended
             ? query.template operator()<long double>()
             : query.template operator()<double>();
}
PreparedPauli PreparePauli(Operator op, const Shell& a, const Shell& b,
                           const Shell& c, const Shell& d, Accuracy accuracy) {
  const std::array<const Shell*, 4> shells{&a, &b, &c, &d};
  const auto bind = [&]<class Real>() {
    return MagneticPauli(op) ? BindMagneticPauli<Real>(op, shells, accuracy)
                             : BindPauli<Real>(op, shells, accuracy);
  };
  return accuracy.arithmetic == Arithmetic::Extended
             ? bind.template operator()<long double>()
             : bind.template operator()<double>();
}

std::size_t PauliBatchWorkspaceBytes(Operator op,
                                     const std::array<ShellShape, 4>& shapes,
                                     std::size_t tasks, Accuracy accuracy) {
  const auto query = [&]<class Real>() {
    const auto p = MagneticPauli(op)
                       ? MakeMagneticPauliShape<Real>(op, shapes, accuracy)
                       : MakePauliShape<Real>(op, shapes, accuracy);
    (void)PauliProduct(tasks, sizeof(PreparedPauli));
    (void)PauliProduct(PauliProduct(tasks, p.OutputSize()), sizeof(double));
    if (!tasks)
      return std::size_t{0};
#if MDGINT_SIMD_WIDTH > 1
    if constexpr (std::is_same_v<Real, double>)
      if (tasks >= 12 && std::all_of(shapes.begin(), shapes.end(), [](auto x) {
            return x.angular == 0 && x.primitives == 1 && x.contractions == 1;
          }))
        return PauliVectorBatch<MDGINT_SIMD_WIDTH>{std::span(&p, 1)}
            .WorkspaceBytes();
#endif
    return p.WorkspaceBytes();
  };
  return accuracy.arithmetic == Arithmetic::Extended
             ? query.template operator()<long double>()
             : query.template operator()<double>();
}

PauliBatchRequirements QueryPauliBatch(std::span<const PreparedPauli> tasks) {
  auto result = PauliBatchBounds(tasks);
#if MDGINT_SIMD_WIDTH > 1
  // The measured low-angular packet path amortizes preparation at 12 live
  // tasks. Larger angular/contraction matrices retain the configured BLAS
  // implementation.
  bool eligible = result.active_tasks >= 12;
  for (const auto& p : tasks) {
    const auto shape = p.Shape();
    eligible &= shape == std::array<std::size_t, 4>{1, 1, 1, 1};
  }
  if (eligible) {
    const PauliVectorBatch<MDGINT_SIMD_WIDTH> batch{tasks};
    if (batch.Eligible()) {
      result.workspace_bytes = batch.WorkspaceBytes();
      result.simd_width = MDGINT_SIMD_WIDTH;
      result.issued_lanes =
          ((result.active_tasks + MDGINT_SIMD_WIDTH - 1) / MDGINT_SIMD_WIDTH) *
          MDGINT_SIMD_WIDTH;
    }
  }
#endif
  return result;
}
void ComputePauliBatchInto(std::span<const PreparedPauli> tasks,
                           std::span<double> output,
                           std::span<std::byte> workspace, WriteMode mode) {
  const auto requirements = QueryPauliBatch(tasks);
  CheckPauliBatch(tasks, requirements, output, workspace, mode);
#if MDGINT_SIMD_WIDTH > 1
  if (requirements.simd_width) {
    PauliVectorBatch<MDGINT_SIMD_WIDTH>{tasks}.ComputeInto(output, workspace,
                                                           mode);
    return;
  }
#endif
  std::size_t offset = 0;
  for (const auto& p : tasks) {
    p.ComputeInto(output.subspan(offset, p.OutputSize()),
                  workspace.first(p.WorkspaceBytes()), mode);
    offset += p.OutputSize();
  }
}

}  // namespace mdgint
