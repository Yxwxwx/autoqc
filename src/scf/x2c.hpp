#ifndef AUTOQC_SCF_X2C_HPP
#define AUTOQC_SCF_X2C_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "hamiltonian.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/jk.hpp"
#include "spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

struct SFX2CReport {
  std::size_t large_rank = 0, small_rank = 0;
};

// One-electron FW decoupling. W is unscaled <p chi|V|p chi>, including SOC
// for complex spinor inputs. This does not add a two-electron picture change.
// Prepared scratch is reusable sequentially; Compute never allocates.
template <LapackScalar T>
class X2CWorkspace {
 public:
  X2CWorkspace(std::size_t n, Allocator allocator,
               std::size_t byte_limit = kMaxAllocation)
      : n_(n) {
    const auto m = ArrayMultiply(2, n);
    ArrayRequire(m <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
                 ArrayErrorCode::kOverflow);
    const auto work = EighWorkspace<T>(m);
    for (int i = 0; i < 4; ++i) {
      memory_.Add(std::array{m, m});
    }
    memory_.Add(std::array{work.scalar});
    real_count_ = ArraySizeAdd(work.real, m);
    memory_.Add(std::array{n, n});
    ArrayRequire(Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
    data_ = GtoAllocate<T>(allocator, memory_.elements);
    real_ = GtoAllocate<double>(allocator, real_count_);
  }
  ~X2CWorkspace() = default;
  X2CWorkspace(const X2CWorkspace&) = delete;
  X2CWorkspace& operator=(const X2CWorkspace&) = delete;
  std::size_t Bytes() const {
    return ArraySizeAdd(ArraySizeAdd(sizeof(*this), memory_.Bytes()),
                        ArrayMultiply(real_count_, sizeof(double)));
  }
  SFX2CReport Compute(NDArray<const T, 2> s, NDArray<const T, 2> t,
                      NDArray<const T, 2> v, NDArray<const T, 2> w,
                      NDArray<T, 2> output,
                      double light_speed = 137.03599967994,
                      double metric_cutoff = 1e-13,
                      std::optional<NDArray<T, 2>> retained_overlap = {}) {
    ArrayRequire(std::isfinite(light_speed) && light_speed > 0 &&
                     std::isfinite(4 * light_speed * light_speed) &&
                     std::isfinite(metric_cutoff) && metric_cutoff > 0 &&
                     metric_cutoff < 1,
                 ArrayErrorCode::kNumeric);
    const std::array shape{n_, n_};
    for (auto input : {s, t, v, w}) {
      ArrayRequire(
          !input.IsDistributed() && std::ranges::equal(input.shape(), shape),
          ArrayErrorCode::kLayout);
      CheckHermitian(input);
      ArrayCheckScratch(data_.Span(), input);
      ArrayCheckScratch(real_.Span(), input);
    }
    ArrayRequire(!output.IsDistributed() && !output.IsConjugated() &&
                     std::ranges::equal(output.shape(), shape),
                 ArrayErrorCode::kLayout);
    ArrayCheckOutput(output, s, t, v, w);
    ArrayCheckScratch(data_.Span(), output);
    ArrayCheckScratch(real_.Span(), output);
    ArrayCheckScratch(std::span(this, 1), output);
    bool overwrite_s = false;
    if (retained_overlap) {
      const auto retained = *retained_overlap;
      ArrayRequire(!retained.IsDistributed() && !retained.IsConjugated() &&
                       std::ranges::equal(retained.shape(), shape),
                   ArrayErrorCode::kLayout);
      ArrayCheckOutput(retained, t, v, w, output);
      ArrayCheckScratch(data_.Span(), retained);
      ArrayCheckScratch(real_.Span(), retained);
      ArrayCheckScratch(std::span(this, 1), retained);
      overwrite_s = retained.data() == s.data() &&
                    std::ranges::equal(retained.strides(), s.strides());
      if (!overwrite_s) {
        ArrayCheckOutput(retained, s);
      }
    }
    if (!n_) {
      return {};
    }

    BlasThreadScope scope(1);
    const auto m = 2 * n_;
    auto a = Matrix(0, m), b = Matrix(1, m);
    auto c = Matrix(2, m), d = Matrix(3, m);
    const auto real_work = real_.Size() - m;
    const LapackWorkspace<T> lapack{Part(4), real_.Span().first(real_work), {}};
    const auto values = real_.Span().subspan(real_work, m);
    // Preserve the established full-rank path; only ambiguous spectra need
    // separate large/small cutoffs and rank discovery.
    FillInto(a, T{});
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < n_; ++j) {
        a.At({i, j}) = s.At({i, j});
        a.At({i + n_, j + n_}) = 2. * t.At({i, j});
      }
    }
    const NDArray<double, 1> metric_values(values, {m});
    ArrayRequire(EighInto(a, metric_values, b, lapack) == 0,
                 ArrayErrorCode::kNumeric);
    const bool full_rank =
        std::isfinite(metric_values.At({m - 1})) && metric_values.At({0}) > 0 &&
        metric_values.At({0}) > metric_cutoff * metric_values.At({m - 1});
    if (full_rank) {
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
          c.At({i, j}) = b.At({i, j}) / std::sqrt(metric_values.At({j}));
        }
      }
    } else {
      FillInto(c, T{});
    }
    // Each block has its own relative cutoff; their numerical scales differ.
    const auto whiten = [&](NDArray<const T, 2> metric, double scale,
                            std::size_t row, std::size_t column) {
      auto input = Matrix(0, n_), vectors = Matrix(1, n_);
      const NDArray<double, 1> eigenvalues(values.first(n_), {n_});
      CopyInto(metric, input, T(scale));
      ArrayRequire(EighInto(input, eigenvalues, vectors, lapack) == 0,
                   ArrayErrorCode::kNumeric);
      const double maximum = eigenvalues.At({n_ - 1});
      ArrayRequire(std::isfinite(maximum) && maximum > 0 &&
                       eigenvalues.At({0}) >= -metric_cutoff * maximum,
                   ArrayErrorCode::kNumeric);
      std::size_t rank = 0;
      for (std::size_t j = 0; j < n_; ++j) {
        if (eigenvalues.At({j}) <= metric_cutoff * maximum) {
          continue;
        }
        for (std::size_t i = 0; i < n_; ++i) {
          c.At({row + i, column + rank}) =
              vectors.At({i, j}) / std::sqrt(eigenvalues.At({j}));
        }
        ++rank;
      }
      return rank;
    };
    const auto nl = full_rank ? n_ : whiten(s, 1., 0, 0);
    const auto ns = full_rank ? n_ : whiten(t, 2., n_, nl);
    const auto rank = nl + ns;
    ArrayRequire(
        nl > 0 && ns > 0 && (retained_overlap || (nl == n_ && ns == n_)),
        ArrayErrorCode::kNumeric);
    const auto transform = c.SliceAxis(1, NDArraySlice::Range(0, rank));
    const NDArray<double, 1> spectrum(values.first(rank), {rank});
    // Balance small coordinates by 2c: metric diag(S,2T), avoiding a
    // light-speed-dependent deletion of valid small-component directions.
    const auto fill_hamiltonian = [&] {
      for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t j = 0; j < n_; ++j) {
          a.At({i, j}) = v.At({i, j});
          a.At({i, j + n_}) = a.At({i + n_, j}) =
              2 * light_speed * t.At({i, j});
          a.At({i + n_, j + n_}) =
              w.At({i, j}) - 4 * light_speed * light_speed * t.At({i, j});
        }
      }
    };
    fill_hamiltonian();
    auto product = View(3, m, rank);
    MatmulInto(a, transform, product);
    auto h = View(0, rank, rank), vectors = View(1, rank, rank);
    MatmulInto(transform.Adjoint(), product, h);
    ArrayRequire(EighInto(h, spectrum, vectors, lapack) == 0,
                 ArrayErrorCode::kNumeric);
    const auto boundary = -light_speed * light_speed;
    for (std::size_t i = 0; i < rank; ++i) {
      ArrayRequire(std::isfinite(spectrum.At({i})) &&
                       (i < ns ? spectrum.At({i}) < boundary
                               : spectrum.At({i}) > boundary),
                   ArrayErrorCode::kNumeric);
    }
    MatmulInto(transform, vectors, product);
    // Rayleigh projection avoids subtracting rest-mass-scale eigenvalues.
    fill_hamiltonian();
    const auto electronic = product.SliceAxis(1, NDArraySlice::Range(ns, rank));
    auto projected = View(2, m, nl);
    MatmulInto(a, electronic, projected);
    MatmulInto(electronic.Adjoint(), projected, View(5, nl, nl));
    const auto cl = electronic.SliceAxis(0, NDArraySlice::Range(0, n_));
    a = View(0, nl, n_);
    b = View(1, nl, nl);
    c = Matrix(2, n_);
    CopyInto(s, c);
    MatmulInto(cl.Adjoint(), c, a);
    MatmulInto(a, cl, b);
    // R=(CL^T S CL)^(-1/2) CL^T S; reduced H=R^T H_e R and S=R^T R.
    const NDArray<double, 1> small_values(values.first(nl), {nl});
    c = View(2, nl, nl);
    ArrayRequire(EighInto(b, small_values, c, lapack) == 0,
                 ArrayErrorCode::kNumeric);
    RequirePositive(small_values, metric_cutoff);
    d = View(3, nl, nl);
    for (std::size_t i = 0; i < nl; ++i) {
      for (std::size_t j = 0; j < nl; ++j) {
        d.At({i, j}) = c.At({i, j}) / std::sqrt(small_values.At({j}));
      }
    }
    MatmulInto(d, c.Adjoint(), b);
    d = View(3, nl, n_);
    MatmulInto(b, a, d);
    c = View(2, nl, n_);
    MatmulInto(View(5, nl, nl), d, c);
    b = Matrix(1, n_);
    MatmulInto(d.Adjoint(), c, b);
    CheckHermitian(b.AsConst());
    a = Matrix(0, n_);
    if (retained_overlap && nl != n_) {
      MatmulInto(d.Adjoint(), d, a);
      CheckHermitian(a.AsConst());
    }
    CopyInto(b, output);
    if (retained_overlap) {
      if (nl != n_) {
        CopyInto(a, *retained_overlap);
      } else if (!overwrite_s) {
        CopyInto(s, *retained_overlap);
      }
    }
    return {nl, ns};
  }

  // Full-rank FW picture change O2 = U^dagger O4 U for a caller-selected
  // electronic branch C: C^dagger M4 C = I. C and M4 use the same physical
  // RKB coordinates (including small-component scaling); no 2c rescaling or
  // occupied-state selection is implicit. Large-component rank loss rejects.
  // Optional lift receives U (4c rows, 2c columns) for C4=U*C2. Both outputs
  // are caller-owned and disjoint; scratch capacity and allocation stay fixed.
  // All inputs are borrowed; scratch is reused and output publishes on success.
  void PictureChange(NDArray<const T, 2> coefficients,
                     NDArray<const T, 2> metric, NDArray<const T, 2> op,
                     NDArray<T, 2> output, double metric_cutoff = 1e-13,
                     std::optional<NDArray<T, 2>> lift = std::nullopt) {
    const auto m = ArrayMultiply(2, n_);
    ArrayRequire(
        std::isfinite(metric_cutoff) && metric_cutoff > 0 && metric_cutoff < 1,
        ArrayErrorCode::kNumeric);
    ArrayRequire(
        !coefficients.IsDistributed() &&
            std::ranges::equal(coefficients.shape(), std::array{m, n_}),
        ArrayErrorCode::kLayout);
    for (auto input : {metric, op}) {
      ArrayRequire(!input.IsDistributed() &&
                       std::ranges::equal(input.shape(), std::array{m, m}),
                   ArrayErrorCode::kLayout);
      CheckHermitian(input);
    }
    ArrayRequire(!output.IsDistributed() && !output.IsConjugated() &&
                     std::ranges::equal(output.shape(), std::array{n_, n_}),
                 ArrayErrorCode::kLayout);
    ArrayCheckOutput(output, coefficients, metric, op);
    for (auto input : {coefficients, metric, op, output.AsConst()}) {
      ArrayCheckScratch(data_.Span(), input);
      ArrayCheckScratch(real_.Span(), input);
    }
    ArrayCheckScratch(std::span(this, 1), output);
    if (lift) {
      ArrayRequire(!lift->IsDistributed() && !lift->IsConjugated() &&
                       std::ranges::equal(lift->shape(), std::array{m, n_}),
                   ArrayErrorCode::kLayout);
      ArrayCheckOutput(*lift, coefficients, metric, op, output);
      ArrayCheckScratch(data_.Span(), *lift);
      ArrayCheckScratch(real_.Span(), *lift);
      ArrayCheckScratch(std::span(this, 1), *lift);
    }
    if (!n_) {
      return;
    }
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n_; ++j) {
        ArrayRequire(std::isfinite(std::abs(coefficients.At({i, j}))),
                     ArrayErrorCode::kNumeric);
      }
    }
    BlasThreadScope scope(1);
    auto selected = View(0, m, n_);
    auto pencil = Matrix(1, m), observable = Matrix(2, m);
    CopyInto(coefficients, selected);
    CopyInto(metric, pencil);
    CopyInto(op, observable);
    PublishPictureChange(output, metric_cutoff, lift);
  }

  // Decouple a physical RKB model Fock without a molecular SCF iteration.
  // Full balanced metric rank and a separated Dirac gap are required.
  void Decouple(NDArray<const T, 2> metric, NDArray<const T, 2> fock,
                NDArray<T, 2> output, NDArray<T, 2> lift,
                double light_speed = 137.03599967994,
                double metric_cutoff = 1e-13) {
    const auto m = ArrayMultiply(2, n_);
    ArrayRequire(std::isfinite(light_speed) && light_speed > 0 &&
                     std::isfinite(metric_cutoff) && metric_cutoff > 0 &&
                     metric_cutoff < 1,
                 ArrayErrorCode::kNumeric);
    for (auto input : {metric, fock}) {
      ArrayRequire(!input.IsDistributed() &&
                       std::ranges::equal(input.shape(), std::array{m, m}),
                   ArrayErrorCode::kLayout);
      CheckHermitian(input);
      ArrayCheckScratch(data_.Span(), input);
      ArrayCheckScratch(real_.Span(), input);
    }
    ArrayRequire(!output.IsDistributed() && !output.IsConjugated() &&
                     !lift.IsDistributed() && !lift.IsConjugated() &&
                     std::ranges::equal(output.shape(), std::array{n_, n_}) &&
                     std::ranges::equal(lift.shape(), std::array{m, n_}),
                 ArrayErrorCode::kLayout);
    ArrayCheckOutput(output, metric, fock, lift);
    ArrayCheckOutput(lift, metric, fock, output);
    for (auto target : {output, lift}) {
      ArrayCheckScratch(data_.Span(), target);
      ArrayCheckScratch(real_.Span(), target);
      ArrayCheckScratch(std::span(this, 1), target);
    }
    if (!n_) {
      return;
    }
    BlasThreadScope scope(1);
    auto a = Matrix(0, m), vectors = Matrix(1, m);
    auto transform = Matrix(2, m), product = Matrix(3, m);
    const auto real_work = real_.Size() - m;
    const LapackWorkspace<T> lapack{Part(4), real_.Span().first(real_work), {}};
    const NDArray<double, 1> values(real_.Span().subspan(real_work, m), {m});
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < m; ++j) {
        a.At({i, j}) = metric.At({i, j}) * (i < n_ ? 1. : 2 * light_speed) *
                       (j < n_ ? 1. : 2 * light_speed);
      }
    }
    ArrayRequire(EighInto(a, values, vectors, lapack) == 0,
                 ArrayErrorCode::kNumeric);
    RequirePositive(values, metric_cutoff);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < m; ++j) {
        transform.At({i, j}) = vectors.At({i, j}) *
                               (i < n_ ? 1. : 2 * light_speed) /
                               std::sqrt(values.At({j}));
      }
    }
    MatmulInto(fock, transform, product);
    MatmulInto(transform.Adjoint(), product, a);
    ArrayRequire(EighInto(a, values, vectors, lapack) == 0,
                 ArrayErrorCode::kNumeric);
    const auto boundary = -light_speed * light_speed;
    ArrayRequire(std::isfinite(boundary), ArrayErrorCode::kNumeric);
    for (std::size_t i = 0; i < m; ++i) {
      ArrayRequire(
          std::isfinite(values.At({i})) &&
              (i < n_ ? values.At({i}) < boundary : values.At({i}) > boundary),
          ArrayErrorCode::kNumeric);
    }
    MatmulInto(transform, vectors, product);
    CopyInto(product.SliceAxis(1, NDArraySlice::Range(n_, m)), View(0, m, n_));
    CopyInto(metric, Matrix(1, m));
    CopyInto(fock, Matrix(2, m));
    PublishPictureChange(output, metric_cutoff, lift);
  }

 private:
  void PublishPictureChange(NDArray<T, 2> output, double metric_cutoff,
                            std::optional<NDArray<T, 2>> lift) {
    const auto m = 2 * n_;
    auto selected = View(0, m, n_);
    auto pencil = Matrix(1, m), observable = Matrix(2, m);
    const auto square = n_ * n_;
    // The unused half of slot 0 holds two matrices; conjugated/strided inputs
    // also use only the existing workspace capacity.
    NDArray<T, 2> a(Part(0).subspan(2 * square, square), {n_, n_});
    NDArray<T, 2> b(Part(0).subspan(3 * square, square), {n_, n_});
    auto product = View(3, m, n_);
    MatmulInto(pencil, selected, product);
    MatmulInto(selected.Adjoint(), product, a);
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < n_; ++j) {
        const auto defect = std::abs(a.At({i, j}) - T(i == j ? 1. : 0.));
        ArrayRequire(std::isfinite(defect) && defect <= 1e-9,
                     ArrayErrorCode::kNumeric);
      }
    }
    const auto large = selected.SliceAxis(0, NDArraySlice::Range(0, n_));
    const auto overlap = pencil.SliceAxis(0, NDArraySlice::Range(0, n_))
                             .SliceAxis(1, NDArraySlice::Range(0, n_));
    MatmulInto(large.Adjoint(), overlap, b);
    MatmulInto(b, large, a);
    auto vectors = Matrix(1, n_);
    const auto real_work = real_.Size() - m;
    const LapackWorkspace<T> lapack{Part(4), real_.Span().first(real_work), {}};
    const NDArray<double, 1> values(real_.Span().subspan(real_work, n_), {n_});
    ArrayRequire(EighInto(a, values, vectors, lapack) == 0,
                 ArrayErrorCode::kNumeric);
    RequirePositive(values, metric_cutoff);
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < n_; ++j) {
        a.At({i, j}) = vectors.At({i, j}) / std::sqrt(values.At({j}));
      }
    }
    auto inverse_root = Matrix(3, n_), polar = Matrix(5, n_);
    MatmulInto(a, vectors.Adjoint(), inverse_root);
    // U = C (CL^dagger S CL)^(-1/2) CL^dagger S avoids forming CL^-1.
    MatmulInto(inverse_root, b, polar);
    MatmulInto(observable, selected, product);
    MatmulInto(selected.Adjoint(), product, a);
    MatmulInto(a, polar, b);
    MatmulInto(polar.Adjoint(), b, vectors);
    CheckHermitian(vectors.AsConst());
    if (lift) {
      MatmulInto(selected, polar, product);
    }
    CopyInto(vectors, output);
    if (lift) {
      CopyInto(product, *lift);
    }
  }

  static void CheckHermitian(NDArray<const T, 2> a) {
    // Integral/congruence roundoff is set by the whole matrix, including
    // when a particular off-diagonal entry vanishes by symmetry.
    double scale = 0, defect = 0;
    for (std::size_t i = 0; i < a.shape()[0]; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const auto x = a.At({i, j}), y = ArrayConjugate(a.At({j, i}));
        const auto difference = std::abs(x - y);
        ArrayRequire(std::isfinite(std::abs(x)) && std::isfinite(std::abs(y)) &&
                         std::isfinite(difference),
                     ArrayErrorCode::kNumeric);
        scale = std::max({scale, std::abs(x), std::abs(y)});
        defect = std::max(defect, difference);
      }
    }
    ArrayRequire(defect <= 1e-11 * std::max(1., scale),
                 ArrayErrorCode::kNumeric);
  }
  static void RequirePositive(NDArray<double, 1> values, double cutoff) {
    ArrayRequire(std::isfinite(values.At({values.Size() - 1})) &&
                     values.At({0}) > cutoff * values.At({values.Size() - 1}) &&
                     values.At({0}) > 0,
                 ArrayErrorCode::kNumeric);
  }
  std::span<T> Part(std::size_t slot) {
    return memory_.Bind(data_.Span(), slot);
  }
  NDArray<T, 2> View(std::size_t slot, std::size_t rows, std::size_t cols) {
    return {Part(slot).first(ArrayMultiply(rows, cols)), {rows, cols}};
  }
  NDArray<T, 2> Matrix(std::size_t slot, std::size_t n) {
    return View(slot, n, n);
  }
  std::size_t n_;
  TensorMemoryPlan<T, 6> memory_;
  Buffer<T> data_;
  std::size_t real_count_ = 0;
  Buffer<double> real_;
};

using SFX2CWorkspace = X2CWorkspace<double>;

// Value policy usable independently or as RHF/UHF/ROHF/GHF::Run(policy).
// Electron-electron integrals remain in the original contracted AO space.
struct X2COneBodyOptions {
  double light_speed = 137.03599967994;
  bool uncontract = true;
};
// Scalar policies permit determinant-preserving spin-space embeddings.
struct SFX2C1ePolicy {};

template <X2COneBodyOptions options = X2COneBodyOptions{}>
struct SFX2C1e : SFX2C1ePolicy {
  static_assert(options.light_speed > 0 &&
                options.light_speed <= std::numeric_limits<double>::max() / 4 /
                                           options.light_speed);
  static constexpr auto kOptions = options;
  static constexpr auto kLightSpeed = options.light_speed;
  static constexpr auto kUncontract = options.uncontract;
  double metric_cutoff = 1e-13;
  BasisDigest Identity(const BasisDigest& method) const {
    BasisHash hash;
    hash.Text("autoqc-sfx2c1e-primitive-fw-v1");
    for (auto byte : method) {
      hash.Byte(byte);
    }
    hash.Word(std::bit_cast<std::uint64_t>(kLightSpeed));
    hash.Word(std::bit_cast<std::uint64_t>(metric_cutoff));
    hash.Word(kUncontract);
    return hash.Finish();
  }
  // One-time integral preparation; allocator controls metadata and payloads.
  void Into(MoleView molecule, GtoRequest request, NDArray<double, 2> overlap,
            NDArray<double, 2> hcore, NDArray<double, 2>, Allocator allocator,
            ExecutionContext& context, std::size_t byte_limit) const {
    PrepareInto(molecule, request, overlap, hcore, allocator, context,
                byte_limit);
  }

 protected:
  template <LapackScalar T, class Correction = std::nullptr_t,
            class Screening = std::nullptr_t>
  void PrepareInto(MoleView molecule, GtoRequest request, NDArray<T, 2> overlap,
                   NDArray<T, 2> hcore, Allocator allocator,
                   ExecutionContext& context, std::size_t byte_limit,
                   Correction correction = nullptr,
                   Screening screening = nullptr) const {
    constexpr bool kSpinor = std::is_same_v<T, std::complex<double>>;
    constexpr auto kRepresentation =
        kSpinor ? AoRepresentation::kSpinor : AoRepresentation::kSpherical;
    constexpr std::size_t kAoIndex = kSpinor ? 2 : 1;
    const auto n = MakeAOFrame(molecule, kRepresentation).dimension;
    const std::array shape{n, n};
    ArrayRequire(request.representation == kRepresentation &&
                     std::isfinite(kLightSpeed) && kLightSpeed > 0 &&
                     std::isfinite(4 * kLightSpeed * kLightSpeed) &&
                     std::isfinite(metric_cutoff) && metric_cutoff > 0 &&
                     metric_cutoff < 1,
                 ArrayErrorCode::kLayout);
    for (auto output : {overlap, hcore}) {
      ArrayRequire(!output.IsDistributed() && !output.IsConjugated() &&
                       std::ranges::equal(output.shape(), shape),
                   ArrayErrorCode::kLayout);
      ArrayCheckOutput(output);
      ArrayCheckScratch(std::span(this, 1), output);
      CheckJKMoleculeOutput(molecule, output);
    }
    ArrayCheckOutput(overlap, hcore);
    const auto fixed = ArrayMultiply(ArrayMultiply(n, n), 2 * sizeof(T));
    const auto limit =
        std::min(byte_limit, MoleMemoryBytes(molecule.max_memory));
    ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
    BudgetAllocator budget(allocator, limit - fixed);
    PmrResource resource(budget.GetAllocator());
    std::pmr::vector<BasisData> payloads(&resource);
    std::pmr::vector<BasisView> bases(&resource);
    std::optional<Mole> primitive;
    if constexpr (kUncontract) {
      payloads.reserve(molecule.bases.size());
      bases.reserve(molecule.bases.size());
      for (auto basis : molecule.bases) {
        auto data = BasisData::Uncontract(basis, budget.GetAllocator());
        if (!data) {
          throw std::bad_alloc{};
        }
        payloads.push_back(std::move(data).Value());
        bases.push_back(payloads.back().View());
      }
      primitive.emplace(molecule.assignments, bases, molecule.centers,
                        molecule.charge, LengthUnit::kBohr,
                        budget.GetAllocator(), molecule.max_memory);
    }
    const auto source = [&] {
      if constexpr (kUncontract) {
        return primitive->View();
      } else {
        return molecule;
      }
    }();
    const auto m = MakeAOFrame(source, kRepresentation).dimension;
    constexpr bool kScreened = !std::is_same_v<Screening, std::nullptr_t>;
    auto matrices =
        GtoAllocate<T>(budget.GetAllocator(),
                       ArrayMultiply(kScreened ? 6 : 5, ArrayMultiply(m, m)));
    const auto matrix = [&](std::size_t slot) {
      return NDArray<T, 2>(matrices.Span().subspan(slot * m * m, m * m),
                           {m, m});
    };
    const std::array ops{
        GtoOperator::kOverlap, GtoOperator::kKinetic, GtoOperator::kNuclear,
        kSpinor ? GtoOperator::kSmallNuclear : GtoOperator::kScalarPNuclearP};
    const std::array inputs{source};
    for (auto op : ops) {
      request.op = op;
      const auto capability = QueryGto(request, inputs);
      ArrayRequire(capability.support == GtoSupport::kNative ||
                       capability.support == GtoSupport::kAdapted,
                   ArrayErrorCode::kBackend);
    }
    for (std::size_t i = 0; i < ops.size(); ++i) {
      request.op = ops[i];
      const GtoPlan plan(request, source, GtoSymmetry::kS1,
                         budget.GetAllocator());
      const auto external = plan.ExternalMemory();
      const auto reserved = ArraySizeAdd(external.packing_payload_bytes,
                                         external.batch_payload_bytes);
      const auto live = ArraySizeAdd(fixed, budget.Stats().live_bytes);
      ArrayRequire(live <= limit && reserved <= limit - live,
                   ArrayErrorCode::kWorkspace);
      BudgetAllocator execution(budget.GetAllocator(), limit - live - reserved);
      const auto output = matrix(i);
      plan.Into(source, output.AsDynamic(), execution.GetAllocator(), context);
    }
    if constexpr (kScreened) {
      // The output slot temporarily holds We; Ve must survive the FW solve.
      screening(source, matrix(5), matrix(4), budget, limit - fixed);
      CopyInto(matrix(5), matrix(2), T{1}, T{1});
      CopyInto(matrix(4), matrix(3), T{1}, T{1});
    }
    {
      X2CWorkspace<T> workspace(m, budget.GetAllocator(),
                                limit - fixed - budget.Stats().live_bytes);
      const auto report =
          workspace.Compute(matrix(0).AsConst(), matrix(1).AsConst(),
                            matrix(2).AsConst(), matrix(3).AsConst(), matrix(4),
                            kLightSpeed, metric_cutoff, matrix(0));
      // shortcut: primitive large-space rank loss needs a matching projected
      // JK AO map; reject until that map is explicit.
      ArrayRequire(!kUncontract || report.large_rank == m,
                   ArrayErrorCode::kLayout);
    }
    if constexpr (kScreened) {
      // SAP-X2C eq. 22 subtracts the bare, not picture-changed, Ve.
      CopyInto(matrix(5), matrix(4), T{-1}, T{1});
    }
    if constexpr (!std::is_same_v<Correction, std::nullptr_t>) {
      correction(source, matrix(4), matrix(1), budget, limit - fixed);
    }
    if constexpr (!kUncontract) {
      CopyInto(matrix(0), overlap);
      CopyInto(matrix(4), hcore);
      return;
    }
    auto map_data = GtoAllocate<T>(budget.GetAllocator(),
                                   ArrayMultiply(2, ArrayMultiply(m, n)));
    NDArray<T, 2> map(map_data.Span().first(m * n), {m, n});
    NDArray<T, 2> scratch(map_data.Span().subspan(m * n), {m, n});
    FillInto(map, T{});
    const auto counts = molecule.layout.counts;
    auto coefficients =
        GtoAllocate<double>(budget.GetAllocator(),
                            ArrayMultiply(counts.max_nprim, counts.max_nctr));
    for (std::size_t i = 0; i < molecule.layout.shells.size(); ++i) {
      const auto instance = molecule.layout.shells[i];
      const auto basis = molecule.bases[instance.basis_slot];
      const auto shell = basis.shells[instance.radial_shell];
      auto weights = coefficients.Span().first(shell.nprim * shell.nctr);
      NormalizeRadialCoefficientsInto(basis, instance.radial_shell, weights);
      for (std::size_t p = 0; p < shell.nprim; ++p) {
        bool found = false, active = false;
        for (std::size_t c = 0; c < shell.nctr; ++c) {
          active |= weights[c * shell.nprim + p] != 0;
        }
        if (!active) {
          continue;
        }
        for (std::size_t j = source.layout.atom_shell_offsets[instance.center];
             j < source.layout.atom_shell_offsets[instance.center + 1]; ++j) {
          const auto target = source.layout.shells[j];
          const auto target_basis = source.bases[target.basis_slot];
          const auto radial = target_basis.shells[target.radial_shell];
          if (radial.l != shell.l ||
              target_basis.exponents[radial.exponent_offset] !=
                  basis.exponents[shell.exponent_offset + p]) {
            continue;
          }
          std::array<double, 1> norm;
          NormalizeRadialCoefficientsInto(target_basis, target.radial_shell,
                                          norm);
          const auto angular = AngularSize(shell.l, kRepresentation);
          for (std::size_t c = 0; c < shell.nctr; ++c) {
            for (std::size_t a = 0; a < angular; ++a) {
              map.At({source.layout.ao_loc[kAoIndex][j] + a,
                      molecule.layout.ao_loc[kAoIndex][i] + c * angular + a}) +=
                  weights[c * shell.nprim + p] / norm[0];
            }
          }
          found = true;
          break;
        }
        ArrayRequire(found, ArrayErrorCode::kLayout);
      }
    }
    auto result = GtoAllocate<T>(budget.GetAllocator(),
                                 ArrayMultiply(2, ArrayMultiply(n, n)));
    NDArray<T, 2> prepared_s(result.Span().first(n * n), {n, n});
    NDArray<T, 2> prepared_h(result.Span().subspan(n * n), {n, n});
    MatmulInto(matrix(0), map, scratch);
    MatmulInto(map.Adjoint(), scratch, prepared_s);
    MatmulInto(matrix(4), map, scratch);
    MatmulInto(map.Adjoint(), scratch, prepared_h);
    CopyInto(prepared_s, overlap);
    CopyInto(prepared_h, hcore);
  }
};

// One-electron spin-orbit X2C; electron-electron picture change is separate.
template <X2COneBodyOptions options = X2COneBodyOptions{}>
struct X2C1e : private SFX2C1e<options> {
  using Base = SFX2C1e<options>;
  using Base::kLightSpeed;
  using Base::kOptions;
  using Base::kUncontract;
  using Base::metric_cutoff;
  AOFrame MakeFrame(MoleView molecule) const {
    return AoSpace<ElectronSpecies, Spinor2C,
                   std::complex<double>>::FromMolecule(molecule)
        .Frame();
  }

  BasisDigest Identity(const BasisDigest& method) const {
    BasisHash hash;
    hash.Text("autoqc-spinor-x2c1e-fw-v1");
    for (auto byte : Base::Identity(method)) {
      hash.Byte(byte);
    }
    return hash.Finish();
  }
  void Into(MoleView molecule, GtoRequest request,
            NDArray<std::complex<double>, 2> overlap,
            NDArray<std::complex<double>, 2> hcore,
            NDArray<std::complex<double>, 2>, Allocator allocator,
            ExecutionContext& context, std::size_t byte_limit) const {
    this->template PrepareInto<>(molecule, request, overlap, hcore, allocator,
                                 context, byte_limit);
  }

 protected:
  using Base::PrepareInto;
};

template <X2COneBodyOptions options>
struct TermTraits<OneBody<ElectronSpecies, SFX2C1e<options>>> {
  static constexpr bool kValid = true;
  static constexpr bool kPointGroupScalar = true;
  using Species = std::tuple<ElectronSpecies>;
  using Representation = SpatialAo;
};
template <X2COneBodyOptions options>
struct TermTraits<OneBody<ElectronSpecies, X2C1e<options>>> {
  static constexpr bool kValid = true;
  static constexpr bool kPointGroupScalar = true;
  using Species = std::tuple<ElectronSpecies>;
  using Representation = Spinor2C;
};

}  // namespace autoqc
#endif
