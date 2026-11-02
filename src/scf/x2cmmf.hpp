#ifndef AUTOQC_SCF_X2CMMF_HPP
#define AUTOQC_SCF_X2CMMF_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>

#include "hamiltonian.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/dirac.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/x2c.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Frozen molecular mean field from a converged full-rank no-pair reference.
// The retained 4C result owns its resources; no new 4C SCF is hidden in Into.
class X2CMMF {
 public:
  using Scalar = std::complex<double>;
  explicit X2CMMF(const SCFResult<Scalar>& reference,
                  GtoBackend backend = GtoBackend::kLibcint,
                  JKAlgorithm algorithm = JKAlgorithm::kDirect)
      : reference_(reference) {
    const auto& mol = reference_.Molecule();
    const auto four = reference_.Frame();
    frame_ = MakeAOFrame(mol.View(), AoRepresentation::kSpinor);
    const auto n = frame_.dimension, square = ArrayMultiply(n, n);
    ArrayRequire(n > 0 && reference_.Report().converged &&
                     !reference_.Report().energy_corrected &&
                     reference_.Channels() == 1 &&
                     four.layout == AOFrameLayout::kRkb &&
                     four.representation == AoRepresentation::kSpinor &&
                     four.dimension == ArrayMultiply(2, n) &&
                     reference_.Report().rank == four.dimension,
                 ArrayErrorCode::kLayout);
    const bool canonical = !std::ranges::is_sorted(reference_.Energies());
    Buffer<std::size_t> columns;
    Buffer<Scalar> packed;
    if (canonical) {
      const auto bytes =
          ArraySizeAdd(ArrayMultiply(n, sizeof(std::size_t)),
                       ArrayMultiply(ArrayMultiply(8, square), sizeof(Scalar)));
      ArrayRequire(bytes <= mol.ResourceOwner()->AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      columns = GtoAllocate<std::size_t>(mol.GetAllocator(), n);
      RkbSCFOrbitals::ElectronicColumnsInto(reference_.Energies(),
                                            .5 / four.small_component_scale,
                                            columns.Span());
    } else {
      (void)RkbSCFOrbitals::ElectronicFirst(reference_.Energies(),
                                            .5 / four.small_component_scale);
    }
    const auto column = [&](std::size_t j) {
      return canonical ? columns.Span()[j] : n + j;
    };
    const auto light_speed = .5 / four.small_component_scale;
    const auto boundary = -light_speed * light_speed;
    for (std::size_t i = 0; i < four.dimension; ++i) {
      const auto occupation = reference_.Occupations()[i];
      ArrayRequire(occupation >= 0 && occupation <= 1 &&
                       (reference_.Energies()[i] > boundary || occupation == 0),
                   ArrayErrorCode::kNumeric);
    }
    data_ = GtoAllocate<Scalar>(mol.GetAllocator(), ArrayMultiply(6, square));
    CopyInto(reference_.Overlap()
                 .SliceAxis(0, NDArraySlice::Range(0, n))
                 .SliceAxis(1, NDArraySlice::Range(0, n)),
             Matrix(0));
    const auto electronic = [&] {
      if (!canonical) {
        return reference_.Coefficients().SliceAxis(
            1, NDArraySlice::Range(n, 2 * n));
      }
      packed =
          GtoAllocate<Scalar>(mol.GetAllocator(), ArrayMultiply(2, square));
      const NDArray<Scalar, 2> output(packed.Span(), {2 * n, n});
      for (std::size_t p = 0; p < 2 * n; ++p) {
        for (std::size_t j = 0; j < n; ++j) {
          output.At({p, j}) = reference_.Coefficients().At({p, column(j)});
        }
      }
      return output.AsConst();
    }();
    {
      X2CWorkspace<Scalar> workspace(n, mol.GetAllocator(),
                                     mol.ResourceOwner()->AvailableBytes());
      workspace.PictureChange(electronic, reference_.Overlap(),
                              reference_.Fock(), Matrix(1), 1e-13, Lift());
    }
    {
      const auto size = SolveWorkspace<Scalar>(n, n);
      auto scalar = GtoAllocate<Scalar>(mol.GetAllocator(), size.scalar);
      auto integer = GtoAllocate<int>(mol.GetAllocator(), size.integer);
      ArrayRequire(
          SolveInto(Lift().SliceAxis(0, NDArraySlice::Range(0, n)),
                    electronic.SliceAxis(0, NDArraySlice::Range(0, n)),
                    Matrix(3), {scalar.Span(), {}, integer.Span()}) == 0,
          ArrayErrorCode::kNumeric);
    }
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      GtoRequest request(backend, GtoOperator::kCoulomb,
                         AoRepresentation::kSpinor);
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      const JKPlan<Scalar> plan(mol.View(), request, algorithm,
                                GtoSymmetry::kS1, mol.GetAllocator(), context);
      JKWorkspace<Scalar> workspace(plan, 1, mol.GetAllocator());
      auto values = GtoAllocate<Scalar>(mol.GetAllocator(), 2 * square);
      const NDArray<Scalar, 2> j(values.Span().first(square), {n, n}),
          k(values.Span().subspan(square), {n, n});
      ArrayRequire(workspace.ExternalPayloadBytes() <=
                       mol.ResourceOwner()->AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      CopyInto(Matrix(3), j);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t q = 0; q < n; ++q) {
          j.At({i, q}) *= reference_.Occupations()[column(q)];
        }
      }
      MatmulInto(j, Matrix(3).Adjoint(), Matrix(2));
      const std::array densities{DensityView<Scalar>{
          frame_, Matrix(2).AsConst(), DensitySymmetry::kHermitian}};
      const std::array outputs{JKOutput<Scalar>{j, k}};
      GetJKInto(workspace, densities, outputs);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t q = 0; q < n; ++q) {
          offset_ += .5 * std::real(Matrix(2).At({i, q}) *
                                    (j.At({q, i}) - k.At({q, i})));
        }
      }
      CopyInto(j, Matrix(1), Scalar{-1}, Scalar{1});
      CopyInto(k, Matrix(1), Scalar{1}, Scalar{1});
    }
    context.Close();
    runtime.Shutdown();
    for (std::size_t i = 0; i < 2 * n; ++i) {
      for (std::size_t q = 0; q < 2 * n; ++q) {
        offset_ -= .5 * std::real(reference_.Density().At({i, q}) *
                                  (reference_.Fock().At({q, i}) -
                                   reference_.Hcore().At({q, i})));
      }
    }
    // Preserve explicit scalar terms in a composed 4C reference as well as
    // the conventional nuclear constant. The old G4/G2 difference omits them.
    double source_energy = NuclearRepulsion(mol.View());
    for (std::size_t p = 0; p < 2 * n; ++p) {
      for (std::size_t q = 0; q < 2 * n; ++q) {
        source_energy += .5 * std::real(reference_.Density().At({q, p}) *
                                        (reference_.Hcore().At({p, q}) +
                                         reference_.Fock().At({p, q})));
      }
    }
    offset_ += reference_.Report().energy - source_energy;
    ArrayRequire(std::isfinite(offset_), ArrayErrorCode::kNumeric);
    BasisHash hash;
    hash.Text("autoqc-frozen-molecular-mean-field-x2c-v1");
    for (auto byte : reference_.Identity()) {
      hash.Byte(byte);
    }
    for (auto value : data_.Span()) {
      hash.Word(std::bit_cast<std::uint64_t>(value.real()));
      hash.Word(std::bit_cast<std::uint64_t>(value.imag()));
    }
    hash.Word(std::bit_cast<std::uint64_t>(offset_));
    identity_ = hash.Finish();
  }
  AOFrame MakeFrame(MoleView mol) const {
    ArrayRequire(mol.state_hash == reference_.Molecule().View().state_hash,
                 ArrayErrorCode::kLayout);
    return frame_;
  }
  BasisDigest Identity(const BasisDigest& method) const {
    BasisHash hash;
    for (auto byte : identity_) {
      hash.Byte(byte);
    }
    for (auto byte : method) {
      hash.Byte(byte);
    }
    return hash.Finish();
  }
  double EnergyOffset() const {
    return offset_;
  }
  NDArray<const Scalar, 2> Density() const& {
    return Matrix(2);
  }
  NDArray<const Scalar, 2> Coefficients() const& {
    return Matrix(3);
  }
  NDArray<const Scalar, 2> Decoupling() const& {
    return Lift();
  }
  template <class Consume>
  void VisitSymmetrySources(Consume&& consume) const {
    const auto n = frame_.dimension;
    consume(Density());
    consume(Decoupling().SliceAxis(0, NDArraySlice::Range(0, n)));
    consume(Decoupling().SliceAxis(0, NDArraySlice::Range(n, 2 * n)));
  }
  void Into(MoleView mol, GtoRequest, NDArray<Scalar, 2> overlap,
            NDArray<Scalar, 2> hcore, NDArray<Scalar, 2>, Allocator,
            ExecutionContext&, std::size_t limit) const {
    (void)MakeFrame(mol);
    for (auto output : {overlap, hcore}) {
      ArrayRequire(!output.IsDistributed() && !output.IsConjugated(),
                   ArrayErrorCode::kLayout);
      CheckJKMoleculeOutput(mol, output);
    }
    ArrayRequire(std::ranges::equal(overlap.shape(), Matrix(0).shape()) &&
                     std::ranges::equal(hcore.shape(), Matrix(1).shape()),
                 ArrayErrorCode::kShape);
    ArrayRequire(ArrayMultiply(ArrayMultiply(2, frame_.dimension),
                               frame_.dimension) <= limit / sizeof(Scalar),
                 ArrayErrorCode::kWorkspace);
    ArrayCheckOutput(overlap, hcore);
    ArrayCheckOutput(hcore, overlap);
    ArrayCheckScratch(data_.Span(), overlap, hcore);
    ArrayCheckScratch(std::span(this, 1), overlap, hcore);
    CopyInto(Matrix(0), overlap);
    CopyInto(Matrix(1), hcore);
  }

 private:
  NDArray<Scalar, 2> Matrix(std::size_t slot) {
    const auto n = frame_.dimension;
    return {data_.Span().subspan(slot * n * n, n * n), {n, n}};
  }
  NDArray<const Scalar, 2> Matrix(std::size_t slot) const {
    const auto n = frame_.dimension;
    return {data_.Span().subspan(slot * n * n, n * n), {n, n}};
  }
  NDArray<Scalar, 2> Lift() {
    const auto n = frame_.dimension;
    return {data_.Span().subspan(4 * n * n), {2 * n, n}};
  }
  NDArray<const Scalar, 2> Lift() const {
    const auto n = frame_.dimension;
    return {data_.Span().subspan(4 * n * n), {2 * n, n}};
  }
  SCFResult<Scalar> reference_;
  AOFrame frame_;
  Buffer<Scalar> data_;
  BasisDigest identity_{};
  double offset_ = 0;
};

template <>
struct TermTraits<OneBody<ElectronSpecies, X2CMMF>> {
  static constexpr bool kValid = true;
  static constexpr bool kPointGroupScalar = true;
  using Species = std::tuple<ElectronSpecies>;
  using Representation = Spinor2C;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_X2CMMF_HPP
