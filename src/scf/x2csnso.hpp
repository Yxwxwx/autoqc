#ifndef AUTOQC_SCF_X2CSNSO_HPP
#define AUTOQC_SCF_X2CSNSO_HPP

#include <algorithm>
#include <array>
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
#include "scf/jk.hpp"
#include "scf/x2c.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

enum class SNSOScheme : std::uint8_t { kBoettger, kDC, kDCB, kRowDependent };

// Boettger (2000); Ehrman et al., JCTC 19, 5785 (2023), eqs. 4-6/table 2.
template <SNSOScheme scheme>
constexpr double SNSOParameter(std::uint32_t l, std::uint32_t charge) {
  static_assert(scheme <= SNSOScheme::kRowDependent);
  ArrayRequire(charge > 0 && charge <= 118, ArrayErrorCode::kLayout);
  const double angular = l;
  const double original = angular * (angular + 1) * (2 * angular + 1) / 3;
  if constexpr (scheme == SNSOScheme::kBoettger) {
    return original;
  } else {
    if (l > 3) {
      return original + (scheme == SNSOScheme::kDC ? 0 : angular);
    }
    if constexpr (scheme == SNSOScheme::kDC) {
      return std::array{0., 2.32, 10.64, 28.38}[l];
    } else if constexpr (scheme == SNSOScheme::kDCB) {
      return std::array{0., 2.97, 11.93, 29.84}[l];
    } else {
      constexpr std::array<std::uint32_t, 6> starts{3, 11, 19, 37, 55, 87};
      constexpr std::array<std::array<double, 4>, 7> values{
          {{0., 2.97, 11.93, 29.84},
           {0., 2.80, 11.93, 29.84},
           {0., 2.95, 11.93, 29.84},
           {0., 3.09, 11.49, 29.84},
           {0., 3.02, 11.91, 29.84},
           {0., 2.85, 12.31, 30.61},
           {0., 2.85, 12.31, 30.61}}};
      std::size_t row = 0;
      while (row < starts.size() && charge >= starts[row]) {
        ++row;
      }
      return values[row][l];
    }
  }
}

// Complex scalar count: two angular unitaries and two contraction-pair panels.
// Full native spinor shells, complete nuclear charges; non-s ghosts/ECP reject.
inline std::size_t SNSOWorkspace(MoleView molecule) {
  const std::array inputs{molecule};
  ValidateGtoInputs(inputs);
  const auto offsets = molecule.layout.ao_loc[2];
  ArrayRequire(
      offsets.size() == ArraySizeAdd(molecule.layout.shells.size(), 1) &&
          offsets[0] == 0,
      ArrayErrorCode::kLayout);
  std::size_t largest = 0, expected = 0, index = 0;
  for (const auto instance : molecule.layout.shells) {
    const auto shell =
        molecule.bases[instance.basis_slot].shells[instance.radial_shell];
    ArrayRequire(shell.l <= 24, ArrayErrorCode::kLayout);
    const auto width = SpinorAngularSize(shell.l);
    expected = ArraySizeAdd(expected, ArrayMultiply(width, shell.nctr));
    ArrayRequire(offsets[++index] == expected, ArrayErrorCode::kLayout);
    if (shell.l != 0) {
      const auto charge = molecule.centers[instance.center].charge;
      ArrayRequire(
          charge > 0 && charge == molecule.assignments[instance.center].element,
          ArrayErrorCode::kLayout);
      largest = std::max(largest, width);
    }
  }
  ArrayRequire(expected == molecule.layout.counts.nao[2],
               ArrayErrorCode::kLayout);
  (void)GtoInteger(expected);
  const auto count = ArrayMultiply(4, ArrayMultiply(largest, largest));
  (void)ArrayMultiply(count, sizeof(std::complex<double>));
  return count;
}

// In-place Pauli-vector screening; scalar part and all s couplings are
// retained. Preflight failures preserve hcore. Backend/numeric execution
// failure may leave partial output. Borrowed data and metadata must remain
// alive and immutable.
template <SNSOScheme scheme>
void SNSOInto(MoleView molecule, const AOFrame& frame,
              NDArray<std::complex<double>, 2> hcore,
              std::span<std::complex<double>> workspace) {
  using C = std::complex<double>;
  const auto count = SNSOWorkspace(molecule);
  const auto n = molecule.layout.counts.nao[2];
  ArrayRequire(frame == MakeAOFrame(molecule, AoRepresentation::kSpinor) &&
                   !hcore.IsDistributed() && !hcore.IsConjugated() &&
                   hcore.shape()[0] == n && hcore.shape()[1] == n &&
                   (n == 0 || (hcore.strides()[1] == 1 &&
                               hcore.strides()[0] >= GtoInteger(n))),
               ArrayErrorCode::kLayout);
  if (n != 0) {
    (void)GtoInteger(static_cast<std::size_t>(hcore.strides()[0]));
  }
  ArrayCheckOutput(hcore);
  CheckJKMoleculeOutput(molecule, hcore);
  ArrayRequire(workspace.size() >= count, ArrayErrorCode::kWorkspace);
  const auto scratch = workspace.first(count);
  ArrayCheckScratch(scratch, hcore);
  const NDArray<C, 2> scratch_view(scratch, {count, 1});
  CheckJKMoleculeOutput(molecule, scratch_view);
  ArrayCheckScratch(std::span(&frame, 1), hcore, scratch_view);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      ArrayRequire(std::isfinite(std::abs(hcore.At({i, j}))),
                   ArrayErrorCode::kNumeric);
    }
  }
  if (count == 0) {
    return;
  }
  const auto capacity = count / 4;
  const auto matrix = [&](std::size_t slot, std::size_t rows,
                          std::size_t columns) {
    return NDArray<C, 2>(scratch.subspan(slot * capacity, rows * columns),
                         {rows, columns});
  };
  const auto shells = molecule.layout.shells;
  const auto offsets = molecule.layout.ao_loc[2];
  for (std::size_t a = 0; a < shells.size(); ++a) {
    const auto ia = shells[a];
    const auto sa = molecule.bases[ia.basis_slot].shells[ia.radial_shell];
    if (sa.l == 0) {
      continue;
    }
    const auto da = SpinorAngularSize(sa.l), pa = da / 2;
    const auto ua = matrix(0, da, da);
    SphericalToSpinorInto(sa.l, ua);
    const auto za = molecule.centers[ia.center].charge;
    const auto qa = SNSOParameter<scheme>(sa.l, za) / za;
    for (std::size_t b = 0; b < shells.size(); ++b) {
      const auto ib = shells[b];
      const auto sb = molecule.bases[ib.basis_slot].shells[ib.radial_shell];
      if (sb.l == 0) {
        continue;
      }
      const auto db = SpinorAngularSize(sb.l), pb = db / 2;
      const auto ub = matrix(1, db, db), temporary = matrix(2, da, db),
                 uncoupled = matrix(3, da, db);
      SphericalToSpinorInto(sb.l, ub);
      const auto zb = molecule.centers[ib.center].charge;
      const auto factor =
          1 - std::sqrt(qa * SNSOParameter<scheme>(sb.l, zb) / zb);
      for (std::size_t ca = 0; ca < sa.nctr; ++ca) {
        for (std::size_t cb = 0; cb < sb.nctr; ++cb) {
          const auto row = offsets[a] + ca * da, column = offsets[b] + cb * db;
          const auto block =
              hcore.SliceAxis(0, NDArraySlice::Range(row, row + da))
                  .SliceAxis(1, NDArraySlice::Range(column, column + db));
          MatmulInto(ua, block.AsConst(), temporary);
          MatmulInto(temporary, ub.Adjoint(), uncoupled);
          for (std::size_t i = 0; i < pa; ++i) {
            for (std::size_t j = 0; j < pb; ++j) {
              const auto scalar =
                  (uncoupled.At({i, j}) + uncoupled.At({i + pa, j + pb})) * .5;
              for (std::size_t spin = 0; spin < 2; ++spin) {
                auto& diagonal = uncoupled.At({i + spin * pa, j + spin * pb});
                diagonal = scalar + factor * (diagonal - scalar);
                uncoupled.At({i + spin * pa, j + (1 - spin) * pb}) *= factor;
              }
            }
          }
          MatmulInto(ua.Adjoint(), uncoupled, temporary);
          MatmulInto(temporary, ub, block);
        }
      }
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      ArrayRequire(std::isfinite(std::abs(hcore.At({i, j}))),
                   ArrayErrorCode::kNumeric);
    }
  }
}

template <SNSOScheme scheme = SNSOScheme::kRowDependent,
          X2COneBodyOptions options = X2COneBodyOptions{}>
struct X2CSNSO : private X2C1e<options> {
  static_assert(scheme <= SNSOScheme::kRowDependent);
  using Base = X2C1e<options>;
  using Base::kOptions;
  using Base::kUncontract;
  using Base::MakeFrame;
  using Base::metric_cutoff;
  static constexpr auto kScheme = scheme;
  BasisDigest Identity(const BasisDigest& method) const {
    BasisHash hash;
    hash.Text("autoqc-x2c1e-snso-pauli-primitive-v1");
    for (auto byte : Base::Identity(method)) {
      hash.Byte(byte);
    }
    hash.Word(static_cast<std::uint64_t>(scheme));
    return hash.Finish();
  }
  void Into(MoleView molecule, GtoRequest request,
            NDArray<std::complex<double>, 2> overlap,
            NDArray<std::complex<double>, 2> hcore,
            NDArray<std::complex<double>, 2>, Allocator allocator,
            ExecutionContext& context, std::size_t byte_limit) const {
    (void)SNSOWorkspace(molecule);
    ArrayCheckScratch(std::span(this, 1), overlap, hcore);
    this->template PrepareInto<>(
        molecule, request, overlap, hcore, allocator, context, byte_limit,
        [](MoleView source, auto h, auto, auto& budget, std::size_t limit) {
          const auto count = SNSOWorkspace(source);
          if (count == 0) {
            return;
          }
          ArrayRequire(budget.Stats().live_bytes <= limit &&
                           ArrayMultiply(count, sizeof(std::complex<double>)) <=
                               limit - budget.Stats().live_bytes,
                       ArrayErrorCode::kWorkspace);
          auto scratch =
              GtoAllocate<std::complex<double>>(budget.GetAllocator(), count);
          SNSOInto<scheme>(source,
                           MakeAOFrame(source, AoRepresentation::kSpinor), h,
                           scratch.Span());
        });
  }
};

template <SNSOScheme scheme, X2COneBodyOptions options>
struct TermTraits<OneBody<ElectronSpecies, X2CSNSO<scheme, options>>> {
  static constexpr bool kValid = true;
  static constexpr bool kPointGroupScalar = true;
  using Species = std::tuple<ElectronSpecies>;
  using Representation = Spinor2C;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_X2CSNSO_HPP
