#ifndef AUTOQC_SCF_ROHF_HPP
#define AUTOQC_SCF_ROHF_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

#include "scf/driver.hpp"

namespace autoqc {

class ROHF final : public HartreeFock<ROHF, double> {
 public:
  explicit ROHF(const Mole& molecule) : HartreeFock(molecule) {}
  static constexpr std::size_t kChannels = 2, kJKChannels = 2, kIdentity = 3;
  ROHF& WithSpin(int spin) {
    SetSpin(spin);
    return *this;
  }
  static std::size_t OrbitalGroup(std::size_t) {
    return 0;
  }
  static void ValidateOptions(const SCFOptions& options) {
    options.Validate();
    // Density damping destroys the closed/open/virtual projector contract.
    ArrayRequire(options.damping == 0, ArrayErrorCode::kLayout);
  }
  static double ShiftWeight(SCFStateView<double> state,
                            std::span<const SCFOccupation>, std::size_t,
                            std::size_t, std::size_t column) {
    // One common orbital basis: closed/open/virtual shifts are 0, 1/2, 1.
    return 1 - .5 * (state.occupations[column] +
                     state.occupations[state.frame.dimension + column]);
  }
  static void ValidateInitial(const SCFProblemView<double>& problem,
                              std::span<const SCFOccupation> filling,
                              SCFStateView<double> state, bool initial,
                              NDArray<double, 2> product,
                              NDArray<double, 2> scratch) {
    ArrayRequire(state.channels == 2 && filling.size() == 2,
                 ArrayErrorCode::kShape);
    for (const auto occupation : filling) {
      ArrayRequire(occupation.first == 0 && occupation.weight == 1,
                   ArrayErrorCode::kLayout);
    }
    if (!initial) {
      return;
    }
    const auto check = [&](NDArray<const double, 2> expected) {
      double scale = 1, error = 0;
      for (std::size_t i = 0; i < expected.Size(); ++i) {
        ArrayRequire(std::isfinite(scratch.data()[i]),
                     ArrayErrorCode::kNumeric);
        scale = std::max(scale, std::abs(expected.data()[i]));
        error =
            std::max(error, std::abs(scratch.data()[i] - expected.data()[i]));
      }
      ArrayRequire(std::isfinite(error) && error <= 1e-8 * scale,
                   ArrayErrorCode::kNumeric);
    };
    for (std::size_t h = 0; h < 2; ++h) {
      const auto d = state.Density(h);
      SCFCheckHermitian(d.AsConst());
      MatmulInto(d, problem.overlap, product);
      double trace = 0;
      for (std::size_t i = 0; i < state.frame.dimension; ++i) {
        trace += product.At({i, i});
      }
      const auto count = static_cast<double>(filling[h].count);
      ArrayRequire(std::abs(trace - count) <= 1e-8 * std::max(1., count),
                   ArrayErrorCode::kNumeric);
      MatmulInto(product, d, scratch);
      check(d.AsConst());
    }
    const auto major = filling[0].count >= filling[1].count ? 0U : 1U;
    MatmulInto(state.Density(1 - major), problem.overlap, product);
    MatmulInto(product, state.Density(major), scratch);
    check(state.Density(1 - major).AsConst());
  }

  // Pc=Dminor S, Po=(Dmajor-Dminor)S, Pv=I-Dmajor S. Physical Focks are
  // untouched; the symmetrized Roothaan matrix is used only for orbital
  // updates.
  static void EffectiveFockInto(const SCFProblemView<double>& problem,
                                SCFStateView<double> state,
                                std::span<const SCFOccupation> filling,
                                std::span<double> scratch,
                                std::span<double> effective) {
    const auto n = state.frame.dimension, count = ArrayMultiply(n, n);
    ArrayRequire(filling.size() == 2 && state.channels == 2 &&
                     scratch.size() >= ArrayMultiply(4, count) &&
                     effective.size() == ArrayMultiply(2, count),
                 ArrayErrorCode::kWorkspace);
    const auto major = filling[0].count >= filling[1].count ? 0U : 1U;
    const auto pc = state.Matrix(scratch, 0), po = state.Matrix(scratch, 1),
               difference = state.Matrix(scratch, 2),
               tmp = state.Matrix(scratch, 3);
    const auto f = state.Matrix(effective, 0),
               delta = state.Matrix(effective, 1);
    MatmulInto(state.Density(1 - major), problem.overlap, pc);
    MatmulInto(state.Density(major), problem.overlap, po);
    CopyInto(pc, difference);
    CopyInto(po, difference, 1., 1.);
    for (std::size_t i = 0; i < n; ++i) {
      difference.At({i, i}) -= 1;
    }
    CopyInto(pc, po, -1., 1.);
    CopyInto(state.Fock(1 - major), delta, .5);
    CopyInto(state.Fock(major), delta, -.5, 1.);
    // Pc+Po+Pv=I gives Feff=Fc+Po^T (Fminor-Fmajor)/2 (Pc-Pv)+transpose.
    MatmulInto(delta, difference, tmp);
    MatmulInto(po.Adjoint(), tmp, f);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const auto value =
            f.At({i, j}) + f.At({j, i}) +
            .5 * (state.Fock(0).At({i, j}) + state.Fock(1).At({i, j}));
        f.At({i, j}) = f.At({j, i}) = value;
      }
    }
    CopyInto(f, delta);
  }

  static void MergeErrors(SCFStateView<double> state, std::span<double> error) {
    const auto first = state.Matrix(error, 0), second = state.Matrix(error, 1);
    CopyInto(second, first, 1., 1.);
    FillInto(second, 0.);
  }

  template <class Diagonalize>
  static void UpdateOrbitals(SCFStateView<double> state,
                             std::span<const SCFOccupation> filling,
                             std::size_t rank, bool initial,
                             NDArray<double, 2> scratch,
                             Diagonalize&& diagonalize) {
    const auto n = state.frame.dimension;
    const auto major = filling[0].count >= filling[1].count ? 0U : 1U;
    const auto core = filling[1 - major].count, occupied = filling[major].count;
    ArrayRequire(core <= occupied && occupied <= rank, ArrayErrorCode::kShape);
    diagonalize(0);
    CopyInto(state.Coefficients(0), state.Coefficients(1));
    std::copy_n(state.energies.begin(), n, state.energies.begin() + n);
    std::ranges::fill(state.occupations, 0.);
    for (std::size_t h = 0; h < 2; ++h) {
      std::fill_n(state.occupations.begin() + h * n, core, 1.);
    }
    auto occupation = state.occupations.subspan(major * n, n);
    if (initial || core == occupied) {
      std::fill_n(occupation.begin(), occupied, 1.);
      return;
    }
    const NDArray<const double, 2> c(state.Coefficients(0).Storage(), {n, rank},
                                     {static_cast<std::ptrdiff_t>(n), 1});
    const NDArray<double, 2> fc(scratch.Storage(), {n, rank},
                                {scratch.strides()[0], scratch.strides()[1]},
                                scratch.Origin());
    MatmulInto(state.Fock(major), c, fc);
    for (std::size_t i = core; i < rank; ++i) {
      double energy = 0;
      for (std::size_t p = 0; p < n; ++p) {
        energy += c.At({p, i}) * fc.At({p, i});
      }
      ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
      fc.At({0, i}) = energy;
    }
    // Closed orbitals follow effective eigenvalues; open orbitals follow the
    // majority-spin physical Fock, including when beta is the majority.
    for (std::size_t open = core; open < occupied; ++open) {
      auto best = rank;
      double energy = std::numeric_limits<double>::infinity();
      for (std::size_t i = core; i < rank; ++i) {
        if (occupation[i] == 0 && fc.At({0, i}) < energy) {
          best = i;
          energy = fc.At({0, i});
        }
      }
      ArrayRequire(best < rank, ArrayErrorCode::kNumeric);
      occupation[best] = 1;
    }
  }
};

}  // namespace autoqc
#endif
