#ifndef AUTOQC_SCF_ATOMIC_HPP
#define AUTOQC_SCF_ATOMIC_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "hamiltonian.hpp"
#include "mol/atomic.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/atomic_fock.hpp"
#include "scf/dirac.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// One radial engine for spherical NR-HF (l,m_l) and RKB-DHF (l,j,m_j).
// The physical atomic metric is borrowed and immutable. Numerical failure
// during Diagonalize invalidates its output state; preflight never writes it.
template <class Physical>
  requires(std::is_same_v<Physical, SCFIndependentOrbitals> ||
           std::is_same_v<Physical, RkbSCFOrbitals>)
class AtomicHFOrbitals : public Physical {
 public:
  static constexpr bool kDirac = std::is_same_v<Physical, RkbSCFOrbitals>;
  using Scalar = std::conditional_t<kDirac, std::complex<double>, double>;
  static constexpr std::size_t kComponents = kDirac ? 2 : 1;
  static constexpr std::size_t kSectors = kDirac ? 49 : 25;
  static constexpr AoRepresentation kRepresentation =
      kDirac ? AoRepresentation::kSpinor : AoRepresentation::kSpherical;
  static AOFrame MakeFrame(MoleView atom, DiracOptions dirac = {}) {
    if constexpr (kDirac) {
      return MakeAOFrame(atom, kRepresentation, AOFrameLayout::kRkb,
                         dirac.SmallScale());
    } else {
      return MakeAOFrame(atom, kRepresentation);
    }
  }
  static void ValidateOptions(const SCFOptions& options) {
    Physical::ValidateOptions(options);
    ArrayRequire(!options.soscf && options.level_shift == 0,
                 ArrayErrorCode::kLayout);
  }
  static void ValidateOptimizer(bool present) {
    ArrayRequire(!present, ArrayErrorCode::kLayout);
  }
  AtomicHFOrbitals(MoleView atom, NDArray<const Scalar, 2> metric,
                   Allocator allocator, double cutoff,
                   std::size_t byte_limit = kMaxAllocation)
    requires(!kDirac)
      : frame_(MakeFrame(atom)), metric_(metric), cutoff_(cutoff) {
    Prepare<true>(atom, {}, allocator, byte_limit);
  }
  // Sector populations: s1/2,p1/2,p3/2,d3/2,d5/2,... . Omitted sectors
  // are empty; each radial orbital fills uniformly over m_j. This is not AOC.
  template <DiracOptions physical = DiracOptions{}>
  AtomicHFOrbitals(MoleView atom, NDArray<const Scalar, 2> metric,
                   std::span<const double> populations,
                   RkbHamiltonian<physical>, Allocator allocator, double cutoff,
                   std::size_t byte_limit = kMaxAllocation)
    requires(kDirac)
      : frame_(MakeFrame(atom, physical)), metric_(metric), cutoff_(cutoff) {
    Prepare<true>(atom, populations, allocator, byte_limit);
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(
        ArraySizeAdd(sizeof(*this), plan_.Bytes()),
        ArraySizeAdd(
            ArrayMultiply(real_count_, sizeof(double)),
            ArraySizeAdd(ArrayMultiply(index_count_, sizeof(std::size_t)),
                         ArrayMultiply(extended_count_, sizeof(Wide)))));
  }
  std::size_t Orthogonalize(const SCFProblemView<Scalar>& problem,
                            NDArray<Scalar, 2> output, double cutoff) const {
    const auto n = frame_.dimension;
    ArrayRequire(
        problem.frame == frame_ && cutoff == cutoff_ &&
            problem.overlap.data() == metric_.data() &&
            problem.overlap.IsConjugated() == metric_.IsConjugated() &&
            std::ranges::equal(problem.overlap.strides(), metric_.strides()) &&
            !output.IsConjugated() &&
            std::ranges::equal(output.shape(), std::array{n, n}),
        ArrayErrorCode::kLayout);
    ArrayCheckOutput(output, metric_, problem.hcore);
    CheckScratch(output);
    FillInto(output, Scalar{});
    has_density_sample_ = false;
    core_data_ = problem.hcore.data();
    interaction_ = {};
    std::size_t first = 0;
    for (std::size_t k = 0; k < kSectors; ++k) {
      if (ranks_[k]) {
        const auto x = Transform(k);
        if constexpr (kDirac) {
          const auto n = kComponents * counts_[k];
          const auto core = Matrix(1, n, n);
          Average(problem.hcore, k, core);
          Project(core.AsConst(), x.AsConst(), RadialMatrix(6, k));
        }
        Scatter(x.AsConst(), k, first, output);
        first += ranks_[k] * Degeneracy(k);
      }
    }
    return rank_;
  }
  template <class Diagonalize>
  void UpdateOrbitals(SCFStateView<Scalar>,
                      std::span<const SCFOccupation> filling, std::size_t rank,
                      bool, NDArray<Scalar, 2>,
                      Diagonalize&& diagonalize) const {
    ArrayRequire(filling.size() == 1 && rank == rank_, ArrayErrorCode::kShape);
    diagonalize(0);
  }
  void Diagonalize(NDArray<const Scalar, 2> fock, SCFStateView<Scalar> state,
                   std::size_t channel, std::size_t rank) const {
    const auto n = frame_.dimension;
    ArrayRequire(channel == 0 && state.channels == 1 && state.frame == frame_ &&
                     rank == rank_ &&
                     std::ranges::equal(fock.shape(), std::array{n, n}) &&
                     state.coefficients.size() == ArrayMultiply(n, n) &&
                     state.energies.size() == n &&
                     state.occupations.size() == n,
                 ArrayErrorCode::kShape);
    SCFCheckHermitian(fock);
    const auto c = state.Coefficients(0);
    const NDArray<double, 1> energies(state.energies, {n}),
        occupations(state.occupations, {n});
    ArrayCheckOutput(c, fock, metric_, energies, occupations);
    ArrayCheckOutput(energies, fock, metric_, occupations);
    ArrayCheckOutput(occupations, fock, metric_);
    CheckScratch(fock, c, energies, occupations);
    FillInto(c, Scalar{});
    std::ranges::fill(state.occupations, 0.);
    std::ranges::fill(state.energies, std::numeric_limits<double>::infinity());
    std::size_t first = 0;
    for (std::size_t k = 0; k < kSectors; ++k) {
      const auto r = kComponents * counts_[k], s = kComponents * ranks_[k];
      if (!s) {
        continue;
      }
      auto a = Matrix(1, r, r), b = Matrix(2, r, s), h = Matrix(3, s, s);
      const auto x = Transform(k);
      if constexpr (kDirac) {
        const auto core = RadialMatrix(6, k);
        if (fock.data() == core_data_) {
          CopyInto(core, h);
        } else {
          Average(fock, k, a);
          Project(a.AsConst(), x.AsConst(), h);
          if (interaction_.data() != nullptr) {
            CopyInto(core, h, Scalar{1}, Scalar{1});
          }
        }
      } else {
        Average(fock, k, a);
        MatmulInto(a, x, b);
        MatmulInto(x.Adjoint(), b, h);
      }
      const auto vectors = Matrix(1, s, s);
      const auto values = Eigenvalues(k).first(s);
      ArrayRequire(
          EighInto(h, NDArray<double, 1>(values, {s}), vectors, Lapack()) == 0,
          ArrayErrorCode::kBackend);
      if constexpr (kDirac) {
        (void)RkbSCFOrbitals::ElectronicFirst(
            values, .5 / frame_.small_component_scale);
        if (populations_[k] > 0) {
          for (std::size_t i = 0; i < s; ++i) {
            for (std::size_t j = 0; j < s; ++j) {
              h.At({i, j}) = j < ranks_[k] ? Scalar{}
                                           : vectors.At({i, j}) *
                                                 Occupation(k, j - ranks_[k]);
            }
          }
          MatmulInto(h, vectors.Adjoint(), RadialMatrix(5, k));
        }
      }
      MatmulInto(x, vectors, b);
      Scatter(b.AsConst(), k, first, c);
      for (std::size_t j = 0; j < s; ++j) {
        const auto occupation =
            kDirac && j < ranks_[k] ? 0. : Occupation(k, j % ranks_[k]);
        for (std::size_t mu = 0; mu < Degeneracy(k); ++mu) {
          const auto column = Column(k, first, j, mu);
          state.energies[column] = values[j];
          state.occupations[column] = occupation;
        }
      }
      first += ranks_[k] * Degeneracy(k);
    }
  }
  void DensityInto(SCFStateView<Scalar> state, std::size_t channel) const
    requires(kDirac)
  {
    auto density = state.Density(channel);
    FillInto(density, Scalar{});
    for (std::size_t k = 0; k < kSectors; ++k) {
      const auto r = kComponents * counts_[k];
      const auto degeneracy = Degeneracy(k);
      if (populations_[k] > 0) {
        const auto block = Matrix(3, r, r);
        const auto orthogonal = RadialMatrix(5, k);
        const auto inverse = Transform(k).Adjoint();
        Project(orthogonal.AsConst(), inverse.AsConst(), block);
        for (std::size_t i = 0; i < r; ++i) {
          for (std::size_t j = 0; j < r; ++j) {
            for (std::size_t mu = 0; mu < degeneracy; ++mu) {
              density.At({Row(k, i) + mu, Row(k, j) + mu}) = block.At({i, j});
            }
          }
        }
      }
    }
  }
  double DensityChange() const
    requires(kDirac)
  {
    double change = 0;
    for (std::size_t k = 0; k < kSectors; ++k) {
      if (populations_[k] > 0) {
        const auto density = RadialMatrix(5, k), old = RadialMatrix(8, k);
        const auto weight = std::sqrt(as<double>(Degeneracy(k)));
        for (std::size_t i = 0; i < density.Size(); ++i) {
          if (has_density_sample_) {
            change = std::hypot(
                change, weight * std::abs(density.data()[i] - old.data()[i]));
          }
          old.data()[i] = density.data()[i];
        }
      }
    }
    has_density_sample_ = true;
    return change;
  }
  static bool RecheckStationaryReference(const SCFReport& report,
                                         const SCFOptions& options)
    requires(kDirac)
  {
    return report.gradient_norm <= options.gradient_tolerance &&
           report.density_change <= options.density_tolerance &&
           report.orthogonality_error <= 1e-9;
  }
  double GradientNorm(NDArray<const Scalar, 2> error) const
    requires(kDirac)
  {
    double maximum = 0;
    std::size_t first = 0;
    for (std::size_t k = 0; k < kSectors; ++k) {
      const auto r = kComponents * ranks_[k];
      if (populations_[k] > 0) {
        for (std::size_t i = 0; i < r; ++i) {
          for (std::size_t j = 0; j < r; ++j) {
            maximum =
                std::max(maximum, std::abs(error.At({Column(k, first, i, 0),
                                                     Column(k, first, j, 0)})));
          }
        }
      }
      first += ranks_[k] * Degeneracy(k);
    }
    return maximum;
  }
  template <class Workspace>
  void MixCDIIS(Workspace& mixing, MixingHistory& history,
                NDArray<Scalar, 2> potential, NDArray<const Scalar, 2> error,
                std::span<Scalar> scratch, const MixingOptions& options) const
    requires(kDirac)
  {
    const auto size = mixing.Errors().StorageElements(1);
    const auto values = scratch.first(size);
    const auto errors = scratch.subspan(size, size);
    const auto transfer = [&]<bool pack>() {
      std::size_t first = 0, offset = 0;
      for (std::size_t k = 0; k < kSectors; ++k) {
        const auto n = kComponents * ranks_[k];
        const auto degeneracy = Degeneracy(k);
        const auto weight = std::sqrt(as<double>(degeneracy));
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j, ++offset) {
            const auto p = Row(k, i), q = Row(k, j);
            if constexpr (pack) {
              Scalar average{};
              for (std::size_t mu = 0; mu < degeneracy; ++mu) {
                average += potential.At({p + mu, q + mu});
              }
              values[offset] = average / as<double>(degeneracy);
              errors[offset] = weight * error.At({Column(k, first, i, 0),
                                                  Column(k, first, j, 0)});
            } else {
              for (std::size_t mu = 0; mu < degeneracy; ++mu) {
                potential.At({p + mu, q + mu}) = values[offset];
              }
            }
          }
        }
        first += ranks_[k] * degeneracy;
      }
    };
    transfer.template operator()<true>();
    history = PushMixingHistoryInto(mixing, history,
                                    NDArray<const Scalar, 1>(values, {size}),
                                    NDArray<const Scalar, 1>(errors, {size}));
    (void)DIISInto(mixing, history, NDArray<Scalar, 1>(values, {size}),
                   options);
    transfer.template operator()<false>();
  }
  void ResidualInto(SCFStateView<Scalar> state, std::size_t channel,
                    NDArray<Scalar, 2> errors, SCFReport& report,
                    std::span<Scalar> scratch) const
    requires(kDirac)
  {
    FillInto(errors, Scalar{});
    const auto c = state.Coefficients(channel);
    std::size_t first = 0;
    for (std::size_t k = 0; k < kSectors; ++k) {
      const auto r = kComponents * counts_[k];
      if (r == 0) {
        continue;
      }
      const auto s = Matrix(1, r, r), d = Matrix(2, r, r);
      // RKB admits only full-rank radial blocks; m_j degeneracy is at least 2.
      const NDArray<Scalar, 2> tmp(scratch.first(r * r), {r, r}),
          projected(scratch.subspan(r * r, r * r), {r, r});
      Average(metric_, k, s);
      if (populations_[k] > 0) {
        const auto f = RadialMatrix(7, k), density = RadialMatrix(5, k);
        MatmulInto(f, density, projected);
        MatmulInto(density, f, projected, {}, Scalar{-1}, Scalar{1});
        for (std::size_t i = 0; i < r; ++i) {
          for (std::size_t j = 0; j < r; ++j) {
            for (std::size_t mu = 0; mu < Degeneracy(k); ++mu) {
              errors.At({Column(k, first, i, mu), Column(k, first, j, mu)}) =
                  projected.At({i, j});
            }
          }
        }
      }
      for (std::size_t i = 0; i < r; ++i) {
        for (std::size_t j = 0; j < r; ++j) {
          d.At({i, j}) = c.At({Row(k, i), Column(k, first, j, 0)});
        }
      }
      MatmulInto(s, d, tmp);
      MatmulInto(d.Adjoint(), tmp, projected);
      for (std::size_t i = 0; i < r; ++i) {
        for (std::size_t j = 0; j < r; ++j) {
          report.orthogonality_error =
              std::max(report.orthogonality_error,
                       std::abs(projected.At({i, j}) - Scalar(i == j ? 1 : 0)));
        }
      }
      first += ranks_[k] * Degeneracy(k);
    }
  }
  void AccumulateTraces(const SCFProblemView<Scalar>&,
                        SCFStateView<Scalar> state, std::size_t channel,
                        double& energy, double& electrons) const
    requires(kDirac)
  {
    const bool increments = interaction_.data() != nullptr;
    const auto fock = increments ? interaction_ : state.Fock(channel).AsConst();
    long double total_energy = 0, total_electrons = 0;
    for (std::size_t k = 0; k < kSectors; ++k) {
      if (populations_[k] == 0) {
        continue;
      }
      const auto n = kComponents * counts_[k];
      const auto f = Matrix(2, n, n), x = Transform(k);
      const auto density = RadialMatrix(5, k), core = RadialMatrix(6, k),
                 effective = RadialMatrix(7, k);
      Average(fock, k, f);
      Project(f.AsConst(), x.AsConst(), effective);
      if (increments) {
        CopyInto(core, effective, Scalar{1}, Scalar{1});
      }
      const auto weight = as<long double>(Degeneracy(k));
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          const auto d = as<Wide>(density.At({j, i}));
          total_energy += .5L * weight *
                          std::real(d * (as<Wide>(core.At({i, j})) +
                                         as<Wide>(effective.At({i, j}))));
        }
        total_electrons += weight * density.At({i, i}).real();
      }
    }
    energy += as<double>(total_energy);
    electrons += as<double>(total_electrons);
  }

 private:
  using Wide = std::complex<long double>;
  template <class P, class Model>
  friend SCFReport RunAtomicHFReference(
      const Mole&, GtoRequest, SCFOptions, const Model&,
      std::span<const double>, JKAlgorithm,
      NDArray<typename AtomicHFOrbitals<P>::Scalar, 2>,
      NDArray<typename AtomicHFOrbitals<P>::Scalar, 2>,
      SCFStateView<typename AtomicHFOrbitals<P>::Scalar>, Allocator,
      ExecutionContext&, std::size_t);
  struct ValidatedMole {};
  void BindInteraction(NDArray<const Scalar, 2> interaction) const
    requires(kDirac)
  {
    interaction_ = interaction;
  }
  // The shared driver has just validated this immutable owning Mole while
  // preparing S/H. Reuse that proof instead of hashing every basis value twice.
  AtomicHFOrbitals(ValidatedMole, MoleView atom,
                   NDArray<const Scalar, 2> metric,
                   std::span<const double> populations, DiracOptions dirac,
                   Allocator allocator, double cutoff, std::size_t byte_limit)
      : frame_(MakeFrame(atom, dirac)), metric_(metric), cutoff_(cutoff) {
    Prepare<false>(atom, populations, allocator, byte_limit);
  }
  static constexpr std::size_t FirstSector(std::size_t l) {
    return kDirac ? (l ? 2 * l - 1 : 0) : l;
  }
  static constexpr std::size_t LastSector(std::size_t l) {
    return kDirac ? 2 * l : l;
  }
  static constexpr std::size_t Degeneracy(std::size_t k) {
    return kDirac ? 2 * (k / 2 + 1) : 2 * k + 1;
  }
  double Scale(std::size_t k, std::size_t row) const {
    if constexpr (kDirac) {
      return RkbSCFOrbitals::MetricScale(metric_, Row(k, row));
    } else {
      return 1.;
    }
  }
  double Occupation(std::size_t k, std::size_t radial) const {
    if constexpr (kDirac) {
      return std::clamp(
          populations_[k] / as<double>(Degeneracy(k)) - as<double>(radial), 0.,
          1.);
    } else {
      return AtomicSphericalOccupation(element_, k, radial);
    }
  }
  template <bool validate>
  void Prepare(MoleView atom, std::span<const double> populations,
               Allocator allocator, std::size_t byte_limit) {
    if constexpr (validate) {
      const std::array inputs{atom};
      ValidateGtoInputs(inputs);
    }
    const auto n = frame_.dimension, m = n / kComponents;
    ArrayRequire(atom.centers.size() == 1 && atom.assignments.size() == 1 &&
                     n > 0 &&
                     std::ranges::equal(metric_.shape(), std::array{n, n}) &&
                     populations.size() <= kSectors,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(cutoff_) && cutoff_ > 0 && cutoff_ < 1,
                 ArrayErrorCode::kNumeric);
    element_ = atom.assignments[0].element;
    if constexpr (!kDirac) {
      ArrayRequire(element_ < kAtomicReferences.size(),
                   ArrayErrorCode::kBackend);
    }
    SCFCheckHermitian(metric_);
    const auto locations = atom.layout.ao_loc[kDirac ? 2 : 1];
    ArrayRequire(locations.size() == atom.layout.shells.size() + 1 &&
                     locations.front() == 0 && locations.back() == m,
                 ArrayErrorCode::kLayout);
    for (std::size_t s = 0; s < atom.layout.shells.size(); ++s) {
      const auto instance = atom.layout.shells[s];
      const auto shell =
          atom.bases[instance.basis_slot].shells[instance.radial_shell];
      ArrayRequire(LastSector(shell.l) < kSectors &&
                       locations[s + 1] >= locations[s] &&
                       locations[s + 1] <= m &&
                       locations[s + 1] - locations[s] ==
                           ArrayMultiply(shell.nctr,
                                         AngularSize(shell.l, kRepresentation)),
                   ArrayErrorCode::kLayout);
      for (auto k = FirstSector(shell.l); k <= LastSector(shell.l); ++k) {
        counts_[k] = ArraySizeAdd(counts_[k], shell.nctr);
      }
    }
    std::size_t radial = 0, transforms = 0, largest = 0;
    double electrons = 0;
    for (std::size_t k = 0; k < kSectors; ++k) {
      const double population = [&] {
        if constexpr (kDirac) {
          return k < populations.size() ? populations[k] : 0.;
        } else {
          return k < 4 ? as<double>(kAtomicReferences[element_].electrons[k])
                       : 0.;
        }
      }();
      const auto weight = kDirac ? 1. : 2.;
      ArrayRequire(std::isfinite(population) && population >= 0 &&
                       population <= weight * double(ArrayMultiply(
                                                  counts_[k], Degeneracy(k))),
                   ArrayErrorCode::kShape);
      populations_[k] = population;
      electrons += population;
      offsets_[k] = radial;
      transforms_[k] = transforms;
      radial = ArraySizeAdd(radial, counts_[k]);
      const auto size = ArrayMultiply(kComponents, counts_[k]);
      largest = std::max(largest, size);
      transforms = ArraySizeAdd(transforms, ArrayMultiply(size, size));
    }
    ArrayRequire(std::abs(electrons - as<double>(atom.electrons)) <=
                     1e-12 * std::max(1., electrons),
                 ArrayErrorCode::kShape);
    const auto work = EighWorkspace<Scalar>(largest);
    ArrayRequire(work.integer == 0, ArrayErrorCode::kBackend);
    plan_.Add(std::array{transforms});
    for (int i = 0; i < 3; ++i) {
      plan_.Add(std::array{largest, largest});
    }
    plan_.Add(std::array{work.scalar});
    if constexpr (kDirac) {
      for (int i = 0; i < 4; ++i) {
        plan_.Add(std::array{transforms});
      }
      extended_count_ = ArrayMultiply(largest, largest);
    }
    real_work_count_ = work.real;
    real_count_ = ArraySizeAdd(ArrayMultiply(kComponents, radial), work.real);
    index_count_ = radial;
    ArrayRequire(Bytes() <= byte_limit, ArrayErrorCode::kWorkspace);
    indices_ = GtoAllocate<std::size_t>(allocator, radial);
    values_ = GtoAllocate<Scalar>(allocator, plan_.elements);
    real_ = GtoAllocate<double>(allocator, real_count_);
    if constexpr (kDirac) {
      extended_ = GtoAllocate<Wide>(allocator, extended_count_);
    }
    auto next = offsets_;
    for (std::size_t s = 0; s < atom.layout.shells.size(); ++s) {
      const auto instance = atom.layout.shells[s];
      const auto shell =
          atom.bases[instance.basis_slot].shells[instance.radial_shell];
      for (std::size_t c = 0; c < shell.nctr; ++c) {
        for (auto k = FirstSector(shell.l); k <= LastSector(shell.l); ++k) {
          const auto offset =
              kDirac && k == LastSector(shell.l) ? 2 * shell.l : 0;
          indices_.Span()[next[k]++] =
              locations[s] + c * AngularSize(shell.l, kRepresentation) + offset;
        }
      }
    }
    double maximum = 0;
    for (std::size_t k = 0; k < kSectors; ++k) {
      const auto size = kComponents * counts_[k];
      if (!size) {
        continue;
      }
      const auto a = Matrix(1, size, size);
      Average(metric_, k, a);
      for (std::size_t i = 0; i < size; ++i) {
        for (std::size_t j = 0; j < size; ++j) {
          a.At({i, j}) = a.At({i, j}) * Scale(k, i) * Scale(k, j);
        }
      }
      const auto eigenvalues = Eigenvalues(k);
      ArrayRequire(EighInto(a, NDArray<double, 1>(eigenvalues, {size}),
                            FullTransform(k), Lapack()) == 0,
                   ArrayErrorCode::kBackend);
      ArrayRequire(std::isfinite(eigenvalues.back()), ArrayErrorCode::kNumeric);
      maximum = std::max(maximum, eigenvalues.back());
    }
    ArrayRequire(maximum > 0, ArrayErrorCode::kNumeric);
    for (std::size_t k = 0; k < kSectors; ++k) {
      const auto size = kComponents * counts_[k];
      if (!size) {
        continue;
      }
      const auto eigenvalues = Eigenvalues(k);
      const double threshold =
          cutoff_ * (kDirac ? eigenvalues.back() : maximum);
      ArrayRequire(eigenvalues.front() >= -threshold, ArrayErrorCode::kNumeric);
      const auto first = std::size_t(
          std::upper_bound(eigenvalues.begin(), eigenvalues.end(), threshold) -
          eigenvalues.begin());
      if constexpr (kDirac) {
        // shortcut: full radial rank only, pending a projected AO/JK map.
        ArrayRequire(first == 0, ArrayErrorCode::kNumeric);
      }
      ranks_[k] = (size - first) / kComponents;
      ArrayRequire(Occupation(k, ranks_[k]) == 0, ArrayErrorCode::kShape);
      auto x = FullTransform(k);
      for (std::size_t i = 0; i < size; ++i) {
        for (std::size_t j = 0; j < size - first; ++j) {
          x.At({i, j}) = x.At({i, first + j}) /
                         std::sqrt(eigenvalues[first + j]) * Scale(k, i);
        }
      }
      rank_ = ArraySizeAdd(
          rank_, ArrayMultiply(kComponents * ranks_[k], Degeneracy(k)));
    }
  }
  std::span<Scalar> Part(std::size_t slot) const {
    return plan_.Bind(values_.Span(), slot);
  }
  NDArray<Scalar, 2> Matrix(std::size_t slot, std::size_t rows,
                            std::size_t cols) const {
    return {Part(slot).first(rows * cols), {rows, cols}};
  }
  NDArray<Scalar, 2> FullTransform(std::size_t k) const {
    const auto n = kComponents * counts_[k];
    return {Part(0).subspan(transforms_[k], n * n), {n, n}};
  }
  NDArray<Scalar, 2> Transform(std::size_t k) const {
    const auto n = kComponents * counts_[k], r = kComponents * ranks_[k];
    return {Part(0).subspan(transforms_[k], n * n),
            {n, r},
            {as<std::ptrdiff_t>(n), 1}};
  }
  NDArray<Scalar, 2> RadialMatrix(std::size_t slot, std::size_t k) const
    requires(kDirac)
  {
    const auto n = kComponents * counts_[k];
    return {Part(slot).subspan(transforms_[k], n * n), {n, n}};
  }
  void Project(NDArray<const Scalar, 2> input, NDArray<const Scalar, 2> x,
               NDArray<Scalar, 2> output) const
    requires(kDirac)
  {
    const auto n = x.shape()[0];
    auto tmp = extended_.Span().first(n * n);
    // Tight primitive sets amplify roundoff in both basis transformations.
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        Wide value{};
        for (std::size_t k = 0; k < n; ++k) {
          value += as<Wide>(input.At({i, k})) * as<Wide>(x.At({k, j}));
        }
        tmp[i * n + j] = value;
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        Wide value{};
        for (std::size_t k = 0; k < n; ++k) {
          value += std::conj(as<Wide>(x.At({k, i}))) * tmp[k * n + j];
        }
        output.At({i, j}) = as<Scalar>(value);
      }
    }
  }
  std::span<double> Eigenvalues(std::size_t k) const {
    return real_.Span().subspan(real_work_count_ + kComponents * offsets_[k],
                                kComponents * counts_[k]);
  }
  LapackWorkspace<Scalar> Lapack() const {
    return {Part(4), real_.Span().first(real_work_count_), {}};
  }
  template <class... Arrays>
  void CheckScratch(const Arrays&... arrays) const {
    ArrayCheckScratch(values_.Span(), arrays...);
    ArrayCheckScratch(real_.Span(), arrays...);
    ArrayCheckScratch(extended_.Span(), arrays...);
    ArrayCheckScratch(indices_.Span(), arrays...);
    ArrayCheckScratch(std::span(this, 1), arrays...);
  }
  std::size_t Row(std::size_t k, std::size_t radial) const {
    if constexpr (kDirac) {
      const auto r = counts_[k];
      return indices_.Span()[offsets_[k] + (radial < r ? radial : radial - r)] +
             (radial < r ? 0 : frame_.dimension / 2);
    } else {
      return indices_.Span()[offsets_[k] + radial];
    }
  }
  std::size_t Column(std::size_t k, std::size_t first, std::size_t j,
                     std::size_t mu) const {
    if constexpr (kDirac) {
      const auto r = ranks_[k];
      return first + (j < r ? j : j - r) * Degeneracy(k) + mu +
             (j < r ? 0 : rank_ / 2);
    } else {
      return first + j * Degeneracy(k) + mu;
    }
  }
  // Schur blocks for this parity-even spherical radial model: identical
  // magnetic rows inside each (l) or (l,j,kappa) sector, zero cross sectors.
  void RequireSpherical(NDArray<const Scalar, 2> input) const {
    for (std::size_t a = 0; a < kSectors; ++a) {
      for (std::size_t b = 0; b < kSectors; ++b) {
        for (std::size_t i = 0; i < kComponents * counts_[a]; ++i) {
          for (std::size_t j = 0; j < kComponents * counts_[b]; ++j) {
            const auto scale = Scale(a, i) * Scale(b, j);
            const auto reference =
                a == b ? input.At({Row(a, i), Row(b, j)}) * scale : Scalar{};
            for (std::size_t mu = 0; mu < Degeneracy(a); ++mu) {
              for (std::size_t nu = 0; nu < Degeneracy(b); ++nu) {
                const auto actual =
                    input.At({Row(a, i) + mu, Row(b, j) + nu}) * scale;
                const auto expected = mu == nu ? reference : Scalar{};
                ArrayRequire(SolverFinite(actual) &&
                                 std::abs(actual - expected) <=
                                     1e-11 * std::max({1., std::abs(actual),
                                                       std::abs(expected)}),
                             ArrayErrorCode::kLayout);
              }
            }
          }
        }
      }
    }
  }
  void Average(NDArray<const Scalar, 2> input, std::size_t k,
               NDArray<Scalar, 2> output) const {
    const auto n = kComponents * counts_[k], degeneracy = Degeneracy(k);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        Scalar value{};
        for (std::size_t mu = 0; mu < degeneracy; ++mu) {
          value += input.At({Row(k, i) + mu, Row(k, j) + mu});
        }
        output.At({i, j}) = value / as<double>(degeneracy);
      }
    }
  }
  void Scatter(NDArray<const Scalar, 2> input, std::size_t k, std::size_t first,
               NDArray<Scalar, 2> output) const {
    for (std::size_t i = 0; i < input.shape()[0]; ++i) {
      for (std::size_t j = 0; j < input.shape()[1]; ++j) {
        for (std::size_t mu = 0; mu < Degeneracy(k); ++mu) {
          output.At({Row(k, i) + mu, Column(k, first, j, mu)}) =
              input.At({i, j});
        }
      }
    }
  }
  AOFrame frame_;
  NDArray<const Scalar, 2> metric_;
  double cutoff_;
  std::uint32_t element_ = 0;
  std::size_t rank_ = 0, real_count_ = 0, real_work_count_ = 0,
              index_count_ = 0, extended_count_ = 0;
  std::array<std::size_t, kSectors> counts_{}, offsets_{}, transforms_{},
      ranks_{};
  std::array<double, kSectors> populations_{};
  TensorMemoryPlan<Scalar, kDirac ? 9 : 5> plan_;
  Buffer<std::size_t> indices_;
  mutable Buffer<Scalar> values_;
  mutable Buffer<double> real_;
  mutable Buffer<Wide> extended_;
  mutable const Scalar* core_data_ = nullptr;
  mutable NDArray<const Scalar, 2> interaction_;
  mutable bool has_density_sample_ = false;
};

using AtomicRHFOrbitals = AtomicHFOrbitals<SCFIndependentOrbitals>;
using AtomicRkbOrbitals = AtomicHFOrbitals<RkbSCFOrbitals>;

// Internal common validation/identity for owning and scoped atomic results.
template <class Physical>
BasisDigest AtomicHFReferenceIdentity(MoleView mol, GtoRequest& request,
                                      const SCFOptions& options,
                                      DiracOptions dirac,
                                      std::span<const double> populations,
                                      JKAlgorithm algorithm) {
  using Orbitals = AtomicHFOrbitals<Physical>;
  constexpr bool kDirac = Orbitals::kDirac;
  ArrayRequire(mol.centers.size() == 1 && mol.assignments.size() == 1 &&
                   mol.centers[0].charge == mol.assignments[0].element &&
                   mol.electrons > 0 && algorithm <= JKAlgorithm::kDirect,
               ArrayErrorCode::kLayout);
  Orbitals::ValidateOptions(options);
  if constexpr (kDirac) {
    ArrayRequire(request.representation == AoRepresentation::kSpinor &&
                     populations.size() <= 49,
                 ArrayErrorCode::kLayout);
  } else {
    ArrayRequire(mol.charge == 0 && mol.electrons < kAtomicReferences.size(),
                 ArrayErrorCode::kLayout);
    request.representation = AoRepresentation::kSpherical;
  }
  BasisHash hash;
  if constexpr (kDirac) {
    hash.Text("autoqc-spherical-fractional-dirac-atom-v1");
    for (auto byte : DiracHamiltonianIdentity(dirac, mol.state_hash)) {
      hash.Byte(byte);
    }
    for (std::size_t k = 0; k < 49; ++k) {
      const double p = k < populations.size() ? populations[k] : 0.;
      ArrayRequire(std::isfinite(p) && p >= 0, ArrayErrorCode::kNumeric);
      hash.Word(std::bit_cast<std::uint64_t>(p == 0 ? 0. : p));
    }
  } else {
    hash.Text("autoqc-neutral-spherical-fractional-atomic-rhf-v1");
    for (auto byte : mol.state_hash) {
      hash.Byte(byte);
    }
  }
  if (mol.coulomb) {
    for (auto byte : mol.coulomb->identity) {
      hash.Byte(byte);
    }
  }
  return hash.Finish();
}

template <class Model>
consteval DiracOptions AtomicHFModelOptions() {
  if constexpr (requires { Model::kDiracOptions; }) {
    return Model::kDiracOptions;
  } else if constexpr (requires { Model::kOptions; }) {
    return Model::kOptions;
  } else {
    return {};
  }
}

// Internal driver; callers below own and bind disjoint S/H/state buffers.
// byte_limit covers scratch and known external payload, excluding those
// buffers.
template <class Physical, class Model>
SCFReport RunAtomicHFReference(
    const Mole& atom, GtoRequest request, SCFOptions options,
    const Model& model, std::span<const double> populations,
    JKAlgorithm algorithm,
    NDArray<typename AtomicHFOrbitals<Physical>::Scalar, 2> overlap,
    NDArray<typename AtomicHFOrbitals<Physical>::Scalar, 2> hcore,
    SCFStateView<typename AtomicHFOrbitals<Physical>::Scalar> state,
    Allocator upstream, ExecutionContext& context, std::size_t byte_limit) {
  constexpr auto dirac = AtomicHFModelOptions<Model>();
  using Orbitals = AtomicHFOrbitals<Physical>;
  using T = typename Orbitals::Scalar;
  constexpr bool kDirac = Orbitals::kDirac;
  const auto mol = atom.View();
  const auto frame = state.frame;
  BudgetAllocator budget(upstream, byte_limit);
  const auto allocator = budget.GetAllocator();
  const auto interaction_scale = [&] {
    if constexpr (requires { model.CoulombScale(); }) {
      return model.CoulombScale();
    } else {
      return 1.;
    }
  }();
  ArrayRequire(std::isfinite(interaction_scale), ArrayErrorCode::kNumeric);
  request.op = GtoOperator::kOverlap;
  const auto core_limit =
      kDirac ? ArraySizeAdd(byte_limit,
                            ArrayMultiply(
                                ArrayMultiply(frame.dimension, frame.dimension),
                                2 * sizeof(T)))
             : byte_limit;
  AtomicPreparationReport preparation;
  if constexpr (requires {
                  model.Into(mol, request, overlap, hcore, state.Fock(0),
                             allocator, context, core_limit);
                }) {
    const auto prepare = [&] {
      return model.Into(mol, request, overlap, hcore, state.Fock(0), allocator,
                        context, core_limit);
    };
    if constexpr (std::is_void_v<decltype(prepare())>) {
      prepare();
    } else {
      preparation = prepare();
    }
  } else if constexpr (kDirac) {
    RkbOneBodyInto(mol, request, dirac, overlap, hcore, allocator, context,
                   core_limit);
  } else {
    NonrelativisticOneBody{}.Into(mol, request, overlap, hcore, state.Fock(0),
                                  allocator, context, core_limit);
  }
  const Orbitals orbitals(typename Orbitals::ValidatedMole{}, mol,
                          overlap.AsConst(), populations, dirac, allocator,
                          options.overlap_cutoff,
                          byte_limit - budget.Stats().live_bytes);
  if constexpr (requires { model.Identity(BasisDigest{}); }) {
    orbitals.RequireSpherical(overlap.AsConst());
    orbitals.RequireSpherical(hcore.AsConst());
  }
  using Plan = std::conditional_t<kDirac, RkbJKPlan, JKPlan<double>>;
  using Work =
      std::conditional_t<kDirac, RkbJKWorkspace, JKWorkspace<double, double>>;
  auto local = context.Local(context.Policy());
  std::optional<Plan> plan;
  std::optional<Work> jk;
  std::optional<AtomicRkbFock> radial_fock;
  Buffer<T> data;
  const auto n = frame.dimension, square = ArrayMultiply(n, n);
  request.op = GtoOperator::kCoulomb;
  if constexpr (kDirac && std::is_same_v<Model, RkbHamiltonian<dirac>>) {
    if (!mol.coulomb && mol.electrons > 1 &&
        algorithm == JKAlgorithm::kDirect && request.schwarz_cutoff == 0) {
      AtomicRkbFock::TryPrepare(radial_fock, mol, populations, request,
                                Model::kTerms, allocator, local,
                                byte_limit - budget.Stats().live_bytes);
    }
  }
  if (mol.electrons > 1 && !radial_fock) {
    if constexpr (kDirac) {
      if constexpr (requires { model.CouplingCoefficients(); }) {
        const auto weights = model.CouplingCoefficients();
        plan.emplace(mol, request, algorithm, RkbHamiltonian<dirac>{},
                     allocator, context, byte_limit, weights[0], weights[1]);
      } else {
        plan.emplace(mol, request, algorithm, model, allocator, context,
                     byte_limit);
      }
    } else {
      plan.emplace(mol, request, algorithm, GtoSymmetry::kS8, allocator,
                   context, byte_limit);
    }
    if constexpr (kDirac) {
      jk.emplace(
          *plan, 1, allocator,
          JKContractionPolicy(algorithm, GtoSymmetry::kS1, 1, context.Policy()),
          &local);
    } else {
      jk.emplace(*plan, 1, allocator);
    }
    data = GtoAllocate<T>(allocator, ArrayMultiply(2, square));
  }
  const auto history_elements = [&] {
    if constexpr (kDirac) {
      if (options.diis == DIISKind::kCDIIS) {
        return orbitals.Part(5).size();
      }
    }
    return std::size_t{};
  }();
  SCFWorkspace<T> workspace(n, 1, allocator, options, byte_limit, {},
                            history_elements);
  const auto external = jk ? jk->ExternalPayloadBytes() : 0;
  const auto objects = sizeof(orbitals) + sizeof(plan) + sizeof(jk) +
                       sizeof(data) + sizeof(workspace) + sizeof(budget) +
                       sizeof(local) + sizeof(radial_fock);
  const auto build = [&](SCFStateView<T> current, std::span<T> effective) {
    CopyInto(hcore, current.Fock(0));
    const auto potential = [&] {
      if constexpr (kDirac) {
        const auto view = current.Matrix(effective, 0);
        FillInto(view, T{});
        return view;
      } else {
        return current.Fock(0);
      }
    }();
    if constexpr (kDirac && std::is_same_v<Model, RkbHamiltonian<dirac>>) {
      if (radial_fock) {
        radial_fock->Accumulate(current.Density(0).AsConst(), potential);
      }
    }
    if (jk) {
      const std::array densities{DensityView<T>{
          frame, current.Density(0).AsConst(), DensitySymmetry::kHermitian}};
      const std::array outputs{
          JKOutput<T>{NDArray<T, 2>(data.Span().first(square), {n, n}),
                      NDArray<T, 2>(data.Span().subspan(square), {n, n})}};
      GetJKInto(*jk, densities, outputs);
      CopyInto(outputs[0].j, potential, T{interaction_scale}, T{1});
      CopyInto(outputs[0].k, potential,
               T{(kDirac ? -1. : -.5) * interaction_scale}, T{1});
    }
    if constexpr (kDirac) {
      // Keep the constant one-body term out of DIIS and add it only after
      // projecting the two-electron potential into the radial metric.
      CopyInto(potential, current.Fock(0), T{1}, T{1});
      orbitals.BindInteraction(potential.AsConst());
    } else {
      std::ranges::copy(current.fock, effective.begin());
    }
  };
  const auto count = kDirac ? mol.electrons : (mol.electrons + 1) / 2;
  const std::array filling{
      SCFOccupation{as<std::size_t>(count), 0,
                    as<double>(mol.electrons) / as<double>(count)}};
  const SCFProblemView<T> problem{frame, overlap.AsConst(), hcore.AsConst(),
                                  SCFClassicalEnergy(mol, model)};
  const SCFModelFock<T, decltype(build), Model> physical{build, model};
  const auto metadata =
      ArraySizeAdd(objects, sizeof(preparation) + sizeof(physical));
  ArrayRequire(ArraySizeAdd(external, metadata) <=
                   byte_limit - budget.Stats().live_bytes,
               ArrayErrorCode::kWorkspace);
  auto report =
      workspace.Run(problem, filling, state, physical, false, orbitals);
  report.hamiltonian_preparation = preparation;
  ArrayRequire(report.converged, ArrayErrorCode::kNumeric);
  return report;
}

template <class Physical, class Model>
SCFResult<typename AtomicHFOrbitals<Physical>::Scalar> MakeAtomicHFReference(
    const Mole& atom, GtoRequest request, SCFOptions options,
    const Model& model, std::span<const double> populations,
    JKAlgorithm algorithm) {
  using Orbitals = AtomicHFOrbitals<Physical>;
  using T = typename Orbitals::Scalar;
  constexpr auto dirac = AtomicHFModelOptions<Model>();
  auto identity = AtomicHFReferenceIdentity<Physical>(
      atom.View(), request, options, dirac, populations, algorithm);
  if constexpr (requires { model.Identity(identity); }) {
    identity = model.Identity(identity);
  }
  const auto frame = Orbitals::MakeFrame(atom.View(), dirac);
  return SCFResult<T>(
      atom, 1, frame, identity,
      [&](const Mole& owned, NDArray<T, 2> overlap, NDArray<T, 2> hcore,
          SCFStateView<T> state) {
        Runtime runtime;
        ExecutionContext context(runtime);
        const auto available = owned.ResourceOwner()->AvailableBytes();
        const auto fixed = sizeof(runtime) + sizeof(context);
        ArrayRequire(fixed <= available, ArrayErrorCode::kWorkspace);
        const auto report = RunAtomicHFReference<Physical>(
            owned, request, options, model, populations, algorithm, overlap,
            hcore, state, owned.GetAllocator(), context, available - fixed);
        context.Close();
        runtime.Shutdown();
        return report;
      });
}

// Synchronous scoped reference for composition into molecular preparation.
// All temporary data use upstream; no owning snapshot or default resource is
// acquired. Borrowed atom/basis must stay immutable through consume. Its views
// and supplied allocator must not escape consume; copy/transform retained data.
template <class Model, class Consume>
SCFReport WithAtomicDiracModelReference(
    const Mole& atom, std::span<const double> populations, GtoRequest request,
    const Model& model, SCFOptions options, JKAlgorithm algorithm,
    Allocator upstream, ExecutionContext& context, std::size_t byte_limit,
    Consume&& consume) {
  constexpr auto dirac = AtomicHFModelOptions<Model>();
  using T = std::complex<double>;
  (void)AtomicHFReferenceIdentity<RkbSCFOrbitals>(
      atom.View(), request, options, dirac, populations, algorithm);
  const auto frame = AtomicRkbOrbitals::MakeFrame(atom.View(), dirac);
  const auto n = frame.dimension, square = ArrayMultiply(n, n);
  const auto limit = std::min(byte_limit, atom.MaxMemoryBytes());
  const auto fixed = sizeof(BudgetAllocator<false>) + sizeof(Buffer<T>) +
                     sizeof(Buffer<double>) + sizeof(SCFStateView<T>);
  ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(upstream, limit - fixed);
  auto data = GtoAllocate<T>(budget.GetAllocator(), ArrayMultiply(5, square));
  auto real = GtoAllocate<double>(budget.GetAllocator(), ArrayMultiply(2, n));
  const NDArray<T, 2> overlap(data.Span().first(square), {n, n}),
      hcore(data.Span().subspan(square, square), {n, n});
  const SCFStateView<T> state{frame,
                              1,
                              data.Span().subspan(2 * square, square),
                              data.Span().subspan(3 * square, square),
                              data.Span().subspan(4 * square, square),
                              real.Span().first(n),
                              real.Span().subspan(n)};
  const auto available = limit - fixed - budget.Stats().live_bytes;
  const auto report = RunAtomicHFReference<RkbSCFOrbitals>(
      atom, request, options, model, populations, algorithm, overlap, hcore,
      state, budget.GetAllocator(), context, available);
  consume(SCFProblemView<T>{frame, overlap.AsConst(), hcore.AsConst(),
                            SCFClassicalEnergy(atom.View(), model)},
          state, budget.GetAllocator(), available);
  return report;
}

template <DiracOptions physical = DiracOptions{}, class Consume>
SCFReport WithAtomicDiracReference(
    const Mole& atom, std::span<const double> populations, GtoRequest request,
    RkbHamiltonian<physical> model, SCFOptions options, JKAlgorithm algorithm,
    Allocator upstream, ExecutionContext& context, std::size_t byte_limit,
    Consume&& consume) {
  return WithAtomicDiracModelReference(
      atom, populations, request, model, options, algorithm, upstream, context,
      byte_limit, std::forward<Consume>(consume));
}

inline SCFResult<double> MakeAtomicReference(const Mole& atom,
                                             GtoRequest request,
                                             SCFOptions options = {}) {
  return MakeAtomicHFReference<SCFIndependentOrbitals>(
      atom, request, options, RkbHamiltonian<>{}, {}, JKAlgorithm::kInCore);
}
template <DiracOptions physical = DiracOptions{}>
SCFResult<std::complex<double>> MakeAtomicDiracReference(
    const Mole& atom, std::span<const double> populations, GtoRequest request,
    RkbHamiltonian<physical> model = {}, SCFOptions options = {},
    JKAlgorithm algorithm = JKAlgorithm::kInCore) {
  return MakeAtomicHFReference<RkbSCFOrbitals>(atom, request, options, model,
                                               populations, algorithm);
}

// Default neutral configuration; ions use the explicit-population overload.
template <DiracOptions physical = DiracOptions{}>
SCFResult<std::complex<double>> MakeAtomicDiracReference(
    const Mole& atom, GtoRequest request, RkbHamiltonian<physical> model = {},
    SCFOptions options = {}, JKAlgorithm algorithm = JKAlgorithm::kInCore) {
  const auto input = atom.View();
  ArrayRequire(input.assignments.size() == 1 && input.charge == 0,
               ArrayErrorCode::kLayout);
  const auto populations = AtomicDiracPopulations(input.assignments[0].element);
  return MakeAtomicDiracReference(atom, populations, request, model, options,
                                  algorithm);
}

// The radial reference remains a spherical fractional ensemble, not a newly
// labelled determinant. Composition supplies only its physical operator.
template <class... Terms>
  requires((ElectronicCompositionTerm<Terms, RhfWaveFunction>() && ...) &&
           CompositionMetricCompatible<RhfWaveFunction, SpatialAo>(
               std::type_identity<Hamiltonian<Terms...>>{}))
SCFResult<double> MakeAtomicReference(
    const Mole& atom, GtoRequest request, const Hamiltonian<Terms...>& h,
    SCFOptions options = {}, JKAlgorithm algorithm = JKAlgorithm::kInCore) {
  const ComposedElectronicHamiltonian<Hamiltonian<Terms...>, RhfWaveFunction>
      model(h);
  return MakeAtomicHFReference<SCFIndependentOrbitals>(atom, request, options,
                                                       model, {}, algorithm);
}

template <class... Terms>
  requires DiracCompositionConfiguration<Hamiltonian<Terms...>>::kValid
SCFResult<std::complex<double>> MakeAtomicDiracReference(
    const Mole& atom, std::span<const double> populations, GtoRequest request,
    const Hamiltonian<Terms...>& h, SCFOptions options = {},
    JKAlgorithm algorithm = JKAlgorithm::kInCore) {
  const ComposedDiracHamiltonian<Hamiltonian<Terms...>, GhfWaveFunction> model(
      h);
  return MakeAtomicHFReference<RkbSCFOrbitals>(atom, request, options, model,
                                               populations, algorithm);
}

template <class... Terms>
  requires DiracCompositionConfiguration<Hamiltonian<Terms...>>::kValid
SCFResult<std::complex<double>> MakeAtomicDiracReference(
    const Mole& atom, GtoRequest request, const Hamiltonian<Terms...>& h,
    SCFOptions options = {}, JKAlgorithm algorithm = JKAlgorithm::kInCore) {
  const auto input = atom.View();
  ArrayRequire(input.assignments.size() == 1 && input.charge == 0,
               ArrayErrorCode::kLayout);
  return MakeAtomicDiracReference(
      atom, AtomicDiracPopulations(input.assignments[0].element), request, h,
      options, algorithm);
}

template <class... Terms, class Consume>
  requires DiracCompositionConfiguration<Hamiltonian<Terms...>>::kValid
SCFReport WithAtomicDiracReference(
    const Mole& atom, std::span<const double> populations, GtoRequest request,
    const Hamiltonian<Terms...>& h, SCFOptions options, JKAlgorithm algorithm,
    Allocator upstream, ExecutionContext& context, std::size_t byte_limit,
    Consume&& consume) {
  const ComposedDiracHamiltonian<Hamiltonian<Terms...>, GhfWaveFunction> model(
      h);
  return WithAtomicDiracModelReference(
      atom, populations, request, model, options, algorithm, upstream, context,
      byte_limit, std::forward<Consume>(consume));
}

}  // namespace autoqc
#endif  // AUTOQC_SCF_ATOMIC_HPP
