#ifndef AUTOQC_SCF_SMH_HPP
#define AUTOQC_SCF_SMH_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/dirac.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/kramers.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry_basis.hpp"

namespace autoqc {

// Qin/Wang/Suo, JCTC20 (2024)8921, SI FigS1; Hartree from tabulated eV.
// The SI's optimized Cr=3.3017eV differs from the main-text example3.1567eV.
inline double SMHChemicalHardness(unsigned element) {
  static constexpr std::array<double, 86> kEv{
      6.4299,  12.5449, 2.3746, 3.4968, 4.6190, 5.7410, 6.6824, 7.9854, 9.1065,
      10.2303, 2.4441,  3.0146, 3.5849, 4.1551, 4.7258, 5.2960, 5.8662, 6.4366,
      2.3273,  2.7587,  2.7582, 2.9578, 3.0573, 3.3017, 3.2564, 3.5349, 3.4556,
      3.7050,  3.6544,  3.7542, 4.1855, 4.6166, 5.0662, 5.4795, 5.9111, 6.3418,
      2.1204,  2.5374,  2.6335, 2.7297, 2.8260, 2.9221, 3.0184, 3.1146, 3.2107,
      3.3069,  3.4032,  3.4994, 3.9164, 4.3332, 4.7501, 5.1670, 5.5839, 6.0009,
      .6829,   .9201,   1.1571, 1.3943, 1.6315, 1.8686, 2.1056, 2.3427, 2.5798,
      2.8170,  3.0540,  3.2912, 3.5283, 3.7655, 4.0026, 4.2395, 4.4766, 4.7065,
      4.9508,  5.1879,  5.4256, 5.6619, 5.9000, 6.1367, 6.1241, 6.6103, 1.7043,
      1.9435,  2.1785,  2.4158, 2.6528, 2.8899};
  ArrayRequire(element > 0 && element <= kEv.size(), ArrayErrorCode::kLayout);
  // NIST CODATA2022 energy conversion; not a fitted model parameter.
  return kEv[element - 1] / 27.211386245981;
}

struct SMHParameters {
  double coulomb_exponent = 1.92, exchange_exponent = 2.27;
  void Validate() const {
    for (double power : {coulomb_exponent, exchange_exponent}) {
      ArrayRequire(std::isfinite(power) && power > 0, ArrayErrorCode::kNumeric);
    }
  }
};

// The approximate micro response follows Coulomb; magnetic changes use the
// complete physical Fock anchor and are rebuilt by the next macro iteration.
template <class Hamiltonian>
double SMHCoulombScale(const Hamiltonian& hamiltonian) {
  const auto scale = [&] {
    if constexpr (requires { hamiltonian.CouplingCoefficients(); }) {
      return hamiltonian.CouplingCoefficients()[0];
    } else if constexpr (requires { hamiltonian.CoulombScale(); }) {
      return hamiltonian.CoulombScale();
    } else {
      return 1.;
    }
  }();
  ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
  return scale;
}

// Eq20/22, with R in Bohr and hardnesses in Hartree. No sTDDFT cx^-1 factor.
inline double SMHInteraction(double distance, double first, double second,
                             double power) {
  ArrayRequire(std::isfinite(distance) && distance >= 0 &&
                   std::isfinite(first) && first > 0 && std::isfinite(second) &&
                   second > 0 && std::isfinite(power) && power > 0,
               ArrayErrorCode::kNumeric);
  const double mean = std::midpoint(first, second);
  if (distance == 0) {
    return mean;
  }
  // Scaled logarithms avoid overflow in R^power and mean^-power.
  const double a = std::log(distance), b = -std::log(mean);
  const double scale = std::max(a, b);
  return std::exp(-scale - std::log(std::exp(power * (a - scale)) +
                                    std::exp(power * (b - scale))) /
                               power);
}

// Center kernels in full-rank symmetric-Loewdin OAO coordinates.
// AO labels/order survive symmetric orthogonalization; canonical/rank-reduced
// eigenvector coordinates require a different mapping and are outside this
// raw-view contract. RKB first normalizes AO diagonals before Loewdin.
// Native spinors use the actual spinor AO center map.
class SMHSpatialModel {
  template <LapackScalar, bool, bool, bool, bool, class>
  friend class SMHMicroWorkspace;

 public:
  SMHSpatialModel(
      MoleView molecule, Allocator allocator, SMHParameters parameters = {},
      std::span<const double> hardnesses = {},
      std::size_t byte_limit = kMaxAllocation,
      AoRepresentation representation = AoRepresentation::kSpherical,
      AOFrameLayout layout = AOFrameLayout::kNative,
      double small_component_scale = 1, double interaction_scale = 1)
      : frame_(MakeAOFrame(molecule, representation, layout,
                           small_component_scale)),
        spin_frame_(representation == AoRepresentation::kSpherical
                        ? MakeAOFrame(molecule, representation,
                                      AOFrameLayout::kSpinStacked)
                        : frame_),
        centers_(molecule.centers.size()) {
    ArrayRequire(representation == AoRepresentation::kSpherical ||
                     representation == AoRepresentation::kSpinor,
                 ArrayErrorCode::kLayout);
    ArrayRequire(
        layout == AOFrameLayout::kNative || layout == AOFrameLayout::kRkb,
        ArrayErrorCode::kLayout);
    parameters.Validate();
    ArrayRequire(std::isfinite(interaction_scale), ArrayErrorCode::kNumeric);
    ArrayRequire(hardnesses.empty() || hardnesses.size() == centers_,
                 ArrayErrorCode::kShape);
    const auto hardness = [&](std::size_t center) {
      if (!molecule.assignments[center].HasBasis()) {
        return 0.;
      }
      return hardnesses.empty()
                 ? SMHChemicalHardness(molecule.assignments[center].element)
                 : hardnesses[center];
    };
    for (std::size_t a = 0; a < centers_; ++a) {
      const double value = hardness(a);
      ArrayRequire(
          std::isfinite(value) &&
              (molecule.assignments[a].HasBasis() ? value > 0 : value == 0),
          ArrayErrorCode::kNumeric);
    }
    for (int i = 0; i < 2; ++i) {
      table_plan_.Add(std::array{centers_, centers_});
    }
    ArrayRequire(
        Bytes() <= std::min(byte_limit, MoleMemoryBytes(molecule.max_memory)),
        ArrayErrorCode::kWorkspace);
    tables_ = GtoAllocate<double>(allocator, table_plan_.elements);
    center_ = GtoAllocate<std::size_t>(allocator, frame_.dimension);
    std::ranges::fill(center_.Span(), centers_);
    const auto offsets =
        molecule.layout.ao_loc[static_cast<std::size_t>(representation)];
    const auto native_size =
        layout == AOFrameLayout::kRkb ? frame_.dimension / 2 : frame_.dimension;
    ArrayRequire(offsets.size() == molecule.layout.shells.size() + 1 &&
                     !offsets.empty() && offsets.front() == 0 &&
                     offsets.back() == native_size,
                 ArrayErrorCode::kShape);
    for (std::size_t s = 0; s < molecule.layout.shells.size(); ++s) {
      const auto atom = molecule.layout.shells[s].center;
      ArrayRequire(atom < centers_ && offsets[s] <= offsets[s + 1] &&
                       offsets[s + 1] <= native_size,
                   ArrayErrorCode::kLayout);
      std::fill(center_.Span().data() + offsets[s],
                center_.Span().data() + offsets[s + 1], atom);
    }
    if (layout == AOFrameLayout::kRkb) {
      // RKB small functions are center-local derivatives of these spinors.
      std::copy_n(center_.Span().data(), native_size,
                  center_.Span().data() + native_size);
    }
    for (std::size_t a = 0; a < centers_; ++a) {
      for (std::size_t b = 0; b < centers_; ++b) {
        const auto index = a * centers_ + b;
        for (std::size_t slot = 0; slot < 2; ++slot) {
          double value = 0;
          if (hardness(a) != 0 && hardness(b) != 0) {
            const auto& x = molecule.centers[a].position;
            const auto& y = molecule.centers[b].position;
            const double distance =
                std::hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
            value = interaction_scale *
                    SMHInteraction(distance, hardness(a), hardness(b),
                                   slot == 0 ? parameters.coulomb_exponent
                                             : parameters.exchange_exponent);
            ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
          }
          table_plan_.Bind(tables_.Span(), slot)[index] = value;
        }
      }
    }
  }
  ~SMHSpatialModel() = default;
  SMHSpatialModel(const SMHSpatialModel&) = delete;
  SMHSpatialModel& operator=(const SMHSpatialModel&) = delete;
  const AOFrame& SourceFrame() const& {
    return frame_;
  }
  const AOFrame& SourceFrame() const&& = delete;
  const AOFrame& SpinFrame() const& {
    ArrayRequire(frame_.representation == AoRepresentation::kSpherical,
                 ArrayErrorCode::kLayout);
    return spin_frame_;
  }
  const AOFrame& SpinFrame() const&& = delete;
  std::size_t Bytes() const {
    return ArraySizeAdd(
        sizeof(*this),
        ArraySizeAdd(table_plan_.Bytes(),
                     ArrayMultiply(frame_.dimension, sizeof(std::size_t))));
  }
  std::size_t WorkspaceElements(bool with_j = true, bool with_k = true) const {
    return ArraySizeAdd(
        with_j ? ArrayMultiply(2, centers_) : 0,
        with_k ? ArrayMultiply(frame_.dimension, frame_.dimension) : 0);
  }
  // D and outputs are in the SAME full symmetric-Loewdin OAO basis, not AO.
  // source_frame binds the original AO identity/representation; raw callers
  // guarantee the OAO transformation convention. No implicit transform or
  // Hermitian projection. Independent output/scratch permits concurrent calls.
  template <LapackScalar T>
  void ComputeOAOInto(const AOFrame& source_frame, NDArray<const T, 2> density,
                      JKOutput<T> output, std::span<T> workspace,
                      bool with_j = true, bool with_k = true,
                      GtoWrite write = GtoWrite::kAssign) const {
    ArrayRequire(source_frame == frame_, ArrayErrorCode::kLayout);
    ArrayRequire(frame_.representation != AoRepresentation::kSpinor ||
                     std::same_as<T, std::complex<double>>,
                 ArrayErrorCode::kLayout);
    const std::array inputs{DensityView<T>{frame_, density}};
    const std::array outputs{output};
    CheckJKBindings(frame_, 1, std::span<const DensityView<T>>(inputs),
                    std::span<const JKOutput<T>>(outputs), with_j, with_k,
                    write);
    ArrayRequire(workspace.size() >= WorkspaceElements(with_j, with_k),
                 ArrayErrorCode::kWorkspace);
    workspace = workspace.first(WorkspaceElements(with_j, with_k));
    ArrayCheckScratch(workspace, density);
    const auto disjoint = [&](const auto& view) {
      ArrayCheckScratch(workspace, view);
      ArrayCheckScratch(std::span(this, 1), view);
      ArrayCheckScratch(tables_.Span(), view);
      ArrayCheckScratch(center_.Span(), view);
    };
    if (with_j) {
      disjoint(output.j);
    }
    if (with_k) {
      disjoint(output.k);
    }
    ArrayRequire(
        !ArrayRangesOverlap(workspace.data(), workspace.size_bytes(),
                            tables_.Data(), tables_.Size() * sizeof(double)) &&
            !ArrayRangesOverlap(workspace.data(), workspace.size_bytes(),
                                center_.Data(),
                                center_.Size() * sizeof(std::size_t)) &&
            !ArrayRangesOverlap(workspace.data(), workspace.size_bytes(), this,
                                sizeof(*this)),
        ArrayErrorCode::kAliasing);
    const auto n = frame_.dimension;
    auto population = workspace.first(with_j ? centers_ : 0);
    auto diagonal = workspace.subspan(population.size(), population.size());
    auto exchange = workspace.subspan(2 * population.size());
    const auto coulomb =
        tables_.Span().subspan(table_plan_.offsets[0], table_plan_.counts[0]);
    const auto kernel =
        tables_.Span().subspan(table_plan_.offsets[1], table_plan_.counts[1]);
    if (with_j) {
      std::ranges::fill(population, T{});
      for (std::size_t i = 0; i < n; ++i) {
        population[center_.Span()[i]] += density.At({i, i});
      }
      for (std::size_t a = 0; a < centers_; ++a) {
        diagonal[a] = T{};
        for (std::size_t b = 0; b < centers_; ++b) {
          diagonal[a] += T(coulomb[a * centers_ + b]) * population[b];
        }
      }
    }
    if (with_k) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          exchange[i * n + j] =
              T(kernel[center_.Span()[i] * centers_ + center_.Span()[j]]) *
              density.At({i, j});
        }
      }
    }
    const auto publish = [&](NDArray<T, 2> target, bool j, bool check) {
      for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
          T value = j ? (row == col ? diagonal[center_.Span()[row]] : T{})
                      : exchange[row * n + col];
          if (write == GtoWrite::kAccumulate) {
            value += target.At({row, col});
          }
          if (check) {
            ArrayRequire(std::isfinite(std::real(value)) &&
                             std::isfinite(std::imag(value)),
                         ArrayErrorCode::kNumeric);
          } else {
            target.At({row, col}) = value;
          }
        }
      }
    };
    if (with_j) {
      publish(output.j, true, true);
    }
    if (with_k) {
      publish(output.k, false, true);
    }
    if (with_j) {
      publish(output.j, true, false);
    }
    if (with_k) {
      publish(output.k, false, false);
    }
  }

 private:
  AOFrame frame_, spin_frame_;
  std::size_t centers_;
  TensorMemoryPlan<double, 2> table_plan_;
  Buffer<double> tables_;
  Buffer<std::size_t> center_;
};

struct SMHMicroOptions {
  std::size_t max_iterations = 10, max_sweeps = 8;
  double level_shift = .4, block_reduction = .1;
  double density_tolerance = 1e-6, overlap_cutoff = 1e-12;
  void Validate() const {
    ArrayRequire(max_iterations && max_sweeps, ArrayErrorCode::kShape);
    (void)ArraySizeAdd(max_iterations, 1);
    ArrayRequire(std::isfinite(level_shift) && level_shift >= 0 &&
                     std::isfinite(block_reduction) && block_reduction > 0 &&
                     block_reduction < 1 && std::isfinite(density_tolerance) &&
                     density_tolerance > 0 && std::isfinite(overlap_cutoff) &&
                     overlap_cutoff > 0 && overlap_cutoff < 1,
                 ArrayErrorCode::kNumeric);
  }
};
struct SMHMicroReport {
  std::size_t iterations = 0, model_builds = 0, sweeps = 0, rotations = 0;
  double density_rms = 0, block_residual = 0;
  bool model_converged = false;
};

// Bounded model microiterations, main-text Eqs8-12/23-25.
// This never declares physical SCF convergence or evaluates exact JK/energy.
template <LapackScalar T, bool spin_stacked = false,
          bool shared_orbitals = false, bool kramers = false,
          bool no_pair = false, class Chart = SCFOrbitalChart>
class SMHMicroWorkspace {
  static constexpr bool kMapped =
      requires(const Chart& chart) { chart.RotationMembers(0); };
  static_assert(!kMapped || (!shared_orbitals && !spin_stacked && !kramers));
  static_assert(!shared_orbitals || (!spin_stacked && std::same_as<T, double>));
  static_assert(!kramers || (!spin_stacked && !shared_orbitals &&
                             std::same_as<T, std::complex<double>>));
  static_assert(!no_pair || (!spin_stacked && !shared_orbitals &&
                             std::same_as<T, std::complex<double>>));

 public:
  SMHMicroWorkspace(const SMHSpatialModel& model, NDArray<const T, 2> overlap,
                    std::span<const SCFOccupation> filling, Allocator allocator,
                    SMHMicroOptions options = {},
                    std::size_t byte_limit = kMaxAllocation,
                    std::span<const std::size_t> kramers_order = {})
      : model_(model),
        n_(spin_stacked ? model.SpinFrame().dimension
                        : model.SourceFrame().dimension),
        channels_(filling.size()),
        options_(options) {
    options.Validate();
    ArrayRequire(n_ > 0 && channels_ > 0 && channels_ <= filling_.size() &&
                     !overlap.IsDistributed() && overlap.shape()[0] == n_ &&
                     overlap.shape()[1] == n_,
                 ArrayErrorCode::kShape);
    if (model.SourceFrame().representation == AoRepresentation::kSpinor) {
      ArrayRequire(std::same_as<T, std::complex<double>> && channels_ == 1 &&
                       filling[0].weight == 1,
                   ArrayErrorCode::kLayout);
    }
    ArrayRequire(no_pair == (model.SourceFrame().layout == AOFrameLayout::kRkb),
                 ArrayErrorCode::kLayout);
    if constexpr (no_pair) {
      RkbSCFOrbitals::ValidateFrame(Frame());
      ArrayRequire(
          (kMapped || filling[0].first == n_ / 2) && filling[0].count <= n_ / 2,
          ArrayErrorCode::kLayout);
      for (std::size_t i = 0; i < n_ / 2; ++i) {
        for (std::size_t j = n_ / 2; j < n_; ++j) {
          ArrayRequire(overlap.At({i, j}) == T{} && overlap.At({j, i}) == T{},
                       ArrayErrorCode::kLayout);
        }
      }
    }
    if constexpr (spin_stacked) {
      static_assert(std::same_as<T, std::complex<double>>);
      ArrayRequire(channels_ == 1, ArrayErrorCode::kLayout);
      const auto m = n_ / 2;
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
          ArrayRequire(overlap.At({i, j}) == overlap.At({i + m, j + m}) &&
                           overlap.At({i, j + m}) == T{} &&
                           overlap.At({i + m, j}) == T{},
                       ArrayErrorCode::kLayout);
        }
      }
    }
    for (std::size_t h = 0; h < channels_; ++h) {
      const auto f = filling[h];
      ArrayRequire(f.first <= n_ && f.count <= n_ - f.first &&
                       (f.weight == 1 || f.weight == 2),
                   ArrayErrorCode::kLayout);
      filling_[h] = f;
      if constexpr (spin_stacked) {
        ArrayRequire(f.weight == 1, ArrayErrorCode::kLayout);
      }
    }
    if constexpr (shared_orbitals) {
      ArrayRequire(
          channels_ == 2 && filling_[0].weight == 1 && filling_[1].weight == 1,
          ArrayErrorCode::kLayout);
    }
    if constexpr (kramers) {
      ArrayRequire(
          model.SourceFrame().representation == AoRepresentation::kSpinor &&
              n_ % 2 == 0 && kramers_order.size() == n_ &&
              filling_[0].first % 2 == 0 && filling_[0].count % 2 == 0,
          ArrayErrorCode::kLayout);
      for (std::size_t i = 0; i < n_; ++i) {
        ArrayRequire(kramers_order[i] < n_, ArrayErrorCode::kBounds);
        for (std::size_t j = 0; j < i; ++j) {
          ArrayRequire(kramers_order[i] != kramers_order[j],
                       ArrayErrorCode::kLayout);
        }
      }
      for (std::size_t i = 0; i < n_ / 2; ++i) {
        ArrayRequire(model.center_.Span()[kramers_order[i]] ==
                         model.center_.Span()[kramers_order[n_ / 2 + i]],
                     ArrayErrorCode::kLayout);
      }
    } else {
      ArrayRequire(kramers_order.empty(), ArrayErrorCode::kLayout);
    }
    const auto whitening = WhiteningWorkspace<T>(n_, false);
    (void)ArrayMultiply(
        ArrayMultiply(options.max_iterations, channels_),
        ArrayMultiply(options.max_sweeps, ArrayMultiply(n_, n_)));
    for (int i = 0; i < 2; ++i) {
      plan_.Add(std::array{n_, n_});
    }
    for (int i = 0; i < 4; ++i) {
      plan_.Add(std::array{channels_, n_, n_});
    }
    plan_.Add(std::array{2 * channels_, n_, n_});
    for (int i = 0; i < 2; ++i) {
      plan_.Add(std::array{n_, n_});
    }
    plan_.Add(std::array{std::max(
        {whitening.scalar, model.WorkspaceElements(),
         shared_orbitals ? ArrayMultiply(channels_, ArrayMultiply(n_, n_))
                         : 0})});
    if constexpr (shared_orbitals || kMapped) {
      plan_.Add(std::array{channels_, n_});
    }
    real_elements_ = ArraySizeAdd(n_, whitening.real);
    ArrayRequire(PreparationBytes() <= byte_limit, ArrayErrorCode::kWorkspace);
    numeric_ = GtoAllocate<T>(allocator, plan_.elements);
    if constexpr (kMapped) {
      ArrayRequire(channels_ == 1, ArrayErrorCode::kLayout);
      charts_[0].emplace(Chart::Reserve(n_, channels_, allocator));
      active_[0] = GtoAllocate<std::uint8_t>(allocator, n_);
      label_resource_[0].emplace(allocator);
      labels_[0].emplace(&*label_resource_[0]);
      labels_[0]->resize(n_);
      ArrayRequire(PreparationBytes() <= byte_limit,
                   ArrayErrorCode::kWorkspace);
    }
    if constexpr (kramers) {
      order_[0] = GtoAllocate<std::size_t>(allocator, n_);
      std::ranges::copy(kramers_order, order_[0].Span().begin());
      CheckTimeEven(overlap);
    }
    auto real = GtoAllocate<double>(allocator, real_elements_);
    const SCFProblemView<T> problem{Frame(), overlap, {}, 0};
    if constexpr (no_pair) {
      (void)RkbSCFOrbitals::PrepareMetric(problem, Matrix(8));
    } else {
      CopyInto(overlap, Matrix(8));
    }
    WhiteningOptions metric;
    metric.method = Whitening::kSymmetric;
    metric.relative_cutoff = options.overlap_cutoff;
    const auto result = WhitenInto(
        Matrix(8).AsConst(), Matrix(0),
        NDArray<double, 1>(real.Span().first(n_), {n_}),
        LapackWorkspace<T>{Part(9), real.Span().subspan(n_), {}}, metric);
    ArrayRequire(result.status == SolverStatus::kConverged && result.rank == n_,
                 ArrayErrorCode::kNumeric);
    if constexpr (no_pair) {
      RkbSCFOrbitals::FinishMetric(problem, Matrix(0));
    }
    // Y=X^dagger*S is the inverse map; diagonal-normalized RKB X/Y need not
    // be Hermitian, unlike unscaled symmetric Loewdin X/Y.
    MatmulInto(Matrix(0).Adjoint(), no_pair ? overlap : Matrix(8).AsConst(),
               Matrix(1));
  }
  SMHMicroWorkspace(const SMHSpatialModel&&, NDArray<const T, 2>,
                    std::span<const SCFOccupation>, Allocator,
                    SMHMicroOptions = {}, std::size_t = kMaxAllocation,
                    std::span<const std::size_t> = {}) = delete;
  ~SMHMicroWorkspace() = default;
  SMHMicroWorkspace(const SMHMicroWorkspace&) = delete;
  SMHMicroWorkspace& operator=(const SMHMicroWorkspace&) = delete;
  std::size_t Bytes() const {
    const auto mapped = [&] {
      if constexpr (kMapped) {
        return ArraySizeAdd(
            Chart::ReservedMetadataBytes(n_, channels_),
            ArraySizeAdd(n_,
                         ArrayMultiply(labels_[0] ? labels_[0]->capacity() : n_,
                                       sizeof(SymmetryBasisLabel))));
      } else {
        return std::size_t{};
      }
    }();
    return ArraySizeAdd(
        ArraySizeAdd(sizeof(*this), plan_.Bytes()),
        ArraySizeAdd(mapped,
                     kramers ? ArrayMultiply(n_, sizeof(std::size_t)) : 0));
  }
  std::size_t PreparationBytes() const {
    return ArraySizeAdd(Bytes(), ArrayMultiply(real_elements_, sizeof(double)));
  }
  // C is input/output; D is overwrite-only. The explicit F/D anchors MUST be
  // paired (Appendix26/27); anchor D may alias exactly the output D. F, orbital
  // energies and occupations remain unchanged and need the next true macro
  // Fock before describing a complete physical state. Failure preserves C/D.
  // combine is the existing method FockInto algebra on private model JK/zeroH;
  // its state binds only F. Other state fields are deliberately unbound.
  // Shared ROHF additionally supplies orbital_operator(state,identity,scratch,
  // effective). Its D/F/C/occupation inputs are read-only; energies are
  // unbound.
  template <class Combine, class OrbitalOperator = std::nullptr_t>
  SMHMicroReport RefineInto(SCFStateView<T> state,
                            std::span<const T> anchor_density,
                            std::span<const T> anchor_fock, Combine&& combine,
                            OrbitalOperator&& orbital_operator = nullptr) {
    return RefineInto(state, anchor_density, anchor_fock,
                      std::forward<Combine>(combine),
                      std::forward<OrbitalOperator>(orbital_operator), nullptr);
  }
  template <class Combine, class OrbitalOperator, class Orbitals>
  SMHMicroReport RefineInto(SCFStateView<T> state,
                            std::span<const T> anchor_density,
                            std::span<const T> anchor_fock, Combine&& combine,
                            OrbitalOperator&& orbital_operator,
                            const Orbitals& orbitals) {
    static_assert(
        shared_orbitals ==
        !std::same_as<std::remove_cvref_t<OrbitalOperator>, std::nullptr_t>);
    Validate(state, anchor_density, anchor_fock, orbitals);
    if constexpr (shared_orbitals || kMapped) {
      std::ranges::copy(state.occupations, Part(10).begin());
    }
    if constexpr (kMapped) {
      static_assert(std::same_as<Chart, SCFOrbitalChartFor<Orbitals>>);
      const auto labels = orbitals.SymmetryLabels(0);
      ArrayRequire(labels.size() == n_, ArrayErrorCode::kLayout);
      std::ranges::copy(labels, Labels().begin());
      std::size_t electronic = 0;
      for (std::size_t i = 0; i < n_; ++i) {
        active_[0].Span()[i] = orbitals.SOSCFActive(n_, i);
        electronic += active_[0].Span()[i];
        if constexpr (no_pair) {
          const auto c = .5 / Frame().small_component_scale;
          ArrayRequire(
              std::isfinite(state.energies[i]) &&
                  bool(active_[0].Span()[i]) == (state.energies[i] > -c * c),
              ArrayErrorCode::kLayout);
        }
        ArrayRequire(active_[0].Span()[i] || state.occupations[i] == 0,
                     ArrayErrorCode::kLayout);
      }
      ArrayRequire(!no_pair || electronic == n_ / 2, ArrayErrorCode::kLayout);
      charts_[0]->Reset(
          NDArray<const double, 2>(state.occupations, {1, n_}), Labels(),
          active_[0].Span(), [&](std::size_t p, std::size_t q) {
            if constexpr (requires { orbitals.SOSCFPair(0, p, q); }) {
              return orbitals.SOSCFPair(0, p, q);
            } else {
              return true;
            }
          });
    }
    SMHMicroReport report;
    for (std::size_t h = 0; h < channels_; ++h) {
      MatmulInto(Matrix(1), state.Coefficients(h), Matrix(2, h));
      if constexpr (kramers) {
        CheckPairing(Matrix(2, h).AsConst());
      }
      MatmulInto(Matrix(2, h).Adjoint(), Matrix(2, h), Matrix(7));
      for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t j = 0; j < n_; ++j) {
          ArrayRequire(std::abs(Matrix(7).At({i, j}) - T(i == j)) <= 1e-9,
                       ArrayErrorCode::kNumeric);
        }
      }
      Congruence(Matrix(1).AsConst(), Input(anchor_density, h), Matrix(3, h));
      Congruence(Matrix(0).Adjoint(), Input(anchor_fock, h), Matrix(5, h));
      if constexpr (kMapped) {
        Congruence(Matrix(2, h).Adjoint(), Matrix(3, h).AsConst(), Matrix(8));
        CheckMappedOperator(Matrix(8).AsConst());
        Congruence(Matrix(2, h).Adjoint(), Matrix(5, h).AsConst(), Matrix(8));
        CheckMappedOperator(Matrix(8).AsConst());
      }
    }
    Potential(combine, report);
    for (std::size_t h = 0; h < channels_; ++h) {
      CopyInto(Matrix(4, h), Matrix(5, h), T{-1}, T{1});
      SCFCheckHermitian(Matrix(5, h).AsConst());
      Density(Matrix(2, h).AsConst(), Matrix(3, h), h);
    }
    for (; report.iterations < options_.max_iterations;) {
      Potential(combine, report);
      double change = 0;
      report.block_residual = 0;
      for (std::size_t h = 0; h < channels_; ++h) {
        CopyInto(Matrix(5, h), Matrix(4, h), T{1}, T{1});
      }
      if constexpr (shared_orbitals) {
        FillInto(Matrix(8), T{});
        for (std::size_t i = 0; i < n_; ++i) {
          Matrix(8).At({i, i}) = T{1};
        }
        const auto effective = Part(9).first(channels_ * n_ * n_);
        std::ranges::fill(effective, std::numeric_limits<T>::quiet_NaN());
        const SCFStateView<T> proposed{Frame(), channels_, Part(3), Part(4),
                                       Part(2), {},        Part(10)};
        orbital_operator(proposed, Matrix(8).AsConst(), Part(6), effective);
        for (std::size_t h = 0; h < channels_; ++h) {
          SCFCheckHermitian(Input(effective, h));
        }
        MatmulInto(Input(effective, 0), Matrix(2), Matrix(7));
        MatmulInto(Matrix(2).Adjoint(), Matrix(7), Matrix(8));
        BlockDiagonalize(Matrix(8), Matrix(2), 0, report);
        CopyInto(Matrix(2), Matrix(2, 1));
      } else {
        for (std::size_t h = 0; h < channels_; ++h) {
          MatmulInto(Matrix(4, h), Matrix(2, h), Matrix(7));
          MatmulInto(Matrix(2, h).Adjoint(), Matrix(7), Matrix(8));
          BlockDiagonalize(Matrix(8), Matrix(2, h), h, report);
        }
      }
      for (std::size_t h = 0; h < channels_; ++h) {
        Density(Matrix(2, h).AsConst(), Matrix(8), h);
        for (std::size_t i = 0; i < n_ * n_; ++i) {
          change = std::hypot(
              change, std::abs(Matrix(8).Read(i) - Matrix(3, h).Read(i)));
        }
        CopyInto(Matrix(8), Matrix(3, h));
      }
      ++report.iterations;
      report.density_rms =
          change / std::sqrt(static_cast<double>(channels_ * n_ * n_));
      ArrayRequire(std::isfinite(report.density_rms), ArrayErrorCode::kNumeric);
      if (report.density_rms <= options_.density_tolerance) {
        report.model_converged = true;
        break;
      }
    }
    // Reuse dead J/K storage for all AO candidates before publishing either.
    for (std::size_t h = 0; h < channels_; ++h) {
      MatmulInto(Matrix(0), Matrix(2, h), Matrix(6, h));
      if constexpr (no_pair) {
        // Keep the exact macro's sea gauge bit-for-bit; it is not a virtual
        // space. Only its positive-energy complement was rotated.
        for (std::size_t i = 0; i < n_; ++i) {
          for (std::size_t j = 0; j < n_; ++j) {
            if constexpr (kMapped) {
              if (!active_[0].Span()[j]) {
                Matrix(6, h).At({i, j}) = state.Coefficients(h).At({i, j});
              }
            } else {
              if (j < n_ / 2) {
                Matrix(6, h).At({i, j}) = state.Coefficients(h).At({i, j});
              }
            }
          }
        }
      }
      Density(Matrix(6, h).AsConst(), Matrix(6, channels_ + h), h);
    }
    for (auto value : Part(6)) {
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    }
    if constexpr (kramers) {
      CheckPairing(Matrix(6).AsConst());
      CheckTimeEven(Matrix(6, 1).AsConst());
    }
    for (std::size_t h = 0; h < channels_; ++h) {
      CopyInto(Matrix(6, h), state.Coefficients(h));
      CopyInto(Matrix(6, channels_ + h), state.Density(h));
    }
    return report;
  }

 private:
  const AOFrame& Frame() const {
    if constexpr (spin_stacked) {
      return model_.SpinFrame();
    } else {
      return model_.SourceFrame();
    }
  }
  std::span<T> Part(std::size_t slot) {
    return plan_.Bind(numeric_.Span(), slot);
  }
  NDArray<T, 2> Matrix(std::size_t slot, std::size_t index = 0) {
    const auto square = n_ * n_;
    return {Part(slot).subspan(index * square, square), {n_, n_}};
  }
  NDArray<const T, 2> Input(std::span<const T> values, std::size_t h) const {
    return {values.subspan(h * n_ * n_, n_ * n_), {n_, n_}};
  }
  bool Occupied(std::size_t h, std::size_t i) const {
    if constexpr (shared_orbitals || kMapped) {
      return numeric_.Span()[plan_.offsets[10] + h * n_ + i] != T{};
    } else {
      return i >= filling_[h].first &&
             i - filling_[h].first < filling_[h].count;
    }
  }
  bool Rotates(std::size_t h, std::size_t i, std::size_t a) const {
    if constexpr (shared_orbitals) {
      return i < a && (Occupied(0, i) != Occupied(0, a) ||
                       Occupied(1, i) != Occupied(1, a));
    } else {
      return (!no_pair || a >= n_ / 2) && !Occupied(h, a);
    }
  }
  void Congruence(NDArray<const T, 2> map, NDArray<const T, 2> input,
                  NDArray<T, 2> output) {
    MatmulInto(map, input, Matrix(7));
    MatmulInto(Matrix(7), map.Adjoint(), output);
  }
  void Density(NDArray<const T, 2> c, NDArray<T, 2> d, std::size_t h) {
    auto weighted = Matrix(7);
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = 0; j < n_; ++j) {
        weighted.At({i, j}) =
            Occupied(h, j) ? c.At({i, j}) * T(filling_[h].weight) : T{};
      }
    }
    MatmulInto(weighted, c.Adjoint(), d);
  }
  template <class Combine>
  void Potential(Combine& combine, SMHMicroReport& report) {
    std::array<JKOutput<T>, spin_stacked ? 4 : 2> jk;
    if constexpr (spin_stacked) {
      for (std::size_t a = 0; a < 2; ++a) {
        for (std::size_t b = 0; b < 2; ++b) {
          jk[2 * a + b] = {
              a == b ? SpinorBlock(Matrix(6), a, b) : NDArray<T, 2>{},
              SpinorBlock(Matrix(6, 1), a, b)};
          model_.ComputeOAOInto(model_.SourceFrame(),
                                SpinorBlock(Matrix(3).AsConst(), a, b),
                                jk[2 * a + b], Part(9), a == b, true);
        }
      }
    } else {
      for (std::size_t h = 0; h < channels_; ++h) {
        jk[h] = {Matrix(6, 2 * h), Matrix(6, 2 * h + 1)};
        model_.ComputeOAOInto(model_.SourceFrame(), Matrix(3, h).AsConst(),
                              jk[h], Part(9));
      }
    }
    FillInto(Matrix(8), T{});
    const SCFStateView<T> proposed{Frame(), channels_, {}, Part(4), {}, {}, {}};
    std::ranges::fill(Part(4), T(std::numeric_limits<double>::quiet_NaN()));
    ++report.model_builds;
    combine(
        proposed, Matrix(8).AsConst(),
        std::span<const JKOutput<T>>(jk).first(spin_stacked ? 4 : channels_),
        Part(4));
    for (std::size_t h = 0; h < channels_; ++h) {
      SCFCheckHermitian(Matrix(4, h).AsConst());
      if constexpr (kramers) {
        CheckTimeEven(Matrix(4, h).AsConst());
      }
      if constexpr (kMapped) {
        Congruence(Matrix(2, h).Adjoint(), Matrix(4, h).AsConst(), Matrix(8));
        CheckMappedOperator(Matrix(8).AsConst());
      }
    }
  }
  double OffDiagonal(NDArray<const T, 2> f, std::size_t h) const {
    double result = 0;
    if constexpr (kMapped) {
      for (const auto pair : charts_[0]->Pairs()) {
        result = std::max(result, std::abs(f.At({pair[0], pair[1]})));
      }
      return result;
    }
    for (std::size_t i = 0; i < n_; ++i) {
      if constexpr (!shared_orbitals) {
        if (!Occupied(h, i)) {
          continue;
        }
      }
      for (std::size_t a = 0; a < n_; ++a) {
        if (Rotates(h, i, a)) {
          result = std::max(result, std::abs(f.At({i, a})));
        }
      }
    }
    return result;
  }
  void BlockDiagonalize(NDArray<T, 2> f, NDArray<T, 2> c, std::size_t h,
                        SMHMicroReport& report) {
    SCFCheckHermitian(f.AsConst());
    if constexpr (kMapped) {
      CheckMappedOperator(f.AsConst());
    }
    for (std::size_t a = 0; a < n_; ++a) {
      const auto weight = [&] {
        if constexpr (shared_orbitals) {
          return 1 - .5 * (double(Occupied(0, a)) + double(Occupied(1, a)));
        } else {
          if constexpr (kMapped) {
            return double(active_[0].Span()[a] && !Occupied(h, a));
          } else {
            return double((!no_pair || a >= n_ / 2) && !Occupied(h, a));
          }
        }
      }();
      if (weight != 0) {
        const T shifted = f.At({a, a}) + T(options_.level_shift * weight);
        ArrayRequire(SolverFinite(shifted), ArrayErrorCode::kNumeric);
        f.At({a, a}) = shifted;
      }
    }
    double residual = OffDiagonal(f.AsConst(), h);
    const double target = options_.block_reduction * residual;
    for (std::size_t sweep = 0;
         sweep < options_.max_sweeps && residual > target; ++sweep) {
      if constexpr (kMapped) {
        for (std::size_t k = 0; k < charts_[0]->Coordinates(); ++k) {
          const auto pair = charts_[0]->Pairs()[k];
          const auto i = Occupied(h, pair[0]) ? pair[0] : pair[1];
          const auto a = i == pair[0] ? pair[1] : pair[0];
          T off = f.At({i, a});
          if constexpr (Chart::kRealCoordinates) {
            off = T(std::real(off));
          }
          const double magnitude = std::abs(off);
          if (magnitude == 0) {
            continue;
          }
          const double half_gap =
              std::midpoint(-double(std::real(f.At({i, i}))),
                            double(std::real(f.At({a, a}))));
          double angle = .5 * std::atan2(magnitude, std::abs(half_gap));
          if (half_gap < 0) {
            angle = -angle;
          }
          const double cosine = std::cos(angle);
          T sine = -ArrayConjugate(off) / T(magnitude) * T(std::sin(angle));
          if (i != pair[0]) {
            sine = -ArrayConjugate(sine);
          }
          const auto members = charts_[0]->RotationMembers(k);
          const auto coordinate = sine * std::sqrt(double(members));
          for (std::size_t row = 0; row < members; ++row) {
            const auto member = charts_[0]->RotationPair(k, row);
            Rotate(f, c, member[0], member[1], cosine,
                   charts_[0]->RotationValue(k, row, coordinate));
          }
          ++report.rotations;
        }
      } else {
        for (std::size_t i = 0; i < n_; ++i) {
          if constexpr (kramers) {
            if (i % 2 != 0) {
              continue;
            }
          }
          if constexpr (!shared_orbitals) {
            if (!Occupied(h, i)) {
              continue;
            }
          }
          for (std::size_t a = 0; a < n_; ++a) {
            if (!Rotates(h, i, a)) {
              continue;
            }
            const T off = f.At({i, a});
            const double magnitude = std::abs(off);
            if (magnitude == 0) {
              continue;
            }
            const double half_gap =
                std::midpoint(-double(std::real(f.At({i, i}))),
                              double(std::real(f.At({a, a}))));
            double angle = .5 * std::atan2(magnitude, std::abs(half_gap));
            if (half_gap < 0) {
              angle = -angle;
            }
            const double cosine = std::cos(angle);
            const T sine =
                -ArrayConjugate(off) / T(magnitude) * T(std::sin(angle));
            Rotate(f, c, i, a, cosine, sine);
            if constexpr (kramers) {
              // MO columns are [c,Theta c]. Direct and crossed coordinates
              // have conjugate and opposite-conjugate partners respectively.
              Rotate(f, c, i + 1, a ^ 1U, cosine,
                     T(a % 2 == 0 ? 1 : -1) * ArrayConjugate(sine));
            }
            ++report.rotations;
          }
        }
      }
      ++report.sweeps;
      residual = OffDiagonal(f.AsConst(), h);
      ArrayRequire(std::isfinite(residual), ArrayErrorCode::kNumeric);
    }
    SCFCheckHermitian(f.AsConst());
    report.block_residual = std::max(report.block_residual, residual);
  }
  void Rotate(NDArray<T, 2> f, NDArray<T, 2> c, std::size_t i, std::size_t a,
              double cosine, T sine) {
    for (auto matrix : {c, f}) {
      for (std::size_t row = 0; row < n_; ++row) {
        const T p = matrix.At({row, i}), q = matrix.At({row, a});
        matrix.At({row, i}) = T(cosine) * p + sine * q;
        matrix.At({row, a}) = -ArrayConjugate(sine) * p + T(cosine) * q;
      }
    }
    for (std::size_t col = 0; col < n_; ++col) {
      const T p = f.At({i, col}), q = f.At({a, col});
      f.At({i, col}) = T(cosine) * p + ArrayConjugate(sine) * q;
      f.At({a, col}) = -sine * p + T(cosine) * q;
    }
  }
  std::span<SymmetryBasisLabel> Labels() {
    return *labels_[0];
  }
  std::span<const SymmetryBasisLabel> Labels() const {
    return *labels_[0];
  }
  void CheckMappedOperator(NDArray<const T, 2> matrix) const {
    if constexpr (kMapped) {
      using Group = typename Chart::GroupType;
      const auto check = CheckSolverHermitian(matrix);
      ArrayRequire(check.finite && check.defect <= 1e-10 * check.scale &&
                       SymmetrySchurDefect<Group>(matrix, Labels()) <=
                           1e-10 * check.scale,
                   ArrayErrorCode::kLayout);
      if constexpr (Chart::kTimeReversal) {
        ArrayRequire(SymmetryKramersEigensolver<Group>::ReversalDefect(
                         matrix, Labels()) <= 1e-10,
                     ArrayErrorCode::kLayout);
      }
    }
  }
  void CheckTimeEven(NDArray<const T, 2> input) {
    if constexpr (kramers) {
      for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t j = 0; j < n_; ++j) {
          Matrix(8).At({i, j}) =
              input.At({order_[0].Span()[i], order_[0].Span()[j]});
        }
      }
      KramersCheckHermitian(Matrix(8).AsConst(), 1e-11);
    }
  }
  void CheckPairing(NDArray<const T, 2> c) const {
    if constexpr (kramers) {
      for (std::size_t j = 0; j < n_; j += 2) {
        double scale = 0;
        for (std::size_t i = 0; i < n_; ++i) {
          for (std::size_t member = 0; member < 2; ++member) {
            const double magnitude = std::abs(c.At({i, j + member}));
            ArrayRequire(std::isfinite(magnitude), ArrayErrorCode::kNumeric);
            scale = std::max(scale, magnitude);
          }
        }
        ArrayRequire(scale > 0, ArrayErrorCode::kLayout);
        for (std::size_t i = 0; i < n_ / 2; ++i) {
          const auto u = order_[0].Span()[i], v = order_[0].Span()[n_ / 2 + i];
          ArrayRequire(std::abs(c.At({u, j + 1}) / scale +
                                std::conj(c.At({v, j})) / scale) <= 1e-9 &&
                           std::abs(c.At({v, j + 1}) / scale -
                                    std::conj(c.At({u, j})) / scale) <= 1e-9,
                       ArrayErrorCode::kLayout);
        }
      }
    }
  }
  template <class Orbitals>
  void Validate(SCFStateView<T> state, std::span<const T> d,
                std::span<const T> f, const Orbitals&) {
    const auto count = channels_ * n_ * n_, columns = channels_ * n_;
    ArrayRequire(state.frame == Frame(), ArrayErrorCode::kLayout);
    ArrayRequire(
        state.channels == channels_ && state.coefficients.size() == count &&
            state.density.size() == count && state.fock.size() == count &&
            state.energies.size() == columns &&
            state.occupations.size() == columns && d.size() == count &&
            f.size() == count,
        ArrayErrorCode::kShape);
    const NDArray<T, 2> c(state.coefficients, {channels_ * n_, n_}),
        out(state.density, {channels_ * n_, n_});
    ArrayCheckOutput(c, out);
    for (auto range : {std::as_bytes(state.fock), std::as_bytes(state.energies),
                       std::as_bytes(state.occupations), std::as_bytes(f)}) {
      ArrayCheckScratch(range, c, out);
    }
    ArrayCheckScratch(d, c);
    if (d.data() != state.density.data()) {
      ArrayCheckScratch(d, out);
    }
    for (auto output : {c, out}) {
      ArrayCheckScratch(std::span(this, 1), output);
      ArrayCheckScratch(std::span(&model_, 1), output);
      ArrayCheckScratch(model_.tables_.Span(), output);
      ArrayCheckScratch(model_.center_.Span(), output);
    }
    const auto disjoint = [&](auto values) {
      ArrayRequire(
          !ArrayRangesOverlap(values.data(), values.size_bytes(),
                              numeric_.Data(), numeric_.Size() * sizeof(T)),
          ArrayErrorCode::kAliasing);
    };
    for (auto values :
         {std::as_bytes(state.coefficients), std::as_bytes(state.density),
          std::as_bytes(state.fock), std::as_bytes(state.energies),
          std::as_bytes(state.occupations), std::as_bytes(d),
          std::as_bytes(f)}) {
      disjoint(values);
      if constexpr (kMapped) {
        for (auto region : charts_[0]->Storage()) {
          ArrayRequire(!ArrayRangesOverlap(values.data(), values.size_bytes(),
                                           region.data(), region.size_bytes()),
                       ArrayErrorCode::kAliasing);
        }
        for (auto region :
             {std::as_bytes(active_[0].Span()), std::as_bytes(Labels())}) {
          ArrayRequire(!ArrayRangesOverlap(values.data(), values.size_bytes(),
                                           region.data(), region.size_bytes()),
                       ArrayErrorCode::kAliasing);
        }
      }
      if constexpr (kramers) {
        ArrayRequire(!ArrayRangesOverlap(
                         values.data(), values.size_bytes(), order_[0].Data(),
                         order_[0].Size() * sizeof(std::size_t)),
                     ArrayErrorCode::kAliasing);
      }
    }
    for (std::size_t h = 0; h < channels_; ++h) {
      SCFCheckHermitian(Input(d, h));
      SCFCheckHermitian(Input(f, h));
      if constexpr (no_pair && !kMapped) {
        ArrayRequire(
            RkbSCFOrbitals::ElectronicFirst(
                state.energies, .5 / Frame().small_component_scale) == n_ / 2,
            ArrayErrorCode::kLayout);
      }
      if constexpr (kramers) {
        CheckTimeEven(Input(d, h));
        CheckTimeEven(Input(f, h));
        CheckPairing(state.Coefficients(h).AsConst());
      }
      double count = 0;
      for (std::size_t j = 0; j < n_; ++j) {
        const auto occupation = state.occupations[h * n_ + j];
        if constexpr (shared_orbitals || kMapped) {
          ArrayRequire(occupation == 0 || occupation == 1,
                       ArrayErrorCode::kLayout);
          count += occupation;
        } else {
          ArrayRequire(occupation == (Occupied(h, j) ? filling_[h].weight : 0.),
                       ArrayErrorCode::kLayout);
        }
      }
      if constexpr (shared_orbitals || kMapped) {
        ArrayRequire(count == static_cast<double>(filling_[h].count),
                     ArrayErrorCode::kLayout);
      }
    }
    if constexpr (shared_orbitals) {
      const auto major = filling_[0].count >= filling_[1].count ? 0U : 1U;
      for (std::size_t j = 0; j < n_; ++j) {
        ArrayRequire(state.occupations[(1 - major) * n_ + j] <=
                         state.occupations[major * n_ + j],
                     ArrayErrorCode::kLayout);
      }
      for (std::size_t i = 0; i < n_ * n_; ++i) {
        ArrayRequire(state.coefficients[i] == state.coefficients[n_ * n_ + i],
                     ArrayErrorCode::kLayout);
      }
    }
    for (auto value : state.coefficients) {
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    }
  }
  const SMHSpatialModel& model_;
  std::size_t n_, channels_, real_elements_ = 0;
  std::array<SCFOccupation, 2> filling_;
  SMHMicroOptions options_;
  TensorMemoryPlan<T, shared_orbitals || kMapped ? 11 : 10> plan_;
  Buffer<T> numeric_;
  std::array<Buffer<std::size_t>, kramers ? 1 : 0> order_;
  std::array<std::optional<Chart>, kMapped ? 1 : 0> charts_;
  std::array<Buffer<std::uint8_t>, kMapped ? 1 : 0> active_;
  std::array<std::optional<PmrResource>, kMapped ? 1 : 0> label_resource_;
  std::array<std::optional<std::pmr::vector<SymmetryBasisLabel>>,
             kMapped ? 1 : 0>
      labels_;
};

}  // namespace autoqc
#endif
