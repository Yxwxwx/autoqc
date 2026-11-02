#ifndef AUTOQC_SCF_PRODUCT_HPP
#define AUTOQC_SCF_PRODUCT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hamiltonian.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/system.hpp"
#include "scf/functional.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference.hpp"
#include "scf/soscf.hpp"
#include "spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/einsum.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Species is part of the density type even when two AO frames have equal size.
// The caller owns the numeric buffer and its declared scientific provenance.
template <MatterSpecies S>
class SpeciesDensityView {
 public:
  SpeciesDensityView(const SpeciesSpec<S>& species,
                     NDArray<const double, 2> matrix,
                     DensitySymmetry symmetry = DensitySymmetry::kGeneral,
                     std::uint64_t version = 0)
      : space_(species.Space()),
        matrix_(matrix),
        symmetry_(symmetry),
        version_(version) {
    ArrayRequire(!matrix.IsDistributed() &&
                     matrix.shape()[0] == space_.Frame().dimension &&
                     matrix.shape()[1] == space_.Frame().dimension &&
                     symmetry <= DensitySymmetry::kHermitian,
                 ArrayErrorCode::kShape);
  }
  SpeciesDensityView(const SpeciesSpec<S>& species, DensityView<double> density)
      : SpeciesDensityView(species, density.matrix, density.symmetry,
                           density.version) {
    ArrayRequire(density.frame == space_.Frame(), ArrayErrorCode::kLayout);
  }
  AOFrame Frame() const {
    return space_.Frame();
  }
  NDArray<const double, 2> Matrix() const {
    return matrix_;
  }
  DensityView<double> JKDensity() const {
    return {Frame(), matrix_, symmetry_, version_};
  }

 private:
  AoSpace<S, SpatialAo, double> space_;
  NDArray<const double, 2> matrix_;
  DensitySymmetry symmetry_;
  std::uint64_t version_;
};

// Positive Coulomb kernel G[pqrs]=(pq|rs). Raw representatives, no pair
// weights. Prepare on the host with a BLAS capability snapshot. Immutable plan;
// independent output/scratch permits concurrent calls only when the backend
// supports them.
template <MatterSpecies S, MatterSpecies T>
  requires(!std::same_as<S, T>)
class CrossSpeciesCoulombPlan {
 public:
  CrossSpeciesCoulombPlan(const SpeciesSpec<S>& s, const SpeciesSpec<T>& t,
                          NDArray<const double, 4> eri,
                          EinsumExecutionPolicy execution)
      : s_(s.Space()),
        t_(t.Space()),
        matrix_(BindMatrix(s, t, eri)),
        execution_(execution) {
    ArrayRequire(execution.max_threads > 0 &&
                     execution.threading <= EinsumThreading::kGemm &&
                     BlasCapabilitiesCompatible(execution.blas),
                 ArrayErrorCode::kBackend);
    (void)ArrayMultiply(WorkspaceElements(), sizeof(double));
  }
  void RequireSpaces(const SpeciesSpec<S>& s, const SpeciesSpec<T>& t) const {
    ArrayRequire(s.Frame() == s_.Frame() && t.Frame() == t_.Frame(),
                 ArrayErrorCode::kLayout);
  }
  template <class U, std::size_t rank>
  void CheckOutput(NDArray<U, rank> output) const {
    ArrayCheckOutput(output, matrix_);
    ArrayCheckScratch(std::span(this, 1), output);
  }
  std::size_t WorkspaceElements() const {
    return ArraySizeAdd(matrix_.shape()[0], matrix_.shape()[1]);
  }
  std::size_t WorkspaceBytes() const {
    return ArrayMultiply(WorkspaceElements(), sizeof(double));
  }
  void ComputeInto(std::span<const SpeciesDensityView<S>> ds,
                   std::span<const SpeciesDensityView<T>> dt,
                   NDArray<double, 2> js, NDArray<double, 2> jt,
                   std::span<double> workspace) const {
    Validate(ds, dt, js, jt, workspace);
    int threads = execution_.threading == EinsumThreading::kSerial
                      ? 1
                      : execution_.max_threads;
#ifdef _OPENMP
    if (omp_get_level() != 0) {
      ArrayRequire(
          execution_.blas.concurrent_calls == BlasSupport::kSupported &&
              (execution_.blas.local_thread_override ||
               execution_.blas.fixed_threads == 1),
          ArrayErrorCode::kThread);
      threads = 1;
    }
#endif
    if (!execution_.blas.local_thread_override) {
      ArrayRequire(execution_.blas.fixed_threads > 0 &&
                       execution_.blas.fixed_threads <= threads,
                   ArrayErrorCode::kThread);
    }
    const BlasThreadScope scope(execution_.blas.local_thread_override ? threads
                                                                      : 0);
    const auto a = matrix_.shape()[0], b = matrix_.shape()[1];
    auto first = workspace.first(a), second = workspace.subspan(a, b);
    const auto pack = [](auto densities, auto frame, std::span<double> values) {
      const auto n = frame.dimension;
      const NDArray<double, 2> out(values, {n, n});
      bool initial = true;
      for (const auto& density : densities) {
        CopyInto(density.Matrix().TransposeView({1, 0}), out, 1.,
                 initial ? 0. : 1.);
        initial = false;
      }
    };
    pack(ds, s_.Frame(), first);
    pack(dt, t_.Frame(), second);
    const NDArray<const double, 2> ps(first, {a, 1}), pt(second, {b, 1});
    const NDArray<double, 2> out_s(js.Storage(), {a, 1}, {1, 1}, js.Origin()),
        out_t(jt.Storage(), {b, 1}, {1, 1}, jt.Origin());
    MatmulInto(matrix_, pt, out_s);
    MatmulInto(matrix_.TransposeView({1, 0}), ps, out_t);
  }
  double Energy(std::span<const SpeciesDensityView<S>> ds,
                NDArray<const double, 2> js) const {
    const auto n = s_.Frame().dimension;
    ArrayRequire(
        std::ranges::equal(js.shape(), std::array{n, n}) && !js.IsDistributed(),
        ArrayErrorCode::kShape);
    double result = 0;
    for (const auto& d : ds) {
      ArrayRequire(d.Frame() == s_.Frame(), ArrayErrorCode::kLayout);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          result += d.Matrix().At({j, i}) * js.At({i, j});
        }
      }
    }
    ArrayRequire(std::isfinite(result), ArrayErrorCode::kNumeric);
    return result;
  }

 private:
  static NDArray<const double, 2> BindMatrix(const SpeciesSpec<S>& s,
                                             const SpeciesSpec<T>& t,
                                             NDArray<const double, 4> eri) {
    ArrayRequire(s.Frame().representation == t.Frame().representation &&
                     !eri.IsDistributed() && !eri.IsConjugated() &&
                     eri.IsContiguous(ArrayOrder::kRowMajor),
                 ArrayErrorCode::kLayout);
    const auto n = s.Frame().dimension, m = t.Frame().dimension;
    ArrayRequire(std::ranges::equal(eri.shape(), std::array{n, n, m, m}),
                 ArrayErrorCode::kShape);
    const auto a = ArrayMultiply(n, n), b = ArrayMultiply(m, m);
    ArrayRequire(
        a <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
            b <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
        ArrayErrorCode::kOverflow);
    return NDArray<const double, 2>(eri.Storage(), {a, b},
                                    {static_cast<std::ptrdiff_t>(b), 1},
                                    eri.Origin());
  }
  void Validate(std::span<const SpeciesDensityView<S>> ds,
                std::span<const SpeciesDensityView<T>> dt,
                NDArray<double, 2> js, NDArray<double, 2> jt,
                std::span<double> workspace) const {
    ArrayRequire(!ds.empty() && !dt.empty(), ArrayErrorCode::kShape);
    ArrayRequire(workspace.size() >= WorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    const NDArray<double, 1> work(workspace, {workspace.size()});
    const auto check = [&](auto densities, auto frame, auto out) {
      const auto n = frame.dimension;
      ArrayRequire(!out.IsDistributed() && !out.IsConjugated() &&
                       out.IsContiguous(ArrayOrder::kRowMajor) &&
                       std::ranges::equal(out.shape(), std::array{n, n}),
                   ArrayErrorCode::kShape);
      ArrayCheckOutput(out);
      ArrayCheckScratch(densities, out);
      ArrayCheckScratch(densities, work);
      for (const auto& d : densities) {
        ArrayRequire(d.Frame() == frame, ArrayErrorCode::kLayout);
        ArrayCheckOutput(out, d.Matrix());
        ArrayCheckOutput(work, d.Matrix());
      }
    };
    check(ds, s_.Frame(), js);
    check(dt, t_.Frame(), jt);
    ArrayCheckScratch(ds, jt);
    ArrayCheckScratch(dt, js);
    // Every output must also be disjoint from the other species' inputs.
    for (const auto& d : ds) {
      ArrayCheckOutput(jt, d.Matrix());
    }
    for (const auto& d : dt) {
      ArrayCheckOutput(js, d.Matrix());
    }
    ArrayCheckOutput(js, jt, matrix_);
    ArrayCheckOutput(jt, matrix_);
    ArrayCheckOutput(work, js, jt, matrix_);
    ArrayCheckScratch(std::span(this, 1), js, jt, work);
  }
  AoSpace<S, SpatialAo, double> s_;
  AoSpace<T, SpatialAo, double> t_;
  NDArray<const double, 2> matrix_;
  EinsumExecutionPolicy execution_;
};

template <MatterSpecies S, MatterSpecies T, class C, class D>
  requires(
      !std::same_as<S, T> &&
      ReferenceTraits<WaveFunction<S, SlaterDeterminant, C>>::kValid &&
      ReferenceTraits<WaveFunction<T, SlaterDeterminant, D>>::kValid &&
      (std::same_as<C, ClosedShell> || std::same_as<C, CollinearUnrestricted> ||
       std::same_as<C, SpinPolarized>) &&
      (std::same_as<D, ClosedShell> || std::same_as<D, CollinearUnrestricted> ||
       std::same_as<D, SpinPolarized>))
struct TermEvaluator<CrossSpeciesCoulomb<S, T>,
                     std::tuple<DeterminantClosure<C>, DeterminantClosure<D>>,
                     std::tuple<SpatialAo, SpatialAo>> {
  static void AccumulateInto(const CrossSpeciesCoulomb<S, T>& term,
                             NDArray<const double, 2> js,
                             NDArray<const double, 2> jt,
                             std::span<const NDArray<double, 2>> fs,
                             std::span<const NDArray<double, 2>> ft) {
    constexpr auto ns = DeterminantJKClosure<C, SpatialAo>::kChannels,
                   nt = DeterminantJKClosure<D, SpatialAo>::kChannels;
    const auto scale = term.scale * kSpeciesCharge<S> * kSpeciesCharge<T>;
    ArrayRequire(std::isfinite(scale), ArrayErrorCode::kNumeric);
    ArrayRequire(fs.size() == ns && ft.size() == nt, ArrayErrorCode::kShape);
    for (auto source : {js, jt}) {
      ArrayRequire(
          !source.IsDistributed() && source.shape()[0] == source.shape()[1],
          ArrayErrorCode::kShape);
    }
    const auto validate = [&](auto out, auto source) {
      ArrayRequire(!out.IsDistributed() &&
                       std::ranges::equal(out.shape(), source.shape()),
                   ArrayErrorCode::kShape);
      ArrayCheckOutput(out, js, jt);
      ArrayCheckScratch(fs, out);
      ArrayCheckScratch(ft, out);
      ArrayCheckScratch(std::span(&term, 1), out);
    };
    for (auto out : fs) {
      validate(out, js);
    }
    for (auto out : ft) {
      validate(out, jt);
    }
    for (std::size_t i = 0; i < fs.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        ArrayCheckOutput(fs[i], fs[j]);
      }
      for (auto out : ft) {
        ArrayCheckOutput(fs[i], out);
      }
    }
    for (std::size_t i = 0; i < ft.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        ArrayCheckOutput(ft[i], ft[j]);
      }
    }
    for (auto out : fs) {
      CopyInto(js, out, scale, 1.);
    }
    for (auto out : ft) {
      CopyInto(jt, out, scale, 1.);
    }
  }
};

// The supported local determinant closures are selected from the flattened
// product by species, independently of declaration order.
template <class W>
consteval bool SpatialMatterProductCompatible() {
  if constexpr (!requires {
                  requires ReferenceTraits<W>::kValid;
                  std::tuple_size<typename ReferenceTraits<W>::Species>::value;
                  requires(
                      std::tuple_size_v<typename ReferenceTraits<W>::Sectors> ==
                      2);
                }) {
    return false;
  } else {
    using Sectors = typename ReferenceTraits<W>::Sectors;
    using A = std::tuple_element_t<0, Sectors>;
    using B = std::tuple_element_t<1, Sectors>;
    using E = std::conditional_t<
        std::same_as<typename ReferenceTraits<A>::Species, ElectronSpecies>, A,
        B>;
    using P = std::conditional_t<
        std::same_as<typename ReferenceTraits<A>::Species, ProtonSpecies>, A,
        B>;
    using C = typename ReferenceTraits<E>::Constraint;
    return std::same_as<typename ReferenceTraits<E>::Species,
                        ElectronSpecies> &&
           std::same_as<typename ReferenceTraits<P>::Species, ProtonSpecies> &&
           (std::same_as<C, ClosedShell> ||
            std::same_as<C, CollinearUnrestricted>) &&
           std::same_as<typename ReferenceTraits<P>::Constraint, SpinPolarized>;
  }
}
template <class W>
  requires(SpatialMatterProductCompatible<W>())
struct SpatialProductBinding {
  using Sectors = typename ReferenceTraits<W>::Sectors;
  using A = std::tuple_element_t<0, Sectors>;
  using B = std::tuple_element_t<1, Sectors>;
  using ElectronReference = std::conditional_t<
      std::same_as<typename ReferenceTraits<A>::Species, ElectronSpecies>, A,
      B>;
  using ProtonReference = std::conditional_t<
      std::same_as<typename ReferenceTraits<A>::Species, ProtonSpecies>, A, B>;
  using ElectronSpace = AoSpace<ElectronSpecies, SpatialAo, double>;
  using ProtonSpace = AoSpace<ProtonSpecies, SpatialAo, double>;
  using ElectronBinding = SCFSpaceBinding<ElectronReference, ElectronSpace>;
  using ProtonBinding = SCFSpaceBinding<ProtonReference, ProtonSpace>;
  static constexpr std::array<double, 2> kOccupationWeights{
      std::same_as<typename ReferenceTraits<ElectronReference>::Constraint,
                   ClosedShell>
          ? 2.
          : 1.,
      1.};
};

// One physical functional for energy/Fock and diagonal plus mixed density
// response. S/h, JK, mixed ERI and scratch are synchronously borrowed. The
// explicit identity is supplied by the scientific model binding.
template <class W, class EJK = JKWorkspace<double>,
          class PJK = JKWorkspace<double>>
  requires(SpatialMatterProductCompatible<W>())
class SCFProductFunctional {
  using B = SpatialProductBinding<W>;
  using EPotential = SCFJKPotential<typename B::ElectronReference,
                                    typename B::ElectronSpace, EJK>;
  using PPotential =
      SCFJKPotential<typename B::ProtonReference, typename B::ProtonSpace, PJK>;
  static constexpr auto kEChannels = B::ElectronBinding::kChannels;
  static constexpr auto kPChannels = B::ProtonBinding::kChannels;
  using Cross = CrossSpeciesCoulomb<ElectronSpecies, ProtonSpecies>;
  using CrossEvaluator = TermEvaluator<
      Cross,
      std::tuple<
          typename ReferenceTraits<typename B::ElectronReference>::Closure,
          typename ReferenceTraits<typename B::ProtonReference>::Closure>,
      std::tuple<SpatialAo, SpatialAo>>;

 public:
  static std::size_t WorkspaceElements(std::size_t ne, std::size_t np) {
    const auto a = ArrayMultiply(ne, ne), b = ArrayMultiply(np, np);
    return ArraySizeAdd(ArrayMultiply(2, ArraySizeAdd(a, b)),
                        ArraySizeAdd(ArrayMultiply(2 * kEChannels, a),
                                     ArrayMultiply(2 * kPChannels, b)));
  }
  SCFProductFunctional(
      SpeciesSpec<ElectronSpecies> e, SpeciesSpec<ProtonSpecies> p,
      std::array<SCFProblemView<double>, 2> problems, EJK& ejk, PJK& pjk,
      const CrossSpeciesCoulombPlan<ElectronSpecies, ProtonSpecies>& cross,
      std::span<double> scratch, BasisDigest identity, double classical_energy,
      SameSpeciesCoulomb<ElectronSpecies> ee = {},
      SameSpeciesCoulomb<ProtonSpecies> pp = {}, Cross ep = {})
      : e_(e),
        p_(p),
        problems_(problems),
        cross_(cross),
        scratch_(scratch),
        ep_(ep),
        classical_energy_(classical_energy),
        electronic_(e.Basis().View(), e.Space(), e.Frame(), identity, ejk,
                    LocalScratch(0), ee.scale),
        protonic_(p.Basis().View(), p.Space(), p.Frame(), identity, pjk,
                  LocalScratch(1), pp.scale) {
    ArrayRequire(std::isfinite(classical_energy) && std::isfinite(ep.scale),
                 ArrayErrorCode::kNumeric);
    cross_.RequireSpaces(e, p);
    const NDArray<double, 1> workspace(scratch_, {scratch_.size()});
    cross_.CheckOutput(workspace);
    ArrayCheckScratch(std::span(this, 1), workspace);
    CheckGtoMoleculeOutput(e.Basis().View(), workspace);
    CheckGtoMoleculeOutput(p.Basis().View(), workspace);
    ArrayCheckScratch(std::span(&e.Basis(), 1), workspace);
    ArrayCheckScratch(std::span(&p.Basis(), 1), workspace);
    ArrayRequire(
        problems[0].frame == e.Frame() && problems[1].frame == p.Frame(),
        ArrayErrorCode::kLayout);
    for (const auto& problem : problems) {
      ArrayRequire(problem.nuclear_energy == 0, ArrayErrorCode::kLayout);
      for (auto matrix : {problem.overlap, problem.hcore}) {
        const auto n = problem.frame.dimension;
        ArrayRequire(!matrix.IsDistributed() &&
                         std::ranges::equal(matrix.shape(), std::array{n, n}),
                     ArrayErrorCode::kShape);
        ArrayCheckScratch(scratch_, matrix);
      }
    }
  }
  const BasisDigest& Identity() const {
    return electronic_.Identity();
  }
  double ClassicalEnergy() const {
    return classical_energy_;
  }
  std::span<double> Scratch() const {
    return scratch_;
  }
  void ValidateOccupations(
      const std::array<std::span<const SCFOccupation>, 2>& filling) const {
    const std::array expected{e_.Particles(), p_.Particles()};
    for (std::size_t s = 0; s < 2; ++s) {
      ArrayRequire(filling[s].size() == (s == 0 ? kEChannels : kPChannels),
                   ArrayErrorCode::kShape);
      double particles = 0;
      for (const auto& occupation : filling[s]) {
        ArrayRequire(occupation.weight == B::kOccupationWeights[s],
                     ArrayErrorCode::kLayout);
        particles += occupation.weight * static_cast<double>(occupation.count);
      }
      ArrayRequire(particles == static_cast<double>(expected[s]),
                   ArrayErrorCode::kShape);
    }
  }
  void ValidateStates(const std::array<SCFStateView<double>, 2>& states) const {
    for (std::size_t s = 0; s < 2; ++s) {
      const auto& state = states[s];
      const auto n = problems_[s].frame.dimension;
      const auto channels = s == 0 ? kEChannels : kPChannels;
      const auto values = ArrayMultiply(channels, ArrayMultiply(n, n));
      ArrayRequire(
          state.frame == problems_[s].frame && state.channels == channels,
          ArrayErrorCode::kLayout);
      ArrayRequire(
          state.density.size() == values && state.fock.size() == values,
          ArrayErrorCode::kShape);
      for (auto buffer : {state.density, state.fock, state.coefficients,
                          state.energies, state.occupations}) {
        const NDArray<double, 1> out(buffer, {buffer.size()});
        cross_.CheckOutput(out);
        ArrayCheckScratch(scratch_, out);
        ArrayCheckScratch(std::span(this, 1), out);
        for (const auto& problem : problems_) {
          ArrayCheckOutput(out, problem.overlap, problem.hcore);
        }
      }
    }
  }
  void operator()(const std::array<SCFStateView<double>, 2>& states,
                  std::span<double> effective) const {
    ValidateStates(states);
    const auto a = states[0].fock.size(), b = states[1].fock.size();
    ArrayRequire(effective.size() == ArraySizeAdd(a, b),
                 ArrayErrorCode::kShape);
    const NDArray<double, 1> out(effective, {effective.size()});
    cross_.CheckOutput(out);
    ArrayCheckScratch(scratch_, out);
    for (const auto& problem : problems_) {
      ArrayCheckOutput(out, problem.overlap, problem.hcore);
    }
    for (const auto& state : states) {
      for (auto buffer : {state.density, state.fock, state.coefficients,
                          state.energies, state.occupations}) {
        ArrayCheckScratch(buffer, out);
      }
    }
    electronic_.FockInto(states[0], problems_[0].hcore, effective.first(a));
    protonic_.FockInto(states[1], problems_[1].hcore, effective.subspan(a));
    AddCross(states[0], states[1]);
    std::ranges::copy(states[0].fock, effective.begin());
    // For one occupied proton, (J[D]-K[D])c=0 exactly. Its virtual block is
    // only a self-consistent iteration gauge and makes light nuclei stiff.
    // Minimize the exact one-particle subproblem; keep physical F and dF/dD.
    if (p_.Particles() == 1) {
      const auto n = p_.Frame().dimension;
      const NDArray<double, 2> iteration(effective.subspan(a), {n, n});
      CopyInto(problems_[1].hcore, iteration);
      CopyInto(CrossOutput(1).AsConst(), iteration,
               ep_.scale * kSpeciesCharge<ElectronSpecies> *
                   kSpeciesCharge<ProtonSpecies>,
               1.);
    } else {
      std::ranges::copy(states[1].fock,
                        effective.begin() + static_cast<std::ptrdiff_t>(a));
    }
  }
  void ApplyDensityResponseInto(
      const std::array<NDArray<const double, 3>, 2>& density,
      const std::array<NDArray<double, 3>, 2>& output) const {
    std::array<std::span<double>, 2> values{};
    for (std::size_t s = 0; s < 2; ++s) {
      const auto n = problems_[s].frame.dimension;
      const auto channels = s == 0 ? kEChannels : kPChannels;
      const std::array shape{channels, n, n};
      ArrayRequire(!density[s].IsDistributed() && !output[s].IsDistributed() &&
                       output[s].IsContiguous(ArrayOrder::kRowMajor) &&
                       !output[s].IsConjugated() &&
                       std::ranges::equal(density[s].shape(), shape) &&
                       std::ranges::equal(output[s].shape(), shape),
                   ArrayErrorCode::kShape);
      cross_.CheckOutput(output[s]);
      ArrayCheckScratch(scratch_, density[s], output[s]);
      ArrayCheckScratch(std::span(this, 1), output[s]);
      ArrayCheckScratch(std::span(&density, 1), output[s]);
      ArrayCheckScratch(std::span(&output, 1), output[s]);
      for (const auto& problem : problems_) {
        ArrayCheckOutput(output[s], problem.overlap, problem.hcore);
      }
      for (std::size_t t = 0; t < 2; ++t) {
        ArrayCheckOutput(output[s], density[t]);
        if (t < s) {
          ArrayCheckOutput(output[s], output[t]);
        }
      }
      values[s] =
          output[s].Storage().subspan(output[s].Origin(), output[s].Size());
    }
    electronic_(e_.Frame(), density[0], output[0]);
    protonic_(p_.Frame(), density[1], output[1]);
    const auto ds =
        ResponseDensities<ElectronSpecies, kEChannels>(e_, density[0]);
    const auto dt =
        ResponseDensities<ProtonSpecies, kPChannels>(p_, density[1]);
    auto js = CrossOutput(0), jt = CrossOutput(1);
    cross_.ComputeInto(ds, dt, js, jt, CrossScratch());
    const auto fs = OutputBlocks<kEChannels>(
        StatesForResponse(e_.Frame(), kEChannels, values[0]));
    const auto ft = OutputBlocks<kPChannels>(
        StatesForResponse(p_.Frame(), kPChannels, values[1]));
    CrossEvaluator::AccumulateInto(ep_, js.AsConst(), jt.AsConst(), fs, ft);
  }

 private:
  std::span<double> LocalScratch(std::size_t species) const {
    const auto a = ArrayMultiply(e_.Frame().dimension, e_.Frame().dimension);
    const auto b = ArrayMultiply(p_.Frame().dimension, p_.Frame().dimension);
    ArrayRequire(scratch_.size() >= WorkspaceElements(e_.Frame().dimension,
                                                      p_.Frame().dimension),
                 ArrayErrorCode::kWorkspace);
    const auto start = ArrayMultiply(2, ArraySizeAdd(a, b));
    return species == 0 ? scratch_.subspan(start, 2 * kEChannels * a)
                        : scratch_.subspan(start + 2 * kEChannels * a,
                                           2 * kPChannels * b);
  }
  NDArray<double, 2> CrossOutput(std::size_t species) const {
    const auto ne = e_.Frame().dimension, np = p_.Frame().dimension;
    const auto a = ArrayMultiply(ne, ne), b = ArrayMultiply(np, np);
    return species == 0 ? NDArray<double, 2>(scratch_.first(a), {ne, ne})
                        : NDArray<double, 2>(scratch_.subspan(a, b), {np, np});
  }
  std::span<double> CrossScratch() const {
    const auto pair =
        ArraySizeAdd(ArrayMultiply(e_.Frame().dimension, e_.Frame().dimension),
                     ArrayMultiply(p_.Frame().dimension, p_.Frame().dimension));
    return scratch_.subspan(pair, pair);
  }
  template <MatterSpecies S, std::size_t channels>
  static auto Densities(const SpeciesSpec<S>& spec,
                        SCFStateView<double> state) {
    return [&]<std::size_t... i>(std::index_sequence<i...>) {
      return std::array{
          (static_cast<void>(i),
           SpeciesDensityView<S>(spec, state.Density(i).AsConst()))...};
    }(std::make_index_sequence<channels>{});
  }
  template <MatterSpecies S, std::size_t channels>
  static auto ResponseDensities(const SpeciesSpec<S>& spec,
                                NDArray<const double, 3> density) {
    return [&]<std::size_t... i>(std::index_sequence<i...>) {
      const auto block = [&](std::size_t h) {
        const auto n = spec.Frame().dimension;
        return NDArray<const double, 2>(
            density.Storage(), {n, n},
            {density.strides()[1], density.strides()[2]},
            static_cast<std::size_t>(
                ArrayAdd(static_cast<std::ptrdiff_t>(density.Origin()),
                         ArrayStrideProduct(density.strides()[0],
                                            static_cast<std::ptrdiff_t>(h)))));
      };
      return std::array{SpeciesDensityView<S>(spec, block(i))...};
    }(std::make_index_sequence<channels>{});
  }
  template <std::size_t channels>
  static auto OutputBlocks(SCFStateView<double> state) {
    return [&]<std::size_t... i>(std::index_sequence<i...>) {
      return std::array{state.Fock(i)...};
    }(std::make_index_sequence<channels>{});
  }
  static SCFStateView<double> StatesForResponse(AOFrame frame,
                                                std::size_t channels,
                                                std::span<double> values) {
    return {frame, channels, {}, values, {}, {}, {}};
  }
  void AddCross(SCFStateView<double> e, SCFStateView<double> p) const {
    const auto ds = Densities<ElectronSpecies, kEChannels>(e_, e);
    const auto dt = Densities<ProtonSpecies, kPChannels>(p_, p);
    auto js = CrossOutput(0), jt = CrossOutput(1);
    cross_.ComputeInto(ds, dt, js, jt, CrossScratch());
    const auto fs = OutputBlocks<kEChannels>(e);
    const auto ft = OutputBlocks<kPChannels>(p);
    CrossEvaluator::AccumulateInto(ep_, js.AsConst(), jt.AsConst(), fs, ft);
  }
  SpeciesSpec<ElectronSpecies> e_;
  SpeciesSpec<ProtonSpecies> p_;
  std::array<SCFProblemView<double>, 2> problems_;
  const CrossSpeciesCoulombPlan<ElectronSpecies, ProtonSpecies>& cross_;
  std::span<double> scratch_;
  Cross ep_;
  double classical_energy_;
  EPotential electronic_;
  PPotential protonic_;
};

struct SCFProductReport {
  SCFReport iteration;
  std::array<std::size_t, 2> ranks{};
  std::array<double, 2> particles{};
  std::size_t workspace_bytes = 0, metadata_bytes = 0,
              controlled_peak_bytes = 0;
};

// Synchronous preparation plus joint iteration into caller-owned sector data,
// in canonical electron/proton order. Each local block keeps its own n/rank;
// only DIIS vectors concatenate the blocks. No allocations in the macrocycle.
// Cheap layout/alias/budget preflight preserves state. Numerical preparation
// (including metric rank failure) or backend failure invalidates it.
template <class W, class Functional>
  requires(SpatialMatterProductCompatible<W>())
SCFProductReport RunProductSCFInto(
    const std::array<SCFProblemView<double>, 2>& problems,
    const std::array<SCFStateView<double>, 2>& states,
    const std::array<std::span<const SCFOccupation>, 2>& filling,
    Functional& functional, Allocator allocator, SCFOptions options,
    std::size_t byte_limit, bool initial_density = false) {
  using B = SpatialProductBinding<W>;
  options.Validate();
  ArrayRequire(!options.soscf, ArrayErrorCode::kLayout);
  constexpr std::array channels{B::ElectronBinding::kChannels,
                                B::ProtonBinding::kChannels};
  std::array<double, 2> expected{};
  std::array<std::size_t, 3> offsets{};
  std::array<std::span<const std::byte>, 10> regions{};
  for (std::size_t s = 0; s < 2; ++s) {
    const auto& state = states[s];
    const auto& problem = problems[s];
    const auto n = problem.frame.dimension;
    const auto values = ArrayMultiply(channels[s], ArrayMultiply(n, n));
    ArrayRequire(
        n > 0 && state.frame == problem.frame && state.channels == channels[s],
        ArrayErrorCode::kLayout);
    ArrayRequire(state.density.size() == values &&
                     state.fock.size() == values &&
                     state.coefficients.size() == values &&
                     state.energies.size() == ArrayMultiply(channels[s], n) &&
                     state.occupations.size() == state.energies.size() &&
                     filling[s].size() == channels[s],
                 ArrayErrorCode::kShape);
    offsets[s + 1] = ArraySizeAdd(offsets[s], values);
    for (auto matrix : {problem.overlap, problem.hcore}) {
      ArrayRequire(!matrix.IsDistributed() &&
                       std::ranges::equal(matrix.shape(), std::array{n, n}),
                   ArrayErrorCode::kShape);
      SCFCheckHermitian(matrix);
    }
    std::size_t i = 5 * s;
    for (auto buffer : {state.density, state.fock, state.coefficients,
                        state.energies, state.occupations}) {
      regions[i++] = std::as_bytes(buffer);
    }
    for (const auto& occupation : filling[s]) {
      ArrayRequire(std::isfinite(occupation.weight) &&
                       occupation.weight == B::kOccupationWeights[s] &&
                       occupation.first <= n &&
                       occupation.count <= n - occupation.first,
                   ArrayErrorCode::kShape);
      expected[s] += occupation.weight * static_cast<double>(occupation.count);
    }
    if (initial_density) {
      double particles = 0;
      for (std::size_t h = 0; h < channels[s]; ++h) {
        const auto d = state.Density(h);
        SCFCheckHermitian(d.AsConst());
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            particles += d.At({j, i}) * problem.overlap.At({i, j});
          }
        }
      }
      ArrayRequire(
          std::isfinite(particles) && std::abs(particles - expected[s]) <=
                                          1e-8 * std::max(1., expected[s]),
          ArrayErrorCode::kNumeric);
    }
  }
  for (std::size_t i = 0; i < regions.size(); ++i) {
    const auto out = regions[i];
    for (std::size_t j = 0; j < i; ++j) {
      ArrayRequire(!ArrayRangesOverlap(out.data(), out.size(),
                                       regions[j].data(), regions[j].size()),
                   ArrayErrorCode::kAliasing);
    }
    for (const auto& problem : problems) {
      ArrayCheckScratch(out, problem.overlap, problem.hcore);
    }
    for (auto metadata :
         {std::as_bytes(std::span(&problems, 1)),
          std::as_bytes(std::span(&states, 1)),
          std::as_bytes(std::span(&filling, 1)), std::as_bytes(filling[0]),
          std::as_bytes(filling[1])}) {
      ArrayRequire(!ArrayRangesOverlap(out.data(), out.size(), metadata.data(),
                                       metadata.size()),
                   ArrayErrorCode::kAliasing);
    }
  }
  if constexpr (requires { functional.ValidateStates(states); }) {
    functional.ValidateStates(states);
  }
  if constexpr (requires { functional.ValidateOccupations(filling); }) {
    functional.ValidateOccupations(filling);
  }
  if constexpr (requires { functional.Scratch(); }) {
    const auto scratch = functional.Scratch();
    const NDArray<double, 1> work(scratch, {scratch.size()});
    ArrayCheckScratch(std::span(&problems, 1), work);
    ArrayCheckScratch(std::span(&states, 1), work);
    ArrayCheckScratch(std::span(&filling, 1), work);
    ArrayCheckScratch(filling[0], work);
    ArrayCheckScratch(filling[1], work);
  }
  BudgetAllocator budget(allocator, byte_limit);
  const auto origin = budget.GetAllocator();
  const auto remaining = [&] { return byte_limit - budget.Stats().live_bytes; };
  auto local_options = options;
  local_options.max_cycles = 1;
  local_options.mixing.history = local_options.mixing.minimum_history = 1;
  local_options.fock_damping = local_options.damping = 0;
  local_options.diis = DIISKind::kCDIIS;
  // shortcut: preparation reuses one core-only macrocycle and its small local
  // history; remove that reserve when metric preparation is a separate object.
  SCFWorkspace<double> electronic(problems[0].frame.dimension, channels[0],
                                  origin, local_options, remaining());
  SCFWorkspace<double> protonic(problems[1].frame.dimension, channels[1],
                                origin, local_options, remaining());
  const auto size = offsets[2];
  TensorMemoryPlan<double, 4> numeric;
  for (int i = 0; i < 3; ++i) {
    numeric.Add(std::array{size});
  }
  numeric.Add(std::array{options.fock_damping != 0 ? size : 0});
  const NDArraySpace<double, double> space(size);
  const auto mixing_plan =
      DIISWorkspace(space, space, options.mixing, remaining());
  const auto bytes =
      ArraySizeAdd(ArraySizeAdd(electronic.Bytes(), protonic.Bytes()),
                   ArraySizeAdd(numeric.Bytes(), mixing_plan.Bytes()));
  ArrayRequire(bytes <= byte_limit, ArrayErrorCode::kWorkspace);
  auto storage = GtoAllocate<double>(origin, numeric.elements);
  auto mixing_storage = mixing_plan.Allocate(origin);
  if (!mixing_storage) {
    throw std::bad_alloc{};
  }
  auto mixing_bytes = std::move(mixing_storage).Value();
  MixingWorkspace mixing(mixing_plan, space, space, mixing_bytes.Span());
  auto effective = numeric.Bind(storage.Span(), 0),
       errors = numeric.Bind(storage.Span(), 1),
       previous = numeric.Bind(storage.Span(), 2),
       previous_fock = numeric.Bind(storage.Span(), 3);
  const auto part = [&](std::span<double> values, std::size_t s) {
    return values.subspan(offsets[s], offsets[s + 1] - offsets[s]);
  };
  const auto core = [&](std::size_t s) {
    return
        [&, s](SCFStateView<double> state, std::span<double> local_effective) {
          for (std::size_t h = 0; h < state.channels; ++h) {
            CopyInto(problems[s].hcore, state.Fock(h));
            CopyInto(problems[s].hcore, state.Matrix(local_effective, h));
          }
        };
  };
  const SCFPreparedReference<typename B::ElectronReference,
                             typename B::ElectronSpace>
      e_orbitals;
  const SCFPreparedReference<typename B::ProtonReference,
                             typename B::ProtonSpace>
      p_orbitals;
  // Known resident control objects are admitted separately from allocator
  // payload. Compiler frames, vendor scratch and caller-owned data are
  // external.
  const auto control_bytes =
      sizeof(budget) + sizeof(local_options) + sizeof(options) +
      sizeof(channels) + sizeof(size) + sizeof(expected) + sizeof(offsets) +
      sizeof(regions) + sizeof(numeric) + sizeof(space) + sizeof(mixing_plan) +
      sizeof(mixing) + sizeof(storage) + sizeof(mixing_bytes) +
      sizeof(mixing_storage) + 4 * sizeof(std::span<double>) + sizeof(part) +
      sizeof(core) + sizeof(remaining) + sizeof(origin) + sizeof(e_orbitals) +
      sizeof(p_orbitals) + 2 * sizeof(SCFReport) + sizeof(SCFProductReport) +
      sizeof(MixingHistory) + 2 * sizeof(bool) + sizeof(BlasThreadScope);
  const auto admitted_bytes = ArraySizeAdd(bytes, control_bytes);
  ArrayRequire(admitted_bytes <= byte_limit, ArrayErrorCode::kWorkspace);
  const BlasThreadScope blas(1);
  const auto e_initial = electronic.Run(problems[0], filling[0], states[0],
                                        core(0), initial_density, e_orbitals);
  const auto p_initial = protonic.Run(problems[1], filling[1], states[1],
                                      core(1), initial_density, p_orbitals);
  SCFProductReport result;
  result.ranks = {electronic.Rank(), protonic.Rank()};
  result.workspace_bytes = admitted_bytes;
  result.metadata_bytes =
      ArraySizeAdd(control_bytes, sizeof(electronic) + sizeof(protonic));
  result.iteration.orbital_diagonalizations = ArraySizeAdd(
      e_initial.orbital_diagonalizations, p_initial.orbital_diagonalizations);
  result.iteration.diis_kind = options.diis;
  for (std::size_t s = 0; s < 2; ++s) {
    std::ranges::copy(states[s].density, part(previous, s).begin());
  }
  MixingHistory history;
  bool energy_diis = options.diis != DIISKind::kCDIIS,
       have_previous_fock = false;
  result.iteration = RunSCFCycles(
      options, result.iteration,
      [&](std::size_t, SCFReport& report) {
        functional(states, effective);
        ++report.exact_fock_calls;
        report.energy = 0;
        if constexpr (requires { functional.ClassicalEnergy(); }) {
          report.energy = functional.ClassicalEnergy();
        } else {
          for (const auto& problem : problems) {
            report.energy += problem.nuclear_energy;
          }
        }
        report.gradient_norm = report.density_change =
            report.orthogonality_error = report.electrons = 0;
        result.particles = {};
        const auto traces = [&](std::size_t s) {
          return [&, s](std::size_t h, double& energy, double&) {
            SCFAccumulateTraces(problems[s], states[s], h, energy,
                                result.particles[s]);
          };
        };
        electronic.AccumulateLocalResidualsInto(
            problems[0], states[0], part(effective, 0), part(errors, 0), report,
            traces(0));
        protonic.AccumulateLocalResidualsInto(
            problems[1], states[1], part(effective, 1), part(errors, 1), report,
            traces(1));
        report.electrons = result.particles[0];
        report.variational_energy = report.energy;
        for (const auto value : errors) {
          report.gradient_norm = std::hypot(report.gradient_norm, value);
        }
        for (std::size_t s = 0; s < 2; ++s) {
          const auto old = part(previous, s);
          for (std::size_t i = 0; i < old.size(); ++i) {
            report.density_change = std::hypot(report.density_change,
                                               states[s].density[i] - old[i]);
          }
        }
      },
      [&](std::size_t, bool candidate, double, SCFReport& report) {
        for (std::size_t s = 0; s < 2; ++s) {
          std::ranges::copy(states[s].density, part(previous, s).begin());
        }
        // Canonicalize with the physical operator before the fresh final
        // check, including virtual orbitals and their reported energies.
        if (candidate) {
          for (std::size_t s = 0; s < 2; ++s) {
            std::ranges::copy(states[s].fock, part(effective, s).begin());
          }
        }
        if (!candidate && energy_diis && options.diis_switch_gradient > 0 &&
            report.gradient_norm <= options.diis_switch_gradient) {
          energy_diis = false;
          history = {};
          ++report.diis_switches;
          report.diis_kind = DIISKind::kCDIIS;
          report.diis_switch_cycle = report.iterations;
        }
        if (!candidate) {
          const NDArray<double, 1> target(effective, {size});
          if (energy_diis) {
            history = PushEnergyDIISHistoryInto(
                mixing, history, target.AsConst(),
                NDArray<const double, 1>(previous, {size}), target.AsConst(),
                report.energy);
            const auto fitted = EnergyDIISInto(mixing, history, target,
                                               options.diis, options.simplex);
            ++report.energy_diis_steps;
            report.simplex_fallback_steps += fitted.used_fallback;
            report.simplex_kkt_gap = fitted.kkt_gap;
            report.simplex_partial_steps +=
                fitted.status != SolverStatus::kConverged;
          } else {
            history =
                PushMixingHistoryInto(mixing, history, target.AsConst(),
                                      NDArray<const double, 1>(errors, {size}));
            (void)DIISInto(mixing, history, target, options.mixing);
          }
        }
        if (options.fock_damping != 0) {
          if (!candidate && have_previous_fock) {
            for (std::size_t i = 0; i < size; ++i) {
              effective[i] = (1 - options.fock_damping) * effective[i] +
                             options.fock_damping * previous_fock[i];
            }
          }
          std::ranges::copy(effective, previous_fock.begin());
          have_previous_fock = true;
        }
        report.orbital_diagonalizations += electronic.AdvanceLocalInto(
            problems[0], filling[0], states[0], part(effective, 0), candidate,
            e_orbitals);
        report.orbital_diagonalizations += protonic.AdvanceLocalInto(
            problems[1], filling[1], states[1], part(effective, 1), candidate,
            p_orbitals);
        if (!candidate && options.damping != 0) {
          for (std::size_t s = 0; s < 2; ++s) {
            const auto old = part(previous, s);
            for (std::size_t i = 0; i < old.size(); ++i) {
              states[s].density[i] =
                  (1 - options.damping) * states[s].density[i] +
                  options.damping * old[i];
            }
          }
        }
      },
      [&](const SCFReport&) {
        for (std::size_t s = 0; s < 2; ++s) {
          if (!std::isfinite(result.particles[s]) ||
              std::abs(result.particles[s] - expected[s]) >
                  1e-9 * std::max(1., expected[s])) {
            return false;
          }
        }
        return true;
      });
  result.controlled_peak_bytes = budget.Stats().peak_bytes;
  return result;
}

}  // namespace autoqc
#endif  // AUTOQC_SCF_PRODUCT_HPP
