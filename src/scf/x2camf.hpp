#ifndef AUTOQC_SCF_X2CAMF_HPP
#define AUTOQC_SCF_X2CAMF_HPP

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <tuple>

#include "hamiltonian.hpp"
#include "mol/atomic.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/atomic.hpp"
#include "scf/atomic_fock.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/rkb.hpp"
#include "scf/x2c.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Molecular one-electron X2C plus local atomic two-electron spin-dependent
// mean fields, including the entire selected magnetic interaction. Molecular
// JK stays in the original AO basis; this is not full two-electron PCC or AOC.
template <DiracOptions physical =
              DiracOptions{.interaction = DiracInteraction::kBreit},
          bool uncontract_basis = true>
struct X2CAMF
    : private X2C1e<X2COneBodyOptions{physical.light_speed, uncontract_basis}> {
  using Base = X2C1e<X2COneBodyOptions{physical.light_speed, uncontract_basis}>;
  static constexpr auto kOptions = physical;
  using Base::kUncontract;
  using Base::MakeFrame;
  using Base::metric_cutoff;
  X2CAMF() {
    (void)RkbHamiltonian<physical>::kTerms;
  }
  JKAlgorithm atomic_algorithm = JKAlgorithm::kDirect;
  SCFOptions atomic_options = [] {
    SCFOptions options;
    options.energy_tolerance = 1e-12;
    options.gradient_tolerance = options.density_tolerance = 1e-9;
    return options;
  }();

  BasisDigest Identity(const BasisDigest& method) const {
    BasisHash hash;
    hash.Text("autoqc-x2camf-neutral-spherical-full-branch-v1");
    for (auto byte : Base::Identity(method)) {
      hash.Byte(byte);
    }
    hash.Word(as<std::uint64_t>(physical.interaction));
    if constexpr (!physical.with_ssss) {
      hash.Text("omit-ssss");
    }
    return hash.Finish();
  }

  AtomicPreparationReport Into(MoleView molecule, GtoRequest request,
                               NDArray<std::complex<double>, 2> overlap,
                               NDArray<std::complex<double>, 2> hcore,
                               NDArray<std::complex<double>, 2>,
                               Allocator allocator, ExecutionContext& context,
                               std::size_t byte_limit) const {
    ArrayRequire((request.backend == GtoBackend::kLibcint ||
                  request.backend == GtoBackend::kMd) &&
                     atomic_algorithm <= JKAlgorithm::kDirect,
                 ArrayErrorCode::kBackend);
    AtomicRkbOrbitals::ValidateOptions(atomic_options);
    ArrayCheckScratch(std::span(this, 1), overlap, hcore);
    request.op = GtoOperator::kCoulomb;
    AtomicPreparationReport preparation;
    this->template PrepareInto<>(
        molecule, request, overlap, hcore, allocator, context, byte_limit,
        [&](MoleView source, auto h, auto correction, auto& budget,
            std::size_t limit) {
          FillInto(correction, std::complex<double>{});
          const auto offset = [&](std::size_t center) {
            return source.layout
                .ao_loc[2][source.layout.atom_shell_offsets[center]];
          };
          const auto block = [&](std::size_t center) {
            return correction
                .SliceAxis(
                    0, NDArraySlice::Range(offset(center), offset(center + 1)))
                .SliceAxis(
                    1, NDArraySlice::Range(offset(center), offset(center + 1)));
          };
          for (std::size_t center = 0; center < source.centers.size();
               ++center) {
            const auto nucleus = source.centers[center];
            if (nucleus.charge == 0) {
              continue;
            }
            const auto assignment = source.assignments[center];
            ArrayRequire(
                assignment.HasBasis() && nucleus.charge == assignment.element,
                ArrayErrorCode::kLayout);
            const auto populations = AtomicDiracPopulations(assignment.element);
            std::size_t previous = 0;
            for (; previous < center; ++previous) {
              const auto other = source.centers[previous];
              const auto basis = source.assignments[previous];
              if (basis.element == assignment.element &&
                  basis.basis_slot == assignment.basis_slot &&
                  other.charge == nucleus.charge &&
                  other.model == nucleus.model && other.zeta == nucleus.zeta) {
                break;
              }
            }
            if (previous < center) {
              CopyInto(block(previous), block(center));
              continue;
            }
            const auto atom =
                BuildAtomicProblem(source, center, budget.GetAllocator());
            const auto atomic = WithAtomicDiracReference(
                atom, populations, request, RkbHamiltonian<physical>{},
                atomic_options, atomic_algorithm, budget.GetAllocator(),
                context, limit - budget.Stats().live_bytes,
                [&](const auto& problem, auto state, Allocator resource,
                    std::size_t available) {
                  using C = std::complex<double>;
                  BudgetAllocator scratch(resource, available);
                  const auto n = state.frame.dimension,
                             square = ArrayMultiply(n, n);
                  auto values = GtoAllocate<C>(scratch.GetAllocator(),
                                               ArrayMultiply(3, square));
                  const NDArray<C, 2> j(values.Span().first(square), {n, n}),
                      k(values.Span().subspan(square, square), {n, n}),
                      spin_dependent(values.Span().subspan(2 * square), {n, n});
                  const std::array densities{
                      DensityView<C>{state.frame, state.Density(0).AsConst(),
                                     DensitySymmetry::kHermitian}};
                  const std::array outputs{JKOutput<C>{j, k}};
                  auto local = context.Local(context.Policy());
                  const bool radial =
                      atomic_algorithm == JKAlgorithm::kDirect &&
                      request.schwarz_cutoff == 0;
                  const auto accumulate = [&]<bool scalar>() {
                    constexpr auto selected = [] {
                      auto options = physical;
                      if constexpr (scalar) {
                        options.interaction = DiracInteraction::kCoulomb;
                      }
                      return options;
                    }();
                    using Terms =
                        RkbHamiltonian<selected, scalar ? RkbCoulomb::kSpinFree
                                                        : RkbCoulomb::kFull>;
                    if (radial) {
                      if constexpr (!scalar) {
                        // The converged physical Fock corresponds to this
                        // density. Single-electron references omit self-field.
                        if (atom.View().electrons > 1) {
                          CopyInto(state.Fock(0).AsConst(), spin_dependent);
                          CopyInto(problem.hcore, spin_dependent, C{-1}, C{1});
                          return;
                        }
                        FillInto(spin_dependent, C{});
                      }
                      std::optional<AtomicRkbFock> fock;
                      AtomicRkbFock::TryPrepare(
                          fock, atom.View(), populations, request,
                          Terms::kTerms, scratch.GetAllocator(), local,
                          available - scratch.Stats().live_bytes);
                      if (fock) {
                        fock->Accumulate(state.Density(0).AsConst(),
                                         spin_dependent, C{scalar ? -1. : 1.});
                        return;
                      }
                    }
                    const RkbJKPlan plan(atom.View(), request, atomic_algorithm,
                                         Terms{}, scratch.GetAllocator(),
                                         context, available);
                    RkbJKWorkspace workspace(
                        plan, 1, scratch.GetAllocator(),
                        JKContractionPolicy(atomic_algorithm, GtoSymmetry::kS1,
                                            1, context.Policy()),
                        &local);
                    const auto fixed = sizeof(plan) + sizeof(workspace) +
                                       sizeof(scratch) + sizeof(local);
                    ArrayRequire(
                        ArraySizeAdd(fixed, workspace.ExternalPayloadBytes()) <=
                            available - scratch.Stats().live_bytes,
                        ArrayErrorCode::kWorkspace);
                    GetJKInto(workspace, densities, outputs);
                    CopyInto(j, spin_dependent, C{scalar ? -1. : 1.},
                             C{scalar ? 1. : 0.});
                    CopyInto(k, spin_dependent, C{scalar ? 1. : -1.}, C{1});
                  };
                  accumulate.template operator()<false>();
                  accumulate.template operator()<true>();
                  X2CWorkspace<C> pc(n / 2, scratch.GetAllocator(),
                                     available - scratch.Stats().live_bytes);
                  pc.PictureChange(
                      state.Coefficients(0)
                          .SliceAxis(1, NDArraySlice::Range(n / 2, n))
                          .AsConst(),
                      problem.overlap, spin_dependent.AsConst(), block(center));
                });
            preparation.Add({1, atomic.exact_fock_calls});
          }
          CopyInto(correction, h, std::complex<double>{1},
                   std::complex<double>{1});
        });
    return preparation;
  }
};

template <DiracOptions physical, bool uncontract_basis>
struct TermTraits<
    OneBody<ElectronSpecies, X2CAMF<physical, uncontract_basis>>> {
  static constexpr bool kValid = true;
  static constexpr bool kPointGroupScalar = true;
  using Species = std::tuple<ElectronSpecies>;
  using Representation = Spinor2C;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_X2CAMF_HPP
