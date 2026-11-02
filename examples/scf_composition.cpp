#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <string_view>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/atomic.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/atomic.hpp"
#include "scf/checkpoint.hpp"
#include "scf/composition.hpp"
#include "scf/jk.hpp"
#include "scf/newton.hpp"
#include "scf/rhf.hpp"
#include "scf/symmetry_state.hpp"
// Supplies the point-group Method binding specialization.
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "scf/uhf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "wavefunction.hpp"

int main(int argc, char** argv) {
  try {
    const auto mol = autoqc::Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, 1.4)
                         .Bohr()
                         .Basis("sto-3g")
                         .MaxMemory(64)
                         .Build();
    const auto h = autoqc::Hamiltonian{
        autoqc::OneBody<autoqc::ElectronSpecies,
                        autoqc::NonrelativisticModel>{},
        autoqc::SameSpeciesCoulomb<autoqc::ElectronSpecies>{},
        autoqc::ClampedNucleiEnergy{}};
    autoqc::RHF mf(mol);
    mf.WithBackend(autoqc::GtoBackend::kLibcint);
    const auto problem =
        autoqc::Method<decltype(h), autoqc::RhfWaveFunction>::Bind(h, mf);
    const auto atom = autoqc::BuildAtomicProblem(mol, 0);
    const auto atomic = autoqc::MakeAtomicReference(
        atom,
        {autoqc::GtoBackend::kLibcint, autoqc::GtoOperator::kOverlap,
         autoqc::AoRepresentation::kSpherical},
        h);
    autoqc::msg::println("spherical atom E = {:.12f} Eh",
                         atomic.Report().energy);
    const auto result = problem.Run();
    if (!result.Report().converged) {
      return 1;
    }
    const auto direct_jk = [](const autoqc::Mole& owned,
                              autoqc::GtoRequest request, autoqc::JKAlgorithm,
                              autoqc::ExecutionContext& context,
                              std::size_t rhs, auto&& consume) {
      const autoqc::JKPlan<double> plan(
          owned.View(), request, autoqc::JKAlgorithm::kDirect,
          autoqc::GtoSymmetry::kS8, owned.GetAllocator(), context);
      autoqc::JKWorkspace<double> workspace(plan, rhs, owned.GetAllocator());
      return consume(plan.Frame(), workspace);
    };
    const auto custom = problem.RunWithJK(direct_jk);
    if (!custom.Report().converged) {
      return 1;
    }
    const auto stability = problem.Stability();
    autoqc::UHF unrestricted(mol);
    const auto target =
        autoqc::Method<decltype(h), autoqc::UhfWaveFunction>::Bind(
            h, unrestricted);
    const auto optimized = problem.StableOPT(target);
    autoqc::msg::println("E = {:.12f} Eh, gradient = {:.3e}",
                         result.Report().energy, result.Report().gradient_norm);
    autoqc::msg::println("lowest internal curvature = {:.6e}",
                         stability.step.stability.root.value);
    autoqc::msg::println("custom JK E = {:.12f} Eh", custom.Report().energy);
    autoqc::RHF symmetric_mf(mol);
    using Ci =
        autoqc::SymmetrySpec<autoqc::PointGroupTable<autoqc::PointGroup::kCi>>;
    autoqc::PointGroupSCFRequest request;
    request.origin = {0, 0, .7};
    const auto symmetric_problem =
        autoqc::Method<decltype(h), autoqc::RhfWaveFunction, Ci>::Bind(
            h, symmetric_mf)
            .WithSymmetry(request);
    const auto symmetric = symmetric_problem.Run();
    if (!symmetric.Report().converged) {
      return 1;
    }
    autoqc::msg::println("Ci E = {:.12f} Eh, metric defect = {:.3e}",
                         symmetric.Report().energy,
                         symmetric.Report().point_group.metric_error);
    const auto point = symmetric.PointGroupState();
    autoqc::msg::println("Ci MO irreps = {}, {}", point.Irreps(0)[0],
                         point.Irreps(0)[1]);
    if (argc > 1) {
#ifdef AUTOQC_USE_HDF5
      const auto path = autoqc::SaveSCFCheckpoint(result, argv[1]);
      const auto restart = autoqc::LoadSCFCheckpoint(problem, path.View());
      const auto resumed = problem.WithRestart(restart).Run();
      autoqc::msg::println("restart E = {:.12f} Eh", resumed.Report().energy);
      if (!resumed.Report().converged) {
        return 1;
      }
      const auto symmetric_path = autoqc::SaveSCFCheckpoint(symmetric, argv[1]);
      const auto symmetric_restart =
          autoqc::LoadSCFCheckpoint(symmetric_problem, symmetric_path.View());
      const auto resumed_symmetric =
          symmetric_problem.WithRestart(symmetric_restart).Run();
      if (!resumed_symmetric.Report().converged) {
        return 1;
      }
      autoqc::msg::println("Ci restart E = {:.12f} Eh",
                           resumed_symmetric.Report().energy);
#else
      autoqc::msg::println<0>(stderr, "checkpoint output {} requires HDF5",
                              argv[1]);
      return 1;
#endif
    }
    return optimized.status == autoqc::SCFStableOPTStatus::kNoInstabilityFound
               ? 0
               : 1;
  } catch (const std::exception& error) {
    const std::array<std::string_view, 3> parts{"error: ", error.what(), "\n"};
    for (const auto part : parts) {
      if (autoqc::msg::write(stderr, part) != part.size()) {
        return 2;
      }
    }
    return 1;
  } catch (...) {
    constexpr std::string_view message = "error: unknown exception\n";
    return autoqc::msg::write(stderr, message) == message.size() ? 1 : 2;
  }
}
