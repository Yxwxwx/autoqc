// Modular Hamiltonian extensibility: adding a custom one-body AO potential
// to AutoQC's Hamiltonian{...} without modifying any SCF driver code.

#include <cstddef>
#include <cstdint>
#include <exception>
#include <tuple>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/composition.hpp"
#include "scf/mean_field.hpp"
#include "scf/rhf.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// User-defined one-body operator carrying a non-owning AO matrix view.
struct ExternalAOPotential {
  AOFrame frame;
  NDArray<const double, 2> matrix;
  std::uint64_t revision;
};

template <>
struct TermTraits<ExternalAOPotential> {
  static constexpr bool kValid = true;
  using Species = std::tuple<ElectronSpecies>;
};

template <class Closure>
struct TermEvaluator<ExternalAOPotential,
                     std::tuple<DeterminantClosure<Closure>>,
                     std::tuple<SpatialAo>> {
  static void Validate(const ExternalAOPotential& term, MoleView mol,
                       NDArray<double, 2>, NDArray<double, 2>,
                       NDArray<double, 2>) {
    ArrayRequire(term.frame == MakeAOFrame(mol, AoRepresentation::kSpherical) &&
                     term.revision != 0,
                 ArrayErrorCode::kLayout);
    SCFCheckHermitian(term.matrix);
  }
  static void AppendIdentity(const ExternalAOPotential& term, BasisHash& hash) {
    hash.Text("example-external-ao-potential-v1");
    hash.Word(term.revision);
  }
  static void AccumulateCoreInto(const ExternalAOPotential& term, MoleView,
                                 GtoRequest, NDArray<const double, 2>,
                                 NDArray<double, 2> hcore, NDArray<double, 2>,
                                 Allocator, ExecutionContext&, std::size_t) {
    CopyInto(term.matrix, hcore, 1.0, 1.0);
  }
};

static void RunSCFCustomTermExample() {
  constexpr auto mol_plan = Mole::Create()
                                .Atom("O", 0.0, 0.0, 0.0)
                                .Atom("H", 0.0, 0.757, 0.587)
                                .Atom("H", 0.0, -0.757, 0.587)
                                .Angstrom()
                                .Basis("sto-3g")
                                .MaxMemory(64)
                                .Prepare();
  const auto mol = mol_plan.Build();

  const RHF mf(mol);
  const auto ref = mf.Run();

  // Build a simple perturbation V = +0.1 * S using Mole's explicit allocator.
  const std::size_t n = ref.Frame().dimension;
  auto buf = Buffer<double>::Create(mol.GetAllocator(), n * n).Value();
  const NDArray<double, 2> v(buf.Span(), {n, n});
  CopyInto(ref.Overlap(), v, 0.1, 0.0);

  // Compose the custom term directly into Hamiltonian{...}.
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{},
                  ExternalAOPotential{ref.Frame(), v.AsConst(), 1}};

  const auto perturbed =
      Method<decltype(h), RhfWaveFunction>::Bind(h, mf).Run();

  msg::println("H2O / sto-3g unperturbed = {:.12f} Eh", ref.Report().energy);
  msg::println("H2O / sto-3g perturbed   = {:.12f} Eh  (shift = {:+.6f} Eh)",
               perturbed.Report().energy,
               perturbed.Report().energy - ref.Report().energy);
}
}  // namespace autoqc

int main() try {
  autoqc::RunSCFCustomTermExample();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
}
