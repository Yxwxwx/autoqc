#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string_view>
#include <tuple>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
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

// Caller keeps this AO data alive and advances revision when values change.
struct FixedAOPotential {
  AOFrame frame;
  NDArray<const double, 2> matrix;
  std::uint64_t revision;
};
template <>
struct TermTraits<FixedAOPotential> {
  static constexpr bool kValid = true;
  using Species = std::tuple<ElectronSpecies>;
};
template <class C>
struct TermEvaluator<FixedAOPotential, std::tuple<DeterminantClosure<C>>,
                     std::tuple<SpatialAo>> {
  static void Validate(const FixedAOPotential& term, MoleView molecule,
                       NDArray<double, 2> overlap, NDArray<double, 2> hcore,
                       NDArray<double, 2> scratch) {
    ArrayRequire(
        term.frame == MakeAOFrame(molecule, AoRepresentation::kSpherical) &&
            term.revision != 0,
        ArrayErrorCode::kLayout);
    ArrayRequire(term.matrix.shape()[0] == term.frame.dimension &&
                     term.matrix.shape()[1] == term.frame.dimension,
                 ArrayErrorCode::kShape);
    SCFCheckHermitian(term.matrix);
    ArrayCheckOutput(overlap, term.matrix);
    ArrayCheckOutput(hcore, term.matrix);
    ArrayCheckOutput(scratch, term.matrix);
  }
  static void AppendIdentity(const FixedAOPotential& term, BasisHash& hash) {
    hash.Text("example-fixed-AO-potential-v1");
    hash.Word(term.revision);
    for (auto byte : term.frame.identity) {
      hash.Byte(byte);
    }
  }
  static void AccumulateCoreInto(const FixedAOPotential& term, MoleView,
                                 GtoRequest, NDArray<const double, 2>,
                                 NDArray<double, 2> hcore, NDArray<double, 2>,
                                 Allocator, ExecutionContext&, std::size_t) {
    CopyInto(term.matrix, hcore, 1., 1.);
  }
};

}  // namespace autoqc

int main() {
  try {
    const auto mol = autoqc::Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, .757, .587)
                         .Atom("H", 0, -.757, .587)
                         .Basis("sto-3g")
                         .MaxMemory(64)
                         .Build();
    autoqc::RHF mf(mol);
    mf.WithBackend(autoqc::GtoBackend::kLibcint);
    const auto reference = mf.Run();
    const auto n = reference.Frame().dimension;
    auto storage = autoqc::Buffer<double>::Create(mol.GetAllocator(),
                                                  autoqc::ArrayMultiply(n, n));
    if (!storage) {
      autoqc::msg::println<0>(stderr, "Cannot allocate the example potential");
      return 1;
    }
    const autoqc::NDArray<double, 2> potential(storage.Value().Span(), {n, n});
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        potential.At({i, j}) = .2 * reference.Overlap().At({i, j});
      }
    }
    const auto h = autoqc::Hamiltonian{
        autoqc::OneBody<autoqc::ElectronSpecies,
                        autoqc::NonrelativisticModel>{},
        autoqc::SameSpeciesCoulomb<autoqc::ElectronSpecies>{},
        autoqc::ClampedNucleiEnergy{},
        autoqc::FixedAOPotential{reference.Frame(), potential.AsConst(), 1}};
    const auto result =
        autoqc::Method<decltype(h), autoqc::RhfWaveFunction>::Bind(h, mf).Run();
    autoqc::msg::println("E = {:.12f} Eh, shift = {:.12f} Eh",
                         result.Report().energy,
                         result.Report().energy - reference.Report().energy);
    return result.Report().converged ? 0 : 1;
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
