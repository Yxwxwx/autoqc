#ifndef AUTOQC_SCF_X2CSAP_HPP
#define AUTOQC_SCF_X2CSAP_HPP

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <span>
#include <tuple>
#include <type_traits>

#include "hamiltonian.hpp"
#include "mol/basis.hpp"
#include "mol/basis_catalog.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/sap.hpp"
#include "scf/x2c.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

// Surjuse/Valeev, JCTC 22, 3443 (2026), eq. 22:
// FW[V + Ve, W + We] - Ve, with bare Ve subtracted before recontraction.
// The SAP fit is an electronic screening potential, not an orbital basis.
template <bool spin_orbit, X2COneBodyOptions options = X2COneBodyOptions{}>
struct SAPX2C
    : std::conditional_t<spin_orbit, X2C1e<options>, SFX2C1e<options>> {
  using Base = std::conditional_t<spin_orbit, X2C1e<options>, SFX2C1e<options>>;
  using Scalar = std::conditional_t<spin_orbit, std::complex<double>, double>;
  using Base::kLightSpeed;
  using Base::kOptions;
  using Base::kUncontract;
  using Base::metric_cutoff;

  BasisDigest Identity(const BasisDigest& method) const {
    BasisHash hash;
    hash.Text("autoqc-sap-x2c-bare-subtraction-v1");
    for (auto byte : Base::Identity(method)) {
      hash.Byte(byte);
    }
    for (auto byte : FindBasis("sap_grasp_large", 1).Identity().source_hash) {
      hash.Byte(byte);
    }
    return hash.Finish();
  }

  void Into(MoleView molecule, GtoRequest request, NDArray<Scalar, 2> overlap,
            NDArray<Scalar, 2> hcore, NDArray<Scalar, 2>, Allocator allocator,
            ExecutionContext& context, std::size_t byte_limit) const {
    const std::array inputs{molecule};
    ValidateGtoInputs(inputs);
    ArrayRequire(request.backend == GtoBackend::kLibcint,
                 ArrayErrorCode::kBackend);
    ArrayCheckScratch(std::span(this, 1), overlap, hcore);
    const auto n =
        MakeAOFrame(molecule, spin_orbit ? AoRepresentation::kSpinor
                                         : AoRepresentation::kSpherical)
            .dimension;
    const auto fixed = ArrayMultiply(ArrayMultiply(n, n), 2 * sizeof(Scalar));
    const auto limit =
        std::min(byte_limit, MoleMemoryBytes(molecule.max_memory));
    ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
    BudgetAllocator budget(allocator, limit - fixed);
    const auto terms =
        LoadSAPScreeningTerms(molecule, budget.GetAllocator(), limit - fixed);
    this->template PrepareInto<>(
        molecule, request, overlap, hcore, budget.GetAllocator(), context,
        limit - budget.Stats().live_bytes, nullptr,
        [&](MoleView source, auto ve, auto we, auto& preparation,
            std::size_t capacity) {
          request.op = GtoOperator::kNuclear;
          const auto live = preparation.Stats().live_bytes;
          ArrayRequire(live <= capacity, ArrayErrorCode::kWorkspace);
          // Ve/We are already included in preparation's live matrices.
          const auto outputs = ArrayMultiply(ve.Size(), 2 * sizeof(Scalar));
          GaussianPotentialInto(source, request, terms.Span(), ve, we,
                                preparation.GetAllocator(),
                                ArraySizeAdd(capacity - live, outputs));
        });
  }
};

template <X2COneBodyOptions options = X2COneBodyOptions{}>
using X2CSAP = SAPX2C<true, options>;
template <X2COneBodyOptions options = X2COneBodyOptions{}>
using SFX2CSAP = SAPX2C<false, options>;

template <bool spin_orbit, X2COneBodyOptions options>
struct TermTraits<OneBody<ElectronSpecies, SAPX2C<spin_orbit, options>>> {
  static constexpr bool kValid = true;
  static constexpr bool kPointGroupScalar = true;
  using Species = std::tuple<ElectronSpecies>;
  using Representation = std::conditional_t<spin_orbit, Spinor2C, SpatialAo>;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_X2CSAP_HPP
