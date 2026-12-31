#ifndef AUTOQC_MOL_SAP_HPP
#define AUTOQC_MOL_SAP_HPP

#include <algorithm>
#include <array>
#include <cstddef>

#include "mol/gto_backend.hpp"
#include "mol/mole_builder.hpp"
#include "mol/potential.hpp"

namespace autoqc {

// The raw fit is static. Only the selected potential terms require storage.
inline Buffer<GaussianPotentialTerm> LoadSAPScreeningTerms(
    MoleView molecule, Allocator upstream, std::size_t byte_limit) {
  const std::array inputs{molecule};
  ValidateGtoInputs(inputs);
  for (std::size_t i = 0; i < molecule.centers.size(); ++i) {
    const auto z = molecule.centers[i].charge;
    ArrayRequire(z == 0 || z == molecule.assignments[i].element,
                 ArrayErrorCode::kLayout);
  }
  constexpr auto& kEntry = FindBasis("sap_grasp_large", 1);
  constexpr CatalogPayload kPayload(&kEntry);
  const auto& data = kPayload.View(kEntry);
  std::size_t count = 0;
  for (const auto center : molecule.centers) {
    if (center.charge == 0) {
      continue;
    }
    std::size_t found = 0;
    for (const auto shell : data.shells) {
      if (shell.element == center.charge) {
        ArrayRequire(shell.l == 0 && shell.nctr == 1, ArrayErrorCode::kLayout);
        found = ArraySizeAdd(found, shell.nprim);
      }
    }
    ArrayRequire(found != 0, ArrayErrorCode::kBackend);
    count = ArraySizeAdd(count, found);
  }
  const auto bytes = ArrayMultiply(count, sizeof(GaussianPotentialTerm));
  ArrayRequire(ArraySizeAdd(bytes, kEntry.CompiledBytes()) <=
                   std::min(byte_limit, upstream.AvailableBytes()),
               ArrayErrorCode::kWorkspace);
  auto result = GtoAllocate<GaussianPotentialTerm>(upstream, count);
  std::size_t offset = 0;
  for (const auto center : molecule.centers) {
    if (center.charge == 0) {
      continue;
    }
    for (const auto shell : data.shells) {
      if (shell.element == center.charge) {
        for (std::size_t p = 0; p < shell.nprim; ++p) {
          result.Span()[offset++] = {
              center.position, -data.coefficients[shell.coefficient_offset + p],
              data.exponents[shell.exponent_offset + p]};
        }
      }
    }
  }
  return result;
}

}  // namespace autoqc
#endif  // AUTOQC_MOL_SAP_HPP
