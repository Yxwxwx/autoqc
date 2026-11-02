#ifndef AUTOQC_MOL_SAP_HPP
#define AUTOQC_MOL_SAP_HPP

#include <array>
#include <cstddef>
#include <new>
#include <utility>

#include "mol/gto_backend.hpp"
#include "mol/mole_builder.hpp"
#include "mol/potential.hpp"

namespace autoqc {

// Read the installed, identity-checked raw SAP fit. The returned terms use
// upstream directly; parser/path temporaries never escape their budget scope.
inline Buffer<GaussianPotentialTerm> LoadSAPScreeningTerms(
    MoleView molecule, Allocator upstream, std::size_t byte_limit) {
  const std::array inputs{molecule};
  ValidateGtoInputs(inputs);
  BudgetAllocator temporary(upstream, byte_limit);
  const auto allocator = temporary.GetAllocator();
  for (std::size_t i = 0; i < molecule.centers.size(); ++i) {
    const auto z = molecule.centers[i].charge;
    ArrayRequire(z == 0 || z == molecule.assignments[i].element,
                 ArrayErrorCode::kLayout);
  }
  auto basis = [&] {
    PmrResource resource(allocator);
    auto path = MoleBasisDirectory(&resource);
    const auto& entry = FindBasis("sap_grasp_large", 1);
    path.append(entry.file);
    auto text = ReadBasisText(path.c_str(), allocator, byte_limit);
    if (!text) {
      throw std::bad_alloc{};
    }
    auto parsed = BasisData::ParseNwchem(
        {text.Value().Data(), text.Value().Size()}, path, allocator);
    if (!parsed) {
      throw std::bad_alloc{};
    }
    ArrayRequire(parsed.Value().View().identity == entry.Identity(),
                 ArrayErrorCode::kLayout);
    return std::move(parsed).Value();
  }();
  const auto data = basis.View();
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
  ArrayRequire(bytes <= byte_limit - temporary.Stats().live_bytes,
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
