#include "mol/symmetry.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/point_group.hpp"

namespace autoqc {

TEST(MolecularSymmetry, AngularSignsAgreeWithSolidHarmonicExpansion) {
  std::array<double, 28UZ * 13> values{};
  for (std::uint32_t l = 0; l <= 6; ++l) {
    const auto cart = AngularSize(l, AoRepresentation::kCartesian);
    const auto spherical = AngularSize(l, AoRepresentation::kSpherical);
    const NDArray<double, 2> transform(
        std::span(values).first(cart * spherical), {cart, spherical});
    CartesianToSphericalInto(l, transform);
    for (unsigned mask = 0; mask < 8; ++mask) {
      for (std::size_t a = 0; a < cart; ++a) {
        const auto powers = CartesianPowers(l, a);
        int sign = 1;
        for (unsigned axis = 0; axis < 3; ++axis) {
          if ((mask & (1U << axis)) && (powers[axis] % 2)) {
            sign = -sign;
          }
        }
        EXPECT_EQ(
            ScalarAOOperationPhase(l, a, AoRepresentation::kCartesian, mask),
            sign);
        for (std::size_t b = 0; b < spherical; ++b) {
          if (std::abs(transform.At({a, b})) > 1e-14) {
            EXPECT_EQ(ScalarAOOperationPhase(l, b, AoRepresentation::kSpherical,
                                             mask),
                      sign);
          }
        }
      }
    }
  }
}

TEST(MolecularSymmetry, D2hBuildsNativeShellMapsWithoutAllocating) {
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nH S\n1 1\nH P\n.8 1\nH D\n.6 1\nEND\n", "symmetry.nw",
      SystemAllocator());
  ASSERT_TRUE(parsed);
  const auto basis = std::move(parsed).Value();
  const std::array bases{basis.View()};
  const std::array assignments{CenterBasis{1, 0}, CenterBasis{1, 0}};
  const std::array nuclei{
      NuclearCenter{{0, 0, -.7}, 1, NuclearModel::kPoint, 0},
      NuclearCenter{{0, 0, .7}, 1, NuclearModel::kPoint, 0}};
  BudgetAllocator budget(SystemAllocator(), 1000000);
  const Mole molecule(assignments, bases, nuclei, 0, LengthUnit::kBohr,
                      budget.GetAllocator());
  const auto before = budget.Stats().allocations;
  std::array<std::size_t, 8UZ * 20> destination{};
  std::array<std::int8_t, 8UZ * 20> phase{};
  std::array<std::size_t, 8UZ * 2> scratch{};
  for (auto representation :
       {AoRepresentation::kCartesian, AoRepresentation::kSpherical}) {
    const auto n = molecule.NumAOs(representation), half = n / 2;
    const auto action = MolecularPointGroupActionInto<PointGroup::kD2h>(
        molecule, representation, std::span(destination).first(8 * n),
        std::span(phase).first(8 * n), scratch);
    EXPECT_EQ(action.frame, MakeAOFrame(molecule.View(), representation));
    EXPECT_EQ(action.molecule_identity, molecule.View().state_hash);
    for (std::size_t g = 0; g < 8; ++g) {
      for (std::size_t i = 0; i < n; ++i) {
        EXPECT_EQ(destination[g * n + i], (g & 4) ? (i + half) % n : i);
      }
    }
  }
  EXPECT_EQ(budget.Stats().allocations, before);
}

}  // namespace autoqc
