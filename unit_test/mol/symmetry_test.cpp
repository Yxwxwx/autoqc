#include "mol/symmetry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/double_group.hpp"
#include "utils/group_action.hpp"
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

TEST(MolecularSymmetry, BrokenSourcesAndAmbiguousCentersPreserveOutput) {
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1 1\nEND\n",
                                       "symmetry.nw", SystemAllocator());
  ASSERT_TRUE(parsed);
  const auto basis = std::move(parsed).Value();
  const std::array bases{basis.View()};
  const std::array assignments{CenterBasis{1, 0}, CenterBasis{1, 0}};
  auto nuclei =
      std::array{NuclearCenter{{0, 0, -.7}, 1, NuclearModel::kPoint, 0},
                 NuclearCenter{{0, 0, .7}, 0, NuclearModel::kPoint, 0}};
  const auto check = [&](const auto& centers) {
    const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                        SystemAllocator());
    std::array<std::size_t, 4> destination{9, 9, 9, 9};
    std::array<std::int8_t, 4> phase{7, 7, 7, 7};
    std::array<std::size_t, 4> scratch{};
    EXPECT_THROW((MolecularPointGroupActionInto<PointGroup::kCi>(
                     molecule, AoRepresentation::kSpherical, destination, phase,
                     scratch)),
                 ArrayError);
    EXPECT_EQ(destination, (std::array<std::size_t, 4>{9, 9, 9, 9}));
    EXPECT_EQ(phase, (std::array<std::int8_t, 4>{7, 7, 7, 7}));
  };
  check(nuclei);  // Ghost and charged center are not equivalent sources.
  nuclei[1].charge = 1;
  nuclei[1].model = NuclearModel::kGaussian;
  nuclei[1].zeta = 10;
  check(nuclei);
  nuclei[1] = nuclei[0];
  check(nuclei);  // Coincident identical centers have no unique matching.

  nuclei[0] = {{0, 0, -.7}, 0, NuclearModel::kPoint, 0};
  nuclei[1] = {{0, 0, .7}, 0, NuclearModel::kGaussian, 10};
  const Mole ghosts(assignments, bases, nuclei, 0, LengthUnit::kBohr,
                    SystemAllocator());
  std::array<std::size_t, 4> destination{}, scratch{};
  std::array<std::int8_t, 4> phase{};
  // A zero-charge nuclear model does not enter the clamped-nuclei operator.
  EXPECT_NO_THROW((MolecularPointGroupActionInto<PointGroup::kCi>(
      ghosts, AoRepresentation::kSpherical, destination, phase, scratch)));
}

static std::array<std::complex<double>, 4> SpinorTestRotation(unsigned mask) {
  using C = std::complex<double>;
  const auto proper = mask ^ ((std::popcount(mask) & 1) ? 7U : 0U);
  if (proper == 3) {
    return {C{0, -1}, 0., 0., C{0, 1}};
  }
  if (proper == 5) {
    return {0., -1., 1., 0.};
  }
  if (proper == 6) {
    return {0., C{0, -1}, C{0, -1}, 0.};
  }
  return {1., 0., 0., 1.};
}

TEST(MolecularSymmetry,
     NativeSpinorLiftsAgreeWithIndependentDenseCGTransforms) {
  using C = std::complex<double>;
  std::array<C, 18UZ * 18> coefficients{};
  for (std::uint32_t l = 0; l <= 4; ++l) {
    const auto n = SpinorAngularSize(l),
               sph = AngularSize(l, AoRepresentation::kSpherical);
    const NDArray<C, 2> t(std::span(coefficients).first(n * n), {n, n});
    SphericalToSpinorInto(l, t);
    for (unsigned mask = 0; mask < 8; ++mask) {
      const auto spin = SpinorTestRotation(mask);
      for (std::size_t i = 0; i < n; ++i) {
        const auto op = TransformSpinorAO(l, i, mask);
        for (std::size_t j = 0; j < n; ++j) {
          C dense{};
          for (unsigned a = 0; a < 2; ++a) {
            for (unsigned b = 0; b < 2; ++b) {
              for (std::size_t m = 0; m < sph; ++m) {
                dense += std::conj(t.At({a * sph + m, j})) * spin[a * 2 + b] *
                         static_cast<double>(ScalarAOOperationPhase(
                             l, m, AoRepresentation::kSpherical, mask)) *
                         t.At({b * sph + m, i});
              }
            }
          }
          const auto expected =
              j == op.component ? MonomialQuarterTurn(op.phase, 1.) : C{};
          EXPECT_LE(std::abs(dense - expected), 2e-14)
              << l << ' ' << mask << ' ' << i << ' ' << j;
        }
        const auto barred = TransformSpinorAO(l, i, mask, true);
        EXPECT_EQ(barred.component, op.component);
        EXPECT_EQ(barred.phase, (op.phase + 2) % 4);
      }
    }
  }
  EXPECT_THROW(TransformSpinorAO(1, 6, 0), ArrayError);
  EXPECT_THROW(TransformSpinorAO(0, 0, 8), ArrayError);
}

TEST(MolecularSymmetry,
     AllDoubleGroupsAndTimeReversalUseBoundedNativeAndRkbMaps) {
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nH S\n1 1\nH P\n.8 1\nH D\n.6 1\nEND\n",
      "spinor-symmetry.nw", SystemAllocator());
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
  std::array<std::size_t, 16UZ * 72> destination{};
  std::array<std::uint8_t, 16UZ * 72> phase{};
  std::array<std::size_t, 8UZ * 2> scratch{};
  std::array<std::size_t, 72> partner{};
  std::array<std::uint8_t, 72> theta_phase{};
  const auto allocations = budget.Stats().allocations;
  const auto check = [&]<PointGroup group>() {
    using G = DoublePointGroupTable<group>;
    for (auto layout : {AOFrameLayout::kNative, AOFrameLayout::kRkb}) {
      const auto frame =
          MakeAOFrame(molecule.View(), AoRepresentation::kSpinor, layout,
                      layout == AOFrameLayout::kRkb ? .00365 : 1.);
      const auto n = frame.dimension,
                 native = molecule.NumAOs(AoRepresentation::kSpinor);
      const auto action = MolecularSpinorPointGroupActionInto<group>(
          molecule, frame, std::span(destination).first(G::kOrder * n),
          std::span(phase).first(G::kOrder * n),
          std::span(scratch).first(G::kBaseOrder * 2));
      EXPECT_EQ(action.frame, frame);
      EXPECT_EQ(action.molecule_identity, molecule.View().state_hash);
      const auto theta = MolecularTimeReversalActionInto(
          molecule, frame, std::span(partner).first(n),
          std::span(theta_phase).first(n));
      EXPECT_EQ(theta.action.CommutationError(action.action), 0.);
      for (std::size_t i = 0; i < n; ++i) {
        EXPECT_EQ(action.action.Destinations(G::kCentral)[i], i);
        EXPECT_EQ(action.action.Phases(G::kCentral)[i], 2);
      }
      if (layout == AOFrameLayout::kRkb) {
        for (std::uint16_t g = 0; g < G::kOrder; ++g) {
          const auto d = action.action.Destinations(g);
          const auto p = action.action.Phases(g);
          for (std::size_t i = 0; i < native; ++i) {
            EXPECT_EQ(d[native + i], native + d[i]);
            EXPECT_EQ(p[native + i], p[i]);
          }
        }
      }
    }
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kCi>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kCs>();
  check.template operator()<PointGroup::kC2h>();
  check.template operator()<PointGroup::kC2v>();
  check.template operator()<PointGroup::kD2>();
  check.template operator()<PointGroup::kD2h>();
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

TEST(MolecularSymmetry,
     KineticBalanceFieldsHaveTheDerivedDiracAndThetaActions) {
  using C = std::complex<double>;
  auto parsed = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nH S\n1 1\nH P\n.8 1\nH D\n.6 1\nEND\n",
      "kinetic-balance-symmetry.nw", SystemAllocator());
  ASSERT_TRUE(parsed);
  const auto basis = std::move(parsed).Value();
  BudgetAllocator budget(SystemAllocator(), 1000000);
  std::array<C, 4UZ * 2 * 10> values{}, transformed{};
  const std::array<double, 3> point{.37, -.23, .41};
  const std::array<std::array<C, 4>, 3> pauli{
      {{0., 1., 1., 0.}, {0., C{0, -1}, C{0, 1}, 0.}, {1., 0., 0., -1.}}};
  double wrong_parity_gap = 0;
  for (std::size_t shell = 0; shell < basis.View().shells.size(); ++shell) {
    const auto l = basis.View().shells[shell].l;
    const auto n = SpinorAngularSize(l);
    const GtoSpinorShellValues functions(basis.View(), shell,
                                         budget.GetAllocator());
    const auto allocations = budget.Stats().allocations;
    const NDArray<C, 3> at_r(std::span(values).first(8 * n), {4, 2, n});
    const NDArray<C, 3> at_g(std::span(transformed).first(8 * n), {4, 2, n});
    functions.Into(point, at_r);
    const auto small = [&](NDArray<const C, 3> fields, unsigned spin,
                           std::size_t j) {
      C result{};
      for (unsigned axis = 0; axis < 3; ++axis) {
        for (unsigned s = 0; s < 2; ++s) {
          result += C{0, -1} * pauli[axis][spin * 2 + s] *
                    fields.At({axis + 1, s, j});
        }
      }
      return result;
    };
    for (unsigned mask = 0; mask < 8; ++mask) {
      auto rotated = point;
      for (unsigned d = 0; d < 3; ++d) {
        if (mask & (1U << d)) {
          rotated[d] = -rotated[d];
        }
      }
      functions.Into(rotated, at_g);
      const auto spin = SpinorTestRotation(mask);
      const double beta = std::popcount(mask) % 2 ? -1. : 1.;
      for (std::size_t j = 0; j < n; ++j) {
        const auto op = TransformSpinorAO(l, j, mask);
        for (unsigned s = 0; s < 2; ++s) {
          C large{}, balanced{};
          for (unsigned t = 0; t < 2; ++t) {
            large += spin[s * 2 + t] * at_g.At({0, t, j});
            balanced += beta * spin[s * 2 + t] * small(at_g.AsConst(), t, j);
          }
          EXPECT_LE(
              std::abs(large - MonomialQuarterTurn(
                                   op.phase, at_r.At({0, s, op.component}))),
              2e-13);
          const auto expected = MonomialQuarterTurn(
              op.phase, small(at_r.AsConst(), s, op.component));
          EXPECT_LE(std::abs(balanced - expected), 2e-13);
          if (beta < 0) {
            wrong_parity_gap =
                std::max(wrong_parity_gap, std::abs(-balanced - expected));
          }
        }
      }
    }
    for (std::size_t j = 0; j < n; ++j) {
      const auto partner = TimeReverseSpinor(l, j);
      for (unsigned s = 0; s < 2; ++s) {
        const double sign = s == 0 ? -1. : 1.;
        EXPECT_LE(
            std::abs(sign * std::conj(at_r.At({0, 1 - s, j})) -
                     double(partner.phase) * at_r.At({0, s, partner.index})),
            2e-13);
        EXPECT_LE(std::abs(sign * std::conj(small(at_r.AsConst(), 1 - s, j)) -
                           double(partner.phase) *
                               small(at_r.AsConst(), s, partner.index)),
                  2e-13);
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  EXPECT_GT(wrong_parity_gap, 1e-3);
}

TEST(MolecularSymmetry,
     SpinorSourcesPreflightBeforePublishingAndMapsOutliveTheMole) {
  using C = std::complex<double>;
  std::array<std::size_t, 16> destination{};
  std::array<std::uint8_t, 16> phase{};
  std::array<std::size_t, 4> scratch{};
  const auto saved = [&] {
    auto parsed =
        BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1 1\nEND\n",
                               "borrowed-action.nw", SystemAllocator());
    ArrayRequire(static_cast<bool>(parsed));
    const auto basis = std::move(parsed).Value();
    const std::array bases{basis.View()};
    const std::array assignments{CenterBasis{1, 0}, CenterBasis{1, 0}};
    auto centers =
        std::array{NuclearCenter{{0, 0, -.7}, 1, NuclearModel::kGaussian, 20},
                   NuclearCenter{{0, 0, .7}, 1, NuclearModel::kGaussian, 21}};
    BudgetAllocator budget(SystemAllocator(), 1000000);
    const Mole broken(assignments, bases, centers, 0, LengthUnit::kBohr,
                      budget.GetAllocator());
    const auto frame = MakeAOFrame(broken.View(), AoRepresentation::kSpinor);
    std::ranges::fill(destination, 73);
    std::ranges::fill(phase, 73);
    EXPECT_THROW((MolecularSpinorPointGroupActionInto<PointGroup::kCi>(
                     broken, frame, destination, phase, scratch)),
                 ArrayError);
    for (auto i : destination) {
      EXPECT_EQ(i, 73U);
    }
    for (auto i : phase) {
      EXPECT_EQ(i, 73U);
    }
    centers[1].zeta = 20;
    const Mole molecule(assignments, bases, centers, 0, LengthUnit::kBohr,
                        budget.GetAllocator());
    const auto valid = MakeAOFrame(molecule.View(), AoRepresentation::kSpinor);
    EXPECT_THROW((MolecularSpinorPointGroupActionInto<PointGroup::kCi>(
                     molecule,
                     MakeAOFrame(molecule.View(), AoRepresentation::kSpherical),
                     destination, phase, scratch)),
                 ArrayError);
    EXPECT_THROW(
        (MolecularSpinorPointGroupActionInto<PointGroup::kCi>(
            molecule, valid, destination, phase, std::span(scratch).first(3))),
        ArrayError);
    const auto overlap = std::span<std::uint8_t>(
        reinterpret_cast<std::uint8_t*>(destination.data()), phase.size());
    EXPECT_THROW((MolecularSpinorPointGroupActionInto<PointGroup::kCi>(
                     molecule, valid, destination, overlap, scratch)),
                 ArrayError);
    EXPECT_THROW(MolecularTimeReversalActionInto(
                     molecule, valid, std::span(destination).first(3),
                     std::span(phase).first(4)),
                 ArrayError);
    for (auto i : destination) {
      EXPECT_EQ(i, 73U);
    }
    for (auto i : phase) {
      EXPECT_EQ(i, 73U);
    }
    return MolecularSpinorPointGroupActionInto<PointGroup::kCi>(
        molecule, valid, destination, phase, scratch);
  }();
  const std::array<C, 4> input{{{1, .2}, {2, -.4}, {3, .1}, {-.1, .6}}};
  std::array<C, 4> output{};
  saved.action.ApplyInto(1, NDArray<const C, 2>(input, {4, 1}),
                         NDArray<C, 2>(output, {4, 1}));
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(output[(i + 2) % 4], input[i]);
  }
}

}  // namespace autoqc
