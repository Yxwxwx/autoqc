#include "utils/point_group.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include <gtest/gtest.h>

#include "utils/allocator.hpp"
#include "utils/double_group.hpp"
#include "utils/group_action.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry_basis.hpp"

namespace autoqc {

template <PointGroup group>
consteval bool GroupIdentities() {
  using G = PointGroupTable<group>;
  unsigned dimensions = 0;
  for (std::uint16_t a = 0; a < G::kIrrepCount; ++a) {
    dimensions += G::Dimension(a) * G::Dimension(a);
    if (G::Fuse(a, G::Dual(a))[0].irrep != G::kIdentity) {
      return false;
    }
    for (std::uint16_t b = 0; b < G::kIrrepCount; ++b) {
      int overlap = 0;
      for (std::uint16_t x = 0; x < G::kOrder; ++x) {
        overlap += G::Character(a, x) * G::Character(b, x);
        for (std::uint16_t y = 0; y < G::kOrder; ++y) {
          if (G::Representation(a, G::Multiply(x, y))[0] !=
              G::Representation(a, x)[0] * G::Representation(a, y)[0]) {
            return false;
          }
        }
        if (G::Character(a, x) * G::Character(b, x) !=
            G::Character(G::Fuse(a, b)[0].irrep, x)) {
          return false;
        }
      }
      if (overlap != (a == b ? static_cast<int>(G::kOrder) : 0)) {
        return false;
      }
    }
  }
  return dimensions == G::kOrder;
}

static_assert(GroupIdentities<PointGroup::kC1>());
static_assert(GroupIdentities<PointGroup::kCi>());
static_assert(GroupIdentities<PointGroup::kC2>());
static_assert(GroupIdentities<PointGroup::kCs>());
static_assert(GroupIdentities<PointGroup::kC2h>());
static_assert(GroupIdentities<PointGroup::kC2v>());
static_assert(GroupIdentities<PointGroup::kD2>());
static_assert(GroupIdentities<PointGroup::kD2h>());

template <PointGroup group, std::size_t n>
void CheckOperations(const std::array<unsigned, n>& masks) {
  using G = PointGroupTable<group>;
  static_assert(n <= std::numeric_limits<std::uint16_t>::max());
  ASSERT_EQ(G::kOrder, n);
  for (std::uint16_t a = 0; a < static_cast<std::uint16_t>(n); ++a) {
    EXPECT_EQ(G::CoordinateMask(a), masks[a]);
    EXPECT_EQ(G::Multiply(a, G::Inverse(a)), G::kIdentity);
    const auto matrix = G::CartesianMatrix(a);
    for (unsigned axis = 0; axis < 3; ++axis) {
      EXPECT_EQ(matrix[4 * axis], (masks[a] & (1U << axis)) ? -1 : 1);
    }
    for (std::uint16_t b = 0; b < static_cast<std::uint16_t>(n); ++b) {
      const auto product = G::CartesianMatrix(G::Multiply(a, b));
      const auto right = G::CartesianMatrix(b);
      for (unsigned axis = 0; axis < 3; ++axis) {
        EXPECT_EQ(product[4 * axis], matrix[4 * axis] * right[4 * axis]);
      }
      const auto c = G::Fuse(a, b)[0];
      EXPECT_EQ(c.multiplicity, 1);
      EXPECT_EQ(G::ClebschGordan(a, b, c.irrep), 1);
    }
  }
  EXPECT_THROW((void)G::Character(n, 0), std::out_of_range);
  EXPECT_THROW((void)G::Representation(0, n), std::out_of_range);
  EXPECT_THROW((void)G::Fuse(0, n), std::out_of_range);
  EXPECT_THROW((void)G::Dual(n), std::out_of_range);
  EXPECT_THROW((void)G::ClebschGordan(0, 0, n), std::out_of_range);
}

TEST(PointGroup, CartesianOperationsAndRepresentations) {
  CheckOperations<PointGroup::kC1>(std::array{0U});
  CheckOperations<PointGroup::kCi>(std::array{0U, 7U});
  CheckOperations<PointGroup::kC2>(std::array{0U, 3U});
  CheckOperations<PointGroup::kCs>(std::array{0U, 4U});
  CheckOperations<PointGroup::kC2h>(std::array{0U, 3U, 4U, 7U});
  CheckOperations<PointGroup::kC2v>(std::array{0U, 1U, 2U, 3U});
  CheckOperations<PointGroup::kD2>(std::array{0U, 3U, 5U, 6U});
  CheckOperations<PointGroup::kD2h>(std::array{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U});
}

TEST(PointGroup, RestrictionPreservesCartesianCharacters) {
  using P = PointGroupTable<PointGroup::kD2h>;
  using S = PointGroupTable<PointGroup::kD2>;
  for (std::uint16_t irrep = 0; irrep < 8; ++irrep) {
    const auto restricted =
        RestrictPointGroupIrrep<PointGroup::kD2h, PointGroup::kD2>(irrep);
    // D2 operations are E, C2z, C2y, C2x in this convention.
    constexpr std::array<std::uint16_t, 4> embedding{0, 3, 5, 6};
    for (std::uint16_t g = 0; g < 4; ++g) {
      EXPECT_EQ(P::Character(irrep, embedding[g]), S::Character(restricted, g));
    }
  }
  EXPECT_THROW(
      (void)(RestrictPointGroupIrrep<PointGroup::kC2, PointGroup::kCs>(0)),
      std::invalid_argument);
  EXPECT_THROW(
      (void)(RestrictPointGroupIrrep<PointGroup::kD2h, PointGroup::kC1>(8)),
      std::out_of_range);
}

TEST(PointGroup, SignedActionSALCsRetainNontrivialMetricAndComplexBlocks) {
  const std::array<std::size_t, 6> destination{0, 1, 2, 1, 0, 2};
  const std::array<std::int8_t, 6> phase{1, 1, 1, 1, 1, -1};
  const SignedPointGroupAction<PointGroup::kCi> action(3, destination, phase);
  std::array<double, 9> coefficients{}, metric{1, .3, 0, .3, 1, 0, 0, 0, 2};
  std::array<std::uint16_t, 3> irreps{};
  NDArray<double, 2> c(coefficients, {3, 3});
  action.SALCInto(c, irreps);
  EXPECT_EQ(irreps, (std::array<std::uint16_t, 3>{0, 1, 1}));
  using Complex = std::complex<double>;
  const std::array<Complex, 9> h{2.,
                                 .2,
                                 Complex{0, .4},
                                 .2,
                                 2.,
                                 Complex{0, -.4},
                                 Complex{0, -.4},
                                 Complex{0, .4},
                                 3.};
  EXPECT_EQ(action.InvarianceError(NDArray<const double, 2>(metric, {3, 3})),
            0);
  EXPECT_EQ(action.InvarianceError(NDArray<const Complex, 2>(h, {3, 3})), 0);
  for (std::size_t a = 0; a < 3; ++a) {
    for (std::size_t b = 0; b < 3; ++b) {
      double gram = 0, transformed_metric = 0;
      Complex transformed_h = 0;
      for (std::size_t i = 0; i < 3; ++i) {
        gram += c.At({i, a}) * c.At({i, b});
        for (std::size_t j = 0; j < 3; ++j) {
          transformed_metric += c.At({i, a}) * metric[3 * i + j] * c.At({j, b});
          transformed_h += c.At({i, a}) * h[3 * i + j] * c.At({j, b});
        }
      }
      EXPECT_NEAR(gram, a == b ? 1 : 0, 1e-14);
      if (a == b) {
        const std::array<double, 3> expected{1.3, .7, 2.};
        EXPECT_NEAR(transformed_metric, expected[a], 1e-14);
      } else {
        EXPECT_NEAR(transformed_metric, 0, 1e-14);
      }
      if (irreps[a] != irreps[b]) {
        EXPECT_NEAR(std::abs(transformed_h), 0, 1e-14);
      }
    }
  }
  metric[0] += .1;
  EXPECT_NEAR(action.InvarianceError(NDArray<const double, 2>(metric, {3, 3})),
              .1, 1e-14);
}

template <PointGroup group>
void CheckRegularAction() {
  using Table = PointGroupTable<group>;
  constexpr auto n = Table::kOrder;
  std::array<std::size_t, n * n> destination{};
  std::array<std::int8_t, n * n> phase{};
  for (std::size_t g = 0; g < n; ++g) {
    for (std::size_t i = 0; i < n; ++i) {
      destination[g * n + i] = g ^ i;
      phase[g * n + i] = ((i % 3 == 0) == ((g ^ i) % 3 == 0)) ? 1 : -1;
    }
  }
  const SignedPointGroupAction<group> action(n, destination, phase);
  std::array<double, n * n> coefficients{};
  std::array<std::uint16_t, n> irreps{};
  NDArray<double, 2> c(coefficients, {n, n});
  action.SALCInto(c, irreps);
  for (std::size_t a = 0; a < n; ++a) {
    EXPECT_EQ(irreps[a], a);
    for (std::size_t b = 0; b < n; ++b) {
      double gram = 0;
      for (std::size_t i = 0; i < n; ++i) {
        gram += c.At({i, a}) * c.At({i, b});
      }
      EXPECT_NEAR(gram, a == b ? 1 : 0, 1e-14);
    }
    for (std::uint16_t g = 0; g < n; ++g) {
      for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(
            phase[g * n + i] * c.At({i, a}),
            Table::Character(irreps[a], g) * c.At({destination[g * n + i], a}),
            1e-14);
      }
    }
  }
}

TEST(PointGroup, AllRegularSignedActionsProduceCompleteEigenbases) {
  CheckRegularAction<PointGroup::kC1>();
  CheckRegularAction<PointGroup::kCi>();
  CheckRegularAction<PointGroup::kC2>();
  CheckRegularAction<PointGroup::kCs>();
  CheckRegularAction<PointGroup::kC2h>();
  CheckRegularAction<PointGroup::kC2v>();
  CheckRegularAction<PointGroup::kD2>();
  CheckRegularAction<PointGroup::kD2h>();
}

TEST(PointGroup, InvalidActionsAndOutputBindingsAreRejectedBeforeWriting) {
  std::array<std::size_t, 4> destination{0, 1, 1, 0};
  std::array<std::int8_t, 4> phase{1, 1, 1, 1};
  phase[3] = -1;
  EXPECT_THROW((SignedPointGroupAction<PointGroup::kCi>(2, destination, phase)),
               ArrayError);
  phase[3] = 1;
  destination[3] = 1;
  EXPECT_THROW((SignedPointGroupAction<PointGroup::kCi>(2, destination, phase)),
               ArrayError);
  destination[3] = 0;
  const SignedPointGroupAction<PointGroup::kCi> action(2, destination, phase);
  std::array<double, 4> output{9, 9, 9, 9};
  std::array<std::uint16_t, 1> labels{};
  EXPECT_THROW(action.SALCInto(NDArray<double, 2>(output, {2, 2}), labels),
               ArrayError);
  EXPECT_EQ(output, (std::array<double, 4>{9, 9, 9, 9}));
  output[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(action.InvarianceError(NDArray<const double, 2>(output, {2, 2})),
               ArrayError);
  const SignedPointGroupAction<PointGroup::kC1> empty(0, {}, {});
  empty.SALCInto(NDArray<double, 2>(std::span<double>{}, {0, 0}), {});
}

template <PointGroup group>
consteval bool DoubleGroupIdentities() {
  using G = DoublePointGroupTable<group>;
  unsigned dimension = 0;
  for (std::uint16_t a = 0; a < G::kIrrepCount; ++a) {
    const auto d = G::Dimension(a);
    dimension += d * d;
    if (G::Dual(G::Dual(a)) != a ||
        G::Character(a, G::kCentral) != double(d) * G::CentralSign(a)) {
      return false;
    }
  }
  for (std::uint16_t g = 0; g < G::kOrder; ++g) {
    if (G::Multiply(g, G::Inverse(g)) != G::kIdentity ||
        G::Multiply(G::kCentral, g) != G::Multiply(g, G::kCentral)) {
      return false;
    }
  }
  return dimension == G::kOrder &&
         G::kConvention != PointGroupTable<group>::kConvention;
}
static_assert(DoubleGroupIdentities<PointGroup::kC1>());
static_assert(DoubleGroupIdentities<PointGroup::kCi>());
static_assert(DoubleGroupIdentities<PointGroup::kC2>());
static_assert(DoubleGroupIdentities<PointGroup::kCs>());
static_assert(DoubleGroupIdentities<PointGroup::kC2h>());
static_assert(DoubleGroupIdentities<PointGroup::kC2v>());
static_assert(DoubleGroupIdentities<PointGroup::kD2>());
static_assert(DoubleGroupIdentities<PointGroup::kD2h>());
using Q8 = DoublePointGroupTable<PointGroup::kD2>;
static_assert(Q8::Fuse(4, 4).size() == 4);
static_assert(Q8::ClebschGordan(4, 4, 0, 0, 1).real() > .7);

TEST(PointGroup, DoubleGroupsHaveActualComplexIrrepsAndAssociativeLifts) {
  const auto check = []<PointGroup group>() {
    using G = DoublePointGroupTable<group>;
    using C = std::complex<double>;
    for (std::uint16_t g = 0; g < G::kOrder; ++g) {
      for (std::uint16_t h = 0; h < G::kOrder; ++h) {
        const auto gh = G::Multiply(g, h);
        EXPECT_EQ(G::CoordinateMask(gh),
                  G::CoordinateMask(g) ^ G::CoordinateMask(h));
        for (std::uint16_t k = 0; k < G::kOrder; ++k) {
          EXPECT_EQ(G::Multiply(gh, k), G::Multiply(g, G::Multiply(h, k)));
        }
        for (std::uint16_t a = 0; a < G::kIrrepCount; ++a) {
          const auto x = G::Representation(a, g), y = G::Representation(a, h),
                     z = G::Representation(a, gh);
          const auto d = G::Dimension(a);
          for (unsigned i = 0; i < d; ++i) {
            for (unsigned j = 0; j < d; ++j) {
              C sum{};
              for (unsigned k = 0; k < d; ++k) {
                sum += x[i * d + k] * y[k * d + j];
              }
              EXPECT_EQ(sum, z[i * d + j]);
            }
          }
        }
      }
    }
    for (std::uint16_t a = 0; a < G::kIrrepCount; ++a) {
      C fs{};
      for (std::uint16_t g = 0; g < G::kOrder; ++g) {
        EXPECT_EQ(G::Character(G::Dual(a), g), std::conj(G::Character(a, g)));
        fs += G::Character(a, G::Multiply(g, g));
      }
      const auto expected =
          G::Reality(a) == IrrepReality::kReal
              ? 1
              : (G::Reality(a) == IrrepReality::kComplex ? 0 : -1);
      EXPECT_EQ(fs / double(G::kOrder), C(expected));
      for (std::uint16_t b = 0; b < G::kIrrepCount; ++b) {
        C inner{};
        for (std::uint16_t g = 0; g < G::kOrder; ++g) {
          inner += std::conj(G::Character(a, g)) * G::Character(b, g);
        }
        EXPECT_EQ(inner, C(a == b ? G::kOrder : 0));
      }
    }
    EXPECT_THROW(G::Multiply(G::kOrder, 0), std::out_of_range);
    EXPECT_THROW(G::Dimension(G::kIrrepCount), std::out_of_range);
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kCi>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kCs>();
  check.template operator()<PointGroup::kC2h>();
  check.template operator()<PointGroup::kC2v>();
  check.template operator()<PointGroup::kD2>();
  check.template operator()<PointGroup::kD2h>();
  using C2 = DoublePointGroupTable<PointGroup::kC2>;
  EXPECT_EQ(C2::Character(2, 1), std::complex<double>(0, -1));
  EXPECT_EQ(C2::Dual(2), 3);
  EXPECT_EQ(C2::Multiply(1, 1), C2::kCentral);
  using Ci = DoublePointGroupTable<PointGroup::kCi>;
  EXPECT_NE(1, Ci::kCentral);
  EXPECT_EQ(Ci::Character(2, 1), 1.);
  EXPECT_EQ(Ci::Character(2, Ci::kCentral), -1.);
  EXPECT_NE(Q8::Multiply(1, 2), Q8::Multiply(2, 1));
}

TEST(PointGroup, DoubleGroupFusionAndCGGiveAUnitaryIntertwiner) {
  const auto check = []<PointGroup group>() {
    using G = DoublePointGroupTable<group>;
    using C = std::complex<double>;
    for (std::uint16_t a = 0; a < G::kIrrepCount; ++a) {
      for (std::uint16_t b = 0; b < G::kIrrepCount; ++b) {
        const auto da = G::Dimension(a), db = G::Dimension(b),
                   product = da * db;
        const auto channels = G::Fuse(a, b);
        std::array<C, 16> cg{};
        unsigned offset = 0;
        for (const auto c : channels) {
          ASSERT_EQ(c.multiplicity, 1);
          const auto dc = G::Dimension(c.irrep);
          for (unsigned i = 0; i < product; ++i) {
            for (unsigned j = 0; j < dc; ++j) {
              cg[i * product + offset + j] =
                  G::ClebschGordan(a, b, c.irrep, i / db, i % db, j);
            }
          }
          offset += dc;
        }
        ASSERT_EQ(offset, product);
        for (unsigned i = 0; i < product; ++i) {
          for (unsigned j = 0; j < product; ++j) {
            C sum{};
            for (unsigned k = 0; k < product; ++k) {
              sum += cg[i * product + k] * std::conj(cg[j * product + k]);
            }
            EXPECT_LE(std::abs(sum - C(i == j)), 1e-14);
          }
        }
        for (std::uint16_t g = 0; g < G::kOrder; ++g) {
          C character{};
          offset = 0;
          const auto x = G::Representation(a, g), y = G::Representation(b, g);
          for (const auto c : channels) {
            const auto dc = G::Dimension(c.irrep);
            const auto z = G::Representation(c.irrep, g);
            character += G::Character(c.irrep, g) * double(c.multiplicity);
            for (unsigned i = 0; i < product; ++i) {
              for (unsigned j = 0; j < dc; ++j) {
                C left{}, right{};
                for (unsigned k = 0; k < product; ++k) {
                  left += x[(i / db) * da + k / db] *
                          y[(i % db) * db + k % db] *
                          cg[k * product + offset + j];
                }
                for (unsigned k = 0; k < dc; ++k) {
                  right += cg[i * product + offset + k] * z[k * dc + j];
                }
                EXPECT_LE(std::abs(left - right), 1e-14);
              }
            }
            offset += dc;
          }
          EXPECT_EQ(character, G::Character(a, g) * G::Character(b, g));
        }
      }
    }
    EXPECT_THROW(G::ClebschGordan(0, 0, 0, 1), std::out_of_range);
    EXPECT_THROW(G::ClebschGordan(0, 0, 0, 0, 0, 0, 1), std::out_of_range);
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kCi>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kCs>();
  check.template operator()<PointGroup::kC2h>();
  check.template operator()<PointGroup::kC2v>();
  check.template operator()<PointGroup::kD2>();
  check.template operator()<PointGroup::kD2h>();
  constexpr auto channels = Q8::Fuse(4, 4);
  static_assert(channels.size() == 4);
  EXPECT_NEAR(Q8::ClebschGordan(4, 4, 0, 0, 1).real(), std::sqrt(.5), 1e-15);
  EXPECT_NEAR(Q8::ClebschGordan(4, 4, 0, 1, 0).real(), -std::sqrt(.5), 1e-15);
  EXPECT_EQ(Q8::ClebschGordan(0, 0, 1), 0.);
}

TEST(PointGroup, DoubleGroupRestrictionKeepsRowsAndMultiplicityDistinct) {
  const auto q_to_c1 =
      RestrictDoublePointGroupIrrep<PointGroup::kD2, PointGroup::kC1>(4);
  ASSERT_EQ(q_to_c1.size(), 1);
  EXPECT_EQ(q_to_c1[0].irrep, 1);
  EXPECT_EQ(q_to_c1[0].multiplicity, 2);
  const auto q_to_c2 =
      RestrictDoublePointGroupIrrep<PointGroup::kD2, PointGroup::kC2>(4);
  ASSERT_EQ(q_to_c2.size(), 2);
  EXPECT_EQ(q_to_c2[0].irrep, 2);
  EXPECT_EQ(q_to_c2[1].irrep, 3);
  for (std::uint16_t fermion : {8, 9}) {
    const auto parity =
        RestrictDoublePointGroupIrrep<PointGroup::kD2h, PointGroup::kD2>(
            fermion);
    ASSERT_EQ(parity.size(), 1);
    EXPECT_EQ(parity[0].irrep, 4);
    EXPECT_EQ(parity[0].multiplicity, 1);
  }
  EXPECT_THROW(
      (RestrictDoublePointGroupIrrep<PointGroup::kD2, PointGroup::kCi>(0)),
      std::invalid_argument);
  EXPECT_THROW(
      (RestrictDoublePointGroupIrrep<PointGroup::kD2, PointGroup::kC2v>(0)),
      std::invalid_argument);
}

TEST(PointGroup, ComplexMonomialActionsMatchDenseAndPreserveFailedOutputs) {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<PointGroup::kD2>;
  std::array<std::size_t, 16> destination{};
  std::array<std::uint8_t, 16> phase{};
  for (std::uint16_t g = 0; g < G::kOrder; ++g) {
    const auto matrix = G::Representation(4, g);
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        if (matrix[j * 2 + i] != C{}) {
          destination[std::size_t{g} * 2 + i] = j;
          for (unsigned p = 0; p < 4; ++p) {
            if (MonomialQuarterTurn(p, 1.) == matrix[j * 2 + i]) {
              phase[std::size_t{g} * 2 + i] = static_cast<std::uint8_t>(p);
            }
          }
        }
      }
    }
  }
  const MonomialGroupAction<G> action(2, destination, phase);
  std::array<C, 6> values{
      {{1, .2}, {.3, -.5}, {2, .7}, {-.2, .1}, {.6, .9}, {-.5, -.7}}},
      out{};
  const auto input =
      NDArray<const C, 2>(values, {2, 3}, {3, -1}, 2).Conjugate();
  const NDArray<C, 2> output(out, {2, 3});
  for (std::uint16_t g = 0; g < G::kOrder; ++g) {
    action.ApplyInto(g, input, output);
    const auto u = G::Representation(4, g);
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        C dense{};
        for (std::size_t k = 0; k < 2; ++k) {
          dense += u[i * 2 + k] * input.At({k, j});
        }
        EXPECT_EQ(output.At({i, j}), dense);
      }
    }
  }
  const std::array<C, 4> matrix{{1., {.3, .5}, {.3, -.5}, 2.}};
  const NDArray<const C, 2> a(matrix, {2, 2});
  double expected = 0;
  for (std::uint16_t g = 0; g < G::kOrder; ++g) {
    const auto u = G::Representation(4, g);
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        C value{};
        for (std::size_t k = 0; k < 2; ++k) {
          for (std::size_t l = 0; l < 2; ++l) {
            value += std::conj(u[k * 2 + i]) * a.At({k, l}) * u[l * 2 + j];
          }
        }
        expected = std::max(expected, std::abs(value - a.At({i, j})));
      }
    }
  }
  EXPECT_DOUBLE_EQ(action.InvarianceError(a), expected);
  EXPECT_GT(expected, 0.);
  EXPECT_DOUBLE_EQ(action.IntertwiningError(
                       action, NDArray<const C, 2>(
                                   std::array<C, 4>{1., 0., 0., 1.}, {2, 2})),
                   0.);
  std::ranges::fill(out, C{73});
  EXPECT_THROW(action.ApplyInto(G::kOrder, input, output), ArrayError);
  EXPECT_THROW(action.ApplyInto(0, NDArray<const C, 2>(out, {2, 3}), output),
               ArrayError);
  values[4] = {std::numeric_limits<double>::quiet_NaN(), 0};
  EXPECT_THROW(action.ApplyInto(0, input, output), ArrayError);
  for (auto x : out) {
    EXPECT_EQ(x, C{73});
  }
  auto wrong = phase;
  wrong[3] = static_cast<std::uint8_t>((wrong[3] + 1) % 4);
  EXPECT_THROW((MonomialGroupAction<G>(2, destination, wrong)), ArrayError);
  EXPECT_THROW(
      (MonomialGroupAction<G>(std::numeric_limits<std::size_t>::max(), {}, {})),
      ArrayError);
  const MonomialGroupAction<G> empty(0, {}, {});
  EXPECT_EQ(
      empty.InvarianceError(NDArray<const C, 2>(std::span<const C>{}, {0, 0})),
      0.);
}

TEST(PointGroup,
     AntiunitaryActionsRetainConjugationSquareAndComplexFixedPoints) {
  using C = std::complex<double>;
  const std::array<std::size_t, 2> partner{1, 0};
  const std::array<std::uint8_t, 2> phase{0, 2};
  const MonomialAntiunitaryAction theta(partner, phase, -1);
  EXPECT_EQ(theta.SquareSign(), -1);
  std::array<C, 4> x{{{1, .2}, {.3, -.4}, {.6, .9}, {-.1, .5}}}, y{}, z{};
  const NDArray<const C, 2> input(x, {2, 2});
  theta.ApplyInto(input, NDArray<C, 2>(y, {2, 2}));
  theta.ApplyInto(NDArray<const C, 2>(y, {2, 2}), NDArray<C, 2>(z, {2, 2}));
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(z[i], -x[i]);
  }
  for (std::size_t j = 0; j < 2; ++j) {
    EXPECT_EQ(y[2 + j], std::conj(x[j]));
    EXPECT_EQ(y[j], -std::conj(x[2 + j]));
  }
  const std::array<C, 4> even{{{1, .4}, {.3, .2}, {-.3, .2}, {1, -.4}}};
  const std::array<C, 4> odd{1., 0., 0., -1.};
  EXPECT_EQ(theta.InvarianceError(NDArray<const C, 2>(even, {2, 2})), 0.);
  EXPECT_EQ(theta.InvarianceError(NDArray<const C, 2>(odd, {2, 2})), 2.);
  EXPECT_THROW((MonomialAntiunitaryAction(partner, phase, 1)), ArrayError);
  EXPECT_THROW((MonomialAntiunitaryAction(partner, phase, 0)), ArrayError);
  EXPECT_THROW(theta.ApplyInto(input, NDArray<C, 2>(x, {2, 2})), ArrayError);
  const std::array<std::size_t, 1> fixed{0};
  const std::array<std::uint8_t, 1> minus{2};
  const MonomialAntiunitaryAction imaginary_fixed(fixed, minus, 1);
  const std::array<C, 1> imaginary{C{0, 1}};
  std::array<C, 1> transformed{};
  imaginary_fixed.ApplyInto(NDArray<const C, 2>(imaginary, {1, 1}),
                            NDArray<C, 2>(transformed, {1, 1}));
  EXPECT_EQ(transformed[0], imaginary[0]);
  EXPECT_THROW((MonomialAntiunitaryAction(fixed, minus, -1)), ArrayError);

  using G = DoublePointGroupTable<PointGroup::kD2>;
  std::array<std::size_t, 8UZ * 4> destinations{};
  std::array<std::uint8_t, 8UZ * 4> phases{};
  for (std::uint16_t g = 0; g < G::kOrder; ++g) {
    const auto u = G::Representation(4, g);
    for (std::size_t copy = 0; copy < 2; ++copy) {
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          if (u[j * 2 + i] != C{}) {
            const auto index = 4UZ * g + 2UZ * copy + i;
            destinations[index] = copy * 2 + j;
            for (unsigned p = 0; p < 4; ++p) {
              if (MonomialQuarterTurn(p, 1.) == u[j * 2 + i]) {
                phases[index] = p;
              }
            }
          }
        }
      }
    }
  }
  std::array<std::size_t, 16> small_dest{};
  std::array<std::uint8_t, 16> small_phase{};
  for (std::size_t g = 0; g < 8; ++g) {
    for (std::size_t i = 0; i < 2; ++i) {
      small_dest[g * 2 + i] = destinations[g * 4 + i];
      small_phase[g * 2 + i] = phases[g * 4 + i];
    }
  }
  const MonomialGroupAction<G> large(4, destinations, phases),
      small(2, small_dest, small_phase);
  const std::array<std::size_t, 4> partner4{1, 0, 3, 2};
  const std::array<std::uint8_t, 4> phase4{0, 2, 0, 2};
  const MonomialAntiunitaryAction theta4(partner4, phase4, -1);
  EXPECT_EQ(theta.CommutationError(small), 0.);
  EXPECT_EQ(theta4.CommutationError(large), 0.);
  std::array<C, 8> map{1., 0., 0., 1., 2., 0., 0., 2.};
  const NDArray<C, 2> lift(map, {4, 2});
  EXPECT_EQ(large.IntertwiningError(small, lift.AsConst()), 0.);
  EXPECT_EQ(theta4.IntertwiningError(theta, lift.AsConst()), 0.);
  lift.At({0, 0}) += .1;
  EXPECT_GT(large.IntertwiningError(small, lift.AsConst()), 0.);
  EXPECT_GT(theta4.IntertwiningError(theta, lift.AsConst()), 0.);
  const std::array<std::size_t, 2> trivial{0, 1};
  const std::array<std::uint8_t, 2> zero{};
  const MonomialAntiunitaryAction k(trivial, zero, 1);
  EXPECT_GT(k.CommutationError(small), 0.);
}

template <class G>
void CheckMatrixProjectorSALCs() {
  using C = std::complex<double>;
  constexpr auto order = G::kOrder, n = 2 * order;
  constexpr auto size = MonomialSALCWorkspace<G>(n);
  std::array<std::size_t, order * n> destinations{};
  std::array<std::uint8_t, order * n> phases{};
  // Two regular representations, with independently chosen coordinate gauges.
  for (std::uint16_t g = 0; g < order; ++g) {
    for (std::uint16_t h = 0; h < order; ++h) {
      for (unsigned copy = 0; copy < 2; ++copy) {
        const auto i = 2 * h + copy, j = 2 * G::Multiply(g, h) + copy;
        destinations[g * n + i] = j;
        phases[g * n + i] = (j + 4 - i % 4) % 4;
      }
    }
  }
  const MonomialGroupAction<G> action(n, destinations, phases);
  std::array<C, n * n> values{};
  std::array<C, size.scalar> scalar{};
  std::array<std::size_t, size.index> indices{};
  std::array<SymmetryBasisLabel, n> labels{};
  const NDArray<C, 2> basis(values, {n, n});
  MonomialSALCInto(action, basis, labels, scalar, indices);
  EXPECT_LT(SymmetryBasisCovarianceError(action, basis.AsConst(), labels),
            2e-13);
  // Independent all-coordinate Gram and matrix-projector identity, not
  // roundtrip.
  double gram_error = 0, projector_error = 0;
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t b = 0; b < n; ++b) {
      C gram{};
      for (std::size_t i = 0; i < n; ++i) {
        gram += std::conj(basis.At({i, a})) * basis.At({i, b});
      }
      gram_error = std::max(gram_error, std::abs(gram - C(a == b)));
    }
  }
  for (std::uint16_t irrep = 0; irrep < G::kIrrepCount; ++irrep) {
    const auto d = G::Dimension(irrep);
    std::size_t copies = 0;
    for (const auto& label : labels) {
      copies += label.irrep == irrep && label.row == 0;
    }
    EXPECT_EQ(copies, 2 * d);
    for (unsigned row = 0; row < d; ++row) {
      for (unsigned col = 0; col < d; ++col) {
        for (std::size_t p = 0; p < n; ++p) {
          for (std::size_t q = 0; q < n; ++q) {
            C oracle{}, actual{};
            for (std::uint16_t g = 0; g < order; ++g) {
              if (destinations[g * n + q] == p) {
                oracle +=
                    std::conj(C(G::Representation(irrep, g)[row * d + col])) *
                    std::polar(double(d) / order,
                               phases[g * n + q] * std::acos(-1.) / 2);
              }
            }
            for (std::size_t j = 0; j < n; ++j) {
              if (labels[j].irrep == irrep && labels[j].row == 0) {
                actual +=
                    basis.At({p, j + row}) * std::conj(basis.At({q, j + col}));
              }
            }
            projector_error =
                std::max(projector_error, std::abs(oracle - actual));
          }
        }
      }
    }
  }
  EXPECT_LT(gram_error, 2e-13);
  EXPECT_LT(projector_error, 2e-13);
}

template <PointGroup group>
void CheckOrdinaryAndDoubleSALCs() {
  CheckMatrixProjectorSALCs<PointGroupTable<group>>();
  CheckMatrixProjectorSALCs<DoublePointGroupTable<group>>();
}

TEST(PointGroup, MatrixProjectorsResolveRowsCopiesAndComplexCoordinateGauge) {
  CheckOrdinaryAndDoubleSALCs<PointGroup::kC1>();
  CheckOrdinaryAndDoubleSALCs<PointGroup::kCi>();
  CheckOrdinaryAndDoubleSALCs<PointGroup::kC2>();
  CheckOrdinaryAndDoubleSALCs<PointGroup::kCs>();
  CheckOrdinaryAndDoubleSALCs<PointGroup::kC2h>();
  CheckOrdinaryAndDoubleSALCs<PointGroup::kC2v>();
  CheckOrdinaryAndDoubleSALCs<PointGroup::kD2>();
  CheckOrdinaryAndDoubleSALCs<PointGroup::kD2h>();
}

TEST(PointGroup, SALCPreflightAndCovarianceRejectFalseMetadata) {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<PointGroup::kD2>;
  constexpr auto n = G::kOrder;
  constexpr auto size = MonomialSALCWorkspace<G>(n);
  std::array<std::size_t, n * n> maps{};
  std::array<std::uint8_t, n * n> phases{};
  for (std::uint16_t g = 0; g < n; ++g) {
    for (std::uint16_t h = 0; h < n; ++h) {
      maps[g * n + h] = G::Multiply(g, h);
    }
  }
  const MonomialGroupAction<G> action(n, maps, phases);
  std::array<C, 2UZ * n * n> storage{};
  std::array<C, size.scalar> scalar{};
  std::array<std::size_t, size.index> index{};
  std::array<SymmetryBasisLabel, n> labels{};
  std::fill(storage.begin(), storage.end(), C(17, 3));
  const auto original = storage;
  const auto original_labels = labels;
  const NDArray<C, 2> output(
      storage, {n, n}, {static_cast<std::ptrdiff_t>(2 * n), -2}, 2 * (n - 1));
  EXPECT_THROW(
      MonomialSALCInto(action, output, labels,
                       std::span(scalar).first(size.scalar - 1), index),
      ArrayError);
  EXPECT_EQ(storage, original);
  EXPECT_EQ(labels, original_labels);
  EXPECT_THROW(MonomialSALCInto(action, output, labels,
                                std::span(storage).first(size.scalar), index),
               ArrayError);
  EXPECT_EQ(storage, original);
  MonomialSALCInto(action, output, labels, scalar, index);
  EXPECT_LT(SymmetryBasisCovarianceError(action, output.AsConst(), labels),
            1e-13);
  EXPECT_LT(SymmetryBasisCovarianceError(
                action, output.Conjugate().Conjugate().AsConst(), labels),
            1e-13);
  auto invalid = labels;
  invalid.back().row = 0;  // The final irrep is two-dimensional.
  EXPECT_THROW(CheckSymmetryBasisLabels<G>(invalid), ArrayError);
  invalid = labels;
  invalid[0].convention ^= 1;
  EXPECT_THROW(CheckSymmetryBasisLabels<G>(invalid), ArrayError);
  output.At({0, n - 1}) += .3;
  EXPECT_GT(SymmetryBasisCovarianceError(action, output.AsConst(), labels), .1);
  EXPECT_THROW(
      (void)MonomialSALCWorkspace<G>(std::numeric_limits<std::size_t>::max()),
      ArrayError);
  const MonomialGroupAction<G> empty(0, {}, {});
  MonomialSALCInto(empty, NDArray<C, 2>({}, {0, 0}), {}, {}, {});
}

template <class G>
void CheckSymmetryKramersGauge() {
  using C = std::complex<double>;
  constexpr auto copies = [](std::uint16_t g) {
    return G::Dimension(g) == 2 ? 3U : (G::Dual(g) == g ? 4U : 2U);
  };
  constexpr std::size_t n = [&] {
    std::size_t count = 0;
    for (std::uint16_t g = G::kBaseOrder; g < G::kIrrepCount; ++g) {
      count += copies(g) * G::Dimension(g);
    }
    return count;
  }();
  std::array<C, n * n> input{}, output{}, reversed{};
  std::array<SymmetryBasisLabel, n> labels{};
  std::array<std::size_t, G::kOrder * n> maps{};
  std::array<std::uint8_t, G::kOrder * n> phases{};
  std::array<std::size_t, n> partner{}, order{};
  std::array<std::uint8_t, n> partner_phase{};
  std::array<std::size_t, G::kIrrepCount> first{};
  std::size_t column = 0;
  const double pi = std::acos(-1.);
  for (std::uint16_t g = G::kBaseOrder; g < G::kIrrepCount; ++g) {
    const auto d = G::Dimension(g), m = copies(g);
    first[g] = column;
    for (std::size_t c = 0; c < m; ++c) {
      for (unsigned row = 0; row < d; ++row) {
        const auto j = column + c * d + row;
        labels[j] = {G::kConvention, c, g, static_cast<std::uint16_t>(row)};
        for (std::size_t i = 0; i < m; ++i) {
          input[(column + i * d + row) * n + j] =
              std::polar(1. / std::sqrt(double(m)),
                         2 * pi * static_cast<double>(i * c) / m +
                             .19 * static_cast<double>(c + 1) +
                             .07 * static_cast<double>(i));
        }
        for (std::uint16_t op = 0; op < G::kOrder; ++op) {
          const auto matrix = G::Representation(g, op);
          for (unsigned to = 0; to < d; ++to) {
            const auto value = matrix[to * d + row];
            if (value == C{}) {
              continue;
            }
            maps[op * n + j] = column + c * d + to;
            bool found = false;
            for (std::uint8_t phase = 0; phase < 4; ++phase) {
              if (MonomialQuarterTurn(phase, 1.) == value) {
                phases[op * n + j] = phase;
                found = true;
              }
            }
            ASSERT_TRUE(found);
          }
        }
      }
    }
    column += m * d;
  }
  ASSERT_EQ(column, n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto label = labels[i];
    const auto dual = G::Dual(label.irrep);
    if (G::Dimension(label.irrep) == 2) {
      partner[i] = first[label.irrep] + 2 * label.copy + (label.row ^ 1);
      partner_phase[i] = label.row ? 2 : 0;
    } else if (dual == label.irrep) {
      partner[i] = first[label.irrep] + (label.copy ^ 1);
      partner_phase[i] = label.copy % 2 ? 2 : 0;
    } else {
      partner[i] = first[dual] + label.copy;
      partner_phase[i] = dual < label.irrep ? 2 : 0;
    }
  }
  const MonomialGroupAction<G> action(n, maps, phases);
  const MonomialAntiunitaryAction theta(partner, partner_phase, -1);
  ASSERT_EQ(theta.CommutationError(action), 0.);
  const NDArray<C, 2> b(input, {n, n}), result(output, {n, n});
  BudgetAllocator budget(SystemAllocator());
  const auto size = SymmetryKramersBasisWorkspace<G>(n, labels);
  auto scratch = AllocateSolverBuffer<C>(budget.GetAllocator(), size);
  const auto allocations = budget.Stats().allocations;
  std::fill(output.begin(), output.end(), C(17, 3));
  order.fill(n);
  const auto saved = output;
  const auto saved_order = order;
  EXPECT_THROW(
      SymmetryKramersBasisInto(action, theta, b.AsConst(), labels, result,
                               order, scratch.Span().first(size - 1)),
      ArrayError);
  EXPECT_EQ(output, saved);
  EXPECT_EQ(order, saved_order);
  EXPECT_THROW(SymmetryKramersBasisInto(action, theta, b.AsConst(), labels, b,
                                        order, scratch.Span()),
               ArrayError);
  EXPECT_THROW(SymmetryKramersBasisInto(
                   action, theta, b.AsConst(), labels,
                   NDArray<C, 2>(scratch.Span().first(n * n), {n, n}), order,
                   scratch.Span()),
               ArrayError);
  auto invalid = labels;
  invalid[0].convention ^= 1;
  EXPECT_THROW(SymmetryKramersBasisInto(action, theta, b.AsConst(), invalid,
                                        result, order, scratch.Span()),
               ArrayError);
  input[0] += .3;
  EXPECT_EQ(SymmetryKramersBasisInto(action, theta, b.AsConst(), labels, result,
                                     order, scratch.Span())
                .status,
            SolverStatus::kInvalidAssumption);
  input[0] -= .3;
  EXPECT_EQ(output, saved);
  EXPECT_EQ(order, saved_order);
  const auto report = SymmetryKramersBasisInto(
      action, theta, b.AsConst(), labels, result, order, scratch.Span());
  ASSERT_EQ(report.status, SolverStatus::kConverged);
  EXPECT_LT(report.source_gram, 1e-12);
  EXPECT_LT(report.source_covariance, 1e-12);
  EXPECT_LT(report.closure, 1e-12);
  EXPECT_LT(report.final_gram, 1e-12);
  EXPECT_LT(report.final_covariance, 1e-12);
  EXPECT_LT(report.partner_defect, 1e-12);
  std::array<bool, n> seen{};
  double absolute = 0, squared = 0;
  for (std::size_t k = 0; k < n / 2; ++k) {
    const auto a = order[k], other = order[n / 2 + k];
    ASSERT_LT(a, n);
    ASSERT_LT(other, n);
    EXPECT_FALSE(seen[a]);
    EXPECT_FALSE(seen[other]);
    seen[a] = seen[other] = true;
    EXPECT_EQ(labels[other].irrep, G::Dual(labels[a].irrep));
    for (std::size_t p = 0; p < n; ++p) {
      const C phase = partner_phase[p] == 0 ? 1. : -1.;
      const auto diff =
          phase * std::conj(result.At({p, a})) - result.At({partner[p], other});
      absolute = std::max(absolute, std::abs(diff));
      squared += std::norm(diff);
    }
  }
  EXPECT_LT(absolute, 1e-12);
  const auto pairs = n / 2;
  const double normalized = std::sqrt(squared / static_cast<double>(pairs));
  EXPECT_LT(normalized, 1e-12);
  // Independent full-space projector oracle; production does not form this.
  double projector_error = 0;
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      C left{}, right{};
      for (std::size_t k = 0; k < n; ++k) {
        left += input[p * n + k] * std::conj(input[q * n + k]);
        right += output[p * n + k] * std::conj(output[q * n + k]);
      }
      projector_error = std::max(projector_error, std::abs(left - right));
    }
  }
  EXPECT_LT(projector_error, 1e-12);
  for (std::size_t i = 0; i < n * n; ++i) {
    reversed[n * n - 1 - i] = std::conj(input[i]);
  }
  const NDArray<const C, 2> strided(
      reversed, {n, n}, {-static_cast<std::ptrdiff_t>(n), -1}, n * n - 1, true);
  EXPECT_EQ(SymmetryKramersBasisInto(action, theta, strided, labels, result,
                                     order, scratch.Span())
                .status,
            SolverStatus::kConverged);
  // Keep one complete multiplet from a generic complex copy gauge: spatial
  // closure holds but Theta closure need not. Do not silently complete it.
  const auto second = G::Dual(labels[0].irrep) == labels[0].irrep
                          ? 1U
                          : first[G::Dual(labels[0].irrep)];
  std::array<C, 2UZ * n> partial{};
  std::array<SymmetryBasisLabel, 2> partial_labels{labels[0], labels[second]};
  for (std::size_t p = 0; p < n; ++p) {
    partial[2 * p] = input[p * n];
    partial[2 * p + 1] = input[p * n + second];
  }
  std::array<std::size_t, 2> partial_order{n, n};
  const auto previous_output = output;
  const auto partial_report = SymmetryKramersBasisInto(
      action, theta, NDArray<const C, 2>(partial, {n, 2}), partial_labels,
      NDArray<C, 2>(output, {n, 2}), partial_order, scratch.Span());
  EXPECT_EQ(partial_report.status, SolverStatus::kInvalidAssumption);
  EXPECT_GT(partial_report.closure, 1e-3);
  EXPECT_EQ(output, previous_output);
  EXPECT_EQ(partial_order, (std::array<std::size_t, 2>{n, n}));
  for (std::size_t p = 0; p < n; ++p) {
    partial[2 * p] = output[p * n];
    partial[2 * p + 1] = output[p * n + second];
  }
  const auto retained = SymmetryKramersBasisInto(
      action, theta, NDArray<const C, 2>(partial, {n, 2}), partial_labels,
      NDArray<C, 2>(output, {n, 2}), partial_order, scratch.Span());
  EXPECT_EQ(retained.status, SolverStatus::kConverged);
  EXPECT_LT(retained.partner_defect, 1e-12);
  const auto saved_input = input[0];
  input[0] = C(std::numeric_limits<double>::quiet_NaN(), 0);
  const auto before_nonfinite = output;
  EXPECT_THROW(SymmetryKramersBasisInto(action, theta, b.AsConst(), labels,
                                        result, order, scratch.Span()),
               ArrayError);
  EXPECT_EQ(output, before_nonfinite);
  input[0] = saved_input;
  EXPECT_EQ(budget.Stats().allocations, allocations);
  msg::println(
      "Kramers gauge convention={} n={} partner_abs={:.12e} "
      "partner_norm={:.12e} Gram={:.12e} projector={:.12e} bytes={}",
      G::kConvention, n, absolute, normalized, report.final_gram,
      projector_error, size * sizeof(C));
}

TEST(PointGroup,
     KramersBasisKeepsAllThreePartnerRelationsAndComplexCopyGauges) {
  CheckSymmetryKramersGauge<DoublePointGroupTable<PointGroup::kC1>>();
  CheckSymmetryKramersGauge<DoublePointGroupTable<PointGroup::kCi>>();
  CheckSymmetryKramersGauge<DoublePointGroupTable<PointGroup::kC2>>();
  CheckSymmetryKramersGauge<DoublePointGroupTable<PointGroup::kCs>>();
  CheckSymmetryKramersGauge<DoublePointGroupTable<PointGroup::kC2h>>();
  CheckSymmetryKramersGauge<DoublePointGroupTable<PointGroup::kC2v>>();
  CheckSymmetryKramersGauge<DoublePointGroupTable<PointGroup::kD2>>();
  CheckSymmetryKramersGauge<DoublePointGroupTable<PointGroup::kD2h>>();
}

TEST(PointGroup, KramersBasisRejectsIncompletePairsWrongSquareAndOverflow) {
  using C = std::complex<double>;
  using G = DoublePointGroupTable<PointGroup::kC1>;
  const std::array<SymmetryBasisLabel, 1> odd{{{G::kConvention, 0, 1, 0}}};
  EXPECT_THROW((void)SymmetryKramersBasisWorkspace<G>(1, odd), ArrayError);
  const std::array<SymmetryBasisLabel, 2> labels{
      {{G::kConvention, 0, 1, 0}, {G::kConvention, 1, 1, 0}}};
  EXPECT_THROW((void)SymmetryKramersBasisWorkspace<G>(
                   std::numeric_limits<std::size_t>::max(), labels),
               ArrayError);
  const std::array<std::size_t, 4> destinations{0, 1, 0, 1};
  const std::array<std::uint8_t, 4> phases{0, 0, 2, 2};
  const MonomialGroupAction<G> action(2, destinations, phases);
  const std::array<std::size_t, 2> identity{0, 1};
  const std::array<std::uint8_t, 2> zero{};
  const MonomialAntiunitaryAction real_structure(identity, zero, 1);
  std::array<C, 4> input{1., 0., 0., 1.}, output{};
  std::array<std::size_t, 2> order{};
  std::array<C, 22> scratch{};
  EXPECT_THROW(SymmetryKramersBasisInto(
                   action, real_structure, NDArray<const C, 2>(input, {2, 2}),
                   labels, NDArray<C, 2>(output, {2, 2}), order, scratch),
               ArrayError);
  const MonomialGroupAction<G> empty(0, {}, {});
  const MonomialAntiunitaryAction empty_theta({}, {}, -1);
  EXPECT_EQ(SymmetryKramersBasisInto(empty, empty_theta,
                                     NDArray<const C, 2>({}, {0, 0}), {},
                                     NDArray<C, 2>({}, {0, 0}), {}, {})
                .status,
            SolverStatus::kConverged);
  using Cyclic = DoublePointGroupTable<PointGroup::kC2>;
  const std::array<SymmetryBasisLabel, 4> sectors{
      {{Cyclic::kConvention, 0, 2, 0},
       {Cyclic::kConvention, 1, 2, 0},
       {Cyclic::kConvention, 0, 3, 0},
       {Cyclic::kConvention, 1, 3, 0}}};
  EXPECT_THROW((void)SymmetryKramersBasisWorkspace<Cyclic>(
                   4, std::span(sectors).first(2)),
               ArrayError);
  std::array<std::size_t, 16> maps{};
  std::array<std::uint8_t, 16> exponents{};
  for (std::uint16_t op = 0; op < Cyclic::kOrder; ++op) {
    for (std::size_t i = 0; i < 4; ++i) {
      maps[4UZ * op + i] = i;
      for (std::uint8_t phase = 0; phase < 4; ++phase) {
        if (MonomialQuarterTurn(phase, 1.) ==
            Cyclic::Character(sectors[i].irrep, op)) {
          exponents[4UZ * op + i] = phase;
        }
      }
    }
  }
  const MonomialGroupAction<Cyclic> complex_action(4, maps, exponents);
  const std::array<std::size_t, 4> wrong_pairs{1, 0, 3, 2};
  const std::array<std::uint8_t, 4> signs{0, 2, 0, 2};
  const MonomialAntiunitaryAction noncommuting(wrong_pairs, signs, -1);
  ASSERT_GT(noncommuting.CommutationError(complex_action), 1.);
  std::array<C, 16> full_input{}, full_output{};
  for (std::size_t i = 0; i < 4; ++i) {
    full_input[5 * i] = 1.;
  }
  std::array<C, 76> full_scratch{};
  std::array<std::size_t, 4> full_order{};
  EXPECT_THROW(
      SymmetryKramersBasisInto(complex_action, noncommuting,
                               NDArray<const C, 2>(full_input, {4, 4}), sectors,
                               NDArray<C, 2>(full_output, {4, 4}), full_order,
                               full_scratch),
      ArrayError);
  EXPECT_EQ(full_output, (std::array<C, 16>{}));
}

}  // namespace autoqc
