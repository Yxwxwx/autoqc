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

}  // namespace autoqc
