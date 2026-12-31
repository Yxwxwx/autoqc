#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "ao2mo/plan.hpp"
#include "ci/abelian_space.hpp"
#include "ci/double_group_space.hpp"
#include "ci/fcisolver.hpp"
#include "ci/integrals.hpp"
#include "ci/sigma.hpp"
#include "ci/space.hpp"
#include "ci/stp_sigma.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "sparse_input_check.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/double_group.hpp"
#include "utils/eigensolver.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/solver.hpp"
#include "wavefunction.hpp"

namespace autoqc {

using FCIComplex = std::complex<double>;
constexpr std::size_t kSpinors = 6, kMaxSector = 20;

template <class Group>
struct DoubleGroupFCIModel {
  using T = FCIComplex;
  struct Mode {
    unsigned dest;
    T phase;
  };
  std::array<std::uint16_t, 3> labels{
      Group::kBaseOrder, Group::kBaseOrder,
      Group::kBaseOrder + (Group::kBaseOrder == 8 ? 1 : 0)};
  std::array<std::size_t, kSpinors> columns{0, 1, 2, 3, 4, 5};
  std::array<T, kSpinors * kSpinors> h_memory{};
  std::array<T, kSpinors * kSpinors * kSpinors * kSpinors> v_memory{};
  NDArray<T, 2> h{h_memory, {kSpinors, kSpinors}};
  NDArray<T, 4> v{v_memory, {kSpinors, kSpinors, kSpinors, kSpinors}};
  std::array<std::array<Mode, kSpinors>, Group::kOrder> actions{};
  CIHamiltonianView<T> input{
      {{BasisDigest{1}, AoRepresentation::kSpherical, kSpinors},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns},
      h.AsConst(),
      v.AsConst(),
      0,
      .25,
      CIOrbitalLayout::kSpinOrbital};

  DoubleGroupFCIModel() {
    for (std::uint16_t g = 0; g < Group::kOrder; ++g) {
      for (unsigned p = 0; p < kSpinors; ++p) {
        const auto matrix = Group::Representation(labels[p / 2], g);
        const unsigned row = p % 2;
        const unsigned target = matrix[row] == T{} ? 1 : 0;
        actions[g][p] = {2 * (p / 2) + target, matrix[2 * target + row]};
      }
    }
    const auto factor = [](unsigned p, unsigned q) {
      return T(as<double>((p + 1) * (q + 1)) / 128.,
               (as<double>(p) - as<double>(q)) / 64.);
    };
    for (unsigned p = 0; p < kSpinors; ++p) {
      for (unsigned q = 0; q < kSpinors; ++q) {
        for (const auto& action : actions) {
          const auto [a, ap] = action[p];
          const auto [b, bp] = action[q];
          const auto left = std::conj(ap) * bp * factor(a, b);
          h.At({p, q}) += left / double(Group::kOrder);
          for (unsigned r = 0; r < kSpinors; ++r) {
            for (unsigned s = 0; s < kSpinors; ++s) {
              const auto [c, cp] = action[r];
              const auto [d, dp] = action[s];
              v.At({p, q, r, s}) += left * std::conj(cp) * dp * factor(c, d) /
                                    double(Group::kOrder);
            }
          }
        }
        if (p == q) {
          const auto pair = p / 2;
          h.At({p, p}) += as<double>(pair) / 8. - 1.;
        }
      }
    }
  }

  std::pair<unsigned, T> Wedge(std::uint16_t g, unsigned bits) const {
    unsigned mask = 0;
    T phase = 1.;
    for (unsigned p = 0; p < kSpinors; ++p) {
      if (!(bits & (1U << p))) {
        continue;
      }
      const auto [q, factor] = actions[g][p];
      phase *= factor;
      if (std::popcount(mask >> q) % 2) {
        phase = -phase;
      }
      mask |= 1U << q;
    }
    return {mask, phase};
  }
};

static void FCIDenseSpectrum(NDArray<const FCIComplex, 2> matrix,
                             std::span<double> values,
                             ExecutionContext& context) {
  const NDArraySpace<FCIComplex> space(values.size());
  const auto plan = SolverWorkspacePlan<NDArraySpace<FCIComplex>>::Prepare(
      space, 0, 0, 0, 0, EighWorkspace<FCIComplex>(values.size()));
  auto work = plan.Allocate(SystemAllocator());
  context.Require(as<bool>(work));
  SolverWorkspace workspace(plan, space, work.Value().Span());
  std::array<FCIComplex, kMaxSector * kMaxSector> vectors{};
  context.Require(EighInto(matrix, NDArray<double, 1>(values, {values.size()}),
                           space.Bind(vectors, values.size()),
                           workspace.Lapack()) == 0);
}

template <class Op, class H, class Sector, class T>
static void CheckProductProjection(const H& h,
                                   std::span<const std::size_t> widths,
                                   Sector selection, NDArray<const T, 2> input,
                                   NDArray<T, 2> reference) {
  const auto n = reference.shape()[0];
  std::array<T, kMaxSector * kMaxSector> storage{};
  auto result = ArrayColumnMatrix(std::span<T>(storage), n, n);
  Op op(h, widths, selection,
        {.roots = 2, .action = CIAction::kBinSim, .threads = 2},
        SystemAllocator(), 2UZ << 20);
  ASSERT_EQ(op.Dimension(), n);
  op.ApplyBlock(input, result);
  for (auto i = 0UZ; i < n; ++i) {
    for (auto j = 0UZ; j < n; ++j) {
      EXPECT_NEAR(std::abs(result.At({i, j}) - reference.At({i, j})), 0.,
                  4e-14);
    }
  }
}

template <PointGroup point_group>
static void CheckDoubleGroupFCI(ExecutionContext& context, bool all_counts) {
  using T = FCIComplex;
  using Group = DoublePointGroupTable<point_group>;
  using Op = CISTPOperator<T, Group>;
  using Word = CIDeterminantSpace::Word;
  using Dense = std::array<T, kMaxSector * kMaxSector>;
  static_assert(LocalCIBinding<T, SpinorFCI, SymmetrySpec<Group>>);
  static_assert(!LocalCIBinding<T, SpinOrbitalFCI, SymmetrySpec<Group>>);
  static_assert(LocalCIBinding<
                T, SpinorFCI,
                SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>>);
  const auto allocator = SystemAllocator();
  constexpr auto kLimit = 2UZ * 1024 * 1024;
  constexpr std::array<std::size_t, 2> kWidths{3, 3};
  constexpr CISTPOptions kPaged{.spectators = 3, .pair_rows = 3, .roots = 2};
  auto cached = kPaged;
  cached.cached_link_bytes = 128UZ * 1024;
  DoubleGroupFCIModel<Group> model;
  double max_remote = 0., max_spin_mixing = 0.;
  for (std::size_t electrons = all_counts ? 0 : 2;
       electrons <= (all_counts ? kSpinors : 3); ++electrons) {
    model.input.electrons = electrons;
    const auto parity = electrons % 2 ? -1 : 1;
    const CIDeterminantSpace colex(kSpinors, electrons, allocator, kLimit);
    const auto d = colex.Dimension();
    Dense identity_data{}, h_data{};
    const auto eye = ArrayColumnMatrix(std::span<T>(identity_data), d, d);
    const auto h = ArrayColumnMatrix(std::span<T>(h_data), d, d);
    for (std::size_t i = 0; i < d; ++i) {
      eye.At({i, i}) = 1.;
    }
    CIDeterminantOperator oracle(model.input, allocator, kLimit);
    oracle.ApplyBlock(eye.AsConst(), h);
    std::array<Word, kMaxSector> occupations{};
    for (std::size_t i = 0; i < d; ++i) {
      colex.UnrankInto(i, std::span(&occupations[i], 1));
    }
    if (electrons == 2) {
      for (std::size_t j = 0; j < d; ++j) {
        for (std::size_t i = 0; i < d; ++i) {
          if (std::popcount(occupations[i] & 0b101010) !=
              std::popcount(occupations[j] & 0b101010)) {
            max_spin_mixing = std::max(max_spin_mixing, std::abs(h.At({i, j})));
          }
        }
      }
    }
    std::array<double, kMaxSector> full_spectrum{}, sector_spectrum{};
    FCIDenseSpectrum(h.AsConst(), std::span(full_spectrum).first(d), context);
    std::size_t roots_seen = 0;
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      if (Group::CentralSign(g) != parity) {
        continue;
      }
      const auto rows = Group::Dimension(g);
      std::array<Dense, 2> frames{};
      std::size_t multiplicity = 0;
      for (unsigned row = 0; row < rows; ++row) {
        const CIDoubleGroupSelection selection{model.labels, g, row};
        Op local(model.input, kWidths, selection, kPaged, allocator, kLimit);
        const auto n = local.Dimension();
        if (row == 0) {
          multiplicity = n;
        }
        EXPECT_EQ(n, multiplicity);
        EXPECT_EQ(local.ActiveIrrep(), g);
        EXPECT_EQ(local.Row(), row);
        if (!n) {
          continue;
        }
        const auto q = ArrayColumnMatrix(std::span<T>(frames[row]), d, n);
        for (std::size_t i = 0; i < n; ++i) {
          std::array<Word, 1> first{}, second{};
          const auto weights = local.BasisComponentsInto(i, first, second);
          q.At({colex.Rank(first), i}) = weights[0];
          if (weights[1]) {
            q.At({colex.Rank(second), i}) = weights[1];
          }
        }
        Dense initial_data{}, sigma_data{}, reference_data{}, expanded_data{};
        const auto initial =
            ArrayColumnMatrix(std::span<T>(initial_data), n, n);
        const auto sigma = ArrayColumnMatrix(std::span<T>(sigma_data), n, n);
        const auto reference =
            ArrayColumnMatrix(std::span<T>(reference_data), d, n);
        const auto expanded =
            ArrayColumnMatrix(std::span<T>(expanded_data), d, n);
        for (std::size_t i = 0; i < n; ++i) {
          initial.At({i, i}) = 1.;
        }
        local.ApplyBlock(initial.AsConst(), sigma);
        CheckProductProjection<Op>(model.input, kWidths, selection,
                                   initial.AsConst(), sigma);
        MatmulInto(q.AsConst().TransposeView({1, 0}),
                   h.AsConst().TransposeView({1, 0}),
                   reference.TransposeView({1, 0}));
        MatmulInto(sigma.AsConst().TransposeView({1, 0}),
                   q.AsConst().TransposeView({1, 0}),
                   expanded.TransposeView({1, 0}));
        for (std::size_t j = 0; j < n; ++j) {
          for (std::size_t i = 0; i < d; ++i) {
            EXPECT_LT(std::abs(reference.At({i, j}) - expanded.At({i, j})),
                      4e-14);
          }
          for (std::size_t i = 0; i < n; ++i) {
            T overlap{};
            for (std::size_t k = 0; k < d; ++k) {
              overlap += std::conj(q.At({k, i})) * q.At({k, j});
            }
            EXPECT_LT(std::abs(overlap - T(i == j)), 2e-14);
          }
        }
        std::array<double, kMaxSector> diagonal{};
        local.DiagonalInto({std::span(diagonal).first(n), {n}});
        for (std::size_t i = 0; i < n; ++i) {
          EXPECT_NEAR(diagonal[i], std::real(sigma.At({i, i})), 4e-14);
        }
        context.Require(roots_seen + n <= d);
        FCIDenseSpectrum(sigma.AsConst(),
                         std::span(sector_spectrum).subspan(roots_seen, n),
                         context);
        roots_seen += n;

        auto sparse_tiles = cached;
        if (electrons == 3) {
          sparse_tiles.spectators = 1;
        }
        Op distributed(model.input, kWidths, selection, sparse_tiles, allocator,
                       kLimit, &context);
        const auto& geometry = distributed.DistributedSpace();
        auto xbank = geometry.MakeBank(n, allocator);
        auto ybank = geometry.MakeBank(n, allocator);
        const auto x = geometry.Bind(xbank), y = geometry.Bind(ybank);
        const auto scale = [&](std::size_t column) {
          return electrons == 3 && column == 0 ? 1e-24 : 1.;
        };
        if (electrons == 3) {
          if (geometry.LocalRows()) {
            constexpr std::array offsets{0UZ, 1UZ};
            constexpr std::array rows{0UZ};
            constexpr std::array coefficient{T(1.)};
            EXPECT_EQ(distributed.SparseWorkspaceEntries(
                          {offsets, rows, coefficient}),
                      3U);
            EXPECT_EQ(
                local.SparseWorkspaceEntries({offsets, rows, coefficient}), 6U);
          }
          geometry.Fill(x);
          geometry.WithLocal(geometry.ReadOnly(x), [&](auto tile) {
            ApplySparseFixtureBlock(distributed, tile, y, allocator);
          });
          geometry.WithLocal(y, [&](auto tile) {
            for (std::size_t j = 0; j < n; ++j) {
              for (std::size_t i = 0; i < geometry.LocalRows(); ++i) {
                EXPECT_EQ(tile.At({i, j}), T{});
              }
            }
          });
        }
        geometry.WithLocal(x, [&](auto tile) {
          FillInto(tile, T{});
          for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
            const auto column = geometry.LocalBegin() + i;
            tile.At({i, column}) = scale(column);
          }
        });
        geometry.WithLocal(geometry.ReadOnly(x), [&](auto tile) {
          ApplySparseFixtureBlock(distributed, tile, y, allocator);
        });
        geometry.WithLocal(y, [&](auto tile) {
          for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
            const auto address = geometry.LocalBegin() + i;
            for (std::size_t j = 0; j < n; ++j) {
              EXPECT_LT(
                  std::abs(tile.At({i, j}) - scale(j) * sigma.At({address, j})),
                  4e-14 * scale(j));
              if (j < geometry.LocalBegin() ||
                  j >= geometry.LocalBegin() + geometry.LocalRows()) {
                max_remote = std::max(max_remote, std::abs(tile.At({i, j})));
              }
            }
          }
        });
      }
      for (auto element : Group::Generators()) {
        const auto rep = Group::Representation(g, element);
        const auto q0 =
            ArrayColumnMatrix(std::span<T>(frames[0]), d, multiplicity);
        const auto q1 =
            ArrayColumnMatrix(std::span<T>(frames[1]), d, multiplicity);
        for (std::size_t j = 0; j < multiplicity; ++j) {
          for (std::size_t i = 0; i < d; ++i) {
            const auto [mask, phase] = model.Wedge(element, occupations[i]);
            const Word bits = mask;
            const auto dest = colex.Rank(std::span(&bits, 1));
            EXPECT_LT(
                std::abs(phase * q0.At({i, j}) - (q0.At({dest, j}) * rep[0] +
                                                  q1.At({dest, j}) * rep[2])),
                2e-14);
            if (rows == 2) {
              EXPECT_LT(
                  std::abs(phase * q1.At({i, j}) - (q0.At({dest, j}) * rep[1] +
                                                    q1.At({dest, j}) * rep[3])),
                  2e-14);
            }
          }
        }
      }
    }
    EXPECT_EQ(roots_seen, d);
    std::ranges::sort(std::span(sector_spectrum).first(roots_seen));
    for (std::size_t i = 0; i < d; ++i) {
      EXPECT_NEAR(sector_spectrum[i], full_spectrum[i], 5e-13);
    }
  }
  EXPECT_GT(max_spin_mixing, 1e-6);
  if (context.Size() > 1) {
    EXPECT_GT(context.Max(max_remote), 1e-6);
  }
  model.input.electrons = 2;
  EXPECT_THROW(
      Op(model.input, kWidths, {model.labels, 0}, kPaged, allocator, 1),
      std::bad_alloc);
  EXPECT_THROW(
      Op(model.input, kWidths, {model.labels, 0, 1}, kPaged, allocator, kLimit),
      ArrayError);
  const std::array<std::uint16_t, 1> frozen{model.labels[0]};
  EXPECT_THROW(Op(model.input, kWidths, {model.labels, 0, 0, frozen}, kPaged,
                  allocator, kLimit),
               ArrayError);
  model.h.At({0, 0}) += .125;
  EXPECT_THROW(
      Op(model.input, kWidths, {model.labels, 0}, kPaged, allocator, kLimit),
      ArrayError);
}

static void CheckPartnerAcrossWords() {
  using T = FCIComplex;
  using Group = DoublePointGroupTable<PointGroup::kD2h>;
  using Sub = CIDoubleGroupDiagonal<Group>;
  using Word = CIDeterminantSpace::Word;
  constexpr std::size_t kModes = 66;
  constexpr std::uint16_t kIrrep = Group::kBaseOrder;
  const auto allocator = SystemAllocator();
  std::array<std::uint16_t, kModes / 2> doublets{};
  doublets.fill(kIrrep);
  const std::array<T, 1> zero{};
  CIHamiltonianView<T> input{};
  input.one_body = {zero, {kModes, kModes}, {0, 0}, 0};
  input.electrons = 1;
  input.layout = CIOrbitalLayout::kSpinOrbital;
  for (unsigned row = 0; row < 2; ++row) {
    std::array<std::uint16_t, kModes> labels{};
    const auto selection = CIDoubleGroupSelection{doublets, kIrrep, row};
    CIDoubleGroupDeterminantSpace<Group> sector(selection, input, labels);
    const CIAbelianDeterminantSpace<Sub> strings(labels, 1, allocator, 16384);
    std::array<Word, 2> bits{}, partner{};
    sector.Prepare(strings, bits, allocator);
    ASSERT_EQ(sector.Dimension(), kModes / 2);
    for (std::size_t i = 0; i < sector.Dimension(); ++i) {
      const auto weights = sector.ComponentsInto(i, bits, partner);
      EXPECT_EQ(weights[0], 1.);
      EXPECT_EQ(weights[1], 0.);
      EXPECT_EQ(CIDeterminantSpace::NextMode(bits, kModes, 0, true),
                2 * i + row);
      const auto [address, weight] = sector.Address(bits, partner);
      EXPECT_EQ(address, i);
      EXPECT_EQ(weight, 1.);
    }
  }
}

static void CheckDoubleGroupSpectatorFallback(ExecutionContext& context) {
  using T = FCIComplex;
  using Group = DoublePointGroupTable<PointGroup::kD2h>;
  using Op = CISTPOperator<T, Group>;
  using Word = CIDeterminantSpace::Word;
  DoubleGroupFCIModel<Group> model;
  model.input.electrons = 4;
  const auto allocator = SystemAllocator();
  constexpr auto kLimit = 2UZ * 1024 * 1024;
  constexpr double kRoundoff = 0x1p-47;
  constexpr std::array<std::size_t, 2> kWidths{3, 3};
  constexpr CISTPOptions kTiles{.spectators = 1,
                                .pair_rows = 3,
                                .roots = 2,
                                .cached_link_bytes = 128UZ * 1024};
  const CIDoubleGroupSelection selection{model.labels, 0};
  const auto h = model.h.At({0, 0});
  const auto g = model.v.At({0, 0, 2, 2});
  std::array<std::uint64_t, 4> messages{};
  for (unsigned variant = 0; variant < messages.size(); ++variant) {
    model.h.At({0, 0}) = h + ((variant & 1) ? kRoundoff : 0.);
    model.v.At({0, 0, 2, 2}) = model.v.At({2, 2, 0, 0}) =
        g + ((variant & 2) ? kRoundoff : 0.);
    model.input.identity.hamiltonian.revision = variant + 1;
    std::array<std::uint16_t, kSpinors> labels{};
    const CIDoubleGroupDeterminantSpace<Group> space(selection, model.input,
                                                     labels);
    EXPECT_EQ(space.FoldSpectators(1), (variant & 1) == 0);
    EXPECT_EQ(space.FoldSpectators(2), (variant & 2) == 0);
    Op op(model.input, kWidths, selection, kTiles, allocator, kLimit, &context);
    const auto n = op.Dimension();
    if (variant == 0) {
      Op blocks(model.input, kWidths, selection, kTiles, allocator, kLimit);
      auto link_only = kTiles;
      link_only.cached_link_bytes = blocks.CachedLinkBytes();
      Op links(model.input, kWidths, selection, link_only, allocator, kLimit);
      EXPECT_EQ(blocks.CachedLinkBytes(), links.CachedLinkBytes());
      EXPECT_GT(blocks.Bytes(), links.Bytes());
      std::array<T, kMaxSector> input{}, block_output{}, link_output{};
      const auto x = ArrayColumnMatrix(std::span<T>(input), n, 1);
      const auto a = ArrayColumnMatrix(std::span<T>(block_output), n, 1);
      const auto b = ArrayColumnMatrix(std::span<T>(link_output), n, 1);
      for (std::size_t i = 0; i < n; ++i) {
        x.At({i, 0}) = T(.1 * as<double>(i + 1), .2);
      }
      blocks.ApplyBlock(x.AsConst(), a);
      links.ApplyBlock(x.AsConst(), b);
      for (std::size_t i = 0; i < n; ++i) {
        EXPECT_LT(std::abs(a.At({i, 0}) - b.At({i, 0})), 1e-14);
      }
    }
    CIDeterminantOperator oracle(model.input, allocator, kLimit);
    const auto d = oracle.Space().Dimension();
    std::array<T, kMaxSector> in{}, out{};
    const auto lifted = ArrayColumnMatrix(std::span<T>(in), d, 1);
    const auto result = ArrayColumnMatrix(std::span<T>(out), d, 1);
    for (std::size_t i = 0; i < n; ++i) {
      std::array<Word, 1> a{}, b{};
      const auto w = op.BasisComponentsInto(i, a, b);
      const T coefficient(.1 * as<double>(i + 1), .2);
      lifted.At({oracle.Space().Rank(a), 0}) = w[0] * coefficient;
      if (w[1] != 0.) {
        lifted.At({oracle.Space().Rank(b), 0}) = w[1] * coefficient;
      }
    }
    oracle.ApplyBlock(lifted.AsConst(), result);
    const auto check = [&](Op& candidate, std::size_t roots) {
      const auto scale = [](std::size_t j) { return 1. + as<double>(j) / 64.; };
      const auto& geometry = candidate.DistributedSpace();
      auto xbank = geometry.MakeBank(roots, allocator);
      auto ybank = geometry.MakeBank(roots, allocator);
      const auto x = geometry.Bind(xbank), y = geometry.Bind(ybank);
      geometry.WithLocal(x, [&](auto tile) {
        for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
          const auto row = geometry.LocalBegin() + i;
          for (std::size_t j = 0; j < roots; ++j) {
            tile.At({i, j}) = scale(j) * T(.1 * as<double>(row + 1), .2);
          }
        }
      });
      const auto before = context.Stats().messages;
      candidate.ApplyBlock(geometry.ReadOnly(x), y);
      const auto count = context.Stats().messages - before;
      geometry.WithLocal(y, [&](auto tile) {
        for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
          std::array<Word, 1> a{}, b{};
          const auto w =
              candidate.BasisComponentsInto(geometry.LocalBegin() + i, a, b);
          auto expected = w[0] * result.At({oracle.Space().Rank(a), 0});
          if (w[1] != 0.) {
            expected += w[1] * result.At({oracle.Space().Rank(b), 0});
          }
          for (std::size_t j = 0; j < roots; ++j) {
            EXPECT_LT(std::abs(tile.At({i, j}) - scale(j) * expected), 1e-14);
          }
        }
      });
      return count;
    };
    check(op, 1);
    if (context.Size() > 1) {
      // Measure the independent folding decisions on separate one- and
      // two-electron panels, even when the cached operator can fuse them.
      auto paged = kTiles;
      paged.cached_link_bytes = 0;
      Op separate(model.input, kWidths, selection, paged, allocator, kLimit,
                  &context);
      messages[variant] = check(separate, 1);
    }
    if (context.Size() > context.NodeSize()) {
      // At least one owner has 65 nonzeros, selecting the dense sweep.
      const auto tiled_messages = check(op, 65);
      if (variant == 0) {
        // All roots fit in a tile, so several adjacent pages share a packet.
        auto packet_tiles = kTiles;
        packet_tiles.roots = 65;
        Op packets(model.input, kWidths, selection, packet_tiles, allocator,
                   kLimit, &context);
        EXPECT_LT(check(packets, 65), tiled_messages);
        auto link_only = kTiles;
        link_only.cached_link_bytes = context.MaxCount(op.CachedLinkBytes());
        Op fallback(model.input, kWidths, selection, link_only, allocator,
                    kLimit, &context);
        EXPECT_EQ(op.CachedLinkBytes(), fallback.CachedLinkBytes());
        EXPECT_GT(op.Bytes(), fallback.Bytes());
        EXPECT_LT(tiled_messages, check(fallback, 65));
      }
    }
  }
  if (context.Size() > 1) {
    EXPECT_LT(messages[0], messages[1]);
    EXPECT_LT(messages[0], messages[2]);
    EXPECT_LT(messages[1], messages[3]);
    EXPECT_LT(messages[2], messages[3]);
    // An inconsistent exactness decision would otherwise change the number
    // of collective panels for indistinguishable input version words.
    model.h.At({0, 0}) = h + (context.Rank() ? kRoundoff : 0.);
    model.v.At({0, 0, 2, 2}) = model.v.At({2, 2, 0, 0}) = g;
    EXPECT_THROW(Op(model.input, kWidths, selection, kTiles, allocator, kLimit,
                    &context),
                 ArrayError);
  }
}

static void CheckQuaternionRows(ExecutionContext& context) {
  CheckDoubleGroupFCI<PointGroup::kD2h>(context, true);
  CheckDoubleGroupFCI<PointGroup::kD2>(context, false);
  CheckDoubleGroupFCI<PointGroup::kC2v>(context, false);
  CheckDoubleGroupSpectatorFallback(context);
}

template <class Group>
using KramersIntegralScalar = CISpinorIntegralScalar<
    SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>>;
static_assert(std::is_same_v<
              KramersIntegralScalar<DoublePointGroupTable<PointGroup::kC1>>,
              FCIComplex>);
static_assert(std::is_same_v<
              KramersIntegralScalar<DoublePointGroupTable<PointGroup::kCi>>,
              FCIComplex>);
static_assert(std::is_same_v<
              KramersIntegralScalar<DoublePointGroupTable<PointGroup::kC2>>,
              FCIComplex>);
static_assert(std::is_same_v<
              KramersIntegralScalar<DoublePointGroupTable<PointGroup::kCs>>,
              FCIComplex>);
static_assert(std::is_same_v<
              KramersIntegralScalar<DoublePointGroupTable<PointGroup::kC2h>>,
              FCIComplex>);
static_assert(std::is_same_v<
              KramersIntegralScalar<DoublePointGroupTable<PointGroup::kC2v>>,
              double>);
static_assert(
    std::is_same_v<
        KramersIntegralScalar<DoublePointGroupTable<PointGroup::kD2>>, double>);
static_assert(std::is_same_v<
              KramersIntegralScalar<DoublePointGroupTable<PointGroup::kD2h>>,
              double>);
static_assert(
    std::is_same_v<CISpinorIntegralScalar<
                       SymmetrySpec<DoublePointGroupTable<PointGroup::kD2h>>>,
                   FCIComplex>);

template <PointGroup point_group>
static void CheckKramersRealFCI(ExecutionContext& context) {
  using Group = DoublePointGroupTable<point_group>;
  using ComplexOp = CISTPOperator<FCIComplex, Group>;
  using RealOp = CISTPOperator<double, Group, CIHamiltonianView<FCIComplex>>;
  constexpr std::array<std::size_t, 2> widths{3, 3};
  constexpr std::array<std::size_t, kSpinors> partners{1, 0, 3, 2, 5, 4};
  constexpr std::array<std::uint8_t, kSpinors> phases{0, 2, 0, 2, 0, 2};
  constexpr CISTPOptions options{.spectators = 3,
                                 .pair_rows = 3,
                                 .roots = 3,
                                 .cached_link_bytes = 128UZ * 1024};
  constexpr auto bytes = 2UZ * 1024 * 1024;
  const auto allocator = SystemAllocator();
  DoubleGroupFCIModel<Group> model;
  for (auto buffer : {std::span<FCIComplex>(model.h_memory),
                      std::span<FCIComplex>(model.v_memory)}) {
    for (auto& element : buffer) {
      element = element.real();
    }
  }
  constexpr auto kPairs = PairCount(kSpinors, PairKind::kAntisymmetric);
  std::array<FCIComplex, kPairs * kPairs> pair_storage{};
  const NDArray<FCIComplex, 2> pairs(pair_storage, {kPairs, kPairs});
  for (std::size_t i = 0; i < kPairs; ++i) {
    const auto [q, p] = PairCoordinates(i, kSpinors, PairKind::kAntisymmetric);
    for (std::size_t j = 0; j < kPairs; ++j) {
      const auto [s, r] =
          PairCoordinates(j, kSpinors, PairKind::kAntisymmetric);
      pairs.At({i, j}) = model.input.Antisymmetrized(p, q, r, s);
    }
  }
  for (std::size_t electrons : {2UZ, 3UZ}) {
    model.input.electrons = electrons;
    auto canonical = model.input;
    canonical.chemists = {};
    canonical.pair_integrals = pairs.AsConst();
    auto ambiguous = canonical;
    ambiguous.chemists = model.input.chemists;
    EXPECT_THROW(ambiguous.Validate(), ArrayError);
    const auto diagonal = pairs.At({0, 0});
    pairs.At({0, 0}) += FCIComplex(0, 1);
    EXPECT_THROW(canonical.Validate(), ArrayError);
    pairs.At({0, 0}) = diagonal;
    struct SingleRow {
      NDArray<const FCIComplex, 2> pairs;
      std::array<FCIComplex, kPairs> diagonal{}, cache{};
      std::size_t reads = 0;
    } rows{pairs.AsConst(), {}, {}, 0};
    for (std::size_t i = 0; i < kPairs; ++i) {
      rows.diagonal[i] = pairs.At({i, i});
    }
    auto streamed = canonical;
    streamed.pair_integrals.reset();
    streamed.pair_rows = CIPairRowsView<FCIComplex>{
        &rows, rows.diagonal, rows.cache,
        [](void* state, std::size_t row) -> std::span<const FCIComplex> {
          auto& source = *static_cast<SingleRow*>(state);
          ++source.reads;
          for (std::size_t column = 0; column < kPairs; ++column) {
            source.cache[column] = source.pairs.At({row, column});
          }
          return source.cache;
        },
        [](void*) {}};
    const auto irrep =
        std::uint16_t(electrons % 2 ? Group::kBaseOrder : Group::kIdentity);
    for (unsigned row = 0; row < Group::Dimension(irrep); ++row) {
      const CIDoubleGroupSelection sector{model.labels, irrep, row};
      const CIDoubleGroupKramersSelection selection{sector,
                                                    {partners, phases, -1}};
      if (electrons == 3 && row == 0) {
        std::array<FCIComplex, kPairs> scratch{};
        rows.reads = 0;
        EXPECT_EQ(CheckCISpinorTimeReversal(streamed, selection.active,
                                            selection.frozen, scratch),
                  CheckCISpinorTimeReversal(canonical, selection.active,
                                            selection.frozen));
        EXPECT_EQ(rows.reads, kPairs);
        // A defect is detected even on the higher member of a row orbit.
        constexpr auto changed = PairIndex(3, 1, PairKind::kAntisymmetric);
        const auto original = rows.diagonal[changed];
        for (const auto perturbation : {0x1p-47, .125}) {
          rows.diagonal[changed] = pairs.At({changed, changed}) =
              original + perturbation;
          if (perturbation == 0x1p-47) {
            const auto exact = CheckCISpinorTimeReversal(
                streamed, selection.active, selection.frozen, scratch);
            EXPECT_FALSE(exact[1]);
          } else {
            EXPECT_THROW(CheckCISpinorTimeReversal(streamed, selection.active,
                                                   selection.frozen, scratch),
                         ArrayError);
          }
        }
        rows.diagonal[changed] = pairs.At({changed, changed}) = original;
      }
      rows.reads = 0;
      ComplexOp reference(model.input, widths, sector, options, allocator,
                          bytes);
      RealOp local(canonical, widths, selection, options, allocator, bytes);
      RealOp distributed(streamed, widths, selection, options, allocator, bytes,
                         &context);
      EXPECT_EQ(rows.reads, 3 * kPairs);
      const auto n = reference.Dimension();
      context.Require(n > 0 && n <= kMaxSector && local.Dimension() == n &&
                          distributed.Dimension() == n,
                      ArrayErrorCode::kLayout);
      EXPECT_LT(local.Bytes(), reference.Bytes());
      using Word = CIDeterminantSpace::Word;
      const auto theta = [](Word bits) {
        Word target = 0;
        int sign = 1;
        for (std::size_t p = 0; p < kSpinors; ++p) {
          if (bits & (Word{1} << p)) {
            const auto q = p ^ 1U;
            if ((p + std::popcount(target >> q)) % 2) {
              sign = -sign;
            }
            target |= Word{1} << q;
          }
        }
        return std::pair{target, sign};
      };
      auto other_sector = sector;
      other_sector.row ^= electrons % 2;
      ComplexOp partner(model.input, widths, other_sector, options, allocator,
                        bytes);
      double phase = 0.;
      for (std::size_t i = 0; i < n; ++i) {
        std::array<double, 1UZ << kSpinors> transformed{};
        std::array<Word, 1> first{}, second{};
        const auto weights = local.BasisComponentsInto(i, first, second);
        for (std::size_t component = 0; component < weights.size();
             ++component) {
          if (weights[component]) {
            const auto bits = component ? second[0] : first[0];
            const auto [destination, sign] = theta(bits);
            const auto [twice, sign2] = theta(destination);
            EXPECT_EQ(twice, bits);
            EXPECT_EQ(sign * sign2, electrons % 2 ? -1 : 1);
            transformed[destination] += sign * weights[component];
          }
        }
        const auto other = partner.BasisComponentsInto(i, first, second);
        const double inner = other[0] * transformed[first[0]] +
                             other[1] * transformed[second[0]];
        EXPECT_NEAR(std::abs(inner), 1., 2e-15);
        if (i == 0) {
          phase = inner;
        }
        EXPECT_NEAR(inner, phase, 2e-15);
      }
      std::array<FCIComplex, kMaxSector * kMaxSector> cx{}, cy{};
      std::array<double, kMaxSector * kMaxSector> rx{}, ry{};
      const auto a = ArrayColumnMatrix(std::span<FCIComplex>(cx), n, n),
                 b = ArrayColumnMatrix(std::span<FCIComplex>(cy), n, n);
      const auto c = ArrayColumnMatrix(std::span<double>(rx), n, n),
                 d = ArrayColumnMatrix(std::span<double>(ry), n, n);
      for (std::size_t i = 0; i < n; ++i) {
        a.At({i, i}) = c.At({i, i}) = 1.;
      }
      reference.ApplyBlock(a.AsConst(), b);
      ApplySparseFixtureBlock(local, c.AsConst(), d, allocator);
      const auto initial_reads = rows.reads;
      CheckProductProjection<RealOp>(streamed, widths, selection, c.AsConst(),
                                     d);
      EXPECT_LE(rows.reads - initial_reads, 8 * kPairs);
      if (electrons % 2) {
        std::array<FCIComplex, kMaxSector> source{}, mapped{}, action{},
            image{};
        for (auto i = 0UZ; i < n; ++i) {
          source[i] = {.1 * as<double>((i + 1)), -.2 * as<double>(i)};
        }
        const auto view = [&](std::span<FCIComplex> data) {
          return ArrayColumnMatrix(data, n, 1);
        };
        EXPECT_THROW(reference.CopyPartnerRowInto(view(source).AsConst(),
                                                  reference, view(mapped)),
                     ArrayError);
        EXPECT_THROW(reference.CopyPartnerRowInto(view(source).AsConst(),
                                                  partner, view(source)),
                     ArrayError);
        reference.CopyPartnerRowInto(view(source).AsConst(), partner,
                                     view(mapped));
        EXPECT_EQ(source, mapped);
        reference.ApplyBlock(view(source).AsConst(), view(action));
        partner.ApplyBlock(view(mapped).AsConst(), view(image));
        for (auto i = 0UZ; i < n; ++i) {
          EXPECT_NEAR(std::abs(action[i] - image[i]), 0., 2e-14);
        }
      }
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          EXPECT_NEAR(std::abs(b.At({i, j}) - d.At({i, j})), 0., 2e-14);
        }
      }
      std::array<double, kSpinors * kSpinors> rd{};
      std::array<FCIComplex, kSpinors * kSpinors> cd{};
      const auto shape = std::array{kSpinors, kSpinors};
      const NDArray<const double, 1> state(std::span(rx).first(n), {n});
      const NDArray<const FCIComplex, 1> complex_state(std::span(cx).first(n),
                                                       {n});
      local.RDM1Into(state, state, NDArray<double, 2>(rd, shape));
      reference.RDM1Into(complex_state, complex_state,
                         NDArray<FCIComplex, 2>(cd, shape));
      for (std::size_t i = 0; i < rd.size(); ++i) {
        EXPECT_NEAR(std::abs(rd[i] - cd[i]), 0., 2e-14);
      }
      std::array<double, kMaxSector> expected{}, values{}, diagonal{};
      auto spectrum = std::span(expected).first(n);
      FCIDenseSpectrum(b.AsConst(), spectrum, context);
      const auto& space = distributed.DistributedSpace();
      auto guess = space.MakeBank(n, allocator),
           result = space.MakeBank(n, allocator);
      const auto guess_block = space.Bind(guess),
                 roots_block = space.Bind(result);
      const auto initialize = [](const auto& geometry, auto input) {
        geometry.WithLocal(input, [&](auto owned) {
          FillInto(owned, 0.);
          for (std::size_t i = 0; i < owned.shape()[0]; ++i) {
            owned.At({i, geometry.LocalBegin() + i}) = 1.;
          }
        });
      };
      const auto check_action = [&](const auto& geometry, auto output) {
        geometry.WithLocal(geometry.ReadOnly(output), [&](auto owned) {
          for (std::size_t i = 0; i < owned.shape()[0]; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              EXPECT_LT(std::abs(owned.At({i, j}) -
                                 b.At({geometry.LocalBegin() + i, j})),
                        2e-14);
            }
          }
        });
      };
      initialize(space, guess_block);
      if (electrons == 3 && row == 0) {
        auto other = selection;
        other.sector.row = 1;
        RealOp mate(streamed, widths, other, options, allocator, bytes,
                    &context);
        const auto& mate_space = mate.DistributedSpace();
        auto input = mate_space.MakeBank(n, allocator);
        auto output = mate_space.MakeBank(n, allocator);
        const auto x = mate_space.Bind(input), y = mate_space.Bind(output);
        distributed.CopyPartnerRowInto(space.ReadOnly(guess_block), mate, x);
        mate.ApplyBlock(mate_space.ReadOnly(x), y);
        check_action(mate_space, y);
      }
      const auto before = rows.reads;
      distributed.ApplyBlock(space.ReadOnly(guess_block), roots_block);
      EXPECT_EQ(rows.reads, before);
      check_action(space, roots_block);
      if (electrons == 3 && row == 0) {
        auto links_only = options;
        links_only.cached_link_bytes =
            context.MaxCount(distributed.CachedLinkBytes());
        RealOp streamed_fallback(streamed, widths, selection, links_only,
                                 allocator, bytes, &context);
        const auto& fallback = streamed_fallback.DistributedSpace();
        auto seed = fallback.MakeBank(n, allocator),
             sigma = fallback.MakeBank(n, allocator);
        const auto x = fallback.Bind(seed), y = fallback.Bind(sigma);
        initialize(fallback, x);
        const auto before_fallback = rows.reads;
        streamed_fallback.ApplyBlock(fallback.ReadOnly(x), y);
        EXPECT_GT(context.MaxCount(rows.reads - before_fallback), 0U);
        check_action(fallback, y);
      }
      EigenSolverOptions controls;
      controls.nroots = n;
      controls.restart_keep = n;
      controls.tolerance = {1e-11, 0.};
      controls.orthogonalization.method = GramSchmidt::kCgs2;
      const auto plan = EigenWorkspace(space, controls);
      auto scratch = plan.Allocate(allocator);
      context.Require(bool(scratch), ArrayErrorCode::kWorkspace);
      SolverWorkspace workspace(plan, space, scratch.Value().Span());
      workspace.PrepareVectorBank(
          allocator, space.BankRequirements(plan.Vectors()).metadata_bytes);
      std::array<EigenRootReport, kMaxSector> records{};
      const auto report = distributed.SolveInto(
          space.ReadOnly(guess_block), std::span(values).first(n), roots_block,
          std::span(records).first(n), controls, workspace,
          std::span(diagonal).first(space.LocalRows()));
      EXPECT_EQ(report.converged_roots, n);
      for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(values[i], expected[i], 1e-11);
        EXPECT_TRUE(records[i].verified);
        EXPECT_LT(records[i].residual, 1e-11);
      }
    }
  }
  model.input.electrons = 2;
  const CIDoubleGroupSelection sector{model.labels, Group::kIdentity};
  const CIDoubleGroupKramersSelection selection{sector, {partners, phases, -1}};
  auto wrong_phases = phases;
  std::swap(wrong_phases[0], wrong_phases[1]);
  const CIDoubleGroupKramersSelection wrong_gauge{sector,
                                                  {partners, wrong_phases, -1}};
  EXPECT_THROW(RealOp(model.input, widths, wrong_gauge, options, allocator,
                      bytes, &context),
               ArrayError);
  if constexpr (point_group == PointGroup::kD2h) {
    auto frozen_input = model.input;
    constexpr std::array<std::size_t, 2> frozen_columns{kSpinors, kSpinors + 1};
    constexpr std::array<std::size_t, 2> frozen_partners{1, 0};
    constexpr std::array<std::uint8_t, 2> frozen_phases{0, 2};
    constexpr std::array<std::uint16_t, 1> frozen_labels{Group::kBaseOrder};
    frozen_input.identity.frame.dimension = kSpinors + frozen_columns.size();
    frozen_input.identity.frame.representation = AoRepresentation::kSpinor;
    frozen_input.identity.projection = CIProjection::kNativeSpinor;
    frozen_input.identity.molecule_state = BasisDigest{4};
    frozen_input.identity.frozen_columns = frozen_columns;
    auto frozen = selection;
    frozen.sector.frozen_doublets = frozen_labels;
    EXPECT_THROW(RealOp(frozen_input, widths, frozen, options, allocator, bytes,
                        &context),
                 ArrayError);
    frozen.frozen = {frozen_partners, frozen_phases, -1};
    EXPECT_NO_THROW(RealOp(frozen_input, widths, frozen, options, allocator,
                           bytes, &context));
  }
  if (context.Rank() == context.Size() - 1) {
    const FCIComplex imaginary(0., .0625);
    model.h.At({0, 2}) += imaginary;
    model.h.At({1, 3}) += imaginary;
    model.h.At({2, 0}) -= imaginary;
    model.h.At({3, 1}) -= imaginary;
  }
  // The imaginary mixing preserves the unitary double group but breaks Theta.
  EXPECT_NO_THROW(ComplexOp(model.input, widths, sector, options, allocator,
                            bytes, &context));
  EXPECT_THROW(RealOp(model.input, widths, selection, options, allocator, bytes,
                      &context),
               ArrayError);
}

template <std::size_t kModes = 12>
static void CheckOddPairRowsWithTightCache(ExecutionContext& context) {
  using Group = DoublePointGroupTable<PointGroup::kD2h>;
  using C = FCIComplex;
  using RealOp = CISTPOperator<double, Group, CIHamiltonianView<C>>;
  using ComplexOp = CISTPOperator<C, Group>;
  constexpr auto kPairs = PairCount(kModes, PairKind::kAntisymmetric);
  constexpr auto kMemory = 2UZ * 1024 * 1024;
  constexpr std::array<std::size_t, 2> kWidths{kModes / 2, kModes / 2};
  const auto allocator = SystemAllocator();
  std::array<std::uint16_t, kModes / 2> labels;
  labels.fill(Group::kBaseOrder);
  std::array<std::size_t, kModes> columns{}, partners{};
  std::array<std::uint8_t, kModes> phases{};
  std::array<C, kModes * kModes> one{};
  for (std::size_t i = 0; i < kModes; ++i) {
    columns[i] = i;
    partners[i] = i ^ 1UZ;
    phases[i] = 2 * (i % 2);
    const auto pair = i / 2;
    one[i * kModes + i] = as<double>(pair) / 8.;
  }
  auto data = AllocateSolverBuffer<C>(allocator, kPairs * kPairs);
  const NDArray<C, 2> pair(data.Span(), {kPairs, kPairs});
  // An odd swap eigenvector includes fixed pairs and differences of
  // exchanged pairs, so the cached reconstruction needs both signs.
  std::array<double, kPairs> amplitudes{};
  for (std::size_t r = 0; r < kPairs; ++r) {
    const auto [q, p] = PairCoordinates(r, kModes, PairKind::kAntisymmetric);
    if ((p % 2) != (q % 2)) {
      amplitudes[r] = (p / 2 == q / 2 || p % 2 == 0 ? 1. : -1.) / 16.;
    }
  }
  struct Source {
    std::span<const C> data;
    std::array<C, kPairs> diagonal{};
    std::size_t reads = 0;
  } source{data.Span()};
  for (std::size_t i = 0; i < kPairs; ++i) {
    for (std::size_t j = 0; j < kPairs; ++j) {
      pair.At({i, j}) = amplitudes[i] * amplitudes[j];
    }
    source.diagonal[i] = pair.At({i, i});
  }
  const AO2MODataVersion rev{BasisDigest{8}, 1};
  const CIHamiltonianView<C> canonical{
      {{BasisDigest{7}, AoRepresentation::kSpherical, kModes},
       rev,
       rev,
       columns},
      {one, {kModes, kModes}},
      {},
      3,
      .5,
      CIOrbitalLayout::kSpinOrbital,
      pair.AsConst()};
  auto streamed = canonical;
  streamed.pair_integrals.reset();
  streamed.pair_rows =
      CIPairRowsView<C>{&source,
                        source.diagonal,
                        {},
                        [](void* state, std::size_t i) {
                          auto& provider = *static_cast<Source*>(state);
                          ++provider.reads;
                          return provider.data.subspan(i * kPairs, kPairs);
                        },
                        [](void*) {}};
  const CIDoubleGroupSelection sector{labels, Group::kBaseOrder, 1};
  const CIDoubleGroupKramersSelection real{sector, {partners, phases, -1}};
  CISTPOptions options{.spectators = 3,
                       .pair_rows = 7,
                       .roots = 2,
                       .cached_link_bytes = 64UZ * 1024};
  const auto check_action = [&](auto& op, CIHamiltonianView<C> dense,
                                auto selected, bool cached,
                                std::size_t columns = 2) {
    using Operator = std::remove_cvref_t<decltype(op)>;
    using Reference =
        std::conditional_t<std::same_as<Operator, RealOp>, ComplexOp, Operator>;
    const auto make_reference = [&] {
      if constexpr (std::same_as<Reference, CISTPOperator<C>>) {
        return Reference(dense, kWidths, {}, allocator, kMemory);
      } else {
        return Reference(dense, kWidths, selected, {}, allocator, kMemory);
      }
    };
    auto reference = make_reference();
    using Scalar =
        typename std::remove_cvref_t<decltype(op.DistributedSpace())>::Scalar;
    const auto n = reference.Dimension();
    auto x = AllocateSolverBuffer<C>(allocator, columns * n);
    auto y = AllocateSolverBuffer<C>(allocator, columns * n);
    const NDArray<C, 2> input(x.Span(), {n, columns}),
        output(y.Span(), {n, columns});
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < columns; ++j) {
        const auto phase = .4 * as<double>(i + 3 * j + 1);
        input.At({i, j}) = std::sin(phase);
        if constexpr (std::same_as<Scalar, C>) {
          input.At({i, j}) += C(0., std::cos(phase));
        }
      }
    }
    reference.ApplyBlock(input.AsConst(), output);
    const auto& space = op.DistributedSpace();
    auto trial = space.MakeBank(columns, allocator),
         sigma = space.MakeBank(columns, allocator);
    const auto from = space.Bind(trial), to = space.Bind(sigma);
    space.WithLocal(from, [&](auto block) {
      for (std::size_t i = 0; i < space.LocalRows(); ++i) {
        for (std::size_t j = 0; j < columns; ++j) {
          const auto value = input.At({space.LocalBegin() + i, j});
          if constexpr (std::same_as<Scalar, C>) {
            block.At({i, j}) = value;
          } else {
            block.At({i, j}) = value.real();
          }
        }
      }
    });
    const auto before = source.reads;
    op.ApplyBlock(space.ReadOnly(from), to);
    EXPECT_EQ(context.MaxCount(source.reads - before) == 0, cached);
    space.WithLocal(to, [&](auto block) {
      for (std::size_t i = 0; i < space.LocalRows(); ++i) {
        for (std::size_t j = 0; j < columns; ++j) {
          EXPECT_LT(std::abs(block.At({i, j}) -
                             output.At({space.LocalBegin() + i, j})),
                    3e-14);
        }
      }
    });
  };
  if constexpr (kModes == 14) {
    auto dense = canonical, paged = streamed;
    dense.electrons = paged.electrons = 5;
    options.spectators = 2;
    options.cached_link_bytes = 512UZ * 1024;
    RealOp op(paged, kWidths, real, options, allocator, kMemory, &context);
    EXPECT_GT(op.CachedLinkBytes(), 0U);
    check_action(op, dense, sector, true, 3);
    const auto constrained_memory =
        context.Rank() == 0 ? 192UZ * 1024 : kMemory;
    RealOp constrained(dense, kWidths, real, options, allocator,
                       constrained_memory, &context);
    check_action(constrained, dense, sector, true, 3);
    options.spectators = std::numeric_limits<std::size_t>::max();
    RealOp wide(paged, kWidths, real, options, allocator, kMemory, &context);
    check_action(wide, dense, sector, true, 3);

    auto complex_one = one;
    complex_one[1] = C(0., .125);
    complex_one[kModes] = C(0., -.125);
    dense.one_body = {complex_one, {kModes, kModes}};
    options.spectators = 2;
    options.cached_link_bytes = 1024UZ * 1024;
    CISTPOperator<C> complex_op(dense, kWidths, options, allocator, kMemory,
                                &context);
    EXPECT_GT(complex_op.CachedLinkBytes(), 0U);
    check_action(complex_op, dense, CISTPSectorSelection{}, true, 3);

    using Abelian = DoublePointGroupTable<PointGroup::kC2h>;
    constexpr auto irrep = as<std::uint16_t>(Abelian::kBaseOrder);
    std::array<std::uint16_t, kModes> abelian_labels;
    for (auto p = 0UZ; p < kModes; ++p) {
      abelian_labels[p] = p % 2 ? Abelian::Dual(irrep) : irrep;
    }
    auto kramers_one = one;
    const NDArray<C, 2> abelian_h(kramers_one, {kModes, kModes});
    abelian_h.At({0, 2}) = abelian_h.At({3, 1}) = C(0., .125);
    abelian_h.At({2, 0}) = abelian_h.At({1, 3}) = C(0., -.125);
    // Same-label removals span the full sector when the bin is merged.
    // Opposite-label removals omit the configuration with only one label.
    dense.electrons = paged.electrons = 7;
    options.spectators = 4;
    dense.one_body = abelian_h.AsConst();
    const CIAbelianKramersSelection abelian{{abelian_labels, irrep},
                                            {partners, phases, -1}};
    CISTPOperator<C, Abelian> grouped(dense, kWidths, abelian, options,
                                      allocator, kMemory, &context);
    check_action(grouped, dense, abelian.sector, true, 3);
    paged.one_body = dense.one_body;
    CISTPOperator<C, Abelian> grouped_rows(paged, kWidths, abelian, options,
                                           allocator, kMemory, &context);
    check_action(grouped_rows, dense, abelian.sector, true, 3);

    // Equal imaginary mixing on the two rows preserves the unitary group
    // while breaking the antiunitary symmetry.
    auto broken_one = one;
    const NDArray<C, 2> broken_h(broken_one, {kModes, kModes});
    broken_h.At({0, 2}) = broken_h.At({1, 3}) = C(0., .125);
    broken_h.At({2, 0}) = broken_h.At({3, 1}) = C(0., -.125);
    dense.one_body = paged.one_body = broken_h.AsConst();
    EXPECT_THROW(
        RealOp(dense, kWidths, real, options, allocator, kMemory, &context),
        ArrayError);
    ComplexOp odd(paged, kWidths, sector, options, allocator, kMemory,
                  &context);
    EXPECT_GT(odd.CachedLinkBytes(), 0U);
    check_action(odd, dense, sector, true, 3);

    dense.electrons = paged.electrons = 6;
    const CIDoubleGroupSelection even{labels, Group::kIdentity, 0};
    ComplexOp even_complex(paged, kWidths, even, options, allocator, kMemory,
                           &context);
    EXPECT_GT(even_complex.CachedLinkBytes(), 0U);
    check_action(even_complex, dense, even, true, 3);
    dense.one_body = paged.one_body = canonical.one_body;
    const CIDoubleGroupKramersSelection even_real{even, real.active};
    RealOp folded(paged, kWidths, even_real, options, allocator, kMemory,
                  &context);
    EXPECT_GT(folded.CachedLinkBytes(), 0U);
    check_action(folded, dense, even, true, 3);
    // Leave room for the page offsets as well as the compact weighted links.
    options.spectators = 32;
    options.cached_link_bytes = 96UZ * 1024;
    RealOp limited(dense, kWidths, even_real, options, allocator, kMemory,
                   &context);
    EXPECT_GT(limited.CachedLinkBytes(), 0U);
    check_action(limited, dense, even, true, 3);
    return;
  }
  {
    RealOp full(streamed, kWidths, real, options, allocator, kMemory, &context);
    options.cached_link_bytes =
        context.MaxCount(full.CachedLinkBytes()) + 13000;
  }
  {
    RealOp op(streamed, kWidths, real, options, allocator, kMemory, &context);
    check_action(op, canonical, sector, true);
  }
  {
    auto dense = canonical, paged = streamed;
    dense.electrons = paged.electrons = 5;
    auto limited = options;
    limited.cached_link_bytes = 13000;
    limited.roots = 1;
    RealOp op(paged, kWidths, real, limited, allocator, kMemory, &context);
    EXPECT_EQ(op.CachedLinkBytes(), 0U);
    check_action(op, dense, sector, true);
    if (context.Size() > context.NodeSize()) {
      limited.roots = 7;
      RealOp wide(paged, kWidths, real, limited, allocator, kMemory, &context);
      EXPECT_EQ(wide.CachedLinkBytes(), 0U);
      check_action(wide, dense, sector, true);
    }
  }
  {
    constexpr auto changed = PairIndex(2, 1, PairKind::kAntisymmetric);
    pair.At({changed, changed}) += 0x1p-48;
    source.diagonal[changed] = pair.At({changed, changed});
    RealOp op(streamed, kWidths, real, options, allocator, kMemory, &context);
    check_action(op, canonical, sector, false);
  }
  std::array<C, kPairs> complex_amplitudes;
  for (std::size_t r = 0; r < kPairs; ++r) {
    const auto [q, p] = PairCoordinates(r, kModes, PairKind::kAntisymmetric);
    const auto phase = (p / 2 + q / 2) % 2 ? C(0., 1.) : C(1., 0.);
    complex_amplitudes[r] = phase * amplitudes[r];
  }
  for (std::size_t i = 0; i < kPairs; ++i) {
    for (std::size_t j = 0; j < kPairs; ++j) {
      pair.At({i, j}) =
          complex_amplitudes[i] * std::conj(complex_amplitudes[j]);
    }
    source.diagonal[i] = pair.At({i, i});
  }
  options.cached_link_bytes += 13000;
  {
    ComplexOp complex_op(streamed, kWidths, sector, options, allocator, kMemory,
                         &context);
    check_action(complex_op, canonical, sector, true);
  }
  if (context.Size() > context.NodeSize()) {
    auto dense = canonical;
    dense.electrons = 5;
    auto limited = options;
    limited.cached_link_bytes = 0;
    limited.roots = 1;
    {
      ComplexOp paged(dense, kWidths, sector, limited, allocator, kMemory,
                      &context);
      EXPECT_EQ(paged.CachedLinkBytes(), 0U);
      check_action(paged, dense, sector, true);
    }

    // A single hole in the sole odd-parity doublet gives one coefficient
    // row. More than 64 trial entries select the dense path on empty owners.
    FillInto(pair, C{});
    dense.electrons = kModes - 1;
    auto single_labels = labels;
    single_labels.back() = Group::kBaseOrder + 1;
    const CIDoubleGroupSelection single{single_labels, single_labels.back(), 1};
    limited.roots = 8;
    ComplexOp single_row(dense, kWidths, single, limited, allocator, kMemory,
                         &context);
    context.Require(single_row.Dimension() == 1);
    check_action(single_row, dense, single, true, 65);
  }
}

static void CheckQuaternionKramers(ExecutionContext& context) {
  EXPECT_NO_THROW(CheckKramersRealFCI<PointGroup::kD2>(context));
  EXPECT_NO_THROW(CheckKramersRealFCI<PointGroup::kC2v>(context));
  EXPECT_NO_THROW(CheckKramersRealFCI<PointGroup::kD2h>(context));
  EXPECT_NO_THROW(CheckOddPairRowsWithTightCache(context));
  if (context.Size() > 1) {
    EXPECT_NO_THROW(CheckOddPairRowsWithTightCache<14>(context));
  }
}

template <class Group>
static void CheckAbelianRealSector(ExecutionContext& context,
                                   CIHamiltonianView<FCIComplex> input,
                                   const CIAbelianKramersSelection& selection) {
  SCOPED_TRACE(selection.sector.total_irrep);
  SCOPED_TRACE(input.electrons);
  using T = FCIComplex;
  using RealOp = CISTPOperator<double, Group, CIHamiltonianView<T>>;
  using Word = CIDeterminantSpace::Word;
  constexpr std::array<std::size_t, 2> widths{3, 3};
  constexpr auto bytes = 2UZ * 1024 * 1024;
  const auto allocator = SystemAllocator();
  CISTPOptions options{.spectators = 2, .pair_rows = 2, .roots = 3};
  CISTPOperator<T, Group> reference(input, widths, selection.sector, options,
                                    allocator, bytes);
  RealOp local(input, widths, selection, options, allocator, bytes);
  options.cached_link_bytes = 128UZ * 1024;
  RealOp distributed(input, widths, selection, options, allocator, bytes,
                     &context);
  const auto n = reference.Dimension();
  context.Require(n && n <= kMaxSector && local.Dimension() == n &&
                      distributed.Dimension() == n,
                  ArrayErrorCode::kLayout);
  EXPECT_GT(distributed.CachedLinkBytes(), 0U);
  std::array<Word, kMaxSector> occupations{};
  std::array<T, kMaxSector * kMaxSector> u_memory{}, hu_memory{};
  const auto u = ArrayColumnMatrix(std::span(u_memory).first(n * n), n, n);
  const auto hu = ArrayColumnMatrix(std::span(hu_memory).first(n * n), n, n);
  std::array<double, kMaxSector * kMaxSector> basis_memory{}, sigma_memory{};
  const auto basis =
      ArrayColumnMatrix(std::span(basis_memory).first(n * n), n, n);
  const auto sigma =
      ArrayColumnMatrix(std::span(sigma_memory).first(n * n), n, n);
  for (std::size_t i = 0; i < n; ++i) {
    reference.UnrankInto(i, std::span(occupations).subspan(i, 1));
    basis.At({i, i}) = 1.;
  }
  constexpr std::array<T, 4> turn{T(1), T(0, 1), T(-1), T(0, -1)};
  for (std::size_t i = 0; i < n; ++i) {
    std::array<Word, 1> first{}, second{};
    const auto weights = local.BasisComponentsInto(i, first, second);
    const std::array raw{first[0], second[0]};
    EXPECT_NEAR(std::norm(weights[0]) + std::norm(weights[1]), 1., 1e-15);
    for (std::size_t k = 0; k < raw.size(); ++k) {
      if (weights[k] == T{}) {
        continue;
      }
      const auto where = std::ranges::find(occupations, raw[k]);
      ASSERT_NE(where, occupations.end());
      const auto p = as<std::size_t>(where - occupations.begin());
      u.At({p, i}) = weights[k];
      T phase = -1.;  // The fixture's occupied frozen pair.
      Word partner = 0;
      for (std::size_t mode = 0; mode < kSpinors; ++mode) {
        if (raw[k] & (Word{1} << mode)) {
          const auto q = selection.active.Destinations()[mode];
          phase *= turn[selection.active.Phases()[mode]];
          if (std::popcount(partner >> q) % 2) {
            phase = -phase;
          }
          partner |= Word{1} << q;
        }
      }
      const auto mate = partner == raw[k] ? k : 1 - k;
      EXPECT_EQ(partner, raw[mate]);
      EXPECT_NEAR(std::abs(weights[mate] - phase * std::conj(weights[k])), 0.,
                  1e-15);
    }
  }
  reference.ApplyBlock(u.AsConst(), hu);
  local.ApplyBlock(basis.AsConst(), sigma);
  CheckProductProjection<RealOp>(input, widths, selection, basis.AsConst(),
                                 sigma);
  std::array<double, kMaxSector> diagonal{};
  local.DiagonalInto({std::span(diagonal).first(n), {n}});
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = 0; i < n; ++i) {
      T overlap{}, value{};
      for (std::size_t p = 0; p < n; ++p) {
        overlap += std::conj(u.At({p, i})) * u.At({p, j});
        value += std::conj(u.At({p, i})) * hu.At({p, j});
      }
      EXPECT_NEAR(std::abs(overlap - T(i == j)), 0., 1e-15);
      EXPECT_NEAR(std::abs(value - sigma.At({i, j})), 0., 2e-14);
      if (i == j) {
        EXPECT_NEAR(diagonal[i], value.real(), 2e-14);
      }
    }
  }

  const auto& space = distributed.DistributedSpace();
  auto x_bank = space.MakeBank(n, allocator),
       y_bank = space.MakeBank(n, allocator);
  const auto x = space.Bind(x_bank), y = space.Bind(y_bank);
  space.WithLocal(x, [&](auto tile) {
    FillInto(tile, 0.);
    for (std::size_t i = 0; i < space.LocalRows(); ++i) {
      tile.At({i, space.LocalBegin() + i}) = 1.;
    }
  });
  space.WithLocal(space.ReadOnly(x), [&](auto tile) {
    ApplySparseFixtureBlock(distributed, tile, y, allocator);
  });
  space.WithLocal(y, [&](auto tile) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t i = 0; i < space.LocalRows(); ++i) {
        EXPECT_NEAR(tile.At({i, j}), sigma.At({space.LocalBegin() + i, j}),
                    2e-14);
      }
    }
  });
  // State and transition densities need both conjugate channels and complex
  // weights, including when the state reuses one removal panel.
  constexpr auto m = kSpinors;
  const NDArraySpace<T> raw_space(n);
  const auto bra = raw_space.Column(u.AsConst(), 0);
  const auto ket = raw_space.Column(u.AsConst(), n - 1);
  const auto xb = space.ReadOnly(space.Column(x, 0));
  const auto xk = space.ReadOnly(space.Column(x, n - 1));
  std::array<T, m * m> rdm1{}, expected1{};
  std::array<T, m * m * m * m> rdm2{}, expected2{};
  const auto root = context.Rank() == 0;
  for (const bool state : {false, true}) {
    const auto right = state ? xb : xk;
    distributed.RDM1Into(xb, right,
                         root ? NDArray<T, 2>(rdm1, {m, m}) : NDArray<T, 2>{});
    distributed.RDM2Into(
        xb, right, root ? NDArray<T, 4>(rdm2, {m, m, m, m}) : NDArray<T, 4>{});
    if (root) {
      const auto raw_right = state ? bra : ket;
      reference.RDM1Into(bra, raw_right, {expected1, {m, m}});
      reference.RDM2Into(bra, raw_right, {expected2, {m, m, m, m}});
      for (std::size_t i = 0; i < rdm1.size(); ++i) {
        EXPECT_NEAR(std::abs(rdm1[i] - expected1[i]), 0., 2e-14);
      }
      for (std::size_t i = 0; i < rdm2.size(); ++i) {
        EXPECT_NEAR(std::abs(rdm2[i] - expected2[i]), 0., 2e-14);
      }
    }
  }

  EigenSolverOptions controls;
  controls.nroots = n;
  controls.restart_keep = n;
  controls.tolerance = {1e-11, 0.};
  const auto plan = EigenWorkspace(space, controls);
  auto scratch = plan.Allocate(allocator);
  context.Require(bool(scratch), ArrayErrorCode::kWorkspace);
  SolverWorkspace workspace(plan, space, scratch.Value().Span());
  workspace.PrepareVectorBank(
      allocator, space.BankRequirements(plan.Vectors()).metadata_bytes);
  std::array<EigenRootReport, kMaxSector> records{};
  std::array<double, kMaxSector> eigenvalues{}, expected{};
  std::array<T, kMaxSector * kMaxSector> raw_basis{}, raw_h{};
  const auto raw = ArrayColumnMatrix(std::span(raw_basis).first(n * n), n, n);
  const auto h = ArrayColumnMatrix(std::span(raw_h).first(n * n), n, n);
  for (std::size_t i = 0; i < n; ++i) {
    raw.At({i, i}) = 1.;
  }
  reference.ApplyBlock(raw.AsConst(), h);
  FCIDenseSpectrum(h.AsConst(), std::span(expected).first(n), context);
  const auto report =
      distributed.SolveInto(space.ReadOnly(x), std::span(eigenvalues).first(n),
                            y, std::span(records).first(n), controls, workspace,
                            std::span(diagonal).first(space.LocalRows()));
  EXPECT_EQ(report.converged_roots, n);
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_TRUE(records[i].verified);
    EXPECT_NEAR(eigenvalues[i], expected[i], 1e-11);
  }
}

template <PointGroup point_group>
static void CheckAbelianKramersPartners(ExecutionContext& context) {
  using Group = DoublePointGroupTable<point_group>;
  using T = FCIComplex;
  using Op = CISTPOperator<T, Group>;
  using Word = CIDeterminantSpace::Word;
  static_assert(LocalCIBinding<
                T, SpinorFCI,
                SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>>);
  constexpr auto g = as<std::uint16_t>(Group::kBaseOrder);
  constexpr auto dual = Group::Dual(g);
  constexpr std::array labels{g, g, dual, g, dual, dual};
  constexpr std::array<std::size_t, kSpinors> permutation{4, 5, 3, 2, 0, 1};
  constexpr std::array<std::uint8_t, kSpinors> phases{1, 0, 2, 0, 3, 2};
  constexpr std::array<T, 4> unit{T(1), T(0, 1), T(-1), T(0, -1)};
  constexpr std::array<std::size_t, 2> widths{3, 3},
      core{kSpinors, kSpinors + 1}, core_permutation{1, 0};
  constexpr std::array<std::uint8_t, 2> core_phases{1, 3};
  constexpr std::array core_labels{g, dual};
  constexpr CISTPOptions options{
      .spectators = 3, .pair_rows = 3, .roots = kMaxSector};
  constexpr auto bytes = 2UZ * 1024 * 1024;
  const auto allocator = SystemAllocator();
  const std::array<std::size_t, kSpinors> columns{0, 1, 2, 3, 4, 5};
  std::array<T, kSpinors * kSpinors> h_memory{};
  std::array<T, kSpinors * kSpinors * kSpinors * kSpinors> v_memory{};
  const NDArray<T, 2> h(h_memory, {kSpinors, kSpinors});
  const NDArray<T, 4> v(v_memory, {kSpinors, kSpinors, kSpinors, kSpinors});
  for (std::size_t p = 0; p < kSpinors; ++p) {
    const auto a = std::min(p, permutation[p]);
    h.At({p, p}) = .25 * as<double>(a) - 1.;
    for (std::size_t q = 0; q < kSpinors; ++q) {
      v.At({p, p, q, q}) =
          .0625 * as<double>((1 + a + std::min(q, permutation[q])));
    }
  }
  h.At({0, 1}) = T(.125, .0625);
  h.At({1, 0}) = std::conj(h.At({0, 1}));
  h.At({4, 5}) = unit[1] * h.At({1, 0});
  h.At({5, 4}) = std::conj(h.At({4, 5}));
  v.At({0, 1, 3, 3}) = v.At({3, 3, 0, 1}) = T(.03125, -.0625);
  v.At({1, 0, 3, 3}) = v.At({3, 3, 1, 0}) = std::conj(v.At({0, 1, 3, 3}));
  v.At({4, 5, 2, 2}) = v.At({2, 2, 4, 5}) = unit[1] * v.At({1, 0, 3, 3});
  v.At({5, 4, 2, 2}) = v.At({2, 2, 5, 4}) = std::conj(v.At({4, 5, 2, 2}));
  v.At({0, 3, 2, 4}) = v.At({2, 4, 0, 3}) = T(.0625, .03125);
  v.At({3, 0, 4, 2}) = v.At({4, 2, 3, 0}) = std::conj(v.At({0, 3, 2, 4}));
  CIHamiltonianView<T> input{
      {{BasisDigest{1}, AoRepresentation::kSpinor, kSpinors + 2},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns,
       0,
       core,
       CIProjection::kNativeSpinor,
       BasisDigest{4}},
      h.AsConst(),
      v.AsConst(),
      3,
      .25,
      CIOrbitalLayout::kSpinOrbital};
  const CIAbelianKramersSelection selection{
      {labels, g, core_labels},
      {permutation, phases, -1},
      {core_permutation, core_phases, -1}};
  auto mate_selection = selection;
  mate_selection.sector.total_irrep = dual;
  Op source(input, widths, selection, options, allocator, bytes);
  Op target(input, widths, mate_selection, options, allocator, bytes);
  EXPECT_EQ(source.TimeReversedActiveIrrep(), dual);
  const auto n = source.Dimension();
  context.Require(n && n <= kMaxSector && target.Dimension() == n,
                  ArrayErrorCode::kLayout);
  std::array<std::size_t, kMaxSector> mapped{};
  std::array<T, kMaxSector> expected{}, storage{}, mapped_storage{},
      roundtrip{};
  NDArray<T, 1> x(std::span(storage).first(n), {n});
  NDArray<T, 1> y(std::span(mapped_storage).first(n), {n});
  NDArray<T, 1> z(std::span(roundtrip).first(n), {n});
  for (std::size_t i = 0; i < n; ++i) {
    x.At({i}) = T(1. + as<double>(i), .25 * as<double>(i));
    std::array<Word, 1> bits{}, other{};
    source.UnrankInto(i, bits);
    Word destination = 0;
    T factor = -1.;  // Fully occupied frozen pair with phases i and -i.
    for (std::size_t p = 0; p < kSpinors; ++p) {
      if (bits[0] & (Word{1} << p)) {
        const auto q = permutation[p];
        factor *= unit[phases[p]];
        if (std::popcount(destination >> q) % 2) {
          factor = -factor;
        }
        destination |= Word{1} << q;
      }
    }
    for (std::size_t j = 0; j < n; ++j) {
      target.UnrankInto(j, other);
      if (other[0] == destination) {
        mapped[i] = j;
        expected[j] = factor * std::conj(x.At({i}));
        break;
      }
    }
    EXPECT_EQ(other[0], destination);
  }
  source.TimeReverseInto(x.AsConst(), target, y);
  target.TimeReverseInto(y.AsConst(), source, z);
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_EQ(y.At({i}), expected[i]);
    EXPECT_EQ(z.At({i}), -x.At({i}));
  }
  EXPECT_THROW(source.TimeReverseInto(x.AsConst(), source, y), ArrayError);
  EXPECT_THROW(source.TimeReverseInto(x.AsConst(), target, x), ArrayError);

  Op distributed(input, widths, selection, options, allocator, bytes, &context);
  Op mate(input, widths, mate_selection.sector, options, allocator, bytes,
          &context);
  const auto& a = distributed.DistributedSpace();
  const auto& b = mate.DistributedSpace();
  {
    context.Require(a.LocalRows() == b.LocalRows());
    auto shared = AllocateSolverBuffer<T>(allocator, a.StorageElements(1));
    auto aliased_source = a.BorrowBank(shared.Span(), 1, allocator, bytes);
    auto aliased_output = b.BorrowBank(shared.Span(), 1, allocator, bytes);
    EXPECT_THROW(distributed.TimeReverseInto(
                     a.ReadOnly(a.Column(a.Bind(aliased_source), 0)), mate,
                     b.Column(b.Bind(aliased_output), 0)),
                 ArrayError);
  }
  auto input_bank = a.MakeBank(2, allocator),
       output_bank = b.MakeBank(2, allocator);
  const auto left = a.Bind(input_bank), right = b.Bind(output_bank);
  const auto first = a.Column(left, 0), sigma = a.Column(left, 1),
             transformed = b.Column(right, 0), applied = b.Column(right, 1);
  a.WithLocal(first, [&](auto owned) {
    for (std::size_t i = 0; i < owned.Size(); ++i) {
      owned.At({i}) = x.At({a.LocalBegin() + i});
    }
  });
  distributed.TimeReverseInto(a.ReadOnly(first), mate, transformed);
  b.WithLocal(transformed, [&](auto owned) {
    for (std::size_t i = 0; i < owned.Size(); ++i) {
      EXPECT_EQ(owned.At({i}), expected[b.LocalBegin() + i]);
    }
  });
  std::size_t remote = 0;
  for (std::size_t i = 0; i < a.LocalRows(); ++i) {
    const auto row = mapped[a.LocalBegin() + i];
    remote += row < b.LocalBegin() || row >= b.LocalBegin() + b.LocalRows();
  }
  if (context.Size() == 2) {
    EXPECT_GT(remote, 0U);
  }
  distributed(a.ReadOnly(first), sigma);
  mate(b.ReadOnly(transformed), applied);
  distributed.TimeReverseInto(a.ReadOnly(sigma), mate, transformed);
  b.Axpy(T(-1), transformed, applied);
  EXPECT_LT(b.Norm(b.ReadOnly(applied)), 1e-12);

  input.electrons = 2;
  auto even = selection;
  even.sector.total_irrep = Group::kIdentity;
  EXPECT_THROW(Op(input, widths, even, options, allocator, bytes, &context),
               ArrayError);
  CheckAbelianRealSector<Group>(context, input, even);
  even.sector.total_irrep = point_group == PointGroup::kC2h ? 3 : 1;
  CheckAbelianRealSector<Group>(context, input, even);
  auto mixed_parity = labels;
  if constexpr (point_group == PointGroup::kC2h) {
    mixed_parity[2] = dual + 2;
    mixed_parity[3] = g + 2;
    even.sector.active_labels = mixed_parity;
  }
  even.sector.total_irrep = Group::kIdentity;
  input.electrons = 4;
  CheckAbelianRealSector<Group>(context, input, even);
  even.sector.total_irrep = point_group == PointGroup::kC2h ? 2 : 1;
  CheckAbelianRealSector<Group>(context, input, even);
  even.sector.total_irrep = Group::kIdentity;
  input.electrons = 3;
  if (context.Rank() == context.Size() - 1) {
    h.At({4, 4}) += .125;
  }
  EXPECT_THROW(
      Op(input, widths, selection, options, allocator, bytes, &context),
      ArrayError);
  input.electrons = 2;
  using RealOp = CISTPOperator<double, Group, CIHamiltonianView<T>>;
  EXPECT_THROW(RealOp(input, widths, even, options, allocator, bytes, &context),
               ArrayError);
}

static void CheckAbelianKramers(ExecutionContext& context) {
  EXPECT_NO_THROW(CheckAbelianKramersPartners<PointGroup::kC2>(context));
  EXPECT_NO_THROW(CheckAbelianKramersPartners<PointGroup::kCs>(context));
  EXPECT_NO_THROW(CheckAbelianKramersPartners<PointGroup::kC2h>(context));
}

static void CheckCanonicalPairCharges() {
  using Group = DoublePointGroupTable<PointGroup::kC2>;
  const std::array<std::uint16_t, 4> labels{2, 3, 0, 2};
  std::array<std::uint16_t, 6> packed{};
  const auto counts = CICanonicalPairChargesInto<Group>(labels, packed);
  // Generator characters in irrep order are 1, -1, i, -i.
  EXPECT_EQ(packed, (std::array<std::uint16_t, 6>{0, 2, 3, 1, 0, 2}));
  EXPECT_EQ(counts, (std::array<std::size_t, 5>{0, 2, 1, 2, 1}));

  auto invalid = labels;
  invalid.back() = Group::kIrrepCount;
  const auto saved = packed;
  EXPECT_THROW(CICanonicalPairChargesInto<Group>(invalid, packed), ArrayError);
  EXPECT_EQ(packed, saved);
}

TEST(FCISolver, DoubleGroups) {
  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_FCI_STP_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 256UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  CheckCanonicalPairCharges();
  CheckPartnerAcrossWords();
  CheckQuaternionRows(context);
  CheckQuaternionKramers(context);
  CheckAbelianKramers(context);
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc
