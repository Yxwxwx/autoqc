#include "ci/binsim.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "ci/fcisolver.hpp"
#include "ci/integrals.hpp"
#include "ci/sigma.hpp"
#include "ci/space.hpp"
#include "ci/spatial_space.hpp"
#include "ci/stp_sigma.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/point_group.hpp"
#include "wavefunction.hpp"

namespace autoqc {

using BinSimC1 = PointGroupTable<PointGroup::kC1>;
using BinSimD2h = PointGroupTable<PointGroup::kD2h>;

template <class T>
concept HasBinSim =
    requires(FCISolver<CISpatialHamiltonianView<T>, SpatialFCI,
                       SymmetrySpec<BinSimC1, FixedSz>>& solver) {
      solver.PrepareBinSim(CISpatialSectorSelection{});
    };
static_assert(HasBinSim<double> && !HasBinSim<std::complex<double>>);

template <class Op>
concept BorrowsTemporary = requires(Op&& op) { std::move(op).Diagonal(); } ||
                           requires(Op&& op) { std::move(op).Identity(); };
static_assert(!BorrowsTemporary<CIBinSimOperator<BinSimC1>>);

struct BinSimInput {
  static constexpr auto kOrbitals = 5UZ;
  std::array<double, kOrbitals * kOrbitals> h{};
  std::array<double, kOrbitals * kOrbitals * kOrbitals * kOrbitals> eri{};
  std::array<std::size_t, kOrbitals> columns{2, 0, 4, 1, 3};
  std::array<std::size_t, 1> core{5};
  std::array<std::uint16_t, 2 * kOrbitals> labels{0, 1, 3, 4, 1, 0, 1, 3, 4, 1};
  std::array<std::uint16_t, 2> frozen{6, 6};

  // Unordered pairs, then an unordered pair of those pairs. The seed is
  // independent of the transition tables and of the target charge.
  void Fill(bool symmetric) {
    const auto key = [](auto i, auto j) {
      return std::min(i, j) * kOrbitals + std::max(i, j);
    };
    const NDArray<double, 4> g(eri,
                               {kOrbitals, kOrbitals, kOrbitals, kOrbitals});
    for (auto p = 0UZ; p < kOrbitals; ++p) {
      for (auto q = 0UZ; q < kOrbitals; ++q) {
        const auto u = key(p, q);
        h[p * kOrbitals + q] = (!symmetric || labels[p] == labels[q])
                                   ? CISTPSeedElement(951 + u, 131)
                                   : 0.;
        for (auto r = 0UZ; r < kOrbitals; ++r) {
          for (auto s = 0UZ; s < kOrbitals; ++s) {
            const auto v = key(r, s);
            const auto ok = BinSimD2h::Multiply(labels[p], labels[q]) ==
                            BinSimD2h::Multiply(labels[r], labels[s]);
            g.At({p, q, r, s}) =
                (!symmetric || ok) ? .13 * CISTPSeedElement(71 + std::min(u, v),
                                                            19 + std::max(u, v))
                                   : 0.;
          }
        }
      }
    }
  }
  CIHamiltonianView<double> Input(std::size_t electrons,
                                  std::uint64_t revision = 1) const {
    return {{{BasisDigest{21}, AoRepresentation::kSpherical, kOrbitals + 1},
             {BasisDigest{22}, revision},
             {BasisDigest{23}, revision},
             columns,
             0,
             core},
            {h, {kOrbitals, kOrbitals}},
            {eri, {kOrbitals, kOrbitals, kOrbitals, kOrbitals}},
            electrons,
            .391,
            CIOrbitalLayout::kInterleavedSpatial};
  }
};

template <class G>
static void CheckBinSimSector(CILocalBackend& backend, std::size_t na,
                              std::size_t nb, std::uint16_t target = 0) {
  constexpr auto k = BinSimInput::kOrbitals;
  constexpr auto symmetric = G::kIrrepCount > 1;
  constexpr auto max_d = 100UZ, max_total = 252UZ;
  BinSimInput data;
  data.Fill(symmetric);
  const auto h = data.Input(na + nb);
  const auto hs = CISpatialHamiltonianView<double>::Restricted(h);
  const auto solver =
      Method<decltype(hs), SpatialFCI, SymmetrySpec<G, FixedSz>>::Bind(hs,
                                                                       backend);
  CISpatialSectorSelection sector{na, {}};
  if constexpr (symmetric) {
    sector.symmetry = {data.labels, target, data.frozen};
  }
  auto op =
      solver.PrepareBinSim(sector, {.threads = 2, .window = 3, .roots = 2});
  auto stp =
      solver.PrepareSTP(sector, {.spectators = 3, .pair_rows = 3, .roots = 2});
  auto selected = solver.Prepare(sector, {.roots = 2, .threads = 2});
  EXPECT_EQ(selected.Action(), CIAction::kBinSim);
  const auto n = op.Dimension();
  ASSERT_EQ(n, stp.Dimension());
  ASSERT_EQ(op.ActiveIrrep(), target);
  ASSERT_LE(n, max_d);
  const CIDeterminantSpace::Word mask = (1U << k) - 1;
  using Word = CIDeterminantSpace::Word;
  std::array<Word, max_d> strings{};
  std::array<std::size_t, max_d> index{};
  std::array<double, max_d> sign{}, diagonal{};
  CIDeterminantOperator classic(h, backend.molecule.GetAllocator(),
                                backend.AvailableBytes());
  const auto d = classic.Space().Dimension();
  ASSERT_LE(d, max_total);
  std::array<double, max_total * max_d> p_data{}, hp_data{};
  const NDArray<double, 2> p(p_data, {d, n}), hp(hp_data, {d, n});
  std::array<double, max_d * max_d> delta{}, matrix{};
  const NDArray<double, 2> eye(delta, {n, n}), result(matrix, {n, n});
  for (auto i = 0UZ; i < n; ++i) {
    auto& state = strings[i];
    stp.UnrankInto(i, std::span(&state, 1));
    // In the interleaved basis beta_l precedes every alpha_j with j>l.
    Word interleaved = 0;
    unsigned crossings = 0;
    for (auto j = 0UZ; j < k; ++j) {
      if ((state >> j) & 1U) {
        interleaved |= Word{1} << (2 * j);
        crossings += std::popcount((state >> k) & ((Word{1} << j) - 1));
      }
      if ((state >> (k + j)) & 1U) {
        interleaved |= Word{2} << (2 * j);
      }
    }
    index[i] = classic.Space().Rank(std::span(&interleaved, 1));
    sign[i] = crossings % 2 ? -1. : 1.;
    p.At({index[i], i}) = sign[i];
    eye.At({i, i}) = 1.;
  }
  classic.ApplyBlock(p.AsConst(), hp);
  std::array<double, max_d * max_d> resolved{};
  NDArray<double, 2> automatic(resolved, {n, n});
  selected.ApplyBlock(eye.AsConst(), automatic);
  op.ApplyBlock(eye.AsConst(), result);
  op.DiagonalInto({diagonal, {n}});
  std::array<double, 4> worst{}, strength{};
  double frobenius = 0, reference_norm = 0;
  bool same_pair = false, cross_charge = false;
  for (auto i = 0UZ; i < n; ++i) {
    EXPECT_NEAR(diagonal[i], result.At({i, i}), 1e-12);
    for (auto j = 0UZ; j < n; ++j) {
      const auto different = strings[i] ^ strings[j];
      const auto a = different & mask, b = different >> k;
      const auto ref = sign[i] * hp.At({index[i], j});
      const auto value = result.At({i, j});
      EXPECT_NEAR(automatic.At({i, j}), ref, 1e-12);
      EXPECT_NEAR(value, result.At({j, i}), 1e-12);
      frobenius += (value - ref) * (value - ref);
      reference_norm += ref * ref;
      // Each matrix element belongs to exactly one of the four terms,
      // distinguished by the Hamming distances of the individual strings.
      const auto da = std::popcount(a), db = std::popcount(b);
      if (da + db > 4) {
        EXPECT_EQ(value, 0.);
        EXPECT_EQ(ref, 0.);
        continue;
      }
      const auto term = i == j ? 0 : da + db == 2 ? 1 : !a || !b ? 2 : 3;
      worst[term] = std::max(worst[term], std::abs(value - ref));
      strength[term] = std::max(strength[term], std::abs(ref));
      if (term == 3 && std::abs(ref) > 1e-8) {
        same_pair |= a == b;
        const auto left = std::countr_zero(a);
        const auto right = std::bit_width(a) - 1;
        cross_charge |= data.labels[left] != data.labels[right];
      }
    }
  }
  for (auto err : worst) {
    EXPECT_LE(err, 1e-12);
  }
  EXPECT_LE(std::sqrt(frobenius) / std::max(1., std::sqrt(reference_norm)),
            1e-12);
  if (na == 3 && nb == 2) {
    msg::println(
        "BinSim classic projection D={} irrep={} max |ΔH| "
        "diag={:.3e} x2={:.3e} x4={:.3e} mixed={:.3e}",
        n, target, worst[0], worst[1], worst[2], worst[3]);
    if constexpr (!symmetric) {
      for (auto v : strength) {
        EXPECT_GT(v, 1e-6);
      }
    }
    EXPECT_TRUE(same_pair);
    if constexpr (symmetric) {
      EXPECT_TRUE(cross_charge);
    }
  }
  std::array<double, 7 * max_d> input{}, output{};
  std::array<double, 3 * max_d> reference{};
  const NDArray<double, 2> x(input, {n, 3}, {-7, 2}, n ? (n - 1) * 7 : 0);
  const NDArray<double, 2> y(output, {n, 3}, {7, -2}, 4);
  const NDArray<double, 2> ref(reference, {n, 3});
  double norm = 0;
  for (auto i = 0UZ; i < n; ++i) {
    for (auto j = 0UZ; j < 3; ++j) {
      auto& z = x.At({i, j});
      z = CISTPSeedElement(i + 499, j + 7);
      norm += z * z;
    }
  }
  if (n) {
    for (auto& v : input) {
      v /= std::sqrt(norm);
    }
  }
  const auto copy = input;
  stp.ApplyBlock(x.AsConst(), ref);
  const auto live = backend.molecule.ResourceOwner()->LiveBytes();
  for (int run = 0; run < 2; ++run) {
    output.fill(std::numeric_limits<double>::quiet_NaN());
    op.ApplyBlock(x.AsConst(), y);
    double err = 0, scale = 0;
    for (auto i = 0UZ; i < n; ++i) {
      for (auto j = 0UZ; j < 3; ++j) {
        const double diff = y.At({i, j}) - ref.At({i, j});
        EXPECT_LE(std::abs(diff), 1e-12);
        err += diff * diff;
        scale += ref.At({i, j}) * ref.At({i, j});
      }
    }
    EXPECT_LE(std::sqrt(err) / std::max(1., std::sqrt(scale)), 1e-12);
    EXPECT_EQ(copy, input);
  }
  if (n) {
    op({input, {n}, {-7}, 7 * (n - 1)}, {output, {n}, {7}});
    for (auto i = 0UZ; i < n; ++i) {
      EXPECT_NEAR(output[7 * i], ref.At({i, 0}), 1e-12);
    }
    EXPECT_THROW(op.ApplyBlock(x.AsConst(), x), ArrayError);
    EXPECT_THROW(op.ApplyBlock({input, {n - 1, 3}}, y), ArrayError);
    EXPECT_THROW(op.DiagonalInto({output, {n - 1}}), ArrayError);
    if (n > 1) {
      EXPECT_THROW(op.ApplyBlock(x.AsConst(),
                                 (NDArray<double, 2>(output, {n, 3}, {0, 1}))),
                   ArrayError);
    }
  }
  op.ApplyBlock({{}, {n, 0}}, {{}, {n, 0}});
  EXPECT_EQ(backend.molecule.ResourceOwner()->LiveBytes(), live);
  if (n == 1) {
    const auto root = solver.Solve(op, {}, eye.AsConst());
    ASSERT_EQ(root.report.converged_roots, 1U);
    EXPECT_NEAR(root.Values()[0], diagonal[0], 1e-12);
  }
}

TEST(BinSim, SpatialAction) {
  const auto mol = Mole::Create().Atom("N", 0, 0, 0).Basis("sto-3g").Build();
  CILocalBackend backend{mol};
  BinSimInput data;
  data.Fill(false);
  const auto h = data.Input(4);
  const auto spin =
      Method<decltype(h), SpinCSFFCI,
             SymmetrySpec<BinSimC1, FixedTotalSpin>>::Bind(h, backend);
  EXPECT_EQ(spin.Prepare({0}).Action(), CIAction::kGraph);
  EXPECT_EQ(spin.PrepareSTP({0}).Action(), CIAction::kSTP);
  for (auto [na, nb] : std::array<std::array<std::size_t, 2>, 8>{
           {{3, 2}, {2, 2}, {1, 0}, {0, 2}, {3, 5}, {5, 0}, {5, 5}, {0, 0}}}) {
    CheckBinSimSector<BinSimC1>(backend, na, nb);
  }
  CheckBinSimSector<BinSimD2h>(backend, 3, 2);
  CheckBinSimSector<BinSimD2h>(backend, 3, 2, 1);
  CheckBinSimSector<BinSimD2h>(backend, 0, 3, 4);
  CheckBinSimSector<BinSimD2h>(backend, 0, 0, 1);
}

TEST(BinSim, RefreshAndBudget) {
  using Spatial = CISpatialHamiltonianView<double>;
  using Solver =
      FCISolver<Spatial, SpatialFCI, SymmetrySpec<BinSimC1, FixedSz>>;
  const auto mol = Mole::Create().Atom("C", 0, 0, 0).Basis("sto-3g").Build();
  CILocalBackend backend{mol};
  const auto make = [&] {
    BinSimInput zero;
    return Solver(Spatial::Restricted(zero.Input(4)), backend)
        .PrepareBinSim({2});
  };
  auto op = make();
  EXPECT_EQ(op.Dimension(), 100U);
  EXPECT_EQ(op.SingleEdges(), 60U);
  EXPECT_EQ(op.DoubleEdges(), 30U);
  EXPECT_EQ(op.Identity().columns.front(), 2U);
  std::array<double, 300> input{}, actual{}, expected{};
  for (auto i = 0UZ; i < input.size(); ++i) {
    input[i] = CISTPSeedElement(i, 9);
  }
  const NDArray<const double, 2> x(input, {100, 3});
  const NDArray<double, 2> y(actual, {100, 3}), ref(expected, {100, 3});
  op.ApplyBlock(x, y);
  for (auto i = 0UZ; i < input.size(); ++i) {
    EXPECT_DOUBLE_EQ(actual[i], .391 * input[i]);
  }
  const auto bytes = op.Bytes(), peak = op.PeakBytes();
  BinSimInput data;
  data.Fill(false);
  auto h = Spatial::Restricted(data.Input(4, 2));
  h.core_energy = -.024;
  {
    const auto owner = mol.ResourceOwner();
    const auto reservation =
        owner->ReserveExternalBytes(owner->AvailableBytes());
    ASSERT_EQ(owner->AvailableBytes(), 0U);
    op.Refresh(h, {2});
    op.ApplyBlock(x, y);
  }
  EXPECT_EQ(op.Identity().hamiltonian.revision, 2U);
  EXPECT_EQ(op.Identity().orbitals.revision, 2U);
  const Solver solver(h, backend);
  auto fresh = solver.PrepareBinSim({2});
  fresh.ApplyBlock(x, ref);
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(op.Bytes(), bytes);
  EXPECT_EQ(op.PeakBytes(), peak);
  auto tight = backend;
  tight.memory_limit = bytes - 1;
  auto small = Solver(h, tight).PrepareBinSim({2});
  EXPECT_LT(small.WorkspaceBytes(), op.WorkspaceBytes());
  EXPECT_LE(small.PeakBytes(), tight.memory_limit);
  small.ApplyBlock(x, y);
  for (auto i = 0UZ; i < input.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-12);
  }
  // Six hops per string, ten pair channels and exactly one source/root lane.
  constexpr auto kOneLane = (6 * 10 + 6 + 10) * sizeof(double);
  tight.memory_limit = bytes - op.WorkspaceBytes() + kOneLane;
  auto single = Solver(h, tight).PrepareBinSim({2}, {.threads = 2});
  EXPECT_EQ(single.Threads(), 1);
  EXPECT_EQ(single.WorkspaceBytes(), kOneLane);
  EXPECT_EQ(single.PeakBytes(), tight.memory_limit);
  single.ApplyBlock(x, y);
  for (auto i = 0UZ; i < input.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-12);
  }
  --tight.memory_limit;
  EXPECT_THROW((void)Solver(h, tight).PrepareBinSim({2}), ArrayError);
  EXPECT_THROW((void)Solver(h, tight).Solve(op), ArrayError);
  // WMK retries without optional storage only on a workspace error.
  const auto graph = CISolver(data.Input(4), {mol, 1}, FixedTotalSpin{});
  const auto live = mol.ResourceOwner()->LiveBytes();
  const auto refused = [&] {
    try {
      (void)graph.Prepare({0});
    } catch (const ArrayError& error) {
      return error.Code() == ArrayErrorCode::kWorkspace;
    }
    return false;
  };
  EXPECT_TRUE(refused());
  EXPECT_EQ(mol.ResourceOwner()->LiveBytes(), live);
  EXPECT_THROW((void)solver.Solve(op, {}, {{}, {100, 0}}), ArrayError);
  EXPECT_THROW((void)solver.PrepareBinSim(
                   {2}, {.roots = std::numeric_limits<std::size_t>::max()}),
               ArrayError);
  EXPECT_THROW(op.Refresh(h, {1}), ArrayError);
  auto invalid = h;
  invalid.electrons = 5;
  EXPECT_THROW(op.Refresh(invalid), ArrayError);
  invalid = h;
  invalid.orbitals[1].orbitals.revision++;
  EXPECT_THROW(op.Refresh(invalid), ArrayError);
  invalid = h;
  invalid.orbitals[1].channel = 1;
  EXPECT_THROW(op.Refresh(invalid), ArrayError);
  invalid = h;
  invalid.orbitals[1].frame.identity = BasisDigest{51};
  EXPECT_THROW(op.Refresh(invalid), ArrayError);
  invalid = h;
  invalid.orbitals[0].frame.representation =
      invalid.orbitals[1].frame.representation = AoRepresentation::kSpinor;
  EXPECT_THROW(op.Refresh(invalid), ArrayError);
  auto other = data;
  invalid = h;
  invalid.one_body[1] = {other.h, {5, 5}};
  EXPECT_THROW(op.Refresh(invalid), ArrayError);
  invalid = h;
  invalid.mixed_spin = {other.eri, {5, 5, 5, 5}};
  EXPECT_THROW(op.Refresh(invalid), ArrayError);
  std::swap(other.columns[0], other.columns[1]);
  EXPECT_THROW(op.Refresh(Spatial::Restricted(other.Input(4))), ArrayError);
  EXPECT_THROW((void)solver.PrepareBinSim({5}), ArrayError);
  EXPECT_THROW((void)solver.PrepareBinSim({2}, {.threads = 0}), ArrayError);
  EXPECT_THROW((void)solver.PrepareBinSim({2}, {.window = 0}), ArrayError);
  other = {};
  const NDArray<double, 4> g(other.eri, {5, 5, 5, 5});
  // Simultaneous pair reversal holds but individual swaps fail.
  g.At({0, 1, 0, 1}) = g.At({1, 0, 1, 0}) = 1.;
  const auto bad = Spatial::Restricted(other.Input(4, 3));
  EXPECT_NO_THROW(bad.Validate());
  EXPECT_THROW(op.Refresh(bad), ArrayError);
  op.ApplyBlock(x, y);
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(op.Identity().hamiltonian.revision, 2U);
  other = {};
  const auto zero = Spatial::Restricted(other.Input(4, 4));
  op.Refresh(zero);
  op.ApplyBlock(x, y);
  Solver(zero, backend).PrepareBinSim({2}).ApplyBlock(x, ref);
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(op.Identity().hamiltonian.revision, 4U);
}

TEST(BinSim, EmptySymmetrySectorFitsWithoutExpandingC1) {
  const auto mol = Mole::Create().Atom("Ne", 0, 0, 0).Basis("cc-pvtz").Build();
  constexpr std::size_t k = 16;
  std::array<std::size_t, k> ids{};
  std::iota(ids.begin(), ids.end(), 0UZ);
  const std::array<std::uint16_t, 2 * k> labels{};
  const std::array<double, 1> zero{};
  const auto hs = CISpatialHamiltonianView<double>::Restricted(
      {{MakeAOFrame(mol.View(), AoRepresentation::kSpherical),
        {BasisDigest{1}, 1},
        {BasisDigest{2}, 1},
        ids},
       {zero, {k, k}, {0, 0}},
       {zero, {k, k, k, k}, {0, 0, 0, 0}},
       k,
       0.,
       CIOrbitalLayout::kInterleavedSpatial});
  CILocalBackend backend{mol, 64UZ << 10};
  const auto solver =
      Method<decltype(hs), SpatialFCI, SymmetrySpec<BinSimD2h, FixedSz>>::Bind(
          hs, backend);
  // All orbitals are Ag. Only Ag needs a 12,870 × 12,870 diagonal.
  EXPECT_THROW((void)solver.PrepareBinSim({8, {labels, 0}}), ArrayError);
  auto op = solver.PrepareBinSim({8, {labels, 1}});
  EXPECT_EQ(op.Dimension(), 0U);
  EXPECT_EQ(op.SingleEdges(), 0U);
  EXPECT_EQ(op.DoubleEdges(), 0U);
  EXPECT_EQ(op.WorkspaceBytes(), 0U);
  EXPECT_LE(op.PeakBytes(), backend.memory_limit);
  op.Refresh(hs);
  op.ApplyBlock({{}, {0, 3}}, {{}, {0, 3}});
}

TEST(BinSim, SectorChecks) {
  // A 35-orbital beta string crosses a word and ends before the padding.
  using Word = CIDeterminantSpace::Word;
  const std::array<Word, 2> occupations{(Word{1} << 35) | 1, 0x61};
  std::array<Word, 1> beta{};
  CIDeterminantSpace::Extract(occupations, 35, 35, beta);
  EXPECT_EQ(beta[0], 1 | (Word{1} << 29) | (Word{1} << 34));
  EXPECT_THROW(CIDeterminantSpace::Extract(occupations, 100, 35, beta),
               ArrayError);
  const auto mol = Mole::Create().Atom("N", 0, 0, 0).Basis("sto-3g").Build();
  CILocalBackend backend{mol};
  BinSimInput data;
  data.Fill(true);
  const auto hs = CISpatialHamiltonianView<double>::Restricted(data.Input(5));
  const auto solver =
      Method<decltype(hs), SpatialFCI, SymmetrySpec<BinSimD2h, FixedSz>>::Bind(
          hs, backend);
  CISpatialSectorSelection selection{3, {data.labels, 1, data.frozen}};
  auto op = solver.PrepareBinSim(selection);
  EXPECT_THROW((void)solver.PrepareBinSim({3}), ArrayError);
  EXPECT_THROW((void)solver.PrepareBinSim({3, {data.labels, 1}}), ArrayError);
  data.frozen[1] = 3;
  EXPECT_THROW((void)solver.PrepareBinSim(selection), ArrayError);
  data.frozen[1] = 6;
  data.labels[1] = 2;
  EXPECT_THROW((void)solver.PrepareBinSim(selection), ArrayError);
  data.labels[6] = 2;
  EXPECT_THROW(op.Refresh(hs, selection), ArrayError);
  data.labels[1] = data.labels[6] = 8;
  EXPECT_THROW((void)solver.PrepareBinSim(selection), ArrayError);
  data.labels[1] = data.labels[6] = 1;
  data.Fill(false);
  EXPECT_THROW(op.Refresh(hs), ArrayError);
  data.Fill(true);
  selection.symmetry.total_irrep = 8;
  EXPECT_THROW((void)solver.PrepareBinSim(selection), ArrayError);
}

}  // namespace autoqc
