#include "ci/fcisolver.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <span>

#include <gtest/gtest.h>

#include "ao2mo/plan.hpp"
#include "ci/abelian_space.hpp"
#include "ci/checkpoint.hpp"
#include "ci/integrals.hpp"
#include "ci/sigma.hpp"
#include "ci/space.hpp"
#include "ci/spatial_space.hpp"
#include "ci/stp_sigma.hpp"
#include "ci/stp_space.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "sparse_input_check.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/double_group.hpp"
#include "utils/eigensolver.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"
#include "utils/solver.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

namespace autoqc {

using CIComplex = std::complex<double>;
constexpr std::size_t kModes = 4;

static void CheckNativeRoundoffProjection() {
  constexpr std::array<CINativePartner, 3> partners{
      {{1, false}, {0, false}, {2, true}}};
  const CIComplex x{.2, .3};
  const std::array<CIComplex, 9> expected{
      1., .4, x, .4, 1., -x, std::conj(x), -std::conj(x), 2.};
  auto values = expected;
  values[2] += CIComplex{4e-13, 2e-13};
  values[8] += CIComplex{0., 3e-13};
  const NDArray<CIComplex, 2> matrix(values, {3, 3});
  EXPECT_FALSE(
      CIHamiltonianView<CIComplex>::Equal(values[2], std::conj(values[6])));
  CIProjectNativeMatrix(matrix, {partners, false});
  for (auto i = 0UZ; i < 3; ++i) {
    for (auto j = 0UZ; j < 3; ++j) {
      const auto [a, pa] = partners[i];
      const auto [b, pb] = partners[j];
      const auto value = matrix.At({i, j});
      EXPECT_EQ(value, std::conj(matrix.At({j, i})));
      EXPECT_EQ(value, pa == pb ? matrix.At({a, b}) : -matrix.At({a, b}));
      EXPECT_NEAR(std::abs(value - expected[3 * i + j]), 0., 5e-13);
    }
  }
  values[2] += 1e-3;
  const auto invalid = values;
  EXPECT_THROW(CIProjectNativeMatrix(matrix, {partners, false}), ArrayError);
  EXPECT_EQ(values, invalid);
}

template <std::size_t modes = kModes>
struct CIComplexFixture {
  std::array<std::size_t, modes> columns{};
  std::array<CIComplex, modes * modes> h_values{};
  std::array<CIComplex, modes * modes * modes * modes> g_values{};
  NDArray<CIComplex, 2> h{h_values, {modes, modes}};
  NDArray<CIComplex, 4> g{g_values, {modes, modes, modes, modes}};
  CIHamiltonianView<CIComplex> input{
      {{BasisDigest{1}, AoRepresentation::kSpherical, modes},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns},
      h.AsConst(),
      g.AsConst(),
      2,
      .37,
      CIOrbitalLayout::kSpinOrbital};

  CIComplexFixture() {
    const auto factor = [](std::size_t p, std::size_t q) {
      return CIComplex(.04 * as<double>((p + 1)) * as<double>((q + 1)),
                       .07 * (as<double>(p) - as<double>(q)));
    };
    for (std::size_t p = 0; p < modes; ++p) {
      columns[p] = p;
      for (std::size_t q = 0; q < modes; ++q) {
        h.At({p, q}) = factor(p, q) + (p == q ? -.7 + .3 * as<double>(p) : 0.);
        for (std::size_t r = 0; r < modes; ++r) {
          for (std::size_t s = 0; s < modes; ++s) {
            const auto a = factor(p, q), b = factor(r, s);
            g.At({p, q, r, s}) = a * b + .07 * std::conj(a) * std::conj(b);
          }
        }
      }
    }
  }
};

#if defined(AUTOQC_USE_HDF5) && defined(AUTOQC_TEST_TMP_DIR)
TEST(FCISolver, CheckpointRestartsWithDifferentRanks) {
  using T = CIComplex;
  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_FCI_STP_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 4,
                                  .node_threads = 4,
                                  .node_memory_bytes = 256UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  {
    BudgetAllocator budget(SystemAllocator(), 16UZ * 1024 * 1024);
    const auto allocator = budget.GetAllocator();
    const CIComplexFixture fixture;
    constexpr std::array kWidths{2UZ, 2UZ};
    constexpr auto kRows = 6UZ, kRoots = 2UZ, kIoBytes = 32UZ;
    constexpr auto kGeneration = std::uint64_t{7};
    constexpr CISTPOptions kPanels{.spectators = 2, .pair_rows = 2, .roots = 2};
    const EigenSolverOptions controls{
        .nroots = kRoots,
        .block_size = kRoots,
        .max_subspace = kRows,
        .restart_keep = 3,
        .max_iterations = 65,
        .max_matvecs = 73,
        .tolerance = {1e-11, 1e-14},
        .orthogonalization = {GramSchmidt::kCgs2, 0., 3e-13},
        .execution = {},
        .hermitian_relative = 1e-12,
        .restart_cluster_gap = 1e-5};
    const auto storage = [](const ExecutionContext& ctx) {
      const bool shared = ctx.Size() > 1;
      return HdfStoragePolicy{
          .scope = shared ? StorageScope::kShared : StorageScope::kSerial,
          .backend = shared ? HdfBackend::kRootStreaming : HdfBackend::kSerial,
          .shared_path = shared};
    };
    const auto solve = [&](auto& op, auto initial, auto states,
                           std::span<double> energies,
                           std::span<EigenRootReport> roots,
                           const EigenSolverOptions& options) {
      const auto& space = op.DistributedSpace();
      const auto plan = EigenWorkspace(space, options);
      auto backing = plan.Allocate(allocator);
      space.Context().Require(static_cast<bool>(backing));
      SolverWorkspace workspace(plan, space, backing.Value().Span());
      workspace.PrepareVectorBank(
          allocator, space.BankRequirements(plan.Vectors()).metadata_bytes);
      std::array<double, kRows> diagonal{};
      return op.SolveInto(initial, energies, states, roots, options, workspace,
                          std::span(diagonal).first(space.LocalRows()));
    };
    const auto writer_storage = storage(context);
    ScratchSession session(context, allocator, AUTOQC_TEST_TMP_DIR,
                           "fci-checkpoint", "states",
                           {.scope = writer_storage.scope,
                            .retention = ScratchRetention::kDelete,
                            .max_files = 2,
                            .shared_path = writer_storage.shared_path,
                            .root = context.Size() - 1});
    ScratchPath path;
    std::array<T, kRows * kRoots> expected{};
    const NDArray<T, 2> reference(expected, {kRows, kRoots});
    std::array<EigenRootReport, kRoots> saved{};
    std::array<double, kRoots> energies{};
    {
      CISTPOperator op(fixture.input, kWidths, kPanels, allocator,
                       budget.AvailableBytes(), &context);
      const auto& space = op.DistributedSpace();
      auto seeds = space.MakeBank(kRoots, allocator);
      auto bank = space.MakeBank(kRoots + 2, allocator);
      const auto initial = space.Bind(seeds);
      const auto states = space.Slice(space.Bind(bank), 1, kRoots);
      space.WithLocal(initial, [&](auto tile) {
        for (auto i = 0UZ; i < tile.shape()[0]; ++i) {
          for (auto j = 0UZ; j < kRoots; ++j) {
            tile.At({i, j}) = T(space.LocalBegin() + i == j);
          }
        }
      });
      const auto solved =
          solve(op, space.ReadOnly(initial), states, energies, saved, controls);
      context.Require(solved.converged_roots == kRoots,
                      ArrayErrorCode::kNumeric);
      space.WithLocal(space.ReadOnly(states), [&](auto tile) {
        for (auto i = 0UZ; i < tile.shape()[0]; ++i) {
          for (auto j = 0UZ; j < kRoots; ++j) {
            reference.At({space.LocalBegin() + i, j}) = tile.At({i, j});
          }
        }
      });
      context.Sum(std::span(expected));
      path = SaveFCICheckpoint(session, op, space.ReadOnly(states), saved,
                               controls, allocator, "roots.chk", kGeneration,
                               kIoBytes, writer_storage.backend);
      auto unverified = saved;
      if (context.Rank() == context.Size() - 1) {
        unverified.back().verified = false;
      }
      EXPECT_THROW(
          SaveFCICheckpoint(session, op, space.ReadOnly(states), unverified,
                            controls, allocator, "roots.chk", kGeneration + 1,
                            kIoBytes, writer_storage.backend),
          ArrayError);
    }
    const auto width = context.Size() > 2 ? 2 : 1;
    auto restore = context.Split(context.Rank() / width, context.Rank());
    {
      auto panels = kPanels;
      panels.spectators = panels.pair_rows = panels.roots = 1;
      CISTPOperator op(fixture.input, kWidths, panels, allocator,
                       budget.AvailableBytes(), &restore);
      const auto& space = op.DistributedSpace();
      auto bank = space.MakeBank(kRoots + 1, allocator);
      auto solutions = space.MakeBank(kRoots, allocator);
      const auto whole = space.Bind(bank);
      const auto states = space.Slice(whole, 1, kRoots);
      const T sentinel{7., -4.};
      space.Fill(whole, sentinel);
      std::array<EigenRootReport, kRoots> loaded{};
      auto wrong = fixture.input;
      ++wrong.identity.hamiltonian.revision;
      {
        CISTPOperator other(wrong, kWidths, panels, allocator,
                            budget.AvailableBytes(), &restore);
        const auto& bad = other.DistributedSpace();
        auto unused = bad.MakeBank(kRoots, allocator);
        const auto destination = bad.Bind(unused);
        bad.Fill(destination, sentinel);
        EXPECT_THROW(LoadFCICheckpoint(other, path.View(), destination, loaded,
                                       allocator, storage(restore), kGeneration,
                                       kIoBytes),
                     ArrayError);
        bad.WithLocal(bad.ReadOnly(destination), [&](auto tile) {
          for (const auto& value : tile.Storage()) {
            EXPECT_EQ(value, sentinel);
          }
        });
      }
      const auto recovered =
          LoadFCICheckpoint(op, path.View(), states, loaded, allocator,
                            storage(restore), kGeneration, kIoBytes);
      EXPECT_EQ(recovered.generation, kGeneration);
      EXPECT_EQ(recovered.controls.nroots, controls.nroots);
      EXPECT_EQ(recovered.controls.max_matvecs, controls.max_matvecs);
      EXPECT_EQ(recovered.controls.restart_cluster_gap,
                controls.restart_cluster_gap);
      EXPECT_EQ(recovered.controls.orthogonalization.method,
                controls.orthogonalization.method);
      space.WithLocal(space.ReadOnly(whole), [&](auto tile) {
        for (auto i = 0UZ; i < tile.shape()[0]; ++i) {
          EXPECT_EQ(tile.At({i, 0}), sentinel);
          for (auto j = 0UZ; j < kRoots; ++j) {
            EXPECT_EQ(tile.At({i, j + 1}),
                      reference.At({space.LocalBegin() + i, j}));
          }
        }
      });
      for (auto j = 0UZ; j < kRoots; ++j) {
        EXPECT_EQ(loaded[j].value, saved[j].value);
        EXPECT_EQ(loaded[j].residual, saved[j].residual);
        EXPECT_EQ(loaded[j].scale, saved[j].scale);
        EXPECT_EQ(loaded[j].threshold, saved[j].threshold);
      }
      std::array<EigenRootReport, kRoots> fresh{};
      std::array<double, kRoots> result{};
      const auto solved =
          solve(op, space.ReadOnly(states), space.Bind(solutions), result,
                fresh, recovered.controls);
      EXPECT_EQ(solved.converged_roots, kRoots);
      for (auto j = 0UZ; j < kRoots; ++j) {
        EXPECT_NEAR(energies[j], result[j], 1e-12);
        EXPECT_TRUE(fresh[j].verified);
        EXPECT_LE(fresh[j].residual, fresh[j].threshold);
      }
    }
    restore.Close();
    session.Finish(true);
  }
  context.Close();
  runtime.Shutdown();
}
#endif

static void CheckCanonicalChargePairBlocks() {
  using Group = DoublePointGroupTable<PointGroup::kC2>;
  constexpr std::array<std::uint16_t, 4> labels{2, 3, 2, 3};
  CIComplexFixture fixture;
  for (auto p = 0UZ; p < labels.size(); ++p) {
    for (auto q = 0UZ; q < labels.size(); ++q) {
      if (labels[p] != labels[q]) {
        fixture.h.At({p, q}) = {};
      }
    }
  }
  auto view = fixture.input;
  view.chemists = {};
  constexpr std::array<CIPairBlockLayout, 4> layout{
      {{0, 4, 0}, {4, 2, 16}, {6, 0, 20}, {6, 0, 20}}};
  std::array<CIPairBlockAddress, 6> addresses{
      {{0, 0}, {1, 0}, {0, 1}, {0, 2}, {1, 1}, {0, 3}}};
  std::array<CIComplex, 20> values{};
  const CIComplex z{.4, .6};
  values[2] = z;
  values[8] = std::conj(z);
  values[15] = 2.;
  view.pair_blocks.emplace(values, addresses, layout);
  EXPECT_NO_THROW(view.Validate());
  EXPECT_EQ(view.CanonicalPair(3, 0), z);
  EXPECT_EQ(view.CanonicalPair(0, 3), std::conj(z));
  EXPECT_EQ(view.CanonicalPair(0, 1), CIComplex{});
  EXPECT_EQ(view.CanonicalPair(5, 5), CIComplex{2.});
  EXPECT_EQ(view.Antisymmetrized(3, 0, 0, 1), -z);

  std::array<CIComplex, 36> dense_values{};
  const NDArray<CIComplex, 2> dense(dense_values, {6, 6});
  for (auto i = 0UZ; i < 6; ++i) {
    for (auto j = 0UZ; j < 6; ++j) {
      dense.At({i, j}) = view.CanonicalPair(i, j);
    }
  }
  auto reference = view;
  reference.pair_blocks.reset();
  reference.pair_integrals = dense.AsConst();
  constexpr std::array<std::size_t, 2> widths{2, 2};
  constexpr CISTPOptions options{.spectators = 2, .pair_rows = 1};
  const CISTPSectorSelection selection{labels, Group::kIdentity};
  const auto allocator = SystemAllocator();
  CISTPOperator<CIComplex, Group> packed(view, widths, selection, options,
                                         allocator, 1024UZ * 1024);
  CISTPOperator<CIComplex, Group> plain(reference, widths, selection, options,
                                        allocator, 1024UZ * 1024);
  ASSERT_EQ(packed.Dimension(), 4);
  const std::array<CIComplex, 4> x{1., z, -std::conj(z), .3};
  std::array<CIComplex, 4> actual{}, expected{};
  packed.ApplyBlock({x, {4, 1}}, {actual, {4, 1}});
  plain.ApplyBlock({x, {4, 1}}, {expected, {4, 1}});
  for (auto i = 0UZ; i < x.size(); ++i) {
    EXPECT_NEAR(std::abs(actual[i] - expected[i]), 0., 1e-13);
  }

  addresses[3].local = 0;
  EXPECT_THROW(view.Validate(), ArrayError);
  addresses[3].local = 2;
  values[8] = z;
  EXPECT_THROW(view.Validate(), ArrayError);
}

// Independent oracle. Apply the operators to a sorted creation string by
// deleting or inserting an entry, counting the number of labels it crosses.
static int OracleAction(std::span<const std::size_t> occupations,
                        std::span<const int> actions, unsigned& result) {
  std::array<std::size_t, kModes> string{};
  std::ranges::copy(occupations, string.begin());
  auto size = occupations.size();
  int phase = 1;
  for (const int action : actions) {
    const auto mode = as<std::size_t>(std::abs(action) - 1);
    std::size_t i = 0;
    while (i < size && string[i] < mode) {
      ++i;
    }
    const bool occupied = i < size && string[i] == mode;
    if (occupied == (action > 0)) {
      return 0;
    }
    phase *= i % 2 == 0 ? 1 : -1;
    if (action > 0) {
      for (auto j = size++; j > i; --j) {
        string[j] = string[j - 1];
      }
      string[i] = mode;
    } else {
      for (auto j = i; j < size - 1; ++j) {
        string[j] = string[j + 1];
      }
      --size;
    }
  }
  result = 0;
  for (std::size_t i = 0; i < size; ++i) {
    result |= 1U << string[i];
  }
  return phase;
}

static void CheckColexAcrossWordsAndElectronLimits() {
  using Word = CIDeterminantSpace::Word;
  const auto resources = AcquireDefaultResources();
  for (const auto modes : {63UZ, 64UZ, 66UZ}) {
    for (const auto electrons : {0UZ, 1UZ, 2UZ, modes - 2, modes - 1, modes}) {
      const CIDeterminantSpace space(modes, electrons,
                                     resources->GetAllocator(), 100000);
      const auto minority = std::min(electrons, modes - electrons);
      const std::array<std::size_t, 3> dimensions{1, modes,
                                                  modes * (modes - 1) / 2};
      EXPECT_EQ(space.Dimension(), dimensions[minority]);
      std::array<Word, 2> storage{};
      const auto bits =
          std::span(storage).first(CIDeterminantSpace::Words(modes));
      for (std::size_t i = 0; i < space.Dimension(); ++i) {
        space.UnrankInto(i, bits);
        EXPECT_EQ(space.Rank(bits), i);
      }
      if (electrons == 2) {
        const auto tail = modes <= 64 ? Word{3} << (modes - 2) : Word{0};
        EXPECT_EQ(storage[0], tail);
        EXPECT_EQ(storage[1], modes <= 64 ? 0U : 3U);
      }
    }
  }
  EXPECT_ANY_THROW((void)CIDeterminantSpace::Dimension(100, 50));
}

static void CheckFullStringProductCatalogAcrossWordBoundary() {
  constexpr std::array<std::size_t, 3> kWidths{2, 63, 3};
  constexpr std::size_t kModes = 68;
  constexpr std::size_t kLimit = 64UZ * 1024;
  const auto allocator = SystemAllocator();
  for (const auto electrons : {0UZ, 1UZ, 2UZ, 66UZ, 67UZ, 68UZ}) {
    const CIStringProductSpace stp(kWidths, electrons, allocator, kLimit);
    const CIDeterminantSpace colex(kModes, electrons, allocator, kLimit);
    EXPECT_EQ(stp.Dimension(), colex.Dimension());
    EXPECT_EQ(stp.CategoryOffsets().front(), 0);
    EXPECT_EQ(stp.CategoryOffsets().back(), colex.Dimension());
    EXPECT_EQ(stp.Categories(), electrons == 2 || electrons == 66   ? 6
                                : electrons == 1 || electrons == 67 ? 3
                                                                    : 1);
    std::array<bool, kModes*(kModes - 1) / 2> seen{};
    std::array<CIDeterminantSpace::Word, 2> bits{};
    std::array<std::size_t, kWidths.size()> scratch{};
    for (std::size_t i = 0; i < stp.Dimension(); ++i) {
      stp.UnrankInto(i, bits);
      const auto other = colex.Rank(bits);
      ASSERT_LT(other, seen.size());
      EXPECT_FALSE(seen[other]);
      seen[other] = true;
      EXPECT_EQ(stp.Rank(bits, scratch), i);
      const auto category = stp.Category(i);
      std::size_t mode = 0;
      for (std::size_t a = 0; a < kWidths.size(); ++a) {
        std::size_t count = 0;
        for (std::size_t j = 0; j < kWidths[a]; ++j, ++mode) {
          count += (bits[mode / 64] >> (mode % 64)) & 1;
        }
        EXPECT_EQ(stp.ElectronCount(category, a), count);
      }
    }
  }
  for (const auto& widths : {std::array{3UZ, 8UZ}, std::array{8UZ, 8UZ}}) {
    const auto modes = widths[0] + widths[1];
    for (auto electrons = 0UZ; electrons <= modes; ++electrons) {
      const CIStringProductSpace space(widths, electrons, allocator, kLimit);
      std::array<CIStringProductSpace::Word, 1> bits{};
      std::array<std::size_t, 2> scratch{};
      for (auto i = 0UZ; i < space.Dimension(); ++i) {
        space.UnrankInto(i, bits);
        ASSERT_EQ(space.Rank(bits, scratch), i);
      }
      bits[0] ^= 1;
      EXPECT_THROW(space.Rank(bits, scratch), ArrayError);
      bits[0] = 1ULL << modes;
      EXPECT_THROW(space.Rank(bits, scratch), ArrayError);
    }
  }
  EXPECT_THROW(CIStringProductSpace(kWidths, 2, allocator, 32), ArrayError);
  const CIStringProductSpace vacuum({}, 0, allocator, kLimit);
  vacuum.UnrankInto(0, {});
  EXPECT_EQ(vacuum.Rank({}, {}), 0);
}

static void CheckSparseSTPDavidson(ExecutionContext& context) {
  using T = CIComplex;
  using Op = CISTPOperator<T>;
  constexpr std::array widths{kModes};
  constexpr std::size_t bytes = 512UZ * 1024;
  BudgetAllocator budget(SystemAllocator(), bytes);
  const auto allocator = budget.GetAllocator();
  CIComplexFixture fixture;
  fixture.input.electrons = 1;
  FillInto(fixture.h, T{});
  for (std::size_t i = 0; i < kModes; ++i) {
    fixture.h.At({i, i}) = T(.7 * as<double>(i));
  }
  for (std::size_t i = 0; i + 1 < kModes; ++i) {
    constexpr std::array coupling{T(.01), T(0., .6), T(.4)};
    fixture.h.At({i, kModes - 1}) = coupling[i];
    fixture.h.At({kModes - 1, i}) = std::conj(coupling[i]);
  }
  const NDArraySpace<T> local_space(kModes);
  std::array<double, kModes> eigenvalues{};
  std::array<T, kModes * kModes> eigenvectors{};
  const auto reference_plan = SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
      local_space, 0, 0, 0, 0, EighWorkspace<T>(kModes));
  auto reference_scratch = reference_plan.Allocate(allocator);
  context.Require(as<bool>(reference_scratch), ArrayErrorCode::kWorkspace);
  SolverWorkspace reference(reference_plan, local_space,
                            reference_scratch.Value().Span());
  context.Require(
      EighInto(fixture.h.AsConst(), NDArray<double, 1>(eigenvalues, {kModes}),
               NDArray<T, 2>(eigenvectors, {kModes, kModes}),
               reference.Lapack()) == 0,
      ArrayErrorCode::kNumeric);
  const double expected = eigenvalues.front() + fixture.input.core_energy;
  EigenSolverOptions options;
  options.max_subspace = kModes;
  options.restart_keep = 1;
  options.tolerance = {1e-12, 0.};

  const auto check = [&]<class Space>(Op& op, const Space& space, auto seed,
                                      typename Space::Block out,
                                      std::size_t rows, bool use_mpi) {
    const auto initial = space.ReadOnly(seed);
    const auto plan = EigenWorkspace(space, options);
    auto storage = plan.Allocate(allocator);
    context.Require(bool(storage), ArrayErrorCode::kWorkspace);
    SolverWorkspace workspace(plan, space, storage.Value().Span());
    if constexpr (std::same_as<Space, Op::Geometry>) {
      workspace.PrepareVectorBank(
          allocator, space.BankRequirements(plan.Vectors()).metadata_bytes);
    }
    std::array<std::size_t, 2> offsets{};
    std::array<std::size_t, 1> address{};
    std::array<T, 1> coefficient{};
    std::array<Op::SparseEntry, 1> removal{};
    std::array<double, kModes> diagonal{};
    std::array<EigenRootReport, 1> roots{};
    std::array<double, 1> values{};
    const auto check_root = [&](const auto& report) {
      EXPECT_EQ(report.eigen.solve.status, SolverStatus::kConverged);
      EXPECT_NEAR(values[0], expected, 1e-12);
      EXPECT_TRUE(roots[0].verified);
      EXPECT_LT(roots[0].residual, 1e-12);
      EXPECT_GT(report.verification_calls, 0U);
    };
    const auto admitted = std::span<Op::SparseEntry>(removal);
    const auto allocations = budget.Stats().allocations;
    const auto report =
        op.SolveSparseInto(space, initial, values, out, roots, options,
                           workspace, std::span(diagonal).first(rows),
                           {offsets, address, coefficient, admitted}, .2);
    check_root(report);
    EXPECT_GT(report.sparse_blocks, 0U);
    EXPECT_GT(report.eigen.solve.restarts, 0U);
    const auto dropped =
        use_mpi ? context.MaxCount(report.local_dropped_coefficients)
                : report.local_dropped_coefficients;
    EXPECT_GT(dropped, 0U);
    const auto offset_work = std::span<std::size_t>(offsets);
    const auto denied = context.Rank() == context.Size() - 1 || !use_mpi
                            ? offset_work.first(0)
                            : offset_work;
    const auto fallback =
        op.SolveSparseInto(space, initial, values, out, roots, options,
                           workspace, std::span(diagonal).first(rows),
                           {denied, address, coefficient, admitted});
    check_root(fallback);
    EXPECT_EQ(fallback.sparse_blocks, 0U);
    EXPECT_GT(fallback.dense_blocks, 0U);
    EXPECT_EQ(fallback.local_dropped_coefficients, 0U);

    const auto seed_first = [&](auto tile) {
      FillInto(tile, T{});
      if (tile.Size() && (!use_mpi || context.Rank() == 0)) {
        tile.At({0, 0}) = T{1};
      }
    };
    if constexpr (std::same_as<Space, Op::Geometry>) {
      space.WithLocal(seed, seed_first);
    } else {
      seed_first(seed);
    }
    auto restart = options;
    restart.max_subspace = 3;
    std::array<Op::SparseImageColumn, 3> images{};
    std::array<std::size_t, 2> image_rows{};
    for (const auto drop : {0., .2}) {
      const auto packed = op.SolveSparseInto(
          space, initial, values, out, roots, restart, workspace,
          std::span(diagonal).first(rows),
          {offsets, address, coefficient, admitted, images, image_rows}, drop);
      check_root(packed);
      EXPECT_GT(packed.eigen.solve.restarts, 0U);
      if (!use_mpi || context.Size() <= 2) {
        const auto saved = use_mpi ? context.MaxCount(packed.peak_image_indices)
                                   : packed.peak_image_indices;
        EXPECT_GT(saved, 0U);
      }
    }
    EXPECT_EQ(budget.Stats().allocations, allocations);

    // Exercise bounded storage through both thick and unfiltered restarts.
    restart.block_size = 1;
    constexpr auto dense_slots = 3UZ;
    const auto bounded_plan = Op::SparseDavidsonPlan(
        space, restart, space.Columns(initial), dense_slots);
    auto bounded_storage = bounded_plan.Allocate(allocator);
    context.Require(bool(bounded_storage), ArrayErrorCode::kWorkspace);
    SolverWorkspace bounded(bounded_plan, space,
                            bounded_storage.Value().Span());
    if constexpr (std::same_as<Space, Op::Geometry>) {
      bounded.PrepareVectorBank(
          allocator,
          space.BankRequirements(bounded_plan.Vectors()).metadata_bytes);
    }
    std::array<T, kModes> image_values{};
    const auto bounded_allocations = budget.Stats().allocations;
    for (const auto drop : {0., .2}) {
      const auto packed =
          op.SolveSparseInto(space, initial, values, out, roots, restart,
                             bounded, std::span(diagonal).first(rows),
                             {offsets, address, coefficient, admitted, images,
                              image_rows, image_values, dense_slots},
                             drop);
      check_root(packed);
      EXPECT_GT(packed.eigen.solve.restarts, 0U);
      EXPECT_LE(packed.peak_dense_image_slots, dense_slots);
    }
    EXPECT_EQ(budget.Stats().allocations, bounded_allocations);
    // On an owner with no values and no dense slots, a nonzero image must
    // terminate the entire solve before the first projection.
    const auto empty = !use_mpi || context.Rank() == context.Size() - 1;
    const auto admitted_values =
        std::span(image_values).first(empty ? 0 : image_values.size());
    const auto reduced_plan =
        Op::SparseDavidsonPlan(space, restart, space.Columns(initial), 0);
    EXPECT_LT(reduced_plan.Vectors(), EigenWorkspace(space, restart).Vectors());
    auto reduced_storage = reduced_plan.Allocate(allocator);
    context.Require(bool(reduced_storage), ArrayErrorCode::kWorkspace);
    SolverWorkspace reduced(reduced_plan, space,
                            reduced_storage.Value().Span());
    if constexpr (std::same_as<Space, Op::Geometry>) {
      reduced.PrepareVectorBank(
          allocator,
          space.BankRequirements(reduced_plan.Vectors()).metadata_bytes);
    }
    const auto reduced_allocations = budget.Stats().allocations;
    const auto refused =
        op.SolveSparseInto(space, initial, values, out, roots, restart, reduced,
                           std::span(diagonal).first(rows),
                           {offsets, address, coefficient, admitted, images,
                            image_rows, admitted_values, 0});
    EXPECT_EQ(refused.eigen.termination, SolverStatus::kImageCapacity);
    EXPECT_EQ(refused.eigen.available_roots, 0U);
    EXPECT_FALSE(refused.eigen.solve.output_valid);
    if (!use_mpi || context.Size() <= 2) {
      const auto partial =
          op.SolveSparseInto(space, initial, values, out, roots, restart,
                             reduced, std::span(diagonal).first(rows),
                             {offsets, address, coefficient, admitted, images,
                              image_rows, image_values, 0});
      EXPECT_EQ(partial.eigen.termination, SolverStatus::kImageCapacity);
      EXPECT_EQ(partial.eigen.available_roots, 1U);
      EXPECT_TRUE(partial.eigen.solve.output_valid);
      EXPECT_TRUE(partial.eigen.solve.final_verified);
      EXPECT_TRUE(roots[0].verified);
      EXPECT_NEAR(roots[0].residual, .01, 1e-12);
    }
    auto empty_problem = restart;
    empty_problem.nroots = 0;
    const auto no_roots = op.SolveSparseInto(
        space, space.Slice(initial, 0, 0), values, space.Slice(out, 0, 0),
        roots, empty_problem, reduced, std::span(diagonal).first(rows),
        {offsets, address, coefficient, admitted, images, {}, {}, 0});
    EXPECT_EQ(no_roots.eigen.termination, SolverStatus::kConverged);
    EXPECT_EQ(no_roots.eigen.available_roots, 0U);
    EXPECT_EQ(budget.Stats().allocations, reduced_allocations);

    std::array<Op::SparseImageColumn, 3> trials{};
    std::array<std::size_t, kModes * 3> trial_rows{};
    std::array<T, kModes * 3> trial_values{};
    const auto trial_plan = Op::SparseDavidsonBasisPlan(
        space, restart, space.Columns(initial), dense_slots, dense_slots);
    auto trial_storage = trial_plan.Allocate(allocator);
    context.Require(bool(trial_storage), ArrayErrorCode::kWorkspace);
    SolverWorkspace trial_work(trial_plan, space, trial_storage.Value().Span());
    if constexpr (std::same_as<Space, Op::Geometry>) {
      trial_work.PrepareVectorBank(
          allocator,
          space.BankRequirements(trial_plan.Vectors()).metadata_bytes);
    }
    const auto trial_allocations = budget.Stats().allocations;
    for (const auto method : {GramSchmidt::kMgs2, GramSchmidt::kCgs2}) {
      auto trial_options = restart;
      trial_options.orthogonalization.method = method;
      const auto packed =
          op.SolveSparseInto(space, initial, values, out, roots, trial_options,
                             trial_work, std::span(diagonal).first(rows),
                             {offsets,
                              address,
                              coefficient,
                              admitted,
                              images,
                              image_rows,
                              image_values,
                              dense_slots,
                              {trials, trial_rows, trial_values, dense_slots}},
                             method == GramSchmidt::kCgs2 ? .2 : 0.);
      check_root(packed);
      EXPECT_GT(packed.eigen.solve.restarts, 0U);
      EXPECT_LE(packed.peak_dense_trial_slots, dense_slots);
      if (!use_mpi || context.Size() <= 2) {
        EXPECT_GT(packed.local_packed_trials, 0U);
      }
    }
    auto unbounded_images =
        Op::SparseDavidsonBasisPlan(space, restart, space.Columns(initial), 0);
    EXPECT_LT(unbounded_images.Vectors(),
              EigenWorkspace(space, restart).Vectors());
    // Empty sparse capacity and no dense slots reject the occupied seed.
    const auto denied_trials =
        op.SolveSparseInto(space, initial, values, out, roots, restart,
                           trial_work, std::span(diagonal).first(rows),
                           {offsets,
                            address,
                            coefficient,
                            admitted,
                            {},
                            {},
                            {},
                            std::dynamic_extent,
                            {trials, {}, {}, 0}});
    EXPECT_EQ(denied_trials.eigen.termination, SolverStatus::kTrialCapacity);
    EXPECT_FALSE(denied_trials.eigen.solve.output_valid);
    if (!use_mpi || context.Size() <= 2) {
      const auto partial_trials = op.SolveSparseInto(
          space, initial, values, out, roots, restart, trial_work,
          std::span(diagonal).first(rows),
          {offsets,
           address,
           coefficient,
           admitted,
           {},
           {},
           {},
           std::dynamic_extent,
           {trials, trial_rows,
            std::span(trial_values).first(!use_mpi || !context.Rank() ? 1 : 0),
            0}});
      EXPECT_EQ(partial_trials.eigen.termination, SolverStatus::kTrialCapacity);
      EXPECT_EQ(partial_trials.eigen.available_roots, 1U);
      EXPECT_TRUE(roots[0].verified);
      EXPECT_NEAR(roots[0].residual, .01, 1e-12);
    }
    EXPECT_EQ(budget.Stats().allocations, trial_allocations);
  };

  Op local(fixture.input, widths, {}, allocator, bytes);
  std::array<T, kModes> guess{}, result{};
  guess.back() = T(1.);
  check(local, local_space, local_space.Bind(guess, 1),
        local_space.Bind(result, 1), kModes, false);
  Op distributed(fixture.input, widths, {}, allocator, bytes, &context);
  const auto& space = distributed.DistributedSpace();
  auto input = space.MakeBank(1, allocator),
       output = space.MakeBank(1, allocator);
  auto x = space.Bind(input), y = space.Bind(output);
  space.WithLocal(x, [&](auto tile) {
    FillInto(tile, T{});
    if (space.LocalBegin() + space.LocalRows() == kModes && space.LocalRows()) {
      tile.At({space.LocalRows() - 1, 0}) = T(1.);
    }
  });
  check(distributed, space, x, y, space.LocalRows(), true);
}

static void CheckSparseCapacityRestart(ExecutionContext& context) {
  using T = CIComplex;
  using Op = CISTPOperator<T>;
  constexpr auto limit = 512UZ * 1024;
  BudgetAllocator budget(SystemAllocator(), limit);
  const auto allocator = budget.GetAllocator();
  CIComplexFixture fixture;
  fixture.input.electrons = 1;
  FillInto(fixture.h, T{});
  for (auto i = 0UZ; i < kModes; ++i) {
    fixture.h.At({i, i}) = T(.7 * as<double>(i));
  }
  constexpr std::array couplings{T(.01), T(0., .6), T(.4)};
  for (auto i = 0UZ; i < couplings.size(); ++i) {
    fixture.h.At({i, kModes - 1}) = couplings[i];
    fixture.h.At({kModes - 1, i}) = std::conj(couplings[i]);
  }
  // Independent complex Hermitian diagonalization, including the core energy.
  constexpr double expected = .36993204453509138;
  Op op(fixture.input, std::array{kModes}, {}, allocator, limit, &context);
  const auto& space = op.DistributedSpace();
  auto guess = space.MakeBank(1, allocator),
       result = space.MakeBank(1, allocator);
  const auto initial = space.Bind(guess), out = space.Bind(result);
  space.WithLocal(initial, [&](auto tile) {
    for (auto i = 0UZ; i < tile.shape()[0]; ++i) {
      const auto row = space.LocalBegin() + i;
      tile.At({i, 0}) = row ? T(.02 * as<double>((row + 1)), .01) : T(1., .125);
    }
  });
  EigenSolverOptions options;
  options.max_subspace = kModes;
  options.restart_keep = 2;
  options.block_size = 1;
  options.tolerance = {1e-12, 0.};
  constexpr auto slots = 3UZ;
  constexpr auto policy = Op::SparseCapacityPolicy::kRestart;
  EXPECT_THROW(Op::SparseDavidsonPlan(space, options, 1, slots - 1,
                                      kMaxAllocation, true, policy),
               ArrayError);
  const auto plan = Op::SparseDavidsonBasisPlan(space, options, 1, slots, slots,
                                                kMaxAllocation, true, policy);
  // The full-dimensional logical plan still needs room for rotation.
  EXPECT_GT(plan.Vectors(), EigenWorkspace(space, options).Vectors());
  auto backing = plan.Allocate(allocator);
  context.Require(as<bool>(backing), ArrayErrorCode::kWorkspace);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  workspace.PrepareVectorBank(
      allocator, space.BankRequirements(plan.Vectors()).metadata_bytes);
  std::array<Op::SparseImageColumn, kModes> trials{}, images{};
  Op::SparseDavidsonWorkspace scratch{
      {}, {}, {}, {}, images, {}, {}, slots, {trials, {}, {}, slots}};
  std::array<double, kModes> diagonal{};
  std::array<double, 1> values{};
  std::array<EigenRootReport, 1> roots{};
  const auto solve = [&] {
    return op.SolveSparseInto(
        space, space.ReadOnly(initial), values, out, roots, options, workspace,
        std::span(diagonal).first(space.LocalRows()), scratch);
  };
  const auto allocations = budget.Stats().allocations;
  const auto exhausted = solve();
  EXPECT_EQ(exhausted.eigen.termination, SolverStatus::kTrialCapacity);
  EXPECT_EQ(exhausted.eigen.available_roots, 1U);
  EXPECT_TRUE(roots[0].verified);
  scratch.capacity_policy = policy;
  const auto recovered = solve();
  EXPECT_EQ(recovered.eigen.termination, SolverStatus::kConverged);
  EXPECT_NEAR(values[0], expected, 1e-12);
  EXPECT_TRUE(roots[0].verified);
  EXPECT_LT(roots[0].residual, 1e-12);
  EXPECT_GT(recovered.eigen.solve.restarts, 0U);
  EXPECT_LE(recovered.peak_dense_trial_slots, slots);
  EXPECT_LE(recovered.peak_dense_image_slots, slots);
  EXPECT_EQ(budget.Stats().allocations, allocations);
}

static void CheckPackedTrialRejectsNonfiniteImageOutsideItsSupport() {
  using T = CIComplex;
  using Op = CISTPOperator<T>;
  CIComplexFixture fixture;
  fixture.input.electrons = 1;
  FillInto(fixture.h, T{});
  const auto large = std::numeric_limits<double>::max() * .875;
  for (const auto column : {0UZ, 1UZ}) {
    fixture.h.At({3, column}) = fixture.h.At({column, 3}) = T(large);
  }
  const auto allocator = SystemAllocator();
  const std::array widths{kModes};
  Op op(fixture.input, widths, {}, allocator, 512UZ * 1024);
  const NDArraySpace<T> space(kModes);
  std::array<T, kModes> seed{T{1}, T{1}};
  std::array<T, kModes> output{};
  std::array<double, kModes> diagonal{};
  std::array<double, 1> value{};
  std::array<EigenRootReport, 1> roots{};
  std::array<Op::SparseImageColumn, kModes> trials{};
  std::array<std::size_t, 2> addresses{};
  std::array<T, 2> values{};
  EigenSolverOptions options;
  options.block_size = 1;
  const auto plan = Op::SparseDavidsonBasisPlan(space, options, 1, 0);
  auto backing = plan.Allocate(allocator);
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  Op::SparseDavidsonWorkspace sparse{};
  sparse.trials = {trials, addresses, values, 0};
  const auto report = op.SolveSparseInto(
      space, space.ReadOnly(space.Bind(seed, 1)), value, space.Bind(output, 1),
      roots, options, workspace, diagonal, sparse);
  EXPECT_EQ(report.local_packed_trials, 1U);
  EXPECT_EQ(report.eigen.termination, SolverStatus::kNonfinite);
  EXPECT_FALSE(report.eigen.solve.output_valid);
}

static void CheckDenseSTPRitzBetweenDiagonals(ExecutionContext& context) {
  CIComplexFixture fixture;
  fixture.input.electrons = 1;
  fixture.input.core_energy = 0.;
  fixture.h_values.fill({});
  fixture.g_values.fill({});
  for (auto i = 0UZ; i < kModes; ++i) {
    fixture.h.At({i, i}) = as<double>(2 * i);
  }
  fixture.h.At({0, 1}) = {0., .25};
  fixture.h.At({1, 0}) = {0., -.25};
  const auto allocator = SystemAllocator();
  const std::array widths{kModes};
  CISTPOperator<CIComplex> op(fixture.input, widths, {}, allocator,
                              512UZ * 1024, &context);
  const auto& space = op.DistributedSpace();
  auto seed = space.MakeBank(1, allocator);
  auto result = space.MakeBank(1, allocator);
  const auto x = space.Bind(seed);
  space.WithLocal(x, [&](auto local) {
    for (auto i = 0UZ; i < space.LocalRows(); ++i) {
      local.At({i, 0}) = as<double>(space.LocalBegin() + i < 2);
    }
  });
  EigenSolverOptions options;
  options.max_subspace = 4;
  options.restart_keep = 1;
  options.tolerance = {1e-12, 0.};
  const auto plan = EigenWorkspace(space, options);
  auto backing = plan.Allocate(allocator);
  ASSERT_TRUE(backing);
  SolverWorkspace workspace(plan, space, backing.Value().Span());
  workspace.PrepareVectorBank(
      allocator, space.BankRequirements(plan.Vectors()).metadata_bytes);
  std::array<double, kModes> diagonal{};
  std::array<double, 1> energy{};
  std::array<EigenRootReport, 1> roots{};
  const auto report = op.SolveInto(
      space.ReadOnly(x), energy, space.Bind(result), roots, options, workspace,
      std::span(diagonal).first(space.LocalRows()));
  EXPECT_EQ(report.termination, SolverStatus::kConverged);
  EXPECT_NEAR(energy.front(), 1. - std::hypot(1., .25), 1e-12);
  EXPECT_TRUE(roots.front().verified);
  EXPECT_LT(roots.front().residual, 1e-12);
}

// Odd cut, repeated spectators, both transfer directions and a short root
// batch.
static void CheckGroupedSpinorAction() {
  constexpr auto modes = 9UZ, electrons = 4UZ;
  constexpr auto rows = CIDeterminantSpace::Dimension(modes, electrons);
  constexpr std::array widths{modes};
  CIComplexFixture<modes> fixture;
  fixture.input.electrons = electrons;
  BudgetAllocator budget(SystemAllocator(), 4UZ << 20);
  const auto allocator = budget.GetAllocator();
  CIDeterminantOperator direct(fixture.input, allocator,
                               budget.AvailableBytes());
  CISTPOperator product(fixture.input, widths,
                        {.roots = 2, .action = CIAction::kBinSim, .threads = 2},
                        allocator, budget.AvailableBytes());
  std::array<double, rows> reference_diagonal{}, diagonal{};
  direct.DiagonalInto({reference_diagonal, {rows}});
  product.DiagonalInto({diagonal, {rows}});
  EXPECT_EQ(diagonal, reference_diagonal);
  std::array<CIComplex, rows * 3> seed{}, expected{}, actual{};
  for (auto i = 0UZ; i < seed.size(); ++i) {
    seed[i] = {CISTPSeedElement(i, 17), CISTPSeedElement(i, 29)};
  }
  const NDArray<const CIComplex, 2> x(seed, {rows, 3});
  direct.ApplyBlock(x, {expected, {rows, 3}});
  product.ApplyBlock(x, {actual, {rows, 3}});
  for (auto i = 0UZ; i < seed.size(); ++i) {
    EXPECT_LT(std::abs(actual[i] - expected[i]), 1e-12);
  }
}

static void CheckC1Action(ExecutionContext& context) {
  BudgetAllocator budget(SystemAllocator(), 4UZ * 1024 * 1024);
  const auto allocator = budget.GetAllocator();
  CIComplexFixture fixture;
  using T = CIComplex;
  constexpr std::array<std::size_t, 4> kSeparate{1, 1, 1, 1};
  constexpr std::array<std::size_t, 2> kUneven{3, 1};
  constexpr CISTPOptions kTiles{.spectators = 2, .pair_rows = 2, .roots = 2};
  constexpr std::size_t kColumns = 5;
  constexpr double kSmall = 1e-24;
  for (auto electrons : {0UZ, 1UZ, 2UZ, 3UZ, 4UZ}) {
    fixture.input.electrons = electrons;
    CIDeterminantOperator oracle(fixture.input, allocator,
                                 budget.AvailableBytes());
    const auto dimension = oracle.Space().Dimension();
    std::array<T, 6 * kColumns> x_values{}, y_values{}, local_values{};
    const auto x =
        ArrayColumnMatrix(std::span<T>(x_values), dimension, kColumns);
    const auto y =
        ArrayColumnMatrix(std::span<T>(y_values), dimension, kColumns);
    const auto result =
        ArrayColumnMatrix(std::span<T>(local_values), dimension, kColumns);
    for (std::size_t j = 0; j < kColumns; ++j) {
      for (std::size_t i = 0; i < dimension; ++i) {
        x.At({i, j}) = T(.2 * as<double>((i + 1)),
                         .09 * as<double>(j) - .04 * as<double>(i));
      }
    }
    // A unit vector on the last row crosses owner boundaries. A much smaller
    // nonzero and empty lanes exercise exact-zero dispatch in the same block.
    for (std::size_t i = 0; i < dimension; ++i) {
      x.At({i, 0}) = T(i + 1 == dimension);
      x.At({i, 1}) = x.At({i, 3}) = T{};
      x.At({i, 2}) = i == 0 ? T(kSmall, -kSmall) : T{};
    }
    oracle.ApplyBlock(x.AsConst(), y);
    if (electrons == 2) {
      const std::array full{kModes};
      CISTPOperator op(fixture.input, full,
                       {.roots = 2, .action = CIAction::kBinSim, .threads = 1},
                       allocator, budget.AvailableBytes());
      const auto reverse = NDArraySlice::Range({}, {}, -1);
      const auto reversed_input = x.SliceAxis(0, reverse).Conjugate();
      auto reversed = result.SliceAxis(1, reverse);
      std::array<T, 6 * kColumns> expected{};
      auto reference =
          ArrayColumnMatrix(std::span<T>(expected), dimension, kColumns);
      oracle.ApplyBlock(reversed_input, reference);
      op.ApplyBlock(reversed_input, reversed);
      for (auto i = 0UZ; i < dimension; ++i) {
        for (auto j = 0UZ; j < kColumns; ++j) {
          EXPECT_LT(std::abs(reference.At({i, j}) - reversed.At({i, j})),
                    2e-14);
        }
      }
      op.ApplyBlock(NDArray<const T, 2>({}, {dimension, 0}),
                    NDArray<T, 2>({}, {dimension, 0}));
    }
    for (auto widths : {std::span<const std::size_t>(kSeparate),
                        std::span<const std::size_t>(kUneven)}) {
      CISTPOperator local(fixture.input, widths, kTiles, allocator,
                          budget.AvailableBytes());
      auto tiles = kTiles;
      const bool separate = widths.size() == kSeparate.size();
      tiles.cached_link_bytes = separate ? 64 * 1024 : electrons == 4 ? 256 : 1;
      if (separate) {
        tiles.roots = 4;  // Send the sparse columns before the dense column.
      }
      CISTPOperator op(fixture.input, widths, tiles, allocator,
                       budget.AvailableBytes(), &context);
      const auto& geometry = op.DistributedSpace();
      // At full occupancy the empty rank can cache its heads alone.
      const bool cached =
          electrons != 0 &&
          (separate || (electrons == 4 && !geometry.LocalRows()));
      EXPECT_EQ(op.CachedLinkBytes() != 0, cached);
      if (separate && electrons == 3) {
        // Four determinants, six links each, and 26 page offsets.
        EXPECT_LE(op.CachedLinkBytes(), 416U);
      }
      auto from = geometry.MakeBank(kColumns + 2, allocator);
      auto to = geometry.MakeBank(kColumns + 2, allocator);
      const auto input = geometry.Slice(geometry.Bind(from), 1, kColumns);
      const auto output = geometry.Slice(geometry.Bind(to), 2, kColumns);
      std::array<std::size_t, 6> colex{};
      std::array<CIDeterminantSpace::Word, 1> bits{};
      std::array<T, 6 * kColumns> ordered_data{};
      const auto ordered =
          ArrayColumnMatrix(std::span<T>(ordered_data), dimension, kColumns);
      for (std::size_t i = 0; i < dimension; ++i) {
        op.Space().UnrankInto(i, bits);
        colex[i] = oracle.Space().Rank(bits);
        for (std::size_t j = 0; j < kColumns; ++j) {
          ordered.At({i, j}) = x.At({colex[i], j});
        }
      }
      geometry.WithLocal(input, [&](auto tile) {
        for (std::size_t i = 0; i < geometry.LocalRows(); ++i) {
          for (std::size_t j = 0; j < kColumns; ++j) {
            tile.At({i, j}) = ordered.At({geometry.LocalBegin() + i, j});
          }
        }
      });
      const auto allocations = budget.Stats().allocations;
      local.ApplyBlock(ordered.AsConst(), result);
      const auto messages = context.Stats().messages;
      op.ApplyBlock(geometry.ReadOnly(input), output);
      EXPECT_EQ(budget.Stats().allocations, allocations);
      geometry.WithLocal(output, [&](auto tile) {
        for (auto i = 0UZ; i < tile.shape()[0]; ++i) {
          for (auto j = 0UZ; j < kColumns; ++j) {
            const auto row = colex[geometry.LocalBegin() + i];
            EXPECT_LT(std::abs(y.At({row, j}) - tile.At({i, j})), 2e-14);
          }
        }
      });
      ApplySparseFixtureBlock(local, ordered.AsConst(), result, allocator);
      geometry.WithLocal(geometry.ReadOnly(input), [&](auto tile) {
        ApplySparseFixtureBlock(op, tile, output, allocator);
      });
      double remote = 0;
      bool support_local = false;
      for (std::size_t i = 0; i < geometry.LocalRows(); ++i) {
        support_local |= ordered.At({geometry.LocalBegin() + i, 0}) != T{};
      }
      geometry.WithLocal(output, [&](auto tile) {
        for (std::size_t i = 0; i < geometry.LocalRows(); ++i) {
          const auto global = geometry.LocalBegin() + i;
          for (std::size_t j = 0; j < kColumns; ++j) {
            const auto tolerance = j == 2 ? 2e-14 * kSmall : 2e-14;
            EXPECT_LT(std::abs(y.At({colex[global], j}) - tile.At({i, j})),
                      tolerance);
            EXPECT_LT(std::abs(result.At({global, j}) - tile.At({i, j})),
                      tolerance);
            if (j == 1 || j == 3) {
              EXPECT_EQ(tile.At({i, j}), T{});
            }
          }
          if (!support_local) {
            remote = std::max(remote, std::abs(tile.At({i, 0})));
          }
        }
      });
      if (context.Size() > 1 && electrons == 2) {
        EXPECT_GT(context.Max(remote), 1e-4);
        if (separate) {
          EXPECT_GT(context.Stats().messages, messages);
        }
      }
      if (dimension == 1 && context.Rank() > 0) {
        EXPECT_EQ(geometry.LocalRows(), 0);
      }
      EXPECT_THROW(op.ApplyBlock(geometry.ReadOnly(input), input), ArrayError);
      // The same colex permutation tests both transferring particles across
      // the cut and the empty owner ranks of one-determinant sectors.
      tiles.action = CIAction::kBinSim;
      tiles.threads = 2;
      if (separate && electrons == 2) {
        const auto live = budget.Stats().live_bytes;
        EXPECT_THROW((void)CISTPOperator(fixture.input, widths, tiles,
                                         allocator, local.Bytes()),
                     ArrayError);
        EXPECT_EQ(budget.Stats().live_bytes, live);
      }
      CISTPOperator product(fixture.input, widths, tiles, allocator,
                            budget.AvailableBytes(), &context);
      EXPECT_EQ(product.Action(), CIAction::kBinSim);
      const auto& space = product.DistributedSpace();
      auto source = space.MakeBank(kColumns, allocator),
           target = space.MakeBank(kColumns, allocator);
      auto a = space.Bind(source), b = space.Bind(target);
      space.WithLocal(a, [&](auto view) {
        for (auto i = 0UZ; i < view.shape()[0]; ++i) {
          for (auto j = 0UZ; j < kColumns; ++j) {
            view.At({i, j}) = ordered.At({space.LocalBegin() + i, j});
          }
        }
      });
      const auto before = budget.Stats().allocations;
      product.ApplyBlock(space.ReadOnly(a), b);
      EXPECT_EQ(budget.Stats().allocations, before);
      const auto check = [&](auto tile) {
        for (auto i = 0UZ; i < tile.shape()[0]; ++i) {
          for (auto j = 0UZ; j < kColumns; ++j) {
            EXPECT_LT(std::abs(tile.At({i, j}) -
                               y.At({colex[space.LocalBegin() + i], j})),
                      j == 2 ? 2e-14 * kSmall : 2e-14);
          }
        }
      };
      space.WithLocal(b, check);
      space.WithLocal(space.ReadOnly(a), [&](auto view) {
        ApplySparseFixtureBlock(product, view, b, allocator);
      });
      space.WithLocal(b, check);
      EXPECT_THROW(product.ApplyBlock(space.ReadOnly(a), a), ArrayError);
      const auto local_entry = std::min(1UZ, geometry.LocalRows());
      const std::array single_offsets{0UZ, local_entry};
      constexpr std::array single_row{0UZ};
      constexpr std::array single_value{T(1.)};
      const CISparseBlockView<T> single{
          single_offsets, std::span(single_row).first(local_entry),
          std::span(single_value).first(local_entry)};
      const auto pairs = electrons < 2 ? 0 : electrons * (electrons - 1) / 2;
      const auto singles = separate && electrons >= 3 ? 0 : electrons;
      EXPECT_EQ(op.SparseWorkspaceEntries(single),
                local_entry * (pairs + singles));
      if (electrons == 2 && separate) {
        constexpr std::size_t kDenseColumns = 36;
        std::array<T, 6 * kDenseColumns> dense_storage{}, dense_sigma{};
        const auto dense_x = ArrayColumnMatrix(std::span<T>(dense_storage),
                                               dimension, kDenseColumns);
        const auto dense_y = ArrayColumnMatrix(std::span<T>(dense_sigma),
                                               dimension, kDenseColumns);
        auto dense_from = geometry.MakeBank(kDenseColumns, allocator);
        auto dense_to = geometry.MakeBank(kDenseColumns, allocator);
        const auto local_x = geometry.Bind(dense_from);
        const auto local_y = geometry.Bind(dense_to);
        for (std::size_t j = 0; j < kDenseColumns; ++j) {
          for (std::size_t i = 0; i < dimension; ++i) {
            dense_x.At({i, j}) =
                T(.15 * as<double>((i + 1)), .02 * as<double>((j + 1)));
          }
        }
        geometry.WithLocal(local_x, [&](auto tile) {
          for (std::size_t j = 0; j < kDenseColumns; ++j) {
            for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
              tile.At({i, j}) =
                  dense_x.At({colex[geometry.LocalBegin() + i], j});
            }
          }
        });
        oracle.ApplyBlock(dense_x.AsConst(), dense_y);
        const auto before = budget.Stats().allocations;
        op.ApplyBlock(geometry.ReadOnly(local_x), local_y);
        EXPECT_EQ(budget.Stats().allocations, before);
        geometry.WithLocal(local_y, [&](auto tile) {
          for (std::size_t j = 0; j < kDenseColumns; ++j) {
            for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
              EXPECT_NEAR(
                  std::abs(tile.At({i, j}) -
                           dense_y.At({colex[geometry.LocalBegin() + i], j})),
                  0., 2e-14);
            }
          }
        });
        const auto local_entries = std::min(1UZ, geometry.LocalRows());
        std::array<std::size_t, kColumns + 1> offsets;
        offsets.fill(local_entries);
        offsets.front() = 0;
        constexpr std::array<std::size_t, 1> rows{0};
        constexpr std::array<T, 1> values{T(1.)};
        const CISparseBlockView<T> one{offsets,
                                       std::span(rows).first(local_entries),
                                       std::span(values).first(local_entries)};
        std::array<CISTPOperator<T>::SparseEntry, 3> workspace{};
        const std::span<CISTPOperator<T>::SparseEntry> scratch(workspace);
        try {
          op.ApplySparseBlock(one, output,
                              context.Rank() == 0 ? scratch.first(0) : scratch);
          ADD_FAILURE() << "Sparse action accepted insufficient workspace";
        } catch (const ArrayError& error) {
          EXPECT_EQ(error.Code(), ArrayErrorCode::kWorkspace);
        }
        geometry.WithLocal(geometry.ReadOnly(output), [&](auto tile) {
          for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
            EXPECT_LT(std::abs(tile.At({i, 0}) -
                               y.At({colex[geometry.LocalBegin() + i], 0})),
                      2e-14);
          }
        });
        const auto allocated = budget.Stats().allocations;
        op.ApplySparseBlock(one, output, scratch);
        EXPECT_EQ(budget.Stats().allocations, allocated);
      }
    }
  }
  EXPECT_EQ(budget.Stats().live_bytes, 0);
  CheckSparseSTPDavidson(context);
  CheckSparseCapacityRestart(context);
  CheckDenseSTPRitzBetweenDiagonals(context);
}

static void CheckAbelianDoubleGroupCompactAddresses() {
  using Group = DoublePointGroupTable<PointGroup::kC2>;
  static_assert(CIHasAbelianIrreps<Group>());
  static_assert(!CIHasAbelianIrreps<DoublePointGroupTable<PointGroup::kD2h>>());
  // Irreps with C2 characters +i and -i, including two copies of +i.
  const std::array<std::uint16_t, 3> modes{2, 2, 3};
  const CIAbelianDeterminantSpace<Group> two(modes, 2, SystemAllocator(), 4096);
  EXPECT_EQ(two.Dimension(0), 2);
  EXPECT_EQ(two.Dimension(1), 1);
  EXPECT_EQ(two.Dimension(2), 0);
  EXPECT_EQ(two.Dimension(3), 0);
  std::array<CIDeterminantSpace::Word, 1> bits{};
  two.UnrankInto(1, 0, bits);
  EXPECT_EQ(bits[0], 0b011);
  EXPECT_EQ(two.Rank(1, bits), 0);
  EXPECT_THROW(two.Rank(0, bits), ArrayError);
  two.UnrankInto(0, 1, bits);
  EXPECT_EQ(bits[0], 0b101);
  EXPECT_EQ(two.Rank(0, bits), 1);

  using Word = CIDeterminantSpace::Word;
  std::array<std::uint16_t, 66> labels{};
  for (auto p = 0UZ; p < labels.size(); ++p) {
    labels[p] = p % Group::kIrrepCount;
  }
  for (const auto orbitals : {63UZ, 64UZ, 66UZ}) {
    const auto active = std::span(labels).first(orbitals);
    for (const auto electrons :
         {0UZ, 1UZ, 2UZ, orbitals - 2, orbitals - 1, orbitals}) {
      const auto allocator = SystemAllocator();
      const CIDeterminantSpace full(orbitals, electrons, allocator, 8192);
      const CIAbelianDeterminantSpace<Group> abelian(active, electrons,
                                                     allocator, 8192);
      std::array<std::size_t, Group::kIrrepCount> counts{};
      std::array<Word, 2> first{}, second{};
      const auto words = CIDeterminantSpace::Words(orbitals);
      auto input = std::span(first).first(words);
      auto roundtrip = std::span(second).first(words);
      for (auto row = 0UZ; row < full.Dimension(); ++row) {
        full.UnrankInto(row, input);
        auto irrep = Group::kIdentity;
        for (auto p = 0UZ; p < orbitals; ++p) {
          if ((input[p / CIDeterminantSpace::kWordBits] >>
               (p % CIDeterminantSpace::kWordBits)) &
              Word{1}) {
            irrep = Group::Fuse(irrep, active[p])[0].irrep;
          }
        }
        const auto expected = counts[irrep]++;
        EXPECT_EQ(abelian.Rank(irrep, input), expected);
        abelian.UnrankInto(irrep, expected, roundtrip);
        EXPECT_EQ(first, second);
      }
      for (std::uint16_t irrep = 0; irrep < Group::kIrrepCount; ++irrep) {
        EXPECT_EQ(abelian.Dimension(irrep), counts[irrep]);
      }
    }
  }
}

template <class Group>
static void CheckAbelianSTP(ExecutionContext& context,
                            std::array<std::uint16_t, kModes> labels) {
  using T = CIComplex;
  using Basis = CIAbelianDeterminantSpace<Group>;
  const auto multiply = Basis::Product;
  const auto allocator = SystemAllocator();
  constexpr std::size_t kLimit = 1024UZ * 1024;
  constexpr std::array<std::size_t, 2> kWidths{1, 3};
  constexpr CISTPOptions kPaged{.spectators = 2, .pair_rows = 2, .roots = 2};
  auto cached = kPaged;
  cached.cached_link_bytes = 64UZ * 1024;
  CIComplexFixture fixture;
  for (std::size_t p = 0; p < kModes; ++p) {
    for (std::size_t q = 0; q < kModes; ++q) {
      if (labels[p] != labels[q]) {
        fixture.h.At({p, q}) = {};
      }
      for (std::size_t r = 0; r < kModes; ++r) {
        for (std::size_t s = 0; s < kModes; ++s) {
          if (multiply(labels[p], labels[r]) !=
              multiply(labels[q], labels[s])) {
            fixture.g.At({p, q, r, s}) = {};
          }
        }
      }
    }
  }
  for (std::size_t electrons = 0; electrons <= kModes; ++electrons) {
    fixture.input.electrons = electrons;
    const auto parity = electrons % 2 ? -1 : 1;
    CIDeterminantOperator oracle(fixture.input, allocator, kLimit);
    const auto dimension = oracle.Space().Dimension();
    std::array<T, 36> identity_data{}, ref_data{};
    const auto identity =
        ArrayColumnMatrix(std::span<T>(identity_data), dimension, dimension);
    const auto ref =
        ArrayColumnMatrix(std::span<T>(ref_data), dimension, dimension);
    for (std::size_t i = 0; i < dimension; ++i) {
      identity.At({i, i}) = 1;
    }
    oracle.ApplyBlock(identity.AsConst(), ref);
    std::size_t seen = 0;
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      const CISTPSectorSelection sector{labels, g};
      if constexpr (requires { Group::kDoubleGroup; }) {
        if (Group::CentralSign(g) != parity) {
          EXPECT_THROW((CISTPOperator<T, Group>(fixture.input, kWidths, sector,
                                                kPaged, allocator, kLimit)),
                       ArrayError);
          continue;
        }
      }
      CISTPOperator<T, Group> local(fixture.input, kWidths, sector, kPaged,
                                    allocator, kLimit);
      const auto n = local.Dimension();
      std::array<std::size_t, 6> colex{};
      std::array<CIDeterminantSpace::Word, 1> bits{};
      unsigned membership = 0;
      for (std::size_t row = 0; row < n; ++row) {
        local.UnrankInto(row, bits);
        auto actual = Group::kIdentity;
        for (std::size_t p = 0; p < kModes; ++p) {
          if (bits[0] & (1UZ << p)) {
            actual = Group::Fuse(actual, labels[p])[0].irrep;
          }
        }
        EXPECT_EQ(actual, g);
        colex[row] = oracle.Space().Rank(bits);
        membership |= 1U << colex[row];
      }
      EXPECT_EQ(std::popcount(membership), n);
      EXPECT_EQ(seen & membership, 0);
      seen |= membership;
      if (!n) {
        continue;
      }
      CISTPOperator<T, Group> distributed(fixture.input, kWidths, sector,
                                          cached, allocator, kLimit, &context);
      const auto& geometry = distributed.DistributedSpace();
      auto x_bank = geometry.MakeBank(n, allocator);
      auto y_bank = geometry.MakeBank(n, allocator);
      const auto x = geometry.Bind(x_bank);
      const auto y = geometry.Bind(y_bank);
      geometry.WithLocal(x, [&](auto tile) {
        FillInto(tile, T{});
        for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
          tile.At({i, geometry.LocalBegin() + i}) = 1;
        }
      });
      std::array<T, 36> local_data{};
      const auto sigma = ArrayColumnMatrix(std::span<T>(local_data), n, n);
      const NDArray<const T, 2> initial(identity_data, {n, n},
                                        {1, as<std::ptrdiff_t>(dimension)}, 0);
      local.ApplyBlock(initial, sigma);
      distributed.ApplyBlock(geometry.ReadOnly(x), y);
      double remote = 0;
      geometry.WithLocal(y, [&](auto tile) {
        for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
          const auto row = geometry.LocalBegin() + i;
          for (std::size_t j = 0; j < n; ++j) {
            const auto expected = ref.At({colex[row], colex[j]});
            EXPECT_LT(std::abs(sigma.At({row, j}) - expected), 2e-14);
            EXPECT_LT(std::abs(tile.At({i, j}) - expected), 2e-14);
            if (j < geometry.LocalBegin() ||
                j >= geometry.LocalBegin() + geometry.LocalRows()) {
              remote = std::max(remote, std::abs(tile.At({i, j})));
            }
          }
        }
      });
      if (context.Size() > 1 && electrons == 2 && g == 0) {
        EXPECT_GT(context.Max(remote), 1e-4);
      }
      for (std::size_t i = 0; i < dimension; ++i) {
        if (!(membership & (1U << i))) {
          for (std::size_t j = 0; j < n; ++j) {
            EXPECT_EQ(ref.At({i, colex[j]}), T{});
          }
        }
      }
      if (electrons == 2 && g == 0) {
        const NDArraySpace<T> dense(n);
        const auto lapack_plan = SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
            dense, 0, 0, 0, 0, EighWorkspace<T>(n));
        auto lapack_backing = lapack_plan.Allocate(allocator);
        ASSERT_TRUE(lapack_backing);
        SolverWorkspace lapack(lapack_plan, dense,
                               lapack_backing.Value().Span());
        std::array<T, 36> ref_vectors{};
        std::array<double, 6> expected{}, energies{}, diagonal{};
        std::array<EigenRootReport, 6> roots{};
        context.Require(
            EighInto(sigma.AsConst(),
                     NDArray<double, 1>(std::span(expected).first(n), {n}),
                     dense.Bind(ref_vectors, n), lapack.Lapack()) == 0);
        EigenSolverOptions options;
        options.nroots = n;
        options.tolerance = {1e-11, 0};
        options.orthogonalization.method = GramSchmidt::kCgs2;
        const auto eigen = EigenWorkspace(geometry, options);
        auto backing = eigen.Allocate(allocator);
        context.Require(bool(backing));
        SolverWorkspace workspace(eigen, geometry, backing.Value().Span());
        workspace.PrepareVectorBank(
            allocator,
            geometry.BankRequirements(eigen.Vectors()).metadata_bytes);
        const auto report = distributed.SolveInto(
            geometry.ReadOnly(x), std::span(energies).first(n), y,
            std::span(roots).first(n), options, workspace,
            std::span(diagonal).first(geometry.LocalRows()));
        EXPECT_EQ(report.converged_roots, n);
        for (std::size_t j = 0; j < n; ++j) {
          EXPECT_NEAR(energies[j], expected[j], 1e-12);
          EXPECT_TRUE(roots[j].verified);
          EXPECT_LT(roots[j].residual, 1e-11);
        }
      }
    }
    EXPECT_EQ(seen, (1UZ << dimension) - 1);
  }
  if constexpr (requires { Group::kDoubleGroup; }) {
    fixture.input.electrons = 1;
    if (context.Size() > 1) {
      const auto sector = context.Rank() == 0 ? labels[0] : labels[1];
      EXPECT_THROW(
          (CISTPOperator<T, Group>(fixture.input, kWidths, {labels, sector},
                                   kPaged, allocator, kLimit, &context)),
          ArrayError);
    }
    fixture.input.electrons = 2;
    auto frozen_input = fixture.input;
    constexpr std::array<std::size_t, 1> kFrozenColumn{4};
    frozen_input.identity.frame.dimension = 5;
    frozen_input.identity.frame.representation = AoRepresentation::kSpinor;
    frozen_input.identity.projection = CIProjection::kX2CMolecularProjector;
    frozen_input.identity.frozen_columns = kFrozenColumn;
    const std::array frozen_labels{labels[0]};
    CISTPOperator<T, Group> frozen(frozen_input, kWidths,
                                   {labels, labels[1], frozen_labels}, kPaged,
                                   allocator, kLimit);
    EXPECT_EQ(frozen.ActiveIrrep(), 1);
    EXPECT_EQ(frozen.Dimension(), 2);
  }
  fixture.input.electrons = 2;
  fixture.h.At({0, 1}) = fixture.h.At({1, 0}) = .01;
  EXPECT_THROW((CISTPOperator<T, Group>(fixture.input, kWidths, {labels, 0},
                                        kPaged, allocator, kLimit)),
               ArrayError);
  fixture.h.At({0, 1}) = fixture.h.At({1, 0}) = 0.;
  fixture.g.At({0, 0, 1, 2}) = fixture.g.At({0, 0, 2, 1}) =
      fixture.g.At({1, 2, 0, 0}) = fixture.g.At({2, 1, 0, 0}) = .01;
  EXPECT_THROW((CISTPOperator<T, Group>(fixture.input, kWidths, {labels, 0},
                                        kPaged, allocator, kLimit)),
               ArrayError);
}

static void CheckAbelianActions(ExecutionContext& context) {
  using Ordinary = PointGroupTable<PointGroup::kCi>;
  using Double = DoublePointGroupTable<PointGroup::kC2>;
  static_assert(
      LocalCIBinding<CIComplex, SpinOrbitalFCI, SymmetrySpec<Ordinary>>);
  static_assert(LocalCIBinding<CIComplex, SpinorFCI, SymmetrySpec<Double>>);
  static_assert(
      !LocalCIBinding<
          CIComplex, SpinorFCI,
          SymmetrySpec<Ordinary, NoSpinRestriction, RequireTimeReversal>>);
  CheckAbelianSTP<Ordinary>(context, {0, 1, 0, 1});
  CheckAbelianSTP<Double>(context, {2, 3, 2, 3});
}

static void CheckSpatialProductCrossesWordBoundary() {
  using Word = CIDeterminantSpace::Word;
  BudgetAllocator<true> budget(SystemAllocator(), 65536);
  const CISpatialDeterminantSpace<NoSymmetry::GroupType> space({65, 3}, {1, 2},
                                                               {}, budget);
  EXPECT_EQ(space.Dimension(0), 195);
  std::array<Word, 2> bits{};
  std::array<Word, 3> scratch{};
  for (std::size_t row = 0; row < space.Dimension(0); ++row) {
    space.UnrankInto(0, row, bits, scratch, {});
    EXPECT_EQ(space.Rank(0, bits, scratch, {}), row);
    EXPECT_EQ(std::popcount(bits[0]) + (bits[1] & 1), 1);
    EXPECT_EQ(std::popcount(bits[1] >> 1), 2);
    EXPECT_EQ(bits[1] >> 4, 0);
  }
}

static void CheckSpatialAction(ExecutionContext& context) {
  using T = CIComplex;
  using Group = PointGroupTable<PointGroup::kCi>;
  using Spatial = CISpatialHamiltonianView<T>;
  using Op = CISTPOperator<T, Group, Spatial>;
  const auto allocator = SystemAllocator();
  constexpr std::size_t kLimit = 1024UZ * 1024;
  constexpr std::size_t a = 3, b = 2, k = a + b;
  constexpr std::array<std::uint16_t, k> kLabels{0, 1, 0, 1, 0};
  const std::array<std::size_t, a> a_cols{2, 0, 1};
  const std::array<std::size_t, b> b_cols{1, 3};
  const std::array<std::size_t, k> spin_cols{0, 1, 2, 3, 4};
  const AOFrame frame{BasisDigest{1}, AoRepresentation::kSpherical, k};
  const AO2MODataVersion h_id{BasisDigest{2}, 1};
  const std::array<CIActiveSpaceIdentity, 2> ids{
      CIActiveSpaceIdentity{frame, h_id, {BasisDigest{3}, 1}, a_cols},
      CIActiveSpaceIdentity{frame, h_id, {BasisDigest{4}, 1}, b_cols, 1}};
  std::array<T, a * a> ha_values{};
  std::array<T, b * b> hb_values{};
  std::array<T, a * a * a * a> aa_values{};
  std::array<T, b * b * b * b> bb_values{};
  std::array<T, a * a * b * b> ab_values{};
  const NDArray<T, 2> ha(ha_values, {a, a}), hb(hb_values, {b, b});
  const NDArray<T, 4> aa(aa_values, {a, a, a, a}), bb(bb_values, {b, b, b, b}),
      ab(ab_values, {a, a, b, b});
  std::array<T, k * k> h_values{};
  std::array<T, k * k * k * k> g_values{};
  const NDArray<T, 2> h(h_values, {k, k});
  const NDArray<T, 4> g(g_values, {k, k, k, k});

  const auto factor = [](std::size_t p, std::size_t q) {
    return T(.043 * as<double>((p + q + 1)),
             .029 * (as<double>(p) - as<double>(q)));
  };
  for (std::size_t p = 0; p < k; ++p) {
    for (std::size_t r = 0; r < k; ++r) {
      if ((p < a) == (r < a) && kLabels[p] == kLabels[r]) {
        h.At({p, r}) = factor(p, r) + (p == r ? .21 * as<double>(p) - .8 : 0.);
      }
      for (std::size_t q = 0; q < k; ++q) {
        for (std::size_t s = 0; s < k; ++s) {
          if ((p < a) == (r < a) && (q < a) == (s < a) &&
              Group::Multiply(kLabels[p], kLabels[q]) ==
                  Group::Multiply(kLabels[r], kLabels[s])) {
            g.At({p, r, q, s}) = factor(p, r) * factor(q, s);
          }
        }
      }
    }
  }
  for (std::size_t p = 0; p < a; ++p) {
    for (std::size_t r = 0; r < a; ++r) {
      ha.At({p, r}) = h.At({p, r});
      for (std::size_t q = 0; q < a; ++q) {
        for (std::size_t s = 0; s < a; ++s) {
          aa.At({p, r, q, s}) = g.At({p, r, q, s});
        }
      }
      for (std::size_t q = 0; q < b; ++q) {
        for (std::size_t s = 0; s < b; ++s) {
          ab.At({p, r, q, s}) = g.At({p, r, a + q, a + s});
        }
      }
    }
  }
  for (std::size_t p = 0; p < b; ++p) {
    for (std::size_t r = 0; r < b; ++r) {
      hb.At({p, r}) = h.At({a + p, a + r});
      for (std::size_t q = 0; q < b; ++q) {
        for (std::size_t s = 0; s < b; ++s) {
          bb.At({p, r, q, s}) = g.At({a + p, a + r, a + q, a + s});
        }
      }
    }
  }
  Spatial spatial{ids,
                  {ha.AsConst(), hb.AsConst()},
                  {aa.AsConst(), bb.AsConst()},
                  ab.AsConst(),
                  0,
                  .31};
  CIHamiltonianView<T> full{{frame, h_id, {BasisDigest{5}, 1}, spin_cols},
                            h.AsConst(),
                            g.AsConst(),
                            0,
                            .31,
                            CIOrbitalLayout::kSpinOrbital};
  constexpr CISTPOptions kPaged{.spectators = 2, .pair_rows = 2, .roots = 2};
  auto cached = kPaged;
  cached.cached_link_bytes = 65536;
  for (std::size_t n_alpha = 0; n_alpha <= a; ++n_alpha) {
    for (std::size_t n_beta = 0; n_beta <= b; ++n_beta) {
      spatial.electrons = full.electrons = n_alpha + n_beta;
      CIDeterminantOperator oracle(full, allocator, kLimit);
      const auto d = oracle.Space().Dimension();
      std::array<T, 100> basis_data{}, ref_data{}, direct_data{};
      const auto basis = ArrayColumnMatrix(std::span<T>(basis_data), d, d);
      const auto ref = ArrayColumnMatrix(std::span<T>(ref_data), d, d);
      const auto direct = ArrayColumnMatrix(std::span<T>(direct_data), d, d);
      for (std::size_t i = 0; i < d; ++i) {
        basis.At({i, i}) = 1;
      }
      oracle.ApplyBlock(basis.AsConst(), ref);
      CIDeterminantOperator<T, Spatial> spatial_direct(spatial, allocator,
                                                       kLimit);
      spatial_direct.ApplyBlock(basis.AsConst(), direct);
      for (std::size_t i = 0; i < direct.Size(); ++i) {
        EXPECT_LT(std::abs(direct_data[i] - ref_data[i]), 2e-14);
      }
      std::size_t total = 0;
      unsigned membership = 0;
      for (std::uint16_t irrep = 0; irrep < Group::kIrrepCount; ++irrep) {
        const CISpatialSectorSelection selection{n_alpha, {kLabels, irrep}};
        auto settings = kPaged;
        settings.action = CIAction::kBinSim;
        Op local(spatial, selection, settings, allocator, kLimit);
        const auto n = local.Dimension();
        total += n;
        if (!n) {
          continue;
        }
        Op distributed(spatial, selection, cached, allocator, kLimit, &context);
        const auto& geometry = distributed.DistributedSpace();
        if (spatial.electrons) {
          EXPECT_GT(distributed.CachedLinkBytes(), 0U);
        }
        auto from = geometry.MakeBank(n, allocator);
        auto to = geometry.MakeBank(n, allocator);
        const auto x = geometry.Bind(from), y = geometry.Bind(to);
        std::array<T, 36> eye_data{}, sigma_data{};
        const auto eye = ArrayColumnMatrix(std::span<T>(eye_data), n, n);
        const auto sigma = ArrayColumnMatrix(std::span<T>(sigma_data), n, n);
        std::array<std::size_t, 6> colex{};
        std::array<CIDeterminantSpace::Word, 1> bits{};
        for (std::size_t i = 0; i < n; ++i) {
          local.UnrankInto(i, bits);
          colex[i] = oracle.Space().Rank(bits);
          EXPECT_EQ(membership & (1U << colex[i]), 0U);
          membership |= 1U << colex[i];
          EXPECT_EQ(std::popcount(bits[0] & 7), n_alpha);
          EXPECT_EQ(std::popcount(bits[0] >> 3), n_beta);
          EXPECT_EQ(std::popcount(bits[0] & 0b01010) % 2, irrep);
          eye.At({i, i}) = 1;
        }
        geometry.WithLocal(x, [&](auto tile) {
          FillInto(tile, T{});
          for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
            tile.At({i, geometry.LocalBegin() + i}) = 1;
          }
        });
        local.ApplyBlock(eye.AsConst(), sigma);
        distributed.ApplyBlock(geometry.ReadOnly(x), y);
        geometry.WithLocal(y, [&](auto tile) {
          for (std::size_t i = 0; i < geometry.LocalRows(); ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              const auto row = geometry.LocalBegin() + i;
              EXPECT_LT(std::abs(tile.At({i, j}) - sigma.At({row, j})), 2e-14);
            }
          }
        });
        geometry.WithLocal(geometry.ReadOnly(x), [&](auto tile) {
          ApplySparseFixtureBlock(distributed, tile, y, allocator);
        });
        double remote = 0.;
        geometry.WithLocal(y, [&](auto tile) {
          for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
            const auto row = geometry.LocalBegin() + i;
            for (std::size_t j = 0; j < n; ++j) {
              const auto expected = ref.At({colex[row], colex[j]});
              EXPECT_LT(std::abs(sigma.At({row, j}) - expected), 2e-14);
              EXPECT_LT(std::abs(tile.At({i, j}) - expected), 2e-14);
              if (j < geometry.LocalBegin() ||
                  j >= geometry.LocalBegin() + geometry.LocalRows()) {
                remote = std::max(remote, std::abs(tile.At({i, j})));
              }
            }
          }
        });
        if (context.Size() > 1 && n_alpha == 1 && n_beta == 1 && irrep == 0) {
          EXPECT_GT(context.Max(remote), 1e-4);
        }
        if (n_alpha == 1 && n_beta == 1 && irrep == 0) {
          const NDArraySpace<T> dense(n);
          const auto lapack_plan =
              SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
                  dense, 0, 0, 0, 0, EighWorkspace<T>(n));
          auto lapack_backing = lapack_plan.Allocate(allocator);
          context.Require(as<bool>(lapack_backing));
          SolverWorkspace lapack(lapack_plan, dense,
                                 lapack_backing.Value().Span());
          std::array<double, 6> expected{}, energy{}, diagonal{};
          context.Require(
              EighInto(sigma.AsConst(),
                       NDArray<double, 1>(std::span(expected).first(n), {n}),
                       eye, lapack.Lapack()) == 0);
          EigenSolverOptions options;
          options.nroots = n;
          options.tolerance = {1e-11, 0};
          options.orthogonalization.method = GramSchmidt::kCgs2;
          const auto plan = EigenWorkspace(geometry, options);
          auto backing = plan.Allocate(allocator);
          context.Require(as<bool>(backing));
          SolverWorkspace workspace(plan, geometry, backing.Value().Span());
          workspace.PrepareVectorBank(
              allocator,
              geometry.BankRequirements(plan.Vectors()).metadata_bytes);
          std::array<EigenRootReport, 6> roots{};
          const auto report = distributed.SolveInto(
              geometry.ReadOnly(x), std::span(energy).first(n), y,
              std::span(roots).first(n), options, workspace,
              std::span(diagonal).first(geometry.LocalRows()));
          EXPECT_EQ(report.converged_roots, n);
          for (std::size_t j = 0; j < n; ++j) {
            EXPECT_NEAR(energy[j], expected[j], 1e-12);
            EXPECT_TRUE(roots[j].verified);
            EXPECT_LT(roots[j].residual, 1e-11);
          }
        }
      }
      EXPECT_EQ(total, CIDeterminantSpace::Dimension(a, n_alpha) *
                           CIDeterminantSpace::Dimension(b, n_beta));
    }
  }
  EXPECT_THROW(Op(spatial, {a + 1, {kLabels, 0}}, kPaged, allocator, kLimit),
               ArrayError);
  spatial.electrons = 2;
  auto invalid = spatial;
  invalid.mixed_spin = bb.AsConst();
  EXPECT_THROW(Op(invalid, {1, {kLabels, 0}}, kPaged, allocator, kLimit),
               ArrayError);
  const std::array<std::size_t, 1> a_frozen{3};
  const std::array<std::uint16_t, 1> frozen_labels{1};
  spatial.orbitals[0].frozen_columns = a_frozen;
  const Op frozen(spatial, {1, {kLabels, 1, frozen_labels}}, kPaged, allocator,
                  kLimit);
  EXPECT_EQ(frozen.ActiveIrrep(), 0);
  EXPECT_EQ(frozen.Dimension(), 3);
}

static void CheckComplexBatchActionAndTransitionDensity() {
  CIComplexFixture fixture;
  const auto resources = AcquireDefaultResources();
  CIDeterminantOperator op(fixture.input, resources->GetAllocator(), 100000);
  constexpr std::size_t kDimension = 6;
  constexpr std::array<unsigned, kDimension> masks{3, 5, 6, 9, 10, 12};
  std::array<CIComplex, kDimension * kDimension> x_values{}, y_values{},
      ref_values{};
  const NDArray<CIComplex, 2> x(x_values, {kDimension, kDimension});
  const NDArray<CIComplex, 2> y(y_values, {kDimension, kDimension});
  const NDArray<CIComplex, 2> ref(ref_values, {kDimension, kDimension});
  std::array<double, kDimension> diagonal{};
  op.DiagonalInto({diagonal, {kDimension}});

  for (std::size_t from = 0; from < kDimension; ++from) {
    x.At({from, from}) = 1;
    ref.At({from, from}) = fixture.input.core_energy;
    std::array<std::size_t, 2> occupied{};
    std::size_t i = 0;
    for (std::size_t p = 0; p < kModes; ++p) {
      if ((masks[from] >> p) & 1) {
        occupied[i++] = p;
      }
    }
    const auto add = [&](std::span<const int> actions, CIComplex coefficient) {
      unsigned target = 0;
      const int sign = OracleAction(occupied, actions, target);
      if (sign) {
        const auto to = std::ranges::find(masks, target) - masks.begin();
        ref.At({as<std::size_t>(to), from}) += as<double>(sign) * coefficient;
      }
    };
    for (int p = 1; p <= 4; ++p) {
      for (int q = 1; q <= 4; ++q) {
        const auto a = as<std::size_t>(p - 1);
        const auto b = as<std::size_t>(q - 1);
        add(std::array{-q, p}, fixture.h.At({a, b}));
        for (int r = 1; r <= 4; ++r) {
          for (int s = 1; s <= 4; ++s) {
            const auto c = as<std::size_t>(r - 1);
            const auto d = as<std::size_t>(s - 1);
            add(std::array{-q, -s, r, p}, .5 * fixture.g.At({a, b, c, d}));
          }
        }
      }
    }
  }
  op.ApplyBlock(x.AsConst(), y);
  for (std::size_t i = 0; i < kDimension; ++i) {
    EXPECT_NEAR(diagonal[i], ref.At({i, i}).real(), 1e-13);
    for (std::size_t j = 0; j < kDimension; ++j) {
      EXPECT_NEAR(std::abs(y.At({i, j}) - ref.At({i, j})), 0, 1e-13);
      EXPECT_NEAR(std::abs(y.At({i, j}) - std::conj(y.At({j, i}))), 0, 1e-13);
    }
  }
  // A complex nonzero single excitation exchanges the spin labels of the
  // interleaved model. In particular the action leaves the ket's support.
  EXPECT_GT(std::abs(y.At({1, 0}).imag()), 1e-3);
  EXPECT_ANY_THROW(op.ApplyBlock(x.AsConst(), x));

  const NDArraySpace<CIComplex> geometry(kDimension);
  const auto oracle_plan =
      SolverWorkspacePlan<NDArraySpace<CIComplex>>::Prepare(
          geometry, 0, 0, 0, 0, EighWorkspace<CIComplex>(kDimension));
  auto oracle_backing = oracle_plan.Allocate(resources->GetAllocator());
  ASSERT_TRUE(oracle_backing);
  SolverWorkspace oracle_workspace(oracle_plan, geometry,
                                   oracle_backing.Value().Span());
  std::array<double, kDimension> eigenvalues{};
  ASSERT_EQ(
      EighInto(ref.AsConst(), NDArray<double, 1>(eigenvalues, {kDimension}), y,
               oracle_workspace.Lapack()),
      0);

  EigenSolverOptions options;
  options.nroots = 3;
  options.tolerance.absolute = 1e-12;
  options.tolerance.relative = 0;
  const auto result = [&] {
    const auto mol = Mole::Create().Atom("H", 0, 0, 0).Basis("sto-3g").Build();
    const auto columns = fixture.columns;
    auto input = fixture.input;
    input.identity.columns = columns;
    CILocalBackend backend{mol};
    const auto solver =
        Method<CIHamiltonianView<CIComplex>, SpinOrbitalFCI>::Bind(input,
                                                                   backend);
    const auto plan = solver.Plan(options);
    EXPECT_GT(plan.operator_bytes, 0UZ);
    EXPECT_EQ(solver.Prepare().Action(), CIAction::kBinSim);
    const std::array widths{kModes};
    EXPECT_EQ(solver.PrepareSTP(widths).Action(), CIAction::kSTP);
    auto product = solver.PrepareBinSim(widths, {.roots = 1});
    EXPECT_THROW(product.ApplyBlock(x.AsConst(), x), ArrayError);
    return solver.Solve(x.AsConst(), options);
  }();
  EXPECT_EQ(result.Identity().columns[0], 0);
  ASSERT_EQ(result.report.converged_roots, options.nroots);
  EXPECT_EQ(result.report.solve.work.a_calls, 2);
  EXPECT_EQ(result.report.solve.work.verification_vectors, options.nroots);
  for (std::size_t i = 0; i < options.nroots; ++i) {
    EXPECT_TRUE(result.Roots()[i].verified);
    EXPECT_LT(result.Roots()[i].residual, 1e-12);
    EXPECT_NEAR(result.Values()[i], eigenvalues[i], 1e-12);
    for (std::size_t j = 0; j < options.nroots; ++j) {
      EXPECT_NEAR(std::abs(geometry.Dotc(result.State(i), result.State(j)) -
                           CIComplex(i == j)),
                  0, 1e-12);
    }
  }

  std::array<CIComplex, kDimension> bra_values{}, ket_values{};
  for (std::size_t i = 0; i < kDimension; ++i) {
    bra_values[i] = {as<double>(i) / 10, .07};
    ket_values[i] = {.12, as<double>(i) / 11};
  }
  const NDArray<const CIComplex, 1> bra(bra_values, {kDimension});
  const NDArray<const CIComplex, 1> ket(ket_values, {kDimension});
  std::array<CIComplex, kDimension> action{};
  op(ket, {action, {kDimension}});
  const auto overlap = geometry.Dotc(bra, ket);
  std::array<CIComplex, kModes * kModes> d_values{}, reverse_values{};
  std::array<CIComplex, kModes * kModes * kModes * kModes> g_values{};
  const NDArray<CIComplex, 2> d(d_values, {4, 4}),
      reverse(reverse_values, {4, 4});
  const NDArray<CIComplex, 4> g(g_values, {4, 4, 4, 4});
  op.RDM1Into(bra, ket, d);
  op.RDM1Into(ket, bra, reverse);
  op.RDM2Into(bra, ket, g);

  auto energy = fixture.input.core_energy * overlap;
  CIComplex trace{};
  for (std::size_t p = 0; p < kModes; ++p) {
    trace += d.At({p, p});
    for (std::size_t r = 0; r < kModes; ++r) {
      energy += fixture.h.At({r, p}) * d.At({p, r});
      EXPECT_NEAR(std::abs(d.At({p, r}) - std::conj(reverse.At({r, p}))), 0,
                  1e-13);
      CIComplex contraction{};
      for (std::size_t q = 0; q < kModes; ++q) {
        contraction += g.At({p, q, r, q});
        for (std::size_t s = 0; s < kModes; ++s) {
          energy += .5 * fixture.g.At({r, p, s, q}) * g.At({p, q, r, s});
        }
      }
      EXPECT_NEAR(std::abs(contraction - d.At({p, r})), 0, 1e-13);
    }
  }
  EXPECT_NEAR(std::abs(trace - 2. * overlap), 0, 1e-13);
  EXPECT_NEAR(std::abs(energy - geometry.Dotc(bra, NDArray<const CIComplex, 1>(
                                                       action, {kDimension}))),
              0, 1e-13);
}

static void CheckRejectsInvalidCanonicalInput() {
  CIComplexFixture fixture;
  const auto resources = AcquireDefaultResources();
  EXPECT_ANY_THROW(
      CIDeterminantOperator(fixture.input, resources->GetAllocator(), 1));
  fixture.columns[1] = fixture.columns[0];
  EXPECT_ANY_THROW(fixture.input.Validate());
  fixture.columns[1] = 1;
  fixture.g.At({0, 1, 2, 3}) += CIComplex(0, .1);
  EXPECT_ANY_THROW(fixture.input.Validate());
}

static_assert(!ReferenceTraits<SpinOrbitalFCI>::kValid);
static_assert(MethodBindingTraits<CIHamiltonianView<CIComplex>, SpinOrbitalFCI,
                                  NoSymmetry, CILocalBackend>::kValid);
static_assert(!MethodBindingTraits<CIHamiltonianView<double>, SpinorFCI,
                                   NoSymmetry, CILocalBackend>::kValid);

TEST(FCISolver, DeterminantsAndSTP) {
  constexpr auto plan = CIWorkspacePlan<CIComplex>::Prepare(10, 8, 12);
  static_assert(plan.diagonal_bytes == 45 * sizeof(double));
  static_assert(plan.Memory().resident ==
                12 * sizeof(std::size_t) + 45 * sizeof(CIComplex) +
                    sizeof(double) + sizeof(EigenRootReport));
  EXPECT_THROW((void)CIWorkspacePlan<CIComplex>::Prepare(10, 8, 12, {},
                                                         plan.Bytes() - 1),
               ArrayError);
  CheckNativeRoundoffProjection();
  CheckGroupedSpinorAction();
  CheckCanonicalChargePairBlocks();
  CheckRejectsInvalidCanonicalInput();
  CheckPackedTrialRejectsNonfiniteImageOutsideItsSupport();
  CheckColexAcrossWordsAndElectronLimits();
  CheckFullStringProductCatalogAcrossWordBoundary();
  CheckAbelianDoubleGroupCompactAddresses();
  CheckSpatialProductCrossesWordBoundary();
  CheckComplexBatchActionAndTransitionDensity();

  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_FCI_STP_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 256UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  CheckC1Action(context);
#ifdef _OPENMP
  if (context.Size() == 1 && context.ThreadLimit() >= 2 &&
      context.Policy().blas.concurrent_calls == BlasSupport::kSupported) {
    auto team = context.Local(
        {.max_threads = 2, .mode = ExecutionMode::kOuterParallel});
    CheckC1Action(team);
    EXPECT_EQ(team.Stats().max_threads_observed, 2);
    team.Close();
  }
#endif
  CheckAbelianActions(context);
  CheckSpatialAction(context);
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  // Keep MPI initialized while the independent CI cases use their own policies.
  autoqc::Runtime runtime(std::getenv("AUTOQC_FCI_STP_MPI") != nullptr, &argc,
                          &argv);
  testing::InitGoogleTest(&argc, argv);
  const auto result = RUN_ALL_TESTS();
  runtime.Shutdown();
  return result;
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return EXIT_FAILURE;
}
