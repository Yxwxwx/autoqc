#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "ao2mo/plan.hpp"
#include "ci/csf_sigma.hpp"
#include "ci/csf_space.hpp"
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
#include "utils/eigensolver.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/point_group.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

namespace autoqc {

using CSFScalar = std::complex<double>;
constexpr std::size_t kOrbitals = 4, kModes = 8, kMaxDet = 70, kMaxCSF = 36;

static void SpinCSFDenseSpectrum(NDArray<const CSFScalar, 2> matrix,
                                 std::span<double> energies,
                                 ExecutionContext& context) {
  const NDArraySpace<CSFScalar> space(energies.size());
  const auto plan = SolverWorkspacePlan<NDArraySpace<CSFScalar>>::Prepare(
      space, 0, 0, 0, 0, EighWorkspace<CSFScalar>(energies.size()));
  auto memory = plan.Allocate(SystemAllocator());
  context.Require(as<bool>(memory));
  SolverWorkspace workspace(plan, space, memory.Value().Span());
  std::array<CSFScalar, kMaxCSF * kMaxCSF> vectors{};
  context.Require(
      EighInto(matrix, NDArray<double, 1>(energies, {energies.size()}),
               space.Bind(vectors, energies.size()), workspace.Lapack()) == 0);
}

template <class Group, class Operator>
static void CheckSpinCSFGuesses(ExecutionContext& context, Operator& local,
                                Operator& graph, Operator& distributed, auto gx,
                                auto gy, NDArray<CSFScalar, 2> y, double lowest,
                                EigenSolverOptions options) {
  using T = CSFScalar;
  const auto allocator = SystemAllocator();
  const auto n = local.Dimension();
  const auto& geometry = distributed.DistributedSpace();
  std::array<double, kMaxCSF> diagonal{}, values{};
  std::array<EigenRootReport, kMaxCSF> root_reports{};
  local.DiagonalInto({std::span(diagonal).first(n), {n}});
  std::array<std::size_t, kMaxCSF> by_energy{};
  auto addresses = std::span(by_energy).first(n);
  std::iota(addresses.begin(), addresses.end(), 0UZ);
  std::ranges::sort(addresses, [&](std::size_t a, std::size_t b) {
    return std::pair{diagonal[a], a} < std::pair{diagonal[b], b};
  });
  constexpr auto kSelected = 3UZ;
  const auto selected = addresses.first(kSelected);
  std::ranges::sort(selected);
  std::array<T, kSelected * kSelected> principal_data{};
  const NDArray<T, 2> principal(principal_data, {kSelected, kSelected});
  for (std::size_t i = 0; i < kSelected; ++i) {
    for (std::size_t j = 0; j < kSelected; ++j) {
      principal.At({i, j}) = y.At({selected[i], selected[j]});
    }
  }
  std::array<double, kSelected> principal_values{};
  SpinCSFDenseSpectrum(principal.AsConst(), principal_values, context);
  options.nroots = 1;
  const auto check_guess = [&](Operator& op, const auto& space, auto seed,
                               auto solution, std::size_t owner_rows,
                               CISpinCSFPreconditioner method) {
    const auto guess_plan = EigenWorkspace(space, options);
    auto storage = guess_plan.Allocate(allocator);
    context.Require(bool(storage));
    SolverWorkspace guess_work(guess_plan, space, storage.Value().Span());
    if constexpr (requires { space.LocalBegin(); }) {
      guess_work.PrepareVectorBank(
          allocator,
          space.BankRequirements(guess_plan.Vectors()).metadata_bytes);
    }
    const auto steady_bytes = op.Bytes();
    EXPECT_GT(op.CSFGuessWorkspaceBytes(kSelected, method), 0U);
    const auto result = op.SolveWithCSFGuessInto(
        space, kSelected, seed, std::span(values).first(1), solution,
        std::span(root_reports).first(1), options, guess_work,
        std::span(diagonal).first(owner_rows), method);
    EXPECT_EQ(op.Bytes(), steady_bytes);
    EXPECT_EQ(result.converged_roots, 1);
    EXPECT_TRUE(root_reports[0].verified);
    EXPECT_LT(root_reports[0].residual, 1e-11);
    EXPECT_NEAR(values[0], lowest, 2e-13);
    if (method == CISpinCSFPreconditioner::kPSpace &&
        result.solve.work.p_calls) {
      auto corrected = result.solve.work.denominator_corrections;
      if constexpr (requires { space.LocalBegin(); }) {
        corrected = context.MaxCount(corrected);
      }
      EXPECT_GT(corrected, 0U);
    }
    std::array<T, kSelected> coefficients{};
    const auto capture = [&](auto tile, std::size_t begin) {
      for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
        const auto it = std::ranges::find(selected, begin + i);
        if (it == selected.end()) {
          EXPECT_EQ(tile.At({i, 0}), T{});
        } else {
          coefficients[it - selected.begin()] = tile.At({i, 0});
        }
      }
    };
    if constexpr (requires { space.LocalBegin(); }) {
      space.WithLocal(space.ReadOnly(seed),
                      [&](auto tile) { capture(tile, space.LocalBegin()); });
      context.Sum(std::span(coefficients));
    } else {
      capture(seed, 0);
    }
    T energy{};
    double norm = 0.;
    for (std::size_t i = 0; i < kSelected; ++i) {
      norm += std::norm(coefficients[i]);
      for (std::size_t j = 0; j < kSelected; ++j) {
        energy +=
            std::conj(coefficients[i]) * principal.At({i, j}) * coefficients[j];
      }
    }
    EXPECT_NEAR(norm, 1., 1e-14);
    EXPECT_LT(std::abs(energy - principal_values[0]), 3e-13);
    if constexpr (Group::kIrrepCount == 1 && requires { space.LocalBegin(); }) {
      if (context.Size() > 1 && method == CISpinCSFPreconditioner::kPSpace) {
        EXPECT_GT(n - 1, context.MaxCount(owner_rows));
        const auto split = op.SolveWithCSFGuessInto(
            space, n - 1, seed, std::span(values).first(1), solution,
            std::span(root_reports).first(1), options, guess_work,
            std::span(diagonal).first(owner_rows), method);
        EXPECT_GT(split.solve.work.p_calls, 0U);
        EXPECT_NEAR(values[0], lowest, 2e-13);
        EXPECT_TRUE(root_reports[0].verified);
        EXPECT_LT(root_reports[0].residual, 1e-11);
      }
    }
  };
  std::array<T, kMaxCSF> local_seed{}, local_solution{};
  const NDArraySpace<T> local_space(n);
  for (const auto method :
       {CISpinCSFPreconditioner::kDiagonal, CISpinCSFPreconditioner::kPSpace}) {
    check_guess(graph, local_space, local_space.Bind(local_seed, 1),
                local_space.Bind(local_solution, 1), n, method);
    check_guess(distributed, geometry, geometry.Slice(gx, 0, 1),
                geometry.Slice(gy, 0, 1), geometry.LocalRows(), method);
  }
}

template <class Group>
static void FillSpinCSFIntegrals(NDArray<CSFScalar, 2> h,
                                 NDArray<CSFScalar, 4> g, const auto& label,
                                 bool symmetric_pairs) {
  using T = CSFScalar;
  const auto factor = [&](std::size_t p, std::size_t q) {
    return T(.03125 * as<double>(p + q + 1),
             symmetric_pairs ? 0. : .015625 * (as<double>(p) - as<double>(q)));
  };
  for (std::size_t p = 0; p < kOrbitals; ++p) {
    for (std::size_t q = 0; q < kOrbitals; ++q) {
      if (label(p) == label(q)) {
        h.At({p, q}) = factor(p, q) + (p == q ? .25 * as<double>(p) - 1. : 0.);
      }
      for (std::size_t r = 0; r < kOrbitals; ++r) {
        for (std::size_t s = 0; s < kOrbitals; ++s) {
          if (Group::Multiply(label(p), label(r)) ==
              Group::Multiply(label(q), label(s))) {
            g.At({p, q, r, s}) = factor(p, q) * factor(r, s);
          }
        }
      }
    }
  }
}

template <class Group>
static void CheckSpinCSF(ExecutionContext& context,
                         std::span<const std::uint16_t> labels,
                         std::size_t electrons, bool symmetric_pairs = false) {
  using T = CSFScalar;
  using Word = CIDeterminantSpace::Word;
  using Operator = CISTPOperator<T, Group, CISpatialHamiltonianView<T>, true>;
  const auto allocator = SystemAllocator();
  constexpr auto kLimit = 2UZ * 1024 * 1024;
  constexpr CISTPOptions kTiles{.spectators = 3, .pair_rows = 4, .roots = 3};
  const auto label = [&](std::size_t p) {
    return labels.empty() ? Group::kIdentity : labels[p % kOrbitals];
  };
  const std::array<std::size_t, kOrbitals> spatial_columns{0, 1, 2, 3};
  const std::array<std::size_t, kModes> full_columns{0, 1, 2, 3, 4, 5, 6, 7};
  const AO2MODataVersion revision{BasisDigest{1}, 1};
  std::array<T, kOrbitals * kOrbitals> h_values{};
  std::array<T, kOrbitals * kOrbitals * kOrbitals * kOrbitals> g_values{};
  const NDArray<T, 2> h(h_values, {kOrbitals, kOrbitals});
  const NDArray<T, 4> g(g_values, {kOrbitals, kOrbitals, kOrbitals, kOrbitals});
  FillSpinCSFIntegrals<Group>(h, g, label, symmetric_pairs);
  const CIHamiltonianView<T> input{
      {{BasisDigest{2}, AoRepresentation::kSpherical, kOrbitals},
       revision,
       revision,
       spatial_columns},
      h.AsConst(),
      g.AsConst(),
      electrons,
      .25,
      CIOrbitalLayout::kInterleavedSpatial};

  std::array<T, kModes * kModes> full_h_values{};
  std::array<T, kModes * kModes * kModes * kModes> full_g_values{};
  const NDArray<T, 2> full_h(full_h_values, {kModes, kModes});
  const NDArray<T, 4> full_g(full_g_values, {kModes, kModes, kModes, kModes});
  for (std::size_t p = 0; p < kModes; ++p) {
    for (std::size_t q = 0; q < kModes; ++q) {
      if (p / kOrbitals != q / kOrbitals) {
        continue;
      }
      full_h.At({p, q}) = h.At({p % kOrbitals, q % kOrbitals});
      for (std::size_t r = 0; r < kModes; ++r) {
        for (std::size_t s = 0; s < kModes; ++s) {
          if (r / kOrbitals == s / kOrbitals) {
            full_g.At({p, q, r, s}) = g.At(
                {p % kOrbitals, q % kOrbitals, r % kOrbitals, s % kOrbitals});
          }
        }
      }
    }
  }
  const CIHamiltonianView<T> full{
      {{BasisDigest{3}, AoRepresentation::kSpherical, kModes},
       revision,
       revision,
       full_columns},
      full_h.AsConst(),
      full_g.AsConst(),
      electrons,
      .25,
      CIOrbitalLayout::kSpinOrbital};
  CIDeterminantOperator oracle(full, allocator, kLimit);
  const auto& colex = oracle.Space();
  const auto ndet = colex.Dimension();
  std::array<Word, kMaxDet> occupations{};
  std::array<std::uint16_t, kMaxDet> irreps{};
  std::array<unsigned, kMaxDet> alpha{};
  for (std::size_t i = 0; i < ndet; ++i) {
    auto& bits = occupations[i];
    colex.UnrankInto(i, std::span(&bits, 1));
    alpha[i] = std::popcount(bits & 0xfU);
    for (std::size_t p = 0; p < kModes; ++p) {
      if (bits & (Word{1} << p)) {
        irreps[i] = Group::Multiply(irreps[i], label(p));
      }
    }
  }
  double max_remote = 0.;
  for (std::uint16_t irrep = 0; irrep < Group::kIrrepCount; ++irrep) {
    const auto ms_count = [&](std::size_t na) {
      std::size_t count = 0;
      for (std::size_t i = 0; i < ndet; ++i) {
        count += alpha[i] == na && irreps[i] == irrep;
      }
      return count;
    };
    const auto minimum_alpha = (electrons + 1) / 2;
    const auto ms_dim = ms_count(minimum_alpha);
    if (!ms_dim) {
      continue;
    }
    std::array<double, kMaxCSF> all_energy{}, ref_energy{};
    std::size_t length = 0;
    for (auto na = minimum_alpha; na <= std::min(electrons, kOrbitals); ++na) {
      const auto twice_spin = 2 * na - electrons;
      const CISpinCSFSelection selection{twice_spin, {labels, irrep}};
      Operator local(input, selection, kTiles, allocator, kLimit);
      const auto n = local.Dimension();
      EXPECT_EQ(n, ms_count(na) - ms_count(na + 1));
      if (!n) {
        continue;
      }
      std::array<T, kMaxDet * kMaxCSF> q_data{}, hq_data{};
      std::array<T, kMaxCSF * kMaxCSF> identity_data{}, sigma_data{};
      const auto q = ArrayColumnMatrix(std::span<T>(q_data), ndet, n);
      const auto hq = ArrayColumnMatrix(std::span<T>(hq_data), ndet, n);
      const auto x = ArrayColumnMatrix(std::span<T>(identity_data), n, n);
      const auto y = ArrayColumnMatrix(std::span<T>(sigma_data), n, n);
      for (std::size_t j = 0; j < n; ++j) {
        x.At({j, j}) = 1.;
        std::array<Word, 1> bits{};
        local.ForBasisDeterminants(j, bits,
                                   [&](std::span<const Word> d, double w) {
                                     const auto i = colex.Rank(d);
                                     EXPECT_EQ(alpha[i], na);
                                     EXPECT_EQ(irreps[i], irrep);
                                     q.At({i, j}) = w;
                                   });
        // For M=S, S_+ must annihilate the state. Evaluate the fermionic
        // excitation directly in the blocked determinant convention.
        std::array<T, kMaxDet> raised{};
        for (std::size_t i = 0; i < ndet; ++i) {
          const auto d = occupations[i];
          for (std::size_t p = 0; p < kOrbitals; ++p) {
            const Word a = Word{1} << p, b = a << kOrbitals;
            if (!(d & b) || (d & a)) {
              continue;
            }
            const Word dest = d ^ a ^ b;
            const auto crossed = std::popcount(d & (b - 2 * a));
            raised[colex.Rank(std::span(&dest, 1))] +=
                (crossed % 2 ? -1. : 1.) * q.At({i, j});
          }
        }
        for (auto value : raised) {
          EXPECT_LT(std::abs(value), 3e-14);
        }
      }
      oracle.ApplyBlock(q.AsConst(), hq);
      local.ApplyBlock(x.AsConst(), y);
      auto graph_options = kTiles;
      graph_options.csf_sigma = CISpinCSFSigma::kGraph;
      graph_options.pair_rows = kOrbitals * kOrbitals;
      graph_options.cached_link_bytes = 64UZ * 1024;
      Operator graph(input, selection, graph_options, allocator, kLimit);
      std::array<T, kMaxCSF * kMaxCSF> graph_data{};
      const auto graph_y = ArrayColumnMatrix(std::span<T>(graph_data), n, n);
      graph.ApplyBlock(x.AsConst(), graph_y);
      EXPECT_EQ(graph.CachedLinkBytes() != 0, electrons != 0);
      const auto check_projection = [&](Operator& op) {
        const auto m = std::min(n, 3UZ);
        const std::array<std::size_t, 3> addresses{0, 1, n - 1};
        const auto selected = std::span(addresses).first(m);
        std::array<T, 9> projected_data{};
        const NDArray<T, 2> projected(projected_data, {m, m});
        auto panel = AllocateSolverBuffer<T>(
            allocator, op.CSFProjectedWorkspaceElements(m));
        op.CSFProjectedMatrixInto(selected, projected, panel.Span());
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) {
            EXPECT_LT(std::abs(projected.At({i, j}) -
                               y.At({selected[i], selected[j]})),
                      7e-14);
          }
        }
        if (panel.Size()) {
          EXPECT_THROW(op.CSFProjectedMatrixInto(selected, projected,
                                                 panel.Span().first(0)),
                       ArrayError);
        }
        if (m == 3) {
          const std::array<std::size_t, 3> duplicate{0, 0, n - 1};
          EXPECT_THROW(
              op.CSFProjectedMatrixInto(duplicate, projected, panel.Span()),
              ArrayError);
        }
      };
      check_projection(graph);
      std::array<double, kMaxCSF> diagonal{};
      local.DiagonalInto({std::span(diagonal).first(n), {n}});
      for (std::size_t j = 0; j < n; ++j) {
        EXPECT_NEAR(diagonal[j], std::real(y.At({j, j})), 7e-14);
        for (std::size_t i = 0; i < ndet; ++i) {
          T mapped{};
          for (std::size_t k = 0; k < n; ++k) {
            mapped += q.At({i, k}) * y.At({k, j});
          }
          EXPECT_LT(std::abs(mapped - hq.At({i, j})), 7e-14);
        }
        for (std::size_t i = 0; i < n; ++i) {
          EXPECT_LT(std::abs(graph_y.At({i, j}) - y.At({i, j})), 7e-14);
          T overlap{};
          for (std::size_t k = 0; k < ndet; ++k) {
            overlap += std::conj(q.At({k, i})) * q.At({k, j});
          }
          EXPECT_LT(std::abs(overlap - T(i == j)), 3e-14);
        }
      }
      if (electrons == 4 && twice_spin == 0 && irrep == 0) {
        auto paged_options = graph_options;
        paged_options.cached_link_bytes = 0;
        paged_options.pair_rows = kTiles.pair_rows;
        paged_options.roots = 2;
        Operator unstaged(input, selection, paged_options, allocator, kLimit);
        constexpr auto kPackedLinkBytes =
            2 * sizeof(std::uint32_t) + sizeof(double);
        for (auto bytes : {kPackedLinkBytes, 128UZ, 4096UZ}) {
          paged_options.csf_page_link_bytes = bytes;
          Operator paged(input, selection, paged_options, allocator, kLimit);
          EXPECT_EQ(paged.CachedLinkBytes(), 0);
          EXPECT_EQ(paged.Bytes() - unstaged.Bytes(), bytes);
          paged.ApplyBlock(x.AsConst(), graph_y);
          for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
              EXPECT_LT(std::abs(graph_y.At({i, j}) - y.At({i, j})), 7e-14);
            }
          }
        }
      }
      // Independent fermionic operator in the alpha-then-beta determinant
      // order. Include bra sectors reached by non-identity orbital charges.
      for (std::uint16_t target = 0; target < Group::kIrrepCount; ++target) {
        Operator destination(input, {twice_spin, {labels, target}}, kTiles,
                             allocator, kLimit);
        for (std::size_t j = 0; j < n; ++j) {
          for (std::size_t p = 0; p < kOrbitals; ++p) {
            for (std::size_t r = 0; r < kOrbitals; ++r) {
              std::array<T, kMaxDet> excited{};
              for (std::size_t det = 0; det < ndet; ++det) {
                if (q.At({det, j}) == T{}) {
                  continue;
                }
                for (auto spin : {0UZ, kOrbitals}) {
                  const Word remove = Word{1} << (r + spin);
                  const Word insert = Word{1} << (p + spin);
                  const auto ket = occupations[det];
                  if (!(ket & remove) || ((ket ^ remove) & insert)) {
                    continue;
                  }
                  const auto middle = ket ^ remove;
                  const auto bra = middle | insert;
                  const auto odd = (std::popcount(ket & (remove - 1)) +
                                    std::popcount(middle & (insert - 1))) %
                                   2;
                  excited[colex.Rank(std::span(&bra, 1))] +=
                      (odd ? -1. : 1.) * q.At({det, j});
                }
              }
              std::array<double, kMaxCSF> graph{};
              local.ForBasisGenerator(j, p, r, destination,
                                      [&](std::size_t row, double weight) {
                                        EXPECT_LT(row, destination.Dimension());
                                        graph[row] += weight;
                                      });
              for (std::size_t row = 0; row < destination.Dimension(); ++row) {
                std::array<Word, 1> bits{};
                T reference{};
                destination.ForBasisDeterminants(
                    row, bits, [&](std::span<const Word> det, double weight) {
                      reference += weight * excited[colex.Rank(det)];
                    });
                EXPECT_LT(std::abs(T(graph[row]) - reference), 1e-14)
                    << "E(" << p << "," << r << ") ket " << j << " bra " << row
                    << " irreps " << irrep << " -> " << target << " twice spin "
                    << twice_spin << " graph " << graph[row] << " reference "
                    << reference;
              }
            }
          }
        }
      }
      context.Require(length + n <= ms_dim);
      SpinCSFDenseSpectrum(y.AsConst(),
                           std::span(all_energy).subspan(length, n), context);
      length += n;

      graph_options.cached_link_bytes = (twice_spin || irrep) ? 0 : 256;
      graph_options.csf_page_link_bytes = irrep ? 128 : 4096;
      graph_options.roots = 2;
      const bool cross_node_singlet =
          Group::kIrrepCount == 4 && twice_spin == 0 &&
          context.Size() > context.NodeSize() &&
          context.Policy().transfer_bytes == 2 * sizeof(T);
      const bool shared_node_singlet =
          Group::kIrrepCount == 1 && twice_spin == 0 && context.Size() > 1 &&
          context.NodeSize() == context.Size() && n > kOrbitals * kOrbitals;
      if (cross_node_singlet) {
        // One row and two root slots admit masks and spare room for two rows.
        graph_options.spectators = 1;
        graph_options.cached_link_bytes = 64UZ * 1024;
      }
      if (shared_node_singlet) {
        graph_options.spectators = graph_options.roots = 1;
        graph_options.cached_link_bytes = 64UZ * 1024;
      }
      Operator distributed(input, selection, graph_options, allocator, kLimit,
                           &context);
      check_projection(distributed);
      EXPECT_LE(distributed.CachedLinkBytes(), graph_options.cached_link_bytes);
      const auto& geometry = distributed.DistributedSpace();
      auto xb = geometry.MakeBank(n, allocator),
           yb = geometry.MakeBank(n, allocator);
      const auto gx = geometry.Bind(xb), gy = geometry.Bind(yb);
      geometry.WithLocal(gx, [&](auto tile) {
        FillInto(tile, T{});
        for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
          tile.At({i, geometry.LocalBegin() + i}) = 1.;
        }
      });
      geometry.WithLocal(geometry.ReadOnly(gx), [&](auto tile) {
        ApplySparseFixtureBlock(distributed, tile, gy, allocator);
      });
      geometry.WithLocal(gy, [&](auto tile) {
        for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
          const auto row = geometry.LocalBegin() + i;
          for (std::size_t j = 0; j < n; ++j) {
            EXPECT_LT(std::abs(tile.At({i, j}) - y.At({row, j})), 7e-14);
            if (j < geometry.LocalBegin() ||
                j >= geometry.LocalBegin() + tile.shape()[0]) {
              max_remote = std::max(max_remote, std::abs(tile.At({i, j})));
            }
          }
        }
      });
      if (cross_node_singlet || shared_node_singlet) {
        const auto check_dense = [&](Operator& op, auto in, auto out) {
          const auto& space = op.DistributedSpace();
          op.ApplyBlock(space.ReadOnly(in), out);
          space.WithLocal(out, [&](auto tile) {
            for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                EXPECT_LT(std::abs(tile.At({i, j}) -
                                   y.At({space.LocalBegin() + i, j})),
                          7e-14);
              }
            }
          });
        };
        check_dense(distributed, gx, gy);
        if (shared_node_singlet &&
            context.Policy().transfer_bytes == 2 * sizeof(T)) {
          // In this C1 fixture one work panel has one lane and all channels.
          constexpr auto panel_bytes = kOrbitals * kOrbitals * sizeof(T);
          const auto basic_window =
              (context.Rank() == 0 ? 2 : 1) * panel_bytes +
              as<std::size_t>(context.Size()) * sizeof(T*);
          for (const auto spare : {0UZ, basic_window}) {
            Operator limited(input, selection, graph_options, allocator,
                             distributed.Bytes() + spare, &context);
            EXPECT_EQ(limited.Bytes(), distributed.Bytes());
            EXPECT_EQ(limited.CachedLinkBytes(), distributed.CachedLinkBytes());
            const auto& space = limited.DistributedSpace();
            auto trial_bank = space.MakeBank(n, allocator);
            auto image_bank = space.MakeBank(n, allocator);
            const auto trial = space.Bind(trial_bank);
            const auto image = space.Bind(image_bank);
            space.WithLocal(trial, [&](auto tile) {
              FillInto(tile, T{});
              for (std::size_t i = 0; i < space.LocalRows(); ++i) {
                tile.At({i, space.LocalBegin() + i}) = T{1};
              }
            });
            check_dense(limited, trial, image);
            check_dense(limited, trial, image);
          }
        }
        if (cross_node_singlet && irrep == 0) {
          auto paging = graph_options;
          paging.cached_link_bytes = 0;
          for (auto scratch : {0UZ, 16UZ, 4096UZ}) {
            paging.csf_page_link_bytes = scratch;
            Operator paged(input, selection, paging, allocator, kLimit,
                           &context);
            const auto& space = paged.DistributedSpace();
            auto trial_bank = space.MakeBank(n, allocator);
            auto image_bank = space.MakeBank(n, allocator);
            const auto trial = space.Bind(trial_bank);
            const auto image = space.Bind(image_bank);
            space.WithLocal(trial, [&](auto tile) {
              FillInto(tile, T{});
              for (std::size_t i = 0; i < space.LocalRows(); ++i) {
                tile.At({i, space.LocalBegin() + i}) = T(1);
              }
            });
            paged.ApplyBlock(space.ReadOnly(trial), image);
            EXPECT_EQ(paged.CachedLinkBytes(), 0);
            space.WithLocal(image, [&](auto tile) {
              for (std::size_t i = 0; i < space.LocalRows(); ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                  EXPECT_LT(std::abs(tile.At({i, j}) -
                                     y.At({space.LocalBegin() + i, j})),
                            7e-14);
                }
              }
            });
          }
        }
      }
      if (electrons == 4 && twice_spin == 0 && irrep == 0) {
        EigenSolverOptions options;
        options.nroots = n;
        options.tolerance = {1e-11, 0.};
        options.restart_keep = n;
        options.orthogonalization.method = GramSchmidt::kCgs2;
        const auto plan = EigenWorkspace(geometry, options);
        auto memory = plan.Allocate(allocator);
        context.Require(bool(memory));
        SolverWorkspace workspace(plan, geometry, memory.Value().Span());
        workspace.PrepareVectorBank(
            allocator,
            geometry.BankRequirements(plan.Vectors()).metadata_bytes);
        std::array<double, kMaxCSF> values{};
        std::array<EigenRootReport, kMaxCSF> root_reports{};
        const auto report = distributed.SolveInto(
            geometry.ReadOnly(gx), std::span(values).first(n), gy,
            std::span(root_reports).first(n), options, workspace,
            std::span(diagonal).first(geometry.LocalRows()));
        EXPECT_EQ(report.converged_roots, n);
        for (std::size_t i = 0; i < n; ++i) {
          EXPECT_NEAR(values[i], all_energy[length - n + i], 2e-13);
          EXPECT_TRUE(root_reports[i].verified);
          EXPECT_LT(root_reports[i].residual, 1e-11);
        }
        if constexpr (Group::kOrder == 4) {
          if (symmetric_pairs) {
            std::array<double, h_values.size()> real_h{};
            std::array<double, g_values.size()> real_g{};
            const auto real = [](T value) { return value.real(); };
            std::ranges::transform(h_values, real_h.begin(), real);
            std::ranges::transform(g_values, real_g.begin(), real);
            const CIHamiltonianView<double> real_input{
                input.identity,
                {real_h, {kOrbitals, kOrbitals}},
                {real_g, {kOrbitals, kOrbitals, kOrbitals, kOrbitals}},
                input.electrons,
                input.core_energy,
                input.layout};
            CISTPOperator<double, Group, CISpatialHamiltonianView<double>, true>
                direct(real_input, selection, graph_options, allocator, kLimit,
                       &context);
            const auto& space = direct.DistributedSpace();
            auto seed_bank = space.MakeBank(n, allocator);
            auto result_bank = space.MakeBank(n, allocator);
            const auto seed = space.Bind(seed_bank),
                       result = space.Bind(result_bank);
            space.WithLocal(seed, [&](auto block) {
              FillInto(block, 0.);
              for (auto i = 0UZ; i < space.LocalRows(); ++i) {
                block.At({i, space.LocalBegin() + i}) = 1.;
              }
            });
            const auto direct_plan = EigenWorkspace(space, options);
            auto backing = direct_plan.Allocate(allocator);
            context.Require(bool(backing));
            SolverWorkspace direct_work(direct_plan, space,
                                        backing.Value().Span());
            direct_work.PrepareVectorBank(
                allocator,
                space.BankRequirements(direct_plan.Vectors()).metadata_bytes);
            const auto persistent_bytes = direct.Bytes();
            // Four electrons in eight modes give 16 singles and 36 doubles.
            constexpr auto kColumnsOnly =
                kMaxDet * (53 * (sizeof(std::size_t) + sizeof(double)) +
                           sizeof(std::size_t));
            for (const auto cache_limit : {1UZ, kColumnsOnly, 128UZ * 1024}) {
              const auto result_report = direct.SolveDeterminantInto(
                  space.ReadOnly(seed), std::span(values).first(n), result,
                  std::span(root_reports).first(n), options, direct_work,
                  std::span(diagonal).first(space.LocalRows()), cache_limit);
              EXPECT_EQ(result_report.converged_roots, n);
              EXPECT_EQ(direct.Bytes(), persistent_bytes);
              for (auto i = 0UZ; i < n; ++i) {
                EXPECT_NEAR(values[i], all_energy[length - n + i], 2e-13);
                EXPECT_TRUE(root_reports[i].verified);
                EXPECT_LT(root_reports[i].residual, 1e-11);
              }
            }
          }
        }
        if (n > 3) {
          CheckSpinCSFGuesses<Group>(context, local, graph, distributed, gx, gy,
                                     y, all_energy[length - n], options);
        }
      }
    }
    EXPECT_EQ(length, ms_dim);
    std::array<T, kMaxDet * kMaxCSF> ref_input{}, ref_output{};
    const auto rx = ArrayColumnMatrix(std::span<T>(ref_input), ndet, ms_dim);
    const auto ry = ArrayColumnMatrix(std::span<T>(ref_output), ndet, ms_dim);
    std::array<std::size_t, kMaxCSF> selected{};
    std::size_t j = 0;
    for (std::size_t i = 0; i < ndet; ++i) {
      if (alpha[i] == minimum_alpha && irreps[i] == irrep) {
        selected[j] = i;
        rx.At({i, j++}) = 1.;
      }
    }
    oracle.ApplyBlock(rx.AsConst(), ry);
    std::array<T, kMaxCSF * kMaxCSF> ref_matrix{};
    const auto ref =
        ArrayColumnMatrix(std::span<T>(ref_matrix), ms_dim, ms_dim);
    for (std::size_t i = 0; i < ms_dim; ++i) {
      for (std::size_t k = 0; k < ms_dim; ++k) {
        ref.At({i, k}) = ry.At({selected[i], k});
      }
    }
    SpinCSFDenseSpectrum(ref.AsConst(), std::span(ref_energy).first(ms_dim),
                         context);
    std::ranges::sort(std::span(all_energy).first(ms_dim));
    for (std::size_t i = 0; i < ms_dim; ++i) {
      EXPECT_NEAR(all_energy[i], ref_energy[i], 2e-13);
    }
  }
  if (context.Size() > 1 && (electrons == 3 || electrons == 4)) {
    EXPECT_GT(context.Max(max_remote), 1e-5);
  }
  const CISpinCSFSelection invalid{(electrons + 1) % 2, {labels, 0}};
  EXPECT_THROW(Operator(input, invalid, kTiles, allocator, kLimit), ArrayError);
}

static void CheckFrozenSpinCSF(ExecutionContext& context,
                               bool limit_cache_to_links = false) {
  using T = CSFScalar;
  using Group = PointGroupTable<PointGroup::kCi>;
  using Op = CISTPOperator<T, Group, CISpatialHamiltonianView<T>, true>;
  using Word = CIDeterminantSpace::Word;
  constexpr std::size_t kFull = 5, kActive = 3, kFullRows = 210, kRows = 4;
  constexpr auto kLimit = 2UZ * 1024 * 1024;
  const std::array<std::size_t, kFull> columns{4, 0, 3, 1, 5};
  const std::array<std::uint16_t, kFull> labels{0, 0, 1, 1, 0};
  const AO2MODataVersion version{BasisDigest{1}, 1};
  const auto allocator = SystemAllocator();
  std::array<T, kFull * kFull> h_memory{};
  std::array<T, kFull * kFull * kFull * kFull> g_memory{};
  const NDArray<T, 2> h(h_memory, {kFull, kFull});
  const NDArray<T, 4> g(g_memory, {kFull, kFull, kFull, kFull});
  const auto factor = [](std::size_t p, std::size_t q) {
    return T(.03 * as<double>((p + q + 1)),
             .02 * (as<double>(p) - as<double>(q)));
  };
  for (std::size_t p = 0; p < kFull; ++p) {
    for (std::size_t q = 0; q < kFull; ++q) {
      if (labels[p] == labels[q]) {
        h.At({p, q}) = factor(p, q) - (p == q ? .7 : 0.);
      }
      for (std::size_t r = 0; r < kFull; ++r) {
        for (std::size_t s = 0; s < kFull; ++s) {
          if (Group::Multiply(labels[p], labels[q]) ==
              Group::Multiply(labels[r], labels[s])) {
            g.At({p, q, r, s}) = factor(p, q) * factor(r, s);
          }
        }
      }
    }
  }
  const CIHamiltonianView<T> full{
      {{BasisDigest{2}, AoRepresentation::kSpherical, 6},
       version,
       version,
       columns},
      h.AsConst(),
      g.AsConst(),
      6,
      .25,
      CIOrbitalLayout::kInterleavedSpatial};
  std::array<T, kActive * kActive> one_memory{};
  const NDArray<T, 2> one(one_memory, {kActive, kActive});
  const auto active = FreezeRestrictedCIInto(full, one);
  EXPECT_EQ(active.electrons, 2);
  EXPECT_TRUE(std::ranges::equal(active.identity.columns,
                                 std::span(columns).first(kActive)));
  EXPECT_TRUE(std::ranges::equal(active.identity.frozen_columns,
                                 std::span(columns).subspan(kActive)));
  EXPECT_EQ(active.chemists.data(), full.chemists.data());
  EXPECT_NE(std::imag(active.one_body.At({0, 1})), 0.);
  EXPECT_NO_THROW(active.Validate());
  EXPECT_THROW(FreezeRestrictedCIInto(active, one), ArrayError);
  const auto prefix = NDArraySlice::Range(0, kActive);
  EXPECT_THROW(
      FreezeRestrictedCIInto(full, h.SliceAxis(0, prefix).SliceAxis(1, prefix)),
      ArrayError);
  auto too_few_electrons = full;
  too_few_electrons.electrons = 3;
  EXPECT_THROW(FreezeRestrictedCIInto(too_few_electrons, one), ArrayError);
  auto overlapping_columns = active;
  overlapping_columns.identity.frozen_columns = std::span(columns).first(1);
  EXPECT_THROW(overlapping_columns.Validate(), ArrayError);

  const CISpinCSFSelection sector{0,
                                  {std::span(labels).first(kActive), 0,
                                   std::span(labels).subspan(kActive)}};
  CISTPOptions options{.spectators = 2,
                       .pair_rows = 2,
                       .roots = 3,
                       .cached_link_bytes = 64UZ * 1024,
                       .csf_sigma = CISpinCSFSigma::kGraph};
  if (limit_cache_to_links) {
    Op prepared(active, sector, options, allocator, kLimit, &context);
    options.cached_link_bytes = context.MaxCount(prepared.CachedLinkBytes());
  }
  EXPECT_THROW(Op(active, {0, {sector.symmetry.active_labels, 0}}, options,
                  allocator, kLimit, &context),
               ArrayError);
  Op local(active, sector, options, allocator, kLimit);
  Op mpi(active, sector, options, allocator, kLimit, &context);
  EXPECT_EQ(local.ActiveIrrep(), 0);
  context.Require(local.Dimension() == kRows && mpi.Dimension() == kRows);
  const std::array<std::uint16_t, 2 * kActive> spin_labels{0, 0, 0, 0, 1, 1};
  const std::array<std::size_t, 2> widths{kActive, kActive};
  CISTPOperator<T, Group> spin(
      active, widths, {spin_labels, 0, sector.symmetry.frozen_labels},
      {.spectators = 2, .pair_rows = 2}, allocator, kLimit);
  EXPECT_EQ(spin.ActiveIrrep(), 0);

  CIDeterminantOperator oracle(full, allocator, kLimit);
  ASSERT_EQ(oracle.Space().Dimension(), kFullRows);
  std::array<T, kFullRows * kRows> csfs{}, action{};
  const NDArray<T, 2> q(csfs, {kFullRows, kRows});
  const NDArray<T, 2> hq(action, {kFullRows, kRows});
  for (std::size_t row = 0; row < kRows; ++row) {
    std::array<Word, 1> bits{};
    local.ForBasisDeterminants(row, bits, [&](auto active_bits, double weight) {
      // The oracle is interleaved. The core operators are appended after
      // the active creation sequence and the CSF uses alpha-then-beta order.
      Word full_bits = 0b1111UL << (2 * kActive);
      bool beta_before = false, odd = false;
      for (std::size_t p = 0; p < kActive; ++p) {
        const bool alpha = (active_bits[0] >> p) & 1;
        const bool beta = (active_bits[0] >> (p + kActive)) & 1;
        odd ^= alpha && beta_before;
        beta_before ^= beta;
        full_bits |= (as<Word>(alpha) | (as<Word>(beta) << 1)) << (2 * p);
      }
      q.At({oracle.Space().Rank(std::span(&full_bits, 1)), row}) =
          odd ? -weight : weight;
    });
  }
  oracle.ApplyBlock(q.AsConst(), hq);
  std::array<T, kRows * kRows> reference{}, guesses{}, results{};
  const NDArray<T, 2> expected(reference, {kRows, kRows});
  const NDArray<T, 2> x(guesses, {kRows, kRows});
  const NDArray<T, 2> y(results, {kRows, kRows});
  MatmulInto(q.Adjoint(), hq.AsConst(), expected);
  for (std::size_t i = 0; i < kRows; ++i) {
    x.At({i, i}) = 1.;
  }
  local.ApplyBlock(x.AsConst(), y);
  std::array<T, kRows> state{1.};
  const NDArray<const T, 1> coefficients(state, {kRows});
  std::array<T, kActive * kActive> density1{};
  std::array<T, kActive * kActive * kActive * kActive> density2{};
  local.SpinFreeRDMInto(coefficients, coefficients,
                        {density1, {kActive, kActive}},
                        {density2, {kActive, kActive, kActive, kActive}});
  local.ApplyBlock(x.AsConst(), y);
  for (std::size_t i = 0; i < kRows; ++i) {
    for (std::size_t j = 0; j < kRows; ++j) {
      EXPECT_LT(std::abs(y.At({i, j}) - expected.At({i, j})), 1e-13);
    }
  }
  {
    Op tiled(active, sector, options, allocator, local.Bytes());
    EXPECT_LT(tiled.Bytes(), local.Bytes());
    tiled.ApplyBlock(x.AsConst(), y);
    for (std::size_t i = 0; i < kRows; ++i) {
      for (std::size_t j = 0; j < kRows; ++j) {
        EXPECT_LT(std::abs(y.At({i, j}) - expected.At({i, j})), 1e-13);
      }
    }
  }
  std::array<T, 2 * kRows> strided_input{}, strided_output{};
  const NDArray<T, 2> reversed_rows(strided_input, {kRows, 2}, {-1, kRows},
                                    kRows - 1);
  const NDArray<T, 2> reversed_roots(strided_output, {kRows, 2}, {2, -1}, 1);
  for (std::size_t i = 0; i < kRows; ++i) {
    reversed_rows.At({i, 0}) = T(.2, .3 * as<double>((i + 1)));
    reversed_rows.At({i, 1}) = T(.1 * as<double>((i + 1)), -.4);
  }
  const auto conjugated = reversed_rows.AsConst().Conjugate();
  local.ApplyBlock(conjugated, reversed_roots);
  for (std::size_t i = 0; i < kRows; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      T value{};
      for (std::size_t k = 0; k < kRows; ++k) {
        value += expected.At({i, k}) * conjugated.At({k, j});
      }
      EXPECT_LT(std::abs(reversed_roots.At({i, j}) - value), 1e-13);
    }
  }
  const auto& geometry = mpi.DistributedSpace();
  auto from = geometry.MakeBank(kRows, allocator);
  auto to = geometry.MakeBank(kRows, allocator);
  const auto in = geometry.Bind(from), out = geometry.Bind(to);
  geometry.WithLocal(in, [&](auto tile) {
    FillInto(tile, T{});
    for (std::size_t i = 0; i < geometry.LocalRows(); ++i) {
      tile.At({i, geometry.LocalBegin() + i}) = 1.;
    }
  });
  // Two active roots leave room in the panel for additional intermediate rows.
  for (std::size_t column = 0; column < kRows; column += 2) {
    mpi.ApplyBlock(geometry.ReadOnly(geometry.Slice(in, column, 2)),
                   geometry.Slice(out, column, 2));
  }
  const auto check_output = [&] {
    geometry.WithLocal(out, [&](auto tile) {
      for (std::size_t i = 0; i < geometry.LocalRows(); ++i) {
        for (std::size_t j = 0; j < kRows; ++j) {
          EXPECT_LT(std::abs(tile.At({i, j}) -
                             expected.At({geometry.LocalBegin() + i, j})),
                    1e-13);
        }
      }
    });
  };
  check_output();
  mpi.ApplyBlock(geometry.ReadOnly(in), out);
  check_output();

  // Only the first owner has input. Every owner still scatters its output.
  const std::array<std::size_t, 1> sparse_row{0};
  const std::array<T, 1> sparse_value{T(.4, .2)};
  const std::size_t owned = geometry.LocalBegin() == 0 && geometry.LocalRows();
  const std::array<std::size_t, 3> offsets{0, owned, owned};
  const auto sparse_output = geometry.Slice(out, 0, 2);
  mpi.ApplySparseBlock({offsets, std::span(sparse_row).first(owned),
                        std::span(sparse_value).first(owned)},
                       sparse_output, {});
  geometry.WithLocal(sparse_output, [&](auto tile) {
    for (std::size_t i = 0; i < geometry.LocalRows(); ++i) {
      EXPECT_LT(std::abs(tile.At({i, 0}) -
                         expected.At({geometry.LocalBegin() + i, 0}) *
                             sparse_value[0]),
                1e-13);
      EXPECT_EQ(tile.At({i, 1}), T{});
    }
  });
  const std::array<std::size_t, 3> empty_offsets{};
  mpi.ApplySparseBlock({empty_offsets, {}, {}}, sparse_output, {});
  geometry.WithLocal(sparse_output, [&](auto tile) {
    for (std::size_t i = 0; i < geometry.LocalRows(); ++i) {
      EXPECT_EQ(tile.At({i, 0}), T{});
      EXPECT_EQ(tile.At({i, 1}), T{});
    }
  });
}

static void CheckSpinCSFDRTAcrossOccupationWords() {
  using Group = PointGroupTable<PointGroup::kC1>;
  using Word = CIDeterminantSpace::Word;
  constexpr auto kSites = 65UZ;
  const auto allocator = SystemAllocator();
  using Ci = PointGroupTable<PointGroup::kCi>;
  const CISpinCSFSpace<Ci> vacuum(0, 0, 0, {}, 0, allocator);
  const CISpinCSFSpace<Ci> odd_vacuum(0, 0, 0, {}, 1, allocator);
  EXPECT_EQ(vacuum.Dimension(), 1);
  EXPECT_EQ(odd_vacuum.Dimension(), 0);
  CISpinCSFSpace<Group> space(kSites, 1, 1, {}, 0, allocator);
  ASSERT_EQ(space.Dimension(), kSites);
  for (std::size_t row = 0; row < kSites; ++row) {
    std::array<CISpinStep, kSites> path{};
    std::array<Word, 3> bits{};
    space.PathInto(row, path);
    EXPECT_EQ(path[kSites - 1 - row], CISpinStep::kRaise);
    space.ForDeterminants(row, bits, [&](std::span<const Word> det, double w) {
      EXPECT_EQ(w, 1.);
      EXPECT_EQ(CIDeterminantSpace::NextMode(det, 2 * kSites, 0, true),
                kSites - 1 - row);
      std::size_t entries = 0;
      space.ForCSFs(det, [&](std::size_t address, double v) {
        EXPECT_EQ(address, row);
        EXPECT_EQ(v, 1.);
        ++entries;
      });
      EXPECT_EQ(entries, 1);
    });
  }
  std::size_t graph_entries = 0;
  space.ForGenerator(kSites - 1, kSites - 1, 0, space,
                     [&](std::size_t destination, double value) {
                       EXPECT_EQ(destination, 0U);
                       EXPECT_EQ(value, 1.);
                       ++graph_entries;
                     });
  EXPECT_EQ(graph_entries, 1U);

  const std::array<std::array<std::size_t, 2>, 3> channels{
      {{0, kSites - 1}, {0, 0}, {0, kSites - 2}}};
  std::size_t owned_entries = 0;
  const auto emit = [&](std::size_t channel, std::size_t address,
                        double value) {
    EXPECT_EQ(channel, 2);
    EXPECT_EQ(address, 1);
    EXPECT_EQ(value, 1.);
    ++owned_entries;
  };
  space.ForGenerators<true>(kSites - 1, channels, space, 1, 2, emit);
  space.ForGenerators<true>(kSites - 1, channels, space, 2, 2, emit);
  EXPECT_EQ(owned_entries, 1U);
  EXPECT_THROW(space.ForGenerators<true>(kSites - 1, channels, space, kSites,
                                         kSites + 1, emit),
               ArrayError);

  std::array<std::uint16_t, kSites> labels{};
  labels.back() = 1;
  CISpinCSFSpace<Ci> even(kSites, 1, 1, labels, 0, allocator);
  CISpinCSFSpace<Ci> odd(kSites, 1, 1, labels, 1, allocator);
  const std::array<std::array<std::size_t, 2>, 1> cross{{{kSites - 1, 0}}};
  std::size_t cross_entries = 0;
  const auto emit_cross = [&](std::size_t channel, std::size_t address,
                              double weight) {
    EXPECT_EQ(channel, 0U);
    EXPECT_EQ(address, even.Dimension() - 1);
    EXPECT_EQ(weight, 1.);
    ++cross_entries;
  };
  odd.ForGenerators<true>(0, cross, even, 0, even.Dimension() - 1, emit_cross);
  EXPECT_EQ(cross_entries, 0U);
  odd.ForGenerators<true>(0, cross, even, even.Dimension() - 1,
                          even.Dimension(), emit_cross);
  EXPECT_EQ(cross_entries, 1U);

  for (const auto orbitals : {kSites - 1, kSites}) {
    CISpinCSFSpace<Group> triplet(orbitals, 2, 2, {}, 0, allocator);
    const auto row = triplet.Dimension() - orbitals + 1;
    std::array<CISpinStep, kSites> path{};
    triplet.PathInto(row, std::span(path).first(orbitals));
    ASSERT_EQ(path.front(), CISpinStep::kRaise);
    ASSERT_EQ(path[orbitals - 1], CISpinStep::kRaise);
    const std::array<std::array<std::size_t, 2>, 3> pairs{
        {{0, orbitals - 1}, {0, 1}, {0, 0}}};
    std::array<std::byte, pairs.size()> support{};
    triplet.GeneratorOutputSupportInto(row, pairs, support);
    EXPECT_EQ(support, (std::array{std::byte{0}, std::byte{1}, std::byte{1}}));
    triplet.GeneratorOutputSupportInto(row, pairs, support, true);
    EXPECT_EQ(support, (std::array{std::byte{0}, std::byte{1}, std::byte{1}}));
  }
}

static void CheckSpinCSFLinkCacheUsesWidthCheckedAddresses() {
  using Group = PointGroupTable<PointGroup::kC1>;
  const auto allocator = SystemAllocator();
  constexpr auto kCompactBytes = 2 * sizeof(std::uint32_t) + sizeof(double);
  const auto cached = [&](std::size_t orbitals, std::size_t electrons,
                          std::size_t byte_budget, std::size_t first = 0,
                          std::size_t rows = std::dynamic_extent) {
    CISpinCSFSpace<Group> space(orbitals, electrons, electrons % 2, {}, 0,
                                allocator);
    const auto square = orbitals * orbitals;
    auto h = AllocateSolverBuffer<double>(allocator, square);
    auto g = AllocateSolverBuffer<double>(allocator, square * square);
    const NDArray<double, 2> one(h.Span(), {orbitals, orbitals});
    for (std::size_t p = 0; p < orbitals; ++p) {
      for (std::size_t q = 0; q < orbitals; ++q) {
        one.At({p, q}) = as<double>((p + 1) * (q + 1));
      }
    }
    const NDArray<const double, 4> eri(
        g.Span(), {orbitals, orbitals, orbitals, orbitals});
    const CISpatialHamiltonianView<double> input{
        {}, {one.AsConst(), one.AsConst()}, {eri, eri}, eri, electrons, 0.};
    CISpinGraphSigma<double, Group> graph(input, space, {}, 0, electrons % 2, 1,
                                          1, 1, allocator);
    graph.PrepareOwner(first,
                       rows == std::dynamic_extent ? space.Dimension() : rows,
                       byte_budget, allocator);
    graph.PrepareSigmaLayout(allocator, nullptr);
    if (orbitals == 3 && rows == std::dynamic_extent) {
      EXPECT_EQ(graph.ProjectedWorkspaceElements(1), 6);
      std::array<double, 9> result{};
      const NDArray<double, 2> output(result, {3, 3});
      BudgetAllocator<true> budget(allocator);
      graph.AddInto(
          output, [](auto row, auto root) { return double(row == root); },
          nullptr, budget);
      for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
          // The one-electron CSFs are ordered from the last orbital to the
          // first.
          EXPECT_DOUBLE_EQ(output.At({i, j}), double((3 - i) * (3 - j)));
        }
      }
    }
    return graph.CachedLinkBytes();
  };

  // One electron links every intermediate orbital to all three owner rows.
  constexpr auto kIndexedBytes = sizeof(std::uint32_t) + sizeof(double);
  constexpr auto kFullBudget = 9 * kIndexedBytes + 4 * sizeof(std::uint32_t);
  EXPECT_EQ(cached(3, 1, 9 * kCompactBytes), 9 * kCompactBytes);
  EXPECT_EQ(cached(3, 1, kFullBudget), kFullBudget);
  EXPECT_EQ(cached(3, 1, kFullBudget - 1), 6 * kCompactBytes);
  EXPECT_EQ(cached(3, 1, 3 * kCompactBytes, 1, 1), 3 * kCompactBytes);
  EXPECT_EQ(cached(3, 1, 2 * kCompactBytes, 1, 1), 2 * kCompactBytes);
  EXPECT_EQ(cached(3, 1, kFullBudget, 1, 1), 3 * kCompactBytes);

  if constexpr (sizeof(std::size_t) > sizeof(std::uint32_t)) {
    // The first of C(25,6)^2 - C(25,7)C(25,5) singlet paths has six
    // occupied pairs. Its 120 links fit only with narrow addresses.
    constexpr std::size_t kFirstRowLinks = 6UZ * (1 + 25 - 6);
    EXPECT_EQ(cached(25, 12, kFirstRowLinks * kCompactBytes), 0);
    constexpr auto kWideBytes = 3 * sizeof(std::size_t) + sizeof(double);
    EXPECT_EQ(cached(25, 12, kFirstRowLinks * kWideBytes),
              kFirstRowLinks * kWideBytes);
  }
}

static void CheckSpinCSFProjectionAcrossPageWindows() {
  using Group = PointGroupTable<PointGroup::kC1>;
  constexpr std::size_t kSites = 10;
  constexpr std::size_t kRanks = 3;
  const auto allocator = SystemAllocator();
  CISpinCSFSpace<Group> space(kSites, kSites, 0, {}, 0, allocator);
  ASSERT_EQ(space.Dimension(), 19404);
  const std::array<std::size_t, 6> selected{
      0, 4095, 4096, 12287, 12288, space.Dimension() - 1};
  std::array<double, kSites * kSites> one{};
  for (std::size_t i = 0; i < kSites; ++i) {
    one[i * kSites + i] = as<double>(i + 1) / 8.;
  }
  const NDArray<const double, 2> h(one, {kSites, kSites});
  auto integrals = AllocateSolverBuffer<double>(
      allocator, kSites * kSites * kSites * kSites);
  const NDArray<const double, 4> g(integrals.Span(),
                                   {kSites, kSites, kSites, kSites});
  const CISpatialHamiltonianView<double> input{{}, {h, h}, {g, g},
                                               g,  kSites, 0.};
  for (const auto page_rows : {1UZ, 97UZ}) {
    CISpinGraphSigma<double, Group> graph(input, space, {}, 0, 0, page_rows,
                                          kSites * kSites, 2, allocator);
    auto panel = AllocateSolverBuffer<double>(
        allocator, graph.ProjectedWorkspaceElements(selected.size()));
    std::array<double, selected.size() * selected.size()> sum{}, local{};
    const NDArray<double, 2> block(local, {selected.size(), selected.size()});
    for (std::size_t rank = 0; rank < kRanks; ++rank) {
      graph.ProjectInto(selected, block, panel.Span(), rank, kRanks);
      for (std::size_t i = 0; i < sum.size(); ++i) {
        sum[i] += local[i];
      }
    }
    for (std::size_t i = 0; i < selected.size(); ++i) {
      std::array<CISpinStep, kSites> path{};
      space.PathInto(selected[i], path);
      double diagonal = 0.;
      for (std::size_t p = 0; p < kSites; ++p) {
        if (path[p] != CISpinStep::kEmpty) {
          const auto electrons = path[p] == CISpinStep::kDouble ? 2. : 1.;
          diagonal += electrons * one[p * kSites + p];
        }
      }
      for (std::size_t j = 0; j < selected.size(); ++j) {
        EXPECT_NEAR(sum[i * selected.size() + j], i == j ? diagonal : 0.,
                    1e-13);
      }
    }
  }
}

static void CheckSpinCSFGeneratorWithHighIntermediateSpin() {
  using Group = PointGroupTable<PointGroup::kC1>;
  using Word = CIDeterminantSpace::Word;
  CISpinCSFSpace<Group> space(8, 6, 6, {}, 0, SystemAllocator());
  const Word ket = 0b00111111;
  const auto address = [&](Word occupation) {
    auto row = space.Dimension();
    space.ForCSFs(std::span(&occupation, 1), [&](std::size_t i, double w) {
      EXPECT_EQ(row, space.Dimension());
      EXPECT_EQ(w, 1.);
      row = i;
    });
    EXPECT_LT(row, space.Dimension());
    return row;
  };
  const auto source = address(ket);
  constexpr auto destination = 7UZ;
  for (const auto hole : {2UZ, 5UZ}) {
    const auto occupied = (ket ^ (Word{1} << hole)) | (Word{1} << destination);
    const auto target = address(occupied);
    // In the stretched component every occupied site contains an alpha
    // electron. The generator has the ordinary determinant phase.
    const auto phase = hole == 2 ? -1. : 1.;
    std::size_t entries = 0;
    space.ForGenerator(source, destination, hole, space,
                       [&](std::size_t i, double weight) {
                         EXPECT_EQ(i, target);
                         EXPECT_NEAR(weight, phase, 2e-14);
                         ++entries;
                       });
    EXPECT_EQ(entries, 1);
  }
}

static void CheckSpinCSFGeneratorMatchesDeterminantExcitations() {
  using Group = PointGroupTable<PointGroup::kC2v>;
  using Word = CIDeterminantSpace::Word;
  constexpr std::size_t kSites = 6;
  // The largest fixed-Ms determinant sector has C(6, 3)^2 rows.
  constexpr std::size_t kMaxRows = 400;
  constexpr std::array<std::uint16_t, kSites> kLabels{0, 1, 2, 3, 1, 0};
  const auto allocator = SystemAllocator();
  for (const auto spin : {0UZ, 1UZ, 2UZ, 3UZ, 4UZ, 5UZ}) {
    const auto electrons = kSites - spin % 2;
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      CISpinCSFSpace<Group> ket(kSites, electrons, spin, kLabels, g, allocator);
      ASSERT_LE(ket.Dimension(), kMaxRows);
      std::array<std::array<std::size_t, Group::kIrrepCount>, kMaxRows>
          expected_counts{};
      for (std::uint16_t h = 0; h < Group::kIrrepCount; ++h) {
        CISpinCSFSpace<Group> bra(kSites, electrons, spin, kLabels, h,
                                  allocator);
        ASSERT_LE(bra.Dimension(), kMaxRows);
        std::array<std::size_t, kMaxRows> link_counts{};
        for (std::size_t p = 0; p < kSites; ++p) {
          for (std::size_t q = 0; q < kSites; ++q) {
            if (Group::Multiply(g, Group::Multiply(kLabels[p], kLabels[q])) !=
                h) {
              continue;
            }
            const std::array pair{p, q};
            std::array<std::byte, kMaxRows> support{};
            std::array<bool, kMaxRows> connected{};
            for (std::size_t i = 0; i < bra.Dimension(); ++i) {
              bra.GeneratorOutputSupportInto(i, std::span(&pair, 1),
                                             std::span(&support[i], 1));
            }
            for (std::size_t row = 0; row < ket.Dimension(); ++row) {
              std::array<double, kMaxRows> difference{};
              Word scratch = 0;
              ket.ForDeterminants(
                  row, std::span(&scratch, 1),
                  [&](std::span<const Word> det, double from) {
                    for (const auto offset : {0UZ, kSites}) {
                      const auto a = p + offset, b = q + offset;
                      if (!(det[0] & (Word{1} << b))) {
                        continue;
                      }
                      Word after = det[0] ^ (Word{1} << b);
                      if (after & (Word{1} << a)) {
                        continue;
                      }
                      const auto phase =
                          CIDeterminantSpace::Phase(det, b) *
                          CIDeterminantSpace::Phase(std::span(&after, 1), a);
                      after ^= Word{1} << a;
                      bra.ForCSFs(std::span(&after, 1),
                                  [&](std::size_t i, double to) {
                                    difference[i] += phase * from * to;
                                  });
                    }
                  });
              for (std::size_t i = 0; i < bra.Dimension(); ++i) {
                connected[i] |= std::abs(difference[i]) > 3e-14;
              }
              const auto first = row % (bra.Dimension() / 2 + 1);
              const auto end = std::min(first + 13, bra.Dimension());
              auto bounded = difference;
              std::ranges::fill(std::span(bounded).first(first), 0.);
              std::ranges::fill(std::span(bounded).subspan(end), 0.);
              ket.ForGenerators(row, std::span(&pair, 1), bra, first, end,
                                [&](std::size_t, std::size_t i, double w) {
                                  EXPECT_GE(i, first);
                                  EXPECT_LT(i, end);
                                  bounded[i] -= w;
                                });
              ASSERT_TRUE(std::ranges::all_of(bounded, [](double value) {
                return std::abs(value) < 3e-14;
              }));
              ket.ForGenerator(row, p, q, bra, [&](std::size_t i, double w) {
                EXPECT_EQ(support[i], std::byte{1});
                difference[i] -= w;
                ++link_counts[row];
              });
              ASSERT_TRUE(std::ranges::all_of(
                  std::span(difference).first(bra.Dimension()),
                  [](double value) { return std::abs(value) < 3e-14; }))
                  << spin << ' ' << g << ' ' << h << ' ' << p << ' ' << q << ' '
                  << row;
            }
            for (std::size_t i = 0; i < bra.Dimension(); ++i) {
              EXPECT_EQ(support[i], std::byte(connected[i]))
                  << spin << ' ' << g << ' ' << h << ' ' << p << ' ' << q << ' '
                  << i;
            }
          }
        }
        for (std::size_t row = 0; row < ket.Dimension(); ++row) {
          expected_counts[row][Group::Multiply(h, Group::Dual(g))] =
              link_counts[row];
          std::size_t counted = 0;
          EXPECT_TRUE(
              ket.CountAllGeneratorLinks(row, bra, counted, link_counts[row]));
          EXPECT_EQ(counted, link_counts[row]);
          if (counted) {
            counted = 0;
            EXPECT_FALSE(ket.CountAllGeneratorLinks(row, bra, counted,
                                                    link_counts[row] - 1));
          }
        }
      }
      for (std::size_t row = 0; row < ket.Dimension(); ++row) {
        const auto& expected = expected_counts[row];
        std::size_t capacity = 0;
        for (const auto count : expected) {
          capacity += count;
        }
        std::array<std::size_t, Group::kIrrepCount> counts{};
        std::size_t size = 0;
        EXPECT_TRUE(
            ket.CountGeneratorLinksByCharge(row, counts, size, capacity));
        EXPECT_EQ(size, capacity);
        EXPECT_EQ(counts, expected);
        if (capacity) {
          counts.fill(0);
          size = 0;
          EXPECT_FALSE(
              ket.CountGeneratorLinksByCharge(row, counts, size, capacity - 1));
        }
      }
    }
  }
}

static void CheckSpinCSFSharedWeights(ExecutionContext& context) {
  using T = CSFScalar;
  using Group = PointGroupTable<PointGroup::kC1>;
  using Op = CISTPOperator<T, Group, CISpatialHamiltonianView<T>, true>;
  constexpr auto kSites = 9UZ;
  constexpr auto kElectrons = 8UZ;
  constexpr auto kLimit = 16UZ * 1024 * 1024;
  const auto allocator = SystemAllocator();
  std::array<std::size_t, kSites> columns{};
  std::iota(columns.begin(), columns.end(), 0UZ);
  std::array<T, kSites * kSites> one{};
  const NDArray<T, 2> h(one, {kSites, kSites});
  auto integrals =
      AllocateSolverBuffer<T>(allocator, kSites * kSites * kSites * kSites);
  const NDArray<T, 4> g(integrals.Span(), {kSites, kSites, kSites, kSites});
  for (std::size_t p = 0; p < kSites; ++p) {
    for (std::size_t q = 0; q < kSites; ++q) {
      h.At({p, q}) = T(.015625 * as<double>((1 + p + q)),
                       .00390625 * (as<double>(p) - as<double>(q)));
    }
  }
  for (std::size_t p = 0; p < kSites; ++p) {
    for (std::size_t q = 0; q < kSites; ++q) {
      for (std::size_t r = 0; r < kSites; ++r) {
        for (std::size_t s = 0; s < kSites; ++s) {
          g.At({p, q, r, s}) = .125 * h.At({p, q}) * h.At({r, s});
        }
      }
    }
  }
  const AO2MODataVersion revision{BasisDigest{1}, 1};
  const CIHamiltonianView<T> input{
      {{BasisDigest{2}, AoRepresentation::kSpherical, kSites},
       revision,
       revision,
       columns},
      h.AsConst(),
      g.AsConst(),
      kElectrons,
      .125,
      CIOrbitalLayout::kInterleavedSpatial};
  const CISpinCSFSelection selection{0, {}};
  CISTPOptions options{.spectators = 41, .pair_rows = 17, .roots = 3};
  Op hybrid(input, selection, options, allocator, kLimit);
  const auto cols = 3UZ;
  const auto shape = std::array{hybrid.Dimension(), cols};
  auto coefficients = AllocateSolverBuffer<T>(allocator, shape[0] * cols);
  auto reference = AllocateSolverBuffer<T>(allocator, coefficients.Size());
  const NDArray<T, 2> x(coefficients.Span(), shape);
  for (std::size_t i = 0; i < shape[0]; ++i) {
    x.At({i, 0}) =
        T(as<double>((i % 19)) * .03125, -(as<double>(i % 17)) * .015625);
    x.At({i, 1}) =
        T(as<double>((i % 13)) * .015625, as<double>((i % 11)) * .03125);
    x.At({i, 2}) =
        T(-(as<double>(i % 7)) * .0625, as<double>((i % 23)) * .015625);
  }
  const NDArray<T, 2> expected(reference.Span(), shape);
  hybrid.ApplyBlock(x.AsConst(), expected);
  options.csf_sigma = CISpinCSFSigma::kGraph;
  options.cached_link_bytes = 4UZ * 1024 * 1024;
  const auto verify = [&](auto output, std::size_t first) {
    for (std::size_t i = 0; i < output.shape()[0]; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        EXPECT_NEAR(std::abs(output.At({i, j}) - expected.At({first + i, j})),
                    0., 2e-12);
      }
    }
  };
  {
    // The budget admits every link with separate address and weight arrays.
    CISpinCSFSpace<Group> space(kSites, kElectrons, 0, {}, 0, allocator);
    std::size_t links = 0;
    for (std::size_t i = 0; i < space.Dimension(); ++i) {
      ASSERT_TRUE(space.CountAllGeneratorLinks(
          i, space, links, std::numeric_limits<std::size_t>::max()));
    }
    auto tight = options;
    tight.cached_link_bytes =
        links * (sizeof(std::uint32_t) + sizeof(std::uint16_t)) +
        (space.Dimension() + 1) * sizeof(std::uint32_t) + 64UZ * 1024;
    Op graph(input, selection, tight, allocator, kLimit);
    EXPECT_EQ(graph.CachedLinkBytes(), tight.cached_link_bytes);
    // Even a very large allowance must keep the compact layout for this graph.
    auto automatic = options;
    automatic.cached_link_bytes = kMaxAllocation;
    EXPECT_EQ(Op(input, selection, automatic, allocator, kMaxAllocation)
                  .CachedLinkBytes(),
              graph.CachedLinkBytes());
    auto result = AllocateSolverBuffer<T>(allocator, coefficients.Size());
    const NDArray<T, 2> y(result.Span(), shape);
    graph.ApplyBlock(x.AsConst(), y);
    verify(y, 0);
  }
  {
    // Compare the batched DRT and worker panels to both hybrid sigma and
    // the serial generator. The third column exercises the short root tile.
    BudgetAllocator<true> budget(allocator, kLimit);
    auto threaded = options;
    threaded.threads = 2;
    threaded.cached_link_bytes = kMaxAllocation;
    Op graph(input, selection, threaded, budget.GetAllocator(), kLimit);
    ASSERT_GT(graph.CachedLinkBytes(), 0UZ);
    auto buffer = AllocateSolverBuffer<T>(allocator, coefficients.Size());
    const NDArray<T, 2> y(buffer.Span(), shape);
    auto serial_options = options;
    serial_options.cached_link_bytes = 0;
    serial_options.threads = 1;
    Op serial(input, selection, serial_options, allocator, kLimit);
    EXPECT_EQ(serial.CachedLinkBytes(), 0UZ);
    const auto allocations = budget.Stats().allocations;
    graph.ApplyBlock(x.AsConst(), y);
    verify(y, 0);
    const NDArraySpace<T> space(shape[0]);
    CopyInto(x.AsConst(), y, T(1. / std::sqrt(as<double>(shape[0]))));
    const auto density = [&](auto& op, std::size_t column, std::span<T> data) {
      const auto bra = space.Column(y.AsConst(), 0);
      const auto ket = space.Column(y.AsConst(), column);
      op.SpinFreeRDMInto(
          bra, ket, {data.first(one.size()), {kSites, kSites}},
          {data.subspan(one.size()), {kSites, kSites, kSites, kSites}});
    };
    const auto length = one.size() + integrals.Size();
    auto expected_density = AllocateSolverBuffer<T>(allocator, length);
    auto actual = AllocateSolverBuffer<T>(allocator, length);
    for (auto column : {0UZ, 1UZ}) {
      density(serial, column, expected_density.Span());
      density(graph, column, actual.Span());
      for (auto i = 0UZ; i < length; ++i) {
        EXPECT_LT(std::abs(expected_density.Data()[i] - actual.Data()[i]),
                  2e-12);
      }
    }
    graph.ApplyBlock(x.AsConst(), y);
    verify(y, 0);
    EXPECT_EQ(budget.Stats().allocations, allocations);
  }
  const auto verify_distributed = [&](CISTPOptions tiles, std::size_t limit) {
    Op graph(input, selection, tiles, allocator, limit, &context);
    const auto& geometry = graph.DistributedSpace();
    auto input_bank = geometry.MakeBank(cols, allocator);
    auto output_bank = geometry.MakeBank(cols, allocator);
    const auto from = geometry.Bind(input_bank),
               to = geometry.Bind(output_bank);
    geometry.WithLocal(from, [&](auto block) {
      for (std::size_t i = 0; i < block.shape()[0]; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
          block.At({i, j}) = x.At({geometry.LocalBegin() + i, j});
        }
      }
    });
    EXPECT_GT(graph.CachedLinkBytes(), 0U);
    EXPECT_LE(graph.CachedLinkBytes(), tiles.cached_link_bytes);
    graph.ApplyBlock(geometry.ReadOnly(from), to);
    geometry.WithLocal(
        to, [&](auto block) { verify(block, geometry.LocalBegin()); });
    graph.ApplyBlock(geometry.ReadOnly(geometry.Slice(from, 0, 2)),
                     geometry.Slice(to, 0, 2));
    geometry.WithLocal(
        to, [&](auto block) { verify(block, geometry.LocalBegin()); });
    return std::pair{graph.CachedLinkBytes(), graph.Bytes()};
  };
  if (context.Size() > 1) {
    const auto resident = verify_distributed(options, kLimit).first;
    if (context.Size() == context.NodeSize()) {
      auto shared = options;
      shared.spectators = 5;
      shared.roots = 2;
      verify_distributed(shared, kLimit);
      // A single orientation cannot hold the extra middle-row index.
      // All ranks must fall back to the original panel contraction.
      shared.cached_link_bytes = context.MaxCount(resident) / 2;
      verify_distributed(shared, kLimit);
    } else {
      // A cache-sized budget can keep the links without staging a full bin.
      auto tight = options;
      tight.cached_link_bytes = context.MaxCount(resident);
      verify_distributed(tight, kLimit);
      if (context.MaxNodeSize() > 1) {
        auto batched = options;
        batched.spectators = 3;
        batched.roots = cols;
        const auto expanded = verify_distributed(batched, kLimit).second;
        const auto extra = 3UZ * 2 * kSites * kSites * batched.spectators *
                           batched.roots * sizeof(T);
        ASSERT_GT(expanded, extra);
        verify_distributed(batched, expanded - extra);
      }
      options.spectators = 13;
      options.cached_link_bytes = 128UZ * 1024;
      for (auto bytes : {4UZ * 1024, 64UZ * 1024}) {
        options.csf_page_link_bytes = bytes;
        verify_distributed(options, kLimit);
      }
    }
  }
}

TEST(FCISolver, SpinCSF) {
  CheckSpinCSFDRTAcrossOccupationWords();
  CheckSpinCSFLinkCacheUsesWidthCheckedAddresses();
  CheckSpinCSFProjectionAcrossPageWindows();
  CheckSpinCSFGeneratorWithHighIntermediateSpin();
  CheckSpinCSFGeneratorMatchesDeterminantExcitations();
  using C1 = PointGroupTable<PointGroup::kC1>;
  using Ci = PointGroupTable<PointGroup::kCi>;
  using C2v = PointGroupTable<PointGroup::kC2v>;
  using H = CIHamiltonianView<CSFScalar>;
  static_assert(
      MethodBindingTraits<H, SpinCSFFCI, SymmetrySpec<Ci, FixedTotalSpin>,
                          CILocalBackend>::kValid);
  static_assert(
      !MethodBindingTraits<CISpatialHamiltonianView<CSFScalar>, SpinCSFFCI,
                           SymmetrySpec<Ci, FixedTotalSpin>,
                           CILocalBackend>::kValid);
  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_FCI_STP_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 256UZ * 1024 * 1024}});
  ExecutionContext context(
      runtime, {.max_threads = 2, .mode = ExecutionMode::kOuterParallel});
  CheckSpinCSF<C1>(context, {}, 0);
  CheckSpinCSF<C1>(context, {}, 1);
  CheckSpinCSF<C1>(context, {}, 4);
  constexpr std::array<std::uint16_t, kOrbitals> kLabels{0, 1, 0, 1};
  CheckSpinCSF<Ci>(context, kLabels, 3);
  CheckSpinCSF<Ci>(context, kLabels, 4);
  constexpr std::array<std::uint16_t, kOrbitals> kC2vLabels{0, 1, 2, 3};
  CheckSpinCSF<C2v>(context, kC2vLabels, 4);
  CheckSpinCSF<C2v>(context, kC2vLabels, 4, true);
  CheckFrozenSpinCSF(context);
  CheckSpinCSFSharedWeights(context);
  const bool distributed = context.Size() > 1;
  context.Close();
  if (distributed) {
    ExecutionPolicy policy;
    policy.transfer_bytes = 2 * sizeof(CSFScalar);
    ExecutionContext chunked(runtime, policy);
    CheckFrozenSpinCSF(chunked);
    CheckFrozenSpinCSF(chunked, true);
    if (chunked.Size() > chunked.NodeSize()) {
      CheckSpinCSF<C2v>(chunked, kC2vLabels, 4);
      CheckSpinCSF<C2v>(chunked, kC2vLabels, 4, true);
    } else {
      CheckSpinCSF<C1>(chunked, {}, 4);
    }
    chunked.Close();
  }
  runtime.Shutdown();
}

}  // namespace autoqc
