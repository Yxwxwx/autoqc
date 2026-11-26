#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

#include <gtest/gtest.h>

#include "ci/fcisolver.hpp"
#include "utils/double_group.hpp"

namespace autoqc {

using RDScalar = std::complex<double>;
static constexpr std::size_t kRDModes = 6, kRDMaxRows = 20;
static constexpr auto kRDBudget = 2UZ * 1024 * 1024;

template <class Op>
static void CheckSTPDensity(Op& local, Op& local_ket, Op& distributed,
                            Op& distributed_ket,
                            CIHamiltonianView<RDScalar> expanded,
                            ExecutionContext& context, bool forbidden = false) {
  using T = RDScalar;
  const auto modes = expanded.Modes();
  const auto electrons = expanded.electrons;
  const auto rows = local.Dimension();
  const auto ket_rows = local_ket.Dimension();
  CIDeterminantOperator oracle(expanded, SystemAllocator(), kRDBudget);
  const auto full_rows = oracle.Space().Dimension();
  std::array<T, kRDMaxRows> b_mem{}, k_mem{}, x_mem{}, y_mem{}, hy_mem{};
  NDArray<T, 1> b(b_mem, {rows}), k(k_mem, {ket_rows}), x(x_mem, {full_rows}),
      y(y_mem, {full_rows}), hy(hy_mem, {full_rows});
  for (std::size_t i = 0; i < rows; ++i) {
    b.At({i}) = T(.09 * (i + 1), .13 - .023 * i);
  }
  for (std::size_t i = 0; i < ket_rows; ++i) {
    k.At({i}) = T(.21 - .017 * i, .04 * (i + 1));
  }
  const auto expand = [&](Op& op, NDArray<const T, 1> from, NDArray<T, 1> to) {
    for (std::size_t i = 0; i < from.Size(); ++i) {
      std::array<CIDeterminantSpace::Word, 1> bits{}, other{};
      const auto add = [&](auto occupation, double weight) {
        to.At({oracle.Space().Rank(occupation)}) += weight * from.At({i});
      };
      if constexpr (requires { op.BasisComponentsInto(i, bits, other); }) {
        const auto weights = op.BasisComponentsInto(i, bits, other);
        add(bits, weights[0]);
        if (weights[1]) {
          add(other, weights[1]);
        }
      } else if constexpr (requires {
                             op.BasisPathInto(i, std::span<CISpinStep>{});
                           }) {
        op.ForBasisDeterminants(i, bits, add);
      } else {
        op.UnrankInto(i, bits);
        add(bits, 1.);
      }
    }
  };
  expand(local, b.AsConst().Conjugate(), x);
  expand(local_ket, k.AsConst(), y);
  const NDArraySpace<T> oracle_space(full_rows);
  const auto overlap = oracle_space.Dotc(x.AsConst(), y.AsConst());
  const auto& geometry = distributed.DistributedSpace();
  const auto& ket_geometry = distributed_ket.DistributedSpace();
  auto bank = geometry.MakeBank(1, SystemAllocator());
  auto ket_bank = ket_geometry.MakeBank(1, SystemAllocator());
  const auto col = [&](const auto& space, auto& source,
                       NDArray<const T, 1> from) {
    const auto coeffs = space.Bind(source);
    space.WithLocal(coeffs, [&](auto tile) {
      for (std::size_t i = 0; i < space.LocalRows(); ++i) {
        tile.At({i, 0}) = from.At({space.LocalBegin() + i});
      }
    });
    return space.ReadOnly(space.Column(coeffs, 0));
  };
  const auto left = col(geometry, bank, b.AsConst().Conjugate());
  const auto right = col(ket_geometry, ket_bank, k.AsConst());
  const auto root = context.Size() - 1;
  const bool owns = context.Rank() == root;
  std::array<T, kRDModes * kRDModes> d_mem{}, rd_mem{}, md_mem{};
  std::array<T, kRDModes * kRDModes * kRDModes * kRDModes> g_mem{}, rg_mem{},
      mg_mem{};
  const std::array<std::size_t, 2> shape1{modes, modes};
  const std::array<std::size_t, 4> shape2{modes, modes, modes, modes};
  NDArray<T, 2> d(d_mem, shape1, ArrayOrder::kColumnMajor), rd(rd_mem, shape1);
  const auto g = NDArray<T, 4>(g_mem, shape2, ArrayOrder::kColumnMajor)
                     .SliceAxis(0, NDArraySlice::Range({}, {}, -1));
  NDArray<T, 4> rg(rg_mem, shape2);
  const NDArray<T, 2> md =
      owns ? NDArray<T, 2>(md_mem, shape1) : NDArray<T, 2>{};
  const NDArray<T, 4> mg =
      owns ? NDArray<T, 4>(mg_mem, shape2) : NDArray<T, 4>{};
  const auto bytes = local.Bytes();
  EXPECT_THROW(local.RDM1Into(b.AsConst(), local_ket, k.AsConst(), {}),
               ArrayError);
  EXPECT_THROW(distributed.RDM1Into(left, distributed_ket, right, {}, root),
               ArrayError);
  EXPECT_THROW(local.RDM1Into(NDArray<const T, 1>(d_mem, {rows}), local_ket,
                              k.AsConst(), d),
               ArrayError);
  if (context.Size() > 1) {
    EXPECT_THROW(
        distributed.RDM1Into(left, distributed_ket, right, md, context.Rank()),
        ArrayError);
  }
  if (&distributed != &distributed_ket) {
    EXPECT_THROW(distributed.RDM1Into(left, distributed_ket, left, md, root),
                 ArrayError);
  }
  local.RDM1Into(b.AsConst().Conjugate(), local_ket, k.AsConst(), d);
  local.RDM2Into(b.AsConst().Conjugate(), local_ket, k.AsConst(), g);
  distributed.RDM1Into(left, distributed_ket, right, md, root);
  distributed.RDM2Into(left, distributed_ket, right, mg, root);
  EXPECT_EQ(local.Bytes(), bytes);
  oracle.RDM1Into(x.AsConst(), y.AsConst(), rd);
  oracle.RDM2Into(x.AsConst(), y.AsConst(), rg);
  oracle(y.AsConst(), hy);
  T trace{}, energy = expanded.core_energy * overlap;
  double largest_d = 0., largest_g = 0.;
  for (std::size_t p = 0; p < modes; ++p) {
    trace += d.At({p, p});
    for (std::size_t q = 0; q < modes; ++q) {
      largest_d = std::max(largest_d, std::abs(rd.At({p, q})));
      EXPECT_NEAR(std::abs(rd.At({p, q}) - d.At({p, q})), 0., 3e-13);
      if (owns) {
        EXPECT_NEAR(std::abs(md.At({p, q}) - d.At({p, q})), 0., 3e-13);
      }
      energy += expanded.OneBody(q, p) * d.At({p, q});
      T contraction{};
      for (std::size_t r = 0; r < modes; ++r) {
        contraction += g.At({p, r, q, r});
        for (std::size_t s = 0; s < modes; ++s) {
          const auto value = g.At({p, q, r, s});
          largest_g = std::max(largest_g, std::abs(rg.At({p, q, r, s})));
          EXPECT_NEAR(std::abs(rg.At({p, q, r, s}) - value), 0., 3e-13);
          if (owns) {
            EXPECT_NEAR(std::abs(mg.At({p, q, r, s}) - value), 0., 3e-13);
          }
          if (p < q && r < s) {
            energy += expanded.Antisymmetrized(r, s, p, q) * value;
          }
        }
      }
      EXPECT_NEAR(
          std::abs(contraction - (double(electrons) - 1.) * d.At({p, q})), 0.,
          3e-13);
    }
  }
  EXPECT_NEAR(std::abs(trace - double(electrons) * overlap), 0., 3e-13);
  EXPECT_NEAR(std::abs(energy - oracle_space.Dotc(x.AsConst(), hy.AsConst())),
              0., 3e-13);
  if (forbidden) {
    EXPECT_EQ(largest_d, 0.);
    EXPECT_EQ(largest_g, 0.);
  } else if (&local != &local_ket) {
    EXPECT_GT(largest_d, 1e-4);
    EXPECT_GT(largest_g, 1e-4);
  }

  if constexpr (requires {
                  local.SpinFreeRDMInto(b.AsConst(), k.AsConst(), d, g);
                }) {
    const auto n = modes / 2;
    const std::array<std::size_t, 2> spatial1{n, n};
    const std::array<std::size_t, 4> spatial2{n, n, n, n};
    std::array<T, kRDModes * kRDModes> one_mem{}, mpi_one_mem{};
    std::array<T, kRDModes * kRDModes * kRDModes * kRDModes> two_mem{},
        mpi_two_mem{};
    const NDArray<T, 2> one(one_mem, spatial1, ArrayOrder::kColumnMajor);
    const NDArray<T, 4> two(two_mem, spatial2);
    const auto mpi_one =
        owns ? NDArray<T, 2>(mpi_one_mem, spatial1) : NDArray<T, 2>{};
    const auto mpi_two =
        owns ? NDArray<T, 4>(mpi_two_mem, spatial2) : NDArray<T, 4>{};
    FillInto(one, T(1.));
    FillInto(two, T(1.));
    EXPECT_THROW(local.SpinFreeRDMInto(b.AsConst(), local_ket, k.AsConst(),
                                       NDArray<T, 2>(two_mem, spatial1), two),
                 ArrayError);
    EXPECT_THROW(distributed.SpinFreeRDMInto(left, distributed_ket, right,
                                             mpi_one, {}, root),
                 ArrayError);
    local.SpinFreeRDMInto(b.AsConst().Conjugate(), local_ket, k.AsConst(), one,
                          two);
    distributed.SpinFreeRDMInto(left, distributed_ket, right, mpi_one, mpi_two,
                                root);
    EXPECT_EQ(local.Bytes(), bytes);
    const auto check = [&](T expected_overlap) {
      T spin_free_trace{};
      for (std::size_t p = 0; p < n; ++p) {
        spin_free_trace += one.At({p, p});
        for (std::size_t q = 0; q < n; ++q) {
          const auto expected = rd.At({p, q}) + rd.At({p + n, q + n});
          EXPECT_NEAR(std::abs(one.At({p, q}) - expected), 0., 3e-13);
          if (owns) {
            EXPECT_NEAR(std::abs(mpi_one.At({p, q}) - expected), 0., 3e-13);
          }
          T contraction{};
          for (std::size_t r = 0; r < n; ++r) {
            contraction += two.At({p, r, q, r});
            for (std::size_t s = 0; s < n; ++s) {
              T expected_pair{};
              for (auto a : {0UZ, n}) {
                for (auto b : {0UZ, n}) {
                  expected_pair += rg.At({p + a, q + b, r + a, s + b});
                }
              }
              EXPECT_NEAR(std::abs(two.At({p, q, r, s}) - expected_pair), 0.,
                          3e-13);
              if (owns) {
                EXPECT_NEAR(std::abs(mpi_two.At({p, q, r, s}) - expected_pair),
                            0., 3e-13);
              }
            }
          }
          EXPECT_NEAR(
              std::abs(contraction - (double(electrons) - 1.) * one.At({p, q})),
              0., 3e-13);
        }
      }
      EXPECT_NEAR(
          std::abs(spin_free_trace - double(electrons) * expected_overlap), 0.,
          3e-13);
    };
    check(overlap);
    oracle.RDM1Into(y.AsConst(), y.AsConst(), rd);
    oracle.RDM2Into(y.AsConst(), y.AsConst(), rg);
    local_ket.SpinFreeRDMInto(k.AsConst(), k.AsConst(), one, two);
    distributed_ket.SpinFreeRDMInto(right, right, mpi_one, mpi_two, root);
    check(oracle_space.Dotc(y.AsConst(), y.AsConst()));
  }

  local_ket.RDM1Into(k.AsConst(), local, b.AsConst().Conjugate(), rd);
  local_ket.RDM2Into(k.AsConst(), local, b.AsConst().Conjugate(), rg);
  for (std::size_t p = 0; p < modes; ++p) {
    for (std::size_t q = 0; q < modes; ++q) {
      EXPECT_NEAR(std::abs(rd.At({q, p}) - std::conj(d.At({p, q}))), 0., 3e-13);
      for (std::size_t r = 0; r < modes; ++r) {
        for (std::size_t s = 0; s < modes; ++s) {
          EXPECT_NEAR(
              std::abs(rg.At({r, s, p, q}) - std::conj(g.At({p, q, r, s}))), 0.,
              3e-13);
        }
      }
    }
  }
  const auto check = [&](auto reference, auto local_view,
                         auto distributed_view) {
    for (std::size_t i = 0; i < reference.Size(); ++i) {
      const auto expected = reference.Read(reference.LinearOffset(i));
      EXPECT_NEAR(
          std::abs(local_view.Read(local_view.LinearOffset(i)) - expected), 0.,
          3e-13);
      if (owns) {
        EXPECT_NEAR(
            std::abs(distributed_view.Read(distributed_view.LinearOffset(i)) -
                     expected),
            0., 3e-13);
      }
    }
  };
  local_ket.RDM1Into(k.AsConst(), k.AsConst(), d);
  local_ket.RDM2Into(k.AsConst(), k.AsConst(), g);
  distributed_ket.RDM1Into(right, right, md, root);
  distributed_ket.RDM2Into(right, right, mg, root);
  oracle.RDM1Into(y.AsConst(), y.AsConst(), rd);
  oracle.RDM2Into(y.AsConst(), y.AsConst(), rg);
  check(rd, d, md);
  check(rg, g, mg);

  // A view can share the same origin and stride while carrying a different
  // conjugation. Its transition density needs both independent panels.
  const auto conjugated = k.AsConst().Conjugate();
  FillInto(x, T{});
  expand(local_ket, conjugated, x);
  oracle.RDM1Into(x.AsConst(), y.AsConst(), rd);
  local_ket.RDM1Into(conjugated, k.AsConst(), d);
  for (std::size_t p = 0; p < modes; ++p) {
    for (std::size_t q = 0; q < modes; ++q) {
      EXPECT_NEAR(std::abs(d.At({p, q}) - rd.At({p, q})), 0., 3e-13);
    }
  }
}

template <class Op>
static void CheckSTPDensity(Op& local, Op& distributed,
                            CIHamiltonianView<RDScalar> expanded,
                            ExecutionContext& context) {
  CheckSTPDensity(local, local, distributed, distributed, expanded, context);
}

static void CheckSTPTransitionDensities(ExecutionContext& context) {
  using T = RDScalar;
  using Ci = PointGroupTable<PointGroup::kCi>;
  using D2 = DoublePointGroupTable<PointGroup::kD2>;
  const auto allocator = SystemAllocator();
  constexpr std::size_t n = kRDModes / 2, k = kRDModes;
  const std::array<std::size_t, k> columns{0, 1, 2, 3, 4, 5};
  const CIActiveSpaceIdentity id{
      {BasisDigest{1}, AoRepresentation::kSpherical, k},
      {BasisDigest{2}, 1},
      {BasisDigest{3}, 1},
      columns};
  std::array<T, k * k> h_mem{};
  std::array<T, k * k * k * k> g_mem{};
  NDArray<T, 2> h(h_mem, {k, k});
  NDArray<T, 4> g(g_mem, {k, k, k, k});
  for (std::size_t p = 0; p < k; ++p) {
    h.At({p, p}) = .17 * (p / 2) - .43;
    for (std::size_t q = 0; q < k; ++q) {
      g.At({p, p, q, q}) = .11 * (p / 2 + q / 2 + 1);
    }
  }
  CIHamiltonianView<T> spinors{id, h.AsConst(), g.AsConst(),
                               0,  .31,         CIOrbitalLayout::kSpinOrbital};
  constexpr CISTPOptions paged{.spectators = 2, .pair_rows = 2, .roots = 1};
  auto cached = paged;
  cached.cached_link_bytes = 65536;
  auto wider = cached;
  wider.spectators = 3;
  constexpr std::array<std::size_t, 2> widths{3, 3};
  for (auto electrons : {0UZ, 1UZ, 3UZ}) {
    spinors.electrons = electrons;
    h.At({0, 2}) = T(.17, .09);
    h.At({2, 0}) = std::conj(h.At({0, 2}));
    CISTPOperator<T> local(spinors, widths, paged, allocator, kRDBudget);
    CISTPOperator<T> mpi(spinors, widths, cached, allocator, kRDBudget,
                         &context);
    CheckSTPDensity(local, mpi, spinors, context);
    if (electrons == 3) {
      BudgetAllocator<true> limited(allocator, kRDBudget);
      CISTPOperator<T> bounded(spinors, widths, cached, limited.GetAllocator(),
                               kRDBudget, &context);
      const auto base_panel_bytes = 2 * cached.spectators *
                                    PairCount(k, PairKind::kAntisymmetric) *
                                    sizeof(T);
      context.Require(bounded.CachedLinkBytes() != 0 &&
                      limited.AvailableBytes() >= base_panel_bytes);
      auto held = limited.ReserveBytes(
          context.Rank() == 0 ? limited.AvailableBytes() - base_panel_bytes
                              : 0);
      context.Require(bool(held));
      const auto before = limited.Stats().live_bytes;
      CheckSTPDensity(local, bounded, spinors, context);
      EXPECT_EQ(limited.Stats().live_bytes, before);
    }
  }
  {
    constexpr std::array<std::size_t, 3> other_widths{2, 1, 3};
    CISTPOperator<T> bra(spinors, widths, paged, allocator, kRDBudget);
    CISTPOperator<T> ket(spinors, other_widths, wider, allocator, kRDBudget);
    CISTPOperator<T> bra_mpi(spinors, widths, cached, allocator, kRDBudget,
                             &context);
    CISTPOperator<T> ket_mpi(spinors, other_widths, wider, allocator, kRDBudget,
                             &context);
    CheckSTPDensity(bra, ket, bra_mpi, ket_mpi, spinors, context);

    auto unrelated = spinors;
    ++unrelated.identity.orbitals.revision;
    CISTPOperator<T> mismatched(unrelated, widths, paged, allocator, kRDBudget);
    std::array<T, kRDMaxRows> vector{};
    const NDArray<const T, 1> x(vector, {bra.Dimension()});
    const std::array<std::size_t, 2> shape{k, k};
    std::array<T, k * k> output{};
    EXPECT_THROW(bra.RDM1Into(x, mismatched, x, (NDArray<T, 2>{output, shape})),
                 ArrayError);
  }
  h.At({0, 2}) = h.At({2, 0}) = 0.;
  {
    using C2 = DoublePointGroupTable<PointGroup::kC2>;
    constexpr std::array<std::uint16_t, k> labels{2, 3, 2, 2, 3, 2};
    spinors.electrons = 3;
    CISTPOperator<T, C2> bra(spinors, widths, {labels, 2}, paged, allocator,
                             kRDBudget);
    CISTPOperator<T, C2> ket(spinors, widths, {labels, 3}, wider, allocator,
                             kRDBudget);
    CISTPOperator<T, C2> bra_mpi(spinors, widths, {labels, 2}, cached,
                                 allocator, kRDBudget, &context);
    CISTPOperator<T, C2> ket_mpi(spinors, widths, {labels, 3}, wider, allocator,
                                 kRDBudget, &context);
    CheckSTPDensity(bra, ket, bra_mpi, ket_mpi, spinors, context);
  }
  const std::array<std::uint16_t, n> doublets{D2::kBaseOrder, D2::kBaseOrder,
                                              D2::kBaseOrder};
  for (const auto electrons : {2UZ, 3UZ, 4UZ}) {
    spinors.electrons = electrons;
    const CIDoubleGroupSelection selection{
        doublets,
        std::uint16_t(electrons % 2 ? D2::kBaseOrder : D2::kIdentity)};
    CISTPOperator<T, D2> coupled(spinors, widths, selection, paged, allocator,
                                 kRDBudget);
    CISTPOperator<T, D2> coupled_mpi(spinors, widths, selection, cached,
                                     allocator, kRDBudget, &context);
    EXPECT_GT(coupled_mpi.CachedLinkBytes(), 0);
    CheckSTPDensity(coupled, coupled_mpi, spinors, context);
    const CIDoubleGroupSelection other{
        doublets, std::uint16_t(electrons % 2 ? D2::kBaseOrder : 1),
        unsigned(electrons % 2)};
    CISTPOperator<T, D2> ket(spinors, widths, other, wider, allocator,
                             kRDBudget);
    CISTPOperator<T, D2> ket_mpi(spinors, widths, other, wider, allocator,
                                 kRDBudget, &context);
    CheckSTPDensity(coupled, ket, coupled_mpi, ket_mpi, spinors, context);
  }

  spinors.electrons = 2;
  std::array<T, n * n> hs_mem{};
  std::array<T, n * n * n * n> gs_mem{};
  NDArray<T, 2> hs(hs_mem, {n, n});
  NDArray<T, 4> gs(gs_mem, {n, n, n, n});
  for (std::size_t p = 0; p < n; ++p) {
    hs.At({p, p}) = .17 * p - .43;
    for (std::size_t q = 0; q < n; ++q) {
      gs.At({p, p, q, q}) = .11 * (p + q + 1);
    }
  }
  for (std::size_t p = 0; p < k; ++p) {
    h.At({p, p}) = hs.At({p % n, p % n});
    for (std::size_t q = 0; q < k; ++q) {
      g.At({p, p, q, q}) = gs.At({p % n, p % n, q % n, q % n});
    }
  }
  const CIActiveSpaceIdentity spatial_id{id.frame, id.hamiltonian, id.orbitals,
                                         std::span(columns).first(n)};
  const CIHamiltonianView<T> spatial{
      spatial_id, hs.AsConst(), gs.AsConst(),
      2,          .31,          CIOrbitalLayout::kInterleavedSpatial};
  const auto restricted = CISpatialHamiltonianView<T>::Restricted(spatial);
  const std::array<std::uint16_t, k> labels{0, 1, 0, 0, 1, 0};
  const CISpatialSectorSelection ms{1, {labels, 1}};
  CISTPOperator<T, Ci, CISpatialHamiltonianView<T>> determinants(
      restricted, ms, paged, allocator, kRDBudget);
  CISTPOperator<T, Ci, CISpatialHamiltonianView<T>> determinants_mpi(
      restricted, ms, cached, allocator, kRDBudget, &context);
  CheckSTPDensity(determinants, determinants_mpi, spinors, context);
  const CISpatialSectorSelection high_ms{2, {labels, 0}};
  CISTPOperator<T, Ci, CISpatialHamiltonianView<T>> determinants_ket(
      restricted, high_ms, wider, allocator, kRDBudget);
  CISTPOperator<T, Ci, CISpatialHamiltonianView<T>> determinants_ket_mpi(
      restricted, high_ms, wider, allocator, kRDBudget, &context);
  CheckSTPDensity(determinants, determinants_ket, determinants_mpi,
                  determinants_ket_mpi, spinors, context);
  auto graph = paged, graph_cached = cached, graph_wider = wider;
  graph.csf_sigma = graph_cached.csf_sigma = graph_wider.csf_sigma =
      CISpinCSFSigma::kGraph;
  graph_cached.roots = 4;
  const auto spatial_labels = std::span(labels).first(n);
  const CISpinCSFSelection singlet{0, {spatial_labels, 1}};
  using CSF = CISTPOperator<T, Ci, CISpatialHamiltonianView<T>, true>;
  CSF csf(spatial, singlet, graph_cached, allocator, kRDBudget);
  CSF csf_mpi(spatial, singlet, graph, allocator, kRDBudget, &context);
  CheckSTPDensity(csf, csf_mpi, spinors, context);
  CSF csf_cached_mpi(spatial, singlet, graph_cached, allocator, kRDBudget,
                     &context);
  CheckSTPDensity(csf, csf_cached_mpi, spinors, context);
  const CISpinCSFSelection triplet{2, {spatial_labels, 0}};
  CSF csf_ket(spatial, triplet, graph_wider, allocator, kRDBudget);
  CSF csf_ket_mpi(spatial, triplet, graph_wider, allocator, kRDBudget,
                  &context);
  CheckSTPDensity(csf, csf_ket, csf_mpi, csf_ket_mpi, spinors, context);
  const CISpinCSFSelection even_singlet{0, {spatial_labels, 0}};
  auto one_row_graph = graph_cached;
  one_row_graph.spectators = 1;
  CSF even(spatial, even_singlet, one_row_graph, allocator, kRDBudget);
  CSF even_mpi(spatial, even_singlet, one_row_graph, allocator, kRDBudget,
               &context);
  CheckSTPDensity(csf, even, csf_cached_mpi, even_mpi, spinors, context);
  CheckSTPDensity(even, csf, even_mpi, csf_cached_mpi, spinors, context);
  for (const auto electrons : {0UZ, 1UZ}) {
    spinors.electrons = electrons;
    auto small = spatial;
    small.electrons = electrons;
    const CISpinCSFSelection selection{electrons, {spatial_labels, 0}};
    CSF local(small, selection, graph, allocator, kRDBudget);
    CSF mpi(small, selection, graph_cached, allocator, kRDBudget, &context);
    CheckSTPDensity(local, mpi, spinors, context);
  }

  spinors.electrons = 3;
  auto polarized = restricted;
  polarized.electrons = 3;
  const CISpatialSectorSelection all_beta{0, {labels, 1}};
  const CISpatialSectorSelection all_alpha{3, {labels, 1}};
  CISTPOperator<T, Ci, CISpatialHamiltonianView<T>> beta(
      polarized, all_beta, paged, allocator, kRDBudget);
  CISTPOperator<T, Ci, CISpatialHamiltonianView<T>> alpha(
      polarized, all_alpha, wider, allocator, kRDBudget);
  CISTPOperator<T, Ci, CISpatialHamiltonianView<T>> beta_mpi(
      polarized, all_beta, paged, allocator, kRDBudget, &context);
  CISTPOperator<T, Ci, CISpatialHamiltonianView<T>> alpha_mpi(
      polarized, all_alpha, wider, allocator, kRDBudget, &context);
  CheckSTPDensity(beta, alpha, beta_mpi, alpha_mpi, spinors, context, true);
}

static void CheckRawHighDensities(ExecutionContext& context) {
  constexpr auto modes = 5UZ, electrons = 4UZ, count = 5UZ;
  const auto allocator = SystemAllocator();
  std::array<std::size_t, modes> columns{0, 1, 2, 3, 4};
  std::array<RDScalar, modes * modes> h{};
  std::array<RDScalar, modes * modes * modes * modes> g{};
  const CIHamiltonianView<RDScalar> input{
      {{BasisDigest{1}, AoRepresentation::kSpinor, modes},
       {BasisDigest{2}, 1},
       {BasisDigest{3}, 1},
       columns},
      {h, {modes, modes}},
      {g, {modes, modes, modes, modes}},
      electrons,
      0.,
      CIOrbitalLayout::kSpinOrbital};
  const CISTPOptions options{.spectators = 2};
  CISTPOperator<RDScalar> local(input, std::array{modes}, options, allocator,
                                kRDBudget);
  CISTPOperator<RDScalar> distributed(input, std::array{modes}, options,
                                      allocator, kRDBudget, &context);
  const CIDeterminantSpace oracle(modes, electrons, allocator, kRDBudget);
  std::array<RDScalar, count> bra{}, ket{}, ordered_bra{}, ordered_ket{};
  for (auto row = 0UZ; row < count; ++row) {
    bra[row] = {.14 * (row + 1), .17 - .04 * row};
    ket[row] = {.08 * (row + 1), -.09 + .01 * row};
    std::array<CIDeterminantSpace::Word, 1> occupation{};
    local.UnrankInto(row, occupation);
    const auto rank = oracle.Rank(occupation);
    ordered_bra[rank] = bra[row];
    ordered_ket[rank] = ket[row];
  }
  const auto& geometry = distributed.DistributedSpace();
  auto bank = geometry.MakeBank(2, allocator);
  const auto vectors = geometry.Bind(bank);
  geometry.WithLocal(vectors, [&](auto tile) {
    for (auto row = 0UZ; row < geometry.LocalRows(); ++row) {
      const auto global = geometry.LocalBegin() + row;
      tile.At({row, 0}) = bra[global];
      tile.At({row, 1}) = ket[global];
    }
  });
  const auto left = geometry.ReadOnly(geometry.Column(vectors, 0));
  const auto right = geometry.ReadOnly(geometry.Column(vectors, 1));
  const auto root = context.Size() - 1;
  const bool owns = context.Rank() == root;
  const auto baseline = local.Bytes();

  const auto check = [&]<std::size_t degree>(bool state) {
    std::array<std::size_t, 2 * degree> shape;
    shape.fill(modes);
    auto size = 1UZ;
    for (auto extent : shape) {
      size *= extent;
    }
    auto values = AllocateSolverBuffer<RDScalar>(allocator, size);
    auto parallel = AllocateSolverBuffer<RDScalar>(allocator, owns ? size : 0);
    const NDArray<RDScalar, 2 * degree> output(values.Span(), shape);
    const auto mpi_output =
        owns ? NDArray<RDScalar, 2 * degree>(parallel.Span(), shape)
             : NDArray<RDScalar, 2 * degree>{};
    const NDArray<const RDScalar, 1> bra_view(state ? ket : bra, {count});
    const NDArray<const RDScalar, 1> ket_view(ket, {count});
    local.RawRDMInto<degree>(bra_view, ket_view, output);
    distributed.RawRDMInto<degree>(state ? right : left, right, mpi_output,
                                   root);
    EXPECT_EQ(local.Bytes(), baseline);
    double local_error = 0., mpi_error = 0., largest = 0.;
    for (auto flat = 0UZ; flat < size; ++flat) {
      std::array<std::size_t, 2 * degree> indices;
      auto address = flat;
      for (auto i = indices.size(); i > 0; --i) {
        indices[i - 1] = address % modes;
        address /= modes;
      }
      RDScalar reference{};
      for (auto row = 0UZ; row < count; ++row) {
        std::array<CIDeterminantSpace::Word, 1> occupation{};
        oracle.UnrankInto(row, occupation);
        auto word = occupation[0];
        int sign = 1;
        for (auto i = indices.size(); i > 0 && sign; --i) {
          const auto mask = CIDeterminantSpace::Word{1} << indices[i - 1];
          if (bool(word & mask) != (i > degree)) {
            sign = 0;
          } else {
            sign *= std::popcount(word & (mask - 1)) % 2 ? -1 : 1;
            word ^= mask;
          }
        }
        if (sign) {
          occupation[0] = word;
          const auto& reference_bra = state ? ordered_ket : ordered_bra;
          reference += double(sign) *
                       std::conj(reference_bra[oracle.Rank(occupation)]) *
                       ordered_ket[row];
        }
      }
      largest = std::max(largest, std::abs(reference));
      local_error = std::max(
          local_error,
          std::abs(reference - output.Read(output.LinearOffset(flat))));
      if (owns) {
        mpi_error =
            std::max(mpi_error,
                     std::abs(reference -
                              mpi_output.Read(mpi_output.LinearOffset(flat))));
      }
    }
    EXPECT_GT(largest, 1e-3);
    EXPECT_LT(local_error, 2e-14);
    EXPECT_LT(mpi_error, 2e-14);
  };
  check.template operator()<1>(false);
  check.template operator()<2>(false);
  check.template operator()<3>(false);
  check.template operator()<4>(false);
  check.template operator()<4>(true);

  EXPECT_THROW(local.RawRDMInto<3>({bra, {count}}, {ket, {count}}, {}),
               ArrayError);
  EXPECT_THROW(distributed.RawRDMInto<3>(left, right, {}, root), ArrayError);
}

TEST(FCISolver, Densities) {
  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_FCI_STP_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 2,
                                  .node_threads = 4,
                                  .node_memory_bytes = 256UZ * 1024 * 1024}});
  ExecutionContext context(runtime);
  EXPECT_NO_THROW(CheckSTPTransitionDensities(context));
  EXPECT_NO_THROW(CheckRawHighDensities(context));
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc
