#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <span>

#include "ao2mo.hpp"
#include "ao2mo/kernels.hpp"
#include "ci/fcisolver.hpp"
#include "mol/gto.hpp"
#include "mol/mole_builder.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"

namespace autoqc {

static void CheckH2Inversion(CIHamiltonianView<double> input,
                             NDArray<const double, 2> coefficients,
                             CILocalBackend& backend,
                             std::span<const double> full_spectrum,
                             double rhf_energy) {
  using Group = PointGroupTable<PointGroup::kCi>;
  std::array<std::uint16_t, 4> labels{};
  for (std::size_t p = 0; p < 2; ++p) {
    // Inversion at the bond midpoint swaps the two 1s basis functions.
    const auto a = coefficients.At({0, p}), b = coefficients.At({1, p});
    const bool odd = std::abs(a + b) < 1e-13;
    ArrayRequire(odd || std::abs(a - b) < 1e-13, ArrayErrorCode::kNumeric);
    labels[2 * p] = labels[2 * p + 1] = odd;
  }
  ArrayRequire(labels[0] != labels[2], ArrayErrorCode::kNumeric);

  std::array<double, 4> h_values{};
  std::array<double, 16> g_values{};
  NDArray<double, 2> h(h_values, {2, 2});
  NDArray<double, 4> g(g_values, {2, 2, 2, 2});
  const auto retain = [](double value, bool allowed) {
    ArrayRequire(allowed || std::abs(value) < 1e-13, ArrayErrorCode::kNumeric);
    return allowed ? value : 0.;
  };
  for (std::size_t p = 0; p < 2; ++p) {
    for (std::size_t q = 0; q < 2; ++q) {
      h.At({p, q}) =
          retain(input.one_body.At({p, q}), labels[2 * p] == labels[2 * q]);
      for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t s = 0; s < 2; ++s) {
          g.At({p, q, r, s}) =
              retain(input.chemists.At({p, q, r, s}),
                     Group::Fuse(labels[2 * p], labels[2 * r])[0].irrep ==
                         Group::Fuse(labels[2 * q], labels[2 * s])[0].irrep);
        }
      }
    }
  }
  input.one_body = h.AsConst();
  input.chemists = g.AsConst();
  ++input.identity.hamiltonian.revision;
  const auto solver =
      Method<decltype(input), SpinOrbitalFCI, SymmetrySpec<Group>>::Bind(
          input, backend);
  constexpr std::array<std::size_t, 2> kWidths{2, 2};
  const auto spectrum = [&](auto& sector, std::span<double> energies) {
    const auto n = sector.Dimension();
    ArrayRequire(n == energies.size(), ArrayErrorCode::kLayout);
    std::array<double, 16> x_values{}, y_values{};
    const NDArraySpace<double> space(n);
    const auto x = space.Bind(x_values, n), y = space.Bind(y_values, n);
    for (std::size_t i = 0; i < n; ++i) {
      x.At({i, i}) = 1.;
    }
    sector.ApplyBlock(x.AsConst(), y);
    const auto plan = SolverWorkspacePlan<NDArraySpace<double>>::Prepare(
        space, 0, 0, 0, 0, EighWorkspace<double>(n));
    auto backing = plan.Allocate(backend.molecule.GetAllocator());
    ArrayRequire(bool(backing), ArrayErrorCode::kWorkspace);
    SolverWorkspace workspace(plan, space, backing.Value().Span());
    ArrayRequire(EighInto(y.AsConst(), NDArray<double, 1>(energies, {n}), x,
                          workspace.Lapack()) == 0,
                 ArrayErrorCode::kNumeric);
    std::array<double, 4> ground{};
    for (std::size_t i = 0; i < n; ++i) {
      ground[i] = x.At({i, 0});
    }
    return ground;
  };
  std::array<double, 6> values{};
  std::span<double> remaining(values);
  for (std::uint16_t irrep = 0; irrep < Group::kIrrepCount; ++irrep) {
    auto sector = solver.PrepareSTP(kWidths, {labels, irrep});
    const std::size_t size = irrep == 0 ? 2 : 4;
    spectrum(sector, remaining.first(size));
    remaining = remaining.subspan(size);
  }
  std::ranges::sort(values);
  double defect = 0.;
  for (std::size_t i = 0; i < values.size(); ++i) {
    defect = std::max(defect, std::abs(values[i] - full_spectrum[i]));
  }
  ArrayRequire(defect < 1e-10, ArrayErrorCode::kNumeric);
  msg::println("H2 inversion-sector spectrum defect {:.3e} Eh", defect);

  using Spatial = CISpatialHamiltonianView<double>;
  const auto spatial = Spatial::Restricted(input);
  const auto restricted =
      Method<decltype(spatial), SpatialFCI, SymmetrySpec<Group, FixedSz>>::Bind(
          spatial, backend);
  const std::array blocked_labels{labels[0], labels[2], labels[0], labels[2]};
  std::array<double, 4> fixed_ms{}, unsplit{};
  for (std::uint16_t irrep = 0; irrep < Group::kIrrepCount; ++irrep) {
    auto sector = restricted.PrepareSTP({1, {blocked_labels, irrep}});
    spectrum(sector, std::span(fixed_ms).subspan(2 * irrep, 2));
  }
  const auto c1 =
      Method<decltype(spatial), SpatialFCI,
             SymmetrySpec<NoSymmetry::GroupType, FixedSz>>::Bind(spatial,
                                                                 backend);
  auto sector = c1.PrepareSTP({1});
  spectrum(sector, unsplit);
  std::ranges::sort(fixed_ms);
  const std::array<std::size_t, 4> roots{0, 1, 4, 5};
  double spatial_defect = 0.;
  for (std::size_t i = 0; i < roots.size(); ++i) {
    spatial_defect = std::max({spatial_defect,
                               std::abs(fixed_ms[i] - full_spectrum[roots[i]]),
                               std::abs(unsplit[i] - full_spectrum[roots[i]])});
  }
  ArrayRequire(spatial_defect < 1e-10, ArrayErrorCode::kNumeric);
  msg::println("H2 fixed-Ms spatial spectrum defect {:.3e} Eh", spatial_defect);

  const auto csf =
      Method<decltype(input), SpinCSFFCI,
             SymmetrySpec<Group, FixedTotalSpin>>::Bind(input, backend);
  const std::array spatial_labels{labels[0], labels[2]};
  std::array<double, 3> singlets{};
  std::array<double, 1> triplet{};
  constexpr CISTPOptions graph{.cached_link_bytes = 4096,
                               .csf_sigma = CISpinCSFSigma::kGraph};
  auto gerade_singlets = csf.PrepareSTP({0, {spatial_labels, 0}}, graph);
  auto ungerade_singlet = csf.PrepareSTP({0, {spatial_labels, 1}}, graph);
  auto ungerade_triplet = csf.PrepareSTP({2, {spatial_labels, 1}}, graph);
  const auto singlet_vector =
      spectrum(gerade_singlets, std::span(singlets).first(2));
  spectrum(ungerade_singlet, std::span(singlets).subspan(2));
  const auto triplet_vector = spectrum(ungerade_triplet, triplet);
  std::ranges::sort(singlets);
  double spin_defect = std::abs(triplet[0] - full_spectrum[1]);
  for (std::size_t i = 0; i < singlets.size(); ++i) {
    spin_defect = std::max(
        spin_defect, std::abs(singlets[i] - full_spectrum[i ? i + 3 : 0]));
  }
  ArrayRequire(spin_defect < 1e-10, ArrayErrorCode::kNumeric);
  msg::println("H2 fixed-S CSF spectrum defect {:.3e} Eh", spin_defect);

  std::array<double, 16> d_values{};
  std::array<double, 256> gamma_values{};
  const NDArray<double, 2> d(d_values, {4, 4});
  const NDArray<double, 4> gamma(gamma_values, {4, 4, 4, 4});
  const NDArray<const double, 1> singlet(singlet_vector, {2}),
      stretched_triplet(triplet_vector, {1});
  std::array<double, 4> spin_free_one{};
  std::array<double, 16> spin_free_two{};
  const NDArray<double, 2> one(spin_free_one, {2, 2});
  const NDArray<double, 4> two(spin_free_two, {2, 2, 2, 2});
  gerade_singlets.SpinFreeRDMInto(singlet, singlet, one, two);
  auto rdm_energy = spatial.core_energy;
  for (std::size_t p = 0; p < 2; ++p) {
    for (std::size_t q = 0; q < 2; ++q) {
      rdm_energy += spatial.one_body[0].At({q, p}) * one.At({p, q});
      for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t s = 0; s < 2; ++s) {
          rdm_energy +=
              .5 * spatial.same_spin[0].At({r, p, s, q}) * two.At({p, q, r, s});
        }
      }
    }
  }
  const auto rdm_defect = std::abs(rdm_energy - full_spectrum[0]);
  ArrayRequire(rdm_defect < 1e-10, ArrayErrorCode::kNumeric);
  msg::println("H2 spin-free CSF density energy defect {:.3e} Eh", rdm_defect);

  gerade_singlets.RDM1Into(singlet, ungerade_triplet, stretched_triplet, d);
  gerade_singlets.RDM2Into(singlet, ungerade_triplet, stretched_triplet, gamma);
  double norm = 0., contraction_defect = 0.;
  for (std::size_t p = 0; p < 4; ++p) {
    for (std::size_t q = 0; q < 4; ++q) {
      const auto value = d.At({p, q});
      ArrayRequire(
          (p < 2 && q >= 2 && blocked_labels[p] != blocked_labels[q]) ||
              std::abs(value) < 1e-13,
          ArrayErrorCode::kNumeric);
      norm += value * value;
      double contracted = 0.;
      for (std::size_t r = 0; r < 4; ++r) {
        contracted += gamma.At({p, r, q, r});
      }
      contraction_defect =
          std::max(contraction_defect, std::abs(contracted - value));
    }
  }
  ArrayRequire(std::abs(norm - 1.) < 1e-12 && contraction_defect < 1e-12,
               ArrayErrorCode::kNumeric);
  msg::println(
      "H2 singlet-triplet transition norm {:.12f}, contraction defect {:.3e}",
      std::sqrt(norm), contraction_defect);

  // Select the unoccupied orbital first and the doubly occupied MO last.
  const std::array selected{input.identity.columns[1],
                            input.identity.columns[0]};
  input.identity.columns = selected;
  const auto reverse = NDArraySlice::Range({}, {}, -1);
  input.one_body = input.one_body.SliceAxis(0, reverse).SliceAxis(1, reverse);
  for (std::size_t axis = 0; axis < 4; ++axis) {
    input.chemists = input.chemists.SliceAxis(axis, reverse);
  }
  std::array<double, 1> effective_one{}, frozen_energy{};
  auto frozen =
      FreezeRestrictedCIInto(input, NDArray<double, 2>(effective_one, {1, 1}));
  const auto frozen_solver =
      Method<decltype(frozen), SpinCSFFCI,
             SymmetrySpec<Group, FixedTotalSpin>>::Bind(frozen, backend);
  auto vacuum = frozen_solver.PrepareSTP({0,
                                          {std::span(spatial_labels).last(1), 0,
                                           std::span(spatial_labels).first(1)}},
                                         graph);
  spectrum(vacuum, frozen_energy);
  const auto frozen_defect = std::abs(frozen_energy[0] - rhf_energy);
  ArrayRequire(frozen_defect < 1e-12, ArrayErrorCode::kNumeric);
  msg::println("H2 frozen CSF vacuum RHF energy defect {:.3e} Eh",
               frozen_defect);
}

static void RunH2FCI(ExecutionContext& context) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g")
                       .MaxMemory(64)
                       .Build();
  RHF mf(mol);
  mf.WithBackend(GtoBackend::kLibcint);
  const auto reference = mf.Run(context);
  ArrayRequire(reference.Report().converged && reference.Report().rank == 2 &&
                   reference.Frame().dimension == 2,
               ArrayErrorCode::kNumeric);

  const std::array<std::size_t, 2> active{0, 1};
  BasisHash orbital_hash;
  const auto coefficients = reference.Coefficients();
  for (std::size_t i = 0; i < coefficients.Size(); ++i) {
    orbital_hash.Word(std::bit_cast<std::uint64_t>(
        coefficients.Read(coefficients.LinearOffset(i))));
  }
  const AO2MODataVersion orbitals_version{orbital_hash.Finish(), 1};
  const AO2MODataVersion hamiltonian_version{reference.Identity(), 1};
  const AO2MOReference<double> orbitals(reference, orbitals_version);
  const auto selected = orbitals.Select(active);
  const auto identity =
      ValidateCIOrbitals(selected, reference.Overlap(), hamiltonian_version);
  const auto request = GeneralAO2MO(selected, selected, selected, selected);
  const auto frame = reference.Frame();
  const std::array frames{frame, frame, frame, frame};

  std::array<double, 16> ao_values{}, g_values{};
  std::array<double, 4> coefficient_values{}, tmp_values{}, h_values{};
  const NDArray<double, 4> ao(ao_values, {2, 2, 2, 2});
  const NDArray<double, 4> g(g_values, {2, 2, 2, 2});
  const NDArray<double, 2> c(coefficient_values, {2, 2});
  const NDArray<double, 2> tmp(tmp_values, {2, 2});
  const NDArray<double, 2> h(h_values, {2, 2});
  const auto allocator = mol.GetAllocator();
  {
    GtoRequest eri_request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                           AoRepresentation::kSpherical);
    eri_request.memory_mode = GtoMemoryMode::kAllowExternal;
    eri_request.schwarz_cutoff = 0;
    const GtoPlan ao_plan(eri_request, mol.View(), GtoSymmetry::kS1, allocator,
                          mol.ResourceOwner()->AvailableBytes());
    MatchAO2MORequest(context, {ao_plan.Key(), 1}, frames, request);
    auto local = context.Local();
    ao_plan.Into(mol.View(), ao.AsDynamic(), allocator, local);
    selected.PackInto(c);
    MatmulInto(reference.Hcore(), c, tmp);
    MatmulInto(c.Adjoint(), tmp, h);
    AO2MODenseWorkspace<double> transform(
        frames, request, allocator, mol.ResourceOwner()->AvailableBytes());
    transform.ExecuteInto(ao.AsConst(), g);
  }

  CIHamiltonianView<double> input{identity,
                                  h.AsConst(),
                                  g.AsConst(),
                                  mol.View().electrons,
                                  NuclearRepulsion(mol.View()),
                                  CIOrbitalLayout::kInterleavedSpatial};
  CILocalBackend backend{mol};
  const auto solver =
      Method<decltype(input), SpinOrbitalFCI, NoSymmetry>::Bind(input, backend);
  constexpr std::size_t kDimension = 6;
  ArrayRequire(solver.Dimension() == kDimension);
  std::array<double, kDimension * kDimension> initial_values{};
  const NDArray<double, 2> initial(initial_values, {kDimension, kDimension});
  for (std::size_t i = 0; i < kDimension; ++i) {
    initial.At({i, i}) = 1.;
  }

  EigenSolverOptions options;
  options.nroots = kDimension;
  options.tolerance.absolute = 1e-11;
  options.tolerance.relative = 0;
  options.restart_cluster_gap = 1e-10;
  const auto plan = solver.Plan(options);
  const auto result = solver.Solve(initial.AsConst(), options);
  ArrayRequire(result.report.converged_roots == options.nroots,
               ArrayErrorCode::kNumeric);
  // PySCF 2.14.0, using this repository's basis coefficients and all three
  // (Nalpha, Nbeta) sectors of the two-electron space.
  constexpr std::array<double, kDimension> kReference{
      -1.13728383465215, -.53077336438389, -.53077336438389,
      -.53077336438389,  -.16835244165247, .48314265744782};
  context.Validate([&] {
    CheckH2Inversion(input, c.AsConst(), backend, kReference,
                     reference.Report().VariationalEnergy());
  });
  const NDArraySpace<double> geometry(kDimension);
  double orthogonality = 0;
  for (std::size_t i = 0; i < options.nroots; ++i) {
    const auto root = result.Roots()[i];
    ArrayRequire(root.verified && root.residual <= root.threshold &&
                     std::abs(root.value - kReference[i]) < 1e-10,
                 ArrayErrorCode::kNumeric);
    msg::println("Root {}  E = {:.12f} Eh  residual = {:.3e}", i, root.value,
                 root.residual);
    for (std::size_t j = 0; j < options.nroots; ++j) {
      orthogonality = std::max(
          orthogonality,
          std::abs(geometry.Dotc(result.State(i), result.State(j)) - (i == j)));
    }
  }

  auto op = solver.PrepareOperator();
  std::array<double, 16> d_values{};
  std::array<double, 256> gamma_values{};
  const NDArray<double, 2> d(d_values, {4, 4});
  const NDArray<double, 4> gamma(gamma_values, {4, 4, 4, 4});
  op.RDM1Into(result.State(0), result.State(0), d);
  op.RDM2Into(result.State(0), result.State(0), gamma);
  double trace = 0, pair_trace = 0, energy = input.core_energy;
  for (std::size_t p = 0; p < 4; ++p) {
    trace += d.At({p, p});
    for (std::size_t q = 0; q < 4; ++q) {
      energy += input.OneBody(q, p) * d.At({p, q});
      pair_trace += gamma.At({p, q, p, q});
      for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t s = 0; s < 4; ++s) {
          energy +=
              .25 * input.Antisymmetrized(r, s, p, q) * gamma.At({p, q, r, s});
        }
      }
    }
  }
  op.RDM1Into(result.State(0), result.State(1), d);
  double transition_trace = 0;
  for (std::size_t p = 0; p < 4; ++p) {
    transition_trace += d.At({p, p});
  }
  ArrayRequire(orthogonality < 1e-12 && std::abs(trace - 2) < 1e-12 &&
                   std::abs(pair_trace - 2) < 1e-12 &&
                   std::abs(energy - result.Values()[0]) < 1e-12 &&
                   std::abs(transition_trace) < 1e-12,
               ArrayErrorCode::kNumeric);
  msg::println("CI workspace and output {} bytes  orthogonality defect {:.3e}",
               plan.Bytes(), orthogonality);
  msg::println(
      "RDM traces {:.12f} {:.12f}  transition trace {:.3e}  "
      "energy defect {:.3e}",
      trace, pair_trace, transition_trace,
      std::abs(energy - result.Values()[0]));

  constexpr std::array<std::size_t, 2> kPartition{2, 2};
  auto stp =
      solver.PrepareSTP(kPartition, {.cached_link_bytes = 64 * 1024}, &context);
  const auto& distributed = stp.DistributedSpace();
  auto guesses = distributed.MakeBank(kDimension, allocator);
  auto states = distributed.MakeBank(kDimension, allocator);
  const auto guess = distributed.Bind(guesses);
  const auto state = distributed.Bind(states);
  distributed.WithLocal(guess, [&](auto tile) {
    FillInto(tile, 0.);
    for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
      tile.At({i, distributed.LocalBegin() + i}) = 1.;
    }
  });
  options.orthogonalization.method = GramSchmidt::kCgs2;
  const auto eigen = EigenWorkspace(distributed, options);
  const auto metadata =
      distributed.BankRequirements(eigen.Vectors()).metadata_bytes;
  Buffer<std::byte> backing;
  Buffer<double> diagonal;
  std::optional<SolverWorkspace<GlobalArraySpace<double>>> workspace;
  context.Validate([&] {
    const auto new_bytes =
        ArraySizeAdd(ArraySizeAdd(eigen.Bytes(), metadata),
                     ArrayMultiply(distributed.LocalRows(), sizeof(double)));
    ArrayRequire(new_bytes <= mol.ResourceOwner()->AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    auto allocation = eigen.Allocate(allocator);
    ArrayRequire(static_cast<bool>(allocation), ArrayErrorCode::kWorkspace);
    backing = std::move(allocation).Value();
    diagonal = AllocateSolverBuffer<double>(allocator, distributed.LocalRows());
    workspace.emplace(eigen, distributed, backing.Span());
  });
  workspace->PrepareVectorBank(allocator, metadata);
  std::array<double, kDimension> energies{};
  std::array<EigenRootReport, kDimension> roots{};
  const auto report =
      stp.SolveInto(distributed.ReadOnly(guess), energies, state, roots,
                    options, *workspace, diagonal.Span());
  context.Require(report.converged_roots == kDimension,
                  ArrayErrorCode::kNumeric);
  const auto result_block = distributed.ReadOnly(state);
  for (std::size_t i = 0; i < kDimension; ++i) {
    context.Require(std::abs(energies[i] - kReference[i]) < 1e-10 &&
                        roots[i].verified && roots[i].residual < 1e-11,
                    ArrayErrorCode::kNumeric);
    for (std::size_t j = 0; j < kDimension; ++j) {
      const double error =
          std::abs(distributed.Dotc(distributed.Column(result_block, i),
                                    distributed.Column(result_block, j)) -
                   (i == j));
      ArrayRequire(error < 1e-12, ArrayErrorCode::kNumeric);
    }
    if (context.Rank() == 0) {
      msg::println(
          "STP on {} ranks, root {}  E = {:.12f} Eh  residual = {:.3e}",
          context.Size(), i, energies[i], roots[i].residual);
    }
  }
  const auto ground = distributed.Column(result_block, 0);
  const bool receiving = context.Rank() == 0;
  stp.RDM1Into(ground, ground, receiving ? d : NDArray<double, 2>{});
  std::array<double, 256> stp_gamma_values{};
  const NDArray<double, 4> stp_gamma(stp_gamma_values, {4, 4, 4, 4});
  stp.RDM2Into(ground, ground, receiving ? stp_gamma : NDArray<double, 4>{});
  context.Validate([&] {
    if (!receiving) {
      return;
    }
    double trace = 0., energy = input.core_energy, density_defect = 0.;
    for (std::size_t p = 0; p < 4; ++p) {
      trace += d.At({p, p});
      for (std::size_t q = 0; q < 4; ++q) {
        energy += input.OneBody(q, p) * d.At({p, q});
        for (std::size_t r = 0; r < 4; ++r) {
          for (std::size_t s = 0; s < 4; ++s) {
            const auto value = stp_gamma.At({p, q, r, s});
            energy += .25 * input.Antisymmetrized(r, s, p, q) * value;
            density_defect = std::max(density_defect,
                                      std::abs(value - gamma.At({p, q, r, s})));
          }
        }
      }
    }
    const auto energy_defect = std::abs(energy - energies[0]);
    ArrayRequire(std::abs(trace - input.electrons) < 1e-12 &&
                     energy_defect < 1e-12 && density_defect < 1e-12,
                 ArrayErrorCode::kNumeric);
    msg::println(
        "STP RDM on {} ranks  energy defect {:.3e}  2-RDM defect {:.3e}",
        context.Size(), energy_defect, density_defect);
  });
}

}  // namespace autoqc

int main(int argc, char** argv) {
  try {
    const autoqc::RuntimeOptions topology{
        .use_mpi = std::getenv("AUTOQC_FCI_STP_MPI") != nullptr,
        .topology = {.max_ranks_per_node = 2,
                     .node_threads = 4,
                     .node_memory_bytes = 256UZ * 1024 * 1024}};
    autoqc::Runtime runtime(topology, &argc, &argv);
    autoqc::ExecutionContext context(runtime);
    try {
      autoqc::RunH2FCI(context);
    } catch (...) {
      context.Close();
      runtime.Shutdown();
      throw;
    }
    context.Close();
    runtime.Shutdown();
  } catch (const std::exception& error) {
    autoqc::msg::println<0>(stderr, "H2 FCI error: {}", error.what());
    return 1;
  }
}
