#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <span>
#include <tuple>
#include <utility>

#include "ci/relativistic.hpp"
#include "ci/stp_sigma.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "scf/composition.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/symmetry.hpp"
#include "utils/msg.hpp"

namespace autoqc {

using Group = DoublePointGroupTable<PointGroup::kD2h>;
using Symmetry = SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>;
using Integrals = CIDenseSpinorInput<Rkb4C, Symmetry>;
using Scalar = Integrals::Scalar;
using Operator = CISTPOperator<Scalar, Group>;
using Spectrum = std::array<double, 3>;

constexpr auto kModes = 14UZ, kElectrons = 7UZ, kFrozen = 6UZ;
constexpr std::array<std::size_t, 3> kWidths{4, 6, 4};
constexpr std::array<std::uint16_t, 2> kFermionIrreps{Group::kBaseOrder,
                                                      Group::kBaseOrder + 1};

static std::pair<std::size_t, Spectrum> SolveIonSector(
    CIHamiltonianView<Scalar> input, CIDoubleGroupKramersSelection selection,
    const Mole& molecule, ExecutionContext& context) {
  constexpr auto kRoots = std::tuple_size_v<Spectrum>;
  constexpr CISTPOptions kTiles{
      .spectators = 32, .pair_rows = 32, .roots = kRoots};
  const auto allocator = molecule.GetAllocator();
  Operator op(input, kWidths, selection, kTiles, allocator,
              molecule.MaxMemoryBytes(), &context);
  const auto& space = op.DistributedSpace();
  constexpr std::size_t kSeeds = 2 * kRoots;
  auto from = space.MakeBank(kSeeds, allocator);
  auto to = space.MakeBank(kRoots, allocator);
  const auto initial = space.Bind(from), states = space.Bind(to);
  space.WithLocal(initial, [&](auto tile) {
    for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
      const double address = 1 + space.LocalBegin() + i;
      for (std::size_t j = 0; j < kSeeds; ++j) {
        tile.At({i, j}) = std::sin(.337 * address * (j + 1)) +
                          .25 * std::cos(.157 * address * (j + 2));
      }
    }
  });
  EigenSolverOptions controls;
  controls.nroots = controls.block_size = kRoots;
  controls.tolerance = {2e-10, 0.};
  controls.max_iterations = 180;
  controls.max_subspace = 36;
  controls.restart_keep = 10;
  controls.orthogonalization.method = GramSchmidt::kCgs2;
  const auto plan = EigenWorkspace(space, controls);
  auto backing = plan.Allocate(allocator);
  context.Require(bool(backing), ArrayErrorCode::kWorkspace);
  SolverWorkspace work(plan, space, backing.Value().Span());
  work.PrepareVectorBank(allocator,
                         space.BankRequirements(plan.Vectors()).metadata_bytes);
  Buffer<double> diagonal;
  context.Validate([&] {
    diagonal = AllocateSolverBuffer<double>(allocator, space.LocalRows());
  });
  Spectrum energies{};
  std::array<EigenRootReport, kRoots> roots{};
  const auto report = op.SolveInto(space.ReadOnly(initial), energies, states,
                                   roots, controls, work, diagonal.Span());
  context.Require(report.converged_roots == kRoots &&
                      std::ranges::all_of(roots,
                                          [](const auto& root) {
                                            return root.verified &&
                                                   root.residual <= 2e-10;
                                          }),
                  ArrayErrorCode::kNumeric);

  const auto vectors = space.ReadOnly(states);
  for (std::size_t i = 0; i < kRoots; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      context.Require(std::abs(space.Dotc(space.Column(vectors, i),
                                          space.Column(vectors, j)) -
                               double(i == j)) < 1e-12,
                      ArrayErrorCode::kNumeric);
    }
    if (!context.Rank()) {
      msg::println(
          "N2+ irrep {} row {} root {}  E = {:.12f} Eh  residual = {:.3e}",
          selection.sector.irrep, selection.sector.row, i, energies[i],
          roots[i].residual);
    }
  }

  if (selection.sector.irrep == Group::kBaseOrder && !selection.sector.row) {
    using Density = Operator::DensityScalar;
    const auto root = context.Size() - 1;
    const bool owns = context.Rank() == root;
    Buffer<Density> d, g;
    context.Validate([&] {
      if (owns) {
        d = AllocateSolverBuffer<Density>(allocator, kModes * kModes);
        g = AllocateSolverBuffer<Density>(allocator,
                                          kModes * kModes * kModes * kModes);
      }
    });
    const auto one = owns ? NDArray<Density, 2>(d.Span(), {kModes, kModes})
                          : NDArray<Density, 2>{};
    const auto two =
        owns ? NDArray<Density, 4>(g.Span(), {kModes, kModes, kModes, kModes})
             : NDArray<Density, 4>{};
    for (std::size_t state = 0; state < 2; ++state) {
      const auto bra = space.Column(vectors, 0);
      const auto ket = space.Column(vectors, state);
      op.RDM1Into(bra, ket, one, root);
      op.RDM2Into(bra, ket, two, root);
      context.Validate([&] {
        if (!owns) {
          return;
        }
        const auto overlap = double(state == 0);
        Scalar trace{}, energy = input.core_energy * overlap;
        double contraction = 0.;
        for (std::size_t p = 0; p < kModes; ++p) {
          trace += one.At({p, p});
          for (std::size_t q = 0; q < kModes; ++q) {
            Scalar contracted{};
            energy += input.OneBody(q, p) * one.At({p, q});
            for (std::size_t r = 0; r < kModes; ++r) {
              contracted += two.At({p, r, q, r});
              for (std::size_t s = 0; s < kModes; ++s) {
                energy += .25 * input.Antisymmetrized(r, s, p, q) *
                          two.At({p, q, r, s});
              }
            }
            contraction = std::max(
                contraction,
                std::abs(contracted - double(kElectrons - 1) * one.At({p, q})));
          }
        }
        ArrayRequire(std::abs(trace - overlap * kElectrons) < 2e-11 &&
                         contraction < 2e-11 &&
                         std::abs(energy - overlap * energies[state]) < 3e-10,
                     ArrayErrorCode::kNumeric);
      });
    }
  }
  auto other = selection;
  other.sector.row ^= 1U;
  const auto remaining = molecule.ResourceOwner()->AvailableBytes();
  Operator partner(input, kWidths, other, kTiles, allocator, remaining,
                   &context);
  const auto& partner_space = partner.DistributedSpace();
  auto partner_states = partner_space.MakeBank(kRoots, allocator);
  auto partner_images = partner_space.MakeBank(kRoots, allocator);
  const auto mate = partner_space.Bind(partner_states);
  const auto image = partner_space.Bind(partner_images);
  op.CopyPartnerRowInto(vectors, partner, mate);
  partner.ApplyBlock(partner_space.ReadOnly(mate), image);
  for (std::size_t i = 0; i < kRoots; ++i) {
    const auto state = partner_space.Column(mate, i);
    const auto residual = partner_space.Column(image, i);
    partner_space.Axpy(-energies[i], state, residual);
    const auto norm = partner_space.Norm(residual);
    context.Require(norm <= controls.tolerance.absolute,
                    ArrayErrorCode::kNumeric);
    if (!context.Rank()) {
      msg::println(
          "N2+ irrep {} row {} root {}  E = {:.12f} Eh  residual = {:.3e}",
          other.sector.irrep, other.sector.row, i, energies[i], norm);
    }
  }
  return {op.Dimension() + partner.Dimension(), energies};
}

static void RunOddDiracFCI(ExecutionContext& context) {
  constexpr double kHalfBondBohr = .55 / .52917721092;
  const auto molecule = Mole::Create()
                            .Bohr()
                            .Atom("N", 0, 0, -kHalfBondBohr)
                            .Atom("N", 0, 0, kHalfBondBohr)
                            .Basis("sto-3g", 1)
                            .MaxMemory(512)
                            .Build();
  std::array<std::size_t, kModes + kFrozen> electronic{};
  const auto active = std::span(electronic).last<kModes>();
  const auto frozen = std::span(electronic).first<kFrozen>();
  std::array<std::uint16_t, kModes / 2> labels{};
  std::array<std::uint16_t, kFrozen / 2> frozen_labels{};
  std::array<std::size_t, kModes> partners{};
  std::array<std::size_t, kFrozen> frozen_partners{};
  std::array<std::uint8_t, kModes> phases{};
  std::array<std::uint8_t, kFrozen> frozen_phases{};
  const auto integrals = [&] {
    constexpr DiracOptions physical{};
    const auto hamiltonian = MakeDiracElectronicHamiltonian<physical>();
    DHF<physical> mf(molecule);
    SCFOptions controls;
    controls.energy_tolerance = 1e-12;
    controls.gradient_tolerance = controls.density_tolerance = 1e-9;
    mf.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kMinao)
        .WithOptions(controls);
    const auto problem =
        Method<decltype(hamiltonian), GhfWaveFunction, Symmetry>::Bind(
            hamiltonian, mf);
    std::optional<SCFResult<std::complex<double>>> reference;
    std::exception_ptr failure;
    try {
      auto local = context.Local();
      reference.emplace(problem.Run(local));
      local.Close();
      ArrayRequire(reference->Report().converged &&
                       std::abs(reference->Report().VariationalEnergy() +
                                107.54431502334553) < 2e-9,
                   ArrayErrorCode::kNumeric);
      RkbSCFOrbitals::ElectronicColumnsInto(reference->Energies(),
                                            physical.light_speed, electronic);
      const auto state = reference->PointGroupState();
      std::array<std::uint16_t, electronic.size() / 2> electronic_labels{};
      CIDoubletLabelsInto<Group>(state, electronic, electronic_labels);
      // Freeze complete doublets by energy, across irreps.
      std::array<std::array<std::size_t, 2>, electronic.size() / 2> doublets{};
      for (std::size_t i = 0; i < doublets.size(); ++i) {
        doublets[i] = {electronic[2 * i], electronic[2 * i + 1]};
      }
      std::ranges::sort(doublets, [&](const auto& a, const auto& b) {
        return reference->Energies()[a[0]] < reference->Energies()[b[0]];
      });
      for (std::size_t i = 0; i < doublets.size(); ++i) {
        electronic[2 * i] = doublets[i][0];
        electronic[2 * i + 1] = doublets[i][1];
      }
      CIDoubletLabelsInto<Group>(state, active, labels);
      CIDoubletLabelsInto<Group>(state, frozen, frozen_labels);
      CIDoubletKramersActionInto(state, active, partners, phases);
      CIDoubletKramersActionInto(state, frozen, frozen_partners, frozen_phases);
    } catch (...) {
      failure = std::current_exception();
    }
    context.Validate([&] {
      if (failure) {
        std::rethrow_exception(failure);
      }
    });
    return Integrals::PrepareKramersPackedCollective(problem, *reference,
                                                     frozen, active, context);
  }();
  auto input = integrals.View();
  context.Require(input.electrons == kElectrons + 1, ArrayErrorCode::kLayout);
  // Ionize within the neutral molecule's fixed no-pair projector.
  --input.electrons;
  ++input.identity.hamiltonian.revision;

  const MonomialAntiunitaryAction action{partners, phases, -1};
  const MonomialAntiunitaryAction frozen_action{frozen_partners, frozen_phases,
                                                -1};
  std::array<double, 2 * std::tuple_size_v<Spectrum>> unique{};
  std::size_t offset = 0, total = 0;
  for (const auto irrep : kFermionIrreps) {
    const CIDoubleGroupSelection sector{labels, irrep, 0, frozen_labels};
    const auto [dimension, energies] = SolveIonSector(
        input, {sector, action, frozen_action}, molecule, context);
    for (const auto energy : energies) {
      unique[offset++] = energy;
    }
    total += dimension;
  }
  context.Require(total == 3432, ArrayErrorCode::kLayout);
  std::ranges::sort(unique);
  // PySCF 2.14 all-electron RKB/DC orbitals and an independent full 3432-state
  // determinant diagonalization in the same frozen-core neutral projector.
  constexpr Spectrum expected{-107.19043432606850, -107.07858111057795,
                              -107.07834507967805};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    context.Require(std::abs(unique[i] - expected[i]) < 2e-9,
                    ArrayErrorCode::kNumeric);
  }
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(
      autoqc::RuntimeOptions{
          .use_mpi = std::getenv("AUTOQC_FCI_STP_MPI") != nullptr,
          .topology = {.max_ranks_per_node = 2,
                       .node_threads = 4,
                       .node_memory_bytes = 2UZ * 1024 * 1024 * 1024}},
      &argc, &argv);
  autoqc::ExecutionContext context(runtime);
  try {
    autoqc::RunOddDiracFCI(context);
  } catch (...) {
    context.Close();
    runtime.Shutdown();
    throw;
  }
  context.Close();
  runtime.Shutdown();
} catch (const std::exception& error) {
  autoqc::msg::println<0>(stderr, "N2+ Dirac FCI: {}", error.what());
  return 1;
}
