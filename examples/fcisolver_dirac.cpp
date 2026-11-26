#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>

#include "ci/casci.hpp"
#include "ci/fcisolver.hpp"
#include "ci/pair_storage.hpp"
#include "ci/relativistic.hpp"
#include "mol/mole_builder.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/msg.hpp"

namespace autoqc {

using DiracScalar = std::complex<double>;
constexpr std::size_t kDiracModes = 6, kDiracDimension = 15;
using SpinorSpectrum = std::array<double, kDiracDimension>;

static void CheckInactiveSpace(CIHamiltonianView<DiracScalar> all,
                               CIHamiltonianView<DiracScalar> active,
                               const SCFResult<DiracScalar>& reference,
                               std::string_view label) {
  const auto ncore = active.identity.frozen_columns.size();
  const auto modes = active.Modes();
  auto core = all.core_energy;
  for (std::size_t i = 0; i < ncore; ++i) {
    core += all.OneBody(i, i).real();
    for (std::size_t j = 0; j < i; ++j) {
      core += all.Antisymmetrized(j, i, j, i).real();
    }
  }
  auto defect = std::abs(core - active.core_energy);
  for (std::size_t p = 0; p < modes; ++p) {
    for (std::size_t q = 0; q < modes; ++q) {
      auto h = all.OneBody(ncore + p, ncore + q);
      for (std::size_t i = 0; i < ncore; ++i) {
        h += all.Antisymmetrized(i, ncore + p, i, ncore + q);
      }
      defect = std::max(defect, std::abs(h - active.OneBody(p, q)));
      for (std::size_t r = 0; r < modes; ++r) {
        for (std::size_t s = 0; s < modes; ++s) {
          const auto a = ncore + p, b = ncore + q, c = ncore + r, d = ncore + s;
          const auto expected =
              all.chemists.At({a, c, b, d}) - all.chemists.At({a, d, b, c});
          defect = std::max(
              defect, std::abs(active.Antisymmetrized(p, q, r, s) - expected));
        }
      }
    }
  }
  const auto determinant =
      active.core_energy + (active.OneBody(0, 0) + active.OneBody(1, 1) +
                            active.Antisymmetrized(0, 1, 0, 1))
                               .real();
  const auto reference_defect =
      std::abs(determinant - reference.Report().VariationalEnergy());
  ArrayRequire(defect < 1e-11 && reference_defect < 1e-10,
               ArrayErrorCode::kNumeric);
  msg::println("{} frozen-core defect {:.3e}  SCF determinant defect {:.3e} Eh",
               label, defect, reference_defect);
}

static SpinorSpectrum SpinorWedgeSpectrum(CIHamiltonianView<DiracScalar> input,
                                          Allocator allocator,
                                          const SpinorSpectrum& reference,
                                          std::string_view label) {
  using T = DiracScalar;
  constexpr auto d = kDiracDimension;
  std::array<T, d * d> raw{}, eigenvectors{};
  const NDArray<T, 2> matrix(raw, {d, d}), vectors(eigenvectors, {d, d});
  std::array<std::array<std::size_t, 2>, d> pairs{};
  std::size_t next = 0;
  for (std::size_t q = 1; q < kDiracModes; ++q) {
    for (std::size_t p = 0; p < q; ++p) {
      pairs[next++] = {p, q};
    }
  }
  const auto h = input.one_body;
  double imaginary = 0., cross_partition = 0.;
  for (std::size_t i = 0; i < d; ++i) {
    const auto [p, q] = pairs[i];
    for (std::size_t j = 0; j < d; ++j) {
      const auto [r, s] = pairs[j];
      const auto element =
          double(q == s) * h.At({p, r}) - double(q == r) * h.At({p, s}) -
          double(p == s) * h.At({q, r}) + double(p == r) * h.At({q, s}) +
          input.Antisymmetrized(p, q, r, s) +
          double(i == j) * input.core_energy;
      matrix.At({i, j}) = element;
      imaginary = std::max(imaginary, std::abs(element.imag()));
      if (std::size_t(p < 3) + (q < 3) != std::size_t(r < 3) + (s < 3)) {
        cross_partition = std::max(cross_partition, std::abs(element));
      }
    }
  }
  ArrayRequire(imaginary > 1e-10 && cross_partition > 1e-10,
               ArrayErrorCode::kNumeric);
  const NDArraySpace<T> space(d);
  const auto plan = SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
      space, 0, 0, 0, 0, EighWorkspace<T>(d));
  auto backing = plan.Allocate(allocator);
  ArrayRequire(bool(backing), ArrayErrorCode::kWorkspace);
  SolverWorkspace work(plan, space, backing.Value().Span());
  std::array<double, d> energies{};
  ArrayRequire(EighInto(matrix.AsConst(), NDArray<double, 1>(energies, {d}),
                        vectors, work.Lapack()) == 0,
               ArrayErrorCode::kNumeric);
  double defect = 0.;
  for (std::size_t i = 0; i < d; ++i) {
    defect = std::max(defect, std::abs(energies[i] - reference[i]));
  }
  ArrayRequire(defect < 2e-9, ArrayErrorCode::kNumeric);
  msg::println(
      "{} imaginary matrix element {:.3e}  cross-partition coupling {:.3e} Eh",
      label, imaginary, cross_partition);
  msg::println("{} full spectrum vs PySCF defect {:.3e} Eh", label, defect);
  return energies;
}

template <class Input, class Reference>
static void CheckSpinorFCI(
    ExecutionContext& context, const Mole& mol, const Reference& problem,
    const SpinorSpectrum& expected,
    std::optional<CIPairRowsTarget<DiracScalar>> target = {},
    StorageFaults* faults = nullptr) {
  using T = DiracScalar;
  constexpr bool dirac = std::same_as<Input, CIDiracInput>;
  constexpr std::string_view label = dirac ? "4C" : "native 2C";
  auto local = context.Local();
  std::optional<Input> data;
  bool prepared = false;
  try {
    const auto reference = problem.Run(local);
    std::array<std::size_t, 14> electronic{};
    if constexpr (dirac) {
      RkbSCFOrbitals::ElectronicColumnsInto(
          reference.Energies(), Reference::Model::kDiracOptions.light_speed,
          electronic);
    } else {
      std::iota(electronic.begin(), electronic.end(), 0UZ);
    }
    const auto frozen = std::span(electronic).first(8);
    const auto active = std::span(electronic).last(kDiracModes);
    if (!target) {
      const CASCI casci(problem, reference, {active, frozen});
      ArrayRequire(std::ranges::equal(casci.ActiveOrbitals(), active) &&
                       std::ranges::equal(casci.InactiveOrbitals(), frozen) &&
                       casci.ActiveElectrons() == 2 &&
                       casci.ActiveSpaceDimension() == kDiracDimension,
                   ArrayErrorCode::kShape);
      casci.WithFCISolver(context, [&](const auto& solver) {
        ArrayRequire(solver.Dimension() == casci.ActiveSpaceDimension(),
                     ArrayErrorCode::kShape);
      });
    }
    data.emplace(problem, reference, frozen, active, local,
                 SpinorMOIntegralLayout::kCanonicalPairs, target);
    const auto prepared_input = data->View();
    ArrayRequire(
        prepared_input.identity.frame.dimension == (dirac ? 28 : 14) &&
            prepared_input.identity.projection ==
                (dirac ? CIProjection::kDiracNoPair
                       : CIProjection::kNativeSpinor) &&
            prepared_input.electrons == 2 &&
            prepared_input.Modes() == kDiracModes &&
            prepared_input.HasCanonicalPairs() &&
            prepared_input.pair_rows.has_value() == target.has_value() &&
            prepared_input.pair_integrals.has_value() != target.has_value() &&
            prepared_input.chemists.Size() == 0 &&
            std::ranges::equal(prepared_input.identity.columns, active) &&
            std::ranges::equal(prepared_input.identity.frozen_columns, frozen),
        ArrayErrorCode::kLayout);
    if (context.Rank() == 0) {
      const Input full(problem, reference, {}, electronic, local);
      CheckInactiveSpace(full.View(), prepared_input, reference, label);
      std::array<std::size_t, kDiracModes> invalid{};
      std::ranges::copy(active, invalid.begin());
      // The last active column is virtual, so the occupied selection stays
      // intact.
      for (auto wrong :
           {dirac ? 0UZ : electronic.size(), active.front(), frozen.front()}) {
        invalid.back() = wrong;
        bool rejected = false;
        try {
          (void)Input(problem, reference, frozen, invalid, local);
        } catch (const ArrayError& error) {
          rejected = error.Code() == ArrayErrorCode::kLayout;
        }
        ArrayRequire(rejected, ArrayErrorCode::kLayout);
      }
    }
    prepared = true;
  } catch (const std::exception& error) {
    msg::println<0>(stderr, "{} preparation on rank {}: {}", label,
                    context.Rank(), error.what());
  }
  context.Require(prepared, ArrayErrorCode::kLayout);
  const auto input = data->View();
  const auto allocator = mol.GetAllocator();
  std::array<double, kDiracDimension> reference_values{};
  context.Validate([&] {
    if (context.Rank() == 0) {
      reference_values = SpinorWedgeSpectrum(input, allocator, expected, label);
    }
  });
  context.Broadcast(std::span(reference_values), 0);

  CILocalBackend backend{mol};
  using Group = DoublePointGroupTable<PointGroup::kC1>;
  const auto solver =
      Method<decltype(input), SpinorFCI, SymmetrySpec<Group>>::Bind(input,
                                                                    backend);
  constexpr std::array<std::size_t, 2> widths{3, 3};
  std::array<std::uint16_t, kDiracModes> labels;
  std::array<std::uint16_t, 8> frozen_labels;
  labels.fill(Group::kBaseOrder);
  frozen_labels.fill(Group::kBaseOrder);
  // Keep reads in ApplyBlock when exercising the injected storage failure.
  auto op = solver.PrepareSTP(
      widths, {labels, Group::kIdentity, frozen_labels},
      {.cached_link_bytes = faults ? 0UZ : 256UZ * 1024}, &context);
  const auto& space = op.DistributedSpace();
  const auto rows = op.Dimension();
  context.Require(rows == kDiracDimension, ArrayErrorCode::kShape);
  constexpr std::size_t roots_count = 3;
  auto guess_bank = space.MakeBank(rows, allocator);
  auto result_bank = space.MakeBank(roots_count, allocator);
  const auto guess = space.Bind(guess_bank), states = space.Bind(result_bank);
  space.WithLocal(guess, [&](auto block) {
    FillInto(block, T{});
    for (std::size_t i = 0; i < block.shape()[0]; ++i) {
      block.At({i, space.LocalBegin() + i}) = 1.;
    }
  });
  EigenSolverOptions options;
  options.nroots = roots_count;
  options.tolerance = {1e-10, 0.};
  options.orthogonalization.method = GramSchmidt::kCgs2;
  const auto plan = EigenWorkspace(space, options);
  const auto metadata = space.BankRequirements(plan.Vectors()).metadata_bytes;
  auto backing = plan.Allocate(allocator);
  context.Require(bool(backing));
  SolverWorkspace work(plan, space, backing.Value().Span());
  work.PrepareVectorBank(allocator, metadata);
  auto diagonal = AllocateSolverBuffer<double>(allocator, space.LocalRows());
  std::array<double, roots_count> energies{};
  std::array<EigenRootReport, roots_count> roots{};
  const auto report = op.SolveInto(space.ReadOnly(guess), energies, states,
                                   roots, options, work, diagonal.Span());
  context.Require(report.converged_roots == roots_count,
                  ArrayErrorCode::kNumeric);
  const auto vectors = space.ReadOnly(states);
  for (std::size_t i = 0; i < roots_count; ++i) {
    context.Require(roots[i].verified && roots[i].residual < 1e-10 &&
                        std::abs(energies[i] - reference_values[i]) < 1e-10,
                    ArrayErrorCode::kNumeric);
    for (std::size_t j = 0; j < roots_count; ++j) {
      const auto inner =
          space.Dotc(space.Column(vectors, i), space.Column(vectors, j));
      context.Require(std::abs(inner - T(i == j)) < 1e-12,
                      ArrayErrorCode::kNumeric);
    }
    if (context.Rank() == 0) {
      msg::println("{} root {}  E = {:.12f} Eh  residual = {:.3e}", label, i,
                   energies[i], roots[i].residual);
    }
  }
  constexpr auto k = kDiracModes;
  const auto ground = space.Column(vectors, 0);
  const bool receiving = context.Rank() == 0;
  std::array<T, k * k> d_mem{};
  std::array<T, k * k * k * k> g_mem{};
  const NDArray<T, 2> density =
      receiving ? NDArray<T, 2>(d_mem, {k, k}) : NDArray<T, 2>{};
  const NDArray<T, 4> two =
      receiving ? NDArray<T, 4>(g_mem, {k, k, k, k}) : NDArray<T, 4>{};
  for (std::size_t state = 0; state < 2; ++state) {
    const auto ket = space.Column(vectors, state);
    op.RDM1Into(ground, ket, density);
    op.RDM2Into(ground, ket, two);
    context.Validate([&] {
      if (!receiving) {
        return;
      }
      const auto overlap = double(state == 0);
      T trace{}, energy = input.core_energy * overlap;
      for (std::size_t p = 0; p < k; ++p) {
        trace += density.At({p, p});
        for (std::size_t q = 0; q < k; ++q) {
          energy += input.OneBody(q, p) * density.At({p, q});
          for (std::size_t r = 0; r < k; ++r) {
            for (std::size_t s = 0; s < k; ++s) {
              energy += .25 * input.Antisymmetrized(r, s, p, q) *
                        two.At({p, q, r, s});
            }
          }
        }
      }
      const auto defect = std::abs(energy - overlap * energies[0]);
      ArrayRequire(
          std::abs(trace - overlap * double(input.electrons)) < 1e-12 &&
              defect < 1e-10,
          ArrayErrorCode::kNumeric);
      msg::println("{} on {} ranks  RDM (0,{}) energy defect {:.3e} Eh", label,
                   context.Size(), state, defect);
    });
  }
  if (faults) {
    if (receiving) {
      faults->reads_before_error = 0;
    }
    auto output_bank = space.MakeBank(rows, allocator);
    const auto output = space.Bind(output_bank);
    bool rejected = false;
    try {
      op.ApplyBlock(space.ReadOnly(guess), output);
    } catch (const StorageError&) {
      rejected = context.Size() == 1;
    } catch (const ArrayError& e) {
      rejected = e.Code() == ArrayErrorCode::kBackend;
    }
    context.Require(rejected, ArrayErrorCode::kBackend);
    op.ApplyBlock(space.ReadOnly(guess), output);
  }
}

static void RunRelativisticFCI(ExecutionContext& context, bool native) {
  const auto mol = Mole::Create()
                       .Atom("O", 0., 0., 0.)
                       .Atom("H", .88, .24, .29)
                       .Atom("H", -.25, .81, -.45)
                       .Basis("sto-3g")
                       .MaxMemory(96)
                       .Build();
  const auto check = [&]<class Input>(const auto& problem,
                                      const SpinorSpectrum& reference) {
#if defined(AUTOQC_USE_HDF5)
    if (std::getenv("AUTOQC_FCI_PAIR_STORAGE")) {
#if defined(AUTOQC_TEST_TMP_DIR)
      constexpr std::string_view kScratchRoot = AUTOQC_TEST_TMP_DIR;
#else
      constexpr std::string_view kScratchRoot = ".";
#endif
      ScratchSession session(context, mol.GetAllocator(), kScratchRoot,
                             "spinor-fci", "pairs",
                             {.scope = StorageScope::kRankLocal,
                              .retention = ScratchRetention::kDelete,
                              .max_files = 1});
      const auto id = session.Register("two-body");
      try {
        StorageFaults faults;
        CIPairScratch<DiracScalar> storage(mol, session, id, kDiracModes, 3,
                                           4096, {}, &faults);
        context.Validate([&] {
          bool rejected = false;
          try {
            storage.Seal();
          } catch (const ArrayError& e) {
            rejected = e.Code() == ArrayErrorCode::kLayout;
          }
          ArrayRequire(rejected, ArrayErrorCode::kLayout);
        });
        CheckSpinorFCI<Input>(context, mol, problem, reference,
                              storage.Target(), &faults);
        const auto& stats = storage.Stats();
        constexpr auto kBytes =
            kDiracDimension * kDiracDimension * sizeof(DiracScalar);
        context.Require(
            stats.written_bytes == kBytes && stats.read_bytes > kBytes,
            ArrayErrorCode::kBackend);
        if (context.Rank() == 0) {
          msg::println(
              "Spinor pair scratch on {} ranks, {} bytes written and {} bytes "
              "read",
              context.Size(), stats.written_bytes, stats.read_bytes);
        }
      } catch (...) {
        session.Finish(false);
        throw;
      }
      session.Finish(true);
      return;
    }
#endif
    CheckSpinorFCI<Input>(context, mol, problem, reference);
  };
  if (native) {
    constexpr X2COneBodyOptions one_body{.uncontract = false};
    const auto h = Hamiltonian{OneBody<ElectronSpecies, X2C1e<one_body>>{},
                               SameSpeciesCoulomb<ElectronSpecies>{.scale = .8},
                               ClampedNucleiEnergy{}};
    X2CHF mf(mol);
    mf.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto problem = Method<decltype(h), GhfWaveFunction>::Bind(h, mf);
    // PySCF 2.14.0 spinor X2C1e with contracted basis and Coulomb scale 0.8.
    constexpr SpinorSpectrum reference{
        -82.96832818122820, -82.26981075925897, -82.26981043698521,
        -82.26980644943339, -82.23176264324557, -82.21552655698312,
        -82.21552591461081, -82.21552295657632, -82.19454233641163,
        -81.32657600170189, -81.32657595121520, -81.32657595102391,
        -81.31978313032225, -81.04506240466887, -81.02812480726895};
    check.template operator()<CINativeSpinorInput>(problem, reference);
  } else {
    constexpr DiracOptions physical{.interaction = DiracInteraction::kBreit};
    const auto h = MakeDiracElectronicHamiltonian<physical>();
    DHF<physical> mf(mol);
    mf.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto problem = Method<decltype(h), GhfWaveFunction>::Bind(h, mf);
    // PySCF 2.14.0 DCB, matching the basis, geometry, and eight inactive
    // spinors.
    constexpr SpinorSpectrum reference{
        -75.00020447776757, -74.58574663090749, -74.58574407238511,
        -74.58574141478081, -74.50902948492597, -74.49828072934091,
        -74.49827204273444, -74.49827149796714, -74.45034252533911,
        -73.90230827310792, -73.90230375209705, -73.90230207851585,
        -73.87238614218555, -73.67664632059487, -73.62254240965179};
    check.template operator()<CIDiracInput>(problem, reference);
  }
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  const bool native =
      argc == 2 && std::string_view(argv[1]) == "--native-spinor";
  autoqc::ArrayRequire(argc == 1 || native);
  autoqc::Runtime runtime(
      autoqc::RuntimeOptions{
          .use_mpi = std::getenv("AUTOQC_FCI_STP_MPI") != nullptr,
          .topology = {.max_ranks_per_node = 2,
                       .node_threads = 4,
                       .node_memory_bytes = 384UZ * 1024 * 1024}},
      &argc, &argv);
  autoqc::ExecutionContext context(runtime);
  try {
    autoqc::RunRelativisticFCI(context, native);
  } catch (...) {
    context.Close();
    runtime.Shutdown();
    throw;
  }
  context.Close();
  runtime.Shutdown();
  return 0;
} catch (const std::exception& error) {
  autoqc::msg::println<0>(stderr, "Relativistic FCI error: {}", error.what());
  return 1;
}
