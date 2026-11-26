#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>

#include "ci/fcisolver.hpp"
#include "ci/pair_storage.hpp"
#include "ci/relativistic.hpp"
#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "scf/composition.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/symmetry.hpp"
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/double_group.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

using X2CPairTarget = CIPairRowsTarget<std::complex<double>>;

template <class T = std::complex<double>>
static void WithX2CPairTarget(ExecutionContext& context, const Mole& mol,
                              std::size_t modes, auto&& check,
                              std::size_t charge_elements = 0) {
#if defined(AUTOQC_USE_HDF5)
  if (std::getenv("AUTOQC_FCI_PAIR_STORAGE")) {
#if defined(AUTOQC_TEST_TMP_DIR)
    constexpr std::string_view kScratchRoot = AUTOQC_TEST_TMP_DIR;
#else
    constexpr std::string_view kScratchRoot = ".";
#endif
    ScratchSession session(context, mol.GetAllocator(), kScratchRoot, "x2c-fci",
                           "pairs",
                           {.scope = StorageScope::kRankLocal,
                            .retention = ScratchRetention::kDelete,
                            .max_files = 1});
    const auto id = session.Register("two-body");
    try {
      CIPairScratch<T> storage(mol, session, id, modes, 4, 4096);
      check(std::optional{storage.Target()});
      const auto pairs = PairCount(modes, PairKind::kAntisymmetric);
      const auto bytes =
          (charge_elements ? charge_elements : pairs * pairs) * sizeof(T);
      const auto& stats = storage.Stats();
      context.Require(storage.StoredBytes() == bytes &&
                          stats.written_bytes == bytes &&
                          stats.read_bytes > bytes,
                      ArrayErrorCode::kBackend);
      if (context.Rank() == 0) {
        msg::println(
            "X2C pair scratch on {} ranks with {} modes  {} bytes written and "
            "{} bytes read",
            context.Size(), modes, stats.written_bytes, stats.read_bytes);
      }
    } catch (...) {
      session.Finish(false);
      throw;
    }
    session.Finish(true);
    return;
  }
#else
  (void)context;
  (void)mol;
  (void)modes;
  (void)charge_elements;
#endif
  check(std::optional<CIPairRowsTarget<T>>{});
}

static void CheckX2CFCI(ExecutionContext& context, const Mole& mol,
                        std::optional<X2CPairTarget> target) {
  const X2CMP model(mol);
  const auto hamiltonian = Hamiltonian{
      OneBody<ElectronSpecies, std::reference_wrapper<const X2CMP<>>>{
          1., std::cref(model)},
      SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  X2CHF mf(mol);
  mf.WithBackend(GtoBackend::kLibcint);
  const auto problem =
      Method<decltype(hamiltonian), GhfWaveFunction>::Bind(hamiltonian, mf);
  const std::array<std::size_t, 8> inactive{0, 1, 2, 3, 4, 5, 6, 7};
  const std::array<std::size_t, 6> active{8, 9, 10, 11, 12, 13};
  std::optional<CIX2CCorrInput> raw, canonical;
  auto local = context.Local();
  bool prepared = false;
  try {
    const auto reference = problem.Run(local);
    raw.emplace(problem, reference, model, inactive, active,
                SpinorMOIntegralLayout::kRowMajor, &local);
    canonical.emplace(problem, reference, model, inactive, active,
                      SpinorMOIntegralLayout::kCanonicalPairs, &local, target);
    bool rejected = false;
    try {
      (void)X2CCorrActiveSpace(problem, reference, model, inactive, active,
                               JKAlgorithm::kInCore,
                               SpinorMOIntegralLayout::kCanonicalPairs, &local);
    } catch (const ArrayError& error) {
      rejected = error.Code() == ArrayErrorCode::kLayout;
    }
    ArrayRequire(rejected, ArrayErrorCode::kLayout);
    prepared = true;
  } catch (const std::exception& error) {
    msg::println<0>(stderr, "X2C preparation on rank {}: {}", context.Rank(),
                    error.what());
  }
  local.Close();
  context.Require(prepared, ArrayErrorCode::kBackend);
  const auto input = canonical->View();
  const auto original = raw->View();
  context.Require(
      input.HasCanonicalPairs() && input.chemists.Size() == 0 &&
          input.pair_rows.has_value() == target.has_value() &&
          input.pair_integrals.has_value() != target.has_value() &&
          input.identity.hamiltonian == original.identity.hamiltonian &&
          input.identity.orbitals == original.identity.orbitals &&
          input.core_energy == original.core_energy,
      ArrayErrorCode::kLayout);
  CILocalBackend backend{mol};
  const auto solver = Method<decltype(input), SpinorFCI>::Bind(input, backend);
  using T = std::complex<double>;
  constexpr std::size_t kDimension = 15;
  ArrayRequire(solver.Dimension() == kDimension && input.electrons == 2);
  const NDArraySpace<T> geometry(kDimension);
  std::array<T, kDimension * kDimension> start_values{}, matrix_values{},
      oracle_vectors{};
  const auto initial = geometry.Bind(start_values, kDimension);
  const NDArray<T, 2> matrix(matrix_values, {kDimension, kDimension});
  const NDArray<T, 2> oracle(oracle_vectors, {kDimension, kDimension});

  // Explicit H in the normalized two-electron wedge basis. This calculation
  // uses the provider's raw integrals, independently of the CI link code.
  std::array<std::array<std::size_t, 2>, kDimension> pairs{};
  std::size_t next = 0;
  for (std::size_t second = 1; second < active.size(); ++second) {
    for (std::size_t first = 0; first < second; ++first) {
      pairs[next++] = {first, second};
    }
  }
  double complex_part = 0, pair_defect = 0.;
  context.Validate([&] {
    for (std::size_t i = 0; i < kDimension; ++i) {
      initial.At({i, i}) = 1.;
      const auto [p, q] = pairs[i];
      for (std::size_t j = 0; j < kDimension; ++j) {
        const auto [r, s] = pairs[j];
        const auto h = original.one_body;
        const auto g = original.chemists;
        const auto pair_value = g.At({p, r, q, s}) - g.At({p, s, q, r});
        pair_defect =
            std::max(pair_defect,
                     std::abs(pair_value - input.Antisymmetrized(p, q, r, s)));
        const T element =
            double(q == s) * h.At({p, r}) - double(q == r) * h.At({p, s}) -
            double(p == s) * h.At({q, r}) + double(p == r) * h.At({q, s}) +
            pair_value + double(i == j) * original.core_energy;
        matrix.At({i, j}) = element;
        complex_part = std::max(complex_part, std::abs(element.imag()));
      }
    }
    for (std::size_t p = 0; p < active.size(); ++p) {
      for (std::size_t q = 0; q < active.size(); ++q) {
        pair_defect = std::max(pair_defect, std::abs(original.OneBody(p, q) -
                                                     input.OneBody(p, q)));
      }
    }
  });
  const auto global_pair_defect = context.Max(pair_defect);
  context.Require(global_pair_defect < 1e-12, ArrayErrorCode::kNumeric);
  if (context.Rank() == 0) {
    msg::println("X2C canonical integral defect {:.3e} Eh", global_pair_defect);
  }

  std::array<double, kDimension> energies{};
  EigenSolverOptions options;
  options.nroots = 3;
  options.tolerance.absolute = 1e-10;
  options.tolerance.relative = 0;
  constexpr std::array<std::size_t, 3> kPartition{1, 2, 3};
  context.Validate([&] {
    const auto plan = SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
        geometry, 0, 0, 0, 0, EighWorkspace<T>(kDimension));
    auto backing = plan.Allocate(mol.GetAllocator());
    ArrayRequire(static_cast<bool>(backing), ArrayErrorCode::kWorkspace);
    SolverWorkspace workspace(plan, geometry, backing.Value().Span());
    ArrayRequire(
        EighInto(matrix.AsConst(), NDArray<double, 1>(energies, {kDimension}),
                 oracle, workspace.Lapack()) == 0,
        ArrayErrorCode::kNumeric);

    const auto result = solver.Solve(initial.AsConst(), options);
    ArrayRequire(complex_part > 1e-10 &&
                     input.identity.frozen_columns.size() == 8 &&
                     result.report.converged_roots == options.nroots,
                 ArrayErrorCode::kNumeric);
    for (std::size_t i = 0; i < options.nroots; ++i) {
      const auto root = result.Roots()[i];
      ArrayRequire(root.verified && root.residual < 1e-10 &&
                       std::abs(root.value - energies[i]) < 1e-10,
                   ArrayErrorCode::kNumeric);
      if (context.Rank() == 0) {
        msg::println("X2C root {}  E = {:.12f} Eh  residual = {:.3e}", i,
                     root.value, root.residual);
      }
    }
    if (context.Rank() == 0) {
      msg::println("Maximum imaginary Hamiltonian element {:.3e} Eh",
                   complex_part);
    }

    auto stp = solver.PrepareSTP(kPartition, {.cached_link_bytes = 64 * 1024});
    const auto colex = solver.PrepareOperator();
    std::array<std::size_t, kDimension> permutation{};
    std::array<CIDeterminantSpace::Word, 1> bits{};
    for (std::size_t i = 0; i < kDimension; ++i) {
      stp.Space().UnrankInto(i, bits);
      permutation[i] = colex.Space().Rank(bits);
    }
    stp.ApplyBlock(initial.AsConst(), oracle);
    double defect = 0;
    for (std::size_t i = 0; i < kDimension; ++i) {
      for (std::size_t j = 0; j < kDimension; ++j) {
        defect = std::max(
            defect, std::abs(oracle.At({i, j}) -
                             matrix.At({permutation[i], permutation[j]})));
      }
    }
    ArrayRequire(defect < 1e-12, ArrayErrorCode::kNumeric);
    if (context.Rank() == 0) {
      msg::println("X2C STP action defect {:.3e} Eh", defect);
    }
  });

  using DoubleGroup = DoublePointGroupTable<PointGroup::kC1>;
  const auto symmetry_solver =
      Method<decltype(input), SpinorFCI, SymmetrySpec<DoubleGroup>>::Bind(
          input, backend);
  std::array<std::uint16_t, active.size()> labels{};
  std::array<std::uint16_t, inactive.size()> frozen_labels{};
  labels.fill(DoubleGroup::kBaseOrder);
  frozen_labels.fill(DoubleGroup::kBaseOrder);
  auto sector = symmetry_solver.PrepareSTP(
      kPartition, {labels, DoubleGroup::kIdentity, frozen_labels}, {},
      &context);
  context.Require(sector.Dimension() == kDimension, ArrayErrorCode::kLayout);
  const auto& space = sector.DistributedSpace();
  const auto allocator = mol.GetAllocator();
  auto initial_bank = space.MakeBank(kDimension, allocator);
  auto output_bank = space.MakeBank(kDimension, allocator);
  const auto guess = space.Bind(initial_bank), action = space.Bind(output_bank);
  space.WithLocal(guess, [&](auto coefficients) {
    FillInto(coefficients, T{});
    for (std::size_t i = 0; i < coefficients.shape()[0]; ++i) {
      coefficients.At({i, space.LocalBegin() + i}) = 1.;
    }
  });
  sector.ApplyBlock(space.ReadOnly(guess), action);
  double sector_defect = 0.;
  space.WithLocal(space.ReadOnly(action), [&](auto coefficients) {
    for (std::size_t i = 0; i < coefficients.shape()[0]; ++i) {
      for (std::size_t j = 0; j < kDimension; ++j) {
        sector_defect = std::max(
            sector_defect, std::abs(coefficients.At({i, j}) -
                                    matrix.At({space.LocalBegin() + i, j})));
      }
    }
  });
  const auto global_sector_defect = context.Max(sector_defect);
  context.Require(global_sector_defect < 1e-12, ArrayErrorCode::kNumeric);
  const auto eigen = EigenWorkspace(space, options);
  auto scratch = eigen.Allocate(allocator);
  context.Require(bool(scratch), ArrayErrorCode::kWorkspace);
  SolverWorkspace distributed(eigen, space, scratch.Value().Span());
  distributed.PrepareVectorBank(
      allocator, space.BankRequirements(eigen.Vectors()).metadata_bytes);
  auto diagonal = AllocateSolverBuffer<double>(allocator, space.LocalRows());
  std::array<double, 3> values{};
  std::array<EigenRootReport, 3> roots{};
  const auto found = sector.SolveInto(
      space.ReadOnly(guess), values, space.Slice(action, 0, roots.size()),
      roots, options, distributed, diagonal.Span());
  context.Require(found.converged_roots == roots.size(),
                  ArrayErrorCode::kNumeric);
  for (std::size_t i = 0; i < roots.size(); ++i) {
    context.Require(roots[i].verified && roots[i].residual < 1e-10 &&
                        std::abs(values[i] - energies[i]) < 1e-10,
                    ArrayErrorCode::kNumeric);
    if (context.Rank() == 0) {
      msg::println("X2C double-group root {} on {} ranks  residual = {:.3e}", i,
                   context.Size(), roots[i].residual);
    }
  }
  const auto vectors = space.ReadOnly(space.Slice(action, 0, roots.size()));
  const auto ground = space.Column(vectors, 0);
  constexpr auto k = active.size();
  std::array<T, k * k> one_memory{};
  std::array<T, k * k * k * k> two_memory{};
  const bool receiving = context.Rank() == 0;
  const auto one =
      receiving ? NDArray<T, 2>(one_memory, {k, k}) : NDArray<T, 2>{};
  const auto two =
      receiving ? NDArray<T, 4>(two_memory, {k, k, k, k}) : NDArray<T, 4>{};
  for (std::size_t j : {0UZ, 1UZ}) {
    const auto ket = space.Column(vectors, j);
    sector.RDM1Into(ground, ket, one);
    sector.RDM2Into(ground, ket, two);
    context.Validate([&] {
      if (!receiving) {
        return;
      }
      const double overlap = j == 0;
      T energy = original.core_energy * overlap;
      for (std::size_t p = 0; p < k; ++p) {
        for (std::size_t q = 0; q < k; ++q) {
          energy += original.OneBody(q, p) * one.At({p, q});
          for (std::size_t r = 0; r < k; ++r) {
            for (std::size_t s = 0; s < k; ++s) {
              energy += .25 * original.Antisymmetrized(r, s, p, q) *
                        two.At({p, q, r, s});
            }
          }
        }
      }
      const auto rdm_defect = std::abs(energy - overlap * values[0]);
      ArrayRequire(rdm_defect < 1e-10, ArrayErrorCode::kNumeric);
      msg::println("X2C RDM (0,{}) energy defect {:.3e} Eh", j, rdm_defect);
    });
  }
  if (context.Rank() == 0) {
    msg::println("X2C C1 double-group action defect {:.3e} Eh",
                 global_sector_defect);
  }
}

static void RunX2CFCI(ExecutionContext& context) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", .88, .24, .29)
                       .Atom("H", -.25, .81, -.45)
                       .Basis("sto-3g")
                       .MaxMemory(96)
                       .Build();
  WithX2CPairTarget(context, mol, 6,
                    [&](auto target) { CheckX2CFCI(context, mol, target); });
}

template <PointGroup Point, bool kTimeReversal = false>
static void CheckSpinorSpectrum(std::string_view model, const Mole& mol,
                                CIHamiltonianView<std::complex<double>> input,
                                SCFPointGroupStateView state) {
  using T = std::complex<double>;
  using Group = DoublePointGroupTable<Point>;
  constexpr bool kCoupled = CIQuaternionGroup<Group>;
  using Symmetry =
      SymmetrySpec<Group, NoSpinRestriction,
                   std::conditional_t<kTimeReversal, RequireTimeReversal,
                                      NoTimeReversalReduction>>;
  using Scalar = std::conditional_t<kTimeReversal, double, T>;
  std::array<std::uint16_t, kCoupled ? 2 : 4> labels{};
  if constexpr (kCoupled) {
    CIDoubletLabelsInto<Group>(state, input.identity.columns, labels);
  } else {
    ArrayRequire(state.Convention() == Group::kConvention,
                 ArrayErrorCode::kLayout);
    for (std::size_t p = 0; p < labels.size(); ++p) {
      labels[p] = state.Label(input.identity.columns[p]).irrep;
    }
  }

  // MO transformation introduces roundoff in matrix elements forbidden by
  // the diagonal generators. Check it before supplying exact structural zeros.
  constexpr auto kPairs = PairCount(4, PairKind::kAntisymmetric);
  ArrayRequire(input.HasCanonicalPairs() && input.Modes() == 4,
               ArrayErrorCode::kShape);
  std::array<T, 16> h_values{};
  std::array<T, kPairs * kPairs> g_values{};
  std::array<bool, kPairs * kPairs> pair_allowed{};
  const NDArray<T, 2> h(h_values, {4, 4});
  const NDArray<T, 2> g(g_values, {kPairs, kPairs});
  const auto elements = [] {
    if constexpr (kCoupled) {
      // D2h table elements 3 and 7 are the z half-turn and inversion.
      return std::array<std::uint16_t, 2>{3, 7};
    } else {
      return Group::Generators();
    }
  }();
  const auto phase = [&](std::size_t mode, std::uint16_t element) {
    if constexpr (kCoupled) {
      return Group::Representation(labels[mode / 2], element)[3 * (mode % 2)];
    } else {
      return Group::Representation(labels[mode], element)[0];
    }
  };
  const auto retain = [](T value, bool allowed) {
    ArrayRequire(allowed || std::abs(value) < 1e-13, ArrayErrorCode::kNumeric);
    return allowed ? value : T{};
  };
  for (std::size_t p = 0; p < 4; ++p) {
    for (std::size_t q = 0; q < 4; ++q) {
      h.At({p, q}) = retain(input.one_body.At({p, q}),
                            std::ranges::all_of(elements, [&](auto e) {
                              return phase(p, e) == phase(q, e);
                            }));
    }
  }
  for (std::size_t i = 0; i < kPairs; ++i) {
    const auto [q, p] = PairCoordinates(i, 4, PairKind::kAntisymmetric);
    for (std::size_t j = 0; j < kPairs; ++j) {
      const auto [s, r] = PairCoordinates(j, 4, PairKind::kAntisymmetric);
      const auto allowed = [&](std::uint16_t element) {
        return phase(p, element) * phase(q, element) ==
               phase(r, element) * phase(s, element);
      };
      pair_allowed[i * kPairs + j] = std::ranges::all_of(elements, allowed);
      g.At({i, j}) =
          retain(input.CanonicalPair(i, j), pair_allowed[i * kPairs + j]);
    }
  }
  CILocalBackend backend{mol};
  const auto c1 = Method<decltype(input), SpinorFCI>::Bind(input, backend);
  constexpr std::size_t kDimension = 6;
  std::array<T, kDimension * kDimension> initial_values{};
  const auto initial =
      ArrayColumnMatrix(std::span<T>(initial_values), kDimension, kDimension);
  for (std::size_t i = 0; i < kDimension; ++i) {
    initial.At({i, i}) = 1.;
  }
  EigenSolverOptions options;
  options.nroots = kDimension;
  options.tolerance = {1e-11, 0.};
  const auto full = c1.Solve(initial.AsConst(), options);
  ArrayRequire(full.report.converged_roots == kDimension,
               ArrayErrorCode::kNumeric);

  input.one_body = h.AsConst();
  struct FilteredRows {
    std::optional<CIPairRowsView<T>> source;
    std::span<const bool, kPairs * kPairs> allowed;
    std::array<T, kPairs> work{};
  } filtered{input.pair_rows, pair_allowed};
  if (filtered.source) {
    input.pair_rows = CIPairRowsView<T>{
        &filtered, filtered.source->diagonal, filtered.work,
        [](void* state, std::size_t i) -> std::span<const T> {
          auto& rows = *static_cast<FilteredRows*>(state);
          const auto raw = rows.source->ReadRow(i);
          for (std::size_t j = 0; j < kPairs; ++j) {
            rows.work[j] = rows.allowed[i * kPairs + j] ? raw[j] : T{};
          }
          return rows.work;
        },
        [](void* state) {
          auto& rows = *static_cast<FilteredRows*>(state);
          rows.source->Validate(kPairs);
        }};
  } else {
    input.pair_integrals = g.AsConst();
  }
  ++input.identity.hamiltonian.revision;
  const auto solver =
      Method<decltype(input), SpinorFCI, Symmetry>::Bind(input, backend);
  constexpr std::array<std::size_t, 2> kWidths{2, 2};
  std::array<double, kDimension> energies{};
  std::size_t offset = 0;
  for (std::uint16_t irrep = 0; irrep < Group::kBaseOrder; ++irrep) {
    auto op = [&] {
      if constexpr (kCoupled) {
        const CIDoubleGroupSelection sector{labels, irrep};
        if constexpr (kTimeReversal) {
          std::array<std::size_t, 4> partners{};
          std::array<std::uint8_t, 4> phases{};
          const auto action = CIDoubletKramersActionInto(
              state, input.identity.columns, partners, phases);
          return solver.PrepareSTP(
              kWidths, CIDoubleGroupKramersSelection{sector, action});
        } else {
          return solver.PrepareSTP(kWidths, sector);
        }
      } else {
        std::array<std::size_t, 4> partners{};
        std::array<std::uint8_t, 4> phases{};
        const auto action = CIKramersActionInto(state, input.identity.columns,
                                                partners, phases);
        return solver.PrepareKramersRealSTP(
            kWidths, CIAbelianKramersSelection{{labels, irrep}, action});
      }
    }();
    const auto n = op.Dimension();
    if (!n) {
      continue;
    }
    ArrayRequire(n <= energies.size() - offset, ArrayErrorCode::kLayout);
    std::array<Scalar, kDimension * kDimension> sigma_values{}, guess_values{};
    const NDArraySpace<Scalar> space(n);
    const auto x = space.Bind(guess_values, n), y = space.Bind(sigma_values, n);
    for (std::size_t i = 0; i < n; ++i) {
      x.At({i, i}) = 1.;
    }
    op.ApplyBlock(x.AsConst(), y);
    const auto plan = SolverWorkspacePlan<NDArraySpace<Scalar>>::Prepare(
        space, 0, 0, 0, 0, EighWorkspace<Scalar>(n));
    auto backing = plan.Allocate(mol.GetAllocator());
    ArrayRequire(bool(backing), ArrayErrorCode::kWorkspace);
    SolverWorkspace workspace(plan, space, backing.Value().Span());
    ArrayRequire(EighInto(y.AsConst(),
                          NDArray<double, 1>(
                              std::span(energies).subspan(offset, n), {n}),
                          x, workspace.Lapack()) == 0,
                 ArrayErrorCode::kNumeric);
    offset += n;
  }
  ArrayRequire(offset == kDimension, ArrayErrorCode::kLayout);
  std::ranges::sort(energies);
  double defect = 0;
  for (std::size_t i = 0; i < kDimension; ++i) {
    defect = std::max(defect, std::abs(energies[i] - full.Values()[i]));
  }
  ArrayRequire(defect < 1e-11, ArrayErrorCode::kNumeric);
  msg::println("H2 {} full {} double-group spectrum defect {:.3e} Eh", model,
               kCoupled ? "D2h" : "C2h", defect);
}

static void RunDoubleGroupRelativisticFCI(ExecutionContext& context) {
  using Group = DoublePointGroupTable<PointGroup::kD2h>;
  using TimeReversal =
      SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -.37)
                       .Atom("H", 0, 0, .37)
                       .Basis("sto-3g")
                       .MaxMemory(96)
                       .Build();
  {
    constexpr std::array<std::size_t, 4> partner{1, 0, 3, 2};
    constexpr std::array<std::uint8_t, 4> phase{0, 2, 0, 2};
    const MonomialAntiunitaryAction action{partner, phase, -1};
    const auto allocator = mol.GetAllocator();
    const CIRawKramersERI coulomb(action, CIDensityTimeParity::kEven, {},
                                  allocator, 1024 * 1024);
    const CIRawKramersERI magnetic(action, CIDensityTimeParity::kOdd, {},
                                   allocator, 1024 * 1024);
    const CIRawKramersERI<double> real_coulomb(
        action, CIDensityTimeParity::kEven, {}, allocator, 1024 * 1024);
    const CIRawKramersERI<double> real_magnetic(
        action, CIDensityTimeParity::kOdd, {}, allocator, 1024 * 1024);
    ArrayRequire(
        coulomb.PayloadBytes() == 13 * sizeof(std::complex<double>) &&
            magnetic.PayloadBytes() == 31 * sizeof(std::complex<double>) &&
            real_coulomb.PayloadBytes() == 13 * sizeof(double) &&
            real_magnetic.PayloadBytes() == 31 * sizeof(double),
        ArrayErrorCode::kLayout);
  }
  const auto projected = [&]<PointGroup Point> {
    using TR = SymmetrySpec<DoublePointGroupTable<Point>, NoSpinRestriction,
                            RequireTimeReversal>;
    constexpr DiracOptions physical{
        .interaction = Point == PointGroup::kD2h ? DiracInteraction::kBreit
                                                 : DiracInteraction::kCoulomb};
    const X2CMP<physical> model(mol);
    const auto hamiltonian = Hamiltonian{
        OneBody<ElectronSpecies, decltype(std::cref(model))>{1.,
                                                             std::cref(model)},
        SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
    X2CHF mf(mol);
    mf.WithBackend(GtoBackend::kLibcint);
    const auto problem =
        Method<decltype(hamiltonian), GhfWaveFunction, TR>::Bind(hamiltonian,
                                                                 mf);
    auto local = context.Local();
    const auto reference = problem.Run(local);
    constexpr std::array<std::size_t, 4> kActive{0, 1, 2, 3};
    using Adapter = CIDenseSpinorInput<Spinor2C, TR>;
    using T = Adapter::Scalar;
    static_assert(
        std::same_as<T, std::conditional_t<Point == PointGroup::kD2h, double,
                                           std::complex<double>>>);
    const CIX2CCorrInput oracle(problem, reference, model, {}, kActive,
                                SpinorMOIntegralLayout::kCanonicalPairs,
                                &local);
    const auto original = oracle.View();
    const auto compare = [&](auto prepared, auto reference_input) {
      ArrayRequire(
          prepared.identity.projection ==
                  CIProjection::kX2CMolecularProjector &&
              prepared.identity.frame == reference_input.identity.frame &&
              prepared.electrons == reference_input.electrons,
          ArrayErrorCode::kLayout);
      auto defect =
          std::abs(prepared.core_energy - reference_input.core_energy);
      for (auto p = 0UZ; p < prepared.Modes(); ++p) {
        for (auto q = 0UZ; q < prepared.Modes(); ++q) {
          defect = std::max(
              defect, std::abs(std::complex<double>(prepared.OneBody(p, q)) -
                               reference_input.OneBody(p, q)));
        }
      }
      const auto pairs = PairCount(prepared.Modes(), PairKind::kAntisymmetric);
      for (auto p = 0UZ; p < pairs; ++p) {
        const auto [j, i] =
            PairCoordinates(p, prepared.Modes(), PairKind::kAntisymmetric);
        for (auto q = 0UZ; q < pairs; ++q) {
          const auto [l, k] =
              PairCoordinates(q, prepared.Modes(), PairKind::kAntisymmetric);
          defect = std::max(
              defect,
              std::abs(std::complex<double>(prepared.CanonicalPair(p, q)) -
                       reference_input.Antisymmetrized(i, j, k, l)));
        }
      }
      ArrayRequire(defect < 2e-12, ArrayErrorCode::kNumeric);
      if (!context.Rank()) {
        msg::println("X2C projector {} integral defect {:.3e} Eh",
                     std::same_as<T, double> ? "real" : "complex", defect);
      }
    };
    const auto packed = Adapter::PrepareMolecularProjector(
        problem, reference, model, {}, kActive, context, {},
        Adapter::Transform::kKramersPacked);
    context.Validate([&] { compare(packed.View(), original); });
    WithX2CPairTarget<T>(
        context, mol, kActive.size(),
        [&](auto target) {
          const auto direct = Adapter::PrepareMolecularProjector(
              problem, reference, model, {}, kActive, context, target);
          context.Validate([&] { compare(direct.View(), original); });
        },
        12);
    if constexpr (Point == PointGroup::kD2h) {
      const auto frozen = std::span(kActive).first<2>();
      const auto active = std::span(kActive).last<2>();
      const CIX2CCorrInput frozen_oracle(
          problem, reference, model, frozen, active,
          SpinorMOIntegralLayout::kRowMajor, &local);
      const auto frozen_input = Adapter::PrepareMolecularProjector(
          problem, reference, model, frozen, active, context);
      context.Validate(
          [&] { compare(frozen_input.View(), frozen_oracle.View()); });
    }
    CheckSpinorSpectrum<Point, true>("X2C projector", mol, original,
                                     reference.PointGroupState());
    local.Close();
  };
  projected.template operator()<PointGroup::kD2h>();
  projected.template operator()<PointGroup::kC2h>();
  const auto native = [&]<PointGroup Point, bool kTimeReversal = true> {
    using TR =
        SymmetrySpec<DoublePointGroupTable<Point>, NoSpinRestriction,
                     std::conditional_t<kTimeReversal, RequireTimeReversal,
                                        NoTimeReversalReduction>>;
    const auto hamiltonian = Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{},
                                         SameSpeciesCoulomb<ElectronSpecies>{},
                                         ClampedNucleiEnergy{}};
    X2CHF mf(mol);
    mf.WithBackend(GtoBackend::kLibcint);
    const auto problem =
        Method<decltype(hamiltonian), GhfWaveFunction, TR>::Bind(hamiltonian,
                                                                 mf);
    auto local = context.Local();
    const auto reference = problem.Run(local);
    constexpr std::array<std::size_t, 4> kActive{0, 1, 2, 3};
    const CINativeSpinorInput integrals(
        problem, reference, {}, kActive, local,
        SpinorMOIntegralLayout::kCanonicalPairs);
    const auto original = integrals.View();
    using Adapted = CIDenseSpinorInput<Spinor2C, TR>;
    using IntegralScalar = Adapted::Scalar;
    static_assert(std::same_as<
                  IntegralScalar,
                  std::conditional_t<kTimeReversal && Point == PointGroup::kD2h,
                                     double, std::complex<double>>>);
    WithX2CPairTarget<IntegralScalar>(
        context, mol, kActive.size(),
        [&](auto target) {
          if constexpr (!kTimeReversal) {
            if (target) {
              target->prepare_charges = nullptr;
              target->write_charge = nullptr;
            }
          }
          const auto adapted = [&] {
            if (target && (!kTimeReversal || Point == PointGroup::kC2h)) {
              return Adapted::PrepareCanonicalRowsCollective(
                  problem, reference, {}, kActive, context, *target, 4096);
            }
            if constexpr (kTimeReversal) {
              return Adapted::PrepareKramersPackedCollective(
                  problem, reference, {}, kActive, context, target);
            } else {
              return Adapted(problem, reference, {}, kActive, local);
            }
          }();
          static_assert(std::same_as<decltype(adapted), const Adapted>);
          const auto typed = adapted.View();
          double integral_defect = 0.;
          for (auto i = 0UZ; i < kActive.size(); ++i) {
            for (auto j = 0UZ; j < kActive.size(); ++j) {
              integral_defect =
                  std::max(integral_defect,
                           std::abs(original.OneBody(i, j) -
                                    std::complex<double>(typed.OneBody(i, j))));
            }
          }
          constexpr auto kPairs =
              PairCount(kActive.size(), PairKind::kAntisymmetric);
          for (auto i = 0UZ; i < kPairs; ++i) {
            for (auto j = 0UZ; j < kPairs; ++j) {
              integral_defect = std::max(
                  integral_defect,
                  std::abs(original.CanonicalPair(i, j) -
                           std::complex<double>(typed.CanonicalPair(i, j))));
            }
          }
          ArrayRequire(integral_defect < 1e-13, ArrayErrorCode::kNumeric);
          msg::println(
              "native 2C {} canonical integral defect {:.3e} Eh",
              std::same_as<IntegralScalar, double> ? "real" : "complex",
              integral_defect);
          if constexpr (std::same_as<IntegralScalar, double>) {
            using Group = typename TR::GroupType;
            CILocalBackend backend{mol};
            const auto solver =
                Method<decltype(typed), SpinorFCI, TR>::Bind(typed, backend);
            const auto state = reference.PointGroupState();
            std::array<std::uint16_t, kActive.size() / 2> labels{};
            std::array<std::size_t, kActive.size()> partners{};
            std::array<std::uint8_t, kActive.size()> phases{};
            CIDoubletLabelsInto<Group>(state, kActive, labels);
            const CIDoubleGroupKramersSelection selection{
                {labels, Group::kIdentity},
                CIDoubletKramersActionInto(state, kActive, partners, phases)};
            constexpr std::array<std::size_t, 1> kWidths{kActive.size()};
            const auto op = solver.PrepareSTP(kWidths, selection);
            ArrayRequire(op.Dimension() > 0, ArrayErrorCode::kLayout);
          }
        },
        kTimeReversal ? 12 : 0);
    CheckSpinorSpectrum<Point, kTimeReversal>("native 2C", mol, original,
                                              reference.PointGroupState());
    local.Close();
  };
  native.template operator()<PointGroup::kD2h>();
  native.template operator()<PointGroup::kC2h>();
  native.template operator()<PointGroup::kD2h, false>();
  {
    constexpr DiracOptions physical{.interaction = DiracInteraction::kBreit};
    const auto hamiltonian = MakeDiracElectronicHamiltonian<physical>();
    DHF<physical> mf(mol);
    mf.WithBackend(GtoBackend::kLibcint)
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto problem =
        Method<decltype(hamiltonian), GhfWaveFunction, TimeReversal>::Bind(
            hamiltonian, mf);
    auto local = context.Local();
    const auto reference = problem.Run(local);
    std::array<std::size_t, 4> active{};
    RkbSCFOrbitals::ElectronicColumnsInto(reference.Energies(),
                                          physical.light_speed, active);
    const CIDiracInput integrals(problem, reference, {}, active, local,
                                 SpinorMOIntegralLayout::kCanonicalPairs);
    using Adapted = CIDenseSpinorInput<Rkb4C, TimeReversal>;
    constexpr auto kPairs = PairCount(active.size(), PairKind::kAntisymmetric);
    if (context.Size() > 1) {
      const auto check_rejected =
          [&](std::span<const std::size_t> columns,
              std::optional<CIPairRowsTarget<Adapted::Scalar>> target = {},
              bool tiled = false) {
            bool rejected = false;
            try {
              if (tiled) {
                (void)Adapted::PrepareCanonicalRowsCollective(
                    problem, reference, {}, columns, context, *target);
              } else {
                (void)Adapted::PrepareKramersPackedCollective(
                    problem, reference, {}, columns, context, target);
              }
            } catch (const ArrayError&) {
              rejected = true;
            }
            context.Require(rejected, ArrayErrorCode::kLayout);
          };
      const bool last = context.Rank() == context.Size() - 1;
      for (const bool invalid : {false, true}) {
        auto mismatched = active;
        if (last) {
          if (invalid) {
            mismatched.back() = mismatched.front();
          } else {
            std::swap(mismatched[0], mismatched[2]);
            std::swap(mismatched[1], mismatched[3]);
          }
        }
        check_rejected(mismatched);
      }
      std::array<Adapted::Scalar, kPairs> diagonal{};
      bool fail_write = last;
      const CIPairRowsTarget<Adapted::Scalar> failing_target{
          {&fail_write,
           diagonal,
           {},
           [](void*, std::size_t) {
             return std::span<const Adapted::Scalar>{};
           },
           [](void*) {}},
          2,
          [](void* state, std::size_t first,
             NDArray<const Adapted::Scalar, 2>) {
            ArrayRequire(first == 0 || !*static_cast<const bool*>(state),
                         ArrayErrorCode::kBackend);
          },
          [](void*) {}};
      check_rejected(active, failing_target);
      check_rejected(active, failing_target, true);
    }
    WithX2CPairTarget<Adapted::Scalar>(
        context, mol, active.size(),
        [&](auto target) {
          if (target && context.Rank() == context.Size() - 1) {
            target->tile_rows = 2;
          }
          const auto adapted =
              target
                  ? Adapted::PrepareCanonicalRowsCollective(
                        problem, reference, {}, active, context, *target, 4096)
                  : Adapted::PrepareKramersPackedCollective(
                        problem, reference, {}, active, context);
          const auto full = integrals.View();
          const auto typed = adapted.View();
          double defect = std::abs(full.core_energy - typed.core_energy);
          for (auto p = 0UZ; p < active.size(); ++p) {
            for (auto q = 0UZ; q < active.size(); ++q) {
              defect = std::max(
                  defect, std::abs(full.OneBody(p, q) - typed.OneBody(p, q)));
            }
          }
          for (auto p = 0UZ; p < kPairs; ++p) {
            for (auto q = 0UZ; q < kPairs; ++q) {
              defect = std::max(defect, std::abs(full.CanonicalPair(p, q) -
                                                 typed.CanonicalPair(p, q)));
            }
          }
          ArrayRequire(defect < 1e-13, ArrayErrorCode::kNumeric);
          msg::println(
              "4C D2h* real Coulomb and Breit integral defect {:.3e} Eh",
              defect);
        },
        12);
    CheckSpinorSpectrum<PointGroup::kD2h, true>(
        "4C Kramers real", mol, integrals.View(), reference.PointGroupState());
    local.Close();
  }
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(
      autoqc::RuntimeOptions{
          .use_mpi = std::getenv("AUTOQC_FCI_STP_MPI") != nullptr,
          .topology = {.max_ranks_per_node = 2,
                       .node_threads = 4,
                       .node_memory_bytes = 256UZ * 1024 * 1024}},
      &argc, &argv);
  autoqc::ExecutionContext context(runtime);
  try {
    autoqc::RunX2CFCI(context);
    autoqc::RunDoubleGroupRelativisticFCI(context);
  } catch (...) {
    context.Close();
    runtime.Shutdown();
    throw;
  }
  context.Close();
  runtime.Shutdown();
  return 0;
} catch (const std::exception& error) {
  autoqc::msg::println<0>(stderr, "X2C FCI error: {}", error.what());
  return 1;
}
