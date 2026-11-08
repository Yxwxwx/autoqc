#ifndef AUTOQC_SCF_GUESS_HPP
#define AUTOQC_SCF_GUESS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

#include "mol/atomic.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "mol/potential.hpp"
#include "mol/sap.hpp"
#include "orbitals/projection.hpp"
#include "scf/atomic.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"

namespace autoqc {

enum class InitialGuessKind : std::uint8_t {
  kMinao,
  kCore,
  kAtom,
  kHuckel,
  kModifiedHuckel,
  kSAP
};

// Gaussian-fit SAP, Lehtola/Visscher/Engel JCP 152, 144105 (2020).
// Diagonalize the NR operator T+Vnuc+Ve; no DFT/grid or atomic SCF is run.
// Returned spin-summed D uses Mole resources and preserves odd electrons.
inline Buffer<double> MakeSAPDensity(const Mole& molecule, GtoRequest request,
                                     double cutoff = 1e-10,
                                     std::size_t byte_limit = kMaxAllocation) {
  ArrayRequire(std::isfinite(cutoff) && cutoff > 0 && cutoff < 1,
               ArrayErrorCode::kNumeric);
  request.op = GtoOperator::kNuclear;
  request.representation = AoRepresentation::kSpherical;
  request.nuclear_slot = 0;
  const auto input = molecule.View();
  const std::array inputs{input};
  const auto capability = QueryGto(request, inputs);
  ArrayRequire(request.backend == GtoBackend::kLibcint &&
                   (capability.support == GtoSupport::kNative ||
                    capability.support == GtoSupport::kAdapted),
               ArrayErrorCode::kBackend);
  const auto n = molecule.NumAOs(AoRepresentation::kSpherical);
  const auto bytes = ArrayMultiply(ArrayMultiply(n, n), sizeof(double));
  const auto limit = std::min(byte_limit, molecule.MaxMemoryBytes());
  ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
  auto output = GtoAllocate<double>(molecule.GetAllocator(), n * n);
  FillInto(NDArray<double, 2>(output.Span(), {n, n}), 0.);
  if (input.electrons == 0) {
    return output;
  }
  BudgetAllocator budget(molecule.GetAllocator(), limit - bytes);
  const auto remaining = [&] {
    return limit - bytes - budget.Stats().live_bytes;
  };
  const auto lapack = WhiteningWorkspace<double>(n);
  ArrayRequire(lapack.integer == 0, ArrayErrorCode::kBackend);
  TensorMemoryPlan<double, 8> plan;
  for (int i = 0; i < 5; ++i) {
    plan.Add(std::array{n, n});
  }
  plan.Add(std::array{n});
  plan.Add(std::array{lapack.scalar});
  plan.Add(std::array{lapack.real});
  ArrayRequire(plan.Bytes() <= remaining(), ArrayErrorCode::kWorkspace);
  auto data = GtoAllocate<double>(budget.GetAllocator(), plan.elements);
  const auto part = [&](std::size_t slot) {
    return plan.Bind(data.Span(), slot);
  };
  const auto matrix = [&](std::size_t slot, std::size_t rows,
                          std::size_t cols) {
    return NDArray<double, 2>(part(slot).first(rows * cols), {rows, cols});
  };
  const auto s = matrix(0, n, n), h = matrix(1, n, n), v = matrix(2, n, n),
             x = matrix(3, n, n);
  Runtime runtime;
  ExecutionContext context(runtime);
  NonrelativisticOneBody{}.Into(input, request, s, h, v, budget.GetAllocator(),
                                context, remaining());
  {
    const auto terms =
        LoadSAPScreeningTerms(input, budget.GetAllocator(), remaining());
    GaussianPotentialInto(input, request, terms.Span(), v,
                          budget.GetAllocator(),
                          ArraySizeAdd(remaining(), bytes));
  }
  context.Close();
  runtime.Shutdown();
  CopyInto(v, h, 1., 1.);
  LapackWorkspace<double> work{part(6), part(7), {}};
  const NDArray<double, 1> energies(part(5), {n});
  WhiteningOptions options;
  options.relative_cutoff = cutoff;
  const auto whiten = WhitenInto(s, x, energies, work, options);
  ArrayRequire(whiten.status == SolverStatus::kConverged && whiten.rank > 0 &&
                   input.electrons <= ArrayMultiply(2, whiten.rank),
               ArrayErrorCode::kNumeric);
  const auto rank = whiten.rank;
  const auto retained = x.SliceAxis(1, NDArraySlice::Range(0, rank));
  const auto hx = matrix(2, n, rank), projected = matrix(4, rank, rank);
  MatmulInto(h, retained, hx);
  MatmulInto(retained.Adjoint(), hx, projected);
  const auto vectors = matrix(2, rank, rank);
  ArrayRequire(
      EighInto(projected, NDArray<double, 1>(part(5).first(rank), {rank}),
               vectors, work) == 0,
      ArrayErrorCode::kBackend);
  const auto c = matrix(1, n, rank), weighted = matrix(4, n, rank);
  MatmulInto(retained, vectors, c);
  for (std::size_t j = 0; j < rank; ++j) {
    const double occupation =
        j < input.electrons / 2
            ? 2.
            : (j == input.electrons / 2
                   ? static_cast<double>(input.electrons % 2)
                   : 0.);
    for (std::size_t i = 0; i < n; ++i) {
      weighted.At({i, j}) = c.At({i, j}) * occupation;
    }
  }
  MatmulInto(weighted, c.Adjoint(), NDArray<double, 2>(output.Span(), {n, n}));
  return output;
}

// Spin-summed ANO atomic superposition, raw PySCF 2.14 MINAO convention.
// Its trace need not equal the molecular electron number; use it to build the
// starting Fock, not as a converged determinant or a globally rescaled density.
inline Buffer<double> MakeMinaoDensity(const Mole& molecule, GtoRequest request,
                                       double cutoff = 1e-10) {
  ArrayRequire(std::isfinite(cutoff) && cutoff > 0 && cutoff < 1,
               ArrayErrorCode::kNumeric);
  const auto input = molecule.View();
  const auto n = MakeAOFrame(input, AoRepresentation::kSpherical).dimension;
  const auto bytes = ArrayMultiply(ArrayMultiply(n, n), sizeof(double));
  ArrayRequire(bytes <= molecule.MaxMemoryBytes(), ArrayErrorCode::kWorkspace);
  auto values = GtoAllocate<double>(molecule.GetAllocator(), n * n);
  const NDArray<double, 2> density(values.Span(), {n, n});
  FillInto(density, 0.);
  std::size_t centers = 0;
  for (std::size_t i = 0; i < input.centers.size(); ++i) {
    if (input.centers[i].charge == 0) {
      continue;
    }
    const auto z = input.assignments[i].element;
    ArrayRequire(z < kAtomicReferences.size() && z == input.centers[i].charge,
                 ArrayErrorCode::kBackend);
    ++centers;
  }
  if (centers == 0) {
    return values;
  }
  BudgetAllocator budget(molecule.GetAllocator(),
                         molecule.MaxMemoryBytes() - bytes);
  const auto allocator = budget.GetAllocator();
  const auto remaining = [&] {
    return molecule.MaxMemoryBytes() - bytes - budget.Stats().live_bytes;
  };
  auto indices = GtoAllocate<std::size_t>(allocator, centers);
  std::size_t next = 0;
  for (std::size_t i = 0; i < input.centers.size(); ++i) {
    if (input.centers[i].charge) {
      indices.Span()[next++] = i;
    }
  }
  WithMinimalAtomicReference(
      molecule, indices.Span(), allocator, remaining(),
      [&](const Mole& source, std::span<const std::size_t>, Allocator temporary,
          std::size_t available) {
        BudgetAllocator phase(temporary, available);
        const auto allocator = phase.GetAllocator();
        const auto remaining = [&] {
          return available - phase.Stats().live_bytes;
        };
        const auto minimal = source.View().bases[0];
        const auto m = source.NumAOs(AoRepresentation::kSpherical);
        TensorMemoryPlan<double, 5> plan;
        for (auto shape : {std::array{n, n}, std::array{n, m}, std::array{m, m},
                           std::array{n, m}, std::array{n, m}}) {
          plan.Add(shape);
        }
        auto data = GtoAllocate<double>(allocator, plan.elements);
        const auto matrix = [&](std::size_t slot, std::size_t rows,
                                std::size_t cols) {
          return NDArray<double, 2>(plan.Bind(data.Span(), slot), {rows, cols});
        };
        const auto metric = matrix(0, n, n), cross = matrix(1, n, m),
                   identity = matrix(2, m, m);
        const auto projected = matrix(3, n, m), weighted = matrix(4, n, m);
        request.op = GtoOperator::kOverlap;
        request.representation = AoRepresentation::kSpherical;
        CrossOverlapInto(
            input, input, request, metric, allocator,
            ArraySizeAdd(remaining(), metric.Size() * sizeof(double)));
        CrossOverlapInto(
            input, source.View(), request, cross, allocator,
            ArraySizeAdd(remaining(), cross.Size() * sizeof(double)));
        FillInto(identity, 0.);
        for (std::size_t i = 0; i < m; ++i) {
          identity.At({i, i}) = 1;
        }
        OrbitalProjectionWorkspace<double> projection(n, m, m, allocator,
                                                      remaining());
        projection.Compute(metric.AsConst(), cross.AsConst(),
                           identity.AsConst(), projected, false, cutoff);
        const auto layout = source.View().layout;
        for (std::size_t j = 0; j < layout.shells.size(); ++j) {
          const auto shell = minimal.shells[layout.shells[j].radial_shell];
          const auto angular =
              AngularSize(shell.l, AoRepresentation::kSpherical);
          for (std::size_t c = 0; c < shell.nctr; ++c) {
            const auto occupation =
                AtomicSphericalOccupation(shell.element, shell.l, c);
            for (std::size_t a = 0; a < angular; ++a) {
              const auto column = layout.ao_loc[1][j] + c * angular + a;
              for (std::size_t i = 0; i < n; ++i) {
                weighted.At({i, column}) =
                    projected.At({i, column}) * occupation;
              }
            }
          }
        }
        MatmulInto(weighted, projected.Adjoint(), density);
      });
  return values;
}

// Reuse an atomic solve only when the element, full basis identity and nuclear
// model match. Position drops out of an isolated atom; ghost centers stay zero.
template <class Consume>
InitialGuessReport WithAtomicReferences(const Mole& molecule,
                                        GtoRequest request, Consume&& consume) {
  InitialGuessReport report;
  const auto mol = molecule.View();
  for (std::size_t i = 0; i < mol.centers.size(); ++i) {
    ArrayRequire(!mol.centers[i].charge || mol.assignments[i].HasBasis(),
                 ArrayErrorCode::kLayout);
  }
  const auto same = [&](std::size_t a, std::size_t b) {
    const auto ca = mol.assignments[a], cb = mol.assignments[b];
    const auto na = mol.centers[a], nb = mol.centers[b];
    return ca.element == cb.element && na.charge == nb.charge &&
           na.model == nb.model && na.zeta == nb.zeta &&
           mol.bases[ca.basis_slot].identity ==
               mol.bases[cb.basis_slot].identity;
  };
  for (std::size_t a = 0; a < mol.centers.size(); ++a) {
    if (!mol.centers[a].charge) {
      continue;
    }
    bool previous = false;
    for (std::size_t b = 0; b < a; ++b) {
      previous = previous || same(a, b);
    }
    if (previous) {
      continue;
    }
    const auto atom = BuildAtomicProblem(molecule, a);
    const auto result = MakeAtomicReference(atom, request);
    report.Add({1, result.Report().exact_fock_calls});
    for (std::size_t b = a; b < mol.centers.size(); ++b) {
      if (same(a, b)) {
        consume(b, result);
      }
    }
  }
  return report;
}

inline Buffer<double> MakeAtomicDensity(const Mole& molecule,
                                        GtoRequest request,
                                        InitialGuessReport* report = nullptr) {
  if (report) {
    CheckJKMoleculeOutput(molecule.View(),
                          NDArray<InitialGuessReport, 2>({report, 1}, {1, 1}));
  }
  const auto mol = molecule.View();
  const auto n = molecule.NumAOs(AoRepresentation::kSpherical);
  auto data = GtoAllocate<double>(molecule.GetAllocator(), ArrayMultiply(n, n));
  const NDArray<double, 2> density(data.Span(), {n, n});
  FillInto(density, 0.);
  const auto prepared = WithAtomicReferences(
      molecule, request, [&](std::size_t center, const auto& atom) {
        // Use shell offsets explicitly, without assuming that an atom's AOs
        // form one contiguous slice in a future layout.
        std::size_t pi = 0;
        for (std::size_t p = 0; p < mol.layout.shells.size(); ++p) {
          if (mol.layout.shells[p].center != center) {
            continue;
          }
          const auto np = mol.layout.ao_loc[1][p + 1] - mol.layout.ao_loc[1][p];
          std::size_t qi = 0;
          for (std::size_t q = 0; q < mol.layout.shells.size(); ++q) {
            if (mol.layout.shells[q].center != center) {
              continue;
            }
            const auto nq =
                mol.layout.ao_loc[1][q + 1] - mol.layout.ao_loc[1][q];
            for (std::size_t i = 0; i < np; ++i) {
              for (std::size_t j = 0; j < nq; ++j) {
                density.At({mol.layout.ao_loc[1][p] + i,
                            mol.layout.ao_loc[1][q] + j}) =
                    atom.Density().At({pi + i, qi + j});
              }
            }
            qi += nq;
          }
          pi += np;
        }
        ArrayRequire(pi == atom.Frame().dimension, ArrayErrorCode::kLayout);
      });
  if (report) {
    *report = prepared;
  }
  return data;
}

// Parameter-free atomic-HF Hückel guess (GWH factor 1.75). Only occupied
// atomic orbitals enter the molecular generalized eigenproblem.
inline Buffer<double> MakeHuckelDensity(
    const Mole& molecule, GtoRequest request,
    std::span<const SCFOccupation> filling = {}, double cutoff = 1e-10,
    bool updated_rule = false, InitialGuessReport* report = nullptr) {
  if (report) {
    CheckJKMoleculeOutput(molecule.View(),
                          NDArray<InitialGuessReport, 2>({report, 1}, {1, 1}));
  }
  const auto mol = molecule.View();
  const auto n = molecule.NumAOs(AoRepresentation::kSpherical);
  const auto channels = filling.empty() ? 1 : filling.size();
  ArrayRequire(
      channels <= 2 && std::isfinite(cutoff) && cutoff > 0 && cutoff < 1,
      ArrayErrorCode::kShape);
  std::size_t m = 0;
  for (std::size_t a = 0; a < mol.centers.size(); ++a) {
    if (!mol.centers[a].charge) {
      continue;
    }
    const auto z = mol.assignments[a].element;
    ArrayRequire(z < kAtomicReferences.size() && z == mol.centers[a].charge,
                 ArrayErrorCode::kBackend);
    for (std::size_t l = 0; l < 4; ++l) {
      const auto angular = 2 * l + 1;
      m = ArraySizeAdd(m,
                       ((kAtomicReferences[z].electrons[l] + 2 * angular - 1) /
                        (2 * angular)) *
                           angular);
    }
  }
  ArrayRequire(m <= n, ArrayErrorCode::kShape);
  double electrons = 0;
  for (const auto f : filling) {
    ArrayRequire(f.first <= m && f.count <= m - f.first &&
                     std::isfinite(f.weight) && f.weight > 0 && f.weight <= 2,
                 ArrayErrorCode::kShape);
    electrons += static_cast<double>(f.count) * f.weight;
  }
  ArrayRequire(
      filling.empty() ||
          std::abs(electrons - static_cast<double>(mol.electrons)) <= 1e-10,
      ArrayErrorCode::kNumeric);
  auto output = GtoAllocate<double>(
      molecule.GetAllocator(), ArrayMultiply(channels, ArrayMultiply(n, n)));
  std::ranges::fill(output.Span(), 0.);
  if (!m) {
    ArrayRequire(
        mol.electrons == 0 &&
            std::ranges::all_of(filling, [](auto f) { return f.count == 0; }),
        ArrayErrorCode::kShape);
    if (report) {
      *report = {};
    }
    return output;
  }
  const auto lapack = WhiteningWorkspace<double>(m);
  ArrayRequire(lapack.integer == 0, ArrayErrorCode::kBackend);
  TensorMemoryPlan<double, 10> plan;
  plan.Add(std::array{n, m});
  plan.Add(std::array{n, n});
  plan.Add(std::array{n, m});
  for (int i = 0; i < 4; ++i) {
    plan.Add(std::array{m, m});
  }
  plan.Add(std::array{m});
  plan.Add(std::array{lapack.scalar});
  plan.Add(std::array{lapack.real});
  ArrayRequire(
      ArraySizeAdd(output.Bytes(), plan.Bytes()) <= molecule.MaxMemoryBytes(),
      ArrayErrorCode::kWorkspace);
  auto data = GtoAllocate<double>(molecule.GetAllocator(), plan.elements);
  const auto part = [&](std::size_t i) { return plan.Bind(data.Span(), i); };
  const auto matrix = [&](std::size_t i, std::size_t rows, std::size_t cols) {
    return NDArray<double, 2>(part(i).first(rows * cols), {rows, cols});
  };
  const auto c = matrix(0, n, m), s = matrix(1, n, n),
             scratch = matrix(2, n, m);
  const auto small_s = matrix(3, m, m), h = matrix(4, m, m),
             x = matrix(5, m, m);
  const auto energy = part(7);
  FillInto(c, 0.);
  std::size_t column = 0;
  const auto prepared = WithAtomicReferences(
      molecule, request, [&](std::size_t center, const auto& atom) {
        for (std::size_t j = 0; j < atom.Occupations().size(); ++j) {
          if (atom.Occupations()[j] == 0) {
            continue;
          }
          ArrayRequire(column < m, ArrayErrorCode::kShape);
          energy[column] = atom.Energies()[j];
          std::size_t row = 0;
          for (std::size_t shell = 0; shell < mol.layout.shells.size();
               ++shell) {
            if (mol.layout.shells[shell].center != center) {
              continue;
            }
            for (std::size_t p = mol.layout.ao_loc[1][shell];
                 p < mol.layout.ao_loc[1][shell + 1]; ++p) {
              c.At({p, column}) = atom.Coefficients().At({row++, j});
            }
          }
          ArrayRequire(row == atom.Frame().dimension, ArrayErrorCode::kLayout);
          ++column;
        }
      });
  ArrayRequire(column == m, ArrayErrorCode::kShape);
  request.op = GtoOperator::kOverlap;
  request.representation = AoRepresentation::kSpherical;
  CrossOverlapInto(mol, mol, request, s, molecule.GetAllocator(),
                   molecule.MaxMemoryBytes());
  MatmulInto(s, c, scratch);
  MatmulInto(c.Adjoint(), scratch, small_s);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < m; ++j) {
      double factor = 1.75;
      if (updated_rule && i != j) {
        // Energy-dependent GWH rule, JACS 100, 3686 (1978).
        const auto sum = energy[i] + energy[j];
        ArrayRequire(std::isfinite(sum) && sum != 0, ArrayErrorCode::kNumeric);
        const auto delta = (energy[i] - energy[j]) / sum;
        const auto squared = delta * delta;
        factor += squared - .75 * squared * squared;
        ArrayRequire(std::isfinite(factor), ArrayErrorCode::kNumeric);
      }
      h.At({i, j}) =
          i == j ? energy[i]
                 : .5 * factor * small_s.At({i, j}) * (energy[i] + energy[j]);
    }
  }
  LapackWorkspace<double> work{part(8), part(9), {}};
  WhiteningOptions options;
  options.relative_cutoff = cutoff;
  const auto whiten =
      WhitenInto(small_s, x, NDArray<double, 1>(energy, {m}), work, options);
  ArrayRequire(whiten.status == SolverStatus::kConverged && whiten.rank > 0,
               ArrayErrorCode::kNumeric);
  const auto rank = whiten.rank;
  if (filling.empty()) {
    ArrayRequire(mol.electrons <= ArrayMultiply(2, rank),
                 ArrayErrorCode::kShape);
  }
  for (const auto f : filling) {
    ArrayRequire(f.first <= rank && f.count <= rank - f.first &&
                     std::isfinite(f.weight) && f.weight > 0 && f.weight <= 2,
                 ArrayErrorCode::kShape);
  }
  const auto retained = x.SliceAxis(1, NDArraySlice::Range(0, rank));
  const auto hx = matrix(1, m, rank), projected = matrix(6, rank, rank);
  MatmulInto(h, retained, hx);
  MatmulInto(retained.Adjoint(), hx, projected);
  const auto vectors = matrix(3, rank, rank);
  ArrayRequire(
      EighInto(projected, NDArray<double, 1>(energy.first(rank), {rank}),
               vectors, work) == 0,
      ArrayErrorCode::kBackend);
  const auto cx = matrix(2, n, rank);
  MatmulInto(c, retained, cx);
  const auto mo = matrix(0, n, rank);
  MatmulInto(cx, vectors, mo);
  for (std::size_t channel = 0; channel < channels; ++channel) {
    for (std::size_t j = 0; j < rank; ++j) {
      const double occupation =
          filling.empty()
              ? (j < mol.electrons / 2
                     ? 2.
                     : (j == mol.electrons / 2
                            ? static_cast<double>(mol.electrons % 2)
                            : 0.))
              : (j >= filling[channel].first &&
                         j - filling[channel].first < filling[channel].count
                     ? filling[channel].weight
                     : 0.);
      for (std::size_t i = 0; i < n; ++i) {
        cx.At({i, j}) = mo.At({i, j}) * occupation;
      }
    }
    MatmulInto(cx, mo.Adjoint(),
               NDArray<double, 2>(output.Span().subspan(channel * n * n, n * n),
                                  {n, n}));
  }
  if (report) {
    *report = prepared;
  }
  return output;
}

template <LapackScalar T>
Buffer<T> MakeInitialGuess(const Mole& molecule, const AOFrame& frame,
                           std::size_t channels, GtoRequest request,
                           InitialGuessKind kind = InitialGuessKind::kAtom,
                           double cutoff = 1e-10,
                           std::span<const SCFOccupation> filling = {},
                           InitialGuessReport* report = nullptr) {
  if (report) {
    CheckJKMoleculeOutput(molecule.View(),
                          NDArray<InitialGuessReport, 2>({report, 1}, {1, 1}));
  }
  InitialGuessReport prepared;
  ArrayRequire(
      frame == MakeAOFrame(molecule.View(), frame.representation, frame.layout,
                           frame.small_component_scale) &&
          channels > 0 && channels <= 2,
      ArrayErrorCode::kLayout);
  const auto n = frame.dimension;
  auto output = GtoAllocate<T>(molecule.GetAllocator(),
                               ArrayMultiply(channels, ArrayMultiply(n, n)));
  std::ranges::fill(output.Span(), T{});
  const bool huckel = kind == InitialGuessKind::kHuckel ||
                      kind == InitialGuessKind::kModifiedHuckel;
  ArrayRequire(kind == InitialGuessKind::kMinao ||
                   kind == InitialGuessKind::kAtom ||
                   kind == InitialGuessKind::kSAP || huckel,
               ArrayErrorCode::kLayout);
  ArrayRequire(!huckel || channels != 2 || filling.size() == 2,
               ArrayErrorCode::kShape);
  auto spatial =
      kind == InitialGuessKind::kMinao
          ? MakeMinaoDensity(molecule, request, cutoff)
          : (kind == InitialGuessKind::kSAP
                 ? MakeSAPDensity(molecule, request, cutoff)
                 : (kind == InitialGuessKind::kAtom
                        ? MakeAtomicDensity(molecule, request, &prepared)
                        : MakeHuckelDensity(
                              molecule, request,
                              channels == 2 ? filling
                                            : std::span<const SCFOccupation>{},
                              cutoff, kind == InitialGuessKind::kModifiedHuckel,
                              &prepared)));
  const auto m = molecule.NumAOs(AoRepresentation::kSpherical);
  const bool native_spinor = frame.layout == AOFrameLayout::kNative &&
                             frame.representation == AoRepresentation::kSpinor;
  if (!native_spinor && (frame.layout == AOFrameLayout::kNative ||
                         frame.layout == AOFrameLayout::kSpinStacked)) {
    ArrayRequire(
        frame.representation == AoRepresentation::kSpherical &&
            (frame.layout != AOFrameLayout::kSpinStacked || channels == 1),
        ArrayErrorCode::kLayout);
    const std::size_t blocks =
        frame.layout == AOFrameLayout::kSpinStacked ? 2 : 1;
    const bool spin_resolved = huckel && channels == 2;
    const double weight =
        (channels == 2 && !spin_resolved) || blocks == 2 ? .5 : 1.;
    for (std::size_t h = 0; h < channels; ++h) {
      for (std::size_t spin = 0; spin < blocks; ++spin) {
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) {
            output.Span()[h * n * n + (spin * m + i) * n + spin * m + j] =
                T(weight *
                  spatial.Span()[(spin_resolved ? h * m * m : 0) + i * m + j]);
          }
        }
      }
    }
  } else {
    ArrayRequire(
        (native_spinor || frame.layout == AOFrameLayout::kRkb) && channels == 1,
        ArrayErrorCode::kLayout);
    if constexpr (std::is_same_v<T, std::complex<double>>) {
      const auto a = 2 * m;
      auto data = GtoAllocate<T>(molecule.GetAllocator(),
                                 ArrayMultiply(3, ArrayMultiply(a, a)));
      const NDArray<T, 2> transform(data.Span().first(a * a), {a, a});
      const NDArray<T, 2> density(data.Span().subspan(a * a, a * a), {a, a});
      const NDArray<T, 2> scratch(data.Span().subspan(2 * a * a), {a, a});
      FillInto(transform, T{});
      FillInto(density, T{});
      const auto mol = molecule.View();
      for (std::size_t s = 0; s < mol.layout.shells.size(); ++s) {
        const auto instance = mol.layout.shells[s];
        const auto radial =
            mol.bases[instance.basis_slot].shells[instance.radial_shell];
        const auto angular =
            AngularSize(radial.l, AoRepresentation::kSpherical);
        const auto size = 2 * angular;
        const NDArray<T, 2> local(scratch.Storage().first(size * size),
                                  {size, size});
        SphericalToSpinorInto(radial.l, local);
        for (std::size_t c = 0; c < radial.nctr; ++c) {
          for (std::size_t spin = 0; spin < 2; ++spin) {
            for (std::size_t i = 0; i < angular; ++i) {
              for (std::size_t j = 0; j < size; ++j) {
                transform.At(
                    {spin * m + mol.layout.ao_loc[1][s] + c * angular + i,
                     mol.layout.ao_loc[2][s] + c * size + j}) =
                    local.At({spin * angular + i, j});
              }
            }
          }
        }
      }
      for (std::size_t spin = 0; spin < 2; ++spin) {
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < m; ++j) {
            density.At({spin * m + i, spin * m + j}) =
                .5 * spatial.Span()[i * m + j];
          }
        }
      }
      MatmulInto(density, transform, scratch);
      MatmulInto(transform.Adjoint(), scratch,
                 NDArray<T, 2>(output.Span(), {a, a},
                               {static_cast<std::ptrdiff_t>(n), 1}));
    } else {
      throw ArrayError(ArrayErrorCode::kLayout);
    }
  }
  if (report) {
    *report = prepared;
  }
  return output;
}

template <LapackScalar T>
Buffer<T> MakeMinaoGuess(const Mole& molecule, const AOFrame& frame,
                         std::size_t channels, GtoRequest request,
                         double cutoff = 1e-10) {
  return MakeInitialGuess<T>(molecule, frame, channels, request,
                             InitialGuessKind::kMinao, cutoff);
}

// An initial guess may change basis/geometry/Hamiltonian; an exact restart may
// not. The source supplies owned-or-borrowed Mole, Frame, Coefficients and
// Occupations. Only occupied orbitals are projected and individually
// normalized.
template <LapackScalar T, class Source>
Buffer<T> ProjectInitialOrbitals(const Mole& target, const AOFrame& frame,
                                 std::size_t channels, const Source& source,
                                 GtoRequest request, double cutoff = 1e-10) {
  const auto source_frame = source.Frame();
  const bool rkb = frame.layout == AOFrameLayout::kRkb;
  const bool native_spinor = frame.layout == AOFrameLayout::kNative &&
                             frame.representation == AoRepresentation::kSpinor;
  ArrayRequire(
      (frame.layout == AOFrameLayout::kNative ||
       frame.layout == AOFrameLayout::kSpinStacked || rkb) &&
          source_frame.layout == frame.layout &&
          source_frame.representation == frame.representation &&
          frame.representation == (rkb || native_spinor
                                       ? AoRepresentation::kSpinor
                                       : AoRepresentation::kSpherical) &&
          (!(rkb || native_spinor) ||
           (std::is_same_v<T, std::complex<double>> && channels == 1)) &&
          channels == source.Channels() && channels > 0 && channels <= 2 &&
          frame == MakeAOFrame(target.View(), frame.representation,
                               frame.layout, frame.small_component_scale) &&
          source_frame == MakeAOFrame(source.Molecule().View(),
                                      source_frame.representation,
                                      source_frame.layout,
                                      source_frame.small_component_scale),
      ArrayErrorCode::kLayout);
  ArrayRequire(std::isfinite(cutoff) && cutoff > 0 && cutoff < 1,
               ArrayErrorCode::kNumeric);
  const auto n = frame.dimension, m = source_frame.dimension;
  const std::size_t spin =
      frame.layout == AOFrameLayout::kSpinStacked || rkb ? 2 : 1;
  const auto a = n / spin, b = m / spin;
  double electrons = 0;
  std::size_t capacity = 0;
  for (std::size_t h = 0; h < channels; ++h) {
    const auto c = source.Coefficients(h);
    const auto occ = source.Occupations(h);
    ArrayRequire(c.shape()[0] == m && occ.size() <= c.shape()[1],
                 ArrayErrorCode::kShape);
    std::size_t occupied = 0;
    for (double value : occ) {
      ArrayRequire(std::isfinite(value) && value >= 0 && value <= 2,
                   ArrayErrorCode::kNumeric);
      electrons += value;
      occupied += value > 0;
    }
    capacity = std::max(capacity, occupied);
  }
  ArrayRequire(
      std::abs(electrons - static_cast<double>(target.View().electrons)) <=
          1e-10 * std::max(1., electrons),
      ArrayErrorCode::kNumeric);
  const auto count = ArrayMultiply(channels, ArrayMultiply(n, n));
  const auto bytes = ArrayMultiply(count, sizeof(T));
  const auto limit = target.MaxMemoryBytes();
  ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
  auto densities = GtoAllocate<T>(target.GetAllocator(), count);
  BudgetAllocator budget(target.GetAllocator(), limit - bytes);
  const auto allocator = budget.GetAllocator();
  auto metric_data = GtoAllocate<T>(allocator, ArrayMultiply(n, n));
  auto cross_data = GtoAllocate<T>(allocator, ArrayMultiply(n, m));
  const NDArray<T, 2> metric(metric_data.Span(), {n, n});
  const NDArray<T, 2> cross(cross_data.Span(), {n, m});
  FillInto(metric, T{});
  FillInto(cross, T{});
  if (rkb || native_spinor) {
    if constexpr (std::is_same_v<T, std::complex<double>>) {
      request.representation = AoRepresentation::kSpinor;
      for (std::size_t block = 0; block < spin; ++block) {
        request.op =
            block == 0 ? GtoOperator::kOverlap : GtoOperator::kSmallOverlap;
        const auto s =
            metric.SliceAxis(0, NDArraySlice::Range(block * a, (block + 1) * a))
                .SliceAxis(1, NDArraySlice::Range(block * a, (block + 1) * a));
        const auto r =
            cross.SliceAxis(0, NDArraySlice::Range(block * a, (block + 1) * a))
                .SliceAxis(1, NDArraySlice::Range(block * b, (block + 1) * b));
        const auto available = limit - bytes - budget.Stats().live_bytes;
        CrossOverlapInto(
            target.View(), target.View(), request, s, allocator,
            ArraySizeAdd(available, ArrayMultiply(s.Size(), sizeof(T))));
        CrossOverlapInto(
            target.View(), source.Molecule().View(), request, r, allocator,
            ArraySizeAdd(available, ArrayMultiply(r.Size(), sizeof(T))));
      }
    }
  } else {
    auto real = GtoAllocate<double>(
        allocator, ArraySizeAdd(ArrayMultiply(a, a), ArrayMultiply(a, b)));
    const NDArray<double, 2> s(real.Span().first(a * a), {a, a});
    const NDArray<double, 2> r(real.Span().subspan(a * a), {a, b});
    request.op = GtoOperator::kOverlap;
    request.representation = AoRepresentation::kSpherical;
    const auto available = [&] {
      return limit - bytes - budget.Stats().live_bytes;
    };
    CrossOverlapInto(target.View(), target.View(), request, s, allocator,
                     ArraySizeAdd(available(), s.Size() * sizeof(double)));
    CrossOverlapInto(target.View(), source.Molecule().View(), request, r,
                     allocator,
                     ArraySizeAdd(available(), r.Size() * sizeof(double)));
    for (std::size_t h = 0; h < spin; ++h) {
      for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t j = 0; j < a; ++j) {
          metric.At({h * a + i, h * a + j}) = T(s.At({i, j}));
        }
        for (std::size_t j = 0; j < b; ++j) {
          cross.At({h * a + i, h * b + j}) = T(r.At({i, j}));
        }
      }
    }
  }
  auto original = GtoAllocate<T>(allocator, ArrayMultiply(m, capacity));
  auto projected = GtoAllocate<T>(allocator, ArrayMultiply(n, capacity));
  auto weighted = GtoAllocate<T>(allocator, ArrayMultiply(n, capacity));
  auto weights = GtoAllocate<double>(allocator, capacity);
  OrbitalProjectionWorkspace<T> projection(
      n, m, capacity, allocator, limit - bytes - budget.Stats().live_bytes);
  for (std::size_t h = 0; h < channels; ++h) {
    const auto occupations = source.Occupations(h);
    const auto columns = static_cast<std::size_t>(
        std::ranges::count_if(occupations, [](double x) { return x > 0; }));
    const NDArray<T, 2> c(original.Span().first(m * columns), {m, columns});
    const NDArray<T, 2> p(projected.Span().first(n * columns), {n, columns});
    const NDArray<T, 2> w(weighted.Span().first(n * columns), {n, columns});
    std::size_t column = 0;
    for (std::size_t j = 0; j < occupations.size(); ++j) {
      if (occupations[j] == 0) {
        continue;
      }
      weights.Span()[column] = occupations[j];
      for (std::size_t i = 0; i < m; ++i) {
        // Balance RKB coordinates before the shared relative metric cutoff.
        c.At({i, column}) =
            source.Coefficients(h).At({i, j}) *
            (rkb && i >= b ? source_frame.small_component_scale : 1.);
      }
      ++column;
    }
    projection.Compute(metric.AsConst(), cross.AsConst(), c.AsConst(), p, true,
                       cutoff);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < columns; ++j) {
        if (rkb && i >= a) {
          p.At({i, j}) /= frame.small_component_scale;
          ArrayRequire(SolverFinite(p.At({i, j})), ArrayErrorCode::kNumeric);
        }
        w.At({i, j}) = p.At({i, j}) * weights.Span()[j];
      }
    }
    MatmulInto(
        w, p.Adjoint(),
        NDArray<T, 2>(densities.Span().subspan(h * n * n, n * n), {n, n}));
  }
  for (const auto value : densities.Span()) {
    ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
  }
  return densities;
}

}  // namespace autoqc
#endif  // AUTOQC_SCF_GUESS_HPP
