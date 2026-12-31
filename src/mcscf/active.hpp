#ifndef AUTOQC_MCSCF_ACTIVE_HPP
#define AUTOQC_MCSCF_ACTIVE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ci/abelian_space.hpp"
#include "ci/double_group_space.hpp"
#include "ci/fcisolver.hpp"
#include "ci/integrals.hpp"
#include "ci/relativistic.hpp"
#include "ci/sigma.hpp"
#include "ci/space.hpp"
#include "ci/spatial_space.hpp"
#include "ci/stp_sigma.hpp"
#include "mcscf/states.hpp"
#include "method.hpp"
#include "scf/symmetry_state.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/eigensolver.hpp"
#include "utils/group_action.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "wavefunction.hpp"

namespace autoqc {

enum class MCSCFCISearch : std::uint8_t { kCompact, kWide };

template <LapackScalar T>
T MCSCFRDM2PartialTrace(NDArray<const T, 4> two, std::size_t p, std::size_t q) {
  T contraction{};
  for (auto s = 0UZ; s < two.shape()[1]; ++s) {
    contraction += two.At({p, s, q, s});
  }
  return contraction;
}

// The partial trace has the same normalization for spin-orbital and
// spin-summed RDMs in a fixed particle-number sector.
template <LapackScalar T>
void MCSCFOneRDMFromTwoInto(NDArray<const T, 4> two, std::size_t electrons,
                            NDArray<T, 2> one) {
  const auto n = one.shape()[0];
  ArrayRequire(one.shape()[1] == n &&
                   std::ranges::equal(two.shape(), std::array{n, n, n, n}),
               ArrayErrorCode::kShape);
  ArrayRequire(electrons > 1, ArrayErrorCode::kNumeric);
  ArrayCheckOutput(one, two);
  const auto normalization = as<double>(electrons - 1);
  for (auto p = 0UZ; p < n; ++p) {
    for (auto q = 0UZ; q < n; ++q) {
      one.At({p, q}) = MCSCFRDM2PartialTrace(two, p, q) / normalization;
    }
  }
}

template <LapackScalar T>
bool MCSCFConsistentRDM(NDArray<const T, 2> one, NDArray<const T, 4> two,
                        std::size_t electrons) {
  constexpr double kTolerance = 1e-8;
  const auto n = one.shape()[0];
  const auto particles = as<double>(electrons);
  ArrayRequire(one.shape()[1] == n &&
                   std::ranges::equal(two.shape(), std::array{n, n, n, n}),
               ArrayErrorCode::kShape);
  T trace{};
  for (auto p = 0UZ; p < n; ++p) {
    trace += one.At({p, p});
    for (auto q = 0UZ; q < n; ++q) {
      const auto element = one.At({p, q});
      const auto expected = (particles - 1.) * element;
      const auto contraction = MCSCFRDM2PartialTrace(two, p, q);
      if (!SolverFinite(element) || !SolverFinite(expected) ||
          !SolverFinite(contraction) ||
          std::abs(contraction - expected) >
              kTolerance *
                  std::max({1., std::abs(contraction), std::abs(expected)})) {
        return false;
      }
    }
  }
  return std::abs(trace - particles) <= kTolerance * std::max(1., particles);
}

inline EigenSolverOptions MCSCFSTPOptions(std::size_t roots) {
  EigenSolverOptions options;
  options.nroots = roots;
  options.max_subspace = std::max(32UZ, ArraySizeAdd(roots, 8));
  options.restart_keep = std::max(8UZ, roots);
  options.tolerance = {1e-10, 0.};
  return options;
}

// A Ritz vector is only an initial guess. Use it while the determinant or
// CSF ordering is unchanged, even if the orbitals and Hamiltonian change.
template <LapackScalar T>
class MCSCFModelRitz {
 public:
  void Stage(NDArray<const T, 2> vectors, std::size_t first, Allocator resource,
             std::size_t available, ExecutionContext& context) {
    staged_.reset();
    const auto replace = trial_.Size() != vectors.Size();
    if (context.MaxCount(replace && ArrayMultiply(vectors.Size(), sizeof(T)) >
                                        available)) {
      return;
    }
    try {
      context.Validate([&] {
        if (replace) {
          trial_ = AllocateSolverBuffer<T>(resource, vectors.Size());
        }
        const auto shape = std::array{vectors.shape()[0], vectors.shape()[1]};
        CopyInto(vectors, NDArray<T, 2>(trial_.Span(), shape));
        staged_ = std::array{first, shape[0], shape[1]};
      });
    } catch (const ArrayError& error) {
      if (error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
      staged_.reset();
      if (replace) {
        trial_ = {};
      }
    }
  }

  void Finish(bool accept) {
    if (accept && staged_) {
      accepted_ = staged_;
      std::swap(current_, trial_);
    }
    staged_.reset();
  }

  bool Ready() const {
    return accepted_.has_value();
  }
  bool HasStorage() const {
    return current_.Size() || trial_.Size();
  }

  std::optional<NDArray<const T, 2>> Guess(std::size_t first, std::size_t rows,
                                           std::size_t roots) const {
    if (accepted_ != std::array{first, rows, roots}) {
      return std::nullopt;
    }
    return NDArray<const T, 2>(current_.Span(), {rows, roots});
  }

 private:
  Buffer<T> current_, trial_;
  std::optional<std::array<std::size_t, 3>> accepted_, staged_;
};

template <bool direct, class Op, class Use>
bool WithMCSCFSTPRoots(
    Op& op, std::size_t roots, std::size_t guard_roots,
    const CILocalBackend& resources, ExecutionContext& context, Use&& use,
    MCSCFCISearch* search = nullptr,
    const MCSCFModelRitz<typename std::remove_cvref_t<
        decltype(op.DistributedSpace())>::Scalar>* ritz = nullptr) {
  context.Require(roots <= op.Dimension(), ArrayErrorCode::kBounds);
  const auto options =
      MCSCFSTPOptions(roots + std::min(guard_roots, op.Dimension() - roots));
  const auto attempt = [&](const auto& settings, auto&& publish) {
    // After an owner-local fit only one rank may have an accepted vector.
    if (ritz) {
      const auto& space = op.DistributedSpace();
      const auto guess =
          ritz->Guess(space.LocalBegin(), space.LocalRows(), settings.nroots);
      if (!context.MaxCount(!guess)) {
        const auto seed = [&](const auto& geometry, auto initial) {
          geometry.WithLocal(initial, [&](auto view) {
            // Include a small full-space component so the old Ritz subspace
            // does not exclude newly accessible roots.
            double scale = 1e-4;
            if constexpr (requires { op.Action() == CIAction::kGraph; }) {
              // shortcut: calibrated through the full CAS(10,10) singlet
              // graph. Keep the larger seed for untested larger spaces.
              if (op.Action() == CIAction::kGraph && settings.nroots == 1 &&
                  geometry.Dimension() <= 19404) {
                scale = 1e-7;
              }
            }
            const auto noise = scale / std::sqrt(geometry.Dimension());
            for (auto i = 0UZ; i < view.shape()[0]; ++i) {
              for (auto j = 0UZ; j < view.shape()[1]; ++j) {
                view.At({i, j}) =
                    guess->At({i, j}) +
                    noise * CISTPSeedElement(geometry.LocalBegin() + i, j);
              }
            }
          });
        };
        if (TryWithCISTPEigenstates<direct>(op, resources, context, settings,
                                            publish, seed)) {
          return true;
        }
      }
    }
    return TryWithCISTPEigenstates<direct>(op, resources, context, settings,
                                           publish);
  };
  const auto compact = [&] { return attempt(options, use); };
  constexpr auto kWideSubspace = 128UZ;
  if (options.max_subspace >= std::min(op.Dimension(), kWideSubspace)) {
    return compact();
  }
  // Closely spaced trial roots can stall in the compact restarted space.
  // Reuse a successful wider search within the sector, retaining only its
  // capacity. The root window and residual criterion stay fixed.
  const auto wide = [&]() -> std::optional<bool> {
    auto expanded = options;
    expanded.max_subspace = kWideSubspace;
    expanded.restart_keep = std::min(
        kWideSubspace - 1, std::max(options.restart_keep, 3 * options.nroots));
    expanded.restart_cluster_gap = 1e-9;
    bool published = false;
    try {
      const auto completed =
          attempt(expanded, [&]<class... Args>(Args&&... args)
                    requires std::invocable<Use&, Args...>
                  {
                    published = true;
                    use(std::forward<Args>(args)...);
                  });
      if (completed && search) {
        *search = MCSCFCISearch::kWide;
      }
      return completed;
    } catch (const ArrayError& error) {
      if (published || error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
      return std::nullopt;
    }
  };
  if (search && *search == MCSCFCISearch::kWide) {
    const auto completed = wide();
    return completed ? *completed : compact();
  }
  return compact() || wide().value_or(false);
}

inline constexpr std::size_t kMCSCFDenseSpinorLimit = 64;

// Form the current sector matrix in the RDM solver's address order. Verify the
// selected roots against a fresh application of the original operator.
template <bool direct = false, class Op, class Use>
bool TryMCSCFDenseSpinorRoots(
    Op& op, std::size_t roots, std::size_t guard_roots,
    const CILocalBackend& resources, ExecutionContext& context, Use& use,
    const CIHamiltonianView<std::complex<double>>* direct_input = nullptr) {
  using T = std::complex<double>;
  const auto n = op.Dimension();
  if (context.Size() != 1 || n > kMCSCFDenseSpinorLimit || roots == 0 ||
      roots > n) {
    return false;
  }
  std::size_t direct_bytes = 0;
  if constexpr (direct) {
    if (!direct_input ||
        direct_input->Modes() > CIDeterminantSpace::kWordBits ||
        CIDeterminantSpace::Dimension(direct_input->Modes(),
                                      direct_input->electrons) != n) {
      return false;
    }
    direct_bytes = CIDeterminantOperator<T>::Bytes(direct_input->Modes(),
                                                   direct_input->electrons);
  }
  roots += std::min(guard_roots, n - roots);
  const auto& space = op.DistributedSpace();
  const auto bank_bytes = space.BankRequirements(n).TotalBytes();
  const auto sizing = EighWorkspace<T>(n, false);
  const auto real_size = ArraySizeAdd(n, sizing.real);
  const auto required = ArraySizeAdd(
      direct_bytes,
      ArraySizeAdd(
          ArraySizeAdd(ArrayMultiply(2, bank_bytes),
                       ArrayMultiply(sizing.scalar, sizeof(T))),
          ArraySizeAdd(ArrayMultiply(real_size, sizeof(double)),
                       ArrayMultiply(roots, sizeof(EigenRootReport)))));
  const auto operator_bytes = op.Bytes();
  if (operator_bytes > resources.memory_limit) {
    return false;
  }
  const auto available = std::min(resources.AvailableBytes(&context),
                                  resources.memory_limit - operator_bytes);
  if (required > available) {
    return false;
  }
  const auto allocator = resources.molecule.GetAllocator();
  auto basis = space.MakeBank(n, allocator, bank_bytes);
  auto image = space.MakeBank(n, allocator, bank_bytes);
  auto work = AllocateSolverBuffer<T>(allocator, sizing.scalar);
  auto real = AllocateSolverBuffer<double>(allocator, real_size);
  auto reports = AllocateSolverBuffer<EigenRootReport>(allocator, roots);
  const auto x = space.Bind(basis), hx = space.Bind(image);
  std::optional<CIDeterminantOperator<T>> determinant;
  std::array<std::size_t, kMCSCFDenseSpinorLimit> sector{};
  const auto visit_columns = [&](auto emit) {
    for (auto from = 0UZ; from < n; ++from) {
      determinant->ForColumn(from, [&](auto to, T value) {
        emit(sector[to], sector[from], value);
      });
    }
  };
  if constexpr (direct) {
    determinant.emplace(*direct_input, allocator, direct_bytes);
    sector.fill(n);
    for (auto i = 0UZ; i < n; ++i) {
      std::array<CIDeterminantSpace::Word, 1> bits{};
      op.UnrankInto(i, bits);
      const auto address = determinant->Space().Rank(bits);
      ArrayRequire(address < n && sector[address] == n,
                   ArrayErrorCode::kLayout);
      sector[address] = i;
    }
    space.WithLocal(hx, [&](auto matrix) {
      FillInto(matrix, T{});
      visit_columns(
          [&](auto to, auto from, T value) { matrix.At({to, from}) += value; });
    });
  } else {
    space.WithLocal(x, [&](auto identity) {
      FillInto(identity, T{});
      for (auto i = 0UZ; i < n; ++i) {
        identity.At({i, i}) = T{1};
      }
    });
    op.ApplyBlock(space.ReadOnly(x), hx);
  }
  const NDArray<double, 1> values(real.Span().first(n), {n});
  const bool diagonalized = space.WithLocal(space.ReadOnly(hx), [&](auto h) {
    const auto check = CheckSolverHermitian(h);
    return check.finite && check.defect <= 1e-12 * check.scale &&
           space.WithLocal(x, [&](auto vectors) {
             return EighInto(h, values, vectors,
                             {work.Span(), real.Span().subspan(n), {}}) == 0;
           });
  });
  if (!diagonalized) {
    return false;
  }
  const auto vectors = space.ReadOnly(space.Slice(x, 0, roots));
  const auto product = space.Slice(hx, 0, roots);
  if constexpr (direct) {
    space.WithLocal(vectors, [&](auto coefficients) {
      space.WithLocal(product, [&](auto target) {
        FillInto(target, T{});
        visit_columns([&](auto to, auto from, T value) {
          for (auto j = 0UZ; j < roots; ++j) {
            target.At({to, j}) += value * coefficients.At({from, j});
          }
        });
      });
    });
  } else {
    op.ApplyBlock(vectors, product);
  }
  const auto tolerance = MCSCFSTPOptions(roots).tolerance;
  for (auto j = 0UZ; j < roots; ++j) {
    const auto v = space.Column(vectors, j);
    const auto hv = space.Column(product, j);
    const auto scale = std::max(space.Norm(hv), std::abs(values.At({j})));
    const auto threshold = tolerance.Threshold(scale);
    space.Axpy(-values.At({j}), v, hv);
    const auto residual = space.Norm(hv);
    if (!std::isfinite(residual) || residual > threshold) {
      return false;
    }
    reports.Span()[j] = {values.At({j}),           residual, scale, threshold,
                         SolverStatus::kConverged, true};
  }
  use(op, vectors, std::span<const double>(real.Span().first(roots)),
      std::span<const EigenRootReport>(reports.Span()), available - required);
  return true;
}

template <bool direct, bool dense = false, LapackScalar T, class Prepare,
          class Use>
bool WithMCSCFPreparedSTP(Prepare&& prepare, CISTPOptions options,
                          std::size_t roots, std::size_t guard_roots,
                          const CILocalBackend& resources,
                          ExecutionContext& context, Use&& use,
                          MCSCFCISearch* search, const MCSCFModelRitz<T>* ritz,
                          bool try_dense = false,
                          const CIHamiltonianView<T>* direct_input = nullptr) {
  bool published = false;
  const auto solve = [&](CISTPOptions settings) {
    auto op = prepare(settings);
    auto publish = [&]<class... Args>(Args&&... args)
      requires std::invocable<Use&, Args...>
    {
      published = true;
      use(std::forward<Args>(args)...);
    };
    if constexpr (dense) {
      if (try_dense || settings.cached_link_bytes) {
        try {
          if (TryMCSCFDenseSpinorRoots<direct>(op, roots, guard_roots,
                                               resources, context, publish,
                                               direct_input)) {
            return true;
          }
        } catch (const ArrayError& error) {
          if (published || error.Code() != ArrayErrorCode::kWorkspace) {
            throw;
          }
        }
      }
    }
    return WithMCSCFSTPRoots<direct>(op, roots, guard_roots, resources, context,
                                     publish, search, ritz);
  };
  if (options.cached_link_bytes) {
    try {
      if (solve(options)) {
        return true;
      }
    } catch (const ArrayError& error) {
      if (published || error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
    }
    options.cached_link_bytes = 0;
  }
  return solve(options);
}

template <class Group, bool direct = false,
          MCSCFActiveBackend backend = MCSCFActiveBackend::kCASSCF,
          class Spin = FixedTotalSpin, LapackScalar T, class Use>
bool WithMCSCFSpatialSTP(
    CIHamiltonianView<T> input,
    std::conditional_t<std::same_as<Spin, FixedSz>, CISpatialSectorSelection,
                       CISpinCSFSelection>
        selection,
    std::size_t roots, CILocalBackend resources, ExecutionContext& context,
    Use&& use, std::size_t guard_roots = 0, MCSCFCISearch* search = nullptr,
    const MCSCFModelRitz<std::type_identity_t<T>>* ritz = nullptr) {
  using S = SymmetrySpec<Group, Spin>;
  if constexpr (Group::kOrder == 1) {
    context.Validate([&] {
      const auto identity = [](auto label) {
        return label == Group::kIdentity;
      };
      ArrayRequire(
          std::ranges::all_of(selection.symmetry.active_labels, identity) &&
              std::ranges::all_of(selection.symmetry.frozen_labels, identity),
          ArrayErrorCode::kLayout);
    });
    selection.symmetry.active_labels = {};
    selection.symmetry.frozen_labels = {};
  }
  const auto solver = CISolver(input, resources, S{});
  CISTPOptions options;
  if constexpr (!direct && backend == MCSCFActiveBackend::kSTP) {
    const auto active = input.one_body.shape()[0];
    if (roots == 1 && active >= 5 && active <= 8) {
      options.cached_link_bytes = 1UZ << 20;
    }
  } else if constexpr (!direct && std::same_as<Spin, FixedTotalSpin>) {
    options.cached_link_bytes = kMaxAllocation;
  }
  return WithMCSCFPreparedSTP<direct>(
      [&](auto settings) {
        if constexpr (backend == MCSCFActiveBackend::kSTP) {
          return solver.PrepareSTP(selection, settings, &context);
        } else {
          return solver.Prepare(selection, settings, &context);
        }
      },
      options, roots, guard_roots, resources, context, std::forward<Use>(use),
      search, ritz);
}

template <bool direct = false,
          MCSCFActiveBackend backend = MCSCFActiveBackend::kSTP, class Use>
bool WithMCSCFSpinorSTP(
    CIHamiltonianView<std::complex<double>> input, std::size_t roots,
    CILocalBackend resources, ExecutionContext& context, Use&& use,
    std::size_t guard_roots, MCSCFCISearch* search = nullptr,
    const MCSCFModelRitz<std::complex<double>>* ritz = nullptr,
    bool dense_pair = false) {
  const auto modes = input.Modes();
  const std::array widths{modes / 2, modes - modes / 2};
  const auto solver =
      Method<decltype(input), SpinorFCI>::Bind(input, resources);
  CISTPOptions options;
  if constexpr (!direct) {
    const bool native =
        input.identity.projection == CIProjection::kNativeSpinor;
    // Above the dense cutoff every Davidson trial reuses the same links.
    const bool compact = modes >= 8 && modes <= 16 && input.electrons <= modes;
    if ((roots > 1 && (native || dense_pair)) ||
        (compact && CIDeterminantSpace::Dimension(modes, input.electrons) >
                        kMCSCFDenseSpinorLimit)) {
      // Page buffers need only the requested roots and their homing guards.
      options.roots = std::min(options.roots, ArraySizeAdd(roots, guard_roots));
      options.cached_link_bytes = 16UZ << 20;
    } else if (roots == 1 && native && compact && modes <= 12) {
      options.cached_link_bytes = 1UZ << 20;
    }
  }
  return WithMCSCFPreparedSTP<direct, !direct>(
      [&](auto settings) {
        constexpr auto action = backend == MCSCFActiveBackend::kCASSCF
                                    ? CIAction::kBinSim
                                    : CIAction::kSTP;
        return solver.template Prepare<action>(
            std::span(widths).last(std::min(modes, widths.size())), settings,
            &context);
      },
      options, roots, guard_roots, resources, context, std::forward<Use>(use),
      search, ritz, backend == MCSCFActiveBackend::kCASSCF);
}

// The exact derivative still uses raw mixed ERIs. Prepare the parent-group
// canonical input once from its active slice, without a second AO sweep.
template <class S, MCSCFActiveBackend backend>
class MCSCFSpinorSectors {
  using T = std::complex<double>;
  using Group = typename S::GroupType;
  using Diagonal = typename CISTPGroupTraits<Group>::Diagonal;
  static constexpr bool kDoublets = CIQuaternionGroup<Group>;
  static constexpr bool kDMRG = backend == MCSCFActiveBackend::kDMRG;
  static constexpr bool kKramers =
      std::same_as<typename S::AntiunitaryType, RequireTimeReversal>;
  static_assert(requires { Group::kDoubleGroup; });

 public:
  MCSCFSpinorSectors(CIHamiltonianView<T> input, SCFPointGroupStateView state,
                     Allocator allocator)
      : h_(input) {
    const auto n = h_.Modes();
    const auto closed = h_.identity.frozen_columns.size();
    ArrayRequire(h_.layout == CIOrbitalLayout::kSpinOrbital &&
                     !h_.HasCanonicalPairs() && state.IsDoubleGroup() &&
                     state.Convention() == Group::kConvention &&
                     state.RequiresTimeReversal() == kKramers,
                 ArrayErrorCode::kLayout);
    if constexpr (kDMRG) {
      PrepareDMRG(state, allocator);
    } else {
      PrepareExact(state, allocator);
    }
    if constexpr (kKramers) {
      const auto columns = ArraySizeAdd(n, closed);
      partners_ = AllocateSolverBuffer<std::size_t>(allocator, columns);
      phases_ = AllocateSolverBuffer<std::uint8_t>(allocator, columns);
      const auto active_action = CIKramersActionInto(state, h_.identity.columns,
                                                     partners_.Span().first(n),
                                                     phases_.Span().first(n));
      const auto frozen_action = CIKramersActionInto(
          state, h_.identity.frozen_columns, partners_.Span().last(closed),
          phases_.Span().last(closed));
      (void)CheckCISpinorTimeReversal(h_, active_action, frozen_action, {},
                                      CICovarianceRoundoff::kNative);
    }
  }

  std::span<const std::uint16_t> DMRGSiteCharges() const
    requires kDMRG
  {
    return active_.Span();
  }

  std::uint16_t DMRGCharge(std::uint16_t irrep) const
    requires kDMRG
  {
    if constexpr (kDoublets) {
      irrep = CIDoubleGroupDeterminantSpace<Group>::DiagonalLabel(irrep, 0);
    }
    using Abelian = CIAbelianDeterminantSpace<Diagonal>;
    return RelativeCharge(
        Abelian::Product(irrep, Diagonal::Dual(closed_irrep_)), h_.electrons);
  }

  std::size_t DMRGRootCapacity(std::uint16_t charge, std::size_t cap,
                               Allocator allocator) const
    requires kDMRG
  {
    constexpr auto order = Diagonal::kBaseOrder;
    ArrayRequire(cap > 0 && charge < order, ArrayErrorCode::kBounds);
    using Counts = std::array<std::size_t, order>;
    auto rows = AllocateSolverBuffer<Counts>(allocator,
                                             ArraySizeAdd(h_.electrons, 1UZ));
    std::ranges::fill(rows.Span(), Counts{});
    rows.Span()[0][0] = 1;
    auto modes = 0UZ;
    for (auto label : DMRGSiteCharges()) {
      ArrayRequire(label < order, ArrayErrorCode::kLayout);
      for (auto n = std::min(++modes, h_.electrons); n > 0; --n) {
        for (auto irrep = 0UZ; irrep < order; ++irrep) {
          auto& count = rows.Span()[n][irrep];
          count += std::min(cap - count, rows.Span()[n - 1][irrep ^ label]);
        }
      }
    }
    return rows.Span()[h_.electrons][charge];
  }

  std::size_t DMRGParentRootCapacity(std::uint16_t charge, int sign,
                                     std::size_t cap, Allocator allocator) const
    requires(kDMRG && kDoublets)
  {
    constexpr auto order = Diagonal::kBaseOrder;
    ArrayRequire(cap > 0 && charge < order && (sign == 1 || sign == -1),
                 ArrayErrorCode::kBounds);
    struct OrbitCounts {
      std::size_t fixed, pair;
    };
    using Counts = std::array<OrbitCounts, order>;
    auto rows = AllocateSolverBuffer<Counts>(allocator,
                                             ArraySizeAdd(h_.electrons, 1UZ));
    std::ranges::fill(rows.Span(), Counts{});
    rows.Span()[0][0].fixed = 1;
    const auto add = [cap](auto& destination, auto source) {
      destination += std::min(cap - destination, source);
    };
    for (auto i = 0UZ; i < active_.Size(); i += 2) {
      const auto p = active_.Span()[i], q = active_.Span()[i + 1];
      for (auto n = std::min(i + 2, h_.electrons); n > 0; --n) {
        for (auto irrep = 0UZ; irrep < order; ++irrep) {
          auto& dst = rows.Span()[n][irrep];
          // The first singly occupied pair fixes the representative's row.
          const auto left = rows.Span()[n - 1][irrep ^ p];
          add(dst.pair, left.fixed);
          add(dst.pair, left.pair);
          add(dst.pair, rows.Span()[n - 1][irrep ^ q].pair);
          if (n >= 2) {
            const auto both = rows.Span()[n - 2][irrep ^ p ^ q];
            add(dst.fixed, both.fixed);
            add(dst.pair, both.pair);
          }
        }
      }
    }
    auto result = rows.Span()[h_.electrons][charge];
    if (sign == 1) {
      add(result.pair, result.fixed);
    }
    return result.pair;
  }

 private:
  static std::uint16_t RelativeCharge(std::uint16_t irrep,
                                      std::size_t electrons) {
    using Abelian = CIAbelianDeterminantSpace<Diagonal>;
    // At fixed N, factor out the Nth power of one reference spinor
    // character. The remaining characters are all signs.
    auto relative = irrep;
    const auto base = Diagonal::Dual(Diagonal::kBaseOrder);
    for (auto i = 0UZ; i < electrons % 4; ++i) {
      relative = Abelian::Product(relative, base);
    }
    ArrayRequire(Diagonal::CentralSign(relative) == 1, ArrayErrorCode::kLayout);
    return relative;
  }

  void PrepareDMRG(SCFPointGroupStateView state, Allocator allocator) {
    active_ = AllocateSolverBuffer<std::uint16_t>(allocator, h_.Modes());
    auto closed = AllocateSolverBuffer<std::uint16_t>(
        allocator, h_.identity.frozen_columns.size());
    CISpinorModeChargesInto<S>(state, h_.identity.columns, active_.Span());
    CISpinorModeChargesInto<S>(state, h_.identity.frozen_columns,
                               closed.Span());
    using Abelian = CIAbelianDeterminantSpace<Diagonal>;
    for (auto irrep : closed.Span()) {
      closed_irrep_ = Abelian::Product(closed_irrep_, irrep);
    }
    if constexpr (kDoublets) {
      (void)CIDoubleGroupDeterminantSpace<Group>::ValidateRowSwap(
          h_, {}, CICovarianceRoundoff::kNative);
    }
    for (auto& irrep : active_.Span()) {
      irrep = RelativeCharge(irrep, 1);
    }
  }

  void PrepareExact(SCFPointGroupStateView state, Allocator allocator) {
    const auto n = h_.Modes();
    const auto pairs = PairCount(n, PairKind::kAntisymmetric);
    constexpr auto kStride = kDoublets ? 2UZ : 1UZ;
    active_ = AllocateSolverBuffer<std::uint16_t>(allocator, n / kStride);
    frozen_ = AllocateSolverBuffer<std::uint16_t>(
        allocator, h_.identity.frozen_columns.size() / kStride);
    const auto read_labels = [&](auto columns, auto labels) {
      if constexpr (kDoublets) {
        CIDoubletLabelsInto<Group>(state, columns, labels);
      } else {
        CISpinorModeChargesInto<S>(state, columns, labels);
      }
    };
    read_labels(h_.identity.columns, active_.Span());
    read_labels(h_.identity.frozen_columns, frozen_.Span());
    auto charges = AllocateSolverBuffer<std::uint16_t>(
        allocator, ArraySizeAdd(kDoublets ? n : 0UZ, pairs));
    const auto pair_charges = charges.Span().last(pairs);
    std::span<const std::uint16_t> mode_charges = active_.Span();
    if constexpr (kDoublets) {
      const auto diagonal = charges.Span().first(n);
      for (auto mode = 0UZ; mode < n; ++mode) {
        diagonal[mode] = CIDoubleGroupDeterminantSpace<Group>::DiagonalLabel(
            active_.Span()[mode / 2], mode % 2);
      }
      mode_charges = diagonal;
    }
    CICanonicalPairChargesInto<Diagonal>(mode_charges, pair_charges);
    TensorMemoryPlan<T, 2> layout;
    layout.Add(std::array{n, n});
    layout.Add(std::array{pairs, pairs});
    values_ = AllocateSolverBuffer<T>(allocator, layout.elements);
    const NDArray<T, 2> one(layout.Bind(values_.Span(), 0), {n, n});
    const NDArray<T, 2> two(layout.Bind(values_.Span(), 1), {pairs, pairs});
    const auto keep = [](T value, bool allowed) {
      if (allowed) {
        return value;
      }
      CICheckForbiddenSpinorValue<true>(value);
      return T{};
    };
    for (auto q = 0UZ; q < n; ++q) {
      for (auto p = 0UZ; p < n; ++p) {
        one.At({p, q}) =
            keep(h_.OneBody(p, q), mode_charges[p] == mode_charges[q]);
      }
    }
    for (auto q = 1UZ, pq = 0UZ; q < n; ++q) {
      for (auto p = 0UZ; p < q; ++p, ++pq) {
        for (auto s = 1UZ, rs = 0UZ; s < n; ++s) {
          for (auto r = 0UZ; r < s; ++r, ++rs) {
            two.At({pq, rs}) = keep(h_.Antisymmetrized(p, q, r, s),
                                    pair_charges[pq] == pair_charges[rs]);
          }
        }
      }
    }
    if constexpr (kDoublets) {
      auto map = AllocateSolverBuffer<CINativePartner>(allocator, n);
      for (auto p = 0UZ; p < n; ++p) {
        map.Span()[p] = {p ^ 1UZ, false};
      }
      CIProjectNativeMatrix(one, {map.Span(), false});
    } else {
      CIProjectNativeMatrix(one);
    }
    CIProjectNativeMatrix(two);
    h_.one_body = one.AsConst();
    h_.chemists = {};
    h_.pair_integrals = two.AsConst();
  }

 public:
  template <bool direct, class Use>
  bool WithRoots(std::uint16_t irrep, std::size_t roots, std::size_t guard,
                 CILocalBackend resources, ExecutionContext& context, Use&& use,
                 MCSCFCISearch* search = nullptr,
                 const MCSCFModelRitz<T>* ritz = nullptr) const
    requires(!kDMRG)
  {
    // Solve the complete complex parent sector. Time reversal constrains
    // the orbitals and completes the partner density independently.
    auto input = h_;
    const auto solver =
        Method<CIHamiltonianView<T>, SpinorFCI, SymmetrySpec<Group>>::Bind(
            input, resources);
    const std::array widths{h_.Modes()};
    const auto selection = [&] {
      if constexpr (kDoublets) {
        return CIDoubleGroupSelection{active_.Span(), irrep, 0, frozen_.Span()};
      } else {
        return CISTPSectorSelection{active_.Span(), irrep, frozen_.Span()};
      }
    }();
    constexpr bool kDense = kKramers && Group::kOrder == 2;
    return WithMCSCFPreparedSTP<direct, kDense>(
        [&](auto options) {
          constexpr auto action = backend == MCSCFActiveBackend::kCASSCF
                                      ? CIAction::kBinSim
                                      : CIAction::kSTP;
          return solver.template Prepare<action>(widths, selection, options,
                                                 &context);
        },
        {}, roots, guard, resources, context, std::forward<Use>(use), search,
        ritz, kDense && roots == 2 && Group::CentralSign(irrep) == -1,
        direct ? &input : nullptr);
  }

  template <std::size_t rank>
  void CompleteDensity(MCSCFLevel level, NDArray<T, rank> density,
                       [[maybe_unused]] bool verify_kramers = true) const {
    if (level.multiplicity == 1) {
      return;
    }
    ArrayRequire(level.multiplicity == 2 && (kDoublets || kKramers),
                 ArrayErrorCode::kLayout);
    // The quaternion row swap is the unitary -iσx on each doublet.
    // Its common phase cancels in number-conserving density operators.
    const auto n = h_.Modes();
    for (auto linear = 0UZ; linear < density.Size(); ++linear) {
      auto encoded = linear;
      std::array<std::size_t, rank> p{}, mate{};
      bool negative = false;
      for (auto i = rank; i-- > 0;) {
        p[i] = encoded % n;
        encoded /= n;
        if constexpr (kDoublets) {
          mate[i] = p[i] ^ 1UZ;
        } else if constexpr (kKramers) {
          mate[i] = partners_.Span()[p[i]];
          negative ^= phases_.Span()[p[i]] == 2;
        }
      }
      if (mate < p) {
        continue;
      }
      const auto transform = [&](T value) {
        if constexpr (!kDoublets && kKramers) {
          return negative ? -std::conj(value) : std::conj(value);
        } else {
          return value;
        }
      };
      auto& value = density.data()[density.Offset(p)];
      auto& reflected = density.data()[density.Offset(mate)];
      if constexpr (kDMRG && kDoublets && kKramers) {
        if (verify_kramers) {
          // The row exchange and time reversal agree on the density of
          // a covariant equal-weight ensemble.
          bool change_sign = false;
          for (auto index : p) {
            ArrayRequire(partners_.Span()[index] == (index ^ 1UZ),
                         ArrayErrorCode::kLayout);
            change_sign ^= phases_.Span()[index] == 2;
          }
          const auto defect = [&](T entry) {
            return std::abs(
                entry - (change_sign ? -std::conj(entry) : std::conj(entry)));
          };
          ArrayRequire(std::max(defect(value), defect(reflected)) <= 1e-8,
                       ArrayErrorCode::kNumeric);
        }
      }
      const auto average = .5 * (value + transform(reflected));
      value = average;
      reflected = transform(average);
    }
  }

  MonomialAntiunitaryAction ActiveTimeReversal() const
    requires kKramers
  {
    return {partners_.Span().first(h_.Modes()),
            phases_.Span().first(h_.Modes()), -1};
  }

 private:
  CIHamiltonianView<T> h_;
  Buffer<T> values_;
  Buffer<std::uint16_t> active_, frozen_;
  Buffer<std::size_t> partners_;
  Buffer<std::uint8_t> phases_;
  std::uint16_t closed_irrep_ = Diagonal::kIdentity;
};

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_ACTIVE_HPP
