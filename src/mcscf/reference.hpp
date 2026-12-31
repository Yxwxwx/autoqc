#ifndef AUTOQC_MCSCF_REFERENCE_HPP
#define AUTOQC_MCSCF_REFERENCE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <type_traits>

#include "ao2mo/plan.hpp"
#include "ci/integrals.hpp"
#include "ci/orbital_frame.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"

namespace autoqc {

struct MCSCFRootReport {
  MCSCFLevel level;
  double energy = 0., residual = 0., fidelity = 1.;
  std::size_t sector_root = 0;
  std::optional<double> sweep_energy_change = std::nullopt;
  double discarded_weight = 0.;
  std::size_t sweeps = 0;
  std::size_t dmrg_sector = 0;
  double dmrg_davidson_threshold = 0.;
  std::size_t bond_dimension = 0;
  std::uint16_t dmrg_charge = 0;
  std::size_t subspace_size = 1;
  double dmrg_parent_leakage = 0.;
};

template <std::size_t targets, LapackScalar T = double>
struct MCSCFResult {
  SCFResult<T> reference;
  std::optional<CITrialOrbitals<T>> frame;
  Buffer<std::size_t> occupied;
  std::size_t closed = 0;
  std::size_t frozen = 0;
  std::array<Buffer<T>, targets> coefficients;
  std::array<MCSCFRootReport, targets> roots{};
  MCSCFStatus status = MCSCFStatus::kIterationLimit;
  std::size_t iterations = 0, rejected_steps = 0;
  double energy = 0., energy_change = 0., gradient_rms = 0., gradient_max = 0.;
  MCSCFWMKReport wmk{};
  std::size_t wmk_internal_steps = 0, wmk_internal_solves = 0;
  double wmk_internal_reduction = 0.;
  double wmk_actual_reduction = 0., wmk_step_scale = 0.;
  std::size_t diis_extrapolations = 0, qn_steps = 0;
  std::size_t active_evaluations = 0, fixed_ci_model_evaluations = 0;
  std::size_t fixed_ci_microsteps = 0, fixed_ci_restarts = 0;
  std::size_t active_electrons = 0;
  std::uint64_t native_mps_version = 0;
  BasisDigest native_mps_frame{};
  MCSCFActiveBackend active_backend = MCSCFActiveBackend::kCASSCF;
  MCSCFCIBasis ci_basis =
      std::same_as<T, double> ? MCSCFCIBasis::kSU2 : MCSCFCIBasis::kSpinor;
  GtoBackend integral_backend = kGtoBackend;
  double light_speed = 0.;
  double wall_seconds = 0., cpu_seconds = 0.;
  std::size_t peak_scratch_bytes = 0, native_reservation_bytes = 0;

  bool Converged() const {
    return status == MCSCFStatus::kConverged;
  }

  NDArray<const T, 2> Coefficients() const& {
    return frame ? frame->Coefficients(reference)
                 : reference.Coefficients().SliceAxis(
                       1, NDArraySlice::Range(0, reference.Report().rank));
  }
  NDArray<const T, 2> Coefficients() const&& = delete;
};

// Bind accepted MPS data to the ordered active and closed orbital frame.
template <std::size_t targets, LapackScalar T>
BasisDigest MCSCFMPSFrameIdentity(const MCSCFResult<targets, T>& result) {
  BasisHash hash;
  const auto c = result.Coefficients();
  hash.Word(result.active_electrons);
  hash.Word(result.closed);
  hash.Word(result.frozen);
  hash.Word(result.occupied.Size());
  for (auto byte : result.reference.Frame().identity) {
    hash.Byte(byte);
  }
  hash.Word(c.shape()[0]);
  hash.Word(c.shape()[1]);
  for (const auto orbital : result.occupied.Span()) {
    hash.Word(orbital);
    for (std::size_t ao = 0; ao < c.shape()[0]; ++ao) {
      hash.Scalar(c.At({ao, orbital}));
    }
  }
  return hash.Finish();
}

template <LapackScalar T>
AO2MODataVersion MCSCFMixedVersion(const SCFResult<T>& reference,
                                   NDArray<const T, 2> coefficients) {
  BasisHash hash;
  for (auto value : reference.Identity()) {
    hash.Byte(value);
  }
  for (auto i = 0UZ; i < coefficients.Size(); ++i) {
    hash.Scalar(coefficients.Read(coefficients.LinearOffset(i)));
  }
  return {hash.Finish(), 1};
}

template <bool selected_square = false, LapackScalar T>
void MCSCFMixedOneBodyInto(NDArray<const T, 2> hcore,
                           const AO2MOSelection<T>& occupied,
                           NDArray<T, 2> output, Allocator allocator) {
  const auto c = occupied.coefficients;
  const auto n = c.shape()[0], o = output.shape()[0];
  const auto r = selected_square ? o : c.shape()[1];
  auto packed = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, o));
  auto half = AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, r));
  const NDArray<T, 2> co(packed.Span(), {n, o});
  const NDArray<T, 2> hc(half.Span(), {n, r});
  occupied.PackInto(co);
  MatmulInto(hcore, selected_square ? co.AsConst() : c, hc);
  MatmulInto(co.Adjoint(), hc.AsConst(), output);
}

// The effective Fock uses the physical response of the same HF binding.
// Equal half-densities in both ROHF channels give the spin-free response.
template <class HF, LapackScalar T>
void MCSCFFockInto(const HF& hf, const SCFResult<T>& reference,
                   const CITrialOrbitals<std::type_identity_t<T>>* trial,
                   std::span<const std::size_t> closed,
                   std::span<const std::size_t> active,
                   NDArray<const T, 2> active_density, NDArray<T, 2> output,
                   ExecutionContext& context, std::size_t memory_limit,
                   std::span<const MCSCFOrbital> partition = {},
                   SCFSphericalCoulombView source = {},
                   bool direct_jk = false) {
  const auto& molecule = reference.Molecule();
  const auto n = reference.Frame().dimension;
  const auto rank = reference.Report().rank;
  const auto channels = reference.Channels();
  const bool dirac = reference.Frame().layout == AOFrameLayout::kRkb;
  const bool receiving = context.Rank() == 0;
  const auto limit = std::min(
      {memory_limit, context.MemoryLimit(), molecule.MaxMemoryBytes()});
  const auto live = ArraySizeAdd(reference.Bytes(), trial ? trial->Bytes() : 0);
  context.Require(live <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(molecule.GetAllocator(), limit - live);
  const auto work = budget.GetAllocator();
  Buffer<T> density, potential;
  NDArray<T, 3> d, v;
  NDArray<const T, 2> c;
  const auto shape = std::array{channels, n, n};
  const auto square = ArrayMultiply(n, n);
  context.Validate([&] {
    if constexpr (std::same_as<T, double>) {
      ArrayRequire(
          reference.Frame() ==
                  MakeAOFrame(molecule.View(), AoRepresentation::kSpherical) &&
              (channels == 1 || channels == 2),
          ArrayErrorCode::kLayout);
    } else {
      ArrayRequire(reference.Frame() == hf.Frame() && channels == 1,
                   ArrayErrorCode::kLayout);
    }
    ValidateCIColumns(active, closed, rank);
    ArrayRequire(
        std::ranges::equal(active_density.shape(),
                           std::array{active.size(), active.size()}) &&
            std::ranges::equal(output.shape(), std::array{rank, rank}) &&
            (partition.size() == rank || (!dirac && partition.empty())),
        ArrayErrorCode::kShape);
    ArrayRequire(output.IsContiguous() && !output.IsConjugated(),
                 ArrayErrorCode::kLayout);
    c = trial ? trial->Coefficients(reference) : reference.Coefficients();
    c = c.SliceAxis(1, NDArraySlice::Range(0, rank));
    ArrayCheckOutput(output, c, active_density, reference.Hcore());
    ArrayCheckScratch(active, output);
    ArrayCheckScratch(closed, output);
    ArrayCheckScratch(partition, output);
    if (!receiving) {
      return;
    }
    const auto elements = ArrayProduct(shape);
    density = AllocateSolverBuffer<T>(work, elements);
    potential = AllocateSolverBuffer<T>(work, elements);
    d = {density.Span(), shape};
    v = {potential.Span(), shape};
    const auto stride = std::max(closed.size(), active.size());
    auto packed = AllocateSolverBuffer<T>(work, ArrayMultiply(n, stride));
    const auto select = [&](std::span<const std::size_t> columns) {
      const NDArray<T, 2> dest(packed.Span(), {n, columns.size()});
      AO2MOSelection<T>{
          reference.Frame(), {reference.Identity(), 1}, c, columns}
          .PackInto(dest);
      return dest.AsConst();
    };
    const NDArray<T, 2> first(density.Span().first(square), {n, n});
    const auto c_closed = select(closed);
    const auto inverse = 1. / channels;
    constexpr auto filling = std::same_as<T, double> ? 2. : 1.;
    MatmulInto(c_closed, c_closed.Adjoint(), first, {}, T(filling * inverse));
    if (!active.empty()) {
      const auto width = active.size();
      auto product = AllocateSolverBuffer<T>(work, ArrayMultiply(n, width));
      const NDArray<T, 2> temp(product.Span(), {n, width});
      const auto c_active = select(active);
      const auto required = MatmulWorkspace(c_active, active_density, temp);
      auto scratch = AllocateSolverBuffer<T>(work, required);
      MatmulInto(c_active, active_density, temp, scratch.Span());
      MatmulInto(temp.AsConst(), c_active.Adjoint(), first, {}, T(inverse),
                 T{1});
    }
    if (channels == 2) {
      std::ranges::copy(first.Storage(),
                        density.Span().subspan(square).begin());
    }
  });
  auto available = budget.AvailableBytes();
  if (context.Size() > 1) {
    available = context.MinCount(available);
  }
  const auto apply = [&](const auto& response, std::size_t) {
    response(reference.Frame(), d.AsConst(), v);
  };
  const auto response_limit = ArraySizeAdd(available, reference.Bytes());
  if constexpr (std::same_as<T, double> && requires {
                  hf.WithBorrowedCoulombResponse(context, reference, apply,
                                                 response_limit, source);
                }) {
    hf.WithBorrowedCoulombResponse(context, reference, apply, response_limit,
                                   source);
  } else if constexpr (requires {
                         hf.WithDirectResponse(context, reference, apply,
                                               response_limit);
                       }) {
    if (direct_jk) {
      hf.WithDirectResponse(context, reference, apply, response_limit);
    } else {
      hf.WithResponse(context, reference, apply, response_limit);
    }
  } else {
    hf.WithResponse(context, reference, apply, response_limit);
  }
  context.Validate([&] {
    if (receiving) {
      auto product = AllocateSolverBuffer<T>(work, ArrayMultiply(n, rank));
      const NDArray<T, 2> tmp(product.Span(), {n, rank});
      const NDArray<const T, 2> interaction(potential.Span().first(square),
                                            {n, n});
      MatmulInto(reference.Hcore(), c, tmp);
      MatmulInto(interaction, c, tmp, {}, T{1}, T{1});
      MatmulInto(c.Adjoint(), tmp.AsConst(), output);
      if (dirac) {
        // Apply the fixed no-pair projector before validating the Fock in
        // the electronic singles space. The Dirac sea cancels at a larger
        // energy scale and lies outside this operator's domain.
        for (auto p = 0UZ; p < rank; ++p) {
          if (partition[p] == MCSCFOrbital::kExcluded) {
            for (auto q = 0UZ; q < rank; ++q) {
              output.At({p, q}) = output.At({q, p}) = T{};
            }
          }
        }
      }
      CIProjectNativeMatrix(output);
    }
  });
  if (context.Size() > 1) {
    context.Broadcast(std::span(output.data(), output.Size()), 0);
  }
}

// Replicate packed real AO integrals for the local real or spinor transform.
inline Buffer<double> MCSCFPrepareSphericalCoulomb(const Mole& molecule,
                                                   GtoBackend backend,
                                                   std::size_t pairs,
                                                   BudgetAllocator<>& budget,
                                                   ExecutionContext& context,
                                                   bool partitioned = false) {
  const auto mol = molecule.View();
  const auto allocator = budget.GetAllocator();
  Buffer<double> storage;
  context.Validate([&] {
    storage =
        AllocateSolverBuffer<double>(allocator, ArrayMultiply(pairs, pairs));
  });
  std::exception_ptr failure;
  if (partitioned || context.Rank() == 0) {
    try {
      auto policy = context.Policy();
      if (policy.mode == ExecutionMode::kInnerBlas) {
        policy.mode = ExecutionMode::kSerial;
        policy.max_threads = 1;
      }
      auto local = context.Local(policy);
      auto admission = budget.ReserveBytes(sizeof(GtoPlan) + sizeof(local));
      ArrayRequire(as<bool>(admission), ArrayErrorCode::kWorkspace);
      GtoRequest request(backend, GtoOperator::kCoulomb,
                         AoRepresentation::kSpherical);
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      const GtoPlan plan(request, mol, GtoSymmetry::kS4, allocator,
                         budget.AvailableBytes());
      const auto workers =
          std::min(plan.Size(), policy.mode == ExecutionMode::kOuterParallel
                                    ? as<std::size_t>(policy.max_threads)
                                    : 1UZ);
      const auto payload = plan.ExternalMemory();
      const auto external_bytes = ArraySizeAdd(
          ArrayMultiply(backend == GtoBackend::kLibcint ? 1UZ : workers,
                        payload.packing_payload_bytes),
          ArrayMultiply(workers, payload.batch_payload_bytes));
      auto external = budget.ReserveBytes(external_bytes);
      ArrayRequire(as<bool>(external), ArrayErrorCode::kWorkspace);
      auto owner =
          molecule.ResourceOwner()->ReserveExternalBytes(external_bytes);
      const NDArray<double, 2> source(storage.Span(), {pairs, pairs});
      if (partitioned && context.Size() > 1) {
        plan.Into(mol, source.AsDynamic(), allocator, local,
                  as<std::size_t>(context.Rank()),
                  as<std::size_t>(context.Size()));
      } else {
        plan.Into(mol, source.AsDynamic(), allocator, local);
      }
      local.Close();
    } catch (...) {
      failure = std::current_exception();
    }
  }
  context.Validate([&] {
    if (failure) {
      std::rethrow_exception(failure);
    }
  });
  if (context.Size() > 1) {
    if (partitioned) {
      context.Sum(storage.Span());
    } else {
      context.Broadcast(storage.Span(), 0);
    }
  }
  return storage;
}

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_REFERENCE_HPP
