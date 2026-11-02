#ifndef AUTOQC_MOL_POTENTIAL_HPP
#define AUTOQC_MOL_POTENTIAL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <type_traits>

#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

// Phi(r) = weight*erf(sqrt(zeta)*|r-center|)/|r-center|, in atomic units.
// This is a signed external potential, not a nuclear charge or orbital GTO.
struct GaussianPotentialTerm {
  std::array<double, 3> center;
  double weight, zeta;
};

// One-time preparation/integration with explicit resources. Outputs are V and
// unscaled p.V.p (real spherical) or sigma.p V sigma.p (native spinor).
// Admission/metadata failures preserve outputs; a kernel/numeric failure after
// integration starts invalidates them. Backend memory is separate from budget.
template <LapackScalar T, bool with_momentum = true>
void GaussianPotentialInto(MoleView molecule, GtoRequest request,
                           std::span<const GaussianPotentialTerm> terms,
                           NDArray<T, 2> value, NDArray<T, 2> momentum,
                           Allocator allocator,
                           std::size_t byte_limit = kMaxAllocation) {
  constexpr bool kSpinor = std::is_same_v<T, std::complex<double>>;
  constexpr auto kRepresentation =
      kSpinor ? AoRepresentation::kSpinor : AoRepresentation::kSpherical;
  const std::array inputs{molecule};
  const auto capability = QueryGto(request, inputs);
  ArrayRequire(request.backend == GtoBackend::kLibcint &&
                   request.op == GtoOperator::kNuclear &&
                   request.representation == kRepresentation &&
                   request.nuclear_slot == 0 &&
                   (capability.support == GtoSupport::kNative ||
                    capability.support == GtoSupport::kAdapted),
               ArrayErrorCode::kBackend);
  const auto n = MakeAOFrame(molecule, kRepresentation).dimension;
  const std::array destinations{value, momentum};
  const auto outputs =
      std::span(destinations).template first<with_momentum ? 2 : 1>();
  for (const auto output : outputs) {
    ArrayRequire(!output.IsDistributed() && !output.IsConjugated() &&
                     output.shape()[0] == n && output.shape()[1] == n,
                 ArrayErrorCode::kLayout);
    ArrayCheckOutput(output);
    ArrayCheckScratch(terms, output);
    const auto disjoint = [&](auto range) { ArrayCheckScratch(range, output); };
    disjoint(molecule.assignments);
    disjoint(molecule.centers);
    disjoint(molecule.bases);
    disjoint(molecule.layout.shells);
    disjoint(molecule.layout.atom_shell_offsets);
    disjoint(molecule.layout.center_basis_values);
    for (const auto offsets : molecule.layout.ao_loc) {
      disjoint(offsets);
    }
    for (const auto& basis : molecule.bases) {
      disjoint(basis.shells);
      disjoint(basis.exponents);
      disjoint(basis.coefficients);
    }
  }
  if constexpr (with_momentum) {
    ArrayCheckOutput(value, momentum);
  }
  for (const auto& term : terms) {
    ArrayRequire(std::isfinite(term.weight) && std::isfinite(term.zeta) &&
                     term.zeta > 0 &&
                     std::ranges::all_of(term.center,
                                         [](double coordinate) {
                                           return std::isfinite(coordinate);
                                         }),
                 ArrayErrorCode::kNumeric);
  }
  const auto fixed =
      ArrayMultiply(ArrayMultiply(n, n), (with_momentum ? 2 : 1) * sizeof(T));
  const auto limit = std::min(byte_limit, MoleMemoryBytes(molecule.max_memory));
  ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
  if (terms.empty()) {
    for (const auto output : outputs) {
      FillInto(output, T{});
    }
    return;
  }
#ifdef AUTOQC_USE_LIBCINT
  BudgetAllocator budget(allocator, limit - fixed);
  const auto remaining = [&] {
    return limit - fixed - budget.Stats().live_bytes;
  };
  const auto counts = CintPackingCounts(inputs, kRepresentation);
  ArrayRequire(counts[3] == n, ArrayErrorCode::kLayout);
  const auto packing = CintMemory(counts, 0, 0, kRepresentation, remaining());
  auto backing = GtoAllocate<std::byte>(budget.GetAllocator(), packing.Bytes());
  ModuleResources resources(packing, backing.Span());
  resources.BeginPhase(0);
  const auto shell_size = [&](std::size_t index) {
    const auto instance = molecule.layout.shells[index];
    const auto radial =
        molecule.bases[instance.basis_slot].shells[instance.radial_shell];
    return ArrayMultiply(radial.nctr, AngularSize(radial.l, kRepresentation));
  };
  {
    std::size_t coefficients = 0;
    for (const auto instance : molecule.layout.shells) {
      const auto shell =
          molecule.bases[instance.basis_slot].shells[instance.radial_shell];
      coefficients =
          ArraySizeAdd(coefficients, ArrayMultiply(shell.nprim, shell.nctr));
    }
    auto normalized = GtoAllocate<double>(budget.GetAllocator(), coefficients);
    std::size_t offset = 0;
    for (const auto instance : molecule.layout.shells) {
      const auto basis = molecule.bases[instance.basis_slot];
      const auto shell = basis.shells[instance.radial_shell];
      const auto count = ArrayMultiply(shell.nprim, shell.nctr);
      NormalizeRadialCoefficientsInto(basis, instance.radial_shell,
                                      normalized.Span().subspan(offset, count));
      offset += count;
    }
    PackCint(inputs, request, resources, normalized.Span());
  }
  const std::array<CINTIntegralFunction*, 2> functions = [&] {
    if constexpr (kSpinor) {
      return std::array{int1e_rinv_spinor, int1e_sprinvsp_spinor};
    } else {
      return std::array{int1e_rinv_sph, int1e_prinvp_sph};
    }
  }();
  const auto atoms = resources.template Get<int>(0),
             shells = resources.template Get<int>(1);
  const auto env = resources.template Get<double>(2),
             factors = resources.template Get<double>(3);
  std::copy(terms[0].center.begin(), terms[0].center.end(),
            env.data() + PTR_RINV_ORIG);
  env[PTR_RINV_ZETA] = terms[0].zeta;
  const auto natm = GtoInteger(atoms.size() / ATM_SLOTS),
             nbas = GtoInteger(shells.size() / BAS_SLOTS);
  std::size_t cache_count = 0, block_count = 0;
  for (int a = 0; a < nbas; ++a) {
    for (int b = 0; b <= a; ++b) {
      std::array indices{a, b};
      block_count =
          std::max(block_count, ArrayMultiply(shell_size(a), shell_size(b)));
      for (auto* function :
           std::span(functions).template first<with_momentum ? 2 : 1>()) {
        const auto required =
            function(nullptr, nullptr, indices.data(), atoms.data(), natm,
                     shells.data(), nbas, env.data(), nullptr, nullptr);
        ArrayRequire(required > 0, ArrayErrorCode::kBackend);
        cache_count = std::max(cache_count, static_cast<std::size_t>(required));
      }
    }
  }
  auto cache = GtoAllocate<double>(budget.GetAllocator(), cache_count);
  auto raw = GtoAllocate<T>(budget.GetAllocator(), block_count);
  for (const auto output : outputs) {
    FillInto(output, T{});
  }
  std::size_t oa = 0;
  for (int a = 0; a < nbas; ++a) {
    const auto na = shell_size(a);
    std::size_t ob = 0;
    for (int b = 0; b <= a; ++b) {
      const auto nb = shell_size(b);
      std::array indices{a, b};
      for (const auto& term : terms) {
        if (term.weight == 0) {
          continue;
        }
        std::copy(term.center.begin(), term.center.end(),
                  env.data() + PTR_RINV_ORIG);
        env[PTR_RINV_ZETA] = term.zeta;
        for (std::size_t op = 0; op < outputs.size(); ++op) {
          const auto present =
              functions[op](reinterpret_cast<double*>(raw.Data()), nullptr,
                            indices.data(), atoms.data(), natm, shells.data(),
                            nbas, env.data(), nullptr, cache.Data());
          ArrayRequire(present >= 0, ArrayErrorCode::kBackend);
          if (present == 0) {
            continue;
          }
          const auto output = outputs[op];
          for (std::size_t i = 0; i < na; ++i) {
            for (std::size_t j = 0; j < nb; ++j) {
              if (a == b && i < j) {
                continue;
              }
              const auto element = term.weight * factors[oa + i] *
                                   factors[ob + j] * raw.Span()[i + na * j];
              ArrayRequire(std::isfinite(std::abs(element)),
                           ArrayErrorCode::kNumeric);
              output.At({oa + i, ob + j}) += element;
            }
          }
        }
      }
      // Proven same-space Hermitian operator; a canonical element owns its
      // conjugate partner. No projection of caller-supplied numerical data.
      for (const auto output : outputs) {
        for (std::size_t i = 0; i < na; ++i) {
          for (std::size_t j = 0; j < nb; ++j) {
            if (a == b && i < j) {
              continue;
            }
            auto& element = output.At({oa + i, ob + j});
            ArrayRequire(std::isfinite(std::abs(element)),
                         ArrayErrorCode::kNumeric);
            if (oa + i == ob + j) {
              element = T(std::real(element));
            }
            output.At({ob + j, oa + i}) = ArrayConjugate(element);
          }
        }
      }
      ob += nb;
    }
    oa += na;
  }
#else
  (void)allocator;
  ArrayRequire(false, ArrayErrorCode::kBackend);
#endif
}

// Value-only preparation avoids momentum kernels and their larger cache.
template <LapackScalar T>
void GaussianPotentialInto(MoleView molecule, GtoRequest request,
                           std::span<const GaussianPotentialTerm> terms,
                           NDArray<T, 2> value, Allocator allocator,
                           std::size_t byte_limit = kMaxAllocation) {
  GaussianPotentialInto<T, false>(molecule, request, terms, value, value,
                                  allocator, byte_limit);
}

}  // namespace autoqc
#endif  // AUTOQC_MOL_POTENTIAL_HPP
