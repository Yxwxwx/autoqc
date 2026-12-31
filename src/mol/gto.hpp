#ifndef AUTOQC_GTO_HPP
#define AUTOQC_GTO_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/threading.hpp"

#ifdef AUTOQC_USE_LIBCINT
#include "utils/memory_plan.hpp"
#endif
#ifdef AUTOQC_USE_MD
#include <mdgint.hpp>
#include <runtime.hpp>
#endif

#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"  // IWYU pragma: export

namespace autoqc {

inline GtoPlan::GtoPlan(GtoRequest request, std::span<const MoleView> inputs,
                        std::span<const GtoTask> tasks,
                        Allocator planner_allocator,
                        std::size_t execution_limit)
    : request_(request) {
  Prepare(inputs, tasks, planner_allocator, execution_limit);
}
inline void GtoPlan::Prepare(std::span<const MoleView> inputs,
                             std::span<const GtoTask> tasks,
                             Allocator planner_allocator,
                             std::size_t execution_limit) {
  const auto& request = request_;
  for (const auto& input : inputs) {
    execution_limit =
        std::min(execution_limit, MoleMemoryBytes(input.max_memory));
  }
  const auto capability = QueryGto(request, inputs);
  ArrayRequire(capability.support == GtoSupport::kNative ||
                   capability.support == GtoSupport::kAdapted,
               ArrayErrorCode::kBackend);
  blocks_ = GtoAllocate<Block>(planner_allocator, tasks.size());
  states_ = GtoAllocate<BasisDigest>(planner_allocator, inputs.size());
  BasisHash key;
  key.Text("autoqc-gto-plan-v3");
  key.Text(capability.build);
  key.Word(as<std::uint64_t>(request.backend));
  key.Word(as<std::uint64_t>(request.op));
  key.Word(as<std::uint64_t>(request.representation));
  key.Word(as<std::uint64_t>(request.precision));
  key.Word(as<std::uint64_t>(request.memory_mode));
  key.Word(std::bit_cast<std::uint64_t>(request.boys_tolerance));
  key.Word(request.derivative_order);
  key.Word(request.derivative_center);
  key.Word(request.components);
  key.Word(request.nuclear_slot);
  key.Word(std::bit_cast<std::uint64_t>(
      request.exponent_cutoff == 0 ? 0. : request.exponent_cutoff));
  key.Word(std::bit_cast<std::uint64_t>(
      request.schwarz_cutoff == 0 ? 0. : request.schwarz_cutoff));
  if (IsFittedCoulomb(request.op)) {
    for (const auto& input : inputs) {
      if (!input.coulomb) {
        continue;
      }
      const auto& f = *input.coulomb;
      ArrayRequire(inputs.size() == 1 && request.components == 1 && f.rank &&
                       f.frame == MakeAOFrame(input, f.representation),
                   ArrayErrorCode::kLayout);
      if (request.representation == AoRepresentation::kSpinor) {
        (void)CoulombPairFactors<std::complex<double>>(f, request.op);
      } else {
        ArrayRequire(request.representation == f.representation,
                     ArrayErrorCode::kLayout);
        (void)CoulombPairFactors<double>(f, request.op);
      }
      fit_ = f.identity;
      for (auto byte : *fit_) {
        key.Byte(byte);
      }
    }
  }
  key.Word(inputs.size());
  for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
    states_.Span()[slot] = inputs[slot].state_hash;
    for (const auto byte : states_.Span()[slot]) {
      key.Byte(byte);
    }
  }
  key.Word(tasks.size());
  auto shell_offsets = GtoAllocate<std::size_t>(planner_allocator,
                                                ArraySizeAdd(inputs.size(), 1));
  shell_offsets.Span()[0] = 0;
  std::size_t coefficients = 0;
  for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
    const auto& input = inputs[slot];
    shell_offsets.Span()[slot + 1] =
        ArraySizeAdd(shell_offsets.Span()[slot], input.layout.shells.size());
    for (const auto instance : input.layout.shells) {
      const auto shell =
          input.bases[instance.basis_slot].shells[instance.radial_shell];
      coefficients =
          ArraySizeAdd(coefficients, ArrayMultiply(shell.nprim, shell.nctr));
    }
  }
  auto factor_offsets =
      GtoAllocate<std::size_t>(planner_allocator, shell_offsets.Span().back());
  const bool normalize = !fit_ && (request.backend == GtoBackend::kLibcint ||
                                   request.backend == GtoBackend::kMd);
  if (normalize) {
    normalized_ = GtoAllocate<double>(planner_allocator, coefficients);
  }
  std::size_t shell_index = 0, factor_offset = 0, coefficient = 0;
  for (const auto& input : inputs) {
    for (const auto instance : input.layout.shells) {
      const auto basis = input.bases[instance.basis_slot];
      const auto shell = basis.shells[instance.radial_shell];
      factor_offsets.Span()[shell_index++] = factor_offset;
      factor_offset = ArraySizeAdd(
          factor_offset,
          ArrayMultiply(shell.nctr,
                        AngularSize(shell.l, request.representation)));
      const auto size = ArrayMultiply(shell.nprim, shell.nctr);
      if (normalize) {
        NormalizeRadialCoefficientsInto(
            basis, instance.radial_shell,
            normalized_.Span().subspan(coefficient, size));
      }
      coefficient += size;
    }
  }
  std::size_t output = 0;
  for (std::size_t t = 0; t < tasks.size(); ++t) {
    auto& block = blocks_.Span()[t];
    std::size_t cart_product = 1, contractions = 1;
    block.shape.fill(1);
    for (std::size_t axis = 0; axis < Rank(); ++axis) {
      const auto task = tasks[t].axes[axis];
      ArrayRequire(task.slot < inputs.size(), ArrayErrorCode::kBounds);
      const auto& input = inputs[task.slot];
      ArrayRequire(task.shell < input.layout.shells.size(),
                   ArrayErrorCode::kBounds);
      const auto instance = input.layout.shells[task.shell];
      const auto shell =
          input.bases[instance.basis_slot].shells[instance.radial_shell];
      const auto index = shell_offsets.Span()[task.slot] + task.shell;
      block.shells[axis] = GtoInteger(index);
      block.shape[axis] = ArrayMultiply(
          shell.nctr, AngularSize(shell.l, request.representation));
      block.factors[axis] = factor_offsets.Span()[index];
      cart_product = ArrayMultiply(
          cart_product, AngularSize(shell.l, AoRepresentation::kCartesian));
      contractions = ArrayMultiply(contractions, shell.nctr);
      key.Word(task.slot);
      key.Word(task.shell);
    }
    if (fit_) {
      output = std::max(output, ArrayProduct(block.shape));
      continue;
    }
    if (request.backend == GtoBackend::kLibcint) {
      // libcint uses signed int intermediates even in its size query. Reject a
      // conservative bound before entering that query, rather than detect wrap.
      auto integer_bound =
          ArrayMultiply(256, ArrayMultiply(cart_product, contractions));
      if (Rank() == 2) {
        integer_bound = ArraySizeAdd(
            integer_bound,
            ArrayMultiply(
                64, ArrayMultiply(ArrayMultiply(cart_product, cart_product),
                                  contractions)));
      }
      (void)GtoInteger(
          ArraySizeAdd(integer_bound, std::size_t{128} * 64 * 64 * 4));
    }
    if (request.backend == GtoBackend::kMd) {
      const auto capacity = request.op == GtoOperator::kCoulomb
                                ? std::min(std::size_t{64}, tasks.size())
                                : 1;
      std::size_t buffers = request.op == GtoOperator::kGauntSLLS ||
                                    request.op == GtoOperator::kGauntSLSL ||
                                    request.op == GtoOperator::kBreitSLLS ||
                                    request.op == GtoOperator::kBreitSLSL
                                ? 2
                                : 1;
      if (Rank() == 4 && capacity == 1 && request.op == GtoOperator::kCoulomb &&
          request.representation != AoRepresentation::kSpinor) {
        std::array<mdgint::ShellShape, 4> shapes;
        for (std::size_t axis = 0; axis < 4; ++axis) {
          const auto selected = tasks[t].axes[axis];
          const auto& input = inputs[selected.slot];
          const auto instance = input.layout.shells[selected.shell];
          const auto shell =
              input.bases[instance.basis_slot].shells[instance.radial_shell];
          shapes[axis] = {GtoInteger(shell.l), shell.nprim,
                          GtoInteger(shell.nctr)};
        }
        buffers = mdgint::CoulombOutputBufferCount(
            shapes, {request.precision == GtoPrecision::kBinary64
                         ? mdgint::Arithmetic::FP64
                         : mdgint::Arithmetic::Extended,
                     request.boys_tolerance});
      }
      external_.batch_payload_bytes = std::max(
          external_.batch_payload_bytes,
          ArrayMultiply(ArrayMultiply(ArrayMultiply(buffers, capacity),
                                      ArrayProduct(block.shape)),
                        request.representation == AoRepresentation::kSpinor
                            ? sizeof(std::complex<double>)
                            : sizeof(double)));
    }
    output = std::max(
        output, ArrayMultiply(request.components, ArrayProduct(block.shape)));
  }
  if (fit_) {
    std::array<ModuleMemorySlot, 6> slots;
    slots.fill(ModuleMemorySlot::For<double>(0, 0, 1, MemoryPurpose::kWorker));
    slots[0] = request.representation == AoRepresentation::kSpinor
                   ? ModuleMemorySlot::For<std::complex<double>>(
                         output, 0, 1, MemoryPurpose::kWorker)
                   : ModuleMemorySlot::For<double>(output, 0, 1,
                                                   MemoryPurpose::kWorker);
    memory_.emplace(
        ModuleMemoryPlan<6>::Prepare(slots, false, execution_limit));
    key_ = key.Finish();
    if (request.schwarz_cutoff != 0) {
      PrepareSchwarz(inputs[0], planner_allocator, execution_limit);
    }
    return;
  }
#ifdef AUTOQC_USE_LIBCINT
  if (request.backend == GtoBackend::kLibcint) {
    const auto counts = CintPackingCounts(inputs, request.representation);
    const auto temporary =
        CintMemory(counts, 0, 0, request.representation, execution_limit);
    auto packing = GtoAllocate<std::byte>(planner_allocator, temporary.Bytes());
    ModuleResources resources(temporary, packing.Span());
    resources.BeginPhase(0);
    PackCint(inputs, request, resources, normalized_.Span());
    auto* function = CintFunction(request);
    std::size_t cache = 0;
    const auto basis = resources.Get<int>(1);
    const auto query = [&](std::array<int, 4> shells) {
      if (request.op == GtoOperator::kCoulomb &&
          request.representation != AoRepresentation::kSpinor) {
        std::ranges::reverse(shells);
      }
      const auto required = function(
          nullptr, nullptr, shells.data(), resources.Get<int>(0).data(),
          GtoInteger(counts[0] / ATM_SLOTS), basis.data(),
          GtoInteger(counts[1] / BAS_SLOTS), resources.Get<double>(2).data(),
          nullptr, nullptr);
      ArrayRequire(required > 0, ArrayErrorCode::kBackend);
      cache = std::max(cache, as<std::size_t>(required));
    };
    if (whole_ && whole_->compact && inputs[0].centers.size() == 1 &&
        request.representation == AoRepresentation::kSpinor) {
      // libcint's coincident-center spinor cache query depends on angular
      // shape, primitive/contraction counts and kappa, not radial exponents.
      const auto nshell = basis.size() / BAS_SLOTS;
      auto unique = GtoAllocate<int>(planner_allocator, nshell);
      const auto shape = [&](std::size_t shell) {
        const auto row = basis.subspan(shell * BAS_SLOTS, BAS_SLOTS);
        return std::array{row[ANG_OF], row[NPRIM_OF], row[NCTR_OF],
                          row[KAPPA_OF]};
      };
      std::size_t count = 0;
      for (std::size_t shell = 0; shell < nshell; ++shell) {
        const auto key = shape(shell);
        const auto selected = unique.Span().first(count);
        if (std::ranges::none_of(selected, [&](int other) {
              return key == shape(as<std::size_t>(other));
            })) {
          unique.Span()[count++] = GtoInteger(shell);
        }
      }
      const auto representatives = unique.Span().first(count);
      for (auto p : representatives) {
        for (auto q : representatives) {
          for (auto r : representatives) {
            for (auto s : representatives) {
              query({p, q, r, s});
            }
          }
        }
      }
    } else {
      // Self-pair seeds bound output products, but not every cache term.
      const auto count = whole_ && whole_->compact ? Size() : blocks_.Size();
      for (std::size_t i = 0; i < count; ++i) {
        query((whole_ && whole_->compact ? Quartet(i) : blocks_.Span()[i])
                  .shells);
      }
    }
    if (request.op >= GtoOperator::kBreitLSLS &&
        request.op <= GtoOperator::kBreitSLSL) {
      external_.batch_payload_bytes =
          ArrayMultiply(2 * sizeof(std::complex<double>), output);
    }
    const bool optimize = CintOptimizerSupported(request.op) &&
                          counts[1] != 0 &&
                          request.memory_mode == GtoMemoryMode::kAllowExternal;
    if (optimize) {
      external_.packing_payload_bytes =
          CintOptimizerBytes(resources.Get<int>(1));
      external_.unbounded_internal = true;
    }
    memory_.emplace(CintMemory(counts, cache, output, request.representation,
                               execution_limit));
    ArrayRequire(ArraySizeAdd(memory_->Bytes(),
                              ArraySizeAdd(external_.packing_payload_bytes,
                                           external_.batch_payload_bytes)) <=
                     execution_limit,
                 ArrayErrorCode::kWorkspace);
    if (optimize) {
      cint_packing_ = std::move(packing);
      PrepareCintOptimizer();
    }
  }
#endif
#ifdef AUTOQC_USE_MD
  if (request.backend == GtoBackend::kMd) {
    std::size_t factors = 0;
    for (const auto& input : inputs) {
      factors = ArraySizeAdd(
          factors,
          input.layout.counts.nao[as<std::size_t>(request.representation)]);
    }
    if (GtoPauli(request)) {
      external_.batch_payload_bytes = 0;
    }
    const bool prepared_shells =
        GtoMdState::PreparedCount(request, inputs) != 0;
    for (const auto& input : inputs) {
      for (const auto instance : input.layout.shells) {
        const auto shell =
            input.bases[instance.basis_slot].shells[instance.radial_shell];
        external_.packing_payload_bytes = ArraySizeAdd(
            external_.packing_payload_bytes,
            ArrayMultiply(
                ArrayMultiply(shell.nprim, ArraySizeAdd(shell.nctr, 1)),
                sizeof(double)));
        if (prepared_shells) {
          external_.packing_payload_bytes =
              ArraySizeAdd(external_.packing_payload_bytes,
                           ArrayMultiply(ArrayMultiply(shell.nprim, shell.nctr),
                                         2 * sizeof(double)));
        }
      }
    }
    external_.packing_payload_bytes =
        ArraySizeAdd(external_.packing_payload_bytes,
                     ArrayMultiply(inputs[request.nuclear_slot].centers.size(),
                                   sizeof(mdgint::Nucleus)));
    external_.unbounded_internal = true;
    const auto reserved = ArraySizeAdd(external_.packing_payload_bytes,
                                       external_.batch_payload_bytes);
    ArrayRequire(reserved <= execution_limit, ArrayErrorCode::kWorkspace);
    memory_.emplace(
        MdMemory(*this, inputs, factors, execution_limit - reserved));
    ArrayRequire(ArraySizeAdd(memory_->Bytes(),
                              ArraySizeAdd(external_.packing_payload_bytes,
                                           external_.batch_payload_bytes)) <=
                     execution_limit,
                 ArrayErrorCode::kWorkspace);
  }
#endif
#ifdef AUTOQC_USE_LIBINTX
  if (request.backend == GtoBackend::kLibintx) {
    memory_.emplace(
        GtoLibintxState::Prepare(*this, inputs, execution_limit, external_));
  }
#endif
#ifdef AUTOQC_USE_LIBINT2
  if (request.backend == GtoBackend::kLibint2) {
    memory_.emplace(
        GtoLibint2State::Prepare(*this, inputs, execution_limit, external_));
    ArrayRequire(
        ArraySizeAdd(memory_->Bytes(), external_.packing_payload_bytes) <=
            execution_limit,
        ArrayErrorCode::kWorkspace);
  }
#endif
  (void)execution_limit;
  key_ = key.Finish();
  if (request.schwarz_cutoff != 0) {
    PrepareSchwarz(inputs[0], planner_allocator, execution_limit);
  }
}
inline std::span<const std::size_t> GtoPlan::Shape(std::size_t block) const& {
  ArrayRequire(!whole_, ArrayErrorCode::kLayout);
  ArrayRequire(block < Size(), ArrayErrorCode::kBounds);
  return std::span(blocks_.Span()[block].shape).first(Rank());
}
inline void GtoPlan::RequireInputs(std::span<const MoleView> inputs) const {
  ArrayRequire(inputs.size() == states_.Size(), ArrayErrorCode::kLayout);
  for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
    if (IsFittedCoulomb(request_.op)) {
      const auto* f = inputs[slot].coulomb;
      ArrayRequire(f ? fit_ && f->identity == *fit_ : !fit_,
                   ArrayErrorCode::kLayout);
    }
    ArrayRequire(inputs[slot].state_hash == states_.Span()[slot],
                 ArrayErrorCode::kLayout);
    ArrayRequire(ArraySizeAdd(memory_->Bytes(),
                              ArraySizeAdd(external_.packing_payload_bytes,
                                           external_.batch_payload_bytes)) <=
                     MoleMemoryBytes(inputs[slot].max_memory),
                 ArrayErrorCode::kWorkspace);
  }
}

inline GtoEngine::GtoEngine(const GtoPlan& plan,
                            std::span<const MoleView> inputs,
                            Allocator allocator)
    : GtoEngine(plan, (ValidateGtoInputs(inputs), inputs), allocator,
                ValidatedInputs{}) {}

inline GtoEngine::GtoEngine(const GtoPlan& plan,
                            std::span<const MoleView> inputs,
                            Allocator allocator, ValidatedInputs)
    : plan_(plan),
      backing_(GtoAllocate<std::byte>(allocator, plan.Memory().Bytes())),
      resources_(plan.Memory(), backing_.Span()) {
  plan.RequireInputs(inputs);
  resources_.BeginPhase(0);
  if (plan.fit_) {
    return;
  }
#ifdef AUTOQC_USE_LIBCINT
  if (plan.Request().backend == GtoBackend::kLibcint) {
    PackCint(inputs, plan.Request(), resources_, plan.normalized_.Span());
  }
#endif
#ifdef AUTOQC_USE_MD
  if (plan.Request().backend == GtoBackend::kMd) {
    md_ = std::construct_at(
        reinterpret_cast<GtoMdState*>(resources_.Get<std::byte>(0).data()),
        plan, inputs, resources_.Get<std::byte>(1), resources_.Get<double>(3),
        resources_.Get<std::byte>(2), resources_.Get<std::byte>(4),
        resources_.Get<std::byte>(5).size());
  }
#endif
#ifdef AUTOQC_USE_LIBINTX
  if (plan.Request().backend == GtoBackend::kLibintx) {
    libintx_ = std::construct_at(
        reinterpret_cast<GtoLibintxState*>(resources_.Get<std::byte>(0).data()),
        plan, inputs, resources_.Get<int>(1), resources_.Get<double>(2));
  }
#endif
#ifdef AUTOQC_USE_LIBINT2
  if (plan.Request().backend == GtoBackend::kLibint2) {
    libint2_ = std::construct_at(
        reinterpret_cast<GtoLibint2State*>(resources_.Get<std::byte>(0).data()),
        plan, inputs, resources_.Get<int>(1), resources_.Get<double>(2));
  }
#endif
}
inline GtoEngine::~GtoEngine() {
#ifdef AUTOQC_USE_LIBINT2
  if (libint2_) {
    std::destroy_at(libint2_);
  }
#endif
#ifdef AUTOQC_USE_LIBINTX
  if (libintx_) {
    std::destroy_at(libintx_);
  }
#endif
#ifdef AUTOQC_USE_MD
  if (md_) {
    std::destroy_at(md_);
  }
#endif
}
inline std::size_t GtoEngine::ExternalBindingBytes() const {
  if (!md_ && !libintx_ && !libint2_) {
    return 0;
  }
#ifdef AUTOQC_USE_MD
  if (md_) {
    return md_->ExternalBytes();
  }
#endif
#ifdef AUTOQC_USE_LIBINTX
  if (libintx_) {
    return libintx_->ExternalBytes();
  }
#endif
#ifdef AUTOQC_USE_LIBINT2
  if (libint2_) {
    return libint2_->ExternalBytes();
  }
#endif
  return 0;
}

template <bool kExchangePairs = false, class T>
inline void GtoStoreS8(const T* source, T* output,
                       const std::array<std::size_t, 4>& begin,
                       const std::array<std::size_t, 4>& end, bool same_pair) {
  // The whole plan checked triangle/byte capacities. same_pair describes
  // parent shell pairs, including when begin/end select contraction slices.
  const auto triangle = [](std::size_t i) { return i * (i + 1) / 2; };
  const auto nk = end[2] - begin[2], nl = end[3] - begin[3];
  const auto first_k = std::max(begin[2], begin[3]);
  if (first_k >= end[2]) {
    return;
  }
  const auto step = kExchangePairs ? (end[0] - begin[0]) * (end[1] - begin[1])
                                   : std::size_t{1};
  for (auto i = begin[0]; i < end[0]; ++i) {
    for (auto j = begin[1]; j < std::min(end[1], i + 1); ++j) {
      const auto p = triangle(i) + j, row = triangle(p);
      const auto ij = (i - begin[0]) * (end[1] - begin[1]) + j - begin[1];
      const auto* base = source + (kExchangePairs ? ij : ij * nk * nl);
      for (auto k = first_k; k < end[2]; ++k) {
        const auto* values = base + (k - begin[2]) * nl * step;
        const auto count = std::min(end[3], k + 1) - begin[3];
        const auto q = triangle(k) + begin[3];
        const auto lower = q <= p ? std::min(count, p - q + 1) : 0;
        if constexpr (kExchangePairs) {
          for (std::size_t l = 0; l < lower; ++l) {
            output[row + q + l] = values[l * step];
          }
        } else if (lower != 0) {
          std::copy_n(values, lower, output + row + q);
        }
        // Different parent pairs retain their interleaved q>p elements.
        if (!same_pair) {
          for (auto l = lower; l < count; ++l) {
            output[triangle(q + l) + p] = values[l * step];
          }
        }
      }
    }
  }
}

#if defined(AUTOQC_USE_LIBCINT) || defined(AUTOQC_USE_MD)
template <class T, std::size_t rank, bool column_major,
          bool exchange_pairs = false>
inline void CopyIntegralOutput(std::span<const T> source, NDArray<T> output,
                               const std::array<std::size_t, 4>& dimensions,
                               const std::array<std::size_t, 4>& offsets,
                               std::span<const double> factors, GtoWrite write,
                               std::ptrdiff_t target_offset = 0) {
  const auto shape = dimensions;
  const auto strides = output.strides();
  const auto n2 = rank == 4 ? shape[2] : 1;
  const auto n3 = rank == 4 ? shape[3] : 1;
  const auto s2 = rank == 4 ? strides[2] : 0;
  const auto s3 = rank == 4 ? strides[3] : 0;
  T* target = output.data() + target_offset;
  bool finite = true;
  for (std::size_t i = 0; i < shape[0]; ++i) {
    for (std::size_t j = 0; j < shape[1]; ++j) {
      const auto scale_ij = factors[offsets[0] + i] * factors[offsets[1] + j];
      const auto address_ij = as<std::ptrdiff_t>(i) * strides[0] +
                              as<std::ptrdiff_t>(j) * strides[1];
      for (std::size_t k = 0; k < n2; ++k) {
        const auto scale_ijk =
            scale_ij * (rank == 4 ? factors[offsets[2] + k] : 1.);
        const auto address = address_ij + as<std::ptrdiff_t>(k) * s2;
        auto native = exchange_pairs ? ((k * n3) * shape[0] + i) * shape[1] + j
                      : column_major ? i + shape[0] * (j + shape[1] * k)
                                     : ((i * shape[1] + j) * n2 + k) * n3;
        const auto step = exchange_pairs ? shape[0] * shape[1]
                          : column_major ? shape[0] * shape[1] * n2
                                         : 1;
        for (std::size_t l = 0; l < n3; ++l, native += step) {
          const auto scale =
              scale_ijk * (rank == 4 ? factors[offsets[3] + l] : 1.);
          const auto value = source[native] * scale;
          finite &= std::isfinite(scale) && std::isfinite(std::real(value)) &&
                    std::isfinite(std::imag(value));
          auto& element = target[address + as<std::ptrdiff_t>(l) * s3];
          if (write == GtoWrite::kAssign) {
            element = value;
          } else {
            element += value;
          }
        }
      }
    }
  }
  ArrayRequire(finite, ArrayErrorCode::kNumeric);
}
#endif

template <class T>
inline void GtoEngine::Compute(std::span<const MoleView> current,
                               std::size_t first,
                               std::span<const NDArray<T>> outputs,
                               GtoWrite write) {
  ArrayRequire(first <= plan_.Size() && outputs.size() <= plan_.Size() - first,
               ArrayErrorCode::kBounds);
  if (plan_.whole_) {
    ArrayRequire(outputs.size() <= kBatchLimit, ArrayErrorCode::kBounds);
    if (plan_.whole_->compact) {
      // Only the fully assigned prefix is passed to the kernel.
      std::array<GtoPlan::Block, kBatchLimit> blocks;
      for (std::size_t i = 0; i < outputs.size(); ++i) {
        blocks[i] = plan_.Quartet(first + i);
      }
      ComputeBlocks(current, first, outputs, write,
                    std::span(blocks).first(outputs.size()));
      return;
    }
  }
  ComputeBlocks(current, first, outputs, write,
                plan_.blocks_.Span().subspan(first, outputs.size()));
}

template <class T>
inline void GtoEngine::ComputeTasksInto(std::span<const MoleView> current,
                                        std::span<const GtoTask> tasks,
                                        std::span<const NDArray<T>> outputs,
                                        GtoWrite write) {
  static_assert(std::is_same_v<T, double> ||
                std::is_same_v<T, std::complex<double>>);
  ArrayRequire(plan_.whole_.has_value() && plan_.whole_->compact &&
                   plan_.Rank() == 4 && current.size() == 1 &&
                   (plan_.Request().backend == GtoBackend::kLibcint ||
                    plan_.Request().backend == GtoBackend::kMd),
               ArrayErrorCode::kBackend);
  ArrayRequire(tasks.size() <= kBatchLimit && tasks.size() == outputs.size(),
               ArrayErrorCode::kBounds);
  plan_.RequireInputs(current);
  const auto offsets =
      current[0].layout.ao_loc[as<std::size_t>(plan_.Request().representation)];
  // Only the fully assigned prefix is passed to the kernel.
  std::array<GtoPlan::Block, kBatchLimit> blocks;
  for (std::size_t t = 0; t < tasks.size(); ++t) {
    for (std::size_t axis = 0; axis < 4; ++axis) {
      const auto shell = tasks[t].axes[axis];
      ArrayRequire(
          shell.slot == 0 && shell.shell < current[0].layout.shells.size(),
          ArrayErrorCode::kBounds);
      blocks[t].shells[axis] = GtoInteger(shell.shell);
      blocks[t].shape[axis] = offsets[shell.shell + 1] - offsets[shell.shell];
      blocks[t].factors[axis] = offsets[shell.shell];
    }
    ArrayCheckScratch(tasks, outputs[t]);
  }
#ifdef AUTOQC_USE_LIBCINT
  if (!plan_.fit_ && plan_.Request().backend == GtoBackend::kLibcint) {
    auto* function = CintFunction(plan_.Request());
    const auto atoms = resources_.Get<int>(0), shells = resources_.Get<int>(1);
    const auto env = resources_.Get<double>(2);
    const auto cache = resources_.Get<double>(4);
    // Canonical-plan cache bounds need not cover every reordered backend call.
    // Query the complete batch before writing; never grow the prepared binding.
    for (std::size_t t = 0; t < tasks.size(); ++t) {
      auto indices = blocks[t].shells;
      if (plan_.Request().op == GtoOperator::kCoulomb &&
          plan_.Request().representation != AoRepresentation::kSpinor) {
        std::ranges::reverse(indices);
      }
      const auto required = function(
          nullptr, nullptr, indices.data(), atoms.data(),
          GtoInteger(atoms.size() / ATM_SLOTS), shells.data(),
          GtoInteger(shells.size() / BAS_SLOTS), env.data(), nullptr, nullptr);
      ArrayRequire(required > 0 && as<std::size_t>(required) <= cache.size(),
                   ArrayErrorCode::kWorkspace);
    }
  }
#endif
  ComputeBlocks<T, false, true>(current, 0, outputs, write,
                                std::span(blocks).first(tasks.size()));
}

template <class T, bool kDirectS8, bool kExplicitTasks>
inline void GtoEngine::ComputeBlocks(std::span<const MoleView> current,
                                     std::size_t first,
                                     std::span<const NDArray<T>> outputs,
                                     GtoWrite write,
                                     std::span<const GtoPlan::Block> blocks,
                                     std::size_t bra_count,
                                     const S8Output* packed) {
  ArrayRequire(kDirectS8 ? outputs.empty() : blocks.size() == outputs.size(),
               ArrayErrorCode::kShape);
  ArrayRequire(
      bra_count == 0 ||
          (bra_count <= blocks.size() && blocks.size() % bra_count == 0 &&
           plan_.Request().backend == GtoBackend::kMd &&
           plan_.Request().op == GtoOperator::kCoulomb &&
           plan_.Request().precision == GtoPrecision::kBinary64 &&
           plan_.Request().representation == AoRepresentation::kSpherical),
      ArrayErrorCode::kLayout);
  plan_.RequireInputs(current);
  ArrayRequire((plan_.Request().representation == AoRepresentation::kSpinor) ==
                       std::is_same_v<T, std::complex<double>> &&
                   write <= GtoWrite::kAccumulate,
               ArrayErrorCode::kLayout);
  if constexpr (kExplicitTasks) {
    static_assert(!kDirectS8);
    ArrayRequire(blocks.size() <= kBatchLimit, ArrayErrorCode::kBounds);
  } else {
    ArrayRequire(first <= plan_.Size() && blocks.size() <= plan_.Size() - first,
                 ArrayErrorCode::kBounds);
  }
  static_assert(!kDirectS8 || std::is_same_v<T, double>);
  if constexpr (kDirectS8) {
    const auto& request = plan_.Request();
    ArrayRequire(packed != nullptr && plan_.whole_.has_value() &&
                     plan_.whole_->symmetry == GtoSymmetry::kS8 &&
                     request.backend == GtoBackend::kMd &&
                     request.op == GtoOperator::kCoulomb &&
                     request.representation == AoRepresentation::kSpherical &&
                     request.precision == GtoPrecision::kBinary64 &&
                     write == GtoWrite::kAssign && current.size() == 1 &&
                     packed->values.size() == plan_.whole_->shape[0],
                 ArrayErrorCode::kLayout);
    const auto expected_offsets =
        current[0].layout.ao_loc[as<std::size_t>(AoRepresentation::kSpherical)];
    ArrayRequire(!packed->ao_offsets.empty() &&
                     packed->ao_offsets.data() == expected_offsets.data() &&
                     packed->ao_offsets.size() == expected_offsets.size(),
                 ArrayErrorCode::kLayout);
    // GtoPlan validated the real target before worker admission. These blocks
    // must match its bound AO ranges; no intermediate output views are used.
    for (const auto& block : blocks) {
      for (std::size_t axis = 0; axis < 4; ++axis) {
        const auto shell = as<std::size_t>(block.shells[axis]);
        ArrayRequire(shell < packed->ao_offsets.size() - 1 &&
                         block.shape[axis] == packed->ao_offsets[shell + 1] -
                                                  packed->ao_offsets[shell],
                     ArrayErrorCode::kShape);
      }
    }
  }
  // Validate the complete batch before writing any output.
  const auto validate_shape = [&](std::size_t i) {
    const auto& output = outputs[i];
    const std::size_t leading = plan_.Request().components > 1 ? 1 : 0;
    ArrayRequire(
        output.Rank() == plan_.Rank() + leading &&
            (!leading || output.shape()[0] == plan_.Request().components) &&
            std::equal(output.shape().begin() + leading, output.shape().end(),
                       blocks[i].shape.begin()),
        ArrayErrorCode::kShape);
    // The first immutable layout is checked before sharing its proof.
    const bool shared_layout =
        i != 0 && output.shape().data() == outputs[0].shape().data() &&
        output.strides().data() == outputs[0].strides().data();
    ArrayRequire(shared_layout || output.IsNonOverlapping(),
                 ArrayErrorCode::kAliasing);
  };
  bool ordered_outputs = false, separate_metadata = false;
  if (outputs.size() > 1) {
    using Range = std::array<const std::byte*, 2>;
    Range data{}, shapes{}, strides{};
    const std::less<> less;
    const auto extend = [&](Range& range, const void* pointer,
                            std::size_t bytes) {
      if (bytes == 0) {
        return;
      }
      const auto* begin = static_cast<const std::byte*>(pointer);
      const auto* end = begin + bytes;
      if (range[0] == nullptr || less(begin, range[0])) {
        range[0] = begin;
      }
      if (range[1] == nullptr || less(range[1], end)) {
        range[1] = end;
      }
    };
    const auto disjoint = [&](const Range& a, const Range& b) {
      return a[0] == nullptr || b[0] == nullptr || !less(a[0], b[1]) ||
             !less(b[0], a[1]);
    };
    ordered_outputs = true;
    const std::byte* previous_end = nullptr;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      validate_shape(i);
      const auto& output = outputs[i];
      const auto* begin =
          reinterpret_cast<const std::byte*>(output.StorageBegin());
      const auto bytes = ArrayMultiply(output.MaxStorageSpan(), sizeof(T));
      if (previous_end != nullptr && less(begin, previous_end)) {
        ordered_outputs = false;
      }
      previous_end = begin + bytes;
      extend(data, begin, bytes);
      extend(shapes, output.shape().data(), output.shape().size_bytes());
      extend(strides, output.strides().data(), output.strides().size_bytes());
    }
    // Separated envelopes and ordered disjoint data prove the common batch
    // case in linear time; unusual layouts retain the pairwise checks below.
    separate_metadata = disjoint(data, shapes) && disjoint(data, strides);
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (outputs.size() <= 1) {
      validate_shape(i);
    }
    const auto& output = outputs[i];
    const auto bytes = ArrayMultiply(output.MaxStorageSpan(), sizeof(T));
    ArrayRequire(
        !ArrayRangesOverlap(output.StorageBegin(), bytes, backing_.Data(),
                            backing_.Bytes()) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes,
                                plan_.blocks_.Data(), plan_.blocks_.Bytes()) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes,
                                plan_.states_.Data(), plan_.states_.Bytes()) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes,
                                plan_.normalized_.Data(),
                                plan_.normalized_.Bytes()) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes, &plan_,
                                sizeof(plan_)) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes, this,
                                sizeof(*this)) &&
            !ArrayRangesOverlap(output.StorageBegin(), bytes, outputs.data(),
                                outputs.size_bytes()),
        ArrayErrorCode::kAliasing);
    const auto disjoint = [&](auto region) {
      ArrayRequire(!ArrayRangesOverlap(output.StorageBegin(), bytes,
                                       region.data(), region.size_bytes()),
                   ArrayErrorCode::kAliasing);
    };
    disjoint(blocks);
    disjoint(plan_.schwarz_.Span());
    disjoint(current);
    for (const auto& input : current) {
      if (input.coulomb) {
        input.coulomb->CheckDisjoint(disjoint);
      }
      disjoint(input.assignments);
      disjoint(input.centers);
      disjoint(input.bases);
      disjoint(input.layout.shells);
      disjoint(input.layout.atom_shell_offsets);
      disjoint(input.layout.center_basis_values);
      for (const auto offsets : input.layout.ao_loc) {
        disjoint(offsets);
      }
      for (const auto& basis : input.bases) {
        disjoint(basis.shells);
        disjoint(basis.exponents);
        disjoint(basis.coefficients);
      }
    }
    if (!separate_metadata) {
      for (const auto& other : outputs) {
        disjoint(other.shape());
        disjoint(other.strides());
      }
    }
    if (!ordered_outputs) {
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(!output.Overlaps(outputs[j]), ArrayErrorCode::kAliasing);
      }
    }
  }
  if (plan_.fit_) {
    // Shell consumers request arbitrary strided blocks. Two fixed first
    // indices leave contiguous pair rows for the bilinear BLAS product.
    const auto [left, right] =
        CoulombPairFactors<T>(*current.front().coulomb, plan_.Request().op);
    const auto n = left.shape()[1], stride = ArrayMultiply(n, n);
    auto data = resources_.Get<T>(0);
    const BlasThreadScope threads(1);
    for (std::size_t t = 0; t < blocks.size(); ++t) {
      if (!plan_.Keep(blocks[t])) {
        if (write == GtoWrite::kAssign) {
          FillInto(outputs[t], T{});
        }
        continue;
      }
      const auto& shape = blocks[t].shape;
      const auto& begin = blocks[t].factors;
      const auto [a, b, c, d] = shape;
      const NDArray<T, 4> block(data.first(ArrayProduct(shape)), shape);
      for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t k = 0; k < c; ++k) {
          ArrayRequire(
              BlasGemm(BlasOperation::kTranspose, BlasOperation::kNone, b, d,
                       left.shape()[0], T{1},
                       left.data() + (begin[0] + i) * n + begin[1], stride,
                       right.data() + (begin[2] + k) * n + begin[3], stride,
                       T{}, block.data() + (i * b * c + k) * d, c * d),
              ArrayErrorCode::kBackend);
        }
      }
      CopyInto(block, outputs[t], T{1},
               write == GtoWrite::kAssign ? T{} : T{1});
    }
    return;
  }
#ifdef AUTOQC_USE_LIBINTX
  if (plan_.Request().backend == GtoBackend::kLibintx) {
    if constexpr (std::is_same_v<T, double>) {
      libintx_->Compute(plan_, first, outputs, resources_.Get<double>(5),
                        write);
    } else {
      libintx_->ComputeSpinor(plan_, first, outputs, resources_, write);
    }
    return;
  }
#endif
#ifdef AUTOQC_USE_LIBINT2
  if (plan_.Request().backend == GtoBackend::kLibint2) {
    libint2_->Compute(plan_, first, outputs, resources_, write);
    return;
  }
#endif
#ifdef AUTOQC_USE_MD
  if (plan_.Request().backend == GtoBackend::kMd) {
    const BlasThreadScope threads(1);
    const auto& request = plan_.Request();
    const mdgint::Accuracy accuracy{request.precision == GtoPrecision::kBinary64
                                        ? mdgint::Arithmetic::FP64
                                        : mdgint::Arithmetic::Extended,
                                    request.boys_tolerance};
    const auto representation =
        request.representation == AoRepresentation::kCartesian
            ? mdgint::Representation::Cartesian
            : mdgint::Representation::Spherical;
    const auto factors = resources_.Get<double>(3);
    for (std::size_t t = 0; t < blocks.size();) {
      if (!plan_.Keep(blocks[t])) {
        if constexpr (!kDirectS8) {
          if (write == GtoWrite::kAssign) {
            FillInto(outputs[t], T{});
          }
        }
        ++t;
        continue;
      }
      if constexpr (std::is_same_v<T, double> && !kDirectS8) {
        if (GtoPauli(request)) {
          if (md_->CanBatch(12) && md_->PauliPacket(blocks[t])) {
            std::size_t count = 1;
            while (t + count < blocks.size() && md_->CanBatch(count + 1) &&
                   plan_.Keep(blocks[t + count]) &&
                   md_->PauliPacket(blocks[t + count])) {
              ++count;
            }
            if (count >= 12) {
              auto storage = resources_.Get<std::byte>(5);
              const auto metadata =
                  ArraySizeAdd(
                      ArrayMultiply(count, sizeof(mdgint::PreparedPauli)), 63) &
                  ~std::size_t{63};
              if (metadata <= storage.size()) {
                auto* prepared =
                    reinterpret_cast<mdgint::PreparedPauli*>(storage.data());
                static_assert(
                    std::is_trivially_destructible_v<mdgint::PreparedPauli>);
                for (std::size_t j = 0; j < count; ++j) {
                  const auto a = md_->Axis(blocks, t + j, 1, 0),
                             b = md_->Axis(blocks, t + j, 1, 1),
                             c = md_->Axis(blocks, t + j, 1, 2),
                             d = md_->Axis(blocks, t + j, 1, 3);
                  std::construct_at(
                      prepared + j,
                      mdgint::PreparePauli(GtoMdOperator(request.op), a[0],
                                           b[0], c[0], d[0], accuracy));
                }
                const std::span<const mdgint::PreparedPauli> tasks(prepared,
                                                                   count);
                const auto need = mdgint::QueryPauliBatch(tasks);
                const auto raw_offset =
                    ArraySizeAdd(metadata, need.workspace_bytes);
                if (ArraySizeAdd(raw_offset, ArrayMultiply(need.output_size,
                                                           sizeof(double))) <=
                    storage.size()) {
                  const auto raw = std::span(
                      reinterpret_cast<double*>(storage.data() + raw_offset),
                      need.output_size);
                  mdgint::ComputePauliBatchInto(
                      tasks, raw,
                      storage.subspan(metadata, need.workspace_bytes));
                  std::destroy_n(prepared, count);
                  for (std::size_t j = 0; j < count; ++j) {
                    const auto& output = outputs[t + j];
                    for (std::size_t component = 0;
                         component < request.components; ++component) {
                      const auto origin = ArrayAdd(
                          as<std::ptrdiff_t>(output.Origin()),
                          ArrayStrideProduct(output.strides()[0],
                                             as<std::ptrdiff_t>(component)));
                      const NDArray<double> selected(
                          output.Storage(), output.shape().subspan(1),
                          output.strides().subspan(1), as<std::size_t>(origin));
                      CopyIntegralOutput<double, 4, false>(
                          std::span<const double>(raw).subspan(
                              j * request.components + component, 1),
                          selected, blocks[t + j].shape, blocks[t + j].factors,
                          factors, write);
                    }
                  }
                  t += count;
                  continue;
                }
                std::destroy_n(prepared, count);
              }
            }
          }
          const auto a = md_->Axis(blocks, t, 1, 0),
                     b = md_->Axis(blocks, t, 1, 1),
                     c = md_->Axis(blocks, t, 1, 2),
                     d = md_->Axis(blocks, t, 1, 3);
          const auto& prepared = md_->PreparePauli(
              GtoMdOperator(request.op), a[0], b[0], c[0], d[0], accuracy);
          auto storage = resources_.Get<std::byte>(5);
          const auto size =
              ArrayMultiply(prepared.OutputSize(), sizeof(double));
          ArrayRequire(
              ArraySizeAdd(prepared.WorkspaceBytes(), size) <= storage.size(),
              ArrayErrorCode::kWorkspace);
          const auto raw =
              std::span(reinterpret_cast<double*>(storage.data() +
                                                  prepared.WorkspaceBytes()),
                        prepared.OutputSize());
          prepared.ComputeInto(raw, storage.first(prepared.WorkspaceBytes()));
          const auto& output = outputs[t];
          const auto count = ArrayProduct(blocks[t].shape);
          for (std::size_t component = 0; component < request.components;
               ++component) {
            const auto origin =
                ArrayAdd(as<std::ptrdiff_t>(output.Origin()),
                         ArrayStrideProduct(output.strides()[0],
                                            as<std::ptrdiff_t>(component)));
            const NDArray<double> selected(
                output.Storage(), output.shape().subspan(1),
                output.strides().subspan(1), as<std::size_t>(origin));
            CopyIntegralOutput<double, 4, false>(
                std::span<const double>(raw).subspan(component * count, count),
                selected, blocks[t].shape, blocks[t].factors, factors, write);
          }
          ++t;
          continue;
        }
      }
      const auto index = t;
      const auto run = [&](bool fixed_bra) {
        std::size_t count = 1;
        while (t + count < blocks.size()) {
          if (!plan_.Keep(blocks[t + count])) {
            break;
          }
          bool compatible = true;
          for (std::size_t axis = 0; axis < 4; ++axis) {
            const auto a = md_->Axis(blocks, index, 1, axis);
            const auto b = md_->Axis(blocks, index + count, 1, axis);
            if ((axis < 2) == fixed_bra) {
              compatible &= blocks[index].shells[axis] ==
                            blocks[index + count].shells[axis];
            } else {
              compatible &= a[0].angular == b[0].angular &&
                            a[0].contractions == b[0].contractions &&
                            md_->CanBatch(count + 1);
            }
          }
          if (!compatible) {
            break;
          }
          ++count;
        }
        return count;
      };
      const auto bra_run =
          bra_count == 0 && request.op == GtoOperator::kCoulomb ? run(true) : 1;
      const auto ket_run = bra_count == 0 && request.op == GtoOperator::kCoulomb
                               ? run(false)
                               : 1;
      const bool fixed_bra =
          bra_count == 0 ? bra_run > ket_run : bra_count == 1;
      const auto count =
          bra_count == 0 ? std::max(bra_run, ket_run) : blocks.size();
      mdgint::ShellBatchView batch{};
      for (std::size_t axis = 0; axis < plan_.Rank(); ++axis) {
        batch[axis] =
            bra_count == 0
                ? md_->Axis(
                      blocks, index,
                      plan_.Rank() == 2 || (axis < 2) == fixed_bra ? 1 : count,
                      axis)
                : md_->Axis(blocks, index,
                            axis < 2 ? bra_count : count / bra_count, axis,
                            axis < 2 ? 1 : bra_count);
      }
#ifdef AUTOQC_MD_RUNTIME
      const bool vector_pairs = mdgint::SimdWidth() != 0;
#elif defined(AUTOQC_MD_AVX2) || defined(AUTOQC_MD_AVX512)
      constexpr bool vector_pairs = true;
#else
      constexpr bool vector_pairs = false;
#endif
      // General contractions also supply independent pair lanes. Compare the
      // expanded counts before choosing which pair occupies the SIMD bra.
      const auto bra_pairs = batch[0].size(), ket_pairs = batch[2].size();
      const auto expanded_pairs = [&](std::size_t axis) {
        return ArrayMultiply(
            batch[axis].size(),
            ArrayMultiply(as<std::size_t>(batch[axis][0].contractions),
                          as<std::size_t>(batch[axis + 1][0].contractions)));
      };
      const bool exchange_pairs = vector_pairs && std::is_same_v<T, double> &&
                                  request.op == GtoOperator::kCoulomb &&
                                  expanded_pairs(0) < expanded_pairs(2);
      if (exchange_pairs) {
        std::swap(batch[0], batch[2]);
        std::swap(batch[1], batch[3]);
      }
      std::array<std::size_t, 4> contractions{};
      for (std::size_t axis = 0; axis < plan_.Rank(); ++axis) {
        contractions[axis] = as<std::size_t>(batch[axis][0].contractions);
      }
      const bool prepared = md_->PrepareBatch(batch, vector_pairs, kDirectS8);
      // The library owns these returned values and all of its hidden scratch;
      // this path is available only with explicit kAllowExternal admission.
      const auto op = GtoMdOperator(request.op);
      const auto values = [&] {
        if constexpr (std::is_same_v<T, std::complex<double>>) {
          if (request.op == GtoOperator::kCoulomb) {
            return mdgint::ComputeSpinorBatch(op, batch, accuracy);
          }
          if (plan_.Rank() == 4) {
            return mdgint::ComputeSpinor(op, batch[0][0], batch[1][0],
                                         batch[2][0], batch[3][0], accuracy);
          }
          return mdgint::ComputeSpinor(op, batch[0][0], batch[1][0],
                                       md_->Nuclei(), accuracy);
        } else {
          if (plan_.Rank() == 4) {
            return representation == mdgint::Representation::Cartesian
                       ? mdgint::ComputeCartBatch(op, batch, accuracy)
                       : mdgint::ComputeSphBatch(op, batch, accuracy);
          }
          return representation == mdgint::Representation::Cartesian
                     ? mdgint::ComputeCart(op, batch[0][0], batch[1][0],
                                           md_->Nuclei(), accuracy)
                     : mdgint::ComputeSph(op, batch[0][0], batch[1][0],
                                          md_->Nuclei(), accuracy);
        }
      }();
      const auto elements =
          kDirectS8 ? ArrayProduct(blocks[t].shape) : outputs[t].Size();
      ArrayRequire(values.size() == ArrayMultiply(count, elements),
                   ArrayErrorCode::kBackend);
      if constexpr (kDirectS8) {
        bool finite = true;
        for (const auto value : values) {
          finite &= std::isfinite(value);
        }
        ArrayRequire(finite, ArrayErrorCode::kNumeric);
      }
      for (std::size_t i = 0; i < count; ++i) {
        const auto& block = blocks[index + i];
        const auto store_s8 = [&]<bool kExchange>(
                                  std::span<const double> value,
                                  const std::array<std::size_t, 4>& dimensions,
                                  const std::array<std::size_t, 4>& indices) {
          std::array<std::size_t, 4> begin{}, end{};
          for (std::size_t axis = 0; axis < 4; ++axis) {
            begin[axis] =
                packed->ao_offsets[as<std::size_t>(block.shells[axis])] +
                indices[axis] * dimensions[axis];
            end[axis] = begin[axis] + dimensions[axis];
          }
          GtoStoreS8<kExchange>(value.data(), packed->values.data(), begin, end,
                                block.shells[0] == block.shells[2] &&
                                    block.shells[1] == block.shells[3]);
        };
        const auto source =
            exchange_pairs ? (i % bra_pairs) * ket_pairs + i / bra_pairs : i;
        if (prepared) {
          const std::array<std::size_t, 4> ctr =
              exchange_pairs ? std::array{contractions[2], contractions[3],
                                          contractions[0], contractions[1]}
                             : contractions;
          auto angular = block.shape;
          for (std::size_t axis = 0; axis < 4; ++axis) {
            angular[axis] /= ctr[axis];
          }
          const auto angular_elements = ArrayProduct(angular);
          for (std::size_t c = 0; c < ArrayProduct(ctr); ++c) {
            std::array<std::size_t, 4> indices{};
            auto remainder = c;
            for (std::size_t axis = 4; axis-- > 0;) {
              indices[axis] = remainder % ctr[axis];
              remainder /= ctr[axis];
            }
            auto physical = indices;
            if (exchange_pairs) {
              std::swap(physical[0], physical[2]);
              std::swap(physical[1], physical[3]);
            }
            const auto p = (exchange_pairs ? i / bra_pairs : i % bra_pairs) *
                               contractions[0] * contractions[1] +
                           physical[0] * contractions[1] + physical[1];
            const auto q = (exchange_pairs ? i % bra_pairs : i / bra_pairs) *
                               contractions[2] * contractions[3] +
                           physical[2] * contractions[3] + physical[3];
            const auto value = std::span(values).subspan(
                (q * batch[0].size() + md_->BraPosition(p)) * angular_elements,
                angular_elements);
            if constexpr (kDirectS8) {
              if (exchange_pairs) {
                store_s8.template operator()<true>(value, angular, indices);
              } else {
                store_s8.template operator()<false>(value, angular, indices);
              }
              continue;
            }
            const auto& output = outputs[t + i];
            auto factor_offsets = block.factors;
            std::ptrdiff_t target_offset = 0;
            // Batch preflight validated the full view; contraction ranges are
            // bounded by its shell shape and retain the original strides.
            for (std::size_t axis = 0; axis < 4; ++axis) {
              const auto start = indices[axis] * angular[axis];
              target_offset = ArrayAdd(
                  target_offset, ArrayStrideProduct(as<std::ptrdiff_t>(start),
                                                    output.strides()[axis]));
              factor_offsets[axis] += start;
            }
            if (exchange_pairs) {
              CopyIntegralOutput<T, 4, false, true>(value, output, angular,
                                                    factor_offsets, factors,
                                                    write, target_offset);
            } else {
              CopyIntegralOutput<T, 4, false>(value, output, angular,
                                              factor_offsets, factors, write,
                                              target_offset);
            }
          }
          continue;
        }
        const auto value =
            std::span(values).subspan(source * elements, elements);
        if constexpr (kDirectS8) {
          if (exchange_pairs) {
            store_s8.template operator()<true>(value, block.shape, {});
          } else {
            store_s8.template operator()<false>(value, block.shape, {});
          }
          continue;
        }
        if (plan_.Rank() == 2) {
          CopyIntegralOutput<T, 2, false>(value, outputs[t + i], block.shape,
                                          block.factors, factors, write);
        } else if (exchange_pairs) {
          CopyIntegralOutput<T, 4, false, true>(value, outputs[t + i],
                                                block.shape, block.factors,
                                                factors, write);
        } else {
          CopyIntegralOutput<T, 4, false>(value, outputs[t + i], block.shape,
                                          block.factors, factors, write);
        }
      }
      t += count;
    }
    return;
  }
#endif

#ifdef AUTOQC_USE_LIBCINT
  auto* function = CintFunction(plan_.Request());
  const auto atoms = resources_.Get<int>(0), shells = resources_.Get<int>(1);
  const auto env = resources_.Get<double>(2),
             factors = resources_.Get<double>(3);
  const auto cache = resources_.Get<double>(4);
  const auto raw = resources_.Get<T>(5);
  for (std::size_t t = 0; t < outputs.size(); ++t) {
    const auto& block = blocks[t];
    auto indices = block.shells;
    const bool row_major = std::is_same_v<T, double> &&
                           plan_.Request().op == GtoOperator::kCoulomb;
    if (row_major) {
      // Real Coulomb reversal gives row-major output without a transpose.
      std::ranges::reverse(indices);
    }
    const auto present = function(
        reinterpret_cast<double*>(raw.data()), nullptr, indices.data(),
        atoms.data(), GtoInteger(atoms.size() / ATM_SLOTS), shells.data(),
        GtoInteger(shells.size() / BAS_SLOTS), env.data(),
        static_cast<CINTOpt*>(plan_.cint_optimizer_.get()), cache.data());
    ArrayRequire(present >= 0, ArrayErrorCode::kBackend);
    const auto& output = outputs[t];
    if (!present) {
      if (write == GtoWrite::kAssign) {
        FillInto(output, T{});
      }
    } else if (plan_.Rank() == 2) {
      CopyIntegralOutput<T, 2, true>(raw, output, block.shape, block.factors,
                                     factors, write);
    } else if (row_major) {
      CopyIntegralOutput<T, 4, false>(raw, output, block.shape, block.factors,
                                      factors, write);
    } else if (plan_.Request().components == 1) {
      CopyIntegralOutput<T, 4, true>(raw, output, block.shape, block.factors,
                                     factors, write);
    } else {
      const auto count = ArrayProduct(block.shape);
      for (std::size_t component = 0; component < plan_.Request().components;
           ++component) {
        const auto origin =
            ArrayAdd(as<std::ptrdiff_t>(output.Origin()),
                     ArrayStrideProduct(output.strides()[0],
                                        as<std::ptrdiff_t>(component)));
        const NDArray<T> selected(output.Storage(), output.shape().subspan(1),
                                  output.strides().subspan(1),
                                  as<std::size_t>(origin));
        CopyIntegralOutput<T, 4, true>(raw.subspan(component * count, count),
                                       selected, block.shape, block.factors,
                                       factors, write);
      }
    }
  }
#endif
}
inline void GtoEngine::ComputeBatch(std::span<const MoleView> current,
                                    std::size_t first,
                                    std::span<const NDArray<double>> outputs,
                                    GtoWrite write) {
  Compute(current, first, outputs, write);
}
inline void GtoEngine::ComputeBatch(
    std::span<const MoleView> current, std::size_t first,
    std::span<const NDArray<std::complex<double>>> outputs, GtoWrite write) {
  Compute(current, first, outputs, write);
}

constexpr std::size_t GtoPair(std::size_t i, std::size_t j) {
  return PairIndex(std::max(i, j), std::min(i, j), PairKind::kSymmetric);
}
inline void GtoPlan::PrepareSchwarz(MoleView molecule, Allocator allocator,
                                    std::size_t execution_limit) {
  const auto shells = molecule.layout.shells.size();
  const auto pairs = PairCount(shells, PairKind::kSymmetric);
  schwarz_ = GtoAllocate<double>(allocator, pairs);
  if (pairs == 0) {
    return;
  }
  auto tasks = GtoAllocate<GtoTask>(allocator, pairs);
  for (std::size_t i = 0; i < shells; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      tasks.Span()[GtoPair(i, j)] = GtoTask{
          {GtoShell{0, i}, GtoShell{0, j}, GtoShell{0, i}, GtoShell{0, j}}};
    }
  }
  auto request = request_;
  request.schwarz_cutoff = 0;
  request.precision = GtoPrecision::kExtended;
  request.boys_tolerance = std::min(request.boys_tolerance, 1e-18);
  const std::array inputs{molecule};
  const GtoPlan extended(request, inputs, tasks.Span(), allocator,
                         execution_limit);
  request.precision = GtoPrecision::kBinary64;
  request.boys_tolerance = 1e-14;
  const GtoPlan binary(request, inputs, tasks.Span(), allocator,
                       execution_limit);
  GtoEngine extended_engine(extended, inputs, allocator),
      binary_engine(binary, inputs, allocator);
  std::size_t elements = 0;
  for (std::size_t p = 0; p < pairs; ++p) {
    elements = std::max(elements, ArrayProduct(extended.Shape(p)));
  }
  auto high = GtoAllocate<double>(allocator, elements);
  auto low = GtoAllocate<double>(allocator, elements);
  for (std::size_t p = 0; p < pairs; ++p) {
    const auto shape = extended.Shape(p);
    std::array<std::ptrdiff_t, 4> strides{};
    ContiguousStrides(shape, strides, ArrayOrder::kRowMajor);
    const std::array high_output{NDArray<double>(high.Span(), shape, strides)},
        low_output{NDArray<double>(low.Span(), shape, strides)};
    extended_engine.ComputeBatch(inputs, p, high_output);
    binary_engine.ComputeBatch(inputs, p, low_output);
    const auto n = ArrayMultiply(shape[0], shape[1]);
    double maximum = 0, disagreement = 0;
    bool positive = true;
    for (std::size_t i = 0; i < n; ++i) {
      const auto a = high.Span()[i * n + i];
      const auto b = low.Span()[i * n + i];
      maximum = std::max({maximum, std::abs(a), std::abs(b)});
      disagreement = std::max(disagreement, std::abs(a - b));
      positive &= a >= 0 && b >= 0;
    }
    // Compare independently evaluated Extended/FP64 diagonals, then round the
    // self norm upward. Negative diagonals retain the pair rather than screen.
    // The floor also avoids underestimating a self norm lost to underflow.
    const auto padded = maximum + 32 * disagreement +
                        64 * std::numeric_limits<double>::epsilon() * maximum;
    schwarz_.Span()[p] =
        positive
            ? std::nextafter(std::sqrt(std::max(
                                 padded, std::numeric_limits<double>::min())),
                             std::numeric_limits<double>::infinity())
            : std::numeric_limits<double>::infinity();
  }
}
inline bool GtoPlan::Keep(const Block& block) const {
  if (schwarz_.Size() == 0) {
    return true;
  }
  const auto bra = GtoPair(as<std::size_t>(block.shells[0]),
                           as<std::size_t>(block.shells[1]));
  const auto ket = GtoPair(as<std::size_t>(block.shells[2]),
                           as<std::size_t>(block.shells[3]));
  // Round the quotient down; avoid overflow/underflow in a double product.
  return schwarz_.Span()[bra] >
         std::nextafter(request_.schwarz_cutoff / schwarz_.Span()[ket], 0.);
}
inline GtoPlan::GtoPlan(GtoRequest request, MoleView molecule,
                        GtoSymmetry symmetry, Allocator allocator,
                        std::size_t execution_limit)
    : request_(request) {
  ArrayRequire(molecule.layout.shells.size() == molecule.layout.counts.shells,
               ArrayErrorCode::kLayout);
  const auto whole = Describe(request, molecule.layout.counts, symmetry);
  const std::array inputs{molecule};
  const auto capability = QueryGto(request, inputs);
  ArrayRequire(capability.support == GtoSupport::kNative ||
                   capability.support == GtoSupport::kAdapted,
               ArrayErrorCode::kBackend);
  const auto shells = molecule.layout.shells.size();
  auto tasks = GtoAllocate<GtoTask>(allocator, whole.stored_blocks);
  std::size_t t = 0;
  const auto two = GtoRank(request.op) == 2;
  for (auto i = 0UZ; i < shells; ++i) {
    for (auto j = 0UZ; j < (whole.symmetric ? i + 1 : shells); ++j) {
      if (whole.compact) {
        tasks.Span()[t++] = GtoTask{
            {GtoShell{0, i}, GtoShell{0, j}, GtoShell{0, i}, GtoShell{0, j}}};
        continue;
      }
      // For s8, (k,l) <= (i,j) lexicographically in the lower triangle.
      const auto rows = two ? 1 : whole.symmetric ? i + 1 : shells;
      for (auto k = 0UZ; k < rows; ++k) {
        const auto cols = two               ? 1
                          : whole.symmetric ? (k == i ? j : k) + 1
                                            : shells;
        for (auto l = 0UZ; l < cols; ++l) {
          tasks.Span()[t++] = GtoTask{
              {GtoShell{0, i}, GtoShell{0, j}, GtoShell{0, k}, GtoShell{0, l}}};
        }
      }
    }
  }
  ArrayRequire(t == tasks.Size(), ArrayErrorCode::kLayout);
  if (whole.compact) {
    whole_ = whole;
  }
  Prepare(inputs, tasks.Span(), allocator, execution_limit);
  if (!fit_ && whole.compact && request.backend == GtoBackend::kMd &&
      whole.symmetric) {
    const auto pairs = whole.stored_blocks;
    for (const auto& block : blocks_.Span()) {
      external_.batch_payload_bytes =
          std::max(external_.batch_payload_bytes,
                   ArrayMultiply(ArrayMultiply(std::min(64UZ, whole.count),
                                               ArrayProduct(block.shape)),
                                 sizeof(double)));
    }
    ArrayRequire(ArraySizeAdd(memory_->Bytes(),
                              ArraySizeAdd(external_.packing_payload_bytes,
                                           external_.batch_payload_bytes)) <=
                     execution_limit,
                 ArrayErrorCode::kWorkspace);
    if (request.precision == GtoPrecision::kBinary64 &&
        request.representation == AoRepresentation::kSpherical && pairs != 0) {
      pair_order_ = GtoAllocate<std::size_t>(allocator, pairs);
      for (std::size_t p = 0; p < pairs; ++p) {
        pair_order_.Span()[p] = p;
      }
      const auto shape_key = [&](std::size_t p) {
        std::array<std::size_t, 4> result{};
        for (std::size_t axis = 0; axis < 2; ++axis) {
          const auto instance =
              molecule.layout
                  .shells[as<std::size_t>(blocks_.Span()[p].shells[axis])];
          const auto radial =
              molecule.bases[instance.basis_slot].shells[instance.radial_shell];
          result[2 * axis] = radial.l;
          result[2 * axis + 1] = radial.nctr;
        }
        return result;
      };
      std::sort(pair_order_.Span().begin(), pair_order_.Span().end(),
                [&](auto a, auto b) {
                  const auto ka = shape_key(a), kb = shape_key(b);
                  return ka == kb ? a < b : ka < kb;
                });
      const auto end = [&](std::size_t begin) {
        const auto key = shape_key(pair_order_.Span()[begin]);
        const auto contractions = ArrayMultiply(key[1], key[3]);
        ArrayRequire(contractions != 0, ArrayErrorCode::kLayout);
        const auto width = std::clamp(std::size_t{24} / contractions,
                                      std::size_t{1}, std::size_t{8});
        auto next = begin + 1;
        while (next < pairs && next - begin < width &&
               shape_key(pair_order_.Span()[next]) ==
                   shape_key(pair_order_.Span()[begin])) {
          ++next;
        }
        return next;
      };
      std::size_t batches = 0;
      for (std::size_t begin = 0; begin < pairs; begin = end(begin)) {
        ++batches;
      }
      pair_batches_ =
          GtoAllocate<std::size_t>(allocator, ArraySizeAdd(batches, 1));
      std::size_t begin = 0;
      for (auto& boundary : pair_batches_.Span()) {
        boundary = begin;
        if (begin < pairs) {
          begin = end(begin);
        }
      }
    }
  }
  whole_ = whole;
  BasisHash key;
  key.Text("autoqc-gto-whole-v3");
  for (auto byte : key_) {
    key.Byte(byte);
  }
  key.Word(as<std::uint64_t>(symmetry));
  key_ = key.Finish();
}

inline std::span<const std::size_t> GtoPlan::Shape() const& {
  ArrayRequire(whole_.has_value(), ArrayErrorCode::kLayout);
  return whole_->Shape();
}
inline GtoPlan::Block GtoPlan::Quartet(std::size_t index) const {
  if (request_.op != GtoOperator::kCoulomb ||
      request_.representation == AoRepresentation::kSpinor) {
    return Quartet(index / blocks_.Size(), index % blocks_.Size());
  }
  const auto [bra, ket] =
      PairCoordinates(index, blocks_.Size(), PairKind::kSymmetric);
  return Quartet(bra, ket);
}
inline GtoPlan::Block GtoPlan::Quartet(std::size_t bra,
                                       std::size_t ket_index) const {
  auto block = blocks_.Span()[bra];
  const auto& ket = blocks_.Span()[ket_index];
  for (std::size_t axis = 0; axis < 2; ++axis) {
    block.shells[axis + 2] = ket.shells[axis];
    block.shape[axis + 2] = ket.shape[axis];
    block.factors[axis + 2] = ket.factors[axis];
  }
  return block;
}
inline GtoTask GtoPlan::ShellTask(std::size_t index) const {
  ArrayRequire(whole_.has_value(), ArrayErrorCode::kLayout);
  ArrayRequire(index < Size(), ArrayErrorCode::kBounds);
  const auto block = whole_->compact ? Quartet(index) : blocks_.Span()[index];
  GtoTask task{};
  for (std::size_t axis = 0; axis < Rank(); ++axis) {
    task.axes[axis] = {0, as<std::size_t>(block.shells[axis])};
  }
  return task;
}
inline GtoPlan::GtoPlan(const GtoPlan& source, Allocator allocator)
    : request_(source.request_),
      blocks_(GtoAllocate<Block>(allocator, source.Size())),
      states_(GtoAllocate<BasisDigest>(allocator, source.states_.Size())),
      normalized_(GtoAllocate<double>(allocator, source.normalized_.Size())),
      schwarz_(GtoAllocate<double>(allocator, source.schwarz_.Size())),
      cint_packing_(
          GtoAllocate<std::byte>(allocator, source.cint_packing_.Size())),
      memory_(source.memory_),
      key_(source.key_),
      fit_(source.fit_),
      external_(source.external_) {
  std::ranges::copy(source.states_.Span(), states_.Data());
  std::ranges::copy(source.normalized_.Span(), normalized_.Data());
  std::ranges::copy(source.schwarz_.Span(), schwarz_.Data());
  std::ranges::copy(source.cint_packing_.Span(), cint_packing_.Data());
  PrepareCintOptimizer();
  for (std::size_t i = 0; i < source.Size(); ++i) {
    blocks_.Span()[i] = source.whole_ && source.whole_->compact
                            ? source.Quartet(i)
                            : source.blocks_.Span()[i];
  }
  if (source.whole_) {
    BasisHash key;
    key.Text("autoqc-gto-materialized-v1");
    for (auto byte : key_) {
      key.Byte(byte);
    }
    key_ = key.Finish();
  }
}
inline GtoPlan GtoPlan::MaterializeShellPlan(Allocator allocator) const {
  return GtoPlan(*this, allocator);
}

template <class T>
inline void GtoPlan::Compute(MoleView molecule, NDArray<T> output,
                             Allocator allocator, ExecutionContext& context,
                             std::size_t partition,
                             std::size_t partitions) const {
  ArrayRequire(whole_.has_value(), ArrayErrorCode::kLayout);
  const auto& whole = *whole_;
  ArrayRequire(partition < partitions &&
                   (partitions == 1 || whole.symmetry == GtoSymmetry::kS4),
               ArrayErrorCode::kLayout);
  const std::array inputs{molecule};
  RequireInputs(inputs);
  ValidateGtoInputs(inputs);
  ArrayRequire(
      context.Size() == 1 && context.Policy().mode != ExecutionMode::kInnerBlas,
      ArrayErrorCode::kThread);
  ArrayRequire((std::is_same_v<T, std::complex<double>> ==
                (Request().representation == AoRepresentation::kSpinor)) &&
                   Request().components == 1 && output.Rank() == whole.rank &&
                   std::ranges::equal(output.shape(), Shape()) &&
                   output.IsContiguous(ArrayOrder::kRowMajor) &&
                   !output.IsConjugated(),
               ArrayErrorCode::kLayout);
  const auto bytes = ArrayMultiply(output.Size(), sizeof(T));
  const auto disjoint = [&](auto values) {
    ArrayRequire(!ArrayRangesOverlap(output.data(), bytes, values.data(),
                                     values.size_bytes()),
                 ArrayErrorCode::kAliasing);
  };
  disjoint(std::span(inputs));
  disjoint(std::span(this, 1));
  disjoint(std::span(&context, 1));
  disjoint(blocks_.Span());
  disjoint(states_.Span());
  disjoint(normalized_.Span());
  disjoint(schwarz_.Span());
  disjoint(pair_order_.Span());
  disjoint(pair_batches_.Span());
  disjoint(cint_packing_.Span());
  disjoint(output.shape());
  disjoint(output.strides());
  if (molecule.coulomb) {
    molecule.coulomb->CheckDisjoint(disjoint);
  }
  disjoint(molecule.assignments);
  disjoint(molecule.centers);
  disjoint(molecule.bases);
  disjoint(molecule.layout.shells);
  disjoint(molecule.layout.atom_shell_offsets);
  disjoint(molecule.layout.center_basis_values);
  for (auto offsets : molecule.layout.ao_loc) {
    disjoint(offsets);
  }
  for (const auto& basis : molecule.bases) {
    disjoint(basis.shells);
    disjoint(basis.exponents);
    disjoint(basis.coefficients);
  }
  std::size_t block_size = 0;
  for (const auto& block : blocks_.Span()) {
    block_size = std::max(block_size, ArrayProduct(block.shape));
  }
  const auto count =
      std::min(Size(), context.Policy().mode == ExecutionMode::kOuterParallel
                           ? as<std::size_t>(context.Policy().max_threads)
                           : std::size_t{1});
  constexpr std::size_t kBatchLimit = 64;
  const bool symmetric = Request().op == GtoOperator::kCoulomb &&
                         Request().representation != AoRepresentation::kSpinor;
  const auto capacity =
      symmetric && Request().backend == GtoBackend::kMd
          ? std::min(
                kBatchLimit,
                std::max(std::size_t{1},
                         (std::size_t{256} << 10) /
                             ArrayMultiply(std::max(block_size, std::size_t{1}),
                                           sizeof(T))))
          : std::size_t{1};
  const auto worker_elements =
      pair_batches_.Size() > 1 &&
              block_size < (std::size_t{256} << 10) / sizeof(T)
          ? std::min(ArrayMultiply(kBatchLimit, block_size),
                     (std::size_t{256} << 10) / sizeof(T))
          : ArrayMultiply(block_size, capacity);
  const auto batches = pair_batches_.Size() > 1 ? pair_batches_.Size() - 1 : 0;
  const auto jobs = batches ? ArrayMultiply(batches, batches) : Size();
  const auto chunk = batches ? 1UZ : capacity;
  const auto stride = ArrayMultiply(chunk, partitions);
  const auto first_job = ArrayMultiply(chunk, partition);
  if (partitions > 1) {
    (void)ArraySizeAdd(std::max(first_job, jobs),
                       ArrayMultiply(ArraySizeAdd(count, 1), stride));
  }
  struct alignas(kDefaultAlignment) Worker {
    std::optional<GtoEngine> engine;
    Buffer<T> data;
    std::optional<std::pmr::vector<NDArray<T>>> views;
  };
  const auto offsets =
      molecule.layout.ao_loc[as<std::size_t>(Request().representation)];
  GtoEngine::S8Output packed{};
#ifdef AUTOQC_USE_MD
  if constexpr (std::is_same_v<T, double>) {
    if (!fit_ && whole.symmetry == GtoSymmetry::kS8 &&
        Request().backend == GtoBackend::kMd &&
        Request().representation == AoRepresentation::kSpherical &&
        Request().precision == GtoPrecision::kBinary64) {
      packed = {{output.data(), output.Size()}, offsets};
    }
  }
#endif
  // Libcint's read-only optimizer is shared; Md packing belongs to each worker.
  const bool shared_packing = Request().backend == GtoBackend::kLibcint;
  const auto plan_bytes = ArraySizeAdd(
      MetadataBytes(), shared_packing ? external_.packing_payload_bytes : 0);
  auto worker_bytes = ArraySizeAdd(sizeof(Worker), memory_->Bytes());
  worker_bytes = ArraySizeAdd(
      worker_bytes,
      ArraySizeAdd(shared_packing ? 0 : external_.packing_payload_bytes,
                   external_.batch_payload_bytes));
  if (packed.values.empty()) {
    worker_bytes = ArraySizeAdd(
        worker_bytes,
        ArraySizeAdd(ArrayMultiply(worker_elements, sizeof(T)),
                     ArrayMultiply(kBatchLimit, sizeof(NDArray<T>))));
  }
  ArrayRequire(
      ArraySizeAdd(bytes, ArraySizeAdd(plan_bytes,
                                       ArrayMultiply(count, worker_bytes))) <=
          MoleMemoryBytes(molecule.max_memory),
      ArrayErrorCode::kWorkspace);
  PmrResource resource(allocator);
  std::pmr::vector<Worker> workers(count, &resource);
  for (auto& worker : workers) {
    if (packed.values.empty()) {
      worker.data = GtoAllocate<T>(allocator, worker_elements);
      worker.views.emplace(&resource);
      worker.views->reserve(kBatchLimit);
    }
    worker.engine.emplace(*this, inputs, allocator,
                          GtoEngine::ValidatedInputs{});
  }
  const auto n =
      molecule.layout.counts.nao[as<std::size_t>(Request().representation)];
  // Do this only after all validation and resource admission have succeeded.
  // Filtered pair tiles do not visit every skipped output orbit.
  if (partitions > 1 || schwarz_.Size() != 0) {
    std::fill_n(output.data(), output.Size(), T{});
  }
  std::atomic<std::size_t> next{first_job};
  context.ForEach(count, [&](std::size_t w, WorkerContext&) {
    auto& worker = workers[w];
    std::array<std::array<std::ptrdiff_t, 4>, kBatchLimit> strides{};
    std::array<Block, kBatchLimit> generated{};
    const auto execute = [&](std::span<const Block> blocks, std::size_t first,
                             std::size_t bra_count) {
      const auto size = blocks.size();
#ifdef AUTOQC_USE_MD
      if constexpr (std::is_same_v<T, double>) {
        if (!packed.values.empty()) {
          worker.engine->template ComputeBlocks<T, true>(
              inputs, first, {}, GtoWrite::kAssign, blocks, bra_count, &packed);
          return;
        }
      }
#endif
      auto& batch = *worker.views;
      batch.clear();
      std::size_t offset = 0;
      for (std::size_t b = 0; b < size; ++b) {
        const auto shape = std::span(blocks[b].shape).first(Rank());
        auto row_strides = std::span(strides[b]).first(Rank());
        const auto elements = ArrayProduct(shape);
        ArrayRequire(offset <= worker.data.Size() &&
                         elements <= worker.data.Size() - offset,
                     ArrayErrorCode::kWorkspace);
        const auto storage = worker.data.Span().subspan(offset, elements);
        if (bra_count != 0 && b != 0) {
          // Pair tiles share one layout; ComputeBlocks checks every shape.
          batch.push_back(batch.front().Rebind(storage));
        } else {
          ContiguousStrides(shape, row_strides, ArrayOrder::kRowMajor);
          batch.emplace_back(storage, shape, row_strides);
        }
        offset += elements;
      }
      worker.engine->template ComputeBlocks<T>(
          inputs, first, batch, GtoWrite::kAssign, blocks, bra_count);
      for (std::size_t b = 0; b < size; ++b) {
        const auto& block = blocks[b];
        std::array<std::size_t, 4> begin{}, end{};
        for (std::size_t axis = 0; axis < Rank(); ++axis) {
          begin[axis] = offsets[as<std::size_t>(block.shells[axis])];
          end[axis] = begin[axis] + block.shape[axis];
        }
        const auto* source = batch[b].data();
        if (Rank() == 2) {
          for (auto i = begin[0]; i < end[0]; ++i) {
            std::copy_n(source, block.shape[1],
                        output.data() + i * n + begin[1]);
            source += block.shape[1];
          }
          continue;
        }
        if (whole.symmetry == GtoSymmetry::kS8) {
          GtoStoreS8(source, output.data(), begin, end,
                     block.shells[0] == block.shells[2] &&
                         block.shells[1] == block.shells[3]);
          continue;
        }
        for (auto i = begin[0]; i < end[0]; ++i) {
          for (auto j = begin[1]; j < end[1]; ++j) {
            const auto p = GtoPair(i, j);
            for (auto k = begin[2]; k < end[2]; ++k) {
              if (!symmetric) {
                std::copy_n(
                    source, block.shape[3],
                    output.data() + ((i * n + j) * n + k) * n + begin[3]);
                source += block.shape[3];
                continue;
              }
              for (auto l = begin[3]; l < end[3]; ++l) {
                const auto value = *source++;
                const auto q = GtoPair(k, l);
                if (whole.symmetry == GtoSymmetry::kS4) {
                  output.data()[p * whole.shape[1] + q] = value;
                  output.data()[q * whole.shape[1] + p] = value;
                } else {
                  const auto put = [&](auto a, auto b, auto c, auto d) {
                    output.data()[((a * n + b) * n + c) * n + d] = value;
                  };
                  put(i, j, k, l);
                  put(j, i, k, l);
                  put(i, j, l, k);
                  put(j, i, l, k);
                  put(k, l, i, j);
                  put(l, k, i, j);
                  put(k, l, j, i);
                  put(l, k, j, i);
                }
              }
            }
          }
        }
      }
    };
    if (batches) {
      const auto pairs = [&](std::size_t b) {
        const auto begin = pair_batches_.Span()[b];
        return pair_order_.Span().subspan(begin,
                                          pair_batches_.Span()[b + 1] - begin);
      };
      const auto emit = [&](std::span<const std::size_t> bra,
                            std::span<const std::size_t> ket) {
        std::size_t size = 0;
        for (auto q : ket) {
          for (auto p : bra) {
            const auto block = Quartet(p, q);
            if (Keep(block)) {
              generated[size++] = block;
            }
          }
          if (schwarz_.Size() != 0 && size != 0) {
            execute(std::span(generated).first(size), 0, size);
            size = 0;
          }
        }
        if (size != 0) {
          execute(std::span(generated).first(size), 0, bra.size());
        }
      };
      // Small pair tiles distribute expensive general contractions across
      // workers. Boundary pieces retain the original canonical p>=q ownership.
      for (auto job = next.fetch_add(stride); job < jobs;
           job = next.fetch_add(stride)) {
        const auto bra = pairs(job / batches);
        const auto ket = pairs(job % batches);
        if (ket.front() > bra.back()) {
          continue;
        }
        const auto elements =
            ArrayMultiply(ArrayMultiply(blocks_.Span()[bra.front()].shape[0],
                                        blocks_.Span()[bra.front()].shape[1]),
                          ArrayMultiply(blocks_.Span()[ket.front()].shape[0],
                                        blocks_.Span()[ket.front()].shape[1]));
        ArrayRequire(elements != 0, ArrayErrorCode::kLayout);
        const auto cells = std::min(kBatchLimit, worker_elements / elements);
        ArrayRequire(cells != 0, ArrayErrorCode::kWorkspace);
        for (std::size_t begin = 0; begin < bra.size();) {
          const auto rows =
              bra.subspan(begin, std::min(cells, bra.size() - begin));
          const auto prefix = as<std::size_t>(
              std::upper_bound(ket.begin(), ket.end(), rows.front()) -
              ket.begin());
          for (std::size_t q = 0; q < prefix;) {
            const auto nk = std::min(cells / rows.size(), prefix - q);
            emit(rows, ket.subspan(q, nk));
            q += nk;
          }
          for (std::size_t r = 1; r < rows.size(); ++r) {
            const auto stop = as<std::size_t>(
                std::upper_bound(ket.begin(), ket.end(), rows[r]) -
                ket.begin());
            for (auto q = prefix; q < stop;) {
              const auto nk = std::min(cells, stop - q);
              emit(rows.subspan(r, 1), ket.subspan(q, nk));
              q += nk;
            }
          }
          begin += rows.size();
        }
      }
      return;
    }
    for (auto first = next.fetch_add(stride); first < jobs;
         first = next.fetch_add(stride)) {
      const auto size = std::min(capacity, Size() - first);
      const auto blocks = whole.compact
                              ? std::span<const Block>(generated).first(size)
                              : blocks_.Span().subspan(first, size);
      if (whole.compact) {
        for (std::size_t b = 0; b < size; ++b) {
          generated[b] = Quartet(first + b);
        }
      }
      execute(blocks, first, 0);
    }
  });
}
inline void GtoPlan::Into(MoleView molecule, NDArray<double> output,
                          Allocator allocator,
                          ExecutionContext& context) const {
  Compute(molecule, output, allocator, context);
}
inline void GtoPlan::Into(MoleView molecule, NDArray<double> output,
                          Allocator allocator, ExecutionContext& context,
                          std::size_t partition, std::size_t partitions) const {
  ArrayRequire(whole_ && whole_->symmetry == GtoSymmetry::kS4,
               ArrayErrorCode::kLayout);
  Compute(molecule, output, allocator, context, partition, partitions);
}
inline void GtoPlan::Into(MoleView molecule,
                          NDArray<std::complex<double>> output,
                          Allocator allocator,
                          ExecutionContext& context) const {
  Compute(molecule, output, allocator, context);
}

// Stream kappa=0 shell blocks in AO order. Sparse consumers need no dense
// molecular transformation matrix.
template <class Emit>
void ForEachSpinorCoefficient(MoleView molecule, Emit&& emit) {
  const auto spatial = molecule.layout.ao_loc[1],
             native = molecule.layout.ao_loc[2];
  ArrayRequire(
      spatial.size() == ArraySizeAdd(molecule.layout.shells.size(), 1) &&
          native.size() == spatial.size() && spatial.front() == 0 &&
          native.front() == 0,
      ArrayErrorCode::kLayout);
  const auto n = spatial.back();
  ArrayRequire(native.back() == ArrayMultiply(2, n), ArrayErrorCode::kLayout);
  for (std::size_t s = 0; s < molecule.layout.shells.size(); ++s) {
    const auto instance = molecule.layout.shells[s];
    const auto shell =
        molecule.bases[instance.basis_slot].shells[instance.radial_shell];
    const auto ns = AngularSize(shell.l, AoRepresentation::kSpherical),
               nt = SpinorAngularSize(shell.l);
    ArrayRequire(
        nt == ArrayMultiply(2, ns) &&
            native[s + 1] - native[s] == ArrayMultiply(shell.nctr, nt) &&
            spatial[s + 1] - spatial[s] == ArrayMultiply(shell.nctr, ns),
        ArrayErrorCode::kLayout);
    ForEachAngularSpinor(shell.l, 0, [&](auto row, auto column, auto value) {
      const auto i = (row / ns) * n + spatial[s] + row % ns;
      for (std::size_t c = 0; c < shell.nctr; ++c) {
        emit(i + c * ns, native[s] + c * nt + column, value);
      }
    });
  }
}

// U maps native spinors to real spherical harmonics times spin. There
// are at most two real harmonics per spin and two kappa branches per |m|.
class GtoSpinorTransform {
  using C = std::complex<double>;
  struct Row {
    std::array<std::size_t, 4> index{};
    std::array<C, 4> value{};
    std::size_t count = 0;
    void Add(std::size_t k, C z) {
      ArrayRequire(count < index.size(), ArrayErrorCode::kLayout);
      index[count] = k;
      value[count++] = z;
    }
  };
  std::vector<Row, ResourceAllocator<Row>> rows_;

 public:
  enum class Order : std::uint8_t { kSpinMajor, kInterleaved };
  enum class Product : std::uint8_t {
    kLeft,
    kLeftAdjoint,
    kRight,
    kRightAdjoint
  };

  static constexpr std::size_t StorageBytes(std::size_t m) {
    return ArrayMultiply(2 * sizeof(Row), m);
  }
  GtoSpinorTransform(MoleView mol, Allocator allocator,
                     Order order = Order::kSpinMajor)
      : rows_(ResourceAllocator<Row>(allocator)) {
    const auto m = mol.layout.counts.nao[2], n = m / 2;
    ArrayRequire(order <= Order::kInterleaved && m &&
                     m == ArrayMultiply(2, mol.layout.counts.nao[1]),
                 ArrayErrorCode::kLayout);
    ArrayRequire(StorageBytes(m) <= allocator.AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    rows_.resize(2 * m);
    ForEachSpinorCoefficient(mol, [&](auto i, auto j, C z) {
      ArrayRequire(i < m && j < m, ArrayErrorCode::kLayout);
      if (order == Order::kInterleaved) {
        i = 2 * (i % n) + i / n;
      }
      rows_[i].Add(j, z);
      rows_[m + j].Add(i, std::conj(z));
    });
  }
  ~GtoSpinorTransform() = default;
  GtoSpinorTransform(const GtoSpinorTransform&) = delete;
  GtoSpinorTransform& operator=(const GtoSpinorTransform&) = delete;
  auto Forward() const& {
    return std::span(rows_).first(rows_.size() / 2);
  }
  auto Adjoint() const& {
    return std::span(rows_).last(rows_.size() / 2);
  }
  auto Forward() const&& = delete;
  auto Adjoint() const&& = delete;
  // The right products gather columns of U from rows of its adjoint.
  template <Product product = Product::kLeft,
            GtoWrite write = GtoWrite::kAssign>
  void ApplyInto(NDArray<const C, 2> input, NDArray<C, 2> output,
                 int threads = 1) const {
    static_assert(product <= Product::kRightAdjoint &&
                  write <= GtoWrite::kAccumulate);
    constexpr bool right =
        product == Product::kRight || product == Product::kRightAdjoint;
    const auto rows =
        product == Product::kLeft || product == Product::kRightAdjoint
            ? Forward()
            : Adjoint();
    ArrayRequire(std::ranges::equal(input.shape(), output.shape()) &&
                     input.shape()[right ? 1 : 0] == rows.size(),
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output, input);
    ArrayRequire((right || output.strides()[1] == 1) && !output.IsConjugated(),
                 ArrayErrorCode::kLayout);
    ArrayRequire(threads > 0, ArrayErrorCode::kThread);
    if (!output.Size()) {
      return;
    }
    const auto nr = output.shape()[0], nc = output.shape()[1];
    const auto* data = input.data();
    const auto read = [&](std::size_t i, std::size_t j) {
      const auto value = data[as<std::ptrdiff_t>(i) * input.strides()[0] +
                              as<std::ptrdiff_t>(j) * input.strides()[1]];
      return input.IsConjugated() ? std::conj(value) : value;
    };
    ForEachWorker(output.Size() >= 16384 ? threads : 1, [&](int id, int team) {
      const auto part = [&](int p) {
        return PartitionOffset(nr, as<std::size_t>(team), as<std::size_t>(p));
      };
      for (auto i = part(id), last = part(id + 1); i < last; ++i) {
        auto* out = output.data() + as<std::ptrdiff_t>(i) * output.strides()[0];
        if constexpr (right) {
          for (auto j = 0UZ; j < nc; ++j) {
            const auto& r = rows[j];
            C z{};
            for (auto a = 0UZ; a < r.count; ++a) {
              z += read(i, r.index[a]) * std::conj(r.value[a]);
            }
            auto& dest = out[as<std::ptrdiff_t>(j) * output.strides()[1]];
            if constexpr (write == GtoWrite::kAccumulate) {
              dest += z;
            } else {
              dest = z;
            }
          }
        } else {
          const auto& r = rows[i];
          if constexpr (write == GtoWrite::kAssign) {
            std::fill_n(out, nc, C{});
          }
          for (auto a = 0UZ; a < r.count; ++a) {
            for (auto j = 0UZ; j < nc; ++j) {
              out[j] += r.value[a] * read(r.index[a], j);
            }
          }
        }
      }
    });
  }
};

// No Hermitian/Kramers projection is involved.
inline void GtoMolecularSpinorTransformInto(
    MoleView molecule, NDArray<std::complex<double>, 2> output, Allocator) {
  const auto spatial = molecule.layout.ao_loc[1];
  ArrayRequire(!spatial.empty() &&
               output.shape()[0] == ArrayMultiply(2, spatial.back()) &&
               output.shape()[1] == output.shape()[0]);
  FillInto(output, std::complex<double>{});
  ForEachSpinorCoefficient(
      molecule, [&](auto i, auto j, auto value) { output.At({i, j}) = value; });
}

// Preparation-time rectangular overlap, including different bases/geometry.
// kSmallOverlap is unscaled <sigma.p bra|sigma.p ket> in spinor representation.
// Owns only temporary plan/worker storage; raw inputs and output stay borrowed.
template <class T>
void CrossOverlapInto(MoleView bra, MoleView ket, GtoRequest request,
                      NDArray<T, 2> output, Allocator allocator,
                      std::size_t byte_limit = kMaxAllocation) {
  static_assert(std::is_same_v<T, double> ||
                std::is_same_v<T, std::complex<double>>);
  const std::array inputs{bra, ket};
  ValidateGtoInputs(inputs);
  ArrayRequire((request.op == GtoOperator::kOverlap ||
                (request.op == GtoOperator::kSmallOverlap &&
                 request.representation == AoRepresentation::kSpinor)) &&
                   request.derivative_order == 0 && request.components == 1 &&
                   request.representation <= AoRepresentation::kSpinor &&
                   (request.representation == AoRepresentation::kSpinor) ==
                       std::is_same_v<T, std::complex<double>>,
               ArrayErrorCode::kLayout);
  const auto rep = as<std::size_t>(request.representation);
  ArrayRequire(!output.IsConjugated() &&
                   output.shape()[0] == bra.layout.counts.nao[rep] &&
                   output.shape()[1] == ket.layout.counts.nao[rep],
               ArrayErrorCode::kShape);
  ArrayCheckOutput(output);
  for (const auto& molecule : inputs) {
    ArrayCheckScratch(molecule.assignments, output);
    ArrayCheckScratch(molecule.centers, output);
    ArrayCheckScratch(molecule.bases, output);
    ArrayCheckScratch(molecule.layout.shells, output);
    ArrayCheckScratch(molecule.layout.atom_shell_offsets, output);
    ArrayCheckScratch(molecule.layout.center_basis_values, output);
    for (auto offsets : molecule.layout.ao_loc) {
      ArrayCheckScratch(offsets, output);
    }
    for (const auto& basis : molecule.bases) {
      ArrayCheckScratch(basis.shells, output);
      ArrayCheckScratch(basis.exponents, output);
      ArrayCheckScratch(basis.coefficients, output);
    }
  }
  const auto limit = std::min({byte_limit, MoleMemoryBytes(bra.max_memory),
                               MoleMemoryBytes(ket.max_memory)});
  const auto bytes = ArrayMultiply(output.Size(), sizeof(T));
  ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(allocator, limit - bytes);
  const auto rows = bra.layout.shells.size(), cols = ket.layout.shells.size();
  auto tasks =
      GtoAllocate<GtoTask>(budget.GetAllocator(), ArrayMultiply(rows, cols));
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      tasks.Span()[i * cols + j] = {{GtoShell{0, i}, GtoShell{1, j}, {}, {}}};
    }
  }
  const GtoPlan plan(request, inputs, tasks.Span(), budget.GetAllocator(),
                     limit - bytes - budget.Stats().live_bytes);
  const auto external = plan.ExternalMemory();
  const auto reserved = ArraySizeAdd(external.packing_payload_bytes,
                                     external.batch_payload_bytes);
  const auto live = ArraySizeAdd(bytes, budget.Stats().live_bytes);
  ArrayRequire(live <= limit && reserved <= limit - live,
               ArrayErrorCode::kWorkspace);
  BudgetAllocator worker(budget.GetAllocator(), limit - live - reserved);
  GtoEngine engine(plan, inputs, worker.GetAllocator());
  const auto row_offsets = bra.layout.ao_loc[rep],
             col_offsets = ket.layout.ao_loc[rep];
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      const auto block =
          output
              .SliceAxis(
                  0, NDArraySlice::Range(row_offsets[i], row_offsets[i + 1]))
              .SliceAxis(
                  1, NDArraySlice::Range(col_offsets[j], col_offsets[j + 1]));
      const std::array views{block.AsDynamic()};
      engine.ComputeBatch(inputs, i * cols + j, views);
    }
  }
}

}  // namespace autoqc
#endif  // AUTOQC_GTO_HPP
