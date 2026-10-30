#ifndef AUTOQC_SCF_JK_HPP
#define AUTOQC_SCF_JK_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "mol/gto.hpp"
#include "utils/ndarray.hpp"
#include "utils/symmetry.hpp"
#include "utils/timer.hpp"

namespace autoqc {

enum class JKAlgorithm : std::uint8_t { kInCore, kDirect };
enum class JKIntegralOrder : std::uint8_t { kNative, kPairExchange };
enum class DensitySymmetry : std::uint8_t { kGeneral, kHermitian };

template <class T>
struct DensityView {
  AOFrame frame;
  NDArray<const T, 2> matrix;
  DensitySymmetry symmetry = DensitySymmetry::kGeneral;
  std::uint64_t version = 0;
};
template <class T>
struct JKOutput {
  NDArray<T, 2> j, k;
};
struct JKReport {
  std::size_t integral_batches = 0, shell_quartets = 0;
  double wall_seconds = 0;
};

// Common caller-boundary validation; implementation scratch is checked by the
// owning workspace. General densities are never projected to Hermitian form.
template <class T>
void CheckJKBindings(const AOFrame& frame, std::size_t rhs,
                     std::span<const DensityView<T>> densities,
                     std::span<const JKOutput<T>> outputs, bool with_j,
                     bool with_k, GtoWrite write) {
  ArrayRequire(densities.size() == rhs && outputs.size() == rhs &&
                   write <= GtoWrite::kAccumulate,
               ArrayErrorCode::kShape);
  const std::array shape{frame.dimension, frame.dimension};
  for (const auto& density : densities) {
    ArrayRequire(density.frame == frame &&
                     std::ranges::equal(density.matrix.shape(), shape) &&
                     !density.matrix.IsDistributed() &&
                     density.symmetry <= DensitySymmetry::kHermitian,
                 ArrayErrorCode::kLayout);
    for (std::size_t i = 0; i < density.matrix.Size(); ++i) {
      const auto value = density.matrix.Read(density.matrix.LinearOffset(i));
      ArrayRequire(
          std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
          ArrayErrorCode::kNumeric);
    }
  }
  const auto check = [&](const auto& output, std::size_t h, bool is_j) {
    ArrayRequire(!output.IsDistributed() && !output.IsConjugated() &&
                     std::ranges::equal(output.shape(), shape),
                 ArrayErrorCode::kLayout);
    ArrayCheckOutput(output);
    ArrayCheckScratch(densities, output);
    ArrayCheckScratch(outputs, output);
    for (const auto& density : densities) {
      ArrayCheckOutput(output, density.matrix);
    }
    for (std::size_t g = 0; g <= h; ++g) {
      if (with_j && (g < h || !is_j)) {
        ArrayCheckOutput(output, outputs[g].j);
      }
      if (with_k && g < h) {
        ArrayCheckOutput(output, outputs[g].k);
      }
    }
  };
  for (std::size_t h = 0; h < rhs; ++h) {
    if (with_j) {
      check(outputs[h].j, h, true);
    }
    if (with_k) {
      check(outputs[h].k, h, false);
    }
  }
}

template <class T, std::size_t rank>
void CheckJKMoleculeOutput(MoleView molecule, NDArray<T, rank> output) {
  const auto disjoint = [&](auto range) { ArrayCheckScratch(range, output); };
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
}

// Slice a square two-component matrix without losing stride or conjugation.
template <class T>
NDArray<T, 2> SpinorBlock(NDArray<T, 2> matrix, std::size_t row,
                          std::size_t column) {
  const auto n = matrix.shape()[0];
  ArrayRequire(!matrix.IsDistributed() && n == matrix.shape()[1] &&
                   n % 2 == 0 && row < 2 && column < 2,
               ArrayErrorCode::kLayout);
  const auto m = static_cast<std::ptrdiff_t>(n / 2);
  const std::array slices{
      NDArraySlice::Range(static_cast<std::ptrdiff_t>(row) * m,
                          static_cast<std::ptrdiff_t>(row + 1) * m),
      NDArraySlice::Range(static_cast<std::ptrdiff_t>(column) * m,
                          static_cast<std::ptrdiff_t>(column + 1) * m)};
  std::array<std::size_t, 2> shape{};
  std::array<std::ptrdiff_t, 2> strides{};
  const auto view = matrix.Slice(slices, shape, strides);
  return {view.Storage(), shape, strides, view.Origin(), view.IsConjugated()};
}

// Expert preparation borrows immutable molecule data. The molecule, allocator
// and plan must outlive its workspaces. Raw RKB kernels retain GtoRequest's
// unscaled conventions; the Hamiltonian layer applies physical factors once.
template <class A>
class JKPlan {
 public:
  JKPlan(MoleView molecule, GtoRequest request, JKAlgorithm algorithm,
         GtoSymmetry storage, Allocator allocator, ExecutionContext& context,
         std::size_t byte_limit = kMaxAllocation)
      : molecule_(molecule),
        frame_(MakeAOFrame(molecule, request.representation)),
        algorithm_(algorithm),
        storage_(storage),
        limit_(std::min(byte_limit, MoleMemoryBytes(molecule.max_memory))),
        budget_(allocator, limit_),
        integrals_(CheckRequest(request, algorithm), molecule, storage,
                   budget_.GetAllocator(), limit_) {
    if (algorithm == JKAlgorithm::kInCore) {
      const auto count = ArrayProduct(integrals_.Shape());
      ArrayRequire(ArraySizeAdd(MetadataBytes(),
                                ArrayMultiply(count, sizeof(A))) <= limit_,
                   ArrayErrorCode::kWorkspace);
      values_ = GtoAllocate<A>(budget_.GetAllocator(), count);
      std::array<std::ptrdiff_t, 4> strides{};
      const auto active = std::span(strides).first(integrals_.Shape().size());
      ContiguousStrides(integrals_.Shape(), active, ArrayOrder::kRowMajor);
      const NDArray<A> output(values_.Span(), integrals_.Shape(), active);
      integrals_.Into(molecule, output, budget_.GetAllocator(), context);
    }
  }
  JKPlan(const JKPlan&) = delete;
  JKPlan& operator=(const JKPlan&) = delete;
  ~JKPlan() = default;
  const AOFrame& Frame() const {
    return frame_;
  }
  JKAlgorithm Algorithm() const {
    return algorithm_;
  }
  std::size_t Limit() const {
    return limit_;
  }
  std::size_t PayloadBytes() const {
    return values_.Bytes();
  }
  std::size_t ControlledBytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t MetadataBytes() const {
    return ArraySizeAdd(sizeof(*this), integrals_.MetadataBytes());
  }
  const GtoPlan& Integrals() const {
    return integrals_;
  }
  MoleView Molecule() const {
    return molecule_;
  }
  bool RealCoulomb() const {
    return integrals_.Request().op == GtoOperator::kCoulomb &&
           integrals_.Request().representation != AoRepresentation::kSpinor;
  }
  SymmetryView<const A> IntegralView() const {
    ArrayRequire(algorithm_ == JKAlgorithm::kInCore, ArrayErrorCode::kLayout);
    std::array<std::ptrdiff_t, 4> strides{};
    const auto active = std::span(strides).first(integrals_.Shape().size());
    ContiguousStrides(integrals_.Shape(), active, ArrayOrder::kRowMajor);
    const NDArray<const A> payload(values_.Span(), integrals_.Shape(), active);
    const auto space = Space();
    const std::array spaces{space, space, space, space};
    return SymmetryView<const A>::Trusted(
        payload, spaces,
        RealCoulomb() ? ArraySymmetry::kCoulomb : ArraySymmetry::kNone,
        storage_ == GtoSymmetry::kS1   ? SymmetryLayout::kDense
        : storage_ == GtoSymmetry::kS4 ? SymmetryLayout::kPairs
                                       : SymmetryLayout::kPairTriangle);
  }
  IndexSpace Space() const {
    // Planner-local labels; full scientific identity is checked at the
    // boundary.
    return {1, 0, frame_.dimension};
  }

 private:
  static GtoRequest CheckRequest(GtoRequest request, JKAlgorithm algorithm) {
    static_assert(std::is_same_v<A, double> ||
                  std::is_same_v<A, std::complex<double>>);
    ArrayRequire(algorithm <= JKAlgorithm::kDirect &&
                     GtoRank(request.op) == 4 && request.components == 1 &&
                     (request.representation == AoRepresentation::kSpinor) ==
                         std::is_same_v<A, std::complex<double>>,
                 ArrayErrorCode::kLayout);
    ArrayRequire(request.backend == GtoBackend::kLibcint ||
                     request.backend == GtoBackend::kMd,
                 ArrayErrorCode::kBackend);
    return request;
  }
  MoleView molecule_;
  AOFrame frame_;
  JKAlgorithm algorithm_;
  GtoSymmetry storage_;
  std::size_t limit_;
  BudgetAllocator<true> budget_;
  GtoPlan integrals_;
  Buffer<A> values_;
};

// One mutable binding per concurrent invocation. Plans are read-only and may
// be shared; outputs and workspaces must be independent.
template <class A, class T = A>
class JKWorkspace {
 public:
  JKWorkspace(const JKPlan<A>& plan, std::size_t rhs, Allocator allocator,
              EinsumExecutionPolicy execution = {},
              JKIntegralOrder order = JKIntegralOrder::kNative)
      : plan_(plan),
        rhs_(rhs),
        order_(order),
        budget_(allocator, plan.Limit()) {
    static_assert((std::is_same_v<T, double> ||
                   std::is_same_v<T, std::complex<double>>) &&
                  std::is_convertible_v<A, T>);
    ArrayRequire(rhs > 0, ArrayErrorCode::kShape);
    ArrayRequire(order <= JKIntegralOrder::kPairExchange,
                 ArrayErrorCode::kLayout);
    if (plan.Algorithm() == JKAlgorithm::kInCore) {
      ArrayRequire(execution.max_threads > 0 &&
                       execution.threading <= EinsumThreading::kGemm &&
                       BlasCapabilitiesCompatible(execution.blas),
                   ArrayErrorCode::kBackend);
      stream_s8_ = rhs <= 4 && plan.RealCoulomb() &&
                   plan.Integrals().Shape().size() == 1 &&
                   execution.max_threads == 1 &&
                   execution.threading <= EinsumThreading::kSerial;
    }
    const auto n = plan.Frame().dimension;
    shape_ = {n, n, rhs};
    const auto count = ArrayProduct(shape_);
    const auto caller_bytes = ArrayMultiply(count, 3 * sizeof(T));
    external_bytes_ = ExternalPayloadBytes(plan);
    std::size_t block_count = 0, engine_bytes = 0;
    if (plan.Algorithm() == JKAlgorithm::kDirect) {
      // shortcut: direct binding is serial; add bounded private worker
      // reductions before admitting an outer-parallel execution policy.
      ArrayRequire(execution.max_threads == 1, ArrayErrorCode::kThread);
      const auto offsets =
          plan.Molecule().layout.ao_loc[static_cast<std::size_t>(
              plan.Frame().representation)];
      std::size_t extent = 0;
      for (std::size_t i = 1; i < offsets.size(); ++i) {
        extent = std::max(extent, offsets[i] - offsets[i - 1]);
      }
      block_count = ArrayMultiply(ArrayMultiply(extent, extent),
                                  ArrayMultiply(extent, extent));
      engine_bytes = ArraySizeAdd(plan.Integrals().Memory().Bytes(),
                                  ArrayMultiply(block_count, sizeof(A)));
    }
    const auto fixed_bytes = ArraySizeAdd(
        sizeof(*this),
        ArraySizeAdd(
            external_bytes_,
            ArraySizeAdd(engine_bytes,
                         ArraySizeAdd(ArrayMultiply(caller_bytes, 2),
                                      ArraySizeAdd(plan.PayloadBytes(),
                                                   plan.MetadataBytes())))));
    ArrayRequire(fixed_bytes <= plan.Limit(), ArrayErrorCode::kWorkspace);
    values_ = GtoAllocate<T>(budget_.GetAllocator(), ArrayMultiply(count, 3));
    if (plan.Algorithm() == JKAlgorithm::kInCore && !InCoreS8()) {
      const auto eri = plan.IntegralView();
      const auto density = View(0).AsConst();
      const auto available = plan.Limit() - fixed_bytes;
      j_plan_.emplace(
          order == JKIntegralOrder::kNative ? "pqrs,srh->pqh" : "pqrs,qph->rsh",
          eri, density, View(1), execution, available);
      k_plan_.emplace(
          order == JKIntegralOrder::kNative ? "pqrs,qrh->psh" : "pqrs,sph->rqh",
          eri, density, View(2), execution, available);
      panels_ = GtoAllocate<T>(
          budget_.GetAllocator(),
          std::max(j_plan_->WorkspaceElements(), k_plan_->WorkspaceElements()));
    } else if (plan.Algorithm() == JKAlgorithm::kDirect) {
      const auto inputs = std::array{plan.Molecule()};
      engine_.emplace(plan.Integrals(), inputs, budget_.GetAllocator());
      block_ = GtoAllocate<A>(budget_.GetAllocator(), block_count);
    }
  }

  JKWorkspace(const JKWorkspace&) = delete;
  JKWorkspace& operator=(const JKWorkspace&) = delete;
  ~JKWorkspace() = default;
  std::size_t ControlledBytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t ExternalPayloadBytes() const {
    return external_bytes_;
  }
  std::size_t PreparedBytes() const {
    return ArraySizeAdd(
        ArraySizeAdd(plan_.MetadataBytes(), plan_.PayloadBytes()),
        ArraySizeAdd(sizeof(*this),
                     ArraySizeAdd(ControlledBytes(), ExternalPayloadBytes())));
  }
  static std::size_t ExternalPayloadBytes(const JKPlan<A>& plan) {
    const auto external = plan.Integrals().ExternalMemory();
    if (plan.Algorithm() == JKAlgorithm::kDirect) {
      return ArraySizeAdd(external.packing_payload_bytes,
                          external.batch_payload_bytes);
    }
    return plan.Integrals().Request().backend == GtoBackend::kLibcint
               ? external.packing_payload_bytes
               : 0;
  }

  JKReport Compute(std::span<const DensityView<T>> densities,
                   std::span<const JKOutput<T>> outputs, bool with_j = true,
                   bool with_k = true, GtoWrite write = GtoWrite::kAssign) {
    const Timer<> timer;
    ArrayRequire(densities.size() == rhs_ && outputs.size() == rhs_ &&
                     write <= GtoWrite::kAccumulate,
                 ArrayErrorCode::kShape);
    if (!with_j && !with_k) {
      return {};
    }
    CheckJKBindings(plan_.Frame(), rhs_, densities, outputs, with_j, with_k,
                    write);
    const auto n = shape_[0];
    for (const auto& density : densities) {
      ArrayCheckScratch(values_.Span(), density.matrix);
      ArrayCheckScratch(panels_.Span(), density.matrix);
      ArrayCheckScratch(block_.Span(), density.matrix);
    }
    const auto check = [&](auto output) {
      ArrayCheckScratch(values_.Span(), output);
      ArrayCheckScratch(panels_.Span(), output);
      ArrayCheckScratch(block_.Span(), output);
      ArrayCheckScratch(std::span(this, 1), output);
      ArrayCheckScratch(std::span(&plan_, 1), output);
      if (plan_.Algorithm() == JKAlgorithm::kInCore) {
        const auto eri = plan_.IntegralView();
        ArrayCheckOutput(output, eri.Payload());
      }
      CheckJKMoleculeOutput(plan_.Molecule(), output);
    };
    for (const auto& output : outputs) {
      if (with_j) {
        check(output.j);
      }
      if (with_k) {
        check(output.k);
      }
    }
    auto packed = Values(0);
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t h = 0; h < rhs_; ++h) {
          packed[(p * n + q) * rhs_ + h] = densities[h].matrix.At({p, q});
        }
      }
    }
    JKReport report;
    if (InCoreS8()) {
      if (rhs_ == 1) {
        ContractS8<1>(with_j, with_k);
      } else if (rhs_ == 2) {
        ContractS8<2>(with_j, with_k);
      } else if (rhs_ == 3) {
        ContractS8<3>(with_j, with_k);
      } else {
        ContractS8<4>(with_j, with_k);
      }
    } else if (plan_.Algorithm() == JKAlgorithm::kInCore) {
      const auto eri = plan_.IntegralView();
      const auto density = View(0).AsConst();
      if (with_j) {
        j_plan_->Execute(eri, density, View(1), panels_.Span());
      }
      if (with_k) {
        k_plan_->Execute(eri, density, View(2), panels_.Span());
      }
    } else {
      if (with_j) {
        std::ranges::fill(Values(1), T{});
      }
      if (with_k) {
        std::ranges::fill(Values(2), T{});
      }
      report = DispatchRHS([&]<std::size_t count>() {
        return order_ == JKIntegralOrder::kNative
                   ? Direct<false, count>(with_j, with_k)
                   : Direct<true, count>(with_j, with_k);
      });
    }
    for (std::size_t h = 0; h < rhs_; ++h) {
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          const auto index = (p * n + q) * rhs_ + h;
          const auto store = [&](auto output, T value) {
            if (write == GtoWrite::kAccumulate) {
              output.At({p, q}) += value;
            } else {
              output.At({p, q}) = value;
            }
          };
          if (with_j) {
            // Real Coulomb is symmetric in the free pair even for general D.
            const auto pair =
                p >= q ? p * (p + 1) / 2 + q : q * (q + 1) / 2 + p;
            const auto j_index = PairJ() ? pair * rhs_ + h : index;
            store(outputs[h].j, Values(1)[j_index]);
          }
          if (with_k) {
            store(outputs[h].k, Values(2)[index]);
          }
        }
      }
    }
    report.wall_seconds = timer.Elapsed().wall;
    return report;
  }

 private:
  std::span<T> Values(std::size_t part) {
    const auto count = ArrayProduct(shape_);
    return values_.Span().subspan(part * count, count);
  }
  SymmetryView<T> View(std::size_t part) {
    const auto space = plan_.Space();
    const std::array spaces{space, space, IndexSpace{2, 0, rhs_}};
    if (part == 1 && PairJ()) {
      const NDArray<T, 2> payload(
          Values(part), {PairCount(shape_[0], PairKind::kSymmetric), rhs_});
      return SymmetryView<T>::Trusted(payload, spaces,
                                      ArraySymmetry::kSymmetricPair,
                                      SymmetryLayout::kPairs);
    }
    const NDArray<T, 3> payload(Values(part), shape_);
    return SymmetryView<T>(payload, spaces);
  }
  bool PairJ() const {
    return std::is_arithmetic_v<T> && !InCoreS8() &&
           plan_.Algorithm() == JKAlgorithm::kInCore && plan_.RealCoulomb();
  }
  bool InCoreS8() const {
    return stream_s8_;
  }
  template <class Function>
  auto DispatchRHS(Function&& function) {
    switch (rhs_) {
      case 1:
        return function.template operator()<1>();
      case 2:
        return function.template operator()<2>();
      case 3:
        return function.template operator()<3>();
      case 4:
        return function.template operator()<4>();
      default:
        return function.template operator()<0>();
    }
  }
  // Direct binds the private buffers once, with fixed or dynamic RHS count.
  // The stored-s8 loop stays fused to preserve its measured Clang fast path.
  template <std::size_t count>
  auto CoulombAccumulator(bool with_j, bool with_k) {
    const auto d = Values(0), j = Values(1), k = Values(2);
    const auto n = shape_[0], rhs = rhs_;
    return [=](std::size_t p, std::size_t q, std::size_t r, std::size_t s,
               A value) {
      const auto lanes = count ? count : rhs;
      const bool exchange = p != r || q != s;
      const auto offset = [&](std::size_t a, std::size_t b) {
        return (a * n + b) * lanes;
      };
      if (with_j) {
        for (std::size_t h = 0; h < lanes; ++h) {
          j[offset(p, q) + h] += value * (d[offset(s, r) + h] +
                                          (r != s ? d[offset(r, s) + h] : T{}));
          if (exchange) {
            j[offset(r, s) + h] +=
                value *
                (d[offset(q, p) + h] + (p != q ? d[offset(p, q) + h] : T{}));
          }
        }
      }
      if (with_k) {
        const auto add = [&](std::size_t a, std::size_t b, std::size_t c,
                             std::size_t e) {
          for (std::size_t h = 0; h < lanes; ++h) {
            k[offset(a, b) + h] += value * d[offset(c, e) + h];
          }
        };
        add(p, s, q, r);
        if (p != q) {
          add(q, s, p, r);
        }
        if (r != s) {
          add(p, r, q, s);
        }
        if (p != q && r != s) {
          add(q, r, p, s);
        }
        if (exchange) {
          add(r, q, s, p);
          if (r != s) {
            add(s, q, r, p);
          }
          if (p != q) {
            add(r, p, s, q);
          }
          if (p != q && r != s) {
            add(s, p, r, q);
          }
        }
      }
    };
  }
  // Small density batches stream each distinct real-Coulomb orbit once.
  // All public layouts are packed into the private buffers before entry.
  template <std::size_t count>
  void ContractS8(bool with_j, bool with_k) {
    const auto d = Values(0), j = Values(1), k = Values(2);
    if (with_j) {
      std::ranges::fill(j, T{});
    }
    if (with_k) {
      std::ranges::fill(k, T{});
    }
    const auto view = plan_.IntegralView();
    const auto* eri = view.Payload().data();
    const auto n = shape_[0];
    std::size_t address = 0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q <= p; ++q) {
        for (std::size_t r = 0; r <= p; ++r) {
          for (std::size_t s = 0; s <= (r == p ? q : r); ++s) {
            const auto value = eri[address++];
            const bool exchange = p != r || q != s;
            const auto offset = [&](std::size_t a, std::size_t b) {
              return (a * n + b) * count;
            };
            if (with_j) {
              for (std::size_t h = 0; h < count; ++h) {
                j[offset(p, q) + h] +=
                    value * (d[offset(s, r) + h] +
                             (r != s ? d[offset(r, s) + h] : T{}));
                if (exchange) {
                  j[offset(r, s) + h] +=
                      value * (d[offset(q, p) + h] +
                               (p != q ? d[offset(p, q) + h] : T{}));
                }
              }
            }
            if (with_k) {
              const auto add = [&](std::size_t a, std::size_t b, std::size_t c,
                                   std::size_t e) {
                for (std::size_t h = 0; h < count; ++h) {
                  k[offset(a, b) + h] += value * d[offset(c, e) + h];
                }
              };
              add(p, s, q, r);
              if (p != q) {
                add(q, s, p, r);
              }
              if (r != s) {
                add(p, r, q, s);
              }
              if (p != q && r != s) {
                add(q, r, p, s);
              }
              if (exchange) {
                add(r, q, s, p);
                if (r != s) {
                  add(s, q, r, p);
                }
                if (p != q) {
                  add(r, p, s, q);
                }
                if (p != q && r != s) {
                  add(s, p, r, q);
                }
              }
            }
          }
        }
      }
    }
    // Mirror only after all later rows have added their pair-exchange terms.
    if (with_j) {
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < p; ++q) {
          for (std::size_t h = 0; h < count; ++h) {
            j[(q * n + p) * count + h] = j[(p * n + q) * count + h];
          }
        }
      }
    }
  }
  template <bool pair_exchange>
  void Add(std::array<std::size_t, 4> index, A integral, bool with_j,
           bool with_k) {
    if constexpr (pair_exchange) {
      index = {index[2], index[3], index[0], index[1]};
    }
    const auto [p, q, r, s] = index;
    const auto n = shape_[0];
    const auto d = Values(0), j = Values(1), k = Values(2);
    for (std::size_t h = 0; h < rhs_; ++h) {
      if (with_j) {
        j[(p * n + q) * rhs_ + h] += integral * d[(s * n + r) * rhs_ + h];
      }
      if (with_k) {
        k[(p * n + s) * rhs_ + h] += integral * d[(q * n + r) * rhs_ + h];
      }
    }
  }

 public:
  // The callback must not retain views or reenter this binding. Shell storage
  // keeps the plan's symmetry convention; this visitor does not expand real s8.
  template <class Consumer>
  JKReport ForEachIntegralBlock(Consumer&& consume) {
    ArrayRequire(plan_.Algorithm() == JKAlgorithm::kDirect,
                 ArrayErrorCode::kLayout);
    const auto& integrals = plan_.Integrals();
    const auto molecule = plan_.Molecule();
    const std::array inputs{molecule};
    const auto offsets =
        molecule.layout
            .ao_loc[static_cast<std::size_t>(plan_.Frame().representation)];
    for (std::size_t task = 0; task < integrals.Size(); ++task) {
      const auto quartet = integrals.ShellTask(task);
      std::array<std::size_t, 4> shape{}, first{}, shells{};
      for (std::size_t axis = 0; axis < 4; ++axis) {
        shells[axis] = quartet.axes[axis].shell;
        first[axis] = offsets[shells[axis]];
        shape[axis] = offsets[shells[axis] + 1] - first[axis];
      }
      const NDArray<A, 4> block(block_.Span(), shape);
      const std::array outputs{block.AsDynamic()};
      engine_->ComputeBatch(inputs, task, outputs);
      consume(first, shells, block.AsConst());
    }
    return {integrals.Size(), integrals.Size()};
  }

 private:
  template <std::size_t count>
  void MirrorJ() {
    const auto j = Values(1);
    const auto n = shape_[0], lanes = count ? count : rhs_;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < p; ++q) {
        for (std::size_t h = 0; h < lanes; ++h) {
          j[(q * n + p) * lanes + h] = j[(p * n + q) * lanes + h];
        }
      }
    }
  }
  template <bool pair_exchange, std::size_t count>
  JKReport Direct(bool with_j, bool with_k) {
    const auto add = CoulombAccumulator<count>(with_j, with_k);
    const bool coulomb = plan_.RealCoulomb();
    const auto report = ForEachIntegralBlock(
        [&](const auto& first, const auto& shells, NDArray<const A, 4> block) {
          const auto shape = block.shape();
          std::size_t linear = 0;
          for (std::size_t i = 0; i < shape[0]; ++i) {
            for (std::size_t j = 0; j < shape[1]; ++j) {
              for (std::size_t k = 0; k < shape[2]; ++k) {
                for (std::size_t l = 0; l < shape[3]; ++l, ++linear) {
                  const auto p = first[0] + i, q = first[1] + j,
                             r = first[2] + k, s = first[3] + l;
                  if (!coulomb) {
                    Add<pair_exchange>({p, q, r, s}, block_.Span()[linear],
                                       with_j, with_k);
                    continue;
                  }
                  if ((shells[0] == shells[1] && p < q) ||
                      (shells[2] == shells[3] && r < s) ||
                      (shells[0] == shells[2] && shells[1] == shells[3] &&
                       (p < r || (p == r && q < s)))) {
                    continue;
                  }
                  add(p, q, r, s, block_.Span()[linear]);
                }
              }
            }
          }
        });
    if (coulomb && with_j) {
      MirrorJ<count>();
    }
    return report;
  }
  const JKPlan<A>& plan_;
  std::size_t rhs_, external_bytes_ = 0;
  JKIntegralOrder order_;
  bool stream_s8_ = false;
  std::array<std::size_t, 3> shape_{};
  BudgetAllocator<true> budget_;
  Buffer<T> values_, panels_;
  Buffer<A> block_;
  std::optional<GtoEngine> engine_;
  std::optional<SymmetryEinsumPlan<T, A, T>> j_plan_, k_plan_;
};

template <class A, class T>
JKReport GetJKInto(
    JKWorkspace<A, T>& workspace,
    std::type_identity_t<std::span<const DensityView<T>>> densities,
    std::type_identity_t<std::span<const JKOutput<T>>> outputs,
    bool with_j = true, bool with_k = true,
    GtoWrite write = GtoWrite::kAssign) {
  return workspace.Compute(densities, outputs, with_j, with_k, write);
}

// Synchronous SDK scope: frame/workspace are borrowed only for consume.
// Repeated GetJKInto calls reuse the same preparation and caller-owned output.
template <class A = double, class T = A, class Consume>
void WithJK(const Mole& molecule, GtoRequest request, JKAlgorithm algorithm,
            GtoSymmetry storage, std::size_t rhs, Consume&& consume,
            EinsumExecutionPolicy execution = {},
            std::size_t byte_limit = kMaxAllocation) {
  const auto limit = std::min(byte_limit, molecule.MaxMemoryBytes());
  constexpr auto fixed = sizeof(Runtime) + sizeof(ExecutionContext);
  ArrayRequire(rhs > 0, ArrayErrorCode::kShape);
  ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    const JKPlan<A> plan(molecule.View(), request, algorithm, storage,
                         molecule.GetAllocator(), context, limit - fixed);
    JKWorkspace<A, T> workspace(plan, rhs, molecule.GetAllocator(), execution);
    std::forward<Consume>(consume)(plan.Frame(), workspace);
  }
  context.Close();
  runtime.Shutdown();
}

// A rank-four integral contracted with a matrix, without inferred symmetry.
class JKContraction {
 public:
  constexpr explicit JKContraction(std::string_view script) {
    ArrayRequire(script.size() == 11 && script[4] == ',' && script[7] == '-' &&
                     script[8] == '>',
                 ArrayErrorCode::kLayout);
    for (std::size_t i = 0; i < 4; ++i) {
      ArrayRequire((script[i] >= 'a' && script[i] <= 'z') ||
                       (script[i] >= 'A' && script[i] <= 'Z'),
                   ArrayErrorCode::kLayout);
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(script[i] != script[j], ArrayErrorCode::kLayout);
      }
    }
    std::array<bool, 4> used{};
    for (std::size_t i = 0; i < 4; ++i) {
      const auto label = script[i < 2 ? 5 + i : 7 + i];
      std::size_t axis = 0;
      while (axis < 4 && script[axis] != label) {
        ++axis;
      }
      ArrayRequire(axis < 4 && !used[axis], ArrayErrorCode::kLayout);
      used[axis] = true;
      axes_[i] = axis;
    }
  }
  constexpr const std::array<std::size_t, 4>& Axes() const {
    return axes_;
  }

 private:
  std::array<std::size_t, 4> axes_{};
};

// Bounded direct contraction. The plan retains shell pairs, never a full ERI.
// Outputs always have shape [components,nao,nao], including scalar operators.
template <class A = double, class T = A>
class JKContractionWorkspace {
 public:
  JKContractionWorkspace(MoleView molecule, GtoRequest request,
                         std::span<const JKContraction> scripts,
                         Allocator allocator,
                         std::size_t byte_limit = kMaxAllocation)
      : molecule_(molecule),
        frame_(MakeAOFrame(molecule, request.representation)),
        components_(request.components),
        limit_(std::min(byte_limit, MoleMemoryBytes(molecule.max_memory))),
        budget_(allocator, Remaining(limit_)),
        plan_(request, molecule, GtoSymmetry::kS1, budget_.GetAllocator(),
              Remaining(limit_)),
        engine_(plan_, std::span(&molecule_, 1), budget_.GetAllocator()) {
    static_assert((std::is_same_v<A, double> ||
                   std::is_same_v<A, std::complex<double>>) &&
                  (std::is_same_v<T, double> ||
                   std::is_same_v<T, std::complex<double>>) &&
                  std::is_convertible_v<A, T>);
    ArrayRequire(GtoRank(request.op) == 4 && !scripts.empty() &&
                     (request.representation == AoRepresentation::kSpinor) ==
                         std::is_same_v<A, std::complex<double>>,
                 ArrayErrorCode::kLayout);
    const auto n = frame_.dimension, square = ArrayMultiply(n, n);
    const auto offsets =
        molecule.layout
            .ao_loc[static_cast<std::size_t>(request.representation)];
    std::size_t extent = 0;
    for (std::size_t i = 1; i < offsets.size(); ++i) {
      extent = std::max(extent, offsets[i] - offsets[i - 1]);
    }
    const auto pair = ArrayMultiply(extent, extent);
    const auto block_count =
        ArrayMultiply(components_, ArrayMultiply(pair, pair));
    const auto density_count = ArrayMultiply(scripts.size(), square);
    const auto result_count = ArrayMultiply(components_, density_count);
    const auto caller =
        ArrayMultiply(ArraySizeAdd(density_count, result_count), sizeof(T));
    const auto external = plan_.ExternalMemory();
    external_bytes_ = ArraySizeAdd(external.packing_payload_bytes,
                                   external.batch_payload_bytes);
    const auto extra = ArraySizeAdd(
        ArrayMultiply(block_count, sizeof(A)),
        ArraySizeAdd(
            caller,
            ArrayMultiply(scripts.size(), sizeof(std::array<std::size_t, 4>))));
    ArrayRequire(
        ArraySizeAdd(
            budget_.Stats().live_bytes,
            ArraySizeAdd(extra, ArraySizeAdd(caller, external_bytes_))) <=
            Remaining(limit_),
        ArrayErrorCode::kWorkspace);
    scripts_ = GtoAllocate<std::array<std::size_t, 4>>(budget_.GetAllocator(),
                                                       scripts.size());
    for (std::size_t i = 0; i < scripts.size(); ++i) {
      scripts_.Span()[i] = scripts[i].Axes();
    }
    block_ = GtoAllocate<A>(budget_.GetAllocator(), block_count);
    values_ = GtoAllocate<T>(budget_.GetAllocator(),
                             ArraySizeAdd(density_count, result_count));
  }
  const AOFrame& Frame() const {
    return frame_;
  }
  std::size_t PreparedBytes() const {
    return ArraySizeAdd(sizeof(*this), ArraySizeAdd(budget_.Stats().live_bytes,
                                                    external_bytes_));
  }
  JKReport Compute(std::span<const DensityView<T>> densities,
                   std::span<const NDArray<T, 3>> outputs,
                   GtoWrite write = GtoWrite::kAssign) {
    const Timer<> timer;
    const auto n = frame_.dimension, square = ArrayMultiply(n, n),
               rhs = scripts_.Size();
    ArrayRequire(densities.size() == rhs && outputs.size() == rhs &&
                     write <= GtoWrite::kAccumulate,
                 ArrayErrorCode::kShape);
    for (const auto& d : densities) {
      ArrayRequire(d.frame == frame_ && !d.matrix.IsDistributed() &&
                       std::ranges::equal(d.matrix.shape(), std::array{n, n}) &&
                       d.symmetry <= DensitySymmetry::kHermitian,
                   ArrayErrorCode::kLayout);
      for (std::size_t i = 0; i < d.matrix.Size(); ++i) {
        const auto value = d.matrix.Read(d.matrix.LinearOffset(i));
        ArrayRequire(
            std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
            ArrayErrorCode::kNumeric);
      }
    }
    for (std::size_t i = 0; i < rhs; ++i) {
      const auto& out = outputs[i];
      ArrayRequire(
          !out.IsDistributed() && !out.IsConjugated() &&
              std::ranges::equal(out.shape(), std::array{components_, n, n}),
          ArrayErrorCode::kLayout);
      ArrayCheckOutput(out);
      CheckJKMoleculeOutput(molecule_, out);
      ArrayCheckScratch(std::span(this, 1), out);
      ArrayCheckScratch(values_.Span(), out);
      ArrayCheckScratch(block_.Span(), out);
      ArrayCheckScratch(scripts_.Span(), out);
      ArrayCheckScratch(densities, out);
      ArrayCheckScratch(outputs, out);
      for (const auto& d : densities) {
        ArrayCheckOutput(out, d.matrix);
      }
      for (std::size_t j = 0; j < i; ++j) {
        ArrayCheckOutput(out, outputs[j]);
      }
    }
    for (std::size_t h = 0; h < rhs; ++h) {
      CopyInto(
          densities[h].matrix,
          NDArray<T, 2>(values_.Span().subspan(h * square, square), {n, n}));
    }
    auto result = values_.Span().subspan(rhs * square);
    std::ranges::fill(result, T{});
    const auto add = [&](const std::array<std::size_t, 4>& index,
                         std::size_t component, A value) {
      for (std::size_t h = 0; h < rhs; ++h) {
        const auto& axes = scripts_.Span()[h];
        result[(h * components_ + component) * square + index[axes[2]] * n +
               index[axes[3]]] +=
            value *
            values_.Span()[h * square + index[axes[0]] * n + index[axes[1]]];
      }
    };
    const auto offsets =
        molecule_.layout
            .ao_loc[static_cast<std::size_t>(frame_.representation)];
    const bool coulomb = plan_.Request().op == GtoOperator::kCoulomb &&
                         frame_.representation != AoRepresentation::kSpinor;
    for (std::size_t task = 0; task < plan_.Size(); ++task) {
      const auto quartet = plan_.ShellTask(task);
      std::array<std::size_t, 5> shape{components_, 0, 0, 0, 0};
      std::array<std::size_t, 4> first{}, shells{};
      for (std::size_t a = 0; a < 4; ++a) {
        shells[a] = quartet.axes[a].shell;
        first[a] = offsets[shells[a]];
        shape[a + 1] = offsets[shells[a] + 1] - first[a];
      }
      const NDArray<A, 5> block(block_.Span(), shape);
      const auto skip = components_ > 1 ? 0U : 1U;
      const std::array target{
          NDArray<A>(block.Storage(), std::span(shape).subspan(skip),
                     std::span(block.strides()).subspan(skip))};
      engine_.ComputeBatch(std::span(&molecule_, 1), task, target);
      std::size_t linear = 0;
      for (std::size_t c = 0; c < components_; ++c)
        for (std::size_t i = 0; i < shape[1]; ++i)
          for (std::size_t j = 0; j < shape[2]; ++j)
            for (std::size_t k = 0; k < shape[3]; ++k)
              for (std::size_t l = 0; l < shape[4]; ++l, ++linear) {
                const auto p = first[0] + i, q = first[1] + j, r = first[2] + k,
                           s = first[3] + l;
                const auto value = block_.Span()[linear];
                if (!coulomb) {
                  add({p, q, r, s}, c, value);
                  continue;
                }
                if ((shells[0] == shells[1] && p < q) ||
                    (shells[2] == shells[3] && r < s) ||
                    (shells[0] == shells[2] && shells[1] == shells[3] &&
                     (p < r || (p == r && q < s)))) {
                  continue;
                }
                const std::array orbit{
                    std::array{p, q, r, s}, std::array{q, p, r, s},
                    std::array{p, q, s, r}, std::array{q, p, s, r},
                    std::array{r, s, p, q}, std::array{s, r, p, q},
                    std::array{r, s, q, p}, std::array{s, r, q, p}};
                for (std::size_t a = 0; a < orbit.size(); ++a) {
                  bool unique = true;
                  for (std::size_t b = 0; b < a; ++b) {
                    unique &= orbit[a] != orbit[b];
                  }
                  if (unique) {
                    add(orbit[a], c, value);
                  }
                }
              }
    }
    for (const auto value : result) {
      ArrayRequire(
          std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
          ArrayErrorCode::kNumeric);
    }
    for (std::size_t h = 0; h < rhs; ++h) {
      const NDArray<const T, 3> source(
          result.subspan(h * components_ * square, components_ * square),
          {components_, n, n});
      CopyInto(source, outputs[h], T{1},
               write == GtoWrite::kAssign ? T{} : T{1});
    }
    return {plan_.Size(), plan_.Size(), timer.Elapsed().wall};
  }

 private:
  static std::size_t Remaining(std::size_t limit) {
    ArrayRequire(sizeof(JKContractionWorkspace) <= limit,
                 ArrayErrorCode::kWorkspace);
    return limit - sizeof(JKContractionWorkspace);
  }
  MoleView molecule_;
  AOFrame frame_;
  std::size_t components_, limit_, external_bytes_ = 0;
  BudgetAllocator<true> budget_;
  GtoPlan plan_;
  GtoEngine engine_;
  Buffer<std::array<std::size_t, 4>> scripts_;
  Buffer<A> block_;
  Buffer<T> values_;
};

template <class A, class T>
JKReport GetJKInto(
    JKContractionWorkspace<A, T>& workspace,
    std::type_identity_t<std::span<const DensityView<T>>> densities,
    std::type_identity_t<std::span<const NDArray<T, 3>>> outputs,
    GtoWrite write = GtoWrite::kAssign) {
  return workspace.Compute(densities, outputs, write);
}

template <class A = double, class T = A, class Consume>
void WithJK(const Mole& molecule, GtoRequest request,
            std::span<const JKContraction> scripts, Consume&& consume,
            std::size_t byte_limit = kMaxAllocation) {
  JKContractionWorkspace<A, T> workspace(molecule.View(), request, scripts,
                                         molecule.GetAllocator(), byte_limit);
  std::forward<Consume>(consume)(workspace.Frame(), workspace);
}

}  // namespace autoqc
#endif
