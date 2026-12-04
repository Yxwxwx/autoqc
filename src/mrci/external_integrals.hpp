#ifndef AUTOQC_MRCI_EXTERNAL_INTEGRALS_HPP
#define AUTOQC_MRCI_EXTERNAL_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "ao2mo/relativistic.hpp"
#include "ic/iteration.hpp"
#include "mcscf/integrals.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "scf/iteration.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// The EEEE node maps the first two external axes of its right operand onto
// the first two axes of its output. All other Wick nodes and factors survive.
template <class Data, bool spinor>
struct ICTiledExternalProgram : Data {
  static constexpr auto kIntegral = as<std::size_t>(
      std::ranges::find(Data::bindings, 106UZ) - Data::bindings.begin());
  static_assert(as<std::size_t>(kIntegral) < Data::kLeaves);
  static constexpr bool ExternalStep(std::size_t i) {
    return Data::steps[i].inputs[0] == kIntegral;
  }
  // Generated Wick program descriptors use these three field names.
  // NOLINTBEGIN(readability-identifier-naming)
  static constexpr auto bindings = [] {
    auto b = Data::bindings;
    b[kIntegral] = 0;  // Scalar shape witness; no four-index payload is bound.
    return b;
  }();
  static constexpr auto slots = [] {
    auto s = Data::slots;
    s[kIntegral] = {};
    for (const auto& slot : s) {
      for (std::size_t i = 0; i < slot.arity; ++i) {
        ArrayRequire(slot.witnesses[i].first != kIntegral,
                     ArrayErrorCode::kLayout);
      }
    }
    return s;
  }();
  static constexpr auto steps = [] {
    auto result = Data::steps;
    for (auto& step : result) {
      ArrayRequire(step.inputs[1] != kIntegral, ArrayErrorCode::kLayout);
      if (step.inputs[0] != kIntegral) {
        continue;
      }
      ArrayRequire(step.ranks == std::array{4UZ, 4UZ} &&
                       step.output_rank == 4 && !step.conjugates[0] &&
                       !step.conjugates[1],
                   ArrayErrorCode::kLayout);
      constexpr std::array<std::size_t, 2> free =
          spinor ? std::array{0UZ, 1UZ} : std::array{1UZ, 3UZ};
      constexpr std::array<std::size_t, 2> sum =
          spinor ? std::array{2UZ, 3UZ} : std::array{0UZ, 2UZ};
      for (std::size_t i = 0; i < 2; ++i) {
        ArrayRequire(step.free_labels[i] == step.labels[free[i]] &&
                         step.labels[4 + i] == step.labels[sum[i]] &&
                         step.free_labels[2 + i] == step.labels[6 + i],
                     ArrayErrorCode::kLayout);
      }
      step.inputs = {step.inputs[1], Data::kLeaves};
      step.ranks[1] = 0;
      step.labels = step.free_labels;
    }
    return result;
  }();
  // NOLINTEND(readability-identifier-naming)
};

template <LapackScalar T>
class ICExternalLadder {
 public:
  static constexpr bool kSpinor = !std::is_same_v<T, double>;
  static constexpr auto kKind =
      kSpinor ? PairKind::kAntisymmetric : PairKind::kSymmetric;
  ICExternalLadder(std::size_t n, Allocator allocator,
                   ExecutionContext* context, const ICIterationOptions& options,
                   std::size_t limit, bool retain_rows = true)
      : n_(n),
        pairs_(PairCount(n, kKind)),
        length_(retain_rows ? PairCount(pairs_, PairKind::kSymmetric) : 0) {
    const auto map_bytes =
        ArrayMultiply(pairs_, sizeof(std::array<std::size_t, 2>));
    ArrayRequire(
        map_bytes <= limit && (!length_ || sizeof(T) <= limit - map_bytes),
        ArrayErrorCode::kWorkspace);
    map_ = AllocateSolverBuffer<std::array<std::size_t, 2>>(allocator, pairs_);
    for (std::size_t p = 0; p < pairs_; ++p) {
      map_.Data()[p] = PairCoordinates(p, n, kKind);
    }
    if (!length_) {
      return;
    }
    const auto remaining = limit - map_bytes;
    const auto bytes = ArrayMultiply(length_, sizeof(T));
    const bool disk =
        options.storage == ICStorage::kOutOfCore || bytes > remaining;
    if (!disk) {
      values_ = AllocateSolverBuffer<T>(allocator, length_);
      if constexpr (kSpinor) {
        // Keep the row kernel available whenever the payload exhausts the
        // budget.
        if (pairs_ >= kTile) {
          const auto room = (remaining - bytes) / sizeof(T);
          if (room > kTile * kTile) {
            columns_ = std::min(64UZ, (room - kTile * kTile) / (2 * pairs_));
            if (columns_) {
              work_ = AllocateSolverBuffer<T>(
                  allocator, kTile * kTile + 2 * pairs_ * columns_);
            }
          }
        }
      }
      return;
    }
    ArrayRequire(options.storage != ICStorage::kInCore,
                 ArrayErrorCode::kWorkspace);
#if defined(AUTOQC_USE_HDF5)
    const auto wire = sizeof(T) * (kStorageComplex<T> ? 2UZ : 1UZ);
    ArrayRequire(remaining >= wire + sizeof(T), ArrayErrorCode::kWorkspace);
    const auto stage =
        std::min({pairs_, 4096UZ, (remaining - wire) / sizeof(T)});
    panel_ = AllocateSolverBuffer<T>(allocator, stage);
    rows_.emplace(context, allocator, options.scratch_dir, 1, length_,
                  std::min({64UZ << 10, remaining - panel_.Span().size_bytes(),
                            ArrayMultiply(stage, wire)}));
#else
    (void)context;
    throw ArrayError(ArrayErrorCode::kBackend);
#endif
  }
  template <class Produce>
  void Publish(Produce&& produce) {
    for (std::size_t p = 0; p < pairs_; ++p) {
      const auto [a, b] = map_.Data()[p];
      produce(a, b, [&](auto&& value) {
        if (!length_) {
          return;
        }
        ForRow(p, false, [&](std::size_t first, std::span<T> data) {
          for (std::size_t k = 0; k < data.size(); ++k) {
            const auto [c, d] = map_.Data()[first + k];
            data[k] = value(c, d);
          }
        });
      });
    }
  }

  void FromDense(NDArray<const T, 4> raw, std::span<const T> rotation,
                 Allocator allocator) {
    ArrayRequire(raw.IsContiguous() && !raw.IsConjugated(),
                 ArrayErrorCode::kLayout);
    if (rotation.empty()) {
      Publish([&](auto a, auto b, auto emit) {
        emit([&](auto c, auto d) { return raw.At({a, b, c, d}); });
      });
      return;
    }
    const auto n2 = ArrayMultiply(n_, n_);
    const NDArray<const T, 2> u(rotation, {n_, n_});
    auto buf = AllocateSolverBuffer<T>(allocator, ArrayMultiply(3, n2));
    auto left = NDArray<T, 2>(buf.Span().first(n2), {1, n2});
    auto right = NDArray<T, 2>(buf.Span().subspan(n2, n2), {n_, n_});
    auto tmp = NDArray<T, 2>(buf.Span().last(n2), {n_, n_});
    const auto g = raw.template Reshape<2>({n2, n2});
    Publish([&](auto a, auto b, auto emit) {
      for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t j = 0; j < n_; ++j) {
          left.data()[i * n_ + j] = ArrayConjugate(u.At({i, a}) * u.At({j, b}));
        }
      }
      MatmulInto(left.AsConst(), g, right.template Reshape<2>({1, n2}));
      MatmulInto(right.AsConst(), u, tmp);
      MatmulInto(u.TransposeView({1, 0}), tmp.AsConst(), right);
      emit([&](auto c, auto d) { return right.At({c, d}); });
    });
  }

  // Complementary operators need individual ERIs in arbitrary pair order.
  // A spilled ladder borrows its existing staging panel on the I/O owner.
  T ReadValue(std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
    ArrayRequire(std::max({p, q, r, s}) < n_, ArrayErrorCode::kBounds);
    if constexpr (kSpinor) {
      if (p == q || r == s) {
        return {};
      }
    }
    const auto a = PairIndex(std::max(p, q), std::min(p, q), kKind);
    const auto b = PairIndex(std::max(r, s), std::min(r, s), kKind);
    const auto offset =
        PairIndex(std::max(a, b), std::min(a, b), PairKind::kSymmetric);
    ArrayRequire(offset < length_, ArrayErrorCode::kBounds);
    T value{};
#if defined(AUTOQC_USE_HDF5)
    if (rows_) {
      const auto first = offset - offset % panel_.Size();
      if (first != cached_panel_) {
        rows_->Read(
            0, first,
            panel_.Span().first(std::min(panel_.Size(), length_ - first)));
        cached_panel_ = first;
      }
      value = panel_.Data()[offset - first];
    } else
#endif
    {
      value = values_.Data()[offset];
    }
    if constexpr (kSpinor) {
      if (a < b) {
        value = ArrayConjugate(value);
      }
      if ((p < q) != (r < s)) {
        value = -value;
      }
    }
    return value;
  }

  void Apply(NDArray<const T> in, NDArray<T> out, T alpha, T beta) {
    ArrayRequire(
        in.Rank() == 4 && std::ranges::equal(in.shape(), out.shape()) &&
            in.shape()[0] == n_ && in.shape()[1] == n_ && in.IsContiguous() &&
            out.IsContiguous() && !in.IsConjugated() && !out.IsConjugated() &&
            !out.Overlaps(in) &&
            (!pairs_ || length_ || !out.Size() || alpha == T{}),
        ArrayErrorCode::kLayout);
    if (beta == T{}) {
      FillInto(out, T{});
    } else if (beta != T{1}) {
      for (auto& v : std::span(out.data(), out.Size())) {
        v *= beta;
      }
    }
    if (alpha == T{} || !out.Size()) {
      return;
    }
    const auto rhs = ArrayMultiply(in.shape()[2], in.shape()[3]);
    if constexpr (kSpinor) {
      if (columns_) {
        ApplyPairPanels(in.data(), out.data(), rhs, alpha);
        return;
      }
    }
    const auto add = [&](auto a, auto b, auto c, auto d, T w) {
      auto* y = out.data() + (a * n_ + b) * rhs;
      const auto* x = in.data() + (c * n_ + d) * rhs;
      for (std::size_t i = 0; i < rhs; ++i) {
        y[i] += w * x[i];
      }
    };
    auto contribute = [&](auto a, auto b, auto c, auto d, T w) {
      if constexpr (kSpinor) {
        add(a, b, c, d, w);
        add(b, a, c, d, -w);
        add(a, b, d, c, -w);
        add(b, a, d, c, w);
      } else {
        add(b, d, a, c, w);
        if (a != b) {
          add(a, d, b, c, w);
        }
        if (c != d) {
          add(b, c, a, d, w);
        }
        if (a != b && c != d) {
          add(a, c, b, d, w);
        }
      }
    };
    for (std::size_t p = 0; p < pairs_; ++p) {
      const auto [a, b] = map_.Data()[p];
      ForRow(p, true, [&](std::size_t first, std::span<T> row) {
        for (std::size_t i = 0; i < row.size(); ++i) {
          const auto q = first + i;
          const auto [c, d] = map_.Data()[q];
          contribute(a, b, c, d, alpha * row[i]);
          if (p != q) {
            contribute(c, d, a, b, alpha * ArrayConjugate(row[i]));
          }
        }
      });
    }
  }
  void Finish(ICIterationProfile& profile) {
    profile.eri_packed_bytes = ArrayMultiply(length_, sizeof(T));
#if defined(AUTOQC_USE_HDF5)
    if (rows_) {
      profile.eri_read_bytes = rows_->Stats().read_bytes;
      profile.eri_written_bytes = rows_->Stats().written_bytes;
      rows_->Finish();
    }
#endif
  }

  bool Spilled() const noexcept {
#if defined(AUTOQC_USE_HDF5)
    return rows_.has_value();
#else
    return false;
#endif
  }

 private:
  static constexpr std::size_t kTile = 48;

  // Pack both signs of an arbitrary trial, including trials without any
  // time-reversal symmetry. Only the integral pair exchange is Hermitian.
  void ApplyPairPanels(const T* input, T* output, std::size_t rhs, T alpha) {
    auto storage = work_.Span();
    for (std::size_t start = 0; start < rhs; start += columns_) {
      const auto width = std::min(rhs - start, columns_);
      const auto count = pairs_ * width;
      NDArray<T, 2> trial(storage.subspan(kTile * kTile, count),
                          {pairs_, width});
      NDArray<T, 2> sigma(storage.last(count), {pairs_, width});
      for (std::size_t p = 0; p < pairs_; ++p) {
        const auto [a, b] = map_.Data()[p];
        const auto* ab = input + (a * n_ + b) * rhs + start;
        const auto* ba = input + (b * n_ + a) * rhs + start;
        for (std::size_t i = 0; i < width; ++i) {
          trial.data()[p * width + i] = ab[i] - ba[i];
        }
      }
      for (std::size_t p = 0; p < pairs_; p += kTile) {
        const auto m = std::min(kTile, pairs_ - p);
        auto y = sigma.SliceAxis(0, NDArraySlice::Range(p, p + m));
        for (std::size_t q = 0; q < pairs_; q += kTile) {
          const auto n = std::min(kTile, pairs_ - q);
          NDArray<T, 2> tile(storage.first(m * n), {m, n});
          for (std::size_t i = 0; i < m; ++i) {
            const auto a = p + i;
            for (std::size_t j = 0; j < n; ++j) {
              const auto b = q + j;
              tile.data()[i * n + j] =
                  a >= b ? values_.Data()[a * (a + 1) / 2 + b]
                         : ArrayConjugate(values_.Data()[b * (b + 1) / 2 + a]);
            }
          }
          const auto x =
              trial.AsConst().SliceAxis(0, NDArraySlice::Range(q, q + n));
          MatmulInto(tile.AsConst(), x, y, {}, alpha, q ? T{1} : T{});
        }
      }
      for (std::size_t p = 0; p < pairs_; ++p) {
        const auto [a, b] = map_.Data()[p];
        auto* ab = output + (a * n_ + b) * rhs + start;
        auto* ba = output + (b * n_ + a) * rhs + start;
        for (std::size_t i = 0; i < width; ++i) {
          ab[i] += sigma.data()[p * width + i];
          ba[i] -= sigma.data()[p * width + i];
        }
      }
    }
  }

  template <class F>
  void ForRow(std::size_t p, bool read, F&& fn) {
    const auto first = PairCount(p, PairKind::kSymmetric);
#if defined(AUTOQC_USE_HDF5)
    if (rows_) {
      cached_panel_ = kMaxAllocation;
      for (std::size_t k = 0; k <= p;) {
        auto segment = panel_.Span().first(std::min(panel_.Size(), p + 1 - k));
        if (read) {
          rows_->Read(0, first + k, segment);
        }
        fn(k, segment);
        if (!read) {
          rows_->Write(0, first + k, segment);
        }
        k += segment.size();
      }
      return;
    }
#else
    (void)read;
#endif
    fn(0, values_.Span().subspan(first, p + 1));
  }
  std::size_t n_, pairs_, length_;
  Buffer<std::array<std::size_t, 2>> map_;
  Buffer<T> values_, panel_, work_;
  std::size_t columns_ = 0;
#if defined(AUTOQC_USE_HDF5)
  std::optional<ICIterationRows<T>> rows_;
  std::size_t cached_panel_ = kMaxAllocation;
#endif
};

// Select/rotate just the external MO columns before publishing final-frame
// pair rows. The scalar AO pair matrix is shared by all row transformations.
template <LapackScalar T>
void MRCIPublishMolecularExternal(
    ICExternalLadder<T>& destination, const SCFResult<T>& reference,
    NDArray<const T, 2> mo, std::span<const std::size_t> columns,
    std::span<const T> rotation, GtoBackend backend, Allocator allocator,
    ExecutionContext& context, std::size_t limit) {
  const auto& mol = reference.Molecule();
  const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
  const auto nao = frame.dimension, rows = mo.shape()[0], ne = columns.size();
  BudgetAllocator<> budget(allocator, limit);
  const auto origin = budget.GetAllocator();
  const auto n2 = ArrayMultiply(ne, ne),
             pairs = PairCount(nao, PairKind::kSymmetric);
  auto ao = MCSCFPrepareSphericalCoulomb(mol, backend, pairs, budget, context);
  Buffer<T> coefficients, block;
  Buffer<std::size_t> ids;
  CollectivePhase(context, [&] {
    coefficients = AllocateSolverBuffer<T>(origin, ArrayMultiply(rows, ne));
    NDArray<T, 2> c(coefficients.Span(), {rows, ne});
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < ne; ++j) {
        c.At({i, j}) = mo.At({i, columns[j]});
      }
    }
    const auto transform = [&](auto left, auto right) {
      auto rotated = AllocateSolverBuffer<T>(origin, c.Size());
      NDArray<T, 2> out(rotated.Span(), {rows, ne});
      auto work =
          AllocateSolverBuffer<T>(origin, MatmulWorkspace(left, right, out));
      MatmulInto(left, right, out, work.Span());
      coefficients = std::move(rotated);
      c = NDArray<T, 2>(coefficients.Span(), {rows, ne});
    };
    if (!rotation.empty()) {
      transform(c.AsConst(), NDArray<const T, 2>(rotation, {ne, ne}));
    }
    if constexpr (ICExternalLadder<T>::kSpinor) {
      ArrayRequire(rows == ArrayMultiply(2, nao), ArrayErrorCode::kShape);
      auto angles = AllocateSolverBuffer<T>(origin, ArrayMultiply(rows, rows));
      const NDArray<T, 2> angular(angles.Span(), {rows, rows});
      GtoMolecularSpinorTransformInto(mol.View(), angular, origin);
      transform(angular.AsConst(), c.AsConst());
    }
    block = AllocateSolverBuffer<T>(origin, n2);
    ids = AllocateSolverBuffer<std::size_t>(origin, ne);
    for (std::size_t i = 0; i < ne; ++i) {
      ids.Data()[i] = i;
    }
  });
  const NDArray<const T, 2> c(coefficients.Span(), {rows, ne});
  const auto all = std::as_const(ids).Span();
  const EinsumExecutionPolicy execution{context.Policy().max_threads,
                                        EinsumThreading::kAuto,
                                        context.Policy().blas};
  destination.Publish([&](std::size_t p, std::size_t q, auto emit) {
    const auto owner = as<int>(PairIndex(p, q, ICExternalLadder<T>::kKind) %
                               as<std::size_t>(context.Size()));
    CollectivePhase(context, [&] {
      if (context.Rank() != owner) {
        return;
      }
      const auto select = [&](auto coeff, auto which) {
        return AO2MOSelection<T>{
            frame, {reference.Identity(), 1}, coeff, which, 0};
      };
      const auto one = all.subspan(p, 1), two = all.subspan(q, 1);
      if constexpr (ICExternalLadder<T>::kSpinor) {
        auto request = [&](std::size_t start) {
          const auto coeff =
              c.SliceAxis(0, NDArraySlice::Range(start, start + nao));
          return GeneralAO2MO(select(coeff, one), select(coeff, all),
                              select(coeff, two), select(coeff, all));
        };
        AO2MOSpinorWorkspace ws(frame, request(0), request(nao), origin,
                                budget.AvailableBytes(), AO2MOPacking::kS4);
        ws.ExecuteInto(NDArray<const double, 2>(ao.Span(), {pairs, pairs}),
                       NDArray<T, 4>(block.Span(), {1, ne, 1, ne}), execution);
      } else {
        const auto source = AO2MORealPackedWorkspace::Source::Trusted(
            NDArray<const double, 1>(ao.Span(), {ao.Size()}),
            {frame, frame, frame, frame}, {frame.identity, 1});
        const auto req = GeneralAO2MO(select(c, one), select(c, two),
                                      select(c, all), select(c, all));
        AO2MORealPackedWorkspace ws(source, req, origin,
                                    budget.AvailableBytes(), 1, execution);
        ws.ExecuteInto(source,
                       NDArray<double, 4>(block.Span(), {1, 1, ne, ne}));
      }
    });
    if (context.Size() > 1) {
      context.Broadcast(block.Span(), owner);
    }
    CollectivePhase(context, [&] {
      emit([&](std::size_t r, std::size_t s) {
        if constexpr (ICExternalLadder<T>::kSpinor) {
          return block.Data()[r * ne + s] - block.Data()[s * ne + r];
        } else {
          return block.Data()[r * ne + s];
        }
      });
    });
  });
}

}  // namespace autoqc
#endif  // AUTOQC_MRCI_EXTERNAL_INTEGRALS_HPP
