#ifndef AUTOQC_MRCI_EXTERNAL_INTEGRALS_HPP
#define AUTOQC_MRCI_EXTERNAL_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/fitting.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "ao2mo/relativistic.hpp"
#include "ic/iteration.hpp"
#include "mcscf/reference.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wick/integrals.hpp"

namespace autoqc {

template <class Data, bool spinor>
using ICTiledExternalProgram = WickExternalLadder<Data, spinor, 106, 0>;

template <LapackScalar T>
class ICExternalLadder {
 public:
  static constexpr bool kSpinor = !std::is_same_v<T, double>;
  static constexpr auto kKind =
      kSpinor ? PairKind::kAntisymmetric : PairKind::kSymmetric;
  static constexpr auto kPanelThreshold = 48UZ;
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
      if constexpr (kSpinor) {
        // Pad just the diagonal blocks. Half the free space suffices for
        // the padding, the rest holds the trial and sigma columns.
        const auto spare = (remaining - bytes) / sizeof(T) / pairs_;
        if (pairs_ >= kPanelThreshold && spare >= 4) {
          band_ = std::min({384UZ, pairs_, spare});
          length_ = ArraySizeAdd(RowStart(pairs_ - 1), pairs_);
          columns_ = std::min(kPanelColumns,
                              (remaining / sizeof(T) - length_) / (2 * pairs_));
          work_ = AllocateSolverBuffer<T>(allocator, 2 * pairs_ * columns_);
          if (context) {
            execution_ = {context->Policy().max_threads, EinsumThreading::kAuto,
                          context->Policy().blas};
          }
        }
      }
      values_ = AllocateSolverBuffer<T>(allocator, length_);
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
    if constexpr (!kSpinor) {
      work_ = {};  // Recoupled values belong to the previous integral frame.
    }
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
            if constexpr (kSpinor) {
              if (first + k >= p - p % band_ && first + k < p) {
                values_.Data()[RowStart(first + k) + p] =
                    ArrayConjugate(data[k]);
              }
            }
          }
        });
      });
    }
  }

  // The columns are already in the final frame. Contract one external
  // index at a time and pack directly, including the spinor exchange.
  void FromFitted(MoleView mol, const AO2MOSelection<T>& ext,
                  ExecutionContext& context, BudgetAllocator<>& budget,
                  EinsumExecutionPolicy execution, double scale) {
    const auto rank = mol.coulomb->Rank(), square = ArrayMultiply(n_, n_);
    const auto work = budget.GetAllocator();
    Buffer<T> cache;
    auto copied = 0UZ;
    ForEachFittedMOBlock<false>(
        mol, std::array{ext}, 0, rank, budget, execution, &context,
        [&](const auto& slab, T) {
          if (!length_) {
            return;
          }
          auto b = slab[0];
          if (b.shape()[0] != rank) {
            if (!copied) {
              cache = GtoAllocate<T>(work, ArrayMultiply(rank, square));
            }
            std::copy_n(b.data(), b.Size(), cache.Data() + copied);
            copied += b.Size();
            if (copied != cache.Size()) {
              return;
            }
            b = NDArray<const T, 3>(cache.Span(), {rank, n_, n_});
          }
          auto rows = GtoAllocate<T>(work, ArrayMultiply(n_, square));
          Publish([&](auto p, auto q, auto emit) {
            const auto count = kSpinor ? p : p + 1;
            if (!q) {
              auto first = b.SliceAxis(1, NDArraySlice::Range(p, p + 1));
              auto second = b;
              if constexpr (kSpinor) {
                second = b.SliceAxis(1, NDArraySlice::Range(0, p));
              } else {
                first = first.SliceAxis(2, NDArraySlice::Range(0, count));
              }
              const NDArray<T, 4> out(
                  rows.Span().first(count * square),
                  {1, kSpinor ? n_ : count, kSpinor ? count : n_, n_});
              ContractFittedPairsInto(first, second, out, budget, execution,
                                      T{scale}, T{});
            }
            emit([&](auto r, auto s) {
              const auto* x = rows.Data();
              if constexpr (kSpinor) {
                return x[(r * count + q) * n_ + s] -
                       x[(s * count + q) * n_ + r];
              } else {
                return x[q * square + r * n_ + s];
              }
            });
          });
        });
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
    const auto offset = RowStart(std::max(a, b)) + std::min(a, b);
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

  void PrepareScalarLadder(Allocator allocator, ExecutionContext* context,
                           std::size_t limit, std::size_t columns)
    requires(!kSpinor)
  {
    if (!length_ || Spilled() || n_ < WickRealPairLadder::kMinOrbitals) {
      return;
    }
    if (context) {
      execution_ = {context->Policy().max_threads, EinsumThreading::kAuto,
                    context->Policy().blas};
    }
    const WickRealPairLadder plan(n_, execution_);
    const auto retained = ArraySizeAdd(values_.Bytes(), map_.Bytes());
    const auto extra = plan.Elements(ArrayProduct(std::array{columns, n_, n_}));
    if (retained > limit || extra > (limit - retained) / sizeof(T)) {
      return;
    }
    auto result = Buffer<T>::CreateForOverwrite(allocator, extra);
    if (!result) {
      return;
    }
    work_ = std::move(result.Value());
    plan.Recouple(
        [&](auto p, auto q) {
          return values_.Data()[RowStart(std::max(p, q)) + std::min(p, q)];
        },
        work_.Span());
  }

  // odd_rhs requires an explicit Wick proof, including both spectator axes.
  void Apply(NDArray<const T> in, NDArray<T> out, T alpha, T beta,
             bool odd_rhs = false) {
    ArrayRequire(
        in.Rank() == 4 && std::ranges::equal(in.shape(), out.shape()) &&
            (!odd_rhs || (kSpinor && in.shape()[2] == in.shape()[3])) &&
            in.shape()[0] == n_ && in.shape()[1] == n_ && in.IsContiguous() &&
            out.IsContiguous() && !in.IsConjugated() && !out.IsConjugated() &&
            !out.Overlaps(in) &&
            (!pairs_ || length_ || !out.Size() || alpha == T{}),
        ArrayErrorCode::kLayout);
    if constexpr (!kSpinor) {
      if (work_.Size()) {
        const WickRealPairLadder plan(n_, execution_);
        if (plan.Elements(in.Size()) <= work_.Size()) {
          plan.Apply(in, out, alpha, beta, work_.Span());
          return;
        }
      }
    }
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
        ApplyPairPanels(in.data(), out.data(), rhs, alpha,
                        odd_rhs ? in.shape()[2] : 0);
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
    if constexpr (!kSpinor) {
      if (work_.Size()) {
        profile.eri_packed_bytes = ArraySizeAdd(
            profile.eri_packed_bytes,
            ArrayMultiply(WickRealPairLadder(n_, execution_).Elements(0),
                          sizeof(T)));
      }
    }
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
  static constexpr auto kPanelColumns = 64UZ;
  std::size_t band_ = 1;
  EinsumExecutionPolicy execution_{};
  std::size_t RowStart(std::size_t p) const {
    // All prior panels have full height. The current panel can be short.
    const auto first = p - p % band_;
    return first * (first + band_) / 2 +
           (p - first) * std::min(pairs_, first + band_);
  }

  // Pack both signs of an arbitrary trial, including trials without any
  // time-reversal symmetry. Only the integral pair exchange is Hermitian.
  void ApplyPairPanels(const T* input, T* output, std::size_t rhs, T alpha,
                       std::size_t odd) {
    auto storage = work_.Span();
    const auto size = odd ? PairCount(odd, kKind) : rhs;
    for (std::size_t start = 0; start < size; start += columns_) {
      const auto width = std::min(size - start, columns_);
      std::array<std::size_t, kPanelColumns> column{}, swapped{};
      for (auto i = 0UZ; i < width; ++i) {
        if (odd) {
          const auto [a, b] = PairCoordinates(start + i, odd, kKind);
          column[i] = a * odd + b;
          swapped[i] = b * odd + a;
        } else {
          column[i] = start + i;
        }
      }
      const auto count = pairs_ * width;
      NDArray<T, 2> trial(storage.first(count), {pairs_, width});
      NDArray<T, 2> sigma(storage.last(count), {pairs_, width});
      for (std::size_t p = 0; p < pairs_; ++p) {
        const auto [a, b] = map_.Data()[p];
        const auto* ab = input + (a * n_ + b) * rhs;
        const auto* ba = input + (b * n_ + a) * rhs;
        for (std::size_t i = 0; i < width; ++i) {
          trial.data()[p * width + i] = ab[column[i]] - ba[column[i]];
        }
      }
      const auto x = trial.AsConst();
      for (auto p = 0UZ; p < pairs_; p += band_) {
        // A panel and its adjoint update disjoint rows. The diagonal
        // belongs only to the first product.
        const auto m = std::min(band_, pairs_ - p);
        const auto hi = NDArraySlice::Range(p, p + m),
                   left = NDArraySlice::Range(0, p + m);
        const NDArray<const T, 2> row(
            values_.Span().subspan(RowStart(p), m * (p + m)), {m, p + m});
        MatmulInto(execution_, row, x.SliceAxis(0, left),
                   sigma.SliceAxis(0, hi), {}, alpha);
        if (p) {
          const auto lo = NDArraySlice::Range(0, p);
          MatmulInto(execution_, row.SliceAxis(1, lo).Adjoint(),
                     x.SliceAxis(0, hi), sigma.SliceAxis(0, lo), {}, alpha,
                     T{1});
        }
      }
      for (std::size_t p = 0; p < pairs_; ++p) {
        const auto [a, b] = map_.Data()[p];
        auto* ab = output + (a * n_ + b) * rhs;
        auto* ba = output + (b * n_ + a) * rhs;
        for (std::size_t i = 0; i < width; ++i) {
          const auto v = sigma.data()[p * width + i];
          ab[column[i]] += v;
          ba[column[i]] -= v;
          if (odd) {
            ab[swapped[i]] -= v;
            ba[swapped[i]] += v;
          }
        }
      }
    }
  }

  template <class F>
  void ForRow(std::size_t p, bool read, F&& fn) {
    const auto first = RowStart(p);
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
    ExecutionContext& context, std::size_t limit, double scale = 1.) {
  const auto& mol = reference.Molecule();
  const bool fitted = mol.View().coulomb != nullptr;
  const auto frame = MakeAOFrame(mol.View(), AoRepresentation::kSpherical);
  const auto nao = frame.dimension, rows = mo.shape()[0], ne = columns.size();
  BudgetAllocator<> budget(allocator, limit);
  const auto origin = budget.GetAllocator();
  const auto n2 = ArrayMultiply(ne, ne),
             pairs = PairCount(nao, PairKind::kSymmetric);
  Buffer<double> ao;
  if (!fitted) {
    ao = MCSCFPrepareSphericalCoulomb(mol, backend, pairs, budget, context);
  }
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
    const auto transform = [&](auto&& apply) {
      auto rotated = AllocateSolverBuffer<T>(origin, c.Size());
      NDArray<T, 2> out(rotated.Span(), {rows, ne});
      apply(out);
      coefficients = std::move(rotated);
      c = NDArray<T, 2>(coefficients.Span(), {rows, ne});
    };
    if (!rotation.empty()) {
      transform([&](auto out) {
        const NDArray<const T, 2> rot(rotation, {ne, ne});
        auto work = AllocateSolverBuffer<T>(
            origin, MatmulWorkspace(c.AsConst(), rot, out));
        MatmulInto(c.AsConst(), rot, out, work.Span());
      });
    }
    if constexpr (ICExternalLadder<T>::kSpinor) {
      ArrayRequire(rows == reference.Frame().dimension &&
                       (fitted || rows == ArrayMultiply(2, nao)),
                   ArrayErrorCode::kShape);
      if (!fitted) {
        transform([&](auto out) {
          GtoSpinorTransform(mol.View(), origin).ApplyInto(c.AsConst(), out);
        });
      }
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
  if (fitted && mol.View().coulomb->Rank()) {
    try {
      destination.FromFitted(
          mol.View(),
          AO2MOSelection<T>{
              reference.Frame(), {reference.Identity(), 1}, c, all},
          context, budget, execution, scale);
      return;
    } catch (const ArrayError& error) {
      // Fall back collectively to the bounded one-pair transformation.
      if (error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
    }
  }
  destination.Publish([&](std::size_t p, std::size_t q, auto emit) {
    const auto owner = as<int>(PairIndex(p, q, ICExternalLadder<T>::kKind) %
                               as<std::size_t>(context.Size()));
    CollectivePhase(context, [&] {
      if (context.Rank() != owner) {
        return;
      }
      const auto select = [&](auto coeff, auto which) {
        return AO2MOSelection<T>{fitted ? reference.Frame() : frame,
                                 {reference.Identity(), 1},
                                 coeff,
                                 which,
                                 0};
      };
      const auto one = all.subspan(p, 1), two = all.subspan(q, 1);
      if (fitted) {
        // Keep native spinors and request only the pair row consumed below.
        constexpr bool spinor = ICExternalLadder<T>::kSpinor;
        const auto req =
            GeneralAO2MO(select(c, one), select(c, spinor ? all : two),
                         select(c, spinor ? two : all), select(c, all));
        AO2MOFittedInto(mol.View(), req,
                        NDArray<T, 4>(block.Span(), req.Shape()), origin,
                        budget.AvailableBytes(), execution);
      } else if constexpr (ICExternalLadder<T>::kSpinor) {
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
          return scale * (block.Data()[r * ne + s] - block.Data()[s * ne + r]);
        } else {
          return scale * block.Data()[r * ne + s];
        }
      });
    });
  });
}

}  // namespace autoqc
#endif  // AUTOQC_MRCI_EXTERNAL_INTEGRALS_HPP
