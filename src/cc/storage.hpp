#ifndef AUTOQC_CC_STORAGE_HPP
#define AUTOQC_CC_STORAGE_HPP

#include "ao2mo/plan.hpp"
#include "cc/cc.hpp"
#include "cc/iteration.hpp"
#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/ndarray.hpp"
#include "utils/resources.hpp"
#include "utils/storage.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

#if defined(AUTOQC_USE_HDF5)
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <optional>
#include <span>

#include "ao2mo/storage.hpp"
#include "utils/scratch.hpp"

namespace autoqc {

class RCCSDDiskIntegrals {
  template <class>
  friend class CCSDMethod;

  explicit RCCSDDiskIntegrals(ScratchSession& scratch) : scratch_(scratch) {
    auto& context = scratch_.Context();
    context.Require(
        context.Size() == 1 && scratch_.Scope() == StorageScope::kRankLocal,
        ArrayErrorCode::kLayout);
  }

  std::size_t ContextAvailableBytes() const {
    return process_->AvailableBytes(scratch_.Context().MemoryLimit());
  }

  void Prepare(const Mole& molecule, GtoBackend backend,
               const AO2MORequest<double, double, double, double>& request,
               std::size_t no, std::size_t nv, double scale,
               const std::array<NDArray<double, 4>, 16>& fields,
               std::size_t solver_bytes, BudgetAllocator<>& phase,
               EinsumExecutionPolicy execution, CCSDReport& report) {
    const auto frame = std::get<0>(request.coefficients).frame;
    ArrayRequire(frame.representation == AoRepresentation::kSpherical,
                 ArrayErrorCode::kLayout);
    auto& context = scratch_.Context();
    const auto owner = molecule.ResourceOwner();
    const auto limit = [&] {
      return std::min({phase.AvailableBytes(), owner->AvailableBytes(),
                       ContextAvailableBytes()});
    };
    const auto pairs = PairCount(nv, PairKind::kSymmetric);
    const auto active = ArraySizeAdd(no, nv);
    const auto allocator = phase.GetAllocator();
    const auto solve_limit = limit();
    const auto ladder_bytes =
        ArrayMultiply(LadderElements(no, nv), sizeof(double));
    const auto fixed_solver = ArraySizeAdd(solver_bytes, ladder_bytes);
    ArrayRequire(solve_limit >= fixed_solver, ArrayErrorCode::kWorkspace);

    GtoRequest source(backend, GtoOperator::kCoulomb, frame.representation);
    source.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan plan(source, molecule.View(), GtoSymmetry::kS1, allocator,
                       limit());
    const std::array requests{request};
    using Transform = AO2MOGtoOutcoreWorkspace<double>;
    const auto half_rows = PairCount(active, PairKind::kSymmetric);
    const auto half_pairs = PairCount(frame.dimension, PairKind::kSymmetric);
    const auto pair_bytes = ArrayMultiply(pairs, sizeof(double));
    const auto half_row_bytes = ArrayMultiply(half_pairs, sizeof(double));
    const auto half_bytes = ArrayMultiply(half_rows, half_row_bytes);
    const auto virtual_bytes = ArrayMultiply(pairs, pair_bytes);
    const auto prep_limit = limit();
    const auto prep_disk = ArraySizeAdd(FileBytes(), TransferBytes(pairs));
    const auto read_bytes = TransferBytes(PanelElements(pairs));
    const auto reload_bytes = ArraySizeAdd(FileBytes(), read_bytes);
    const auto solve_disk = ArraySizeAdd(
        reload_bytes, ArrayMultiply(PanelElements(pairs), sizeof(double)));
    const bool reload_all =
        virtual_bytes <= solve_limit - fixed_solver &&
        ArraySizeAdd(ladder_bytes, reload_bytes) <= solve_limit - virtual_bytes;
    auto options = kOptions;
    options.row_tile = std::min(options.row_tile, half_rows);
    const std::array full{pairs, half_rows};
    std::array<std::size_t, 2> kept{};
    std::optional<Transform::Layout> selected;
    for (;;) {
      // Narrow ket batches before AO panels, which would repeat integrals.
      for (auto batch = options;; batch.row_tile /= 2) {
        for (const bool half_disk : {false, true}) {
          batch.allow_spill = half_disk;
          const auto layout =
              Transform::Query(context, plan, molecule.View(), requests, batch);
          const auto prep = ArraySizeAdd(
              ArraySizeAdd(layout.controlled_bytes, layout.external_bytes),
              half_disk ? sizeof(ScratchPath) : 0UZ);
          for (const bool virtual_disk : {false, true}) {
            const auto prepare =
                ArraySizeAdd(ArraySizeAdd(prep, virtual_disk ? prep_disk : 0UZ),
                             half_disk ? 0UZ : half_bytes);
            const auto solve = ArraySizeAdd(
                fixed_solver, virtual_disk && !reload_all ? solve_disk : 0UZ);
            if (prepare > prep_limit || solve > solve_limit) {
              continue;
            }
            const auto virtual_kept = std::min(
                pairs, std::min(prep_limit - prepare, solve_limit - solve) /
                           pair_bytes);
            const auto half_kept =
                half_disk ? std::min(half_rows, (prep_limit - prepare -
                                                 virtual_kept * pair_bytes) /
                                                    half_row_bytes)
                          : half_rows;
            if (virtual_disk != (virtual_kept < pairs) ||
                half_disk != (half_kept < half_rows)) {
              continue;
            }
            const std::array candidate{virtual_kept, half_kept};
            if (!selected || candidate > kept) {
              kept = candidate;
              selected = layout;
            }
          }
          if (kept == full) {
            break;
          }
        }
        if (kept == full || batch.row_tile == 1) {
          break;
        }
      }
      if (selected) {
        break;
      }
      ArrayRequire(options.tile > 1 || options.ao_panel > 1,
                   ArrayErrorCode::kWorkspace);
      options.tile = std::max(1UZ, options.tile / 2);
      options.ao_panel = std::max(1UZ, options.ao_panel / 2);
    }
    const auto [virtual_kept, half_kept] = kept;
    const auto virtual_spill = pairs - virtual_kept;
    const auto half_spill = half_rows - half_kept;
    resident_rows_ = virtual_kept;
    solve_rows_ = virtual_spill && !reload_all
                      ? (solve_limit - fixed_solver - solve_disk) / pair_bytes
                      : pairs;
    auto preparation_external = owner->ReserveExternalBytes(
        ArraySizeAdd(ArraySizeAdd(selected->external_bytes, sizeof(Transform)),
                     virtual_spill ? CacheBytes() : 0UZ));
    Transform transform(context, plan, molecule.View(), requests, allocator,
                        prep_limit, selected->options, 0, 0, execution);
    std::optional<IOPlan<double, 2>> output_io;
    if (virtual_spill) {
      output_io.emplace(allocator, TransferBytes(pairs));
    }
    virtual_memory_ =
        GtoAllocate<double>(allocator, ArrayMultiply(resident_rows_, pairs));
    auto half_memory =
        GtoAllocate<double>(allocator, ArrayMultiply(half_kept, half_pairs));
    const auto half =
        half_spill ? scratch_.Register("rccsd_half") : ScratchFileId{};
    report.integral_resident_bytes =
        ArraySizeAdd(virtual_memory_.Bytes(), half_memory.Bytes());
    report.integral_virtual_resident_bytes = virtual_memory_.Bytes();
    report.integral_virtual_spill_bytes =
        ArrayMultiply(virtual_spill, pair_bytes);
    report.integral_virtual_reload_bytes =
        ArrayMultiply(solve_rows_ - resident_rows_, pair_bytes);
    report.integral_spill_bytes =
        ArraySizeAdd(report.integral_virtual_spill_bytes,
                     ArrayMultiply(half_spill, half_row_bytes));
    report.external_payload_bytes = ArraySizeAdd(
        selected->external_bytes, virtual_spill ? CacheBytes() : 0UZ);
    report.unbounded_external |= transform.Memory().unbounded_external;
    const auto publish = [&](HdfDataset<double, 2>* data) {
      const auto result = transform.Execute(
          scratch_, half, 1,
          [&](std::size_t first, std::size_t r0, std::size_t s0,
              NDArray<const double, 3> block) {
            for (std::size_t row = 0; row < block.shape()[0]; ++row) {
              const auto [p, q] =
                  PairCoordinates(first + row, active, PairKind::kSymmetric);
              for (std::size_t i = 0; i < block.shape()[1]; ++i) {
                const auto r = r0 + i;
                const auto first_s = std::max(no, s0);
                if (q >= no && r >= first_s &&
                    first_s - s0 < block.shape()[2]) {
                  const auto width = std::min(block.shape()[2] - (first_s - s0),
                                              r - first_s + 1);
                  const std::array indices{row, i, first_s - s0};
                  const auto origin =
                      block.Origin() + as<std::size_t>(block.Offset(indices));
                  const NDArray<const double, 2> values(
                      block.Storage(), {1, width}, {0, block.strides()[2]},
                      origin);
                  const auto bra =
                      PairIndex(p - no, q - no, PairKind::kSymmetric);
                  const auto ket =
                      PairIndex(r - no, first_s - no, PairKind::kSymmetric);
                  if (bra < resident_rows_) {
                    PackRangeInto(values, 0,
                                  virtual_memory_.Span().subspan(
                                      bra * pairs + ket, width));
                  } else {
                    data->WriteBlock({bra - resident_rows_, ket}, values,
                                     *output_io);
                  }
                }
                for (std::size_t j = 0; j < block.shape()[2]; ++j) {
                  const auto s = s0 + j;
                  const auto store = [&](std::size_t a, std::size_t b) {
                    const auto mask = (a >= no ? 1U : 0U) |
                                      (b >= no ? 2U : 0U) |
                                      (r >= no ? 4U : 0U) | (s >= no ? 8U : 0U);
                    const auto& field = fields[mask];
                    if (field.Size()) {
                      const auto value = block.At({row, i, j}) * scale;
                      ArrayRequire(std::isfinite(value),
                                   ArrayErrorCode::kNumeric);
                      field.At({a - (a >= no ? no : 0), b - (b >= no ? no : 0),
                                r - (r >= no ? no : 0),
                                s - (s >= no ? no : 0)}) = value;
                    }
                  };
                  store(p, q);
                  if (p != q) {
                    store(q, p);
                  }
                }
              }
            }
          },
          nullptr, half_memory.Span());
      ArrayRequire(result.complete, ArrayErrorCode::kLayout);
    };
    if (virtual_spill) {
      virtuals_ = scratch_.Register("rccsd_vvvv");
      auto file = scratch_.Open(virtuals_, HdfFileMode::kCreateExclusive, 1,
                                kOptions.cache);
      auto data = file.Create<double, 2>("vvvv", {{virtual_spill, pairs}});
      publish(&data);
      data.Close();
      file.Flush();
      file.Close();
    } else {
      publish(nullptr);
    }
    if (half_spill) {
      scratch_.Remove(half);
    }
  }

  template <class Solve>
  void WithLadder(const Mole& molecule, NDArray<const double, 2> t1,
                  NDArray<const double, 4> t2, NDArray<double, 4> residual,
                  double scale, BudgetAllocator<>& phase,
                  EinsumExecutionPolicy execution, Solve&& solve) {
    const auto owner = molecule.ResourceOwner();
    const auto no = t1.shape()[0], nv = t1.shape()[1];
    const auto pairs = PairCount(nv, PairKind::kSymmetric);
    const auto occupied_pairs = ArrayMultiply(no, no);
    const auto vv = ArrayMultiply(nv, nv);
    const auto strip = ArrayMultiply(occupied_pairs, nv);
    const auto allocator = phase.GetAllocator();
    auto work = GtoAllocate<double>(allocator, LadderElements(no, nv));
    const NDArray<double, 2> tau(work.Span().first(strip),
                                 {occupied_pairs, nv});
    const NDArray<double, 2> integral(work.Span().subspan(strip, vv), {nv, nv});
    const auto output = [&](std::size_t a) {
      return NDArray<double, 2>(residual.Storage(), {occupied_pairs, nv},
                                {as<std::ptrdiff_t>(vv), 1},
                                residual.Origin() + a * nv);
    };
    ArrayRequire(
        MatmulWorkspace(tau.AsConst(), integral.AsConst(), output(0)) == 0,
        ArrayErrorCode::kWorkspace);
    const auto add = [&](std::size_t a, std::size_t c) {
      for (std::size_t i = 0; i < no; ++i) {
        for (std::size_t j = 0; j < no; ++j) {
          const auto single = t1.At({i, c});
          for (std::size_t d = 0; d < nv; ++d) {
            tau.At({i * no + j, d}) =
                t2.At({i, j, c, d}) + single * t1.At({j, d});
          }
        }
      }
      MatmulInto(execution, tau.AsConst(), integral.AsConst(), output(a), {},
                 scale, 1.);
    };
    const auto contract = [&](std::size_t pair, std::span<const double> row) {
      for (std::size_t d = 0; d < nv; ++d) {
        for (std::size_t b = 0; b <= d; ++b) {
          const auto col = PairIndex(d, b, PairKind::kSymmetric);
          integral.At({d, b}) = integral.At({b, d}) = row[col];
        }
      }
      const auto [a, c] = PairCoordinates(pair, nv, PairKind::kSymmetric);
      add(a, c);
      if (a != c) {
        add(c, a);
      }
    };
    Buffer<double> reloaded;
    const auto loaded = solve_rows_ - resident_rows_;
    const auto evaluate = [&](auto&& spilled) {
      solve([&] {
        if (scale != 0.) {
          for (std::size_t row = 0; row < resident_rows_; ++row) {
            contract(row, virtual_memory_.Span().subspan(row * pairs, pairs));
          }
          for (std::size_t row = 0; row < loaded; ++row) {
            contract(resident_rows_ + row,
                     reloaded.Span().subspan(row * pairs, pairs));
          }
          spilled();
        }
      });
    };
    const auto stored = pairs - resident_rows_;
    if (!stored) {
      evaluate([] {});
      return;
    }
    reloaded = GtoAllocate<double>(allocator, ArrayMultiply(loaded, pairs));
    {
      auto cache = owner->ReserveExternalBytes(CacheBytes());
      IOPlan<double, 2> io(allocator, TransferBytes(PanelElements(pairs)));
      auto file =
          scratch_.Open(virtuals_, HdfFileMode::kReadOnly, 0, kOptions.cache);
      auto data = file.Open<double, 2>("vvvv");
      ArrayRequire(data.Describe().shape == std::array{stored, pairs} &&
                       file.File().Generation() == 1,
                   ArrayErrorCode::kLayout);
      if (loaded) {
        data.ReadBlockInto(
            {0, 0}, NDArray<double, 2>(reloaded.Span(), {loaded, pairs}), io);
      }
      if (loaded < stored) {
        auto buffer = GtoAllocate<double>(allocator, PanelElements(pairs));
        evaluate([&] {
          for (std::size_t first = loaded; first < stored;
               first += kPanelRows) {
            const auto count = std::min(kPanelRows, stored - first);
            const NDArray<double, 2> panel(buffer.Span().first(count * pairs),
                                           {count, pairs});
            data.ReadBlockInto({first, 0}, panel, io);
            for (std::size_t row = 0; row < count; ++row) {
              contract(resident_rows_ + first + row,
                       buffer.Span().subspan(row * pairs, pairs));
            }
          }
        });
      }
      data.Close();
      file.Close();
    }
    scratch_.Remove(virtuals_);
    if (loaded == stored) {
      evaluate([] {});
    }
  }

 private:
  // Both the half transform and vvvv files have one contiguous dataset.
  static constexpr AO2MOGtoOutcoreOptions kOptions{
      .cache = {.chunk_bytes = 1, .metadata_bytes = 64UZ * 1024},
      .symmetric_bra = true};
  static std::size_t CacheBytes() {
    return ArraySizeAdd(
        kOptions.cache.metadata_bytes,
        ArraySizeAdd(kOptions.cache.chunk_bytes, kOptions.cache.sieve_bytes));
  }
  static std::size_t FileBytes() {
    return ArraySizeAdd(CacheBytes(), sizeof(ScratchPath));
  }
  static std::size_t TransferBytes(std::size_t elements) {
    return ArrayMultiply(std::min(8192UZ, elements), sizeof(double));
  }
  static constexpr std::size_t kPanelRows = 3;
  static std::size_t PanelElements(std::size_t pairs) {
    return ArrayMultiply(std::min(kPanelRows, pairs), pairs);
  }
  static std::size_t LadderElements(std::size_t no, std::size_t nv) {
    return ArraySizeAdd(ArrayMultiply(ArrayMultiply(no, no), nv),
                        ArrayMultiply(nv, nv));
  }
  Buffer<double> virtual_memory_;
  std::size_t resident_rows_ = 0, solve_rows_ = 0;
  ScratchSession& scratch_;
  DefaultResourceLease process_ = AcquireDefaultResources();
  ScratchFileId virtuals_{};
};

template <class Reference>
CCSDResult<typename CCSDMethod<Reference>::T> CCSDMethod<Reference>::Run(
    ScratchSession& scratch) const
  requires(std::same_as<W, RhfWaveFunction> && std::same_as<T, double>)
{
  return RunWithIntegrals(RCCSDDiskIntegrals(scratch));
}

}  // namespace autoqc
#endif  // AUTOQC_USE_HDF5

#endif  // AUTOQC_CC_STORAGE_HPP
