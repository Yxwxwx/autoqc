#ifndef AUTOQC_IC_DMRG_REFERENCE_HPP
#define AUTOQC_IC_DMRG_REFERENCE_HPP

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <memory_resource>
#include <span>
#include <vector>

#include "ci/dmrg_rdm.hpp"
#include "ci/dmrg_response.hpp"
#include "ic/iteration.hpp"
#include "ic/reference.hpp"
#include "utils/resources.hpp"

namespace autoqc {

template <class Solver, std::size_t max_states>
class DMRGTransitionSource final
    : public ICNativeRDMSource<typename Solver::Scalar> {
 public:
  using T = typename Solver::Scalar;
  struct CachedRank {
    std::size_t bra, ket, rank;
    ICRDMStorageLayout layout;
    int owner;
    bool spilled;
    Buffer<T> payload;
  };
  DMRGTransitionSource(Solver& solver, ExecutionContext& context,
                       std::weak_ptr<const void> lifetime,
                       std::uint64_t version,
                       const std::array<DMRGStateRoot, max_states>& rows,
                       std::size_t states, std::size_t active,
                       Allocator allocator, ICNativeRDMCache options)
      : solver_(solver),
        context_(context),
        lifetime_(std::move(lifetime)),
        version_(version),
        rows_(rows),
        states_(states),
        active_(active),
        allocator_(allocator),
        options_(options),
        pmr_(allocator),
        cache_(&pmr_) {
    const auto entries =
        std::min(options.bytes / (2 * sizeof(CachedRank)),
                 ArrayMultiply(15UZ, WickMultisetCombinationCount(states_, 2)));
    cache_.reserve(entries);
    cache_remaining_ = options.bytes - entries * sizeof(CachedRank);
    if constexpr (std::same_as<Solver, DMRGResponseSolver<T>>) {
      accepted_mps_.solver = &solver_;
      accepted_mps_.lifetime = lifetime_;
      accepted_mps_.version = version_;
      accepted_mps_.rows = std::span(rows_).first(states_);
    }
  }
  void Check() const override {
    ArrayRequire(!lifetime_.expired() &&
                     solver_.MatchesAcceptedMPSVersion(context_, version_),
                 ArrayErrorCode::kLayout);
  }
  ExecutionContext& Context() const override {
    return context_;
  }
  const ICNativeMPSView<T>* NativeMPS() const noexcept override {
    return accepted_mps_.solver ? &accepted_mps_ : nullptr;
  }
  std::size_t States() const override {
    return states_;
  }
  std::span<const T> Sewing() const override {
    return sewing_.Span();
  }

  ICNativeRDMProfile Profile() const override {
    auto result = profile_;
#if defined(AUTOQC_USE_HDF5)
    for (const auto& bank : disk_) {
      if (bank) {
        result.cache_read_bytes += bank->Stats().read_bytes;
        result.cache_written_bytes += bank->Stats().written_bytes;
      }
    }
#endif
    return result;
  }
  void RecordModelRotation(double seconds) const override {
    profile_.model_rotation_seconds += seconds;
  }
  std::size_t CacheUnspentBytes() const override {
    return cache_remaining_;
  }

  void SetSewing(const MonomialAntiunitaryAction& action,
                 std::span<const bool> generated, Allocator allocator,
                 std::size_t limit)
    requires std::same_as<T, std::complex<double>>
  {
    context_.Validate([&] {
      sewing_ =
          AllocateSolverBuffer<T>(allocator, ArrayMultiply(states_, states_));
    });
    for (std::size_t i = 0; i < states_; ++i) {
      if (generated[i]) {
        rows_[i] = solver_.KramersPartner(rows_[i], action, allocator, limit);
      }
    }
    for (std::size_t b = 0; b < states_; ++b) {
      for (std::size_t k = 0; k < states_; ++k) {
        sewing_.Data()[b * states_ + k] = solver_.AcceptedKramersSewing(
            rows_[b], rows_[k], action, allocator, limit);
      }
    }
  }

  ICReferenceRDM<T> Read(std::size_t b, std::size_t k, std::size_t degree,
                         ICRDMStorageLayout layout, Allocator allocator,
                         int owner) const override {
    ICReferenceRDM<T> rdm;
    context_.Validate([&] {
      Check();
      ArrayRequire(b <= k && k < States() && degree <= 4 &&
                       degree <= options_.rank_limit && owner >= 0 &&
                       owner < context_.Size(),
                   ArrayErrorCode::kBounds);
      if (context_.Rank() == owner) {
        rdm = ICReferenceRDM<T>::Allocate(active_, degree, layout, allocator);
      }
    });
    const auto buffers = rdm.Buffers();
    for (std::size_t rank = 0; rank <= degree; ++rank) {
      ReadRank(b, k, rank, layout, buffers[rank]->Span(), allocator, owner);
    }
    if (context_.Rank() == owner) {
      rdm.rdm0 = rdm.rdm0_buf.Data()[0];
    }
    return rdm;
  }

 private:
  void ReadRank(std::size_t b, std::size_t k, std::size_t rank,
                ICRDMStorageLayout layout, std::span<T> output,
                Allocator workspace, int owner) const {
    if (rank < 2 || (std::same_as<T, double> && rank < 4)) {
      layout = ICRDMStorageLayout::kDense;
    }
    const auto count = ICRDMElements<T>(active_, rank, layout)[rank];
    [[maybe_unused]] const auto storage = as<std::size_t>(layout) * 5 + rank;
    [[maybe_unused]] const auto row =
        ArraySizeAdd(WickMultisetCombinationCount(k, 2), b);
    const auto match =
        std::ranges::find_if(cache_, [&](const CachedRank& entry) {
          return entry.bra == b && entry.ket == k && entry.rank == rank &&
                 entry.layout == layout;
        });
    if (match != cache_.end()) {
      ++profile_.cache_hits;
      const auto read = [&](std::size_t off, std::span<T> dst) {
#if defined(AUTOQC_USE_HDF5)
        if (match->spilled) {
          disk_[storage]->Read(row, off, dst);
          return;
        }
#endif
        std::ranges::copy(match->payload.Span().subspan(off, dst.size()),
                          dst.begin());
      };
      if (owner == match->owner) {
        CollectivePhase(&context_, [&] {
          if (context_.Rank() == owner) {
            read(0, output);
          }
        });
        return;
      }

      // An owner change moves only one bounded slice at a time.
      constexpr auto kSlice = (64UZ << 10) / sizeof(T);
      Buffer<T> relay;
      context_.Validate([&] {
        if (context_.Rank() != owner) {
          relay = AllocateSolverBuffer<T>(workspace, std::min(kSlice, count));
        }
      });
      for (std::size_t off = 0; off < count; off += kSlice) {
        const auto len = std::min(kSlice, count - off);
        auto slice = context_.Rank() == owner ? output.subspan(off, len)
                                              : relay.Span().first(len);
        CollectivePhase(&context_, [&] {
          if (context_.Rank() == match->owner) {
            read(off, slice);
          }
        });
        context_.Broadcast(slice, match->owner);
      }
      return;
    }

    const auto native = DMRGCanonicalRDMInto(solver_, rows_[b], rows_[k], rank,
                                             layout, output, owner);
    ++profile_.native_rank_requests[rank];
    profile_.generated_payload_bytes =
        ArraySizeAdd(profile_.generated_payload_bytes, output.size_bytes());
    profile_.sweeps = ArraySizeAdd(profile_.sweeps, native.sweeps);
    profile_.native_fragment_peak_bytes = std::max(
        profile_.native_fragment_peak_bytes, native.fragment_peak_bytes);
    profile_.native_environment_stack_bytes =
        std::max(profile_.native_environment_stack_bytes,
                 native.environment_stack_bytes);
    profile_.native_fragment_bytes = ArraySizeAdd(
        profile_.native_fragment_bytes, native.fragment_total_bytes);
    profile_.native_fragment_read_bytes = ArraySizeAdd(
        profile_.native_fragment_read_bytes, native.fragment_read_bytes);
    profile_.native_fragments_read =
        ArraySizeAdd(profile_.native_fragments_read, native.fragments_read);
    profile_.sweep_seconds += native.sweep_seconds;
    profile_.sort_seconds += native.sort_seconds;
    profile_.fragment_reduce_seconds += native.fragment_reduce_seconds;
    const auto bytes = ArrayMultiply(count, sizeof(T));
    if (cache_.size() == cache_.capacity() || !bytes) {
      return;
    }
#if defined(AUTOQC_USE_HDF5)
    if (options_.spill && rank >= 3) {
      constexpr auto kIoBytes = 64UZ << 10;
      // Include the rank-local HDF5 caches and I/O plan in the admission.
      constexpr auto kBankBytes = kIoBytes + (72UZ << 10);
      if (cache_remaining_ >= kBankBytes || disk_opened_[storage]) {
        const auto rows = WickMultisetCombinationCount(states_, 2);
        CollectivePhase(&context_, [&] {
          if (context_.Rank() != owner) {
            return;
          }
          auto& bank = disk_[storage];
          if (!bank) {
            bank = std::allocate_shared<ICIterationRows<T>>(
                ResourceAllocator<ICIterationRows<T>>(allocator_), &context_,
                allocator_, options_.scratch_directory, rows, count, kIoBytes);
          }
          bank->Write(row, 0, output);
        });
        if (!disk_opened_[storage]) {
          disk_opened_[storage] = true;
          cache_remaining_ -= kBankBytes;
        }
        cache_.push_back({b, k, rank, layout, owner, true, {}});
        return;
      }
    }
#endif
    if (bytes > cache_remaining_) {
      return;
    }
    Buffer<T> copy;
    const bool admitted = context_.AgreePrepared([&] {
      try {
        if (context_.Rank() == owner) {
          copy = AllocateSolverBuffer<T>(allocator_, count);
        }
        return true;
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
        return false;
      } catch (const std::bad_alloc&) {
        return false;
      }
    });
    if (admitted) {
      if (context_.Rank() == owner) {
        std::ranges::copy(output, copy.Span().begin());
        profile_.local_cache_payload_bytes += bytes;
      }
      cache_.push_back({b, k, rank, layout, owner, false, std::move(copy)});
      cache_remaining_ -= bytes;
    }
  }

  Solver& solver_;
  ExecutionContext& context_;
  std::weak_ptr<const void> lifetime_;
  std::uint64_t version_;
  std::array<DMRGStateRoot, max_states> rows_;
  std::size_t states_;
  std::size_t active_;
  ICNativeMPSView<T> accepted_mps_{};
  Buffer<T> sewing_;
  Allocator allocator_;
  [[maybe_unused]] ICNativeRDMCache options_;
  PmrResource pmr_;
  mutable std::pmr::vector<CachedRank> cache_;
  mutable std::size_t cache_remaining_ = 0;
  mutable ICNativeRDMProfile profile_;
#if defined(AUTOQC_USE_HDF5)
  mutable std::array<std::shared_ptr<ICIterationRows<T>>, 15> disk_{};
  mutable std::array<bool, 15> disk_opened_{};
#endif
};

template <block2::ElemOpTypes mode, class T, std::size_t targets>
ICMCSCFReference<targets, T> DMRGReference(
    DMRGSolver<mode, T>& solver, const MCSCFResult<targets, T>& result)
  requires(mode == block2::ElemOpTypes::SU2 ||
           (mode == block2::ElemOpTypes::SGF &&
            std::same_as<T, std::complex<double>>))
{
  using Solver = DMRGSolver<mode, T>;
  const auto& mol = result.reference.Molecule();
  ICMCSCFReference<targets, T> input{
      result, solver.BoundContext(), &solver,
      solver.BorrowLifetime(mol.GetAllocator(), mol.ResourceOwner())};
  input.factory = [](const ICMCSCFReference<targets, T>& binding,
                     const ICMOIntegrals<T>& ints, Allocator allocator,
                     ExecutionContext& ctx, ICNativeRDMCache cache) {
    auto& native = *static_cast<Solver*>(binding.solver);
    const auto& mc = binding.result;
    ICReference<T> ref;
    using Source = DMRGTransitionSource<Solver, 2 * targets>;
    std::shared_ptr<Source> source;
    Buffer<std::uint8_t> active_phases;
    std::array<bool, 2 * targets> generated{};
    ctx.Validate([&] {
      ArrayRequire(
          mc.Converged() && mc.active_backend == MCSCFActiveBackend::kDMRG &&
              mc.native_mps_frame == MCSCFMPSFrameIdentity(mc) &&
              native.MatchesAcceptedMPSVersion(ctx, mc.native_mps_version),
          ArrayErrorCode::kLayout);
      ref.n_active = ints.dims.n_active;
      ref.rdm_rank_limit = cache.rank_limit;
      ref.n_act_elec = mc.active_electrons;
      if constexpr (Solver::kSpinAdapted) {
        const auto spin = mc.roots.front().level.target.twice_spin.value_or(0);
        ArrayRequire(spin <= ref.n_act_elec && (ref.n_act_elec - spin) % 2 == 0,
                     ArrayErrorCode::kLayout);
        ref.n_act_alpha = (ref.n_act_elec + spin) / 2;
        ref.n_act_beta = (ref.n_act_elec - spin) / 2;
        for (const auto& r : mc.roots) {
          ArrayRequire(r.level.target.twice_spin.value_or(0) == spin,
                       ArrayErrorCode::kLayout);
        }
      }
      constexpr bool scalar_rows = Solver::kSpinAdapted;
      const auto pg = mc.reference.PointGroupState();
      bool self_dual_rows = false;
      if (!scalar_rows && !pg.Empty() && pg.IsDoubleGroup() &&
          pg.RequiresTimeReversal()) {
        SCFVisitPointGroup(pg.Group(), [&]<PointGroup g>() {
          self_dual_rows = !CIQuaternionGroup<DoublePointGroupTable<g>>;
        });
      }
      for (const auto& r : mc.roots) {
        const auto mult = scalar_rows ? 1UZ : r.level.multiplicity;
        ArrayRequire(
            mult == 1 || (mult == 2 && !pg.Empty() && pg.IsDoubleGroup() &&
                          pg.RequiresTimeReversal()),
            ArrayErrorCode::kLayout);
        ref.n_states = ArraySizeAdd(ref.n_states, mult);
      }
      const auto n = ref.n_states;
      ref.ensemble_size = n;
      ArrayRequire(n > 0, ArrayErrorCode::kShape);
      ref.model_root_ids = AllocateSolverBuffer<std::size_t>(allocator, n);
      for (std::size_t i = 0; i < n; ++i) {
        ref.model_root_ids.Data()[i] = i;
      }
      std::array<DMRGStateRoot, 2 * targets> rows{};
      ref.sa_weights = AllocateSolverBuffer<double>(allocator, n);
      ref.native_coefficients =
          AllocateSolverBuffer<T>(allocator, ArrayMultiply(n, n));
      std::ranges::fill(ref.native_coefficients.Span(), T{});
      std::uint8_t closed_irrep = 0;
      if (!pg.Empty() && ints.symmetry.IsNontrivial()) {
        ref.native_irreps = AllocateSolverBuffer<std::uint8_t>(allocator, n);
        if constexpr (!scalar_rows) {
          const auto closed = ICSymmetryFromPointGroupState(
              pg, mc.occupied.Span().first(mc.closed), allocator);
          for (auto irrep : closed.mo_irreps.Span()) {
            closed_irrep = ints.symmetry.Multiply(closed_irrep, irrep);
          }
        }
      }
      double weight = 0.;
      std::size_t i = 0;
      for (const auto& r : mc.roots) {
        const auto mult = scalar_rows ? 1UZ : r.level.multiplicity;
        const bool native_rows = mult == 2 && self_dual_rows &&
                                 r.level.target.irrep == r.level.partner_irrep;
        for (std::size_t j = 0; j < mult; ++j, ++i) {
          generated[i] = j != 0 && !native_rows;
          rows[i] = {r.dmrg_sector,
                     native_rows
                         ? ArraySizeAdd(ArrayMultiply(2UZ, r.sector_root), j)
                         : r.sector_root};
          ref.native_coefficients.Data()[i * n + i] = T{1};
          if (ref.native_irreps.Size()) {
            auto irrep = r.level.target.irrep;
            if constexpr (!scalar_rows) {
              SCFVisitPointGroup(pg.Group(), [&]<PointGroup g>() {
                using Group = DoublePointGroupTable<g>;
                if constexpr (CIQuaternionGroup<Group>) {
                  irrep = CIDoubleGroupDeterminantSpace<Group>::DiagonalLabel(
                      irrep, as<std::uint8_t>(j));
                } else if (generated[i]) {
                  irrep = r.level.partner_irrep;
                }
              });
            }
            ArrayRequire(irrep < ints.symmetry.irrep_count,
                         ArrayErrorCode::kLayout);
            ref.native_irreps.Data()[i] = ints.symmetry.Multiply(
                as<std::uint8_t>(irrep), ints.symmetry.Dual(closed_irrep));
          }
          ArrayRequire(std::isfinite(r.level.member_weight) &&
                           r.level.member_weight >= 0.,
                       ArrayErrorCode::kNumeric);
          ref.sa_weights.Data()[i] = r.level.member_weight;
          weight += r.level.member_weight;
        }
      }
      ArrayRequire(weight > 0 && std::isfinite(weight),
                   ArrayErrorCode::kNumeric);
      for (auto& w : ref.sa_weights.Span()) {
        w /= weight;
      }
      auto owner = mc.reference.Molecule().ResourceOwner();
      source = std::allocate_shared<Source>(
          ResourceAllocator<Source, decltype(owner)>(allocator, owner), native,
          ctx, binding.lifetime, mc.native_mps_version, rows, n, ref.n_active,
          allocator, cache);
      if constexpr (std::same_as<T, std::complex<double>>) {
        if (!pg.Empty() && pg.RequiresTimeReversal()) {
          const auto n_active = ref.n_active;
          const auto active = mc.occupied.Span().subspan(mc.closed, n_active);
          auto partners =
              AllocateSolverBuffer<std::size_t>(allocator, n_active);
          active_phases =
              AllocateSolverBuffer<std::uint8_t>(allocator, n_active);
          (void)CIKramersActionInto(pg, active, partners.Span(),
                                    active_phases.Span());
          auto phases = AllocateSolverBuffer<T>(allocator, n_active);
          bool adjacent = true;
          for (std::size_t p = 0; p < n_active; ++p) {
            phases.Data()[p] =
                MonomialQuarterTurn(active_phases.Data()[p], T{1});
            adjacent &= partners.Data()[p] == (p ^ 1UZ);
          }
          ref.SetActiveKramersAction(partners.Span(), phases.Span(), allocator);
          if (!adjacent) {
            active_phases = {};
          }
        }
      }
    });
    if constexpr (std::same_as<T, std::complex<double>>) {
      ctx.Require(active_phases.Size() ||
                      std::ranges::none_of(generated, std::identity{}),
                  ArrayErrorCode::kLayout);
      if (active_phases.Size()) {
        const MonomialAntiunitaryAction action(
            ref.active_kramers_partners.Span(), active_phases.Span(), -1);
        const auto limit = std::min(ctx.MemoryLimit(),
                                    mc.reference.Molecule().MaxMemoryBytes());
        source->SetSewing(action, generated, allocator, limit);
      }
    }
    ref.source = std::move(source);
    ref.PopulateReferenceHamiltonian(ints, allocator, &ctx);
    ref.Validate(ints);
    return ref;
  };
  return input;
}

}  // namespace autoqc
#endif
#endif  // AUTOQC_IC_DMRG_REFERENCE_HPP
