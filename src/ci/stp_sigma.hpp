#ifndef AUTOQC_CI_STP_SIGMA_HPP
#define AUTOQC_CI_STP_SIGMA_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ci/abelian_space.hpp"
#include "ci/csf_sigma.hpp"
#include "ci/csf_space.hpp"
#include "ci/double_group_space.hpp"
#include "ci/integrals.hpp"
#include "ci/rdm.hpp"
#include "ci/sigma.hpp"
#include "ci/space.hpp"
#include "ci/spatial_space.hpp"
#include "ci/spinor_binsim.hpp"
#include "ci/stp_space.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/eigensolver.hpp"
#include "utils/ga_space.hpp"
#include "utils/group_action.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace autoqc {

enum class CISpinCSFPreconditioner : std::uint8_t { kDiagonal, kPSpace };
enum class CIAction : std::uint8_t { kSTP, kBinSim, kGraph };

struct CISTPOptions {
  std::size_t spectators = 32;
  std::size_t pair_rows = 48;
  std::size_t roots = 8;
  std::size_t cached_link_bytes = 0;
  CISpinCSFSigma csf_sigma = CISpinCSFSigma::kHybrid;
  std::size_t csf_page_link_bytes = 0;
  CIAction action = CIAction::kSTP;
  int threads = 0;
};

// Borrowed compressed columns in a prepared operator's address order.
// Each column lists strictly increasing owner-local rows and nonzero values.
template <LapackScalar T>
struct CISparseBlockView {
  std::span<const std::size_t> column_offsets;
  std::span<const std::size_t> rows;
  std::span<const T> values;
};

struct CIAbelianKramersSelection {
  CISTPSectorSelection sector;
  MonomialAntiunitaryAction active;
  MonomialAntiunitaryAction frozen{{}, {}, -1};
};

struct CISpinCSFSelection {
  std::size_t twice_spin;
  // Ordinary point-group labels, one per active or frozen spatial orbital.
  CISTPSectorSelection symmetry{};
};

// Exact one- and two-particle removal, contraction and adjoint scatter.
// Borrows immutable integrals and the allocator origin. On MPI, the bounded
// intermediate panel is collective and each target coefficient has one owner.
template <LapackScalar T, class SymmetryGroup = NoSymmetry::GroupType,
          class H = CIHamiltonianView<T>, bool kCSF = false>
  requires((!kCSF || std::is_same_v<H, CISpatialHamiltonianView<T>>) &&
           ((CIHasAbelianIrreps<SymmetryGroup>() &&
             (std::is_same_v<H, CIHamiltonianView<T>> ||
              (std::is_same_v<H, CISpatialHamiltonianView<T>> &&
               !requires { SymmetryGroup::kDoubleGroup; }))) ||
            (CIComplexAbelianDoubleGroup<SymmetryGroup> &&
             std::is_same_v<T, double> &&
             std::is_same_v<H, CIHamiltonianView<std::complex<double>>>) ||
            (CIQuaternionGroup<SymmetryGroup> &&
             (std::is_same_v<H, CIHamiltonianView<T>> ||
              (std::is_same_v<T, double> &&
               std::is_same_v<H, CIHamiltonianView<std::complex<double>>>)))))
class CISTPOperator {
  using Group = typename CISTPGroupTraits<SymmetryGroup>::Diagonal;
  static constexpr bool kCoupled = CIQuaternionGroup<SymmetryGroup>;
  static constexpr bool kRealTR = kCoupled && std::is_same_v<T, double>;
  static constexpr bool kSpatial =
      std::is_same_v<H, CISpatialHamiltonianView<T>>;
  static constexpr bool kAbelianReal =
      !kCoupled && CIComplexAbelianDoubleGroup<Group> &&
      std::is_same_v<T, double> &&
      std::is_same_v<H, CIHamiltonianView<std::complex<double>>>;
  static constexpr bool kAbelianTR =
      !kCoupled && CIComplexAbelianDoubleGroup<Group> &&
      std::is_same_v<H, CIHamiltonianView<std::complex<double>>>;
  static constexpr bool kSymmetric =
      !std::is_same_v<Group, NoSymmetry::GroupType>;
  static constexpr bool kGrouped = kSpatial || kSymmetric;
  static constexpr bool kComplexRowPackets =
      !kSpatial &&
      (!kSymmetric || CIComplexAbelianDoubleGroup<SymmetryGroup> || kCoupled) &&
      std::is_same_v<T, std::complex<double>>;
  static constexpr bool kRowPackets = kRealTR || kComplexRowPackets;
  static constexpr bool kCacheCoefficientBlocks =
      (kSymmetric || kSpatial) && !kCSF;
  static constexpr auto kBins = Group::kIrrepCount * (kSpatial ? 3 : 1);
  using Abelian = CIAbelianDeterminantSpace<Group>;
  using SpatialSpace = CISpatialDeterminantSpace<Group>;
  struct NoCSFSpace {};
  struct NoCSFPanel {};
  struct NoKramersMap {};
  struct KramersMap {
    Buffer<std::size_t> destinations;
    Buffer<std::uint8_t> phases;
    unsigned frozen_phase;
    std::array<bool, 2> exact;
    [[no_unique_address]]
    std::conditional_t<kAbelianReal, std::array<CIDeterminantOrbitIndex, kBins>,
                       NoKramersMap> spectators{};
  };
  struct CSFPanel {
    Buffer<std::size_t> order, determinants;
    Buffer<T> values;
    std::size_t size = 0;
  };
  using LinkWeight =
      std::conditional_t<kAbelianReal, std::uint8_t,
                         std::conditional_t<kCoupled, double, int>>;
  using AddressSpace =
      std::conditional_t<kSymmetric, CIAbelianDeterminantSpace<Group>,
                         CIStringProductSpace>;
  using IntegralScalar = decltype(std::declval<const H&>().OneBody(0, 0));

 public:
  using Geometry = GlobalArraySpace<T>;
  using DensityScalar =
      std::conditional_t<kAbelianReal, std::complex<double>, T>;

 private:
  using ProductAction =
      CIProductBinSim<DensityScalar, Group, kCoupled || kAbelianReal>;

 public:
  struct SparseEntry {
    std::size_t group, spectator, channel, column;
    // Buffer's trivial raw-storage contract also applies to complex entries.
    std::array<std::byte, sizeof(DensityScalar)> value;
  };
  struct SparseImageColumn {
    std::size_t offset, entries;
  };
  struct SparseTrialWorkspace {
    std::span<SparseImageColumn> columns{};
    std::span<std::size_t> rows;
    std::span<T> values{};
    std::size_t dense_slots = std::dynamic_extent;
  };
  enum class SparseCapacityPolicy : std::uint8_t { kStop, kRestart };
  struct SparseDavidsonWorkspace {
    std::span<std::size_t> column_offsets, rows;
    std::span<T> values;
    std::span<SparseEntry> removals;
    std::span<SparseImageColumn> image_columns{};
    // Preserve partial aggregate initialization under
    // -Wmissing-field-initializers.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::span<std::size_t> image_rows{};
    std::span<T> image_values{};
    std::size_t dense_image_slots = std::dynamic_extent;
    SparseTrialWorkspace trials{};
    SparseCapacityPolicy capacity_policy = SparseCapacityPolicy::kStop;
  };
  struct SparseDavidsonReport {
    EigenSolverReport eigen;
    std::size_t sparse_blocks = 0, dense_blocks = 0, verification_calls = 0;
    std::size_t local_dropped_coefficients = 0;
    bool dropping_relaxed = false;
    std::size_t local_packed_images = 0, peak_image_indices = 0;
    std::size_t peak_dense_image_slots = 0;
    std::size_t local_packed_trials = 0, peak_trial_indices = 0;
    std::size_t peak_dense_trial_slots = 0;
  };

  CISTPOperator(CIHamiltonianView<T> hamiltonian,
                std::span<const std::size_t> widths, CISTPOptions options,
                Allocator allocator, std::size_t memory_limit,
                ExecutionContext* context = nullptr)
    requires(!kSymmetric && !kSpatial)
      : CISTPOperator(hamiltonian, widths, {}, options, allocator, memory_limit,
                      context) {}

  CISTPOperator(CIHamiltonianView<T> hamiltonian,
                std::span<const std::size_t> widths,
                CISTPSectorSelection selection, CISTPOptions options,
                Allocator allocator, std::size_t memory_limit,
                ExecutionContext* context = nullptr)
    requires(!kSpatial && !kCoupled && !kAbelianReal)
      : CISTPOperator(hamiltonian, widths, selection, 0, options, allocator,
                      memory_limit, context) {}

  CISTPOperator(CIHamiltonianView<std::complex<double>> hamiltonian,
                std::span<const std::size_t> widths,
                CIAbelianKramersSelection selection, CISTPOptions options,
                Allocator allocator, std::size_t memory_limit,
                ExecutionContext* context = nullptr)
    requires kAbelianTR
      : CISTPOperator(hamiltonian, widths, selection.sector, 0, options,
                      allocator, memory_limit, context, {}, nullptr,
                      &selection) {}

  CISTPOperator(CISpatialHamiltonianView<T> hamiltonian,
                CISpatialSectorSelection selection, CISTPOptions options,
                Allocator allocator, std::size_t memory_limit,
                ExecutionContext* context = nullptr)
    requires(kSpatial && !kCSF)
      : CISTPOperator(hamiltonian, {}, selection.symmetry,
                      selection.alpha_electrons, options, allocator,
                      memory_limit, context) {}

  CISTPOperator(CIHamiltonianView<T> hamiltonian,
                std::span<const std::size_t> widths,
                CIDoubleGroupSelection selection, CISTPOptions options,
                Allocator allocator, std::size_t memory_limit,
                ExecutionContext* context = nullptr)
    requires(kCoupled && !kRealTR)
      : CISTPOperator(hamiltonian, widths, {}, 0, options, allocator,
                      memory_limit, context, selection) {}

  CISTPOperator(H hamiltonian, std::span<const std::size_t> widths,
                CIDoubleGroupKramersSelection selection, CISTPOptions options,
                Allocator allocator, std::size_t memory_limit,
                ExecutionContext* context = nullptr)
    requires kRealTR
      : CISTPOperator(hamiltonian, widths, {}, 0, options, allocator,
                      memory_limit, context, selection.sector, &selection) {}

  CISTPOperator(CIHamiltonianView<T> hamiltonian, CISpinCSFSelection selection,
                CISTPOptions options, Allocator allocator,
                std::size_t memory_limit, ExecutionContext* context = nullptr)
    requires kCSF
      : CISTPOperator(RestrictedCSF(hamiltonian, context), {},
                      selection.symmetry, selection.twice_spin, options,
                      allocator, memory_limit, context) {}

 private:
  CISTPOperator(H hamiltonian, std::span<const std::size_t> widths,
                CISTPSectorSelection selection, std::size_t alpha_electrons,
                CISTPOptions options, Allocator allocator,
                std::size_t memory_limit, ExecutionContext* context,
                CIDoubleGroupSelection coupled = {},
                const CIDoubleGroupKramersSelection* time_reversal = nullptr,
                const CIAbelianKramersSelection* abelian_reversal = nullptr) try
      : h_(hamiltonian),
        options_(options),
        context_(context),
        budget_(allocator, context
                               ? std::min(memory_limit, context->MemoryLimit())
                               : memory_limit) {
    Phase([&] {
      Prepare(widths, selection, alpha_electrons, coupled, time_reversal,
              abelian_reversal);
    });
    if (context_) {
      const std::uint64_t pair_input = [&] {
        if constexpr (kSpatial) {
          return 0U;
        } else {
          return h_.pair_blocks ? 3U
                 : h_.pair_rows ? 2U
                                : unsigned(h_.pair_integrals.has_value());
        }
      }();
      context_->MatchWords(std::array<std::uint64_t, 8>{
          options_.spectators, options_.pair_rows, options_.roots,
          options_.cached_link_bytes, pair_input,
          as<std::uint64_t>(options_.csf_sigma), options_.csf_page_link_bytes,
          as<std::uint64_t>(options_.action)});
      basis_identity_ =
          BasisIdentity(widths, selection, alpha_electrons, coupled);
      geometry_.emplace(*context_, Dimension(), basis_identity_,
                        budget_.GetAllocator(), budget_.AvailableBytes());
    }
    if constexpr (!kCSF) {
      if (options_.action == CIAction::kBinSim) {
        Phase([&] {
          if constexpr (kCacheCoefficientBlocks && !kSpatial) {
            // Streamed rows defer the exact forbidden-charge checks to this
            // pass.
            PrepareReadyCoefficientBlocks();
          }
          PrepareBinSim(widths, selection);
        });
        if (context_ && context_->Size() > 1) {
          binsim_->AgreeBatch(*context_);
        }
        return;
      }
      Phase([&] { PrepareCachedLinks(); });
      if constexpr (!kSpatial) {
        PrepareLiftedPairBlocks();
      }
      if constexpr (kCacheCoefficientBlocks) {
        Phase([&] {
          PrepareCoefficientBlocks();
          if constexpr (!kSpatial) {
            PrepareReadyCoefficientBlocks();
          }
        });
      } else if (lifted_one_body_) {
        Phase([&] { FillCoefficientBlocks(2); });
        if constexpr (kComplexRowPackets && !kSymmetric) {
          PrepareLocalPages();
        }
      }
      const bool cross_node =
          context_ && context_->Size() > context_->NodeSize();
      if constexpr (kRowPackets) {
        if (cross_node && lifted_one_body_ && options_.cached_link_bytes) {
          const auto used = cached_link_bytes_ + CoefficientCacheBytes();
          const auto local =
              std::min({options_.cached_link_bytes -
                            std::min(used, options_.cached_link_bytes),
                        budget_.AvailableBytes(), kMaxAllocation});
          // All ranks must select the same panel boundaries.
          const auto allowance = context_->MinCount(local);
          if (!context_->AgreePrepared(
                  [&] { return PrepareRowPackets(allowance); })) {
            row_packets_ = {};
          }
        }
      }
      if (cross_node && !row_packets_.packets.Size() &&
          options_.cached_link_bytes && h_.electrons > 1 &&
          !context_->AgreePrepared([&] { return PreparePanelMasks(); })) {
        panel_masks_ = {};
      }
      if (cross_node && panel_masks_.Size() &&
          context_->Policy().transfer_bytes >= sizeof(std::uint64_t)) {
        PreparePanelOwners();
      }
      if constexpr (kCoupled) {
        if (cross_node && h_.electrons > 1 && h_.electrons % 2 && Dimension() &&
            !context_->AgreePrepared([&] {
              return !cached_link_bytes_ && PreparePagedPanelMask();
            })) {
          paged_panel_mask_ = {};
        }
      }
    } else if (graph_) {
      // An automatic graph cache leaves room for Ritz vectors and RDMs.
      // All ranks must agree on whether cached panel collectives can run.
      if (options_.cached_link_bytes == kMaxAllocation) {
        const auto bytes = budget_.AvailableBytes() / 2;
        options_.cached_link_bytes = context_ && context_->Size() > 1
                                         ? context_->MinCount(bytes)
                                         : bytes;
      }
      Phase([&] {
        graph_->PrepareOwner(
            geometry_ ? geometry_->LocalBegin() : 0,
            geometry_ ? geometry_->LocalRows() : Dimension(),
            std::min(options_.cached_link_bytes, budget_.AvailableBytes()),
            budget_.GetAllocator());
        graph_->PreparePageStorage(
            std::min(options_.csf_page_link_bytes, budget_.AvailableBytes()),
            budget_.GetAllocator());
      });
      graph_->PrepareSigmaLayout(budget_.GetAllocator(), context_);
      if (context_ && context_->Size() > 1 &&
          (options_.cached_link_bytes ||
           (options_.csf_page_link_bytes &&
            context_->Size() != context_->NodeSize()))) {
        graph_->PrepareCachedPanels(
            *context_,
            std::min(options_.cached_link_bytes - graph_->CachedLinkBytes(),
                     budget_.AvailableBytes()),
            std::min(options_.csf_page_link_bytes, budget_.AvailableBytes()),
            budget_.GetAllocator());
      }
      Phase([&] {
        graph_->PrepareContraction(budget_.AvailableBytes(),
                                   budget_.GetAllocator(), context_);
      });
    }
  } catch (const std::bad_alloc&) {
    // CSF Graph is selected by csf_sigma even though action still says STP.
    // Only explicit STP retains its allocator failure contract.
    if (options.action == CIAction::kSTP &&
        options.csf_sigma != CISpinCSFSigma::kGraph) {
      throw;
    }
    throw ArrayError(ArrayErrorCode::kWorkspace);
  }

  static H RestrictedCSF(CIHamiltonianView<T> h, ExecutionContext* context)
    requires kCSF
  {
    const auto check = [&] {
      ArrayRequire(h.layout == CIOrbitalLayout::kInterleavedSpatial &&
                       h.identity.projection == CIProjection::kNone &&
                       !h.HasCanonicalPairs(),
                   ArrayErrorCode::kLayout);
    };
    if (context && context->Size() > 1) {
      context->Validate(check);
    } else {
      check();
    }
    return H::Restricted(h);
  }

 public:
  const AddressSpace& Space() const
    requires(!kSpatial && !kCoupled)
  {
    return *spaces_[0];
  }
  std::uint16_t ActiveIrrep() const {
    if constexpr (kCoupled) {
      return coupled_space_->Irrep();
    }
    return active_irrep_;
  }
  std::uint16_t TimeReversedActiveIrrep() const
    requires(kAbelianTR && !kAbelianReal)
  {
    ArrayRequire(kramers_map_.has_value(), ArrayErrorCode::kLayout);
    return Group::Dual(active_irrep_);
  }

  // Overwrite the dual-sector vector in its own determinant order. Both
  // operators borrow the same immutable Hamiltonian in the same orbital frame.
  void TimeReverseInto(NDArray<const T, 1> source, CISTPOperator& partner,
                       NDArray<T, 1> output)
    requires(kAbelianTR && !kAbelianReal)
  {
    ArrayRequire(!context_, ArrayErrorCode::kLayout);
    CheckTimeReversedPartner(partner);
    ArrayRequire(
        source.Size() == Dimension() && output.Size() == partner.Dimension(),
        ArrayErrorCode::kShape);
    CheckOutput(output, source);
    partner.CheckOutput(output);
    MapTimeReversedRows(partner, 0, output,
                        [&](std::size_t row) { return source.At({row}); });
  }

  // Collective on the shared execution context. Output stays owner-local.
  void TimeReverseInto(typename Geometry::ConstVector source,
                       CISTPOperator& partner, typename Geometry::Vector output)
    requires(kAbelianTR && !kAbelianReal)
  {
    const auto& from = DistributedSpace();
    Phase([&] {
      CheckTimeReversedPartner(partner);
      const auto& to = partner.DistributedSpace();
      from.ValidateVector(source);
      to.ValidateVector(output);
      from.WithLocal(source, [&](auto x) {
        to.WithLocal(output, [&](auto y) {
          ArrayRequire(!y.Overlaps(x), ArrayErrorCode::kAliasing);
        });
      });
    });
    const auto& to = partner.DistributedSpace();
    from.MatchBank(source);
    to.MatchBank(output);
    if (context_->Size() == 1) {
      from.WithLocal(source, [&](auto x) {
        to.WithLocal(output, [&](auto y) {
          MapTimeReversedRows(partner, 0, y,
                              [&](std::size_t row) { return x.At({row}); });
        });
      });
      return;
    }
    const auto array = source.Array();
    const auto source_begin = from.LocalBegin();
    const auto target_begin = to.LocalBegin();
    array.OpenRemoteAccess();
    try {
      Phase([&] {
        from.WithLocal(source, [&](auto x) {
          to.WithLocal(output, [&](auto y) {
            struct Read {
              std::size_t source, target;
              unsigned phase;
            };
            constexpr auto kBatch = 128UZ;
            std::array<Read, kBatch> pending;
            std::array<std::size_t, kBatch> columns;
            std::array<T, kBatch> values;
            const auto store = [&](std::size_t row, unsigned phase, T value) {
              y.At({row}) = MonomialQuarterTurn(phase, std::conj(value));
            };
            for (auto row = 0UZ; row < y.Size();) {
              auto count = 0UZ;
              for (; row < y.Size() && count < kBatch; ++row) {
                const auto [preimage, phase] =
                    TimeReversedPreimage(partner, target_begin + row);
                if (preimage >= source_begin &&
                    preimage - source_begin < x.Size()) {
                  store(row, phase, x.At({preimage - source_begin}));
                } else {
                  pending[count++] = {preimage, row, phase};
                }
              }
              if (!count) {
                continue;
              }
              const auto requests = std::span(pending).first(count);
              std::ranges::sort(requests, {}, &Read::source);
              for (auto i = 0UZ; i < count; ++i) {
                columns[i] = requests[i].source;
              }
              array.GetRowElementsInto(source.FirstColumn(),
                                       std::span(columns).first(count),
                                       std::span(values).first(count));
              for (auto i = 0UZ; i < count; ++i) {
                store(requests[i].target, requests[i].phase, values[i]);
              }
            }
          });
        });
      });
    } catch (...) {
      array.CloseRemoteAccess();
      throw;
    }
    array.CloseRemoteAccess();
  }
  unsigned Row() const
    requires kCoupled
  {
    return coupled_space_->Row();
  }
  // The odd-electron partner row uses the same coefficient addresses. Its
  // exterior-power phases are part of the prepared basis, even for complex T.
  void CopyPartnerRowInto(NDArray<const T, 2> source,
                          const CISTPOperator& partner,
                          NDArray<T, 2> output) const
    requires kCoupled
  {
    ArrayRequire(!context_, ArrayErrorCode::kLayout);
    CheckPartnerRow(partner);
    partner.ValidateBlock(source, output, Dimension());
    CheckOutput(output);
    CopyInto(source, output);
  }

  // Collective on the common context. Every coefficient remains on its owner.
  void CopyPartnerRowInto(typename Geometry::ConstBlock source,
                          const CISTPOperator& partner,
                          typename Geometry::Block output) const
    requires kCoupled
  {
    const auto& from = DistributedSpace();
    Phase([&] {
      CheckPartnerRow(partner);
      const auto& to = partner.DistributedSpace();
      ArrayRequire(from.LocalBegin() == to.LocalBegin(),
                   ArrayErrorCode::kLayout);
      from.WithLocal(source, [&](auto x) {
        to.WithLocal(output, [&](auto y) {
          partner.ValidateBlock(x, y, from.LocalRows());
          CheckOutput(y);
        });
      });
    });
    const auto& to = partner.DistributedSpace();
    from.MatchBank(source);
    to.MatchBank(output);
    Phase([&] {
      from.WithLocal(source, [&](auto x) {
        to.WithLocal(output, [&](auto y) { CopyInto(x, y); });
      });
    });
  }

  std::size_t Dimension() const {
    if constexpr (kCSF) {
      return csf_space_->Dimension();
    }
    if constexpr (kCoupled) {
      return coupled_space_->Dimension();
    }
    return SectorDimension(0, active_irrep_);
  }
  void UnrankInto(std::size_t row,
                  std::span<CIDeterminantSpace::Word> bits) const
    requires(!kCoupled && !kCSF && !kAbelianReal)
  {
    Unrank(0, active_irrep_, row, bits);
  }
  void BasisPathInto(std::size_t row, std::span<CISpinStep> path) const
    requires kCSF
  {
    csf_space_->PathInto(row, path);
  }
  template <class F>
  void ForBasisDeterminants(std::size_t row,
                            std::span<CIDeterminantSpace::Word> bits, F&& use)
    requires kSpatial
  {
    if constexpr (kCSF) {
      csf_space_->ForDeterminants(row, bits, std::forward<F>(use));
    } else {
      UnrankInto(row, bits);
      use(bits, 1.);
    }
  }
  // Local graph metadata operation, also for distributed operators. Rows
  // passed to the callback are global addresses in the destination sector.
  template <class F>
  void ForBasisGenerator(std::size_t ket, std::size_t p, std::size_t q,
                         const CISTPOperator& destination, F&& use)
    requires kCSF
  {
    CheckDensityFrame(destination);
    csf_space_->ForGenerator(ket, p, q, *destination.csf_space_,
                             std::forward<F>(use));
  }
  std::array<double, 2> BasisComponentsInto(
      std::size_t row, std::span<CIDeterminantSpace::Word> first,
      std::span<CIDeterminantSpace::Word> second) const
    requires kCoupled
  {
    return coupled_space_->ComponentsInto(row, first, second);
  }
  std::array<std::complex<double>, 2> BasisComponentsInto(
      std::size_t row, std::span<CIDeterminantSpace::Word> first,
      std::span<CIDeterminantSpace::Word> second) const
    requires kAbelianReal
  {
    ArrayRequire(first.size() == second.size() &&
                     !ArrayRangesOverlap(first.data(), first.size_bytes(),
                                         second.data(), second.size_bytes()),
                 ArrayErrorCode::kAliasing);
    const auto weights = RealBasisWeights(row, first, second);
    return {DecodeRealWeight(weights[0]), weights[1] == kNoWeight
                                              ? DensityScalar{}
                                              : DecodeRealWeight(weights[1])};
  }
  const Geometry& DistributedSpace() const {
    ArrayRequire(geometry_.has_value(), ArrayErrorCode::kLayout);
    return *geometry_;
  }
  // The logical coefficient order and Hamiltonian, independent of GA layout.
  std::array<std::uint64_t, 4> CoefficientBasisIdentity() const {
    ArrayRequire(geometry_.has_value(), ArrayErrorCode::kLayout);
    return basis_identity_;
  }
  std::size_t Bytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t PeakBytes() const {
    return budget_.Stats().peak_bytes;
  }
  CIAction Action() const {
    if constexpr (kCSF) {
      if (graph_) {
        return CIAction::kGraph;
      }
    }
    return options_.action;
  }
  std::size_t CachedLinkBytes() const {
    if constexpr (kCSF) {
      if (graph_) {
        return graph_->CachedLinkBytes();
      }
    }
    return cached_link_bytes_;
  }

  // Upper bound for caller-owned scratch. This query is rank-local.
  std::size_t SparseWorkspaceEntries(CISparseBlockView<T> input) {
    const auto first = geometry_ ? geometry_->LocalBegin() : 0;
    CheckSparseBlock(input, geometry_ ? geometry_->LocalRows() : Dimension());
    if (!h_.electrons || Action() == CIAction::kBinSim) {
      return 0;
    }
    if constexpr (kCSF) {
      if (graph_) {
        return 0;
      }
    }
    auto components = ArrayMultiply(input.rows.size(), BasisComponentsBound());
    if constexpr (kCSF) {
      components = 0;
      for (auto row : input.rows) {
        ForBasisDeterminants(first + row, bits_.Span(), [&](auto, double) {
          components = ArraySizeAdd(components, 1);
        });
      }
    }
    const auto pairs =
        h_.electrons < 2 ? 0 : CIDeterminantSpace::Dimension(h_.electrons, 2);
    const auto singles = FirstSigmaDegree() == 1 ? h_.electrons : 0;
    return ArrayMultiply(components, ArraySizeAdd(singles, pairs));
  }

  // Writes every output row even when the input has only a few coordinates.
  void ApplySparseBlock(CISparseBlockView<T> input, NDArray<T, 2> output,
                        std::span<SparseEntry> scratch) {
    ArrayRequire(!context_, ArrayErrorCode::kLayout);
    ApplySparseOwnerBlock(input, output, Dimension(), 0, scratch);
  }

  // Collective. The sparse input addresses are relative to LocalBegin().
  void ApplySparseBlock(CISparseBlockView<T> input,
                        typename Geometry::Block output,
                        std::span<SparseEntry> scratch) {
    const auto& geometry = DistributedSpace();
    Phase([&] { geometry.ValidateBlock(output); });
    geometry.MatchBank(output);
    geometry.WithLocal(output, [&](auto local) {
      ApplySparseOwnerBlock(input, local, geometry.LocalRows(),
                            geometry.LocalBegin(), scratch);
    });
  }

  void ApplyBlock(NDArray<const T, 2> x, NDArray<T, 2> y) {
    ArrayRequire(!context_, ArrayErrorCode::kLayout);
    ValidateBlock(x, y, Dimension());
    ApplyOwnerBlock(x, y, 0);
  }
  void operator()(NDArray<const T, 1> x, NDArray<T, 1> y) {
    ApplyBlock({x.Storage(),
                {x.Size(), 1},
                {x.strides()[0], 0},
                x.Origin(),
                x.IsConjugated()},
               {y.Storage(), {y.Size(), 1}, {y.strides()[0], 0}, y.Origin()});
  }
  void ApplyBlock(typename Geometry::template View<const T, 2> x,
                  typename Geometry::Block y) {
    const auto& geometry = DistributedSpace();
    Phase([&] {
      geometry.WithLocal(x, [&](auto from) {
        geometry.WithLocal(
            y, [&](auto to) { ValidateBlock(from, to, geometry.LocalRows()); });
      });
    });
    geometry.MatchBank(x);
    geometry.MatchBank(y);
    geometry.WithLocal(x, [&](auto from) {
      geometry.WithLocal(y, [&](auto to) {
        ApplyOwnerBlock(from, to, geometry.LocalBegin());
      });
    });
  }
  void operator()(typename Geometry::ConstVector x,
                  typename Geometry::Vector y) {
    const auto& geometry = DistributedSpace();
    Phase([&] {
      geometry.WithLocal(x, [&](auto from) {
        geometry.WithLocal(y, [&](auto to) {
          ValidateBlock(ColumnBlock(from), ColumnBlock(to),
                        geometry.LocalRows());
        });
      });
    });
    geometry.MatchBank(x);
    geometry.MatchBank(y);
    geometry.WithLocal(x, [&](auto from) {
      geometry.WithLocal(y, [&](auto to) {
        ApplyOwnerBlock(ColumnBlock(from), ColumnBlock(to),
                        geometry.LocalBegin());
      });
    });
  }

  // Active spin-orbital densities in the operator's prepared sector and mode
  // order. D[p,q] = <bra|a†_q a_p|ket>, G[p,q,r,s] = <bra|a†_r a†_s a_q
  // a_p|ket>.
  void RDM1Into(NDArray<const T, 1> bra, NDArray<const T, 1> ket,
                NDArray<DensityScalar, 2> output) {
    RDM1Into(bra, *this, ket, output);
  }
  void RDM2Into(NDArray<const T, 1> bra, NDArray<const T, 1> ket,
                NDArray<DensityScalar, 4> output) {
    RDM2Into(bra, *this, ket, output);
  }
  // The ket may belong to another sector in the same active orbital frame.
  void RDM1Into(NDArray<const T, 1> bra, CISTPOperator& ket_operator,
                NDArray<const T, 1> ket, NDArray<DensityScalar, 2> output) {
    ArrayRequire(!context_, ArrayErrorCode::kLayout);
    DensityInto(bra, ket_operator, ket, output, 0, 0, 0,
                this == &ket_operator && SameDensityView(bra, ket));
  }
  void RDM2Into(NDArray<const T, 1> bra, CISTPOperator& ket_operator,
                NDArray<const T, 1> ket, NDArray<DensityScalar, 4> output) {
    ArrayRequire(!context_, ArrayErrorCode::kLayout);
    DensityInto(bra, ket_operator, ket, output, 0, 0, 0,
                this == &ket_operator && SameDensityView(bra, ket));
  }

  // Collective. Only root supplies the output; coefficient banks stay owned.
  void RDM1Into(typename Geometry::ConstVector bra,
                typename Geometry::ConstVector ket,
                NDArray<DensityScalar, 2> output, int root = 0) {
    RDM1Into(bra, *this, ket, output, root);
  }
  void RDM2Into(typename Geometry::ConstVector bra,
                typename Geometry::ConstVector ket,
                NDArray<DensityScalar, 4> output, int root = 0) {
    RDM2Into(bra, *this, ket, output, root);
  }
  void RDM1Into(typename Geometry::ConstVector bra, CISTPOperator& ket_operator,
                typename Geometry::ConstVector ket,
                NDArray<DensityScalar, 2> output, int root = 0) {
    DistributedDensityInto(bra, ket_operator, ket, output, root);
  }
  void RDM2Into(typename Geometry::ConstVector bra, CISTPOperator& ket_operator,
                typename Geometry::ConstVector ket,
                NDArray<DensityScalar, 4> output, int root = 0) {
    DistributedDensityInto(bra, ket_operator, ket, output, root);
  }

  // Packed colex Gram RDM/TRDM of degree k in [1, 4]:
  //   output[P, Q] = <bra | a†_{p_1}...a†_{p_k} a_{q_k}...a_{q_1} | ket>.
  template <std::size_t degree>
  void PackedRDMInto(NDArray<const T, 1> bra, NDArray<const T, 1> ket,
                     NDArray<DensityScalar, 2> output) {
    PackedRDMInto<degree>(bra, *this, ket, output);
  }
  template <std::size_t degree>
  void PackedRDMInto(NDArray<const T, 1> bra, CISTPOperator& ket_operator,
                     NDArray<const T, 1> ket,
                     NDArray<DensityScalar, 2> output) {
    ArrayRequire(!context_, ArrayErrorCode::kLayout);
    GramDensityInto<degree>(bra, ket_operator, ket, output, 0, 0, 0,
                            this == &ket_operator && SameDensityView(bra, ket));
  }
  template <std::size_t degree>
  void PackedRDMInto(typename Geometry::ConstVector bra,
                     typename Geometry::ConstVector ket,
                     NDArray<DensityScalar, 2> output, int root = 0) {
    PackedRDMInto<degree>(bra, *this, ket, output, root);
  }
  template <std::size_t degree>
  void PackedRDMInto(typename Geometry::ConstVector bra,
                     CISTPOperator& ket_operator,
                     typename Geometry::ConstVector ket,
                     NDArray<DensityScalar, 2> output, int root = 0) {
    WithDensityVectors(bra, ket_operator, ket, 16 + degree, root,
                       [&](auto left, auto right, auto first_left,
                           auto first_right, bool share) {
                         GramDensityInto<degree>(left, ket_operator, right,
                                                 output, first_left,
                                                 first_right, root, share);
                       });
  }

  // Raw SGF axes follow the written operator order C...C D...D.
  template <std::size_t degree>
  void RawRDMInto(NDArray<const T, 1> bra, NDArray<const T, 1> ket,
                  NDArray<DensityScalar, 2 * degree> output) {
    RawRDMInto<degree>(bra, *this, ket, output);
  }
  template <std::size_t degree>
  void RawRDMInto(NDArray<const T, 1> bra, CISTPOperator& ket_operator,
                  NDArray<const T, 1> ket,
                  NDArray<DensityScalar, 2 * degree> output) {
    ArrayRequire(!context_, ArrayErrorCode::kLayout);
    RawDensityInto<degree>(bra, ket_operator, ket, output, 0, 0, 0,
                           this == &ket_operator && SameDensityView(bra, ket));
  }
  template <std::size_t degree>
  void RawRDMInto(typename Geometry::ConstVector bra,
                  typename Geometry::ConstVector ket,
                  NDArray<DensityScalar, 2 * degree> output, int root = 0) {
    RawRDMInto<degree>(bra, *this, ket, output, root);
  }
  template <std::size_t degree>
  void RawRDMInto(typename Geometry::ConstVector bra,
                  CISTPOperator& ket_operator,
                  typename Geometry::ConstVector ket,
                  NDArray<DensityScalar, 2 * degree> output, int root = 0) {
    WithDensityVectors(bra, ket_operator, ket, 8 + degree, root,
                       [&](auto left, auto right, auto first_left,
                           auto first_right, bool share) {
                         RawDensityInto<degree>(left, ket_operator, right,
                                                output, first_left, first_right,
                                                root, share);
                       });
  }

  // Active spatial densities, summed over spin in the RDM1Into/RDM2Into
  // index order. Both operators must select the native CSF graph.
  void SpinFreeRDMInto(NDArray<const T, 1> bra, NDArray<const T, 1> ket,
                       NDArray<T, 2> one, NDArray<T, 4> two)
    requires kCSF
  {
    SpinFreeRDMInto(bra, *this, ket, one, two);
  }
  void SpinFreeRDMInto(NDArray<const T, 1> bra, CISTPOperator& ket_operator,
                       NDArray<const T, 1> ket, NDArray<T, 2> one,
                       NDArray<T, 4> two)
    requires kCSF
  {
    ArrayRequire(!context_, ArrayErrorCode::kLayout);
    SpinFreeDensityInto(bra, ket_operator, ket, one, two, 0,
                        this == &ket_operator && SameDensityView(bra, ket));
  }

  // Collective. Only root supplies the two spatial output views.
  void SpinFreeRDMInto(typename Geometry::ConstVector bra,
                       typename Geometry::ConstVector ket, NDArray<T, 2> one,
                       NDArray<T, 4> two, int root = 0)
    requires kCSF
  {
    SpinFreeRDMInto(bra, *this, ket, one, two, root);
  }
  void SpinFreeRDMInto(typename Geometry::ConstVector bra,
                       CISTPOperator& ket_operator,
                       typename Geometry::ConstVector ket, NDArray<T, 2> one,
                       NDArray<T, 4> two, int root = 0)
    requires kCSF
  {
    WithDensityVectors(bra, ket_operator, ket, 0, root,
                       [&](auto left, auto right, auto, auto, bool share) {
                         SpinFreeDensityInto(left, ket_operator, right, one,
                                             two, root, share);
                       });
  }

  // Canonical normal-ordered spin-free 1-4 RDMs/TRDMs in the native CSF graph:
  //   rdm_k[p_1,...,p_k, q_1,...,q_k] = <bra | e_{p_1 q_1,...,p_k q_k} | ket>.
  void SpinFreeCanonicalRDMsInto(NDArray<const T, 1> bra,
                                 NDArray<const T, 1> ket,
                                 const CISpinFreeRDMOutputs<T>& outputs)
    requires kCSF
  {
    SpinFreeCanonicalRDMsInto(bra, *this, ket, outputs);
  }
  void SpinFreeCanonicalRDMsInto(NDArray<const T, 1> bra,
                                 CISTPOperator& ket_operator,
                                 NDArray<const T, 1> ket,
                                 const CISpinFreeRDMOutputs<T>& outputs)
    requires kCSF
  {
    ArrayRequire(!context_, ArrayErrorCode::kLayout);
    CheckDensityFrame(ket_operator);
    CISpinFreeCanonicalRDMsFromCSFInto<Group>(
        h_.AlphaModes(), h_.electrons, csf_space_->TwiceSpin(),
        csf_space_->TargetIrrep(), bra, 0, ket_operator.csf_space_->TwiceSpin(),
        ket_operator.csf_space_->TargetIrrep(), ket, 0,
        csf_space_->OrbitalLabels(), false, budget_.GetAllocator(), nullptr, 0,
        outputs, outputs.MaxDegree());
  }
  void SpinFreeCanonicalRDMsInto(typename Geometry::ConstVector bra,
                                 typename Geometry::ConstVector ket,
                                 const CISpinFreeRDMOutputs<T>& outputs,
                                 int root = 0)
    requires kCSF
  {
    SpinFreeCanonicalRDMsInto(bra, *this, ket, outputs, root);
  }
  void SpinFreeCanonicalRDMsInto(typename Geometry::ConstVector bra,
                                 CISTPOperator& ket_operator,
                                 typename Geometry::ConstVector ket,
                                 const CISpinFreeRDMOutputs<T>& outputs,
                                 int root = 0)
    requires kCSF
  {
    std::uint64_t max_deg =
        !context_ || context_->Rank() == root ? outputs.MaxDegree() : 0;
    if (context_ && context_->Size() > 1) {
      context_->Broadcast(std::span(&max_deg, 1), root);
    }
    WithDensityVectors(
        bra, ket_operator, ket, 24 + max_deg, root,
        [&](auto left, auto right, auto first_left, auto first_right, bool) {
          Phase([&] { CheckDensityFrame(ket_operator); });
          CISpinFreeCanonicalRDMsFromCSFInto<Group>(
              h_.AlphaModes(), h_.electrons, csf_space_->TwiceSpin(),
              csf_space_->TargetIrrep(), left, first_left,
              ket_operator.csf_space_->TwiceSpin(),
              ket_operator.csf_space_->TargetIrrep(), right, first_right,
              csf_space_->OrbitalLabels(), true, budget_.GetAllocator(),
              context_, root, outputs, as<std::size_t>(max_deg));
        });
  }

  // For a distributed operator, output is the caller's owner-local diagonal.
  void DiagonalInto(NDArray<double, 1> output) {
    const auto rows = geometry_ ? geometry_->LocalRows() : Dimension();
    const auto first = geometry_ ? geometry_->LocalBegin() : 0;
    Phase([&] {
      ArrayRequire(output.Size() == rows, ArrayErrorCode::kShape);
      CheckOutput(output);
      if constexpr (!kCSF) {
        if (binsim_ && binsim_->CopyDiagonal(output, *this)) {
          return;
        }
      }
      if constexpr (kCSF) {
        if (graph_ && rows >= 1024 && csf_space_->Orbitals() <= 64) {
          ForEachWorker(CIThreads(), [&](int worker, int team) {
            std::array<CISpinStep, 64> steps;
            auto path = std::span(steps).first(csf_space_->Orbitals());
            auto end = PartitionOffset(rows, team, worker + 1);
            for (auto i = PartitionOffset(rows, team, worker); i < end; ++i) {
              output.At({i}) = csf_space_->Diagonal(h_, first + i, path);
            }
          });
          return;
        }
      }
      auto bits = bits_.Span();
      for (std::size_t i = 0; i < rows; ++i) {
        if constexpr (kCSF) {
          output.At({i}) = csf_space_->Diagonal(h_, first + i);
        } else if constexpr (kCoupled) {
          auto partner = scratch_bits_.Span();
          const auto weights = BasisComponentsInto(first + i, bits, partner);
          auto value = weights[0] * weights[0] *
                       std::real(CIDeterminantDiagonal(h_, bits, modes_));
          if (weights[1]) {
            value += weights[1] * weights[1] *
                         std::real(CIDeterminantDiagonal(h_, partner, modes_)) +
                     2. * weights[0] * weights[1] *
                         std::real(coupled_space_->PairElement(h_, bits));
          }
          output.At({i}) = value;
        } else if constexpr (kAbelianReal) {
          output.At({i}) = RealBasisDiagonal(first + i);
        } else {
          UnrankInto(first + i, bits);
          output.At({i}) = std::real(CIDeterminantDiagonal(h_, bits, modes_));
        }
      }
    });
  }

  // Local size query. The projected matrix and the panel are caller-owned.
  std::size_t CSFProjectedWorkspaceElements(std::size_t selected) const
    requires kCSF
  {
    ArrayRequire(graph_.has_value(), ArrayErrorCode::kLayout);
    ArrayRequire(selected <= Dimension(), ArrayErrorCode::kBounds);
    return graph_->ProjectedWorkspaceElements(selected);
  }

  // Overwrite the row-major principal block in sorted global CSF row order.
  // Collective with identical addresses and a replicated result under MPI.
  void CSFProjectedMatrixInto(std::span<const std::size_t> selected,
                              NDArray<T, 2> output, std::span<T> workspace)
    requires kCSF
  {
    Phase([&] {
      const auto length = selected.size();
      ArrayRequire(output.shape()[0] == length && output.shape()[1] == length,
                   ArrayErrorCode::kShape);
      ArrayRequire(workspace.size() >= CSFProjectedWorkspaceElements(length),
                   ArrayErrorCode::kWorkspace);
      ArrayRequire(output.IsContiguous() && !output.IsConjugated(),
                   ArrayErrorCode::kLayout);
      ArrayRequire(selected.empty() ||
                       (selected.back() < Dimension() &&
                        std::ranges::adjacent_find(
                            selected, [](auto a, auto b) { return a >= b; }) ==
                            selected.end()),
                   ArrayErrorCode::kBounds);
      const NDArray<T, 1> panel(workspace, {workspace.size()});
      CheckOutput(output, panel);
      CheckOutput(panel);
      ArrayCheckScratch(selected, output, panel);
    });
    const bool distributed = context_ && context_->Size() > 1;
    if (distributed) {
      context_->Match(selected, ArrayMpiTypeTag<T>(), -1);
      context_->Sum(std::span(output.data(), output.Size()), [&] {
        graph_->ProjectInto(selected, output, workspace, context_->Rank(),
                            context_->Size());
      });
    } else {
      graph_->ProjectInto(selected, output, workspace, 0, 1);
    }
    for (std::size_t i = 0; i < selected.size(); ++i) {
      output.At({i, i}) += T(h_.core_energy);
    }
  }

  EigenSolverReport SolveInto(
      typename Geometry::template View<const T, 2> initial,
      std::span<double> values, typename Geometry::Block out,
      std::span<EigenRootReport> roots, const EigenSolverOptions& options,
      SolverWorkspace<Geometry>& workspace, std::span<double> owner_diagonal) {
    const auto& geometry = DistributedSpace();
    const auto diagonal = PrepareDavidsonDiagonal(
        geometry, initial, out, values, roots, workspace, owner_diagonal);
    return SolveWithDiagonal(geometry, diagonal, initial, values, out, roots,
                             options, workspace);
  }

  std::size_t DirectWorkspaceBytes() const {
    return ArraySizeAdd(
        CIDeterminantOperator<T, H>::Bytes(modes_, h_.electrons),
        ArrayMultiply(CIDeterminantSpace::Dimension(modes_, h_.electrons),
                      sizeof(T)));
  }

  // Share the symmetry projection with STP. Apply the Hamiltonian through
  // Slater–Condon determinant columns and write only the owned sector rows.
  EigenSolverReport SolveDeterminantInto(
      typename Geometry::template View<const T, 2> initial,
      std::span<double> values, typename Geometry::Block out,
      std::span<EigenRootReport> roots, const EigenSolverOptions& options,
      SolverWorkspace<Geometry>& workspace, std::span<double> owner_diagonal,
      std::size_t cache_limit = 0)
    requires std::same_as<T, IntegralScalar>
  {
    const auto& geometry = DistributedSpace();
    const auto diagonal = PrepareDavidsonDiagonal(
        geometry, initial, out, values, roots, workspace, owner_diagonal);
    std::optional<CIDeterminantOperator<T, H>> direct;
    Buffer<T> amplitudes;
    constexpr bool kCacheable = kCSF && std::same_as<T, double>;
    struct Entry {
      std::size_t target;
      double value;
    };
    struct Column {
      std::size_t slot, size;
    };
    Buffer<T> column_values;
    Buffer<std::uint16_t> column_targets;
    Buffer<Column> columns;
    std::size_t width = 0;
    Buffer<Entry> cached_components;
    Buffer<std::size_t> component_offsets;
    Buffer<T> determinant_images;
    Buffer<std::uint8_t> image_ready;
    const auto components = [&](std::size_t row, auto&& use) {
      const auto bits = bits_.Span();
      if constexpr (kCSF) {
        ForBasisDeterminants(row, bits, use);
      } else if constexpr (kCoupled) {
        const auto partner = scratch_bits_.Span();
        const auto weights = BasisComponentsInto(row, bits, partner);
        use(bits, weights[0]);
        if (weights[1]) {
          use(partner, weights[1]);
        }
      } else {
        UnrankInto(row, bits);
        use(bits, 1.);
      }
    };
    Phase([&] {
      const auto limit = DirectWorkspaceBytes();
      ArrayRequire(limit <= budget_.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      const auto allocator = budget_.GetAllocator();
      direct.emplace(h_, allocator, limit);
      amplitudes =
          AllocateSolverBuffer<T>(allocator, direct->Space().Dimension());
      if constexpr (kCacheable) {
        const auto dimension = direct->Space().Dimension();
        const auto rows = geometry.LocalRows();
        // shortcut: use the streaming path beyond the measured range of
        // the determinant-address table.
        if (!cache_limit || dimension < 64 || dimension > 8192 || !rows) {
          return;
        }
        const auto offsets_count = ArraySizeAdd(rows, 1);
        const auto offsets_bytes =
            ArrayMultiply(offsets_count, sizeof(std::size_t));
        const auto room = std::min(cache_limit, budget_.AvailableBytes());
        if (offsets_bytes > room) {
          return;
        }
        auto offsets =
            Buffer<std::size_t>::CreateForOverwrite(allocator, offsets_count);
        if (!offsets) {
          return;
        }
        auto index = offsets.Value().Span();
        const auto first = geometry.LocalBegin();
        std::size_t count = 0;
        for (auto i = 0UZ; i < rows; ++i) {
          index[i] = count;
          components(first + i,
                     [&](auto, double) { count = ArraySizeAdd(count, 1); });
        }
        index[rows] = count;
        const auto component_bytes = ArrayMultiply(count, sizeof(Entry));
        if (component_bytes > room - offsets_bytes) {
          return;
        }
        auto links = Buffer<Entry>::CreateForOverwrite(allocator, count);
        if (!links) {
          return;
        }
        // Forward and adjoint projection visit the same owner-local
        // Slater determinants in the original CSF expansion order.
        auto entries = links.Value().Span();
        for (auto i = 0UZ; i < rows; ++i) {
          auto cursor = index[i];
          components(first + i, [&](auto occupation, double weight) {
            ArrayRequire(cursor < index[i + 1], ArrayErrorCode::kBounds);
            entries[cursor++] = {direct->Space().RankOccupation(occupation),
                                 weight};
          });
          ArrayRequire(cursor == index[i + 1], ArrayErrorCode::kBounds);
        }
        cached_components = std::move(links).Value();
        component_offsets = std::move(offsets).Value();
        cache_limit -= ArraySizeAdd(offsets_bytes, component_bytes);
        const auto table_bytes = ArrayMultiply(dimension, sizeof(Column));
        if (table_bytes <= std::min(cache_limit, budget_.AvailableBytes())) {
          auto table = Buffer<Column>::CreateForOverwrite(allocator, dimension);
          if (table) {
            auto slots = table.Value().Span();
            std::ranges::fill(slots, Column{});
            std::size_t used = 0;
            // Only the determinants supporting owned CSFs need output columns.
            for (const auto& component : cached_components.Span()) {
              auto& slot = slots[component.target].slot;
              if (!slot) {
                slot = ++used;
              }
            }
            const auto occupied = direct->Space().Electrons();
            const auto empty = direct->Space().Modes() - occupied;
            const auto singles = ArrayMultiply(occupied, empty);
            const auto doubles =
                ArrayMultiply(PairCount(occupied, PairKind::kAntisymmetric),
                              PairCount(empty, PairKind::kAntisymmetric));
            width = ArraySizeAdd(1, ArraySizeAdd(singles, doubles));
            const auto entries = ArrayMultiply(used, width);
            // The cache's determinant dimension is limited to 8192 above.
            const auto bytes =
                ArrayMultiply(entries, sizeof(T) + sizeof(std::uint16_t));
            if (bytes <=
                std::min(cache_limit - table_bytes, budget_.AvailableBytes())) {
              auto targets =
                  Buffer<std::uint16_t>::CreateForOverwrite(allocator, entries);
              auto values = Buffer<T>::CreateForOverwrite(allocator, entries);
              if (targets && values) {
                column_targets = std::move(targets).Value();
                column_values = std::move(values).Value();
                columns = std::move(table).Value();
                cache_limit -= ArraySizeAdd(table_bytes, bytes);
              }
            }
          }
        }
        const auto image_bytes =
            ArrayMultiply(dimension, sizeof(T) + sizeof(std::uint8_t));
        if (image_bytes <= std::min(cache_limit, budget_.AvailableBytes())) {
          auto images = Buffer<T>::CreateForOverwrite(allocator, dimension);
          auto ready =
              Buffer<std::uint8_t>::CreateForOverwrite(allocator, dimension);
          if (images && ready) {
            determinant_images = std::move(images).Value();
            image_ready = std::move(ready).Value();
          }
        }
      }
    });
    const auto visit_addresses = [&](std::size_t local, auto&& use) {
      if constexpr (kCacheable) {
        if (component_offsets.Size()) {
          const auto offsets = component_offsets.Span();
          const auto row = cached_components.Span().subspan(
              offsets[local], offsets[local + 1] - offsets[local]);
          for (const auto& [address, weight] : row) {
            use(address, weight);
          }
          return;
        }
      }
      components(geometry.LocalBegin() + local,
                 [&](auto occupation, double weight) {
                   use(direct->Space().RankOccupation(occupation), weight);
                 });
    };
    const auto cached_value = [&](std::size_t offset, std::size_t count) {
      const auto targets = column_targets.Span().subspan(offset, count);
      const auto values = column_values.Span().subspan(offset, count);
      const auto input = amplitudes.Span();
      T value{};
      for (auto k = 0UZ; k < count; ++k) {
        value += ArrayConjugate(values[k]) * input[targets[k]];
      }
      return value;
    };
    const auto determinant_value = [&](std::size_t address) {
      if constexpr (kCacheable) {
        if (columns.Size()) {
          // The Hamiltonian is fixed for this eigensolve. Keep the emitted
          // order so cached and streamed columns use the same summation.
          auto& [slot, count] = columns.Span()[address];
          const auto offset = (slot - 1) * width;
          const auto targets = column_targets.Span().subspan(offset, width);
          const auto values = column_values.Span().subspan(offset, width);
          if (!count) {
            direct->ForColumn(address, [&](std::size_t target, T entry) {
              ArrayRequire(count < values.size(), ArrayErrorCode::kBounds);
              targets[count] = as<std::uint16_t>(target);
              values[count++] = entry;
            });
          }
          return cached_value(offset, count);
        }
      }
      T value{};
      direct->ForColumn(address, [&](std::size_t target, T entry) {
        value += ArrayConjugate(entry) * amplitudes.Span()[target];
      });
      return value;
    };
    const auto image_value = [&](std::size_t address) {
      if constexpr (kCacheable) {
        if (image_ready.Size()) {
          auto& ready = image_ready.Span()[address];
          auto& value = determinant_images.Span()[address];
          if (!ready) {
            value = determinant_value(address);
            ready = 1;
          }
          return value;
        }
      }
      return determinant_value(address);
    };
    const auto project_image = [&](auto to, const auto& image) {
      for (auto i = 0UZ; i < to.Size(); ++i) {
        T value{};
        visit_addresses(i, [&](std::size_t address, double weight) {
          value += weight * image(address);
        });
        to.At({i}) = value;
      }
    };
#ifdef _OPENMP
    const auto image_threads = [&] {
      if constexpr (kCacheable) {
        if (image_ready.Size() && columns.Size() && !omp_get_level()) {
          const auto used = column_values.Size() / width;
          // Keep cache dot products coarse enough to amortize an OpenMP team.
          return std::max(
              1, std::min(ThreadingFor(context_->Policy()).outer_threads,
                          as<int>(used / 64)));
        }
      }
      return 1;
    }();
    bool columns_ready = false;
#endif
    auto action = [&](typename Geometry::ConstVector x,
                      typename Geometry::Vector y) {
      context_->Sum(amplitudes.Span(), [&] {
        std::ranges::fill(amplitudes.Span(), T{});
        geometry.WithLocal(x, [&](auto from) {
          for (auto i = 0UZ; i < from.Size(); ++i) {
            const auto v = from.At({i});
            if (v != T{}) {
              visit_addresses(i, [&](std::size_t address, double weight) {
                amplitudes.Span()[address] += weight * v;
              });
            }
          }
        });
      });
      Phase([&] {
#ifdef _OPENMP
        if constexpr (kCacheable) {
          if (image_threads > 1 && columns_ready) {
            auto images = determinant_images.Span();
            const auto metadata = columns.Span();
#pragma omp parallel for num_threads(image_threads) schedule(static)
            for (auto address = 0UZ; address < metadata.size(); ++address) {
              const auto [slot, count] = metadata[address];
              if (slot) {
                images[address] = cached_value((slot - 1) * width, count);
              }
            }
            geometry.WithLocal(y, [&](auto to) {
              project_image(to, [&](auto address) { return images[address]; });
            });
            return;
          }
        }
#endif
        // Several CSFs can share a determinant. Its image is valid only for x.
        std::ranges::fill(image_ready.Span(), std::uint8_t{});
        geometry.WithLocal(y, [&](auto to) { project_image(to, image_value); });
#ifdef _OPENMP
        // The first projection initializes every occupied cache slot.
        if constexpr (kCacheable) {
          columns_ready = true;
        }
#endif
      });
    };
    const auto precondition = [&](auto residual, auto direction,
                                  SolverStep step) {
      geometry.WithLocal(residual, [&](auto from) {
        geometry.WithLocal(direction,
                           [&](auto to) { diagonal(from, to, step); });
      });
    };
    return DavidsonInto(geometry, action, precondition, initial, values, out,
                        roots, options, workspace);
  }

  // Peak preparation scratch, charged to the operator budget. The caller
  // admits the coefficient banks, diagonal, and Davidson workspace separately.
  std::size_t CSFGuessWorkspaceBytes(
      std::size_t selected,
      CISpinCSFPreconditioner method = CISpinCSFPreconditioner::kDiagonal) const
    requires kCSF
  {
    return CSFGuessBytes(selected, CSFGuessPlan(selected).Bytes(), method);
  }

  // The initial bank is scratch with one column per requested root. Choose the
  // lowest diagonals in this sector, breaking ties by global CSF address.
  template <class Space, auto tail = nullptr>
    requires(kCSF && (std::same_as<Space, NDArraySpace<T>> ||
                      std::same_as<Space, Geometry>))
  EigenSolverReport SolveWithCSFGuessInto(
      const Space& space, std::size_t selected, typename Space::Block initial,
      std::span<double> values, typename Space::Block out,
      std::span<EigenRootReport> roots, const EigenSolverOptions& options,
      SolverWorkspace<Space>& workspace, std::span<double> owner_diagonal,
      CISpinCSFPreconditioner method = CISpinCSFPreconditioner::kDiagonal) {
    Phase([&] {
      if constexpr (std::same_as<Space, Geometry>) {
        ArrayRequire(&space == &DistributedSpace(), ArrayErrorCode::kLayout);
      } else {
        ArrayRequire(!context_ && space.Dimension() == Dimension(),
                     ArrayErrorCode::kLayout);
      }
      options.Validate(Dimension());
      space.ValidateBlock(initial);
      space.ValidateBlock(out);
      ArrayRequire(options.nroots && options.nroots <= selected &&
                       space.Columns(initial) == options.nroots &&
                       space.Columns(out) == options.nroots &&
                       values.size() >= options.nroots &&
                       roots.size() >= options.nroots,
                   ArrayErrorCode::kShape);
      ArrayRequire(!space.Overlaps(initial, out), ArrayErrorCode::kAliasing);
      space.CheckStorage(std::as_writable_bytes(values), initial);
      space.CheckStorage(std::as_writable_bytes(roots), initial);
      workspace.CheckDisjoint(initial, out);
      ArrayRequire(
          CSFGuessWorkspaceBytes(selected, method) <= budget_.AvailableBytes(),
          ArrayErrorCode::kWorkspace);
    });
    if constexpr (std::same_as<Space, Geometry>) {
      space.MatchBank(initial);
      space.MatchSolver(
          std::array{as<std::uint64_t>(selected), as<std::uint64_t>(method)});
    }
    double floor = 0.;
    const auto diagonal = PrepareDavidsonDiagonal(
        space, initial, out, values, roots, workspace, owner_diagonal, &floor);
    if (method == CISpinCSFPreconditioner::kDiagonal) {
      PrepareCSFGuess<tail>(space, selected, owner_diagonal, initial, method);
      return SolveWithDiagonal(space, diagonal, space.ReadOnly(initial), values,
                               out, roots, options, workspace);
    }
    auto projection =
        PrepareCSFGuess(space, selected, owner_diagonal, initial, method);
    return SolveWithCSFCorrection(space, projection, owner_diagonal, floor,
                                  space.ReadOnly(initial), values, out, roots,
                                  options, workspace);
  }

  // The bounded image bank uses the supplied dense slots plus scratch for
  // the largest incoming or rotated block. Packed values are caller-owned.
  template <class Space>
  static SolverWorkspacePlan<Space> SparseDavidsonPlan(
      const Space& space, const EigenSolverOptions& options,
      std::size_t initial_columns, std::size_t dense_image_slots,
      std::size_t limit = kMaxAllocation, bool optimal = true,
      SparseCapacityPolicy capacity_policy = SparseCapacityPolicy::kStop) {
    return EigenWorkspace(
        space, options, limit, optimal,
        BoundedImageBankVectors(space.Dimension(), options, initial_columns,
                                dense_image_slots, capacity_policy));
  }

  template <class Space>
  static SolverWorkspacePlan<Space> SparseDavidsonBasisPlan(
      const Space& space, const EigenSolverOptions& options,
      std::size_t initial_columns, std::size_t dense_trial_slots,
      std::size_t dense_image_slots = std::dynamic_extent,
      std::size_t limit = kMaxAllocation, bool optimal = true,
      SparseCapacityPolicy capacity_policy = SparseCapacityPolicy::kStop) {
    const auto image_vectors =
        dense_image_slots == std::dynamic_extent
            ? std::dynamic_extent
            : BoundedImageBankVectors(space.Dimension(), options,
                                      initial_columns, dense_image_slots,
                                      capacity_policy);
    return EigenWorkspace(
        space, options, limit, optimal, image_vectors,
        BoundedImageBankVectors(space.Dimension(), options, initial_columns,
                                dense_trial_slots, capacity_policy));
  }

  // Search truncation is relative to the largest entry in a preconditioned
  // direction. Its exact stored support is determined after orthogonalization.
  template <class Space, class Initial>
    requires(std::same_as<Space, NDArraySpace<T>> ||
             std::same_as<Space, Geometry>)
  SparseDavidsonReport SolveSparseInto(
      const Space& space, Initial initial, std::span<double> values,
      typename Space::Block out, std::span<EigenRootReport> roots,
      const EigenSolverOptions& options, SolverWorkspace<Space>& workspace,
      std::span<double> owner_diagonal, SparseDavidsonWorkspace sparse,
      double relative_drop = 0.) {
    Phase([&] {
      if constexpr (std::same_as<Space, Geometry>) {
        ArrayRequire(&space == &DistributedSpace(), ArrayErrorCode::kLayout);
      } else {
        ArrayRequire(!context_ && space.Dimension() == Dimension(),
                     ArrayErrorCode::kLayout);
      }
      ArrayRequire(std::isfinite(relative_drop) && relative_drop >= 0. &&
                       relative_drop <= 1.,
                   ArrayErrorCode::kNumeric);
      const bool bounded = sparse.dense_image_slots != std::dynamic_extent;
      const bool packed = bounded || !sparse.image_columns.empty();
      ArrayRequire(packed
                       ? sparse.image_columns.size() >=
                             std::min(space.Dimension(), options.max_subspace)
                       : sparse.image_rows.empty(),
                   ArrayErrorCode::kWorkspace);
      ArrayRequire(bounded || sparse.image_values.empty(),
                   ArrayErrorCode::kWorkspace);
      ArrayRequire(sparse.capacity_policy <= SparseCapacityPolicy::kRestart,
                   ArrayErrorCode::kLayout);
      const auto& trials = sparse.trials;
      ArrayRequire(trials.dense_slots != std::dynamic_extent
                       ? trials.columns.size() >=
                             std::min(space.Dimension(), options.max_subspace)
                       : trials.columns.empty() && trials.rows.empty() &&
                             trials.values.empty(),
                   ArrayErrorCode::kWorkspace);
      ValidateSparseDavidsonStorage(space, initial, out, workspace,
                                    owner_diagonal, values, roots, sparse);
    });
    if constexpr (std::same_as<Space, Geometry>) {
      space.MatchSolver(std::array{std::bit_cast<std::uint64_t>(relative_drop),
                                   std::uint64_t(!sparse.image_columns.empty()),
                                   std::uint64_t(sparse.dense_image_slots),
                                   std::uint64_t(sparse.trials.dense_slots),
                                   std::uint64_t(sparse.capacity_policy)});
    }
    const auto diagonal = PrepareDavidsonDiagonal(
        space, initial, out, values, roots, workspace, owner_diagonal);
    SparseDavidsonReport report;
    SparseDavidsonAction<Space> action{*this, space, sparse, report};
    SparseDavidsonPreconditioner<Space> precondition{space, diagonal,
                                                     relative_drop, report};
    report.eigen = DavidsonInto(space, action, precondition, initial, values,
                                out, roots, options, workspace);
    return report;
  }

 private:
  static std::size_t BoundedImageBankVectors(
      std::size_t dimension, const EigenSolverOptions& options,
      std::size_t initial_columns, std::size_t dense_slots,
      SparseCapacityPolicy capacity_policy) {
    const auto m = std::min(dimension, options.max_subspace);
    ArrayRequire(dense_slots <= m && initial_columns <= m,
                 ArrayErrorCode::kWorkspace);
    const bool early = capacity_policy == SparseCapacityPolicy::kRestart &&
                       options.nroots && dense_slots < m;
    const auto restart =
        m < dimension || early ? std::min(m, options.restart_keep) : 0;
    if (early) {
      ArrayRequire(restart <= dense_slots &&
                       std::min(options.nroots, options.block_size) <=
                           dense_slots - restart,
                   ArrayErrorCode::kWorkspace);
    }
    const auto staging =
        std::max({initial_columns, std::min(m, options.block_size), restart});
    return ArraySizeAdd(dense_slots, staging);
  }

  struct CSFGuessCandidate {
    double energy;
    std::size_t row;
  };

  struct CSFGuess {
    Buffer<std::size_t> addresses;
    Buffer<double> energies;
    Buffer<T> vectors;
  };

  SolverWorkspacePlan<NDArraySpace<T>> CSFGuessPlan(std::size_t selected) const
    requires kCSF
  {
    const auto panel = CSFProjectedWorkspaceElements(selected);
    return SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
        NDArraySpace<T>(selected), 0,
        ArraySizeAdd(ArrayMultiply(selected, selected), panel), 0, 0,
        EighWorkspace<T>(selected, false));
  }

  bool DistributedCSFGuess() const {
    return context_ && context_->Size() > 1;
  }

  static std::size_t CSFGuessVectorElements(std::size_t selected,
                                            CISpinCSFPreconditioner method) {
    ArrayRequire(method == CISpinCSFPreconditioner::kDiagonal ||
                     method == CISpinCSFPreconditioner::kPSpace,
                 ArrayErrorCode::kLayout);
    return ArrayMultiply(
        selected,
        ArraySizeAdd(selected,
                     method == CISpinCSFPreconditioner::kPSpace ? 2 : 0));
  }

  std::size_t CSFGuessBytes(std::size_t selected, std::size_t plan_bytes,
                            CISpinCSFPreconditioner method) const {
    const auto candidate_bytes =
        ArrayMultiply(selected, sizeof(CSFGuessCandidate));
    const auto index_bytes =
        ArrayMultiply(selected, sizeof(std::size_t) + sizeof(double));
    auto bytes =
        ArraySizeAdd(plan_bytes, ArraySizeAdd(candidate_bytes, index_bytes));
    bytes = ArraySizeAdd(
        bytes,
        ArrayMultiply(sizeof(T), CSFGuessVectorElements(selected, method)));
    if (DistributedCSFGuess()) {
      bytes = ArraySizeAdd(
          bytes, ArraySizeAdd(candidate_bytes,
                              ArrayMultiply(selected, sizeof(std::uint64_t))));
    }
    return bytes;
  }

  template <auto tail = nullptr, class Space>
  CSFGuess PrepareCSFGuess(const Space& space, std::size_t selected,
                           std::span<const double> diagonal,
                           typename Space::Block initial,
                           CISpinCSFPreconditioner method)
    requires kCSF
  {
    constexpr bool global = std::same_as<Space, Geometry>;
    const bool distributed = DistributedCSFGuess();
    const NDArraySpace<T> small(selected);
    std::optional<SolverWorkspacePlan<NDArraySpace<T>>> plan;
    Buffer<std::byte> backing;
    std::optional<SolverWorkspace<NDArraySpace<T>>> workspace;
    Buffer<CSFGuessCandidate> candidates;
    CSFGuess result;
    Buffer<std::uint64_t> packet_rows;
    Phase([&] {
      plan.emplace(CSFGuessPlan(selected));
      ArrayRequire(CSFGuessBytes(selected, plan->Bytes(), method) <=
                       budget_.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      const auto allocator = budget_.GetAllocator();
      auto memory = plan->Allocate(allocator);
      if (!memory) {
        throw std::bad_alloc();
      }
      backing = std::move(memory.Value());
      workspace.emplace(*plan, small, backing.Span());
      candidates = AllocateSolverBuffer<CSFGuessCandidate>(
          allocator, selected * (distributed ? 2 : 1));
      result.addresses = AllocateSolverBuffer<std::size_t>(allocator, selected);
      result.energies = AllocateSolverBuffer<double>(allocator, selected);
      result.vectors = AllocateSolverBuffer<T>(
          allocator, CSFGuessVectorElements(selected, method));
      packet_rows = AllocateSolverBuffer<std::uint64_t>(
          allocator, distributed ? selected : 0);
      if constexpr (global) {
        space.WithLocal(initial, [&](auto block) { CheckOutput(block); });
      } else {
        CheckOutput(initial);
      }
    });
    const CSFGuessCandidate missing{std::numeric_limits<double>::infinity(),
                                    Dimension()};
    std::ranges::fill(candidates.Span(), missing);
    const auto less = [](const auto& a, const auto& b) {
      return std::pair{a.energy, a.row} < std::pair{b.energy, b.row};
    };
    const auto insert = [&](auto heap, CSFGuessCandidate next) {
      if (less(next, heap.front())) {
        std::ranges::pop_heap(heap, less);
        heap.back() = next;
        std::ranges::push_heap(heap, less);
      }
    };
    const auto begin = [&] {
      if constexpr (global) {
        return space.LocalBegin();
      } else {
        return 0UZ;
      }
    }();
    auto local = candidates.Span().first(selected);
    auto chosen = candidates.Span().last(selected);
    for (std::size_t i = 0; i < diagonal.size(); ++i) {
      insert(local, {diagonal[i], begin + i});
    }
    const auto addresses = result.addresses.Span();
    auto packet_energies = result.energies.Span();
    if (distributed) {
      for (int leader = 0; leader < context_->Size(); ++leader) {
        if (context_->Rank() == leader) {
          for (std::size_t i = 0; i < selected; ++i) {
            packet_rows.Data()[i] = local[i].row;
            packet_energies[i] = local[i].energy;
          }
        }
        context_->Broadcast(packet_rows.Span(), leader);
        context_->Broadcast(packet_energies, leader);
        for (std::size_t i = 0; i < selected; ++i) {
          insert(chosen,
                 {packet_energies[i], as<std::size_t>(packet_rows.Data()[i])});
        }
      }
    }
    std::ranges::transform(chosen, addresses.begin(), &CSFGuessCandidate::row);
    std::ranges::sort(addresses);

    const auto square = selected * selected;
    const auto scratch = workspace->Small();
    const NDArray<T, 2> matrix(scratch.first(square), {selected, selected});
    const auto vectors = ArrayColumnMatrix(result.vectors.Span().first(square),
                                           selected, selected);
    CSFProjectedMatrixInto(addresses, matrix, scratch.subspan(square));
    const NDArray<double, 1> energies(packet_energies, {selected});
    int info = 0;
    if constexpr (global) {
      info =
          space.ProjectedEigh(matrix, energies, vectors, workspace->Lapack());
    } else {
      info = EighInto(matrix.AsConst(), energies, vectors, workspace->Lapack());
    }
    ArrayRequire(info == 0, ArrayErrorCode::kBackend);
    const auto embed = [&](auto output) {
      if constexpr (tail == nullptr) {
        FillInto(output, T{});
      } else {
        // A diagonal guess can be confined to an undeclared symmetry sector.
        const auto scale = 1e-3 / std::sqrt(Dimension());
        for (auto i = 0UZ; i < output.shape()[0]; ++i) {
          for (auto j = 0UZ; j < output.shape()[1]; ++j) {
            output.At({i, j}) = scale * tail(begin + i, j);
          }
        }
      }
      const auto first = std::ranges::lower_bound(addresses, begin);
      const auto last =
          std::ranges::lower_bound(addresses, begin + diagonal.size());
      for (auto match = first; match != last; ++match) {
        const auto i = std::size_t(match - addresses.begin());
        for (std::size_t root = 0; root < output.shape()[1]; ++root) {
          output.At({*match - begin, root}) = vectors.At({i, root});
        }
      }
    };
    if constexpr (global) {
      Phase([&] { space.WithLocal(initial, embed); });
    } else {
      embed(initial);
    }
    return result;
  }

  template <class Space, class Initial>
  EigenSolverReport SolveWithCSFCorrection(
      const Space& space, CSFGuess& pspace, std::span<const double> diagonal,
      double floor, Initial initial, std::span<double> values,
      typename Space::Block out, std::span<EigenRootReport> roots,
      const EigenSolverOptions& options, SolverWorkspace<Space>& workspace)
    requires kCSF
  {
    constexpr bool global = std::same_as<Space, Geometry>;
    const auto begin = [&] {
      if constexpr (global) {
        return space.LocalBegin();
      } else {
        return 0UZ;
      }
    }();
    const auto rows = pspace.addresses.Span();
    const auto size = rows.size();
    const auto start =
        std::size_t(std::ranges::lower_bound(rows, begin) - rows.begin());
    const auto end = std::size_t(
        std::ranges::lower_bound(rows, begin + diagonal.size()) - rows.begin());
    const bool exchange =
        DistributedCSFGuess() && context_->MaxCount(end - start) < size;
    const auto energies = pspace.energies.Span();
    const auto vectors = ArrayColumnMatrix(
        std::span<const T>(pspace.vectors.Span()).first(size * size), size,
        size);
    const auto rhs = pspace.vectors.Span().subspan(size * size, size);
    const auto spectral = pspace.vectors.Span().last(size);
    const auto precondition = [&](auto r, auto z, SolverStep step) {
      const auto cutoff = std::max(floor, 1e-8 * std::abs(step.shift));
      const auto denominator = [&](double energy, bool count) {
        const auto value = energy - step.shift;
        if (std::abs(value) < cutoff) {
          if (count && step.denominator_corrections) {
            ++*step.denominator_corrections;
          }
          return std::copysign(cutoff, value);
        }
        return value;
      };
      const auto update_q = [&] {
        if (exchange) {
          std::ranges::fill(rhs, T{});
        }
        const auto pack = [&](auto residual, auto direction) {
          std::size_t i = 0;
          const auto diagonal_range = [&](std::size_t stop) {
            for (; i < stop; ++i) {
              direction.At({i}) =
                  residual.At({i}) / denominator(diagonal[i], true);
            }
          };
          for (auto j = start; j < end; ++j) {
            diagonal_range(rows[j] - begin);
            rhs[j] = residual.At({i++});
          }
          diagonal_range(diagonal.size());
        };
        if constexpr (global) {
          space.WithLocal(r, [&](auto residual) {
            space.WithLocal(z,
                            [&](auto direction) { pack(residual, direction); });
          });
        } else {
          pack(r, z);
        }
      };
      if (exchange) {
        context_->Sum(rhs, update_q);
      } else {
        update_q();
        if (start == end) {
          return;
        }
      }
      // Every rank has the same P eigenbasis. Count replicated denominators
      // once, while the diagonal corrections belong to their owning ranks.
      const bool count = !exchange || context_->Rank() == 0;
      for (std::size_t j = 0; j < size; ++j) {
        T value{};
        for (std::size_t i = 0; i < size; ++i) {
          value += ArrayConjugate(vectors.At({i, j})) * rhs[i];
        }
        spectral[j] = value / denominator(energies[j], count);
      }
      const auto update_p = [&](auto direction) {
        for (auto i = start; i < end; ++i) {
          T value{};
          for (std::size_t j = 0; j < size; ++j) {
            value += vectors.At({i, j}) * spectral[j];
          }
          direction.At({rows[i] - begin}) = value;
        }
      };
      if constexpr (global) {
        space.WithLocal(z, update_p);
      } else {
        update_p(z);
      }
    };
    return DavidsonInto(space, *this, precondition, initial, values, out, roots,
                        options, workspace);
  }

  template <class Space, class Initial>
  EigenSolverReport SolveWithDiagonal(const Space& space,
                                      const DiagonalPreconditioner& diagonal,
                                      Initial initial, std::span<double> values,
                                      typename Space::Block out,
                                      std::span<EigenRootReport> roots,
                                      const EigenSolverOptions& options,
                                      SolverWorkspace<Space>& workspace) {
    struct Correction {
      const DiagonalPreconditioner& inverse;
      bool graph;
      bool use_residual = false;

      // For diagonal H the signed correction can reproduce the Ritz vector.
      bool RelaxDirections() {
        use_residual = graph;
        return use_residual;
      }

      void operator()(const Space& geometry, typename Space::ConstVector r,
                      typename Space::Vector z, SolverStep step) {
        if (std::exchange(use_residual, false)) {
          geometry.Copy(r, z);
          return;
        }
        WithDavidsonLocal(geometry, r, [&](auto residual) {
          WithDavidsonLocal(geometry, z, [&](auto direction) {
            inverse(residual, direction, step);
          });
        });
      }
    };
    Correction precondition{diagonal, kCSF && Action() == CIAction::kGraph};
    return DavidsonInto(space, *this, precondition, initial, values, out, roots,
                        options, workspace);
  }

  template <class Space, class Initial>
  DiagonalPreconditioner PrepareDavidsonDiagonal(
      const Space& space, Initial initial, typename Space::Block out,
      std::span<const double> values, std::span<const EigenRootReport> roots,
      const SolverWorkspace<Space>& workspace, std::span<double> owner_diagonal,
      double* floor = nullptr) {
    Phase([&] {
      const auto diagonal = std::as_writable_bytes(owner_diagonal);
      space.CheckStorage(diagonal, initial);
      space.CheckStorage(diagonal, out);
      for (auto region :
           {workspace.Backing(), std::as_bytes(values), std::as_bytes(roots)}) {
        ArrayRequire(!ArrayRangesOverlap(diagonal.data(), diagonal.size(),
                                         region.data(), region.size()),
                     ArrayErrorCode::kAliasing);
      }
    });
    DiagonalInto({owner_diagonal, {owner_diagonal.size()}});
    double scale = 0;
    Phase([&] {
      for (double value : owner_diagonal) {
        ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
        scale = std::max(scale, std::abs(value));
      }
    });
    if (context_ && context_->Size() > 1) {
      scale = context_->Max(scale);
    }
    // A signed correction from a mixed start can be parallel to the seed
    // and miss the lowest root. Only CSF Graph uses a projected CI guess.
    const bool graph = kCSF && Action() == CIAction::kGraph;
    constexpr double kLowestRootFloorEh = .01;
    const auto cutoff =
        std::max(graph ? 1e-12 : kLowestRootFloorEh, 1e-8 * scale);
    if (floor) {
      *floor = cutoff;
    }
    return DiagonalPreconditioner(
        owner_diagonal, cutoff, 1e-8,
        graph ? DiagonalShiftMode::kSigned : DiagonalShiftMode::kPositive);
  }

  template <class Space, class Initial>
  void ValidateSparseDavidsonStorage(const Space& space, Initial initial,
                                     typename Space::Block output,
                                     const SolverWorkspace<Space>& workspace,
                                     std::span<const double> diagonal,
                                     std::span<const double> values,
                                     std::span<const EigenRootReport> roots,
                                     SparseDavidsonWorkspace sparse) const {
    const std::array scratch{std::as_writable_bytes(sparse.column_offsets),
                             std::as_writable_bytes(sparse.rows),
                             std::as_writable_bytes(sparse.values),
                             std::as_writable_bytes(sparse.removals),
                             std::as_writable_bytes(sparse.image_columns),
                             std::as_writable_bytes(sparse.image_rows),
                             std::as_writable_bytes(sparse.image_values),
                             std::as_writable_bytes(sparse.trials.columns),
                             std::as_writable_bytes(sparse.trials.rows),
                             std::as_writable_bytes(sparse.trials.values)};
    const std::array live{std::as_bytes(workspace.Backing()),
                          std::as_bytes(diagonal), std::as_bytes(values),
                          std::as_bytes(roots)};
    for (std::size_t i = 0; i < scratch.size(); ++i) {
      const auto bytes = scratch[i];
      const auto disjoint = [&](std::span<const std::byte> other) {
        ArrayRequire(!ArrayRangesOverlap(bytes.data(), bytes.size(),
                                         other.data(), other.size()),
                     ArrayErrorCode::kAliasing);
      };
      for (const auto other : live) {
        disjoint(other);
      }
      for (std::size_t j = 0; j < i; ++j) {
        disjoint(scratch[j]);
      }
      CheckOutput(NDArray<std::byte, 1>(bytes, {bytes.size()}));
      space.CheckStorage(bytes, initial);
      space.CheckStorage(bytes, output);
    }
  }

  template <class Space, class View, class F>
  static decltype(auto) WithDavidsonLocal(const Space& space, View view,
                                          F&& work) {
    if constexpr (std::same_as<Space, Geometry>) {
      return space.WithLocal(view, std::forward<F>(work));
    } else {
      return work(view);
    }
  }

  template <class Space>
  struct SparseDavidsonAction {
    CISTPOperator& op;
    const Space& space;
    SparseDavidsonWorkspace scratch;
    SparseDavidsonReport& report;
    std::size_t image_indices = 0, dense_images = 0;
    bool images_enabled = !scratch.image_columns.empty(), packed_images = false;
    std::size_t trial_indices = 0, dense_trials = 0;

    bool UsesBoundedTrials() const {
      return scratch.trials.dense_slots != std::dynamic_extent;
    }
    std::size_t TrialBankVectors(const EigenSolverOptions& options,
                                 std::size_t initial_columns) const {
      return BoundedImageBankVectors(
          space.Dimension(), options, initial_columns,
          scratch.trials.dense_slots, scratch.capacity_policy);
    }
    typename Space::Block TrialStaging(typename Space::Block bank,
                                       std::size_t columns) const {
      return space.Slice(bank, scratch.trials.dense_slots, columns);
    }

    bool UsesBoundedImages() const {
      return scratch.dense_image_slots != std::dynamic_extent;
    }

    std::size_t ImageBankVectors(const EigenSolverOptions& options,
                                 std::size_t initial_columns) const {
      return BoundedImageBankVectors(space.Dimension(), options,
                                     initial_columns, scratch.dense_image_slots,
                                     scratch.capacity_policy);
    }

    typename Space::Block ImageStaging(typename Space::Block bank,
                                       std::size_t columns) const {
      return space.Slice(bank, scratch.dense_image_slots, columns);
    }

    bool NeedsCapacityRestart(std::size_t active, std::size_t count) const {
      if (scratch.capacity_policy != SparseCapacityPolicy::kRestart ||
          active + count <=
              std::min(scratch.trials.dense_slots, scratch.dense_image_slots)) {
        return false;
      }
      // Any owner can need the dense fallback for a new column.
      const bool full = count > scratch.trials.dense_slots - dense_trials ||
                        count > scratch.dense_image_slots - dense_images;
      if constexpr (std::same_as<Space, Geometry>) {
        return !space.SolverAllTrue(!full);
      }
      return full;
    }

    static std::optional<std::span<const std::size_t>> ScanColumn(
        NDArray<const T, 2> block, std::size_t column,
        std::span<std::size_t> remaining, std::size_t limit) {
      limit = std::min(limit, remaining.size());
      std::size_t entries = 0;
      for (auto row = 0UZ; row < block.shape()[0]; ++row) {
        if (block.At({row, column}) != T{}) {
          if (entries == limit) {
            return std::nullopt;
          }
          remaining[entries++] = row;
        }
      }
      return remaining.first(entries);
    }

    void RecordPacked(std::size_t column, std::size_t entries) {
      scratch.image_columns[column] = {image_indices, entries};
      image_indices += entries;
      packed_images = true;
      ++report.local_packed_images;
      report.peak_image_indices =
          std::max(report.peak_image_indices, image_indices);
    }

    template <class Record>
    bool StoreBank(std::size_t first, typename Space::Block bank,
                   typename Space::Block evaluated, std::size_t& indices,
                   std::size_t& dense_count, SparseTrialWorkspace storage,
                   Record&& record) {
      const auto store = [&] {
        return WithDavidsonLocal(
            space, space.ReadOnly(evaluated), [&](auto input) {
              return WithDavidsonLocal(space, bank, [&](auto output) {
                const auto rows = input.shape()[0];
                const NDArraySpace<T> local(rows);
                // Store every nonzero whenever the packed form saves bytes.
                const auto economical =
                    rows ? (ArrayMultiply(rows, sizeof(T)) - 1) /
                               (sizeof(T) + sizeof(std::size_t))
                         : 0;
                for (auto j = 0UZ; j < input.shape()[1]; ++j) {
                  const auto saved = ScanColumn(
                      input, j, storage.rows.subspan(indices),
                      std::min(economical, storage.values.size() - indices));
                  if (saved) {
                    auto values =
                        storage.values.subspan(indices, saved->size());
                    for (auto k = 0UZ; k < values.size(); ++k) {
                      values[k] = input.At({(*saved)[k], j});
                    }
                    storage.columns[first + j] = {indices, saved->size()};
                    indices += saved->size();
                  } else {
                    if (dense_count == storage.dense_slots) {
                      return false;
                    }
                    local.Copy(local.Column(input, j),
                               local.Column(output, dense_count));
                    storage.columns[first + j] = {dense_count++,
                                                  std::dynamic_extent};
                  }
                  record(saved.has_value());
                }
                return true;
              });
            });
      };
      if constexpr (std::same_as<Space, Geometry>) {
        if (space.Context().Size() > 1) {
          return space.Context().AgreePrepared(store);
        }
      }
      return store();
    }

    bool StoreImages(std::size_t first, typename Space::Block bank,
                     typename Space::Block evaluated, bool reset) {
      if (reset) {
        image_indices = dense_images = 0;
        packed_images = false;
      }
      return StoreBank(first, bank, evaluated, image_indices, dense_images,
                       {scratch.image_columns, scratch.image_rows,
                        scratch.image_values, scratch.dense_image_slots},
                       [&](bool packed) {
                         packed_images |= packed;
                         report.local_packed_images += packed;
                         report.peak_image_indices =
                             std::max(report.peak_image_indices, image_indices);
                         report.peak_dense_image_slots = std::max(
                             report.peak_dense_image_slots, dense_images);
                       });
    }
    bool StoreTrials(std::size_t first, typename Space::Block bank,
                     typename Space::Block evaluated, bool reset) {
      if (reset) {
        trial_indices = dense_trials = 0;
      }
      return StoreBank(first, bank, evaluated, trial_indices, dense_trials,
                       scratch.trials, [&](bool packed) {
                         report.local_packed_trials += packed;
                         report.peak_trial_indices =
                             std::max(report.peak_trial_indices, trial_indices);
                         report.peak_dense_trial_slots = std::max(
                             report.peak_dense_trial_slots, dense_trials);
                       });
    }

    // The live values are packed at the front of their long-vector slot.
    // The slot still admits a dense image if it cannot be stored economically.
    void CaptureImages(std::size_t first, typename Space::Block images) {
      if (!images_enabled) {
        return;
      }
      SolverLocalPhase(space, [&] {
        WithDavidsonLocal(space, images, [&](auto block) {
          const auto rows = block.shape()[0];
          for (auto j = 0UZ; j < block.shape()[1]; ++j) {
            scratch.image_columns[first + j] = {first + j, std::dynamic_extent};
            if (rows < 2) {
              continue;
            }
            const auto saved = ScanColumn(
                block.AsConst(), j, scratch.image_rows.subspan(image_indices),
                std::min(rows - 1, std::max(2UZ, rows / 16)));
            if (!saved) {
              continue;
            }
            for (auto i = 0UZ; i < saved->size(); ++i) {
              block.At({i, j}) = block.At({(*saved)[i], j});
            }
            RecordPacked(first + j, saved->size());
          }
        });
      });
    }

    template <class Dense, class Packed>
    static void VisitColumns(NDArray<const T, 2> block,
                             const SparseTrialWorkspace& storage,
                             std::size_t begin, std::size_t end, Dense&& dense,
                             Packed&& packed) {
      for (auto j = begin; j < end;) {
        const auto column = storage.columns[j];
        if (column.entries != std::dynamic_extent) {
          const auto rows = storage.rows.subspan(column.offset, column.entries);
          const auto values =
              storage.dense_slots != std::dynamic_extent
                  ? NDArray<const T, 1>(
                        storage.values.subspan(column.offset, column.entries),
                        {column.entries})
                  : NDArraySpace<T>(block.shape()[0]).Column(block, j);
          packed(j, rows, values);
          ++j;
        } else {
          const auto first = j++;
          while (j < end && storage.columns[j].entries == std::dynamic_extent) {
            ++j;
          }
          dense(first, column.offset, j - first);
        }
      }
    }
    template <class Dense, class Packed>
    void VisitImages(NDArray<const T, 2> block, std::size_t begin,
                     std::size_t end, Dense&& dense, Packed&& packed) const {
      VisitColumns(block,
                   {scratch.image_columns, scratch.image_rows,
                    scratch.image_values, scratch.dense_image_slots},
                   begin, end, dense, packed);
    }

    template <class F>
    void SumProjection(std::span<T> output, const F& project) const {
      if constexpr (std::same_as<Space, Geometry>) {
        if (space.Context().Size() > 1) {
          space.Context().Sum(output, project);
          return;
        }
      }
      project();
    }

    void ProjectLocalImages(NDArray<const T, 2> basis, NDArray<const T, 2> av,
                            std::size_t begin, NDArray<T, 2> projected) const {
      const NDArraySpace<T> local(basis.shape()[0]);
      const auto width = projected.shape()[1];
      if (!packed_images || !images_enabled) {
        local.GramInto(basis, local.Slice(av, begin, width), projected);
        return;
      }
      VisitImages(
          av, begin, begin + width,
          [&](auto first, auto slot, auto count) {
            const auto column = first - begin;
            local.GramInto(basis, local.Slice(av, slot, count),
                           projected.SliceAxis(
                               1, NDArraySlice::Range(column, column + count)));
          },
          [&](std::size_t j, std::span<const std::size_t> rows, auto values) {
            for (auto i = 0UZ; i < basis.shape()[1]; ++i) {
              T value{}, correction{};
              for (auto k = 0UZ; k < rows.size(); ++k) {
                const auto term =
                    ArrayConjugate(basis.At({rows[k], i})) * values.At({k}) -
                    correction;
                const auto next = value + term;
                correction = (next - value) - term;
                value = next;
              }
              projected.At({i, j - begin}) = value;
            }
          });
    }

    void ProjectImageBorderInto(typename Space::Block basis,
                                typename Space::Block images,
                                std::size_t previous,
                                std::span<T> storage) const {
      if (!images_enabled) {
        space.GramBorderInto(basis, images, previous, storage);
        return;
      }
      SumProjection(storage, [&] {
        WithDavidsonLocal(space, space.ReadOnly(basis), [&](auto v) {
          WithDavidsonLocal(space, space.ReadOnly(images), [&](auto av) {
            const NDArraySpace<T> local(v.shape()[0]);
            const auto active = v.shape()[1];
            if (!packed_images) {
              local.GramBorderInto(v, local.Slice(av, 0, active), previous,
                                   storage);
              return;
            }
            const auto [right, lower] =
                ArrayGramBorder(storage, active, previous);
            ProjectLocalImages(v, av, previous, right);
            if (previous) {
              ProjectLocalImages(local.Slice(v, previous, active - previous),
                                 av, 0, lower);
            }
          });
        });
      });
    }

    template <class F>
    static T DotTrial(std::span<const std::size_t> rows,
                      NDArray<const T, 1> values, const F& image) {
      T value{}, correction{};
      for (std::size_t k = 0; k < rows.size(); ++k) {
        AccumulateDot(ArrayConjugate(values.At({k})) * image(rows[k]), value,
                      correction);
      }
      return value;
    }

    static void AccumulateDot(T product, T& value, T& correction) {
      const auto term = product - correction;
      const auto next = value + term;
      correction = (next - value) - term;
      value = next;
    }

    static T DotPackedColumns(std::span<const std::size_t> left_rows,
                              NDArray<const T, 1> left,
                              std::span<const std::size_t> right_rows,
                              NDArray<const T, 1> right) {
      T value{}, correction{};
      std::size_t i = 0, j = 0;
      while (i < left_rows.size() && j < right_rows.size()) {
        const auto l = left_rows[i], r = right_rows[j];
        if (l == r) {
          AccumulateDot(ArrayConjugate(left.At({i})) * right.At({j}), value,
                        correction);
        }
        i += l <= r;
        j += r <= l;
      }
      return value;
    }

    template <class Dense, class Packed>
    void VisitProjectionImages(NDArray<const T, 2> images, std::size_t begin,
                               std::size_t end, Dense&& dense,
                               Packed&& packed) const {
      if (images_enabled && packed_images) {
        VisitImages(images, begin, end, dense, packed);
      } else {
        dense(begin, begin, end - begin);
      }
    }

    bool FiniteNewImages(NDArray<const T, 2> images, std::size_t begin,
                         std::size_t end) const {
      bool finite = true;
      VisitProjectionImages(
          images, begin, end,
          [&](auto, auto slot, auto count) {
            const NDArraySpace<T> local(images.shape()[0]);
            const auto block = local.Slice(images, slot, count);
            for (std::size_t j = 0; j < count; ++j) {
              for (std::size_t i = 0; i < block.shape()[0]; ++i) {
                finite &= SolverFinite(block.At({i, j}));
              }
            }
          },
          [&](auto, auto rows, auto values) {
            for (std::size_t k = 0; k < rows.size(); ++k) {
              finite &= SolverFinite(values.At({k}));
            }
          });
      return finite;
    }

    void ProjectPackedTrial(std::span<const std::size_t> rows,
                            NDArray<const T, 1> values,
                            NDArray<const T, 2> images, std::size_t column,
                            NDArray<T, 2> out, std::size_t row) const {
      VisitProjectionImages(
          images, column, column + out.shape()[1],
          [&](auto first, auto slot, auto count) {
            for (std::size_t j = 0; j < count; ++j) {
              out.At({row, first - column + j}) = DotTrial(
                  rows, values,
                  [&](auto address) { return images.At({address, slot + j}); });
            }
          },
          [&](auto j, auto image_rows, auto image) {
            out.At({row, j - column}) =
                DotPackedColumns(rows, values, image_rows, image);
          });
    }

    void ProjectTrialBorderInto(typename Space::Block basis,
                                typename Space::Block images,
                                std::size_t active, std::size_t previous,
                                std::span<T> storage) const {
      SumProjection(storage, [&] {
        WithDavidsonLocal(space, space.ReadOnly(basis), [&](auto v) {
          WithDavidsonLocal(space, space.ReadOnly(images), [&](auto av) {
            // A nonfinite image must be reported even outside the trial
            // support. The retained columns were checked before this border was
            // added.
            if (!FiniteNewImages(av, previous, active)) {
              std::ranges::fill(storage,
                                T(std::numeric_limits<double>::quiet_NaN()));
              return;
            }
            const NDArraySpace<T> local(v.shape()[0]);
            const auto project = [&](std::size_t row, std::size_t column,
                                     NDArray<T, 2> out) {
              VisitColumns(
                  v, scratch.trials, row, row + out.shape()[0],
                  [&](auto first, auto slot, auto count) {
                    const auto start = first - row;
                    ProjectLocalImages(
                        local.Slice(v, slot, count), av, column,
                        out.SliceAxis(
                            0, NDArraySlice::Range(start, start + count)));
                  },
                  [&](auto first, auto rows, auto values) {
                    ProjectPackedTrial(rows, values, av, column, out,
                                       first - row);
                  });
            };
            const auto [right, lower] =
                ArrayGramBorder(storage, active, previous);
            project(0, previous, right);
            if (previous) {
              project(previous, 0, lower);
            }
          });
        });
      });
    }

    void CombineBank(typename Space::Block bank,
                     NDArray<const T, 2> coefficients,
                     typename Space::Block output,
                     std::optional<SparseTrialWorkspace> storage) const {
      SolverLocalPhase(space, [&] {
        WithDavidsonLocal(space, space.ReadOnly(bank), [&](auto vectors) {
          WithDavidsonLocal(space, output, [&](auto out) {
            const NDArraySpace<T> local(vectors.shape()[0]);
            const auto active = coefficients.shape()[0];
            if (!storage) {
              local.CombineInto(local.Slice(vectors, 0, active), coefficients,
                                out);
              return;
            }
            FillInto(out, T{});
            VisitColumns(
                vectors, *storage, 0, active,
                [&](auto first, auto slot, auto count) {
                  local.CombineInto(
                      local.Slice(vectors, slot, count),
                      coefficients.SliceAxis(
                          0, NDArraySlice::Range(first, first + count)),
                      out, T{1}, T{1});
                },
                [&](std::size_t j, std::span<const std::size_t> rows,
                    auto values) {
                  for (auto i = 0UZ; i < out.shape()[1]; ++i) {
                    const auto weight = coefficients.At({j, i});
                    for (auto k = 0UZ; k < rows.size(); ++k) {
                      out.At({rows[k], i}) += weight * values.At({k});
                    }
                  }
                });
          });
        });
      });
    }

    void CombineImages(typename Space::Block images,
                       NDArray<const T, 2> coefficients,
                       typename Space::Block output) const {
      if (!images_enabled) {
        space.CombineInto(images, coefficients, output);
        return;
      }
      std::optional<SparseTrialWorkspace> storage;
      if (packed_images) {
        storage.emplace(scratch.image_columns, scratch.image_rows,
                        scratch.image_values, scratch.dense_image_slots);
      }
      CombineBank(images, coefficients, output, storage);
    }
    void CombineTrials(typename Space::Block basis,
                       NDArray<const T, 2> coefficients,
                       typename Space::Block output) const {
      CombineBank(basis, coefficients, output, scratch.trials);
    }

    struct TrialGeometry {
      using Scalar = T;
      using Vector = typename Space::Vector;
      const SparseDavidsonAction& action;
      typename Space::Block bank;
      std::size_t columns;
      void ValidateBlock(std::size_t count) const {
        ArrayRequire(count == columns, ArrayErrorCode::kShape);
        action.space.ValidateBlock(bank);
      }
      void ValidateVector(Vector vector) const {
        action.space.ValidateVector(vector);
      }
      std::size_t Columns(std::size_t) const {
        return columns;
      }
      bool Overlaps(std::size_t, Vector vector) const {
        return action.space.Overlaps(
            action.space.Slice(bank, 0, action.scratch.trials.dense_slots),
            vector);
      }
      void CheckStorage(std::span<std::byte> bytes, std::size_t) const {
        action.space.CheckStorage(bytes, bank);
      }
      void CheckStorage(std::span<std::byte> bytes, Vector vector) const {
        action.space.CheckStorage(bytes, vector);
      }
      double Norm(Vector vector) const {
        return action.space.Norm(vector);
      }
      void Scale(T value, Vector vector) const {
        action.space.Scale(value, vector);
      }
      std::size_t Column(std::size_t, std::size_t index) const {
        return index;
      }
      void Project(std::size_t begin, Vector direction,
                   std::span<T> result) const {
        action.SumProjection(result, [&] {
          WithDavidsonLocal(
              action.space, action.space.ReadOnly(bank), [&](auto trial) {
                WithDavidsonLocal(
                    action.space, action.space.ReadOnly(direction),
                    [&](auto input) {
                      const NDArraySpace<T> local(input.Size());
                      VisitColumns(
                          trial, action.scratch.trials, begin,
                          begin + result.size(),
                          [&](auto first, auto slot, auto count) {
                            local.ProjectVectorInto(
                                local.Slice(trial, slot, count), input,
                                result.subspan(first - begin, count));
                          },
                          [&](auto first, auto rows, auto values) {
                            result[first - begin] =
                                DotTrial(rows, values, [&](auto address) {
                                  return input.At({address});
                                });
                          });
                    });
              });
        });
      }
      void ProjectVectorInto(std::size_t, Vector direction,
                             std::span<T> result) const {
        Project(0, direction, result);
      }
      T Dotc(std::size_t index, Vector direction) const {
        T scalar{};
        Project(index, direction, std::span(&scalar, 1));
        return scalar;
      }
      void Axpy(T coefficient, std::size_t index, Vector direction) const {
        WithDavidsonLocal(
            action.space, action.space.ReadOnly(bank), [&](auto trial) {
              WithDavidsonLocal(action.space, direction, [&](auto output) {
                const NDArraySpace<T> local(output.Size());
                VisitColumns(
                    trial, action.scratch.trials, index, index + 1,
                    [&](auto, auto slot, auto) {
                      local.Axpy(coefficient, local.Column(trial, slot),
                                 output);
                    },
                    [&](auto, auto rows, auto values) {
                      for (auto k = 0UZ; k < rows.size(); ++k) {
                        output.At({rows[k]}) += coefficient * values.At({k});
                      }
                    });
              });
            });
      }
    };
    TrialGeometry TrialOrthogonalization(typename Space::Block bank,
                                         std::size_t columns) const {
      return {*this, bank, columns};
    }

    void ImagesDense(typename Space::Block images) {
      if (images_enabled) {
        SolverLocalPhase(space, [&] {
          if (!packed_images) {
            return;
          }
          WithDavidsonLocal(space, images, [&](auto block) {
            VisitImages(
                block.AsConst(), 0, block.shape()[1], [](auto, auto, auto) {},
                [&](std::size_t j, std::span<const std::size_t> rows, auto) {
                  auto remaining = rows.size();
                  for (auto i = block.shape()[0]; i-- > 0;) {
                    block.At({i, j}) = remaining && i == rows[remaining - 1]
                                           ? block.At({--remaining, j})
                                           : T{};
                  }
                });
          });
        });
      }
      DiscardImages();
    }

    void DiscardImages() {
      images_enabled = false;
    }

    template <class X, class Y>
    void ApplyBlock(X x, Y y) {
      std::optional<CISparseBlockView<T>> compressed;
      const auto prepare = [&] {
        WithDavidsonLocal(space, x,
                          [&](auto input) { compressed = Pack(input); });
        return compressed.has_value();
      };
      const bool use_sparse = [&] {
        if constexpr (std::same_as<Space, Geometry>) {
          return space.Context().AgreePrepared(prepare);
        } else {
          return prepare();
        }
      }();
      if (use_sparse) {
        ++report.sparse_blocks;
        op.ApplySparseBlock(*compressed, y, scratch.removals);
      } else {
        ++report.dense_blocks;
        op.ApplyBlock(x, y);
      }
    }

    template <class X, class Y>
    void ApplyVerificationBlock(X x, Y y) {
      ++report.verification_calls;
      op.ApplyBlock(x, y);
    }

    void operator()(typename Space::ConstVector x, typename Space::Vector y) {
      ++report.verification_calls;
      op(x, y);
    }

    std::optional<CISparseBlockView<T>> Pack(NDArray<const T, 2> input) {
      const auto columns = input.shape()[1];
      if (scratch.column_offsets.size() <= columns) {
        return std::nullopt;
      }
      const auto capacity =
          std::min(scratch.rows.size(), scratch.values.size());
      if (capacity < input.Size() &&
          input.IsContiguous(ArrayOrder::kColumnMajor) &&
          std::ranges::none_of(
              std::span(input.data(), capacity + 1),
              [](const auto& value) { return value == T{}; })) {
        return std::nullopt;
      }
      std::size_t used = 0;
      scratch.column_offsets[0] = 0;
      for (std::size_t j = 0; j < columns; ++j) {
        for (std::size_t i = 0; i < input.shape()[0]; ++i) {
          const auto value = input.At({i, j});
          if (value != T{}) {
            if (used == capacity) {
              return std::nullopt;
            }
            scratch.rows[used] = i;
            scratch.values[used++] = value;
          }
        }
        scratch.column_offsets[j + 1] = used;
      }
      const CISparseBlockView<T> data{scratch.column_offsets.first(columns + 1),
                                      scratch.rows.first(used),
                                      scratch.values.first(used)};
      try {
        if (op.SparseWorkspaceEntries(data) <= scratch.removals.size()) {
          return data;
        }
      } catch (const ArrayError& error) {
        if (error.Code() != ArrayErrorCode::kOverflow) {
          throw;
        }
      }
      return std::nullopt;
    }
  };

  template <class Space>
  struct SparseDavidsonPreconditioner {
    const Space& space;
    const DiagonalPreconditioner& diagonal;
    double relative_drop;
    SparseDavidsonReport& report;
    double progress_residual = std::numeric_limits<double>::infinity();
    std::size_t slow_iterations = 0;
    bool filtered_direction = false, restart_pending = false;

    void operator()(typename Space::ConstVector r, typename Space::Vector z,
                    SolverStep step) {
      double peak = 0.;
      const auto prepare = [&] {
        WithDavidsonLocal(space, r, [&](auto residual) {
          WithDavidsonLocal(space, z, [&](auto direction) {
            diagonal(residual, direction, step);
            if (relative_drop > 0.) {
              for (std::size_t i = 0; i < direction.Size(); ++i) {
                const auto amplitude = std::abs(direction.At({i}));
                ArrayRequire(std::isfinite(amplitude),
                             ArrayErrorCode::kNumeric);
                peak = std::max(peak, amplitude);
              }
            }
          });
        });
      };
      if (relative_drop == 0.) {
        prepare();
        return;
      }
      filtered_direction = true;
      SolverLocalPhase(space, prepare);
      if constexpr (std::same_as<Space, Geometry>) {
        peak = space.Context().Max(peak);
      }
      const auto cutoff = relative_drop * peak;
      WithDavidsonLocal(space, z, [&](auto direction) {
        for (std::size_t i = 0; i < direction.Size(); ++i) {
          auto& value = direction.At({i});
          if (value != T{} && std::abs(value) < cutoff) {
            value = T{};
            ++report.local_dropped_coefficients;
          }
        }
      });
    }

    void ObserveResidual(double residual) {
      if (relative_drop == 0.) {
        return;
      }
      // Revert to unfiltered directions when the full projected residual
      // fails to improve by 25 percent within eight iterations.
      if (residual <= .75 * progress_residual) {
        progress_residual = residual;
        slow_iterations = 0;
      } else if (++slow_iterations == 8) {
        RelaxDirections();
      }
    }

    bool RelaxDirections() {
      if (relative_drop == 0.) {
        return false;
      }
      relative_drop = 0.;
      report.dropping_relaxed = true;
      restart_pending = filtered_direction;
      return true;
    }

    bool TakeUnfilteredRestart(bool ready) {
      if (ready && filtered_direction) {
        RelaxDirections();
      }
      return std::exchange(restart_pending, false);
    }
  };

  using Word = CIDeterminantSpace::Word;
  struct Pair {
    std::size_t p, q;
  };
  struct Link {
    std::size_t row, spectator, next;
    LinkWeight weight;
  };
  struct CachedLink {
    std::size_t row, spectator;
    LinkWeight weight;
  };
  struct CompactCachedLink {
    std::uint32_t row;
    std::uint16_t spectator;
    std::int16_t weight;
  };
  struct LinkPage {
    std::span<const std::size_t> heads;
    std::span<const Link> links;
    std::span<const CachedLink> cached_links = {};
    bool contiguous = false;
    std::span<const CompactCachedLink> compact_links = {};

    bool HasChannel(std::size_t channel) const {
      return contiguous ? heads[channel] != heads[channel + 1]
                        : heads[channel] != kNoLink;
    }
  };
  struct LinkBank {
    Buffer<std::size_t> offsets;
    Buffer<CachedLink> links;
    Buffer<CompactCachedLink> compact_links;
  };
  struct RowPacket {
    std::size_t group, first, count, slot, row_offset, rows, spectator_offset;
  };
  struct RowPacketCache {
    Buffer<RowPacket> packets;
    Buffer<std::uint32_t> slots, rows;
    Buffer<std::uint8_t> active_spectators;
    Buffer<T> staging;
    Buffer<std::uint64_t> ownership;
    Buffer<int> layout;
  };
  static constexpr std::uint32_t kPacketSign = std::uint32_t{1} << 31;
  static constexpr unsigned kPacketScaleShift = 29;
  static constexpr std::uint32_t kWeightedPacketRows = std::uint32_t{1}
                                                       << kPacketScaleShift;
  static constexpr auto kWeightedLinks = [] {
    constexpr auto root = std::numbers::sqrt2;
    constexpr auto normalized = root / 2;
    // Keep the rounded product used by gather and scatter.
    constexpr auto folded = normalized * root;
    return std::array{1.,  normalized,  root,  folded,
                      -1., -normalized, -root, -folded};
  }();

  static std::uint32_t WeightedLinkCode(double weight) {
    const auto found = std::ranges::find(kWeightedLinks, weight);
    ArrayRequire(found != kWeightedLinks.end(), ArrayErrorCode::kLayout);
    return as<std::uint32_t>(found - kWeightedLinks.begin());
  }

  struct ChannelBin {
    std::size_t first_channel = 0, channels = 0, spectators = 0, first_head = 0;
    std::uint16_t middle_irrep = Group::kIdentity;
    std::optional<std::size_t> coefficient_offset;
    std::size_t coefficient_rows = 0;
    std::size_t mask_offset = 0, owner_offset = 0;
    std::size_t paged_rows = 0;
  };
  struct SwapCoefficientRow {
    std::size_t stored, partner;
  };
  struct ChannelAddress {
    std::size_t bin;
    std::size_t local;
  };
  static constexpr auto kNoLink = std::numeric_limits<std::size_t>::max();
  static constexpr std::size_t kMaxOwnerPacketPages = 32;

  static std::size_t LinkCapacity(std::size_t raw_links) {
    if constexpr (kAbelianReal) {
      return ArrayMultiply(raw_links, 2);
    }
    return raw_links;
  }

  template <class F>
  void Phase(F&& work) const {
    if (context_ && context_->Size() > 1) {
      context_->Validate(work);
    } else {
      work();
    }
  }

  std::array<std::uint64_t, 4> BasisIdentity(
      std::span<const std::size_t> widths, CISTPSectorSelection selection,
      std::size_t alpha_electrons, CIDoubleGroupSelection coupled) const {
    BasisHash hash;
    hash.Text("autoqc-fci-stp-v3");
    hash.Word(SymmetryGroup::kConvention);
    if constexpr (kCoupled) {
      if constexpr (kRealTR) {
        hash.Text("kramers-real");
      }
      hash.Word(coupled.irrep);
      hash.Word(coupled.row);
      for (auto degree : {1UZ, 2UZ}) {
        hash.Word(coupled_space_->FoldSpectators(degree));
      }
      for (auto labels : {coupled.active_doublets, coupled.frozen_doublets}) {
        hash.Word(labels.size());
        for (auto label : labels) {
          hash.Word(label);
        }
      }
    } else if constexpr (kSymmetric) {
      hash.Word(selection.total_irrep);
      for (auto labels : {selection.active_labels, selection.frozen_labels}) {
        hash.Word(labels.size());
        for (auto label : labels) {
          hash.Word(label);
        }
      }
    }
    if constexpr (kAbelianTR) {
      if (kramers_map_) {
        hash.Text(kAbelianReal ? "kramers-self-dual" : "kramers-partner");
        hash.Word(kramers_map_->frozen_phase);
        for (const bool exact : kramers_map_->exact) {
          hash.Word(exact);
        }
        for (std::size_t p = 0; p < modes_; ++p) {
          hash.Word(kramers_map_->destinations.Data()[p]);
          hash.Word(kramers_map_->phases.Data()[p]);
        }
      }
    }
    const auto add_identity = [&](const CIActiveSpaceIdentity& id) {
      for (const auto* digest :
           {&id.hamiltonian.identity, &id.orbitals.identity, &id.frame.identity,
            &id.molecule_state}) {
        for (auto byte : *digest) {
          hash.Byte(byte);
        }
      }
      for (auto word :
           {id.hamiltonian.revision, id.orbitals.revision,
            as<std::uint64_t>(id.channel), as<std::uint64_t>(id.projection),
            as<std::uint64_t>(id.frame.dimension),
            as<std::uint64_t>(id.frame.representation),
            as<std::uint64_t>(id.frame.layout),
            std::bit_cast<std::uint64_t>(id.frame.small_component_scale)}) {
        hash.Word(word);
      }
      for (auto values : {id.columns, id.frozen_columns}) {
        hash.Word(values.size());
        for (auto value : values) {
          hash.Word(value);
        }
      }
    };
    hash.Word(kSpatial);
    hash.Word(h_.electrons);
    hash.Word(std::bit_cast<std::uint64_t>(h_.core_energy));
    if constexpr (kSpatial) {
      hash.Word(alpha_electrons);
      if constexpr (kCSF) {
        hash.Text("fixed-total-spin");
      }
      add_identity(h_.orbitals[0]);
      add_identity(h_.orbitals[1]);
    } else {
      hash.Word(std::uint64_t(h_.layout));
      add_identity(h_.identity);
      hash.Word(widths.size());
      for (auto value : widths) {
        hash.Word(value);
      }
    }
    const auto bytes = hash.Finish();
    std::array<std::uint64_t, 4> words{};
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      auto& word = words[i / 8];
      word = (word << 8) | bytes[i];
    }
    return words;
  }

  std::size_t SectorDimension(std::size_t degree, std::uint16_t irrep,
                              std::size_t removed_alpha = 0) const {
    if constexpr (kSpatial) {
      return spaces_->Dimension(irrep, {removed_alpha, degree - removed_alpha});
    } else if constexpr (kSymmetric) {
      return spaces_[degree]->Dimension(irrep);
    } else {
      return spaces_[degree]->Dimension();
    }
  }
  void Unrank(std::size_t degree, std::uint16_t irrep, std::size_t row,
              std::span<Word> bits, std::size_t removed_alpha = 0) const {
    if constexpr (kSpatial) {
      spaces_->UnrankInto(irrep, row, bits, scratch_bits_.Span(),
                          {removed_alpha, degree - removed_alpha});
    } else if constexpr (kSymmetric) {
      spaces_[degree]->UnrankInto(irrep, row, bits);
    } else {
      spaces_[degree]->UnrankInto(row, bits);
    }
  }
  std::size_t Rank(std::size_t degree, std::uint16_t irrep,
                   std::span<const Word> bits, std::size_t removed_alpha = 0) {
    if constexpr (kSpatial) {
      return spaces_->Rank(irrep, bits, scratch_bits_.Span(),
                           {removed_alpha, degree - removed_alpha});
    } else if constexpr (kSymmetric) {
      return spaces_[degree]->Rank(irrep, bits);
    } else {
      return spaces_[degree]->Rank(bits, counts_.Span());
    }
  }

  int CIThreads() const {
    int threads = options_.threads;
    if (context_) {
      const auto limit = ThreadingFor(context_->Policy()).outer_threads;
      threads = threads ? std::min(threads, limit) : limit;
    }
#ifdef _OPENMP
    if (!threads) {
      threads = omp_get_max_threads();
    }
#endif
    return std::max(1, threads);
  }

  void PrepareBinSim(std::span<const std::size_t> widths,
                     CISTPSectorSelection selection)
    requires(!kCSF)
  {
    const auto decode = [&](std::size_t row, auto emit) {
      if constexpr (kCoupled || kAbelianReal) {
        const auto w =
            BasisComponentsInto(row, bits_.Span(), scratch_bits_.Span());
        emit(bits_.Span(), w[0]);
        emit(scratch_bits_.Span(), w[1]);
      } else {
        UnrankInto(row, bits_.Span());
        emit(bits_.Span(), 1.);
      }
    };
    const int threads = CIThreads();
    const bool ordered =
        kSpatial || (!kSymmetric && widths.size() == 2 &&
                     widths[0] == modes_ / 2 && h_.electrons <= modes_ / 2);
    binsim_.emplace(h_, labels_.Span(), active_irrep_,
                    geometry_ ? geometry_->LocalBegin() : 0,
                    geometry_ ? geometry_->LocalRows() : Dimension(), decode,
                    CISpatialSectorSelection{alpha_electrons_, selection},
                    ordered, options_.roots, std::max(1, threads),
                    context_ && context_->Size() > 1, budget_);
  }
  void Prepare(std::span<const std::size_t> widths,
               CISTPSectorSelection selection, std::size_t alpha_electrons,
               CIDoubleGroupSelection coupled,
               const CIDoubleGroupKramersSelection* time_reversal,
               const CIAbelianKramersSelection* abelian_reversal) {
    h_.Validate();
    modes_ = h_.Modes();
    ArrayRequire(options_.threads >= 0 &&
                     (options_.action == CIAction::kSTP ||
                      (!kCSF && options_.action == CIAction::kBinSim)),
                 ArrayErrorCode::kLayout);
    if constexpr (!kSpatial) {
      ArrayRequire(CIStringProductSpace::ValidateWidths(widths) == modes_,
                   ArrayErrorCode::kLayout);
    }
    ArrayRequire(options_.spectators && options_.pair_rows && options_.roots,
                 ArrayErrorCode::kWorkspace);
    ArrayRequire(options_.csf_sigma == CISpinCSFSigma::kHybrid ||
                     (kCSF && options_.csf_sigma == CISpinCSFSigma::kGraph),
                 ArrayErrorCode::kLayout);
    const auto allocator = budget_.GetAllocator();
    if constexpr (kCoupled) {
      labels_ = AllocateSolverBuffer<std::uint16_t>(allocator, modes_);
      auto row = PrepareCovarianceRow(kRealTR || h_.electrons >= 2);
      if constexpr (kRealTR) {
        CheckCIDoubletTimeReversal(h_, *time_reversal, row.Span());
      }
      coupled_space_.emplace(coupled, h_, labels_.Span(), row.Span());
      active_irrep_ = coupled_space_->DiagonalIrrep();
    } else if constexpr (kSymmetric) {
      PrepareLabels(selection);
    } else {
      ArrayRequire(selection.active_labels.empty() &&
                       selection.frozen_labels.empty() &&
                       selection.total_irrep == Group::kIdentity,
                   ArrayErrorCode::kLayout);
    }
    if constexpr (kSpatial) {
      ArrayRequire(alpha_electrons <= h_.electrons, ArrayErrorCode::kLayout);
      const auto a = h_.AlphaModes();
      if constexpr (kCSF) {
        const auto twice_spin = alpha_electrons;
        const auto labels =
            kSymmetric ? labels_.Span().first(a) : labels_.Span();
        csf_space_.emplace(a, h_.electrons, twice_spin, labels, active_irrep_,
                           allocator);
        if (options_.csf_sigma == CISpinCSFSigma::kGraph) {
          graph_.emplace(h_, *csf_space_, labels, active_irrep_, twice_spin,
                         options_.spectators, options_.pair_rows,
                         options_.roots, allocator, CIThreads());
        }
        alpha_electrons = h_.electrons - (h_.electrons - twice_spin) / 2;
      }
      alpha_electrons_ = alpha_electrons;
      spaces_.emplace(
          std::array{a, modes_ - a},
          std::array{alpha_electrons, h_.electrons - alpha_electrons},
          labels_.Span(), budget_);
      scratch_bits_ =
          AllocateSolverBuffer<Word>(allocator, spaces_->ScratchWords());
    }
    bits_ = AllocateSolverBuffer<Word>(allocator,
                                       CIDeterminantSpace::Words(modes_));
    if constexpr (kCoupled) {
      scratch_bits_ = AllocateSolverBuffer<Word>(allocator, bits_.Size());
    }
    if constexpr (kAbelianTR) {
      if (abelian_reversal) {
        PrepareKramersMap(*abelian_reversal);
        scratch_bits_ = AllocateSolverBuffer<Word>(allocator, bits_.Size());
      }
    }
    if (h_.electrons >= 2) {
      pairs_ = AllocateSolverBuffer<Pair>(
          allocator, CIDeterminantSpace::Dimension(modes_, 2));
      std::size_t index = 0;
      for (std::size_t q = 1; q < modes_; ++q) {
        for (std::size_t p = 0; p < q; ++p) {
          pairs_.Data()[index++] = {p, q};
        }
      }
    }
    std::size_t channels = 0, ax_width = 0, links = 0;
    for (std::size_t degree = 0; degree <= std::min(h_.electrons, 2UZ);
         ++degree) {
      if constexpr (kSpatial) {
        if (!degree) {
          continue;
        }
      } else if constexpr (kSymmetric) {
        spaces_[degree].emplace(labels_.Span(), h_.electrons - degree,
                                allocator, budget_.AvailableBytes());
      } else {
        spaces_[degree].emplace(widths, h_.electrons - degree, allocator,
                                budget_.AvailableBytes());
      }
      if (!degree) {
        if constexpr (kCoupled) {
          coupled_space_->Prepare(*spaces_[0], bits_.Span(), allocator);
        }
        continue;
      }
      PrepareChannels(degree);
      const auto vacancies = modes_ - h_.electrons + degree;
      const auto per_spectator =
          CIDeterminantSpace::Dimension(vacancies, degree);
      for (const auto& bin : bins_[degree - 1]) {
        const auto page = std::min(options_.spectators, bin.spectators);
        channels = std::max(channels, bin.channels);
        links = std::max(
            links, ArrayMultiply(page, std::min(per_spectator, bin.channels)));
        ax_width = std::max(ax_width, ArrayMultiply(page, options_.roots));
      }
    }
    ArrayRequire(channels <= BlasCapabilities::kIntegerLimit &&
                     ax_width <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
    const auto row_cap = std::min(channels, options_.pair_rows);
    if constexpr (!kGrouped) {
      counts_ = AllocateSolverBuffer<std::size_t>(allocator, widths.size());
    }
    links_ = AllocateSolverBuffer<Link>(allocator, LinkCapacity(links));
    if constexpr (kCSF) {
      csf_panel_.order = AllocateSolverBuffer<std::size_t>(allocator, links);
      csf_panel_.determinants =
          AllocateSolverBuffer<std::size_t>(allocator, links);
      csf_panel_.values = AllocateSolverBuffer<T>(
          allocator, ArrayMultiply(links, options_.roots));
    }
    heads_ = AllocateSolverBuffer<std::size_t>(allocator, channels);
    row_channels_ = AllocateSolverBuffer<std::size_t>(allocator, row_cap);
    if (channels) {
      sparse_offsets_ = AllocateSolverBuffer<std::size_t>(
          allocator, ArraySizeAdd(ax_width, 1));
      sparse_channels_ = AllocateSolverBuffer<std::size_t>(allocator, channels);
    }
    gather_ = AllocateSolverBuffer<DensityScalar>(
        allocator, ArrayMultiply(channels, ax_width));
    contracted_ = AllocateSolverBuffer<DensityScalar>(
        allocator, ArrayMultiply(row_cap, ax_width));
    matrix_ = AllocateSolverBuffer<DensityScalar>(
        allocator, ArrayMultiply(row_cap, channels));
  }

  static std::size_t PairBase(std::size_t q) {
    return (q & 1) ? q * ((q - 1) / 2) : (q / 2) * (q - 1);
  }

  void PrepareLabels(CISTPSectorSelection selection) {
    const auto valid = [](auto label) {
      if (label >= Group::kIrrepCount) {
        return false;
      }
      if constexpr (requires { Group::kDoubleGroup; }) {
        return Group::CentralSign(label) == -1;
      }
      return true;
    };
    const auto frozen_count = [&] {
      if constexpr (kCSF) {
        return h_.orbitals[0].frozen_columns.size();
      } else if constexpr (kSpatial) {
        return ArraySizeAdd(h_.orbitals[0].frozen_columns.size(),
                            h_.orbitals[1].frozen_columns.size());
      } else {
        return h_.identity.frozen_columns.size();
      }
    }();
    ArrayRequire(
        selection.active_labels.size() == (kCSF ? modes_ / 2 : modes_) &&
            selection.frozen_labels.size() == frozen_count &&
            selection.total_irrep < Group::kIrrepCount &&
            std::ranges::all_of(selection.active_labels, valid) &&
            std::ranges::all_of(selection.frozen_labels, valid),
        ArrayErrorCode::kLayout);
    if constexpr (requires { Group::kDoubleGroup; }) {
      ArrayRequire(h_.layout == CIOrbitalLayout::kSpinOrbital,
                   ArrayErrorCode::kLayout);
    }
    auto frozen = Group::kIdentity;
    for (auto g : selection.frozen_labels) {
      if constexpr (kCSF) {
        g = Abelian::Product(g, g);
      } else if constexpr (!kSpatial) {
        if (h_.layout == CIOrbitalLayout::kInterleavedSpatial) {
          g = Abelian::Product(g, g);
        }
      }
      frozen = Abelian::Product(frozen, g);
    }
    active_irrep_ =
        Abelian::Product(selection.total_irrep, Group::Dual(frozen));
    if constexpr (requires { Group::kDoubleGroup; }) {
      ArrayRequire(
          Group::CentralSign(active_irrep_) == (h_.electrons % 2 ? -1 : 1),
          ArrayErrorCode::kLayout);
    }
    labels_ =
        AllocateSolverBuffer<std::uint16_t>(budget_.GetAllocator(), modes_);
    std::ranges::copy(selection.active_labels, labels_.Data());
    if constexpr (kCSF) {
      std::ranges::copy(selection.active_labels,
                        labels_.Span().subspan(modes_ / 2).begin());
    }
  }

  auto RawCoefficient(std::size_t degree, std::size_t p, std::size_t r) const {
    if (degree == 1) {
      return h_.OneBody(p, r);
    }
    if constexpr (!kSpatial) {
      if (h_.HasCanonicalPairs()) {
        return h_.CanonicalPair(p, r);
      }
    }
    const auto [a, b] = pairs_.Data()[p];
    const auto [c, d] = pairs_.Data()[r];
    return h_.Antisymmetrized(a, b, c, d);
  }

  DensityScalar Coefficient(std::size_t degree, std::size_t p,
                            std::size_t r) const {
    const auto value = ProjectCoefficient(RawCoefficient(degree, p, r));
    if constexpr (!kSpatial) {
      if (lifted_one_body_ && degree == 2) {
        return value + LiftedOneBody(p, r);
      }
    }
    return value;
  }

  DensityScalar LiftedOneBody(std::size_t dest, std::size_t source) const
    requires(!kSpatial)
  {
    // Contract the identity on the other electron of an exterior pair.
    const auto [p, q] = pairs_.Data()[dest];
    const auto [r, s] = pairs_.Data()[source];
    using Element = decltype(h_.OneBody(p, r));
    Element value{};
    if (q == s) {
      value += h_.OneBody(p, r);
    }
    if (p == r) {
      value += h_.OneBody(q, s);
    }
    if (p == s) {
      value -= h_.OneBody(q, r);
    }
    if (q == r) {
      value -= h_.OneBody(p, s);
    }
    return ProjectCoefficient(value) / double(h_.electrons - 1);
  }

  static DensityScalar ProjectCoefficient(auto value) {
    if constexpr (kRealTR) {
      return std::real(value);
    } else {
      return value;
    }
  }

  bool UsesReadyRows(std::size_t degree) const {
    if constexpr (kSpatial) {
      return false;
    } else {
      return degree == 2 && h_.pair_rows.has_value();
    }
  }

  void PrepareChannels(std::size_t degree) {
    const auto channels = degree == 1 ? modes_ : pairs_.Size();
    auto& bins = bins_[degree - 1];
    if constexpr (kGrouped) {
      const auto allocator = budget_.GetAllocator();
      auto& addresses = channel_addresses_[degree - 1];
      auto& indices = channel_indices_[degree - 1];
      addresses = AllocateSolverBuffer<ChannelAddress>(allocator, channels);
      indices = AllocateSolverBuffer<std::size_t>(allocator, channels);
      for (std::size_t i = 0; i < channels; ++i) {
        const auto [p, q] = degree == 1 ? Pair{i, i} : pairs_.Data()[i];
        auto irrep = Group::kIdentity;
        if constexpr (kSymmetric) {
          irrep = degree == 1
                      ? labels_.Data()[p]
                      : Abelian::Product(labels_.Data()[p], labels_.Data()[q]);
        }
        std::size_t removed_alpha = 0;
        if constexpr (kSpatial) {
          const auto a = h_.AlphaModes();
          removed_alpha = std::size_t(p < a) + (degree == 2 && q < a);
        }
        const auto b = removed_alpha * Group::kIrrepCount + irrep;
        addresses.Data()[i] = {b, bins[b].channels++};
      }
      std::size_t first = 0;
      for (std::size_t b = 0; b < bins.size(); ++b) {
        auto& bin = bins[b];
        bin.first_channel = first;
        first += bin.channels;
        const auto g = as<std::uint16_t>(b % Group::kIrrepCount);
        bin.middle_irrep = Abelian::Product(active_irrep_, Group::Dual(g));
        if (bin.channels) {
          bin.spectators =
              SectorDimension(degree, bin.middle_irrep, b / Group::kIrrepCount);
          if constexpr (kAbelianReal) {
            if (RealFolding(degree)) {
              // A paired charge or spectator contributes the same real action.
              const auto dual = Group::Dual(g);
              if (g > dual) {
                bin.spectators = 0;
              } else if (g == dual) {
                auto& index = kramers_map_->spectators[b];
                index.Prepare(
                    *spaces_[degree], bin.middle_irrep, bits_.Span(), allocator,
                    [&](auto row, auto bits) {
                      TimeReverseOccupation(bits, scratch_bits_.Span());
                      return row <= spaces_[degree]->Rank(bin.middle_irrep,
                                                          scratch_bits_.Span());
                    });
                bin.spectators = index.Dimension();
              }
            }
          }
          if constexpr (kCoupled) {
            if (bin.spectators && coupled_space_->FoldSpectators(degree)) {
              if (degree == 1) {
                if (!coupled_space_->KeepOneBodyChannel(g)) {
                  bin.spectators = 0;
                }
              } else {
                bin.spectators = coupled_space_->PrepareSpectators(
                    *spaces_[degree], bin.middle_irrep, bits_.Span(),
                    allocator);
              }
            }
          }
        }
      }
      for (std::size_t i = 0; i < channels; ++i) {
        const auto [irrep, local] = addresses.Data()[i];
        indices.Data()[bins[irrep].first_channel + local] = i;
      }
      if constexpr (kSymmetric) {
        using Element = decltype(h_.OneBody(0, 0));
        if constexpr (!kSpatial && kCacheCoefficientBlocks &&
                      std::same_as<IntegralScalar, DensityScalar>) {
          if (degree == 2 && h_.pair_blocks) {
            direct_pair_blocks_ =
                std::ranges::equal(h_.pair_blocks->addresses, addresses.Span(),
                                   [](auto stored, auto channel) {
                                     return stored.block == channel.bin &&
                                            stored.local == channel.local;
                                   });
            if (direct_pair_blocks_) {
              return;
            }
          }
        }
        // Cross-irrep entries must be structurally zero in each spin block.
        if constexpr (!kSpatial) {
          if (UsesReadyRows(degree)) {
            // Deferred until cache admission so validation can fill blocks
            // from the same sequential pass through the pair rows.
            return;
          }
        }
        for (std::size_t r = 0; r < channels; ++r) {
          const auto target = addresses.Data()[r].bin;
          for (std::size_t p = 0; p < r; ++p) {
            const auto source = addresses.Data()[p].bin;
            if (source != target &&
                source / Group::kIrrepCount == target / Group::kIrrepCount) {
              ArrayRequire(RawCoefficient(degree, p, r) == Element{} &&
                               RawCoefficient(degree, r, p) == Element{},
                           ArrayErrorCode::kLayout);
            }
            if constexpr (kRealTR && !std::is_same_v<IntegralScalar, double>) {
              if (source == target) {
                // The unitary swap and canonical Theta induce conjugation
                // up to a common phase on each diagonal-group sector.
                const auto value = RawCoefficient(degree, p, r);
                ArrayRequire(H::Equal(value, {value.real(), 0.}),
                             ArrayErrorCode::kLayout);
              }
            }
          }
        }
      }
    } else {
      bins[0].channels = channels;
      bins[0].spectators = SectorDimension(degree, Group::kIdentity);
    }
  }

  ChannelAddress Address(std::size_t degree, std::size_t id) const {
    if constexpr (kGrouped) {
      return channel_addresses_[degree - 1].Data()[id];
    } else {
      return {Group::kIdentity, id};
    }
  }
  std::size_t Channel(std::size_t degree, const ChannelBin& bin,
                      std::size_t local) const {
    if constexpr (kGrouped) {
      return channel_indices_[degree - 1].Data()[bin.first_channel + local];
    } else {
      return local;
    }
  }

  LinkWeight SpectatorWeight(std::size_t degree,
                             std::span<const Word> bits) const {
    if constexpr (kCoupled) {
      // For a nonfixed orbit the two projected contractions coincide.
      // Apply sqrt(2) in each of gather and its adjoint scatter.
      if (coupled_space_->FoldSpectators(degree) &&
          (degree == 1 || !coupled_space_->Fixed(bits))) {
        return std::numbers::sqrt2;
      }
    }
    return 1;
  }

  std::size_t BasisComponentsBound() const {
    if constexpr (kCoupled) {
      return 1 + coupled_space_->IsPairSector();
    } else if constexpr (kAbelianReal) {
      return 2;
    }
    return 1;
  }

  template <class F>
  void VisitRowRemovals(std::size_t degree, std::size_t row, F&& use) {
    const auto build = [&](std::span<Word> occupation, auto weight) {
      RemovalLinks(degree, occupation, [&](std::size_t channel, int sign) {
        const auto [group, local] = Address(degree, channel);
        const auto& bin = bins_[degree - 1][group];
        if (!bin.spectators) {
          return;
        }
        auto middle = Rank(degree, bin.middle_irrep, occupation,
                           group / Group::kIrrepCount);
        if constexpr (kAbelianReal) {
          unsigned scale = 0;
          if (RealFolding(degree)) {
            const auto irrep = as<std::uint16_t>(group);
            if (irrep == Group::Dual(irrep)) {
              const auto& index = kramers_map_->spectators[group];
              if (!index.Contains(middle)) {
                return;
              }
              middle = index.Rank(middle);
            }
            scale = RealSpectatorScale(degree, irrep, occupation);
          }
          use(group, local, middle,
              LinkWeight((weight ^ (sign < 0 ? 2U : 0U)) | scale));
        } else {
          if constexpr (kCoupled) {
            if (degree == 2 && coupled_space_->FoldSpectators(degree)) {
              const auto representative =
                  coupled_space_->SpectatorRank(bin.middle_irrep, middle);
              if (!representative) {
                return;
              }
              middle = *representative;
            }
          }
          use(group, local, middle,
              sign * weight * SpectatorWeight(degree, occupation));
        }
      });
    };
    auto bits = bits_.Span();
    if constexpr (kCSF) {
      ForBasisDeterminants(row, bits, build);
    } else if constexpr (kCoupled) {
      auto partner = scratch_bits_.Span();
      const auto weights = BasisComponentsInto(row, bits, partner);
      build(bits, weights[0]);
      if (weights[1]) {
        build(partner, weights[1]);
      }
    } else if constexpr (kAbelianReal) {
      auto partner = scratch_bits_.Span();
      const auto weights = RealBasisWeights(row, bits, partner);
      build(bits, weights[0]);
      if (weights[1] != kNoWeight) {
        build(partner, weights[1]);
      }
    } else {
      UnrankInto(row, bits);
      build(bits, 1);
    }
  }

  // Build from owned N-electron rows. Each removal contributes one link to
  // the page containing the resulting N-1 or N-2 string.
  void PrepareCachedLinks() {
    if (!options_.cached_link_bytes || !h_.electrons || !Dimension()) {
      return;
    }
    const auto rows = geometry_ ? geometry_->LocalRows() : Dimension();
    const auto first = geometry_ ? geometry_->LocalBegin() : 0;
    const auto components = BasisComponentsBound();
    const bool weighted = kCoupled && components == 2;
    const bool compact =
        (kSpatial || kComplexRowPackets || weighted) &&
        (!rows || rows - 1 <= std::numeric_limits<std::uint32_t>::max()) &&
        options_.spectators - 1 <= std::numeric_limits<std::uint16_t>::max();
    const auto link_bytes =
        compact ? sizeof(CompactCachedLink) : sizeof(CachedLink);
    const auto degrees = std::min(h_.electrons, 2UZ);
    std::array<std::size_t, 2> head_counts{}, link_counts{};
    std::size_t bytes = 0;
    const auto capacity =
        std::min(options_.cached_link_bytes, budget_.AvailableBytes());
    const auto admit = [&](std::size_t count, std::size_t width,
                           std::size_t element_size, std::size_t& elements) {
      if (count && width > (capacity - bytes) / element_size / count) {
        return false;
      }
      elements = count * width;
      bytes += elements * element_size;
      return true;
    };
    for (std::size_t degree = 1; degree <= degrees; ++degree) {
      auto& heads = head_counts[degree - 1];
      for (auto& bin : bins_[degree - 1]) {
        const auto pages = bin.spectators / options_.spectators +
                           (bin.spectators % options_.spectators != 0);
        bin.first_head = heads;
        std::size_t count = 0;
        if (!admit(pages, bin.channels, sizeof(std::size_t), count)) {
          return;
        }
        heads += count;
      }
      const auto removals = CIDeterminantSpace::Dimension(h_.electrons, degree);
      auto per_row = ArrayMultiply(removals, components);
      if constexpr (kCoupled) {
        if (coupled_space_->FoldSpectators(degree)) {
          // Two target components retain one removal per swap orbit.
          // A fixed two-body spectator can add one extra link when both
          // singly occupied doublets are removed.
          per_row = ArraySizeAdd(removals, degree == 2);
        }
      }
      if constexpr (kAbelianReal) {
        if (RealFolding(degree)) {
          per_row = ArraySizeAdd(removals, degree == 2);
        }
      }
      auto sentinel = 0UZ;
      if (!admit(1, 1, sizeof(std::size_t), sentinel) ||
          !admit(rows, per_row, link_bytes, link_counts[degree - 1])) {
        return;
      }
    }
    const auto allocator = budget_.GetAllocator();
    for (std::size_t degree = 1; degree <= degrees; ++degree) {
      auto& bank = cached_[degree - 1];
      bank.offsets = AllocateSolverBuffer<std::size_t>(
          allocator, head_counts[degree - 1] + 1);
      auto offsets = bank.offsets.Span();
      std::ranges::fill(offsets, 0UZ);
      const auto visit = [&](auto&& store) {
        for (auto row = 0UZ; row < rows; ++row) {
          VisitRowRemovals(
              degree, first + row,
              [&](auto group, auto channel, auto middle, LinkWeight weight) {
                const auto& bin = bins_[degree - 1][group];
                const auto page = middle / options_.spectators;
                const auto head =
                    bin.first_head + page * bin.channels + channel;
                store(offsets[head],
                      CachedLink{row, middle % options_.spectators, weight});
              });
        }
      };
      visit([](auto& count, const auto&) { ++count; });
      auto used = 0UZ;
      for (auto& count : offsets.first(offsets.size() - 1)) {
        used = ArraySizeAdd(used, count);
        count = used;
      }
      const auto capacity = link_counts[degree - 1];
      ArrayRequire(used <= capacity && (components != 1 || used == capacity),
                   ArrayErrorCode::kLayout);
      offsets.back() = used;
      // Fill backwards to preserve the previous channel traversal order.
      if (compact) {
        bank.compact_links =
            AllocateSolverBuffer<CompactCachedLink>(allocator, capacity);
        visit([&](auto& end, const auto& link) {
          bank.compact_links.Data()[--end] = {
              as<std::uint32_t>(link.row), as<std::uint16_t>(link.spectator),
              weighted ? as<std::int16_t>(WeightedLinkCode(link.weight))
                       : as<std::int16_t>(link.weight)};
        });
      } else {
        bank.links = AllocateSolverBuffer<CachedLink>(allocator, capacity);
        visit([&](auto& end, const auto& link) {
          bank.links.Data()[--end] = link;
        });
      }
    }
    cached_link_bytes_ = bytes;
    heads_ = {};
    links_ = {};
  }

  std::size_t SwapPairChannel(const ChannelBin& bin, std::size_t local) const
    requires kCoupled
  {
    const auto [p, q] = pairs_.Data()[Channel(2, bin, local)];
    // Swapping adjacent doublet partners preserves pair order except when
    // the pair consists of both partners in a single doublet.
    const auto a = p ^ 1UZ, b = q ^ 1UZ;
    return Address(2, PairIndex(std::max(a, b), std::min(a, b),
                                PairKind::kAntisymmetric))
        .local;
  }

  bool TryPrepareSwapCoefficientRows(std::size_t capacity,
                                     std::size_t& elements)
    requires kCoupled
  {
    auto remaining = capacity - elements;
    bool dense_fits = true;
    for (const auto& bin : bins_[1]) {
      if (!bin.spectators) {
        continue;
      }
      if (bin.channels > remaining / bin.channels) {
        dense_fits = false;
        break;
      }
      remaining -= bin.channels * bin.channels;
    }
    if (dense_fits) {
      return false;
    }

    const auto channels = pairs_.Size();
    const auto map_bytes = ArrayMultiply(channels, sizeof(SwapCoefficientRow));
    const auto map_cost = map_bytes / sizeof(DensityScalar) +
                          (map_bytes % sizeof(DensityScalar) != 0);
    if (map_cost > capacity - elements) {
      return false;
    }
    remaining = capacity - elements - map_cost;
    std::array<std::size_t, kBins> sizes{};
    for (std::size_t b = 0; b < bins_[1].size(); ++b) {
      const auto& bin = bins_[1][b];
      if (!bin.spectators) {
        continue;
      }
      // One additional row stores the physical diagonal as supplied by
      // the reader. It is independent of the covariance diagonal metadata.
      auto rows = 1UZ;
      for (std::size_t i = 0; i < bin.channels; ++i) {
        rows += i <= SwapPairChannel(bin, i);
      }
      if (rows > remaining / bin.channels) {
        return false;
      }
      remaining -= rows * bin.channels;
      sizes[b] = rows;
    }
    auto mapping = Buffer<SwapCoefficientRow>::CreateForOverwrite(
        budget_.GetAllocator(), channels);
    if (!mapping) {
      return false;
    }
    swap_coefficient_rows_ = std::move(mapping.Value());
    for (std::size_t b = 0; b < bins_[1].size(); ++b) {
      auto& bin = bins_[1][b];
      if (!sizes[b]) {
        continue;
      }
      bin.coefficient_offset = elements;
      bin.coefficient_rows = sizes[b];
      elements += sizes[b] * bin.channels;
      const auto map = swap_coefficient_rows_.Span().subspan(bin.first_channel,
                                                             bin.channels);
      auto next = 0UZ;
      for (std::size_t i = 0; i < map.size(); ++i) {
        const auto partner = SwapPairChannel(bin, i);
        map[i] = {partner < i ? map[partner].stored : next++, partner};
      }
    }
    return true;
  }

  void PrepareCoefficientBlocks()
    requires kCacheCoefficientBlocks
  {
    if (lifted_one_body_) {
      if (!UsesReadyRows(2)) {
        FillCoefficientBlocks(2);
      }
      return;
    }
    if (!cached_link_bytes_ &&
        (!options_.cached_link_bytes || (!kSpatial && !UsesReadyRows(2)) ||
         !Dimension())) {
      return;
    }
    const auto capacity =
        std::min(options_.cached_link_bytes - cached_link_bytes_,
                 budget_.AvailableBytes()) /
        sizeof(DensityScalar);
    const auto degrees = std::min(h_.electrons, 2UZ);
    std::size_t elements = 0;
    for (std::size_t degree = 1; degree <= degrees; ++degree) {
      if (degree == 2 && direct_pair_blocks_) {
        continue;
      }
      const bool ready = UsesReadyRows(degree);
      if (!cached_link_bytes_ && !ready && !kSpatial) {
        continue;
      }
      if constexpr (kCoupled) {
        if (ready && !coupled_space_->IsPairSector() &&
            coupled_space_->ExactPairSwap() &&
            TryPrepareSwapCoefficientRows(capacity, elements)) {
          continue;
        }
      }
      for (auto& bin : bins_[degree - 1]) {
        const bool reusable =
            bin.spectators > (ready ? 0 : options_.spectators);
        if (reusable && bin.channels &&
            bin.channels <= (capacity - elements) / bin.channels) {
          bin.coefficient_offset = elements;
          elements += bin.channels * bin.channels;
        }
      }
    }
    if (!elements) {
      return;
    }
    auto cache = Buffer<DensityScalar>::CreateForOverwrite(
        budget_.GetAllocator(), elements);
    if (!cache) {
      for (auto& bins : bins_) {
        for (auto& bin : bins) {
          bin.coefficient_offset.reset();
          bin.coefficient_rows = 0;
        }
      }
      swap_coefficient_rows_ = {};
      return;
    }
    coefficient_blocks_ = std::move(cache.Value());
    for (std::size_t degree = 1; degree <= degrees; ++degree) {
      if (!UsesReadyRows(degree)) {
        FillCoefficientBlocks(degree);
      }
    }
  }

  void FillCoefficientBlocks(std::size_t degree) {
    for (const auto& bin : bins_[degree - 1]) {
      if (bin.coefficient_offset) {
        const auto block = ArrayColumnMatrix(
            coefficient_blocks_.Span().subspan(*bin.coefficient_offset),
            bin.channels, bin.channels);
        for (std::size_t r = 0; r < bin.channels; ++r) {
          const auto source = Channel(degree, bin, r);
          for (std::size_t i = 0; i < bin.channels; ++i) {
            block.At({i, r}) =
                Coefficient(degree, Channel(degree, bin, i), source);
          }
        }
      }
    }
  }

  void PrepareLiftedPairBlocks()
    requires(!kSpatial)
  {
    if (h_.electrons < 3 || !options_.cached_link_bytes) {
      return;
    }
    if constexpr (kCoupled) {
      if (coupled_space_->FoldSpectators(2) &&
          !coupled_space_->FoldSpectators(1)) {
        return;
      }
    } else if constexpr (!kCacheCoefficientBlocks) {
      if (UsesReadyRows(2)) {
        return;
      }
    }
    Buffer<DensityScalar> coefficients;
    const auto reserve = [&] {
      if (!cached_link_bytes_) {
        return false;
      }
      const auto capacity =
          std::min(options_.cached_link_bytes - cached_link_bytes_,
                   budget_.AvailableBytes()) /
          sizeof(DensityScalar);
      auto elements = 0UZ;
      for (const auto& bin : bins_[1]) {
        if (bin.spectators) {
          if (bin.channels > (capacity - elements) / bin.channels) {
            return false;
          }
          elements += bin.channels * bin.channels;
        }
      }
      auto cache = Buffer<DensityScalar>::CreateForOverwrite(
          budget_.GetAllocator(), elements);
      if (!cache) {
        return false;
      }
      coefficients = std::move(cache.Value());
      return true;
    };
    if (!(context_ && context_->Size() > 1 ? context_->AgreePrepared(reserve)
                                           : reserve())) {
      return;
    }
    coefficient_blocks_ = std::move(coefficients);
    auto offset = 0UZ;
    for (auto& bin : bins_[1]) {
      if (bin.spectators) {
        bin.coefficient_offset = offset;
        offset += bin.channels * bin.channels;
      }
    }
    direct_pair_blocks_ = false;
    lifted_one_body_ = true;
  }

  std::size_t FirstSigmaDegree() const {
    return lifted_one_body_ ? 2 : 1;
  }

  void PrepareReadyCoefficientBlocks()
    requires kCacheCoefficientBlocks
  {
    if (h_.electrons < 2 || !UsesReadyRows(2)) {
      return;
    }
    const auto addresses = channel_addresses_[1].Span();
    using Element = decltype(h_.OneBody(0, 0));
    for (std::size_t r = 0; r < addresses.size(); ++r) {
      const auto row = h_.pair_rows->ReadRow(r);
      const auto target = addresses[r];
      const auto& bin = bins_[1][target.bin];
      NDArray<DensityScalar, 2> block;
      auto stored = target.local;
      if (bin.coefficient_offset) {
        block = ArrayColumnMatrix(
            coefficient_blocks_.Span().subspan(*bin.coefficient_offset),
            bin.coefficient_rows ? bin.coefficient_rows : bin.channels,
            bin.channels);
        if (bin.coefficient_rows) {
          const auto entry =
              swap_coefficient_rows_.Data()[bin.first_channel + target.local];
          stored = entry.partner < target.local ? bin.coefficient_rows
                                                : entry.stored;
          block.At({bin.coefficient_rows - 1, target.local}) =
              ProjectCoefficient(row[r]);
        }
      }
      for (std::size_t p = 0; p < addresses.size(); ++p) {
        const auto source = addresses[p];
        if (source.bin != target.bin) {
          ArrayRequire(row[p] == Element{}, ArrayErrorCode::kLayout);
        } else {
          if constexpr (kRealTR && !std::is_same_v<IntegralScalar, double>) {
            ArrayRequire(H::Equal(row[p], {row[p].real(), 0.}),
                         ArrayErrorCode::kLayout);
          }
          if (bin.coefficient_offset && stored < block.shape()[0]) {
            auto value = ProjectCoefficient(row[p]);
            if (lifted_one_body_) {
              value += LiftedOneBody(r, p);
            }
            block.At({stored, source.local}) = value;
          }
        }
      }
    }
  }

  std::size_t PanelSpectatorAddress(const ChannelBin& bin, std::size_t degree,
                                    std::size_t group,
                                    std::size_t address) const {
    if constexpr (kCoupled) {
      if (degree == 2 && coupled_space_->FoldSpectators(degree)) {
        return coupled_space_->SpectatorAddress(bin.middle_irrep, address);
      }
    }
    if constexpr (kAbelianReal) {
      const auto irrep = as<std::uint16_t>(group % Group::kIrrepCount);
      if (RealFolding(degree) && irrep == Group::Dual(irrep)) {
        return kramers_map_->spectators[group].Select(address);
      }
    }
    return address;
  }

  std::size_t CoefficientCacheBytes() const {
    return coefficient_blocks_.Bytes() + swap_coefficient_rows_.Bytes();
  }

  // A spectator and removal channel determine the original determinant.
  // Even partner determinants share a coefficient address with distinct links.
  bool PrepareRowPackets(std::size_t allowance)
    requires kRowPackets
  {
    const auto dimension = Dimension();
    auto index_limit = kPacketSign;
    if constexpr (kCoupled) {
      if (coupled_space_->IsPairSector()) {
        index_limit = kWeightedPacketRows;
      }
    }
    if (dimension >= index_limit ||
        options_.spectators > kNoLink / kMaxOwnerPacketPages) {
      return false;
    }
    const auto page_width = options_.spectators * kMaxOwnerPacketPages;
    auto total_slots = 0UZ;
    auto total_spectators = 0UZ;
    for (const auto& bin : bins_[1]) {
      total_spectators = ArraySizeAdd(total_spectators, bin.spectators);
      total_slots = ArraySizeAdd(total_slots,
                                 ArrayMultiply(bin.spectators, bin.channels));
    }
    const auto slot_bytes = ArraySizeAdd(
        ArrayMultiply(total_slots, sizeof(std::uint32_t)), total_spectators);
    if (!total_slots || slot_bytes > allowance) {
      return false;
    }
    struct Width {
      std::size_t spectators;
      std::array<std::size_t, kBins + 1> offset;
    };
    struct Tally {
      std::size_t last_row, rows;
    };
    // Each wider candidate merges neighboring packets within the same bin.
    // Count all candidates in the same removal-link traversal.
    constexpr auto kWidths = kComplexRowPackets ? 5UZ : 4UZ;
    std::array<Width, kWidths> choices;
    auto levels = 0UZ, tally_count = 0UZ, last_packets = 0UZ;
    for (auto width = page_width; levels < choices.size();) {
      auto& next = choices[levels];
      next.spectators = width;
      auto end = tally_count;
      for (auto b = 0UZ; b < kBins; ++b) {
        const auto n = bins_[1][b].spectators;
        next.offset[b] = end;
        end = ArraySizeAdd(end, n / width + (n % width != 0));
      }
      next.offset[kBins] = end;
      const auto packets = end - tally_count;
      if (!packets || packets == last_packets ||
          end > allowance / sizeof(Tally)) {
        break;
      }
      tally_count = end;
      last_packets = packets;
      ++levels;
      if (width > kNoLink / 2) {
        break;
      }
      width *= 2;
    }
    if (!levels) {
      return false;
    }
    const auto allocator = budget_.GetAllocator();
    auto counts = Buffer<Tally>::Create(allocator, tally_count);
    if (!counts) {
      return false;
    }
    auto tally = counts.Value().Span();
    for (auto row = 0UZ; row < dimension; ++row) {
      VisitRowRemovals(2, row, [&](auto group, auto, auto middle, double) {
        const auto base = middle / page_width;
        for (auto level = 0UZ; level < levels; ++level) {
          auto& packet = tally[choices[level].offset[group] + (base >> level)];
          if (packet.last_row != row + 1) {
            packet.last_row = row + 1;
            ++packet.rows;
          }
        }
      });
    }
    const auto pair_links = ArrayMultiply(
        dimension, PairCount(h_.electrons, PairKind::kAntisymmetric));
    const auto ranks = as<std::size_t>(context_->Size());
    using Panel = OwnerPreparedPanel<T>;
    const auto owner_words = ArrayMultiply(ranks, Panel::kMetadataWords);
    const auto layout_words = ArrayMultiply(ranks, Panel::kLayoutWords);
    const auto mpi_bytes =
        ArraySizeAdd(ArrayMultiply(owner_words, sizeof(std::uint64_t)),
                     ArrayMultiply(layout_words, sizeof(int)));
    if (mpi_bytes > allowance - slot_bytes) {
      return false;
    }
    const auto payload_budget = allowance - slot_bytes - mpi_bytes;
    const auto bytes_per_row = ArrayMultiply(options_.roots, sizeof(T));
    constexpr auto kPacketBytes = sizeof(RowPacket) + sizeof(std::size_t);
    struct Footprint {
      std::size_t packets = 0, rows = 0, peak = 0;
    };
    std::array<std::array<Footprint, kWidths>, kBins> footprints{};
    auto minimum_peak = 0UZ;
    for (auto b = 0UZ; b < kBins; ++b) {
      for (auto level = 0UZ; level < levels; ++level) {
        const auto& offsets = choices[level].offset;
        auto& shape = footprints[b][level];
        shape.packets = offsets[b + 1] - offsets[b];
        for (const auto& packet : tally.subspan(offsets[b], shape.packets)) {
          shape.rows = ArraySizeAdd(shape.rows, packet.rows);
          shape.peak = std::max(shape.peak, packet.rows);
        }
      }
      minimum_peak = std::max(minimum_peak, footprints[b][0].peak);
    }
    std::array<std::size_t, kBins> selected;
    std::array best{kNoLink, kNoLink, kNoLink};
    const auto descriptor_limit =
        (allowance - counts.Value().Bytes()) / sizeof(RowPacket);
    // At each possible shared staging peak, wider packets can only remove
    // duplicate rows and boundaries. Each bin can therefore choose separately.
    for (const auto& bin : footprints) {
      for (const auto& limit : std::span(bin).first(levels)) {
        const auto peak = limit.peak;
        if (!peak || peak < minimum_peak || peak >= dimension ||
            peak + 1 > payload_budget / bytes_per_row) {
          continue;
        }
        std::array<std::size_t, kBins> widths;
        auto rows = 0UZ, packets = 0UZ;
        for (auto b = 0UZ; b < kBins; ++b) {
          auto level = levels - 1;
          while (footprints[b][level].peak > peak) {
            --level;
          }
          widths[b] = level;
          const auto& shape = footprints[b][level];
          rows = ArraySizeAdd(rows, shape.rows);
          packets = ArraySizeAdd(packets, shape.packets);
        }
        const auto lanes = ArrayMultiply(peak + 1, options_.roots);
        const std::array candidate{rows, packets, lanes};
        const auto remaining = payload_budget - (peak + 1) * bytes_per_row;
        if (candidate >= best || rows >= pair_links / 2 ||
            packets > descriptor_limit || packets > remaining / kPacketBytes ||
            rows >
                (remaining - packets * kPacketBytes) / sizeof(std::uint32_t)) {
          continue;
        }
        selected = widths;
        best = candidate;
      }
    }
    const auto [total_rows, packets, lanes] = best;
    if (total_rows == kNoLink) {
      return false;
    }
    auto descriptors =
        Buffer<RowPacket>::CreateForOverwrite(allocator, packets);
    if (!descriptors) {
      return false;
    }
    const auto planned = descriptors.Value().Span();
    std::array<std::size_t, kBins> starts;
    auto next = 0UZ, slot = 0UZ, row_offset = 0UZ, spectator_offset = 0UZ;
    for (auto b = 0UZ; b < kBins; ++b) {
      const auto& bin = bins_[1][b];
      const auto& choice = choices[selected[b]];
      auto counted = choice.offset[b];
      starts[b] = next;
      for (auto first = 0UZ; first < bin.spectators;) {
        const auto count = std::min(choice.spectators, bin.spectators - first);
        planned[next++] = {b,          first, count,           slot,
                           row_offset, 0,     spectator_offset};
        spectator_offset += count;
        row_offset += tally[counted++].rows;
        slot += count * bin.channels;
        first += count;
      }
    }
    ArrayRequire(next == packets && row_offset == total_rows &&
                     slot == total_slots &&
                     spectator_offset == total_spectators,
                 ArrayErrorCode::kLayout);
    tally = {};
    counts.Value() = {};
    auto last_rows =
        Buffer<std::size_t>::CreateForOverwrite(allocator, packets);
    if (!last_rows) {
      return false;
    }
    const auto last = last_rows.Value().Span();
    std::ranges::fill(last, kNoLink);
    auto slots = Buffer<std::uint32_t>::Create(allocator, total_slots);
    auto rows =
        Buffer<std::uint32_t>::CreateForOverwrite(allocator, total_rows);
    auto active_spectators =
        Buffer<std::uint8_t>::Create(allocator, total_spectators);
    auto staging = Buffer<T>::CreateForOverwrite(allocator, lanes);
    auto ownership =
        Buffer<std::uint64_t>::CreateForOverwrite(allocator, owner_words);
    auto layout = Buffer<int>::CreateForOverwrite(allocator, layout_words);
    if (!slots || !rows || !active_spectators || !staging || !ownership ||
        !layout) {
      return false;
    }
    const auto local_begin = geometry_->LocalBegin();
    const auto local_rows = geometry_->LocalRows();
    for (auto row = 0UZ; row < dimension; ++row) {
      const bool local = row >= local_begin && row - local_begin < local_rows;
      VisitRowRemovals(
          2, row, [&](auto group, auto channel, auto middle, double weight) {
            const auto width = choices[selected[group]].spectators;
            const auto window = starts[group] + middle / width;
            auto& packet = planned[window];
            const auto spectator = middle - packet.first;
            const auto index =
                packet.slot + spectator * bins_[1][group].channels + channel;
            // Scatter uses the same removals. Only the owner of an output
            // row needs to contract this spectator.
            if (local) {
              active_spectators.Value()
                  .Data()[packet.spectator_offset + spectator] = 1;
            }
            if (last[window] != row) {
              last[window] = row;
              rows.Value().Data()[packet.row_offset + packet.rows++] =
                  as<std::uint32_t>(row);
            }
            ArrayRequire(!slots.Value().Data()[index], ArrayErrorCode::kLayout);
            auto code = as<std::uint32_t>(packet.rows);
            if (index_limit == kWeightedPacketRows) {
              code |= WeightedLinkCode(weight) << kPacketScaleShift;
            } else {
              ArrayRequire(std::abs(weight) == 1., ArrayErrorCode::kLayout);
              if (weight < 0.) {
                code |= kPacketSign;
              }
            }
            slots.Value().Data()[index] = code;
          });
    }
    row_packets_ = {
        std::move(descriptors.Value()), std::move(slots.Value()),
        std::move(rows.Value()),        std::move(active_spectators.Value()),
        std::move(staging.Value()),     std::move(ownership.Value()),
        std::move(layout.Value())};
    return true;
  }

  template <bool kWeighted = false>
  void ApplyRowPackets(NDArray<const T, 2> x, NDArray<T, 2> y,
                       std::size_t first_row)
    requires kRowPackets
  {
    auto next = 0UZ, root = 0UZ, columns = 0UZ;
    const auto packets = row_packets_.packets.Span();
    const auto produce =
        [&](bool reduces) -> std::optional<OwnerPreparedPanel<T>> {
      if (columns) {
        const auto& packet = packets[next];
        const auto& bin = bins_[1][packet.group];
        const auto values =
            row_packets_.staging.Span().first((packet.rows + 1) * columns);
        if (y.shape()[0]) {
          for (auto first = 0UZ; first < packet.count;) {
            const auto count =
                std::min(options_.spectators, packet.count - first);
            // The dense packet sweep and sparse gathers use this scratch
            // in separate paths.
            const auto spectator_slots = sparse_offsets_.Span().first(count);
            const auto supported =
                row_packets_.active_spectators.Span().subspan(
                    packet.spectator_offset + first, count);
            auto active = 0UZ;
            for (auto i = 0UZ; i < count; ++i) {
              spectator_slots[i] = supported[i] ? active++ : kNoLink;
            }
            if (!active) {
              first += count;
              continue;
            }
            const auto packed = ArrayColumnMatrix(gather_.Span(), bin.channels,
                                                  active * columns);
            const auto codes = row_packets_.slots.Span().subspan(
                packet.slot + first * bin.channels, count * bin.channels);
            const auto signed_value = [](T coefficient, std::uint32_t code) {
              if constexpr (kWeighted) {
                return coefficient * kWeightedLinks[code >> kPacketScaleShift];
              } else if constexpr (sizeof(double) == sizeof(std::uint64_t) &&
                                   sizeof(T) == (kComplexRowPackets ? 2 : 1) *
                                                    sizeof(double) &&
                                   std::numeric_limits<double>::is_iec559 &&
                                   std::numeric_limits<double>::digits == 53 &&
                                   (std::endian::native ==
                                        std::endian::little ||
                                    std::endian::native == std::endian::big)) {
                const auto sign = as<std::uint64_t>(code & kPacketSign) << 32;
                if constexpr (kComplexRowPackets) {
                  using Words = std::array<std::uint64_t, 2>;
                  const auto words = std::bit_cast<Words>(coefficient);
                  return std::bit_cast<T>(
                      Words{words[0] ^ sign, words[1] ^ sign});
                } else {
                  return std::bit_cast<T>(
                      std::bit_cast<std::uint64_t>(coefficient) ^ sign);
                }
              } else {
                return code & kPacketSign ? -coefficient : coefficient;
              }
            };
            constexpr auto kIndexMask =
                (kWeighted ? kWeightedPacketRows : kPacketSign) - 1;
            for (auto i = 0UZ; i < count; ++i) {
              if (spectator_slots[i] == kNoLink) {
                continue;
              }
              if constexpr (kComplexRowPackets) {
                if (columns == 2) {
                  auto* const first_root =
                      packed.data() + 2 * spectator_slots[i] * bin.channels;
                  auto* const second_root = first_root + bin.channels;
                  for (auto c = 0UZ; c < bin.channels; ++c) {
                    const auto code = codes[i * bin.channels + c];
                    const auto row = (code & kIndexMask) * 2UZ;
                    first_root[c] = signed_value(values[row], code);
                    second_root[c] = signed_value(values[row + 1], code);
                  }
                  continue;
                }
              }
              for (auto j = 0UZ; j < columns; ++j) {
                const auto* const source = values.data() + j;
                auto* const dest =
                    packed.data() +
                    (spectator_slots[i] * columns + j) * bin.channels;
                for (auto c = 0UZ; c < bin.channels; ++c) {
                  const auto code = codes[i * bin.channels + c];
                  const auto row = (code & kIndexMask) * columns;
                  dest[c] = signed_value(source[row], code);
                }
              }
            }
            const auto page = GetLinks(2, packet.group, packet.first + first,
                                       count, first_row, y.shape()[0]);
            ContractAndScatter<false, true>(page, 2, bin, packed.AsConst(), y,
                                            root, columns, first_row,
                                            spectator_slots);
            first += count;
          }
        }
        root += columns;
        if (root == y.shape()[1]) {
          root = 0;
          ++next;
        }
      }
      if (next == packets.size()) {
        return std::nullopt;
      }
      const auto& packet = packets[next];
      columns = std::min(options_.roots, y.shape()[1] - root);
      auto staging =
          row_packets_.staging.Span().first((packet.rows + 1) * columns);
      std::ranges::fill(reduces ? staging : staging.first(columns), T{});
      const auto rows =
          row_packets_.rows.Span().subspan(packet.row_offset, packet.rows);
      const auto lo = std::ranges::lower_bound(rows, first_row);
      const auto hi = std::ranges::lower_bound(rows, first_row + x.shape()[0]);
      const auto first = as<std::size_t>(lo - rows.begin());
      const auto count = as<std::size_t>(hi - lo);
      for (auto i = first; i < first + count; ++i) {
        for (auto j = 0UZ; j < columns; ++j) {
          staging[(i + 1) * columns + j] =
              x.At({rows[i] - first_row, root + j});
        }
      }
      return OwnerPreparedPanel<T>{staging.subspan(columns), first * columns,
                                   count * columns};
    };
    if (!context_->TryGatherOwnedPreparedPanels<T>(
            row_packets_.ownership.Span(), row_packets_.layout.Span(),
            [&] { return produce(false); })) {
      context_->SumNodeGroupedPreparedPanels<T>(
          [&]() -> std::optional<std::span<T>> {
            const auto panel = produce(true);
            return panel ? std::optional(panel->values) : std::nullopt;
          });
    }
  }

  bool PreparePanelMasks() {
    if (!cached_link_bytes_) {
      return false;
    }
    const auto capacity =
        std::min(options_.cached_link_bytes - cached_link_bytes_ -
                     CoefficientCacheBytes(),
                 budget_.AvailableBytes()) /
        sizeof(std::uint64_t);
    auto used = 0UZ;
    for (auto& bins : std::span(bins_).subspan(FirstSigmaDegree() - 1)) {
      for (auto& bin : bins) {
        const auto words = CIPanelMaskWords(bin.channels);
        if (words && bin.spectators > (capacity - used) / words) {
          return false;
        }
        bin.mask_offset = used;
        used += bin.spectators * words;
      }
    }
    if (!used) {
      return false;
    }
    auto masks = Buffer<std::uint64_t>::Create(budget_.GetAllocator(), used);
    if (!masks) {
      return false;
    }
    panel_masks_ = std::move(masks.Value());
    auto bits = bits_.Span();
    const auto occupied = [&](std::size_t mode) {
      constexpr auto width = CIDeterminantSpace::kWordBits;
      return (bits[mode / width] >> (mode % width)) & 1U;
    };
    for (std::size_t degree = FirstSigmaDegree(); degree <= bins_.size();
         ++degree) {
      for (std::size_t group = 0; group < kBins; ++group) {
        const auto& bin = bins_[degree - 1][group];
        const auto words = CIPanelMaskWords(bin.channels);
        for (std::size_t i = 0; i < bin.spectators; ++i) {
          const auto address = PanelSpectatorAddress(bin, degree, group, i);
          Unrank(degree, bin.middle_irrep, address, bits,
                 group / Group::kIrrepCount);
          auto* const mask = panel_masks_.Data() + bin.mask_offset + i * words;
          // A removed orbital must be vacant in the spectator determinant.
          for (std::size_t c = 0; c < bin.channels; ++c) {
            const auto channel = Channel(degree, bin, c);
            const auto [p, q] =
                degree == 1 ? Pair{channel, channel} : pairs_.Data()[channel];
            if (!occupied(p) && !occupied(q)) {
              mask[c / 64] |= std::uint64_t{1} << (c % 64);
            }
          }
        }
      }
    }
    return true;
  }

  bool PreparePagedPanelMask() {
    auto words = 0UZ;
    for (auto degree = 1UZ; degree <= bins_.size(); ++degree) {
      const auto vacancies = modes_ - h_.electrons + degree;
      const auto links = CIDeterminantSpace::Dimension(vacancies, degree);
      for (auto& bin : bins_[degree - 1]) {
        if (bin.spectators) {
          const auto link_rows = links_.Size() / std::min(links, bin.channels);
          bin.paged_rows =
              std::min({bin.spectators, link_rows, sparse_offsets_.Size() - 1});
          words = std::max(
              words,
              ArrayMultiply(bin.paged_rows, CIPanelMaskWords(bin.channels)));
        }
      }
    }
    if (!words || words > budget_.AvailableBytes() / sizeof(std::uint64_t)) {
      return false;
    }
    auto mask = Buffer<std::uint64_t>::CreateForOverwrite(
        budget_.GetAllocator(), words);
    if (!mask) {
      return false;
    }
    paged_panel_mask_ = std::move(mask.Value());
    return true;
  }

  void PreparePanelOwners() {
    Buffer<std::uint64_t> workspace;
    const auto mark_owners = [&](std::span<std::uint64_t> tags,
                                 std::uint64_t tag) {
      for (std::size_t degree = FirstSigmaDegree(); degree <= bins_.size();
           ++degree) {
        for (std::size_t group = 0; group < kBins; ++group) {
          const auto& bin = bins_[degree - 1][group];
          for (auto first = 0UZ; first < bin.spectators;) {
            const auto count =
                std::min(options_.spectators, bin.spectators - first);
            const auto page =
                GetLinks(degree, group, first, count, geometry_->LocalBegin(),
                         geometry_->LocalRows());
            auto* const base = tags.data() + bin.owner_offset + first;
            for (std::size_t c = 0; c < bin.channels; ++c) {
              Visit(page, c,
                    [&](const auto& link) { base[link.spectator] = tag; });
            }
            first += count;
          }
        }
      }
    };
    if (!context_->AgreePrepared([&] {
          auto count = 0UZ, pages = 0UZ;
          for (auto& bins : std::span(bins_).subspan(FirstSigmaDegree() - 1)) {
            for (auto& bin : bins) {
              bin.owner_offset = count;
              count = ArraySizeAdd(count, bin.spectators);
              pages = ArraySizeAdd(
                  pages, bin.spectators / options_.spectators +
                             (bin.spectators % options_.spectators != 0));
            }
          }
          const auto allowance =
              std::min(options_.cached_link_bytes - cached_link_bytes_ -
                           CoefficientCacheBytes() - panel_masks_.Bytes(),
                       budget_.AvailableBytes());
          if (gather_.Bytes() > allowance ||
              pages > (allowance - gather_.Bytes()) / sizeof(PanelScope) ||
              count >
                  (allowance - gather_.Bytes() - pages * sizeof(PanelScope)) /
                      (sizeof(std::uint64_t) + sizeof(PanelOwnership))) {
            return false;
          }
          const auto allocator = budget_.GetAllocator();
          auto tags =
              Buffer<std::uint64_t>::CreateForOverwrite(allocator, count);
          auto owners =
              Buffer<PanelOwnership>::CreateForOverwrite(allocator, count);
          auto staging = Buffer<DensityScalar>::CreateForOverwrite(
              allocator, gather_.Size());
          auto schedule =
              Buffer<PanelScope>::CreateForOverwrite(allocator, pages);
          if (!tags || !owners || !staging || !schedule) {
            return false;
          }
          workspace = std::move(tags.Value());
          panel_owners_ = std::move(owners.Value());
          owner_staging_ = std::move(staging.Value());
          owner_schedule_ = std::move(schedule.Value());
          return true;
        }) ||
        !context_->ResolvePanelOwnership(workspace.Span(), panel_owners_.Span(),
                                         mark_owners)) {
      panel_owners_ = {};
      owner_staging_ = {};
      owner_schedule_ = {};
      return;
    }
    auto page = 0UZ;
    for (const auto& bins : std::span(bins_).subspan(FirstSigmaDegree() - 1)) {
      for (const auto& bin : bins) {
        for (auto first = 0UZ; first < bin.spectators;) {
          const auto count =
              std::min(options_.spectators, bin.spectators - first);
          const auto owners =
              panel_owners_.Span().subspan(bin.owner_offset + first, count);
          const bool shared = std::ranges::any_of(owners, [](auto owner) {
            return owner == PanelOwnership::kShared;
          });
          owner_schedule_.Data()[page++] =
              shared ? PanelScope::kShared : PanelScope::kNode;
          first += count;
        }
      }
    }
    workspace = {};
    PrepareOwnerPackets();
  }

  void PrepareOwnerPackets() {
    const auto pages = owner_schedule_.Span();
    const auto staging_bytes = owner_staging_.Bytes();
    if (pages.size() < 2 || !staging_bytes) {
      return;
    }
    const auto used = cached_link_bytes_ + CoefficientCacheBytes() +
                      panel_masks_.Bytes() + panel_owners_.Bytes() +
                      owner_schedule_.Bytes() + owner_staging_.Bytes();
    const auto allowance = std::min(
        options_.cached_link_bytes - std::min(used, options_.cached_link_bytes),
        budget_.AvailableBytes());
    // Reserve enough descriptors for any packet width of at least two.
    const auto schedule_bytes =
        (1 + (pages.size() - 1) / 2) * sizeof(PanelScope);
    const auto local_pages = std::min(
        {kMaxOwnerPacketPages, pages.size(),
         (allowance - std::min(allowance, schedule_bytes)) / staging_bytes});
    const auto width = context_->MinCount(local_pages);
    if (width < 2) {
      return;
    }
    Buffer<PanelScope> schedule;
    Buffer<DensityScalar> staging;
    if (!context_->AgreePrepared([&] {
          const auto packets = 1 + (pages.size() - 1) / width;
          const auto allocator = budget_.GetAllocator();
          auto packed_schedule =
              Buffer<PanelScope>::CreateForOverwrite(allocator, packets);
          auto packed_staging = Buffer<DensityScalar>::CreateForOverwrite(
              allocator, width * owner_staging_.Size());
          if (!packed_schedule || !packed_staging) {
            return false;
          }
          schedule = std::move(packed_schedule.Value());
          staging = std::move(packed_staging.Value());
          return true;
        })) {
      return;
    }
    for (std::size_t i = 0; i < schedule.Size(); ++i) {
      const auto first = i * width;
      const auto entries =
          pages.subspan(first, std::min(width, pages.size() - first));
      schedule.Data()[i] =
          std::ranges::find(entries, PanelScope::kShared) == entries.end()
              ? PanelScope::kNode
              : PanelScope::kShared;
    }
    owner_packet_schedule_ = std::move(schedule);
    owner_staging_ = std::move(staging);
    owner_packet_pages_ = width;
  }

  // Both gather and scatter use the same cached links. All channels at a
  // spectator therefore share its ownership, even when the integrals mix them.
  template <class Panel, class Use>
  void VisitOwnedPanel(const Panel& panel, std::span<const std::uint64_t> masks,
                       Use&& use) const {
    const auto& bin = bins_[panel.degree - 1][panel.group];
    const auto owners = panel_owners_.Span().subspan(
        bin.owner_offset + panel.first, panel.count);
    const auto words = CIPanelMaskWords(bin.channels);
    auto* const data = panel.packed.data();
    for (std::size_t i = 0; i < panel.count; ++i) {
      const auto owner = owners[i];
      if (owner == PanelOwnership::kNone) {
        continue;
      }
      for (std::size_t j = 0; j < panel.roots; ++j) {
        auto* const lane = data + (i * panel.roots + j) * bin.channels;
        for (auto w = 0UZ; w < words; ++w) {
          for (auto bits = masks[i * words + w]; bits; bits &= bits - 1) {
            use(owner, lane[w * 64 + std::countr_zero(bits)]);
          }
        }
      }
    }
  }

  template <class F>
  void RemovalLinks(std::size_t degree, std::span<Word> bits, F&& add) const {
    const auto occupied = [&](auto start) {
      return CIDeterminantSpace::NextMode(bits, modes_, start, true);
    };
    const auto phase = [&](auto mode) {
      return CIDeterminantSpace::Phase(bits, mode);
    };
    const auto flip = [&](auto mode) {
      CIDeterminantSpace::Toggle(bits, mode);
    };
    for (auto q = occupied(0); q < modes_; q = occupied(q + 1)) {
      const auto sign_q = phase(q);
      flip(q);
      if (degree == 1) {
        add(q, sign_q);
      } else if (q) {
        for (auto p = occupied(0); p < q; p = occupied(p + 1)) {
          // Removing p first lowers the original prefix count at q by one.
          const auto sign = -sign_q * phase(p);
          flip(p);
          add(PairBase(q) + p, sign);
          flip(p);
        }
      }
      flip(q);
    }
  }

  template <class U>
  static NDArray<U, 2> ColumnBlock(NDArray<U, 1> x) {
    return {x.Storage(),
            {x.Size(), 1},
            {x.strides()[0], 0},
            x.Origin(),
            x.IsConjugated()};
  }

  template <class Out, class... In>
  void CheckOutput(Out out, In... in) const {
    if constexpr (kSpatial) {
      ArrayCheckOutput(out, h_.one_body[0], h_.one_body[1], h_.same_spin[0],
                       h_.same_spin[1], h_.mixed_spin, in...);
      for (const auto& id : h_.orbitals) {
        ArrayCheckScratch(id.columns, out);
        ArrayCheckScratch(id.frozen_columns, out);
      }
    } else {
      ArrayCheckOutput(out, h_.one_body, h_.chemists, in...);
      if (h_.pair_integrals) {
        ArrayCheckOutput(out, *h_.pair_integrals);
      }
      if (h_.pair_rows) {
        ArrayCheckScratch(h_.pair_rows->cache, out);
        ArrayCheckScratch(h_.pair_rows->diagonal, out);
      }
      if (h_.pair_blocks) {
        ArrayCheckScratch(h_.pair_blocks->values, out);
        ArrayCheckScratch(h_.pair_blocks->addresses, out);
        ArrayCheckScratch(h_.pair_blocks->layout, out);
      }
      ArrayCheckScratch(h_.identity.columns, out);
      ArrayCheckScratch(h_.identity.frozen_columns, out);
    }
  }
  void ValidateBlock(NDArray<const T, 2> x, NDArray<T, 2> y,
                     std::size_t rows) const {
    ArrayRequire(x.shape()[0] == rows && y.shape()[0] == rows &&
                     x.shape()[1] == y.shape()[1],
                 ArrayErrorCode::kShape);
    CheckOutput(y, x);
  }

  void CheckDensityFrame(const CISTPOperator& ket) const {
    ArrayRequire(context_ == ket.context_ && modes_ == ket.modes_ &&
                     h_.electrons == ket.h_.electrons &&
                     std::ranges::equal(labels_.Span(), ket.labels_.Span()),
                 ArrayErrorCode::kLayout);
    const auto match = [](const CIActiveSpaceIdentity& a,
                          const CIActiveSpaceIdentity& b) {
      ArrayRequire(
          a.frame == b.frame && a.channel == b.channel &&
              a.projection == b.projection &&
              a.molecule_state == b.molecule_state &&
              a.orbitals == b.orbitals &&
              std::ranges::equal(a.columns, b.columns) &&
              std::ranges::equal(a.frozen_columns, b.frozen_columns) &&
              (a.frozen_columns.empty() || a.hamiltonian == b.hamiltonian),
          ArrayErrorCode::kLayout);
    };
    if constexpr (kSpatial) {
      ArrayRequire(h_.AlphaModes() == ket.h_.AlphaModes(),
                   ArrayErrorCode::kLayout);
      match(h_.orbitals[0], ket.h_.orbitals[0]);
      match(h_.orbitals[1], ket.h_.orbitals[1]);
    } else {
      ArrayRequire(h_.layout == ket.h_.layout, ArrayErrorCode::kLayout);
      match(h_.identity, ket.h_.identity);
    }
  }

  Buffer<IntegralScalar> PrepareCovarianceRow(bool needed)
    requires(kCoupled || kAbelianTR)
  {
    const auto pairs =
        needed && h_.pair_rows ? h_.pair_rows->diagonal.size() : 0;
    if (!pairs || pairs > budget_.AvailableBytes() / sizeof(IntegralScalar)) {
      return {};
    }
    return AllocateSolverBuffer<IntegralScalar>(budget_.GetAllocator(), pairs);
  }

  void PrepareKramersMap(const CIAbelianKramersSelection& selection)
    requires kAbelianTR
  {
    ArrayRequire(
        (Group::Dual(active_irrep_) == active_irrep_) == kAbelianReal &&
            (h_.electrons % 2 == 0) == kAbelianReal,
        ArrayErrorCode::kLayout);
    const auto exact = [&] {
      auto row = PrepareCovarianceRow(true);
      return CheckCISpinorTimeReversal(h_, selection.active, selection.frozen,
                                       row.Span());
    }();
    const auto check_labels = [](auto labels, const auto& action) {
      for (std::size_t p = 0; p < labels.size(); ++p) {
        ArrayRequire(labels[action.Destinations()[p]] == Group::Dual(labels[p]),
                     ArrayErrorCode::kLayout);
      }
    };
    check_labels(selection.sector.active_labels, selection.active);
    check_labels(selection.sector.frozen_labels, selection.frozen);
    const auto allocator = budget_.GetAllocator();
    // The frozen vacuum is fully occupied, so each partner exchange is odd.
    unsigned frozen_phase = selection.frozen.Dimension() & 3U;
    for (const auto phase : selection.frozen.Phases()) {
      frozen_phase = (frozen_phase + phase) & 3U;
    }
    kramers_map_.emplace(
        KramersMap{AllocateSolverBuffer<std::size_t>(allocator, modes_),
                   AllocateSolverBuffer<std::uint8_t>(allocator, modes_),
                   frozen_phase, exact});
    std::ranges::copy(selection.active.Destinations(),
                      kramers_map_->destinations.Data());
    std::ranges::copy(selection.active.Phases(), kramers_map_->phases.Data());
  }

  bool RealFolding(std::size_t degree) const
    requires kAbelianReal
  {
    return kramers_map_->exact[degree - 1];
  }

  unsigned RealSpectatorScale(std::size_t degree, std::uint16_t group,
                              std::span<const Word> bits) const
    requires kAbelianReal
  {
    if (!RealFolding(degree)) {
      return 0;
    }
    if (group != Group::Dual(group)) {
      return kFoldedWeight;
    }
    const auto destinations = kramers_map_->destinations.Span();
    for (auto p = CIDeterminantSpace::NextMode(bits, modes_, 0, true);
         p < modes_;
         p = CIDeterminantSpace::NextMode(bits, modes_, p + 1, true)) {
      const auto q = destinations[p];
      if (!(bits[q / CIDeterminantSpace::kWordBits] >>
                (q % CIDeterminantSpace::kWordBits) &
            1U)) {
        return kFoldedWeight;
      }
    }
    return 0;
  }

  unsigned TimeReverseOccupation(std::span<const Word> input,
                                 std::span<Word> output) const
    requires kAbelianTR
  {
    return CIDeterminantSpace::TransformOccupationInto(
        input, output, kramers_map_->destinations.Span(),
        kramers_map_->phases.Span(), kramers_map_->frozen_phase);
  }

  static constexpr std::uint8_t kNoWeight = 16;
  static constexpr unsigned kFoldedWeight = 8;

  static double RealWeightFactor(unsigned weight)
    requires kAbelianReal
  {
    const auto magnitude = weight & 4U ? std::numbers::sqrt2 / 2 : 1.;
    return weight & 2U ? -magnitude : magnitude;
  }

  // The low two bits are the quarter turn. Bit two encodes 1/sqrt(2).
  static DensityScalar DecodeRealWeight(std::uint8_t weight)
    requires kAbelianReal
  {
    return MonomialQuarterTurn(weight & 3U,
                               weight & 4U ? std::numbers::sqrt2 / 2 : 1.);
  }

  std::array<std::uint8_t, 2> RealBasisWeights(std::size_t row,
                                               std::span<Word> bits,
                                               std::span<Word> partner) const
    requires kAbelianReal
  {
    Unrank(0, active_irrep_, row, bits);
    const auto phase = TimeReverseOccupation(bits, partner);
    const auto mate = spaces_[0]->Rank(active_irrep_, partner);
    if (row == mate) {
      return {as<std::uint8_t>(phase / 2), kNoWeight};
    }
    // For i<j, B_i=(D_i+lambda D_j)/sqrt(2) and
    // B_j=i*(D_i-lambda D_j)/sqrt(2). Theta^2=1 gives equal partner phases.
    if (row < mate) {
      return {4, as<std::uint8_t>(4 + phase)};
    }
    return {as<std::uint8_t>(4 + ((phase + 3) & 3U)), 5};
  }

  double RealBasisDiagonal(std::size_t row)
    requires kAbelianReal
  {
    const auto bits = bits_.Span(), partner = scratch_bits_.Span();
    const auto weights = RealBasisWeights(row, bits, partner);
    const auto a = CIDeterminantDiagonal(h_, bits, modes_).real();
    if (weights[1] == kNoWeight) {
      return a;
    }
    const auto b = CIDeterminantDiagonal(h_, partner, modes_).real();
    std::array<std::size_t, 2> difference{};
    std::size_t n = 0;
    for (std::size_t word = 0; word < bits.size(); ++word) {
      for (auto changed = bits[word] & ~partner[word]; changed;
           changed &= changed - 1) {
        if (n == difference.size()) {
          return std::midpoint(a, b);
        }
        difference[n++] =
            word * CIDeterminantSpace::kWordBits + std::countr_zero(changed);
      }
    }
    // Only a double substitution connects nonfixed even partners here.
    ArrayRequire(n == 2, ArrayErrorCode::kLayout);
    const auto [p, q] = difference;
    const auto d = kramers_map_->destinations.Span();
    const auto [r, s] = std::minmax(d[p], d[q]);
    const auto sign = CIDeterminantSpace::Phase(bits, p) *
                      CIDeterminantSpace::Phase(bits, q) *
                      CIDeterminantSpace::Phase(partner, r) *
                      CIDeterminantSpace::Phase(partner, s);
    const auto phase = (4U + weights[1] - weights[0]) & 3U;
    return std::midpoint(a, b) +
           sign * MonomialQuarterTurn(phase, h_.Antisymmetrized(p, q, r, s))
                      .real();
  }

  void CheckPartnerRow(const CISTPOperator& partner) const
    requires kCoupled
  {
    CheckDensityFrame(partner);
    ArrayRequire(
        !coupled_space_->IsPairSector() &&
            coupled_space_->Irrep() == partner.coupled_space_->Irrep() &&
            Row() != partner.Row() && Dimension() == partner.Dimension() &&
            h_.identity.hamiltonian == partner.h_.identity.hamiltonian &&
            h_.core_energy == partner.h_.core_energy,
        ArrayErrorCode::kLayout);
  }

  void CheckTimeReversedPartner(const CISTPOperator& partner) const
    requires(kAbelianTR && !kAbelianReal)
  {
    CheckDensityFrame(partner);
    ArrayRequire(
        partner.active_irrep_ == TimeReversedActiveIrrep() &&
            partner.Dimension() == Dimension() &&
            h_.identity.hamiltonian == partner.h_.identity.hamiltonian &&
            h_.core_energy == partner.h_.core_energy,
        ArrayErrorCode::kLayout);
  }

  std::pair<std::size_t, unsigned> TimeReversedPreimage(CISTPOperator& partner,
                                                        std::size_t row)
    requires(kAbelianTR && !kAbelianReal)
  {
    auto preimage = scratch_bits_.Span();
    partner.Unrank(0, partner.active_irrep_, row, partner.bits_.Span());
    // Theta^2=-1 makes the two partner phases differ by a minus sign.
    const auto phase =
        TimeReverseOccupation(partner.bits_.Span(), preimage) ^ 2U;
    return {Rank(0, active_irrep_, preimage), phase};
  }

  template <class Read>
  void MapTimeReversedRows(CISTPOperator& partner, std::size_t first,
                           NDArray<T, 1> output, Read&& read)
    requires(kAbelianTR && !kAbelianReal)
  {
    for (std::size_t row = 0; row < output.Size(); ++row) {
      const auto [source, phase] = TimeReversedPreimage(partner, first + row);
      output.At({row}) = MonomialQuarterTurn(phase, std::conj(read(source)));
    }
  }

  template <std::size_t rank>
  void DistributedDensityInto(typename Geometry::ConstVector bra,
                              CISTPOperator& ket_operator,
                              typename Geometry::ConstVector ket,
                              NDArray<DensityScalar, rank> output, int root) {
    WithDensityVectors(bra, ket_operator, ket, rank, root,
                       [&](auto left, auto right, auto first_left,
                           auto first_right, bool share) {
                         DensityInto(left, ket_operator, right, output,
                                     first_left, first_right, root, share);
                       });
  }

  template <std::size_t degree, std::size_t rank>
  void GramDensityInto(NDArray<const T, 1> bra, CISTPOperator& ket_operator,
                       NDArray<const T, 1> ket,
                       NDArray<DensityScalar, rank> output,
                       std::size_t first_bra, std::size_t first_ket, int root,
                       bool share) {
    static_assert(degree >= 1 && degree <= 4);
    static_assert(rank == 2 || (degree >= 3 && rank == 2 * degree));
    Phase([&] {
      if (this != &ket_operator) {
        CheckDensityFrame(ket_operator);
      }
      ArrayRequire(!context_ || (0 <= root && root < context_->Size()),
                   ArrayErrorCode::kLayout);
      const auto rows = [](const CISTPOperator& op) {
        return op.geometry_ ? op.geometry_->LocalRows() : op.Dimension();
      };
      ArrayRequire(
          bra.Size() == rows(*this) && ket.Size() == rows(ket_operator),
          ArrayErrorCode::kShape);
      if (!context_ || context_->Rank() == root) {
        if constexpr (rank != 2) {
          ArrayRequire(std::ranges::all_of(output.shape(),
                                           [&](auto n) { return n == modes_; }),
                       ArrayErrorCode::kShape);
        }
        CheckOutput(output, bra, ket);
        if (this != &ket_operator) {
          ket_operator.CheckOutput(output);
        }
      } else {
        ArrayRequire(!output.Size(), ArrayErrorCode::kShape);
      }
    });
    const auto emit = [&](bool left, auto&& use) {
      auto& op = left ? *this : ket_operator;
      const auto amplitudes = left ? bra : ket;
      const auto first = left ? first_bra : first_ket;
      for (auto i = 0UZ; i < amplitudes.Size(); ++i) {
        const auto amplitude = DensityScalar(amplitudes.At({i}));
        if (amplitude == DensityScalar{}) {
          continue;
        }
        const auto row = first + i;
        const auto bits = op.bits_.Span();
        const auto component = [&](auto occupation, auto weight) {
          use(occupation, amplitude * DensityScalar(weight));
        };
        if constexpr (kCSF) {
          op.ForBasisDeterminants(row, bits, component);
        } else if constexpr (kCoupled || kAbelianReal) {
          const auto partner = op.scratch_bits_.Span();
          const auto weights = op.BasisComponentsInto(row, bits, partner);
          component(bits, weights[0]);
          if (std::abs(weights[1]) != 0.) {
            component(partner, weights[1]);
          }
        } else {
          op.UnrankInto(row, bits);
          component(bits, 1);
        }
      }
    };
    const auto page_rows =
        std::min(options_.spectators, ket_operator.options_.spectators);
    const auto phase = [&](auto&& work) { Phase(work); };
    if constexpr (rank == 2) {
      CIPackedRDMInto<degree>(modes_, h_.electrons, page_rows, share,
                              budget_.GetAllocator(), context_, root, emit,
                              phase, output);
    } else {
      CIRawHighRDMInto<degree>(modes_, h_.electrons, page_rows, share,
                               budget_.GetAllocator(), context_, root, emit,
                               phase, output);
    }
  }

  template <std::size_t degree>
  void RawDensityInto(NDArray<const T, 1> bra, CISTPOperator& ket_operator,
                      NDArray<const T, 1> ket,
                      NDArray<DensityScalar, 2 * degree> output,
                      std::size_t first_bra, std::size_t first_ket, int root,
                      bool share) {
    static_assert(degree >= 1 && degree <= 4);
    if constexpr (degree == 1) {
      DensityInto(bra, ket_operator, ket, output.TransposeView({1, 0}),
                  first_bra, first_ket, root, share);
    } else if constexpr (degree == 2) {
      DensityInto(bra, ket_operator, ket, output.TransposeView({3, 2, 0, 1}),
                  first_bra, first_ket, root, share);
    } else {
      GramDensityInto<degree>(bra, ket_operator, ket, output, first_bra,
                              first_ket, root, share);
    }
  }

  static bool SameDensityView(NDArray<const T, 1> bra,
                              NDArray<const T, 1> ket) {
    return bra.data() == ket.data() && bra.Size() == ket.Size() &&
           bra.strides()[0] == ket.strides()[0] &&
           bra.IsConjugated() == ket.IsConjugated();
  }

  template <class F>
  void WithDensityVectors(typename Geometry::ConstVector bra,
                          CISTPOperator& ket_operator,
                          typename Geometry::ConstVector ket,
                          std::uint64_t operation, int root, F&& use) {
    const auto& geometry = DistributedSpace();
    context_->MatchWords(std::array<std::uint64_t, 3>{
        operation, as<std::uint64_t>(root), this == &ket_operator});
    Phase([&] {
      ArrayRequire(ket_operator.context_ == context_, ArrayErrorCode::kLayout);
      geometry.ValidateVector(bra);
      ket_operator.DistributedSpace().ValidateVector(ket);
    });
    const auto& ket_geometry = ket_operator.DistributedSpace();
    geometry.MatchBank(bra);
    ket_geometry.MatchBank(ket);
    // The matched banks and columns give the same answer on empty owners too.
    const bool share = this == &ket_operator &&
                       bra.Array().Descriptor().Identity() ==
                           ket.Array().Descriptor().Identity() &&
                       bra.FirstColumn() == ket.FirstColumn() &&
                       bra.Array().IsConjugated() == ket.Array().IsConjugated();
    geometry.WithLocal(bra, [&](auto left) {
      ket_geometry.WithLocal(ket, [&](auto right) {
        use(left, right, geometry.LocalBegin(), ket_geometry.LocalBegin(),
            share);
      });
    });
  }

  void SpinFreeDensityInto(NDArray<const T, 1> bra, CISTPOperator& ket_operator,
                           NDArray<const T, 1> ket, NDArray<T, 2> one,
                           NDArray<T, 4> two, int root, bool share_panel)
    requires kCSF
  {
    const bool owns = !context_ || context_->Rank() == root;
    const auto rows = [](const CISTPOperator& op) {
      return op.geometry_ ? op.geometry_->LocalRows() : op.Dimension();
    };
    Phase([&] {
      CheckDensityFrame(ket_operator);
      ArrayRequire(graph_ && ket_operator.graph_ &&
                       (!context_ || (0 <= root && root < context_->Size())),
                   ArrayErrorCode::kLayout);
      ArrayRequire(
          bra.Size() == rows(*this) && ket.Size() == rows(ket_operator),
          ArrayErrorCode::kShape);
      if (owns) {
        const auto spatial_modes = h_.AlphaModes();
        const auto matches = [&](auto size) { return size == spatial_modes; };
        ArrayRequire(std::ranges::all_of(one.shape(), matches) &&
                         std::ranges::all_of(two.shape(), matches),
                     ArrayErrorCode::kShape);
        CheckOutput(one, two, bra, ket);
        CheckOutput(two, bra, ket);
        if (this != &ket_operator) {
          ket_operator.CheckOutput(one);
          ket_operator.CheckOutput(two);
        }
      } else {
        ArrayRequire(!one.Size() && !two.Size(), ArrayErrorCode::kShape);
      }
    });
    if (owns) {
      FillInto(one, T{});
      FillInto(two, T{});
    }
    if (h_.electrons && Dimension() && ket_operator.Dimension() &&
        alpha_electrons_ == ket_operator.alpha_electrons_) {
      graph_->SpinFreeRDMInto(bra, *ket_operator.graph_, ket, one, two,
                              context_, root, share_panel);
    }
  }

  template <std::size_t rank>
  void DensityInto(NDArray<const T, 1> bra, CISTPOperator& ket_operator,
                   NDArray<const T, 1> ket, NDArray<DensityScalar, rank> output,
                   std::size_t first_bra, std::size_t first_ket, int root,
                   bool share_panel) {
    constexpr std::size_t degree = rank / 2;
    const bool same = this == &ket_operator;
    const auto& left_bins = bins_[degree - 1];
    const auto& right_bins = ket_operator.bins_[degree - 1];
    const auto page_width =
        std::min(options_.spectators, ket_operator.options_.spectators);
    constexpr std::size_t kDensityPages = 8;
    constexpr auto kDensityPanelElements = (16UZ << 20) / sizeof(DensityScalar);
    auto grouped_width =
        page_width <= BlasCapabilities::kIntegerLimit / kDensityPages
            ? page_width * kDensityPages
            : page_width;
    auto packet_width = page_width;
    const bool owns_output = !context_ || context_->Rank() == root;
    // Orbital densities need the complete, unweighted spectator space.
    const auto folded = [&](const CISTPOperator& op) {
      if constexpr (kCoupled) {
        return op.coupled_space_->FoldSpectators(degree);
      }
      if constexpr (kAbelianReal) {
        return op.RealFolding(degree);
      }
      return false;
    };
    const bool left_folded = folded(*this);
    const bool right_folded = same ? left_folded : folded(ket_operator);
    const auto rebuild = [&](const CISTPOperator& op, bool is_folded) {
      return is_folded ||
             (op.cached_link_bytes_ && page_width != op.options_.spectators);
    };
    const bool rebuild_left = rebuild(*this, left_folded);
    bool rebuild_right = rebuild(ket_operator, right_folded);
    const CISTPOperator* spectator_order = nullptr;
    struct Block {
      std::size_t left, right, spectators;
    };
    std::array<Block, kBins> blocks{};
    std::size_t block_count = 0;
    Buffer<DensityScalar> panels;
    Buffer<std::size_t> heads;
    Buffer<Link> links;
    std::size_t panel_size = 0, grouped_panel_size = 0;
    const auto can_group = [&] { return grouped_panel_size > panel_size; };
    Phase([&] {
      if (!same) {
        CheckDensityFrame(ket_operator);
      }
      ArrayRequire(!context_ || (0 <= root && root < context_->Size()),
                   ArrayErrorCode::kLayout);
      const auto rows = [](const CISTPOperator& op) {
        return op.geometry_ ? op.geometry_->LocalRows() : op.Dimension();
      };
      ArrayRequire(
          bra.Size() == rows(*this) && ket.Size() == rows(ket_operator),
          ArrayErrorCode::kShape);
      if (owns_output) {
        ArrayRequire(std::ranges::all_of(output.shape(),
                                         [&](auto n) { return n == modes_; }),
                     ArrayErrorCode::kShape);
        CheckOutput(output, bra, ket);
        if (!same) {
          ket_operator.CheckOutput(output);
        }
      } else {
        ArrayRequire(!output.Size(), ArrayErrorCode::kShape);
      }
      if (degree > h_.electrons || !Dimension() || !ket_operator.Dimension()) {
        return;
      }
      if constexpr (!kGrouped) {
        if (!same && !spaces_[0]->SamePartition(*ket_operator.spaces_[0])) {
          spectator_order = this;
          rebuild_right = true;
        }
      }
      const auto raw_spectators = [&](const CISTPOperator& op, std::size_t g,
                                      const ChannelBin& bin, bool is_folded) {
        return is_folded ? op.SectorDimension(degree, bin.middle_irrep,
                                              g / Group::kIrrepCount)
                         : bin.spectators;
      };
      const auto removals =
          CIDeterminantSpace::Dimension(modes_ - h_.electrons + degree, degree);
      std::size_t head_count = 0, link_count = 0;
      const auto reserve_links = [&](std::size_t channels, std::size_t width) {
        head_count = std::max(head_count, channels);
        link_count = std::max(
            link_count,
            LinkCapacity(ArrayMultiply(width, std::min(channels, removals))));
      };
      for (std::size_t right = 0; right < right_bins.size(); ++right) {
        const auto& r = right_bins[right];
        if (!r.channels) {
          continue;
        }
        std::size_t left = right;
        if (!same) {
          auto removed_alpha = alpha_electrons_ + right / Group::kIrrepCount;
          if (removed_alpha < ket_operator.alpha_electrons_) {
            continue;
          }
          removed_alpha -= ket_operator.alpha_electrons_;
          if (removed_alpha > degree) {
            continue;
          }
          left = removed_alpha * Group::kIrrepCount +
                 Abelian::Product(active_irrep_, Group::Dual(r.middle_irrep));
        }
        const auto& l = left_bins[left];
        if (!l.channels) {
          continue;
        }
        const auto count = raw_spectators(ket_operator, right, r, right_folded);
        if (!same) {
          ArrayRequire(count == raw_spectators(*this, left, l, left_folded),
                       ArrayErrorCode::kLayout);
        }
        if (!count) {
          continue;
        }
        blocks[block_count++] = {left, right, count};
        const auto width = std::min(count, page_width);
        ArrayRequire(width <= BlasCapabilities::kIntegerLimit,
                     ArrayErrorCode::kOverflow);
        const auto channels =
            share_panel ? l.channels : ArraySizeAdd(l.channels, r.channels);
        panel_size = std::max(panel_size, ArrayMultiply(width, channels));
        const auto limit = kDensityPanelElements / channels;
        if (count > limit) {
          grouped_width =
              std::min(grouped_width,
                       std::max(page_width, limit / page_width * page_width));
        }
        if (rebuild_left) {
          reserve_links(l.channels, width);
        }
        if (!same && rebuild_right) {
          reserve_links(r.channels, width);
        }
      }
      const auto allocator = budget_.GetAllocator();
      if (grouped_width > page_width) {
        for (const auto& entry : std::span(blocks).first(block_count)) {
          const auto left = left_bins[entry.left].channels;
          const auto channels =
              share_panel
                  ? left
                  : ArraySizeAdd(left, right_bins[entry.right].channels);
          grouped_panel_size =
              std::max(grouped_panel_size,
                       std::min(entry.spectators, grouped_width) * channels);
        }
      }
      if (!can_group()) {
        panels = AllocateSolverBuffer<DensityScalar>(allocator, panel_size);
      }
      heads = AllocateSolverBuffer<std::size_t>(allocator, head_count);
      links = AllocateSolverBuffer<Link>(allocator, link_count);
    });
    if (can_group()) {
      const auto allocator = budget_.GetAllocator();
      const auto try_group = [&] {
        auto panel = Buffer<DensityScalar>::CreateForOverwrite(
            allocator, grouped_panel_size);
        if (!panel) {
          return false;
        }
        panels = std::move(panel).Value();
        return true;
      };
      // Every owner must reduce the same logical spectator packet.
      if (context_ && context_->Size() > 1 ? context_->AgreePrepared(try_group)
                                           : try_group()) {
        packet_width = grouped_width;
      } else {
        panels = {};
        Phase([&] {
          panels = AllocateSolverBuffer<DensityScalar>(allocator, panel_size);
        });
      }
    }
    if (owns_output) {
      FillInto(output, DensityScalar{});
    }
    const auto left_vector = ColumnBlock(bra.Conjugate());
    const auto right_vector = ColumnBlock(ket);
    if (!block_count) {
      return;
    }
    struct Page {
      std::size_t block;
      NDArray<const DensityScalar, 2> left, right;
    };
    std::optional<Page> pending;
    std::size_t block = 0, first = 0;
    const auto produce = [&]() -> std::optional<std::span<DensityScalar>> {
      if (pending && owns_output) {
        const auto& previous = blocks[pending->block];
        AccumulateDensity(left_bins[previous.left], pending->left, ket_operator,
                          right_bins[previous.right], pending->right, output,
                          share_panel);
      }
      if (block == block_count) {
        if (owns_output) {
          for (const auto& entry : std::span(blocks).first(block_count)) {
            CompleteDensity(left_bins[entry.left], ket_operator,
                            right_bins[entry.right], output, share_panel);
          }
        }
        return std::nullopt;
      }
      const auto [left_bin, right_bin, spectators] = blocks[block];
      const auto& l = left_bins[left_bin];
      const auto& r = right_bins[right_bin];
      const auto count = std::min(packet_width, spectators - first);
      const auto size_l = count * l.channels;
      const auto packet =
          panels.Span().first(size_l + (share_panel ? 0 : count * r.channels));
      const auto left =
          ArrayColumnMatrix(packet.first(size_l), l.channels, count);
      const auto right = share_panel ? left
                                     : ArrayColumnMatrix(packet.subspan(size_l),
                                                         r.channels, count);
      for (auto offset = 0UZ; offset < count; offset += page_width) {
        const auto page_first = first + offset;
        const auto page_count = std::min(page_width, count - offset);
        const auto slice = [&](auto panel) {
          return page_count == count
                     ? panel
                     : panel.SliceAxis(
                           1, NDArraySlice::Range(offset, offset + page_count));
        };
        const auto page = [&](CISTPOperator& op, std::size_t bin,
                              std::size_t begin, std::size_t rows,
                              bool regenerate,
                              const CISTPOperator* order = nullptr) {
          if (!regenerate) {
            return op.GetLinks(degree, bin, page_first, page_count, begin,
                               rows);
          }
          const auto page_heads =
              heads.Span().first(op.bins_[degree - 1][bin].channels);
          op.BuildLinks(degree, bin, page_first, page_count, begin, rows,
                        page_heads, links.Span(), false, order);
          return LinkPage{page_heads, links.Span()};
        };
        const auto left_page =
            page(*this, left_bin, first_bra, bra.Size(), rebuild_left);
        if (!share_panel) {
          Pack(left_page, left_vector, 0, 1, first_bra, slice(left), true);
        }
        const auto right_page =
            same ? left_page
                 : page(ket_operator, right_bin, first_ket, ket.Size(),
                        rebuild_right, spectator_order);
        ket_operator.Pack(right_page, right_vector, 0, 1, first_ket,
                          slice(right));
      }
      pending.emplace(block,
                      share_panel ? left.AsConst().Conjugate() : left.AsConst(),
                      right.AsConst());
      first += count;
      if (first == spectators) {
        ++block;
        first = 0;
      }
      return packet;
    };
    if (context_ && context_->Size() > 1) {
      // Small panels use the existing communicator without splitting it.
      if (panels.Bytes() >= 64UZ * 1024) {
        context_->ReduceNodeGroupedPreparedPanels<DensityScalar>(root, produce);
      } else {
        context_->ReducePreparedPanels<DensityScalar>(root, produce);
      }
    } else {
      while (produce()) {
      }
    }
  }

  template <std::size_t rank>
  void AccumulateDensity(const ChannelBin& bra_bin,
                         NDArray<const DensityScalar, 2> left,
                         const CISTPOperator& ket_operator,
                         const ChannelBin& ket_bin,
                         NDArray<const DensityScalar, 2> right,
                         NDArray<DensityScalar, rank> output, bool hermitian) {
    constexpr std::size_t degree = rank / 2;
    const auto row_cap =
        std::min(options_.pair_rows, matrix_.Size() / bra_bin.channels);
    for (std::size_t first = 0; first < ket_bin.channels;) {
      const auto rows = std::min(row_cap, ket_bin.channels - first);
      const auto columns = hermitian ? first + rows : bra_bin.channels;
      const NDArray<const DensityScalar, 2> tile(
          right.Storage(), {rows, right.shape()[1]},
          {right.strides()[0], right.strides()[1]}, right.Origin() + first);
      const auto gram = ArrayColumnMatrix(matrix_.Span(), rows, columns);
      MatmulInto(left.SliceAxis(0, NDArraySlice::Range(0, columns)),
                 tile.TransposeView({1, 0}), gram.TransposeView({1, 0}));
      for (std::size_t j = 0; j < columns; ++j) {
        const auto bra = Channel(degree, bra_bin, j);
        for (auto i = hermitian && j > first ? j - first : 0; i < rows; ++i) {
          const auto ket = ket_operator.Channel(degree, ket_bin, first + i);
          const auto value = gram.At({i, j});
          if constexpr (degree == 1) {
            output.At({ket, bra}) += value;
          } else {
            const auto [p, q] = pairs_.Data()[ket];
            const auto [r, s] = pairs_.Data()[bra];
            output.At({p, q, r, s}) += value;
          }
        }
      }
      first += rows;
    }
  }

  template <std::size_t rank>
  void CompleteDensity(const ChannelBin& bra_bin,
                       const CISTPOperator& ket_operator,
                       const ChannelBin& ket_bin,
                       NDArray<DensityScalar, rank> output, bool hermitian) {
    constexpr std::size_t degree = rank / 2;
    if constexpr (degree == 1) {
      if (!hermitian) {
        return;
      }
    }
    for (std::size_t j = 0; j < bra_bin.channels; ++j) {
      const auto bra = Channel(degree, bra_bin, j);
      for (auto i = hermitian ? j : 0; i < ket_bin.channels; ++i) {
        const auto ket = ket_operator.Channel(degree, ket_bin, i);
        if constexpr (degree == 1) {
          if (i != j) {
            output.At({bra, ket}) = ArrayConjugate(output.At({ket, bra}));
          }
        } else {
          const auto [p, q] = pairs_.Data()[ket];
          const auto [r, s] = pairs_.Data()[bra];
          const auto value = output.At({p, q, r, s});
          const auto permute = [&](auto a, auto b, auto c, auto d, auto v) {
            output.At({b, a, c, d}) = -v;
            output.At({a, b, d, c}) = -v;
            output.At({b, a, d, c}) = v;
          };
          permute(p, q, r, s, value);
          if (hermitian && i != j) {
            const auto reflected = ArrayConjugate(value);
            output.At({r, s, p, q}) = reflected;
            permute(r, s, p, q, reflected);
          }
        }
      }
    }
  }

  static void CheckSparseBlock(CISparseBlockView<T> input, std::size_t rows) {
    const auto offsets = input.column_offsets;
    ArrayRequire(!offsets.empty() && offsets.front() == 0 &&
                     offsets.back() == input.rows.size() &&
                     input.values.size() == input.rows.size() &&
                     std::ranges::is_sorted(offsets),
                 ArrayErrorCode::kShape);
    for (std::size_t j = 1; j < offsets.size(); ++j) {
      const auto begin = offsets[j - 1], end = offsets[j];
      for (auto i = begin; i < end; ++i) {
        ArrayRequire(input.rows[i] < rows, ArrayErrorCode::kBounds);
        ArrayRequire((i == begin || input.rows[i - 1] < input.rows[i]) &&
                         input.values[i] != T{},
                     ArrayErrorCode::kLayout);
      }
    }
  }

  void ApplySparseOwnerBlock(CISparseBlockView<T> input, NDArray<T, 2> output,
                             std::size_t rows, std::size_t first_row,
                             std::span<SparseEntry> scratch) {
    std::array<std::span<SparseEntry>, 2> entries{};
    const auto key = [](const SparseEntry& entry) {
      return std::array{entry.group, entry.spectator};
    };
    Phase([&] {
      CheckSparseBlock(input, rows);
      ArrayRequire(output.shape()[0] == rows &&
                       output.shape()[1] == input.column_offsets.size() - 1,
                   ArrayErrorCode::kShape);
      const auto bytes = std::as_writable_bytes(scratch);
      const NDArray<std::byte, 1> workspace(bytes, {bytes.size()});
      CheckOutput(output);
      CheckOutput(workspace, output);
      ArrayCheckScratch(input.column_offsets, output, workspace);
      ArrayCheckScratch(input.rows, output, workspace);
      ArrayCheckScratch(input.values, output, workspace);
      if (Action() == CIAction::kBinSim) {
        return;
      }
      if constexpr (kCSF) {
        if (graph_) {
          return;
        }
      }
      std::size_t used = 0;
      for (std::size_t degree = FirstSigmaDegree();
           degree <= std::min(h_.electrons, 2UZ); ++degree) {
        const auto start = used;
        for (std::size_t j = 0; j < output.shape()[1]; ++j) {
          for (auto i = input.column_offsets[j];
               i < input.column_offsets[j + 1]; ++i) {
            VisitRowRemovals(
                degree, first_row + input.rows[i],
                [&](auto group, auto channel, auto middle, auto weight) {
                  ArrayRequire(used < scratch.size(),
                               ArrayErrorCode::kWorkspace);
                  const auto coefficient = [&] {
                    if constexpr (kAbelianReal) {
                      return DecodeRealWeight(weight);
                    } else {
                      return DensityScalar(weight);
                    }
                  }();
                  scratch[used++] = {
                      group, middle, channel, j,
                      std::bit_cast<decltype(SparseEntry::value)>(
                          coefficient * input.values[i])};
                });
          }
        }
        auto& page = entries[degree - 1];
        page = scratch.subspan(start, used - start);
        std::ranges::sort(page, {}, key);
      }
    });
    const auto lookup = [&](std::size_t row, std::size_t root) {
      const auto begin = input.column_offsets[root];
      const auto entries =
          input.rows.subspan(begin, input.column_offsets[root + 1] - begin);
      const auto it = std::ranges::lower_bound(entries, row);
      return it != entries.end() && *it == row
                 ? input.values[begin + (it - entries.begin())]
                 : T{};
    };
    if constexpr (!kCSF) {
      if (binsim_) {
        binsim_->Apply(lookup, output, context_);
        return;
      }
    }
    FillInto(output, T{});
    for (std::size_t j = 0; j < output.shape()[1]; ++j) {
      for (auto i = input.column_offsets[j]; i < input.column_offsets[j + 1];
           ++i) {
        output.At({input.rows[i], j}) = T(h_.core_energy) * input.values[i];
      }
    }
    if constexpr (kCSF) {
      if (graph_) {
        if (graph_->PreferSparse(input.rows.size(), context_)) {
          graph_->AddSparseInto(output, input.column_offsets, input.rows,
                                input.values, context_);
          return;
        }
        graph_->AddInto(output, lookup, context_, budget_);
        return;
      }
    }
    const auto pack = [&](LinkPage, const auto& panel) {
      const auto page = entries[panel.degree - 1];
      const auto first = std::ranges::lower_bound(
          page, std::array{panel.group, panel.first}, {}, key);
      const auto end = panel.first + panel.count;
      FillInto(panel.packed, DensityScalar{});
      bool occupied = false;
      for (auto it = first;
           it != page.end() && it->group == panel.group && it->spectator < end;
           ++it) {
        if (it->column >= panel.root && it->column - panel.root < panel.roots) {
          const auto lane = (it->spectator - panel.first) * panel.roots +
                            it->column - panel.root;
          panel.packed.At({it->channel, lane}) +=
              std::bit_cast<DensityScalar>(it->value);
          occupied = true;
        }
      }
      return occupied;
    };
    ApplySparsePanels(output, first_row, entries, pack);
  }

  struct PanelWindow {
    std::size_t degree = 1, group = 0, first = 0;
    std::span<const double> reached;
  };

  template <class PackPanel>
  void ApplySparsePanels(NDArray<T, 2> output, std::size_t first_row,
                         const std::array<std::span<SparseEntry>, 2>& entries,
                         const PackPanel& pack) {
    if (!output.shape()[1] || !Dimension()) {
      return;
    }
    std::array<std::array<std::size_t, kBins + 1>, 2> offsets;
    const auto width = options_.spectators;
    auto total = 0UZ;
    for (auto d = 0UZ; d < offsets.size(); ++d) {
      offsets[d][0] = total;
      for (auto g = 0UZ; g < kBins; ++g) {
        const auto rows =
            d + 1 < FirstSigmaDegree() ? 0 : bins_[d][g].spectators;
        total = ArraySizeAdd(total, rows / width + (rows % width != 0));
        offsets[d][g + 1] = total;
      }
    }
    // Dense coverage is likely when a rank has more records than pages.
    const auto sparse = [&] {
      return entries[0].size() + entries[1].size() <= total;
    };
    if (total < 16 ||
        !(context_ && context_->Size() > 1 ? context_->AgreePrepared(sparse)
                                           : sparse())) {
      ApplyPanels<true>(output, first_row, true, pack);
      return;
    }
    // Agree once per bounded range. The numeric panel protocol still checks
    // exact zeros after signed contributions have been combined.
    std::array<double, 512> flags;
    std::array<std::size_t, 2> cursor{};
    for (auto base = 0UZ; base < total;) {
      auto reached =
          std::span(flags).first(std::min(flags.size(), total - base));
      const auto end = base + reached.size();
      const auto mark = [&] {
        std::ranges::fill(reached, 0.);
        for (auto d = 0UZ; d < entries.size(); ++d) {
          for (auto& i = cursor[d]; i < entries[d].size(); ++i) {
            const auto& entry = entries[d][i];
            const auto page = offsets[d][entry.group] + entry.spectator / width;
            if (page >= end) {
              break;
            }
            reached[page - base] = 1.;
          }
        }
      };
      if (context_ && context_->Size() > 1) {
        context_->Sum(reached, mark);
      } else {
        mark();
      }
      if (std::ranges::any_of(reached, [](double x) { return x != 0.; })) {
        const auto d = std::size_t(base >= offsets[0].back());
        const auto& bins = offsets[d];
        const auto g = std::size_t(std::ranges::upper_bound(bins, base) -
                                   bins.begin() - 1);
        ApplyPanels<true>(output, first_row, true, pack, false,
                          {d + 1, g, (base - bins[g]) * width, reached});
      }
      base = end;
    }
  }

  // Independent spectator pages share the lifted two-body coefficients.
  // Private CI images and panels share the remaining link-cache allowance.
  void PrepareLocalPages()
    requires(kComplexRowPackets && !kSymmetric)
  {
    if (!context_ || context_->Size() != 1) {
      return;
    }
    const auto lanes =
        as<std::size_t>(ThreadingFor(context_->Policy()).outer_threads);
    const auto& bin = bins_[1][0];
    if (lanes < 2 || bin.spectators / options_.spectators < lanes) {
      return;
    }
    const auto used = ArraySizeAdd(cached_link_bytes_, CoefficientCacheBytes());
    const auto available =
        std::min(budget_.AvailableBytes(),
                 options_.cached_link_bytes -
                     std::min(used, options_.cached_link_bytes)) /
        sizeof(T) / lanes;
    const auto per_root = ArraySizeAdd(
        Dimension(),
        ArrayProduct(std::array{2UZ, bin.channels, options_.spectators}));
    const auto roots = std::min(options_.roots, available / per_root);
    if (!roots) {
      return;
    }
    auto buffer = Buffer<T>::CreateForOverwrite(budget_.GetAllocator(),
                                                lanes * roots * per_root);
    if (buffer) {
      local_pages_ = std::move(buffer).Value();
    }
  }

  // The cached links are immutable. Workers accumulate a private sigma
  // vector per root, then reduce disjoint row ranges in fixed lane order.
  void ApplyLocalPages(NDArray<const T, 2> x, NDArray<T, 2> y)
    requires(kComplexRowPackets && !kSymmetric)
  {
    const auto& bin = bins_[1][0];
    const auto lanes =
        as<std::size_t>(ThreadingFor(context_->Policy()).outer_threads);
    const auto width = bin.channels, size = options_.spectators,
               rows = Dimension();
    const auto stride = local_pages_.Size() / lanes;
    const auto capacity = stride / (rows + 2 * width * size);
    const auto tile = ArrayColumnMatrix(std::as_const(coefficient_blocks_)
                                            .Span()
                                            .subspan(*bin.coefficient_offset),
                                        width, width);
    const auto partial = [&](auto lane, auto roots) {
      return NDArray<T, 2>(
          local_pages_.Span().subspan(stride * lane, rows * roots),
          {rows, roots});
    };
    for (auto root = 0UZ; root < x.shape()[1]; root += capacity) {
      const auto roots = std::min(capacity, x.shape()[1] - root);
      context_->ForEach(lanes, [&](auto lane, WorkerContext) {
        const auto tmp = partial(lane, roots);
        FillInto(tmp, T{});
        const auto buf = local_pages_.Span().subspan(
            stride * lane + rows * roots, 2 * size * width * roots);
        for (auto first = lane * size; first < bin.spectators;
             first += size * lanes) {
          const auto count = std::min(size, bin.spectators - first);
          const auto links = GetLinks(2, 0, first, count, 0, rows);
          const auto input = ArrayColumnMatrix(buf.first(count * width * roots),
                                               width, count * roots);
          const auto result = ArrayColumnMatrix(buf.last(count * width * roots),
                                                width, count * roots);
          Pack(links, x, root, roots, 0, input);
          MatmulInto(input.TransposeView({1, 0}).AsConst(),
                     tile.TransposeView({1, 0}), result.TransposeView({1, 0}));
          for (auto r = 0UZ; r < width; ++r) {
            Visit(links, r, [&](const auto& link) {
              for (auto j = 0UZ; j < roots; ++j) {
                tmp.At({link.row, j}) +=
                    as<double>(link.weight) *
                    result.At({r, link.spectator * roots + j});
              }
            });
          }
        }
      });
      context_->ForEach(lanes, [&](auto lane, WorkerContext) {
        const auto start = rows * lane / lanes, end = rows * (lane + 1) / lanes;
        for (auto k = 0UZ; k < lanes; ++k) {
          const auto tmp = partial(k, roots);
          for (auto i = start; i < end; ++i) {
            for (auto j = 0UZ; j < roots; ++j) {
              y.At({i, root + j}) += tmp.At({i, j});
            }
          }
        }
      });
    }
  }

  void ApplyOwnerBlock(NDArray<const T, 2> x, NDArray<T, 2> y,
                       std::size_t first_row) {
    if constexpr (!kCSF) {
      if (binsim_) {
        binsim_->ApplyBlock(x, y, context_);
        return;
      }
    }
    if constexpr (kCSF) {
      if (graph_) {
        Phase([&] { CopyInto(x, y, T(h_.core_energy), T{}); });
        const auto [row_stride, root_stride] =
            std::array{x.strides()[0], x.strides()[1]};
        graph_->AddInto(
            y,
            [&](std::size_t row, std::size_t root) {
              return x.Read(as<std::ptrdiff_t>(row) * row_stride +
                            as<std::ptrdiff_t>(root) * root_stride);
            },
            context_, budget_);
        return;
      }
    }
    const bool distributed = context_ && context_->Size() > 1;
    bool local_sparse = false;
    const auto prepare = [&] {
      CopyInto(x, y, T(h_.core_energy), T{});
      if (distributed) {
        // Avoid scanning each panel from an already dense trial block.
        constexpr std::size_t kSparseTrialEntries = 64;
        std::size_t entries = 0;
        for (std::size_t j = 0;
             j < x.shape()[1] && entries <= kSparseTrialEntries; ++j) {
          for (std::size_t i = 0;
               i < x.shape()[0] && entries <= kSparseTrialEntries; ++i) {
            entries += x.At({i, j}) != T{};
          }
        }
        local_sparse = entries <= kSparseTrialEntries;
      }
    };
    bool prepared_dense = false;
    if (distributed) {
      prepared_dense = !context_->AgreePrepared([&] {
        prepare();
        return local_sparse;
      });
    } else {
      Phase(prepare);
    }
    if constexpr (kRowPackets) {
      if (prepared_dense && row_packets_.packets.Size() && Dimension() &&
          y.shape()[1]) {
        if constexpr (kCoupled) {
          if (coupled_space_->IsPairSector()) {
            ApplyRowPackets<true>(x, y, first_row);
            return;
          }
        }
        ApplyRowPackets(x, y, first_row);
        return;
      }
    }
    if constexpr (kComplexRowPackets && !kSymmetric) {
      if (local_pages_.Size()) {
        ApplyLocalPages(x, y);
        return;
      }
    }
    ApplyPanels<false>(
        y, first_row, local_sparse,
        [&](LinkPage page, const auto& panel) {
          Pack(page, x, panel.root, panel.roots, first_row, panel.packed);
          return true;
        },
        prepared_dense);
  }

  template <bool kSparseInput, class PackPanel>
  void ApplyPanels(NDArray<T, 2> y, std::size_t first_row, bool local_sparse,
                   PackPanel&& pack_panel, bool prepared_dense = false,
                   PanelWindow window = {}) {
    if (!y.shape()[1] || !Dimension()) {
      return;
    }
    struct Panel {
      NDArray<DensityScalar, 2> packed;
      std::size_t degree, group, first, count, root, roots;
    };
    auto degree = std::max(window.degree, FirstSigmaDegree());
    auto group = window.group, first = window.first;
    auto root = 0UZ, page_index = 0UZ;
    const auto root_width = std::min(options_.roots, y.shape()[1]);
    const auto next = [&](std::span<DensityScalar> buffer,
                          bool first_root_tile =
                              false) -> std::optional<Panel> {
      while (degree <= std::min(h_.electrons, 2UZ)) {
        const auto& bin = bins_[degree - 1][group];
        if (first == bin.spectators) {
          first = 0;
          if (++group == kBins) {
            group = 0;
            ++degree;
          }
          continue;
        }
        auto page_width = options_.spectators;
        if constexpr (kCoupled && !kSparseInput) {
          if (prepared_dense && paged_panel_mask_.Size()) {
            // All root tiles must reuse the links and mask of the same page.
            page_width = std::min(bin.paged_rows,
                                  (sparse_offsets_.Size() - 1) / root_width);
          }
        }
        const auto count = std::min(page_width, bin.spectators - first);
        if constexpr (kSparseInput) {
          if (!window.reached.empty()) {
            if (page_index == window.reached.size()) {
              return std::nullopt;
            }
            if (window.reached[page_index] == 0.) {
              ++page_index;
              first += count;
              continue;
            }
          }
        }
        const auto roots = std::min(options_.roots, y.shape()[1] - root);
        const Panel panel{
            ArrayColumnMatrix(buffer, bin.channels, count * roots),
            degree,
            group,
            first,
            count,
            root,
            roots};
        root += roots;
        if (first_root_tile || root == y.shape()[1]) {
          root = 0;
          first += count;
          if constexpr (kSparseInput) {
            ++page_index;
          }
        }
        return panel;
      }
      return std::nullopt;
    };
    const auto panel_links = [&](const Panel& panel) {
      if constexpr (kCoupled && !kSparseInput) {
        if (prepared_dense && paged_panel_mask_.Size()) {
          return GetLinks<true>(panel.degree, panel.group, panel.first,
                                panel.count, first_row, y.shape()[0]);
        }
      }
      return GetLinks(panel.degree, panel.group, panel.first, panel.count,
                      first_row, y.shape()[0]);
    };
    LinkPage links;
    std::optional<std::array<std::size_t, 3>> linked_page;
    const auto finish = [&](const Panel& panel) {
      if (!y.shape()[0]) {
        return;
      }
      const auto packed = panel.packed.AsConst();
      const bool sparse = PrepareSparsePanel(packed);
      if (sparse && !sparse_offsets_.Data()[packed.shape()[1]]) {
        return;
      }
      if constexpr (kSparseInput) {
        const auto key = std::array{panel.degree, panel.group, panel.first};
        if (linked_page != key) {
          links = panel_links(panel);
          linked_page = key;
        }
      }
      const auto& bin = bins_[panel.degree - 1][panel.group];
      if (sparse && !UsesReadyRows(panel.degree)) {
        ContractAndScatter<true>(links, panel.degree, bin, packed, y,
                                 panel.root, panel.roots, first_row);
      } else {
        ContractAndScatter<false>(links, panel.degree, bin, packed, y,
                                  panel.root, panel.roots, first_row);
      }
    };
    std::optional<Panel> pending;
    const auto finish_pending = [&] {
      if (pending) {
        finish(*pending);
        pending.reset();
      }
    };
    const auto prepare = [&](const Panel& panel) {
      finish_pending();
      if constexpr (!kSparseInput) {
        if (panel.root == 0) {
          links = panel_links(panel);
        }
      }
      return pack_panel(links, panel);
    };
    if constexpr (!kSparseInput) {
      if (prepared_dense) {
        const auto support = [&](const Panel& panel) {
          const auto& bin = bins_[panel.degree - 1][panel.group];
          const auto words = CIPanelMaskWords(bin.channels);
          if constexpr (kCoupled) {
            if (paged_panel_mask_.Size()) {
              return paged_panel_mask_.Span().first(panel.count * words);
            }
          }
          return panel_masks_.Span().subspan(
              bin.mask_offset + panel.first * words, panel.count * words);
        };
        if (panel_owners_.Size()) {
          const auto staging = owner_staging_.Span();
          const auto roots = y.shape()[1];
          const auto root_tiles =
              roots / options_.roots + (roots % options_.roots != 0);
          const bool packets = owner_packet_schedule_.Size() != 0;
          const auto pages_per_packet = packets ? owner_packet_pages_ : 1;
          struct OwnedPage {
            Panel panel;
            LinkPage links;
          };
          std::array<OwnedPage, kMaxOwnerPacketPages> owned{};
          std::size_t ready = 0, root_begin = 0, root_count = 0;
          context_->SumNodeOwnedPreparedPanels<DensityScalar>(
              packets ? owner_packet_schedule_.Span() : owner_schedule_.Span(),
              root_tiles,
              [&]() -> std::optional<NodePreparedPanel<DensityScalar>> {
                if (y.shape()[0]) {
                  auto shared = 0UZ, node = staging.size();
                  for (const auto& page : std::span(owned).first(ready)) {
                    FillInto(page.panel.packed, DensityScalar{});
                    VisitOwnedPanel(
                        page.panel, support(page.panel),
                        [&](PanelOwnership owner, DensityScalar& value) {
                          value = owner == PanelOwnership::kShared
                                      ? staging[shared++]
                                      : staging[--node];
                        });
                    links = page.links;
                    finish(page.panel);
                  }
                }
                root_begin += root_count;
                if (!ready || root_begin == roots) {
                  root_begin = 0;
                  ready = 0;
                  // All root tiles in a packet reuse these same page links.
                  while (ready < pages_per_packet) {
                    const auto panel = next(gather_.Span(), true);
                    if (!panel) {
                      break;
                    }
                    owned[ready++] = {*panel, panel_links(*panel)};
                  }
                  if (!ready) {
                    return std::nullopt;
                  }
                }
                root_count = std::min(options_.roots, roots - root_begin);
                auto shared = 0UZ, node = staging.size();
                for (auto& page : std::span(owned).first(ready)) {
                  auto& panel = page.panel;
                  panel.root = root_begin;
                  if (panel.roots != root_count) {
                    // The last tile can be narrower than the prepared tile.
                    panel.packed = ArrayColumnMatrix(gather_.Span(),
                                                     panel.packed.shape()[0],
                                                     panel.count * root_count);
                    panel.roots = root_count;
                  }
                  pack_panel(page.links, panel);
                  // Pack from opposite ends to keep both spans contiguous.
                  VisitOwnedPanel(
                      panel, support(panel),
                      [&](PanelOwnership owner, DensityScalar value) {
                        if (owner == PanelOwnership::kShared) {
                          staging[shared++] = value;
                        } else {
                          staging[--node] = value;
                        }
                      });
                }
                return NodePreparedPanel<DensityScalar>{staging.first(shared),
                                                        staging.subspan(node)};
              });
          return;
        }
        auto used = 0UZ;
        const auto run = [&]<bool compact>() {
          const auto produce =
              [&]() -> std::optional<std::span<DensityScalar>> {
            if constexpr (compact) {
              if (pending && y.shape()[0]) {
                const auto& packed = pending->packed;
                ExpandCIMaskedPanel(std::span(packed.data(), packed.Size()),
                                    support(*pending), packed.shape()[0],
                                    pending->roots, used);
              }
            }
            const auto panel = next(gather_.Span());
            if (!panel) {
              finish_pending();
              return std::nullopt;
            }
            prepare(*panel);
            pending = panel;
            const std::span data(panel->packed.data(), panel->packed.Size());
            if constexpr (compact) {
              used = PackCIMaskedPanel(data, support(*panel),
                                       panel->packed.shape()[0], panel->roots);
              return data.first(used);
            } else {
              return data;
            }
          };
          if constexpr (kCoupled && compact) {
            if (paged_panel_mask_.Size() && context_->MaxNodeSize() > 1 &&
                Dimension() >= gather_.Size()) {
              context_->SumNodeGroupedPreparedPanels<DensityScalar>(produce);
              return;
            }
          }
          context_->SumPreparedPanels<DensityScalar>(produce);
        };
        if (panel_masks_.Size() || (kCoupled && paged_panel_mask_.Size())) {
          run.template operator()<true>();
        } else {
          run.template operator()<false>();
        }
        return;
      }
    }
    if (context_ && context_->Size() > 1) {
      context_->SumExactZeroPreparedPanels<DensityScalar>(
          matrix_.Span(), local_sparse,
          [&](bool active) -> std::optional<std::span<DensityScalar>> {
            if (!active) {
              pending.reset();
            }
            const auto panel = next(gather_.Span());
            if (!panel) {
              finish_pending();
              return std::nullopt;
            }
            prepare(*panel);
            pending = panel;
            return std::span(panel->packed.data(), panel->packed.Size());
          });
      return;
    }
    while (auto panel = next(gather_.Span())) {
      if (prepare(*panel)) {
        finish(*panel);
      }
    }
  }

  template <bool masked = false>
  LinkPage GetLinks(std::size_t degree, std::size_t group, std::size_t first,
                    std::size_t count, std::size_t first_row,
                    std::size_t rows) {
    const auto& bin = bins_[degree - 1][group];
    if constexpr (!masked) {
      if (cached_link_bytes_) {
        const auto& bank = cached_[degree - 1];
        return {
            bank.offsets.Span().subspan(
                bin.first_head + (first / options_.spectators) * bin.channels,
                bin.channels + 1),
            {},
            bank.links.Span(),
            true,
            bank.compact_links.Span()};
      }
    }
    const auto heads = heads_.Span().first(bin.channels);
    BuildLinks<masked>(degree, group, first, count, first_row, rows, heads,
                       links_.Span());
    return {heads, links_.Span()};
  }

  template <bool masked = false>
  void BuildLinks(std::size_t degree, std::size_t group, std::size_t first,
                  std::size_t count, std::size_t first_row, std::size_t rows,
                  std::span<std::size_t> heads, std::span<Link> links,
                  bool fold = true,
                  const CISTPOperator* spectator_order = nullptr) {
    const auto& order = spectator_order ? *spectator_order : *this;
    const auto& bin = bins_[degree - 1][group];
    std::ranges::fill(heads, kNoLink);
    if constexpr (kCSF) {
      csf_panel_.size = 0;
    }
    const auto words = masked ? CIPanelMaskWords(bin.channels) : 0UZ;
    std::span<std::uint64_t> mask;
    if constexpr (masked) {
      mask = paged_panel_mask_.Span().first(count * words);
      std::ranges::fill(mask, std::uint64_t{0});
    } else {
      if (!rows) {
        return;
      }
    }
    auto bits = bits_.Span();
    std::size_t used = 0;
    const auto vacant = [&](auto start) {
      return CIDeterminantSpace::NextMode(bits, modes_, start, false);
    };
    const auto phase = [&](auto mode) {
      return CIDeterminantSpace::Phase(bits, mode);
    };
    const auto flip = [&](auto mode) {
      CIDeterminantSpace::Toggle(bits, mode);
    };
    for (std::size_t i = 0; i < count; ++i) {
      const auto address =
          fold ? PanelSpectatorAddress(bin, degree, group, first + i)
               : first + i;
      const auto irrep = as<std::uint16_t>(group % Group::kIrrepCount);
      order.Unrank(degree, bin.middle_irrep, address, bits,
                   group / Group::kIrrepCount);
      const auto spectator_weight = fold ? SpectatorWeight(degree, bits) : 1;
      const auto real_scale = [&] {
        if constexpr (kAbelianReal) {
          if (fold) {
            return RealSpectatorScale(degree, irrep, bits);
          }
        }
        return 0U;
      }();
      const auto add = [&](std::size_t channel, int sign) {
        const auto [charge, local] = Address(degree, channel);
        if (charge != group) {
          return;
        }
        if constexpr (masked) {
          // All ranks retain the same vacant-mode support before owner
          // filtering.
          mask[i * words + local / 64] |= std::uint64_t{1} << (local % 64);
          if (!rows) {
            return;
          }
        }
        if constexpr (kAbelianReal) {
          const auto row = Rank(0, active_irrep_, bits);
          const auto phase = TimeReverseOccupation(bits, scratch_bits_.Span());
          const auto mate = Rank(0, active_irrep_, scratch_bits_.Span());
          const auto link = [&](std::size_t address, unsigned weight) {
            if (address >= first_row && address - first_row < rows) {
              ArrayRequire(used < links.size(), ArrayErrorCode::kLayout);
              auto& head = heads[local];
              links[used] = {
                  address - first_row, i, head,
                  as<LinkWeight>((weight ^ (sign < 0 ? 2U : 0U)) | real_scale)};
              head = used++;
            }
          };
          if (row == mate) {
            link(row, phase / 2);
          } else if (row < mate) {
            link(row, 4);
            link(mate, 5);
          } else {
            link(mate, 4 + phase);
            link(row, 4 + ((phase + 3) & 3U));
          }
        } else {
          const auto [row,
                      weight] = [&]() -> std::pair<std::size_t, LinkWeight> {
            if constexpr (kCoupled) {
              return coupled_space_->Address(bits, scratch_bits_.Span());
            } else {
              return {Rank(0, active_irrep_, bits), 1};
            }
          }();
          if (kCSF || (weight && row >= first_row && row - first_row < rows)) {
            auto& head = heads[local];
            links[used] = {kCSF ? row : row - first_row, i, head,
                           sign * weight * spectator_weight};
            head = used++;
          }
        }
      };
      for (auto q = vacant(0); q < modes_; q = vacant(q + 1)) {
        const auto sign_q = phase(q);
        flip(q);
        if (degree == 1) {
          add(q, sign_q);
        } else if (q) {
          const auto pair_base = PairBase(q);
          for (auto p = vacant(0); p < q; p = vacant(p + 1)) {
            const auto sign = sign_q * phase(p);
            flip(p);
            add(pair_base + p, sign);
            flip(p);
          }
        }
        flip(q);
      }
    }
    if constexpr (kCSF) {
      PreparePanelDeterminants(used);
    }
  }

  void PreparePanelDeterminants(std::size_t used)
    requires kCSF
  {
    auto order = csf_panel_.order.Span().first(used);
    std::iota(order.begin(), order.end(), 0UZ);
    std::ranges::sort(order, {},
                      [&](std::size_t i) { return links_.Data()[i].row; });
    // Several channels reach the same determinant. Transform it once per
    // panel while retaining the channel traversal of the removal links.
    std::size_t previous = kNoLink;
    for (const auto i : order) {
      auto& row = links_.Data()[i].row;
      if (row != previous) {
        csf_panel_.determinants.Data()[csf_panel_.size++] = row;
        previous = row;
      }
      row = csf_panel_.size - 1;
    }
  }

  template <class F>
  void Visit(LinkPage page, std::size_t channel, F&& use) const {
    if (page.contiguous) {
      if constexpr (kRealTR || kComplexRowPackets || kSpatial) {
        if (!page.compact_links.empty()) {
          if constexpr (kCoupled) {
            if (coupled_space_->IsPairSector()) {
              for (auto i = page.heads[channel]; i < page.heads[channel + 1];
                   ++i) {
                const auto& link = page.compact_links[i];
                use(CachedLink{link.row, link.spectator,
                               kWeightedLinks[link.weight]});
              }
              return;
            }
          }
          for (auto i = page.heads[channel]; i < page.heads[channel + 1]; ++i) {
            use(page.compact_links[i]);
          }
          return;
        }
      }
      for (auto i = page.heads[channel]; i < page.heads[channel + 1]; ++i) {
        use(page.cached_links[i]);
      }
      return;
    }
    for (auto i = page.heads[channel]; i != kNoLink; i = page.links[i].next) {
      use(page.links[i]);
    }
  }
  template <class F>
  void VisitPanelCSFs(std::size_t first, std::size_t rows, F&& use)
    requires kCSF
  {
    auto bits = bits_.Span();
    for (std::size_t i = 0; i < csf_panel_.size; ++i) {
      Unrank(0, active_irrep_, csf_panel_.determinants.Data()[i], bits);
      csf_space_->ForCSFs(bits, [&](std::size_t row, double weight) {
        if (row >= first && row - first < rows) {
          use(i, row - first, weight);
        }
      });
    }
  }

  void Pack(LinkPage page, NDArray<const T, 2> x, std::size_t root,
            std::size_t roots, std::size_t first_row,
            NDArray<DensityScalar, 2> packed, bool conjugate_weights = false) {
    if constexpr (kCSF) {
      const auto transformed =
          ArrayColumnMatrix(csf_panel_.values.Span(), csf_panel_.size, roots);
      FillInto(transformed, T{});
      VisitPanelCSFs(
          first_row, x.shape()[0], [&](auto det, auto row, double weight) {
            for (std::size_t j = 0; j < roots; ++j) {
              transformed.At({det, j}) += weight * x.At({row, root + j});
            }
          });
      x = transformed.AsConst();
      root = 0;
    }
    FillInto(packed, DensityScalar{});
    for (std::size_t channel = 0; channel < packed.shape()[0]; ++channel) {
      Visit(page, channel, [&](const auto& link) {
        if constexpr (kAbelianReal) {
          const bool imaginary = link.weight & 1U;
          const auto weight = RealWeightFactor(
              link.weight ^ (imaginary && conjugate_weights ? 2U : 0U));
          for (std::size_t j = 0; j < roots; ++j) {
            auto& value = packed.At({channel, link.spectator * roots + j});
            const auto term = weight * x.At({link.row, root + j});
            if (imaginary) {
              value.imag(value.imag() + term);
            } else {
              value.real(value.real() + term);
            }
          }
        } else {
          for (std::size_t j = 0; j < roots; ++j) {
            packed.At({channel, link.spectator * roots + j}) =
                as<double>(link.weight) * x.At({link.row, root + j});
          }
        }
      });
    }
  }

  bool PrepareSparsePanel(NDArray<const DensityScalar, 2> packed) {
    const auto channels = packed.shape()[0], columns = packed.shape()[1];
    // One coefficient lookup per retained entry costs as much as a lookup
    // for a full GEMM input channel. Cap the search before it scans dense data.
    const auto limit = std::min(channels, std::max(1UZ, packed.Size() / 8));
    auto* const offsets = sparse_offsets_.Data();
    auto* const support = sparse_channels_.Data();
    const auto* const values = packed.data();
    std::size_t used = 0;
    for (std::size_t j = 0; j < columns; ++j) {
      offsets[j] = used;
      const auto* lane = values + j * channels;
      for (std::size_t r = 0; r < channels; ++r) {
        if (lane[r] != DensityScalar{}) {
          if (used == limit) {
            return false;
          }
          support[used++] = r;
        }
      }
    }
    offsets[columns] = used;
    return true;
  }

  NDArray<const DensityScalar, 2> CoefficientTile(
      std::size_t degree, const ChannelBin& bin,
      std::span<const std::size_t> rows) {
    const auto coeff =
        ArrayColumnMatrix(matrix_.Span(), rows.size(), bin.channels);
    if constexpr (!kSpatial || kCacheCoefficientBlocks) {
      const auto use_block = [&](NDArray<const DensityScalar, 2> block) {
        // A contiguous run of channel rows can keep the original BLAS stride.
        if (rows.back() - rows.front() + 1 == rows.size()) {
          return block.SliceAxis(
              0, NDArraySlice::Range(rows.front(), rows.back() + 1));
        }
        for (std::size_t r = 0; r < bin.channels; ++r) {
          for (std::size_t i = 0; i < rows.size(); ++i) {
            coeff.At({i, r}) = block.At({rows[i], r});
          }
        }
        return coeff.AsConst();
      };
      if constexpr (!kSpatial && std::same_as<IntegralScalar, DensityScalar>) {
        if (degree == 2 && direct_pair_blocks_) {
          const auto group =
              h_.pair_blocks->addresses[Channel(2, bin, 0)].block;
          return use_block(h_.pair_blocks->Block(group));
        }
      }
      if (bin.coefficient_offset) {
        if constexpr (kCoupled) {
          if (bin.coefficient_rows) {
            const auto map = swap_coefficient_rows_.Span().subspan(
                bin.first_channel, bin.channels);
            const auto width = bin.coefficient_rows;
            const auto* const block =
                coefficient_blocks_.Data() + *bin.coefficient_offset;
            for (std::size_t r = 0; r < bin.channels; ++r) {
              const auto* const original = block + r * width;
              const auto* const swapped = block + map[r].partner * width;
              const auto sign = map[r].partner == r ? -1. : 1.;
              auto* const column = coeff.data() + r * rows.size();
              for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto entry = map[rows[i]];
                column[i] = entry.partner < rows[i]
                                ? sign * swapped[entry.stored]
                                : original[entry.stored];
              }
            }
            for (std::size_t i = 0; i < rows.size(); ++i) {
              coeff.At({i, rows[i]}) = block[rows[i] * width + width - 1];
            }
            return coeff.AsConst();
          }
        }
        const auto block =
            ArrayColumnMatrix(std::as_const(coefficient_blocks_)
                                  .Span()
                                  .subspan(*bin.coefficient_offset),
                              bin.channels, bin.channels);
        return use_block(block);
      }
    }
    if constexpr (!kSpatial) {
      if (UsesReadyRows(degree)) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
          const auto dest = Channel(degree, bin, rows[i]);
          const auto row = h_.pair_rows->ReadRow(dest);
          for (std::size_t r = 0; r < bin.channels; ++r) {
            coeff.At({i, r}) = ProjectCoefficient(row[Channel(degree, bin, r)]);
          }
        }
        return coeff.AsConst();
      }
    }
    for (std::size_t r = 0; r < bin.channels; ++r) {
      const auto source = Channel(degree, bin, r);
      for (std::size_t i = 0; i < rows.size(); ++i) {
        coeff.At({i, r}) =
            Coefficient(degree, Channel(degree, bin, rows[i]), source);
      }
    }
    return coeff.AsConst();
  }

  template <bool kSparse, bool kCompacted = false>
  void ContractAndScatter(LinkPage page, std::size_t degree,
                          const ChannelBin& bin,
                          NDArray<const DensityScalar, 2> packed,
                          NDArray<T, 2> y, std::size_t root, std::size_t roots,
                          std::size_t first_row,
                          std::span<const std::size_t> spectator_slots = {}) {
    auto target = y;
    auto target_root = root;
    if constexpr (kCSF) {
      target =
          ArrayColumnMatrix(csf_panel_.values.Span(), csf_panel_.size, roots);
      target_root = 0;
      FillInto(target, T{});
    }
    const auto channels = packed.shape()[0], columns = packed.shape()[1];
    std::size_t next = 0;
    while (next < channels) {
      std::size_t rows = 0;
      while (next < channels && rows < row_channels_.Size()) {
        if (page.HasChannel(next)) {
          row_channels_.Data()[rows++] = next;
        }
        ++next;
      }
      if (!rows) {
        continue;
      }
      const auto result = [&] {
        if constexpr (kCompacted && kComplexRowPackets) {
          return ArrayColumnMatrix(contracted_.Span(), columns, rows)
              .TransposeView({1, 0});
        } else {
          return ArrayColumnMatrix(contracted_.Span(), rows, columns);
        }
      }();
      if constexpr (kSparse) {
        const auto lifted =
            lifted_one_body_
                ? CoefficientTile(degree, bin, row_channels_.Span().first(rows))
                : NDArray<const DensityScalar, 2>{};
        for (std::size_t j = 0; j < columns; ++j) {
          const auto begin = sparse_offsets_.Data()[j];
          const auto end = sparse_offsets_.Data()[j + 1];
          if (begin == end) {
            continue;
          }
          for (std::size_t i = 0; i < rows; ++i) {
            const auto dest = Channel(degree, bin, row_channels_.Data()[i]);
            DensityScalar sum{};
            for (auto p = begin; p < end; ++p) {
              const auto r = sparse_channels_.Data()[p];
              const auto value =
                  lifted_one_body_
                      ? lifted.At({i, r})
                      : Coefficient(degree, dest, Channel(degree, bin, r));
              sum += value * packed.At({r, j});
            }
            result.At({i, j}) = sum;
          }
        }
      } else {
        const auto coeff =
            CoefficientTile(degree, bin, row_channels_.Span().first(rows));
        if constexpr (kCompacted && kComplexRowPackets) {
          MatmulInto(coeff, packed, result);
        } else {
          MatmulInto(packed.TransposeView({1, 0}), coeff.TransposeView({1, 0}),
                     result.TransposeView({1, 0}));
        }
      }
      for (std::size_t i = 0; i < rows; ++i) {
        Visit(page, row_channels_.Data()[i], [&](const auto& link) {
          const auto spectator =
              kCompacted ? spectator_slots[link.spectator] : link.spectator;
          const auto add = [&](auto weight, auto project) {
            for (std::size_t j = 0; j < roots; ++j) {
              const auto lane = spectator * roots + j;
              if constexpr (kSparse) {
                if (sparse_offsets_.Data()[lane] ==
                    sparse_offsets_.Data()[lane + 1]) {
                  continue;
                }
              }
              target.At({link.row, target_root + j}) +=
                  weight * project(result.At({i, lane}));
            }
          };
          if constexpr (kAbelianReal) {
            const auto factor = link.weight & kFoldedWeight ? 2. : 1.;
            const auto weight = factor * RealWeightFactor(link.weight);
            const bool imaginary = link.weight & 1U;
            add(weight, [&](auto value) {
              return imaginary ? value.imag() : value.real();
            });
          } else {
            add(as<double>(link.weight), [](auto value) { return value; });
          }
        });
      }
    }
    if constexpr (kCSF) {
      VisitPanelCSFs(first_row, y.shape()[0],
                     [&](auto det, auto row, double weight) {
                       for (std::size_t j = 0; j < roots; ++j) {
                         y.At({row, root + j}) += weight * target.At({det, j});
                       }
                     });
    }
  }

  H h_;
  CISTPOptions options_;
  ExecutionContext* context_;
  BudgetAllocator<true> budget_;
  [[no_unique_address]] std::conditional_t<
      kCSF, NoCSFSpace, std::optional<ProductAction>> binsim_{};
  std::size_t modes_ = 0;
  std::size_t alpha_electrons_ = 0;
  std::uint16_t active_irrep_ = Group::kIdentity;
  Buffer<std::uint16_t> labels_;
  [[no_unique_address]]
  std::conditional_t<kAbelianTR, std::optional<KramersMap>, NoKramersMap>
      kramers_map_{};
  std::conditional_t<kSpatial, std::optional<SpatialSpace>,
                     std::array<std::optional<AddressSpace>, 3>>
      spaces_;
  [[no_unique_address]]
  typename CISTPGroupTraits<SymmetryGroup>::CoupledSpace coupled_space_{};
  [[no_unique_address]]
  std::conditional_t<kCSF, std::optional<CISpinCSFSpace<Group>>, NoCSFSpace>
      csf_space_{};
  [[no_unique_address]]
  std::conditional_t<kCSF, std::optional<CISpinGraphSigma<T, Group>>,
                     NoCSFSpace> graph_{};
  [[no_unique_address]] std::conditional_t<kCSF, CSFPanel, NoCSFPanel>
      csf_panel_{};
  std::array<std::array<ChannelBin, kBins>, 2> bins_{};
  bool direct_pair_blocks_ = false;
  std::array<Buffer<ChannelAddress>, 2> channel_addresses_;
  std::array<Buffer<std::size_t>, 2> channel_indices_;
  std::optional<Geometry> geometry_;
  std::array<std::uint64_t, 4> basis_identity_{};
  Buffer<Word> bits_;
  mutable Buffer<Word> scratch_bits_;
  Buffer<std::size_t> counts_, heads_, row_channels_;
  Buffer<std::size_t> sparse_offsets_, sparse_channels_;
  Buffer<Link> links_;
  std::array<LinkBank, 2> cached_;
  RowPacketCache row_packets_;
  std::size_t cached_link_bytes_ = 0;
  bool lifted_one_body_ = false;
  Buffer<Pair> pairs_;
  Buffer<SwapCoefficientRow> swap_coefficient_rows_;
  Buffer<T> local_pages_;
  Buffer<DensityScalar> matrix_, gather_, contracted_, coefficient_blocks_;
  Buffer<std::uint64_t> panel_masks_, paged_panel_mask_;
  Buffer<PanelOwnership> panel_owners_;
  Buffer<PanelScope> owner_schedule_;
  Buffer<PanelScope> owner_packet_schedule_;
  std::size_t owner_packet_pages_ = 1;
  Buffer<DensityScalar> owner_staging_;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_STP_SIGMA_HPP
