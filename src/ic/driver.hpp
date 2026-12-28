#ifndef AUTOQC_IC_DRIVER_HPP
#define AUTOQC_IC_DRIVER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "ic/equations.hpp"
#include "ic/integrals.hpp"
#include "ic/nevpt2_kernels.hpp"
#include "ic/reference.hpp"
#include "ic/spaces.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/solver.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"
#include "wick/contraction.hpp"
#include "wick/multireference.hpp"
#include "wick/packed.hpp"
#include "wick/program.hpp"

namespace autoqc {

// Reusable compiled WickContractionWorkspace cache for repeated executions
// with identical integral/RDM layouts (e.g. across (bra, ket) state pairs).
template <LapackScalar T, class Data>
class ICMRProgramRunner {
  using Workspace = WickContractionWorkspace<T, Data>;

 public:
  std::size_t PlanBuilds() const noexcept {
    return as<std::size_t>(ws_[0] != nullptr) +
           as<std::size_t>(ws_[1] != nullptr);
  }
  // For a fixed ket only the transition RDM changes between bras.
  void PrepareKet(Allocator allocator, std::size_t limit) {
    if (ws_[0]) {
      repeat_ = ws_[0]->template PrepareRepeat<[](std::size_t i) {
        return Data::bindings[i] < 5;
      }>(allocator, limit, ws_[1].get());
    }
  }
  void Partition(const ExecutionContext& context, double first_work = 0) {
    ArrayRequire(!PlanBuilds(), ArrayErrorCode::kLayout);
    rank_ = context.Rank();
    ranks_ = context.Size();
    first_work_ = first_work;
  }
  auto& KetBatch() {
    return repeat_;
  }
  template <bool prepare_only = false, class Consume,
            class External = std::nullptr_t>
  void Run(const ICMOIntegrals<T>& ints, const ICReferenceRDM<T>& rdm,
           std::span<const NDArray<const T>> amplitudes, Allocator allocator,
           std::size_t workspace_limit, Consume&& consume,
           bool rdm_adjoint = false, double* plan_seconds = nullptr,
           double* exec_seconds = nullptr,
           WickExecutionPolicy policy =
               WickExecutionPolicy{
                   .einsum = {DefaultThreadLimit(), EinsumThreading::kAuto}},
           std::uint64_t rdm_epoch = 0,
           std::span<const WickCanonicalOutputSpec<Data::kRank>>
               canonical_outputs = {},
           bool use_symmetry = false, bool has_rdm_symmetry = false,
           std::uint8_t rdm_sector = 0, External&& external = nullptr) {
    const Timer<> plan_timer;
    std::array<WickContractionInput<T, Data::kRank>, Data::kLeaves> leaves{};
    const auto active_space = ints.SpaceFor(MROrbitalDomain::kActive);
    constexpr bool kSpinor = !std::same_as<T, double>;
    const bool sym_ok = use_symmetry && ints.symmetry.IsNontrivial() &&
                        ints.symmetry.mo_irreps.Size() == ints.dims.Total();
    const auto active_irreps = sym_ok ? ints.symmetry.ActiveIrreps(ints.dims)
                                      : std::span<const std::uint8_t>{};
    for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
      const auto slot = Data::bindings[leaf];
      if (slot < 5) {
        leaves[leaf] = rdm.template BindRDMLeaf<Data::kRank>(
            slot, active_space, rdm_adjoint,
            (sym_ok && has_rdm_symmetry) ? &ints.symmetry : nullptr,
            active_irreps, rdm_sector);
      } else if (slot < 107) {
        leaves[leaf] =
            ints.template BindIntegralLeaf<Data::kRank>(slot, sym_ok);
      } else {
        const auto ch = slot - 107;
        ArrayRequire(ch < amplitudes.size(), ArrayErrorCode::kBounds);
        const auto& desc =
            kSpinor ? kICSpinorChannels[ch] : kICScalarChannels[ch];
        std::array<IndexSpace, 4> sp{};
        for (std::size_t k = 0; k < desc.arity; ++k) {
          sp[k] = ints.SpaceFor(desc.domains[k]);
        }
        leaves[leaf] = WickContractionInput<T, Data::kRank>::Dense(
            amplitudes[ch], std::span<const IndexSpace>(sp).first(desc.arity));
      }
    }
    const std::size_t slot_idx = rdm_adjoint ? 1UZ : 0UZ;
    auto& ws = ws_[slot_idx];
    if (!ws) {
      typename Workspace::OutputMask mask{};
      std::span<const bool> outputs;
      if (ranks_ > 1) {
        mask = Workspace::PartitionOutputs(leaves, rank_, ranks_, first_work_);
        outputs = mask;
      }
      const auto val_elems =
          Workspace::ValueElements(leaves, canonical_outputs,
                                   policy.min_pack_intermediate_elems, outputs);
      if (shared_values_.Size() == 0) {
        shared_values_ = AllocateSolverBuffer<T>(
            allocator, std::max<std::size_t>(1, val_elems));
      } else {
        ArrayRequire(shared_values_.Size() >= val_elems,
                     ArrayErrorCode::kWorkspace);
      }
      // The scalar MRCISD program has thousands of steps. Keeping two
      // workspaces inline can overflow the 8 MiB stack during preparation.
      auto prepared = std::allocate_shared<Workspace>(
          ResourceAllocator<Workspace>(allocator), allocator, leaves,
          shared_values_.Span().first(val_elems), workspace_limit, policy,
          canonical_outputs, outputs);
      const auto need_scr = std::max(1UZ, prepared->WorkspaceElements());
      if (shared_scratch_.Size() < need_scr) {
        shared_scratch_ = AllocateSolverBuffer<T>(allocator, need_scr);
      }
      ws = std::move(prepared);
    } else if (rdm_epoch != 0) {
      ++amp_epoch_;
      std::array<std::uint64_t, Data::kLeaves> epochs{};
      for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
        const auto slot = Data::bindings[leaf];
        epochs[leaf] =
            (slot < 5) ? rdm_epoch : (slot < 107 ? 1ULL : amp_epoch_);
      }
      ws->RebindLeaves(leaves, epochs);
    } else {
      ws->RebindLeaves(leaves);
    }
    if (plan_seconds) {
      *plan_seconds += plan_timer.Elapsed().wall;
    }
    if constexpr (prepare_only) {
      return;
    }
    const Timer<> exec_timer;
    auto scratch = shared_scratch_.Span().first(ws->WorkspaceElements());
    if constexpr (std::same_as<std::remove_cvref_t<External>, std::nullptr_t>) {
      ws->Execute(scratch, repeat_);
    } else {
      ws->ExecuteExternal(scratch, std::forward<External>(external));
    }
    if (exec_seconds) {
      *exec_seconds += exec_timer.Elapsed().wall;
    }
    consume(*ws);
  }

 private:
  int rank_ = 0, ranks_ = 1;
  double first_work_ = 0.;
  typename Workspace::Repeat repeat_;
  Buffer<T> shared_values_;
  Buffer<T> shared_scratch_;
  std::array<std::shared_ptr<Workspace>, 2> ws_{};
  std::uint64_t amp_epoch_ = 1;
};

// Execute any build-time generated ICMR WickContractionProgram Data with
// ICMOIntegrals, ICReferenceRDM (using packed 2..4 RDMs for spinor without
// dense expansion), and optional dense channel amplitudes.
template <LapackScalar T, class Data, class Consume>
void ICMRExecuteProgram(const ICMOIntegrals<T>& ints,
                        const ICReferenceRDM<T>& rdm,
                        std::span<const NDArray<const T>> amplitudes,
                        Allocator allocator, std::size_t workspace_limit,
                        Consume&& consume, bool rdm_adjoint = false,
                        double* plan_seconds = nullptr,
                        double* exec_seconds = nullptr) {
  ICMRProgramRunner<T, Data> runner;
  runner.Run(ints, rdm, amplitudes, allocator, workspace_limit,
             std::forward<Consume>(consume), rdm_adjoint, plan_seconds,
             exec_seconds);
}

template <LapackScalar T>
constexpr std::size_t ICChannelCount() noexcept {
  return std::same_as<T, double> ? kICScalarChannelCount
                                 : kICSpinorChannelCount;
}

template <LapackScalar T>
constexpr ICSector ICClassSector(std::size_t cls) noexcept {
  if constexpr (std::same_as<T, double>) {
    return ICScalarFamilySector(as<ICScalarFamily>(cls));
  } else {
    return as<ICSector>(cls);
  }
}

template <LapackScalar T>
constexpr std::size_t ICClassCount(
    ICClassSelection selection = ICClassSelection::kAll) noexcept {
  constexpr auto count =
      std::same_as<T, double> ? kICScalarFamilyCount : kICExternalSectorCount;
  if (selection == ICClassSelection::kAll) {
    return count;
  }
  std::size_t kept = 0;
  for (; kept < count && ICIncludesSector(selection, ICClassSector<T>(kept));
       ++kept) {
  }
  // The two semi-internal sectors are at the end in both layouts.
  return kept;
}

template <LapackScalar T, ICClassSelection selection>
struct ICActivePrograms {
  static constexpr bool kSpinor = !std::same_as<T, double>;
  static constexpr bool kSix =
      selection == ICClassSelection::kWithoutSemiInternal;
  using MetricData = std::conditional_t<
      kSix,
      std::conditional_t<kSpinor, ICSpinorActiveMetricSixData,
                         ICScalarActiveMetricSixData>,
      std::conditional_t<kSpinor, ICSpinorActiveMetricData,
                         ICScalarActiveMetricData>>;
  using MetricMeta = std::conditional_t<
      kSix,
      std::conditional_t<kSpinor, ICSpinorActiveMetricSixMeta,
                         ICScalarActiveMetricSixMeta>,
      std::conditional_t<kSpinor, ICSpinorActiveMetricMeta,
                         ICScalarActiveMetricMeta>>;
  using DyallData =
      std::conditional_t<kSix,
                         std::conditional_t<kSpinor, ICSpinorActiveDyallSixData,
                                            ICScalarActiveDyallSixData>,
                         std::conditional_t<kSpinor, ICSpinorActiveDyallData,
                                            ICScalarActiveDyallData>>;
  using DyallMeta =
      std::conditional_t<kSix,
                         std::conditional_t<kSpinor, ICSpinorActiveDyallSixMeta,
                                            ICScalarActiveDyallSixMeta>,
                         std::conditional_t<kSpinor, ICSpinorActiveDyallMeta,
                                            ICScalarActiveDyallMeta>>;
  using FockData =
      std::conditional_t<kSix,
                         std::conditional_t<kSpinor, ICSpinorActiveFockSixData,
                                            ICScalarActiveFockSixData>,
                         std::conditional_t<kSpinor, ICSpinorActiveFockData,
                                            ICScalarActiveFockData>>;
  using FockMeta =
      std::conditional_t<kSix,
                         std::conditional_t<kSpinor, ICSpinorActiveFockSixMeta,
                                            ICScalarActiveFockSixMeta>,
                         std::conditional_t<kSpinor, ICSpinorActiveFockMeta,
                                            ICScalarActiveFockMeta>>;
  using RHSData = std::conditional_t<
      kSix, std::conditional_t<kSpinor, ICSpinorRHSSixData, ICScalarRHSSixData>,
      std::conditional_t<kSpinor, ICSpinorRHSData, ICScalarRHSData>>;
  using RHSMeta = std::conditional_t<
      kSix, std::conditional_t<kSpinor, ICSpinorRHSSixMeta, ICScalarRHSSixMeta>,
      std::conditional_t<kSpinor, ICSpinorRHSMeta, ICScalarRHSMeta>>;
};

template <LapackScalar T>
constexpr std::string_view ICClassName(std::size_t cls) noexcept {
  if constexpr (std::same_as<T, double>) {
    return ICScalarFamilyName(as<ICScalarFamily>(cls));
  } else {
    return ICSectorName(as<ICSector>(cls));
  }
}

template <LapackScalar T>
constexpr std::size_t ICClassActiveDim(std::size_t cls, std::size_t n_a) {
  if constexpr (std::same_as<T, double>) {
    return ICScalarActiveRawDimension(as<ICScalarFamily>(cls), n_a);
  } else {
    return ICSpinorActiveRawDimension(as<ICSector>(cls), n_a);
  }
}

// Inactive holes and external particles label independent canonical tuples.
template <LapackScalar T>
constexpr std::size_t ICExternalTupleCount(std::size_t cls,
                                           ICSpaceDimensions dims) {
  const auto delta = ICSectorDeltaParticles(ICClassSector<T>(cls));
  const auto with_diagonal = [&] {
    if constexpr (!std::same_as<T, double>) {
      return false;
    }
    const auto f = as<ICScalarFamily>(cls);
    return f == ICScalarFamily::kCCVVPlus || f == ICScalarFamily::kCAVVPlus ||
           f == ICScalarFamily::kCCAVPlus || f == ICScalarFamily::kAAVVPlus ||
           f == ICScalarFamily::kCCAAPlus;
  }();
  const auto count = [&](std::size_t n, int k) {
    if (k < 2) {
      return k ? n : 1UZ;
    }
    return with_diagonal ? WickMultisetCombinationCount(n, 2)
                         : WickCombinationCount(n, 2);
  };
  return ArrayMultiply(count(dims.n_inactive, -delta[0]),
                       count(dims.n_external, delta[2]));
}

// One unique external (inactive/virtual) index tuple in canonical order.
struct ICExternalTuple {
  std::array<std::size_t, 4> idx{};  // packed non-active indices
  std::size_t arity = 0;
  double delta_orb = 0.0;  // sum eps_E - sum eps_I
  double pair_scale =
      1.0;  // N^+_{ij,rs} for scalar +, 0.5 for scalar -, 1.0 else
};

template <LapackScalar T>
std::pmr::vector<ICExternalTuple> ICEnumerateExternalTuples(
    std::size_t cls, const ICSpaceDimensions& dims,
    std::span<const double> eps_i, std::span<const double> eps_e,
    std::pmr::memory_resource* resource) {
  std::pmr::vector<ICExternalTuple> out(resource);
  out.reserve(ICExternalTupleCount<T>(cls, dims));
  const auto ni = dims.n_inactive, ne = dims.n_external;
  const auto ei = [&](std::size_t i) {
    return i < eps_i.size() ? eps_i[i] : 0.0;
  };
  const auto ee = [&](std::size_t r) {
    return r < eps_e.size() ? eps_e[r] : 0.0;
  };

  if constexpr (!std::same_as<T, double>) {
    switch (as<ICSector>(cls)) {
      case ICSector::kCCVV:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              for (std::size_t s = r + 1; s < ne; ++s) {
                out.push_back(
                    {{i, j, r, s}, 4, ee(r) + ee(s) - ei(i) - ei(j), 1.0});
              }
            }
          }
        }
        break;
      case ICSector::kCAVV:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t r = 0; r < ne; ++r) {
            for (std::size_t s = r + 1; s < ne; ++s) {
              out.push_back({{i, r, s, 0}, 3, ee(r) + ee(s) - ei(i), 1.0});
            }
          }
        }
        break;
      case ICSector::kCCAV:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              out.push_back({{i, j, r, 0}, 3, ee(r) - ei(i) - ei(j), 1.0});
            }
          }
        }
        break;
      case ICSector::kAAVV:
        for (std::size_t r = 0; r < ne; ++r) {
          for (std::size_t s = r + 1; s < ne; ++s) {
            out.push_back({{r, s, 0, 0}, 2, ee(r) + ee(s), 1.0});
          }
        }
        break;
      case ICSector::kCCAA:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            out.push_back({{i, j, 0, 0}, 2, -ei(i) - ei(j), 1.0});
          }
        }
        break;
      case ICSector::kCAAV:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t r = 0; r < ne; ++r) {
            out.push_back({{i, r, 0, 0}, 2, ee(r) - ei(i), 1.0});
          }
        }
        break;
      case ICSector::kAAAV:
        for (std::size_t r = 0; r < ne; ++r) {
          out.push_back({{r, 0, 0, 0}, 1, ee(r), 1.0});
        }
        break;
      case ICSector::kCAAA:
        for (std::size_t i = 0; i < ni; ++i) {
          out.push_back({{i, 0, 0, 0}, 1, -ei(i), 1.0});
        }
        break;
      default:
        break;
    }
  } else {
    switch (as<ICScalarFamily>(cls)) {
      case ICScalarFamily::kCCVVPlus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              for (std::size_t s = r; s < ne; ++s) {
                out.push_back({{i, j, r, s},
                               4,
                               ee(r) + ee(s) - ei(i) - ei(j),
                               ICScalarSymmetricPairScale(i == j, r == s)});
              }
            }
          }
        }
        break;
      case ICScalarFamily::kCCVVMinus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              for (std::size_t s = r + 1; s < ne; ++s) {
                out.push_back(
                    {{i, j, r, s}, 4, ee(r) + ee(s) - ei(i) - ei(j), 0.5});
              }
            }
          }
        }
        break;
      case ICScalarFamily::kCAVVPlus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t r = 0; r < ne; ++r) {
            for (std::size_t s = r; s < ne; ++s) {
              out.push_back({{i, r, s, 0},
                             3,
                             ee(r) + ee(s) - ei(i),
                             ICScalarSymmetricPairScale(r == s)});
            }
          }
        }
        break;
      case ICScalarFamily::kCAVVMinus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t r = 0; r < ne; ++r) {
            for (std::size_t s = r + 1; s < ne; ++s) {
              out.push_back({{i, r, s, 0}, 3, ee(r) + ee(s) - ei(i), 0.5});
            }
          }
        }
        break;
      case ICScalarFamily::kCCAVPlus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              out.push_back({{i, j, r, 0},
                             3,
                             ee(r) - ei(i) - ei(j),
                             ICScalarSymmetricPairScale(i == j)});
            }
          }
        }
        break;
      case ICScalarFamily::kCCAVMinus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            for (std::size_t r = 0; r < ne; ++r) {
              out.push_back({{i, j, r, 0}, 3, ee(r) - ei(i) - ei(j), 0.5});
            }
          }
        }
        break;
      case ICScalarFamily::kAAVVPlus:
        for (std::size_t r = 0; r < ne; ++r) {
          for (std::size_t s = r; s < ne; ++s) {
            out.push_back({{r, s, 0, 0},
                           2,
                           ee(r) + ee(s),
                           ICScalarSymmetricPairScale(r == s)});
          }
        }
        break;
      case ICScalarFamily::kAAVVMinus:
        for (std::size_t r = 0; r < ne; ++r) {
          for (std::size_t s = r + 1; s < ne; ++s) {
            out.push_back({{r, s, 0, 0}, 2, ee(r) + ee(s), 0.5});
          }
        }
        break;
      case ICScalarFamily::kCCAAPlus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i; j < ni; ++j) {
            out.push_back({{i, j, 0, 0},
                           2,
                           -ei(i) - ei(j),
                           ICScalarSymmetricPairScale(i == j)});
          }
        }
        break;
      case ICScalarFamily::kCCAAMinus:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t j = i + 1; j < ni; ++j) {
            out.push_back({{i, j, 0, 0}, 2, -ei(i) - ei(j), 0.5});
          }
        }
        break;
      case ICScalarFamily::kCAAV:
        for (std::size_t i = 0; i < ni; ++i) {
          for (std::size_t r = 0; r < ne; ++r) {
            out.push_back({{i, r, 0, 0}, 2, ee(r) - ei(i), 1.0});
          }
        }
        break;
      case ICScalarFamily::kAAAV:
        for (std::size_t r = 0; r < ne; ++r) {
          out.push_back({{r, 0, 0, 0}, 1, ee(r), 1.0});
        }
        break;
      case ICScalarFamily::kCAAA:
        for (std::size_t i = 0; i < ni; ++i) {
          out.push_back({{i, 0, 0, 0}, 1, -ei(i), 1.0});
        }
        break;
    }
  }
  return out;
}

// Compute the exact Abelian character irrep of every active operator basis
// element mu in [0, d_act) for class `cls`, matching MRSpinorChannelOp /
// MRScalarChannelOp and ICForEachActiveIndex.
template <LapackScalar T>
void ICActiveOperatorIrrepsInto(std::size_t cls,
                                std::span<const std::uint8_t> active_irreps,
                                const ICSymmetryInfo& sym,
                                std::span<std::uint8_t> out) {
  const auto na = active_irreps.size();
  const auto d = ICClassActiveDim<T>(cls, na);
  ArrayRequire(out.size() == d, ArrayErrorCode::kShape);
  auto mul = [&](std::uint8_t a, std::uint8_t b) { return sym.Multiply(a, b); };
  auto dual = [&](std::uint8_t a) { return sym.Dual(a); };
  if constexpr (!std::same_as<T, double>) {
    std::size_t mu = 0;
    switch (as<ICSector>(cls)) {
      case ICSector::kCCVV:
        out[0] = 0;
        break;
      case ICSector::kCAVV:  // a_a
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = dual(active_irreps[a]);
        }
        break;
      case ICSector::kCCAV:  // a†_a
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = active_irreps[a];
        }
        break;
      case ICSector::kAAVV:  // a_b a_a (a < b)
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            out[mu++] = mul(dual(active_irreps[a]), dual(active_irreps[b]));
          }
        }
        break;
      case ICSector::kCCAA:  // a†_a a†_b (a < b)
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            out[mu++] = mul(active_irreps[a], active_irreps[b]);
          }
        }
        break;
      case ICSector::kCAAV:  // 1 ; a†_a a_b
        out[mu++] = 0;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            out[mu++] = mul(active_irreps[a], dual(active_irreps[b]));
          }
        }
        break;
      case ICSector::kAAAV:  // a_a ; a†_a a_c a_b (b < c)
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = dual(active_irreps[a]);
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            const auto ab = mul(active_irreps[a], dual(active_irreps[b]));
            for (std::size_t c = b + 1; c < na; ++c) {
              out[mu++] = mul(ab, dual(active_irreps[c]));
            }
          }
        }
        break;
      case ICSector::kCAAA:  // a†_a ; a†_a a†_b a_c (a < b)
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = active_irreps[a];
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            const auto ab = mul(active_irreps[a], active_irreps[b]);
            for (std::size_t c = 0; c < na; ++c) {
              out[mu++] = mul(ab, dual(active_irreps[c]));
            }
          }
        }
        break;
      default:
        break;
    }
    ArrayRequire(mu == d || as<ICSector>(cls) == ICSector::kCCVV,
                 ArrayErrorCode::kShape);
  } else {
    // Scalar ordinary point groups have real self-dual 1D irreps.
    std::size_t mu = 0;
    switch (as<ICScalarFamily>(cls)) {
      case ICScalarFamily::kCCVVPlus:
      case ICScalarFamily::kCCVVMinus:
        out[0] = 0;
        break;
      case ICScalarFamily::kCAVVPlus:
      case ICScalarFamily::kCAVVMinus:
      case ICScalarFamily::kCCAVPlus:
      case ICScalarFamily::kCCAVMinus:
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = active_irreps[a];
        }
        break;
      case ICScalarFamily::kAAVVPlus:
      case ICScalarFamily::kCCAAPlus:
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a; b < na; ++b) {
            out[mu++] = mul(active_irreps[a], active_irreps[b]);
          }
        }
        break;
      case ICScalarFamily::kAAVVMinus:
      case ICScalarFamily::kCCAAMinus:
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            out[mu++] = mul(active_irreps[a], active_irreps[b]);
          }
        }
        break;
      case ICScalarFamily::kCAAV:
        out[mu++] = 0;
        for (std::size_t k = 0; k < 2; ++k) {
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = 0; b < na; ++b) {
              out[mu++] = mul(active_irreps[a], active_irreps[b]);
            }
          }
        }
        break;
      case ICScalarFamily::kAAAV:
      case ICScalarFamily::kCAAA:
        for (std::size_t a = 0; a < na; ++a) {
          out[mu++] = active_irreps[a];
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            const auto ab = mul(active_irreps[a], active_irreps[b]);
            for (std::size_t c = 0; c < na; ++c) {
              out[mu++] = mul(ab, active_irreps[c]);
            }
          }
        }
        break;
    }
    ArrayRequire(mu == d ||
                     as<ICScalarFamily>(cls) == ICScalarFamily::kCCVVPlus ||
                     as<ICScalarFamily>(cls) == ICScalarFamily::kCCVVMinus,
                 ArrayErrorCode::kShape);
  }
}

// Compute the exact Kramers time-reversal map on the active basis operators of
// spinor class `cls`:
//   Theta * O_mu * Theta^{-1} = phase_out[mu] * O_{partner_out[mu]},
// matching ICForEachActiveIndex<T> ordering.
template <LapackScalar T>
void ICActiveOperatorKramersMapInto(std::size_t cls, std::size_t na,
                                    std::span<const std::size_t> orb_partner,
                                    std::span<const T> kappa,
                                    std::span<std::size_t> partner_out,
                                    std::span<T> phase_out) {
  constexpr bool kSpinor = !std::same_as<T, double>;
  const auto d = ICClassActiveDim<T>(cls, na);
  ArrayRequire(kSpinor && orb_partner.size() == na && kappa.size() == na &&
                   partner_out.size() == d && phase_out.size() == d,
               ArrayErrorCode::kShape);
  if constexpr (kSpinor) {
    auto lex2 = [na](std::size_t x, std::size_t y) -> std::size_t {
      return x * (2 * na - 1 - x) / 2 + (y - x - 1);
    };
    const auto c2 = WickCombinationCount(na, 2);
    std::size_t mu = 0;
    switch (as<ICSector>(cls)) {
      case ICSector::kCCVV:
        partner_out[0] = 0;
        phase_out[0] = T{1};
        mu = 1;
        break;
      case ICSector::kCAVV:
        for (std::size_t a = 0; a < na; ++a, ++mu) {
          partner_out[mu] = orb_partner[a];
          phase_out[mu] = ArrayConjugate(kappa[a]);
        }
        break;
      case ICSector::kCCAV:
        for (std::size_t a = 0; a < na; ++a, ++mu) {
          partner_out[mu] = orb_partner[a];
          phase_out[mu] = kappa[a];
        }
        break;
      case ICSector::kAAVV:
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b, ++mu) {
            const auto ba = orb_partner[a], bb = orb_partner[b];
            const T ph = ArrayConjugate(kappa[a]) * ArrayConjugate(kappa[b]);
            if (ba < bb) {
              partner_out[mu] = lex2(ba, bb);
              phase_out[mu] = ph;
            } else {
              partner_out[mu] = lex2(bb, ba);
              phase_out[mu] = -ph;
            }
          }
        }
        break;
      case ICSector::kCCAA:
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b, ++mu) {
            const auto ba = orb_partner[a], bb = orb_partner[b];
            const T ph = kappa[a] * kappa[b];
            if (ba < bb) {
              partner_out[mu] = lex2(ba, bb);
              phase_out[mu] = ph;
            } else {
              partner_out[mu] = lex2(bb, ba);
              phase_out[mu] = -ph;
            }
          }
        }
        break;
      case ICSector::kCAAV:
        partner_out[mu] = 0;
        phase_out[mu] = T{1};
        ++mu;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b, ++mu) {
            partner_out[mu] = 1 + orb_partner[a] * na + orb_partner[b];
            phase_out[mu] = kappa[a] * ArrayConjugate(kappa[b]);
          }
        }
        break;
      case ICSector::kAAAV:
        for (std::size_t a = 0; a < na; ++a, ++mu) {
          partner_out[mu] = orb_partner[a];
          phase_out[mu] = ArrayConjugate(kappa[a]);
        }
        for (std::size_t a = 0; a < na; ++a) {
          const auto ba = orb_partner[a];
          for (std::size_t b = 0; b < na; ++b) {
            const auto bb = orb_partner[b];
            for (std::size_t c = b + 1; c < na; ++c, ++mu) {
              const auto bc = orb_partner[c];
              const T ph = kappa[a] * ArrayConjugate(kappa[b]) *
                           ArrayConjugate(kappa[c]);
              if (bb < bc) {
                partner_out[mu] = na + ba * c2 + lex2(bb, bc);
                phase_out[mu] = ph;
              } else {
                partner_out[mu] = na + ba * c2 + lex2(bc, bb);
                phase_out[mu] = -ph;
              }
            }
          }
        }
        break;
      case ICSector::kCAAA:
        for (std::size_t a = 0; a < na; ++a, ++mu) {
          partner_out[mu] = orb_partner[a];
          phase_out[mu] = kappa[a];
        }
        for (std::size_t a = 0; a < na; ++a) {
          const auto ba = orb_partner[a];
          for (std::size_t b = a + 1; b < na; ++b) {
            const auto bb = orb_partner[b];
            const bool swap_ab = ba > bb;
            const auto lo = swap_ab ? bb : ba;
            const auto hi = swap_ab ? ba : bb;
            const auto ab_idx = lex2(lo, hi);
            const T ph_ab =
                swap_ab ? -(kappa[a] * kappa[b]) : (kappa[a] * kappa[b]);
            for (std::size_t c = 0; c < na; ++c, ++mu) {
              partner_out[mu] = na + ab_idx * na + orb_partner[c];
              phase_out[mu] = ph_ab * ArrayConjugate(kappa[c]);
            }
          }
        }
        break;
      default:
        break;
    }
    ArrayRequire(mu == d, ArrayErrorCode::kShape);
  }
}

// Enumerate unique upper-triangular (b <= k) orbit representatives under
// (adjoint, time-reversal), ordered with off-diagonal orbits first for load
// balancing.
inline std::pmr::vector<std::pair<std::size_t, std::size_t>>
ICEnumerateKramersPairOrbits(std::size_t n_model,
                             std::span<const std::size_t> state_partner,
                             std::pmr::memory_resource* resource) {
  ArrayRequire(state_partner.size() == n_model, ArrayErrorCode::kShape);
  std::pmr::vector<std::pair<std::size_t, std::size_t>> offdiag(resource),
      diag(resource);
  for (std::size_t b = 0; b < n_model; ++b) {
    for (std::size_t k = b; k < n_model; ++k) {
      const auto pb = state_partner[b], pk = state_partner[k];
      const auto lo = std::min(pb, pk);
      const auto hi = std::max(pb, pk);
      if (b < lo || (b == lo && k <= hi)) {
        if (b == k) {
          diag.emplace_back(b, k);
        } else {
          offdiag.emplace_back(b, k);
        }
      }
    }
  }
  offdiag.insert(offdiag.end(), diag.begin(), diag.end());
  return offdiag;
}

// Compute the exact Abelian character irrep of the non-active (inactive +
// external) excitation operator O_ext(tup) for class `cls`.
template <LapackScalar T>
std::uint8_t ICExternalTupleIrrep(std::size_t cls, const ICExternalTuple& tup,
                                  std::span<const std::uint8_t> inactive_irreps,
                                  std::span<const std::uint8_t> external_irreps,
                                  const ICSymmetryInfo& sym) {
  auto mul = [&](std::uint8_t a, std::uint8_t b) { return sym.Multiply(a, b); };
  auto dual = [&](std::uint8_t a) { return sym.Dual(a); };
  const auto sec = ICClassSector<T>(cls);
  const auto& ix = tup.idx;
  switch (sec) {
    case ICSector::kCCVV:  // a†_r a†_s a_j a_i
      return mul(
          mul(external_irreps[ix[2]], external_irreps[ix[3]]),
          mul(dual(inactive_irreps[ix[0]]), dual(inactive_irreps[ix[1]])));
    case ICSector::kCAVV:  // a†_r a†_s a_i
      return mul(mul(external_irreps[ix[1]], external_irreps[ix[2]]),
                 dual(inactive_irreps[ix[0]]));
    case ICSector::kCCAV:  // a†_r a_j a_i
      return mul(external_irreps[ix[2]], mul(dual(inactive_irreps[ix[0]]),
                                             dual(inactive_irreps[ix[1]])));
    case ICSector::kAAVV:  // a†_r a†_s
      return mul(external_irreps[ix[0]], external_irreps[ix[1]]);
    case ICSector::kCCAA:  // a_j a_i
      return mul(dual(inactive_irreps[ix[0]]), dual(inactive_irreps[ix[1]]));
    case ICSector::kCAAV:  // a†_r a_i
      return mul(external_irreps[ix[1]], dual(inactive_irreps[ix[0]]));
    case ICSector::kAAAV:  // a†_r
      return external_irreps[ix[0]];
    case ICSector::kCAAA:  // a_i
      return dual(inactive_irreps[ix[0]]);
    default:
      return 0;
  }
}

// ============================================================================
// Active-Block Indexing Helpers (Spinor 8 Sectors & Scalar 13 Families)
// ============================================================================

// Visit every unique active basis index `mu in [0, d_act)` of class `cls`:
// invokes `fn(mu, comp, linear_in_comp_axes)` where `linear_in_comp_axes` is
// the row-major flat offset inside the unrestricted active tensor of component
// `comp` (size n_a^arity).
template <LapackScalar T, class Fn>
void ICForEachActiveIndex(std::size_t cls, std::size_t n_a, Fn&& fn) {
  if constexpr (!std::same_as<T, double>) {
    std::size_t mu = 0;
    switch (as<ICSector>(cls)) {
      case ICSector::kCCVV:
        fn(0UZ, 0UZ, 0UZ);
        break;
      case ICSector::kCAVV:
      case ICSector::kCCAV:
        for (std::size_t a = 0; a < n_a; ++a) {
          fn(mu++, 0UZ, a);
        }
        break;
      case ICSector::kAAVV:
      case ICSector::kCCAA:
        for (std::size_t a = 0; a < n_a; ++a) {
          for (std::size_t b = a + 1; b < n_a; ++b) {
            fn(mu++, 0UZ, a * n_a + b);
          }
        }
        break;
      case ICSector::kCAAV:
        fn(mu++, 0UZ, 0UZ);
        for (std::size_t a = 0; a < n_a; ++a) {
          for (std::size_t b = 0; b < n_a; ++b) {
            fn(mu++, 1UZ, a * n_a + b);
          }
        }
        break;
      case ICSector::kAAAV:
        for (std::size_t a = 0; a < n_a; ++a) {
          fn(mu++, 0UZ, a);
        }
        for (std::size_t a = 0; a < n_a; ++a) {
          for (std::size_t b = 0; b < n_a; ++b) {
            for (std::size_t c = b + 1; c < n_a; ++c) {
              fn(mu++, 1UZ, (a * n_a + b) * n_a + c);
            }
          }
        }
        break;
      case ICSector::kCAAA:
        for (std::size_t a = 0; a < n_a; ++a) {
          fn(mu++, 0UZ, a);
        }
        for (std::size_t a = 0; a < n_a; ++a) {
          for (std::size_t b = a + 1; b < n_a; ++b) {
            for (std::size_t c = 0; c < n_a; ++c) {
              fn(mu++, 1UZ, (a * n_a + b) * n_a + c);
            }
          }
        }
        break;
      default:
        break;
    }
  } else {
    std::size_t mu = 0;
    switch (as<ICScalarFamily>(cls)) {
      case ICScalarFamily::kCCVVPlus:
      case ICScalarFamily::kCCVVMinus:
        fn(0UZ, 0UZ, 0UZ);
        break;
      case ICScalarFamily::kCAVVPlus:
      case ICScalarFamily::kCAVVMinus:
      case ICScalarFamily::kCCAVPlus:
      case ICScalarFamily::kCCAVMinus:
        for (std::size_t a = 0; a < n_a; ++a) {
          fn(mu++, 0UZ, a);
        }
        break;
      case ICScalarFamily::kAAVVPlus:
      case ICScalarFamily::kCCAAPlus:
        for (std::size_t a = 0; a < n_a; ++a) {
          for (std::size_t b = a; b < n_a; ++b) {
            fn(mu++, 0UZ, a * n_a + b);
          }
        }
        break;
      case ICScalarFamily::kAAVVMinus:
      case ICScalarFamily::kCCAAMinus:
        for (std::size_t a = 0; a < n_a; ++a) {
          for (std::size_t b = a + 1; b < n_a; ++b) {
            fn(mu++, 0UZ, a * n_a + b);
          }
        }
        break;
      case ICScalarFamily::kCAAV:
        fn(mu++, 0UZ, 0UZ);
        for (std::size_t a = 0; a < n_a; ++a) {
          for (std::size_t b = 0; b < n_a; ++b) {
            fn(mu++, 1UZ, a * n_a + b);
          }
        }
        for (std::size_t a = 0; a < n_a; ++a) {
          for (std::size_t b = 0; b < n_a; ++b) {
            fn(mu++, 2UZ, a * n_a + b);
          }
        }
        break;
      case ICScalarFamily::kAAAV:
      case ICScalarFamily::kCAAA:
        for (std::size_t a = 0; a < n_a; ++a) {
          fn(mu++, 0UZ, a);
        }
        for (std::size_t a = 0; a < n_a; ++a) {
          for (std::size_t b = 0; b < n_a; ++b) {
            for (std::size_t c = 0; c < n_a; ++c) {
              fn(mu++, 1UZ, (a * n_a + b) * n_a + c);
            }
          }
        }
        break;
    }
  }
}

// Build canonical root-output specifications for active Metric/Dyall/Fock
// programs matching the exact lexicographic active basis of
// ICForEachActiveIndex (eliminates redundant dense rank-4/6 output storage and
// transposes without ever assuming individual-term symmetry).
template <LapackScalar T, class Data, class Meta>
constexpr std::array<WickCanonicalOutputSpec<Data::kRank>, Data::outputs.size()>
ICActiveCanonicalOutputSpecs() {
  using Spec = WickCanonicalOutputSpec<Data::kRank>;
  std::array<Spec, Data::outputs.size()> specs{};
  constexpr bool kSpinor = !std::same_as<T, double>;
  if constexpr (kSpinor) {
    for (std::size_t blk = 0; blk < kICSpinorActiveBlockCount; ++blk) {
      const auto slot = Meta::kOutputIndex[blk];
      if (slot == Meta::kEmptyOutput) {
        continue;
      }
      const auto& d = kICSpinorActiveBlocks[blk];
      switch (d.sector) {
        case ICSector::kAAVV:
        case ICSector::kCCAA:
          specs[slot] = Spec::FromGroups({2, 2});
          break;
        case ICSector::kAAAV:
          if (d.bra_comp == 0 && d.ket_comp == 1) {
            specs[slot] = Spec::FromGroups({1, 1, 2});
          } else if (d.bra_comp == 1 && d.ket_comp == 0) {
            specs[slot] = Spec::FromGroups({1, 2, 1});
          } else if (d.bra_comp == 1 && d.ket_comp == 1) {
            specs[slot] = Spec::FromGroups({1, 2, 1, 2});
          }
          break;
        case ICSector::kCAAA:
          if (d.bra_comp == 0 && d.ket_comp == 1) {
            specs[slot] = Spec::FromGroups({1, 2, 1});
          } else if (d.bra_comp == 1 && d.ket_comp == 0) {
            specs[slot] = Spec::FromGroups({2, 1, 1});
          } else if (d.bra_comp == 1 && d.ket_comp == 1) {
            specs[slot] = Spec::FromGroups({2, 1, 2, 1});
          }
          break;
        default:
          break;
      }
    }
  } else {
    for (std::size_t blk = 0; blk < kICScalarActiveBlockCount; ++blk) {
      const auto slot = Meta::kOutputIndex[blk];
      if (slot == Meta::kEmptyOutput) {
        continue;
      }
      const auto& d = kICScalarActiveBlocks[blk];
      if (d.family == ICScalarFamily::kAAVVMinus ||
          d.family == ICScalarFamily::kCCAAMinus) {
        specs[slot] = Spec::FromGroups({2, 2});
      }
    }
  }
  return specs;
}

// Assemble one [d_act, d_act] active matrix block for class `cls` from the
// outputs of an active WickContractionProgram (Metric, Dyall, or ActiveFock).
// When `sym` and `op_irreps` are provided, skips all symmetry-forbidden (mu,nu)
// pairs directly.
template <LapackScalar T, class Meta, class Workspace>
void ICAssembleActiveMatrixBlock(std::size_t cls, std::size_t n_a,
                                 const Workspace& ws, NDArray<T, 2> dst,
                                 const ICSymmetryInfo* sym = nullptr,
                                 std::span<const std::uint8_t> op_irreps = {},
                                 std::uint8_t bra_ir = 0,
                                 std::uint8_t ket_ir = 0,
                                 bool assume_zeroed = false) {
  const auto d = ICClassActiveDim<T>(cls, n_a);
  ArrayRequire(dst.shape()[0] == d && dst.shape()[1] == d,
               ArrayErrorCode::kShape);
  if (!assume_zeroed) {
    FillInto(dst, T{});
  }
  if (d == 0) {
    return;
  }
  const bool use_sym =
      sym != nullptr && sym->IsNontrivial() && op_irreps.size() == d;
  const std::uint8_t ir_shift =
      use_sym ? sym->Multiply(bra_ir, sym->Dual(ket_ir)) : std::uint8_t{0};

  constexpr bool kSpinor = !std::same_as<T, double>;
  auto ket_full_size = [&](std::size_t blk) -> std::size_t {
    const std::size_t ar = kSpinor ? kICSpinorActiveBlocks[blk].ket_arity
                                   : kICScalarActiveBlocks[blk].ket_arity;
    std::size_t sz = 1;
    for (std::size_t k = 0; k < ar; ++k) {
      sz *= n_a;
    }
    return sz;
  };
  auto comp_canon_size = [&](std::size_t comp) -> std::size_t {
    if constexpr (kSpinor) {
      switch (as<ICSector>(cls)) {
        case ICSector::kCCVV:
          return 1;
        case ICSector::kCAVV:
        case ICSector::kCCAV:
          return n_a;
        case ICSector::kAAVV:
        case ICSector::kCCAA:
          return WickCombinationCount(n_a, 2);
        case ICSector::kCAAV:
          return comp == 0 ? 1 : n_a * n_a;
        case ICSector::kAAAV:
        case ICSector::kCAAA:
          return comp == 0 ? n_a : n_a * WickCombinationCount(n_a, 2);
        default:
          return 0;
      }
    } else {
      switch (as<ICScalarFamily>(cls)) {
        case ICScalarFamily::kAAVVMinus:
        case ICScalarFamily::kCCAAMinus:
          return WickCombinationCount(n_a, 2);
        default:
          return 0;
      }
    }
  };

  // Hoist all <= 3x3 component-pair output views, strides, and contiguity
  // outside the O(d^2) assembly loop.
  constexpr std::size_t kMaxComp = 3;
  struct BlockView {
    bool active = false;
    bool contig = false;
    bool canonical = false;
    std::size_t ksz = 0;
    const T* data = nullptr;
    std::optional<NDArray<const T>> view;
  };
  std::array<std::array<BlockView, kMaxComp>, kMaxComp> bviews{};
  if constexpr (kSpinor) {
    const auto sec = as<ICSector>(cls);
    for (std::size_t blk = 0; blk < kICSpinorActiveBlockCount; ++blk) {
      if (kICSpinorActiveBlocks[blk].sector != sec) {
        continue;
      }
      const auto slot = Meta::kOutputIndex[blk];
      if (slot == Meta::kEmptyOutput) {
        continue;
      }
      const auto bc = kICSpinorActiveBlocks[blk].bra_comp;
      const auto kc = kICSpinorActiveBlocks[blk].ket_comp;
      auto& bv = bviews[bc][kc];
      bv.active = true;
      if (ws.IsCanonicalOutput(slot)) {
        bv.canonical = true;
        bv.contig = true;
        bv.ksz = comp_canon_size(kc);
        bv.data = ws.CanonicalOutput(slot).data();
      } else {
        bv.ksz = ket_full_size(blk);
        bv.view = ws.Output(slot);
        bv.contig = bv.view->IsContiguous() && !bv.view->IsConjugated();
        bv.data = bv.contig ? (bv.view->Storage().data() + bv.view->Origin())
                            : nullptr;
      }
    }
  } else {
    const auto fam = as<ICScalarFamily>(cls);
    for (std::size_t blk = 0; blk < kICScalarActiveBlockCount; ++blk) {
      if (kICScalarActiveBlocks[blk].family != fam) {
        continue;
      }
      const auto slot = Meta::kOutputIndex[blk];
      if (slot == Meta::kEmptyOutput) {
        continue;
      }
      const auto bc = kICScalarActiveBlocks[blk].bra_comp;
      const auto kc = kICScalarActiveBlocks[blk].ket_comp;
      auto& bv = bviews[bc][kc];
      bv.active = true;
      if (ws.IsCanonicalOutput(slot)) {
        bv.canonical = true;
        bv.contig = true;
        bv.ksz = comp_canon_size(kc);
        bv.data = ws.CanonicalOutput(slot).data();
      } else {
        bv.ksz = ket_full_size(blk);
        bv.view = ws.Output(slot);
        bv.contig = bv.view->IsContiguous() && !bv.view->IsConjugated();
        bv.data = bv.contig ? (bv.view->Storage().data() + bv.view->Origin())
                            : nullptr;
      }
    }
  }

  constexpr std::size_t kFastDim = 4096;
  if (d <= kFastDim && dst.strides()[1] == 1 && !dst.IsConjugated()) {
    std::array<std::uint8_t, kFastDim> comp_of{};
    std::array<std::size_t, kFastDim> lin_of{};
    std::array<std::size_t, kFastDim> local_of{};
    std::array<std::size_t, kMaxComp> comp_counts{};
    ICForEachActiveIndex<T>(
        cls, n_a, [&](std::size_t mu, std::size_t comp, std::size_t lin) {
          comp_of[mu] = as<std::uint8_t>(comp);
          lin_of[mu] = lin;
          local_of[mu] = comp_counts[comp]++;
        });
    auto* dst_ptr = dst.Storage().data() + dst.Origin();
    const auto row_stride = dst.strides()[0];
    if (use_sym) {
      std::array<std::array<std::uint16_t, kFastDim>, 8> nu_by_ir{};
      std::array<std::size_t, 8> nu_cnt{};
      for (std::size_t nu = 0; nu < d; ++nu) {
        const auto ir = op_irreps[nu];
        nu_by_ir[ir][nu_cnt[ir]++] = as<std::uint16_t>(nu);
      }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (d >= 128)
#endif
      for (std::size_t mu = 0; mu < d; ++mu) {
        const auto need_ir = sym->Multiply(op_irreps[mu], ir_shift);
        const auto n_nu = nu_cnt[need_ir];
        if (n_nu == 0) {
          continue;
        }
        const auto* nus = nu_by_ir[need_ir].data();
        const auto bc = comp_of[mu];
        const auto blin = lin_of[mu];
        const auto bloc = local_of[mu];
        auto* row = dst_ptr + as<std::ptrdiff_t>(mu) * row_stride;
        for (std::size_t idx = 0; idx < n_nu; ++idx) {
          const std::size_t nu = nus[idx];
          const auto& bv = bviews[bc][comp_of[nu]];
          if (!bv.active) {
            continue;
          }
          if (bv.canonical) {
            row[nu] = bv.data[bloc * bv.ksz + local_of[nu]];
          } else {
            const auto flat = blin * bv.ksz + lin_of[nu];
            row[nu] = bv.contig ? bv.data[flat]
                                : bv.view->Read(bv.view->LinearOffset(flat));
          }
        }
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (d >= 128)
#endif
    for (std::size_t mu = 0; mu < d; ++mu) {
      const auto bc = comp_of[mu];
      const auto blin = lin_of[mu];
      const auto bloc = local_of[mu];
      auto* row = dst_ptr + as<std::ptrdiff_t>(mu) * row_stride;
      for (std::size_t nu = 0; nu < d; ++nu) {
        const auto& bv = bviews[bc][comp_of[nu]];
        if (!bv.active) {
          continue;
        }
        if (bv.canonical) {
          row[nu] = bv.data[bloc * bv.ksz + local_of[nu]];
        } else {
          const auto flat = blin * bv.ksz + lin_of[nu];
          row[nu] = bv.contig ? bv.data[flat]
                              : bv.view->Read(bv.view->LinearOffset(flat));
        }
      }
    }
    return;
  }

  std::array<std::size_t, kMaxComp> bcnt{};
  ICForEachActiveIndex<T>(
      cls, n_a, [&](std::size_t mu, std::size_t bc, std::size_t blin) {
        const auto bloc = bcnt[bc]++;
        const auto need_ir =
            use_sym ? sym->Multiply(op_irreps[mu], ir_shift) : std::uint8_t{0};
        std::array<std::size_t, kMaxComp> kcnt{};
        ICForEachActiveIndex<T>(
            cls, n_a, [&](std::size_t nu, std::size_t kc, std::size_t klin) {
              const auto kloc = kcnt[kc]++;
              if (use_sym && op_irreps[nu] != need_ir) {
                return;
              }
              const auto& bv = bviews[bc][kc];
              if (!bv.active) {
                return;
              }
              if (bv.canonical) {
                dst.At({mu, nu}) = bv.data[bloc * bv.ksz + kloc];
              } else {
                const auto flat = blin * bv.ksz + klin;
                dst.At({mu, nu}) =
                    bv.contig ? bv.data[flat]
                              : bv.view->Read(bv.view->LinearOffset(flat));
              }
            });
      });
}

// ============================================================================
// Exact Channel <-> Class Scatter/Gather (Adjoint Pair P and P†)
// ============================================================================
// Scatter: amp_channels[ch] += P * class_vec (where class_vec has shape
//   [n_tuples, d_act]).
// Gather:  class_out[t, mu] += (P† * sigma_channels)[t, mu].
// Notice: Gather applied to RHS channel tensors produces exact packed source
// vectors B[t, mu] = <Psi_B | O_{cls,t,mu}† (H - E_closed) | Psi_A>!

template <LapackScalar T, bool kScatter, class ChannelViews, class ClassArray>
void ICMapClassChannelsImpl(std::size_t cls,
                            std::span<const ICExternalTuple> tuples,
                            const ICSpaceDimensions& dims,
                            ChannelViews& ch_views, ClassArray& cls_arr) {
  const auto ni = dims.n_inactive, na = dims.n_active, ne = dims.n_external;
  bool dense = false;
  if constexpr (!kScatter) {
    dense = std::ranges::all_of(
        ch_views, [](const auto& v) { return !v || v->IsContiguous(); });
  }
  auto touch = [&](std::size_t ch, std::size_t lin, std::size_t t,
                   std::size_t mu, double scale) {
    const auto weight = as<ArrayReal<T>>(scale);
    if constexpr (kScatter) {
      ch_views[ch][lin] += weight * cls_arr.At({t, mu});
    } else {
      if (!ch_views[ch].has_value()) {
        return;
      }
      const auto& v = *ch_views[ch];
      ArrayRequire(lin < v.Size(), ArrayErrorCode::kBounds);
      cls_arr.At({t, mu}) += weight * v.Read(dense ? as<std::ptrdiff_t>(lin)
                                                   : v.LinearOffset(lin));
    }
  };

  if constexpr (!std::same_as<T, double>) {
    const auto sec = as<ICSector>(cls);
    for (std::size_t t = 0; t < tuples.size(); ++t) {
      const auto& idx = tuples[t].idx;
      switch (sec) {
        case ICSector::kCCVV: {
          const auto i = idx[0], j = idx[1], r = idx[2], s = idx[3];
          touch(0, ((i * ni + j) * ne + r) * ne + s, t, 0, 1.0);
          break;
        }
        case ICSector::kCAVV: {
          const auto i = idx[0], r = idx[1], s = idx[2];
          for (std::size_t a = 0; a < na; ++a) {
            touch(1, ((i * na + a) * ne + r) * ne + s, t, a, 1.0);
          }
          break;
        }
        case ICSector::kCCAV: {
          const auto i = idx[0], j = idx[1], r = idx[2];
          for (std::size_t a = 0; a < na; ++a) {
            touch(2, ((i * ni + j) * na + a) * ne + r, t, a, 1.0);
          }
          break;
        }
        case ICSector::kAAVV: {
          const auto r = idx[0], s = idx[1];
          std::size_t mu = 0;
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = a + 1; b < na; ++b, ++mu) {
              touch(3, ((a * na + b) * ne + r) * ne + s, t, mu, 1.0);
            }
          }
          break;
        }
        case ICSector::kCCAA: {
          const auto i = idx[0], j = idx[1];
          std::size_t mu = 0;
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = a + 1; b < na; ++b, ++mu) {
              touch(4, ((i * ni + j) * na + a) * na + b, t, mu, 1.0);
            }
          }
          break;
        }
        case ICSector::kCAAV: {
          const auto i = idx[0], r = idx[1];
          touch(5, i * ne + r, t, 0, 1.0);
          std::size_t mu = 1;
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = 0; b < na; ++b, ++mu) {
              touch(6, ((i * na + a) * na + b) * ne + r, t, mu, 1.0);
            }
          }
          break;
        }
        case ICSector::kAAAV: {
          const auto r = idx[0];
          std::size_t mu = 0;
          for (std::size_t a = 0; a < na; ++a, ++mu) {
            touch(7, a * ne + r, t, mu, 1.0);
          }
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = 0; b < na; ++b) {
              for (std::size_t c = b + 1; c < na; ++c, ++mu) {
                touch(8, ((a * na + b) * na + c) * ne + r, t, mu, 1.0);
              }
            }
          }
          break;
        }
        case ICSector::kCAAA: {
          const auto i = idx[0];
          std::size_t mu = 0;
          for (std::size_t a = 0; a < na; ++a, ++mu) {
            touch(9, i * na + a, t, mu, 1.0);
          }
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = a + 1; b < na; ++b) {
              for (std::size_t c = 0; c < na; ++c, ++mu) {
                touch(10, ((i * na + a) * na + b) * na + c, t, mu, 1.0);
              }
            }
          }
          break;
        }
        default:
          break;
      }
    }
  } else {
    const auto fam = as<ICScalarFamily>(cls);
    for (std::size_t t = 0; t < tuples.size(); ++t) {
      const auto& idx = tuples[t].idx;
      const double sc = tuples[t].pair_scale;
      switch (fam) {
        case ICScalarFamily::kCCVVPlus:
        case ICScalarFamily::kCCVVMinus: {
          const double sgn = (fam == ICScalarFamily::kCCVVPlus) ? 1.0 : -1.0;
          const auto i = idx[0], j = idx[1], r = idx[2], s = idx[3];
          touch(0, ((i * ni + j) * ne + r) * ne + s, t, 0, sc);
          touch(0, ((i * ni + j) * ne + s) * ne + r, t, 0, sgn * sc);
          break;
        }
        case ICScalarFamily::kCAVVPlus:
        case ICScalarFamily::kCAVVMinus: {
          const double sgn = (fam == ICScalarFamily::kCAVVPlus) ? 1.0 : -1.0;
          const auto i = idx[0], r = idx[1], s = idx[2];
          for (std::size_t a = 0; a < na; ++a) {
            touch(1, ((i * na + a) * ne + r) * ne + s, t, a, sc);
            touch(1, ((i * na + a) * ne + s) * ne + r, t, a, sgn * sc);
          }
          break;
        }
        case ICScalarFamily::kCCAVPlus:
        case ICScalarFamily::kCCAVMinus: {
          const double sgn = (fam == ICScalarFamily::kCCAVPlus) ? 1.0 : -1.0;
          const auto i = idx[0], j = idx[1], r = idx[2];
          for (std::size_t a = 0; a < na; ++a) {
            touch(2, ((i * ni + j) * na + a) * ne + r, t, a, sc);
            touch(2, ((j * ni + i) * na + a) * ne + r, t, a, sgn * sc);
          }
          break;
        }
        case ICScalarFamily::kAAVVPlus: {
          const auto r = idx[0], s = idx[1];
          std::size_t mu = 0;
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = a; b < na; ++b, ++mu) {
              touch(3, ((a * na + b) * ne + r) * ne + s, t, mu, sc);
              touch(3, ((a * na + b) * ne + s) * ne + r, t, mu, sc);
            }
          }
          break;
        }
        case ICScalarFamily::kAAVVMinus: {
          const auto r = idx[0], s = idx[1];
          std::size_t mu = 0;
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = a + 1; b < na; ++b, ++mu) {
              touch(3, ((a * na + b) * ne + r) * ne + s, t, mu, sc);
              touch(3, ((a * na + b) * ne + s) * ne + r, t, mu, -sc);
            }
          }
          break;
        }
        case ICScalarFamily::kCCAAPlus: {
          const auto i = idx[0], j = idx[1];
          std::size_t mu = 0;
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = a; b < na; ++b, ++mu) {
              touch(4, ((i * ni + j) * na + a) * na + b, t, mu, sc);
              touch(4, ((j * ni + i) * na + a) * na + b, t, mu, sc);
            }
          }
          break;
        }
        case ICScalarFamily::kCCAAMinus: {
          const auto i = idx[0], j = idx[1];
          std::size_t mu = 0;
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = a + 1; b < na; ++b, ++mu) {
              touch(4, ((i * ni + j) * na + a) * na + b, t, mu, sc);
              touch(4, ((j * ni + i) * na + a) * na + b, t, mu, -sc);
            }
          }
          break;
        }
        case ICScalarFamily::kCAAV: {
          const auto i = idx[0], r = idx[1];
          touch(5, i * ne + r, t, 0, 1.0);
          std::size_t mu = 1;
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = 0; b < na; ++b, ++mu) {
              touch(6, ((i * na + a) * na + b) * ne + r, t, mu, 1.0);
            }
          }
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = 0; b < na; ++b, ++mu) {
              touch(7, ((i * na + a) * na + b) * ne + r, t, mu, 1.0);
            }
          }
          break;
        }
        case ICScalarFamily::kAAAV: {
          const auto r = idx[0];
          std::size_t mu = 0;
          for (std::size_t a = 0; a < na; ++a, ++mu) {
            touch(8, a * ne + r, t, mu, 1.0);
          }
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = 0; b < na; ++b) {
              for (std::size_t c = 0; c < na; ++c, ++mu) {
                touch(9, ((a * na + b) * na + c) * ne + r, t, mu, 1.0);
              }
            }
          }
          break;
        }
        case ICScalarFamily::kCAAA: {
          const auto i = idx[0];
          std::size_t mu = 0;
          for (std::size_t a = 0; a < na; ++a, ++mu) {
            touch(10, i * na + a, t, mu, 1.0);
          }
          for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = 0; b < na; ++b) {
              for (std::size_t c = 0; c < na; ++c, ++mu) {
                touch(11, ((i * na + a) * na + b) * na + c, t, mu, 1.0);
              }
            }
          }
          break;
        }
      }
    }
  }
}

template <LapackScalar T>
void ICScatterClassToChannels(std::size_t cls,
                              std::span<const ICExternalTuple> tuples,
                              const ICSpaceDimensions& dims,
                              NDArray<const T, 2> class_vec,
                              std::span<std::span<T>> ch_buffers) {
  ICMapClassChannelsImpl<T, true>(cls, tuples, dims, ch_buffers, class_vec);
}

template <LapackScalar T>
void ICGatherChannelsToClass(
    std::size_t cls, std::span<const ICExternalTuple> tuples,
    const ICSpaceDimensions& dims,
    std::span<const std::optional<NDArray<const T>>> ch_views,
    NDArray<T, 2> class_out) {
  ICMapClassChannelsImpl<T, false>(cls, tuples, dims, ch_views, class_out);
}

// ============================================================================
// Exact SC-NEVPT2 / QD-SC-NEVPT2 Perturber Integral Vector h(cls, tuple)
// ============================================================================
// Returns coefficients h[mu] such that the exact projected perturber is
//   P_tuple H |Psi> = sum_mu h[mu] O_{cls, tuple, mu} |Psi>.
// For scalar +/- paired classes, the complete perturber on external occupancy
// tuple is sum_{sign in +,-} sum_mu h^{sign}[mu] O^{sign}_{tuple, mu} |Psi>.

template <LapackScalar T>
void ICFillSCPerturberCoeffInto(std::size_t cls, const ICExternalTuple& tup,
                                const ICMOIntegrals<T>& ints,
                                std::span<T> out) {
  const auto na = ints.dims.n_active;
  ArrayRequire(out.size() == ICClassActiveDim<T>(cls, na),
               ArrayErrorCode::kShape);
  std::ranges::fill(out, T{});
  const auto& idx = tup.idx;
  const auto inactive = MROrbitalDomain::kInactive;
  const auto active = MROrbitalDomain::kActive;
  const auto external = MROrbitalDomain::kExternal;

  if constexpr (!std::same_as<T, double>) {
    switch (as<ICSector>(cls)) {
      case ICSector::kCCVV: {
        const auto v = ints.ERIBlock(external, external, inactive, inactive);
        out[0] = v.At({idx[2], idx[3], idx[0], idx[1]});
        break;
      }
      case ICSector::kCAVV: {
        const auto v = ints.ERIBlock(external, external, inactive, active);
        for (std::size_t a = 0; a < na; ++a) {
          out[a] = v.At({idx[1], idx[2], idx[0], a});
        }
        break;
      }
      case ICSector::kCCAV: {
        const auto v = ints.ERIBlock(external, active, inactive, inactive);
        for (std::size_t a = 0; a < na; ++a) {
          out[a] = v.At({idx[2], a, idx[0], idx[1]});
        }
        break;
      }
      case ICSector::kAAVV: {
        const auto v = ints.ERIBlock(external, external, active, active);
        std::size_t mu = 0;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b, ++mu) {
            out[mu] = v.At({idx[0], idx[1], a, b});
          }
        }
        break;
      }
      case ICSector::kCCAA: {
        const auto v = ints.ERIBlock(active, active, inactive, inactive);
        std::size_t mu = 0;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b, ++mu) {
            out[mu] = v.At({a, b, idx[0], idx[1]});
          }
        }
        break;
      }
      case ICSector::kCAAV: {
        const auto fc = ints.OneBodyBlock(external, inactive);
        const auto v = ints.ERIBlock(external, active, inactive, active);
        out[0] = fc.At({idx[1], idx[0]});
        std::size_t mu = 1;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b, ++mu) {
            out[mu] = v.At({idx[1], a, idx[0], b});
          }
        }
        break;
      }
      case ICSector::kAAAV: {
        const auto fc = ints.OneBodyBlock(external, active);
        const auto v = ints.ERIBlock(external, active, active, active);
        std::size_t mu = 0;
        for (std::size_t a = 0; a < na; ++a, ++mu) {
          out[mu] = fc.At({idx[0], a});
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            for (std::size_t c = b + 1; c < na; ++c, ++mu) {
              out[mu] = v.At({idx[0], a, b, c});
            }
          }
        }
        break;
      }
      case ICSector::kCAAA: {
        const auto fc = ints.OneBodyBlock(active, inactive);
        const auto v = ints.ERIBlock(active, active, inactive, active);
        std::size_t mu = 0;
        for (std::size_t a = 0; a < na; ++a, ++mu) {
          out[mu] = fc.At({a, idx[0]});
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b) {
            for (std::size_t c = 0; c < na; ++c, ++mu) {
              out[mu] = v.At({a, b, idx[0], c});
            }
          }
        }
        break;
      }
      default:
        break;
    }
  } else {
    // Scalar chemists' (pq|rs) projection onto our 13 normalized +/- families.
    // Recall O^+ = N^+ (O_1 + O_2), O^- = 1/2 (O_1 - O_2).
    // For c1 O_1 + c2 O_2 = h^+ O^+ + h^- O^-:
    //   When distinct (O_1 != O_2): h^+ = (c1 + c2) / (2 N^+), h^- = (c1 - c2).
    //   When equal (O_1 == O_2, only + exists): c_tot O_1 = h^+ (2 N^+ O_1)
    //     -> h^+ = c_tot / (2 N^+).
    const double sc = tup.pair_scale;
    switch (as<ICScalarFamily>(cls)) {
      case ICScalarFamily::kCCVVPlus: {
        const auto g = ints.ERIBlock(external, inactive, external, inactive);
        const auto i = idx[0], j = idx[1], r = idx[2], s = idx[3];
        if (i == j && r == s) {
          out[0] = 0.5 * g.At({r, i, r, i}) / (2.0 * sc);
        } else if (i == j || r == s) {
          out[0] = g.At({r, i, s, j}) / (2.0 * sc);
        } else {
          out[0] = (g.At({r, i, s, j}) + g.At({s, i, r, j})) / (2.0 * sc);
        }
        break;
      }
      case ICScalarFamily::kCCVVMinus: {
        const auto g = ints.ERIBlock(external, inactive, external, inactive);
        const auto i = idx[0], j = idx[1], r = idx[2], s = idx[3];
        out[0] = g.At({r, i, s, j}) - g.At({s, i, r, j});
        break;
      }
      case ICScalarFamily::kCAVVPlus: {
        const auto g = ints.ERIBlock(external, inactive, external, active);
        const auto i = idx[0], r = idx[1], s = idx[2];
        for (std::size_t a = 0; a < na; ++a) {
          if (r == s) {
            out[a] = g.At({r, i, r, a}) / (2.0 * sc);
          } else {
            out[a] = (g.At({r, i, s, a}) + g.At({s, i, r, a})) / (2.0 * sc);
          }
        }
        break;
      }
      case ICScalarFamily::kCAVVMinus: {
        const auto g = ints.ERIBlock(external, inactive, external, active);
        const auto i = idx[0], r = idx[1], s = idx[2];
        for (std::size_t a = 0; a < na; ++a) {
          out[a] = g.At({r, i, s, a}) - g.At({s, i, r, a});
        }
        break;
      }
      case ICScalarFamily::kCCAVPlus: {
        const auto g = ints.ERIBlock(external, inactive, active, inactive);
        const auto i = idx[0], j = idx[1], r = idx[2];
        for (std::size_t a = 0; a < na; ++a) {
          if (i == j) {
            out[a] = g.At({r, i, a, i}) / (2.0 * sc);
          } else {
            out[a] = (g.At({r, j, a, i}) + g.At({r, i, a, j})) / (2.0 * sc);
          }
        }
        break;
      }
      case ICScalarFamily::kCCAVMinus: {
        const auto g = ints.ERIBlock(external, inactive, active, inactive);
        const auto i = idx[0], j = idx[1], r = idx[2];
        for (std::size_t a = 0; a < na; ++a) {
          out[a] = g.At({r, j, a, i}) - g.At({r, i, a, j});
        }
        break;
      }
      case ICScalarFamily::kAAVVPlus: {
        const auto g = ints.ERIBlock(external, active, external, active);
        const auto r = idx[0], s = idx[1];
        // H has 1/2 sum_{a,b} [(rb|sa) E_{rb} E_{sa} + (sb|ra) E_{sb} E_{ra}]
        // for r<s, or 1/2 sum_{a,b} (rb|ra) E_{rb} E_{ra} for r==s. Summed over
        // a <= b: off-diagonal a < b collects both (a,b) and (b,a)!
        std::size_t mu = 0;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a; b < na; ++b, ++mu) {
            const double mult = (a == b) ? 0.5 : 1.0;
            if (r == s) {
              out[mu] = mult * g.At({r, b, r, a}) / (2.0 * sc);
            } else {
              out[mu] =
                  mult * (g.At({r, b, s, a}) + g.At({s, b, r, a})) / (2.0 * sc);
            }
          }
        }
        break;
      }
      case ICScalarFamily::kAAVVMinus: {
        const auto g = ints.ERIBlock(external, active, external, active);
        const auto r = idx[0], s = idx[1];
        std::size_t mu = 0;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b, ++mu) {
            out[mu] = g.At({r, b, s, a}) - g.At({s, b, r, a});
          }
        }
        break;
      }
      case ICScalarFamily::kCCAAPlus: {
        const auto g = ints.ERIBlock(active, inactive, active, inactive);
        const auto i = idx[0], j = idx[1];
        std::size_t mu = 0;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a; b < na; ++b, ++mu) {
            const double mult = (a == b) ? 0.5 : 1.0;
            if (i == j) {
              out[mu] = mult * g.At({b, i, a, i}) / (2.0 * sc);
            } else {
              out[mu] =
                  mult * (g.At({b, i, a, j}) + g.At({b, j, a, i})) / (2.0 * sc);
            }
          }
        }
        break;
      }
      case ICScalarFamily::kCCAAMinus: {
        const auto g = ints.ERIBlock(active, inactive, active, inactive);
        const auto i = idx[0], j = idx[1];
        std::size_t mu = 0;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = a + 1; b < na; ++b, ++mu) {
            out[mu] = g.At({b, i, a, j}) - g.At({b, j, a, i});
          }
        }
        break;
      }
      case ICScalarFamily::kCAAV: {
        const auto fc = ints.OneBodyBlock(external, inactive);
        const auto g1 = ints.ERIBlock(external, inactive, active, active);
        const auto g2 = ints.ERIBlock(active, inactive, external, active);
        const auto i = idx[0], r = idx[1];
        out[0] = fc.At({r, i});
        std::size_t mu = 1;
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b, ++mu) {
            out[mu] = g1.At({r, i, a, b});
          }
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b, ++mu) {
            out[mu] = g2.At({a, i, r, b});
          }
        }
        break;
      }
      case ICScalarFamily::kAAAV: {
        const auto fc = ints.OneBodyBlock(external, active);
        const auto g = ints.ERIBlock(external, active, active, active);
        const auto r = idx[0];
        std::size_t mu = 0;
        for (std::size_t a = 0; a < na; ++a, ++mu) {
          double v = fc.At({r, a});
          for (std::size_t b = 0; b < na; ++b) {
            v -= g.At({r, b, b, a});
          }
          out[mu] = v;
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            for (std::size_t c = 0; c < na; ++c, ++mu) {
              out[mu] = g.At({r, b, a, c});
            }
          }
        }
        break;
      }
      case ICScalarFamily::kCAAA: {
        const auto fc = ints.OneBodyBlock(active, inactive);
        const auto g = ints.ERIBlock(active, inactive, active, active);
        const auto i = idx[0];
        std::size_t mu = 0;
        for (std::size_t a = 0; a < na; ++a, ++mu) {
          out[mu] = fc.At({a, i});
        }
        for (std::size_t a = 0; a < na; ++a) {
          for (std::size_t b = 0; b < na; ++b) {
            for (std::size_t c = 0; c < na; ++c, ++mu) {
              out[mu] = g.At({b, i, a, c});
            }
          }
        }
        break;
      }
    }
  }
}

// ============================================================================
// Prepared Active Matrices & Packed Sources Across Model States
// ============================================================================

template <ICClassSelection selection = ICClassSelection::kAll>
struct ICPrepareFlags {
  bool need_metric = true;
  bool need_dyall = false;
  bool dyall_diagonal_only = false;  // SC/QD-SC only need diagonal K^{II}
  bool need_active_fock = false;
  bool need_rhs = true;
  std::size_t max_rdm_rank = selection == ICClassSelection::kAll ? 4UZ : 3UZ;
  std::optional<ICRDMStorageLayout> rdm_layout = std::nullopt;
  bool zero_copy_adjoint = true;
  bool stream_active_matrices = false;
  // Maximum concurrent outer pair workers (0 = auto budget-admitted, 1 = serial
  // outer loop with full inner threading).
  std::size_t max_pair_workers = 0;
  // Explicit budget available for concurrent pair workers (0 = conservative).
  std::size_t pair_parallel_budget_bytes = 0;
  // Bounded cross-step packed-operand cache per runner (0 = disabled).
  std::size_t operand_cache_bytes = 0;
  // Enable canonical output execution & single-writer packed intermediates.
  bool use_canonical_outputs = true;
  // Enable Abelian point-group / double-group symmetry block lowering in RDM,
  // Wick execution, and active-block assembly.
  bool use_symmetry_blocking = true;
  // Audited relativistic Kramers / time-reversal covariance policy.
  ICTimeReversalPolicy time_reversal = ICTimeReversalPolicy::kAuto;
  bool close_scalar_particle_traces = false;
};

// Estimate one spinor pair worker's rank-six active intermediates.
constexpr std::size_t ICSpinorActiveWorkerBytes(std::size_t na, bool metric,
                                                bool dyall, bool active_fock) {
  const auto n2 = ArrayMultiply(na, na);
  const auto n6 = ArrayMultiply(ArrayMultiply(n2, n2), n2);
  const auto slots =
      (metric ? 5UZ : 0UZ) + (dyall ? 10UZ : 0UZ) + (active_fock ? 5UZ : 0UZ);
  return ArrayMultiply(ArrayMultiply(slots, n6), sizeof(std::complex<double>));
}

struct ICPrepareProfile {
  double rdm_seconds = 0.0;
  double rdm_adjoint_seconds = 0.0;
  double wick_plan_seconds = 0.0;
  double wick_exec_seconds = 0.0;
  double wick_metric_seconds = 0.0;
  double wick_dyall_seconds = 0.0;
  double wick_fock_seconds = 0.0;
  double wick_rhs_seconds = 0.0;
  double assemble_seconds = 0.0;
  double restore_seconds = 0.0;
  std::size_t rdm_calls = 0;
  std::size_t rdm_peak_bytes = 0;
  std::size_t pair_workers_used = 1;
  bool tr_rdm_dedup_used = false;
  bool tr_operator_reuse_used = false;
};

template <LapackScalar T>
struct ICPreparedClass {
  std::size_t cls = 0;
  std::size_t n_model = 0;
  std::size_t d_act = 0;
  std::size_t n_tuples = 0;
  Buffer<T> metric;      // [n_model * d_act, n_model * d_act]
  Buffer<T> dyall_diag;  // [n_model, d_act, d_act] when dyall_diagonal_only
  Buffer<T>
      dyall_active;       // [n_model * d_act, n_model * d_act] <I|O† H_act O|J>
  Buffer<T> active_fock;  // [n_model * d_act, n_model * d_act] <I|O† F_AA O|J>
  Buffer<T> source;       // [n_tuples, n_model * d_act, n_model]
  double metric_herm_defect = 0.0;
  double dyall_adjoint_defect = 0.0;
  double dyall_restoration_defect = 0.0;
  double active_fock_herm_defect = 0.0;

  std::size_t TotalActDim() const noexcept {
    return n_model * d_act;
  }
};

template <LapackScalar T>
struct ICPreparedBundle {
  static constexpr std::size_t kClasses = ICClassCount<T>();
  ICClassSelection class_selection = ICClassSelection::kAll;
  std::size_t n_model = 0;
  std::size_t ensemble_size = 0;
  Buffer<std::size_t> model_root_ids;  // [n_model] original SA root IDs
  ICSymmetryInfo symmetry;
  Buffer<std::uint8_t> state_irreps;  // [n_model]
  bool has_state_symmetry = false;
  Buffer<T> active_h_ref;  // [n_model, n_model] = h_ref - e_closed * I
  Buffer<T> h_ref;         // [n_model, n_model]
  std::array<ICPreparedClass<T>, kClasses> classes;
  ICPrepareProfile profile{};
};

template <LapackScalar T, ICClassSelection selection>
void ICRestoreActiveClass(ICPreparedBundle<T>& bundle, std::size_t c,
                          const ICPrepareFlags<selection>& flags) {
  const auto n_m = bundle.n_model;
  auto& blk = bundle.classes[c];
  const auto md = blk.TotalActDim();
  if (md == 0) {
    return;
  }
  auto herm_defect = [&](const Buffer<T>& m) {
    double err = 0.0;
    const auto* data = m.Span().data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : err) if (md >= 128)
#endif
    for (std::size_t i = 0; i < md; ++i) {
      for (std::size_t j = i; j < md; ++j) {
        err = std::max(
            err, std::abs(data[i * md + j] - ArrayConjugate(data[j * md + i])));
      }
    }
    return err;
  };
  if (flags.need_metric) {
    blk.metric_herm_defect = herm_defect(blk.metric);
  }
  if (flags.need_active_fock) {
    blk.active_fock_herm_defect = herm_defect(blk.active_fock);
  }
  if (flags.need_dyall && !flags.dyall_diagonal_only && flags.need_metric) {
    // Restore F_D in-place blockwise by (bi <= kj) with contiguous nu loops
    // and OpenMP parallelism over mu.
    const auto d = blk.d_act;
    const auto* s_ptr = blk.metric.Span().data();
    auto* f_ptr = blk.dyall_active.Span().data();
    const auto* h_ptr = bundle.active_h_ref.Span().data();
    double rest_err = 0.0;
    for (std::size_t bi = 0; bi < n_m; ++bi) {
      for (std::size_t kj = bi; kj < n_m; ++kj) {
        const bool diag_tile = (bi == kj);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : rest_err) if (d >= 64)
#endif
        for (std::size_t mu = 0; mu < d; ++mu) {
          const std::size_t row = bi * d + mu;
          const std::size_t nu_start = diag_tile ? mu : 0UZ;
          for (std::size_t nu = nu_start; nu < d; ++nu) {
            const std::size_t col = kj * d + nu;
            const T r_val = f_ptr[row * md + col];
            const T l_val = ArrayConjugate(f_ptr[col * md + row]);
            T se{}, es{};
            for (std::size_t l = 0; l < n_m; ++l) {
              se += s_ptr[row * md + (l * d + nu)] * h_ptr[l * n_m + kj];
              es += h_ptr[bi * n_m + l] * s_ptr[(l * d + mu) * md + col];
            }
            const T f_r = r_val + se;
            const T f_l = l_val + es;
            rest_err = std::max(rest_err, std::abs(f_r - f_l));
            const T fd = T{0.5} * (f_r + f_l);
            f_ptr[row * md + col] = fd;
            if (row != col) {
              f_ptr[col * md + row] = ArrayConjugate(fd);
            }
          }
        }
      }
    }
    blk.dyall_restoration_defect = rest_err;
    blk.dyall_adjoint_defect = herm_defect(blk.dyall_active);
  }
}

// Prepare active metric / Dyall / active Fock / packed RHS across all model
// states in `ref`. Each worker generates one transition representative at
// a time. An optional store retains the requested ranks for iterative actions.
template <LapackScalar T, ICClassSelection selection,
          class Store = std::nullptr_t>
ICPreparedBundle<T> ICPrepareBundle(
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    const ICPrepareFlags<selection>& flags, std::span<const double> eps_i,
    std::span<const double> eps_e, Allocator allocator,
    ExecutionContext* context = nullptr,
    std::size_t workspace_limit = 512UZ * 1024 * 1024, Store* store = nullptr) {
  constexpr bool kSpinor = !std::same_as<T, double>;
  constexpr std::size_t kClasses = ICClassCount<T>(selection);
  constexpr std::size_t kChannels = ICChannelCount<T>();
  const auto n_m = ref.n_states;
  const auto na = ints.dims.n_active;
  ArrayRequire(n_m > 0 && na == ref.n_active, ArrayErrorCode::kShape);

  ICPreparedBundle<T> bundle;
  bundle.class_selection = selection;
  bundle.n_model = n_m;
  bundle.ensemble_size = ref.ensemble_size > 0 ? ref.ensemble_size : n_m;
  bundle.model_root_ids = AllocateSolverBuffer<std::size_t>(allocator, n_m);
  for (std::size_t i = 0; i < n_m; ++i) {
    bundle.model_root_ids.Span()[i] =
        (ref.model_root_ids.Size() == n_m) ? ref.model_root_ids.Span()[i] : i;
  }
  bundle.symmetry = ints.symmetry.Clone(allocator);
  bundle.has_state_symmetry =
      ref.has_state_symmetry && ref.state_irreps.Size() == n_m &&
      bundle.symmetry.IsNontrivial() &&
      bundle.symmetry.mo_irreps.Size() == ints.dims.Total();
  bundle.state_irreps = AllocateSolverBuffer<std::uint8_t>(allocator, n_m);
  if (bundle.has_state_symmetry) {
    std::ranges::copy(ref.state_irreps.Span(),
                      bundle.state_irreps.Span().begin());
  } else {
    std::ranges::fill(bundle.state_irreps.Span(), std::uint8_t{0});
  }
  bundle.h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  bundle.active_h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(ref.h_ref.Span(), bundle.h_ref.Span().begin());
  for (std::size_t i = 0; i < n_m; ++i) {
    for (std::size_t j = 0; j < n_m; ++j) {
      T v = ref.h_ref.Span()[i * n_m + j];
      if (i == j) {
        v -= ints.e_closed;
      }
      bundle.active_h_ref.Span()[i * n_m + j] = v;
    }
  }

  PmrResource pmr(allocator);
  const auto all_tuples =
      [&]<std::size_t... classes>(std::index_sequence<classes...>) {
        return std::array{ICEnumerateExternalTuples<T>(classes, ints.dims,
                                                       eps_i, eps_e, &pmr)...};
      }(std::make_index_sequence<kClasses>{});

  bool stream_active = false;
  if constexpr (!std::same_as<Store, std::nullptr_t>) {
    if (store) {
      CollectivePhase(context, [&] {
        stream_active = store->PrepareClasses(flags, bundle, ints.dims);
      });
    }
  }
  for (std::size_t c = 0; c < kClasses; ++c) {
    auto& blk = bundle.classes[c];
    blk.cls = c;
    blk.n_model = n_m;
    blk.d_act = ICClassActiveDim<T>(c, na);
    blk.n_tuples = all_tuples[c].size();
    const auto md = ArrayMultiply(n_m, blk.d_act);
    if (!stream_active && flags.need_metric) {
      blk.metric = AllocateSolverBuffer<T>(allocator, ArrayMultiply(md, md));
      std::ranges::fill(blk.metric.Span(), T{});
    }
    if (!stream_active && flags.need_dyall) {
      if (flags.dyall_diagonal_only) {
        blk.dyall_diag =
            AllocateSolverBuffer<T>(allocator, n_m * blk.d_act * blk.d_act);
        std::ranges::fill(blk.dyall_diag.Span(), T{});
      } else {
        blk.dyall_active =
            AllocateSolverBuffer<T>(allocator, ArrayMultiply(md, md));
        std::ranges::fill(blk.dyall_active.Span(), T{});
      }
    }
    if (!stream_active && flags.need_active_fock) {
      blk.active_fock =
          AllocateSolverBuffer<T>(allocator, ArrayMultiply(md, md));
      std::ranges::fill(blk.active_fock.Span(), T{});
    }
    if (flags.need_rhs) {
      blk.source = AllocateSolverBuffer<T>(
          allocator, ArrayMultiply(blk.n_tuples, ArrayMultiply(md, n_m)));
      std::ranges::fill(blk.source.Span(), T{});
    }
  }

  const bool use_sym = flags.use_symmetry_blocking && bundle.has_state_symmetry;
  const ICSymmetryInfo* sym_ptr = use_sym ? &bundle.symmetry : nullptr;
  const auto active_irreps = use_sym ? bundle.symmetry.ActiveIrreps(ints.dims)
                                     : std::span<const std::uint8_t>{};
  std::array<Buffer<std::uint8_t>, kClasses> class_op_irreps{};
  if (use_sym) {
    for (std::size_t c = 0; c < kClasses; ++c) {
      const auto d = bundle.classes[c].d_act;
      class_op_irreps[c] = AllocateSolverBuffer<std::uint8_t>(allocator, d);
      ICActiveOperatorIrrepsInto<T>(c, active_irreps, bundle.symmetry,
                                    class_op_irreps[c].Span());
    }
  }

  // Helper to copy a single [d_act, d_act] tile's conjugate transpose into
  // (ket, bra) after direct in-place assembly of tile (bra, ket).
  auto mirror_tile_adjoint = [&](Buffer<T>& big, std::size_t c, std::size_t d,
                                 std::size_t b, std::size_t k) {
    if (b == k) {
      return;
    }
    const auto md = n_m * d;
    auto* data = big.Span().data();
    const auto b_off = b * d;
    const auto k_off = k * d;
    if (use_sym) {
      const auto op_ir = class_op_irreps[c].Span();
      const auto shift = bundle.symmetry.Multiply(
          bundle.state_irreps.Data()[b],
          bundle.symmetry.Dual(bundle.state_irreps.Data()[k]));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (d >= 128)
#endif
      for (std::size_t mu = 0; mu < d; ++mu) {
        const auto need = bundle.symmetry.Multiply(op_ir[mu], shift);
        const auto* src_row = data + (b_off + mu) * md + k_off;
        for (std::size_t nu = 0; nu < d; ++nu) {
          if (op_ir[nu] == need) {
            data[(k_off + nu) * md + (b_off + mu)] =
                ArrayConjugate(src_row[nu]);
          }
        }
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (d >= 128)
#endif
    for (std::size_t mu = 0; mu < d; ++mu) {
      const auto* src_row = data + (b_off + mu) * md + k_off;
      for (std::size_t nu = 0; nu < d; ++nu) {
        data[(k_off + nu) * md + (b_off + mu)] = ArrayConjugate(src_row[nu]);
      }
    }
  };

  using Programs = ICActivePrograms<T, selection>;
  using MetricData = typename Programs::MetricData;
  using MetricMeta = typename Programs::MetricMeta;
  using DyallData = typename Programs::DyallData;
  using DyallMeta = typename Programs::DyallMeta;
  using FockData = typename Programs::FockData;
  using FockMeta = typename Programs::FockMeta;
  using RHSData = typename Programs::RHSData;
  using RHSMeta = typename Programs::RHSMeta;
  const auto rank_for = [&](bool diagonal) {
    if constexpr (selection == ICClassSelection::kWithoutSemiInternal) {
      return std::max(
          {flags.need_metric ? MetricMeta::kMaxRDMRank : 0UZ,
           flags.need_rhs ? RHSMeta::kMaxRDMRank : 0UZ,
           flags.need_active_fock ? FockMeta::kMaxRDMRank : 0UZ,
           flags.need_dyall && (!flags.dyall_diagonal_only || diagonal)
               ? DyallMeta::kMaxRDMRank
               : 0UZ});
    } else {
      return flags.need_active_fock ||
                     (flags.need_dyall &&
                      (!flags.dyall_diagonal_only || diagonal))
                 ? flags.max_rdm_rank
                 : std::min(flags.max_rdm_rank, 3UZ);
    }
  };
  const auto max_rdm_rank = rank_for(true);
  ArrayRequire(
      max_rdm_rank <= flags.max_rdm_rank && max_rdm_rank <= ref.rdm_rank_limit,
      ArrayErrorCode::kLayout);

  {
    const auto rdm_layout = flags.rdm_layout.value_or(
        kSpinor ? ICRDMStorageLayout::kFullPacked : ICRDMStorageLayout::kDense);

    bool use_tr_rdm = false;
    bool use_tr_ops = false;
    ICTimeReversalAudit<T> tr_audit;
    if constexpr (kSpinor) {
      if (flags.time_reversal != ICTimeReversalPolicy::kOff) {
        tr_audit = ICAuditTimeReversal<T>(ints, ref, allocator);
        const bool rdm_layout_ok =
            (rdm_layout == ICRDMStorageLayout::kFullPacked);
        const bool ops_ok = tr_audit.derived_operator_valid &&
                            (!flags.need_rhs || rdm_layout_ok);
        const bool rdm_only_ok = tr_audit.rdm_pairing_valid && rdm_layout_ok;
        if (flags.time_reversal == ICTimeReversalPolicy::kForce) {
          ArrayRequire(ops_ok, ArrayErrorCode::kLayout);
          use_tr_rdm = true;
          use_tr_ops = true;
        } else if (flags.time_reversal == ICTimeReversalPolicy::kRdmOnly) {
          use_tr_rdm = rdm_only_ok;
          use_tr_ops = false;
        } else {
          if (ops_ok) {
            use_tr_rdm = true;
            use_tr_ops = true;
          } else if (rdm_only_ok && tr_audit.hamiltonian_tr_valid) {
            use_tr_rdm = true;
            use_tr_ops = false;
          }
        }
      }
    }
    // Streamed tiles use the audited partner RDM in its own orientation.
    // This preserves Kramers pairing without seeking into another tile.
    if (stream_active) {
      use_tr_ops = false;
    }
    bundle.profile.tr_rdm_dedup_used = use_tr_rdm;
    bundle.profile.tr_operator_reuse_used = use_tr_ops;

    std::array<Buffer<std::size_t>, kClasses> class_op_partner{};
    std::array<Buffer<T>, kClasses> class_op_phase{};
    if constexpr (kSpinor) {
      if (use_tr_ops) {
        for (std::size_t c = 0; c < kClasses; ++c) {
          const auto d = bundle.classes[c].d_act;
          class_op_partner[c] = AllocateSolverBuffer<std::size_t>(allocator, d);
          class_op_phase[c] = AllocateSolverBuffer<T>(allocator, d);
          ICActiveOperatorKramersMapInto<T>(
              c, na, ref.active_kramers_partners.Span(),
              ref.active_kramers_phases.Span(), class_op_partner[c].Span(),
              class_op_phase[c].Span());
        }
      }
    }

    auto transform_tile_tr = [&](Buffer<T>& big, std::size_t c, std::size_t d,
                                 std::size_t sb, std::size_t sk, std::size_t db,
                                 std::size_t dk, bool diag_store,
                                 bool mirror_adj) {
      if (d == 0) {
        return;
      }
      const T eta_bk = tr_audit.state_phase.Data()[sb] *
                       ArrayConjugate(tr_audit.state_phase.Data()[sk]);
      const auto* op_p = class_op_partner[c].Data();
      const auto* op_ph = class_op_phase[c].Data();
      auto* data = big.Span().data();
      if (diag_store) {
        const auto* src_p = data + sb * d * d;
        auto* dst_p = data + db * d * d;
        if (use_sym) {
          const auto op_ir = class_op_irreps[c].Span();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (d >= 128)
#endif
          for (std::size_t mu = 0; mu < d; ++mu) {
            const auto need = op_ir[mu];
            const auto bmu = op_p[mu];
            const T w_mu = eta_bk * op_ph[mu];
            const auto* srow = src_p + mu * d;
            auto* drow = dst_p + bmu * d;
            for (std::size_t nu = 0; nu < d; ++nu) {
              if (op_ir[nu] == need) {
                drow[op_p[nu]] =
                    w_mu * ArrayConjugate(op_ph[nu]) * ArrayConjugate(srow[nu]);
              }
            }
          }
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (d >= 128)
#endif
          for (std::size_t mu = 0; mu < d; ++mu) {
            const auto bmu = op_p[mu];
            const T w_mu = eta_bk * op_ph[mu];
            const auto* srow = src_p + mu * d;
            auto* drow = dst_p + bmu * d;
            for (std::size_t nu = 0; nu < d; ++nu) {
              drow[op_p[nu]] =
                  w_mu * ArrayConjugate(op_ph[nu]) * ArrayConjugate(srow[nu]);
            }
          }
        }
        return;
      }
      const auto md = n_m * d;
      const auto sb_off = sb * d, sk_off = sk * d;
      const auto db_off = db * d, dk_off = dk * d;
      if (use_sym) {
        const auto op_ir = class_op_irreps[c].Span();
        const auto shift = bundle.symmetry.Multiply(
            bundle.state_irreps.Data()[sb],
            bundle.symmetry.Dual(bundle.state_irreps.Data()[sk]));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (d >= 128)
#endif
        for (std::size_t mu = 0; mu < d; ++mu) {
          const auto need = bundle.symmetry.Multiply(op_ir[mu], shift);
          const auto bmu = op_p[mu];
          const T w_mu = eta_bk * op_ph[mu];
          const auto* srow = data + (sb_off + mu) * md + sk_off;
          auto* drow = data + (db_off + bmu) * md + dk_off;
          for (std::size_t nu = 0; nu < d; ++nu) {
            if (op_ir[nu] == need) {
              drow[op_p[nu]] =
                  w_mu * ArrayConjugate(op_ph[nu]) * ArrayConjugate(srow[nu]);
            }
          }
        }
      } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (d >= 128)
#endif
        for (std::size_t mu = 0; mu < d; ++mu) {
          const auto bmu = op_p[mu];
          const T w_mu = eta_bk * op_ph[mu];
          const auto* srow = data + (sb_off + mu) * md + sk_off;
          auto* drow = data + (db_off + bmu) * md + dk_off;
          for (std::size_t nu = 0; nu < d; ++nu) {
            drow[op_p[nu]] =
                w_mu * ArrayConjugate(op_ph[nu]) * ArrayConjugate(srow[nu]);
          }
        }
      }
      if (mirror_adj && db != dk) {
        mirror_tile_adjoint(big, c, d, db, dk);
      }
    };

    // Build load-balanced (b <= k) pair/orbit list (off-diagonal first, then
    // diagonal) and distribute owner-locally across MPI ranks so each unique
    // orbit is executed by exactly one rank!
    const std::size_t n_ranks = (context && context->Size() > 1)
                                    ? as<std::size_t>(context->Size())
                                    : 1UZ;
    const std::size_t my_rank = (context && context->Size() > 1)
                                    ? as<std::size_t>(context->Rank())
                                    : 0UZ;
    std::pmr::vector<std::pair<std::size_t, std::size_t>> pairs(&pmr);
    if (use_tr_rdm) {
      pairs = ICEnumerateKramersPairOrbits(n_m, tr_audit.state_partner.Span(),
                                           &pmr);
    } else {
      pairs.reserve(n_m * (n_m + 1) / 2);
      for (std::size_t b = 0; b < n_m; ++b) {
        for (std::size_t k = b + 1; k < n_m; ++k) {
          pairs.emplace_back(b, k);
        }
      }
      for (std::size_t b = 0; b < n_m; ++b) {
        pairs.emplace_back(b, b);
      }
    }
    std::pmr::vector<std::pair<std::size_t, std::size_t>> local_pairs(&pmr);
    local_pairs.reserve((pairs.size() + n_ranks - 1) / n_ranks);
    std::pmr::vector<int> owners(&pmr);
    if (ref.source) {
      owners.resize(pairs.size());
    }
    if (store && n_ranks > 1 && pairs.size() > n_ranks) {
      // An off-diagonal transition supplies two different Krylov actions.
      std::pmr::vector<std::size_t> work(n_ranks, 0, &pmr);
      for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto& pair = pairs[i];
        const auto [b, k] = pair;
        const auto owner = std::ranges::min_element(work);
        if (ref.source) {
          owners[i] = as<int>(owner - work.begin());
        }
        if (as<std::size_t>(owner - work.begin()) == my_rank) {
          local_pairs.push_back(pair);
        }
        std::size_t weight = b == k ? 1 : 2;
        if (use_tr_rdm) {
          const auto pb = tr_audit.state_partner.Data()[b];
          const auto pk = tr_audit.state_partner.Data()[k];
          if (!((pb == b && pk == k) || (pb == k && pk == b))) {
            weight *= 2;
          }
        }
        *owner += weight;
      }
    } else {
      for (std::size_t i = 0; i < owners.size(); ++i) {
        owners[i] = as<int>(i % n_ranks);
      }
      for (std::size_t i = my_rank; i < pairs.size(); i += n_ranks) {
        local_pairs.push_back(pairs[i]);
      }
    }

    if constexpr (!std::same_as<Store, std::nullptr_t>) {
      if (store) {
        CollectivePhase(context, [&] {
          for (const auto& [b, k] : local_pairs) {
            store->Register(b, k);
            if (use_tr_rdm) {
              const auto pb = tr_audit.state_partner.Data()[b];
              const auto pk = tr_audit.state_partner.Data()[k];
              if (!(pb == b && pk == k) && !(pb == k && pk == b)) {
                store->Register(pb, pk);
              }
            }
          }
          store->Prepare();
        });
      }
    }
    // Estimate per-worker Wick + RDM footprint for budget-admitted outer
    // parallelism across independent (b, k) pairs.
    const auto rdm_bytes = ICRDMPairBytes<T>(na, max_rdm_rank, rdm_layout);
    std::size_t per_worker_bytes = ArraySizeAdd(32UZ << 20, rdm_bytes);
    if constexpr (kSpinor) {
      const auto active = ICSpinorActiveWorkerBytes(
          na, flags.need_metric, flags.need_dyall, flags.need_active_fock);
      per_worker_bytes =
          ArraySizeAdd(per_worker_bytes, ArraySizeAdd(rdm_bytes, active));
    } else {
      per_worker_bytes = ArraySizeAdd(per_worker_bytes, 32UZ << 20);
    }
    per_worker_bytes =
        ArraySizeAdd(per_worker_bytes, flags.operand_cache_bytes);

    WickTaskTeamPlan team_plan{1, DefaultThreadLimit()};
    if (flags.max_pair_workers != 1 && local_pairs.size() > 1) {
      if (flags.max_pair_workers > 1) {
        team_plan = WickComputeOuterWorkers(
            local_pairs.size(), DefaultThreadLimit(), flags.max_pair_workers,
            flags.pair_parallel_budget_bytes > 0 ? per_worker_bytes : 0,
            flags.pair_parallel_budget_bytes);
      } else if (flags.pair_parallel_budget_bytes > 0 &&
                 per_worker_bytes <= 512UZ * 1024 * 1024) {
        // Auto outer pair parallelism activates only when per-worker working
        // sets are compact (<= 512 MiB) so multiple workers do not thrash L3 /
        // DRAM bandwidth or double peak RSS on huge rank-6 workspaces.
        team_plan = WickComputeOuterWorkers(
            local_pairs.size(), DefaultThreadLimit(), 0, per_worker_bytes,
            flags.pair_parallel_budget_bytes);
      }
    }
    if constexpr (!std::same_as<Store, std::nullptr_t>) {
      if (store && store->OnDisk()) {
        team_plan = {1, DefaultThreadLimit()};
      }
    }
    if (ref.source) {
      team_plan = {1, DefaultThreadLimit()};
    }
    bundle.profile.pair_workers_used = as<std::size_t>(team_plan.outer_workers);
    BudgetAllocator<true> safe_alloc_owner(allocator);
    Allocator worker_alloc = allocator;
    if (team_plan.outer_workers > 1) {
      worker_alloc = safe_alloc_owner.GetAllocator();
      if constexpr (!std::same_as<Store, std::nullptr_t>) {
        if (store) {
          worker_alloc = store->WorkerAllocator();
        }
      }
    }
    const auto retain = [&](std::size_t b, std::size_t k,
                            ICReferenceRDM<T>& rdm) {
      if constexpr (!std::same_as<Store, std::nullptr_t>) {
        if (store) {
          store->Save(b, k, rdm);
        }
      }
    };
    std::size_t retain_rank = 0;
    if constexpr (!std::same_as<Store, std::nullptr_t>) {
      if (store) {
        retain_rank = store->Degree();
      }
    }
    std::pmr::vector<ICPrepareProfile> worker_profs(
        as<std::size_t>(team_plan.outer_workers), &pmr);
    const auto needed_rank = [&](std::size_t b, std::size_t k) {
      return rank_for(b == k);
    };
    using Pair = std::pair<std::size_t, std::size_t>;
    const auto run_local_pairs = [&](std::span<const Pair> work_pairs,
                                     ICReferenceRDM<T>* prepared) {
      WickParallelForTasks(
          work_pairs.size(), team_plan,
          [&](int tid, int nteams, EinsumExecutionPolicy inner_policy,
              auto&& next_task) {
            const WickExecutionPolicy wpol{
                .einsum = inner_policy,
                .operand_cache_bytes =
                    flags.operand_cache_bytes / as<std::size_t>(nteams)};
            ICMRProgramRunner<T, MetricData> metric_runner;
            ICMRProgramRunner<T, DyallData> dyall_runner;
            ICMRProgramRunner<T, FockData> fock_runner;
            ICMRProgramRunner<T, RHSData> rhs_runner;
            constexpr auto kMetricCanon =
                ICActiveCanonicalOutputSpecs<T, MetricData, MetricMeta>();
            constexpr auto kDyallCanon =
                ICActiveCanonicalOutputSpecs<T, DyallData, DyallMeta>();
            constexpr auto kFockCanon =
                ICActiveCanonicalOutputSpecs<T, FockData, FockMeta>();
            const auto metric_canon =
                flags.use_canonical_outputs
                    ? std::span<
                          const WickCanonicalOutputSpec<MetricData::kRank>>(
                          kMetricCanon)
                    : std::span<
                          const WickCanonicalOutputSpec<MetricData::kRank>>{};
            const auto dyall_canon =
                flags.use_canonical_outputs
                    ? std::span<
                          const WickCanonicalOutputSpec<DyallData::kRank>>(
                          kDyallCanon)
                    : std::span<
                          const WickCanonicalOutputSpec<DyallData::kRank>>{};
            const auto fock_canon =
                flags.use_canonical_outputs
                    ? std::span<const WickCanonicalOutputSpec<FockData::kRank>>(
                          kFockCanon)
                    : std::span<
                          const WickCanonicalOutputSpec<FockData::kRank>>{};
            auto& lprof = worker_profs[as<std::size_t>(tid)];
            std::uint64_t rdm_epoch = 1;

            auto run_pair_active = [&](std::size_t b, std::size_t k,
                                       const ICReferenceRDM<T>& rdm,
                                       bool rdm_adjoint, bool do_metric,
                                       bool do_dyall, bool do_fock, bool do_rhs,
                                       std::uint64_t epoch) {
              const std::uint8_t bra_ir =
                  use_sym ? bundle.state_irreps.Data()[b] : std::uint8_t{0};
              const std::uint8_t ket_ir =
                  use_sym ? bundle.state_irreps.Data()[k] : std::uint8_t{0};
              const std::uint8_t rdm_sec =
                  use_sym ? bundle.symmetry.Multiply(
                                bra_ir, bundle.symmetry.Dual(ket_ir))
                          : std::uint8_t{0};
              const auto assemble =
                  [&]<class Meta>(const auto& ws, std::size_t c,
                                  Buffer<T>& buffer, bool metric, bool mirror) {
                    const auto d = bundle.classes[c].d_act,
                               md = ArrayMultiply(n_m, d);
                    const auto fill = [&](NDArray<T, 2> tile) {
                      ICAssembleActiveMatrixBlock<T, Meta>(
                          c, na, ws, tile, sym_ptr,
                          use_sym ? class_op_irreps[c].Span()
                                  : std::span<const std::uint8_t>{},
                          bra_ir, ket_ir, true);
                    };
                    if constexpr (!std::same_as<Store, std::nullptr_t>) {
                      if (stream_active) {
                        store->StoreClassTile(c, b, k, metric, mirror, fill);
                        return;
                      }
                    }
                    fill(NDArray<T, 2>(buffer.Span(), {d, d},
                                       {as<std::ptrdiff_t>(md), 1},
                                       (b * d) * md + k * d));
                    if (mirror) {
                      mirror_tile_adjoint(buffer, c, d, b, k);
                    }
                  };
              if (do_metric) {
                const Timer<> t_prog;
                metric_runner.Run(
                    ints, rdm, {}, worker_alloc, workspace_limit,
                    [&](const auto& ws) {
                      const Timer<> t_asm;
                      for (std::size_t c = 0; c < kClasses; ++c) {
                        const auto d = bundle.classes[c].d_act;
                        if (d == 0) {
                          continue;
                        }
                        assemble.template operator()<MetricMeta>(
                            ws, c, bundle.classes[c].metric, true, true);
                      }
                      lprof.assemble_seconds += t_asm.Elapsed().wall;
                    },
                    rdm_adjoint, &lprof.wick_plan_seconds,
                    &lprof.wick_exec_seconds, wpol, epoch, metric_canon,
                    use_sym, use_sym, rdm_sec);
                lprof.wick_metric_seconds += t_prog.Elapsed().wall;
              }
              if (do_dyall) {
                const Timer<> t_prog;
                dyall_runner.Run(
                    ints, rdm, {}, worker_alloc, workspace_limit,
                    [&](const auto& ws) {
                      const Timer<> t_asm;
                      for (std::size_t c = 0; c < kClasses; ++c) {
                        const auto d = bundle.classes[c].d_act;
                        if (d == 0) {
                          continue;
                        }
                        if (flags.dyall_diagonal_only) {
                          NDArray<T, 2> tile(
                              bundle.classes[c].dyall_diag.Span(), {d, d},
                              {as<std::ptrdiff_t>(d), 1}, b * d * d);
                          ICAssembleActiveMatrixBlock<T, DyallMeta>(
                              c, na, ws, tile, sym_ptr,
                              use_sym ? class_op_irreps[c].Span()
                                      : std::span<const std::uint8_t>{},
                              bra_ir, ket_ir, true);
                        } else {
                          assemble.template operator()<DyallMeta>(
                              ws, c, bundle.classes[c].dyall_active, false,
                              false);
                        }
                      }
                      lprof.assemble_seconds += t_asm.Elapsed().wall;
                    },
                    rdm_adjoint, &lprof.wick_plan_seconds,
                    &lprof.wick_exec_seconds, wpol, epoch, dyall_canon, use_sym,
                    use_sym, rdm_sec);
                lprof.wick_dyall_seconds += t_prog.Elapsed().wall;
              }
              if (do_fock) {
                const Timer<> t_prog;
                fock_runner.Run(
                    ints, rdm, {}, worker_alloc, workspace_limit,
                    [&](const auto& ws) {
                      const Timer<> t_asm;
                      for (std::size_t c = 0; c < kClasses; ++c) {
                        const auto d = bundle.classes[c].d_act;
                        if (d == 0) {
                          continue;
                        }
                        assemble.template operator()<FockMeta>(
                            ws, c, bundle.classes[c].active_fock, false, true);
                      }
                      lprof.assemble_seconds += t_asm.Elapsed().wall;
                    },
                    rdm_adjoint, &lprof.wick_plan_seconds,
                    &lprof.wick_exec_seconds, wpol, epoch, fock_canon, use_sym,
                    use_sym, rdm_sec);
                lprof.wick_fock_seconds += t_prog.Elapsed().wall;
              }
              if (do_rhs) {
                const Timer<> t_prog;
                rhs_runner.Run(
                    ints, rdm, {}, worker_alloc, workspace_limit,
                    [&](const auto& ws) {
                      const Timer<> t_asm;
                      std::array<std::optional<NDArray<const T>>, kChannels>
                          ch_views{};
                      for (std::size_t ch = 0; ch < kChannels; ++ch) {
                        const auto slot = RHSMeta::kOutputIndex[ch];
                        if (slot != RHSMeta::kEmptyOutput) {
                          ch_views[ch] = ws.Output(slot);
                        }
                      }
                      for (std::size_t c = 0; c < kClasses; ++c) {
                        auto& blk = bundle.classes[c];
                        if (blk.n_tuples == 0 || blk.d_act == 0) {
                          continue;
                        }
                        auto tmp = AllocateSolverBuffer<T>(
                            worker_alloc, blk.n_tuples * blk.d_act);
                        std::ranges::fill(tmp.Span(), T{});
                        NDArray<T, 2> gathered(tmp.Span(),
                                               {blk.n_tuples, blk.d_act});
                        ICGatherChannelsToClass<T>(c, all_tuples[c], ints.dims,
                                                   ch_views, gathered);
                        const auto md = ArrayMultiply(n_m, blk.d_act);
                        for (std::size_t t = 0; t < blk.n_tuples; ++t) {
                          for (std::size_t mu = 0; mu < blk.d_act; ++mu) {
                            blk.source
                                .Span()[(t * md + (b * blk.d_act + mu)) * n_m +
                                        k] = gathered.At({t, mu});
                          }
                        }
                      }
                      lprof.assemble_seconds += t_asm.Elapsed().wall;
                    },
                    rdm_adjoint, &lprof.wick_plan_seconds,
                    &lprof.wick_exec_seconds, wpol, epoch, {}, use_sym, use_sym,
                    rdm_sec);
                lprof.wick_rhs_seconds += t_prog.Elapsed().wall;
              }
            };

            while (const auto idx = next_task()) {
              const auto [b, k] = work_pairs[*idx];
              const bool pair_dyall =
                  flags.need_dyall && (!flags.dyall_diagonal_only || b == k);
              const auto pair_rank = needed_rank(b, k);
              const Timer<> t_rdm;
              auto rdm = prepared ? std::move(*prepared)
                                  : ref.ComputeRDM(
                                        b, k, pair_rank, worker_alloc, nullptr,
                                        rdm_layout, sym_ptr, active_irreps);
              lprof.rdm_seconds += t_rdm.Elapsed().wall;
              ++lprof.rdm_calls;
              lprof.rdm_peak_bytes =
                  std::max(lprof.rdm_peak_bytes, rdm.PayloadBytes());
              const auto ep = ++rdm_epoch;
              run_pair_active(b, k, rdm, false, flags.need_metric, pair_dyall,
                              flags.need_active_fock, flags.need_rhs, ep);

              if (!use_tr_rdm) {
                if (b != k &&
                    ((flags.need_dyall && !flags.dyall_diagonal_only) ||
                     flags.need_rhs)) {
                  if (flags.zero_copy_adjoint &&
                      rdm.SupportsZeroCopyAdjoint()) {
                    run_pair_active(
                        k, b, rdm, true, false,
                        flags.need_dyall && !flags.dyall_diagonal_only, false,
                        flags.need_rhs, ep);
                  } else {
                    const Timer<> t_adj;
                    const auto rdm_adj = rdm.MakeAdjoint(worker_alloc);
                    lprof.rdm_adjoint_seconds += t_adj.Elapsed().wall;
                    const auto ep_adj = ++rdm_epoch;
                    run_pair_active(
                        k, b, rdm_adj, false, false,
                        flags.need_dyall && !flags.dyall_diagonal_only, false,
                        flags.need_rhs, ep_adj);
                  }
                }
                retain(b, k, rdm);
                continue;
              }

              if constexpr (kSpinor) {
                const auto pb = tr_audit.state_partner.Data()[b];
                const auto pk = tr_audit.state_partner.Data()[k];
                const bool same_as_fwd = (pb == b && pk == k);
                const bool same_as_rev = (b != k && pb == k && pk == b);

                if (use_tr_ops) {
                  const bool do_full_dyall =
                      flags.need_dyall && !flags.dyall_diagonal_only;
                  if (!same_as_fwd) {
                    const Timer<> t_asm;
                    for (std::size_t c = 0; c < kClasses; ++c) {
                      const auto d = bundle.classes[c].d_act;
                      if (flags.need_metric && !same_as_rev) {
                        transform_tile_tr(bundle.classes[c].metric, c, d, b, k,
                                          pb, pk, false, true);
                      }
                      if (flags.need_active_fock && !same_as_rev) {
                        transform_tile_tr(bundle.classes[c].active_fock, c, d,
                                          b, k, pb, pk, false, true);
                      }
                      if (pair_dyall) {
                        if (flags.dyall_diagonal_only) {
                          transform_tile_tr(bundle.classes[c].dyall_diag, c, d,
                                            b, k, pb, pk, true, false);
                        } else {
                          transform_tile_tr(bundle.classes[c].dyall_active, c,
                                            d, b, k, pb, pk, false, false);
                        }
                      }
                    }
                    lprof.assemble_seconds += t_asm.Elapsed().wall;
                  }
                  if (same_as_rev) {
                    // Reverse (k, b) == (pb, pk) already received Dyall via TR
                    // above; only RHS needs zero-copy adjoint of rdm(b, k).
                    if (flags.need_rhs) {
                      run_pair_active(k, b, rdm, true, false, false, false,
                                      true, ep);
                    }
                  } else {
                    if (b != k && (do_full_dyall || flags.need_rhs)) {
                      run_pair_active(k, b, rdm, true, false, do_full_dyall,
                                      false, flags.need_rhs, ep);
                      if (do_full_dyall && !same_as_fwd) {
                        const Timer<> t_asm;
                        for (std::size_t c = 0; c < kClasses; ++c) {
                          transform_tile_tr(bundle.classes[c].dyall_active, c,
                                            bundle.classes[c].d_act, k, b, pk,
                                            pb, false, false);
                        }
                        lprof.assemble_seconds += t_asm.Elapsed().wall;
                      }
                    }
                    if (!same_as_fwd && flags.need_rhs) {
                      const Timer<> t_tr;
                      auto rdm_tr = ICTransformRDMTimeReversal<T>(
                          rdm, ref.active_kramers_partners.Span(),
                          ref.active_kramers_phases.Span(),
                          tr_audit.state_phase.Data()[b],
                          tr_audit.state_phase.Data()[k],
                          std::max(retain_rank,
                                   std::min<std::size_t>(pair_rank, 3)),
                          worker_alloc, inner_policy.max_threads);
                      lprof.rdm_adjoint_seconds += t_tr.Elapsed().wall;
                      const auto ep_tr = ++rdm_epoch;
                      run_pair_active(pb, pk, rdm_tr, false, false, false,
                                      false, true, ep_tr);
                      if (pb != pk) {
                        run_pair_active(pk, pb, rdm_tr, true, false, false,
                                        false, true, ep_tr);
                      }
                      retain(pb, pk, rdm_tr);
                    }
                  }
                } else {
                  // kRdmOnly: run normal Wick on (k, b) and on TR-transformed
                  // packed 0..pair_rank RDM for (pb, pk) / (pk, pb).
                  if (b != k &&
                      ((flags.need_dyall && !flags.dyall_diagonal_only) ||
                       flags.need_rhs)) {
                    run_pair_active(
                        k, b, rdm, true, false,
                        flags.need_dyall && !flags.dyall_diagonal_only, false,
                        flags.need_rhs, ep);
                  }
                  if (!same_as_fwd && !same_as_rev) {
                    const Timer<> t_tr;
                    auto rdm_tr = ICTransformRDMTimeReversal<T>(
                        rdm, ref.active_kramers_partners.Span(),
                        ref.active_kramers_phases.Span(),
                        tr_audit.state_phase.Data()[b],
                        tr_audit.state_phase.Data()[k], pair_rank, worker_alloc,
                        inner_policy.max_threads);
                    lprof.rdm_adjoint_seconds += t_tr.Elapsed().wall;
                    const auto ep_tr = ++rdm_epoch;
                    const bool p_dyall =
                        flags.need_dyall &&
                        (!flags.dyall_diagonal_only || pb == pk);
                    run_pair_active(pb, pk, rdm_tr, false, flags.need_metric,
                                    p_dyall, flags.need_active_fock,
                                    flags.need_rhs, ep_tr);
                    if (pb != pk &&
                        ((flags.need_dyall && !flags.dyall_diagonal_only) ||
                         flags.need_rhs)) {
                      run_pair_active(
                          pk, pb, rdm_tr, true, false,
                          flags.need_dyall && !flags.dyall_diagonal_only, false,
                          flags.need_rhs, ep_tr);
                    }
                    retain(pb, pk, rdm_tr);
                  }
                }
              }
              retain(b, k, rdm);
            }
          });
    };
    if (ref.source) {
      ArrayRequire(context, ArrayErrorCode::kThread);
      for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto [b, k] = pairs[i];
        const Timer<> timer;
        auto rdm = ref.CollectRDM(b, k, needed_rank(b, k), worker_alloc,
                                  *context, rdm_layout, owners[i]);
        context->Validate([&] {
          if (context->Rank() == owners[i]) {
            if constexpr (std::same_as<T, double>) {
              if (flags.close_scalar_particle_traces) {
                rdm.CloseScalarParticleTraces(ref.n_act_elec);
              }
            }
            worker_profs[0].rdm_seconds += timer.Elapsed().wall;
            run_local_pairs(std::span<const Pair>(&pairs[i], 1), &rdm);
          }
        });
      }
    } else {
      CollectivePhase(context, [&] { run_local_pairs(local_pairs, nullptr); });
    }
    if constexpr (!std::same_as<Store, std::nullptr_t>) {
      if (store && pairs.size() < n_ranks) {
        CollectivePhase(context, [&] { store->ShareReverse(pairs); });
      }
    }
    const double inv_workers =
        1.0 / as<double>(std::max<int>(1, team_plan.outer_workers));
    for (const auto& lp : worker_profs) {
      bundle.profile.rdm_seconds += lp.rdm_seconds * inv_workers;
      bundle.profile.rdm_adjoint_seconds +=
          lp.rdm_adjoint_seconds * inv_workers;
      bundle.profile.wick_plan_seconds += lp.wick_plan_seconds * inv_workers;
      bundle.profile.wick_exec_seconds += lp.wick_exec_seconds * inv_workers;
      bundle.profile.wick_metric_seconds +=
          lp.wick_metric_seconds * inv_workers;
      bundle.profile.wick_dyall_seconds += lp.wick_dyall_seconds * inv_workers;
      bundle.profile.wick_fock_seconds += lp.wick_fock_seconds * inv_workers;
      bundle.profile.wick_rhs_seconds += lp.wick_rhs_seconds * inv_workers;
      bundle.profile.assemble_seconds += lp.assemble_seconds * inv_workers;
      bundle.profile.rdm_calls += lp.rdm_calls;
      bundle.profile.rdm_peak_bytes =
          std::max(bundle.profile.rdm_peak_bytes, lp.rdm_peak_bytes);
    }
  }

  // Synchronize owner-local (b, k) active matrices across MPI ranks after
  // Wick runner buffers have been released.
  if (context && context->Size() > 1) {
    for (std::size_t c = 0; c < kClasses; ++c) {
      auto& blk = bundle.classes[c];
      if (blk.metric.Size() > 0) {
        context->Sum(blk.metric.Span());
      }
      if (blk.dyall_diag.Size() > 0) {
        context->Sum(blk.dyall_diag.Span());
      }
      if (blk.dyall_active.Size() > 0) {
        context->Sum(blk.dyall_active.Span());
      }
      if (blk.active_fock.Size() > 0) {
        context->Sum(blk.active_fock.Span());
      }
      if (blk.source.Size() > 0) {
        context->Sum(blk.source.Span());
      }
    }
    bundle.profile.rdm_calls = as<std::size_t>(
        std::llround(context->Sum(as<double>(bundle.profile.rdm_calls))));
    bundle.profile.rdm_peak_bytes =
        context->MaxCount(bundle.profile.rdm_peak_bytes);
  }

  const Timer<> t_restore;
  if (!stream_active) {
    for (std::size_t c = 0; c < kClasses; ++c) {
      ICRestoreActiveClass(bundle, c, flags);
    }
  }
  bundle.profile.restore_seconds += t_restore.Elapsed().wall;
  return bundle;
}

// Restrict a prepared SA bundle to a subset of model roots (e.g. Fluorine 4+2
// P3/2 / P1/2 groups) BEFORE solving, keeping the unchanged SA Fock/Dyall
// operator and avoiding any 4-RDM or active-tensor recomputation.
template <LapackScalar T>
ICPreparedBundle<T> ICSubsetPreparedBundle(
    const ICPreparedBundle<T>& full, std::span<const std::size_t> selected,
    Allocator allocator) {
  constexpr std::size_t kClasses = ICClassCount<T>();
  const auto n_full = full.n_model;
  const auto n_sub = selected.size();
  ArrayRequire(n_sub > 0 && n_sub <= n_full, ArrayErrorCode::kShape);
  for (std::size_t i = 0; i < n_sub; ++i) {
    ArrayRequire(selected[i] < n_full, ArrayErrorCode::kBounds);
    for (std::size_t j = i + 1; j < n_sub; ++j) {
      ArrayRequire(selected[i] != selected[j], ArrayErrorCode::kLayout);
    }
  }

  ICPreparedBundle<T> out;
  out.class_selection = full.class_selection;
  out.n_model = n_sub;
  out.ensemble_size =
      full.ensemble_size > 0 ? full.ensemble_size : full.n_model;
  out.model_root_ids = AllocateSolverBuffer<std::size_t>(allocator, n_sub);
  for (std::size_t i = 0; i < n_sub; ++i) {
    out.model_root_ids.Span()[i] = (full.model_root_ids.Size() == n_full)
                                       ? full.model_root_ids.Span()[selected[i]]
                                       : selected[i];
  }
  out.symmetry = full.symmetry.Clone(allocator);
  out.has_state_symmetry =
      full.has_state_symmetry && full.state_irreps.Size() == n_full;
  out.state_irreps = AllocateSolverBuffer<std::uint8_t>(allocator, n_sub);
  for (std::size_t i = 0; i < n_sub; ++i) {
    out.state_irreps.Span()[i] =
        out.has_state_symmetry ? full.state_irreps.Span()[selected[i]] : 0;
  }
  out.h_ref = AllocateSolverBuffer<T>(allocator, n_sub * n_sub);
  out.active_h_ref = AllocateSolverBuffer<T>(allocator, n_sub * n_sub);
  for (std::size_t i = 0; i < n_sub; ++i) {
    for (std::size_t j = 0; j < n_sub; ++j) {
      out.h_ref.Span()[i * n_sub + j] =
          full.h_ref.Span()[selected[i] * n_full + selected[j]];
      out.active_h_ref.Span()[i * n_sub + j] =
          full.active_h_ref.Span()[selected[i] * n_full + selected[j]];
    }
  }

  auto slice_mat = [&](const Buffer<T>& src, std::size_t d) -> Buffer<T> {
    if (src.Size() == 0) {
      return {};
    }
    const auto md_f = n_full * d;
    const auto md_s = n_sub * d;
    auto dst = AllocateSolverBuffer<T>(allocator, md_s * md_s);
    for (std::size_t bi = 0; bi < n_sub; ++bi) {
      const auto sb = selected[bi];
      for (std::size_t mu = 0; mu < d; ++mu) {
        const auto srow = sb * d + mu;
        const auto drow = bi * d + mu;
        for (std::size_t kj = 0; kj < n_sub; ++kj) {
          const auto sk = selected[kj];
          std::copy_n(src.Span().data() + srow * md_f + sk * d, d,
                      dst.Span().data() + drow * md_s + kj * d);
        }
      }
    }
    return dst;
  };

  for (std::size_t c = 0; c < kClasses; ++c) {
    const auto& src = full.classes[c];
    auto& dst = out.classes[c];
    dst.cls = src.cls;
    dst.n_model = n_sub;
    dst.d_act = src.d_act;
    dst.n_tuples = src.n_tuples;
    dst.metric_herm_defect = src.metric_herm_defect;
    dst.dyall_adjoint_defect = src.dyall_adjoint_defect;
    dst.dyall_restoration_defect = src.dyall_restoration_defect;
    dst.active_fock_herm_defect = src.active_fock_herm_defect;
    const auto d = src.d_act;
    if (d == 0) {
      continue;
    }
    dst.metric = slice_mat(src.metric, d);
    dst.dyall_active = slice_mat(src.dyall_active, d);
    dst.active_fock = slice_mat(src.active_fock, d);
    if (src.dyall_diag.Size() > 0) {
      dst.dyall_diag = AllocateSolverBuffer<T>(allocator, n_sub * d * d);
      for (std::size_t i = 0; i < n_sub; ++i) {
        std::copy_n(src.dyall_diag.Span().data() + selected[i] * d * d, d * d,
                    dst.dyall_diag.Span().data() + i * d * d);
      }
    }
    if (src.source.Size() > 0 && src.n_tuples > 0) {
      const auto md_f = n_full * d;
      const auto md_s = n_sub * d;
      dst.source =
          AllocateSolverBuffer<T>(allocator, src.n_tuples * md_s * n_sub);
      for (std::size_t t = 0; t < src.n_tuples; ++t) {
        for (std::size_t bi = 0; bi < n_sub; ++bi) {
          const auto sb = selected[bi];
          for (std::size_t mu = 0; mu < d; ++mu) {
            const auto srow = sb * d + mu;
            const auto drow = bi * d + mu;
            for (std::size_t kj = 0; kj < n_sub; ++kj) {
              const auto sk = selected[kj];
              dst.source.Span()[(t * md_s + drow) * n_sub + kj] =
                  src.source.Span()[(t * md_f + srow) * n_full + sk];
            }
          }
        }
      }
    }
  }
  return out;
}

}  // namespace autoqc
#endif  // AUTOQC_IC_DRIVER_HPP
