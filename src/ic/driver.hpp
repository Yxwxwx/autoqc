#ifndef AUTOQC_IC_DRIVER_HPP
#define AUTOQC_IC_DRIVER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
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
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wick/packed.hpp"
#include "wick/program.hpp"

namespace autoqc {

// Execute any build-time generated ICMR WickContractionProgram Data with
// ICMOIntegrals, ICReferenceRDM (using packed 2..4 RDMs for spinor without
// dense expansion), and optional dense channel amplitudes.
template <LapackScalar T, class Data, class Consume>
void ICMRExecuteProgram(const ICMOIntegrals<T>& ints,
                        const ICReferenceRDM<T>& rdm,
                        std::span<const NDArray<const T>> amplitudes,
                        Allocator allocator, std::size_t workspace_limit,
                        Consume&& consume) {
  std::array<WickContractionInput<T, Data::kRank>, Data::kLeaves> leaves{};
  const auto active_space = ints.SpaceFor(MROrbitalDomain::kActive);
  constexpr bool kSpinor = !std::same_as<T, double>;
  for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
    const auto slot = Data::bindings[leaf];
    if (slot < 5) {
      leaves[leaf] = rdm.template BindRDMLeaf<Data::kRank>(slot, active_space);
    } else if (slot < 107) {
      leaves[leaf] = ints.template BindIntegralLeaf<Data::kRank>(slot);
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
  const auto val_elems =
      WickContractionWorkspace<T, Data>::ValueElements(leaves);
  auto values =
      AllocateSolverBuffer<T>(allocator, std::max<std::size_t>(1, val_elems));
  WickContractionWorkspace<T, Data> ws(
      allocator, leaves, values.Span().first(val_elems), workspace_limit,
      EinsumExecutionPolicy{DefaultThreadLimit(), EinsumThreading::kAuto});
  auto scratch = AllocateSolverBuffer<T>(
      allocator, std::max<std::size_t>(1, ws.WorkspaceElements()));
  ws.Execute(scratch.Span().first(ws.WorkspaceElements()));
  consume(ws);
}

template <LapackScalar T>
constexpr std::size_t ICClassCount() noexcept {
  return std::same_as<T, double> ? kICScalarFamilyCount
                                 : kICExternalSectorCount;
}

template <LapackScalar T>
constexpr std::size_t ICChannelCount() noexcept {
  return std::same_as<T, double> ? kICScalarChannelCount
                                 : kICSpinorChannelCount;
}

template <LapackScalar T>
constexpr ICSector ICClassSector(std::size_t cls) noexcept {
  if constexpr (std::same_as<T, double>) {
    return ICScalarFamilySector(static_cast<ICScalarFamily>(cls));
  } else {
    return static_cast<ICSector>(cls);
  }
}

template <LapackScalar T>
constexpr std::string_view ICClassName(std::size_t cls) noexcept {
  if constexpr (std::same_as<T, double>) {
    return ICScalarFamilyName(static_cast<ICScalarFamily>(cls));
  } else {
    return ICSectorName(static_cast<ICSector>(cls));
  }
}

template <LapackScalar T>
constexpr std::size_t ICClassActiveDim(std::size_t cls, std::size_t n_a) {
  if constexpr (std::same_as<T, double>) {
    return ICScalarActiveRawDimension(static_cast<ICScalarFamily>(cls), n_a);
  } else {
    return ICSpinorActiveRawDimension(static_cast<ICSector>(cls), n_a);
  }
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
  const auto ni = dims.n_inactive, ne = dims.n_external;
  const auto ei = [&](std::size_t i) {
    return i < eps_i.size() ? eps_i[i] : 0.0;
  };
  const auto ee = [&](std::size_t r) {
    return r < eps_e.size() ? eps_e[r] : 0.0;
  };

  if constexpr (!std::same_as<T, double>) {
    switch (static_cast<ICSector>(cls)) {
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
    switch (static_cast<ICScalarFamily>(cls)) {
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
    switch (static_cast<ICSector>(cls)) {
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
    switch (static_cast<ICScalarFamily>(cls)) {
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

// Assemble one [d_act, d_act] active matrix block for class `cls` from the
// outputs of an active WickContractionProgram (Metric, Dyall, or ActiveFock).
template <LapackScalar T, class Meta, class Workspace>
void ICAssembleActiveMatrixBlock(std::size_t cls, std::size_t n_a,
                                 const Workspace& ws, NDArray<T, 2> dst) {
  const auto d = ICClassActiveDim<T>(cls, n_a);
  ArrayRequire(dst.shape()[0] == d && dst.shape()[1] == d,
               ArrayErrorCode::kShape);
  FillInto(dst, T{});
  if (d == 0) {
    return;
  }

  constexpr bool kSpinor = !std::same_as<T, double>;
  // Collect component-pair block index -> (bra_comp, ket_comp, ket_stride).
  auto find_block = [&](std::size_t bc, std::size_t kc) -> std::size_t {
    if constexpr (kSpinor) {
      const auto sec = static_cast<ICSector>(cls);
      for (std::size_t blk = 0; blk < kICSpinorActiveBlockCount; ++blk) {
        if (kICSpinorActiveBlocks[blk].sector == sec &&
            kICSpinorActiveBlocks[blk].bra_comp == bc &&
            kICSpinorActiveBlocks[blk].ket_comp == kc) {
          return blk;
        }
      }
    } else {
      const auto fam = static_cast<ICScalarFamily>(cls);
      for (std::size_t blk = 0; blk < kICScalarActiveBlockCount; ++blk) {
        if (kICScalarActiveBlocks[blk].family == fam &&
            kICScalarActiveBlocks[blk].bra_comp == bc &&
            kICScalarActiveBlocks[blk].ket_comp == kc) {
          return blk;
        }
      }
    }
    ArrayRequire(false, ArrayErrorCode::kBounds);
    return 0;
  };

  auto ket_full_size = [&](std::size_t blk) -> std::size_t {
    const std::size_t ar = kSpinor ? kICSpinorActiveBlocks[blk].ket_arity
                                   : kICScalarActiveBlocks[blk].ket_arity;
    std::size_t sz = 1;
    for (std::size_t k = 0; k < ar; ++k) {
      sz *= n_a;
    }
    return sz;
  };

  ICForEachActiveIndex<T>(
      cls, n_a, [&](std::size_t mu, std::size_t bc, std::size_t blin) {
        ICForEachActiveIndex<T>(
            cls, n_a, [&](std::size_t nu, std::size_t kc, std::size_t klin) {
              const auto blk = find_block(bc, kc);
              const auto slot = Meta::kOutputIndex[blk];
              if (slot == Meta::kEmptyOutput) {
                return;
              }
              const auto view = ws.Output(slot);
              const auto ksz = ket_full_size(blk);
              dst.At({mu, nu}) =
                  view.Read(view.LinearOffset(blin * ksz + klin));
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
  auto touch = [&](std::size_t ch, std::size_t lin, std::size_t t,
                   std::size_t mu, double scale) {
    if constexpr (kScatter) {
      ch_views[ch][lin] += T(scale) * cls_arr.At({t, mu});
    } else {
      if (!ch_views[ch].has_value()) {
        return;
      }
      const auto& v = *ch_views[ch];
      cls_arr.At({t, mu}) += T(scale) * v.Read(v.LinearOffset(lin));
    }
  };

  if constexpr (!std::same_as<T, double>) {
    const auto sec = static_cast<ICSector>(cls);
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
    const auto fam = static_cast<ICScalarFamily>(cls);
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
    switch (static_cast<ICSector>(cls)) {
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
    switch (static_cast<ICScalarFamily>(cls)) {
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

struct ICPrepareFlags {
  bool need_metric = true;
  bool need_dyall = false;
  bool dyall_diagonal_only = false;  // SC/QD-SC only need diagonal K^{II}
  bool need_active_fock = false;
  bool need_rhs = true;
  std::size_t max_rdm_rank = 4;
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
  std::size_t n_model = 0;
  Buffer<T> active_h_ref;  // [n_model, n_model] = h_ref - e_closed * I
  Buffer<T> h_ref;         // [n_model, n_model]
  std::array<ICPreparedClass<T>, kClasses> classes;
};

// Prepare active metric / Dyall / active Fock / packed RHS across all model
// states in `ref`. Streams ONE (bra, ket) RDM pair at a time (exploiting
// reverse-pair adjoint reuse for I < J) so peak spinor 4-RDM memory is O(1)
// packed pairs (~50-100 MiB for F CAS(7,16)), never storing all N^2 pairs!
template <LapackScalar T>
ICPreparedBundle<T> ICPrepareBundle(
    const ICMOIntegrals<T>& ints, const ICReference<T>& ref,
    const ICPrepareFlags& flags, std::span<const double> eps_i,
    std::span<const double> eps_e, Allocator allocator,
    ExecutionContext* context = nullptr,
    std::size_t workspace_limit = 512UZ * 1024 * 1024) {
  constexpr bool kSpinor = !std::same_as<T, double>;
  constexpr std::size_t kClasses = ICClassCount<T>();
  constexpr std::size_t kChannels = ICChannelCount<T>();
  const auto n_m = ref.n_states;
  const auto na = ints.dims.n_active;
  ArrayRequire(n_m > 0 && na == ref.n_active, ArrayErrorCode::kShape);

  ICPreparedBundle<T> bundle;
  bundle.n_model = n_m;
  bundle.h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  bundle.active_h_ref = AllocateSolverBuffer<T>(allocator, n_m * n_m);
  std::ranges::copy(ref.h_ref.Span(), bundle.h_ref.Span().begin());
  for (std::size_t i = 0; i < n_m; ++i) {
    for (std::size_t j = 0; j < n_m; ++j) {
      T v = ref.h_ref.Span()[i * n_m + j];
      if (i == j) {
        v -= T(ints.e_closed);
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

  for (std::size_t c = 0; c < kClasses; ++c) {
    auto& blk = bundle.classes[c];
    blk.cls = c;
    blk.n_model = n_m;
    blk.d_act = ICClassActiveDim<T>(c, na);
    blk.n_tuples = all_tuples[c].size();
    const auto md = n_m * blk.d_act;
    if (flags.need_metric) {
      blk.metric = AllocateSolverBuffer<T>(allocator, md * md);
      std::ranges::fill(blk.metric.Span(), T{});
    }
    if (flags.need_dyall) {
      if (flags.dyall_diagonal_only) {
        blk.dyall_diag =
            AllocateSolverBuffer<T>(allocator, n_m * blk.d_act * blk.d_act);
        std::ranges::fill(blk.dyall_diag.Span(), T{});
      } else {
        blk.dyall_active = AllocateSolverBuffer<T>(allocator, md * md);
        std::ranges::fill(blk.dyall_active.Span(), T{});
      }
    }
    if (flags.need_active_fock) {
      blk.active_fock = AllocateSolverBuffer<T>(allocator, md * md);
      std::ranges::fill(blk.active_fock.Span(), T{});
    }
    if (flags.need_rhs) {
      blk.source = AllocateSolverBuffer<T>(allocator, blk.n_tuples * md * n_m);
      std::ranges::fill(blk.source.Span(), T{});
    }
  }

  // Helper to copy a single [d_act, d_act] block into [n_m*d_act, n_m*d_act]
  // at state tile (bra, ket), and optionally its adjoint into (ket, bra).
  auto place_tile = [&](Buffer<T>& big, std::size_t d, std::size_t b,
                        std::size_t k, NDArray<const T, 2> tile,
                        bool copy_adj) {
    const auto md = n_m * d;
    for (std::size_t mu = 0; mu < d; ++mu) {
      for (std::size_t nu = 0; nu < d; ++nu) {
        const T v = tile.At({mu, nu});
        big.Span()[(b * d + mu) * md + (k * d + nu)] = v;
        if (copy_adj && b != k) {
          big.Span()[(k * d + nu) * md + (b * d + mu)] = ArrayConjugate(v);
        }
      }
    }
  };

  auto run_pair_active = [&](std::size_t b, std::size_t k,
                             const ICReferenceRDM<T>& rdm, bool do_metric,
                             bool do_dyall, bool do_fock, bool do_rhs) {
    if (do_metric) {
      auto run_m = [&]<class Data, class Meta>() {
        ICMRExecuteProgram<T, Data>(
            ints, rdm, {}, allocator, workspace_limit, [&](const auto& ws) {
              for (std::size_t c = 0; c < kClasses; ++c) {
                const auto d = bundle.classes[c].d_act;
                if (d == 0) {
                  continue;
                }
                auto tmp = AllocateSolverBuffer<T>(allocator, d * d);
                NDArray<T, 2> mat(tmp.Span(), {d, d});
                ICAssembleActiveMatrixBlock<T, Meta>(c, na, ws, mat);
                place_tile(bundle.classes[c].metric, d, b, k, mat.AsConst(),
                           true);
              }
            });
      };
      if constexpr (kSpinor) {
        run_m.template
        operator()<ICSpinorActiveMetricData, ICSpinorActiveMetricMeta>();
      } else {
        run_m.template
        operator()<ICScalarActiveMetricData, ICScalarActiveMetricMeta>();
      }
    }
    if (do_dyall) {
      auto run_d = [&]<class Data, class Meta>() {
        ICMRExecuteProgram<T, Data>(
            ints, rdm, {}, allocator, workspace_limit, [&](const auto& ws) {
              for (std::size_t c = 0; c < kClasses; ++c) {
                const auto d = bundle.classes[c].d_act;
                if (d == 0) {
                  continue;
                }
                auto tmp = AllocateSolverBuffer<T>(allocator, d * d);
                NDArray<T, 2> mat(tmp.Span(), {d, d});
                ICAssembleActiveMatrixBlock<T, Meta>(c, na, ws, mat);
                if (flags.dyall_diagonal_only) {
                  std::ranges::copy(tmp.Span(), bundle.classes[c]
                                                    .dyall_diag.Span()
                                                    .subspan(b * d * d, d * d)
                                                    .begin());
                } else {
                  // Store R = <I|O†[H_act,O]|J> into dyall_active; restored
                  // in-place below.
                  place_tile(bundle.classes[c].dyall_active, d, b, k,
                             mat.AsConst(), false);
                }
              }
            });
      };
      if constexpr (kSpinor) {
        run_d.template
        operator()<ICSpinorActiveDyallData, ICSpinorActiveDyallMeta>();
      } else {
        run_d.template
        operator()<ICScalarActiveDyallData, ICScalarActiveDyallMeta>();
      }
    }
    if (do_fock) {
      auto run_f = [&]<class Data, class Meta>() {
        ICMRExecuteProgram<T, Data>(
            ints, rdm, {}, allocator, workspace_limit, [&](const auto& ws) {
              for (std::size_t c = 0; c < kClasses; ++c) {
                const auto d = bundle.classes[c].d_act;
                if (d == 0) {
                  continue;
                }
                auto tmp = AllocateSolverBuffer<T>(allocator, d * d);
                NDArray<T, 2> mat(tmp.Span(), {d, d});
                ICAssembleActiveMatrixBlock<T, Meta>(c, na, ws, mat);
                place_tile(bundle.classes[c].active_fock, d, b, k,
                           mat.AsConst(), true);
              }
            });
      };
      if constexpr (kSpinor) {
        run_f.template
        operator()<ICSpinorActiveFockData, ICSpinorActiveFockMeta>();
      } else {
        run_f.template
        operator()<ICScalarActiveFockData, ICScalarActiveFockMeta>();
      }
    }
    if (do_rhs) {
      auto run_r = [&]<class Data, class Meta>() {
        ICMRExecuteProgram<T, Data>(
            ints, rdm, {}, allocator, workspace_limit, [&](const auto& ws) {
              std::array<std::optional<NDArray<const T>>, kChannels> ch_views{};
              for (std::size_t ch = 0; ch < kChannels; ++ch) {
                const auto slot = Meta::kOutputIndex[ch];
                if (slot != Meta::kEmptyOutput) {
                  ch_views[ch] = ws.Output(slot);
                }
              }
              for (std::size_t c = 0; c < kClasses; ++c) {
                auto& blk = bundle.classes[c];
                if (blk.n_tuples == 0 || blk.d_act == 0) {
                  continue;
                }
                auto tmp = AllocateSolverBuffer<T>(allocator,
                                                   blk.n_tuples * blk.d_act);
                std::ranges::fill(tmp.Span(), T{});
                NDArray<T, 2> gathered(tmp.Span(), {blk.n_tuples, blk.d_act});
                ICGatherChannelsToClass<T>(c, all_tuples[c], ints.dims,
                                           ch_views, gathered);
                const auto md = n_m * blk.d_act;
                for (std::size_t t = 0; t < blk.n_tuples; ++t) {
                  for (std::size_t mu = 0; mu < blk.d_act; ++mu) {
                    blk.source
                        .Span()[(t * md + (b * blk.d_act + mu)) * n_m + k] =
                        gathered.At({t, mu});
                  }
                }
              }
            });
      };
      if constexpr (kSpinor) {
        run_r.template operator()<ICSpinorRHSData, ICSpinorRHSMeta>();
      } else {
        run_r.template operator()<ICScalarRHSData, ICScalarRHSMeta>();
      }
    }
  };

  // Stream ONE (b, k) pair at a time (b <= k); reverse pair (k, b) uses cheap
  // MakeAdjoint() without recomputing CI RDMs!
  for (std::size_t b = 0; b < n_m; ++b) {
    for (std::size_t k = b; k < n_m; ++k) {
      const bool pair_dyall =
          flags.need_dyall && (!flags.dyall_diagonal_only || b == k);
      const auto pair_rank = (pair_dyall || flags.need_active_fock)
                                 ? flags.max_rdm_rank
                                 : std::min<std::size_t>(flags.max_rdm_rank, 3);
      const auto rdm = ref.ComputeRDM(b, k, pair_rank, allocator, context);
      run_pair_active(b, k, rdm, flags.need_metric, pair_dyall,
                      flags.need_active_fock, flags.need_rhs);
      if (b != k && ((flags.need_dyall && !flags.dyall_diagonal_only) ||
                     flags.need_rhs)) {
        const auto rdm_adj = rdm.MakeAdjoint(allocator);
        run_pair_active(k, b, rdm_adj, false,
                        flags.need_dyall && !flags.dyall_diagonal_only, false,
                        flags.need_rhs);
      }
    }
  }

  // Finalize Hermiticity diagnostics & full active Dyall matrix restoration
  // IN-PLACE (zero duplicate matrix allocation!):
  //   F_D = 1/2 (R + R† + S * H_act_ref + H_act_ref * S)
  // and verify restoration defect ||(R + S*H_act_ref) - (R† + H_act_ref*S)||.
  for (std::size_t c = 0; c < kClasses; ++c) {
    auto& blk = bundle.classes[c];
    const auto md = blk.TotalActDim();
    if (md == 0) {
      continue;
    }
    auto herm_defect = [&](const Buffer<T>& m) {
      double err = 0.0;
      for (std::size_t i = 0; i < md; ++i) {
        for (std::size_t j = 0; j < md; ++j) {
          err = std::max(err, std::abs(m.Span()[i * md + j] -
                                       ArrayConjugate(m.Span()[j * md + i])));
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
      // Restore F_D in-place on upper triangle (row <= col) + conjugate lower.
      const auto d = blk.d_act;
      double rest_err = 0.0;
      for (std::size_t row = 0; row < md; ++row) {
        const std::size_t bi = row / d;
        const std::size_t mu = row % d;
        for (std::size_t col = row; col < md; ++col) {
          const std::size_t kj = col / d;
          const std::size_t nu = col % d;
          const T r_val = blk.dyall_active.Span()[row * md + col];
          const T l_val =
              ArrayConjugate(blk.dyall_active.Span()[col * md + row]);
          T se{}, es{};
          for (std::size_t l = 0; l < n_m; ++l) {
            se += blk.metric.Span()[row * md + (l * d + nu)] *
                  bundle.active_h_ref.Span()[l * n_m + kj];
            es += bundle.active_h_ref.Span()[bi * n_m + l] *
                  blk.metric.Span()[(l * d + mu) * md + col];
          }
          const T f_r = r_val + se;
          const T f_l = l_val + es;
          rest_err = std::max(rest_err, std::abs(f_r - f_l));
          const T fd = T{0.5} * (f_r + f_l);
          blk.dyall_active.Span()[row * md + col] = fd;
          if (row != col) {
            blk.dyall_active.Span()[col * md + row] = ArrayConjugate(fd);
          }
        }
      }
      blk.dyall_restoration_defect = rest_err;
      blk.dyall_adjoint_defect = herm_defect(blk.dyall_active);
    }
  }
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
  }

  ICPreparedBundle<T> out;
  out.n_model = n_sub;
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
