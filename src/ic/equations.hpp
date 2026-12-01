#ifndef AUTOQC_IC_EQUATIONS_HPP
#define AUTOQC_IC_EQUATIONS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "ic/spaces.hpp"
#include "utils/allocator.hpp"
#include "wick/graph.hpp"
#include "wick/multireference.hpp"

namespace autoqc {

// Canonical leaf binding registry shared by all build-time generated ICMR
// WickContractionPrograms and runtime callers:
//   [  0 ..   4] : RDM0 .. RDM4
//   [  5 ..   7] : DeltaI, DeltaA, DeltaE
//   [  8 ..  16] : OneBody (f_core) 9 blocks (d0*3 + d1)
//   [ 17 ..  25] : Fock (generalized F) 9 blocks (d0*3 + d1)
//   [ 26 .. 106] : Interaction (v or g) 81 blocks (d0*27 + d1*9 + d2*3 + d3)
//   [107 .. 118] : Amplitude channels (0..10 spinor, 0..11 scalar)
inline constexpr std::size_t kICMRTotalBindings = 119;
inline constexpr std::size_t kICSpinorChannelCount = 11;
inline constexpr std::size_t kICScalarChannelCount = 12;
inline constexpr std::size_t kICSpinorActiveBlockCount = 17;
inline constexpr std::size_t kICScalarActiveBlockCount = 27;

constexpr std::size_t MRBindingRDM(std::size_t rank) {
  ArrayRequire(rank <= 4, ArrayErrorCode::kBounds);
  return rank;
}

constexpr std::size_t MRBindingDelta(MROrbitalDomain domain) {
  return 5 + MROrbitalDomainSlot(domain);
}

constexpr std::size_t MRBindingOneBody(MROrbitalDomain d0, MROrbitalDomain d1) {
  return 8 + 3 * MROrbitalDomainSlot(d0) + MROrbitalDomainSlot(d1);
}

constexpr std::size_t MRBindingFock(MROrbitalDomain d0, MROrbitalDomain d1) {
  return 17 + 3 * MROrbitalDomainSlot(d0) + MROrbitalDomainSlot(d1);
}

constexpr std::size_t MRBindingInteraction(MROrbitalDomain d0,
                                           MROrbitalDomain d1,
                                           MROrbitalDomain d2,
                                           MROrbitalDomain d3) {
  return 26 + 27 * MROrbitalDomainSlot(d0) + 9 * MROrbitalDomainSlot(d1) +
         3 * MROrbitalDomainSlot(d2) + MROrbitalDomainSlot(d3);
}

constexpr std::size_t MRBindingAmplitude(std::size_t channel) {
  ArrayRequire(channel < kICScalarChannelCount, ArrayErrorCode::kBounds);
  return 107 + channel;
}

struct ICChannelDesc {
  ICSector sector;
  std::string_view name;
  std::size_t arity;
  std::array<MROrbitalDomain, 4> domains;
};

inline constexpr std::array<ICChannelDesc, kICSpinorChannelCount>
    kICSpinorChannels{{
        {ICSector::kCCVV,
         "ccvv",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kInactive,
          MROrbitalDomain::kExternal, MROrbitalDomain::kExternal}},
        {ICSector::kCAVV,
         "cavv",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
          MROrbitalDomain::kExternal, MROrbitalDomain::kExternal}},
        {ICSector::kCCAV,
         "ccav",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kInactive,
          MROrbitalDomain::kActive, MROrbitalDomain::kExternal}},
        {ICSector::kAAVV,
         "aavv",
         4,
         {MROrbitalDomain::kActive, MROrbitalDomain::kActive,
          MROrbitalDomain::kExternal, MROrbitalDomain::kExternal}},
        {ICSector::kCCAA,
         "ccaa",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kInactive,
          MROrbitalDomain::kActive, MROrbitalDomain::kActive}},
        {ICSector::kCAAV,
         "caav1",
         2,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kExternal,
          MROrbitalDomain::kInactive, MROrbitalDomain::kInactive}},
        {ICSector::kCAAV,
         "caav2",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
          MROrbitalDomain::kActive, MROrbitalDomain::kExternal}},
        {ICSector::kAAAV,
         "aaav1",
         2,
         {MROrbitalDomain::kActive, MROrbitalDomain::kExternal,
          MROrbitalDomain::kInactive, MROrbitalDomain::kInactive}},
        {ICSector::kAAAV,
         "aaav2",
         4,
         {MROrbitalDomain::kActive, MROrbitalDomain::kActive,
          MROrbitalDomain::kActive, MROrbitalDomain::kExternal}},
        {ICSector::kCAAA,
         "caaa1",
         2,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
          MROrbitalDomain::kInactive, MROrbitalDomain::kInactive}},
        {ICSector::kCAAA,
         "caaa2",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
          MROrbitalDomain::kActive, MROrbitalDomain::kActive}},
    }};

inline constexpr std::array<ICChannelDesc, kICScalarChannelCount>
    kICScalarChannels{{
        {ICSector::kCCVV,
         "ccvv",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kInactive,
          MROrbitalDomain::kExternal, MROrbitalDomain::kExternal}},
        {ICSector::kCAVV,
         "cavv",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
          MROrbitalDomain::kExternal, MROrbitalDomain::kExternal}},
        {ICSector::kCCAV,
         "ccav",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kInactive,
          MROrbitalDomain::kActive, MROrbitalDomain::kExternal}},
        {ICSector::kAAVV,
         "aavv",
         4,
         {MROrbitalDomain::kActive, MROrbitalDomain::kActive,
          MROrbitalDomain::kExternal, MROrbitalDomain::kExternal}},
        {ICSector::kCCAA,
         "ccaa",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kInactive,
          MROrbitalDomain::kActive, MROrbitalDomain::kActive}},
        {ICSector::kCAAV,
         "caav0",
         2,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kExternal,
          MROrbitalDomain::kInactive, MROrbitalDomain::kInactive}},
        {ICSector::kCAAV,
         "caav1",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
          MROrbitalDomain::kActive, MROrbitalDomain::kExternal}},
        {ICSector::kCAAV,
         "caav2",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
          MROrbitalDomain::kActive, MROrbitalDomain::kExternal}},
        {ICSector::kAAAV,
         "aaav1",
         2,
         {MROrbitalDomain::kActive, MROrbitalDomain::kExternal,
          MROrbitalDomain::kInactive, MROrbitalDomain::kInactive}},
        {ICSector::kAAAV,
         "aaav2",
         4,
         {MROrbitalDomain::kActive, MROrbitalDomain::kActive,
          MROrbitalDomain::kActive, MROrbitalDomain::kExternal}},
        {ICSector::kCAAA,
         "caaa1",
         2,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
          MROrbitalDomain::kInactive, MROrbitalDomain::kInactive}},
        {ICSector::kCAAA,
         "caaa2",
         4,
         {MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
          MROrbitalDomain::kActive, MROrbitalDomain::kActive}},
    }};

struct ICSpinorActiveBlockDesc {
  ICSector sector;
  std::size_t bra_comp;
  std::size_t ket_comp;
  std::size_t bra_arity;
  std::size_t ket_arity;
  std::string_view name;
};

inline constexpr std::array<ICSpinorActiveBlockDesc, kICSpinorActiveBlockCount>
    kICSpinorActiveBlocks{{
        {ICSector::kCCVV, 0, 0, 0, 0, "ccvv"},
        {ICSector::kCAVV, 0, 0, 1, 1, "cavv"},
        {ICSector::kCCAV, 0, 0, 1, 1, "ccav"},
        {ICSector::kAAVV, 0, 0, 2, 2, "aavv"},
        {ICSector::kCCAA, 0, 0, 2, 2, "ccaa"},
        {ICSector::kCAAV, 0, 0, 0, 0, "caav_11"},
        {ICSector::kCAAV, 0, 1, 0, 2, "caav_12"},
        {ICSector::kCAAV, 1, 0, 2, 0, "caav_21"},
        {ICSector::kCAAV, 1, 1, 2, 2, "caav_22"},
        {ICSector::kAAAV, 0, 0, 1, 1, "aaav_11"},
        {ICSector::kAAAV, 0, 1, 1, 3, "aaav_12"},
        {ICSector::kAAAV, 1, 0, 3, 1, "aaav_21"},
        {ICSector::kAAAV, 1, 1, 3, 3, "aaav_22"},
        {ICSector::kCAAA, 0, 0, 1, 1, "caaa_11"},
        {ICSector::kCAAA, 0, 1, 1, 3, "caaa_12"},
        {ICSector::kCAAA, 1, 0, 3, 1, "caaa_21"},
        {ICSector::kCAAA, 1, 1, 3, 3, "caaa_22"},
    }};

struct ICScalarActiveBlockDesc {
  ICScalarFamily family;
  std::size_t bra_comp;
  std::size_t ket_comp;
  std::size_t bra_arity;
  std::size_t ket_arity;
  std::string_view name;
};

inline constexpr std::array<ICScalarActiveBlockDesc, kICScalarActiveBlockCount>
    kICScalarActiveBlocks{{
        {ICScalarFamily::kCCVVPlus, 0, 0, 0, 0, "ccvv_p"},
        {ICScalarFamily::kCCVVMinus, 0, 0, 0, 0, "ccvv_m"},
        {ICScalarFamily::kCAVVPlus, 0, 0, 1, 1, "cavv_p"},
        {ICScalarFamily::kCAVVMinus, 0, 0, 1, 1, "cavv_m"},
        {ICScalarFamily::kCCAVPlus, 0, 0, 1, 1, "ccav_p"},
        {ICScalarFamily::kCCAVMinus, 0, 0, 1, 1, "ccav_m"},
        {ICScalarFamily::kAAVVPlus, 0, 0, 2, 2, "aavv_p"},
        {ICScalarFamily::kAAVVMinus, 0, 0, 2, 2, "aavv_m"},
        {ICScalarFamily::kCCAAPlus, 0, 0, 2, 2, "ccaa_p"},
        {ICScalarFamily::kCCAAMinus, 0, 0, 2, 2, "ccaa_m"},
        {ICScalarFamily::kCAAV, 0, 0, 0, 0, "caav_00"},
        {ICScalarFamily::kCAAV, 0, 1, 0, 2, "caav_01"},
        {ICScalarFamily::kCAAV, 0, 2, 0, 2, "caav_02"},
        {ICScalarFamily::kCAAV, 1, 0, 2, 0, "caav_10"},
        {ICScalarFamily::kCAAV, 1, 1, 2, 2, "caav_11"},
        {ICScalarFamily::kCAAV, 1, 2, 2, 2, "caav_12"},
        {ICScalarFamily::kCAAV, 2, 0, 2, 0, "caav_20"},
        {ICScalarFamily::kCAAV, 2, 1, 2, 2, "caav_21"},
        {ICScalarFamily::kCAAV, 2, 2, 2, 2, "caav_22"},
        {ICScalarFamily::kAAAV, 0, 0, 1, 1, "aaav_11"},
        {ICScalarFamily::kAAAV, 0, 1, 1, 3, "aaav_12"},
        {ICScalarFamily::kAAAV, 1, 0, 3, 1, "aaav_21"},
        {ICScalarFamily::kAAAV, 1, 1, 3, 3, "aaav_22"},
        {ICScalarFamily::kCAAA, 0, 0, 1, 1, "caaa_11"},
        {ICScalarFamily::kCAAA, 0, 1, 1, 3, "caaa_12"},
        {ICScalarFamily::kCAAA, 1, 0, 3, 1, "caaa_21"},
        {ICScalarFamily::kCAAA, 1, 1, 3, 3, "caaa_22"},
    }};

// Owning canonical bindings table matching kICMRTotalBindings.
struct ICMRBindingTable {
  std::pmr::vector<std::pmr::vector<WickIndex>> axes;
  std::pmr::vector<WickTensorUse> uses;

  explicit ICMRBindingTable(bool spinor, std::pmr::memory_resource* resource)
      : axes(resource), uses(resource) {
    axes.reserve(kICMRTotalBindings);
    uses.reserve(kICMRTotalBindings);
    const std::array domains{MROrbitalDomain::kInactive,
                             MROrbitalDomain::kActive,
                             MROrbitalDomain::kExternal};
    // 0..4: RDM0..RDM4
    for (std::size_t r = 0; r <= 4; ++r) {
      auto& a = axes.emplace_back();
      for (std::size_t k = 0; k < 2 * r; ++k) {
        a.push_back(MRMakeIndex(k, MROrbitalDomain::kActive));
      }
      uses.push_back({MRRDMTensor(r), a, false, (spinor && r >= 2) ? r : 0UZ});
    }
    // 5..7: DeltaI, DeltaA, DeltaE
    for (auto d : domains) {
      auto& a = axes.emplace_back();
      a.push_back(MRMakeIndex(0, d));
      a.push_back(MRMakeIndex(1, d));
      uses.push_back({MRDeltaTensor(d), a});
    }
    // 8..16: OneBody (9 blocks)
    for (auto d0 : domains) {
      for (auto d1 : domains) {
        auto& a = axes.emplace_back();
        a.push_back(MRMakeIndex(0, d0));
        a.push_back(MRMakeIndex(1, d1));
        uses.push_back({MROneBodyTensor(d0, d1), a});
      }
    }
    // 17..25: Fock (9 blocks)
    for (auto d0 : domains) {
      for (auto d1 : domains) {
        auto& a = axes.emplace_back();
        a.push_back(MRMakeIndex(0, d0));
        a.push_back(MRMakeIndex(1, d1));
        uses.push_back({MRFockTensor(d0, d1), a});
      }
    }
    // 26..106: Interaction (81 blocks)
    for (auto d0 : domains) {
      for (auto d1 : domains) {
        for (auto d2 : domains) {
          for (auto d3 : domains) {
            auto& a = axes.emplace_back();
            a.push_back(MRMakeIndex(0, d0));
            a.push_back(MRMakeIndex(1, d1));
            a.push_back(MRMakeIndex(2, d2));
            a.push_back(MRMakeIndex(3, d3));
            const std::size_t split =
                (spinor && d0 == d1 && d2 == d3) ? 2UZ : 0UZ;
            uses.push_back(
                {MRInteractionTensor(d0, d1, d2, d3), a, false, split});
          }
        }
      }
    }
    // 107..118: Amplitude channels (12 slots; slot 11 unused for spinor)
    for (std::size_t ch = 0; ch < kICScalarChannelCount; ++ch) {
      auto& a = axes.emplace_back();
      const auto& desc = (spinor && ch < kICSpinorChannelCount)
                             ? kICSpinorChannels[ch]
                             : kICScalarChannels[ch];
      for (std::size_t k = 0; k < desc.arity; ++k) {
        a.push_back(MRMakeIndex(k, desc.domains[k]));
      }
      uses.push_back({MRAmplitudeTensor(ch), a});
    }
    ArrayRequire(uses.size() == kICMRTotalBindings, ArrayErrorCode::kShape);
  }
};

// ============================================================================
// 1. Symbolic Operators (Hamiltonian, Fock, Active Hamiltonian)
// ============================================================================

// Normal-order a spinor fermion string wrt the closed inactive shell I:
// moves all I-annihilators to the left of all I-creators with fermion sign.
inline void MRSpinorNormalOrderInactive(MRSpinorTerm& term) {
  auto& ops = term.operators;
  // Insertion-sort I-annihilators to the front so no I-creator stands left of
  // any I-annihilator (eliminating all internal I contractions inside H/F).
  std::size_t dst = 0;
  for (std::size_t i = 0; i < ops.size(); ++i) {
    if (MRDomainOf(ops[i].index) == MROrbitalDomain::kInactive &&
        ops[i].kind == WickOperator::kAnnihilation) {
      for (std::size_t j = i; j > dst; --j) {
        std::swap(ops[j], ops[j - 1]);
        term.coefficient = -term.coefficient;
      }
      ++dst;
    }
  }
}

// Build spinor H - E_closed normal-ordered wrt closed inactive core I:
//   sum_{p,q} f_core[p,q] :a†_p a_q:_I + 1/4 sum_{p,q,r,s} v[p,q,r,s] :a†_p
//   a†_q a_s a_r:_I
// Domain filters allow selecting active-only H_act, omitting H_act, or omitting
// EEEE.
template <class Pred1, class Pred2>
inline MRSpinorExpression MRMakeSpinorHamiltonian(
    bool use_fock_tensor, Pred1&& allow1, Pred2&& allow2,
    std::pmr::memory_resource* resource) {
  MRSpinorExpression expr(resource);
  const std::array domains{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                           MROrbitalDomain::kExternal};
  for (auto d0 : domains) {
    for (auto d1 : domains) {
      if (!allow1(d0, d1))
        continue;
      const auto p = MRMakeIndex(500, d0);
      const auto q = MRMakeIndex(501, d1);
      MRSpinorTerm t(resource);
      t.operators.push_back({p, WickOperator::kCreation});
      t.operators.push_back({q, WickOperator::kAnnihilation});
      MRSpinorNormalOrderInactive(t);
      const std::array axes{p, q};
      const auto id =
          use_fock_tensor ? MRFockTensor(d0, d1) : MROneBodyTensor(d0, d1);
      t.tensors.emplace_back(id, axes, false, 0, resource);
      t.summed.push_back(p);
      t.summed.push_back(q);
      expr.push_back(std::move(t));
    }
  }
  for (auto d0 : domains) {
    for (auto d1 : domains) {
      for (auto d2 : domains) {
        for (auto d3 : domains) {
          if (!allow2(d0, d1, d2, d3))
            continue;
          const auto p = MRMakeIndex(510, d0);
          const auto q = MRMakeIndex(511, d1);
          const auto r = MRMakeIndex(512, d2);
          const auto s = MRMakeIndex(513, d3);
          MRSpinorTerm t(resource);
          t.coefficient = {WickRational{1, 4}, WickRational{}};
          t.operators.push_back({p, WickOperator::kCreation});
          t.operators.push_back({q, WickOperator::kCreation});
          t.operators.push_back({s, WickOperator::kAnnihilation});
          t.operators.push_back({r, WickOperator::kAnnihilation});
          MRSpinorNormalOrderInactive(t);
          const std::array axes{p, q, r, s};
          t.tensors.emplace_back(MRInteractionTensor(d0, d1, d2, d3), axes,
                                 false, (d0 == d1 && d2 == d3) ? 2UZ : 0UZ,
                                 resource);
          t.summed.insert(t.summed.end(), axes.begin(), axes.end());
          expr.push_back(std::move(t));
        }
      }
    }
  }
  return expr;
}

// Build spin-free H - E_closed normal-ordered wrt doubly-occupied inactive core
// I:
//   sum_{p,q} f_core[p,q] :E_{pq}:_I + 1/2 sum_{p,q,r,s} (pq|rs) :e_{pq,rs}:_I
// using exact unitary-group identities:
//   :E_{pq}:_I = E_{pq} - 2 delta_{p,q in I}
//   :e_{pq,rs}:_I = E_{pq} E_{rs} - delta_{qr} E_{ps}
//                   - 2 delta_{p,q in I} E_{rs} - 2 delta_{r,s in I} E_{pq}
//                   + delta_{p,s in I} E_{rq} + delta_{r,q in I} E_{ps}
//                   + (4 delta_{p,q in I} delta_{r,s in I} - 2 delta_{p,s in I}
//                   delta_{r,q in I}).
template <class Pred1, class Pred2>
inline MRSpinFreeExpression MRMakeSpinFreeHamiltonian(
    bool use_fock_tensor, Pred1&& allow1, Pred2&& allow2,
    std::pmr::memory_resource* resource) {
  MRSpinFreeExpression expr(resource);
  const std::array domains{MROrbitalDomain::kInactive, MROrbitalDomain::kActive,
                           MROrbitalDomain::kExternal};
  for (auto d0 : domains) {
    for (auto d1 : domains) {
      if (!allow1(d0, d1))
        continue;
      const auto p = MRMakeIndex(500, d0);
      const auto q = MRMakeIndex(501, d1);
      const std::array axes{p, q};
      const auto id =
          use_fock_tensor ? MRFockTensor(d0, d1) : MROneBodyTensor(d0, d1);
      // E_{pq}
      {
        MRSpinFreeTerm t(resource);
        t.generators.push_back({p, q});
        t.tensors.emplace_back(id, axes, false, 0, resource);
        t.summed.push_back(p);
        t.summed.push_back(q);
        expr.push_back(std::move(t));
      }
      // - 2 delta_{p, q in I}
      if (d0 == MROrbitalDomain::kInactive &&
          d1 == MROrbitalDomain::kInactive) {
        MRSpinFreeTerm t(resource);
        t.coefficient = {WickRational{-2}, WickRational{}};
        t.deltas.push_back({p, q});
        t.tensors.emplace_back(id, axes, false, 0, resource);
        t.summed.push_back(p);
        t.summed.push_back(q);
        expr.push_back(std::move(t));
      }
    }
  }
  for (auto d0 : domains) {
    for (auto d1 : domains) {
      for (auto d2 : domains) {
        for (auto d3 : domains) {
          if (!allow2(d0, d1, d2, d3))
            continue;
          const auto p = MRMakeIndex(510, d0);
          const auto q = MRMakeIndex(511, d1);
          const auto r = MRMakeIndex(512, d2);
          const auto s = MRMakeIndex(513, d3);
          const std::array axes{p, q, r, s};
          const auto id = MRInteractionTensor(d0, d1, d2, d3);
          const auto add_term = [&](WickRational c,
                                    std::initializer_list<MRGenerator> gens,
                                    std::initializer_list<WickDelta> ds) {
            MRSpinFreeTerm t(resource);
            t.coefficient = {c, WickRational{}};
            t.generators.assign(gens.begin(), gens.end());
            t.deltas.assign(ds.begin(), ds.end());
            t.tensors.emplace_back(id, axes, false, 0, resource);
            t.summed.insert(t.summed.end(), axes.begin(), axes.end());
            expr.push_back(std::move(t));
          };
          // +1/2 E_{pq} E_{rs}
          add_term(WickRational{1, 2}, {{p, q}, {r, s}}, {});
          // -1/2 delta_{qr} E_{ps}
          if (d1 == d2) {
            add_term(WickRational{-1, 2}, {{p, s}}, {{q, r}});
          }
          const bool pq_i = (d0 == MROrbitalDomain::kInactive &&
                             d1 == MROrbitalDomain::kInactive);
          const bool rs_i = (d2 == MROrbitalDomain::kInactive &&
                             d3 == MROrbitalDomain::kInactive);
          const bool ps_i = (d0 == MROrbitalDomain::kInactive &&
                             d3 == MROrbitalDomain::kInactive);
          const bool rq_i = (d2 == MROrbitalDomain::kInactive &&
                             d1 == MROrbitalDomain::kInactive);
          // -2 * 1/2 delta_{p,q in I} E_{rs} = -1 delta_{pq} E_{rs}
          if (pq_i)
            add_term(WickRational{-1, 1}, {{r, s}}, {{p, q}});
          // -2 * 1/2 delta_{r,s in I} E_{pq} = -1 delta_{rs} E_{pq}
          if (rs_i)
            add_term(WickRational{-1, 1}, {{p, q}}, {{r, s}});
          // +1/2 delta_{p,s in I} E_{rq}
          if (ps_i)
            add_term(WickRational{1, 2}, {{r, q}}, {{p, s}});
          // +1/2 delta_{r,q in I} E_{ps}
          if (rq_i)
            add_term(WickRational{1, 2}, {{p, s}}, {{r, q}});
          // +1/2 * (4 delta_{pq} delta_{rs} - 2 delta_{ps} delta_{rq})
          if (pq_i && rs_i)
            add_term(WickRational{2, 1}, {}, {{p, q}, {r, s}});
          if (ps_i && rq_i)
            add_term(WickRational{-1, 1}, {}, {{p, s}, {r, q}});
        }
      }
    }
  }
  return expr;
}

// ============================================================================
// 2. Excitation Operator Constructors (Spinor & Scalar)
// ============================================================================

inline MRSpinorTerm MRSpinorChannelOp(std::size_t channel,
                                      std::span<const WickIndex> idx,
                                      std::pmr::memory_resource* resource) {
  MRSpinorTerm t(resource);
  const auto C = WickOperator::kCreation;
  const auto D = WickOperator::kAnnihilation;
  switch (channel) {
    case 0:  // CCVV: a†_r a†_s a_j a_i, idx=(i,j,r,s)
      t.operators = {{idx[2], C}, {idx[3], C}, {idx[1], D}, {idx[0], D}};
      break;
    case 1:  // CAVV: a†_r a†_s a_a a_i, idx=(i,a,r,s)
      t.operators = {{idx[2], C}, {idx[3], C}, {idx[1], D}, {idx[0], D}};
      break;
    case 2:  // CCAV: a†_r a†_a a_j a_i, idx=(i,j,a,r)
      t.operators = {{idx[3], C}, {idx[2], C}, {idx[1], D}, {idx[0], D}};
      break;
    case 3:  // AAVV: a†_r a†_s a_b a_a, idx=(a,b,r,s)
      t.operators = {{idx[2], C}, {idx[3], C}, {idx[1], D}, {idx[0], D}};
      break;
    case 4:  // CCAA: a†_a a†_b a_j a_i, idx=(i,j,a,b)
      t.operators = {{idx[2], C}, {idx[3], C}, {idx[1], D}, {idx[0], D}};
      break;
    case 5:  // CAAV1: a†_r a_i, idx=(i,r)
      t.operators = {{idx[1], C}, {idx[0], D}};
      break;
    case 6:  // CAAV2: a†_r a†_a a_b a_i, idx=(i,a,b,r)
      t.operators = {{idx[3], C}, {idx[1], C}, {idx[2], D}, {idx[0], D}};
      break;
    case 7:  // AAAV1: a†_r a_a, idx=(a,r)
      t.operators = {{idx[1], C}, {idx[0], D}};
      break;
    case 8:  // AAAV2: a†_r a†_a a_c a_b, idx=(a,b,c,r)
      t.operators = {{idx[3], C}, {idx[0], C}, {idx[2], D}, {idx[1], D}};
      break;
    case 9:  // CAAA1: a†_a a_i, idx=(i,a)
      t.operators = {{idx[1], C}, {idx[0], D}};
      break;
    case 10:  // CAAA2: a†_a a†_b a_c a_i, idx=(i,a,b,c)
      t.operators = {{idx[1], C}, {idx[2], C}, {idx[3], D}, {idx[0], D}};
      break;
    default:
      ArrayRequire(false, ArrayErrorCode::kBounds);
  }
  return t;
}

inline MRSpinFreeTerm MRScalarChannelOp(std::size_t channel,
                                        std::span<const WickIndex> idx,
                                        std::pmr::memory_resource* resource) {
  MRSpinFreeTerm t(resource);
  switch (channel) {
    case 0:  // CCVV: E_{ri} E_{sj}, idx=(i,j,r,s)
      t.generators = {{idx[2], idx[0]}, {idx[3], idx[1]}};
      break;
    case 1:  // CAVV: E_{ri} E_{sa}, idx=(i,a,r,s)
      t.generators = {{idx[2], idx[0]}, {idx[3], idx[1]}};
      break;
    case 2:  // CCAV: E_{rj} E_{ai}, idx=(i,j,a,r)
      t.generators = {{idx[3], idx[1]}, {idx[2], idx[0]}};
      break;
    case 3:  // AAVV: E_{rb} E_{sa}, idx=(a,b,r,s)
      t.generators = {{idx[2], idx[1]}, {idx[3], idx[0]}};
      break;
    case 4:  // CCAA: E_{bi} E_{aj}, idx=(i,j,a,b)
      t.generators = {{idx[3], idx[0]}, {idx[2], idx[1]}};
      break;
    case 5:  // CAAV0: E_{ri}, idx=(i,r)
      t.generators = {{idx[1], idx[0]}};
      break;
    case 6:  // CAAV1: E_{ri} E_{ab}, idx=(i,a,b,r)
      t.generators = {{idx[3], idx[0]}, {idx[1], idx[2]}};
      break;
    case 7:  // CAAV2: E_{ai} E_{rb}, idx=(i,a,b,r)
      t.generators = {{idx[1], idx[0]}, {idx[3], idx[2]}};
      break;
    case 8:  // AAAV1: E_{ra}, idx=(a,r)
      t.generators = {{idx[1], idx[0]}};
      break;
    case 9:  // AAAV2: E_{rb} E_{ac}, idx=(a,b,c,r)
      t.generators = {{idx[3], idx[1]}, {idx[0], idx[2]}};
      break;
    case 10:  // CAAA1: E_{ai}, idx=(i,a)
      t.generators = {{idx[1], idx[0]}};
      break;
    case 11:  // CAAA2: E_{bi} E_{ac}, idx=(i,a,b,c)
      t.generators = {{idx[2], idx[0]}, {idx[1], idx[3]}};
      break;
    default:
      ArrayRequire(false, ArrayErrorCode::kBounds);
  }
  return t;
}

// ============================================================================
// 3. Active-Only Metric (M_act), Dyall Commutator (K_act), and Active Fock
// (F_act)
// ============================================================================

enum class ICActiveKernelKind : std::uint8_t {
  kMetric = 0,      // <B | O† O | A>
  kDyall = 1,       // <B | O† [H_act, O] | A>
  kActiveFock = 2,  // <B | O† F_AA O | A>
};

// Build fixed spectator spinor operator for sector + component using active
// indices `act` and fixed distinct spectators i0, j0, r0, s0.
inline MRSpinorExpression MRSpinorActiveOp(
    ICSector sector, std::size_t comp, std::span<const WickIndex> act,
    std::pmr::memory_resource* resource) {
  const auto i0 =
      MRMakeIndex(kMRFixedSpectatorLabelBase + 0, MROrbitalDomain::kInactive);
  const auto j0 =
      MRMakeIndex(kMRFixedSpectatorLabelBase + 1, MROrbitalDomain::kInactive);
  const auto r0 =
      MRMakeIndex(kMRFixedSpectatorLabelBase + 10, MROrbitalDomain::kExternal);
  const auto s0 =
      MRMakeIndex(kMRFixedSpectatorLabelBase + 11, MROrbitalDomain::kExternal);
  MRSpinorExpression expr(resource);
  switch (sector) {
    case ICSector::kCCVV: {
      const std::array idx{i0, j0, r0, s0};
      expr.push_back(MRSpinorChannelOp(0, idx, resource));
      break;
    }
    case ICSector::kCAVV: {
      const std::array idx{i0, act[0], r0, s0};
      expr.push_back(MRSpinorChannelOp(1, idx, resource));
      break;
    }
    case ICSector::kCCAV: {
      const std::array idx{i0, j0, act[0], r0};
      expr.push_back(MRSpinorChannelOp(2, idx, resource));
      break;
    }
    case ICSector::kAAVV: {
      const std::array idx{act[0], act[1], r0, s0};
      expr.push_back(MRSpinorChannelOp(3, idx, resource));
      break;
    }
    case ICSector::kCCAA: {
      const std::array idx{i0, j0, act[0], act[1]};
      expr.push_back(MRSpinorChannelOp(4, idx, resource));
      break;
    }
    case ICSector::kCAAV:
      if (comp == 0) {
        const std::array idx{i0, r0};
        expr.push_back(MRSpinorChannelOp(5, idx, resource));
      } else {
        const std::array idx{i0, act[0], act[1], r0};
        expr.push_back(MRSpinorChannelOp(6, idx, resource));
      }
      break;
    case ICSector::kAAAV:
      if (comp == 0) {
        const std::array idx{act[0], r0};
        expr.push_back(MRSpinorChannelOp(7, idx, resource));
      } else {
        const std::array idx{act[0], act[1], act[2], r0};
        expr.push_back(MRSpinorChannelOp(8, idx, resource));
      }
      break;
    case ICSector::kCAAA:
      if (comp == 0) {
        const std::array idx{i0, act[0]};
        expr.push_back(MRSpinorChannelOp(9, idx, resource));
      } else {
        const std::array idx{i0, act[0], act[1], act[2]};
        expr.push_back(MRSpinorChannelOp(10, idx, resource));
      }
      break;
    default:
      ArrayRequire(false, ArrayErrorCode::kBounds);
  }
  return expr;
}

// Build fixed spectator scalar spin-free family operator (without the overall
// rational/sqrt(2) pair normalization factor, whose square is applied cleanly
// as an exact WickRational when evaluating O† (...) O).
// Setting equal_i / equal_r tests i0 == j0 or r0 == s0 invariance!
inline std::pair<MRSpinFreeExpression, WickRational> MRScalarActiveOp(
    ICScalarFamily family, std::size_t comp, std::span<const WickIndex> act,
    bool equal_i, bool equal_r, std::pmr::memory_resource* resource) {
  const auto i0 =
      MRMakeIndex(kMRFixedSpectatorLabelBase + 0, MROrbitalDomain::kInactive);
  const auto j0 = MRMakeIndex(kMRFixedSpectatorLabelBase + (equal_i ? 0 : 1),
                              MROrbitalDomain::kInactive);
  const auto r0 =
      MRMakeIndex(kMRFixedSpectatorLabelBase + 10, MROrbitalDomain::kExternal);
  const auto s0 = MRMakeIndex(kMRFixedSpectatorLabelBase + (equal_r ? 10 : 11),
                              MROrbitalDomain::kExternal);
  MRSpinFreeExpression expr(resource);
  const auto add_pair = [&](std::size_t ch, std::array<WickIndex, 4> a,
                            std::array<WickIndex, 4> b, int sign) {
    expr.push_back(MRScalarChannelOp(ch, a, resource));
    auto t2 = MRScalarChannelOp(ch, b, resource);
    if (sign < 0)
      t2.coefficient = -t2.coefficient;
    expr.push_back(std::move(t2));
  };
  const WickRational plus_scale_sq_i{1, equal_i ? 8 : 4};
  const WickRational plus_scale_sq_r{1, equal_r ? 8 : 4};
  const WickRational plus_scale_sq_ir{
      1, 4 * (equal_i ? 2 : 1) * (equal_r ? 2 : 1)};
  const WickRational minus_scale_sq{1, 4};

  switch (family) {
    case ICScalarFamily::kCCVVPlus:
      add_pair(0, {i0, j0, r0, s0}, {i0, j0, s0, r0}, +1);
      return {std::move(expr), plus_scale_sq_ir};
    case ICScalarFamily::kCCVVMinus:
      add_pair(0, {i0, j0, r0, s0}, {i0, j0, s0, r0}, -1);
      return {std::move(expr), minus_scale_sq};
    case ICScalarFamily::kCAVVPlus:
      add_pair(1, {i0, act[0], r0, s0}, {i0, act[0], s0, r0}, +1);
      return {std::move(expr), plus_scale_sq_r};
    case ICScalarFamily::kCAVVMinus:
      add_pair(1, {i0, act[0], r0, s0}, {i0, act[0], s0, r0}, -1);
      return {std::move(expr), minus_scale_sq};
    case ICScalarFamily::kCCAVPlus:
      add_pair(2, {i0, j0, act[0], r0}, {j0, i0, act[0], r0}, +1);
      return {std::move(expr), plus_scale_sq_i};
    case ICScalarFamily::kCCAVMinus:
      add_pair(2, {i0, j0, act[0], r0}, {j0, i0, act[0], r0}, -1);
      return {std::move(expr), minus_scale_sq};
    case ICScalarFamily::kAAVVPlus:
      add_pair(3, {act[0], act[1], r0, s0}, {act[0], act[1], s0, r0}, +1);
      return {std::move(expr), plus_scale_sq_r};
    case ICScalarFamily::kAAVVMinus:
      add_pair(3, {act[0], act[1], r0, s0}, {act[0], act[1], s0, r0}, -1);
      return {std::move(expr), minus_scale_sq};
    case ICScalarFamily::kCCAAPlus:
      add_pair(4, {i0, j0, act[0], act[1]}, {j0, i0, act[0], act[1]}, +1);
      return {std::move(expr), plus_scale_sq_i};
    case ICScalarFamily::kCCAAMinus:
      add_pair(4, {i0, j0, act[0], act[1]}, {j0, i0, act[0], act[1]}, -1);
      return {std::move(expr), minus_scale_sq};
    case ICScalarFamily::kCAAV:
      if (comp == 0) {
        const std::array idx{i0, r0};
        expr.push_back(MRScalarChannelOp(5, idx, resource));
      } else if (comp == 1) {
        const std::array idx{i0, act[0], act[1], r0};
        expr.push_back(MRScalarChannelOp(6, idx, resource));
      } else {
        const std::array idx{i0, act[0], act[1], r0};
        expr.push_back(MRScalarChannelOp(7, idx, resource));
      }
      return {std::move(expr), WickRational{1}};
    case ICScalarFamily::kAAAV:
      if (comp == 0) {
        const std::array idx{act[0], r0};
        expr.push_back(MRScalarChannelOp(8, idx, resource));
      } else {
        const std::array idx{act[0], act[1], act[2], r0};
        expr.push_back(MRScalarChannelOp(9, idx, resource));
      }
      return {std::move(expr), WickRational{1}};
    case ICScalarFamily::kCAAA:
      if (comp == 0) {
        const std::array idx{i0, act[0]};
        expr.push_back(MRScalarChannelOp(10, idx, resource));
      } else {
        const std::array idx{i0, act[0], act[1], act[2]};
        expr.push_back(MRScalarChannelOp(11, idx, resource));
      }
      return {std::move(expr), WickRational{1}};
  }
  ArrayRequire(false, ArrayErrorCode::kBounds);
  return {std::move(expr), WickRational{1}};
}

inline std::pmr::vector<TensorEquation> MakeICSpinorActiveEquations(
    ICActiveKernelKind kind, std::pmr::memory_resource* resource) {
  std::pmr::vector<TensorEquation> equations(resource);
  equations.reserve(kICSpinorActiveBlockCount);

  MRSpinorExpression op_mid(resource);
  if (kind == ICActiveKernelKind::kDyall) {
    op_mid = MRMakeSpinorHamiltonian(
        false,
        [](MROrbitalDomain a, MROrbitalDomain b) {
          return a == MROrbitalDomain::kActive && b == MROrbitalDomain::kActive;
        },
        [](MROrbitalDomain a, MROrbitalDomain b, MROrbitalDomain c,
           MROrbitalDomain d) {
          return a == MROrbitalDomain::kActive &&
                 b == MROrbitalDomain::kActive &&
                 c == MROrbitalDomain::kActive && d == MROrbitalDomain::kActive;
        },
        resource);
  } else if (kind == ICActiveKernelKind::kActiveFock) {
    op_mid = MRMakeSpinorHamiltonian(
        true,
        [](MROrbitalDomain a, MROrbitalDomain b) {
          return a == MROrbitalDomain::kActive && b == MROrbitalDomain::kActive;
        },
        [](MROrbitalDomain, MROrbitalDomain, MROrbitalDomain, MROrbitalDomain) {
          return false;
        },
        resource);
  }

  for (std::size_t blk = 0; blk < kICSpinorActiveBlockCount; ++blk) {
    const auto& desc = kICSpinorActiveBlocks[blk];
    std::pmr::vector<WickIndex> out_axes(resource);
    for (std::size_t k = 0; k < desc.bra_arity + desc.ket_arity; ++k) {
      out_axes.push_back(MRMakeIndex(k, MROrbitalDomain::kActive));
    }
    const auto bra_act =
        std::span<const WickIndex>(out_axes).first(desc.bra_arity);
    const auto ket_act =
        std::span<const WickIndex>(out_axes).last(desc.ket_arity);

    auto bra_raw =
        MRSpinorActiveOp(desc.sector, desc.bra_comp, bra_act, resource);
    MRSpinorExpression bra(resource);
    for (const auto& t : bra_raw)
      bra.push_back(t.Adjoint(resource));
    auto ket = MRSpinorActiveOp(desc.sector, desc.ket_comp, ket_act, resource);

    MRSpinorExpression full(resource);
    if (kind == ICActiveKernelKind::kMetric) {
      full = MRSpinorMultiply(bra, ket, out_axes, resource);
    } else if (kind == ICActiveKernelKind::kDyall) {
      auto comm = MRSpinorCommutator(op_mid, ket, out_axes, resource);
      full = MRSpinorMultiply(bra, comm, out_axes, resource);
    } else {
      auto mid_ket = MRSpinorMultiply(op_mid, ket, out_axes, resource);
      full = MRSpinorMultiply(bra, mid_ket, out_axes, resource);
    }
    auto eq = MRSpinorExpectationToEquation(
        full, {MROutputTensor(blk), out_axes}, resource);
    ArrayRequire(MRMaxRDMRank(eq) <= 4, ArrayErrorCode::kExpression);
    equations.push_back(std::move(eq));
  }
  return equations;
}

inline std::pmr::vector<TensorEquation> MakeICScalarActiveEquations(
    ICActiveKernelKind kind, std::pmr::memory_resource* resource,
    bool verify_pair_invariance = true) {
  std::pmr::vector<TensorEquation> equations(resource);
  equations.reserve(kICScalarActiveBlockCount);

  MRSpinFreeExpression op_mid(resource);
  if (kind == ICActiveKernelKind::kDyall) {
    op_mid = MRMakeSpinFreeHamiltonian(
        false,
        [](MROrbitalDomain a, MROrbitalDomain b) {
          return a == MROrbitalDomain::kActive && b == MROrbitalDomain::kActive;
        },
        [](MROrbitalDomain a, MROrbitalDomain b, MROrbitalDomain c,
           MROrbitalDomain d) {
          return a == MROrbitalDomain::kActive &&
                 b == MROrbitalDomain::kActive &&
                 c == MROrbitalDomain::kActive && d == MROrbitalDomain::kActive;
        },
        resource);
  } else if (kind == ICActiveKernelKind::kActiveFock) {
    op_mid = MRMakeSpinFreeHamiltonian(
        true,
        [](MROrbitalDomain a, MROrbitalDomain b) {
          return a == MROrbitalDomain::kActive && b == MROrbitalDomain::kActive;
        },
        [](MROrbitalDomain, MROrbitalDomain, MROrbitalDomain, MROrbitalDomain) {
          return false;
        },
        resource);
  }

  const auto build_one = [&](std::size_t blk, bool equal_i,
                             bool equal_r) -> TensorEquation {
    const auto& desc = kICScalarActiveBlocks[blk];
    std::pmr::vector<WickIndex> out_axes(resource);
    for (std::size_t k = 0; k < desc.bra_arity + desc.ket_arity; ++k) {
      out_axes.push_back(MRMakeIndex(k, MROrbitalDomain::kActive));
    }
    const auto bra_act =
        std::span<const WickIndex>(out_axes).first(desc.bra_arity);
    const auto ket_act =
        std::span<const WickIndex>(out_axes).last(desc.ket_arity);

    auto [bra_raw, scale_sq] = MRScalarActiveOp(
        desc.family, desc.bra_comp, bra_act, equal_i, equal_r, resource);
    MRSpinFreeExpression bra(resource);
    for (const auto& t : bra_raw)
      bra.push_back(t.Adjoint(resource));
    auto [ket, scale_sq_k] = MRScalarActiveOp(
        desc.family, desc.ket_comp, ket_act, equal_i, equal_r, resource);
    ArrayRequire(scale_sq == scale_sq_k, ArrayErrorCode::kExpression);

    MRSpinFreeExpression full(resource);
    if (kind == ICActiveKernelKind::kMetric) {
      full = MRSpinFreeMultiply(bra, ket, out_axes, resource);
    } else if (kind == ICActiveKernelKind::kDyall) {
      auto comm = MRSpinFreeCommutator(op_mid, ket, out_axes, resource);
      full = MRSpinFreeMultiply(bra, comm, out_axes, resource);
    } else {
      auto mid_ket = MRSpinFreeMultiply(op_mid, ket, out_axes, resource);
      full = MRSpinFreeMultiply(bra, mid_ket, out_axes, resource);
    }
    for (auto& t : full) {
      t.coefficient = t.coefficient * WickExactScalar{scale_sq, WickRational{}};
    }
    auto eq = MRSpinFreeExpectationToEquation(
        full, {MROutputTensor(blk), out_axes}, resource);
    ArrayRequire(MRMaxRDMRank(eq) <= 4, ArrayErrorCode::kExpression);
    return eq;
  };

  for (std::size_t blk = 0; blk < kICScalarActiveBlockCount; ++blk) {
    auto eq = build_one(blk, false, false);
    if (verify_pair_invariance) {
      const auto fam = kICScalarActiveBlocks[blk].family;
      const auto check_eq = [&](bool ei, bool er) {
        const auto alt = build_one(blk, ei, er);
        ArrayRequire(eq.Terms().size() == alt.Terms().size(),
                     ArrayErrorCode::kExpression);
        for (const auto& a : eq.Terms()) {
          const bool found =
              std::ranges::any_of(alt.Terms(), [&](const auto& b) {
                return a.SameForm(b) && a.Coefficient() == b.Coefficient();
              });
          ArrayRequire(found, ArrayErrorCode::kExpression);
        }
      };
      if (fam == ICScalarFamily::kCCVVPlus) {
        check_eq(true, false);
        check_eq(false, true);
        check_eq(true, true);
      } else if (fam == ICScalarFamily::kCAVVPlus ||
                 fam == ICScalarFamily::kAAVVPlus) {
        check_eq(false, true);
      } else if (fam == ICScalarFamily::kCCAVPlus ||
                 fam == ICScalarFamily::kCCAAPlus) {
        check_eq(true, false);
      }
    }
    equations.push_back(std::move(eq));
  }
  return equations;
}

// ============================================================================
// 4. RHS Source Equations: B[ch] = <Psi_B | O_ch† (H - E_closed) | Psi_A>
// ============================================================================

inline std::pmr::vector<TensorEquation> MakeICSpinorRHSEquations(
    std::pmr::memory_resource* resource) {
  auto ham = MRMakeSpinorHamiltonian(
      false,
      [](MROrbitalDomain d0, MROrbitalDomain d1) {
        return (d0 == MROrbitalDomain::kExternal &&
                d1 != MROrbitalDomain::kExternal) ||
               (d0 == MROrbitalDomain::kActive &&
                d1 == MROrbitalDomain::kInactive);
      },
      [](MROrbitalDomain d0, MROrbitalDomain d1, MROrbitalDomain d2,
         MROrbitalDomain d3) {
        // Only terms with net dN_I <= 0, dN_E >= 0 and at least one I/E change.
        const auto c_i = int(d0 == MROrbitalDomain::kInactive) +
                         int(d1 == MROrbitalDomain::kInactive);
        const auto d_i = int(d2 == MROrbitalDomain::kInactive) +
                         int(d3 == MROrbitalDomain::kInactive);
        const auto c_e = int(d0 == MROrbitalDomain::kExternal) +
                         int(d1 == MROrbitalDomain::kExternal);
        const auto d_e = int(d2 == MROrbitalDomain::kExternal) +
                         int(d3 == MROrbitalDomain::kExternal);
        return c_i == 0 && d_e == 0 && (d_i > 0 || c_e > 0);
      },
      resource);

  std::pmr::vector<TensorEquation> equations(resource);
  equations.reserve(kICSpinorChannelCount);
  for (std::size_t ch = 0; ch < kICSpinorChannelCount; ++ch) {
    const auto& desc = kICSpinorChannels[ch];
    std::pmr::vector<WickIndex> out_axes(resource);
    for (std::size_t k = 0; k < desc.arity; ++k) {
      out_axes.push_back(MRMakeIndex(k, desc.domains[k]));
    }
    MRSpinorExpression bra(resource);
    bra.push_back(MRSpinorChannelOp(ch, out_axes, resource).Adjoint(resource));
    // O_ch† |Psi_A> == 0 identically -> O_ch† H |Psi_A> == [O_ch†, H] |Psi_A>.
    auto comm = MRSpinorCommutator(bra, ham, out_axes, resource);
    auto eq = MRSpinorExpectationToEquation(
        comm, {MROutputTensor(ch), out_axes}, resource);
    ArrayRequire(MRMaxRDMRank(eq) <= 3, ArrayErrorCode::kExpression);
    equations.push_back(std::move(eq));
  }
  return equations;
}

inline std::pmr::vector<TensorEquation> MakeICScalarRHSEquations(
    std::pmr::memory_resource* resource) {
  auto ham = MRMakeSpinFreeHamiltonian(
      false,
      [](MROrbitalDomain d0, MROrbitalDomain d1) {
        return (d0 == MROrbitalDomain::kExternal &&
                d1 != MROrbitalDomain::kExternal) ||
               (d0 == MROrbitalDomain::kActive &&
                d1 == MROrbitalDomain::kInactive);
      },
      [](MROrbitalDomain d0, MROrbitalDomain d1, MROrbitalDomain d2,
         MROrbitalDomain d3) {
        // In chemists' (d0 d1 | d2 d3), creators are (d0, d2) and annihilators
        // are (d1, d3).
        const auto c_i = int(d0 == MROrbitalDomain::kInactive) +
                         int(d2 == MROrbitalDomain::kInactive);
        const auto d_i = int(d1 == MROrbitalDomain::kInactive) +
                         int(d3 == MROrbitalDomain::kInactive);
        const auto c_e = int(d0 == MROrbitalDomain::kExternal) +
                         int(d2 == MROrbitalDomain::kExternal);
        const auto d_e = int(d1 == MROrbitalDomain::kExternal) +
                         int(d3 == MROrbitalDomain::kExternal);
        return c_i == 0 && d_e == 0 && (d_i > 0 || c_e > 0);
      },
      resource);

  std::pmr::vector<TensorEquation> equations(resource);
  equations.reserve(kICScalarChannelCount);
  for (std::size_t ch = 0; ch < kICScalarChannelCount; ++ch) {
    const auto& desc = kICScalarChannels[ch];
    std::pmr::vector<WickIndex> out_axes(resource);
    for (std::size_t k = 0; k < desc.arity; ++k) {
      out_axes.push_back(MRMakeIndex(k, desc.domains[k]));
    }
    MRSpinFreeExpression bra(resource);
    bra.push_back(MRScalarChannelOp(ch, out_axes, resource).Adjoint(resource));
    auto comm = MRSpinFreeCommutator(bra, ham, out_axes, resource);
    auto eq = MRSpinFreeExpectationToEquation(
        comm, {MROutputTensor(ch), out_axes}, resource);
    ArrayRequire(MRMaxRDMRank(eq) <= 3, ArrayErrorCode::kExpression);
    equations.push_back(std::move(eq));
  }
  return equations;
}

// ============================================================================
// 5. Matrix-Free CASPT2 Off-Diagonal Full-Fock Action (all 26 cross-class
// pairs)
// ============================================================================

inline std::pmr::vector<TensorEquation> MakeICSpinorCASPT2OffDiagEquations(
    std::pmr::memory_resource* resource) {
  // Only off-diagonal Fock blocks (d0 != d1) couple distinct external sectors.
  auto f_off = MRMakeSpinorHamiltonian(
      true, [](MROrbitalDomain d0, MROrbitalDomain d1) { return d0 != d1; },
      [](MROrbitalDomain, MROrbitalDomain, MROrbitalDomain, MROrbitalDomain) {
        return false;
      },
      resource);

  std::pmr::vector<TensorEquation> equations(resource);
  equations.reserve(kICSpinorChannelCount);
  for (std::size_t bra_ch = 0; bra_ch < kICSpinorChannelCount; ++bra_ch) {
    const auto& bdesc = kICSpinorChannels[bra_ch];
    std::pmr::vector<WickIndex> out_axes(resource);
    for (std::size_t k = 0; k < bdesc.arity; ++k) {
      out_axes.push_back(MRMakeIndex(k, bdesc.domains[k]));
    }
    MRSpinorExpression bra(resource);
    bra.push_back(
        MRSpinorChannelOp(bra_ch, out_axes, resource).Adjoint(resource));

    MRSpinorExpression total(resource);
    const auto db = ICSectorDeltaParticles(bdesc.sector);
    for (std::size_t ket_ch = 0; ket_ch < kICSpinorChannelCount; ++ket_ch) {
      const auto& kdesc = kICSpinorChannels[ket_ch];
      if (kdesc.sector == bdesc.sector)
        continue;
      const auto dk = ICSectorDeltaParticles(kdesc.sector);
      const int l1 = std::abs(db[0] - dk[0]) + std::abs(db[1] - dk[1]) +
                     std::abs(db[2] - dk[2]);
      if (l1 != 2)
        continue;  // 1-body F_off changes exactly 2 particle counts.

      std::pmr::vector<WickIndex> ket_axes(resource);
      for (std::size_t k = 0; k < kdesc.arity; ++k) {
        ket_axes.push_back(MRMakeIndex(20 + k, kdesc.domains[k]));
      }
      MRSpinorExpression ket(resource);
      auto kt = MRSpinorChannelOp(ket_ch, ket_axes, resource);
      kt.tensors.emplace_back(MRAmplitudeTensor(ket_ch), ket_axes, false, 0,
                              resource);
      kt.summed.assign(ket_axes.begin(), ket_axes.end());
      ket.push_back(std::move(kt));

      auto mid = MRSpinorMultiply(f_off, ket, out_axes, resource);
      auto prod = MRSpinorMultiply(bra, mid, out_axes, resource);
      for (auto& t : prod)
        total.push_back(std::move(t));
    }
    auto eq = MRSpinorExpectationToEquation(
        total, {MROutputTensor(bra_ch), out_axes}, resource);
    ArrayRequire(MRMaxRDMRank(eq) <= 3, ArrayErrorCode::kExpression);
    equations.push_back(std::move(eq));
  }
  return equations;
}

inline std::pmr::vector<TensorEquation> MakeICScalarCASPT2OffDiagEquations(
    std::pmr::memory_resource* resource) {
  auto f_off = MRMakeSpinFreeHamiltonian(
      true, [](MROrbitalDomain d0, MROrbitalDomain d1) { return d0 != d1; },
      [](MROrbitalDomain, MROrbitalDomain, MROrbitalDomain, MROrbitalDomain) {
        return false;
      },
      resource);

  std::pmr::vector<TensorEquation> equations(resource);
  equations.reserve(kICScalarChannelCount);
  for (std::size_t bra_ch = 0; bra_ch < kICScalarChannelCount; ++bra_ch) {
    const auto& bdesc = kICScalarChannels[bra_ch];
    std::pmr::vector<WickIndex> out_axes(resource);
    for (std::size_t k = 0; k < bdesc.arity; ++k) {
      out_axes.push_back(MRMakeIndex(k, bdesc.domains[k]));
    }
    MRSpinFreeExpression bra(resource);
    bra.push_back(
        MRScalarChannelOp(bra_ch, out_axes, resource).Adjoint(resource));

    MRSpinFreeExpression total(resource);
    const auto db = ICSectorDeltaParticles(bdesc.sector);
    for (std::size_t ket_ch = 0; ket_ch < kICScalarChannelCount; ++ket_ch) {
      const auto& kdesc = kICScalarChannels[ket_ch];
      if (kdesc.sector == bdesc.sector)
        continue;
      const auto dk = ICSectorDeltaParticles(kdesc.sector);
      const int l1 = std::abs(db[0] - dk[0]) + std::abs(db[1] - dk[1]) +
                     std::abs(db[2] - dk[2]);
      if (l1 != 2)
        continue;

      std::pmr::vector<WickIndex> ket_axes(resource);
      for (std::size_t k = 0; k < kdesc.arity; ++k) {
        ket_axes.push_back(MRMakeIndex(20 + k, kdesc.domains[k]));
      }
      MRSpinFreeExpression ket(resource);
      auto kt = MRScalarChannelOp(ket_ch, ket_axes, resource);
      kt.tensors.emplace_back(MRAmplitudeTensor(ket_ch), ket_axes, false, 0,
                              resource);
      kt.summed.assign(ket_axes.begin(), ket_axes.end());
      ket.push_back(std::move(kt));

      auto mid = MRSpinFreeMultiply(f_off, ket, out_axes, resource);
      auto prod = MRSpinFreeMultiply(bra, mid, out_axes, resource);
      for (auto& t : prod)
        total.push_back(std::move(t));
    }
    auto eq = MRSpinFreeExpectationToEquation(
        total, {MROutputTensor(bra_ch), out_axes}, resource);
    ArrayRequire(MRMaxRDMRank(eq) <= 3, ArrayErrorCode::kExpression);
    equations.push_back(std::move(eq));
  }
  return equations;
}

// ============================================================================
// 6. Matrix-Free FIC-MRCISD Hamiltonian Action (omitting H_act-diag and EEEE)
// ============================================================================
// For each bra channel:
//   - Same-sector terms (sector(ket) == sector(bra)) evaluate
//       <Psi_B | O_bra† [H_nonact_noEEEE, O_ket] | Psi_A>
//     (H_act commutator is precomputed ONCE in ActiveDyallData, EEEE ladder is
//      applied via budgeted/tiled AO2MO, and S * (H_ref - E_closed) restores
//      the CAS reference energy!).
//   - Cross-sector terms (sector(ket) != sector(bra)) evaluate
//       <Psi_B | O_bra† (H - E_closed) O_ket | Psi_A> directly.
// Every resulting equation has max RDM rank <= 4 identically!

enum class ICMRCISDPart : std::uint8_t {
  kCoreNoEEEE = 0,  // Full sigma minus H_act(diag) and EEEE(diag)
  kEEEELadder = 1,  // Particle-particle EEEE ladder on CCVV, CAVV, AAVV
};

inline std::pmr::vector<TensorEquation> MakeICSpinorMRCISDEquations(
    ICMRCISDPart part, std::pmr::memory_resource* resource) {
  const auto is_all_act_1 = [](MROrbitalDomain a, MROrbitalDomain b) {
    return a == MROrbitalDomain::kActive && b == MROrbitalDomain::kActive;
  };
  const auto is_all_act_2 = [](MROrbitalDomain a, MROrbitalDomain b,
                               MROrbitalDomain c, MROrbitalDomain d) {
    return a == MROrbitalDomain::kActive && b == MROrbitalDomain::kActive &&
           c == MROrbitalDomain::kActive && d == MROrbitalDomain::kActive;
  };
  const auto is_eeee = [](MROrbitalDomain a, MROrbitalDomain b,
                          MROrbitalDomain c, MROrbitalDomain d) {
    return a == MROrbitalDomain::kExternal && b == MROrbitalDomain::kExternal &&
           c == MROrbitalDomain::kExternal && d == MROrbitalDomain::kExternal;
  };

  auto h_diag = MRMakeSpinorHamiltonian(
      false,
      [&](MROrbitalDomain d0, MROrbitalDomain d1) {
        return part == ICMRCISDPart::kCoreNoEEEE && d0 == d1 &&
               !is_all_act_1(d0, d1);
      },
      [&](MROrbitalDomain d0, MROrbitalDomain d1, MROrbitalDomain d2,
          MROrbitalDomain d3) {
        // Diagonal sector needs dN_I == 0 and dN_E == 0.
        const int di = int(d0 == MROrbitalDomain::kInactive) +
                       int(d1 == MROrbitalDomain::kInactive) -
                       int(d2 == MROrbitalDomain::kInactive) -
                       int(d3 == MROrbitalDomain::kInactive);
        const int de = int(d0 == MROrbitalDomain::kExternal) +
                       int(d1 == MROrbitalDomain::kExternal) -
                       int(d2 == MROrbitalDomain::kExternal) -
                       int(d3 == MROrbitalDomain::kExternal);
        if (di != 0 || de != 0)
          return false;
        if (part == ICMRCISDPart::kEEEELadder) {
          return is_eeee(d0, d1, d2, d3);
        }
        return !is_all_act_2(d0, d1, d2, d3) && !is_eeee(d0, d1, d2, d3);
      },
      resource);

  const std::size_t count =
      part == ICMRCISDPart::kEEEELadder ? 4UZ : kICSpinorChannelCount;
  // Note: for EEEE ladder, channels 0(CCVV), 1(CAVV), 3(AAVV) have 2 external
  // particles; channel 2(CCAV) has only 1 external particle (0 terms).
  std::pmr::vector<TensorEquation> equations(resource);
  equations.reserve(count);

  for (std::size_t bra_ch = 0; bra_ch < count; ++bra_ch) {
    const auto& bdesc = kICSpinorChannels[bra_ch];
    std::pmr::vector<WickIndex> out_axes(resource);
    for (std::size_t k = 0; k < bdesc.arity; ++k) {
      out_axes.push_back(MRMakeIndex(k, bdesc.domains[k]));
    }
    MRSpinorExpression bra(resource);
    bra.push_back(
        MRSpinorChannelOp(bra_ch, out_axes, resource).Adjoint(resource));
    MRSpinorExpression total(resource);
    const auto db = ICSectorDeltaParticles(bdesc.sector);

    for (std::size_t ket_ch = 0; ket_ch < kICSpinorChannelCount; ++ket_ch) {
      const auto& kdesc = kICSpinorChannels[ket_ch];
      const bool same_sector = (kdesc.sector == bdesc.sector);
      if (part == ICMRCISDPart::kEEEELadder && !same_sector)
        continue;
      if (part == ICMRCISDPart::kEEEELadder && db[2] < 2)
        continue;

      const auto dk = ICSectorDeltaParticles(kdesc.sector);
      const int di = db[0] - dk[0];
      const int da = db[1] - dk[1];
      const int de = db[2] - dk[2];
      // Particle-number change required from H is (di, da, de) with sum = 0.
      const int pos = std::max(0, di) + std::max(0, da) + std::max(0, de);
      if (pos > 2)
        continue;

      std::pmr::vector<WickIndex> ket_axes(resource);
      for (std::size_t k = 0; k < kdesc.arity; ++k) {
        ket_axes.push_back(MRMakeIndex(20 + k, kdesc.domains[k]));
      }
      MRSpinorExpression ket(resource);
      auto kt = MRSpinorChannelOp(ket_ch, ket_axes, resource);
      kt.tensors.emplace_back(MRAmplitudeTensor(ket_ch), ket_axes, false, 0,
                              resource);
      kt.summed.assign(ket_axes.begin(), ket_axes.end());
      ket.push_back(std::move(kt));

      if (same_sector) {
        auto comm = MRSpinorCommutator(h_diag, ket, out_axes, resource);
        auto prod = MRSpinorMultiply(bra, comm, out_axes, resource);
        for (auto& t : prod)
          total.push_back(std::move(t));
      } else {
        // Filter H blocks strictly to exact (di, de) change for speed!
        auto h_cross = MRMakeSpinorHamiltonian(
            false,
            [&](MROrbitalDomain d0, MROrbitalDomain d1) {
              const int h_di = int(d0 == MROrbitalDomain::kInactive) -
                               int(d1 == MROrbitalDomain::kInactive);
              const int h_de = int(d0 == MROrbitalDomain::kExternal) -
                               int(d1 == MROrbitalDomain::kExternal);
              return h_di == di && h_de == de;
            },
            [&](MROrbitalDomain d0, MROrbitalDomain d1, MROrbitalDomain d2,
                MROrbitalDomain d3) {
              const int h_di = int(d0 == MROrbitalDomain::kInactive) +
                               int(d1 == MROrbitalDomain::kInactive) -
                               int(d2 == MROrbitalDomain::kInactive) -
                               int(d3 == MROrbitalDomain::kInactive);
              const int h_de = int(d0 == MROrbitalDomain::kExternal) +
                               int(d1 == MROrbitalDomain::kExternal) -
                               int(d2 == MROrbitalDomain::kExternal) -
                               int(d3 == MROrbitalDomain::kExternal);
              return h_di == di && h_de == de;
            },
            resource);
        auto mid = MRSpinorMultiply(h_cross, ket, out_axes, resource);
        auto prod = MRSpinorMultiply(bra, mid, out_axes, resource);
        for (auto& t : prod)
          total.push_back(std::move(t));
      }
    }
    auto eq = MRSpinorExpectationToEquation(
        total, {MROutputTensor(bra_ch), out_axes}, resource);
    ArrayRequire(MRMaxRDMRank(eq) <= 4, ArrayErrorCode::kExpression);
    equations.push_back(std::move(eq));
  }
  return equations;
}

inline std::pmr::vector<TensorEquation> MakeICScalarMRCISDEquations(
    ICMRCISDPart part, std::pmr::memory_resource* resource) {
  const auto is_all_act_1 = [](MROrbitalDomain a, MROrbitalDomain b) {
    return a == MROrbitalDomain::kActive && b == MROrbitalDomain::kActive;
  };
  const auto is_all_act_2 = [](MROrbitalDomain a, MROrbitalDomain b,
                               MROrbitalDomain c, MROrbitalDomain d) {
    return a == MROrbitalDomain::kActive && b == MROrbitalDomain::kActive &&
           c == MROrbitalDomain::kActive && d == MROrbitalDomain::kActive;
  };
  const auto is_eeee = [](MROrbitalDomain a, MROrbitalDomain b,
                          MROrbitalDomain c, MROrbitalDomain d) {
    return a == MROrbitalDomain::kExternal && b == MROrbitalDomain::kExternal &&
           c == MROrbitalDomain::kExternal && d == MROrbitalDomain::kExternal;
  };

  auto h_diag = MRMakeSpinFreeHamiltonian(
      false,
      [&](MROrbitalDomain d0, MROrbitalDomain d1) {
        return part == ICMRCISDPart::kCoreNoEEEE && d0 == d1 &&
               !is_all_act_1(d0, d1);
      },
      [&](MROrbitalDomain d0, MROrbitalDomain d1, MROrbitalDomain d2,
          MROrbitalDomain d3) {
        // Chemists' (d0 d1 | d2 d3): creators (d0, d2), annihilators (d1, d3).
        const int di = int(d0 == MROrbitalDomain::kInactive) +
                       int(d2 == MROrbitalDomain::kInactive) -
                       int(d1 == MROrbitalDomain::kInactive) -
                       int(d3 == MROrbitalDomain::kInactive);
        const int de = int(d0 == MROrbitalDomain::kExternal) +
                       int(d2 == MROrbitalDomain::kExternal) -
                       int(d1 == MROrbitalDomain::kExternal) -
                       int(d3 == MROrbitalDomain::kExternal);
        if (di != 0 || de != 0)
          return false;
        if (part == ICMRCISDPart::kEEEELadder) {
          return is_eeee(d0, d1, d2, d3);
        }
        return !is_all_act_2(d0, d1, d2, d3) && !is_eeee(d0, d1, d2, d3);
      },
      resource);

  const std::size_t count =
      part == ICMRCISDPart::kEEEELadder ? 4UZ : kICScalarChannelCount;
  std::pmr::vector<TensorEquation> equations(resource);
  equations.reserve(count);

  for (std::size_t bra_ch = 0; bra_ch < count; ++bra_ch) {
    const auto& bdesc = kICScalarChannels[bra_ch];
    std::pmr::vector<WickIndex> out_axes(resource);
    for (std::size_t k = 0; k < bdesc.arity; ++k) {
      out_axes.push_back(MRMakeIndex(k, bdesc.domains[k]));
    }
    MRSpinFreeExpression bra(resource);
    bra.push_back(
        MRScalarChannelOp(bra_ch, out_axes, resource).Adjoint(resource));
    MRSpinFreeExpression total(resource);
    const auto db = ICSectorDeltaParticles(bdesc.sector);

    for (std::size_t ket_ch = 0; ket_ch < kICScalarChannelCount; ++ket_ch) {
      const auto& kdesc = kICScalarChannels[ket_ch];
      const bool same_sector = (kdesc.sector == bdesc.sector);
      if (part == ICMRCISDPart::kEEEELadder && !same_sector)
        continue;
      if (part == ICMRCISDPart::kEEEELadder && db[2] < 2)
        continue;

      const auto dk = ICSectorDeltaParticles(kdesc.sector);
      const int di = db[0] - dk[0];
      const int da = db[1] - dk[1];
      const int de = db[2] - dk[2];
      const int pos = std::max(0, di) + std::max(0, da) + std::max(0, de);
      if (pos > 2)
        continue;

      std::pmr::vector<WickIndex> ket_axes(resource);
      for (std::size_t k = 0; k < kdesc.arity; ++k) {
        ket_axes.push_back(MRMakeIndex(20 + k, kdesc.domains[k]));
      }
      MRSpinFreeExpression ket(resource);
      auto kt = MRScalarChannelOp(ket_ch, ket_axes, resource);
      kt.tensors.emplace_back(MRAmplitudeTensor(ket_ch), ket_axes, false, 0,
                              resource);
      kt.summed.assign(ket_axes.begin(), ket_axes.end());
      ket.push_back(std::move(kt));

      if (same_sector) {
        auto comm = MRSpinFreeCommutator(h_diag, ket, out_axes, resource);
        auto prod = MRSpinFreeMultiply(bra, comm, out_axes, resource);
        for (auto& t : prod)
          total.push_back(std::move(t));
      } else {
        auto h_cross = MRMakeSpinFreeHamiltonian(
            false,
            [&](MROrbitalDomain d0, MROrbitalDomain d1) {
              const int h_di = int(d0 == MROrbitalDomain::kInactive) -
                               int(d1 == MROrbitalDomain::kInactive);
              const int h_de = int(d0 == MROrbitalDomain::kExternal) -
                               int(d1 == MROrbitalDomain::kExternal);
              return h_di == di && h_de == de;
            },
            [&](MROrbitalDomain d0, MROrbitalDomain d1, MROrbitalDomain d2,
                MROrbitalDomain d3) {
              const int h_di = int(d0 == MROrbitalDomain::kInactive) +
                               int(d2 == MROrbitalDomain::kInactive) -
                               int(d1 == MROrbitalDomain::kInactive) -
                               int(d3 == MROrbitalDomain::kInactive);
              const int h_de = int(d0 == MROrbitalDomain::kExternal) +
                               int(d2 == MROrbitalDomain::kExternal) -
                               int(d1 == MROrbitalDomain::kExternal) -
                               int(d3 == MROrbitalDomain::kExternal);
              return h_di == di && h_de == de;
            },
            resource);
        auto mid = MRSpinFreeMultiply(h_cross, ket, out_axes, resource);
        auto prod = MRSpinFreeMultiply(bra, mid, out_axes, resource);
        for (auto& t : prod)
          total.push_back(std::move(t));
      }
    }
    auto eq = MRSpinFreeExpectationToEquation(
        total, {MROutputTensor(bra_ch), out_axes}, resource);
    ArrayRequire(MRMaxRDMRank(eq) <= 4, ArrayErrorCode::kExpression);
    equations.push_back(std::move(eq));
  }
  return equations;
}

}  // namespace autoqc
#endif  // AUTOQC_IC_EQUATIONS_HPP
