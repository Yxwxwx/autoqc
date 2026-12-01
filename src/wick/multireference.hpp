#ifndef AUTOQC_WICK_MULTIREFERENCE_HPP
#define AUTOQC_WICK_MULTIREFERENCE_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "wick/graph.hpp"
#include "wick/scalar.hpp"
#include "wick/wick.hpp"

namespace autoqc {

// Correlated orbital partition for internally contracted multireference Wick
// algebra. Frozen core orbitals are folded into E_core and h_eff prior to Wick
// evaluation and never appear as symbolic Wick indices.
enum class MROrbitalDomain : std::uint8_t {
  kInactive = 1,
  kActive = 2,
  kExternal = 3,
};

constexpr std::size_t MROrbitalDomainSlot(MROrbitalDomain domain) {
  ArrayRequire(domain >= MROrbitalDomain::kInactive &&
                   domain <= MROrbitalDomain::kExternal,
               ArrayErrorCode::kExpression);
  return static_cast<std::size_t>(std::to_underlying(domain) - 1);
}

constexpr MROrbitalDomain MRDomainOf(const WickIndex& index) {
  switch (index.space) {
    case std::to_underlying(MROrbitalDomain::kInactive):
      return MROrbitalDomain::kInactive;
    case std::to_underlying(MROrbitalDomain::kActive):
      return MROrbitalDomain::kActive;
    case std::to_underlying(MROrbitalDomain::kExternal):
      return MROrbitalDomain::kExternal;
    default:
      throw ArrayError(ArrayErrorCode::kExpression);
  }
}

constexpr WickIndex MRMakeIndex(std::uint64_t label, MROrbitalDomain domain) {
  return {label, std::to_underlying(domain),
          domain == MROrbitalDomain::kExternal ? WickOccupation::kVirtual
                                               : WickOccupation::kOccupied,
          WickSpin::kGeneral};
}

// Canonical tensor IDs used in build-time MR Wick equations.
enum class MRTensorBase : std::uint16_t {
  kRDM0 = 100,         // Rank-0 scalar <Psi_B | Psi_A>
  kRDM1 = 101,         // Rank-2 <a†_p a_q> or <E_{pq}>
  kRDM2 = 102,         // Rank-4 <a†_p1 a†_p2 a_q2 a_q1> or <e_{p1 q1, p2 q2}>
  kRDM3 = 103,         // Rank-6
  kRDM4 = 104,         // Rank-8
  kDeltaI = 110,       // Rank-2 identity on I
  kDeltaA = 111,       // Rank-2 identity on A
  kDeltaE = 112,       // Rank-2 identity on E
  kOrbitalI = 120,     // Rank-1 diagonal orbital energies on I (Dyall)
  kOrbitalE = 121,     // Rank-1 diagonal orbital energies on E (Dyall)
  kOneBody = 200,      // 200 + 3*d0 + d1 (9 blocks: h_eff or f_core)
  kFock = 220,         // 220 + 3*d0 + d1 (9 blocks: generalized Fock F_pq)
  kInteraction = 300,  // 300 + 27*d0 + 9*d1 + 3*d2 + d3 (81 blocks)
  kAmplitude = 500,    // 500 + slot
  kOutput = 700,       // 700 + slot
};

constexpr std::uint64_t MRRDMTensor(std::size_t rank) {
  ArrayRequire(rank <= 4, ArrayErrorCode::kExpression);
  return std::to_underlying(MRTensorBase::kRDM0) + rank;
}

constexpr bool MRIsRDMTensor(std::uint64_t id, std::size_t& rank) {
  const std::uint64_t base = std::to_underlying(MRTensorBase::kRDM0);
  if (id >= base && id <= base + 4) {
    rank = static_cast<std::size_t>(id - base);
    return true;
  }
  return false;
}

constexpr std::uint64_t MRDeltaTensor(MROrbitalDomain domain) {
  return std::to_underlying(MRTensorBase::kDeltaI) +
         MROrbitalDomainSlot(domain);
}

constexpr std::uint64_t MROneBodyTensor(MROrbitalDomain d0,
                                        MROrbitalDomain d1) {
  return std::to_underlying(MRTensorBase::kOneBody) +
         3 * MROrbitalDomainSlot(d0) + MROrbitalDomainSlot(d1);
}

constexpr std::uint64_t MRFockTensor(MROrbitalDomain d0, MROrbitalDomain d1) {
  return std::to_underlying(MRTensorBase::kFock) + 3 * MROrbitalDomainSlot(d0) +
         MROrbitalDomainSlot(d1);
}

constexpr std::uint64_t MRInteractionTensor(MROrbitalDomain d0,
                                            MROrbitalDomain d1,
                                            MROrbitalDomain d2,
                                            MROrbitalDomain d3) {
  return std::to_underlying(MRTensorBase::kInteraction) +
         27 * MROrbitalDomainSlot(d0) + 9 * MROrbitalDomainSlot(d1) +
         3 * MROrbitalDomainSlot(d2) + MROrbitalDomainSlot(d3);
}

constexpr bool MRIsInteractionTensor(std::uint64_t id) {
  const std::uint64_t base = std::to_underlying(MRTensorBase::kInteraction);
  return id >= base && id < base + 81;
}

constexpr std::uint64_t MRAmplitudeTensor(std::size_t slot) {
  ArrayRequire(slot < 200, ArrayErrorCode::kExpression);
  return std::to_underlying(MRTensorBase::kAmplitude) + slot;
}

constexpr std::uint64_t MROutputTensor(std::size_t slot) {
  ArrayRequire(slot < 200, ArrayErrorCode::kExpression);
  return std::to_underlying(MRTensorBase::kOutput) + slot;
}

inline std::size_t MRMaxRDMRank(const TensorEquation& equation) {
  std::size_t max_rank = 0;
  for (const auto& term : equation.Terms()) {
    for (const auto& input : term.Inputs()) {
      std::size_t r = 0;
      if (MRIsRDMTensor(input.tensor, r)) {
        max_rank = std::max(max_rank, r);
      }
    }
  }
  return max_rank;
}

// Own index vectors inside an MR algebraic term so operators/tensors can be
// freely multiplied, commuted, and adjointed without dangling spans.
struct MROwnedTensor {
  std::uint64_t tensor = 0;
  std::pmr::vector<WickIndex> indices;
  bool conjugates = false;
  std::size_t antisymmetric_split = 0;

  MROwnedTensor(std::uint64_t id, std::span<const WickIndex> axes, bool conj,
                std::size_t split, std::pmr::memory_resource* resource)
      : tensor(id),
        indices(axes.begin(), axes.end(), resource),
        conjugates(conj),
        antisymmetric_split(split) {}
  MROwnedTensor(const MROwnedTensor&) = delete;
  MROwnedTensor& operator=(const MROwnedTensor&) = delete;
  MROwnedTensor(MROwnedTensor&&) noexcept = default;
  MROwnedTensor& operator=(MROwnedTensor&&) = default;
  ~MROwnedTensor() = default;

  MROwnedTensor Clone(std::pmr::memory_resource* resource) const {
    return MROwnedTensor(tensor, indices, conjugates, antisymmetric_split,
                         resource);
  }
};

// ============================================================================
// 1. Complex Spinor Multireference Wick Engine
// ============================================================================

struct MRSpinorTerm {
  WickExactScalar coefficient{WickRational{1}, WickRational{}};
  std::pmr::vector<WickFermion> operators;
  std::pmr::vector<WickDelta> deltas;
  std::pmr::vector<MROwnedTensor> tensors;
  std::pmr::vector<WickIndex> summed;

  explicit MRSpinorTerm(std::pmr::memory_resource* resource)
      : operators(resource),
        deltas(resource),
        tensors(resource),
        summed(resource) {}
  MRSpinorTerm(const MRSpinorTerm&) = delete;
  MRSpinorTerm& operator=(const MRSpinorTerm&) = delete;
  MRSpinorTerm(MRSpinorTerm&&) noexcept = default;
  MRSpinorTerm& operator=(MRSpinorTerm&&) = default;
  ~MRSpinorTerm() = default;

  MRSpinorTerm Clone(std::pmr::memory_resource* resource) const {
    MRSpinorTerm out(resource);
    out.coefficient = coefficient;
    out.operators.assign(operators.begin(), operators.end());
    out.deltas.assign(deltas.begin(), deltas.end());
    out.tensors.reserve(tensors.size());
    for (const auto& t : tensors) {
      out.tensors.push_back(t.Clone(resource));
    }
    out.summed.assign(summed.begin(), summed.end());
    return out;
  }

  MRSpinorTerm Adjoint(std::pmr::memory_resource* resource) const {
    auto out = Clone(resource);
    out.coefficient = coefficient.Conjugate();
    std::ranges::reverse(out.operators);
    for (auto& op : out.operators) {
      op.kind = op.kind == WickOperator::kCreation ? WickOperator::kAnnihilation
                                                   : WickOperator::kCreation;
    }
    for (auto& t : out.tensors) {
      t.conjugates = !t.conjugates;
    }
    return out;
  }
};

using MRSpinorExpression = std::pmr::vector<MRSpinorTerm>;

// Relabel summed dummy indices in rhs so they never collide with lhs or
// external free indices.
inline MRSpinorTerm MRRelabelSpinorDummies(
    const MRSpinorTerm& rhs, std::span<const WickIndex> avoid_a,
    std::span<const WickIndex> avoid_b, std::pmr::memory_resource* resource) {
  auto out = rhs.Clone(resource);
  if (out.summed.empty()) {
    return out;
  }
  std::uint64_t next_label = 1000;
  const auto bump = [&](const WickIndex& idx) {
    next_label = std::max(next_label, idx.label + 1);
  };
  for (const auto& x : avoid_a) {
    bump(x);
  }
  for (const auto& x : avoid_b) {
    bump(x);
  }
  for (const auto& op : out.operators) {
    bump(op.index);
  }
  for (const auto& d : out.deltas) {
    bump(d.lhs);
    bump(d.rhs);
  }
  for (const auto& t : out.tensors) {
    for (const auto& x : t.indices) {
      bump(x);
    }
  }
  std::pmr::vector<std::pair<WickIndex, WickIndex>> map(resource);
  map.reserve(out.summed.size());
  for (auto& s : out.summed) {
    const WickIndex fresh{next_label++, s.space, s.occupation, s.spin};
    map.emplace_back(s, fresh);
    s = fresh;
  }
  const auto remap = [&](WickIndex& x) {
    for (const auto& [from, to] : map) {
      if (x == from) {
        x = to;
        return;
      }
    }
  };
  for (auto& op : out.operators) {
    remap(op.index);
  }
  for (auto& d : out.deltas) {
    remap(d.lhs);
    remap(d.rhs);
  }
  for (auto& t : out.tensors) {
    for (auto& x : t.indices) {
      remap(x);
    }
  }
  return out;
}

inline void MRCollectTermIndices(const MRSpinorTerm& term,
                                 std::pmr::vector<WickIndex>& out) {
  for (const auto& op : term.operators) {
    out.push_back(op.index);
  }
  for (const auto& d : term.deltas) {
    out.push_back(d.lhs);
    out.push_back(d.rhs);
  }
  for (const auto& t : term.tensors) {
    out.insert(out.end(), t.indices.begin(), t.indices.end());
  }
  out.insert(out.end(), term.summed.begin(), term.summed.end());
}

inline MRSpinorExpression MRSpinorMultiply(
    std::span<const MRSpinorTerm> lhs, std::span<const MRSpinorTerm> rhs,
    std::span<const WickIndex> free_indices,
    std::pmr::memory_resource* resource) {
  MRSpinorExpression result(resource);
  std::pmr::vector<WickIndex> used(resource);
  for (const auto& a : lhs) {
    if (a.coefficient == WickExactScalar{}) {
      continue;
    }
    used.clear();
    MRCollectTermIndices(a, used);
    for (const auto& b_raw : rhs) {
      if (b_raw.coefficient == WickExactScalar{}) {
        continue;
      }
      auto b = MRRelabelSpinorDummies(b_raw, used, free_indices, resource);
      auto prod = a.Clone(resource);
      prod.coefficient = a.coefficient * b.coefficient;
      prod.operators.insert(prod.operators.end(), b.operators.begin(),
                            b.operators.end());
      prod.deltas.insert(prod.deltas.end(), b.deltas.begin(), b.deltas.end());
      for (auto& t : b.tensors) {
        prod.tensors.push_back(std::move(t));
      }
      prod.summed.insert(prod.summed.end(), b.summed.begin(), b.summed.end());
      if (prod.coefficient != WickExactScalar{}) {
        result.push_back(std::move(prod));
      }
    }
  }
  return result;
}

// Exact graded derivation commutator [lhs, rhs] where every term in rhs (or
// lhs) has even fermion count. Uses [U u, V] = U [u, V] + [U, V] u for |V|
// even, where [u, v_1 ... v_{2n}] = sum_j (-1)^{j-1} {u, v_j}
// v_1..hat(v_j)..v_{2n}. Zero-contraction disconnected products never appear by
// construction.
inline MRSpinorExpression MRSpinorCommutator(
    std::span<const MRSpinorTerm> lhs, std::span<const MRSpinorTerm> rhs,
    std::span<const WickIndex> free_indices,
    std::pmr::memory_resource* resource) {
  MRSpinorExpression result(resource);
  std::pmr::vector<WickIndex> used(resource);
  for (const auto& a : lhs) {
    if (a.coefficient == WickExactScalar{}) {
      continue;
    }
    used.clear();
    MRCollectTermIndices(a, used);
    for (const auto& b_raw : rhs) {
      if (b_raw.coefficient == WickExactScalar{}) {
        continue;
      }
      auto b = MRRelabelSpinorDummies(b_raw, used, free_indices, resource);
      const bool b_even = (b.operators.size() % 2 == 0);
      const bool a_even = (a.operators.size() % 2 == 0);
      ArrayRequire(a_even || b_even, ArrayErrorCode::kExpression);
      if (b_even) {
        // [u_0 ... u_{m-1}, V] = sum_{i=0}^{m-1} u_0..u_{i-1} [u_i, V]
        // u_{i+1}..u_{m-1}
        for (std::size_t i = 0; i < a.operators.size(); ++i) {
          const auto u = a.operators[i];
          for (std::size_t j = 0; j < b.operators.size(); ++j) {
            const auto v = b.operators[j];
            if (u.kind == v.kind || !WickSameDomain(u.index, v.index)) {
              continue;
            }
            MRSpinorTerm term(resource);
            term.coefficient = a.coefficient * b.coefficient;
            if (j % 2 == 1) {
              term.coefficient = -term.coefficient;
            }
            term.operators.insert(
                term.operators.end(), a.operators.begin(),
                a.operators.begin() + static_cast<std::ptrdiff_t>(i));
            term.operators.insert(
                term.operators.end(), b.operators.begin(),
                b.operators.begin() + static_cast<std::ptrdiff_t>(j));
            term.operators.insert(
                term.operators.end(),
                b.operators.begin() + static_cast<std::ptrdiff_t>(j) + 1,
                b.operators.end());
            term.operators.insert(
                term.operators.end(),
                a.operators.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                a.operators.end());
            term.deltas.assign(a.deltas.begin(), a.deltas.end());
            term.deltas.insert(term.deltas.end(), b.deltas.begin(),
                               b.deltas.end());
            term.deltas.push_back({u.index, v.index});
            for (const auto& t : a.tensors) {
              term.tensors.push_back(t.Clone(resource));
            }
            for (const auto& t : b.tensors) {
              term.tensors.push_back(t.Clone(resource));
            }
            term.summed.assign(a.summed.begin(), a.summed.end());
            term.summed.insert(term.summed.end(), b.summed.begin(),
                               b.summed.end());
            result.push_back(std::move(term));
          }
        }
      } else {
        // |a| is even: [U, v_0..v_{n-1}] = - [v_0..v_{n-1}, U]
        for (std::size_t j = 0; j < b.operators.size(); ++j) {
          const auto v = b.operators[j];
          for (std::size_t i = 0; i < a.operators.size(); ++i) {
            const auto u = a.operators[i];
            if (u.kind == v.kind || !WickSameDomain(u.index, v.index)) {
              continue;
            }
            MRSpinorTerm term(resource);
            term.coefficient = -(a.coefficient * b.coefficient);
            if (i % 2 == 1) {
              term.coefficient = -term.coefficient;
            }
            term.operators.insert(
                term.operators.end(), b.operators.begin(),
                b.operators.begin() + static_cast<std::ptrdiff_t>(j));
            term.operators.insert(
                term.operators.end(), a.operators.begin(),
                a.operators.begin() + static_cast<std::ptrdiff_t>(i));
            term.operators.insert(
                term.operators.end(),
                a.operators.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                a.operators.end());
            term.operators.insert(
                term.operators.end(),
                b.operators.begin() + static_cast<std::ptrdiff_t>(j) + 1,
                b.operators.end());
            term.deltas.assign(a.deltas.begin(), a.deltas.end());
            term.deltas.insert(term.deltas.end(), b.deltas.begin(),
                               b.deltas.end());
            term.deltas.push_back({u.index, v.index});
            for (const auto& t : a.tensors) {
              term.tensors.push_back(t.Clone(resource));
            }
            for (const auto& t : b.tensors) {
              term.tensors.push_back(t.Clone(resource));
            }
            term.summed.assign(a.summed.begin(), a.summed.end());
            term.summed.insert(term.summed.end(), b.summed.begin(),
                               b.summed.end());
            result.push_back(std::move(term));
          }
        }
      }
    }
  }
  return result;
}

// Canonicalize spinor antisymmetrized ERI v[p,q,r,s] = <pq||rs>:
//   1) sort within bra pair (p,q) so space(p) <= space(q),
//   2) sort within ket pair (r,s) so space(r) <= space(s),
//   3) exchange bra/ket pairs with conjugation if (space(r),space(s)) <
//   (space(p),space(q)), 4) set antisymmetric_split = 2 when space(p)==space(q)
//   and space(r)==space(s).
inline void MRCanonicalizeSpinorInteraction(MROwnedTensor& t,
                                            WickExactScalar& coeff) {
  if (!MRIsInteractionTensor(t.tensor)) {
    return;
  }
  ArrayRequire(t.indices.size() == 4, ArrayErrorCode::kExpression);
  auto d = [&](std::size_t i) {
    return MROrbitalDomainSlot(MRDomainOf(t.indices[i]));
  };
  if (d(1) < d(0)) {
    std::swap(t.indices[0], t.indices[1]);
    coeff = -coeff;
  }
  if (d(3) < d(2)) {
    std::swap(t.indices[2], t.indices[3]);
    coeff = -coeff;
  }
  if (std::pair{d(2), d(3)} < std::pair{d(0), d(1)}) {
    std::swap(t.indices[0], t.indices[2]);
    std::swap(t.indices[1], t.indices[3]);
    t.conjugates = !t.conjugates;
  }
  t.tensor =
      MRInteractionTensor(MRDomainOf(t.indices[0]), MRDomainOf(t.indices[1]),
                          MRDomainOf(t.indices[2]), MRDomainOf(t.indices[3]));
  t.antisymmetric_split = (d(0) == d(1) && d(2) == d(3)) ? 2UZ : 0UZ;
}

inline constexpr std::uint64_t kMRFixedSpectatorLabelBase = 9000;

// Resolve Kronecker deltas involving fixed non-summed spectator indices
// (label >= kMRFixedSpectatorLabelBase). Distinct fixed labels represent
// orthogonal orbitals (delta = 0 -> returns false); identical fixed labels
// evaluate to 1 and are removed from `deltas`.
inline bool MRResolveFixedSpectatorDeltas(WickTerm& term,
                                          std::pmr::memory_resource* resource) {
  bool has_fixed = false;
  for (const auto& d : term.deltas) {
    if (d.lhs.label >= kMRFixedSpectatorLabelBase ||
        d.rhs.label >= kMRFixedSpectatorLabelBase) {
      has_fixed = true;
      break;
    }
  }
  if (!has_fixed) {
    return true;
  }
  std::pmr::vector<WickIndex> nodes(resource);
  const auto id_of = [&](const WickIndex& x) -> std::size_t {
    const auto it = std::ranges::find(nodes, x);
    if (it != nodes.end()) {
      return static_cast<std::size_t>(it - nodes.begin());
    }
    nodes.push_back(x);
    return nodes.size() - 1;
  };
  for (const auto& d : term.deltas) {
    (void)id_of(d.lhs);
    (void)id_of(d.rhs);
  }
  std::pmr::vector<std::size_t> parent(nodes.size(), resource);
  std::iota(parent.begin(), parent.end(), 0UZ);
  const auto find = [&](std::size_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (const auto& d : term.deltas) {
    if (!WickSameDomain(d.lhs, d.rhs)) {
      return false;
    }
    const auto a = find(id_of(d.lhs));
    const auto b = find(id_of(d.rhs));
    if (a != b) {
      parent[b] = a;
    }
  }
  // Check each equivalence class for conflicting distinct fixed spectator
  // labels.
  std::pmr::vector<std::optional<WickIndex>> fixed_rep(nodes.size(),
                                                       std::nullopt, resource);
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i].label >= kMRFixedSpectatorLabelBase) {
      const auto root = find(i);
      if (fixed_rep[root].has_value() && *fixed_rep[root] != nodes[i]) {
        return false;
      }
      fixed_rep[root] = nodes[i];
    }
  }
  // Remove deltas whose both endpoints belong to a fixed spectator class and
  // are themselves fixed spectators; keep deltas connecting non-fixed indices.
  std::pmr::vector<WickDelta> kept(resource);
  kept.reserve(term.deltas.size());
  for (const auto& d : term.deltas) {
    if (d.lhs.label >= kMRFixedSpectatorLabelBase &&
        d.rhs.label >= kMRFixedSpectatorLabelBase) {
      continue;
    }
    kept.push_back(d);
  }
  term.deltas.swap(kept);
  return true;
}

// Evaluate <Psi_B | expr | Psi_A> in complex spinor MR Wick algebra and lower
// to an exact coalesced TensorEquation with zero OutputConstraints or
// DimensionFactors (inserting MRDeltaTensor and MRRDMTensor(0) as needed).
inline TensorEquation MRSpinorExpectationToEquation(
    std::span<const MRSpinorTerm> expr, WickTensorUse output,
    std::pmr::memory_resource* resource, bool include_rdm0 = true) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  auto raw_eq = TensorEquation::Generate(output, resource, [&](auto emit) {
    for (const auto& src : expr) {
      if (src.coefficient == WickExactScalar{}) {
        continue;
      }
      // Partition operators into I, E, A in stable order, counting inversions.
      WickTerm i_term(resource), e_term(resource), a_term(resource);
      int sign = 1;
      const auto group_code = [](const WickFermion& f) -> int {
        const auto dom = MRDomainOf(f.index);
        return dom == MROrbitalDomain::kInactive   ? 0
               : dom == MROrbitalDomain::kExternal ? 1
                                                   : 2;
      };
      for (std::size_t p = 0; p < src.operators.size(); ++p) {
        const int gp = group_code(src.operators[p]);
        for (std::size_t q = p + 1; q < src.operators.size(); ++q) {
          if (gp > group_code(src.operators[q])) {
            sign = -sign;
          }
        }
        if (gp == 0) {
          i_term.operators.push_back(src.operators[p]);
        } else if (gp == 1) {
          e_term.operators.push_back(src.operators[p]);
        } else {
          // Particle-normal-order active operators by temporarily marking
          // kVirtual (creators left of annihilators), then restoring kOccupied.
          auto op = src.operators[p];
          op.index.occupation = WickOccupation::kVirtual;
          a_term.operators.push_back(op);
        }
      }
      if (i_term.operators.size() % 2 != 0 ||
          e_term.operators.size() % 2 != 0 ||
          a_term.operators.size() % 2 != 0) {
        continue;
      }
      const auto i_exp = WickVacuumExpectation(i_term, resource);
      if (i_exp.empty()) {
        continue;
      }
      const auto e_exp = WickVacuumExpectation(e_term, resource);
      if (e_exp.empty()) {
        continue;
      }
      const auto a_no = WickNormalOrder(a_term, resource);
      if (a_no.empty()) {
        continue;
      }

      const auto restore_active = [](WickIndex idx) {
        idx.occupation = WickOccupation::kOccupied;
        return idx;
      };

      for (const auto& it : i_exp) {
        for (const auto& et : e_exp) {
          for (const auto& at : a_no) {
            if (at.operators.size() % 2 != 0) {
              continue;
            }
            const std::size_t k = at.operators.size() / 2;
            bool particle_conserving = true;
            for (std::size_t r = 0; r < k; ++r) {
              if (at.operators[r].kind != WickOperator::kCreation ||
                  at.operators[k + r].kind != WickOperator::kAnnihilation) {
                particle_conserving = false;
                break;
              }
            }
            if (!particle_conserving) {
              continue;
            }
            if (k == 0 && !include_rdm0) {
              continue;
            }
            ArrayRequire(k <= 4, ArrayErrorCode::kExpression);

            auto coeff = src.coefficient * it.coefficient * et.coefficient *
                         at.coefficient;
            if (sign < 0) {
              coeff = -coeff;
            }
            if (coeff == WickExactScalar{}) {
              continue;
            }

            std::pmr::vector<MROwnedTensor> term_tensors(resource);
            term_tensors.reserve(src.tensors.size() + 1);
            for (const auto& orig : src.tensors) {
              auto copy = orig.Clone(resource);
              MRCanonicalizeSpinorInteraction(copy, coeff);
              term_tensors.push_back(std::move(copy));
            }
            if (k > 0) {
              std::pmr::vector<WickIndex> rdm_axes(resource);
              rdm_axes.reserve(2 * k);
              for (std::size_t r = 0; r < k; ++r) {
                rdm_axes.push_back(restore_active(at.operators[r].index));
              }
              // at.operators[k..2k-1] are a_{r_1}...a_{r_k}. Passing
              // (r_k,...,r_1) matches <a†_{p_1}..a†_{p_k} a_{q_k}..a_{q_1}>
              // with +1 sign!
              for (std::size_t r = k; r-- > 0;) {
                rdm_axes.push_back(restore_active(at.operators[k + r].index));
              }
              term_tensors.emplace_back(MRRDMTensor(k), rdm_axes, false,
                                        k >= 2 ? k : 0UZ, resource);
            } else if (include_rdm0) {
              term_tensors.emplace_back(MRRDMTensor(0),
                                        std::span<const WickIndex>{}, false, 0,
                                        resource);
            }

            WickTerm lowered(resource);
            lowered.coefficient = coeff;
            lowered.deltas.assign(src.deltas.begin(), src.deltas.end());
            lowered.deltas.insert(lowered.deltas.end(), it.deltas.begin(),
                                  it.deltas.end());
            lowered.deltas.insert(lowered.deltas.end(), et.deltas.begin(),
                                  et.deltas.end());
            for (const auto& d : at.deltas) {
              lowered.deltas.push_back(
                  {restore_active(d.lhs), restore_active(d.rhs)});
            }
            lowered.summed_indices.assign(src.summed.begin(), src.summed.end());
            lowered.tensors.reserve(term_tensors.size());
            for (const auto& tt : term_tensors) {
              lowered.tensors.push_back({tt.tensor, tt.indices, tt.conjugates,
                                         tt.antisymmetric_split});
            }
            if (!MRResolveFixedSpectatorDeltas(lowered, resource)) {
              continue;
            }
            emit(lowered);
          }
        }
      }
    }
  });

  // Eliminate any OutputConstraints (e.g. delta_{t,u} between free indices) or
  // empty-input terms by inserting explicit identity leaf tensors MRDeltaTensor
  // and MRRDMTensor(0).
  std::optional<TensorEquation> lowered(
      TensorEquation::Generate(output, resource, [&](auto emit) {
        for (const auto& term : raw_eq.Terms()) {
          ArrayRequire(term.DimensionFactors().empty(),
                       ArrayErrorCode::kExpression);
          WickTerm clean(resource);
          clean.coefficient = term.Coefficient();
          clean.summed_indices.assign(term.ReductionIndices().begin(),
                                      term.ReductionIndices().end());
          std::pmr::vector<std::array<WickIndex, 2>> delta_axes(resource);
          delta_axes.reserve(term.OutputConstraints().size());
          clean.tensors.assign(term.Inputs().begin(), term.Inputs().end());
          for (const auto& c : term.OutputConstraints()) {
            auto& pair = delta_axes.emplace_back(std::array{c.lhs, c.rhs});
            clean.tensors.push_back(
                {MRDeltaTensor(MRDomainOf(c.lhs)), pair, false, 0});
          }
          if (clean.tensors.empty()) {
            clean.tensors.push_back({MRRDMTensor(0), {}, false, 0});
          }
          emit(clean);
        }
      }));
  for (int round = 0; round < 6; ++round) {
    auto next = TensorEquation::Generate(output, resource, [&](auto emit) {
      for (const auto& term : lowered->Terms()) {
        WickTerm clean(resource);
        clean.coefficient = term.Coefficient();
        clean.summed_indices.assign(term.ReductionIndices().begin(),
                                    term.ReductionIndices().end());
        std::pmr::vector<MROwnedTensor> copies(resource);
        copies.reserve(term.Inputs().size());
        for (const auto& use : term.Inputs()) {
          auto& c = copies.emplace_back(use.tensor, use.indices, use.conjugates,
                                        use.antisymmetric_split, resource);
          if (MRIsInteractionTensor(c.tensor) && c.antisymmetric_split == 0) {
            if (MRDomainOf(c.indices[0]) == MRDomainOf(c.indices[1]) &&
                c.indices[1] < c.indices[0]) {
              std::swap(c.indices[0], c.indices[1]);
              clean.coefficient = -clean.coefficient;
            }
            if (MRDomainOf(c.indices[2]) == MRDomainOf(c.indices[3]) &&
                c.indices[3] < c.indices[2]) {
              std::swap(c.indices[2], c.indices[3]);
              clean.coefficient = -clean.coefficient;
            }
          }
        }
        for (const auto& c : copies) {
          clean.tensors.push_back(
              {c.tensor, c.indices, c.conjugates, c.antisymmetric_split});
        }
        emit(clean);
      }
    });
    const bool fixed = std::ranges::equal(
        lowered->Terms(), next.Terms(), [](const auto& a, const auto& b) {
          return a.SameForm(b) && a.Coefficient() == b.Coefficient();
        });
    lowered.emplace(std::move(next));
    if (fixed) {
      break;
    }
  }
  return std::move(*lowered);
}

// ============================================================================
// 2. Scalar Spin-Free Unitary-Group Multireference Wick Engine
// ============================================================================

struct MRGenerator {
  WickIndex create;
  WickIndex annihilate;
  constexpr auto operator<=>(const MRGenerator&) const = default;
};

struct MRSpinFreeTerm {
  WickExactScalar coefficient{WickRational{1}, WickRational{}};
  std::pmr::vector<MRGenerator>
      generators;  // Product E_{p_1 q_1} ... E_{p_m q_m}
  std::pmr::vector<WickDelta> deltas;
  std::pmr::vector<MROwnedTensor> tensors;
  std::pmr::vector<WickIndex> summed;

  explicit MRSpinFreeTerm(std::pmr::memory_resource* resource)
      : generators(resource),
        deltas(resource),
        tensors(resource),
        summed(resource) {}
  MRSpinFreeTerm(const MRSpinFreeTerm&) = delete;
  MRSpinFreeTerm& operator=(const MRSpinFreeTerm&) = delete;
  MRSpinFreeTerm(MRSpinFreeTerm&&) noexcept = default;
  MRSpinFreeTerm& operator=(MRSpinFreeTerm&&) = default;
  ~MRSpinFreeTerm() = default;

  MRSpinFreeTerm Clone(std::pmr::memory_resource* resource) const {
    MRSpinFreeTerm out(resource);
    out.coefficient = coefficient;
    out.generators.assign(generators.begin(), generators.end());
    out.deltas.assign(deltas.begin(), deltas.end());
    out.tensors.reserve(tensors.size());
    for (const auto& t : tensors) {
      out.tensors.push_back(t.Clone(resource));
    }
    out.summed.assign(summed.begin(), summed.end());
    return out;
  }

  // (E_{p_1 q_1} ... E_{p_m q_m})† = E_{q_m p_m} ... E_{q_1 p_1}.
  MRSpinFreeTerm Adjoint(std::pmr::memory_resource* resource) const {
    auto out = Clone(resource);
    out.coefficient = coefficient.Conjugate();
    std::ranges::reverse(out.generators);
    for (auto& g : out.generators) {
      std::swap(g.create, g.annihilate);
    }
    for (auto& t : out.tensors) {
      t.conjugates = !t.conjugates;
    }
    return out;
  }
};

using MRSpinFreeExpression = std::pmr::vector<MRSpinFreeTerm>;

inline void MRCollectSpinFreeIndices(const MRSpinFreeTerm& term,
                                     std::pmr::vector<WickIndex>& out) {
  for (const auto& g : term.generators) {
    out.push_back(g.create);
    out.push_back(g.annihilate);
  }
  for (const auto& d : term.deltas) {
    out.push_back(d.lhs);
    out.push_back(d.rhs);
  }
  for (const auto& t : term.tensors) {
    out.insert(out.end(), t.indices.begin(), t.indices.end());
  }
  out.insert(out.end(), term.summed.begin(), term.summed.end());
}

inline MRSpinFreeTerm MRRelabelSpinFreeDummies(
    const MRSpinFreeTerm& rhs, std::span<const WickIndex> avoid_a,
    std::span<const WickIndex> avoid_b, std::pmr::memory_resource* resource) {
  auto out = rhs.Clone(resource);
  if (out.summed.empty()) {
    return out;
  }
  std::uint64_t next_label = 1000;
  const auto bump = [&](const WickIndex& idx) {
    next_label = std::max(next_label, idx.label + 1);
  };
  for (const auto& x : avoid_a) {
    bump(x);
  }
  for (const auto& x : avoid_b) {
    bump(x);
  }
  for (const auto& g : out.generators) {
    bump(g.create);
    bump(g.annihilate);
  }
  for (const auto& d : out.deltas) {
    bump(d.lhs);
    bump(d.rhs);
  }
  for (const auto& t : out.tensors) {
    for (const auto& x : t.indices) {
      bump(x);
    }
  }
  std::pmr::vector<std::pair<WickIndex, WickIndex>> map(resource);
  map.reserve(out.summed.size());
  for (auto& s : out.summed) {
    const WickIndex fresh{next_label++, s.space, s.occupation, s.spin};
    map.emplace_back(s, fresh);
    s = fresh;
  }
  const auto remap = [&](WickIndex& x) {
    for (const auto& [from, to] : map) {
      if (x == from) {
        x = to;
        return;
      }
    }
  };
  for (auto& g : out.generators) {
    remap(g.create);
    remap(g.annihilate);
  }
  for (auto& d : out.deltas) {
    remap(d.lhs);
    remap(d.rhs);
  }
  for (auto& t : out.tensors) {
    for (auto& x : t.indices) {
      remap(x);
    }
  }
  return out;
}

inline MRSpinFreeExpression MRSpinFreeMultiply(
    std::span<const MRSpinFreeTerm> lhs, std::span<const MRSpinFreeTerm> rhs,
    std::span<const WickIndex> free_indices,
    std::pmr::memory_resource* resource) {
  MRSpinFreeExpression result(resource);
  std::pmr::vector<WickIndex> used(resource);
  for (const auto& a : lhs) {
    if (a.coefficient == WickExactScalar{}) {
      continue;
    }
    used.clear();
    MRCollectSpinFreeIndices(a, used);
    for (const auto& b_raw : rhs) {
      if (b_raw.coefficient == WickExactScalar{}) {
        continue;
      }
      auto b = MRRelabelSpinFreeDummies(b_raw, used, free_indices, resource);
      auto prod = a.Clone(resource);
      prod.coefficient = a.coefficient * b.coefficient;
      prod.generators.insert(prod.generators.end(), b.generators.begin(),
                             b.generators.end());
      prod.deltas.insert(prod.deltas.end(), b.deltas.begin(), b.deltas.end());
      for (auto& t : b.tensors) {
        prod.tensors.push_back(std::move(t));
      }
      prod.summed.insert(prod.summed.end(), b.summed.begin(), b.summed.end());
      if (prod.coefficient != WickExactScalar{}) {
        result.push_back(std::move(prod));
      }
    }
  }
  return result;
}

// Exact unitary-group derivation commutator [lhs, rhs] using
//   [E_{pq}, E_{rs}] = delta_{qr} E_{ps} - delta_{ps} E_{rq}.
// Strictly reduces generator degree by 1 at every contraction; disconnected
// 0-contraction products never appear.
inline MRSpinFreeExpression MRSpinFreeCommutator(
    std::span<const MRSpinFreeTerm> lhs, std::span<const MRSpinFreeTerm> rhs,
    std::span<const WickIndex> free_indices,
    std::pmr::memory_resource* resource) {
  MRSpinFreeExpression result(resource);
  std::pmr::vector<WickIndex> used(resource);
  for (const auto& a : lhs) {
    if (a.coefficient == WickExactScalar{}) {
      continue;
    }
    used.clear();
    MRCollectSpinFreeIndices(a, used);
    for (const auto& b_raw : rhs) {
      if (b_raw.coefficient == WickExactScalar{}) {
        continue;
      }
      auto b = MRRelabelSpinFreeDummies(b_raw, used, free_indices, resource);
      for (std::size_t i = 0; i < a.generators.size(); ++i) {
        const auto [p, q] = a.generators[i];
        for (std::size_t j = 0; j < b.generators.size(); ++j) {
          const auto [r, s] = b.generators[j];
          const auto emit_branch = [&](WickIndex d_lhs, WickIndex d_rhs,
                                       MRGenerator replacement, int sign) {
            if (!WickSameDomain(d_lhs, d_rhs)) {
              return;
            }
            MRSpinFreeTerm term(resource);
            term.coefficient = a.coefficient * b.coefficient;
            if (sign < 0) {
              term.coefficient = -term.coefficient;
            }
            term.generators.insert(
                term.generators.end(), a.generators.begin(),
                a.generators.begin() + static_cast<std::ptrdiff_t>(i));
            term.generators.insert(
                term.generators.end(), b.generators.begin(),
                b.generators.begin() + static_cast<std::ptrdiff_t>(j));
            term.generators.push_back(replacement);
            term.generators.insert(
                term.generators.end(),
                b.generators.begin() + static_cast<std::ptrdiff_t>(j) + 1,
                b.generators.end());
            term.generators.insert(
                term.generators.end(),
                a.generators.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                a.generators.end());
            term.deltas.assign(a.deltas.begin(), a.deltas.end());
            term.deltas.insert(term.deltas.end(), b.deltas.begin(),
                               b.deltas.end());
            term.deltas.push_back({d_lhs, d_rhs});
            for (const auto& t : a.tensors) {
              term.tensors.push_back(t.Clone(resource));
            }
            for (const auto& t : b.tensors) {
              term.tensors.push_back(t.Clone(resource));
            }
            term.summed.assign(a.summed.begin(), a.summed.end());
            term.summed.insert(term.summed.end(), b.summed.begin(),
                               b.summed.end());
            result.push_back(std::move(term));
          };
          // + delta_{q, r} E_{p, s}
          emit_branch(q, r, {p, s}, +1);
          // - delta_{p, s} E_{r, q}
          emit_branch(p, s, {r, q}, -1);
        }
      }
    }
  }
  return result;
}

// Canonicalize real 8-fold chemists' ERI w[p,q,r,s] = (pq|rs):
// chooses the lexicographically smallest domain quadruple among the 8 real
// Coulomb symmetries so only canonical integral blocks are referenced.
inline void MRCanonicalizeRealCoulombInteraction(MROwnedTensor& t) {
  if (!MRIsInteractionTensor(t.tensor)) {
    return;
  }
  ArrayRequire(t.indices.size() == 4 && !t.conjugates,
               ArrayErrorCode::kExpression);
  constexpr std::array<std::array<std::size_t, 4>, 8> kS8{{{0, 1, 2, 3},
                                                           {1, 0, 2, 3},
                                                           {0, 1, 3, 2},
                                                           {1, 0, 3, 2},
                                                           {2, 3, 0, 1},
                                                           {3, 2, 0, 1},
                                                           {2, 3, 1, 0},
                                                           {3, 2, 1, 0}}};
  // Prefer E first, then A, then I (matching standard EAAA, EAIA, EEAA, EEIA,
  // EEII, AAAA, AAIA, AAII ordering) with label tie-breaker.
  const auto rank_domain = [](MROrbitalDomain dom) -> int {
    return dom == MROrbitalDomain::kExternal ? 0
           : dom == MROrbitalDomain::kActive ? 1
                                             : 2;
  };
  const auto key = [&](const std::array<std::size_t, 4>& perm) {
    std::array<std::uint64_t, 8> k{};
    for (std::size_t i = 0; i < 4; ++i) {
      const auto x = t.indices[perm[i]];
      k[i] = static_cast<std::uint64_t>(rank_domain(MRDomainOf(x)));
      k[4 + i] = x.label;
    }
    return k;
  };
  const auto best = std::ranges::min_element(kS8, {}, key);
  const std::array<WickIndex, 4> orig{t.indices[0], t.indices[1], t.indices[2],
                                      t.indices[3]};
  for (std::size_t i = 0; i < 4; ++i) {
    t.indices[i] = orig[(*best)[i]];
  }
  t.tensor =
      MRInteractionTensor(MRDomainOf(t.indices[0]), MRDomainOf(t.indices[1]),
                          MRDomainOf(t.indices[2]), MRDomainOf(t.indices[3]));
}

// Evaluate <Psi_B | expr | Psi_A> in spin-free unitary-group MR Wick algebra:
//  1) Normal-order E_{p_1 q_1} ... E_{p_m q_m} into sum of e_{a_1 b_1,...,a_k
//  b_k}
//     via e_{a_1 b_1,...,a_k b_k} E_{r s} = e_{..., r s} + sum_j delta_{b_j r}
//     e_{..., a_j s, ...}.
//  2) Discard any term where any a_j or b_j is External (E).
//  3) Contract Inactive (I) creators and annihilators over all m_I! matchings
//     on the doubly-occupied closed core, accumulating (-1)^parity * 2^{cycles}
//     and pairing the remaining m_A active slots into canonical Gamma^(m_A).
//  4) Canonicalize Gamma^(m_A) slot-pair symmetry and real 8-fold ERI symmetry.
inline TensorEquation MRSpinFreeExpectationToEquation(
    std::span<const MRSpinFreeTerm> expr, WickTensorUse output,
    std::pmr::memory_resource* resource, bool include_rdm0 = true) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  struct NormalOrderedString {
    WickExactScalar coeff;
    std::pmr::vector<MRGenerator> pairs;
    std::pmr::vector<WickDelta> deltas;
    explicit NormalOrderedString(std::pmr::memory_resource* res)
        : pairs(res), deltas(res) {}
  };

  auto raw_eq = TensorEquation::Generate(output, resource, [&](auto emit) {
    for (const auto& src : expr) {
      if (src.coefficient == WickExactScalar{}) {
        continue;
      }

      std::pmr::vector<NormalOrderedString> current(resource), next(resource);
      {
        NormalOrderedString seed(resource);
        seed.coeff = src.coefficient;
        seed.deltas.assign(src.deltas.begin(), src.deltas.end());
        current.push_back(std::move(seed));
      }

      for (const auto& gen : src.generators) {
        next.clear();
        for (const auto& str : current) {
          // Uncontracted append: e_{..., gen}
          {
            NormalOrderedString uncontracted(resource);
            uncontracted.coeff = str.coeff;
            uncontracted.pairs.assign(str.pairs.begin(), str.pairs.end());
            uncontracted.pairs.push_back(gen);
            uncontracted.deltas.assign(str.deltas.begin(), str.deltas.end());
            next.push_back(std::move(uncontracted));
          }
          // Contractions: sum_{j=0}^{k-1} delta_{b_j, gen.create} e_{..., (a_j,
          // gen.annihilate), ...}
          for (std::size_t j = 0; j < str.pairs.size(); ++j) {
            if (!WickSameDomain(str.pairs[j].annihilate, gen.create)) {
              continue;
            }
            NormalOrderedString contracted(resource);
            contracted.coeff = str.coeff;
            contracted.pairs.assign(str.pairs.begin(), str.pairs.end());
            contracted.pairs[j].annihilate = gen.annihilate;
            contracted.deltas.assign(str.deltas.begin(), str.deltas.end());
            contracted.deltas.push_back({str.pairs[j].annihilate, gen.create});
            next.push_back(std::move(contracted));
          }
        }
        current.swap(next);
      }

      for (const auto& str : current) {
        if (str.coeff == WickExactScalar{}) {
          continue;
        }
        const std::size_t k = str.pairs.size();
        bool has_external = false;
        std::pmr::vector<std::size_t> ic_slots(resource), id_slots(resource),
            ac_slots(resource), ad_slots(resource);
        for (std::size_t s = 0; s < k; ++s) {
          const auto dc = MRDomainOf(str.pairs[s].create);
          const auto dd = MRDomainOf(str.pairs[s].annihilate);
          if (dc == MROrbitalDomain::kExternal ||
              dd == MROrbitalDomain::kExternal) {
            has_external = true;
            break;
          }
          if (dc == MROrbitalDomain::kInactive) {
            ic_slots.push_back(s);
          } else {
            ac_slots.push_back(s);
          }
          if (dd == MROrbitalDomain::kInactive) {
            id_slots.push_back(s);
          } else {
            ad_slots.push_back(s);
          }
        }
        if (has_external || ic_slots.size() != id_slots.size()) {
          continue;
        }

        const std::size_t mi = ic_slots.size();
        const std::size_t ma = ac_slots.size();
        ArrayRequire(ma <= 4, ArrayErrorCode::kExpression);
        if (ma == 0 && !include_rdm0) {
          continue;
        }

        // Permutation signs moving I creators left and I annihilators right.
        int base_sign = 1;
        for (std::size_t r = 0; r < mi; ++r) {
          if ((ic_slots[r] - r) % 2 == 1) {
            base_sign = -base_sign;
          }
          if ((id_slots[r] - r) % 2 == 1) {
            base_sign = -base_sign;
          }
        }

        std::pmr::vector<std::size_t> perm(mi, resource);
        std::iota(perm.begin(), perm.end(), 0UZ);
        do {
          int perm_sign = base_sign;
          for (std::size_t a = 0; a < mi; ++a) {
            for (std::size_t b = a + 1; b < mi; ++b) {
              if (perm[a] > perm[b]) {
                perm_sign = -perm_sign;
              }
            }
          }

          // Map creator slot j = ic_slots[r] -> annihilator slot l =
          // id_slots[perm[r]]. Every slot s in [0, k) has spin sigma_s. For s
          // in ic_slots, sigma_s is identified with sigma_{next_slot[s]}!
          std::pmr::vector<std::size_t> next_slot(k, k, resource);
          std::pmr::vector<bool> in_ic(k, false, resource),
              in_id(k, false, resource);
          for (std::size_t r = 0; r < mi; ++r) {
            next_slot[ic_slots[r]] = id_slots[perm[r]];
            in_ic[ic_slots[r]] = true;
            in_id[id_slots[perm[r]]] = true;
          }

          // Follow open paths starting at each active creator slot u in
          // ac_slots (u not in ic_slots!): walk s -> next_slot[s] while s in
          // ic_slots; wait: in slot s, sigma_s is shared by creator a_s and
          // annihilator b_s! Wait: let's trace carefully! At slot s: creator is
          // a^\dagger_{a_s, sigma_s}, annihilator is a_{b_s, sigma_s}.
          // Contraction r identifies creator slot ic_slots[r] with annihilator
          // slot id_slots[perm[r]], which enforces sigma_{ic_slots[r]} ==
          // sigma_{id_slots[perm[r]]} (an UNDIRECTED equivalence, or directed
          // bijection from ic_slots -> id_slots!). Look! Each slot s has:
          //  - out-edge (if s in ic_slots) to id_slots[perm[r]],
          //  - in-edge (if s in id_slots) from ic_slots[r].
          // Thus:
          //  - If s in ac_slots (s NOT in ic_slots): in-degree is 0 or 1!
          //  - Wait: Start at s in ad_slots? No:
          //    Out-edge exists iff s in ic_slots!
          //    In-edge exists iff s in id_slots!
          //    So a slot u in ac_slots has NO out-edge (u not in ic_slots),
          //    whereas a slot v in ad_slots has NO in-edge (v not in
          //    id_slots)!! Therefore EVERY directed path starts at a unique v
          //    in ad_slots (no in-edge), steps v -> next_slot[v] -> ... while
          //    in ic_slots, and terminates at a unique u in ac_slots (no
          //    out-edge)!! And EVERY remaining vertex (in ic_slots intersect
          //    id_slots) has in-degree 1 and out-degree 1, forming disjoint
          //    closed cycles, each contributing factor 2!!
          std::pmr::vector<bool> visited(k, false, resource);
          std::pmr::vector<std::size_t> matched_ad_for_ac(ma, ma, resource);
          for (std::size_t v_idx = 0; v_idx < ma; ++v_idx) {
            std::size_t curr = ad_slots[v_idx];
            visited[curr] = true;
            while (in_ic[curr]) {
              curr = next_slot[curr];
              visited[curr] = true;
            }
            const auto found = std::ranges::find(ac_slots, curr);
            ArrayRequire(found != ac_slots.end(), ArrayErrorCode::kExpression);
            const auto u_idx =
                static_cast<std::size_t>(found - ac_slots.begin());
            matched_ad_for_ac[u_idx] = v_idx;
          }

          std::size_t cycles = 0;
          for (std::size_t s = 0; s < k; ++s) {
            if (!visited[s]) {
              ++cycles;
              std::size_t curr = s;
              while (!visited[curr]) {
                visited[curr] = true;
                ArrayRequire(in_ic[curr], ArrayErrorCode::kExpression);
                curr = next_slot[curr];
              }
            }
          }

          // Reordering active annihilators a_{b_{ad[ma-1]}} ... a_{b_{ad[0]}}
          // to a_{b_{ad[tau(ma-1)]}} ... a_{b_{ad[tau(0)]}} gives sign(tau)!
          for (std::size_t a = 0; a < ma; ++a) {
            for (std::size_t b = a + 1; b < ma; ++b) {
              if (matched_ad_for_ac[a] > matched_ad_for_ac[b]) {
                perm_sign = -perm_sign;
              }
            }
          }

          WickRational factor{static_cast<std::int64_t>(1ULL << cycles), 1};
          if (perm_sign < 0) {
            factor = -factor;
          }
          auto coeff = str.coeff * WickExactScalar{factor, WickRational{}};
          if (coeff == WickExactScalar{}) {
            continue;
          }

          std::pmr::vector<MROwnedTensor> term_tensors(resource);
          term_tensors.reserve(src.tensors.size() + 1);
          for (const auto& orig : src.tensors) {
            auto copy = orig.Clone(resource);
            MRCanonicalizeRealCoulombInteraction(copy);
            term_tensors.push_back(std::move(copy));
          }
          if (ma > 0) {
            std::pmr::vector<WickIndex> rdm_axes(resource);
            rdm_axes.reserve(2 * ma);
            for (std::size_t u = 0; u < ma; ++u) {
              rdm_axes.push_back(str.pairs[ac_slots[u]].create);
            }
            for (std::size_t u = 0; u < ma; ++u) {
              const auto v = matched_ad_for_ac[u];
              rdm_axes.push_back(str.pairs[ad_slots[v]].annihilate);
            }
            term_tensors.emplace_back(MRRDMTensor(ma), rdm_axes, false, 0,
                                      resource);
          } else if (include_rdm0) {
            term_tensors.emplace_back(MRRDMTensor(0),
                                      std::span<const WickIndex>{}, false, 0,
                                      resource);
          }

          WickTerm lowered(resource);
          lowered.coefficient = coeff;
          lowered.deltas.assign(str.deltas.begin(), str.deltas.end());
          for (std::size_t r = 0; r < mi; ++r) {
            lowered.deltas.push_back({str.pairs[ic_slots[r]].create,
                                      str.pairs[id_slots[perm[r]]].annihilate});
          }
          lowered.summed_indices.assign(src.summed.begin(), src.summed.end());
          lowered.tensors.reserve(term_tensors.size());
          for (const auto& tt : term_tensors) {
            lowered.tensors.push_back(
                {tt.tensor, tt.indices, tt.conjugates, tt.antisymmetric_split});
          }
          if (!MRResolveFixedSpectatorDeltas(lowered, resource)) {
            continue;
          }
          emit(lowered);
        } while (std::next_permutation(perm.begin(), perm.end()));
      }
    }
  });

  // Canonicalize spin-free RDM bosonic slot-pair symmetry:
  // Gamma^(m)[p_{pi(1)}..p_{pi(m)}, q_{pi(1)}..q_{pi(m)}] = Gamma^(m)[p_1..p_m,
  // q_1..q_m], and eliminate OutputConstraints via MRDeltaTensor.
  std::optional<TensorEquation> lowered(
      TensorEquation::Generate(output, resource, [&](auto emit) {
        for (const auto& term : raw_eq.Terms()) {
          ArrayRequire(term.DimensionFactors().empty(),
                       ArrayErrorCode::kExpression);
          WickTerm clean(resource);
          clean.coefficient = term.Coefficient();
          clean.summed_indices.assign(term.ReductionIndices().begin(),
                                      term.ReductionIndices().end());
          std::pmr::vector<std::pmr::vector<WickIndex>> rdm_storage(resource);
          std::pmr::vector<std::array<WickIndex, 2>> delta_axes(resource);
          rdm_storage.reserve(term.Inputs().size());
          delta_axes.reserve(term.OutputConstraints().size());

          for (auto use : term.Inputs()) {
            std::size_t r = 0;
            if (MRIsRDMTensor(use.tensor, r) && r >= 2) {
              std::array<std::size_t, 4> order{0, 1, 2, 3};
              auto ord = std::span(order).first(r);
              std::ranges::sort(ord, [&](std::size_t a, std::size_t b) {
                return std::tie(use.indices[a], use.indices[r + a]) <
                       std::tie(use.indices[b], use.indices[r + b]);
              });
              auto& sorted = rdm_storage.emplace_back(2 * r);
              for (std::size_t i = 0; i < r; ++i) {
                sorted[i] = use.indices[ord[i]];
                sorted[r + i] = use.indices[r + ord[i]];
              }
              use.indices = sorted;
            }
            clean.tensors.push_back(use);
          }
          for (const auto& c : term.OutputConstraints()) {
            auto& pair = delta_axes.emplace_back(std::array{c.lhs, c.rhs});
            clean.tensors.push_back(
                {MRDeltaTensor(MRDomainOf(c.lhs)), pair, false, 0});
          }
          if (clean.tensors.empty()) {
            clean.tensors.push_back({MRRDMTensor(0), {}, false, 0});
          }
          emit(clean);
        }
      }));

  // Re-canonicalize real 8-fold Coulomb integrals after dummy renaming and
  // coalesce to fixed point.
  for (int round = 0; round < 6; ++round) {
    auto next = TensorEquation::Generate(output, resource, [&](auto emit) {
      for (const auto& term : lowered->Terms()) {
        WickTerm clean(resource);
        clean.coefficient = term.Coefficient();
        clean.summed_indices.assign(term.ReductionIndices().begin(),
                                    term.ReductionIndices().end());
        std::pmr::vector<MROwnedTensor> copies(resource);
        copies.reserve(term.Inputs().size());
        for (const auto& use : term.Inputs()) {
          copies.emplace_back(use.tensor, use.indices, use.conjugates,
                              use.antisymmetric_split, resource);
          MRCanonicalizeRealCoulombInteraction(copies.back());
          std::size_t r = 0;
          if (MRIsRDMTensor(copies.back().tensor, r) && r >= 2) {
            std::array<std::size_t, 4> order{0, 1, 2, 3};
            auto ord = std::span(order).first(r);
            auto& idx = copies.back().indices;
            std::ranges::sort(ord, [&](std::size_t a, std::size_t b) {
              return std::tie(idx[a], idx[r + a]) <
                     std::tie(idx[b], idx[r + b]);
            });
            std::array<WickIndex, 8> tmp{};
            for (std::size_t i = 0; i < r; ++i) {
              tmp[i] = idx[ord[i]];
              tmp[r + i] = idx[r + ord[i]];
            }
            std::copy_n(tmp.begin(), 2 * r, idx.begin());
          }
        }
        for (const auto& c : copies) {
          clean.tensors.push_back(
              {c.tensor, c.indices, c.conjugates, c.antisymmetric_split});
        }
        emit(clean);
      }
    });
    const bool fixed = std::ranges::equal(
        lowered->Terms(), next.Terms(), [](const auto& a, const auto& b) {
          return a.SameForm(b) && a.Coefficient() == b.Coefficient();
        });
    lowered.emplace(std::move(next));
    if (fixed) {
      break;
    }
  }
  return std::move(*lowered);
}

}  // namespace autoqc
#endif  // AUTOQC_WICK_MULTIREFERENCE_HPP
