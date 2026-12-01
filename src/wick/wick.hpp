// Adapted from Yxwxwx/wick_qc, symbolic/wick.hpp, Apache-2.0.
// Source snapshot: 8af471e459d3ca3c15c31d1df920db97aa1e6d7a.
// See docs/wick_qc.LICENSE. This header contains host algebra, no tensor
// runtime.
#ifndef AUTOQC_WICK_WICK_HPP
#define AUTOQC_WICK_WICK_HPP

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <span>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "wick/scalar.hpp"

namespace autoqc {

enum class WickOccupation : std::uint8_t { kOccupied, kVirtual };
enum class WickSpin : std::uint8_t { kGeneral, kAlpha, kBeta };
enum class WickOperator : std::uint8_t { kCreation, kAnnihilation };

// Space identity includes the orbital basis, selection and ordering. Labels
// name symbolic indices within that space; equal dimensions imply nothing.
struct WickIndex {
  std::uint64_t label;
  std::uint64_t space;
  WickOccupation occupation;
  WickSpin spin = WickSpin::kGeneral;
  constexpr auto operator<=>(const WickIndex&) const = default;
};
struct WickFermion {
  WickIndex index;
  WickOperator kind;
  constexpr auto operator<=>(const WickFermion&) const = default;
  constexpr bool IsQuasiparticleCreator() const {
    return (kind == WickOperator::kCreation) !=
           (index.occupation == WickOccupation::kOccupied);
  }
};
struct WickDelta {
  WickIndex lhs, rhs;
  constexpr auto operator<=>(const WickDelta&) const = default;
};
// The index span borrows the caller's build arena, including after cloning a
// term. No writable numerical alias or tensor ownership is introduced here.
struct WickTensorUse {
  std::uint64_t tensor;
  std::span<const WickIndex> indices;
  bool conjugates = false;
  // Trusted algebraic declaration: independent antisymmetry of [0,split)
  // and [split,rank). Zero means no declaration, not a numerical test.
  std::size_t antisymmetric_split = 0;
  bool operator==(const WickTensorUse& other) const {
    return tensor == other.tensor && conjugates == other.conjugates &&
           antisymmetric_split == other.antisymmetric_split &&
           std::ranges::equal(indices, other.indices);
  }
};

inline bool WickSameDomain(const WickIndex& a, const WickIndex& b) {
  return a.space == b.space && a.occupation == b.occupation && a.spin == b.spin;
}

// (I,z) -> (I[order], phase*conj^conjugates(z)). Compose applies rhs first.
// No group closure or factorial-sized permutation table is constructed.
class WickSymmetryAction {
 public:
  WickSymmetryAction(std::span<const std::size_t> order, WickExactScalar phase,
                     bool conjugates, std::pmr::memory_resource* resource)
      : order_(CheckedResource(resource)),
        phase_(phase),
        conjugates_(conjugates) {
    for (std::size_t i = 0; i < order.size(); ++i) {
      ArrayRequire(order[i] < order.size(), ArrayErrorCode::kExpression);
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(order[j] != order[i], ArrayErrorCode::kExpression);
      }
    }
    ArrayRequire(phase * phase.Conjugate() ==
                     WickExactScalar{WickRational{1}, WickRational{}},
                 ArrayErrorCode::kExpression);
    order_.assign(order.begin(), order.end());
  }
  WickSymmetryAction(const WickSymmetryAction&) = delete;
  WickSymmetryAction& operator=(const WickSymmetryAction&) = delete;
  WickSymmetryAction(WickSymmetryAction&&) = default;
  WickSymmetryAction& operator=(WickSymmetryAction&&) = delete;
  ~WickSymmetryAction() = default;

  std::span<const std::size_t> Order() const {
    return order_;
  }
  WickExactScalar Phase() const {
    return phase_;
  }
  bool Conjugates() const {
    return conjugates_;
  }
  WickSymmetryAction Compose(const WickSymmetryAction& rhs,
                             std::pmr::memory_resource* resource) const {
    ArrayRequire(order_.size() == rhs.order_.size(),
                 ArrayErrorCode::kExpression);
    const auto phase =
        phase_ * (conjugates_ ? rhs.phase_.Conjugate() : rhs.phase_);
    // Reuse the validated permutation's storage before replacing its values.
    WickSymmetryAction result(order_, phase, conjugates_ != rhs.conjugates_,
                              resource);
    for (std::size_t i = 0; i < order_.size(); ++i) {
      result.order_[i] = rhs.order_[order_[i]];
    }
    return result;
  }

 private:
  static std::pmr::memory_resource* CheckedResource(
      std::pmr::memory_resource* resource) {
    ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
    return resource;
  }
  std::pmr::vector<std::size_t> order_;
  WickExactScalar phase_;
  bool conjugates_;
};

struct WickTerm {
  explicit WickTerm(std::pmr::memory_resource* resource)
      : operators(CheckedResource(resource)),
        deltas(resource),
        tensors(resource),
        summed_indices(resource) {}
  WickTerm(const WickTerm&) = delete;
  WickTerm& operator=(const WickTerm&) = delete;
  WickTerm(WickTerm&&) = default;
  WickTerm& operator=(WickTerm&&) = delete;
  ~WickTerm() = default;

  WickTerm Clone(std::pmr::memory_resource* resource) const {
    WickTerm result(resource);
    result.coefficient = coefficient;
    result.operators.assign(operators.begin(), operators.end());
    result.deltas.assign(deltas.begin(), deltas.end());
    result.tensors.assign(tensors.begin(), tensors.end());
    result.summed_indices.assign(summed_indices.begin(), summed_indices.end());
    return result;
  }
  WickTerm Adjoint(std::pmr::memory_resource* resource) const {
    auto result = Clone(resource);
    result.coefficient = coefficient.Conjugate();
    std::ranges::reverse(result.operators);
    for (auto& op : result.operators) {
      op.kind = op.kind == WickOperator::kCreation ? WickOperator::kAnnihilation
                                                   : WickOperator::kCreation;
    }
    for (auto& tensor : result.tensors) {
      tensor.conjugates = !tensor.conjugates;
    }
    return result;
  }

  WickExactScalar coefficient{WickRational{1}, WickRational{}};
  std::pmr::vector<WickFermion> operators;
  std::pmr::vector<WickDelta> deltas;
  std::pmr::vector<WickTensorUse> tensors;
  std::pmr::vector<WickIndex> summed_indices;

 private:
  static std::pmr::memory_resource* CheckedResource(
      std::pmr::memory_resource* resource) {
    ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
    return resource;
  }
};
using WickExpression = std::pmr::vector<WickTerm>;

inline void WickValidateTerm(const WickTerm& input) {
  auto valid_index = [](const WickIndex& index) {
    ArrayRequire(index.occupation <= WickOccupation::kVirtual &&
                     index.spin <= WickSpin::kBeta,
                 ArrayErrorCode::kExpression);
  };
  for (const auto& op : input.operators) {
    valid_index(op.index);
    ArrayRequire(op.kind <= WickOperator::kAnnihilation,
                 ArrayErrorCode::kExpression);
  }
  for (const auto& delta : input.deltas) {
    valid_index(delta.lhs);
    valid_index(delta.rhs);
  }
  for (const auto& tensor : input.tensors) {
    for (const auto& index : tensor.indices) {
      valid_index(index);
    }
    if (tensor.antisymmetric_split) {
      ArrayRequire(tensor.antisymmetric_split < tensor.indices.size(),
                   ArrayErrorCode::kExpression);
      for (std::size_t i = 1; i < tensor.indices.size(); ++i) {
        if (i != tensor.antisymmetric_split) {
          ArrayRequire(WickSameDomain(tensor.indices[i - 1], tensor.indices[i]),
                       ArrayErrorCode::kExpression);
        }
      }
    }
  }
  for (const auto& index : input.summed_indices) {
    valid_index(index);
  }
}

inline void WickMergeTerm(WickTerm term, WickExpression& result) {
  const auto* resource = result.get_allocator().resource();
  ArrayRequire(term.operators.get_allocator().resource() == resource &&
                   term.deltas.get_allocator().resource() == resource &&
                   term.tensors.get_allocator().resource() == resource &&
                   term.summed_indices.get_allocator().resource() == resource,
               ArrayErrorCode::kWorkspace);
  for (auto& delta : term.deltas) {
    if (delta.rhs < delta.lhs) {
      std::swap(delta.lhs, delta.rhs);
    }
  }
  std::ranges::sort(term.deltas);
  std::ranges::sort(term.summed_indices);
  auto same = std::ranges::find_if(result, [&](const WickTerm& prior) {
    return prior.operators == term.operators && prior.deltas == term.deltas &&
           prior.tensors == term.tensors &&
           prior.summed_indices == term.summed_indices;
  });
  if (same == result.end()) {
    result.push_back(std::move(term));
  } else {
    same->coefficient = same->coefficient + term.coefficient;
  }
}

inline WickExpression WickRemoveZeroTerms(WickExpression terms) {
  // Move construction preserves each nested resource; no allocator-changing
  // assignment is needed to compact exact cancellations.
  WickExpression result(terms.get_allocator().resource());
  for (auto& term : terms) {
    if (term.coefficient != WickExactScalar{}) {
      result.push_back(std::move(term));
    }
  }
  return result;
}

inline bool WickCanContract(const WickFermion& lhs, const WickFermion& rhs) {
  return !lhs.IsQuasiparticleCreator() && rhs.IsQuasiparticleCreator() &&
         lhs.kind != rhs.kind && lhs.index.space == rhs.index.space &&
         lhs.index.occupation == rhs.index.occupation &&
         lhs.index.spin == rhs.index.spin;
}

// Build-time determinant normal ordering by the CAR: uv = -vu + {u,v}.
// Results retain symbolic deltas; eliminating summed indices belongs to the
// equation layer. No dimension or real-valued ERI symmetry is assumed.
inline WickExpression WickNormalOrder(const WickTerm& input,
                                      std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  WickValidateTerm(input);
  WickExpression pending(resource), result(resource);
  pending.push_back(input.Clone(resource));
  while (!pending.empty()) {
    auto term = std::move(pending.back());
    pending.pop_back();
    if (term.coefficient == WickExactScalar{}) {
      continue;
    }
    const auto lhs = std::ranges::adjacent_find(
        term.operators, [](const WickFermion& a, const WickFermion& b) {
          const bool a_creator = a.IsQuasiparticleCreator();
          const bool b_creator = b.IsQuasiparticleCreator();
          return a_creator == b_creator ? !(a < b) : !a_creator;
        });
    if (lhs == term.operators.end()) {
      WickMergeTerm(std::move(term), result);
      continue;
    }
    const auto rhs = lhs + 1;
    if (*lhs == *rhs) {
      continue;
    }
    if (WickCanContract(*lhs, *rhs)) {
      auto contracted = term.Clone(resource);
      const auto first =
          contracted.operators.begin() + (lhs - term.operators.begin());
      contracted.operators.erase(first, first + 2);
      contracted.deltas.push_back({lhs->index, rhs->index});
      pending.push_back(std::move(contracted));
    }
    std::iter_swap(lhs, rhs);
    term.coefficient = -term.coefficient;
    pending.push_back(std::move(term));
  }
  return WickRemoveZeroTerms(std::move(result));
}

// Generate only perfect contraction matchings for <Phi|input|Phi>. Removing
// the first endpoint fixes pairing order and counts each matching once; its
// partner crosses j-1 fermions. No open-operator branches are materialized.
inline WickExpression WickVacuumExpectation(
    const WickTerm& input, std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  WickValidateTerm(input);
  WickExpression pending(resource), result(resource);
  if (input.operators.size() % 2 != 0) {
    return result;
  }
  pending.push_back(input.Clone(resource));
  while (!pending.empty()) {
    auto term = std::move(pending.back());
    pending.pop_back();
    if (term.coefficient == WickExactScalar{}) {
      continue;
    }
    if (term.operators.empty()) {
      WickMergeTerm(std::move(term), result);
      continue;
    }
    // A quasiparticle creator on the bra or annihilator on the ket gives zero.
    if (term.operators.front().IsQuasiparticleCreator() ||
        !term.operators.back().IsQuasiparticleCreator()) {
      continue;
    }
    for (std::size_t j = 1; j < term.operators.size(); ++j) {
      if (!WickCanContract(term.operators.front(), term.operators[j])) {
        continue;
      }
      auto contracted = term.Clone(resource);
      contracted.deltas.push_back(
          {term.operators.front().index, term.operators[j].index});
      contracted.operators.erase(contracted.operators.begin() +
                                 as<std::ptrdiff_t>(j));
      contracted.operators.erase(contracted.operators.begin());
      if (j % 2 == 0) {
        contracted.coefficient = -contracted.coefficient;
      }
      pending.push_back(std::move(contracted));
    }
  }
  return WickRemoveZeroTerms(std::move(result));
}

}  // namespace autoqc
#endif  // AUTOQC_WICK_WICK_HPP
