// Adapted from Yxwxwx/wick_qc equation/graph.hpp (Apache-2.0),
// 8af471e459d3ca3c15c31d1df920db97aa1e6d7a; see docs/wick_qc.LICENSE.
#ifndef AUTOQC_WICK_GRAPH_HPP
#define AUTOQC_WICK_GRAPH_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "wick/wick.hpp"

namespace autoqc {

// Build metadata only. Unlike a borrowed WickTerm, an equation owns every
// input index span, so a source expansion arena may be released after lowering.
class TensorEquationTerm {
 public:
  TensorEquationTerm(WickExactScalar coefficient,
                     std::span<const WickTensorUse> inputs,
                     std::span<const WickIndex> reductions,
                     std::span<const WickIndex> dimensions,
                     std::span<const WickDelta> constraints,
                     std::pmr::memory_resource* resource)
      : coefficient_(coefficient),
        indices_(CheckedResource(resource)),
        inputs_(resource),
        reductions_(resource),
        dimensions_(resource),
        constraints_(resource) {
    std::size_t count = 0;
    for (const auto& input : inputs) {
      count = ArraySizeAdd(count, input.indices.size());
    }
    indices_.reserve(count);
    inputs_.reserve(inputs.size());
    for (const auto& input : inputs) {
      const auto start = indices_.size();
      indices_.insert(indices_.end(), input.indices.begin(),
                      input.indices.end());
      inputs_.push_back({input.tensor,
                         std::span<const WickIndex>(indices_).subspan(
                             start, input.indices.size()),
                         input.conjugates, input.antisymmetric_split});
    }
    reductions_.assign(reductions.begin(), reductions.end());
    dimensions_.assign(dimensions.begin(), dimensions.end());
    constraints_.assign(constraints.begin(), constraints.end());
  }
  TensorEquationTerm(const TensorEquationTerm&) = delete;
  TensorEquationTerm& operator=(const TensorEquationTerm&) = delete;
  TensorEquationTerm(TensorEquationTerm&&) = default;
  TensorEquationTerm& operator=(TensorEquationTerm&&) = delete;
  ~TensorEquationTerm() = default;

  WickExactScalar Coefficient() const {
    return coefficient_;
  }
  std::span<const WickTensorUse> Inputs() const {
    return inputs_;
  }
  std::span<const WickIndex> ReductionIndices() const {
    return reductions_;
  }
  // Each entry contributes the dimension of one closed delta component.
  // Distinct components in the same domain multiply, e.g. n*n, not n.
  std::span<const WickIndex> DimensionFactors() const {
    return dimensions_;
  }
  std::span<const WickDelta> OutputConstraints() const {
    return constraints_;
  }
  bool SameForm(const TensorEquationTerm& other) const {
    return inputs_ == other.inputs_ && reductions_ == other.reductions_ &&
           dimensions_ == other.dimensions_ &&
           constraints_ == other.constraints_;
  }

 private:
  friend class TensorEquation;
  // Bucket hint only: exact SameForm remains authoritative on collisions.
  std::uint64_t FormHash() const {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    const auto word = [&](std::uint64_t value) {
      hash = (hash ^ value) * 0x100000001b3ULL;
    };
    const auto index = [&](const WickIndex& value) {
      word(value.label);
      word(value.space);
      word(std::to_underlying(value.occupation));
      word(std::to_underlying(value.spin));
    };
    const auto indices = [&](std::span<const WickIndex> values) {
      word(values.size());
      for (const auto& value : values) {
        index(value);
      }
    };
    word(inputs_.size());
    for (const auto& input : inputs_) {
      word(input.tensor);
      word(input.conjugates);
      word(input.antisymmetric_split);
      indices(input.indices);
    }
    indices(reductions_);
    indices(dimensions_);
    word(constraints_.size());
    for (const auto& constraint : constraints_) {
      index(constraint.lhs);
      index(constraint.rhs);
    }
    return hash;
  }
  static std::pmr::memory_resource* CheckedResource(
      std::pmr::memory_resource* resource) {
    ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
    return resource;
  }
  WickExactScalar coefficient_;
  std::pmr::vector<WickIndex> indices_;
  std::pmr::vector<WickTensorUse> inputs_;
  std::pmr::vector<WickIndex> reductions_, dimensions_;
  std::pmr::vector<WickDelta> constraints_;
};

inline TensorEquationTerm WickNormalizeEquationTerm(
    const WickTerm& term, std::span<const WickIndex> output,
    std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  WickValidateTerm(term);
  ArrayRequire(term.operators.empty(), ArrayErrorCode::kExpression);
  std::pmr::vector<WickIndex> indices(output.begin(), output.end(), resource);
  indices.insert(indices.end(), term.summed_indices.begin(),
                 term.summed_indices.end());
  for (const auto& tensor : term.tensors) {
    indices.insert(indices.end(), tensor.indices.begin(), tensor.indices.end());
  }
  for (const auto& delta : term.deltas) {
    ArrayRequire(WickSameDomain(delta.lhs, delta.rhs),
                 ArrayErrorCode::kExpression);
    indices.push_back(delta.lhs);
    indices.push_back(delta.rhs);
  }
  std::ranges::sort(indices);
  indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
  const auto contains = [](auto values, const WickIndex& index) {
    return std::ranges::find(values, index) != values.end();
  };
  for (std::size_t i = 0; i < output.size(); ++i) {
    ArrayRequire(!contains(output.first(i), output[i]) &&
                     !contains(std::span(term.summed_indices), output[i]),
                 ArrayErrorCode::kExpression);
  }
  for (std::size_t i = 0; i < term.summed_indices.size(); ++i) {
    ArrayRequire(!contains(std::span(term.summed_indices).first(i),
                           term.summed_indices[i]),
                 ArrayErrorCode::kExpression);
  }
  for (const auto& index : indices) {
    ArrayRequire(contains(output, index) ||
                     contains(std::span(term.summed_indices), index),
                 ArrayErrorCode::kExpression);
  }
  const auto position = [&](const WickIndex& index) {
    const auto at = std::ranges::lower_bound(indices, index);
    ArrayRequire(at != indices.end() && *at == index,
                 ArrayErrorCode::kExpression);
    return as<std::size_t>(at - indices.begin());
  };
  std::pmr::vector<std::size_t> parents(indices.size(), resource);
  std::iota(parents.begin(), parents.end(), 0);
  const auto root = [&](std::size_t at) {
    while (parents[at] != at) {
      at = parents[at];
    }
    return at;
  };
  const auto priority = [&](std::size_t at) {
    const auto free = std::ranges::find(output, indices[at]);
    return free != output.end() ? as<std::size_t>(free - output.begin())
                                : ArraySizeAdd(output.size(), at);
  };
  for (const auto& delta : term.deltas) {
    auto a = root(position(delta.lhs)), b = root(position(delta.rhs));
    if (priority(b) < priority(a)) {
      std::swap(a, b);
    }
    parents[b] = a;
  }
  for (std::size_t i = 0; i < parents.size(); ++i) {
    parents[i] = root(i);
  }
  std::pmr::vector<WickIndex> canonical(indices.begin(), indices.end(),
                                        resource);
  std::pmr::vector<WickIndex> used(output.begin(), output.end(), resource);
  std::pmr::vector<std::uint8_t> assigned(indices.size(), 0, resource);
  const auto rename = [&](std::size_t at) {
    at = parents[at];
    if (contains(output, indices[at])) {
      return indices[at];
    }
    if (!assigned[at]) {
      auto index = indices[at];
      index.label = 0;
      while (contains(std::span(used), index)) {
        ArrayRequire(index.label < std::numeric_limits<std::uint64_t>::max(),
                     ArrayErrorCode::kOverflow);
        ++index.label;
      }
      canonical[at] = index;
      used.push_back(index);
      assigned[at] = 1;
    }
    return canonical[at];
  };
  std::pmr::vector<WickTensorUse> ordered(term.tensors.begin(),
                                          term.tensors.end(), resource);
  std::ranges::sort(ordered, [](const auto& a, const auto& b) {
    const auto x = std::tuple(a.tensor, a.conjugates, a.indices.size(),
                              a.antisymmetric_split);
    const auto y = std::tuple(b.tensor, b.conjugates, b.indices.size(),
                              b.antisymmetric_split);
    return x != y ? x < y
                  : std::lexicographical_compare(
                        a.indices.begin(), a.indices.end(), b.indices.begin(),
                        b.indices.end());
  });
  std::size_t axis_count = 0;
  for (const auto& tensor : ordered) {
    axis_count = ArraySizeAdd(axis_count, tensor.indices.size());
  }
  std::pmr::vector<WickIndex> storage(resource), reductions(resource),
      dimensions(resource);
  std::pmr::vector<WickTensorUse> inputs(resource);
  storage.reserve(axis_count);
  auto coefficient = term.coefficient;
  for (const auto& tensor : ordered) {
    const auto start = storage.size();
    for (const auto& index : tensor.indices) {
      storage.push_back(indices[parents[position(index)]]);
    }
    if (tensor.antisymmetric_split) {
      const auto sort_group = [&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) {
          for (auto j = i; j > first && storage[j] < storage[j - 1]; --j) {
            std::swap(storage[j], storage[j - 1]);
            coefficient = -coefficient;
          }
        }
        for (std::size_t i = first + 1; i < last; ++i) {
          if (storage[i] == storage[i - 1]) {
            coefficient = {};
          }
        }
      };
      sort_group(start, start + tensor.antisymmetric_split);
      sort_group(start + tensor.antisymmetric_split, storage.size());
    }
    for (std::size_t i = start; i < storage.size(); ++i) {
      const auto mapped = rename(position(storage[i]));
      storage[i] = mapped;
      if (!contains(output, mapped) &&
          !contains(std::span(reductions), mapped)) {
        reductions.push_back(mapped);
      }
    }
    inputs.push_back({tensor.tensor,
                      std::span<const WickIndex>(storage).subspan(
                          start, tensor.indices.size()),
                      tensor.conjugates, tensor.antisymmetric_split});
  }
  // A bound delta component without a tensor occurrence is a trace, not one.
  std::pmr::vector<std::size_t> traces(resource);
  for (const auto& index : term.summed_indices) {
    const auto at = parents[position(index)];
    if (!contains(output, indices[at]) && !assigned[at] &&
        std::ranges::find(traces, at) == traces.end()) {
      traces.push_back(at);
    }
  }
  std::ranges::sort(traces, [&](auto a, auto b) {
    const auto key = [&](auto at) {
      return std::tuple(indices[at].space, indices[at].occupation,
                        indices[at].spin, indices[at].label);
    };
    return key(a) < key(b);
  });
  for (const auto at : traces) {
    dimensions.push_back(rename(at));
  }
  std::pmr::vector<WickDelta> constraints(resource);
  for (const auto& index : output) {
    const auto representative = indices[parents[position(index)]];
    if (representative != index) {
      constraints.push_back({representative, index});
    }
  }
  return {coefficient, inputs, reductions, dimensions, constraints, resource};
}

class TensorEquation {
 public:
  TensorEquation(const TensorEquation&) = delete;
  TensorEquation& operator=(const TensorEquation&) = delete;
  TensorEquation(TensorEquation&&) = default;
  TensorEquation& operator=(TensorEquation&&) = delete;
  ~TensorEquation() = default;

  static TensorEquation FromExpression(std::span<const WickTerm> expression,
                                       WickTensorUse output,
                                       std::pmr::memory_resource* resource) {
    return Generate(output, resource, [&](auto emit) {
      for (const auto& term : expression) {
        emit(term);
      }
    });
  }

  // Normalize each ephemeral term before its borrowed index arena disappears.
  // The producer never owns result metadata; failures release the whole result.
  template <class Generator>
  static TensorEquation Generate(WickTensorUse output,
                                 std::pmr::memory_resource* resource,
                                 Generator&& generator) {
    ArrayRequire(resource != nullptr && !output.conjugates &&
                     !output.antisymmetric_split,
                 ArrayErrorCode::kExpression);
    TensorEquation result(output, resource);
    std::pmr::unordered_multimap<std::uint64_t, std::size_t> forms(resource);
    // Also validate zero equations and output domain enums.
    WickTerm validation(resource);
    validation.tensors.push_back(output);
    WickValidateTerm(validation);
    (void)WickNormalizeEquationTerm(validation, output.indices, resource);
    generator([&](const WickTerm& original) {
      auto term = WickNormalizeEquationTerm(original, output.indices, resource);
      if (term.Coefficient() == WickExactScalar{}) {
        return;
      }
      const auto key = term.FormHash();
      const auto [first, last] = forms.equal_range(key);
      const auto same = std::find_if(first, last, [&](const auto& entry) {
        return result.terms_[entry.second].SameForm(term);
      });
      if (same == last) {
        const auto at = result.terms_.size();
        result.terms_.push_back(std::move(term));
        forms.emplace(key, at);
      } else {
        auto& prior = result.terms_[same->second];
        prior.coefficient_ = prior.coefficient_ + term.coefficient_;
      }
    });
    std::pmr::vector<TensorEquationTerm> nonzero(resource);
    for (auto& term : result.terms_) {
      if (term.Coefficient() != WickExactScalar{}) {
        nonzero.push_back(std::move(term));
      }
    }
    result.terms_.swap(nonzero);
    return result;
  }
  WickTensorUse Output() const {
    return {tensor_, output_, false};
  }
  std::span<const TensorEquationTerm> Terms() const {
    return terms_;
  }

  // One exact refinement pass, with independent target-resource ownership.
  // Sorting antisymmetric groups may expose further dummy/operand equivalence
  // on later passes; this is not a complete graph-isomorphism canonicalizer.
  TensorEquation Coalesce(std::pmr::memory_resource* resource) const {
    return Generate(Output(), resource, [&](auto emit) {
      for (const auto& term : terms_) {
        WickTerm source(resource);
        source.coefficient = term.Coefficient();
        source.tensors.assign(term.Inputs().begin(), term.Inputs().end());
        source.summed_indices.assign(term.ReductionIndices().begin(),
                                     term.ReductionIndices().end());
        source.summed_indices.insert(source.summed_indices.end(),
                                     term.DimensionFactors().begin(),
                                     term.DimensionFactors().end());
        source.deltas.assign(term.OutputConstraints().begin(),
                             term.OutputConstraints().end());
        emit(source);
      }
    });
  }

 private:
  TensorEquation(WickTensorUse output, std::pmr::memory_resource* resource)
      : tensor_(output.tensor),
        output_(output.indices.begin(), output.indices.end(), resource),
        terms_(resource) {}
  std::uint64_t tensor_;
  std::pmr::vector<WickIndex> output_;
  std::pmr::vector<TensorEquationTerm> terms_;
};

// Direct alone lowers chemists' (pq|rs). With exchange, the input denotes
// <pq||rs> = (pr|qs) - (ps|qr). The two factors form a bilinear product,
// including for complex orbitals. Their axis order is [Q,bra,ket].
struct WickCoulombRule {
  std::uint64_t integral;
  std::array<std::uint64_t, 2> direct;
  std::optional<std::array<std::uint64_t, 2>> exchange = std::nullopt;
};

inline TensorEquation WickFactorizeCoulomb(
    const TensorEquation& equation, std::span<const WickCoulombRule> rules,
    WickIndex auxiliary, std::pmr::memory_resource* resource) {
  for (std::size_t i = 0; i < rules.size(); ++i) {
    ArrayRequire(
        std::ranges::find(rules.first(i), rules[i].integral,
                          &WickCoulombRule::integral) == rules.first(i).end(),
        ArrayErrorCode::kExpression);
  }
  const auto distinct = [&](WickIndex index) {
    return !WickSameDomain(index, auxiliary);
  };
  ArrayRequire(std::ranges::all_of(equation.Output().indices, distinct),
               ArrayErrorCode::kExpression);
  return TensorEquation::Generate(equation.Output(), resource, [&](auto emit) {
    for (const auto& term : equation.Terms()) {
      WickTerm result(resource);
      result.coefficient = term.Coefficient();
      result.summed_indices.assign(term.ReductionIndices().begin(),
                                   term.ReductionIndices().end());
      result.summed_indices.insert(result.summed_indices.end(),
                                   term.DimensionFactors().begin(),
                                   term.DimensionFactors().end());
      result.deltas.assign(term.OutputConstraints().begin(),
                           term.OutputConstraints().end());
      ArrayRequire(std::ranges::all_of(result.summed_indices, distinct),
                   ArrayErrorCode::kExpression);
      const auto expand = [&](auto&& self, std::size_t pos) -> void {
        if (pos == term.Inputs().size()) {
          emit(result);
          return;
        }
        const auto& input = term.Inputs()[pos];
        const auto rule =
            std::ranges::find(rules, input.tensor, &WickCoulombRule::integral);
        if (rule == rules.end()) {
          result.tensors.push_back(input);
          self(self, pos + 1);
          result.tensors.pop_back();
          return;
        }
        const auto x = input.indices;
        ArrayRequire(x.size() == 4 &&
                         (input.antisymmetric_split == 0 ||
                          (input.antisymmetric_split == 2 && rule->exchange)),
                     ArrayErrorCode::kExpression);
        // Each ERI occurrence has an independent contracted auxiliary label.
        auto q = auxiliary;
        q.label = pos;
        result.summed_indices.push_back(q);
        const auto pair = [&](const auto& ids, std::size_t a, std::size_t b,
                              std::size_t c) {
          const std::array left{q, x[0], x[a]}, right{q, x[b], x[c]};
          result.tensors.push_back({ids[0], left, input.conjugates});
          result.tensors.push_back({ids[1], right, input.conjugates});
          self(self, pos + 1);
          result.tensors.pop_back();
          result.tensors.pop_back();
        };
        if (rule->exchange) {
          pair(rule->direct, 2, 1, 3);
          result.coefficient = -result.coefficient;
          pair(*rule->exchange, 3, 1, 2);
          result.coefficient = -result.coefficient;
        } else {
          pair(rule->direct, 1, 2, 3);
        }
        result.summed_indices.pop_back();
      };
      expand(expand, 0);
    }
  });
}

}  // namespace autoqc
#endif  // AUTOQC_WICK_GRAPH_HPP
