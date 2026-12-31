// Independent exact/typed adaptation of the SplitBinary/MergeIntermediates
// ideas in Yxwxwx/wick_qc equation/graph.hpp (Apache-2.0, snapshot
// 8af471e459d3ca3c15c31d1df920db97aa1e6d7a). See docs/wick_qc.LICENSE.
#ifndef AUTOQC_WICK_OPTIMIZE_HPP
#define AUTOQC_WICK_OPTIMIZE_HPP
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <optional>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/einsum.hpp"
#include "wick/graph.hpp"
#include "wick/scalar.hpp"
#include "wick/wick.hpp"
namespace autoqc {
// Host-only, exact binary DAG. Nodes own their indices; Outputs identifies
// root nodes in source-equation order. The resource must outlive the program.
// No numerical storage, derivative tape or execution policy is owned here.
class WickContractionProgram {
 public:
  struct Counts {
    std::size_t original_binary_steps = 0, binary_steps = 0, shared_hits = 0;
    long double original_model_flops = 0, model_flops = 0;
  };
  // Inputs are independent equations over leaf tensors, never other roots.
  // Shape identities, conjugation and declared antisymmetry enter every key.
  // The fixed 16 occupied / 64 other-domain cost model only selects a path.
  static WickContractionProgram Build(
      std::span<const TensorEquation* const> equations,
      std::pmr::memory_resource* resource) {
    return BuildImpl(equations, resource, false);
  }
  // Some external kernels require contracted axes in their original order.
  enum class AxisOrder : std::uint8_t { kPreserve, kFlexible };
  // Exact distributivity with a cost filter; derivative banks may grow.
  static WickContractionProgram BuildFactored(
      std::span<const TensorEquation* const> equations,
      std::pmr::memory_resource* resource,
      AxisOrder axes_policy = AxisOrder::kPreserve) {
    return BuildImpl(equations, resource, true, axes_policy);
  }

 private:
  static WickContractionProgram BuildImpl(
      std::span<const TensorEquation* const> equations,
      std::pmr::memory_resource* resource, bool factor_sums,
      AxisOrder axes_policy = AxisOrder::kPreserve) {
    ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
    WickContractionProgram result(resource);
    std::uint64_t last = 0;
    std::pmr::unordered_map<std::uint64_t, std::span<const WickIndex>>
        signatures(resource);
    for (std::size_t i = 0; i < equations.size(); ++i) {
      const auto* equation = equations[i];
      ArrayRequire(equation != nullptr, ArrayErrorCode::kExpression);
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(equations[j]->Output().tensor != equation->Output().tensor,
                     ArrayErrorCode::kExpression);
      }
      last = std::max(last, equation->Output().tensor);
      for (const auto& term : equation->Terms()) {
        ArrayRequire(!term.Inputs().empty() && term.Inputs().size() <= 12 &&
                         term.DimensionFactors().empty() &&
                         term.OutputConstraints().empty(),
                     ArrayErrorCode::kExpression);
        for (const auto& input : term.Inputs()) {
          const auto [signature, inserted] =
              signatures.emplace(input.tensor, input.indices);
          if (!inserted) {
            ArrayRequire(signature->second.size() == input.indices.size(),
                         ArrayErrorCode::kExpression);
            for (std::size_t axis = 0; axis < input.indices.size(); ++axis) {
              ArrayRequire(
                  WickSameDomain(signature->second[axis], input.indices[axis]),
                  ArrayErrorCode::kExpression);
            }
          }
          for (const auto* target : equations) {
            ArrayRequire(
                target != nullptr && target->Output().tensor != input.tensor,
                ArrayErrorCode::kExpression);
          }
          last = std::max(last, input.tensor);
        }
      }
    }
    std::pmr::unordered_multimap<std::uint64_t, std::size_t> forms(resource),
        sums(resource);
    const auto lower =
        [&](auto&& self, const TensorEquation& source, bool root,
            std::span<WickIndex> parent) -> std::pair<std::uint64_t, bool> {
      std::optional<TensorEquation> combined;
      if (factor_sums) {
        const auto cost = [&](std::span<const WickTensorUse> inputs,
                              std::span<const WickIndex> output) {
          if (inputs.size() < 2) {
            return 0.L;
          }
          std::pmr::vector<WickIndex> labels(resource);
          for (const auto& input : inputs) {
            for (const auto x : input.indices) {
              if (!Has(labels, x)) {
                labels.push_back(x);
              }
            }
          }
          std::pmr::vector<std::size_t> occurrences(labels.size(), 0, resource);
          for (std::size_t p = 0; p < inputs.size(); ++p) {
            for (const auto x : inputs[p].indices) {
              occurrences[std::ranges::find(labels, x) - labels.begin()] |=
                  1UZ << p;
            }
          }
          const auto live = [&](std::size_t mask, std::size_t at) {
            return (occurrences[at] & mask) &&
                   ((occurrences[at] & ~mask) || Has(output, labels[at]));
          };
          const auto product = [&](std::size_t a, std::size_t b) {
            long double value = 1;
            for (std::size_t at = 0; at < labels.size(); ++at) {
              if (live(a, at) || live(b, at)) {
                value *= Extent(labels[at]);
              }
            }
            return value;
          };
          std::pmr::vector<ArrayEinsumPathState> states(
              1UZ << inputs.size(), ArrayEinsumPathState{}, resource);
          for (std::size_t p = 0; p < inputs.size(); ++p) {
            states[1UZ << p] = {0, 0, 0, 0, false};
          }
          ArrayOptimizeEinsumPath(states, kMaxAllocation / sizeof(double),
                                  product);
          return states.back().cost;
        };
        if (root) {
          for (const auto& term : source.Terms()) {
            if (term.Inputs().size() > 1) {
              result.counts_.original_binary_steps =
                  ArraySizeAdd(result.counts_.original_binary_steps,
                               term.Inputs().size() - 1);
              result.counts_.original_model_flops +=
                  cost(term.Inputs(), source.Output().indices);
            }
          }
        }
        std::pmr::vector<bool> taken(source.Terms().size(), false, resource);
        const auto boundary = [&](const TensorEquationTerm& term,
                                  std::size_t common) {
          std::pmr::vector<WickIndex> rest(resource), result(resource);
          for (std::size_t p = 0; p < term.Inputs().size(); ++p) {
            if (p != common) {
              for (const auto& x : term.Inputs()[p].indices) {
                if (!Has(rest, x)) {
                  rest.push_back(x);
                }
              }
            }
          }
          for (const auto x : term.Inputs()[common].indices) {
            if (Has(rest, x) && !Has(result, x)) {
              result.push_back(x);
            }
          }
          for (const auto x : source.Output().indices) {
            if (Has(rest, x) && !Has(result, x)) {
              result.push_back(x);
            }
          }
          return result;
        };
        const auto copied = [&](const TensorEquationTerm& from, auto emit) {
          WickTerm value(resource);
          value.coefficient = from.Coefficient();
          value.tensors.assign(from.Inputs().begin(), from.Inputs().end());
          value.summed_indices.assign(from.ReductionIndices().begin(),
                                      from.ReductionIndices().end());
          emit(value);
        };
        combined.emplace(
            TensorEquation::Generate(source.Output(), resource, [&](auto emit) {
              for (std::size_t first = 0; first < source.Terms().size();
                   ++first) {
                if (taken[first]) {
                  continue;
                }
                const auto& original = source.Terms()[first];
                std::pmr::vector<std::pair<std::size_t, std::size_t>> best(
                    resource);
                std::pmr::vector<WickIndex> best_boundary(resource);
                std::size_t best_operand = 0;
                long double best_saving = 0;
                if (original.Inputs().size() > 1) {
                  for (std::size_t operand = 0;
                       operand < original.Inputs().size(); ++operand) {
                    const auto common = original.Inputs()[operand];
                    const auto axes = boundary(original, operand);
                    std::pmr::vector<std::pair<std::size_t, std::size_t>> group(
                        resource);
                    for (std::size_t j = first; j < source.Terms().size();
                         ++j) {
                      const auto& term = source.Terms()[j];
                      if (taken[j] || term.Inputs().size() < 2) {
                        continue;
                      }
                      for (std::size_t p = 0; p < term.Inputs().size(); ++p) {
                        if (term.Inputs()[p] == common &&
                            boundary(term, p) == axes) {
                          group.emplace_back(j, p);
                          break;
                        }
                      }
                    }
                    if (group.size() < 2) {
                      continue;
                    }
                    long double saving = 0, volume = 1;
                    for (const auto x : axes) {
                      volume *= Extent(x);
                    }
                    for (const auto [term_id, skipped] : group) {
                      const auto& term = source.Terms()[term_id];
                      std::pmr::vector<WickTensorUse> rest(resource);
                      for (std::size_t p = 0; p < term.Inputs().size(); ++p) {
                        if (p != skipped) {
                          rest.push_back(term.Inputs()[p]);
                        }
                      }
                      saving += cost(term.Inputs(), source.Output().indices) -
                                cost(rest, axes) - volume;
                    }
                    const std::array pair{common, WickTensorUse{0, axes}};
                    saving -= cost(pair, source.Output().indices);
                    if (saving > best_saving) {
                      best = std::move(group);
                      best_boundary = axes;
                      best_operand = operand;
                      best_saving = saving;
                    }
                  }
                }
                if (best.size() < 2) {
                  copied(original, emit);
                  taken[first] = true;
                  continue;
                }
                ArrayRequire(last < std::numeric_limits<std::uint64_t>::max(),
                             ArrayErrorCode::kOverflow);
                const auto id = ++last;
                const auto inner = TensorEquation::Generate(
                    {id, best_boundary}, resource, [&](auto inside) {
                      for (const auto [term_id, operand] : best) {
                        const auto& term = source.Terms()[term_id];
                        WickTerm value(resource);
                        value.coefficient = term.Coefficient();
                        for (std::size_t p = 0; p < term.Inputs().size(); ++p) {
                          if (p == operand) {
                            continue;
                          }
                          const auto use = term.Inputs()[p];
                          value.tensors.push_back(use);
                          for (const auto x : use.indices) {
                            if (!Has(best_boundary, x) &&
                                !Has(value.summed_indices, x)) {
                              value.summed_indices.push_back(x);
                            }
                          }
                        }
                        inside(value);
                      }
                    });
                for (const auto [term_id, operand] : best) {
                  (void)operand;
                  taken[term_id] = true;
                }
                if (inner.Terms().empty()) {
                  continue;
                }
                const auto [inner_id, negative] =
                    self(self, inner, false, best_boundary);
                WickTerm value(resource);
                value.coefficient = {WickRational{negative ? -1 : 1},
                                     WickRational{}};
                value.tensors = {original.Inputs()[best_operand],
                                 {inner_id, best_boundary}};
                for (const auto& use : value.tensors) {
                  for (const auto x : use.indices) {
                    if (!Has(source.Output().indices, x) &&
                        !Has(value.summed_indices, x)) {
                      value.summed_indices.push_back(x);
                    }
                  }
                }
                emit(value);
              }
            }));
      }
      const auto* equation = combined ? &*combined : &source;
      // Binary products become unary uses after lowering. Rename their free
      // axes like the original permutations, keeping all domains and spins.
      auto signature = equation->Output();
      std::pmr::vector<WickIndex> canonical_axes(resource);
      if (!root && std::ranges::all_of(equation->Terms(), [](const auto& term) {
            return term.Inputs().size() > 1 || term.ReductionIndices().empty();
          })) {
        for (auto x : signature.indices) {
          x.label = canonical_axes.size();
          canonical_axes.push_back(x);
        }
        signature.indices = canonical_axes;
      }
      auto final =
          TensorEquation::Generate(signature, resource, [&](auto append) {
            const auto emit = [&](WickTerm term) {
              std::pmr::vector<WickIndex> mapped(resource);
              if (!canonical_axes.empty()) {
                const auto order = equation->Output().indices;
                for (const auto& x : term.tensors[0].indices) {
                  const auto pos = std::ranges::find(order, x);
                  ArrayRequire(pos != order.end(), ArrayErrorCode::kExpression);
                  mapped.push_back(
                      canonical_axes[as<std::size_t>(pos - order.begin())]);
                }
                term.tensors[0].indices = mapped;
              }
              append(term);
            };
            for (const auto& original : equation->Terms()) {
              const auto count = original.Inputs().size();
              if (count == 1) {
                WickTerm term(resource);
                term.coefficient = original.Coefficient();
                term.tensors.assign(original.Inputs().begin(),
                                    original.Inputs().end());
                term.summed_indices.assign(original.ReductionIndices().begin(),
                                           original.ReductionIndices().end());
                emit(std::move(term));
                continue;
              }
              std::pmr::vector<WickIndex> labels(resource);
              for (const auto& input : original.Inputs()) {
                for (const auto& index : input.indices) {
                  if (!Has(labels, index)) {
                    labels.push_back(index);
                  }
                }
              }
              std::pmr::vector<std::size_t> occurrences(labels.size(), 0,
                                                        resource);
              for (std::size_t i = 0; i < count; ++i) {
                for (const auto& index : original.Inputs()[i].indices) {
                  occurrences[std::ranges::find(labels, index) -
                              labels.begin()] |= 1UZ << i;
                }
              }
              const auto live = [&](std::size_t mask, std::size_t at) {
                return (occurrences[at] & mask) &&
                       ((occurrences[at] & ~mask) ||
                        Has(equation->Output().indices, labels[at]));
              };
              const auto product = [&](std::size_t a, std::size_t b) {
                long double size = 1;
                for (std::size_t at = 0; at < labels.size(); ++at) {
                  if (live(a, at) || live(b, at)) {
                    size *= Extent(labels[at]);
                  }
                }
                ArrayRequire(std::isfinite(size), ArrayErrorCode::kOverflow);
                return size;
              };
              std::pmr::vector<ArrayEinsumPathState> states(
                  1UZ << count, ArrayEinsumPathState{}, resource);
              for (std::size_t i = 0; i < count; ++i) {
                states[1UZ << i] = {0, 0, 0, 0, false};
              }
              ArrayOptimizeEinsumPath(states, kMaxAllocation / sizeof(double),
                                      product);
              const auto all = (1UZ << count) - 1;
              ArrayRequire(
                  std::isfinite(states[all].cost) && states[all].split != 0,
                  ArrayErrorCode::kWorkspace);
              if (!factor_sums) {
                result.counts_.original_binary_steps = ArraySizeAdd(
                    result.counts_.original_binary_steps, count - 1);
                result.counts_.original_model_flops += states[all].cost;
              }
              const auto build = [&](auto&& self, std::size_t mask) -> Operand {
                if (std::has_single_bit(mask)) {
                  return Operand(original.Inputs()[std::countr_zero(mask)],
                                 resource);
                }
                auto a = states[mask].split, b = mask ^ a;
                if (states[mask].reverse) {
                  std::swap(a, b);
                }
                auto left = self(self, a), right = self(self, b);
                const auto key = [](const Operand& x) {
                  return std::tuple(x.tensor, x.conjugates, x.split);
                };
                if (key(right) < key(left)) {
                  std::swap(left, right);
                }
                std::pmr::vector<WickIndex> output(resource);
                for (const auto* operand : {&left, &right}) {
                  for (const auto& index : operand->indices) {
                    const auto at =
                        std::ranges::find(labels, index) - labels.begin();
                    ArrayRequire(at >= 0 && as<std::size_t>(at) < labels.size(),
                                 ArrayErrorCode::kExpression);
                    if (live(mask, as<std::size_t>(at)) &&
                        !Has(output, index)) {
                      output.push_back(index);
                    }
                  }
                }
                ArrayRequire(last < std::numeric_limits<std::uint64_t>::max(),
                             ArrayErrorCode::kOverflow);
                const auto candidate_id = last + 1;
                std::pmr::vector<WickIndex> actual(resource),
                    canonical(resource);
                const auto rename = [&](const WickIndex& index) {
                  const auto found = std::ranges::find(actual, index);
                  if (found != actual.end()) {
                    return canonical[found - actual.begin()];
                  }
                  auto mapped = index;
                  mapped.label = 0;
                  while (Has(canonical, mapped)) {
                    ArrayRequire(mapped.label <
                                     std::numeric_limits<std::uint64_t>::max(),
                                 ArrayErrorCode::kOverflow);
                    ++mapped.label;
                  }
                  actual.push_back(index);
                  canonical.push_back(mapped);
                  return mapped;
                };
                std::pmr::vector<WickIndex> li(left.indices.begin(),
                                               left.indices.end(), resource),
                    ri(right.indices.begin(), right.indices.end(), resource);
                for (auto& x : li) {
                  x = rename(x);
                }
                for (auto& x : ri) {
                  x = rename(x);
                }
                std::pmr::vector<WickIndex> target(resource);
                for (const auto& x : output) {
                  target.push_back(rename(x));
                }
                WickTerm term(resource);
                term.tensors = {
                    {left.tensor, li, left.conjugates, left.split},
                    {right.tensor, ri, right.conjugates, right.split}};
                for (const auto& x : canonical) {
                  if (!Has(target, x)) {
                    term.summed_indices.push_back(x);
                  }
                }
                auto candidate = TensorEquation::FromExpression(
                    std::span(&term, 1), {candidate_id, target}, resource);
                ArrayRequire(candidate.Terms().size() == 1,
                             ArrayErrorCode::kExpression);
                const auto hash = Hash(candidate);
                const auto [first, end] = forms.equal_range(hash);
                const auto same =
                    std::find_if(first, end, [&](const auto& item) {
                      return Same(candidate, result.nodes_[item.second]);
                    });
                const auto factor = left.factor * right.factor;
                if (same != end) {
                  const auto& prior = result.nodes_[same->second];
                  const auto phase = candidate.Terms()[0].Coefficient() *
                                     prior.Terms()[0].Coefficient();
                  ArrayRequire(phase.imaginary == WickRational{} &&
                                   (phase.real == WickRational{1} ||
                                    phase.real == WickRational{-1}),
                               ArrayErrorCode::kExpression);
                  result.counts_.shared_hits =
                      ArraySizeAdd(result.counts_.shared_hits, 1);
                  return Operand(prior.Output().tensor, output, factor * phase,
                                 resource);
                }
                const auto at = result.nodes_.size();
                result.nodes_.push_back(std::move(candidate));
                forms.emplace(hash, at);
                last = candidate_id;
                return Operand(candidate_id, output, factor, resource);
              };
              auto complete = build(build, all);
              WickTerm term(resource);
              term.coefficient = original.Coefficient() * complete.factor;
              term.tensors = {complete.View()};
              emit(std::move(term));
            }
          });
      if (root) {
        result.outputs_.push_back(result.nodes_.size());
      } else if (!final.Terms().empty()) {
        // Preserve all public output slots. Forward ±X inside the DAG so
        // that the parent can share the same product for either sign.
        const auto& term = final.Terms().front();
        const auto& input = term.Inputs().front();
        const WickExactScalar unit{WickRational{1}, {}};
        if (final.Terms().size() == 1 &&
            (term.Coefficient() == unit || term.Coefficient() == -unit) &&
            term.ReductionIndices().empty() && !input.conjugates &&
            !input.antisymmetric_split &&
            (axes_policy == AxisOrder::kPreserve
                 ? std::ranges::equal(input.indices, final.Output().indices)
                 : std::ranges::is_permutation(input.indices,
                                               final.Output().indices))) {
          if (axes_policy == AxisOrder::kFlexible) {
            // Undo any local relabeling when forwarding the view to the parent.
            const auto axes = final.Output().indices;
            for (auto i = 0UZ; i < axes.size(); ++i) {
              const auto k =
                  std::ranges::find(axes, input.indices[i]) - axes.begin();
              parent[i] = source.Output().indices[as<std::size_t>(k)];
            }
          }
          return {input.tensor, term.Coefficient() == -unit};
        }
        // Hash the first form as a hint. Require one common sign for
        // the complete ordered sum before reusing its producer.
        const auto key = Hash(final);
        const auto [first, end] = sums.equal_range(key);
        for (auto it = first; it != end; ++it) {
          const auto& prior = result.nodes_[it->second];
          const bool negative =
              prior.Terms().front().Coefficient() != term.Coefficient();
          const auto match = [negative](const auto& a, const auto& b) {
            const auto c = b.Coefficient();
            constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
            if (negative && (c.real.Numerator() == kMin ||
                             c.imaginary.Numerator() == kMin)) {
              return false;
            }
            return a.Coefficient() == (negative ? -c : c) && a.SameForm(b);
          };
          if (std::ranges::equal(prior.Output().indices,
                                 final.Output().indices) &&
              std::ranges::equal(prior.Terms(), final.Terms(), match)) {
            ++result.counts_.shared_hits;
            return {prior.Output().tensor, negative};
          }
        }
        sums.emplace(key, result.nodes_.size());
      }
      result.nodes_.push_back(std::move(final));
      return {source.Output().tensor, false};
    };
    for (const auto* equation : equations) {
      lower(lower, *equation, true, {});
    }
    std::pmr::vector<WickIndex> axes(resource);
    for (const auto& node : result.nodes_) {
      for (const auto& term : node.Terms()) {
        if (term.Inputs().size() == 2) {
          axes.clear();
          long double size = 1;
          for (const auto& input : term.Inputs()) {
            for (const auto& index : input.indices) {
              if (!Has(axes, index)) {
                axes.push_back(index);
                size *= Extent(index);
              }
            }
          }
          result.counts_.binary_steps =
              ArraySizeAdd(result.counts_.binary_steps, 1);
          result.counts_.model_flops += 2 * size;
        }
      }
    }
    ArrayRequire(std::isfinite(result.counts_.original_model_flops) &&
                     std::isfinite(result.counts_.model_flops),
                 ArrayErrorCode::kOverflow);
    return result;
  }

 public:
  const Counts& Stats() const {
    return counts_;
  }
  std::span<const TensorEquation> Nodes() const {
    return nodes_;
  }
  std::span<const std::size_t> Outputs() const {
    return outputs_;
  }
  WickContractionProgram(const WickContractionProgram&) = delete;
  WickContractionProgram& operator=(const WickContractionProgram&) = delete;
  WickContractionProgram(WickContractionProgram&&) = default;
  WickContractionProgram& operator=(WickContractionProgram&&) = delete;
  ~WickContractionProgram() = default;

 private:
  struct Operand {
    std::uint64_t tensor;
    std::pmr::vector<WickIndex> indices;
    bool conjugates = false;
    std::size_t split = 0;
    WickExactScalar factor{WickRational{1}, WickRational{}};
    Operand(WickTensorUse use, std::pmr::memory_resource* resource)
        : tensor(use.tensor),
          indices(use.indices.begin(), use.indices.end(), resource),
          conjugates(use.conjugates),
          split(use.antisymmetric_split) {}
    Operand(std::uint64_t id, std::span<const WickIndex> axes,
            WickExactScalar coefficient, std::pmr::memory_resource* resource)
        : tensor(id),
          indices(axes.begin(), axes.end(), resource),
          factor(coefficient) {}
    Operand(const Operand&) = delete;
    Operand& operator=(const Operand&) = delete;
    Operand(Operand&&) = default;
    Operand& operator=(Operand&&) = default;
    ~Operand() = default;
    WickTensorUse View() const {
      return {tensor, indices, conjugates, split};
    }
  };
  explicit WickContractionProgram(std::pmr::memory_resource* resource)
      : nodes_(resource), outputs_(resource) {}
  template <class Range>
  static bool Has(const Range& range, const WickIndex& index) {
    return std::ranges::find(range, index) != range.end();
  }
  static long double Extent(const WickIndex& index) {
    return index.occupation == WickOccupation::kOccupied ? 16 : 64;
  }
  static bool Same(const TensorEquation& a, const TensorEquation& b) {
    return std::ranges::equal(a.Output().indices, b.Output().indices) &&
           a.Terms()[0].SameForm(b.Terms()[0]);
  }
  static std::uint64_t Hash(const TensorEquation& equation) {
    std::uint64_t result = 0xcbf29ce484222325ULL;
    const auto word = [&](std::uint64_t value) {
      result = (result ^ value) * 0x100000001b3ULL;
    };
    const auto indices = [&](std::span<const WickIndex> values) {
      word(values.size());
      for (const auto& x : values) {
        word(x.label);
        word(x.space);
        word(std::to_underlying(x.occupation));
        word(std::to_underlying(x.spin));
      }
    };
    for (const auto& input : equation.Terms()[0].Inputs()) {
      word(input.tensor);
      word(input.conjugates);
      word(input.antisymmetric_split);
      indices(input.indices);
    }
    indices(equation.Output().indices);
    indices(equation.Terms()[0].ReductionIndices());
    return result;
  }
  std::pmr::vector<TensorEquation> nodes_;
  std::pmr::vector<std::size_t> outputs_;
  Counts counts_;
};
}  // namespace autoqc
#endif
