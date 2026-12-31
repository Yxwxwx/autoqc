#ifndef AUTOQC_WICK_CODEGEN_HPP
#define AUTOQC_WICK_CODEGEN_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory_resource>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/einsum.hpp"
#include "utils/msg.hpp"
#include "wick/graph.hpp"
#include "wick/optimize.hpp"
#include "wick/scalar.hpp"
#include "wick/wick.hpp"

namespace autoqc {

enum class WickPointwiseMode : std::uint8_t { kDescriptor, kFiniteRealified };

// Emit only pointwise expressions and scalar full-domain dot products. Matrix
// contractions require lowering through the existing einsum/BLAS boundary;
// reject them here rather than scalarizing a GEMM before Enzyme can see it.
inline void EmitPointwiseEquation(
    std::FILE* file, const TensorEquation& equation, std::string_view symbol,
    std::span<const WickTensorUse> bindings,
    std::pmr::memory_resource* resource,
    WickPointwiseMode mode = WickPointwiseMode::kDescriptor) {
  ArrayRequire(file != nullptr && resource != nullptr,
               ArrayErrorCode::kWorkspace);
  ArrayRequire(mode <= WickPointwiseMode::kFiniteRealified,
               ArrayErrorCode::kExpression);
  const auto letter = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  ArrayRequire(
      !symbol.empty() && symbol.size() <= 120 && letter(symbol.front()) &&
          std::ranges::all_of(symbol,
                              [&](char c) {
                                return letter(c) || (c >= '0' && c <= '9') ||
                                       c == '_';
                              }),
      ArrayErrorCode::kExpression);
  struct Domain {
    WickIndex index;
    std::size_t input, axis;
    bool from_output;
  };
  std::pmr::vector<Domain> domains(resource);
  const auto domain = [&](const WickIndex& index) {
    const auto found = std::ranges::find_if(domains, [&](const auto& item) {
      return WickSameDomain(index, item.index);
    });
    ArrayRequire(found != domains.end(), ArrayErrorCode::kExpression);
    return as<std::size_t>(found - domains.begin());
  };
  const auto add_domain = [&](const WickIndex& index, std::size_t input,
                              std::size_t axis, bool from_output) {
    if (std::ranges::none_of(domains, [&](const auto& item) {
          return WickSameDomain(index, item.index);
        })) {
      domains.push_back({index, input, axis, from_output});
    }
  };
  for (std::size_t i = 0; i < bindings.size(); ++i) {
    ArrayRequire(!bindings[i].conjugates, ArrayErrorCode::kExpression);
    for (std::size_t j = 0; j < i; ++j) {
      ArrayRequire(bindings[i].tensor != bindings[j].tensor,
                   ArrayErrorCode::kExpression);
    }
    for (std::size_t axis = 0; axis < bindings[i].indices.size(); ++axis) {
      add_domain(bindings[i].indices[axis], i, axis, false);
    }
  }
  const auto output = equation.Output();
  for (std::size_t axis = 0; axis < output.indices.size(); ++axis) {
    add_domain(output.indices[axis], 0, axis, true);
  }
  const auto slot = [&](const WickTensorUse& input) {
    const auto found = std::ranges::find_if(bindings, [&](const auto& binding) {
      return binding.tensor == input.tensor;
    });
    ArrayRequire(found != bindings.end() &&
                     found->indices.size() == input.indices.size(),
                 ArrayErrorCode::kExpression);
    for (std::size_t i = 0; i < input.indices.size(); ++i) {
      ArrayRequire(WickSameDomain(found->indices[i], input.indices[i]),
                   ArrayErrorCode::kExpression);
    }
    return as<std::size_t>(found - bindings.begin());
  };
  bool complex_coefficient = false;
  // All representability checks precede writing any source text.
  for (const auto& term : equation.Terms()) {
    complex_coefficient |= term.Coefficient().imaginary != WickRational{};
    ArrayRequire(output.indices.empty() || term.ReductionIndices().empty(),
                 ArrayErrorCode::kExpression);
    for (const auto& input : term.Inputs()) {
      (void)slot(input);
      if (!term.ReductionIndices().empty() && !input.indices.empty()) {
        ArrayRequire(input.indices.size() == term.ReductionIndices().size(),
                     ArrayErrorCode::kExpression);
        for (const auto& index : term.ReductionIndices()) {
          ArrayRequire(std::ranges::count(input.indices, index) == 1,
                       ArrayErrorCode::kExpression);
        }
      }
    }
    for (const auto& index : term.DimensionFactors()) {
      (void)domain(index);
    }
  }
  const auto write = [&](std::string_view text) {
    ArrayRequire(msg::write(file, text) == text.size(),
                 ArrayErrorCode::kBackend);
  };
  if (mode == WickPointwiseMode::kFiniteRealified) {
    ArrayRequire(
        std::ranges::none_of(domains,
                             [](const auto& item) { return item.from_output; }),
        ArrayErrorCode::kExpression);
    write("#if defined(AUTOQC_FINITE_KERNELS_COMPILE)\n");
    msg::print<0>(file,
                  "template<class T> inline auto {}Dimensions(const "
                  "std::array<NDArray<const T>, {}>& inputs) {{\n",
                  symbol, bindings.size());
    for (std::size_t b = 0; b < bindings.size(); ++b) {
      msg::print<0>(file, "ArrayRequire(inputs[{}].Rank() == {});\n", b,
                    bindings[b].indices.size());
    }
    for (std::size_t d = 0; d < domains.size(); ++d) {
      msg::print<0>(file, "const auto n{} = inputs[{}].shape()[{}];\n", d,
                    domains[d].input, domains[d].axis);
    }
    for (std::size_t b = 0; b < bindings.size(); ++b) {
      for (std::size_t axis = 0; axis < bindings[b].indices.size(); ++axis) {
        msg::print<0>(file, "ArrayRequire(inputs[{}].shape()[{}] == n{});\n", b,
                      axis, domain(bindings[b].indices[axis]));
      }
    }
    msg::print<0>(file, "return std::array<std::size_t, {}>{{", domains.size());
    for (std::size_t d = 0; d < domains.size(); ++d) {
      msg::print<0>(file, "{}n{}", d ? "," : "", d);
    }
    write("};\n}\n");
    msg::print<0>(file,
                  "inline std::size_t {}Elements(const std::size_t* dims) {{\n",
                  symbol);
    write("std::size_t count = 1;\n");
    for (const auto& index : output.indices) {
      msg::print<0>(file, "count = ArrayMultiply(count, dims[{}]);\n",
                    domain(index));
    }
    if (output.indices.empty()) {
      write("(void)dims;\n");
    }
    write("return count;\n}\n");
    msg::print<0>(file,
                  "template<class Real, bool complex> [[gnu::noinline]] inline "
                  "void {}Finite(\n"
                  "const Real* const* inputs, Real* __restrict output, const "
                  "std::size_t* dims) {{\n"
                  "constexpr std::size_t components = complex ? 2 : "
                  "1;\n(void)inputs; (void)dims;\n",
                  symbol);
    if (complex_coefficient) {
      write("static_assert(complex);\n");
    }
    for (std::size_t d = 0; d < domains.size(); ++d) {
      msg::print<0>(file, "[[maybe_unused]] const auto n{} = dims[{}];\n", d,
                    d);
    }
    const auto variable = [&](const auto& term, const WickIndex& index) {
      const auto free = std::ranges::find(output.indices, index);
      if (free != output.indices.end()) {
        return as<std::size_t>(free - output.indices.begin());
      }
      const auto reduced = std::ranges::find(term.ReductionIndices(), index);
      ArrayRequire(reduced != term.ReductionIndices().end(),
                   ArrayErrorCode::kExpression);
      return output.indices.size() +
             as<std::size_t>(reduced - term.ReductionIndices().begin());
    };
    const auto dense_offset = [&](std::span<const WickIndex> indices,
                                  const auto& var) {
      for (std::size_t i = 0; i < indices.size(); ++i) {
        write("(");
      }
      write("0");
      for (const auto& index : indices) {
        msg::print<0>(file, " * n{} + idx{})", domain(index), var(index));
      }
    };
    for (std::size_t axis = 0; axis < output.indices.size(); ++axis) {
      msg::print<0>(file, "for(std::size_t idx{}=0;idx{}<n{};++idx{}) {{\n",
                    axis, axis, domain(output.indices[axis]), axis);
    }
    write("Real value_r{}; [[maybe_unused]] Real value_i{};\n");
    for (const auto& term : equation.Terms()) {
      const auto var = [&](const auto& index) { return variable(term, index); };
      for (std::size_t axis = 0; axis < term.ReductionIndices().size();
           ++axis) {
        const auto i = output.indices.size() + axis;
        msg::print<0>(file, "for(std::size_t idx{}=0;idx{}<n{};++idx{}) {{\n",
                      i, i, domain(term.ReductionIndices()[axis]), i);
      }
      write("{\n");
      if (!term.OutputConstraints().empty()) {
        write("if(true");
        for (const auto& delta : term.OutputConstraints()) {
          msg::print<0>(file, " && idx{}==idx{}", var(delta.lhs),
                        var(delta.rhs));
        }
        write(") {\n");
      }
      const auto number = [&](WickRational x) {
        msg::print<0>(file, "autoqc::as<Real>({}.0)/autoqc::as<Real>({}.0)",
                      x.Numerator(), x.Denominator());
      };
      write("Real term_r = ");
      number(term.Coefficient().real);
      write("; [[maybe_unused]] Real term_i = ");
      number(term.Coefficient().imaginary);
      write(";\n");
      for (const auto& input : term.Inputs()) {
        write("{\nconst auto at = ");
        dense_offset(input.indices, var);
        write(";\n");
        msg::print<0>(file, "const Real x_r = inputs[{}][components*at];\n",
                      slot(input));
        write("if constexpr(complex) {\n");
        msg::print<0>(file, "const Real x_i = {}inputs[{}][components*at+1];\n",
                      input.conjugates ? "-" : "", slot(input));
        write(
            "const Real next_r = term_r*x_r - term_i*x_i;\n"
            "term_i = term_r*x_i + term_i*x_r; term_r = next_r;\n"
            "} else { term_r *= x_r; }\n}\n");
      }
      for (const auto& index : term.DimensionFactors()) {
        msg::print<0>(file,
                      "term_r *= autoqc::as<Real>(n{});\nif "
                      "constexpr(complex) term_i *= autoqc::as<Real>(n{});\n",
                      domain(index), domain(index));
      }
      write("value_r += term_r; if constexpr(complex) value_i += term_i;\n");
      if (!term.OutputConstraints().empty()) {
        write("}\n");
      }
      write("}\n");
      for (std::size_t axis = 0; axis < term.ReductionIndices().size();
           ++axis) {
        write("}\n");
      }
    }
    write("const auto at = ");
    dense_offset(output.indices, [&](const auto& index) {
      return as<std::size_t>(std::ranges::find(output.indices, index) -
                             output.indices.begin());
    });
    write(
        ";\noutput[components*at] = value_r;\nif constexpr(complex) "
        "output[components*at+1] = value_i;\n");
    for (std::size_t axis = 0; axis < output.indices.size(); ++axis) {
      write("}\n");
    }
    write("}\n#endif\n");
    return;
  }
  msg::print<0>(file,
                "template<LapackScalar T> inline void {}(const "
                "std::array<NDArray<const T>, "
                "{}>& inputs, NDArray<T> output) {{\n",
                symbol, bindings.size());
  if (complex_coefficient) {
    write(
        "static_assert(!std::is_arithmetic_v<T>, \"equation has complex "
        "coefficients\");\n");
  }
  msg::print<0>(file, "ArrayRequire(output.Rank() == {});\n",
                output.indices.size());
  for (std::size_t i = 0; i < bindings.size(); ++i) {
    msg::print<0>(file,
                  "ArrayRequire(inputs[{}].Rank() == "
                  "{});\nArrayCheckOutput(output, inputs[{}]);\n",
                  i, bindings[i].indices.size(), i);
  }
  write("ArrayCheckOutput(output);\n");
  for (std::size_t d = 0; d < domains.size(); ++d) {
    const auto& source = domains[d];
    if (source.from_output) {
      msg::print<0>(file, "const auto n{} = output.shape()[{}];\n", d,
                    source.axis);
    } else {
      msg::print<0>(
          file, "[[maybe_unused]] const auto n{} = inputs[{}].shape()[{}];\n",
          d, source.input, source.axis);
    }
  }
  for (std::size_t i = 0; i < bindings.size(); ++i) {
    for (std::size_t axis = 0; axis < bindings[i].indices.size(); ++axis) {
      msg::print<0>(file, "ArrayRequire(inputs[{}].shape()[{}] == n{});\n", i,
                    axis, domain(bindings[i].indices[axis]));
    }
  }
  for (std::size_t axis = 0; axis < output.indices.size(); ++axis) {
    msg::print<0>(file, "ArrayRequire(output.shape()[{}] == n{});\n", axis,
                  domain(output.indices[axis]));
  }
  for (std::size_t axis = 0; axis < output.indices.size(); ++axis) {
    msg::print<0>(file, "for (std::size_t idx{}=0; idx{}<n{}; ++idx{}) {{\n",
                  axis, axis, domain(output.indices[axis]), axis);
  }
  write("T value{};\n");
  const auto emit_offset = [&](auto indices, auto variable,
                               std::string_view view) {
    write("0");
    for (std::size_t axis = 0; axis < indices.size(); ++axis) {
      msg::print<0>(file,
                    " + autoqc::as<std::ptrdiff_t>(idx{}) * {}.strides()[{}]",
                    variable(indices[axis]), view, axis);
    }
  };
  for (const auto& term : equation.Terms()) {
    const auto variable = [&](const WickIndex& index) {
      const auto free = std::ranges::find(output.indices, index);
      if (free != output.indices.end()) {
        return as<std::size_t>(free - output.indices.begin());
      }
      const auto reduced = std::ranges::find(term.ReductionIndices(), index);
      ArrayRequire(reduced != term.ReductionIndices().end(),
                   ArrayErrorCode::kExpression);
      return output.indices.size() +
             as<std::size_t>(reduced - term.ReductionIndices().begin());
    };
    for (std::size_t i = 0; i < term.ReductionIndices().size(); ++i) {
      const auto var = output.indices.size() + i;
      msg::print<0>(file, "for (std::size_t idx{}=0; idx{}<n{}; ++idx{}) {{\n",
                    var, var, domain(term.ReductionIndices()[i]), var);
    }
    if (!term.OutputConstraints().empty()) {
      write("if (true");
      for (const auto& delta : term.OutputConstraints()) {
        msg::print<0>(file, " && idx{} == idx{}", variable(delta.lhs),
                      variable(delta.rhs));
      }
      write(") {\n");
    }
    const auto real = [&](WickRational number) {
      msg::print<0>(
          file,
          "autoqc::as<ArrayReal<T>>({}.0) / autoqc::as<ArrayReal<T>>({}.0)",
          number.Numerator(), number.Denominator());
    };
    write("value += T{");
    real(term.Coefficient().real);
    if (term.Coefficient().imaginary != WickRational{}) {
      write(", ");
      real(term.Coefficient().imaginary);
    }
    write("}");
    for (const auto& input : term.Inputs()) {
      const auto at = slot(input);
      if (input.conjugates) {
        write(" * ArrayConjugate(");
      } else {
        write(" * (");
      }
      msg::print<0>(file, "inputs[{}].Read(", at);
      // Fixed-size formatting buffer; no temporary owning strings.
      char view[64]{};
      const auto formatted = msg::format_to_n(view, 63, "inputs[{}]", at);
      ArrayRequire(formatted.size < 64, ArrayErrorCode::kOverflow);
      emit_offset(input.indices, variable,
                  std::string_view(view, formatted.size));
      write("))");
    }
    for (const auto& dimension : term.DimensionFactors()) {
      msg::print<0>(file, " * autoqc::as<ArrayReal<T>>(n{})",
                    domain(dimension));
    }
    write(";\n");
    if (!term.OutputConstraints().empty()) {
      write("}\n");
    }
    for (std::size_t i = 0; i < term.ReductionIndices().size(); ++i) {
      write("}\n");
    }
  }
  write("output.data()[");
  emit_offset(
      output.indices,
      [&](const WickIndex& index) {
        return as<std::size_t>(std::ranges::find(output.indices, index) -
                               output.indices.begin());
      },
      "output");
  write("] = value;\n");
  for (std::size_t i = 0; i < output.indices.size(); ++i) {
    write("}\n");
  }
  write("}\n");
}

// Host DP chooses complete binary trees, emitted as fixed integer-label paths.
// Binding resolves actual extents, layouts and workspace, never searches trees.
enum class WickContractionOutput : std::uint8_t {
  kFull,
  kTile,
  kCompact,
  kCompactTile
};

inline std::pmr::vector<std::pair<std::size_t, std::size_t>>
WickContractionOrder(const TensorEquationTerm& term,
                     std::span<const WickIndex> output,
                     std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  const auto count = term.Inputs().size();
  ArrayRequire(count > 0 && count <= 12, ArrayErrorCode::kExpression);
  std::pmr::vector<WickIndex> labels(resource);
  for (const auto& input : term.Inputs()) {
    for (const auto& index : input.indices) {
      if (std::ranges::find(labels, index) == labels.end()) {
        labels.push_back(index);
      }
    }
  }
  std::pmr::vector<std::size_t> occurrences(labels.size(), 0, resource);
  for (std::size_t operand = 0; operand < count; ++operand) {
    for (const auto& index : term.Inputs()[operand].indices) {
      const auto at = std::ranges::find(labels, index) - labels.begin();
      occurrences[at] |= 1UZ << operand;
    }
  }
  const auto live = [&](std::size_t mask, std::size_t at) {
    return (occurrences[at] & mask) &&
           ((occurrences[at] & ~mask) ||
            std::ranges::find(output, labels[at]) != output.end());
  };
  const auto product = [&](std::size_t left, std::size_t right) {
    long double elements = 1;
    for (std::size_t at = 0; at < labels.size(); ++at) {
      if (live(left, at) || live(right, at)) {
        // shortcut: one compile-time size profile; add measured candidates
        // when disparate occupied/virtual ratios justify them.
        elements *=
            labels[at].occupation == WickOccupation::kOccupied ? 16 : 64;
      }
    }
    return elements;
  };
  std::pmr::vector<ArrayEinsumPathState> states(
      1UZ << count, ArrayEinsumPathState{}, resource);
  for (std::size_t operand = 0; operand < count; ++operand) {
    states[1UZ << operand] = {0, 0, 0, 0, false};
  }
  ArrayOptimizeEinsumPath(states, kMaxAllocation / sizeof(double), product);
  std::pmr::vector<std::pair<std::size_t, std::size_t>> order(count - 1,
                                                              resource);
  std::size_t step = 0;
  ArrayEmitEinsumPath(states, states.size() - 1, order, step);
  return order;
}

inline void EmitContractionEquation(
    std::FILE* file, const TensorEquation& equation, std::string_view symbol,
    std::span<const WickTensorUse> bindings,
    std::pmr::memory_resource* resource,
    WickContractionOutput mode = WickContractionOutput::kFull,
    std::FILE* definitions = nullptr) {
  ArrayRequire(file != nullptr && resource != nullptr,
               ArrayErrorCode::kWorkspace);
  ArrayRequire(mode <= WickContractionOutput::kCompactTile,
               ArrayErrorCode::kExpression);
  ArrayRequire(definitions == nullptr ||
                   ((mode == WickContractionOutput::kCompact ||
                     mode == WickContractionOutput::kCompactTile) &&
                    definitions != file),
               ArrayErrorCode::kExpression);
  const bool tiled = mode == WickContractionOutput::kTile ||
                     mode == WickContractionOutput::kCompactTile;
  const auto letter = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  ArrayRequire(
      !symbol.empty() && symbol.size() <= 120 && letter(symbol.front()) &&
          std::ranges::all_of(symbol,
                              [&](char c) {
                                return letter(c) || (c >= '0' && c <= '9') ||
                                       c == '_';
                              }),
      ArrayErrorCode::kExpression);
  const auto slot = [&](const WickTensorUse& input) {
    const auto found = std::ranges::find_if(bindings, [&](const auto& binding) {
      return binding.tensor == input.tensor;
    });
    ArrayRequire(found != bindings.end() &&
                     found->indices.size() == input.indices.size(),
                 ArrayErrorCode::kExpression);
    for (std::size_t axis = 0; axis < input.indices.size(); ++axis) {
      ArrayRequire(WickSameDomain(found->indices[axis], input.indices[axis]),
                   ArrayErrorCode::kExpression);
    }
    return as<std::size_t>(found - bindings.begin());
  };
  for (std::size_t b = 0; b < bindings.size(); ++b) {
    ArrayRequire(!bindings[b].conjugates, ArrayErrorCode::kExpression);
    for (std::size_t a = 0; a < b; ++a) {
      ArrayRequire(bindings[a].tensor != bindings[b].tensor,
                   ArrayErrorCode::kExpression);
    }
  }
  const auto output = equation.Output();
  const bool zero = equation.Terms().empty();
  const bool split_prepare = equation.Terms().size() > 512;
  for (const auto& index : output.indices) {
    ArrayRequire(std::ranges::any_of(bindings,
                                     [&](const auto& binding) {
                                       return std::ranges::any_of(
                                           binding.indices,
                                           [&](const auto& axis) {
                                             return WickSameDomain(axis, index);
                                           });
                                     }),
                 ArrayErrorCode::kExpression);
  }
  for (const auto& term : equation.Terms()) {
    ArrayRequire(!term.Inputs().empty() && term.Inputs().size() <= 12 &&
                     term.OutputConstraints().empty() &&
                     term.DimensionFactors().empty(),
                 ArrayErrorCode::kExpression);
    std::size_t axes = 0;
    for (const auto& input : term.Inputs()) {
      axes = ArraySizeAdd(axes, input.indices.size());
    }
    ArrayRequire(
        axes <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
        ArrayErrorCode::kOverflow);
    for (const auto& input : term.Inputs()) {
      (void)slot(input);
    }
    for (const auto& index : output.indices) {
      ArrayRequire(std::ranges::any_of(term.Inputs(),
                                       [&](const auto& input) {
                                         return std::ranges::find(input.indices,
                                                                  index) !=
                                                input.indices.end();
                                       }),
                   ArrayErrorCode::kExpression);
    }
  }
  // All unsupported forms and bindings have been rejected before source I/O.
  const auto write = [&](std::string_view text) {
    ArrayRequire(msg::write(file, text) == text.size(),
                 ArrayErrorCode::kBackend);
  };
  if (mode == WickContractionOutput::kCompact ||
      mode == WickContractionOutput::kCompactTile) {
    ArrayRequire(!zero, ArrayErrorCode::kExpression);
    struct Recipe {
      std::size_t first_input, inputs, first_label, first_order;
      WickExactScalar coefficient;
    };
    std::pmr::vector<WickIndex> domains(resource);
    const auto domain = [&](const WickIndex& index) {
      const auto found = std::ranges::find_if(domains, [&](const auto& prior) {
        return WickSameDomain(prior, index);
      });
      const auto at = static_cast<std::size_t>(found - domains.begin());
      if (found == domains.end()) {
        domains.push_back(index);
      }
      return at;
    };
    std::pmr::vector<std::size_t> ranks(resource), binding_domains(resource),
        output_domains(resource);
    for (const auto& binding : bindings) {
      ranks.push_back(binding.indices.size());
      for (const auto& index : binding.indices) {
        binding_domains.push_back(domain(index));
      }
    }
    for (const auto& index : output.indices) {
      output_domains.push_back(domain(index));
    }
    std::pmr::vector<std::pair<std::size_t, bool>> uses(resource);
    std::pmr::vector<int> input_labels(resource), output_labels(resource),
        free_axes(resource);
    std::pmr::vector<std::pair<std::size_t, std::size_t>> orders(resource);
    std::pmr::vector<Recipe> recipes(resource);
    std::size_t max_inputs = 0, max_axes = 0;
    for (const auto& term : equation.Terms()) {
      const auto count = term.Inputs().size();
      max_inputs = std::max(max_inputs, count);
      recipes.push_back({uses.size(), count, input_labels.size(), orders.size(),
                         term.Coefficient()});
      std::pmr::vector<WickIndex> labels(resource);
      for (const auto& input : term.Inputs()) {
        uses.emplace_back(slot(input), input.conjugates);
        for (const auto& index : input.indices) {
          const auto found = std::ranges::find(labels, index);
          const auto at = static_cast<std::size_t>(found - labels.begin());
          if (found == labels.end()) {
            labels.push_back(index);
          }
          input_labels.push_back(as<int>(at));
          if (tiled) {
            const auto free = std::ranges::find(output.indices, index);
            free_axes.push_back(free == output.indices.end()
                                    ? -1
                                    : as<int>(free - output.indices.begin()));
          }
        }
      }
      for (const auto& index : output.indices) {
        output_labels.push_back(
            as<int>(std::ranges::find(labels, index) - labels.begin()));
      }
      const auto order = WickContractionOrder(term, output.indices, resource);
      ArrayRequire(order.size() == count - 1, ArrayErrorCode::kExpression);
      orders.insert(orders.end(), order.begin(), order.end());
      max_axes =
          std::max(max_axes, input_labels.size() - recipes.back().first_label);
    }
    (void)ArrayMultiply(uses.size(), sizeof(std::pair<std::size_t, bool>));
    (void)ArrayMultiply(input_labels.size(), sizeof(int));
    (void)ArrayMultiply(orders.size(),
                        sizeof(std::pair<std::size_t, std::size_t>));
    (void)ArrayMultiply(output_labels.size(), sizeof(int));
    msg::print<0>(file,
                  "struct {}RecipeData {{\nstatic constexpr std::size_t "
                  "kBindings={}, kMaxInputs={}, kDomains={};\n",
                  symbol, bindings.size(), max_inputs, domains.size());
    if (tiled) {
      msg::print<0>(file, "static constexpr std::size_t kMaxAxes={};\n",
                    max_axes);
    }
    msg::print<0>(file, "static constexpr bool kComplexCoefficients={};\n",
                  std::ranges::any_of(equation.Terms(), [](const auto& term) {
                    return term.Coefficient().imaginary != WickRational{};
                  }));
    const auto array = [&](std::string_view type, std::string_view name,
                           const auto& entries, auto emit) {
      if (definitions != nullptr) {
        msg::print<0>(file, "static const std::array<{},{}> {};\n", type,
                      entries.size(), name);
        msg::print<0>(definitions,
                      "const std::array<{},{}> {}RecipeData::{}{{{{\n", type,
                      entries.size(), symbol, name);
      } else {
        msg::print<0>(file, "static constexpr std::array<{},{}> {}{{{{\n", type,
                      entries.size(), name);
      }
      const auto destination = definitions != nullptr ? definitions : file;
      bool first = true;
      for (const auto& entry : entries) {
        if (!first) {
          msg::print<0>(destination, ",\n");
        }
        first = false;
        emit(destination, entry);
      }
      msg::print<0>(destination, "\n}}}};\n");
    };
    const auto number = [](std::FILE* destination, const auto& entry) {
      msg::print<0>(destination, "{}", entry);
    };
    array("std::size_t", "binding_ranks", ranks, number);
    array("std::size_t", "binding_domains", binding_domains, number);
    array("std::size_t", "output_domains", output_domains, number);
    array("WickEquationInput", "uses", uses, [](auto* to, const auto& entry) {
      msg::print<0>(to, "{{{}, {}}}", entry.first, entry.second);
    });
    array("int", "labels", input_labels, number);
    if (tiled) {
      array("int", "free_axes", free_axes, number);
    }
    array("int", "output_labels", output_labels, number);
    array("std::pair<std::size_t,std::size_t>", "orders", orders,
          [](auto* to, const auto& entry) {
            msg::print<0>(to, "{{{}, {}}}", entry.first, entry.second);
          });
    array("WickEquationStep", "terms", recipes,
          [](auto* to, const auto& entry) {
            const auto& coefficient = entry.coefficient;
            msg::print<0>(to,
                          "{{{}, {}, {}, {}, double({}.0)/double({}.0), "
                          "double({}.0)/double({}.0)}}",
                          entry.first_input, entry.inputs, entry.first_label,
                          entry.first_order, coefficient.real.Numerator(),
                          coefficient.real.Denominator(),
                          coefficient.imaginary.Numerator(),
                          coefficient.imaginary.Denominator());
          });
    msg::print<0>(file,
                  "}};\ntemplate<LapackScalar T> using {} = "
                  "WickEquationPlan<T, {}RecipeData>;\n",
                  symbol, symbol);
    ArrayRequire(std::ferror(file) == 0, ArrayErrorCode::kBackend);
    ArrayRequire(definitions == nullptr || std::ferror(definitions) == 0,
                 ArrayErrorCode::kBackend);
    return;
  }
  // Bound register-allocation work without changing term order or preflight.
  const bool split_terms = split_prepare;
  const auto begin_chunk = [&](std::size_t n) {
    if (split_terms && n % 64 == 0) {
      write("[&] [[gnu::noinline]] {\n");
    }
  };
  const auto end_chunk = [&](std::size_t n) {
    if (split_terms && (n % 64 == 63 || n + 1 == equation.Terms().size())) {
      write("}();\n");
    }
  };
  msg::print<0>(file,
                "template<LapackScalar T> class {} {{\n"
                "using Inputs = std::array<NDArray<const T>, {}>;\n",
                symbol, bindings.size());
  if (split_prepare) {
    // Keep thousands of allocator-heavy constructor calls out of one inline
    // region. Prvalue return constructs the nonmovable plan in its final slot.
    write(
        "template<std::size_t n, std::size_t axes>\n"
        "[[gnu::noinline]] static EinsumPlan<T> PrepareTerm(Allocator "
        "allocator,\n"
        "const StaticEinsumPath<T,n,axes>& path, std::span<const NDArray<const "
        "T>> inputs,\n"
        "std::size_t limit, EinsumExecutionPolicy execution,\n"
        "std::span<const std::ptrdiff_t> strides) {\n"
        "return EinsumPlan<T>(allocator, path, inputs, limit, execution, "
        "strides); }\n");
    if (tiled) {
      write(
          "template<std::size_t n, std::size_t axes>\n"
          "[[gnu::noinline]] static auto SelectTile(const "
          "std::array<NDArray<const T>, n>& inputs, "
          "const std::array<int, axes>& free_axes, "
          "std::span<const std::size_t> origin, "
          "std::span<const std::size_t> shape) {\n"
          "return WickInputTile<T,n,axes>(inputs,free_axes,origin,shape); }\n");
    }
  }
  for (std::size_t n = 0; n < equation.Terms().size(); ++n) {
    const auto& term = equation.Terms()[n];
    if (term.Coefficient().imaginary != WickRational{}) {
      write(
          "static_assert(!std::is_arithmetic_v<T>, \"complex "
          "coefficient\");\n");
    }
    std::size_t tile_axes = 0;
    if (tiled) {
      for (const auto& input : term.Inputs()) {
        tile_axes = ArraySizeAdd(tile_axes, input.indices.size());
      }
      msg::print<0>(file,
                    "static auto Select{}(const Inputs& inputs, "
                    "std::span<const std::size_t> origin, "
                    "std::span<const std::size_t> shape) {{\nreturn ",
                    n);
      if (split_prepare) {
        write("SelectTile(std::array{");
      } else {
        msg::print<0>(file, "WickInputTile<T,{},{}>(std::array{{",
                      term.Inputs().size(), tile_axes);
      }
    } else {
      msg::print<0>(file,
                    "static auto Select{}(const Inputs& inputs) {{\n"
                    "return std::array{{",
                    n);
    }
    std::size_t axes = 0;
    std::pmr::vector<WickIndex> labels(resource);
    for (std::size_t b = 0; b < term.Inputs().size(); ++b) {
      const auto& input = term.Inputs()[b];
      if (b) {
        write(", ");
      }
      msg::print<0>(file, "inputs[{}]{}", slot(input),
                    input.conjugates ? ".Conjugate()" : "");
      axes = ArraySizeAdd(axes, input.indices.size());
      for (const auto& index : input.indices) {
        if (std::ranges::find(labels, index) == labels.end()) {
          labels.push_back(index);
        }
      }
    }
    if (tiled) {
      msg::print<0>(file, "}}, std::array<int,{}>{{", tile_axes);
      std::size_t flat = 0;
      for (const auto& input : term.Inputs()) {
        for (const auto& index : input.indices) {
          const auto found = std::ranges::find(output.indices, index);
          const auto free =
              found == output.indices.end()
                  ? -1
                  : static_cast<int>(found - output.indices.begin());
          msg::print<0>(file, "{}{}", flat++ ? "," : "", free);
        }
      }
      write("}, origin, shape);\n}\n");
    } else {
      write("};\n}\n");
    }
    msg::print<0>(
        file,
        "template<class V> static auto Buffers{}(const "
        "std::array<std::span<V>, {}>& ports) {{\nreturn std::array{{",
        n, bindings.size());
    for (std::size_t i = 0; i < term.Inputs().size(); ++i) {
      msg::print<0>(file, "{}ports[{}]", i ? ", " : "", slot(term.Inputs()[i]));
    }
    write("};\n}\n");
    const auto count = term.Inputs().size();
    if (tiled) {
      msg::print<0>(file,
                    "static auto Path{}(const Inputs& inputs, [[maybe_unused]] "
                    "std::span<const std::size_t> shape) "
                    "{{\nStaticEinsumPath<T,{},{}> path;\npath.ranks = {{",
                    n, count, axes);
    } else {
      msg::print<0>(file,
                    "{}static auto Path{}(const Inputs& inputs) {{\n"
                    "StaticEinsumPath<T, {}, {}> path;\npath.ranks = {{",
                    split_prepare ? "[[gnu::noinline]] " : "", n, count, axes);
    }
    for (std::size_t operand = 0; operand < count; ++operand) {
      msg::print<0>(file, "{}{}", operand ? ", " : "",
                    term.Inputs()[operand].indices.size());
    }
    msg::print<0>(file, "}};\npath.output_rank = {};\n", output.indices.size());
    const auto label = [&](const WickIndex& index) {
      return as<std::size_t>(std::ranges::find(labels, index) - labels.begin());
    };
    const auto order = WickContractionOrder(term, output.indices, resource);
    for (std::size_t node = 0; node < order.size(); ++node) {
      msg::print<0>(file, "path.order[{}] = {{{}, {}}};\n", node,
                    order[node].first, order[node].second);
    }
    std::size_t at = 0;
    for (const auto& input : term.Inputs()) {
      const auto b = slot(input);
      msg::print<0>(file, "ArrayRequire(inputs[{}].Rank() == {});\n", b,
                    input.indices.size());
      for (std::size_t axis = 0; axis < input.indices.size(); ++axis, ++at) {
        const auto free =
            std::ranges::find(output.indices, input.indices[axis]);
        if (tiled && free != output.indices.end()) {
          msg::print<0>(
              file, "path.shapes[{}] = shape[{}];\npath.labels[{}] = {};\n", at,
              free - output.indices.begin(), at, label(input.indices[axis]));
        } else {
          msg::print<0>(file,
                        "path.shapes[{}] = inputs[{}].shape()[{}];\n"
                        "path.labels[{}] = {};\n",
                        at, b, axis, at, label(input.indices[axis]));
        }
      }
    }
    for (std::size_t axis = 0; axis < output.indices.size(); ++axis) {
      msg::print<0>(file, "path.output[{}] = {};\n", axis,
                    label(output.indices[axis]));
    }
    write("return path;\n}\n");
    if (tiled) {
      msg::print<0>(
          file,
          "{}static EinsumPlan<T> Prepare{}(Allocator allocator, const "
          "Inputs& inputs, "
          "std::span<const std::size_t> origin, std::span<const "
          "std::size_t> shape, "
          "std::size_t limit, EinsumExecutionPolicy execution, "
          "std::span<const std::ptrdiff_t> strides) {{\n"
          "const auto selected = Select{}(inputs, origin, shape);\n"
          "return {}(allocator, Path{}(inputs, shape), "
          "selected.Views(), limit, execution, strides); }}\n",
          split_prepare ? "[[gnu::noinline]] " : "", n, n,
          split_prepare ? "PrepareTerm" : "EinsumPlan<T>", n);
    }
  }
  if (tiled) {
    write(
        "template<bool alias = true, class V> static auto "
        "ValidateBindings(const Inputs& inputs, NDArray<V> output, "
        "std::span<const std::size_t> origin) {\n");
    msg::print<0>(file, "ArrayRequire(origin.size() == {});\n",
                  output.indices.size());
  } else {
    write(
        "template<bool alias = true, class V> static void "
        "ValidateBindings(const "
        "Inputs& inputs, NDArray<V> output) "
        "{\n");
  }
  msg::print<0>(file, "ArrayRequire(output.Rank() == {});\n",
                output.indices.size());
  std::pmr::vector<WickIndex> domains(resource);
  for (std::size_t b = 0; b < bindings.size(); ++b) {
    msg::print<0>(file, "ArrayRequire(inputs[{}].Rank() == {});\n", b,
                  bindings[b].indices.size());
    msg::print<0>(
        file, "if constexpr(alias) ArrayCheckOutput(output, inputs[{}]);\n", b);
    if (tiled) {
      msg::print<0>(file,
                    "(void)NDArray<const T>(inputs[{0}].Storage(), "
                    "inputs[{0}].shape(), inputs[{0}].strides(), "
                    "inputs[{0}].Origin(), inputs[{0}].IsConjugated());\n",
                    b);
    }
    for (std::size_t axis = 0; axis < bindings[b].indices.size(); ++axis) {
      const auto index = bindings[b].indices[axis];
      const auto found = std::ranges::find_if(domains, [&](const auto& prior) {
        return WickSameDomain(prior, index);
      });
      const auto d = as<std::size_t>(found - domains.begin());
      if (found == domains.end()) {
        domains.push_back(index);
        msg::print<0>(
            file, "[[maybe_unused]] const auto n{} = inputs[{}].shape()[{}];\n",
            d, b, axis);
      } else {
        msg::print<0>(file, "ArrayRequire(inputs[{}].shape()[{}] == n{});\n", b,
                      axis, d);
      }
    }
  }
  for (std::size_t axis = 0; axis < output.indices.size(); ++axis) {
    const auto found = std::ranges::find_if(domains, [&](const auto& prior) {
      return WickSameDomain(prior, output.indices[axis]);
    });
    if (tiled) {
      const auto d = as<std::size_t>(found - domains.begin());
      msg::print<0>(file,
                    "ArrayRequire(origin[{}] <= n{} && output.shape()[{}] <= "
                    "n{} - origin[{}], ArrayErrorCode::kBounds);\n",
                    axis, d, axis, d, axis);
    } else {
      msg::print<0>(file, "ArrayRequire(output.shape()[{}] == n{});\n", axis,
                    as<std::size_t>(found - domains.begin()));
    }
  }
  write("ArrayCheckOutput(output);\n");
  if (tiled) {
    msg::print<0>(file, "return std::array<std::size_t,{}>{{", domains.size());
    for (std::size_t d = 0; d < domains.size(); ++d) {
      msg::print<0>(file, "{}n{}", d ? "," : "", d);
    }
    write("};\n");
  }
  write("}\n");
  if (tiled) {
    write(
        "template<bool alias = true, class V> void ValidateTile(const Inputs& "
        "inputs, NDArray<V> output, std::span<const std::size_t> origin) const "
        "{\nArrayRequire(ValidateBindings<alias>(inputs, output, origin) == "
        "domains_, "
        "ArrayErrorCode::kShape);\nArrayRequire(std::ranges::equal(output."
        "shape(), output_shape_), ArrayErrorCode::kShape); }\n");
  }
  if (tiled) {
    write(
        "void CheckWrite(std::span<T> write) const { "
        "ArrayRequire(!ArrayRangesOverlap(write.data(), write.size_bytes(), "
        "this, sizeof(*this)), ArrayErrorCode::kAliasing); }\n"
        "static void CheckOrigin(std::span<const std::size_t> origin, "
        "std::span<T> write) { ArrayRequire(!ArrayRangesOverlap(origin.data(), "
        "origin.size_bytes(), write.data(), write.size_bytes()), "
        "ArrayErrorCode::kAliasing); }\n");
  }
  write("public:\n");
  if (tiled) {
    msg::print<0>(file,
                  "{}(Allocator allocator, const Inputs& inputs, NDArray<T> "
                  "output, std::array<std::size_t,{}> origin, std::size_t "
                  "workspace_limit = kMaxAllocation, EinsumExecutionPolicy "
                  "execution = {{}}) : domains_(ValidateBindings(inputs, "
                  "output, origin)), origin_(origin){}\n",
                  symbol, output.indices.size(), zero ? "" : ",");
  } else {
    msg::print<0>(
        file,
        "{}(Allocator allocator, const Inputs& inputs, NDArray<T> output,\n"
        "std::size_t workspace_limit = kMaxAllocation,\n"
        "EinsumExecutionPolicy execution = {{}}) {}\n",
        symbol, zero ? "" : ":");
  }
  for (std::size_t n = 0; n < equation.Terms().size(); ++n) {
    if (tiled) {
      msg::print<0>(
          file,
          "term{}_{{Prepare{}(allocator, inputs, origin, output.shape(), "
          "workspace_limit, execution, output.strides())}}{}\n",
          n, n, n + 1 < equation.Terms().size() ? "," : "");
    } else if (split_prepare) {
      msg::print<0>(
          file,
          "term{}_{{PrepareTerm(allocator, Path{}(inputs), Select{}(inputs),\n"
          "workspace_limit, execution, output.strides())}}{}\n",
          n, n, n, n + 1 < equation.Terms().size() ? "," : "");
    } else {
      msg::print<0>(file,
                    "term{}_{{allocator, Path{}(inputs), Select{}(inputs),\n"
                    "workspace_limit, execution, output.strides()}}{}\n",
                    n, n, n, n + 1 < equation.Terms().size() ? "," : "");
    }
  }
  if (tiled) {
    write(
        "{ std::copy(output.shape().begin(), output.shape().end(), "
        "output_shape_.begin());\n");
    if (zero) {
      write("(void)allocator; (void)workspace_limit; (void)execution;\n");
    }
    write("}\n");
    if (zero) {
      write("std::size_t WorkspaceElements() const { return 0; }\n");
    } else if (split_terms) {
      write("std::size_t WorkspaceElements() const { std::size_t count = 0;\n");
    } else {
      write("std::size_t WorkspaceElements() const { return std::max({");
    }
  } else if (zero) {
    write(
        "{ ValidateBindings(inputs, output);\n"
        "(void)allocator; (void)workspace_limit; (void)execution;\n"
        "std::copy(output.shape().begin(), output.shape().end(), "
        "output_shape_.begin()); }\n"
        "std::size_t WorkspaceElements() const { return 0; }\n");
  } else {
    write("{ ValidateBindings(inputs, output); }\n");
    write(
        split_terms
            ? "std::size_t WorkspaceElements() const { std::size_t count = 0;\n"
            : "std::size_t WorkspaceElements() const { return std::max({");
  }
  for (std::size_t n = 0; n < equation.Terms().size(); ++n) {
    if (split_terms) {
      begin_chunk(n);
      msg::print<0>(
          file, "count = std::max(count, term{}_.WorkspaceElements());\n", n);
      end_chunk(n);
    } else {
      msg::print<0>(file, "{}term{}_.WorkspaceElements()", n ? ", " : "", n);
    }
  }
  if (!zero) {
    write(split_terms ? "return count; }\n" : "}); }\n");
  }
  write(
      "std::size_t WorkspaceBytes() const {\n"
      "return ArrayMultiply(WorkspaceElements(), sizeof(T)); }\n"
      "void Execute(const Inputs& inputs, NDArray<T> output, std::span<T> "
      "workspace,\n"
      "T alpha = T{1}, T beta = T{}");
  if (tiled) {
    write(", std::span<const std::size_t> origin = {}");
  }
  write(") const {\n");
  write(tiled ? "if (origin.empty()) origin = origin_;\n"
                "ValidateTile(inputs, output, origin);\n"
              : "ValidateBindings(inputs, output);\n");
  write(
      "ArrayRequire(workspace.size() >= WorkspaceElements(), "
      "ArrayErrorCode::kWorkspace);\n"
      "workspace = workspace.first(WorkspaceElements());\n"
      "ArrayCheckScratch(workspace, output);\n"
      "for (const auto& input : inputs) { ArrayCheckScratch(workspace, input); "
      "}\n");
  if (tiled) {
    write(
        "CheckWrite(workspace); CheckWrite(std::span<T>(output.StorageBegin(), "
        "output.MaxStorageSpan()));\nCheckOrigin(origin, workspace);\n"
        "CheckOrigin(origin, std::span<T>(output.StorageBegin(), "
        "output.MaxStorageSpan()));\n");
  }
  if (zero) {
    write(
        "ArrayRequire(std::equal(output.shape().begin(), output.shape().end(), "
        "output_shape_.begin()), ArrayErrorCode::kShape);\n"
        "(void)alpha; CopyInto(output, output, T{}, beta);\n");
  }
  for (std::size_t n = 0; n < equation.Terms().size(); ++n) {
    begin_chunk(n);
    if (tiled) {
      msg::print<0>(file,
                    "{{ const auto selected = Select{}(inputs, origin, "
                    "output_shape_);\n(void)term{}_.ValidateExecution(selected."
                    "Views(), output, workspace, alpha); }}\n",
                    n, n);
    } else {
      msg::print<0>(file,
                    "(void)term{}_.ValidateExecution(Select{}(inputs), output, "
                    "workspace, alpha);\n",
                    n, n);
    }
    end_chunk(n);
  }
  // Terms reuse the same scratch sequentially. beta is applied only once;
  // alpha=0 is handled without evaluating coefficients or reading inputs.
  if (!zero) {
    write(
        "if (alpha == T{}) { CopyInto(output, output, T{}, beta); return; }\n");
  }
  for (std::size_t n = 0; n < equation.Terms().size(); ++n) {
    begin_chunk(n);
    const auto coefficient = equation.Terms()[n].Coefficient();
    if (tiled) {
      msg::print<0>(
          file,
          "{{ const auto selected = Select{}(inputs, origin, "
          "output_shape_);\nterm{}_.Execute(selected.Views(), output, "
          "workspace, alpha * T{{autoqc::as<ArrayReal<T>>({}.0) / "
          "autoqc::as<ArrayReal<T>>({}.0)",
          n, n, coefficient.real.Numerator(), coefficient.real.Denominator());
    } else {
      msg::print<0>(
          file,
          "term{}_.Execute(Select{}(inputs), output, workspace, alpha * T{{"
          "autoqc::as<ArrayReal<T>>({}.0) / autoqc::as<ArrayReal<T>>({}.0)",
          n, n, coefficient.real.Numerator(), coefficient.real.Denominator());
    }
    if (coefficient.imaginary != WickRational{}) {
      msg::print<0>(
          file,
          ", autoqc::as<ArrayReal<T>>({}.0) / autoqc::as<ArrayReal<T>>({}.0)",
          coefficient.imaginary.Numerator(),
          coefficient.imaginary.Denominator());
    }
    msg::print<0>(file, "}}, {});\n", n ? "T{1}" : "beta");
    if (tiled) {
      write("}\n");
    }
    end_chunk(n);
  }
  write("}\n");
  enum class Derivative : std::uint8_t { kJvp, kVjp, kVjpJvp };
  for (const auto derivative :
       {Derivative::kJvp, Derivative::kVjp, Derivative::kVjpJvp}) {
    const bool reverse = derivative != Derivative::kJvp;
    const bool directional = derivative == Derivative::kVjpJvp;
    const auto mode = directional ? "VjpJvp" : reverse ? "Vjp" : "Jvp";
    msg::print<0>(file,
                  "std::size_t {}WorkspaceElements(const Inputs& inputs) const "
                  "{{\nstd::size_t count = 0;\n",
                  mode);
    if (zero) {
      write("(void)inputs;\n");
    }
    for (std::size_t n = 0; n < equation.Terms().size(); ++n) {
      begin_chunk(n);
      if (tiled) {
        msg::print<0>(
            file,
            "{{ const auto selected = Select{}(inputs, origin_, "
            "output_shape_);\ncount = std::max(count, "
            "Einsum{}WorkspaceElements<T>(term{}_, selected.Views())); }}\n",
            n, mode, n);
      } else {
        msg::print<0>(
            file,
            "count = std::max(count, Einsum{}WorkspaceElements<T>(term{}_, "
            "Select{}(inputs)));\n",
            mode, n, n);
      }
      end_chunk(n);
    }
    if (!reverse && !zero) {
      write(
          "count = ArraySizeAdd(count, ArrayProduct(term0_.OutputShape()));\n");
    }
    write("(void)ArrayMultiply(count, sizeof(T));\nreturn count;\n}\n");
    msg::print<0>(file, "void {}Into(const Inputs& inputs, ", mode);
    if (directional) {
      msg::print<0>(file,
                    "const std::array<std::span<const T>, {}>& directions, ",
                    bindings.size());
    }
    if (reverse) {
      write("std::span<const T> seed, ");
      if (directional) {
        write("std::span<const T> seed_direction, ");
      }
      msg::print<0>(file, "const std::array<std::span<T>, {}>& ports, ",
                    bindings.size());
    } else {
      msg::print<0>(file,
                    "const std::array<std::span<const T>, {}>& ports, "
                    "std::span<T> tangent, ",
                    bindings.size());
    }
    write("std::span<T> workspace, DerivativeGemm<T> gemm = &BlasGemm<T>");
    if (tiled) {
      write(", std::span<const std::size_t> origin = {}");
    }
    write(") const {\n");
    if (tiled) {
      write("if (origin.empty()) origin = origin_;\n");
    }
    msg::print<0>(file, "const auto count = {}WorkspaceElements(inputs);\n",
                  mode);
    write(
        "ArrayRequire(workspace.size() >= count, "
        "ArrayErrorCode::kWorkspace);\nArrayRequire(gemm != nullptr, "
        "ArrayErrorCode::kBackend);\n");
    {
      const auto shape =
          zero || tiled ? "output_shape_" : "term0_.OutputShape()";
      msg::print<0>(file,
                    "ArrayRequire({}.size() == ArrayProduct({}), "
                    "ArrayErrorCode::kShape);\n",
                    reverse ? "seed" : "tangent", shape);
    }
    write(
        "for (std::size_t i = 0; i < inputs.size(); ++i) "
        "ArrayRequire(ports[i].size() == inputs[i].Storage().size(), "
        "ArrayErrorCode::kShape);\n");
    if (directional) {
      write(
          "for (std::size_t i=0; i<inputs.size(); ++i) "
          "ArrayRequire(directions[i].size()==inputs[i].Storage().size(), "
          "ArrayErrorCode::kShape);\n"
          "ArrayRequire(seed_direction.size()==seed.size(), "
          "ArrayErrorCode::kShape);\n");
    }
    msg::print<0>(file, "std::array<std::ptrdiff_t, {}> derivative_strides;\n",
                  output.indices.size());
    const auto output_shape =
        zero || tiled ? "output_shape_" : "term0_.OutputShape()";
    write("ContiguousStrides(");
    write(output_shape);
    write(", derivative_strides);\n");
    if (reverse) {
      write(tiled ? "ValidateTile<false>(inputs, NDArray<const T>(seed, "
                  : "ValidateBindings<false>(inputs, NDArray<const T>(seed, ");
      write(output_shape);
      write(tiled ? ", derivative_strides), origin);\n"
                  : ", derivative_strides));\n");
      msg::print<0>(file, "std::array<std::span<T>, {}> writes;\n",
                    bindings.size() + 1);
      write(
          "std::copy(ports.begin(), ports.end(), writes.begin()); "
          "writes.back() = workspace;\n");
      if (directional) {
        write(
            "CheckEinsumDerivativeBuffers<T>(inputs, directions, writes, "
            "std::as_bytes(std::span(&ports,1)));\n"
            "CheckEinsumDerivativeBuffers<T>(inputs, "
            "std::array{seed,seed_direction}, writes, "
            "std::as_bytes(std::span(&directions,1)));\n");
      } else {
        write(
            "CheckEinsumDerivativeBuffers<T>(inputs, std::array{seed}, writes, "
            "std::as_bytes(std::span(&ports,1)));\n");
      }
    } else {
      write(tiled ? "ValidateTile(inputs, NDArray<T>(tangent, "
                  : "ValidateBindings(inputs, NDArray<T>(tangent, ");
      write(output_shape);
      write(tiled ? ", derivative_strides), origin);\n"
                  : ", derivative_strides));\n");
      write(
          "CheckEinsumDerivativeBuffers<T>(inputs, "
          "ports, std::array{tangent, workspace}, "
          "std::as_bytes(std::span(&ports, 1)));\n");
    }
    if (tiled) {
      write("CheckWrite(workspace); CheckOrigin(origin, workspace);\n");
      write(reverse ? "for (const auto port : ports) { CheckWrite(port); "
                      "CheckOrigin(origin, port); }\n"
                    : "CheckWrite(tangent); CheckOrigin(origin, tangent);\n");
    }
    // Validate every actual term, including packed/private numerical capacity,
    // before touching the shared derivative output or any input cotangent.
    for (std::size_t n = 0; n < equation.Terms().size(); ++n) {
      begin_chunk(n);
      if (tiled) {
        msg::print<0>(file,
                      "{{ const auto selected = Select{}(inputs, origin, "
                      "output_shape_);\nEinsumDerivative<T,0,0>{{term{}_, "
                      "selected.Views()}}.CheckBuffers(",
                      n, n);
      } else {
        msg::print<0>(file,
                      "EinsumDerivative<T,0,0>{{term{}_, "
                      "Select{}(inputs)}}.CheckBuffers(",
                      n, n);
      }
      if (reverse) {
        write(directional ? "directions, writes" : "std::array{seed}, writes");
      } else {
        write("ports, std::array{tangent, workspace}");
      }
      write(", std::as_bytes(std::span(&ports, 1)));\n");
      if (directional) {
        if (tiled) {
          msg::print<0>(
              file,
              "EinsumDerivative<T,0,0>{{term{}_, "
              "selected.Views()}}.CheckBuffers(std::array{{seed,seed_direction}"
              "}, writes, std::as_bytes(std::span(&directions,1)));\n",
              n);
        } else {
          msg::print<0>(file,
                        "EinsumDerivative<T,0,0>{{term{}_, "
                        "Select{}(inputs)}}.CheckBuffers("
                        "std::array{{seed,seed_direction}}, writes, "
                        "std::as_bytes(std::span(&directions,1)));\n",
                        n, n);
        }
      }
      if (tiled) {
        write("}\n");
      }
      end_chunk(n);
    }
    if (!reverse) {
      write("std::fill(tangent.begin(), tangent.end(), T{});\n");
    }
    write("if (!count) return;\n");
    if (!reverse && !zero) {
      write(
          "const auto panel = workspace.first(tangent.size());\nconst auto "
          "inner = workspace.subspan(tangent.size(), count - "
          "tangent.size());\n");
    }
    for (std::size_t n = 0; n < equation.Terms().size(); ++n) {
      begin_chunk(n);
      const auto coefficient = equation.Terms()[n].Coefficient();
      if (tiled) {
        msg::print<0>(
            file,
            "{{ const auto selected = Select{}(inputs, origin, "
            "output_shape_);\nEinsum{}Into<T>(term{}_, selected.Views(), ",
            n, mode, n);
      } else {
        msg::print<0>(file, "Einsum{}Into<T>(term{}_, Select{}(inputs), ", mode,
                      n, n);
      }
      if (directional) {
        msg::print<0>(file,
                      "Buffers{}(directions), seed, seed_direction, "
                      "Buffers{}(ports), workspace, ",
                      n, n);
      } else if (reverse) {
        msg::print<0>(file, "seed, Buffers{}(ports), workspace, ", n);
      } else {
        msg::print<0>(file, "Buffers{}(ports), panel, inner, ", n);
      }
      msg::print<0>(
          file,
          "T{{autoqc::as<ArrayReal<T>>({}.0)/autoqc::as<ArrayReal<T>>({}.0)",
          coefficient.real.Numerator(), coefficient.real.Denominator());
      if (coefficient.imaginary != WickRational{}) {
        msg::print<0>(
            file,
            ", autoqc::as<ArrayReal<T>>({}.0)/autoqc::as<ArrayReal<T>>({}.0)",
            coefficient.imaginary.Numerator(),
            coefficient.imaginary.Denominator());
      }
      write("}, gemm);\n");
      if (tiled) {
        write("}\n");
      }
      if (!reverse) {
        write(
            "for (std::size_t i = 0; i < tangent.size(); ++i) tangent[i] += "
            "panel[i];\n");
      }
      end_chunk(n);
    }
    write("}\n");
  }
  write("private:\n");
  if (tiled) {
    msg::print<0>(file,
                  "std::array<std::size_t,{}> "
                  "domains_;\nstd::array<std::size_t,{}> origin_;\n",
                  domains.size(), output.indices.size());
  }
  if (zero || tiled) {
    msg::print<0>(file, "std::array<std::size_t, {}> output_shape_{};\n",
                  output.indices.size(), tiled ? "{}" : "");
  }
  for (std::size_t n = 0; n < equation.Terms().size(); ++n) {
    msg::print<0>(file, "EinsumPlan<T> term{}_;\n", n);
  }
  write("};\n");
}

// Retain the narrower host API for callers requiring a binary-only contract.
inline void EmitBinaryContractionEquation(
    std::FILE* file, const TensorEquation& equation, std::string_view symbol,
    std::span<const WickTensorUse> bindings,
    std::pmr::memory_resource* resource) {
  for (const auto& term : equation.Terms()) {
    ArrayRequire(term.Inputs().size() == 2, ArrayErrorCode::kExpression);
  }
  EmitContractionEquation(file, equation, symbol, bindings, resource);
}

inline void EmitContractionProgram(std::FILE* file,
                                   const WickContractionProgram& program,
                                   std::string_view symbol,
                                   std::span<const WickTensorUse> bindings,
                                   std::pmr::memory_resource* resource) {
  ArrayRequire(
      file != nullptr && resource != nullptr && !program.Outputs().empty(),
      ArrayErrorCode::kWorkspace);
  const auto letter = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  ArrayRequire(
      !symbol.empty() && symbol.size() <= 120 && letter(symbol.front()) &&
          std::ranges::all_of(symbol,
                              [&](char c) {
                                return letter(c) || (c >= '0' && c <= '9') ||
                                       c == '_';
                              }),
      ArrayErrorCode::kExpression);
  std::pmr::vector<WickTensorUse> leaves(resource), slots(resource);
  const auto is_node = [&](std::uint64_t id) {
    return std::ranges::any_of(program.Nodes(), [&](const auto& n) {
      return n.Output().tensor == id;
    });
  };
  for (const auto& node : program.Nodes()) {
    for (const auto& term : node.Terms()) {
      for (const auto& input : term.Inputs()) {
        if (!is_node(input.tensor) &&
            std::ranges::none_of(leaves, [&](const auto& x) {
              return x.tensor == input.tensor;
            })) {
          leaves.push_back(input);
        }
      }
    }
  }
  slots.assign(leaves.begin(), leaves.end());
  slots.push_back({0, {}});
  std::size_t steps = 0, rank = 0, axes = 0;
  for (const auto& node : program.Nodes()) {
    slots.push_back(node.Output());
    for (const auto& term : node.Terms()) {
      ArrayRequire(!term.Inputs().empty() && term.Inputs().size() <= 2,
                   ArrayErrorCode::kExpression);
      std::size_t count = 0;
      for (const auto& use : term.Inputs()) {
        count = ArraySizeAdd(count, use.indices.size());
      }
      axes = std::max(axes, count);
      steps = ArraySizeAdd(steps, 1);
    }
  }
  for (const auto& slot : slots) {
    rank = std::max(rank, slot.indices.size());
  }
  const auto slot_of = [&](std::uint64_t id) {
    const auto found = std::ranges::find_if(
        slots, [&](const auto& x) { return x.tensor == id; });
    ArrayRequire(found != slots.end(), ArrayErrorCode::kExpression);
    return as<std::size_t>(found - slots.begin());
  };
  const auto witness = [&](const WickIndex& x) {
    for (std::size_t leaf = 0; leaf < leaves.size(); ++leaf) {
      for (std::size_t axis = 0; axis < leaves[leaf].indices.size(); ++axis) {
        if (WickSameDomain(x, leaves[leaf].indices[axis])) {
          return std::pair{leaf, axis};
        }
      }
    }
    throw ArrayError(ArrayErrorCode::kExpression);
  };
  // Schedule private producers at their first actual root contribution.
  std::pmr::vector<std::pair<std::size_t, std::size_t>> schedule(resource);
  std::pmr::vector<unsigned char> emitted(program.Nodes().size(), 0, resource);
  const auto ensure = [&](auto&& self, std::uint64_t tensor) -> void {
    const auto slot = slot_of(tensor);
    if (slot < leaves.size()) {
      return;
    }
    const auto node = slot - leaves.size() - 1;
    ArrayRequire(node < program.Nodes().size(), ArrayErrorCode::kExpression);
    if (emitted[node]) {
      return;
    }
    ArrayRequire(
        std::ranges::find(program.Outputs(), node) == program.Outputs().end(),
        ArrayErrorCode::kExpression);
    const auto terms = program.Nodes()[node].Terms();
    for (std::size_t term = 0; term < terms.size(); ++term) {
      for (const auto& input : terms[term].Inputs()) {
        self(self, input.tensor);
      }
      schedule.emplace_back(node, term);
    }
    emitted[node] = 1;
  };
  for (const auto root : program.Outputs()) {
    const auto& equation = program.Nodes()[root];
    for (std::size_t term = 0; term < equation.Terms().size(); ++term) {
      for (const auto& input : equation.Terms()[term].Inputs()) {
        ensure(ensure, input.tensor);
      }
      schedule.emplace_back(root, term);
    }
    emitted[root] = 1;
  }
  steps = schedule.size();
  const auto end = ArraySizeAdd(ArrayMultiply(steps, 2), 1);
  std::pmr::vector<std::size_t> first(slots.size(), steps, resource),
      last(slots.size(), 0, resource);
  std::pmr::vector<unsigned char> retained(slots.size(), 0, resource);
  for (std::size_t slot = 0; slot <= leaves.size(); ++slot) {
    first[slot] = 0;
    last[slot] = end;
    retained[slot] = 1;
  }
  // Empty producers are zeroed before the first scheduled contraction.
  for (auto node = 0UZ; node < program.Nodes().size(); ++node) {
    if (program.Nodes()[node].Terms().empty()) {
      first[leaves.size() + 1 + node] = 0;
    }
  }
  for (std::size_t step = 0; step < schedule.size(); ++step) {
    const auto [node, term_id] = schedule[step];
    const auto& term = program.Nodes()[node].Terms()[term_id];
    const auto out = leaves.size() + 1 + node;
    first[out] = std::min(first[out], step);
    last[out] = std::max(last[out], step + 1);
    for (const auto& input : term.Inputs()) {
      const auto in = slot_of(input.tensor);
      const auto source = slots[in].indices;
      ArrayRequire(
          source.size() == input.indices.size() &&
              std::ranges::equal(source, input.indices, WickSameDomain),
          ArrayErrorCode::kExpression);
      last[in] = std::max(last[in], step + 1);
    }
  }
  for (const auto root : program.Outputs()) {
    retained[leaves.size() + 1 + root] = 1;
  }
  for (std::size_t slot = 0; slot < slots.size(); ++slot) {
    if (retained[slot]) {
      last[slot] = end;
    }
    // Unreachable slots remain explicitly reserved, with no ready value.
    if (!last[slot]) {
      first[slot] = 0;
      last[slot] = end;
    }
  }
  // All domain witnesses are preflighted before publishing source.
  for (const auto& slot : slots) {
    for (const auto& index : slot.indices) {
      (void)witness(index);
    }
  }
  msg::print<0>(file,
                "struct {} {{\nstatic constexpr std::size_t kLeaves={}, "
                "kSlots={}, kRank={}, kAxes={};\n",
                symbol, leaves.size(), slots.size(), rank, axes);
  msg::print<0>(
      file, "static constexpr std::array<std::size_t,kLeaves> bindings{{{{");
  for (std::size_t leaf = 0; leaf < leaves.size(); ++leaf) {
    const auto found = std::ranges::find_if(bindings, [&](const auto& b) {
      return b.tensor == leaves[leaf].tensor;
    });
    ArrayRequire(found != bindings.end() &&
                     found->indices.size() == leaves[leaf].indices.size(),
                 ArrayErrorCode::kExpression);
    for (std::size_t axis = 0; axis < found->indices.size(); ++axis) {
      ArrayRequire(
          WickSameDomain(found->indices[axis], leaves[leaf].indices[axis]),
          ArrayErrorCode::kExpression);
    }
    msg::print<0>(file, "{}{}", leaf ? "," : "", found - bindings.begin());
  }
  msg::print<0>(file, "}}}};\n");
  msg::print<0>(
      file,
      "static constexpr std::array<std::pair<std::size_t,std::size_t>,kSlots> "
      "lifetimes{{{{");
  for (std::size_t slot = 0; slot < slots.size(); ++slot) {
    msg::print<0>(file, "{}{{{}, {}}}", slot ? "," : "", first[slot],
                  last[slot]);
  }
  msg::print<0>(file,
                "}}}};\nstatic constexpr std::array<bool,kSlots> retained{{{{");
  for (std::size_t slot = 0; slot < slots.size(); ++slot) {
    msg::print<0>(file, "{}{}", slot ? "," : "", retained[slot] != 0);
  }
  msg::print<0>(file, "}}}};\n");
  msg::print<0>(file,
                "static constexpr std::array<WickContractionSlot<kRank>, "
                "kSlots> slots{{{{\n");
  for (const auto& slot : slots) {
    msg::print<0>(file, "WickContractionSlot<kRank>{{{}, {{{{",
                  slot.indices.size());
    for (std::size_t axis = 0; axis < slot.indices.size(); ++axis) {
      const auto [leaf, at] = witness(slot.indices[axis]);
      msg::print<0>(file, "{}{{{}, {}}}", axis ? "," : "", leaf, at);
    }
    msg::print<0>(file, "}}}}}},\n");
  }
  msg::print<0>(
      file, "}}}};\nstatic constexpr std::array<std::size_t,{}> outputs{{{{",
      program.Outputs().size());
  for (std::size_t i = 0; i < program.Outputs().size(); ++i) {
    msg::print<0>(file, "{}{}", i ? "," : "",
                  leaves.size() + 1 + program.Outputs()[i]);
  }
  msg::print<0>(file,
                "}}}};\nstatic constexpr auto zero_outputs = "
                "std::array<std::size_t,{}>{{{{",
                std::ranges::count_if(program.Nodes(), [](const auto& node) {
                  return node.Terms().empty();
                }));
  bool comma = false;
  for (std::size_t node = 0; node < program.Nodes().size(); ++node) {
    if (program.Nodes()[node].Terms().empty()) {
      msg::print<0>(file, "{}{}", comma ? "," : "", leaves.size() + 1 + node);
      comma = true;
    }
  }
  msg::print<0>(
      file,
      "}}}};\nstatic constexpr std::array<WickContractionStep<kAxes>,{}> "
      "steps{{{{\n",
      steps);
  for (const auto [node, term_id] : schedule) {
    const auto& equation = program.Nodes()[node];
    const auto& term = equation.Terms()[term_id];
    const auto a = term.Inputs()[0];
    const auto b =
        term.Inputs().size() == 2 ? term.Inputs()[1] : WickTensorUse{0, {}};
    std::pmr::vector<WickIndex> labels(resource);
    for (const auto use : {a, b}) {
      for (const auto& x : use.indices) {
        if (std::ranges::find(labels, x) == labels.end()) {
          labels.push_back(x);
        }
      }
    }
    const auto label = [&](const WickIndex& x) {
      const auto at = std::ranges::find(labels, x);
      ArrayRequire(at != labels.end(), ArrayErrorCode::kExpression);
      return at - labels.begin();
    };
    msg::print<0>(file,
                  "WickContractionStep<kAxes>{{{{{},{}}}, {{{},{}}}, "
                  "{{{},{}}}, {}, {}, {{",
                  slot_of(a.tensor),
                  term.Inputs().size() == 2 ? slot_of(b.tensor) : leaves.size(),
                  a.indices.size(), b.indices.size(), a.conjugates,
                  b.conjugates, leaves.size() + 1 + node,
                  equation.Output().indices.size());
    std::size_t at = 0;
    for (const auto use : {a, b}) {
      for (const auto& x : use.indices) {
        msg::print<0>(file, "{}{}", at++ ? "," : "", label(x));
      }
    }
    msg::print<0>(file, "}}, {{");
    at = 0;
    for (const auto& x : equation.Output().indices) {
      msg::print<0>(file, "{}{}", at++ ? "," : "", label(x));
    }
    const auto c = term.Coefficient();
    msg::print<0>(
        file,
        "}}, double({}.0)/double({}.0), double({}.0)/double({}.0), {}}},\n",
        c.real.Numerator(), c.real.Denominator(), c.imaginary.Numerator(),
        c.imaginary.Denominator(), term_id == 0);
  }
  msg::print<0>(file, "}}}};\n}};\n");
  ArrayRequire(std::ferror(file) == 0, ArrayErrorCode::kBackend);
}

}  // namespace autoqc
#endif  // AUTOQC_WICK_CODEGEN_HPP
