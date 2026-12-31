#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "cc/equations.hpp"
#include "ic/equations.hpp"
#include "ic/spaces.hpp"
#include "mp/equations.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"
#include "utils/resources.hpp"
#include "wick/codegen.hpp"
#include "wick/graph.hpp"
#include "wick/multireference.hpp"
#include "wick/optimize.hpp"
#include "wick/orbital_equations.hpp"
#include "wick/scalar.hpp"
#include "wick/wick.hpp"

namespace autoqc {

// Within each Coulomb pair the two legs use the same real MO coefficients.
// Pair exchange also preserves the frame in the same-spin blocks.
enum class CCIntegralSymmetry : std::uint8_t {
  kSpatialCoulomb,
  kUnrestrictedCoulomb,
  kAntisymmetrizedCoulomb,
};

template <CCIntegralSymmetry symmetry = CCIntegralSymmetry::kSpatialCoulomb>
static TensorEquation CanonicalRealCoulombIntegrals(
    const TensorEquation& equation, std::pmr::memory_resource* resource,
    bool omit_virtual = false) {
  constexpr auto integral = std::to_underlying(CCTensor::kInteraction);
  constexpr bool spin_resolved =
      symmetry == CCIntegralSymmetry::kUnrestrictedCoulomb;
  constexpr bool antisymmetrized =
      symmetry == CCIntegralSymmetry::kAntisymmetrizedCoulomb;
  constexpr std::array<std::array<std::size_t, 4>, 8> s8{{{0, 1, 2, 3},
                                                          {1, 0, 2, 3},
                                                          {0, 1, 3, 2},
                                                          {1, 0, 3, 2},
                                                          {2, 3, 0, 1},
                                                          {3, 2, 0, 1},
                                                          {2, 3, 1, 0},
                                                          {3, 2, 1, 0}}};
  return TensorEquation::Generate(equation.Output(), resource, [&](auto emit) {
    for (const auto& term : equation.Terms()) {
      if (omit_virtual && std::ranges::any_of(term.Inputs(), [&](auto use) {
            return use.tensor == integral + 15;
          })) {
        continue;
      }
      WickTerm source(resource);
      source.coefficient = term.Coefficient();
      source.summed_indices.assign(term.ReductionIndices().begin(),
                                   term.ReductionIndices().end());
      ArrayRequire(
          term.DimensionFactors().empty() && term.OutputConstraints().empty(),
          ArrayErrorCode::kExpression);
      std::pmr::vector<std::array<WickIndex, 4>> axes(resource);
      axes.reserve(term.Inputs().size());
      for (auto use : term.Inputs()) {
        if (use.tensor >= integral &&
            use.tensor < integral + (spin_resolved ? 80 : 16) &&
            (use.tensor - integral) % 32 < 16) {
          ArrayRequire(
              use.indices.size() == 4 && (antisymmetrized || !use.conjugates),
              ArrayErrorCode::kExpression);
          const auto spin_block = (use.tensor - integral) / 32;
          if constexpr (spin_resolved) {
            ArrayRequire(use.indices[0].spin == use.indices[1].spin &&
                             use.indices[2].spin == use.indices[3].spin &&
                             ((use.indices[0].spin != use.indices[2].spin) ==
                              (spin_block == 1)),
                         ArrayErrorCode::kExpression);
          }
          const auto key = [&](const auto& perm) {
            std::array<std::uint64_t, 5> result{};
            for (std::size_t i = 0; i < 4; ++i) {
              const auto x = use.indices[perm[i]];
              if (x.occupation == WickOccupation::kVirtual) {
                result[0] |= 1UZ << i;
              }
              result[i + 1] = x.label;
            }
            return result;
          };
          const auto legal = std::span(s8).first(spin_block == 1 ? 4 : 8);
          const auto chosen = std::ranges::min_element(legal, {}, key);
          auto& current = axes.emplace_back();
          for (std::size_t i = 0; i < 4; ++i) {
            current[i] = use.indices[(*chosen)[i]];
          }
          if constexpr (antisymmetrized) {
            const auto exchange = (chosen - legal.begin()) % 4;
            if (exchange == 1 || exchange == 2) {
              source.coefficient = -source.coefficient;
            }
          }
          use.tensor = integral + 32 * spin_block + key(*chosen)[0];
          use.indices = current;
        }
        source.tensors.push_back(use);
      }
      emit(source);
    }
  });
}

static bool SameWickProvider(const char* target, const char* pending) {
  using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
  File old_file(std::fopen(target, "rb"), std::fclose);
  File new_file(std::fopen(pending, "rb"), std::fclose);
  if (!old_file || !new_file) {
    return false;
  }
  std::array<char, 8192> old_bytes{}, new_bytes{};
  while (!std::feof(old_file.get()) && !std::feof(new_file.get())) {
    const auto old_size =
        std::fread(old_bytes.data(), 1, old_bytes.size(), old_file.get());
    const auto new_size =
        std::fread(new_bytes.data(), 1, new_bytes.size(), new_file.get());
    if (old_size != new_size || std::ferror(old_file.get()) ||
        std::ferror(new_file.get()) ||
        std::memcmp(old_bytes.data(), new_bytes.data(), old_size) != 0) {
      return false;
    }
  }
  return std::feof(old_file.get()) && std::feof(new_file.get());
}

template <class Emit>
static void WriteWickProvider(const char* filename,
                              std::pmr::memory_resource* resource, Emit emit,
                              const char* data_filename = nullptr) {
  const std::array targets{filename, data_filename};
  const auto count = data_filename != nullptr ? 2UZ : 1UZ;
  std::array<std::pmr::string, 2> pending{
      std::pmr::string(filename, resource),
      std::pmr::string(data_filename != nullptr ? data_filename : "",
                       resource)};
  std::array<bool, 2> created{};
  using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
  std::array<File, 2> files{File(nullptr, std::fclose),
                            File(nullptr, std::fclose)};
  try {
    for (auto i = 0UZ; i < count; ++i) {
      pending[i] += ".pending";
      files[i].reset(std::fopen(pending[i].c_str(), "wbx"));
      ArrayRequire(files[i] != nullptr, ArrayErrorCode::kBackend);
      created[i] = true;
    }
    emit(files[0].get(), files[1].get());
    for (auto i = 0UZ; i < count; ++i) {
      ArrayRequire(std::fflush(files[i].get()) == 0, ArrayErrorCode::kBackend);
      ArrayRequire(std::fclose(files[i].release()) == 0,
                   ArrayErrorCode::kBackend);
    }
    // Publish the header last; consumers must wait for successful completion.
    // Two renames are not a transaction if publication itself fails.
    for (auto i = count; i-- > 0;) {
      const auto published = SameWickProvider(targets[i], pending[i].c_str())
                                 ? std::remove(pending[i].c_str())
                                 : std::rename(pending[i].c_str(), targets[i]);
      ArrayRequire(published == 0, ArrayErrorCode::kBackend);
      created[i] = false;
    }
  } catch (...) {
    for (auto i = 0UZ; i < count; ++i) {
      files[i].reset();
      if (created[i]) {
        std::remove(pending[i].c_str());
      }
    }
    throw;
  }
}

static std::pmr::string WickDataPath(const char* filename, bool split,
                                     std::pmr::memory_resource* resource) {
  const std::string_view path(filename);
  const auto basename = path.substr(path.find_last_of('/') + 1);
  ArrayRequire(
      !split || (!basename.empty() && basename != "." && basename != ".." &&
                 basename.find_first_of("\"\\\r\n") == std::string_view::npos),
      ArrayErrorCode::kExpression);
  std::pmr::string result(resource);
  if (split) {
    result = path;
    result += ".cpp";
  }
  return result;
}

// The MP series and canonical spin-orbital CC share the same normal-ordered
// interaction. Decode its four occupation bits into OO, VO, OV, VV factors
// before the contraction tree is chosen, independently of excitation rank.
static void EmitCanonicalEquation(std::FILE* file,
                                  const TensorEquation& equation,
                                  std::string_view symbol,
                                  std::span<const WickTensorUse> bindings,
                                  std::pmr::memory_resource* resource,
                                  WickContractionOutput mode,
                                  std::FILE* definitions, bool factors) {
  if (!factors) {
    EmitContractionEquation(file, equation, symbol, bindings, resource, mode,
                            definitions);
    return;
  }
  constexpr auto integral = std::to_underlying(CCTensor::kInteraction);
  constexpr auto base = integral + 16;
  const WickIndex aux{0, 3, WickOccupation::kVirtual};
  std::array<WickCoulombRule, 16> rules{};
  std::array<std::array<WickIndex, 3>, 4> axes{};
  ArrayRequire(bindings.size() >= 20, ArrayErrorCode::kExpression);
  std::pmr::vector<WickTensorUse> ports(bindings.begin(), bindings.begin() + 4,
                                        resource);
  for (std::size_t i = 0; i < axes.size(); ++i) {
    axes[i] = {aux, CCOrbitalIndex(1, !(i & 1)), CCOrbitalIndex(2, !(i & 2))};
    ports.push_back({base + i, axes[i]});
  }
  ports.insert(ports.end(), bindings.begin() + 20, bindings.end());
  for (std::size_t mask = 0; mask < rules.size(); ++mask) {
    ArrayRequire(bindings[4 + mask].tensor == integral + mask,
                 ArrayErrorCode::kExpression);
    const auto pair = [&](int i, int j) {
      return base + ((mask >> i) & 1) + 2 * ((mask >> j) & 1);
    };
    rules[mask] = {integral + mask,
                   {pair(0, 2), pair(1, 3)},
                   std::array{pair(0, 3), pair(1, 2)}};
  }
  EmitContractionEquation(file,
                          WickFactorizeCoulomb(equation, rules, aux, resource),
                          symbol, ports, resource, mode, definitions);
}

static void EmitCCProvider(
    std::string_view ranks_text, std::string_view prefix, const char* filename,
    std::pmr::memory_resource* resource,
    WickContractionOutput mode = WickContractionOutput::kFull,
    bool split = false, bool factors = false) {
  const bool compact = mode == WickContractionOutput::kCompactTile;
  const bool tiled = compact || mode == WickContractionOutput::kTile;
  ArrayRequire(mode == WickContractionOutput::kFull || tiled,
               ArrayErrorCode::kExpression);
  ArrayRequire(!split || compact, ArrayErrorCode::kExpression);
  const auto data_filename = WickDataPath(filename, split, resource);
  const auto letter = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  ArrayRequire(
      !prefix.empty() && prefix.size() <= 80 && letter(prefix.front()) &&
          std::ranges::all_of(prefix,
                              [&](char c) {
                                return letter(c) || (c >= '0' && c <= '9') ||
                                       c == '_';
                              }),
      ArrayErrorCode::kExpression);
  std::pmr::vector<std::size_t> ranks(resource);
  while (!ranks_text.empty()) {
    const auto comma = ranks_text.find(',');
    const auto token = ranks_text.substr(0, comma);
    std::size_t rank = 0;
    const auto [end, error] =
        std::from_chars(token.data(), token.data() + token.size(), rank);
    ArrayRequire(error == std::errc{} && end == token.data() + token.size(),
                 ArrayErrorCode::kExpression);
    (void)CCClusterTensor(rank);
    ranks.push_back(rank);
    if (comma == std::string_view::npos) {
      break;
    }
    ranks_text.remove_prefix(comma + 1);
    ArrayRequire(!ranks_text.empty(), ArrayErrorCode::kExpression);
  }
  ArrayRequire(!ranks.empty(), ArrayErrorCode::kExpression);
  std::ranges::sort(ranks);
  ArrayRequire(std::adjacent_find(ranks.begin(), ranks.end()) == ranks.end(),
               ArrayErrorCode::kExpression);
  std::pmr::vector<std::pmr::vector<WickIndex>> axes(resource);
  std::pmr::vector<WickTensorUse> bindings(resource);
  axes.reserve(ArraySizeAdd(20, ranks.size()));
  bindings.reserve(axes.capacity());
  for (const auto body : {1UZ, 2UZ}) {
    const auto arity = 2 * body;
    for (std::size_t block = 0; block < (1UZ << arity); ++block) {
      auto& entry = axes.emplace_back();
      for (std::size_t axis = 0; axis < arity; ++axis) {
        entry.push_back(CCOrbitalIndex(axis, (block & (1UZ << axis)) == 0));
      }
      bindings.push_back(
          {std::to_underlying(body == 1 ? CCTensor::kFock
                                        : CCTensor::kInteraction) +
               block,
           entry});
    }
  }
  for (const auto rank : ranks) {
    auto& entry = axes.emplace_back();
    const auto arity = ArrayMultiply(2, rank);
    entry.reserve(arity);
    for (std::size_t axis = 0; axis < arity; ++axis) {
      entry.push_back(CCOrbitalIndex(axis, axis < rank));
    }
    bindings.push_back({CCClusterTensor(rank), entry});
  }
  WriteWickProvider(
      filename, resource,
      [&](std::FILE* file, std::FILE* definitions) {
        const auto write = [&](std::string_view text) {
          ArrayRequire(msg::write(file, text) == text.size(),
                       ArrayErrorCode::kBackend);
        };
        msg::print<0>(file,
                      "// Generated full-index pure-excitation CC E/R.\n"
                      "// H_N is normal ordered; T_r carries 1/(r!)^2.\n"
                      "#ifndef AUTOQC_GENERATED_{}{}_HPP\n"
                      "#define AUTOQC_GENERATED_{}{}_HPP\n",
                      prefix,
                      compact ? "_COMPACT_TILE"
                      : tiled ? "_TILE"
                              : "",
                      prefix,
                      compact ? "_COMPACT_TILE"
                      : tiled ? "_TILE"
                              : "");
        if (tiled && !compact) {
          write("#include \"wick/contraction.hpp\"\n");
        } else {
          write("#include \"wick/program.hpp\"\n");
        }
        write(
            "#include <algorithm>\n#include <array>\n#include <cstddef>\n"
            "#include <span>\n#include <type_traits>\n#include "
            "<tuple>\n#include "
            "<optional>\n"
            "#include \"utils/cast.hpp\"\n#include "
            "\"utils/einsum_response.hpp\"\nnamespace autoqc {\n");
        if (definitions != nullptr) {
          const std::string_view path(filename);
          const auto basename = path.substr(path.find_last_of('/') + 1);
          msg::print<0>(definitions, "#include \"{}\"\nnamespace autoqc {{\n",
                        basename);
        }
        std::pmr::vector<TensorEquation> equations(resource);
        std::pmr::vector<std::pmr::string> recipes(resource);
        const auto emit = [&](std::size_t projection) {
          std::optional equation{
              MakeCanonicalCCEquation(ranks, projection, resource)};
          const auto source_terms = equation->Terms().size();
          std::size_t rounds = 0;
          // A bounded exact optimization, independent of the BCH order and
          // rank. Retaining a non-fixed form only misses merging; it never
          // drops terms.
          while (rounds < 8) {
            auto next = equation->Coalesce(resource);
            const bool stable = std::ranges::equal(
                equation->Terms(), next.Terms(),
                [](const auto& a, const auto& b) {
                  return a.SameForm(b) && a.Coefficient() == b.Coefficient();
                });
            equation.emplace(std::move(next));
            ++rounds;
            if (stable) {
              break;
            }
          }
          std::pmr::string symbol(prefix, resource);
          std::array<char, std::numeric_limits<std::size_t>::digits10 + 1>
              digits{};
          const auto [end, error] = std::to_chars(
              digits.data(), digits.data() + digits.size(), projection);
          ArrayRequire(error == std::errc{}, ArrayErrorCode::kOverflow);
          symbol += tiled ? "TileProjection" : "Projection";
          symbol.append(digits.data(), end);
          symbol += "Plan";
          EmitCanonicalEquation(
              file, *equation, symbol, bindings, resource,
              compact && equation->Terms().empty()
                  ? WickContractionOutput::kTile
                  : mode,
              equation->Terms().empty() ? nullptr : definitions, factors);
          if (compact && !equation->Terms().empty()) {
            recipes.push_back(symbol);
          }
          msg::println(
              "CC AOT: projection_rank={} terms={} source_terms={} rounds={}",
              projection, equation->Terms().size(), source_terms, rounds);
          if (mode == WickContractionOutput::kFull) {
            equations.push_back(std::move(*equation));
          }
        };
        emit(0);
        for (const auto rank : ranks) {
          emit(rank);
        }
        std::pmr::string shared_symbol(prefix, resource);
        shared_symbol += "ContractionData";
        std::pmr::string real_symmetry(prefix, resource);
        real_symmetry += "RealCoulombContractionData";
        if (mode == WickContractionOutput::kFull) {
          std::pmr::vector<const TensorEquation*> roots(resource);
          for (const auto& equation : equations) {
            roots.push_back(&equation);
          }
          const auto program = WickContractionProgram::Build(roots, resource);
          EmitContractionProgram(file, program, shared_symbol, bindings,
                                 resource);
          msg::println("CC shared AOT: binary={} original={} hits={}",
                       program.Stats().binary_steps,
                       program.Stats().original_binary_steps,
                       program.Stats().shared_hits);
          std::pmr::vector<TensorEquation> canonical(resource);
          canonical.reserve(equations.size());
          roots.clear();
          for (const auto& equation : equations) {
            roots.push_back(&canonical.emplace_back(
                CanonicalRealCoulombIntegrals<
                    CCIntegralSymmetry::kAntisymmetrizedCoulomb>(equation,
                                                                 resource)));
          }
          const auto real_program =
              WickContractionProgram::Build(roots, resource);
          EmitContractionProgram(file, real_program, real_symmetry, bindings,
                                 resource);
        }
        {
          const auto tile = tiled ? "Tile" : "";
          msg::print<0>(
              file,
              "template<class T> struct {}{}Provider {{\n"
              "using Scalar = T;\n"
              "static constexpr std::array<std::size_t,{}> kRanks{{{{",
              prefix, tile, ranks.size());
          for (std::size_t i = 0; i < ranks.size(); ++i) {
            msg::print<0>(file, "{}{}", i ? "," : "", ranks[i]);
          }
          write("}};\n");
          if (tiled) {
            write("static constexpr bool kCanonicalTiles = true;\n");
          } else {
            msg::print<0>(file, "using ContractionData = {};\n", shared_symbol);
          }
          if (compact) {
            ArrayRequire(!recipes.empty(), ArrayErrorCode::kExpression);
            write(
                "static constexpr std::size_t StaticBytes() {\nstd::size_t "
                "bytes=0;\n");
            for (const auto& recipe : recipes) {
              msg::print<0>(
                  file, "bytes=ArraySizeAdd(bytes, {}<T>::StaticBytes());\n",
                  recipe);
            }
            msg::print<0>(
                file,
                "return bytes;\n}}\nstatic const void* StaticIdentity() "
                "noexcept {{ return {}RecipeData::terms.data(); }}\n",
                recipes.front());
          }
          write("using Plans = std::tuple<std::optional<");
          msg::print<0>(file, "{}{}Projection0Plan<T>>", prefix, tile);
          for (auto rank : ranks) {
            msg::print<0>(file, ",std::optional<{}{}Projection{}Plan<T>>",
                          prefix, tile, rank);
          }
          write(">;\n};\n");
          if (mode == WickContractionOutput::kFull) {
            msg::print<0>(file,
                          "template<class T> struct {}RealCoulombProvider : "
                          "{}Provider<T> {{using ContractionData={};}};\n",
                          prefix, prefix, real_symmetry);
          }
        }
        write("}  // namespace autoqc\n#endif\n");
        if (definitions != nullptr) {
          msg::print<0>(definitions, "}}  // namespace autoqc\n");
        }
      },
      split ? data_filename.c_str() : nullptr);
}

static void EmitPSACouplingProvider(std::string_view rank_text,
                                    std::string_view prefix,
                                    const char* filename,
                                    std::pmr::memory_resource* resource) {
  std::size_t rank = 0;
  const auto [end, error] = std::from_chars(
      rank_text.data(), rank_text.data() + rank_text.size(), rank);
  ArrayRequire(error == std::errc{} &&
                   end == rank_text.data() + rank_text.size() && rank > 0,
               ArrayErrorCode::kExpression);
  (void)ArrayMultiply(rank, 2);
  const auto letter = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  ArrayRequire(
      !prefix.empty() && prefix.size() <= 80 && letter(prefix.front()) &&
          std::ranges::all_of(prefix,
                              [&](char c) {
                                return letter(c) || (c >= '0' && c <= '9') ||
                                       c == '_';
                              }),
      ArrayErrorCode::kExpression);
  struct Pattern {
    std::pmr::vector<std::size_t> labels;
    std::size_t oh, op, columns, first, count;
  };
  struct Term {
    std::size_t column;
    std::pmr::vector<std::size_t> orbitals;
    WickRational primal, dual;
  };
  WriteWickProvider(filename, resource, [&](std::FILE* file, std::FILE*) {
    msg::print<0>(file,
                  "// Generated exact PSA-T[1]R[1] E/k! coupling signatures.\n"
                  "#ifndef AUTOQC_GENERATED_{}_PSA_HPP\n"
                  "#define AUTOQC_GENERATED_{}_PSA_HPP\n"
                  "#include <array>\n#include <cstddef>\n"
                  "#include \"cc/coupling.hpp\"\nnamespace autoqc {{\n"
                  "struct {} {{\nstatic constexpr std::size_t kRank = {};\n"
                  "inline static constexpr auto kTerms = "
                  "std::to_array<PSACouplingTerm<{}>>({{\n",
                  prefix, prefix, prefix, rank, rank);
    std::pmr::vector<Pattern> patterns(resource);
    std::pmr::vector<WickIndex> holes(rank, resource),
        particles(rank, resource);
    std::size_t total = 0;
    for (std::size_t oh = 0; oh <= rank; ++oh) {
      for (std::size_t op = 0; op <= rank - oh; ++op) {
        const auto enumerate = [&](auto&& self, std::size_t at) -> void {
          if (at != 2 * rank) {
            const bool particle = at >= rank;
            const auto local = at % rank;
            auto& indices = particle ? particles : holes;
            const bool open = particle ? local < op : local >= rank - oh;
            const auto domain = open ? 2UZ : particle ? 3UZ : 1UZ;
            const bool continuation =
                local && indices[local - 1].space == domain;
            const auto label = continuation ? indices[local - 1].label + 1 : 0;
            const auto occupation =
                particle ? WickOccupation::kVirtual : WickOccupation::kOccupied;
            if (continuation && !open &&
                (local < 2 || indices[local - 2] != indices[local - 1])) {
              indices[local] = {label - 1, domain, occupation};
              self(self, at + 1);
            }
            indices[local] = {label, domain, occupation};
            self(self, at + 1);
            return;
          }
          const auto basis =
              MakePSACouplingBasis(holes, particles, {1, 2, 3}, resource);
          std::pmr::vector<Term> terms(resource);
          const auto append = [&](const WickTerm& term, std::size_t column,
                                  bool dual) {
            ArrayRequire(term.coefficient.imaginary == WickRational{},
                         ArrayErrorCode::kExpression);
            std::pmr::vector<std::size_t> codes(resource);
            codes.reserve(2 * rank);
            for (const bool particle : {false, true}) {
              const auto& indices = particle ? particles : holes;
              const auto add = [&](const WickFermion& word) {
                if ((word.kind == WickOperator::kCreation) != particle) {
                  return;
                }
                const auto found =
                    std::ranges::find_if(indices, [&](const auto& index) {
                      return index.space == word.index.space &&
                             index.label == word.index.label;
                    });
                ArrayRequire(found != indices.end(),
                             ArrayErrorCode::kExpression);
                codes.push_back(2 * as<std::size_t>(found - indices.begin()) +
                                (word.index.spin == WickSpin::kBeta));
              };
              if (particle) {
                for (const auto& word : term.operators) {
                  add(word);
                }
              } else {
                for (auto i = term.operators.rbegin();
                     i != term.operators.rend(); ++i) {
                  add(*i);
                }
              }
            }
            ArrayRequire(codes.size() == 2 * rank, ArrayErrorCode::kExpression);
            auto coefficient = term.coefficient.real;
            // CAR words interleave holes/particles. Restore physical creators
            // to the left before sorting each independent index group.
            for (std::size_t i = 0; i < term.operators.size(); ++i) {
              for (std::size_t j = i + 1; j < term.operators.size(); ++j) {
                if (term.operators[i].kind == WickOperator::kAnnihilation &&
                    term.operators[j].kind == WickOperator::kCreation) {
                  coefficient = -coefficient;
                }
              }
            }
            for (std::size_t group = 0; group < 2; ++group) {
              for (std::size_t i = 1; i < rank; ++i) {
                for (auto j = group * rank + i;
                     j > group * rank && codes[j] < codes[j - 1]; --j) {
                  std::swap(codes[j], codes[j - 1]);
                  coefficient = -coefficient;
                }
              }
            }
            auto found = std::ranges::find_if(terms, [&](const auto& entry) {
              return entry.column == column && entry.orbitals == codes;
            });
            if (found == terms.end()) {
              terms.push_back(
                  {column, std::move(codes), WickRational{}, WickRational{}});
              found = terms.end() - 1;
            }
            auto& value = dual ? found->dual : found->primal;
            value = value + coefficient;
          };
          for (std::size_t c = 0; c < basis.primal.size(); ++c) {
            for (const auto& term : basis.primal[c]) {
              append(term, c, false);
            }
            for (const auto& term : basis.dual[c]) {
              append(term.Adjoint(resource), c, true);
            }
          }
          Pattern pattern{std::pmr::vector<std::size_t>(resource),
                          oh,
                          op,
                          basis.primal.size(),
                          total,
                          terms.size()};
          for (const auto* indices : {&holes, &particles}) {
            for (const auto& index : *indices) {
              pattern.labels.push_back(index.label);
            }
          }
          patterns.push_back(std::move(pattern));
          for (const auto& term : terms) {
            msg::print<0>(file, "{{{},{{", term.column);
            for (std::size_t i = 0; i < term.orbitals.size(); ++i) {
              msg::print<0>(file, "{}{}", i ? "," : "", term.orbitals[i]);
            }
            msg::print<0>(file, "}},{}.0/{}.0,{}.0/{}.0}},\n",
                          term.primal.Numerator(), term.primal.Denominator(),
                          term.dual.Numerator(), term.dual.Denominator());
          }
          total = ArraySizeAdd(total, terms.size());
        };
        enumerate(enumerate, 0);
      }
    }
    msg::print<0>(file,
                  "}});\ninline static constexpr auto kPatterns = "
                  "std::to_array<PSACouplingPattern<{}>>({{\n",
                  rank);
    for (const auto& pattern : patterns) {
      msg::print<0>(file, "{{{{");
      for (std::size_t i = 0; i < pattern.labels.size(); ++i) {
        msg::print<0>(file, "{}{}", i ? "," : "", pattern.labels[i]);
      }
      msg::print<0>(file, "}},{},{},{},{},{}}},\n", pattern.oh, pattern.op,
                    pattern.columns, pattern.first, pattern.count);
    }
    msg::print<0>(file, "}});\n}};\n}}  // namespace autoqc\n#endif\n");
    msg::println("PSA AOT: rank={} signatures={} entries={}", rank,
                 patterns.size(), total);
  });
}

static void EmitMPProvider(
    std::string_view order_text, std::string_view prefix, const char* filename,
    std::pmr::memory_resource* resource,
    WickContractionOutput mode = WickContractionOutput::kFull,
    bool split = false, bool factors = false) {
  ArrayRequire(mode == WickContractionOutput::kFull ||
                   mode == WickContractionOutput::kCompact,
               ArrayErrorCode::kExpression);
  ArrayRequire(!split || mode == WickContractionOutput::kCompact,
               ArrayErrorCode::kExpression);
  const auto data_filename = WickDataPath(filename, split, resource);
  const std::string_view path(filename);
  const auto basename = path.substr(path.find_last_of('/') + 1);
  std::size_t order = 0;
  const auto [last, error] = std::from_chars(
      order_text.data(), order_text.data() + order_text.size(), order);
  ArrayRequire(error == std::errc{} &&
                   last == order_text.data() + order_text.size() && order >= 2,
               ArrayErrorCode::kExpression);
  const auto m = order / 2;
  (void)MPAmplitudeTensor({m, m + 1});
  const auto letter = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  ArrayRequire(
      !prefix.empty() && prefix.size() <= 80 && letter(prefix.front()) &&
          std::ranges::all_of(prefix,
                              [&](char c) {
                                return letter(c) || (c >= '0' && c <= '9') ||
                                       c == '_';
                              }),
      ArrayErrorCode::kExpression);
  std::pmr::vector<std::pmr::vector<WickIndex>> axes(resource);
  std::pmr::vector<WickTensorUse> ports(resource);
  const auto add = [&](std::uint64_t id, std::size_t arity, std::size_t mask) {
    auto& a = axes.emplace_back();
    for (std::size_t p = 0; p < arity; ++p) {
      a.push_back(CCOrbitalIndex(p, !(mask & (1UZ << p))));
    }
    ports.push_back({id, a});
  };
  for (auto body : {1UZ, 2UZ}) {
    for (auto mask = 0UZ; mask < (1UZ << (2 * body)); ++mask) {
      add(std::to_underlying(body == 1 ? CCTensor::kFock
                                       : CCTensor::kInteraction) +
              mask,
          2 * body, mask);
    }
  }
  // No rank-sized bit shift: grade/rank identities and axes use checked sizes.
  for (auto g = 1UZ; g <= m; ++g) {
    for (auto r = 1UZ; r <= g + 1; ++r) {
      auto& a = axes.emplace_back();
      for (auto p = 0UZ; p < ArrayMultiply(2, r); ++p) {
        a.push_back(CCOrbitalIndex(p, p < r));
      }
      ports.push_back({MPAmplitudeTensor({g, r}), a});
    }
  }
  WriteWickProvider(
      filename, resource,
      [&](std::FILE* file, std::FILE* definitions) {
        if (definitions != nullptr) {
          msg::print<0>(definitions,
                        "// Generated MP constant recipe definitions.\n"
                        "#include \"{}\"\nnamespace autoqc {{\n",
                        basename);
        }
        const auto write = [&](std::string_view text) {
          ArrayRequire(msg::write(file, text) == text.size(),
                       ArrayErrorCode::kBackend);
        };
        msg::print<0>(
            file,
            "// Generated connected lambda-graded MP sources and factored 2m+1 "
            "moments.\n"
            "#ifndef AUTOQC_GENERATED_{}_MP_SERIES_HPP\n#define "
            "AUTOQC_GENERATED_{}_MP_SERIES_HPP\n"
            "#include <optional>\n#include <tuple>\n#include "
            "\"{}\"\nnamespace autoqc {{\n"
            "inline constexpr std::size_t k{}PerturbationOrder = {};\n"
            "inline constexpr std::array<std::array<std::size_t,2>,{}> "
            "k{}AmplitudeOrders{{{{",
            prefix, prefix,
            mode == WickContractionOutput::kCompact
                ? "wick/program.hpp"
                : "utils/einsum_response.hpp",
            prefix, order, ports.size() - 20, prefix);
        bool first = true;
        for (auto g = 1UZ; g <= m; ++g) {
          for (auto r = 1UZ; r <= g + 1; ++r) {
            msg::print<0>(file, "{}{{{},{}}}", first ? "" : ",", g, r);
            first = false;
          }
        }
        write("}};\n");
        std::pmr::vector<std::pmr::string> recipes(resource);
        const auto emit = [&](TensorEquation&& source, std::string_view name) {
          std::optional equation(std::move(source));
          for (auto round = 0; round < 8; ++round) {
            auto next = equation->Coalesce(resource);
            const bool fixed = std::ranges::equal(
                next.Terms(), equation->Terms(),
                [](const auto& a, const auto& b) {
                  return a.SameForm(b) && a.Coefficient() == b.Coefficient();
                });
            equation.emplace(std::move(next));
            if (fixed) {
              break;
            }
          }
          // Empty equations retain the existing zero-output specialization.
          EmitCanonicalEquation(
              file, *equation, name, ports, resource,
              equation->Terms().empty() ? WickContractionOutput::kFull : mode,
              equation->Terms().empty() ? nullptr : definitions, factors);
          if (mode == WickContractionOutput::kCompact &&
              !equation->Terms().empty()) {
            recipes.emplace_back(name);
          }
          msg::println("MP AOT: symbol={} terms={}", name,
                       equation->Terms().size());
        };
        const auto name = [&](std::string_view suffix, std::size_t a,
                              std::size_t b, bool source) {
          std::pmr::string symbol(prefix, resource);
          std::array<char, 128> buffer{};
          const auto n = source ? msg::format_to_n(buffer.data(), buffer.size(),
                                                   "Source{}Rank{}Plan", a, b)
                         : b    ? msg::format_to_n(buffer.data(), buffer.size(),
                                                   "{}{}_{}Plan", suffix, a, b)
                                : msg::format_to_n(buffer.data(), buffer.size(),
                                                   "{}{}Plan", suffix, a);
          ArrayRequire(n.size < buffer.size(), ArrayErrorCode::kOverflow);
          symbol.append(buffer.data(), n.size);
          return symbol;
        };
        for (auto g = 1UZ; g <= m; ++g) {
          for (auto r = 1UZ; r <= g + 1; ++r) {
            emit(MakeMPSourceEquation({g, r}, resource), name({}, g, r, true));
          }
        }
        for (auto g = 1UZ; g <= m; ++g) {
          for (auto r = 1UZ; r <= g + 1; ++r) {
            emit(MakeMPFockActionEquation({g, r}, resource),
                 name("FockAction", g, r, false));
          }
        }
        for (auto i = 1UZ; i <= m; ++i) {
          emit(MakeMPMomentEquation(MPSeriesMoment::kFock, i, i, resource),
               name("Fock", i, 0, false));
          if (2 * i + 1 <= order) {
            emit(MakeMPMomentEquation(MPSeriesMoment::kPerturbation, i, i,
                                      resource),
                 name("Perturbation", i, 0, false));
          }
        }
        const auto overlap_order = order % 2 ? m : m - 1;
        for (auto a = 1UZ; a <= overlap_order; ++a) {
          for (auto b = 1UZ; b <= overlap_order; ++b) {
            if (ArraySizeAdd(a, b) <= order - 2) {
              emit(MakeMPMomentEquation(MPSeriesMoment::kOverlap, a, b,
                                        resource),
                   name("Overlap", a, b, false));
            }
          }
        }
        msg::print<0>(file,
                      "template<class T> struct {}Provider {{\n"
                      "static constexpr std::size_t kPerturbationOrder = {};\n"
                      "static constexpr auto kAmplitudeOrders = "
                      "k{}AmplitudeOrders;\n",
                      prefix, order, prefix);
        if (mode == WickContractionOutput::kCompact) {
          ArrayRequire(!recipes.empty(), ArrayErrorCode::kExpression);
          write(
              "static constexpr std::size_t StaticBytes() {\n"
              "std::size_t bytes=0;\n");
          for (const auto& symbol : recipes) {
            msg::print<0>(file,
                          "bytes=ArraySizeAdd(bytes, {}<T>::StaticBytes());\n",
                          symbol);
          }
          msg::print<0>(file,
                        "return bytes;\n}}\n"
                        "static const void* StaticIdentity() noexcept {{ "
                        "return {}RecipeData::terms.data(); }}\n",
                        recipes.front());
        }
        const auto list = [&](std::string_view label, auto entries) {
          msg::print<0>(file, "using {}Plans = std::tuple<", label);
          bool separator = false;
          entries([&](std::string_view symbol) {
            msg::print<0>(file, "{}std::optional<{}<T>>", separator ? "," : "",
                          symbol);
            separator = true;
          });
          write(">;\n");
        };
        for (const bool action : {false, true}) {
          list(action ? "Action" : "Source", [&](auto entry) {
            for (auto g = 1UZ; g <= m; ++g) {
              for (auto r = 1UZ; r <= g + 1; ++r) {
                entry(name(action ? "FockAction" : "", g, r, !action));
              }
            }
          });
        }
        for (const bool perturbation : {false, true}) {
          list(perturbation ? "Perturbation" : "Fock", [&](auto entry) {
            for (auto g = 1UZ; g <= m; ++g) {
              if (!perturbation || 2 * g + 1 <= order) {
                entry(
                    name(perturbation ? "Perturbation" : "Fock", g, 0, false));
              }
            }
          });
        }
        list("Overlap", [&](auto entry) {
          for (auto a = 1UZ; a <= overlap_order; ++a) {
            for (auto b = 1UZ; b <= overlap_order; ++b) {
              if (a + b <= order - 2) {
                entry(name("Overlap", a, b, false));
              }
            }
          }
        });
        msg::print<0>(
            file,
            "template<std::size_t g,std::size_t r> requires "
            "(g>0 && g<={} && r>0 && r<=g+1) "
            "using Source = typename "
            "std::tuple_element_t<(g-1)*(g+2)/2+r-1,SourcePlans>::value_type;\n"
            "template<std::size_t g,std::size_t r> requires "
            "(g>0 && g<={} && r>0 && r<=g+1) "
            "using Action = typename "
            "std::tuple_element_t<(g-1)*(g+2)/2+r-1,ActionPlans>::value_type;\n"
            "template<std::size_t g> requires (g>0 && g<={}) "
            "using Fock = typename "
            "std::tuple_element_t<g-1,FockPlans>::value_type;\n"
            "template<std::size_t g> requires (g>0 && g<={}) "
            "using Perturbation = typename "
            "std::tuple_element_t<g-1,PerturbationPlans>::value_type;\n",
            m, m, m, (order - 1) / 2);
        msg::print<0>(
            file,
            "template<std::size_t a,std::size_t b> requires "
            "(a>0 && b>0 && a<={0} && b<={0} && a+b<={1}) "
            "using Overlap = typename "
            "std::tuple_element_t<(a-1)*{0}+b-1,OverlapPlans>::value_type;\n",
            overlap_order, order - 2);
        write("};\n}  // namespace autoqc\n#endif\n");
        if (definitions != nullptr) {
          msg::print<0>(definitions, "}}  // namespace autoqc\n");
        }
      },
      split ? data_filename.c_str() : nullptr);
}

static void EmitICMRProgram(std::FILE* header, std::FILE* manifest,
                            std::string_view symbol,
                            std::span<const TensorEquation> equations,
                            std::span<const std::string_view> names,
                            const ICMRBindingTable& bindings,
                            std::pmr::memory_resource* resource,
                            std::span<const bool> selected = {},
                            WickContractionProgram::AxisOrder axes_policy =
                                WickContractionProgram::AxisOrder::kPreserve) {
  ArrayRequire(equations.size() == names.size() && !equations.empty() &&
                   (selected.empty() || selected.size() == equations.size()),
               ArrayErrorCode::kExpression);
  std::pmr::vector<const TensorEquation*> non_empty(resource);
  std::pmr::vector<std::size_t> output_map(equations.size(),
                                           as<std::size_t>(-1), resource);
  non_empty.reserve(equations.size());

  std::size_t max_rdm_rank = 0;
  msg::print<0>(manifest, "[program {}]\n", symbol);
  for (std::size_t i = 0; i < equations.size(); ++i) {
    if (!selected.empty() && !selected[i]) {
      msg::print<0>(manifest, "  eq[{}] {}: omitted\n", i, names[i]);
      continue;
    }
    const auto& eq = equations[i];
    const auto rdm_rank = MRMaxRDMRank(eq);
    ArrayRequire(rdm_rank <= (selected.empty() ? 4UZ : 3UZ),
                 ArrayErrorCode::kExpression);
    max_rdm_rank = std::max(max_rdm_rank, rdm_rank);
    std::pmr::vector<std::size_t> used_slots(resource);
    for (const auto& term : eq.Terms()) {
      for (const auto& use : term.Inputs()) {
        const auto found = std::ranges::find_if(
            bindings.uses,
            [&](const auto& b) { return b.tensor == use.tensor; });
        ArrayRequire(found != bindings.uses.end(), ArrayErrorCode::kExpression);
        const auto slot = as<std::size_t>(found - bindings.uses.begin());
        if (std::ranges::find(used_slots, slot) == used_slots.end()) {
          used_slots.push_back(slot);
        }
      }
    }
    std::ranges::sort(used_slots);
    msg::print<0>(manifest, "  eq[{}] {}: terms={} max_rdm_rank={} slots=[", i,
                  names[i], eq.Terms().size(), rdm_rank);
    for (std::size_t k = 0; k < used_slots.size(); ++k) {
      msg::print<0>(manifest, "{}{}", k ? "," : "", used_slots[k]);
    }
    msg::print<0>(manifest, "]\n");
    if (!eq.Terms().empty()) {
      output_map[i] = non_empty.size();
      non_empty.push_back(&eq);
    }
  }

  std::pmr::string data_symbol(symbol, resource);
  data_symbol += "Data";
  std::size_t binary_steps = 0, original_steps = 0, shared_hits = 0;
  if (!non_empty.empty()) {
    const auto program =
        WickContractionProgram::BuildFactored(non_empty, resource, axes_policy);
    EmitContractionProgram(header, program, data_symbol, bindings.uses,
                           resource);
    binary_steps = program.Stats().binary_steps;
    original_steps = program.Stats().original_binary_steps;
    shared_hits = program.Stats().shared_hits;
    msg::print<0>(manifest,
                  "  dag: outputs={}/{} max_rdm_rank={} binary_steps={} "
                  "original_steps={} shared_hits={}\n",
                  non_empty.size(), equations.size(), max_rdm_rank,
                  binary_steps, original_steps, shared_hits);
    msg::println(
        "ICMR AOT {}: outputs={}/{} max_rdm={} binary={} original={} hits={}",
        symbol, non_empty.size(), equations.size(), max_rdm_rank, binary_steps,
        original_steps, shared_hits);
  } else {
    msg::print<0>(manifest, "  dag: empty\n");
  }

  msg::print<0>(header,
                "struct {}Meta {{\n"
                "static constexpr std::size_t kLogicalOutputs = {};\n"
                "static constexpr std::size_t kNonEmptyOutputs = {};\n"
                "static constexpr std::size_t kMaxRDMRank = {};\n"
                "static constexpr std::size_t kBinarySteps = {};\n"
                "static constexpr std::size_t kOriginalSteps = {};\n"
                "static constexpr std::size_t kSharedHits = {};\n"
                "static constexpr std::size_t kEmptyOutput = "
                "as<std::size_t>(-1);\n"
                "static constexpr std::array<std::size_t, {}> kOutputIndex{{{{",
                symbol, equations.size(), non_empty.size(), max_rdm_rank,
                binary_steps, original_steps, shared_hits, equations.size());
  for (std::size_t i = 0; i < output_map.size(); ++i) {
    if (output_map[i] == as<std::size_t>(-1)) {
      msg::print<0>(header, "{}kEmptyOutput", i ? "," : "");
    } else {
      msg::print<0>(header, "{}{}", i ? "," : "", output_map[i]);
    }
  }
  msg::print<0>(header, "}}}};\n}};\n");
}

static void EmitICMRProvider(std::string_view suite, const char* filename,
                             const char* manifest_filename,
                             std::pmr::memory_resource* resource) {
  const bool is_nevpt2 = (suite == "nevpt2");
  const bool is_caspt2 = (suite == "caspt2");
  const bool is_mrcisd = (suite == "mrcisd");
  ArrayRequire(is_nevpt2 || is_caspt2 || is_mrcisd,
               ArrayErrorCode::kExpression);

  const ICMRBindingTable spinor_bindings(true, resource);
  const ICMRBindingTable scalar_bindings(false, resource);

  const auto names = []<class Description, std::size_t count>(
                         const std::array<Description, count>& descriptions) {
    std::array<std::string_view, count> result{};
    std::ranges::transform(descriptions, result.begin(), &Description::name);
    return result;
  };
  const auto spinor_active_names = names(kICSpinorActiveBlocks);
  const auto scalar_active_names = names(kICScalarActiveBlocks);
  const auto spinor_ch_names = names(kICSpinorChannels);
  const auto scalar_ch_names = names(kICScalarChannels);

  WriteWickProvider(
      filename, resource,
      [&](std::FILE* header, std::FILE* manifest) {
        const std::string_view guard =
            is_nevpt2   ? "AUTOQC_GENERATED_IC_NEVPT2_KERNELS_HPP"
            : is_caspt2 ? "AUTOQC_GENERATED_IC_CASPT2_KERNELS_HPP"
                        : "AUTOQC_GENERATED_IC_MRCISD_KERNELS_HPP";
        msg::print<0>(
            header,
            "// Generated ICMR ({}) Wick contraction kernels; do not edit.\n"
            "#ifndef {}\n#define {}\n"
            "#include <array>\n#include <cstddef>\n#include <utility>\n"
            "#include \"ic/equations.hpp\"\n#include \"utils/cast.hpp\"\n"
            "#include \"wick/program.hpp\"\nnamespace autoqc {{\n",
            suite, guard, guard);
        msg::print<0>(manifest, "# AutoQC ICMR Wick Codegen Manifest ({})\n",
                      suite);

        if (is_nevpt2) {
          const auto emit =
              [&]<class Description, std::size_t n>(
                  std::string_view symbol, std::span<const TensorEquation> eqs,
                  const std::array<std::string_view, n>& eq_names,
                  const ICMRBindingTable& bindings,
                  const std::array<Description, n>& descriptions) {
                EmitICMRProgram(header, manifest, symbol, eqs, eq_names,
                                bindings, resource);
                const auto selected = ICSelectEquations(
                    descriptions, ICClassSelection::kWithoutSemiInternal);
                std::pmr::string filtered(symbol, resource);
                filtered += "Six";
                EmitICMRProgram(header, manifest, filtered, eqs, eq_names,
                                bindings, resource, selected);
                msg::print<0>(
                    header,
                    "static_assert({0}Meta::kMaxRDMRank <= 3);\n"
                    "static_assert(std::ranges::find({0}Data::bindings, 4) "
                    "== {0}Data::bindings.end());\n",
                    std::string_view(filtered));
              };
          {
            const auto eqs = MakeICSpinorActiveEquations(
                ICActiveKernelKind::kMetric, resource);
            emit("ICSpinorActiveMetric", eqs, spinor_active_names,
                 spinor_bindings, kICSpinorActiveBlocks);
          }
          {
            const auto eqs = MakeICSpinorActiveEquations(
                ICActiveKernelKind::kDyall, resource);
            emit("ICSpinorActiveDyall", eqs, spinor_active_names,
                 spinor_bindings, kICSpinorActiveBlocks);
          }
          {
            const auto eqs = MakeICSpinorActiveEquations(
                ICActiveKernelKind::kActiveFock, resource);
            emit("ICSpinorActiveFock", eqs, spinor_active_names,
                 spinor_bindings, kICSpinorActiveBlocks);
          }
          {
            const auto eqs = MakeICSpinorRHSEquations(resource);
            emit("ICSpinorRHS", eqs, spinor_ch_names, spinor_bindings,
                 kICSpinorChannels);
          }
          {
            const auto eqs = MakeICScalarActiveEquations(
                ICActiveKernelKind::kMetric, resource, true);
            emit("ICScalarActiveMetric", eqs, scalar_active_names,
                 scalar_bindings, kICScalarActiveBlocks);
          }
          {
            const auto eqs = MakeICScalarActiveEquations(
                ICActiveKernelKind::kDyall, resource, true);
            emit("ICScalarActiveDyall", eqs, scalar_active_names,
                 scalar_bindings, kICScalarActiveBlocks);
          }
          {
            const auto eqs = MakeICScalarActiveEquations(
                ICActiveKernelKind::kActiveFock, resource, true);
            emit("ICScalarActiveFock", eqs, scalar_active_names,
                 scalar_bindings, kICScalarActiveBlocks);
          }
          {
            const auto eqs = MakeICScalarRHSEquations(resource);
            emit("ICScalarRHS", eqs, scalar_ch_names, scalar_bindings,
                 kICScalarChannels);
          }
        } else if (is_caspt2) {
          {
            const auto eqs = MakeICSpinorCASPT2OffDiagEquations(resource);
            EmitICMRProgram(header, manifest, "ICSpinorCASPT2OffDiag", eqs,
                            spinor_ch_names, spinor_bindings, resource);
          }
          {
            const auto eqs = MakeICScalarCASPT2OffDiagEquations(resource);
            EmitICMRProgram(header, manifest, "ICScalarCASPT2OffDiag", eqs,
                            scalar_ch_names, scalar_bindings, resource);
          }
        } else {
          {
            const auto eqs = MakeICSpinorMRCISDEquations(
                ICMRCISDPart::kCoreNoEEEE, resource);
            EmitICMRProgram(header, manifest, "ICSpinorMRCISDSigma", eqs,
                            spinor_ch_names, spinor_bindings, resource, {},
                            WickContractionProgram::AxisOrder::kFlexible);
          }
          {
            const auto eqs = MakeICSpinorMRCISDEquations(
                ICMRCISDPart::kEEEELadder, resource);
            EmitICMRProgram(header, manifest, "ICSpinorMRCISDEEEE", eqs,
                            std::span(spinor_ch_names).first(4),
                            spinor_bindings, resource);
          }
          {
            const auto eqs = MakeICScalarMRCISDEquations(
                ICMRCISDPart::kCoreNoEEEE, resource);
            EmitICMRProgram(header, manifest, "ICScalarMRCISDSigma", eqs,
                            scalar_ch_names, scalar_bindings, resource, {},
                            WickContractionProgram::AxisOrder::kFlexible);
          }
          {
            const auto eqs = MakeICScalarMRCISDEquations(
                ICMRCISDPart::kEEEELadder, resource);
            EmitICMRProgram(header, manifest, "ICScalarMRCISDEEEE", eqs,
                            std::span(scalar_ch_names).first(4),
                            scalar_bindings, resource);
          }
        }
        msg::print<0>(header, "}}  // namespace autoqc\n#endif  // {}\n",
                      guard);
      },
      manifest_filename);
}

static void EmitFactorProvider(const char* filename,
                               std::pmr::memory_resource* resource) {
  WriteWickProvider(filename, resource, [&](std::FILE* file, std::FILE*) {
    msg::print<0>(file,
                  "// Generated bilinear RI/CD contractions.\n"
                  "#ifndef AUTOQC_GENERATED_WICK_FACTORS_HPP\n"
                  "#define AUTOQC_GENERATED_WICK_FACTORS_HPP\n"
                  "#include \"wick/program.hpp\"\nnamespace autoqc {{\n");
    // Separate spaces allow rectangular MO blocks and distinct bra/ket sets.
    const WickIndex p{0, 1, WickOccupation::kOccupied},
        q{1, 2, WickOccupation::kOccupied}, r{2, 3, WickOccupation::kOccupied},
        s{3, 4, WickOccupation::kOccupied}, aux{4, 5, WickOccupation::kVirtual};
    const std::array eri{p, q, r, s};
    const std::array left{aux, p, q}, right{aux, r, s};
    const std::array j{p, q}, k{p, s}, dj{s, r}, dk{q, r};
    const std::array rules{WickCoulombRule{0, {1, 2}}};
    const auto emit = [&](std::string_view name,
                          std::span<const WickIndex> output,
                          std::span<const WickIndex> density = {}) {
      WickTerm term(resource);
      term.tensors.push_back({0, eri});
      std::array<WickTensorUse, 3> ports{{{1, left}, {2, right}, {3, density}}};
      if (!density.empty()) {
        term.summed_indices.assign(density.begin(), density.end());
        term.tensors.push_back(ports[2]);
      }
      const auto equation = TensorEquation::FromExpression(
          std::span(&term, 1), {4, output}, resource);
      EmitContractionEquation(
          file, WickFactorizeCoulomb(equation, rules, aux, resource), name,
          std::span(ports).first(density.empty() ? 2 : 3), resource,
          WickContractionOutput::kCompact);
    };
    emit("WickFactorERI", eri);
    emit("WickFactorJ", j, dj);
    emit("WickFactorK", k, dk);
    // For D = w C C†, exchange is w (B C) (B C)†. Keep the auxiliary
    // gauge explicit so left and right RKB factors may differ.
    {
      const std::array occupied{q, r};
      const std::array half{aux, p, r}, other{aux, s, r};
      const std::array<WickTensorUse, 2> projection{{{1, left}, {2, occupied}}};
      WickTerm apply(resource);
      apply.summed_indices = {q};
      apply.tensors = {projection[0], projection[1]};
      EmitContractionEquation(file,
                              TensorEquation::FromExpression(
                                  std::span(&apply, 1), {3, half}, resource),
                              "WickFactorProject", projection, resource,
                              WickContractionOutput::kCompact);
      const std::array charge{aux};
      const std::array coefficient{p, r};
      const std::array<WickTensorUse, 2> density{{{1, half}, {2, coefficient}}};
      WickTerm trace(resource);
      trace.summed_indices = {p, r};
      trace.tensors = {density[0], {2, coefficient, true}};
      EmitContractionEquation(file,
                              TensorEquation::FromExpression(
                                  std::span(&trace, 1), {3, charge}, resource),
                              "WickFactorCharge", density, resource,
                              WickContractionOutput::kCompact);
      const std::array<WickTensorUse, 2> direct{{{1, left}, {2, charge}}};
      WickTerm potential(resource);
      potential.summed_indices = {aux};
      potential.tensors = {direct[0], direct[1]};
      EmitContractionEquation(file,
                              TensorEquation::FromExpression(
                                  std::span(&potential, 1), {3, j}, resource),
                              "WickFactorPotential", direct, resource,
                              WickContractionOutput::kCompact);
      const std::array<WickTensorUse, 2> projected{{{1, half}, {2, other}}};
      WickTerm exchange(resource);
      exchange.summed_indices = {aux, r};
      exchange.tensors = {projected[0], {2, other, true}};
      EmitContractionEquation(file,
                              TensorEquation::FromExpression(
                                  std::span(&exchange, 1), {3, k}, resource),
                              "WickFactorExchange", projected, resource,
                              WickContractionOutput::kCompact);
    }
    {
      const std::array pr{aux, p, r}, qs{aux, q, s}, ps{aux, p, s},
          qr{aux, q, r};
      const std::array<WickTensorUse, 4> ports{
          {{1, pr}, {2, qs}, {3, ps}, {4, qr}}};
      const std::array antisymmetric{
          WickCoulombRule{0, {1, 2}, std::array<std::uint64_t, 2>{3, 4}}};
      WickTerm term(resource);
      term.tensors.push_back({0, eri});
      const auto equation = TensorEquation::FromExpression(std::span(&term, 1),
                                                           {5, eri}, resource);
      EmitContractionEquation(
          file, WickFactorizeCoulomb(equation, antisymmetric, aux, resource),
          "WickFactorAntisymmetric", ports, resource,
          WickContractionOutput::kCompact);
    }
    const std::array bra{p, r}, ket{q, s};
    const std::array<WickTensorUse, 3> ports{{{1, left}, {2, bra}, {3, ket}}};
    WickTerm transform(resource);
    transform.summed_indices = {p, q};
    transform.tensors = {ports[0], {2, bra, true}, ports[2]};
    const auto equation = TensorEquation::FromExpression(
        std::span(&transform, 1), {4, right}, resource);
    EmitContractionEquation(file, equation, "WickFactorAO2MO", ports, resource,
                            WickContractionOutput::kCompact);
    msg::print<0>(file, "}}  // namespace autoqc\n#endif\n");
  });
}

}  // namespace autoqc

int main(int argc, char** argv) {
  try {
    autoqc::BudgetAllocator budget(autoqc::SystemAllocator(),
                                   autoqc::DefaultMemoryLimit());
    autoqc::PmrResource resource(budget.GetAllocator());
    if (argc > 1 && std::string_view(argv[1]) == "--factors") {
      if (argc != 3) {
        autoqc::msg::println<0>(
            stderr, "usage: autoqc_wick_codegen --factors output.hpp");
        return 2;
      }
      autoqc::EmitFactorProvider(argv[2], &resource);
      return 0;
    }
    const std::string_view mode = argc > 1 ? argv[1] : "";
    const bool factor_cc = mode == "--cc-factor-ranks";
    const bool factor_mp = mode == "--mp-factor-order";
    const bool compact_cc_provider =
        factor_cc || mode == "--cc-compact-tile-ranks";
    const bool tile_provider =
        compact_cc_provider ||
        (argc > 1 && std::string_view(argv[1]) == "--cc-tile-ranks");
    const bool cc_provider =
        tile_provider ||
        (argc > 1 && std::string_view(argv[1]) == "--cc-ranks");
    const bool psa_provider =
        argc > 1 && std::string_view(argv[1]) == "--psa-rank";
    const bool icmr_provider =
        argc > 1 && std::string_view(argv[1]) == "--icmr";
    const bool compact_mp_provider = factor_mp || mode == "--mp-compact-order";
    const bool mp_provider =
        compact_mp_provider ||
        (argc > 1 && std::string_view(argv[1]) == "--mp-order");
    const bool split_mp_provider = compact_mp_provider && argc == 6 &&
                                   std::string_view(argv[5]) == "--split";
    const bool split_cc_provider = compact_cc_provider && argc == 6 &&
                                   std::string_view(argv[5]) == "--split";
    if (((cc_provider || mp_provider || psa_provider || icmr_provider) &&
         argc != 5 && !(split_mp_provider || split_cc_provider)) ||
        (!(cc_provider || mp_provider || psa_provider || icmr_provider) &&
         argc != 4)) {
      autoqc::msg::println<0>(
          stderr,
          "usage: autoqc_wick_codegen mp.hpp cc.hpp orbital.hpp\n"
          "       autoqc_wick_codegen --factors output.hpp\n"
          "       autoqc_wick_codegen --cc-factor-ranks 1,2,3 Prefix "
          "output.hpp [--split]\n"
          "       autoqc_wick_codegen --mp-factor-order 4 Prefix output.hpp "
          "[--split]\n"
          "       autoqc_wick_codegen --cc-ranks 1,2,3 Prefix output.hpp\n"
          "       autoqc_wick_codegen --cc-tile-ranks 1,2,3 Prefix output.hpp\n"
          "       autoqc_wick_codegen --cc-compact-tile-ranks 1,2,3 Prefix "
          "output.hpp [--split]\n"
          "       autoqc_wick_codegen --mp-order 6 Prefix output.hpp\n"
          "       autoqc_wick_codegen --mp-compact-order 7 Prefix output.hpp "
          "[--split]\n"
          "       autoqc_wick_codegen --psa-rank 3 Prefix output.hpp\n"
          "       autoqc_wick_codegen --icmr nevpt2|caspt2|mrcisd output.hpp "
          "manifest.txt");
      return 2;
    }
    if (icmr_provider) {
      autoqc::EmitICMRProvider(argv[2], argv[3], argv[4], &resource);
      autoqc::msg::println("ICMR AOT ({}): host_peak_bytes={}", argv[2],
                           budget.Stats().peak_bytes);
      return 0;
    }
    if (psa_provider) {
      autoqc::EmitPSACouplingProvider(argv[2], argv[3], argv[4], &resource);
      autoqc::msg::println("PSA AOT: host_peak_bytes={}",
                           budget.Stats().peak_bytes);
      return 0;
    }
    if (mp_provider) {
      autoqc::EmitMPProvider(argv[2], argv[3], argv[4], &resource,
                             compact_mp_provider
                                 ? autoqc::WickContractionOutput::kCompact
                                 : autoqc::WickContractionOutput::kFull,
                             split_mp_provider, factor_mp);
      autoqc::msg::println("MP AOT: host_peak_bytes={}",
                           budget.Stats().peak_bytes);
      return 0;
    }
    if (cc_provider) {
      autoqc::EmitCCProvider(
          argv[2], argv[3], argv[4], &resource,
          compact_cc_provider ? autoqc::WickContractionOutput::kCompactTile
          : tile_provider     ? autoqc::WickContractionOutput::kTile
                              : autoqc::WickContractionOutput::kFull,
          split_cc_provider, factor_cc);
      autoqc::msg::println("CC AOT: host_peak_bytes={}",
                           budget.Stats().peak_bytes);
      return 0;
    }
    const auto equations = autoqc::MakeCanonicalMP2Equations(&resource);
    using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
    File output(std::fopen(argv[1], "wb"), std::fclose);
    autoqc::ArrayRequire(output != nullptr, autoqc::ArrayErrorCode::kBackend);
    const auto write = [&](std::string_view text) {
      autoqc::ArrayRequire(
          autoqc::msg::write(output.get(), text) == text.size(),
          autoqc::ArrayErrorCode::kBackend);
    };
    write(
        "// Generated canonical spin-orbital MP2 E/R; do not edit.\n"
        "// chemists g; v[pqrs]=g[prqs]-g[psqr]; T2/4, raw full-index values.\n"
        "// Source generator/rules participate in the CMake dependency graph.\n"
        "#ifndef AUTOQC_GENERATED_CANONICAL_MP2_HPP\n"
        "#define AUTOQC_GENERATED_CANONICAL_MP2_HPP\n"
        "#include <algorithm>\n#include <array>\n#include <cstddef>\n#include "
        "<span>\n#include <type_traits>\n"
        "#include \"utils/cast.hpp\"\n#include \"utils/einsum_response.hpp\"\n"
        "#include \"utils/lapack.hpp\"\n#include "
        "\"utils/ndarray.hpp\"\nnamespace autoqc {\n");
    const auto emit_mp = [&](const auto& equation, auto symbol, auto inputs) {
      autoqc::EmitPointwiseEquation(output.get(), equation, symbol, inputs,
                                    &resource);
      autoqc::EmitPointwiseEquation(
          output.get(), equation, symbol, inputs, &resource,
          autoqc::WickPointwiseMode::kFiniteRealified);
    };
    const auto index = [](std::uint64_t label,
                          autoqc::WickOccupation occupation) {
      return autoqc::WickIndex{
          label,
          std::to_underlying(occupation == autoqc::WickOccupation::kOccupied
                                 ? autoqc::MPOrbitalDomain::kOccupied
                                 : autoqc::MPOrbitalDomain::kVirtual),
          occupation};
    };
    const std::array axes{index(0, autoqc::WickOccupation::kOccupied),
                          index(1, autoqc::WickOccupation::kOccupied),
                          index(2, autoqc::WickOccupation::kVirtual),
                          index(3, autoqc::WickOccupation::kVirtual)};
    const std::array occupied{axes[0]}, virtuals{axes[2]};
    const std::array<autoqc::WickTensorUse, 4> bindings{
        {{std::to_underlying(autoqc::MP2Tensor::kIntegrals), axes},
         {std::to_underlying(autoqc::MP2Tensor::kDoubles), axes},
         {std::to_underlying(autoqc::MP2Tensor::kOccupiedEnergies), occupied},
         {std::to_underlying(autoqc::MP2Tensor::kVirtualEnergies), virtuals}}};
    emit_mp(equations[0], "CanonicalMP2EnergyInto",
            std::span(bindings).first(2));
    emit_mp(equations[1], "CanonicalMP2ResidualInto", bindings);
    const auto restricted = autoqc::MakeRestrictedMP2Equations(&resource);
    const std::array spatial_axes{axes[0], axes[2], axes[1], axes[3]};
    auto spatial_bindings = bindings;
    spatial_bindings[0].indices = spatial_axes;
    emit_mp(restricted[0], "RestrictedMP2EnergyInto",
            std::span(spatial_bindings).first(2));
    emit_mp(restricted[1], "RestrictedMP2ResidualInto", spatial_bindings);
    const auto owner_mp2 = autoqc::MakeRestrictedMP2Equations(&resource, true);
    const auto owner_axes = owner_mp2[1].Output().indices;
    const std::array owner_g{owner_axes[0], owner_axes[2], owner_axes[1],
                             owner_axes[3]};
    const std::array owner_o{owner_axes[0]}, all_o{owner_axes[1]};
    const std::array<autoqc::WickTensorUse, 5> owner_bindings{
        {{std::to_underlying(autoqc::MP2Tensor::kIntegrals), owner_g},
         {std::to_underlying(autoqc::MP2Tensor::kDoubles), owner_axes},
         {std::to_underlying(autoqc::MP2Tensor::kOccupiedEnergies), all_o},
         {std::to_underlying(autoqc::MP2Tensor::kVirtualEnergies), virtuals},
         {std::to_underlying(autoqc::MP2Tensor::kOccupiedOwnerEnergies),
          owner_o}}};
    emit_mp(owner_mp2[0], "RestrictedMP2OwnerEnergyInto",
            std::span(owner_bindings).first(2));
    emit_mp(owner_mp2[1], "RestrictedMP2OwnerResidualInto", owner_bindings);
    const auto opposite = autoqc::MakeOppositeSpinMP2Equations(&resource);
    auto spin_axes = axes;
    spin_axes[0].spin = spin_axes[2].spin = autoqc::WickSpin::kAlpha;
    spin_axes[1].spin = spin_axes[3].spin = autoqc::WickSpin::kBeta;
    const std::array ab_g{spin_axes[0], spin_axes[2], spin_axes[1],
                          spin_axes[3]};
    const std::array eo_a{spin_axes[0]}, eo_b{spin_axes[1]}, ev_a{spin_axes[2]},
        ev_b{spin_axes[3]};
    const std::array<autoqc::WickTensorUse, 6> ab_bindings{
        {{std::to_underlying(autoqc::MP2Tensor::kIntegrals), ab_g},
         {std::to_underlying(autoqc::MP2Tensor::kDoubles), spin_axes},
         {std::to_underlying(autoqc::MP2Tensor::kOccupiedEnergies), eo_a},
         {std::to_underlying(autoqc::MP2Tensor::kOccupiedBetaEnergies), eo_b},
         {std::to_underlying(autoqc::MP2Tensor::kVirtualEnergies), ev_a},
         {std::to_underlying(autoqc::MP2Tensor::kVirtualBetaEnergies), ev_b}}};
    emit_mp(opposite[0], "OppositeSpinMP2EnergyInto",
            std::span(ab_bindings).first(2));
    emit_mp(opposite[1], "OppositeSpinMP2ResidualInto", ab_bindings);
    const auto singles =
        autoqc::MakeSemiCanonicalMP2SinglesEquations(&resource);
    const std::array singles_axes{axes[0], axes[2]};
    const std::array<autoqc::WickTensorUse, 4> singles_bindings{
        {{std::to_underlying(autoqc::MP2Tensor::kFockOV), singles_axes},
         {std::to_underlying(autoqc::MP2Tensor::kSingles), singles_axes},
         {std::to_underlying(autoqc::MP2Tensor::kOccupiedEnergies), occupied},
         {std::to_underlying(autoqc::MP2Tensor::kVirtualEnergies), virtuals}}};
    emit_mp(singles[0], "SemiCanonicalMP2SinglesEnergyInto",
            std::span(singles_bindings).first(2));
    emit_mp(singles[1], "SemiCanonicalMP2SinglesResidualInto",
            singles_bindings);
    const std::array<std::array<std::string_view, 2>, 4> block_symbols{
        {{"BlockFockMP2EnergyPlan", "BlockFockMP2ResidualPlan"},
         {"RestrictedBlockFockMP2EnergyPlan",
          "RestrictedBlockFockMP2ResidualPlan"},
         {"OppositeSpinBlockFockMP2EnergyPlan",
          "OppositeSpinBlockFockMP2ResidualPlan"},
         {"BlockFockMP2SinglesEnergyPlan", "BlockFockMP2SinglesResidualPlan"}}};
    for (std::size_t mode = 0; mode < block_symbols.size(); ++mode) {
      const auto block = autoqc::as<autoqc::MP2Block>(mode);
      const auto eq = autoqc::MakeBlockFockMP2Equations(block, &resource);
      const auto external = eq[1].Output().indices;
      std::array<autoqc::WickIndex, 4> source_axes{};
      std::ranges::copy(external, source_axes.begin());
      if (block == autoqc::MP2Block::kRestricted ||
          block == autoqc::MP2Block::kOppositeSpin) {
        std::swap(source_axes[1], source_axes[2]);
      }
      const auto id = [](autoqc::MP2Tensor tensor) {
        return std::to_underlying(tensor);
      };
      std::pmr::vector<autoqc::WickTensorUse> ports(&resource);
      ports.push_back({id(block == autoqc::MP2Block::kSingles
                              ? autoqc::MP2Tensor::kFockOV
                              : autoqc::MP2Tensor::kIntegrals),
                       std::span(source_axes).first(external.size())});
      ports.push_back({id(block == autoqc::MP2Block::kSingles
                              ? autoqc::MP2Tensor::kSingles
                              : autoqc::MP2Tensor::kDoubles),
                       external});
      const std::array ids{
          autoqc::MP2Tensor::kFockOO, autoqc::MP2Tensor::kFockVV,
          autoqc::MP2Tensor::kFockBetaOO, autoqc::MP2Tensor::kFockBetaVV};
      std::array<std::array<autoqc::WickIndex, 2>, 4> fock_axes{};
      const auto count = block == autoqc::MP2Block::kOppositeSpin ? 4UZ : 2UZ;
      for (std::size_t b = 0; b < count; ++b) {
        const auto axis = (b % 2) * (external.size() / 2) + b / 2;
        fock_axes[b] = {external[axis], external[axis]};
        fock_axes[b][1].label = external.size() + b;
        ports.push_back({id(ids[b]), fock_axes[b]});
      }
      autoqc::EmitContractionEquation(output.get(), eq[0],
                                      block_symbols[mode][0],
                                      std::span(ports).first(2), &resource);
      autoqc::EmitContractionEquation(output.get(), eq[1],
                                      block_symbols[mode][1], ports, &resource);
      autoqc::msg::println(
          "block-Fock MP2 AOT: mode={} energy_terms={} residual_terms={}", mode,
          eq[0].Terms().size(), eq[1].Terms().size());
    }
    write("}  // namespace autoqc\n#endif\n");
    autoqc::ArrayRequire(std::fflush(output.get()) == 0,
                         autoqc::ArrayErrorCode::kBackend);
    autoqc::ArrayRequire(std::fclose(output.release()) == 0,
                         autoqc::ArrayErrorCode::kBackend);
    File cc_output(std::fopen(argv[2], "wb"), std::fclose);
    autoqc::ArrayRequire(cc_output != nullptr,
                         autoqc::ArrayErrorCode::kBackend);
    const std::string_view cc_header =
        "// Generated canonical CCSD/CCD E/R and particle intermediate; do not "
        "edit.\n"
        "#ifndef AUTOQC_GENERATED_CC_KERNELS_HPP\n"
        "#define AUTOQC_GENERATED_CC_KERNELS_HPP\n"
        "#include <algorithm>\n#include <array>\n#include <cstddef>\n"
        "#include <span>\n#include <type_traits>\n"
        "#include \"utils/cast.hpp\"\n#include \"utils/einsum_response.hpp\"\n"
        "#include \"wick/program.hpp\"\nnamespace autoqc {\n";
    autoqc::ArrayRequire(
        autoqc::msg::write(cc_output.get(), cc_header) == cc_header.size(),
        autoqc::ArrayErrorCode::kBackend);
    const auto cc_equation = autoqc::MakeCCParticleLadderEquation(&resource);
    const auto ci = [](std::uint64_t label, bool occupied) {
      return autoqc::WickIndex{label, occupied ? 1UZ : 2UZ,
                               occupied ? autoqc::WickOccupation::kOccupied
                                        : autoqc::WickOccupation::kVirtual};
    };
    const std::array w_axes{ci(2, false), ci(3, false), ci(4, false),
                            ci(5, false)},
        t_axes{ci(0, true), ci(1, true), ci(2, false), ci(3, false)};
    const std::array f_axes{ci(2, false), ci(4, false)};
    const std::array<autoqc::WickTensorUse, 3> cc_bindings{
        {{std::to_underlying(autoqc::CCParticleTensor::kInteraction), w_axes},
         {std::to_underlying(autoqc::CCParticleTensor::kDoubles), t_axes},
         {std::to_underlying(autoqc::CCParticleTensor::kFock), f_axes}}};
    autoqc::EmitBinaryContractionEquation(cc_output.get(), cc_equation,
                                          "CCParticleLadderPlan", cc_bindings,
                                          &resource);
    autoqc::EmitContractionEquation(
        cc_output.get(), cc_equation, "CompactCCParticleLadderPlan",
        cc_bindings, &resource, autoqc::WickContractionOutput::kCompact);
    const std::array scalar_axis{ci(0, false)};
    const std::array<autoqc::WickTensorUse, 3> scalar_bindings{
        {{2000, scalar_axis}, {2001, scalar_axis}, {2002, scalar_axis}}};
    for (const bool complex_coefficients : {false, true}) {
      const auto polynomial = autoqc::TensorEquation::Generate(
          {2003, {}}, &resource, [&](auto emit) {
            autoqc::WickTerm term(&resource);
            const auto imaginary = [&](std::int64_t denominator) {
              return complex_coefficients ? autoqc::WickRational{1, denominator}
                                          : autoqc::WickRational{};
            };
            term.summed_indices.assign(scalar_axis.begin(), scalar_axis.end());
            term.coefficient = {autoqc::WickRational{2, 3}, imaginary(7)};
            term.tensors = {{2000, scalar_axis},
                            {2000, scalar_axis, true},
                            {2001, scalar_axis}};
            emit(term);
            term.coefficient = {autoqc::WickRational{-1, 5}, imaginary(11)};
            term.tensors = {
                {2001, scalar_axis}, {2001, scalar_axis}, {2001, scalar_axis}};
            emit(term);
            term.coefficient = {autoqc::WickRational{4, 9}, imaginary(13)};
            term.tensors = {{2001, scalar_axis, true}};
            emit(term);
          });
      autoqc::EmitContractionEquation(
          cc_output.get(), polynomial,
          complex_coefficients ? "CompactComplexPolynomialPlan"
                               : "CompactPolynomialPlan",
          scalar_bindings, &resource, autoqc::WickContractionOutput::kCompact);
    }
    const auto ccsd = autoqc::MakeCanonicalCCSDEquations(&resource);
    std::pmr::vector<std::pmr::vector<autoqc::WickIndex>> full_axes(&resource);
    std::pmr::vector<autoqc::WickTensorUse> full_bindings(&resource);
    full_axes.reserve(22);
    full_bindings.reserve(22);
    for (std::size_t body : {1UZ, 2UZ}) {
      const auto arity = 2 * body;
      for (std::size_t block = 0; block < (1UZ << arity); ++block) {
        auto& entry = full_axes.emplace_back();
        for (std::size_t axis = 0; axis < arity; ++axis) {
          entry.push_back(
              autoqc::CCOrbitalIndex(axis, (block & (1UZ << axis)) == 0));
        }
        full_bindings.push_back(
            {std::to_underlying(body == 1 ? autoqc::CCTensor::kFock
                                          : autoqc::CCTensor::kInteraction) +
                 block,
             entry});
      }
    }
    for (std::size_t rank : {1UZ, 2UZ}) {
      auto& entry = full_axes.emplace_back();
      for (std::size_t axis = 0; axis < 2 * rank; ++axis) {
        entry.push_back(autoqc::CCOrbitalIndex(axis, axis < rank));
      }
      full_bindings.push_back({autoqc::CCClusterTensor(rank), entry});
    }
    const std::array<std::string_view, 3> symbols{"CanonicalCCSDEnergyPlan",
                                                  "CanonicalCCSDSinglesPlan",
                                                  "CanonicalCCSDDoublesPlan"};
    const std::array<std::string_view, 3> compact_symbols{
        "CompactCanonicalCCSDEnergyPlan", "CompactCanonicalCCSDSinglesPlan",
        "CompactCanonicalCCSDDoublesPlan"};
    for (std::size_t rank = 0; rank < ccsd.size(); ++rank) {
      autoqc::EmitContractionEquation(cc_output.get(), ccsd[rank],
                                      symbols[rank], full_bindings, &resource);
      autoqc::EmitContractionEquation(
          cc_output.get(), ccsd[rank], compact_symbols[rank], full_bindings,
          &resource, autoqc::WickContractionOutput::kCompact);
    }
    const std::array canonical_roots{&ccsd[0], &ccsd[1], &ccsd[2]};
    autoqc::EmitContractionProgram(
        cc_output.get(),
        autoqc::WickContractionProgram::BuildFactored(canonical_roots,
                                                      &resource),
        "CanonicalCCSDFactoredContractionData", full_bindings, &resource);
    const std::array<std::string_view, 3> restricted_symbols{
        "RestrictedCCSDEnergyPlan", "RestrictedCCSDSinglesPlan",
        "RestrictedCCSDDoublesPlan"};
    const std::array<std::string_view, 3> compact_restricted_symbols{
        "CompactRestrictedCCSDEnergyPlan", "CompactRestrictedCCSDSinglesPlan",
        "CompactRestrictedCCSDDoublesPlan"};
    std::pmr::vector<autoqc::TensorEquation> restricted_equations(&resource);
    restricted_equations.reserve(ccsd.size());
    for (std::size_t rank = 0; rank < ccsd.size(); ++rank) {
      restricted_equations.push_back(
          autoqc::SpinTraceClosedShellCCSD(ccsd[rank], &resource));
      const auto& restricted_cc = restricted_equations.back();
      autoqc::EmitContractionEquation(cc_output.get(), restricted_cc,
                                      restricted_symbols[rank], full_bindings,
                                      &resource);
      autoqc::EmitContractionEquation(
          cc_output.get(), restricted_cc, compact_restricted_symbols[rank],
          full_bindings, &resource, autoqc::WickContractionOutput::kCompact);
      autoqc::msg::println("RCCSD AOT: projection_rank={} terms={}", rank,
                           restricted_cc.Terms().size());
    }
    std::pmr::vector<const autoqc::TensorEquation*> restricted_outputs(
        &resource);
    for (const auto& equation : restricted_equations) {
      restricted_outputs.push_back(&equation);
    }
    const auto restricted_program =
        autoqc::WickContractionProgram::Build(restricted_outputs, &resource);
    autoqc::EmitContractionProgram(cc_output.get(), restricted_program,
                                   "RestrictedCCSDContractionData",
                                   full_bindings, &resource);
    const auto factored_program = autoqc::WickContractionProgram::BuildFactored(
        restricted_outputs, &resource);
    autoqc::EmitContractionProgram(cc_output.get(), factored_program,
                                   "RestrictedCCSDFactoredContractionData",
                                   full_bindings, &resource);
    std::pmr::vector<autoqc::TensorEquation> real_equations(&resource);
    real_equations.reserve(restricted_outputs.size());
    for (const auto* equation : restricted_outputs) {
      real_equations.push_back(
          autoqc::CanonicalRealCoulombIntegrals(*equation, &resource));
    }
    const std::array real_roots{&std::as_const(real_equations)[0],
                                &std::as_const(real_equations)[1],
                                &std::as_const(real_equations)[2]};
    const auto real_program =
        autoqc::WickContractionProgram::BuildFactored(real_roots, &resource);
    autoqc::EmitContractionProgram(cc_output.get(), real_program,
                                   "RestrictedCCSDS8ContractionData",
                                   full_bindings, &resource);
    const auto streamed_doubles = autoqc::CanonicalRealCoulombIntegrals(
        restricted_equations[2], &resource, true);
    const std::array streamed_roots{real_roots[0], real_roots[1],
                                    &streamed_doubles};
    autoqc::EmitContractionProgram(
        cc_output.get(),
        autoqc::WickContractionProgram::BuildFactored(streamed_roots,
                                                      &resource),
        "RestrictedCCSDStreamedContractionData", full_bindings, &resource);
    autoqc::msg::println("RCCSD shared AOT: binary={} original={} hits={}",
                         restricted_program.Stats().binary_steps,
                         restricted_program.Stats().original_binary_steps,
                         restricted_program.Stats().shared_hits);
    std::pmr::vector<std::pmr::vector<autoqc::WickIndex>> u_axes(&resource);
    std::pmr::vector<autoqc::WickTensorUse> u_bindings(&resource);
    u_axes.reserve(61);
    u_bindings.reserve(61);
    for (std::size_t slot = 0; slot < 61; ++slot) {
      const auto description = autoqc::DescribeUnrestrictedCCSDSlot(slot);
      auto& axes =
          u_axes.emplace_back(description.indices.begin(),
                              description.indices.begin() + description.arity);
      u_bindings.push_back({description.tensor, axes});
    }
    // The local and orbital solvers use the same slot order as the Wick graphs.
    const auto emit_slots = [&](std::string_view name,
                                std::span<const autoqc::WickTensorUse> inputs) {
      autoqc::msg::print<0>(
          cc_output.get(),
          "inline constexpr std::array<std::array<std::size_t,3>,{}> {}{{{{\n",
          inputs.size(), name);
      for (const auto& input : inputs) {
        std::size_t virtuals = 0, spins = 0;
        for (auto axis = 0UZ; axis < input.indices.size(); ++axis) {
          const auto& index = input.indices[axis];
          virtuals |= autoqc::as<std::size_t>(index.occupation ==
                                              autoqc::WickOccupation::kVirtual)
                      << axis;
          spins |=
              autoqc::as<std::size_t>(index.spin == autoqc::WickSpin::kBeta)
              << axis;
        }
        autoqc::msg::print<0>(cc_output.get(), "{{{{{},{},{}}}}},\n",
                              input.indices.size(), virtuals, spins);
      }
      autoqc::msg::print<0>(cc_output.get(), "}}}};\n");
    };
    emit_slots("kCanonicalCCSDSlots", full_bindings);
    emit_slots("kUnrestrictedCCSDSlots", u_bindings);
    const auto alpha = autoqc::WickSpin::kAlpha, beta = autoqc::WickSpin::kBeta;
    const std::array<autoqc::WickSpin, 0> energy_spins{};
    const std::array sa{alpha, alpha}, sb{beta, beta};
    const std::array daa{alpha, alpha, alpha, alpha},
        dab{alpha, beta, alpha, beta}, dbb{beta, beta, beta, beta};
    const std::array<std::span<const autoqc::WickSpin>, 6> spin_outputs{
        energy_spins, sa, sb, daa, dab, dbb};
    const std::array<std::string_view, 6> u_symbols{
        "UnrestrictedCCSDEnergyPlan",      "UnrestrictedCCSDSinglesAlphaPlan",
        "UnrestrictedCCSDSinglesBetaPlan", "UnrestrictedCCSDDoublesAAPlan",
        "UnrestrictedCCSDDoublesABPlan",   "UnrestrictedCCSDDoublesBBPlan"};
    const std::array<std::string_view, 6> compact_u_symbols{
        "CompactUnrestrictedCCSDEnergyPlan",
        "CompactUnrestrictedCCSDSinglesAlphaPlan",
        "CompactUnrestrictedCCSDSinglesBetaPlan",
        "CompactUnrestrictedCCSDDoublesAAPlan",
        "CompactUnrestrictedCCSDDoublesABPlan",
        "CompactUnrestrictedCCSDDoublesBBPlan"};
    const std::array<std::string_view, 6> coulomb_u_symbols{
        "CoulombUnrestrictedCCSDEnergyPlan",
        "CoulombUnrestrictedCCSDSinglesAlphaPlan",
        "CoulombUnrestrictedCCSDSinglesBetaPlan",
        "CoulombUnrestrictedCCSDDoublesAAPlan",
        "CoulombUnrestrictedCCSDDoublesABPlan",
        "CoulombUnrestrictedCCSDDoublesBBPlan"};
    std::pmr::vector<autoqc::TensorEquation> u_equations(&resource);
    u_equations.reserve(u_symbols.size());
    std::array<const autoqc::TensorEquation*, u_symbols.size()> u_roots{};
    for (std::size_t projection = 0; projection < u_symbols.size();
         ++projection) {
      const auto rank = spin_outputs[projection].size() / 2;
      const auto& equation =
          u_equations.emplace_back(autoqc::SpinResolveUnrestrictedCCSD(
              ccsd[rank], spin_outputs[projection], &resource,
              std::to_underlying(autoqc::CCTensor::kProjected) + projection));
      u_roots[projection] = &equation;
      autoqc::EmitContractionEquation(cc_output.get(), equation,
                                      u_symbols[projection], u_bindings,
                                      &resource);
      autoqc::EmitContractionEquation(
          cc_output.get(), equation, compact_u_symbols[projection], u_bindings,
          &resource, autoqc::WickContractionOutput::kCompact);
      autoqc::msg::println("UCCSD AOT: projection={} terms={}", projection,
                           equation.Terms().size());
    }
    const auto u_program =
        autoqc::WickContractionProgram::BuildFactored(u_roots, &resource);
    autoqc::EmitContractionProgram(cc_output.get(), u_program,
                                   "UnrestrictedCCSDFactoredContractionData",
                                   u_bindings, &resource);
    autoqc::msg::println("UCCSD shared AOT: binary={} original={}",
                         u_program.Stats().binary_steps,
                         u_program.Stats().original_binary_steps);
    std::pmr::vector<autoqc::TensorEquation> real_u_equations(&resource);
    real_u_equations.reserve(u_equations.size());
    for (std::size_t projection = 0; projection < u_equations.size();
         ++projection) {
      u_roots[projection] = &real_u_equations.emplace_back(
          autoqc::CanonicalRealCoulombIntegrals<
              autoqc::CCIntegralSymmetry::kUnrestrictedCoulomb>(
              u_equations[projection], &resource));
      autoqc::EmitContractionEquation(
          cc_output.get(), *u_roots[projection], coulomb_u_symbols[projection],
          u_bindings, &resource, autoqc::WickContractionOutput::kCompact);
      autoqc::msg::println("UCCSD Coulomb AOT: projection={} terms={}",
                           projection, u_roots[projection]->Terms().size());
    }
    const auto real_u_program =
        autoqc::WickContractionProgram::BuildFactored(u_roots, &resource);
    autoqc::EmitContractionProgram(cc_output.get(), real_u_program,
                                   "UnrestrictedCCSDCoulombContractionData",
                                   u_bindings, &resource);
    const auto ccd = autoqc::MakeCanonicalCCDEquations(&resource);
    const std::array<std::string_view, 2> ccd_symbols{
        "CanonicalCCDEnergyPlan", "CanonicalCCDDoublesPlan"};
    const std::array<std::string_view, 2> rccd_symbols{
        "RestrictedCCDEnergyPlan", "RestrictedCCDDoublesPlan"};
    for (std::size_t p = 0; p < ccd.size(); ++p) {
      autoqc::EmitContractionEquation(cc_output.get(), ccd[p], ccd_symbols[p],
                                      full_bindings, &resource);
      const auto spatial = autoqc::SpinTraceClosedShellCCSD(ccd[p], &resource);
      autoqc::EmitContractionEquation(cc_output.get(), spatial, rccd_symbols[p],
                                      full_bindings, &resource);
    }
    const std::array<std::string_view, 4> uccd_symbols{
        "UnrestrictedCCDEnergyPlan", "UnrestrictedCCDDoublesAAPlan",
        "UnrestrictedCCDDoublesABPlan", "UnrestrictedCCDDoublesBBPlan"};
    constexpr std::array<std::size_t, 4> ccd_spin_outputs{0, 3, 4, 5};
    for (std::size_t p = 0; p < uccd_symbols.size(); ++p) {
      const auto equation = autoqc::SpinResolveUnrestrictedCCSD(
          ccd[p == 0 ? 0 : 1], spin_outputs[ccd_spin_outputs[p]], &resource);
      autoqc::EmitContractionEquation(cc_output.get(), equation,
                                      uccd_symbols[p], u_bindings, &resource);
    }
    autoqc::msg::println("CCD AOT: energy_terms={} doubles_terms={}",
                         ccd[0].Terms().size(), ccd[1].Terms().size());
    autoqc::msg::println(
        "CCSD AOT: energy_terms={} singles_terms={} doubles_terms={} "
        "host_peak_bytes={}",
        ccsd[0].Terms().size(), ccsd[1].Terms().size(), ccsd[2].Terms().size(),
        budget.Stats().peak_bytes);
    const std::string_view cc_footer = "}  // namespace autoqc\n#endif\n";
    autoqc::ArrayRequire(
        autoqc::msg::write(cc_output.get(), cc_footer) == cc_footer.size(),
        autoqc::ArrayErrorCode::kBackend);
    autoqc::ArrayRequire(std::fflush(cc_output.get()) == 0,
                         autoqc::ArrayErrorCode::kBackend);
    autoqc::ArrayRequire(std::fclose(cc_output.release()) == 0,
                         autoqc::ArrayErrorCode::kBackend);
    File orbital_output(std::fopen(argv[3], "wb"), std::fclose);
    autoqc::ArrayRequire(orbital_output != nullptr,
                         autoqc::ArrayErrorCode::kBackend);
    const std::string_view orbital_header =
        "// Generated current-orbital reference operators; do not edit.\n"
        "#ifndef AUTOQC_GENERATED_ORBITAL_KERNELS_HPP\n#define "
        "AUTOQC_GENERATED_ORBITAL_KERNELS_HPP\n"
        "#include <algorithm>\n#include <array>\n#include <cstddef>\n#include "
        "<span>\n#include <type_traits>\n"
        "#include \"utils/cast.hpp\"\n#include "
        "\"utils/einsum_response.hpp\"\nnamespace autoqc {\n";
    autoqc::ArrayRequire(
        autoqc::msg::write(orbital_output.get(), orbital_header) ==
            orbital_header.size(),
        autoqc::ArrayErrorCode::kBackend);
    const auto tensor = [](autoqc::CorrelatedOrbitalTensor t) {
      return std::to_underlying(t);
    };
    const auto mu = autoqc::WickIndex{0, 1, autoqc::WickOccupation::kOccupied},
               nu = autoqc::WickIndex{1, 1, autoqc::WickOccupation::kOccupied},
               p = autoqc::WickIndex{2, 2, autoqc::WickOccupation::kVirtual},
               q = autoqc::WickIndex{3, 2, autoqc::WickOccupation::kVirtual};
    const std::array core_axes{mu, nu}, c_axes{mu, p}, matrix_axes{p, q};
    const std::array occupation_axes{p};
    const std::array g_axes{p, q, p, q};
    const std::array<autoqc::WickTensorUse, 2> one_body_ports{
        {{tensor(autoqc::CorrelatedOrbitalTensor::kCore), core_axes},
         {tensor(autoqc::CorrelatedOrbitalTensor::kCoefficients), c_axes}}};
    autoqc::EmitContractionEquation(
        orbital_output.get(), autoqc::MakeCorrelatedOneBodyEquation(&resource),
        "CorrelatedOneBodyPlan", one_body_ports, &resource);
    const std::array<autoqc::WickTensorUse, 5> fock_ports{
        {{tensor(autoqc::CorrelatedOrbitalTensor::kOneBody), matrix_axes},
         {tensor(autoqc::CorrelatedOrbitalTensor::kCoulomb), g_axes},
         {tensor(autoqc::CorrelatedOrbitalTensor::kOccupation),
          occupation_axes},
         {tensor(autoqc::CorrelatedOrbitalTensor::kOppositeCoulomb), g_axes},
         {tensor(autoqc::CorrelatedOrbitalTensor::kOppositeOccupation),
          occupation_axes}}};
    const std::array<std::string_view, 3> fock_symbols{
        "CorrelatedSpinFockPlan", "CorrelatedClosedFockPlan",
        "CorrelatedCollinearFockPlan"};
    for (std::size_t f = 0; f < fock_symbols.size(); ++f) {
      const auto kind = autoqc::as<autoqc::CorrelatedFockKind>(f);
      autoqc::EmitContractionEquation(
          orbital_output.get(),
          autoqc::MakeCorrelatedFockEquation(kind, &resource), fock_symbols[f],
          std::span(fock_ports).first(f == 2 ? 5 : 3), &resource);
    }
    const std::array<autoqc::WickTensorUse, 4> reference_ports{
        {{tensor(autoqc::CorrelatedOrbitalTensor::kClassical), {}},
         {tensor(autoqc::CorrelatedOrbitalTensor::kOneBody), matrix_axes},
         {tensor(autoqc::CorrelatedOrbitalTensor::kFock), matrix_axes},
         {tensor(autoqc::CorrelatedOrbitalTensor::kOccupation),
          occupation_axes}}};
    autoqc::EmitContractionEquation(
        orbital_output.get(),
        autoqc::MakeCorrelatedReferenceEnergyEquation(&resource),
        "CorrelatedReferenceEnergyPlan", reference_ports, &resource);
    const std::string_view orbital_footer = "}  // namespace autoqc\n#endif\n";
    autoqc::ArrayRequire(
        autoqc::msg::write(orbital_output.get(), orbital_footer) ==
                orbital_footer.size() &&
            std::fflush(orbital_output.get()) == 0,
        autoqc::ArrayErrorCode::kBackend);
    autoqc::ArrayRequire(std::fclose(orbital_output.release()) == 0,
                         autoqc::ArrayErrorCode::kBackend);
    autoqc::msg::println(
        "MP2 AOT: energy_terms={} residual_terms={} host_peak_bytes={}",
        equations[0].Terms().size(), equations[1].Terms().size(),
        budget.Stats().peak_bytes);
    return 0;
  } catch (const std::exception& error) {
    for (const auto part :
         {std::string_view("Wick code generation failed: "),
          std::string_view(error.what()), std::string_view("\n")}) {
      if (autoqc::msg::write(stderr, part) != part.size()) {
        break;
      }
    }
    return 1;
  } catch (...) {
    return 1;
  }
}
