#ifndef AUTOQC_CC_EQUATIONS_HPP
#define AUTOQC_CC_EQUATIONS_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "wick/graph.hpp"
#include "wick/scalar.hpp"
#include "wick/wick.hpp"

namespace autoqc {

enum class CCParticleTensor : std::uint8_t {
  kInteraction,
  kDoubles,
  kFock,
  kIntermediate
};

// An unprojected CC building block, not a complete doubles residual:
// Y_ijab = (1/2) sum_cd W_abcd t_ijcd + sum_c f_ac t_ijcb.
// Raw full-index values carry no implicit pair weights. W and t may each be
// antisymmetric, but this partial expression does not authorize packed output.
inline TensorEquation MakeCCParticleLadderEquation(
    std::pmr::memory_resource* resource) {
  const WickIndex i{0, 1, WickOccupation::kOccupied};
  const WickIndex j{1, 1, WickOccupation::kOccupied};
  const WickIndex a{2, 2, WickOccupation::kVirtual};
  const WickIndex b{3, 2, WickOccupation::kVirtual};
  const WickIndex c{4, 2, WickOccupation::kVirtual};
  const WickIndex d{5, 2, WickOccupation::kVirtual};
  const std::array interaction{a, b, c, d}, doubles{i, j, c, d},
      fock_doubles{i, j, c, b}, output{i, j, a, b};
  const std::array fock{a, c};
  const auto id = [](CCParticleTensor tensor) {
    return std::to_underlying(tensor);
  };
  std::array<WickTerm, 2> terms{WickTerm(resource), WickTerm(resource)};
  terms[0].coefficient = {WickRational{1, 2}, WickRational{}};
  terms[0].tensors = {{id(CCParticleTensor::kInteraction), interaction},
                      {id(CCParticleTensor::kDoubles), doubles}};
  terms[0].summed_indices = {c, d};
  terms[1].tensors = {{id(CCParticleTensor::kFock), fock},
                      {id(CCParticleTensor::kDoubles), fock_doubles}};
  terms[1].summed_indices = {c};
  return TensorEquation::FromExpression(
      terms, {id(CCParticleTensor::kIntermediate), output}, resource);
}

// Full-index, normal-ordered, general-spin-orbital CC. Category prefixes keep
// dynamic excitation ranks independent of integral occupation-block IDs.
enum class CCTensor : std::uint64_t {
  kCluster = 0x1000000000000000ULL,
  kFock = 0x2000000000000000ULL,
  kInteraction = 0x3000000000000000ULL,
  kProjected = 0x4000000000000000ULL
};
constexpr std::uint64_t CCClusterTensor(std::size_t rank) {
  ArrayRequire(rank > 0 && rank < std::to_underlying(CCTensor::kCluster),
               ArrayErrorCode::kOverflow);
  return std::to_underlying(CCTensor::kCluster) + rank;
}
constexpr WickIndex CCOrbitalIndex(std::uint64_t label, bool occupied) {
  return {label, occupied ? 1UZ : 2UZ,
          occupied ? WickOccupation::kOccupied : WickOccupation::kVirtual};
}

// Connected-cluster theorem: <P (H_N exp(T))_connected>. H is normal ordered,
// T contains only occupied->virtual pure excitations and mutually commutes.
// Every T vertex must contract directly to H; its <=4 annihilation arms bound
// the exponential at four vertices, independently of excitation rank. This
// identity does not authorize an unproved spin-free ROCC or UnitaryCC Ansatz.
inline TensorEquation MakeCanonicalCCEquation(
    std::span<const std::size_t> excitation_ranks, std::size_t projection_rank,
    std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  ArrayRequire(!excitation_ranks.empty(), ArrayErrorCode::kExpression);
  for (std::size_t n = 0; n < excitation_ranks.size(); ++n) {
    (void)CCClusterTensor(excitation_ranks[n]);
    ArrayRequire(
        std::ranges::find(excitation_ranks.first(n), excitation_ranks[n]) ==
            excitation_ranks.first(n).end(),
        ArrayErrorCode::kExpression);
  }
  std::pmr::vector<WickIndex> output(resource);
  ArrayRequire(projection_rank < std::to_underlying(CCTensor::kCluster),
               ArrayErrorCode::kOverflow);
  const auto external = ArrayMultiply(projection_rank, 2);
  output.reserve(external);
  for (std::size_t p = 0; p < external; ++p) {
    output.push_back(CCOrbitalIndex(p, p < projection_rank));
  }
  return TensorEquation::Generate(
      {std::to_underlying(CCTensor::kProjected) +
           static_cast<std::uint64_t>(projection_rank),
       output},
      resource, [&](auto emit) {
        for (std::size_t body : {1UZ, 2UZ}) {
          const auto arity = 2 * body;
          for (std::size_t block = 0; block < (1UZ << arity); ++block) {
            std::pmr::vector<WickFermion> root(resource);
            std::pmr::vector<WickIndex> h_indices(resource);
            h_indices.reserve(arity);
            for (std::size_t p = 0; p < arity; ++p) {
              h_indices.push_back(
                  CCOrbitalIndex(external + p, (block & (1UZ << p)) == 0));
            }
            for (std::size_t p = 0; p < body; ++p) {
              root.push_back({h_indices[p], WickOperator::kCreation});
            }
            for (std::size_t p = arity; p-- > body;) {
              root.push_back({h_indices[p], WickOperator::kAnnihilation});
            }
            // Normal ordering the braces permutes arms without contracting
            // within H. The supplied f is already the reference Fock matrix.
            int root_sign = 1;
            for (std::size_t p = 1; p < root.size(); ++p) {
              for (auto q = p; q > 0 && root[q].IsQuasiparticleCreator() &&
                               !root[q - 1].IsQuasiparticleCreator();
                   --q) {
                std::swap(root[q], root[q - 1]);
                root_sign = -root_sign;
              }
            }
            const auto creators = static_cast<std::size_t>(
                std::ranges::count_if(root, [](const auto& op) {
                  return op.IsQuasiparticleCreator();
                }));
            const auto annihilators = arity - creators;
            const auto available = ArraySizeAdd(projection_rank, body);
            if (creators > available) {
              continue;
            }
            const auto total_rank = available - creators;
            std::pmr::vector<std::size_t> ranks(resource);
            const auto expand = [&](auto&& self, std::size_t remaining,
                                    WickRational exponential) -> void {
              if (remaining) {
                if (ranks.size() == annihilators) {
                  return;
                }
                for (const auto rank : excitation_ranks) {
                  if (rank > remaining) {
                    continue;
                  }
                  ranks.push_back(rank);
                  self(self, remaining - rank,
                       exponential / WickRational(static_cast<std::int64_t>(
                                         ranks.size())));
                  ranks.pop_back();
                }
                return;
              }
              WickTerm term(resource);
              term.coefficient = {
                  exponential * WickRational(root_sign, body == 2 ? 4 : 1),
                  WickRational{}};
              std::pmr::vector<WickIndex> indices(resource);
              indices.reserve(
                  ArraySizeAdd(arity, ArrayMultiply(total_rank, 2)));
              indices.insert(indices.end(), h_indices.begin(), h_indices.end());
              const auto h_id =
                  std::to_underlying(body == 1 ? CCTensor::kFock
                                               : CCTensor::kInteraction) +
                  block;
              const bool independent_pairs =
                  body == 2 && WickSameDomain(h_indices[0], h_indices[1]) &&
                  WickSameDomain(h_indices[2], h_indices[3]);
              term.tensors.push_back(
                  {h_id, std::span<const WickIndex>(indices).first(arity),
                   false, independent_pairs ? 2UZ : 0UZ});
              std::pmr::vector<WickFermion> word(resource);
              for (std::size_t p = 0; p < projection_rank; ++p) {
                word.push_back({output[p], WickOperator::kCreation});
              }
              for (std::size_t p = external; p-- > projection_rank;) {
                word.push_back({output[p], WickOperator::kAnnihilation});
              }
              word.insert(word.end(), root.begin(), root.end());
              std::pmr::vector<std::size_t> owners(word.size(), 0, resource);
              for (std::size_t vertex = 0; vertex < ranks.size(); ++vertex) {
                const auto rank = ranks[vertex], start = indices.size();
                for (std::size_t p = 0; p < 2 * rank; ++p) {
                  indices.push_back(
                      CCOrbitalIndex(external + indices.size(), p < rank));
                }
                const auto axes = std::span<const WickIndex>(indices).subspan(
                    start, 2 * rank);
                term.tensors.push_back(
                    {CCClusterTensor(rank), axes, false, rank});
                for (std::size_t p = 1; p <= rank; ++p) {
                  const auto factor =
                      WickRational(static_cast<std::int64_t>(p));
                  term.coefficient.real =
                      term.coefficient.real / factor / factor;
                }
                for (std::size_t p = rank; p < 2 * rank; ++p) {
                  word.push_back({axes[p], WickOperator::kCreation});
                  owners.push_back(vertex + 1);
                }
                for (std::size_t p = rank; p-- > 0;) {
                  word.push_back({axes[p], WickOperator::kAnnihilation});
                  owners.push_back(vertex + 1);
                }
              }
              term.summed_indices.assign(indices.begin(), indices.end());
              std::pmr::vector<std::uint8_t> used(word.size(), 0, resource);
              std::pmr::vector<std::size_t> connected(ranks.size(), 0,
                                                      resource);
              const auto coefficient = term.coefficient;
              const auto contract = [&](std::size_t a, std::size_t b, int sign,
                                        WickExactScalar weight, auto next) {
                std::size_t equivalent = 1;
                if (owners[b] != 0) {
                  equivalent = 0;
                  auto first = b;
                  for (std::size_t r = external + arity; r < word.size(); ++r) {
                    if (!used[r] && owners[r] == owners[b] &&
                        word[r].kind == word[b].kind &&
                        WickSameDomain(word[r].index, word[b].index)) {
                      first = std::min(first, r);
                      ++equivalent;
                    }
                  }
                  if (first != b) {
                    return;
                  }
                }
                // Permuting unpaired legs of one T antisymmetric group has
                // cancelling CAR/tensor parities. Keep one exact orbit weight,
                // for both H connections and the remaining external legs.
                const WickExactScalar factor{
                    WickRational(static_cast<std::int64_t>(equivalent)),
                    WickRational{}};
                for (std::size_t p = a + 1; p < b; ++p) {
                  if (!used[p]) {
                    sign = -sign;
                  }
                }
                used[a] = used[b] = 1;
                term.deltas.push_back({word[a].index, word[b].index});
                next(sign, weight * factor);
                term.deltas.pop_back();
                used[a] = used[b] = 0;
              };
              const auto project = [&](auto&& again, std::size_t p, int sign,
                                       WickExactScalar weight) -> void {
                if (p == external) {
                  term.coefficient = sign == 1 ? weight : -weight;
                  emit(term);
                  return;
                }
                for (std::size_t q = external; q < word.size(); ++q) {
                  if (!used[q] && WickCanContract(word[p], word[q])) {
                    contract(p, q, sign, weight,
                             [&](int next_sign, WickExactScalar next_weight) {
                               again(again, p + 1, next_sign, next_weight);
                             });
                  }
                }
              };
              const auto connect = [&](auto&& again, std::size_t arm, int sign,
                                       WickExactScalar weight) -> void {
                if (arm == annihilators) {
                  if (std::ranges::all_of(
                          connected, [](auto count) { return count > 0; })) {
                    project(project, 0, sign, weight);
                  }
                  return;
                }
                const auto p = external + creators + arm;
                for (std::size_t q = external + arity; q < word.size(); ++q) {
                  if (!used[q] && WickCanContract(word[p], word[q])) {
                    ++connected[owners[q] - 1];
                    contract(p, q, sign, weight,
                             [&](int next_sign, WickExactScalar next_weight) {
                               again(again, arm + 1, next_sign, next_weight);
                             });
                    --connected[owners[q] - 1];
                  }
                }
              };
              connect(connect, 0, 1, coefficient);
            };
            expand(expand, total_rank, WickRational(1));
          }
        }
      });
}

inline std::array<TensorEquation, 3> MakeCanonicalCCSDEquations(
    std::pmr::memory_resource* resource) {
  const std::array ranks{1UZ, 2UZ};
  return {MakeCanonicalCCEquation(ranks, 0, resource),
          MakeCanonicalCCEquation(ranks, 1, resource),
          MakeCanonicalCCEquation(ranks, 2, resource)};
}

inline std::array<TensorEquation, 2> MakeCanonicalCCDEquations(
    std::pmr::memory_resource* resource) {
  const std::array ranks{2UZ};
  return {MakeCanonicalCCEquation(ranks, 0, resource),
          MakeCanonicalCCEquation(ranks, 2, resource)};
}

// RHF spin trace: singles choose alpha, doubles choose alpha/beta ->
// alpha/beta. t_so = delta_ia delta_jb t_ijab - delta_ib delta_ja t_ijba. This
// preserves the spatial joint-pair relation; it never assigns independent
// antisymmetry.
inline TensorEquation SpinTraceClosedShellCCSD(
    const TensorEquation& equation, std::pmr::memory_resource* resource) {
  const auto output = equation.Output();
  ArrayRequire(output.indices.size() == 0 || output.indices.size() == 2 ||
                   output.indices.size() == 4,
               ArrayErrorCode::kExpression);
  for (std::size_t axis = 0; axis < output.indices.size(); ++axis) {
    ArrayRequire(
        output.indices[axis].spin == WickSpin::kGeneral &&
            output.indices[axis].occupation == (axis < output.indices.size() / 2
                                                    ? WickOccupation::kOccupied
                                                    : WickOccupation::kVirtual),
        ArrayErrorCode::kExpression);
  }
  return TensorEquation::Generate(output, resource, [&](auto emit) {
    for (const auto& source : equation.Terms()) {
      for (const auto& input : source.Inputs()) {
        for (const auto& index : input.indices) {
          ArrayRequire(index.spin == WickSpin::kGeneral,
                       ArrayErrorCode::kExpression);
        }
      }
      ArrayRequire(source.DimensionFactors().empty() &&
                       source.OutputConstraints().empty(),
                   ArrayErrorCode::kExpression);
      std::pmr::vector<WickIndex> labels(output.indices.begin(),
                                         output.indices.end(), resource);
      std::size_t axis_count = 0;
      for (const auto& input : source.Inputs()) {
        axis_count = ArraySizeAdd(axis_count, input.indices.size());
        for (const auto& index : input.indices) {
          if (std::ranges::find(labels, index) == labels.end()) {
            labels.push_back(index);
          }
        }
      }
      const auto at = [&](const WickIndex& index) {
        return static_cast<std::size_t>(std::ranges::find(labels, index) -
                                        labels.begin());
      };
      const auto root = [](const auto& parents, std::size_t p) {
        while (parents[p] != p) {
          p = parents[p];
        }
        return p;
      };
      std::pmr::vector<std::size_t> parents(labels.size(), resource);
      std::iota(parents.begin(), parents.end(), 0);
      std::pmr::vector<WickIndex> storage(resource);
      storage.reserve(axis_count);
      WickTerm term(resource);
      term.summed_indices.assign(source.ReductionIndices().begin(),
                                 source.ReductionIndices().end());
      const auto trace = [&](auto&& self, std::size_t operand,
                             const auto& current,
                             WickExactScalar coefficient) -> void {
        if (operand == source.Inputs().size()) {
          std::pmr::vector<std::int8_t> spin(labels.size(), -1, resource);
          for (std::size_t axis = 0; axis < output.indices.size(); ++axis) {
            const auto component = root(current, at(output.indices[axis]));
            const auto fixed = static_cast<std::int8_t>(
                output.indices.size() == 4 ? axis % 2 : 0);
            if (spin[component] != -1 && spin[component] != fixed) {
              return;
            }
            spin[component] = fixed;
          }
          for (std::size_t p = 0; p < labels.size(); ++p) {
            if (root(current, p) == p && spin[p] == -1) {
              coefficient = coefficient *
                            WickExactScalar{WickRational(2), WickRational{}};
            }
          }
          term.coefficient = coefficient;
          emit(term);
          return;
        }
        const auto& input = source.Inputs()[operand];
        const auto category = input.tensor & 0xf000000000000000ULL;
        const auto rank = input.tensor - std::to_underlying(CCTensor::kCluster);
        const bool interaction =
            category == std::to_underlying(CCTensor::kInteraction);
        const bool doubles =
            category == std::to_underlying(CCTensor::kCluster) && rank == 2;
        const bool pair = interaction || doubles;
        ArrayRequire(
            (pair && input.indices.size() == 4) ||
                (input.indices.size() == 2 &&
                 (category == std::to_underlying(CCTensor::kFock) ||
                  (category == std::to_underlying(CCTensor::kCluster) &&
                   rank == 1))),
            ArrayErrorCode::kExpression);
        for (std::size_t exchange = 0; exchange < (pair ? 2UZ : 1UZ);
             ++exchange) {
          std::pmr::vector<std::size_t> next(current.begin(), current.end(),
                                             resource);
          const auto join = [&](std::size_t a, std::size_t b) {
            next[root(next, at(input.indices[b]))] =
                root(next, at(input.indices[a]));
          };
          if (pair) {
            join(0, exchange ? 3 : 2);
            join(1, exchange ? 2 : 3);
          } else {
            join(0, 1);
          }
          const auto begin = storage.size();
          if (interaction) {
            storage.insert(storage.end(),
                           {input.indices[0], input.indices[exchange ? 3 : 2],
                            input.indices[1], input.indices[exchange ? 2 : 3]});
          } else if (doubles && exchange) {
            storage.insert(storage.end(), {input.indices[0], input.indices[1],
                                           input.indices[3], input.indices[2]});
          } else {
            storage.insert(storage.end(), input.indices.begin(),
                           input.indices.end());
          }
          const auto axes = std::span<const WickIndex>(storage).subspan(
              begin, input.indices.size());
          auto tensor = input.tensor;
          if (interaction) {
            tensor = std::to_underlying(CCTensor::kInteraction);
            for (std::size_t axis = 0; axis < axes.size(); ++axis) {
              if (axes[axis].occupation == WickOccupation::kVirtual) {
                tensor += 1UZ << axis;
              }
            }
          }
          term.tensors.push_back({tensor, axes, input.conjugates, 0});
          self(self, operand + 1, next, exchange ? -coefficient : coefficient);
          term.tensors.pop_back();
          storage.resize(begin);
        }
      };
      trace(trace, 0, parents, source.Coefficient());
    }
  });
}

enum class CCSpinBlock : std::uint8_t { kAlpha, kAlphaBeta, kBeta };

// Host-only PSA spin-coupling algebra. Columns are independent raw generators
// E/k! in lexicographic pairing order; duals are actual bra operators M^-1 B†.
// The SD numerical layout uses its separately documented raw-pair scaling.
struct PSACouplingBasis {
  explicit PSACouplingBasis(std::pmr::memory_resource* resource)
      : primal(CheckedResource(resource)), dual(resource), metric(resource) {}
  PSACouplingBasis(const PSACouplingBasis&) = delete;
  PSACouplingBasis& operator=(const PSACouplingBasis&) = delete;
  PSACouplingBasis(PSACouplingBasis&&) = default;
  PSACouplingBasis& operator=(PSACouplingBasis&&) = delete;
  ~PSACouplingBasis() = default;
  std::pmr::vector<WickExpression> primal, dual;
  std::pmr::vector<WickRational> metric;

 private:
  static std::pmr::memory_resource* CheckedResource(
      std::pmr::memory_resource* resource) {
    ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
    return resource;
  }
};

// domains = D/O/V scientific space identities. Labels describe one canonical
// spatial multiset; open holes are alpha, open particles beta. This is build
// algebra over spin words, never a numerical CI/determinant-space solver.
inline PSACouplingBasis MakePSACouplingBasis(
    std::span<const WickIndex> holes, std::span<const WickIndex> particles,
    const std::array<std::uint64_t, 3>& domains,
    std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  ArrayRequire(!holes.empty() && holes.size() == particles.size(),
               ArrayErrorCode::kShape);
  ArrayRequire(domains[0] != domains[1] && domains[0] != domains[2] &&
                   domains[1] != domains[2],
               ArrayErrorCode::kLayout);
  const auto rank = holes.size();
  (void)ArrayMultiply(rank, 2);
  ArrayRequire(rank <= static_cast<std::uint64_t>(
                           std::numeric_limits<std::int64_t>::max()),
               ArrayErrorCode::kOverflow);
  const auto spatial_less = [](const WickIndex& a, const WickIndex& b) {
    return a.space < b.space || (a.space == b.space && a.label < b.label);
  };
  for (std::size_t kind = 0; kind < 2; ++kind) {
    const auto indices = kind ? particles : holes;
    ArrayRequire(std::ranges::is_sorted(indices, spatial_less),
                 ArrayErrorCode::kLayout);
    for (const auto& index : indices) {
      ArrayRequire(index.spin == WickSpin::kGeneral &&
                       index.occupation == (kind ? WickOccupation::kVirtual
                                                 : WickOccupation::kOccupied) &&
                       (index.space == domains[1] ||
                        index.space == domains[kind ? 2 : 0]),
                   ArrayErrorCode::kLayout);
    }
  }
  std::size_t active = 0;
  for (auto indices : {holes, particles}) {
    std::size_t repeated = 0;
    for (std::size_t p = 0; p < indices.size(); ++p) {
      const bool open = indices[p].space == domains[1];
      active += open;
      repeated = p && indices[p] == indices[p - 1] ? repeated + 1 : 1;
      if (repeated > (open ? 1UZ : 2UZ)) {
        return PSACouplingBasis(resource);
      }
    }
  }
  if (active > rank) {
    return PSACouplingBasis(resource);
  }
  WickRational normalization(1);
  for (std::size_t k = 1; k <= rank; ++k) {
    normalization = normalization / WickRational(static_cast<std::int64_t>(k));
  }
  std::pmr::vector<WickExpression> candidates(resource);
  std::pmr::vector<std::pmr::vector<WickFermion>> words(resource);
  std::pmr::vector<WickIndex> ordered_particles(particles.begin(),
                                                particles.end(), resource);
  do {
    WickExpression generator(resource);
    std::pmr::vector<WickFermion> creators(rank, resource),
        annihilators(rank, resource);
    const auto assign = [&](auto&& self, std::size_t at) -> void {
      if (at == rank) {
        WickTerm term(resource);
        term.coefficient = {normalization, WickRational{}};
        term.operators.insert(term.operators.end(), creators.begin(),
                              creators.end());
        term.operators.insert(term.operators.end(), annihilators.rbegin(),
                              annihilators.rend());
        auto canonical = WickNormalOrder(term, resource);
        for (auto& entry : canonical) {
          ArrayRequire(entry.deltas.empty(), ArrayErrorCode::kExpression);
          WickMergeTerm(std::move(entry), generator);
        }
        return;
      }
      const auto hole = holes[at], particle = ordered_particles[at];
      for (auto spin : {WickSpin::kAlpha, WickSpin::kBeta}) {
        if ((hole.space == domains[1] && spin != WickSpin::kAlpha) ||
            (particle.space == domains[1] && spin != WickSpin::kBeta)) {
          continue;
        }
        auto h = hole, p = particle;
        h.spin = p.spin = spin;
        bool duplicate = false;
        for (std::size_t i = 0; i < at; ++i) {
          duplicate |= annihilators[i].index == h || creators[i].index == p;
        }
        if (duplicate) {
          continue;
        }
        creators[at] = {p, WickOperator::kCreation};
        annihilators[at] = {h, WickOperator::kAnnihilation};
        self(self, at + 1);
      }
    };
    assign(assign, 0);
    auto nonzero = WickRemoveZeroTerms(std::move(generator));
    if (nonzero.empty()) {
      continue;
    }
    for (const auto& term : nonzero) {
      if (std::ranges::none_of(words, [&](const auto& word) {
            return std::ranges::equal(word, term.operators);
          })) {
        words.emplace_back(term.operators.begin(), term.operators.end());
      }
    }
    candidates.push_back(std::move(nonzero));
  } while (
      std::ranges::next_permutation(ordered_particles, spatial_less).found);
  std::ranges::sort(words);
  const auto width = words.size();
  PSACouplingBasis result(resource);
  std::pmr::vector<WickRational> echelon(resource), selected(resource),
      row(width, WickRational{}, resource),
      original(width, WickRational{}, resource);
  std::pmr::vector<std::size_t> pivots(resource);
  for (auto& generator : candidates) {
    std::ranges::fill(row, WickRational{});
    for (const auto& term : generator) {
      const auto found = std::ranges::lower_bound(words, term.operators);
      ArrayRequire(found != words.end() &&
                       std::ranges::equal(*found, term.operators) &&
                       term.coefficient.imaginary == WickRational{},
                   ArrayErrorCode::kExpression);
      row[static_cast<std::size_t>(found - words.begin())] =
          term.coefficient.real;
    }
    std::ranges::copy(row, original.begin());
    for (std::size_t i = 0; i < pivots.size(); ++i) {
      const auto factor = row[pivots[i]];
      if (factor == WickRational{}) {
        continue;
      }
      for (std::size_t j = 0; j < width; ++j) {
        row[j] = row[j] - factor * echelon[i * width + j];
      }
    }
    const auto pivot = std::ranges::find_if(
        row, [](auto value) { return value != WickRational{}; });
    if (pivot == row.end()) {
      continue;
    }
    const auto position = static_cast<std::size_t>(pivot - row.begin());
    const auto scale = *pivot;
    for (auto& value : row) {
      value = value / scale;
    }
    (void)ArraySizeAdd(echelon.size(), width);
    echelon.insert(echelon.end(), row.begin(), row.end());
    selected.insert(selected.end(), original.begin(), original.end());
    pivots.push_back(position);
    result.primal.push_back(std::move(generator));
  }
  const auto size = result.primal.size();
  result.metric.resize(ArrayMultiply(size, size));
  const auto columns = ArrayMultiply(size, 2);
  std::pmr::vector<WickRational> inverse(ArrayMultiply(size, columns),
                                         WickRational{}, resource);
  for (std::size_t i = 0; i < size; ++i) {
    for (std::size_t j = 0; j < size; ++j) {
      WickRational value;
      for (std::size_t k = 0; k < width; ++k) {
        value = value + selected[i * width + k] * selected[j * width + k];
      }
      result.metric[i * size + j] = inverse[i * columns + j] = value;
    }
    inverse[i * columns + size + i] = WickRational(1);
  }
  for (std::size_t p = 0; p < size; ++p) {
    const auto diagonal = inverse[p * columns + p];
    ArrayRequire(diagonal != WickRational{}, ArrayErrorCode::kNumeric);
    for (std::size_t j = 0; j < columns; ++j) {
      inverse[p * columns + j] = inverse[p * columns + j] / diagonal;
    }
    for (std::size_t i = 0; i < size; ++i) {
      if (i == p) {
        continue;
      }
      const auto factor = inverse[i * columns + p];
      if (factor == WickRational{}) {
        continue;
      }
      for (std::size_t j = 0; j < columns; ++j) {
        inverse[i * columns + j] =
            inverse[i * columns + j] - factor * inverse[p * columns + j];
      }
    }
  }
  for (std::size_t i = 0; i < size; ++i) {
    WickExpression projection(resource);
    for (std::size_t j = 0; j < size; ++j) {
      const WickExactScalar scale{inverse[i * columns + size + j],
                                  WickRational{}};
      if (scale == WickExactScalar{}) {
        continue;
      }
      for (const auto& term : result.primal[j]) {
        auto adjoint = term.Adjoint(resource);
        adjoint.coefficient = scale * adjoint.coefficient;
        WickMergeTerm(std::move(adjoint), projection);
      }
    }
    result.dual.push_back(WickRemoveZeroTerms(std::move(projection)));
  }
  return result;
}

constexpr std::uint64_t UnrestrictedCCTensor(std::uint64_t tensor,
                                             CCSpinBlock spin) {
  ArrayRequire(spin <= CCSpinBlock::kBeta, ArrayErrorCode::kExpression);
  const auto offset = std::uint64_t{32} * std::to_underlying(spin);
  ArrayRequire(tensor <= std::numeric_limits<std::uint64_t>::max() - offset,
               ArrayErrorCode::kOverflow);
  return tensor + offset;
}

struct UnrestrictedCCSDSlot {
  std::uint64_t tensor;
  std::array<WickIndex, 4> indices{};
  std::size_t arity;
};

// Fixed numerical ABI: 8 f, 48 chemists-g, 2 t1 and 3 t2 blocks.
inline UnrestrictedCCSDSlot DescribeUnrestrictedCCSDSlot(std::size_t slot) {
  ArrayRequire(slot < 61, ArrayErrorCode::kBounds);
  const auto arity = slot < 8 || (slot >= 56 && slot < 58) ? 2UZ : 4UZ;
  const auto group = slot < 8    ? slot / 4
                     : slot < 56 ? (slot - 8) / 16
                     : slot < 58 ? 2 * (slot - 56)
                                 : slot - 58;
  const auto spin = static_cast<CCSpinBlock>(slot < 8 ? 2 * group : group);
  const auto block = slot < 8 ? slot % 4 : (slot - 8) % 16;
  const auto category = slot < 8 ? CCTensor::kFock : CCTensor::kInteraction;
  UnrestrictedCCSDSlot result{
      UnrestrictedCCTensor(slot < 56 ? std::to_underlying(category) + block
                                     : CCClusterTensor(arity / 2),
                           spin),
      {},
      arity};
  for (std::size_t axis = 0; axis < arity; ++axis) {
    result.indices[axis] = CCOrbitalIndex(
        axis, slot < 56 ? !(block & (1UZ << axis)) : axis < arity / 2);
    const bool beta =
        spin == CCSpinBlock::kBeta ||
        (spin == CCSpinBlock::kAlphaBeta && (slot < 56 ? axis >= 2 : axis % 2));
    result.indices[axis].spin = beta ? WickSpin::kBeta : WickSpin::kAlpha;
  }
  return result;
}

// Resolve collinear scalar spins on the host. Unlike RHF tracing, aa/bb t2
// are already antisymmetric; only the mixed block needs spin-order signs.
inline TensorEquation SpinResolveUnrestrictedCCSD(
    const TensorEquation& equation, std::span<const WickSpin> output_spins,
    std::pmr::memory_resource* resource, std::uint64_t output_tensor = 0) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  const auto original = equation.Output();
  ArrayRequire(output_spins.size() == original.indices.size() &&
                   (output_spins.empty() || output_spins.size() == 2 ||
                    output_spins.size() == 4),
               ArrayErrorCode::kExpression);
  std::pmr::vector<WickIndex> output(original.indices.begin(),
                                     original.indices.end(), resource);
  for (std::size_t p = 0; p < output.size(); ++p) {
    ArrayRequire(output[p].spin == WickSpin::kGeneral &&
                     (output_spins[p] == WickSpin::kAlpha ||
                      output_spins[p] == WickSpin::kBeta),
                 ArrayErrorCode::kExpression);
    output[p].spin = output_spins[p];
  }
  return TensorEquation::Generate(
      {output_tensor ? output_tensor : original.tensor, output}, resource,
      [&](auto emit) {
        for (const auto& source : equation.Terms()) {
          ArrayRequire(source.DimensionFactors().empty() &&
                           source.OutputConstraints().empty(),
                       ArrayErrorCode::kExpression);
          std::pmr::vector<WickIndex> labels(original.indices.begin(),
                                             original.indices.end(), resource);
          std::size_t axis_count = 0;
          for (const auto& input : source.Inputs()) {
            axis_count = ArraySizeAdd(axis_count, input.indices.size());
            for (const auto& index : input.indices) {
              ArrayRequire(index.spin == WickSpin::kGeneral,
                           ArrayErrorCode::kExpression);
              if (std::ranges::find(labels, index) == labels.end()) {
                labels.push_back(index);
              }
            }
          }
          const auto at = [&](WickIndex index) {
            const auto found = std::ranges::find(labels, index);
            ArrayRequire(found != labels.end(), ArrayErrorCode::kExpression);
            return static_cast<std::size_t>(found - labels.begin());
          };
          const auto root = [](const auto& parents, std::size_t p) {
            while (parents[p] != p) {
              p = parents[p];
            }
            return p;
          };
          std::pmr::vector<std::size_t> parents(labels.size(), resource);
          std::iota(parents.begin(), parents.end(), 0);
          std::pmr::vector<bool> exchanges(source.Inputs().size(), false,
                                           resource);
          const auto resolve = [&](auto&& self, std::size_t operand,
                                   const auto& current,
                                   WickExactScalar coefficient) -> void {
            if (operand < source.Inputs().size()) {
              const auto& input = source.Inputs()[operand];
              const auto category = input.tensor & 0xf000000000000000ULL;
              const bool interaction =
                  category == std::to_underlying(CCTensor::kInteraction);
              const bool fock = category == std::to_underlying(CCTensor::kFock);
              ArrayRequire(
                  (interaction && input.indices.size() == 4) ||
                      (fock && input.indices.size() == 2) ||
                      (category == std::to_underlying(CCTensor::kCluster) &&
                       (input.tensor == CCClusterTensor(1) ||
                        input.tensor == CCClusterTensor(2))),
                  ArrayErrorCode::kExpression);
              for (std::size_t exchange = 0;
                   exchange < (interaction ? 2UZ : 1UZ); ++exchange) {
                std::pmr::vector<std::size_t> next(current.begin(),
                                                   current.end(), resource);
                const auto join = [&](std::size_t a, std::size_t b) {
                  next[root(next, at(input.indices[b]))] =
                      root(next, at(input.indices[a]));
                };
                if (interaction) {
                  join(0, exchange ? 3 : 2);
                  join(1, exchange ? 2 : 3);
                } else if (fock || input.tensor == CCClusterTensor(1)) {
                  join(0, 1);
                }
                exchanges[operand] = exchange != 0;
                self(self, operand + 1, next,
                     exchange ? -coefficient : coefficient);
              }
              return;
            }
            std::pmr::vector<WickSpin> spins(labels.size(), WickSpin::kGeneral,
                                             resource);
            for (std::size_t p = 0; p < output.size(); ++p) {
              auto& spin = spins[root(current, at(original.indices[p]))];
              if (spin != WickSpin::kGeneral && spin != output_spins[p]) {
                return;
              }
              spin = output_spins[p];
            }
            const auto index = [&](WickIndex i) {
              i.spin = spins[root(current, at(i))];
              return i;
            };
            const auto assign = [&](auto&& choose,
                                    std::size_t component) -> void {
              while (component < labels.size() &&
                     (root(current, component) != component ||
                      spins[component] != WickSpin::kGeneral)) {
                ++component;
              }
              if (component < labels.size()) {
                for (auto spin : {WickSpin::kAlpha, WickSpin::kBeta}) {
                  spins[component] = spin;
                  choose(choose, component + 1);
                }
                spins[component] = WickSpin::kGeneral;
                return;
              }
              WickTerm term(resource);
              term.coefficient = coefficient;
              for (const auto& i : source.ReductionIndices()) {
                term.summed_indices.push_back(index(i));
              }
              std::pmr::vector<WickIndex> storage(resource);
              storage.reserve(axis_count);
              for (std::size_t op = 0; op < source.Inputs().size(); ++op) {
                const auto& input = source.Inputs()[op];
                const auto category = input.tensor & 0xf000000000000000ULL;
                std::array<WickIndex, 4> axes{};
                for (std::size_t p = 0; p < input.indices.size(); ++p) {
                  axes[p] = index(input.indices[p]);
                }
                const bool interaction =
                    category == std::to_underlying(CCTensor::kInteraction);
                const bool cluster =
                    category == std::to_underlying(CCTensor::kCluster);
                const bool doubles = cluster && input.indices.size() == 4;
                if (doubles &&
                    (static_cast<int>(axes[0].spin == WickSpin::kBeta) +
                         static_cast<int>(axes[1].spin == WickSpin::kBeta) !=
                     static_cast<int>(axes[2].spin == WickSpin::kBeta) +
                         static_cast<int>(axes[3].spin == WickSpin::kBeta))) {
                  return;
                }
                if (interaction) {
                  const auto old = axes;
                  axes = {old[0], old[exchanges[op] ? 3 : 2], old[1],
                          old[exchanges[op] ? 2 : 3]};
                  if (axes[0].spin == WickSpin::kBeta &&
                      axes[2].spin == WickSpin::kAlpha) {
                    std::swap(axes[0], axes[2]);
                    std::swap(axes[1], axes[3]);
                  }
                } else if (doubles) {
                  if (axes[0].spin == WickSpin::kBeta &&
                      axes[1].spin == WickSpin::kAlpha) {
                    std::swap(axes[0], axes[1]);
                    term.coefficient = -term.coefficient;
                  }
                  if (axes[2].spin == WickSpin::kBeta &&
                      axes[3].spin == WickSpin::kAlpha) {
                    std::swap(axes[2], axes[3]);
                    term.coefficient = -term.coefficient;
                  }
                }
                const auto spin =
                    axes[0].spin == WickSpin::kBeta ? CCSpinBlock::kBeta
                    : input.indices.size() == 4 &&
                            axes[interaction ? 2 : 1].spin == WickSpin::kBeta
                        ? CCSpinBlock::kAlphaBeta
                        : CCSpinBlock::kAlpha;
                auto tensor = input.tensor;
                if (!cluster) {
                  tensor = category;
                  for (std::size_t p = 0; p < input.indices.size(); ++p) {
                    if (axes[p].occupation == WickOccupation::kVirtual) {
                      tensor += 1UZ << p;
                    }
                  }
                }
                const auto begin = storage.size();
                storage.insert(storage.end(), axes.begin(),
                               axes.begin() + input.indices.size());
                term.tensors.push_back(
                    {UnrestrictedCCTensor(tensor, spin),
                     std::span<const WickIndex>(storage).subspan(
                         begin, input.indices.size()),
                     input.conjugates,
                     doubles && spin != CCSpinBlock::kAlphaBeta ? 2UZ : 0UZ});
              }
              emit(term);
            };
            assign(assign, 0);
          };
          resolve(resolve, 0, parents, source.Coefficient());
        }
      });
}

}  // namespace autoqc
#endif  // AUTOQC_CC_EQUATIONS_HPP
