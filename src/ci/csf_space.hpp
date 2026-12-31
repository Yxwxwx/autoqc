#ifndef AUTOQC_CI_CSF_SPACE_HPP
#define AUTOQC_CI_CSF_SPACE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <new>
#include <span>
#include <utility>
#include <vector>

#include "ci/abelian_space.hpp"
#include "ci/integrals.hpp"
#include "ci/space.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/solver.hpp"

namespace autoqc {

enum class CISpinStep : std::uint8_t { kEmpty, kRaise, kLower, kDouble };

// A DRT vertex specifies the electron count, intermediate spin and irrep.
// Suffix counts rank complete paths without storing occupation or spin lists.
template <class Group>
class CISpinCSFSpace {
  using Word = CIDeterminantSpace::Word;
  using Abelian = CIAbelianDeterminantSpace<Group>;
  struct Vertex {
    std::size_t electrons, spin;
    std::uint16_t irrep;
  };
  struct GeneratorPosition {
    Vertex vertex;
    std::size_t target_row, suffix_row, next_occupied, single_segment;
    bool odd;
  };
  struct Recoupling {
    double lower, inverse, parallel;
  };
  static constexpr std::array kSteps{CISpinStep::kEmpty, CISpinStep::kRaise,
                                     CISpinStep::kLower, CISpinStep::kDouble};

 public:
  CISpinCSFSpace(std::size_t orbitals, std::size_t electrons,
                 std::size_t twice_spin, std::span<const std::uint16_t> labels,
                 std::uint16_t irrep, Allocator allocator)
      : orbitals_(orbitals),
        electrons_(electrons),
        max_spin_(Check(orbitals, electrons, twice_spin, labels, irrep)),
        target_spin_(twice_spin),
        target_irrep_(irrep),
        labels_(labels),
        counts_(AllocateSolverBuffer<std::size_t>(
            allocator, ArrayMultiply(ArrayMultiply(ArraySizeAdd(orbitals, 1),
                                                   ArraySizeAdd(electrons, 1)),
                                     ArrayMultiply(ArraySizeAdd(max_spin_, 1),
                                                   Group::kIrrepCount)))),
        path_(AllocateSolverBuffer<CISpinStep>(allocator, orbitals)),
        generator_positions_(
            AllocateSolverBuffer<GeneratorPosition>(allocator, orbitals)),
        recoupling_(AllocateSolverBuffer<Recoupling>(
            allocator, ArraySizeAdd(max_spin_, 1))) {
    for (std::size_t spin = 0; spin <= max_spin_; ++spin) {
      const double s = as<double>(spin);
      const double inverse = 1. / (s + 1.);
      recoupling_.Data()[spin] = {std::sqrt(s * inverse), inverse,
                                  std::sqrt(s * (s + 2.)) * inverse};
    }
    counts_.Data()[Offset(orbitals_, {electrons_, target_spin_, irrep})] = 1;
    for (auto p = orbitals_; p-- > 0;) {
      const auto capacity = 2 * p;
      const auto minimum =
          electrons_ - std::min(electrons_, 2 * (orbitals_ - p));
      for (auto n = minimum; n <= std::min(electrons_, capacity); ++n) {
        const auto high = std::min({max_spin_, n, capacity - n});
        for (std::size_t spin = n % 2; spin <= high; spin += 2) {
          for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
            const Vertex current{n, spin, g};
            std::size_t total = 0;
            for (auto step : kSteps) {
              auto next = current;
              if (Advance(p, step, next)) {
                total = ArraySizeAdd(total, Count(p + 1, next));
              }
            }
            counts_.Data()[Offset(p, current)] = total;
          }
        }
      }
    }
  }

  std::size_t Dimension() const {
    return Count(0, {0, 0, Group::kIdentity});
  }
  std::size_t Orbitals() const {
    return orbitals_;
  }
  std::size_t Electrons() const {
    return electrons_;
  }
  std::size_t TwiceSpin() const {
    return target_spin_;
  }
  std::uint16_t TargetIrrep() const {
    return target_irrep_;
  }
  std::span<const std::uint16_t> OrbitalLabels() const {
    return labels_;
  }
  void PathInto(std::size_t row, std::span<CISpinStep> path) const {
    DecodePath(row, path, [](auto...) {});
  }

  // Zero excludes the channel for every source in the matching spin and
  // excitation irrep. Folded pairs admit either substitution direction.
  void GeneratorOutputSupportInto(
      std::size_t row, std::span<const std::array<std::size_t, 2>> channels,
      std::span<std::byte> support, bool symmetric_pairs = false) {
    ArrayRequire(support.size() == channels.size(), ArrayErrorCode::kShape);
    const auto path = path_.Span();
    PathInto(row, path);
    using Mask = std::uint64_t;
    const bool narrow = orbitals_ <= std::numeric_limits<Mask>::digits;
    Mask raises = 0, lowers = 0;
    if (narrow) {
      for (std::size_t p = 0; p < orbitals_; ++p) {
        raises |= as<Mask>(path[p] == CISpinStep::kRaise) << p;
        lowers |= as<Mask>(path[p] == CISpinStep::kLower) << p;
      }
    }
    for (std::size_t i = 0; i < channels.size(); ++i) {
      const auto [p, q] = channels[i];
      ArrayRequire(p < orbitals_ && q < orbitals_, ArrayErrorCode::kBounds);
      const auto left = path[p], right = path[q];
      if (p != q && left == right && SiteElectrons(left) == 1) {
        // Equal single-occupation steps need an opposite spectator step
        // to switch the relative spin before the closing endpoint.
        const auto [first, last] = std::minmax(p, q);
        if (narrow) {
          const auto steps = left == CISpinStep::kRaise ? lowers : raises;
          const auto between = (Mask{1} << last) - (Mask{1} << first);
          support[i] = std::byte((steps & between) != 0);
        } else {
          const auto between = path.subspan(first + 1, last - first - 1);
          const auto step = left == CISpinStep::kRaise ? CISpinStep::kLower
                                                       : CISpinStep::kRaise;
          support[i] =
              std::byte(std::ranges::find(between, step) != between.end());
        }
        continue;
      }
      support[i] =
          std::byte((left != CISpinStep::kEmpty &&
                     (p == q || right != CISpinStep::kDouble)) ||
                    (symmetric_pairs && p != q && right != CISpinStep::kEmpty &&
                     left != CISpinStep::kDouble));
    }
  }

  // For an alpha-then-beta determinant in the stretched Ms sector, visit the
  // nonzero coefficients in its expansion in the requested CSF sector.
  template <class F>
  void ForCSFs(std::span<const Word> bits, F&& use) const {
    if (Dimension()) {
      VisitPaths(bits, 0, {0, 0, Group::kIdentity}, 0, 0, FermionPhase(bits),
                 use);
    }
  }

  // Scratch is owned by this space and the caller. Visits are synchronous.
  template <class F>
  void ForDeterminants(std::size_t row, std::span<Word> bits, F&& use) {
    PathInto(row, path_.Span());
    ArrayRequire(bits.size() == CIDeterminantSpace::Words(2 * orbitals_),
                 ArrayErrorCode::kShape);
    std::ranges::fill(bits, Word{});
    const auto singles = std::ranges::count_if(path_.Span(), [](auto step) {
      return step == CISpinStep::kRaise || step == CISpinStep::kLower;
    });
    VisitDeterminants(bits, 0, 0, 0, singles, 1., use);
  }

  // Visits <bra|E_pq|ket>, E_pq = sum_sigma a†_{p,sigma} a_{q,sigma}.
  // The destination DRT has the same orbital order, particle number and spin,
  // and may select a different irrep. Both paths use site-local spin order.
  template <class F>
  void ForGenerator(std::size_t row, std::size_t p, std::size_t q,
                    const CISpinCSFSpace& destination, F&& use) {
    const std::array orbitals{p, q};
    ForGenerators(row, std::span(&orbitals, 1), destination,
                  [&](std::size_t, std::size_t target, double weight) {
                    use(target, weight);
                  });
  }

  // Inverse selects the adjoint of every supplied channel while retaining
  // its channel index. All channels share the decoded ket path.
  template <bool inverse = false, class F>
  void ForGenerators(std::size_t row,
                     std::span<const std::array<std::size_t, 2>> channels,
                     const CISpinCSFSpace& destination, F&& use) {
    Generate<inverse, false>(row, channels, destination, 0, 0, use);
  }

  // Visit only the destination CSF addresses in [first, end).
  template <bool inverse = false, class F>
  void ForGenerators(std::size_t row,
                     std::span<const std::array<std::size_t, 2>> channels,
                     const CISpinCSFSpace& destination, std::size_t first,
                     std::size_t end, F&& use) {
    ArrayRequire(first <= end && end <= destination.Dimension(),
                 ArrayErrorCode::kBounds);
    Generate<inverse, true>(row, channels, destination, first, end, use);
  }

  bool CanCountAllGeneratorLinks() const {
    // At most 48 single occupations and two endpoints. Even allowing two
    // branches and a factor as small as 1/49 at every step, the path counts
    // fit uint64_t and the weights stay nonzero in double precision.
    return max_spin_ <= 48;
  }

  // Count all directed E_pq links into the complete destination sector.
  // On overflow of the caller's budget, size may include a partial count.
  bool CountAllGeneratorLinks(std::size_t row,
                              const CISpinCSFSpace& destination,
                              std::size_t& size, std::size_t capacity) {
    CheckGeneratorDestination(destination);
    const auto charge =
        Abelian::Product(destination.target_irrep_, Group::Dual(target_irrep_));
    return CountGeneratorLinks<false>(row, charge, size, capacity, nullptr);
  }

  // Each excitation belongs to one charge. Count all charges from a single
  // decoded path, subject to the common capacity across charges.
  bool CountGeneratorLinksByCharge(
      std::size_t row, std::array<std::size_t, Group::kIrrepCount>& counts,
      std::size_t& size, std::size_t capacity) {
    if constexpr (Group::kIrrepCount == 1) {
      const auto before = size;
      const auto fits = CountGeneratorLinks<false>(row, Group::kIdentity, size,
                                                   capacity, nullptr);
      counts[Group::kIdentity] += size - before;
      return fits;
    } else {
      return CountGeneratorLinks<true>(row, Group::kIdentity, size, capacity,
                                       &counts);
    }
  }

  template <LapackScalar T>
  double Diagonal(const CISpatialHamiltonianView<T>& h, std::size_t row) {
    return Diagonal(h, row, path_.Span());
  }
  template <LapackScalar T>
  double Diagonal(const CISpatialHamiltonianView<T>& h, std::size_t row,
                  std::span<CISpinStep> path) const {
    PathInto(row, path);
    const auto one = h.one_body[0];
    const auto eri = h.same_spin[0];
    double value = h.core_energy;
    std::size_t spin = 0;
    for (std::size_t p = 0; p < orbitals_; ++p) {
      const auto step = path[p];
      const auto np = SiteElectrons(step);
      if (!np) {
        continue;
      }
      value += np * std::real(one.At({p, p}));
      if (np == 2) {
        value += std::real(eri.At({p, p, p, p}));
      } else {
        spin = NextSpin(spin, step);
      }
      auto prefix_spin = spin;
      double projection = np == 1 ? SpinProjection(spin, step) : 0.;
      for (std::size_t q = p + 1; q < orbitals_; ++q) {
        const auto next = path[q];
        const auto nq = SiteElectrons(next);
        if (!nq) {
          continue;
        }
        double exchange = std::min(np, nq);
        if (np == 1 && nq == 1) {
          // P_pq = 1/2 + 2 s_p·s_q. In the fixed prefix multiplet,
          // s_p projects to `projection` times the prefix total spin.
          const double dot = next == CISpinStep::kRaise
                                 ? 0.5 * as<double>(prefix_spin)
                                 : -0.5 * as<double>(prefix_spin + 2);
          exchange = 0.5 + projection * dot;
          prefix_spin = NextSpin(prefix_spin, next);
          projection =
              prefix_spin
                  ? projection * (1. - SpinProjection(prefix_spin, next))
                  : 0.;
        }
        value += np * nq * std::real(eri.At({p, p, q, q})) -
                 exchange * std::real(eri.At({p, q, q, p}));
      }
    }
    return value;
  }

 private:
  template <LapackScalar, class>
  friend class CISpinGraphSigma;

  // Paired DRT paths can be indexed by the first open endpoint and the
  // signs of delta-N and delta-2S. Keep the row generator for deep graphs,
  // non-self-dual irreps or ranges too large for the compact indices.
  bool CanBatchGenerators() const {
    return orbitals_ <= 64 && CanCountAllGeneratorLinks() &&
           Dimension() <= std::numeric_limits<std::uint32_t>::max() &&
           std::ranges::all_of(labels_,
                               [](auto g) { return Group::Dual(g) == g; });
  }

  // Each edge advances two DRT prefixes. Closing an excitation restores
  // equal spins and populations, so all unchanged suffixes have equal rank.
  // A terminal edge emits this entire interval with one recoupling factor.
  struct GeneratorRuns {
    using Index = std::uint32_t;
    struct Edge {
      Index ket, bra, ket_size, bra_size, next, links;
      double factor;
    };
    struct Node {
      Index first = 0;
      std::uint64_t links = 0;
    };

    std::pmr::vector<Edge> edges;
    Index channels;
    Node root;

    // Only prefixes that cross an ownership boundary need to be expanded.
    // The caller has checked that the full root count fits the index type.
    std::size_t CountOwned(std::size_t first, std::size_t end) const {
      const auto count = [&](auto& self, Index node,
                             std::size_t bra) -> std::size_t {
        auto total = 0UZ;
        for (auto edge = edges.data() + node; edge->ket_size; ++edge) {
          const auto lo = bra + edge->bra, hi = lo + edge->bra_size;
          if (hi <= first || lo >= end) {
            continue;
          }
          if (first <= lo && hi <= end) {
            total += edge->links;
          } else if (edge->next < channels) {
            total += std::min(end, hi) - std::max(first, lo);
          } else {
            total += self(self, edge->next - channels, lo);
          }
        }
        return total;
      };
      return count(count, root.first, 0);
    }

    template <class Emit>
    void Visit(std::size_t first, std::size_t end, std::size_t owner_first,
               std::size_t owner_end, Emit emit) const {
      const auto walk = [&](auto& self, Index node, std::size_t ket,
                            std::size_t bra, double weight) -> void {
        for (auto edge = edges.data() + node; edge->ket_size; ++edge) {
          const auto x = ket + edge->ket, y = bra + edge->bra;
          if (x >= end || x + edge->ket_size <= first || y >= owner_end ||
              y + edge->bra_size <= owner_first) {
            continue;
          }
          const auto next = edge->next;
          const auto value = weight * edge->factor;
          if (next >= channels) {
            self(self, next - channels, x, y, value);
            continue;
          }
          const auto lo =
              std::max(std::max(x, first) - x, std::max(y, owner_first) - y);
          const auto hi = std::min(
              {end - x, owner_end - y, as<std::size_t>(edge->ket_size)});
          if (lo < hi) {
            emit(x + lo, y + lo - owner_first, hi - lo, next, value);
          }
        }
      };
      walk(walk, root.first, 0, 0, 1.);
    }
  };

  GeneratorRuns PrepareGeneratorRuns(
      const CISpinCSFSpace& destination,
      std::span<const std::array<std::size_t, 2>> channels,
      std::pmr::memory_resource* resource) const {
    using Index = typename GeneratorRuns::Index;
    using Node = typename GeneratorRuns::Node;
    CheckGeneratorDestination(destination);
    const auto n = orbitals_;
    const auto stride = 4 * n + 1;
    const auto width = as<Index>(channels.size());
    std::pmr::vector<Index> ids(n * n, width, resource);
    // The ket is an intermediate path, so visit the adjoint channel.
    for (Index c = 0; c < width; ++c) {
      const auto [q, p] = channels[c];
      ids[p * n + q] = c;
    }
    std::pmr::vector<Node> memo(ArrayMultiply(counts_.Size(), stride), Node{},
                                resource);
    std::pmr::vector<typename GeneratorRuns::Edge> edges(resource);
    edges.push_back({});
    const auto build = [&](auto& self, std::size_t i, Vertex ket, Vertex bra,
                           std::size_t lower) -> Node {
      if (i == n) {
        return {};
      }
      const bool open = lower != n;
      const bool create = bra.electrons > ket.electrons;
      const auto state =
          open ? 1UZ + 4UZ * lower + 2UZ * create + (bra.spin > ket.spin) : 0;
      auto& node = memo[Offset(i, ket) * stride + state];
      if (node.first) {
        return node;
      }
      // At most one branch per step pair and one diagonal per common step.
      std::array<typename GeneratorRuns::Edge,
                 kSteps.size() * (kSteps.size() + 1)>
          out;
      auto used = 0UZ;
      Index x = 0;
      for (const auto a : kSteps) {
        auto kn = ket;
        if (!Advance(i, a, kn)) {
          continue;
        }
        const auto nx = as<Index>(Count(i + 1, kn));
        if (!nx) {
          continue;
        }
        const auto na = SiteElectrons(a);
        Index y = 0;
        for (const auto b : kSteps) {
          auto bn = bra;
          if (!Advance(i, b, bn)) {
            continue;
          }
          const auto ny = as<Index>(destination.Count(i + 1, bn));
          if (!ny) {
            continue;
          }
          const auto nb = SiteElectrons(b);
          const auto branch = [&](std::size_t first, double factor) {
            const auto child = self(self, i + 1, kn, bn, first);
            if (child.links) {
              node.links += child.links;
              const auto links = std::min<std::uint64_t>(
                  child.links, std::numeric_limits<Index>::max());
              out[used++] = {
                  x, y, nx, ny, width + child.first, as<Index>(links), factor};
            }
          };
          const auto emit = [&](std::size_t p, std::size_t q, double factor) {
            if (const auto id = ids[p * n + q]; id < width) {
              ArrayRequire(nx == ny, ArrayErrorCode::kBackend);
              node.links += nx;
              out[used++] = {x, y, nx, ny, id, nx, factor};
            }
          };
          const bool adjacent =
              kn.spin == bn.spin + 1 || bn.spin == kn.spin + 1;
          if (!open) {
            if (a == b) {
              branch(n, 1.);
              if (na) {
                emit(i, i, na);
              }
            } else if (adjacent && (na + 1 == nb || nb + 1 == na)) {
              // The opening orientation and each singly occupied site up
              // to, but excluding, the closing endpoint supply the parity.
              const auto sign = ((nb < na) ^ (na == 1)) ? -1. : 1.;
              branch(i, sign * EndpointRecoupling(true, nb > na, na == 1,
                                                  ket.spin, kn.spin, bra.spin));
            }
          } else if (na == nb && adjacent) {
            branch(lower, na == 1
                              ? -SpectatorRecoupling(a, b, ket.spin, bra.spin)
                              : 1.);
          } else if (kn.spin == bn.spin && kn.electrons == bn.electrons) {
            emit(create ? lower : i, create ? i : lower,
                 EndpointRecoupling(false, create, na == 1, ket.spin, kn.spin,
                                    bra.spin));
          }
          y += ny;
        }
        x += nx;
      }
      // The indexed cache cannot admit more than UINT32_MAX links.
      node.links = std::min(node.links, std::uint64_t{1} << 32);
      if (edges.size() > std::numeric_limits<Index>::max() - width) {
        throw std::bad_alloc{};
      }
      node.first = as<Index>(edges.size());
      edges.insert(edges.end(), out.begin(), out.begin() + used);
      edges.push_back({});
      return node;
    };
    const Vertex start{0, 0, Group::kIdentity};
    const auto root = build(build, 0, start, start, n);
    return {std::move(edges), width, root};
  }

  void CheckGeneratorDestination(const CISpinCSFSpace& destination) const {
    ArrayRequire(orbitals_ == destination.orbitals_ &&
                     electrons_ == destination.electrons_ &&
                     target_spin_ == destination.target_spin_ &&
                     (this == &destination ||
                      labels_.data() == destination.labels_.data() ||
                      std::ranges::equal(labels_, destination.labels_)),
                 ArrayErrorCode::kLayout);
  }

  template <bool all_charges>
  bool CountGeneratorLinks(
      std::size_t row, std::uint16_t charge, std::size_t& size,
      std::size_t capacity,
      std::array<std::size_t, Group::kIrrepCount>* counts) {
    ArrayRequire(CanCountAllGeneratorLinks() && size <= capacity,
                 ArrayErrorCode::kBounds);
    PathInto(row, path_.Span());
    const auto conjugate_charge = Group::Dual(charge);
    std::size_t prefix = 0;
    for (std::size_t lower = 0; lower < orbitals_; ++lower) {
      const auto first_step = path_.Data()[lower];
      const auto first_n = SiteElectrons(first_step);
      // The twice-spin difference inside the endpoints is either -1 or +1.
      std::uint64_t below, above;
      if (first_n == 1) {
        below = first_step == CISpinStep::kRaise;
        above = first_step == CISpinStep::kLower;
        prefix = NextSpin(prefix, first_step);
      } else {
        below = prefix != 0;
        above = prefix != max_spin_;
      }
      if ((all_charges || charge == Group::kIdentity) && first_n) {
        if (size == capacity) {
          return false;
        }
        ++size;
        if constexpr (all_charges) {
          ++(*counts)[Group::kIdentity];
        }
      }
      auto spin = prefix;
      for (auto upper = lower + 1; upper < orbitals_; ++upper) {
        const auto last_step = path_.Data()[upper];
        const auto last_n = SiteElectrons(last_step);
        const auto closed = last_step == CISpinStep::kRaise   ? above
                            : last_step == CISpinStep::kLower ? below
                                                              : below + above;
        const auto pair = [&] {
          if constexpr (Group::kIrrepCount == 1) {
            return Group::kIdentity;
          } else {
            return Abelian::Product(labels_[lower],
                                    Group::Dual(labels_[upper]));
          }
        }();
        const bool forward =
            first_n < 2 && last_n && (all_charges || pair == charge);
        const bool reverse =
            last_n < 2 && first_n && (all_charges || pair == conjugate_charge);
        const auto count =
            closed * (as<unsigned>(forward) + as<unsigned>(reverse));
        if (count > capacity - size) {
          return false;
        }
        size += as<std::size_t>(count);
        if constexpr (all_charges) {
          if (forward) {
            (*counts)[pair] += as<std::size_t>(closed);
          }
          if (reverse) {
            (*counts)[Group::Dual(pair)] += as<std::size_t>(closed);
          }
        }
        // Treat this endpoint as a spectator for the next candidate. A
        // raising ket can switch +1 to -1 and a lowering ket the reverse.
        if (last_step == CISpinStep::kRaise) {
          below += above;
          if (++spin == max_spin_) {
            above = 0;
          }
        } else if (last_step == CISpinStep::kLower) {
          above += below;
          if (!--spin) {
            below = 0;
          }
        }
      }
    }
    return true;
  }

  template <bool inverse, bool bounded, class F>
  void Generate(std::size_t row,
                std::span<const std::array<std::size_t, 2>> channels,
                const CISpinCSFSpace& destination, std::size_t first,
                std::size_t end, F& use) {
    CheckGeneratorDestination(destination);
    if constexpr (bounded) {
      if (first == end) {
        ArrayRequire(row < Dimension(), ArrayErrorCode::kBounds);
        return;
      }
    }
    std::size_t target_row = 0;
    bool odd_prefix = false;
    const auto record = [&](std::size_t site, Vertex vertex,
                            std::size_t skipped, std::size_t suffix,
                            CISpinStep chosen) {
      generator_positions_.Data()[site] = {vertex, target_row, suffix,
                                           0,      0,          odd_prefix};
      target_row += skipped;
      odd_prefix ^= SiteElectrons(chosen) == 1;
    };
    if (target_irrep_ == destination.target_irrep_) {
      DecodePath(row, path_.Span(), record);
    } else {
      DecodePath<true>(row, path_.Span(), record, &destination);
    }
    auto next_occupied = orbitals_;
    std::size_t segment = 0;
    auto last_single = CISpinStep::kEmpty;
    for (auto site = orbitals_; site-- > 0;) {
      auto& position = generator_positions_.Data()[site];
      position.next_occupied = next_occupied;
      const auto step = path_.Data()[site];
      if (step != CISpinStep::kEmpty) {
        next_occupied = site;
      }
      if (SiteElectrons(step) == 1) {
        segment += step != last_single;
        last_single = step;
        position.single_segment = segment;
      }
    }
    std::size_t prefix_limit = orbitals_;
    if constexpr (bounded) {
      if (target_irrep_ != destination.target_irrep_ || row < first ||
          row >= end) {
        // Untouched prefixes give nested destination address intervals.
        // Once a prefix misses the owned slice, later endpoints miss it too.
        std::size_t lo = 0;
        while (lo < prefix_limit) {
          const auto site = lo + (prefix_limit - lo) / 2;
          const auto& prefix = generator_positions_.Data()[site];
          const auto count = destination.Count(site, prefix.vertex);
          if (count && prefix.target_row < end &&
              prefix.target_row + count > first) {
            lo = site + 1;
          } else {
            prefix_limit = site;
          }
        }
      }
    }
    for (std::size_t channel = 0; channel < channels.size(); ++channel) {
      const auto p = channels[channel][inverse ? 1 : 0];
      const auto q = channels[channel][inverse ? 0 : 1];
      ArrayRequire(p < orbitals_ && q < orbitals_, ArrayErrorCode::kBounds);
      const auto np = SiteElectrons(path_.Data()[p]);
      const auto nq = SiteElectrons(path_.Data()[q]);
      if (p == q) {
        if constexpr (bounded) {
          if (row < first || row >= end) {
            continue;
          }
        }
        if (np && target_irrep_ == destination.target_irrep_) {
          use(channel, row, as<double>(np));
        }
        continue;
      }
      auto sector = target_irrep_;
      if constexpr (Group::kIrrepCount > 1) {
        sector = Abelian::Product(
            sector, Abelian::Product(labels_[p], Group::Dual(labels_[q])));
      }
      if (np == 2 || !nq || sector != destination.target_irrep_) {
        continue;
      }
      const auto [lower, upper] = std::minmax(p, q);
      if constexpr (bounded) {
        if (lower >= prefix_limit) {
          continue;
        }
      }
      const auto& begin = generator_positions_.Data()[lower];
      const auto& finish = generator_positions_.Data()[upper];
      // Equal single steps can close only after the relative spin switches.
      if (np == 1 && nq == 1 && begin.single_segment == finish.single_segment) {
        continue;
      }
      const bool odd = (q < p) ^ begin.odd ^ finish.odd;
      auto accept = [&](std::size_t target, double weight) {
        use(channel, target, weight);
      };
      VisitGeneratorPaths<bounded>(
          destination, p, q, upper, lower, begin.vertex.spin, begin.vertex,
          begin.target_row, first, end, odd ? -1. : 1., accept);
    }
  }

  template <bool translate = false, class Record>
  void DecodePath(std::size_t row, std::span<CISpinStep> path, Record&& record,
                  const CISpinCSFSpace* destination = nullptr) const {
    ArrayRequire(row < Dimension() && path.size() == orbitals_,
                 ArrayErrorCode::kBounds);
    Vertex vertex{0, 0, Group::kIdentity};
    for (std::size_t p = 0; p < orbitals_; ++p) {
      const auto initial = row;
      std::size_t translated = 0;
      for (auto step : kSteps) {
        auto next = vertex;
        if (!Advance(p, step, next)) {
          continue;
        }
        const auto count = Count(p + 1, next);
        if (row < count) {
          path[p] = step;
          record(p, vertex, translate ? translated : initial - row, row, step);
          vertex = next;
          break;
        }
        if constexpr (translate) {
          translated += destination->Count(p + 1, next);
        }
        row -= count;
      }
    }
  }

  static unsigned SiteElectrons(CISpinStep step) {
    return step == CISpinStep::kEmpty ? 0 : step == CISpinStep::kDouble ? 2 : 1;
  }
  static std::size_t NextSpin(std::size_t spin, CISpinStep step) {
    return step == CISpinStep::kRaise ? spin + 1 : spin - 1;
  }
  // Projection of the newest spin on the coupled total after adding it.
  static double SpinProjection(std::size_t spin, CISpinStep step) {
    if (!spin) {
      return 0.;
    }
    return step == CISpinStep::kRaise ? 1. / as<double>(spin)
                                      : -1. / as<double>(spin + 2);
  }

  template <bool bounded, class F>
  void VisitGeneratorPaths(const CISpinCSFSpace& destination, std::size_t p,
                           std::size_t q, std::size_t upper, std::size_t site,
                           std::size_t ket_spin, Vertex bra, std::size_t row,
                           std::size_t first, std::size_t end, double weight,
                           F& use) {
    const auto ket_step = path_.Data()[site];
    const auto count = SiteElectrons(ket_step);
    const auto next_ket = count == 1 ? NextSpin(ket_spin, ket_step) : ket_spin;
    const auto occupied =
        count + as<unsigned>(site == p) - as<unsigned>(site == q);
    const auto next_site = site + 1;
    if (site == upper) {
      // The closing edge must restore the ket spin. The untouched suffix
      // keeps its rank when its prefix and target irreps shift together.
      const auto bra_spin = bra.spin;
      if (occupied == 1) {
        if (bra.spin != next_ket + 1 && next_ket != bra.spin + 1) {
          return;
        }
        row += destination.Count(next_site, bra);
        if (bra.spin > next_ket && bra.spin < max_spin_) {
          ++bra.electrons;
          ++bra.spin;
          if constexpr (Group::kIrrepCount > 1) {
            bra.irrep = Abelian::Product(bra.irrep, labels_[site]);
          }
          row += destination.Count(next_site, bra);
        }
      } else {
        if (bra.spin != next_ket) {
          return;
        }
        if (occupied == 2) {
          row += destination.Count(next_site, bra);
          ++bra.electrons;
          if constexpr (Group::kIrrepCount > 1) {
            bra.irrep = Abelian::Product(bra.irrep, labels_[site]);
          }
          if (bra.spin < max_spin_) {
            auto raised = bra;
            ++raised.spin;
            row += destination.Count(next_site, raised);
          }
          if (bra.spin) {
            --bra.spin;
            row += destination.Count(next_site, bra);
          }
        }
      }
      const auto target = row + generator_positions_.Data()[upper].suffix_row;
      if constexpr (bounded) {
        if (target < first || target >= end) {
          return;
        }
      }
      const auto value =
          weight * EndpointRecoupling(false, p < q, count == 1, ket_spin,
                                      next_ket, bra_spin);
      if (value != 0.) {
        use(target, value);
      }
      return;
    }
    const auto visit = [&](CISpinStep step, Vertex next, std::size_t suffix) {
      if (!suffix) {
        return;
      }
      if constexpr (bounded) {
        if (row >= end || row + suffix <= first) {
          return;
        }
      }
      const auto difference =
          std::max(next.spin, next_ket) - std::min(next.spin, next_ket);
      if (difference != 1) {
        return;
      }
      double factor = 1.;
      if (site == p || site == q) {
        factor = EndpointRecoupling(true, p < q, count == 1, ket_spin, next_ket,
                                    bra.spin);
      } else if (count == 1) {
        factor = SpectatorRecoupling(ket_step, step, ket_spin, bra.spin);
      }
      // Empty spectator edges have rank offset zero and leave both spins
      // unchanged. The next visited edge tests the nested suffix interval.
      const auto next_site =
          std::min(upper, generator_positions_.Data()[site].next_occupied);
      VisitGeneratorPaths<bounded>(destination, p, q, upper, next_site,
                                   next_ket, next, row, first, end,
                                   weight * factor, use);
    };

    // Earlier occupations still contribute to the address of the chosen edge.
    const auto empty = destination.Count(next_site, bra);
    if (occupied == 0) {
      visit(CISpinStep::kEmpty, bra, empty);
      return;
    }
    row += empty;
    if (bra.electrons < electrons_) {
      auto single = bra;
      ++single.electrons;
      if constexpr (Group::kIrrepCount > 1) {
        single.irrep = Abelian::Product(single.irrep, labels_[site]);
      }
      for (const auto step : {CISpinStep::kRaise, CISpinStep::kLower}) {
        if (step == CISpinStep::kRaise ? bra.spin == max_spin_
                                       : bra.spin == 0) {
          continue;
        }
        single.spin = NextSpin(bra.spin, step);
        const auto suffix = destination.Count(next_site, single);
        if (occupied == 1) {
          visit(step, single, suffix);
        }
        row += suffix;
      }
    }
    if (occupied == 2 && electrons_ - bra.electrons >= 2) {
      bra.electrons += 2;
      visit(CISpinStep::kDouble, bra, destination.Count(next_site, bra));
    }
  }

  // The partial operator between the endpoints is a rank-1/2 tensor.
  // Factor its matrix element into a reduced amplitude and
  // <J_k M, 1/2 q | J_b M+q>. The annihilation components are (a_beta,
  // -a_alpha).
  double EndpointRecoupling(bool opening, bool create_first, bool ket_single,
                            std::size_t ket_spin, std::size_t next_ket,
                            std::size_t bra_spin) const {
    if (opening) {
      if (!ket_single) {
        return create_first ? 1. : -1.;
      }
      return next_ket > ket_spin ? -1. / recoupling_.Data()[next_ket].lower
                                 : recoupling_.Data()[ket_spin].lower;
    }
    // Closing sums both components at M=S, including the local fermion phase.
    if (ket_single) {
      return create_first ? 1. : -1.;
    }
    return bra_spin > ket_spin ? 1. / recoupling_.Data()[bra_spin].lower
                               : -recoupling_.Data()[ket_spin].lower;
  }

  // Racah recoupling of a spin-1/2 spectator, in the CG convention below.
  double SpectatorRecoupling(CISpinStep ket, CISpinStep bra,
                             std::size_t ket_spin, std::size_t bra_spin) const {
    const bool bra_higher = bra_spin > ket_spin;
    if (ket != bra) {
      const auto inverse = recoupling_.Data()[ket_spin].inverse;
      return bra_higher ? -inverse : inverse;
    }
    return bra_higher == (ket == CISpinStep::kRaise)
               ? 1.
               : recoupling_.Data()[ket_spin].parallel;
  }

  static std::size_t Check(std::size_t orbitals, std::size_t electrons,
                           std::size_t twice_spin,
                           std::span<const std::uint16_t> labels,
                           std::uint16_t irrep) {
    const auto capacity = ArrayMultiply(2, orbitals);
    ArrayRequire(electrons <= capacity && irrep < Group::kIrrepCount &&
                     (labels.size() == orbitals ||
                      (Group::kIrrepCount == 1 && labels.empty())) &&
                     std::ranges::all_of(
                         labels, [](auto g) { return g < Group::kIrrepCount; }),
                 ArrayErrorCode::kLayout);
    const auto maximum = std::min(electrons, capacity - electrons);
    ArrayRequire(twice_spin <= maximum && twice_spin % 2 == electrons % 2,
                 ArrayErrorCode::kLayout);
    return maximum;
  }
  std::size_t Offset(std::size_t p, Vertex v) const {
    return (((p * (electrons_ + 1) + v.electrons) * (max_spin_ + 1) + v.spin) *
            Group::kIrrepCount) +
           v.irrep;
  }
  std::size_t Count(std::size_t p, Vertex v) const {
    return counts_.Data()[Offset(p, v)];
  }
  bool Advance(std::size_t p, CISpinStep step, Vertex& v) const {
    if (step == CISpinStep::kEmpty) {
      return true;
    }
    if (step == CISpinStep::kDouble) {
      if (electrons_ - v.electrons < 2) {
        return false;
      }
      v.electrons += 2;
      return true;
    }
    if (v.electrons == electrons_ ||
        (step == CISpinStep::kLower ? v.spin == 0 : v.spin == max_spin_)) {
      return false;
    }
    ++v.electrons;
    v.spin = step == CISpinStep::kRaise ? v.spin + 1 : v.spin - 1;
    if constexpr (Group::kIrrepCount > 1) {
      v.irrep = Abelian::Product(v.irrep, labels_[p]);
    }
    return true;
  }
  static bool Occupied(std::span<const Word> bits, std::size_t mode) {
    return (bits[mode / CIDeterminantSpace::kWordBits] >>
            (mode % CIDeterminantSpace::kWordBits)) &
           1;
  }
  void FlipSpin(std::span<Word> bits, std::size_t p) const {
    CIDeterminantSpace::Toggle(bits, p);
    CIDeterminantSpace::Toggle(bits, p + orbitals_);
  }
  double FermionPhase(std::span<const Word> bits) const {
    bool beta = false, odd = false;
    for (std::size_t p = 0; p < orbitals_; ++p) {
      odd ^= beta && Occupied(bits, p);
      beta ^= Occupied(bits, p + orbitals_);
    }
    return odd ? -1. : 1.;
  }
  // Condon–Shortley coupling of (j,m) and (1/2, ±1/2), using twice-spins.
  static double CG(std::size_t spin, std::ptrdiff_t m, int electron,
                   CISpinStep step) {
    const auto next =
        as<std::ptrdiff_t>(spin) + (step == CISpinStep::kRaise ? 1 : -1);
    if (std::abs(m + electron) > next) {
      return 0.;
    }
    const double denominator = 2. * as<double>(spin + 1);
    if (step == CISpinStep::kRaise) {
      return std::sqrt(as<double>(as<std::ptrdiff_t>(spin) + electron * m + 2) /
                       denominator);
    }
    return -electron *
           std::sqrt(as<double>(as<std::ptrdiff_t>(spin) - electron * m) /
                     denominator);
  }
  template <class F>
  void VisitPaths(std::span<const Word> bits, std::size_t p, Vertex v,
                  std::size_t row, std::ptrdiff_t m, double weight,
                  F& use) const {
    if (p == orbitals_) {
      use(row, weight);
      return;
    }
    const bool a = Occupied(bits, p), b = Occupied(bits, p + orbitals_);
    const int electron = a ? 1 : -1;
    for (auto step : kSteps) {
      auto next = v;
      if (!Advance(p, step, next)) {
        continue;
      }
      const auto count = Count(p + 1, next);
      if (count) {
        if (a == b) {
          if (step == (a ? CISpinStep::kDouble : CISpinStep::kEmpty)) {
            VisitPaths(bits, p + 1, next, row, m, weight, use);
          }
        } else if (step == CISpinStep::kRaise || step == CISpinStep::kLower) {
          const auto scale = CG(v.spin, m, electron, step);
          if (scale != 0.) {
            VisitPaths(bits, p + 1, next, row, m + electron, weight * scale,
                       use);
          }
        }
      }
      row += count;
    }
  }
  template <class F>
  void VisitDeterminants(std::span<Word> bits, std::size_t p, std::size_t spin,
                         std::ptrdiff_t m, std::ptrdiff_t singles,
                         double weight, F& use) const {
    if (std::abs(as<std::ptrdiff_t>(target_spin_) - m) > singles) {
      return;
    }
    if (p == orbitals_) {
      use(bits, weight * FermionPhase(bits));
      return;
    }
    const auto step = path_.Data()[p];
    if (step == CISpinStep::kEmpty || step == CISpinStep::kDouble) {
      if (step == CISpinStep::kDouble) {
        FlipSpin(bits, p);
      }
      VisitDeterminants(bits, p + 1, spin, m, singles, weight, use);
      if (step == CISpinStep::kDouble) {
        FlipSpin(bits, p);
      }
      return;
    }
    const auto next = step == CISpinStep::kRaise ? spin + 1 : spin - 1;
    for (int electron : {1, -1}) {
      const auto scale = CG(spin, m, electron, step);
      if (scale != 0.) {
        const auto mode = electron == 1 ? p : p + orbitals_;
        CIDeterminantSpace::Toggle(bits, mode);
        VisitDeterminants(bits, p + 1, next, m + electron, singles - 1,
                          weight * scale, use);
        CIDeterminantSpace::Toggle(bits, mode);
      }
    }
  }
  std::size_t orbitals_, electrons_, max_spin_, target_spin_;
  std::uint16_t target_irrep_;
  std::span<const std::uint16_t> labels_;
  Buffer<std::size_t> counts_;
  Buffer<CISpinStep> path_;
  Buffer<GeneratorPosition> generator_positions_;
  Buffer<Recoupling> recoupling_;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_CSF_SPACE_HPP
