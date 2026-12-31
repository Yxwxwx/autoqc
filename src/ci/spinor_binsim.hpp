#ifndef AUTOQC_CI_SPINOR_BINSIM_HPP
#define AUTOQC_CI_SPINOR_BINSIM_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "ci/abelian_space.hpp"
#include "ci/binsim.hpp"
#include "ci/space.hpp"
#include "ci/spatial_space.hpp"
#include "method.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// BinSim with a cut in the ordered spin-orbital string, not a conserved spin.
// C[k,g] carries k electrons and irrep g on the left of the cut. The factors
// may move zero, one or two electrons across it, including complex hoppings.
template <LapackScalar T, class Group, bool projected>
class CIProductBinSim {
  static constexpr bool kReal =
      std::is_same_v<T, double> && CIBinSimGroup<Group>;
  using Restricted =
      CIBinSimOperator<std::conditional_t<kReal, Group, NoSymmetry::GroupType>>;
  struct NoHops {};
  using Space = CIAbelianDeterminantSpace<Group>;
  using Word = CIDeterminantSpace::Word;
  using Irrep = std::uint16_t;
  using Pair = std::array<std::size_t, 2>;
  struct Block {
    std::size_t start;
    Pair size;
    Pair electrons;
    std::array<Irrep, 2> irrep;
  };
  struct Channel {
    Pair create, remove;
  };
  struct Edge {
    std::size_t row, key;
    std::size_t ChannelIndex() const {
      return key >> 1;
    }
    bool Negative() const {
      return key & 1;
    }
  };
  struct Links {
    std::pmr::vector<std::size_t> offsets;
    std::pmr::vector<Edge> edges;
    explicit Links(PmrResource& resource)
        : offsets(&resource), edges(&resource) {}
    std::span<const Edge> Row(std::size_t i) const {
      return std::span(edges).subspan(offsets[i], offsets[i + 1] - offsets[i]);
    }
  };
  struct Term {
    Block from, to;
    std::size_t axis, first, columns;
    int sign;
    Links left, right;
    Buffer<T> matrix{};
  };
  struct Component {
    std::size_t index;
    T weight;
  };
  using BasisRow =
      std::conditional_t<projected, std::array<Component, 2>, std::size_t>;

 public:
  template <class H, class Decode>
  CIProductBinSim(const H& h, std::span<const Irrep> labels, Irrep total,
                  std::size_t first_row, std::size_t rows, Decode decode,
                  CISpatialSectorSelection sector, bool product_order,
                  std::size_t roots, int threads, bool collective,
                  BudgetAllocator<true>& budget)
      : resource_(budget.GetAllocator()),
        terms_(&resource_),
        weights_(&resource_),
        first_row_(first_row),
        core_(h.core_energy) {
    const auto allocator = budget.GetAllocator();
    constexpr bool spatial = requires { h.AlphaModes(); };
    if constexpr (kReal && spatial) {
      if (h.electrons >= 2 && Restricted::CanShareHops(h, sector.symmetry)) {
        restricted_.emplace(h, sector,
                            CIBinSimOptions{.threads = threads, .roots = roots},
                            allocator, budget.AvailableBytes());
        dimension_ = restricted_->Dimension();
        core_ = 0.;
        if (collective) {
          PrepareScratch(roots, threads, budget);
        } else {
          // Dense local blocks go straight to the specialized kernel.
          // A single input column suffices to expand sparse starts.
          roots_ = 1;
          input_ = AllocateSolverBuffer<T>(allocator, dimension_);
        }
        return;
      }
    }
    PrepareFactors(h, labels, total, rows, decode, sector, product_order,
                   budget);
    PrepareScratch(roots, threads, budget);
  }

  void AgreeBatch(ExecutionContext& context) {
    if constexpr (kReal) {
      context.MatchWords(std::array<std::uint64_t, 1>{restricted_.has_value()});
    }
    roots_ = context.MinCount(roots_);
  }

  template <class Basis>
  bool CopyDiagonal(NDArray<double, 1> output, const Basis& basis) const {
    if constexpr (kReal) {
      if (restricted_) {
        const auto values =
            restricted_->Diagonal().subspan(first_row_, output.Size());
        CopyInto(NDArray<const double, 1>(values, {values.size()}), output);
        return true;
      }
    }
    if constexpr (projected) {
      // Symmetry partners can contribute off-diagonal matrix elements.
      return false;
    } else {
      if (!diagonal_weights_.Size()) {
        return false;
      }
      ForEachWorker(threads_, [&](int id, int team) {
        const auto workers = as<std::size_t>(team), rank = as<std::size_t>(id);
        const auto begin = PartitionOffset(output.Size(), workers, rank);
        const auto end = PartitionOffset(output.Size(), workers, rank + 1);
        std::array<Word, 1> bits{};
        for (auto i = begin; i < end; ++i) {
          basis.UnrankInto(first_row_ + i, bits);
          double value = core_;
          // Keep the same ascending (q,p) summation as Slater–Condon.
          for (auto rest = bits[0]; rest; rest &= rest - 1) {
            const auto q = as<std::size_t>(std::countr_zero(rest));
            const auto* row =
                diagonal_weights_.Data() + PairCount(q, PairKind::kSymmetric);
            value += row[q];
            for (auto lower = bits[0] ^ rest; lower; lower &= lower - 1) {
              value += row[std::countr_zero(lower)];
            }
          }
          output.At({i}) = value;
        }
      });
      return true;
    }
  }

  template <class Scalar>
  void ApplyBlock(NDArray<const Scalar, 2> x, NDArray<Scalar, 2> y,
                  ExecutionContext* context) {
    if constexpr (kReal) {
      if (restricted_ && (!context || context->Size() == 1)) {
        restricted_->ApplyBlock(x, y);
        return;
      }
    }
    Apply([&](auto i, auto j) { return x.At({i, j}); }, y, context);
  }

  template <class Read, class Scalar>
  void Apply(Read read, NDArray<Scalar, 2> output, ExecutionContext* context) {
    const bool collective = context && context->Size() > 1;
    const auto rank = collective ? as<std::size_t>(context->Rank()) : 0;
    const auto ranks = collective ? as<std::size_t>(context->Size()) : 1;
    for (auto col = 0UZ; col < output.shape()[1];) {
      const auto width = std::min(roots_, output.shape()[1] - col);
      const auto x = input_.Span().first(dimension_ * width);
      if (collective || projected) {
        std::ranges::fill(x, T{});
      }
      for (auto j = 0UZ; j < width; ++j) {
        for (auto i = 0UZ; i < output.shape()[0]; ++i) {
          const auto z = read(i, col + j);
          if (mapping_.empty()) {
            x[j * dimension_ + first_row_ + i] = z;
          } else if constexpr (!projected) {
            x[j * dimension_ + mapping_[i]] = z;
          } else {
            for (const auto& [row, w] : mapping_[i]) {
              if (w != T{}) {
                x[j * dimension_ + row] += w * z;
              }
            }
          }
        }
      }
      if constexpr (kReal) {
        if (restricted_ && !collective) {
          restricted_->ApplyBlock(
              ArrayColumnMatrix(std::span<const T>(x), dimension_, width),
              output.SliceAxis(1, NDArraySlice::Range(col, col + width)));
          col += width;
          continue;
        }
      }
      const auto y = image_.Span().first(x.size());
      if (collective) {
        context->Sum(x);
        context->Sum(y, [&] { Multiply(x, y, width, rank, ranks); });
      } else {
        Multiply(x, y, width, rank, ranks);
      }
      for (auto j = 0UZ; j < width; ++j) {
        for (auto i = 0UZ; i < output.shape()[0]; ++i) {
          T z{};
          if (mapping_.empty()) {
            z = y[j * dimension_ + first_row_ + i];
          } else if constexpr (!projected) {
            z = y[j * dimension_ + mapping_[i]];
          } else {
            for (const auto& [row, w] : mapping_[i]) {
              if (w != T{}) {
                z += ArrayConjugate(w) * y[j * dimension_ + row];
              }
            }
          }
          if constexpr (std::is_same_v<Scalar, double>) {
            output.At({i, col + j}) = core_ * read(i, col + j) + std::real(z);
          } else {
            output.At({i, col + j}) = core_ * read(i, col + j) + z;
          }
        }
      }
      col += width;
    }
  }

 private:
  static constexpr std::size_t kRootBatch = 3;
  static constexpr std::size_t kPanelLanes = 256;

  // A full batch that fits in one window gains little from sorting.
  // Retain the original channel and reduction order for these small sectors.
  bool GroupSources() const {
    return dimension_ > kPanelLanes / kRootBatch;
  }

  template <class H, class Decode>
  void PrepareFactors(const H& h, std::span<const Irrep> labels, Irrep total,
                      std::size_t rows, Decode decode,
                      CISpatialSectorSelection sector, bool product_order,
                      BudgetAllocator<true>& budget) {
    const auto allocator = budget.GetAllocator();
    const auto modes = h.Modes();
    constexpr bool spatial = requires { h.AlphaModes(); };
    std::pmr::vector<Irrep> identity(&resource_);
    if (labels.empty()) {
      identity.assign(modes, Group::kIdentity);
      labels = identity;
    }

    auto cut = modes / 2;
    auto lower = h.electrons - std::min(h.electrons, modes - cut);
    auto upper = std::min(h.electrons, cut);
    if constexpr (spatial) {
      cut = h.AlphaModes();
      lower = upper = sector.alpha_electrons;
    }
    const std::array sides{labels.first(cut), labels.subspan(cut)};
    std::pmr::vector<std::array<Space, 2>> spaces(&resource_);
    std::pmr::vector<Block> blocks(&resource_);
    for (auto n = lower; n <= upper; ++n) {
      spaces.push_back({Space(sides[0], n, allocator, budget.AvailableBytes()),
                        Space(sides[1], h.electrons - n, allocator,
                              budget.AvailableBytes())});
      const auto& axis = spaces.back();
      for (Irrep g = 0; g < Group::kIrrepCount; ++g) {
        const auto f = Space::Product(total, Group::Dual(g));
        const auto a = axis[0].Dimension(g), b = axis[1].Dimension(f);
        if (a && b) {
          blocks.push_back({dimension_, {a, b}, {n, h.electrons - n}, {g, f}});
          dimension_ = ArraySizeAdd(dimension_, ArrayMultiply(a, b));
        }
      }
    }
    ArrayRequire(
        ArrayMultiply(dimension_, 2 * sizeof(T)) <= budget.AvailableBytes(),
        ArrayErrorCode::kWorkspace);
    const auto words = [](auto side) {
      return CIDeterminantSpace::Words(side.size());
    };
    auto l = AllocateSolverBuffer<Word>(allocator, words(sides[0]));
    auto r = AllocateSolverBuffer<Word>(allocator, words(sides[1]));
    const std::array bits{l.Span(), r.Span()};
    // The public basis may have a different string order or a two-component
    // double-group/Kramers projection. Transform the owner rows only.
    if (!product_order) {
      ArrayRequire(
          ArrayMultiply(rows, sizeof(BasisRow)) <= budget.AvailableBytes(),
          ArrayErrorCode::kWorkspace);
      mapping_.resize(rows);
    }
    for (auto i = 0UZ; i < mapping_.size(); ++i) {
      std::array<Component, 2> row{};
      std::size_t used = 0;
      decode(first_row_ + i, [&](std::span<const Word> det, T value) {
        if (value == T{}) {
          return;
        }
        std::ranges::fill(bits[0], 0);
        std::ranges::fill(bits[1], 0);
        std::size_t n = 0;
        Irrep g = Group::kIdentity;
        for (auto p = CIDeterminantSpace::NextMode(det, modes, 0, true);
             p < modes;
             p = CIDeterminantSpace::NextMode(det, modes, p + 1, true)) {
          if (p < cut) {
            ++n;
            g = Space::Product(g, labels[p]);
            CIDeterminantSpace::Toggle(bits[0], p);
          } else {
            CIDeterminantSpace::Toggle(bits[1], p - cut);
          }
        }
        const auto it = std::ranges::find_if(blocks, [&](const Block& b) {
          return b.electrons[0] == n && b.irrep[0] == g;
        });
        ArrayRequire(used < 2 && it != blocks.end(), ArrayErrorCode::kLayout);
        const auto& axis = spaces[n - lower];
        row[used++] = {it->start + axis[0].Rank(g, bits[0]) * it->size[1] +
                           axis[1].Rank(it->irrep[1], bits[1]),
                       value};
      });
      ArrayRequire(used != 0, ArrayErrorCode::kLayout);
      if constexpr (projected) {
        mapping_[i] = row;
      } else {
        mapping_[i] = row[0].index;
      }
    }

    if constexpr (!spatial && !projected) {
      if (h.electrons && modes <= CIDeterminantSpace::kWordBits) {
        diagonal_weights_ = AllocateSolverBuffer<double>(
            allocator, PairCount(modes, PairKind::kSymmetric));
        std::ranges::fill(diagonal_weights_.Span(), 0.);
      }
    }
    for (auto d = 1UZ; d <= std::min(2UZ, h.electrons); ++d) {
      for (auto c = 0UZ; c <= d; ++c) {
        for (auto a = 0UZ; a <= d; ++a) {
          if (spatial && c != a) {
            continue;
          }
          const Pair create{c, d - c}, remove{a, d - a};
          // Put the triple operator on the GEMM reduction side, keeping
          // the output panel at most quadratic in the number of modes.
          const std::size_t u = c + a < d, v = 1 - u;
          for (Irrep g = 0; g < Group::kIrrepCount; ++g) {
            std::pmr::vector<Channel> left(&resource_), right(&resource_);
            const auto start = weights_.size();
            for (const auto& from : blocks) {
              if (from.electrons[0] < a || from.electrons[1] < d - a) {
                continue;
              }
              const auto ng = Space::Product(from.irrep[0], g);
              const auto target =
                  std::ranges::find_if(blocks, [&](const Block& b) {
                    return b.electrons[0] == from.electrons[0] - a + c &&
                           b.irrep[0] == ng;
                  });
              if (target == blocks.end()) {
                continue;
              }
              const auto& to = *target;
              if (left.empty()) {
                Channels(left, sides[u], create[u], remove[u],
                         u ? Group::Dual(g) : g);
                Channels(right, sides[v], create[v], remove[v],
                         v ? Group::Dual(g) : g);
                if (left.empty() || right.empty()) {
                  break;
                }
                AppendWeights(h, left, right, u, cut, d, c, a);
              }
              // Move B past A's annihilators. Each odd B monomial also
              // contributes the parity of the source A string.
              const auto sign =
                  ((c + a) & 1) && ((a + from.electrons[0]) & 1) ? -1 : 1;
              auto& term = terms_.emplace_back(
                  Term{from, to, u, start, right.size(), sign, Links(resource_),
                       Links(resource_)});
              const auto& src = spaces[from.electrons[0] - lower];
              const auto& dst = spaces[to.electrons[0] - lower];
              Connect(term.left, to.size[u], dst[u], to.irrep[u], src[u],
                      from.irrep[u], left, create[u], remove[u], bits[u], true);
              if (create[v] + remove[v]) {
                Connect(term.right, from.size[v], src[v], from.irrep[v], dst[v],
                        to.irrep[v], right, create[v], remove[v], bits[v],
                        false);
              }
              if (term.left.edges.empty() ||
                  (!term.right.offsets.empty() && term.right.edges.empty())) {
                terms_.pop_back();
                continue;
              }
              max_rows_ = std::max(max_rows_, to.size[u]);
              if (term.right.offsets.empty() && FuseAxis(term, budget)) {
                continue;
              }
              for (auto i = 0UZ; i < to.size[u]; ++i) {
                const auto count = term.left.Row(i).size();
                max_weights_ =
                    std::max(max_weights_, ArrayMultiply(count, term.columns));
                lane_size_ =
                    std::max(lane_size_, ArraySizeAdd(count, term.columns));
              }
              max_width_ = std::max(max_width_, from.size[v]);
            }
          }
        }
      }
    }
  }

  // Channels are sorted by creation tuple. Consume each borrowed pair
  // row before requesting the next one, including in the transfer sectors.
  template <class H>
  void AppendWeights(const H& h, std::span<const Channel> left,
                     std::span<const Channel> right, std::size_t u,
                     std::size_t cut, std::size_t degree, std::size_t create,
                     std::size_t remove) {
    const auto start = weights_.size();
    weights_.resize(
        ArraySizeAdd(start, ArrayMultiply(left.size(), right.size())));
    const auto tuple = [&](const Pair& x, const Pair& y, std::size_t count) {
      const auto& l = u ? y : x;
      const auto& r = u ? x : y;
      return Pair{count ? l[0] : cut + r[0],
                  count == 2 ? l[1] : cut + r[1 - count]};
    };
    const auto next = [](auto axis, std::size_t first) {
      auto end = first + 1;
      while (end < axis.size() && axis[end].create == axis[first].create) {
        ++end;
      }
      return end;
    };
    for (auto i = 0UZ; i < left.size();) {
      const auto ie = next(left, i);
      for (auto j = 0UZ; j < right.size();) {
        const auto je = next(right, j);
        const auto [p, q] = tuple(left[i].create, right[j].create, create);
        std::span<const decltype(h.OneBody(0, 0))> row;
        if constexpr (requires { h.pair_rows; }) {
          if (degree == 2 && h.pair_rows) {
            row =
                h.pair_rows->ReadRow(PairIndex(q, p, PairKind::kAntisymmetric));
          }
        }
        for (auto x = i; x < ie; ++x) {
          for (auto y = j; y < je; ++y) {
            const auto [r, s] = tuple(left[x].remove, right[y].remove, remove);
            const auto value =
                degree == 1   ? h.OneBody(p, r)
                : row.empty() ? h.Antisymmetrized(p, q, r, s)
                              : row[PairIndex(s, r, PairKind::kAntisymmetric)];
            // Keep h_pp and <pq||pq> while the borrowed row is live.
            if (diagonal_weights_.Size() && p == r && (degree == 1 || q == s)) {
              diagonal_weights_.Data()[PairIndex(degree == 1 ? p : q, p,
                                                 PairKind::kSymmetric)] =
                  std::real(value);
            }
            auto& w = weights_[start + x * right.size() + y];
            if constexpr (std::is_same_v<T, double>) {
              w = std::real(value);
            } else {
              w = value;
            }
          }
        }
        j = je;
      }
      i = ie;
    }
  }

  // Merge spectators of a pure one-axis operator when the single-string
  // matrix costs less than its sparse edges. Never build the product H.
  bool FuseAxis(Term& term, BudgetAllocator<true>& budget) {
    const auto u = term.axis;
    const auto n = term.to.size[u];
    if (term.to.size[1 - u] == 1 || n > BlasCapabilities::kIntegerLimit ||
        term.to.size[1 - u] > BlasCapabilities::kIntegerLimit) {
      return false;
    }
    auto& out = *std::ranges::find_if(terms_, [&](const Term& t) {
      return &t == &term ||
             (t.matrix.Size() && t.to.start == term.to.start && t.axis == u);
    });
    if (&out == &term) {
      const auto capacity = std::min(budget.AvailableBytes(),
                                     term.left.edges.capacity() * sizeof(Edge));
      if (n > capacity / sizeof(T) / n) {
        return false;
      }
      out.matrix = AllocateSolverBuffer<T>(budget.GetAllocator(), n * n);
      std::ranges::fill(out.matrix.Span(), T{});
    }
    for (auto i = 0UZ; i < n; ++i) {
      for (const auto& edge : term.left.Row(i)) {
        const auto weight = weights_[term.first + edge.ChannelIndex()];
        out.matrix.Data()[i * n + edge.row] +=
            edge.Negative() ? -weight : weight;
      }
    }
    if (&out == &term) {
      term.left = Links(resource_);
    } else {
      terms_.pop_back();
    }
    return true;
  }

  // A build without a guaranteed single-thread, concurrent BLAS uses the
  // same native fallback as the real spatial kernel.
  template <BlasOperation a, BlasOperation b>
  static void Gemm(std::size_t m, std::size_t n, std::size_t k, const T* x,
                   std::size_t ldx, const T* w, std::size_t ldw, T beta, T* y,
                   std::size_t ldy) {
    if constexpr (EinsumExecutionPolicy{}.AllowsOuter()) {
      // For tiny complex transfers, packing costs more than the product.
      if constexpr (std::is_same_v<T, std::complex<double>>) {
        if (m <= 32 && n <= 32 && k <= 32 && m * n * k <= 256) {
          BlasNativeGemm<T, a, b>(m, n, k, T{1}, x, ldx, w, ldw, beta, y, ldy);
          return;
        }
      }
#if defined(AUTOQC_RUNTIME_SIMD)
      if constexpr (BlasCapabilitiesFor<T>().backend == BlasBackend::kNative) {
        static const auto kGemm = BlasRuntimeGemm<T>();
        ArrayRequire(kGemm(a, b, m, n, k, T{1}, x, ldx, w, ldw, beta, y, ldy),
                     ArrayErrorCode::kBackend);
        return;
      }
#endif
      ArrayRequire(BlasGemm(a, b, m, n, k, T{1}, x, ldx, w, ldw, beta, y, ldy),
                   ArrayErrorCode::kBackend);
    } else {
      BlasNativeGemm<T, a, b>(m, n, k, T{1}, x, ldx, w, ldw, beta, y, ldy);
    }
  }

  void Multiply(std::span<const T> x, std::span<T> y, std::size_t width,
                std::size_t rank, std::size_t ranks) {
    std::ranges::fill(y, T{});
    if constexpr (kReal) {
      if (restricted_) {
        restricted_->ApplyRows(ArrayColumnMatrix(x, dimension_, width),
                               ArrayColumnMatrix(y, dimension_, width), rank,
                               ranks);
        return;
      }
    }
    // Row ownership is identical for all terms in a sweep. Only the change
    // of primary axis needs a barrier.
    for (auto u = 0UZ; u < 2; ++u) {
      ForEachWorker(threads_, [&](int id, int team) {
        const BlasThreadScope scope(1);
        for (const auto& term : terms_) {
          if (term.axis != u) {
            continue;
          }
          const auto rows = term.to.size[u];
          const auto base = PartitionOffset(rows, ranks, rank);
          const auto local = PartitionOffset(rows, ranks, rank + 1) - base;
          const auto begin =
              base + PartitionOffset(local, as<std::size_t>(team),
                                     as<std::size_t>(id));
          const auto end = base + PartitionOffset(local, as<std::size_t>(team),
                                                  as<std::size_t>(id + 1));
          if (begin == end) {
            continue;
          }
          if (term.matrix.Size()) {
            const auto [a, b] = term.to.size;
            const auto* w = term.matrix.Data() + begin * rows;
            constexpr auto none = BlasOperation::kNone,
                           tr = BlasOperation::kTranspose;
            for (auto j = 0UZ; j < width; ++j) {
              const auto* in = x.data() + term.to.start + dimension_ * j;
              auto* out = y.data() + term.to.start + dimension_ * j;
              if (u) {
                Gemm<none, tr>(a, end - begin, b, in, b, w, b, T{1},
                               out + begin, b);
              } else {
                Gemm<none, none>(end - begin, b, a, w, a, in, b, T{1},
                                 out + begin * b, b);
              }
            }
          } else {
            for (auto i = begin; i < end; ++i) {
              Contract(term, i, width, x.data(), y.data(),
                       scratch_.Data() + stride_ * as<std::size_t>(id));
            }
          }
        }
      });
    }
  }

  static void Channels(std::pmr::vector<Channel>& out,
                       std::span<const Irrep> labels, std::size_t create,
                       std::size_t remove, Irrep transfer) {
    const auto pairs = [&](std::size_t count, auto visit) {
      if (!count) {
        visit(Pair{}, Group::kIdentity);
      }
      for (auto p = 0UZ; count && p < labels.size(); ++p) {
        if (count == 1) {
          visit(Pair{p, 0}, labels[p]);
        } else {
          for (auto q = p + 1; q < labels.size(); ++q) {
            visit(Pair{p, q}, Space::Product(labels[p], labels[q]));
          }
        }
      }
    };
    pairs(create, [&](Pair c, Irrep x) {
      pairs(remove, [&](Pair a, Irrep y) {
        if (Space::Product(x, Group::Dual(y)) == transfer) {
          out.push_back({c, a});
        }
      });
    });
  }

  // The primary axis gathers incoming edges, the secondary scatters outgoing
  // ones. Reversing a string operation preserves its real fermionic sign.
  void Connect(Links& links, std::size_t count, const Space& src, Irrep g,
               const Space& dst, Irrep f, std::span<const Channel> channels,
               std::size_t create, std::size_t remove, std::span<Word> bits,
               bool reverse) const {
    if (reverse) {
      std::swap(create, remove);
    }
    links.offsets.reserve(ArraySizeAdd(count, 1));
    links.offsets.push_back(0);
    for (auto row = 0UZ; row < count; ++row) {
      src.UnrankInto(g, row, bits);
      for (auto j = 0UZ; j < channels.size(); ++j) {
        const auto& c = reverse ? channels[j].remove : channels[j].create;
        const auto& a = reverse ? channels[j].create : channels[j].remove;
        int sign = 1;
        std::size_t r = 0, p = 0;
        const auto flip = [&](std::size_t i, bool occupied) {
          constexpr auto width = CIDeterminantSpace::kWordBits;
          if (as<bool>(bits[i / width] & (Word{1} << (i % width))) !=
              occupied) {
            return false;
          }
          sign *= CIDeterminantSpace::Phase(bits, i);
          CIDeterminantSpace::Toggle(bits, i);
          return true;
        };
        while (r < remove && flip(a[r], true)) {
          ++r;
        }
        if (r == remove) {
          while (p < create && flip(c[create - 1 - p], false)) {
            ++p;
          }
          if (p == create) {
            links.edges.push_back(
                {dst.Rank(f, bits), 2 * j + as<unsigned>(sign < 0)});
          }
        }
        while (p) {
          CIDeterminantSpace::Toggle(bits, c[create - p--]);
        }
        while (r) {
          CIDeterminantSpace::Toggle(bits, a[--r]);
        }
      }
      // Several occupied spectators can give the same incoming string.
      if (GroupSources() && reverse && create && remove &&
          create + remove <= 3) {
        std::ranges::sort(std::span(links.edges).subspan(links.offsets.back()),
                          {}, &Edge::row);
      }
      links.offsets.push_back(links.edges.size());
    }
  }

  void PrepareScratch(std::size_t roots, int threads,
                      BudgetAllocator<true>& budget) {
    const auto allocator = budget.GetAllocator();
    const auto available = budget.AvailableBytes() / sizeof(T);
    const auto per_root =
        ArraySizeAdd(ArrayMultiply(dimension_, 2), lane_size_);
    ArrayRequire(ArraySizeAdd(max_weights_, per_root) <= available,
                 ArrayErrorCode::kWorkspace);
    roots_ = std::min(roots, kRootBatch);
    if (per_root) {
      roots_ = std::min(roots_, (available - max_weights_) / per_root);
    }
    const auto length = ArrayMultiply(dimension_, roots_);
    input_ = AllocateSolverBuffer<T>(allocator, length);
    image_ = AllocateSolverBuffer<T>(allocator, length);
    const auto room = budget.AvailableBytes() / sizeof(T);
    const auto minimum =
        ArraySizeAdd(max_weights_, ArrayMultiply(lane_size_, roots_));
    threads_ = TaskTeamPlan::Prepare(max_rows_, threads, 0, minimum, room)
                   .outer_workers;
    if (!minimum) {
      return;
    }
    lanes_ = std::min(
        {(room / as<std::size_t>(threads_) - max_weights_) / lane_size_,
         ArrayMultiply(max_width_, roots_), kPanelLanes,
         BlasCapabilities::kIntegerLimit});
    ArrayRequire(
        lanes_ >= roots_ && lane_size_ <= BlasCapabilities::kIntegerLimit,
        ArrayErrorCode::kWorkspace);
    stride_ = max_weights_ + lane_size_ * lanes_;
    scratch_ =
        AllocateSolverBuffer<T>(allocator, stride_ * as<std::size_t>(threads_));
  }

  void Contract(const Term& t, std::size_t i, std::size_t width, const T* x,
                T* y, T* scratch) const {
    const auto edges = t.left.Row(i);
    if (edges.empty()) {
      return;
    }
    const auto n = t.columns, u = t.axis;
    const bool grouped = GroupSources();
    const auto repeat = [&](std::size_t e) {
      return grouped && e && edges[e].row == edges[e - 1].row;
    };
    const auto& src = t.from;
    const auto& dst = t.to;
    const auto size = src.size[1 - u];
    const auto in_step = u ? src.size[1] : 1;
    const auto out_step = u ? dst.size[1] : 1;
    auto* out = y + dst.start + i * (u ? 1 : dst.size[1]);
    // Fold repeated source columns into the signed weights before GEMM.
    std::size_t k = 0;
    for (auto e = 0UZ; e < edges.size(); ++e) {
      const auto* w = weights_.data() + t.first + edges[e].ChannelIndex() * n;
      const bool positive = (t.sign < 0) == edges[e].Negative();
      if (repeat(e)) {
        auto* row = scratch + (k - 1) * n;
        for (auto v = 0UZ; v < n; ++v) {
          row[v] += positive ? w[v] : -w[v];
        }
      } else {
        auto* row = scratch + k++ * n;
        if (positive) {
          std::copy_n(w, n, row);
        } else {
          for (auto v = 0UZ; v < n; ++v) {
            row[v] = -w[v];
          }
        }
      }
    }
    auto* block = scratch + k * n;
    auto* panel = block + k * lanes_;
    const auto window = lanes_ / width;
    for (auto begin = 0UZ; begin < size; begin += window) {
      const auto count = std::min(window, size - begin);
      const auto m = count * width;
      auto* column = block;
      for (auto e = 0UZ; e < edges.size(); ++e) {
        if (repeat(e)) {
          continue;
        }
        const auto* in = x + src.start + edges[e].row * (u ? 1 : src.size[1]) +
                         begin * in_step;
        for (auto b = 0UZ; b < width; ++b) {
          auto* row = column + b * count;
          const auto* values = in + b * dimension_;
          if (!u) {
            std::copy_n(values, count, row);
          } else {
            for (auto j = 0UZ; j < count; ++j) {
              row[j] = values[j * in_step];
            }
          }
        }
        column += m;
      }
      // Plain transpose in both layouts. Only the basis transform conjugates.
      if (grouped) {
        Gemm<BlasOperation::kTranspose, BlasOperation::kNone>(
            n, m, k, scratch, n, block, m, T{}, panel, m);
      } else {
        Gemm<BlasOperation::kTranspose, BlasOperation::kNone>(
            m, n, k, block, m, scratch, n, T{}, panel, n);
      }
      const auto lane_step = grouped ? 1 : n;
      const auto channel_step = grouped ? m : 1;
      for (auto b = 0UZ; b < width; ++b) {
        auto* row = out + b * dimension_;
        const auto* values = panel + b * count * lane_step;
        if (t.right.offsets.empty()) {
          for (auto j = 0UZ; j < count; ++j) {
            row[(begin + j) * out_step] += values[j];
          }
        } else {
          for (auto j = 0UZ; j < count; ++j) {
            for (const auto& edge : t.right.Row(begin + j)) {
              const auto w =
                  values[edge.ChannelIndex() * channel_step + j * lane_step];
              row[edge.row * out_step] += edge.Negative() ? -w : w;
            }
          }
        }
      }
    }
  }

  PmrResource resource_;
  std::pmr::vector<Term> terms_;
  std::pmr::vector<T> weights_;
  [[no_unique_address]] std::conditional_t<kReal, std::optional<Restricted>,
                                           NoHops> restricted_{};
  std::pmr::vector<BasisRow> mapping_{&resource_};
  std::size_t first_row_;
  double core_;
  std::size_t dimension_ = 0, roots_ = 0, max_weights_ = 0, lane_size_ = 0,
              max_rows_ = 0, max_width_ = 0, lanes_ = 0, stride_ = 0;
  int threads_ = 1;
  Buffer<double> diagonal_weights_;
  Buffer<T> input_, image_, scratch_;
};

}  // namespace autoqc
#endif
