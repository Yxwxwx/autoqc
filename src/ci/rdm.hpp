#ifndef AUTOQC_CI_RDM_HPP
#define AUTOQC_CI_RDM_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory_resource>
#include <optional>
#include <span>
#include <vector>

#include "ci/space.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// Raw SGF order lists the creators and annihilators in their written order.
// The Gram matrix instead uses increasing lists for both removal channels.
template <std::size_t degree, LapackScalar T, class Emit, class Phase>
void CIRawHighRDMInto(std::size_t modes, std::size_t electrons,
                      std::size_t page_rows, bool share, Allocator allocator,
                      ExecutionContext* context, int root, Emit&& emit,
                      Phase&& phase, NDArray<T, 2 * degree> output) {
  static_assert(degree == 3 || degree == 4);
  using Word = CIDeterminantSpace::Word;
  const bool owns = !context || context->Rank() == root;
  if (electrons < degree) {
    if (owns) {
      FillInto(output, T{});
    }
    return;
  }

  struct Link {
    std::size_t spectator, channel;
    T amplitude;
  };
  struct Channel {
    std::size_t address;
    int sign;
  };
  PmrResource resource(allocator);
  std::pmr::vector<Link> left(&resource), right(&resource);
  Buffer<T> panels, gram;
  Buffer<Channel> ordered;
  std::size_t spectator_count = 0, channels = 0, tuples = 0;
  phase([&] {
    const CIDeterminantSpace spectators(modes, electrons - degree, allocator,
                                        kMaxAllocation);
    const CIDeterminantSpace removals(modes, degree, allocator, kMaxAllocation);
    spectator_count = spectators.Dimension();
    channels = removals.Dimension();
    ArrayRequire(channels <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
    page_rows =
        std::min({page_rows, spectator_count, BlasCapabilities::kIntegerLimit});
    ArrayRequire(page_rows != 0, ArrayErrorCode::kWorkspace);
    panels = AllocateSolverBuffer<T>(
        allocator,
        ArrayMultiply(share ? 1UZ : 2UZ, ArrayMultiply(channels, page_rows)));
    const auto words = CIDeterminantSpace::Words(modes);
    auto scratch = AllocateSolverBuffer<Word>(allocator, 2 * words);
    auto middle = scratch.Span().first(words);
    auto removed = scratch.Span().last(words);

    const auto prepare = [&](bool bra, std::pmr::vector<Link>& links) {
      const auto per_component =
          CIDeterminantSpace::Dimension(electrons, degree);
      auto capacity = 0UZ;
      emit(bra, [&](std::span<const Word>, T amplitude) {
        if (amplitude != T{}) {
          capacity = ArraySizeAdd(capacity, per_component);
        }
      });
      links.reserve(capacity);
      emit(bra, [&](std::span<const Word> bits, T amplitude) {
        if (amplitude == T{}) {
          return;
        }
        std::ranges::copy(bits, middle.begin());
        std::ranges::fill(removed, Word{});
        const auto remove = [&](auto&& self, std::size_t count,
                                std::size_t first, int sign) -> void {
          if (count == degree) {
            links.push_back({spectators.RankOccupation(middle),
                             removals.RankOccupation(removed),
                             T(sign) * amplitude});
            return;
          }
          for (auto p =
                   CIDeterminantSpace::NextMode(middle, modes, first, true);
               p < modes;
               p = CIDeterminantSpace::NextMode(middle, modes, p + 1, true)) {
            const auto next_sign = sign * CIDeterminantSpace::Phase(middle, p);
            CIDeterminantSpace::Toggle(middle, p);
            CIDeterminantSpace::Toggle(removed, p);
            self(self, count + 1, p + 1, next_sign);
            CIDeterminantSpace::Toggle(removed, p);
            CIDeterminantSpace::Toggle(middle, p);
          }
        };
        remove(remove, 0, 0, 1);
      });
      ArrayRequire(links.size() == capacity, ArrayErrorCode::kLayout);
      std::ranges::sort(links, {}, &Link::spectator);
    };
    prepare(true, left);
    if (!share) {
      prepare(false, right);
    }
    if (!owns) {
      return;
    }

    gram =
        AllocateSolverBuffer<T>(allocator, ArrayMultiply(channels, channels));
    std::ranges::fill(gram.Span(), T{});
    tuples = 1;
    for (auto i = 0UZ; i < degree; ++i) {
      tuples = ArrayMultiply(tuples, modes);
    }
    ordered = AllocateSolverBuffer<Channel>(allocator, tuples);
    for (auto flat = 0UZ; flat < tuples; ++flat) {
      auto address = flat;
      std::array<std::size_t, degree> indices{};
      std::ranges::fill(removed, Word{});
      int sign = 1;
      for (auto i = degree; i > 0; --i) {
        const auto p = address % modes;
        address /= modes;
        for (auto j = i; j < degree; ++j) {
          if (p == indices[j]) {
            sign = 0;
          } else if (p > indices[j]) {
            sign = -sign;
          }
        }
        indices[i - 1] = p;
        CIDeterminantSpace::Toggle(removed, p);
      }
      ordered.Data()[flat] = {sign ? removals.RankOccupation(removed) : 0,
                              sign};
    }
  });

  auto first = 0UZ, pending = 0UZ, left_index = 0UZ, right_index = 0UZ;
  const auto produce = [&]() -> std::optional<std::span<T>> {
    if (pending && owns) {
      const auto size = channels * pending;
      const NDArray<const T, 2> bra(panels.Span().first(size),
                                    {pending, channels});
      const NDArray<const T, 2> ket(
          share ? panels.Span().first(size) : panels.Span().subspan(size, size),
          {pending, channels});
      MatmulInto(bra.Adjoint(), ket,
                 NDArray<T, 2>(gram.Span(), {channels, channels}), {}, T{1},
                 T{1});
    }
    if (first == spectator_count) {
      return std::nullopt;
    }
    pending = std::min(page_rows, spectator_count - first);
    const auto size = pending * channels;
    const auto values = panels.Span().first(share ? size : 2 * size);
    std::ranges::fill(values, T{});
    const auto pack = [&](auto& links, std::size_t& index, std::span<T> panel) {
      while (index < links.size() && links[index].spectator < first + pending) {
        const auto& link = links[index++];
        panel[(link.spectator - first) * channels + link.channel] +=
            link.amplitude;
      }
    };
    pack(left, left_index, values.first(size));
    if (!share) {
      pack(right, right_index, values.last(size));
    }
    first += pending;
    return values;
  };
  if (context && context->Size() > 1) {
    context->template ReducePreparedPanels<T>(root, produce);
  } else {
    while (produce()) {
    }
  }

  phase([&] {
    if (!owns) {
      return;
    }
    constexpr int reversal = degree == 3 ? -1 : 1;
    for (auto i = 0UZ; i < tuples; ++i) {
      const auto [p, p_sign] = ordered.Data()[i];
      for (auto j = 0UZ; j < tuples; ++j) {
        const auto [q, q_sign] = ordered.Data()[j];
        output.data()[output.LinearOffset(i * tuples + j)] =
            p_sign && q_sign
                ? T(reversal * p_sign * q_sign) * gram.Data()[p * channels + q]
                : T{};
      }
    }
  });
}

}  // namespace autoqc
#endif  // AUTOQC_CI_RDM_HPP
