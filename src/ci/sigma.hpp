#ifndef AUTOQC_CI_SIGMA_HPP
#define AUTOQC_CI_SIGMA_HPP

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include "ci/integrals.hpp"
#include "ci/rdm.hpp"
#include "ci/space.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

inline std::size_t CIPanelMaskWords(std::size_t channels) {
  return channels / 64 + (channels % 64 != 0);
}

// Each spectator has one channel mask shared by all its trial-vector lanes.
template <class T>
std::size_t PackCIMaskedPanel(std::span<T> data,
                              std::span<const std::uint64_t> support,
                              std::size_t channels, std::size_t roots) {
  const auto words = CIPanelMaskWords(channels);
  auto used = 0UZ;
  for (std::size_t row = 0; row < support.size() / words; ++row) {
    const auto* mask = support.data() + row * words;
    for (std::size_t j = 0; j < roots; ++j) {
      const auto* values = data.data() + (row * roots + j) * channels;
      for (std::size_t w = 0; w < words; ++w) {
        for (auto bits = mask[w]; bits; bits &= bits - 1) {
          data[used++] = values[w * 64 + std::countr_zero(bits)];
        }
      }
    }
  }
  return used;
}

template <class T>
void ExpandCIMaskedPanel(std::span<T> data,
                         std::span<const std::uint64_t> support,
                         std::size_t channels, std::size_t roots,
                         std::size_t used) {
  const auto words = CIPanelMaskWords(channels);
  auto dest = support.size() / words * roots * channels;
  // Backward expansion keeps the remaining compact prefix readable.
  for (auto row = support.size() / words; row-- > 0;) {
    const auto* mask = support.data() + row * words;
    for (std::size_t j = 0; j < roots; ++j) {
      for (auto w = words; w-- > 0;) {
        const auto width = std::min(64UZ, channels - w * 64);
        auto bits = mask[w] << (64 - width);
        for (std::size_t c = 0; c < width; ++c) {
          data[--dest] = (bits >> 63) ? data[--used] : T{};
          bits <<= 1;
        }
      }
    }
  }
}

template <LapackScalar T, template <class> class H>
T CIDeterminantDiagonal(const H<T>& h,
                        std::span<const CIDeterminantSpace::Word> bits,
                        std::size_t modes) {
  const auto occupied = [&](std::size_t start) {
    return CIDeterminantSpace::NextMode(bits, modes, start, true);
  };
  T value(h.core_energy);
  for (auto q = occupied(0); q < modes; q = occupied(q + 1)) {
    value += h.OneBody(q, q);
    for (auto p = occupied(0); p < q; p = occupied(p + 1)) {
      value += h.Antisymmetrized(p, q, p, q);
    }
  }
  return value;
}

// The operator borrows immutable integrals. Its prepared bitstring is reused
// across calls, so callers use a separate operator for concurrent execution.
template <LapackScalar T, class H = CIHamiltonianView<T>>
class CIDeterminantOperator {
 public:
  static std::size_t Bytes(std::size_t modes, std::size_t electrons) {
    return ArraySizeAdd(CIDeterminantSpace::TableBytes(modes, electrons),
                        ArrayMultiply(CIDeterminantSpace::Words(modes),
                                      sizeof(CIDeterminantSpace::Word)));
  }

  CIDeterminantOperator(H hamiltonian, Allocator allocator,
                        std::size_t memory_limit)
      : hamiltonian_(hamiltonian),
        space_(CheckedModes(hamiltonian, memory_limit), hamiltonian.electrons,
               allocator, memory_limit),
        occupation_(AllocateSolverBuffer<CIDeterminantSpace::Word>(
            allocator, CIDeterminantSpace::Words(space_.Modes()))) {}

  const CIDeterminantSpace& Space() const {
    return space_;
  }

  void operator()(NDArray<const T, 1> x, NDArray<T, 1> y) {
    ApplyBlock({x.Storage(),
                {x.Size(), 1},
                {x.strides()[0], 0},
                x.Origin(),
                x.IsConjugated()},
               {y.Storage(), {y.Size(), 1}, {y.strides()[0], 0}, y.Origin()});
  }

  // Overwrites Y. Traverse each source and excitation once for the whole block.
  void ApplyBlock(NDArray<const T, 2> x, NDArray<T, 2> y) {
    ArrayRequire(x.shape()[0] == space_.Dimension() &&
                     y.shape()[0] == space_.Dimension() &&
                     x.shape()[1] == y.shape()[1],
                 ArrayErrorCode::kShape);
    CheckOutput(y, x);
    FillInto(y, T{});
    const auto columns = x.shape()[1];
    if (columns == 0) {
      return;
    }
    for (std::size_t source = 0; source < space_.Dimension(); ++source) {
      const auto x_offset =
          static_cast<std::ptrdiff_t>(source) * x.strides()[0];
      const auto accumulate = [&](std::size_t target, T value) {
        const auto y_offset =
            static_cast<std::ptrdiff_t>(target) * y.strides()[0];
        for (std::size_t j = 0; j < columns; ++j) {
          const auto column = static_cast<std::ptrdiff_t>(j);
          y.data()[y_offset + column * y.strides()[1]] +=
              value * x.Read(x_offset + column * x.strides()[1]);
        }
      };
      ForColumn(source, accumulate);
    }
  }

  // Visit H(target, source) in physical determinant order.
  template <class Emit>
  void ForColumn(std::size_t source, Emit&& emit) {
    auto bits = occupation_.Span();
    space_.UnrankInto(source, bits);
    emit(source, CIDeterminantDiagonal(hamiltonian_, bits, space_.Modes()));
    ForEachOneBody(bits, [&](auto p, auto q, int sign) {
      if (p == q) {
        return;
      }
      if constexpr (std::is_same_v<H, CISpatialHamiltonianView<T>>) {
        const auto alpha = hamiltonian_.AlphaModes();
        if ((p < alpha) != (q < alpha)) {
          return;
        }
      }
      auto value = hamiltonian_.OneBody(p, q);
      for (auto spectator = space_.Next(bits, 0, true);
           spectator < space_.Modes();
           spectator = space_.Next(bits, spectator + 1, true)) {
        if (spectator != p) {
          if constexpr (std::is_same_v<H, CISpatialHamiltonianView<T>>) {
            const auto [a, b] = std::minmax(p, spectator);
            const auto [c, d] = std::minmax(q, spectator);
            const auto term = hamiltonian_.Antisymmetrized(a, b, c, d);
            value += (p < spectator) == (q < spectator) ? term : -term;
          } else {
            value += hamiltonian_.Antisymmetrized(p, spectator, q, spectator);
          }
        }
      }
      if (value != T{}) {
        emit(space_.RankOccupation(bits), T(sign) * value);
      }
    });
    ForEachTwoBody<true>(bits, [&](auto p, auto q, auto r, auto s, int sign) {
      const auto value = hamiltonian_.Antisymmetrized(p, q, r, s);
      if (value != T{}) {
        emit(space_.RankOccupation(bits), T(sign) * value);
      }
    });
  }

  void DiagonalInto(NDArray<double, 1> output) {
    ArrayRequire(output.Size() == space_.Dimension(), ArrayErrorCode::kShape);
    CheckOutput(output);
    auto bits = occupation_.Span();
    for (std::size_t i = 0; i < output.Size(); ++i) {
      space_.UnrankInto(i, bits);
      output.At({i}) =
          std::real(CIDeterminantDiagonal(hamiltonian_, bits, space_.Modes()));
    }
  }

  // D[p,q] = <bra|a†q a_p|ket>. Overwrites the caller's output.
  void RDM1Into(NDArray<const T, 1> bra, NDArray<const T, 1> ket,
                NDArray<T, 2> output) {
    CheckDensity(bra, ket, output);
    auto bits = occupation_.Span();
    for (std::size_t from = 0; from < ket.Size(); ++from) {
      const T coefficient = ket.At({from});
      if (coefficient == T{}) {
        continue;
      }
      space_.UnrankInto(from, bits);
      ForEachOneBody(bits, [&](auto p, auto q, int sign) {
        const auto to = space_.RankOccupation(bits);
        output.At({q, p}) +=
            T(sign) * ArrayConjugate(bra.At({to})) * coefficient;
      });
    }
  }

  // G[p,q,r,s] = <bra|a†r a†s a_q a_p|ket>. Overwrites output.
  void RDM2Into(NDArray<const T, 1> bra, NDArray<const T, 1> ket,
                NDArray<T, 4> output) {
    CheckDensity(bra, ket, output);
    auto bits = occupation_.Span();
    for (std::size_t from = 0; from < ket.Size(); ++from) {
      const T coefficient = ket.At({from});
      if (coefficient == T{}) {
        continue;
      }
      space_.UnrankInto(from, bits);
      ForEachTwoBody(bits, [&](auto p, auto q, auto r, auto s, int sign) {
        const auto to = space_.RankOccupation(bits);
        const T value = T(sign) * ArrayConjugate(bra.At({to})) * coefficient;
        output.At({r, s, p, q}) += value;
        output.At({s, r, q, p}) += value;
        output.At({r, s, q, p}) -= value;
        output.At({s, r, p, q}) -= value;
      });
    }
  }

  // Packed colex Gram RDM/TRDM of degree k in [1, 4]:
  //   output[P, Q] = <bra | a†_{p_1}...a†_{p_k} a_{q_k}...a_{q_1} | ket>.
  template <std::size_t degree>
  void PackedRDMInto(NDArray<const T, 1> bra, NDArray<const T, 1> ket,
                     NDArray<T, 2> output, Allocator allocator,
                     std::size_t page_rows = 256) {
    static_assert(degree >= 1 && degree <= 4);
    ArrayRequire(
        bra.Size() == space_.Dimension() && ket.Size() == space_.Dimension(),
        ArrayErrorCode::kShape);
    CheckOutput(output, bra, ket);
    const bool share = bra.data() == ket.data() && bra.Size() == ket.Size() &&
                       bra.strides()[0] == ket.strides()[0] &&
                       bra.IsConjugated() == ket.IsConjugated();
    const auto emit = [&](bool left, auto&& use) {
      const auto amplitudes = left ? bra : ket;
      auto bits = occupation_.Span();
      for (std::size_t row = 0; row < amplitudes.Size(); ++row) {
        const T amp = amplitudes.At({row});
        if (amp == T{}) {
          continue;
        }
        space_.UnrankInto(row, bits);
        use(bits, amp);
      }
    };
    CIPackedRDMInto<degree>(
        space_.Modes(), space_.Electrons(), page_rows, share, allocator,
        nullptr, 0, emit, [](auto&& work) { work(); }, output);
  }

 private:
  using Word = CIDeterminantSpace::Word;
  static std::size_t CheckedModes(const H& hamiltonian,
                                  std::size_t memory_limit) {
    hamiltonian.Validate();
    const auto modes = hamiltonian.Modes();
    ArrayRequire(Bytes(modes, hamiltonian.electrons) <= memory_limit,
                 ArrayErrorCode::kWorkspace);
    return modes;
  }

  template <class Out, class... In>
  void CheckOutput(Out output, In... input) const {
    if constexpr (std::is_same_v<H, CISpatialHamiltonianView<T>>) {
      ArrayCheckOutput(output, hamiltonian_.one_body[0],
                       hamiltonian_.one_body[1], hamiltonian_.same_spin[0],
                       hamiltonian_.same_spin[1], hamiltonian_.mixed_spin,
                       input...);
      for (const auto& identity : hamiltonian_.orbitals) {
        ArrayCheckScratch(identity.columns, output);
        ArrayCheckScratch(identity.frozen_columns, output);
      }
    } else {
      ArrayCheckOutput(output, hamiltonian_.one_body, hamiltonian_.chemists,
                       input...);
      if (hamiltonian_.pair_integrals) {
        ArrayCheckOutput(output, *hamiltonian_.pair_integrals);
      }
      if (hamiltonian_.pair_rows) {
        ArrayCheckScratch(hamiltonian_.pair_rows->cache, output);
        ArrayCheckScratch(hamiltonian_.pair_rows->diagonal, output);
      }
      if (hamiltonian_.pair_blocks) {
        ArrayCheckScratch(hamiltonian_.pair_blocks->values, output);
        ArrayCheckScratch(hamiltonian_.pair_blocks->addresses, output);
        ArrayCheckScratch(hamiltonian_.pair_blocks->layout, output);
      }
      ArrayCheckScratch(hamiltonian_.identity.columns, output);
      ArrayCheckScratch(hamiltonian_.identity.frozen_columns, output);
    }
  }

  template <std::size_t rank>
  void CheckDensity(NDArray<const T, 1> bra, NDArray<const T, 1> ket,
                    NDArray<T, rank> output) const {
    ArrayRequire(bra.Size() == space_.Dimension() &&
                     ket.Size() == space_.Dimension() &&
                     std::ranges::all_of(
                         output.shape(),
                         [&](auto dim) { return dim == space_.Modes(); }),
                 ArrayErrorCode::kShape);
    CheckOutput(output, bra, ket);
    FillInto(output, T{});
  }

  template <class Function>
  void ForEachOneBody(std::span<Word> bits, Function&& apply) const {
    const auto modes = space_.Modes();
    for (auto q = space_.Next(bits, 0, true); q < modes;
         q = space_.Next(bits, q + 1, true)) {
      const auto remove = CIDeterminantSpace::Phase(bits, q);
      CIDeterminantSpace::Toggle(bits, q);
      for (auto p = space_.Next(bits, 0, false); p < modes;
           p = space_.Next(bits, p + 1, false)) {
        const auto sign = remove * CIDeterminantSpace::Phase(bits, p);
        CIDeterminantSpace::Toggle(bits, p);
        apply(p, q, sign);
        CIDeterminantSpace::Toggle(bits, p);
      }
      CIDeterminantSpace::Toggle(bits, q);
    }
  }

  template <bool disjoint = false, class Function>
  void ForEachTwoBody(std::span<Word> bits, Function&& apply) const {
    const auto modes = space_.Modes();
    constexpr bool conserve_spin =
        disjoint && std::is_same_v<H, CISpatialHamiltonianView<T>>;
    const auto alpha = [&] {
      if constexpr (conserve_spin) {
        return hamiltonian_.AlphaModes();
      } else {
        return modes;
      }
    }();
    if constexpr (conserve_spin) {
      if (bits.size() == 1) {
        constexpr auto kBits = CIDeterminantSpace::kWordBits;
        const auto occupied = bits.front();
        const auto mask = ~Word{0} >> (kBits - modes);
        const auto alpha_mask =
            alpha == kBits ? ~Word{0} : (Word{1} << alpha) - 1;
        const auto empty = mask & ~occupied;
        const auto spin_empty = [&](std::size_t orbital) {
          return empty & (orbital < alpha ? alpha_mask : ~alpha_mask);
        };
        const auto below = [](Word state, Word bit) {
          return std::popcount(state & (bit - 1));
        };
        // Disjoint creation uses the original empty orbitals. Preserve the
        // r, s, q, p visit order and apply creation from right to left.
        for (auto r_set = occupied; r_set; r_set &= r_set - 1) {
          const auto r = static_cast<std::size_t>(std::countr_zero(r_set));
          const auto rb = Word{1} << r;
          for (auto s_set = r_set & (r_set - 1); s_set; s_set &= s_set - 1) {
            const auto s = static_cast<std::size_t>(std::countr_zero(s_set));
            const auto sb = Word{1} << s;
            const auto removed = occupied ^ rb ^ sb;
            const auto phase = below(occupied, rb) + below(occupied, sb) - 1;
            for (auto q_set = spin_empty(s); q_set; q_set &= q_set - 1) {
              const auto q = static_cast<std::size_t>(std::countr_zero(q_set));
              const auto qb = Word{1} << q;
              const auto right = phase + below(removed, qb);
              for (auto p_set = spin_empty(r) & (qb - 1); p_set;
                   p_set &= p_set - 1) {
                const auto p =
                    static_cast<std::size_t>(std::countr_zero(p_set));
                const auto pb = Word{1} << p;
                bits.front() = removed | qb | pb;
                const auto sign = ((right + below(removed, pb)) & 1) ? -1 : 1;
                apply(p, q, r, s, sign);
              }
            }
          }
        }
        bits.front() = occupied;
        return;
      }
    }
    for (auto r = space_.Next(bits, 0, true); r < modes;
         r = space_.Next(bits, r + 1, true)) {
      const auto remove_r = CIDeterminantSpace::Phase(bits, r);
      CIDeterminantSpace::Toggle(bits, r);
      for (auto s = space_.Next(bits, r + 1, true); s < modes;
           s = space_.Next(bits, s + 1, true)) {
        const auto remove = remove_r * CIDeterminantSpace::Phase(bits, s);
        CIDeterminantSpace::Toggle(bits, s);
        // Visit canonical p<q pairs, applying creation right-to-left.
        const auto q_first = conserve_spin && s >= alpha ? alpha : 0UZ;
        const auto q_end = conserve_spin && s < alpha ? alpha : modes;
        const auto p_first = conserve_spin && r >= alpha ? alpha : 0UZ;
        for (auto q = space_.Next(bits, q_first, false); q < q_end;
             q = space_.Next(bits, q + 1, false)) {
          if constexpr (disjoint) {
            if (q == r || q == s) {
              continue;
            }
          }
          const auto create_q = remove * CIDeterminantSpace::Phase(bits, q);
          CIDeterminantSpace::Toggle(bits, q);
          const auto p_end =
              conserve_spin && r < alpha ? std::min(alpha, q) : q;
          for (auto p = space_.Next(bits, p_first, false); p < p_end;
               p = space_.Next(bits, p + 1, false)) {
            if constexpr (disjoint) {
              if (p == r || p == s) {
                continue;
              }
            }
            const auto sign = create_q * CIDeterminantSpace::Phase(bits, p);
            CIDeterminantSpace::Toggle(bits, p);
            apply(p, q, r, s, sign);
            CIDeterminantSpace::Toggle(bits, p);
          }
          CIDeterminantSpace::Toggle(bits, q);
        }
        CIDeterminantSpace::Toggle(bits, s);
      }
      CIDeterminantSpace::Toggle(bits, r);
    }
  }

  H hamiltonian_;
  CIDeterminantSpace space_;
  Buffer<Word> occupation_;
};

template <LapackScalar T>
CIDeterminantOperator(CIHamiltonianView<T>, Allocator, std::size_t)
    -> CIDeterminantOperator<T>;

}  // namespace autoqc
#endif  // AUTOQC_CI_SIGMA_HPP
