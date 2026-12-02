#ifndef AUTOQC_CI_RDM_HPP
#define AUTOQC_CI_RDM_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <optional>
#include <span>
#include <vector>

#include "ci/abelian_space.hpp"
#include "ci/csf_space.hpp"
#include "ci/space.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// Exact binomial coefficient C(n, k) for particle colex indexing (0 if n < k).
constexpr std::size_t CIParticleCombination(std::size_t n, std::size_t k) {
  if (k > n) {
    return 0;
  }
  const std::size_t m = std::min(k, n - k);
  std::size_t result = 1;
  for (std::size_t i = 1; i <= m; ++i) {
    result = result * (n - m + i) / i;
  }
  return result;
}

// Packed colex Gram matrix of degree k in [1, 4]:
//   output[P, Q] = <bra | a†_{p_1} ... a†_{p_k} a_{q_k} ... a_{q_1} | ket>
//                = <(a_{p_k}...a_{p_1}) bra, (a_{q_k}...a_{q_1}) ket>,
// where P = sum_{j=0}^{k-1} C(p_j, j+1) and Q = sum_{j=0}^{k-1} C(q_j, j+1)
// (strict particle colexicographic order, matching WickContractionInput::Packed
//  for all modes >= degree including degree > modes / 2).
template <std::size_t degree, LapackScalar T, class Emit, class Phase>
void CIPackedRDMInto(std::size_t modes, std::size_t electrons,
                     std::size_t page_rows, bool share, Allocator allocator,
                     ExecutionContext* context, int root, Emit&& emit,
                     Phase&& phase, NDArray<T, 2> output) {
  static_assert(degree >= 1 && degree <= 4);
  using Word = CIDeterminantSpace::Word;
  const bool owns = !context || context->Rank() == root;
  const auto channels =
      degree <= modes ? CIDeterminantSpace::Dimension(modes, degree) : 0UZ;
  phase([&] {
    if (owns) {
      ArrayRequire(
          output.shape()[0] == channels && output.shape()[1] == channels,
          ArrayErrorCode::kShape);
      ArrayCheckOutput(output);
    } else {
      ArrayRequire(!output.Size(), ArrayErrorCode::kShape);
    }
  });
  if (electrons < degree || channels == 0) {
    if (owns) {
      FillInto(output, T{});
    }
    return;
  }

  struct Link {
    std::size_t spectator, channel;
    T amplitude;
  };
  PmrResource resource(allocator);
  std::pmr::vector<Link> left(&resource), right(&resource);
  Buffer<T> panels, gram_buffer;
  NDArray<T, 2> gram_target{};
  bool direct_output = false;
  std::size_t spectator_count = 0;
  phase([&] {
    const CIDeterminantSpace spectators(modes, electrons - degree, allocator,
                                        kMaxAllocation);
    spectator_count = spectators.Dimension();
    ArrayRequire(channels <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
    page_rows =
        std::min({page_rows, spectator_count, BlasCapabilities::kIntegerLimit});
    ArrayRequire(page_rows != 0, ArrayErrorCode::kWorkspace);
    panels = AllocateSolverBuffer<T>(
        allocator,
        ArrayMultiply(share ? 1UZ : 2UZ, ArrayMultiply(channels, page_rows)));
    const auto words = CIDeterminantSpace::Words(modes);
    auto scratch = AllocateSolverBuffer<Word>(allocator, words);
    auto middle = scratch.Span();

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
        const auto remove = [&](auto&& self, std::size_t count,
                                std::size_t first, std::size_t code,
                                int sign) -> void {
          if (count == degree) {
            links.push_back(
                {spectators.RankOccupation(middle), code, T(sign) * amplitude});
            return;
          }
          for (auto p =
                   CIDeterminantSpace::NextMode(middle, modes, first, true);
               p < modes;
               p = CIDeterminantSpace::NextMode(middle, modes, p + 1, true)) {
            const auto next_sign = sign * CIDeterminantSpace::Phase(middle, p);
            CIDeterminantSpace::Toggle(middle, p);
            self(self, count + 1, p + 1,
                 code + CIParticleCombination(p, count + 1), next_sign);
            CIDeterminantSpace::Toggle(middle, p);
          }
        };
        remove(remove, 0, 0, 0, 1);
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
    direct_output = output.IsContiguous() && !output.IsConjugated() &&
                    output.strides()[1] == 1 &&
                    output.strides()[0] == as<std::ptrdiff_t>(channels);
    if (direct_output) {
      FillInto(output, T{});
      gram_target = output;
    } else {
      gram_buffer =
          AllocateSolverBuffer<T>(allocator, ArrayMultiply(channels, channels));
      std::ranges::fill(gram_buffer.Span(), T{});
      gram_target = NDArray<T, 2>(gram_buffer.Span(), {channels, channels});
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
      MatmulInto(bra.Adjoint(), ket, gram_target, {}, T{1}, T{1});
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
    if (owns && !direct_output) {
      CopyInto(gram_target.AsConst(), output);
    }
  });
}

// Convenience wrapper for full spinor/spin-orbital determinant vectors in
// CIDeterminantSpace(modes, electrons) order. Distributes determinant emission
// evenly across MPI ranks when context != nullptr and Size() > 1, and reduces
// onto `root`. For an MPI broadcast each rank supplies an unconjugated,
// contiguous output of the same shape. The output must not overlap either
// input.
template <std::size_t degree, LapackScalar T>
void CIPackedRDMFromDeterminantsInto(std::size_t modes, std::size_t electrons,
                                     NDArray<const T, 1> bra,
                                     NDArray<const T, 1> ket,
                                     NDArray<T, 2> output, Allocator allocator,
                                     ExecutionContext* context = nullptr,
                                     int root = 0, bool broadcast = false,
                                     std::size_t page_rows = 256) {
  static_assert(degree >= 1 && degree <= 4);
  using Word = CIDeterminantSpace::Word;
  const bool mpi = context && context->Size() > 1;
  const bool owns = !context || context->Rank() == root;
  const auto phase = [&](auto&& work) {
    if (mpi) {
      context->Validate(work);
    } else {
      work();
    }
  };
  std::optional<CIDeterminantSpace> space;
  Buffer<Word> occupation;
  phase([&] {
    ArrayRequire(!context || (root >= 0 && root < context->Size()),
                 ArrayErrorCode::kLayout);
    if (owns || (mpi && broadcast)) {
      const auto channels =
          degree <= modes ? CIDeterminantSpace::Dimension(modes, degree) : 0UZ;
      ArrayRequire(
          std::ranges::equal(output.shape(), std::array{channels, channels}),
          ArrayErrorCode::kShape);
      ArrayCheckOutput(output, bra, ket);
      if (mpi && broadcast) {
        ArrayRequire(output.IsContiguous() && !output.IsConjugated(),
                     ArrayErrorCode::kLayout);
      }
    }
    space.emplace(modes, electrons, allocator, kMaxAllocation);
    ArrayRequire(
        bra.Size() == space->Dimension() && ket.Size() == space->Dimension(),
        ArrayErrorCode::kShape);
    occupation =
        AllocateSolverBuffer<Word>(allocator, CIDeterminantSpace::Words(modes));
  });
  const bool share = bra.data() == ket.data() &&
                     bra.strides()[0] == ket.strides()[0] &&
                     bra.IsConjugated() == ket.IsConjugated();
  const auto n_ranks = mpi ? as<std::size_t>(context->Size()) : 1UZ;
  const auto my_rank = mpi ? as<std::size_t>(context->Rank()) : 0UZ;
  const auto dim = space->Dimension();
  const auto first_row = [&](std::size_t rank) {
    return (dim / n_ranks) * rank + (dim % n_ranks) * rank / n_ranks;
  };
  const auto row_begin = first_row(my_rank);
  const auto row_end = first_row(my_rank + 1);
  const auto emit = [&](bool left, auto&& use) {
    const auto amplitudes = left ? bra : ket;
    const auto bits = occupation.Span();
    for (std::size_t row = row_begin; row < row_end; ++row) {
      const T amplitude = amplitudes.At({row});
      if (amplitude != T{}) {
        space->UnrankInto(row, bits);
        use(bits, amplitude);
      }
    }
  };
  const auto target = owns ? output : NDArray<T, 2>{};
  CIPackedRDMInto<degree>(modes, electrons, page_rows, share, allocator,
                          context, root, emit, phase, target);
  if (mpi && broadcast) {
    context->Broadcast(std::span<T>(output.data(), output.Size()), root);
  }
}

// Symmetry-blocked packed colex RDM/TRDM for pure-irrep Abelian states
// (ordinary point groups and double-group Abelian diagonal subgroups).
// Skips all forbidden (P, Q) channel blocks directly during determinant
// contractions; falls back to CIPackedRDMFromDeterminantsInto if either state
// spans multiple irreps or symmetry is trivial.
template <std::size_t degree, LapackScalar T>
void CIPackedSymmetryRDMFromDeterminantsInto(
    std::size_t modes, std::size_t electrons, NDArray<const T, 1> bra,
    NDArray<const T, 1> ket, NDArray<T, 2> output, Allocator allocator,
    std::uint8_t irrep_count,
    const std::array<std::array<std::uint8_t, 8>, 8>& mult_table,
    const std::array<std::uint8_t, 8>& dual_table,
    std::span<const std::uint8_t> mode_irreps, std::size_t page_rows = 256) {
  static_assert(degree >= 1 && degree <= 4);
  if (irrep_count <= 1 || irrep_count > 8 || mode_irreps.size() != modes) {
    CIPackedRDMFromDeterminantsInto<degree>(modes, electrons, bra, ket, output,
                                            allocator, nullptr, 0, false,
                                            page_rows);
    return;
  }
  ArrayRequire(
      std::ranges::all_of(mode_irreps,
                          [irrep_count](auto ir) { return ir < irrep_count; }),
      ArrayErrorCode::kLayout);
  for (std::uint8_t ir = 0; ir < irrep_count; ++ir) {
    ArrayRequire(
        dual_table[ir] < irrep_count &&
            std::ranges::all_of(
                std::span(mult_table[ir]).first(irrep_count),
                [irrep_count](auto product) { return product < irrep_count; }),
        ArrayErrorCode::kLayout);
  }
  const auto channels =
      degree <= modes ? CIDeterminantSpace::Dimension(modes, degree) : 0UZ;
  ArrayRequire(
      std::ranges::equal(output.shape(), std::array{channels, channels}),
      ArrayErrorCode::kShape);
  ArrayCheckOutput(output, bra, ket);
  if (electrons < degree || channels == 0) {
    FillInto(output, T{});
    return;
  }

  using Word = CIDeterminantSpace::Word;
  const CIDeterminantSpace space(modes, electrons, allocator, kMaxAllocation);
  ArrayRequire(
      bra.Size() == space.Dimension() && ket.Size() == space.Dimension(),
      ArrayErrorCode::kShape);
  const bool share = bra.data() == ket.data() &&
                     bra.strides()[0] == ket.strides()[0] &&
                     bra.IsConjugated() == ket.IsConjugated();
  auto mul = [&](std::uint8_t a, std::uint8_t b) { return mult_table[a][b]; };
  auto dual = [&](std::uint8_t a) { return dual_table[a]; };

  const auto words = CIDeterminantSpace::Words(modes);
  auto occ_buf = AllocateSolverBuffer<Word>(allocator, words);
  auto occ = occ_buf.Span();
  const auto dim = space.Dimension();

  auto check_purity = [&](NDArray<const T, 1> vec, bool& any_nz,
                          std::uint8_t& state_ir) -> bool {
    any_nz = false;
    state_ir = 0;
    for (std::size_t row = 0; row < dim; ++row) {
      if (vec.At({row}) == T{}) {
        continue;
      }
      space.UnrankInto(row, occ);
      std::uint8_t ir = 0;
      for (auto p = CIDeterminantSpace::NextMode(occ, modes, 0, true);
           p < modes;
           p = CIDeterminantSpace::NextMode(occ, modes, p + 1, true)) {
        ir = mul(ir, mode_irreps[p]);
      }
      if (!any_nz) {
        any_nz = true;
        state_ir = ir;
      } else if (ir != state_ir) {
        return false;
      }
    }
    return true;
  };
  bool bra_nz = false, ket_nz = false;
  std::uint8_t bra_ir = 0, ket_ir = 0;
  if (!check_purity(bra, bra_nz, bra_ir) ||
      (!share && !check_purity(ket, ket_nz, ket_ir))) {
    CIPackedRDMFromDeterminantsInto<degree>(modes, electrons, bra, ket, output,
                                            allocator, nullptr, 0, false,
                                            page_rows);
    return;
  }
  if (share) {
    ket_nz = bra_nz;
    ket_ir = bra_ir;
  }
  if (!bra_nz || !ket_nz) {
    FillInto(output, T{});
    return;
  }

  // Partition colex channels by irrep.
  PmrResource resource(allocator);
  std::array<std::pmr::vector<std::uint32_t>, 8> ch_buckets{
      std::pmr::vector<std::uint32_t>(&resource),
      std::pmr::vector<std::uint32_t>(&resource),
      std::pmr::vector<std::uint32_t>(&resource),
      std::pmr::vector<std::uint32_t>(&resource),
      std::pmr::vector<std::uint32_t>(&resource),
      std::pmr::vector<std::uint32_t>(&resource),
      std::pmr::vector<std::uint32_t>(&resource),
      std::pmr::vector<std::uint32_t>(&resource)};
  auto ch_irrep = AllocateSolverBuffer<std::uint8_t>(allocator, channels);
  auto ch_local = AllocateSolverBuffer<std::uint32_t>(allocator, channels);
  auto enum_ch = [&](auto&& self, std::size_t k, std::size_t first,
                     std::size_t code, std::uint8_t ir) -> void {
    if (k == degree) {
      ch_irrep.Data()[code] = ir;
      ch_local.Data()[code] = as<std::uint32_t>(ch_buckets[ir].size());
      ch_buckets[ir].push_back(as<std::uint32_t>(code));
      return;
    }
    for (std::size_t p = first; p + (degree - 1 - k) < modes; ++p) {
      self(self, k + 1, p + 1, code + CIParticleCombination(p, k + 1),
           mul(ir, mode_irreps[p]));
    }
  };
  enum_ch(enum_ch, 0, 0, 0, 0);

  struct SymLink {
    std::size_t spectator;
    std::uint32_t local_ch;
    T amplitude;
  };
  std::array<std::pmr::vector<SymLink>, 8> left_by_g{
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource)};
  std::array<std::pmr::vector<SymLink>, 8> right_by_g{
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource),
      std::pmr::vector<SymLink>(&resource)};

  const CIDeterminantSpace spectators(modes, electrons - degree, allocator,
                                      kMaxAllocation);
  auto mid_buf = AllocateSolverBuffer<Word>(allocator, words);
  auto middle = mid_buf.Span();
  auto build_links = [&](NDArray<const T, 1> vec,
                         std::array<std::pmr::vector<SymLink>, 8>& out_links) {
    for (std::size_t row = 0; row < dim; ++row) {
      const T amp = vec.At({row});
      if (amp == T{}) {
        continue;
      }
      space.UnrankInto(row, middle);
      const auto remove = [&](auto&& self, std::size_t count, std::size_t first,
                              std::size_t code, int sign) -> void {
        if (count == degree) {
          const auto g = ch_irrep.Data()[code];
          out_links[g].push_back({spectators.RankOccupation(middle),
                                  ch_local.Data()[code], T(sign) * amp});
          return;
        }
        for (auto p = CIDeterminantSpace::NextMode(middle, modes, first, true);
             p < modes;
             p = CIDeterminantSpace::NextMode(middle, modes, p + 1, true)) {
          const auto next_sign = sign * CIDeterminantSpace::Phase(middle, p);
          CIDeterminantSpace::Toggle(middle, p);
          self(self, count + 1, p + 1,
               code + CIParticleCombination(p, count + 1), next_sign);
          CIDeterminantSpace::Toggle(middle, p);
        }
      };
      remove(remove, 0, 0, 0, 1);
    }
    for (std::uint8_t g = 0; g < irrep_count; ++g) {
      std::ranges::sort(out_links[g], {}, &SymLink::spectator);
    }
  };
  build_links(bra, left_by_g);
  if (!share) {
    build_links(ket, right_by_g);
  }

  FillInto(output, T{});
  const bool direct_out = output.IsContiguous() && !output.IsConjugated() &&
                          output.strides()[1] == 1 &&
                          output.strides()[0] == as<std::ptrdiff_t>(channels);
  auto* out_data =
      direct_out ? (output.Storage().data() + output.Origin()) : nullptr;
  const std::uint8_t shift = mul(ket_ir, dual(bra_ir));

  for (std::uint8_t gp = 0; gp < irrep_count; ++gp) {
    const std::uint8_t gq = mul(shift, gp);
    const auto& llinks = left_by_g[gp];
    const auto& rlinks = share ? left_by_g[gp] : right_by_g[gq];
    const auto np = ch_buckets[gp].size();
    const auto nq = ch_buckets[gq].size();
    if (np == 0 || nq == 0 || llinks.empty() || rlinks.empty()) {
      continue;
    }
    const auto pg = std::min<std::size_t>(page_rows, spectators.Dimension());
    auto lpanel = AllocateSolverBuffer<T>(allocator, ArrayMultiply(pg, np));
    auto rpanel =
        share ? Buffer<T>{}
              : AllocateSolverBuffer<T>(allocator, ArrayMultiply(pg, nq));
    auto block = AllocateSolverBuffer<T>(allocator, ArrayMultiply(np, nq));
    std::ranges::fill(block.Span(), T{});
    NDArray<T, 2> block_arr(block.Span(), {np, nq});

    std::size_t li = 0, ri = 0;
    while (li < llinks.size() && ri < rlinks.size()) {
      std::size_t rows = 0;
      std::ranges::fill(lpanel.Span(), T{});
      if (!share) {
        std::ranges::fill(rpanel.Span(), T{});
      }
      while (rows < pg && li < llinks.size() && ri < rlinks.size()) {
        const auto ls = llinks[li].spectator;
        const auto rs = rlinks[ri].spectator;
        if (ls < rs) {
          while (li < llinks.size() && llinks[li].spectator == ls) {
            ++li;
          }
          continue;
        }
        if (rs < ls) {
          while (ri < rlinks.size() && rlinks[ri].spectator == rs) {
            ++ri;
          }
          continue;
        }
        auto* lrow = lpanel.Data() + rows * np;
        while (li < llinks.size() && llinks[li].spectator == ls) {
          lrow[llinks[li].local_ch] += llinks[li].amplitude;
          ++li;
        }
        if (!share) {
          auto* rrow = rpanel.Data() + rows * nq;
          while (ri < rlinks.size() && rlinks[ri].spectator == rs) {
            rrow[rlinks[ri].local_ch] += rlinks[ri].amplitude;
            ++ri;
          }
        } else {
          ri = li;
        }
        ++rows;
      }
      if (rows > 0) {
        const NDArray<const T, 2> bra_p(lpanel.Span().first(rows * np),
                                        {rows, np});
        const NDArray<const T, 2> ket_p(share ? lpanel.Span().first(rows * np)
                                              : rpanel.Span().first(rows * nq),
                                        {rows, nq});
        MatmulInto(bra_p.Adjoint(), ket_p, block_arr, {}, T{1}, T{1});
      }
    }

    const auto& pb = ch_buckets[gp];
    const auto& qb = ch_buckets[gq];
    if (direct_out) {
      for (std::size_t i = 0; i < np; ++i) {
        auto* dst_row = out_data + as<std::size_t>(pb[i]) * channels;
        const auto* src_row = block.Data() + i * nq;
        for (std::size_t j = 0; j < nq; ++j) {
          dst_row[qb[j]] = src_row[j];
        }
      }
    } else {
      for (std::size_t i = 0; i < np; ++i) {
        for (std::size_t j = 0; j < nq; ++j) {
          output.At({pb[i], qb[j]}) = block.Data()[i * nq + j];
        }
      }
    }
  }
}

// Raw SGF order lists the creators and annihilators in their written order.
// The Gram matrix instead uses increasing lists for both removal channels.
template <std::size_t degree, LapackScalar T, class Emit, class Phase>
void CIRawHighRDMInto(std::size_t modes, std::size_t electrons,
                      std::size_t page_rows, bool share, Allocator allocator,
                      ExecutionContext* context, int root, Emit&& emit,
                      Phase&& phase, NDArray<T, 2 * degree> output) {
  static_assert(degree == 3 || degree == 4);
  const bool owns = !context || context->Rank() == root;
  if (electrons < degree) {
    if (owns) {
      FillInto(output, T{});
    }
    return;
  }

  struct Channel {
    std::size_t address;
    int sign;
  };
  Buffer<T> gram;
  Buffer<Channel> ordered;
  std::size_t channels = 0, tuples = 0;
  phase([&] {
    channels = CIDeterminantSpace::Dimension(modes, degree);
    if (!owns) {
      return;
    }
    gram =
        AllocateSolverBuffer<T>(allocator, ArrayMultiply(channels, channels));
    tuples = 1;
    for (auto i = 0UZ; i < degree; ++i) {
      tuples = ArrayMultiply(tuples, modes);
    }
    ordered = AllocateSolverBuffer<Channel>(allocator, tuples);
    for (auto flat = 0UZ; flat < tuples; ++flat) {
      auto address = flat;
      std::array<std::size_t, degree> indices{};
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
      }
      std::size_t code = 0;
      if (sign != 0) {
        std::ranges::sort(indices);
        for (std::size_t j = 0; j < degree; ++j) {
          code += CIParticleCombination(indices[j], j + 1);
        }
      }
      ordered.Data()[flat] = {code, sign};
    }
  });

  const auto gram_view =
      owns ? NDArray<T, 2>(gram.Span(), {channels, channels}) : NDArray<T, 2>{};
  CIPackedRDMInto<degree>(modes, electrons, page_rows, share, allocator,
                          context, root, std::forward<Emit>(emit), phase,
                          gram_view);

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

// Convert spin-free generator moments M_k[p_1,q_1,...,p_k,q_k] =
// <bra | E_{p_1 q_1} ... E_{p_k q_k} | ket> into normal-ordered spin-free RDMs:
//   Gamma_k[p_1,...,p_k, q_1,...,q_k] = <bra | e_{p_1 q_1,...,p_k q_k} | ket>,
// using the exact universal recurrence
//   e_{p_1 q_1,...,p_k q_k} = e_{p_1 q_1,...,p_{k-1} q_{k-1}} E_{p_k q_k}
//     - sum_{j=1}^{k-1} delta_{q_j, p_k} e_{p_1 q_1,...,p_j q_k,...,p_{k-1}
//     q_{k-1}}.
template <LapackScalar T>
void CISpinFreeMoment2ToCanonicalInto(NDArray<const T, 2> g1,
                                      NDArray<const T, 4> m2,
                                      NDArray<T, 4> g2) {
  const auto n = g1.shape()[0];
  ArrayRequire(g1.shape()[1] == n &&
                   std::ranges::equal(m2.shape(), std::array{n, n, n, n}) &&
                   std::ranges::equal(g2.shape(), std::array{n, n, n, n}),
               ArrayErrorCode::kShape);
  for (auto p1 = 0UZ; p1 < n; ++p1) {
    for (auto p2 = 0UZ; p2 < n; ++p2) {
      for (auto q1 = 0UZ; q1 < n; ++q1) {
        const auto delta = q1 == p2;
        for (auto q2 = 0UZ; q2 < n; ++q2) {
          auto val = m2.At({p1, q1, p2, q2});
          if (delta) {
            val -= g1.At({p1, q2});
          }
          g2.At({p1, p2, q1, q2}) = val;
        }
      }
    }
  }
}

template <LapackScalar T>
void CISpinFreeMoment3ToCanonicalInto(NDArray<const T, 4> g2,
                                      NDArray<const T, 4> m2,
                                      NDArray<const T, 6> m3,
                                      NDArray<T, 6> g3) {
  const auto n = g2.shape()[0];
  ArrayRequire(
      std::ranges::equal(g2.shape(), std::array{n, n, n, n}) &&
          std::ranges::equal(m2.shape(), std::array{n, n, n, n}) &&
          std::ranges::equal(m3.shape(), std::array{n, n, n, n, n, n}) &&
          std::ranges::equal(g3.shape(), std::array{n, n, n, n, n, n}),
      ArrayErrorCode::kShape);
  for (auto p1 = 0UZ; p1 < n; ++p1) {
    for (auto p2 = 0UZ; p2 < n; ++p2) {
      for (auto p3 = 0UZ; p3 < n; ++p3) {
        for (auto q1 = 0UZ; q1 < n; ++q1) {
          const bool d12 = (q1 == p2);
          const bool d13 = (q1 == p3);
          for (auto q2 = 0UZ; q2 < n; ++q2) {
            const bool d23 = (q2 == p3);
            for (auto q3 = 0UZ; q3 < n; ++q3) {
              auto val = m3.At({p1, q1, p2, q2, p3, q3});
              if (d12) {
                val -= m2.At({p1, q2, p3, q3});
              }
              if (d13) {
                val -= g2.At({p1, p2, q3, q2});
              }
              if (d23) {
                val -= g2.At({p1, p2, q1, q3});
              }
              g3.At({p1, p2, p3, q1, q2, q3}) = val;
            }
          }
        }
      }
    }
  }
}

// Updates g4 in-place when g4 initially holds M_4 in canonical axis order:
//   g4_in[p1, p2, p3, p4, q1, q2, q3, q4] = M_4[p1, q1, p2, q2, p3, q3, p4,
//   q4].
template <LapackScalar T>
void CISpinFreeMoment4ToCanonicalInPlace(NDArray<const T, 6> g3,
                                         NDArray<const T, 4> m2,
                                         NDArray<const T, 6> m3,
                                         NDArray<T, 8> g4) {
  const auto n = g3.shape()[0];
  ArrayRequire(
      std::ranges::equal(m2.shape(), std::array{n, n, n, n}) &&
          std::ranges::equal(m3.shape(), std::array{n, n, n, n, n, n}) &&
          std::ranges::equal(g3.shape(), std::array{n, n, n, n, n, n}) &&
          std::ranges::equal(g4.shape(), std::array{n, n, n, n, n, n, n, n}),
      ArrayErrorCode::kShape);
  const auto e2_e1 = [&](std::size_t a, std::size_t b, std::size_t c,
                         std::size_t d, std::size_t p4, std::size_t q4) {
    auto v = m3.At({a, b, c, d, p4, q4});
    if (b == c) {
      v -= m2.At({a, d, p4, q4});
    }
    return v;
  };
  for (auto p1 = 0UZ; p1 < n; ++p1) {
    for (auto p2 = 0UZ; p2 < n; ++p2) {
      for (auto p3 = 0UZ; p3 < n; ++p3) {
        for (auto p4 = 0UZ; p4 < n; ++p4) {
          for (auto q1 = 0UZ; q1 < n; ++q1) {
            const bool d12 = (q1 == p2);
            const bool d13 = (q1 == p3);
            const bool d14 = (q1 == p4);
            for (auto q2 = 0UZ; q2 < n; ++q2) {
              const bool d23 = (q2 == p3);
              const bool d24 = (q2 == p4);
              for (auto q3 = 0UZ; q3 < n; ++q3) {
                const bool d34 = (q3 == p4);
                for (auto q4 = 0UZ; q4 < n; ++q4) {
                  auto val = g4.At({p1, p2, p3, p4, q1, q2, q3, q4});
                  if (d12) {
                    val -= m3.At({p1, q2, p3, q3, p4, q4});
                  }
                  if (d13) {
                    val -= e2_e1(p1, q3, p2, q2, p4, q4);
                  }
                  if (d23) {
                    val -= e2_e1(p1, q1, p2, q3, p4, q4);
                  }
                  if (d14) {
                    val -= g3.At({p1, p2, p3, q4, q2, q3});
                  }
                  if (d24) {
                    val -= g3.At({p1, p2, p3, q1, q4, q3});
                  }
                  if (d34) {
                    val -= g3.At({p1, p2, p3, q1, q2, q4});
                  }
                  g4.At({p1, p2, p3, p4, q1, q2, q3, q4}) = val;
                }
              }
            }
          }
        }
      }
    }
  }
}

// Output bundle of optional spin-free canonical normal-ordered RDMs/TRDMs:
//   rdm_k[p_1,...,p_k, q_1,...,q_k] = <bra | e_{p_1 q_1,...,p_k q_k} | ket>.
template <LapackScalar T>
struct CISpinFreeRDMOutputs {
  NDArray<T, 2> rdm1{};
  NDArray<T, 4> rdm2{};
  NDArray<T, 6> rdm3{};
  NDArray<T, 8> rdm4{};

  std::size_t MaxDegree() const {
    if (rdm4.Size()) {
      return 4;
    }
    if (rdm3.Size()) {
      return 3;
    }
    if (rdm2.Size()) {
      return 2;
    }
    if (rdm1.Size()) {
      return 1;
    }
    return 0;
  }
};

// Native spin-adapted CSF 1-4 RDM/TRDM via two-step unitary-group generator
// panels inside the spin-S CSF manifold (zero determinant blowup).
// Supports same-sector and cross-irrep transitions; bra and ket may be owner
// slices ([first_bra, first_bra + bra.Size())) over context.
template <class Group, LapackScalar T>
void CISpinFreeCanonicalRDMsFromCSFInto(
    std::size_t orbitals, std::size_t electrons, std::size_t bra_twice_spin,
    std::uint16_t bra_irrep, NDArray<const T, 1> bra, std::size_t first_bra,
    std::size_t ket_twice_spin, std::uint16_t ket_irrep,
    NDArray<const T, 1> ket, std::size_t first_ket,
    std::span<const std::uint16_t> labels, bool distributed_vectors,
    Allocator allocator, ExecutionContext* context, int root,
    const CISpinFreeRDMOutputs<T>& outputs, std::size_t max_degree_hint = 0) {
  using Abelian = CIAbelianDeterminantSpace<Group>;
  const bool owns = !context || context->Rank() == root;
  const auto requested = outputs.MaxDegree();
  const auto max_degree =
      context && context->Size() > 1 ? max_degree_hint : requested;
  const auto clear_outputs = [&] {
    if (!owns) {
      return;
    }
    if (outputs.rdm1.Size()) {
      FillInto(outputs.rdm1, T{});
    }
    if (outputs.rdm2.Size()) {
      FillInto(outputs.rdm2, T{});
    }
    if (outputs.rdm3.Size()) {
      FillInto(outputs.rdm3, T{});
    }
    if (outputs.rdm4.Size()) {
      FillInto(outputs.rdm4, T{});
    }
  };
  if (owns) {
    const auto check_shape = [&](const auto& arr) {
      if (!arr.Size()) {
        return;
      }
      ArrayRequire(std::ranges::all_of(arr.shape(),
                                       [&](auto d) { return d == orbitals; }),
                   ArrayErrorCode::kShape);
      ArrayCheckOutput(arr, bra, ket);
    };
    check_shape(outputs.rdm1);
    check_shape(outputs.rdm2);
    check_shape(outputs.rdm3);
    check_shape(outputs.rdm4);
  } else {
    ArrayRequire(!outputs.rdm1.Size() && !outputs.rdm2.Size() &&
                     !outputs.rdm3.Size() && !outputs.rdm4.Size(),
                 ArrayErrorCode::kShape);
  }
  if (max_degree == 0 || orbitals == 0 || electrons == 0 ||
      bra_twice_spin != ket_twice_spin) {
    clear_outputs();
    return;
  }

  std::array<std::uint16_t, 64> default_labels{};
  std::span<const std::uint16_t> active_labels = labels;
  Buffer<std::uint16_t> owned_labels;
  if (active_labels.empty()) {
    ArrayRequire(Group::kIrrepCount == 1, ArrayErrorCode::kLayout);
    if (orbitals <= default_labels.size()) {
      default_labels.fill(Group::kIdentity);
      active_labels =
          std::span<const std::uint16_t>(default_labels).first(orbitals);
    } else {
      owned_labels = AllocateSolverBuffer<std::uint16_t>(allocator, orbitals);
      std::ranges::fill(owned_labels.Span(), Group::kIdentity);
      active_labels = owned_labels.Span();
    }
  } else {
    ArrayRequire(active_labels.size() == orbitals, ArrayErrorCode::kShape);
  }

  std::array<std::optional<CISpinCSFSpace<Group>>, Group::kIrrepCount> spaces{};
  for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
    spaces[g].emplace(orbitals, electrons, bra_twice_spin, active_labels, g,
                      allocator);
  }
  const auto bra_dim = spaces[bra_irrep]->Dimension();
  const auto ket_dim = spaces[ket_irrep]->Dimension();
  if (!bra_dim || !ket_dim) {
    clear_outputs();
    return;
  }

  const auto charge = [&](std::size_t p, std::size_t q) -> std::uint16_t {
    if constexpr (Group::kIrrepCount == 1) {
      return Group::kIdentity;
    } else {
      return Abelian::Product(active_labels[p], Group::Dual(active_labels[q]));
    }
  };

  // Reconstruct full CSF vectors when distributed across MPI ranks, or borrow.
  Buffer<T> full_bra_buf, full_ket_buf;
  NDArray<const T, 1> full_bra = bra;
  NDArray<const T, 1> full_ket = ket;
  if (distributed_vectors && context && context->Size() > 1) {
    full_bra_buf = AllocateSolverBuffer<T>(allocator, bra_dim);
    std::ranges::fill(full_bra_buf.Span(), T{});
    for (std::size_t i = 0; i < bra.Size(); ++i) {
      full_bra_buf.Data()[first_bra + i] = bra.At({i});
    }
    context->Sum(full_bra_buf.Span());
    full_bra = NDArray<const T, 1>(full_bra_buf.Span(), {bra_dim});

    const bool same_vec = bra_irrep == ket_irrep && first_bra == first_ket &&
                          bra.data() == ket.data() &&
                          bra.Size() == ket.Size() &&
                          bra.strides()[0] == ket.strides()[0] &&
                          bra.IsConjugated() == ket.IsConjugated();
    if (same_vec) {
      full_ket = full_bra;
    } else {
      full_ket_buf = AllocateSolverBuffer<T>(allocator, ket_dim);
      std::ranges::fill(full_ket_buf.Span(), T{});
      for (std::size_t i = 0; i < ket.Size(); ++i) {
        full_ket_buf.Data()[first_ket + i] = ket.At({i});
      }
      context->Sum(full_ket_buf.Span());
      full_ket = NDArray<const T, 1>(full_ket_buf.Span(), {ket_dim});
    }
  } else {
    ArrayRequire(first_bra == 0 && bra.Size() == bra_dim && first_ket == 0 &&
                     ket.Size() == ket_dim,
                 ArrayErrorCode::kShape);
  }

  const bool same_state = bra_irrep == ket_irrep &&
                          full_bra.data() == full_ket.data() &&
                          full_bra.Size() == full_ket.Size() &&
                          full_bra.strides()[0] == full_ket.strides()[0] &&
                          full_bra.IsConjugated() == full_ket.IsConjugated();

  const auto pairs = ArrayMultiply(orbitals, orbitals);
  using Pair = std::array<std::size_t, 2>;

  // Build 1-generator states V1[g][m1, ch] = <m1 | E_{pq} | state> for each g.
  struct V1Sector {
    std::array<std::size_t, Group::kIrrepCount + 1> ch_offsets{};
    Buffer<Pair> channels;
    std::array<Buffer<T>, Group::kIrrepCount> panels{};
  };
  const auto build_v1 = [&](std::uint16_t src_irrep,
                            NDArray<const T, 1> state) -> V1Sector {
    V1Sector sec{};
    sec.channels = AllocateSolverBuffer<Pair>(allocator, pairs);
    std::array<std::size_t, Group::kIrrepCount> counts{};
    for (std::size_t p = 0; p < orbitals; ++p) {
      for (std::size_t q = 0; q < orbitals; ++q) {
        const auto dst = Abelian::Product(src_irrep, charge(p, q));
        ++counts[dst];
      }
    }
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      sec.ch_offsets[g + 1] = sec.ch_offsets[g] + counts[g];
    }
    auto cursors = sec.ch_offsets;
    for (std::size_t p = 0; p < orbitals; ++p) {
      for (std::size_t q = 0; q < orbitals; ++q) {
        const auto dst = Abelian::Product(src_irrep, charge(p, q));
        sec.channels.Data()[cursors[dst]++] = {p, q};
      }
    }
    const auto src_dim = spaces[src_irrep]->Dimension();
    const std::size_t n_ranks =
        context && context->Size() > 1 ? as<std::size_t>(context->Size()) : 1UZ;
    const std::size_t my_rank =
        context && context->Size() > 1 ? as<std::size_t>(context->Rank()) : 0UZ;
    const auto row_begin = (src_dim * my_rank) / n_ranks;
    const auto row_end = (src_dim * (my_rank + 1)) / n_ranks;
    for (std::uint16_t g = 0; g < Group::kIrrepCount; ++g) {
      const auto n_ch = sec.ch_offsets[g + 1] - sec.ch_offsets[g];
      const auto dst_dim = spaces[g]->Dimension();
      if (!n_ch || !dst_dim) {
        continue;
      }
      sec.panels[g] =
          AllocateSolverBuffer<T>(allocator, ArrayMultiply(dst_dim, n_ch));
      std::ranges::fill(sec.panels[g].Span(), T{});
      const auto ch_span = sec.channels.Span().subspan(sec.ch_offsets[g], n_ch);
      auto* out = sec.panels[g].Data();
      for (std::size_t r = row_begin; r < row_end; ++r) {
        const T amp = state.At({r});
        if (amp == T{}) {
          continue;
        }
        spaces[src_irrep]->ForGenerators(
            r, ch_span, *spaces[g],
            [&](std::size_t ch, std::size_t mid, double w) {
              out[mid * n_ch + ch] += T(w) * amp;
            });
      }
      if (n_ranks > 1) {
        context->Sum(sec.panels[g].Span());
      }
    }
    return sec;
  };

  auto v1_ket = build_v1(ket_irrep, full_ket);
  std::optional<V1Sector> v1_bra_opt;
  if (!same_state) {
    v1_bra_opt.emplace(build_v1(bra_irrep, full_bra));
  }
  const V1Sector& v1_bra = same_state ? v1_ket : *v1_bra_opt;

  clear_outputs();

  // Compute Gamma_1[p, q] = <bra | E_{pq} | ket> (needed for degree >= 1).
  Buffer<T> g1_buf = AllocateSolverBuffer<T>(allocator, pairs);
  std::ranges::fill(g1_buf.Span(), T{});
  const NDArray<T, 2> g1(g1_buf.Span(), {orbitals, orbitals});
  {
    const auto n_ch =
        v1_ket.ch_offsets[bra_irrep + 1] - v1_ket.ch_offsets[bra_irrep];
    if (n_ch && v1_ket.panels[bra_irrep].Size()) {
      const auto ch_span =
          v1_ket.channels.Span().subspan(v1_ket.ch_offsets[bra_irrep], n_ch);
      const NDArray<const T, 2> panel(v1_ket.panels[bra_irrep].Span(),
                                      {bra_dim, n_ch});
      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        T dot{};
        for (std::size_t r = 0; r < bra_dim; ++r) {
          dot += ArrayConjugate(full_bra.At({r})) * panel.At({r, ch});
        }
        const auto [p, q] = ch_span[ch];
        g1.At({p, q}) = dot;
      }
    }
    if (owns && outputs.rdm1.Size()) {
      CopyInto(g1.AsConst(), outputs.rdm1);
    }
  }
  if (max_degree == 1) {
    return;
  }

  // Compute M_2[p1, q1, p2, q2] = <E_{q1 p1} bra, E_{p2 q2} ket> and Gamma_2.
  const auto n4 = ArrayMultiply(pairs, pairs);
  Buffer<T> m2_buf = AllocateSolverBuffer<T>(allocator, n4);
  std::ranges::fill(m2_buf.Span(), T{});
  const NDArray<T, 4> m2(m2_buf.Span(),
                         {orbitals, orbitals, orbitals, orbitals});
  if (electrons >= 2 || max_degree >= 2) {
    for (std::uint16_t g1_irrep = 0; g1_irrep < Group::kIrrepCount;
         ++g1_irrep) {
      const auto dim1 = spaces[g1_irrep]->Dimension();
      const auto n_b =
          v1_bra.ch_offsets[g1_irrep + 1] - v1_bra.ch_offsets[g1_irrep];
      const auto n_k =
          v1_ket.ch_offsets[g1_irrep + 1] - v1_ket.ch_offsets[g1_irrep];
      if (!dim1 || !n_b || !n_k) {
        continue;
      }
      auto block_buf =
          AllocateSolverBuffer<T>(allocator, ArrayMultiply(n_b, n_k));
      const NDArray<T, 2> block(block_buf.Span(), {n_b, n_k});
      const NDArray<const T, 2> left(v1_bra.panels[g1_irrep].Span(),
                                     {dim1, n_b});
      const NDArray<const T, 2> right(v1_ket.panels[g1_irrep].Span(),
                                      {dim1, n_k});
      MatmulInto(left.Adjoint(), right, block);
      const auto b_ch =
          v1_bra.channels.Span().subspan(v1_bra.ch_offsets[g1_irrep], n_b);
      const auto k_ch =
          v1_ket.channels.Span().subspan(v1_ket.ch_offsets[g1_irrep], n_k);
      for (std::size_t i = 0; i < n_b; ++i) {
        const auto [q1, p1] = b_ch[i];
        for (std::size_t j = 0; j < n_k; ++j) {
          const auto [p2, q2] = k_ch[j];
          m2.At({p1, q1, p2, q2}) += block.At({i, j});
        }
      }
    }
  }
  Buffer<T> g2_buf;
  NDArray<T, 4> g2{};
  if (max_degree >= 3 || (owns && outputs.rdm2.Size())) {
    g2_buf = AllocateSolverBuffer<T>(allocator, n4);
    g2 = NDArray<T, 4>(g2_buf.Span(), {orbitals, orbitals, orbitals, orbitals});
    if (electrons >= 2) {
      CISpinFreeMoment2ToCanonicalInto(g1.AsConst(), m2.AsConst(), g2);
    } else {
      FillInto(g2, T{});
    }
    if (owns && outputs.rdm2.Size()) {
      CopyInto(g2.AsConst(), outputs.rdm2);
    }
  }
  if (max_degree == 2) {
    return;
  }

  // Two-step channel metadata for V2[g2]: tuples (a, b, g1, ch1) with
  // E_{ab} mapping V1[g1][:, ch1] into spaces[g2].
  struct Step2Channel {
    std::uint16_t p1, q1, p2, q2;  // For bra: E_{q2 p2} E_{q1 p1}|bra>; For
                                   // ket: E_{p1 q1} E_{p2 q2}|ket>
    std::uint16_t g1;
    std::uint32_t step_ch;
    std::uint32_t v1_ch;
  };
  // Group E_{ab} channels by charge h = charge(a, b).
  std::array<std::size_t, Group::kIrrepCount + 1> h_offsets{};
  Buffer<Pair> h_pairs = AllocateSolverBuffer<Pair>(allocator, pairs);
  {
    std::array<std::size_t, Group::kIrrepCount> counts{};
    for (std::size_t a = 0; a < orbitals; ++a) {
      for (std::size_t b = 0; b < orbitals; ++b) {
        ++counts[charge(a, b)];
      }
    }
    for (std::uint16_t h = 0; h < Group::kIrrepCount; ++h) {
      h_offsets[h + 1] = h_offsets[h] + counts[h];
    }
    auto cur = h_offsets;
    for (std::size_t a = 0; a < orbitals; ++a) {
      for (std::size_t b = 0; b < orbitals; ++b) {
        h_pairs.Data()[cur[charge(a, b)]++] = {a, b};
      }
    }
  }

  struct V2Plan {
    std::array<std::size_t, Group::kIrrepCount + 1> offsets{};
    Buffer<Step2Channel> channels;
    // Lookup start in channels[g2] for (g1, step_ch) -> contiguous over v1_ch!
    std::array<std::array<std::size_t, Group::kIrrepCount>, Group::kIrrepCount>
        pair_base{};
  };
  const auto make_v2_plan = [&](const V1Sector& v1, bool is_bra) -> V2Plan {
    V2Plan plan{};
    plan.channels = AllocateSolverBuffer<Step2Channel>(allocator, n4);
    std::array<std::size_t, Group::kIrrepCount> counts{};
    for (std::uint16_t g1_ir = 0; g1_ir < Group::kIrrepCount; ++g1_ir) {
      const auto n_v1 = v1.ch_offsets[g1_ir + 1] - v1.ch_offsets[g1_ir];
      if (!n_v1 || !spaces[g1_ir]->Dimension()) {
        continue;
      }
      for (std::uint16_t h = 0; h < Group::kIrrepCount; ++h) {
        const auto n_step = h_offsets[h + 1] - h_offsets[h];
        if (!n_step) {
          continue;
        }
        const auto g2_ir = Abelian::Product(g1_ir, h);
        counts[g2_ir] += n_step * n_v1;
      }
    }
    for (std::uint16_t g2_ir = 0; g2_ir < Group::kIrrepCount; ++g2_ir) {
      plan.offsets[g2_ir + 1] = plan.offsets[g2_ir] + counts[g2_ir];
    }
    auto cur = plan.offsets;
    for (std::uint16_t g1_ir = 0; g1_ir < Group::kIrrepCount; ++g1_ir) {
      const auto n_v1 = v1.ch_offsets[g1_ir + 1] - v1.ch_offsets[g1_ir];
      if (!n_v1 || !spaces[g1_ir]->Dimension()) {
        continue;
      }
      const auto v1_ch = v1.channels.Span().subspan(v1.ch_offsets[g1_ir], n_v1);
      for (std::uint16_t h = 0; h < Group::kIrrepCount; ++h) {
        const auto n_step = h_offsets[h + 1] - h_offsets[h];
        if (!n_step) {
          continue;
        }
        const auto g2_ir = Abelian::Product(g1_ir, h);
        plan.pair_base[g2_ir][g1_ir] = cur[g2_ir] - plan.offsets[g2_ir];
        const auto step_span = h_pairs.Span().subspan(h_offsets[h], n_step);
        for (std::size_t sc = 0; sc < n_step; ++sc) {
          const auto [a, b] = step_span[sc];
          for (std::size_t vc = 0; vc < n_v1; ++vc) {
            const auto [c, d] = v1_ch[vc];
            if (is_bra) {
              // E_{a b} E_{c d} |bra> = (E_{d c} E_{b a})† |bra> ->
              // (p1,q1)=(d,c), (p2,q2)=(b,a)
              plan.channels.Data()[cur[g2_ir]++] = {as<std::uint16_t>(d),
                                                    as<std::uint16_t>(c),
                                                    as<std::uint16_t>(b),
                                                    as<std::uint16_t>(a),
                                                    g1_ir,
                                                    as<std::uint32_t>(sc),
                                                    as<std::uint32_t>(vc)};
            } else {
              // E_{a b} E_{c d} |ket> -> (p3,q3)=(a,b), (p4,q4)=(c,d)
              plan.channels.Data()[cur[g2_ir]++] = {as<std::uint16_t>(a),
                                                    as<std::uint16_t>(b),
                                                    as<std::uint16_t>(c),
                                                    as<std::uint16_t>(d),
                                                    g1_ir,
                                                    as<std::uint32_t>(sc),
                                                    as<std::uint32_t>(vc)};
            }
          }
        }
      }
    }
    return plan;
  };

  const auto plan_bra = make_v2_plan(v1_bra, true);
  std::optional<V2Plan> plan_ket_opt;
  if (max_degree >= 4) {
    plan_ket_opt.emplace(make_v2_plan(v1_ket, false));
  }

  // Fill one page [first, end) of P2[m2 - first, col] for a V2Plan & V1Sector.
  const auto fill_p2_page = [&](std::uint16_t g2_ir, std::size_t first,
                                std::size_t end, const V1Sector& v1,
                                const V2Plan& plan, std::span<T> panel) {
    const auto n_cols = plan.offsets[g2_ir + 1] - plan.offsets[g2_ir];
    const auto rows = end - first;
    std::ranges::fill(panel.first(rows * n_cols), T{});
    for (std::uint16_t g1_ir = 0; g1_ir < Group::kIrrepCount; ++g1_ir) {
      const auto n_v1 = v1.ch_offsets[g1_ir + 1] - v1.ch_offsets[g1_ir];
      if (!n_v1 || !spaces[g1_ir]->Dimension()) {
        continue;
      }
      // Find h such that g1_ir * h == g2_ir -> h = Dual(g1_ir) * g2_ir.
      const auto h = Abelian::Product(Group::Dual(g1_ir), g2_ir);
      const auto n_step = h_offsets[h + 1] - h_offsets[h];
      if (!n_step) {
        continue;
      }
      const auto step_span = h_pairs.Span().subspan(h_offsets[h], n_step);
      const auto base_col = plan.pair_base[g2_ir][g1_ir];
      const auto* v1_data = v1.panels[g1_ir].Data();
      // Enumerate <m2 | E_{ab} | m1> = <m1 | E_{ba} | m2> using inverse=true!
      for (std::size_t m2 = first; m2 < end; ++m2) {
        auto* dst_row = panel.data() + (m2 - first) * n_cols + base_col;
        spaces[g2_ir]->template ForGenerators<true>(
            m2, step_span, *spaces[g1_ir],
            [&](std::size_t sc, std::size_t m1, double w) {
              auto* dst = dst_row + sc * n_v1;
              const auto* src = v1_data + m1 * n_v1;
              const T weight(w);
              for (std::size_t vc = 0; vc < n_v1; ++vc) {
                dst[vc] += weight * src[vc];
              }
            });
      }
    }
  };

  const auto n6 = ArrayMultiply(n4, pairs);
  Buffer<T> m3_buf = AllocateSolverBuffer<T>(allocator, n6);
  std::ranges::fill(m3_buf.Span(), T{});
  const NDArray<T, 6> m3(m3_buf.Span(), {orbitals, orbitals, orbitals, orbitals,
                                         orbitals, orbitals});

  constexpr std::size_t kPageRows = 64;
  const std::size_t n_ranks =
      context && context->Size() > 1 ? as<std::size_t>(context->Size()) : 1UZ;
  const std::size_t my_rank =
      context && context->Size() > 1 ? as<std::size_t>(context->Rank()) : 0UZ;

  std::size_t max_cols_b = 0, max_cols_k = 0;
  for (std::uint16_t g2 = 0; g2 < Group::kIrrepCount; ++g2) {
    if (!spaces[g2]->Dimension()) {
      continue;
    }
    max_cols_b =
        std::max(max_cols_b, plan_bra.offsets[g2 + 1] - plan_bra.offsets[g2]);
    if (plan_ket_opt) {
      max_cols_k = std::max(max_cols_k, plan_ket_opt->offsets[g2 + 1] -
                                            plan_ket_opt->offsets[g2]);
    }
  }
  const bool need_ket_panel = max_degree >= 4 && !same_state;
  Buffer<T> p2_bra_buf =
      AllocateSolverBuffer<T>(allocator, ArrayMultiply(kPageRows, max_cols_b));
  Buffer<T> p2_ket_buf =
      need_ket_panel ? AllocateSolverBuffer<T>(
                           allocator, ArrayMultiply(kPageRows, max_cols_k))
                     : Buffer<T>{};

  // Compute M_3 (and M_4 if max_degree == 4) page-by-page across MPI ranks.
  constexpr std::size_t kTileColsB = 256;
  Buffer<T> gram4_tile;
  if (max_degree >= 4 && max_cols_b && max_cols_k) {
    gram4_tile = AllocateSolverBuffer<T>(
        allocator, ArrayMultiply(std::min(kTileColsB, max_cols_b), max_cols_k));
  }
  // On non-root MPI ranks, if max_degree == 4, we reduce tile-by-tile or
  // per-g2! Let's reduce M_4 per (g2, col_b_tile) via ReduceSum to root so
  // non-root ranks NEVER allocate an n_A^8 buffer!
  Buffer<T> gram3_buf =
      AllocateSolverBuffer<T>(allocator, ArrayMultiply(max_cols_b, pairs));

  for (std::uint16_t g2 = 0; g2 < Group::kIrrepCount; ++g2) {
    const auto dim2 = spaces[g2]->Dimension();
    const auto n_b = plan_bra.offsets[g2 + 1] - plan_bra.offsets[g2];
    if (!dim2 || !n_b) {
      continue;
    }
    const auto n_k1 = v1_ket.ch_offsets[g2 + 1] - v1_ket.ch_offsets[g2];
    const auto n_k2 =
        plan_ket_opt
            ? (plan_ket_opt->offsets[g2 + 1] - plan_ket_opt->offsets[g2])
            : 0UZ;
    if (!n_k1 && (max_degree < 4 || !n_k2)) {
      continue;
    }

    if (n_k1) {
      std::ranges::fill(gram3_buf.Span().first(n_b * n_k1), T{});
    }
    const auto pages = dim2 / kPageRows + (dim2 % kPageRows != 0);

    // If max_degree < 4, single pass over my_rank's pages builds gram3.
    if (max_degree < 4 || !n_k2) {
      for (std::size_t page = my_rank; page < pages; page += n_ranks) {
        const auto first = page * kPageRows;
        const auto end = std::min(dim2, first + kPageRows);
        const auto rows = end - first;
        fill_p2_page(g2, first, end, v1_bra, plan_bra, p2_bra_buf.Span());
        if (n_k1) {
          const NDArray<const T, 2> left(p2_bra_buf.Span().first(rows * n_b),
                                         {rows, n_b});
          const NDArray<const T, 2> right(
              v1_ket.panels[g2].Span().subspan(first * n_k1, rows * n_k1),
              {rows, n_k1});
          const NDArray<T, 2> g3_block(gram3_buf.Span().first(n_b * n_k1),
                                       {n_b, n_k1});
          MatmulInto(left.Adjoint(), right, g3_block, {}, T{1}, T{1});
        }
      }
    } else {
      // max_degree == 4: if n_b * n_k2 <= gram4_tile, do all n_b in one pass;
      // otherwise tile col_b in kTileColsB chunks.
      for (std::size_t cb0 = 0; cb0 < n_b; cb0 += kTileColsB) {
        const auto cb_len = std::min(kTileColsB, n_b - cb0);
        auto tile_span = gram4_tile.Span().first(cb_len * n_k2);
        std::ranges::fill(tile_span, T{});
        const NDArray<T, 2> g4_block(tile_span, {cb_len, n_k2});

        for (std::size_t page = my_rank; page < pages; page += n_ranks) {
          const auto first = page * kPageRows;
          const auto end = std::min(dim2, first + kPageRows);
          const auto rows = end - first;
          fill_p2_page(g2, first, end, v1_bra, plan_bra, p2_bra_buf.Span());
          if (cb0 == 0 && n_k1) {
            const NDArray<const T, 2> left(p2_bra_buf.Span().first(rows * n_b),
                                           {rows, n_b});
            const NDArray<const T, 2> right(
                v1_ket.panels[g2].Span().subspan(first * n_k1, rows * n_k1),
                {rows, n_k1});
            const NDArray<T, 2> g3_block(gram3_buf.Span().first(n_b * n_k1),
                                         {n_b, n_k1});
            MatmulInto(left.Adjoint(), right, g3_block, {}, T{1}, T{1});
          }
          std::span<T> ket_span = p2_bra_buf.Span();
          if (!same_state) {
            fill_p2_page(g2, first, end, v1_ket, *plan_ket_opt,
                         p2_ket_buf.Span());
            ket_span = p2_ket_buf.Span();
          }
          const NDArray<const T, 2> full_left(
              p2_bra_buf.Span().first(rows * n_b), {rows, n_b});
          const auto left_slice =
              full_left.SliceAxis(1, NDArraySlice::Range(cb0, cb0 + cb_len));
          const NDArray<const T, 2> right_p2(ket_span.first(rows * n_k2),
                                             {rows, n_k2});
          MatmulInto(left_slice.Adjoint(), right_p2, g4_block, {}, T{1}, T{1});
        }

        if (n_ranks > 1) {
          context->Sum(tile_span);
        }
        if (owns && outputs.rdm4.Size() && electrons >= 4) {
          const auto b_ch = plan_bra.channels.Span().subspan(
              plan_bra.offsets[g2] + cb0, cb_len);
          const auto k_ch = plan_ket_opt->channels.Span().subspan(
              plan_ket_opt->offsets[g2], n_k2);
          for (std::size_t i = 0; i < cb_len; ++i) {
            const auto& bc = b_ch[i];
            for (std::size_t j = 0; j < n_k2; ++j) {
              const auto& kc = k_ch[j];
              outputs.rdm4.At({bc.p1, bc.p2, kc.p1, kc.p2, bc.q1, bc.q2, kc.q1,
                               kc.q2}) += g4_block.At({i, j});
            }
          }
        }
      }
    }

    if (n_k1) {
      auto g3_span = gram3_buf.Span().first(n_b * n_k1);
      if (n_ranks > 1) {
        context->Sum(g3_span);
      }
      const NDArray<const T, 2> g3_block(g3_span, {n_b, n_k1});
      const auto b_ch =
          plan_bra.channels.Span().subspan(plan_bra.offsets[g2], n_b);
      const auto k_ch =
          v1_ket.channels.Span().subspan(v1_ket.ch_offsets[g2], n_k1);
      for (std::size_t i = 0; i < n_b; ++i) {
        const auto& bc = b_ch[i];
        for (std::size_t j = 0; j < n_k1; ++j) {
          const auto [p3, q3] = k_ch[j];
          m3.At({bc.p1, bc.q1, bc.p2, bc.q2, p3, q3}) += g3_block.At({i, j});
        }
      }
    }
  }

  if (owns) {
    Buffer<T> g3_buf = AllocateSolverBuffer<T>(allocator, n6);
    const NDArray<T, 6> g3(g3_buf.Span(), {orbitals, orbitals, orbitals,
                                           orbitals, orbitals, orbitals});
    if (electrons >= 3) {
      CISpinFreeMoment3ToCanonicalInto(g2.AsConst(), m2.AsConst(), m3.AsConst(),
                                       g3);
    } else {
      FillInto(g3, T{});
    }
    if (outputs.rdm3.Size()) {
      CopyInto(g3.AsConst(), outputs.rdm3);
    }
    if (outputs.rdm4.Size()) {
      if (electrons >= 4) {
        CISpinFreeMoment4ToCanonicalInPlace(g3.AsConst(), m2.AsConst(),
                                            m3.AsConst(), outputs.rdm4);
      } else {
        FillInto(outputs.rdm4, T{});
      }
    }
  }
}

// Spatial product-determinant 1-4 RDM/TRDM for states C[I_alpha, I_beta] in
// CIDeterminantSpace(orbitals, n_alpha) x CIDeterminantSpace(orbitals, n_beta)
// order (as stored in MCSCFResult::coefficients and MCSCFFCI).
template <LapackScalar T>
void CISpinFreeCanonicalRDMsFromDeterminantsInto(
    std::size_t orbitals, std::size_t alpha_electrons,
    std::size_t beta_electrons, NDArray<const T, 1> bra,
    NDArray<const T, 1> ket, Allocator allocator, ExecutionContext* context,
    int root, const CISpinFreeRDMOutputs<T>& outputs,
    std::size_t max_degree_hint = 0) {
  using Word = CIDeterminantSpace::Word;
  const bool owns = !context || context->Rank() == root;
  const auto requested = outputs.MaxDegree();
  const auto max_degree =
      context && context->Size() > 1 ? max_degree_hint : requested;
  const auto electrons = ArraySizeAdd(alpha_electrons, beta_electrons);
  const auto clear_outputs = [&] {
    if (!owns) {
      return;
    }
    if (outputs.rdm1.Size()) {
      FillInto(outputs.rdm1, T{});
    }
    if (outputs.rdm2.Size()) {
      FillInto(outputs.rdm2, T{});
    }
    if (outputs.rdm3.Size()) {
      FillInto(outputs.rdm3, T{});
    }
    if (outputs.rdm4.Size()) {
      FillInto(outputs.rdm4, T{});
    }
  };
  if (owns) {
    const auto check_shape = [&](const auto& arr) {
      if (!arr.Size()) {
        return;
      }
      ArrayRequire(std::ranges::all_of(arr.shape(),
                                       [&](auto d) { return d == orbitals; }),
                   ArrayErrorCode::kShape);
      ArrayCheckOutput(arr, bra, ket);
    };
    check_shape(outputs.rdm1);
    check_shape(outputs.rdm2);
    check_shape(outputs.rdm3);
    check_shape(outputs.rdm4);
  } else {
    ArrayRequire(!outputs.rdm1.Size() && !outputs.rdm2.Size() &&
                     !outputs.rdm3.Size() && !outputs.rdm4.Size(),
                 ArrayErrorCode::kShape);
  }
  if (max_degree == 0 || orbitals == 0 || electrons == 0) {
    clear_outputs();
    return;
  }

  const CIDeterminantSpace up(orbitals, alpha_electrons, allocator,
                              kMaxAllocation);
  const CIDeterminantSpace down(orbitals, beta_electrons, allocator,
                                kMaxAllocation);
  const auto na = up.Dimension(), nb = down.Dimension();
  const auto det_dim = ArrayMultiply(na, nb);
  ArrayRequire(bra.Size() == det_dim && ket.Size() == det_dim,
               ArrayErrorCode::kShape);
  clear_outputs();

  struct Hop {
    std::uint32_t to, from;
    int sign;
  };
  // Build single-spin excitation lists for <to | a†_p a_q | from>.
  const auto pairs = ArrayMultiply(orbitals, orbitals);
  PmrResource resource(allocator);
  struct SpinHops {
    std::pmr::vector<std::size_t> offsets;
    std::pmr::vector<Hop> hops;
    // Also row-indexed reverse lookup: for each target determinant 'to',
    // list (p*orbitals + q, from, sign) so <to | a†_p a_q | from> = sign!
    std::pmr::vector<std::size_t> row_offsets;
    struct RowLink {
      std::uint32_t pq, from;
      int sign;
    };
    std::pmr::vector<RowLink> row_links;
    explicit SpinHops(std::pmr::memory_resource* res)
        : offsets(res), hops(res), row_offsets(res), row_links(res) {}
  };
  const auto build_hops = [&](const CIDeterminantSpace& sp) {
    SpinHops sh(&resource);
    sh.offsets.assign(pairs + 1, 0);
    const auto d = sp.Dimension();
    sh.row_offsets.assign(d + 1, 0);
    const auto words = CIDeterminantSpace::Words(orbitals);
    auto bits = AllocateSolverBuffer<Word>(allocator, words);
    if (sp.Electrons() == 0) {
      return sh;
    }
    std::pmr::vector<std::pmr::vector<Hop>> by_pq(pairs, &resource);
    std::pmr::vector<std::pmr::vector<typename SpinHops::RowLink>> by_row(
        d, &resource);
    for (std::size_t from = 0; from < d; ++from) {
      sp.UnrankInto(from, bits.Span());
      for (auto q = sp.Next(bits.Span(), 0, true); q < orbitals;
           q = sp.Next(bits.Span(), q + 1, true)) {
        const int sq = CIDeterminantSpace::Phase(bits.Span(), q);
        CIDeterminantSpace::Toggle(bits.Span(), q);
        for (auto p = sp.Next(bits.Span(), 0, false); p < orbitals;
             p = sp.Next(bits.Span(), p + 1, false)) {
          const int s = sq * CIDeterminantSpace::Phase(bits.Span(), p);
          CIDeterminantSpace::Toggle(bits.Span(), p);
          const auto to = sp.RankOccupation(bits.Span());
          const auto pq = p * orbitals + q;
          by_pq[pq].push_back(
              {as<std::uint32_t>(to), as<std::uint32_t>(from), s});
          by_row[to].push_back(
              {as<std::uint32_t>(pq), as<std::uint32_t>(from), s});
          CIDeterminantSpace::Toggle(bits.Span(), p);
        }
        CIDeterminantSpace::Toggle(bits.Span(), q);
      }
    }
    for (std::size_t pq = 0; pq < pairs; ++pq) {
      sh.offsets[pq + 1] = sh.offsets[pq] + by_pq[pq].size();
      sh.hops.insert(sh.hops.end(), by_pq[pq].begin(), by_pq[pq].end());
    }
    for (std::size_t r = 0; r < d; ++r) {
      sh.row_offsets[r + 1] = sh.row_offsets[r] + by_row[r].size();
      sh.row_links.insert(sh.row_links.end(), by_row[r].begin(),
                          by_row[r].end());
    }
    return sh;
  };

  const auto alpha_hops = build_hops(up);
  const auto beta_hops = build_hops(down);

  const std::size_t n_ranks =
      context && context->Size() > 1 ? as<std::size_t>(context->Size()) : 1UZ;
  const std::size_t my_rank =
      context && context->Size() > 1 ? as<std::size_t>(context->Rank()) : 0UZ;

  // Build V1[det, p*n + q] = <det | E_{pq} | state>.
  const auto build_v1 = [&](NDArray<const T, 1> state) {
    Buffer<T> v1 =
        AllocateSolverBuffer<T>(allocator, ArrayMultiply(det_dim, pairs));
    std::ranges::fill(v1.Span(), T{});
    const auto row_begin = (det_dim * my_rank) / n_ranks;
    const auto row_end = (det_dim * (my_rank + 1)) / n_ranks;
    auto* out = v1.Data();
    for (std::size_t det = row_begin; det < row_end; ++det) {
      const auto ia = det / nb, ib = det % nb;
      auto* dst = out + det * pairs;
      for (auto k = alpha_hops.row_offsets[ia];
           k < alpha_hops.row_offsets[ia + 1]; ++k) {
        const auto& lnk = alpha_hops.row_links[k];
        dst[lnk.pq] += T(lnk.sign) * state.At({lnk.from * nb + ib});
      }
      for (auto k = beta_hops.row_offsets[ib];
           k < beta_hops.row_offsets[ib + 1]; ++k) {
        const auto& lnk = beta_hops.row_links[k];
        dst[lnk.pq] += T(lnk.sign) * state.At({ia * nb + lnk.from});
      }
    }
    if (n_ranks > 1) {
      context->Sum(v1.Span());
    }
    return v1;
  };

  const bool same_state = bra.data() == ket.data() &&
                          bra.Size() == ket.Size() &&
                          bra.strides()[0] == ket.strides()[0] &&
                          bra.IsConjugated() == ket.IsConjugated();
  auto v1_ket = build_v1(ket);
  Buffer<T> v1_bra_buf = same_state ? Buffer<T>{} : build_v1(bra);
  const std::span<const T> v1_bra_span =
      same_state ? std::span<const T>(v1_ket.Span())
                 : std::span<const T>(v1_bra_buf.Span());

  // 1-RDM: Gamma_1[p, q] = sum_det conj(bra[det]) * V1_ket[det, pq].
  Buffer<T> g1_buf = AllocateSolverBuffer<T>(allocator, pairs);
  std::ranges::fill(g1_buf.Span(), T{});
  const NDArray<T, 2> g1(g1_buf.Span(), {orbitals, orbitals});
  {
    const auto row_begin = (det_dim * my_rank) / n_ranks;
    const auto row_end = (det_dim * (my_rank + 1)) / n_ranks;
    for (std::size_t det = row_begin; det < row_end; ++det) {
      const T b_conj = ArrayConjugate(bra.At({det}));
      if (b_conj == T{}) {
        continue;
      }
      const auto* k_row = v1_ket.Data() + det * pairs;
      for (std::size_t pq = 0; pq < pairs; ++pq) {
        g1_buf.Data()[pq] += b_conj * k_row[pq];
      }
    }
    if (n_ranks > 1) {
      context->Sum(g1_buf.Span());
    }
    if (owns && outputs.rdm1.Size()) {
      CopyInto(g1.AsConst(), outputs.rdm1);
    }
  }
  if (max_degree == 1) {
    return;
  }

  // 2-RDM: M_2 via GEMM over rank's determinant slice + Sum!
  const auto n4 = ArrayMultiply(pairs, pairs);
  Buffer<T> m2_raw_buf = AllocateSolverBuffer<T>(allocator, n4);
  std::ranges::fill(m2_raw_buf.Span(), T{});
  {
    const auto row_begin = (det_dim * my_rank) / n_ranks;
    const auto row_end = (det_dim * (my_rank + 1)) / n_ranks;
    const auto rows = row_end - row_begin;
    if (rows) {
      const NDArray<const T, 2> left(
          v1_bra_span.subspan(row_begin * pairs, rows * pairs), {rows, pairs});
      const NDArray<const T, 2> right(
          v1_ket.Span().subspan(row_begin * pairs, rows * pairs),
          {rows, pairs});
      const NDArray<T, 2> block(m2_raw_buf.Span(), {pairs, pairs});
      MatmulInto(left.Adjoint(), right, block);
    }
    if (n_ranks > 1) {
      context->Sum(m2_raw_buf.Span());
    }
  }
  Buffer<T> m2_buf = AllocateSolverBuffer<T>(allocator, n4);
  const NDArray<T, 4> m2(m2_buf.Span(),
                         {orbitals, orbitals, orbitals, orbitals});
  for (std::size_t q1 = 0; q1 < orbitals; ++q1) {
    for (std::size_t p1 = 0; p1 < orbitals; ++p1) {
      const auto b_idx = q1 * orbitals + p1;
      for (std::size_t p2 = 0; p2 < orbitals; ++p2) {
        for (std::size_t q2 = 0; q2 < orbitals; ++q2) {
          const auto k_idx = p2 * orbitals + q2;
          m2.At({p1, q1, p2, q2}) = m2_raw_buf.Data()[b_idx * pairs + k_idx];
        }
      }
    }
  }
  m2_raw_buf = {};

  Buffer<T> g2_buf = AllocateSolverBuffer<T>(allocator, n4);
  const NDArray<T, 4> g2(g2_buf.Span(),
                         {orbitals, orbitals, orbitals, orbitals});
  if (electrons >= 2) {
    CISpinFreeMoment2ToCanonicalInto(g1.AsConst(), m2.AsConst(), g2);
  } else {
    FillInto(g2, T{});
  }
  if (owns && outputs.rdm2.Size()) {
    CopyInto(g2.AsConst(), outputs.rdm2);
  }
  if (max_degree == 2) {
    return;
  }

  // 3-RDM and 4-RDM: page over determinants [first, end), building
  // P2[det - first, ab, cd] = <det | E_{ab} E_{cd} | state>.
  constexpr std::size_t kPageRows = 64;
  const auto pages = det_dim / kPageRows + (det_dim % kPageRows != 0);
  const auto fill_p2_page = [&](std::size_t first, std::size_t end,
                                std::span<const T> v1_src, std::span<T> panel) {
    const auto rows = end - first;
    std::ranges::fill(panel.first(rows * n4), T{});
    for (std::size_t det = first; det < end; ++det) {
      const auto ia = det / nb, ib = det % nb;
      auto* dst_row = panel.data() + (det - first) * n4;
      for (auto k = alpha_hops.row_offsets[ia];
           k < alpha_hops.row_offsets[ia + 1]; ++k) {
        const auto& lnk = alpha_hops.row_links[k];
        auto* dst = dst_row + lnk.pq * pairs;
        const auto* src = v1_src.data() + (lnk.from * nb + ib) * pairs;
        const T w(lnk.sign);
        for (std::size_t cd = 0; cd < pairs; ++cd) {
          dst[cd] += w * src[cd];
        }
      }
      for (auto k = beta_hops.row_offsets[ib];
           k < beta_hops.row_offsets[ib + 1]; ++k) {
        const auto& lnk = beta_hops.row_links[k];
        auto* dst = dst_row + lnk.pq * pairs;
        const auto* src = v1_src.data() + (ia * nb + lnk.from) * pairs;
        const T w(lnk.sign);
        for (std::size_t cd = 0; cd < pairs; ++cd) {
          dst[cd] += w * src[cd];
        }
      }
    }
  };

  Buffer<T> p2_bra_buf =
      AllocateSolverBuffer<T>(allocator, ArrayMultiply(kPageRows, n4));
  Buffer<T> p2_ket_buf =
      (max_degree >= 4 && !same_state)
          ? AllocateSolverBuffer<T>(allocator, ArrayMultiply(kPageRows, n4))
          : Buffer<T>{};

  const auto n6 = ArrayMultiply(n4, pairs);
  Buffer<T> gram3_buf = AllocateSolverBuffer<T>(allocator, n6);
  std::ranges::fill(gram3_buf.Span(), T{});

  if (max_degree < 4) {
    for (std::size_t page = my_rank; page < pages; page += n_ranks) {
      const auto first = page * kPageRows;
      const auto end = std::min(det_dim, first + kPageRows);
      const auto rows = end - first;
      fill_p2_page(first, end, v1_bra_span, p2_bra_buf.Span());
      const NDArray<const T, 2> left(p2_bra_buf.Span().first(rows * n4),
                                     {rows, n4});
      const NDArray<const T, 2> right(
          v1_ket.Span().subspan(first * pairs, rows * pairs), {rows, pairs});
      const NDArray<T, 2> g3_block(gram3_buf.Span(), {n4, pairs});
      MatmulInto(left.Adjoint(), right, g3_block, {}, T{1}, T{1});
    }
  } else {
    constexpr std::size_t kTileColsB = 256;
    Buffer<T> gram4_tile = AllocateSolverBuffer<T>(
        allocator, ArrayMultiply(std::min(kTileColsB, n4), n4));
    for (std::size_t cb0 = 0; cb0 < n4; cb0 += kTileColsB) {
      const auto cb_len = std::min(kTileColsB, n4 - cb0);
      auto tile_span = gram4_tile.Span().first(cb_len * n4);
      std::ranges::fill(tile_span, T{});
      const NDArray<T, 2> g4_block(tile_span, {cb_len, n4});

      for (std::size_t page = my_rank; page < pages; page += n_ranks) {
        const auto first = page * kPageRows;
        const auto end = std::min(det_dim, first + kPageRows);
        const auto rows = end - first;
        fill_p2_page(first, end, v1_bra_span, p2_bra_buf.Span());
        if (cb0 == 0) {
          const NDArray<const T, 2> left(p2_bra_buf.Span().first(rows * n4),
                                         {rows, n4});
          const NDArray<const T, 2> right(
              v1_ket.Span().subspan(first * pairs, rows * pairs),
              {rows, pairs});
          const NDArray<T, 2> g3_block(gram3_buf.Span(), {n4, pairs});
          MatmulInto(left.Adjoint(), right, g3_block, {}, T{1}, T{1});
        }
        std::span<T> ket_span = p2_bra_buf.Span();
        if (!same_state) {
          fill_p2_page(first, end, v1_ket.Span(), p2_ket_buf.Span());
          ket_span = p2_ket_buf.Span();
        }
        const NDArray<const T, 2> full_left(p2_bra_buf.Span().first(rows * n4),
                                            {rows, n4});
        const auto left_slice =
            full_left.SliceAxis(1, NDArraySlice::Range(cb0, cb0 + cb_len));
        const NDArray<const T, 2> right_p2(ket_span.first(rows * n4),
                                           {rows, n4});
        MatmulInto(left_slice.Adjoint(), right_p2, g4_block, {}, T{1}, T{1});
      }

      if (n_ranks > 1) {
        context->Sum(tile_span);
      }
      if (owns && outputs.rdm4.Size() && electrons >= 4) {
        // In P2_bra, col_b = (q2 * n + p2) * pairs + (q1 * n + p1)
        // because <det | E_{q2 p2} E_{q1 p1} | bra> = ((E_{p1 q1} E_{p2 q2})†
        // |bra>)[det]!
        for (std::size_t i = 0; i < cb_len; ++i) {
          const auto col_b = cb0 + i;
          const auto q2p2 = col_b / pairs, q1p1 = col_b % pairs;
          const auto q2 = q2p2 / orbitals, p2 = q2p2 % orbitals;
          const auto q1 = q1p1 / orbitals, p1 = q1p1 % orbitals;
          for (std::size_t col_k = 0; col_k < n4; ++col_k) {
            const auto p3q3 = col_k / pairs, p4q4 = col_k % pairs;
            const auto p3 = p3q3 / orbitals, q3 = p3q3 % orbitals;
            const auto p4 = p4q4 / orbitals, q4 = p4q4 % orbitals;
            outputs.rdm4.At({p1, p2, p3, p4, q1, q2, q3, q4}) +=
                g4_block.At({i, col_k});
          }
        }
      }
    }
  }

  if (n_ranks > 1) {
    context->Sum(gram3_buf.Span());
  }

  if (owns) {
    Buffer<T> m3_buf = AllocateSolverBuffer<T>(allocator, n6);
    const NDArray<T, 6> m3(m3_buf.Span(), {orbitals, orbitals, orbitals,
                                           orbitals, orbitals, orbitals});
    for (std::size_t col_b = 0; col_b < n4; ++col_b) {
      const auto q2p2 = col_b / pairs, q1p1 = col_b % pairs;
      const auto q2 = q2p2 / orbitals, p2 = q2p2 % orbitals;
      const auto q1 = q1p1 / orbitals, p1 = q1p1 % orbitals;
      for (std::size_t p3 = 0; p3 < orbitals; ++p3) {
        for (std::size_t q3 = 0; q3 < orbitals; ++q3) {
          const auto col_k = p3 * orbitals + q3;
          m3.At({p1, q1, p2, q2, p3, q3}) =
              gram3_buf.Data()[col_b * pairs + col_k];
        }
      }
    }
    gram3_buf = {};

    Buffer<T> g3_buf = AllocateSolverBuffer<T>(allocator, n6);
    const NDArray<T, 6> g3(g3_buf.Span(), {orbitals, orbitals, orbitals,
                                           orbitals, orbitals, orbitals});
    if (electrons >= 3) {
      CISpinFreeMoment3ToCanonicalInto(g2.AsConst(), m2.AsConst(), m3.AsConst(),
                                       g3);
    } else {
      FillInto(g3, T{});
    }
    if (outputs.rdm3.Size()) {
      CopyInto(g3.AsConst(), outputs.rdm3);
    }
    if (outputs.rdm4.Size()) {
      if (electrons >= 4) {
        CISpinFreeMoment4ToCanonicalInPlace(g3.AsConst(), m2.AsConst(),
                                            m3.AsConst(), outputs.rdm4);
      } else {
        FillInto(outputs.rdm4, T{});
      }
    }
  }
}

// Exact multiset combination count H(n, k) = C(n + k - 1, k) for joint-pair
// symmetric spin-free RDM packing (0 <= c_0 <= ... <= c_{k-1} < n).
constexpr std::size_t CISpinFreeJointPackedCount(std::size_t orbitals,
                                                 std::size_t degree) {
  if (degree == 0) {
    return 1;
  }
  const auto pairs = orbitals * orbitals;
  if (pairs == 0) {
    return 0;
  }
  return CIParticleCombination(pairs + degree - 1, degree);
}

// Direct exact canonical spin-free 1..4 RDM/TRDM builder storing rank-4 in
// joint-permutation nondecreasing pair order (0 <= c1 <= c2 <= c3 <= c4 < n^2)
// without ever allocating the dense n^8 tensor. Optional rdm1..rdm3 remain in
// dense canonical order (small: <= n^6) while rdm4_joint has length H(n^2, 4).
template <LapackScalar T>
void CISpinFreeCanonicalRDM4JointPackedFromDeterminantsInto(
    std::size_t orbitals, std::size_t alpha_electrons,
    std::size_t beta_electrons, NDArray<const T, 1> bra,
    NDArray<const T, 1> ket, Allocator allocator, ExecutionContext* context,
    int root, NDArray<T, 2> rdm1, NDArray<T, 4> rdm2, NDArray<T, 6> rdm3,
    std::span<T> rdm4_joint, std::size_t max_degree_hint = 4) {
  using Word = CIDeterminantSpace::Word;
  const bool owns = !context || context->Rank() == root;
  const auto max_degree = context && context->Size() > 1
                              ? max_degree_hint
                              : (!rdm4_joint.empty() ? 4UZ
                                 : rdm3.Size()       ? 3UZ
                                 : rdm2.Size()       ? 2UZ
                                 : rdm1.Size()       ? 1UZ
                                                     : 0UZ);
  const auto electrons = ArraySizeAdd(alpha_electrons, beta_electrons);
  const auto pairs = ArrayMultiply(orbitals, orbitals);
  const auto h4 = CISpinFreeJointPackedCount(orbitals, 4);
  if (owns && !rdm4_joint.empty()) {
    ArrayRequire(rdm4_joint.size() == h4, ArrayErrorCode::kShape);
  }
  const auto clear_outputs = [&] {
    if (!owns) {
      return;
    }
    if (rdm1.Size()) {
      FillInto(rdm1, T{});
    }
    if (rdm2.Size()) {
      FillInto(rdm2, T{});
    }
    if (rdm3.Size()) {
      FillInto(rdm3, T{});
    }
    if (!rdm4_joint.empty()) {
      std::ranges::fill(rdm4_joint, T{});
    }
  };
  if (max_degree == 0 || orbitals == 0 || electrons == 0) {
    clear_outputs();
    return;
  }
  if (max_degree < 4) {
    CISpinFreeRDMOutputs<T> outs{rdm1, rdm2, rdm3, {}};
    CISpinFreeCanonicalRDMsFromDeterminantsInto<T>(
        orbitals, alpha_electrons, beta_electrons, bra, ket, allocator, context,
        root, outs, max_degree);
    if (owns && !rdm4_joint.empty()) {
      std::ranges::fill(rdm4_joint, T{});
    }
    return;
  }

  const CIDeterminantSpace up(orbitals, alpha_electrons, allocator,
                              kMaxAllocation);
  const CIDeterminantSpace down(orbitals, beta_electrons, allocator,
                                kMaxAllocation);
  const auto na = up.Dimension(), nb = down.Dimension();
  const auto det_dim = ArrayMultiply(na, nb);
  ArrayRequire(bra.Size() == det_dim && ket.Size() == det_dim,
               ArrayErrorCode::kShape);
  clear_outputs();

  PmrResource resource(allocator);
  struct RowLink {
    std::uint32_t pq, from;
    int sign;
  };
  struct SpinHops {
    std::pmr::vector<std::size_t> row_offsets;
    std::pmr::vector<RowLink> row_links;
    explicit SpinHops(std::pmr::memory_resource* res)
        : row_offsets(res), row_links(res) {}
  };
  const auto build_hops = [&](const CIDeterminantSpace& sp) {
    SpinHops sh(&resource);
    const auto d = sp.Dimension();
    sh.row_offsets.assign(d + 1, 0);
    const auto words = CIDeterminantSpace::Words(orbitals);
    auto bits = AllocateSolverBuffer<Word>(allocator, words);
    if (sp.Electrons() == 0) {
      return sh;
    }
    std::pmr::vector<std::pmr::vector<RowLink>> by_row(d, &resource);
    for (std::size_t from = 0; from < d; ++from) {
      sp.UnrankInto(from, bits.Span());
      for (auto q = sp.Next(bits.Span(), 0, true); q < orbitals;
           q = sp.Next(bits.Span(), q + 1, true)) {
        const int sq = CIDeterminantSpace::Phase(bits.Span(), q);
        CIDeterminantSpace::Toggle(bits.Span(), q);
        for (auto p = sp.Next(bits.Span(), 0, false); p < orbitals;
             p = sp.Next(bits.Span(), p + 1, false)) {
          const int s = sq * CIDeterminantSpace::Phase(bits.Span(), p);
          CIDeterminantSpace::Toggle(bits.Span(), p);
          const auto to = sp.RankOccupation(bits.Span());
          by_row[to].push_back({as<std::uint32_t>(p * orbitals + q),
                                as<std::uint32_t>(from), s});
          CIDeterminantSpace::Toggle(bits.Span(), p);
        }
        CIDeterminantSpace::Toggle(bits.Span(), q);
      }
    }
    for (std::size_t r = 0; r < d; ++r) {
      sh.row_offsets[r + 1] = sh.row_offsets[r] + by_row[r].size();
      sh.row_links.insert(sh.row_links.end(), by_row[r].begin(),
                          by_row[r].end());
    }
    return sh;
  };

  const auto alpha_hops = build_hops(up);
  const auto beta_hops = build_hops(down);
  const std::size_t n_ranks =
      context && context->Size() > 1 ? as<std::size_t>(context->Size()) : 1UZ;
  const std::size_t my_rank =
      context && context->Size() > 1 ? as<std::size_t>(context->Rank()) : 0UZ;

  const auto build_v1 = [&](NDArray<const T, 1> state) {
    Buffer<T> v1 =
        AllocateSolverBuffer<T>(allocator, ArrayMultiply(det_dim, pairs));
    std::ranges::fill(v1.Span(), T{});
    const auto row_begin = (det_dim * my_rank) / n_ranks;
    const auto row_end = (det_dim * (my_rank + 1)) / n_ranks;
    auto* out = v1.Data();
    for (std::size_t det = row_begin; det < row_end; ++det) {
      const auto ia = det / nb, ib = det % nb;
      auto* dst = out + det * pairs;
      for (auto k = alpha_hops.row_offsets[ia];
           k < alpha_hops.row_offsets[ia + 1]; ++k) {
        const auto& lnk = alpha_hops.row_links[k];
        dst[lnk.pq] += T(lnk.sign) * state.At({lnk.from * nb + ib});
      }
      for (auto k = beta_hops.row_offsets[ib];
           k < beta_hops.row_offsets[ib + 1]; ++k) {
        const auto& lnk = beta_hops.row_links[k];
        dst[lnk.pq] += T(lnk.sign) * state.At({ia * nb + lnk.from});
      }
    }
    if (n_ranks > 1) {
      context->Sum(v1.Span());
    }
    return v1;
  };

  const bool same_state = bra.data() == ket.data() &&
                          bra.Size() == ket.Size() &&
                          bra.strides()[0] == ket.strides()[0] &&
                          bra.IsConjugated() == ket.IsConjugated();
  auto v1_ket = build_v1(ket);
  Buffer<T> v1_bra_buf = same_state ? Buffer<T>{} : build_v1(bra);
  const std::span<const T> v1_bra_span =
      same_state ? std::span<const T>(v1_ket.Span())
                 : std::span<const T>(v1_bra_buf.Span());

  // 1-RDM
  Buffer<T> g1_buf = AllocateSolverBuffer<T>(allocator, pairs);
  std::ranges::fill(g1_buf.Span(), T{});
  const NDArray<T, 2> g1(g1_buf.Span(), {orbitals, orbitals});
  {
    const auto row_begin = (det_dim * my_rank) / n_ranks;
    const auto row_end = (det_dim * (my_rank + 1)) / n_ranks;
    for (std::size_t det = row_begin; det < row_end; ++det) {
      const T b_conj = ArrayConjugate(bra.At({det}));
      if (b_conj == T{}) {
        continue;
      }
      const auto* k_row = v1_ket.Data() + det * pairs;
      for (std::size_t pq = 0; pq < pairs; ++pq) {
        g1_buf.Data()[pq] += b_conj * k_row[pq];
      }
    }
    if (n_ranks > 1) {
      context->Sum(g1_buf.Span());
    }
    if (owns && rdm1.Size()) {
      CopyInto(g1.AsConst(), rdm1);
    }
  }

  // 2-RDM
  const auto n4 = ArrayMultiply(pairs, pairs);
  Buffer<T> m2_raw_buf = AllocateSolverBuffer<T>(allocator, n4);
  std::ranges::fill(m2_raw_buf.Span(), T{});
  {
    const auto row_begin = (det_dim * my_rank) / n_ranks;
    const auto row_end = (det_dim * (my_rank + 1)) / n_ranks;
    const auto rows = row_end - row_begin;
    if (rows) {
      const NDArray<const T, 2> left(
          v1_bra_span.subspan(row_begin * pairs, rows * pairs), {rows, pairs});
      const NDArray<const T, 2> right(
          v1_ket.Span().subspan(row_begin * pairs, rows * pairs),
          {rows, pairs});
      const NDArray<T, 2> block(m2_raw_buf.Span(), {pairs, pairs});
      MatmulInto(left.Adjoint(), right, block);
    }
    if (n_ranks > 1) {
      context->Sum(m2_raw_buf.Span());
    }
  }
  Buffer<T> m2_buf = AllocateSolverBuffer<T>(allocator, n4);
  const NDArray<T, 4> m2(m2_buf.Span(),
                         {orbitals, orbitals, orbitals, orbitals});
  for (std::size_t q1 = 0; q1 < orbitals; ++q1) {
    for (std::size_t p1 = 0; p1 < orbitals; ++p1) {
      const auto b_idx = q1 * orbitals + p1;
      for (std::size_t p2 = 0; p2 < orbitals; ++p2) {
        for (std::size_t q2 = 0; q2 < orbitals; ++q2) {
          const auto k_idx = p2 * orbitals + q2;
          m2.At({p1, q1, p2, q2}) = m2_raw_buf.Data()[b_idx * pairs + k_idx];
        }
      }
    }
  }
  m2_raw_buf = {};
  Buffer<T> g2_buf = AllocateSolverBuffer<T>(allocator, n4);
  const NDArray<T, 4> g2(g2_buf.Span(),
                         {orbitals, orbitals, orbitals, orbitals});
  if (electrons >= 2) {
    CISpinFreeMoment2ToCanonicalInto(g1.AsConst(), m2.AsConst(), g2);
  } else {
    FillInto(g2, T{});
  }
  if (owns && rdm2.Size()) {
    CopyInto(g2.AsConst(), rdm2);
  }

  // Ordered pair maps for canonical c1 <= c2 <= c3 <= c4:
  // Bra list ordered by (c2, c1) with c1 <= c2; Ket list by (c3, c4) c3 <= c4.
  const auto h2 = (pairs * (pairs + 1)) / 2;
  Buffer<std::uint32_t> bra_col_map =
      AllocateSolverBuffer<std::uint32_t>(allocator, h2);
  Buffer<std::uint32_t> bra_c1 =
      AllocateSolverBuffer<std::uint32_t>(allocator, h2);
  Buffer<std::uint32_t> bra_c2 =
      AllocateSolverBuffer<std::uint32_t>(allocator, h2);
  Buffer<std::uint32_t> ket_col_map =
      AllocateSolverBuffer<std::uint32_t>(allocator, h2);
  Buffer<std::uint32_t> ket_c3 =
      AllocateSolverBuffer<std::uint32_t>(allocator, h2);
  Buffer<std::uint32_t> ket_c4 =
      AllocateSolverBuffer<std::uint32_t>(allocator, h2);
  Buffer<std::size_t> ket_c3_start =
      AllocateSolverBuffer<std::size_t>(allocator, pairs + 1);
  {
    std::size_t ib = 0;
    for (std::size_t c2 = 0; c2 < pairs; ++c2) {
      const auto p2 = c2 / orbitals, q2 = c2 % orbitals;
      const auto q2p2 = q2 * orbitals + p2;
      for (std::size_t c1 = 0; c1 <= c2; ++c1, ++ib) {
        const auto p1 = c1 / orbitals, q1 = c1 % orbitals;
        const auto q1p1 = q1 * orbitals + p1;
        bra_col_map.Data()[ib] = as<std::uint32_t>(q2p2 * pairs + q1p1);
        bra_c1.Data()[ib] = as<std::uint32_t>(c1);
        bra_c2.Data()[ib] = as<std::uint32_t>(c2);
      }
    }
    std::size_t ik = 0;
    for (std::size_t c3 = 0; c3 < pairs; ++c3) {
      ket_c3_start.Data()[c3] = ik;
      for (std::size_t c4 = c3; c4 < pairs; ++c4, ++ik) {
        ket_col_map.Data()[ik] = as<std::uint32_t>(c3 * pairs + c4);
        ket_c3.Data()[ik] = as<std::uint32_t>(c3);
        ket_c4.Data()[ik] = as<std::uint32_t>(c4);
      }
    }
    ket_c3_start.Data()[pairs] = ik;
  }

  // Precompute binomial tables for fast colex addressing c1 + C(c2+1,2) +
  // C(c3+2,3) + C(c4+3,4).
  Buffer<std::size_t> bin2 =
      AllocateSolverBuffer<std::size_t>(allocator, pairs);
  Buffer<std::size_t> bin3 =
      AllocateSolverBuffer<std::size_t>(allocator, pairs);
  Buffer<std::size_t> bin4 =
      AllocateSolverBuffer<std::size_t>(allocator, pairs);
  for (std::size_t c = 0; c < pairs; ++c) {
    bin2.Data()[c] = CIParticleCombination(c + 1, 2);
    bin3.Data()[c] = CIParticleCombination(c + 2, 3);
    bin4.Data()[c] = CIParticleCombination(c + 3, 4);
  }

  constexpr std::size_t kPageRows = 128;
  const auto pages = det_dim / kPageRows + (det_dim % kPageRows != 0);
  const auto fill_p2_page = [&](std::size_t first, std::size_t end,
                                std::span<const T> v1_src, std::span<T> panel) {
    const auto rows = end - first;
    std::ranges::fill(panel.first(rows * n4), T{});
    for (std::size_t det = first; det < end; ++det) {
      const auto ia = det / nb, ib = det % nb;
      auto* dst_row = panel.data() + (det - first) * n4;
      for (auto k = alpha_hops.row_offsets[ia];
           k < alpha_hops.row_offsets[ia + 1]; ++k) {
        const auto& lnk = alpha_hops.row_links[k];
        auto* dst = dst_row + lnk.pq * pairs;
        const auto* src = v1_src.data() + (lnk.from * nb + ib) * pairs;
        const T w(lnk.sign);
        for (std::size_t cd = 0; cd < pairs; ++cd) {
          dst[cd] += w * src[cd];
        }
      }
      for (auto k = beta_hops.row_offsets[ib];
           k < beta_hops.row_offsets[ib + 1]; ++k) {
        const auto& lnk = beta_hops.row_links[k];
        auto* dst = dst_row + lnk.pq * pairs;
        const auto* src = v1_src.data() + (ia * nb + lnk.from) * pairs;
        const T w(lnk.sign);
        for (std::size_t cd = 0; cd < pairs; ++cd) {
          dst[cd] += w * src[cd];
        }
      }
    }
  };

  Buffer<T> p2_bra_buf =
      AllocateSolverBuffer<T>(allocator, ArrayMultiply(kPageRows, n4));
  Buffer<T> p2_ket_buf =
      !same_state
          ? AllocateSolverBuffer<T>(allocator, ArrayMultiply(kPageRows, n4))
          : Buffer<T>{};
  Buffer<T> p2_bra_half =
      AllocateSolverBuffer<T>(allocator, ArrayMultiply(kPageRows, h2));
  Buffer<T> p2_ket_half =
      AllocateSolverBuffer<T>(allocator, ArrayMultiply(kPageRows, h2));

  const auto n6 = ArrayMultiply(n4, pairs);
  Buffer<T> gram3_buf = AllocateSolverBuffer<T>(allocator, n6);
  std::ranges::fill(gram3_buf.Span(), T{});

  // Local accumulator for canonical joint-packed M_4 (reduced once across MPI).
  Buffer<T> m4_joint_buf =
      electrons >= 4 ? AllocateSolverBuffer<T>(allocator, h4) : Buffer<T>{};
  if (m4_joint_buf.Size()) {
    std::ranges::fill(m4_joint_buf.Span(), T{});
  }
  constexpr std::size_t kTileColsB = 256;
  Buffer<T> gram4_tile =
      electrons >= 4
          ? AllocateSolverBuffer<T>(allocator,
                                    ArrayMultiply(std::min(kTileColsB, h2), h2))
          : Buffer<T>{};

  // Single pass over determinant pages! Zero P2 recomputation across tiles!
  for (std::size_t page = my_rank; page < pages; page += n_ranks) {
    const auto first = page * kPageRows;
    const auto end = std::min(det_dim, first + kPageRows);
    const auto rows = end - first;
    fill_p2_page(first, end, v1_bra_span, p2_bra_buf.Span());
    {
      const NDArray<const T, 2> left(p2_bra_buf.Span().first(rows * n4),
                                     {rows, n4});
      const NDArray<const T, 2> right(
          v1_ket.Span().subspan(first * pairs, rows * pairs), {rows, pairs});
      const NDArray<T, 2> g3_block(gram3_buf.Span(), {n4, pairs});
      MatmulInto(left.Adjoint(), right, g3_block, {}, T{1}, T{1});
    }
    if (electrons < 4) {
      continue;
    }
    std::span<const T> ket_full = p2_bra_buf.Span();
    if (!same_state) {
      fill_p2_page(first, end, v1_ket.Span(), p2_ket_buf.Span());
      ket_full = p2_ket_buf.Span();
    }
    // Gather half-packed bra (c1 <= c2) and ket (c3 <= c4) panels.
    for (std::size_t r = 0; r < rows; ++r) {
      const auto* src_b = p2_bra_buf.Data() + r * n4;
      const auto* src_k = ket_full.data() + r * n4;
      auto* dst_b = p2_bra_half.Data() + r * h2;
      auto* dst_k = p2_ket_half.Data() + r * h2;
      for (std::size_t c = 0; c < h2; ++c) {
        dst_b[c] = src_b[bra_col_map.Data()[c]];
        dst_k[c] = src_k[ket_col_map.Data()[c]];
      }
    }
    const NDArray<const T, 2> left_half(p2_bra_half.Span().first(rows * h2),
                                        {rows, h2});
    const NDArray<const T, 2> right_half(p2_ket_half.Span().first(rows * h2),
                                         {rows, h2});
    for (std::size_t cb0 = 0; cb0 < h2; cb0 += kTileColsB) {
      const auto cb_len = std::min(kTileColsB, h2 - cb0);
      const auto c2_min = bra_c2.Data()[cb0];
      const auto j_base = ket_c3_start.Data()[c2_min];
      const auto k_cols = h2 - j_base;
      if (k_cols == 0) {
        continue;
      }
      auto tile_span = gram4_tile.Span().first(cb_len * k_cols);
      const NDArray<T, 2> g4_block(tile_span, {cb_len, k_cols});
      const auto left_slice =
          left_half.SliceAxis(1, NDArraySlice::Range(cb0, cb0 + cb_len));
      const auto right_slice =
          right_half.SliceAxis(1, NDArraySlice::Range(j_base, h2));
      MatmulInto(left_slice.Adjoint(), right_slice, g4_block, {}, T{1}, T{0});
      auto* m4_out = m4_joint_buf.Data();
      for (std::size_t i = 0; i < cb_len; ++i) {
        const auto c1 = bra_c1.Data()[cb0 + i];
        const auto c2 = bra_c2.Data()[cb0 + i];
        const auto prefix = as<std::size_t>(c1) + bin2.Data()[c2];
        const auto j_start = ket_c3_start.Data()[c2];
        const auto* row_ptr = tile_span.data() + i * k_cols;
        for (std::size_t j = j_start; j < h2; ++j) {
          const auto c3 = ket_c3.Data()[j];
          const auto c4 = ket_c4.Data()[j];
          const auto idx4 = prefix + bin3.Data()[c3] + bin4.Data()[c4];
          m4_out[idx4] += row_ptr[j - j_base];
        }
      }
    }
  }

  if (n_ranks > 1) {
    context->Sum(gram3_buf.Span());
    if (m4_joint_buf.Size()) {
      context->Sum(m4_joint_buf.Span());
    }
  }

  if (owns) {
    Buffer<T> m3_buf = AllocateSolverBuffer<T>(allocator, n6);
    const NDArray<T, 6> m3(m3_buf.Span(), {orbitals, orbitals, orbitals,
                                           orbitals, orbitals, orbitals});
    for (std::size_t col_b = 0; col_b < n4; ++col_b) {
      const auto q2p2 = col_b / pairs, q1p1 = col_b % pairs;
      const auto q2 = q2p2 / orbitals, p2 = q2p2 % orbitals;
      const auto q1 = q1p1 / orbitals, p1 = q1p1 % orbitals;
      for (std::size_t p3 = 0; p3 < orbitals; ++p3) {
        for (std::size_t q3 = 0; q3 < orbitals; ++q3) {
          const auto col_k = p3 * orbitals + q3;
          m3.At({p1, q1, p2, q2, p3, q3}) =
              gram3_buf.Data()[col_b * pairs + col_k];
        }
      }
    }
    gram3_buf = {};

    Buffer<T> g3_buf = AllocateSolverBuffer<T>(allocator, n6);
    const NDArray<T, 6> g3(g3_buf.Span(), {orbitals, orbitals, orbitals,
                                           orbitals, orbitals, orbitals});
    if (electrons >= 3) {
      CISpinFreeMoment3ToCanonicalInto(g2.AsConst(), m2.AsConst(), m3.AsConst(),
                                       g3);
    } else {
      FillInto(g3, T{});
    }
    if (rdm3.Size()) {
      CopyInto(g3.AsConst(), rdm3);
    }
    if (!rdm4_joint.empty()) {
      if (electrons >= 4) {
        const auto e2_e1 = [&](std::size_t a, std::size_t b, std::size_t c,
                               std::size_t d, std::size_t p4, std::size_t q4) {
          auto v = m3.At({a, b, c, d, p4, q4});
          if (b == c) {
            v -= m2.At({a, d, p4, q4});
          }
          return v;
        };
        for (std::size_t c4 = 0; c4 < pairs; ++c4) {
          const auto p4 = c4 / orbitals, q4 = c4 % orbitals;
          const auto b4 = bin4.Data()[c4];
          for (std::size_t c3 = 0; c3 <= c4; ++c3) {
            const auto p3 = c3 / orbitals, q3 = c3 % orbitals;
            const auto b34 = b4 + bin3.Data()[c3];
            const bool d34 = (q3 == p4);
            for (std::size_t c2 = 0; c2 <= c3; ++c2) {
              const auto p2 = c2 / orbitals, q2 = c2 % orbitals;
              const auto b234 = b34 + bin2.Data()[c2];
              const bool d23 = (q2 == p3);
              const bool d24 = (q2 == p4);
              for (std::size_t c1 = 0; c1 <= c2; ++c1) {
                const auto p1 = c1 / orbitals, q1 = c1 % orbitals;
                const auto idx4 = b234 + c1;
                auto val = m4_joint_buf.Data()[idx4];
                if (q1 == p2) {
                  val -= m3.At({p1, q2, p3, q3, p4, q4});
                }
                if (q1 == p3) {
                  val -= e2_e1(p1, q3, p2, q2, p4, q4);
                }
                if (d23) {
                  val -= e2_e1(p1, q1, p2, q3, p4, q4);
                }
                if (q1 == p4) {
                  val -= g3.At({p1, p2, p3, q4, q2, q3});
                }
                if (d24) {
                  val -= g3.At({p1, p2, p3, q1, q4, q3});
                }
                if (d34) {
                  val -= g3.At({p1, p2, p3, q1, q2, q4});
                }
                rdm4_joint[idx4] = val;
              }
            }
          }
        }
      } else {
        std::ranges::fill(rdm4_joint, T{});
      }
    }
  }
}

}  // namespace autoqc
#endif  // AUTOQC_CI_RDM_HPP
