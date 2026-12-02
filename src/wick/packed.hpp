#ifndef AUTOQC_WICK_PACKED_HPP
#define AUTOQC_WICK_PACKED_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory_resource>
#include <new>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"
#include "wick/contraction.hpp"

namespace autoqc {
template <ModuleMemoryElement T, class Data>
class WickContractionWorkspace;

enum class WickPackingKind : std::uint8_t {
  kDense,
  kAntisymmetricGroups,
  kJointPairs,
  kSplitPairs
};

enum class WickPackPath : std::uint8_t {
  kNone = 0,
  kFallback = 1,
  kDenseFast = 2,
  kAntisymMap = 3,
  kJointOrSplitPairs = 4,
};

struct WickStepProfile {
  std::size_t step_index = 0;
  std::size_t inputs = 0;
  std::size_t output_rank = 0;
  bool used_panels = false;
  bool has_free_groups = false;
  std::size_t multiplicity = 1;
  std::size_t m_full = 0, n_full = 0, k_full = 0;
  std::size_t m_eff = 0, n_eff = 0, k_eff = 0;
  std::size_t batch_size = 1;
  std::size_t tile_m = 0, tile_n = 0, tile_k = 0;
  WickPackPath pack_a_path = WickPackPath::kNone;
  WickPackPath pack_b_path = WickPackPath::kNone;
  std::size_t n_mixed_a = 0, n_mixed_b = 0;
  std::uint64_t gemm_calls = 0;
  std::uint64_t pack_a_elements = 0;
  std::uint64_t pack_b_elements = 0;
  std::uint64_t scatter_elements = 0;
  std::uint64_t executed_sym_blocks = 0;
  std::uint64_t skipped_sym_blocks = 0;
  std::uint64_t actual_gemm_muls = 0;
  double decode_seconds = 0.0;
  double pack_a_seconds = 0.0;
  double pack_b_seconds = 0.0;
  double gemm_seconds = 0.0;
  double scatter_seconds = 0.0;
  double total_seconds = 0.0;
};

struct WickExecutionPolicy {
  EinsumExecutionPolicy einsum{};
  // Maximum byte budget for bounded cross-step packed-operand dense expansion
  // inside WickContractionWorkspace (0 disables expansion).
  std::size_t operand_cache_bytes = 0;
  // Minimum step reuse count before a packed leaf is eligible for bounded
  // dense expansion.
  std::size_t min_expand_uses = 2;
  // Minimum dense element count for packing a single-writer antisymmetric
  // intermediate whose consumers all read via canonical/packed kernels
  // (0 disables intermediate packing).
  std::size_t min_pack_intermediate_elems = 65536;
};

struct WickExecutionProfile {
  std::span<WickStepProfile> per_step;
  double validate_seconds = 0.0;
  double expand_seconds = 0.0;
  double panel_total_seconds = 0.0;
  double einsum_total_seconds = 0.0;
  double decode_seconds = 0.0;
  double pack_a_seconds = 0.0;
  double pack_b_seconds = 0.0;
  double gemm_seconds = 0.0;
  double scatter_seconds = 0.0;
  std::uint64_t gemm_calls = 0;
  std::uint64_t panel_steps = 0;
  std::uint64_t einsum_steps = 0;
  std::uint64_t k_reduced_steps = 0;
  std::uint64_t free_reduced_steps = 0;
  std::uint64_t operand_cache_hits = 0;
  std::uint64_t operand_cache_misses = 0;
  std::uint64_t pack_a_elements = 0;
  std::uint64_t pack_b_elements = 0;
  std::uint64_t scatter_elements = 0;
  std::uint64_t nominal_gemm_muls = 0;
  std::uint64_t actual_gemm_muls = 0;
  std::uint64_t executed_sym_blocks = 0;
  std::uint64_t skipped_sym_blocks = 0;
};

// Bounds below keep each intermediate product representable on 32- and
// 64-bit targets. Larger indices use the checked general implementation.
constexpr std::size_t WickFastBinomial(std::size_t n, std::size_t k) {
  static constexpr auto kLut = [] {
    constexpr std::size_t kMaxN = 260;
    std::array<std::array<std::size_t, 3>, kMaxN> t{};
    for (std::size_t m = 0; m < kMaxN; ++m) {
      t[m][0] = m >= 2 ? (m * (m - 1)) / 2 : 0;
      t[m][1] = m >= 3 ? (m * (m - 1) * (m - 2)) / 6 : 0;
      t[m][2] = m >= 4 ? (m * (m - 1) * (m - 2) * (m - 3)) / 24 : 0;
    }
    return t;
  }();
  if (k == 0) {
    return 1;
  }
  if (n < k) {
    return 0;
  }
  if (k == 1) {
    return n;
  }
  if (k <= 4 && n < kLut.size()) {
    return kLut[n][k - 2];
  }
  constexpr bool kWide = std::numeric_limits<std::size_t>::digits >= 64;
  if (k == 2 && n <= (kWide ? 4294967296ULL : 65536ULL)) {
    return (n * (n - 1)) / 2;
  }
  if (k == 3 && n <= (kWide ? 2000000UZ : 1625UZ)) {
    return (n * (n - 1) * (n - 2)) / 6;
  }
  if (k == 4 && n <= (kWide ? 10000UZ : 256UZ)) {
    return (n * (n - 1) * (n - 2) * (n - 3)) / 24;
  }
  return WickCombinationCount(n, k);
}

constexpr std::size_t WickMultisetCombinationCount(std::size_t n,
                                                   std::size_t k) {
  if (k == 0) {
    return 1;
  }
  if (n == 0) {
    return 0;
  }
  return WickCombinationCount(ArraySizeAdd(n, k - 1), k);
}

// Lexicographic rank of strictly increasing tuple 0 <= t[0] < ... < t[w-1] < n.
constexpr std::size_t WickLexRank(std::span<const std::size_t> t,
                                  std::size_t n) {
  const auto w = t.size();
  if (w == 1) {
    return t[0];
  }
  if (w == 2) {
    // The valid tuple rank and the preflight combination count fit in
    // ptrdiff_t, so twice the number of preceding rows fits in size_t.
    return t[0] * (2 * n - 1 - t[0]) / 2 + (t[1] - t[0] - 1);
  }
  std::size_t r = WickFastBinomial(n, w) - 1;
  for (std::size_t k = 0; k < w; ++k) {
    r -= WickFastBinomial(n - 1 - t[k], w - k);
  }
  return r;
}

// Generic descriptor of a requested canonical output coordinate subset.
// Consecutive groups partition the output axes: width 1 spans [0, n); width
// w > 1 spans strictly increasing tuples i_0 < ... < i_{w-1} in lexicographic
// order (size C(n, w)). Describes ONLY the requested output coordinate subset
// and never assumes symmetry of individual terms or intermediates.
template <std::size_t rank>
struct WickCanonicalOutputSpec {
  std::array<std::size_t, rank> groups{};
  std::size_t group_count = 0;

  static constexpr WickCanonicalOutputSpec Dense() noexcept {
    return {};
  }
  static constexpr WickCanonicalOutputSpec FromGroups(
      std::initializer_list<std::size_t> g) {
    WickCanonicalOutputSpec s{};
    ArrayRequire(g.size() <= rank, ArrayErrorCode::kShape);
    for (const auto w : g) {
      ArrayRequire(w > 0, ArrayErrorCode::kShape);
      s.groups[s.group_count++] = w;
    }
    return s;
  }
  constexpr bool IsCanonical() const noexcept {
    for (std::size_t g = 0; g < group_count; ++g) {
      if (groups[g] > 1) {
        return true;
      }
    }
    return false;
  }
  constexpr std::size_t TotalAxes() const noexcept {
    std::size_t sum = 0;
    for (std::size_t g = 0; g < group_count; ++g) {
      sum += groups[g];
    }
    return sum;
  }
  std::size_t ElementCount(std::span<const std::size_t> shape) const {
    if (!IsCanonical()) {
      return ArrayProduct(shape);
    }
    ArrayRequire(TotalAxes() == shape.size(), ArrayErrorCode::kShape);
    std::size_t total = 1, ax = 0;
    for (std::size_t g = 0; g < group_count; ++g) {
      const auto w = groups[g];
      const auto ext = shape[ax];
      for (std::size_t k = 1; k < w; ++k) {
        ArrayRequire(shape[ax + k] == ext, ArrayErrorCode::kShape);
      }
      total = ArrayMultiply(total, w == 1 ? ext : WickCombinationCount(ext, w));
      ax += w;
    }
    return total;
  }
};

// Generic finite Abelian character group (up to 8 1D irreps, identity == 0),
// supporting both real self-dual groups and complex non-self-dual groups
// (e.g. double-group Abelian diagonal subgroups where dual(ir) != ir).
struct WickAbelianGroup {
  static constexpr std::size_t kMaxIrreps = 8;
  std::uint8_t irrep_count = 1;
  std::array<std::array<std::uint8_t, kMaxIrreps>, kMaxIrreps> mult{};
  std::array<std::uint8_t, kMaxIrreps> dual{};

  static constexpr WickAbelianGroup Trivial() noexcept {
    WickAbelianGroup g{};
    g.irrep_count = 1;
    return g;
  }
  constexpr bool IsNontrivial() const noexcept {
    return irrep_count > 1;
  }
  constexpr std::uint8_t Multiply(std::uint8_t a,
                                  std::uint8_t b) const noexcept {
    return mult[a][b];
  }
  constexpr std::uint8_t Dual(std::uint8_t a) const noexcept {
    return dual[a];
  }
  constexpr bool IsSelfDual() const noexcept {
    for (std::uint8_t a = 0; a < irrep_count; ++a) {
      if (dual[a] != a) {
        return false;
      }
    }
    return true;
  }
  void Validate() const {
    ArrayRequire(irrep_count >= 1 && irrep_count <= kMaxIrreps,
                 ArrayErrorCode::kLayout);
    for (std::uint8_t a = 0; a < irrep_count; ++a) {
      ArrayRequire(dual[a] < irrep_count && dual[dual[a]] == a &&
                       mult[a][0] == a && mult[0][a] == a &&
                       mult[a][dual[a]] == 0,
                   ArrayErrorCode::kLayout);
      for (std::uint8_t b = 0; b < irrep_count; ++b) {
        ArrayRequire(mult[a][b] < irrep_count && mult[a][b] == mult[b][a],
                     ArrayErrorCode::kLayout);
      }
    }
    for (std::uint8_t a = 0; a < irrep_count; ++a) {
      for (std::uint8_t b = 0; b < irrep_count; ++b) {
        for (std::uint8_t c = 0; c < irrep_count; ++c) {
          ArrayRequire(mult[mult[a][b]][c] == mult[a][mult[b][c]],
                       ArrayErrorCode::kLayout);
        }
      }
    }
  }
  constexpr bool operator==(const WickAbelianGroup& o) const noexcept {
    if (irrep_count != o.irrep_count) {
      return false;
    }
    for (std::uint8_t a = 0; a < irrep_count; ++a) {
      if (dual[a] != o.dual[a]) {
        return false;
      }
      for (std::uint8_t b = 0; b < irrep_count; ++b) {
        if (mult[a][b] != o.mult[a][b]) {
          return false;
        }
      }
    }
    return true;
  }
};

// Generic Abelian character-conservation promise for a tensor T:
//   T[i_0, ..., i_{r-1}] == 0  unless  prod_a chi_a(i_a) == sector,
// where chi_a(i) = dual(axis_irreps[a][i]) if axis_dual[a] else
// axis_irreps[a][i]. Borrowed axis_irreps spans must outlive bindings/plans.
template <std::size_t rank>
struct WickTensorSymmetry {
  WickAbelianGroup group = WickAbelianGroup::Trivial();
  std::array<std::span<const std::uint8_t>, rank> axis_irreps{};
  std::array<bool, rank> axis_dual{};
  std::uint8_t sector = 0;
  std::size_t arity = 0;
  bool active = false;

  constexpr bool IsActive() const noexcept {
    return active && group.IsNontrivial();
  }
  constexpr std::uint8_t AxisChar(std::size_t axis,
                                  std::size_t idx) const noexcept {
    const auto ir = axis_irreps[axis][idx];
    return axis_dual[axis] ? group.Dual(ir) : ir;
  }
  bool SameStructure(const WickTensorSymmetry& o) const noexcept {
    if (IsActive() != o.IsActive()) {
      return false;
    }
    if (!IsActive()) {
      return true;
    }
    if (arity != o.arity || !(group == o.group)) {
      return false;
    }
    for (std::size_t a = 0; a < arity; ++a) {
      if (axis_dual[a] != o.axis_dual[a] ||
          axis_irreps[a].size() != o.axis_irreps[a].size()) {
        return false;
      }
      if (axis_irreps[a].data() != o.axis_irreps[a].data() &&
          !std::ranges::equal(axis_irreps[a], o.axis_irreps[a])) {
        return false;
      }
    }
    return true;
  }
  WickTensorSymmetry GlobalDual() const noexcept {
    auto d = *this;
    if (!IsActive()) {
      return d;
    }
    for (std::size_t a = 0; a < arity; ++a) {
      d.axis_dual[a] = !d.axis_dual[a];
    }
    d.sector = group.Dual(d.sector);
    return d;
  }
  void Validate(std::span<const std::size_t> shape) const {
    if (!active) {
      return;
    }
    group.Validate();
    ArrayRequire(
        arity <= rank && arity == shape.size() && sector < group.irrep_count,
        ArrayErrorCode::kLayout);
    for (std::size_t a = 0; a < arity; ++a) {
      ArrayRequire(axis_irreps[a].size() == shape[a], ArrayErrorCode::kShape);
      for (const auto ir : axis_irreps[a]) {
        ArrayRequire(ir < group.irrep_count, ArrayErrorCode::kLayout);
      }
    }
  }
};

struct WickSymPropRule {
  bool valid = false;
  bool use_a = false;
  bool use_b = false;
  bool flip_a = false;
  bool flip_b = false;

  std::uint8_t EvalSector(const WickAbelianGroup& g, std::uint8_t sec_a,
                          std::uint8_t sec_b) const noexcept {
    std::uint8_t res = 0;
    if (use_a) {
      res = g.Multiply(res, flip_a ? g.Dual(sec_a) : sec_a);
    }
    if (use_b) {
      res = g.Multiply(res, flip_b ? g.Dual(sec_b) : sec_b);
    }
    return res;
  }
};

// Method-neutral symmetry propagation across a compiled unary/binary Wick step.
template <std::size_t rank, class Step>
std::pair<WickTensorSymmetry<rank>, WickSymPropRule> WickDeriveStepSymmetry(
    const Step& step, std::size_t n_ports, const WickTensorSymmetry<rank>& sa,
    const WickTensorSymmetry<rank>& sb) {
  WickTensorSymmetry<rank> none{};
  WickSymPropRule invalid{};
  if (n_ports == 1) {
    if (!sa.IsActive()) {
      return {none, invalid};
    }
  } else {
    if (!sa.IsActive() || !sb.IsActive() || !(sa.group == sb.group)) {
      return {none, invalid};
    }
  }
  const auto& g = sa.group;
  const bool self_dual = g.IsSelfDual();
  std::array<int, 2 * rank> unique_lbl{};
  std::array<std::span<const std::uint8_t>, 2 * rank> lbl_ir{};
  std::array<int, 2 * rank> exp_a{}, exp_b{};
  std::size_t n_lbl = 0;
  auto find_or_add = [&](int lbl, std::span<const std::uint8_t> ir) -> int {
    for (std::size_t i = 0; i < n_lbl; ++i) {
      if (unique_lbl[i] == lbl) {
        if (lbl_ir[i].size() != ir.size() ||
            (lbl_ir[i].data() != ir.data() &&
             !std::ranges::equal(lbl_ir[i], ir))) {
          return -1;
        }
        return as<int>(i);
      }
    }
    unique_lbl[n_lbl] = lbl;
    lbl_ir[n_lbl] = ir;
    return as<int>(n_lbl++);
  };
  for (std::size_t ax = 0; ax < step.ranks[0]; ++ax) {
    const int idx = find_or_add(step.labels[ax], sa.axis_irreps[ax]);
    if (idx < 0) {
      return {none, invalid};
    }
    exp_a[as<std::size_t>(idx)] += sa.axis_dual[ax] ? -1 : 1;
  }
  if (n_ports == 2) {
    for (std::size_t ax = 0; ax < step.ranks[1]; ++ax) {
      const int idx =
          find_or_add(step.labels[step.ranks[0] + ax], sb.axis_irreps[ax]);
      if (idx < 0) {
        return {none, invalid};
      }
      exp_b[as<std::size_t>(idx)] += sb.axis_dual[ax] ? -1 : 1;
    }
  }
  std::array<bool, 2 * rank> is_free{};
  std::array<std::size_t, rank> free_idx{};
  for (std::size_t ax = 0; ax < step.output_rank; ++ax) {
    bool found = false;
    for (std::size_t i = 0; i < n_lbl; ++i) {
      if (unique_lbl[i] == step.free_labels[ax]) {
        is_free[i] = true;
        free_idx[ax] = i;
        found = true;
        break;
      }
    }
    if (!found) {
      return {none, invalid};
    }
  }
  const int max_try = (n_ports == 2) ? 2 : 1;
  for (int attempt = 0; attempt < max_try; ++attempt) {
    const bool flip_b = (attempt == 1);
    bool ok = true;
    for (std::size_t i = 0; i < n_lbl; ++i) {
      const int net =
          exp_a[i] + ((n_ports == 2) ? (flip_b ? -exp_b[i] : exp_b[i]) : 0);
      if (!is_free[i]) {
        if (net != 0 && (!self_dual || net % 2 != 0)) {
          ok = false;
          break;
        }
      } else {
        if (net != 1 && net != -1 && (!self_dual || net % 2 == 0)) {
          ok = false;
          break;
        }
      }
    }
    if (!ok) {
      continue;
    }
    WickTensorSymmetry<rank> out{};
    out.group = g;
    out.arity = step.output_rank;
    out.active = true;
    for (std::size_t ax = 0; ax < step.output_rank; ++ax) {
      const auto i = free_idx[ax];
      const int net =
          exp_a[i] + ((n_ports == 2) ? (flip_b ? -exp_b[i] : exp_b[i]) : 0);
      out.axis_irreps[ax] = lbl_ir[i];
      out.axis_dual[ax] = self_dual ? false : (net == -1);
    }
    WickSymPropRule rule{.valid = true,
                         .use_a = true,
                         .use_b = (n_ports == 2),
                         .flip_a = false,
                         .flip_b = flip_b};
    out.sector = rule.EvalSector(g, sa.sector, sb.sector);
    return {out, rule};
  }
  return {none, invalid};
}

// Borrowed numerical storage with owned, small descriptor metadata. Packed
// groups contain raw colex representatives, never factorial-weighted values.
template <ModuleMemoryElement T, std::size_t rank>
class WickContractionInput {
 public:
  static WickContractionInput Dense(NDArray<const T> input,
                                    std::span<const IndexSpace> domains) {
    ArrayRequire(input.Rank() == domains.size(), ArrayErrorCode::kShape);
    WickContractionInput result;
    result.Initialize(input, domains);
    std::copy(input.shape().begin(), input.shape().end(),
              result.shape_.begin());
    return result;
  }
  // Explicit mathematical promise for an affine payload; no projection or
  // numerical scan. Storage layout and antisymmetry remain separate contracts.
  static WickContractionInput TrustedDense(
      NDArray<const T> input, std::span<const IndexSpace> domains,
      std::span<const std::size_t> groups) {
    auto result = Dense(input, domains);
    std::size_t begin = 0;
    for (std::size_t group = 0; group < groups.size(); ++group) {
      const auto width = groups[group];
      ArrayRequire(width > 0 && width <= domains.size() - begin,
                   ArrayErrorCode::kShape);
      for (std::size_t axis = 0; axis < width; ++axis) {
        ArrayRequire(domains[begin] == domains[begin + axis],
                     ArrayErrorCode::kShape);
      }
      result.groups_[group] = width;
      begin += width;
    }
    ArrayRequire(begin == domains.size(), ArrayErrorCode::kShape);
    result.group_count_ = groups.size();
    return result;
  }
  // Consecutive groups partition the logical axes. A group of length one is
  // uncompressed; longer groups are independently fully antisymmetric.
  static WickContractionInput Packed(NDArray<const T> payload,
                                     std::span<const IndexSpace> domains,
                                     std::span<const std::size_t> groups) {
    WickContractionInput result;
    result.Initialize(payload, domains);
    ArrayRequire(payload.Rank() == groups.size(), ArrayErrorCode::kShape);
    std::size_t axis = 0;
    for (std::size_t g = 0; g < groups.size(); ++g) {
      const auto width = groups[g];
      ArrayRequire(width > 0 && width <= domains.size() - axis,
                   ArrayErrorCode::kShape);
      for (std::size_t at = 0; at < width; ++at) {
        ArrayRequire(domains[axis] == domains[axis + at],
                     ArrayErrorCode::kShape);
        result.shape_[axis + at] = domains[axis].extent;
      }
      ArrayRequire(payload.shape()[g] ==
                       WickCombinationCount(domains[axis].extent, width),
                   ArrayErrorCode::kShape);
      result.groups_[g] = width;
      axis += width;
    }
    ArrayRequire(axis == domains.size(), ArrayErrorCode::kShape);
    (void)ArrayProduct(result.shape());
    result.group_count_ = groups.size();
    result.packed_ = groups.size() != domains.size();
    result.packing_kind_ = result.packed_
                               ? WickPackingKind::kAntisymmetricGroups
                               : WickPackingKind::kDense;
    return result;
  }
  // Exact joint-permutation symmetric pair packing for a rank-(2k) tensor
  // with axes [p_0..p_{k-1}, q_0..q_{k-1}] invariant under simultaneous S_k
  // permutations of pairs (p_m, q_m). Stores raw nondecreasing multiset
  // representatives 0 <= c_0 <= ... <= c_{k-1} < n_p * n_q in shifted colex
  // order. Setting transpose_pairs swaps (p_m, q_m) -> (q_m, p_m) zero-copy.
  static WickContractionInput JointPairs(NDArray<const T> payload,
                                         std::span<const IndexSpace> domains,
                                         std::size_t pair_count,
                                         bool transpose_pairs = false) {
    WickContractionInput result;
    ArrayRequire(pair_count > 0 && domains.size() == 2 * pair_count &&
                     payload.Rank() == 1,
                 ArrayErrorCode::kShape);
    result.Initialize(payload, domains);
    const auto dp = domains[0], dq = domains[pair_count];
    for (std::size_t m = 0; m < pair_count; ++m) {
      ArrayRequire(domains[m] == dp && domains[pair_count + m] == dq,
                   ArrayErrorCode::kShape);
      result.shape_[m] = dp.extent;
      result.shape_[pair_count + m] = dq.extent;
    }
    if (transpose_pairs) {
      ArrayRequire(dp == dq, ArrayErrorCode::kShape);
    }
    const auto n_pairs = ArrayMultiply(dp.extent, dq.extent);
    ArrayRequire(
        payload.shape()[0] == WickMultisetCombinationCount(n_pairs, pair_count),
        ArrayErrorCode::kShape);
    (void)ArrayProduct(result.shape());
    result.packed_ = true;
    result.packing_kind_ = WickPackingKind::kJointPairs;
    result.pair_left_ = pair_count;
    result.pair_right_ = 0;
    result.transpose_pairs_ = transpose_pairs;
    return result;
  }
  // Partial joint-permutation pair packing for a rank-(2k) tensor split into
  // left_pairs and right_pairs independently symmetric pair subsets. Payload is
  // 2D [H(n_p*n_q, left_pairs), H(n_p*n_q, right_pairs)].
  static WickContractionInput SplitPairs(NDArray<const T> payload,
                                         std::span<const IndexSpace> domains,
                                         std::size_t left_pairs,
                                         std::size_t right_pairs,
                                         bool transpose_pairs = false) {
    WickContractionInput result;
    const auto k = ArraySizeAdd(left_pairs, right_pairs);
    ArrayRequire(left_pairs > 0 && right_pairs > 0 && domains.size() == 2 * k &&
                     payload.Rank() == 2,
                 ArrayErrorCode::kShape);
    result.Initialize(payload, domains);
    const auto dp = domains[0], dq = domains[k];
    for (std::size_t m = 0; m < k; ++m) {
      ArrayRequire(domains[m] == dp && domains[k + m] == dq,
                   ArrayErrorCode::kShape);
      result.shape_[m] = dp.extent;
      result.shape_[k + m] = dq.extent;
    }
    if (transpose_pairs) {
      ArrayRequire(dp == dq, ArrayErrorCode::kShape);
    }
    const auto n_pairs = ArrayMultiply(dp.extent, dq.extent);
    ArrayRequire(payload.shape()[0] ==
                         WickMultisetCombinationCount(n_pairs, left_pairs) &&
                     payload.shape()[1] ==
                         WickMultisetCombinationCount(n_pairs, right_pairs),
                 ArrayErrorCode::kShape);
    (void)ArrayProduct(result.shape());
    result.packed_ = true;
    result.packing_kind_ = WickPackingKind::kSplitPairs;
    result.pair_left_ = left_pairs;
    result.pair_right_ = right_pairs;
    result.transpose_pairs_ = transpose_pairs;
    return result;
  }
  WickPackingKind PackingKind() const noexcept {
    return packing_kind_;
  }
  std::size_t PairLeftCount() const noexcept {
    return pair_left_;
  }
  std::size_t PairRightCount() const noexcept {
    return pair_right_;
  }
  bool IsTransposedPairs() const noexcept {
    return transpose_pairs_;
  }
  std::size_t Rank() const {
    return arity_;
  }
  bool IsPacked() const {
    return packed_;
  }
  bool HasAntisymmetricGroups() const noexcept {
    if (packing_kind_ == WickPackingKind::kJointPairs ||
        packing_kind_ == WickPackingKind::kSplitPairs) {
      return false;
    }
    for (std::size_t g = 0; g < group_count_; ++g) {
      if (groups_[g] > 1) {
        return true;
      }
    }
    return false;
  }
  auto shape() const {
    return std::span(shape_).first(arity_);
  }
  auto Domains() const {
    return std::span(domains_).first(arity_);
  }
  auto Groups() const {
    return std::span(groups_).first(group_count_);
  }
  auto Storage() const {
    return storage_;
  }
  NDArray<const T> Payload() const {
    return {storage_, std::span(payload_shape_).first(payload_rank_),
            std::span(strides_).first(payload_rank_), origin_, conjugated_};
  }
  NDArray<const T> DenseView() const {
    ArrayRequire(!packed_, ArrayErrorCode::kLayout);
    return Payload();
  }
  T Read(std::span<const std::size_t> coordinates) const {
    ArrayRequire(coordinates.size() == arity_, ArrayErrorCode::kShape);
    for (std::size_t axis = 0; axis < arity_; ++axis) {
      ArrayRequire(coordinates[axis] < shape_[axis], ArrayErrorCode::kBounds);
    }
    return ReadCoordinates(coordinates);
  }
  WickContractionInput WithSymmetry(const WickTensorSymmetry<rank>& sym) const {
    auto copy = *this;
    if (sym.IsActive()) {
      sym.Validate(copy.shape());
      copy.symmetry_ = sym;
    } else {
      copy.symmetry_ = {};
    }
    return copy;
  }
  bool HasSymmetry() const noexcept {
    return symmetry_.IsActive();
  }
  const WickTensorSymmetry<rank>& Symmetry() const noexcept {
    return symmetry_;
  }
  void SetSymmetrySector(std::uint8_t sector) {
    if (symmetry_.IsActive()) {
      ArrayRequire(sector < symmetry_.group.irrep_count,
                   ArrayErrorCode::kLayout);
      symmetry_.sector = sector;
    }
  }
  bool SameBinding(const WickContractionInput& other) const {
    return storage_.data() == other.storage_.data() &&
           storage_.size() == other.storage_.size() && shape_ == other.shape_ &&
           payload_shape_ == other.payload_shape_ && groups_ == other.groups_ &&
           strides_ == other.strides_ && domains_ == other.domains_ &&
           arity_ == other.arity_ && payload_rank_ == other.payload_rank_ &&
           origin_ == other.origin_ && packed_ == other.packed_ &&
           conjugated_ == other.conjugated_ &&
           packing_kind_ == other.packing_kind_ &&
           pair_left_ == other.pair_left_ && pair_right_ == other.pair_right_ &&
           transpose_pairs_ == other.transpose_pairs_ &&
           symmetry_.SameStructure(other.symmetry_) &&
           (!symmetry_.IsActive() ||
            symmetry_.sector == other.symmetry_.sector);
  }
  bool SameLayout(const WickContractionInput& other) const {
    return storage_.size() == other.storage_.size() && shape_ == other.shape_ &&
           payload_shape_ == other.payload_shape_ && groups_ == other.groups_ &&
           strides_ == other.strides_ && domains_ == other.domains_ &&
           arity_ == other.arity_ && payload_rank_ == other.payload_rank_ &&
           packed_ == other.packed_ && conjugated_ == other.conjugated_ &&
           packing_kind_ == other.packing_kind_ &&
           pair_left_ == other.pair_left_ && pair_right_ == other.pair_right_ &&
           transpose_pairs_ == other.transpose_pairs_ &&
           symmetry_.SameStructure(other.symmetry_);
  }
  void RebindStorage(const WickContractionInput& other) {
    ArrayRequire(SameLayout(other), ArrayErrorCode::kLayout);
    storage_ = other.storage_;
    origin_ = other.origin_;
    if (symmetry_.IsActive()) {
      ArrayRequire(other.symmetry_.sector < symmetry_.group.irrep_count,
                   ArrayErrorCode::kLayout);
      symmetry_.sector = other.symmetry_.sector;
    }
  }
  // Materialize the exact logical row-major dense tensor into caller-owned
  // `dst` (size == product(shape())). Bounded by the caller's explicit budget.
  void ExpandToDenseInto(std::span<T> dst, int threads = 1) const {
    const auto total = ArrayProduct(shape());
    ArrayRequire(dst.size() == total, ArrayErrorCode::kShape);
    if (total == 0) {
      return;
    }
    const auto* src_base = storage_.data() + origin_;
    const bool do_conj = conjugated_;
    const int use_threads = [&] {
#ifdef _OPENMP
      if (threads > 1 && omp_get_level() == 0) {
        return threads;
      }
#else
      (void)threads;
#endif
      return 1;
    }();
    if (packing_kind_ == WickPackingKind::kJointPairs && pair_left_ == 4 &&
        arity_ == 8) {
      const auto n = shape_[0];
      const auto n2 = n * n;
      const auto n3 = n2 * n;
      const auto n4 = n3 * n;
      const auto s0 = strides_[0];
      const bool tr = transpose_pairs_;
      auto do_row = [&](std::size_t row_idx) {
        const auto p0 = row_idx / n3;
        const auto rem0 = row_idx % n3;
        const auto p1 = rem0 / n2;
        const auto rem1 = rem0 % n2;
        const auto p2 = rem1 / n;
        const auto p3 = rem1 % n;
        auto* out = dst.data() + row_idx * n4;
        for (std::size_t q0 = 0; q0 < n; ++q0) {
          const auto c0_raw = tr ? (q0 * n + p0) : (p0 * n + q0);
          for (std::size_t q1 = 0; q1 < n; ++q1) {
            auto a0 = c0_raw;
            auto b0 = tr ? (q1 * n + p1) : (p1 * n + q1);
            if (a0 > b0) {
              std::swap(a0, b0);
            }
            auto* out01 = out + (q0 * n + q1) * n2;
            for (std::size_t q2 = 0; q2 < n; ++q2) {
              const auto c2_raw = tr ? (q2 * n + p2) : (p2 * n + q2);
              auto* out012 = out01 + q2 * n;
              for (std::size_t q3 = 0; q3 < n; ++q3) {
                auto a = a0, b = b0;
                auto c = c2_raw;
                auto d = tr ? (q3 * n + p3) : (p3 * n + q3);
                if (c > d) {
                  std::swap(c, d);
                }
                if (a > c) {
                  std::swap(a, c);
                }
                if (b > d) {
                  std::swap(b, d);
                }
                if (b > c) {
                  std::swap(b, c);
                }
                const auto code = a + WickFastBinomial(b + 1, 2) +
                                  WickFastBinomial(c + 2, 3) +
                                  WickFastBinomial(d + 3, 4);
                auto val = src_base[as<std::ptrdiff_t>(code) * s0];
                out012[q3] = do_conj ? ArrayConjugate(val) : val;
              }
            }
          }
        }
      };
      if (use_threads > 1 && n4 >= 64) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(use_threads)
#endif
        for (std::size_t r = 0; r < n4; ++r) {
          do_row(r);
        }
      } else {
        for (std::size_t r = 0; r < n4; ++r) {
          do_row(r);
        }
      }
      return;
    }
    if (packing_kind_ == WickPackingKind::kSplitPairs && pair_left_ == 2 &&
        pair_right_ == 2 && arity_ == 8) {
      const auto n = shape_[0];
      const auto n2 = n * n;
      const auto n3 = n2 * n;
      const auto n4 = n3 * n;
      const auto s0 = strides_[0];
      const auto s1 = strides_[1];
      const bool tr = transpose_pairs_;
      auto do_row = [&](std::size_t row_idx) {
        const auto p0 = row_idx / n3;
        const auto rem0 = row_idx % n3;
        const auto p1 = rem0 / n2;
        const auto rem1 = rem0 % n2;
        const auto p2 = rem1 / n;
        const auto p3 = rem1 % n;
        auto* out = dst.data() + row_idx * n4;
        for (std::size_t q0 = 0; q0 < n; ++q0) {
          const auto c0_raw = tr ? (q0 * n + p0) : (p0 * n + q0);
          for (std::size_t q1 = 0; q1 < n; ++q1) {
            auto a = c0_raw;
            auto b = tr ? (q1 * n + p1) : (p1 * n + q1);
            if (a > b) {
              std::swap(a, b);
            }
            const auto cl = a + WickFastBinomial(b + 1, 2);
            const auto* src_row = src_base + as<std::ptrdiff_t>(cl) * s0;
            auto* out01 = out + (q0 * n + q1) * n2;
            for (std::size_t q2 = 0; q2 < n; ++q2) {
              const auto c2_raw = tr ? (q2 * n + p2) : (p2 * n + q2);
              auto* out012 = out01 + q2 * n;
              for (std::size_t q3 = 0; q3 < n; ++q3) {
                auto c = c2_raw;
                auto d = tr ? (q3 * n + p3) : (p3 * n + q3);
                if (c > d) {
                  std::swap(c, d);
                }
                const auto cr = c + WickFastBinomial(d + 1, 2);
                auto val = src_row[as<std::ptrdiff_t>(cr) * s1];
                out012[q3] = do_conj ? ArrayConjugate(val) : val;
              }
            }
          }
        }
      };
      if (use_threads > 1 && n4 >= 64) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(use_threads)
#endif
        for (std::size_t r = 0; r < n4; ++r) {
          do_row(r);
        }
      } else {
        for (std::size_t r = 0; r < n4; ++r) {
          do_row(r);
        }
      }
      return;
    }
    // Generic fallback for any layout/arity.
    auto do_elem = [&](std::size_t flat) {
      std::array<std::size_t, rank> coords{};
      auto rem = flat;
      for (std::size_t ax = arity_; ax-- > 0;) {
        coords[ax] = rem % shape_[ax];
        rem /= shape_[ax];
      }
      dst[flat] = ReadCoordinates(std::span(coords).first(arity_));
    };
    if (use_threads > 1 && total >= 4096) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(use_threads)
#endif
      for (std::size_t flat = 0; flat < total; ++flat) {
        do_elem(flat);
      }
    } else {
      for (std::size_t flat = 0; flat < total; ++flat) {
        do_elem(flat);
      }
    }
  }

 private:
  template <ModuleMemoryElement U, std::size_t r>
  friend class WickContractionPanels;
  template <ModuleMemoryElement U, std::size_t r>
  friend class WickCanonicalUnaryKernel;
  template <ModuleMemoryElement U, class Data>
  friend class WickContractionWorkspace;
  static std::size_t MultisetColexAddress(std::span<std::size_t> values) {
    if (values.size() == 4) {
      auto a = values[0], b = values[1], c = values[2], d = values[3];
      if (a > b) {
        std::swap(a, b);
      }
      if (c > d) {
        std::swap(c, d);
      }
      if (a > c) {
        std::swap(a, c);
      }
      if (b > d) {
        std::swap(b, d);
      }
      if (b > c) {
        std::swap(b, c);
      }
      return a + WickFastBinomial(b + 1, 2) + WickFastBinomial(c + 2, 3) +
             WickFastBinomial(d + 3, 4);
    }
    if (values.size() == 2) {
      auto a = values[0], b = values[1];
      if (a > b) {
        std::swap(a, b);
      }
      return a + WickFastBinomial(b + 1, 2);
    }
    for (std::size_t i = 1; i < values.size(); ++i) {
      const auto v = values[i];
      auto j = i;
      while (j > 0 && values[j - 1] > v) {
        values[j] = values[j - 1];
        --j;
      }
      values[j] = v;
    }
    std::size_t code = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
      code += WickFastBinomial(values[i] + i, i + 1);
    }
    return code;
  }
  T ReadCoordinates(std::span<const std::size_t> coordinates) const {
    std::ptrdiff_t offset = 0;
    if (!packed_) {
      for (std::size_t axis = 0; axis < arity_; ++axis) {
        offset += as<std::ptrdiff_t>(coordinates[axis]) * strides_[axis];
      }
      return ReadPayload(offset);
    }
    if (packing_kind_ == WickPackingKind::kJointPairs) {
      const auto k = pair_left_;
      const auto n_q = shape_[k];
      std::array<std::size_t, rank> pairs{};
      if (!transpose_pairs_) {
        for (std::size_t m = 0; m < k; ++m) {
          pairs[m] = coordinates[m] * n_q + coordinates[k + m];
        }
      } else {
        for (std::size_t m = 0; m < k; ++m) {
          pairs[m] = coordinates[k + m] * n_q + coordinates[m];
        }
      }
      const auto code = MultisetColexAddress(std::span(pairs).first(k));
      return ReadPayload(as<std::ptrdiff_t>(code) * strides_[0]);
    }
    if (packing_kind_ == WickPackingKind::kSplitPairs) {
      const auto kl = pair_left_;
      const auto kr = pair_right_;
      const auto k = kl + kr;
      const auto n_q = shape_[k];
      std::array<std::size_t, rank> left{}, right{};
      if (!transpose_pairs_) {
        for (std::size_t m = 0; m < kl; ++m) {
          left[m] = coordinates[m] * n_q + coordinates[k + m];
        }
        for (std::size_t m = 0; m < kr; ++m) {
          right[m] = coordinates[kl + m] * n_q + coordinates[k + kl + m];
        }
      } else {
        for (std::size_t m = 0; m < kl; ++m) {
          left[m] = coordinates[k + m] * n_q + coordinates[m];
        }
        for (std::size_t m = 0; m < kr; ++m) {
          right[m] = coordinates[k + kl + m] * n_q + coordinates[kl + m];
        }
      }
      const auto cl = MultisetColexAddress(std::span(left).first(kl));
      const auto cr = MultisetColexAddress(std::span(right).first(kr));
      return ReadPayload(as<std::ptrdiff_t>(cl) * strides_[0] +
                         as<std::ptrdiff_t>(cr) * strides_[1]);
    }
    int sign = 1;
    std::size_t begin = 0;
    for (std::size_t group = 0; group < payload_rank_; ++group) {
      const auto width = groups_[group];
      std::size_t code = coordinates[begin];
      if (width > 1) {
        if (maps_[group]) {
          std::size_t tuple = 0;
          for (std::size_t axis = 0; axis < width; ++axis) {
            tuple = tuple * shape_[begin] + coordinates[begin + axis];
          }
          const auto entry = maps_[group][tuple];
          if (entry == 0) {
            return T{};
          }
          if (entry < 0) {
            sign = -sign;
          }
          code = ArrayMagnitude(entry) - 1;
        } else {
          std::array<std::size_t, rank> sorted{};
          std::ranges::copy(coordinates.subspan(begin, width), sorted.begin());
          const auto [index, parity] =
              GroupAddress(std::span(sorted).first(width));
          if (!parity) {
            return T{};
          }
          sign *= parity;
          code = index;
        }
      }
      offset += as<std::ptrdiff_t>(code) * strides_[group];
      begin += width;
    }
    const auto value = ReadPayload(offset);
    return sign < 0 ? -value : value;
  }
  static std::pair<std::size_t, int> GroupAddress(
      std::span<std::size_t> indices) {
    int sign = 1;
    for (std::size_t axis = 1; axis < indices.size(); ++axis) {
      for (auto at = axis; at && indices[at] < indices[at - 1]; --at) {
        std::swap(indices[at], indices[at - 1]);
        sign = -sign;
      }
    }
    std::size_t code = 0;
    for (std::size_t axis = 0; axis < indices.size(); ++axis) {
      if (axis && indices[axis] == indices[axis - 1]) {
        return {0, 0};
      }
      code = ArraySizeAdd(code, WickCombinationCount(indices[axis], axis + 1));
    }
    return {code, sign};
  }
  struct GroupMap {
    GroupMap(std::size_t n, std::size_t k, std::pmr::memory_resource* resource)
        : extent(n), width(k), addresses(resource) {}
    GroupMap(const GroupMap&) = delete;
    GroupMap& operator=(const GroupMap&) = delete;
    ~GroupMap() = default;
    GroupMap(GroupMap&&) noexcept = default;
    std::size_t extent, width;
    std::pmr::vector<std::int32_t> addresses;
  };
  // Tables encode only integer coordinates/signs, not numeric values or
  // permission to exchange different scientific spaces. Total bytes are capped.
  void PrepareMaps(std::pmr::vector<GroupMap>& cache,
                   std::pmr::memory_resource* resource, std::size_t& left) {
    if (!packed_ || packing_kind_ != WickPackingKind::kAntisymmetricGroups) {
      return;
    }
    std::size_t begin = 0;
    for (std::size_t group = 0; group < payload_rank_; ++group) {
      const auto width = groups_[group], extent = shape_[begin];
      begin += width;
      if (width == 1 || extent == 0) {
        continue;
      }
      if (WickCombinationCount(extent, width) >= (1UZ << 30)) {
        continue;
      }
      const auto existing =
          std::find_if(cache.begin(), cache.end(), [&](const auto& map) {
            return map.width == width && map.extent == extent;
          });
      if (existing != cache.end()) {
        maps_[group] = existing->addresses.data();
        continue;
      }
      std::size_t count = 1;
      for (std::size_t axis = 0; axis < width; ++axis) {
        if (count > left / sizeof(std::int32_t) / extent) {
          count = 0;
          break;
        }
        count *= extent;
      }
      if (!count) {
        continue;
      }
      const auto prior = cache.size();
      try {
        cache.emplace_back(extent, width, resource);
        auto& table = cache.back().addresses;
        table.resize(count);
        for (std::size_t tuple = 0; tuple < count; ++tuple) {
          auto remaining = tuple;
          std::array<std::size_t, rank> coordinates{};
          for (auto axis = width; axis-- > 0;) {
            coordinates[axis] = remaining % extent;
            remaining /= extent;
          }
          const auto [code, sign] =
              GroupAddress(std::span(coordinates).first(width));
          table[tuple] = sign ? (sign < 0 ? -as<std::int32_t>(code + 1)
                                          : as<std::int32_t>(code + 1))
                              : 0;
        }
        maps_[group] = table.data();
        left -= count * sizeof(std::int32_t);
      } catch (const std::bad_alloc&) {
        if (cache.size() > prior) {
          cache.pop_back();
        }
        left = 0;
      }
    }
  }
  T ReadPayload(std::ptrdiff_t offset) const {
    const auto value = (storage_.data() + origin_)[offset];
    return conjugated_ ? ArrayConjugate(value) : value;
  }
  void Initialize(NDArray<const T> input, std::span<const IndexSpace> domains) {
    ArrayRequire(domains.size() <= rank && input.Rank() <= rank,
                 ArrayErrorCode::kShape);
    arity_ = domains.size();
    payload_rank_ = input.Rank();
    storage_ = input.Storage();
    origin_ = input.Origin();
    conjugated_ = input.IsConjugated();
    std::copy(input.shape().begin(), input.shape().end(),
              payload_shape_.begin());
    std::copy(input.strides().begin(), input.strides().end(), strides_.begin());
    std::copy(domains.begin(), domains.end(), domains_.begin());
    for (const auto& domain : domains) {
      ArrayRequire(domain.identity != 0 && domain.step != 0,
                   ArrayErrorCode::kLayout);
      ArrayRequire(
          domain.extent <= kMaxAllocation && domain.first <= kMaxAllocation,
          ArrayErrorCode::kOverflow);
      if (domain.extent > 1) {
        ArrayRequire(ArrayAdd(as<std::ptrdiff_t>(domain.first),
                              ArrayStrideProduct(
                                  domain.step,
                                  as<std::ptrdiff_t>(domain.extent - 1))) >= 0,
                     ArrayErrorCode::kBounds);
      }
    }
    if (input.Rank() == arity_) {
      for (std::size_t axis = 0; axis < arity_; ++axis) {
        ArrayRequire(input.shape()[axis] == domains[axis].extent,
                     ArrayErrorCode::kShape);
      }
    }
  }
  std::array<const std::int32_t*, rank> maps_{};
  std::span<const T> storage_;
  std::array<std::size_t, rank> shape_{}, payload_shape_{}, groups_{};
  std::array<std::ptrdiff_t, rank> strides_{};
  std::array<IndexSpace, rank> domains_{};
  std::size_t arity_ = 0, payload_rank_ = 0, group_count_ = 0;
  std::size_t origin_ = 0;
  std::size_t pair_left_ = 0, pair_right_ = 0;
  WickPackingKind packing_kind_ = WickPackingKind::kDense;
  WickTensorSymmetry<rank> symmetry_{};
  bool packed_ = false, conjugated_ = false, transpose_pairs_ = false;
};

// Bounded panel lowering for a compiled unary/binary Wick step. Only packing
// reads non-affine storage; the multiply uses the ordinary BLAS backend.
template <ModuleMemoryElement T, std::size_t rank>
class WickContractionPanels {
 public:
  using Input = WickContractionInput<T, rank>;
  template <class Step>
  WickContractionPanels(const Step& step, const Input& a, const Input& b,
                        std::size_t inputs, std::size_t limit,
                        EinsumExecutionPolicy execution,
                        std::pmr::memory_resource* resource = nullptr)
      : execution_(execution) {
    InitializeDomains(step, a, b, inputs);
    for (std::size_t id = 0; id < labels_count_; ++id) {
      const auto group = free_[id] ? (present_[id] == 3 ? 0 : present_[id])
                                   : (present_[id] == 3 ? 3 : present_[id] + 3);
      groups_[group][counts_[group]++] = id;
    }
    for (std::size_t group = 0; group < sizes_.size(); ++group) {
      sizes_[group] = 1;
      for (std::size_t axis = 0; axis < counts_[group]; ++axis) {
        sizes_[group] =
            ArrayMultiply(sizes_[group], domains_[groups_[group][axis]].extent);
      }
    }
    full_sizes_ = sizes_;
    PrepareReduction();
    for (std::size_t g = 0; g < groups_.size(); ++g) {
      for (std::size_t p = 0; p < counts_[g]; ++p) {
        const auto id = groups_[g][p];
        label_group_[id] = as<std::uint8_t>(g);
        label_pos_[id] = as<std::uint8_t>(p);
      }
    }
    // Adaptive panel extents: larger M/K panels amortize PackPanel(B), GEMM
    // dispatch, and OpenMP barriers when N is skinny, while shrinking cleanly
    // to the caller's explicit workspace cap.
    const std::size_t m_cap =
        (sizes_[2] <= 32 || (inputs_ == 1 && sizes_[2] == 1 && sizes_[3] == 1))
            ? kMaxPanelTile
            : kDefaultPanelTile;
    const std::size_t k_cap =
        (sizes_[2] <= 32) ? kMaxPanelTile : kDefaultPanelTile;
    tile_ = {std::min(sizes_[1], m_cap), std::min(sizes_[2], kDefaultPanelTile),
             std::min(sizes_[3], k_cap)};
    if (sizes_[0] && sizes_[1] && sizes_[2] && sizes_[3] && sizes_[4] &&
        sizes_[5]) {
      while (PanelElements() > limit / sizeof(T)) {
        auto largest = std::max_element(tile_.begin(), tile_.end());
        ArrayRequire(*largest > 1, ArrayErrorCode::kWorkspace);
        *largest = (*largest + 1) / 2;
      }
      scratch_ = PanelElements();
    }
    ArrayRequire(execution_.max_threads > 0 &&
                     execution_.threading <= EinsumThreading::kGemm,
                 ArrayErrorCode::kThread);
    ArrayRequire(BlasCapabilitiesCompatible(execution_.blas),
                 ArrayErrorCode::kBackend);
    const auto backend = BlasCapabilitiesFor<T>(execution_.blas);
    threads_ = backend.local_thread_override &&
                       execution_.threading != EinsumThreading::kSerial &&
                       execution_.threading != EinsumThreading::kBatch
                   ? execution_.max_threads
                   : std::max(backend.fixed_threads, 1);
    ThreadingPlan{1, threads_}.Validate(backend, execution_.max_threads);
    if (resource != nullptr) {
      PrepareSymmetryBuckets(a, b, resource);
    }
  }
  template <class Step>
  static bool HasSharedContractedReduction(const Step& step, const Input& a,
                                           const Input& b) {
    if (!a.HasAntisymmetricGroups() || !b.HasAntisymmetricGroups()) {
      return false;
    }
    WickContractionPanels probe;
    probe.InitializeDomains(step, a, b, 2);
    for (std::size_t id = 0; id < probe.labels_count_; ++id) {
      const auto group =
          probe.free_[id]
              ? (probe.present_[id] == 3 ? 0 : probe.present_[id])
              : (probe.present_[id] == 3 ? 3 : probe.present_[id] + 3);
      probe.groups_[group][probe.counts_[group]++] = id;
    }
    for (std::size_t group = 0; group < probe.sizes_.size(); ++group) {
      probe.sizes_[group] = 1;
      for (std::size_t axis = 0; axis < probe.counts_[group]; ++axis) {
        probe.sizes_[group] =
            ArrayMultiply(probe.sizes_[group],
                          probe.domains_[probe.groups_[group][axis]].extent);
      }
    }
    probe.PrepareReduction();
    return probe.multiplicity_ > 1;
  }
  template <class Step>
  static bool IsBeneficialForSymmetry(const Step& step, const Input& a,
                                      const Input& b, std::size_t inputs) {
    if (inputs != 2 || !a.HasSymmetry() || !b.HasSymmetry()) {
      return false;
    }
    WickContractionPanels probe;
    probe.InitializeDomains(step, a, b, 2);
    for (std::size_t id = 0; id < probe.labels_count_; ++id) {
      const auto group =
          probe.free_[id]
              ? (probe.present_[id] == 3 ? 0 : probe.present_[id])
              : (probe.present_[id] == 3 ? 3 : probe.present_[id] + 3);
      probe.groups_[group][probe.counts_[group]++] = id;
    }
    if (probe.counts_[4] != 0 || probe.counts_[5] != 0) {
      return false;
    }
    std::array<std::size_t, 4> sz{1, 1, 1, 1};
    for (std::size_t g = 0; g < 4; ++g) {
      for (std::size_t ax = 0; ax < probe.counts_[g]; ++ax) {
        sz[g] =
            ArrayMultiply(sz[g], probe.domains_[probe.groups_[g][ax]].extent);
      }
    }
    if (sz[3] <= 1 || sz[0] == 0 || sz[1] == 0 || sz[2] == 0) {
      return false;
    }
    return sz[0] * sz[1] * sz[2] * sz[3] >= 65536UZ;
  }
  template <class Step>
  static auto DomainsFor(const Step& step, const Input& a, const Input& b,
                         std::size_t inputs) {
    WickContractionPanels result;
    result.InitializeDomains(step, a, b, inputs);
    return result.output_domains_;
  }
  auto OutputDomains() const {
    return std::span(output_domains_).first(output_rank_);
  }
  std::size_t WorkspaceElements() const {
    return scratch_;
  }
  bool IsPackedOutput() const noexcept {
    return packed_output_;
  }
  bool IsCanonicalOutput() const noexcept {
    return canonical_out_.IsCanonical();
  }
  // Check whether this single-writer panel's proven antisymmetric free groups
  // partition `output_axes_` into consecutive slices so its output can be
  // stored directly in colex packed layout with zero Scatter.
  bool TryEnablePackedOutput(std::array<std::size_t, rank>& out_groups,
                             std::size_t& out_group_count,
                             std::array<std::size_t, rank>& out_payload_shape) {
    if (!has_free_groups_ || canonical_out_.IsCanonical()) {
      return false;
    }
    // Map each label ID to its (group, component_index, position_in_component).
    std::array<std::size_t, 2 * rank> id_comp{}, id_in_comp{}, id_comp_w{};
    for (std::size_t g = 1; g <= 2; ++g) {
      std::size_t pos = 0;
      for (std::size_t c = 0; c < components_[g]; ++c) {
        const auto w = widths_[g][c];
        for (std::size_t k = 0; k < w; ++k) {
          const auto id = groups_[g][pos + k];
          id_comp[id] = c;
          id_in_comp[id] = k;
          id_comp_w[id] = w;
        }
        pos += w;
      }
    }
    std::array<std::size_t, rank> g_widths{}, g_shape{};
    std::array<std::uint8_t, rank> g_grp{};
    std::array<std::size_t, rank> g_cidx{}, g_batch_id{};
    std::size_t g_cnt = 0;
    int sign = 1;
    bool any_multi = false;
    for (std::size_t ax = 0; ax < output_rank_;) {
      const auto id = output_axes_[ax];
      const auto lg = label_group_[id];
      if (lg == 0) {
        g_widths[g_cnt] = 1;
        g_shape[g_cnt] = domains_[id].extent;
        g_grp[g_cnt] = 0;
        g_batch_id[g_cnt] = id;
        ++g_cnt;
        ++ax;
        continue;
      }
      const auto w = id_comp_w[id];
      const auto cidx = id_comp[id];
      if (w == 1) {
        g_widths[g_cnt] = 1;
        g_shape[g_cnt] = domains_[id].extent;
        g_grp[g_cnt] = lg;
        g_cidx[g_cnt] = cidx;
        ++g_cnt;
        ++ax;
        continue;
      }
      if (ax + w > output_rank_) {
        return false;
      }
      std::array<std::size_t, rank> order{};
      for (std::size_t k = 0; k < w; ++k) {
        const auto kid = output_axes_[ax + k];
        if (label_group_[kid] != lg || id_comp[kid] != cidx) {
          return false;
        }
        order[k] = id_in_comp[kid];
      }
      // Compute parity of permutation mapping component order -> output order.
      for (std::size_t a = 0; a < w; ++a) {
        for (std::size_t b = a + 1; b < w; ++b) {
          if (order[a] > order[b]) {
            sign = -sign;
          }
        }
      }
      g_widths[g_cnt] = w;
      g_shape[g_cnt] = component_sizes_[lg][cidx];
      g_grp[g_cnt] = lg;
      g_cidx[g_cnt] = cidx;
      ++g_cnt;
      any_multi = true;
      ax += w;
    }
    if (!any_multi) {
      return false;
    }
    packed_output_ = true;
    packed_out_group_count_ = g_cnt;
    packed_out_shape_ = g_shape;
    packed_out_grp_ = g_grp;
    packed_out_cidx_ = g_cidx;
    packed_out_batch_id_ = g_batch_id;
    packed_out_sign_ = sign;
    out_groups = g_widths;
    out_group_count = g_cnt;
    out_payload_shape = g_shape;
    return true;
  }
  void SetCanonicalOutput(const WickCanonicalOutputSpec<rank>& spec) {
    ArrayRequire(!packed_output_, ArrayErrorCode::kLayout);
    if (!spec.IsCanonical()) {
      return;
    }
    std::array<std::size_t, rank> sh{};
    for (std::size_t ax = 0; ax < output_rank_; ++ax) {
      sh[ax] = output_domains_[ax].extent;
    }
    canonical_out_ = spec;
    canonical_out_size_ = spec.ElementCount(std::span(sh).first(output_rank_));
    std::size_t ax = 0;
    for (std::size_t g = 0; g < spec.group_count; ++g) {
      const auto w = spec.groups[g];
      const auto ext = sh[ax];
      canonical_group_ext_[g] = ext;
      canonical_group_size_[g] = (w == 1) ? ext : WickCombinationCount(ext, w);
      ax += w;
    }
    std::size_t st = 1;
    for (std::size_t g = spec.group_count; g-- > 0;) {
      canonical_group_stride_[g] = st;
      st = ArrayMultiply(st, canonical_group_size_[g]);
    }
  }
  void Rebind(const Input& a, const Input& b) {
    bindings_[0].RebindStorage(a);
    if (inputs_ == 2) {
      bindings_[1].RebindStorage(b);
    }
  }
  void Validate(const Input& a, const Input& b, NDArray<T> output,
                std::span<T> scratch) const {
    ArrayRequire(a.SameBinding(bindings_[0]) &&
                     (inputs_ == 1 || b.SameBinding(bindings_[1])),
                 ArrayErrorCode::kLayout);
    ArrayRequire(scratch.size() >= scratch_, ArrayErrorCode::kWorkspace);
    if (packed_output_) {
      ArrayRequire(output.Rank() == packed_out_group_count_,
                   ArrayErrorCode::kShape);
      for (std::size_t g = 0; g < packed_out_group_count_; ++g) {
        ArrayRequire(output.shape()[g] == packed_out_shape_[g],
                     ArrayErrorCode::kShape);
      }
    } else if (canonical_out_.IsCanonical()) {
      ArrayRequire(output.Rank() == 1 &&
                       output.shape()[0] == canonical_out_size_ &&
                       output.IsContiguous(),
                   ArrayErrorCode::kShape);
    } else {
      ArrayRequire(output.Rank() == output_rank_, ArrayErrorCode::kWorkspace);
      for (std::size_t axis = 0; axis < output_rank_; ++axis) {
        ArrayRequire(output.shape()[axis] == output_domains_[axis].extent,
                     ArrayErrorCode::kShape);
      }
    }
    const auto pa = a.Payload();
    if (inputs_ == 2) {
      const auto pb = b.Payload();
      ArrayCheckOutput(output, pa, pb);
      ArrayCheckScratch(scratch, pa, pb, output);
    } else {
      ArrayCheckOutput(output, pa);
      ArrayCheckScratch(scratch, pa, output);
    }
    const std::array regions{
        std::as_bytes(std::span(this, 1)), std::as_bytes(std::span(&a, 1)),
        std::as_bytes(std::span(&b, 1)), std::as_bytes(output.shape()),
        std::as_bytes(output.strides())};
    for (const auto region : regions) {
      ArrayRequire(!ArrayRangesOverlap(scratch.data(), scratch.size_bytes(),
                                       region.data(), region.size()) &&
                       !ArrayRangesOverlap(output.Storage().data(),
                                           output.Storage().size_bytes(),
                                           region.data(), region.size()),
                   ArrayErrorCode::kAliasing);
    }
    const auto backend = BlasCapabilitiesFor<T>(execution_.blas);
    (void)ThreadingPlan{1, threads_}.ForCurrentTeam(backend,
                                                    execution_.max_threads);
#if defined(AUTOQC_USE_OPENBLAS)
    ArrayRequire(backend.backend != BlasBackend::kOpenBlas ||
                     openblas_get_num_threads() == backend.fixed_threads,
                 ArrayErrorCode::kBackend);
#endif
  }
  void Execute(const Input& a, const Input& b, NDArray<T> output,
               std::span<T> scratch, T alpha, T beta,
               WickStepProfile* prof = nullptr) const {
    const Timer<> total_timer;
    Validate(a, b, output, scratch);
    if (prof) {
      prof->inputs = inputs_;
      prof->output_rank = output_rank_;
      prof->used_panels = true;
      prof->has_free_groups = has_free_groups_;
      prof->multiplicity = multiplicity_;
      prof->batch_size = sizes_[0];
      prof->m_full = full_sizes_[1];
      prof->n_full = full_sizes_[2];
      prof->k_full = full_sizes_[3];
      prof->m_eff = sizes_[1];
      prof->n_eff = sizes_[2];
      prof->k_eff = sizes_[3];
      prof->tile_m = tile_[0];
      prof->tile_n = tile_[1];
      prof->tile_k = tile_[2];
    }
    if (output.Size() == 0) {
      if (prof) {
        prof->total_seconds += total_timer.Elapsed().wall;
      }
      return;
    }
    if (alpha == T{} || scratch_ == 0) {
      CopyInto(output, output, T{}, beta);
      if (prof) {
        prof->total_seconds += total_timer.Elapsed().wall;
      }
      return;
    }
    int pack_threads = 1;
#ifdef _OPENMP
    // Packing and GEMM run in separate phases. Packing workers do not call
    // BLAS.
    if (execution_.threading != EinsumThreading::kSerial &&
        omp_get_level() == 0) {
      pack_threads = execution_.max_threads;
    }
#endif
    const bool sym_blocked = sym_state_.has_value();
    if (beta != T{1} && ((has_free_groups_ && !packed_output_) ||
                         canonical_out_.IsCanonical() || sym_blocked)) {
      const Timer<> t_zero;
      if (output.IsContiguous() && pack_threads > 1 && output.Size() >= 65536) {
        auto* out_ptr = output.data();
        const auto n_out = output.Size();
        const auto scale = [&]<bool zero> {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
          for (std::size_t idx = 0; idx < n_out; ++idx) {
            if constexpr (zero) {
              out_ptr[idx] = T{};
            } else {
              out_ptr[idx] *= beta;
            }
          }
        };
        if (beta == T{}) {
          scale.template operator()<true>();
        } else {
          scale.template operator()<false>();
        }
      } else {
        CopyInto(output, output, T{}, beta);
      }
      if (prof) {
        prof->scatter_seconds += t_zero.Elapsed().wall;
      }
    }
    const T write_beta = sym_blocked ? (beta == T{} ? T{} : T{1}) : beta;
    alpha *= T(multiplicity_);
    if (packed_output_ && packed_out_sign_ < 0) {
      alpha = -alpha;
    }
    const auto backend = BlasCapabilitiesFor<T>(execution_.blas);
    const auto threading = ThreadingPlan{1, threads_}.ForCurrentTeam(
        backend, execution_.max_threads);
    BlasThreadScope scope(backend.local_thread_override ? threading.blas_threads
                                                        : 0);
    auto* pa = scratch.data();
    auto* pb = pa + tile_[0] * tile_[2];
    auto* pc = pb + tile_[2] * tile_[1];
    std::array<std::size_t, 2 * rank> coordinate{};
    std::array<std::ptrdiff_t, 2 * rank> label_strides{};
    if (!packed_output_ && !canonical_out_.IsCanonical()) {
      for (std::size_t axis = 0; axis < output_rank_; ++axis) {
        label_strides[output_axes_[axis]] = output.strides()[axis];
      }
    }
    TileCoords m_vals{}, n_vals{}, k_vals{};
    auto advance_colex = [](std::size_t* c, std::size_t w,
                            std::size_t ext) -> bool {
      if (w == 1) {
        if (c[0] + 1 < ext) {
          ++c[0];
          return true;
        }
        c[0] = 0;
        return false;
      }
      for (std::size_t k = 0; k < w; ++k) {
        const std::size_t lim = (k + 1 == w) ? ext : c[k + 1];
        if (c[k] + 1 < lim) {
          ++c[k];
          for (std::size_t l = 0; l < k; ++l) {
            c[l] = l;
          }
          return true;
        }
      }
      for (std::size_t l = 0; l < w; ++l) {
        c[l] = l;
      }
      return false;
    };
    auto decode_tile = [&](std::size_t start, std::size_t count,
                           std::size_t group, TileCoords& out_vals) {
      const auto n_ax = counts_[group];
      if (n_ax == 0 || count == 0) {
        return;
      }
      std::array<std::size_t, 2 * rank> tmp{};
      Decode(start, group, tmp);
      for (std::size_t p = 0; p < n_ax; ++p) {
        out_vals[0][p] = tmp[groups_[group][p]];
      }
      const auto n_comp = components_[group];
      std::array<std::size_t, 2 * rank> comp_begin{};
      std::array<std::size_t, 2 * rank> comp_ext{};
      {
        std::size_t pos = 0;
        for (std::size_t c = 0; c < n_comp; ++c) {
          comp_begin[c] = pos;
          comp_ext[c] = domains_[groups_[group][pos]].extent;
          pos += widths_[group][c];
        }
      }
      for (std::size_t i = 1; i < count; ++i) {
        for (std::size_t p = 0; p < n_ax; ++p) {
          out_vals[i][p] = out_vals[i - 1][p];
        }
        for (auto c = n_comp; c-- > 0;) {
          if (advance_colex(out_vals[i].data() + comp_begin[c],
                            widths_[group][c], comp_ext[c])) {
            break;
          }
        }
      }
    };
    // Precompute permutation counts for fast pre-factored Scatter.
    constexpr std::size_t kMaxFastPerms = 48;
    auto group_perm_count = [&](std::size_t g) -> std::size_t {
      std::size_t prod = 1;
      for (std::size_t c = 0; c < components_[g]; ++c) {
        const auto w = widths_[g][c];
        for (std::size_t f = 2; f <= w; ++f) {
          if (prod > kMaxFastPerms / f) {
            return kMaxFastPerms + 1;
          }
          prod *= f;
        }
      }
      return prod;
    };
    const std::size_t m_perms = has_free_groups_ ? group_perm_count(1) : 1;
    const std::size_t n_perms = has_free_groups_ ? group_perm_count(2) : 1;
    const bool fast_scatter = has_free_groups_ && m_perms <= kMaxFastPerms &&
                              n_perms <= kMaxFastPerms;

    auto decode_bucket_tile = [&](std::span<const std::uint32_t> bucket,
                                  std::size_t start, std::size_t count,
                                  std::size_t group, TileCoords& out_vals) {
      const auto n_ax = counts_[group];
      if (n_ax == 0 || count == 0) {
        return;
      }
      std::array<std::size_t, 2 * rank> tmp{};
      for (std::size_t i = 0; i < count; ++i) {
        Decode(bucket[start + i], group, tmp);
        for (std::size_t p = 0; p < n_ax; ++p) {
          out_vals[i][p] = tmp[groups_[group][p]];
        }
      }
    };
    auto compute_row_off =
        [&](std::size_t rows, std::ptrdiff_t out_batch_off, auto&& idx_of,
            std::array<std::ptrdiff_t, kMaxPanelTile>& out_row_off) {
          if (packed_output_) {
            for (std::size_t i = 0; i < rows; ++i) {
              std::array<std::size_t, 2 * rank> ccodes{};
              std::size_t idx = idx_of(i);
              for (auto c = components_[1]; c-- > 0;) {
                ccodes[c] = idx % component_sizes_[1][c];
                idx /= component_sizes_[1][c];
              }
              std::ptrdiff_t off = out_batch_off;
              for (std::size_t g = 0; g < packed_out_group_count_; ++g) {
                if (packed_out_grp_[g] == 1) {
                  off += as<std::ptrdiff_t>(ccodes[packed_out_cidx_[g]]) *
                         output.strides()[g];
                }
              }
              out_row_off[i] = off;
            }
          } else if (!has_free_groups_ && !canonical_out_.IsCanonical()) {
            for (std::size_t i = 0; i < rows; ++i) {
              std::ptrdiff_t off = out_batch_off;
              for (std::size_t axis = 0; axis < output_rank_; ++axis) {
                const auto id = output_axes_[axis];
                if (label_group_[id] == 1) {
                  off += as<std::ptrdiff_t>(m_vals[i][label_pos_[id]]) *
                         output.strides()[axis];
                }
              }
              out_row_off[i] = off;
            }
          }
        };
    auto compute_col_off =
        [&](std::size_t cols, auto&& idx_of,
            std::array<std::ptrdiff_t, kMaxPanelTile>& out_col_off) {
          if (packed_output_) {
            for (std::size_t j = 0; j < cols; ++j) {
              std::array<std::size_t, 2 * rank> ccodes{};
              std::size_t idx = idx_of(j);
              for (auto c = components_[2]; c-- > 0;) {
                ccodes[c] = idx % component_sizes_[2][c];
                idx /= component_sizes_[2][c];
              }
              std::ptrdiff_t off = 0;
              for (std::size_t g = 0; g < packed_out_group_count_; ++g) {
                if (packed_out_grp_[g] == 2) {
                  off += as<std::ptrdiff_t>(ccodes[packed_out_cidx_[g]]) *
                         output.strides()[g];
                }
              }
              out_col_off[j] = off;
            }
          } else if (!has_free_groups_ && !canonical_out_.IsCanonical()) {
            for (std::size_t j = 0; j < cols; ++j) {
              std::ptrdiff_t off = 0;
              for (std::size_t axis = 0; axis < output_rank_; ++axis) {
                const auto id = output_axes_[axis];
                if (label_group_[id] == 2) {
                  off += as<std::ptrdiff_t>(n_vals[j][label_pos_[id]]) *
                         output.strides()[axis];
                }
              }
              out_col_off[j] = off;
            }
          }
        };
    auto scatter_tile =
        [&](std::size_t rows, std::size_t cols, std::ptrdiff_t out_batch_off,
            const std::array<std::ptrdiff_t, kMaxPanelTile>& out_row_off,
            const std::array<std::ptrdiff_t, kMaxPanelTile>& out_col_off) {
          const Timer<> ts;
          if (canonical_out_.IsCanonical()) {
            auto* out_data = output.data();
            auto emit_canonical =
                [&](const std::array<std::size_t, 2 * rank>& coord, T val) {
                  std::size_t flat = 0, ax = 0;
                  std::array<std::size_t, rank> grp_t{};
                  for (std::size_t g = 0; g < canonical_out_.group_count; ++g) {
                    const auto w = canonical_out_.groups[g];
                    for (std::size_t k = 0; k < w; ++k) {
                      grp_t[k] = coord[output_axes_[ax + k]];
                      if (k > 0 && grp_t[k - 1] >= grp_t[k]) {
                        return;
                      }
                    }
                    const auto r = WickLexRank(
                        std::span<const std::size_t>(grp_t).first(w),
                        canonical_group_ext_[g]);
                    flat += r * canonical_group_stride_[g];
                    ax += w;
                  }
                  out_data[flat] += val;
                };
            auto scatter_canon = [&](auto&& self, std::size_t g,
                                     std::size_t comp, std::size_t beg,
                                     std::array<std::size_t, 2 * rank>& coord,
                                     T val, int sign) -> void {
              if (g == 3) {
                emit_canonical(coord, sign < 0 ? -val : val);
                return;
              }
              if (comp == components_[g]) {
                self(self, g + 1, 0, 0, coord, val, sign);
                return;
              }
              const auto w = widths_[g][comp];
              if (w == 1) {
                self(self, g, comp + 1, beg + 1, coord, val, sign);
                return;
              }
              std::array<std::size_t, rank> perm{}, saved{};
              for (std::size_t k = 0; k < w; ++k) {
                perm[k] = saved[k] = coord[groups_[g][beg + k]];
              }
              auto sp = std::span(perm).first(w);
              do {
                int par = sign;
                for (std::size_t a = 0; a < w; ++a) {
                  coord[groups_[g][beg + a]] = sp[a];
                  for (std::size_t pr = 0; pr < a; ++pr) {
                    if (sp[pr] > sp[a]) {
                      par = -par;
                    }
                  }
                }
                self(self, g, comp + 1, beg + w, coord, val, par);
              } while (std::next_permutation(sp.begin(), sp.end()));
              for (std::size_t k = 0; k < w; ++k) {
                coord[groups_[g][beg + k]] = saved[k];
              }
            };
            for (std::size_t i = 0; i < rows; ++i) {
              auto coord = coordinate;
              for (std::size_t p = 0; p < counts_[1]; ++p) {
                coord[groups_[1][p]] = m_vals[i][p];
              }
              for (std::size_t j = 0; j < cols; ++j) {
                for (std::size_t p = 0; p < counts_[2]; ++p) {
                  coord[groups_[2][p]] = n_vals[j][p];
                }
                if (!has_free_groups_) {
                  emit_canonical(coord, alpha * pc[i * cols + j]);
                } else {
                  scatter_canon(scatter_canon, 1, 0, 0, coord,
                                alpha * pc[i * cols + j], 1);
                }
              }
            }
          } else if (packed_output_ || !has_free_groups_) {
            auto* out_data = output.data();
            const bool overwrite = (write_beta == T{});
            const bool accum = (write_beta == T{1});
            auto scatter_fast = [&](std::size_t i) {
              auto* base = out_data + out_row_off[i];
              const auto* prow = pc + i * cols;
              if (overwrite) {
                for (std::size_t j = 0; j < cols; ++j) {
                  base[out_col_off[j]] = alpha * prow[j];
                }
              } else if (accum) {
                for (std::size_t j = 0; j < cols; ++j) {
                  base[out_col_off[j]] += alpha * prow[j];
                }
              } else {
                for (std::size_t j = 0; j < cols; ++j) {
                  auto& dst = base[out_col_off[j]];
                  dst = alpha * prow[j] + write_beta * dst;
                }
              }
            };
            if (pack_threads > 1 && rows * cols >= 4096 && rows >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
              for (std::size_t i = 0; i < rows; ++i) {
                scatter_fast(i);
              }
            } else {
              for (std::size_t i = 0; i < rows; ++i) {
                scatter_fast(i);
              }
            }
          } else if (fast_scatter) {
            auto* out_data = output.data();
            const bool overwrite = (write_beta == T{});
            if (n_perms == 1) {
              std::array<std::ptrdiff_t, kMaxPanelTile> col_o{};
              for (std::size_t j = 0; j < cols; ++j) {
                std::ptrdiff_t off = 0;
                for (std::size_t p = 0; p < counts_[2]; ++p) {
                  off += as<std::ptrdiff_t>(n_vals[j][p]) *
                         label_strides[groups_[2][p]];
                }
                col_o[j] = off;
              }
              auto scatter_row_fast = [&](std::size_t i) {
                std::array<std::ptrdiff_t, kMaxFastPerms> roffs{};
                std::array<std::int8_t, kMaxFastPerms> rsgns{};
                const auto np = ExpandGroupPermutations(
                    1, m_vals[i].data(), out_batch_off, label_strides,
                    roffs.data(), rsgns.data());
                const auto* prow = pc + i * cols;
                if (cols == 1) {
                  const T v = alpha * prow[0];
                  if (overwrite) {
                    for (std::size_t pm = 0; pm < np; ++pm) {
                      out_data[roffs[pm] + col_o[0]] = rsgns[pm] < 0 ? -v : v;
                    }
                  } else {
                    for (std::size_t pm = 0; pm < np; ++pm) {
                      out_data[roffs[pm] + col_o[0]] += rsgns[pm] < 0 ? -v : v;
                    }
                  }
                } else if (overwrite) {
                  for (std::size_t pm = 0; pm < np; ++pm) {
                    auto* base = out_data + roffs[pm];
                    const T sc = rsgns[pm] < 0 ? -alpha : alpha;
                    for (std::size_t j = 0; j < cols; ++j) {
                      base[col_o[j]] = sc * prow[j];
                    }
                  }
                } else {
                  for (std::size_t pm = 0; pm < np; ++pm) {
                    auto* base = out_data + roffs[pm];
                    const T sc = rsgns[pm] < 0 ? -alpha : alpha;
                    for (std::size_t j = 0; j < cols; ++j) {
                      base[col_o[j]] += sc * prow[j];
                    }
                  }
                }
              };
              const std::size_t work = rows * cols * m_perms;
              if (pack_threads > 1 && work >= 4096 && rows >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
                for (std::size_t i = 0; i < rows; ++i) {
                  scatter_row_fast(i);
                }
              } else {
                for (std::size_t i = 0; i < rows; ++i) {
                  scatter_row_fast(i);
                }
              }
            } else {
              std::array<std::array<std::ptrdiff_t, kMaxFastPerms>,
                         kMaxPanelTile>
                  col_o{};
              std::array<std::array<std::int8_t, kMaxFastPerms>, kMaxPanelTile>
                  col_s{};
              std::size_t nc_perms = n_perms;
              for (std::size_t j = 0; j < cols; ++j) {
                nc_perms = ExpandGroupPermutations(
                    2, n_vals[j].data(), 0, label_strides, col_o[j].data(),
                    col_s[j].data());
              }
              auto scatter_row_fast2 = [&](std::size_t i) {
                std::array<std::ptrdiff_t, kMaxFastPerms> roffs{};
                std::array<std::int8_t, kMaxFastPerms> rsgns{};
                const auto np = ExpandGroupPermutations(
                    1, m_vals[i].data(), out_batch_off, label_strides,
                    roffs.data(), rsgns.data());
                const auto* prow = pc + i * cols;
                for (std::size_t pm = 0; pm < np; ++pm) {
                  auto* base = out_data + roffs[pm];
                  const T sc_r = rsgns[pm] < 0 ? -alpha : alpha;
                  for (std::size_t j = 0; j < cols; ++j) {
                    const T v = sc_r * prow[j];
                    const auto* co = col_o[j].data();
                    const auto* cs = col_s[j].data();
                    if (overwrite) {
                      for (std::size_t pn = 0; pn < nc_perms; ++pn) {
                        base[co[pn]] = cs[pn] < 0 ? -v : v;
                      }
                    } else {
                      for (std::size_t pn = 0; pn < nc_perms; ++pn) {
                        base[co[pn]] += cs[pn] < 0 ? -v : v;
                      }
                    }
                  }
                }
              };
              const std::size_t work = rows * cols * m_perms * n_perms;
              if (pack_threads > 1 && work >= 4096 && rows >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
                for (std::size_t i = 0; i < rows; ++i) {
                  scatter_row_fast2(i);
                }
              } else {
                for (std::size_t i = 0; i < rows; ++i) {
                  scatter_row_fast2(i);
                }
              }
            }
          } else {
            auto scatter_row = [&](std::size_t i) {
              auto coord = coordinate;
              for (std::size_t p = 0; p < counts_[1]; ++p) {
                coord[groups_[1][p]] = m_vals[i][p];
              }
              for (std::size_t j = 0; j < cols; ++j) {
                for (std::size_t p = 0; p < counts_[2]; ++p) {
                  coord[groups_[2][p]] = n_vals[j][p];
                }
                std::ptrdiff_t offset = 0;
                for (std::size_t axis = 0; axis < output_rank_; ++axis) {
                  offset += as<std::ptrdiff_t>(coord[output_axes_[axis]]) *
                            output.strides()[axis];
                }
                Scatter(1, 0, 0, coord, label_strides, output.data(), offset,
                        alpha * pc[i * cols + j], write_beta == T{});
              }
            };
            if (pack_threads > 1 && rows * cols >= 4096 && rows >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
              for (std::size_t i = 0; i < rows; ++i) {
                scatter_row(i);
              }
            } else {
              for (std::size_t i = 0; i < rows; ++i) {
                scatter_row(i);
              }
            }
          }
          if (prof) {
            prof->scatter_seconds += ts.Elapsed().wall;
            prof->scatter_elements += as<std::uint64_t>(rows) * cols;
          }
        };

    const bool direct_unary =
        (inputs_ == 1 && sizes_[2] == 1 && sizes_[3] == 1);
    for (std::size_t batch = 0; batch < sizes_[0]; ++batch) {
      Decode(batch, 0, coordinate);
      std::ptrdiff_t out_batch_off = 0;
      if (packed_output_) {
        for (std::size_t g = 0; g < packed_out_group_count_; ++g) {
          if (packed_out_grp_[g] == 0) {
            out_batch_off +=
                as<std::ptrdiff_t>(coordinate[packed_out_batch_id_[g]]) *
                output.strides()[g];
          }
        }
      } else if (!canonical_out_.IsCanonical()) {
        for (std::size_t axis = 0; axis < output_rank_; ++axis) {
          const auto id = output_axes_[axis];
          if (label_group_[id] == 0) {
            out_batch_off +=
                as<std::ptrdiff_t>(coordinate[id]) * output.strides()[axis];
          }
        }
      }
      if (sym_blocked) {
        const auto& sym = *sym_state_;
        const auto& g = sym.group;
        const std::uint8_t sec_a = sym.has_a ? a.Symmetry().sector : 0;
        const std::uint8_t sec_b = sym.has_b ? b.Symmetry().sector : 0;
        std::uint8_t beta_a = 0, beta_b = 0;
        if (sym.has_a && counts_[0] > 0) {
          for (std::size_t ax = 0; ax < ranks_[0]; ++ax) {
            const auto id = axes_[0][ax];
            if (label_group_[id] == 0) {
              beta_a =
                  g.Multiply(beta_a, a.Symmetry().AxisChar(ax, coordinate[id]));
            }
          }
        }
        if (sym.has_b && counts_[0] > 0) {
          for (std::size_t ax = 0; ax < ranks_[1]; ++ax) {
            const auto id = axes_[1][ax];
            if (label_group_[id] == 0) {
              beta_b =
                  g.Multiply(beta_b, b.Symmetry().AxisChar(ax, coordinate[id]));
            }
          }
        }
        std::uint64_t exec_blocks = 0;
        for (const auto& [ka, kb] : sym.active_k_keys) {
          const std::uint8_t mu =
              sym.has_a ? g.Multiply(sec_a, g.Dual(g.Multiply(beta_a, ka))) : 0;
          const std::uint8_t nu =
              sym.has_b ? g.Multiply(sec_b, g.Dual(g.Multiply(beta_b, kb))) : 0;
          const auto& mbuf = sym.m_buckets[mu];
          const auto& nbuf = sym.n_buckets[nu];
          const auto& kbuf = sym.k_buckets[ka * sym.g_b + kb];
          if (mbuf.empty() || nbuf.empty()) {
            continue;
          }
          ++exec_blocks;
          if (prof) {
            prof->actual_gemm_muls +=
                as<std::uint64_t>(mbuf.size()) * nbuf.size() * kbuf.size();
          }
          for (std::size_t mb = 0; mb < mbuf.size(); mb += tile_[0]) {
            const auto rows = std::min(tile_[0], mbuf.size() - mb);
            if (prof) {
              const Timer<> td;
              decode_bucket_tile(mbuf, mb, rows, 1, m_vals);
              prof->decode_seconds += td.Elapsed().wall;
            } else {
              decode_bucket_tile(mbuf, mb, rows, 1, m_vals);
            }
            std::array<std::ptrdiff_t, kMaxPanelTile> out_row_off{};
            compute_row_off(
                rows, out_batch_off,
                [&](std::size_t i) { return as<std::size_t>(mbuf[mb + i]); },
                out_row_off);
            for (std::size_t nb = 0; nb < nbuf.size(); nb += tile_[1]) {
              const auto cols = std::min(tile_[1], nbuf.size() - nb);
              if (prof) {
                const Timer<> td;
                decode_bucket_tile(nbuf, nb, cols, 2, n_vals);
                prof->decode_seconds += td.Elapsed().wall;
              } else {
                decode_bucket_tile(nbuf, nb, cols, 2, n_vals);
              }
              std::array<std::ptrdiff_t, kMaxPanelTile> out_col_off{};
              compute_col_off(
                  cols,
                  [&](std::size_t j) { return as<std::size_t>(nbuf[nb + j]); },
                  out_col_off);
              if (direct_unary) {
                if (prof) {
                  const Timer<> tpa;
                  PackPanel(0, a, 1, rows, m_vals, 3, 1, k_vals, coordinate, pc,
                            pack_threads, &prof->pack_a_path, &prof->n_mixed_a);
                  prof->pack_a_seconds += tpa.Elapsed().wall;
                  prof->pack_a_elements += as<std::uint64_t>(rows);
                } else {
                  PackPanel(0, a, 1, rows, m_vals, 3, 1, k_vals, coordinate, pc,
                            pack_threads);
                }
              } else {
                for (std::size_t kb_off = 0; kb_off < kbuf.size();
                     kb_off += tile_[2]) {
                  const auto depth = std::min(tile_[2], kbuf.size() - kb_off);
                  if (prof) {
                    const Timer<> td;
                    decode_bucket_tile(kbuf, kb_off, depth, 3, k_vals);
                    prof->decode_seconds += td.Elapsed().wall;
                    const Timer<> tpa;
                    PackPanel(0, a, 1, rows, m_vals, 3, depth, k_vals,
                              coordinate, pa, pack_threads, &prof->pack_a_path,
                              &prof->n_mixed_a);
                    prof->pack_a_seconds += tpa.Elapsed().wall;
                    prof->pack_a_elements += as<std::uint64_t>(rows) * depth;
                    const Timer<> tpb;
                    if (inputs_ == 2) {
                      PackPanel(1, b, 3, depth, k_vals, 2, cols, n_vals,
                                coordinate, pb, pack_threads,
                                &prof->pack_b_path, &prof->n_mixed_b);
                    } else {
                      std::fill_n(pb, depth * cols, T{1});
                    }
                    prof->pack_b_seconds += tpb.Elapsed().wall;
                    prof->pack_b_elements += as<std::uint64_t>(depth) * cols;
                    const Timer<> tg;
                    ArrayRequire(
                        BlasGemm(BlasOperation::kNone, BlasOperation::kNone,
                                 rows, cols, depth, T{1}, pa, depth, pb, cols,
                                 kb_off ? T{1} : T{}, pc, cols),
                        ArrayErrorCode::kBackend);
                    prof->gemm_seconds += tg.Elapsed().wall;
                    ++prof->gemm_calls;
                  } else {
                    decode_bucket_tile(kbuf, kb_off, depth, 3, k_vals);
                    PackPanel(0, a, 1, rows, m_vals, 3, depth, k_vals,
                              coordinate, pa, pack_threads);
                    if (inputs_ == 2) {
                      PackPanel(1, b, 3, depth, k_vals, 2, cols, n_vals,
                                coordinate, pb, pack_threads);
                    } else {
                      std::fill_n(pb, depth * cols, T{1});
                    }
                    ArrayRequire(
                        BlasGemm(BlasOperation::kNone, BlasOperation::kNone,
                                 rows, cols, depth, T{1}, pa, depth, pb, cols,
                                 kb_off ? T{1} : T{}, pc, cols),
                        ArrayErrorCode::kBackend);
                  }
                }
              }
              scatter_tile(rows, cols, out_batch_off, out_row_off, out_col_off);
            }
          }
        }
        if (prof) {
          prof->executed_sym_blocks += exec_blocks;
          prof->skipped_sym_blocks += (sym.nonempty_mn_pairs >= exec_blocks
                                           ? sym.nonempty_mn_pairs - exec_blocks
                                           : 0);
        }
        continue;
      }
      if (prof) {
        prof->actual_gemm_muls +=
            as<std::uint64_t>(sizes_[1]) * sizes_[2] * sizes_[3];
      }
      for (std::size_t m = 0; m < sizes_[1]; m += tile_[0]) {
        const auto rows = std::min(tile_[0], sizes_[1] - m);
        if (prof) {
          const Timer<> td;
          decode_tile(m, rows, 1, m_vals);
          prof->decode_seconds += td.Elapsed().wall;
        } else {
          decode_tile(m, rows, 1, m_vals);
        }
        std::array<std::ptrdiff_t, kMaxPanelTile> out_row_off{};
        compute_row_off(
            rows, out_batch_off, [&](std::size_t i) { return m + i; },
            out_row_off);
        for (std::size_t n = 0; n < sizes_[2]; n += tile_[1]) {
          const auto cols = std::min(tile_[1], sizes_[2] - n);
          if (prof) {
            const Timer<> td;
            decode_tile(n, cols, 2, n_vals);
            prof->decode_seconds += td.Elapsed().wall;
          } else {
            decode_tile(n, cols, 2, n_vals);
          }
          std::array<std::ptrdiff_t, kMaxPanelTile> out_col_off{};
          compute_col_off(
              cols, [&](std::size_t j) { return n + j; }, out_col_off);
          if (direct_unary) {
            if (prof) {
              const Timer<> tpa;
              PackPanel(0, a, 1, rows, m_vals, 3, 1, k_vals, coordinate, pc,
                        pack_threads, &prof->pack_a_path, &prof->n_mixed_a);
              prof->pack_a_seconds += tpa.Elapsed().wall;
              prof->pack_a_elements += as<std::uint64_t>(rows);
            } else {
              PackPanel(0, a, 1, rows, m_vals, 3, 1, k_vals, coordinate, pc,
                        pack_threads);
            }
          } else {
            for (std::size_t k = 0; k < sizes_[3]; k += tile_[2]) {
              const auto depth = std::min(tile_[2], sizes_[3] - k);
              if (prof) {
                const Timer<> td;
                decode_tile(k, depth, 3, k_vals);
                prof->decode_seconds += td.Elapsed().wall;
                const Timer<> tpa;
                PackPanel(0, a, 1, rows, m_vals, 3, depth, k_vals, coordinate,
                          pa, pack_threads, &prof->pack_a_path,
                          &prof->n_mixed_a);
                prof->pack_a_seconds += tpa.Elapsed().wall;
                prof->pack_a_elements += as<std::uint64_t>(rows) * depth;
                const Timer<> tpb;
                if (inputs_ == 2) {
                  PackPanel(1, b, 3, depth, k_vals, 2, cols, n_vals, coordinate,
                            pb, pack_threads, &prof->pack_b_path,
                            &prof->n_mixed_b);
                } else {
                  std::fill_n(pb, depth * cols, T{1});
                }
                prof->pack_b_seconds += tpb.Elapsed().wall;
                prof->pack_b_elements += as<std::uint64_t>(depth) * cols;
                const Timer<> tg;
                ArrayRequire(
                    BlasGemm(BlasOperation::kNone, BlasOperation::kNone, rows,
                             cols, depth, T{1}, pa, depth, pb, cols,
                             k ? T{1} : T{}, pc, cols),
                    ArrayErrorCode::kBackend);
                prof->gemm_seconds += tg.Elapsed().wall;
                ++prof->gemm_calls;
              } else {
                decode_tile(k, depth, 3, k_vals);
                PackPanel(0, a, 1, rows, m_vals, 3, depth, k_vals, coordinate,
                          pa, pack_threads);
                if (inputs_ == 2) {
                  PackPanel(1, b, 3, depth, k_vals, 2, cols, n_vals, coordinate,
                            pb, pack_threads);
                } else {
                  std::fill_n(pb, depth * cols, T{1});
                }
                ArrayRequire(
                    BlasGemm(BlasOperation::kNone, BlasOperation::kNone, rows,
                             cols, depth, T{1}, pa, depth, pb, cols,
                             k ? T{1} : T{}, pc, cols),
                    ArrayErrorCode::kBackend);
              }
            }
          }
          scatter_tile(rows, cols, out_batch_off, out_row_off, out_col_off);
        }
      }
    }
    if (prof) {
      prof->total_seconds += total_timer.Elapsed().wall;
    }
  }

 private:
  static constexpr std::size_t kDefaultPanelTile = 256;
  static constexpr std::size_t kMaxPanelTile = 512;
  using TileCoords = std::array<std::array<std::size_t, rank>, kMaxPanelTile>;

  // Expand one row or column tuple into its signed output offsets.
  std::size_t ExpandGroupPermutations(
      std::size_t g, const std::size_t* vals, std::ptrdiff_t base_off,
      const std::array<std::ptrdiff_t, 2 * rank>& label_strides,
      std::ptrdiff_t* offs, std::int8_t* sgns) const {
    std::size_t count = 1;
    offs[0] = base_off;
    sgns[0] = 1;
    std::size_t pos = 0;
    for (std::size_t c = 0; c < components_[g]; ++c) {
      const auto w = widths_[g][c];
      if (w == 1) {
        const auto st = label_strides[groups_[g][pos]];
        const auto d = as<std::ptrdiff_t>(vals[pos]) * st;
        for (std::size_t p = 0; p < count; ++p) {
          offs[p] += d;
        }
      } else if (w == 2) {
        const auto s0 = label_strides[groups_[g][pos]];
        const auto s1 = label_strides[groups_[g][pos + 1]];
        const auto v0 = as<std::ptrdiff_t>(vals[pos]);
        const auto v1 = as<std::ptrdiff_t>(vals[pos + 1]);
        const auto d0 = v0 * s0 + v1 * s1;
        const auto d1 = v1 * s0 + v0 * s1;
        for (std::size_t p = 0; p < count; ++p) {
          offs[count + p] = offs[p] + d1;
          sgns[count + p] = as<std::int8_t>(-sgns[p]);
          offs[p] += d0;
        }
        count *= 2;
      } else if (w == 3) {
        const auto s0 = label_strides[groups_[g][pos]];
        const auto s1 = label_strides[groups_[g][pos + 1]];
        const auto s2 = label_strides[groups_[g][pos + 2]];
        const auto v0 = as<std::ptrdiff_t>(vals[pos]);
        const auto v1 = as<std::ptrdiff_t>(vals[pos + 1]);
        const auto v2 = as<std::ptrdiff_t>(vals[pos + 2]);
        const std::array<std::ptrdiff_t, 6> ds{
            v0 * s0 + v1 * s1 + v2 * s2, v0 * s0 + v2 * s1 + v1 * s2,
            v1 * s0 + v0 * s1 + v2 * s2, v1 * s0 + v2 * s1 + v0 * s2,
            v2 * s0 + v0 * s1 + v1 * s2, v2 * s0 + v1 * s1 + v0 * s2};
        constexpr std::array<std::int8_t, 6> ps{1, -1, -1, 1, 1, -1};
        for (std::size_t k = 5; k > 0; --k) {
          for (std::size_t p = 0; p < count; ++p) {
            offs[k * count + p] = offs[p] + ds[k];
            sgns[k * count + p] = as<std::int8_t>(sgns[p] * ps[k]);
          }
        }
        for (std::size_t p = 0; p < count; ++p) {
          offs[p] += ds[0];
        }
        count *= 6;
      } else {
        std::array<std::size_t, rank> perm{};
        for (std::size_t a = 0; a < w; ++a) {
          perm[a] = vals[pos + a];
        }
        auto span_p = std::span(perm).first(w);
        const auto old_count = count;
        std::ptrdiff_t d_first = 0;
        std::size_t k = 0;
        do {
          std::ptrdiff_t d = 0;
          std::int8_t par = 1;
          for (std::size_t a = 0; a < w; ++a) {
            d += as<std::ptrdiff_t>(span_p[a]) *
                 label_strides[groups_[g][pos + a]];
            for (std::size_t pr = 0; pr < a; ++pr) {
              if (span_p[pr] > span_p[a]) {
                par = as<std::int8_t>(-par);
              }
            }
          }
          if (k > 0) {
            for (std::size_t p = 0; p < old_count; ++p) {
              offs[k * old_count + p] = offs[p] + d;
              sgns[k * old_count + p] = as<std::int8_t>(sgns[p] * par);
            }
          } else {
            d_first = d;
          }
          ++k;
        } while (std::next_permutation(span_p.begin(), span_p.end()));
        for (std::size_t p = 0; p < old_count; ++p) {
          offs[p] += d_first;
        }
        count = old_count * k;
      }
      pos += w;
    }
    return count;
  }

  void PackPanel(std::size_t port, const Input& input, std::size_t row_group,
                 std::size_t rows, const TileCoords& row_vals,
                 std::size_t col_group, std::size_t cols,
                 const TileCoords& col_vals,
                 const std::array<std::size_t, 2 * rank>& base_coord, T* dst,
                 int pack_threads, WickPackPath* pack_path = nullptr,
                 std::size_t* out_mixed = nullptr) const {
    const auto* src_base = input.storage_.data() + input.origin_;
    const bool do_conj = input.conjugated_ != conjugates_[port];
    const auto run_rows = [&](auto&& body) {
      if (pack_threads > 1 && rows * cols >= 4096 && rows >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pack_threads)
#endif
        for (std::size_t i = 0; i < rows; ++i) {
          body(i);
        }
      } else {
        for (std::size_t i = 0; i < rows; ++i) {
          body(i);
        }
      }
    };

    // Fast path 1: Dense input without internal trace summation.
    if (!input.packed_ && sizes_[4 + port] == 1) {
      if (pack_path) {
        *pack_path = WickPackPath::kDenseFast;
      }
      std::ptrdiff_t base_off = 0;
      std::array<std::ptrdiff_t, kMaxPanelTile> row_off{};
      std::array<std::ptrdiff_t, kMaxPanelTile> col_off{};
      for (std::size_t ax = 0; ax < ranks_[port]; ++ax) {
        const auto id = axes_[port][ax];
        const auto lg = label_group_[id];
        const auto st = input.strides_[ax];
        if (lg == 0) {
          base_off += as<std::ptrdiff_t>(base_coord[id]) * st;
        } else if (lg == row_group) {
          const auto lp = label_pos_[id];
          for (std::size_t i = 0; i < rows; ++i) {
            row_off[i] += as<std::ptrdiff_t>(row_vals[i][lp]) * st;
          }
        } else if (lg == col_group) {
          const auto lp = label_pos_[id];
          for (std::size_t j = 0; j < cols; ++j) {
            col_off[j] += as<std::ptrdiff_t>(col_vals[j][lp]) * st;
          }
        }
      }
      const auto* sbase = src_base + base_off;
      run_rows([&](std::size_t i) {
        const auto* srow = sbase + row_off[i];
        auto* drow = dst + i * cols;
        if (do_conj) {
          for (std::size_t j = 0; j < cols; ++j) {
            drow[j] = ArrayConjugate(srow[col_off[j]]);
          }
        } else {
          for (std::size_t j = 0; j < cols; ++j) {
            drow[j] = srow[col_off[j]];
          }
        }
      });
      return;
    }

    // Fast path 2: Antisymmetric group-packed input with lookup tables and no
    // internal trace summation.
    if (input.packing_kind_ == WickPackingKind::kAntisymmetricGroups &&
        sizes_[4 + port] == 1) {
      bool all_mapped = true;
      for (std::size_t g = 0; g < input.payload_rank_; ++g) {
        if (input.groups_[g] > 1 && input.maps_[g] == nullptr) {
          all_mapped = false;
          break;
        }
      }
      if (all_mapped) {
        std::array<std::ptrdiff_t, kMaxPanelTile> row_base_off{};
        std::array<std::ptrdiff_t, kMaxPanelTile> col_base_off{};
        std::array<std::int8_t, kMaxPanelTile> row_sign{};
        std::array<std::int8_t, kMaxPanelTile> col_sign{};
        row_sign.fill(1);
        col_sign.fill(1);

        struct MixedGroup {
          std::ptrdiff_t stride = 0;
          const std::int32_t* map = nullptr;
          std::array<std::size_t, kMaxPanelTile> row_tup{};
          std::array<std::size_t, kMaxPanelTile> col_tup{};
        };
        std::array<MixedGroup, rank> mixed{};
        std::size_t n_mixed = 0;

        std::size_t begin = 0;
        for (std::size_t g = 0; g < input.payload_rank_; ++g) {
          const auto w = input.groups_[g];
          const auto ext = input.shape_[begin];
          const auto st = input.strides_[g];
          bool has_r = false, has_c = false;
          std::size_t b_tup = 0;
          std::array<std::size_t, kMaxPanelTile> r_tup{};
          std::array<std::size_t, kMaxPanelTile> c_tup{};
          std::size_t weight = 1;
          for (std::size_t k = w; k-- > 0;) {
            const auto id = axes_[port][begin + k];
            const auto lg = label_group_[id];
            if (lg == 0) {
              b_tup += base_coord[id] * weight;
            } else if (lg == row_group) {
              has_r = true;
              const auto lp = label_pos_[id];
              for (std::size_t i = 0; i < rows; ++i) {
                r_tup[i] += row_vals[i][lp] * weight;
              }
            } else if (lg == col_group) {
              has_c = true;
              const auto lp = label_pos_[id];
              for (std::size_t j = 0; j < cols; ++j) {
                c_tup[j] += col_vals[j][lp] * weight;
              }
            }
            weight *= ext;
          }
          begin += w;
          if (!has_c) {
            for (std::size_t i = 0; i < rows; ++i) {
              if (row_sign[i] == 0) {
                continue;
              }
              const auto tup = b_tup + r_tup[i];
              if (w == 1) {
                row_base_off[i] += as<std::ptrdiff_t>(tup) * st;
              } else {
                const auto e = input.maps_[g][tup];
                if (e == 0) {
                  row_sign[i] = 0;
                } else {
                  if (e < 0) {
                    row_sign[i] = as<std::int8_t>(-row_sign[i]);
                  }
                  row_base_off[i] +=
                      as<std::ptrdiff_t>(ArrayMagnitude(e) - 1) * st;
                }
              }
            }
          } else if (!has_r) {
            for (std::size_t j = 0; j < cols; ++j) {
              if (col_sign[j] == 0) {
                continue;
              }
              const auto tup = b_tup + c_tup[j];
              if (w == 1) {
                col_base_off[j] += as<std::ptrdiff_t>(tup) * st;
              } else {
                const auto e = input.maps_[g][tup];
                if (e == 0) {
                  col_sign[j] = 0;
                } else {
                  if (e < 0) {
                    col_sign[j] = as<std::int8_t>(-col_sign[j]);
                  }
                  col_base_off[j] +=
                      as<std::ptrdiff_t>(ArrayMagnitude(e) - 1) * st;
                }
              }
            }
          } else {
            auto& mg = mixed[n_mixed++];
            mg.stride = st;
            mg.map = input.maps_[g];
            for (std::size_t i = 0; i < rows; ++i) {
              mg.row_tup[i] = b_tup + r_tup[i];
            }
            for (std::size_t j = 0; j < cols; ++j) {
              mg.col_tup[j] = c_tup[j];
            }
          }
        }
        if (pack_path) {
          *pack_path = WickPackPath::kAntisymMap;
        }
        if (out_mixed) {
          *out_mixed = n_mixed;
        }

        run_rows([&](std::size_t i) {
          auto* drow = dst + i * cols;
          const int rs = as<int>(row_sign[i]);
          if (rs == 0) {
            std::fill_n(drow, cols, T{});
            return;
          }
          const auto roff = row_base_off[i];
          if (n_mixed == 0) {
            for (std::size_t j = 0; j < cols; ++j) {
              const int cs = as<int>(col_sign[j]);
              if (cs == 0) {
                drow[j] = T{};
              } else {
                auto val = src_base[roff + col_base_off[j]];
                if (do_conj) {
                  val = ArrayConjugate(val);
                }
                drow[j] = (rs * cs < 0) ? -val : val;
              }
            }
          } else if (n_mixed == 1) {
            const auto& m0 = mixed[0];
            const auto rt0 = m0.row_tup[i];
            const auto* map0 = m0.map;
            const auto st0 = m0.stride;
            for (std::size_t j = 0; j < cols; ++j) {
              const int cs = as<int>(col_sign[j]);
              if (cs == 0) {
                drow[j] = T{};
                continue;
              }
              const auto e0 = map0[rt0 + m0.col_tup[j]];
              if (e0 == 0) {
                drow[j] = T{};
                continue;
              }
              const auto off = roff + col_base_off[j] +
                               as<std::ptrdiff_t>(ArrayMagnitude(e0) - 1) * st0;
              auto val = src_base[off];
              if (do_conj) {
                val = ArrayConjugate(val);
              }
              const bool neg = (rs * cs < 0) != (e0 < 0);
              drow[j] = neg ? -val : val;
            }
          } else if (n_mixed == 2) {
            // Identify the slower-varying mixed group along cols so its map
            // lookup and zero-skip are cached across inner column runs.
            std::size_t changes0 = 0, changes1 = 0;
            const std::size_t probe = std::min<std::size_t>(cols, 16);
            for (std::size_t j = 1; j < probe; ++j) {
              changes0 += (mixed[0].col_tup[j] != mixed[0].col_tup[j - 1]);
              changes1 += (mixed[1].col_tup[j] != mixed[1].col_tup[j - 1]);
            }
            const auto& ms = (changes0 <= changes1) ? mixed[0] : mixed[1];
            const auto& mf = (changes0 <= changes1) ? mixed[1] : mixed[0];
            const auto rts = ms.row_tup[i];
            const auto rtf = mf.row_tup[i];
            const auto* maps = ms.map;
            const auto* mapf = mf.map;
            const auto sts = ms.stride;
            const auto stf = mf.stride;
            const auto* col_s = ms.col_tup.data();
            const auto* col_f = mf.col_tup.data();
            std::size_t prev_cs = ~std::size_t{0};
            std::int32_t es = 0;
            std::ptrdiff_t s_off = 0;
            for (std::size_t j = 0; j < cols; ++j) {
              const auto sc = col_s[j];
              if (sc != prev_cs) {
                prev_cs = sc;
                es = maps[rts + sc];
                if (es != 0) {
                  s_off =
                      roff + as<std::ptrdiff_t>(ArrayMagnitude(es) - 1) * sts;
                }
              }
              const int cs = as<int>(col_sign[j]);
              if (es == 0 || cs == 0) {
                drow[j] = T{};
                continue;
              }
              const auto ef = mapf[rtf + col_f[j]];
              if (ef == 0) {
                drow[j] = T{};
                continue;
              }
              const auto off = s_off + col_base_off[j] +
                               as<std::ptrdiff_t>(ArrayMagnitude(ef) - 1) * stf;
              auto val = src_base[off];
              if (do_conj) {
                val = ArrayConjugate(val);
              }
              const bool neg = ((rs * cs < 0) != (es < 0)) != (ef < 0);
              drow[j] = neg ? -val : val;
            }
          } else {
            for (std::size_t j = 0; j < cols; ++j) {
              int s = rs * col_sign[j];
              if (s == 0) {
                drow[j] = T{};
                continue;
              }
              auto off = roff + col_base_off[j];
              for (std::size_t mi = 0; mi < n_mixed; ++mi) {
                const auto& mg = mixed[mi];
                const auto e = mg.map[mg.row_tup[i] + mg.col_tup[j]];
                if (e == 0) {
                  s = 0;
                  break;
                }
                if (e < 0) {
                  s = -s;
                }
                off += as<std::ptrdiff_t>(ArrayMagnitude(e) - 1) * mg.stride;
              }
              if (s == 0) {
                drow[j] = T{};
                continue;
              }
              auto val = src_base[off];
              if (do_conj) {
                val = ArrayConjugate(val);
              }
              drow[j] = s < 0 ? -val : val;
            }
          }
        });
        return;
      }
    }

    // Fast path 3: JointPairs / SplitPairs without internal trace summation.
    if ((input.packing_kind_ == WickPackingKind::kJointPairs ||
         input.packing_kind_ == WickPackingKind::kSplitPairs) &&
        sizes_[4 + port] == 1) {
      if (pack_path) {
        *pack_path = WickPackPath::kJointOrSplitPairs;
      }
      const auto kl = input.pair_left_;
      const auto kr = input.pair_right_;
      const auto k_tot = kl + kr;
      const auto n_q = input.shape_[k_tot];
      const bool tr = input.transpose_pairs_;
      std::array<std::array<std::size_t, kMaxPanelTile>, rank> row_c{};
      std::array<std::array<std::size_t, kMaxPanelTile>, rank> col_c{};
      for (std::size_t m = 0; m < k_tot; ++m) {
        const auto ax_p = tr ? (k_tot + m) : m;
        const auto ax_q = tr ? m : (k_tot + m);
        const auto id_p = axes_[port][ax_p];
        const auto id_q = axes_[port][ax_q];
        const auto gp = label_group_[id_p], gq = label_group_[id_q];
        std::size_t base_v = 0;
        if (gp == 0) {
          base_v += base_coord[id_p] * n_q;
        }
        if (gq == 0) {
          base_v += base_coord[id_q];
        }
        for (std::size_t i = 0; i < rows; ++i) {
          std::size_t v = base_v;
          if (gp == row_group) {
            v += row_vals[i][label_pos_[id_p]] * n_q;
          }
          if (gq == row_group) {
            v += row_vals[i][label_pos_[id_q]];
          }
          row_c[m][i] = v;
        }
        for (std::size_t j = 0; j < cols; ++j) {
          std::size_t v = 0;
          if (gp == col_group) {
            v += col_vals[j][label_pos_[id_p]] * n_q;
          }
          if (gq == col_group) {
            v += col_vals[j][label_pos_[id_q]];
          }
          col_c[m][j] = v;
        }
      }
      const auto s0 = input.strides_[0];
      const auto s1 = input.packing_kind_ == WickPackingKind::kSplitPairs
                          ? input.strides_[1]
                          : 0;
      if (input.packing_kind_ == WickPackingKind::kJointPairs && k_tot == 4) {
        run_rows([&](std::size_t i) {
          auto* drow = dst + i * cols;
          const auto r0 = row_c[0][i], r1 = row_c[1][i], r2 = row_c[2][i],
                     r3 = row_c[3][i];
          for (std::size_t j = 0; j < cols; ++j) {
            auto a = r0 + col_c[0][j];
            auto b = r1 + col_c[1][j];
            auto c = r2 + col_c[2][j];
            auto d = r3 + col_c[3][j];
            if (a > b) {
              std::swap(a, b);
            }
            if (c > d) {
              std::swap(c, d);
            }
            if (a > c) {
              std::swap(a, c);
            }
            if (b > d) {
              std::swap(b, d);
            }
            if (b > c) {
              std::swap(b, c);
            }
            const auto code = a + WickFastBinomial(b + 1, 2) +
                              WickFastBinomial(c + 2, 3) +
                              WickFastBinomial(d + 3, 4);
            auto val = src_base[as<std::ptrdiff_t>(code) * s0];
            drow[j] = do_conj ? ArrayConjugate(val) : val;
          }
        });
        return;
      }
      if (input.packing_kind_ == WickPackingKind::kSplitPairs && kl == 2 &&
          kr == 2) {
        run_rows([&](std::size_t i) {
          auto* drow = dst + i * cols;
          const auto r0 = row_c[0][i], r1 = row_c[1][i], r2 = row_c[2][i],
                     r3 = row_c[3][i];
          for (std::size_t j = 0; j < cols; ++j) {
            auto a = r0 + col_c[0][j];
            auto b = r1 + col_c[1][j];
            if (a > b) {
              std::swap(a, b);
            }
            const auto cl = a + WickFastBinomial(b + 1, 2);
            auto c = r2 + col_c[2][j];
            auto d = r3 + col_c[3][j];
            if (c > d) {
              std::swap(c, d);
            }
            const auto cr = c + WickFastBinomial(d + 1, 2);
            auto val = src_base[as<std::ptrdiff_t>(cl) * s0 +
                                as<std::ptrdiff_t>(cr) * s1];
            drow[j] = do_conj ? ArrayConjugate(val) : val;
          }
        });
        return;
      }
      run_rows([&](std::size_t i) {
        auto* drow = dst + i * cols;
        std::array<std::size_t, rank> tmp_l{}, tmp_r{};
        for (std::size_t j = 0; j < cols; ++j) {
          for (std::size_t m = 0; m < kl; ++m) {
            tmp_l[m] = row_c[m][i] + col_c[m][j];
          }
          const auto cl =
              Input::MultisetColexAddress(std::span(tmp_l).first(kl));
          std::ptrdiff_t off = as<std::ptrdiff_t>(cl) * s0;
          if (kr > 0) {
            for (std::size_t m = 0; m < kr; ++m) {
              tmp_r[m] = row_c[kl + m][i] + col_c[kl + m][j];
            }
            const auto cr =
                Input::MultisetColexAddress(std::span(tmp_r).first(kr));
            off += as<std::ptrdiff_t>(cr) * s1;
          }
          auto val = src_base[off];
          drow[j] = do_conj ? ArrayConjugate(val) : val;
        }
      });
      return;
    }

    // General fallback (uses pre-decoded row/col coordinates).
    if (pack_path) {
      *pack_path = WickPackPath::kFallback;
    }
    run_rows([&](std::size_t i) {
      auto coord = base_coord;
      for (std::size_t p = 0; p < counts_[row_group]; ++p) {
        coord[groups_[row_group][p]] = row_vals[i][p];
      }
      auto* drow = dst + i * cols;
      for (std::size_t j = 0; j < cols; ++j) {
        for (std::size_t p = 0; p < counts_[col_group]; ++p) {
          coord[groups_[col_group][p]] = col_vals[j][p];
        }
        drow[j] = Load(input, port, coord);
      }
    });
  }

  WickContractionPanels() = default;
  template <class Step>
  void InitializeDomains(const Step& step, const Input& a, const Input& b,
                         std::size_t inputs) {
    bindings_ = {a, b};
    inputs_ = inputs;
    output_rank_ = step.output_rank;
    ArrayRequire(inputs == 1 || inputs == 2, ArrayErrorCode::kExpression);
    ArrayRequire(output_rank_ <= rank && a.Rank() == step.ranks[0] &&
                     (inputs == 1 || b.Rank() == step.ranks[1]),
                 ArrayErrorCode::kShape);
    ArrayRequire(ArraySizeAdd(a.Rank(), inputs == 2 ? b.Rank() : 0) <=
                         step.labels.size() &&
                     output_rank_ <= step.free_labels.size(),
                 ArrayErrorCode::kExpression);
    conjugates_ = step.conjugates;
    const std::array<const Input*, 2> ports{&a, &b};
    std::size_t at = 0;
    for (std::size_t port = 0; port < inputs; ++port) {
      ranks_[port] = ports[port]->Rank();
      for (std::size_t axis = 0; axis < ranks_[port]; ++axis) {
        const auto label = step.labels[at++];
        auto id =
            std::find(labels_.begin(), labels_.begin() + labels_count_, label) -
            labels_.begin();
        if (as<std::size_t>(id) == labels_count_) {
          ArrayRequire(labels_count_ < labels_.size(),
                       ArrayErrorCode::kExpression);
          labels_[labels_count_] = label;
          domains_[labels_count_++] = ports[port]->Domains()[axis];
        }
        ArrayRequire(domains_[id] == ports[port]->Domains()[axis],
                     ArrayErrorCode::kShape);
        axes_[port][axis] = as<std::size_t>(id);
        present_[id] |= 1U << port;
      }
    }
    for (std::size_t axis = 0; axis < output_rank_; ++axis) {
      const auto end = labels_.begin() + labels_count_;
      const auto found =
          std::find(labels_.begin(), end, step.free_labels[axis]);
      ArrayRequire(found != end, ArrayErrorCode::kExpression);
      const auto id = as<std::size_t>(found - labels_.begin());
      ArrayRequire(!free_[id], ArrayErrorCode::kExpression);
      free_[id] = true;
      output_axes_[axis] = id;
      output_domains_[axis] = domains_[id];
    }
  }
  void PrepareReduction() {
    std::array<std::array<bool, 2 * rank>, 4> selected{};
    std::array<std::array<std::size_t, 2 * rank>, 4> order{};
    std::array<std::size_t, 4> used{};
    const auto unique = [&](std::size_t id, std::size_t port) {
      return std::count(axes_[port].begin(), axes_[port].begin() + ranks_[port],
                        id) == 1;
    };
    const auto add = [&](std::size_t group, std::span<const std::size_t> ids) {
      if (ids.size() < 2) {
        return;
      }
      const auto count =
          WickCombinationCount(domains_[ids[0]].extent, ids.size());
      widths_[group][components_[group]] = ids.size();
      component_sizes_[group][components_[group]++] = count;
      for (std::size_t axis = 0; axis < ids.size(); ++axis) {
        order[group][used[group]++] = ids[axis];
        selected[group][ids[axis]] = true;
        if (group == 3 && count) {
          multiplicity_ = ArrayMultiply(multiplicity_, axis + 1);
        }
      }
      has_free_groups_ |= group != 3;
    };
    for (std::size_t port = 0; port < inputs_; ++port) {
      std::size_t begin = 0;
      for (const auto width : bindings_[port].Groups()) {
        std::array<std::size_t, rank> ids{};
        std::size_t count = 0;
        for (std::size_t axis = begin; axis < begin + width; ++axis) {
          const auto id = axes_[port][axis];
          if (free_[id] && present_[id] == (1U << port) && unique(id, port)) {
            ids[count++] = id;
          }
        }
        add(port + 1, std::span(ids).first(count));
        begin += width;
      }
    }
    // A shared contracted subgroup must lie inside an antisymmetric group of
    // each operand. The remaining axes stay fixed; the product is invariant.
    std::size_t begin = 0;
    for (const auto width : bindings_[0].Groups()) {
      std::size_t other_begin = 0;
      for (const auto other_width : bindings_[1].Groups()) {
        std::array<std::size_t, rank> ids{};
        std::size_t count = 0;
        for (std::size_t axis = begin; axis < begin + width; ++axis) {
          const auto id = axes_[0][axis];
          const auto end = axes_[1].begin() + other_begin + other_width;
          if (!free_[id] && present_[id] == 3 && unique(id, 0) &&
              unique(id, 1) &&
              std::find(axes_[1].begin() + other_begin, end, id) != end) {
            ids[count++] = id;
          }
        }
        add(3, std::span(ids).first(count));
        other_begin += other_width;
      }
      begin += width;
    }
    for (std::size_t group = 1; group < 4; ++group) {
      for (std::size_t axis = 0; axis < counts_[group]; ++axis) {
        const auto id = groups_[group][axis];
        if (!selected[group][id]) {
          order[group][used[group]++] = id;
          widths_[group][components_[group]] = 1;
          component_sizes_[group][components_[group]++] = domains_[id].extent;
        }
      }
      groups_[group] = order[group];
      sizes_[group] = ArrayProduct(
          std::span(component_sizes_[group]).first(components_[group]));
    }
  }
  void Scatter(std::size_t group, std::size_t component, std::size_t begin,
               const std::array<std::size_t, 2 * rank>& coordinate,
               const std::array<std::ptrdiff_t, 2 * rank>& strides, T* output,
               std::ptrdiff_t offset, T value, bool overwrite,
               int sign = 1) const {
    if (group == 3) {
      const auto term = sign < 0 ? -value : value;
      output[offset] = overwrite ? term : term + output[offset];
      return;
    }
    if (component == components_[group]) {
      Scatter(group + 1, 0, 0, coordinate, strides, output, offset, value,
              overwrite, sign);
      return;
    }
    const auto width = widths_[group][component];
    if (width == 1) {
      Scatter(group, component + 1, begin + 1, coordinate, strides, output,
              offset, value, overwrite, sign);
      return;
    }
    std::array<std::size_t, rank> permutation{};
    auto zero = offset;
    for (std::size_t at = 0; at < width; ++at) {
      const auto id = groups_[group][begin + at];
      permutation[at] = coordinate[id];
      // Zero one coordinate at a time, retaining a valid affine output index.
      zero -= as<std::ptrdiff_t>(coordinate[id]) * strides[id];
    }
    auto indices = std::span(permutation).first(width);
    do {
      int parity = sign;
      auto target = zero;
      for (std::size_t at = 0; at < width; ++at) {
        target += as<std::ptrdiff_t>(indices[at]) *
                  strides[groups_[group][begin + at]];
        for (std::size_t prior = 0; prior < at; ++prior) {
          if (indices[prior] > indices[at]) {
            parity = -parity;
          }
        }
      }
      Scatter(group, component + 1, begin + width, coordinate, strides, output,
              target, value, overwrite, parity);
    } while (std::next_permutation(indices.begin(), indices.end()));
  }
  std::size_t PanelElements() const {
    return ArraySizeAdd(ArraySizeAdd(ArrayMultiply(tile_[0], tile_[2]),
                                     ArrayMultiply(tile_[1], tile_[2])),
                        ArrayMultiply(tile_[0], tile_[1]));
  }
  void Decode(std::size_t index, std::size_t group,
              std::array<std::size_t, 2 * rank>& coordinates) const {
    if (group >= 1 && group <= 3) {
      auto end = counts_[group];
      for (auto component = components_[group]; component-- > 0;) {
        const auto width = widths_[group][component];
        auto code = index % component_sizes_[group][component];
        index /= component_sizes_[group][component];
        end -= width;
        if (width == 1) {
          coordinates[groups_[group][end]] = code;
          continue;
        }
        auto high = domains_[groups_[group][end]].extent;
        for (auto k = width; k > 0; --k) {
          auto low = k - 1;
          while (low + 1 < high) {
            const auto mid = low + (high - low) / 2;
            if (WickFastBinomial(mid, k) <= code) {
              low = mid;
            } else {
              high = mid;
            }
          }
          coordinates[groups_[group][end + k - 1]] = low;
          code -= WickFastBinomial(low, k);
          high = low;
        }
      }
      return;
    }
    for (std::size_t axis = counts_[group]; axis-- > 0;) {
      const auto id = groups_[group][axis], extent = domains_[id].extent;
      coordinates[id] = index % extent;
      index /= extent;
    }
  }
  T Load(const Input& input, std::size_t port,
         std::array<std::size_t, 2 * rank>& coordinate) const {
    T value{};
    std::array<std::size_t, rank> at{};
    for (std::size_t sum = 0; sum < sizes_[4 + port]; ++sum) {
      Decode(sum, 4 + port, coordinate);
      for (std::size_t axis = 0; axis < ranks_[port]; ++axis) {
        at[axis] = coordinate[axes_[port][axis]];
      }
      value += input.ReadCoordinates(std::span(at).first(ranks_[port]));
    }
    return conjugates_[port] ? ArrayConjugate(value) : value;
  }
  struct SymmetryState {
    explicit SymmetryState(std::pmr::memory_resource* res)
        : m_buckets(res), n_buckets(res), k_buckets(res), active_k_keys(res) {}
    WickAbelianGroup group = WickAbelianGroup::Trivial();
    bool has_a = false, has_b = false;
    std::uint8_t g_a = 1, g_b = 1;
    std::uint64_t nonempty_mn_pairs = 0;
    std::pmr::vector<std::pmr::vector<std::uint32_t>> m_buckets;
    std::pmr::vector<std::pmr::vector<std::uint32_t>> n_buckets;
    std::pmr::vector<std::pmr::vector<std::uint32_t>> k_buckets;
    std::pmr::vector<std::pair<std::uint8_t, std::uint8_t>> active_k_keys;
  };

  void PrepareSymmetryBuckets(const Input& a, const Input& b,
                              std::pmr::memory_resource* resource) {
    if (!sizes_[0] || !sizes_[1] || !sizes_[2] || !sizes_[3] || !sizes_[4] ||
        !sizes_[5]) {
      return;
    }
    bool has_a = a.HasSymmetry() && sizes_[4] == 1;
    bool has_b = (inputs_ == 2) && b.HasSymmetry() && sizes_[5] == 1;
    if (!has_a && !has_b) {
      return;
    }
    if (has_a && has_b) {
      ArrayRequire(a.Symmetry().group == b.Symmetry().group,
                   ArrayErrorCode::kLayout);
    }
    auto check_port_components = [&](std::size_t port,
                                     const WickTensorSymmetry<rank>& sym,
                                     std::size_t grp) -> bool {
      std::size_t pos = 0;
      for (std::size_t c = 0; c < components_[grp]; ++c) {
        const auto w = widths_[grp][c];
        if (w > 1) {
          bool first = true;
          bool ref_dual = false;
          std::span<const std::uint8_t> ref_ir{};
          for (std::size_t k = 0; k < w; ++k) {
            const auto id = groups_[grp][pos + k];
            for (std::size_t ax = 0; ax < ranks_[port]; ++ax) {
              if (axes_[port][ax] == id) {
                if (first) {
                  ref_dual = sym.axis_dual[ax];
                  ref_ir = sym.axis_irreps[ax];
                  first = false;
                } else {
                  if (sym.axis_dual[ax] != ref_dual ||
                      sym.axis_irreps[ax].size() != ref_ir.size() ||
                      (sym.axis_irreps[ax].data() != ref_ir.data() &&
                       !std::ranges::equal(sym.axis_irreps[ax], ref_ir))) {
                    return false;
                  }
                }
              }
            }
          }
        }
        pos += w;
      }
      return true;
    };
    if (has_a && (!check_port_components(0, a.Symmetry(), 1) ||
                  !check_port_components(0, a.Symmetry(), 3))) {
      has_a = false;
    }
    if (has_b && (!check_port_components(1, b.Symmetry(), 2) ||
                  !check_port_components(1, b.Symmetry(), 3))) {
      has_b = false;
    }
    if (!has_a && !has_b) {
      return;
    }
    constexpr std::size_t kMaxBucketEntries = 16000000UZ;
    if (sizes_[1] > 0xFFFFFFFFUZ || sizes_[2] > 0xFFFFFFFFUZ ||
        sizes_[3] > 0xFFFFFFFFUZ ||
        sizes_[1] + sizes_[2] + sizes_[3] > kMaxBucketEntries) {
      return;
    }
    const auto group = has_a ? a.Symmetry().group : b.Symmetry().group;
    const auto g = group.irrep_count;
    sym_state_.emplace(resource);
    auto& st = *sym_state_;
    st.group = group;
    st.has_a = has_a;
    st.has_b = has_b;
    st.g_a = has_a ? g : std::uint8_t{1};
    st.g_b = has_b ? g : std::uint8_t{1};
    st.m_buckets.reserve(st.g_a);
    for (std::uint8_t i = 0; i < st.g_a; ++i) {
      st.m_buckets.emplace_back();
    }
    st.n_buckets.reserve(st.g_b);
    for (std::uint8_t i = 0; i < st.g_b; ++i) {
      st.n_buckets.emplace_back();
    }
    st.k_buckets.reserve(as<std::size_t>(st.g_a) * st.g_b);
    for (std::size_t i = 0; i < as<std::size_t>(st.g_a) * st.g_b; ++i) {
      st.k_buckets.emplace_back();
    }

    auto port_char = [&](std::size_t port, const WickTensorSymmetry<rank>& sym,
                         std::size_t grp,
                         const std::array<std::size_t, 2 * rank>& coord) {
      std::uint8_t ch = 0;
      for (std::size_t ax = 0; ax < ranks_[port]; ++ax) {
        const auto id = axes_[port][ax];
        if (label_group_[id] == grp) {
          ch = group.Multiply(ch, sym.AxisChar(ax, coord[id]));
        }
      }
      return ch;
    };
    auto iterate_group = [&](std::size_t grp, auto&& fn) {
      std::array<std::size_t, 2 * rank> coord{};
      const auto n = sizes_[grp];
      if (n == 0) {
        return;
      }
      if (counts_[grp] == 0) {
        fn(0UZ, coord);
        return;
      }
      Decode(0, grp, coord);
      const auto n_comp = components_[grp];
      std::array<std::size_t, 2 * rank> comp_begin{}, comp_ext{};
      std::size_t pos = 0;
      for (std::size_t c = 0; c < n_comp; ++c) {
        comp_begin[c] = pos;
        comp_ext[c] = domains_[groups_[grp][pos]].extent;
        pos += widths_[grp][c];
      }
      for (std::size_t idx = 0; idx < n; ++idx) {
        fn(idx, coord);
        if (idx + 1 == n) {
          break;
        }
        for (auto c = n_comp; c-- > 0;) {
          const auto w = widths_[grp][c];
          const auto cb = comp_begin[c];
          const auto ext = comp_ext[c];
          bool advanced = false;
          if (w == 1) {
            auto& v = coord[groups_[grp][cb]];
            if (v + 1 < ext) {
              ++v;
              advanced = true;
            } else {
              v = 0;
            }
          } else {
            for (std::size_t k = 0; k < w; ++k) {
              const auto lim =
                  (k + 1 == w) ? ext : coord[groups_[grp][cb + k + 1]];
              if (coord[groups_[grp][cb + k]] + 1 < lim) {
                ++coord[groups_[grp][cb + k]];
                for (std::size_t l = 0; l < k; ++l) {
                  coord[groups_[grp][cb + l]] = l;
                }
                advanced = true;
                break;
              }
            }
            if (!advanced) {
              for (std::size_t l = 0; l < w; ++l) {
                coord[groups_[grp][cb + l]] = l;
              }
            }
          }
          if (advanced) {
            break;
          }
        }
      }
    };

    if (has_a) {
      iterate_group(1, [&](std::size_t m,
                           const std::array<std::size_t, 2 * rank>& coord) {
        const auto mu = port_char(0, a.Symmetry(), 1, coord);
        st.m_buckets[mu].push_back(as<std::uint32_t>(m));
      });
    } else {
      st.m_buckets[0].resize(sizes_[1]);
      for (std::size_t m = 0; m < sizes_[1]; ++m) {
        st.m_buckets[0][m] = as<std::uint32_t>(m);
      }
    }
    if (has_b) {
      iterate_group(2, [&](std::size_t n,
                           const std::array<std::size_t, 2 * rank>& coord) {
        const auto nu = port_char(1, b.Symmetry(), 2, coord);
        st.n_buckets[nu].push_back(as<std::uint32_t>(n));
      });
    } else {
      st.n_buckets[0].resize(sizes_[2]);
      for (std::size_t n = 0; n < sizes_[2]; ++n) {
        st.n_buckets[0][n] = as<std::uint32_t>(n);
      }
    }
    iterate_group(3, [&](std::size_t k,
                         const std::array<std::size_t, 2 * rank>& coord) {
      const std::uint8_t ka = has_a ? port_char(0, a.Symmetry(), 3, coord) : 0;
      const std::uint8_t kb = has_b ? port_char(1, b.Symmetry(), 3, coord) : 0;
      st.k_buckets[as<std::size_t>(ka) * st.g_b + kb].push_back(
          as<std::uint32_t>(k));
    });
    std::uint64_t nm = 0, nn = 0;
    for (const auto& bkt : st.m_buckets) {
      nm += !bkt.empty();
    }
    for (const auto& bkt : st.n_buckets) {
      nn += !bkt.empty();
    }
    st.nonempty_mn_pairs = nm * nn;
    for (std::uint8_t ka = 0; ka < st.g_a; ++ka) {
      for (std::uint8_t kb = 0; kb < st.g_b; ++kb) {
        if (!st.k_buckets[as<std::size_t>(ka) * st.g_b + kb].empty()) {
          st.active_k_keys.emplace_back(ka, kb);
        }
      }
    }
  }

  std::array<Input, 2> bindings_;
  std::optional<SymmetryState> sym_state_;
  std::array<IndexSpace, 2 * rank> domains_{};
  std::array<IndexSpace, rank> output_domains_{};
  std::array<std::array<std::size_t, rank>, 2> axes_{};
  std::array<std::size_t, rank> output_axes_{};
  std::array<std::array<std::size_t, 2 * rank>, 6> groups_{};
  std::array<std::size_t, 6> counts_{}, sizes_{}, full_sizes_{};
  std::array<std::size_t, 3> tile_{};
  std::array<std::array<std::size_t, 2 * rank>, 4> widths_{},
      component_sizes_{};
  std::array<std::size_t, 4> components_{};
  std::array<std::size_t, 2> ranks_{};
  std::size_t inputs_ = 0, output_rank_ = 0, labels_count_ = 0, scratch_ = 0;
  std::size_t multiplicity_ = 1;
  std::size_t packed_out_group_count_ = 0;
  std::array<std::size_t, rank> packed_out_shape_{}, packed_out_cidx_{},
      packed_out_batch_id_{};
  WickCanonicalOutputSpec<rank> canonical_out_{};
  std::size_t canonical_out_size_ = 0;
  std::array<std::size_t, rank> canonical_group_ext_{}, canonical_group_size_{},
      canonical_group_stride_{};
  EinsumExecutionPolicy execution_;
  int packed_out_sign_ = 1;
  int threads_ = 1;
  std::array<int, 2 * rank> labels_{};
  std::array<unsigned, 2 * rank> present_{};
  std::array<bool, 2> conjugates_{};
  bool has_free_groups_ = false;
  bool packed_output_ = false;
  std::array<std::uint8_t, rank> packed_out_grp_{};
  std::array<std::uint8_t, 2 * rank> label_group_{}, label_pos_{};
  std::array<bool, 2 * rank> free_{};
};

// Dedicated bijective unary copy/transpose kernel into a canonical output
// buffer (`WickCanonicalOutputSpec`). Evaluates ONLY the requested canonical
// coordinates without assuming symmetry of the input operand, supporting both
// dense and AntisymmetricGroups packed inputs (including GroupMap factoring).
template <ModuleMemoryElement T, std::size_t rank>
class WickCanonicalUnaryKernel {
 public:
  using Input = WickContractionInput<T, rank>;

  template <class Step>
  WickCanonicalUnaryKernel(const Step& step, const Input& input,
                           const WickCanonicalOutputSpec<rank>& spec,
                           EinsumExecutionPolicy execution,
                           std::pmr::memory_resource* resource)
      : output_rank_(step.output_rank),
        conjugate_(step.conjugates[0]),
        spec_(spec),
        execution_(execution),
        bra_coords_(resource),
        ket_coords_(resource),
        bra_dense_off_(resource),
        ket_dense_off_(resource) {
    ArrayRequire(spec.IsCanonical() && input.Rank() == output_rank_ &&
                     spec.TotalAxes() == output_rank_,
                 ArrayErrorCode::kExpression);
    for (std::size_t in_ax = 0; in_ax < output_rank_; ++in_ax) {
      std::size_t found = output_rank_;
      for (std::size_t out_ax = 0; out_ax < output_rank_; ++out_ax) {
        if (step.labels[in_ax] == step.free_labels[out_ax]) {
          ArrayRequire(found == output_rank_, ArrayErrorCode::kExpression);
          found = out_ax;
        }
      }
      ArrayRequire(found < output_rank_, ArrayErrorCode::kExpression);
      in_to_out_[in_ax] = found;
      out_to_in_[found] = in_ax;
    }
    for (std::size_t out_ax = 0; out_ax < output_rank_; ++out_ax) {
      out_shape_[out_ax] = input.shape()[out_to_in_[out_ax]];
      out_domains_[out_ax] = input.Domains()[out_to_in_[out_ax]];
    }
    canonical_size_ =
        spec_.ElementCount(std::span(out_shape_).first(output_rank_));

    // Choose split of canonical output groups into (bra, ket) halves minimizing
    // (n_bra + n_ket) so both offset tables fit cleanly in L1/L2 cache.
    std::array<std::size_t, rank> g_sizes{}, g_begin{};
    std::size_t ax = 0;
    for (std::size_t g = 0; g < spec_.group_count; ++g) {
      const auto w = spec_.groups[g];
      g_begin[g] = ax;
      g_sizes[g] =
          (w == 1) ? out_shape_[ax] : WickCombinationCount(out_shape_[ax], w);
      ax += w;
    }
    split_group_ = spec_.group_count / 2;
    std::size_t best_sum = std::numeric_limits<std::size_t>::max();
    for (std::size_t sp = 0; sp <= spec_.group_count; ++sp) {
      std::size_t nb = 1, nk = 1;
      for (std::size_t g = 0; g < sp; ++g) {
        nb *= g_sizes[g];
      }
      for (std::size_t g = sp; g < spec_.group_count; ++g) {
        nk *= g_sizes[g];
      }
      if (nb + nk < best_sum) {
        best_sum = nb + nk;
        split_group_ = sp;
        n_bra_ = nb;
        n_ket_ = nk;
      }
    }
    bra_axis_count_ = (split_group_ < spec_.group_count) ? g_begin[split_group_]
                                                         : output_rank_;
    ket_axis_count_ = output_rank_ - bra_axis_count_;

    // Enumerate lex tuples for bra and ket halves once at plan time.
    auto enum_half = [&](std::size_t g_start, std::size_t g_end,
                         std::size_t ax_base, std::size_t n_ax,
                         std::pmr::vector<std::uint16_t>& out_buf) {
      std::array<std::uint16_t, rank> cur{};
      auto rec = [&](auto&& self, std::size_t g, std::size_t k_in_g,
                     std::size_t min_v) -> void {
        if (g == g_end) {
          for (std::size_t a = 0; a < n_ax; ++a) {
            out_buf.push_back(cur[a]);
          }
          return;
        }
        const auto w = spec_.groups[g];
        const auto ext = out_shape_[g_begin[g]];
        const auto rel_ax = g_begin[g] - ax_base + k_in_g;
        const auto rem = w - 1 - k_in_g;
        for (std::size_t v = min_v; v + rem < ext; ++v) {
          cur[rel_ax] = as<std::uint16_t>(v);
          if (k_in_g + 1 == w) {
            self(self, g + 1, 0, 0);
          } else {
            self(self, g, k_in_g + 1, v + 1);
          }
        }
      };
      rec(rec, g_start, 0, 0);
    };
    if (canonical_size_ > 0) {
      bra_coords_.reserve(n_bra_ * bra_axis_count_);
      ket_coords_.reserve(n_ket_ * ket_axis_count_);
      enum_half(0, split_group_, 0, bra_axis_count_, bra_coords_);
      enum_half(split_group_, spec_.group_count, bra_axis_count_,
                ket_axis_count_, ket_coords_);
    }

    // Precompute affine dense offsets when the input is non-packed.
    if (!input.IsPacked() && canonical_size_ > 0) {
      bra_dense_off_.resize(n_bra_, 0);
      ket_dense_off_.resize(n_ket_, 0);
      for (std::size_t r = 0; r < n_bra_; ++r) {
        std::ptrdiff_t off = 0;
        const auto* bc = bra_coords_.data() + r * bra_axis_count_;
        for (std::size_t a = 0; a < bra_axis_count_; ++a) {
          off += as<std::ptrdiff_t>(bc[a]) * input.strides_[out_to_in_[a]];
        }
        bra_dense_off_[r] = off;
      }
      for (std::size_t c = 0; c < n_ket_; ++c) {
        std::ptrdiff_t off = 0;
        const auto* kc = ket_coords_.data() + c * ket_axis_count_;
        for (std::size_t a = 0; a < ket_axis_count_; ++a) {
          off += as<std::ptrdiff_t>(kc[a]) *
                 input.strides_[out_to_in_[bra_axis_count_ + a]];
        }
        ket_dense_off_[c] = off;
      }
    }
    if (input.HasSymmetry() && canonical_size_ > 0 && n_bra_ <= 0xFFFFFFFFUZ &&
        n_ket_ <= 0xFFFFFFFFUZ) {
      const auto& sym = input.Symmetry();
      const auto& grp = sym.group;
      sym_state_.emplace(grp, resource);
      auto& st = *sym_state_;
      for (std::size_t r = 0; r < n_bra_; ++r) {
        std::uint8_t mu = 0;
        const auto* bc = bra_coords_.data() + r * bra_axis_count_;
        for (std::size_t a = 0; a < bra_axis_count_; ++a) {
          mu = grp.Multiply(mu, sym.AxisChar(out_to_in_[a], bc[a]));
        }
        st.bra_buckets[mu].push_back(as<std::uint32_t>(r));
      }
      for (std::size_t c = 0; c < n_ket_; ++c) {
        std::uint8_t nu = 0;
        const auto* kc = ket_coords_.data() + c * ket_axis_count_;
        for (std::size_t a = 0; a < ket_axis_count_; ++a) {
          nu = grp.Multiply(
              nu, sym.AxisChar(out_to_in_[bra_axis_count_ + a], kc[a]));
        }
        st.ket_buckets[nu].push_back(as<std::uint32_t>(c));
      }
      std::uint64_t nb_ne = 0, nk_ne = 0;
      for (std::uint8_t ir = 0; ir < grp.irrep_count; ++ir) {
        nb_ne += !st.bra_buckets[ir].empty();
        nk_ne += !st.ket_buckets[ir].empty();
      }
      st.nonempty_bk_pairs = nb_ne * nk_ne;
    }
  }

  auto OutputDomains() const {
    return std::span(out_domains_).first(output_rank_);
  }
  std::size_t CanonicalSize() const noexcept {
    return canonical_size_;
  }

  void Execute(const Input& input, std::span<T> dst, T alpha, T beta,
               WickStepProfile* prof = nullptr) const {
    const Timer<> total_timer;
    ArrayRequire(dst.size() == canonical_size_, ArrayErrorCode::kShape);
    if (prof) {
      prof->inputs = 1;
      prof->output_rank = output_rank_;
      prof->used_panels = false;
    }
    if (canonical_size_ == 0) {
      if (prof) {
        prof->total_seconds += total_timer.Elapsed().wall;
      }
      return;
    }
    const bool overwrite = (beta == T{});
    const bool accum = (beta == T{1});
    if (alpha == T{}) {
      if (overwrite) {
        std::fill(dst.begin(), dst.end(), T{});
      } else if (!accum) {
        for (auto& v : dst) {
          v *= beta;
        }
      }
      if (prof) {
        prof->total_seconds += total_timer.Elapsed().wall;
      }
      return;
    }
    int threads = 1;
#ifdef _OPENMP
    if (execution_.threading != EinsumThreading::kSerial &&
        omp_get_level() == 0) {
      threads = execution_.max_threads;
    }
#endif
    const auto run_rows = [&](auto&& body) {
      if (threads > 1 && canonical_size_ >= 8192 && n_bra_ >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (std::size_t r = 0; r < n_bra_; ++r) {
          body(r);
        }
      } else {
        for (std::size_t r = 0; r < n_bra_; ++r) {
          body(r);
        }
      }
    };

    const auto* src_base = input.storage_.data() + input.origin_;
    const bool do_conj = input.conjugated_ != conjugate_;
    const bool sym_blocked = sym_state_.has_value() && input.HasSymmetry();
    if (sym_blocked) {
      if (overwrite) {
        if (threads > 1 && canonical_size_ >= 65536) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
          for (std::size_t i = 0; i < canonical_size_; ++i) {
            dst[i] = T{};
          }
        } else {
          std::fill(dst.begin(), dst.end(), T{});
        }
      } else if (!accum) {
        if (threads > 1 && canonical_size_ >= 65536) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
          for (std::size_t i = 0; i < canonical_size_; ++i) {
            dst[i] *= beta;
          }
        } else {
          for (auto& v : dst) {
            v *= beta;
          }
        }
      }
    }
    const auto run_sym_blocks = [&](auto&& row_body) {
      const auto& st = *sym_state_;
      const auto& grp = st.group;
      const auto sec = input.Symmetry().sector;
      std::uint64_t exec_blocks = 0;
      for (std::uint8_t mu = 0; mu < grp.irrep_count; ++mu) {
        const auto nu = grp.Multiply(sec, grp.Dual(mu));
        const auto& r_list = st.bra_buckets[mu];
        const auto& c_list = st.ket_buckets[nu];
        if (r_list.empty() || c_list.empty()) {
          continue;
        }
        ++exec_blocks;
        const auto nr = r_list.size();
        const auto work = nr * c_list.size();
        if (threads > 1 && work >= 8192 && nr >= 8) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
          for (std::size_t ri = 0; ri < nr; ++ri) {
            row_body(as<std::size_t>(r_list[ri]),
                     std::span<const std::uint32_t>(c_list));
          }
        } else {
          for (std::size_t ri = 0; ri < nr; ++ri) {
            row_body(as<std::size_t>(r_list[ri]),
                     std::span<const std::uint32_t>(c_list));
          }
        }
      }
      if (prof) {
        prof->executed_sym_blocks += exec_blocks;
        prof->skipped_sym_blocks += (st.nonempty_bk_pairs >= exec_blocks
                                         ? st.nonempty_bk_pairs - exec_blocks
                                         : 0);
      }
    };

    // Fast path 1: Dense input with precomputed bra/ket affine offsets.
    if (!input.IsPacked()) {
      const auto* bo = bra_dense_off_.data();
      const auto* ko = ket_dense_off_.data();
      const auto nk = n_ket_;
      if (sym_blocked) {
        run_sym_blocks(
            [&](std::size_t r, std::span<const std::uint32_t> c_list) {
              const auto* srow = src_base + bo[r];
              auto* drow = dst.data() + r * nk;
              if (overwrite) {
                if (do_conj) {
                  for (const auto c : c_list) {
                    drow[c] = alpha * ArrayConjugate(srow[ko[c]]);
                  }
                } else {
                  for (const auto c : c_list) {
                    drow[c] = alpha * srow[ko[c]];
                  }
                }
              } else {
                if (do_conj) {
                  for (const auto c : c_list) {
                    drow[c] += alpha * ArrayConjugate(srow[ko[c]]);
                  }
                } else {
                  for (const auto c : c_list) {
                    drow[c] += alpha * srow[ko[c]];
                  }
                }
              }
            });
        if (prof) {
          prof->total_seconds += total_timer.Elapsed().wall;
        }
        return;
      }
      run_rows([&](std::size_t r) {
        const auto* srow = src_base + bo[r];
        auto* drow = dst.data() + r * nk;
        if (overwrite) {
          if (do_conj) {
            for (std::size_t c = 0; c < nk; ++c) {
              drow[c] = alpha * ArrayConjugate(srow[ko[c]]);
            }
          } else {
            for (std::size_t c = 0; c < nk; ++c) {
              drow[c] = alpha * srow[ko[c]];
            }
          }
        } else if (accum) {
          if (do_conj) {
            for (std::size_t c = 0; c < nk; ++c) {
              drow[c] += alpha * ArrayConjugate(srow[ko[c]]);
            }
          } else {
            for (std::size_t c = 0; c < nk; ++c) {
              drow[c] += alpha * srow[ko[c]];
            }
          }
        } else {
          for (std::size_t c = 0; c < nk; ++c) {
            auto v = srow[ko[c]];
            if (do_conj) {
              v = ArrayConjugate(v);
            }
            drow[c] = alpha * v + beta * drow[c];
          }
        }
      });
      if (prof) {
        prof->total_seconds += total_timer.Elapsed().wall;
      }
      return;
    }

    // Fast path 2: AntisymmetricGroups packed input with GroupMap tables.
    if (input.packing_kind_ == WickPackingKind::kAntisymmetricGroups) {
      bool all_mapped = true;
      for (std::size_t g = 0; g < input.payload_rank_; ++g) {
        if (input.groups_[g] > 1 && input.maps_[g] == nullptr) {
          all_mapped = false;
          break;
        }
      }
      if (all_mapped) {
        // Use small stack/local vectors when n_bra_ & n_ket_ fit cleanly.
        constexpr std::size_t kStackLim = 4096;
        if (n_bra_ <= kStackLim && n_ket_ <= kStackLim) {
          std::array<std::ptrdiff_t, kStackLim> r_off{};
          std::array<std::ptrdiff_t, kStackLim> c_off{};
          std::array<std::int8_t, kStackLim> r_sgn{};
          std::array<std::int8_t, kStackLim> c_sgn{};
          std::fill_n(r_sgn.begin(), n_bra_, std::int8_t{1});
          std::fill_n(c_sgn.begin(), n_ket_, std::int8_t{1});

          struct MixedGrp {
            std::ptrdiff_t stride = 0;
            const std::int32_t* map = nullptr;
            std::array<std::uint32_t, kStackLim> r_tup{};
            std::array<std::uint32_t, kStackLim> c_tup{};
          };
          std::array<MixedGrp, 2> mixed{};
          std::size_t n_mixed = 0;
          bool ok_mixed = true;

          std::size_t begin = 0;
          for (std::size_t g = 0; g < input.payload_rank_; ++g) {
            const auto w = input.groups_[g];
            const auto ext = input.shape_[begin];
            const auto st = input.strides_[g];
            bool has_r = false, has_c = false;
            for (std::size_t k = 0; k < w; ++k) {
              const auto out_ax = in_to_out_[begin + k];
              if (out_ax < bra_axis_count_) {
                has_r = true;
              } else {
                has_c = true;
              }
            }
            if (!has_c) {
              for (std::size_t r = 0; r < n_bra_; ++r) {
                if (r_sgn[r] == 0) {
                  continue;
                }
                const auto* bc = bra_coords_.data() + r * bra_axis_count_;
                std::size_t tup = 0;
                for (std::size_t k = 0; k < w; ++k) {
                  tup = tup * ext + bc[in_to_out_[begin + k]];
                }
                if (w == 1) {
                  r_off[r] += as<std::ptrdiff_t>(tup) * st;
                } else {
                  const auto e = input.maps_[g][tup];
                  if (e == 0) {
                    r_sgn[r] = 0;
                  } else {
                    if (e < 0) {
                      r_sgn[r] = as<std::int8_t>(-r_sgn[r]);
                    }
                    r_off[r] += as<std::ptrdiff_t>(ArrayMagnitude(e) - 1) * st;
                  }
                }
              }
            } else if (!has_r) {
              for (std::size_t c = 0; c < n_ket_; ++c) {
                if (c_sgn[c] == 0) {
                  continue;
                }
                const auto* kc = ket_coords_.data() + c * ket_axis_count_;
                std::size_t tup = 0;
                for (std::size_t k = 0; k < w; ++k) {
                  tup = tup * ext + kc[in_to_out_[begin + k] - bra_axis_count_];
                }
                if (w == 1) {
                  c_off[c] += as<std::ptrdiff_t>(tup) * st;
                } else {
                  const auto e = input.maps_[g][tup];
                  if (e == 0) {
                    c_sgn[c] = 0;
                  } else {
                    if (e < 0) {
                      c_sgn[c] = as<std::int8_t>(-c_sgn[c]);
                    }
                    c_off[c] += as<std::ptrdiff_t>(ArrayMagnitude(e) - 1) * st;
                  }
                }
              }
            } else {
              if (n_mixed >= 2) {
                ok_mixed = false;
                break;
              }
              auto& mg = mixed[n_mixed++];
              mg.stride = st;
              mg.map = input.maps_[g];
              std::array<std::size_t, rank> wt{};
              std::size_t cur_w = 1;
              for (std::size_t k = w; k-- > 0;) {
                wt[k] = cur_w;
                cur_w *= ext;
              }
              for (std::size_t r = 0; r < n_bra_; ++r) {
                const auto* bc = bra_coords_.data() + r * bra_axis_count_;
                std::size_t t = 0;
                for (std::size_t k = 0; k < w; ++k) {
                  const auto oa = in_to_out_[begin + k];
                  if (oa < bra_axis_count_) {
                    t += as<std::size_t>(bc[oa]) * wt[k];
                  }
                }
                mg.r_tup[r] = as<std::uint32_t>(t);
              }
              for (std::size_t c = 0; c < n_ket_; ++c) {
                const auto* kc = ket_coords_.data() + c * ket_axis_count_;
                std::size_t t = 0;
                for (std::size_t k = 0; k < w; ++k) {
                  const auto oa = in_to_out_[begin + k];
                  if (oa >= bra_axis_count_) {
                    t += as<std::size_t>(kc[oa - bra_axis_count_]) * wt[k];
                  }
                }
                mg.c_tup[c] = as<std::uint32_t>(t);
              }
            }
            begin += w;
          }

          if (ok_mixed) {
            const auto nk = n_ket_;
            if (sym_blocked) {
              auto write_sym = [&](T& d, T v) {
                if (overwrite) {
                  d = v;
                } else {
                  d += v;
                }
              };
              run_sym_blocks([&](std::size_t r,
                                 std::span<const std::uint32_t> c_list) {
                const int rs = as<int>(r_sgn[r]);
                if (rs == 0) {
                  return;
                }
                auto* drow = dst.data() + r * nk;
                const auto roff = r_off[r];
                if (n_mixed == 0) {
                  for (const auto c : c_list) {
                    const int cs = as<int>(c_sgn[c]);
                    if (cs == 0) {
                      continue;
                    }
                    auto v = src_base[roff + c_off[c]];
                    if (do_conj) {
                      v = ArrayConjugate(v);
                    }
                    write_sym(drow[c],
                              (rs * cs < 0) ? -(alpha * v) : alpha * v);
                  }
                } else if (n_mixed == 1) {
                  const auto& m0 = mixed[0];
                  const auto rt0 = m0.r_tup[r];
                  const auto* map0 = m0.map;
                  const auto st0 = m0.stride;
                  const auto* ct0 = m0.c_tup.data();
                  for (const auto c : c_list) {
                    const int cs = as<int>(c_sgn[c]);
                    if (cs == 0) {
                      continue;
                    }
                    const auto e0 = map0[rt0 + ct0[c]];
                    if (e0 == 0) {
                      continue;
                    }
                    auto v =
                        src_base[roff + c_off[c] +
                                 as<std::ptrdiff_t>(ArrayMagnitude(e0) - 1) *
                                     st0];
                    if (do_conj) {
                      v = ArrayConjugate(v);
                    }
                    const bool neg = (rs * cs < 0) != (e0 < 0);
                    write_sym(drow[c], neg ? -(alpha * v) : alpha * v);
                  }
                } else {
                  std::size_t ch0 = 0, ch1 = 0;
                  const auto prb = std::min<std::size_t>(c_list.size(), 16);
                  for (std::size_t i = 1; i < prb; ++i) {
                    ch0 += (mixed[0].c_tup[c_list[i]] !=
                            mixed[0].c_tup[c_list[i - 1]]);
                    ch1 += (mixed[1].c_tup[c_list[i]] !=
                            mixed[1].c_tup[c_list[i - 1]]);
                  }
                  const auto& ms = (ch0 <= ch1) ? mixed[0] : mixed[1];
                  const auto& mf = (ch0 <= ch1) ? mixed[1] : mixed[0];
                  const auto rts = ms.r_tup[r], rtf = mf.r_tup[r];
                  const auto *maps = ms.map, *mapf = mf.map;
                  const auto sts = ms.stride, stf = mf.stride;
                  const auto *cts = ms.c_tup.data(), *ctf = mf.c_tup.data();
                  std::size_t prev_sc = ~std::size_t{0};
                  std::int32_t es = 0;
                  std::ptrdiff_t s_off = 0;
                  for (const auto c : c_list) {
                    const auto sc = cts[c];
                    if (sc != prev_sc) {
                      prev_sc = sc;
                      es = maps[rts + sc];
                      if (es != 0) {
                        s_off =
                            roff +
                            as<std::ptrdiff_t>(ArrayMagnitude(es) - 1) * sts;
                      }
                    }
                    const int cs = as<int>(c_sgn[c]);
                    if (es == 0 || cs == 0) {
                      continue;
                    }
                    const auto ef = mapf[rtf + ctf[c]];
                    if (ef == 0) {
                      continue;
                    }
                    auto v =
                        src_base[s_off + c_off[c] +
                                 as<std::ptrdiff_t>(ArrayMagnitude(ef) - 1) *
                                     stf];
                    if (do_conj) {
                      v = ArrayConjugate(v);
                    }
                    const bool neg = ((rs * cs < 0) != (es < 0)) != (ef < 0);
                    write_sym(drow[c], neg ? -(alpha * v) : alpha * v);
                  }
                }
              });
              if (prof) {
                prof->total_seconds += total_timer.Elapsed().wall;
              }
              return;
            }
            auto write_val = [&](T& d, T v) {
              if (overwrite) {
                d = v;
              } else if (accum) {
                d += v;
              } else {
                d = v + beta * d;
              }
            };
            run_rows([&](std::size_t r) {
              auto* drow = dst.data() + r * nk;
              const int rs = as<int>(r_sgn[r]);
              if (rs == 0) {
                if (overwrite) {
                  std::fill_n(drow, nk, T{});
                } else if (!accum) {
                  for (std::size_t c = 0; c < nk; ++c) {
                    drow[c] *= beta;
                  }
                }
                return;
              }
              const auto roff = r_off[r];
              if (n_mixed == 0) {
                for (std::size_t c = 0; c < nk; ++c) {
                  const int cs = as<int>(c_sgn[c]);
                  if (cs == 0) {
                    write_val(drow[c], T{});
                  } else {
                    auto v = src_base[roff + c_off[c]];
                    if (do_conj) {
                      v = ArrayConjugate(v);
                    }
                    write_val(drow[c],
                              (rs * cs < 0) ? -(alpha * v) : alpha * v);
                  }
                }
              } else if (n_mixed == 1) {
                const auto& m0 = mixed[0];
                const auto rt0 = m0.r_tup[r];
                const auto* map0 = m0.map;
                const auto st0 = m0.stride;
                const auto* ct0 = m0.c_tup.data();
                for (std::size_t c = 0; c < nk; ++c) {
                  const int cs = as<int>(c_sgn[c]);
                  if (cs == 0) {
                    write_val(drow[c], T{});
                    continue;
                  }
                  const auto e0 = map0[rt0 + ct0[c]];
                  if (e0 == 0) {
                    write_val(drow[c], T{});
                    continue;
                  }
                  auto v = src_base[roff + c_off[c] +
                                    as<std::ptrdiff_t>(ArrayMagnitude(e0) - 1) *
                                        st0];
                  if (do_conj) {
                    v = ArrayConjugate(v);
                  }
                  const bool neg = (rs * cs < 0) != (e0 < 0);
                  write_val(drow[c], neg ? -(alpha * v) : alpha * v);
                }
              } else {
                std::size_t ch0 = 0, ch1 = 0;
                const auto prb = std::min<std::size_t>(nk, 16);
                for (std::size_t c = 1; c < prb; ++c) {
                  ch0 += (mixed[0].c_tup[c] != mixed[0].c_tup[c - 1]);
                  ch1 += (mixed[1].c_tup[c] != mixed[1].c_tup[c - 1]);
                }
                const auto& ms = (ch0 <= ch1) ? mixed[0] : mixed[1];
                const auto& mf = (ch0 <= ch1) ? mixed[1] : mixed[0];
                const auto rts = ms.r_tup[r], rtf = mf.r_tup[r];
                const auto *maps = ms.map, *mapf = mf.map;
                const auto sts = ms.stride, stf = mf.stride;
                const auto *cts = ms.c_tup.data(), *ctf = mf.c_tup.data();
                std::size_t prev_sc = ~std::size_t{0};
                std::int32_t es = 0;
                std::ptrdiff_t s_off = 0;
                for (std::size_t c = 0; c < nk; ++c) {
                  const auto sc = cts[c];
                  if (sc != prev_sc) {
                    prev_sc = sc;
                    es = maps[rts + sc];
                    if (es != 0) {
                      s_off = roff +
                              as<std::ptrdiff_t>(ArrayMagnitude(es) - 1) * sts;
                    }
                  }
                  const int cs = as<int>(c_sgn[c]);
                  if (es == 0 || cs == 0) {
                    write_val(drow[c], T{});
                    continue;
                  }
                  const auto ef = mapf[rtf + ctf[c]];
                  if (ef == 0) {
                    write_val(drow[c], T{});
                    continue;
                  }
                  auto v = src_base[s_off + c_off[c] +
                                    as<std::ptrdiff_t>(ArrayMagnitude(ef) - 1) *
                                        stf];
                  if (do_conj) {
                    v = ArrayConjugate(v);
                  }
                  const bool neg = ((rs * cs < 0) != (es < 0)) != (ef < 0);
                  write_val(drow[c], neg ? -(alpha * v) : alpha * v);
                }
              }
            });
            if (prof) {
              prof->total_seconds += total_timer.Elapsed().wall;
            }
            return;
          }
        }
      }
    }

    // Generic fallback for any layout / extent.
    const auto nk = n_ket_;
    if (sym_blocked) {
      run_sym_blocks([&](std::size_t r, std::span<const std::uint32_t> c_list) {
        std::array<std::size_t, rank> in_coords{};
        const auto* bc = bra_coords_.data() + r * bra_axis_count_;
        for (std::size_t a = 0; a < bra_axis_count_; ++a) {
          in_coords[out_to_in_[a]] = bc[a];
        }
        auto* drow = dst.data() + r * nk;
        for (const auto c : c_list) {
          const auto* kc = ket_coords_.data() + c * ket_axis_count_;
          for (std::size_t a = 0; a < ket_axis_count_; ++a) {
            in_coords[out_to_in_[bra_axis_count_ + a]] = kc[a];
          }
          auto v = input.ReadCoordinates(
              std::span<const std::size_t>(in_coords).first(output_rank_));
          if (conjugate_) {
            v = ArrayConjugate(v);
          }
          if (overwrite) {
            drow[c] = alpha * v;
          } else {
            drow[c] += alpha * v;
          }
        }
      });
      if (prof) {
        prof->total_seconds += total_timer.Elapsed().wall;
      }
      return;
    }
    run_rows([&](std::size_t r) {
      std::array<std::size_t, rank> in_coords{};
      const auto* bc = bra_coords_.data() + r * bra_axis_count_;
      for (std::size_t a = 0; a < bra_axis_count_; ++a) {
        in_coords[out_to_in_[a]] = bc[a];
      }
      auto* drow = dst.data() + r * nk;
      for (std::size_t c = 0; c < nk; ++c) {
        const auto* kc = ket_coords_.data() + c * ket_axis_count_;
        for (std::size_t a = 0; a < ket_axis_count_; ++a) {
          in_coords[out_to_in_[bra_axis_count_ + a]] = kc[a];
        }
        auto v = input.ReadCoordinates(
            std::span<const std::size_t>(in_coords).first(output_rank_));
        if (conjugate_) {
          v = ArrayConjugate(v);
        }
        if (overwrite) {
          drow[c] = alpha * v;
        } else if (accum) {
          drow[c] += alpha * v;
        } else {
          drow[c] = alpha * v + beta * drow[c];
        }
      }
    });
    if (prof) {
      prof->total_seconds += total_timer.Elapsed().wall;
    }
  }

 private:
  std::size_t output_rank_ = 0;
  bool conjugate_ = false;
  WickCanonicalOutputSpec<rank> spec_{};
  std::array<std::size_t, rank> in_to_out_{}, out_to_in_{}, out_shape_{};
  std::array<IndexSpace, rank> out_domains_{};
  std::size_t canonical_size_ = 0;
  std::size_t split_group_ = 0, n_bra_ = 1, n_ket_ = 1;
  std::size_t bra_axis_count_ = 0, ket_axis_count_ = 0;
  EinsumExecutionPolicy execution_{};
  struct UnarySymState {
    UnarySymState(WickAbelianGroup grp, std::pmr::memory_resource* res)
        : group(grp), bra_buckets(res), ket_buckets(res) {
      bra_buckets.reserve(grp.irrep_count);
      ket_buckets.reserve(grp.irrep_count);
      for (std::uint8_t i = 0; i < grp.irrep_count; ++i) {
        bra_buckets.emplace_back();
        ket_buckets.emplace_back();
      }
    }
    WickAbelianGroup group = WickAbelianGroup::Trivial();
    std::uint64_t nonempty_bk_pairs = 0;
    std::pmr::vector<std::pmr::vector<std::uint32_t>> bra_buckets;
    std::pmr::vector<std::pmr::vector<std::uint32_t>> ket_buckets;
  };
  std::pmr::vector<std::uint16_t> bra_coords_, ket_coords_;
  std::pmr::vector<std::ptrdiff_t> bra_dense_off_, ket_dense_off_;
  std::optional<UnarySymState> sym_state_;
};

// Generic per-axis monomial semilinear transformation on a tensor of arity r:
//   (Phi(T))[i_0, ..., i_{r-1}] =
//     omega * (prod_a phase[a][i_a]) * op(T[partner[0][i_0], ...,
//     partner[r-1][i_{r-1}]]),
// where op(x) = conj(x) if conjugate else x, each partner[a] is a bijection on
// [0, domains[a].extent), and |phase[a][i]| == |omega| == 1.
// Method-neutral infrastructure: encodes no physics or symmetry assumptions.
template <ModuleMemoryElement T, std::size_t rank>
struct WickSemilinearTransform {
  std::size_t arity = 0;
  std::array<IndexSpace, rank> domains{};
  std::array<std::span<const std::size_t>, rank> partner{};
  std::array<std::span<const T>, rank> phase{};
  T omega{1};
  bool conjugate = false;

  void Validate() const {
    ArrayRequire(arity <= rank, ArrayErrorCode::kShape);
    ArrayRequire(std::abs(std::abs(omega) - 1.0) <= 1e-10,
                 ArrayErrorCode::kNumeric);
    for (std::size_t a = 0; a < arity; ++a) {
      const auto n = domains[a].extent;
      ArrayRequire(domains[a].identity != 0 && partner[a].size() == n &&
                       phase[a].size() == n,
                   ArrayErrorCode::kLayout);
      for (std::size_t i = 0; i < n; ++i) {
        ArrayRequire(partner[a][i] < n, ArrayErrorCode::kBounds);
        ArrayRequire(std::abs(std::abs(phase[a][i]) - 1.0) <= 1e-10,
                     ArrayErrorCode::kNumeric);
        for (std::size_t j = i + 1; j < n; ++j) {
          ArrayRequire(partner[a][i] != partner[a][j], ArrayErrorCode::kLayout);
        }
      }
    }
  }

  T Eval(const WickContractionInput<T, rank>& src,
         std::span<const std::size_t> coords) const {
    ArrayRequire(src.Rank() == arity && coords.size() == arity,
                 ArrayErrorCode::kShape);
    std::array<std::size_t, rank> mapped{};
    T coeff = omega;
    for (std::size_t a = 0; a < arity; ++a) {
      ArrayRequire(
          src.Domains()[a] == domains[a] && coords[a] < domains[a].extent,
          ArrayErrorCode::kLayout);
      mapped[a] = partner[a][coords[a]];
      coeff *= phase[a][coords[a]];
    }
    const T raw = src.Read(std::span<const std::size_t>(mapped).first(arity));
    return coeff * (conjugate ? ArrayConjugate(raw) : raw);
  }
};

// Compose out = second o first into caller-owned partner/phase buffers.
template <ModuleMemoryElement T, std::size_t rank>
WickSemilinearTransform<T, rank> WickSemilinearComposeInto(
    const WickSemilinearTransform<T, rank>& second,
    const WickSemilinearTransform<T, rank>& first,
    std::array<std::span<std::size_t>, rank> out_partner,
    std::array<std::span<T>, rank> out_phase) {
  second.Validate();
  first.Validate();
  ArrayRequire(second.arity == first.arity, ArrayErrorCode::kShape);
  WickSemilinearTransform<T, rank> out{};
  out.arity = second.arity;
  out.conjugate = (second.conjugate != first.conjugate);
  out.omega = second.omega *
              (second.conjugate ? ArrayConjugate(first.omega) : first.omega);
  for (std::size_t a = 0; a < out.arity; ++a) {
    ArrayRequire(second.domains[a] == first.domains[a],
                 ArrayErrorCode::kLayout);
    const auto n = second.domains[a].extent;
    ArrayRequire(out_partner[a].size() == n && out_phase[a].size() == n,
                 ArrayErrorCode::kShape);
    out.domains[a] = second.domains[a];
    for (std::size_t i = 0; i < n; ++i) {
      const auto mid = second.partner[a][i];
      out_partner[a][i] = first.partner[a][mid];
      const T p1 = second.conjugate ? ArrayConjugate(first.phase[a][mid])
                                    : first.phase[a][mid];
      out_phase[a][i] = second.phase[a][i] * p1;
    }
    out.partner[a] = out_partner[a];
    out.phase[a] = out_phase[a];
  }
  return out;
}

// Compute inverse transform inv such that (inv o tr)(T) == T.
template <ModuleMemoryElement T, std::size_t rank>
WickSemilinearTransform<T, rank> WickSemilinearInverseInto(
    const WickSemilinearTransform<T, rank>& tr,
    std::array<std::span<std::size_t>, rank> out_partner,
    std::array<std::span<T>, rank> out_phase) {
  tr.Validate();
  WickSemilinearTransform<T, rank> inv{};
  inv.arity = tr.arity;
  inv.conjugate = tr.conjugate;
  inv.omega = tr.conjugate ? tr.omega : ArrayConjugate(tr.omega);
  for (std::size_t a = 0; a < inv.arity; ++a) {
    const auto n = tr.domains[a].extent;
    ArrayRequire(out_partner[a].size() == n && out_phase[a].size() == n,
                 ArrayErrorCode::kShape);
    inv.domains[a] = tr.domains[a];
    for (std::size_t i = 0; i < n; ++i) {
      const auto j = tr.partner[a][i];
      out_partner[a][j] = i;
      out_phase[a][j] =
          tr.conjugate ? tr.phase[a][i] : ArrayConjugate(tr.phase[a][i]);
    }
    inv.partner[a] = out_partner[a];
    inv.phase[a] = out_phase[a];
  }
  return inv;
}

// Apply a generic WickSemilinearTransform out-of-place to a dense tensor.
template <ModuleMemoryElement T, std::size_t rank>
void WickSemilinearApplyDenseInto(const WickSemilinearTransform<T, rank>& tr,
                                  const WickContractionInput<T, rank>& src,
                                  NDArray<T> dst) {
  tr.Validate();
  ArrayRequire(src.Rank() == tr.arity && dst.Rank() == tr.arity,
               ArrayErrorCode::kShape);
  ArrayCheckOutput(dst, src.Payload());
  for (std::size_t a = 0; a < tr.arity; ++a) {
    ArrayRequire(src.Domains()[a] == tr.domains[a] &&
                     dst.shape()[a] == tr.domains[a].extent,
                 ArrayErrorCode::kLayout);
  }
  const auto total = dst.Size();
  if (total == 0) {
    return;
  }
  if (tr.arity == 0) {
    const T raw = src.Read({});
    dst.Storage()[dst.Origin()] =
        tr.omega * (tr.conjugate ? ArrayConjugate(raw) : raw);
    return;
  }
  const bool dst_contig = dst.IsContiguous() && !dst.IsConjugated();
  auto* dst_ptr = dst_contig ? (dst.Storage().data() + dst.Origin()) : nullptr;
  for (std::size_t flat = 0; flat < total; ++flat) {
    std::array<std::size_t, rank> coords{}, mapped{};
    auto rem = flat;
    for (std::size_t a = tr.arity; a-- > 0;) {
      coords[a] = rem % tr.domains[a].extent;
      rem /= tr.domains[a].extent;
    }
    T coeff = tr.omega;
    for (std::size_t a = 0; a < tr.arity; ++a) {
      mapped[a] = tr.partner[a][coords[a]];
      coeff *= tr.phase[a][coords[a]];
    }
    const T raw =
        src.Read(std::span<const std::size_t>(mapped).first(tr.arity));
    const T val = coeff * (tr.conjugate ? ArrayConjugate(raw) : raw);
    if (dst_contig) {
      dst_ptr[flat] = val;
    } else {
      dst.Storage()[as<std::size_t>(as<std::ptrdiff_t>(dst.Origin()) +
                                    dst.LinearOffset(flat))] = val;
    }
  }
}

// Apply a generic WickSemilinearTransform directly on a 2-group antisymmetric
// colex packed tensor [C(n, k), C(n, k)] -> [C(n, k), C(n, k)] without ever
// materializing dense n^(2k) storage.
template <std::size_t k, ModuleMemoryElement T, std::size_t rank>
void WickSemilinearApplyAntisymPackedInto(
    const WickSemilinearTransform<T, rank>& tr, NDArray<const T, 2> src,
    NDArray<T, 2> dst, std::pmr::memory_resource* resource, int threads = 1) {
  static_assert(k >= 1 && k <= 4 && 2 * k <= rank);
  tr.Validate();
  ArrayRequire(tr.arity == 2 * k && resource != nullptr,
               ArrayErrorCode::kShape);
  const auto n = tr.domains[0].extent;
  for (std::size_t a = 1; a < k; ++a) {
    ArrayRequire(tr.domains[a] == tr.domains[0] &&
                     std::ranges::equal(tr.partner[a], tr.partner[0]) &&
                     std::ranges::equal(tr.phase[a], tr.phase[0]),
                 ArrayErrorCode::kLayout);
  }
  for (std::size_t a = k + 1; a < 2 * k; ++a) {
    ArrayRequire(tr.domains[a] == tr.domains[k] &&
                     std::ranges::equal(tr.partner[a], tr.partner[k]) &&
                     std::ranges::equal(tr.phase[a], tr.phase[k]),
                 ArrayErrorCode::kLayout);
  }
  const auto c_left = WickCombinationCount(n, k);
  const auto c_right = WickCombinationCount(tr.domains[k].extent, k);
  ArrayRequire(src.shape()[0] == c_left && src.shape()[1] == c_right &&
                   dst.shape()[0] == c_left && dst.shape()[1] == c_right,
               ArrayErrorCode::kShape);
  ArrayCheckOutput(dst, src);
  if (c_left == 0 || c_right == 0) {
    return;
  }

  auto build_half = [&](std::size_t ext, std::span<const std::size_t> part,
                        std::span<const T> ph,
                        std::pmr::vector<std::uint32_t>& src_idx,
                        std::pmr::vector<T>& out_ph) {
    const auto c = WickCombinationCount(ext, k);
    src_idx.resize(c);
    out_ph.resize(c);
    std::array<std::size_t, k> cur{};
    auto rec = [&](auto&& self, std::size_t depth, std::size_t min_v,
                   std::size_t code) -> void {
      if (depth == k) {
        std::array<std::size_t, k> mapped{};
        T prod{1};
        for (std::size_t m = 0; m < k; ++m) {
          mapped[m] = part[cur[m]];
          prod *= ph[cur[m]];
        }
        int sgn = 1;
        for (std::size_t i = 1; i < k; ++i) {
          for (auto j = i; j && mapped[j] < mapped[j - 1]; --j) {
            std::swap(mapped[j], mapped[j - 1]);
            sgn = -sgn;
          }
        }
        std::size_t sc = 0;
        for (std::size_t m = 0; m < k; ++m) {
          sc += WickFastBinomial(mapped[m], m + 1);
        }
        src_idx[code] = as<std::uint32_t>(sc);
        out_ph[code] = (sgn < 0) ? -prod : prod;
        return;
      }
      for (std::size_t v = min_v; v + (k - 1 - depth) < ext; ++v) {
        cur[depth] = v;
        self(self, depth + 1, v + 1, code + WickFastBinomial(v, depth + 1));
      }
    };
    rec(rec, 0, 0, 0);
  };

  std::pmr::vector<std::uint32_t> l_idx(resource), r_idx(resource);
  std::pmr::vector<T> l_ph(resource), r_ph(resource);
  build_half(n, tr.partner[0], tr.phase[0], l_idx, l_ph);
  build_half(tr.domains[k].extent, tr.partner[k], tr.phase[k], r_idx, r_ph);

  const bool fast = src.IsContiguous() && !src.IsConjugated() &&
                    dst.IsContiguous() && !dst.IsConjugated();
  const auto* sbase = fast ? (src.Storage().data() + src.Origin()) : nullptr;
  auto* dbase = fast ? (dst.Storage().data() + dst.Origin()) : nullptr;
  const bool do_conj = tr.conjugate;
  const T omega = tr.omega;
  int use_t = 1;
#ifdef _OPENMP
  if (threads > 1 && omp_get_level() == 0 && c_left * c_right >= 4096 &&
      c_left >= 8) {
    use_t = threads;
  }
#else
  (void)threads;
#endif
  auto do_row = [&](std::size_t p) {
    const auto sp = as<std::size_t>(l_idx[p]);
    const T wp = omega * l_ph[p];
    if (fast) {
      const auto* srow = sbase + sp * c_right;
      auto* drow = dbase + p * c_right;
      if (do_conj) {
        for (std::size_t q = 0; q < c_right; ++q) {
          drow[q] = wp * r_ph[q] * ArrayConjugate(srow[r_idx[q]]);
        }
      } else {
        for (std::size_t q = 0; q < c_right; ++q) {
          drow[q] = wp * r_ph[q] * srow[r_idx[q]];
        }
      }
    } else {
      for (std::size_t q = 0; q < c_right; ++q) {
        const T raw = src.At({sp, as<std::size_t>(r_idx[q])});
        dst.At({p, q}) = wp * r_ph[q] * (do_conj ? ArrayConjugate(raw) : raw);
      }
    }
  };
  if (use_t > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(use_t)
#endif
    for (std::size_t p = 0; p < c_left; ++p) {
      do_row(p);
    }
  } else {
    for (std::size_t p = 0; p < c_left; ++p) {
      do_row(p);
    }
  }
}

}  // namespace autoqc
#endif  // AUTOQC_WICK_PACKED_HPP
